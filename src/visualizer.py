"""PyVista-based 3D visualization for body and mattress."""
import numpy as np
import pyvista as pv
from typing import List, Optional, Dict, TYPE_CHECKING

from src.body import Body, Segment
from src.mattress import Mattress

if TYPE_CHECKING:
    from src.pressure import ContactPoint


class Visualizer:
    """Interactive 3D visualizer using PyVista."""

    def __init__(self, body: Body, mattress: Mattress):
        self.body = body
        self.mattress = mattress

        self._plotter: Optional[pv.Plotter] = None
        self._body_actors: List = []
        self._mattress_mesh = None
        self._mattress_actor = None
        self._pressure_mesh = None
        self._pressure_actor = None
        self._contact_points_actor = None
        self._scalar_bar_actor = None

        # Pressure colormap for contact points
        self._pressure_cmap = "YlOrRd"  # Yellow (low) -> Orange -> Red (high)
        self._current_segment_pressures: Dict[str, float] = {}

    def _build_body_meshes(self) -> None:
        """Create meshes for all body segments."""
        self._body_actors = []

        for segment in self.body.segments:
            mesh = self._segment_to_mesh(segment)
            self._body_actors.append({
                "segment": segment,
                "mesh": mesh,
                "actor": None
            })

    def _segment_to_mesh(self, segment: Segment) -> pv.PolyData:
        """Convert a segment to a PyVista box mesh, supporting rotation."""
        w, d, h = segment.dimensions

        # Create box centered at origin
        box = pv.Box(bounds=[-w/2, w/2, -d/2, d/2, -h/2, h/2])

        # Apply rotation if segment is rotated
        if hasattr(segment, 'rotation') and not np.allclose(segment.rotation, 0):
            R = segment.get_rotation_matrix()
            # PyVista uses 4x4 transform matrix
            transform = np.eye(4)
            transform[:3, :3] = R
            box.transform(transform, inplace=True)

        # Translate to position
        box.translate(segment.position, inplace=True)

        return box

    def _build_mattress_surface(self) -> pv.StructuredGrid:
        """Create a surface mesh for the mattress."""
        # Create grid points for mattress surface
        # +1 because we need corners of each cell
        nx = self.mattress.cols + 1
        ny = self.mattress.rows + 1

        x = np.linspace(0, self.mattress.total_width, nx)
        y = np.linspace(0, self.mattress.total_depth, ny)
        xx, yy = np.meshgrid(x, y)

        # Get heights and interpolate to grid corners
        heights = self.mattress.get_heights_as_array()

        # Create z values by averaging cell heights to corners
        zz = np.zeros((ny, nx))
        for r in range(ny):
            for c in range(nx):
                # Average neighboring cell heights
                cells = []
                if r > 0 and c > 0:
                    cells.append(heights[r-1, c-1])
                if r > 0 and c < self.mattress.cols:
                    cells.append(heights[r-1, c])
                if r < self.mattress.rows and c > 0:
                    cells.append(heights[r, c-1])
                if r < self.mattress.rows and c < self.mattress.cols:
                    cells.append(heights[r, c])
                if cells:
                    zz[r, c] = np.mean(cells) * self.mattress.columns[0].max_physical_height

        grid = pv.StructuredGrid(xx, yy, zz)
        grid.point_data["height"] = zz.flatten()
        return grid

    def update_body_meshes(self) -> None:
        """Update body meshes to match current segment positions."""
        if self._plotter is None:
            return

        for item in self._body_actors:
            segment = item["segment"]
            new_mesh = self._segment_to_mesh(segment)
            item["mesh"] = new_mesh

            if item["actor"] is not None:
                self._plotter.remove_actor(item["actor"])

            # Always use skin color for body segments
            # Pressure is shown separately via contact points
            item["actor"] = self._plotter.add_mesh(
                new_mesh,
                color="#E8B89D",
                opacity=0.9,
                specular=0.3,
                smooth_shading=True,
                name=f"body_{segment.name}"
            )

    def update_mattress_meshes(self) -> None:
        """Update mattress surface mesh to match current heights."""
        if self._plotter is None:
            return

        # Remove old mattress actor
        if self._mattress_actor is not None:
            self._plotter.remove_actor(self._mattress_actor)

        # Build new surface mesh
        self._mattress_mesh = self._build_mattress_surface()

        # Add with height-based coloring
        self._mattress_actor = self._plotter.add_mesh(
            self._mattress_mesh,
            scalars="height",
            cmap="viridis",  # Match setup_plotter colormap
            opacity=0.9,
            show_scalar_bar=False,
            smooth_shading=True,
            name="mattress_surface"
        )

    def update_contact_points_display(self, contact_points: List['ContactPoint']) -> None:
        """Display pressure at actual contact points on body surface.

        Args:
            contact_points: List of ContactPoint objects with position and pressure
        """
        if self._plotter is None:
            return

        # Remove old contact points display
        if self._contact_points_actor is not None:
            self._plotter.remove_actor(self._contact_points_actor)
            self._contact_points_actor = None

        # Remove old scalar bar
        if self._scalar_bar_actor is not None:
            self._plotter.remove_actor(self._scalar_bar_actor)
            self._scalar_bar_actor = None

        if not contact_points:
            return

        n_patches = len(contact_points)

        # Build a single mesh with all contact patches (much faster than individual planes)
        # Pre-allocate arrays for vertices and faces
        vertices = np.zeros((n_patches * 4, 3))
        faces = np.zeros((n_patches, 5), dtype=int)  # VTK format: [4, v0, v1, v2, v3]
        pressures = np.zeros(n_patches)

        for i, cp in enumerate(contact_points):
            x, y, z = cp.position
            z = z + 0.002  # Slightly above mattress
            patch_w, patch_d = cp.patch_size
            hw, hd = patch_w / 2, patch_d / 2

            # Four corners of the quad
            base_idx = i * 4
            vertices[base_idx + 0] = [x - hw, y - hd, z]
            vertices[base_idx + 1] = [x + hw, y - hd, z]
            vertices[base_idx + 2] = [x + hw, y + hd, z]
            vertices[base_idx + 3] = [x - hw, y + hd, z]

            # Face definition (4 vertices per quad)
            faces[i] = [4, base_idx, base_idx + 1, base_idx + 2, base_idx + 3]
            pressures[i] = cp.pressure

        # Create single mesh from all quads
        combined = pv.PolyData(vertices, faces.flatten())
        combined.cell_data["pressure"] = pressures

        max_pressure = pressures.max() if n_patches > 0 else 0
        if max_pressure == 0:
            return

        self._contact_points_actor = self._plotter.add_mesh(
                combined,
                scalars="pressure",
                cmap=self._pressure_cmap,
                clim=[0, max_pressure],
                opacity=0.95,
                show_scalar_bar=True,
                scalar_bar_args={
                    "title": "Tissue Pressure (Pa)",
                    "position_x": 0.85,
                    "position_y": 0.1,
                    "width": 0.1,
                    "height": 0.4,
                    "title_font_size": 12,
                    "label_font_size": 10,
                },
                name="contact_pressure"
            )

    def update_segment_pressure_display(self, segment_pressures: Dict[str, float]) -> None:
        """Legacy: Update body segment colors based on tissue pressure.

        DEPRECATED: Use update_contact_points_display() for accurate visualization.
        """
        self._current_segment_pressures = segment_pressures

        if self._plotter is None:
            return

        # Remove old scalar bar if present
        if self._scalar_bar_actor is not None:
            self._plotter.remove_actor(self._scalar_bar_actor)
            self._scalar_bar_actor = None

        # For legacy mode, just update body meshes (skin color only)
        self.update_body_meshes()

        # Add scalar bar showing max pressure
        max_pressure = max(segment_pressures.values()) if segment_pressures else 0
        if max_pressure > 0:
            dummy = pv.Box(bounds=[0, 0.001, 0, 0.001, -1, -0.999])
            dummy.point_data["pressure"] = np.array([0, max_pressure, 0, 0, 0, 0, 0, 0])
            self._scalar_bar_actor = self._plotter.add_mesh(
                dummy,
                scalars="pressure",
                cmap=self._pressure_cmap,
                clim=[0, max_pressure],
                opacity=0,
                show_scalar_bar=True,
                scalar_bar_args={
                    "title": "Tissue Pressure (Pa)",
                    "position_x": 0.85,
                    "position_y": 0.1,
                    "width": 0.1,
                    "height": 0.4,
                    "title_font_size": 12,
                    "label_font_size": 10,
                },
                name="pressure_legend"
            )

    def update_pressure_display(self, pressures: np.ndarray) -> None:
        """Legacy: Update pressure display using mattress grid.

        DEPRECATED: Use update_segment_pressure_display() for body tissue pressure.
        """
        # Convert grid pressures to approximate segment pressures for backward compat
        segment_pressures = {}
        for segment in self.body.segments:
            seg_bbox = segment.get_bounding_box()
            seg_min, seg_max = seg_bbox

            # Find overlapping cells and average their pressure
            total_pressure = 0
            cell_count = 0
            col_width = self.mattress.total_width / self.mattress.cols
            col_depth = self.mattress.total_depth / self.mattress.rows

            for r in range(self.mattress.rows):
                for c in range(self.mattress.cols):
                    cell_x = c * col_width
                    cell_y = r * col_depth
                    if (seg_min[0] <= cell_x + col_width and seg_max[0] >= cell_x and
                        seg_min[1] <= cell_y + col_depth and seg_max[1] >= cell_y):
                        if pressures[r, c] > 0:
                            total_pressure += pressures[r, c]
                            cell_count += 1

            segment_pressures[segment.name] = total_pressure / cell_count if cell_count > 0 else 0

        self.update_segment_pressure_display(segment_pressures)

    def setup_plotter(self) -> pv.Plotter:
        """Create and configure the PyVista plotter."""
        self._plotter = pv.Plotter()

        # Better background - gradient for depth perception
        self._plotter.set_background("lightgray", top="white")

        # Add lighting for better 3D perception
        self._plotter.add_light(pv.Light(position=(5, 5, 10), intensity=0.8))
        self._plotter.add_light(pv.Light(position=(-5, -5, 5), intensity=0.3))

        # Build initial meshes
        self._build_body_meshes()

        # Add body meshes with better visibility
        for item in self._body_actors:
            item["actor"] = self._plotter.add_mesh(
                item["mesh"],
                color="#E8B89D",  # Soft skin tone for contrast
                opacity=0.95,
                specular=0.3,
                smooth_shading=True,
                name=f"body_{item['segment'].name}"
            )

        # Add mattress surface with better colormap
        self._mattress_mesh = self._build_mattress_surface()
        self._mattress_actor = self._plotter.add_mesh(
            self._mattress_mesh,
            scalars="height",
            cmap="viridis",  # Better perceptual uniformity
            opacity=0.9,
            show_scalar_bar=False,
            smooth_shading=True,
            name="mattress_surface"
        )

        # Add floor plane with grid pattern
        floor = pv.Plane(
            center=(self.mattress.total_width / 2, self.mattress.total_depth / 2, -0.01),
            direction=(0, 0, 1),
            i_size=self.mattress.total_width * 1.2,
            j_size=self.mattress.total_depth * 1.2,
            i_resolution=10,
            j_resolution=10
        )
        self._plotter.add_mesh(floor, color="lightgray", opacity=0.5, show_edges=True, edge_color="gray")

        # Set camera for better viewing angle
        self._plotter.camera_position = "iso"
        self._plotter.camera.elevation = 25
        self._plotter.camera.azimuth = 45
        self._plotter.reset_camera()

        return self._plotter

    def show(self) -> None:
        """Display the interactive visualization."""
        if self._plotter is None:
            self.setup_plotter()
        self._plotter.show()
