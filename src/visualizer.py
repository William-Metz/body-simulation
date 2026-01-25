"""PyVista-based 3D visualization for body and mattress."""
import numpy as np
import pyvista as pv
from typing import List, Optional

from src.body import Body, Segment
from src.mattress import Mattress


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

        # Pressure colormap
        self._pressure_cmap = "RdYlGn_r"  # Red=high, Green=low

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
        for item in self._body_actors:
            segment = item["segment"]
            new_mesh = self._segment_to_mesh(segment)
            item["mesh"] = new_mesh

            if item["actor"] is not None and self._plotter is not None:
                self._plotter.remove_actor(item["actor"])
                item["actor"] = self._plotter.add_mesh(
                    new_mesh,
                    color="#E8B89D",  # Match setup_plotter color
                    opacity=0.95,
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

    def update_pressure_display(self, pressures: np.ndarray) -> None:
        """Update pressure heatmap overlay on mattress."""
        if self._plotter is None:
            return

        # Remove old pressure display
        if self._pressure_actor is not None:
            self._plotter.remove_actor(self._pressure_actor)

        # Create individual boxes only for cells WITH pressure (no body = no display)
        max_height = self.mattress.get_heights_as_array().max()
        max_physical = self.mattress.columns[0].max_physical_height
        z_level = max_height * max_physical + 0.015  # 1.5cm above highest point

        col_width = self.mattress.total_width / self.mattress.cols
        col_depth = self.mattress.total_depth / self.mattress.rows

        # Collect pressure boxes and values
        boxes = []
        pressure_values = []

        for r in range(self.mattress.rows):
            for c in range(self.mattress.cols):
                p = pressures[r, c]
                if p > 0:  # Only show cells with actual pressure
                    x_min = c * col_width
                    x_max = (c + 1) * col_width
                    y_min = r * col_depth
                    y_max = (r + 1) * col_depth

                    box = pv.Box(bounds=[x_min, x_max, y_min, y_max, z_level, z_level + 0.005])
                    # Assign pressure to this box's cell data (box has 6 cells/faces)
                    box.cell_data["pressure"] = np.full(box.n_cells, p)
                    boxes.append(box)
                    pressure_values.append(p)

        if boxes:
            # Combine all boxes
            combined = pv.MultiBlock(boxes).combine()

            max_pressure = max(pressure_values)
            self._pressure_actor = self._plotter.add_mesh(
                combined,
                scalars="pressure",
                cmap="YlOrRd",  # Yellow -> Orange -> Red
                opacity=0.9,
                show_scalar_bar=True,
                scalar_bar_args={
                    "title": "Pressure (Pa)",
                    "position_x": 0.85,
                    "position_y": 0.1,
                    "width": 0.1,
                    "height": 0.4,
                    "title_font_size": 12,
                    "label_font_size": 10,
                },
                clim=[0, max_pressure]
            )
        else:
            self._pressure_actor = None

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
