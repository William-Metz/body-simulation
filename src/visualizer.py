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
        """Convert a segment to a PyVista box mesh."""
        center = segment.position
        bounds = [
            center[0] - segment.width / 2,
            center[0] + segment.width / 2,
            center[1] - segment.depth / 2,
            center[1] + segment.depth / 2,
            center[2] - segment.height / 2,
            center[2] + segment.height / 2,
        ]
        return pv.Box(bounds=bounds)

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
                    color="tan",
                    opacity=0.9,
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
            cmap="Blues",
            opacity=0.9,
            show_scalar_bar=False,
            name="mattress_surface"
        )

    def update_pressure_display(self, pressures: np.ndarray) -> None:
        """Update pressure heatmap overlay on mattress."""
        if self._plotter is None:
            return

        # Remove old pressure display
        if self._pressure_actor is not None:
            self._plotter.remove_actor(self._pressure_actor)

        # Create pressure surface slightly above mattress
        nx = self.mattress.cols + 1
        ny = self.mattress.rows + 1

        x = np.linspace(0, self.mattress.total_width, nx)
        y = np.linspace(0, self.mattress.total_depth, ny)
        xx, yy = np.meshgrid(x, y)

        # Get mattress heights for z positioning
        heights = self.mattress.get_heights_as_array()
        max_physical = self.mattress.columns[0].max_physical_height

        # Position pressure map just above mattress surface
        zz = np.zeros((ny, nx))
        for r in range(ny):
            for c in range(nx):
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
                    zz[r, c] = np.mean(cells) * max_physical + 0.01  # 1cm above mattress

        grid = pv.StructuredGrid(xx, yy, zz)

        # Expand pressures to match grid points (average to corners)
        pressure_expanded = np.zeros((ny, nx))
        for r in range(ny):
            for c in range(nx):
                cells = []
                if r > 0 and c > 0:
                    cells.append(pressures[r-1, c-1])
                if r > 0 and c < self.mattress.cols:
                    cells.append(pressures[r-1, c])
                if r < self.mattress.rows and c > 0:
                    cells.append(pressures[r, c-1])
                if r < self.mattress.rows and c < self.mattress.cols:
                    cells.append(pressures[r, c])
                if cells:
                    pressure_expanded[r, c] = np.mean(cells)

        # Use NaN for zero pressure to make those areas transparent
        pressure_display = pressure_expanded.copy()
        pressure_display[pressure_display == 0] = np.nan

        grid.point_data["pressure"] = pressure_display.flatten()

        self._pressure_actor = self._plotter.add_mesh(
            grid,
            scalars="pressure",
            cmap=self._pressure_cmap,
            opacity=0.8,
            show_scalar_bar=True,
            scalar_bar_args={"title": "Pressure (Pa)"},
            nan_opacity=0.0,  # Make NaN (zero pressure) areas transparent
            clim=[0, pressures.max()] if pressures.max() > 0 else [0, 1]
        )

    def setup_plotter(self) -> pv.Plotter:
        """Create and configure the PyVista plotter."""
        self._plotter = pv.Plotter()
        self._plotter.set_background("white")

        # Build initial meshes
        self._build_body_meshes()

        # Add body meshes
        for item in self._body_actors:
            item["actor"] = self._plotter.add_mesh(
                item["mesh"],
                color="tan",
                opacity=0.9,
                name=f"body_{item['segment'].name}"
            )

        # Add mattress surface
        self._mattress_mesh = self._build_mattress_surface()
        self._mattress_actor = self._plotter.add_mesh(
            self._mattress_mesh,
            scalars="height",
            cmap="Blues",
            opacity=0.9,
            show_scalar_bar=False,
            name="mattress_surface"
        )

        # Add floor plane
        floor = pv.Plane(
            center=(self.mattress.total_width / 2, self.mattress.total_depth / 2, -0.01),
            direction=(0, 0, 1),
            i_size=self.mattress.total_width * 1.2,
            j_size=self.mattress.total_depth * 1.2
        )
        self._plotter.add_mesh(floor, color="gray", opacity=0.3)

        # Set camera
        self._plotter.camera_position = "iso"
        self._plotter.reset_camera()

        return self._plotter

    def show(self) -> None:
        """Display the interactive visualization."""
        if self._plotter is None:
            self.setup_plotter()
        self._plotter.show()
