"""PyVista-based 3D visualization for body and mattress."""
import numpy as np
import pyvista as pv
from typing import List, Optional, Callable

from src.body import Body, Segment
from src.mattress import Mattress


class Visualizer:
    """Interactive 3D visualizer using PyVista."""

    def __init__(self, body: Body, mattress: Mattress):
        self.body = body
        self.mattress = mattress

        self._plotter: Optional[pv.Plotter] = None
        self._body_actors: List = []
        self._mattress_actor = None
        self._pressure_actor = None
        self._column_meshes: List[pv.PolyData] = []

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

    def _build_mattress_mesh(self) -> None:
        """Create meshes for mattress columns."""
        self._column_meshes = []

        for col in self.mattress.columns:
            mesh = self._column_to_mesh(col)
            self._column_meshes.append(mesh)

        # Combine into single mesh for efficiency
        if self._column_meshes:
            self._mattress_actor = {
                "meshes": self._column_meshes,
                "actors": []
            }

    def _column_to_mesh(self, col) -> pv.PolyData:
        """Convert a column to a PyVista box mesh."""
        pos = col.get_world_position()
        top_z = col.get_top_z()

        bounds = [
            pos[0], pos[0] + col.width,
            pos[1], pos[1] + col.depth,
            0, top_z + 0.001  # Small offset to prevent z-fighting
        ]
        return pv.Box(bounds=bounds)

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
        """Update mattress column meshes to match current heights."""
        if self._mattress_actor is None:
            return

        # Remove old actors
        for actor in self._mattress_actor["actors"]:
            if self._plotter is not None:
                self._plotter.remove_actor(actor)

        self._mattress_actor["actors"] = []
        self._column_meshes = []

        for col in self.mattress.columns:
            mesh = self._column_to_mesh(col)
            self._column_meshes.append(mesh)

            if self._plotter is not None:
                actor = self._plotter.add_mesh(
                    mesh,
                    color="lightblue",
                    opacity=0.7,
                    name=f"col_{col.row}_{col.col}"
                )
                self._mattress_actor["actors"].append(actor)

        self._mattress_actor["meshes"] = self._column_meshes

    def update_pressure_display(self, pressures: np.ndarray) -> None:
        """Update pressure heatmap overlay on mattress."""
        if self._plotter is None:
            return

        # Remove old pressure display
        if self._pressure_actor is not None:
            self._plotter.remove_actor(self._pressure_actor)

        # Create pressure surface above mattress
        x = np.linspace(0, self.mattress.total_width, self.mattress.cols + 1)
        y = np.linspace(0, self.mattress.total_depth, self.mattress.rows + 1)
        xx, yy = np.meshgrid(x, y)
        zz = np.ones_like(xx) * 0.2  # Slightly above mattress

        # Create structured grid
        grid = pv.StructuredGrid(xx, yy, zz)

        # Expand pressures to match grid points (interpolate)
        pressure_expanded = np.zeros((self.mattress.rows + 1, self.mattress.cols + 1))
        pressure_expanded[:-1, :-1] = pressures
        pressure_expanded[-1, :] = pressure_expanded[-2, :]
        pressure_expanded[:, -1] = pressure_expanded[:, -2]

        grid.point_data["pressure"] = pressure_expanded.flatten()

        self._pressure_actor = self._plotter.add_mesh(
            grid,
            scalars="pressure",
            cmap=self._pressure_cmap,
            opacity=0.6,
            show_scalar_bar=True,
            scalar_bar_args={"title": "Pressure (Pa)"}
        )

    def setup_plotter(self) -> pv.Plotter:
        """Create and configure the PyVista plotter."""
        self._plotter = pv.Plotter()
        self._plotter.set_background("white")

        # Build initial meshes
        self._build_body_meshes()
        self._build_mattress_mesh()

        # Add body meshes
        for item in self._body_actors:
            item["actor"] = self._plotter.add_mesh(
                item["mesh"],
                color="tan",
                opacity=0.9,
                name=f"body_{item['segment'].name}"
            )

        # Add mattress meshes
        if self._mattress_actor:
            for i, mesh in enumerate(self._mattress_actor["meshes"]):
                col = self.mattress.columns[i]
                actor = self._plotter.add_mesh(
                    mesh,
                    color="lightblue",
                    opacity=0.7,
                    name=f"col_{col.row}_{col.col}"
                )
                self._mattress_actor["actors"].append(actor)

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
