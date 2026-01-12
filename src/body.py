"""Human body model with rigid segments."""
import numpy as np
from dataclasses import dataclass
from typing import Tuple


@dataclass
class Segment:
    """A rigid body segment (box shape)."""
    name: str
    dimensions: Tuple[float, float, float]  # width (x), depth (y), height (z)
    mass: float  # kg
    position: np.ndarray  # center position (x, y, z)
    velocity: np.ndarray = None  # for settling animation

    def __post_init__(self):
        if self.velocity is None:
            self.velocity = np.zeros(3)
        self.position = np.array(self.position, dtype=float)
        self.velocity = np.array(self.velocity, dtype=float)

    @property
    def width(self) -> float:
        return self.dimensions[0]

    @property
    def depth(self) -> float:
        return self.dimensions[1]

    @property
    def height(self) -> float:
        return self.dimensions[2]

    def get_bounding_box(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get (min_corner, max_corner) of bounding box."""
        half_dims = np.array(self.dimensions) / 2
        min_corner = self.position - half_dims
        max_corner = self.position + half_dims
        return (min_corner, max_corner)

    def get_bottom_z(self) -> float:
        """Get the Z coordinate of the bottom of this segment."""
        return self.position[2] - self.height / 2

    def set_bottom_z(self, z: float) -> None:
        """Set position so bottom is at given Z."""
        self.position[2] = z + self.height / 2
