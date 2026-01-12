"""Mattress model with configurable grid of columns."""
import numpy as np
from dataclasses import dataclass, field


@dataclass
class Column:
    """A single air column in the mattress grid."""
    row: int
    col: int
    width: float
    depth: float
    height: float = 0.5  # 0.0 to 1.0, default 50%
    max_physical_height: float = 0.15  # 15cm max rise

    def set_height(self, value: float) -> None:
        """Set height, clamping to valid range."""
        self.height = max(0.0, min(1.0, value))

    def get_world_position(self) -> np.ndarray:
        """Get the (x, y) center position of this column in world coordinates."""
        x = self.col * self.width
        y = self.row * self.depth
        return np.array([x, y])

    def get_top_z(self) -> float:
        """Get the Z coordinate of the top of this column."""
        return self.height * self.max_physical_height
