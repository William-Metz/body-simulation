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


@dataclass
class Mattress:
    """A grid of air columns forming the mattress surface."""
    rows: int = 16  # Along body length (head to toe)
    cols: int = 8   # Across body width
    column_width: float = 0.1  # 10cm per column
    column_depth: float = 0.1  # 10cm per column
    columns: list = field(default_factory=list, init=False)

    def __post_init__(self):
        """Initialize the column grid."""
        self.columns = [
            Column(row=r, col=c, width=self.column_width, depth=self.column_depth)
            for r in range(self.rows)
            for c in range(self.cols)
        ]

    @property
    def total_width(self) -> float:
        """Total mattress width in meters."""
        return self.cols * self.column_width

    @property
    def total_depth(self) -> float:
        """Total mattress depth (length) in meters."""
        return self.rows * self.column_depth

    def get_column(self, row: int, col: int) -> Column:
        """Get column at specified grid position."""
        idx = row * self.cols + col
        return self.columns[idx]

    def set_all_heights(self, height: float) -> None:
        """Set all columns to the same height."""
        for col in self.columns:
            col.set_height(height)

    def set_heights_from_array(self, heights: np.ndarray) -> None:
        """Set heights from a 2D numpy array (rows x cols)."""
        for r in range(self.rows):
            for c in range(self.cols):
                self.get_column(r, c).set_height(heights[r, c])

    def get_heights_as_array(self) -> np.ndarray:
        """Get all heights as a 2D numpy array."""
        heights = np.zeros((self.rows, self.cols))
        for col in self.columns:
            heights[col.row, col.col] = col.height
        return heights
