"""Pressure calculation between body segments and mattress columns."""
import numpy as np
from typing import List

from src.body import Segment
from src.mattress import Mattress


def calculate_pressure(segments: List[Segment], mattress: Mattress) -> np.ndarray:
    """Calculate pressure distribution on mattress from body segments.

    Returns a 2D array (rows x cols) of pressure values in Pascals.
    Uses simplified model: pressure = force / area for overlapping regions.
    """
    pressures = np.zeros((mattress.rows, mattress.cols))

    for segment in segments:
        _add_segment_pressure(segment, mattress, pressures)

    return pressures


def _add_segment_pressure(segment: Segment, mattress: Mattress, pressures: np.ndarray) -> None:
    """Add pressure from a single segment to the pressure array."""
    seg_bbox = segment.get_bounding_box()
    seg_min, seg_max = seg_bbox
    seg_bottom_z = segment.get_bottom_z()

    # Find which columns this segment overlaps
    for col in mattress.columns:
        col_pos = col.get_world_position()
        col_top_z = col.get_top_z()

        # Column bounding box (x, y only for overlap check)
        col_min_x = col_pos[0]
        col_max_x = col_pos[0] + col.width
        col_min_y = col_pos[1]
        col_max_y = col_pos[1] + col.depth

        # Check horizontal overlap
        overlap_x = max(0, min(seg_max[0], col_max_x) - max(seg_min[0], col_min_x))
        overlap_y = max(0, min(seg_max[1], col_max_y) - max(seg_min[1], col_min_y))
        overlap_area = overlap_x * overlap_y

        # Require significant overlap (at least 20% of cell area) for cleaner visualization
        cell_area = col.width * col.depth
        if overlap_area < cell_area * 0.2:
            continue

        # Check if segment is resting on column (within tolerance)
        contact_tolerance = 0.02  # 2cm
        if seg_bottom_z > col_top_z + contact_tolerance:
            continue  # Segment is above column

        # Calculate pressure contribution
        # Simplified: distribute segment weight proportionally by overlap area
        segment_footprint = segment.width * segment.depth
        weight_fraction = overlap_area / segment_footprint
        force = segment.mass * 9.81 * weight_fraction  # Newtons

        # Pressure = Force / Area (Pascals)
        pressure = force / overlap_area

        pressures[col.row, col.col] += pressure


def get_pressure_heatmap(pressures: np.ndarray) -> np.ndarray:
    """Normalize pressures to 0-1 range for visualization."""
    if pressures.max() == 0:
        return pressures.copy()
    return pressures / pressures.max()
