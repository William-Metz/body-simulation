"""Pressure calculation on body tissue from mattress contact."""
import numpy as np
from typing import List, Dict

from src.body import Segment
from src.mattress import Mattress


def calculate_segment_pressures(segments: List[Segment], mattress: Mattress) -> Dict[str, float]:
    """Calculate contact pressure on each body segment's tissue.

    Returns a dict mapping segment name to average pressure in Pascals.
    Pressure represents force per unit area on skin/tissue surface where
    the segment contacts the mattress.
    """
    segment_pressures = {}

    for segment in segments:
        pressure = _calculate_segment_contact_pressure(segment, mattress)
        segment_pressures[segment.name] = pressure

    return segment_pressures


def _calculate_segment_contact_pressure(segment: Segment, mattress: Mattress) -> float:
    """Calculate average contact pressure on a single segment."""
    seg_bbox = segment.get_bounding_box()
    seg_min, seg_max = seg_bbox

    # Check if segment is rotated
    is_rotated = hasattr(segment, 'rotation') and not np.allclose(segment.rotation, 0)

    total_contact_area = 0.0
    total_force = 0.0

    # Find which columns this segment contacts
    for col in mattress.columns:
        col_pos = col.get_world_position()
        col_top_z = col.get_top_z()

        # Column bounding box
        col_min_x = col_pos[0]
        col_max_x = col_pos[0] + col.width
        col_min_y = col_pos[1]
        col_max_y = col_pos[1] + col.depth

        # Quick AABB check first
        if not (seg_max[0] > col_min_x and seg_min[0] < col_max_x and
                seg_max[1] > col_min_y and seg_min[1] < col_max_y):
            continue

        # Calculate overlap area
        if is_rotated:
            overlap_area = _compute_rotated_overlap(segment, col)
        else:
            overlap_x = max(0, min(seg_max[0], col_max_x) - max(seg_min[0], col_min_x))
            overlap_y = max(0, min(seg_max[1], col_max_y) - max(seg_min[1], col_min_y))
            overlap_area = overlap_x * overlap_y

        if overlap_area < 1e-6:
            continue

        # Check if segment is resting on column (within tolerance)
        seg_bottom_at_col = _get_segment_bottom_z_at(
            segment, col_pos[0] + col.width/2, col_pos[1] + col.depth/2
        )
        contact_tolerance = 0.02  # 2cm
        if seg_bottom_at_col > col_top_z + contact_tolerance:
            continue  # Segment is floating above column

        # Accumulate contact area and force contribution
        total_contact_area += overlap_area
        segment_footprint = segment.width * segment.depth
        weight_fraction = overlap_area / segment_footprint
        total_force += segment.mass * 9.81 * weight_fraction

    # Average pressure on segment tissue = total force / total contact area
    if total_contact_area > 1e-6:
        return total_force / total_contact_area
    return 0.0


# Legacy function for backward compatibility
def calculate_pressure(segments: List[Segment], mattress: Mattress) -> np.ndarray:
    """Legacy: Calculate pressure mapped to mattress grid.

    DEPRECATED: Use calculate_segment_pressures() for body tissue pressure.
    """
    pressures = np.zeros((mattress.rows, mattress.cols))
    for segment in segments:
        _add_segment_pressure_to_grid(segment, mattress, pressures)
    return pressures


def _add_segment_pressure_to_grid(segment: Segment, mattress: Mattress, pressures: np.ndarray) -> None:
    """Add pressure from segment to mattress grid (legacy)."""
    seg_bbox = segment.get_bounding_box()
    seg_min, seg_max = seg_bbox
    is_rotated = hasattr(segment, 'rotation') and not np.allclose(segment.rotation, 0)

    for col in mattress.columns:
        col_pos = col.get_world_position()
        col_top_z = col.get_top_z()
        col_min_x, col_max_x = col_pos[0], col_pos[0] + col.width
        col_min_y, col_max_y = col_pos[1], col_pos[1] + col.depth

        if not (seg_max[0] > col_min_x and seg_min[0] < col_max_x and
                seg_max[1] > col_min_y and seg_min[1] < col_max_y):
            continue

        if is_rotated:
            overlap_area = _compute_rotated_overlap(segment, col)
        else:
            overlap_x = max(0, min(seg_max[0], col_max_x) - max(seg_min[0], col_min_x))
            overlap_y = max(0, min(seg_max[1], col_max_y) - max(seg_min[1], col_min_y))
            overlap_area = overlap_x * overlap_y

        cell_area = col.width * col.depth
        if overlap_area < cell_area * 0.2:
            continue

        seg_bottom_at_col = _get_segment_bottom_z_at(segment, col_pos[0] + col.width/2, col_pos[1] + col.depth/2)
        if seg_bottom_at_col > col_top_z + 0.02:
            continue

        segment_footprint = segment.width * segment.depth
        weight_fraction = overlap_area / segment_footprint
        force = segment.mass * 9.81 * weight_fraction
        pressures[col.row, col.col] += force / overlap_area


def _compute_rotated_overlap(segment: Segment, col) -> float:
    """Estimate overlap area between rotated segment and column using sampling."""
    col_pos = col.get_world_position()

    # Sample grid on column (3x3)
    n_samples = 3
    inside_count = 0

    for i in range(n_samples):
        for j in range(n_samples):
            x = col_pos[0] + (i + 0.5) * col.width / n_samples
            y = col_pos[1] + (j + 0.5) * col.depth / n_samples

            if _point_inside_rotated_segment_xy(segment, x, y):
                inside_count += 1

    fraction = inside_count / (n_samples * n_samples)
    return fraction * col.width * col.depth


def _point_inside_rotated_segment_xy(segment: Segment, x: float, y: float) -> bool:
    """Check if (x, y) is inside the rotated segment's XY projection."""
    # Transform point to segment's local coordinate system
    R = segment.get_rotation_matrix()
    R_inv = R.T  # Rotation matrix inverse is transpose

    local_pt = R_inv @ (np.array([x, y, segment.position[2]]) - segment.position)

    half_dims = np.array(segment.dimensions) / 2
    return (abs(local_pt[0]) <= half_dims[0] and
            abs(local_pt[1]) <= half_dims[1])


def _get_segment_bottom_z_at(segment: Segment, x: float, y: float) -> float:
    """Get the Z coordinate of segment bottom at given (x, y) location."""
    if not hasattr(segment, 'rotation') or np.allclose(segment.rotation, 0):
        return segment.get_bottom_z()

    # For rotated segment, transform query point to local coords and find bottom Z
    R = segment.get_rotation_matrix()
    R_inv = R.T

    # Vector from segment center to query point (in world coords, ignoring Z)
    offset_world = np.array([x - segment.position[0], y - segment.position[1], 0])

    # Transform to local coords
    offset_local = R_inv @ offset_world

    # Check if point is within segment's XY footprint
    half_dims = np.array(segment.dimensions) / 2
    if abs(offset_local[0]) > half_dims[0] or abs(offset_local[1]) > half_dims[1]:
        # Point outside segment footprint, return center bottom
        return segment.get_bottom_z()

    # Bottom point in local coords at this XY
    local_bottom = np.array([offset_local[0], offset_local[1], -half_dims[2]])

    # Transform back to world
    world_bottom = segment.position + R @ local_bottom
    return world_bottom[2]


def get_pressure_heatmap(pressures: np.ndarray) -> np.ndarray:
    """Normalize pressures to 0-1 range for visualization."""
    if pressures.max() == 0:
        return pressures.copy()
    return pressures / pressures.max()
