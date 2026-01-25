"""Pressure calculation on body tissue from mattress contact."""
import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass

from src.body import Segment
from src.mattress import Mattress


@dataclass
class ContactPoint:
    """A point on the body surface in contact with the mattress."""
    position: np.ndarray  # World position (x, y, z)
    pressure: float       # Pressure in Pascals
    segment_name: str     # Which segment this point belongs to
    patch_size: Tuple[float, float] = (0.005, 0.005)  # Width, depth of this patch


def calculate_contact_points(segments: List[Segment], mattress: Mattress,
                             patch_size: float = 0.005) -> List[ContactPoint]:
    """Calculate pressure at sampled contact points on body surface.

    Returns a list of ContactPoint objects representing actual contact
    locations with their local pressure values.

    Args:
        segments: Body segments to analyze
        mattress: Mattress to check contact against
        patch_size: Size of each contact patch in meters (default 5mm)
    """
    contact_points = []
    contact_tolerance = 0.02  # 2cm

    for segment in segments:
        points = _sample_segment_contact_points(segment, mattress, contact_tolerance, patch_size)
        contact_points.extend(points)

    return contact_points


def _sample_segment_contact_points(segment: Segment, mattress: Mattress,
                                    contact_tolerance: float,
                                    patch_size: float) -> List[ContactPoint]:
    """Sample contact points on a segment's bottom surface using a dense grid."""
    contact_points = []

    half_w = segment.width / 2
    half_d = segment.depth / 2
    half_h = segment.height / 2

    # Calculate grid dimensions based on patch size (no gaps)
    grid_cols = max(1, int(np.ceil(segment.width / patch_size)))
    grid_rows = max(1, int(np.ceil(segment.depth / patch_size)))

    # Actual patch size to fit segment exactly
    actual_patch_w = segment.width / grid_cols
    actual_patch_d = segment.depth / grid_rows

    # Check if segment is rotated
    is_rotated = hasattr(segment, 'rotation') and not np.allclose(segment.rotation, 0)
    R = segment.get_rotation_matrix() if is_rotated else np.eye(3)

    # Sample dense grid on segment's bottom surface (in local coordinates)
    for i in range(grid_cols):
        for j in range(grid_rows):
            # Local coordinates on bottom surface (center of each patch)
            local_x = -half_w + (i + 0.5) * actual_patch_w
            local_y = -half_d + (j + 0.5) * actual_patch_d
            local_z = -half_h  # Bottom of segment

            local_pt = np.array([local_x, local_y, local_z])

            # Transform to world coordinates
            world_pt = segment.position + R @ local_pt

            # Find which mattress column this point is over
            col_idx = int(world_pt[0] / mattress.column_width)
            row_idx = int(world_pt[1] / mattress.column_depth)

            # Check bounds
            if col_idx < 0 or col_idx >= mattress.cols or row_idx < 0 or row_idx >= mattress.rows:
                continue

            col = mattress.get_column(row_idx, col_idx)
            col_top_z = col.get_top_z()

            # Check if this point is in contact with the mattress
            if world_pt[2] <= col_top_z + contact_tolerance:
                # Calculate local pressure at this point
                segment_footprint = segment.width * segment.depth
                pressure = (segment.mass * 9.81) / segment_footprint

                # Store the contact point with its patch dimensions
                contact_pos = np.array([world_pt[0], world_pt[1], col_top_z + 0.001])

                contact_points.append(ContactPoint(
                    position=contact_pos,
                    pressure=pressure,
                    segment_name=segment.name,
                    patch_size=(actual_patch_w, actual_patch_d)
                ))

    return contact_points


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
    contact_tolerance = 0.02  # 2cm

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

        if is_rotated:
            # For rotated segments, compute overlap considering both XY and Z contact
            overlap_area = _compute_rotated_overlap(segment, col, contact_tolerance)
            if overlap_area < 1e-6:
                continue
        else:
            # For non-rotated segments, AABB overlap is the true overlap
            # Check if segment bottom is at column top (uniform Z for non-rotated)
            seg_bottom_z = segment.get_bottom_z()
            if seg_bottom_z > col_top_z + contact_tolerance:
                continue  # Segment floating above column

            # Calculate actual overlap within segment footprint
            seg_center = segment.position
            seg_half_w, seg_half_d = segment.width / 2, segment.depth / 2
            seg_min_x = seg_center[0] - seg_half_w
            seg_max_x = seg_center[0] + seg_half_w
            seg_min_y = seg_center[1] - seg_half_d
            seg_max_y = seg_center[1] + seg_half_d

            overlap_x = max(0, min(seg_max_x, col_max_x) - max(seg_min_x, col_min_x))
            overlap_y = max(0, min(seg_max_y, col_max_y) - max(seg_min_y, col_min_y))
            overlap_area = overlap_x * overlap_y

            if overlap_area < 1e-6:
                continue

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
    contact_tolerance = 0.02  # 2cm

    for col in mattress.columns:
        col_pos = col.get_world_position()
        col_top_z = col.get_top_z()
        col_min_x, col_max_x = col_pos[0], col_pos[0] + col.width
        col_min_y, col_max_y = col_pos[1], col_pos[1] + col.depth

        if not (seg_max[0] > col_min_x and seg_min[0] < col_max_x and
                seg_max[1] > col_min_y and seg_min[1] < col_max_y):
            continue

        if is_rotated:
            # For rotated segments, compute overlap with Z contact check
            overlap_area = _compute_rotated_overlap(segment, col, contact_tolerance)
            if overlap_area < 1e-6:
                continue
        else:
            # For non-rotated segments, check Z contact first
            seg_bottom_z = segment.get_bottom_z()
            if seg_bottom_z > col_top_z + contact_tolerance:
                continue

            # Calculate overlap using actual segment footprint
            seg_center = segment.position
            seg_half_w, seg_half_d = segment.width / 2, segment.depth / 2
            seg_min_x = seg_center[0] - seg_half_w
            seg_max_x = seg_center[0] + seg_half_w
            seg_min_y = seg_center[1] - seg_half_d
            seg_max_y = seg_center[1] + seg_half_d

            overlap_x = max(0, min(seg_max_x, col_max_x) - max(seg_min_x, col_min_x))
            overlap_y = max(0, min(seg_max_y, col_max_y) - max(seg_min_y, col_min_y))
            overlap_area = overlap_x * overlap_y

            cell_area = col.width * col.depth
            if overlap_area < cell_area * 0.2:
                continue

        segment_footprint = segment.width * segment.depth
        weight_fraction = overlap_area / segment_footprint
        force = segment.mass * 9.81 * weight_fraction
        pressures[col.row, col.col] += force / overlap_area


def _compute_rotated_overlap(segment: Segment, col, contact_tolerance: float = 0.02) -> float:
    """Estimate overlap area between rotated segment and column using sampling.

    Only counts points where the segment is actually in contact with the column
    (not just XY overlap, but also Z contact).
    """
    col_pos = col.get_world_position()
    col_top_z = col.get_top_z()

    # Sample grid on column (3x3)
    n_samples = 3
    contact_count = 0

    for i in range(n_samples):
        for j in range(n_samples):
            x = col_pos[0] + (i + 0.5) * col.width / n_samples
            y = col_pos[1] + (j + 0.5) * col.depth / n_samples

            # Check XY containment
            if not _point_inside_rotated_segment_xy(segment, x, y):
                continue

            # Check Z contact - segment bottom must be near column top
            seg_bottom_z = _get_segment_bottom_z_at(segment, x, y)
            if seg_bottom_z <= col_top_z + contact_tolerance:
                contact_count += 1

    fraction = contact_count / (n_samples * n_samples)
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
    """Get the Z coordinate of segment bottom at given (x, y) location.

    Returns infinity if the point is outside the segment's XY footprint,
    indicating no contact is possible at this location.
    """
    if not hasattr(segment, 'rotation') or np.allclose(segment.rotation, 0):
        # For non-rotated segments, check if point is within footprint
        half_w, half_d = segment.width / 2, segment.depth / 2
        if (abs(x - segment.position[0]) > half_w or
            abs(y - segment.position[1]) > half_d):
            return float('inf')  # Point outside footprint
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
        # Point outside segment footprint - no contact possible here
        return float('inf')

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
