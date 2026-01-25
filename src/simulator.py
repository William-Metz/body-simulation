"""Physics simulator for body settling on mattress."""
import numpy as np
from dataclasses import dataclass
from typing import Callable, Optional, TYPE_CHECKING

from src.body import Body, Segment
from src.mattress import Mattress

if TYPE_CHECKING:
    from src.skeleton import Joint


@dataclass
class Simulator:
    """Simulates body settling on mattress with simple gravity physics."""
    body: Body
    mattress: Mattress
    gravity: float = 9.81
    damping: float = 0.8  # Velocity damping per step
    dt: float = 0.016  # Time step (~60fps)
    articulation_enabled: bool = True  # Enable joint articulation
    joint_samples: int = 9  # Number of angles to sample per joint

    def settle(self, max_iterations: int = 200,
               on_step: Optional[Callable] = None) -> bool:
        """Run settling simulation until stable or max iterations.

        Args:
            max_iterations: Maximum simulation steps
            on_step: Optional callback called each step for animation

        Returns:
            True if settled to stable state, False if max iterations reached
        """
        for i in range(max_iterations):
            max_movement = self._step()

            if on_step:
                on_step(i, max_movement)

            # Check for stability
            if max_movement < 0.0001:  # Less than 0.1mm movement
                return True

        return False

    def _step(self) -> float:
        """Perform one simulation step. Returns max movement."""
        # Use articulation only if enabled and skeleton has valid root
        if (self.articulation_enabled and
            self.body.skeleton is not None and
            self.body.skeleton.root_segment in self.body.skeleton.segments):
            return self._step_articulated()
        else:
            return self._step_independent()

    def _step_independent(self) -> float:
        """Original: each segment settles independently."""
        max_movement = 0.0
        for segment in self.body.segments:
            movement = self._step_segment(segment)
            max_movement = max(max_movement, movement)
        return max_movement

    def _step_articulated(self) -> float:
        """Articulated: settle root, then propagate through joints, then ensure contact."""
        skeleton = self.body.skeleton
        max_movement = 0.0

        # Step 1: Settle root segment (pelvis) vertically
        root = skeleton.get_segment(skeleton.root_segment)
        root_movement = self._step_segment(root)
        max_movement = max(max_movement, root_movement)

        # Step 2: Propagate to children via joints (breadth-first)
        visited = {skeleton.root_segment}
        queue = list(skeleton.get_children(skeleton.root_segment))

        while queue:
            child_name = queue.pop(0)
            if child_name in visited:
                continue
            visited.add(child_name)

            joint = skeleton.get_joint_to_parent(child_name)
            if joint is not None:
                movement = self._solve_joint(joint)
                max_movement = max(max_movement, movement)

            # Add this segment's children to queue
            queue.extend(skeleton.get_children(child_name))

        return max_movement

    def _ensure_mattress_contact(self, segment: Segment) -> float:
        """Ensure segment is resting on mattress, not floating."""
        support_z = self._get_support_height(segment)
        bottom_z = segment.get_bottom_z()

        # If segment is floating above mattress, drop it down
        gap = bottom_z - support_z
        if gap > 0.001:  # More than 1mm gap
            # Move segment down to rest on mattress
            old_z = segment.position[2]
            segment.position[2] -= gap
            return abs(old_z - segment.position[2])

        return 0.0

    def _solve_joint(self, joint: 'Joint') -> float:
        """Find optimal angle for joint and position child segment."""
        skeleton = self.body.skeleton
        parent = skeleton.get_segment(joint.parent_segment)
        child = skeleton.get_segment(joint.child_segment)

        # Get parent's rotation matrix
        parent_R = parent.get_rotation_matrix()

        # Joint position in world space
        joint_world_pos = parent.position + parent_R @ joint.parent_anchor

        # Sample angles within joint limits
        angles = np.linspace(joint.angle_min, joint.angle_max, self.joint_samples)

        best_angle = joint.rest_angle
        best_energy = float('inf')
        best_position = child.position.copy()
        best_rotation = child.rotation.copy()

        for angle in angles:
            # Compute rotation matrix for this joint angle
            world_axis = parent_R @ joint.axis
            joint_R = self._axis_angle_to_matrix(world_axis, angle)

            # Child's rotation is joint rotation applied to parent rotation
            child_R = joint_R @ parent_R

            # Child's position: joint_pos - rotated child_anchor
            child_pos = joint_world_pos - child_R @ joint.child_anchor

            # Evaluate energy (how well does child contact mattress?)
            energy = self._compute_conforming_energy(child, child_pos, child_R, joint, angle)

            if energy < best_energy:
                best_energy = energy
                best_angle = angle
                best_position = child_pos.copy()
                best_rotation = self._matrix_to_euler(child_R)

        # Save original position for movement calculation
        original_position = child.position.copy()
        original_rotation = child.rotation.copy()

        # Apply best configuration
        child.position = best_position
        child.rotation = best_rotation
        joint.current_angle = best_angle

        # Note: Do NOT adjust child Z independently - this would break joint connectivity.
        # The joint angle optimization should find angles that allow mattress contact.

        # Calculate total movement from original
        movement = np.linalg.norm(child.position - original_position)
        movement += np.linalg.norm(child.rotation - original_rotation) * 0.1

        return movement

    def _axis_angle_to_matrix(self, axis: np.ndarray, angle: float) -> np.ndarray:
        """Convert axis-angle to rotation matrix (Rodrigues' formula)."""
        axis = axis / (np.linalg.norm(axis) + 1e-10)
        K = np.array([
            [0, -axis[2], axis[1]],
            [axis[2], 0, -axis[0]],
            [-axis[1], axis[0], 0]
        ])
        return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)

    def _matrix_to_euler(self, R: np.ndarray) -> np.ndarray:
        """Convert rotation matrix to Euler angles (XYZ order)."""
        sy = np.sqrt(R[0, 0]**2 + R[1, 0]**2)
        if sy > 1e-6:
            x = np.arctan2(R[2, 1], R[2, 2])
            y = np.arctan2(-R[2, 0], sy)
            z = np.arctan2(R[1, 0], R[0, 0])
        else:
            x = np.arctan2(-R[1, 2], R[1, 1])
            y = np.arctan2(-R[2, 0], sy)
            z = 0
        return np.array([x, y, z])

    def _compute_conforming_energy(self, segment: Segment, position: np.ndarray,
                                   rotation_matrix: np.ndarray, joint: 'Joint',
                                   angle: float) -> float:
        """Compute energy for segment configuration (lower = better contact).

        Rewards configurations where the segment bottom closely follows the mattress surface.
        """
        half_dims = np.array(segment.dimensions) / 2

        # Sample points along the bottom of the segment (not just corners)
        # This captures how well the segment follows the mattress contour
        bottom_samples = []
        for sy in np.linspace(-0.8, 0.8, 5):  # 5 points along length
            for sx in np.linspace(-0.8, 0.8, 3):  # 3 points across width
                bottom_samples.append(np.array([sx * half_dims[0], sy * half_dims[1], -half_dims[2]]))

        total_energy = 0.0

        for local_pt in bottom_samples:
            world_pt = position + rotation_matrix @ local_pt
            mattress_z = self._get_mattress_height_at(world_pt[0], world_pt[1])
            gap = world_pt[2] - mattress_z

            if gap < 0:
                # Penetration - heavy penalty
                total_energy += gap ** 2 * 100
            else:
                # Floating - want to minimize gap at ALL points, not just lowest
                total_energy += gap ** 2

        # Penalty for extreme angles (prefer neutral/rest pose) - reduced weight
        angle_penalty = joint.stiffness * 0.5 * (angle - joint.rest_angle) ** 2

        return total_energy + angle_penalty

    def _get_mattress_height_at(self, x: float, y: float) -> float:
        """Get mattress height at world coordinate (x, y)."""
        # Find column under this point
        col_idx = int(x / self.mattress.column_width)
        row_idx = int(y / self.mattress.column_depth)

        # Clamp to valid range
        col_idx = max(0, min(col_idx, self.mattress.cols - 1))
        row_idx = max(0, min(row_idx, self.mattress.rows - 1))

        return self.mattress.get_column(row_idx, col_idx).get_top_z()

    def _step_segment(self, segment: Segment) -> float:
        """Update one segment. Returns movement magnitude."""
        # Apply gravity
        segment.velocity[2] -= self.gravity * self.dt

        # Find support height from mattress
        support_z = self._get_support_height(segment)
        target_z = support_z + segment.height / 2

        # If segment would go below support, stop it
        new_z = segment.position[2] + segment.velocity[2] * self.dt

        if new_z - segment.height / 2 < support_z:
            # Hit the mattress
            segment.position[2] = target_z
            segment.velocity[2] = 0
        else:
            segment.position[2] = new_z

        # Apply damping
        segment.velocity *= self.damping

        return abs(segment.velocity[2] * self.dt)

    def _get_support_height(self, segment: Segment) -> float:
        """Get the highest column top that supports this segment."""
        seg_bbox = segment.get_bounding_box()
        seg_min, seg_max = seg_bbox

        max_support = 0.0

        for col in self.mattress.columns:
            col_pos = col.get_world_position()
            col_min_x = col_pos[0]
            col_max_x = col_pos[0] + col.width
            col_min_y = col_pos[1]
            col_max_y = col_pos[1] + col.depth

            # Check horizontal overlap
            if (seg_max[0] > col_min_x and seg_min[0] < col_max_x and
                seg_max[1] > col_min_y and seg_min[1] < col_max_y):
                col_top = col.get_top_z()
                max_support = max(max_support, col_top)

        return max_support

    def reset_body_position(self) -> None:
        """Reset body to initial floating position for re-settling."""
        for segment in self.body.segments:
            segment.position[2] += 0.1  # Lift slightly
            segment.velocity = np.zeros(3)
            if hasattr(segment, 'rotation'):
                segment.rotation = np.zeros(3)  # Reset rotation

        # Reset joint angles
        if self.body.skeleton is not None:
            for joint in self.body.skeleton.joints:
                joint.current_angle = joint.rest_angle
