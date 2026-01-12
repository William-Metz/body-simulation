"""Physics simulator for body settling on mattress."""
import numpy as np
from dataclasses import dataclass
from typing import Callable, Optional

from src.body import Body, Segment
from src.mattress import Mattress


@dataclass
class Simulator:
    """Simulates body settling on mattress with simple gravity physics."""
    body: Body
    mattress: Mattress
    gravity: float = 9.81
    damping: float = 0.8  # Velocity damping per step
    dt: float = 0.016  # Time step (~60fps)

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
        max_movement = 0.0

        for segment in self.body.segments:
            movement = self._step_segment(segment)
            max_movement = max(max_movement, movement)

        return max_movement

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
