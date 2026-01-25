# tests/test_articulation.py
"""Tests for articulated body simulation."""
import numpy as np
from src.body import Body
from src.mattress import Mattress
from src.simulator import Simulator
from src.pressure import calculate_pressure
from src.presets import get_preset


def test_articulated_settling():
    """Body should settle with articulation enabled."""
    body = Body()
    mattress = Mattress(rows=16, cols=8)
    get_preset("body_contour")(mattress)

    sim = Simulator(body, mattress, articulation_enabled=True)
    settled = sim.settle(max_iterations=200)

    assert settled


def test_articulation_disabled():
    """Simulation should work with articulation disabled."""
    body = Body()
    mattress = Mattress(rows=16, cols=8)

    sim = Simulator(body, mattress, articulation_enabled=False)
    settled = sim.settle(max_iterations=200)

    assert settled


def test_conforming_to_contoured_surface():
    """Body should conform to mattress contour (different Z positions)."""
    body = Body()
    mattress = Mattress(rows=32, cols=16, column_width=0.05, column_depth=0.05)

    # Create a surface with significant variation (high at head, low in middle, high at feet)
    heights = np.zeros((32, 16))
    for r in range(32):
        if r < 5:  # Head area - raised
            heights[r, :] = 0.7
        elif r < 15:  # Upper body - lower
            heights[r, :] = 0.4
        elif r < 20:  # Pelvis - raised
            heights[r, :] = 0.6
        else:  # Legs - medium
            heights[r, :] = 0.5
    mattress.set_heights_from_array(heights)

    sim = Simulator(body, mattress, articulation_enabled=True)
    sim.settle(max_iterations=300)

    # Get head and pelvis positions
    head = body.get_segment("head")
    pelvis = body.get_segment("pelvis")

    # They should have different Z positions due to mattress contour
    # (not testing exact values, just that articulation affects position)
    assert head.position[2] != pelvis.position[2] or not np.allclose(head.rotation, 0)


def test_joint_angles_within_limits():
    """Joint angles should stay within their limits."""
    body = Body()
    mattress = Mattress(rows=32, cols=16, column_width=0.05, column_depth=0.05)

    # Create extreme wave pattern
    heights = np.zeros((32, 16))
    for r in range(32):
        heights[r, :] = 0.3 + 0.4 * np.sin(r / 8 * np.pi)
    mattress.set_heights_from_array(heights)

    sim = Simulator(body, mattress, articulation_enabled=True)
    sim.settle(max_iterations=200)

    # Check all joint angles are within limits
    skeleton = body.skeleton
    for joint in skeleton.joints:
        assert joint.angle_min <= joint.current_angle <= joint.angle_max, \
            f"Joint {joint.name} angle {joint.current_angle} outside limits [{joint.angle_min}, {joint.angle_max}]"


def test_pressure_with_articulation():
    """Pressure calculation should work with articulated body."""
    body = Body()
    mattress = Mattress(rows=32, cols=16, column_width=0.05, column_depth=0.05)
    get_preset("body_contour")(mattress)

    sim = Simulator(body, mattress, articulation_enabled=True)
    sim.settle(max_iterations=200)

    pressures = calculate_pressure(body.segments, mattress)

    # Should have valid pressure distribution
    assert pressures.shape == (32, 16)
    assert pressures.max() > 0  # Some pressure exists
    assert np.sum(pressures > 0) > 20  # Multiple cells have pressure


def test_reset_clears_rotation():
    """Reset should clear segment rotations."""
    body = Body()
    mattress = Mattress(rows=16, cols=8)

    sim = Simulator(body, mattress, articulation_enabled=True)

    # Manually set a rotation
    body.get_segment("head").rotation = np.array([0.1, 0.2, 0.3])

    # Reset
    sim.reset_body_position()

    # Rotation should be cleared
    assert np.allclose(body.get_segment("head").rotation, 0)
