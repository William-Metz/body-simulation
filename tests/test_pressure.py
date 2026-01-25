# tests/test_pressure.py
import numpy as np
from src.body import Body, Segment
from src.mattress import Mattress
from src.pressure import (
    calculate_pressure, calculate_segment_pressures, calculate_contact_points,
    get_pressure_heatmap, ContactPoint
)


def test_segment_pressures():
    """Calculate pressure per body segment."""
    mattress = Mattress(rows=8, cols=4, column_width=0.2, column_depth=0.2)
    mattress.set_all_heights(0.5)

    # Single segment resting on mattress
    segment = Segment(
        name="test_segment",
        dimensions=(0.3, 0.3, 0.1),
        mass=10.0,
        position=np.array([0.4, 0.4, 0.05])
    )

    pressures = calculate_segment_pressures([segment], mattress)

    # Should return dict with segment name
    assert "test_segment" in pressures
    # Should have non-zero pressure since resting on mattress
    assert pressures["test_segment"] > 0


def test_segment_pressures_multiple():
    """Calculate pressure for multiple body segments."""
    mattress = Mattress(rows=32, cols=16)
    mattress.set_all_heights(0.5)
    body = Body()

    pressures = calculate_segment_pressures(body.segments, mattress)

    # Should have entry for each segment
    assert len(pressures) == len(body.segments)
    # At least some segments should have pressure
    assert any(p > 0 for p in pressures.values())


def test_contact_points_basic():
    """Calculate contact points for a single segment."""
    mattress = Mattress(rows=8, cols=4, column_width=0.2, column_depth=0.2)
    mattress.set_all_heights(0.5)

    segment = Segment(
        name="test_segment",
        dimensions=(0.3, 0.3, 0.1),
        mass=10.0,
        position=np.array([0.4, 0.4, 0.05])
    )

    contact_points = calculate_contact_points([segment], mattress)

    # Should have some contact points
    assert len(contact_points) > 0
    # All contact points should have the segment name
    assert all(cp.segment_name == "test_segment" for cp in contact_points)
    # All contact points should have positive pressure
    assert all(cp.pressure > 0 for cp in contact_points)


def test_contact_points_wave_pattern():
    """Contact points should only appear where body touches mattress peaks."""
    mattress = Mattress(rows=16, cols=8, column_width=0.1, column_depth=0.1)
    max_physical_height = mattress.columns[0].max_physical_height  # 0.15m

    # Set alternating high/low pattern
    # High = 0.8 -> 0.12m, Low = 0.2 -> 0.03m
    for r in range(mattress.rows):
        for c in range(mattress.cols):
            height = 0.8 if r % 2 == 0 else 0.2
            mattress.get_column(r, c).set_height(height)

    high_z = 0.8 * max_physical_height  # 0.12m
    low_z = 0.2 * max_physical_height   # 0.03m

    # Segment positioned so bottom is at high column level (0.12m)
    # Segment height = 0.1, so center Z = bottom + height/2 = 0.12 + 0.05 = 0.17
    segment = Segment(
        name="test_segment",
        dimensions=(0.3, 0.5, 0.1),
        mass=10.0,
        position=np.array([0.4, 0.5, high_z + 0.05])  # Bottom at 0.12m
    )

    contact_points = calculate_contact_points([segment], mattress)

    # Should have contact points only at high mattress areas (not low)
    assert len(contact_points) > 0, "Should have some contact points"

    # All contact points should be at high Z (on peaks, not in valleys)
    for cp in contact_points:
        # Contact point Z should be near the high column height, not the low
        assert cp.position[2] > low_z + 0.02, f"Contact at {cp.position[2]} should be above low columns at {low_z}"


def test_pressure_single_segment():
    """A segment resting on columns should create pressure."""
    mattress = Mattress(rows=4, cols=4, column_width=0.2, column_depth=0.2)
    mattress.set_all_heights(0.5)

    # Single segment centered on mattress
    segment = Segment(
        name="test",
        dimensions=(0.3, 0.3, 0.1),
        mass=10.0,
        position=np.array([0.4, 0.4, 0.05])
    )

    pressures = calculate_pressure([segment], mattress)

    # Should have some non-zero pressure
    assert np.sum(pressures) > 0


def test_pressure_heatmap_shape():
    mattress = Mattress(rows=8, cols=4)
    mattress.set_all_heights(0.5)
    body = Body()

    pressures = calculate_pressure(body.segments, mattress)

    assert pressures.shape == (8, 4)


def test_no_pressure_when_floating():
    """Segment above columns should have no pressure."""
    mattress = Mattress(rows=4, cols=4, column_width=0.2, column_depth=0.2)
    mattress.set_all_heights(0.0)  # All columns down

    segment = Segment(
        name="test",
        dimensions=(0.3, 0.3, 0.1),
        mass=10.0,
        position=np.array([0.4, 0.4, 0.5])  # High above mattress
    )

    pressures = calculate_pressure([segment], mattress)

    assert np.allclose(pressures, 0)
