# tests/test_pressure.py
import numpy as np
from src.body import Body, Segment
from src.mattress import Mattress
from src.pressure import calculate_pressure, calculate_segment_pressures, get_pressure_heatmap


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
