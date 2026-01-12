# tests/test_integration.py
"""Integration tests for the full simulation pipeline."""
import numpy as np
from src.body import Body
from src.mattress import Mattress
from src.simulator import Simulator
from src.pressure import calculate_pressure
from src.presets import get_preset_names, get_preset


def test_full_simulation_pipeline():
    """Test complete flow: preset -> simulate -> pressure."""
    body = Body()
    mattress = Mattress(rows=16, cols=8)
    simulator = Simulator(body, mattress)

    # Apply preset
    get_preset("body_contour")(mattress)

    # Simulate settling
    settled = simulator.settle(max_iterations=200)
    assert settled

    # Calculate pressure
    pressures = calculate_pressure(body.segments, mattress)

    # Should have reasonable pressure distribution
    assert pressures.shape == (16, 8)
    assert pressures.max() > 0  # Some pressure exists
    assert np.sum(pressures > 0) > 10  # Multiple columns have pressure


def test_all_presets_work():
    """Verify all presets can be applied without error."""
    body = Body()
    mattress = Mattress(rows=16, cols=8)
    simulator = Simulator(body, mattress)

    for preset_name in get_preset_names():
        # Apply preset
        get_preset(preset_name)(mattress)

        # Simulate
        simulator.reset_body_position()
        settled = simulator.settle(max_iterations=100)

        # Should settle
        assert settled, f"Preset {preset_name} did not settle"

        # Should have valid heights
        heights = mattress.get_heights_as_array()
        assert heights.min() >= 0
        assert heights.max() <= 1


def test_pressure_changes_with_preset():
    """Different presets should produce different pressure distributions."""
    body = Body()
    mattress = Mattress(rows=16, cols=8)
    simulator = Simulator(body, mattress)

    # Flat preset
    get_preset("flat")(mattress)
    simulator.settle()
    pressure_flat = calculate_pressure(body.segments, mattress).copy()

    # Body contour preset
    simulator.reset_body_position()
    get_preset("body_contour")(mattress)
    simulator.settle()
    pressure_contour = calculate_pressure(body.segments, mattress).copy()

    # Pressures should differ
    assert not np.allclose(pressure_flat, pressure_contour)
