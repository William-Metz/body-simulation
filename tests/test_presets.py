# tests/test_presets.py
import numpy as np
from src.presets import (
    get_preset_names,
    get_preset,
    flat_preset,
    alternating_preset,
    wave_preset,
    body_contour_preset,
)
from src.mattress import Mattress


def test_get_preset_names():
    names = get_preset_names()
    assert "flat" in names
    assert "alternating" in names
    assert "wave" in names
    assert "body_contour" in names


def test_flat_preset():
    mattress = Mattress(rows=4, cols=4)
    flat_preset(mattress, height=0.7)
    heights = mattress.get_heights_as_array()
    assert np.allclose(heights, 0.7)


def test_alternating_preset():
    mattress = Mattress(rows=4, cols=4)
    alternating_preset(mattress, low=0.3, high=0.7)
    heights = mattress.get_heights_as_array()
    # Should have both low and high values
    assert np.any(np.isclose(heights, 0.3))
    assert np.any(np.isclose(heights, 0.7))


def test_wave_preset():
    mattress = Mattress(rows=8, cols=4)
    wave_preset(mattress)
    heights = mattress.get_heights_as_array()
    # Should vary along rows (row 0 at sin(0)=0, row 1 at sin(pi/2)=1)
    assert not np.allclose(heights[0], heights[1])


def test_body_contour_preset():
    mattress = Mattress(rows=16, cols=8)
    body_contour_preset(mattress)
    heights = mattress.get_heights_as_array()
    # Should have variation
    assert heights.max() > heights.min()


def test_get_preset():
    mattress = Mattress(rows=4, cols=4)
    get_preset("flat")(mattress)
    heights = mattress.get_heights_as_array()
    assert np.allclose(heights, 0.5)  # Default flat height
