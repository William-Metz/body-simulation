# tests/test_body.py
import numpy as np
from src.body import Segment


def test_segment_creation():
    seg = Segment(
        name="torso",
        dimensions=(0.4, 0.3, 0.2),  # width, depth, height
        mass=25.0,
        position=np.array([0.0, 0.0, 0.0])
    )
    assert seg.name == "torso"
    assert seg.mass == 25.0


def test_segment_bounding_box():
    seg = Segment(
        name="torso",
        dimensions=(0.4, 0.3, 0.2),
        mass=25.0,
        position=np.array([0.2, 0.15, 0.1])  # center position
    )
    bbox = seg.get_bounding_box()
    # min corner
    assert np.allclose(bbox[0], [0.0, 0.0, 0.0])
    # max corner
    assert np.allclose(bbox[1], [0.4, 0.3, 0.2])


def test_segment_bottom_z():
    seg = Segment(
        name="arm",
        dimensions=(0.1, 0.3, 0.1),
        mass=3.0,
        position=np.array([0.0, 0.0, 0.15])  # center at z=0.15
    )
    assert np.isclose(seg.get_bottom_z(), 0.1)  # center - height/2
