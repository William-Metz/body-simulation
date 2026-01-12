# tests/test_body.py
import numpy as np
from src.body import Segment, Body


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


def test_body_creation():
    body = Body()
    assert len(body.segments) > 0


def test_body_has_standard_parts():
    body = Body()
    names = [s.name for s in body.segments]
    assert "head" in names
    assert "torso" in names
    assert "pelvis" in names


def test_body_total_mass():
    body = Body()
    total = sum(s.mass for s in body.segments)
    # Average adult ~70kg
    assert 60 < total < 80


def test_body_supine_position():
    body = Body()
    # All segments should be lying down (low Z values)
    for seg in body.segments:
        assert seg.position[2] < 0.5  # Less than 50cm off ground
