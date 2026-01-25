# tests/test_skeleton.py
"""Tests for skeleton and joint system."""
import numpy as np
from src.body import Body, Segment
from src.skeleton import Joint, Skeleton, create_standard_skeleton


def test_joint_creation():
    """Test basic joint creation."""
    joint = Joint(
        name="test_joint",
        parent_segment="torso",
        child_segment="head",
        parent_anchor=np.array([0, 0, 0.1]),
        child_anchor=np.array([0, 0, -0.08]),
        axis=np.array([1, 0, 0]),
    )
    assert joint.name == "test_joint"
    assert np.allclose(joint.axis, [1, 0, 0])
    assert joint.angle_min == -0.5
    assert joint.angle_max == 0.5


def test_joint_axis_normalized():
    """Joint axis should be normalized."""
    joint = Joint(
        name="test",
        parent_segment="a",
        child_segment="b",
        parent_anchor=np.array([0, 0, 0]),
        child_anchor=np.array([0, 0, 0]),
        axis=np.array([3, 4, 0]),  # Not normalized
    )
    assert np.isclose(np.linalg.norm(joint.axis), 1.0)


def test_skeleton_hierarchy():
    """Test skeleton builds correct hierarchy."""
    body = Body()
    skeleton = body.skeleton

    assert skeleton is not None
    assert skeleton.root_segment == "pelvis"

    # Torso should be child of pelvis (via lower_back joint)
    pelvis_children = skeleton.get_children("pelvis")
    assert "torso" in pelvis_children

    # Head should be child of torso (via neck joint)
    torso_children = skeleton.get_children("torso")
    assert "head" in torso_children


def test_skeleton_parent_lookup():
    """Test parent lookup works."""
    body = Body()
    skeleton = body.skeleton

    # Head's parent should be torso
    assert skeleton.get_parent("head") == "torso"

    # Torso's parent should be pelvis
    assert skeleton.get_parent("torso") == "pelvis"

    # Pelvis has no parent (it's root)
    assert skeleton.get_parent("pelvis") is None


def test_skeleton_joint_lookup():
    """Test joint-to-parent lookup."""
    body = Body()
    skeleton = body.skeleton

    # Head's joint to parent should be "neck"
    neck_joint = skeleton.get_joint_to_parent("head")
    assert neck_joint is not None
    assert neck_joint.name == "neck"

    # Pelvis has no joint (it's root)
    assert skeleton.get_joint_to_parent("pelvis") is None


def test_segment_rotation():
    """Test segment rotation matrix calculation."""
    seg = Segment(
        name="test",
        dimensions=(0.2, 0.3, 0.1),
        mass=5.0,
        position=np.array([0, 0, 0.05])
    )
    seg.rotation = np.array([0.1, 0, 0])  # ~5.7 degree pitch

    R = seg.get_rotation_matrix()
    assert R.shape == (3, 3)

    # Rotation matrix should be orthogonal
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-6)

    # Determinant should be 1 (proper rotation)
    assert np.isclose(np.linalg.det(R), 1.0)


def test_segment_rotated_bounding_box():
    """Test bounding box calculation for rotated segment."""
    seg = Segment(
        name="test",
        dimensions=(0.2, 0.3, 0.1),
        mass=5.0,
        position=np.array([0, 0, 0.05])
    )

    # Non-rotated bounding box
    min1, max1 = seg.get_bounding_box()

    # Apply 45 degree rotation about Z axis
    seg.rotation = np.array([0, 0, np.pi/4])
    min2, max2 = seg.get_bounding_box()

    # Rotated bounding box should be larger in X and Y
    assert max2[0] - min2[0] > max1[0] - min1[0]
    assert max2[1] - min2[1] > max1[1] - min1[1]


def test_create_standard_skeleton():
    """Test standard skeleton creation."""
    body = Body()
    seg_dict = {s.name: s for s in body.segments}

    skeleton = create_standard_skeleton(seg_dict)

    assert skeleton is not None
    assert len(skeleton.joints) == 12  # neck, lower_back, 2 hips, 2 knees, 2 ankles, 2 shoulders, 2 elbows
