"""Skeletal joint system for articulated body."""
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from src.body import Segment


@dataclass
class Joint:
    """A rotational joint connecting two segments."""
    name: str
    parent_segment: str
    child_segment: str
    parent_anchor: np.ndarray  # Local offset in parent frame where joint attaches
    child_anchor: np.ndarray   # Local offset in child frame where joint attaches
    axis: np.ndarray           # Rotation axis (in parent frame)
    angle_min: float = -0.5    # Min angle in radians (~-30 degrees)
    angle_max: float = 0.5     # Max angle in radians (~+30 degrees)
    rest_angle: float = 0.0    # Preferred resting angle
    stiffness: float = 0.1     # Resistance to bending (penalty for deviation from rest)
    current_angle: float = 0.0 # Current joint angle

    def __post_init__(self):
        self.parent_anchor = np.array(self.parent_anchor, dtype=float)
        self.child_anchor = np.array(self.child_anchor, dtype=float)
        self.axis = np.array(self.axis, dtype=float)
        # Normalize axis
        norm = np.linalg.norm(self.axis)
        if norm > 0:
            self.axis = self.axis / norm


@dataclass
class Skeleton:
    """Hierarchical skeleton connecting body segments via joints."""
    segments: Dict[str, 'Segment']
    joints: List[Joint] = field(default_factory=list)
    root_segment: str = "pelvis"

    # Internal lookup tables (built in __post_init__)
    _children: Dict[str, List[str]] = field(default_factory=dict, init=False, repr=False)
    _parent: Dict[str, Optional[str]] = field(default_factory=dict, init=False, repr=False)
    _joint_for_segment: Dict[str, Optional[Joint]] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self):
        self._build_hierarchy()

    def _build_hierarchy(self):
        """Build parent-child lookup tables from joint definitions."""
        self._children = {name: [] for name in self.segments}
        self._parent = {name: None for name in self.segments}
        self._joint_for_segment = {name: None for name in self.segments}

        for joint in self.joints:
            if joint.parent_segment in self._children:
                self._children[joint.parent_segment].append(joint.child_segment)
            if joint.child_segment in self._parent:
                self._parent[joint.child_segment] = joint.parent_segment
                self._joint_for_segment[joint.child_segment] = joint

    def get_children(self, segment_name: str) -> List[str]:
        """Get names of child segments connected to this segment."""
        return self._children.get(segment_name, [])

    def get_parent(self, segment_name: str) -> Optional[str]:
        """Get name of parent segment, or None if root."""
        return self._parent.get(segment_name)

    def get_joint_to_parent(self, segment_name: str) -> Optional[Joint]:
        """Get the joint connecting this segment to its parent."""
        return self._joint_for_segment.get(segment_name)

    def get_segment(self, name: str) -> 'Segment':
        """Get segment by name."""
        return self.segments[name]


def create_standard_skeleton(segments: Dict[str, 'Segment']) -> Skeleton:
    """Create a standard skeleton with anatomically-based joints.

    Joint angles are for pitch (rotation about X axis) which is the primary
    bending direction for a supine body conforming to a mattress.
    """
    joints = [
        # Spine joints - anchors adjusted for flat lying
        Joint(
            name="neck",
            parent_segment="torso",
            child_segment="head",
            parent_anchor=np.array([0, -0.18, -0.02]),  # Near bottom of torso (head end)
            child_anchor=np.array([0, 0.08, 0.0]),      # At head center
            axis=np.array([1, 0, 0]),  # Pitch axis (nod)
            angle_min=-0.3,  # ~-17 degrees (chin toward chest)
            angle_max=0.25,  # ~+14 degrees (head back)
            stiffness=0.15,
        ),
        Joint(
            name="lower_back",
            parent_segment="pelvis",
            child_segment="torso",
            parent_anchor=np.array([0, -0.10, 0.02]),  # Slightly above pelvis center
            child_anchor=np.array([0, 0.18, 0.0]),     # At torso center
            axis=np.array([1, 0, 0]),  # Pitch axis
            angle_min=-0.25,  # Flexion (curling up)
            angle_max=0.35,   # Extension (arching back)
            stiffness=0.12,
        ),

        # Hip joints - wider range for conforming to steep surfaces
        Joint(
            name="left_hip",
            parent_segment="pelvis",
            child_segment="left_thigh",
            parent_anchor=np.array([-0.10, 0.10, -0.015]),
            child_anchor=np.array([0, -0.19, 0.0]),
            axis=np.array([1, 0, 0]),  # Flexion/extension
            angle_min=-0.35,  # ~-20° extension
            angle_max=0.7,    # ~40° flexion
            stiffness=0.05,   # Lower stiffness for easier conforming
        ),
        Joint(
            name="right_hip",
            parent_segment="pelvis",
            child_segment="right_thigh",
            parent_anchor=np.array([0.10, 0.10, -0.015]),
            child_anchor=np.array([0, -0.19, 0.0]),
            axis=np.array([1, 0, 0]),
            angle_min=-0.35,
            angle_max=0.7,
            stiffness=0.05,
        ),

        # Knee joints - wider range for conforming
        Joint(
            name="left_knee",
            parent_segment="left_thigh",
            child_segment="left_lower_leg",
            parent_anchor=np.array([0, 0.19, -0.025]),
            child_anchor=np.array([0, -0.18, 0.0]),
            axis=np.array([1, 0, 0]),
            angle_min=-0.2,   # Slight hyperextension allowed
            angle_max=0.8,    # ~45° bend
            stiffness=0.04,
        ),
        Joint(
            name="right_knee",
            parent_segment="right_thigh",
            child_segment="right_lower_leg",
            parent_anchor=np.array([0, 0.19, -0.025]),
            child_anchor=np.array([0, -0.18, 0.0]),
            axis=np.array([1, 0, 0]),
            angle_min=-0.2,
            angle_max=0.8,
            stiffness=0.04,
        ),

        # Ankle joints - lower joint for flat lying
        Joint(
            name="left_ankle",
            parent_segment="left_lower_leg",
            child_segment="left_foot",
            parent_anchor=np.array([0, 0.18, -0.02]),   # At bottom of lower leg
            child_anchor=np.array([0, -0.08, 0.0]),
            axis=np.array([1, 0, 0]),
            angle_min=-0.35,  # Plantar flexion (point toes)
            angle_max=0.25,   # Dorsiflexion (toes up)
            stiffness=0.05,
        ),
        Joint(
            name="right_ankle",
            parent_segment="right_lower_leg",
            child_segment="right_foot",
            parent_anchor=np.array([0, 0.18, -0.02]),
            child_anchor=np.array([0, -0.08, 0.0]),
            axis=np.array([1, 0, 0]),
            angle_min=-0.35,
            angle_max=0.25,
            stiffness=0.05,
        ),

        # Shoulder joints - balanced Z for arms to rest on mattress
        Joint(
            name="left_shoulder",
            parent_segment="torso",
            child_segment="left_upper_arm",
            parent_anchor=np.array([-0.16, 0.05, -0.04]),  # Slightly below torso center
            child_anchor=np.array([0.0, -0.12, 0.0]),
            axis=np.array([0, 1, 0]),  # Rotation about body length axis
            angle_min=-0.25,
            angle_max=0.25,
            stiffness=0.06,
        ),
        Joint(
            name="right_shoulder",
            parent_segment="torso",
            child_segment="right_upper_arm",
            parent_anchor=np.array([0.16, 0.05, -0.04]),
            child_anchor=np.array([0.0, -0.12, 0.0]),
            axis=np.array([0, 1, 0]),
            angle_min=-0.25,
            angle_max=0.25,
            stiffness=0.06,
        ),

        # Elbow joints
        Joint(
            name="left_elbow",
            parent_segment="left_upper_arm",
            child_segment="left_forearm",
            parent_anchor=np.array([0, 0.12, -0.01]),
            child_anchor=np.array([0, -0.11, 0.0]),
            axis=np.array([1, 0, 0]),
            angle_min=0.0,    # Can't hyperextend
            angle_max=0.4,    # Slight bend
            stiffness=0.05,
        ),
        Joint(
            name="right_elbow",
            parent_segment="right_upper_arm",
            child_segment="right_forearm",
            parent_anchor=np.array([0, 0.12, -0.01]),
            child_anchor=np.array([0, -0.11, 0.0]),
            axis=np.array([1, 0, 0]),
            angle_min=0.0,
            angle_max=0.4,
            stiffness=0.05,
        ),
    ]

    return Skeleton(segments=segments, joints=joints, root_segment="pelvis")
