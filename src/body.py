"""Human body model with rigid segments."""
import numpy as np
from dataclasses import dataclass
from typing import Tuple, List, TYPE_CHECKING

if TYPE_CHECKING:
    from src.skeleton import Skeleton


@dataclass
class Segment:
    """A rigid body segment (box shape)."""
    name: str
    dimensions: Tuple[float, float, float]  # width (x), depth (y), height (z)
    mass: float  # kg
    position: np.ndarray  # center position (x, y, z)
    velocity: np.ndarray = None  # for settling animation
    rotation: np.ndarray = None  # Euler angles (rx, ry, rz) in radians

    def __post_init__(self):
        if self.velocity is None:
            self.velocity = np.zeros(3)
        if self.rotation is None:
            self.rotation = np.zeros(3)
        self.position = np.array(self.position, dtype=float)
        self.velocity = np.array(self.velocity, dtype=float)
        self.rotation = np.array(self.rotation, dtype=float)

    @property
    def width(self) -> float:
        return self.dimensions[0]

    @property
    def depth(self) -> float:
        return self.dimensions[1]

    @property
    def height(self) -> float:
        return self.dimensions[2]

    def get_rotation_matrix(self) -> np.ndarray:
        """Get 3x3 rotation matrix from Euler angles (XYZ order)."""
        rx, ry, rz = self.rotation

        # Rotation matrices for each axis
        cx, sx = np.cos(rx), np.sin(rx)
        cy, sy = np.cos(ry), np.sin(ry)
        cz, sz = np.cos(rz), np.sin(rz)

        Rx = np.array([[1, 0, 0],
                       [0, cx, -sx],
                       [0, sx, cx]])
        Ry = np.array([[cy, 0, sy],
                       [0, 1, 0],
                       [-sy, 0, cy]])
        Rz = np.array([[cz, -sz, 0],
                       [sz, cz, 0],
                       [0, 0, 1]])

        return Rz @ Ry @ Rx

    def get_bounding_box(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get (min_corner, max_corner) of axis-aligned bounding box."""
        half_dims = np.array(self.dimensions) / 2

        # Fast path for non-rotated segments
        if np.allclose(self.rotation, 0):
            min_corner = self.position - half_dims
            max_corner = self.position + half_dims
            return (min_corner, max_corner)

        # Generate 8 corners of the box in local coordinates
        corners = np.array([
            [-half_dims[0], -half_dims[1], -half_dims[2]],
            [+half_dims[0], -half_dims[1], -half_dims[2]],
            [-half_dims[0], +half_dims[1], -half_dims[2]],
            [+half_dims[0], +half_dims[1], -half_dims[2]],
            [-half_dims[0], -half_dims[1], +half_dims[2]],
            [+half_dims[0], -half_dims[1], +half_dims[2]],
            [-half_dims[0], +half_dims[1], +half_dims[2]],
            [+half_dims[0], +half_dims[1], +half_dims[2]],
        ])

        # Rotate and translate corners to world coordinates
        R = self.get_rotation_matrix()
        world_corners = (R @ corners.T).T + self.position

        return (world_corners.min(axis=0), world_corners.max(axis=0))

    def get_bottom_z(self) -> float:
        """Get the Z coordinate of the bottom of this segment."""
        if np.allclose(self.rotation, 0):
            return self.position[2] - self.height / 2
        # For rotated segments, return minimum Z from bounding box
        min_corner, _ = self.get_bounding_box()
        return min_corner[2]

    def set_bottom_z(self, z: float) -> None:
        """Set position so bottom is at given Z."""
        current_bottom = self.get_bottom_z()
        self.position[2] += z - current_bottom


@dataclass
class Body:
    """A human body composed of rigid segments in supine position."""
    segments: List[Segment] = None
    skeleton: 'Skeleton' = None  # Skeletal joint system

    def __post_init__(self):
        is_standard_body = self.segments is None
        if self.segments is None:
            self.segments = self._create_standard_body()
        # Only create skeleton for standard bodies (has all required segments)
        if self.skeleton is None and is_standard_body:
            self._create_skeleton()

    def _create_skeleton(self):
        """Create skeleton connecting segments with joints."""
        from src.skeleton import create_standard_skeleton
        seg_dict = {s.name: s for s in self.segments}
        # Only create if we have the required segments
        if "pelvis" in seg_dict and "torso" in seg_dict and "head" in seg_dict:
            self.skeleton = create_standard_skeleton(seg_dict)

    def _create_standard_body(self) -> List[Segment]:
        """Create a standard adult body in supine position.

        Body lies along Y axis (head at low Y, feet at high Y).
        X axis is left-right, Z axis is up.
        All positions are segment centers.
        """
        segments = []

        # Approximate dimensions and masses for average adult
        # Reference: biomechanics literature

        # Head (at y=0.1, start of body)
        segments.append(Segment(
            name="head",
            dimensions=(0.18, 0.22, 0.16),
            mass=5.0,
            position=np.array([0.4, 0.11, 0.08])
        ))

        # Torso (chest/upper back)
        segments.append(Segment(
            name="torso",
            dimensions=(0.35, 0.40, 0.20),
            mass=25.0,
            position=np.array([0.4, 0.42, 0.10])
        ))

        # Pelvis/hips
        segments.append(Segment(
            name="pelvis",
            dimensions=(0.35, 0.25, 0.18),
            mass=15.0,
            position=np.array([0.4, 0.75, 0.09])
        ))

        # Left upper arm
        segments.append(Segment(
            name="left_upper_arm",
            dimensions=(0.10, 0.28, 0.10),
            mass=2.5,
            position=np.array([0.15, 0.35, 0.05])
        ))

        # Right upper arm
        segments.append(Segment(
            name="right_upper_arm",
            dimensions=(0.10, 0.28, 0.10),
            mass=2.5,
            position=np.array([0.65, 0.35, 0.05])
        ))

        # Left forearm
        segments.append(Segment(
            name="left_forearm",
            dimensions=(0.08, 0.26, 0.08),
            mass=1.5,
            position=np.array([0.10, 0.60, 0.04])
        ))

        # Right forearm
        segments.append(Segment(
            name="right_forearm",
            dimensions=(0.08, 0.26, 0.08),
            mass=1.5,
            position=np.array([0.70, 0.60, 0.04])
        ))

        # Left thigh
        segments.append(Segment(
            name="left_thigh",
            dimensions=(0.15, 0.42, 0.15),
            mass=8.0,
            position=np.array([0.28, 1.05, 0.075])
        ))

        # Right thigh
        segments.append(Segment(
            name="right_thigh",
            dimensions=(0.15, 0.42, 0.15),
            mass=8.0,
            position=np.array([0.52, 1.05, 0.075])
        ))

        # Left lower leg
        segments.append(Segment(
            name="left_lower_leg",
            dimensions=(0.10, 0.40, 0.10),
            mass=3.5,
            position=np.array([0.28, 1.45, 0.05])
        ))

        # Right lower leg
        segments.append(Segment(
            name="right_lower_leg",
            dimensions=(0.10, 0.40, 0.10),
            mass=3.5,
            position=np.array([0.52, 1.45, 0.05])
        ))

        # Left foot
        segments.append(Segment(
            name="left_foot",
            dimensions=(0.10, 0.22, 0.06),
            mass=1.0,
            position=np.array([0.28, 1.70, 0.03])
        ))

        # Right foot
        segments.append(Segment(
            name="right_foot",
            dimensions=(0.10, 0.22, 0.06),
            mass=1.0,
            position=np.array([0.52, 1.70, 0.03])
        ))

        return segments

    def get_segment(self, name: str) -> Segment:
        """Get segment by name."""
        for seg in self.segments:
            if seg.name == name:
                return seg
        raise ValueError(f"Segment '{name}' not found")
