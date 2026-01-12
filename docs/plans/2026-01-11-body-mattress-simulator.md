# Body-Mattress Pressure Simulator Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build an interactive Python simulator to visualize how a human body responds to configurable air mattress column heights, displaying pressure distribution for bedsore prevention research.

**Architecture:** Three-layer design with Body model (rigid segments), Mattress model (configurable grid of columns with continuous heights), and Simulator engine (gravity settling + pressure calculation). PyVista handles 3D visualization with preset-based controls.

**Tech Stack:** Python 3.10+, PyVista (3D visualization), NumPy (physics/data), pytest (testing)

---

## Task 1: Project Setup

**Files:**
- Create: `requirements.txt`
- Create: `src/__init__.py`
- Create: `tests/__init__.py`
- Create: `main.py` (placeholder)

**Step 1: Create requirements.txt**

```
numpy>=1.24.0
pyvista>=0.43.0
pytest>=7.4.0
```

**Step 2: Create package init files**

Create empty `src/__init__.py` and `tests/__init__.py`.

**Step 3: Create placeholder main.py**

```python
"""Body-Mattress Pressure Simulator - Entry Point."""


def main():
    print("Body-Mattress Simulator - Coming Soon")


if __name__ == "__main__":
    main()
```

**Step 4: Verify setup**

Run: `python main.py`
Expected: "Body-Mattress Simulator - Coming Soon"

**Step 5: Commit**

```bash
git add .
git commit -m "chore: initial project setup with dependencies"
```

---

## Task 2: Mattress Column Model

**Files:**
- Create: `src/mattress.py`
- Create: `tests/test_mattress.py`

**Step 1: Write failing test for Column class**

```python
# tests/test_mattress.py
import numpy as np
from src.mattress import Column


def test_column_initial_height():
    col = Column(row=0, col=0, width=0.1, depth=0.1)
    assert col.height == 0.5  # Default 50%


def test_column_set_height_clamps():
    col = Column(row=0, col=0, width=0.1, depth=0.1)
    col.set_height(1.5)
    assert col.height == 1.0
    col.set_height(-0.5)
    assert col.height == 0.0


def test_column_world_position():
    col = Column(row=2, col=3, width=0.1, depth=0.1)
    pos = col.get_world_position()
    assert np.isclose(pos[0], 0.3)  # col * width
    assert np.isclose(pos[1], 0.2)  # row * depth
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_mattress.py -v`
Expected: FAIL with "cannot import name 'Column'"

**Step 3: Write minimal Column implementation**

```python
# src/mattress.py
"""Mattress model with configurable grid of columns."""
import numpy as np
from dataclasses import dataclass, field


@dataclass
class Column:
    """A single air column in the mattress grid."""
    row: int
    col: int
    width: float
    depth: float
    height: float = 0.5  # 0.0 to 1.0, default 50%
    max_physical_height: float = 0.15  # 15cm max rise

    def set_height(self, value: float) -> None:
        """Set height, clamping to valid range."""
        self.height = max(0.0, min(1.0, value))

    def get_world_position(self) -> np.ndarray:
        """Get the (x, y) center position of this column in world coordinates."""
        x = self.col * self.width
        y = self.row * self.depth
        return np.array([x, y])

    def get_top_z(self) -> float:
        """Get the Z coordinate of the top of this column."""
        return self.height * self.max_physical_height
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/test_mattress.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add src/mattress.py tests/test_mattress.py
git commit -m "feat: add Column class for mattress grid"
```

---

## Task 3: Mattress Grid Model

**Files:**
- Modify: `src/mattress.py`
- Modify: `tests/test_mattress.py`

**Step 1: Write failing test for Mattress class**

Add to `tests/test_mattress.py`:

```python
from src.mattress import Mattress


def test_mattress_default_grid():
    mattress = Mattress()
    assert mattress.rows == 16
    assert mattress.cols == 8
    assert len(mattress.columns) == 16 * 8


def test_mattress_custom_grid():
    mattress = Mattress(rows=4, cols=8)
    assert mattress.rows == 4
    assert mattress.cols == 8


def test_mattress_get_column():
    mattress = Mattress(rows=4, cols=4)
    col = mattress.get_column(2, 3)
    assert col.row == 2
    assert col.col == 3


def test_mattress_set_all_heights():
    mattress = Mattress(rows=2, cols=2)
    mattress.set_all_heights(0.75)
    for col in mattress.columns:
        assert col.height == 0.75


def test_mattress_dimensions():
    mattress = Mattress(rows=16, cols=8, column_width=0.1, column_depth=0.1)
    assert np.isclose(mattress.total_width, 0.8)
    assert np.isclose(mattress.total_depth, 1.6)
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_mattress.py::test_mattress_default_grid -v`
Expected: FAIL with "cannot import name 'Mattress'"

**Step 3: Write Mattress implementation**

Add to `src/mattress.py`:

```python
@dataclass
class Mattress:
    """A grid of air columns forming the mattress surface."""
    rows: int = 16  # Along body length (head to toe)
    cols: int = 8   # Across body width
    column_width: float = 0.1  # 10cm per column
    column_depth: float = 0.1  # 10cm per column
    columns: list = field(default_factory=list, init=False)

    def __post_init__(self):
        """Initialize the column grid."""
        self.columns = [
            Column(row=r, col=c, width=self.column_width, depth=self.column_depth)
            for r in range(self.rows)
            for c in range(self.cols)
        ]

    @property
    def total_width(self) -> float:
        """Total mattress width in meters."""
        return self.cols * self.column_width

    @property
    def total_depth(self) -> float:
        """Total mattress depth (length) in meters."""
        return self.rows * self.column_depth

    def get_column(self, row: int, col: int) -> Column:
        """Get column at specified grid position."""
        idx = row * self.cols + col
        return self.columns[idx]

    def set_all_heights(self, height: float) -> None:
        """Set all columns to the same height."""
        for col in self.columns:
            col.set_height(height)

    def set_heights_from_array(self, heights: np.ndarray) -> None:
        """Set heights from a 2D numpy array (rows x cols)."""
        for r in range(self.rows):
            for c in range(self.cols):
                self.get_column(r, c).set_height(heights[r, c])

    def get_heights_as_array(self) -> np.ndarray:
        """Get all heights as a 2D numpy array."""
        heights = np.zeros((self.rows, self.cols))
        for col in self.columns:
            heights[col.row, col.col] = col.height
        return heights
```

**Step 4: Run tests to verify they pass**

Run: `pytest tests/test_mattress.py -v`
Expected: All PASS

**Step 5: Commit**

```bash
git add src/mattress.py tests/test_mattress.py
git commit -m "feat: add Mattress grid class"
```

---

## Task 4: Body Segment Model

**Files:**
- Create: `src/body.py`
- Create: `tests/test_body.py`

**Step 1: Write failing test for Segment class**

```python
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
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_body.py -v`
Expected: FAIL with "cannot import name 'Segment'"

**Step 3: Write Segment implementation**

```python
# src/body.py
"""Human body model with rigid segments."""
import numpy as np
from dataclasses import dataclass
from typing import Tuple


@dataclass
class Segment:
    """A rigid body segment (box shape)."""
    name: str
    dimensions: Tuple[float, float, float]  # width (x), depth (y), height (z)
    mass: float  # kg
    position: np.ndarray  # center position (x, y, z)
    velocity: np.ndarray = None  # for settling animation

    def __post_init__(self):
        if self.velocity is None:
            self.velocity = np.zeros(3)
        self.position = np.array(self.position, dtype=float)
        self.velocity = np.array(self.velocity, dtype=float)

    @property
    def width(self) -> float:
        return self.dimensions[0]

    @property
    def depth(self) -> float:
        return self.dimensions[1]

    @property
    def height(self) -> float:
        return self.dimensions[2]

    def get_bounding_box(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get (min_corner, max_corner) of bounding box."""
        half_dims = np.array(self.dimensions) / 2
        min_corner = self.position - half_dims
        max_corner = self.position + half_dims
        return (min_corner, max_corner)

    def get_bottom_z(self) -> float:
        """Get the Z coordinate of the bottom of this segment."""
        return self.position[2] - self.height / 2

    def set_bottom_z(self, z: float) -> None:
        """Set position so bottom is at given Z."""
        self.position[2] = z + self.height / 2
```

**Step 4: Run tests to verify they pass**

Run: `pytest tests/test_body.py -v`
Expected: All PASS

**Step 5: Commit**

```bash
git add src/body.py tests/test_body.py
git commit -m "feat: add Segment class for body parts"
```

---

## Task 5: Body Model with Standard Segments

**Files:**
- Modify: `src/body.py`
- Modify: `tests/test_body.py`

**Step 1: Write failing test for Body class**

Add to `tests/test_body.py`:

```python
from src.body import Body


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
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_body.py::test_body_creation -v`
Expected: FAIL with "cannot import name 'Body'"

**Step 3: Write Body implementation**

Add to `src/body.py`:

```python
from typing import List


@dataclass
class Body:
    """A human body composed of rigid segments in supine position."""
    segments: List[Segment] = None

    def __post_init__(self):
        if self.segments is None:
            self.segments = self._create_standard_body()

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
```

**Step 4: Run tests to verify they pass**

Run: `pytest tests/test_body.py -v`
Expected: All PASS

**Step 5: Commit**

```bash
git add src/body.py tests/test_body.py
git commit -m "feat: add Body class with standard human segments"
```

---

## Task 6: Pressure Calculator

**Files:**
- Create: `src/pressure.py`
- Create: `tests/test_pressure.py`

**Step 1: Write failing test for pressure calculation**

```python
# tests/test_pressure.py
import numpy as np
from src.body import Body, Segment
from src.mattress import Mattress
from src.pressure import calculate_pressure, get_pressure_heatmap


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
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_pressure.py -v`
Expected: FAIL with "cannot import name 'calculate_pressure'"

**Step 3: Write pressure calculation implementation**

```python
# src/pressure.py
"""Pressure calculation between body segments and mattress columns."""
import numpy as np
from typing import List

from src.body import Segment
from src.mattress import Mattress


def calculate_pressure(segments: List[Segment], mattress: Mattress) -> np.ndarray:
    """Calculate pressure distribution on mattress from body segments.

    Returns a 2D array (rows x cols) of pressure values in Pascals.
    Uses simplified model: pressure = force / area for overlapping regions.
    """
    pressures = np.zeros((mattress.rows, mattress.cols))

    for segment in segments:
        _add_segment_pressure(segment, mattress, pressures)

    return pressures


def _add_segment_pressure(segment: Segment, mattress: Mattress, pressures: np.ndarray) -> None:
    """Add pressure from a single segment to the pressure array."""
    seg_bbox = segment.get_bounding_box()
    seg_min, seg_max = seg_bbox
    seg_bottom_z = segment.get_bottom_z()

    # Find which columns this segment overlaps
    for col in mattress.columns:
        col_pos = col.get_world_position()
        col_top_z = col.get_top_z()

        # Column bounding box (x, y only for overlap check)
        col_min_x = col_pos[0]
        col_max_x = col_pos[0] + col.width
        col_min_y = col_pos[1]
        col_max_y = col_pos[1] + col.depth

        # Check horizontal overlap
        overlap_x = max(0, min(seg_max[0], col_max_x) - max(seg_min[0], col_min_x))
        overlap_y = max(0, min(seg_max[1], col_max_y) - max(seg_min[1], col_min_y))
        overlap_area = overlap_x * overlap_y

        if overlap_area <= 0:
            continue

        # Check if segment is resting on column (within tolerance)
        contact_tolerance = 0.02  # 2cm
        if seg_bottom_z > col_top_z + contact_tolerance:
            continue  # Segment is above column

        # Calculate pressure contribution
        # Simplified: distribute segment weight proportionally by overlap area
        segment_footprint = segment.width * segment.depth
        weight_fraction = overlap_area / segment_footprint
        force = segment.mass * 9.81 * weight_fraction  # Newtons

        # Pressure = Force / Area (Pascals)
        pressure = force / overlap_area

        pressures[col.row, col.col] += pressure


def get_pressure_heatmap(pressures: np.ndarray) -> np.ndarray:
    """Normalize pressures to 0-1 range for visualization."""
    if pressures.max() == 0:
        return pressures.copy()
    return pressures / pressures.max()
```

**Step 4: Run tests to verify they pass**

Run: `pytest tests/test_pressure.py -v`
Expected: All PASS

**Step 5: Commit**

```bash
git add src/pressure.py tests/test_pressure.py
git commit -m "feat: add pressure calculation between body and mattress"
```

---

## Task 7: Gravity Settling Simulator

**Files:**
- Create: `src/simulator.py`
- Create: `tests/test_simulator.py`

**Step 1: Write failing test for simulator**

```python
# tests/test_simulator.py
import numpy as np
from src.body import Body, Segment
from src.mattress import Mattress
from src.simulator import Simulator


def test_simulator_creation():
    body = Body()
    mattress = Mattress()
    sim = Simulator(body, mattress)
    assert sim.body is body
    assert sim.mattress is mattress


def test_segment_falls_to_mattress():
    """A floating segment should fall and rest on mattress."""
    mattress = Mattress(rows=4, cols=4, column_width=0.2, column_depth=0.2)
    mattress.set_all_heights(0.5)  # Columns at 50%

    segment = Segment(
        name="test",
        dimensions=(0.2, 0.2, 0.1),
        mass=5.0,
        position=np.array([0.4, 0.4, 0.5])  # Start high
    )
    from src.body import Body
    body = Body(segments=[segment])

    sim = Simulator(body, mattress)
    sim.settle(max_iterations=100)

    # Segment should have fallen close to column height
    col_top = mattress.columns[0].get_top_z()
    expected_z = col_top + segment.height / 2
    assert abs(segment.position[2] - expected_z) < 0.01


def test_settle_returns_stable():
    body = Body()
    mattress = Mattress()
    mattress.set_all_heights(0.5)

    sim = Simulator(body, mattress)
    stable = sim.settle()

    assert stable is True
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_simulator.py -v`
Expected: FAIL with "cannot import name 'Simulator'"

**Step 3: Write Simulator implementation**

```python
# src/simulator.py
"""Physics simulator for body settling on mattress."""
import numpy as np
from dataclasses import dataclass
from typing import Callable, Optional

from src.body import Body, Segment
from src.mattress import Mattress


@dataclass
class Simulator:
    """Simulates body settling on mattress with simple gravity physics."""
    body: Body
    mattress: Mattress
    gravity: float = 9.81
    damping: float = 0.8  # Velocity damping per step
    dt: float = 0.016  # Time step (~60fps)

    def settle(self, max_iterations: int = 200,
               on_step: Optional[Callable] = None) -> bool:
        """Run settling simulation until stable or max iterations.

        Args:
            max_iterations: Maximum simulation steps
            on_step: Optional callback called each step for animation

        Returns:
            True if settled to stable state, False if max iterations reached
        """
        for i in range(max_iterations):
            max_movement = self._step()

            if on_step:
                on_step(i, max_movement)

            # Check for stability
            if max_movement < 0.0001:  # Less than 0.1mm movement
                return True

        return False

    def _step(self) -> float:
        """Perform one simulation step. Returns max movement."""
        max_movement = 0.0

        for segment in self.body.segments:
            movement = self._step_segment(segment)
            max_movement = max(max_movement, movement)

        return max_movement

    def _step_segment(self, segment: Segment) -> float:
        """Update one segment. Returns movement magnitude."""
        # Apply gravity
        segment.velocity[2] -= self.gravity * self.dt

        # Find support height from mattress
        support_z = self._get_support_height(segment)
        target_z = support_z + segment.height / 2

        # If segment would go below support, stop it
        new_z = segment.position[2] + segment.velocity[2] * self.dt

        if new_z - segment.height / 2 < support_z:
            # Hit the mattress
            segment.position[2] = target_z
            segment.velocity[2] = 0
        else:
            segment.position[2] = new_z

        # Apply damping
        segment.velocity *= self.damping

        return abs(segment.velocity[2] * self.dt)

    def _get_support_height(self, segment: Segment) -> float:
        """Get the highest column top that supports this segment."""
        seg_bbox = segment.get_bounding_box()
        seg_min, seg_max = seg_bbox

        max_support = 0.0

        for col in self.mattress.columns:
            col_pos = col.get_world_position()
            col_min_x = col_pos[0]
            col_max_x = col_pos[0] + col.width
            col_min_y = col_pos[1]
            col_max_y = col_pos[1] + col.depth

            # Check horizontal overlap
            if (seg_max[0] > col_min_x and seg_min[0] < col_max_x and
                seg_max[1] > col_min_y and seg_min[1] < col_max_y):
                col_top = col.get_top_z()
                max_support = max(max_support, col_top)

        return max_support

    def reset_body_position(self) -> None:
        """Reset body to initial floating position for re-settling."""
        for segment in self.body.segments:
            segment.position[2] += 0.1  # Lift slightly
            segment.velocity = np.zeros(3)
```

**Step 4: Run tests to verify they pass**

Run: `pytest tests/test_simulator.py -v`
Expected: All PASS

**Step 5: Commit**

```bash
git add src/simulator.py tests/test_simulator.py
git commit -m "feat: add gravity settling simulator"
```

---

## Task 8: Mattress Presets

**Files:**
- Create: `src/presets.py`
- Create: `tests/test_presets.py`

**Step 1: Write failing test for presets**

```python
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
    # Should vary along rows
    assert not np.allclose(heights[0], heights[4])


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
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_presets.py -v`
Expected: FAIL with "cannot import name 'get_preset_names'"

**Step 3: Write presets implementation**

```python
# src/presets.py
"""Predefined mattress height configurations."""
import numpy as np
from typing import Callable, Dict

from src.mattress import Mattress


PresetFunc = Callable[[Mattress], None]


def flat_preset(mattress: Mattress, height: float = 0.5) -> None:
    """Set all columns to uniform height."""
    mattress.set_all_heights(height)


def alternating_preset(mattress: Mattress, low: float = 0.3, high: float = 0.7) -> None:
    """Checkerboard pattern of alternating heights."""
    heights = np.zeros((mattress.rows, mattress.cols))
    for r in range(mattress.rows):
        for c in range(mattress.cols):
            heights[r, c] = high if (r + c) % 2 == 0 else low
    mattress.set_heights_from_array(heights)


def wave_preset(mattress: Mattress, amplitude: float = 0.3, periods: float = 2.0) -> None:
    """Sinusoidal wave pattern along body length."""
    heights = np.zeros((mattress.rows, mattress.cols))
    for r in range(mattress.rows):
        phase = (r / mattress.rows) * periods * 2 * np.pi
        h = 0.5 + amplitude * np.sin(phase)
        heights[r, :] = h
    mattress.set_heights_from_array(heights)


def body_contour_preset(mattress: Mattress) -> None:
    """Ergonomic contour matching typical body pressure points.

    Lower under heavy areas (pelvis, shoulders), higher elsewhere
    to redistribute pressure away from bedsore risk zones.
    """
    heights = np.ones((mattress.rows, mattress.cols)) * 0.6  # Base height

    # Define zones as fraction of mattress length
    # Head zone (0-10%): medium support
    head_end = int(mattress.rows * 0.10)
    heights[:head_end, :] = 0.5

    # Shoulder zone (10-25%): lower to reduce pressure
    shoulder_start = int(mattress.rows * 0.10)
    shoulder_end = int(mattress.rows * 0.25)
    heights[shoulder_start:shoulder_end, :] = 0.4

    # Upper back (25-45%): medium-high
    back_start = int(mattress.rows * 0.25)
    back_end = int(mattress.rows * 0.45)
    heights[back_start:back_end, :] = 0.55

    # Pelvis/sacrum zone (45-60%): lower to reduce pressure
    pelvis_start = int(mattress.rows * 0.45)
    pelvis_end = int(mattress.rows * 0.60)
    heights[pelvis_start:pelvis_end, :] = 0.35

    # Thighs (60-80%): medium
    thigh_start = int(mattress.rows * 0.60)
    thigh_end = int(mattress.rows * 0.80)
    heights[thigh_start:thigh_end, :] = 0.5

    # Heels (90-100%): lower to reduce pressure
    heel_start = int(mattress.rows * 0.90)
    heights[heel_start:, :] = 0.4

    mattress.set_heights_from_array(heights)


def pressure_relief_cycle_preset(mattress: Mattress, phase: int = 0) -> None:
    """Alternating pressure relief pattern (cycles through phases 0-3).

    Simulates how medical mattresses periodically shift pressure.
    """
    heights = np.ones((mattress.rows, mattress.cols)) * 0.5

    # Create stripes that shift based on phase
    stripe_width = max(1, mattress.rows // 4)

    for r in range(mattress.rows):
        stripe_idx = (r // stripe_width + phase) % 4
        if stripe_idx % 2 == 0:
            heights[r, :] = 0.7
        else:
            heights[r, :] = 0.3

    mattress.set_heights_from_array(heights)


# Registry of all presets
_PRESETS: Dict[str, PresetFunc] = {
    "flat": flat_preset,
    "alternating": alternating_preset,
    "wave": wave_preset,
    "body_contour": body_contour_preset,
    "pressure_relief_0": lambda m: pressure_relief_cycle_preset(m, 0),
    "pressure_relief_1": lambda m: pressure_relief_cycle_preset(m, 1),
    "pressure_relief_2": lambda m: pressure_relief_cycle_preset(m, 2),
    "pressure_relief_3": lambda m: pressure_relief_cycle_preset(m, 3),
}


def get_preset_names() -> list:
    """Get list of available preset names."""
    return list(_PRESETS.keys())


def get_preset(name: str) -> PresetFunc:
    """Get preset function by name."""
    if name not in _PRESETS:
        raise ValueError(f"Unknown preset: {name}. Available: {get_preset_names()}")
    return _PRESETS[name]
```

**Step 4: Run tests to verify they pass**

Run: `pytest tests/test_presets.py -v`
Expected: All PASS

**Step 5: Commit**

```bash
git add src/presets.py tests/test_presets.py
git commit -m "feat: add mattress preset configurations"
```

---

## Task 9: PyVista Visualizer

**Files:**
- Create: `src/visualizer.py`
- Create: `tests/test_visualizer.py`

**Step 1: Write failing test for visualizer**

```python
# tests/test_visualizer.py
import numpy as np
import pytest
from src.body import Body
from src.mattress import Mattress
from src.visualizer import Visualizer


def test_visualizer_creation():
    body = Body()
    mattress = Mattress()
    viz = Visualizer(body, mattress)
    assert viz.body is body
    assert viz.mattress is mattress


def test_visualizer_builds_meshes():
    body = Body()
    mattress = Mattress(rows=4, cols=4)
    viz = Visualizer(body, mattress)

    # Should create meshes without error
    viz._build_body_meshes()
    viz._build_mattress_mesh()

    assert len(viz._body_actors) > 0
    assert viz._mattress_actor is not None


def test_visualizer_updates_pressure():
    body = Body()
    mattress = Mattress(rows=4, cols=4)
    viz = Visualizer(body, mattress)

    pressures = np.random.rand(4, 4)
    # Should not raise
    viz.update_pressure_display(pressures)
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_visualizer.py -v`
Expected: FAIL with "cannot import name 'Visualizer'"

**Step 3: Write Visualizer implementation**

```python
# src/visualizer.py
"""PyVista-based 3D visualization for body and mattress."""
import numpy as np
import pyvista as pv
from typing import List, Optional, Callable

from src.body import Body, Segment
from src.mattress import Mattress


class Visualizer:
    """Interactive 3D visualizer using PyVista."""

    def __init__(self, body: Body, mattress: Mattress):
        self.body = body
        self.mattress = mattress

        self._plotter: Optional[pv.Plotter] = None
        self._body_actors: List = []
        self._mattress_actor = None
        self._pressure_actor = None
        self._column_meshes: List[pv.PolyData] = []

        # Pressure colormap
        self._pressure_cmap = "RdYlGn_r"  # Red=high, Green=low

    def _build_body_meshes(self) -> None:
        """Create meshes for all body segments."""
        self._body_actors = []

        for segment in self.body.segments:
            mesh = self._segment_to_mesh(segment)
            self._body_actors.append({
                "segment": segment,
                "mesh": mesh,
                "actor": None
            })

    def _segment_to_mesh(self, segment: Segment) -> pv.PolyData:
        """Convert a segment to a PyVista box mesh."""
        center = segment.position
        bounds = [
            center[0] - segment.width / 2,
            center[0] + segment.width / 2,
            center[1] - segment.depth / 2,
            center[1] + segment.depth / 2,
            center[2] - segment.height / 2,
            center[2] + segment.height / 2,
        ]
        return pv.Box(bounds=bounds)

    def _build_mattress_mesh(self) -> None:
        """Create meshes for mattress columns."""
        self._column_meshes = []

        for col in self.mattress.columns:
            mesh = self._column_to_mesh(col)
            self._column_meshes.append(mesh)

        # Combine into single mesh for efficiency
        if self._column_meshes:
            self._mattress_actor = {
                "meshes": self._column_meshes,
                "actors": []
            }

    def _column_to_mesh(self, col) -> pv.PolyData:
        """Convert a column to a PyVista box mesh."""
        pos = col.get_world_position()
        top_z = col.get_top_z()

        bounds = [
            pos[0], pos[0] + col.width,
            pos[1], pos[1] + col.depth,
            0, top_z + 0.001  # Small offset to prevent z-fighting
        ]
        return pv.Box(bounds=bounds)

    def update_body_meshes(self) -> None:
        """Update body meshes to match current segment positions."""
        for item in self._body_actors:
            segment = item["segment"]
            new_mesh = self._segment_to_mesh(segment)
            item["mesh"] = new_mesh

            if item["actor"] is not None and self._plotter is not None:
                self._plotter.remove_actor(item["actor"])
                item["actor"] = self._plotter.add_mesh(
                    new_mesh,
                    color="tan",
                    opacity=0.9,
                    name=f"body_{segment.name}"
                )

    def update_mattress_meshes(self) -> None:
        """Update mattress column meshes to match current heights."""
        if self._mattress_actor is None:
            return

        # Remove old actors
        for actor in self._mattress_actor["actors"]:
            if self._plotter is not None:
                self._plotter.remove_actor(actor)

        self._mattress_actor["actors"] = []
        self._column_meshes = []

        for col in self.mattress.columns:
            mesh = self._column_to_mesh(col)
            self._column_meshes.append(mesh)

            if self._plotter is not None:
                actor = self._plotter.add_mesh(
                    mesh,
                    color="lightblue",
                    opacity=0.7,
                    name=f"col_{col.row}_{col.col}"
                )
                self._mattress_actor["actors"].append(actor)

        self._mattress_actor["meshes"] = self._column_meshes

    def update_pressure_display(self, pressures: np.ndarray) -> None:
        """Update pressure heatmap overlay on mattress."""
        if self._plotter is None:
            return

        # Remove old pressure display
        if self._pressure_actor is not None:
            self._plotter.remove_actor(self._pressure_actor)

        # Create pressure surface above mattress
        x = np.linspace(0, self.mattress.total_width, self.mattress.cols + 1)
        y = np.linspace(0, self.mattress.total_depth, self.mattress.rows + 1)
        xx, yy = np.meshgrid(x, y)
        zz = np.ones_like(xx) * 0.2  # Slightly above mattress

        # Create structured grid
        grid = pv.StructuredGrid(xx, yy, zz)

        # Expand pressures to match grid points (interpolate)
        pressure_expanded = np.zeros((self.mattress.rows + 1, self.mattress.cols + 1))
        pressure_expanded[:-1, :-1] = pressures
        pressure_expanded[-1, :] = pressure_expanded[-2, :]
        pressure_expanded[:, -1] = pressure_expanded[:, -2]

        grid.point_data["pressure"] = pressure_expanded.flatten()

        self._pressure_actor = self._plotter.add_mesh(
            grid,
            scalars="pressure",
            cmap=self._pressure_cmap,
            opacity=0.6,
            show_scalar_bar=True,
            scalar_bar_args={"title": "Pressure (Pa)"}
        )

    def setup_plotter(self) -> pv.Plotter:
        """Create and configure the PyVista plotter."""
        self._plotter = pv.Plotter()
        self._plotter.set_background("white")

        # Build initial meshes
        self._build_body_meshes()
        self._build_mattress_mesh()

        # Add body meshes
        for item in self._body_actors:
            item["actor"] = self._plotter.add_mesh(
                item["mesh"],
                color="tan",
                opacity=0.9,
                name=f"body_{item['segment'].name}"
            )

        # Add mattress meshes
        if self._mattress_actor:
            for i, mesh in enumerate(self._mattress_actor["meshes"]):
                col = self.mattress.columns[i]
                actor = self._plotter.add_mesh(
                    mesh,
                    color="lightblue",
                    opacity=0.7,
                    name=f"col_{col.row}_{col.col}"
                )
                self._mattress_actor["actors"].append(actor)

        # Add floor plane
        floor = pv.Plane(
            center=(self.mattress.total_width / 2, self.mattress.total_depth / 2, -0.01),
            direction=(0, 0, 1),
            i_size=self.mattress.total_width * 1.2,
            j_size=self.mattress.total_depth * 1.2
        )
        self._plotter.add_mesh(floor, color="gray", opacity=0.3)

        # Set camera
        self._plotter.camera_position = "iso"
        self._plotter.reset_camera()

        return self._plotter

    def show(self) -> None:
        """Display the interactive visualization."""
        if self._plotter is None:
            self.setup_plotter()
        self._plotter.show()
```

**Step 4: Run tests to verify they pass**

Run: `pytest tests/test_visualizer.py -v`
Expected: All PASS (may show some PyVista initialization warnings, which is OK)

**Step 5: Commit**

```bash
git add src/visualizer.py tests/test_visualizer.py
git commit -m "feat: add PyVista 3D visualizer"
```

---

## Task 10: Interactive Main Application

**Files:**
- Modify: `main.py`

**Step 1: Write the main application**

```python
# main.py
"""Body-Mattress Pressure Simulator - Interactive Application."""
import numpy as np

from src.body import Body
from src.mattress import Mattress
from src.simulator import Simulator
from src.pressure import calculate_pressure
from src.visualizer import Visualizer
from src.presets import get_preset_names, get_preset


class Application:
    """Main application coordinating simulation and visualization."""

    def __init__(self, rows: int = 16, cols: int = 8):
        self.body = Body()
        self.mattress = Mattress(rows=rows, cols=cols)
        self.simulator = Simulator(self.body, self.mattress)
        self.visualizer = Visualizer(self.body, self.mattress)

        self._current_preset = "flat"

    def apply_preset(self, name: str) -> None:
        """Apply a mattress preset and re-simulate."""
        preset_func = get_preset(name)
        preset_func(self.mattress)
        self._current_preset = name

        # Reset body slightly above mattress
        self.simulator.reset_body_position()

        # Run settling simulation
        self.simulator.settle()

        # Update visualization
        self.visualizer.update_mattress_meshes()
        self.visualizer.update_body_meshes()

        # Calculate and display pressure
        pressures = calculate_pressure(self.body.segments, self.mattress)
        self.visualizer.update_pressure_display(pressures)

    def _add_preset_buttons(self, plotter) -> None:
        """Add preset selection buttons to the plotter."""
        presets = get_preset_names()

        def make_callback(preset_name):
            def callback():
                print(f"Applying preset: {preset_name}")
                self.apply_preset(preset_name)
            return callback

        # Add buttons for each preset
        for i, preset_name in enumerate(presets):
            plotter.add_checkbox_button_widget(
                make_callback(preset_name),
                value=False,
                position=(10, 10 + i * 40),
                size=30,
                border_size=2,
                color_on="green",
                color_off="gray",
            )
            plotter.add_text(
                preset_name,
                position=(50, 15 + i * 40),
                font_size=10,
                color="black"
            )

    def run(self) -> None:
        """Launch the interactive visualization."""
        plotter = self.visualizer.setup_plotter()

        # Add preset buttons
        self._add_preset_buttons(plotter)

        # Apply initial preset
        self.apply_preset("flat")

        # Add instructions text
        plotter.add_text(
            "Click checkboxes to change presets\n"
            "Left-drag: rotate | Right-drag: zoom | Middle-drag: pan",
            position="upper_right",
            font_size=10,
            color="black"
        )

        print("Body-Mattress Pressure Simulator")
        print("=" * 40)
        print("Available presets:", ", ".join(get_preset_names()))
        print("\nControls:")
        print("  - Click checkboxes on left to change presets")
        print("  - Left mouse: rotate view")
        print("  - Right mouse: zoom")
        print("  - Middle mouse: pan")
        print("  - 'q': quit")
        print("=" * 40)

        plotter.show()


def main():
    """Entry point."""
    import argparse

    parser = argparse.ArgumentParser(description="Body-Mattress Pressure Simulator")
    parser.add_argument("--rows", type=int, default=16, help="Number of mattress rows")
    parser.add_argument("--cols", type=int, default=8, help="Number of mattress columns")
    parser.add_argument("--preset", type=str, default="flat",
                        help=f"Initial preset: {', '.join(get_preset_names())}")

    args = parser.parse_args()

    app = Application(rows=args.rows, cols=args.cols)

    if args.preset != "flat":
        app._current_preset = args.preset

    app.run()


if __name__ == "__main__":
    main()
```

**Step 2: Test the application manually**

Run: `python main.py --help`
Expected: Shows help with available options

Run: `python main.py`
Expected: Opens interactive 3D window with body on mattress

**Step 3: Commit**

```bash
git add main.py
git commit -m "feat: add interactive main application with preset controls"
```

---

## Task 11: Integration Test

**Files:**
- Create: `tests/test_integration.py`

**Step 1: Write integration test**

```python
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
```

**Step 2: Run integration tests**

Run: `pytest tests/test_integration.py -v`
Expected: All PASS

**Step 3: Commit**

```bash
git add tests/test_integration.py
git commit -m "test: add integration tests for full simulation pipeline"
```

---

## Task 12: Final Polish

**Files:**
- Create: `.gitignore`
- Verify all tests pass

**Step 1: Create .gitignore**

```
# Python
__pycache__/
*.py[cod]
*$py.class
.Python
*.egg-info/
.eggs/
dist/
build/

# Virtual environments
venv/
.venv/
env/

# IDE
.idea/
.vscode/
*.swp
*.swo

# Testing
.pytest_cache/
.coverage
htmlcov/

# OS
.DS_Store
Thumbs.db

# Project specific
*.png
*.vtk
```

**Step 2: Run all tests**

Run: `pytest tests/ -v`
Expected: All tests PASS

**Step 3: Final commit**

```bash
git add .gitignore
git commit -m "chore: add .gitignore and finalize project structure"
```

---

## Summary

This plan creates a body-mattress pressure simulator with:

- **Mattress model**: Configurable grid of columns with continuous heights (0-100%)
- **Body model**: 13 rigid segments representing a supine human
- **Physics**: Simple gravity settling simulation
- **Pressure**: Force distribution calculation with heatmap visualization
- **Presets**: flat, alternating, wave, body_contour, pressure_relief cycles
- **Visualization**: Interactive PyVista 3D viewer with preset buttons

**Extensibility points for future iterations:**
- Body model can be upgraded to articulated joints (Task 5 Segment class)
- Column behavior can add pressure-based feedback (Task 2 Column class)
- Presets are easily extensible (Task 8 `_PRESETS` registry)

**Run with:**
```bash
pip install -r requirements.txt
python main.py
```
