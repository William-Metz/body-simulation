# Precision Pressure Mapping Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build time-based pressure simulation with Hertzian contact physics, movement patterns, and clinical zone analysis.

**Architecture:** Five new modules layered on existing code. ClinicalZones and MovementPatterns are independent. ContactModel replaces pressure calculation. Accumulator collects stats. SimulationRunner orchestrates.

**Tech Stack:** Python 3.11, NumPy, dataclasses, existing PyVista visualizer

---

## Task 1: Clinical Zones Module

**Files:**
- Create: `src/clinical_zones.py`
- Create: `tests/test_clinical_zones.py`

### Step 1.1: Write failing test for ZoneStats dataclass

```python
# tests/test_clinical_zones.py
import pytest
from src.clinical_zones import ZoneStats

def test_zone_stats_creation():
    """ZoneStats should hold pressure statistics for a zone."""
    stats = ZoneStats(
        peak_pressure=4500.0,
        mean_pressure=2100.0,
        pressure_time_integral=63000.0,
        time_above_threshold=42.3
    )
    assert stats.peak_pressure == 4500.0
    assert stats.mean_pressure == 2100.0
    assert stats.pressure_time_integral == 63000.0
    assert stats.time_above_threshold == 42.3
```

### Step 1.2: Run test to verify it fails

Run: `python -m pytest tests/test_clinical_zones.py::test_zone_stats_creation -v`
Expected: FAIL with "No module named 'src.clinical_zones'"

### Step 1.3: Write minimal ZoneStats implementation

```python
# src/clinical_zones.py
"""Clinical zone definitions for pressure ulcer risk analysis."""
from dataclasses import dataclass

@dataclass
class ZoneStats:
    """Statistics for a clinical zone."""
    peak_pressure: float        # Max pressure in zone (Pa)
    mean_pressure: float        # Time-averaged pressure (Pa)
    pressure_time_integral: float  # Total PTI (Pa·s)
    time_above_threshold: float    # Seconds above threshold
```

### Step 1.4: Run test to verify it passes

Run: `python -m pytest tests/test_clinical_zones.py::test_zone_stats_creation -v`
Expected: PASS

### Step 1.5: Write failing test for CLINICAL_ZONES constant

```python
# tests/test_clinical_zones.py (append)
from src.clinical_zones import CLINICAL_ZONES, CAPILLARY_CLOSING_PRESSURE

def test_clinical_zones_defined():
    """Should define standard pressure ulcer risk zones."""
    assert "sacrum" in CLINICAL_ZONES
    assert "heels" in CLINICAL_ZONES
    assert "scapulae" in CLINICAL_ZONES
    assert "occiput" in CLINICAL_ZONES

def test_zone_has_required_fields():
    """Each zone should have segments and row_range."""
    for name, zone in CLINICAL_ZONES.items():
        assert "segments" in zone, f"{name} missing segments"
        assert "row_range" in zone, f"{name} missing row_range"
        assert isinstance(zone["segments"], list)
        assert len(zone["row_range"]) == 2

def test_capillary_closing_pressure():
    """32 mmHg = 4266 Pa."""
    assert CAPILLARY_CLOSING_PRESSURE == pytest.approx(4266, rel=0.01)
```

### Step 1.6: Run tests to verify they fail

Run: `python -m pytest tests/test_clinical_zones.py -v`
Expected: FAIL on new tests

### Step 1.7: Add zone definitions

```python
# src/clinical_zones.py (append after ZoneStats)

# 32 mmHg in Pascals (capillary closing pressure)
CAPILLARY_CLOSING_PRESSURE = 4266.0

CLINICAL_ZONES = {
    "occiput": {
        "segments": ["head"],
        "row_range": (0.0, 0.12),
    },
    "scapulae": {
        "segments": ["torso"],
        "row_range": (0.15, 0.30),
    },
    "sacrum": {
        "segments": ["pelvis"],
        "row_range": (0.45, 0.60),
    },
    "heels": {
        "segments": ["left_foot", "right_foot"],
        "row_range": (0.88, 1.0),
    },
}
```

### Step 1.8: Run all tests

Run: `python -m pytest tests/test_clinical_zones.py -v`
Expected: All PASS

### Step 1.9: Write failing test for get_zone_rows helper

```python
# tests/test_clinical_zones.py (append)
from src.clinical_zones import get_zone_rows

def test_get_zone_rows():
    """Should convert row_range fraction to actual row indices."""
    # For a 20-row mattress, sacrum (0.45-0.60) = rows 9-12
    rows = get_zone_rows("sacrum", total_rows=20)
    assert rows == (9, 12)

def test_get_zone_rows_heels():
    """Heels at end of mattress."""
    rows = get_zone_rows("heels", total_rows=32)
    # 0.88 * 32 = 28.16 -> 28, 1.0 * 32 = 32
    assert rows == (28, 32)
```

### Step 1.10: Run test to verify it fails

Run: `python -m pytest tests/test_clinical_zones.py::test_get_zone_rows -v`
Expected: FAIL

### Step 1.11: Implement get_zone_rows

```python
# src/clinical_zones.py (append)

def get_zone_rows(zone_name: str, total_rows: int) -> tuple[int, int]:
    """Convert zone row_range to actual row indices.

    Args:
        zone_name: Name of clinical zone
        total_rows: Total rows in mattress

    Returns:
        (start_row, end_row) tuple, end is exclusive
    """
    zone = CLINICAL_ZONES[zone_name]
    start_frac, end_frac = zone["row_range"]
    start_row = int(start_frac * total_rows)
    end_row = int(end_frac * total_rows)
    return (start_row, end_row)
```

### Step 1.12: Run all clinical_zones tests

Run: `python -m pytest tests/test_clinical_zones.py -v`
Expected: All PASS

### Step 1.13: Commit

```bash
git add src/clinical_zones.py tests/test_clinical_zones.py
git commit -m "feat: add clinical zones module with ZoneStats and zone definitions"
```

---

## Task 2: Movement Patterns - Base Class

**Files:**
- Create: `src/movement_patterns.py`
- Create: `tests/test_movement_patterns.py`

### Step 2.1: Write failing test for MovementPattern ABC

```python
# tests/test_movement_patterns.py
import numpy as np
import pytest
from src.movement_patterns import MovementPattern

def test_movement_pattern_is_abstract():
    """MovementPattern should not be directly instantiable."""
    with pytest.raises(TypeError):
        MovementPattern()
```

### Step 2.2: Run test to verify it fails

Run: `python -m pytest tests/test_movement_patterns.py::test_movement_pattern_is_abstract -v`
Expected: FAIL with "No module named"

### Step 2.3: Write MovementPattern ABC

```python
# src/movement_patterns.py
"""Movement pattern definitions for mattress animation."""
import numpy as np
from abc import ABC, abstractmethod
from typing import Callable, Optional

class MovementPattern(ABC):
    """Abstract base class for mattress movement patterns."""

    @abstractmethod
    def get_heights(self, t: float, rows: int, cols: int) -> np.ndarray:
        """Return (rows × cols) height array for time t (seconds).

        Heights are normalized 0-1 values.
        """
        pass

    @property
    def period(self) -> Optional[float]:
        """Cycle duration in seconds, or None if non-repeating."""
        return None
```

### Step 2.4: Run test

Run: `python -m pytest tests/test_movement_patterns.py::test_movement_pattern_is_abstract -v`
Expected: PASS

### Step 2.5: Write failing test for StaticPattern

```python
# tests/test_movement_patterns.py (append)
from src.movement_patterns import StaticPattern

def test_static_pattern_uniform():
    """StaticPattern should return constant heights."""
    pattern = StaticPattern(height=0.5)
    heights = pattern.get_heights(t=0.0, rows=4, cols=4)

    assert heights.shape == (4, 4)
    assert np.allclose(heights, 0.5)

def test_static_pattern_at_any_time():
    """StaticPattern should be same at all times."""
    pattern = StaticPattern(height=0.7)
    h1 = pattern.get_heights(t=0.0, rows=4, cols=4)
    h2 = pattern.get_heights(t=100.0, rows=4, cols=4)

    assert np.allclose(h1, h2)
```

### Step 2.6: Run test to verify it fails

Run: `python -m pytest tests/test_movement_patterns.py::test_static_pattern_uniform -v`
Expected: FAIL

### Step 2.7: Implement StaticPattern

```python
# src/movement_patterns.py (append)

class StaticPattern(MovementPattern):
    """Constant height pattern (no movement)."""

    def __init__(self, height: float = 0.5):
        self.height = height

    def get_heights(self, t: float, rows: int, cols: int) -> np.ndarray:
        return np.full((rows, cols), self.height)
```

### Step 2.8: Run tests

Run: `python -m pytest tests/test_movement_patterns.py -v`
Expected: All PASS

### Step 2.9: Commit

```bash
git add src/movement_patterns.py tests/test_movement_patterns.py
git commit -m "feat: add MovementPattern ABC and StaticPattern"
```

---

## Task 3: Movement Patterns - WavePattern

**Files:**
- Modify: `src/movement_patterns.py`
- Modify: `tests/test_movement_patterns.py`

### Step 3.1: Write failing test for WavePattern

```python
# tests/test_movement_patterns.py (append)
from src.movement_patterns import WavePattern

def test_wave_pattern_vertical():
    """Vertical wave should vary along rows."""
    pattern = WavePattern(
        direction="vertical",
        speed=1.0,  # 1 cycle per second
        amplitude=0.2,
        wavelength=1.0
    )
    heights = pattern.get_heights(t=0.0, rows=8, cols=4)

    assert heights.shape == (8, 4)
    # All columns in same row should be equal
    for r in range(8):
        assert np.allclose(heights[r, :], heights[r, 0])

def test_wave_pattern_changes_over_time():
    """Wave should move as time progresses."""
    pattern = WavePattern(direction="vertical", speed=1.0, amplitude=0.2)

    h0 = pattern.get_heights(t=0.0, rows=8, cols=4)
    h1 = pattern.get_heights(t=0.25, rows=8, cols=4)  # Quarter cycle

    # Should be different
    assert not np.allclose(h0, h1)

def test_wave_pattern_period():
    """Period should be 1/speed."""
    pattern = WavePattern(direction="vertical", speed=0.5, amplitude=0.2)
    assert pattern.period == 2.0
```

### Step 3.2: Run tests to verify they fail

Run: `python -m pytest tests/test_movement_patterns.py::test_wave_pattern_vertical -v`
Expected: FAIL

### Step 3.3: Implement WavePattern

```python
# src/movement_patterns.py (append)

class WavePattern(MovementPattern):
    """Sinusoidal wave pattern traveling across mattress."""

    def __init__(
        self,
        direction: str = "vertical",  # "vertical", "horizontal", "diagonal"
        speed: float = 0.5,           # Cycles per second
        amplitude: float = 0.2,       # Wave amplitude (0-0.5)
        wavelength: float = 1.0,      # Wavelength as fraction of dimension
        base_height: float = 0.5,     # Center height
    ):
        self.direction = direction
        self.speed = speed
        self.amplitude = amplitude
        self.wavelength = wavelength
        self.base_height = base_height

    @property
    def period(self) -> float:
        return 1.0 / self.speed if self.speed > 0 else float('inf')

    def get_heights(self, t: float, rows: int, cols: int) -> np.ndarray:
        heights = np.zeros((rows, cols))
        phase = t * self.speed * 2 * np.pi

        for r in range(rows):
            for c in range(cols):
                if self.direction == "vertical":
                    spatial = (r / rows) / self.wavelength * 2 * np.pi
                elif self.direction == "horizontal":
                    spatial = (c / cols) / self.wavelength * 2 * np.pi
                else:  # diagonal
                    diag = np.sqrt(rows**2 + cols**2)
                    spatial = ((r + c) / diag) / self.wavelength * 2 * np.pi

                heights[r, c] = self.base_height + self.amplitude * np.sin(spatial - phase)

        return np.clip(heights, 0.0, 1.0)
```

### Step 3.4: Run tests

Run: `python -m pytest tests/test_movement_patterns.py -v`
Expected: All PASS

### Step 3.5: Write failing test for WavePattern.from_preset

```python
# tests/test_movement_patterns.py (append)

def test_wave_pattern_from_preset():
    """Should create WavePattern from existing preset name."""
    pattern = WavePattern.from_preset("wave_vertical", speed=0.5)

    assert pattern.direction == "vertical"
    assert pattern.speed == 0.5
    heights = pattern.get_heights(t=0.0, rows=8, cols=4)
    assert heights.shape == (8, 4)
```

### Step 3.6: Run test to verify it fails

Run: `python -m pytest tests/test_movement_patterns.py::test_wave_pattern_from_preset -v`
Expected: FAIL

### Step 3.7: Implement from_preset factory

```python
# src/movement_patterns.py (add to WavePattern class)

    @classmethod
    def from_preset(
        cls,
        preset_name: str,
        speed: float = 0.5,
        amplitude: float = 0.2,
        wavelength: float = 0.5,
    ) -> "WavePattern":
        """Create WavePattern from existing preset name.

        Args:
            preset_name: One of "wave_vertical", "wave_horizontal", "wave_diagonal"
            speed: Cycles per second
            amplitude: Wave amplitude
            wavelength: Wavelength fraction
        """
        direction_map = {
            "wave_vertical": "vertical",
            "wave_horizontal": "horizontal",
            "wave_diagonal": "diagonal",
        }
        if preset_name not in direction_map:
            raise ValueError(f"Unknown preset: {preset_name}")

        return cls(
            direction=direction_map[preset_name],
            speed=speed,
            amplitude=amplitude,
            wavelength=wavelength,
        )
```

### Step 3.8: Run all tests

Run: `python -m pytest tests/test_movement_patterns.py -v`
Expected: All PASS

### Step 3.9: Commit

```bash
git add src/movement_patterns.py tests/test_movement_patterns.py
git commit -m "feat: add WavePattern with from_preset factory"
```

---

## Task 4: Movement Patterns - ZoneCyclePattern

**Files:**
- Modify: `src/movement_patterns.py`
- Modify: `tests/test_movement_patterns.py`

### Step 4.1: Write failing test for ZoneCyclePattern

```python
# tests/test_movement_patterns.py (append)
from src.movement_patterns import ZoneCyclePattern

def test_zone_cycle_pattern_creation():
    """Should create zone cycling pattern."""
    pattern = ZoneCyclePattern(
        zones=["head", "torso", "pelvis", "legs"],
        cycle_time=30.0,
        low_height=0.3,
        high_height=0.7,
    )
    assert pattern.period == 30.0

def test_zone_cycle_pattern_heights():
    """Each zone should cycle low/high."""
    pattern = ZoneCyclePattern(
        zones=["top", "bottom"],  # 2 zones
        cycle_time=10.0,
        low_height=0.2,
        high_height=0.8,
    )
    # Zone definitions: top = rows 0-50%, bottom = rows 50-100%
    pattern.zone_row_ranges = [(0.0, 0.5), (0.5, 1.0)]

    # At t=0, first zone should be low
    h0 = pattern.get_heights(t=0.0, rows=10, cols=4)
    assert np.allclose(h0[0:5, :], 0.2)  # Top zone low
    assert np.allclose(h0[5:10, :], 0.8)  # Bottom zone high

    # At t=5 (half cycle), zones should swap
    h5 = pattern.get_heights(t=5.0, rows=10, cols=4)
    assert np.allclose(h5[0:5, :], 0.8)  # Top zone high
    assert np.allclose(h5[5:10, :], 0.2)  # Bottom zone low
```

### Step 4.2: Run test to verify it fails

Run: `python -m pytest tests/test_movement_patterns.py::test_zone_cycle_pattern_creation -v`
Expected: FAIL

### Step 4.3: Implement ZoneCyclePattern

```python
# src/movement_patterns.py (append)
from typing import List, Tuple

class ZoneCyclePattern(MovementPattern):
    """Alternating pressure relief pattern cycling through zones."""

    def __init__(
        self,
        zones: List[str],
        cycle_time: float = 30.0,
        low_height: float = 0.3,
        high_height: float = 0.7,
    ):
        self.zones = zones
        self.cycle_time = cycle_time
        self.low_height = low_height
        self.high_height = high_height

        # Default: divide mattress evenly among zones
        n = len(zones)
        self.zone_row_ranges: List[Tuple[float, float]] = [
            (i / n, (i + 1) / n) for i in range(n)
        ]

    @property
    def period(self) -> float:
        return self.cycle_time

    def get_heights(self, t: float, rows: int, cols: int) -> np.ndarray:
        heights = np.full((rows, cols), self.high_height)

        n_zones = len(self.zones)
        dwell_time = self.cycle_time / n_zones

        # Which zone is currently "low" (being relieved)?
        current_low_idx = int((t % self.cycle_time) / dwell_time) % n_zones

        # Set that zone to low height
        start_frac, end_frac = self.zone_row_ranges[current_low_idx]
        start_row = int(start_frac * rows)
        end_row = int(end_frac * rows)
        heights[start_row:end_row, :] = self.low_height

        return heights
```

### Step 4.4: Run tests

Run: `python -m pytest tests/test_movement_patterns.py -v`
Expected: All PASS

### Step 4.5: Commit

```bash
git add src/movement_patterns.py tests/test_movement_patterns.py
git commit -m "feat: add ZoneCyclePattern for alternating pressure relief"
```

---

## Task 5: Movement Patterns - CompositePattern

**Files:**
- Modify: `src/movement_patterns.py`
- Modify: `tests/test_movement_patterns.py`

### Step 5.1: Write failing test for CompositePattern

```python
# tests/test_movement_patterns.py (append)
from src.movement_patterns import CompositePattern

def test_composite_pattern_add_blend():
    """Add blend should sum patterns and clamp."""
    p1 = StaticPattern(height=0.3)
    p2 = StaticPattern(height=0.4)

    composite = CompositePattern([p1, p2], blend_mode="add")
    heights = composite.get_heights(t=0.0, rows=4, cols=4)

    # 0.3 + 0.4 = 0.7
    assert np.allclose(heights, 0.7)

def test_composite_pattern_max_blend():
    """Max blend should take maximum of patterns."""
    p1 = StaticPattern(height=0.3)
    p2 = StaticPattern(height=0.6)

    composite = CompositePattern([p1, p2], blend_mode="max")
    heights = composite.get_heights(t=0.0, rows=4, cols=4)

    assert np.allclose(heights, 0.6)

def test_composite_pattern_average_blend():
    """Average blend should average patterns."""
    p1 = StaticPattern(height=0.2)
    p2 = StaticPattern(height=0.8)

    composite = CompositePattern([p1, p2], blend_mode="average")
    heights = composite.get_heights(t=0.0, rows=4, cols=4)

    assert np.allclose(heights, 0.5)
```

### Step 5.2: Run tests to verify they fail

Run: `python -m pytest tests/test_movement_patterns.py::test_composite_pattern_add_blend -v`
Expected: FAIL

### Step 5.3: Implement CompositePattern

```python
# src/movement_patterns.py (append)

class CompositePattern(MovementPattern):
    """Combines multiple patterns with a blend mode."""

    def __init__(
        self,
        patterns: List[MovementPattern],
        blend_mode: str = "add",  # "add", "max", "average"
    ):
        self.patterns = patterns
        self.blend_mode = blend_mode

    @property
    def period(self) -> Optional[float]:
        # LCM of all periods, or None if any is None
        periods = [p.period for p in self.patterns]
        if any(p is None for p in periods):
            return None
        # Simple: return max period (not true LCM but reasonable)
        return max(periods)

    def get_heights(self, t: float, rows: int, cols: int) -> np.ndarray:
        all_heights = [p.get_heights(t, rows, cols) for p in self.patterns]

        if self.blend_mode == "add":
            result = np.sum(all_heights, axis=0)
        elif self.blend_mode == "max":
            result = np.max(all_heights, axis=0)
        elif self.blend_mode == "average":
            result = np.mean(all_heights, axis=0)
        else:
            raise ValueError(f"Unknown blend mode: {self.blend_mode}")

        return np.clip(result, 0.0, 1.0)
```

### Step 5.4: Run all tests

Run: `python -m pytest tests/test_movement_patterns.py -v`
Expected: All PASS

### Step 5.5: Commit

```bash
git add src/movement_patterns.py tests/test_movement_patterns.py
git commit -m "feat: add CompositePattern for combining movement patterns"
```

---

## Task 6: Movement Patterns - CustomPattern

**Files:**
- Modify: `src/movement_patterns.py`
- Modify: `tests/test_movement_patterns.py`

### Step 6.1: Write failing test for CustomPattern

```python
# tests/test_movement_patterns.py (append)
from src.movement_patterns import CustomPattern

def test_custom_pattern():
    """CustomPattern should use user-provided function."""
    def my_func(row: int, col: int, t: float, rows: int, cols: int) -> float:
        # Simple gradient based on row
        return row / rows

    pattern = CustomPattern(my_func)
    heights = pattern.get_heights(t=0.0, rows=4, cols=4)

    assert heights[0, 0] == 0.0
    assert heights[1, 0] == 0.25
    assert heights[2, 0] == 0.5
    assert heights[3, 0] == 0.75
```

### Step 6.2: Run test to verify it fails

Run: `python -m pytest tests/test_movement_patterns.py::test_custom_pattern -v`
Expected: FAIL

### Step 6.3: Implement CustomPattern

```python
# src/movement_patterns.py (append)

class CustomPattern(MovementPattern):
    """User-defined height function."""

    def __init__(
        self,
        func: Callable[[int, int, float, int, int], float],
        period: Optional[float] = None,
    ):
        """
        Args:
            func: Function(row, col, t, total_rows, total_cols) -> height
            period: Optional cycle period
        """
        self._func = func
        self._period = period

    @property
    def period(self) -> Optional[float]:
        return self._period

    def get_heights(self, t: float, rows: int, cols: int) -> np.ndarray:
        heights = np.zeros((rows, cols))
        for r in range(rows):
            for c in range(cols):
                heights[r, c] = self._func(r, c, t, rows, cols)
        return np.clip(heights, 0.0, 1.0)
```

### Step 6.4: Run all tests

Run: `python -m pytest tests/test_movement_patterns.py -v`
Expected: All PASS

### Step 6.5: Commit

```bash
git add src/movement_patterns.py tests/test_movement_patterns.py
git commit -m "feat: add CustomPattern for user-defined movement functions"
```

---

## Task 7: Contact Model - Base Class and Sampling

**Files:**
- Create: `src/contact_model.py`
- Create: `tests/test_contact_model.py`

### Step 7.1: Write failing test for segment sampling

```python
# tests/test_contact_model.py
import numpy as np
import pytest
from src.body import Segment
from src.contact_model import sample_segment_bottom

def test_sample_segment_bottom_points():
    """Should sample points on bottom surface of segment."""
    segment = Segment(
        name="test",
        dimensions=(0.4, 0.3, 0.1),  # 40cm x 30cm x 10cm
        mass=10.0,
        position=np.array([0.5, 0.5, 0.1])  # Center at z=0.1
    )

    points = sample_segment_bottom(segment, n_samples=9)

    assert points.shape == (9, 3)  # 9 points, each (x, y, z)
    # All z values should be at bottom (center_z - height/2 = 0.1 - 0.05 = 0.05)
    assert np.allclose(points[:, 2], 0.05)
    # Points should be within segment footprint
    assert np.all(points[:, 0] >= 0.3)  # 0.5 - 0.2
    assert np.all(points[:, 0] <= 0.7)  # 0.5 + 0.2
```

### Step 7.2: Run test to verify it fails

Run: `python -m pytest tests/test_contact_model.py::test_sample_segment_bottom_points -v`
Expected: FAIL with "No module named"

### Step 7.3: Implement sample_segment_bottom

```python
# src/contact_model.py
"""Hertzian-inspired contact model for pressure calculation."""
import numpy as np
from typing import List, TYPE_CHECKING

if TYPE_CHECKING:
    from src.body import Segment
    from src.mattress import Mattress


def sample_segment_bottom(segment: 'Segment', n_samples: int = 25) -> np.ndarray:
    """Sample points on the bottom surface of a segment.

    Args:
        segment: Body segment to sample
        n_samples: Number of sample points (should be perfect square for grid)

    Returns:
        Array of shape (n_samples, 3) with world coordinates
    """
    # Grid dimensions
    n_side = int(np.sqrt(n_samples))

    # Half dimensions
    half_w = segment.width / 2
    half_d = segment.depth / 2
    half_h = segment.height / 2

    # Generate grid in local coordinates
    points = []
    for i in range(n_side):
        for j in range(n_side):
            # Spread points across 80% of surface (avoid edges)
            local_x = (i / (n_side - 1) - 0.5) * 0.8 * segment.width if n_side > 1 else 0
            local_y = (j / (n_side - 1) - 0.5) * 0.8 * segment.depth if n_side > 1 else 0
            local_z = -half_h  # Bottom surface

            local_pt = np.array([local_x, local_y, local_z])

            # Apply rotation if segment is rotated
            if hasattr(segment, 'rotation') and not np.allclose(segment.rotation, 0):
                R = segment.get_rotation_matrix()
                local_pt = R @ local_pt

            # Translate to world coordinates
            world_pt = segment.position + local_pt
            points.append(world_pt)

    return np.array(points)
```

### Step 7.4: Run test

Run: `python -m pytest tests/test_contact_model.py::test_sample_segment_bottom_points -v`
Expected: PASS

### Step 7.5: Commit

```bash
git add src/contact_model.py tests/test_contact_model.py
git commit -m "feat: add sample_segment_bottom for contact point sampling"
```

---

## Task 8: Contact Model - Hertzian Pressure Calculation

**Files:**
- Modify: `src/contact_model.py`
- Modify: `tests/test_contact_model.py`

### Step 8.1: Write failing test for HertzianContactModel

```python
# tests/test_contact_model.py (append)
from src.mattress import Mattress
from src.contact_model import HertzianContactModel

def test_hertzian_contact_basic():
    """Should calculate pressure from penetration depth."""
    mattress = Mattress(rows=4, cols=4, column_width=0.2, column_depth=0.2)
    mattress.set_all_heights(0.5)  # All at 50% = 0.075m top

    segment = Segment(
        name="test",
        dimensions=(0.3, 0.3, 0.1),
        mass=10.0,
        position=np.array([0.4, 0.4, 0.05])  # Bottom at z=0, penetrating mattress
    )

    model = HertzianContactModel(stiffness=10000, exponent=1.5)
    pressures = model.calculate_pressure([segment], mattress)

    assert pressures.shape == (4, 4)
    # Should have non-zero pressure where segment contacts
    assert np.sum(pressures) > 0

def test_hertzian_no_contact_when_above():
    """No pressure when segment is above mattress."""
    mattress = Mattress(rows=4, cols=4, column_width=0.2, column_depth=0.2)
    mattress.set_all_heights(0.0)  # Flat at z=0

    segment = Segment(
        name="test",
        dimensions=(0.3, 0.3, 0.1),
        mass=10.0,
        position=np.array([0.4, 0.4, 0.5])  # High above
    )

    model = HertzianContactModel()
    pressures = model.calculate_pressure([segment], mattress)

    assert np.allclose(pressures, 0)
```

### Step 8.2: Run tests to verify they fail

Run: `python -m pytest tests/test_contact_model.py::test_hertzian_contact_basic -v`
Expected: FAIL

### Step 8.3: Implement HertzianContactModel

```python
# src/contact_model.py (append)
from dataclasses import dataclass


@dataclass
class HertzianContactModel:
    """Hertzian-inspired contact model for pressure calculation.

    Pressure = k * penetration^n where penetration is how far the
    segment bottom is below the mattress top.
    """
    stiffness: float = 10000.0  # k in Pa/m^n
    exponent: float = 1.5       # n (1.5 for Hertzian, 1.0 for linear)
    samples_per_segment: int = 25

    def calculate_pressure(
        self,
        segments: List['Segment'],
        mattress: 'Mattress',
    ) -> np.ndarray:
        """Calculate pressure distribution on mattress from body segments.

        Returns:
            2D array (rows x cols) of pressure values in Pascals.
        """
        pressures = np.zeros((mattress.rows, mattress.cols))

        for segment in segments:
            self._add_segment_pressure(segment, mattress, pressures)

        return pressures

    def _add_segment_pressure(
        self,
        segment: 'Segment',
        mattress: 'Mattress',
        pressures: np.ndarray,
    ) -> None:
        """Add pressure contribution from one segment."""
        # Sample points on segment bottom
        sample_points = sample_segment_bottom(segment, self.samples_per_segment)

        # Weight per sample point (distribute segment weight evenly)
        weight_per_point = segment.mass * 9.81 / len(sample_points)

        for point in sample_points:
            x, y, z = point

            # Find which column this point is over
            col_idx = int(x / mattress.column_width)
            row_idx = int(y / mattress.column_depth)

            # Bounds check
            if not (0 <= col_idx < mattress.cols and 0 <= row_idx < mattress.rows):
                continue

            # Get mattress height at this column
            column = mattress.get_column(row_idx, col_idx)
            mattress_top_z = column.get_top_z()

            # Calculate penetration (positive if segment is below mattress top)
            penetration = mattress_top_z - z

            if penetration > 0:
                # Hertzian pressure: P = k * delta^n
                local_pressure = self.stiffness * (penetration ** self.exponent)

                # Add to grid (pressure accumulates from multiple sample points)
                pressures[row_idx, col_idx] += local_pressure
```

### Step 8.4: Run tests

Run: `python -m pytest tests/test_contact_model.py -v`
Expected: All PASS

### Step 8.5: Commit

```bash
git add src/contact_model.py tests/test_contact_model.py
git commit -m "feat: add HertzianContactModel for penetration-based pressure"
```

---

## Task 9: Pressure Accumulator - PressureFrame

**Files:**
- Create: `src/accumulator.py`
- Create: `tests/test_accumulator.py`

### Step 9.1: Write failing test for PressureFrame

```python
# tests/test_accumulator.py
import numpy as np
import pytest
from src.accumulator import PressureFrame

def test_pressure_frame_creation():
    """PressureFrame should store time and pressure data."""
    pressures = np.array([[100, 200], [300, 400]])
    segment_pressures = {"torso": 500.0, "pelvis": 300.0}

    frame = PressureFrame(
        time=1.5,
        pressures=pressures,
        segment_pressures=segment_pressures
    )

    assert frame.time == 1.5
    assert frame.pressures.shape == (2, 2)
    assert frame.segment_pressures["torso"] == 500.0
```

### Step 9.2: Run test to verify it fails

Run: `python -m pytest tests/test_accumulator.py::test_pressure_frame_creation -v`
Expected: FAIL

### Step 9.3: Implement PressureFrame

```python
# src/accumulator.py
"""Pressure accumulation and statistics."""
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class PressureFrame:
    """Single timestep of pressure data."""
    time: float                          # Seconds from simulation start
    pressures: np.ndarray                # (rows × cols) in Pascals
    segment_pressures: Dict[str, float]  # Per-segment total force
```

### Step 9.4: Run test

Run: `python -m pytest tests/test_accumulator.py::test_pressure_frame_creation -v`
Expected: PASS

### Step 9.5: Commit

```bash
git add src/accumulator.py tests/test_accumulator.py
git commit -m "feat: add PressureFrame dataclass"
```

---

## Task 10: Pressure Accumulator - Core Statistics

**Files:**
- Modify: `src/accumulator.py`
- Modify: `tests/test_accumulator.py`

### Step 10.1: Write failing tests for PressureAccumulator

```python
# tests/test_accumulator.py (append)
from src.accumulator import PressureAccumulator

def test_accumulator_time_weighted_average():
    """Should compute average pressure over time."""
    frames = [
        PressureFrame(time=0.0, pressures=np.array([[100.0]]), segment_pressures={}),
        PressureFrame(time=0.1, pressures=np.array([[200.0]]), segment_pressures={}),
        PressureFrame(time=0.2, pressures=np.array([[300.0]]), segment_pressures={}),
    ]
    acc = PressureAccumulator(frames=frames, dt=0.1)

    avg = acc.time_weighted_average()
    # (100 + 200 + 300) / 3 = 200
    assert np.allclose(avg, 200.0)

def test_accumulator_peak_pressures():
    """Should track maximum pressure at each cell."""
    frames = [
        PressureFrame(time=0.0, pressures=np.array([[100.0, 500.0]]), segment_pressures={}),
        PressureFrame(time=0.1, pressures=np.array([[300.0, 200.0]]), segment_pressures={}),
    ]
    acc = PressureAccumulator(frames=frames, dt=0.1)

    peaks = acc.peak_pressures()
    assert peaks[0, 0] == 300.0
    assert peaks[0, 1] == 500.0

def test_accumulator_pressure_time_integral():
    """Should compute integral of pressure over time."""
    frames = [
        PressureFrame(time=0.0, pressures=np.array([[100.0]]), segment_pressures={}),
        PressureFrame(time=0.1, pressures=np.array([[100.0]]), segment_pressures={}),
    ]
    acc = PressureAccumulator(frames=frames, dt=0.1)

    pti = acc.pressure_time_integral()
    # 100 Pa * 0.2 s = 20 Pa·s (2 frames spanning 0.2s total)
    assert np.allclose(pti, 20.0)

def test_accumulator_time_above_threshold():
    """Should count time each cell exceeds threshold."""
    frames = [
        PressureFrame(time=0.0, pressures=np.array([[1000.0]]), segment_pressures={}),
        PressureFrame(time=0.1, pressures=np.array([[5000.0]]), segment_pressures={}),
        PressureFrame(time=0.2, pressures=np.array([[5000.0]]), segment_pressures={}),
        PressureFrame(time=0.3, pressures=np.array([[1000.0]]), segment_pressures={}),
    ]
    acc = PressureAccumulator(frames=frames, dt=0.1)

    # Threshold = 4000, exceeded at t=0.1 and t=0.2 (2 frames * 0.1s = 0.2s)
    time_above = acc.time_above_threshold(4000.0)
    assert np.allclose(time_above, 0.2)
```

### Step 10.2: Run tests to verify they fail

Run: `python -m pytest tests/test_accumulator.py -v`
Expected: FAIL on new tests

### Step 10.3: Implement PressureAccumulator

```python
# src/accumulator.py (append)

@dataclass
class PressureAccumulator:
    """Collects and analyzes pressure over simulation duration."""
    frames: List[PressureFrame]
    dt: float  # Time step between frames

    def pressure_time_integral(self) -> np.ndarray:
        """(rows × cols) of ∫P dt — Pa·seconds per cell."""
        if not self.frames:
            return np.array([])

        total = np.zeros_like(self.frames[0].pressures)
        for frame in self.frames:
            total += frame.pressures * self.dt
        return total

    def time_weighted_average(self) -> np.ndarray:
        """(rows × cols) of mean pressure over duration."""
        if not self.frames:
            return np.array([])

        total = np.zeros_like(self.frames[0].pressures)
        for frame in self.frames:
            total += frame.pressures
        return total / len(self.frames)

    def peak_pressures(self) -> np.ndarray:
        """(rows × cols) of max pressure seen at each cell."""
        if not self.frames:
            return np.array([])

        peak = np.zeros_like(self.frames[0].pressures)
        for frame in self.frames:
            peak = np.maximum(peak, frame.pressures)
        return peak

    def time_above_threshold(self, threshold_pa: float) -> np.ndarray:
        """(rows × cols) of seconds each cell exceeded threshold."""
        if not self.frames:
            return np.array([])

        time_above = np.zeros_like(self.frames[0].pressures)
        for frame in self.frames:
            time_above += (frame.pressures > threshold_pa).astype(float) * self.dt
        return time_above
```

### Step 10.4: Run all tests

Run: `python -m pytest tests/test_accumulator.py -v`
Expected: All PASS

### Step 10.5: Commit

```bash
git add src/accumulator.py tests/test_accumulator.py
git commit -m "feat: add PressureAccumulator with time integration methods"
```

---

## Task 11: Pressure Accumulator - Zone Statistics

**Files:**
- Modify: `src/accumulator.py`
- Modify: `tests/test_accumulator.py`

### Step 11.1: Write failing test for zone_statistics

```python
# tests/test_accumulator.py (append)
from src.clinical_zones import ZoneStats

def test_accumulator_zone_statistics():
    """Should compute stats for a clinical zone."""
    # 10 rows, zone "sacrum" is rows 4-6 (0.45-0.60 of 10 rows)
    pressures = np.zeros((10, 4))
    pressures[4:6, :] = 5000.0  # High pressure in sacrum zone

    frames = [
        PressureFrame(time=0.0, pressures=pressures.copy(), segment_pressures={}),
        PressureFrame(time=0.1, pressures=pressures.copy(), segment_pressures={}),
    ]
    acc = PressureAccumulator(frames=frames, dt=0.1)

    stats = acc.zone_statistics("sacrum", total_rows=10)

    assert isinstance(stats, ZoneStats)
    assert stats.peak_pressure == 5000.0
    assert stats.mean_pressure == 5000.0
    # Time above 4266 Pa (32 mmHg) = 0.2s
    assert np.isclose(stats.time_above_threshold, 0.2)
```

### Step 11.2: Run test to verify it fails

Run: `python -m pytest tests/test_accumulator.py::test_accumulator_zone_statistics -v`
Expected: FAIL

### Step 11.3: Implement zone_statistics

```python
# src/accumulator.py (add import at top)
from src.clinical_zones import ZoneStats, get_zone_rows, CAPILLARY_CLOSING_PRESSURE

# Add method to PressureAccumulator class:

    def zone_statistics(
        self,
        zone_name: str,
        total_rows: int,
    ) -> ZoneStats:
        """Compute statistics for a clinical zone.

        Args:
            zone_name: Name of zone (e.g., "sacrum", "heels")
            total_rows: Total rows in the mattress

        Returns:
            ZoneStats with pressure metrics for the zone
        """
        start_row, end_row = get_zone_rows(zone_name, total_rows)

        # Extract zone pressures from each frame
        zone_pressures = []
        for frame in self.frames:
            zone_data = frame.pressures[start_row:end_row, :]
            zone_pressures.append(zone_data)

        if not zone_pressures:
            return ZoneStats(0.0, 0.0, 0.0, 0.0)

        # Stack into 3D array: (n_frames, zone_rows, cols)
        stacked = np.stack(zone_pressures)

        peak = float(np.max(stacked))
        mean = float(np.mean(stacked))
        pti = float(np.sum(stacked) * self.dt)

        # Time above threshold (per-cell, then take max across zone)
        time_above_per_cell = np.sum(
            (stacked > CAPILLARY_CLOSING_PRESSURE).astype(float), axis=0
        ) * self.dt
        time_above = float(np.max(time_above_per_cell))

        return ZoneStats(
            peak_pressure=peak,
            mean_pressure=mean,
            pressure_time_integral=pti,
            time_above_threshold=time_above,
        )
```

### Step 11.4: Run all tests

Run: `python -m pytest tests/test_accumulator.py -v`
Expected: All PASS

### Step 11.5: Commit

```bash
git add src/accumulator.py tests/test_accumulator.py
git commit -m "feat: add zone_statistics to PressureAccumulator"
```

---

## Task 12: Pressure Accumulator - Export Methods

**Files:**
- Modify: `src/accumulator.py`
- Modify: `tests/test_accumulator.py`

### Step 12.1: Write failing test for to_arrays

```python
# tests/test_accumulator.py (append)

def test_accumulator_to_arrays():
    """Should export all data as dict of arrays."""
    pressures = np.array([[100.0, 200.0]])
    frames = [
        PressureFrame(time=0.0, pressures=pressures, segment_pressures={"a": 10.0}),
    ]
    acc = PressureAccumulator(frames=frames, dt=0.1)

    arrays = acc.to_arrays()

    assert "time_weighted_average" in arrays
    assert "peak_pressures" in arrays
    assert "pressure_time_integral" in arrays
    assert "times" in arrays
    assert arrays["times"] == [0.0]
```

### Step 12.2: Run test to verify it fails

Run: `python -m pytest tests/test_accumulator.py::test_accumulator_to_arrays -v`
Expected: FAIL

### Step 12.3: Implement to_arrays

```python
# src/accumulator.py (add method to PressureAccumulator)

    def to_arrays(self) -> Dict[str, any]:
        """Export all data as dict of arrays for Python analysis."""
        return {
            "times": [f.time for f in self.frames],
            "time_weighted_average": self.time_weighted_average(),
            "peak_pressures": self.peak_pressures(),
            "pressure_time_integral": self.pressure_time_integral(),
            "frames": [f.pressures for f in self.frames],
        }
```

### Step 12.4: Run test

Run: `python -m pytest tests/test_accumulator.py::test_accumulator_to_arrays -v`
Expected: PASS

### Step 12.5: Write failing test for to_csv

```python
# tests/test_accumulator.py (append)
import tempfile
import os

def test_accumulator_to_csv():
    """Should export to CSV file."""
    pressures = np.array([[100.0, 200.0], [300.0, 400.0]])
    frames = [
        PressureFrame(time=0.0, pressures=pressures, segment_pressures={}),
        PressureFrame(time=0.1, pressures=pressures * 2, segment_pressures={}),
    ]
    acc = PressureAccumulator(frames=frames, dt=0.1)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "test.csv")
        acc.to_csv(path)

        assert os.path.exists(path)
        with open(path) as f:
            content = f.read()
        assert "time" in content
        assert "0.0" in content
```

### Step 12.6: Run test to verify it fails

Run: `python -m pytest tests/test_accumulator.py::test_accumulator_to_csv -v`
Expected: FAIL

### Step 12.7: Implement to_csv

```python
# src/accumulator.py (add method to PressureAccumulator)

    def to_csv(self, path: str) -> None:
        """Export time series data to CSV file.

        Exports one row per timestep with flattened pressure grid.
        """
        import csv

        if not self.frames:
            return

        rows, cols = self.frames[0].pressures.shape

        # Header: time, cell_0_0, cell_0_1, ...
        headers = ["time"]
        for r in range(rows):
            for c in range(cols):
                headers.append(f"cell_{r}_{c}")

        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(headers)

            for frame in self.frames:
                row = [frame.time] + frame.pressures.flatten().tolist()
                writer.writerow(row)
```

### Step 12.8: Run all tests

Run: `python -m pytest tests/test_accumulator.py -v`
Expected: All PASS

### Step 12.9: Write failing test for summary_report

```python
# tests/test_accumulator.py (append)

def test_accumulator_summary_report():
    """Should generate text summary report."""
    pressures = np.zeros((20, 8))
    pressures[9:12, :] = 5000.0  # Sacrum area

    frames = [
        PressureFrame(time=0.0, pressures=pressures, segment_pressures={}),
        PressureFrame(time=0.1, pressures=pressures, segment_pressures={}),
    ]
    acc = PressureAccumulator(frames=frames, dt=0.1)

    report = acc.summary_report(total_rows=20)

    assert "Sacrum" in report or "sacrum" in report
    assert "Peak" in report or "peak" in report
```

### Step 12.10: Run test to verify it fails

Run: `python -m pytest tests/test_accumulator.py::test_accumulator_summary_report -v`
Expected: FAIL

### Step 12.11: Implement summary_report

```python
# src/accumulator.py (add import at top)
from src.clinical_zones import CLINICAL_ZONES

# Add method to PressureAccumulator:

    def summary_report(self, total_rows: int, pattern_name: str = "unknown") -> str:
        """Generate text summary report with key metrics."""
        if not self.frames:
            return "No data collected."

        duration = self.frames[-1].time - self.frames[0].time + self.dt

        lines = [
            f"Simulation: {duration:.1f}s, {pattern_name} pattern",
            "=" * 50,
            "",
            "Zone Statistics:",
            f"{'Zone':<12} {'Peak (Pa)':>10} {'Mean (Pa)':>10} {'Time >32mmHg':>12} {'PTI (Pa·s)':>12}",
        ]

        for zone_name in CLINICAL_ZONES:
            stats = self.zone_statistics(zone_name, total_rows)
            lines.append(
                f"{zone_name:<12} {stats.peak_pressure:>10.0f} "
                f"{stats.mean_pressure:>10.0f} {stats.time_above_threshold:>11.1f}s "
                f"{stats.pressure_time_integral:>12.0f}"
            )

        return "\n".join(lines)
```

### Step 12.12: Run all tests

Run: `python -m pytest tests/test_accumulator.py -v`
Expected: All PASS

### Step 12.13: Commit

```bash
git add src/accumulator.py tests/test_accumulator.py
git commit -m "feat: add export methods to PressureAccumulator (to_arrays, to_csv, summary_report)"
```

---

## Task 13: Simulation Runner

**Files:**
- Create: `src/simulation_runner.py`
- Create: `tests/test_simulation_runner.py`

### Step 13.1: Write failing test for SimulationRunner

```python
# tests/test_simulation_runner.py
import numpy as np
import pytest
from src.body import Body
from src.mattress import Mattress
from src.movement_patterns import StaticPattern
from src.simulation_runner import SimulationRunner
from src.accumulator import PressureAccumulator

def test_simulation_runner_basic():
    """Should run simulation and return accumulator."""
    body = Body()
    mattress = Mattress(rows=16, cols=8, column_width=0.1, column_depth=0.1)

    runner = SimulationRunner(body, mattress)
    pattern = StaticPattern(height=0.5)

    result = runner.run(pattern, duration=0.5, dt=0.1)

    assert isinstance(result, PressureAccumulator)
    assert len(result.frames) == 5  # 0.0, 0.1, 0.2, 0.3, 0.4
    assert result.frames[0].time == 0.0
    assert result.frames[-1].time == pytest.approx(0.4)

def test_simulation_runner_pressure_shape():
    """Pressure arrays should match mattress dimensions."""
    body = Body()
    mattress = Mattress(rows=10, cols=5, column_width=0.1, column_depth=0.1)

    runner = SimulationRunner(body, mattress)
    pattern = StaticPattern(height=0.5)

    result = runner.run(pattern, duration=0.2, dt=0.1)

    assert result.frames[0].pressures.shape == (10, 5)
```

### Step 13.2: Run tests to verify they fail

Run: `python -m pytest tests/test_simulation_runner.py -v`
Expected: FAIL with "No module named"

### Step 13.3: Implement SimulationRunner

```python
# src/simulation_runner.py
"""Top-level simulation orchestrator."""
import numpy as np
from typing import Callable, Optional, List
from dataclasses import dataclass

from src.body import Body
from src.mattress import Mattress
from src.simulator import Simulator
from src.movement_patterns import MovementPattern
from src.contact_model import HertzianContactModel
from src.accumulator import PressureFrame, PressureAccumulator


@dataclass
class SimulationRunner:
    """Run time-based pressure simulation with movement patterns."""
    body: Body
    mattress: Mattress
    contact_model: HertzianContactModel = None
    settle_iterations: int = 50  # Iterations per timestep for quasi-static settling

    def __post_init__(self):
        if self.contact_model is None:
            self.contact_model = HertzianContactModel()
        self._simulator = Simulator(self.body, self.mattress)

    def run(
        self,
        pattern: MovementPattern,
        duration: float,
        dt: float = 0.1,
        on_frame: Optional[Callable[[PressureFrame], None]] = None,
    ) -> PressureAccumulator:
        """Run simulation and return accumulated pressure data.

        Args:
            pattern: Movement pattern defining mattress heights over time
            duration: Total simulation time in seconds
            dt: Time step between frames
            on_frame: Optional callback for each frame (for live visualization)

        Returns:
            PressureAccumulator with all collected frames
        """
        frames: List[PressureFrame] = []
        t = 0.0

        while t < duration:
            # Update mattress heights from pattern
            heights = pattern.get_heights(t, self.mattress.rows, self.mattress.cols)
            self.mattress.set_heights_from_array(heights)

            # Settle body onto mattress (quasi-static)
            self._simulator.reset_body_position()
            self._simulator.settle(max_iterations=self.settle_iterations)

            # Calculate pressure using contact model
            pressures = self.contact_model.calculate_pressure(
                self.body.segments, self.mattress
            )

            # Compute per-segment pressures
            segment_pressures = {}
            for seg in self.body.segments:
                seg_pressure = self.contact_model.calculate_pressure([seg], self.mattress)
                segment_pressures[seg.name] = float(np.sum(seg_pressure))

            # Create frame
            frame = PressureFrame(
                time=t,
                pressures=pressures.copy(),
                segment_pressures=segment_pressures,
            )
            frames.append(frame)

            if on_frame:
                on_frame(frame)

            t += dt

        return PressureAccumulator(frames=frames, dt=dt)
```

### Step 13.4: Run tests

Run: `python -m pytest tests/test_simulation_runner.py -v`
Expected: All PASS

### Step 13.5: Write test for on_frame callback

```python
# tests/test_simulation_runner.py (append)

def test_simulation_runner_callback():
    """Should call on_frame for each timestep."""
    body = Body()
    mattress = Mattress(rows=8, cols=4, column_width=0.1, column_depth=0.1)

    runner = SimulationRunner(body, mattress)
    pattern = StaticPattern(height=0.5)

    callback_times = []
    def my_callback(frame):
        callback_times.append(frame.time)

    runner.run(pattern, duration=0.3, dt=0.1, on_frame=my_callback)

    assert len(callback_times) == 3
    assert callback_times == [0.0, 0.1, 0.2]
```

### Step 13.6: Run all tests

Run: `python -m pytest tests/test_simulation_runner.py -v`
Expected: All PASS

### Step 13.7: Commit

```bash
git add src/simulation_runner.py tests/test_simulation_runner.py
git commit -m "feat: add SimulationRunner orchestrating time-based simulation"
```

---

## Task 14: Integration Test

**Files:**
- Modify: `tests/test_integration.py`

### Step 14.1: Write integration test for full workflow

```python
# tests/test_integration.py (append at end)
import numpy as np
from src.body import Body
from src.mattress import Mattress
from src.movement_patterns import WavePattern, CompositePattern, ZoneCyclePattern
from src.simulation_runner import SimulationRunner
from src.clinical_zones import CAPILLARY_CLOSING_PRESSURE

def test_full_simulation_workflow():
    """Integration test: run full simulation with wave pattern."""
    # Setup
    body = Body()
    mattress = Mattress(rows=32, cols=16, column_width=0.05, column_depth=0.05)

    # Create wave pattern
    pattern = WavePattern.from_preset("wave_vertical", speed=0.5, amplitude=0.15)

    # Run simulation
    runner = SimulationRunner(body, mattress)
    results = runner.run(pattern, duration=2.0, dt=0.1)

    # Verify results
    assert len(results.frames) == 20

    # Check pressure was recorded
    total_pressure = np.sum(results.peak_pressures())
    assert total_pressure > 0

    # Check zone statistics work
    sacrum_stats = results.zone_statistics("sacrum", total_rows=32)
    assert sacrum_stats.peak_pressure >= 0

    # Check export works
    report = results.summary_report(total_rows=32, pattern_name="wave_vertical")
    assert "sacrum" in report.lower()

def test_composite_pattern_simulation():
    """Integration test: composite pattern with wave + zone cycling."""
    body = Body()
    mattress = Mattress(rows=20, cols=10, column_width=0.08, column_depth=0.08)

    # Composite: gentle wave + zone relief
    pattern = CompositePattern([
        WavePattern(direction="vertical", speed=0.3, amplitude=0.1),
        ZoneCyclePattern(zones=["top", "bottom"], cycle_time=4.0),
    ], blend_mode="average")

    runner = SimulationRunner(body, mattress)
    results = runner.run(pattern, duration=4.0, dt=0.2)

    # Should have collected frames
    assert len(results.frames) == 20

    # Time-weighted average should exist
    avg = results.time_weighted_average()
    assert avg.shape == (20, 10)
```

### Step 14.2: Run integration tests

Run: `python -m pytest tests/test_integration.py -v`
Expected: All PASS

### Step 14.3: Commit

```bash
git add tests/test_integration.py
git commit -m "test: add integration tests for full simulation workflow"
```

---

## Task 15: Run Full Test Suite

### Step 15.1: Run all tests

Run: `python -m pytest tests/ -v`
Expected: All PASS

### Step 15.2: Final commit

```bash
git add -A
git commit -m "feat: complete precision pressure mapping implementation

New modules:
- clinical_zones.py: Zone definitions and ZoneStats
- movement_patterns.py: MovementPattern ABC with Wave, Zone, Composite, Custom
- contact_model.py: HertzianContactModel for penetration-based pressure
- accumulator.py: PressureAccumulator with time integration and export
- simulation_runner.py: Top-level orchestrator

All tests passing."
```

---

## Summary

| Task | Component | Files |
|------|-----------|-------|
| 1 | Clinical Zones | `src/clinical_zones.py`, `tests/test_clinical_zones.py` |
| 2-6 | Movement Patterns | `src/movement_patterns.py`, `tests/test_movement_patterns.py` |
| 7-8 | Contact Model | `src/contact_model.py`, `tests/test_contact_model.py` |
| 9-12 | Accumulator | `src/accumulator.py`, `tests/test_accumulator.py` |
| 13 | Simulation Runner | `src/simulation_runner.py`, `tests/test_simulation_runner.py` |
| 14-15 | Integration | `tests/test_integration.py` |

**Total: 15 tasks, ~45 commits**
