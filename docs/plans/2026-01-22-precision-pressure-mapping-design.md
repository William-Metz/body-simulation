# Precision Pressure Mapping Design

## Overview

Redesign the pressure simulation system to support:
- Precise mathematical contact mechanics (replacing simplified bounding-box model)
- Definable mattress movement patterns over time
- Accumulated pressure statistics across body segments and clinical zones
- Export to multiple formats for research analysis

**Goal:** Enable research into pressure ulcer prevention through dynamic mattress control.

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                      SimulationRunner                           │
│  - Takes: MovementPattern, duration, time_step                  │
│  - Runs: time loop calling existing Simulator.settle()          │
│  - Collects: PressureFrame per timestep                         │
└─────────────────────────────────────────────────────────────────┘
                              │
       ┌──────────────────────┼──────────────────────┐
       ▼                      ▼                      ▼
┌──────────────────┐  ┌───────────────────┐  ┌──────────────────┐
│ MovementPattern  │  │ ContactModel      │  │ PressureAccum    │
│                  │  │                   │  │                  │
│ Wraps existing   │  │ Hertzian-like     │  │ - Time integral  │
│ animated presets │  │ contact physics   │  │ - Zone mapping   │
│ + custom funcs   │  │ with sub-cell     │  │ - Statistics     │
│                  │  │ sampling          │  │ - Export         │
└──────────────────┘  └───────────────────┘  └──────────────────┘
        │                                            │
        ▼                                            ▼
┌──────────────────┐                      ┌──────────────────────┐
│ Existing presets │                      │ ClinicalZones        │
│ - wave_vertical  │                      │ Maps body regions to │
│ - wave_horizontal│                      │ ulcer risk areas     │
│ - body_contour   │                      │ (sacrum, heels, etc) │
└──────────────────┘                      └──────────────────────┘
```

## Components

### 1. MovementPattern System

Unified interface for defining mattress motion over time.

```python
class MovementPattern:
    """Defines how mattress heights change over time."""

    def get_heights(self, t: float) -> np.ndarray:
        """Return (rows × cols) height array for time t (seconds)."""
        ...

    @property
    def period(self) -> float | None:
        """Cycle duration in seconds, or None if non-repeating."""
        ...
```

**Built-in pattern types:**

| Pattern | Description | Parameters |
|---------|-------------|------------|
| `WavePattern` | Wraps existing wave presets | direction, amplitude, wavelength, speed |
| `ZoneCyclePattern` | Alternating zone inflation | zones, cycle_time, dwell_time |
| `TargetedOffloadPattern` | Drop high-pressure areas | pressure_threshold, relief_duration |
| `CompositePattern` | Combine multiple patterns | patterns[], blend_mode |
| `CustomPattern` | User-defined function | `fn(row, col, t) → height` |

**Example:**

```python
# Wrap existing vertical wave
pattern = WavePattern.from_preset("wave_vertical", speed=0.5)

# Zone cycling
pattern = ZoneCyclePattern(
    zones=["head", "shoulders", "pelvis", "legs"],
    cycle_time=30.0,
    dwell_time=7.5
)

# Composite pattern
pattern = CompositePattern([
    WavePattern.from_preset("wave_vertical", speed=0.2, amplitude=0.1),
    ZoneCyclePattern(zones=["sacrum", "heels"], cycle_time=60.0)
], blend_mode="add")
```

### 2. ContactModel (Hertzian-Inspired Physics)

Replaces simplified bounding-box overlap with penetration-based contact mechanics.

**Algorithm:**

```
For each body segment contacting mattress:

1. Sample contact points along segment bottom surface
   (not just bounding box—actual geometry)

2. For each sample point, compute:
   - Penetration depth δ = mattress_top_z - point_z
   - Local pressure P = k * δ^n  (Hertzian: n ≈ 1.5)
   - k = column stiffness (softer column → lower k)

3. Integrate pressure over contact area for total force

4. Verify: total force ≈ segment_weight (conservation check)
```

**Parameters:**

| Parameter | Meaning | Typical value |
|-----------|---------|---------------|
| `k` | Column stiffness (Pa/m^n) | 5000-20000 |
| `n` | Nonlinearity exponent | 1.0 (linear) to 1.5 (Hertzian) |
| `samples_per_segment` | Spatial resolution | 25-100 points |

**Why this improves precision:**

- Current model: bounding-box overlap changes discontinuously
- New model: small movements → small pressure changes (continuous)
- Accounts for mattress compliance (softer = larger contact area, lower peak)

### 3. PressureAccumulator

Collects pressure data over time and computes statistics.

```python
@dataclass
class PressureFrame:
    """Single timestep of pressure data."""
    time: float                          # Seconds from simulation start
    pressures: np.ndarray                # (rows × cols) in Pascals
    segment_pressures: Dict[str, float]  # Per-segment total force

@dataclass
class PressureAccumulator:
    """Collects and analyzes pressure over simulation duration."""
    frames: List[PressureFrame]
    dt: float

    def pressure_time_integral(self) -> np.ndarray:
        """(rows × cols) of ∫P dt — Pa·seconds per cell."""

    def time_weighted_average(self) -> np.ndarray:
        """(rows × cols) of mean pressure over duration."""

    def peak_pressures(self) -> np.ndarray:
        """(rows × cols) of max pressure seen at each cell."""

    def time_above_threshold(self, threshold_pa: float) -> np.ndarray:
        """(rows × cols) of seconds each cell exceeded threshold."""

    def zone_statistics(self, zone: str) -> ZoneStats:
        """Aggregate stats for a clinical zone."""
```

### 4. Clinical Zones

Maps body regions to pressure ulcer risk areas.

```python
CLINICAL_ZONES = {
    "occiput":   {"segments": ["head"],                    "row_range": (0.0, 0.12)},
    "scapulae":  {"segments": ["torso"],                   "row_range": (0.15, 0.30)},
    "sacrum":    {"segments": ["pelvis"],                  "row_range": (0.45, 0.60)},
    "heels":     {"segments": ["left_foot", "right_foot"], "row_range": (0.88, 1.0)},
}
```

**ZoneStats output:**

```python
@dataclass
class ZoneStats:
    peak_pressure: float        # Max pressure in zone (Pa)
    mean_pressure: float        # Time-averaged pressure (Pa)
    pressure_time_integral: float  # Total PTI (Pa·s)
    time_above_32mmHg: float    # Seconds above capillary closing pressure
```

### 5. SimulationRunner

Top-level orchestrator.

```python
class SimulationRunner:
    def __init__(
        self,
        body: Body,
        mattress: Mattress,
        contact_model: ContactModel = None,
    ):
        ...

    def run(
        self,
        pattern: MovementPattern,
        duration: float,
        dt: float = 0.1,
        on_frame: Callable = None,
    ) -> PressureAccumulator:
        ...
```

**Usage:**

```python
body = Body()
mattress = Mattress(rows=32, cols=16, column_width=0.05, column_depth=0.05)

pattern = CompositePattern([
    WavePattern.from_preset("wave_vertical", speed=0.3, amplitude=0.15),
    ZoneCyclePattern(zones=["sacrum", "heels"], cycle_time=60.0)
], blend_mode="add")

runner = SimulationRunner(body, mattress)
results = runner.run(pattern, duration=300.0, dt=0.1)  # 5 minutes

print(results.summary_report())
results.to_csv("pressure_data.csv")
results.plot_accumulated()
```

## Output Formats

| Format | Method | Contents |
|--------|--------|----------|
| NumPy | `.to_arrays()` | Dict of all arrays for Python analysis |
| CSV | `.to_csv(path)` | Time series + zone summaries |
| Summary | `.summary_report()` | Text report with key metrics |
| Heatmap | `.plot_accumulated()` | Visual of time-weighted pressure |

**Example summary report:**

```
Simulation: 5 minutes, wave_vertical pattern
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Zone Statistics:
                 Peak (Pa)   Mean (Pa)   Time >32mmHg   PTI (Pa·s)
  Sacrum            4,521       2,103        42.3s        63,090
  Heels             3,892       1,456        28.1s        43,680
  Scapulae          2,845       1,234        12.5s        37,020
  Occiput           1,523         892         0.0s        26,760

Segment Totals:
  pelvis: 847 N·s cumulative load
  torso:  612 N·s cumulative load
  ...
```

## File Structure

New files to create:

```
src/
├── movement_patterns.py   # MovementPattern classes
├── contact_model.py       # HertzianContact physics
├── accumulator.py         # PressureAccumulator & ZoneStats
├── clinical_zones.py      # Zone definitions & mapping
└── simulation_runner.py   # Top-level orchestrator
```

Existing files (minimal changes):

- `simulator.py` — still used for quasi-static settling
- `presets.py` — wrapped by MovementPattern
- `visualizer.py` — may add accumulated heatmap view

## Design Decisions

1. **Quasi-static body response** — body instantly re-settles as mattress moves (no inertia)
2. **Hertzian contact exponent** — start with n=1.5, make configurable
3. **Time step default** — 100ms balances precision vs computation
4. **Clinical threshold** — 32 mmHg (4,266 Pa) capillary closing pressure

## Performance Estimate

- 13 segments × 50 samples × 512 columns = ~330K distance checks per frame
- At 100ms timestep, 5 minute simulation = 3,000 frames
- Estimated runtime: <1 minute for full simulation (NumPy vectorized)
