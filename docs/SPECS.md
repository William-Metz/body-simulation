# Body Simulation System - Specification Document

## 1. Executive Summary

### Purpose
A Python-based interactive simulator for visualizing human body pressure distribution on configurable air mattresses, designed for pressure ulcer prevention research.

### Target Users
- Medical researchers studying pressure ulcer formation
- Clinical engineers designing pressure-relieving mattresses
- Healthcare professionals evaluating patient positioning

### Core Problem
Pressure ulcers (bedsores) develop when sustained pressure restricts blood flow to tissue. This simulator enables researchers to:
- Visualize pressure hotspots across body segments
- Test different mattress configurations and movement patterns
- Analyze accumulated pressure over time in clinical zones (sacrum, heels, scapulae, occiput)

### Key Capabilities
- 3D visualization of body-mattress interaction
- Real-time pressure heatmap display
- Configurable mattress presets and animated wave patterns
- Articulated body model with joint constraints
- Time-based simulation with pressure accumulation tracking

---

## 2. Functional Requirements

### FR-1: Body Model
- System shall represent a human body as 13 rigid segments: head, torso, pelvis, upper_arms (×2), forearms (×2), thighs (×2), lower_legs (×2), feet (×2)
- Each segment shall have configurable dimensions, mass, position, and rotation (Euler angles XYZ)
- Total body mass shall default to ~70kg distributed anatomically
- Body shall support optional skeletal articulation via 12 joints with angle constraints

### FR-2: Mattress Model
- System shall represent mattress as a grid of independent air columns (default: 32×16)
- Each column shall have configurable height (0.0-1.0 normalized scale)
- Column dimensions shall default to 5cm × 5cm
- System shall support preset patterns: flat, alternating, wave, body contour, pressure relief cycles

### FR-3: Physics Simulation
- System shall simulate gravity-based settling of body onto mattress
- Settling shall converge when movement < 0.1mm between iterations
- Articulated mode shall propagate positions through joint hierarchy using energy minimization
- Joint solving shall respect angle limits and stiffness parameters

### FR-4: Pressure Calculation
- System shall compute contact pressure (Pascals) on body tissue at each contact point with the mattress
- Pressure represents force per unit area on skin/tissue surface where body contacts mattress columns
- Pressure formula: `(segment_mass × gravity × contact_fraction) / contact_area`
- System shall map pressure values to body surface for identifying tissue at risk of ulceration
- High-pressure zones (sacrum, heels, scapulae, occiput) shall be tracked for clinical analysis
- System shall support pressure accumulation over time (pressure × duration) for ulcer risk assessment

### FR-5: Visualization
- System shall render 3D interactive view (rotate/zoom/pan)
- System shall display pressure heatmap overlay (red=high, green=low)
- System shall support animated wave patterns with configurable speed/direction

---

## 3. Technical Specifications

### TS-1: Architecture

```
┌─────────────────────────────────────────────────────┐
│              Application Layer (main.py)            │
│  - UI controls, animation state, preset switching   │
└─────────────────────────────────────────────────────┘
                         │
        ┌────────────────┼────────────────┐
        ▼                ▼                ▼
┌──────────────┐  ┌────────────┐  ┌──────────────┐
│  Simulator   │  │ Visualizer │  │   Presets    │
│  (physics)   │  │ (PyVista)  │  │  (patterns)  │
└──────────────┘  └────────────┘  └──────────────┘
        │                │
        ▼                ▼
┌─────────────────────────────────────────────────────┐
│                   Core Models                        │
│  Body, Skeleton, Segment, Mattress, Column          │
└─────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────┐
│               Pressure Module                        │
│  Contact detection, tissue pressure calculation     │
└─────────────────────────────────────────────────────┘
```

### TS-2: Data Structures

| Structure | Fields | Purpose |
|-----------|--------|---------|
| `Segment` | name, dimensions (w,d,h), mass, position, velocity, rotation | Rigid body part |
| `Joint` | parent/child segments, anchors, axis, angle limits, stiffness | Articulation constraint |
| `Skeleton` | segments dict, joints list, root_segment | Hierarchical body structure |
| `Body` | segments list, skeleton (optional) | Complete body model |
| `Column` | row, col, width, depth, height | Single mattress cell |
| `Mattress` | rows, cols, column dimensions, columns grid | Air mattress surface |

### TS-3: Key Algorithms

- **Settling**: Iterative gravity + damping (0.8) until convergence < 0.1mm
- **Joint solving**: Sample N angles within limits, minimize energy function
- **Energy function**: `penetration² × 100 + floating_gap² + stiffness × (angle - rest)²`
- **Rotation**: Euler XYZ → 3×3 rotation matrix transformation

---

## 4. Module Interfaces

### Body Module (`src/body.py`)

```python
class Segment:
    name: str
    dimensions: tuple[float, float, float]  # width, depth, height (meters)
    mass: float                              # kilograms
    position: np.ndarray                     # [x, y, z] center position
    rotation: np.ndarray                     # [rx, ry, rz] Euler angles (radians)

    def get_rotation_matrix() -> np.ndarray   # 3×3 rotation matrix
    def get_bounding_box() -> tuple           # (min_corner, max_corner)

class Body:
    segments: list[Segment]
    skeleton: Skeleton | None

    # Standard body with 13 segments is auto-created on instantiation
    # Skeleton is auto-created for standard bodies with required segments
```

### Simulator Module (`src/simulator.py`)

```python
class Simulator:
    def __init__(body: Body, mattress: Mattress, articulation_enabled: bool = True)
    def settle(max_iterations: int = 200, on_step: Callable = None) -> bool  # Returns True if converged
    def reset_body_position() -> None              # Reset body for re-settling
```

### Pressure Module (`src/pressure.py`)

```python
@dataclass
class ContactPoint:
    position: np.ndarray  # World position (x, y, z) of contact
    pressure: float       # Pressure in Pascals at this point
    segment_name: str     # Which body segment this point belongs to

def calculate_contact_points(segments: list[Segment], mattress: Mattress,
                             samples_per_segment: int = 25) -> list[ContactPoint]
    # Returns list of contact points with pressure at actual contact locations
    # Only includes points where segment bottom surface touches mattress
```

### Visualizer Module (`src/visualizer.py`)

```python
class Visualizer:
    def __init__(body: Body, mattress: Mattress)
    def update_contact_points_display(contact_points: list[ContactPoint])
        # Display pressure at actual contact points as colored patches
        # Only shows pressure where body touches mattress (not entire segment)
    def update_body_meshes()
        # Update segment positions (skin color, no pressure coloring)
    def update_mattress_meshes()
    def show()
```

---

## 5. Clinical Zones & Pressure Accumulation

### Clinical Zone Definitions

| Zone | Body Segments | Clinical Significance |
|------|---------------|----------------------|
| Occiput | Head (posterior) | High risk when supine |
| Scapulae | Upper torso (bilateral) | Shoulder blade pressure points |
| Sacrum | Pelvis (posterior) | Highest ulcer incidence site |
| Heels | Feet (posterior) | Second most common ulcer site |

### Pressure Risk Thresholds

- Normal capillary pressure: ~32 mmHg (4.3 kPa)
- Tissue damage risk: sustained pressure > 32 mmHg
- High risk: pressure × time integral exceeding threshold

### Planned Accumulation Features

```python
class PressureAccumulator:
    def record_frame(time: float, pressures: np.ndarray)
    def get_zone_stats(zone: str) -> ZoneStats  # max, mean, time_above_threshold
    def get_cumulative_pressure() -> np.ndarray  # Pressure × time integral
    def export_csv(path: str)                    # Time-series data export
    def export_report() -> dict                  # Summary statistics

class ZoneStats:
    zone_name: str
    max_pressure: float      # Peak pressure (Pa)
    mean_pressure: float     # Average over time (Pa)
    time_above_threshold: float  # Seconds above risk threshold
    cumulative_exposure: float   # Pressure-time integral (Pa·s)
```

---

## 6. Movement Patterns & Animation

### Mattress Movement Patterns

| Pattern | Description | Parameters |
|---------|-------------|------------|
| Static | Fixed column heights | preset name |
| Wave Vertical | Sine wave along body length | speed, amplitude, wavelength |
| Wave Horizontal | Sine wave across body width | speed, amplitude, wavelength |
| Wave Diagonal | Diagonal wave pattern | speed, amplitude, angle |
| Zone Cycle | Alternating pressure relief zones | cycle_duration, zone_sequence |
| Composite | Multiple patterns combined | list of sub-patterns |

### Pattern Interface

```python
class MovementPattern(ABC):
    @abstractmethod
    def get_heights(time: float) -> np.ndarray
        # Returns (rows, cols) array of column heights at given time

    @property
    def duration(self) -> float | None
        # Total pattern duration (None = infinite/looping)

class WavePattern(MovementPattern):
    direction: str          # "vertical", "horizontal", "diagonal"
    speed: float            # Cycles per second
    amplitude: float        # Height variation (0.0-0.5)
    wavelength: float       # In column units
    phase_offset: float     # Starting phase (radians)

class ZoneCyclePattern(MovementPattern):
    zones: list[str]        # ["sacrum", "heels", "shoulders"]
    relief_duration: float  # Seconds per zone relief
    transition_time: float  # Blend between states
```

### Animation State

- Frame rate: ~60 FPS for smooth visualization
- Time step: 0.016s per frame
- Controls: Play/pause, speed adjustment, pattern selection

---

## 7. User Interface & Controls

### Framework

The UI uses PyVista for 3D rendering with an interactive window. The visualizer (`src/visualizer.py`) handles rendering while the application layer (`main.py`) manages UI controls and state.

### 3D Scene Elements

| Element | Description | Visual Style |
|---------|-------------|--------------|
| Body segments | 13 rigid box meshes representing body parts | Skin tone (#E8B89D), 95% opacity |
| Mattress surface | Structured grid of air columns | Viridis colormap (purple→green→yellow by height) |
| Pressure overlay | Colored patches at contact points | YlOrRd colormap (yellow=low, red=high pressure) |
| Floor plane | Reference ground plane | Grid pattern, 50% opacity |
| Pressure scalar bar | Legend showing pressure range | Displays values in Pascals |

### Preset Selection Controls

The left side of the window displays checkbox-style buttons for mattress presets:

**Static Presets** (apply immediately):
- `flat` — Uniform column heights
- `alternating` — Checkerboard high/low pattern
- `body_contour` — Heights matching body shape
- `pressure_relief_zones` — Lower height under clinical zones

**Animated Presets** (require SPACE to step):
- `wave_vertical` — Sine wave along body length
- `wave_horizontal` — Sine wave across body width
- `wave_diagonal` — Diagonal wave pattern

### Keyboard Controls

| Key | Action |
|-----|--------|
| SPACE | Step animation forward one frame (animated presets only) |
| q | Quit application |

### Mouse Controls

| Action | Effect |
|--------|--------|
| Left-drag | Rotate camera around scene |
| Right-drag | Zoom in/out |
| Middle-drag | Pan camera position |
| Scroll wheel | Zoom in/out |

### Camera Setup

- Initial position: Isometric view (45° azimuth, 25° elevation)
- Target: Center of mattress surface
- Dual lighting: Main light (0.8 intensity) + ambient fill (0.3 intensity)

### On-Screen Display

- **Upper-right**: Instruction text for controls
- **Lower-right**: Pressure scalar bar with Pa units
- **Left sidebar**: Preset selection buttons grouped by type

### Rendering Pipeline

```
1. User selects preset (button click)
   │
   ▼
2. Mattress heights updated from preset
   │
   ▼
3. Simulator.settle() runs (max 200 iterations)
   │
   ▼
4. Contact points calculated via calculate_contact_points()
   │
   ▼
5. Visualizer updates:
   ├── update_mattress_meshes() — surface heights + colors
   ├── update_body_meshes() — segment positions + rotations
   └── update_contact_points_display() — pressure overlay patches
   │
   ▼
6. PyVista renders frame
```

### Animation Flow

For animated presets:
1. Initial phase applied on preset selection
2. Each SPACE press advances phase by configurable step
3. Body re-settles on new mattress configuration
4. Pressure recalculated and display updated

### Performance

- Target frame rate: ≥30 FPS interactive rendering
- Settling convergence: <0.1mm movement threshold
- Contact sampling: ~25 points per segment for pressure display

---

## 8. Dependencies, Testing & Constraints

### Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| Python | 3.10+ | Runtime |
| NumPy | ≥1.24.0 | Array operations, matrix math |
| PyVista | ≥0.43.0 | 3D visualization, mesh rendering |
| pytest | ≥7.4.0 | Testing framework |

### Physics Constants

| Constant | Value | Purpose |
|----------|-------|---------|
| Gravity | 9.81 m/s² | Body settling force |
| Damping | 0.8 | Velocity reduction per step |
| Time step | 0.016s | Simulation frame duration |
| Convergence | 0.0001m | Settling threshold (0.1mm) |
| Contact tolerance | 0.02m | Gap before "floating" (2cm) |

### Testing Requirements

- Unit tests for all modules (body, mattress, simulator, pressure, presets)
- Integration tests for full simulation pipeline
- Test coverage for edge cases: rotated segments, joint limits, zero overlap

### Constraints

- Memory: Mattress grid limited to practical sizes (max ~100×50 columns)
- Performance: Settling should converge within 200 iterations
- Accuracy: Pressure values within physiologically reasonable range (0-100 kPa)
- Visualization: Interactive frame rate ≥30 FPS

---

## 9. Development Roadmap

### Phase 1: Core Simulator (Complete)
- Basic body model with 13 rigid segments
- Mattress grid with configurable columns
- Gravity-based settling simulation
- Simple pressure calculation
- PyVista 3D visualization

### Phase 2: Articulation (Complete)
- Skeletal system with 12 joints
- Joint angle constraints and stiffness
- Articulated settling with energy minimization
- Rotation support for segments and pressure calculation
- Animated wave patterns

### Phase 3: Precision Pressure Mapping (Planned)
- Hertzian contact model (pressure = k × penetration^1.5)
- Clinical zone tracking and statistics
- Pressure accumulator with time integration
- Movement pattern framework
- Export formats (CSV, reports)

### Phase 4: Extended Features (Future)
- Custom body dimensions/mass input
- Patient positioning scenarios (lateral, prone)
- Multi-surface support (wheelchair, operating table)
- Real-time data streaming for external analysis
