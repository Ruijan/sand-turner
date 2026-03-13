# Electromagnetic Particle Simulator: Design Specification

## Purpose

Simulate ferromagnetic particle trajectories inside the Sand-Turner vessel under rotating electromagnetic fields. The simulator validates whether helical particle paths are achievable for given coil geometry, particle properties, and fluid medium — and identifies parameter ranges that produce stable orbits vs instability.

The simulator also produces interactive 3D visualizations reusable as the real-time display for the physical device.

## Physical Principles

### Rotating Field (Horizontal Motion)

Four electromagnet pillars at 90° intervals around a cylindrical glass vessel. Each pillar carries sinusoidal current phase-shifted by 90°:

```
I_k(t) = I_max × sin(ω_rot × t + k × π/2)    where k = 0,1,2,3
```

This creates a smoothly rotating field maximum that sweeps around the cylinder. Ferromagnetic particles are always attracted toward the strongest field gradient — they chase the rotating peak, producing a circular orbit.

The particle doesn't slam into the glass because: (a) the next coil takes over before it arrives, (b) Stokes drag slows it, and (c) opposing coils provide a restoring force.

### Vertical Traveling Wave (Vertical Motion)

Each pillar is a vertical stack of independently controlled coils. Adding a phase delay per height level creates a traveling wave — the field peak "climbs" the pillar over time:

```
I(pillar, level, t) = I_max × sin(ω_rot × t + pillar × π/2 + level × Δφ_vert)
```

- `Δφ_vert = 0` → pure horizontal rotation, gravity handles downward spiral
- `Δφ_vert > 0` → upward push against gravity (reverse flow)
- Larger `Δφ_vert` → tighter helix pitch, faster vertical climb

### Combined: Rotation + Vertical = Helix

1. Horizontal rotation → circular orbit
2. Gravity → particle drifts down → **downward helix** (normal flow)
3. Vertical traveling wave → pushes particle up → **reverse helix** (reverse flow)
4. Reducing `ω_rot` → rotation slows → helix unwinds → particle hovers (stopped flow)

### Forces on the Particle

At each timestep, three forces act on the particle:

- **Magnetic force**: `F_mag = V × M_s × ∇|B|` where V is particle volume, M_s is saturation magnetization, and ∇|B| is the gradient of field magnitude (computed via finite differences on magpylib's `getB()`)
- **Stokes drag**: `F_drag = -6π × η × r × v` (valid for Reynolds number ≪ 1)
- **Gravity + buoyancy**: `F_grav = (4/3)π r³ × (ρ_particle - ρ_fluid) × g`

## Architecture

### Module Structure

```
sand_turner/
└── sim/
    ├── __init__.py
    ├── fields.py          ← CoilSetup, B-field computation (magpylib)
    ├── physics.py         ← Particle, forces, ODE integration → Trajectory
    ├── media.py           ← Medium presets (air, water, silicone oils)
    ├── viz_static.py      ← Matplotlib 3D plots
    ├── viz_interactive.py ← Three.js viewer generation
    ├── viewer.html        ← Three.js template (static asset)
    └── runner.py          ← CLI entry point

tests/
    ├── test_fields.py
    ├── test_physics.py
    ├── test_media.py
    └── test_viz.py
```

### Data Flow

```
CoilSetup + Particle + Medium → simulate() → Trajectory → Matplotlib / Three.js
```

### Dependencies

- `magpylib` — analytical B-field computation for coils (new dependency)
- `scipy` — `solve_ivp` for ODE integration (already present)
- `matplotlib` — static plots (already present)
- `numpy` — core numerics (already present)
- Three.js — loaded from CDN in the HTML template, no Python dependency

## Module Details

### `sim/fields.py` — Magnetic Field Computation

Uses magpylib to model coils as stacked `Circle` current sources with analytical Biot-Savart solutions (elliptic integrals). Accurate even in near-field, unlike dipole approximation.

**`CoilSetup` dataclass** (all parametric):

| Parameter | Default | Description |
|-----------|---------|-------------|
| `n_pillars` | 4 | Number of electromagnet pillars |
| `n_levels` | 5 | Coils per pillar (vertical stack) |
| `vessel_radius` | 0.06 m | Glass cylinder radius |
| `vessel_height` | 0.25 m | Glass cylinder height |
| `coil_radius` | 0.025 m | Individual coil radius |
| `coil_turns` | 100 | Wire turns per coil |
| `max_current` | 1.0 A | Peak sinusoidal current |
| `rotation_freq` | 1.0 Hz | Horizontal rotation frequency |
| `vertical_phase` | 0.0 rad/level | Vertical phase offset per level |

**Key methods**:

- `get_field(position, time) → np.ndarray` — superposed B vector at any point/time
- `get_field_gradient(position, time) → np.ndarray` — 3×3 Jacobian via finite differences
- `build_magpylib_collection()` — constructs the magpylib source objects

Time-varying behavior: coil currents are updated at each evaluation with `I(pillar, level, t) = I_max × sin(ω_rot × t + pillar × π/2 + level × Δφ_vert)`.

### `sim/physics.py` — Particle Dynamics

**`Particle` dataclass**:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `radius` | 50e-6 m (50 μm) | Particle radius |
| `density` | 7874 kg/m³ | Particle density (iron) |
| `magnetization` | 1.7e6 A/m | Saturation magnetization (iron) |

**`Trajectory` dataclass**:

| Field | Shape | Description |
|-------|-------|-------------|
| `times` | (N,) | Time points |
| `positions` | (N, 3) | XYZ positions |
| `velocities` | (N, 3) | XYZ velocities |
| `b_fields` | (N, 3) | B-field at particle position |
| `metadata` | dict | Simulation parameters for reproducibility |

**`simulate(coil_setup, particle, medium, t_span, dt) → Trajectory`**

Uses `scipy.integrate.solve_ivp` with RK45 adaptive stepping. State vector is `[x, y, z, vx, vy, vz]`. The derivative function computes all three forces at each step.

### `sim/media.py` — Fluid Environment Presets

**`Medium` dataclass**: `viscosity` (Pa·s), `density` (kg/m³), `name` (str).

Named presets as class methods:

| Preset | Viscosity (Pa·s) | Density (kg/m³) |
|--------|------------------|-----------------|
| `Medium.air()` | 1.8 × 10⁻⁵ | 1.2 |
| `Medium.water()` | 1.0 × 10⁻³ | 1000 |
| `Medium.silicone_oil_100()` | 0.097 | 965 |
| `Medium.silicone_oil_1000()` | 0.97 | 970 |
| `Medium.silicone_oil_10000()` | 9.7 | 975 |

Custom values always available: `Medium(viscosity=0.5, density=960, name="custom")`.

### `sim/viz_static.py` — Matplotlib Plots

Three plot types:

1. **3D trajectory**: XYZ path with coil positions marked, color-coded by time
2. **Height vs time**: Z(t) to verify vertical motion direction and stability
3. **Top-down XY**: 2D projection to check orbital radius and circularity

**`plot_trajectory(trajectory)`** — shows all three as subplots.
**`plot_comparison(trajectories, labels)`** — side-by-side for media comparison (e.g., air vs oil).

### `sim/viz_interactive.py` — Three.js Viewer

Generates a self-contained HTML file that renders an interactive 3D scene.

**Features**:
- Orbit controls (drag to rotate, scroll to zoom, right-drag to pan)
- Animated playback with play/pause and timeline scrubber
- Golden particle with trajectory trail
- Toggleable layers: trajectory trail, coil pillars, B-field vectors, glass vessel wireframe
- Real-time info panel: position, velocity, |B|, medium name
- Simulation data embedded as JSON in the HTML file

**`generate_viewer(trajectory, coil_setup, output_path) → Path`** — writes HTML and opens browser.

Uses `viewer.html` as template. Three.js loaded from CDN (acceptable for a dev tool; if reused for the physical device display later, bundle a local copy).

### `sim/runner.py` — CLI Entry Point

Invoked as `python -m sand_turner.sim`. Argument parsing via `argparse`.

```
python -m sand_turner.sim                              # defaults
python -m sand_turner.sim --media air silicone_1000     # compare media
python -m sand_turner.sim --coil-radius 0.03 --turns 200 --current 2.0
python -m sand_turner.sim --viewer                      # interactive 3D
python -m sand_turner.sim --plot --viewer               # both outputs
python -m sand_turner.sim --duration 10                 # longer simulation
```

## Testing Strategy

- **`test_fields.py`**: B-field symmetry (field at center from symmetric coils should cancel certain components), field magnitude decreases with distance, time-varying currents produce expected phase shifts
- **`test_physics.py`**: Particle in zero field falls under gravity, particle in uniform field moves toward gradient, energy conservation checks, trajectory shape validation
- **`test_media.py`**: Preset values match known physical constants, custom medium construction, drag force computation
- **`test_viz.py`**: Plot functions don't error on valid trajectories, viewer HTML file is generated and contains expected structure

All physics tests use magpylib directly (not mocked) — the analytical solutions are fast enough for unit tests. Visualization tests verify output existence and structure, not visual correctness.

## Key Questions the Simulator Should Answer

1. For spec dimensions and silicone oil: does a stable circular orbit form, or does the particle hit the wall?
2. What coil current / particle size / viscosity ranges produce stable helical trajectories?
3. Can the vertical traveling wave overcome gravity in oil? In air? What `Δφ_vert` is needed?
4. What rotation frequency gives the best "magical floating" visual?
5. How does orbit radius depend on coil strength vs drag?

## Boundary Conditions

When a particle reaches the vessel wall (radial distance ≥ vessel radius) or top/bottom (z ≤ 0 or z ≥ vessel height), `simulate()` uses elastic reflection — the velocity component normal to the boundary is reversed. This keeps the simulation running and lets us observe whether the particle settles into a stable orbit or repeatedly hits the wall (which indicates parameter ranges that don't work).

The trajectory metadata records wall collision count and timestamps for analysis.

## Simplifications and Limitations

- **Single particle**: no particle-particle magnetic interactions. Valid for sparse particle distributions.
- **No field distortion**: assumes particles don't significantly alter the applied B-field. Valid for small, dilute particles.
- **Magnetostatic**: no eddy currents or induced fields. Valid at the low frequencies used (~1 Hz).
- **Spherical particles**: real particles may be irregular. The force model uses equivalent sphere.
- **Stokes drag**: assumes Re ≪ 1. Valid in viscous silicone oil; may need correction for air at higher velocities.

## Visual Documentation

Standalone HTML diagrams explaining the electromagnetic principles are in `docs/diagrams/`:
- `coil-mechanics-2d.html` — step-by-step 2D rotation with sinusoidal currents
- `vertical-motion.html` — vertical traveling wave for upward particle motion
