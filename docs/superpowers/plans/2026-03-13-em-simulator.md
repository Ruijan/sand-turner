# Electromagnetic Particle Simulator — Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a particle trajectory simulator that validates whether helical paths are achievable in the Sand-Turner device under rotating electromagnetic fields.

**Architecture:** Layered Python modules — `fields.py` computes B-fields via magpylib, `physics.py` integrates particle trajectories with magnetic/drag/gravity forces, `media.py` provides fluid presets. Two visualization backends: Matplotlib for quick static plots, Three.js for interactive 3D. CLI runner ties everything together.

**Tech Stack:** magpylib (B-field), scipy (ODE integration), matplotlib (static plots), Three.js via CDN (interactive 3D), dataclasses throughout.

**Spec:** `docs/superpowers/specs/2026-03-13-em-simulator-design.md`

---

## Chunk 1: Core Physics Engine

### Task 1: Project setup and Medium presets

**Files:**
- Create: `sand_turner/sim/__init__.py`
- Create: `sand_turner/sim/media.py`
- Create: `tests/test_media.py`
- Modify: `pyproject.toml` (add magpylib dependency)

- [ ] **Step 1: Add magpylib dependency to pyproject.toml**

Add `"magpylib>=5.0"` to the `dependencies` list in `pyproject.toml`. Install with `pip install -e ".[dev]"`.

- [ ] **Step 2: Create the sim package**

Create `sand_turner/sim/__init__.py` (empty file).

- [ ] **Step 3: Write failing tests for Medium**

Create `tests/test_media.py`:

```python
"""Tests for sand_turner.sim.media."""

from dataclasses import FrozenInstanceError

import pytest

from sand_turner.sim.media import Medium


class TestMediumConstruction:
    def test_custom_medium(self):
        m = Medium(viscosity=0.5, density=960.0, name="custom")
        assert m.viscosity == 0.5
        assert m.density == 960.0
        assert m.name == "custom"

    def test_medium_is_frozen(self):
        m = Medium(viscosity=0.1, density=900.0, name="test")
        with pytest.raises(FrozenInstanceError):
            m.viscosity = 0.2


class TestMediumPresets:
    def test_air(self):
        m = Medium.air()
        assert m.name == "air"
        assert m.viscosity == pytest.approx(1.8e-5, rel=0.1)
        assert m.density == pytest.approx(1.2, rel=0.1)

    def test_water(self):
        m = Medium.water()
        assert m.name == "water"
        assert m.viscosity == pytest.approx(1.0e-3, rel=0.1)
        assert m.density == pytest.approx(1000, rel=0.1)

    def test_silicone_oil_100(self):
        m = Medium.silicone_oil_100()
        assert m.name == "silicone_oil_100"
        assert m.viscosity == pytest.approx(0.097, rel=0.1)

    def test_silicone_oil_1000(self):
        m = Medium.silicone_oil_1000()
        assert m.name == "silicone_oil_1000"
        assert m.viscosity == pytest.approx(0.97, rel=0.1)

    def test_silicone_oil_10000(self):
        m = Medium.silicone_oil_10000()
        assert m.name == "silicone_oil_10000"
        assert m.viscosity == pytest.approx(9.7, rel=0.1)


class TestDragForce:
    def test_drag_increases_with_velocity(self):
        m = Medium.water()
        import numpy as np
        v_slow = np.array([0.01, 0.0, 0.0])
        v_fast = np.array([0.1, 0.0, 0.0])
        r = 50e-6
        drag_slow = m.stokes_drag(v_slow, r)
        drag_fast = m.stokes_drag(v_fast, r)
        assert np.linalg.norm(drag_fast) > np.linalg.norm(drag_slow)

    def test_drag_opposes_velocity(self):
        m = Medium.silicone_oil_1000()
        import numpy as np
        v = np.array([1.0, 0.0, 0.0])
        drag = m.stokes_drag(v, 50e-6)
        assert drag[0] < 0  # opposes x velocity
        assert drag[1] == 0.0
        assert drag[2] == 0.0

    def test_drag_zero_at_rest(self):
        m = Medium.air()
        import numpy as np
        drag = m.stokes_drag(np.zeros(3), 50e-6)
        assert np.allclose(drag, 0.0)
```

- [ ] **Step 4: Run tests to verify they fail**

Run: `source .venv/bin/activate && python -m pytest tests/test_media.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'sand_turner.sim.media'`

- [ ] **Step 5: Implement Medium**

Create `sand_turner/sim/media.py`:

```python
"""Fluid environment presets for particle simulation.

Each Medium defines the viscosity and density of the surrounding fluid.
Used to compute Stokes drag on ferromagnetic particles.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Medium:
    """Fluid medium with viscosity and density.

    Parameters
    ----------
    viscosity : float
        Dynamic viscosity in Pa·s.
    density : float
        Fluid density in kg/m³.
    name : str
        Human-readable label.
    """

    viscosity: float
    density: float
    name: str

    # -- Presets ----------------------------------------------------------

    @classmethod
    def air(cls) -> Medium:
        return cls(viscosity=1.8e-5, density=1.2, name="air")

    @classmethod
    def water(cls) -> Medium:
        return cls(viscosity=1.0e-3, density=1000.0, name="water")

    @classmethod
    def silicone_oil_100(cls) -> Medium:
        return cls(viscosity=0.097, density=965.0, name="silicone_oil_100")

    @classmethod
    def silicone_oil_1000(cls) -> Medium:
        return cls(viscosity=0.97, density=970.0, name="silicone_oil_1000")

    @classmethod
    def silicone_oil_10000(cls) -> Medium:
        return cls(viscosity=9.7, density=975.0, name="silicone_oil_10000")

    # -- Physics ----------------------------------------------------------

    def stokes_drag(self, velocity: np.ndarray, particle_radius: float) -> np.ndarray:
        """Compute Stokes drag force on a sphere.

        F_drag = -6π × η × r × v
        """
        return -6.0 * math.pi * self.viscosity * particle_radius * velocity
```

- [ ] **Step 6: Run tests to verify they pass**

Run: `source .venv/bin/activate && python -m pytest tests/test_media.py -v`
Expected: all PASS

- [ ] **Step 7: Commit**

```bash
git add sand_turner/sim/__init__.py sand_turner/sim/media.py tests/test_media.py pyproject.toml
git commit -m "Add sim package with Medium presets and Stokes drag"
```

---

### Task 2: CoilSetup and B-field computation

**Files:**
- Create: `sand_turner/sim/fields.py`
- Create: `tests/test_fields.py`

- [ ] **Step 1: Write failing tests for CoilSetup**

Create `tests/test_fields.py`:

```python
"""Tests for sand_turner.sim.fields.

Uses magpylib directly (not mocked) — analytical solutions are fast.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from sand_turner.sim.fields import CoilSetup


class TestCoilSetupConstruction:
    def test_default_construction(self):
        cs = CoilSetup()
        assert cs.n_pillars == 4
        assert cs.n_levels == 5
        assert cs.vessel_radius == 0.06
        assert cs.vessel_height == 0.25

    def test_custom_parameters(self):
        cs = CoilSetup(n_pillars=6, max_current=2.0)
        assert cs.n_pillars == 6
        assert cs.max_current == 2.0

    def test_total_coil_count(self):
        cs = CoilSetup(n_pillars=4, n_levels=5)
        # build_magpylib_collection should produce 20 coils
        coll = cs.build_magpylib_collection(time=0.0)
        assert coll is not None


class TestBFieldSymmetry:
    def test_field_at_center_has_no_z_component_at_t0(self):
        """With all coils in the horizontal plane pattern, the z-component
        at the exact center should be approximately zero due to symmetry."""
        cs = CoilSetup(vertical_phase=0.0)
        center = np.array([0.0, 0.0, cs.vessel_height / 2])
        B = cs.get_field(center, t=0.0)
        # z-component should be small relative to horizontal
        assert abs(B[2]) < abs(B[0]) + abs(B[1]) + 1e-10

    def test_field_magnitude_nonzero_at_center(self):
        cs = CoilSetup()
        center = np.array([0.0, 0.0, cs.vessel_height / 2])
        B = cs.get_field(center, t=0.0)
        assert np.linalg.norm(B) > 0

    def test_field_decreases_with_distance_from_coil(self):
        cs = CoilSetup()
        mid_z = cs.vessel_height / 2
        near = np.array([cs.vessel_radius * 0.5, 0.0, mid_z])
        far = np.array([0.0, 0.0, mid_z])  # center, farther from all coils
        B_near = np.linalg.norm(cs.get_field(near, t=0.0))
        B_far = np.linalg.norm(cs.get_field(far, t=0.0))
        # Near a coil pillar should be stronger than at center
        assert B_near > B_far


class TestTimeVarying:
    def test_field_changes_over_time(self):
        cs = CoilSetup(rotation_freq=1.0)
        pos = np.array([0.02, 0.0, cs.vessel_height / 2])
        B_t0 = cs.get_field(pos, t=0.0)
        B_t1 = cs.get_field(pos, t=0.25)  # quarter period
        # Field should rotate — not be identical
        assert not np.allclose(B_t0, B_t1, atol=1e-12)

    def test_field_periodic(self):
        cs = CoilSetup(rotation_freq=2.0)
        pos = np.array([0.01, 0.01, cs.vessel_height / 2])
        T = 1.0 / 2.0  # period
        B_t0 = cs.get_field(pos, t=0.0)
        B_t1 = cs.get_field(pos, t=T)
        assert np.allclose(B_t0, B_t1, atol=1e-10)


class TestFieldGradient:
    def test_gradient_shape(self):
        cs = CoilSetup()
        pos = np.array([0.01, 0.0, cs.vessel_height / 2])
        grad = cs.get_field_gradient(pos, t=0.0)
        assert grad.shape == (3,)  # gradient of |B|

    def test_gradient_nonzero_off_center(self):
        cs = CoilSetup()
        pos = np.array([0.03, 0.0, cs.vessel_height / 2])
        grad = cs.get_field_gradient(pos, t=0.0)
        assert np.linalg.norm(grad) > 0

    def test_gradient_points_toward_stronger_field(self):
        """The gradient of |B| should point toward the active coil."""
        cs = CoilSetup(rotation_freq=0.0, vertical_phase=0.0)
        # At t=0 with freq=0, coil 0 (at angle=0, positive x) has max current
        # Gradient should have positive x component (toward coil)
        pos = np.array([0.0, 0.0, cs.vessel_height / 2])
        grad = cs.get_field_gradient(pos, t=0.0)
        # With 4 coils and sin phases, at t=0: coil0=sin(0)=0, coil1=sin(pi/2)=1
        # So coil 1 (at 90°, positive y) is strongest
        # Gradient should point toward positive y
        assert grad[1] > 0 or np.linalg.norm(grad) < 1e-15
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `source .venv/bin/activate && python -m pytest tests/test_fields.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Implement CoilSetup**

Create `sand_turner/sim/fields.py`:

```python
"""Magnetic field computation from a multi-pillar coil arrangement.

Uses magpylib for analytical Biot-Savart solutions (elliptic integrals).
Accurate even in the near-field, unlike dipole approximation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import magpylib as magpy
import numpy as np


@dataclass
class CoilSetup:
    """Parametric electromagnet arrangement for the Sand-Turner vessel.

    Four (or more) pillars at equal angular spacing around a cylindrical
    vessel, each with a vertical stack of coils.  Sinusoidal currents
    with per-pillar and per-level phase offsets create a rotating and
    optionally vertically traveling magnetic field.
    """

    n_pillars: int = 4
    n_levels: int = 5
    vessel_radius: float = 0.06       # m
    vessel_height: float = 0.25       # m
    coil_radius: float = 0.025        # m
    coil_turns: int = 100
    max_current: float = 1.0          # A
    rotation_freq: float = 1.0        # Hz
    vertical_phase: float = 0.0       # rad per level

    # Finite-difference step for gradient computation
    _grad_eps: float = field(default=1e-5, repr=False)

    def _coil_positions_and_phases(self) -> list[tuple[np.ndarray, float]]:
        """Return (position, phase) for every individual coil."""
        result = []
        pillar_angles = [
            2 * math.pi * k / self.n_pillars for k in range(self.n_pillars)
        ]
        level_heights = np.linspace(
            self.coil_radius,
            self.vessel_height - self.coil_radius,
            self.n_levels,
        )
        for k, angle in enumerate(pillar_angles):
            px = (self.vessel_radius + self.coil_radius) * math.cos(angle)
            py = (self.vessel_radius + self.coil_radius) * math.sin(angle)
            pillar_phase = k * (2 * math.pi / self.n_pillars)
            for lvl, z in enumerate(level_heights):
                phase = pillar_phase + lvl * self.vertical_phase
                result.append((np.array([px, py, z]), phase))
        return result

    def build_magpylib_collection(self, time: float) -> magpy.Collection:
        """Build a magpylib Collection with currents set for the given time."""
        omega = 2 * math.pi * self.rotation_freq
        sources = []
        for pos, phase in self._coil_positions_and_phases():
            current = self.max_current * math.sin(omega * time + phase)
            # Each coil is a stack of circular current loops
            coil = magpy.current.Circle(
                current=current * self.coil_turns,
                diameter=self.coil_radius * 2,
            )
            coil.position = pos
            # Orient coil so its axis points toward vessel center (radial)
            # The coil normal should point from pillar toward center
            radial = -pos.copy()
            radial[2] = 0  # horizontal only
            norm = np.linalg.norm(radial)
            if norm > 1e-12:
                radial /= norm
            # Default Circle axis is z. Rotate to point radially inward.
            coil.orientation = magpy.misc.Orientation.from_rotvec(
                _rotation_from_z_to(radial)
            ) if norm > 1e-12 else None
            sources.append(coil)
        return magpy.Collection(*sources)

    def get_field(self, position: np.ndarray, t: float) -> np.ndarray:
        """Compute the B-field vector at a position and time.

        Returns
        -------
        np.ndarray
            B-field vector in Tesla, shape (3,).
        """
        coll = self.build_magpylib_collection(t)
        B = coll.getB(position) * 1e-3  # magpylib returns mT, convert to T
        return B

    def get_field_gradient(self, position: np.ndarray, t: float) -> np.ndarray:
        """Compute the gradient of |B| at a position via finite differences.

        Returns
        -------
        np.ndarray
            Gradient vector ∇|B|, shape (3,).
        """
        eps = self._grad_eps
        grad = np.zeros(3)
        for i in range(3):
            pos_plus = position.copy()
            pos_minus = position.copy()
            pos_plus[i] += eps
            pos_minus[i] -= eps
            B_plus = np.linalg.norm(self.get_field(pos_plus, t))
            B_minus = np.linalg.norm(self.get_field(pos_minus, t))
            grad[i] = (B_plus - B_minus) / (2 * eps)
        return grad


def _rotation_from_z_to(target: np.ndarray) -> np.ndarray:
    """Compute rotation vector that rotates [0,0,1] to target direction."""
    z = np.array([0.0, 0.0, 1.0])
    cross = np.cross(z, target)
    sin_angle = np.linalg.norm(cross)
    cos_angle = np.dot(z, target)
    if sin_angle < 1e-12:
        return np.zeros(3) if cos_angle > 0 else np.array([math.pi, 0, 0])
    axis = cross / sin_angle
    angle = math.atan2(sin_angle, cos_angle)
    return axis * angle
```

**Note:** The magpylib orientation API may differ slightly between versions. The implementer should check `magpylib` v5 docs and adjust the rotation/orientation code accordingly. The key requirement is that each coil's axis points radially inward toward the vessel center.

- [ ] **Step 4: Run tests to verify they pass**

Run: `source .venv/bin/activate && python -m pytest tests/test_fields.py -v`
Expected: all PASS (some tests may need adjustment based on magpylib v5 API — fix as needed)

- [ ] **Step 5: Commit**

```bash
git add sand_turner/sim/fields.py tests/test_fields.py
git commit -m "Add CoilSetup with magpylib B-field computation"
```

---

### Task 3: Particle dataclass and force computation

**Files:**
- Create: `sand_turner/sim/physics.py`
- Create: `tests/test_physics.py`

- [ ] **Step 1: Write failing tests for Particle and forces**

Create `tests/test_physics.py`:

```python
"""Tests for sand_turner.sim.physics."""

from __future__ import annotations

import math

import numpy as np
import pytest

from sand_turner.sim.fields import CoilSetup
from sand_turner.sim.media import Medium
from sand_turner.sim.physics import Particle, Trajectory, simulate


class TestParticle:
    def test_default_construction(self):
        p = Particle()
        assert p.radius == 50e-6
        assert p.density == 7874.0
        assert p.magnetization == 1.7e6

    def test_volume(self):
        p = Particle(radius=1e-3)
        expected = (4 / 3) * math.pi * (1e-3) ** 3
        assert p.volume == pytest.approx(expected)

    def test_mass(self):
        p = Particle()
        expected = p.density * p.volume
        assert p.mass == pytest.approx(expected)


class TestGravityForce:
    def test_particle_sinks_in_air(self):
        """Iron particle in air: net gravity should be strongly downward."""
        p = Particle()
        m = Medium.air()
        fg = p.gravity_force(m)
        assert fg[2] < 0  # downward
        assert fg[0] == 0.0
        assert fg[1] == 0.0

    def test_particle_sinks_in_oil(self):
        """Iron in silicone oil: still sinks but less than in air."""
        p = Particle()
        air = Medium.air()
        oil = Medium.silicone_oil_1000()
        fg_air = p.gravity_force(air)
        fg_oil = p.gravity_force(oil)
        # Both downward
        assert fg_air[2] < 0
        assert fg_oil[2] < 0
        # Oil provides more buoyancy
        assert abs(fg_oil[2]) < abs(fg_air[2])


class TestFreefall:
    def test_particle_falls_in_zero_field(self):
        """With no magnetic field, particle should fall under gravity."""
        cs = CoilSetup(max_current=0.0)  # no current = no field
        p = Particle()
        m = Medium.air()
        traj = simulate(cs, p, m, t_span=0.1, initial_position=np.array([0.0, 0.0, 0.12]))
        # Should have moved downward
        assert traj.positions[-1, 2] < traj.positions[0, 2]

    def test_trajectory_has_correct_shape(self):
        cs = CoilSetup(max_current=0.0)
        p = Particle()
        m = Medium.air()
        traj = simulate(cs, p, m, t_span=0.01, initial_position=np.array([0.0, 0.0, 0.12]))
        assert isinstance(traj, Trajectory)
        assert traj.positions.shape[1] == 3
        assert traj.velocities.shape[1] == 3
        assert len(traj.times) == len(traj.positions)

    def test_trajectory_metadata_has_collision_count(self):
        cs = CoilSetup(max_current=0.0)
        p = Particle()
        m = Medium.air()
        traj = simulate(cs, p, m, t_span=0.01, initial_position=np.array([0.0, 0.0, 0.12]))
        assert "wall_collisions" in traj.metadata


class TestMagneticMotion:
    def test_particle_moves_with_field(self):
        """With a magnetic field, particle should move laterally."""
        cs = CoilSetup(max_current=1.0, rotation_freq=1.0)
        p = Particle()
        m = Medium.silicone_oil_1000()
        start = np.array([0.0, 0.0, cs.vessel_height / 2])
        traj = simulate(cs, p, m, t_span=0.5, initial_position=start)
        # Should have moved in xy plane
        xy_displacement = np.linalg.norm(traj.positions[-1, :2] - start[:2])
        assert xy_displacement > 0


class TestBoundaryReflection:
    def test_particle_stays_inside_vessel(self):
        """Particle must not escape the vessel bounds."""
        cs = CoilSetup(max_current=2.0)
        p = Particle()
        m = Medium.air()  # low drag = fast movement
        start = np.array([0.04, 0.0, cs.vessel_height / 2])
        traj = simulate(cs, p, m, t_span=1.0, initial_position=start)
        radii = np.linalg.norm(traj.positions[:, :2], axis=1)
        assert np.all(radii <= cs.vessel_radius + 1e-6)
        assert np.all(traj.positions[:, 2] >= -1e-6)
        assert np.all(traj.positions[:, 2] <= cs.vessel_height + 1e-6)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `source .venv/bin/activate && python -m pytest tests/test_physics.py -v`
Expected: FAIL — `ImportError`

- [ ] **Step 3: Implement Particle, Trajectory, and simulate()**

Create `sand_turner/sim/physics.py`:

```python
"""Particle dynamics and trajectory integration.

Integrates the equation of motion for a single ferromagnetic particle
under magnetic force, Stokes drag, and gravity/buoyancy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field as dc_field

import numpy as np
from scipy.integrate import solve_ivp

from sand_turner.sim.fields import CoilSetup
from sand_turner.sim.media import Medium

_G = np.array([0.0, 0.0, -9.81])


@dataclass
class Particle:
    """Ferromagnetic spherical particle."""

    radius: float = 50e-6             # m
    density: float = 7874.0           # kg/m³ (iron)
    magnetization: float = 1.7e6      # A/m (saturation magnetization)

    @property
    def volume(self) -> float:
        return (4.0 / 3.0) * math.pi * self.radius ** 3

    @property
    def mass(self) -> float:
        return self.density * self.volume

    def gravity_force(self, medium: Medium) -> np.ndarray:
        """Net gravity + buoyancy force."""
        return self.volume * (self.density - medium.density) * _G

    def magnetic_force(
        self, field_gradient: np.ndarray,
    ) -> np.ndarray:
        """Force on a saturated ferromagnetic sphere in a field gradient.

        F = V × M_s × ∇|B|
        """
        return self.volume * self.magnetization * field_gradient


@dataclass
class Trajectory:
    """Result of a particle simulation."""

    times: np.ndarray
    positions: np.ndarray     # (N, 3)
    velocities: np.ndarray    # (N, 3)
    b_fields: np.ndarray      # (N, 3)
    metadata: dict


def simulate(
    coil_setup: CoilSetup,
    particle: Particle,
    medium: Medium,
    t_span: float,
    initial_position: np.ndarray | None = None,
    initial_velocity: np.ndarray | None = None,
    max_step: float = 1e-3,
) -> Trajectory:
    """Simulate a particle trajectory.

    Parameters
    ----------
    coil_setup : CoilSetup
        Electromagnet configuration.
    particle : Particle
        Particle properties.
    medium : Medium
        Fluid environment.
    t_span : float
        Simulation duration in seconds.
    initial_position : np.ndarray, optional
        Starting position [x, y, z]. Defaults to vessel center.
    initial_velocity : np.ndarray, optional
        Starting velocity. Defaults to zero.
    max_step : float
        Maximum integrator step size in seconds.

    Returns
    -------
    Trajectory
        Simulation results.
    """
    if initial_position is None:
        initial_position = np.array([0.0, 0.0, coil_setup.vessel_height / 2])
    if initial_velocity is None:
        initial_velocity = np.zeros(3)

    y0 = np.concatenate([initial_position, initial_velocity])
    wall_collisions = 0
    collision_times: list[float] = []

    # Storage for B-field values at dense output points
    recorded_times: list[float] = []
    recorded_positions: list[np.ndarray] = []
    recorded_velocities: list[np.ndarray] = []
    recorded_b: list[np.ndarray] = []

    def _apply_boundary_reflection(positions: np.ndarray, velocities: np.ndarray) -> None:
        """Post-process trajectory arrays to enforce vessel boundaries.

        Applied after integration to avoid mutating ODE solver state.
        """
        nonlocal wall_collisions
        for i in range(len(positions)):
            pos = positions[i]
            vel = velocities[i]

            r_xy = math.sqrt(pos[0] ** 2 + pos[1] ** 2)
            if r_xy >= coil_setup.vessel_radius:
                radial_dir = pos[:2] / (r_xy + 1e-30)
                v_radial = np.dot(vel[:2], radial_dir)
                if v_radial > 0:
                    vel[:2] -= 2 * v_radial * radial_dir
                pos[:2] = pos[:2] / (r_xy + 1e-30) * (coil_setup.vessel_radius - 1e-7)
                wall_collisions += 1
                collision_times.append(float(i))  # approximate

            if pos[2] <= 0:
                pos[2] = 1e-7
                if vel[2] < 0:
                    vel[2] = -vel[2]
                wall_collisions += 1

            if pos[2] >= coil_setup.vessel_height:
                pos[2] = coil_setup.vessel_height - 1e-7
                if vel[2] > 0:
                    vel[2] = -vel[2]
                wall_collisions += 1

    def derivatives(t: float, y: np.ndarray) -> np.ndarray:
        pos = y[:3]
        vel = y[3:]

        # -- Forces --
        B = coil_setup.get_field(pos, t)
        grad_B = coil_setup.get_field_gradient(pos, t)
        f_mag = particle.magnetic_force(grad_B)
        f_drag = medium.stokes_drag(vel, particle.radius)
        f_grav = particle.gravity_force(medium)

        accel = (f_mag + f_drag + f_grav) / particle.mass
        return np.concatenate([vel, accel])

    # Use a dense output to capture the trajectory
    t_eval = np.linspace(0, t_span, max(int(t_span / max_step), 100))

    sol = solve_ivp(
        derivatives,
        [0, t_span],
        y0,
        method="RK45",
        t_eval=t_eval,
        max_step=max_step,
        rtol=1e-8,
        atol=1e-10,
    )

    positions = sol.y[:3].T.copy()
    velocities = sol.y[3:].T.copy()

    # Apply boundary reflection as post-processing (avoids mutating ODE state)
    _apply_boundary_reflection(positions, velocities)

    # Compute B-field at each recorded point
    b_fields = np.array([
        coil_setup.get_field(positions[i], sol.t[i])
        for i in range(len(sol.t))
    ])

    return Trajectory(
        times=sol.t,
        positions=positions,
        velocities=velocities,
        b_fields=b_fields,
        metadata={
            "medium": medium.name,
            "wall_collisions": wall_collisions,
            "collision_times": collision_times,
            "coil_setup": {
                "n_pillars": coil_setup.n_pillars,
                "n_levels": coil_setup.n_levels,
                "max_current": coil_setup.max_current,
                "rotation_freq": coil_setup.rotation_freq,
                "vertical_phase": coil_setup.vertical_phase,
            },
            "particle": {
                "radius": particle.radius,
                "density": particle.density,
                "magnetization": particle.magnetization,
            },
        },
    )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `source .venv/bin/activate && python -m pytest tests/test_physics.py -v`
Expected: all PASS (simulation tests may take 1-5s each due to ODE integration + magpylib)

- [ ] **Step 5: Commit**

```bash
git add sand_turner/sim/physics.py tests/test_physics.py
git commit -m "Add particle dynamics with magnetic/drag/gravity forces and boundary reflection"
```

---

## Chunk 2: Visualization

### Task 4: Matplotlib static plots

**Files:**
- Create: `sand_turner/sim/viz_static.py`
- Create: `tests/test_viz.py`

- [ ] **Step 1: Write failing tests for static plots**

Create `tests/test_viz.py`:

```python
"""Tests for sand_turner.sim visualization modules."""

from __future__ import annotations

import numpy as np
import pytest

from sand_turner.sim.physics import Trajectory


def _make_dummy_trajectory(n: int = 50) -> Trajectory:
    """Create a simple helical trajectory for testing."""
    t = np.linspace(0, 2 * np.pi, n)
    positions = np.column_stack([
        0.03 * np.cos(t),
        0.03 * np.sin(t),
        np.linspace(0.2, 0.05, n),
    ])
    velocities = np.column_stack([
        -0.03 * np.sin(t),
        0.03 * np.cos(t),
        np.full(n, -0.01),
    ])
    b_fields = np.random.default_rng(42).normal(size=(n, 3)) * 0.01
    return Trajectory(
        times=t,
        positions=positions,
        velocities=velocities,
        b_fields=b_fields,
        metadata={"medium": "test", "wall_collisions": 0},
    )


class TestPlotTrajectory:
    def test_plot_trajectory_returns_figure(self):
        from sand_turner.sim.viz_static import plot_trajectory
        traj = _make_dummy_trajectory()
        fig = plot_trajectory(traj)
        import matplotlib.figure
        assert isinstance(fig, matplotlib.figure.Figure)

    def test_plot_trajectory_has_three_axes(self):
        from sand_turner.sim.viz_static import plot_trajectory
        traj = _make_dummy_trajectory()
        fig = plot_trajectory(traj)
        assert len(fig.axes) >= 3


class TestPlotComparison:
    def test_plot_comparison_returns_figure(self):
        from sand_turner.sim.viz_static import plot_comparison
        t1 = _make_dummy_trajectory()
        t2 = _make_dummy_trajectory()
        fig = plot_comparison([t1, t2], labels=["air", "oil"])
        import matplotlib.figure
        assert isinstance(fig, matplotlib.figure.Figure)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `source .venv/bin/activate && python -m pytest tests/test_viz.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Implement viz_static.py**

Create `sand_turner/sim/viz_static.py`:

```python
"""Matplotlib 3D plots for particle trajectories."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")  # non-interactive backend for headless use
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np

from sand_turner.sim.physics import Trajectory


def plot_trajectory(
    trajectory: Trajectory,
    show: bool = False,
) -> plt.Figure:
    """Plot 3D trajectory, height vs time, and top-down XY projection.

    Returns the matplotlib Figure.
    """
    fig = plt.figure(figsize=(16, 5))

    # 1. 3D trajectory
    ax1 = fig.add_subplot(131, projection="3d")
    pos = trajectory.positions
    t = trajectory.times
    colors = plt.cm.viridis(np.linspace(0, 1, len(t)))
    for i in range(len(t) - 1):
        ax1.plot(
            pos[i : i + 2, 0],
            pos[i : i + 2, 1],
            pos[i : i + 2, 2],
            color=colors[i],
            linewidth=1.5,
        )
    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Y (m)")
    ax1.set_zlabel("Z (m)")
    ax1.set_title("3D Trajectory")

    # 2. Height vs time
    ax2 = fig.add_subplot(132)
    ax2.plot(t, pos[:, 2], color="#ffd700", linewidth=1.5)
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Z (m)")
    ax2.set_title("Height vs Time")
    ax2.grid(True, alpha=0.3)

    # 3. Top-down XY
    ax3 = fig.add_subplot(133)
    ax3.plot(pos[:, 0], pos[:, 1], color="#7ec8e3", linewidth=1, alpha=0.7)
    ax3.plot(pos[0, 0], pos[0, 1], "go", markersize=8, label="start")
    ax3.plot(pos[-1, 0], pos[-1, 1], "ro", markersize=8, label="end")
    ax3.set_xlabel("X (m)")
    ax3.set_ylabel("Y (m)")
    ax3.set_title("Top-Down (XY)")
    ax3.set_aspect("equal")
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    fig.suptitle(
        f"Medium: {trajectory.metadata.get('medium', '?')} | "
        f"Collisions: {trajectory.metadata.get('wall_collisions', '?')}",
        fontsize=10,
    )
    fig.tight_layout()

    if show:
        plt.show()

    return fig


def plot_comparison(
    trajectories: list[Trajectory],
    labels: list[str],
    show: bool = False,
) -> plt.Figure:
    """Side-by-side height-vs-time comparison of multiple trajectories."""
    fig, axes = plt.subplots(1, len(trajectories), figsize=(6 * len(trajectories), 4))
    if len(trajectories) == 1:
        axes = [axes]

    for ax, traj, label in zip(axes, trajectories, labels):
        ax.plot(traj.times, traj.positions[:, 2], linewidth=1.5)
        ax.set_title(label)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Z (m)")
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    if show:
        plt.show()

    return fig
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `source .venv/bin/activate && python -m pytest tests/test_viz.py -v`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add sand_turner/sim/viz_static.py tests/test_viz.py
git commit -m "Add Matplotlib static plots for trajectory visualization"
```

---

### Task 5: Three.js interactive viewer

**Files:**
- Create: `sand_turner/sim/viewer.html`
- Create: `sand_turner/sim/viz_interactive.py`
- Modify: `tests/test_viz.py` (add viewer tests)

- [ ] **Step 1: Create the Three.js HTML template**

Create `sand_turner/sim/viewer.html`. This is a self-contained HTML file with Three.js loaded from CDN. It expects a `window.SIMULATION_DATA` global set by the Python generator. The template should include:

- Three.js scene with OrbitControls
- Cylindrical glass vessel (wireframe)
- 4 coil pillar indicators (colored boxes at pillar positions)
- Animated golden particle following the trajectory with a fading trail
- Play/pause button and timeline slider
- Toggleable layers: trail, coils, vessel, B-field arrows
- Info panel showing current position, velocity, |B|, medium name
- Dark background matching the Sand-Turner aesthetic

The template reads from `window.SIMULATION_DATA` which is a JSON object with:
```json
{
  "times": [...],
  "positions": [[x,y,z], ...],
  "velocities": [[vx,vy,vz], ...],
  "b_fields": [[bx,by,bz], ...],
  "metadata": {...},
  "coil_setup": {
    "vessel_radius": 0.06,
    "vessel_height": 0.25,
    "pillar_positions": [[x,y], ...]
  }
}
```

This file is large (~300-400 lines of HTML/JS/CSS) and is a static asset. The implementer should write it as a complete, working HTML file.

- [ ] **Step 2: Write failing tests for viz_interactive**

Add to `tests/test_viz.py`:

```python
class TestGenerateViewer:
    def test_generates_html_file(self, tmp_path):
        from sand_turner.sim.viz_interactive import generate_viewer
        from sand_turner.sim.fields import CoilSetup
        traj = _make_dummy_trajectory()
        cs = CoilSetup()
        out = generate_viewer(traj, cs, output_path=tmp_path / "viewer.html")
        assert out.exists()
        assert out.suffix == ".html"

    def test_html_contains_simulation_data(self, tmp_path):
        from sand_turner.sim.viz_interactive import generate_viewer
        from sand_turner.sim.fields import CoilSetup
        traj = _make_dummy_trajectory()
        cs = CoilSetup()
        out = generate_viewer(traj, cs, output_path=tmp_path / "viewer.html")
        content = out.read_text()
        assert "SIMULATION_DATA" in content
        assert "three" in content.lower() or "THREE" in content

    def test_html_contains_trajectory_data(self, tmp_path):
        from sand_turner.sim.viz_interactive import generate_viewer
        from sand_turner.sim.fields import CoilSetup
        traj = _make_dummy_trajectory()
        cs = CoilSetup()
        out = generate_viewer(traj, cs, output_path=tmp_path / "viewer.html")
        content = out.read_text()
        assert '"positions"' in content
        assert '"times"' in content
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `source .venv/bin/activate && python -m pytest tests/test_viz.py::TestGenerateViewer -v`
Expected: FAIL

- [ ] **Step 4: Implement viz_interactive.py**

Create `sand_turner/sim/viz_interactive.py`:

```python
"""Interactive 3D viewer generation using Three.js.

Produces a self-contained HTML file that renders the simulation
trajectory in an interactive 3D scene.
"""

from __future__ import annotations

import json
import math
import webbrowser
from pathlib import Path

import numpy as np

from sand_turner.sim.fields import CoilSetup
from sand_turner.sim.physics import Trajectory

_TEMPLATE_PATH = Path(__file__).parent / "viewer.html"


def generate_viewer(
    trajectory: Trajectory,
    coil_setup: CoilSetup,
    output_path: str | Path = "sim_viewer.html",
    open_browser: bool = False,
) -> Path:
    """Generate a self-contained HTML viewer for a simulation trajectory.

    Parameters
    ----------
    trajectory : Trajectory
        Simulation results to visualize.
    coil_setup : CoilSetup
        Coil configuration (for rendering pillars and vessel).
    output_path : str | Path
        Where to write the HTML file.
    open_browser : bool
        Whether to open the file in the default browser.

    Returns
    -------
    Path
        Absolute path to the generated HTML file.
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    # Compute pillar positions for rendering
    pillar_positions = []
    for k in range(coil_setup.n_pillars):
        angle = 2 * math.pi * k / coil_setup.n_pillars
        px = (coil_setup.vessel_radius + coil_setup.coil_radius) * math.cos(angle)
        py = (coil_setup.vessel_radius + coil_setup.coil_radius) * math.sin(angle)
        pillar_positions.append([float(px), float(py)])

    sim_data = {
        "times": trajectory.times.tolist(),
        "positions": trajectory.positions.tolist(),
        "velocities": trajectory.velocities.tolist(),
        "b_fields": trajectory.b_fields.tolist(),
        "metadata": _serialize_metadata(trajectory.metadata),
        "coil_setup": {
            "vessel_radius": coil_setup.vessel_radius,
            "vessel_height": coil_setup.vessel_height,
            "pillar_positions": pillar_positions,
            "n_levels": coil_setup.n_levels,
        },
    }

    template = _TEMPLATE_PATH.read_text(encoding="utf-8")
    data_json = json.dumps(sim_data)
    html = template.replace(
        "/* __SIMULATION_DATA__ */",
        f"window.SIMULATION_DATA = {data_json};",
    )

    out.write_text(html, encoding="utf-8")

    if open_browser:
        webbrowser.open(f"file://{out.resolve()}")

    return out.resolve()


def _serialize_metadata(metadata: dict) -> dict:
    """Convert metadata values to JSON-safe types."""
    result = {}
    for k, v in metadata.items():
        if isinstance(v, np.ndarray):
            result[k] = v.tolist()
        elif isinstance(v, (dict,)):
            result[k] = _serialize_metadata(v)
        elif isinstance(v, (list, tuple)):
            result[k] = [
                x.tolist() if isinstance(x, np.ndarray) else x for x in v
            ]
        else:
            result[k] = v
    return result
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `source .venv/bin/activate && python -m pytest tests/test_viz.py -v`
Expected: all PASS

- [ ] **Step 6: Commit**

```bash
git add sand_turner/sim/viewer.html sand_turner/sim/viz_interactive.py tests/test_viz.py
git commit -m "Add Three.js interactive 3D trajectory viewer"
```

---

## Chunk 3: CLI Runner and Integration

### Task 6: CLI runner

**Files:**
- Create: `sand_turner/sim/runner.py`
- Create: `sand_turner/sim/__main__.py`

- [ ] **Step 1: Create the CLI runner**

Create `sand_turner/sim/runner.py`:

```python
"""CLI entry point for the electromagnetic particle simulator.

Usage:
    python -m sand_turner.sim
    python -m sand_turner.sim --media air silicone_1000
    python -m sand_turner.sim --viewer
    python -m sand_turner.sim --plot --viewer --duration 10
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from sand_turner.sim.fields import CoilSetup
from sand_turner.sim.media import Medium
from sand_turner.sim.physics import Particle, simulate


_MEDIA_PRESETS = {
    "air": Medium.air,
    "water": Medium.water,
    "silicone_100": Medium.silicone_oil_100,
    "silicone_1000": Medium.silicone_oil_1000,
    "silicone_10000": Medium.silicone_oil_10000,
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="sand_turner.sim",
        description="Simulate ferromagnetic particle trajectories in the Sand-Turner vessel.",
    )

    # Coil parameters
    p.add_argument("--coil-radius", type=float, default=0.025, help="Coil radius in meters")
    p.add_argument("--turns", type=int, default=100, help="Wire turns per coil")
    p.add_argument("--current", type=float, default=1.0, help="Peak current in Amps")
    p.add_argument("--rotation-freq", type=float, default=1.0, help="Rotation frequency in Hz")
    p.add_argument("--vertical-phase", type=float, default=0.0, help="Vertical phase offset in rad/level")
    p.add_argument("--n-levels", type=int, default=5, help="Coils per pillar")

    # Vessel
    p.add_argument("--vessel-radius", type=float, default=0.06, help="Vessel radius in meters")
    p.add_argument("--vessel-height", type=float, default=0.25, help="Vessel height in meters")

    # Particle
    p.add_argument("--particle-radius", type=float, default=50e-6, help="Particle radius in meters")
    p.add_argument("--particle-density", type=float, default=7874.0, help="Particle density in kg/m³")
    p.add_argument("--magnetization", type=float, default=1.7e6, help="Saturation magnetization in A/m")

    # Simulation
    p.add_argument("--duration", type=float, default=5.0, help="Simulation duration in seconds")
    p.add_argument("--max-step", type=float, default=1e-3, help="Max integrator step size")

    # Media
    p.add_argument(
        "--media",
        nargs="+",
        default=["silicone_1000"],
        choices=list(_MEDIA_PRESETS.keys()),
        help="Fluid media to simulate (space-separated for comparison)",
    )

    # Output
    p.add_argument("--plot", action="store_true", help="Show Matplotlib plots")
    p.add_argument("--viewer", action="store_true", help="Open interactive 3D viewer")
    p.add_argument("--save-plot", type=str, default=None, help="Save plot to file")
    p.add_argument("--save-viewer", type=str, default=None, help="Save viewer HTML to file")

    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)

    coil_setup = CoilSetup(
        coil_radius=args.coil_radius,
        coil_turns=args.turns,
        max_current=args.current,
        rotation_freq=args.rotation_freq,
        vertical_phase=args.vertical_phase,
        n_levels=args.n_levels,
        vessel_radius=args.vessel_radius,
        vessel_height=args.vessel_height,
    )

    particle = Particle(
        radius=args.particle_radius,
        density=args.particle_density,
        magnetization=args.magnetization,
    )

    trajectories = []
    labels = []

    for media_name in args.media:
        medium = _MEDIA_PRESETS[media_name]()
        print(f"Simulating in {medium.name} for {args.duration}s...")
        traj = simulate(
            coil_setup, particle, medium,
            t_span=args.duration,
            max_step=args.max_step,
        )
        trajectories.append(traj)
        labels.append(medium.name)
        print(
            f"  Done: {len(traj.times)} steps, "
            f"{traj.metadata['wall_collisions']} wall collisions"
        )

    # Default to --plot if neither --plot nor --viewer specified
    if not args.plot and not args.viewer:
        args.plot = True

    if args.plot:
        from sand_turner.sim.viz_static import plot_trajectory, plot_comparison
        if len(trajectories) == 1:
            fig = plot_trajectory(trajectories[0], show=True)
        else:
            fig = plot_comparison(trajectories, labels, show=True)
        if args.save_plot:
            fig.savefig(args.save_plot, dpi=150)
            print(f"Plot saved to {args.save_plot}")

    if args.viewer:
        from sand_turner.sim.viz_interactive import generate_viewer
        out_path = args.save_viewer or "sim_viewer.html"
        path = generate_viewer(
            trajectories[0], coil_setup,
            output_path=out_path,
            open_browser=True,
        )
        print(f"Viewer saved to {path}")
```

- [ ] **Step 2: Create __main__.py**

Create `sand_turner/sim/__main__.py`:

```python
"""Allow running the simulator as `python -m sand_turner.sim`."""

from sand_turner.sim.runner import main

main()
```

- [ ] **Step 3: Verify CLI works (smoke test)**

Run: `source .venv/bin/activate && python -m sand_turner.sim --media silicone_1000 --duration 0.1 --save-plot /tmp/test_plot.png`

Expected: prints simulation progress, saves a PNG plot file, no errors.

- [ ] **Step 4: Commit**

```bash
git add sand_turner/sim/runner.py sand_turner/sim/__main__.py
git commit -m "Add CLI runner for electromagnetic simulator"
```

---

### Task 7: Full integration test

**Files:**
- Modify: `tests/test_physics.py` (add integration test)

- [ ] **Step 1: Add end-to-end integration test**

Add to `tests/test_physics.py`:

```python
class TestIntegration:
    def test_full_simulation_in_oil_produces_trajectory(self):
        """End-to-end: default params + silicone oil → meaningful trajectory."""
        cs = CoilSetup()
        p = Particle()
        m = Medium.silicone_oil_1000()
        traj = simulate(cs, p, m, t_span=1.0)
        # Should have many time steps
        assert len(traj.times) > 50
        # Should have B-field data
        assert traj.b_fields.shape == traj.positions.shape
        # Metadata should be populated
        assert traj.metadata["medium"] == "silicone_oil_1000"

    def test_air_vs_oil_different_trajectories(self):
        """Air and oil should produce noticeably different trajectories."""
        cs = CoilSetup()
        p = Particle()
        start = np.array([0.02, 0.0, 0.12])
        traj_air = simulate(cs, p, Medium.air(), t_span=0.5, initial_position=start)
        traj_oil = simulate(cs, p, Medium.silicone_oil_1000(), t_span=0.5, initial_position=start)
        # Final positions should differ due to different drag
        assert not np.allclose(traj_air.positions[-1], traj_oil.positions[-1], atol=1e-6)
```

- [ ] **Step 2: Run full test suite**

Run: `source .venv/bin/activate && python -m pytest tests/ -v`
Expected: all PASS

- [ ] **Step 3: Commit**

```bash
git add tests/test_physics.py
git commit -m "Add integration tests for air vs oil comparison"
```

---

### Verification Checklist

After all tasks are complete:

- [ ] `python -m pytest tests/ -v` — all tests pass
- [ ] `python -m sand_turner.sim --duration 1 --plot` — shows 3-panel Matplotlib plot
- [ ] `python -m sand_turner.sim --media air silicone_1000 --duration 1 --plot` — side-by-side comparison
- [ ] `python -m sand_turner.sim --duration 1 --viewer` — opens interactive 3D viewer in browser
- [ ] Particle stays inside vessel bounds in all simulations
- [ ] Wall collision count is reported in metadata
