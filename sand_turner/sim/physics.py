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

        F = V * M_s * grad|B|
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
    """Simulate a particle trajectory."""
    if initial_position is None:
        initial_position = np.array([0.0, 0.0, coil_setup.vessel_height / 2])
    if initial_velocity is None:
        initial_velocity = np.zeros(3)

    y0 = np.concatenate([initial_position, initial_velocity])
    wall_collisions = 0
    collision_times: list[float] = []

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
                collision_times.append(float(i))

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
