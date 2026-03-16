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
        cs = CoilSetup(max_current=0.0, n_levels=1)  # no current = no field
        p = Particle()
        m = Medium.air()
        traj = simulate(cs, p, m, t_span=0.05, initial_position=np.array([0.0, 0.0, 0.12]), max_step=5e-3)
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
        cs = CoilSetup(max_current=1.0, rotation_freq=1.0, n_levels=2)
        p = Particle()
        m = Medium.silicone_oil_1000()
        start = np.array([0.0, 0.0, cs.vessel_height / 2])
        traj = simulate(cs, p, m, t_span=0.05, initial_position=start, max_step=5e-3)
        # Should have moved in xy plane
        xy_displacement = np.linalg.norm(traj.positions[-1, :2] - start[:2])
        assert xy_displacement > 0


class TestBoundaryReflection:
    def test_particle_stays_inside_vessel(self):
        """Particle must not escape the vessel bounds."""
        cs = CoilSetup(max_current=2.0, n_levels=2)
        p = Particle()
        m = Medium.air()  # low drag = fast movement
        start = np.array([0.04, 0.0, cs.vessel_height / 2])
        traj = simulate(cs, p, m, t_span=0.1, initial_position=start, max_step=5e-3)
        radii = np.linalg.norm(traj.positions[:, :2], axis=1)
        assert np.all(radii <= cs.vessel_radius + 1e-6)
        assert np.all(traj.positions[:, 2] >= -1e-6)
        assert np.all(traj.positions[:, 2] <= cs.vessel_height + 1e-6)


class TestIntegration:
    def test_full_simulation_in_oil_produces_trajectory(self):
        """End-to-end: reduced params + silicone oil -> meaningful trajectory."""
        cs = CoilSetup(n_levels=2)
        p = Particle()
        m = Medium.silicone_oil_1000()
        traj = simulate(cs, p, m, t_span=0.05, max_step=5e-3)
        # Should have many time steps
        assert len(traj.times) > 10
        # Should have B-field data
        assert traj.b_fields.shape == traj.positions.shape
        # Metadata should be populated
        assert traj.metadata["medium"] == "silicone_oil_1000"

    def test_air_vs_oil_different_trajectories(self):
        """Air and oil should produce noticeably different trajectories."""
        cs = CoilSetup(n_levels=2)
        p = Particle()
        start = np.array([0.02, 0.0, 0.12])
        traj_air = simulate(cs, p, Medium.air(), t_span=0.05, initial_position=start, max_step=5e-3)
        traj_oil = simulate(cs, p, Medium.silicone_oil_1000(), t_span=0.05, initial_position=start, max_step=5e-3)
        # Final positions should differ due to different drag
        assert not np.allclose(traj_air.positions[-1], traj_oil.positions[-1], atol=1e-6)
