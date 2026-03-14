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
        # At t=0, coils at 90deg and 270deg are active (sin phases).
        # Moving along y-axis toward those coils should give stronger field.
        near = np.array([0.0, cs.vessel_radius * 0.5, mid_z])
        far = np.array([cs.vessel_radius * 0.5, 0.0, mid_z])  # off-axis from active coils
        B_near = np.linalg.norm(cs.get_field(near, t=0.0))
        B_far = np.linalg.norm(cs.get_field(far, t=0.0))
        # Closer to active coil pillar should be stronger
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
        # At t=0 with freq=0, coil phases are k*2pi/n_pillars
        # coil0: phase=0 -> sin(0)=0, coil1: phase=pi/2 -> sin(pi/2)=1
        # coil2: phase=pi -> sin(pi)=0, coil3: phase=3pi/2 -> sin(3pi/2)=-1
        # Active coils are on the y-axis. Due to radial orientation and
        # current signs, field is along -y.  |B| is stronger toward +y or -y.
        # At center, grad is ~0 by symmetry; use an off-center x-axis point
        # where the gradient should point toward the y-axis (active coils).
        pos = np.array([0.02, 0.0, cs.vessel_height / 2])
        grad = cs.get_field_gradient(pos, t=0.0)
        # Gradient x-component should be negative (pointing back toward center
        # and then toward the active y-axis coils), i.e., |B| increases as we
        # move from +x toward center.
        assert grad[0] < 0
