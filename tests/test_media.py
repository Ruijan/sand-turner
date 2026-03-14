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
