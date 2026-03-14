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
