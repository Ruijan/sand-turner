"""Magnetic field computation from a multi-pillar coil arrangement.

Uses magpylib for analytical Biot-Savart solutions (elliptic integrals).
Accurate even in the near-field, unlike dipole approximation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import magpylib as magpy
import numpy as np
from scipy.spatial.transform import Rotation as R


@dataclass
class CoilSetup:
    """Parametric electromagnet arrangement for the Sand-Turner vessel.

    Four (or more) pillars at equal angular spacing around a cylindrical
    vessel, each with a vertical stack of coils.  Sinusoidal currents
    with per-pillar and per-level phase offsets create a rotating and
    optionally vertically traveling magnetic field.

    All lengths are in metres; magpylib v5 uses SI units natively and
    returns B-field in Tesla.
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
        result: list[tuple[np.ndarray, float]] = []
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
            # Each coil is a circular current loop; coil_turns multiplies
            # the effective current.
            coil = magpy.current.Circle(
                current=current * self.coil_turns,
                diameter=self.coil_radius * 2,
            )
            coil.position = pos

            # Orient coil so its axis points radially inward (toward vessel
            # center).  Default Circle axis is +z; we rotate it to point
            # from the pillar toward the origin in the horizontal plane.
            radial = -pos.copy()
            radial[2] = 0.0  # horizontal only
            norm = np.linalg.norm(radial)
            if norm > 1e-12:
                radial /= norm
                coil.orientation = R.from_rotvec(
                    _rotation_from_z_to(radial)
                )
            sources.append(coil)
        return magpy.Collection(*sources)

    def get_field(self, position: np.ndarray, t: float) -> np.ndarray:
        """Compute the B-field vector at a position and time.

        Parameters
        ----------
        position : np.ndarray
            Observation point in metres, shape ``(3,)``.
        t : float
            Time in seconds.

        Returns
        -------
        np.ndarray
            B-field vector in Tesla, shape ``(3,)``.
        """
        coll = self.build_magpylib_collection(t)
        B: np.ndarray = coll.getB(position)
        return B

    def get_field_gradient(self, position: np.ndarray, t: float) -> np.ndarray:
        r"""Compute the gradient of \|B\| at a position via central finite differences.

        Returns
        -------
        np.ndarray
            Gradient vector :math:`\nabla|B|`, shape ``(3,)``.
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
    """Compute rotation vector that rotates [0, 0, 1] to *target* direction."""
    z = np.array([0.0, 0.0, 1.0])
    cross = np.cross(z, target)
    sin_angle = np.linalg.norm(cross)
    cos_angle = float(np.dot(z, target))
    if sin_angle < 1e-12:
        return np.zeros(3) if cos_angle > 0 else np.array([math.pi, 0.0, 0.0])
    axis = cross / sin_angle
    angle = math.atan2(sin_angle, cos_angle)
    return axis * angle
