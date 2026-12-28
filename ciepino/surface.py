"""Pumping-unit kinematics and pump load."""

from dataclasses import dataclass

import numpy as np

from .rodstring import G

# Proportions of a conventional crank-balanced unit (crank, pitman, beam arms, base).
_R, _P, _A, _C, _I, _HG = 42.0, 132.0, 129.0, 111.0, 111.0, 137.0


@dataclass(frozen=True)
class Operation:
    stroke: float = 4.2
    spm: float = 4.5
    pump_bore: float = 0.0445
    friction: float = 0.21
    intake_pressure: float = 3.0e6
    valve_loss: float = 0.0  # pressure drop through the travelling valve on the downstroke (Pa)
    fill_travel: float = 0.10  # plunger travel over which the valve load transfers (m)
    axial_damping: float = 0.5  # c_a / rhoA (1/s)
    lateral_damping: float = 20.0  # c_l (N s/m^2)

    @property
    def period(self):
        return 60.0 / self.spm

    @property
    def plunger_area(self):
        return np.pi * self.pump_bore**2 / 4.0

    def fluid_load(self, string, traj):
        """Differential load carried by the plunger during the upstroke."""
        head = string.fluid_density * G * traj.at("tvd", string.length)
        return self.plunger_area * max(head - self.intake_pressure, 0.0)

    @property
    def downstroke_resistance(self):
        """Upward force on the plunger while the travelling valve is open."""
        return self.plunger_area * self.valve_loss


def _beam_position(theta):
    k = np.hypot(_I, _HG)
    j = np.sqrt(_R**2 + k**2 - 2.0 * _R * k * np.cos(theta))
    psi = np.arccos((_C**2 + j**2 - _P**2) / (2.0 * _C * j))
    chi = np.arcsin(_R * np.sin(theta) / j)
    return psi - chi


def polished_rod(t, op):
    """Displacement U_pr(t), positive downward, with the upstroke starting at t = 0."""
    dense = _beam_position(np.linspace(0.0, 2.0 * np.pi, 20001))
    lo, hi = dense.min(), dense.max()
    start = 2.0 * np.pi * np.argmin(dense[:-1]) / 20000
    theta = start + 2.0 * np.pi * np.asarray(t) / op.period
    return -op.stroke * (_beam_position(theta) - lo) / (hi - lo)
