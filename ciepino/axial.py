"""Axial wave equation, Eq. (3), with Coulomb drag and buoyant weight."""

import numpy as np
from scipy.linalg import solveh_banded

from .surface import polished_rod

V_EPS = 1e-3


class AxialSolver:
    """Lumped-mass finite elements in s and a dissipative Newmark scheme in t."""

    def __init__(self, s, string, traj, op, steps=1024):
        self.s, self.op, self.steps = s, op, steps
        mid = 0.5 * (s[1:] + s[:-1])
        h = np.diff(s)
        self.k = string.profile("EA", mid) / h
        self.h = h
        self.mass = self._lump(string.profile("rhoA", mid) * h)
        self.weight = self._lump(string.profile("qe", mid) * np.cos(traj.at("alpha", mid)) * h)
        self.trib = self._lump(h)
        self.dt = op.period / steps
        self.load = op.fluid_load(string, traj)
        self.damp = op.axial_damping * self.mass
        self.diag = np.append(self.k[:-1] + self.k[1:], self.k[-1])
        self.ab = np.zeros((2, len(s) - 1))
        self.ab[0, 1:] = -self.k[1:]
        self.top = polished_rod((np.arange(steps) + 1) * self.dt, op)

    @staticmethod
    def _lump(e):
        out = np.zeros(len(e) + 1)
        out[:-1] += 0.5 * e
        out[1:] += 0.5 * e
        return out

    def _static(self, bottom):
        """Displacement under weight and a bottom tension with the top at zero."""
        tension = bottom + np.cumsum(self.weight[1:][::-1])[::-1]
        return np.concatenate([[0.0], np.cumsum(tension / self.k)])

    def start(self):
        """Initial state (u, v, a) with the string hanging in the fluid."""
        n = len(self.s)
        self.pull = 0.5 * self.load
        return self._static(self.pull) + polished_rod(0.0, self.op), np.zeros(n), np.zeros(n)

    def advance(self, state, step, contact=None, pump=None):
        """One time step ending at (step + 1) * dt.

        ``contact`` is the nodal normal force per unit length; ``pump`` is the tension
        applied by the pump. Without ``pump`` the load follows the valve law, in which
        it transfers over the plunger travel ``fill_travel``.
        """
        u, v, a = state
        dt, gamma, beta = self.dt, 0.55, 0.275625
        a0, a1 = 1.0 / (beta * dt**2), gamma / (beta * dt)
        if pump is None:
            rate = self.load / self.op.fill_travel
            pump = np.clip(self.pull - rate * v[-1] * dt, -self.op.downstroke_resistance, self.load)
        self.pull = pump
        top = self.top[step % self.steps]
        pred_u = u + dt * v + dt**2 * (0.5 - beta) * a
        pred_v = v + dt * (1.0 - gamma) * a
        rhs0 = self.weight + a0 * self.mass * pred_u
        rhs0[-1] += pump
        drag = None if contact is None else self.op.friction * contact * self.trib
        w = None
        # The secant iteration on the friction law starts from the drag-free velocity,
        # so that a node at rest can break loose within one step.
        for it in range(1 if drag is None else 5):
            c = self.damp
            if it > 0:
                c = c + drag * np.tanh(np.abs(w) / V_EPS) / (np.abs(w) + 1e-9)
            self.ab[1] = self.diag + a0 * self.mass[1:] + a1 * c[1:]
            r = (rhs0 + c * (a1 * pred_u - pred_v))[1:]
            r[0] += self.k[0] * top
            new = np.empty(len(u))
            new[0] = top
            new[1:] = solveh_banded(self.ab, r, check_finite=False)
            acc = a0 * (new - pred_u)
            w = pred_v + gamma * dt * acc
        return new, w, acc

    def tension(self, u):
        return self.k * np.diff(u)

    def frictionless(self, strokes=5, n_out=128):
        """Uncoupled wave-equation pass giving the pump card and the preliminary force."""
        state, every = self.start(), self.steps // n_out
        force, pump = np.zeros((len(self.s) - 1, n_out)), np.zeros(n_out)
        for i in range(strokes * self.steps):
            state = self.advance(state, i)
            if (i + 1) % every == 0:
                k = ((i + 1) // every) % n_out
                force[:, k], pump[k] = self.tension(state[0]), self.pull
        return force, pump
