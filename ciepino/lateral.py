"""Lateral beam-in-tube dynamics, Eq. (4), with unilateral contact."""

import numpy as np
from scipy.linalg import solve_banded

from .axial import V_EPS

_B = 7  # half bandwidth for the nodal ordering (w_h, th_h, w_r, th_r)


class LateralSolver:
    """Hermite beam elements in the two axes of the normal plane, implicit in time.

    The hole curvature enters through the rotation pair EI*kappa on every element,
    which reduces to the interface doublet where EI jumps.
    """

    def __init__(self, s, string, traj, op, penalty=5e5, smooth=1e-4):
        self.n = len(s)
        self.h = h = np.diff(s)
        mid = 0.5 * (s[1:] + s[:-1])
        self.op, self.penalty, self.smooth = op, penalty, smooth
        self.trib = np.zeros(self.n)
        self.trib[:-1] += 0.5 * h
        self.trib[1:] += 0.5 * h
        lump = lambda e: 0.5 * (np.append(e * h, 0.0) + np.insert(e * h, 0, 0.0))
        self.rc = np.minimum(string.profile("rc", s, "left"), string.profile("rc", s, "right"))
        self.mass = lump(string.profile("rhoA", mid))
        self.kappa = np.stack([traj.at("kappa_h", mid), traj.at("kappa_r", mid)])
        self.gravity = -lump(string.profile("qe", mid) * np.sin(traj.at("alpha", mid)))
        ei = string.profile("EI", mid)
        o = np.ones_like(h)
        self.kb = ei / h**3 * np.array([
            [12 * o, 6 * h, -12 * o, 6 * h], [6 * h, 4 * h**2, -6 * h, 2 * h**2],
            [-12 * o, -6 * h, 12 * o, -6 * h], [6 * h, 2 * h**2, -6 * h, 4 * h**2]])
        self.kg = 1.0 / (30.0 * h) * np.array([
            [36 * o, 3 * h, -36 * o, 3 * h], [3 * h, 4 * h**2, -3 * h, -(h**2)],
            [-36 * o, -3 * h, 36 * o, -3 * h], [3 * h, -(h**2), -3 * h, 4 * h**2]])
        self.couple = ei * self.kappa

    def _apply(self, ke, x):
        """Multiply element matrices by nodal values x of shape (n, 2 axes, 2)."""
        loc = np.stack([x[:-1, :, 0], x[:-1, :, 1], x[1:, :, 0], x[1:, :, 1]])
        f = np.einsum("abe,bep->aep", ke, loc)
        out = np.zeros_like(x)
        out[:-1, :, 0] += f[0]
        out[:-1, :, 1] += f[1]
        out[1:, :, 0] += f[2]
        out[1:, :, 1] += f[3]
        return out

    def _band(self, ke):
        ab = np.zeros((2 * _B + 1, 4 * self.n))
        for p in (0, 2):
            dof = (p, p + 1, p + 4, p + 5)
            for a, da in enumerate(dof):
                for b, db in enumerate(dof):
                    ab[_B + da - db, db::4][: self.n - 1] += ke[a, b]
        return ab

    def contact(self, w):
        """Normal force, its slope, and its potential for the lateral position w.

        The force is a linear penalty with a quadratic onset of width ``smooth``.
        """
        r = np.sqrt((w**2).sum(1)) + 1e-12
        g, k, d = np.maximum(r - self.rc, 0.0), self.penalty, self.smooth
        low = g < d
        force = np.where(low, 0.5 * k * g**2 / d, k * (g - 0.5 * d))
        slope = np.where(low, k * g / d, k)
        energy = np.where(low, k * g**3 / (6.0 * d), 0.5 * k * g * (g - d) + k * d**2 / 6.0)
        return force, slope, energy, r

    def step(self, x, x_prev, tension, speed, dt, fn_old, max_iter=60, tol=1e-6):
        """One backward-Euler step, solved by minimising the incremental potential.

        Newton directions are damped by a diagonal shift whenever compression makes
        the tangent indefinite, and accepted by a backtracking line search.
        """
        ke = self.kb + tension * self.kg
        base = self._band(ke)
        load = np.zeros_like(x)
        tk = tension * self.kappa * self.h
        for p in range(2):
            load[:-1, p, 0] += 0.5 * tk[p]
            load[1:, p, 0] += 0.5 * tk[p]
            load[:-1, p, 1] += self.couple[p]
            load[1:, p, 1] -= self.couple[p]
        load[:, 0, 0] += self.gravity
        slip = np.abs(speed)
        visc = self.op.lateral_damping + self.op.friction * fn_old * np.tanh(slip / V_EPS) / (slip + V_EPS)
        cm, cd = self.mass / dt**2, visc * self.trib / dt
        diag = cm + cd
        load[:, :, 0] += cm[:, None] * (2.0 * x[:, :, 0] - x_prev[:, :, 0]) + cd[:, None] * x[:, :, 0]
        new = x.copy()
        new[[0, -1], :, 0] = 0.0
        shift = 0.0
        kx = self._apply(ke, new)
        for it in range(max_iter):
            w = new[:, :, 0]
            fn, slope, pot, r = self.contact(w)
            res = kx - load
            res[:, :, 0] += diag[:, None] * w + (fn * self.trib / r)[:, None] * w
            res[[0, -1], :, 0] = 0.0
            e = w / r[:, None]
            radial, hoop = slope * self.trib, fn * self.trib / r
            while True:
                ab = base.copy()
                for p in range(2):
                    ab[_B, 2 * p::4] += diag + (radial - hoop) * e[:, p] ** 2 + hoop + shift * self.trib
                cross = (radial - hoop) * e[:, 0] * e[:, 1]
                ab[_B - 2, 2::4] += cross
                ab[_B + 2, 0::4] += cross
                for node in (0, self.n - 1):
                    ab[_B, 4 * node] += 1e14
                    ab[_B, 4 * node + 2] += 1e14
                dx = solve_banded((_B, _B), ab, -res.reshape(-1), overwrite_ab=True,
                                  check_finite=False).reshape(x.shape)
                slope0 = float((res * dx).sum())
                if slope0 <= 0.0 or shift > 1e8:
                    break
                shift = max(4.0 * shift, 100.0)
            kdx = self._apply(ke, dx)
            dw = dx[:, :, 0]
            lin = float(((kx - load) * dx).sum() + (diag[:, None] * w * dw).sum())
            quad = float((dx * kdx).sum() + (diag[:, None] * dw**2).sum())
            pot0 = float((pot * self.trib).sum())
            a = min(1.0, 0.5 * self.rc.min() / max(np.abs(dw).max(), 1e-30))
            for _ in range(12):
                gain = a * lin + 0.5 * a**2 * quad - pot0 + float((self.contact(w + a * dw)[2] * self.trib).sum())
                if gain <= 1e-4 * a * slope0 + 1e-12:
                    break
                a *= 0.5
            new, kx = new + a * dx, kx + a * kdx
            shift = 0.0 if shift < 100.0 else 0.25 * shift
            if np.abs(a * dw).max() < tol:
                break
        return new, self.contact(new[:, :, 0])[0], it + 1
