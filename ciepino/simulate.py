"""Coupled axial-lateral reference solution and transfer to the operator grid."""

import numpy as np

from .axial import AxialSolver
from .lateral import LateralSolver
from .mechanics import coupling_index
from .surface import polished_rod


FLOAT_LIMIT = 5e3  # N


def mesh(string, size):
    """Nodes with spacing close to ``size`` and a node on every junction."""
    edges = np.concatenate([[0.0], string.junctions, [string.length]])
    parts = [np.linspace(a, b, max(int(round((b - a) / size)), 2) + 1) for a, b in zip(edges[:-1], edges[1:])]
    return np.concatenate([parts[0]] + [p[1:] for p in parts[1:]])


def hermite(s, x, sq):
    """Cubic Hermite interpolation of nodal (value, slope) pairs at ``sq``."""
    e = np.clip(np.searchsorted(s, sq, side="right") - 1, 0, len(s) - 2)
    h = s[e + 1] - s[e]
    z = (sq - s[e]) / h
    shape = [1 - 3 * z**2 + 2 * z**3, h * (z - 2 * z**2 + z**3), 3 * z**2 - 2 * z**3, h * (z**3 - z**2)]
    a, b = x[..., e, :, :], x[..., e + 1, :, :]
    return (shape[0][:, None] * a[..., 0] + shape[1][:, None] * a[..., 1]
            + shape[2][:, None] * b[..., 0] + shape[3][:, None] * b[..., 1])


def nodal_moment(s, x, string, traj):
    """Bending moment EI(w'' + kappa n) at element centres, shape (nt, ne, 2)."""
    h = np.diff(s)[:, None]
    mid = 0.5 * (s[1:] + s[:-1])
    curv = (x[:, 1:, :, 1] - x[:, :-1, :, 1]) / h
    kap = np.stack([traj.at("kappa_h", mid), traj.at("kappa_r", mid)], axis=1)
    return mid, string.profile("EI", mid)[:, None] * (curv + kap)


def simulate(string, traj, op, size=0.5, nt=128, strokes=3, max_strokes=6, tol=0.01, substeps=8):
    """March the coupled problem until the stroke repeats and return the last stroke.

    Each lateral step is preceded by ``substeps`` axial steps that use the latest
    contact force. The stroke is accepted as periodic when the peak and minimum
    polished-rod loads and the peak junction moment change by less than ``tol``
    (loads relative to the peak load). ``floating`` marks strings whose polished-rod
    load turns compressive, for which the displacement boundary condition is invalid;
    the march stops early once that compression exceeds ``FLOAT_LIMIT``.
    """
    s = mesh(string, size)
    mid = 0.5 * (s[1:] + s[:-1])
    axial = AxialSolver(s, string, traj, op, steps=substeps * nt)
    lateral = LateralSolver(s, string, traj, op)
    tension0, pump = axial.frictionless(n_out=nt)
    phase = np.arange(1, substeps + 1) / substeps
    near = np.abs(mid - string.junctions[0]) < 3.0 * string.ell()[0] if len(string.junctions) else mid > 0
    n, dt = len(s), op.period / nt
    u, v = np.zeros((n, nt)), np.zeros((n, nt))
    force, fn_all, states = np.zeros((n - 1, nt)), np.zeros((n, nt)), np.zeros((nt, n, 2, 2))
    state, x, fn, last, change = axial.start(), np.zeros((n, 2, 2)), np.zeros(n), None, np.inf
    prev = x
    for stroke in range(max_strokes):
        for k in range(nt):
            for i, z in enumerate(phase):
                pull = (1.0 - z) * pump[k] + z * pump[(k + 1) % nt]
                state = axial.advance(state, k * substeps + i, fn, pull)
            tension = axial.tension(state[0])
            if tension[0] < -FLOAT_LIMIT:
                return {"converged": False, "floating": True}
            new, fn, _ = lateral.step(x, prev, tension, state[1], dt, fn)
            prev, x = x, new
            c = (k + 1) % nt
            u[:, c], v[:, c], force[:, c], fn_all[:, c], states[c] = state[0], state[1], tension, fn, x
        moment = np.sqrt((nodal_moment(s, states, string, traj)[1][:, near] ** 2).sum(2)).max()
        now = np.array([force[0].max(), force[0].min(), moment])
        if last is not None:
            change = np.max(np.abs(now - last) / np.array([now[0], now[0], now[2]]))
        last = now
        if stroke + 1 >= strokes and change < tol:
            break
    return {"s": s, "mid": mid, "t": np.arange(nt) * dt, "u": u, "v": v, "x": states, "fn": fn_all,
            "tension": force, "pump": pump, "tension0": tension0, "change": change,
            "converged": bool(change < tol), "floating": bool(force[0].min() < 0.0)}


def to_grid(sol, string, traj, op, ns, nt):
    """Sample a solution and the operator inputs on a uniform (ns, nt) grid."""
    s = np.linspace(0.0, string.length, ns)
    stride = sol["x"].shape[0] // nt
    at = lambda f, x: np.stack([np.interp(s, x, col) for col in f.T], axis=1)
    x = sol["x"][::stride]
    t = sol["t"][::stride]
    xi0 = coupling_index(s, at(sol["tension0"][:, ::stride], sol["mid"]), string, traj)
    out = {
        "u": at(sol["u"][:, ::stride], sol["s"]),
        "w": np.moveaxis(hermite(sol["s"], x, s), 0, 1),
        "fn": at(sol["fn"][:, ::stride], sol["s"]),
        "xi0": xi0, "Upr": polished_rod(t, op), "Fp": -sol["pump"][::stride],
        "s": s, "t": t, "period": op.period, "length": string.length, "mu": op.friction,
        "ca": op.axial_damping, "cl": op.lateral_damping,
        "junctions": string.junctions, "chi": string.chi(), "ell": string.ell(),
        "EA_ratio": np.array([a.EA / b.EA for a, b in zip(string.segments[:-1], string.segments[1:])]),
    }
    for name in ("kappa", "tau", "alpha", "kappa_h", "kappa_r", "tvd"):
        out[name] = traj.at(name, s)
    for name in ("EI", "EA", "rhoA", "rc", "qe", "diameter", "steel"):
        out[name] = string.profile(name, s)
    return out
