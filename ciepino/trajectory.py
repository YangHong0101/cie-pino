"""Wellbore geometry: minimum-curvature positions, spline frame, curvature, torsion."""

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline

DLS = np.deg2rad(1.0) / 30.0  # one degree per 30 m, in rad/m


def dogleg(inc, azi):
    """Dogleg angle between consecutive stations, Eq. (1). Angles in radians."""
    i0, i1 = inc[:-1], inc[1:]
    c = np.cos(i1 - i0) - np.sin(i0) * np.sin(i1) * (1.0 - np.cos(np.diff(azi)))
    return np.arccos(np.clip(c, -1.0, 1.0))


def minimum_curvature(md, inc, azi):
    """Station positions (north, east, down) and mean interval curvature."""
    dl = np.diff(md)
    beta = dogleg(inc, azi)
    small = beta < 1e-9
    rf = np.where(small, 1.0, 2.0 / np.where(small, 1.0, beta) * np.tan(beta / 2.0))
    t = np.stack([np.sin(inc) * np.cos(azi), np.sin(inc) * np.sin(azi), np.cos(inc)], axis=1)
    step = 0.5 * (dl * rf)[:, None] * (t[:-1] + t[1:])
    pos = np.vstack([np.zeros(3), np.cumsum(step, axis=0)])
    return pos, beta / dl


@dataclass
class Trajectory:
    """Geometry sampled on a dense uniform grid of measured depth.

    ``kappa_h`` and ``kappa_r`` are the components of the curvature vector on the
    high-side and right-side axes of the normal plane. In a build section of
    constant azimuth these axes coincide with the Frenet normal and binormal;
    unlike the Frenet frame they stay defined where the curvature vanishes.
    """

    s: np.ndarray
    alpha: np.ndarray
    kappa: np.ndarray
    tau: np.ndarray
    kappa_h: np.ndarray
    kappa_r: np.ndarray
    tvd: np.ndarray

    def at(self, name, s):
        return np.interp(s, self.s, getattr(self, name))


def from_survey(md, inc_deg, azi_deg, n=4096):
    """Build a trajectory from survey stations (degrees)."""
    md = np.asarray(md, float)
    inc, azi = np.deg2rad(inc_deg), np.unwrap(np.deg2rad(azi_deg))
    pos, _ = minimum_curvature(md, inc, azi)
    spline = CubicSpline(md, pos)
    s = np.linspace(md[0], md[-1], n)
    d1, d2, d3 = spline(s, 1), spline(s, 2), spline(s, 3)
    speed = np.linalg.norm(d1, axis=1)
    cross = np.cross(d1, d2)
    cn = np.linalg.norm(cross, axis=1)
    kappa = cn / speed**3
    tau = np.where(kappa > 0.1 * DLS, np.einsum("ij,ij->i", cross, d3) / np.maximum(cn**2, 1e-16), 0.0)
    t = d1 / speed[:, None]
    dt = (d2 - np.einsum("ij,ij->i", d2, t)[:, None] * t) / speed[:, None] ** 2
    alpha = np.arccos(np.clip(t[:, 2], -1.0, 1.0))
    phi = np.where(np.sin(alpha) > 1e-4, np.arctan2(t[:, 1], t[:, 0]), azi[0])
    e_h = np.stack([np.cos(alpha) * np.cos(phi), np.cos(alpha) * np.sin(phi), -np.sin(alpha)], 1)
    e_r = np.stack([-np.sin(phi), np.cos(phi), np.zeros_like(phi)], 1)
    return Trajectory(
        s=s, alpha=alpha, kappa=kappa, tau=np.clip(tau, -0.05, 0.05),
        kappa_h=np.einsum("ij,ij->i", dt, e_h), kappa_r=np.einsum("ij,ij->i", dt, e_r),
        tvd=spline(s)[:, 2],
    )


def load_survey(path, n=4096):
    """Read a CSV with a header row and columns md_m, inc_deg, azi_deg."""
    md, inc, azi = np.loadtxt(path, delimiter=",", skiprows=1, usecols=(0, 1, 2), unpack=True)
    return from_survey(md, inc, azi, n)


def from_dls_profile(depth, knots, dls, turn=0.0, inc0=1.0, spacing=10.0, n=4096):
    """Survey generated from a piecewise-linear build-rate profile.

    ``knots`` are measured depths (m), ``dls`` signed build rates (deg/30 m), and
    ``turn`` the azimuth change (deg) spread over the interval with |dls| > 1.
    """
    md = np.linspace(0.0, depth, int(np.ceil(depth / spacing)) + 1)
    rate = np.interp(md, knots, dls) / 30.0
    inc = inc0 + np.concatenate([[0.0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(md))])
    weight = (np.abs(rate) * 30.0 > 1.0).astype(float)
    azi = 60.0 + (turn * np.cumsum(weight) / weight.sum() if weight.any() else 0.0) * np.ones_like(md)
    return from_survey(md, np.clip(inc, 0.0, 89.0), azi, n)


def baseline_trajectory(depth=2150.0):
    """Trajectory with the local DLS values listed for well H2 in Table 6."""
    knots = [0.0, 1465.0, 1600.0, 1720.0, 1765.0, 1840.0, 1950.0, depth]
    dls = [0.05, 0.05, 4.8, 6.2, 6.6, 1.6, 1.4, 0.9]
    return from_dls_profile(depth, knots, dls, inc0=2.6)
