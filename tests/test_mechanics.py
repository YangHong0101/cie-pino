import numpy as np
import pytest

from ciepino.lateral import LateralSolver
from ciepino.mechanics import critical_load
from ciepino.rodstring import CFRP, STEEL, RodString, Segment, hybrid
from ciepino.simulate import nodal_moment
from ciepino.surface import Operation, polished_rod
from ciepino.trajectory import DLS, baseline_trajectory, from_dls_profile, from_survey


def test_baseline_constants():
    string = hybrid()
    steel = string.segments[1]
    kappa, alpha, rc = 6.2 * DLS, np.deg2rad(38.0), 0.0183
    qe = steel.buoyant_weight(960.0)
    assert string.chi()[0] == pytest.approx(5.14, abs=0.005)
    assert string.ell()[0] == pytest.approx(4.97, abs=0.005)
    assert critical_load(steel.EI, kappa, rc, qe, alpha) == pytest.approx(8830.0, rel=1e-3)
    assert critical_load(steel.EI, 0.0, rc, qe, alpha) == pytest.approx(4400.0, rel=2e-3)


def test_circular_arc():
    md = np.linspace(0.0, 900.0, 91)
    traj = from_survey(md, 3.0 / 30.0 * md, np.full_like(md, 40.0))
    inner = slice(200, -200)
    assert np.allclose(traj.kappa[inner], 3.0 * DLS, rtol=1e-3)
    assert np.allclose(traj.kappa_h[inner], traj.kappa[inner], rtol=1e-3)
    assert traj.tvd[-1] == pytest.approx(np.sin(900.0 * 3.0 * DLS) / (3.0 * DLS), rel=1e-4)


def test_baseline_junction_geometry():
    traj = baseline_trajectory()
    assert traj.at("kappa", 1720.0) / DLS == pytest.approx(6.2, abs=0.05)
    assert np.rad2deg(traj.at("alpha", 1720.0)) == pytest.approx(38.0, abs=0.5)


def test_polished_rod_motion():
    op = Operation()
    u = polished_rod(np.linspace(0.0, op.period, 1001), op)
    assert u[0] == pytest.approx(0.0, abs=1e-6)
    assert u.min() == pytest.approx(-op.stroke, rel=1e-4)


def test_moment_is_continuous_at_junction():
    string = RodString((Segment(CFRP, 0.019, 60.0), Segment(STEEL, 0.0254, 120.0)))
    traj = from_dls_profile(120.0, [0.0, 120.0], [6.0, 6.0], inc0=30.0)
    s = np.arange(0.0, 120.0 + 1e-9, 0.0625)
    solver = LateralSolver(s, string, traj, Operation(friction=0.0))
    x, tension, still = np.zeros((len(s), 2, 2)), np.full(len(s) - 1, 2e4), np.zeros(len(s))
    for _ in range(10):
        x, fn, _ = solver.step(x, x, tension, still, 1.0, still)
    _, m = nodal_moment(s, x[None], string, traj)
    m, j = m[0, :, 0], int(np.argmin(np.abs(s - 60.0)))
    above, below = 1.5 * m[j - 1] - 0.5 * m[j - 2], 1.5 * m[j] - 0.5 * m[j + 1]
    assert above == pytest.approx(below, rel=0.05)
    assert fn.min() >= 0.0
