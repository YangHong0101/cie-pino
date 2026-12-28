import numpy as np
import pytest

from ciepino.conformal import failure_probability, quantile
from ciepino.fatigue import FatigueParameters, hashin_life, life_at, rainflow, swt_life, worn_section


def test_worn_section_limits():
    d = 0.0254
    area, z = worn_section(d, 0.0)
    assert area == pytest.approx(np.pi * d**2 / 4.0)
    assert z == pytest.approx(np.pi * d**3 / 32.0)
    r, h = d / 2.0, 0.004
    y, dy = np.linspace(-r, r - h, 200001, retstep=True)
    b = 2.0 * np.sqrt(np.maximum(r**2 - y**2, 0.0))
    a = np.trapezoid(b, dx=dy)
    c = np.trapezoid(b * y, dx=dy) / a
    inertia = np.trapezoid(b * (y - c) ** 2, dx=dy)
    area, z = worn_section(d, h)
    assert area == pytest.approx(a, rel=1e-4)
    assert z == pytest.approx(inertia / max(r - h - c, r + c), rel=1e-4)


def test_rainflow():
    t = np.linspace(0.0, 2.0 * np.pi, 400, endpoint=False)
    one = rainflow(3.0 + 2.0 * np.sin(t))
    assert one.shape == (1, 2)
    assert one[0] == pytest.approx([4.0, 3.0], abs=1e-3)
    assert len(rainflow([0, 10, 4, 6, 0, 10, 0])) == 3
    assert len(rainflow(np.ones(10))) == 0


def test_life_laws():
    p = FatigueParameters()
    n = swt_life(np.array([257e6]), np.array([500e6]), p)[0]
    rhs = p.sigma_f**2 / 206e9 * (2 * n) ** (2 * p.b) + p.sigma_f * p.eps_f * (2 * n) ** (p.b + p.c)
    assert rhs == pytest.approx(257e6 * 500e6 / 206e9, rel=1e-6)
    assert hashin_life(487.5e6, 0.0, 0.0, p) == pytest.approx(48.6e6, rel=0.01)


def test_wear_shortens_life():
    t = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
    args = (3e4 + 1.5e4 * np.sin(t), 60.0 + 40.0 * np.cos(t), np.zeros(64))
    p = FatigueParameters()
    assert life_at(*args, 2e-10, 0.0254, True, p) < life_at(*args, 0.0, 0.0254, True, p)


def test_conformal_coverage():
    rng = np.random.default_rng(0)
    hits = []
    for _ in range(400):
        noise = np.exp(rng.normal(0.0, 0.3, 281))
        hits.append(abs(np.log(noise[-1])) <= quantile(noise[:-1], np.ones(280), 0.1))
    assert np.mean(hits) > 0.86
    assert quantile(np.ones(5), np.ones(5), 0.1) == np.inf


def test_failure_probability_is_monotone():
    r = np.random.default_rng(1).normal(0.0, 0.26, 280)
    p = [failure_probability(x, 7.1e6, r) for x in (6e6, 9.55e6, 15e6)]
    assert p[0] > 0.5 > p[1] > p[2]
