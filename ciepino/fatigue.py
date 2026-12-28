"""Wear-fatigue damage: Archard wear, worn section, SWT and Hashin-type laws, Miner sum."""

from dataclasses import dataclass

import numpy as np

from .rodstring import G, STEEL


@dataclass(frozen=True)
class FatigueParameters:
    sigma_f: float = 1437e6
    b: float = -0.081
    eps_f: float = 0.583
    c: float = -0.594
    xt: float = 1860e6
    xc: float = 1020e6
    sl: float = 78e6
    kf: float = 0.096
    kc_steel: float = 1.25 * 2.0 * 1.32
    kc_cfrp: float = 1.0
    wear_steel: float = 3.6e-16  # k_w / H (m^2/N)
    wear_cfrp: float = 8.1e-16
    contact_width: float = 2.0e-3  # b_c (m)
    joint_length: float = 0.5  # half-length around a junction left to joint-scale models (m)
    block: float = 1e5
    runout: float = 1e9


def worn_section(diameter, h):
    """Area and minimum section modulus of a circular rod carrying a flat of depth h."""
    r = 0.5 * diameter
    h = np.clip(h, 0.0, 0.95 * r)
    y0 = r - h
    th = np.arccos(y0 / r)
    s, c = np.sin(th), np.cos(th)
    area = np.pi * r**2 - r**2 * (th - s * c)
    shift = (2.0 / 3.0) * r**3 * s**3 / area
    inertia = np.pi * r**4 / 4.0 - r**4 / 4.0 * (th - s * c + 2.0 * s**3 * c) - area * shift**2
    return area, inertia / np.maximum(y0 + shift, r - shift)


def rainflow(x):
    """Rainflow cycles (range, mean) of one period of a periodic signal."""
    x = np.roll(np.asarray(x, float), -int(np.argmax(x)))
    x = np.append(x, x[0])
    d = np.diff(x)
    x = x[np.concatenate([[True], d != 0.0])]
    if len(x) < 3:
        return np.zeros((0, 2))
    turn = np.concatenate([[True], np.diff(np.sign(np.diff(x))) != 0.0, [True]])
    stack, cycles = [], []
    for p in x[turn]:
        stack.append(p)
        while len(stack) >= 3:
            inner, outer = abs(stack[-2] - stack[-3]), abs(stack[-1] - stack[-2])
            if inner > outer:
                break
            cycles.append((inner, 0.5 * (stack[-2] + stack[-3])))
            last = stack[-1]
            del stack[-3:]
            stack.append(last)
    return np.array(cycles).reshape(-1, 2)


def swt_life(amplitude, peak, p, modulus=STEEL.modulus):
    """Cycles to failure from the Smith-Watson-Topper relation, Eq. (21)."""
    lhs = np.maximum(peak, 0.0) * np.maximum(amplitude, 0.0) / modulus
    lo, hi = np.zeros_like(lhs), np.full_like(lhs, 15.0)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        two_n = 2.0 * 10.0**mid
        rhs = p.sigma_f**2 / modulus * two_n ** (2.0 * p.b) + p.sigma_f * p.eps_f * two_n ** (p.b + p.c)
        lo, hi = np.where(rhs > lhs, mid, lo), np.where(rhs > lhs, hi, mid)
    return 10.0 ** (0.5 * (lo + hi))


def hashin_life(peak, valley, shear, p):
    """Cycles to failure of the composite from Eq. (22); the most critical mode is used."""
    tension = (np.maximum(peak, 0.0) / p.xt) ** 2 + (shear / p.sl) ** 2
    compression = (np.maximum(-valley, 0.0) / p.xc) ** 2
    index = np.maximum(tension, compression)
    return 10.0 ** np.maximum((1.0 - np.sqrt(index)) / p.kf, 0.0)


def damage_per_stroke(axial, moment, shear, h, diameter, steel, p):
    """Miner damage of one stroke at one location with wear depth h."""
    area, modulus = worn_section(diameter, h)
    sigma = (p.kc_steel if steel else p.kc_cfrp) * (axial / area + moment / modulus)
    cyc = rainflow(sigma)
    if len(cyc) == 0:
        return 0.0
    amp, mean = 0.5 * cyc[:, 0], cyc[:, 1]
    if steel:
        life = swt_life(amp, mean + amp, p)
    else:
        life = hashin_life(mean + amp, mean - amp, 4.0 * np.max(shear) / (3.0 * area), p)
    return float(np.sum(1.0 / life))


def life_at(axial, moment, shear, wear_rate, diameter, steel, p):
    """Cycles to unit damage while the wear depth grows by blocks at a constant rate."""
    limit = 0.45 * diameter
    levels = np.linspace(0.0, limit, 24) if wear_rate > 0 else np.zeros(1)
    rate = np.array([damage_per_stroke(axial, moment, shear, h, diameter, steel, p) for h in levels])
    n = np.arange(0.0, p.runout, p.block)
    h = wear_rate * n
    step = p.block * (np.interp(h, levels, rate) if len(levels) > 1 else rate[0])
    total = np.cumsum(step * np.ones_like(n))
    k = int(np.searchsorted(total, 1.0))
    if k >= len(n):
        return p.runout
    before = total[k - 1] if k else 0.0
    return n[k] + p.block * (1.0 - before) / (total[k] - before)


def section_histories(case, fields=None):
    """Axial force, bending moment, and shear on the grid from displacement fields."""
    from .stencils import SegmentStencil

    f = case if fields is None else fields
    st = SegmentStencil(case["s"], case["junctions"])
    kap = np.stack([case["kappa_h"], case["kappa_r"]], axis=1)[:, None, :]
    m = case["EI"][:, None, None] * (st.apply(f["w"], 2) + kap)
    area = np.pi * case["diameter"] ** 2 / 4.0
    pressure = 960.0 * G * case["tvd"]
    axial = case["EA"][:, None] * st.apply(f["u"], 1) - (pressure * area)[:, None]
    speed = np.abs(np.gradient(np.concatenate([f["u"][:, -1:], f["u"], f["u"][:, :1]], 1), axis=1)[:, 1:-1])
    slide = speed / (case["period"] / f["u"].shape[1])
    return axial, np.linalg.norm(m, axis=2), np.linalg.norm(st.apply(m, 1), axis=2), slide


def assess(case, fields=None, params=FatigueParameters(), depths=None, candidates=48, wear=True):
    """Life along the string.

    Returns the critical depth and life together with a table of indicators at
    ``depths`` when given. Candidate locations are screened with a one-cycle-per-stroke
    estimate; the immediate surroundings of a junction are excluded.
    """
    f = case if fields is None else fields
    axial, moment, shear, slide = section_histories(case, fields)
    fn = np.maximum(f["fn"], 0.0)
    steel = case["steel"] > 0.5
    coef = np.where(steel, params.wear_steel, params.wear_cfrp)
    wear_rate = coef / params.contact_width * (fn * slide).mean(1) * case["period"] * float(wear)
    dia = case["diameter"]

    def screening(h):
        area, z = worn_section(dia, h)
        sigma = axial / area[:, None] + moment / z[:, None]
        half, peak = 0.5 * np.ptp(sigma, axis=1), sigma.max(1)
        kc = params.kc_steel
        return half, 1.0 / np.where(steel, swt_life(kc * half, kc * peak, params),
                                    hashin_life(peak, sigma.min(1), 0.0, params))

    amp, rate = screening(np.zeros_like(dia))
    marks = np.concatenate([[0.0], np.logspace(6, np.log10(params.runout), 13)])
    estimate, total = np.full_like(dia, params.runout), np.zeros_like(dia)
    for lo, hi in zip(marks[:-1], marks[1:]):
        nxt = screening(np.minimum(wear_rate * hi, 0.45 * dia))[1]
        gain = 0.5 * (rate + nxt) * (hi - lo)
        crossing = (total < 1.0) & (total + gain >= 1.0)
        estimate[crossing] = (lo + (1.0 - total) / np.maximum(gain, 1e-30) * (hi - lo))[crossing]
        total, rate = total + gain, nxt
    for sj in case["junctions"]:
        estimate[np.abs(case["s"] - sj) < params.joint_length] = np.inf

    def life(i):
        return life_at(axial[i], moment[i], shear[i], wear_rate[i], dia[i], steel[i], params)

    pick = np.argsort(estimate)[:candidates]
    lives = np.array([life(i) for i in pick])
    k = pick[int(np.argmin(lives))]
    out = {"depth": float(case["s"][k]), "life": float(lives.min()), "damage": 1.0 / float(lives.min())}
    if depths is not None:
        rows = []
        for d in depths:
            i = int(np.argmin(np.abs(case["s"] - d)))
            rows.append({"depth": float(d), "fn_peak": float(fn[i].max()), "amplitude_MPa": float(amp[i] / 1e6),
                         "wear_mm_per_1e6": float(wear_rate[i] * 1e9), "life_1e6": life(i) / 1e6})
        out["table"] = rows
    return out
