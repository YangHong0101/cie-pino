"""Split conformal life intervals and failure probability."""

import numpy as np


def quantile(damage_true, damage_pred, zeta=0.1):
    """Adjusted quantile of the absolute log residuals, Eq. (24)."""
    score = np.sort(np.abs(np.log(damage_true) - np.log(damage_pred)))
    n = len(score)
    k = int(np.ceil((n + 1) * (1.0 - zeta)))
    return np.inf if k > n else float(score[k - 1])


def life_interval(life, q):
    return life * np.exp(-q), life * np.exp(q)


def coverage(damage_true, damage_pred, q):
    return float(np.mean(np.abs(np.log(damage_true) - np.log(damage_pred)) <= q))


def failure_probability(life_pred, design_life, residuals):
    """P(life < design life) from signed residuals log D - log D_hat.

    The residuals are smoothed with a Gaussian kernel of Silverman bandwidth.
    """
    from scipy.stats import norm

    r = np.asarray(residuals, float)
    n = len(r)
    iqr = np.subtract(*np.percentile(r, [75, 25])) / 1.34
    spread = min(r.std(ddof=1), iqr) if iqr > 0 else r.std(ddof=1)
    width = max(0.9 * spread * n ** (-0.2), 1e-12)
    margin = np.log(life_pred / design_life)
    return float(np.mean(norm.sf((margin - r) / width)))


def bootstrap_range(life_pred, design_life, residuals, draws=2000, level=0.95, seed=0):
    rng = np.random.default_rng(seed)
    r = np.asarray(residuals, float)
    p = [failure_probability(life_pred, design_life, rng.choice(r, len(r))) for _ in range(draws)]
    tail = 50.0 * (1.0 - level)
    return tuple(np.percentile(p, [tail, 100.0 - tail]))
