"""Finite-difference stencils that never straddle a junction."""

import numpy as np

WIDTH = 8


def fornberg(x0, x, order):
    """Weights of the derivative of given order at x0 from nodes x (Fornberg, 1988)."""
    n = len(x)
    c = np.zeros((n, order + 1))
    c[0, 0] = 1.0
    c1, c4 = 1.0, x[0] - x0
    for i in range(1, n):
        mn = min(i, order)
        c2, c5, c4 = 1.0, c4, x[i] - x0
        for j in range(i):
            c3 = x[i] - x[j]
            c2 *= c3
            if j == i - 1:
                for k in range(mn, 0, -1):
                    c[i, k] = c1 * (k * c[i - 1, k - 1] - c5 * c[i - 1, k]) / c2
                c[i, 0] = -c1 * c5 * c[i - 1, 0] / c2
            for k in range(mn, 0, -1):
                c[j, k] = (c4 * c[j, k] - k * c[j, k - 1]) / c3
            c[j, 0] = c4 * c[j, 0] / c3
        c1 = c2
    return c[:, order]


def _table(order):
    nodes = np.arange(WIDTH, dtype=float)
    tab = np.stack([fornberg(float(i), nodes, order) for i in range(WIDTH)])
    tab[3] = np.append(fornberg(3.0, nodes[:-1], order), 0.0)
    return tab


TABLES = {1: _table(1), 2: _table(2)}


class SegmentStencil:
    """Sixth-order differences on a uniform grid split at the junctions.

    Interior nodes use the central seven-point stencil. Within three cells of a
    junction or an end the window slides so that it stays inside one segment.
    """

    def __init__(self, s, junctions=()):
        self.s, self.ds = np.asarray(s, float), float(s[1] - s[0])
        n = len(s)
        cut = [0] + [int(np.searchsorted(s, j, side="right")) for j in junctions] + [n]
        start = np.empty(n, dtype=int)
        for a, b in zip(cut[:-1], cut[1:]):
            if b - a < WIDTH:
                raise ValueError("each rod segment needs at least eight grid points")
            start[a:b] = np.clip(np.arange(a, b) - 3, a, b - WIDTH)
        self.index = start[:, None] + np.arange(WIDTH)
        self.offset = np.arange(n) - start
        self.cut = cut

    def weights(self, order):
        return TABLES[order][self.offset] / self.ds**order

    def apply(self, f, order):
        """Derivative along the first axis of a NumPy array."""
        return np.einsum("ij,ij...->i...", self.weights(order), f[self.index])

    def point(self, x0, order, side="both", width=3):
        """Node indices and weights for a derivative at an arbitrary depth ``x0``.

        One-sided evaluations use ``width`` nodes; low order limits noise in the
        extrapolation to the junction.
        """
        k = int(np.searchsorted(self.s, x0, side="right"))
        if side == "left":
            i0 = k - width
        elif side == "right":
            i0 = k
        else:
            width = WIDTH
            i0 = min(max(k - WIDTH // 2, 0), len(self.s) - WIDTH)
        idx = np.arange(i0, i0 + width)
        w = fornberg((x0 - self.s[i0]) / self.ds, np.arange(width, dtype=float), order)
        return idx, w / self.ds**order
