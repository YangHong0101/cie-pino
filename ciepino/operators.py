"""Batched derivatives used by the network head, the losses, and the metrics."""

import math

import torch


def gather(f, index):
    """Select nodes per sample: f (B, ns, ...), index (B, ...) -> (B, *index, ...)."""
    b = torch.arange(f.shape[0], device=f.device).view(-1, *[1] * (index.dim() - 1))
    return f[b, index]


def stencil(f, index, weights):
    """Weighted sum of selected nodes over the last axis of ``index``."""
    v = gather(f, index)
    w = weights.view(*weights.shape, *[1] * (v.dim() - weights.dim()))
    return (w * v).sum(index.dim() - 1)


def ds(f, batch, order):
    """Depth derivative on the grid with junction-aware stencils."""
    return stencil(f, batch["index"], batch[f"d{order}"])


def at_junction(f, batch, side, order):
    """One-sided ('l', 'r') or centred ('i') derivative at every junction (B, J, ...)."""
    return stencil(f, batch[f"{side}i"], batch[f"{side}w{order}"])


def dt(f, period, order=1):
    """Spectral derivative along the periodic time axis (axis 2)."""
    nt = f.shape[2]
    k = torch.arange(nt // 2 + 1, device=f.device, dtype=torch.float32)
    if order % 2 and nt % 2 == 0:
        k[-1] = 0.0
    omega = 2.0 * math.pi * k / period.view(-1, 1)
    omega = omega.view(omega.shape[0], 1, -1, *[1] * (f.dim() - 3))
    return torch.fft.irfft(torch.fft.rfft(f, dim=2) * (1j * omega) ** order, n=nt, dim=2)


def expand(v, dims):
    return v.view(*v.shape, *[1] * dims)


def curvature(batch):
    return torch.stack([batch["kappa_h"], batch["kappa_r"]], -1)[:, :, None, :]


def moment(w, batch):
    """Bending moment EI (w'' + kappa n)."""
    return expand(batch["EI"], 2) * (ds(w, batch, 2) + curvature(batch))


def axial_force(u, batch):
    return expand(batch["EA"], 1) * ds(u, batch, 1)
