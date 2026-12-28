import numpy as np
import pytest
import torch

from ciepino.dataset import Normalizer, to_batch
from ciepino.losses import LAMBDA_G, GradientBalancer, all_losses, fischer_burmeister
from ciepino.model import CIEPINO
from ciepino.operators import at_junction
from ciepino.rodstring import hybrid
from ciepino.stencils import SegmentStencil
from ciepino.surface import Operation, polished_rod
from ciepino.trajectory import baseline_trajectory


def synthetic_case(ns=1024, nt=16, transition=None):
    string, traj, op = hybrid(transition=transition), baseline_trajectory(), Operation()
    s, t = np.linspace(0.0, string.length, ns), np.arange(nt) * op.period / nt
    wave = np.cos(2.0 * np.pi * t / op.period)
    case = {
        "s": s, "t": t, "u": 1e-3 * s[:, None] + polished_rod(t, op), "fn": 20.0 + 5.0 * wave * np.ones((ns, 1)),
        "w": np.stack([0.01 * np.sin(s / 50.0)[:, None] * wave, 0.01 * np.cos(s / 70.0)[:, None] * wave], -1),
        "xi0": np.zeros((ns, nt)), "Upr": polished_rod(t, op), "Fp": -1e4 * (1.0 + wave),
        "period": op.period, "length": string.length, "mu": op.friction, "ca": 0.5, "cl": 20.0,
        "junctions": string.junctions, "chi": string.chi(), "ell": string.ell(),
        "EA_ratio": np.array([a.EA / b.EA for a, b in zip(string.segments[:-1], string.segments[1:])]),
    }
    for k in ("kappa", "tau", "alpha", "kappa_h", "kappa_r", "tvd"):
        case[k] = traj.at(k, s)
    for k in ("EI", "EA", "rhoA", "rc", "qe", "diameter", "steel"):
        case[k] = string.profile(k, s)
    return case


def test_stencil_handles_a_kink():
    s = np.linspace(0.0, 10.0, 401)
    x = np.maximum(s - 4.03, 0.0)
    f = np.sin(s) + 0.5 * x**2
    exact = -np.sin(s) + (s > 4.03)
    split = SegmentStencil(s, [4.03]).apply(f, 2)
    plain = SegmentStencil(s).apply(f, 2)
    assert np.abs(split - exact).max() < 1e-6
    assert np.abs(plain - exact).max() > 0.1


@pytest.mark.parametrize("transition", [None, (30.0, 0.0222)])
def test_moment_continuity_for_random_weights(transition):
    case = synthetic_case(transition=transition)
    batch = to_batch([case], Normalizer.fit([case]), max_junctions=len(case["junctions"]))
    batch = {k: v.double() if v.is_floating_point() else v for k, v in batch.items()}
    torch.manual_seed(3)
    out = CIEPINO(width=8, layers=2).double()(batch)
    curvature = at_junction(out["w_smooth"], batch, "i", 2)[:, 0]
    kappa = batch["kj"][:, 0][:, None]
    below = batch["chi"][0, 0] * (curvature + out["amplitude"][:, 0] + kappa)
    assert out["amplitude"].abs().max() > 1e-4
    assert torch.allclose(curvature + kappa, below, rtol=1e-9)
    assert out["moment_jump"].abs().max() < 1e-12


def test_fischer_burmeister_zero_set():
    gap = torch.tensor([0.01, 0.0, 0.01, -0.001])
    fn = torch.tensor([0.0, 80.0, 80.0, 0.0])
    phi = fischer_burmeister(gap, fn)
    assert phi[:2].abs().max() < 1e-6
    assert phi[2] > LAMBDA_G and phi[3] < -1e-3


@pytest.mark.parametrize("contact", ["fischer_burmeister", "penalty"])
def test_losses_are_differentiable(contact):
    case = synthetic_case()
    batch = to_batch([case, case], Normalizer.fit([case]))
    model = CIEPINO(width=8, layers=2)
    losses = all_losses(model(batch), batch, {"physics": True, "contact": contact})
    balancer = GradientBalancer(losses)
    balancer.update(losses, model.parameters())
    balancer.combine(losses).backward()
    assert all(np.isfinite(w) and w > 0 for w in balancer.weights.values())
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


def test_full_model_size():
    n = sum(p.numel() for p in CIEPINO(width=40, layers=5).parameters())
    assert 3.0e6 < n < 3.3e6
