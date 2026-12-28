"""Accuracy measures of Section 4.1."""

import torch

from .losses import M_REF, interface_jumps
from .operators import at_junction, axial_force, moment


def relative_l2(pred, ref):
    return torch.linalg.vector_norm((pred - ref).flatten(1), dim=1) / torch.linalg.vector_norm(ref.flatten(1), dim=1)


def interface_error(pred, batch):
    """RMS jumps of moment and shear at the junctions over the RMS junction moment.

    The shear jump is multiplied by the characteristic length to make it a moment.
    """
    turning, shear = [M_REF * j for j in interface_jumps(pred, batch)[-2:]]
    ell, mask = batch["ell"][:, :, None, None], batch["mask"][:, :, None, None]
    ref = at_junction(moment(batch["w"], batch), batch, "l", 0)
    rms = lambda f: torch.sqrt((mask * f**2).sum(-1).sum(1).mean(1))
    return rms(turning) / rms(ref), rms(shear * ell) / rms(ref)


def local_moment_error(pred, batch, span=3.0):
    """Relative L2 error of the moment within ``span`` characteristic lengths."""
    d = (batch["s"][:, None, :] - batch["sj"][:, :, None]).abs() / batch["ell"][:, :, None]
    near = ((d <= span).float() * batch["mask"][:, :, None]).amax(1)[:, :, None, None]
    return relative_l2(near * moment(pred["w"], batch), near * moment(batch["w"], batch))


def onset_depth(fields, batch, tol=0.02):
    """Depth where |w| first reaches the clearance under compression in the downstroke.

    Returns NaN when the condition is never met.
    """
    force = axial_force(fields["u"], batch)
    r = torch.sqrt((fields["w"] ** 2).sum(-1))
    half = r.shape[2] // 2
    hit = ((r >= (1.0 - tol) * batch["rc"][:, :, None]) & (force < 0.0))[:, :, half:]
    out = torch.full((r.shape[0],), float("nan"))
    for b in range(r.shape[0]):
        times = torch.nonzero(hit[b].any(0))
        if len(times):
            k = int(times[0])
            load = torch.where(hit[b, :, k], -force[b, :, half + k], torch.tensor(-1.0))
            out[b] = batch["s"][b, int(load.argmax())]
    return out


@torch.no_grad()
def evaluate(pred, batch):
    """Per-case metrics."""
    turning, shear = interface_error(pred, batch)
    return {
        "u_l2": relative_l2(pred["u"], batch["u"]),
        "w_l2": relative_l2(pred["w"], batch["w"]),
        "fn_mae": (pred["fn"] - batch["fn"]).abs().flatten(1).mean(1),
        "moment_jump": turning,
        "shear_jump": shear,
        "moment_local": local_moment_error(pred, batch),
        "onset_error": (onset_depth(pred, batch) - onset_depth(batch, batch)).abs(),
    }
