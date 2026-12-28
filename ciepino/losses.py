"""Physics, interface, contact, and data losses with gradient-norm balancing."""

import torch

from .operators import at_junction, axial_force, curvature, ds, dt, expand, moment

V_EPS, DELTA, LAMBDA_G, EPS_FB = 1e-3, 1e-8, 1e-4, 1e-6
Q_REF, M_REF, N_REF, GAP_REF = 20.0, 10.0, 1e4, 1e-3


def fischer_burmeister(gap, fn):
    """Smoothed complementarity function of Eq. (12)."""
    f = LAMBDA_G * fn
    return gap + f - torch.sqrt(gap**2 + f**2 + EPS_FB**2)


def residuals(pred, batch):
    """Residuals of Eq. (3) and Eq. (4) divided by a reference line load."""
    u, w, fn, period = pred["u"], pred["w"], pred["fn"], batch["period"]
    force, bend = axial_force(u, batch), moment(w, batch)
    ut, wt = dt(u, period), dt(w, period)
    rho, qe = expand(batch["rhoA"], 1), expand(batch["qe"], 1)
    alpha, mu = expand(batch["alpha"], 1), expand(batch["mu"], 2)
    r = torch.sqrt((w**2).sum(-1) + 1e-12)
    normal = w / r[..., None]
    hoop = wt - (wt * normal).sum(-1, keepdim=True) * normal
    speed = torch.sqrt(ut**2 + (hoop**2).sum(-1) + 1e-16)
    traction = mu * fn * torch.tanh(speed / V_EPS) / (speed + DELTA)
    axial = (rho * dt(u, period, 2) - ds(force, batch, 1) + expand(batch["ca"], 2) * rho * ut
             + traction * ut - qe * torch.cos(alpha))
    kap = curvature(batch)
    gravity = torch.stack([-qe * torch.sin(alpha), torch.zeros_like(qe)], -1)
    lateral = (rho[..., None] * dt(w, period, 2) + ds(bend, batch, 2)
               - ds(force[..., None] * ds(w, batch, 1), batch, 1) + expand(batch["cl"], 3) * wt
               - force[..., None] * kap - gravity + fn[..., None] * normal + traction[..., None] * hoop)
    return axial / Q_REF, lateral / Q_REF, force, bend


def physics_loss(pred, batch, cache):
    axial, lateral, force, bend = residuals(pred, batch)
    cache.update(force=force, bend=bend)
    ends = (((force[:, -1] + batch["Fp"]) / N_REF) ** 2).mean() + ((bend[:, [0, -1]] / M_REF) ** 2).mean()
    return (axial**2).mean() + (lateral**2).sum(-1).mean() + ends


def interface_jumps(pred, batch, force=None, bend=None):
    """Scaled jumps of the six conditions of Eq. (5), each of shape (B, J, nt, ...)."""
    u, w = pred["u"], pred["w"]
    force = axial_force(u, batch) if force is None else force
    bend = moment(w, batch) if bend is None else bend
    shear = ds(bend, batch, 1) - force[..., None] * ds(w, batch, 1)

    def jump(f, order=0):
        return at_junction(f, batch, "r", order) - at_junction(f, batch, "l", order)

    turning = jump(bend)
    if "moment_jump" in pred:
        ei = expand(at_junction(batch["EI"], batch, "l", 0), 2)
        turning = ei * pred["moment_jump"]
    return [jump(u)[..., None], jump(w) / 0.02, jump(w, 1) / 0.004, jump(force)[..., None] / N_REF,
            turning / M_REF, jump(shear) / M_REF]


def interface_loss(pred, batch, cache):
    mask = batch["mask"][:, :, None, None]
    return sum((mask * j**2).sum(-1).sum(1).mean()
               for j in interface_jumps(pred, batch, cache.get("force"), cache.get("bend")))


def contact_loss(pred, batch, kind="fischer_burmeister"):
    gap = expand(batch["rc"], 1) - torch.sqrt((pred["w"] ** 2).sum(-1) + 1e-12)
    if kind == "fischer_burmeister":
        phi = fischer_burmeister(gap, pred["fn"])
    elif kind == "penalty":
        phi = torch.clamp(-gap, min=0.0)
    else:
        raise ValueError(f"unknown contact loss: {kind}")
    return ((phi / GAP_REF) ** 2).mean()


def data_loss(pred, batch):
    """Relative squared error of Eq. (17), averaged over the batch."""
    total = 0.0
    for k in ("u", "w", "fn"):
        diff, ref = (pred[k] - batch[k]).flatten(1), batch[k].flatten(1)
        total = total + ((diff**2).sum(1) / (ref**2).sum(1)).mean()
    return total


def all_losses(pred, batch, cfg):
    losses = {"data": data_loss(pred, batch)}
    if cfg["physics"]:
        cache = {}
        losses["pde"] = physics_loss(pred, batch, cache)
        losses["interface"] = interface_loss(pred, batch, cache)
        losses["contact"] = contact_loss(pred, batch, cfg["contact"])
    return losses


class GradientBalancer:
    """Moving-average loss weights from gradient norms, Eq. (18)."""

    def __init__(self, names, rate=0.9):
        self.rate, self.weights = rate, {k: 1.0 for k in names}

    def update(self, losses, parameters):
        parameters = [p for p in parameters if p.requires_grad]
        norms = {}
        for k, v in losses.items():
            grads = torch.autograd.grad(v, parameters, retain_graph=True, allow_unused=True)
            norms[k] = float(torch.sqrt(sum((g.abs() ** 2).sum() for g in grads if g is not None)))
        total = sum(norms.values())
        for k, n in norms.items():
            self.weights[k] = self.rate * self.weights[k] + (1.0 - self.rate) * total / max(n, 1e-12)

    def combine(self, losses):
        return sum(self.weights[k] * v for k, v in losses.items())
