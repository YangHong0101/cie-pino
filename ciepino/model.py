"""Curvature-conditioned spectral operator with a moment-exact enrichment head."""

import torch
from torch import nn
from torch.nn import functional as F

from .dataset import CHANNELS
from .operators import at_junction, expand

U_SCALE, W_SCALE, FN_SCALE, STRAIN_SCALE = 1.0, 0.02, 100.0, 1e-3


class SpectralConv(nn.Module):
    """Truncated Fourier multiplier on the leading modes in s and t."""

    def __init__(self, width, modes_s, modes_t):
        super().__init__()
        self.ms, self.mt = modes_s, modes_t
        self.weight = nn.Parameter(torch.randn(2, width, width, modes_s, modes_t, 2) / width**2)

    def forward(self, v, gain=None):
        ns, nt = v.shape[-2:]
        ms, mt = self.ms, min(self.mt, nt // 2 + 1)
        vh = torch.fft.rfft2(v)
        r = torch.view_as_complex(self.weight)[..., :mt]
        out = torch.zeros_like(vh)
        out[:, :, :ms, :mt] = torch.einsum("bixy,oixy->boxy", vh[:, :, :ms, :mt], r[0])
        out[:, :, -ms:, :mt] = torch.einsum("bixy,oixy->boxy", vh[:, :, -ms:, :mt], r[1])
        if gain is not None:
            out = out * gain[:, :, None, None]
        return torch.fft.irfft2(out, s=(ns, nt))


class CIEPINO(nn.Module):
    """Maps the inputs of Eq. (9) to u, w, and f_n.

    With ``enrichment`` and ``conditioning`` switched off the network reduces to a
    standard Fourier neural operator with the same output scaling.
    """

    def __init__(self, width=40, layers=5, modes_s=12, modes_t=8, enrichment=True,
                 conditioning=True, use_xi0=True, embed=32, padding=32):
        super().__init__()
        self.enrichment, self.conditioning, self.use_xi0 = enrichment, conditioning, use_xi0
        self.padding = padding
        n_in = len(CHANNELS) + 1
        self.lift = nn.Sequential(nn.Conv2d(n_in, 2 * width, 1), nn.GELU(), nn.Conv2d(2 * width, width, 1))
        self.spectral = nn.ModuleList(SpectralConv(width, modes_s, modes_t) for _ in range(layers))
        self.local = nn.ModuleList(nn.Conv2d(width, width, 1) for _ in range(layers))
        if conditioning:
            self.embedding = nn.Sequential(nn.Linear(2 * 64, 64), nn.GELU(), nn.Linear(64, embed))
            self.gamma = nn.ModuleList(nn.Linear(embed, width) for _ in range(layers))
            self.beta = nn.ModuleList(nn.Linear(embed, width) for _ in range(layers))
        self.displacement = nn.Sequential(nn.Conv2d(width, 2 * width, 1), nn.GELU(), nn.Conv2d(2 * width, 3, 1))
        self.contact = nn.Sequential(nn.Conv2d(width, 2 * width, 1), nn.GELU(), nn.Conv2d(2 * width, 1, 1))
        nn.init.constant_(self.contact[-1].bias, -3.0)
        if enrichment:
            self.strain_jump = nn.Linear(width, 1)

    def features(self, batch):
        x = batch["x"]
        if not self.use_xi0:
            keep = torch.ones(x.shape[-1], device=x.device)
            keep[CHANNELS.index("xi0")] = 0.0
            x = x * keep
        depth = (batch["s"] / batch["length"][:, None])[:, :, None, None].expand(*x.shape[:3], 1)
        v = self.lift(torch.cat([x, depth], -1).permute(0, 3, 1, 2))
        v = F.pad(v, (0, 0, 0, self.padding))
        if self.conditioning:
            profile = F.adaptive_avg_pool1d(x[:, :, 0, :2].transpose(1, 2), 64)
            code = self.embedding(profile.flatten(1))
        for i, (spec, local) in enumerate(zip(self.spectral, self.local)):
            if self.conditioning:
                y = spec(v, 1.0 + self.gamma[i](code)) + self.beta[i](code)[:, :, None, None]
            else:
                y = spec(v)
            v = F.gelu(local(v) + y)
        return v[:, :, : x.shape[1]]

    def forward(self, batch):
        v = self.features(batch)
        out = self.displacement(v).permute(0, 2, 3, 1)
        s, length = batch["s"], batch["length"][:, None]
        edge = torch.tanh(s / 5.0) * torch.tanh((length - s) / 5.0)
        # The end displacements of Eq. (6) are built into the output.
        u = batch["Upr"][:, None, :] + (s / length)[:, :, None] * U_SCALE * out[..., 0]
        w = W_SCALE * edge[:, :, None, None] * out[..., 1:]
        res = {"fn": FN_SCALE * F.softplus(self.contact(v)[:, 0])}
        if self.enrichment:
            u, w = self._enrich(u, w, v, batch, res)
        res.update(u=u, w=w)
        return res

    def _enrich(self, u, w, v, batch, res):
        """Add the enrichment of Eq. (11) at every junction, from top to bottom.

        The amplitude follows from the curvature on the upper side of the junction,
        so the bending moment is continuous for any network weights.
        """
        x = (batch["s"][:, None, :] - batch["sj"][:, :, None]).clamp(min=0.0)
        z = (x / batch["ell"][:, :, None]) ** 2
        psi = 0.5 * x**2 * torch.exp(-z)
        slope = STRAIN_SCALE * self.strain_jump(at_junction(v.permute(0, 2, 3, 1), batch, "i", 0))[..., 0]
        ramp = x * torch.exp(-z)
        u = u + torch.einsum("bjs,bjt->bst", ramp, slope * batch["mask"][:, :, None])
        upper = at_junction(w, batch, "i", 2)
        kappa = batch["kj"][:, :, None, :]
        amplitudes, jumps = [], []
        for j in range(x.shape[1]):
            curv = upper[:, j]
            for i, q in enumerate(amplitudes):
                zi = ((batch["sj"][:, j] - batch["sj"][:, i]) / batch["ell"][:, i]) ** 2
                curv = curv + expand(torch.exp(-zi) * (1.0 - 5.0 * zi + 2.0 * zi**2), 2) * q
            chi, mask = expand(batch["chi"][:, j], 2), expand(batch["mask"][:, j], 2)
            q = mask * (1.0 / chi - 1.0) * (curv + kappa[:, j])
            jumps.append(mask * (chi * (curv + q + kappa[:, j]) - (curv + kappa[:, j])))
            amplitudes.append(q)
        q = torch.stack(amplitudes, 1)
        res.update(w_smooth=w, amplitude=q, moment_jump=torch.stack(jumps, 1))
        return u, w + torch.einsum("bjs,bjtc->bstc", psi, q)


def build_model(cfg):
    return CIEPINO(**cfg)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())
