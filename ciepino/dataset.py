"""Case sampling, storage, and batching."""

from pathlib import Path

import numpy as np
from scipy.stats import qmc

from .rodstring import hybrid
from .simulate import simulate, to_grid
from .stencils import WIDTH, SegmentStencil
from .surface import Operation
from .trajectory import from_dls_profile

RANGES = {  # Section 4.1
    "depth": (1600.0, 2600.0), "sinker": (250.0, 750.0), "d_cfrp": (0.0147, 0.0225),
    "stroke": (3.0, 6.0), "spm": (2.5, 7.0), "pump_bore": (0.0381, 0.0572),
    "friction": (0.12, 0.32), "dls": (1.0, 9.5),
}
STEEL_DIAMETERS = (0.0222, 0.0254)
CHI_MIN, CHI_MAX_ID, DLS_MAX_ID = 2.5, 12.0, 8.5
N_ID, N_OOD = 15, 4
CHANNELS = ("kappa", "tau", "alpha", "EI", "EA", "rhoA", "rc", "mu", "xi0", "Upr", "Fp")
SPLITS = ("train", "val", "cal", "test_id", "test_ood")


def trajectory_shape(index):
    """Relative build-section geometry of trajectory ``index`` (deterministic)."""
    rng = np.random.default_rng(1000 + index)
    return {"ramp": rng.uniform(60.0, 160.0), "hold": rng.uniform(10.0, 50.0), "fall": rng.uniform(30.0, 80.0),
            "tangent": rng.uniform(0.3, 1.2), "turn": rng.uniform(-15.0, 15.0), "inc0": rng.uniform(0.5, 4.0)}


def make_trajectory(index, depth, junction, dls):
    """Trajectory shape scaled so that the dogleg severity at the junction is ``dls``."""
    g = trajectory_shape(index)
    knots = [0.0, junction - g["ramp"], junction, junction + g["hold"], junction + g["hold"] + g["fall"], depth]
    rate = [0.0, 0.0, dls, dls, min(g["tangent"], dls), min(g["tangent"], dls)]
    return from_dls_profile(depth, knots, rate, turn=g["turn"], inc0=g["inc0"])


def sample_cases(n, ood, seed):
    """Latin hypercube sample subject to the stiffness-ratio and curvature limits."""
    keys = list(RANGES)
    lo, hi = np.array([RANGES[k] for k in keys]).T
    rng, cases, round_ = np.random.default_rng(seed), [], 0
    while len(cases) < n:
        cube = qmc.LatinHypercube(len(keys) + 1, seed=seed + 7919 * round_).random(max(2 * n, 16))
        for row in cube:
            c = dict(zip(keys, lo + row[:-1] * (hi - lo)))
            c["d_steel"] = STEEL_DIAMETERS[int(row[-1] * 2)]
            chi = hybrid(c["depth"], c["depth"] - c["sinker"], c["d_cfrp"], c["d_steel"]).chi()[0]
            if chi < CHI_MIN or (not ood and (chi > CHI_MAX_ID or c["dls"] > DLS_MAX_ID)):
                continue
            c["trajectory"] = int(N_ID + rng.integers(N_OOD) if ood else rng.integers(N_ID))
            cases.append({k: (v if isinstance(v, int) else float(v)) for k, v in c.items()})
        round_ += 1
    return cases[:n]


def build_case(c, ns, nt, size=0.5):
    """Solve one sampled case; returns None when no valid periodic stroke exists."""
    junction = c["depth"] - c["sinker"]
    string = hybrid(c["depth"], junction, c["d_cfrp"], c["d_steel"])
    traj = make_trajectory(c["trajectory"], c["depth"], junction, c["dls"])
    op = Operation(stroke=c["stroke"], spm=c["spm"], pump_bore=c["pump_bore"], friction=c["friction"])
    sol = simulate(string, traj, op, size=size)
    if not sol["converged"] or sol["floating"]:
        return None
    return to_grid(sol, string, traj, op, ns, nt)


def save_case(path, case):
    np.savez_compressed(path, **{k: np.asarray(v, np.float32 if np.asarray(v).ndim > 1 else np.float64)
                                 for k, v in case.items()})


def load_case(path):
    with np.load(path) as z:
        return {k: (float(z[k]) if z[k].ndim == 0 else z[k].astype(np.float64)) for k in z.files}


def load_split(root, split):
    files = sorted(Path(root, split).glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"no cases found in {Path(root, split)}")
    return [load_case(f) for f in files]


def input_channels(case):
    """Stack the eleven input functions of Eq. (9) as (ns, nt, 11)."""
    shape = case["xi0"].shape
    out = np.empty(shape + (len(CHANNELS),))
    for i, name in enumerate(CHANNELS):
        v = case[name]
        if name in ("Upr", "Fp"):
            v = v[None, :]
        elif name != "xi0" and np.ndim(v) == 1:
            v = v[:, None]
        out[..., i] = v
    return out


class Normalizer:
    """Channel-wise standardisation fitted on the training split."""

    def __init__(self, mean, std):
        self.mean, self.std = np.asarray(mean, float), np.asarray(std, float)

    @classmethod
    def fit(cls, cases):
        x = np.concatenate([input_channels(c).reshape(-1, len(CHANNELS)) for c in cases])
        return cls(x.mean(0), np.maximum(x.std(0), 1e-12))

    def __call__(self, x):
        return (x - self.mean) / self.std


def to_batch(cases, norm, max_junctions=1):
    """Collate cases into a dictionary of tensors, including stencils and junction data."""
    import torch

    f32 = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32)
    long = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.long)
    b = {"x": f32([norm(input_channels(c)) for c in cases])}
    for k in ("u", "w", "fn"):
        b[k] = f32([c[k] for c in cases])
    for k in ("kappa_h", "kappa_r", "alpha", "EI", "EA", "rhoA", "rc", "qe", "s", "Upr", "Fp"):
        b[k] = f32([c[k] for c in cases])
    for k in ("mu", "period", "length", "ca", "cl"):
        b[k] = f32([c[k] for c in cases])
    st = [SegmentStencil(c["s"], c["junctions"]) for c in cases]
    b["index"] = long([s.index for s in st])
    b["d1"], b["d2"] = f32([s.weights(1) for s in st]), f32([s.weights(2) for s in st])
    rows = {k: [] for k in ("sj", "chi", "ell", "ea", "mask", "kj", "ii", "iw0", "iw1", "iw2",
                            "li", "lw0", "lw1", "ri", "rw0", "rw1")}
    for c, s in zip(cases, st):
        jn = c["junctions"]
        acc = {k: [] for k in rows}
        for j in range(max_junctions):
            real = j < len(jn)
            q = min(j, len(jn) - 1)
            sj = float(jn[q])
            acc["sj"].append(sj)
            acc["chi"].append(c["chi"][q])
            acc["ell"].append(c["ell"][q])
            acc["ea"].append(c["EA_ratio"][q])
            acc["mask"].append(float(real))
            acc["kj"].append([np.interp(sj, c["s"], c["kappa_h"]), np.interp(sj, c["s"], c["kappa_r"])])
            for tag, side in (("i", "both"), ("l", "left"), ("r", "right")):
                for order in range(3 if tag == "i" else 2):
                    idx, w = s.point(sj, order, side)
                    acc[f"{tag}w{order}"].append(w)
                acc[f"{tag}i"].append(idx)
        for k in rows:
            rows[k].append(acc[k])
    for k, v in rows.items():
        b[k] = long(v) if k in ("ii", "li", "ri") else f32(v)
    assert b["ii"].shape[-1] == WIDTH
    return b
