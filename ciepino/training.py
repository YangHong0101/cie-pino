"""Training loop, checkpoints, and prediction."""

import json
import time
from pathlib import Path

import numpy as np
import torch

from .dataset import Normalizer, to_batch
from .losses import GradientBalancer, all_losses
from .metrics import evaluate
from .model import build_model, count_parameters


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def to_device(batch, dev):
    return {k: v.to(dev, non_blocking=True) for k, v in batch.items()}


@torch.no_grad()
def score(model, cases, norm, batch_size, dev):
    """Per-case metrics over a list of cases."""
    model.eval()
    parts = []
    for i in range(0, len(cases), batch_size):
        batch = to_device(to_batch(cases[i:i + batch_size], norm), dev)
        parts.append(evaluate(model(batch), batch))
    return {k: torch.cat([p[k].cpu() for p in parts]).numpy() for k in parts[0]}


@torch.no_grad()
def predict(model, case, norm, dev, max_junctions=1):
    """Fields of one case as NumPy arrays."""
    model.eval()
    out = model(to_device(to_batch([case], norm, max_junctions), dev))
    return {k: out[k][0].cpu().numpy().astype(np.float64) for k in ("u", "w", "fn")}


def train(cfg, train_cases, val_cases, out_dir):
    tc, lc = cfg["train"], cfg["loss"]
    torch.manual_seed(tc["seed"])
    rng = np.random.default_rng(tc["seed"])
    dev, out_dir = device(), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    norm = Normalizer.fit(train_cases)
    model = build_model(cfg["model"]).to(dev)
    print(f"parameters: {count_parameters(model) / 1e6:.3f} M, device: {dev}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    batches = int(np.ceil(len(train_cases) / tc["batch_size"]))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, tc["epochs"] * batches, eta_min=tc["lr_min"])
    names = ["data"] + (["pde", "interface", "contact"] if lc["physics"] else [])
    balancer, step, best, log = GradientBalancer(names, lc["balance_rate"]), 0, np.inf, []
    for epoch in range(tc["epochs"]):
        model.train()
        order, start, sums = rng.permutation(len(train_cases)), time.time(), dict.fromkeys(names, 0.0)
        for i in range(0, len(order), tc["batch_size"]):
            batch = to_device(to_batch([train_cases[k] for k in order[i:i + tc["batch_size"]]], norm), dev)
            losses = all_losses(model(batch), batch, lc)
            if lc["balance"] and step % lc["balance_every"] == 0:
                balancer.update(losses, model.parameters())
            opt.zero_grad(set_to_none=True)
            balancer.combine(losses).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
            opt.step()
            sched.step()
            step += 1
            for k in names:
                sums[k] += float(losses[k].detach()) / batches
        val = {k: float(np.nanmean(v)) if np.isfinite(v).any() else None
               for k, v in score(model, val_cases, norm, tc["batch_size"], dev).items()}
        log.append({"epoch": epoch, "train": sums, "val": val, "weights": dict(balancer.weights)})
        if val["w_l2"] < best:
            best = val["w_l2"]
            torch.save({"config": cfg, "model": model.state_dict(), "mean": norm.mean.tolist(),
                        "std": norm.std.tolist(), "epoch": epoch}, out_dir / "best.pt")
        text = " ".join(f"{k}={v:.3e}" for k, v in sums.items())
        print(f"epoch {epoch:4d} {text} | val u={val['u_l2']:.3f} w={val['w_l2']:.3f} "
              f"fn={val['fn_mae']:.1f} ({time.time() - start:.1f} s)", flush=True)
        (out_dir / "log.json").write_text(json.dumps(log, indent=1))
    return model, norm


def load_checkpoint(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(ck["config"]["model"])
    model.load_state_dict(ck["model"])
    return model.to(device()), Normalizer(ck["mean"], ck["std"]), ck["config"]
