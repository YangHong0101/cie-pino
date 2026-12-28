"""Test accuracy, inference time, and conformal calibration of a trained operator."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from _path import ROOT  # noqa: F401

from ciepino.conformal import coverage, quantile
from ciepino.dataset import load_split, to_batch
from ciepino.fatigue import assess
from ciepino.training import device, load_checkpoint, predict, score, to_device


def inference_ms(model, case, norm, repeats=10):
    dev = device()
    batch = to_device(to_batch([case], norm), dev)
    sync = torch.cuda.synchronize if dev.type == "cuda" else lambda: None
    with torch.no_grad():
        model(batch)
        sync()
        start = time.perf_counter()
        for _ in range(repeats):
            model(batch)
        sync()
    return 1e3 * (time.perf_counter() - start) / repeats


def damages(model, norm, cases):
    """Damage at the critical location from reference and predicted fields."""
    ref = np.array([assess(c)["damage"] for c in cases])
    hat = np.array([assess(c, predict(model, c, norm, device()))["damage"] for c in cases])
    return ref, hat


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="runs/cie_pino/best.pt")
    parser.add_argument("--zeta", type=float, default=0.1)
    parser.add_argument("--skip-damage", action="store_true")
    args = parser.parse_args()
    model, norm, cfg = load_checkpoint(args.checkpoint)
    root, bs = cfg["data"]["root"], cfg["train"]["batch_size"]
    tests = {k: load_split(root, k) for k in ("test_id", "test_ood")}
    report = {}
    for name, cases in tests.items():
        m = score(model, cases, norm, bs, device())
        report[name] = {k: float(np.nanmean(v)) if np.isfinite(v).any() else None for k, v in m.items()}
    report["inference_ms"] = inference_ms(model, tests["test_id"][0], norm)
    if not args.skip_damage:
        ref, hat = damages(model, norm, load_split(root, "cal"))
        q = quantile(ref, hat, args.zeta)
        report["conformal"] = {"q": q, "width_factor": float(np.exp(2.0 * q)), "n": len(ref)}
        for name, cases in tests.items():
            report["conformal"][f"coverage_{name}"] = coverage(*damages(model, norm, cases), q)
        np.savetxt(Path(args.checkpoint).with_name("calibration_residuals.csv"),
                   np.log(ref) - np.log(hat), header="log_D_minus_log_D_hat", comments="")
    text = json.dumps(report, indent=2)
    Path(args.checkpoint).with_name("report.json").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
