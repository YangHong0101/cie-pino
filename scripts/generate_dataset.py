"""Generate a dataset of hybrid-string cases with the reduced-order solver."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import yaml
from _path import ROOT

from ciepino.dataset import SPLITS, build_case, sample_cases, save_case


def solve(job):
    path, case, ns, nt, size = job
    out = build_case(case, ns, nt, size)
    if out is not None:
        save_case(path, out)
    return path, out is not None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs" / "small.yaml"))
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())["data"]
    root = Path(cfg["root"])
    summary = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for i, split in enumerate(SPLITS):
            need = cfg["cases"][split]
            folder = root / split
            folder.mkdir(parents=True, exist_ok=True)
            pending = iter(sample_cases(6 * need, split == "test_ood", cfg["seed"] + 100 * i))
            done, tried, records = 0, 0, {}
            while done < need:
                group = [c for _, c in zip(range(min(args.workers * 2, need - done)), pending)]
                if not group:
                    raise RuntimeError(f"too few valid cases for split {split}")
                jobs = [(str(folder / f"case_{tried + k:05d}.npz"), c, cfg["ns"], cfg["nt"], cfg["element"])
                        for k, c in enumerate(group)]
                tried += len(group)
                for (path, ok), c in zip(pool.map(solve, jobs), group):
                    if ok:
                        done += 1
                        records[Path(path).stem] = c
            (folder / "parameters.json").write_text(json.dumps(records, indent=1))
            summary[split] = {"accepted": done, "attempted": tried}
            print(split, summary[split], flush=True)
    (root / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
