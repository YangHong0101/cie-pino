"""Compare junction placements and transition designs for the baseline well (Section 4.8).

Lives are computed with the reduced-order solver, or with a trained operator when
``--checkpoint`` is given. Failure probabilities need a file of calibration residuals
written by evaluate.py and are only meaningful together with ``--checkpoint``.
"""

import argparse

import numpy as np
from _path import ROOT  # noqa: F401

from ciepino.conformal import bootstrap_range, failure_probability
from ciepino.fatigue import assess
from ciepino.mechanics import peak_coupling_index
from ciepino.rodstring import hybrid
from ciepino.simulate import simulate, to_grid
from ciepino.surface import Operation
from ciepino.trajectory import baseline_trajectory

BUILD = (1440.0, 1880.0)
DESIGNS = {
    "D0 baseline": {},
    "D1 junction at 1440 m": {"junction": 1440.0},
    "D2 junction at 1765 m": {"junction": 1765.0},
    "D3 graded transition": {"transition": (30.0, 0.0222)},
    "D4 16.0 mm CFRP rod": {"d_cfrp": 0.016},
    "D5 D1 with rod guides": {"junction": 1440.0, "guides": (*BUILD, 7.6, 0.004)},
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint")
    parser.add_argument("--residuals")
    parser.add_argument("--years", type=float, default=3.0)
    args = parser.parse_args()
    if args.residuals and not args.checkpoint:
        parser.error("--residuals requires --checkpoint")
    traj, op, surrogate, ns, nt = baseline_trajectory(), Operation(), None, 4096, 128
    if args.checkpoint:
        from ciepino.training import device, load_checkpoint, predict

        model, norm, cfg = load_checkpoint(args.checkpoint)
        surrogate, ns, nt = predict, cfg["data"]["ns"], cfg["data"]["nt"]
    design_life = op.spm * 60.0 * 24.0 * 365.25 * args.years
    print(f"design life {design_life / 1e6:.2f}e6 cycles")
    for name, kw in DESIGNS.items():
        string = hybrid(**kw)
        sol = simulate(string, traj, op)
        if not sol["converged"] or sol["floating"]:
            print(f"{name:<24s} no valid periodic stroke")
            continue
        xi = peak_coupling_index(sol["mid"], sol["tension"], string, traj)
        case = to_grid(sol, string, traj, op, ns, nt)
        fields = None if surrogate is None else surrogate(model, case, norm, device(), len(string.junctions))
        res = assess(case, fields)
        line = (f"{name:<24s} Xi_max {xi:5.2f}  peak load {sol['tension'][0].max() / 1e3:5.1f} kN  "
                f"critical depth {res['depth']:6.0f} m  life {res['life'] / 1e6:8.2f}e6")
        if args.residuals:
            r = np.loadtxt(args.residuals, skiprows=1)
            lo, hi = bootstrap_range(res["life"], design_life, r)
            line += f"  P_f {failure_probability(res['life'], design_life, r):.4f} [{lo:.4f}, {hi:.4f}]"
        print(line, flush=True)


if __name__ == "__main__":
    main()
