"""Reference solution and wear-fatigue indicators for the baseline well H2."""

import argparse

import numpy as np
from _path import ROOT  # noqa: F401

from ciepino.fatigue import assess
from ciepino.mechanics import peak_coupling_index
from ciepino.rodstring import hybrid
from ciepino.simulate import simulate, to_grid
from ciepino.surface import Operation
from ciepino.trajectory import baseline_trajectory

DEPTHS = (400.0, 1600.0, 1715.0, 1724.0, 1950.0, 2140.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--friction", type=float, default=0.21)
    parser.add_argument("--element", type=float, default=0.5, help="element length (m)")
    args = parser.parse_args()
    string, traj, op = hybrid(), baseline_trajectory(), Operation(friction=args.friction)
    sol = simulate(string, traj, op, size=args.element)
    if not sol["converged"]:
        raise SystemExit("no periodic solution was reached")
    j = int(np.searchsorted(sol["mid"], string.junctions[0]))
    force, top = sol["tension"][j], sol["tension"][0]
    print(f"polished rod load   {top.min() / 1e3:8.2f} to {top.max() / 1e3:.2f} kN")
    print(f"junction force      {force.min() / 1e3:8.2f} to {force.max() / 1e3:.2f} kN, "
          f"minimum at t/T = {force.argmin() / len(force):.2f}")
    print(f"peak coupling index {peak_coupling_index(sol['mid'], sol['tension'], string, traj):8.2f}")
    case = to_grid(sol, string, traj, op, 4096, 128)
    result = assess(case, depths=DEPTHS)
    print(f"critical depth      {result['depth']:8.1f} m, life {result['life'] / 1e6:.2f}e6 cycles\n")
    print(f"{'depth (m)':>10s}{'f_n (N/m)':>12s}{'amp (MPa)':>12s}{'wear (mm/1e6)':>15s}{'life (1e6)':>12s}")
    for r in result["table"]:
        print(f"{r['depth']:10.0f}{r['fn_peak']:12.1f}{r['amplitude_MPa']:12.1f}"
              f"{r['wear_mm_per_1e6']:15.3f}{r['life_1e6']:12.2f}")


if __name__ == "__main__":
    main()
