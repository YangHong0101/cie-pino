# CIE-PINO

Curvature-conditioned, interface-enriched physics-informed neural operator for the
wear-fatigue assessment of hybrid CFRP-steel sucker rod strings in deviated wells.

## Scope

| Component | Status |
|---|---|
| Wellbore geometry, governing equations, coupling index (Eqs. 1-8) | implemented |
| Operator, enrichment head, losses, gradient balancing (Eqs. 9-18) | implemented |
| Wear, fatigue, and conformal life intervals (Eqs. 19-24) | implemented |
| Response data | open reduced-order solver; the Abaqus dataset (D5) is not included |
| Well trajectories | synthetic build profiles; survey files in CSV format can be loaded |
| Baselines | FNO and PINO, through configuration switches |
| Field data, joint tests, and the other seven baselines | not included |

The reduced-order solver replaces the three-dimensional finite element model, and several of
its inputs (pump valve law, viscous damping, contact width) are not specified in the
manuscript and are set to the defaults below. Numerical results therefore differ from the
tables and figures of the manuscript, including the magnitude of the junction compression,
the predicted lives, and the ranking of designs. The closed-form values printed by
`scripts/check_constants.py` do agree with the manuscript.

## Installation

Python 3.10 or later:

```bash
pip install -r requirements.txt
python -m pytest
```

## Usage

```bash
python scripts/check_constants.py     # closed-form quantities of the baseline design
python scripts/run_baseline.py        # reference solution and life for the baseline well
python scripts/generate_dataset.py    # small dataset, about 10 minutes on two CPU cores
python scripts/train.py               # small network, about 10 minutes on two CPU cores
python scripts/evaluate.py            # accuracy, inference time, conformal calibration
python scripts/rank_designs.py        # design alternatives D0 to D5
```

The default configuration, `configs/small.yaml`, has 32 training cases on a 2,048 x 32 grid.
It exercises the full pipeline and is too small for accuracy comparisons between models.
`configs/full.yaml` holds the grid, network, and optimiser settings of the manuscript and
requires a GPU:

```bash
python scripts/generate_dataset.py --config configs/full.yaml --workers 16
python scripts/train.py --config configs/full.yaml --out runs/full
```

### Baselines and ablations

Settings are changed with `--set section.key=value`:

| Variant | Overrides |
|---|---|
| FNO | `model.enrichment=false model.conditioning=false model.use_xi0=false loss.physics=false` |
| PINO | `model.enrichment=false model.conditioning=false model.use_xi0=false` |
| Data loss only | `loss.physics=false` |
| Fixed loss weights | `loss.balance=false` |
| No interface enrichment | `model.enrichment=false` |
| No coupling-index input | `model.use_xi0=false` |
| Penalty contact | `loss.contact=penalty` |
| No curvature conditioning | `model.conditioning=false` |

For the full configuration, FNO and PINO also use `model.width=32 model.layers=4`.

### Survey files

`ciepino.trajectory.load_survey` reads a CSV file with a header row and the columns
`md_m, inc_deg, azi_deg`.

## Layout

```
ciepino/
  trajectory.py   minimum curvature, spline frame, curvature and torsion
  rodstring.py    materials, sections, multi-segment strings
  mechanics.py    critical load, interface doublet, coupling index
  surface.py      pumping-unit kinematics, pump load, operating parameters
  axial.py        damped wave equation with Coulomb drag
  lateral.py      beam-in-tube dynamics with unilateral contact
  simulate.py     coupled solution and transfer to the operator grid
  dataset.py      Latin hypercube sampling, storage, batching
  stencils.py     sixth-order differences that do not straddle a junction
  operators.py    batched derivatives in PyTorch
  model.py        spectral operator with the enrichment head
  losses.py       physics, interface, contact, and data losses
  metrics.py      accuracy measures
  training.py     training loop and checkpoints
  fatigue.py      Archard wear, SWT and Hashin-type laws, Miner sum
  conformal.py    split conformal intervals and failure probability
configs/          small and full configurations
scripts/          command-line entry points
tests/            unit tests
```

## Modelling notes

- Lateral components are resolved on the high-side and right-side axes of the normal plane,
  which coincide with the Frenet normal and binormal in a build section of constant azimuth
  and remain defined in straight intervals.
- `F_p` follows the sign of Eq. (6): the tension at the pump end is `-F_p`, so `F_p` is
  negative during the upstroke.
- The valve load transfers over 0.10 m of plunger travel. Axial damping is `c_a / rhoA = 0.5`
  per second and lateral damping is 20 N s/m^2.
- The contact width `b_c` is 2.0 mm.
- The peak coupling index is evaluated on the steel side of the junction, because the local
  critical load of Eq. (7) jumps with the bending stiffness.
- The shear jump is multiplied by the characteristic length before it is divided by the
  junction moment, so that the ratio is dimensionless.
- Life is not evaluated within 0.5 m of a junction, which is the region of the end fitting.
- Strings whose polished-rod load turns compressive are rejected, because the prescribed
  displacement at the polished rod is then no longer valid. Design D2 is one such case.

