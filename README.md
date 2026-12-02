# GUCES-Gazebo-based-UAV-Controlled-Encounter-Set
Gazebo-based UAV Controlled Encounter Set — code for physics-informed trajectory prediction and probabilistic conflict alerting in low-altitude unmanned aircraft traffic management (UTM).
## What the dataset contains

- **237 two-UAV encounters** in the released snapshot, each with synchronised
  reference trajectories for both aircraft.
- Two encounter families:
  - **138 encounters with a 120 s duration**, and
  - **99 encounters with a 150 s duration**.
- Sampling at **0.1 s (10 Hz)**; the experiments resample to a common 1 s grid.
- Prescribed encounter geometries (head-on, crossing, overtaking, converging)
  and matched manoeuvre variants (straight, climb, descent, turn).
- Per-encounter labels at two levels:
  - **design labels**, assigned from the prescribed 3 m conflict threshold and
    10 m near-conflict upper bound during scenario construction;
  - **realised labels**, recomputed from the minimum separation over the full
    reference encounter.
- A scene-level split into calibration/training and held-out test partitions,
  with frozen prediction snapshots at the issue times used by the experiments.

## What the dataset is used for

GUCES is used to evaluate the methods in this repository:

1. **Trajectory prediction** — short-horizon position forecasting under
   different manoeuvres, and the effect of physical constraints on prediction
   plausibility.
2. **Uncertainty calibration** — fitting manoeuvre- and horizon-conditioned
   error statistics and probability calibration from prediction residuals,
   using scene-grouped splits to avoid leakage.
3. **Conflict detection** — comparing probabilistic conflict scores derived
   from calibrated position ellipsoids against fixed-distance rules, including
   detection recall, alert burden, and warning lead time.
4. **Error-scale studies** — controlled perturbation of relative-position
   errors to examine how error magnitude interacts with separation margins.

The dataset is intended for **academic research on trajectory prediction,
uncertainty quantification, and conflict detection in low-altitude UTM**.

## Data format

Each scenario is provided as CSV files containing per-timestep aircraft state,
for example `actual_x, actual_y, actual_z, actual_vx, actual_vy, actual_vz`,
together with heading and speed fields. Column names and the exact loader are
implemented in `src/guces/data.py` (`load_gazebo_conflict_collection`). The
experiment runners read the dataset from a directory selected by the
`GAZEBO_DATA_DIR` environment variable; see `Gazebo_Experiment.py` and
`Conflict_Detection_Experiment.py` for usage examples.

## Access and Terms

The dataset is **released for research purposes only** and is **not** publicly
downloadable from this repository. To request access, please contact:

**liukk1996@gmail.com**

When requesting the dataset, please include your name, affiliation, and a brief
description of the intended research use.

By requesting and using the dataset, you agree to the following undertaking:

> **The dataset is provided for research use only, and the recipient commits
> not to use the dataset for any other purpose.**

In short: the dataset must be used solely for academic research; it must not
be used for commercial purposes, redistributed, or shared with third parties
without the authors' written consent. Proper citation of the associated paper
is required in any resulting publication.

## Citation

Citation information for the associated paper and for the dataset will be
provided in the published release. If you use GUCES in your work, please cite
the paper and acknowledge this repository.
