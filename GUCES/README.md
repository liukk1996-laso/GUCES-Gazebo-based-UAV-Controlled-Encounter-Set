# GUCES

**G**azebo-based **U**AV **C**ontrolled **E**ncounter **S**et — code for
physics-informed trajectory prediction and probabilistic conflict alerting in
low-altitude unmanned aircraft traffic management (UTM).

> **Academic research use only.** This repository is publicly available, and
> the code is released for academic research under the terms in
> [LICENSE](LICENSE). The dataset is **not** included and is available on
> request — see [DATASET.md](DATASET.md).

## Overview

Tactical conflict alerting must remain reliable as trajectory forecasts
degrade with maneuver and look-ahead time. This codebase implements:

- a physics-informed LSTM predictor with a constant-velocity anchor and a
  residual gate that suppresses dynamically implausible outputs;
- a residual-based, manoeuvre- and horizon-conditioned uncertainty model with
  diagonal covariance shrinkage and empirical probability calibration;
- a probability-to-distance inversion that maps a conflict-probability
  threshold to an equivalent alert distance at a given prediction step;
- a sparse-grid conflict-probability pipeline with a lossless coarse-pairing
  index for efficient multi-UAV scoring.

The experiments evaluate point prediction, forecast-error structure, alert
decisions, alert timing, and computation on controlled two-UAV encounters.

## Repository layout

```text
src/guces/                  core library
  data.py                   dataset loading, windowing, normalisation, yaw unwrap
  dynamics.py               quadrotor kinematics and physics residuals
  losses.py                 data, smoothness and physics loss terms
  model.py                  LSTM / Transformer backbones, decoder, residual gate
  weighting.py              physics-loss weight schedules
  train.py                  training and evaluation loop
  predict.py                inference entrypoint
  config.py, utils.py       configuration and helpers
  uncertainty/              residual -> covariance -> calibration -> inference
risk/                       conflict probability on sparse voxel grids
  ellipsoid.py              3-D confidence ellipsoids, covariance construction
  sparse_grid.py            ellipsoid-to-grid probability mapping
  grid_conflict.py          reference overlap integral
  grid_conflict_fast.py     vectorised equivalent of the reference
  trigger_index.py          lossless coarse-pairing index
  risk_metrics.py           conflict probability, time-to-threshold, exposure
  visualization.py          3-D trajectory / ellipsoid plots
scripts/                    data generation and experiment utilities
configs/                    training and model configurations
tests/                      unit tests for core components
*.py                        top-level experiment runners (Main, E1, Gazebo, ...)
DATASET.md                  dataset description, access and research-use terms
LICENSE                     academic-use license (non-commercial, research only)
```

## Installation

Python 3.9 or newer is required.

```bash
pip install -r requirements.txt
```

For an editable install of the library:

```bash
pip install -e .
```

## Quick start

Generate a small synthetic dataset and train a smoke model:

```bash
python scripts/generate_synthetic.py
python -m guces.train --config configs/default.yaml --synthetic
```

Run the unit tests:

```bash
python -m pytest tests -q
```

## Running the experiments

The top-level scripts are the experiment entrypoints. Set the data directory
through the environment variable expected by the scripts (the hard-coded
paths from the original local setup have been removed):

```bash
export UAV_DATA_DIR=/path/to/uav-delivery-logs
export GAZEBO_DATA_DIR=/path/to/guces-dataset

python Main.py
python E1_Experiment.py
python Gazebo_Experiment.py
python Conflict_Detection_Experiment.py
python Physical_Consistency_Experiment.py
```

Each script documents its switches at the top of the file. Configurations for
the training and uncertainty modules are in `configs/`.

## Dataset

The GUCES dataset is described in [DATASET.md](DATASET.md). It contains
controlled two-UAV encounters (237 encounters: 138 of 120 s and 99 of 150 s,
sampled at 0.1 s) with design and realised conflict labels. The dataset is not
bundled here; access is granted on request for research use only. To request
it, contact **liukk1996@gmail.com**.

By using the dataset you agree that it is for research use only and will not
be used for any other purpose.

## License and citation

The code is released for academic and research use only, non-commercial.
See [LICENSE](LICENSE) for the full terms. Citation details for the associated
paper will be provided in a future release.
