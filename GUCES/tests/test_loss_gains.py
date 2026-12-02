"""Regression tests for the maneuver-scale channel gains and the lambda cap.

Background: the normalizer uses airspace-wide std for x/y (~3700/4900 m) while
the corrections to learn are 10-300 m. Without gains the position share of the
data loss (and its gradient) is ~1e-3 of the velocity share, data loss
stagnates, and the model never beats a constant-velocity baseline.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from guces.data import Normalizer
from guces.losses import channel_loss_gains, weighted_state_mse
from guces.weighting import PhysicsWeightScheduler

NORM = Normalizer(mean=[0.0] * 7, std=[3677.0, 4954.0, 5.8, 15.7, 15.7, 2.0, 2.2])
CFG = {
    "loss": {
        "position_weight": 2.0,
        "velocity_weight": 1.0,
        "angle_weight": 0.2,
        "maneuver_scale": {"position_m": 100.0, "velocity_ms": 10.0},
    },
    "data": {"dt": 1.0},
    "physics": {"model": "kinematic", "normalize_residual": True},
}


def test_gains_amplify_horizontal_position_only():
    gains = channel_loss_gains(CFG, NORM, torch.zeros(1, 1, 7))
    assert gains is not None
    # x/y amplified to meter scale, z and yaw untouched, vz never suppressed.
    assert gains[0] > 30.0 and gains[1] > 40.0
    assert float(gains[2]) == 1.0
    assert float(gains[6]) == 1.0
    assert torch.all(gains >= 1.0), "gains must only amplify, never suppress"


def test_gains_restore_position_gradient_share():
    pred = torch.zeros(2, 5, 7)
    true = torch.zeros(2, 5, 7)
    # 10 m horizontal error, 2 m/s velocity error, expressed in normalized units.
    pred[..., 0:2] = torch.tensor(10.0) / torch.tensor([3677.0, 4954.0])
    pred[..., 3:5] = 2.0 / 15.7

    for requires in (False, True):
        pass
    p_old = pred.clone().requires_grad_(True)
    weighted_state_mse(p_old, true, CFG["loss"]).backward()
    grad_old = float(p_old.grad[..., 0].abs().mean())

    p_new = pred.clone().requires_grad_(True)
    weighted_state_mse(
        p_new, true, CFG["loss"], gain=channel_loss_gains(CFG, NORM, pred)
    ).backward()
    grad_new = float(p_new.grad[..., 0].abs().mean())

    assert grad_new > 100.0 * grad_old


def test_gains_none_without_normalizer():
    assert channel_loss_gains(CFG, None, torch.zeros(1, 1, 7)) is None


def test_adaptive_lambda_respects_cap():
    sch = PhysicsWeightScheduler(
        {
            "loss": {
                "weight_mode": "adaptive",
                "warmup_epochs": 1,
                "adaptive_ratio": 0.2,
                "adaptive_lambda_cap": 0.1,
                "lambda_max": 1.0,
                "adaptive_ema": 0.8,
            }
        }
    )
    sch.update(0.5, 0.001)  # raw ratio would be 100
    assert sch.for_epoch(2) <= 0.1 + 1e-9
    for _ in range(20):
        sch.update(0.5, 0.001)
    assert sch.for_epoch(30) <= 0.1 + 1e-9
