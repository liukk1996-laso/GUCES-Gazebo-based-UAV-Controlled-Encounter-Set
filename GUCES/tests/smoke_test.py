from __future__ import annotations

import torch

from guces.data import TrajectoryWindowDataset, generate_synthetic_sequences
from guces.losses import total_loss
from guces.model import build_model


def test_forward_and_loss() -> None:
    cfg = {
        "data": {"dt": 0.05, "history_len": 8, "pred_len": 4},
        "model": {"state_dim": 9, "hidden_dim": 16, "num_layers": 1, "dropout": 0.0, "mlp_hidden_dim": 32},
        "physics": {"mass": 1.2, "gravity": 9.80665, "thrust_min": 0.0, "thrust_max": 25.0},
        "loss": {
            "position_weight": 2.0,
            "velocity_weight": 1.0,
            "angle_weight": 0.4,
            "lambda_phy": 0.1,
            "lambda_smooth": 0.01,
        },
    }
    data = generate_synthetic_sequences(2, 20, dt=0.05, noise_std=0.0)
    ds = TrajectoryWindowDataset(data, [0.0, 0.0], history_len=8, pred_len=4, fit_normalizer=True)
    batch = ds[0]
    history = batch["history"].unsqueeze(0)
    future = batch["future"].unsqueeze(0)

    model = build_model(cfg)
    out = model(history)
    loss, parts = total_loss(out["states"], future, out["thrust"], cfg, normalizer=ds.normalizer)

    assert out["states"].shape == (1, 4, 9)
    assert out["thrust"].shape == (1, 4, 1)
    assert torch.isfinite(loss)
    assert parts["physics"] >= 0.0


def test_kinematic_loss_with_seven_state_dims() -> None:
    cfg = {
        "data": {"dt": 1.0, "history_len": 8, "pred_len": 4},
        "model": {"state_dim": 7, "hidden_dim": 16, "num_layers": 1, "dropout": 0.0, "mlp_hidden_dim": 32},
        "physics": {"model": "kinematic", "mass": 1.2, "gravity": 9.80665, "thrust_min": 0.0, "thrust_max": 25.0},
        "loss": {
            "position_weight": 2.0,
            "velocity_weight": 1.0,
            "angle_weight": 0.4,
            "lambda_phy": 0.1,
            "lambda_smooth": 0.01,
        },
    }
    seq = torch.zeros(1, 4, 7)
    seq[:, :, 0] = torch.arange(4)
    seq[:, :, 3] = 1.0
    thrust = torch.zeros(1, 4, 1)
    loss, parts = total_loss(seq, seq, thrust, cfg)
    assert torch.isfinite(loss)
    assert parts["physics"] == 0.0
