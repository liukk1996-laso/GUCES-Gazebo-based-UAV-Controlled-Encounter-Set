"""Residual gate: shape, range, and the CV-anchor guarantee."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from guces.model import PILSTM, TransformerTrajectoryPredictor, build_model  # noqa: E402

STATE_DIM = 7
PRED_LEN = 5
HIST_LEN = 6
BATCH = 4


def _history() -> torch.Tensor:
    return torch.randn(BATCH, HIST_LEN, STATE_DIM)


def _common(arch: str) -> dict:
    cfg = {
        "data": {"pred_len": PRED_LEN, "history_len": HIST_LEN, "dt": 1.0, "effective_dt": 1.0},
        "model": {
            "arch": arch,
            "state_dim": STATE_DIM,
            "context_dim": 1,
            "hidden_dim": 32,
            "num_layers": 2,
            "mlp_hidden_dim": 64,
            "dropout": 0.0,
            "anchor": "constant_velocity",
            "use_residual_gate": True,
            "gate_hidden_dim": 16,
        },
        "physics": {"thrust_min": 0.0, "thrust_max": 25.0},
    }
    return cfg


def test_gate_head_shapes_and_range() -> None:
    for arch in ("lstm", "transformer"):
        model = build_model(_common(arch))
        out = model(_history(), None)
        assert out["states"].shape == (BATCH, PRED_LEN, STATE_DIM)
        assert "gate" in out, f"{arch} gate not returned"
        gate = out["gate"].detach()
        assert gate.shape == (BATCH, PRED_LEN, STATE_DIM)
        assert float(gate.min()) > 0.0 and float(gate.max()) < 1.0
        # bias initialisation keeps the gate near open at the start
        assert float(gate.mean()) > 0.6


def test_closed_gate_reproduces_anchor() -> None:
    """A gate driven to 0 must return the CV anchor untouched."""
    model = PILSTM(
        state_dim=STATE_DIM,
        context_dim=1,
        pred_len=PRED_LEN,
        hidden_dim=32,
        num_layers=1,
        mlp_hidden_dim=64,
        dropout=0.0,
        thrust_min=0.0,
        thrust_max=25.0,
        anchor_mode="constant_velocity",
        dt=1.0,
        use_residual_gate=True,
    )
    hist = _history()
    out = model(hist, None)
    with torch.no_grad():
        for p in model.gate_head.parameters():
            p.zero_()  # bias 0 -> sigmoid 0.5; push further with a large negative bias
        model.gate_head[-1].bias.fill_(-30.0)
        closed = model(hist, None)["states"]

    from guces.model import build_anchor

    anchor = build_anchor(hist, STATE_DIM, PRED_LEN, "constant_velocity", 1.0)
    assert torch.allclose(closed, anchor, atol=1e-5)
    # and it differs from the open-gate output
    assert not torch.allclose(out["states"], closed, atol=1e-3)


def test_gate_off_by_default() -> None:
    cfg = _common("lstm")
    cfg["model"]["use_residual_gate"] = False
    model = build_model(cfg)
    assert model.gate_head is None
    assert "gate" not in model(_history(), None)
