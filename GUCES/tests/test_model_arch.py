"""Backbone switch tests for ``model.arch``.

Run with ``PYTHONPATH=src pytest tests/test_model_arch.py -q``.
"""

from __future__ import annotations

import pytest
import torch

from guces.model import (
    PIFeedbackLSTM,
    PILSTM,
    PINNTransformerFeedback,
    TransformerTrajectoryPredictor,
    build_model,
    describe_model,
    resolve_arch,
)


def make_cfg(arch: str | None, feedback: bool) -> dict:
    model_cfg = {
        "state_dim": 7,
        "context_dim": 1,
        "hidden_dim": 32,
        "num_layers": 2,
        "mlp_hidden_dim": 64,
        "dropout": 0.0,
        "use_physics_residual_feedback": feedback,
        "feedback_hidden_dim": 16,
        "feedback_gain": 0.1,
        "use_velocity_direction_feedback": True,
        "num_heads": None,
    }
    if arch is not None:
        model_cfg["arch"] = arch
    return {
        "model": model_cfg,
        "data": {"pred_len": 20, "history_len": 20, "dt": 1.0},
        "physics": {"thrust_min": 0.0, "thrust_max": 25.0},
    }


@pytest.mark.parametrize(
    "arch,feedback,expected",
    [
        ("lstm", False, PILSTM),
        ("lstm", True, PIFeedbackLSTM),
        ("transformer", False, TransformerTrajectoryPredictor),
        ("transformer", True, PINNTransformerFeedback),
    ],
)
def test_build_model_selects_backbone(arch: str, feedback: bool, expected: type) -> None:
    model = build_model(make_cfg(arch, feedback))
    assert isinstance(model, expected)


def test_missing_arch_defaults_to_lstm() -> None:
    """Checkpoints trained before the switch have no ``arch`` key."""
    cfg = make_cfg(None, False)
    assert resolve_arch(cfg) == "lstm"
    assert isinstance(build_model(cfg), PILSTM)


def test_arch_aliases_and_errors() -> None:
    assert resolve_arch(make_cfg("TRANSFORMER", False)) == "transformer"
    assert resolve_arch(make_cfg("attn", False)) == "transformer"
    assert resolve_arch(make_cfg("", False)) == "lstm"
    with pytest.raises(ValueError):
        resolve_arch(make_cfg("mamba", False))


@pytest.mark.parametrize("arch", ["lstm", "transformer"])
@pytest.mark.parametrize("feedback", [False, True])
def test_forward_shapes_match_across_backbones(arch: str, feedback: bool) -> None:
    cfg = make_cfg(arch, feedback)
    model = build_model(cfg).eval()
    history = torch.randn(4, 20, 7)
    context = torch.randn(4, 1)
    with torch.no_grad():
        out = model(history, context)
    assert out["states"].shape == (4, 20, 7)
    assert out["thrust"].shape == (4, 20, 1)
    assert torch.isfinite(out["states"]).all()
    assert torch.isfinite(out["thrust"]).all()


@pytest.mark.parametrize("arch", ["lstm", "transformer"])
def test_forward_without_context(arch: str) -> None:
    cfg = make_cfg(arch, False)
    cfg["model"]["context_dim"] = 0
    model = build_model(cfg).eval()
    with torch.no_grad():
        out = model(torch.randn(2, 20, 7), None)
    assert out["states"].shape == (2, 20, 7)


@pytest.mark.parametrize("arch", ["lstm", "transformer"])
def test_feedback_starts_as_identity(arch: str) -> None:
    """The corrector head is zero-initialised, so training starts from the base model."""
    model = build_model(make_cfg(arch, True)).eval()
    with torch.no_grad():
        out = model(torch.randn(3, 20, 7), torch.randn(3, 1))
    assert torch.allclose(out["physics_residual_feedback"], torch.zeros_like(out["physics_residual_feedback"]), atol=1e-6)
    assert torch.allclose(out["states"], out["base_states"], atol=1e-6)


def test_thrust_stays_in_configured_range() -> None:
    model = build_model(make_cfg("transformer", False)).eval()
    with torch.no_grad():
        thrust = model(torch.randn(2, 20, 7) * 5.0, torch.randn(2, 1))["thrust"]
    assert float(thrust.min()) >= 0.0
    assert float(thrust.max()) <= 25.0


def test_describe_model_reports_backbone() -> None:
    info = describe_model(build_model(make_cfg("transformer", True)))
    assert info["arch"] == "transformer"
    assert info["feedback"] is True
    assert info["class"] == "PINNTransformerFeedback"
    assert int(info["num_parameters"]) > 0

    info_lstm = describe_model(build_model(make_cfg("lstm", False)))
    assert info_lstm["arch"] == "lstm"
    assert info_lstm["feedback"] is False


def test_transformer_num_heads_must_divide_hidden_dim() -> None:
    cfg = make_cfg("transformer", False)
    cfg["model"]["hidden_dim"] = 48
    cfg["model"]["num_heads"] = 5
    with pytest.raises(ValueError):
        build_model(cfg)
