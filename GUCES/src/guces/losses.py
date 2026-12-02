from __future__ import annotations

import torch
import torch.nn.functional as F

from .dynamics import physics_residuals
from .data import Normalizer


def channel_loss_gains(
    cfg: dict,
    normalizer: Normalizer | None,
    reference: torch.Tensor,
) -> torch.Tensor | None:
    """Per-channel gains that rescale normalized errors to maneuver scale.

    The normalizer uses the spatial spread of the whole airspace as the position
    std (measured sigma_x=3677 m, sigma_y=4954 m), but the trajectory
    corrections the network must learn are 10-300 m. In raw normalized units a
    10 m position error is 0.002 sigma, its gradient is ~1e-3 of the velocity
    channels' gradient, and position ends up with a negligible share of the
    data loss (data loss then stagnates and the model never beats a
    constant-velocity baseline). Multiplying the normalized error by
    ``sigma_channel / maneuver_scale`` restores meter-scale gradients while
    keeping the input normalization untouched.

    Configured via ``loss.maneuver_scale``:
      ``position_m``   horizontal position scale (default 100 m)
      ``vertical_m``   vertical scale (default: keep the normalizer std)
      ``velocity_ms``  velocity scale (default 10 m/s)
    The yaw channel is left untouched.

    Gains are floored at 1.0: channels whose normalizer std is already at
    maneuver scale (e.g. vz with sigma=2 m/s) were correctly weighted in the
    normalized space and must not be suppressed further — the fix only
    amplifies the channels the airspace-scale normalizer starved.
    """

    if normalizer is None or len(normalizer.std) < 6:
        return None
    # ``loss.use_channel_gains: false`` reproduces the legacy normalized-space
    # loss (the objective a standard LSTM/Transformer baseline would be trained
    # with). Ablation rows rely on this to isolate the gain from the anchor.
    if cfg.get("loss", {}).get("use_channel_gains", True) is False:
        return None
    ms = cfg.get("loss", {}).get("maneuver_scale") or {}
    pos_h = float(ms.get("position_m", 100.0))
    vel = float(ms.get("velocity_ms", 10.0))
    pos_z = ms.get("vertical_m")

    std = torch.as_tensor(normalizer.std, dtype=reference.dtype, device=reference.device)
    gain = torch.ones_like(std)
    gain[0:2] = std[0:2] / max(pos_h, 1e-6)
    if pos_z is not None:
        gain[2] = std[2] / max(float(pos_z), 1e-6)
    gain[3:6] = std[3:6] / max(vel, 1e-6)
    return gain.clamp_min(1.0)


def weighted_state_mse(
    pred: torch.Tensor,
    target: torch.Tensor,
    weights: dict[str, float],
    gain: torch.Tensor | None = None,
) -> torch.Tensor:
    """Weighted state MSE computed on (optionally gain-rescaled) errors.

    ``gain`` broadcasts over the last dimension (one value per state channel).
    With ``gain=None`` this is exactly the legacy normalized-space loss.
    """

    def part(slice_obj) -> torch.Tensor:
        err = pred[..., slice_obj] - target[..., slice_obj]
        if gain is not None:
            err = err * gain[slice_obj]
        return err.pow(2).mean()

    loss = weights.get("position_weight", 1.0) * part(slice(0, 3))
    loss = loss + weights.get("velocity_weight", 1.0) * part(slice(3, 6))
    if pred.shape[-1] > 6:
        loss = loss + weights.get("angle_weight", 1.0) * part(slice(6, None))
    return loss


def _as_scale(scale, reference: torch.Tensor, eps: float = 1e-6) -> torch.Tensor | None:
    """Turn a scale specification into a broadcastable positive tensor."""
    if scale is None:
        return None
    tensor = torch.as_tensor(scale, device=reference.device, dtype=reference.dtype).reshape(-1)
    if tensor.numel() not in (1, 3):
        raise ValueError(f"residual scale must be scalar or length 3, got {tensor.numel()}")
    return tensor.clamp_min(eps)


def pinn_physics_loss(
    states: torch.Tensor,
    thrust: torch.Tensor,
    dt: float,
    mass: float,
    gravity: float,
    pos_scale: torch.Tensor | float | None = None,
    accel_scale: torch.Tensor | float | None = None,
) -> torch.Tensor:
    pos_residual, vel_residual = physics_residuals(states, thrust, dt=dt, mass=mass, gravity=gravity)
    pos_scale_t = _as_scale(pos_scale, pos_residual)
    accel_scale_t = _as_scale(accel_scale, vel_residual)
    if pos_scale_t is not None:
        pos_residual = pos_residual / pos_scale_t
    if accel_scale_t is not None:
        vel_residual = vel_residual / accel_scale_t
    return F.mse_loss(pos_residual, torch.zeros_like(pos_residual)) + F.mse_loss(
        vel_residual, torch.zeros_like(vel_residual)
    )


def kinematic_physics_loss(
    states: torch.Tensor,
    dt: float,
    scale: torch.Tensor | float | None = None,
) -> torch.Tensor:
    """Penalize ``(p[k+1] - p[k]) / dt - v[k]``.

    ``scale`` divides the residual before squaring so the term becomes
    dimensionless. Left as ``None`` the raw physical residual is used, which is
    what the original fixed-weight setup did and what made the physics term
    swamp the normalized data term. Pass the per-axis velocity standard
    deviation to get a comparable scale.
    """
    pos = states[..., 0:3]
    vel = states[..., 3:6]
    pos_dot_fd = (pos[:, 1:] - pos[:, :-1]) / dt
    residual = pos_dot_fd - vel[:, :-1]
    scale_t = _as_scale(scale, residual)
    if scale_t is not None:
        residual = residual / scale_t
    return F.mse_loss(residual, torch.zeros_like(residual))


def velocity_direction_loss(states: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Penalize disagreement between displacement direction and velocity direction.

    This complements the kinematic residual: the residual constrains magnitude
    and vector equality, while this term focuses on where the trajectory is
    heading. It is computed in physical units after inverse normalization.
    """
    if states.shape[1] < 2 or states.shape[-1] < 6:
        return states.new_tensor(0.0)
    pos = states[..., 0:3]
    vel = states[..., 3:6]
    displacement = pos[:, 1:, :] - pos[:, :-1, :]
    disp_norm = torch.linalg.norm(displacement, dim=-1, keepdim=True)
    vel_norm = torch.linalg.norm(vel[:, :-1, :], dim=-1, keepdim=True)
    valid = (disp_norm.squeeze(-1) > eps) & (vel_norm.squeeze(-1) > eps)
    if not torch.any(valid):
        return states.new_tensor(0.0)
    disp_dir = displacement / disp_norm.clamp_min(eps)
    vel_dir = vel[:, :-1, :] / vel_norm.clamp_min(eps)
    cosine_error = 1.0 - torch.sum(disp_dir * vel_dir, dim=-1)
    return torch.mean(cosine_error[valid])


def smoothness_loss(states: torch.Tensor, scale: torch.Tensor | float | None = None) -> torch.Tensor:
    """Penalize second-order variation of the predicted states.

    With ``scale=None`` the term keeps its legacy form in whatever space
    ``states`` lives in. Because the legacy call sites pass normalized states,
    the raw second difference is order 1e-4 and the term was effectively inert
    (which is why LSTM-Smooth and LSTM scored identically). Passing a
    characteristic per-step displacement makes the weight meaningful.
    """
    if states.shape[1] < 3:
        return states.new_tensor(0.0)
    second_diff = states[:, 2:] - 2.0 * states[:, 1:-1] + states[:, :-2]
    scale_t = _as_scale(scale, second_diff)
    if scale_t is not None:
        second_diff = second_diff / scale_t
    return F.mse_loss(second_diff, torch.zeros_like(second_diff))


def state_mse(pred_states: torch.Tensor, true_states: torch.Tensor, normalizer: Normalizer | None = None) -> torch.Tensor:
    if normalizer is not None:
        pred_states = normalizer.inverse_tensor(pred_states)
        true_states = normalizer.inverse_tensor(true_states)
    return F.mse_loss(pred_states, true_states)


def state_rmse(pred_states: torch.Tensor, true_states: torch.Tensor, normalizer: Normalizer | None = None) -> torch.Tensor:
    return torch.sqrt(state_mse(pred_states, true_states, normalizer=normalizer))


def state_mae(pred_states: torch.Tensor, true_states: torch.Tensor, normalizer: Normalizer | None = None) -> torch.Tensor:
    if normalizer is not None:
        pred_states = normalizer.inverse_tensor(pred_states)
        true_states = normalizer.inverse_tensor(true_states)
    return F.l1_loss(pred_states, true_states)


def position_mae_for_time_ranges(
    pred_states: torch.Tensor,
    true_states: torch.Tensor,
    dt: float,
    ranges: list[dict] | list[tuple[float, float, str]],
    normalizer: Normalizer | None = None,
) -> dict[str, torch.Tensor]:
    """Compute position MAE for configured prediction-time ranges.

    Prediction step ``k`` is treated as time ``(k + 1) * dt``. Each range uses
    ``start < t <= end`` so ranges like ``0-5`` and ``5-10`` do not overlap.
    """
    if normalizer is not None:
        pred_states = normalizer.inverse_tensor(pred_states)
        true_states = normalizer.inverse_tensor(true_states)

    horizon = pred_states.shape[1]
    times = torch.arange(1, horizon + 1, device=pred_states.device, dtype=pred_states.dtype) * float(dt)
    result: dict[str, torch.Tensor] = {}
    for item in ranges:
        if isinstance(item, dict):
            start = float(item["start"])
            end = float(item["end"])
            label = str(item.get("label", f"{start:g}_{end:g}s"))
        else:
            start = float(item[0])
            end = float(item[1])
            label = str(item[2])
        mask = (times > start) & (times <= end)
        key = "pos_mae_" + label.replace("-", "_").replace(" ", "").replace(".", "p")
        if not torch.any(mask):
            result[key] = pred_states.new_tensor(float("nan"))
            continue
        result[key] = torch.mean(torch.abs(pred_states[:, mask, 0:3] - true_states[:, mask, 0:3]))
    return result


def state_mape(pred_states: torch.Tensor, true_states: torch.Tensor, normalizer: Normalizer | None = None, eps: float = 1e-6) -> torch.Tensor:
    if normalizer is not None:
        pred_states = normalizer.inverse_tensor(pred_states)
        true_states = normalizer.inverse_tensor(true_states)
    denom = torch.where(torch.abs(true_states) < eps, torch.full_like(true_states, eps), true_states)
    return torch.mean(torch.abs((pred_states - true_states) / denom)) * 100.0


def physics_residual_scales(cfg: dict, normalizer: Normalizer | None) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Return ``(velocity_scale, acceleration_scale)`` for residual normalization.

    Without this the physics term is expressed in m/s (order 1e2 at
    initialization) while the data term is expressed in normalized units
    (order 1e-2), so any fixed weight either kills the physics term or lets it
    dominate and freeze the trajectory.
    """
    physics_cfg = cfg.get("physics", {})
    if not physics_cfg.get("normalize_residual", True):
        return None, None
    dt = float(cfg["data"].get("effective_dt", cfg["data"]["dt"]))
    explicit = physics_cfg.get("residual_scale")
    if explicit is not None:
        scale = torch.as_tensor(explicit, dtype=torch.float32).reshape(-1)
        return scale, scale / dt
    if normalizer is None or len(normalizer.std) < 6:
        return None, None
    vel_scale = torch.as_tensor(normalizer.std[3:6], dtype=torch.float32).reshape(-1)
    return vel_scale, vel_scale / dt


def goal_endpoint_loss(
    goal_offset: torch.Tensor,
    anchor: torch.Tensor,
    true_states: torch.Tensor,
    normalizer: Normalizer | None,
    goal_m: float,
) -> torch.Tensor:
    """MSE between the predicted horizon endpoint and the true one.

    ``goal_offset`` is the model's anchor-relative endpoint in normalized
    units; the target is rebuilt from the last ground-truth step. The error is
    rescaled to ``goal_m`` meters before squaring so the head gets a usable
    gradient despite the airspace-scale position normalizer.
    """

    if normalizer is None or len(normalizer.std) < 3:
        return goal_offset.new_tensor(0.0)
    target_offset = true_states[:, -1, 0:3] - anchor
    err = goal_offset - target_offset
    scale = torch.as_tensor(
        [normalizer.std[0] / goal_m, normalizer.std[1] / goal_m, 1.0],
        dtype=err.dtype,
        device=err.device,
    )
    return (err * scale).pow(2).mean()


def total_loss(
    pred_states: torch.Tensor,
    true_states: torch.Tensor,
    pred_thrust: torch.Tensor,
    cfg: dict,
    normalizer: Normalizer | None = None,
    return_float_parts: bool = True,
    lambda_phy: float | None = None,
    aux: dict[str, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, dict[str, float | torch.Tensor]]:
    dt = float(cfg["data"].get("effective_dt", cfg["data"]["dt"]))
    gain = channel_loss_gains(cfg, normalizer, pred_states)
    data = weighted_state_mse(pred_states, true_states, cfg["loss"], gain=gain)
    physics_states = normalizer.inverse_tensor(pred_states) if normalizer is not None else pred_states
    vel_scale, accel_scale = physics_residual_scales(cfg, normalizer)
    if cfg["physics"].get("model", "quadrotor") == "kinematic":
        physics = kinematic_physics_loss(physics_states, dt=dt, scale=vel_scale)
    else:
        physics = pinn_physics_loss(
            physics_states,
            pred_thrust,
            dt=dt,
            mass=cfg["physics"]["mass"],
            gravity=cfg["physics"]["gravity"],
            pos_scale=vel_scale,
            accel_scale=accel_scale,
        )
    direction = velocity_direction_loss(physics_states)
    if str(cfg["loss"].get("smoothness_space", "normalized")).lower() == "physical":
        smooth_scale = None if vel_scale is None else vel_scale * dt
        smooth = smoothness_loss(physics_states, scale=smooth_scale)
    else:
        smooth = smoothness_loss(pred_states)
    weight = cfg["loss"]["lambda_phy"] if lambda_phy is None else float(lambda_phy)
    goal = pred_states.new_tensor(0.0)
    aux = aux or {}
    if "goal_offset" in aux and "anchor" in aux:
        goal_m = float(cfg.get("loss", {}).get("maneuver_scale", {}).get("goal_m", 200.0))
        goal = goal_endpoint_loss(
            aux["goal_offset"], aux["anchor"], true_states, normalizer, goal_m
        )
        goal = float(cfg["loss"].get("goal_weight", 0.2)) * goal
    total = (
        data
        + weight * physics
        + goal
        + cfg["loss"].get("lambda_direction", 0.0) * direction
        + cfg["loss"]["lambda_smooth"] * smooth
    )
    if not return_float_parts:
        return total, {
            "loss": total.detach(),
            "data": data.detach(),
            "physics": physics.detach(),
            "goal": goal.detach(),
            "direction": direction.detach(),
            "smooth": smooth.detach(),
            "lambda_phy": total.new_tensor(weight),
        }
    return total, {
        "loss": float(total.detach().cpu()),
        "data": float(data.detach().cpu()),
        "physics": float(physics.detach().cpu()),
        "goal": float(goal.detach().cpu()),
        "direction": float(direction.detach().cpu()),
        "smooth": float(smooth.detach().cpu()),
        "lambda_phy": float(weight),
    }
