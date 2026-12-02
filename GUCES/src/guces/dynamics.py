from __future__ import annotations

import torch


def rotation_body_to_world(roll: torch.Tensor, pitch: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    cr, sr = torch.cos(roll), torch.sin(roll)
    cp, sp = torch.cos(pitch), torch.sin(pitch)
    cy, sy = torch.cos(yaw), torch.sin(yaw)

    row0 = torch.stack([cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], dim=-1)
    row1 = torch.stack([sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], dim=-1)
    row2 = torch.stack([-sp, cp * sr, cp * cr], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def quadrotor_acceleration(
    state: torch.Tensor,
    thrust: torch.Tensor,
    mass: float,
    gravity: float,
) -> torch.Tensor:
    roll = state[..., 6]
    pitch = state[..., 7]
    yaw = state[..., 8]
    rot = rotation_body_to_world(roll, pitch, yaw)
    thrust_body = torch.zeros(*state.shape[:-1], 3, device=state.device, dtype=state.dtype)
    thrust_body[..., 2] = thrust.squeeze(-1)
    accel = torch.matmul(rot, thrust_body.unsqueeze(-1)).squeeze(-1) / mass
    accel[..., 2] = accel[..., 2] - gravity
    return accel


def physics_residuals(
    states: torch.Tensor,
    thrust: torch.Tensor,
    dt: float,
    mass: float,
    gravity: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    pos = states[..., 0:3]
    vel = states[..., 3:6]

    pos_dot_fd = (pos[:, 1:] - pos[:, :-1]) / dt
    vel_dot_fd = (vel[:, 1:] - vel[:, :-1]) / dt

    pos_residual = pos_dot_fd - vel[:, :-1]
    accel_model = quadrotor_acceleration(states[:, :-1], thrust[:, :-1], mass=mass, gravity=gravity)
    vel_residual = vel_dot_fd - accel_model
    return pos_residual, vel_residual
