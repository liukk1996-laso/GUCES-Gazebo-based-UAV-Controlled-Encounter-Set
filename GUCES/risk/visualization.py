from __future__ import annotations

from typing import Any

import numpy as np

from .ellipsoid import ellipsoid_axes


def _get_axes3d():
    import matplotlib.pyplot as plt

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    return fig, ax


def plot_trajectory_with_ellipsoids(
    pred_traj: np.ndarray,
    covariances: np.ndarray,
    confidence: float = 0.95,
    every: int = 1,
):
    """Plot a predicted 3D trajectory and covariance ellipsoids."""
    fig, ax = _get_axes3d()
    pred = np.asarray(pred_traj, dtype=float)
    covs = np.asarray(covariances, dtype=float)
    ax.plot(pred[:, 0], pred[:, 1], pred[:, 2], marker="o", label="prediction")

    u = np.linspace(0.0, 2.0 * np.pi, 24)
    v = np.linspace(0.0, np.pi, 12)
    sphere = np.stack(
        [np.outer(np.cos(u), np.sin(v)), np.outer(np.sin(u), np.sin(v)), np.outer(np.ones_like(u), np.cos(v))],
        axis=0,
    ).reshape(3, -1)

    for k in range(0, len(pred), max(1, every)):
        axes = ellipsoid_axes(pred[k, :3], covs[k], confidence=confidence)
        transformed = axes["directions"] @ (np.asarray(axes["axis_lengths"]).reshape(3, 1) * sphere)
        pts = transformed + pred[k, :3].reshape(3, 1)
        x = pts[0].reshape(len(u), len(v))
        y = pts[1].reshape(len(u), len(v))
        z = pts[2].reshape(len(u), len(v))
        ax.plot_wireframe(x, y, z, alpha=0.25, linewidth=0.5)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.legend()
    return fig, ax


def plot_sparse_probability_grid(grid: dict[str, Any], probability_threshold: float | None = None):
    """Plot sparse probability voxels with color proportional to probability."""
    fig, ax = _get_axes3d()
    centers = np.asarray(grid["centers"], dtype=float)
    probs = np.asarray(grid["probabilities"], dtype=float)
    if probability_threshold is not None:
        mask = probs >= probability_threshold
        centers = centers[mask]
        probs = probs[mask]
    scatter = ax.scatter(centers[:, 0], centers[:, 1], centers[:, 2], c=probs, s=12, cmap="viridis")
    fig.colorbar(scatter, ax=ax, label="voxel probability")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    return fig, ax


def plot_multi_uav_grids(grids_at_t: list[dict[str, Any]]):
    """Plot sparse probability grids for multiple UAVs at a single time step."""
    fig, ax = _get_axes3d()
    for idx, grid in enumerate(grids_at_t):
        centers = np.asarray(grid["centers"], dtype=float)
        probs = np.asarray(grid["probabilities"], dtype=float)
        sizes = 10.0 + 80.0 * probs / max(float(np.max(probs)), 1e-12)
        ax.scatter(centers[:, 0], centers[:, 1], centers[:, 2], s=sizes, alpha=0.35, label=f"UAV {idx}")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.legend()
    return fig, ax

