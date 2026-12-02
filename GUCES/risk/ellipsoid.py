from __future__ import annotations

from typing import Any

import numpy as np


CHI2_3D_THRESHOLDS = {
    0.90: 6.251,
    0.95: 7.815,
    0.99: 11.345,
}


def chi2_threshold_3d(confidence: float) -> float:
    """Return the chi-square threshold for a 3D Gaussian confidence ellipsoid."""
    try:
        from scipy.stats import chi2  # type: ignore

        return float(chi2.ppf(confidence, df=3))
    except Exception:
        rounded = round(float(confidence), 2)
        if rounded in CHI2_3D_THRESHOLDS:
            return CHI2_3D_THRESHOLDS[rounded]
        keys = np.array(sorted(CHI2_3D_THRESHOLDS), dtype=float)
        nearest = float(keys[np.argmin(np.abs(keys - confidence))])
        return CHI2_3D_THRESHOLDS[nearest]


def ensure_positive_definite(cov: np.ndarray, min_eigenvalue: float = 1e-9, max_tries: int = 8) -> np.ndarray:
    """Return a symmetric positive-definite 3x3 covariance matrix.

    Args:
        cov: Matrix with shape ``[3, 3]``.
        min_eigenvalue: Minimum accepted eigenvalue before adding jitter.
        max_tries: Maximum diagonal jitter attempts.

    Returns:
        Stabilized covariance matrix with shape ``[3, 3]``.
    """
    cov = np.asarray(cov, dtype=float)
    if cov.shape != (3, 3):
        raise ValueError(f"cov must have shape [3, 3], got {cov.shape}")
    cov = 0.5 * (cov + cov.T)
    cov = np.nan_to_num(cov, nan=0.0, posinf=1e9, neginf=0.0)

    jitter = min_eigenvalue
    for _ in range(max_tries):
        eigvals = np.linalg.eigvalsh(cov)
        if np.all(eigvals > min_eigenvalue):
            return cov
        cov = cov + np.eye(3) * (jitter - float(np.min(eigvals)) + min_eigenvalue)
        jitter *= 10.0
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals, min_eigenvalue)
    return eigvecs @ np.diag(eigvals) @ eigvecs.T


def build_model_covariance(
    error_by_horizon: np.ndarray | None = None,
    *,
    rmse_by_horizon: np.ndarray | None = None,
    mse_by_horizon: np.ndarray | None = None,
    cov_by_horizon: np.ndarray | None = None,
    input_type: str = "rmse",
) -> np.ndarray:
    """Build per-horizon PINN+LSTM prediction-error covariance.

    Prefer one covariance per prediction step because short-horizon and
    long-horizon prediction errors usually have different scales.

    Args:
        error_by_horizon: Backward-compatible positional input. With shape
            ``[horizon, 3]`` it is interpreted according to ``input_type``;
            with shape ``[horizon, 3, 3]`` it is interpreted as covariance.
        rmse_by_horizon: RMSE values with shape ``[horizon, 3]``.
        mse_by_horizon: MSE values with shape ``[horizon, 3]``.
        cov_by_horizon: Full covariance matrices with shape ``[horizon, 3, 3]``.
        input_type: Type of ``error_by_horizon`` when a 2D array is supplied:
            ``"rmse"``, ``"mse"``, or ``"cov"``.

    Returns:
        Covariance array with shape ``[horizon, 3, 3]``.
    """
    provided = [
        value is not None
        for value in (error_by_horizon, rmse_by_horizon, mse_by_horizon, cov_by_horizon)
    ]
    if sum(provided) != 1:
        raise ValueError("Provide exactly one of error_by_horizon, rmse_by_horizon, mse_by_horizon, or cov_by_horizon")

    if rmse_by_horizon is not None:
        arr = np.asarray(rmse_by_horizon, dtype=float)
        mode = "rmse"
    elif mse_by_horizon is not None:
        arr = np.asarray(mse_by_horizon, dtype=float)
        mode = "mse"
    elif cov_by_horizon is not None:
        arr = np.asarray(cov_by_horizon, dtype=float)
        mode = "cov"
    else:
        arr = np.asarray(error_by_horizon, dtype=float)
        mode = input_type.lower()

    if arr.ndim == 1 and arr.shape[0] == 3:
        arr = arr[None, :]
    if arr.ndim == 2 and arr.shape[1] == 3 and mode == "rmse":
        return np.stack([ensure_positive_definite(np.diag(row**2)) for row in arr], axis=0)
    if arr.ndim == 2 and arr.shape[1] == 3 and mode == "mse":
        return np.stack([ensure_positive_definite(np.diag(np.maximum(row, 0.0))) for row in arr], axis=0)
    if mode == "cov" and arr.ndim == 2 and arr.shape == (3, 3):
        arr = arr[None, :, :]
    if arr.ndim == 2 and arr.shape[1] == 3:
        raise ValueError("2D model error input requires input_type='rmse' or input_type='mse'")
    if arr.ndim == 3 and arr.shape[1:] == (3, 3):
        return np.stack([ensure_positive_definite(cov) for cov in arr], axis=0)
    raise ValueError("Model covariance input must have shape [horizon, 3] or [horizon, 3, 3]")


def _motion_basis_from_velocity(velocity: np.ndarray) -> np.ndarray:
    horizontal = np.asarray([velocity[0], velocity[1], 0.0], dtype=float)
    speed_xy = float(np.linalg.norm(horizontal[:2]))
    if speed_xy < 1e-6:
        e_parallel = np.array([1.0, 0.0, 0.0])
    else:
        e_parallel = horizontal / speed_xy
    e_z = np.array([0.0, 0.0, 1.0])
    e_perp = np.cross(e_z, e_parallel)
    e_perp = e_perp / max(np.linalg.norm(e_perp), 1e-12)
    return np.column_stack([e_parallel, e_perp, e_z])


def build_motion_covariance(
    velocity: np.ndarray,
    horizon: int,
    dt: float,
    params: dict[str, Any] | None = None,
) -> np.ndarray:
    """Build directional motion covariance along the current UAV velocity.

    Args:
        velocity: Current velocity vector with shape ``[3]``.
        horizon: Zero-based or one-based prediction step index.
        dt: Time step in seconds.
        params: Optional parameters controlling uncertainty growth:
            ``parallel_base``, ``perp_base``, ``z_base``, ``parallel_rate``,
            ``perp_rate``, ``z_rate``, ``min_speed``.

    Returns:
        Motion covariance matrix with shape ``[3, 3]``.
    """
    params = params or {}
    velocity = np.asarray(velocity, dtype=float).reshape(3)
    horizontal_speed = max(float(np.linalg.norm(velocity[:2])), float(params.get("min_horizontal_speed", 0.0)))
    vertical_speed = abs(float(velocity[2]))
    t = max(float(horizon), 1.0) * float(dt)

    sigma_parallel = (
        float(params.get("parallel_base", 0.5))
        + float(params.get("parallel_speed_rate", params.get("parallel_rate", 0.15))) * horizontal_speed * t
        + float(params.get("parallel_time_rate", 0.0)) * t
    )
    sigma_perp = (
        float(params.get("perp_base", 0.5))
        + float(params.get("perp_maneuver_rate", params.get("perp_rate", 0.08))) * horizontal_speed * t
        + float(params.get("perp_time_rate", 0.0)) * t
    )
    sigma_z = (
        float(params.get("z_base", 0.3))
        + float(params.get("z_speed_rate", params.get("z_rate", 0.04))) * vertical_speed * t
        + float(params.get("z_climb_rate", 0.03)) * t
    )

    local_cov = np.diag([sigma_parallel**2, sigma_perp**2, sigma_z**2])
    rotation = _motion_basis_from_velocity(velocity)
    return ensure_positive_definite(rotation @ local_cov @ rotation.T)


def build_total_covariance(
    model_cov: np.ndarray,
    motion_cov: np.ndarray,
    phys_residual: np.ndarray | float | None = None,
    obs_cov: np.ndarray | None = None,
    safety_cov: np.ndarray | None = None,
    params: dict[str, Any] | None = None,
) -> np.ndarray:
    """Fuse covariance terms as model + motion + observation + safety + physics."""
    params = params or {}
    total = np.asarray(model_cov, dtype=float) + np.asarray(motion_cov, dtype=float)

    if phys_residual is not None:
        residual = np.asarray(phys_residual, dtype=float)
        scale = float(params.get("phys_scale", 1.0))
        if residual.ndim == 0:
            total += np.eye(3) * float(residual**2) * scale
        else:
            residual = residual.reshape(-1)
            if residual.size >= 3:
                total += np.diag(residual[:3] ** 2) * scale
            else:
                total += np.eye(3) * float(np.mean(residual**2)) * scale
    if obs_cov is not None:
        total += np.asarray(obs_cov, dtype=float)
    if safety_cov is not None:
        total += np.asarray(safety_cov, dtype=float)
    elif "safety_sigma" in params:
        sigma = float(params["safety_sigma"])
        total += np.eye(3) * sigma**2
    return ensure_positive_definite(total)


def mahalanobis_distance_squared(points: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Compute squared Mahalanobis distance from points to a 3D Gaussian mean."""
    points = np.asarray(points, dtype=float)
    mean = np.asarray(mean, dtype=float).reshape(3)
    cov = ensure_positive_definite(cov)
    diff = points.reshape(-1, 3) - mean
    solved = np.linalg.solve(cov, diff.T).T
    d2 = np.sum(diff * solved, axis=1)
    return d2.reshape(points.shape[:-1])


def ellipsoid_axes(mean: np.ndarray, cov: np.ndarray, confidence: float = 0.95) -> dict[str, np.ndarray | float]:
    """Return center, principal directions, and axis lengths of a probability ellipsoid."""
    mean = np.asarray(mean, dtype=float).reshape(3)
    cov = ensure_positive_definite(cov)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    threshold = chi2_threshold_3d(confidence)
    axes = np.sqrt(np.maximum(eigvals, 0.0) * threshold)
    return {
        "center": mean,
        "directions": eigvecs,
        "axis_lengths": axes,
        "confidence": float(confidence),
        "chi2_threshold": float(threshold),
    }
