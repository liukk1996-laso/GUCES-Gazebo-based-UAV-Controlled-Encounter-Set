from __future__ import annotations

import numpy as np

from risk.ellipsoid import (
    build_model_covariance,
    build_motion_covariance,
    build_total_covariance,
    ellipsoid_axes,
)


def test_build_model_covariance_supports_rmse_mse_and_covariance() -> None:
    rmse = np.array([[1.0, 2.0, 3.0]])
    mse = np.array([[1.0, 4.0, 9.0]])
    cov = np.diag([1.0, 4.0, 9.0])[None, :, :]

    cov_from_rmse = build_model_covariance(rmse_by_horizon=rmse)
    cov_from_mse = build_model_covariance(mse_by_horizon=mse)
    cov_from_cov = build_model_covariance(cov_by_horizon=cov)

    assert np.allclose(cov_from_rmse, cov)
    assert np.allclose(cov_from_mse, cov)
    assert np.allclose(cov_from_cov, cov)


def test_larger_model_covariance_increases_ellipsoid_axis_lengths() -> None:
    motion_cov = build_motion_covariance(np.array([5.0, 0.0, 0.0]), horizon=1, dt=1.0)
    small_model_cov = build_model_covariance(rmse_by_horizon=np.array([[1.0, 1.0, 1.0]]))[0]
    large_model_cov = build_model_covariance(rmse_by_horizon=np.array([[3.0, 3.0, 3.0]]))[0]

    small_total = build_total_covariance(small_model_cov, motion_cov)
    large_total = build_total_covariance(large_model_cov, motion_cov)

    small_axes = ellipsoid_axes(np.zeros(3), small_total, confidence=0.95)["axis_lengths"]
    large_axes = ellipsoid_axes(np.zeros(3), large_total, confidence=0.95)["axis_lengths"]

    assert np.all(large_axes > small_axes)


def test_horizon_increasing_rmse_increases_later_ellipsoid_size() -> None:
    rmse_by_horizon = np.array(
        [
            [1.0, 1.0, 0.5],
            [2.0, 2.0, 1.0],
            [4.0, 4.0, 2.0],
        ]
    )
    model_covs = build_model_covariance(rmse_by_horizon=rmse_by_horizon)
    motion_covs = [
        build_motion_covariance(np.array([6.0, 0.0, 1.0]), horizon=k + 1, dt=1.0)
        for k in range(3)
    ]
    max_axes = []
    for k in range(3):
        total = build_total_covariance(model_covs[k], motion_covs[k])
        axes = ellipsoid_axes(np.zeros(3), total, confidence=0.95)["axis_lengths"]
        max_axes.append(float(np.max(axes)))

    assert max_axes[1] > max_axes[0]
    assert max_axes[2] > max_axes[1]


def test_horizontal_speed_increases_parallel_motion_uncertainty() -> None:
    slow = build_motion_covariance(np.array([1.0, 0.0, 0.0]), horizon=5, dt=1.0)
    fast = build_motion_covariance(np.array([10.0, 0.0, 0.0]), horizon=5, dt=1.0)

    assert fast[0, 0] > slow[0, 0]

