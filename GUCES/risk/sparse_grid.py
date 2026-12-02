from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np

from .ellipsoid import chi2_threshold_3d, ellipsoid_axes, ensure_positive_definite, mahalanobis_distance_squared


def _as_voxel_size(voxel_size: float | Iterable[float]) -> np.ndarray:
    arr = np.asarray(voxel_size, dtype=float)
    if arr.ndim == 0:
        arr = np.repeat(float(arr), 3)
    if arr.shape != (3,):
        raise ValueError("voxel_size must be a float or shape [3]")
    if np.any(arr <= 0):
        raise ValueError("voxel_size values must be positive")
    return arr


def world_to_grid_indices(points: np.ndarray, grid_origin: np.ndarray, voxel_size: float | Iterable[float]) -> np.ndarray:
    """Convert world coordinates to integer sparse-grid voxel indices."""
    points = np.asarray(points, dtype=float)
    origin = np.asarray(grid_origin, dtype=float).reshape(3)
    voxel = _as_voxel_size(voxel_size)
    return np.floor((points - origin) / voxel).astype(np.int64)


def grid_indices_to_centers(indices: np.ndarray, grid_origin: np.ndarray, voxel_size: float | Iterable[float]) -> np.ndarray:
    """Convert integer sparse-grid voxel indices to world-space voxel centers."""
    indices = np.asarray(indices, dtype=np.int64)
    origin = np.asarray(grid_origin, dtype=float).reshape(3)
    voxel = _as_voxel_size(voxel_size)
    return origin + (indices.astype(float) + 0.5) * voxel


def _gaussian_density(points: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> np.ndarray:
    cov = ensure_positive_definite(cov)
    d2 = mahalanobis_distance_squared(points, mean, cov).reshape(-1)
    det = max(float(np.linalg.det(cov)), 1e-30)
    norm = 1.0 / np.sqrt(((2.0 * np.pi) ** 3) * det)
    return norm * np.exp(-0.5 * d2)


def create_sparse_probability_grid(
    mean: np.ndarray,
    cov: np.ndarray,
    voxel_size: float | Iterable[float],
    confidence: float = 0.99,
    grid_origin: np.ndarray | None = None,
    normalize: bool = False,
) -> dict[str, Any]:
    """Map a truncated 3D Gaussian ellipsoid into a sparse probability voxel grid.

    Args:
        mean: Ellipsoid center with shape ``[3]``.
        cov: Covariance matrix with shape ``[3, 3]``.
        voxel_size: Scalar size or ``[dx, dy, dz]``.
        confidence: Ellipsoid confidence level used for truncation.
        grid_origin: Shared global grid origin. Defaults to ``[0, 0, 0]``.
        normalize: If true, renormalize retained voxel probabilities to one.

    Returns:
        Sparse grid dictionary with indices, centers, probabilities, densities,
        mean, cov, voxel_size, grid_origin, and confidence.
    """
    mean = np.asarray(mean, dtype=float).reshape(3)
    cov = ensure_positive_definite(cov)
    voxel = _as_voxel_size(voxel_size)
    origin = np.zeros(3, dtype=float) if grid_origin is None else np.asarray(grid_origin, dtype=float).reshape(3)
    threshold = chi2_threshold_3d(confidence)

    axes = ellipsoid_axes(mean, cov, confidence)
    directions = np.asarray(axes["directions"], dtype=float)
    lengths = np.asarray(axes["axis_lengths"], dtype=float)
    abs_extent = np.sum(np.abs(directions) * lengths.reshape(1, 3), axis=1)
    lower = mean - abs_extent - voxel
    upper = mean + abs_extent + voxel

    min_idx = world_to_grid_indices(lower, origin, voxel)
    max_idx = world_to_grid_indices(upper, origin, voxel)
    ranges = [np.arange(min_idx[d], max_idx[d] + 1, dtype=np.int64) for d in range(3)]
    mesh = np.meshgrid(*ranges, indexing="ij")
    indices = np.stack([m.reshape(-1) for m in mesh], axis=1)
    centers = grid_indices_to_centers(indices, origin, voxel)

    d2 = mahalanobis_distance_squared(centers, mean, cov).reshape(-1)
    mask = d2 <= threshold
    indices = indices[mask]
    centers = centers[mask]
    densities = _gaussian_density(centers, mean, cov)
    probabilities = densities * float(np.prod(voxel))

    point_mass_fallback = False
    if indices.size == 0:
        # Sub-voxel ellipsoid: no voxel centre falls inside the truncation
        # ellipsoid (e.g. sigma_cal ~ 0.2 m on a 1 m quadrature grid), so the
        # naive construction would silently drop ALL probability mass and the
        # overlap integral would report P_c = 0 for a pair that is inside the
        # conflict band.  Place the truncated mass in the voxel containing the
        # mean -- exact point-mass quadrature whenever the confidence support
        # spans less than one voxel, which is precisely when this branch fires.
        point_mass_fallback = True
        indices = np.floor((mean - origin) / voxel).astype(np.int64).reshape(1, 3)
        centers = origin + (indices.astype(float) + 0.5) * voxel
        probabilities = np.array([confidence], dtype=float)
        densities = probabilities / float(np.prod(voxel))

    if normalize and probabilities.size:
        total = float(np.sum(probabilities))
        if total > 0:
            probabilities = probabilities / total

    return {
        "indices": indices.astype(np.int64),
        "centers": centers.astype(float),
        "probabilities": probabilities.astype(float),
        "densities": densities.astype(float),
        "mean": mean.astype(float),
        "cov": cov.astype(float),
        "voxel_size": voxel.astype(float),
        "grid_origin": origin.astype(float),
        "confidence": float(confidence),
        "point_mass_fallback": bool(point_mass_fallback),
    }


def sparse_grid_to_dict(grid: dict[str, Any]) -> dict[tuple[int, int, int], float]:
    """Convert a sparse probability grid to ``{(ix, iy, iz): probability}``."""
    indices = np.asarray(grid["indices"], dtype=np.int64)
    probabilities = np.asarray(grid["probabilities"], dtype=float)
    return {tuple(map(int, idx)): float(prob) for idx, prob in zip(indices, probabilities)}


def merge_uav_grids(grids: list[dict[str, Any]]) -> dict[str, Any]:
    """Validate and concatenate sparse grids from multiple UAVs at one time step."""
    if not grids:
        raise ValueError("grids must not be empty")
    origin = np.asarray(grids[0]["grid_origin"], dtype=float)
    voxel = np.asarray(grids[0]["voxel_size"], dtype=float)
    for grid in grids[1:]:
        if not np.allclose(origin, grid["grid_origin"]) or not np.allclose(voxel, grid["voxel_size"]):
            raise ValueError("All grids must share the same grid_origin and voxel_size")
    return {
        "indices": np.concatenate([g["indices"] for g in grids], axis=0),
        "centers": np.concatenate([g["centers"] for g in grids], axis=0),
        "probabilities": np.concatenate([g["probabilities"] for g in grids], axis=0),
        "grid_origin": origin,
        "voxel_size": voxel,
        "num_grids": len(grids),
    }

