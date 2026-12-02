from __future__ import annotations

import numpy as np

from risk.grid_conflict import (
    batch_grid_conflict_probability,
    neighbor_offsets_within_distance,
    pairwise_conflict_probability_grid,
)
from risk.sparse_grid import create_sparse_probability_grid


def _grid(mean, cov=None, voxel_size=1.0, origin=None):
    return create_sparse_probability_grid(
        np.asarray(mean, dtype=float),
        np.eye(3) if cov is None else cov,
        voxel_size=voxel_size,
        confidence=0.99,
        grid_origin=np.zeros(3) if origin is None else np.asarray(origin, dtype=float),
        normalize=False,
    )


def test_far_distance_conflict_probability_near_zero() -> None:
    grid_a = _grid([0.0, 0.0, 0.0])
    grid_b = _grid([100.0, 100.0, 0.0])
    pc = pairwise_conflict_probability_grid(grid_a, grid_b, safety_distance=2.0)
    assert pc < 1e-6


def test_high_overlap_conflict_probability_is_large() -> None:
    grid_a = _grid([0.0, 0.0, 0.0], voxel_size=0.5)
    grid_b = _grid([0.1, 0.0, 0.0], voxel_size=0.5)
    pc = pairwise_conflict_probability_grid(grid_a, grid_b, safety_distance=3.0)
    assert pc > 0.5


def test_neighbor_safety_distance_detects_adjacent_voxels() -> None:
    offsets = neighbor_offsets_within_distance(np.array([1.0, 1.0, 1.0]), safety_distance=1.01)
    assert (1, 0, 0) in offsets

    grid_a = {
        "indices": np.array([[0, 0, 0]], dtype=np.int64),
        "centers": np.array([[0.5, 0.5, 0.5]], dtype=float),
        "probabilities": np.array([0.4]),
        "densities": np.array([0.4]),
        "voxel_size": np.array([1.0, 1.0, 1.0]),
        "grid_origin": np.zeros(3),
    }
    grid_b = {
        "indices": np.array([[1, 0, 0]], dtype=np.int64),
        "centers": np.array([[1.5, 0.5, 0.5]], dtype=float),
        "probabilities": np.array([0.5]),
        "densities": np.array([0.5]),
        "voxel_size": np.array([1.0, 1.0, 1.0]),
        "grid_origin": np.zeros(3),
    }
    pc = pairwise_conflict_probability_grid(grid_a, grid_b, safety_distance=1.01)
    assert pc > 0.0


def test_batch_grid_conflict_probability_shape() -> None:
    uav_grids_by_time = {
        0: [_grid([0.0, 0.0, 0.0]), _grid([1.0, 0.0, 0.0])],
        1: [_grid([0.0, 0.5, 0.0]), _grid([1.0, 0.5, 0.0])],
        2: [_grid([20.0, 0.0, 0.0]), _grid([21.0, 0.0, 0.0])],
    }
    result = batch_grid_conflict_probability(uav_grids_by_time, safety_distance=2.0)
    assert set(result) == {(0, 1), (0, 2), (1, 2)}
    for series in result.values():
        assert series.shape == (2,)

