from __future__ import annotations

import numpy as np

from risk.sparse_grid import (
    create_sparse_probability_grid,
    grid_indices_to_centers,
    merge_uav_grids,
    world_to_grid_indices,
)


def test_sparse_grid_probability_mass_and_center_weight() -> None:
    mean = np.array([0.0, 0.0, 0.0])
    cov = np.diag([4.0, 1.0, 0.5])
    grid = create_sparse_probability_grid(mean, cov, voxel_size=0.25, confidence=0.99, normalize=False)

    prob_sum = float(np.sum(grid["probabilities"]))
    assert 0.90 <= prob_sum <= 1.05

    distances = np.linalg.norm(grid["centers"] - mean, axis=1)
    center_prob = float(grid["probabilities"][np.argmin(distances)])
    boundary_prob = float(grid["probabilities"][np.argmax(distances)])
    assert center_prob > boundary_prob


def test_world_grid_index_center_roundtrip_and_merge_alignment() -> None:
    origin = np.array([-10.0, -10.0, -2.0])
    voxel = np.array([1.0, 2.0, 0.5])
    points = np.array([[-9.5, -9.0, -1.75], [0.2, 3.9, 2.1]])
    indices = world_to_grid_indices(points, origin, voxel)
    centers = grid_indices_to_centers(indices, origin, voxel)
    roundtrip = world_to_grid_indices(centers, origin, voxel)
    assert np.array_equal(indices, roundtrip)

    grid_a = create_sparse_probability_grid(np.array([0.0, 0.0, 0.0]), np.eye(3), voxel, grid_origin=origin)
    grid_b = create_sparse_probability_grid(np.array([2.0, 0.0, 0.0]), np.eye(3), voxel, grid_origin=origin)
    merged = merge_uav_grids([grid_a, grid_b])
    assert merged["indices"].shape[1] == 3
    assert merged["num_grids"] == 2

