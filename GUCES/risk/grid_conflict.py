from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np

from .sparse_grid import sparse_grid_to_dict


def neighbor_offsets_within_distance(voxel_size: float | np.ndarray, safety_distance: float) -> list[tuple[int, int, int]]:
    """Precompute voxel-index offsets whose center distances are within safety distance."""
    voxel = np.asarray(voxel_size, dtype=float)
    if voxel.ndim == 0:
        voxel = np.repeat(float(voxel), 3)
    if voxel.shape != (3,):
        raise ValueError("voxel_size must be a float or shape [3]")
    if safety_distance < 0:
        raise ValueError("safety_distance must be non-negative")

    max_offsets = np.ceil(float(safety_distance) / voxel).astype(int)
    offsets: list[tuple[int, int, int]] = []
    for ix in range(-max_offsets[0], max_offsets[0] + 1):
        for iy in range(-max_offsets[1], max_offsets[1] + 1):
            for iz in range(-max_offsets[2], max_offsets[2] + 1):
                dist = float(np.linalg.norm(np.array([ix, iy, iz], dtype=float) * voxel))
                if dist <= float(safety_distance) + 1e-12:
                    offsets.append((ix, iy, iz))
    return offsets


def _check_grid_alignment(grid_i: dict[str, Any], grid_j: dict[str, Any]) -> None:
    if not np.allclose(grid_i["voxel_size"], grid_j["voxel_size"]):
        raise ValueError("grid_i and grid_j must use the same voxel_size")
    if not np.allclose(grid_i["grid_origin"], grid_j["grid_origin"]):
        raise ValueError("grid_i and grid_j must use the same grid_origin")


def pairwise_conflict_probability_grid(
    grid_i: dict[str, Any],
    grid_j: dict[str, Any],
    safety_distance: float,
) -> float:
    """Compute pairwise conflict probability using sparse-grid neighborhood overlap.

    ``P_c ~= sum_g P_i(g) * sum_{h in N_D(g)} P_j(h)``.
    """
    _check_grid_alignment(grid_i, grid_j)
    dict_j = sparse_grid_to_dict(grid_j)
    offsets = neighbor_offsets_within_distance(grid_i["voxel_size"], safety_distance)

    pc = 0.0
    for idx, prob_i in zip(np.asarray(grid_i["indices"], dtype=np.int64), np.asarray(grid_i["probabilities"], dtype=float)):
        base = tuple(map(int, idx))
        neighbor_mass = 0.0
        for off in offsets:
            key = (base[0] + off[0], base[1] + off[1], base[2] + off[2])
            neighbor_mass += dict_j.get(key, 0.0)
        pc += float(prob_i) * neighbor_mass
    return float(np.clip(pc, 0.0, 1.0))


def multi_uav_conflict_probability_grids(
    grids_at_t: list[dict[str, Any]],
    safety_distance: float,
) -> dict[tuple[int, int], float]:
    """Compute all pairwise grid conflict probabilities at one prediction time step."""
    result: dict[tuple[int, int], float] = {}
    for i, j in combinations(range(len(grids_at_t)), 2):
        result[(i, j)] = pairwise_conflict_probability_grid(grids_at_t[i], grids_at_t[j], safety_distance)
    return result


def batch_grid_conflict_probability(
    uav_grids_by_time: dict[int, list[dict[str, Any]]] | list[list[dict[str, Any]]],
    safety_distance: float,
) -> dict[tuple[int, int], np.ndarray]:
    """Compute pairwise conflict probability series for multiple UAVs and horizons.

    Args:
        uav_grids_by_time: ``uav_grids_by_time[uav_id][k] = sparse_grid``.
        safety_distance: Safety distance in world units.

    Returns:
        ``{(uav_i, uav_j): ndarray[horizon]}``.
    """
    if isinstance(uav_grids_by_time, dict):
        uav_ids = sorted(uav_grids_by_time)
        series = [uav_grids_by_time[uav_id] for uav_id in uav_ids]
    else:
        uav_ids = list(range(len(uav_grids_by_time)))
        series = uav_grids_by_time
    if len(series) < 2:
        return {}
    horizon = len(series[0])
    if any(len(s) != horizon for s in series):
        raise ValueError("All UAV grid series must have the same horizon length")

    result: dict[tuple[int, int], np.ndarray] = {}
    for local_i, local_j in combinations(range(len(series)), 2):
        values = [
            pairwise_conflict_probability_grid(series[local_i][k], series[local_j][k], safety_distance)
            for k in range(horizon)
        ]
        result[(uav_ids[local_i], uav_ids[local_j])] = np.asarray(values, dtype=float)
    return result


def scene_conflict_probability(pairwise_pc_at_t: dict[tuple[int, int], float]) -> float:
    """Compute scene-level risk score assuming pairwise risks are approximately independent."""
    if not pairwise_pc_at_t:
        return 0.0
    product = 1.0
    for value in pairwise_pc_at_t.values():
        product *= 1.0 - float(np.clip(value, 0.0, 1.0))
    return float(np.clip(1.0 - product, 0.0, 1.0))


def occupancy_risk_field(grids_at_t: list[dict[str, Any]]) -> dict[tuple[int, int, int], float]:
    """Compute voxel occupancy risk field: ``P_occ(g) = 1 - prod_i(1 - P_i(g))``."""
    accumulator: dict[tuple[int, int, int], float] = {}
    for grid in grids_at_t:
        for key, prob in sparse_grid_to_dict(grid).items():
            existing = accumulator.get(key, 0.0)
            accumulator[key] = 1.0 - (1.0 - existing) * (1.0 - float(np.clip(prob, 0.0, 1.0)))
    return accumulator

