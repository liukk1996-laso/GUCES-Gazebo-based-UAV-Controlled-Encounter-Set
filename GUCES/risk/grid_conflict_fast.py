"""Vectorised pairwise grid conflict probability.

Numerically identical to ``risk.grid_conflict.pairwise_conflict_probability_grid``
(verified by tests/test_grid_conflict_fast.py).  The reference loops over every
voxel of grid_i and every euclidean-ball neighbourhood offset with Python dict
lookups; here the neighbourhood sum of grid_j is evaluated with a y-axis prefix
sum over a dense local window, decomposed per (dz, dx) column (for each column
the allowed dy form a contiguous interval, so the ball sum is two prefix-sum
lookups).  Cost depends on the union window size only.
"""
from __future__ import annotations

from typing import Any

import numpy as np


def pairwise_conflict_probability_grid_fast(
    grid_i: dict[str, Any],
    grid_j: dict[str, Any],
    safety_distance: float,
) -> float:
    """Same result as the reference implementation, vectorised."""
    vi = np.asarray(grid_i["voxel_size"], dtype=float).ravel()
    vj = np.asarray(grid_j["voxel_size"], dtype=float).ravel()
    if not np.allclose(vi, vj):
        raise ValueError("grids must use the same voxel_size")
    if not np.allclose(grid_i["grid_origin"], grid_j["grid_origin"]):
        raise ValueError("grids must share the same grid_origin")
    vx, vy, vz = float(vi[0]), float(vi[1]), float(vi[2])

    ki = np.asarray(grid_i["indices"], dtype=np.int64)
    kj = np.asarray(grid_j["indices"], dtype=np.int64)
    pi = np.asarray(grid_i["probabilities"], dtype=float)
    pj = np.asarray(grid_j["probabilities"], dtype=float)
    if ki.shape[0] == 0 or kj.shape[0] == 0:
        return 0.0

    rz = int(np.ceil(float(safety_distance) / vz)) if vz > 0 else 0
    rx = int(np.ceil(float(safety_distance) / vx)) if vx > 0 else 0

    # early exit: chebyshev-expanded bounding boxes must overlap
    reach = max(rz, rx)
    if np.any(ki.min(axis=0) - reach > kj.max(axis=0)) or \
       np.any(kj.min(axis=0) - reach > ki.max(axis=0)):
        return 0.0

    lo = np.minimum(ki.min(axis=0), kj.min(axis=0)) - reach
    hi = np.maximum(ki.max(axis=0), kj.max(axis=0)) + reach + 1
    ext = (hi - lo).tolist()

    Dj = np.zeros(ext, dtype=np.float64)
    Dj[*(kj - lo).T] = pj

    # y-axis prefix sums with r-padding: Cy[:, n, :] = sum Dj[:, :n-r, :] along y
    pad = np.zeros((ext[0], ext[1] + 2 * reach + 1, ext[2]), dtype=np.float64)
    pad[:, reach + 1:reach + 1 + ext[1], :] = Dj
    Cy = np.cumsum(pad, axis=1)

    # columns (dz, dx) whose euclidean offset fits the ball; per column the
    # allowed dy interval is |dy*vy| <= sqrt(D^2 - (dx*vx)^2 - (dz*vz)^2)
    total = np.zeros(ki.shape[0], dtype=np.float64)
    x_idx0 = ki[:, 0] - lo[0]
    z_idx2 = ki[:, 2] - lo[2]
    y_idx1 = ki[:, 1] - lo[1] + reach          # position inside padded y axis
    for dz in range(-rz, rz + 1):
        rem_z = safety_distance ** 2 - (dz * vz) ** 2
        if rem_z < 0:
            continue
        qx = int(np.floor(np.sqrt(rem_z) / vx)) if vx > 0 else 0
        for dx in range(-qx, qx + 1):
            rem_xy = rem_z - (dx * vx) ** 2
            qy = int(np.floor(np.sqrt(max(rem_xy, 0.0)) / vy)) if vy > 0 else 0
            if qy < 0:
                continue
            hi_y = y_idx1 + qy + 1
            lo_y = y_idx1 - qy
            col = Cy[x_idx0 + dx, hi_y, z_idx2 + dz] - Cy[x_idx0 + dx, lo_y, z_idx2 + dz]
            total += col
    pc = float(pi @ total)
    return float(np.clip(pc, 0.0, 1.0))
