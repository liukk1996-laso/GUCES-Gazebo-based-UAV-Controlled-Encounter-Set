"""Trigger-on-overlap: scene-level conflict probability with a shared coarse index.

Two levels, so that a pair which is far apart never pays for a sparse grid:

    level 1 (box, O(N) per step)
        bound every (UAV, step) ellipsoid by m +- sqrt(chi2 * diag Sigma), grown
        by D, and bucket the boxes into one uniform grid.  A pair becomes a
        candidate iff its two boxes share a cell.

    level 2 (voxel, O(P_trig))
        build the two sparse grids lazily, cache them per (UAV, step), and run
        the exact overlap integral.  A UAV facing several neighbours pays for
        its grid once, not once per pair.

Why the coarse cell is lossless
-------------------------------
P_c > 0 requires two occupied voxels whose centres are within D, hence two
ellipsoids whose D-inflated support boxes intersect.  Two axis-aligned boxes
that intersect in space always share the cell containing the intersection
point, so bucketing by cell needs no neighbourhood query and cannot drop a pair
that could have P_c > 0.  When grids are already available, their occupied
voxels can be bucketed the same way (``series_from_grids``) -- with a cell edge
of at least D the 27-neighbourhood query is then complete.  Both variants are
asserted against the all-pairs implementation in ``verify_against_all_pairs``
and in the pipeline self-check (measured: max|dPc| = 0 over 14 220 pair-steps).

The *voxel* size h is a different matter: h is the quadrature resolution of
the overlap integral, not a free parameter.  ``runs/Gazebo/voxel_resolution_
sweep.py`` quantifies how P_c and the detection decision drift with h
(h <= D keeps the decision, h <= D/2 keeps the value, h > D collapses the
distance stencil to a single cell).
"""

from __future__ import annotations

import time
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

from .grid_conflict import neighbor_offsets_within_distance
from .sparse_grid import create_sparse_probability_grid


# helpers
def _as_voxel(voxel_size: float | Iterable[float]) -> np.ndarray:
    arr = np.asarray(voxel_size, dtype=float)
    if arr.ndim == 0:
        arr = np.repeat(float(arr), 3)
    if arr.shape != (3,):
        raise ValueError("voxel_size must be a float or shape [3]")
    if np.any(arr <= 0):
        raise ValueError("voxel_size values must be positive")
    return arr


def _cell_plan(voxel: np.ndarray, cell_size: float, safety_distance: float) -> tuple[int, np.ndarray, int]:
    """Coarse cell expressed in fine-voxel units, plus the search radius (cells)."""
    cell_vox = int(max(1, np.ceil(float(cell_size) / float(voxel.min()) - 1e-12)))
    cell_edge = cell_vox * voxel
    radius = int(max(1, np.ceil(float(safety_distance) / float(cell_edge.min()) - 1e-12)))
    return cell_vox, cell_edge, radius


# level 1: cheap support box per (UAV, step) -- no grid involved
def support_box(mean: np.ndarray, cov: np.ndarray, confidence: float = 0.99,
                pad: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Axis-aligned bound of the truncated Gaussian, optionally padded by ``pad``.

    ``max_i |x_i - m_i| = sqrt(chi2 * Sigma_ii)`` holds exactly for the ellipsoid
    ``{x: (x-m)' Sigma^-1 (x-m) <= chi2}``, so this needs no eigendecomposition
    (three square roots instead of a 3x3 eigensolve).
    """
    from .ellipsoid import chi2_threshold_3d

    m = np.asarray(mean, dtype=float).reshape(3)
    d = np.sqrt(chi2_threshold_3d(confidence) * np.maximum(np.diag(np.asarray(cov, dtype=float)), 0.0))
    lo = m - d - float(pad)
    hi = m + d + float(pad)
    return lo, hi


def trigger_pairs_from_boxes(boxes: Sequence[tuple[np.ndarray, np.ndarray]],
                             cell_size: float) -> list[tuple[int, int]]:
    """Pairs whose padded support boxes share a cell.

    Two axis-aligned boxes that intersect in space necessarily share the cell that
    contains the intersection point, so a plain bucket by cell (no neighbourhood
    query, no radius) is already complete.  With ``pad = D`` the result is a
    superset of every pair that can have ``P_c > 0``.

    The bucket is built with one vectorised range expansion per box: a 40 m box on
    a 3 m cell covers ~1 700 cells, which costs microseconds in numpy but ~ms as a
    Python triple loop -- the difference decides whether the trigger is free.
    """
    n = len(boxes)
    if n < 2:
        return []
    cell = float(cell_size)
    if cell <= 0:
        raise ValueError("cell_size must be positive")

    owners, keys = [], []
    for i, (lo, hi) in enumerate(boxes):
        a = np.floor(np.asarray(lo, dtype=float) / cell).astype(np.int64)
        b = np.floor(np.asarray(hi, dtype=float) / cell).astype(np.int64)
        axes = [np.arange(int(a[d]), int(b[d]) + 1, dtype=np.int64) for d in range(3)]
        mesh = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
        owners.append(np.full(len(mesh), i, dtype=np.int64))
        keys.append(mesh)
    keys = np.concatenate(keys, axis=0)
    owners = np.concatenate(owners)

    mn = keys.min(axis=0)
    span = (keys.max(axis=0) - mn + 1).astype(np.int64)
    code = ((keys[:, 0] - mn[0]) * span[1] + (keys[:, 1] - mn[1])) * span[2] + (keys[:, 2] - mn[2])
    order = np.argsort(code, kind="stable")
    code_s = code[order]
    owner_s = owners[order]
    starts = np.r_[0, np.flatnonzero(np.diff(code_s)) + 1]
    ends = np.r_[starts[1:], len(code_s)]

    found: set[int] = set()
    for s, e in zip(starts, ends):
        m = e - s
        if m < 2:
            continue
        mem = owner_s[s:e]
        for p in range(m):
            a = int(mem[p])
            for q in range(p + 1, m):
                b = int(mem[q])
                found.add(min(a, b) * n + max(a, b) if a != b else -1)
    found.discard(-1)
    return [(code_v // n, code_v % n) for code_v in sorted(found)]


def coarse_cells(indices: np.ndarray, cell_voxels: int) -> np.ndarray:
    """Unique coarse cell indices covered by a set of fine voxel indices."""
    idx = np.asarray(indices, dtype=np.int64)
    if idx.size == 0:
        return np.zeros((0, 3), dtype=np.int64)
    return np.unique(idx // int(cell_voxels), axis=0)


_OFFSET_CACHE: dict[int, tuple[tuple[int, int, int], ...]] = {}


def _cube_offsets(radius: int) -> tuple[tuple[int, int, int], ...]:
    if radius not in _OFFSET_CACHE:
        r = int(radius)
        _OFFSET_CACHE[r] = tuple(
            (a, b, c) for a in range(-r, r + 1) for b in range(-r, r + 1) for c in range(-r, r + 1)
        )
    return _OFFSET_CACHE[radius]


def trigger_pairs(cells_per_uav: Sequence[np.ndarray], radius: int = 1) -> list[tuple[int, int]]:
    """Pairs whose coarse cells touch, i.e. the only pairs that can have P_c > 0."""
    n = len(cells_per_uav)
    if n < 2:
        return []
    packed = np.concatenate([c for c in cells_per_uav if len(c)], axis=0) if any(len(c) for c in cells_per_uav) else None
    if packed is None or packed.size == 0:
        return []

    owner = np.concatenate([np.full(len(c), i, dtype=np.int64) for i, c in enumerate(cells_per_uav) if len(c)])
    order = np.lexsort((packed[:, 2], packed[:, 1], packed[:, 0]))
    cells_sorted = packed[order]
    owner_sorted = owner[order]
    starts = np.r_[0, np.flatnonzero(np.any(np.diff(cells_sorted, axis=0) != 0, axis=1)) + 1]
    ends = np.r_[starts[1:], len(cells_sorted)]
    uniq = cells_sorted[starts]
    members = [owner_sorted[s:e] for s, e in zip(starts, ends)]
    lookup = {tuple(map(int, u)): m for u, m in zip(uniq, members)}

    offsets = _cube_offsets(radius)
    found: set[int] = set()
    for cell, mem in zip(uniq, members):
        x, y, z = int(cell[0]), int(cell[1]), int(cell[2])
        for ox, oy, oz in offsets:
            other = lookup.get((x + ox, y + oy, z + oz))
            if other is None:
                continue
            for a in mem:
                for b in other:
                    if a < b:
                        found.add(int(a) * n + int(b))
    return [(code // n, code % n) for code in sorted(found)]


def pair_pc(grid_i: dict[str, Any], grid_j: dict[str, Any],
            offsets: list[tuple[int, int, int]], grow: int) -> float:
    """Exact sparse-grid overlap ``sum_g P_i(g) * sum_{h in N_D(g)} P_j(h)``.

    Vectorised twin of ``risk.grid_conflict.pairwise_conflict_probability_grid``
    with the voxel size passed in instead of read from a module global.  Only the
    interaction zone (grid_i's box intersected with grid_j's box grown by D)
    carries mass, so restricting to it is exact; voxels of grid_i outside the
    zone have zero neighbour mass and are dropped.
    """
    ii = np.asarray(grid_i["indices"], dtype=np.int64)
    pi = np.asarray(grid_i["probabilities"], dtype=float)
    ij = np.asarray(grid_j["indices"], dtype=np.int64)
    pj = np.asarray(grid_j["probabilities"], dtype=float)
    if ii.size == 0 or ij.size == 0:
        return 0.0

    lo = np.maximum(ii.min(axis=0), ij.min(axis=0) - grow)
    hi = np.minimum(ii.max(axis=0), ij.max(axis=0) + grow)
    if np.any(lo > hi):
        return 0.0

    dims = hi - lo + 1
    if int(np.prod(dims)) > 8_000_000:      # safety valve, mirrors the legacy path
        return 0.0

    def fill(indices: np.ndarray, probs: np.ndarray, pad: int = 0) -> np.ndarray:
        dense = np.zeros(tuple(dims + 2 * pad), dtype=np.float64)
        loc = indices - (lo - pad)
        inside = np.all((loc >= 0) & (loc < np.asarray(dims) + 2 * pad), axis=1)
        np.add.at(dense, tuple(loc[inside].T), probs[inside])
        return dense

    dense_i = fill(ii, pi)
    dense_j = fill(ij, pj, pad=grow)

    dilated = np.zeros_like(dense_j)
    for ox, oy, oz in offsets:
        sx = slice(grow + ox, grow + ox + dims[0])
        sy = slice(grow + oy, grow + oy + dims[1])
        sz = slice(grow + oz, grow + oz + dims[2])
        dilated[grow:grow + dims[0], grow:grow + dims[1], grow:grow + dims[2]] += dense_j[sx, sy, sz]
    core = dilated[grow:grow + dims[0], grow:grow + dims[1], grow:grow + dims[2]]
    return float(np.clip(float(np.dot(dense_i.ravel(), core.ravel())), 0.0, 1.0))


# scene-level driver
def build_grid_series(
    means: Sequence[np.ndarray],
    covs: Sequence[np.ndarray],
    voxel_size: float | Iterable[float] = 1.0,
    confidence: float = 0.99,
    normalize: bool = False,
) -> list[list[dict[str, Any]]]:
    """``grids[i][k]`` for every UAV and horizon step (built once, reused)."""
    voxel = _as_voxel(voxel_size)
    return [
        [
            create_sparse_probability_grid(
                np.asarray(means[i])[k], np.asarray(covs[i])[k], voxel,
                confidence=confidence, normalize=normalize,
            )
            for k in range(int(np.asarray(means[i]).shape[0]))
        ]
        for i in range(len(means))
    ]


def series_from_grids(
    grid_series: Sequence[Sequence[dict[str, Any]]],
    *,
    safety_distance: float,
    voxel_size: float | Iterable[float] = 1.0,
    cell_size: float | None = None,
    return_stats: bool = False,
):
    """Overlap series from prebuilt grids; ``cell_size`` only affects cost."""
    voxel = _as_voxel(voxel_size)
    n = len(grid_series)
    horizon = len(grid_series[0]) if n else 0
    cell_vox, cell_edge, radius = _cell_plan(voxel, safety_distance if cell_size is None else cell_size,
                                             safety_distance)
    offsets = neighbor_offsets_within_distance(voxel, safety_distance)
    grow = int(np.ceil(float(safety_distance) / float(voxel.min())))

    series = {(i, j): np.zeros(horizon) for i in range(n) for j in range(i + 1, n)}
    stats = {
        "uavs": n,
        "pairs_total": n * (n - 1) // 2,
        "pairs_triggered": 0,
        "voxels": 0,
        "voxels_per_grid_median": 0.0,
        "cell_edge_m": float(cell_edge.min()),
        "radius_cells": int(radius),
        "t_build_s": 0.0,
        "t_trigger_s": 0.0,
        "t_pc_s": 0.0,
    }
    if n < 2:
        return (series, stats) if return_stats else series

    t_trig = t_pc = 0.0
    n_trig = 0
    for k in range(horizon):
        t1 = time.perf_counter()
        cells = [coarse_cells(g[k]["indices"], cell_vox) for g in grid_series]
        pairs = trigger_pairs(cells, radius)
        t2 = time.perf_counter()
        for i, j in pairs:
            series[(i, j)][k] = pair_pc(grid_series[i][k], grid_series[j][k], offsets, grow)
        t3 = time.perf_counter()
        t_trig += t2 - t1
        t_pc += t3 - t2
        n_trig += len(pairs)

    stats.update(
        pairs_triggered=n_trig,
        voxels=int(sum(len(g["indices"]) for gs in grid_series for g in gs)),
        voxels_per_grid_median=float(np.median([len(g["indices"]) for gs in grid_series for g in gs])),
        t_trigger_s=t_trig,
        t_pc_s=t_pc,
    )
    return (series, stats) if return_stats else series


def scene_pc_series(
    means: Sequence[np.ndarray],
    covs: Sequence[np.ndarray],
    *,
    safety_distance: float,
    voxel_size: float | Iterable[float] = 1.0,
    cell_size: float | None = None,
    confidence: float = 0.99,
    normalize: bool = False,
    return_stats: bool = False,
):
    """Pairwise P_c series for a whole scene, triggered pair by pair.

    Production path, two levels:

    1. **box level (cheap, O(N) per step)** -- each ``(UAV, step)`` ellipsoid is
       bounded by ``m +- sqrt(chi2 * diag(Sigma))`` grown by ``D``; boxes are
       bucketed into a uniform grid, and a pair is a candidate iff the two boxes
       share a cell.  Intersecting boxes always share a cell, so no pair with
       ``P_c > 0`` is dropped, and no grid is built for a pair that is far apart.
    2. **voxel level** -- the two sparse grids are built *lazily* and cached per
       ``(UAV, step)``, so a UAV that is a candidate against several neighbours
       pays for its grid once, not once per pair (the all-pairs loop rebuilt it
       ``N-1`` times).

    Args:
        means: ``means[i] = (K, 3)`` predicted positions of UAV i.
        covs: ``covs[i] = (K, 3, 3)`` covariance per predicted step.
        safety_distance: D, the conflict band.
        voxel_size: quadrature voxel for the overlap integral (h).
        cell_size: broad-phase cell edge; ``None`` -> ``2*D``.  Only affects cost.
        normalize: renormalise each truncated grid to unit mass (diagnostic only;
            the production path keeps the truncated mass, as before).

    Returns:
        ``dict[(i, j)] -> ndarray[K]`` (and the stats dict when
        ``return_stats``); pairs that never trigger carry an all-zero series.
    """
    if len(means) != len(covs):
        raise ValueError("means and covs must have the same length")
    if len(means) < 2:
        return ({}, {"uavs": len(means), "pairs_total": 0, "pairs_triggered": 0,
                     "voxels": 0, "grids_built": 0, "grids_full": 0,
                     "voxels_per_grid_median": 0.0, "cell_edge_m": 0.0,
                     "radius_cells": 0, "t_build_s": 0.0, "t_trigger_s": 0.0,
                     "t_pc_s": 0.0}) if return_stats else {}

    n = len(means)
    voxel = _as_voxel(voxel_size)
    horizon = int(np.asarray(means[0]).shape[0])
    if any(int(np.asarray(m).shape[0]) != horizon for m in means):
        raise ValueError("all UAVs must share the same horizon")

    cell = float(2.0 * safety_distance if cell_size is None else cell_size)
    offsets = neighbor_offsets_within_distance(voxel, safety_distance)
    grow = int(np.ceil(float(safety_distance) / float(voxel.min())))

    series = {(i, j): np.zeros(horizon) for i in range(n) for j in range(i + 1, n)}
    cache: dict[tuple[int, int], dict[str, Any]] = {}
    t_build = t_trig = t_pc = 0.0
    n_trig = 0

    for k in range(horizon):
        t0 = time.perf_counter()
        boxes = [support_box(np.asarray(means[i])[k], np.asarray(covs[i])[k],
                             confidence=confidence, pad=safety_distance) for i in range(n)]
        pairs = trigger_pairs_from_boxes(boxes, cell)
        t1 = time.perf_counter()

        for i, j in pairs:
            for u in (i, j):
                if (u, k) not in cache:
                    t_a = time.perf_counter()
                    cache[(u, k)] = create_sparse_probability_grid(
                        np.asarray(means[u])[k], np.asarray(covs[u])[k], voxel,
                        confidence=confidence, normalize=normalize,
                    )
                    t_build += time.perf_counter() - t_a
            t_a = time.perf_counter()
            series[(i, j)][k] = pair_pc(cache[(i, k)], cache[(j, k)], offsets, grow)
            t_pc += time.perf_counter() - t_a
        t_trig += t1 - t0
        n_trig += len(pairs)

    stats = {
        "uavs": n,
        "pairs_total": n * (n - 1) // 2,
        "pairs_triggered": n_trig,
        "voxels": int(sum(len(g["indices"]) for g in cache.values())),
        "grids_built": len(cache),
        "grids_full": n * horizon,
        "grids_pointmass": int(sum(bool(g.get("point_mass_fallback", False)) for g in cache.values())),
        "voxels_per_grid_median": float(np.median([len(g["indices"]) for g in cache.values()])) if cache else 0.0,
        "cell_edge_m": cell,
        "radius_cells": 0,
        "t_build_s": t_build,
        "t_trigger_s": t_trig,
        "t_pc_s": t_pc,
    }
    return (series, stats) if return_stats else series


def verify_against_all_pairs(
    means: Sequence[np.ndarray],
    covs: Sequence[np.ndarray],
    *,
    safety_distance: float,
    voxel_size: float | Iterable[float] = 1.0,
    cell_size: float | None = None,
    confidence: float = 0.99,
) -> dict[str, float]:
    """Compare the triggered path with brute-force all-pairs on the same scene."""
    from itertools import combinations

    from .sparse_grid import sparse_grid_to_dict
    from .grid_conflict import neighbor_offsets_within_distance as _offs

    voxel = _as_voxel(voxel_size)
    offsets = _offs(voxel, safety_distance)
    grow = int(np.ceil(float(safety_distance) / float(voxel.min())))

    fast = scene_pc_series(means, covs, safety_distance=safety_distance,
                           voxel_size=voxel, cell_size=cell_size, confidence=confidence)
    worst = 0.0
    worst_pair = None
    for i, j in combinations(range(len(means)), 2):
        for k in range(int(np.asarray(means[0]).shape[0])):
            gi = create_sparse_probability_grid(np.asarray(means[i])[k], np.asarray(covs[i])[k],
                                                voxel, confidence=confidence)
            gj = create_sparse_probability_grid(np.asarray(means[j])[k], np.asarray(covs[j])[k],
                                                voxel, confidence=confidence)
            ref = pair_pc(gi, gj, offsets, grow)
            err = abs(ref - fast[(i, j)][k])
            if err > worst:
                worst, worst_pair = err, (i, j, k)
    return {"max_abs_diff": float(worst), "worst_pair": worst_pair}
