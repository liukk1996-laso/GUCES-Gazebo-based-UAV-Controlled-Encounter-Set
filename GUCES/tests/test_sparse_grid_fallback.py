"""Sub-voxel ellipsoid point-mass fallback in create_sparse_probability_grid.

Regression for the E-UNC4 C124_climb finding: a calibrated diagonal sigma of
~0.2 m on a 1 m quadrature grid produced an EMPTY truncated grid (no voxel
centre inside the chi2 ellipsoid), silently turning P_c into 0 for a pair that
was inside the conflict band.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from risk.sparse_grid import create_sparse_probability_grid  # noqa: E402


def test_normal_grid_unchanged():
    """A well-resolved ellipsoid must be identical to the pre-fallback behaviour."""
    mean = np.array([10.0, 20.0, 30.0])
    cov = np.diag([9.0, 9.0, 4.0])            # sigma = 3 m >> 1 m voxel
    g = create_sparse_probability_grid(mean, cov, 1.0, confidence=0.99)
    assert g["indices"].shape[0] > 1
    assert g["point_mass_fallback"] is False
    # truncated mass ~ confidence, never more
    assert 0.90 <= float(g["probabilities"].sum()) <= 1.0
    # voxel containing the mean must be present
    assert tuple(np.floor(mean).astype(int)) in {
        tuple(map(int, idx)) for idx in g["indices"]
    }


def test_subvoxel_grid_nonempty():
    """Unfavourable alignment: sigma (0.20, 0.21, 0.13) m with the mean far from
    every voxel centre in z -> the naive construction is empty, fallback fires.
    (Mirrors the actual C124_climb step-1 calibrated sigma.)"""
    mean = np.array([12.3, 45.6, 78.95])
    cov = np.diag([0.2 ** 2, 0.21 ** 2, 0.13 ** 2])
    g = create_sparse_probability_grid(mean, cov, 1.0, confidence=0.99)
    assert g["point_mass_fallback"] is True
    assert g["indices"].shape[0] == 1
    assert tuple(np.floor(mean).astype(int)) == tuple(map(int, g["indices"][0]))
    assert abs(float(g["probabilities"][0]) - 0.99) < 1e-12


def test_subvoxel_pair_pc_recovers_overlap():
    """Two tight ellipsoids 1.5 m apart with D = 3 m must give a LARGE P_c,
    not 0 (this is the C124_climb failure mode)."""
    from risk.grid_conflict import neighbor_offsets_within_distance
    from risk.trigger_index import pair_pc

    voxel = np.array([1.0, 1.0, 1.0])
    cov = np.diag([0.04, 0.04, 0.04])         # sigma = 0.2 m
    m1 = np.array([100.0, 100.0, 100.0])
    m2 = np.array([101.5, 100.0, 100.0])      # separation 1.5 m < D = 3 m
    g1 = create_sparse_probability_grid(m1, cov, voxel, confidence=0.99)
    g2 = create_sparse_probability_grid(m2, cov, voxel, confidence=0.99)
    offsets = neighbor_offsets_within_distance(voxel, 3.0)
    grow = 3
    pc = pair_pc(g1, g2, offsets, grow)
    # both masses effectively at fixed points 1.5 m apart: band overlap ~ 1
    assert pc > 0.5, f"P_c = {pc} for sub-voxel pair inside the band"


def test_fallback_respects_voxel_alignment():
    """Fallback voxel must follow floor((mean - origin)/h) for a shifted origin."""
    mean = np.array([-3.2, 0.4, 7.0])
    cov = np.diag([0.01, 0.01, 0.01])
    origin = np.array([-50.0, -50.0, -50.0])
    g = create_sparse_probability_grid(mean, cov, 1.0, confidence=0.99,
                                       grid_origin=origin)
    expect = tuple(np.floor(mean - origin).astype(int))
    assert tuple(map(int, g["indices"][0])) == expect


if __name__ == "__main__":
    test_normal_grid_unchanged()
    test_subvoxel_grid_nonempty()
    test_subvoxel_pair_pc_recovers_overlap()
    test_fallback_respects_voxel_alignment()
    print("4/4 sparse-grid fallback tests passed")
