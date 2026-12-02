"""Equivalence + speed test: fast pairwise Pc vs the reference implementation."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from risk.grid_conflict import pairwise_conflict_probability_grid  # noqa: E402
from risk.grid_conflict_fast import pairwise_conflict_probability_grid_fast  # noqa: E402
from risk.sparse_grid import create_sparse_probability_grid  # noqa: E402

rng = np.random.default_rng(7)


def random_grid(mean, cov):
    return create_sparse_probability_grid(mean, cov, 1.0, confidence=0.99)


def test_equivalence_and_speed():
    ok = 0
    for trial in range(12):
        sep = rng.uniform(0.0, 40.0)          # centre separation
        sigma = rng.uniform(1.0, 8.0)
        m1 = rng.uniform(0, 20, size=3)
        direction = rng.normal(size=3)
        direction /= np.linalg.norm(direction)
        m2 = m1 + sep * direction
        C1 = np.diag((sigma ** 2) * rng.uniform(0.4, 1.6, size=3))
        C2 = np.diag((sigma ** 2) * rng.uniform(0.4, 1.6, size=3))
        g1 = random_grid(m1, C1)
        g2 = random_grid(m2, C2)

        t0 = time.perf_counter()
        ref = pairwise_conflict_probability_grid(g1, g2, 3.0)
        t_ref = time.perf_counter() - t0
        t0 = time.perf_counter()
        fast = pairwise_conflict_probability_grid_fast(g1, g2, 3.0)
        t_fast = time.perf_counter() - t0

        assert abs(ref - fast) < 1e-10 * max(1.0, ref) + 1e-14, \
            f"trial {trial}: ref={ref} fast={fast}"
        ok += 1
        if trial < 4 or t_ref > 0.1:
            print(f"trial {trial}: sep={sep:5.1f} sigma={sigma:4.1f} "
                  f"voxels=({g1['indices'].shape[0]},{g2['indices'].shape[0]}) "
                  f"pc={ref:.6g}  ref={t_ref*1e3:7.1f}ms fast={t_fast*1e3:7.2f}ms")
    print(f"{ok}/12 equivalent")
    print("PASS")


if __name__ == "__main__":
    test_equivalence_and_speed()
