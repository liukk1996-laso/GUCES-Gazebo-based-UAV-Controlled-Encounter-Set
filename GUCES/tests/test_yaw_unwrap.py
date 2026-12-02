from __future__ import annotations

import numpy as np

from guces.data import unwrap_heading_per_sequence


def test_unwrap_does_not_leak_across_sequences() -> None:
    """Two short flights with very different headings must not shift each other."""
    deg = np.array([350.0, 355.0, 359.0, 3.0, 8.0, 250.0, 245.0, 240.0, 235.0], dtype=np.float32)
    ids = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1])
    yaw = unwrap_heading_per_sequence(ids, np.deg2rad(deg))

    assert np.allclose(yaw[:5], np.deg2rad([350.0, 355.0, 359.0, 363.0, 368.0]), atol=1e-4)
    assert np.allclose(yaw[5:], np.deg2rad([250.0, 245.0, 240.0, 235.0]), atol=1e-4)


def test_global_unwrap_drifts_but_per_sequence_does_not() -> None:
    """Guard the regression: a global unwrap accumulates 2*pi at every boundary."""
    rng = np.random.default_rng(0)
    num_sequences, steps = 40, 30
    ids = np.repeat(np.arange(num_sequences), steps)
    start_deg = rng.uniform(0.0, 300.0, size=num_sequences)
    turn_deg = 2.0 * np.arange(steps)
    truth_deg = (start_deg[:, None] + turn_deg[None, :]).reshape(-1)
    heading = np.deg2rad(truth_deg).astype(np.float32)

    fixed = unwrap_heading_per_sequence(ids, heading)
    legacy = np.unwrap(heading)

    assert np.max(np.abs(fixed - np.deg2rad(truth_deg))) < 1e-4
    assert np.max(np.abs(legacy - np.deg2rad(truth_deg))) > 2.0 * np.pi
    assert legacy.std() > 2.0 * fixed.std()


def test_handles_empty_and_single_sequence() -> None:
    empty = unwrap_heading_per_sequence(np.array([]), np.array([], dtype=np.float32))
    assert empty.size == 0

    heading = np.deg2rad(np.array([10.0, 5.0, 355.0], dtype=np.float32))
    yaw = unwrap_heading_per_sequence(np.array([7, 7, 7]), heading)
    assert np.allclose(yaw, np.deg2rad([10.0, 5.0, -5.0]), atol=1e-4)
