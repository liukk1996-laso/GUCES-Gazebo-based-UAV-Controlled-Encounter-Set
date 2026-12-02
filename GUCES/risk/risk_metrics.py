from __future__ import annotations

import numpy as np


def max_conflict_probability(pc_series: np.ndarray) -> float:
    """Return maximum conflict probability over a prediction window."""
    pc = np.asarray(pc_series, dtype=float)
    return float(np.max(pc)) if pc.size else 0.0


def time_to_risk(pc_series: np.ndarray, dt: float, threshold: float) -> float | None:
    """Return first time when conflict probability reaches threshold, or None."""
    pc = np.asarray(pc_series, dtype=float)
    hits = np.where(pc >= float(threshold))[0]
    if hits.size == 0:
        return None
    return float((int(hits[0]) + 1) * dt)


def integrated_risk(pc_series: np.ndarray, dt: float, weights: np.ndarray | None = None) -> float:
    """Return integrated risk exposure ``sum_k w_k * P_c(k) * dt``."""
    pc = np.asarray(pc_series, dtype=float)
    if weights is None:
        weights_arr = np.ones_like(pc)
    else:
        weights_arr = np.asarray(weights, dtype=float)
        if weights_arr.shape != pc.shape:
            raise ValueError("weights must have the same shape as pc_series")
    return float(np.sum(weights_arr * pc) * float(dt))


def classify_risk(
    pc_series: np.ndarray,
    dt: float,
    low_threshold: float,
    high_threshold: float,
) -> dict[str, float | str | None]:
    """Classify a pairwise risk series into safe/near/warning/urgent levels."""
    p_max = max_conflict_probability(pc_series)
    ttr_low = time_to_risk(pc_series, dt, low_threshold)
    ttr_high = time_to_risk(pc_series, dt, high_threshold)
    r_int = integrated_risk(pc_series, dt)

    if p_max < low_threshold:
        level = "safe"
    elif p_max < high_threshold:
        level = "near_conflict"
    elif ttr_high is not None and ttr_high <= 2.0 * dt:
        level = "urgent_conflict"
    else:
        level = "conflict_warning"

    return {
        "p_max": float(p_max),
        "ttr": ttr_high if ttr_high is not None else ttr_low,
        "risk_integral": float(r_int),
        "risk_level": level,
    }

