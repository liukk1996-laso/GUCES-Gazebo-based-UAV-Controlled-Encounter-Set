"""Global and maneuver-conditioned diagonal error statistics.

Computes, per prediction step k and axis c:

    b_global[k, c]      = mean(e[c])            over all fit residuals at step k
    v_global[k, c]      = mean((e[c] - b)^2)    centred variance, NOT RMSE^2
    b_local[k, m, c]    = mean(e[c] | m)
    v_local[k, m, c]    = mean((e[c] - b)^2 | m)

The covariance uses centred variance, not the legacy un-centred RMSE(k);
the latter is retained only as a comparison baseline in the experiments.

N_eff counts *scenes* (cluster-level), never windows: overlapping issue times
inside one scene share 15 of 20 predicted seconds and are strongly correlated.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

AXES = ("x", "y", "z")


def fit_global_local(df: pd.DataFrame, fit_scenes: set[str] | None = None,
                     classes: tuple[str, ...] = ("straight", "turn", "climb", "descent"),
                     horizon: int = 20) -> dict:
    """Fit global and per-maneuver diagonal statistics from residual rows."""
    if fit_scenes is not None:
        df = df[df["scene_id"].isin(fit_scenes)]
    if df.empty:
        raise ValueError("empty fit residual table")

    stats: dict = {
        "horizon": horizon,
        "axes": list(AXES),
        "classes": list(classes),
        "global": {"bias": np.zeros((horizon, 3)), "var": np.zeros((horizon, 3)),
                   "n_windows": np.zeros(horizon, dtype=int), "n_scenes": np.zeros(horizon, dtype=int)},
        "local": {},
        "meta": {"n_windows": int(len(df)), "n_scenes": int(df["scene_id"].nunique())},
    }

    err = df[["error_x", "error_y", "error_z"]].to_numpy(dtype=np.float64)
    k_arr = df["prediction_step"].to_numpy(dtype=int) - 1

    for k in range(horizon):
        sel = k_arr == k
        if not sel.any():
            continue
        e = err[sel]
        b = e.mean(axis=0)
        stats["global"]["bias"][k] = b
        stats["global"]["var"][k] = e.var(axis=0, ddof=1) if sel.sum() > 1 else 0.0
        stats["global"]["n_windows"][k] = int(sel.sum())
        stats["global"]["n_scenes"][k] = int(df.loc[sel, "scene_id"].nunique())

    for m in classes:
        sub = df[df["motion_at_issue"] == m]
        loc = {"bias": np.zeros((horizon, 3)), "var": np.zeros((horizon, 3)),
               "n_windows": np.zeros(horizon, dtype=int), "n_scenes": np.zeros(horizon, dtype=int)}
        if len(sub):
            e = sub[["error_x", "error_y", "error_z"]].to_numpy(dtype=np.float64)
            k_arr_m = sub["prediction_step"].to_numpy(dtype=int) - 1
            for k in range(horizon):
                sel = k_arr_m == k
                if not sel.any():
                    continue
                ek = e[sel]
                loc["bias"][k] = ek.mean(axis=0)
                loc["var"][k] = ek.var(axis=0, ddof=1) if sel.sum() > 1 else 0.0
                loc["n_windows"][k] = int(sel.sum())
                loc["n_scenes"][k] = int(sub.loc[sel, "scene_id"].nunique())
        stats["local"][m] = loc

    return stats


def to_numpy_arrays(stats: dict) -> dict:
    """Convert the nested dict to plain numpy arrays for JSON-free reuse."""
    return stats


def summarize(stats: dict) -> str:
    g = stats["global"]
    lines = [f"global: windows/step median={int(np.median(g['n_windows']))}, "
             f"scenes/step median={int(np.median(g['n_scenes']))}"]
    for m, loc in stats["local"].items():
        n = int(np.median(loc["n_scenes"][loc["n_scenes"] > 0])) if (loc["n_scenes"] > 0).any() else 0
        lines.append(f"local[{m}]: median scenes/step={n}")
    return "\n".join(lines)
