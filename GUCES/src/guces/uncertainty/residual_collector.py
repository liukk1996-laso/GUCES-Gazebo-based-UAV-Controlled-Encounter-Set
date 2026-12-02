"""Residual export: one row per (scene, drone, issue time, prediction step).

Every record keeps ``scene_id`` so that scene-level splits, scene-clustered
N_eff and scene-level bootstrap remain possible.  Flattened window-only exports
are disallowed: it would leak scene identity across the split.

Two optional motion labels are stored in *separate* columns:

* ``motion_at_issue``      - online label from the history only (no leakage);
* ``future_motion_diag``   - label computed on hist+future, diagnostic only.

``future_motion_diag`` is optional and costs nothing at inference time.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .motion_classifier import MotionClassifier

HIST_LEN = 20
POS_COLS = ("pred_x", "pred_y", "pred_z")
ERR_COLS = ("error_x", "error_y", "error_z")


def collect_scene_residuals(
    sequences: list[np.ndarray],
    scene_id: str,
    predict,
    classifier: MotionClassifier,
    issue_times,
    horizon: int,
    future_classifier: MotionClassifier | None = None,
    split: str = "fit",
    model_id: str = "unknown",
) -> pd.DataFrame:
    """Residuals for one scene (two drones, several issue times)."""
    rows: list[dict] = []
    for drone_idx, seq in enumerate(sequences, start=1):
        for t in issue_times:
            hist = seq[t - HIST_LEN + 1: t + 1]
            if len(hist) < HIST_LEN:
                continue
            true = seq[t + 1: t + 1 + horizon, :3]
            if len(true) < horizon:
                continue
            pred = predict(hist.astype(np.float32))
            if pred.shape[0] < horizon:
                continue
            m_online = classifier.classify(hist)
            m_diag = (future_classifier or classifier).classify(
                np.concatenate([hist, np.column_stack([true, seq[t + 1: t + 1 + horizon, 3:7]])], axis=1)
            ) if future_classifier is not None else ""
            for k in range(horizon):
                e = pred[k, :3] - true[k]
                row = {
                    "scene_id": scene_id,
                    "drone": drone_idx,
                    "window_id": f"{scene_id}_d{drone_idx}_t{t}",
                    "issue_time": int(t),
                    "prediction_step": k + 1,
                    "motion_at_issue": m_online,
                    "future_motion_diag": m_diag,
                    "pred_x": float(pred[k, 0]), "pred_y": float(pred[k, 1]), "pred_z": float(pred[k, 2]),
                    "true_x": float(true[k, 0]), "true_y": float(true[k, 1]), "true_z": float(true[k, 2]),
                    "error_x": float(e[0]), "error_y": float(e[1]), "error_z": float(e[2]),
                    "split": split,
                    "model_checkpoint_id": model_id,
                }
                rows.append(row)
    return pd.DataFrame(rows)


def export_residuals(
    scenarios: dict[str, list[np.ndarray]],
    predict,
    classifier: MotionClassifier,
    issue_times,
    horizon: int,
    out_path: str | Path,
    split_of: dict[str, str],
    model_id: str = "unknown",
    future_classifier: MotionClassifier | None = None,
) -> pd.DataFrame:
    """Export residuals for a whole scenario pool and save to CSV."""
    frames = []
    for sid in sorted(scenarios):
        df = collect_scene_residuals(
            scenarios[sid], sid, predict, classifier, issue_times, horizon,
            future_classifier=future_classifier,
            split=split_of.get(sid, "fit"), model_id=model_id,
        )
        if len(df):
            frames.append(df)
    if not frames:
        raise ValueError("no residuals collected - check issue times / sequence lengths")
    table = pd.concat(frames, ignore_index=True)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False, encoding="utf-8-sig")
    return table


def attach_future_motion(table: pd.DataFrame, classifier: MotionClassifier,
                         sequences_by_scene: dict[str, list[np.ndarray]],
                         horizon: int) -> pd.DataFrame:
    """Fill ``future_motion_diag`` for an already exported table (diagnostic)."""
    key_cache: dict[tuple, str] = {}
    masks = []
    for row in table.itertuples(index=False):
        key = (row.scene_id, row.drone, row.issue_time)
        if key not in key_cache:
            seq = sequences_by_scene[row.scene_id][row.drone - 1]
            t = row.issue_time
            hist = seq[t - HIST_LEN + 1: t + 1]
            fut = seq[t + 1: t + 1 + horizon]
            key_cache[key] = classifier.classify(np.concatenate([hist, fut], axis=0))
        masks.append(key_cache[key])
    table = table.copy()
    table["future_motion_diag"] = masks
    return table
