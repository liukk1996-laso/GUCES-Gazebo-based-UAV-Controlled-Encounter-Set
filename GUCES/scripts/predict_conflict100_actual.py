from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from guces.data import Normalizer
from guces.model import build_model
from guces.train import resolve_window_config
from guces.utils import get_device


STATE_COLUMNS = ["x", "y", "z", "vx", "vy", "vz", "yaw"]
ACTUAL_COLUMNS = ["actual_x", "actual_y", "actual_z", "actual_vx", "actual_vy", "actual_vz", "yaw"]
DEFAULT_SEGMENTS = [
    ("0_5s", 0.0, 5.0),
    ("6_10s", 5.0, 10.0),
    ("10_20s", 10.0, 20.0),
]


def load_checkpoint(checkpoint_path: Path, device_override: str | None = None):
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    cfg = ckpt["config"]
    resolve_window_config(cfg)
    if device_override is not None:
        cfg["device"] = device_override
    device = get_device(cfg["device"])
    model = build_model(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    normalizer = Normalizer.from_state_dict(ckpt["normalizer"]) if ckpt.get("normalizer") else None
    context_normalizer = Normalizer.from_state_dict(ckpt["context_normalizer"]) if ckpt.get("context_normalizer") else None
    return model, cfg, normalizer, context_normalizer, device


def resample_drone_to_seconds(df: pd.DataFrame, drone_id: str, end_time: int) -> pd.DataFrame:
    """Return one row per integer second for a single drone."""
    drone = df[df["drone_id"] == drone_id].copy()
    if drone.empty:
        raise ValueError(f"drone_id={drone_id!r} not found")
    drone["t_round"] = np.round(drone["t"].astype(float), 6)
    seconds = pd.DataFrame({"t_round": np.arange(0, end_time + 1, dtype=float)})
    merged = seconds.merge(drone, on="t_round", how="left")
    if merged[ACTUAL_COLUMNS].isna().any().any():
        # Use nearest sample as a robust fallback for logs with tiny timestamp noise.
        source_t = drone["t"].to_numpy(dtype=float)
        rows = []
        for t in seconds["t_round"].to_numpy(dtype=float):
            idx = int(np.argmin(np.abs(source_t - t)))
            if abs(source_t[idx] - t) > 0.051:
                raise ValueError(f"No sample close to t={t} for {drone_id}")
            rows.append(drone.iloc[idx].copy())
        merged = pd.DataFrame(rows).reset_index(drop=True)
        merged["t_round"] = seconds["t_round"].to_numpy(dtype=float)
    return merged.reset_index(drop=True)


def make_state_array(drone_seconds: pd.DataFrame) -> np.ndarray:
    return drone_seconds[ACTUAL_COLUMNS].to_numpy(dtype=np.float32)


def predict_window(
    model,
    history_states: np.ndarray,
    normalizer: Normalizer | None,
    context_normalizer: Normalizer | None,
    device: torch.device,
    context_value: float,
) -> np.ndarray:
    x = normalizer.transform(history_states).astype(np.float32) if normalizer else history_states.astype(np.float32)
    x_tensor = torch.from_numpy(x).unsqueeze(0).to(device)
    context = None
    if context_normalizer is not None:
        context_arr = context_normalizer.transform(np.array([[context_value]], dtype=np.float32)).astype(np.float32)
        context = torch.from_numpy(context_arr).to(device)
    with torch.no_grad():
        out = model(x_tensor, context)
    pred = out["states"].squeeze(0).cpu().numpy()
    if normalizer:
        pred = normalizer.inverse(pred)
    return pred.astype(np.float32)


def error_metrics(pred: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    pos_err = pred[:, 0:3] - truth[:, 0:3]
    state_err = pred - truth
    mse = float(np.mean(state_err**2))
    pos_mse = float(np.mean(pos_err**2))
    return {
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "mae": float(np.mean(np.abs(state_err))),
        "pos_mse": pos_mse,
        "pos_rmse": float(np.sqrt(pos_mse)),
        "pos_mae": float(np.mean(np.abs(pos_err))),
        "x_mae": float(np.mean(np.abs(pos_err[:, 0]))),
        "y_mae": float(np.mean(np.abs(pos_err[:, 1]))),
        "z_mae": float(np.mean(np.abs(pos_err[:, 2]))),
    }


def segmented_error_metrics(
    pred: np.ndarray,
    truth: np.ndarray,
    dt: float,
    segments: list[tuple[str, float, float]] = DEFAULT_SEGMENTS,
) -> dict[str, float]:
    """Compute per-horizon-segment position/state MAE and RMSE.

    Step k is treated as prediction time ``(k + 1) * dt``. Each segment uses
    ``start < t <= end`` to avoid overlap between adjacent ranges.
    """
    metrics: dict[str, float] = {}
    horizon = pred.shape[0]
    times = (np.arange(horizon, dtype=float) + 1.0) * float(dt)
    for label, start, end in segments:
        mask = (times > float(start)) & (times <= float(end))
        if not np.any(mask):
            metrics[f"{label}_mae"] = float("nan")
            metrics[f"{label}_rmse"] = float("nan")
            metrics[f"{label}_pos_mae"] = float("nan")
            metrics[f"{label}_pos_rmse"] = float("nan")
            metrics[f"{label}_x_mae"] = float("nan")
            metrics[f"{label}_y_mae"] = float("nan")
            metrics[f"{label}_z_mae"] = float("nan")
            continue

        state_err = pred[mask] - truth[mask]
        pos_err = state_err[:, 0:3]
        metrics[f"{label}_mae"] = float(np.mean(np.abs(state_err)))
        metrics[f"{label}_rmse"] = float(np.sqrt(np.mean(state_err**2)))
        metrics[f"{label}_pos_mae"] = float(np.mean(np.abs(pos_err)))
        metrics[f"{label}_pos_rmse"] = float(np.sqrt(np.mean(pos_err**2)))
        metrics[f"{label}_x_mae"] = float(np.mean(np.abs(pos_err[:, 0])))
        metrics[f"{label}_y_mae"] = float(np.mean(np.abs(pos_err[:, 1])))
        metrics[f"{label}_z_mae"] = float(np.mean(np.abs(pos_err[:, 2])))
    return metrics


def process_file(
    csv_path: Path,
    model,
    cfg: dict,
    normalizer: Normalizer | None,
    context_normalizer: Normalizer | None,
    device: torch.device,
    output_dir: Path,
    context_value: float,
) -> tuple[list[dict], pd.DataFrame]:
    df = pd.read_csv(csv_path)
    required = {"scenario_id", "scenario_type", "label", "drone_id", "t", *ACTUAL_COLUMNS}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{csv_path.name} missing columns: {missing}")

    history_len = int(cfg["data"]["history_len"])
    pred_len = int(cfg["data"]["pred_len"])
    starts = list(range(history_len, 101, 10))
    end_time = max(starts) + pred_len

    drone_ids = sorted(df["drone_id"].unique())
    if len(drone_ids) != 2:
        raise ValueError(f"{csv_path.name} expected 2 drones, got {drone_ids}")

    scenario_id = str(df["scenario_id"].iloc[0])
    scenario_type = str(df["scenario_type"].iloc[0])
    label = str(df["label"].iloc[0])

    per_drone_seconds = {
        drone_id: resample_drone_to_seconds(df, drone_id, end_time=end_time)
        for drone_id in drone_ids
    }
    per_drone_states = {drone_id: make_state_array(rows) for drone_id, rows in per_drone_seconds.items()}

    metric_rows: list[dict] = []
    final_rows: list[dict] = []
    for drone_id in drone_ids:
        states = per_drone_states[drone_id]
        for start in starts:
            hist_start = start - history_len
            hist_end = start
            truth_start = start
            truth_end = start + pred_len
            history = states[hist_start:hist_end]
            truth = states[truth_start:truth_end]
            if history.shape[0] != history_len or truth.shape[0] != pred_len:
                raise ValueError(f"{csv_path.name} {drone_id} insufficient data for start={start}")
            pred = predict_window(model, history, normalizer, context_normalizer, device, context_value)
            metrics = error_metrics(pred, truth)
            metrics.update(segmented_error_metrics(pred, truth, dt=cfg["data"].get("effective_dt", cfg["data"]["dt"])))
            metric_rows.append(
                {
                    "file": csv_path.name,
                    "scenario_id": scenario_id,
                    "scenario_type": scenario_type,
                    "label": label,
                    "drone_id": drone_id,
                    "prediction_start_s": start,
                    "history_start_s": hist_start,
                    "history_end_s": hist_end,
                    "prediction_end_s": truth_end,
                    **metrics,
                }
            )

            if start == 100:
                for step in range(pred_len):
                    t = start + step + 1
                    row = {
                        "scenario_id": scenario_id,
                        "scenario_type": scenario_type,
                        "label": label,
                        "drone_id": drone_id,
                        "t": float(t),
                        "prediction_start_s": start,
                        "history_window": "80-100s",
                    }
                    for idx, col in enumerate(STATE_COLUMNS):
                        row[f"pred_{col}"] = float(pred[step, idx])
                        row[f"actual_{col}"] = float(truth[step, idx])
                        row[f"error_{col}"] = float(pred[step, idx] - truth[step, idx])
                    final_rows.append(row)

    final_df = pd.DataFrame(final_rows)
    out_name = csv_path.name.replace("_actual.csv", "_pred_100_120.csv")
    final_df.to_csv(output_dir / out_name, index=False)
    return metric_rows, final_df


def summarize_metrics(rows: list[dict]) -> dict[str, float]:
    df = pd.DataFrame(rows)
    summary = {
        "num_files": int(df["file"].nunique()),
        "num_prediction_windows": int(len(df)),
        "overall_mae": float(df["mae"].mean()),
        "overall_rmse": float(np.sqrt(df["mse"].mean())),
        "overall_pos_mae": float(df["pos_mae"].mean()),
        "overall_pos_rmse": float(np.sqrt(df["pos_mse"].mean())),
        "overall_x_mae": float(df["x_mae"].mean()),
        "overall_y_mae": float(df["y_mae"].mean()),
        "overall_z_mae": float(df["z_mae"].mean()),
    }
    for start, group in df.groupby("prediction_start_s"):
        summary[f"pos_mae_start_{int(start)}s"] = float(group["pos_mae"].mean())
        summary[f"pos_rmse_start_{int(start)}s"] = float(np.sqrt(group["pos_mse"].mean()))
    for label, _, _ in DEFAULT_SEGMENTS:
        for metric in ("mae", "rmse", "pos_mae", "pos_rmse", "x_mae", "y_mae", "z_mae"):
            col = f"{label}_{metric}"
            if col in df.columns:
                summary[f"overall_{col}"] = float(df[col].mean())
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch rolling prediction on UAV conflict100 actual CSV files.")
    parser.add_argument("--checkpoint", default="<path-to-checkpoint>.pt")
    parser.add_argument("--input_dir", default=os.getenv("GAZEBO_DATA_DIR", "<path-to-guces-dataset>"))
    parser.add_argument("--output_dir", default="<output-directory>")
    parser.add_argument("--context_value", type=float, default=0.0, help="Wind/context value for model context input.")
    parser.add_argument("--device", default=None, help="Override checkpoint device, e.g. cuda or cpu.")
    parser.add_argument("--limit", type=int, default=None, help="Optional limit for quick testing.")
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint)
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model, cfg, normalizer, context_normalizer, device = load_checkpoint(checkpoint, args.device)
    if int(cfg["data"]["history_len"]) != 20 or int(cfg["data"]["pred_len"]) != 20:
        print(
            f"Warning: checkpoint uses history_len={cfg['data']['history_len']} "
            f"pred_len={cfg['data']['pred_len']}; script expected 20/20."
        )

    files = sorted(input_dir.glob("*_actual.csv"))
    if args.limit is not None:
        files = files[: args.limit]
    if not files:
        raise FileNotFoundError(f"No *_actual.csv files found in {input_dir}")

    all_metrics: list[dict] = []
    for idx, csv_path in enumerate(files, start=1):
        metric_rows, _ = process_file(
            csv_path,
            model,
            cfg,
            normalizer,
            context_normalizer,
            device,
            output_dir,
            args.context_value,
        )
        all_metrics.extend(metric_rows)
        print(f"[{idx}/{len(files)}] processed {csv_path.name}")

    metrics_df = pd.DataFrame(all_metrics)
    metrics_path = output_dir / "rolling_prediction_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)

    summary = summarize_metrics(all_metrics)
    summary_path = output_dir / "rolling_prediction_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("overall summary:")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"saved metrics to {metrics_path}")
    print(f"saved summary to {summary_path}")
    print(f"saved final 100-120s grouped predictions to {output_dir}")


if __name__ == "__main__":
    main()
