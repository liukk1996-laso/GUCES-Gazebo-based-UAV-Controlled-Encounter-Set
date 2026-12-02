from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from risk.ellipsoid import build_model_covariance, build_motion_covariance, build_total_covariance
from risk.grid_conflict import batch_grid_conflict_probability, scene_conflict_probability
from risk.risk_metrics import classify_risk
from risk.sparse_grid import create_sparse_probability_grid


def _parse_voxel_size(value: str) -> np.ndarray:
    parts = [float(p) for p in value.replace(",", " ").split()]
    if len(parts) == 1:
        return np.repeat(parts[0], 3)
    if len(parts) == 3:
        return np.asarray(parts, dtype=float)
    raise argparse.ArgumentTypeError("--voxel_size must be a scalar or three comma-separated values")


def _parse_horizon_xyz(value: str, horizon: int, name: str) -> np.ndarray:
    """Parse scalar, xyz, or semicolon-separated per-horizon xyz values."""
    rows = [row.strip() for row in value.split(";") if row.strip()]
    parsed_rows = []
    for row in rows:
        parts = [float(p) for p in row.replace(",", " ").split()]
        if len(parts) == 1:
            parsed_rows.append(np.repeat(parts[0], 3))
        elif len(parts) == 3:
            parsed_rows.append(np.asarray(parts, dtype=float))
        else:
            raise ValueError(f"{name} rows must be scalar or xyz triples")
    arr = np.asarray(parsed_rows, dtype=float)
    if arr.shape[0] == 1:
        return np.repeat(arr, horizon, axis=0)
    if arr.shape != (horizon, 3):
        raise ValueError(f"{name} must provide either one row or exactly {horizon} rows")
    return arr


def _default_rmse(value: str, horizon: int) -> np.ndarray:
    parts = [float(p) for p in value.replace(",", " ").split()]
    if len(parts) == 1:
        row = np.repeat(parts[0], 3)
    elif len(parts) == 3:
        row = np.asarray(parts, dtype=float)
    else:
        raise ValueError("--default_rmse must be a scalar or three comma-separated values")
    return np.repeat(row[None, :], horizon, axis=0)


def load_prediction_array(pred_path: str | Path) -> np.ndarray:
    """Load predictions as ``[num_scenes, num_uav, horizon, dim]``.

    Supported formats:
        - ``.npy``: direct ndarray.
        - ``.npz``: key ``pred`` or first array.
        - ``.csv`` long table with columns
          ``scene_id,uav_id,timestep,x,y,z`` plus optional state columns.
        - existing single-UAV prediction CSV with ``x,y,z`` becomes
          ``[1, 1, horizon, dim]``.
    """
    path = Path(pred_path)
    if path.suffix.lower() == ".npy":
        arr = np.load(path)
    elif path.suffix.lower() == ".npz":
        data = np.load(path)
        key = "pred" if "pred" in data.files else data.files[0]
        arr = data[key]
    elif path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
        if {"scene_id", "uav_id", "timestep", "x", "y", "z"}.issubset(df.columns):
            state_cols = [c for c in ["x", "y", "z", "vx", "vy", "vz", "yaw", "roll", "pitch"] if c in df.columns]
            scenes = sorted(df["scene_id"].unique())
            uavs = sorted(df["uav_id"].unique())
            timesteps = sorted(df["timestep"].unique())
            arr = np.full((len(scenes), len(uavs), len(timesteps), len(state_cols)), np.nan, dtype=float)
            scene_map = {v: i for i, v in enumerate(scenes)}
            uav_map = {v: i for i, v in enumerate(uavs)}
            time_map = {v: i for i, v in enumerate(timesteps)}
            for row in df.itertuples(index=False):
                arr[scene_map[getattr(row, "scene_id")], uav_map[getattr(row, "uav_id")], time_map[getattr(row, "timestep")]] = [
                    getattr(row, col) for col in state_cols
                ]
            if np.isnan(arr).any():
                raise ValueError("CSV long table has missing scene/uav/timestep rows")
        elif {"x", "y", "z"}.issubset(df.columns):
            state_cols = [c for c in ["x", "y", "z", "vx", "vy", "vz", "yaw", "roll", "pitch"] if c in df.columns]
            arr = df[state_cols].to_numpy(dtype=float)[None, None, :, :]
        else:
            raise ValueError("CSV prediction file must contain x,y,z columns")
    else:
        raise ValueError(f"Unsupported prediction format: {path.suffix}")

    arr = np.asarray(arr, dtype=float)
    if arr.ndim == 2:
        arr = arr[None, None, :, :]
    elif arr.ndim == 3:
        arr = arr[None, :, :, :]
    if arr.ndim != 4 or arr.shape[-1] < 3:
        raise ValueError("Predictions must have shape [num_scenes, num_uav, horizon, dim>=3]")
    return arr


def load_ground_truth_array(gt_path: str | Path | None) -> np.ndarray | None:
    """Load ground truth using the same shape convention as prediction arrays."""
    if gt_path is None:
        return None
    return load_prediction_array(gt_path)


def run_model_prediction(checkpoint: str, data_path: str, max_batches: int | None = None) -> np.ndarray:
    """Run the existing trained model and return predictions as ``[N, 1, H, D]``.

    Training code is left unchanged. The dataset window class does not preserve
    multi-UAV scene grouping, so model-based predictions are exported as
    independent single-UAV scenes. For multi-UAV conflict assessment, pass a
    grouped ``--pred_path`` file.
    """
    import torch
    from torch.utils.data import DataLoader

    from guces.data import Normalizer
    from guces.model import build_model
    from guces.train import make_datasets, resolve_window_config
    from guces.utils import get_device, to_device

    ckpt = torch.load(checkpoint, map_location="cpu")
    cfg = ckpt["config"]
    resolve_window_config(cfg)
    device = get_device(cfg["device"])
    model = build_model(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    _, dataset = make_datasets(cfg, data_path, synthetic=False)
    loader = DataLoader(dataset, batch_size=cfg["data"]["batch_size"], shuffle=False)
    normalizer = Normalizer.from_state_dict(ckpt["normalizer"]) if ckpt.get("normalizer") else None

    preds = []
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            if max_batches is not None and batch_idx >= max_batches:
                break
            batch = to_device(batch, device)
            out = model(batch["history"], batch.get("context"))
            pred = out["states"].cpu().numpy()
            if normalizer is not None:
                pred = normalizer.inverse(pred)
            preds.append(pred)
    if not preds:
        raise ValueError("No predictions were produced from checkpoint/data_path")
    arr = np.concatenate(preds, axis=0)
    return arr[:, None, :, :]


def estimate_model_covariances(
    pred: np.ndarray,
    gt: np.ndarray | None,
    default_rmse_xyz: str,
    default_rmse_xyz_by_horizon: str | None = None,
    default_mse_xyz_by_horizon: str | None = None,
) -> np.ndarray:
    """Estimate per-horizon model covariance from ground truth or default RMSE."""
    horizon = pred.shape[2]
    if gt is None:
        if default_mse_xyz_by_horizon:
            mse = _parse_horizon_xyz(default_mse_xyz_by_horizon, horizon, "--default_mse_xyz_by_horizon")
            print("No ground truth supplied; using default per-horizon MSE for model covariance.")
            return build_model_covariance(mse_by_horizon=mse)
        if default_rmse_xyz_by_horizon:
            rmse = _parse_horizon_xyz(default_rmse_xyz_by_horizon, horizon, "--default_rmse_xyz_by_horizon")
            print("No ground truth supplied; using default per-horizon RMSE for model covariance.")
            return build_model_covariance(rmse_by_horizon=rmse)
        print("No ground truth supplied; using default_rmse_xyz for all horizons.")
        return build_model_covariance(rmse_by_horizon=_default_rmse(default_rmse_xyz, horizon))
    if gt.shape[:3] != pred.shape[:3] or gt.shape[-1] < 3:
        raise ValueError("gt_path shape must match pred_path in scene/uav/horizon dimensions")
    errors = pred[..., :3] - gt[..., :3]
    covs = []
    for k in range(horizon):
        e = errors[:, :, k, :].reshape(-1, 3)
        if e.shape[0] < 2:
            rmse = np.sqrt(np.mean(e**2, axis=0))
            covs.append(np.diag(rmse**2))
        else:
            covs.append(np.cov(e, rowvar=False))
    print("Using per-horizon prediction error covariance estimated from ground truth.")
    return build_model_covariance(cov_by_horizon=np.asarray(covs))


def _velocity_for(pred_scene: np.ndarray, uav_idx: int, k: int, dt: float) -> np.ndarray:
    state = pred_scene[uav_idx, k]
    if state.shape[0] >= 6:
        return state[3:6]
    if k == 0:
        return np.zeros(3)
    return (pred_scene[uav_idx, k, :3] - pred_scene[uav_idx, k - 1, :3]) / max(dt, 1e-9)


def build_grids_for_scene(
    pred_scene: np.ndarray,
    model_covs: np.ndarray,
    voxel_size: np.ndarray,
    safety_distance: float,
    dt: float,
    confidence: float,
) -> list[list[dict[str, Any]]]:
    """Build ``uav_grids_by_time[uav_id][k]`` for one scene."""
    positions = pred_scene[..., :3].reshape(-1, 3)
    origin = np.floor((np.min(positions, axis=0) - safety_distance - 10.0) / voxel_size) * voxel_size
    num_uav, horizon = pred_scene.shape[:2]
    grids_by_uav: list[list[dict[str, Any]]] = []
    for uav_idx in range(num_uav):
        grids = []
        for k in range(horizon):
            mean = pred_scene[uav_idx, k, :3]
            velocity = _velocity_for(pred_scene, uav_idx, k, dt)
            motion_cov = build_motion_covariance(velocity, horizon=k + 1, dt=dt)
            total_cov = build_total_covariance(model_covs[k], motion_cov)
            grids.append(
                create_sparse_probability_grid(
                    mean,
                    total_cov,
                    voxel_size=voxel_size,
                    confidence=confidence,
                    grid_origin=origin,
                    normalize=False,
                )
            )
        grids_by_uav.append(grids)
    return grids_by_uav


def compute_scene_risk(
    scene_id: int,
    pred_scene: np.ndarray,
    model_covs: np.ndarray,
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compute pairwise and scene-level risk records for one scene."""
    grids_by_uav = build_grids_for_scene(
        pred_scene,
        model_covs,
        voxel_size=args.voxel_size,
        safety_distance=args.safety_distance,
        dt=args.dt,
        confidence=args.confidence,
    )
    pairwise_series = batch_grid_conflict_probability(grids_by_uav, args.safety_distance)
    pair_rows: list[dict[str, Any]] = []
    for pair, pc_series in pairwise_series.items():
        metrics = classify_risk(pc_series, args.dt, args.risk_threshold_low, args.risk_threshold_high)
        pair_rows.append(
            {
                "scene_id": scene_id,
                "uav_pair": f"{pair[0]}-{pair[1]}",
                "p_max": metrics["p_max"],
                "ttr": metrics["ttr"],
                "risk_integral": metrics["risk_integral"],
                "risk_level": metrics["risk_level"],
                "pc_series": json.dumps([float(x) for x in pc_series]),
            }
        )

    horizon = pred_scene.shape[1]
    scene_rows: list[dict[str, Any]] = []
    for k in range(horizon):
        pc_at_t = {pair: float(series[k]) for pair, series in pairwise_series.items()}
        scene_rows.append(
            {
                "scene_id": scene_id,
                "timestep": k,
                "time": float((k + 1) * args.dt),
                "scene_risk": scene_conflict_probability(pc_at_t),
                "pairwise_pc": json.dumps({f"{i}-{j}": value for (i, j), value in pc_at_t.items()}),
            }
        )
    return pair_rows, scene_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Sparse-grid UAV conflict probability assessment.")
    parser.add_argument("--pred_path", default=None, help="Prediction file: .npy/.npz or CSV.")
    parser.add_argument("--gt_path", default=None, help="Optional ground-truth file for horizon covariance estimation.")
    parser.add_argument("--checkpoint", default=None, help="Optional trained checkpoint. Used if --pred_path is omitted.")
    parser.add_argument("--data_path", default=None, help="Data path for checkpoint-based prediction.")
    parser.add_argument("--output_path", required=True, help="Output CSV path for pairwise risk metrics.")
    parser.add_argument("--scene_output_path", default=None, help="Optional scene-level risk CSV path.")
    parser.add_argument("--voxel_size", type=_parse_voxel_size, default=np.array([5.0, 5.0, 2.0]))
    parser.add_argument("--safety_distance", type=float, default=10.0)
    parser.add_argument("--dt", type=float, default=1.0)
    parser.add_argument("--confidence", type=float, default=0.99)
    parser.add_argument("--risk_threshold_low", type=float, default=0.05)
    parser.add_argument("--risk_threshold_high", type=float, default=0.2)
    parser.add_argument("--default_rmse", "--default_rmse_xyz", dest="default_rmse_xyz", default="3.0,3.0,1.5")
    parser.add_argument(
        "--default_rmse_xyz_by_horizon",
        default=None,
        help="Semicolon-separated per-horizon RMSE rows, e.g. '1,1,0.5;2,2,0.8'.",
    )
    parser.add_argument(
        "--default_mse_xyz_by_horizon",
        default=None,
        help="Semicolon-separated per-horizon MSE rows, e.g. '1,1,0.25;4,4,0.64'.",
    )
    parser.add_argument("--max_model_batches", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=0, help="Reserved for future parallel scene processing.")
    args = parser.parse_args()

    if args.pred_path:
        pred = load_prediction_array(args.pred_path)
    elif args.checkpoint and args.data_path:
        pred = run_model_prediction(args.checkpoint, args.data_path, max_batches=args.max_model_batches)
    else:
        raise ValueError("Provide --pred_path, or provide both --checkpoint and --data_path")

    gt = load_ground_truth_array(args.gt_path)
    model_covs = estimate_model_covariances(
        pred,
        gt,
        default_rmse_xyz=args.default_rmse_xyz,
        default_rmse_xyz_by_horizon=args.default_rmse_xyz_by_horizon,
        default_mse_xyz_by_horizon=args.default_mse_xyz_by_horizon,
    )

    pair_rows: list[dict[str, Any]] = []
    scene_rows: list[dict[str, Any]] = []
    for scene_id in range(pred.shape[0]):
        rows, scene = compute_scene_risk(scene_id, pred[scene_id], model_covs, args)
        pair_rows.extend(rows)
        scene_rows.extend(scene)

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(pair_rows).to_csv(output_path, index=False)

    scene_output = Path(args.scene_output_path) if args.scene_output_path else output_path.with_name(output_path.stem + "_scene.csv")
    pd.DataFrame(scene_rows).to_csv(scene_output, index=False)
    print(f"saved pairwise risk to {output_path}")
    print(f"saved scene risk to {scene_output}")


if __name__ == "__main__":
    main()
