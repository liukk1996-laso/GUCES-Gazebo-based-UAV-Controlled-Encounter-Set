from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from risk.ellipsoid import build_model_covariance, build_motion_covariance, build_total_covariance, ellipsoid_axes
from risk.grid_conflict import pairwise_conflict_probability_grid, scene_conflict_probability
from risk.risk_metrics import max_conflict_probability
from risk.sparse_grid import create_sparse_probability_grid, sparse_grid_to_dict

POSITION_COLUMNS = ["pred_x", "pred_y", "pred_z"]
VELOCITY_COLUMNS = ["pred_vx", "pred_vy", "pred_vz"]


def default_risk_intervals(horizon: int) -> list[list[int]]:
    """Return interval groups for multi-rate risk evaluation.

    Near-term risk is evaluated every second. Later windows first merge all
    per-second ellipsoid grids in the interval, then compute one conflict
    probability for the merged interval occupancy.
    """
    intervals = [[1], [2], [3], [4], [5], [6, 7], [8, 9], [10, 11], [12, 13, 14], [15, 16, 17], [18, 19, 20]]
    return [[step for step in interval if step <= horizon] for interval in intervals if interval[0] <= horizon]


def merge_interval_grids(grids: list[dict]) -> dict:
    """Merge per-second sparse grids into one interval occupancy grid.

    The voxel probability is computed as a union probability:
    P_interval(g) = 1 - product_t(1 - P_t(g)).
    """
    if not grids:
        raise ValueError("grids must not be empty")
    origin = np.asarray(grids[0]["grid_origin"], dtype=float)
    voxel = np.asarray(grids[0]["voxel_size"], dtype=float)
    union: dict[tuple[int, int, int], float] = {}
    centers: dict[tuple[int, int, int], np.ndarray] = {}
    densities: dict[tuple[int, int, int], float] = {}
    for grid in grids:
        if not np.allclose(origin, grid["grid_origin"]) or not np.allclose(voxel, grid["voxel_size"]):
            raise ValueError("All interval grids must share grid_origin and voxel_size")
        for idx, center, prob, dens in zip(grid["indices"], grid["centers"], grid["probabilities"], grid["densities"]):
            key = tuple(map(int, idx))
            p = float(np.clip(prob, 0.0, 1.0))
            union[key] = 1.0 - (1.0 - union.get(key, 0.0)) * (1.0 - p)
            centers[key] = np.asarray(center, dtype=float)
            densities[key] = max(densities.get(key, 0.0), float(dens))
    keys = sorted(union)
    return {
        "indices": np.asarray(keys, dtype=np.int64),
        "centers": np.asarray([centers[k] for k in keys], dtype=float),
        "probabilities": np.asarray([union[k] for k in keys], dtype=float),
        "densities": np.asarray([densities[k] for k in keys], dtype=float),
        "mean": np.asarray(grids[-1]["mean"], dtype=float),
        "cov": np.asarray(grids[-1]["cov"], dtype=float),
        "voxel_size": voxel,
        "grid_origin": origin,
        "confidence": float(grids[-1]["confidence"]),
    }


def classify_interval_risk(pc_series: np.ndarray, intervals: list[list[int]], low_threshold: float, high_threshold: float) -> dict:
    """Classify conflict risk using interval-level probability values."""
    pc = np.asarray(pc_series, dtype=float)
    p_max = float(np.max(pc)) if pc.size else 0.0
    ttr = None
    for p, interval in zip(pc, intervals):
        if p >= high_threshold:
            ttr = float(interval[0])
            break
    if ttr is None:
        for p, interval in zip(pc, intervals):
            if p >= low_threshold:
                ttr = float(interval[0])
                break
    widths = np.asarray([len(interval) for interval in intervals], dtype=float)
    risk_integral = float(np.sum(pc * widths))
    if p_max < low_threshold:
        level = "safe"
    elif p_max < high_threshold:
        level = "near_conflict"
    elif ttr is not None and ttr <= 2.0:
        level = "urgent_conflict"
    else:
        level = "conflict_warning"
    return {"p_max": p_max, "ttr": ttr, "risk_integral": risk_integral, "risk_level": level}


def parse_xyz(value: str) -> np.ndarray:
    parts = [float(x.strip()) for x in value.split(",")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("Expected three comma-separated values, for example 5,5,5")
    return np.asarray(parts, dtype=float)


def default_rmse_by_horizon(horizon: int, start_rmse: np.ndarray, end_rmse: np.ndarray) -> np.ndarray:
    if horizon <= 1:
        return end_rmse.reshape(1, 3)
    alpha = np.linspace(0.0, 1.0, horizon, dtype=float).reshape(-1, 1)
    return start_rmse.reshape(1, 3) * (1.0 - alpha) + end_rmse.reshape(1, 3) * alpha


def load_two_uav_prediction(pred_csv: Path) -> tuple[pd.DataFrame, list[str]]:
    df = pd.read_csv(pred_csv)
    missing = sorted(set(["drone_id", "prediction_step", "t", *POSITION_COLUMNS, *VELOCITY_COLUMNS]) - set(df.columns))
    if missing:
        raise ValueError(f"{pred_csv} missing columns: {missing}")
    drone_ids = sorted(df["drone_id"].unique())
    if len(drone_ids) != 2:
        raise ValueError(f"Expected exactly 2 UAVs in one conflict file, got {drone_ids}")
    return df, drone_ids


def compute_one_file_risk(
    pred_csv: Path,
    output_dir: Path,
    voxel_size: np.ndarray,
    safety_distance: float,
    confidence: float,
    dt: float,
    low_threshold: float,
    high_threshold: float,
    rmse_start: np.ndarray,
    rmse_end: np.ndarray,
) -> dict:
    df, drone_ids = load_two_uav_prediction(pred_csv)
    grouped = {
        drone_id: group.sort_values("prediction_step").reset_index(drop=True)
        for drone_id, group in df.groupby("drone_id")
    }
    horizon = min(len(grouped[drone_ids[0]]), len(grouped[drone_ids[1]]))
    rmse_h = default_rmse_by_horizon(horizon, rmse_start, rmse_end)
    model_covs = build_model_covariance(rmse_by_horizon=rmse_h)

    all_positions = df[POSITION_COLUMNS].to_numpy(dtype=float)
    grid_origin = np.floor((all_positions.min(axis=0) - 200.0) / voxel_size) * voxel_size

    risk_intervals = default_risk_intervals(horizon)
    pc_series = []
    scene_series = []
    step_rows = []
    grids_by_step: list[list[dict]] = []

    motion_params = {
        "parallel_base": 1.0,
        "parallel_speed_rate": 0.12,
        "parallel_time_rate": 0.08,
        "perp_base": 0.8,
        "perp_maneuver_rate": 0.045,
        "perp_time_rate": 0.05,
        "z_base": 0.5,
        "z_speed_rate": 0.05,
        "z_climb_rate": 0.035,
    }
    obs_cov = np.diag([1.0, 1.0, 0.5]) ** 2

    for interval in risk_intervals:
        interval_grids_by_uav = []
        axes_summary_by_uav = []
        means_by_uav = []
        for drone_id in drone_ids:
            per_second_grids = []
            per_second_axes = []
            per_second_means = []
            for step_number in interval:
                k = step_number - 1
                row = grouped[drone_id].iloc[k]
                mean = row[POSITION_COLUMNS].to_numpy(dtype=float)
                velocity = row[VELOCITY_COLUMNS].to_numpy(dtype=float)
                motion_cov = build_motion_covariance(velocity, horizon=k + 1, dt=dt, params=motion_params)
                total_cov = build_total_covariance(model_covs[k], motion_cov, obs_cov=obs_cov)
                grid = create_sparse_probability_grid(
                    mean=mean,
                    cov=total_cov,
                    voxel_size=voxel_size,
                    confidence=confidence,
                    grid_origin=grid_origin,
                    normalize=False,
                )
                axes = ellipsoid_axes(mean, total_cov, confidence=0.95)
                per_second_grids.append(grid)
                per_second_axes.append(np.asarray(axes["axis_lengths"], dtype=float))
                per_second_means.append(mean)
            interval_grid = merge_interval_grids(per_second_grids)
            interval_grids_by_uav.append(interval_grid)
            axes_summary_by_uav.append(np.max(np.stack(per_second_axes, axis=0), axis=0))
            means_by_uav.append(np.stack(per_second_means, axis=0))

        pc = pairwise_conflict_probability_grid(interval_grids_by_uav[0], interval_grids_by_uav[1], safety_distance=safety_distance)
        scene_pc = scene_conflict_probability({(0, 1): pc})
        pc_series.append(pc)
        scene_series.append(scene_pc)
        grids_by_step.append(interval_grids_by_uav)
        pair_distances = np.linalg.norm(means_by_uav[0] - means_by_uav[1], axis=1)
        min_distance = float(np.min(pair_distances))
        min_distance_step = int(interval[int(np.argmin(pair_distances))])
        step_rows.append({
            "risk_interval": f"{interval[0]}-{interval[-1]}s" if len(interval) > 1 else f"{interval[0]}s",
            "risk_interval_start_step": int(interval[0]),
            "risk_interval_end_step": int(interval[-1]),
            "risk_interval_width_s": float(len(interval) * dt),
            "included_prediction_steps": json.dumps(interval),
            "t_start": float(grouped[drone_ids[0]].iloc[interval[0] - 1]["t"]),
            "t_end": float(grouped[drone_ids[0]].iloc[interval[-1] - 1]["t"]),
            "uav_pair": f"{drone_ids[0]}-{drone_ids[1]}",
            "min_mean_distance_m": min_distance,
            "min_distance_step": min_distance_step,
            "pc_pair": float(pc),
            "scene_risk": float(scene_pc),
            "uav1_grid_voxels": int(len(interval_grids_by_uav[0]["probabilities"])),
            "uav2_grid_voxels": int(len(interval_grids_by_uav[1]["probabilities"])),
            "uav1_retained_probability": float(np.sum(interval_grids_by_uav[0]["probabilities"])),
            "uav2_retained_probability": float(np.sum(interval_grids_by_uav[1]["probabilities"])),
            "uav1_axis95_a_m": float(axes_summary_by_uav[0][0]),
            "uav1_axis95_b_m": float(axes_summary_by_uav[0][1]),
            "uav1_axis95_c_m": float(axes_summary_by_uav[0][2]),
            "uav2_axis95_a_m": float(axes_summary_by_uav[1][0]),
            "uav2_axis95_b_m": float(axes_summary_by_uav[1][1]),
            "uav2_axis95_c_m": float(axes_summary_by_uav[1][2]),
        })

    pc_arr = np.asarray(pc_series, dtype=float)
    metrics = classify_interval_risk(pc_arr, risk_intervals, low_threshold=low_threshold, high_threshold=high_threshold)
    max_idx = int(np.argmax(pc_arr)) if pc_arr.size else -1
    result = {
        "source_prediction_csv": str(pred_csv),
        "uav_pair": f"{drone_ids[0]}-{drone_ids[1]}",
        "voxel_size": voxel_size.tolist(),
        "safety_distance": float(safety_distance),
        "confidence": float(confidence),
        "dt": float(dt),
        "risk_sampling_rule": "1-5s single-second ellipsoids; 6-11s merged every 2s; 12-20s merged every 3s",
        "risk_intervals": risk_intervals,
        "risk_interval_widths_s": [float(len(interval) * dt) for interval in risk_intervals],
        "interval_merge_method": "voxel-wise union probability: 1 - product(1 - p_t)",
        "low_threshold": float(low_threshold),
        "high_threshold": float(high_threshold),
        "rmse_start_xyz": rmse_start.tolist(),
        "rmse_end_xyz": rmse_end.tolist(),
        "risk_metrics": metrics,
        "max_risk_interval": step_rows[max_idx]["risk_interval"] if max_idx >= 0 else None,
        "max_risk_interval_start_time": float(step_rows[max_idx]["t_start"]) if max_idx >= 0 else None,
        "max_risk_interval_end_time": float(step_rows[max_idx]["t_end"]) if max_idx >= 0 else None,
        "min_mean_distance_m": float(min(row["min_mean_distance_m"] for row in step_rows)),
        "pc_series": pc_arr.tolist(),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = pred_csv.stem
    per_step_path = output_dir / f"{stem}_grid_risk_steps.csv"
    summary_path = output_dir / f"{stem}_grid_risk_summary.json"
    pd.DataFrame(step_rows).to_csv(per_step_path, index=False, encoding="utf-8-sig")
    summary_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    result["per_step_csv"] = str(per_step_path)
    result["summary_json"] = str(summary_path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute sparse-grid ellipsoid conflict risk for one two-UAV prediction CSV.")
    parser.add_argument("--pred_csv", default="<path-to-prediction-csv>")
    parser.add_argument("--output_dir", default="<output-directory>")
    parser.add_argument("--voxel_size", type=parse_xyz, default=parse_xyz("5,5,5"))
    parser.add_argument("--safety_distance", type=float, default=30.0)
    parser.add_argument("--confidence", type=float, default=0.99)
    parser.add_argument("--dt", type=float, default=1.0)
    parser.add_argument("--risk_threshold_low", type=float, default=0.05)
    parser.add_argument("--risk_threshold_high", type=float, default=0.20)
    parser.add_argument("--rmse_start_xyz", type=parse_xyz, default=parse_xyz("4,4,2"))
    parser.add_argument("--rmse_end_xyz", type=parse_xyz, default=parse_xyz("12,12,5"))
    args = parser.parse_args()

    result = compute_one_file_risk(
        pred_csv=Path(args.pred_csv),
        output_dir=Path(args.output_dir),
        voxel_size=args.voxel_size,
        safety_distance=args.safety_distance,
        confidence=args.confidence,
        dt=args.dt,
        low_threshold=args.risk_threshold_low,
        high_threshold=args.risk_threshold_high,
        rmse_start=args.rmse_start_xyz,
        rmse_end=args.rmse_end_xyz,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
