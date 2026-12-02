"""Conflict detection via the probability space (probabilistic ellipsoid framework).

Implements the paper's original detection logic -- NOT a distance threshold:

  for every prediction step k the predicted position becomes the mean of a 3-D
  Gaussian whose covariance is

      Sigma(k) = Sigma_model(k) + Sigma_motion(k)

  * Sigma_model(k)  = diag(RMSE_k^2), the per-horizon per-channel prediction
    error of the predictor (measured on the TRAIN scenarios, so the test set
    stays untouched). Short horizons get small ellipsoids, long horizons big
    ones -- this is exactly the "prediction-trajectory uncertainty" the paper
    wants propagated.
  * Sigma_motion(k) = directional motion covariance from risk.ellipsoid
    (parallel / perpendicular / vertical growth along the current velocity).

  Each Gaussian is truncated at the chi-square 0.99 ellipsoid and mapped to a
  sparse voxel probability grid (risk.sparse_grid, voxel 1 m).  The pairwise
  conflict probability at step k is the sparse-grid neighborhood overlap

      P_c(k) = sum_g P_i(g) * sum_{h in N_D(g)} P_j(h)      (risk.grid_conflict)

  with safety distance D = 3 m (the dataset's conflict band).  A step is in
  conflict when P_c(k) > PROB_THRESHOLD (default 1e-8, per the original code).

  The pair loop is the broad phase of risk.trigger_index: each UAV's grid is
  built once per step, the occupied coarse cells (edge >= D) go into one shared
  index, and only pairs sharing a cell or a face-neighbour cell reach the
  overlap integral.  The trigger is lossless by construction -- main() prints
  the max |dPc| against the brute-force all-pairs integral on every run.

Prediction episodes: issued at t = 95 / 100 / 105 / 110 / 115 s,
each with a 20 s history + 20 s horizon (coverage 96-135 s).  CPA occurs at
111-119 s, so issues >= 105 s can see the closest approach.

Horizon-band comparison ("0-5s / 5-10s / 10-20s"): the 20 predicted steps are
split into bands 1-5 / 6-10 / 11-20 and detection is decided from the max P_c
inside each band, exposing how detection accuracy trades off against the
growing prediction uncertainty.

Run:

    .venv/Scripts/python.exe Conflict_Detection_Experiment.py
    .venv/Scripts/python.exe Conflict_Detection_Experiment.py cv_baseline pinn_lstm_gate

The paper's tables are all computed on the frozen 237-scenario snapshot (the
dataset directory itself now holds 239 -- two ``_paired_var`` CSVs were added
after the tables were built):

    GAZEBO_DATA_DIR="<path-to-guces-dataset>" \\
    GAZEBO_SCENARIO_LIST=runs/Gazebo/scenario_snapshot_237.csv \\
    .venv/Scripts/python.exe Conflict_Detection_Experiment.py
"""

from __future__ import annotations

import sys
import time
from os import getenv
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from risk.ellipsoid import build_motion_covariance  # noqa: E402
from risk.grid_conflict import neighbor_offsets_within_distance  # noqa: E402
from risk.sparse_grid import create_sparse_probability_grid  # noqa: E402
from risk.trigger_index import scene_pc_series, verify_against_all_pairs  # noqa: E402
from guces.data import load_gazebo_conflict_collection  # noqa: E402
from guces.model import build_model  # noqa: E402
from guces.train import get_device  # noqa: E402

# ========= Simple switches =========
#   cv_baseline     constant-velocity predictor (ellipsoids from CV error RMSE)
#   pinn_lstm       PINN-LSTM without the residual gate
#   pinn_lstm_gate  paper main method (checkpoint from Gazebo_Experiment.py)
EXPERIMENTS = [
    "cv_baseline",
    "pinn_lstm",
    "pinn_lstm_gate",
    # motion-covariance ablation (reuse pinn_lstm_gate predictor, Sigma_motion only differs)
    "pc_tight",        # motion cov 3x tighter growth
    "pc_model_only",   # motion cov OFF: model RMSE only
]

DATA_DIR = Path(getenv("GAZEBO_DATA_DIR") or ROOT / "runs" / "Gazebo" / "data_merged_147")
OUT_DIR = ROOT / "runs" / "Gazebo"

HISTORY_SECONDS = 20
PRED_SECONDS = 20
DT = 1.0
ISSUE_TIMES = (95, 100, 105, 110, 115)   # prediction episodes
RMSE_ISSUE_TIMES = tuple(range(20, 101, 5))  # episodes used to measure RMSE(k)

SAFETY_DISTANCE = 3.0     # dataset conflict band (< 3 m)
PROB_THRESHOLD = 1e-8     # original logic: conflict when P_c > 1e-8
PROB_SWEEP = (1e-8, 1e-6, 1e-4, 1e-2)
VOXEL_SIZE = 1.0
GRID_CONFIDENCE = 0.99

# Broad phase: one shared coarse index per time step, cell edge >= D so the
# 3x3x3 neighbourhood query is exhaustive (risk.trigger_index). It only decides
# WHICH pairs deserve the overlap integral -- it cannot change any P_c value.
USE_TRIGGER_INDEX = True
TRIGGER_CELL = 3.0        # metres; 3 m == D

# horizon bands: (first step, last step), 1-based prediction steps
BANDS: dict[str, tuple[int, int]] = {
    "0-5s": (1, 5),
    "5-10s": (6, 10),
    "10-20s": (11, 20),
    "fused": (1, 20),
}

TEST_RATIO = 0.2
SEED = 42
STATE_COLUMNS = ["x", "y", "z", "vx", "vy", "vz", "yaw"]

# ---- motion-covariance ablation (experiment: is Pc discriminative at all?) ----
# Ablation variants reuse the pinn_lstm_gate predictor and its measured RMSE;
# only Sigma_motion changes. Default = risk.ellipsoid defaults
# (sigma_parallel ~ 0.5 + 0.15 * v * t -> ~10.7 m at t=20 s for v~3.4 m/s).
PREDICTOR_ALIAS: dict[str, str] = {
    "pc_tight": "pinn_lstm_gate",
    "pc_model_only": "pinn_lstm_gate",
}
MOTION_PRESETS: dict[str, dict] = {
    "cv_baseline": {},
    "pinn_lstm": {},
    "pinn_lstm_gate": {},
    # tighten growth rates 3x: sigma_parallel ~3.9 m at t=20 s
    "pc_tight": {"parallel_rate": 0.05, "perp_rate": 0.027, "z_rate": 0.013, "z_climb_rate": 0.01},
    # no motion covariance at all: Sigma = diag(RMSE_k^2) only (sub-metre)
    "pc_model_only": {
        "parallel_base": 0.0, "parallel_rate": 0.0, "parallel_time_rate": 0.0,
        "perp_base": 0.0, "perp_rate": 0.0, "perp_time_rate": 0.0,
        "z_base": 0.0, "z_rate": 0.0, "z_climb_rate": 0.0,
    },
}


def scenario_label(sid: str) -> str:
    return {"C": "conflict", "N": "near_miss", "S": "no_conflict"}.get(sid[:1], "other")


def load_all_scenarios() -> dict[str, list[np.ndarray]]:
    """sid -> [seq_drone1, seq_drone2] on the shared 1 s grid (length 120).

    ``GAZEBO_SCENARIO_LIST`` (optional) points at a one-column CSV of scenario
    ids and freezes the evaluation set.  The paper's tables are all computed on
    the 237-scenario snapshot in ``runs/Gazebo/scenario_snapshot_237.csv``;
    two ``_paired_var`` CSVs were added to the dataset afterwards, so without
    the freeze the denominators would silently become 239.
    """
    scenarios: dict[str, list[np.ndarray]] = {}
    for split in ("train", "test"):
        seqs, _ctxs, sids, counts = load_gazebo_conflict_collection(
            DATA_DIR,
            min_sequence_len=HISTORY_SECONDS + PRED_SECONDS,
            state_columns=STATE_COLUMNS,
            split=split,
            test_ratio=TEST_RATIO,
            seed=SEED,
        )
        idx = 0
        for sid, n in zip(sids, counts):
            scenarios[sid] = seqs[idx : idx + n]
            idx += n

    freeze = getenv("GAZEBO_SCENARIO_LIST")
    if freeze:
        keep = set(pd.read_csv(freeze, dtype={"scenario_id": str})["scenario_id"])
        missing = keep - set(scenarios)
        if missing:
            raise FileNotFoundError(f"{len(missing)} frozen scenarios absent from {DATA_DIR}: "
                                    f"{sorted(missing)[:5]}")
        scenarios = {s: v for s, v in scenarios.items() if s in keep}
    return scenarios


def load_manifest() -> pd.DataFrame:
    return pd.read_csv(Path(DATA_DIR) / "manifest_120s.csv").set_index("scenario_id")


def load_variant_predictor(name: str, device: torch.device):
    """Returns predict(history) -> (20, 6): [x,y,z,vx,vy,vz] per predicted step."""
    if name == "cv_baseline":
        def predict(history: np.ndarray) -> np.ndarray:
            last = history[-1]
            ks = np.arange(1, PRED_SECONDS + 1, dtype=np.float32)
            pos = last[None, :3] + last[None, 3:6] * ks[:, None]
            vel = np.broadcast_to(last[None, 3:6], (PRED_SECONDS, 3))
            return np.concatenate([pos, vel], axis=1)
        return predict

    ckpt_path = OUT_DIR / name / "checkpoint.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = build_model(ckpt["config"]).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    norm = None
    if ckpt.get("normalizer"):
        from guces.data import Normalizer

        norm = Normalizer.from_state_dict(ckpt["normalizer"])
    mean = torch.as_tensor(norm.mean, device=device)
    std = torch.as_tensor(norm.std, device=device)

    @torch.no_grad()
    def predict(history: np.ndarray) -> np.ndarray:
        h = torch.as_tensor(history, dtype=torch.float32, device=device)[None]
        h = (h - mean) / std
        out = model(h, None)
        pred = (out["states"][0] * std + mean).cpu().numpy()
        return pred[:, :6]
    return predict


def measure_predictor_rmse(name: str, scenarios: dict[str, list[np.ndarray]],
                           sids: list[str], device) -> np.ndarray:
    """Per-horizon per-channel RMSE [20, 3] measured on the given (train) scenarios."""
    predict = load_variant_predictor(PREDICTOR_ALIAS.get(name, name), device)
    sq = np.zeros((PRED_SECONDS, 3), dtype=np.float64)
    count = 0
    for sid in sids:
        d1, d2 = scenarios[sid]
        for t in RMSE_ISSUE_TIMES:
            for seq in (d1, d2):
                hist = seq[t - HISTORY_SECONDS + 1 : t + 1]
                if len(hist) < HISTORY_SECONDS:
                    continue
                pred = predict(hist.astype(np.float32))
                true = seq[t + 1 : t + 1 + PRED_SECONDS, :3]
                if len(true) < PRED_SECONDS:
                    continue
                sq += (pred[:, :3] - true) ** 2
                count += 1
    rmse = np.sqrt(sq / max(count, 1))
    print(f"[{name}] RMSE(k) measured on {count} windows; "
          f"step1={np.round(rmse[0], 2)} step10={np.round(rmse[9], 2)} step20={np.round(rmse[19], 2)}")
    return rmse


def step_covariances(pred: np.ndarray, rmse: np.ndarray,
                     motion_params: dict | None = None) -> list[np.ndarray]:
    """Sigma(k) = diag(RMSE_k^2) + motion covariance, per prediction step."""
    covs = []
    for k in range(PRED_SECONDS):
        model_cov = np.diag(rmse[k] ** 2)
        motion_cov = build_motion_covariance(pred[k, 3:6], horizon=k + 1, dt=DT,
                                             params=motion_params)
        covs.append(model_cov + motion_cov)
    return covs


def pairwise_pc_series(means1: np.ndarray, covs1: list[np.ndarray],
                       means2: np.ndarray, covs2: list[np.ndarray]) -> np.ndarray:
    """Conflict probability per prediction step via the sparse-grid overlap."""
    offsets = neighbor_offsets_within_distance(VOXEL_SIZE, SAFETY_DISTANCE)
    pc = np.zeros(PRED_SECONDS)
    for k in range(PRED_SECONDS):
        mi, ci = means1[k], covs1[k]
        mj, cj = means2[k], covs2[k]
        # cheap screen: the truncation boxes must come within D, else Pc = 0
        eig_i = np.sort(np.linalg.eigvalsh(ci))[::-1]
        eig_j = np.sort(np.linalg.eigvalsh(cj))[::-1]
        chi2 = 11.345  # chi2(0.99, df=3)
        r_i = float(np.sqrt(eig_i[0] * chi2))
        r_j = float(np.sqrt(eig_j[0] * chi2))
        if np.linalg.norm(mi - mj) > r_i + r_j + SAFETY_DISTANCE + 2 * VOXEL_SIZE:
            continue
        gi = create_sparse_probability_grid(mi, ci, VOXEL_SIZE, GRID_CONFIDENCE)
        gj = create_sparse_probability_grid(mj, cj, VOXEL_SIZE, GRID_CONFIDENCE)
        pc[k] = _fast_pairwise_pc(gi, gj, offsets)
    return pc


def _fast_pairwise_pc(grid_i: dict, grid_j: dict, offsets: list[tuple[int, int, int]]) -> float:
    """Vectorized equivalent of pairwise_conflict_probability_grid.

    Same math: P_c = sum_g P_i(g) * sum_{h in N_D(g)} P_j(h). Voxels outside the
    interaction zone (grid_i box intersected with grid_j box grown by D) have
    zero neighbor mass, so restricting to that zone is exact.
    """
    ii = np.asarray(grid_i["indices"], dtype=np.int64)
    pi = np.asarray(grid_i["probabilities"], dtype=float)
    ij = np.asarray(grid_j["indices"], dtype=np.int64)
    pj = np.asarray(grid_j["probabilities"], dtype=float)
    if ii.size == 0 or ij.size == 0:
        return 0.0

    grow = int(np.ceil(SAFETY_DISTANCE / VOXEL_SIZE))
    lo = np.maximum(ii.min(axis=0), ij.min(axis=0) - grow)
    hi = np.minimum(ii.max(axis=0), ij.max(axis=0) + grow)
    # per-axis emptiness check first (cheap): the boxes must overlap after growth
    if np.any(lo > hi):
        return 0.0

    dims = (hi - lo + 1)
    if int(np.prod(dims)) > 8_000_000:  # safety valve, should not trigger
        return 0.0

    def fill(indices: np.ndarray, probs: np.ndarray, pad: int = 0) -> np.ndarray:
        dense = np.zeros(tuple(dims + 2 * pad), dtype=np.float64)
        loc = indices - (lo - pad)
        inside = np.all((loc >= 0) & (loc < np.asarray(dims) + 2 * pad), axis=1)
        np.add.at(dense, tuple(loc[inside].T), probs[inside])
        return dense

    pad = grow
    dense_i = fill(ii, pi)
    dense_j = fill(ij, pj, pad=pad)

    # dilate grid_j's mass over the safety-distance neighborhood
    dilated = np.zeros_like(dense_j)
    for ox, oy, oz in offsets:
        sx = slice(grow + ox, grow + ox + dims[0])
        sy = slice(grow + oy, grow + oy + dims[1])
        sz = slice(grow + oz, grow + oz + dims[2])
        dilated[grow : grow + dims[0], grow : grow + dims[1], grow : grow + dims[2]] += dense_j[sx, sy, sz]
    pc = float(np.dot(dense_i.ravel(), dilated[grow : grow + dims[0], grow : grow + dims[1], grow : grow + dims[2]].ravel()))
    return float(np.clip(pc, 0.0, 1.0))


def actual_min_separation(seqs: list[np.ndarray]) -> float:
    d1, d2 = seqs[0][:, :3], seqs[1][:, :3]
    n = min(len(d1), len(d2))
    return float(np.linalg.norm(d1[:n] - d2[:n], axis=1).min())


TRIGGER_STATS: list[dict] = []


def evaluate_variant(name: str, rmse: np.ndarray, scenarios: dict[str, list[np.ndarray]],
                     manifest: pd.DataFrame, device,
                     motion_params: dict | None = None) -> pd.DataFrame:
    predict = load_variant_predictor(PREDICTOR_ALIAS.get(name, name), device)
    rows = []
    for sid, seqs in scenarios.items():
        d1, d2 = seqs
        per_issue = {}
        for t in ISSUE_TIMES:
            h1 = d1[t - HISTORY_SECONDS + 1 : t + 1]
            h2 = d2[t - HISTORY_SECONDS + 1 : t + 1]
            if len(h1) < HISTORY_SECONDS or len(h2) < HISTORY_SECONDS:
                continue
            p1 = predict(h1.astype(np.float32))
            p2 = predict(h2.astype(np.float32))
            c1 = np.stack(step_covariances(p1, rmse, motion_params))
            c2 = np.stack(step_covariances(p2, rmse, motion_params))
            if USE_TRIGGER_INDEX:
                series, st = scene_pc_series(
                    [p1[:, :3], p2[:, :3]], [c1, c2],
                    safety_distance=SAFETY_DISTANCE,
                    voxel_size=VOXEL_SIZE,
                    cell_size=TRIGGER_CELL,
                    confidence=GRID_CONFIDENCE,
                    return_stats=True,
                )
                pc = series[(0, 1)]
                TRIGGER_STATS.append({"variant": name, "scenario": sid, "t": t, **st})
            else:
                pc = pairwise_pc_series(p1[:, :3], [c for c in c1],
                                        p2[:, :3], [c for c in c2])
            per_issue[t] = pc
        if not per_issue:
            continue
        row = {
            "scenario": sid,
            "label": scenario_label(sid),
            "actual_min_d": actual_min_separation(seqs),
            "cpa_t_s": float(manifest.loc[sid, "cpa_t_s"]) if sid in manifest.index else np.nan,
        }
        for t, pc in per_issue.items():
            row[f"pc_max_t{t}"] = float(pc.max())
            for band, (a, b) in BANDS.items():
                if band != "fused":
                    row[f"pc_{band}_t{t}"] = float(pc[a - 1 : b].max())
        # earliest issue whose fused Pc crosses the default threshold
        first = next((t for t in ISSUE_TIMES if t in per_issue and per_issue[t].max() > PROB_THRESHOLD), None)
        row["first_alert_t"] = first if first is not None else -1
        row["lead_time_s"] = (row["cpa_t_s"] - first) if first is not None else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


TEST_SCENARIOS = 20


def detection_metrics(detail: pd.DataFrame, name: str) -> pd.DataFrame:
    rows = []
    col_of = {}
    for t in ISSUE_TIMES:
        for band, (a, b) in BANDS.items():
            if band == "fused":
                col_of[(t, band)] = f"pc_max_t{t}"
            else:
                col_of[(t, band)] = f"pc_{band}_t{t}"
    for thr in PROB_SWEEP:
        for scope in ("test-20", "all-100"):
            sub = detail if scope == "all-100" else detail.iloc[-TEST_SCENARIOS:]
            y_true = (sub["label"] == "conflict").to_numpy()
            for band in BANDS:
                # scenario-level decision from this band: earliest issue alerting in that band
                if band == "fused":
                    alerted = np.zeros(len(sub), dtype=bool)
                    firsts = np.full(len(sub), np.nan)
                    for ti, t in enumerate(ISSUE_TIMES):
                        col = f"pc_max_t{t}"
                        if col not in sub:
                            continue
                        hit = (sub[col] > thr).to_numpy()
                        new = hit & ~alerted
                        firsts[new] = sub.loc[new, "cpa_t_s"].to_numpy() - t
                        alerted |= hit
                    leads = firsts[alerted & ~np.isnan(firsts)]
                else:
                    alerted = np.zeros(len(sub), dtype=bool)
                    firsts = np.full(len(sub), np.nan)
                    for t in ISSUE_TIMES:
                        col = f"pc_{band}_t{t}"
                        if col not in sub:
                            continue
                        hit = (sub[col] > thr).to_numpy()
                        new = hit & ~alerted
                        firsts[new] = sub.loc[new, "cpa_t_s"].to_numpy() - t
                        alerted |= hit
                    leads = firsts[alerted & ~np.isnan(firsts)]
                tp = int((y_true & alerted).sum())
                fn = int((y_true & ~alerted).sum())
                fp = int((~y_true & alerted).sum())
                tn = int((~y_true & ~alerted).sum())
                rows.append(
                    {
                        "variant": name,
                        "scope": scope,
                        "threshold": thr,
                        "band": band,
                        "conflict_recall": tp / max(tp + fn, 1),
                        "fa_nearmiss": int((sub["label"].eq("near_miss").to_numpy() & alerted).sum()),
                        "fa_noconflict": int((sub["label"].eq("no_conflict").to_numpy() & alerted).sum()),
                        "false_alarms": fp,
                        "n_nonconflict": int((~y_true).sum()),
                        "precision": tp / max(tp + fp, 1),
                        "accuracy": (tp + tn) / max(tp + fn + fp + tn, 1),
                        "mean_lead_s": float(leads.mean()) if len(leads) else np.nan,
                        "min_lead_s": float(leads.min()) if len(leads) else np.nan,
                        "tp": tp, "fn": fn, "fp": fp, "tn": tn,
                    }
                )
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    device = get_device("cuda" if torch.cuda.is_available() else "cpu")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    experiments = sys.argv[1:] or EXPERIMENTS
    scenarios = load_all_scenarios()
    manifest = load_manifest()
    sids = sorted(scenarios)
    train_sids = [
        s for s in sids
        if s not in set(
            load_gazebo_conflict_collection(
                DATA_DIR,
                min_sequence_len=HISTORY_SECONDS + PRED_SECONDS,
                state_columns=STATE_COLUMNS,
                split="test",
                test_ratio=TEST_RATIO,
                seed=SEED,
            )[2]
        )
    ]
    global TEST_SCENARIOS
    TEST_SCENARIOS = len(sids) - len(train_sids)

    # train-pool scenarios first, test scenarios last (iloc[-20:] selects test)
    test_sid_set = set(sids) - set(train_sids)
    ordered = {**{s: scenarios[s] for s in sids if s in set(train_sids)},
               **{s: scenarios[s] for s in sids if s in test_sid_set}}

    print(f"device={device} | scenarios={len(sids)} (test={TEST_SCENARIOS})")
    print(f"issue times={ISSUE_TIMES} | coverage {min(ISSUE_TIMES)+1}-{max(ISSUE_TIMES)+PRED_SECONDS}s")
    print(f"cpa range={manifest['cpa_t_s'].min():.0f}-{manifest['cpa_t_s'].max():.0f}s | D={SAFETY_DISTANCE} m")
    print(f"prob threshold={PROB_THRESHOLD} | voxel={VOXEL_SIZE} m | confidence={GRID_CONFIDENCE}")
    print(f"bands: { {k: v for k, v in BANDS.items()} }\n")

    check_line = "trigger index: OFF (all-pairs loop)"
    if USE_TRIGGER_INDEX:
        # the broad phase must not move a single P_c value: compare against the
        # brute-force all-pairs integral on real predictions
        chk = train_sids[:6]
        rmse_chk = measure_predictor_rmse("cv_baseline", scenarios, chk, device)
        predict_chk = load_variant_predictor("cv_baseline", device)
        worst = 0.0
        n_series = 0
        n_bad = 0
        n_steps = 0
        for sid in chk[:3]:
            d1, d2 = scenarios[sid]
            for t in (95, 105, 115):
                p1 = predict_chk(d1[t - HISTORY_SECONDS + 1 : t + 1].astype(np.float32))
                p2 = predict_chk(d2[t - HISTORY_SECONDS + 1 : t + 1].astype(np.float32))
                c1 = np.stack(step_covariances(p1, rmse_chk))
                c2 = np.stack(step_covariances(p2, rmse_chk))
                ref = pairwise_pc_series(p1[:, :3], [c for c in c1], p2[:, :3], [c for c in c2])
                got = scene_pc_series([p1[:, :3], p2[:, :3]], [c1, c2],
                                      safety_distance=SAFETY_DISTANCE, voxel_size=VOXEL_SIZE,
                                      cell_size=TRIGGER_CELL, confidence=GRID_CONFIDENCE)[(0, 1)]
                diff = np.abs(ref - got)
                worst = max(worst, float(diff.max()))
                n_bad += int(np.sum(diff > 1e-12))
                n_steps += len(diff)
                n_series += 1
        check_line = (f"trigger index: ON (cell={TRIGGER_CELL} m, 3x3x3 query) | "
                      f"self-check vs all-pairs: max|dPc|={worst:.2e}, "
                      f"{n_bad}/{n_steps} steps differ >1e-12 over {n_series} pair-issues")
        print(check_line + "\n")

    detail_frames, metric_frames, cov_frames = [], [], []
    rmse_cache: dict[str, np.ndarray] = {}
    for name in experiments:
        alias = PREDICTOR_ALIAS.get(name, name)
        if alias not in rmse_cache:
            rmse_cache[alias] = measure_predictor_rmse(alias, scenarios, train_sids, device)
        rmse = rmse_cache[alias]
        motion_params = MOTION_PRESETS.get(name, {})
        detail = evaluate_variant(name, rmse, ordered, manifest, device,
                                  motion_params=motion_params or None)
        detail.insert(0, "variant", name)
        detail_frames.append(detail)
        metrics = detection_metrics(detail, name)
        metric_frames.append(metrics)

        # coverage / physical-truth diagnostics at the default threshold
        cov_end = max(ISSUE_TIMES) + PRED_SECONDS + 0.3
        for scope in ("test-20", "all-100"):
            sub = detail if scope == "all-100" else detail.iloc[-TEST_SCENARIOS:]
            alert = np.zeros(len(sub), dtype=bool)
            firsts = np.full(len(sub), np.nan)
            for t in ISSUE_TIMES:
                if f"pc_max_t{t}" not in sub:
                    continue
                hit = (sub[f"pc_max_t{t}"] > PROB_THRESHOLD).to_numpy()
                new = hit & ~alert
                firsts[new] = sub.loc[new, "cpa_t_s"].to_numpy() - t
                alert |= hit
            conflicts = sub["label"].eq("conflict").to_numpy()
            in_cov = conflicts & (sub["cpa_t_s"].to_numpy() <= cov_end)
            out_cov = conflicts & ~in_cov
            phys_true = sub["actual_min_d"] < SAFETY_DISTANCE
            cov_frames.append(pd.DataFrame([{
                "variant": name, "scope": scope,
                "recall_cpa_within": float((alert & in_cov).sum() / max(int(in_cov.sum()), 1)),
                "n_cpa_within": int(in_cov.sum()),
                "recall_cpa_beyond": float((alert & out_cov).sum() / max(int(out_cov.sum()), 1)),
                "n_cpa_beyond": int(out_cov.sum()),
                "physical_recall": float((phys_true.to_numpy() & alert).sum() / max(int(phys_true.sum()), 1)),
                "physical_n": int(phys_true.sum()),
                "physical_false_alarms": int((~phys_true.to_numpy() & alert).sum()),
                "physical_nonconflict_n": int((~phys_true).sum()),
                "mean_lead_s": float(np.nanmean(firsts[alert])) if np.any(alert) else np.nan,
            }]))

        sub = metrics[(metrics["scope"] == "test-20") & (metrics["threshold"] == PROB_THRESHOLD)]
        mp = MOTION_PRESETS.get(name, {})
        sigma20 = (mp.get("parallel_base", 0.5)
                   + mp.get("parallel_rate", 0.15) * 3.4 * PRED_SECONDS * DT)
        preset = (f"sigma_par@20s={sigma20:.1f}m" if name != "pc_model_only"
                  else "motion cov OFF (model RMSE only)")
        print(f"[{name}] test-20 @{PROB_THRESHOLD} ({preset}): " +
              " | ".join(f"{r.band}: recall={r.conflict_recall:.0%} FA={int(r.false_alarms)}/{int(r.n_nonconflict)}"
                         for r in sub.itertuples()))
        print()

    detail_df = pd.concat(detail_frames, ignore_index=True)
    metric_df = pd.concat(metric_frames, ignore_index=True)
    cov_df = pd.concat(cov_frames, ignore_index=True)

    detail_df.to_csv(OUT_DIR / "conflict_detection_detail.csv", index=False, encoding="utf-8-sig")
    metric_df.to_csv(OUT_DIR / "conflict_detection_metrics.csv", index=False, encoding="utf-8-sig")
    cov_df.to_csv(OUT_DIR / "conflict_detection_coverage.csv", index=False, encoding="utf-8-sig")

    idx_line = "trigger index: disabled"
    if TRIGGER_STATS:
        idx_df = pd.DataFrame(TRIGGER_STATS)
        idx_df.to_csv(OUT_DIR / "trigger_index_stats.csv", index=False, encoding="utf-8-sig")
        n_steps = len(idx_df) * PRED_SECONDS
        n_trig = int(idx_df["pairs_triggered"].sum())
        n_grid = int(idx_df["grids_built"].sum())
        n_full = int(idx_df["grids_full"].sum())
        idx_line = (f"trigger index ({TRIGGER_CELL} m cells): {n_trig}/{n_steps} pair-steps "
                    f"evaluated ({n_trig / max(n_steps, 1):.1%}), {n_grid}/{n_full} grids built, "
                    f"{idx_df['voxels'].sum() / max(len(idx_df), 1):.0f} voxels/issue "
                    f"(trigger {idx_df['t_trigger_s'].mean() * 1e3:.1f} ms, "
                    f"build {idx_df['t_build_s'].mean() * 1e3:.0f} ms, "
                    f"pc {idx_df['t_pc_s'].mean() * 1e3:.0f} ms per 20-step horizon)")

    lines = [
        f"Conflict detection (probability space) | issues {ISSUE_TIMES}, D={SAFETY_DISTANCE} m",
        f"Sigma(k)=diag(RMSE_k^2)+motion cov | voxel={VOXEL_SIZE} | chi2 conf={GRID_CONFIDENCE}",
        f"alert rule: max P_c in band > threshold (default {PROB_THRESHOLD})",
        check_line,
        idx_line,
        "",
        "=== detection sweep (threshold x band) ===",
        metric_df.to_string(index=False),
        "",
        "=== coverage / physical-truth diagnostics (default threshold) ===",
        cov_df.to_string(index=False),
        "",
        f"saved: {OUT_DIR / 'conflict_detection_metrics.csv'}",
        f"saved: {OUT_DIR / 'conflict_detection_detail.csv'}",
        f"saved: {OUT_DIR / 'conflict_detection_coverage.csv'}",
        f"done in {time.time() - t0:.0f}s",
    ]
    report = "\n".join(lines)
    (OUT_DIR / "conflict_detection.txt").write_text(report, encoding="utf-8")
    print("\n" + report)


if __name__ == "__main__":
    main()
