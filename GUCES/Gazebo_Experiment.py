"""Gazebo conflict-100 trajectory prediction experiment.

Usage:

    .venv/Scripts/python.exe Gazebo_Experiment.py                  # all variants
    .venv/Scripts/python.exe Gazebo_Experiment.py cv_baseline pinn_lstm_gate

Data : set GAZEBO_DATA_DIR to the extracted GUCES scenario directory
       100 scenarios x 120 s x 2 drones, 10 Hz -> resampled to 1 Hz.
Grouping (a new prediction episode every 5 s): every 5 s a new prediction episode starts, i.e.
       window stride = 5 s. With a 20 s history + 20 s prediction window on a
       120 s scenario that gives 17 episodes per drone.
Split: scenarios are shuffled once (fixed seed) and split 80 train-pool / 20
       test; the train pool is further split 60 train / 20 val by train.py.
       Test scenarios are never seen in training or model selection.
"""

from __future__ import annotations

import math
import sys
import time
from os import getenv
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from guces.data import (  # noqa: E402
    Normalizer,
    TrajectoryWindowDataset,
    load_gazebo_conflict_collection,
)
from guces.model import build_model  # noqa: E402
from guces.train import (  # noqa: E402
    get_device,
    make_datasets,
    resolve_window_config,
)

# ========= Simple switches =========
#   cv_baseline       analytic constant-velocity extrapolation (no training)
#   lstm_vanilla      LSTM, no anchor, no physics loss, plain normalized MSE
#   pinn_lstm         CV anchor + channel gains + adaptive physics loss
#   pinn_lstm_gate    ours + residual gate  <- paper main method
#   gate_uav_transfer   zero-shot: UAV Delivery ckpt + its own normalizer
#                       (isolates the coordinate-frame mismatch: it collapses)
#   gate_uav_gnorm      zero-shot: UAV ckpt + the Gazebo train normalizer
#                       (isolates the dynamics mismatch: speeds differ ~6x)
EXPERIMENTS = [
    "cv_baseline",
    "lstm_vanilla",
    "pinn_lstm",
    "pinn_lstm_gate",
    "gate_uav_transfer",
    "gate_uav_gnorm",
]

DATA_DIR = Path(getenv("GAZEBO_DATA_DIR") or ROOT / "runs" / "Gazebo" / "data_merged_147")
UAV_CKPT = ROOT / "runs" / "E1" / "pinn_lstm_gate" / "checkpoint.pt"
CONFIG_TEMPLATE = ROOT / "configs" / "simoutputlog.yaml"
OUT_DIR = ROOT / "runs" / "Gazebo"

HISTORY_SECONDS = 20
PRED_SECONDS = 20
STRIDE_SECONDS = 5          # new prediction episode every 5 s
TRAIN_RATIO = 0.75          # of the 80-scenario train pool -> 60 train / 20 val
TEST_RATIO = 0.2            # of all 100 scenarios -> 20 held-out test scenarios
SEED = 42

TRAIN_EPOCHS = 200
EARLY_STOP_PATIENCE = 40
MODEL_SELECTION = "pos_mae_10_20s"
FORCE_RETRAIN = False
USE_GPU = True
BATCH_SIZE = 256

PAPER_MAIN = "pinn_lstm_gate"
ROW_ROLE = {
    "cv_baseline": "baseline",
    "lstm_vanilla": "baseline",
    "pinn_lstm": "ablation",
    "pinn_lstm_gate": "MAIN",
    "gate_uav_transfer": "zero-shot",
    "gate_uav_gnorm": "zero-shot",
}

HARD_WINDOW_CV_FDE = 1.0
HORIZONS = (5, 10, 20)
TURN_DEG = 30.0
VS_LIMIT = 1.5
ACCEL_LIMIT = 0.8
CPA_HALF_WINDOW = 10.0  # windows overlapping CPA +/- this many seconds

MANEUVER_BUCKETS = ("turn", "climb", "descent", "accel", "straight")
LABEL_ORDER = ("conflict", "near_miss", "no_conflict")
SUBTYPE_ORDER = ("head_on", "crossing", "overtaking", "converging")


def scenario_label(sid: str) -> str:
    return {"C": "conflict", "N": "near_miss", "S": "no_conflict"}.get(sid[:1], "other")


def scenario_subtype(sid: str) -> str:
    for st in SUBTYPE_ORDER:
        if st in sid:
            return st
    return "other"


def load_cpa_times() -> dict[str, float]:
    manifest = Path(DATA_DIR) / "manifest_120s.csv"
    if not manifest.exists():
        return {}
    df = pd.read_csv(manifest)
    return dict(zip(df["scenario_id"], df["cpa_t_s"].astype(float)))


CPA_TIMES = load_cpa_times()


def build_variant_config(name: str) -> dict:
    with open(CONFIG_TEMPLATE, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    cfg["data"].update(
        format="gazebo_conflict",
        dt=1.0,
        temporal_stride=1,
        history_seconds=HISTORY_SECONDS,
        pred_seconds=PRED_SECONDS,
        window_stride=STRIDE_SECONDS,
        train_ratio=TRAIN_RATIO,
        gazebo_split="train",
        gazebo_test_ratio=TEST_RATIO,
        gazebo_seed=SEED,
        context_mode="none",
        context_dim=0,
        batch_size=BATCH_SIZE,
    )
    cfg["model"]["use_physics_residual_feedback"] = False
    cfg["train"].update(
        epochs=TRAIN_EPOCHS,
        model_selection=MODEL_SELECTION,
        lr_scheduler="cosine",
        early_stop_patience=EARLY_STOP_PATIENCE,
        output_dir=str(OUT_DIR / name),
    )

    overrides = {
        "lstm_vanilla": {
            ("model", "anchor"): "last_state",
            ("loss", "weight_mode"): "fixed",
            ("loss", "lambda_phy"): 0.0,
            ("loss", "lambda_direction"): 0.0,
            ("loss", "lambda_smooth"): 0.0,
            ("loss", "use_channel_gains"): False,
        },
        "pinn_lstm": {
            ("model", "arch"): "lstm",
            ("model", "anchor"): "constant_velocity",
            ("model", "use_residual_gate"): False,
            ("loss", "weight_mode"): "adaptive",
            ("loss", "use_channel_gains"): True,
        },
        "pinn_lstm_gate": {
            ("model", "arch"): "lstm",
            ("model", "anchor"): "constant_velocity",
            ("model", "use_residual_gate"): True,
            ("loss", "weight_mode"): "adaptive",
            ("loss", "use_channel_gains"): True,
        },
    }
    if name in overrides:
        for (section, key), value in overrides[name].items():
            cfg[section][key] = value
    resolve_window_config(cfg)
    return cfg


def data_fingerprint() -> str:
    """Scenario-id list fingerprint so a dataset change invalidates checkpoints."""
    files = sorted((Path(DATA_DIR) / "actual_csv").glob("*_actual.csv"))
    split = Path(DATA_DIR) / "scenario_split.csv"
    assignments = split.read_text(encoding="utf-8") if split.exists() else ""
    return "|".join(f.stem for f in files) + assignments


def stale_reason(ckpt_path: Path, cfg: dict) -> str | None:
    fp_path = ckpt_path.parent / "data_fingerprint.txt"
    if not fp_path.exists():
        return "no data fingerprint (dataset may have changed)"
    if fp_path.read_text(encoding="utf-8") != data_fingerprint():
        return "dataset changed"
    if not ckpt_path.exists():
        return "no checkpoint"
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except Exception as exc:
        return f"unreadable checkpoint ({exc.__class__.__name__})"
    old = ckpt.get("config", {}) or {}
    checks = [
        ("selection_metric", ckpt.get("selection_metric"), cfg["train"]["model_selection"]),
        ("epochs", old.get("train", {}).get("epochs"), cfg["train"]["epochs"]),
        ("window_stride", old.get("data", {}).get("window_stride"), cfg["data"]["window_stride"]),
        ("gazebo_seed", old.get("data", {}).get("gazebo_seed"), cfg["data"]["gazebo_seed"]),
        ("train_ratio", old.get("data", {}).get("train_ratio"), cfg["data"]["train_ratio"]),
        ("anchor", old.get("model", {}).get("anchor"), cfg["model"].get("anchor")),
        ("use_residual_gate", old.get("model", {}).get("use_residual_gate", False), cfg["model"].get("use_residual_gate", False)),
        ("weight_mode", old.get("loss", {}).get("weight_mode"), cfg["loss"]["weight_mode"]),
        ("use_channel_gains", old.get("loss", {}).get("use_channel_gains", True), cfg["loss"].get("use_channel_gains", True)),
    ]
    diffs = [f"{k}: ckpt={a} vs now={b}" for k, a, b in checks if a != b]
    return "; ".join(diffs) if diffs else None


def train_variant(name: str, cfg: dict) -> Path:
    out_dir = Path(cfg["train"]["output_dir"])
    ckpt_path = out_dir / "checkpoint.pt"
    if not FORCE_RETRAIN:
        reason = stale_reason(ckpt_path, cfg)
        if reason is None:
            print(f"[{name}] checkpoint matches this recipe, skip training ({ckpt_path})")
            return ckpt_path
        print(f"[{name}] retraining: {reason}")
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = OUT_DIR / f"cfg_{name}.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(
        f"[{name}] training up to {int(cfg['train']['epochs'])} epochs "
        f"(cosine LR, early stop patience={EARLY_STOP_PATIENCE} on {MODEL_SELECTION}) ..."
    )
    t0 = time.time()
    from guces.train import main as train_main

    sys.argv = ["train", "--config", str(cfg_path), "--data", str(DATA_DIR)]
    train_main()
    (out_dir / "data_fingerprint.txt").write_text(data_fingerprint(), encoding="utf-8")
    print(f"[{name}] training done in {(time.time() - t0) / 60:.1f} min")
    return ckpt_path


def load_trained_model(ckpt_path: Path, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = build_model(ckpt["config"]).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    normalizer = (
        Normalizer.from_state_dict(ckpt["normalizer"]) if ckpt.get("normalizer") else None
    )
    return model, normalizer


def build_test_set(normalizer: Normalizer | None) -> tuple[TrajectoryWindowDataset, list[str]]:
    cfg = build_variant_config("cv_baseline")
    min_len = cfg["data"]["history_len"] + cfg["data"]["pred_len"]
    seqs, ctxs, sids, _counts = load_gazebo_conflict_collection(
        DATA_DIR,
        min_sequence_len=min_len,
        state_columns=cfg["data"].get("state_columns"),
        split="test",
        test_ratio=TEST_RATIO,
        seed=SEED,
    )
    ds = TrajectoryWindowDataset(
        seqs,
        ctxs,
        history_len=cfg["data"]["history_len"],
        pred_len=cfg["data"]["pred_len"],
        window_stride=cfg["data"]["window_stride"],
        normalizer=normalizer,
        fit_normalizer=False,
    )
    return ds, sids


def window_maneuvers(hist: torch.Tensor, fut: torch.Tensor) -> dict[str, torch.Tensor]:
    yaw = torch.cat([hist[..., 6], fut[..., 6]], dim=1)
    vs = torch.cat([hist[..., 5], fut[..., 5]], dim=1)
    gs = torch.cat([hist[..., 3:5], fut[..., 3:5]], dim=1).norm(dim=-1)
    turn = yaw.diff(dim=1).abs().sum(dim=1) * (180.0 / math.pi)
    accel = gs.diff(dim=1).abs().max(dim=1).values
    vs_max = vs.abs().max(dim=1).values
    return {
        "turn": turn >= TURN_DEG,
        "climb": vs.max(dim=1).values >= VS_LIMIT,
        "descent": vs.min(dim=1).values <= -VS_LIMIT,
        "accel": accel >= ACCEL_LIMIT,
        "straight": (turn < TURN_DEG) & (vs_max < VS_LIMIT) & (accel < ACCEL_LIMIT),
    }


def new_acc() -> dict[str, float]:
    return {k: 0.0 for k in ("n", "ade", "fde", "cv_ade", "cv_fde", "h_ade", "v_fde", "wins")}


def gazebo_train_normalizer() -> Normalizer:
    """Normalizer fitted on the Gazebo train split only (no test leakage)."""
    cfg = build_variant_config("cv_baseline")
    train_set, _ = make_datasets(cfg, DATA_DIR, synthetic=False)
    return train_set.normalizer


def evaluate(name: str, device: torch.device) -> tuple[dict, list[dict], list[dict]]:
    """One pass over the held-out test scenarios."""
    cfg = build_variant_config(name)

    model, normalizer = None, None
    if name == "gate_uav_transfer":
        model, normalizer = load_trained_model(UAV_CKPT, device)
        print(f"[{name}] zero-shot transfer from {UAV_CKPT.name} (UAV normalizer)")
    elif name == "gate_uav_gnorm":
        model, _ = load_trained_model(UAV_CKPT, device)
        normalizer = gazebo_train_normalizer()
        print(f"[{name}] zero-shot transfer from {UAV_CKPT.name} (Gazebo train normalizer)")
    elif name != "cv_baseline":
        ckpt_path = Path(cfg["train"]["output_dir"]) / "checkpoint.pt"
        model, normalizer = load_trained_model(ckpt_path, device)

    test_set, scenario_ids = build_test_set(normalizer)
    loader = torch.utils.data.DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False)
    # window -> scenario mapping: 2 drone sequences per scenario, in order
    seq_scenario = [scenario_ids[i // 2] for i in range(2 * len(scenario_ids))]
    win_scenario = [seq_scenario[seq_idx] for seq_idx, _ in test_set.index]

    dt = float(cfg["data"].get("effective_dt", cfg["data"]["dt"]))
    pred_len = cfg["data"]["pred_len"]
    # All error bookkeeping happens on CPU (models run on GPU, outputs are
    # pulled back before inverse-normalizing), so ks stays on CPU too.
    ks = torch.arange(1, pred_len + 1, dtype=torch.float32)

    sums = {f"{p}_{h}": 0.0 for p in ("ade", "fde", "cv_ade", "cv_fde", "h_ade", "h_fde") for h in HORIZONS}
    hard = new_acc()
    hard_h = new_acc()
    buckets = {b: new_acc() for b in MANEUVER_BUCKETS}
    labels = {b: new_acc() for b in LABEL_ORDER}
    subtypes = {b: new_acc() for b in SUBTYPE_ORDER}
    cpa_near = new_acc()
    n_windows = 0
    win_ade20: list[torch.Tensor] = []
    win_fde20: list[torch.Tensor] = []
    win_hfde20: list[torch.Tensor] = []
    idx_offset = 0
    scen: dict[str, dict] = {}

    with torch.no_grad():
        for batch in loader:
            hist_cpu = batch["history"]
            fut_cpu = batch["future"]
            true = normalizer.inverse_tensor(fut_cpu)[..., :3] if normalizer else fut_cpu[..., :3]
            anchor = normalizer.inverse_tensor(hist_cpu[:, -1]) if normalizer else hist_cpu[:, -1]
            cv = anchor[:, None, :3] + anchor[:, None, 3:6] * dt * ks.view(1, -1, 1)

            if model is not None:
                hist = hist_cpu.to(device)
                ctx = batch.get("context")
                ctx = ctx.to(device) if torch.is_tensor(ctx) else ctx
                out = model(hist, ctx)
                pred = (
                    normalizer.inverse_tensor(out["states"].detach().cpu())[..., :3]
                    if normalizer
                    else out["states"].detach().cpu()[..., :3]
                )
            else:
                pred = cv

            err = torch.linalg.norm(pred - true, dim=-1)
            err_cv = torch.linalg.norm(cv - true, dim=-1)
            err_h = torch.linalg.norm(pred[..., :2] - true[..., :2], dim=-1)
            err_cv_h = torch.linalg.norm(cv[..., :2] - true[..., :2], dim=-1)
            err_v = (pred[..., 2] - true[..., 2]).abs()

            b = err.shape[0]
            n_windows += b
            win_ade20.append(err.mean(dim=1).cpu())
            win_fde20.append(err[:, -1].cpu())
            win_hfde20.append(err_h[:, -1].cpu())
            for h in HORIZONS:
                sums[f"ade_{h}"] += float(err[:, :h].mean()) * b
                sums[f"fde_{h}"] += float(err[:, h - 1].mean()) * b
                sums[f"cv_ade_{h}"] += float(err_cv[:, :h].mean()) * b
                sums[f"cv_fde_{h}"] += float(err_cv[:, h - 1].mean()) * b
                sums[f"h_ade_{h}"] += float(err_h[:, :h].mean()) * b
                sums[f"h_fde_{h}"] += float(err_h[:, h - 1].mean()) * b

            def acc_add(acc: dict, mask: torch.Tensor) -> None:
                m = mask
                nb = int(m.sum())
                if nb == 0:
                    return
                acc["n"] += nb
                acc["ade"] += float(err[m].mean(dim=1).sum())
                acc["fde"] += float(err[m][:, -1].sum())
                acc["cv_ade"] += float(err_cv[m].mean(dim=1).sum())
                acc["cv_fde"] += float(err_cv[m][:, -1].sum())
                acc["h_ade"] += float(err_h[m].mean(dim=1).sum())
                acc["v_fde"] += float(err_v[m][:, -1].sum())
                acc["wins"] += int((err[m].mean(dim=1) < err_cv[m].mean(dim=1)).sum())

            mask_cv_fail = err_cv[:, -1] > HARD_WINDOW_CV_FDE
            acc_add(hard, mask_cv_fail)
            acc_add(hard_h, err_cv_h[:, -1] > HARD_WINDOW_CV_FDE)

            mans = window_maneuvers(hist_cpu, fut_cpu)
            for bucket, m in mans.items():
                acc_add(buckets[bucket], m)

            sids_b = win_scenario[idx_offset: idx_offset + b]
            starts = [test_set.index[i][1] for i in range(idx_offset, idx_offset + b)]
            for j, sid in enumerate(sids_b):
                s = scen.setdefault(sid, {"n": 0, "ade": 0.0, "fde": 0.0,
                                          "cv_ade": 0.0, "cv_fde": 0.0, "h_fde": 0.0})
                s["n"] += 1
                s["ade"] += float(err[j].mean())
                s["fde"] += float(err[j, -1])
                s["cv_ade"] += float(err_cv[j].mean())
                s["cv_fde"] += float(err_cv[j, -1])
                s["h_fde"] += float(err_h[j, -1])
            labels_list, subs_list, cpa_list = [], [], []
            for sid, start in zip(sids_b, starts):
                labels_list.append(scenario_label(sid))
                subs_list.append(scenario_subtype(sid))
                cpa = CPA_TIMES.get(sid)
                if cpa is not None:
                    overlap = (start <= cpa + CPA_HALF_WINDOW) and (start + HISTORY_SECONDS + PRED_SECONDS >= cpa - CPA_HALF_WINDOW)
                    cpa_list.append(bool(overlap))
                else:
                    cpa_list.append(False)
            acc_add(labels["conflict"], torch.tensor([l == "conflict" for l in labels_list]))
            acc_add(labels["near_miss"], torch.tensor([l == "near_miss" for l in labels_list]))
            acc_add(labels["no_conflict"], torch.tensor([l == "no_conflict" for l in labels_list]))
            for st in SUBTYPE_ORDER:
                acc_add(subtypes[st], torch.tensor([s == st for s in subs_list]))
            acc_add(cpa_near, torch.tensor(cpa_list))
            idx_offset += b

    row: dict[str, float] = {"name": name}
    for h in HORIZONS:
        row[f"ADE_{h}s"] = sums[f"ade_{h}"] / n_windows
        row[f"FDE_{h}s"] = sums[f"fde_{h}"] / n_windows
        row[f"hADE_{h}s"] = sums[f"h_ade_{h}"] / n_windows
        row[f"hFDE_{h}s"] = sums[f"h_fde_{h}"] / n_windows
        if name == "cv_baseline":
            row[f"ADE_{h}s"] = sums[f"cv_ade_{h}"] / n_windows
            row[f"FDE_{h}s"] = sums[f"cv_fde_{h}"] / n_windows
    row["CV_ADE_20s"] = sums["cv_ade_20"] / n_windows
    row["CV_FDE_20s"] = sums["cv_fde_20"] / n_windows

    def acc_row(acc: dict, tag: str, denom: int | None = None) -> dict:
        n = max(int(acc["n"]), 1)
        r = {"name": name, "bucket": tag, "windows": int(acc["n"]),
             "share": acc["n"] / (denom or n_windows)}
        r.update({
            "ADE_20s": acc["ade"] / n,
            "FDE_20s": acc["fde"] / n,
            "hADE_20s": acc["h_ade"] / n,
            "vFDE_20s": acc["v_fde"] / n,
            "CV_ADE_20s": acc["cv_ade"] / n,
            "CV_FDE_20s": acc["cv_fde"] / n,
            "win_rate": acc["wins"] / n,
        })
        return r

    hw, hwh = max(hard["n"], 1), max(hard_h["n"], 1)
    row["hard_windows"] = hard["n"] / n_windows
    row["hard_ADE"] = hard["ade"] / hw
    row["hard_FDE"] = hard["fde"] / hw
    row["hard_win_rate"] = hard["wins"] / hw
    row["hardH_windows"] = hard_h["n"] / n_windows
    row["hardH_ADE"] = hard_h["ade"] / hwh
    row["hardH_FDE"] = hard_h["fde"] / hwh
    row["hardH_win_rate"] = hard_h["wins"] / hwh
    all_ade = torch.cat(win_ade20)
    fde20 = torch.cat(win_fde20)
    hfde20 = torch.cat(win_hfde20)
    row["ADE_20s_P50"] = float(all_ade.median())
    row["ADE_20s_P90"] = float(torch.quantile(all_ade, 0.90))
    row["ADE_20s_P99"] = float(torch.quantile(all_ade, 0.99))
    row["FDE_20s_P99"] = float(torch.quantile(fde20, 0.99))
    row["fail_20s"] = float((fde20 > HARD_WINDOW_CV_FDE).float().mean())
    row["fail_h_20s"] = float((hfde20 > HARD_WINDOW_CV_FDE).float().mean())
    row["val_windows"] = n_windows

    bucket_rows = [acc_row(buckets[b], b) for b in MANEUVER_BUCKETS]
    bucket_rows += [acc_row(labels[b], b) for b in LABEL_ORDER]
    bucket_rows += [acc_row(subtypes[b], b) for b in SUBTYPE_ORDER if subtypes[b]["n"]]
    bucket_rows.append(acc_row(cpa_near, "cpa_near"))

    scen_rows = [
        {"name": name, "scenario_id": sid, "windows": s["n"],
         "ADE_20s": s["ade"] / max(s["n"], 1), "FDE_20s": s["fde"] / max(s["n"], 1),
         "hFDE_20s": s["h_fde"] / max(s["n"], 1),
         "CV_ADE_20s": s["cv_ade"] / max(s["n"], 1), "CV_FDE_20s": s["cv_fde"] / max(s["n"], 1)}
        for sid, s in scen.items()
    ]
    return row, bucket_rows, scen_rows


def render(df: pd.DataFrame, cols: list[str], pct: set[str]) -> pd.DataFrame:
    out = df[cols].copy()
    for c in cols:
        if c in pct:
            out[c] = out[c].map(lambda v: f"{100 * v:.1f}%")
        else:
            out[c] = out[c].map(lambda v: f"{v:.3f}")
    out.insert(0, "role", ["MAIN" if n == PAPER_MAIN else ROW_ROLE.get(n, "ablation") for n in df.index])
    return out


def main() -> None:
    experiments = list(EXPERIMENTS)
    if len(sys.argv) > 1:
        experiments = sys.argv[1:]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device("cuda" if USE_GPU else "cpu")
    print(f"device: {device}")
    print(f"data: {DATA_DIR}")
    print(f"windows: every {STRIDE_SECONDS} s | history {HISTORY_SECONDS} s | predict {PRED_SECONDS} s")
    print(f"proposed method: {PAPER_MAIN}")
    print(f"experiments: {experiments}\n")

    rows: list[dict] = []
    bucket_rows: list[dict] = []
    scen_rows: list[dict] = []
    _test_ds, test_sids = build_test_set(None)  # only to count held-out scenarios
    n_test_scenarios = len(test_sids)
    del _test_ds
    for name in experiments:
        if name not in ({"cv_baseline", "gate_uav_transfer", "gate_uav_gnorm"} | set(ROW_ROLE)):
            print(f"[{name}] unknown variant, skipped")
            continue
        cfg = build_variant_config(name)
        if name not in ("cv_baseline", "gate_uav_transfer", "gate_uav_gnorm"):
            train_variant(name, cfg)
        t0 = time.time()
        row, brows, srows = evaluate(name, device)
        rows.append(row)
        bucket_rows.extend(brows)
        scen_rows.extend(srows)
        print(
            f"[{name}] eval done in {time.time() - t0:.0f}s | "
            f"ADE20={row['ADE_20s']:.3f} FDE20={row['FDE_20s']:.3f} "
            f"hADE20={row['hADE_20s']:.3f} fail_h={100 * row['fail_h_20s']:.1f}%\n"
        )

    stamp = time.strftime("%Y%m%d_%H%M")
    df = pd.DataFrame(rows).set_index("name")
    df.to_csv(OUT_DIR / "summary.csv", encoding="utf-8-sig")
    df.to_csv(OUT_DIR / f"summary_{stamp}.csv", encoding="utf-8-sig")

    acc_cols = ["ADE_10s", "ADE_20s", "FDE_20s", "hADE_20s", "hFDE_20s", "CV_ADE_20s", "CV_FDE_20s"]
    rob_cols = ["ADE_20s_P90", "FDE_20s_P99", "fail_20s", "fail_h_20s",
                "hard_FDE", "hard_win_rate", "hardH_win_rate"]
    pct = {"fail_20s", "fail_h_20s", "hard_win_rate", "hardH_win_rate"}
    lines = [
        f"Gazebo merged dataset | test = {n_test_scenarios} held-out scenarios | "
        f"predict every {STRIDE_SECONDS} s | hard = CV 3D FDE > {HARD_WINDOW_CV_FDE} m",
        f"proposed method: {PAPER_MAIN}",
        "",
        "accuracy (meters):",
        "",
        render(df, acc_cols, pct).to_string(),
        "",
        "robustness:",
        "",
        render(df, rob_cols, pct).to_string(),
    ]

    if scen_rows:
        sdf = pd.DataFrame(scen_rows)
        sdf.to_csv(OUT_DIR / "per_scenario.csv", index=False, encoding="utf-8-sig")
        sdf.to_csv(OUT_DIR / f"per_scenario_{stamp}.csv", index=False, encoding="utf-8-sig")

    if bucket_rows:
        bdf = pd.DataFrame(bucket_rows)
        bdf.to_csv(OUT_DIR / "summary_buckets.csv", encoding="utf-8-sig")
        bdf.to_csv(OUT_DIR / f"summary_buckets_{stamp}.csv", encoding="utf-8-sig")
        labels_df = bdf[bdf["bucket"].isin(LABEL_ORDER + SUBTYPE_ORDER)]
        pivot = labels_df.pivot(index="name", columns="bucket", values="FDE_20s")
        cols = [c for c in LABEL_ORDER + SUBTYPE_ORDER if c in pivot.columns]
        lines += [
            "",
            "FDE@20s by scenario type (conflict / near-miss / no-conflict and subtypes):",
            "",
            pivot[cols].map(lambda v: f"{v:.3f}").to_string(),
            f"saved: {OUT_DIR / 'summary_buckets.csv'}",
        ]

    report = "\n".join(lines)
    (OUT_DIR / "summary.txt").write_text(report, encoding="utf-8")
    print("\n" + report)


if __name__ == "__main__":
    main()
