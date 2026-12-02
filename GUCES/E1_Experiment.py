"""E1 main-comparison experiment runner (paper Table 1).

Trains/evaluates the method against baselines on the UAV Delivery scenario
folder (file-level split: 4 wind files train, the unseen 90-deg crosswind
file validates). Results are collected into one comparison table:

  runs/E1/summary.csv   machine-readable
  runs/E1/summary.txt   the table printed below, ready to paste

Run from the project root:

  .venv/Scripts/python.exe E1_Experiment.py

Existing checkpoints under runs/E1/<name>/ are reused; only missing models are
trained. Set FORCE_RETRAIN = True to retrain from scratch.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from guces.config import load_config  # noqa: E402
from guces.model import build_model  # noqa: E402
from guces.train import make_datasets, resolve_window_config  # noqa: E402
from guces.utils import get_device, to_device  # noqa: E402

# ========= Simple switches =========
# Pick which variants run. Available:
#   cv_baseline          analytic constant-velocity extrapolation (no training)
#   lstm_vanilla         LSTM, no anchor, no physics loss, plain normalized MSE
#   transformer_vanilla  Transformer, same as above
#   lstm_gain            + channel gains only (isolates the rebalanced loss)
#   lstm_anchor          + CV anchor only (isolates the residual anchor)
#   pinn_lstm            ours: CV anchor + channel gains + adaptive physics loss
#   pinn_lstm_gate       ours + residual gate (the "stay silent when unsure" fix)
#   pinn_gate_gain_only  gate without physics loss (isolates the gate itself)
#   pinn_transformer     ours with the Transformer backbone (optional extra row)
EXPERIMENTS = [
    "cv_baseline",
    "lstm_vanilla",
    "lstm_gain",
    "lstm_anchor",
    "pinn_lstm",
    "pinn_lstm_gate",
]

DATA_PATH = os.getenv("UAV_DATA_DIR", "<path-to-uav-delivery-logs>")
CONFIG_TEMPLATE = "configs/simoutputlog.yaml"
OUT_DIR = ROOT / "runs" / "E1"

TRAIN_EPOCHS = 200
FORCE_RETRAIN = False
USE_GPU = True
BATCH_SIZE = 256
WINDOW_STRIDE = 10
SEED = 42

# 200 epochs only helps if the LR decays and the run stops once the selection
# metric stalls; otherwise it just overfits past the optimum (the 60-epoch
# transformer peaked at epoch 11 and then degraded for 50 epochs straight).
LR_SCHEDULER = "cosine"
EARLY_STOP_PATIENCE = 40

# Checkpoint selection metric. The paper reports position ADE/FDE, so pick the
# epoch by a position metric too. "data" (the default in train.py) is dominated
# by the velocity channels: a model can look equal on data loss while its
# 20-s position error is 2.7x worse, which is exactly what the first
# transformer run did. Options: pos_mae_10_20s | pos_mae_0_5s | data | mae.
MODEL_SELECTION = "pos_mae_10_20s"

# The variant that the paper reports as THE proposed method (Table 1 headline
# row, all later figures and the conflict-prediction pipeline use its ckpt).
# Keep this in sync with whatever wins after the 200-epoch run.
PAPER_MAIN = "pinn_lstm_gate"

# Row roles shown in the summary, so the table itself says which rows are
# baselines, which are ablations, and which one is the proposed method.
ROW_ROLE = {
    "cv_baseline": "baseline",
    "lstm_vanilla": "baseline",
    "transformer_vanilla": "baseline",
    "lstm_gain": "ablation",
    "lstm_anchor": "ablation",
    "pinn_lstm": "ablation",
    "pinn_gate_gain_only": "ablation",
    "pinn_transformer": "ablation",
    "pinn_transformer_gate": "ablation",
    "pinn_lstm_gate": "MAIN",
}

# Per-variant overrides. The Transformer needs a lower LR: its epoch-1 data
# loss blows up to ~23 (vs ~0.12 for the LSTM), i.e. the default 1e-3 is past
# its stability edge.
EPOCH_OVERRIDES: dict[str, int] = {}
LR_OVERRIDES: dict[str, float] = {
    "transformer_vanilla": 3.0e-4,
    "pinn_transformer": 3.0e-4,
    "pinn_transformer_gate": 3.0e-4,
}

# "Maneuver" windows = final-position CV error exceeds this many meters.
HARD_WINDOW_CV_FDE = 1.0
HORIZONS = (5, 10, 20)  # seconds; pred_len must be >= the largest value

# E2 maneuver buckets, evaluated on the ground-truth window (history+future).
TURN_DEG = 30.0     # cumulative heading change over the whole window
VS_LIMIT = 1.5      # m/s, climb/descent threshold
ACCEL_LIMIT = 0.8   # m/s^2, ground-speed change threshold
MANEUVER_BUCKETS = ("turn", "climb", "descent", "accel", "straight")


# ========= Variant definitions =========
# Each entry overrides the base config; everything not listed stays at the
# shared E1 setting (same split, windows, optimizer) so the comparison is fair.
VARIANTS: dict[str, dict] = {
    "lstm_vanilla": {
        ("model", "anchor"): "last_state",
        ("loss", "weight_mode"): "fixed",
        ("loss", "lambda_phy"): 0.0,
        ("loss", "lambda_direction"): 0.0,
        ("loss", "lambda_smooth"): 0.0,
        ("loss", "use_channel_gains"): False,
    },
    "transformer_vanilla": {
        ("model", "arch"): "transformer",
        ("model", "anchor"): "last_state",
        ("loss", "weight_mode"): "fixed",
        ("loss", "lambda_phy"): 0.0,
        ("loss", "lambda_direction"): 0.0,
        ("loss", "lambda_smooth"): 0.0,
        ("loss", "use_channel_gains"): False,
    },
    # Ablation chain: add one ingredient at a time so the paper can attribute
    # the gain to a specific component instead of the whole bundle.
    "lstm_gain": {
        ("model", "anchor"): "last_state",
        ("loss", "weight_mode"): "fixed",
        ("loss", "lambda_phy"): 0.0,
        ("loss", "lambda_direction"): 0.0,
        ("loss", "lambda_smooth"): 0.0,
        ("loss", "use_channel_gains"): True,
    },
    "lstm_anchor": {
        ("model", "anchor"): "constant_velocity",
        ("loss", "weight_mode"): "fixed",
        ("loss", "lambda_phy"): 0.0,
        ("loss", "lambda_direction"): 0.0,
        ("loss", "lambda_smooth"): 0.0,
        ("loss", "use_channel_gains"): True,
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
    # Gate without the physics term: isolates the gate from the PINN machinery.
    "pinn_gate_gain_only": {
        ("model", "arch"): "lstm",
        ("model", "anchor"): "constant_velocity",
        ("model", "use_residual_gate"): True,
        ("loss", "weight_mode"): "fixed",
        ("loss", "lambda_phy"): 0.0,
        ("loss", "lambda_direction"): 0.0,
        ("loss", "lambda_smooth"): 0.0,
        ("loss", "use_channel_gains"): True,
    },
    "pinn_transformer": {
        ("model", "arch"): "transformer",
        ("model", "anchor"): "constant_velocity",
        ("model", "use_residual_gate"): False,
        ("loss", "weight_mode"): "adaptive",
        ("loss", "use_channel_gains"): True,
    },
    # Same recipe as the paper's LSTM main method but with the Transformer
    # trunk. Only needed if the paper wants a backbone comparison row.
    "pinn_transformer_gate": {
        ("model", "arch"): "transformer",
        ("model", "anchor"): "constant_velocity",
        ("model", "use_residual_gate"): True,
        ("loss", "weight_mode"): "adaptive",
        ("loss", "use_channel_gains"): True,
    },
    # Wind-context ablation on the FINAL paper recipe (gate + anchor + gains +
    # adaptive physics). pinn_lstm_gate is already the no-context baseline
    # (context_mode=none); this variant adds the 3-dim wind vector
    # (speed, sin(dir), cos(dir)) as input. Comparison answers: does
    # environmental context help when everything else is held fixed?
    "pinn_lstm_gate_wind": {
        ("model", "arch"): "lstm",
        ("model", "anchor"): "constant_velocity",
        ("model", "use_residual_gate"): True,
        ("loss", "weight_mode"): "adaptive",
        ("loss", "use_channel_gains"): True,
        ("data", "context_mode"): "wind",
        ("model", "context_dim"): 3,
    },
}


def build_variant_config(name: str) -> dict:
    cfg = load_config(str(ROOT / CONFIG_TEMPLATE))
    cfg["seed"] = SEED
    cfg["device"] = "cuda" if USE_GPU and torch.cuda.is_available() else "cpu"
    cfg["data"]["max_files"] = None
    cfg["data"]["window_stride"] = WINDOW_STRIDE
    cfg["data"]["batch_size"] = BATCH_SIZE
    cfg["data"]["pred_seconds"] = 20.0
    cfg["model"]["use_physics_residual_feedback"] = False
    cfg["train"]["epochs"] = EPOCH_OVERRIDES.get(name, TRAIN_EPOCHS)
    if name in LR_OVERRIDES:
        cfg["train"]["learning_rate"] = LR_OVERRIDES[name]
    cfg["train"]["model_selection"] = MODEL_SELECTION
    cfg["train"]["lr_scheduler"] = LR_SCHEDULER
    cfg["train"]["early_stop_patience"] = EARLY_STOP_PATIENCE
    cfg["train"]["output_dir"] = str(OUT_DIR / name)
    if name != "cv_baseline":
        for (section, key), value in VARIANTS[name].items():
            cfg[section][key] = value
    resolve_window_config(cfg)
    return cfg


def stale_reason(ckpt_path: Path, cfg: dict) -> str | None:
    """Why an existing checkpoint cannot be reused for this run (None = reusable).

    A checkpoint trained under a different recipe is not a valid row in the
    paper table. This guards against silently mixing a 60-epoch run selected by
    `data` with a 200-epoch run selected by `pos_mae_10_20s`, or a run without
    the residual gate.
    """
    if not ckpt_path.exists():
        return "no checkpoint"
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except Exception as exc:  # corrupted / partial write
        return f"unreadable checkpoint ({exc.__class__.__name__})"
    old = ckpt.get("config", {}) or {}
    old_train = old.get("train", {})
    old_loss = old.get("loss", {})
    old_model = old.get("model", {})
    new_train = cfg["train"]
    new_loss = cfg["loss"]
    new_model = cfg["model"]
    checks = [
        ("selection_metric", ckpt.get("selection_metric"), new_train["model_selection"]),
        ("epochs", old_train.get("epochs"), new_train["epochs"]),
        ("lr_scheduler", old_train.get("lr_scheduler", "none"), new_train["lr_scheduler"]),
        ("batch_size", old_train.get("batch_size"), new_train.get("batch_size")),
        ("arch", old_model.get("arch"), new_model.get("arch")),
        ("anchor", old_model.get("anchor"), new_model.get("anchor")),
        ("use_residual_gate", old_model.get("use_residual_gate", False), new_model.get("use_residual_gate", False)),
        ("weight_mode", old_loss.get("weight_mode"), new_loss.get("weight_mode")),
        ("use_channel_gains", old_loss.get("use_channel_gains", True), new_loss.get("use_channel_gains", True)),
        ("lambda_phy", old_loss.get("lambda_phy"), new_loss.get("lambda_phy")),
        ("context_mode", (old.get("data", {}) or {}).get("context_mode", "none"),
         cfg["data"].get("context_mode", "none")),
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
    planned = int(cfg["train"]["epochs"])
    print(
        f"[{name}] training up to {planned} epochs "
        f"(cosine LR, early stop patience={EARLY_STOP_PATIENCE} on {MODEL_SELECTION}) ..."
    )
    t0 = time.time()
    from guces.train import main as train_main

    sys.argv = ["train", "--config", str(cfg_path), "--data", DATA_PATH]
    train_main()
    print(f"[{name}] training done in {(time.time() - t0) / 60:.1f} min")
    return ckpt_path


def evaluate(name: str, cfg: dict, device: torch.device) -> tuple[dict, list[dict]]:
    """One pass over the validation set -> (main row, maneuver bucket rows)."""
    _, val_set = make_datasets(cfg, DATA_PATH, synthetic=False)
    normalizer = val_set.normalizer
    loader = torch.utils.data.DataLoader(
        val_set, batch_size=cfg["data"]["batch_size"], shuffle=False
    )
    model = None
    if name != "cv_baseline":
        ckpt = torch.load(OUT_DIR / name / "checkpoint.pt", map_location="cpu", weights_only=False)
        model = build_model(cfg).to(device)
        model.load_state_dict(ckpt["model"])
        model.eval()

    dt = cfg["data"].get("effective_dt", cfg["data"]["dt"])
    pred_len = cfg["data"]["pred_len"]
    ks = torch.arange(1, pred_len + 1, device=device, dtype=torch.float32)

    sums = {f"ade_{h}": 0.0 for h in HORIZONS}
    sums.update({f"fde_{h}": 0.0 for h in HORIZONS})
    sums.update({f"cv_ade_{h}": 0.0 for h in HORIZONS})
    sums.update({f"cv_fde_{h}": 0.0 for h in HORIZONS})
    # Horizontal-only (xy) errors: conflict detection cares about lateral
    # separation, and the 3D ADE silently mixes vertical error into it.
    sums.update({f"h_ade_{h}": 0.0 for h in HORIZONS})
    sums.update({f"h_fde_{h}": 0.0 for h in HORIZONS})
    hard = {k: 0.0 for k in ("windows", "ade", "fde", "cv_ade", "cv_fde", "h_ade", "wins")}
    # Lateral-critical subset: CV horizontal endpoint error > 1 m. On this
    # dataset almost every "hard" window is a vertical (climb/landing) failure,
    # so this second mask is the one that actually speaks to conflict risk.
    hard_h = {k: 0.0 for k in ("windows", "ade", "fde", "h_fde", "wins")}
    buckets = {
        b: {k: 0.0 for k in ("windows", "ade", "fde", "cv_ade", "cv_fde", "h_ade", "v_fde", "wins")}
        for b in MANEUVER_BUCKETS
    }
    n_windows = 0
    win_ade20: list[torch.Tensor] = []   # per-window 20-s ADE, for the P90 tail
    win_fde20: list[torch.Tensor] = []
    win_hfde20: list[torch.Tensor] = []

    def window_maneuvers(batch) -> dict[str, torch.Tensor]:
        """Classify each window by what the UAV actually did in it.

        Uses the ground-truth history + future of the window, so the bucket
        reflects the flight regime rather than the model's own error. The
        categories overlap (a climbing turn counts in both), except
        ``straight`` which requires all three thresholds to stay unbroken.
        """
        hist = normalizer.inverse_tensor(batch["history"])
        fut = normalizer.inverse_tensor(batch["future"])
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

    with torch.no_grad():
        for batch in loader:
            batch = to_device(batch, device)
            true = normalizer.inverse_tensor(batch["future"])[..., :3]
            anchor = normalizer.inverse_tensor(batch["history"][:, -1]).to(device)
            cv = anchor[:, None, :3] + anchor[:, None, 3:6] * dt * ks.view(1, -1, 1)

            if model is not None:
                out = model(batch["history"], batch.get("context"))
                pred = normalizer.inverse_tensor(out["states"])[..., :3]
            else:
                pred = cv

            err = torch.linalg.norm(pred - true, dim=-1)    # (B, T)
            err_cv = torch.linalg.norm(cv - true, dim=-1)   # (B, T)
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

            mask = err_cv[:, -1] > HARD_WINDOW_CV_FDE
            hard["windows"] += int(mask.sum())
            if int(mask.sum()) > 0:
                hard["ade"] += float(err[mask][:, :].mean()) * int(mask.sum())
                hard["fde"] += float(err[mask][:, -1].mean()) * int(mask.sum())
                hard["cv_ade"] += float(err_cv[mask][:, :].mean()) * int(mask.sum())
                hard["cv_fde"] += float(err_cv[mask][:, -1].mean()) * int(mask.sum())
                hard["h_ade"] += float(err_h[mask][:, :].mean()) * int(mask.sum())
                hard["wins"] += int((err[mask].mean(dim=1) < err_cv[mask].mean(dim=1)).sum())

            hmask = err_cv_h[:, -1] > HARD_WINDOW_CV_FDE
            hard_h["windows"] += int(hmask.sum())
            if int(hmask.sum()) > 0:
                nh = int(hmask.sum())
                hard_h["ade"] += float(err[hmask].mean(dim=1).sum())
                hard_h["fde"] += float(err[hmask][:, -1].sum())
                hard_h["h_fde"] += float(err_h[hmask][:, -1].sum())
                hard_h["wins"] += int((err[hmask].mean(dim=1) < err_cv[hmask].mean(dim=1)).sum())

            for bucket, bmask in window_maneuvers(batch).items():
                n_b = int(bmask.sum())
                if n_b == 0:
                    continue
                acc = buckets[bucket]
                acc["windows"] += n_b
                acc["ade"] += float(err[bmask].mean(dim=1).sum())
                acc["fde"] += float(err[bmask][:, -1].sum())
                acc["cv_ade"] += float(err_cv[bmask].mean(dim=1).sum())
                acc["cv_fde"] += float(err_cv[bmask][:, -1].sum())
                acc["h_ade"] += float(err_h[bmask].mean(dim=1).sum())
                acc["v_fde"] += float(err_v[bmask][:, -1].sum())
                acc["wins"] += int((err[bmask].mean(dim=1) < err_cv[bmask].mean(dim=1)).sum())

    row: dict[str, float] = {"name": name}
    for h in HORIZONS:
        row[f"ADE_{h}s"] = sums[f"ade_{h}"] / n_windows
        row[f"FDE_{h}s"] = sums[f"fde_{h}"] / n_windows
        if name == "cv_baseline":
            row[f"ADE_{h}s"] = sums[f"cv_ade_{h}"] / n_windows
            row[f"FDE_{h}s"] = sums[f"cv_fde_{h}"] / n_windows
    if name == "cv_baseline":
        row["CV_ADE_20s"] = row["ADE_20s"]
        row["CV_FDE_20s"] = row["FDE_20s"]
    else:
        row["CV_ADE_20s"] = sums["cv_ade_20"] / n_windows
        row["CV_FDE_20s"] = sums["cv_fde_20"] / n_windows
    hw = max(hard["windows"], 1)
    row["hard_windows"] = hard["windows"] / n_windows
    row["hard_ADE"] = hard["ade"] / hw
    row["hard_FDE"] = hard["fde"] / hw
    row["hard_hADE"] = hard["h_ade"] / hw
    row["hard_CV_ADE"] = hard["cv_ade"] / hw
    row["hard_CV_FDE"] = hard["cv_fde"] / hw
    row["hard_win_rate"] = hard["wins"] / hw
    row["val_windows"] = n_windows
    for h in HORIZONS:
        row[f"hADE_{h}s"] = sums[f"h_ade_{h}"] / n_windows
        row[f"hFDE_{h}s"] = sums[f"h_fde_{h}"] / n_windows
    # Tail risk: the per-window 20-s ADE distribution, not the mean.
    all_ade = torch.cat(win_ade20)
    row["ADE_20s_P50"] = float(all_ade.median())
    row["ADE_20s_P90"] = float(torch.quantile(all_ade, 0.90))
    row["ADE_20s_P99"] = float(torch.quantile(all_ade, 0.99))

    hwh = max(hard_h["windows"], 1)
    row["hardH_windows"] = hard_h["windows"] / n_windows
    row["hardH_ADE"] = hard_h["ade"] / hwh
    row["hardH_FDE"] = hard_h["fde"] / hwh
    row["hardH_hFDE"] = hard_h["h_fde"] / hwh
    row["hardH_win_rate"] = hard_h["wins"] / hwh

    # Failure rate: the error distribution on this dataset is strongly
    # bimodal (P50 = 0.01 m, P99 = tens of meters), so "how often does the
    # model miss by more than 1 m" says more than any mean.
    fde20 = torch.cat(win_fde20)
    hfde20 = torch.cat(win_hfde20)
    row["fail_20s"] = float((fde20 > HARD_WINDOW_CV_FDE).float().mean())
    row["fail_h_20s"] = float((hfde20 > HARD_WINDOW_CV_FDE).float().mean())
    row["FDE_20s_P99"] = float(torch.quantile(fde20, 0.99))

    bucket_rows = []
    for bname in MANEUVER_BUCKETS:
        acc = buckets[bname]
        n_b = max(int(acc["windows"]), 1)
        bucket_rows.append(
            {
                "name": name,
                "bucket": bname,
                "share": acc["windows"] / n_windows,
                "ADE_20s": acc["ade"] / n_b,
                "FDE_20s": acc["fde"] / n_b,
                "hADE_20s": acc["h_ade"] / n_b,
                "vFDE_20s": acc["v_fde"] / n_b,
                "CV_ADE_20s": acc["cv_ade"] / n_b,
                "CV_FDE_20s": acc["cv_fde"] / n_b,
                "win_rate": acc["wins"] / n_b,
                "windows": int(acc["windows"]),
            }
        )
    return row, bucket_rows


def main() -> None:
    experiments = list(EXPERIMENTS)
    if len(sys.argv) > 1:
        # Command line overrides the switch, e.g.
        #   python E1_Experiment.py cv_baseline pinn_lstm
        experiments = sys.argv[1:]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device("cuda" if USE_GPU else "cpu")
    print(f"device: {device}")
    print(f"data: {DATA_PATH}")
    print(f"proposed method: {PAPER_MAIN} (ckpt: {OUT_DIR / PAPER_MAIN / 'checkpoint.pt'})")
    print(f"experiments: {experiments}\n")

    rows = []
    bucket_rows: list[dict] = []
    for name in experiments:
        if name != "cv_baseline" and name not in VARIANTS:
            print(f"[{name}] unknown variant, skipped")
            continue
        cfg = build_variant_config(name)
        if name != "cv_baseline":
            train_variant(name, cfg)
        t0 = time.time()
        row, brows = evaluate(name, cfg, device)
        rows.append(row)
        bucket_rows.extend(brows)
        print(
            f"[{name}] eval done in {time.time() - t0:.0f}s | "
            f"ADE20={row['ADE_20s']:.3f} FDE20={row['FDE_20s']:.3f} "
            f"hard_FDE={row['hard_FDE']:.3f} win={100 * row['hard_win_rate']:.1f}%\n"
        )

    df = pd.DataFrame(rows).set_index("name")
    csv_path = OUT_DIR / "summary.csv"
    txt_path = OUT_DIR / "summary.txt"
    df.to_csv(csv_path, encoding="utf-8-sig")
    # Keep a per-run copy: running a subset later overwrites summary.csv, and
    # the archived copy means no earlier numbers are lost.
    stamp = time.strftime("%Y%m%d_%H%M")
    df.to_csv(OUT_DIR / f"summary_{stamp}.csv", encoding="utf-8-sig")

    acc_cols = ["ADE_10s", "ADE_20s", "FDE_20s", "hADE_20s", "hFDE_20s",
                "CV_ADE_20s", "CV_FDE_20s"]
    rob_cols = ["ADE_20s_P90", "FDE_20s_P99", "fail_20s", "fail_h_20s",
                "hard_FDE", "hard_win_rate", "hardH_hFDE", "hardH_win_rate"]
    pct_cols = {"hard_win_rate", "hardH_win_rate", "fail_20s", "fail_h_20s", "hardH_windows"}

    def render(cols: list[str]) -> pd.DataFrame:
        out = df[cols].copy()
        for c in cols:
            if c in pct_cols:
                out[c] = out[c].map(lambda v: f"{100 * v:.1f}%")
            else:
                out[c] = out[c].map(lambda v: f"{v:.3f}")
        out.insert(
            0,
            "role",
            ["MAIN" if n == PAPER_MAIN else ROW_ROLE.get(n, "ablation") for n in df.index],
        )
        return out

    acc_table = render(acc_cols)
    rob_table = render(rob_cols)

    lines = [
        f"E1 main comparison | val = unseen 90-deg crosswind file | "
        f"hard = windows with CV 3D FDE > {HARD_WINDOW_CV_FDE} m | "
        f"hardH = windows with CV horizontal FDE > {HARD_WINDOW_CV_FDE} m "
        f"({100 * float(df['hardH_windows'].iloc[0]):.1f}% of val)",
        f"proposed method (paper Table 1 headline row): {PAPER_MAIN}",
        "",
        "accuracy (meters, 3D unless prefixed with h):",
        "",
        acc_table.to_string(),
        "",
        "robustness (tail + failure rate + subset win rates):",
        "",
        rob_table.to_string(),
        "",
        f"saved: {csv_path}",
        f"saved: {txt_path}",
        f"saved: {OUT_DIR / f'summary_{stamp}.csv'} (per-run archive)",
    ]

    if bucket_rows:
        bdf = pd.DataFrame(bucket_rows)
        bdf.to_csv(OUT_DIR / "summary_maneuver.csv", encoding="utf-8-sig")
        bdf.to_csv(OUT_DIR / f"summary_maneuver_{stamp}.csv", encoding="utf-8-sig")
        bt = bdf.pivot(index="name", columns="bucket")
        order = [b for b in MANEUVER_BUCKETS if b in bdf["bucket"].unique()]
        cols = []
        for metric in ("ADE_20s", "FDE_20s", "win_rate", "share"):
            for b in order:
                if (metric, b) in bt.columns:
                    cols.append((metric, b))
        bt = bt[cols]
        formatted = bt.copy()
        for (metric, _b) in cols:
            if metric == "win_rate":
                formatted[(metric, _b)] = bt[(metric, _b)].map(lambda v: f"{100 * v:.1f}%")
            elif metric == "share":
                formatted[(metric, _b)] = bt[(metric, _b)].map(lambda v: f"{100 * v:.1f}%")
            else:
                formatted[(metric, _b)] = bt[(metric, _b)].map(lambda v: f"{v:.3f}")
        formatted.columns = [f"{m.replace('_20s', '')}_{b}" for m, b in cols]
        # Horizontal-only ADE per bucket: separates "cannot predict the turn"
        # from "cannot predict the climb", which the 3D ADE blends together.
        hbt = bdf.pivot(index="name", columns="bucket", values="hADE_20s")
        hbt = hbt[[b for b in order]].map(lambda v: f"{v:.3f}")
        hbt.columns = [f"hADE_{b}" for b in order]
        lines += [
            "",
            f"E2 maneuver buckets (ground-truth window classification; "
            f"turn>={TURN_DEG:.0f}deg, |vs|>={VS_LIMIT} m/s, |a|>={ACCEL_LIMIT} m/s^2)",
            "",
            formatted.to_string(),
            "",
            "horizontal-only (xy) ADE, same buckets:",
            "",
            hbt.to_string(),
            f"saved: {OUT_DIR / 'summary_maneuver.csv'}",
        ]

    report = "\n".join(lines)
    txt_path.write_text(report, encoding="utf-8")
    print("\n" + report)


if __name__ == "__main__":
    main()
