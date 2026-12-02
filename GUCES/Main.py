from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import os

import torch
from torch.utils.data import DataLoader

from src.guces.config import load_config
from src.guces.data import TrajectoryWindowDataset
from src.guces.losses import (
    total_loss,
    state_mse,
    state_rmse,
    state_mae,
    state_mape,
    position_mae_for_time_ranges,
)
from src.guces.model import build_model, describe_model
from src.guces.train import make_datasets, resolve_window_config, mae_range_metric_key
from src.guces.utils import ensure_dir, get_device, save_json, set_seed, to_device


# ========= Simple switches =========
MODE = "train"  # train | validate | predict | update_config
DATA_PATH = os.getenv("UAV_DATA_DIR", "<path-to-uav-delivery-logs>")
CONFIG_TEMPLATE = "configs/simoutputlog.yaml"
RUNTIME_CONFIG = "runs/main_runtime_config.yaml"
CHECKPOINT_PATH = "runs/simoutputlog_pilstm/checkpoint.pt"
PREDICTION_OUTPUT = "runs/prediction.csv"

HISTORY_SECONDS = 20
PRED_SECONDS = 20
TEMPORAL_STRIDE = 1
WINDOW_STRIDE = 10
MAX_FILES = None
BATCH_SIZE = 128
USE_GPU = True
TRAIN_EPOCHS = 200
METRIC_MAX_BATCHES = 20
# Backbone selection: "lstm" (PILSTM / PIFeedbackLSTM) or "transformer"
# (TransformerTrajectoryPredictor / PINNTransformerFeedback). Both go through
# build_model, so predict.py and the risk pipeline follow this switch too.
MODEL_ARCH = "lstm"
USE_PHYSICS_RESIDUAL_FEEDBACK = True
PHYSICS_RESIDUAL_FEEDBACK_GAIN = 0.1
USE_VELOCITY_DIRECTION_FEEDBACK = True
LAMBDA_DIRECTION = 0.005

# How the physics loss is weighted against the data loss.
# fixed    -> always lambda_phy, legacy behaviour (physics term dominates)
# warmup   -> 0 for warmup epochs, then ramp up to lambda_phy
# adaptive -> keep physics at PHYSICS_ADAPTIVE_RATIO of the data magnitude
PHYSICS_WEIGHT_MODE = "adaptive"
PHYSICS_WARMUP_EPOCHS = 5
PHYSICS_ADAPTIVE_RATIO = 0.2
MODEL_SELECTION = "data"  # loss | data | mae | rmse

SEED = 42
DEVICE = "auto"
SAVE_RUNTIME_CONFIG = True
RUN_TRAIN_AFTER_UPDATE = True


def build_runtime_config() -> dict:
    cfg = load_config(CONFIG_TEMPLATE)
    cfg["seed"] = SEED
    cfg["data"]["history_seconds"] = HISTORY_SECONDS
    cfg["data"]["pred_seconds"] = PRED_SECONDS
    cfg["data"]["temporal_stride"] = TEMPORAL_STRIDE
    cfg["data"]["window_stride"] = WINDOW_STRIDE
    cfg["data"]["batch_size"] = BATCH_SIZE
    cfg["train"]["epochs"] = TRAIN_EPOCHS
    cfg["train"]["metric_max_batches"] = METRIC_MAX_BATCHES
    cfg["model"]["arch"] = MODEL_ARCH
    cfg["model"]["use_physics_residual_feedback"] = USE_PHYSICS_RESIDUAL_FEEDBACK
    cfg["model"]["feedback_gain"] = PHYSICS_RESIDUAL_FEEDBACK_GAIN
    cfg["model"]["use_velocity_direction_feedback"] = USE_VELOCITY_DIRECTION_FEEDBACK
    cfg["model"].setdefault("feedback_hidden_dim", cfg["model"]["hidden_dim"])
    cfg["loss"]["lambda_direction"] = LAMBDA_DIRECTION
    cfg["loss"]["weight_mode"] = PHYSICS_WEIGHT_MODE
    cfg["loss"]["warmup_epochs"] = PHYSICS_WARMUP_EPOCHS
    cfg["loss"]["adaptive_ratio"] = PHYSICS_ADAPTIVE_RATIO
    cfg["train"]["model_selection"] = MODEL_SELECTION
    if MAX_FILES is not None:
        cfg["data"]["max_files"] = MAX_FILES

    if USE_GPU:
        cfg["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        cfg["device"] = "cpu"

    resolve_window_config(cfg)
    return cfg


def write_runtime_config(cfg: dict) -> Path:
    out = Path(RUNTIME_CONFIG)
    out.parent.mkdir(parents=True, exist_ok=True)
    import yaml

    with out.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    return out


def run_train(config_path: str, data_path: str) -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path("src").resolve())
    cmd = [
        sys.executable,
        "-m",
        "guces.train",
        "--config",
        config_path,
        "--data",
        data_path,
    ]
    subprocess.run(cmd, check=True, env=env)


def run_predict(checkpoint_path: str, data_path: str, output_path: str) -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path("src").resolve())
    cmd = [
        sys.executable,
        "-m",
        "guces.predict",
        "--checkpoint",
        checkpoint_path,
        "--data",
        data_path,
        "--output",
        output_path,
    ]
    subprocess.run(cmd, check=True, env=env)


def run_validate(cfg: dict, data_path: str, checkpoint_path: str) -> None:
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    # Validate with the architecture and window the checkpoint was trained with,
    # not with whatever Main.py currently points at. Without this, switching
    # MODEL_ARCH and then evaluating an old checkpoint fails on state_dict keys.
    trained_cfg = ckpt.get("config")
    if trained_cfg:
        if trained_cfg["data"].get("pred_len") != cfg["data"].get("pred_len"):
            print(
                "warning: checkpoint pred_len="
                f"{trained_cfg['data'].get('pred_len')} but runtime pred_len={cfg['data'].get('pred_len')}; "
                "using the checkpoint config."
            )
        cfg = trained_cfg
        resolve_window_config(cfg)

    set_seed(cfg["seed"])
    device = get_device(cfg["device"])
    train_set, val_set = make_datasets(cfg, data_path, synthetic=False)
    val_loader = DataLoader(val_set, batch_size=cfg["data"]["batch_size"], shuffle=False)

    model = build_model(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    info = describe_model(model)
    print(f"validating {info['class']} (arch={info['arch']}, params={info['num_parameters']:,})")

    totals = {
        "loss": 0.0,
        "data": 0.0,
        "physics": 0.0,
        "direction": 0.0,
        "smooth": 0.0,
        "mse": 0.0,
        "rmse": 0.0,
        "mae": 0.0,
        "mape": 0.0,
    }
    count = 0
    mae_range_totals = {mae_range_metric_key(item): 0.0 for item in cfg.get("train", {}).get("mae_ranges_seconds", [])}
    with torch.no_grad():
        for batch in val_loader:
            batch = to_device(batch, device)
            out = model(batch["history"], batch.get("context"))
            loss, parts = total_loss(out["states"], batch["future"], out["thrust"], cfg, normalizer=train_set.normalizer)
            mse = state_mse(out["states"], batch["future"], normalizer=train_set.normalizer)
            rmse = state_rmse(out["states"], batch["future"], normalizer=train_set.normalizer)
            mae = state_mae(out["states"], batch["future"], normalizer=train_set.normalizer)
            mape = state_mape(out["states"], batch["future"], normalizer=train_set.normalizer)
            range_mae = position_mae_for_time_ranges(
                out["states"],
                batch["future"],
                dt=cfg["data"].get("effective_dt", cfg["data"]["dt"]),
                ranges=cfg.get("train", {}).get("mae_ranges_seconds", []),
                normalizer=train_set.normalizer,
            )
            batch_size = batch["history"].shape[0]
            count += batch_size
            totals["mse"] += float(mse.detach().cpu()) * batch_size
            totals["rmse"] += float(rmse.detach().cpu()) * batch_size
            totals["mae"] += float(mae.detach().cpu()) * batch_size
            totals["mape"] += float(mape.detach().cpu()) * batch_size
            for key, value in range_mae.items():
                mae_range_totals[key] = mae_range_totals.get(key, 0.0) + float(value.detach().cpu()) * batch_size
            for key in ("loss", "data", "physics", "direction", "smooth"):
                totals[key] += parts[key] * batch_size

    metrics = {key: value / max(count, 1) for key, value in totals.items()}
    for key, value in mae_range_totals.items():
        metrics[key] = value / max(count, 1)
    print(
        "validation:",
        {
            "loss": metrics["loss"],
            "mse": metrics["mse"],
            "rmse": metrics["rmse"],
            "mae": metrics["mae"],
            "mape": metrics["mape"],
            "data": metrics["data"],
            "physics": metrics["physics"],
            "direction": metrics["direction"],
            "smooth": metrics["smooth"],
            **{key: metrics[key] for key in mae_range_totals},
        },
    )
    save_json(metrics, Path("runs") / "validation_metrics.json")


def main() -> None:
    cfg = build_runtime_config()
    if SAVE_RUNTIME_CONFIG:
        runtime_path = write_runtime_config(cfg)
    else:
        runtime_path = Path(RUNTIME_CONFIG)

    if MODE == "update_config":
        print(f"saved runtime config to {runtime_path}")
        return

    print(
        f"runtime config: device={cfg['device']} batch_size={cfg['data']['batch_size']} "
        f"history_len={cfg['data']['history_len']} pred_len={cfg['data']['pred_len']} "
        f"epochs={cfg['train']['epochs']}"
    )

    if MODE == "train":
        run_train(str(runtime_path), DATA_PATH)
        return

    if MODE == "validate":
        run_validate(cfg, DATA_PATH, CHECKPOINT_PATH)
        return

    if MODE == "predict":
        run_predict(CHECKPOINT_PATH, DATA_PATH, PREDICTION_OUTPUT)
        return

    raise ValueError(f"Unknown MODE: {MODE}")


if __name__ == "__main__":
    main()
