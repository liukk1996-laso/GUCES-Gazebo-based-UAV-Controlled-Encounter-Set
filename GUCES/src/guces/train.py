from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import load_config
from .data import (
    TrajectoryWindowDataset,
    generate_synthetic_sequences,
    load_csv_sequences,
    load_gazebo_conflict_collection,
    load_simoutputlog_collection,
    load_simoutputlog_sequences,
    split_by_file,
    split_sequences,
)
from .losses import total_loss, state_mse, state_rmse, state_mae, state_mape, position_mae_for_time_ranges
from .model import build_model, describe_model
from .utils import ensure_dir, get_device, save_json, set_seed, to_device
from .weighting import PhysicsWeightScheduler


def resolve_window_config(cfg: dict) -> None:
    dt = float(cfg["data"]["dt"]) * int(cfg["data"].get("temporal_stride", 1))
    if "history_seconds" in cfg["data"]:
        cfg["data"]["history_len"] = max(1, round(float(cfg["data"]["history_seconds"]) / dt))
    if "pred_seconds" in cfg["data"]:
        cfg["data"]["pred_len"] = max(1, round(float(cfg["data"]["pred_seconds"]) / dt))
    cfg["data"]["effective_dt"] = dt


def mae_range_metric_key(item: dict) -> str:
    label = str(item.get("label", f"{float(item['start']):g}_{float(item['end']):g}s"))
    return "pos_mae_" + label.replace("-", "_").replace(" ", "").replace(".", "p")


def make_datasets(cfg: dict, data_path: str | None, synthetic: bool) -> tuple[TrajectoryWindowDataset, TrajectoryWindowDataset]:
    state_columns = cfg["data"].get("state_columns")
    min_len = cfg["data"]["history_len"] + cfg["data"]["pred_len"]
    temporal_stride = int(cfg["data"].get("temporal_stride", 1))
    if synthetic:
        syn = cfg["data"]["synthetic"]
        sequences = generate_synthetic_sequences(
            num_sequences=syn["num_sequences"],
            sequence_len=syn["sequence_len"],
            dt=cfg["data"]["dt"],
            noise_std=syn["noise_std"],
            seed=cfg["seed"],
        )
        contexts = [0.0] * len(sequences)
    elif cfg["data"].get("format") == "gazebo_conflict":
        if not data_path:
            raise ValueError("Provide --data path/to/gazebo output dir for gazebo_conflict format.")
        sequences, contexts, scenario_ids, file_counts = load_gazebo_conflict_collection(
            data_path,
            min_sequence_len=min_len,
            state_columns=state_columns,
            temporal_stride=temporal_stride,
            split=cfg["data"].get("gazebo_split", "train"),
            test_ratio=cfg["data"].get("gazebo_test_ratio", 0.2),
            seed=cfg["data"].get("gazebo_seed", 42),
        )
        used_files = None
        print(
            f"loaded {len(sequences)} drone sequences from {len(scenario_ids)} Gazebo scenarios "
            f"({cfg['data'].get('gazebo_split', 'train')} pool)"
        )
    elif cfg["data"].get("format") == "simoutputlog":
        if not data_path:
            raise ValueError("Provide --data path/to/SIMOUTPUTLOG.log for simoutputlog format.")
        context_mode = cfg["data"].get("context_mode", "none")
        path_obj = Path(data_path)
        if path_obj.is_dir():
            sequences, contexts, used_files, file_counts = load_simoutputlog_collection(
                path_obj,
                min_sequence_len=min_len,
                state_columns=state_columns,
                file_pattern=cfg["data"].get("file_pattern", "*.log"),
                temporal_stride=temporal_stride,
                max_files=cfg["data"].get("max_files"),
                context_mode=context_mode,
            )
            print(f"loaded {len(sequences)} UAV sequences from {len(used_files)} log files")
        else:
            sequences, contexts = load_simoutputlog_sequences(
                data_path,
                min_sequence_len=min_len,
                state_columns=state_columns,
                temporal_stride=temporal_stride,
                context_mode=context_mode,
            )
            used_files = None
            file_counts = None
            print(f"loaded {len(sequences)} UAV sequences from {data_path}")
    elif data_path:
        sequences, contexts = load_csv_sequences(
            data_path,
            state_columns=state_columns,
            context_column=cfg["data"].get("context_column"),
        )
    else:
        raise ValueError("Provide --data path/to/file.csv or pass --synthetic.")

    if file_counts is not None:
        train_sequences, val_sequences, train_contexts, val_contexts, num_train_files = split_by_file(
            sequences, contexts, file_counts, cfg["data"]["train_ratio"]
        )
        if used_files is not None:
            unit_names = [p.name for p in used_files]
            unit_word = "files"
        else:
            unit_names = list(scenario_ids)
            unit_word = "scenarios"
        train_names = ", ".join(unit_names[:num_train_files])
        val_names = ", ".join(unit_names[num_train_files:])
        print(
            f"file-level split (no scenario leakage): "
            f"train={num_train_files} {unit_word} [{train_names}] | "
            f"val={len(unit_names) - num_train_files} {unit_word} [{val_names}]"
        )
    else:
        # Single-file input: every sequence shares one scenario, so a
        # sequence-level split is the only option here and remains
        # optimistic. Pass a directory for a file-level split.
        print(
            "warning: single-file input, splitting sequences within the same "
            "scenario (potential leakage). Pass a directory of logs for a "
            "file-level split."
        )
        train_sequences, val_sequences = split_sequences(sequences, cfg["data"]["train_ratio"])
        split_idx = len(train_sequences)
        train_contexts = contexts[:split_idx]
        val_contexts = contexts[split_idx:]
    train_set = TrajectoryWindowDataset(
        train_sequences,
        train_contexts,
        history_len=cfg["data"]["history_len"],
        pred_len=cfg["data"]["pred_len"],
        window_stride=cfg["data"].get("window_stride", 1),
        fit_normalizer=cfg["data"]["normalize"],
        fit_context_normalizer=cfg["data"].get("normalize_context", True),
    )
    val_set = TrajectoryWindowDataset(
        val_sequences,
        val_contexts,
        history_len=cfg["data"]["history_len"],
        pred_len=cfg["data"]["pred_len"],
        window_stride=cfg["data"].get("window_stride", 1),
        normalizer=train_set.normalizer,
        context_normalizer=train_set.context_normalizer,
        fit_context_normalizer=False,
    )
    return train_set, val_set


def run_epoch(
    model,
    loader,
    optimizer,
    cfg,
    device,
    train: bool,
    normalizer=None,
    non_blocking: bool = False,
    lambda_phy: float | None = None,
) -> dict[str, float]:
    model.train(train)
    train_cfg = cfg.get("train", {})
    progress_bar = bool(train_cfg.get("progress_bar", True))
    log_every = max(1, int(train_cfg.get("log_every", 500)))
    compute_batch_metrics = bool(train_cfg.get("compute_batch_metrics", False))
    compute_epoch_metrics = bool(train_cfg.get("compute_epoch_metrics", True))
    metric_max_batches = int(train_cfg.get("metric_max_batches", 20))
    mae_ranges = train_cfg.get("mae_ranges_seconds", [])
    totals: dict[str, torch.Tensor | float] = {}
    metric_keys = ["mse", "rmse", "mae", "mape"]
    count = 0
    metric_count = 0

    iterator = tqdm(
        loader,
        desc="train" if train else "val",
        leave=False,
        disable=not progress_bar,
        mininterval=float(train_cfg.get("progress_mininterval", 30.0)),
    )
    for batch_idx, batch in enumerate(iterator, start=1):
        batch = to_device(batch, device, non_blocking=non_blocking)
        with torch.set_grad_enabled(train):
            out = model(batch["history"], batch.get("context"))
            aux = {key: out[key] for key in ("goal_offset", "anchor") if key in out} or None
            loss, parts = total_loss(
                out["states"],
                batch["future"],
                out["thrust"],
                cfg,
                normalizer=normalizer,
                return_float_parts=False,
                lambda_phy=lambda_phy,
                aux=aux,
            )
            should_compute_metrics = compute_batch_metrics or (
                compute_epoch_metrics and (metric_max_batches <= 0 or batch_idx <= metric_max_batches)
            )
            if should_compute_metrics:
                mse = state_mse(out["states"], batch["future"], normalizer=normalizer).detach()
                rmse = state_rmse(out["states"], batch["future"], normalizer=normalizer).detach()
                mae = state_mae(out["states"], batch["future"], normalizer=normalizer).detach()
                mape = state_mape(out["states"], batch["future"], normalizer=normalizer).detach()
                range_mae = position_mae_for_time_ranges(
                    out["states"],
                    batch["future"],
                    dt=cfg["data"].get("effective_dt", cfg["data"]["dt"]),
                    ranges=mae_ranges,
                    normalizer=normalizer,
                )

        if train:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["train"]["grad_clip_norm"])
            optimizer.step()

        batch_size = batch["history"].shape[0]
        count += batch_size
        for key in ("loss", "data", "physics", "goal", "direction", "smooth"):
            value = parts[key] * batch_size
            totals[key] = totals.get(key, torch.zeros((), device=device)) + value
        if should_compute_metrics:
            metric_count += batch_size
            for key, value in (("mse", mse), ("rmse", rmse), ("mae", mae), ("mape", mape)):
                totals[key] = totals.get(key, torch.zeros((), device=device)) + value * batch_size
            for key, value in range_mae.items():
                metric_keys.append(key) if key not in metric_keys else None
                if not torch.isnan(value):
                    totals[key] = totals.get(key, torch.zeros((), device=device)) + value.detach() * batch_size
        if progress_bar and batch_idx % log_every == 0:
            postfix = {"loss": f"{float(parts['loss'].detach().cpu()):.4f}"}
            if compute_batch_metrics:
                postfix.update({
                    "rmse": f"{float(rmse.detach().cpu()):.4f}",
                    "mae": f"{float(mae.detach().cpu()):.4f}",
                })
            iterator.set_postfix(postfix)

    metrics: dict[str, float] = {}
    ordered_keys = ["loss", "data", "physics", "direction", "smooth"] + metric_keys
    for key in ordered_keys:
        value = totals.get(key)
        if value is None:
            metrics[key] = float("nan")
        elif isinstance(value, torch.Tensor):
            denom = metric_count if key in metric_keys else count
            metrics[key] = float((value / max(denom, 1)).detach().cpu())
        else:
            denom = metric_count if key in metric_keys else count
            metrics[key] = float(value) / max(denom, 1)
    metrics["metric_batches"] = float(metric_max_batches if metric_max_batches > 0 else -1)
    metrics["metric_samples"] = float(metric_count)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--data", default=None)
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    resolve_window_config(cfg)
    set_seed(cfg["seed"])
    device = get_device(cfg["device"])
    out_dir = ensure_dir(cfg["train"]["output_dir"])

    train_set, val_set = make_datasets(cfg, args.data, args.synthetic)
    print(
        f"window: history_len={cfg['data']['history_len']} "
        f"pred_len={cfg['data']['pred_len']} "
        f"effective_dt={cfg['data']['effective_dt']}"
    )
    if cfg["model"].get("context_dim", 0) > 0:
        print("context input enabled")
    model = build_model(cfg).to(device)
    model_info = describe_model(model)
    print(
        f"model: class={model_info['class']} arch={model_info['arch']} "
        f"feedback={model_info['feedback']} params={model_info['num_parameters']:,}"
    )
    use_cuda = device.type == "cuda"
    preload_to_device = bool(cfg["data"].get("preload_to_device", False)) and use_cuda
    if cfg["data"].get("preload_to_device", False) and not use_cuda:
        print("data.preload_to_device=True was requested, but CUDA is not available; using CPU dataset storage.")
    if preload_to_device:
        print("moving normalized trajectory storage to GPU memory...")
        train_set.move_storage_to_device(device)
        val_set.move_storage_to_device(device)

    num_workers = int(cfg["data"].get("num_workers", 0))
    pin_memory = bool(cfg["data"].get("pin_memory", use_cuda and not preload_to_device))
    non_blocking = bool(cfg["data"].get("non_blocking_transfer", use_cuda and pin_memory))
    if preload_to_device:
        num_workers = 0
        pin_memory = False
        non_blocking = False
    print(
        f"device={device}, preload_to_device={preload_to_device}, "
        f"pin_memory={pin_memory}, non_blocking_transfer={non_blocking}, num_workers={num_workers}"
    )

    train_loader = DataLoader(
        train_set,
        batch_size=cfg["data"]["batch_size"],
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=cfg["data"]["batch_size"],
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["train"]["learning_rate"],
        weight_decay=cfg["train"]["weight_decay"],
    )

    scheduler = PhysicsWeightScheduler(cfg)
    selection_key = str(cfg.get("train", {}).get("model_selection", "data")).lower()
    best_score = float("inf")
    best_epoch = 0
    history = []
    # Learning-rate decay and early stopping: a 200-epoch run without either
    # just overfits past the optimum (the 60-epoch transformer peaked at 11 and
    # then degraded), so both are configurable and off by default.
    lr_scheduler_name = str(cfg["train"].get("lr_scheduler", "none")).lower()
    lr_scheduler = None
    if lr_scheduler_name == "cosine":
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, int(cfg["train"]["epochs"])),
            eta_min=float(cfg["train"]["learning_rate"]) * 0.05,
        )
        print(f"lr scheduler: cosine (eta_min={float(cfg['train']['learning_rate']) * 0.05:.2e})")
    patience = int(cfg["train"].get("early_stop_patience", 0) or 0)
    if patience:
        print(f"early stopping: patience={patience} epochs on {selection_key}")
    print(f"physics weight: mode={scheduler.mode} selection={selection_key}")
    for epoch in range(1, cfg["train"]["epochs"] + 1):
        lambda_phy = scheduler.for_epoch(epoch)
        train_metrics = run_epoch(
            model,
            train_loader,
            optimizer,
            cfg,
            device,
            train=True,
            normalizer=train_set.normalizer,
            non_blocking=non_blocking,
            lambda_phy=lambda_phy,
        )
        val_metrics = run_epoch(
            model,
            val_loader,
            optimizer,
            cfg,
            device,
            train=False,
            normalizer=train_set.normalizer,
            non_blocking=non_blocking,
            lambda_phy=lambda_phy,
        )
        scheduler.update(train_metrics["data"], train_metrics["physics"])
        row = {"epoch": epoch, "lambda_phy": lambda_phy, "train": train_metrics, "val": val_metrics}
        history.append(row)
        msg = (
            f"epoch={epoch:03d} "
            f"lam_phy={lambda_phy:.4g} "
            f"train_loss={train_metrics['loss']:.6f} "
            f"train_data={train_metrics['data']:.6f} "
            f"train_phy={train_metrics['physics']:.6f} "
            f"train_dir={train_metrics['direction']:.6f} "
            f"val_loss={val_metrics['loss']:.6f} "
            f"val_data={val_metrics['data']:.6f} "
            f"val_phy={val_metrics['physics']:.6f} "
            f"val_dir={val_metrics['direction']:.6f}"
        )
        if cfg.get("train", {}).get("compute_batch_metrics", False) or cfg.get("train", {}).get("compute_epoch_metrics", True):
            msg += (
                f" train_rmse={train_metrics['rmse']:.6f} "
                f"train_mae={train_metrics['mae']:.6f} "
                f"train_mape={train_metrics['mape']:.6f} "
                f"val_rmse={val_metrics['rmse']:.6f} "
                f"val_mae={val_metrics['mae']:.6f} "
                f"val_mape={val_metrics['mape']:.6f} "
                f"metric_samples={int(val_metrics['metric_samples'])}"
            )
            for range_item in cfg.get("train", {}).get("mae_ranges_seconds", []):
                key = mae_range_metric_key(range_item)
                label = str(range_item.get("label", key.replace("pos_mae_", "")))
                msg += (
                    f" train_{label}_pos_mae={train_metrics.get(key, float('nan')):.6f}"
                    f" val_{label}_pos_mae={val_metrics.get(key, float('nan')):.6f}"
                )
        print(msg)

        score = val_metrics.get(selection_key, val_metrics["loss"])
        if not math.isfinite(score):
            score = val_metrics["loss"]
        if score < best_score:
            best_score = score
            best_epoch = epoch
            ckpt = {
                "model": model.state_dict(),
                "config": cfg,
                "normalizer": train_set.normalizer.state_dict() if train_set.normalizer else None,
                "context_normalizer": train_set.context_normalizer.state_dict() if train_set.context_normalizer else None,
                "best_val": best_score,
                "best_epoch": best_epoch,
                "selection_metric": selection_key,
                "lambda_phy": lambda_phy,
            }
            torch.save(ckpt, out_dir / "checkpoint.pt")

        if lr_scheduler is not None:
            lr_scheduler.step()
        if patience and (epoch - best_epoch) >= patience:
            print(
                f"early stopping at epoch {epoch}: no {selection_key} improvement "
                f"for {patience} epochs (best epoch {best_epoch})"
            )
            break

    save_json(
        {"history": history, "best_val": best_score, "best_epoch": best_epoch, "selection_metric": selection_key},
        out_dir / "metrics.json",
    )
    print(f"saved best checkpoint (epoch {best_epoch}, {selection_key}={best_score:.6f}) to {Path(out_dir / 'checkpoint.pt')}")


if __name__ == "__main__":
    main()
