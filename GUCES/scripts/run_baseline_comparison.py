from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from copy import deepcopy
from pathlib import Path
from typing import Callable

import torch
from torch import nn
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.guces.config import load_config
from src.guces.data import Normalizer
from src.guces.losses import channel_loss_gains, smoothness_loss, total_loss, weighted_state_mse
from src.guces.model import append_context, build_model
from src.guces.train import make_datasets, resolve_window_config
from src.guces.utils import ensure_dir, get_device, set_seed, to_device
from src.guces.weighting import PhysicsWeightScheduler


METHODS = (
    "CV",
    "KF",
    "LSTM",
    "LSTM-Smooth",
    "GRU",
    "Transformer",
    "PINN-LSTM",
    "PINN-LSTM-Feedback",
    "PINN-Transformer-Feedback",
)


def tensor_to_normalized(x: torch.Tensor, normalizer: Normalizer | None) -> torch.Tensor:
    if normalizer is None:
        return x
    mean = torch.as_tensor(normalizer.mean, device=x.device, dtype=x.dtype)
    std = torch.as_tensor(normalizer.std, device=x.device, dtype=x.dtype)
    return (x - mean) / std


def inverse_states(x: torch.Tensor, normalizer: Normalizer | None) -> torch.Tensor:
    return normalizer.inverse_tensor(x) if normalizer is not None else x


class RNNBaseline(nn.Module):
    """Data-driven LSTM/GRU baseline with the same input and output shape as PILSTM."""

    def __init__(
        self,
        cell_type: str,
        state_dim: int,
        context_dim: int,
        pred_len: int,
        hidden_dim: int,
        num_layers: int,
        mlp_hidden_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.context_dim = context_dim
        self.pred_len = pred_len
        rnn_cls = nn.LSTM if cell_type.upper() == "LSTM" else nn.GRU
        rnn_dropout = dropout if num_layers > 1 else 0.0
        self.encoder = rnn_cls(
            input_size=state_dim + context_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=rnn_dropout,
            batch_first=True,
        )
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, mlp_hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_dim, mlp_hidden_dim),
            nn.SiLU(),
            nn.Linear(mlp_hidden_dim, pred_len * state_dim),
        )

    def forward(self, history: torch.Tensor, context: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        model_input = append_context(history, context, self.context_dim)
        encoded = self.encoder(model_input)
        if isinstance(encoded[1], tuple):
            hidden = encoded[1][0][-1]
        else:
            hidden = encoded[1][-1]
        states = self.decoder(hidden).view(history.shape[0], self.pred_len, self.state_dim)
        states = states + history[:, -1:, : self.state_dim]
        thrust = history.new_zeros(history.shape[0], self.pred_len, 1)
        return {"states": states, "thrust": thrust}


def build_deep_baseline(method: str, cfg: dict) -> nn.Module:
    method = method.upper()
    if method in {"PINN-LSTM", "PINN-LSTM-FEEDBACK"}:
        # Force the LSTM backbone: the shared config may be set to transformer for
        # other rows of the comparison table.
        model_cfg = deepcopy(cfg)
        model_cfg["model"]["arch"] = "lstm"
        model_cfg["model"]["use_physics_residual_feedback"] = method != "PINN-LSTM"
        model_cfg["model"].setdefault("feedback_hidden_dim", model_cfg["model"]["hidden_dim"])
        model_cfg["model"].setdefault("feedback_gain", 0.1)
        return build_model(model_cfg)
    if method == "PINN-TRANSFORMER-FEEDBACK":
        model_cfg = deepcopy(cfg)
        model_cfg["model"]["arch"] = "transformer"
        model_cfg["model"]["use_physics_residual_feedback"] = True
        model_cfg["model"].setdefault("feedback_hidden_dim", model_cfg["model"]["hidden_dim"])
        model_cfg["model"].setdefault("feedback_gain", 0.1)
        return build_model(model_cfg)
    if method in {"LSTM", "LSTM-SMOOTH", "GRU"}:
        cell_type = "LSTM" if method == "LSTM-SMOOTH" else method
        return RNNBaseline(
            cell_type=cell_type,
            state_dim=cfg["model"]["state_dim"],
            context_dim=cfg["model"].get("context_dim", 0),
            pred_len=cfg["data"]["pred_len"],
            hidden_dim=cfg["model"]["hidden_dim"],
            num_layers=cfg["model"]["num_layers"],
            mlp_hidden_dim=cfg["model"]["mlp_hidden_dim"],
            dropout=cfg["model"]["dropout"],
        )
    if method == "TRANSFORMER":
        model_cfg = deepcopy(cfg)
        model_cfg["model"]["arch"] = "transformer"
        model_cfg["model"]["use_physics_residual_feedback"] = False
        return build_model(model_cfg)
    raise ValueError(f"Unsupported deep baseline: {method}")


def count_parameters(model: nn.Module | None) -> int:
    if model is None:
        return 0
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def constant_velocity_predict(
    history: torch.Tensor,
    pred_len: int,
    dt: float,
    normalizer: Normalizer | None,
) -> torch.Tensor:
    hist = inverse_states(history, normalizer)
    future = hist[:, -1:, :].repeat(1, pred_len, 1)
    steps = torch.arange(1, pred_len + 1, device=hist.device, dtype=hist.dtype).view(1, pred_len, 1)
    if hist.shape[-1] >= 6:
        velocity = hist[:, -1:, 3:6]
    elif hist.shape[1] >= 2:
        velocity = (hist[:, -1:, 0:3] - hist[:, -2:-1, 0:3]) / dt
    else:
        velocity = hist.new_zeros(hist.shape[0], 1, 3)
    future[..., 0:3] = hist[:, -1:, 0:3] + velocity * steps * dt
    if future.shape[-1] >= 6:
        future[..., 3:6] = velocity.expand(-1, pred_len, -1)
    return tensor_to_normalized(future, normalizer)


def kalman_filter_predict(
    history: torch.Tensor,
    pred_len: int,
    dt: float,
    normalizer: Normalizer | None,
    process_noise: float = 0.05,
    measurement_noise: float = 1.0,
) -> torch.Tensor:
    hist = inverse_states(history, normalizer)
    if hist.shape[-1] < 6:
        return constant_velocity_predict(history, pred_len, dt, normalizer)

    batch_size = hist.shape[0]
    device = hist.device
    dtype = hist.dtype
    eye6 = torch.eye(6, device=device, dtype=dtype)
    f = eye6.clone()
    f[0, 3] = dt
    f[1, 4] = dt
    f[2, 5] = dt
    q = eye6 * float(process_noise)
    r = eye6 * float(measurement_noise)
    state = hist[:, 0, 0:6]
    p = eye6.unsqueeze(0).repeat(batch_size, 1, 1) * 10.0

    ft = f.transpose(0, 1)
    for t in range(hist.shape[1]):
        state = state @ ft
        p = f.unsqueeze(0) @ p @ ft.unsqueeze(0) + q.unsqueeze(0)
        z = hist[:, t, 0:6]
        s = p + r.unsqueeze(0)
        k = torch.linalg.solve(s, p.transpose(1, 2)).transpose(1, 2)
        innovation = z - state
        state = state + torch.bmm(k, innovation.unsqueeze(-1)).squeeze(-1)
        p = (eye6.unsqueeze(0) - k) @ p

    future = hist[:, -1:, :].repeat(1, pred_len, 1)
    states = []
    for _ in range(pred_len):
        state = state @ ft
        states.append(state)
    pred_state6 = torch.stack(states, dim=1)
    future[..., 0:6] = pred_state6
    return tensor_to_normalized(future, normalizer)


def position_metrics(
    pred_states: torch.Tensor,
    true_states: torch.Tensor,
    normalizer: Normalizer | None,
) -> dict[str, float]:
    pred = inverse_states(pred_states, normalizer)[..., 0:3]
    true = inverse_states(true_states, normalizer)[..., 0:3]
    err = pred - true
    dist = torch.linalg.norm(err, dim=-1)
    return {
        "MAE": float(torch.mean(torch.abs(err)).detach().cpu()),
        "RMSE": float(torch.sqrt(torch.mean(err**2)).detach().cpu()),
        "ADE": float(torch.mean(dist).detach().cpu()),
        "FDE": float(torch.mean(dist[:, -1]).detach().cpu()),
    }


def architecture_consistency_metrics(states: torch.Tensor, dt: float) -> dict[str, torch.Tensor]:
    """Compute physical-consistency and smoothness metrics in real units.

    ``E_phy`` measures whether predicted positions and velocities agree:
    ``(p[k+1] - p[k]) / dt ~= v[k]``. ``E_smooth`` measures second-order
    position variation and is useful for the LSTM-Smooth ablation.
    """
    pos = states[..., 0:3]
    if states.shape[-1] >= 6 and states.shape[1] >= 2:
        vel = states[..., 3:6]
        pos_vel_residual = (pos[:, 1:] - pos[:, :-1]) / float(dt) - vel[:, :-1]
        e_phy = torch.mean(torch.linalg.norm(pos_vel_residual, dim=-1))
    else:
        e_phy = states.new_tensor(float("nan"))

    if states.shape[1] >= 3:
        accel_like = (pos[:, 2:] - 2.0 * pos[:, 1:-1] + pos[:, :-2]) / (float(dt) ** 2)
        e_smooth = torch.mean(torch.linalg.norm(accel_like, dim=-1))
    else:
        e_smooth = states.new_tensor(float("nan"))
    return {"E_phy": e_phy, "E_smooth": e_smooth}


@torch.no_grad()
def evaluate_predictor(
    predict_fn: Callable[[dict[str, torch.Tensor]], torch.Tensor],
    loader: DataLoader,
    device: torch.device,
    normalizer: Normalizer | None,
    non_blocking: bool,
    dt: float,
) -> dict[str, float]:
    totals = {"MAE": 0.0, "RMSE_SSE": 0.0, "ADE": 0.0, "FDE": 0.0, "E_phy": 0.0, "E_smooth": 0.0}
    count_values = 0
    count_samples = 0
    consistency_samples = 0
    for batch in loader:
        batch = to_device(batch, device, non_blocking=non_blocking)
        pred = predict_fn(batch)
        pred_pos = inverse_states(pred, normalizer)[..., 0:3]
        true_pos = inverse_states(batch["future"], normalizer)[..., 0:3]
        err = pred_pos - true_pos
        dist = torch.linalg.norm(err, dim=-1)
        batch_size = pred_pos.shape[0]
        totals["MAE"] += float(torch.sum(torch.abs(err)).detach().cpu())
        totals["RMSE_SSE"] += float(torch.sum(err**2).detach().cpu())
        totals["ADE"] += float(torch.sum(dist).detach().cpu())
        totals["FDE"] += float(torch.sum(dist[:, -1]).detach().cpu())
        consistency = architecture_consistency_metrics(inverse_states(pred, normalizer), dt=dt)
        totals["E_phy"] += float(consistency["E_phy"].detach().cpu()) * batch_size
        totals["E_smooth"] += float(consistency["E_smooth"].detach().cpu()) * batch_size
        count_values += int(err.numel())
        count_samples += int(batch_size)
        consistency_samples += int(batch_size)
    horizon = loader.dataset.pred_len
    return {
        "MAE": totals["MAE"] / max(count_values, 1),
        "RMSE": math.sqrt(totals["RMSE_SSE"] / max(count_values, 1)),
        "ADE": totals["ADE"] / max(count_samples * horizon, 1),
        "FDE": totals["FDE"] / max(count_samples, 1),
        "E_phy": totals["E_phy"] / max(consistency_samples, 1),
        "E_smooth": totals["E_smooth"] / max(consistency_samples, 1),
    }


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    cfg: dict,
    device: torch.device,
    normalizer: Normalizer | None,
    method: str,
    non_blocking: bool,
    lambda_phy: float | None = None,
) -> dict[str, float]:
    model.train()
    totals = {"loss": 0.0, "data": 0.0, "physics": 0.0}
    samples = 0
    for batch in loader:
        batch = to_device(batch, device, non_blocking=non_blocking)
        out = model(batch["history"], batch.get("context"))
        if method in {"PINN-LSTM", "PINN-LSTM-Feedback", "PINN-Transformer-Feedback"}:
            loss, parts = total_loss(
                out["states"],
                batch["future"],
                out["thrust"],
                cfg,
                normalizer=normalizer,
                return_float_parts=False,
                lambda_phy=lambda_phy,
            )
            data_loss = float(parts["data"].detach().cpu())
            physics_loss = float(parts["physics"].detach().cpu())
        elif method == "LSTM-Smooth":
            data_term = weighted_state_mse(
                out["states"], batch["future"], cfg["loss"],
                gain=channel_loss_gains(cfg, normalizer, out["states"]),
            )
            loss = data_term + float(cfg["loss"].get("lambda_smooth", 0.01)) * smoothness_loss(out["states"])
            data_loss = float(data_term.detach().cpu())
            physics_loss = 0.0
        else:
            loss = weighted_state_mse(
                out["states"], batch["future"], cfg["loss"],
                gain=channel_loss_gains(cfg, normalizer, out["states"]),
            )
            data_loss = float(loss.detach().cpu())
            physics_loss = 0.0
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["train"]["grad_clip_norm"])
        optimizer.step()
        batch_size = batch["history"].shape[0]
        totals["loss"] += float(loss.detach().cpu()) * batch_size
        totals["data"] += data_loss * batch_size
        totals["physics"] += physics_loss * batch_size
        samples += batch_size
    return {key: value / max(samples, 1) for key, value in totals.items()}


def train_deep_method(
    method: str,
    cfg: dict,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    normalizer: Normalizer | None,
    output_dir: Path,
    non_blocking: bool,
    dt: float,
) -> tuple[nn.Module, dict[str, float]]:
    set_seed(int(cfg.get("seed", 42)))
    model = build_deep_baseline(method, cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["train"]["learning_rate"],
        weight_decay=cfg["train"]["weight_decay"],
    )
    scheduler = PhysicsWeightScheduler(cfg)
    best_metrics: dict[str, float] | None = None
    best_state = None
    epochs = int(cfg["train"]["epochs"])
    for epoch in range(1, epochs + 1):
        lambda_phy = scheduler.for_epoch(epoch)
        train_stats = train_one_epoch(
            model, train_loader, optimizer, cfg, device, normalizer, method, non_blocking, lambda_phy=lambda_phy
        )
        scheduler.update(train_stats["data"], train_stats["physics"])
        model.eval()
        metrics = evaluate_predictor(
            lambda batch: model(batch["history"], batch.get("context"))["states"],
            val_loader,
            device,
            normalizer,
            non_blocking,
            dt,
        )
        metrics["train_loss"] = train_stats["loss"]
        print(
            f"[{method}] epoch {epoch:03d}/{epochs:03d} "
            f"lam_phy={lambda_phy:.4g} loss={train_stats['loss']:.6f} "
            f"MAE={metrics['MAE']:.4f} "
            f"RMSE={metrics['RMSE']:.4f} ADE={metrics['ADE']:.4f} FDE={metrics['FDE']:.4f}"
        )
        if best_metrics is None or metrics["RMSE"] < best_metrics["RMSE"]:
            best_metrics = metrics
            best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    final_metrics = best_metrics or {}
    checkpoint_path = output_dir / f"{method}.pt"
    torch.save(
        {
            "method": method,
            "model_state_dict": model.state_dict(),
            "config": cfg,
            "normalizer": normalizer.state_dict() if normalizer is not None else None,
            "metrics": final_metrics,
            "num_parameters": count_parameters(model),
        },
        checkpoint_path,
    )
    return model, final_metrics


def make_loaders(cfg: dict, train_set, val_set, device: torch.device) -> tuple[DataLoader, DataLoader, bool]:
    use_cuda = device.type == "cuda"
    preload_to_device = bool(cfg["data"].get("preload_to_device", False)) and use_cuda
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
    train_loader = DataLoader(
        train_set,
        batch_size=cfg["data"]["batch_size"],
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=cfg["data"]["batch_size"],
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, non_blocking


def parse_methods(text: str) -> list[str]:
    requested = [item.strip() for item in text.split(",") if item.strip()]
    normalized = []
    aliases = {
        "OURS": "PINN-LSTM",
        "PINNLSTM": "PINN-LSTM",
        "PINNLSTMFEEDBACK": "PINN-LSTM-Feedback",
        "PINN-LSTM+FEEDBACK": "PINN-LSTM-Feedback",
        "PINN-LSTM-FB": "PINN-LSTM-Feedback",
        "PINNTRANSFORMERFEEDBACK": "PINN-Transformer-Feedback",
        "PINN-TRANSFORMER+FEEDBACK": "PINN-Transformer-Feedback",
        "TRANSFORMER-PINN-FEEDBACK": "PINN-Transformer-Feedback",
        "PINN-TRANS-FB": "PINN-Transformer-Feedback",
        "TRANS": "Transformer",
        "LSTMSMOOTH": "LSTM-Smooth",
        "LSTM+SMOOTH": "LSTM-Smooth",
        "LSTM-SMOOTH-LOSS": "LSTM-Smooth",
    }
    for item in requested:
        key = item.upper().replace("_", "-")
        method = aliases.get(key, item)
        match = next((m for m in METHODS if m.upper() == method.upper()), None)
        if match is None:
            raise ValueError(f"Unknown method {item!r}. Choose from: {', '.join(METHODS)}")
        normalized.append(match)
    return normalized


def write_results(rows: list[dict], output_dir: Path) -> None:
    csv_path = output_dir / "baseline_metrics.csv"
    json_path = output_dir / "baseline_metrics.json"
    fieldnames = ["method", "MAE", "RMSE", "ADE", "FDE", "E_phy", "E_smooth", "num_parameters", "model_path"]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)
    print(f"saved comparison table: {csv_path}")
    print(f"saved comparison json: {json_path}")


def run(args: argparse.Namespace) -> list[dict]:
    cfg = load_config(args.config)
    cfg = deepcopy(cfg)
    cfg["data"]["history_seconds"] = args.history_seconds
    cfg["data"]["pred_seconds"] = args.pred_seconds
    cfg["data"]["window_stride"] = args.window_stride
    cfg["data"]["batch_size"] = args.batch_size
    cfg["train"]["epochs"] = args.epochs
    cfg["train"]["output_dir"] = args.output_dir
    if args.max_files is not None:
        cfg["data"]["max_files"] = args.max_files
    if args.device:
        cfg["device"] = args.device
    resolve_window_config(cfg)
    set_seed(int(cfg.get("seed", 42)))
    device = get_device(cfg.get("device", "auto"))
    output_dir = ensure_dir(args.output_dir)
    methods = parse_methods(args.methods)

    train_set, val_set = make_datasets(cfg, args.data, args.synthetic)
    train_loader, val_loader, non_blocking = make_loaders(cfg, train_set, val_set, device)
    normalizer = train_set.normalizer
    dt = float(cfg["data"].get("effective_dt", cfg["data"]["dt"]))
    pred_len = int(cfg["data"]["pred_len"])
    print(
        f"baseline window: history={cfg['data']['history_len']} steps, "
        f"prediction={pred_len} steps, dt={dt:g}s, device={device}"
    )
    print(f"methods: {', '.join(methods)}")

    rows: list[dict] = []
    for method in methods:
        print(f"\n=== {method} ===")
        if method == "CV":
            metrics = evaluate_predictor(
                lambda batch: constant_velocity_predict(batch["history"], pred_len, dt, normalizer),
                val_loader,
                device,
                normalizer,
                non_blocking,
                dt,
            )
            model_path = output_dir / "CV.pt"
            torch.save({"method": "CV", "num_parameters": 0, "metrics": metrics, "config": cfg}, model_path)
            num_parameters = 0
        elif method == "KF":
            metrics = evaluate_predictor(
                lambda batch: kalman_filter_predict(batch["history"], pred_len, dt, normalizer),
                val_loader,
                device,
                normalizer,
                non_blocking,
                dt,
            )
            model_path = output_dir / "KF.pt"
            torch.save({"method": "KF", "num_parameters": 0, "metrics": metrics, "config": cfg}, model_path)
            num_parameters = 0
        else:
            model, metrics = train_deep_method(
                method,
                cfg,
                train_loader,
                val_loader,
                device,
                normalizer,
                output_dir,
                non_blocking,
                dt,
            )
            model_path = output_dir / f"{method}.pt"
            num_parameters = count_parameters(model)

        row = {
            "method": method,
            "MAE": f"{metrics['MAE']:.8f}",
            "RMSE": f"{metrics['RMSE']:.8f}",
            "ADE": f"{metrics['ADE']:.8f}",
            "FDE": f"{metrics['FDE']:.8f}",
            "E_phy": f"{metrics['E_phy']:.8f}",
            "E_smooth": f"{metrics['E_smooth']:.8f}",
            "num_parameters": num_parameters,
            "model_path": str(model_path),
        }
        rows.append(row)
        print(
            f"{method}: MAE={metrics['MAE']:.4f}, RMSE={metrics['RMSE']:.4f}, "
            f"ADE={metrics['ADE']:.4f}, FDE={metrics['FDE']:.4f}, "
            f"E_phy={metrics['E_phy']:.4f}, E_smooth={metrics['E_smooth']:.4f}, params={num_parameters}"
        )

    write_results(rows, output_dir)
    return rows


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run UAV trajectory baseline comparison experiments.")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "simoutputlog.yaml"))
    parser.add_argument("--data", default=None)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--output_dir", default=str(PROJECT_ROOT / "runs" / "baseline_comparison"))
    parser.add_argument(
        "--methods",
        default="LSTM,GRU,LSTM-Smooth,Transformer,PINN-LSTM,PINN-LSTM-Feedback,PINN-Transformer-Feedback",
    )
    parser.add_argument("--history_seconds", type=float, default=20.0)
    parser.add_argument("--pred_seconds", type=float, default=20.0)
    parser.add_argument("--window_stride", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--max_files", type=int, default=None)
    parser.add_argument("--device", default=None)
    return parser


def main() -> None:
    run(build_arg_parser().parse_args())


if __name__ == "__main__":
    main()
