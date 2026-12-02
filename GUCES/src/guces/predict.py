from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import Normalizer, generate_synthetic_sequences, load_csv_sequences, load_simoutputlog_sequences
from .train import resolve_window_config
from .losses import state_mse, state_rmse, state_mae, state_mape
from .model import build_model
from .utils import STATE_COLUMNS, get_device


def save_prediction_comparison(
    truth: np.ndarray,
    pred: np.ndarray,
    state_columns: list[str],
    output_dir: Path,
) -> None:
    compare_records = {}
    for idx, col in enumerate(state_columns):
        compare_records[f"{col}_truth"] = truth[:, idx]
        compare_records[f"{col}_pred"] = pred[:, idx]
    compare_df = pd.DataFrame(compare_records)
    compare_path = output_dir / "prediction_compare.csv"
    compare_df.to_csv(compare_path, index=False)
    print(f"saved comparison table to {compare_path}")

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; skip saving comparison plot.")
        return

    plot_columns = state_columns[: min(4, len(state_columns))]
    fig, axes = plt.subplots(len(plot_columns), 1, figsize=(10, 3 * len(plot_columns)), sharex=True)
    if len(plot_columns) == 1:
        axes = [axes]

    x = np.arange(len(pred))
    for ax, col in zip(axes, plot_columns):
        ax.plot(x, truth[:, state_columns.index(col)], label=f"{col} truth", linestyle="-", marker="o")
        ax.plot(x, pred[:, state_columns.index(col)], label=f"{col} pred", linestyle="--", marker="x")
        ax.set_ylabel(col)
        ax.legend(loc="upper right")
        ax.grid(True)
    axes[-1].set_xlabel("prediction step")
    fig.tight_layout()
    plot_path = output_dir / "prediction_compare.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"saved comparison plot to {plot_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", default=None)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--output", default="runs/pilstm/prediction.csv")
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    cfg = ckpt["config"]
    resolve_window_config(cfg)
    device = get_device(cfg["device"])
    model = build_model(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    normalizer = Normalizer.from_state_dict(ckpt["normalizer"]) if ckpt.get("normalizer") else None
    context_normalizer = Normalizer.from_state_dict(ckpt["context_normalizer"]) if ckpt.get("context_normalizer") else None
    state_columns = cfg["data"].get("state_columns") or STATE_COLUMNS[: cfg["model"]["state_dim"]]
    context_column = cfg["data"].get("context_column")
    if args.synthetic:
        seq = generate_synthetic_sequences(1, cfg["data"]["history_len"] + cfg["data"]["pred_len"], cfg["data"]["dt"], 0.0)[0]
        context_value = 0.0
    elif cfg["data"].get("format") == "simoutputlog":
        min_len = cfg["data"]["history_len"] + cfg["data"]["pred_len"]
        seqs, contexts = load_simoutputlog_sequences(
            args.data,
            min_sequence_len=min_len,
            state_columns=state_columns,
            temporal_stride=cfg["data"].get("temporal_stride", 1),
        )
        seq = seqs[0]
        context_value = contexts[0] if contexts else 0.0
    elif args.data:
        seqs, contexts = load_csv_sequences(args.data, state_columns=state_columns, context_column=context_column)
        seq = seqs[0]
        context_value = contexts[0] if contexts else 0.0
    else:
        raise ValueError("Provide --data path/to/file.csv or pass --synthetic.")

    history = seq[: cfg["data"]["history_len"]].astype(np.float32)
    model_input = normalizer.transform(history).astype(np.float32) if normalizer else history
    x = torch.from_numpy(model_input).unsqueeze(0).to(device)
    context = None
    if cfg["model"].get("context_dim", 0) > 0:
        context_arr = np.array([[context_value]], dtype=np.float32)
        if context_normalizer is not None:
            context_arr = context_normalizer.transform(context_arr)
        context = torch.from_numpy(context_arr).to(device)

    with torch.no_grad():
        out = model(x, context)

    pred = out["states"].squeeze(0).cpu().numpy()
    thrust = out["thrust"].squeeze(0).cpu().numpy()
    if normalizer:
        pred = normalizer.inverse(pred)

    truth = None
    if seq.shape[0] >= cfg["data"]["history_len"] + cfg["data"]["pred_len"]:
        truth = seq[cfg["data"]["history_len"] : cfg["data"]["history_len"] + cfg["data"]["pred_len"]]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    if truth is not None and truth.shape == pred.shape:
        mse = float(np.mean((pred - truth) ** 2))
        rmse = float(np.sqrt(mse))
        mae = float(np.mean(np.abs(pred - truth)))
        denom = np.where(np.abs(truth) < 1e-6, 1e-6, truth)
        mape = float(np.mean(np.abs((pred - truth) / denom))) * 100.0
        print(
            f"prediction_mse={mse:.6f} "
            f"prediction_rmse={rmse:.6f} "
            f"prediction_mae={mae:.6f} "
            f"prediction_mape={mape:.6f}"
        )

        output_dir = output.parent
        save_prediction_comparison(truth, pred, state_columns, output_dir)
        compare_df = pd.DataFrame(
            {
                **{f"{col}_truth": truth[:, i] for i, col in enumerate(state_columns)},
                **{f"{col}_pred": pred[:, i] for i, col in enumerate(state_columns)},
            }
        )
        print("comparison sample:\n", compare_df.head(10).to_string(index=False))

    df = pd.DataFrame(pred, columns=state_columns)
    df["thrust"] = thrust
    df.to_csv(output, index=False)
    print(f"saved prediction to {output}")


if __name__ == "__main__":
    main()
