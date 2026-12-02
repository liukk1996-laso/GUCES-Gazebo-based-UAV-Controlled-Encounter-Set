from __future__ import annotations

from argparse import Namespace
from pathlib import Path

import torch

from scripts.run_baseline_comparison import run


# ========= Architecture rationality experiment switches =========
DATA_PATH = os.getenv("UAV_DATA_DIR", "<path-to-uav-delivery-logs>")
CONFIG_PATH = "configs/simoutputlog.yaml"
OUTPUT_DIR = "runs/architecture_rationality_20s_to_20s"

# This experiment combines accuracy comparison and ablation study:
# - LSTM/GRU/Transformer: data-driven sequence prediction baselines.
# - LSTM-Smooth: ablation that adds only trajectory smoothness regularization.
# - PINN-LSTM: ours, adding physics-informed kinematic consistency.
# - PINN-LSTM-Feedback: ours with learnable physics-residual feedback correction.
# - PINN-Transformer-Feedback: stronger Transformer backbone + PINN + feedback.
METHODS = "PINN-Transformer-Feedback"

# Paper setting: use the past 20 seconds to predict the next 20 seconds.
HISTORY_SECONDS = 20.0
PRED_SECONDS = 20.0
WINDOW_STRIDE = 10

# Training settings for neural baselines. Increase EPOCHS for final paper results.
EPOCHS = 200
BATCH_SIZE = 128
MAX_FILES = None
USE_GPU = True

# Set True only for a quick code smoke test without real UAV logs.
SYNTHETIC = False


def main() -> None:
    project_root = Path(__file__).resolve().parent
    args = Namespace(
        config=str(project_root / CONFIG_PATH),
        data=DATA_PATH,
        synthetic=SYNTHETIC,
        output_dir=str(project_root / OUTPUT_DIR),
        methods=METHODS,
        history_seconds=HISTORY_SECONDS,
        pred_seconds=PRED_SECONDS,
        window_stride=WINDOW_STRIDE,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        max_files=MAX_FILES,
        device="cuda" if USE_GPU and torch.cuda.is_available() else "cpu",
    )
    run(args)


if __name__ == "__main__":
    main()
