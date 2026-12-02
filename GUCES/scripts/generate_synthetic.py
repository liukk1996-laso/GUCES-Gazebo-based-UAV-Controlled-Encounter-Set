from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from guces.data import generate_synthetic_sequences
from guces.utils import STATE_COLUMNS


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/synthetic_uav.csv")
    parser.add_argument("--num-sequences", type=int, default=32)
    parser.add_argument("--sequence-len", type=int, default=120)
    parser.add_argument("--dt", type=float, default=0.05)
    parser.add_argument("--noise-std", type=float, default=0.015)
    args = parser.parse_args()

    sequences = generate_synthetic_sequences(
        num_sequences=args.num_sequences,
        sequence_len=args.sequence_len,
        dt=args.dt,
        noise_std=args.noise_std,
    )

    frames = []
    for seq_id, seq in enumerate(sequences):
        df = pd.DataFrame(seq, columns=STATE_COLUMNS)
        df.insert(0, "sequence_id", seq_id)
        frames.append(df)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_csv(output, index=False)
    print(f"saved synthetic dataset to {output}")


if __name__ == "__main__":
    main()
