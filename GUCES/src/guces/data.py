from __future__ import annotations

from dataclasses import dataclass
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .utils import STATE_COLUMNS


@dataclass
class Normalizer:
    mean: np.ndarray
    std: np.ndarray

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std

    def inverse(self, x: np.ndarray) -> np.ndarray:
        return x * self.std + self.mean

    def inverse_tensor(self, x: torch.Tensor) -> torch.Tensor:
        mean = torch.as_tensor(self.mean, device=x.device, dtype=x.dtype)
        std = torch.as_tensor(self.std, device=x.device, dtype=x.dtype)
        return x * std + mean

    def state_dict(self) -> dict[str, list[float]]:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_state_dict(cls, state: dict[str, list[float]]) -> "Normalizer":
        return cls(mean=np.array(state["mean"], dtype=np.float32), std=np.array(state["std"], dtype=np.float32))


def _fit_normalizer(values: np.ndarray) -> Normalizer:
    mean = values.mean(axis=0)
    std = values.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    return Normalizer(mean.astype(np.float32), std.astype(np.float32))


def extract_wind_speed_from_path(path: str | Path, default: float = 0.0) -> float:
    text = str(path)
    patterns = [
        r"[Ww]ind[_-]?(?P<wind>\d+(?:\.\d+)?)",
        r"(?<!\d)(?P<wind>\d+(?:\.\d+)?)\s*m/s",
        r"(?<!\d)(?P<wind>\d+(?:\.\d+)?)\s*ms",
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return float(match.group("wind"))
    return float(default)


def parse_simoutputlog_wind(path: str | Path) -> tuple[float, float]:
    """Parse ``(wind_speed_mps, wind_direction_deg)`` from a UAV Delivery log name.

    Official naming is ``SIMOUTPUTLOG_{uav_speed}_{direction}-{speed}__...``
    (e.g. ``20_90-10`` = 10 m/s wind from 90 deg, ``20_0-0`` = calm). The
    generic filename regexes in :func:`extract_wind_speed_from_path` never
    match this pattern, which silently reduced the context channel to a dead
    0.0 constant; this parser reads the scenario fields directly.
    """
    match = re.search(r"SIMOUTPUTLOG_\d+_(\d+)-(\d+)__", str(path))
    if match:
        direction = float(match.group(1))
        speed = float(match.group(2))
        return speed, direction
    return extract_wind_speed_from_path(path, default=0.0), 0.0


def wind_context_vector(path: str | Path) -> tuple[float, float, float]:
    """Wind condition as ``(speed, sin(direction), cos(direction))``.

    Direction is encoded as unit-circle components so 0/360 deg cannot wrap;
    speed stays in m/s (the context normalizer rescales it anyway).
    """
    speed, direction = parse_simoutputlog_wind(path)
    rad = math.radians(direction)
    return (float(speed), float(math.sin(rad)), float(math.cos(rad)))


class TrajectoryWindowDataset(Dataset):
    def __init__(
        self,
        sequences: list[np.ndarray],
        contexts: list[float] | None,
        history_len: int,
        pred_len: int,
        window_stride: int = 1,
        normalizer: Normalizer | None = None,
        context_normalizer: Normalizer | None = None,
        fit_normalizer: bool = False,
        fit_context_normalizer: bool = False,
    ) -> None:
        self.history_len = history_len
        self.pred_len = pred_len
        self.window_stride = max(1, window_stride)
        self.normalizer = normalizer
        self.context_normalizer: Normalizer | None = context_normalizer
        self.storage_device = torch.device("cpu")

        if contexts is None:
            contexts = [0.0] * len(sequences)
        if len(contexts) != len(sequences):
            raise ValueError("contexts must have the same length as sequences")

        if not sequences:
            raise ValueError("No usable trajectory sequences were found.")

        if fit_normalizer:
            stacked = np.concatenate(sequences, axis=0)
            self.normalizer = _fit_normalizer(stacked)

        if fit_context_normalizer:
            ctx = np.asarray(contexts, dtype=np.float32)
            if ctx.ndim == 1:  # scalar contexts
                ctx = ctx.reshape(-1, 1)
            self.context_normalizer = _fit_normalizer(ctx)

        self.sequences = []
        self.contexts = []
        for seq in sequences:
            arr = seq.astype(np.float32)
            if self.normalizer is not None:
                arr = self.normalizer.transform(arr).astype(np.float32)
            self.sequences.append(arr)

        for context in contexts:
            ctx = np.asarray(context, dtype=np.float32).reshape(-1)
            if self.context_normalizer is not None:
                ctx = self.context_normalizer.transform(ctx.reshape(1, -1)).reshape(-1).astype(np.float32)
            self.contexts.append(ctx)

        self.index: list[tuple[int, int]] = []
        total_len = history_len + pred_len
        for seq_idx, seq in enumerate(self.sequences):
            for start in range(0, len(seq) - total_len + 1, self.window_stride):
                self.index.append((seq_idx, start))

        if not self.index:
            raise ValueError(
                "No training windows were created. Reduce history/prediction length or provide longer trajectories."
            )

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        seq_idx, start = self.index[idx]
        seq = self.sequences[seq_idx]
        context = self.contexts[seq_idx]
        hist_end = start + self.history_len
        pred_end = hist_end + self.pred_len
        if isinstance(seq, torch.Tensor):
            return {
                "history": seq[start:hist_end],
                "future": seq[hist_end:pred_end],
                "context": context,
            }
        return {
            "history": torch.from_numpy(seq[start:hist_end]),
            "future": torch.from_numpy(seq[hist_end:pred_end]),
            "context": torch.from_numpy(context),
        }

    def move_storage_to_device(self, device: torch.device | str) -> None:
        """Move normalized trajectory storage to a device for GPU-side slicing.

        This keeps only the original per-UAV sequences on the target device, not
        every sliding window, so it is much lighter than materializing all
        samples. Use with ``DataLoader(num_workers=0, pin_memory=False)``.
        """
        target = torch.device(device)
        self.sequences = [torch.as_tensor(seq, dtype=torch.float32, device=target) for seq in self.sequences]
        self.contexts = [torch.as_tensor(ctx, dtype=torch.float32, device=target) for ctx in self.contexts]
        self.storage_device = target


def load_csv_sequences(
    path: str | Path,
    state_columns: list[str] | None = None,
    context_column: str | None = None,
) -> tuple[list[np.ndarray], list[float]]:
    state_columns = state_columns or STATE_COLUMNS
    df = pd.read_csv(path)
    missing = [col for col in state_columns if col not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")

    if context_column and context_column not in df.columns:
        raise ValueError(f"CSV is missing context column: {context_column}")

    if "sequence_id" in df.columns:
        sequences = []
        contexts = []
        for _, group in df.groupby("sequence_id", sort=False):
            sequences.append(group[state_columns].to_numpy(dtype=np.float32))
            if context_column:
                contexts.append(float(group[context_column].iloc[0]))
            else:
                contexts.append(0.0)
        return sequences, contexts

    context = float(df[context_column].iloc[0]) if context_column else 0.0
    return [df[state_columns].to_numpy(dtype=np.float32)], [context]


SIM_OUTPUT_COLUMNS = [
    "simt",
    "id",
    "type",
    "lat",
    "lon",
    "alt",
    "tas",
    "cas",
    "vs",
    "gs",
    "distflown",
    "Temp",
    "trk",
    "hdg",
    "p",
    "rho",
    "thrust",
    "drag",
    "phase",
    "fuelflow",
]


def _latlon_to_enu(lat: np.ndarray, lon: np.ndarray, lat0: float, lon0: float) -> tuple[np.ndarray, np.ndarray]:
    earth_radius_m = 6_371_000.0
    lat_rad = np.deg2rad(lat)
    lon_rad = np.deg2rad(lon)
    lat0_rad = np.deg2rad(lat0)
    lon0_rad = np.deg2rad(lon0)
    east = earth_radius_m * (lon_rad - lon0_rad) * np.cos(lat0_rad)
    north = earth_radius_m * (lat_rad - lat0_rad)
    return east.astype(np.float32), north.astype(np.float32)


def unwrap_heading_per_sequence(ids: np.ndarray, heading_rad: np.ndarray) -> np.ndarray:
    """Unwrap heading run-by-run instead of over the whole concatenated column.

    ``np.unwrap`` on the full column treats the jump between two different
    aircraft as a phase wrap and keeps accumulating ``+/-2*pi``. On a real
    SIMOUTPUTLOG file that inflates the heading std from 2.2 rad to tens (or
    hundreds) of radians, so after normalization the yaw channel collapses to
    a constant and carries no information.

    ``ids`` must be grouped (sorted) so that each aircraft occupies one
    contiguous run, which is what ``load_simoutputlog_sequences`` guarantees by
    sorting on ``["id", "simt"]`` first.
    """
    ids = np.asarray(ids)
    heading_rad = np.asarray(heading_rad)
    unwrapped = np.empty_like(heading_rad)
    if heading_rad.size == 0:
        return unwrapped
    starts = np.flatnonzero(np.concatenate(([True], ids[1:] != ids[:-1])))
    ends = np.append(starts[1:], len(ids))
    for start, end in zip(starts, ends):
        unwrapped[start:end] = np.unwrap(heading_rad[start:end])
    return unwrapped


def load_simoutputlog_sequences(
    path: str | Path,
    min_sequence_len: int,
    state_columns: list[str] | None = None,
    temporal_stride: int = 1,
    context_mode: str = "none",
) -> tuple[list[np.ndarray], list]:
    """Load BlueSky-style SIMOUTPUTLOG files as per-UAV trajectory sequences.

    The log stores geodetic position and aviation track angles. We convert:
    lat/lon/alt -> local ENU x/y/z, and gs/trk/vs -> vx/vy/vz.

    ``context_mode``: ``"none"`` keeps the legacy dead-constant scalar
    context (0.0); ``"wind"`` attaches the scenario wind condition vector
    ``(speed, sin(dir), cos(dir))`` parsed from the UAV Delivery file name.
    """
    state_columns = state_columns or ["x", "y", "z", "vx", "vy", "vz", "yaw"]
    temporal_stride = max(1, temporal_stride)
    df = pd.read_csv(path, comment="#", header=None, names=SIM_OUTPUT_COLUMNS, skipinitialspace=True)
    df = df.sort_values(["id", "simt"]).reset_index(drop=True)

    lat0 = float(df["lat"].iloc[0])
    lon0 = float(df["lon"].iloc[0])
    x, y = _latlon_to_enu(df["lat"].to_numpy(), df["lon"].to_numpy(), lat0, lon0)
    trk_rad = np.deg2rad(df["trk"].to_numpy(dtype=np.float32))
    hdg_rad = np.deg2rad(df["hdg"].to_numpy(dtype=np.float32))

    # Unwrap heading per UAV, never across the whole column. See
    # ``unwrap_heading_per_sequence`` for why a global unwrap destroys yaw.
    yaw_unwrapped = unwrap_heading_per_sequence(df["id"].to_numpy(), hdg_rad)

    converted = pd.DataFrame(
        {
            "sequence_id": df["id"].to_numpy(),
            "simt": df["simt"].to_numpy(dtype=np.float32),
            "x": x,
            "y": y,
            "z": df["alt"].to_numpy(dtype=np.float32),
            "vx": df["gs"].to_numpy(dtype=np.float32) * np.sin(trk_rad),
            "vy": df["gs"].to_numpy(dtype=np.float32) * np.cos(trk_rad),
            "vz": df["vs"].to_numpy(dtype=np.float32),
            "yaw": yaw_unwrapped.astype(np.float32),
            "thrust": df["thrust"].to_numpy(dtype=np.float32),
            "drag": df["drag"].to_numpy(dtype=np.float32),
        }
    )

    missing = [col for col in state_columns if col not in converted.columns]
    if missing:
        raise ValueError(f"SIMOUTPUTLOG conversion cannot provide requested columns: {missing}")

    sequences = []
    contexts = []
    if context_mode == "wind":
        context_value: tuple[float, ...] = wind_context_vector(path)
    else:
        context_value = (extract_wind_speed_from_path(path, default=0.0),)
    for _, group in converted.groupby("sequence_id", sort=False):
        sampled = group.iloc[::temporal_stride]
        if len(sampled) >= min_sequence_len:
            sequences.append(sampled[state_columns].to_numpy(dtype=np.float32))
            contexts.append(context_value)
    return sequences, contexts


def discover_data_files(path: str | Path, pattern: str) -> list[Path]:
    root = Path(path)
    if root.is_file():
        return [root]
    if not root.exists():
        raise FileNotFoundError(f"Data path does not exist: {root}")
    files = sorted(root.rglob(pattern))
    if not files:
        raise FileNotFoundError(f"No files matching {pattern!r} were found under {root}")
    return files


def load_simoutputlog_collection(
    path: str | Path,
    min_sequence_len: int,
    state_columns: list[str] | None = None,
    file_pattern: str = "*.log",
    temporal_stride: int = 1,
    max_files: int | None = None,
    context_mode: str = "none",
) -> tuple[list[np.ndarray], list, list[Path], list[int]]:
    files = discover_data_files(path, file_pattern)
    if max_files is not None:
        files = files[:max_files]

    sequences: list[np.ndarray] = []
    contexts: list = []
    used_files: list[Path] = []
    file_counts: list[int] = []
    for file in files:
        file_sequences, file_contexts = load_simoutputlog_sequences(
            file,
            min_sequence_len=min_sequence_len,
            state_columns=state_columns,
            temporal_stride=temporal_stride,
            context_mode=context_mode,
        )
        if file_sequences:
            sequences.extend(file_sequences)
            contexts.extend(file_contexts)
            used_files.append(file)
            file_counts.append(len(file_sequences))
    return sequences, contexts, used_files, file_counts


# Gazebo conflict-100 dataset (actual_csv/*.csv, dual-drone scenarios)

def _gazebo_state_column(col: str) -> str:
    """Map the model state column name to the actual_* column in the CSV."""
    if col in ("x", "y", "z", "vx", "vy", "vz"):
        return f"actual_{col}"
    return col


def load_gazebo_conflict_collection(
    path: str | Path,
    min_sequence_len: int,
    state_columns: list[str] | None = None,
    temporal_stride: int = 1,
    split: str = "train",
    test_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[list[np.ndarray], list, list[str], list[int]]:
    """Load the Gazebo conflict-100 scenarios as per-drone 1 Hz sequences.

    Each ``*_actual.csv`` holds one 120 s two-drone scenario sampled at 10 Hz.
    Trajectories are interpolated onto a 1 s grid (yaw is unwrapped first so
    interpolation never crosses the +/-pi seam), producing two sequences per
    scenario. Scenarios are shuffled once with a fixed seed and then split
    into a train pool (further split by ``split_by_file`` into train/val) and
    a held-out test pool, so no scenario is ever seen by both training and
    testing. ``split`` selects which pool to return.
    """
    state_columns = state_columns or STATE_COLUMNS
    root = Path(path)
    csv_dir = root / "actual_csv" if (root / "actual_csv").is_dir() else root
    files = sorted(csv_dir.glob("*_actual.csv"))
    if not files:
        raise FileNotFoundError(f"no *_actual.csv found under {csv_dir}")

    scenarios: list[tuple[str, list[np.ndarray]]] = []
    for file in files:
        sid = file.stem.removesuffix("_actual")
        df = pd.read_csv(file)
        seqs: list[np.ndarray] = []
        for _, group in df.groupby("drone_id", sort=True):
            g = group.sort_values("t")
            t = g["t"].to_numpy(dtype=np.float64)
            grid = np.arange(t.min(), t.max(), 1.0)
            cols = {}
            for col in state_columns:
                src = _gazebo_state_column(col)
                values = g[src].to_numpy(dtype=np.float64)
                if col == "yaw":
                    values = np.unwrap(values)
                cols[col] = np.interp(grid, t, values)
            seq = np.column_stack([cols[c] for c in state_columns])
            if temporal_stride > 1:
                seq = seq[::temporal_stride]
            if len(seq) >= min_sequence_len:
                seqs.append(seq.astype(np.float32))
        if seqs:
            scenarios.append((sid, seqs))
    if not scenarios:
        raise ValueError(f"no scenario long enough for {min_sequence_len} steps in {csv_dir}")

    # One fixed shuffle so the train/val/test partition is reproducible and
    # (in expectation) stratified across conflict / near-miss / no-conflict.
    split_path = root / "scenario_split.csv"
    if split_path.exists():
        assignments = pd.read_csv(split_path, dtype={"scenario_id": str})
        ids = assignments["scenario_id"]
        if (ids.duplicated().any() or set(ids) != {sid for sid, _ in scenarios}
                or set(assignments["split"]) != {"train", "test"}):
            raise ValueError(f"Invalid or stale scenario partition: {split_path}")
        by_id = assignments.set_index("scenario_id")["split"].to_dict()
        pool = [(sid, seqs) for sid, seqs in scenarios if by_id[sid] == split]
    else:
        order = np.random.default_rng(seed).permutation(len(scenarios))
        scenarios = [scenarios[i] for i in order]
        n_test = max(1, round(len(scenarios) * test_ratio))
        pool = scenarios[n_test:] if split == "train" else scenarios[:n_test]

    sequences: list[np.ndarray] = []
    contexts: list = []
    scenario_ids: list[str] = []
    file_counts: list[int] = []
    for sid, seqs in pool:
        sequences.extend(seqs)
        contexts.extend([0.0] * len(seqs))
        scenario_ids.append(sid)
        file_counts.append(len(seqs))
    return sequences, contexts, scenario_ids, file_counts


def split_sequences(sequences: list[np.ndarray], train_ratio: float) -> tuple[list[np.ndarray], list[np.ndarray]]:
    if len(sequences) == 1:
        seq = sequences[0]
        split = max(1, int(len(seq) * train_ratio))
        return [seq[:split]], [seq[split:]]

    split = max(1, int(len(sequences) * train_ratio))
    return sequences[:split], sequences[split:]


def split_by_file(
    sequences: list[np.ndarray],
    contexts: list[float],
    file_counts: list[int],
    train_ratio: float,
) -> tuple[list[np.ndarray], list[np.ndarray], list[float], list[float], int]:
    """Split sequences at the *scenario file* level, never inside a file.

    All UAV sequences of one SIMOUTPUTLOG log share the same simulated
    scenario (wind condition, airspace, departure distribution). Splitting
    sequences randomly inside a file puts train and validation windows from
    the same scenario on both sides, so the validation score measures
    memorisation of that scenario rather than generalisation to unseen
    conditions. Splitting by file forces every validation scenario to be
    unseen during training.

    Files are consumed in discovery order until ``train_ratio`` of the total
    sequence count is reached; both sides always keep at least one file.
    Returns ``(train_sequences, val_sequences, train_contexts,
    val_contexts, num_train_files)``.
    """
    num_files = len(file_counts)
    if num_files <= 1:
        split_idx = max(1, int(len(sequences) * train_ratio))
        return sequences[:split_idx], sequences[split_idx:], contexts[:split_idx], contexts[split_idx:], num_files

    target = train_ratio * sum(file_counts)
    cumulative = 0
    num_train_files = 0
    for count in file_counts[:-1]:  # keep at least one file for validation
        if cumulative >= target:
            break
        cumulative += count
        num_train_files += 1
    num_train_files = max(1, num_train_files)

    split_idx = sum(file_counts[:num_train_files])
    return (
        sequences[:split_idx],
        sequences[split_idx:],
        contexts[:split_idx],
        contexts[split_idx:],
        num_train_files,
    )


def generate_synthetic_sequences(
    num_sequences: int,
    sequence_len: int,
    dt: float,
    noise_std: float,
    seed: int = 42,
) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    sequences = []

    for _ in range(num_sequences):
        t = np.arange(sequence_len, dtype=np.float32) * dt
        radius = rng.uniform(2.0, 8.0)
        omega = rng.uniform(0.25, 0.9)
        vz_base = rng.uniform(-0.2, 0.35)
        phase = rng.uniform(0.0, 2.0 * np.pi)

        x = radius * np.cos(omega * t + phase)
        y = radius * np.sin(omega * t + phase)
        z = 2.0 + vz_base * t + 0.6 * np.sin(0.5 * omega * t + phase)

        vx = -radius * omega * np.sin(omega * t + phase)
        vy = radius * omega * np.cos(omega * t + phase)
        vz = vz_base + 0.3 * omega * np.cos(0.5 * omega * t + phase)

        yaw = np.unwrap(np.arctan2(vy, vx)).astype(np.float32)
        roll = 0.12 * np.sin(omega * t + phase + np.pi / 4.0)
        pitch = 0.12 * np.cos(omega * t + phase)

        seq = np.stack([x, y, z, vx, vy, vz, roll, pitch, yaw], axis=-1).astype(np.float32)
        seq += rng.normal(0.0, noise_std, size=seq.shape).astype(np.float32)
        sequences.append(seq)

    return sequences
