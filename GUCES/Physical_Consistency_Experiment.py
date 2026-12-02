"""E4: physical-consistency metrics for predicted trajectories.

A learned trajectory predictor should not command dynamics the vehicle cannot
fly.  This script measures, for every predicted 20 s trajectory (and for the
CV extrapolation and the ground truth), the distribution of

    speed |v|, vertical rate |vz|, acceleration |a|, jerk |da/dt|

over all predicted steps, plus violation rates against quadrotor-class limits
(DJI M600-ish): speed > 25 m/s, |vz| > 5 m/s, |a| > 5 m/s^2.

Velocities/accelerations are derived numerically from predicted positions
(p_[k+1]-p_k)/dt, which is model-agnostic and applies to the CV baseline as
well.  Evaluation uses the exact same held-out sets as the accuracy
experiments (E1 validation split; Gazebo stratified test split).

Usage:
    GAZEBO_DATA_DIR=... python Physical_Consistency_Experiment.py
Outputs runs/physical_consistency.csv and prints a summary table.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

os.environ.setdefault(
    "GAZEBO_DATA_DIR", r"<path-to-guces-dataset> output\dataset_clean237"
)

import E1_Experiment as E1  # noqa: E402
import Gazebo_Experiment as G  # noqa: E402

BATCH = 256
LIMITS = {"speed": 25.0, "vz": 5.0, "acc": 5.0}  # m/s, m/s, m/s^2


def stats_from_positions(pos: torch.Tensor, dt: float) -> dict[str, torch.Tensor]:
    """pos: (N, T, 3) -> flattened per-step dynamic quantities (N*(T-1),)."""
    vel = (pos[:, 1:] - pos[:, :-1]) / dt                       # (N, T-1, 3)
    acc = (vel[:, 1:] - vel[:, :-1]) / dt                       # (N, T-2, 3)
    flat_v = vel.reshape(-1, 3)
    flat_a = acc.reshape(-1, 3)
    speed = flat_v.norm(dim=-1)
    vz = flat_v[:, 2].abs()
    acc_mag = flat_a.norm(dim=-1)
    jerk = (acc[:, 1:] - acc[:, :-1]).reshape(-1, 3).norm(dim=-1)
    return {"speed": speed, "vz": vz, "acc": acc_mag, "jerk": jerk}


def summarize(tag: str, variant: str, dyn: dict[str, torch.Tensor]) -> dict:
    row: dict = {"dataset": tag, "variant": variant}
    for key, t in dyn.items():
        row[f"{key}_mean"] = float(t.mean())
        row[f"{key}_p99"] = float(torch.quantile(t, 0.99))
        row[f"{key}_max"] = float(t.max())
    row["viol_speed"] = float((dyn["speed"] > LIMITS["speed"]).float().mean())
    row["viol_vz"] = float((dyn["vz"] > LIMITS["vz"]).float().mean())
    row["viol_acc"] = float((dyn["acc"] > LIMITS["acc"]).float().mean())
    return row


@torch.no_grad()
def run_dataset(tag: str, variant: str, loader, make_pred, device) -> list[dict]:
    """make_pred(hist, fut, ctx) -> dict of position tensors (cpu)."""
    rows: list[dict] = []
    agg = {"gt": {}, "cv": {}, "model": {}}
    for batch in loader:
        hist = batch["history"]
        fut = batch["future"]
        ctx = batch.get("context")
        out = make_pred(hist, fut, ctx)
        dt = out["dt"]
        for key, pos in out["positions"].items():
            s = stats_from_positions(pos, dt)
            for k, v in s.items():
                agg[key][k] = torch.cat([agg[key].get(k, v.new_empty(0)), v])
    for key in ("gt", "cv", "model"):
        if agg[key]:
            rows.append(summarize(tag, f"{variant}:{key}", agg[key]))
    return rows


@torch.no_grad()
def run_e1(device) -> list[dict]:
    rows = []
    for name in ("cv_baseline", "pinn_lstm", "pinn_lstm_gate"):
        cfg = E1.build_variant_config(name)
        _, val_set = E1.make_datasets(cfg, E1.DATA_PATH, synthetic=False)
        loader = torch.utils.data.DataLoader(val_set, batch_size=BATCH, shuffle=False)
        normalizer = val_set.normalizer
        model = None
        if name != "cv_baseline":
            ckpt = torch.load(E1.OUT_DIR / name / "checkpoint.pt",
                              map_location="cpu", weights_only=False)
            model = E1.build_model(cfg).to(device)
            model.load_state_dict(ckpt["model"])
            model.eval()
        dt = float(cfg["data"].get("effective_dt", cfg["data"]["dt"]))
        pred_len = cfg["data"]["pred_len"]
        ks = torch.arange(1, pred_len + 1, dtype=torch.float32)

        def make_pred(hist, fut, ctx, model=model, normalizer=normalizer, dt=dt, ks=ks):
            true = (normalizer.inverse_tensor(fut)[..., :3]
                    if normalizer else fut[..., :3])
            anchor = (normalizer.inverse_tensor(hist[:, -1])
                      if normalizer else hist[:, -1])
            cv = anchor[:, None, :3] + anchor[:, None, 3:6] * dt * ks.view(1, -1, 1)
            if model is None:
                return {"positions": {"gt": true, "cv": cv}, "dt": dt}
            hist_d = hist.to(device)
            ctx_d = ctx.to(device) if torch.is_tensor(ctx) else ctx
            out = model(hist_d, ctx_d)
            pred = (normalizer.inverse_tensor(out["states"].detach().cpu())[..., :3]
                    if normalizer else out["states"].detach().cpu()[..., :3])
            return {"positions": {"gt": true, "cv": cv, "model": pred}, "dt": dt}

        print(f"[E1] {name}: {len(val_set)} windows")
        rows += run_dataset("E1_UAV_Delivery", name, loader, make_pred, device)
    return rows


@torch.no_grad()
def run_gazebo(device) -> list[dict]:
    rows = []
    for name in ("cv_baseline", "pinn_lstm", "pinn_lstm_gate"):
        cfg = G.build_variant_config(name)
        model, normalizer = None, None
        if name != "cv_baseline":
            ckpt_path = Path(cfg["train"]["output_dir"]) / "checkpoint.pt"
            model, normalizer = G.load_trained_model(ckpt_path, device)
        test_set, _ = G.build_test_set(normalizer)
        loader = torch.utils.data.DataLoader(test_set, batch_size=BATCH, shuffle=False)
        dt = float(cfg["data"].get("effective_dt", cfg["data"]["dt"]))
        pred_len = cfg["data"]["pred_len"]
        ks = torch.arange(1, pred_len + 1, dtype=torch.float32)

        def make_pred(hist, fut, ctx, model=model, normalizer=normalizer, dt=dt, ks=ks):
            true = (normalizer.inverse_tensor(fut)[..., :3]
                    if normalizer else fut[..., :3])
            anchor = (normalizer.inverse_tensor(hist[:, -1])
                      if normalizer else hist[:, -1])
            cv = anchor[:, None, :3] + anchor[:, None, 3:6] * dt * ks.view(1, -1, 1)
            if model is None:
                return {"positions": {"gt": true, "cv": cv}, "dt": dt}
            hist_d = hist.to(device)
            ctx_d = ctx.to(device) if torch.is_tensor(ctx) else ctx
            out = model(hist_d, ctx_d)
            pred = (normalizer.inverse_tensor(out["states"].detach().cpu())[..., :3]
                    if normalizer else out["states"].detach().cpu()[..., :3])
            return {"positions": {"gt": true, "cv": cv, "model": pred}, "dt": dt}

        print(f"[Gazebo] {name}: {len(test_set)} windows")
        rows += run_dataset("Gazebo_237", name, loader, make_pred, device)
    return rows


def main() -> None:
    device = G.get_device("cuda" if G.USE_GPU else "cpu")
    rows = run_e1(device) + run_gazebo(device)
    df = pd.DataFrame(rows)
    out = ROOT / "runs" / "physical_consistency.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")
    cols = ["dataset", "variant", "speed_p99", "vz_p99", "acc_p99", "jerk_p99",
            "acc_max", "viol_speed", "viol_vz", "viol_acc"]
    print(df[cols].round(3).to_string(index=False))
    print(f"\nsaved: {out}")


if __name__ == "__main__":
    main()
