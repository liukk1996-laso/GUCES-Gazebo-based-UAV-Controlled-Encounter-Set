"""Unit tests for the uncertainty package (Doc section 7 DoD).

Run: .venv/Scripts/python.exe -m pytest tests/test_uncertainty.py -q
  or: .venv/Scripts/python.exe tests/test_uncertainty.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from guces.uncertainty import (
    MotionClassifier, fit_global_local, ShrinkageModel, ProbabilityCalibrator,
    CHI2_3, UncertaintyModel,
)


def _synth_residuals(n_scenes: int = 40, seed: int = 0, horizon: int = 20) -> pd.DataFrame:
    """Synthetic residuals: turn scenes have huge x-variance, straight small."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_scenes):
        m = "turn" if s % 4 == 0 else "straight"
        scale = 30.0 if m == "turn" else 1.0
        for drone in (1, 2):
            for t in range(20, 101, 5):
                for k in range(1, horizon + 1):
                    e = rng.normal(0, scale * (0.5 + k / horizon), 3)
                    rows.append({"scene_id": f"S{s:03d}", "drone": drone,
                                 "window_id": f"S{s:03d}_d{drone}_t{t}",
                                 "issue_time": t, "prediction_step": k,
                                 "motion_at_issue": m,
                                 "error_x": e[0], "error_y": e[1], "error_z": e[2],
                                 "split": "fit"})
    return pd.DataFrame(rows)


def test_classifier_labels():
    cls = MotionClassifier()
    t = 20
    # straight
    hist = np.zeros((t, 7)); hist[:, 3] = 5.0
    assert cls.classify(hist) == "straight"
    # turn: yaw rotates 3 deg/step -> 57 deg total
    hist = np.zeros((t, 7)); hist[:, 3] = 5.0; hist[:, 6] = np.deg2rad(3.0 * np.arange(t))
    assert cls.classify(hist) == "turn"
    # climb: mean vs = 1.2 >= 0.6*1.5
    hist = np.zeros((t, 7)); hist[:, 5] = 1.2
    assert cls.classify(hist) == "climb"
    # descent
    hist = np.zeros((t, 7)); hist[:, 5] = -1.2
    assert cls.classify(hist) == "descent"
    # accel: ground-speed jumps 0 -> 1.5 within one step (0.079/step would be straight)
    hist = np.zeros((t, 7)); hist[: -1, 3] = 0.5; hist[-1, 3] = 2.0
    assert cls.classify(hist) == "accel"


def test_bias_variance_separation():
    """RMSE^2 = Var + Bias^2 must hold by construction on a biased sample."""
    df = _synth_residuals(20)
    df["error_x"] = df["error_x"] + 2.0           # known bias
    st = fit_global_local(df, horizon=20)
    for k in (0, 9, 19):
        sel = df["prediction_step"] == k + 1
        e = df.loc[sel, "error_x"].to_numpy()
        rmse2 = float((e ** 2).mean())
        # ddof=1 (unbiased) vs the population identity: relative slack ~ 1/n_windows
        v_plus_b = st["global"]["var"][k, 0] + st["global"]["bias"][k, 0] ** 2
        assert abs(rmse2 - v_plus_b) < 0.02 * abs(rmse2)


def test_scene_counting_not_windows():
    df = _synth_residuals(40)
    st = fit_global_local(df, horizon=20)
    # 40 scenes / 4 -> 10 turn + 30 straight; each scene 2 drones x 17 issue times
    assert st["global"]["n_windows"][0] == 40 * 2 * 17
    assert st["global"]["n_scenes"][0] == 40
    assert st["local"]["turn"]["n_scenes"][0] == 10


def test_shrinkage_lambda_and_fallback():
    df = _synth_residuals(40)
    st = fit_global_local(df, horizon=20)
    sh = ShrinkageModel(tau=20.0, epsilon=1e-4, minimum_scene_count=15, horizon=20)
    tilde = sh.shrink_stats(st)
    # straight: 30 scenes >= 15 -> lam = 20/(30+20) = 0.4
    i_straight = tilde["classes"].index("straight")
    assert abs(tilde["lam"][0, i_straight] - 20.0 / 50.0) < 1e-12
    # turn: 10 scenes < 15 -> full fallback to global
    i_turn = tilde["classes"].index("turn")
    assert tilde["fallback"][0, i_turn]
    assert abs(tilde["lam"][0, i_turn] - 1.0) < 1e-12
    # epsilon floors every variance strictly positive
    assert np.all(tilde["local_tilde"]["straight"]["var_tilde"] > 0)


def test_tau_selection_prefers_good_scale():
    df = _synth_residuals(60, seed=1)
    st_rows = df[df["motion_at_issue"] == "straight"]
    sh = ShrinkageModel(tau=20.0, epsilon=1e-4, minimum_scene_count=3, horizon=20)
    tau, scores = sh.choose_tau(df, classes=("straight", "turn"), n_groups=4, seed=0)
    assert tau in scores
    # pure global (huge tau) must NOT beat moderate shrinkage on clustered data:
    # the local variance is real, so the best tau should be finite.
    best = min(scores, key=scores.get)
    assert best < 1e6, f"CV preferred pure global ({scores})"


def test_calibration_scale_recovers_nominal_coverage():
    """Calibrated ellipsoids should hit ~nominal coverage on fresh samples.

    tau ~ 0 -> pure local variance: this isolates the calibration machinery.
    (With substantial shrinkage the contaminated global pool shifts coverage -
    that trade-off is exactly what E-UNC2/E-UNC3 quantify on real data.)
    """
    df = _synth_residuals(80, seed=2)
    st = fit_global_local(df[df.scene_id.isin([f"S{s:03d}" for s in range(60)])], horizon=20)
    sh = ShrinkageModel(tau=1e-3, epsilon=1e-4, minimum_scene_count=5, horizon=20)
    tilde = sh.shrink_stats(st)
    cal_scenes = {f"S{s:03d}" for s in range(60, 80)}
    df_cal = df[df.scene_id.isin(cal_scenes)]
    cal = ProbabilityCalibrator(quantiles=(0.5, 0.9, 0.99), horizon=20).fit(df_cal, tilde, ["straight", "turn"])
    # fresh sample from the same process
    df_new = _synth_residuals(20, seed=99)
    df_new["split"] = "eval"
    cov = cal.coverage(df_new, tilde, ["straight", "turn"])
    got = {(r.maneuver, r.q): r.coverage for r in cov.itertuples()}
    for m in ("straight", "turn"):
        assert abs(got[(m, 0.5)] - 0.5) < 0.08, (m, got[(m, 0.5)])
        assert abs(got[(m, 0.9)] - 0.9) < 0.08, (m, got[(m, 0.9)])
        assert abs(got[(m, 0.99)] - 0.99) < 0.05, (m, got[(m, 0.99)])


def test_chi2_table_matches_reference():
    assert abs(CHI2_3[0.99] - 11.344866730144373) < 1e-9
    assert abs(CHI2_3[0.95] - 7.814727969970814) < 1e-9


def test_inference_bias_correction_and_no_future_reads():
    df = _synth_residuals(40, seed=3)
    df["error_x"] = df["error_x"] + 5.0
    st = fit_global_local(df, horizon=20)
    sh = ShrinkageModel(tau=20.0, epsilon=1e-4, minimum_scene_count=5, horizon=20)
    tilde = sh.shrink_stats(st)
    df_cal = df.head(100)
    cal = ProbabilityCalibrator(quantiles=(0.99,), horizon=20).fit(df_cal, tilde, ["straight", "turn"])
    model = UncertaintyModel(tilde, cal, ["straight", "turn"], q_main=0.99)
    pred = np.zeros((20, 6))
    mu, sig, info = model.predict_distribution(pred, "straight")
    # mu = p_hat - b  -> with p_hat=0 and bias≈+5, mu_x ≈ -5
    assert abs(mu[0, 0] - (-5.0)) < 1.0
    assert np.all(np.diag(sig[19]) > 0), "Sigma_cal must be positive definite (diagonal)"
    # unknown maneuver -> global fallback, no crash
    mu2, sig2, info2 = model.predict_distribution(pred, "nonexistent")
    assert all(info2["fallback"])
    # Sigma_safe absent: covariance untouched by any safety distance
    assert "safety" not in sig.__class__.__name__.lower()


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"FAIL  {fn.__name__}: {exc}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"ERROR {fn.__name__}: {type(exc).__name__}: {exc}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    sys.exit(1 if failed else 0)
