"""Empirical probability-scale calibration.

Pooled-by-horizon quantiles. For each horizon k the Mahalanobis
scores of ALL calibration residuals (pooled across maneuver classes) are
collected and the empirical quantile Q[k, q] becomes the ellipsoid boundary:

    z[s, n, k] = sum_c (e[c] - b[c, k, m])^2 / v_tilde[c, k, m]
    a[k, q]    = sqrt(Q[k, q] / chi2_3(q))
    Sigma_cal  = a^2 * Sigma_tilde

Coverage is *empirical* probability calibration.  Because the calibration
scores come from overlapping windows, NO strict finite-sample conformal
guarantee is claimed; the driver reports scene-level bootstrap intervals.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# chi-square quantiles, df = 3 (hard-coded; scipy is not a dependency)
CHI2_3 = {0.50: 2.365973956631083, 0.90: 6.251388862517062,
          0.95: 7.814727969970814, 0.99: 11.344866730144373}


def mahalanobis_scores(df: pd.DataFrame, tilde: dict, classes: list[str],
                       horizon: int = 20) -> np.ndarray:
    """Diagonal Mahalanobis scores z for every residual row.

    Rows whose maneuver has a fallback/global-only cell use the global bias
    and the global variance through ``tilde['local_tilde']`` (already shrunk).
    """
    cls_idx = {m: i for i, m in enumerate(classes)}
    e = df[["error_x", "error_y", "error_z"]].to_numpy(dtype=np.float64)
    kk = df["prediction_step"].to_numpy(dtype=int) - 1
    mm = df["motion_at_issue"].to_numpy()
    z = np.full(len(df), np.nan)
    g_var = tilde["global_var"]
    g_bias = tilde["global_bias"]
    for i in range(len(df)):
        m = mm[i]
        k = kk[i]
        if m in cls_idx:
            v = tilde["local_tilde"][m]["var_tilde"][k]
            b = tilde["local_tilde"][m]["bias"][k]
        else:  # unknown maneuver at inference time -> global fallback
            v = g_var[k]
            b = g_bias[k]
        d = e[i] - b
        z[i] = float(np.sum(d * d / v))
    return z


class ProbabilityCalibrator:
    def __init__(self, quantiles=(0.50, 0.90, 0.95, 0.99), horizon: int = 20):
        for q in quantiles:
            if q not in CHI2_3:
                raise ValueError(f"no chi2 quantile tabulated for q={q}")
        self.quantiles = tuple(quantiles)
        self.horizon = horizon
        self.Q_: np.ndarray | None = None     # (K, n_q)
        self.a_: np.ndarray | None = None     # (K, n_q)
        self.n_scores_: np.ndarray | None = None

    def fit(self, df_cal: pd.DataFrame, tilde: dict, classes: list[str]) -> "ProbabilityCalibrator":
        z = mahalanobis_scores(df_cal, tilde, classes, self.horizon)
        if np.isnan(z).all():
            raise ValueError("no calibration scores computed")
        K, nq = self.horizon, len(self.quantiles)
        self.Q_ = np.full((K, nq), np.nan)
        self.a_ = np.full((K, nq), np.nan)
        self.n_scores_ = np.zeros(K, dtype=int)
        kk = df_cal["prediction_step"].to_numpy(dtype=int) - 1
        for k in range(K):
            zk = z[kk == k]
            zk = zk[np.isfinite(zk)]
            self.n_scores_[k] = len(zk)
            for qi, q in enumerate(self.quantiles):
                if len(zk) >= 10:   # below this an empirical quantile is meaningless
                    self.Q_[k, qi] = np.quantile(zk, q)
                    self.a_[k, qi] = float(np.sqrt(self.Q_[k, qi] / CHI2_3[q]))
        return self

    def coverage(self, df_test: pd.DataFrame, tilde: dict, classes: list[str]) -> pd.DataFrame:
        """Empirical coverage per horizon x maneuver x q using Sigma_cal boundaries.

        Coverage condition: z <= Q[k, q] (the empirical-quantile convention).
        The chi2 convention (z <= chi2_3(q)) is reported by ``coverage_chi2``.
        """
        z = mahalanobis_scores(df_test, tilde, classes, self.horizon)
        kk = df_test["prediction_step"].to_numpy(dtype=int) - 1
        mm = df_test["motion_at_issue"].to_numpy()
        rows = []
        for m in list(dict.fromkeys(mm.tolist())) + ["all"]:
            sel = np.ones(len(df_test), dtype=bool) if m == "all" else (mm == m)
            if not sel.any():
                continue
            for qi, q in enumerate(self.quantiles):
                hit, tot, per_k = 0, 0, np.zeros(self.horizon)
                for i in np.flatnonzero(sel):
                    k = kk[i]
                    qv = self.Q_[k, qi]
                    if not np.isfinite(qv):
                        continue
                    tot += 1
                    ok = z[i] <= qv
                    hit += int(ok)
                    per_k[k] += ok
                if tot:
                    rows.append({"maneuver": m, "q": q, "coverage": hit / tot,
                                 "n_windows": tot,
                                 "per_horizon_coverage": (per_k / np.maximum(
                                     (kk[sel][:, None] == np.arange(self.horizon)).sum(0), 1)).round(4).tolist()})
        return pd.DataFrame(rows)
