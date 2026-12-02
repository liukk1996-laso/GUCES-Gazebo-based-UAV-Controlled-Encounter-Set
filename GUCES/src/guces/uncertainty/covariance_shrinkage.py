"""Diagonal covariance shrinkage with small-sample fallback.

Applies the diagonal shrinkage

    Sigma_tilde[k, m] = (1 - lam) * Sigma_local[k, m] + lam * Sigma_global[k] + eps * I
    lam[k, m] = tau / (N_eff[k, m] + tau)

``N_eff`` is the scene count (cluster level), never the window count.
``tau`` is chosen by scene-grouped cross-validation inside the fit pool
(Gaussian negative log-likelihood of held-out scenes).
"""

from __future__ import annotations

import numpy as np

from .covariance_estimator import AXES


class ShrinkageModel:
    def __init__(self, tau: float = 20.0, epsilon: float = 1e-4,
                 minimum_scene_count: int = 5, horizon: int = 20):
        if tau <= 0 or epsilon < 0:
            raise ValueError("tau must be positive, epsilon non-negative")
        self.tau = float(tau)
        self.epsilon = float(epsilon)
        self.minimum_scene_count = int(minimum_scene_count)
        self.horizon = int(horizon)
        self.lam_: np.ndarray | None = None
        self.fallback_: np.ndarray | None = None   # bool (horizon, n_classes)
        self.classes_: list[str] = []

    def shrink_stats(self, stats: dict) -> dict:
        """Apply shrinkage to a fitted stats dict; returns tilde arrays."""
        g_var = stats["global"]["var"]                       # (K, 3)
        classes = list(stats["local"].keys())
        self.classes_ = classes
        K = self.horizon
        lam = np.zeros((K, len(classes)))
        fb = np.zeros((K, len(classes)), dtype=bool)
        local_tilde = {}
        for mi, m in enumerate(classes):
            loc = stats["local"][m]
            v = np.zeros((K, 3))
            for k in range(K):
                n_sc = int(loc["n_scenes"][k])
                if n_sc < self.minimum_scene_count or not np.all(np.isfinite(loc["var"][k])) \
                        or np.any(loc["var"][k] <= 0):
                    # fallback: global estimate for this (k, m)
                    v[k] = g_var[k]
                    lam[k, mi] = 1.0
                    fb[k, mi] = True
                    continue
                l = self.tau / (n_sc + self.tau)
                lam[k, mi] = l
                v[k] = (1.0 - l) * loc["var"][k] + l * g_var[k] + self.epsilon
            local_tilde[m] = {"var_tilde": v, "bias": loc["bias"].copy(),
                              "n_scenes": loc["n_scenes"].copy()}
        self.lam_ = lam
        self.fallback_ = fb
        return {"classes": classes, "lam": lam, "fallback": fb, "local_tilde": local_tilde,
                "global_var": g_var, "global_bias": stats["global"]["bias"].copy(),
                "tau": self.tau, "epsilon": self.epsilon}

    def choose_tau(self, df, classes: tuple[str, ...], n_groups: int = 4, seed: int = 42,
                   grid=None) -> tuple[float, dict]:
        """Scene-grouped CV: pick tau minimising held-out Gaussian NLL."""
        from .covariance_estimator import fit_global_local

        grid = grid or [2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 1e6]
        rng = np.random.default_rng(seed)
        scenes = np.array(sorted(df["scene_id"].unique()))
        rng.shuffle(scenes)
        groups = np.array_split(scenes, n_groups)

        scores: dict[float, float] = {}
        for tau in grid:
            self.tau = float(tau)
            total_nll = 0.0
            total_rows = 0
            for g in groups:
                held = set(g.tolist())
                train_scenes = set(scenes.tolist()) - held
                sub = df[df["scene_id"].isin(train_scenes)]
                st = fit_global_local(sub, classes=classes, horizon=self.horizon)
                sh = self.shrink_stats(st)
                # score held-out residuals under tilde distributions
                hd = df[df["scene_id"].isin(held)]
                e = hd[["error_x", "error_y", "error_z"]].to_numpy(dtype=np.float64)
                kk = hd["prediction_step"].to_numpy(dtype=int) - 1
                mm = hd["motion_at_issue"].to_numpy()
                cls_idx = {m: i for i, m in enumerate(classes)}
                for row in range(len(e)):
                    k, m = kk[row], mm[row]
                    if m not in cls_idx:
                        continue
                    v = sh["local_tilde"][m]["var_tilde"][k]
                    b = sh["local_tilde"][m]["bias"][k]
                    d = e[row] - b
                    total_nll += float(np.sum(np.log(2 * np.pi * v) + d * d / v))
                    total_rows += 1
            scores[tau] = total_nll / max(total_rows, 1)
        best = min(scores, key=scores.get)
        self.tau = float(best)
        return best, scores
