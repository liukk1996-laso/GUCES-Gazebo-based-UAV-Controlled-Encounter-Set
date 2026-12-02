"""Online inference: predicted trajectory + issue-time maneuver -> calibrated distribution.

Downstream consumers (conflict-probability pipeline, dynamic separation) obtain
calibrated distributions through this module. It never reads future ground truth.

    mu[k]    = p_hat[k] - b[k, m]                      (bias-corrected mean)
    Sigma[k] = a[k, q]^2 * diag(v_tilde[k, m])          (calibrated diagonal)

The physical conflict band D is a decision boundary supplied to the
conflict-probability module; it is not part of the covariance.
"""

from __future__ import annotations

import numpy as np


class UncertaintyModel:
    def __init__(self, tilde: dict, calibrator, classes: list[str], q_main: float = 0.99):
        self.tilde = tilde
        self.cal = calibrator
        self.classes = list(classes)
        if q_main not in calibrator.quantiles:
            raise ValueError(f"q_main={q_main} not among calibrated quantiles {calibrator.quantiles}")
        self.q_idx = calibrator.quantiles.index(q_main)
        self.q_main = q_main

    def predict_distribution(self, pred_states: np.ndarray, motion: str
                            ) -> tuple[np.ndarray, np.ndarray, dict]:
        """pred_states: (K, 6) [x,y,z,vx,vy,vz]; returns (mu, Sigma_cal, info)."""
        K = pred_states.shape[0]
        cls_idx = {m: i for i, m in enumerate(self.classes)}
        mu = np.zeros((K, 3))
        sig = np.zeros((K, 3, 3))
        fb = np.zeros(K, dtype=bool)
        for k in range(K):
            if motion in cls_idx:
                b = self.tilde["local_tilde"][motion]["bias"][k]
                v = self.tilde["local_tilde"][motion]["var_tilde"][k]
                fb[k] = bool(self.tilde["fallback"][k, cls_idx[motion]]) if self.tilde.get("fallback") is not None else False
            else:  # unseen maneuver label -> global fallback
                b = self.tilde["global_bias"][k]
                v = self.tilde["global_var"][k]
                fb[k] = True
            mu[k] = pred_states[k, :3] - b
            a = self.cal.a_[k, self.q_idx]
            if not np.isfinite(a):   # calibration cell missing -> chi2 scale (q_main)
                from .probability_calibrator import CHI2_3
                a = 1.0  # tilde is already the 1-sigma ellipsoid scale
            sig[k] = np.diag(v) * (a ** 2)
        info = {"motion": motion, "fallback": fb.tolist(), "q_main": self.q_main,
                "a_main": self.cal.a_[:, self.q_idx].tolist()}
        return mu, sig, info
