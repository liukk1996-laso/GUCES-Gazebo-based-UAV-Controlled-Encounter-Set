"""Issue-time maneuver classification from the observation history only.

The label MUST be computable online at the prediction issue time: it only ever
sees the 20-step history that is fed to the predictor.  Future ground-truth
maneuver labels are a *diagnostic* field and live in a separate column of the
residual table (see residual_collector), never inside this module.

Thresholds default to the values already validated in
``runs/Gazebo/conditional_rmse.py`` (hist_bucket) so the online labels are
consistent with the published bucket analyses.
"""

from __future__ import annotations

import numpy as np

MANEUVER_CLASSES = ("straight", "turn", "climb", "descent", "accel")

# state column order used throughout the Gazebo pipeline
# x, y, z, vx, vy, vz, yaw
IDX_VX, IDX_VY, IDX_VZ, IDX_YAW = 3, 4, 5, 6


class MotionClassifier:
    """Rule-based, online-available maneuver label from the history window."""

    def __init__(self, turn_deg: float = 30.0, vs_limit: float = 1.5,
                 accel_limit: float = 0.8, classes: tuple[str, ...] = MANEUVER_CLASSES):
        if turn_deg <= 0 or vs_limit <= 0 or accel_limit <= 0:
            raise ValueError("thresholds must be positive")
        self.turn_deg = float(turn_deg)
        self.vs_limit = float(vs_limit)
        self.accel_limit = float(accel_limit)
        self.classes = tuple(classes)
        if "straight" not in self.classes:
            raise ValueError("the class set must contain 'straight'")

    def classify(self, history: np.ndarray) -> str:
        """history: (T, >=7) array of [x,y,z,vx,vy,vz,yaw] rows, oldest first."""
        hist = np.asarray(history, dtype=np.float64)
        if hist.ndim != 2 or hist.shape[0] < 2:
            return "straight"
        yaw = hist[:, IDX_YAW]
        vs = hist[:, IDX_VZ]
        gs = np.linalg.norm(hist[:, IDX_VX:IDX_VX + 2], axis=1)
        turn = float(np.abs(np.diff(yaw)).sum() * 180.0 / np.pi)
        accel = float(np.abs(np.diff(gs)).max())
        if turn >= self.turn_deg and "turn" in self.classes:
            return "turn"
        vm = float(vs.mean())
        if vm >= self.vs_limit * 0.6 and "climb" in self.classes:
            return "climb"
        if vm <= -self.vs_limit * 0.6 and "descent" in self.classes:
            return "descent"
        if accel >= self.accel_limit and "accel" in self.classes:
            return "accel"
        return "straight"

    def classify_batch(self, histories: list[np.ndarray]) -> list[str]:
        return [self.classify(h) for h in histories]
