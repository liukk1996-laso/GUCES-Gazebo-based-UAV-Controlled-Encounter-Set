"""Maneuver-conditioned uncertainty estimation (independent post-processing).

Post-processing pipeline:
    residual export -> global/local diagonal covariance -> shrinkage
    -> probability-scale calibration -> online distribution inference.

The predictor (PINN-LSTM + CV anchor + residual gate) is untouched; this
package only consumes its forecasts.
"""

from .motion_classifier import MotionClassifier
from .covariance_estimator import fit_global_local
from .covariance_shrinkage import ShrinkageModel
from .probability_calibrator import ProbabilityCalibrator, CHI2_3
from .uncertainty_inference import UncertaintyModel

__all__ = [
    "MotionClassifier",
    "fit_global_local",
    "ShrinkageModel",
    "ProbabilityCalibrator",
    "CHI2_3",
    "UncertaintyModel",
]
