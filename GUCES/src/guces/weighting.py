from __future__ import annotations


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


class PhysicsWeightScheduler:
    """Decide the physics-loss weight ``lambda_phy`` for each epoch.

    A single fixed constant is unsuitable here: the data term is computed on
    normalized states (order 1e-2) while the physics term uses physical
    residuals (order 1e2 at init), so a fixed weight lets the physics term
    dominate early training and collapse the model to a kinematic extrapolation.

    Modes (set via ``loss.weight_mode``):

    ``fixed``
        Always return ``lambda_phy``. Kept for ablation against the old setup.
    ``warmup``
        Return 0 for ``warmup_epochs``, then ramp linearly to ``lambda_phy``
        over ``ramp_epochs``. Lets the network fit the data distribution first.
    ``adaptive``
        Return 0 for ``warmup_epochs``, then track
        ``adaptive_ratio * data_loss / physics_loss`` with EMA smoothing.
        This keeps the physics gradient at a fixed fraction of the data
        gradient regardless of unit scale, so it can never swamp the data term.

        Guardrail: the raw estimate is additionally capped by
        ``adaptive_lambda_cap``. Without the cap the ratio ratchets upward
        while the physics loss keeps falling (positive feedback: lower physics
        loss -> larger lambda -> physics loss pushed even lower), and on real
        data lambda pinned at ``lambda_max`` and position error tripled.
    """

    def __init__(self, cfg: dict) -> None:
        loss_cfg = cfg.get("loss", {})
        self.mode = str(loss_cfg.get("weight_mode", "fixed")).lower()
        self.base = float(loss_cfg.get("lambda_phy", 0.0))
        self.warmup_epochs = int(loss_cfg.get("warmup_epochs", 0))
        self.ramp_epochs = max(1, int(loss_cfg.get("ramp_epochs", 1)))
        self.ratio = float(loss_cfg.get("adaptive_ratio", self.base))
        self.lambda_min = float(loss_cfg.get("lambda_min", 0.0))
        self.lambda_max = float(loss_cfg.get("lambda_max", max(self.base * 10.0, 1.0)))
        self.lambda_cap = float(loss_cfg.get("adaptive_lambda_cap", 0.1))
        self.ema = _clamp(float(loss_cfg.get("adaptive_ema", 0.9)), 0.0, 0.999)
        self._adaptive: float | None = None

    def for_epoch(self, epoch: int) -> float:
        """Return the weight to use for ``epoch`` (1-based)."""
        if self.mode == "fixed":
            return self.base
        if epoch <= self.warmup_epochs:
            return 0.0
        if self.mode == "warmup":
            progress = (epoch - self.warmup_epochs) / float(self.ramp_epochs)
            return self.base * _clamp(progress, 0.0, 1.0)
        if self.mode == "adaptive":
            # The first epoch after warm-up runs without a physics term; the
            # weight is then estimated from the losses that epoch actually
            # produced. Seeding it with an arbitrary value risks one epoch with
            # a huge residual and a collapsed trajectory.
            if self._adaptive is None:
                return 0.0
            return self._adaptive
        raise ValueError(f"Unknown loss.weight_mode: {self.mode!r}")

    def update(self, data_loss: float, physics_loss: float) -> None:
        """Update the adaptive weight from the epoch that just finished."""
        if self.mode != "adaptive":
            return
        data_loss = float(data_loss)
        physics_loss = float(physics_loss)
        if not (physics_loss > 1e-12) or not (data_loss > 0.0):
            return
        raw = _clamp(
            self.ratio * data_loss / physics_loss,
            self.lambda_min,
            min(self.lambda_max, self.lambda_cap),
        )
        if self._adaptive is None:
            self._adaptive = raw
        else:
            self._adaptive = self.ema * self._adaptive + (1.0 - self.ema) * raw
