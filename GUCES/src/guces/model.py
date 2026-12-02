from __future__ import annotations

import math

import torch
from torch import nn

SUPPORTED_ARCHES = ("lstm", "transformer")

# ``model.arch`` accepts a few spellings so that older configs and quick
# experiments do not fail on a typo. The canonical values are the two entries
# in ``SUPPORTED_ARCHES``.
ARCH_ALIASES = {
    "": "lstm",
    "lstm": "lstm",
    "rnn": "lstm",
    "recurrent": "lstm",
    "transformer": "transformer",
    "trans": "transformer",
    "attn": "transformer",
    "attention": "transformer",
}


def resolve_arch(cfg: dict) -> str:
    """Return the canonical backbone name for ``cfg``.

    A config that predates the ``arch`` switch has no such key; those configs
    were all LSTM runs, so the default keeps old checkpoints loadable.
    """

    model_cfg = cfg.get("model", {}) if cfg else {}
    raw = model_cfg.get("arch", "lstm")
    key = str(raw).strip().lower()
    if key not in ARCH_ALIASES:
        raise ValueError(
            f"Unknown model.arch={raw!r}. Supported values: {SUPPORTED_ARCHES} "
            f"(aliases: {sorted(k for k in ARCH_ALIASES if k)})."
        )
    return ARCH_ALIASES[key]


def append_context(
    history: torch.Tensor,
    context: torch.Tensor | None,
    context_dim: int,
) -> torch.Tensor:
    """Broadcast a static context vector over the time axis and concatenate it."""

    if context_dim <= 0:
        return history
    if context is None:
        context = history.new_zeros(history.shape[0], context_dim)
    if context.dim() == 1:
        context = context.unsqueeze(-1)
    context_seq = context.unsqueeze(1).expand(-1, history.shape[1], -1)
    return torch.cat([history, context_seq], dim=-1)


def choose_num_heads(hidden_dim: int) -> int:
    for candidate in (8, 4, 2, 1):
        if hidden_dim % candidate == 0:
            return candidate
    return 1


def kinematic_residual_features(states: torch.Tensor, dt: float) -> torch.Tensor:
    """``(p[k+1] - p[k]) / dt - v[k]`` for every step of a predicted horizon.

    The first step has no predecessor inside the window, so its residual is
    left at zero instead of being filled with a bogus value.
    """

    residual = states.new_zeros(states.shape[0], states.shape[1], 3)
    if states.shape[1] < 2 or states.shape[-1] < 6:
        return residual
    pos = states[..., 0:3]
    vel = states[..., 3:6]
    residual[:, 1:, :] = (pos[:, 1:, :] - pos[:, :-1, :]) / dt - vel[:, :-1, :]
    return residual


def direction_residual_features(states: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Angle-free unit-vector mismatch between displacement and velocity."""

    residual = states.new_zeros(states.shape[0], states.shape[1], 3)
    if states.shape[1] < 2 or states.shape[-1] < 6:
        return residual
    pos = states[..., 0:3]
    vel = states[..., 3:6]
    displacement = pos[:, 1:, :] - pos[:, :-1, :]
    disp_norm = torch.linalg.norm(displacement, dim=-1, keepdim=True).clamp_min(eps)
    vel_norm = torch.linalg.norm(vel[:, :-1, :], dim=-1, keepdim=True).clamp_min(eps)
    residual[:, 1:, :] = displacement / disp_norm - vel[:, :-1, :] / vel_norm
    return residual


def build_anchor(
    history: torch.Tensor,
    state_dim: int,
    pred_len: int,
    mode: str = "last_state",
    dt: float | None = None,
) -> torch.Tensor:
    """Trajectory the residuals are added to.

    ``last_state``
        Hold the last observed state constant (legacy behaviour).
    ``constant_velocity``
        Extrapolate position with the per-step displacement measured from the
        two most recent history samples, ``p_T + (p_T - p_{T-1}) * k``;
        velocity and yaw hold their last value.

        The finite difference is deliberate: ``history`` reaches the model in
        normalized space where position and velocity channels are scaled by
        *independent* sigmas (measured: sigma_pos=3677 m vs sigma_vel=15.7 m/s,
        a ~234x mismatch). Using the reported velocity directly as a per-step
        position increment overshoots the anchor by sigma_pos/sigma_vel and the
        trajectory flies off by kilometres (observed val ADE 225 m). The
        position difference is already in normalized-position units per step,
        so it is scale-exact by construction and equals ``v * dt`` per channel
        whenever dt is constant.

    On integral-sampled simulation data (measured kinematic residual median
    0.0006 m) the ground truth is essentially constant-velocity per step, so
    ``constant_velocity`` puts the CV baseline *inside* the model: a zero
    residual reproduces CV exactly and the network only has to learn maneuver
    deviations. No parameters are added, so old checkpoints stay loadable
    (though their learned residuals only make sense with their own anchor).
    """

    last = history[:, -1, :state_dim]
    if mode == "constant_velocity":
        step = history[:, -1, :3] - history[:, -2, :3]
        anchor = last.unsqueeze(1).expand(-1, pred_len, -1).clone()
        ks = torch.arange(1, pred_len + 1, device=history.device, dtype=history.dtype)
        anchor[..., 0:3] = last[:, 0:3].unsqueeze(1) + ks.view(1, -1, 1) * step.unsqueeze(1)
        return anchor
    return last.unsqueeze(1)


class PILSTM(nn.Module):
    def __init__(
        self,
        state_dim: int,
        context_dim: int,
        pred_len: int,
        hidden_dim: int,
        num_layers: int,
        mlp_hidden_dim: int,
        dropout: float,
        thrust_min: float,
        thrust_max: float,
        anchor_mode: str = "last_state",
        dt: float | None = None,
        use_residual_gate: bool = False,
        gate_hidden_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.context_dim = context_dim
        self.pred_len = pred_len
        self.thrust_min = thrust_min
        self.thrust_max = thrust_max
        self.anchor_mode = str(anchor_mode)
        self.dt = float(dt) if dt else None
        self.use_residual_gate = bool(use_residual_gate)
        self.gate_head = None
        if self.use_residual_gate:
            # Per-(step, channel) gate in (0, 1). With the CV anchor a zero gate
            # reproduces constant velocity exactly, so the network can shut the
            # residual off on windows where it has nothing useful to add
            # (straight, steady flight) instead of adding noise. Bias starts at
            # 2.0 -> gate ~0.88, i.e. training begins close to the ungated model.
            ghid = int(gate_hidden_dim or max(32, hidden_dim // 2))
            self.gate_head = nn.Sequential(
                nn.Linear(hidden_dim, ghid),
                nn.SiLU(),
                nn.Linear(ghid, pred_len * state_dim),
            )
            nn.init.constant_(self.gate_head[-1].bias, 2.0)

        lstm_dropout = dropout if num_layers > 1 else 0.0
        self.encoder = nn.LSTM(
            input_size=state_dim + context_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=lstm_dropout,
            batch_first=True,
        )
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, mlp_hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_dim, mlp_hidden_dim),
            nn.SiLU(),
            nn.Linear(mlp_hidden_dim, pred_len * (state_dim + 1)),
        )

    def forward(self, history: torch.Tensor, context: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        anchor = build_anchor(history, self.state_dim, self.pred_len, self.anchor_mode, self.dt)
        model_input = append_context(history, context, self.context_dim)

        _, (hidden, _) = self.encoder(model_input)
        latent = hidden[-1]
        raw = self.decoder(latent)
        raw = raw.view(history.shape[0], self.pred_len, self.state_dim + 1)

        states = raw[..., : self.state_dim]
        thrust_raw = raw[..., self.state_dim :]
        thrust = self.thrust_min + (self.thrust_max - self.thrust_min) * torch.sigmoid(thrust_raw)

        # Residual prediction stabilizes training by anchoring future states near the anchor trajectory.
        if self.gate_head is not None:
            gate = torch.sigmoid(self.gate_head(latent)).view(
                history.shape[0], self.pred_len, self.state_dim
            )
            states = anchor + gate * states
            return {"states": states, "thrust": thrust, "gate": gate}
        states = states + anchor
        return {"states": states, "thrust": thrust}


class GoalConditionedPILSTM(PILSTM):
    """Two-stage goal-conditioned variant of ``PILSTM``.

    Stage 1: a goal head predicts the horizon endpoint ``p_T`` (relative to
    the anchor, in normalized units) from the encoder latent. This head is
    supervised separately with its own maneuver scale.
    Stage 2: the trajectory decoder receives the latent concatenated with a
    goal embedding, so every predicted step knows where the aircraft is going
    and only has to learn how it gets there.

    The output interface is unchanged (``states`` anchored residuals +
    ``thrust``), so all evaluation and downstream risk scripts keep working.
    The model additionally returns ``goal_offset`` and ``anchor`` for the
    auxiliary endpoint loss.
    """

    def __init__(
        self,
        state_dim: int,
        context_dim: int,
        pred_len: int,
        hidden_dim: int,
        num_layers: int,
        mlp_hidden_dim: int,
        dropout: float,
        thrust_min: float,
        thrust_max: float,
        goal_hidden_dim: int | None = None,
    ) -> None:
        super().__init__(
            state_dim=state_dim,
            context_dim=context_dim,
            pred_len=pred_len,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            mlp_hidden_dim=mlp_hidden_dim,
            dropout=dropout,
            thrust_min=thrust_min,
            thrust_max=thrust_max,
        )
        self.goal_head = nn.Linear(hidden_dim, 3)
        # Zero-init so training starts from the plain PILSTM behaviour.
        nn.init.zeros_(self.goal_head.weight)
        nn.init.zeros_(self.goal_head.bias)
        goal_dim = int(goal_hidden_dim or max(hidden_dim // 2, 16))
        self.goal_dim = goal_dim
        self.goal_embed = nn.Sequential(
            nn.Linear(3, goal_dim),
            nn.SiLU(),
            nn.Linear(goal_dim, goal_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim + goal_dim, mlp_hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_dim, mlp_hidden_dim),
            nn.SiLU(),
            nn.Linear(mlp_hidden_dim, pred_len * (state_dim + 1)),
        )

    def forward(self, history: torch.Tensor, context: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        anchor = build_anchor(history, self.state_dim, self.pred_len, self.anchor_mode, self.dt)
        model_input = append_context(history, context, self.context_dim)

        _, (hidden, _) = self.encoder(model_input)
        latent = hidden[-1]

        goal_offset = self.goal_head(latent)
        goal_feat = self.goal_embed(goal_offset)
        raw = self.decoder(torch.cat([latent, goal_feat], dim=-1))
        raw = raw.view(history.shape[0], self.pred_len, self.state_dim + 1)

        states = raw[..., : self.state_dim]
        thrust_raw = raw[..., self.state_dim :]
        thrust = self.thrust_min + (self.thrust_max - self.thrust_min) * torch.sigmoid(thrust_raw)

        states = states + anchor
        return {
            "states": states,
            "thrust": thrust,
            "goal_offset": goal_offset,
            "anchor": anchor[:, 0, :3],
        }


class PIFeedbackLSTM(PILSTM):
    """PINN-LSTM with an explicit physics-residual feedback correction.

    The base LSTM first predicts a future trajectory. We then compute a
    kinematic residual, ``(p[k+1] - p[k]) / dt - v[k]``, and feed this residual
    back through a small GRU correction network. This turns the physics term
    from a loss-only penalty into a learnable correction signal.
    """

    def __init__(
        self,
        state_dim: int,
        context_dim: int,
        pred_len: int,
        hidden_dim: int,
        num_layers: int,
        mlp_hidden_dim: int,
        dropout: float,
        thrust_min: float,
        thrust_max: float,
        dt: float,
        feedback_hidden_dim: int,
        feedback_gain: float,
        use_velocity_direction_feedback: bool = False,
        anchor_mode: str = "last_state",
    ) -> None:
        super().__init__(
            state_dim=state_dim,
            context_dim=context_dim,
            pred_len=pred_len,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            mlp_hidden_dim=mlp_hidden_dim,
            dropout=dropout,
            thrust_min=thrust_min,
            thrust_max=thrust_max,
            anchor_mode=anchor_mode,
            dt=dt,
        )
        self.dt = float(dt)
        self.feedback_gain = float(feedback_gain)
        self.use_velocity_direction_feedback = bool(use_velocity_direction_feedback)
        feedback_input_dim = state_dim + 3 + (3 if self.use_velocity_direction_feedback else 0)
        self.feedback_encoder = nn.GRU(
            input_size=feedback_input_dim,
            hidden_size=feedback_hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.feedback_decoder = nn.Sequential(
            nn.Linear(feedback_hidden_dim, mlp_hidden_dim),
            nn.SiLU(),
            nn.Linear(mlp_hidden_dim, state_dim),
        )
        final_linear = self.feedback_decoder[-1]
        if isinstance(final_linear, nn.Linear):
            nn.init.zeros_(final_linear.weight)
            nn.init.zeros_(final_linear.bias)

    def _kinematic_residual_features(self, states: torch.Tensor) -> torch.Tensor:
        return kinematic_residual_features(states, self.dt)

    def _direction_residual_features(self, states: torch.Tensor) -> torch.Tensor:
        return direction_residual_features(states)

    def forward(self, history: torch.Tensor, context: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        base_out = super().forward(history, context)
        base_states = base_out["states"]
        residual = self._kinematic_residual_features(base_states)
        feedback_inputs = [base_states, residual]
        direction_residual = None
        if self.use_velocity_direction_feedback:
            direction_residual = self._direction_residual_features(base_states)
            feedback_inputs.append(direction_residual)
        feedback_input = torch.cat(feedback_inputs, dim=-1)
        feedback_features, _ = self.feedback_encoder(feedback_input)
        correction = torch.tanh(self.feedback_decoder(feedback_features)) * self.feedback_gain
        states = base_states + correction
        result = {
            "states": states,
            "thrust": base_out["thrust"],
            "base_states": base_states,
            "physics_residual_feedback": correction,
        }
        if direction_residual is not None:
            result["velocity_direction_residual"] = direction_residual
        return result


class PositionalEncoding(nn.Module):
    def __init__(self, dim: int, max_len: int = 512) -> None:
        super().__init__()
        positions = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim))
        pe = torch.zeros(max_len, dim, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(positions * div)
        pe[:, 1::2] = torch.cos(positions * div[: dim // 2])
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.shape[1], :]


class TrajectoryQueryDecoder(nn.Module):
    """Learned query tokens that cross-attend to the encoder memory.

    A last-token decoder has to compress the whole future into one vector, which
    is why the old Transformer baseline collapsed to a straight line. Here each
    future step gets its own query token, so the decoder can attend to different
    parts of the history for different horizons.
    """

    def __init__(
        self,
        pred_len: int,
        hidden_dim: int,
        num_layers: int,
        num_heads: int,
        dim_feedforward: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.pred_len = pred_len
        self.hidden_dim = hidden_dim
        self.query = nn.Parameter(torch.randn(1, pred_len, hidden_dim) * 0.02)
        self.pos = PositionalEncoding(hidden_dim, max_len=max(512, pred_len + 8))
        layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, memory: torch.Tensor) -> torch.Tensor:
        queries = self.query.expand(memory.shape[0], -1, -1)
        decoded = self.decoder(self.pos(queries), memory)
        return self.norm(decoded)


class TransformerTrajectoryPredictor(nn.Module):
    """Transformer backbone with a query-based decoder and a residual anchor.

    Interface-compatible with ``PILSTM``: same inputs, same ``states``/``thrust``
    outputs, same residual prediction anchored on the last observed state.
    """

    def __init__(
        self,
        state_dim: int,
        context_dim: int,
        pred_len: int,
        hidden_dim: int,
        num_layers: int,
        mlp_hidden_dim: int,
        dropout: float,
        thrust_min: float,
        thrust_max: float,
        num_heads: int | None = None,
        history_len: int | None = None,
        anchor_mode: str = "last_state",
        dt: float | None = None,
        use_residual_gate: bool = False,
        gate_hidden_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.context_dim = context_dim
        self.pred_len = pred_len
        self.thrust_min = thrust_min
        self.thrust_max = thrust_max
        self.num_heads = int(num_heads) if num_heads else choose_num_heads(hidden_dim)
        if hidden_dim % self.num_heads != 0:
            raise ValueError(
                f"model.num_heads={self.num_heads} does not divide hidden_dim={hidden_dim}."
            )
        self.history_len = history_len
        self.anchor_mode = str(anchor_mode)
        self.dt = float(dt) if dt else None
        self.use_residual_gate = bool(use_residual_gate)
        self.gate_head = None
        if self.use_residual_gate:
            # Same gate as PILSTM, one value per (step, channel) from the
            # decoded query embedding.
            self.gate_head = nn.Linear(hidden_dim, state_dim)
            nn.init.constant_(self.gate_head.bias, 2.0)

        dim_feedforward = max(mlp_hidden_dim, hidden_dim * 2)
        self.input_proj = nn.Linear(state_dim + context_dim, hidden_dim)
        self.pos = PositionalEncoding(
            hidden_dim,
            max_len=max(512, int(history_len or 0) + pred_len + 8),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=self.num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.decoder = TrajectoryQueryDecoder(
            pred_len=pred_len,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_heads=self.num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
        )
        self.state_head = nn.Linear(hidden_dim, state_dim)
        self.thrust_head = nn.Linear(hidden_dim, 1)

    def forward(self, history: torch.Tensor, context: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        anchor = build_anchor(history, self.state_dim, self.pred_len, self.anchor_mode, self.dt)
        model_input = append_context(history, context, self.context_dim)

        memory = self.encoder(self.pos(self.input_proj(model_input)))
        decoded = self.decoder(memory)

        states = self.state_head(decoded) + anchor
        thrust_raw = self.thrust_head(decoded)
        thrust = self.thrust_min + (self.thrust_max - self.thrust_min) * torch.sigmoid(thrust_raw)
        if self.gate_head is not None:
            gate = torch.sigmoid(self.gate_head(decoded))
            states = anchor + gate * (states - anchor)
            return {"states": states, "thrust": thrust, "gate": gate}
        return {"states": states, "thrust": thrust}


class PINNTransformerFeedback(TransformerTrajectoryPredictor):
    """Transformer backbone plus the same GRU physics-residual corrector as PIFeedbackLSTM."""

    def __init__(
        self,
        state_dim: int,
        context_dim: int,
        pred_len: int,
        hidden_dim: int,
        num_layers: int,
        mlp_hidden_dim: int,
        dropout: float,
        thrust_min: float,
        thrust_max: float,
        dt: float,
        feedback_hidden_dim: int,
        feedback_gain: float,
        use_velocity_direction_feedback: bool = False,
        num_heads: int | None = None,
        history_len: int | None = None,
        anchor_mode: str = "last_state",
    ) -> None:
        super().__init__(
            state_dim=state_dim,
            context_dim=context_dim,
            pred_len=pred_len,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            mlp_hidden_dim=mlp_hidden_dim,
            dropout=dropout,
            thrust_min=thrust_min,
            thrust_max=thrust_max,
            num_heads=num_heads,
            history_len=history_len,
            anchor_mode=anchor_mode,
            dt=dt,
        )
        self.dt = float(dt)
        self.feedback_gain = float(feedback_gain)
        self.use_velocity_direction_feedback = bool(use_velocity_direction_feedback)
        feedback_input_dim = state_dim + 3 + (3 if self.use_velocity_direction_feedback else 0)
        self.feedback_encoder = nn.GRU(
            input_size=feedback_input_dim,
            hidden_size=feedback_hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.feedback_decoder = nn.Sequential(
            nn.Linear(feedback_hidden_dim, mlp_hidden_dim),
            nn.SiLU(),
            nn.Linear(mlp_hidden_dim, state_dim),
        )
        final_linear = self.feedback_decoder[-1]
        if isinstance(final_linear, nn.Linear):
            nn.init.zeros_(final_linear.weight)
            nn.init.zeros_(final_linear.bias)

    def _kinematic_residual_features(self, states: torch.Tensor) -> torch.Tensor:
        return kinematic_residual_features(states, self.dt)

    def _direction_residual_features(self, states: torch.Tensor) -> torch.Tensor:
        return direction_residual_features(states)

    def forward(self, history: torch.Tensor, context: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        base_out = super().forward(history, context)
        base_states = base_out["states"]
        residual = self._kinematic_residual_features(base_states)
        feedback_inputs = [base_states, residual]
        direction_residual = None
        if self.use_velocity_direction_feedback:
            direction_residual = self._direction_residual_features(base_states)
            feedback_inputs.append(direction_residual)
        feedback_input = torch.cat(feedback_inputs, dim=-1)
        feedback_features, _ = self.feedback_encoder(feedback_input)
        correction = torch.tanh(self.feedback_decoder(feedback_features)) * self.feedback_gain
        states = base_states + correction
        result = {
            "states": states,
            "thrust": base_out["thrust"],
            "base_states": base_states,
            "physics_residual_feedback": correction,
        }
        if direction_residual is not None:
            result["velocity_direction_residual"] = direction_residual
        return result


def build_model(cfg: dict) -> nn.Module:
    """Build the backbone selected by ``model.arch``.

    ``lstm``        -> PILSTM, or PIFeedbackLSTM when feedback is enabled
    ``transformer`` -> TransformerTrajectoryPredictor, or PINNTransformerFeedback
    """

    model_cfg = cfg.get("model", {})
    arch = resolve_arch(cfg)
    use_feedback = bool(model_cfg.get("use_physics_residual_feedback", False))
    # The gate is only wired into the two plain backbones; the feedback
    # variants apply their own residual corrector and would double-count.
    gate_args = {}
    if bool(model_cfg.get("use_residual_gate", False)):
        if use_feedback:
            print("warning: model.use_residual_gate is ignored with physics residual feedback")
        else:
            gate_args = dict(
                use_residual_gate=True,
                gate_hidden_dim=model_cfg.get("gate_hidden_dim"),
            )

    common_args = dict(
        state_dim=cfg["model"]["state_dim"],
        context_dim=model_cfg.get("context_dim", 0),
        pred_len=cfg["data"]["pred_len"],
        hidden_dim=cfg["model"]["hidden_dim"],
        num_layers=cfg["model"]["num_layers"],
        mlp_hidden_dim=cfg["model"]["mlp_hidden_dim"],
        dropout=cfg["model"]["dropout"],
        thrust_min=cfg["physics"]["thrust_min"],
        thrust_max=cfg["physics"]["thrust_max"],
        anchor_mode=str(model_cfg.get("anchor", "last_state")).lower(),
        dt=cfg["data"].get("effective_dt", cfg["data"].get("dt")),
    )

    if arch == "transformer":
        common_args.update(
            num_heads=model_cfg.get("num_heads"),
            history_len=cfg["data"].get("history_len"),
        )
        if not use_feedback:
            return TransformerTrajectoryPredictor(**common_args, **gate_args)
        common_args.update(
            dt=cfg["data"].get("effective_dt", cfg["data"]["dt"]),
            feedback_hidden_dim=model_cfg.get("feedback_hidden_dim", cfg["model"]["hidden_dim"]),
            feedback_gain=model_cfg.get("feedback_gain", 0.1),
            use_velocity_direction_feedback=model_cfg.get("use_velocity_direction_feedback", False),
        )
        return PINNTransformerFeedback(**common_args)

    if use_feedback:
        common_args.update(
            dt=cfg["data"].get("effective_dt", cfg["data"]["dt"]),
            feedback_hidden_dim=model_cfg.get("feedback_hidden_dim", cfg["model"]["hidden_dim"]),
            feedback_gain=model_cfg.get("feedback_gain", 0.1),
            use_velocity_direction_feedback=model_cfg.get("use_velocity_direction_feedback", False),
        )
        return PIFeedbackLSTM(**common_args)
    if model_cfg.get("use_goal_conditioning", False):
        return GoalConditionedPILSTM(
            **common_args,
            goal_hidden_dim=model_cfg.get("goal_hidden_dim"),
        )
    return PILSTM(**common_args, **gate_args)


def describe_model(model: nn.Module) -> dict[str, object]:
    """Small summary used in training logs and checkpoint metadata."""

    arch = "transformer" if isinstance(model, TransformerTrajectoryPredictor) else "lstm"
    feedback = isinstance(model, (PIFeedbackLSTM, PINNTransformerFeedback))
    goal = isinstance(model, GoalConditionedPILSTM)
    num_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "arch": arch,
        "feedback": feedback,
        "goal_conditioned": goal,
        "class": type(model).__name__,
        "num_parameters": num_parameters,
    }
