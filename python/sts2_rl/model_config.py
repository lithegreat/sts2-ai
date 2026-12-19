"""Model configuration, presets, value transforms, HL-Gauss loss, and PolicyValue output."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .action_mask import ACTION_COUNT
from .features import (
    FEATURE_DIM,
    MAX_TOKENS,
    N_OWNER_SLOTS,
    N_SLOT_IDS,
    N_SUBTYPE_IDS,
    N_TOKEN_TYPES,
    VOCAB_CAPACITY,
)

MAX_PLAN_SLOTS = 16
DECK_MECH_DIM = 36  # 6 card types [18:24] + 7 keywords [42:49] + 23 mechanics [49:72]
SMALL_INT_BUCKETS = 16  # 0: <=-1, 1..14: 0..13, 15: >=14


@dataclass(frozen=True)
class ModelConfig:
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 4
    ffn_dim: int = 1536
    pointer_dim: int = 128
    d_cond: int = 64
    feature_dim: int = FEATURE_DIM
    vocab_size: int = VOCAB_CAPACITY
    n_token_types: int = N_TOKEN_TYPES
    n_owner_slots: int = N_OWNER_SLOTS
    n_slot_ids: int = N_SLOT_IDS
    n_subtype_ids: int = N_SUBTYPE_IDS
    max_seq_len: int = MAX_TOKENS
    action_dim: int = ACTION_COUNT
    dropout: float = 0.02
    value_bins: int = 51
    value_min: float = -6.0
    value_max: float = 6.0
    value_symlog: bool = True
    use_film: bool = True
    use_owner_pooling: bool = True
    use_additive_pointer: bool = True
    use_static_prior: bool = True
    use_deck_relic_mech: bool = True
    id_dropout: float = 0.0
    plan_slots: int = MAX_PLAN_SLOTS
    char_experts: int = 0
    char_expert_ff: int = 0

    def validate(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if self.pointer_dim <= 0 or self.d_cond <= 0:
            raise ValueError("pointer_dim and d_cond must be positive")
        if self.max_seq_len > MAX_TOKENS:
            raise ValueError("max_seq_len exceeds token capacity")
        if self.action_dim != ACTION_COUNT:
            raise ValueError(f"action_dim must match ACTION_COUNT ({ACTION_COUNT})")
        if not (0.0 <= self.dropout < 1.0) or not (0.0 <= self.id_dropout < 1.0):
            raise ValueError("dropout and id_dropout must be in [0, 1)")
        if self.value_bins < 1 or (self.value_bins > 1 and not (self.value_max > self.value_min)):
            raise ValueError("invalid value_bins or [value_min, value_max] range")
        if self.plan_slots < 0 or self.char_experts < 0 or self.char_expert_ff < 0:
            raise ValueError("plan_slots, char_experts, and char_expert_ff must be non-negative")
        if (self.char_experts > 0) != (self.char_expert_ff > 0):
            raise ValueError("char_experts and char_expert_ff must both be > 0 or both 0")


MODEL_PRESETS: dict[str, ModelConfig] = {
    "4m": ModelConfig(d_model=224, n_layers=4, n_heads=4, ffn_dim=1024, pointer_dim=128),
    "5m": ModelConfig(d_model=256, n_layers=4, n_heads=4, ffn_dim=1536, pointer_dim=128),
    "12m": ModelConfig(d_model=320, n_layers=6, n_heads=8, ffn_dim=1280, pointer_dim=128),
    "19m": ModelConfig(d_model=384, n_layers=8, n_heads=8, ffn_dim=1536, pointer_dim=128),
    "19m-moe": ModelConfig(
        d_model=384, n_layers=8, n_heads=8, ffn_dim=1280, pointer_dim=128,
        char_experts=8, char_expert_ff=512,
    ),
}


def symlog(x: torch.Tensor) -> torch.Tensor:
    """Symmetric log compression: sign(x) * ln(1 + |x|) (DreamerV3)."""
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x: torch.Tensor) -> torch.Tensor:
    """Inverse of symlog: sign(x) * (exp(|x|) - 1)."""
    return torch.sign(x) * torch.expm1(torch.abs(x).clamp_max(20.0))


def hl_gauss_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    v_min: float = -4.0,
    v_max: float = 4.0,
    num_bins: int = 51,
    sigma_ratio: float = 0.75,
    symlog_targets: bool = False,
    reduction: str = "mean",
) -> torch.Tensor:
    """HL-Gauss categorical cross-entropy loss (Farebrother et al., 2024)."""
    logits_f32 = logits.float()
    raw_targets = symlog(targets.float()) if symlog_targets else targets.float()
    targets_f32 = raw_targets.clamp(v_min, v_max)
    bin_width = (v_max - v_min) / float(num_bins - 1)
    sigma = sigma_ratio * bin_width
    edges = torch.linspace(
        v_min - 0.5 * bin_width,
        v_max + 0.5 * bin_width,
        num_bins + 1,
        device=logits_f32.device,
        dtype=torch.float32,
    )
    cdf = 0.5 * (1.0 + torch.erf((edges.unsqueeze(0) - targets_f32.unsqueeze(-1)) / (math.sqrt(2.0) * sigma)))
    probs = (cdf[:, 1:] - cdf[:, :-1]).clamp_min(1e-8)
    probs = probs / probs.sum(dim=-1, keepdim=True)
    per_sample = -(probs * F.log_softmax(logits_f32, dim=-1)).sum(dim=-1)
    return per_sample if reduction == "none" else per_sample.mean()


def project_scalar_value_head_to_hl_gauss(
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    *,
    v_min: float = -0.5,
    v_max: float = 2.5,
    num_bins: int = 51,
    init_sigma: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project a scalar Linear(d, 1) value head into an equivalent linear HL-Gauss Linear(d, K) head.

    Uses the exponential-family Gaussian log-density parameterization (matching SpireNet hlgauss_migration):
        W_dist[k, :] = ((c_k - v0) / s^2) * w_out
        b_dist[k]    = ((c_k - v0) / s^2) * (b_out - v0) - (c_k - v0)^2 / (2 * s^2)
    so softmax(W_dist @ ctx + b_dist) reproduces the scalar expectation v(ctx) within < 0.01 across [v_min + 2s, v_max - 2s].
    """
    if num_bins <= 1 or not (v_max > v_min):
        raise ValueError("num_bins must be > 1 and v_max > v_min")
    if w_out.ndim != 2 or w_out.shape[0] != 1 or b_out.numel() != 1:
        raise ValueError(f"expected scalar value head shapes (1, d) and (1,), got {tuple(w_out.shape)} and {tuple(b_out.shape)}")
    bin_width = (v_max - v_min) / float(num_bins - 1)
    sigma = max(0.75 * bin_width, min(0.10, (v_max - v_min) / 30.0)) if init_sigma is None else float(init_sigma)
    if sigma <= 0.0:
        raise ValueError(f"init_sigma must be positive, got {sigma}")

    w64 = w_out.detach().to(dtype=torch.float64)
    b64 = float(b_out.detach().to(dtype=torch.float64).item())
    centers = torch.linspace(v_min, v_max, num_bins, dtype=torch.float64, device=w64.device)
    v0 = float(min(max(b64, v_min), v_max))
    u = centers - v0
    inv_var = 1.0 / (sigma * sigma)
    w_dist = (u * inv_var).unsqueeze(1) * w64
    b_dist = (u * inv_var) * (b64 - v0) - 0.5 * (u * u) * inv_var
    return w_dist.to(dtype=w_out.dtype), b_dist.to(dtype=b_out.dtype)


@dataclass(frozen=True)
class PolicyValue:
    logits: torch.Tensor
    value: torch.Tensor
    win_logit: torch.Tensor | None = None
    post_hp_logit: torch.Tensor | None = None
    rem_floors_logit: torch.Tensor | None = None
    value_logits: torch.Tensor | None = None

    def action_probabilities(self, temperature: float = 1.0) -> torch.Tensor:
        if temperature <= 0.0:
            raise ValueError("temperature must be positive")
        return F.softmax(self.logits.float() / temperature, dim=-1)

    def win_probability(self) -> torch.Tensor:
        if self.win_logit is None:
            raise ValueError("win_logit is not available")
        return torch.sigmoid(self.win_logit.float())

    def predicted_post_hp_ratio(self) -> torch.Tensor:
        if self.post_hp_logit is None:
            raise ValueError("post_hp_logit is not available")
        return torch.sigmoid(self.post_hp_logit.float())

    def predicted_remaining_floors(self) -> torch.Tensor:
        if self.rem_floors_logit is None:
            raise ValueError("rem_floors_logit is not available")
        return torch.sigmoid(self.rem_floors_logit.float()) * 60.0
