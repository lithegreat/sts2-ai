"""Entity-Token Transformer with discrete entity embeddings and Entity-Pointer heads (v2).

Uses pure standard PyTorch operations (Embedding, Linear, LayerNorm, GELU, SDPA,
gather, bmm) so the trained model can be exported cleanly to either ONNX or a
lightweight pure C# (.NET 9 SIMD) runtime for player one-click distribution.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from .action_mask import (
    ACTION_COUNT,
    HAND_SLOTS,
    POTION_SLOTS,
    SELECT_OPTION_SLOTS,
    TARGET_SLOTS,
)
from .features import (
    FEATURE_DIM,
    MAX_TOKENS,
    N_OWNER_SLOTS,
    N_SLOT_IDS,
    N_SUBTYPE_IDS,
    N_TOKEN_TYPES,
    VOCAB_CAPACITY,
)
from .observation import MAX_ALLIES, MAX_ENEMIES


@dataclass(frozen=True)
class ModelConfig:
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 4
    ffn_dim: int = 1536
    pointer_dim: int = 128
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
    value_min: float = -4.0
    value_max: float = 4.0

    def validate(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if self.pointer_dim <= 0:
            raise ValueError("pointer_dim must be positive")
        if self.max_seq_len > MAX_TOKENS:
            raise ValueError("max_seq_len exceeds token capacity")
        if self.action_dim != ACTION_COUNT:
            raise ValueError(f"action_dim must match ACTION_COUNT ({ACTION_COUNT})")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if self.value_bins < 1:
            raise ValueError("value_bins must be >= 1")
        if self.value_bins > 1 and not (self.value_max > self.value_min):
            raise ValueError("value_max must be strictly greater than value_min")


def hl_gauss_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    v_min: float = -4.0,
    v_max: float = 4.0,
    num_bins: int = 51,
    sigma_ratio: float = 0.75,
) -> torch.Tensor:
    """HL-Gauss categorical cross-entropy loss (Farebrother et al., 2024).

    Projects scalar targets onto Gaussian-smoothed histogram bins across [v_min, v_max]
    so the critic learns multimodal / long-tail return distributions cleanly.
    """
    logits_f32 = logits.float()
    targets_f32 = targets.float().clamp(v_min, v_max)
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
    log_probs = F.log_softmax(logits_f32, dim=-1)
    return -(probs * log_probs).sum(dim=-1).mean()


@dataclass(frozen=True)
class PolicyValue:
    logits: torch.Tensor
    value: torch.Tensor
    win_logit: torch.Tensor | None = None
    post_hp_logit: torch.Tensor | None = None
    rem_floors_logit: torch.Tensor | None = None
    value_logits: torch.Tensor | None = None

    def action_probabilities(self, temperature: float = 1.0) -> torch.Tensor:
        """Calibrated probability distribution over legal actions (for Advisor & Auto-Play)."""
        if temperature <= 0.0:
            raise ValueError("temperature must be positive")
        scaled = self.logits.float() / temperature
        return F.softmax(scaled, dim=-1)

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


class FeedForward(nn.Module):
    def __init__(self, d_model: int, ffn_dim: int) -> None:
        super().__init__()
        self.up = nn.Linear(d_model, ffn_dim)
        self.down = nn.Linear(ffn_dim, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.gelu(self.up(x)))


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.dropout = config.dropout
        self.norm1 = nn.LayerNorm(config.d_model)
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model)
        self.out_proj = nn.Linear(config.d_model, config.d_model)
        self.norm2 = nn.LayerNorm(config.d_model)
        self.ffn = FeedForward(config.d_model, config.ffn_dim)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        batch, length, d_model = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(batch, length, 3, self.n_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Boolean SDPA mask: True means the key participates in attention.
        attn_mask = valid_mask[:, None, None, :]
        attended = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        attended = attended.transpose(1, 2).contiguous().view(batch, length, d_model)
        x = x + self.out_proj(attended)
        x = x + self.ffn(self.norm2(x))
        return x


def _gather_entity_tokens(
    hidden: torch.Tensor,
    token_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather entity hidden states [B, S, D] from [B, L, D] using indices [B, S] (-1 = absent)."""
    batch, seq_len, d_model = hidden.shape
    valid = (token_indices >= 0) & (token_indices < seq_len)
    safe_idx = token_indices.clamp(min=0, max=seq_len - 1)
    expanded = safe_idx.unsqueeze(-1).expand(batch, token_indices.shape[1], d_model)
    gathered = torch.gather(hidden, dim=1, index=expanded)
    gathered = gathered * valid.unsqueeze(-1).to(hidden.dtype)
    return gathered, valid


class EntityTokenTransformer(nn.Module):
    """Shared fair-observation trunk with Entity-Pointer policy head and scalar value head."""

    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or ModelConfig()
        self.config.validate()
        c = self.config

        self.feature_proj = nn.Linear(c.feature_dim, c.d_model)
        self.entity_embedding = nn.Embedding(c.vocab_size, c.d_model, padding_idx=0)
        self.secondary_proj = nn.Linear(c.d_model, c.d_model, bias=False)
        self.tertiary_proj = nn.Linear(c.d_model, c.d_model, bias=False)
        self.type_embedding = nn.Embedding(c.n_token_types, c.d_model)
        self.owner_embedding = nn.Embedding(c.n_owner_slots, c.d_model)
        self.slot_embedding = nn.Embedding(c.n_slot_ids, c.d_model)
        self.subtype_embedding = nn.Embedding(c.n_subtype_ids, c.d_model)

        self.blocks = nn.ModuleList([TransformerBlock(c) for _ in range(c.n_layers)])
        self.final_norm = nn.LayerNorm(c.d_model)

        self.context_proj = nn.Sequential(
            nn.Linear(2 * c.d_model, c.d_model),
            nn.GELU(),
            nn.LayerNorm(c.d_model),
        )

        self.value_head = nn.Linear(c.d_model, c.value_bins)
        if c.value_bins > 1:
            self.register_buffer(
                "value_bin_centers",
                torch.linspace(c.value_min, c.value_max, c.value_bins, dtype=torch.float32),
            )
        else:
            self.register_buffer("value_bin_centers", None)
        self.win_prob_head = nn.Linear(c.d_model, 1)
        self.post_hp_head = nn.Linear(c.d_model, 1)
        self.rem_floors_head = nn.Linear(c.d_model, 1)
        self.end_turn_head = nn.Linear(c.d_model, 1)

        self.pointer_scale = 1.0 / math.sqrt(c.pointer_dim)
        self.no_target_key = nn.Linear(c.d_model, c.pointer_dim)
        self.enemy_target_key = nn.Linear(c.d_model, c.pointer_dim)
        self.ally_target_key = nn.Linear(c.d_model, c.pointer_dim)

        self.card_query = nn.Linear(c.d_model, c.pointer_dim)
        self.card_bias = nn.Linear(c.d_model, 1)

        self.potion_query = nn.Linear(c.d_model, c.pointer_dim)
        self.potion_bias = nn.Linear(c.d_model, 1)
        self.discard_potion_head = nn.Linear(c.d_model, 1)

        self.option_head = nn.Linear(c.d_model, 1)

    def forward(
        self,
        token_features: torch.Tensor,
        token_type: torch.Tensor,
        primary_id: torch.Tensor,
        secondary_id: torch.Tensor,
        tertiary_id: torch.Tensor,
        owner_id: torch.Tensor,
        slot_id: torch.Tensor,
        subtype_id: torch.Tensor,
        token_mask: torch.Tensor,
        hand_token_idx: torch.Tensor,
        potion_token_idx: torch.Tensor,
        enemy_token_idx: torch.Tensor,
        ally_token_idx: torch.Tensor,
        option_token_idx: torch.Tensor,
        action_mask: torch.Tensor | None = None,
    ) -> PolicyValue:
        if token_features.ndim != 3:
            raise ValueError("token_features must have shape [B, L, F]")
        batch, seq_len, feat_dim = token_features.shape
        if feat_dim != self.config.feature_dim:
            raise ValueError(f"expected feature_dim {self.config.feature_dim}, got {feat_dim}")
        for name, tensor in (
            ("token_type", token_type),
            ("primary_id", primary_id),
            ("secondary_id", secondary_id),
            ("tertiary_id", tertiary_id),
            ("owner_id", owner_id),
            ("slot_id", slot_id),
            ("subtype_id", subtype_id),
            ("token_mask", token_mask),
        ):
            if tensor.shape != (batch, seq_len):
                raise ValueError(f"{name} must have shape [B, L]")
        if hand_token_idx.shape != (batch, HAND_SLOTS):
            raise ValueError(f"hand_token_idx must have shape [B, {HAND_SLOTS}]")
        if potion_token_idx.shape != (batch, POTION_SLOTS):
            raise ValueError(f"potion_token_idx must have shape [B, {POTION_SLOTS}]")
        if enemy_token_idx.shape != (batch, MAX_ENEMIES):
            raise ValueError(f"enemy_token_idx must have shape [B, {MAX_ENEMIES}]")
        if ally_token_idx.shape != (batch, MAX_ALLIES):
            raise ValueError(f"ally_token_idx must have shape [B, {MAX_ALLIES}]")
        if option_token_idx.shape != (batch, SELECT_OPTION_SLOTS):
            raise ValueError(f"option_token_idx must have shape [B, {SELECT_OPTION_SLOTS}]")
        if seq_len > self.config.max_seq_len:
            raise ValueError("sequence length exceeds model capacity")

        if token_mask.dtype != torch.bool:
            token_mask = token_mask.to(torch.bool)
        if not bool(token_mask.any()):
            raise ValueError("every batch item needs at least one valid token")

        lengths = token_mask.sum(dim=1)
        active_len = int(lengths.max().item())
        if active_len == 0:
            raise ValueError("empty token sequence")

        x = token_features[:, :active_len]
        types = token_type[:, :active_len]
        p_ids = primary_id[:, :active_len]
        s_ids = secondary_id[:, :active_len]
        t_ids = tertiary_id[:, :active_len]
        owners = owner_id[:, :active_len]
        slots = slot_id[:, :active_len]
        subtypes = subtype_id[:, :active_len]
        valid = token_mask[:, :active_len]
        if not bool(valid.any(dim=1).all()):
            raise ValueError("every batch item needs at least one valid token")

        h = (
            self.feature_proj(x)
            + self.entity_embedding(p_ids)
            + self.secondary_proj(self.entity_embedding(s_ids))
            + self.tertiary_proj(self.entity_embedding(t_ids))
            + self.type_embedding(types)
            + self.owner_embedding(owners)
            + self.slot_embedding(slots)
            + self.subtype_embedding(subtypes)
        )
        for block in self.blocks:
            h = block(h, valid)
        h = self.final_norm(h)

        weights = valid.unsqueeze(-1).to(h.dtype)
        denom = weights.sum(dim=1).clamp_min(1.0)
        mean_pooled = (h * weights).sum(dim=1) / denom
        ctx = self.context_proj(torch.cat([h[:, 0, :], mean_pooled], dim=-1))

        if self.config.value_bins > 1:
            value_logits = self.value_head(ctx)
            assert self.value_bin_centers is not None
            value = (F.softmax(value_logits.float(), dim=-1) * self.value_bin_centers).sum(dim=-1)
        else:
            value_logits = None
            value = self.value_head(ctx).squeeze(-1)
        win_logit = self.win_prob_head(ctx).squeeze(-1)
        post_hp_logit = self.post_hp_head(ctx).squeeze(-1)
        rem_floors_logit = self.rem_floors_head(ctx).squeeze(-1)
        end_turn_logit = self.end_turn_head(ctx)

        enemy_h, _ = _gather_entity_tokens(h, enemy_token_idx)
        ally_h, _ = _gather_entity_tokens(h, ally_token_idx)
        no_target_k = self.no_target_key(ctx).unsqueeze(1)
        enemy_k = self.enemy_target_key(enemy_h)
        ally_k = self.ally_target_key(ally_h)
        target_k = torch.cat([no_target_k, enemy_k, ally_k], dim=1)
        assert target_k.shape[1] == TARGET_SLOTS

        hand_h, _ = _gather_entity_tokens(h, hand_token_idx)
        card_q = self.card_query(hand_h)
        play_card_logits = (
            torch.bmm(card_q, target_k.transpose(1, 2)) * self.pointer_scale
            + self.card_bias(hand_h)
        ).reshape(batch, HAND_SLOTS * TARGET_SLOTS)

        potion_h, _ = _gather_entity_tokens(h, potion_token_idx)
        potion_q = self.potion_query(potion_h)
        use_potion_logits = (
            torch.bmm(potion_q, target_k.transpose(1, 2)) * self.pointer_scale
            + self.potion_bias(potion_h)
        ).reshape(batch, POTION_SLOTS * TARGET_SLOTS)
        discard_potion_logits = self.discard_potion_head(potion_h).squeeze(-1)

        option_h, _ = _gather_entity_tokens(h, option_token_idx)
        select_option_logits = self.option_head(option_h).squeeze(-1)

        logits = torch.cat(
            [
                end_turn_logit,
                play_card_logits,
                use_potion_logits,
                discard_potion_logits,
                select_option_logits,
            ],
            dim=-1,
        )

        if action_mask is not None:
            if action_mask.dtype != torch.bool:
                action_mask = action_mask.to(torch.bool)
            if action_mask.shape != logits.shape:
                raise ValueError("action_mask must match logits shape")
            logits = logits.masked_fill(~action_mask, float("-inf"))

        return PolicyValue(
            logits=logits,
            value=value,
            win_logit=win_logit,
            post_hp_logit=post_hp_logit,
            rem_floors_logit=rem_floors_logit,
            value_logits=value_logits,
        )

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())
