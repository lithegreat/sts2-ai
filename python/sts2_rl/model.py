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
from .entity_priors import DEFAULT_PRIORS_PATH, DEFAULT_VOCAB_PATH, PRIOR_DIM, prior_matrix_from_files
from .features import (
    FEATURE_DIM,
    IDX as FEAT_IDX,
    MAX_TOKENS,
    N_OWNER_SLOTS,
    N_SLOT_IDS,
    N_SUBTYPE_IDS,
    N_TOKEN_TYPES,
    OWNER_ALLY_BASE,
    OWNER_ENEMY_BASE,
    TOKEN_DISCARD_CARD,
    TOKEN_DRAW_ENTRY,
    TOKEN_EXHAUST_CARD,
    TOKEN_HAND_CARD,
    TOKEN_MASTER_DECK_CARD,
    TOKEN_POWER,
    TOKEN_RELIC,
    VOCAB_CAPACITY,
)
from .observation import MAX_ALLIES, MAX_ENEMIES, ScreenKind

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
        if self.pointer_dim <= 0:
            raise ValueError("pointer_dim must be positive")
        if self.d_cond <= 0:
            raise ValueError("d_cond must be positive")
        if self.max_seq_len > MAX_TOKENS:
            raise ValueError("max_seq_len exceeds token capacity")
        if self.action_dim != ACTION_COUNT:
            raise ValueError(f"action_dim must match ACTION_COUNT ({ACTION_COUNT})")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if not 0.0 <= self.id_dropout < 1.0:
            raise ValueError("id_dropout must be in [0, 1)")
        if self.value_bins < 1:
            raise ValueError("value_bins must be >= 1")
        if self.value_bins > 1 and not (self.value_max > self.value_min):
            raise ValueError("value_max must be strictly greater than value_min")
        if self.plan_slots < 0:
            raise ValueError("plan_slots must be non-negative")
        if self.char_experts < 0 or self.char_expert_ff < 0:
            raise ValueError("char_experts and char_expert_ff must be non-negative")
        if (self.char_experts > 0) != (self.char_expert_ff > 0):
            raise ValueError("char_experts and char_expert_ff must both be > 0 or both 0")


MODEL_PRESETS: dict[str, ModelConfig] = {
    "5m": ModelConfig(d_model=256, n_layers=4, n_heads=4, ffn_dim=1536, pointer_dim=128),
    "12m": ModelConfig(d_model=320, n_layers=6, n_heads=8, ffn_dim=1280, pointer_dim=128),
    "19m": ModelConfig(d_model=384, n_layers=8, n_heads=8, ffn_dim=1536, pointer_dim=128),
    "19m-moe": ModelConfig(
        d_model=384,
        n_layers=8,
        n_heads=8,
        ffn_dim=1280,
        pointer_dim=128,
        char_experts=8,
        char_expert_ff=512,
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
) -> torch.Tensor:
    """HL-Gauss categorical cross-entropy loss (Farebrother et al., 2024).

    Projects scalar targets (optionally symlog-compressed) onto Gaussian-smoothed histogram
    bins across [v_min, v_max] so the critic learns multimodal / long-tail returns cleanly.
    """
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
        self.use_film = config.use_film
        self.norm1 = nn.LayerNorm(config.d_model)
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model)
        self.out_proj = nn.Linear(config.d_model, config.d_model)
        self.norm2 = nn.LayerNorm(config.d_model)
        self.ffn = FeedForward(config.d_model, config.ffn_dim)
        if config.use_film:
            self.film = nn.Linear(config.d_cond, 4 * config.d_model)
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)
        else:
            self.film = None
        self.char_experts = config.char_experts
        if config.char_experts > 0:
            self.exp_w1 = nn.Parameter(torch.empty(config.char_experts, config.d_model, config.char_expert_ff))
            nn.init.normal_(self.exp_w1, 0.0, 0.02)
            self.exp_b1 = nn.Parameter(torch.zeros(config.char_experts, config.char_expert_ff))
            self.exp_w2 = nn.Parameter(torch.zeros(config.char_experts, config.char_expert_ff, config.d_model))
            self.exp_b2 = nn.Parameter(torch.zeros(config.char_experts, config.d_model))
        else:
            self.exp_w1 = None
            self.exp_b1 = None
            self.exp_w2 = None
            self.exp_b2 = None

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor,
        cond: torch.Tensor | None = None,
        char_slot: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch, length, d_model = x.shape
        h = self.norm1(x)
        if self.film is not None and cond is not None:
            s1, b1, s2, b2 = self.film(cond).unsqueeze(1).chunk(4, dim=-1)
            h = h * (1.0 + s1) + b1
        else:
            s2 = b2 = None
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
        h2 = self.norm2(x)
        if s2 is not None and b2 is not None:
            h2 = h2 * (1.0 + s2) + b2
        out = x + self.ffn(h2)
        if self.char_experts > 0 and char_slot is not None and self.exp_w1 is not None:
            assert self.exp_b1 is not None and self.exp_w2 is not None and self.exp_b2 is not None
            w1 = self.exp_w1[char_slot].to(dtype=h2.dtype)
            b1e = self.exp_b1[char_slot].unsqueeze(1).to(dtype=h2.dtype)
            w2 = self.exp_w2[char_slot].to(dtype=h2.dtype)
            b2e = self.exp_b2[char_slot].unsqueeze(1).to(dtype=h2.dtype)
            eh = F.gelu(torch.bmm(h2, w1) + b1e)
            out = out + torch.bmm(eh, w2) + b2e
        return out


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


_COND_SCALAR_INDICES = (
    FEAT_IDX["act_index_scaled"],
    FEAT_IDX["ascension_scaled"],
    FEAT_IDX["player_count_scaled"],
)


class EntityTokenTransformer(nn.Module):
    """Shared fair-observation trunk with FiLM, DeepSets power pooling, StaticPrior, and Entity-Pointer heads."""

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

        # Online differentiable StaticPrior (zero-init output; folded into entity_embedding on .s2m export).
        if c.use_static_prior:
            if DEFAULT_VOCAB_PATH.exists() and DEFAULT_PRIORS_PATH.exists():
                mat_np, cov_np = prior_matrix_from_files(
                    DEFAULT_VOCAB_PATH, DEFAULT_PRIORS_PATH, vocab_capacity=c.vocab_size
                )
                prior_feats = torch.from_numpy(mat_np)
                prior_mask = torch.from_numpy(cov_np.astype("float32"))
            else:
                prior_feats = torch.zeros((c.vocab_size, PRIOR_DIM), dtype=torch.float32)
                prior_mask = torch.zeros((c.vocab_size,), dtype=torch.float32)
            self.register_buffer("static_prior_feats", prior_feats, persistent=False)
            self.register_buffer("static_prior_mask", prior_mask, persistent=False)
            self.static_prior_net = nn.Sequential(
                nn.Linear(PRIOR_DIM, 128),
                nn.GELU(),
                nn.Linear(128, c.d_model),
            )
            nn.init.zeros_(self.static_prior_net[2].weight)
            nn.init.zeros_(self.static_prior_net[2].bias)
        else:
            self.register_buffer("static_prior_feats", None, persistent=False)
            self.register_buffer("static_prior_mask", None, persistent=False)
            self.static_prior_net = None

        # Zero-init 0-Hop Deck Archetype Density + Exact Relic/Power small-integer bucket embeddings.
        if c.use_deck_relic_mech:
            if self.static_prior_feats is not None:
                deck_tbl = torch.cat(
                    [self.static_prior_feats[:, 18:24], self.static_prior_feats[:, 42:72]],
                    dim=-1,
                ).contiguous()
            elif DEFAULT_VOCAB_PATH.exists() and DEFAULT_PRIORS_PATH.exists():
                mat_np, _ = prior_matrix_from_files(
                    DEFAULT_VOCAB_PATH, DEFAULT_PRIORS_PATH, vocab_capacity=c.vocab_size
                )
                mat_t = torch.from_numpy(mat_np)
                deck_tbl = torch.cat([mat_t[:, 18:24], mat_t[:, 42:72]], dim=-1).contiguous()
            else:
                deck_tbl = torch.zeros((c.vocab_size, DECK_MECH_DIM), dtype=torch.float32)
            self.register_buffer("deck_mech_table", deck_tbl, persistent=False)
            self.deck_mech_proj = nn.Linear(DECK_MECH_DIM + 1, c.d_model, bias=False)
            nn.init.zeros_(self.deck_mech_proj.weight)
            self.relic_counter_emb = nn.Embedding(SMALL_INT_BUCKETS, c.d_model)
            nn.init.zeros_(self.relic_counter_emb.weight)
            self.relic_global_proj = nn.Linear(c.d_model, c.d_model, bias=False)
            nn.init.zeros_(self.relic_global_proj.weight)
            self.power_amt_emb = nn.Embedding(SMALL_INT_BUCKETS, c.d_model)
            nn.init.zeros_(self.power_amt_emb.weight)
        else:
            self.register_buffer("deck_mech_table", None, persistent=False)
            self.deck_mech_proj = None
            self.relic_counter_emb = None
            self.relic_global_proj = None
            self.power_amt_emb = None

        # Zero-init DeepSets child pooling (Power -> owner Creature) before Transformer.
        if c.use_owner_pooling:
            self.child_pool = nn.Sequential(
                nn.LayerNorm(c.d_model),
                nn.Linear(c.d_model, c.d_model),
                nn.GELU(),
                nn.Linear(c.d_model, c.d_model),
            )
            nn.init.zeros_(self.child_pool[3].weight)
            nn.init.zeros_(self.child_pool[3].bias)
        else:
            self.child_pool = None

        # FiLM conditioning from token 0 (character embedding + [act, ascension, player_count]).
        if c.use_film:
            self.cond_char_proj = nn.Linear(c.d_model, c.d_cond)
            self.cond_scalar_proj = nn.Linear(3, c.d_cond)
            self.cond_mlp = nn.Sequential(
                nn.GELU(),
                nn.Linear(c.d_cond, c.d_cond),
                nn.GELU(),
            )
        else:
            self.cond_char_proj = None
            self.cond_scalar_proj = None
            self.cond_mlp = None

        # Zero-init training-time conditioning for random card bans & archetype plans (0.0 when absent).
        self.ban_proj = nn.Linear(c.d_model, c.d_model, bias=False)
        nn.init.zeros_(self.ban_proj.weight)
        if c.plan_slots > 0:
            self.plan_emb = nn.Embedding(c.plan_slots, c.d_model)
            nn.init.zeros_(self.plan_emb.weight)
        else:
            self.plan_emb = None

        self.blocks = nn.ModuleList([TransformerBlock(c) for _ in range(c.n_layers)])
        self.final_norm = nn.LayerNorm(c.d_model)

        self.context_proj = nn.Sequential(
            nn.Linear(2 * c.d_model, c.d_model),
            nn.GELU(),
            nn.LayerNorm(c.d_model),
        )

        self.value_head = nn.Linear(c.d_model, c.value_bins)
        if c.value_bins > 1:
            centers = torch.linspace(c.value_min, c.value_max, c.value_bins, dtype=torch.float32)
            if c.value_symlog:
                centers = symexp(centers)
            self.register_buffer("value_bin_centers", centers)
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

        if c.use_additive_pointer:
            self.ctx_pointer_key = nn.Linear(c.d_model, c.pointer_dim)
            self.option_add_q = nn.Linear(c.d_model, c.pointer_dim)
            self.pointer_add_score = nn.Linear(c.pointer_dim, 1, bias=False)
            nn.init.zeros_(self.pointer_add_score.weight)
        else:
            self.ctx_pointer_key = None
            self.option_add_q = None
            self.pointer_add_score = None

        self._eval_eff_emb: torch.Tensor | None = None
        self._eval_eff_emb_dirty: bool = True

    def invalidate_eval_cache(self) -> None:
        self._eval_eff_emb_dirty = True

    def train(self, mode: bool = True) -> "EntityTokenTransformer":
        if mode:
            self._eval_eff_emb_dirty = True
        return super().train(mode)

    def _load_from_state_dict(self, *args, **kwargs) -> None:  # type: ignore[override]
        super()._load_from_state_dict(*args, **kwargs)
        self._eval_eff_emb_dirty = True

    def _compute_effective_entity_embedding_weight(self) -> torch.Tensor:
        learned = self.entity_embedding.weight
        if self.static_prior_net is None or self.static_prior_feats is None or self.static_prior_mask is None:
            return learned
        prior_mask = self.static_prior_mask.to(dtype=learned.dtype).unsqueeze(-1)
        prior_emb = self.static_prior_net(self.static_prior_feats.to(dtype=learned.dtype)) * prior_mask
        if self.training and self.config.id_dropout > 0.0:
            keep = (
                torch.rand((learned.shape[0], 1), device=learned.device) >= self.config.id_dropout
            ).to(dtype=learned.dtype)
            # Only drop learned IDs on rows that have a static prior; keep others intact.
            learned = learned * torch.where(prior_mask > 0.5, keep, torch.ones_like(keep))
        eff = learned + prior_emb
        # Keep padding row 0 strictly zero.
        row0 = torch.zeros_like(eff[:1])
        return torch.cat([row0, eff[1:]], dim=0)

    @torch.no_grad()
    def ensure_eval_cache(self) -> torch.Tensor:
        """Refresh the cached folded entity embedding table in-place (preserves CUDA Graph addresses)."""
        learned = self.entity_embedding.weight
        if self.static_prior_net is None or self.static_prior_feats is None or self.static_prior_mask is None:
            return learned
        if (
            not self._eval_eff_emb_dirty
            and self._eval_eff_emb is not None
            and self._eval_eff_emb.device == learned.device
            and self._eval_eff_emb.dtype == learned.dtype
            and self._eval_eff_emb.shape == learned.shape
        ):
            return self._eval_eff_emb
        eff = self._compute_effective_entity_embedding_weight().to(dtype=learned.dtype)
        if (
            self._eval_eff_emb is not None
            and self._eval_eff_emb.device == eff.device
            and self._eval_eff_emb.dtype == eff.dtype
            and self._eval_eff_emb.shape == eff.shape
        ):
            self._eval_eff_emb.copy_(eff)
        else:
            self._eval_eff_emb = eff.detach().clone()
        self._eval_eff_emb_dirty = False
        return self._eval_eff_emb

    def effective_entity_embedding_weight(self) -> torch.Tensor:
        """Return effective entity embedding table [V, D] (with StaticPrior folded & optional id_dropout)."""
        learned = self.entity_embedding.weight
        if self.static_prior_net is None or self.static_prior_feats is None or self.static_prior_mask is None:
            return learned
        if not self.training and not torch.is_grad_enabled():
            capturing = (
                learned.is_cuda
                and hasattr(torch.cuda, "is_current_stream_capturing")
                and torch.cuda.is_current_stream_capturing()
            )
            if capturing:
                if (
                    self._eval_eff_emb is not None
                    and self._eval_eff_emb.device == learned.device
                    and self._eval_eff_emb.dtype == learned.dtype
                ):
                    return self._eval_eff_emb
                return self._compute_effective_entity_embedding_weight()
            return self.ensure_eval_cache()
        return self._compute_effective_entity_embedding_weight()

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
        banned_card_ids: torch.Tensor | None = None,
        plan_id: torch.Tensor | None = None,
        trim_padding: bool = True,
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

        if trim_padding:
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
        else:
            active_len = seq_len
            x = token_features
            types = token_type
            p_ids = primary_id
            s_ids = secondary_id
            t_ids = tertiary_id
            owners = owner_id
            slots = slot_id
            subtypes = subtype_id
            valid = token_mask

        eff_emb = self.effective_entity_embedding_weight()
        p_emb = F.embedding(p_ids, eff_emb, padding_idx=0)
        s_emb = F.embedding(s_ids, eff_emb, padding_idx=0)
        t_emb = F.embedding(t_ids, eff_emb, padding_idx=0)

        h = (
            self.feature_proj(x)
            + p_emb
            + self.secondary_proj(s_emb)
            + self.tertiary_proj(t_emb)
            + self.type_embedding(types)
            + self.owner_embedding(owners)
            + self.slot_embedding(slots)
            + self.subtype_embedding(subtypes)
        )

        # Optional per-episode banned card set & plan conditioning injected into global token 0.
        global_delta: torch.Tensor | None = None
        if banned_card_ids is not None and banned_card_ids.numel() > 0:
            ban_valid = (banned_card_ids > 0) & (banned_card_ids < self.config.vocab_size)
            safe_ban = banned_card_ids.clamp(0, self.config.vocab_size - 1)
            ban_vecs = F.embedding(safe_ban, eff_emb, padding_idx=0) * ban_valid.unsqueeze(-1).to(h.dtype)
            ban_cnt = ban_valid.sum(dim=1, keepdim=True).clamp_min(1).to(h.dtype)
            ban_mean = ban_vecs.sum(dim=1) / ban_cnt
            global_delta = self.ban_proj(ban_mean)
        if plan_id is not None and self.plan_emb is not None:
            safe_plan = plan_id.clamp(0, self.config.plan_slots - 1)
            p_vec = self.plan_emb(safe_plan)
            # Anchor plan_id==0 (free mode) at baseline by detaching its row during training.
            if self.training:
                is_free = (safe_plan == 0).unsqueeze(-1)
                p_vec = torch.where(is_free, p_vec.detach(), p_vec)
            global_delta = p_vec if global_delta is None else (global_delta + p_vec)
        # Zero-init 0-Hop Deck Archetype Density + Exact Relic/Power small-integer bucket embeddings.
        if (
            self.deck_mech_proj is not None
            and self.deck_mech_table is not None
            and self.relic_counter_emb is not None
            and self.relic_global_proj is not None
            and self.power_amt_emb is not None
        ):
            is_relic = valid & (types == TOKEN_RELIC)
            r_idx = torch.round(x[..., FEAT_IDX["counter_scaled"]] * 100.0).to(torch.long).clamp(-1, 14) + 1
            r_vec = self.relic_counter_emb(r_idx).to(dtype=h.dtype) * is_relic.unsqueeze(-1).to(dtype=h.dtype)

            is_pow_tok = valid & (types == TOKEN_POWER)
            p_idx = torch.round(x[..., FEAT_IDX["amount_scaled"]] * 100.0).to(torch.long).clamp(-1, 14) + 1
            p_vec_amt = self.power_amt_emb(p_idx).to(dtype=h.dtype) * is_pow_tok.unsqueeze(-1).to(dtype=h.dtype)
            h = h + r_vec + p_vec_amt

            is_combat_screen = (subtypes[:, 0] == int(ScreenKind.COMBAT)).unsqueeze(1)
            in_cb_deck = valid & (
                (types == TOKEN_HAND_CARD)
                | (types == TOKEN_DRAW_ENTRY)
                | (types == TOKEN_DISCARD_CARD)
                | (types == TOKEN_EXHAUST_CARD)
            )
            out_cb_deck = valid & (types == TOKEN_MASTER_DECK_CARD)
            in_deck = torch.where(is_combat_screen, in_cb_deck, out_cb_deck)
            draw_mult = torch.round(x[..., FEAT_IDX["stack_or_count_scaled"]] * 1024.0).clamp_min(1.0)
            card_w = torch.where(types == TOKEN_DRAW_ENTRY, draw_mult, torch.ones_like(draw_mult))
            card_w = (card_w * in_deck.to(card_w.dtype)).to(dtype=h.dtype)
            total_cards = card_w.sum(dim=1, keepdim=True)
            card_mechs = F.embedding(p_ids, self.deck_mech_table.to(dtype=h.dtype))
            mean_mech = (card_mechs * card_w.unsqueeze(-1)).sum(dim=1) / total_cards.clamp_min(1.0)
            size_feat = (torch.log1p(total_cards.float()) * 0.25).to(dtype=h.dtype)
            deck_delta = self.deck_mech_proj(torch.cat([mean_mech, size_feat], dim=-1))
            relic_global_delta = self.relic_global_proj(r_vec.sum(dim=1))
            global_delta = (
                deck_delta + relic_global_delta
                if global_delta is None
                else (global_delta + deck_delta + relic_global_delta)
            )

        if global_delta is not None:
            delta_seq = torch.zeros_like(h)
            delta_seq[:, 0, :] = global_delta
            h = h + delta_seq

        # DeepSets child pooling: fold TOKEN_POWER rows into their exact owner token and exclude from attention.
        if self.child_pool is not None:
            is_power = valid & (types == TOKEN_POWER)
            is_power[:, 0] = False
            child_out = self.child_pool(h) * is_power.unsqueeze(-1).to(h.dtype)

            owner_tok_idx = torch.zeros_like(owners, dtype=torch.long)
            is_enemy_owner = (owners >= OWNER_ENEMY_BASE) & (owners < OWNER_ENEMY_BASE + MAX_ENEMIES)
            enemy_slot = (owners - OWNER_ENEMY_BASE).clamp(0, MAX_ENEMIES - 1).long()
            enemy_tok = torch.gather(enemy_token_idx, 1, enemy_slot)
            enemy_tok = torch.where((enemy_tok >= 0) & (enemy_tok < active_len), enemy_tok, torch.zeros_like(enemy_tok))
            owner_tok_idx = torch.where(is_enemy_owner, enemy_tok, owner_tok_idx)

            is_ally_owner = (owners >= OWNER_ALLY_BASE) & (owners < OWNER_ALLY_BASE + MAX_ALLIES)
            ally_slot = (owners - OWNER_ALLY_BASE).clamp(0, MAX_ALLIES - 1).long()
            ally_tok = torch.gather(ally_token_idx, 1, ally_slot)
            ally_tok = torch.where((ally_tok >= 0) & (ally_tok < active_len), ally_tok, torch.zeros_like(ally_tok))
            owner_tok_idx = torch.where(is_ally_owner, ally_tok, owner_tok_idx)

            h = h.scatter_add(1, owner_tok_idx.unsqueeze(-1).expand_as(child_out), child_out)
            attn_valid = valid & (~is_power)
        else:
            attn_valid = valid

        # FiLM conditioning vector from token 0 (character + [act, ascension, player_count]).
        cond: torch.Tensor | None = None
        if self.cond_char_proj is not None and self.cond_scalar_proj is not None and self.cond_mlp is not None:
            char_emb = F.embedding(p_ids[:, 0], eff_emb, padding_idx=0)
            cond_scalars = torch.stack(
                [x[:, 0, _COND_SCALAR_INDICES[0]], x[:, 0, _COND_SCALAR_INDICES[1]], x[:, 0, _COND_SCALAR_INDICES[2]]],
                dim=-1,
            )
            cond = self.cond_mlp(self.cond_char_proj(char_emb) + self.cond_scalar_proj(cond_scalars))

        char_slot = (
            (p_ids[:, 0].long() % self.config.char_experts)
            if self.config.char_experts > 0
            else None
        )
        for block in self.blocks:
            h = block(h, attn_valid, cond, char_slot)
        h = self.final_norm(h)

        weights = attn_valid.unsqueeze(-1).to(h.dtype)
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

        ctx_k = self.ctx_pointer_key(ctx) if self.ctx_pointer_key is not None else None

        hand_h, _ = _gather_entity_tokens(h, hand_token_idx)
        card_q = self.card_query(hand_h)
        play_card_scores = (
            torch.bmm(card_q, target_k.transpose(1, 2)) * self.pointer_scale
            + self.card_bias(hand_h)
        )
        if self.pointer_add_score is not None and ctx_k is not None:
            add_card = self.pointer_add_score(
                F.gelu(card_q.unsqueeze(2) + target_k.unsqueeze(1) + ctx_k.unsqueeze(1).unsqueeze(2))
            ).squeeze(-1)
            play_card_scores = play_card_scores + add_card
        play_card_logits = play_card_scores.reshape(batch, HAND_SLOTS * TARGET_SLOTS)

        potion_h, _ = _gather_entity_tokens(h, potion_token_idx)
        potion_q = self.potion_query(potion_h)
        use_potion_scores = (
            torch.bmm(potion_q, target_k.transpose(1, 2)) * self.pointer_scale
            + self.potion_bias(potion_h)
        )
        if self.pointer_add_score is not None and ctx_k is not None:
            add_pot = self.pointer_add_score(
                F.gelu(potion_q.unsqueeze(2) + target_k.unsqueeze(1) + ctx_k.unsqueeze(1).unsqueeze(2))
            ).squeeze(-1)
            use_potion_scores = use_potion_scores + add_pot
        use_potion_logits = use_potion_scores.reshape(batch, POTION_SLOTS * TARGET_SLOTS)
        discard_potion_logits = self.discard_potion_head(potion_h).squeeze(-1)

        option_h, _ = _gather_entity_tokens(h, option_token_idx)
        select_option_logits = self.option_head(option_h).squeeze(-1)
        if self.pointer_add_score is not None and self.option_add_q is not None and ctx_k is not None:
            add_opt = self.pointer_add_score(
                F.gelu(self.option_add_q(option_h) + ctx_k.unsqueeze(1))
            ).squeeze(-1)
            select_option_logits = select_option_logits + add_opt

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
