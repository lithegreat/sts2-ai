"""Entity-Token Transformer with discrete entity embeddings and Entity-Pointer heads.

Uses standard PyTorch operations (Embedding, Linear, LayerNorm, GELU, SDPA,
gather, bmm) for clean export to the pure .NET 9 SIMD inference engine (.s2m).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from .action_mask import HAND_SLOTS, POTION_SLOTS, SELECT_OPTION_SLOTS, TARGET_SLOTS
from .entity_priors import DEFAULT_PRIORS_PATH, DEFAULT_VOCAB_PATH, PRIOR_DIM, prior_matrix_from_files
from .features import (
    IDX as FEAT_IDX,
    OWNER_ALLY_BASE,
    OWNER_ENEMY_BASE,
    TOKEN_DISCARD_CARD,
    TOKEN_DRAW_ENTRY,
    TOKEN_EXHAUST_CARD,
    TOKEN_HAND_CARD,
    TOKEN_MASTER_DECK_CARD,
    TOKEN_POWER,
    TOKEN_RELIC,
)
from .model_config import (
    DECK_MECH_DIM,
    MAX_PLAN_SLOTS,
    MODEL_PRESETS,
    ModelConfig,
    PolicyValue,
    SMALL_INT_BUCKETS,
    hl_gauss_loss,
    symexp,
    symlog,
)
from .observation import MAX_ALLIES, MAX_ENEMIES, ScreenKind

_COND_SCALAR_INDICES = (
    FEAT_IDX["act_index_scaled"],
    FEAT_IDX["ascension_scaled"],
    FEAT_IDX["player_count_scaled"],
)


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
            self.exp_w1 = self.exp_b1 = self.exp_w2 = self.exp_b2 = None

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

        qkv = self.qkv(h).view(batch, length, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        attended = F.scaled_dot_product_attention(
            qkv[0], qkv[1], qkv[2],
            attn_mask=valid_mask[:, None, None, :],
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        x = x + self.out_proj(attended.transpose(1, 2).contiguous().view(batch, length, d_model))

        h2 = self.norm2(x)
        if s2 is not None and b2 is not None:
            h2 = h2 * (1.0 + s2) + b2
        out = x + self.ffn(h2)

        if self.char_experts > 0 and char_slot is not None and self.exp_w1 is not None:
            assert self.exp_b1 is not None and self.exp_w2 is not None and self.exp_b2 is not None
            eh = F.gelu(
                torch.bmm(h2, self.exp_w1[char_slot].to(h2.dtype))
                + self.exp_b1[char_slot].unsqueeze(1).to(h2.dtype)
            )
            out = (
                out
                + torch.bmm(eh, self.exp_w2[char_slot].to(h2.dtype))
                + self.exp_b2[char_slot].unsqueeze(1).to(h2.dtype)
            )
        return out


def _gather_entity_tokens(hidden: torch.Tensor, token_indices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather entity hidden states [B, S, D] from [B, L, D] using indices [B, S] (-1 = absent)."""
    batch, seq_len, d_model = hidden.shape
    valid = (token_indices >= 0) & (token_indices < seq_len)
    safe_idx = token_indices.clamp(min=0, max=seq_len - 1)
    gathered = torch.gather(hidden, dim=1, index=safe_idx.unsqueeze(-1).expand(batch, token_indices.shape[1], d_model))
    return gathered * valid.unsqueeze(-1).to(hidden.dtype), valid


def _load_prior_tables(vocab_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    if DEFAULT_VOCAB_PATH.exists() and DEFAULT_PRIORS_PATH.exists():
        mat_np, cov_np = prior_matrix_from_files(DEFAULT_VOCAB_PATH, DEFAULT_PRIORS_PATH, vocab_capacity=vocab_size)
        return torch.from_numpy(mat_np), torch.from_numpy(cov_np.astype("float32"))
    return torch.zeros((vocab_size, PRIOR_DIM), dtype=torch.float32), torch.zeros((vocab_size,), dtype=torch.float32)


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

        prior_feats, prior_mask = (
            _load_prior_tables(c.vocab_size) if (c.use_static_prior or c.use_deck_relic_mech) else (None, None)
        )

        # Online differentiable StaticPrior (zero-init output; folded into entity_embedding on .s2m export).
        if c.use_static_prior:
            self.register_buffer("static_prior_feats", prior_feats, persistent=False)
            self.register_buffer("static_prior_mask", prior_mask, persistent=False)
            self.static_prior_net = nn.Sequential(nn.Linear(PRIOR_DIM, 128), nn.GELU(), nn.Linear(128, c.d_model))
            nn.init.zeros_(self.static_prior_net[2].weight)
            nn.init.zeros_(self.static_prior_net[2].bias)
        else:
            self.register_buffer("static_prior_feats", None, persistent=False)
            self.register_buffer("static_prior_mask", None, persistent=False)
            self.static_prior_net = None

        # Zero-init 0-Hop Deck Archetype Density + Exact Relic/Power small-integer bucket embeddings.
        if c.use_deck_relic_mech and prior_feats is not None:
            deck_tbl = torch.cat([prior_feats[:, 18:24], prior_feats[:, 42:72]], dim=-1).contiguous()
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
            self.deck_mech_proj = self.relic_counter_emb = self.relic_global_proj = self.power_amt_emb = None

        # Zero-init DeepSets child pooling (Power -> owner Creature) before Transformer.
        if c.use_owner_pooling:
            self.child_pool = nn.Sequential(
                nn.LayerNorm(c.d_model), nn.Linear(c.d_model, c.d_model), nn.GELU(), nn.Linear(c.d_model, c.d_model)
            )
            nn.init.zeros_(self.child_pool[3].weight)
            nn.init.zeros_(self.child_pool[3].bias)
        else:
            self.child_pool = None

        if c.use_film:
            self.cond_char_proj = nn.Linear(c.d_model, c.d_cond)
            self.cond_scalar_proj = nn.Linear(3, c.d_cond)
            self.cond_mlp = nn.Sequential(nn.GELU(), nn.Linear(c.d_cond, c.d_cond), nn.GELU())
        else:
            self.cond_char_proj = self.cond_scalar_proj = self.cond_mlp = None

        self.ban_proj = nn.Linear(c.d_model, c.d_model, bias=False)
        nn.init.zeros_(self.ban_proj.weight)
        if c.plan_slots > 0:
            self.plan_emb = nn.Embedding(c.plan_slots, c.d_model)
            nn.init.zeros_(self.plan_emb.weight)
        else:
            self.plan_emb = None

        self.blocks = nn.ModuleList([TransformerBlock(c) for _ in range(c.n_layers)])
        self.final_norm = nn.LayerNorm(c.d_model)
        self.context_proj = nn.Sequential(nn.Linear(2 * c.d_model, c.d_model), nn.GELU(), nn.LayerNorm(c.d_model))

        self.value_head = nn.Linear(c.d_model, c.value_bins)
        if c.value_bins > 1:
            centers = torch.linspace(c.value_min, c.value_max, c.value_bins, dtype=torch.float32)
            self.register_buffer("value_bin_centers", symexp(centers) if c.value_symlog else centers)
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
            self.ctx_pointer_key = self.option_add_q = self.pointer_add_score = None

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
            keep = (torch.rand((learned.shape[0], 1), device=learned.device) >= self.config.id_dropout).to(learned.dtype)
            learned = learned * torch.where(prior_mask > 0.5, keep, torch.ones_like(keep))
        eff = learned + prior_emb
        return torch.cat([torch.zeros_like(eff[:1]), eff[1:]], dim=0)

    @torch.no_grad()
    def ensure_eval_cache(self) -> torch.Tensor:
        """Refresh the cached folded entity embedding table in-place (preserves CUDA Graph addresses)."""
        learned = self.entity_embedding.weight
        if self.static_prior_net is None or self.static_prior_feats is None or self.static_prior_mask is None:
            return learned
        cache = self._eval_eff_emb
        if (
            not self._eval_eff_emb_dirty
            and cache is not None
            and cache.device == learned.device
            and cache.dtype == learned.dtype
            and cache.shape == learned.shape
        ):
            return cache
        eff = self._compute_effective_entity_embedding_weight().to(dtype=learned.dtype)
        if cache is not None and cache.device == eff.device and cache.dtype == eff.dtype and cache.shape == eff.shape:
            cache.copy_(eff)
        else:
            self._eval_eff_emb = eff.detach().clone()
        self._eval_eff_emb_dirty = False
        return self._eval_eff_emb  # type: ignore[return-value]

    def effective_entity_embedding_weight(self) -> torch.Tensor:
        learned = self.entity_embedding.weight
        if self.static_prior_net is None or self.static_prior_feats is None or self.static_prior_mask is None:
            return learned
        if not self.training and not torch.is_grad_enabled():
            if learned.is_cuda and hasattr(torch.cuda, "is_current_stream_capturing") and torch.cuda.is_current_stream_capturing():
                if self._eval_eff_emb is not None and self._eval_eff_emb.device == learned.device and self._eval_eff_emb.dtype == learned.dtype:
                    return self._eval_eff_emb
                return self._compute_effective_entity_embedding_weight()
            return self.ensure_eval_cache()
        return self._compute_effective_entity_embedding_weight()

    def _apply_deck_relic_mech(
        self, h: torch.Tensor, x: torch.Tensor, types: torch.Tensor, p_ids: torch.Tensor,
        subtypes: torch.Tensor, valid: torch.Tensor, global_delta: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if (
            self.deck_mech_proj is None or self.deck_mech_table is None
            or self.relic_counter_emb is None or self.relic_global_proj is None or self.power_amt_emb is None
        ):
            return h, global_delta

        r_idx = torch.round(x[..., FEAT_IDX["counter_scaled"]] * 100.0).to(torch.long).clamp(-1, 14) + 1
        r_vec = self.relic_counter_emb(r_idx).to(h.dtype) * (valid & (types == TOKEN_RELIC)).unsqueeze(-1).to(h.dtype)

        p_idx = torch.round(x[..., FEAT_IDX["amount_scaled"]] * 100.0).to(torch.long).clamp(-1, 14) + 1
        p_vec = self.power_amt_emb(p_idx).to(h.dtype) * (valid & (types == TOKEN_POWER)).unsqueeze(-1).to(h.dtype)
        h = h + r_vec + p_vec

        is_combat = (subtypes[:, 0] == int(ScreenKind.COMBAT)).unsqueeze(1)
        in_cb = valid & (
            (types == TOKEN_HAND_CARD) | (types == TOKEN_DRAW_ENTRY)
            | (types == TOKEN_DISCARD_CARD) | (types == TOKEN_EXHAUST_CARD)
        )
        in_deck = torch.where(is_combat, in_cb, valid & (types == TOKEN_MASTER_DECK_CARD))
        draw_mult = torch.round(x[..., FEAT_IDX["stack_or_count_scaled"]] * 1024.0).clamp_min(1.0)
        card_w = (torch.where(types == TOKEN_DRAW_ENTRY, draw_mult, torch.ones_like(draw_mult)) * in_deck.to(draw_mult.dtype)).to(h.dtype)
        total_cards = card_w.sum(dim=1, keepdim=True)
        mean_mech = (F.embedding(p_ids, self.deck_mech_table.to(h.dtype)) * card_w.unsqueeze(-1)).sum(dim=1) / total_cards.clamp_min(1.0)
        size_feat = (torch.log1p(total_cards.float()) * 0.25).to(h.dtype)
        delta = self.deck_mech_proj(torch.cat([mean_mech, size_feat], dim=-1)) + self.relic_global_proj(r_vec.sum(dim=1))
        return h, delta if global_delta is None else (global_delta + delta)

    def _pool_power_tokens(
        self, h: torch.Tensor, types: torch.Tensor, owners: torch.Tensor, valid: torch.Tensor,
        enemy_token_idx: torch.Tensor, ally_token_idx: torch.Tensor, active_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.child_pool is None:
            return h, valid
        is_power = valid & (types == TOKEN_POWER)
        is_power[:, 0] = False
        child_out = self.child_pool(h) * is_power.unsqueeze(-1).to(h.dtype)

        owner_tok_idx = torch.zeros_like(owners, dtype=torch.long)
        for base, count, tok_idx in ((OWNER_ENEMY_BASE, MAX_ENEMIES, enemy_token_idx), (OWNER_ALLY_BASE, MAX_ALLIES, ally_token_idx)):
            mask = (owners >= base) & (owners < base + count)
            slot = (owners - base).clamp(0, count - 1).long()
            gathered = torch.gather(tok_idx, 1, slot)
            gathered = torch.where((gathered >= 0) & (gathered < active_len), gathered, torch.zeros_like(gathered))
            owner_tok_idx = torch.where(mask, gathered, owner_tok_idx)

        h = h.scatter_add(1, owner_tok_idx.unsqueeze(-1).expand_as(child_out), child_out)
        return h, valid & (~is_power)

    def _score_targets(
        self,
        slot_h: torch.Tensor,
        query_proj: nn.Linear,
        bias_proj: nn.Linear,
        target_k: torch.Tensor,
        ctx_k: torch.Tensor | None,
    ) -> torch.Tensor:
        q = query_proj(slot_h)
        scores = torch.bmm(q, target_k.transpose(1, 2)) * self.pointer_scale + bias_proj(slot_h)
        if self.pointer_add_score is not None and ctx_k is not None:
            scores = scores + self.pointer_add_score(
                F.gelu(q.unsqueeze(2) + target_k.unsqueeze(1) + ctx_k.unsqueeze(1).unsqueeze(2))
            ).squeeze(-1)
        return scores.reshape(slot_h.shape[0], -1)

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
        if feat_dim != self.config.feature_dim or seq_len > self.config.max_seq_len:
            raise ValueError(f"invalid token_features shape {tuple(token_features.shape)}")

        if token_mask.dtype != torch.bool:
            token_mask = token_mask.to(torch.bool)

        if trim_padding:
            active_len = int(token_mask.sum(dim=1).max().item()) if token_mask.numel() else 0
            if active_len == 0 or not bool(token_mask[:, :active_len].any(dim=1).all()):
                raise ValueError("every batch item needs at least one valid token")
            x, types, p_ids, s_ids, t_ids, owners, slots, subtypes, valid = (
                t[:, :active_len]
                for t in (token_features, token_type, primary_id, secondary_id, tertiary_id, owner_id, slot_id, subtype_id, token_mask)
            )
        else:
            active_len = seq_len
            x, types, p_ids, s_ids, t_ids, owners, slots, subtypes, valid = (
                token_features, token_type, primary_id, secondary_id, tertiary_id, owner_id, slot_id, subtype_id, token_mask
            )

        eff_emb = self.effective_entity_embedding_weight()
        h = (
            self.feature_proj(x)
            + F.embedding(p_ids, eff_emb, padding_idx=0)
            + self.secondary_proj(F.embedding(s_ids, eff_emb, padding_idx=0))
            + self.tertiary_proj(F.embedding(t_ids, eff_emb, padding_idx=0))
            + self.type_embedding(types)
            + self.owner_embedding(owners)
            + self.slot_embedding(slots)
            + self.subtype_embedding(subtypes)
        )

        global_delta: torch.Tensor | None = None
        if banned_card_ids is not None and banned_card_ids.numel() > 0:
            ban_valid = (banned_card_ids > 0) & (banned_card_ids < self.config.vocab_size)
            ban_vecs = F.embedding(banned_card_ids.clamp(0, self.config.vocab_size - 1), eff_emb, padding_idx=0) * ban_valid.unsqueeze(-1).to(h.dtype)
            global_delta = self.ban_proj(ban_vecs.sum(dim=1) / ban_valid.sum(dim=1, keepdim=True).clamp_min(1).to(h.dtype))
        if plan_id is not None and self.plan_emb is not None:
            safe_plan = plan_id.clamp(0, self.config.plan_slots - 1)
            p_vec = self.plan_emb(safe_plan)
            if self.training:
                p_vec = torch.where((safe_plan == 0).unsqueeze(-1), p_vec.detach(), p_vec)
            global_delta = p_vec if global_delta is None else (global_delta + p_vec)

        h, global_delta = self._apply_deck_relic_mech(h, x, types, p_ids, subtypes, valid, global_delta)
        if global_delta is not None:
            delta_seq = torch.zeros_like(h)
            delta_seq[:, 0, :] = global_delta
            h = h + delta_seq

        h, attn_valid = self._pool_power_tokens(h, types, owners, valid, enemy_token_idx, ally_token_idx, active_len)

        cond: torch.Tensor | None = None
        if self.cond_char_proj is not None and self.cond_scalar_proj is not None and self.cond_mlp is not None:
            char_emb = F.embedding(p_ids[:, 0], eff_emb, padding_idx=0)
            cond_scalars = torch.stack([x[:, 0, i] for i in _COND_SCALAR_INDICES], dim=-1)
            cond = self.cond_mlp(self.cond_char_proj(char_emb) + self.cond_scalar_proj(cond_scalars))

        char_slot = (p_ids[:, 0].long() % self.config.char_experts) if self.config.char_experts > 0 else None
        for block in self.blocks:
            h = block(h, attn_valid, cond, char_slot)
        h = self.final_norm(h)

        weights = attn_valid.unsqueeze(-1).to(h.dtype)
        mean_pooled = (h * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        ctx = self.context_proj(torch.cat([h[:, 0, :], mean_pooled], dim=-1))

        if self.config.value_bins > 1:
            value_logits = self.value_head(ctx)
            assert self.value_bin_centers is not None
            value = (F.softmax(value_logits.float(), dim=-1) * self.value_bin_centers).sum(dim=-1)
        else:
            value_logits = None
            value = self.value_head(ctx).squeeze(-1)

        enemy_h, _ = _gather_entity_tokens(h, enemy_token_idx)
        ally_h, _ = _gather_entity_tokens(h, ally_token_idx)
        target_k = torch.cat([self.no_target_key(ctx).unsqueeze(1), self.enemy_target_key(enemy_h), self.ally_target_key(ally_h)], dim=1)
        assert target_k.shape[1] == TARGET_SLOTS
        ctx_k = self.ctx_pointer_key(ctx) if self.ctx_pointer_key is not None else None

        hand_h, _ = _gather_entity_tokens(h, hand_token_idx)
        potion_h, _ = _gather_entity_tokens(h, potion_token_idx)
        option_h, _ = _gather_entity_tokens(h, option_token_idx)

        play_card_logits = self._score_targets(hand_h, self.card_query, self.card_bias, target_k, ctx_k)
        use_potion_logits = self._score_targets(potion_h, self.potion_query, self.potion_bias, target_k, ctx_k)
        discard_potion_logits = self.discard_potion_head(potion_h).squeeze(-1)
        select_option_logits = self.option_head(option_h).squeeze(-1)
        if self.pointer_add_score is not None and self.option_add_q is not None and ctx_k is not None:
            select_option_logits = select_option_logits + self.pointer_add_score(
                F.gelu(self.option_add_q(option_h) + ctx_k.unsqueeze(1))
            ).squeeze(-1)

        logits = torch.cat(
            [self.end_turn_head(ctx), play_card_logits, use_potion_logits, discard_potion_logits, select_option_logits],
            dim=-1,
        )
        if action_mask is not None:
            mask = action_mask if action_mask.dtype == torch.bool else action_mask.to(torch.bool)
            if mask.shape != logits.shape:
                raise ValueError("action_mask must match logits shape")
            logits = logits.masked_fill(~mask, float("-inf"))

        return PolicyValue(
            logits=logits,
            value=value,
            win_logit=self.win_prob_head(ctx).squeeze(-1),
            post_hp_logit=self.post_hp_head(ctx).squeeze(-1),
            rem_floors_logit=self.rem_floors_head(ctx).squeeze(-1),
            value_logits=value_logits,
        )

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())
