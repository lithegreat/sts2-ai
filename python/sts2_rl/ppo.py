"""PPO training primitives: dynamic-length collation, GAE, VRAM guard, EMA, atomic checkpoints."""

from __future__ import annotations

import copy
import math
import os
import random
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .action_mask import (
    ACTION_COUNT,
    HAND_SLOTS,
    POTION_SLOTS,
    SELECT_OPTION_SLOTS,
)
from .features import FEATURE_DIM, MAX_TOKENS, FastFeatureBatch, FeatureBatch, FeatureLimitError
from .model import EntityTokenTransformer, ModelConfig, hl_gauss_loss
from .observation import MAX_ALLIES, MAX_ENEMIES, ScreenKind

NEG_INF_MASK = -1e9


@dataclass(frozen=True)
class PPOConfig:
    rollout_steps: int = 128
    gamma: float = 0.9985
    gae_lambda: float = 0.95
    macro_micro_gae: bool = True
    macro_gae_lambda: float = 0.99
    combat_temperature: float = 1.0
    strategic_temperature: float = 1.0
    strategic_epsilon: float = 0.0
    max_mb_tokens: int = 98304
    ppo_epochs: int = 4
    minibatch_size: int = 64
    learning_rate: float = 3e-4
    min_learning_rate: float = 3e-5
    weight_decay: float = 1e-4
    clip_eps: float = 0.2
    value_clip_eps: float = 0.2
    vf_coef: float = 0.5
    aux_coef: float = 0.1
    ent_coef: float = 0.015
    ent_coef_final: float = 0.005
    strategic_ent_mult: float = 1.5
    confident_threshold: float = 0.92
    confident_keep_prob: float = 0.25
    kl_lr_target: float | None = None
    max_grad_norm: float = 0.5
    target_kl: float | None = 0.03
    ema_decay: float = 0.995
    use_bf16: bool = True
    max_vram_fraction: float = 0.75
    ppg_every: int = 16
    ppg_epochs: int = 4
    ppg_minibatch_size: int = 512
    ppg_beta_clone: float = 1.0
    ppg_replay_rollouts: int = 4

    def validate(self) -> None:
        if self.rollout_steps <= 0:
            raise ValueError("rollout_steps must be positive")
        if self.ppo_epochs <= 0:
            raise ValueError("ppo_epochs must be positive")
        if self.minibatch_size <= 0:
            raise ValueError("minibatch_size must be positive")
        if not 0.0 < self.gamma <= 1.0:
            raise ValueError("gamma must be in (0, 1]")
        if not 0.0 <= self.gae_lambda <= 1.0:
            raise ValueError("gae_lambda must be in [0, 1]")
        if not 0.0 < self.max_vram_fraction <= 0.95:
            raise ValueError("max_vram_fraction must be in (0, 0.95]")


@dataclass(frozen=True)
class VRAMStatus:
    device_name: str
    free_bytes: int
    total_bytes: int
    used_bytes: int
    allocated_bytes: int
    reserved_bytes: int
    used_fraction: float
    budget_bytes: int
    within_budget: bool


def check_vram_budget(
    device: torch.device,
    max_fraction: float = 0.75,
    *,
    enforce: bool = True,
) -> VRAMStatus | None:
    """Query CUDA memory via mem_get_info and enforce the VRAM safety cap."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    idx = device.index if device.index is not None else torch.cuda.current_device()
    free_bytes, total_bytes = torch.cuda.mem_get_info(idx)
    used_bytes = total_bytes - free_bytes
    allocated_bytes = torch.cuda.memory_allocated(idx)
    reserved_bytes = torch.cuda.memory_reserved(idx)
    budget_bytes = int(total_bytes * max_fraction)
    # If external Windows apps momentarily spike system-wide VRAM while our own allocation is small,
    # flush PyTorch's caching allocator before evaluating OOM risk.
    if allocated_bytes <= budget_bytes and used_bytes > int(total_bytes * 0.92):
        torch.cuda.empty_cache()
        free_bytes, total_bytes = torch.cuda.mem_get_info(idx)
        used_bytes = total_bytes - free_bytes
        allocated_bytes = torch.cuda.memory_allocated(idx)
        reserved_bytes = torch.cuda.memory_reserved(idx)
    used_fraction = used_bytes / max(total_bytes, 1)
    # Enforce strict per-process budget, and only abort for external VRAM pressure when <256 MiB remains.
    within_budget = (allocated_bytes <= budget_bytes) and (free_bytes >= 256 * 1024 * 1024)
    status = VRAMStatus(
        device_name=torch.cuda.get_device_name(idx),
        free_bytes=free_bytes,
        total_bytes=total_bytes,
        used_bytes=used_bytes,
        allocated_bytes=allocated_bytes,
        reserved_bytes=reserved_bytes,
        used_fraction=used_fraction,
        budget_bytes=budget_bytes,
        within_budget=within_budget,
    )
    if enforce and not within_budget:
        raise RuntimeError(
            f"VRAM budget exceeded on {status.device_name}: "
            f"allocated={allocated_bytes / (1024**2):.0f} MiB, "
            f"total_used={used_bytes / (1024**2):.0f} MiB / {total_bytes / (1024**2):.0f} MiB "
            f"(budget={budget_bytes / (1024**2):.0f} MiB)"
        )
    return status


_INFER_STAGE_MAX_B = 256
_INFER_STAGE_LOCAL = threading.local()


def _get_infer_stage() -> dict[str, np.ndarray]:
    stage: dict[str, np.ndarray] | None = getattr(_INFER_STAGE_LOCAL, "stage", None)
    if stage is None:
        stage = {
            "feat": np.zeros((_INFER_STAGE_MAX_B, MAX_TOKENS, FEATURE_DIM), dtype=np.float32),
            "type": np.zeros((_INFER_STAGE_MAX_B, MAX_TOKENS), dtype=np.int32),
            "prim": np.zeros((_INFER_STAGE_MAX_B, MAX_TOKENS), dtype=np.int32),
            "sec": np.zeros((_INFER_STAGE_MAX_B, MAX_TOKENS), dtype=np.int32),
            "tert": np.zeros((_INFER_STAGE_MAX_B, MAX_TOKENS), dtype=np.int32),
            "owner": np.zeros((_INFER_STAGE_MAX_B, MAX_TOKENS), dtype=np.int32),
            "slot": np.zeros((_INFER_STAGE_MAX_B, MAX_TOKENS), dtype=np.int32),
            "sub": np.zeros((_INFER_STAGE_MAX_B, MAX_TOKENS), dtype=np.int32),
            "tmask": np.zeros((_INFER_STAGE_MAX_B, MAX_TOKENS), dtype=np.bool_),
            "hand": np.full((_INFER_STAGE_MAX_B, HAND_SLOTS), -1, dtype=np.int64),
            "pot": np.full((_INFER_STAGE_MAX_B, POTION_SLOTS), -1, dtype=np.int64),
            "enemy": np.full((_INFER_STAGE_MAX_B, MAX_ENEMIES), -1, dtype=np.int64),
            "ally": np.full((_INFER_STAGE_MAX_B, MAX_ALLIES), -1, dtype=np.int64),
            "opt": np.full((_INFER_STAGE_MAX_B, SELECT_OPTION_SLOTS), -1, dtype=np.int64),
        }
        _INFER_STAGE_LOCAL.stage = stage
    return stage


def collate_feature_batches(
    batches: Sequence[FeatureBatch | FastFeatureBatch],
    action_masks: Sequence[Any] | None = None,
    *,
    device: torch.device | str = "cpu",
    pad_to_max_tokens: bool = False,
) -> dict[str, torch.Tensor]:
    """Pack FeatureBatch / FastFeatureBatch objects into dense tensors padded to batch max length."""
    if not batches:
        raise ValueError("batches must be non-empty")
    bsz = len(batches)
    max_len = MAX_TOKENS if pad_to_max_tokens else max(b.token_count for b in batches)
    if max_len <= 0 or max_len > MAX_TOKENS:
        raise FeatureLimitError(f"max token count {max_len} is outside [1, {MAX_TOKENS}]")

    dev = torch.device(device)
    reuse_stage = dev.type == "cuda" and bsz <= _INFER_STAGE_MAX_B
    if reuse_stage:
        st = _get_infer_stage()
        feat_np = st["feat"][:bsz, :max_len, :]
        type_np = st["type"][:bsz, :max_len]
        prim_np = st["prim"][:bsz, :max_len]
        sec_np = st["sec"][:bsz, :max_len]
        tert_np = st["tert"][:bsz, :max_len]
        owner_np = st["owner"][:bsz, :max_len]
        slot_np = st["slot"][:bsz, :max_len]
        sub_np = st["sub"][:bsz, :max_len]
        tmask_np = st["tmask"][:bsz, :max_len]
        hand_np = st["hand"][:bsz]
        pot_np = st["pot"][:bsz]
        enemy_np = st["enemy"][:bsz]
        ally_np = st["ally"][:bsz]
        opt_np = st["opt"][:bsz]
        # Zero padding tails only; valid prefix [0..n) is overwritten below.
        tmask_np.fill(False)
    else:
        feat_np = np.zeros((bsz, max_len, FEATURE_DIM), dtype=np.float32)
        type_np = np.zeros((bsz, max_len), dtype=np.int32)
        prim_np = np.zeros((bsz, max_len), dtype=np.int32)
        sec_np = np.zeros((bsz, max_len), dtype=np.int32)
        tert_np = np.zeros((bsz, max_len), dtype=np.int32)
        owner_np = np.zeros((bsz, max_len), dtype=np.int32)
        slot_np = np.zeros((bsz, max_len), dtype=np.int32)
        sub_np = np.zeros((bsz, max_len), dtype=np.int32)
        tmask_np = np.zeros((bsz, max_len), dtype=np.bool_)
        hand_np = np.full((bsz, HAND_SLOTS), -1, dtype=np.int64)
        pot_np = np.full((bsz, POTION_SLOTS), -1, dtype=np.int64)
        enemy_np = np.full((bsz, MAX_ENEMIES), -1, dtype=np.int64)
        ally_np = np.full((bsz, MAX_ALLIES), -1, dtype=np.int64)
        opt_np = np.full((bsz, SELECT_OPTION_SLOTS), -1, dtype=np.int64)

    for i, b in enumerate(batches):
        n = b.token_count
        if n <= 0 or n > MAX_TOKENS:
            raise FeatureLimitError(f"batch item {i} token_count {n} out of [1, {MAX_TOKENS}]")
        if isinstance(b, FastFeatureBatch):
            feat_np[i, :n, :] = b.token_features
        else:
            feat_np[i, :n, :] = np.asarray(b.token_features, dtype=np.float32)
        type_np[i, :n] = b.token_types
        prim_np[i, :n] = b.primary_ids
        sec_np[i, :n] = b.secondary_ids
        tert_np[i, :n] = b.tertiary_ids
        owner_np[i, :n] = b.owner_ids
        slot_np[i, :n] = b.slot_ids
        sub_np[i, :n] = b.subtype_ids
        tmask_np[i, :n] = True
        if reuse_stage and n < max_len:
            feat_np[i, n:, :] = 0.0
            type_np[i, n:] = 0
            prim_np[i, n:] = 0
            sec_np[i, n:] = 0
            tert_np[i, n:] = 0
            owner_np[i, n:] = 0
            slot_np[i, n:] = 0
            sub_np[i, n:] = 0
        hand_np[i] = b.hand_token_indices
        pot_np[i] = b.potion_token_indices
        enemy_np[i] = b.enemy_token_indices
        ally_np[i] = b.ally_token_indices
        opt_np[i] = b.option_token_indices

    # Avoid OS page-locking giant rollout tensors (>32 MiB): pin_memory() allocates a
    # second non-pageable host copy via cudaHostAlloc, which can OOM on Windows under
    # high worker concurrency while only saving a few milliseconds once per update.
    _PIN_MAX_BYTES = 32 * 1024 * 1024
    allow_pin = dev.type == "cuda" and (not reuse_stage) and bsz >= 128

    def _to_dev(arr: np.ndarray) -> torch.Tensor:
        if not arr.flags.c_contiguous:
            arr = np.ascontiguousarray(arr)
        t = torch.from_numpy(arr)
        if allow_pin and arr.nbytes <= _PIN_MAX_BYTES:
            try:
                t = t.pin_memory()
                return t.to(device=dev, non_blocking=True)
            except RuntimeError:
                pass
        return t.to(device=dev)

    out: dict[str, torch.Tensor] = {
        "token_features": _to_dev(feat_np),
        "token_type": _to_dev(type_np),
        "primary_id": _to_dev(prim_np),
        "secondary_id": _to_dev(sec_np),
        "tertiary_id": _to_dev(tert_np),
        "owner_id": _to_dev(owner_np),
        "slot_id": _to_dev(slot_np),
        "subtype_id": _to_dev(sub_np),
        "token_mask": _to_dev(tmask_np),
        "hand_token_idx": _to_dev(hand_np),
        "potion_token_idx": _to_dev(pot_np),
        "enemy_token_idx": _to_dev(enemy_np),
        "ally_token_idx": _to_dev(ally_np),
        "option_token_idx": _to_dev(opt_np),
    }
    if action_masks is not None:
        if len(action_masks) != bsz:
            raise ValueError("action_masks length must match batches length")
        if isinstance(action_masks[0], np.ndarray):
            amask_np = np.stack(action_masks, axis=0)
        else:
            amask_np = np.asarray(action_masks, dtype=np.bool_)
        if amask_np.shape != (bsz, ACTION_COUNT):
            raise ValueError(f"action_masks must have shape ({bsz}, {ACTION_COUNT})")
        out["action_mask"] = _to_dev(amask_np)
    return out


def masked_categorical_stats(
    logits: torch.Tensor,
    action_mask: torch.Tensor,
    actions: torch.Tensor | None = None,
    *,
    temperature: float | torch.Tensor = 1.0,
    epsilon: float | torch.Tensor = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Numerically stable float32 masked Categorical sampling / log_prob / entropy.

    Optional epsilon mixes uniform exploration over legal actions (on multi-action states
    only) with exact behavior log-probabilities so PPO importance ratios start at 1.0.
    Returns (actions, log_probs, entropy).
    """
    mask = action_mask.to(torch.bool)
    if not bool(mask.any(dim=-1).all()):
        raise ValueError("every state must have at least one legal action")

    logits_f32 = logits.float()
    if isinstance(temperature, torch.Tensor):
        temp_t = temperature.to(device=logits_f32.device, dtype=torch.float32)
        if temp_t.ndim == 1:
            temp_t = temp_t.unsqueeze(-1)
        if not bool((temp_t > 0.0).all()):
            raise ValueError("temperature must be positive")
        logits_f32 = logits_f32 / temp_t
    elif temperature != 1.0:
        if temperature <= 0.0:
            raise ValueError("temperature must be positive")
        logits_f32 = logits_f32 / temperature

    # Replace illegal entries with -inf for exact log_softmax normalization.
    safe_logits = torch.where(mask, logits_f32, torch.full_like(logits_f32, float("-inf")))
    log_probs_all = F.log_softmax(safe_logits, dim=-1)
    probs = torch.exp(log_probs_all)
    probs = torch.where(mask, probs, torch.zeros_like(probs))

    # Entropy over legal actions only: -sum_{legal} p * log(p)
    neg_p_log_p = torch.where(
        mask & (probs > 0.0),
        -probs * log_probs_all,
        torch.zeros_like(probs),
    )
    entropy = neg_p_log_p.sum(dim=-1)

    use_eps = isinstance(epsilon, torch.Tensor) or float(epsilon) > 0.0
    if use_eps:
        if isinstance(epsilon, torch.Tensor):
            eps_t = epsilon.to(device=logits_f32.device, dtype=torch.float32)
            if eps_t.ndim == 1:
                eps_t = eps_t.unsqueeze(-1)
        else:
            eps_t = torch.full(
                (logits_f32.shape[0], 1), float(epsilon), device=logits_f32.device, dtype=torch.float32
            )
        eps_t = eps_t.clamp(0.0, 0.5)
        n_legal = mask.sum(dim=-1, keepdim=True).float().clamp_min(1.0)
        eps_eff = torch.where(n_legal > 1.5, eps_t, torch.zeros_like(eps_t))
        uniform_probs = torch.where(mask, 1.0 / n_legal, torch.zeros_like(probs))
        sample_probs = (1.0 - eps_eff) * probs + eps_eff * uniform_probs
        if actions is None:
            actions = torch.distributions.Categorical(probs=sample_probs).sample()
        chosen_prob = sample_probs.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
        chosen_log_prob = torch.log(chosen_prob.clamp_min(1e-12))
        return actions, chosen_log_prob, entropy

    if actions is None:
        dist = torch.distributions.Categorical(probs=probs)
        actions = dist.sample()

    chosen_log_prob = log_probs_all.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
    return actions, chosen_log_prob, entropy


_SEQ_TENSOR_KEYS = frozenset(
    {
        "token_features",
        "token_type",
        "primary_id",
        "secondary_id",
        "tertiary_id",
        "owner_id",
        "slot_id",
        "subtype_id",
        "token_mask",
    }
)


def _length_bucketed_minibatches(
    token_counts: np.ndarray,
    mb_size: int,
    *,
    max_mb_tokens: int | None = None,
    noise_scale: float = 8.0,
) -> list[np.ndarray]:
    """Partition sample indices into length-grouped minibatches with optional padded-token budget.

    Preserves SGD mixing across epochs while slashing O(L^2) attention padding FLOPs & preventing
    late-game long-deck minibatches from exceeding VRAM into WDDM shared system RAM.
    """
    n = int(len(token_counts))
    if n == 0:
        return []
    mb = max(1, int(mb_size))
    jitter = np.random.uniform(-noise_scale, noise_scale, size=n).astype(np.float32)
    order = np.argsort(token_counts.astype(np.float32) + jitter, kind="mergesort")
    if max_mb_tokens is None or max_mb_tokens <= 0:
        batches = [order[start : start + mb] for start in range(0, n, mb)]
    else:
        budget = int(max_mb_tokens)
        batches = []
        start = 0
        while start < n:
            cur_max_len = int(token_counts[order[start]])
            end = start + 1
            limit = min(n, start + mb)
            while end < limit:
                cand_max = max(cur_max_len, int(token_counts[order[end]]))
                if (end - start + 1) * cand_max > budget:
                    break
                cur_max_len = cand_max
                end += 1
            batches.append(order[start:end])
            start = end
    random.shuffle(batches)
    return batches


def _slice_trimmed_batch(
    all_inputs: dict[str, torch.Tensor],
    idx_t: torch.Tensor,
    max_len: int,
    *,
    device: torch.device | None = None,
) -> dict[str, torch.Tensor]:
    """Index minibatch rows and trim sequence tensors to the minibatch's local max token length."""
    out: dict[str, torch.Tensor] = {}
    for k, v in all_inputs.items():
        sliced = v[idx_t, :max_len] if k in _SEQ_TENSOR_KEYS else v[idx_t]
        if device is not None and sliced.device != device:
            sliced = sliced.to(device=device, non_blocking=True)
        out[k] = sliced
    return out


class PopArtNormalizer:
    """Preserving Outputs Precisely while Adaptively Rescaling Targets (van Hasselt et al., 2016).

    Keeps value_head gradients O(1) across Act 1 / Act 2 / Act 3 return scales while keeping
    unnormalized value predictions invariant on every stat update and foldable into .s2m export.
    """

    def __init__(
        self,
        *,
        mean: float = 0.0,
        std: float = 1.0,
        beta: float = 0.05,
        min_std: float = 1e-2,
        max_std: float = 1e3,
        initialized: bool = False,
    ) -> None:
        self.mean = float(mean)
        self.std = float(max(min_std, min(max_std, std)))
        self.second_moment = self.mean * self.mean + self.std * self.std
        self.beta = float(beta)
        self.min_std = float(min_std)
        self.max_std = float(max_std)
        self.initialized = bool(initialized)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.std + self.mean

    @torch.no_grad()
    def update_and_preserve(
        self,
        returns: np.ndarray | torch.Tensor,
        value_head: nn.Linear,
        *,
        extra_heads: Sequence[nn.Linear] | None = None,
    ) -> None:
        if isinstance(returns, torch.Tensor):
            arr = returns.detach().float().cpu().numpy()
        else:
            arr = np.asarray(returns, dtype=np.float32)
        if arr.size == 0:
            return

        old_mean = self.mean
        old_std = self.std

        batch_mean = float(np.mean(arr))
        batch_sq = float(np.mean(arr * arr))

        if not self.initialized:
            new_mean = batch_mean
            new_sq = batch_sq
            self.initialized = True
        else:
            b = self.beta
            new_mean = (1.0 - b) * self.mean + b * batch_mean
            new_sq = (1.0 - b) * self.second_moment + b * batch_sq

        new_var = max(new_sq - new_mean * new_mean, self.min_std * self.min_std)
        new_std = float(max(self.min_std, min(self.max_std, math.sqrt(new_var))))

        self.mean = new_mean
        self.second_moment = new_sq
        self.std = new_std

        scale = old_std / new_std
        bias_shift = (old_mean - new_mean) / new_std
        heads: list[nn.Linear] = [value_head]
        if extra_heads:
            heads.extend(extra_heads)
        for head in heads:
            # Linear output preservation only applies to scalar (1-output) value heads;
            # HL-Gauss distributional heads output softmax logits over fixed normalized bins.
            if head.out_features != 1:
                continue
            head.weight.mul_(scale)
            if head.bias is not None:
                head.bias.mul_(scale).add_(bias_shift)

    @torch.no_grad()
    def fold_into_linear(self, value_head: nn.Linear) -> None:
        """Fold (mean, std) into scalar value_head so exported .s2m outputs true unnormalized values."""
        if value_head.out_features != 1:
            return
        value_head.weight.mul_(self.std)
        if value_head.bias is not None:
            value_head.bias.mul_(self.std).add_(self.mean)

    def state_dict(self) -> dict[str, Any]:
        return {
            "mean": self.mean,
            "std": self.std,
            "second_moment": self.second_moment,
            "beta": self.beta,
            "min_std": self.min_std,
            "max_std": self.max_std,
            "initialized": self.initialized,
        }

    @classmethod
    def from_state_dict(cls, data: dict[str, Any]) -> "PopArtNormalizer":
        obj = cls(
            mean=float(data.get("mean", 0.0)),
            std=float(data.get("std", 1.0)),
            beta=float(data.get("beta", 0.05)),
            min_std=float(data.get("min_std", 1e-2)),
            max_std=float(data.get("max_std", 1e3)),
            initialized=bool(data.get("initialized", True)),
        )
        if "second_moment" in data:
            obj.second_moment = float(data["second_moment"])
        return obj


@torch.inference_mode()
def select_actions(
    model: EntityTokenTransformer,
    batches: Sequence[FeatureBatch],
    action_masks: Sequence[Sequence[bool]],
    *,
    device: torch.device,
    use_bf16: bool = True,
    greedy: bool = False,
    temperature: float = 1.0,
    combat_temperature: float = 1.0,
    strategic_temperature: float | None = None,
    strategic_epsilon: float = 0.0,
    popart: PopArtNormalizer | None = None,
    return_max_probs: bool = False,
) -> tuple[np.ndarray, ...]:
    """Run batched inference to select actions, log_probs, state values (and optional state-only max_probs)."""
    was_training = model.training
    model.eval()
    try:
        inputs = collate_feature_batches(batches, action_masks, device=device)
        amask = inputs.pop("action_mask")
        autocast_enabled = use_bf16 and device.type == "cuda"
        with torch.amp.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=autocast_enabled,
        ):
            pv = model(**inputs, action_mask=amask)

        safe_logits = torch.where(
            amask, pv.logits.float(), torch.full_like(pv.logits.float(), float("-inf"))
        )
        strat_temp = temperature if strategic_temperature is None else strategic_temperature
        is_combat = inputs["subtype_id"][:, 0] == int(ScreenKind.COMBAT)
        eff_temp: float | torch.Tensor = temperature
        if not greedy and (combat_temperature != temperature or strat_temp != temperature):
            if combat_temperature <= 0.0 or strat_temp <= 0.0:
                raise ValueError("combat_temperature and strategic_temperature must be positive")
            eff_temp = torch.where(
                is_combat,
                torch.full((len(batches),), float(combat_temperature), device=device, dtype=torch.float32),
                torch.full((len(batches),), float(strat_temp), device=device, dtype=torch.float32),
            )
        eff_eps: float | torch.Tensor = 0.0
        if not greedy and strategic_epsilon > 0.0:
            eff_eps = torch.where(
                is_combat,
                torch.zeros((len(batches),), device=device, dtype=torch.float32),
                torch.full((len(batches),), float(strategic_epsilon), device=device, dtype=torch.float32),
            )

        if greedy:
            actions = safe_logits.argmax(dim=-1)
            _, log_probs, _ = masked_categorical_stats(
                pv.logits, amask, actions=actions, temperature=1.0
            )
        else:
            actions, log_probs, _ = masked_categorical_stats(
                pv.logits, amask, actions=None, temperature=eff_temp, epsilon=eff_eps
            )

        vals = pv.value.float()
        if popart is not None:
            vals = popart.denormalize(vals)
        actions_np = actions.cpu().numpy().astype(np.int64)
        log_probs_np = log_probs.cpu().numpy().astype(np.float32)
        vals_np = vals.cpu().numpy().astype(np.float32)
        if return_max_probs:
            if greedy:
                probs_all = F.softmax(safe_logits, dim=-1)
            elif isinstance(eff_temp, torch.Tensor):
                probs_all = F.softmax(safe_logits / eff_temp.unsqueeze(-1), dim=-1)
            else:
                probs_all = F.softmax(safe_logits / eff_temp, dim=-1)
            max_probs_np = probs_all.max(dim=-1).values.cpu().numpy().astype(np.float32)
            return actions_np, log_probs_np, vals_np, max_probs_np
        return actions_np, log_probs_np, vals_np
    finally:
        if was_training:
            model.train()


def _compute_trajectory_gae(
    vals: np.ndarray,
    rews: np.ndarray,
    terms: np.ndarray,
    truncs: np.ndarray,
    last_val: float,
    *,
    gamma: float,
    gae_lambda: float,
    in_combat: np.ndarray | None = None,
    macro_micro: bool = False,
    macro_gae_lambda: float = 0.99,
) -> np.ndarray:
    """Compute exact flat or Semi-MDP Macro/Micro GAE for one worker's contiguous trajectory."""
    n = int(len(vals))
    adv = np.zeros((n,), dtype=np.float32)
    if n == 0:
        return adv

    use_mm = (
        macro_micro
        and in_combat is not None
        and bool(in_combat.any())
        and not bool(in_combat.all())
    )
    if not use_mm:
        last_gae = 0.0
        for t in reversed(range(n)):
            next_v = float(last_val) if t == n - 1 else float(vals[t + 1])
            done = bool(terms[t] or truncs[t])
            non_terminal = 0.0 if terms[t] else 1.0
            non_done = 0.0 if done else 1.0
            bootstrap_v = float(vals[t]) if (truncs[t] and not terms[t]) else next_v
            delta = float(rews[t]) + gamma * bootstrap_v * non_terminal - float(vals[t])
            last_gae = delta + gamma * gae_lambda * non_done * last_gae
            adv[t] = last_gae
        return adv

    assert in_combat is not None
    # 1. Micro stream (in-combat steps): per-combat GAE whose trace stops at the end of each combat,
    #    bootstrapping V of the first post-combat state (or 0 if defeated in combat).
    micro_gae = 0.0
    for t in reversed(range(n)):
        if not in_combat[t]:
            micro_gae = 0.0
            continue
        next_v = float(last_val) if t == n - 1 else float(vals[t + 1])
        done = bool(terms[t] or truncs[t])
        non_terminal = 0.0 if terms[t] else 1.0
        bootstrap_v = float(vals[t]) if (truncs[t] and not terms[t]) else next_v
        delta = float(rews[t]) + gamma * bootstrap_v * non_terminal - float(vals[t])
        continues_combat = (t < n - 1) and (not done) and bool(in_combat[t + 1])
        micro_gae = delta + (gamma * gae_lambda * micro_gae if continues_combat else 0.0)
        adv[t] = micro_gae

    # 2. Macro stream (out-of-combat strategic steps): Semi-MDP option GAE spanning across entire
    #    combats so boss/victory credit flows directly back to early card/relic/map choices.
    macro_indices = [t for t in range(n) if not in_combat[t]]
    macro_gae = 0.0
    for m in reversed(range(len(macro_indices))):
        t = macro_indices[m]
        next_macro = macro_indices[m + 1] if m + 1 < len(macro_indices) else n

        # Accumulate discounted option return until next_macro, terminal/truncation, or rollout end.
        opt_return = 0.0
        g_pow = 1.0
        ended_term = False
        ended_trunc = False
        end_k = next_macro - 1
        for k in range(t, next_macro):
            opt_return += g_pow * float(rews[k])
            g_pow *= gamma
            if terms[k]:
                ended_term = True
                end_k = k
                break
            if truncs[k]:
                ended_trunc = True
                end_k = k
                break

        if ended_term:
            delta = opt_return - float(vals[t])
            macro_gae = delta
        elif ended_trunc:
            delta = opt_return + g_pow * float(vals[end_k]) - float(vals[t])
            macro_gae = delta
        elif next_macro == n:
            delta = opt_return + g_pow * float(last_val) - float(vals[t])
            macro_gae = delta
        else:
            delta = opt_return + g_pow * float(vals[next_macro]) - float(vals[t])
            macro_gae = delta + g_pow * macro_gae_lambda * macro_gae
        adv[t] = macro_gae

    return adv


class RolloutBuffer:
    """On-policy rollout storage for T steps across N parallel workers."""

    def __init__(self, rollout_steps: int, num_workers: int) -> None:
        self.rollout_steps = rollout_steps
        self.num_workers = num_workers
        self.ptr = 0

        self.features: list[list[FeatureBatch]] = []
        self.action_masks: list[list[tuple[bool, ...]]] = []
        self.actions = np.zeros((rollout_steps, num_workers), dtype=np.int64)
        self.log_probs = np.zeros((rollout_steps, num_workers), dtype=np.float32)
        self.values = np.zeros((rollout_steps, num_workers), dtype=np.float32)
        self.rewards = np.zeros((rollout_steps, num_workers), dtype=np.float32)
        self.terminated = np.zeros((rollout_steps, num_workers), dtype=np.bool_)
        self.truncated = np.zeros((rollout_steps, num_workers), dtype=np.bool_)
        self.floors = np.zeros((rollout_steps, num_workers), dtype=np.int32)
        self.in_combat = np.zeros((rollout_steps, num_workers), dtype=np.bool_)
        self.combat_cleared = np.zeros((rollout_steps, num_workers), dtype=np.bool_)
        self.post_hp_ratios = np.zeros((rollout_steps, num_workers), dtype=np.float32)
        self.victory = np.zeros((rollout_steps, num_workers), dtype=np.bool_)
        self.final_floors = np.zeros((rollout_steps, num_workers), dtype=np.int32)
        self.max_probs = np.zeros((rollout_steps, num_workers), dtype=np.float32)

        self.advantages = np.zeros((rollout_steps, num_workers), dtype=np.float32)
        self.returns = np.zeros((rollout_steps, num_workers), dtype=np.float32)
        self.aux_win_targets = np.zeros((rollout_steps, num_workers), dtype=np.float32)
        self.aux_win_masks = np.zeros((rollout_steps, num_workers), dtype=np.float32)
        self.aux_post_hp_targets = np.zeros((rollout_steps, num_workers), dtype=np.float32)
        self.aux_post_hp_masks = np.zeros((rollout_steps, num_workers), dtype=np.float32)
        self.aux_rem_floors_targets = np.zeros((rollout_steps, num_workers), dtype=np.float32)
        self.aux_rem_floors_masks = np.zeros((rollout_steps, num_workers), dtype=np.float32)

    def reset(self) -> None:
        self.ptr = 0
        self.features.clear()
        self.action_masks.clear()

    def add(
        self,
        features: list[FeatureBatch],
        action_masks: list[tuple[bool, ...]],
        actions: np.ndarray,
        log_probs: np.ndarray,
        values: np.ndarray,
        rewards: Sequence[float],
        terminated: Sequence[bool],
        truncated: Sequence[bool],
        *,
        floors: Sequence[int] | None = None,
        in_combat: Sequence[bool] | None = None,
        combat_cleared: Sequence[bool] | None = None,
        post_hp_ratios: Sequence[float] | None = None,
        victory: Sequence[bool] | None = None,
        final_floors: Sequence[int] | None = None,
        max_probs: Sequence[float] | None = None,
    ) -> None:
        if self.ptr >= self.rollout_steps:
            raise RuntimeError("RolloutBuffer is full")
        self.features.append(list(features))
        self.action_masks.append(list(action_masks))
        self.actions[self.ptr] = actions
        self.log_probs[self.ptr] = log_probs
        self.values[self.ptr] = values
        self.rewards[self.ptr] = np.asarray(rewards, dtype=np.float32)
        self.terminated[self.ptr] = np.asarray(terminated, dtype=np.bool_)
        self.truncated[self.ptr] = np.asarray(truncated, dtype=np.bool_)
        if floors is not None:
            self.floors[self.ptr] = np.asarray(floors, dtype=np.int32)
        else:
            self.floors[self.ptr] = 0
        if in_combat is not None:
            self.in_combat[self.ptr] = np.asarray(in_combat, dtype=np.bool_)
        else:
            self.in_combat[self.ptr] = False
        if combat_cleared is not None:
            self.combat_cleared[self.ptr] = np.asarray(combat_cleared, dtype=np.bool_)
        else:
            self.combat_cleared[self.ptr] = False
        if post_hp_ratios is not None:
            self.post_hp_ratios[self.ptr] = np.asarray(post_hp_ratios, dtype=np.float32)
        else:
            self.post_hp_ratios[self.ptr] = 0.0
        if victory is not None:
            self.victory[self.ptr] = np.asarray(victory, dtype=np.bool_)
        else:
            self.victory[self.ptr] = False
        if final_floors is not None:
            self.final_floors[self.ptr] = np.asarray(final_floors, dtype=np.int32)
        else:
            self.final_floors[self.ptr] = 0
        if max_probs is not None:
            self.max_probs[self.ptr] = np.asarray(max_probs, dtype=np.float32)
        else:
            self.max_probs[self.ptr] = 0.0
        self.ptr += 1

    def compute_gae(
        self,
        last_values: np.ndarray,
        *,
        gamma: float,
        gae_lambda: float,
        macro_micro: bool = False,
        macro_gae_lambda: float = 0.99,
    ) -> None:
        if self.ptr != self.rollout_steps:
            raise RuntimeError(
                f"compute_gae called with ptr={self.ptr}, expected {self.rollout_steps}"
            )
        for w in range(self.num_workers):
            self.advantages[:, w] = _compute_trajectory_gae(
                self.values[:, w],
                self.rewards[:, w],
                self.terminated[:, w],
                self.truncated[:, w],
                float(last_values[w]),
                gamma=gamma,
                gae_lambda=gae_lambda,
                in_combat=self.in_combat[:, w],
                macro_micro=macro_micro,
                macro_gae_lambda=macro_gae_lambda,
            )
        self.returns = self.advantages + self.values
        self._compute_aux_targets()

    def _compute_aux_targets(self) -> None:
        self.aux_win_targets.fill(0.0)
        self.aux_win_masks.fill(0.0)
        self.aux_post_hp_targets.fill(0.0)
        self.aux_post_hp_masks.fill(0.0)
        self.aux_rem_floors_targets.fill(0.0)
        self.aux_rem_floors_masks.fill(0.0)

        for w in range(self.num_workers):
            has_term = False
            ep_win = 0.0
            ep_final_floor = 0
            has_combat_hp = False
            combat_hp = 0.0
            for t in reversed(range(self.rollout_steps)):
                if self.terminated[t, w]:
                    has_term = True
                    ep_win = 1.0 if self.victory[t, w] else 0.0
                    ep_final_floor = int(self.final_floors[t, w])
                    if self.in_combat[t, w]:
                        has_combat_hp = True
                        combat_hp = float(self.post_hp_ratios[t, w])
                    else:
                        has_combat_hp = False
                elif self.truncated[t, w]:
                    has_term = False
                    has_combat_hp = False

                if self.combat_cleared[t, w]:
                    has_combat_hp = True
                    combat_hp = float(self.post_hp_ratios[t, w])
                elif not self.in_combat[t, w]:
                    has_combat_hp = False

                if has_term:
                    self.aux_win_targets[t, w] = ep_win
                    self.aux_win_masks[t, w] = 1.0
                    rem = max(0.0, min(1.0, (ep_final_floor - int(self.floors[t, w])) / 60.0))
                    self.aux_rem_floors_targets[t, w] = rem
                    self.aux_rem_floors_masks[t, w] = 1.0
                if has_combat_hp and self.in_combat[t, w]:
                    self.aux_post_hp_targets[t, w] = max(0.0, min(1.0, combat_hp))
                    self.aux_post_hp_masks[t, w] = 1.0

    def flatten_aux(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return (
            self.aux_win_targets.reshape(-1),
            self.aux_win_masks.reshape(-1),
            self.aux_post_hp_targets.reshape(-1),
            self.aux_post_hp_masks.reshape(-1),
            self.aux_rem_floors_targets.reshape(-1),
            self.aux_rem_floors_masks.reshape(-1),
        )

    def flatten_max_probs(self) -> np.ndarray:
        return self.max_probs.reshape(-1)

    def flatten(
        self,
    ) -> tuple[
        list[FeatureBatch],
        list[tuple[bool, ...]],
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        flat_features = [f for step in self.features for f in step]
        flat_masks = [m for step in self.action_masks for m in step]
        return (
            flat_features,
            flat_masks,
            self.actions.reshape(-1),
            self.log_probs.reshape(-1),
            self.values.reshape(-1),
            self.advantages.reshape(-1),
            self.returns.reshape(-1),
        )


class VariableRolloutBuffer:
    """On-policy rollout buffer for decoupled async per-worker trajectories.

    Each worker collects a contiguous temporal trajectory of variable length T_w
    under the same policy weights. GAE is computed independently per worker so
    fast workers never stall waiting for a resetting straggler while keeping
    on-policy GAE & PPO math 100% exact.
    """

    def __init__(self, num_workers: int) -> None:
        self.num_workers = num_workers
        self.worker_features: list[list[FeatureBatch]] = [[] for _ in range(num_workers)]
        self.worker_masks: list[list[tuple[bool, ...]]] = [[] for _ in range(num_workers)]
        self.worker_actions: list[list[int]] = [[] for _ in range(num_workers)]
        self.worker_log_probs: list[list[float]] = [[] for _ in range(num_workers)]
        self.worker_values: list[list[float]] = [[] for _ in range(num_workers)]
        self.worker_rewards: list[list[float]] = [[] for _ in range(num_workers)]
        self.worker_terminated: list[list[bool]] = [[] for _ in range(num_workers)]
        self.worker_truncated: list[list[bool]] = [[] for _ in range(num_workers)]
        self.worker_floors: list[list[int]] = [[] for _ in range(num_workers)]
        self.worker_in_combat: list[list[bool]] = [[] for _ in range(num_workers)]
        self.worker_combat_cleared: list[list[bool]] = [[] for _ in range(num_workers)]
        self.worker_post_hp_ratios: list[list[float]] = [[] for _ in range(num_workers)]
        self.worker_victory: list[list[bool]] = [[] for _ in range(num_workers)]
        self.worker_final_floors: list[list[int]] = [[] for _ in range(num_workers)]
        self.worker_max_probs: list[list[float]] = [[] for _ in range(num_workers)]
        self._flat_advantages: np.ndarray = np.empty((0,), dtype=np.float32)
        self._flat_returns: np.ndarray = np.empty((0,), dtype=np.float32)
        self._flat_aux_win_t: np.ndarray = np.empty((0,), dtype=np.float32)
        self._flat_aux_win_m: np.ndarray = np.empty((0,), dtype=np.float32)
        self._flat_aux_hp_t: np.ndarray = np.empty((0,), dtype=np.float32)
        self._flat_aux_hp_m: np.ndarray = np.empty((0,), dtype=np.float32)
        self._flat_aux_fl_t: np.ndarray = np.empty((0,), dtype=np.float32)
        self._flat_aux_fl_m: np.ndarray = np.empty((0,), dtype=np.float32)

    def reset(self) -> None:
        for w in range(self.num_workers):
            self.worker_features[w].clear()
            self.worker_masks[w].clear()
            self.worker_actions[w].clear()
            self.worker_log_probs[w].clear()
            self.worker_values[w].clear()
            self.worker_rewards[w].clear()
            self.worker_terminated[w].clear()
            self.worker_truncated[w].clear()
            self.worker_floors[w].clear()
            self.worker_in_combat[w].clear()
            self.worker_combat_cleared[w].clear()
            self.worker_post_hp_ratios[w].clear()
            self.worker_victory[w].clear()
            self.worker_final_floors[w].clear()
            self.worker_max_probs[w].clear()
        self._flat_advantages = np.empty((0,), dtype=np.float32)
        self._flat_returns = np.empty((0,), dtype=np.float32)
        self._flat_aux_win_t = np.empty((0,), dtype=np.float32)
        self._flat_aux_win_m = np.empty((0,), dtype=np.float32)
        self._flat_aux_hp_t = np.empty((0,), dtype=np.float32)
        self._flat_aux_hp_m = np.empty((0,), dtype=np.float32)
        self._flat_aux_fl_t = np.empty((0,), dtype=np.float32)
        self._flat_aux_fl_m = np.empty((0,), dtype=np.float32)

    def add_step(
        self,
        worker_slot: int,
        *,
        feature: FeatureBatch,
        action_mask: tuple[bool, ...],
        action: int,
        log_prob: float,
        value: float,
        reward: float,
        terminated: bool,
        truncated: bool,
        floor: int = 0,
        in_combat: bool = False,
        combat_cleared: bool = False,
        post_hp_ratio: float = 0.0,
        victory: bool = False,
        final_floor: int = 0,
        max_prob: float = 0.0,
    ) -> None:
        self.worker_features[worker_slot].append(feature)
        self.worker_masks[worker_slot].append(action_mask)
        self.worker_actions[worker_slot].append(int(action))
        self.worker_log_probs[worker_slot].append(float(log_prob))
        self.worker_values[worker_slot].append(float(value))
        self.worker_rewards[worker_slot].append(float(reward))
        self.worker_terminated[worker_slot].append(bool(terminated))
        self.worker_truncated[worker_slot].append(bool(truncated))
        self.worker_floors[worker_slot].append(int(floor))
        self.worker_in_combat[worker_slot].append(bool(in_combat))
        self.worker_combat_cleared[worker_slot].append(bool(combat_cleared))
        self.worker_post_hp_ratios[worker_slot].append(float(post_hp_ratio))
        self.worker_victory[worker_slot].append(bool(victory))
        self.worker_final_floors[worker_slot].append(int(final_floor))
        self.worker_max_probs[worker_slot].append(float(max_prob))

    def compute_gae(
        self,
        last_values: np.ndarray,
        *,
        gamma: float,
        gae_lambda: float,
        macro_micro: bool = False,
        macro_gae_lambda: float = 0.99,
    ) -> None:
        adv_chunks: list[np.ndarray] = []
        ret_chunks: list[np.ndarray] = []
        win_t_chunks: list[np.ndarray] = []
        win_m_chunks: list[np.ndarray] = []
        hp_t_chunks: list[np.ndarray] = []
        hp_m_chunks: list[np.ndarray] = []
        fl_t_chunks: list[np.ndarray] = []
        fl_m_chunks: list[np.ndarray] = []
        for w in range(self.num_workers):
            n = len(self.worker_actions[w])
            if n == 0:
                continue
            vals = np.asarray(self.worker_values[w], dtype=np.float32)
            rews = np.asarray(self.worker_rewards[w], dtype=np.float32)
            terms = np.asarray(self.worker_terminated[w], dtype=np.bool_)
            truncs = np.asarray(self.worker_truncated[w], dtype=np.bool_)
            in_cb_np = np.asarray(self.worker_in_combat[w], dtype=np.bool_)
            floors = self.worker_floors[w]
            in_cb = self.worker_in_combat[w]
            cb_clr = self.worker_combat_cleared[w]
            post_hp = self.worker_post_hp_ratios[w]
            vics = self.worker_victory[w]
            fin_fl = self.worker_final_floors[w]

            adv = _compute_trajectory_gae(
                vals,
                rews,
                terms,
                truncs,
                float(last_values[w]),
                gamma=gamma,
                gae_lambda=gae_lambda,
                in_combat=in_cb_np,
                macro_micro=macro_micro,
                macro_gae_lambda=macro_gae_lambda,
            )
            win_t = np.zeros((n,), dtype=np.float32)
            win_m = np.zeros((n,), dtype=np.float32)
            hp_t = np.zeros((n,), dtype=np.float32)
            hp_m = np.zeros((n,), dtype=np.float32)
            fl_t = np.zeros((n,), dtype=np.float32)
            fl_m = np.zeros((n,), dtype=np.float32)

            has_term = False
            ep_win = 0.0
            ep_final_floor = 0
            has_combat_hp = False
            combat_hp = 0.0
            for t in reversed(range(n)):
                if terms[t]:
                    has_term = True
                    ep_win = 1.0 if vics[t] else 0.0
                    ep_final_floor = int(fin_fl[t])
                    if in_cb[t]:
                        has_combat_hp = True
                        combat_hp = float(post_hp[t])
                    else:
                        has_combat_hp = False
                elif truncs[t]:
                    has_term = False
                    has_combat_hp = False

                if cb_clr[t]:
                    has_combat_hp = True
                    combat_hp = float(post_hp[t])
                elif not in_cb[t]:
                    has_combat_hp = False

                if has_term:
                    win_t[t] = ep_win
                    win_m[t] = 1.0
                    fl_t[t] = max(0.0, min(1.0, (ep_final_floor - int(floors[t])) / 60.0))
                    fl_m[t] = 1.0
                if has_combat_hp and in_cb[t]:
                    hp_t[t] = max(0.0, min(1.0, combat_hp))
                    hp_m[t] = 1.0

            adv_chunks.append(adv)
            ret_chunks.append(adv + vals)
            win_t_chunks.append(win_t)
            win_m_chunks.append(win_m)
            hp_t_chunks.append(hp_t)
            hp_m_chunks.append(hp_m)
            fl_t_chunks.append(fl_t)
            fl_m_chunks.append(fl_m)
        if not adv_chunks:
            raise RuntimeError("VariableRolloutBuffer is empty")
        self._flat_advantages = np.concatenate(adv_chunks, axis=0)
        self._flat_returns = np.concatenate(ret_chunks, axis=0)
        self._flat_aux_win_t = np.concatenate(win_t_chunks, axis=0)
        self._flat_aux_win_m = np.concatenate(win_m_chunks, axis=0)
        self._flat_aux_hp_t = np.concatenate(hp_t_chunks, axis=0)
        self._flat_aux_hp_m = np.concatenate(hp_m_chunks, axis=0)
        self._flat_aux_fl_t = np.concatenate(fl_t_chunks, axis=0)
        self._flat_aux_fl_m = np.concatenate(fl_m_chunks, axis=0)

    def flatten_aux(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return (
            self._flat_aux_win_t,
            self._flat_aux_win_m,
            self._flat_aux_hp_t,
            self._flat_aux_hp_m,
            self._flat_aux_fl_t,
            self._flat_aux_fl_m,
        )

    def flatten_max_probs(self) -> np.ndarray:
        flat_mp: list[float] = []
        for w in range(self.num_workers):
            flat_mp.extend(self.worker_max_probs[w])
        return np.asarray(flat_mp, dtype=np.float32)

    def flatten(
        self,
    ) -> tuple[
        list[FeatureBatch],
        list[tuple[bool, ...]],
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        flat_features: list[FeatureBatch] = []
        flat_masks: list[tuple[bool, ...]] = []
        flat_actions: list[int] = []
        flat_log_probs: list[float] = []
        flat_values: list[float] = []
        for w in range(self.num_workers):
            flat_features.extend(self.worker_features[w])
            flat_masks.extend(self.worker_masks[w])
            flat_actions.extend(self.worker_actions[w])
            flat_log_probs.extend(self.worker_log_probs[w])
            flat_values.extend(self.worker_values[w])
        return (
            flat_features,
            flat_masks,
            np.asarray(flat_actions, dtype=np.int64),
            np.asarray(flat_log_probs, dtype=np.float32),
            np.asarray(flat_values, dtype=np.float32),
            self._flat_advantages,
            self._flat_returns,
        )


class ExponentialMovingAverage:
    """Maintains an EMA shadow copy of model parameters for stable evaluation & export."""

    def __init__(self, model: nn.Module, decay: float = 0.995) -> None:
        if not 0.0 <= decay < 1.0:
            raise ValueError("EMA decay must be in [0, 1)")
        self.decay = decay
        self.shadow: nn.Module = copy.deepcopy(model)
        self.shadow.eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        for sp, mp in zip(self.shadow.parameters(), model.parameters()):
            sp.data.mul_(d).add_(mp.data, alpha=1.0 - d)
        for sb, mb in zip(self.shadow.buffers(), model.buffers()):
            sb.data.copy_(mb.data)

    def state_dict(self) -> dict[str, Any]:
        return self.shadow.state_dict()

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.shadow.load_state_dict(state_dict)


@dataclass(frozen=True)
class PPOUpdateMetrics:
    policy_loss: float
    value_loss: float
    entropy: float
    total_loss: float
    approx_kl: float
    clip_fraction: float
    grad_norm: float
    explained_variance: float
    epochs_run: int
    aux_loss: float = 0.0
    kept_fraction: float = 1.0
    combat_entropy: float = 0.0
    strategic_entropy: float = 0.0
    reward_entropy: float = 0.0
    rest_entropy: float = 0.0


def ppo_update(
    model: EntityTokenTransformer,
    optimizer: torch.optim.Optimizer,
    buffer: RolloutBuffer | VariableRolloutBuffer,
    config: PPOConfig,
    *,
    device: torch.device,
    ent_coef: float | None = None,
    ema: ExponentialMovingAverage | None = None,
    popart: PopArtNormalizer | None = None,
) -> PPOUpdateMetrics:
    """Run clipped PPO minibatch updates with bf16 autocast, length bucketing, and optional PopArt."""
    model.train()
    (
        flat_features,
        flat_masks,
        actions_np,
        old_log_probs_np,
        old_values_np,
        advantages_np,
        returns_np,
    ) = buffer.flatten()

    total_samples = len(flat_features)
    if total_samples == 0:
        raise RuntimeError("empty rollout buffer")

    adv_mean = float(advantages_np.mean())
    adv_std = float(advantages_np.std())
    norm_adv_np = (advantages_np - adv_mean) / (adv_std + 1e-8)

    # Explained variance before update (in unnormalized return space).
    y_var = float(np.var(returns_np))
    explained_var = (
        float(1.0 - np.var(returns_np - old_values_np) / (y_var + 1e-8))
        if y_var > 1e-8
        else 0.0
    )

    if popart is not None:
        extra_heads = [ema.shadow.value_head] if ema is not None else None  # type: ignore[union-attr]
        popart.update_and_preserve(returns_np, model.value_head, extra_heads=extra_heads)

    # Identify strategic screens (Map, Event, Shop, Reward, RestSite, CardSelect) from Token 0 subtype_id.
    is_strategic_np = np.asarray(
        [int(f.subtype_ids[0]) != int(ScreenKind.COMBAT) for f in flat_features],
        dtype=np.bool_,
    )
    max_probs_np = buffer.flatten_max_probs()
    win_t_np, win_m_np, hp_t_np, hp_m_np, fl_t_np, fl_m_np = buffer.flatten_aux()

    # Unbiased state-only confidence filter (spirenet S48 style):
    # Strategic decisions are 100% exempt; confident non-strategic combat states (max_a pi(a|s) >= threshold)
    # are subsampled to confident_keep_prob so learner compute focuses on critical turns & macro choices.
    kept_fraction = 1.0
    if 0.0 < config.confident_keep_prob < 1.0 and max_probs_np.shape[0] == total_samples:
        confident_combat = (~is_strategic_np) & (max_probs_np >= config.confident_threshold)
        if bool(confident_combat.any()):
            keep_mask = (~confident_combat) | (
                np.random.random(total_samples) < config.confident_keep_prob
            )
            if not bool(keep_mask.any()):
                keep_mask[0] = True
            keep_idx = np.nonzero(keep_mask)[0]
            kept_fraction = float(len(keep_idx)) / float(total_samples)
            if len(keep_idx) < total_samples:
                flat_features = [flat_features[i] for i in keep_idx]
                flat_masks = [flat_masks[i] for i in keep_idx]
                actions_np = actions_np[keep_idx]
                old_log_probs_np = old_log_probs_np[keep_idx]
                old_values_np = old_values_np[keep_idx]
                norm_adv_np = norm_adv_np[keep_idx]
                returns_np = returns_np[keep_idx]
                is_strategic_np = is_strategic_np[keep_idx]
                win_t_np = win_t_np[keep_idx]
                win_m_np = win_m_np[keep_idx]
                hp_t_np = hp_t_np[keep_idx]
                hp_m_np = hp_m_np[keep_idx]
                fl_t_np = fl_t_np[keep_idx]
                fl_m_np = fl_m_np[keep_idx]

    token_counts = np.asarray([int(f.token_count) for f in flat_features], dtype=np.int32)

    # Pre-collate ONCE on device, then slice length-bucketed minibatches trimmed to each
    # minibatch's tight local max sequence length to slash O(L^2) padding FLOPs & VRAM.
    all_inputs = collate_feature_batches(flat_features, flat_masks, device=device)
    amask_all = all_inputs.pop("action_mask")

    actions_all = torch.from_numpy(actions_np).to(device=device)
    old_log_probs_all = torch.from_numpy(old_log_probs_np).to(device=device)
    old_values_all = torch.from_numpy(old_values_np).to(device=device)
    advantages_all = torch.from_numpy(norm_adv_np.astype(np.float32)).to(device=device)
    returns_all = torch.from_numpy(returns_np.astype(np.float32)).to(device=device)
    ent_weights_np = np.where(
        is_strategic_np,
        float(config.strategic_ent_mult),
        1.0,
    ).astype(np.float32)
    ent_weights_all = torch.from_numpy(ent_weights_np).to(device=device)
    use_custom_temp = config.combat_temperature != 1.0 or config.strategic_temperature != 1.0
    behavior_temps_all = (
        torch.from_numpy(
            np.where(
                is_strategic_np,
                float(config.strategic_temperature),
                float(config.combat_temperature),
            ).astype(np.float32)
        ).to(device=device)
        if use_custom_temp
        else None
    )
    behavior_eps_all = (
        torch.from_numpy(
            np.where(is_strategic_np, float(config.strategic_epsilon), 0.0).astype(np.float32)
        ).to(device=device)
        if config.strategic_epsilon > 0.0
        else None
    )
    win_t_all = torch.from_numpy(win_t_np).to(device=device)
    win_m_all = torch.from_numpy(win_m_np).to(device=device)
    hp_t_all = torch.from_numpy(hp_t_np).to(device=device)
    hp_m_all = torch.from_numpy(hp_m_np).to(device=device)
    fl_t_all = torch.from_numpy(fl_t_np).to(device=device)
    fl_m_all = torch.from_numpy(fl_m_np).to(device=device)
    if popart is not None:
        target_returns_all = popart.normalize(returns_all)
        target_old_values_all = popart.normalize(old_values_all)
    else:
        target_returns_all = returns_all
        target_old_values_all = old_values_all

    effective_ent_coef = config.ent_coef if ent_coef is None else ent_coef
    autocast_enabled = config.use_bf16 and device.type == "cuda"

    pg_losses: list[float] = []
    v_losses: list[float] = []
    aux_losses: list[float] = []
    entropies: list[float] = []
    tot_losses: list[float] = []
    approx_kls: list[float] = []
    clip_fracs: list[float] = []
    grad_norms: list[float] = []
    c_ent_sum, c_ent_cnt = 0.0, 0
    s_ent_sum, s_ent_cnt = 0.0, 0
    r_ent_sum, r_ent_cnt = 0.0, 0
    rest_ent_sum, rest_ent_cnt = 0.0, 0

    epochs_run = 0

    for _epoch in range(config.ppo_epochs):
        epochs_run += 1
        epoch_kls: list[float] = []
        minibatches = _length_bucketed_minibatches(
            token_counts,
            config.minibatch_size,
            max_mb_tokens=config.max_mb_tokens,
        )

        for mb_idx in minibatches:
            local_max_len = int(token_counts[mb_idx].max())
            idx_t = torch.from_numpy(mb_idx).to(device=device)

            batch_inputs = _slice_trimmed_batch(all_inputs, idx_t, local_max_len)
            mb_amask = amask_all[idx_t]
            mb_actions = actions_all[idx_t]
            mb_old_log_probs = old_log_probs_all[idx_t]
            mb_old_values = target_old_values_all[idx_t]
            mb_adv = advantages_all[idx_t]
            mb_returns = target_returns_all[idx_t]

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=autocast_enabled,
            ):
                pv = model(**batch_inputs, action_mask=mb_amask)

            # Policy & value losses in float32 for numerical stability.
            # Match behavior temperature & strategic epsilon on new_log_probs so ratio==1.0 and
            # approx_kl==0.0 at epoch 0, while keeping entropy evaluated cleanly on T=1.0, eps=0.
            if behavior_temps_all is not None or behavior_eps_all is not None:
                _, new_log_probs, _ = masked_categorical_stats(
                    pv.logits,
                    mb_amask,
                    actions=mb_actions,
                    temperature=behavior_temps_all[idx_t] if behavior_temps_all is not None else 1.0,
                    epsilon=behavior_eps_all[idx_t] if behavior_eps_all is not None else 0.0,
                )
                _, _, entropy = masked_categorical_stats(
                    pv.logits, mb_amask, actions=mb_actions, temperature=1.0
                )
            else:
                _, new_log_probs, entropy = masked_categorical_stats(
                    pv.logits, mb_amask, actions=mb_actions
                )
            log_ratio = new_log_probs - mb_old_log_probs
            ratio = torch.exp(log_ratio.clamp(-20.0, 20.0))

            surr1 = mb_adv * ratio
            surr2 = mb_adv * torch.clamp(ratio, 1.0 - config.clip_eps, 1.0 + config.clip_eps)
            pg_loss = -torch.min(surr1, surr2).mean()

            if pv.value_logits is not None and model.config.value_bins > 1:
                v_loss = hl_gauss_loss(
                    pv.value_logits,
                    mb_returns,
                    v_min=model.config.value_min,
                    v_max=model.config.value_max,
                    num_bins=model.config.value_bins,
                )
            else:
                values_f32 = pv.value.float()
                if config.value_clip_eps > 0.0:
                    v_clipped = mb_old_values + torch.clamp(
                        values_f32 - mb_old_values,
                        -config.value_clip_eps,
                        config.value_clip_eps,
                    )
                    v_loss_unclipped = (values_f32 - mb_returns).pow(2)
                    v_loss_clipped = (v_clipped - mb_returns).pow(2)
                    v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()
                else:
                    v_loss = 0.5 * (values_f32 - mb_returns).pow(2).mean()

            aux_loss = torch.zeros((), dtype=torch.float32, device=device)
            if config.aux_coef > 0.0 and pv.win_logit is not None:
                mb_win_m = win_m_all[idx_t]
                if float(mb_win_m.sum().item()) > 0.0:
                    mb_win_t = win_t_all[idx_t]
                    bce = F.binary_cross_entropy_with_logits(
                        pv.win_logit.float(), mb_win_t, reduction="none"
                    )
                    aux_loss = aux_loss + (bce * mb_win_m).sum() / mb_win_m.sum().clamp_min(1.0)
                if pv.post_hp_logit is not None:
                    mb_hp_m = hp_m_all[idx_t]
                    if float(mb_hp_m.sum().item()) > 0.0:
                        pred_hp = torch.sigmoid(pv.post_hp_logit.float())
                        mse_hp = (pred_hp - hp_t_all[idx_t]).pow(2)
                        aux_loss = aux_loss + (mse_hp * mb_hp_m).sum() / mb_hp_m.sum().clamp_min(1.0)
                if pv.rem_floors_logit is not None:
                    mb_fl_m = fl_m_all[idx_t]
                    if float(mb_fl_m.sum().item()) > 0.0:
                        pred_fl = torch.sigmoid(pv.rem_floors_logit.float())
                        mse_fl = (pred_fl - fl_t_all[idx_t]).pow(2)
                        aux_loss = aux_loss + (mse_fl * mb_fl_m).sum() / mb_fl_m.sum().clamp_min(1.0)

            entropy_mean = entropy.mean()
            weighted_entropy = (entropy * ent_weights_all[idx_t]).mean()
            loss = (
                pg_loss
                + config.vf_coef * v_loss
                + config.aux_coef * aux_loss
                - effective_ent_coef * weighted_entropy
            )

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite PPO loss detected: pg={pg_loss.item()}, v={v_loss.item()}, ent={entropy_mean.item()}"
                )

            loss.backward()
            grad_norm = float(nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm))
            optimizer.step()
            if ema is not None:
                ema.update(model)

            with torch.no_grad():
                approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())
                clip_frac = float(((ratio - 1.0).abs() > config.clip_eps).float().mean().item())
                # Measure per-screen entropy strictly on multi-action states (n_legal > 1) so
                # forced single-action Proceed frames never drag rest/reward entropy toward 0.
                has_choice = mb_amask.sum(dim=-1) > 1
                mb_screens = all_inputs["subtype_id"][idx_t, 0]
                is_c = (mb_screens == int(ScreenKind.COMBAT)) & has_choice
                is_s = (mb_screens != int(ScreenKind.COMBAT)) & has_choice
                is_rew = (mb_screens == int(ScreenKind.REWARD)) & has_choice
                is_rest = (mb_screens == int(ScreenKind.REST_SITE)) & has_choice
                n_c = int(is_c.sum().item())
                if n_c > 0:
                    c_ent_sum += float(entropy[is_c].sum().item())
                    c_ent_cnt += n_c
                n_s = int(is_s.sum().item())
                if n_s > 0:
                    s_ent_sum += float(entropy[is_s].sum().item())
                    s_ent_cnt += n_s
                n_r = int(is_rew.sum().item())
                if n_r > 0:
                    r_ent_sum += float(entropy[is_rew].sum().item())
                    r_ent_cnt += n_r
                n_rest = int(is_rest.sum().item())
                if n_rest > 0:
                    rest_ent_sum += float(entropy[is_rest].sum().item())
                    rest_ent_cnt += n_rest

            pg_losses.append(float(pg_loss.item()))
            v_losses.append(float(v_loss.item()))
            aux_losses.append(float(aux_loss.item()))
            entropies.append(float(entropy_mean.item()))
            tot_losses.append(float(loss.item()))
            approx_kls.append(approx_kl)
            epoch_kls.append(approx_kl)
            clip_fracs.append(clip_frac)
            grad_norms.append(grad_norm)

        if config.target_kl is not None and epoch_kls:
            mean_epoch_kl = sum(epoch_kls) / len(epoch_kls)
            if mean_epoch_kl > 1.5 * config.target_kl:
                break

    return PPOUpdateMetrics(
        policy_loss=float(np.mean(pg_losses)),
        value_loss=float(np.mean(v_losses)),
        entropy=float(np.mean(entropies)),
        total_loss=float(np.mean(tot_losses)),
        approx_kl=float(np.mean(approx_kls)),
        clip_fraction=float(np.mean(clip_fracs)),
        grad_norm=float(np.mean(grad_norms)),
        explained_variance=explained_var,
        epochs_run=epochs_run,
        aux_loss=float(np.mean(aux_losses)) if aux_losses else 0.0,
        kept_fraction=kept_fraction,
        combat_entropy=(c_ent_sum / c_ent_cnt) if c_ent_cnt > 0 else 0.0,
        strategic_entropy=(s_ent_sum / s_ent_cnt) if s_ent_cnt > 0 else 0.0,
        reward_entropy=(r_ent_sum / r_ent_cnt) if r_ent_cnt > 0 else 0.0,
        rest_entropy=(rest_ent_sum / rest_ent_cnt) if rest_ent_cnt > 0 else 0.0,
    )


@dataclass(frozen=True)
class PPGUpdateMetrics:
    aux_value_loss: float
    clone_kl: float
    total_loss: float
    samples_used: int
    epochs_run: int


class PpgReplayBuffer:
    """Bounded CPU ring buffer storing recent policy rollouts for PPG auxiliary phase."""

    def __init__(self, max_rollouts: int = 8) -> None:
        if max_rollouts <= 0:
            raise ValueError("max_rollouts must be positive")
        self.max_rollouts = max_rollouts
        self._chunks: list[tuple[list[FeatureBatch], list[tuple[bool, ...]], np.ndarray]] = []

    def add_rollout(
        self,
        features: list[FeatureBatch],
        action_masks: list[tuple[bool, ...]],
        returns: np.ndarray,
    ) -> None:
        self._chunks.append((list(features), list(action_masks), np.array(returns, dtype=np.float32, copy=True)))
        if len(self._chunks) > self.max_rollouts:
            self._chunks.pop(0)

    def clear(self) -> None:
        self._chunks.clear()

    def __len__(self) -> int:
        return sum(len(chunk[0]) for chunk in self._chunks)

    def all_data(self) -> tuple[list[FeatureBatch], list[tuple[bool, ...]], np.ndarray]:
        feats: list[FeatureBatch] = []
        masks: list[tuple[bool, ...]] = []
        rets: list[np.ndarray] = []
        for f, m, r in self._chunks:
            feats.extend(f)
            masks.extend(m)
            rets.append(r)
        if not rets:
            return [], [], np.empty((0,), dtype=np.float32)
        return feats, masks, np.concatenate(rets, axis=0)


def ppg_auxiliary_update(
    model: EntityTokenTransformer,
    optimizer: torch.optim.Optimizer,
    replay: PpgReplayBuffer,
    config: PPOConfig,
    *,
    device: torch.device,
    ema: ExponentialMovingAverage | None = None,
    popart: PopArtNormalizer | None = None,
) -> PPGUpdateMetrics:
    """Phasic Policy Gradient (PPG) auxiliary value + masked KL distillation phase.

    Uses length-bucketed trimmed minibatches to prevent O(L^2) padding VRAM spikes.
    """
    feats, masks, returns_np = replay.all_data()
    total_samples = len(feats)
    if total_samples == 0:
        raise RuntimeError("PpgReplayBuffer is empty")

    autocast_enabled = config.use_bf16 and device.type == "cuda"
    mb_size = max(1, config.ppg_minibatch_size)
    token_counts = np.asarray([int(f.token_count) for f in feats], dtype=np.int32)

    # Pre-collate once on CPU; every GPU minibatch is length-bucketed and trimmed to local max_len.
    cpu_inputs = collate_feature_batches(feats, masks, device="cpu")
    cpu_amask = cpu_inputs.pop("action_mask")

    # 1. Snapshot frozen target policy distributions pi_old(a|s) before aux updates (token-budgeted).
    model.eval()
    p_old_all = torch.empty((total_samples, ACTION_COUNT), dtype=torch.float32)
    log_p_old_all = torch.empty((total_samples, ACTION_COUNT), dtype=torch.float32)
    snap_batches = _length_bucketed_minibatches(
        token_counts, mb_size, max_mb_tokens=config.max_mb_tokens, noise_scale=0.0
    )
    with torch.inference_mode():
        for mb_idx in snap_batches:
            local_max_len = int(token_counts[mb_idx].max())
            idx_t = torch.from_numpy(mb_idx)
            batch_inputs = _slice_trimmed_batch(cpu_inputs, idx_t, local_max_len, device=device)
            mb_amask = cpu_amask[idx_t].to(device=device, non_blocking=True)
            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=autocast_enabled,
            ):
                pv = model(**batch_inputs, action_mask=mb_amask)
            safe_logits = torch.where(
                mb_amask,
                pv.logits.float(),
                torch.full_like(pv.logits.float(), float("-inf")),
            )
            log_p = F.log_softmax(safe_logits, dim=-1)
            p = torch.where(mb_amask, torch.exp(log_p), torch.zeros_like(log_p))
            p_old_all[idx_t] = p.cpu()
            log_p_old_all[idx_t] = log_p.cpu()

    returns_all = torch.from_numpy(returns_np)
    if popart is not None:
        returns_all = popart.normalize(returns_all)

    # 2. Auxiliary value regression + behavioral-cloning KL anchor with token-budgeted minibatches.
    model.train()
    val_losses: list[float] = []
    kl_losses: list[float] = []
    tot_losses: list[float] = []

    for _epoch in range(config.ppg_epochs):
        minibatches = _length_bucketed_minibatches(
            token_counts, mb_size, max_mb_tokens=config.max_mb_tokens
        )
        for mb_idx in minibatches:
            local_max_len = int(token_counts[mb_idx].max())
            idx_t = torch.from_numpy(mb_idx)
            batch_inputs = _slice_trimmed_batch(cpu_inputs, idx_t, local_max_len, device=device)
            mb_amask = cpu_amask[idx_t].to(device=device, non_blocking=True)
            mb_p_old = p_old_all[idx_t].to(device=device, non_blocking=True)
            mb_log_p_old = log_p_old_all[idx_t].to(device=device, non_blocking=True)
            mb_returns = returns_all[idx_t].to(device=device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=autocast_enabled,
            ):
                pv = model(**batch_inputs, action_mask=mb_amask)

            safe_logits = torch.where(
                mb_amask,
                pv.logits.float(),
                torch.full_like(pv.logits.float(), float("-inf")),
            )
            log_p_new = F.log_softmax(safe_logits, dim=-1)
            kl_terms = torch.where(
                mb_amask & (mb_p_old > 0.0),
                mb_p_old * (mb_log_p_old - log_p_new),
                torch.zeros_like(mb_p_old),
            )
            kl_loss = kl_terms.sum(dim=-1).mean()
            if pv.value_logits is not None and model.config.value_bins > 1:
                aux_v_loss = hl_gauss_loss(
                    pv.value_logits,
                    mb_returns,
                    v_min=model.config.value_min,
                    v_max=model.config.value_max,
                    num_bins=model.config.value_bins,
                )
            else:
                aux_v_loss = 0.5 * (pv.value.float() - mb_returns).pow(2).mean()
            loss = aux_v_loss + config.ppg_beta_clone * kl_loss

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite PPG aux loss: v={aux_v_loss.item()}, kl={kl_loss.item()}"
                )

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            optimizer.step()
            if ema is not None:
                ema.update(model)

            val_losses.append(float(aux_v_loss.item()))
            kl_losses.append(float(kl_loss.item()))
            tot_losses.append(float(loss.item()))

    return PPGUpdateMetrics(
        aux_value_loss=float(np.mean(val_losses)),
        clone_kl=float(np.mean(kl_losses)),
        total_loss=float(np.mean(tot_losses)),
        samples_used=total_samples,
        epochs_run=config.ppg_epochs,
    )


def save_checkpoint(
    path: Path,
    *,
    model: EntityTokenTransformer,
    ema: ExponentialMovingAverage | None,
    optimizer: torch.optim.Optimizer,
    ppo_config: PPOConfig,
    update_count: int,
    total_env_steps: int,
    episodes_completed: int,
    seed_cursor: int,
    best_eval_score: float,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Atomically write a full resumable training checkpoint via os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "format_version": 2,
        "model_config": asdict(model.config),
        "ppo_config": asdict(ppo_config),
        "model_state": model.state_dict(),
        "ema_state": ema.state_dict() if ema is not None else None,
        "optimizer_state": optimizer.state_dict(),
        "update_count": int(update_count),
        "total_env_steps": int(total_env_steps),
        "episodes_completed": int(episodes_completed),
        "seed_cursor": int(seed_cursor),
        "best_eval_score": float(best_eval_score),
        "py_random_state": random.getstate(),
        "np_random_state": np.random.get_state(),
        "torch_cpu_state": torch.get_rng_state(),
        "torch_cuda_state": (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        ),
        "extra": extra or {},
    }
    tmp_path = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return path


def load_checkpoint(
    path: Path,
    *,
    map_location: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Load a checkpoint saved by save_checkpoint()."""
    data = torch.load(path, map_location=map_location, weights_only=False)
    if not isinstance(data, dict) or "model_state" not in data:
        raise ValueError(f"invalid checkpoint format at {path}")
    return data


def cosine_schedule(initial: float, final: float, progress: float) -> float:
    p = min(max(progress, 0.0), 1.0)
    return final + 0.5 * (initial - final) * (1.0 + math.cos(math.pi * p))


def adapt_learning_rate(
    current_lr: float,
    approx_kl: float,
    target_kl: float,
    *,
    min_lr: float,
    max_lr: float,
) -> float:
    """Adaptive KL learning-rate controller (spirenet kl_lr_target style)."""
    if target_kl <= 0.0:
        return current_lr
    if approx_kl > 1.5 * target_kl:
        return max(min_lr, current_lr * 0.85)
    if approx_kl < 0.5 * target_kl:
        return min(max_lr, current_lr * 1.10)
    return min(max_lr, max(min_lr, current_lr))


__all__ = [
    "ExponentialMovingAverage",
    "PPGUpdateMetrics",
    "PPOConfig",
    "PPOUpdateMetrics",
    "PpgReplayBuffer",
    "RolloutBuffer",
    "VRAMStatus",
    "VariableRolloutBuffer",
    "adapt_learning_rate",
    "check_vram_budget",
    "collate_feature_batches",
    "cosine_schedule",
    "load_checkpoint",
    "masked_categorical_stats",
    "ppg_auxiliary_update",
    "ppo_update",
    "save_checkpoint",
    "select_actions",
]
