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
    DISCARD_POTION_START,
    HAND_SLOTS,
    PLAY_CARD_START,
    POTION_SLOTS,
    SELECT_OPTION_SLOTS,
    SELECT_OPTION_START,
    TARGET_SLOTS,
    USE_POTION_START,
)
from .features import (
    FEATURE_DIM,
    IDX as FEAT_IDX,
    MAX_TOKENS,
    TOKEN_MAP_NODE,
    FastFeatureBatch,
    FeatureBatch,
    FeatureLimitError,
)
from .model import EntityTokenTransformer, ModelConfig, hl_gauss_loss
from .observation import MAX_ALLIES, MAX_ENEMIES, MapNodeKind, ScreenKind

NEG_INF_MASK = -1e9
REST_ENTROPY_HP_THRESHOLD = 0.85

# Precomputed (source_slot, verb) equivalence group for each of the 539 actions (SpireNet distributions.py).
_N_CHOICE_GROUPS = 1 + HAND_SLOTS + POTION_SLOTS + POTION_SLOTS + SELECT_OPTION_SLOTS  # 99


def _make_action_choice_groups() -> list[int]:
    groups = [0] * ACTION_COUNT
    for h in range(HAND_SLOTS):
        base = PLAY_CARD_START + h * TARGET_SLOTS
        for t in range(TARGET_SLOTS):
            groups[base + t] = 1 + h
    for p in range(POTION_SLOTS):
        base = USE_POTION_START + p * TARGET_SLOTS
        for t in range(TARGET_SLOTS):
            groups[base + t] = 1 + HAND_SLOTS + p
        groups[DISCARD_POTION_START + p] = 1 + HAND_SLOTS + POTION_SLOTS + p
    for o in range(SELECT_OPTION_SLOTS):
        groups[SELECT_OPTION_START + o] = 1 + HAND_SLOTS + 2 * POTION_SLOTS + o
    return groups


_CHOICE_GROUP_CPU = torch.tensor(_make_action_choice_groups(), dtype=torch.long)
_NON_DISCARD_CPU = torch.ones((ACTION_COUNT,), dtype=torch.bool)
_NON_DISCARD_CPU[DISCARD_POTION_START:SELECT_OPTION_START] = False
_USE_POTION_CPU = torch.zeros((ACTION_COUNT,), dtype=torch.bool)
_USE_POTION_CPU[USE_POTION_START:DISCARD_POTION_START] = True
_DEVICE_TABLES_CACHE: dict[torch.device, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _action_group_tables(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    cached = _DEVICE_TABLES_CACHE.get(device)
    if cached is None:
        cached = (
            _CHOICE_GROUP_CPU.to(device=device),
            _NON_DISCARD_CPU.to(device=device),
            _USE_POTION_CPU.to(device=device),
        )
        _DEVICE_TABLES_CACHE[device] = cached
    return cached


def choice_uniform_probs(
    action_mask: torch.Tensor,
    *,
    exclude_discard_potion: bool = True,
) -> torch.Tensor:
    """Uniform distribution over (source, verb) choice groups, then uniform over targets inside each group.

    Prevents a single multi-target card from receiving Kx exploration weight on K-enemy fights,
    and excludes DiscardPotion whenever another legal action exists. Static-shape & CUDA-graph safe.
    """
    mask = action_mask.to(torch.bool)
    groups, non_discard, _ = _action_group_tables(mask.device)
    if exclude_discard_potion:
        keep = mask & non_discard.unsqueeze(0)
        eff = torch.where(keep.any(dim=-1, keepdim=True), keep, mask)
    else:
        eff = mask
    bsz = eff.shape[0]
    grp_exp = groups.unsqueeze(0).expand(bsz, ACTION_COUNT)
    grp_counts = torch.zeros((bsz, _N_CHOICE_GROUPS), device=eff.device, dtype=torch.float32)
    grp_counts.scatter_add_(1, grp_exp, eff.float())
    n_active_groups = (grp_counts > 0.5).float().sum(dim=-1, keepdim=True).clamp_min(1.0)
    per_act_grp_cnt = grp_counts.gather(1, grp_exp).clamp_min(1.0)
    return torch.where(eff, 1.0 / (n_active_groups * per_act_grp_cnt), torch.zeros_like(eff, dtype=torch.float32))


def _potion_choice_uniform_probs(action_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (uniform distribution over legal UsePotion choice groups, has_legal_potion [B, 1])."""
    mask = action_mask.to(torch.bool)
    groups, _, use_pot = _action_group_tables(mask.device)
    pot_eff = mask & use_pot.unsqueeze(0)
    has_pot = pot_eff.any(dim=-1, keepdim=True)
    bsz = pot_eff.shape[0]
    grp_exp = groups.unsqueeze(0).expand(bsz, ACTION_COUNT)
    grp_counts = torch.zeros((bsz, _N_CHOICE_GROUPS), device=pot_eff.device, dtype=torch.float32)
    grp_counts.scatter_add_(1, grp_exp, pot_eff.float())
    n_active = (grp_counts > 0.5).float().sum(dim=-1, keepdim=True).clamp_min(1.0)
    per_act = grp_counts.gather(1, grp_exp).clamp_min(1.0)
    probs = torch.where(pot_eff, 1.0 / (n_active * per_act), torch.zeros_like(pot_eff, dtype=torch.float32))
    return probs, has_pot


def _is_elite_or_boss_combat(
    token_type: torch.Tensor,
    subtype_id: torch.Tensor,
    token_features: torch.Tensor,
    token_mask: torch.Tensor,
) -> torch.Tensor:
    """Detect Elite/Boss combat strictly from visible current MapNode tokens (zero hidden state)."""
    is_combat = subtype_id[:, 0] == int(ScreenKind.COMBAT)
    is_cur_map = (
        token_mask.to(torch.bool)
        & (token_type == TOKEN_MAP_NODE)
        & (token_features[..., FEAT_IDX["map_is_current"]] > 0.5)
    )
    is_eb = is_cur_map & (
        (subtype_id == 20 + int(MapNodeKind.ELITE)) | (subtype_id == 20 + int(MapNodeKind.BOSS))
    )
    return is_combat & is_eb.any(dim=1)


def parse_screen_coeff_spec(spec: str) -> tuple[tuple[int, float], ...]:
    """Parse CLI spec like 'MAP=0.02,REWARD=0.05,EVENT=0.04' into canonical (ScreenKind, float) pairs."""
    if not spec or not spec.strip():
        return ()
    out: dict[int, float] = {}
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"expected NAME=VALUE in screen spec, got {item!r}")
        name, val_s = item.split("=", 1)
        sk = ScreenKind[name.strip().upper()]
        val = float(val_s.strip())
        if val < 0.0:
            raise ValueError(f"screen coefficient for {sk.name} must be non-negative, got {val}")
        out[int(sk)] = val
    return tuple(sorted(out.items()))


def _screen_lookup_table(
    pairs: Sequence[tuple[int, float]],
    *,
    default_combat: float,
    default_strategic: float,
    default_only_rew_rest: bool = False,
) -> np.ndarray:
    n_screens = max(int(s) for s in ScreenKind) + 1
    tbl = np.empty((n_screens,), dtype=np.float32)
    for sid in range(n_screens):
        if sid == int(ScreenKind.COMBAT):
            tbl[sid] = float(default_combat)
        elif default_only_rew_rest:
            tbl[sid] = (
                float(default_strategic)
                if sid in (int(ScreenKind.REWARD), int(ScreenKind.REST_SITE))
                else 0.0
            )
        else:
            tbl[sid] = float(default_strategic)
    for sid, val in pairs:
        if 0 <= int(sid) < n_screens:
            tbl[int(sid)] = float(val)
    return tbl


def _uses_symlog_distributional_value(model: EntityTokenTransformer) -> bool:
    return bool(model.config.value_bins > 1 and model.config.value_symlog)


@dataclass(frozen=True)
class PPOConfig:
    rollout_steps: int = 128
    gamma: float = 0.9985
    gae_lambda: float = 0.95
    macro_micro_gae: bool = True
    macro_gae_lambda: float = 0.99
    combat_temperature: float = 1.0
    strategic_temperature: float = 1.08
    strategic_epsilon: float = 0.01
    max_mb_tokens: int = 57344
    ppo_epochs: int = 2
    minibatch_size: int = 512
    learning_rate: float = 1.2e-4
    min_learning_rate: float = 2e-5
    weight_decay: float = 1e-4
    clip_eps: float = 0.2
    value_clip_eps: float = 0.2
    vf_coef: float = 0.5
    aux_coef: float = 0.1
    ent_coef: float = 0.005
    ent_coef_final: float = 0.002
    strategic_ent_mult: float = 3.0
    use_choice_uniform: bool = True
    potion_exploration_eps: float = 0.0
    ent_coef_by_screen: tuple[tuple[int, float], ...] = ()
    exploration_by_screen: tuple[tuple[int, float], ...] = ()
    confident_threshold: float = 0.92
    confident_keep_prob: float = 0.25
    kl_lr_target: float | None = None
    max_grad_norm: float = 0.5
    target_kl: float | None = 0.02
    ema_decay: float = 0.995
    use_bf16: bool = True
    max_vram_fraction: float = 0.75
    ppg_every: int = 24
    ppg_epochs: int = 2
    ppg_minibatch_size: int = 512
    ppg_beta_clone: float = 1.0
    ppg_replay_rollouts: int = 2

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
_PTR_SLOTS_TUPLE = (HAND_SLOTS, POTION_SLOTS, MAX_ENEMIES, MAX_ALLIES, SELECT_OPTION_SLOTS)
_PTR_TOTAL = sum(_PTR_SLOTS_TUPLE)
_PTR_OFF_POT = HAND_SLOTS
_PTR_OFF_ENEMY = _PTR_OFF_POT + POTION_SLOTS
_PTR_OFF_ALLY = _PTR_OFF_ENEMY + MAX_ENEMIES
_PTR_OFF_OPT = _PTR_OFF_ALLY + MAX_ALLIES
_INFER_STAGE_LOCAL = threading.local()


def _alloc_stage_tensor(shape: tuple[int, ...], dtype: torch.dtype, *, pin: bool) -> torch.Tensor:
    if pin:
        try:
            return torch.empty(shape, dtype=dtype, pin_memory=True)
        except RuntimeError:
            pass
    return torch.empty(shape, dtype=dtype)


def _get_infer_stage(pin: bool = True) -> dict[str, Any]:
    stage: dict[str, Any] | None = getattr(_INFER_STAGE_LOCAL, "stage", None)
    if stage is None:
        feat_buf = _alloc_stage_tensor((_INFER_STAGE_MAX_B * MAX_TOKENS * FEATURE_DIM,), torch.float32, pin=pin)
        meta_buf = _alloc_stage_tensor((7 * _INFER_STAGE_MAX_B * MAX_TOKENS,), torch.int32, pin=pin)
        tmask_buf = _alloc_stage_tensor((_INFER_STAGE_MAX_B * MAX_TOKENS,), torch.bool, pin=pin)
        ptr_buf = _alloc_stage_tensor((_INFER_STAGE_MAX_B, _PTR_TOTAL), torch.int64, pin=pin)
        amask_buf = _alloc_stage_tensor((_INFER_STAGE_MAX_B, ACTION_COUNT), torch.bool, pin=pin)
        stage = {
            "feat_buf": feat_buf,
            "meta_buf": meta_buf,
            "tmask_buf": tmask_buf,
            "ptr_buf": ptr_buf,
            "amask_buf": amask_buf,
            "pinned": bool(feat_buf.is_pinned()),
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
        st = _get_infer_stage(pin=True)
        feat_t = st["feat_buf"][: bsz * max_len * FEATURE_DIM].view(bsz, max_len, FEATURE_DIM)
        meta_t = st["meta_buf"][: 7 * bsz * max_len].view(7, bsz, max_len)
        tmask_t = st["tmask_buf"][: bsz * max_len].view(bsz, max_len)
        ptr_t = st["ptr_buf"][:bsz]
        feat_np = feat_t.numpy()
        meta_np = meta_t.numpy()
        type_np, prim_np, sec_np, tert_np, owner_np, slot_np, sub_np = (
            meta_np[0],
            meta_np[1],
            meta_np[2],
            meta_np[3],
            meta_np[4],
            meta_np[5],
            meta_np[6],
        )
        tmask_np = tmask_t.numpy()
        ptr_np = ptr_t.numpy()
        hand_np = ptr_np[:, :_PTR_OFF_POT]
        pot_np = ptr_np[:, _PTR_OFF_POT:_PTR_OFF_ENEMY]
        enemy_np = ptr_np[:, _PTR_OFF_ENEMY:_PTR_OFF_ALLY]
        ally_np = ptr_np[:, _PTR_OFF_ALLY:_PTR_OFF_OPT]
        opt_np = ptr_np[:, _PTR_OFF_OPT:]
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
            meta_np[:, i, n:] = 0
        hand_np[i] = b.hand_token_indices
        pot_np[i] = b.potion_token_indices
        enemy_np[i] = b.enemy_token_indices
        ally_np[i] = b.ally_token_indices
        opt_np[i] = b.option_token_indices

    if reuse_stage:
        nb = bool(st["pinned"])
        meta_dev = meta_t.to(device=dev, non_blocking=nb)
        t_type, t_prim, t_sec, t_tert, t_owner, t_slot, t_sub = meta_dev.unbind(0)
        ptr_dev = ptr_t.to(device=dev, non_blocking=nb)
        t_hand, t_pot, t_enemy, t_ally, t_opt = torch.split(ptr_dev, _PTR_SLOTS_TUPLE, dim=1)
        out: dict[str, torch.Tensor] = {
            "token_features": feat_t.to(device=dev, non_blocking=nb),
            "token_type": t_type,
            "primary_id": t_prim,
            "secondary_id": t_sec,
            "tertiary_id": t_tert,
            "owner_id": t_owner,
            "slot_id": t_slot,
            "subtype_id": t_sub,
            "token_mask": tmask_t.to(device=dev, non_blocking=nb),
            "hand_token_idx": t_hand,
            "potion_token_idx": t_pot,
            "enemy_token_idx": t_enemy,
            "ally_token_idx": t_ally,
            "option_token_idx": t_opt,
        }
        if action_masks is not None:
            if len(action_masks) != bsz:
                raise ValueError("action_masks length must match batches length")
            amask_t = st["amask_buf"][:bsz]
            amask_np = amask_t.numpy()
            if isinstance(action_masks[0], np.ndarray):
                np.stack(action_masks, axis=0, out=amask_np)
            else:
                amask_np[:] = np.asarray(action_masks, dtype=np.bool_)
            out["action_mask"] = amask_t.to(device=dev, non_blocking=nb)
        return out

    # Avoid OS page-locking giant rollout tensors (>32 MiB): pin_memory() allocates a
    # second non-pageable host copy via cudaHostAlloc, which can OOM on Windows under
    # high worker concurrency while only saving a few milliseconds once per update.
    _PIN_MAX_BYTES = 32 * 1024 * 1024
    allow_pin = dev.type == "cuda" and bsz >= 128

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

    out = {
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
    potion_epsilon: float | torch.Tensor = 0.0,
    choice_uniform: bool = True,
    validate: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Numerically stable float32 masked Categorical sampling / log_prob / entropy.

    Optional epsilon mixes choice-uniform (or action-uniform) exploration over legal actions,
    and optional potion_epsilon mixes Elite/Boss potion exploration over legal UsePotion slots,
    with exact behavior log-probabilities so PPO importance ratios start at 1.0.
    Returns (actions, log_probs, entropy).
    """
    mask = action_mask.to(torch.bool)
    if validate and not bool(mask.any(dim=-1).all()):
        raise ValueError("every state must have at least one legal action")

    logits_f32 = logits.float()
    if isinstance(temperature, torch.Tensor):
        temp_t = temperature.to(device=logits_f32.device, dtype=torch.float32)
        if temp_t.ndim == 1:
            temp_t = temp_t.unsqueeze(-1)
        if validate and not bool((temp_t > 0.0).all()):
            raise ValueError("temperature must be positive")
        logits_f32 = logits_f32 / temp_t
    elif temperature != 1.0:
        if validate and temperature <= 0.0:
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
    use_pot_eps = isinstance(potion_epsilon, torch.Tensor) or float(potion_epsilon) > 0.0
    if use_eps or use_pot_eps:
        n_legal = mask.sum(dim=-1, keepdim=True).float().clamp_min(1.0)
        has_choice = n_legal > 1.5
        if use_eps:
            if isinstance(epsilon, torch.Tensor):
                eps_t = epsilon.to(device=logits_f32.device, dtype=torch.float32)
                if eps_t.ndim == 1:
                    eps_t = eps_t.unsqueeze(-1)
            else:
                eps_t = torch.full(
                    (logits_f32.shape[0], 1), float(epsilon), device=logits_f32.device, dtype=torch.float32
                )
            eps_eff = torch.where(has_choice, eps_t.clamp(0.0, 0.5), torch.zeros_like(eps_t))
        else:
            eps_eff = torch.zeros((logits_f32.shape[0], 1), device=logits_f32.device, dtype=torch.float32)

        if use_pot_eps:
            if isinstance(potion_epsilon, torch.Tensor):
                pe_t = potion_epsilon.to(device=logits_f32.device, dtype=torch.float32)
                if pe_t.ndim == 1:
                    pe_t = pe_t.unsqueeze(-1)
            else:
                pe_t = torch.full(
                    (logits_f32.shape[0], 1), float(potion_epsilon), device=logits_f32.device, dtype=torch.float32
                )
            pot_unif, has_pot = _potion_choice_uniform_probs(mask)
            pot_eps_eff = torch.where(has_choice & has_pot, pe_t.clamp(0.0, 0.25), torch.zeros_like(pe_t))
        else:
            pot_unif = None
            pot_eps_eff = torch.zeros((logits_f32.shape[0], 1), device=logits_f32.device, dtype=torch.float32)

        total_mix = (eps_eff + pot_eps_eff).clamp_max(0.5)
        scale = torch.where((eps_eff + pot_eps_eff) > 0.5, 0.5 / (eps_eff + pot_eps_eff).clamp_min(1e-8), torch.ones_like(eps_eff))
        eps_eff = eps_eff * scale
        pot_eps_eff = pot_eps_eff * scale

        uniform_probs = (
            choice_uniform_probs(mask)
            if choice_uniform
            else torch.where(mask, 1.0 / n_legal, torch.zeros_like(probs))
        )
        sample_probs = (1.0 - total_mix) * probs + eps_eff * uniform_probs
        if pot_unif is not None:
            sample_probs = sample_probs + pot_eps_eff * pot_unif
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


def _masked_behavior_and_entropy(
    logits: torch.Tensor,
    action_mask: torch.Tensor,
    actions: torch.Tensor,
    *,
    temperature: torch.Tensor | None = None,
    epsilon: torch.Tensor | None = None,
    potion_epsilon: torch.Tensor | None = None,
    choice_uniform: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-sync combined behavior log_prob (with optional temp/eps/pot_eps) and unscaled (T=1) entropy."""
    mask = action_mask.to(torch.bool)
    raw_f32 = logits.float()
    neg_inf = torch.full_like(raw_f32, float("-inf"))
    safe_unscaled = torch.where(mask, raw_f32, neg_inf)
    log_p_unscaled = F.log_softmax(safe_unscaled, dim=-1)
    p_unscaled = torch.where(mask, torch.exp(log_p_unscaled), torch.zeros_like(log_p_unscaled))
    entropy = torch.where(
        mask & (p_unscaled > 0.0),
        -p_unscaled * log_p_unscaled,
        torch.zeros_like(p_unscaled),
    ).sum(dim=-1)

    if temperature is None:
        log_p_beh = log_p_unscaled
        p_beh = p_unscaled
    else:
        temp_t = temperature.unsqueeze(-1) if temperature.ndim == 1 else temperature
        safe_scaled = torch.where(mask, raw_f32 / temp_t, neg_inf)
        log_p_beh = F.log_softmax(safe_scaled, dim=-1)
        p_beh = torch.where(mask, torch.exp(log_p_beh), torch.zeros_like(log_p_beh))

    if epsilon is not None or potion_epsilon is not None:
        n_legal = mask.sum(dim=-1, keepdim=True).float().clamp_min(1.0)
        has_choice = n_legal > 1.5
        if epsilon is not None:
            eps_t = (epsilon.unsqueeze(-1) if epsilon.ndim == 1 else epsilon).clamp(0.0, 0.5)
            eps_eff = torch.where(has_choice, eps_t, torch.zeros_like(eps_t))
        else:
            eps_eff = torch.zeros((raw_f32.shape[0], 1), device=raw_f32.device, dtype=torch.float32)

        if potion_epsilon is not None:
            pe_t = (potion_epsilon.unsqueeze(-1) if potion_epsilon.ndim == 1 else potion_epsilon).clamp(0.0, 0.25)
            pot_unif, has_pot = _potion_choice_uniform_probs(mask)
            pot_eps_eff = torch.where(has_choice & has_pot, pe_t, torch.zeros_like(pe_t))
        else:
            pot_unif = None
            pot_eps_eff = torch.zeros((raw_f32.shape[0], 1), device=raw_f32.device, dtype=torch.float32)

        total_mix = (eps_eff + pot_eps_eff).clamp_max(0.5)
        scale = torch.where((eps_eff + pot_eps_eff) > 0.5, 0.5 / (eps_eff + pot_eps_eff).clamp_min(1e-8), torch.ones_like(eps_eff))
        eps_eff = eps_eff * scale
        pot_eps_eff = pot_eps_eff * scale

        unif = (
            choice_uniform_probs(mask)
            if choice_uniform
            else torch.where(mask, 1.0 / n_legal, torch.zeros_like(p_beh))
        )
        sample_p = (1.0 - total_mix) * p_beh + eps_eff * unif
        if pot_unif is not None:
            sample_p = sample_p + pot_eps_eff * pot_unif
        chosen_p = sample_p.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
        return torch.log(chosen_p.clamp_min(1e-12)), entropy

    chosen_log_prob = log_p_beh.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
    return chosen_log_prob, entropy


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


def _bucket_size(n: int, buckets: tuple[int, ...]) -> int:
    for b in buckets:
        if n <= b:
            return b
    return n


class BucketedInferenceGraph:
    """Fixed-shape token-bucketed CUDA Graph runner for low-overhead Windows WDDM rollout inference."""

    _B_BUCKETS: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128, 256)
    _L_BUCKETS: tuple[int, ...] = (32, 64, 96, 128, 192, 256, 384, 512, MAX_TOKENS)

    def __init__(self, model: EntityTokenTransformer, *, device: torch.device, use_bf16: bool = True) -> None:
        self.model = model
        self.device = device
        self.use_bf16 = bool(use_bf16 and device.type == "cuda")
        self._graphs: dict[tuple[int, int], tuple[torch.cuda.CUDAGraph, dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def clear(self) -> None:
        self._graphs.clear()

    @torch.inference_mode()
    def forward(
        self,
        inputs: dict[str, torch.Tensor],
        action_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run graph-captured (or eager fallback) forward returning (logits [B, A], value [B])."""
        bsz, seq_len = inputs["token_mask"].shape
        if self.device.type != "cuda" or not torch.cuda.is_available() or bsz > self._B_BUCKETS[-1]:
            with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_bf16):
                pv = self.model(**inputs, action_mask=action_mask)
            return pv.logits, pv.value

        b_pad = _bucket_size(bsz, self._B_BUCKETS)
        l_pad = _bucket_size(seq_len, self._L_BUCKETS)
        key = (b_pad, l_pad)

        entry = self._graphs.get(key)
        if entry is None:
            static_in: dict[str, torch.Tensor] = {
                "token_features": torch.zeros((b_pad, l_pad, FEATURE_DIM), dtype=torch.float32, device=self.device),
                "token_type": torch.zeros((b_pad, l_pad), dtype=torch.int32, device=self.device),
                "primary_id": torch.zeros((b_pad, l_pad), dtype=torch.int32, device=self.device),
                "secondary_id": torch.zeros((b_pad, l_pad), dtype=torch.int32, device=self.device),
                "tertiary_id": torch.zeros((b_pad, l_pad), dtype=torch.int32, device=self.device),
                "owner_id": torch.zeros((b_pad, l_pad), dtype=torch.int32, device=self.device),
                "slot_id": torch.zeros((b_pad, l_pad), dtype=torch.int32, device=self.device),
                "subtype_id": torch.zeros((b_pad, l_pad), dtype=torch.int32, device=self.device),
                "token_mask": torch.zeros((b_pad, l_pad), dtype=torch.bool, device=self.device),
                "hand_token_idx": torch.full((b_pad, HAND_SLOTS), -1, dtype=torch.int64, device=self.device),
                "potion_token_idx": torch.full((b_pad, POTION_SLOTS), -1, dtype=torch.int64, device=self.device),
                "enemy_token_idx": torch.full((b_pad, MAX_ENEMIES), -1, dtype=torch.int64, device=self.device),
                "ally_token_idx": torch.full((b_pad, MAX_ALLIES), -1, dtype=torch.int64, device=self.device),
                "option_token_idx": torch.full((b_pad, SELECT_OPTION_SLOTS), -1, dtype=torch.int64, device=self.device),
            }
            # Ensure every padded row has token 0 valid and action 0 legal so forward never sees an empty row.
            static_in["token_mask"][:, 0] = True
            static_amask = torch.zeros((b_pad, ACTION_COUNT), dtype=torch.bool, device=self.device)
            static_amask[:, 0] = True

            # Warmup before capture on current stream (pre-populates StaticPrior cache in-place).
            self.model.eval()
            self.model.ensure_eval_cache()
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
                _ = self.model(**static_in, action_mask=static_amask, trim_padding=False)
            torch.cuda.synchronize(self.device)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
                    pv_cap = self.model(**static_in, action_mask=static_amask, trim_padding=False)
                out_logits = pv_cap.logits
                out_value = pv_cap.value
            entry = (graph, static_in, static_amask, out_logits, out_value)
            self._graphs[key] = entry

        # Refresh folded StaticPrior table in-place if weights were updated since last replay.
        self.model.ensure_eval_cache()
        graph, static_in, static_amask, out_logits, out_value = entry
        for k, t in inputs.items():
            dst = static_in[k]
            if k in _SEQ_TENSOR_KEYS:
                dst[:bsz, :seq_len].copy_(t, non_blocking=True)
                if seq_len < l_pad:
                    dst[:bsz, seq_len:].zero_()
                if bsz < b_pad:
                    dst[bsz:].zero_()
            else:
                dst[:bsz].copy_(t, non_blocking=True)
                if bsz < b_pad:
                    dst[bsz:].fill_(-1)
        static_in["token_mask"][:, 0] = True
        static_amask[:bsz].copy_(action_mask, non_blocking=True)
        if bsz < b_pad:
            static_amask[bsz:].zero_()
            static_amask[bsz:, 0] = True

        graph.replay()
        return out_logits[:bsz], out_value[:bsz]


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
    exploration_by_screen: Sequence[tuple[int, float]] = (),
    potion_exploration_eps: float = 0.0,
    choice_uniform: bool = True,
    popart: PopArtNormalizer | None = None,
    return_max_probs: bool = False,
    banned_card_ids: np.ndarray | torch.Tensor | None = None,
    plan_id: np.ndarray | torch.Tensor | None = None,
    cuda_graph_runner: BucketedInferenceGraph | None = None,
) -> tuple[np.ndarray, ...]:
    """Run batched inference to select actions, log_probs, state values (and optional state-only max_probs)."""
    was_training = model.training
    model.eval()
    try:
        inputs = collate_feature_batches(batches, action_masks, device=device)
        amask = inputs.pop("action_mask")
        autocast_enabled = use_bf16 and device.type == "cuda"
        ban_t = (
            torch.as_tensor(banned_card_ids, dtype=torch.long, device=device)
            if banned_card_ids is not None
            else None
        )
        plan_t = (
            torch.as_tensor(plan_id, dtype=torch.long, device=device)
            if plan_id is not None
            else None
        )
        if cuda_graph_runner is not None and ban_t is None and plan_t is None:
            logits_out, val_out = cuda_graph_runner.forward(inputs, amask)
        else:
            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=autocast_enabled,
            ):
                pv = model(
                    **inputs,
                    action_mask=amask,
                    banned_card_ids=ban_t,
                    plan_id=plan_t,
                    trim_padding=False,
                )
            logits_out, val_out = pv.logits, pv.value

        safe_logits = torch.where(
            amask, logits_out.float(), torch.full_like(logits_out.float(), float("-inf"))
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
        if not greedy and (strategic_epsilon > 0.0 or exploration_by_screen):
            screen_ids = inputs["subtype_id"][:, 0].long().clamp(0, max(int(s) for s in ScreenKind))
            eps_tbl = torch.from_numpy(
                _screen_lookup_table(
                    exploration_by_screen,
                    default_combat=0.0,
                    default_strategic=strategic_epsilon,
                    default_only_rew_rest=True,
                )
            ).to(device=device)
            eff_eps = eps_tbl[screen_ids]

        eff_pot_eps: float | torch.Tensor = 0.0
        if not greedy and potion_exploration_eps > 0.0:
            is_eb = _is_elite_or_boss_combat(
                inputs["token_type"],
                inputs["subtype_id"],
                inputs["token_features"],
                inputs["token_mask"],
            )
            eff_pot_eps = torch.where(
                is_eb,
                torch.full((len(batches),), float(potion_exploration_eps), device=device, dtype=torch.float32),
                torch.zeros((len(batches),), device=device, dtype=torch.float32),
            )

        if greedy:
            actions = safe_logits.argmax(dim=-1)
            _, log_probs, _ = masked_categorical_stats(
                logits_out, amask, actions=actions, temperature=1.0, validate=False
            )
        else:
            actions, log_probs, _ = masked_categorical_stats(
                logits_out,
                amask,
                actions=None,
                temperature=eff_temp,
                epsilon=eff_eps,
                potion_epsilon=eff_pot_eps,
                choice_uniform=choice_uniform,
                validate=False,
            )

        vals = val_out.float()
        if popart is not None and not _uses_symlog_distributional_value(model):
            vals = popart.denormalize(vals)
        # Merge outputs into a single D2H transfer (action indices 0..538 are exact in float32).
        if return_max_probs:
            if greedy:
                probs_all = F.softmax(safe_logits, dim=-1)
            elif isinstance(eff_temp, torch.Tensor):
                probs_all = F.softmax(safe_logits / eff_temp.unsqueeze(-1), dim=-1)
            else:
                probs_all = F.softmax(safe_logits / eff_temp, dim=-1)
            max_probs_t = probs_all.max(dim=-1).values
            packed = torch.stack(
                [actions.to(torch.float32), log_probs, vals, max_probs_t], dim=0
            ).cpu().numpy()
            return (
                packed[0].astype(np.int64),
                packed[1].astype(np.float32, copy=False),
                packed[2].astype(np.float32, copy=False),
                packed[3].astype(np.float32, copy=False),
            )
        packed = torch.stack([actions.to(torch.float32), log_probs, vals], dim=0).cpu().numpy()
        return (
            packed[0].astype(np.int64),
            packed[1].astype(np.float32, copy=False),
            packed[2].astype(np.float32, copy=False),
        )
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
        self.banned_cards: list[list[tuple[int, ...]]] = []
        self.plan_ids = np.zeros((rollout_steps, num_workers), dtype=np.int64)
        self._has_conditioning: bool = False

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
        self.banned_cards.clear()
        self.plan_ids.fill(0)
        self._has_conditioning = False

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
        banned_cards: Sequence[Sequence[int]] | None = None,
        plan_ids: Sequence[int] | None = None,
    ) -> None:
        if self.ptr >= self.rollout_steps:
            raise RuntimeError("RolloutBuffer is full")
        self.features.append(list(features))
        self.action_masks.append(list(action_masks))
        if banned_cards is not None:
            row_bans = [tuple(int(x) for x in b) for b in banned_cards]
            if any(row_bans):
                self._has_conditioning = True
            self.banned_cards.append(row_bans)
        else:
            self.banned_cards.append([() for _ in range(self.num_workers)])
        if plan_ids is not None:
            p_arr = np.asarray(plan_ids, dtype=np.int64)
            self.plan_ids[self.ptr] = p_arr
            if bool((p_arr != 0).any()):
                self._has_conditioning = True
        else:
            self.plan_ids[self.ptr] = 0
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

    def flatten_conditioning(
        self, *, max_ban_cards: int = 48
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        if not self._has_conditioning:
            return None, None
        flat_bans = [b for step in self.banned_cards for b in step]
        n = len(flat_bans)
        has_bans = any(flat_bans)
        ban_arr: np.ndarray | None = None
        if has_bans:
            ban_arr = np.zeros((n, max_ban_cards), dtype=np.int64)
            for i, b in enumerate(flat_bans):
                if b:
                    k = min(len(b), max_ban_cards)
                    ban_arr[i, :k] = b[:k]
        plan_flat = self.plan_ids.reshape(-1)
        plan_arr: np.ndarray | None = plan_flat if bool((plan_flat != 0).any()) else None
        return ban_arr, plan_arr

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
        self.worker_banned_cards: list[list[tuple[int, ...]]] = [[] for _ in range(num_workers)]
        self.worker_plan_ids: list[list[int]] = [[] for _ in range(num_workers)]
        self._has_conditioning: bool = False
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
            self.worker_banned_cards[w].clear()
            self.worker_plan_ids[w].clear()
        self._has_conditioning = False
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
        banned_cards: tuple[int, ...] = (),
        plan_id: int = 0,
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
        self.worker_banned_cards[worker_slot].append(banned_cards)
        pid = int(plan_id)
        self.worker_plan_ids[worker_slot].append(pid)
        if banned_cards or pid != 0:
            self._has_conditioning = True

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

    def flatten_conditioning(
        self, *, max_ban_cards: int = 48
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        if not self._has_conditioning:
            return None, None
        flat_bans: list[tuple[int, ...]] = []
        flat_plans: list[int] = []
        for w in range(self.num_workers):
            flat_bans.extend(self.worker_banned_cards[w])
            flat_plans.extend(self.worker_plan_ids[w])
        n = len(flat_bans)
        ban_arr: np.ndarray | None = None
        if any(flat_bans):
            ban_arr = np.zeros((n, max_ban_cards), dtype=np.int64)
            for i, b in enumerate(flat_bans):
                if b:
                    k = min(len(b), max_ban_cards)
                    ban_arr[i, :k] = b[:k]
        plan_np = np.asarray(flat_plans, dtype=np.int64)
        plan_arr: np.ndarray | None = plan_np if bool((plan_np != 0).any()) else None
        return ban_arr, plan_arr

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
        self._shadow_params: list[torch.Tensor] = [p.data for p in self.shadow.parameters()]

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        model_params = [p.data for p in model.parameters()]
        if self._shadow_params and hasattr(torch, "_foreach_lerp_"):
            torch._foreach_lerp_(self._shadow_params, model_params, 1.0 - d)
        else:
            for sp, mp in zip(self._shadow_params, model_params):
                sp.mul_(d).add_(mp, alpha=1.0 - d)
        for sb, mb in zip(self.shadow.buffers(), model.buffers()):
            sb.data.copy_(mb.data)
        invalidate = getattr(self.shadow, "invalidate_eval_cache", None)
        if callable(invalidate):
            invalidate()

    def state_dict(self) -> dict[str, Any]:
        return self.shadow.state_dict()

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.shadow.load_state_dict(state_dict)
        self._shadow_params = [p.data for p in self.shadow.parameters()]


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
    kickstart_pi_kl: float = 0.0
    kickstart_v_loss: float = 0.0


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
    kickstart_teacher: Any | None = None,
    kickstart_scale: float = 0.0,
    kickstart_phase: int = 1,
    taste_keep: np.ndarray | None = None,
    taste_add: np.ndarray | None = None,
    removal_priority_table: torch.Tensor | None = None,
    removal_coef: float = 0.0,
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

    use_symlog_bins = _uses_symlog_distributional_value(model)
    active_popart = None if use_symlog_bins else popart
    if active_popart is not None:
        extra_heads = [ema.shadow.value_head] if ema is not None else None  # type: ignore[union-attr]
        active_popart.update_and_preserve(returns_np, model.value_head, extra_heads=extra_heads)

    # Identify strategic screens (Map, Event, Shop, Reward, RestSite, CardSelect) from Token 0 subtype_id.
    screen_ids_np = np.asarray([int(f.subtype_ids[0]) for f in flat_features], dtype=np.int32)
    is_strategic_np = screen_ids_np != int(ScreenKind.COMBAT)
    max_probs_np = buffer.flatten_max_probs()
    win_t_np, win_m_np, hp_t_np, hp_m_np, fl_t_np, fl_m_np = buffer.flatten_aux()
    ban_ids_np, plan_ids_np = buffer.flatten_conditioning()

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
                screen_ids_np = screen_ids_np[keep_idx]
                is_strategic_np = is_strategic_np[keep_idx]
                win_t_np = win_t_np[keep_idx]
                win_m_np = win_m_np[keep_idx]
                hp_t_np = hp_t_np[keep_idx]
                hp_m_np = hp_m_np[keep_idx]
                fl_t_np = fl_t_np[keep_idx]
                fl_m_np = fl_m_np[keep_idx]
                if ban_ids_np is not None:
                    ban_ids_np = ban_ids_np[keep_idx]
                if plan_ids_np is not None:
                    plan_ids_np = plan_ids_np[keep_idx]
                if taste_keep is not None:
                    taste_keep = taste_keep[keep_idx]
                if taste_add is not None:
                    taste_add = taste_add[keep_idx]

    token_counts = np.asarray([int(f.token_count) for f in flat_features], dtype=np.int32)

    taste_keep_all = (
        torch.from_numpy(np.asarray(taste_keep, dtype=np.float32)).to(device=device)
        if taste_keep is not None
        else None
    )
    taste_add_all = (
        torch.from_numpy(np.asarray(taste_add, dtype=np.float32)).to(device=device)
        if taste_add is not None
        else None
    )

    ban_ids_all = (
        torch.from_numpy(ban_ids_np).to(device=device) if ban_ids_np is not None else None
    )
    plan_ids_all = (
        torch.from_numpy(plan_ids_np).to(device=device) if plan_ids_np is not None else None
    )

    actions_all = torch.from_numpy(actions_np).to(device=device)
    old_log_probs_all = torch.from_numpy(old_log_probs_np).to(device=device)
    old_values_all = torch.from_numpy(old_values_np).to(device=device)
    advantages_all = torch.from_numpy(norm_adv_np.astype(np.float32)).to(device=device)
    returns_all = torch.from_numpy(returns_np.astype(np.float32)).to(device=device)
    ent_tbl_np = _screen_lookup_table(
        config.ent_coef_by_screen,
        default_combat=1.0,
        default_strategic=float(config.strategic_ent_mult),
        default_only_rew_rest=False,
    )
    clamped_screens_np = np.clip(screen_ids_np, 0, len(ent_tbl_np) - 1)
    ent_weights_np = ent_tbl_np[clamped_screens_np].astype(np.float32)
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
    use_beh_eps = config.strategic_epsilon > 0.0 or bool(config.exploration_by_screen)
    eps_tbl_np = _screen_lookup_table(
        config.exploration_by_screen,
        default_combat=0.0,
        default_strategic=float(config.strategic_epsilon),
        default_only_rew_rest=True,
    )
    behavior_eps_all = (
        torch.from_numpy(eps_tbl_np[clamped_screens_np].astype(np.float32)).to(device=device)
        if use_beh_eps
        else None
    )
    win_t_all = torch.from_numpy(win_t_np).to(device=device)
    win_m_all = torch.from_numpy(win_m_np).to(device=device)
    hp_t_all = torch.from_numpy(hp_t_np).to(device=device)
    hp_m_all = torch.from_numpy(hp_m_np).to(device=device)
    fl_t_all = torch.from_numpy(fl_t_np).to(device=device)
    fl_m_all = torch.from_numpy(fl_m_np).to(device=device)
    if active_popart is not None:
        target_returns_all = active_popart.normalize(returns_all)
        target_old_values_all = active_popart.normalize(old_values_all)
    else:
        target_returns_all = returns_all
        target_old_values_all = old_values_all

    effective_ent_coef = config.ent_coef if ent_coef is None else ent_coef
    autocast_enabled = config.use_bf16 and device.type == "cuda"
    is_strategic_all = torch.from_numpy(is_strategic_np).to(device=device)
    zero_f32 = torch.zeros((), dtype=torch.float32, device=device)

    # Device-side accumulators eliminate all per-minibatch .item() GPU-CPU sync stalls under Windows WDDM:
    # [0]pg, [1]v, [2]aux, [3]ent, [4]tot, [5]kl, [6]clip, [7]gnorm,
    # [8]c_ent, [9]c_cnt, [10]s_ent, [11]s_cnt, [12]r_ent, [13]r_cnt, [14]rest_ent, [15]rest_cnt,
    # [16]kick_pi, [17]kick_v, [18]nonfinite_cnt
    stats_acc = torch.zeros(19, dtype=torch.float64, device=device)
    mb_total_count = 0
    epochs_run = 0

    for _epoch in range(config.ppo_epochs):
        epochs_run += 1
        epoch_kl_acc = torch.zeros((), dtype=torch.float64, device=device)
        epoch_mb_count = 0
        minibatches = _length_bucketed_minibatches(
            token_counts,
            config.minibatch_size,
            max_mb_tokens=config.max_mb_tokens,
        )

        for mb_idx in minibatches:
            idx_list = mb_idx.tolist()
            mb_feats = [flat_features[i] for i in idx_list]
            mb_masks = [flat_masks[i] for i in idx_list]
            batch_inputs = collate_feature_batches(mb_feats, mb_masks, device=device)
            mb_amask = batch_inputs.pop("action_mask")
            idx_t = torch.from_numpy(mb_idx).to(device=device, non_blocking=True)
            mb_actions = actions_all[idx_t]
            mb_old_log_probs = old_log_probs_all[idx_t]
            mb_old_values = target_old_values_all[idx_t]
            mb_adv = advantages_all[idx_t]
            mb_returns = target_returns_all[idx_t]
            mb_ban = ban_ids_all[idx_t] if ban_ids_all is not None else None
            mb_plan = plan_ids_all[idx_t] if plan_ids_all is not None else None

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=autocast_enabled,
            ):
                pv = model(
                    **batch_inputs,
                    action_mask=mb_amask,
                    banned_card_ids=mb_ban,
                    plan_id=mb_plan,
                    trim_padding=False,
                )

            mb_pot_eps: torch.Tensor | None = None
            if config.potion_exploration_eps > 0.0:
                is_eb_mb = _is_elite_or_boss_combat(
                    batch_inputs["token_type"],
                    batch_inputs["subtype_id"],
                    batch_inputs["token_features"],
                    batch_inputs["token_mask"],
                )
                mb_pot_eps = torch.where(
                    is_eb_mb,
                    torch.full(
                        (mb_amask.shape[0],),
                        float(config.potion_exploration_eps),
                        device=device,
                        dtype=torch.float32,
                    ),
                    torch.zeros((mb_amask.shape[0],), device=device, dtype=torch.float32),
                )

            if behavior_temps_all is not None or behavior_eps_all is not None or mb_pot_eps is not None:
                new_log_probs, entropy = _masked_behavior_and_entropy(
                    pv.logits,
                    mb_amask,
                    mb_actions,
                    temperature=behavior_temps_all[idx_t] if behavior_temps_all is not None else None,
                    epsilon=behavior_eps_all[idx_t] if behavior_eps_all is not None else None,
                    potion_epsilon=mb_pot_eps,
                    choice_uniform=config.use_choice_uniform,
                )
            else:
                _, new_log_probs, entropy = masked_categorical_stats(
                    pv.logits, mb_amask, actions=mb_actions, validate=False
                )
            if taste_keep_all is not None and taste_add_all is not None:
                from .taste import taste_log_prob

                new_log_probs = taste_log_prob(new_log_probs, taste_keep_all[idx_t], taste_add_all[idx_t])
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
                    symlog_targets=model.config.value_symlog,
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

            # Branchless device-side auxiliary losses (zero host-device syncs).
            aux_loss = zero_f32
            if config.aux_coef > 0.0 and pv.win_logit is not None:
                mb_win_m = win_m_all[idx_t]
                win_den = mb_win_m.sum()
                bce = F.binary_cross_entropy_with_logits(
                    pv.win_logit.float(), win_t_all[idx_t], reduction="none"
                )
                aux_loss = aux_loss + torch.where(
                    win_den > 0.0, (bce * mb_win_m).sum() / win_den.clamp_min(1.0), zero_f32
                )
                if pv.post_hp_logit is not None:
                    mb_hp_m = hp_m_all[idx_t]
                    hp_den = mb_hp_m.sum()
                    mse_hp = (torch.sigmoid(pv.post_hp_logit.float()) - hp_t_all[idx_t]).pow(2)
                    aux_loss = aux_loss + torch.where(
                        hp_den > 0.0, (mse_hp * mb_hp_m).sum() / hp_den.clamp_min(1.0), zero_f32
                    )
                if pv.rem_floors_logit is not None:
                    mb_fl_m = fl_m_all[idx_t]
                    fl_den = mb_fl_m.sum()
                    mse_fl = (torch.sigmoid(pv.rem_floors_logit.float()) - fl_t_all[idx_t]).pow(2)
                    aux_loss = aux_loss + torch.where(
                        fl_den > 0.0, (mse_fl * mb_fl_m).sum() / fl_den.clamp_min(1.0), zero_f32
                    )

            entropy_mean = entropy.mean()
            weighted_entropy = (entropy * ent_weights_all[idx_t]).mean()

            kick_pi_val: float | torch.Tensor = 0.0
            kick_v_val: float | torch.Tensor = 0.0
            if kickstart_teacher is not None and kickstart_scale > 0.0:
                kick_loss, kick_pi_val, kick_v_val = kickstart_teacher.distillation_loss(
                    pv,
                    batch_inputs,
                    mb_amask,
                    is_strategic=is_strategic_all[idx_t],
                    scale=kickstart_scale,
                    student_cfg=model.config,
                    return_tensors=True,
                )
                if kickstart_phase == 0:
                    # Phase 0 (teacher acts): distill teacher policy + value + aux without PPO surrogate.
                    loss = kick_loss + config.vf_coef * v_loss + config.aux_coef * aux_loss
                else:
                    loss = (
                        pg_loss
                        + config.vf_coef * v_loss
                        + config.aux_coef * aux_loss
                        - effective_ent_coef * weighted_entropy
                        + kick_loss
                    )
            else:
                loss = (
                    pg_loss
                    + config.vf_coef * v_loss
                    + config.aux_coef * aux_loss
                    - effective_ent_coef * weighted_entropy
                )

            if removal_priority_table is not None and removal_coef > 0.0:
                from .removal_rules import removal_teach_loss

                rem_loss, _, _ = removal_teach_loss(
                    pv.logits,
                    mb_amask,
                    batch_inputs,
                    removal_priority_table,
                    coef=removal_coef,
                )
                loss = loss + rem_loss

            loss.backward()
            grad_norm_t = nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            optimizer.step()
            if ema is not None:
                ema.update(model)

            with torch.no_grad():
                approx_kl_t = ((ratio - 1.0) - log_ratio).mean()
                clip_frac_t = ((ratio - 1.0).abs() > config.clip_eps).float().mean()
                has_choice = mb_amask.sum(dim=-1) > 1
                mb_screens = batch_inputs["subtype_id"][:, 0]
                is_c = ((mb_screens == int(ScreenKind.COMBAT)) & has_choice).to(torch.float64)
                is_s = ((mb_screens != int(ScreenKind.COMBAT)) & has_choice).to(torch.float64)
                is_rew = ((mb_screens == int(ScreenKind.REWARD)) & has_choice).to(torch.float64)
                mb_hp_ratio = batch_inputs["token_features"][:, 0, FEAT_IDX["hp_ratio"]]
                is_rest = (
                    (mb_screens == int(ScreenKind.REST_SITE))
                    & has_choice
                    & (mb_hp_ratio < REST_ENTROPY_HP_THRESHOLD)
                ).to(torch.float64)
                ent64 = entropy.detach().to(torch.float64)

                stats_acc[0] += pg_loss.detach().to(torch.float64)
                stats_acc[1] += v_loss.detach().to(torch.float64)
                stats_acc[2] += aux_loss.detach().to(torch.float64)
                stats_acc[3] += entropy_mean.detach().to(torch.float64)
                stats_acc[4] += loss.detach().to(torch.float64)
                stats_acc[5] += approx_kl_t.to(torch.float64)
                stats_acc[6] += clip_frac_t.to(torch.float64)
                stats_acc[7] += grad_norm_t.detach().to(torch.float64)
                stats_acc[8] += (ent64 * is_c).sum()
                stats_acc[9] += is_c.sum()
                stats_acc[10] += (ent64 * is_s).sum()
                stats_acc[11] += is_s.sum()
                stats_acc[12] += (ent64 * is_rew).sum()
                stats_acc[13] += is_rew.sum()
                stats_acc[14] += (ent64 * is_rest).sum()
                stats_acc[15] += is_rest.sum()
                stats_acc[16] += kick_pi_val
                stats_acc[17] += kick_v_val
                stats_acc[18] += (~torch.isfinite(loss.detach())).to(torch.float64)
                epoch_kl_acc += approx_kl_t.to(torch.float64)
                epoch_mb_count += 1
                mb_total_count += 1

        if config.target_kl is not None and epoch_mb_count > 0:
            mean_epoch_kl = float(epoch_kl_acc.item()) / float(epoch_mb_count)
            if mean_epoch_kl > 1.5 * config.target_kl:
                break

    s = stats_acc.cpu().tolist()
    if s[18] > 0.0:
        raise RuntimeError(f"Non-finite PPO loss detected in {int(s[18])} minibatch(es)")
    inv_mb = 1.0 / float(max(mb_total_count, 1))
    return PPOUpdateMetrics(
        policy_loss=float(s[0] * inv_mb),
        value_loss=float(s[1] * inv_mb),
        entropy=float(s[3] * inv_mb),
        total_loss=float(s[4] * inv_mb),
        approx_kl=float(s[5] * inv_mb),
        clip_fraction=float(s[6] * inv_mb),
        grad_norm=float(s[7] * inv_mb),
        explained_variance=explained_var,
        epochs_run=epochs_run,
        aux_loss=float(s[2] * inv_mb),
        kept_fraction=kept_fraction,
        combat_entropy=float(s[8] / s[9]) if s[9] > 0.0 else 0.0,
        strategic_entropy=float(s[10] / s[11]) if s[11] > 0.0 else 0.0,
        reward_entropy=float(s[12] / s[13]) if s[13] > 0.0 else 0.0,
        rest_entropy=float(s[14] / s[15]) if s[15] > 0.0 else 0.0,
        kickstart_pi_kl=float(s[16] * inv_mb),
        kickstart_v_loss=float(s[17] * inv_mb),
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

    # 1. Snapshot frozen target policy distributions pi_old(a|s) before aux updates.
    # Collate each length-bucketed minibatch directly to its tight local max_len so we never
    # allocate a multi-GB CPU dense array padded to global max_len across all replay rollouts.
    model.eval()
    p_old_all = torch.empty((total_samples, ACTION_COUNT), dtype=torch.float32)
    log_p_old_all = torch.empty((total_samples, ACTION_COUNT), dtype=torch.float32)
    snap_batches = _length_bucketed_minibatches(
        token_counts, mb_size, max_mb_tokens=config.max_mb_tokens, noise_scale=0.0
    )
    with torch.inference_mode():
        for mb_idx in snap_batches:
            idx_list = mb_idx.tolist()
            mb_feats = [feats[i] for i in idx_list]
            mb_masks = [masks[i] for i in idx_list]
            batch_inputs = collate_feature_batches(mb_feats, mb_masks, device=device)
            mb_amask = batch_inputs.pop("action_mask")
            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=autocast_enabled,
            ):
                pv = model(**batch_inputs, action_mask=mb_amask, trim_padding=False)
            safe_logits = torch.where(
                mb_amask,
                pv.logits.float(),
                torch.full_like(pv.logits.float(), float("-inf")),
            )
            log_p = F.log_softmax(safe_logits, dim=-1)
            p = torch.where(mb_amask, torch.exp(log_p), torch.zeros_like(log_p))
            idx_t = torch.from_numpy(mb_idx)
            p_old_all[idx_t] = p.cpu()
            log_p_old_all[idx_t] = log_p.cpu()

    returns_all = torch.from_numpy(returns_np)
    use_symlog_bins = _uses_symlog_distributional_value(model)
    if popart is not None and not use_symlog_bins:
        returns_all = popart.normalize(returns_all)
    returns_dev = returns_all.to(device=device)

    # 2. Auxiliary value regression + behavioral-cloning KL anchor with device-side accumulators
    # (zero per-minibatch .item() GPU-CPU sync stalls).
    model.train()
    ppg_stats = torch.zeros(4, dtype=torch.float64, device=device)
    mb_count = 0

    for _epoch in range(config.ppg_epochs):
        minibatches = _length_bucketed_minibatches(
            token_counts, mb_size, max_mb_tokens=config.max_mb_tokens
        )
        for mb_idx in minibatches:
            idx_list = mb_idx.tolist()
            mb_feats = [feats[i] for i in idx_list]
            mb_masks = [masks[i] for i in idx_list]
            batch_inputs = collate_feature_batches(mb_feats, mb_masks, device=device)
            mb_amask = batch_inputs.pop("action_mask")
            idx_cpu = torch.from_numpy(mb_idx)
            mb_p_old = p_old_all[idx_cpu].to(device=device, non_blocking=True)
            mb_log_p_old = log_p_old_all[idx_cpu].to(device=device, non_blocking=True)
            mb_returns = returns_dev[idx_cpu.to(device=device)]

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=autocast_enabled,
            ):
                pv = model(**batch_inputs, action_mask=mb_amask, trim_padding=False)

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
                    symlog_targets=model.config.value_symlog,
                )
            else:
                aux_v_loss = 0.5 * (pv.value.float() - mb_returns).pow(2).mean()
            loss = aux_v_loss + config.ppg_beta_clone * kl_loss

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            optimizer.step()
            if ema is not None:
                ema.update(model)

            with torch.no_grad():
                ppg_stats[0] += aux_v_loss.detach().to(torch.float64)
                ppg_stats[1] += kl_loss.detach().to(torch.float64)
                ppg_stats[2] += loss.detach().to(torch.float64)
                ppg_stats[3] += (~torch.isfinite(loss.detach())).to(torch.float64)
                mb_count += 1

    ps = ppg_stats.cpu().tolist()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if ps[3] > 0.0:
        raise RuntimeError(f"Non-finite PPG aux loss detected in {int(ps[3])} minibatch(es)")
    inv_mb = 1.0 / float(max(mb_count, 1))
    return PPGUpdateMetrics(
        aux_value_loss=float(ps[0] * inv_mb),
        clone_kl=float(ps[1] * inv_mb),
        total_loss=float(ps[2] * inv_mb),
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
