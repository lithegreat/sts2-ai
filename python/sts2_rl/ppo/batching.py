"""Dynamic-length tensor collation, pinned inference staging, and length-bucketed minibatching."""

from __future__ import annotations

import random
import threading
from typing import Any, Sequence

import numpy as np
import torch

from ..action_mask import ACTION_COUNT, HAND_SLOTS, POTION_SLOTS, SELECT_OPTION_SLOTS
from ..features import FEATURE_DIM, MAX_TOKENS, FastFeatureBatch, FeatureBatch, FeatureLimitError
from ..observation import MAX_ALLIES, MAX_ENEMIES

SEQ_TENSOR_KEYS = frozenset({
    "token_features", "token_type", "primary_id", "secondary_id",
    "tertiary_id", "owner_id", "slot_id", "subtype_id", "token_mask",
})

_INFER_STAGE_MAX_B = 256
_PTR_SLOTS_TUPLE = (HAND_SLOTS, POTION_SLOTS, MAX_ENEMIES, MAX_ALLIES, SELECT_OPTION_SLOTS)
_PTR_TOTAL = sum(_PTR_SLOTS_TUPLE)
_PTR_OFF_POT = HAND_SLOTS
_PTR_OFF_ENEMY = _PTR_OFF_POT + POTION_SLOTS
_PTR_OFF_ALLY = _PTR_OFF_ENEMY + MAX_ENEMIES
_PTR_OFF_OPT = _PTR_OFF_ALLY + MAX_ALLIES
_INFER_STAGE_LOCAL = threading.local()
_PIN_MAX_BYTES = 32 * 1024 * 1024


def _alloc_stage(shape: tuple[int, ...], dtype: torch.dtype, *, pin: bool) -> torch.Tensor:
    if pin:
        try:
            return torch.empty(shape, dtype=dtype, pin_memory=True)
        except RuntimeError:
            pass
    return torch.empty(shape, dtype=dtype)


def _get_infer_stage(pin: bool = True) -> dict[str, Any]:
    stage: dict[str, Any] | None = getattr(_INFER_STAGE_LOCAL, "stage", None)
    if stage is None:
        feat_buf = _alloc_stage((_INFER_STAGE_MAX_B * MAX_TOKENS * FEATURE_DIM,), torch.float32, pin=pin)
        stage = {
            "feat_buf": feat_buf,
            "meta_buf": _alloc_stage((7 * _INFER_STAGE_MAX_B * MAX_TOKENS,), torch.int32, pin=pin),
            "tmask_buf": _alloc_stage((_INFER_STAGE_MAX_B * MAX_TOKENS,), torch.bool, pin=pin),
            "ptr_buf": _alloc_stage((_INFER_STAGE_MAX_B, _PTR_TOTAL), torch.int64, pin=pin),
            "amask_buf": _alloc_stage((_INFER_STAGE_MAX_B, ACTION_COUNT), torch.bool, pin=pin),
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
        feat_np, meta_np, tmask_np, ptr_np = feat_t.numpy(), meta_t.numpy(), tmask_t.numpy(), ptr_t.numpy()
        tmask_np.fill(False)
    else:
        feat_np = np.zeros((bsz, max_len, FEATURE_DIM), dtype=np.float32)
        meta_np = np.zeros((7, bsz, max_len), dtype=np.int32)
        tmask_np = np.zeros((bsz, max_len), dtype=np.bool_)
        ptr_np = np.full((bsz, _PTR_TOTAL), -1, dtype=np.int64)

    type_np, prim_np, sec_np, tert_np, owner_np, slot_np, sub_np = meta_np
    hand_np = ptr_np[:, :_PTR_OFF_POT]
    pot_np = ptr_np[:, _PTR_OFF_POT:_PTR_OFF_ENEMY]
    enemy_np = ptr_np[:, _PTR_OFF_ENEMY:_PTR_OFF_ALLY]
    ally_np = ptr_np[:, _PTR_OFF_ALLY:_PTR_OFF_OPT]
    opt_np = ptr_np[:, _PTR_OFF_OPT:]

    for i, b in enumerate(batches):
        n = b.token_count
        if n <= 0 or n > MAX_TOKENS:
            raise FeatureLimitError(f"batch item {i} token_count {n} out of [1, {MAX_TOKENS}]")
        feat_np[i, :n, :] = b.token_features if isinstance(b, FastFeatureBatch) else np.asarray(b.token_features, dtype=np.float32)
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
        t_type, t_prim, t_sec, t_tert, t_owner, t_slot, t_sub = meta_t.to(device=dev, non_blocking=nb).unbind(0)
        t_hand, t_pot, t_enemy, t_ally, t_opt = torch.split(ptr_t.to(device=dev, non_blocking=nb), _PTR_SLOTS_TUPLE, dim=1)
        out: dict[str, torch.Tensor] = {
            "token_features": feat_t.to(device=dev, non_blocking=nb),
            "token_type": t_type, "primary_id": t_prim, "secondary_id": t_sec, "tertiary_id": t_tert,
            "owner_id": t_owner, "slot_id": t_slot, "subtype_id": t_sub,
            "token_mask": tmask_t.to(device=dev, non_blocking=nb),
            "hand_token_idx": t_hand, "potion_token_idx": t_pot, "enemy_token_idx": t_enemy,
            "ally_token_idx": t_ally, "option_token_idx": t_opt,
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

    allow_pin = dev.type == "cuda" and bsz >= 128

    def _to_dev(arr: np.ndarray) -> torch.Tensor:
        if not arr.flags.c_contiguous:
            arr = np.ascontiguousarray(arr)
        t = torch.from_numpy(arr)
        if allow_pin and arr.nbytes <= _PIN_MAX_BYTES:
            try:
                return t.pin_memory().to(device=dev, non_blocking=True)
            except RuntimeError:
                pass
        return t.to(device=dev)

    t_type, t_prim, t_sec, t_tert, t_owner, t_slot, t_sub = _to_dev(meta_np).unbind(0)
    t_hand, t_pot, t_enemy, t_ally, t_opt = torch.split(_to_dev(ptr_np), _PTR_SLOTS_TUPLE, dim=1)
    out = {
        "token_features": _to_dev(feat_np),
        "token_type": t_type, "primary_id": t_prim, "secondary_id": t_sec, "tertiary_id": t_tert,
        "owner_id": t_owner, "slot_id": t_slot, "subtype_id": t_sub,
        "token_mask": _to_dev(tmask_np),
        "hand_token_idx": t_hand, "potion_token_idx": t_pot, "enemy_token_idx": t_enemy,
        "ally_token_idx": t_ally, "option_token_idx": t_opt,
    }
    if action_masks is not None:
        if len(action_masks) != bsz:
            raise ValueError("action_masks length must match batches length")
        amask_np = np.stack(action_masks, axis=0) if isinstance(action_masks[0], np.ndarray) else np.asarray(action_masks, dtype=np.bool_)
        if amask_np.shape != (bsz, ACTION_COUNT):
            raise ValueError(f"action_masks must have shape ({bsz}, {ACTION_COUNT})")
        out["action_mask"] = _to_dev(amask_np)
    return out


def length_bucketed_minibatches(
    token_counts: np.ndarray,
    mb_size: int,
    *,
    max_mb_tokens: int | None = None,
    noise_scale: float = 8.0,
) -> list[np.ndarray]:
    """Partition sample indices into length-grouped minibatches with optional padded-token budget."""
    n = int(len(token_counts))
    if n == 0:
        return []
    mb = max(1, int(mb_size))
    order = np.argsort(token_counts.astype(np.float32) + np.random.uniform(-noise_scale, noise_scale, size=n).astype(np.float32), kind="mergesort")
    if not max_mb_tokens or max_mb_tokens <= 0:
        batches = [order[start : start + mb] for start in range(0, n, mb)]
    else:
        budget = int(max_mb_tokens)
        batches = []
        start = 0
        while start < n:
            cur_max = int(token_counts[order[start]])
            end = start + 1
            limit = min(n, start + mb)
            while end < limit:
                cand_max = max(cur_max, int(token_counts[order[end]]))
                if (end - start + 1) * cand_max > budget:
                    break
                cur_max = cand_max
                end += 1
            batches.append(order[start:end])
            start = end
    random.shuffle(batches)
    return batches
