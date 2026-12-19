"""Dynamic-length tensor collation, double-buffered pinned staging, prefetching, and micro-batching."""

from __future__ import annotations

import logging
import random
import threading
from typing import Any, Iterator, Sequence

import numpy as np
import torch

logger = logging.getLogger(__name__)

from ..action_mask import ACTION_COUNT, HAND_SLOTS, POTION_SLOTS, SELECT_OPTION_SLOTS
from ..features import FEATURE_DIM, MAX_TOKENS, FastFeatureBatch, FeatureBatch, FeatureLimitError
from ..observation import MAX_ALLIES, MAX_ENEMIES

SEQ_TENSOR_KEYS = frozenset({
    "token_features", "token_type", "primary_id", "secondary_id",
    "tertiary_id", "owner_id", "slot_id", "subtype_id", "token_mask",
})

_PTR_SLOTS_TUPLE = (HAND_SLOTS, POTION_SLOTS, MAX_ENEMIES, MAX_ALLIES, SELECT_OPTION_SLOTS)
_PTR_TOTAL = sum(_PTR_SLOTS_TUPLE)
_PTR_OFF_POT = HAND_SLOTS
_PTR_OFF_ENEMY = _PTR_OFF_POT + POTION_SLOTS
_PTR_OFF_ALLY = _PTR_OFF_ENEMY + MAX_ENEMIES
_PTR_OFF_OPT = _PTR_OFF_ALLY + MAX_ALLIES
_STAGE_RING_LOCAL = threading.local()
_DEFAULT_RING_SLOTS = 2
_MAX_PINNED_TOKENS = 131072  # 131k tokens -> ~50 MB float32 pinned slot; covers 512x256 / 1024x128 micro-batches


def _alloc_stage(shape: tuple[int, ...], dtype: torch.dtype, *, pin: bool) -> torch.Tensor:
    if pin:
        try:
            return torch.empty(shape, dtype=dtype, pin_memory=True)
        except RuntimeError:
            pass
    return torch.empty(shape, dtype=dtype)


class _PinnedStageSlot:
    """One resizable pinned host staging buffer with an optional CUDA copy-completion event."""

    def __init__(self, cap_tokens: int, cap_batch: int, *, pin: bool = True) -> None:
        self.cap_tokens = 0
        self.cap_batch = 0
        self.pin = pin
        self.pinned = False
        self.event: torch.cuda.Event | None = None
        self.feat_buf: torch.Tensor
        self.meta_buf: torch.Tensor
        self.tmask_buf: torch.Tensor
        self.ptr_buf: torch.Tensor
        self.amask_buf: torch.Tensor
        self.ensure(cap_tokens, cap_batch)

    def ensure(self, need_tokens: int, need_batch: int) -> None:
        if need_tokens <= self.cap_tokens and need_batch <= self.cap_batch:
            return
        if self.event is not None:
            self.event.synchronize()
            self.event = None
        new_tokens = max(self.cap_tokens, need_tokens, 65536)
        new_batch = max(self.cap_batch, need_batch, 512)
        self.feat_buf = _alloc_stage((new_tokens * FEATURE_DIM,), torch.float32, pin=self.pin)
        self.meta_buf = _alloc_stage((7 * new_tokens,), torch.int32, pin=self.pin)
        self.tmask_buf = _alloc_stage((new_tokens,), torch.bool, pin=self.pin)
        self.ptr_buf = _alloc_stage((new_batch, _PTR_TOTAL), torch.int64, pin=self.pin)
        self.amask_buf = _alloc_stage((new_batch, ACTION_COUNT), torch.bool, pin=self.pin)
        self.cap_tokens = new_tokens
        self.cap_batch = new_batch
        self.pinned = bool(self.feat_buf.is_pinned())


class _PinnedStageRing:
    """Thread-local double-buffered pinned host staging ring for zero-stall async H2D DMA."""

    def __init__(self, n_slots: int = _DEFAULT_RING_SLOTS, *, pin: bool = True) -> None:
        self.slots = [_PinnedStageSlot(65536, 512, pin=pin) for _ in range(max(1, n_slots))]
        self.cursor = 0

    def acquire(self, need_tokens: int, need_batch: int) -> _PinnedStageSlot:
        slot = self.slots[self.cursor]
        self.cursor = (self.cursor + 1) % len(self.slots)
        if slot.event is not None:
            slot.event.synchronize()
            slot.event = None
        slot.ensure(need_tokens, need_batch)
        return slot


def _get_stage_ring() -> _PinnedStageRing:
    ring: _PinnedStageRing | None = getattr(_STAGE_RING_LOCAL, "ring", None)
    if ring is None:
        ring = _PinnedStageRing(n_slots=_DEFAULT_RING_SLOTS, pin=True)
        _STAGE_RING_LOCAL.ring = ring
    return ring


def _fill_host_arrays(
    batches: Sequence[FeatureBatch | FastFeatureBatch],
    max_len: int,
    feat_np: np.ndarray,
    meta_np: np.ndarray,
    tmask_np: np.ndarray,
    ptr_np: np.ndarray,
    *,
    dirty_stage: bool,
) -> None:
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
        if isinstance(b, FastFeatureBatch):
            feat_np[i, :n, :] = b.token_features
            if b.ptr_array is not None:
                ptr_np[i] = b.ptr_array
            else:
                hand_np[i] = b.hand_token_indices
                pot_np[i] = b.potion_token_indices
                enemy_np[i] = b.enemy_token_indices
                ally_np[i] = b.ally_token_indices
                opt_np[i] = b.option_token_indices
        else:
            feat_np[i, :n, :] = np.asarray(b.token_features, dtype=np.float32)
            hand_np[i] = b.hand_token_indices
            pot_np[i] = b.potion_token_indices
            enemy_np[i] = b.enemy_token_indices
            ally_np[i] = b.ally_token_indices
            opt_np[i] = b.option_token_indices
        type_np[i, :n] = b.token_types
        prim_np[i, :n] = b.primary_ids
        sec_np[i, :n] = b.secondary_ids
        tert_np[i, :n] = b.tertiary_ids
        owner_np[i, :n] = b.owner_ids
        slot_np[i, :n] = b.slot_ids
        sub_np[i, :n] = b.subtype_ids
        tmask_np[i, :n] = True
        if dirty_stage and n < max_len:
            feat_np[i, n:, :] = 0.0
            meta_np[:, i, n:] = 0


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
    total_tokens = bsz * max_len
    if dev.type == "cuda" and total_tokens <= _MAX_PINNED_TOKENS:
        slot = _get_stage_ring().acquire(total_tokens, bsz)
        feat_t = slot.feat_buf[: total_tokens * FEATURE_DIM].view(bsz, max_len, FEATURE_DIM)
        meta_t = slot.meta_buf[: 7 * total_tokens].view(7, bsz, max_len)
        tmask_t = slot.tmask_buf[:total_tokens].view(bsz, max_len)
        ptr_t = slot.ptr_buf[:bsz]
        feat_np, meta_np, tmask_np, ptr_np = feat_t.numpy(), meta_t.numpy(), tmask_t.numpy(), ptr_t.numpy()
        tmask_np.fill(False)
        _fill_host_arrays(batches, max_len, feat_np, meta_np, tmask_np, ptr_np, dirty_stage=True)

        nb = slot.pinned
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
            amask_t = slot.amask_buf[:bsz]
            amask_np = amask_t.numpy()
            if isinstance(action_masks[0], np.ndarray):
                np.stack(action_masks, axis=0, out=amask_np)
            else:
                amask_np[:] = np.asarray(action_masks, dtype=np.bool_)
            out["action_mask"] = amask_t.to(device=dev, non_blocking=nb)
        if nb:
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream(dev))
            slot.event = ev
        return out

    feat_np = np.zeros((bsz, max_len, FEATURE_DIM), dtype=np.float32)
    meta_np = np.zeros((7, bsz, max_len), dtype=np.int32)
    tmask_np = np.zeros((bsz, max_len), dtype=np.bool_)
    ptr_np = np.full((bsz, _PTR_TOTAL), -1, dtype=np.int64)
    _fill_host_arrays(batches, max_len, feat_np, meta_np, tmask_np, ptr_np, dirty_stage=False)

    def _to_dev(arr: np.ndarray) -> torch.Tensor:
        if not arr.flags.c_contiguous:
            arr = np.ascontiguousarray(arr)
        return torch.from_numpy(arr).to(device=dev)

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


def partition_logical_minibatches(
    token_counts: np.ndarray,
    minibatch_size: int,
    *,
    micro_batch_size: int = 0,
    max_mb_tokens: int | None = None,
) -> list[list[np.ndarray]]:
    """Unbiased random logical minibatches, each split into length-sorted micro-batches (SpireNet style).

    Returns a list of logical minibatches; each logical minibatch is a list of micro-batch index arrays
    whose samples have homogeneous token lengths (minimal padding) while the logical minibatch itself
    remains an unbiased uniform draw over the full iteration.
    """
    n = int(len(token_counts))
    if n == 0:
        return []
    mb = max(1, int(minibatch_size))
    micro_cap = mb if micro_batch_size <= 0 else max(1, min(mb, int(micro_batch_size)))
    budget = int(max_mb_tokens) if (max_mb_tokens is not None and max_mb_tokens > 0) else 0

    perm = np.random.permutation(n)
    logical_batches: list[list[np.ndarray]] = []
    for start in range(0, n, mb):
        chunk = perm[start : start + mb]
        if len(chunk) == 0:
            continue
        # Sort descending inside each logical minibatch so micro-batches pack with minimal padding.
        sub_order = chunk[np.argsort(-token_counts[chunk], kind="stable")]
        micros: list[np.ndarray] = []
        pos = 0
        m = len(sub_order)
        while pos < m:
            cur_max = int(token_counts[sub_order[pos]])
            limit = min(m, pos + micro_cap)
            if budget > 0:
                end = pos + 1
                while end < limit:
                    # Since sorted descending, cur_max is already the max length of this micro-batch.
                    if (end - pos + 1) * cur_max > budget:
                        break
                    end += 1
            else:
                end = limit
            micros.append(sub_order[pos:end])
            pos = end
        logical_batches.append(micros)
    return logical_batches


def iter_prefetched_microbatches(
    micro_index_list: Sequence[np.ndarray],
    flat_features: Sequence[FeatureBatch | FastFeatureBatch],
    flat_masks: Sequence[Any],
    *,
    device: torch.device,
    prefetch: bool = True,
) -> Iterator[tuple[np.ndarray, dict[str, torch.Tensor]]]:
    """Yield (idx_np, collated_tensors) using the persistent pinned staging ring with async H2D DMA."""
    del prefetch  # Single-thread persistent pinned ring avoids WDDM cross-thread cudaHostAlloc & context stalls.
    for idx_np in micro_index_list:
        idx_list = idx_np.tolist()
        yield idx_np, collate_feature_batches(
            [flat_features[i] for i in idx_list], [flat_masks[i] for i in idx_list], device=device
        )


_GPU_SAMPLE_BLOCK_MAX_TOKENS = 5_000_000


class GpuSampleBlock:
    """Zero-GIL GPU-resident flat SampleBlock for O(1)-sync micro-batch gathering during PPO updates."""

    def __init__(
        self,
        flat_features: Sequence[FeatureBatch | FastFeatureBatch],
        flat_masks: Sequence[Any],
        *,
        device: torch.device,
        token_counts: np.ndarray,
    ) -> None:
        n = len(flat_features)
        lengths = np.asarray(token_counts, dtype=np.int64)
        total_tokens = int(lengths.sum())
        offsets = np.empty((n,), dtype=np.int64)
        offsets[0] = 0
        if n > 1:
            np.cumsum(lengths[:-1], out=offsets[1:])

        all_fast = all(isinstance(b, FastFeatureBatch) for b in flat_features)
        if all_fast:
            feat_cat = np.concatenate([b.token_features for b in flat_features], axis=0)  # type: ignore[arg-type]
            meta_cat = np.empty((7, total_tokens), dtype=np.int16)
            meta_cat[0] = np.concatenate([b.token_types for b in flat_features], axis=0)  # type: ignore[arg-type]
            meta_cat[1] = np.concatenate([b.primary_ids for b in flat_features], axis=0)  # type: ignore[arg-type]
            meta_cat[2] = np.concatenate([b.secondary_ids for b in flat_features], axis=0)  # type: ignore[arg-type]
            meta_cat[3] = np.concatenate([b.tertiary_ids for b in flat_features], axis=0)  # type: ignore[arg-type]
            meta_cat[4] = np.concatenate([b.owner_ids for b in flat_features], axis=0)  # type: ignore[arg-type]
            meta_cat[5] = np.concatenate([b.slot_ids for b in flat_features], axis=0)  # type: ignore[arg-type]
            meta_cat[6] = np.concatenate([b.subtype_ids for b in flat_features], axis=0)  # type: ignore[arg-type]
            if flat_features[0].ptr_array is not None:  # type: ignore[union-attr]
                ptr_cat = np.stack([b.ptr_array for b in flat_features], axis=0)  # type: ignore[union-attr]
            else:
                ptr_cat = np.empty((n, _PTR_TOTAL), dtype=np.int16)
                for i, b in enumerate(flat_features):
                    ptr_cat[i, :_PTR_OFF_POT] = b.hand_token_indices
                    ptr_cat[i, _PTR_OFF_POT:_PTR_OFF_ENEMY] = b.potion_token_indices
                    ptr_cat[i, _PTR_OFF_ENEMY:_PTR_OFF_ALLY] = b.enemy_token_indices
                    ptr_cat[i, _PTR_OFF_ALLY:_PTR_OFF_OPT] = b.ally_token_indices
                    ptr_cat[i, _PTR_OFF_OPT:] = b.option_token_indices
        else:
            feat_cat = np.empty((total_tokens, FEATURE_DIM), dtype=np.float32)
            meta_cat = np.empty((7, total_tokens), dtype=np.int16)
            ptr_cat = np.empty((n, _PTR_TOTAL), dtype=np.int16)
            pos = 0
            for i, b in enumerate(flat_features):
                k = int(lengths[i])
                feat_cat[pos : pos + k] = b.token_features
                meta_cat[0, pos : pos + k] = b.token_types
                meta_cat[1, pos : pos + k] = b.primary_ids
                meta_cat[2, pos : pos + k] = b.secondary_ids
                meta_cat[3, pos : pos + k] = b.tertiary_ids
                meta_cat[4, pos : pos + k] = b.owner_ids
                meta_cat[5, pos : pos + k] = b.slot_ids
                meta_cat[6, pos : pos + k] = b.subtype_ids
                ptr_cat[i, :_PTR_OFF_POT] = b.hand_token_indices
                ptr_cat[i, _PTR_OFF_POT:_PTR_OFF_ENEMY] = b.potion_token_indices
                ptr_cat[i, _PTR_OFF_ENEMY:_PTR_OFF_ALLY] = b.enemy_token_indices
                ptr_cat[i, _PTR_OFF_ALLY:_PTR_OFF_OPT] = b.ally_token_indices
                ptr_cat[i, _PTR_OFF_OPT:] = b.option_token_indices
                pos += k

        amask_cat = np.stack(flat_masks, axis=0) if isinstance(flat_masks[0], np.ndarray) else np.asarray(flat_masks, dtype=np.bool_)

        self.device = device
        self.total_tokens = total_tokens
        self.feat_gpu = torch.from_numpy(np.ascontiguousarray(feat_cat)).to(device=device, non_blocking=True)
        # Transpose meta to [SumL, 7] so a single 2D gather fetches all 7 metadata fields coalesced.
        self.meta_gpu = torch.from_numpy(np.ascontiguousarray(meta_cat.T)).to(device=device, dtype=torch.int32, non_blocking=True)
        self.ptr_gpu = torch.from_numpy(np.ascontiguousarray(ptr_cat)).to(device=device, dtype=torch.int64, non_blocking=True)
        self.amask_gpu = torch.from_numpy(np.ascontiguousarray(amask_cat)).to(device=device, non_blocking=True)
        self.offsets_gpu = torch.from_numpy(offsets).to(device=device, non_blocking=True)
        self.lengths_gpu = torch.from_numpy(lengths).to(device=device, non_blocking=True)
        self._arange_gpu = torch.arange(MAX_TOKENS, dtype=torch.int64, device=device)

    @classmethod
    def try_build_from_packed(
        cls,
        flat_feat: np.ndarray,
        flat_meta: np.ndarray,
        ptrs: np.ndarray,
        action_masks: np.ndarray,
        lengths: np.ndarray,
        *,
        device: torch.device,
    ) -> "GpuSampleBlock | None":
        """Direct zero-Python-object upload from contiguous PackedRolloutBatch arrays."""
        if device.type != "cuda" or len(lengths) == 0:
            return None
        lens64 = np.asarray(lengths, dtype=np.int64)
        total_tokens = int(lens64.sum())
        if total_tokens <= 0:
            return None
        if total_tokens > _GPU_SAMPLE_BLOCK_MAX_TOKENS:
            logger.warning(
                "GpuSampleBlock (packed) bypassed: total_tokens=%d exceeds limit=%d; falling back to CPU collation",
                total_tokens,
                _GPU_SAMPLE_BLOCK_MAX_TOKENS,
            )
            return None
        try:
            obj = cls.__new__(cls)
            n = int(len(lens64))
            offsets = np.empty((n,), dtype=np.int64)
            offsets[0] = 0
            if n > 1:
                np.cumsum(lens64[:-1], out=offsets[1:])
            obj.device = device
            obj.total_tokens = total_tokens
            obj.feat_gpu = torch.from_numpy(np.ascontiguousarray(flat_feat)).to(device=device, non_blocking=True)
            obj.meta_gpu = torch.from_numpy(np.ascontiguousarray(flat_meta.T)).to(device=device, dtype=torch.int32, non_blocking=True)
            obj.ptr_gpu = torch.from_numpy(np.ascontiguousarray(ptrs)).to(device=device, dtype=torch.int64, non_blocking=True)
            obj.amask_gpu = torch.from_numpy(np.ascontiguousarray(action_masks)).to(device=device, non_blocking=True)
            obj.offsets_gpu = torch.from_numpy(offsets).to(device=device, non_blocking=True)
            obj.lengths_gpu = torch.from_numpy(lens64).to(device=device, non_blocking=True)
            obj._arange_gpu = torch.arange(MAX_TOKENS, dtype=torch.int64, device=device)
            return obj
        except RuntimeError as exc:
            logger.warning("GpuSampleBlock (packed) allocation failed (%s); falling back to CPU collation", exc)
            return None

    @classmethod
    def try_build(
        cls,
        flat_features: Sequence[FeatureBatch | FastFeatureBatch],
        flat_masks: Sequence[Any],
        *,
        device: torch.device,
        token_counts: np.ndarray,
    ) -> "GpuSampleBlock | None":
        if device.type != "cuda" or len(flat_features) == 0:
            return None
        total_tokens = int(token_counts.sum())
        if total_tokens <= 0:
            return None
        if total_tokens > _GPU_SAMPLE_BLOCK_MAX_TOKENS:
            logger.warning(
                "GpuSampleBlock bypassed: total_tokens=%d exceeds limit=%d; falling back to CPU collation",
                total_tokens,
                _GPU_SAMPLE_BLOCK_MAX_TOKENS,
            )
            return None
        try:
            return cls(flat_features, flat_masks, device=device, token_counts=token_counts)
        except RuntimeError as exc:
            logger.warning("GpuSampleBlock allocation failed (%s); falling back to CPU collation", exc)
            return None

    def gather(self, idx_t: torch.Tensor, max_len: int) -> dict[str, torch.Tensor]:
        ar = self._arange_gpu[:max_len].unsqueeze(0)
        lens = self.lengths_gpu[idx_t].unsqueeze(1)
        tmask = ar < lens
        pos = (self.offsets_gpu[idx_t].unsqueeze(1) + ar).clamp_max(self.total_tokens - 1)
        feat = self.feat_gpu[pos] * tmask.unsqueeze(-1)
        meta = self.meta_gpu[pos] * tmask.unsqueeze(-1)
        t_type, t_prim, t_sec, t_tert, t_owner, t_slot, t_sub = meta.unbind(-1)
        t_hand, t_pot, t_enemy, t_ally, t_opt = torch.split(self.ptr_gpu[idx_t], _PTR_SLOTS_TUPLE, dim=1)
        return {
            "token_features": feat,
            "token_type": t_type, "primary_id": t_prim, "secondary_id": t_sec, "tertiary_id": t_tert,
            "owner_id": t_owner, "slot_id": t_slot, "subtype_id": t_sub,
            "token_mask": tmask,
            "hand_token_idx": t_hand, "potion_token_idx": t_pot, "enemy_token_idx": t_enemy,
            "ally_token_idx": t_ally, "option_token_idx": t_opt,
            "action_mask": self.amask_gpu[idx_t],
        }
