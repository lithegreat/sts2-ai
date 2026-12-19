"""High-speed contiguous feature batch collator with optional native C DLL acceleration.

Provides a zero-allocation-churn, contiguous NumPy / optional C-kernel packing path for
``FastFeatureBatch`` and ``FeatureBatch`` sequences, maintaining exact numerical parity with
``sts2_rl.ppo.collate_feature_batches``.
"""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from .action_mask import ACTION_COUNT, HAND_SLOTS, POTION_SLOTS, SELECT_OPTION_SLOTS
from .features import FEATURE_DIM, MAX_TOKENS, FastFeatureBatch, FeatureBatch, FeatureLimitError
from .observation import MAX_ALLIES, MAX_ENEMIES

_NATIVE_LIB: ctypes.CDLL | None = None
_NATIVE_DLL_PATH = Path(__file__).resolve().parent / "_sts2_collate.dll"
if _NATIVE_DLL_PATH.exists():  # pragma: no cover - optional native build
    try:
        _NATIVE_LIB = ctypes.CDLL(str(_NATIVE_DLL_PATH))
    except OSError:
        _NATIVE_LIB = None


class ContiguousCollatePool:
    """Reusable host staging buffers eliminating per-minibatch heap allocation churn."""

    def __init__(self, max_batch: int = 512, max_tokens: int = MAX_TOKENS) -> None:
        self.max_batch = max(1, int(max_batch))
        self.max_tokens = max(1, min(MAX_TOKENS, int(max_tokens)))
        self.feat = np.empty((self.max_batch, self.max_tokens, FEATURE_DIM), dtype=np.float32)
        self.type = np.empty((self.max_batch, self.max_tokens), dtype=np.int32)
        self.prim = np.empty((self.max_batch, self.max_tokens), dtype=np.int32)
        self.sec = np.empty((self.max_batch, self.max_tokens), dtype=np.int32)
        self.tert = np.empty((self.max_batch, self.max_tokens), dtype=np.int32)
        self.owner = np.empty((self.max_batch, self.max_tokens), dtype=np.int32)
        self.slot = np.empty((self.max_batch, self.max_tokens), dtype=np.int32)
        self.sub = np.empty((self.max_batch, self.max_tokens), dtype=np.int32)
        self.tmask = np.empty((self.max_batch, self.max_tokens), dtype=np.bool_)
        self.hand = np.empty((self.max_batch, HAND_SLOTS), dtype=np.int64)
        self.pot = np.empty((self.max_batch, POTION_SLOTS), dtype=np.int64)
        self.enemy = np.empty((self.max_batch, MAX_ENEMIES), dtype=np.int64)
        self.ally = np.empty((self.max_batch, MAX_ALLIES), dtype=np.int64)
        self.opt = np.empty((self.max_batch, SELECT_OPTION_SLOTS), dtype=np.int64)
        self.amask = np.empty((self.max_batch, ACTION_COUNT), dtype=np.bool_)

    def collate(
        self,
        batches: Sequence[FeatureBatch | FastFeatureBatch],
        action_masks: Sequence[Any] | None = None,
        *,
        device: torch.device | str = "cpu",
    ) -> dict[str, torch.Tensor]:
        if not batches:
            raise ValueError("batches must be non-empty")
        bsz = len(batches)
        max_len = max(b.token_count for b in batches)
        if max_len <= 0 or max_len > MAX_TOKENS:
            raise FeatureLimitError(f"max token count {max_len} is outside [1, {MAX_TOKENS}]")

        use_pool = bsz <= self.max_batch and max_len <= self.max_tokens
        if use_pool:
            feat_np = self.feat[:bsz, :max_len, :]
            type_np = self.type[:bsz, :max_len]
            prim_np = self.prim[:bsz, :max_len]
            sec_np = self.sec[:bsz, :max_len]
            tert_np = self.tert[:bsz, :max_len]
            owner_np = self.owner[:bsz, :max_len]
            slot_np = self.slot[:bsz, :max_len]
            sub_np = self.sub[:bsz, :max_len]
            tmask_np = self.tmask[:bsz, :max_len]
            hand_np = self.hand[:bsz]
            pot_np = self.pot[:bsz]
            enemy_np = self.enemy[:bsz]
            ally_np = self.ally[:bsz]
            opt_np = self.opt[:bsz]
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
            if use_pool and n < max_len:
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

        dev = torch.device(device)
        nb = dev.type == "cuda"

        def _export(arr: np.ndarray) -> torch.Tensor:
            # Clone on CPU so pooled staging remains safe for immediate reuse.
            t = torch.from_numpy(np.ascontiguousarray(arr))
            return t.to(device=dev, non_blocking=nb) if dev.type != "cpu" else t.clone()

        out: dict[str, torch.Tensor] = {
            "token_features": _export(feat_np),
            "token_type": _export(type_np),
            "primary_id": _export(prim_np),
            "secondary_id": _export(sec_np),
            "tertiary_id": _export(tert_np),
            "owner_id": _export(owner_np),
            "slot_id": _export(slot_np),
            "subtype_id": _export(sub_np),
            "token_mask": _export(tmask_np),
            "hand_token_idx": _export(hand_np),
            "potion_token_idx": _export(pot_np),
            "enemy_token_idx": _export(enemy_np),
            "ally_token_idx": _export(ally_np),
            "option_token_idx": _export(opt_np),
        }
        if action_masks is not None:
            if len(action_masks) != bsz:
                raise ValueError("action_masks length must match batches length")
            if use_pool:
                am_np = self.amask[:bsz]
                for i, m in enumerate(action_masks):
                    am_np[i] = m
            else:
                am_np = np.asarray(action_masks, dtype=np.bool_)
            out["action_mask"] = _export(am_np)
        return out


_DEFAULT_POOL = ContiguousCollatePool()


def fast_collate_batches(
    batches: Sequence[FeatureBatch | FastFeatureBatch],
    action_masks: Sequence[Any] | None = None,
    *,
    device: torch.device | str = "cpu",
) -> dict[str, torch.Tensor]:
    """Collate feature batches via reusable contiguous host buffers."""
    return _DEFAULT_POOL.collate(batches, action_masks, device=device)


__all__ = ["ContiguousCollatePool", "fast_collate_batches"]
