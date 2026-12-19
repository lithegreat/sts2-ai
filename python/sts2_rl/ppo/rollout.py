"""On-policy fixed-length and variable-length rollout buffers with Macro/Micro GAE & aux targets."""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ..features import FeatureBatch


def compute_trajectory_gae(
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

    use_mm = macro_micro and in_combat is not None and bool(in_combat.any()) and not bool(in_combat.all())
    if not use_mm:
        last_gae = 0.0
        for t in reversed(range(n)):
            next_v = float(last_val) if t == n - 1 else float(vals[t + 1])
            done = bool(terms[t] or truncs[t])
            bootstrap_v = float(vals[t]) if (truncs[t] and not terms[t]) else next_v
            delta = float(rews[t]) + (0.0 if terms[t] else gamma * bootstrap_v) - float(vals[t])
            last_gae = delta + (0.0 if done else gamma * gae_lambda * last_gae)
            adv[t] = last_gae
        return adv

    assert in_combat is not None
    # 1. Micro stream (in-combat): per-combat GAE bootstrapping post-combat V (or 0 on defeat).
    micro_gae = 0.0
    for t in reversed(range(n)):
        if not in_combat[t]:
            micro_gae = 0.0
            continue
        next_v = float(last_val) if t == n - 1 else float(vals[t + 1])
        done = bool(terms[t] or truncs[t])
        bootstrap_v = float(vals[t]) if (truncs[t] and not terms[t]) else next_v
        delta = float(rews[t]) + (0.0 if terms[t] else gamma * bootstrap_v) - float(vals[t])
        continues = (t < n - 1) and (not done) and bool(in_combat[t + 1])
        micro_gae = delta + (gamma * gae_lambda * micro_gae if continues else 0.0)
        adv[t] = micro_gae

    # 2. Macro stream (out-of-combat): Semi-MDP option GAE spanning across entire combats.
    macro_indices = [t for t in range(n) if not in_combat[t]]
    macro_gae = 0.0
    for m in reversed(range(len(macro_indices))):
        t = macro_indices[m]
        next_macro = macro_indices[m + 1] if m + 1 < len(macro_indices) else n
        opt_return = 0.0
        g_pow = 1.0
        ended_term = ended_trunc = False
        end_k = next_macro - 1
        for k in range(t, next_macro):
            opt_return += g_pow * float(rews[k])
            g_pow *= gamma
            if terms[k]:
                ended_term, end_k = True, k
                break
            if truncs[k]:
                ended_trunc, end_k = True, k
                break

        if ended_term:
            macro_gae = opt_return - float(vals[t])
        elif ended_trunc:
            macro_gae = opt_return + g_pow * float(vals[end_k]) - float(vals[t])
        elif next_macro == n:
            macro_gae = opt_return + g_pow * float(last_val) - float(vals[t])
        else:
            delta = opt_return + g_pow * float(vals[next_macro]) - float(vals[t])
            macro_gae = delta + g_pow * macro_gae_lambda * macro_gae
        adv[t] = macro_gae
    return adv


def _compute_trajectory_aux_targets(
    terms: Sequence[bool] | np.ndarray,
    truncs: Sequence[bool] | np.ndarray,
    in_combat: Sequence[bool] | np.ndarray,
    combat_cleared: Sequence[bool] | np.ndarray,
    post_hp_ratios: Sequence[float] | np.ndarray,
    victory: Sequence[bool] | np.ndarray,
    floors: Sequence[int] | np.ndarray,
    final_floors: Sequence[int] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(terms)
    win_t, win_m = np.zeros((n,), dtype=np.float32), np.zeros((n,), dtype=np.float32)
    hp_t, hp_m = np.zeros((n,), dtype=np.float32), np.zeros((n,), dtype=np.float32)
    fl_t, fl_m = np.zeros((n,), dtype=np.float32), np.zeros((n,), dtype=np.float32)

    has_term = has_combat_hp = False
    ep_win = combat_hp = 0.0
    ep_final_floor = 0
    for t in reversed(range(n)):
        if terms[t]:
            has_term = True
            ep_win = 1.0 if victory[t] else 0.0
            ep_final_floor = int(final_floors[t])
            has_combat_hp = bool(in_combat[t])
            combat_hp = float(post_hp_ratios[t]) if has_combat_hp else 0.0
        elif truncs[t]:
            has_term = has_combat_hp = False

        if combat_cleared[t]:
            has_combat_hp = True
            combat_hp = float(post_hp_ratios[t])
        elif not in_combat[t]:
            has_combat_hp = False

        if has_term:
            win_t[t], win_m[t] = ep_win, 1.0
            fl_t[t] = max(0.0, min(1.0, (ep_final_floor - int(floors[t])) / 60.0))
            fl_m[t] = 1.0
        if has_combat_hp and in_combat[t]:
            hp_t[t] = max(0.0, min(1.0, combat_hp))
            hp_m[t] = 1.0
    return win_t, win_m, hp_t, hp_m, fl_t, fl_m


def _pack_conditioning(
    flat_bans: list[tuple[int, ...]],
    plan_flat: np.ndarray,
    *,
    has_conditioning: bool,
    max_ban_cards: int = 48,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    if not has_conditioning:
        return None, None
    ban_arr: np.ndarray | None = None
    if any(flat_bans):
        ban_arr = np.zeros((len(flat_bans), max_ban_cards), dtype=np.int64)
        for i, b in enumerate(flat_bans):
            if b:
                k = min(len(b), max_ban_cards)
                ban_arr[i, :k] = b[:k]
    plan_arr = plan_flat if bool((plan_flat != 0).any()) else None
    return ban_arr, plan_arr


class RolloutBuffer:
    """On-policy rollout storage for T steps across N parallel workers."""

    def __init__(self, rollout_steps: int, num_workers: int) -> None:
        self.rollout_steps = rollout_steps
        self.num_workers = num_workers
        self.ptr = 0

        self.features: list[list[FeatureBatch]] = []
        self.action_masks: list[list[tuple[bool, ...]]] = []
        self.banned_cards: list[list[tuple[int, ...]]] = []
        self._has_conditioning = False

        shape = (rollout_steps, num_workers)
        self.actions = np.zeros(shape, dtype=np.int64)
        self.plan_ids = np.zeros(shape, dtype=np.int64)
        self.log_probs = np.zeros(shape, dtype=np.float32)
        self.values = np.zeros(shape, dtype=np.float32)
        self.rewards = np.zeros(shape, dtype=np.float32)
        self.post_hp_ratios = np.zeros(shape, dtype=np.float32)
        self.max_probs = np.zeros(shape, dtype=np.float32)
        self.terminated = np.zeros(shape, dtype=np.bool_)
        self.truncated = np.zeros(shape, dtype=np.bool_)
        self.in_combat = np.zeros(shape, dtype=np.bool_)
        self.combat_cleared = np.zeros(shape, dtype=np.bool_)
        self.victory = np.zeros(shape, dtype=np.bool_)
        self.floors = np.zeros(shape, dtype=np.int32)
        self.final_floors = np.zeros(shape, dtype=np.int32)

        self.advantages = np.zeros(shape, dtype=np.float32)
        self.returns = np.zeros(shape, dtype=np.float32)
        self.aux_win_targets = np.zeros(shape, dtype=np.float32)
        self.aux_win_masks = np.zeros(shape, dtype=np.float32)
        self.aux_post_hp_targets = np.zeros(shape, dtype=np.float32)
        self.aux_post_hp_masks = np.zeros(shape, dtype=np.float32)
        self.aux_rem_floors_targets = np.zeros(shape, dtype=np.float32)
        self.aux_rem_floors_masks = np.zeros(shape, dtype=np.float32)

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
        p = self.ptr
        self.features.append(list(features))
        self.action_masks.append(list(action_masks))
        if banned_cards is not None:
            row_bans = [tuple(int(x) for x in b) for b in banned_cards]
            self._has_conditioning |= any(row_bans)
            self.banned_cards.append(row_bans)
        else:
            self.banned_cards.append([() for _ in range(self.num_workers)])
        if plan_ids is not None:
            p_arr = np.asarray(plan_ids, dtype=np.int64)
            self.plan_ids[p] = p_arr
            self._has_conditioning |= bool((p_arr != 0).any())
        else:
            self.plan_ids[p] = 0

        self.actions[p] = actions
        self.log_probs[p] = log_probs
        self.values[p] = values
        self.rewards[p] = np.asarray(rewards, dtype=np.float32)
        self.terminated[p] = np.asarray(terminated, dtype=np.bool_)
        self.truncated[p] = np.asarray(truncated, dtype=np.bool_)
        self.floors[p] = np.asarray(floors, dtype=np.int32) if floors is not None else 0
        self.in_combat[p] = np.asarray(in_combat, dtype=np.bool_) if in_combat is not None else False
        self.combat_cleared[p] = np.asarray(combat_cleared, dtype=np.bool_) if combat_cleared is not None else False
        self.post_hp_ratios[p] = np.asarray(post_hp_ratios, dtype=np.float32) if post_hp_ratios is not None else 0.0
        self.victory[p] = np.asarray(victory, dtype=np.bool_) if victory is not None else False
        self.final_floors[p] = np.asarray(final_floors, dtype=np.int32) if final_floors is not None else 0
        self.max_probs[p] = np.asarray(max_probs, dtype=np.float32) if max_probs is not None else 0.0
        self.ptr += 1

    def compute_gae(
        self, last_values: np.ndarray, *, gamma: float, gae_lambda: float, macro_micro: bool = False, macro_gae_lambda: float = 0.99
    ) -> None:
        if self.ptr != self.rollout_steps:
            raise RuntimeError(f"compute_gae called with ptr={self.ptr}, expected {self.rollout_steps}")
        for w in range(self.num_workers):
            self.advantages[:, w] = compute_trajectory_gae(
                self.values[:, w], self.rewards[:, w], self.terminated[:, w], self.truncated[:, w],
                float(last_values[w]), gamma=gamma, gae_lambda=gae_lambda,
                in_combat=self.in_combat[:, w], macro_micro=macro_micro, macro_gae_lambda=macro_gae_lambda,
            )
            wt, wm, ht, hm, ft, fm = _compute_trajectory_aux_targets(
                self.terminated[:, w], self.truncated[:, w], self.in_combat[:, w], self.combat_cleared[:, w],
                self.post_hp_ratios[:, w], self.victory[:, w], self.floors[:, w], self.final_floors[:, w],
            )
            self.aux_win_targets[:, w], self.aux_win_masks[:, w] = wt, wm
            self.aux_post_hp_targets[:, w], self.aux_post_hp_masks[:, w] = ht, hm
            self.aux_rem_floors_targets[:, w], self.aux_rem_floors_masks[:, w] = ft, fm
        self.returns = self.advantages + self.values

    def flatten_aux(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return (
            self.aux_win_targets.reshape(-1), self.aux_win_masks.reshape(-1),
            self.aux_post_hp_targets.reshape(-1), self.aux_post_hp_masks.reshape(-1),
            self.aux_rem_floors_targets.reshape(-1), self.aux_rem_floors_masks.reshape(-1),
        )

    def flatten_max_probs(self) -> np.ndarray:
        return self.max_probs.reshape(-1)

    def flatten_conditioning(self, *, max_ban_cards: int = 48) -> tuple[np.ndarray | None, np.ndarray | None]:
        flat_bans = [b for step in self.banned_cards for b in step]
        return _pack_conditioning(flat_bans, self.plan_ids.reshape(-1), has_conditioning=self._has_conditioning, max_ban_cards=max_ban_cards)

    def flatten_teacher_targets(self) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        return None, None, None

    def flatten(self) -> tuple[list[FeatureBatch], list[tuple[bool, ...]], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return (
            [f for step in self.features for f in step],
            [m for step in self.action_masks for m in step],
            self.actions.reshape(-1), self.log_probs.reshape(-1), self.values.reshape(-1),
            self.advantages.reshape(-1), self.returns.reshape(-1),
        )


class VariableRolloutBuffer:
    """On-policy rollout buffer for decoupled async per-worker variable-length trajectories."""

    _LIST_FIELDS = (
        "worker_features", "worker_masks", "worker_actions", "worker_log_probs", "worker_values",
        "worker_rewards", "worker_terminated", "worker_truncated", "worker_floors", "worker_in_combat",
        "worker_combat_cleared", "worker_post_hp_ratios", "worker_victory", "worker_final_floors",
        "worker_max_probs", "worker_banned_cards", "worker_plan_ids",
        "worker_teacher_probs", "worker_teacher_values", "worker_teacher_valid", "worker_spire_raw",
    )

    def __init__(self, num_workers: int) -> None:
        self.num_workers = num_workers
        for name in self._LIST_FIELDS:
            setattr(self, name, [[] for _ in range(num_workers)])
        self._has_conditioning = False
        self._has_teacher_targets = False
        self._has_spire_raw = False
        self._populated_teacher_targets: tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None] | None = None
        self._flat_advantages = self._flat_returns = np.empty((0,), dtype=np.float32)
        self._flat_aux = tuple(np.empty((0,), dtype=np.float32) for _ in range(6))

    def reset(self) -> None:
        for name in self._LIST_FIELDS:
            for lst in getattr(self, name):
                lst.clear()
        self._has_conditioning = False
        self._has_teacher_targets = False
        self._has_spire_raw = False
        self._populated_teacher_targets = None
        self._flat_advantages = self._flat_returns = np.empty((0,), dtype=np.float32)
        self._flat_aux = tuple(np.empty((0,), dtype=np.float32) for _ in range(6))

    def _ensure_slot(self, slot: int) -> None:
        if slot < self.num_workers:
            return
        add = slot + 1 - self.num_workers
        for name in self._LIST_FIELDS:
            getattr(self, name).extend([] for _ in range(add))
        self.num_workers = slot + 1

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
        teacher_probs: np.ndarray | None = None,
        teacher_value: float = 0.0,
        teacher_valid: bool = False,
        spire_raw: tuple[bytes, tuple[tuple[int, int], ...], str] | None = None,
    ) -> None:
        self._ensure_slot(worker_slot)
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
        if teacher_probs is not None:
            self.worker_teacher_probs[worker_slot].append(np.asarray(teacher_probs, dtype=np.float16))
            self.worker_teacher_values[worker_slot].append(float(teacher_value))
            self.worker_teacher_valid[worker_slot].append(bool(teacher_valid))
            self._has_teacher_targets = True
        else:
            self.worker_teacher_probs[worker_slot].append(None)
            self.worker_teacher_values[worker_slot].append(0.0)
            self.worker_teacher_valid[worker_slot].append(False)
        self.worker_spire_raw[worker_slot].append(spire_raw)
        if spire_raw is not None:
            self._has_spire_raw = True

    def compute_gae(
        self, last_values: np.ndarray, *, gamma: float, gae_lambda: float, macro_micro: bool = False, macro_gae_lambda: float = 0.99
    ) -> None:
        adv_chunks: list[np.ndarray] = []
        ret_chunks: list[np.ndarray] = []
        aux_chunks: list[list[np.ndarray]] = [[] for _ in range(6)]
        for w in range(self.num_workers):
            if not self.worker_actions[w]:
                continue
            vals = np.asarray(self.worker_values[w], dtype=np.float32)
            terms = np.asarray(self.worker_terminated[w], dtype=np.bool_)
            truncs = np.asarray(self.worker_truncated[w], dtype=np.bool_)
            in_cb = np.asarray(self.worker_in_combat[w], dtype=np.bool_)
            adv = compute_trajectory_gae(
                vals, np.asarray(self.worker_rewards[w], dtype=np.float32), terms, truncs,
                float(last_values[w]), gamma=gamma, gae_lambda=gae_lambda,
                in_combat=in_cb, macro_micro=macro_micro, macro_gae_lambda=macro_gae_lambda,
            )
            adv_chunks.append(adv)
            ret_chunks.append(adv + vals)
            aux = _compute_trajectory_aux_targets(
                terms, truncs, self.worker_in_combat[w], self.worker_combat_cleared[w],
                self.worker_post_hp_ratios[w], self.worker_victory[w], self.worker_floors[w], self.worker_final_floors[w],
            )
            for idx, arr in enumerate(aux):
                aux_chunks[idx].append(arr)
        if not adv_chunks:
            raise RuntimeError("VariableRolloutBuffer is empty")
        self._flat_advantages = np.concatenate(adv_chunks, axis=0)
        self._flat_returns = np.concatenate(ret_chunks, axis=0)
        self._flat_aux = tuple(np.concatenate(chunks, axis=0) for chunks in aux_chunks)

    def flatten_aux(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return self._flat_aux  # type: ignore[return-value]

    def flatten_max_probs(self) -> np.ndarray:
        return np.asarray([x for w in self.worker_max_probs for x in w], dtype=np.float32)

    def flatten_conditioning(self, *, max_ban_cards: int = 48) -> tuple[np.ndarray | None, np.ndarray | None]:
        flat_bans = [b for w in self.worker_banned_cards for b in w]
        plan_flat = np.asarray([p for w in self.worker_plan_ids for p in w], dtype=np.int64)
        return _pack_conditioning(flat_bans, plan_flat, has_conditioning=self._has_conditioning, max_ban_cards=max_ban_cards)

    def populate_teacher_targets(self, teacher: object, *, batch_size: int = 256) -> None:
        """Post-rollout batched SpireNet teacher labeling (Phase 1 DAgger acceleration)."""
        if not self._has_spire_raw or self._has_teacher_targets:
            return
        raws = [r for w in self.worker_spire_raw for r in w]
        masks = [m for w in self.worker_masks for m in w]
        frames = [r[0] if r is not None else b"" for r in raws]
        amaps = [r[1] if r is not None else () for r in raws]
        chars = [r[2] if r is not None else "" for r in raws]
        p539, vals, valid = teacher.predict_539(frames, amaps, masks, characters=chars, batch_size=batch_size)  # type: ignore[attr-defined]
        self._populated_teacher_targets = (p539.astype(np.float16), vals, valid)
        for lst in self.worker_spire_raw:
            lst.clear()
        self._has_spire_raw = False

    def flatten_teacher_targets(self) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        if self._populated_teacher_targets is not None:
            return self._populated_teacher_targets
        if not self._has_teacher_targets:
            return None, None, None
        probs_list = [p for w in self.worker_teacher_probs for p in w]
        n = len(probs_list)
        if n == 0:
            return None, None, None
        first_valid = next((p for p in probs_list if p is not None), None)
        if first_valid is None:
            return None, None, None
        act_dim = int(first_valid.shape[0])
        probs_arr = np.zeros((n, act_dim), dtype=np.float16)
        for i, p in enumerate(probs_list):
            if p is not None:
                probs_arr[i] = p
        vals_arr = np.asarray([v for w in self.worker_teacher_values for v in w], dtype=np.float32)
        valid_arr = np.asarray([b for w in self.worker_teacher_valid for b in w], dtype=np.bool_)
        return probs_arr, vals_arr, valid_arr

    def flatten(self) -> tuple[list[FeatureBatch], list[tuple[bool, ...]], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return (
            [f for w in self.worker_features for f in w],
            [m for w in self.worker_masks for m in w],
            np.asarray([a for w in self.worker_actions for a in w], dtype=np.int64),
            np.asarray([lp for w in self.worker_log_probs for lp in w], dtype=np.float32),
            np.asarray([v for w in self.worker_values for v in w], dtype=np.float32),
            self._flat_advantages,
            self._flat_returns,
        )


@dataclass
class _PendingEpisode:
    features: list[FeatureBatch]
    masks: list[tuple[bool, ...]]
    actions: list[int]
    log_probs: list[float]
    values: list[float]
    rewards: list[float]
    terminated: list[bool]
    truncated: list[bool]
    floors: list[int]
    in_combat: list[bool]
    combat_cleared: list[bool]
    post_hp_ratios: list[float]
    victory: list[bool]
    final_floors: list[int]
    max_probs: list[float]
    banned_cards: list[tuple[int, ...]]
    plan_ids: list[int]
    teacher_probs: list[np.ndarray | None]
    teacher_values: list[float]
    teacher_valid: list[bool]
    spire_raw: list[tuple[bytes, tuple[tuple[int, int], ...], str] | None]

    @classmethod
    def empty(cls) -> "_PendingEpisode":
        return cls([], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [])

    def __len__(self) -> int:
        return len(self.actions)

    def slice_prefix(self, n: int) -> "_PendingEpisode":
        prefix = _PendingEpisode(
            self.features[:n], self.masks[:n], self.actions[:n], self.log_probs[:n],
            self.values[:n], self.rewards[:n], self.terminated[:n], self.truncated[:n],
            self.floors[:n], self.in_combat[:n], self.combat_cleared[:n], self.post_hp_ratios[:n],
            self.victory[:n], self.final_floors[:n], self.max_probs[:n], self.banned_cards[:n], self.plan_ids[:n],
            self.teacher_probs[:n], self.teacher_values[:n], self.teacher_valid[:n], self.spire_raw[:n],
        )
        del self.features[:n], self.masks[:n], self.actions[:n], self.log_probs[:n]
        del self.values[:n], self.rewards[:n], self.terminated[:n], self.truncated[:n]
        del self.floors[:n], self.in_combat[:n], self.combat_cleared[:n], self.post_hp_ratios[:n]
        del self.victory[:n], self.final_floors[:n], self.max_probs[:n], self.banned_cards[:n], self.plan_ids[:n]
        del self.teacher_probs[:n], self.teacher_values[:n], self.teacher_valid[:n], self.spire_raw[:n]
        return prefix


@dataclass
class _SealedTrajectory:
    ep: _PendingEpisode
    bootstrap_value: float


class EpisodeGatedRolloutBuffer:
    """SpireNet-style episode-gated trajectory store with full-episode aux backfill & unstitched-free GAE.

    Each worker accumulates its ongoing episode until termination/truncation so every step from Floor 1
    receives exact terminal aux targets (win, remaining floors, post-combat HP) and un-truncated
    Macro/Micro GAE across the entire episode. Ultra-long episodes exceeding ``max_pending_steps``
    force-release their oldest ``segment_len`` prefix with bootstrap V(s_T) to keep RAM bounded.
    """

    def __init__(
        self,
        num_workers: int,
        *,
        segment_len: int = 256,
        max_pending_steps: int = 1280,
        stitch_segments: bool = True,
    ) -> None:
        self.num_workers = num_workers
        self.segment_len = max(16, int(segment_len))
        self.max_pending_steps = max(self.segment_len, int(max_pending_steps))
        self.stitch_segments = bool(stitch_segments)
        self._pending: list[_PendingEpisode] = [_PendingEpisode.empty() for _ in range(num_workers)]
        self._ready_lock = threading.Lock()
        self._ready: deque[_SealedTrajectory] = deque()
        self._ready_step_count = 0

        # Active batch exposed via flatten() after compute_gae()
        self._active_features: list[FeatureBatch] = []
        self._active_masks: list[tuple[bool, ...]] = []
        self._active_actions = np.empty((0,), dtype=np.int64)
        self._active_log_probs = np.empty((0,), dtype=np.float32)
        self._active_values = np.empty((0,), dtype=np.float32)
        self._active_advantages = np.empty((0,), dtype=np.float32)
        self._active_returns = np.empty((0,), dtype=np.float32)
        self._active_max_probs = np.empty((0,), dtype=np.float32)
        self._active_aux: tuple[np.ndarray, ...] = tuple(np.empty((0,), dtype=np.float32) for _ in range(6))
        self._active_bans: list[tuple[int, ...]] = []
        self._active_plans = np.empty((0,), dtype=np.int64)
        self._active_has_cond = False
        self._active_teacher_probs: np.ndarray | None = None
        self._active_teacher_values: np.ndarray | None = None
        self._active_teacher_valid: np.ndarray | None = None
        self._active_spire_raw: list[tuple[bytes, tuple[tuple[int, int], ...], str] | None] = []

    @property
    def ready_steps(self) -> int:
        return self._ready_step_count

    def reset(self) -> None:
        """Clear only the previous active batch; pending & surplus ready episodes persist across updates."""
        self._active_features.clear()
        self._active_masks.clear()
        self._active_bans.clear()
        self._active_has_cond = False
        self._active_teacher_probs = None
        self._active_teacher_values = None
        self._active_teacher_valid = None
        self._active_spire_raw.clear()

    def clear_all(self) -> None:
        """Full reset (e.g. environment reset or episode restart)."""
        self.reset()
        self._pending = [_PendingEpisode.empty() for _ in range(self.num_workers)]
        with self._ready_lock:
            self._ready.clear()
            self._ready_step_count = 0

    def drop_pending_slots(self, slots: Sequence[int]) -> int:
        """Discard unfinished trajectories for closed worker slots so future respawns never stitch across episodes."""
        dropped = 0
        for slot in slots:
            idx = int(slot)
            if 0 <= idx < len(self._pending):
                dropped += len(self._pending[idx])
                self._pending[idx] = _PendingEpisode.empty()
        return dropped

    def _seal(self, ep: _PendingEpisode, bootstrap_value: float) -> None:
        if len(ep) == 0:
            return
        with self._ready_lock:
            self._ready.append(_SealedTrajectory(ep=ep, bootstrap_value=float(bootstrap_value)))
            self._ready_step_count += len(ep)

    def _ensure_slot(self, slot: int) -> None:
        if slot < self.num_workers:
            return
        add = slot + 1 - self.num_workers
        self._pending.extend(_PendingEpisode.empty() for _ in range(add))
        self.num_workers = slot + 1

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
        teacher_probs: np.ndarray | None = None,
        teacher_value: float = 0.0,
        teacher_valid: bool = False,
        spire_raw: tuple[bytes, tuple[tuple[int, int], ...], str] | None = None,
    ) -> None:
        self._ensure_slot(worker_slot)
        p = self._pending[worker_slot]
        p.features.append(feature)
        p.masks.append(action_mask)
        p.actions.append(int(action))
        p.log_probs.append(float(log_prob))
        p.values.append(float(value))
        p.rewards.append(float(reward))
        p.terminated.append(bool(terminated))
        p.truncated.append(bool(truncated))
        p.floors.append(int(floor))
        p.in_combat.append(bool(in_combat))
        p.combat_cleared.append(bool(combat_cleared))
        p.post_hp_ratios.append(float(post_hp_ratio))
        p.victory.append(bool(victory))
        p.final_floors.append(int(final_floor))
        p.max_probs.append(float(max_prob))
        p.banned_cards.append(banned_cards)
        p.plan_ids.append(int(plan_id))
        if teacher_probs is not None:
            p.teacher_probs.append(np.asarray(teacher_probs, dtype=np.float16))
            p.teacher_values.append(float(teacher_value))
            p.teacher_valid.append(bool(teacher_valid))
        else:
            p.teacher_probs.append(None)
            p.teacher_values.append(0.0)
            p.teacher_valid.append(False)
        p.spire_raw.append(spire_raw)

        if terminated or truncated:
            self._pending[worker_slot] = _PendingEpisode.empty()
            self._seal(p, bootstrap_value=0.0 if terminated else float(value))
        elif len(p) >= self.max_pending_steps:
            # Force-release oldest segment_len prefix using next state's stored value as bootstrap.
            cut = self.segment_len
            boot_v = float(p.values[cut]) if cut < len(p) else float(value)
            prefix = p.slice_prefix(cut)
            self._seal(prefix, bootstrap_value=boot_v)

    def compute_gae(
        self,
        last_values: np.ndarray,
        *,
        gamma: float,
        gae_lambda: float,
        macro_micro: bool = False,
        macro_gae_lambda: float = 0.99,
        max_batch_steps: int | None = None,
    ) -> None:
        trajs: list[_SealedTrajectory] = []
        taken = 0
        with self._ready_lock:
            while self._ready:
                if max_batch_steps is not None and taken >= max_batch_steps and len(trajs) > 0:
                    break
                seg = self._ready.popleft()
                self._ready_step_count -= len(seg.ep)
                trajs.append(seg)
                taken += len(seg.ep)

        # Fallback if no episode finished yet (e.g. warmup or short synthetic test): bootstrap ongoing trajectories.
        if not trajs:
            for w in range(self.num_workers):
                if len(self._pending[w]) > 0:
                    ep = self._pending[w]
                    self._pending[w] = _PendingEpisode.empty()
                    trajs.append(_SealedTrajectory(ep=ep, bootstrap_value=float(last_values[w])))

        if not trajs:
            raise RuntimeError("EpisodeGatedRolloutBuffer is empty")

        feats: list[FeatureBatch] = []
        masks: list[tuple[bool, ...]] = []
        bans: list[tuple[int, ...]] = []
        act_chunks: list[np.ndarray] = []
        lp_chunks: list[np.ndarray] = []
        val_chunks: list[np.ndarray] = []
        adv_chunks: list[np.ndarray] = []
        ret_chunks: list[np.ndarray] = []
        mp_chunks: list[np.ndarray] = []
        plan_chunks: list[np.ndarray] = []
        aux_chunks: list[list[np.ndarray]] = [[] for _ in range(6)]
        t_probs_list: list[np.ndarray | None] = []
        t_vals_chunks: list[np.ndarray] = []
        t_valid_chunks: list[np.ndarray] = []
        spire_raw_list: list[tuple[bytes, tuple[tuple[int, int], ...], str] | None] = []
        has_cond = False
        has_teacher = False
        has_spire_raw = False

        for seg in trajs:
            ep = seg.ep
            vals = np.asarray(ep.values, dtype=np.float32)
            rews = np.asarray(ep.rewards, dtype=np.float32)
            terms = np.asarray(ep.terminated, dtype=np.bool_)
            truncs = np.asarray(ep.truncated, dtype=np.bool_)
            in_cb = np.asarray(ep.in_combat, dtype=np.bool_)

            if self.stitch_segments or len(vals) <= self.segment_len:
                adv = compute_trajectory_gae(
                    vals, rews, terms, truncs, seg.bootstrap_value,
                    gamma=gamma, gae_lambda=gae_lambda,
                    in_combat=in_cb, macro_micro=macro_micro, macro_gae_lambda=macro_gae_lambda,
                )
            else:
                parts: list[np.ndarray] = []
                for start in range(0, len(vals), self.segment_len):
                    end = min(len(vals), start + self.segment_len)
                    boot = float(vals[end]) if end < len(vals) else seg.bootstrap_value
                    parts.append(compute_trajectory_gae(
                        vals[start:end], rews[start:end], terms[start:end], truncs[start:end], boot,
                        gamma=gamma, gae_lambda=gae_lambda,
                        in_combat=in_cb[start:end], macro_micro=macro_micro, macro_gae_lambda=macro_gae_lambda,
                    ))
                adv = np.concatenate(parts, axis=0)

            feats.extend(ep.features)
            masks.extend(ep.masks)
            bans.extend(ep.banned_cards)
            if not has_cond and (any(ep.banned_cards) or any(p != 0 for p in ep.plan_ids)):
                has_cond = True
            t_probs_list.extend(ep.teacher_probs)
            t_vals_chunks.append(np.asarray(ep.teacher_values, dtype=np.float32))
            t_valid_chunks.append(np.asarray(ep.teacher_valid, dtype=np.bool_))
            spire_raw_list.extend(ep.spire_raw)
            if not has_teacher and any(ep.teacher_valid):
                has_teacher = True
            if not has_spire_raw and any(r is not None for r in ep.spire_raw):
                has_spire_raw = True
            act_chunks.append(np.asarray(ep.actions, dtype=np.int64))
            lp_chunks.append(np.asarray(ep.log_probs, dtype=np.float32))
            val_chunks.append(vals)
            adv_chunks.append(adv)
            ret_chunks.append(adv + vals)
            mp_chunks.append(np.asarray(ep.max_probs, dtype=np.float32))
            plan_chunks.append(np.asarray(ep.plan_ids, dtype=np.int64))
            aux = _compute_trajectory_aux_targets(
                terms, truncs, ep.in_combat, ep.combat_cleared,
                ep.post_hp_ratios, ep.victory, ep.floors, ep.final_floors,
            )
            for idx, arr in enumerate(aux):
                aux_chunks[idx].append(arr)

        self._active_features = feats
        self._active_masks = masks
        self._active_bans = bans
        self._active_has_cond = has_cond
        self._active_actions = np.concatenate(act_chunks, axis=0)
        self._active_log_probs = np.concatenate(lp_chunks, axis=0)
        self._active_values = np.concatenate(val_chunks, axis=0)
        self._active_advantages = np.concatenate(adv_chunks, axis=0)
        self._active_returns = np.concatenate(ret_chunks, axis=0)
        self._active_max_probs = np.concatenate(mp_chunks, axis=0)
        self._active_plans = np.concatenate(plan_chunks, axis=0)
        self._active_aux = tuple(np.concatenate(chunks, axis=0) for chunks in aux_chunks)
        if has_teacher:
            first_valid = next((p for p in t_probs_list if p is not None), None)
            if first_valid is not None:
                act_dim = int(first_valid.shape[0])
                t_probs_arr = np.zeros((len(t_probs_list), act_dim), dtype=np.float16)
                for i, p in enumerate(t_probs_list):
                    if p is not None:
                        t_probs_arr[i] = p
                self._active_teacher_probs = t_probs_arr
                self._active_teacher_values = np.concatenate(t_vals_chunks, axis=0)
                self._active_teacher_valid = np.concatenate(t_valid_chunks, axis=0)
            else:
                self._active_teacher_probs = self._active_teacher_values = self._active_teacher_valid = None
        else:
            self._active_teacher_probs = self._active_teacher_values = self._active_teacher_valid = None
        self._active_spire_raw = spire_raw_list if (has_spire_raw and not has_teacher) else []

    def populate_teacher_targets(self, teacher: object, *, batch_size: int = 256) -> None:
        """Post-rollout batched SpireNet teacher labeling (Phase 1 DAgger acceleration)."""
        if not self._active_spire_raw or self._active_teacher_probs is not None:
            return
        frames = [r[0] if r is not None else b"" for r in self._active_spire_raw]
        amaps = [r[1] if r is not None else () for r in self._active_spire_raw]
        chars = [r[2] if r is not None else "" for r in self._active_spire_raw]
        p539, vals, valid = teacher.predict_539(  # type: ignore[attr-defined]
            frames, amaps, self._active_masks, characters=chars, batch_size=batch_size
        )
        self._active_teacher_probs = p539.astype(np.float16)
        self._active_teacher_values = vals
        self._active_teacher_valid = valid
        self._active_spire_raw.clear()

    def flatten_aux(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return self._active_aux  # type: ignore[return-value]

    def flatten_max_probs(self) -> np.ndarray:
        return self._active_max_probs

    def flatten_conditioning(self, *, max_ban_cards: int = 48) -> tuple[np.ndarray | None, np.ndarray | None]:
        return _pack_conditioning(self._active_bans, self._active_plans, has_conditioning=self._active_has_cond, max_ban_cards=max_ban_cards)

    def flatten_teacher_targets(self) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        return self._active_teacher_probs, self._active_teacher_values, self._active_teacher_valid

    def flatten(self) -> tuple[list[FeatureBatch], list[tuple[bool, ...]], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return (
            self._active_features,
            self._active_masks,
            self._active_actions,
            self._active_log_probs,
            self._active_values,
            self._active_advantages,
            self._active_returns,
        )
