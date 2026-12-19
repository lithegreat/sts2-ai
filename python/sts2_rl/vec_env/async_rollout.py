"""Asynchronous micro-batched on-policy rollout collection for Sts2VecEnv."""

from __future__ import annotations

import queue
import threading
import time
from typing import TYPE_CHECKING, Any, Callable

import numpy as np

from ..features import FeatureBatch
from ..reward import EpisodeSummary

if TYPE_CHECKING:  # pragma: no cover
    from .env import Sts2VecEnv


def _drain_batch(
    req_queue: queue.Queue,
    first: Any,
    *,
    eff_target: int,
    max_items: int,
    coalesce_sec: float,
) -> list[Any]:
    batch = [first]
    if coalesce_sec > 0.0 and len(batch) < eff_target:
        deadline = time.perf_counter() + coalesce_sec
        while len(batch) < eff_target:
            remaining = deadline - time.perf_counter()
            if remaining <= 0.0:
                break
            try:
                batch.append(req_queue.get(timeout=remaining))
            except queue.Empty:
                break
    while len(batch) < max_items:
        try:
            batch.append(req_queue.get_nowait())
        except queue.Empty:
            break
    return batch


def collect_async_rollout(
    env: Sts2VecEnv,
    target_steps: int,
    buffer: Any,
    infer_fn: Callable[..., tuple[Any, ...]],
    *,
    batch_wait_ms: float = 0.4,
    pass_conditioning: bool = False,
    pass_teacher_obs: bool = False,
) -> tuple[np.ndarray, list[EpisodeSummary], int]:
    """Collect ``target_steps`` on-policy transitions without lockstep straggler waits."""
    active_n = env._active_workers
    if target_steps <= 0:
        raise ValueError("target_steps must be positive")
    if any(env._current_obs[s] is None for s in range(active_n)):
        raise RuntimeError("Sts2VecEnv.reset() must be called before collect_async_rollout()")

    is_coop = env.config.coop_players > 1
    spec_lock = threading.Lock()
    reserve_lock = threading.Lock()
    ep_lock = threading.Lock()
    reserved = 0
    group_in_step = [0] * env._num_groups
    completed_episodes: list[EpisodeSummary] = []

    slot_events = [threading.Event() for _ in range(active_n)]
    slot_replies: list[tuple[Any, ...] | None] = [None] * active_n
    req_queue: queue.Queue[tuple[int, FeatureBatch, tuple[bool, ...], tuple[int, ...], int, bytes, tuple[tuple[int, int], ...]]] = queue.Queue()

    def next_spec(slot: int | None = None) -> tuple[int, str]:
        with spec_lock:
            return env._next_episode_spec(slot=slot)

    def worker_loop(slot: int) -> None:
        nonlocal reserved
        group_id = slot // env.config.coop_players
        ev = slot_events[slot]
        while True:
            if is_coop and env._group_needs_reset[group_id]:
                trans = env._coordinate_coop_reset(slot, next_spec)
                env._current_obs[slot] = env._prepare_obs(trans, slot=slot)
                env._current_spire_obs[slot] = (trans.spire_obs_frame, trans.spire_action_map)
            with reserve_lock:
                if reserved >= target_steps and (not is_coop or group_in_step[group_id] == 0):
                    break
                reserved += 1

            cur = env._current_obs[slot]
            assert cur is not None
            feat, mask = cur
            step_bans = env._cond.slot_banned_tuples[slot]
            step_plan = env._cond.slot_plan_ids[slot]
            spire_frame, spire_map = env._current_spire_obs[slot] if pass_teacher_obs else (b"", ())
            ev.clear()
            slot_replies[slot] = None
            req_queue.put((slot, feat, mask, step_bans, step_plan, spire_frame, spire_map))
            ev.wait()
            reply = slot_replies[slot]
            if reply is None:
                break
            action, log_prob, value, max_prob, t_probs, t_val, t_valid = reply

            if is_coop:
                with reserve_lock:
                    group_in_step[group_id] += 1
                try:
                    next_feat, next_mask, rew, term, trunc, ep, next_trans, aux = env._step_slot(slot, int(action), next_spec)
                finally:
                    with reserve_lock:
                        group_in_step[group_id] -= 1
            else:
                next_feat, next_mask, rew, term, trunc, ep, next_trans, aux = env._step_slot(slot, int(action), next_spec)

            env._current_obs[slot] = (next_feat, next_mask)
            env._current_spire_obs[slot] = (next_trans.spire_obs_frame, next_trans.spire_action_map)
            step_kwargs: dict[str, Any] = dict(
                feature=feat, action_mask=mask, action=int(action), log_prob=float(log_prob),
                value=float(value), reward=float(rew), terminated=bool(term), truncated=bool(trunc),
                floor=aux.floor, in_combat=aux.in_combat, combat_cleared=aux.combat_cleared,
                post_hp_ratio=aux.post_hp_ratio, victory=aux.victory, final_floor=aux.final_floor,
                max_prob=float(max_prob), banned_cards=step_bans, plan_id=step_plan,
            )
            if t_probs is not None:
                step_kwargs["teacher_probs"] = t_probs
                step_kwargs["teacher_value"] = float(t_val)
                step_kwargs["teacher_valid"] = bool(t_valid)
            elif pass_teacher_obs and spire_frame:
                step_kwargs["spire_raw"] = (spire_frame, spire_map, env._slot_character(slot))
            buffer.add_step(slot, **step_kwargs)
            if ep is not None:
                with ep_lock:
                    completed_episodes.append(ep)

        if is_coop and env._group_needs_reset[group_id]:
            trans = env._coordinate_coop_reset(slot, next_spec)
            env._current_obs[slot] = env._prepare_obs(trans, slot=slot)
            env._current_spire_obs[slot] = (trans.spire_obs_frame, trans.spire_action_map)

    def _invoke_infer(
        feats: list[FeatureBatch],
        masks: list[tuple[bool, ...]],
        bans_list: list[tuple[int, ...]] | None,
        plans_list: list[int] | None,
        spire_frames: list[bytes] | None = None,
        spire_maps: list[tuple[tuple[int, int], ...]] | None = None,
        slot_chars: list[str] | None = None,
    ) -> tuple[Any, ...]:
        if not pass_conditioning and not pass_teacher_obs:
            return infer_fn(feats, masks)
        ban_arr: np.ndarray | None = None
        if pass_conditioning and bans_list is not None and any(bans_list):
            ban_arr = np.zeros((len(bans_list), 48), dtype=np.int64)
            for i, tup in enumerate(bans_list):
                if tup:
                    k = min(len(tup), 48)
                    ban_arr[i, :k] = tup[:k]
        plan_arr = np.asarray(plans_list, dtype=np.int64) if (pass_conditioning and plans_list is not None and any(plans_list)) else None
        if pass_teacher_obs:
            return infer_fn(feats, masks, ban_arr, plan_arr, spire_frames, spire_maps, slot_chars)
        return infer_fn(feats, masks, ban_arr, plan_arr)

    futures = [env._pool.submit(worker_loop, slot) for slot in range(active_n)]
    served = 0
    coalesce_sec = max(0.0, batch_wait_ms / 1000.0)
    target_batch = max(1, min(active_n, 64, max(4, (active_n * 3) // 4)))

    try:
        while (served < target_steps) or (is_coop and not all(f.done() for f in futures)):
            try:
                first = req_queue.get(timeout=0.05)
            except queue.Empty:
                if all(f.done() for f in futures):
                    break
                continue

            batch_items = _drain_batch(
                req_queue, first,
                eff_target=min(target_batch, max(1, target_steps - served)),
                max_items=active_n, coalesce_sec=coalesce_sec,
            )
            feats = [item[1] for item in batch_items]
            masks = [item[2] for item in batch_items]
            use_cond = pass_conditioning and env.has_active_conditioning
            infer_out = _invoke_infer(
                feats, masks,
                [item[3] for item in batch_items] if use_cond else None,
                [item[4] for item in batch_items] if use_cond else None,
                [item[5] for item in batch_items] if pass_teacher_obs else None,
                [item[6] for item in batch_items] if pass_teacher_obs else None,
                [env._slot_character(item[0]) for item in batch_items] if pass_teacher_obs else None,
            )
            actions, log_probs, values = infer_out[0], infer_out[1], infer_out[2]
            max_probs = infer_out[3] if len(infer_out) >= 4 else None
            t_probs_batch = infer_out[4] if len(infer_out) >= 7 else None
            t_vals_batch = infer_out[5] if len(infer_out) >= 7 else None
            t_valid_batch = infer_out[6] if len(infer_out) >= 7 else None
            for idx, item in enumerate(batch_items):
                slot = item[0]
                slot_replies[slot] = (
                    int(actions[idx]), float(log_probs[idx]), float(values[idx]),
                    float(max_probs[idx]) if max_probs is not None else 0.0,
                    t_probs_batch[idx] if t_probs_batch is not None else None,
                    float(t_vals_batch[idx]) if t_vals_batch is not None else 0.0,
                    bool(t_valid_batch[idx]) if t_valid_batch is not None else False,
                )
                slot_events[slot].set()
            served += len(batch_items)
    except Exception:
        for slot in range(active_n):
            slot_replies[slot] = None
            slot_events[slot].set()
        raise
    finally:
        for fut in futures:
            fut.result()

    last_feats = [env._current_obs[s][0] for s in range(active_n)]  # type: ignore[index]
    last_masks = [env._current_obs[s][1] for s in range(active_n)]  # type: ignore[index]
    use_cond = pass_conditioning and env.has_active_conditioning
    last_out = _invoke_infer(
        last_feats, last_masks,
        [env._cond.slot_banned_tuples[s] for s in range(active_n)] if use_cond else None,
        [env._cond.slot_plan_ids[s] for s in range(active_n)] if use_cond else None,
        [env._current_spire_obs[s][0] for s in range(active_n)] if pass_teacher_obs else None,
        [env._current_spire_obs[s][1] for s in range(active_n)] if pass_teacher_obs else None,
        [env._slot_character(s) for s in range(active_n)] if pass_teacher_obs else None,
    )
    active_last_vals = last_out[2]
    total_slots = max(env.num_workers, active_n)
    if active_n == total_slots:
        last_values = active_last_vals
    else:
        last_values = np.zeros((total_slots,), dtype=np.float32)
        last_values[:active_n] = active_last_vals
    return last_values, completed_episodes, served
