"""Concurrent multi-worker headless STS2 vectorized environment."""

from __future__ import annotations

import logging
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Sequence

import numpy as np

from ..curriculum import AscensionCurriculum
from ..env_client import Sts2WorkerEnv, Transition
from ..features import FastFeatureBatch, FeatureBatch
from ..observation import RunOutcome
from ..reward import EpisodeSummary, EpisodeTracker
from ..runtime_isolation import JobObject, get_system_memory_gb, get_training_ram_gb
from ..seeds import PrioritizedTrainingSeedSampler, SeedDomain, domain_of, make_seed
from .async_rollout import collect_async_rollout as _collect_async
from .conditioning import SlotConditioningManager
from .types import AuxStepMeta, VecEnvConfig, VecStepResult, WorkerFactory

logger = logging.getLogger(__name__)


class Sts2VecEnv:
    """Manages N isolated STS2 headless workers with strict seed-domain isolation."""

    def __init__(
        self,
        config: VecEnvConfig,
        *,
        worker_factory: WorkerFactory | None = None,
        curriculum: AscensionCurriculum | None = None,
    ) -> None:
        config.validate()
        self.config = config
        self._curriculum = curriculum
        self._curriculum_lock = threading.Lock()
        self._seed_cursor = config.seed_start
        self._char_cursor = 0
        self._seed_rng = random.Random(config.seed_start + 1337)
        self._hard_seed_lock = threading.Lock()
        self._hard_seeds: PrioritizedTrainingSeedSampler | None = (
            PrioritizedTrainingSeedSampler(
                hard_seed_prob=config.hard_seed_prob,
                hard_floor_threshold=config.hard_floor_threshold,
                rare_seed_prob=config.rare_seed_prob,
            )
            if (config.hard_seed_prob > 0.0 or config.rare_seed_prob > 0.0) and config.seed_domain == SeedDomain.TRAINING
            else None
        )
        self._restarts = [0] * config.num_workers
        self._cond = SlotConditioningManager(config)
        self._slot_banned_cards = self._cond.slot_banned_cards  # Direct alias for tests
        self._trackers = [EpisodeTracker(config.worker_id_offset + i, config.reward) for i in range(config.num_workers)]

        self._job: JobObject | None = None
        self._pool = ThreadPoolExecutor(max_workers=config.num_workers, thread_name_prefix="sts2-vec")
        self._workers: list[Sts2WorkerEnv | None] = [None] * config.num_workers
        self._current_obs: list[tuple[FeatureBatch, tuple[bool, ...]] | None] = [None] * config.num_workers
        self._current_spire_obs: list[tuple[bytes, tuple[tuple[int, int], ...]]] = [(b"", ())] * config.num_workers
        self._active_workers = config.num_workers
        self._min_workers = max(1, min(config.min_workers, config.num_workers))
        self._est_worker_ram_gb = 0.13 if config.backend == "headless-host" else 0.55

        _, total_gb = get_system_memory_gb()
        self._training_ram_budget_gb = (
            float(config.max_training_ram_gb) if config.max_training_ram_gb > 0.0 else max(4.0, total_gb - config.min_free_ram_gb)
        )
        if config.auto_workers and config.coop_players == 1 and worker_factory is None:
            safe_start = int(max(0.0, self._training_ram_budget_gb - 4.5) / self._est_worker_ram_gb)
            if config.unbounded_workers:
                self._active_workers = max(self._min_workers, min(config.num_workers, safe_start))
            else:
                initial_cap = min(config.num_workers, 144) if config.num_workers > 144 else config.num_workers
                self._active_workers = max(self._min_workers, min(initial_cap, safe_start))
            if self._active_workers < config.num_workers or config.unbounded_workers:
                cap_label = "unbounded" if config.unbounded_workers else str(config.num_workers)
                logger.info(
                    "Auto-workers initial start: %d/%s workers (train_budget=%.1f GiB / total=%.1f GiB)",
                    self._active_workers, cap_label, self._training_ram_budget_gb, total_gb,
                )

        self._num_groups = config.num_workers // config.coop_players
        self._group_conds = [threading.Condition() for _ in range(self._num_groups)]
        self._group_waiting = [0] * self._num_groups
        self._group_reset_gen = [0] * self._num_groups
        self._group_reset_results: list[dict[int, Transition]] = [{} for _ in range(self._num_groups)]
        self._group_needs_reset = [False] * self._num_groups
        self._on_slots_closed: Callable[[Sequence[int]], Any] | None = None
        self._closed = False

        if worker_factory is not None:
            self._worker_factory = worker_factory
        else:
            self._job = JobObject()
            self._worker_factory = self._default_worker_factory

        self._spire_flags_by_char: dict[str, int] = {
            str(k).upper(): int(v) for k, v in config.spire_obs_flags_by_char
        }
        self._pin_slot_character: bool = bool(self._spire_flags_by_char) and len(config.characters) > 1
        self._slot_characters: list[str] = [
            config.characters[i % len(config.characters)].upper() for i in range(config.num_workers)
        ]

        try:
            futures = [self._pool.submit(self._worker_factory, config.worker_id_offset + i) for i in range(self._active_workers)]
            for i, fut in enumerate(futures):
                self._workers[i] = fut.result()
        except Exception:
            self.close()
            raise

    def _slot_character(self, slot: int) -> str:
        if 0 <= slot < len(self._slot_characters):
            return self._slot_characters[slot]
        return self.config.characters[slot % len(self.config.characters)].upper()

    def _default_worker_factory(self, worker_id: int) -> Sts2WorkerEnv:
        slot = max(0, int(worker_id) - int(self.config.worker_id_offset))
        slot_char = self._slot_character(slot)
        spire_flags = self._spire_flags_by_char.get(slot_char, self.config.spire_obs_flags)
        return Sts2WorkerEnv(
            worker_id=worker_id,
            backend=self.config.backend,
            game_root=self.config.game_root,
            workers_root=self.config.workers_root,
            fps_limit=self.config.fps_limit,
            startup_timeout=self.config.startup_timeout,
            step_timeout=self.config.step_timeout,
            job=self._job,
            decode_obs=self.config.verify_action_mask,
            use_stdio=self.config.headless_stdio,
            spire_obs_flags=spire_flags,
            spire_vocab_dir=self.config.spire_vocab_dir,
        )

    @property
    def num_workers(self) -> int: return max(self.config.num_workers, len(self._workers))
    @property
    def active_workers(self) -> int: return self._active_workers
    @property
    def seed_cursor(self) -> int: return self._seed_cursor
    @property
    def card_ban_prob(self) -> float: return self._cond.card_ban_prob
    @property
    def has_active_conditioning(self) -> bool: return self._cond.has_active_conditioning

    @property
    def hard_floor_threshold(self) -> int:
        return self._hard_seeds.hard_floor_threshold if self._hard_seeds is not None else self.config.hard_floor_threshold

    def set_shaping_scale(self, scale: float) -> None:
        for tracker in self._trackers:
            tracker.set_shaping_scale(scale)

    def set_card_ban_prob(self, prob: float) -> None:
        self._cond.set_card_ban_prob(prob)

    def set_hard_floor_threshold(self, floor: int) -> None:
        if self._hard_seeds is not None:
            with self._hard_seed_lock:
                self._hard_seeds.hard_floor_threshold = max(1, int(floor))

    def set_on_slots_closed_callback(self, cb: Callable[[Sequence[int]], Any] | None) -> None:
        self._on_slots_closed = cb

    def get_slot_conditioning(self, slots: Sequence[int] | None = None, *, max_ban_cards: int = 48) -> tuple[np.ndarray, np.ndarray]:
        return self._cond.pack_slots(list(range(self._active_workers)) if slots is None else slots, max_ban_cards=max_ban_cards)

    def _prepare_obs(self, transition: Transition, *, slot: int = -1) -> tuple[FastFeatureBatch | FeatureBatch, Any]:
        return self._cond.prepare_obs(transition, slot=slot)

    def _ensure_slot_capacity(self, size: int) -> None:
        cur = len(self._workers)
        if size <= cur:
            return
        add = size - cur
        self._workers.extend([None] * add)
        self._current_obs.extend([None] * add)
        self._current_spire_obs.extend([(b"", ())] * add)
        self._slot_characters.extend(
            self.config.characters[(cur + i) % len(self.config.characters)].upper() for i in range(add)
        )
        self._restarts.extend([0] * add)
        self._trackers.extend(
            EpisodeTracker(self.config.worker_id_offset + cur + i, self.config.reward) for i in range(add)
        )
        self._cond.ensure_capacity(size)
        if size > getattr(self._pool, "_max_workers", cur):
            old_pool = self._pool
            self._pool = ThreadPoolExecutor(max_workers=size, thread_name_prefix="sts2-vec")
            old_pool.shutdown(wait=False)

    def adjust_active_workers(self, target: int) -> int:
        """Dynamically scale active worker count between rollouts (singleplayer only)."""
        if self.config.coop_players > 1:
            return self._active_workers
        if self.config.unbounded_workers:
            clamped = max(self._min_workers, int(target))
        else:
            clamped = max(self._min_workers, min(self.config.num_workers, int(target)))
        if clamped == self._active_workers:
            return self._active_workers

        if clamped < self._active_workers:
            slots_to_close = list(range(clamped, self._active_workers))
            self._active_workers = clamped
            if self._on_slots_closed is not None:
                self._on_slots_closed(slots_to_close)
            futs = []
            for slot in slots_to_close:
                w, self._workers[slot], self._current_obs[slot] = self._workers[slot], None, None
                self._current_spire_obs[slot] = (b"", ())
                if w is not None:
                    futs.append(self._pool.submit(w.close))
            for fut in futs:
                try:
                    fut.result(timeout=15.0)
                except Exception:
                    pass
            return self._active_workers

        self._ensure_slot_capacity(clamped)
        new_slots = list(range(self._active_workers, clamped))

        def _spawn_and_reset(slot: int, seed: int, char: str) -> tuple[int, Sts2WorkerEnv, Transition]:
            worker = self._worker_factory(self.config.worker_id_offset + slot)
            asc = self._sample_ascension_for_episode(char, seed)
            trans = worker.reset(seed=str(seed), character=char, ascension=asc)
            self._cond.sample_slot(slot, seed, character=char)
            self._trackers[slot].reset(trans, seed=seed, character=char, ascension=asc)
            return slot, worker, trans

        specs = [self._next_episode_spec(slot=s) for s in new_slots]
        spawned: list[tuple[int, Sts2WorkerEnv, Transition]] = []
        try:
            for fut in [self._pool.submit(_spawn_and_reset, s, seed, char) for s, (seed, char) in zip(new_slots, specs)]:
                spawned.append(fut.result())
        except Exception:
            for _s, w, _t in spawned:
                try:
                    w.close()
                except Exception:
                    pass
            raise

        for slot, worker, trans in spawned:
            self._workers[slot] = worker
            self._current_obs[slot] = self._prepare_obs(trans, slot=slot)
            self._current_spire_obs[slot] = (trans.spire_obs_frame, trans.spire_action_map)
        self._active_workers = clamped
        return self._active_workers

    def auto_tune_workers(self) -> tuple[int, float]:
        """Adjust active_workers based on training RAM budget and live system free RAM."""
        import sts2_rl.vec_env as _pkg

        worker_pids = [int(w.pid) for w in self._workers[: self._active_workers] if w is not None and getattr(w, "pid", None)]
        train_ram_gb = _pkg.get_training_ram_gb(worker_pids)
        if not self.config.auto_workers or self.config.coop_players > 1:
            return self._active_workers, train_ram_gb

        cap_label = "unbounded" if self.config.unbounded_workers else str(self.config.num_workers)
        budget_headroom_gb = self._training_ram_budget_gb - train_ram_gb
        if self.config.max_training_ram_gb <= 0.0:
            avail_gb, _ = get_system_memory_gb()
            headroom_gb = min(budget_headroom_gb, avail_gb - float(self.config.min_free_ram_gb))
        else:
            headroom_gb = budget_headroom_gb
        if headroom_gb < 0.0 and self._active_workers > self._min_workers:
            shed = max(4, min(16, int(((-headroom_gb) + 0.8) / self._est_worker_ram_gb) + 1))
            new_n = self.adjust_active_workers(self._active_workers - shed)
            logger.info("Auto-workers scaled DOWN to %d/%s (train_ram=%.2f GiB, headroom=%.2f GiB)", new_n, cap_label, train_ram_gb, headroom_gb)
            return new_n, train_ram_gb
        can_grow = self.config.unbounded_workers or (self._active_workers < self.config.num_workers)
        if headroom_gb > 1.2 and can_grow:
            add = max(2, min(16, int((headroom_gb - 0.6) / self._est_worker_ram_gb)))
            new_n = self.adjust_active_workers(self._active_workers + add)
            logger.info("Auto-workers scaled UP to %d/%s (train_ram=%.2f / %.1f GiB, headroom=%.2f GiB)", new_n, cap_label, train_ram_gb, self._training_ram_budget_gb, headroom_gb)
            return new_n, train_ram_gb
        return self._active_workers, train_ram_gb

    def _next_episode_spec(self, *, slot: int | None = None) -> tuple[int, str]:
        pinned_char = self._slot_character(slot) if (self._pin_slot_character and slot is not None) else None
        if self._hard_seeds is not None and pinned_char is None:
            with self._hard_seed_lock:
                hard = self._hard_seeds.sample_hard(self._seed_rng)
            if hard is not None:
                return hard
        seed = make_seed(self.config.seed_domain, self._seed_cursor)
        if domain_of(seed) != self.config.seed_domain:
            raise RuntimeError(f"seed {seed} violated domain {self.config.seed_domain.name}")
        self._seed_cursor += 1
        if pinned_char is not None:
            return seed, pinned_char
        character = self.config.characters[self._char_cursor % len(self.config.characters)]
        self._char_cursor += 1
        return seed, character

    def _sample_ascension_for_episode(self, character: str, seed: int) -> int:
        if self._curriculum is None or not self._curriculum.config.enabled:
            return self.config.ascension
        rng = random.Random((int(seed) * 1664525 + 1013904223) & 0xFFFFFFFF)
        with self._curriculum_lock:
            return self._curriculum.sample_ascension(character, rng=rng)

    def _respawn_worker(self, slot: int) -> Sts2WorkerEnv:
        self._restarts[slot] += 1
        if self._restarts[slot] > self.config.max_worker_restarts:
            raise RuntimeError(f"worker slot {slot} exceeded max_worker_restarts={self.config.max_worker_restarts}")
        old, self._workers[slot] = self._workers[slot], None
        if old is not None:
            try:
                old.close()
            except Exception:
                pass
        worker_id = self.config.worker_id_offset + slot
        logger.warning("Respawning worker slot=%d (worker_id=%d, restart=%d/%d)", slot, worker_id, self._restarts[slot], self.config.max_worker_restarts)
        new_worker = self._worker_factory(worker_id)
        self._workers[slot] = new_worker
        return new_worker

    def _reset_slot(self, slot: int, seed: int, character: str) -> Transition:
        ascension = self._sample_ascension_for_episode(character, seed)
        for attempt in range(2):
            worker = self._workers[slot] or self._respawn_worker(slot)
            try:
                trans = worker.reset(seed=str(seed), character=character, ascension=ascension)
                self._cond.sample_slot(slot, seed, character=character)
                self._cond.reset_cycle_guard(slot)
                self._trackers[slot].reset(trans, seed=seed, character=character, ascension=ascension)
                return trans
            except Exception as exc:
                logger.warning("Reset failed on slot=%d (attempt %d): %s", slot, attempt + 1, exc)
                if attempt == 0:
                    self._respawn_worker(slot)
                else:
                    raise
        raise RuntimeError("unreachable")

    def _reset_coop_group_leader(self, group_id: int, seed: int) -> dict[int, Transition]:
        k = self.config.coop_players
        slots = [group_id * k + r for r in range(k)]
        port = self.config.coop_base_port + group_id
        chars = [self.config.characters[(group_id * k + r) % len(self.config.characters)] for r in range(k)]

        for attempt in range(2):
            try:
                for slot in slots:
                    if self._workers[slot] is None:
                        self._respawn_worker(slot)
                host_worker = self._workers[slots[0]]
                assert host_worker is not None
                host_worker.host_multiplayer_lobby(port=port, max_players=k, seed=str(seed), character=chars[0], ascension=self.config.ascension)

                with ThreadPoolExecutor(max_workers=k, thread_name_prefix=f"sts2-coop-g{group_id}") as room_pool:
                    join_futs = [
                        room_pool.submit(
                            self._workers[slots[role]].join_multiplayer_lobby,  # type: ignore[union-attr]
                            port=port, net_id=1000 + group_id * 16 + role, character=chars[role],
                        )
                        for role in range(1, k)
                    ]
                    for jf in join_futs:
                        jf.result()
                    ready_futs = {
                        slot: room_pool.submit(self._workers[slot].ready_and_start_multiplayer, expected_players=k)  # type: ignore[union-attr]
                        for slot in slots
                    }
                    transitions: dict[int, Transition] = {}
                    for role, slot in enumerate(slots):
                        trans = ready_futs[slot].result()
                        self._trackers[slot].reset(trans, seed=seed, character=chars[role], ascension=self.config.ascension)
                        transitions[slot] = trans
                return transitions
            except Exception as exc:
                logger.warning("Co-op group %d reset failed (attempt %d): %s", group_id, attempt + 1, exc)
                if attempt == 0:
                    for slot in slots:
                        self._respawn_worker(slot)
                else:
                    raise
        raise RuntimeError("unreachable")

    def reset(self, *, explicit_seeds: Sequence[int] | None = None) -> tuple[list[FeatureBatch], list[tuple[bool, ...]], list[Transition]]:
        if self.config.coop_players > 1:
            if explicit_seeds is not None:
                if len(explicit_seeds) != self._num_groups:
                    raise ValueError(f"explicit_seeds length {len(explicit_seeds)} != num_groups {self._num_groups}")
                for s in explicit_seeds:
                    if domain_of(s) != self.config.seed_domain:
                        raise ValueError(f"seed {s} does not belong to {self.config.seed_domain.name}")
                group_seeds = list(explicit_seeds)
            else:
                group_seeds = [self._next_episode_spec()[0] for _ in range(self._num_groups)]
            with ThreadPoolExecutor(max_workers=self._num_groups, thread_name_prefix="sts2-coop-init") as gpool:
                merged: dict[int, Transition] = {}
                for fut in [gpool.submit(self._reset_coop_group_leader, gid, group_seeds[gid]) for gid in range(self._num_groups)]:
                    merged.update(fut.result())
            transitions = [merged[slot] for slot in range(self.num_workers)]
        else:
            active_n = self._active_workers
            if explicit_seeds is not None:
                if len(explicit_seeds) != active_n:
                    raise ValueError(f"explicit_seeds length {len(explicit_seeds)} != active_workers {active_n}")
                specs = []
                for s in explicit_seeds:
                    if domain_of(s) != self.config.seed_domain:
                        raise ValueError(f"seed {s} does not belong to {self.config.seed_domain.name}")
                    char = self.config.characters[self._char_cursor % len(self.config.characters)]
                    self._char_cursor += 1
                    specs.append((s, char))
            else:
                specs = [self._next_episode_spec(slot=s) for s in range(active_n)]
            transitions = [fut.result() for fut in [self._pool.submit(self._reset_slot, slot, seed, char) for slot, (seed, char) in enumerate(specs)]]

        features_list: list[FeatureBatch] = []
        masks_list: list[tuple[bool, ...]] = []
        for slot, trans in enumerate(transitions):
            feat, mask = self._prepare_obs(trans, slot=slot)
            self._current_obs[slot] = (feat, mask)
            self._current_spire_obs[slot] = (trans.spire_obs_frame, trans.spire_action_map)
            features_list.append(feat)
            masks_list.append(mask)
        return features_list, masks_list, transitions

    def _coordinate_coop_reset(self, slot: int, next_spec_fn: Callable[[], tuple[int, str]]) -> Transition:
        group_id = slot // self.config.coop_players
        cond = self._group_conds[group_id]
        with cond:
            my_gen = self._group_reset_gen[group_id]
            self._group_needs_reset[group_id] = True
            self._group_waiting[group_id] += 1
            if self._group_waiting[group_id] == self.config.coop_players:
                try:
                    next_seed, _ = next_spec_fn()
                    self._group_reset_results[group_id] = self._reset_coop_group_leader(group_id, next_seed)
                finally:
                    self._group_waiting[group_id] = 0
                    self._group_needs_reset[group_id] = False
                    self._group_reset_gen[group_id] = my_gen + 1
                    cond.notify_all()
            else:
                while self._group_reset_gen[group_id] == my_gen:
                    cond.wait()
            return self._group_reset_results[group_id][slot]

    def _record_episode_completion(self, completed: EpisodeSummary, trans: Transition | None) -> None:
        if self._curriculum is not None and not completed.stalled:
            with self._curriculum_lock:
                self._curriculum.record(completed.character, completed.ascension, completed.outcome == RunOutcome.VICTORY)
        if self._hard_seeds is not None:
            item_ids: list[int] | None = None
            if self.config.rare_seed_prob > 0.0 and trans is not None:
                if trans.fast_features is not None:
                    ff = trans.fast_features
                    item_ids = [
                        int(ff.primary_ids[i]) for i in range(ff.token_count)
                        if int(ff.token_types[i]) in (5, 9) and int(ff.primary_ids[i]) > 1
                    ]
                elif trans.observation is not None:
                    obs_ep = trans.observation
                    item_ids = [int(c.card_id) for c in obs_ep.player.master_deck if c.card_id > 1] + [
                        int(r.relic_id) for r in obs_ep.player.relics if r.relic_id > 1
                    ]
            with self._hard_seed_lock:
                self._hard_seeds.record_episode(
                    seed=completed.seed, character=completed.character, final_floor=completed.final_floor,
                    is_victory=completed.outcome == RunOutcome.VICTORY, stalled=completed.stalled, item_ids=item_ids,
                )

    def _step_slot(
        self, slot: int, action_id: int, next_spec_fn: Callable[[], tuple[int, str]]
    ) -> tuple[FeatureBatch, tuple[bool, ...], float, bool, bool, EpisodeSummary | None, Transition, AuxStepMeta]:
        tracker = self._trackers[slot]
        worker = self._workers[slot]
        prev_tr = tracker.prev
        step_floor = prev_tr.total_floor if prev_tr is not None else 0
        step_in_combat = bool(prev_tr.in_combat) if prev_tr is not None else False
        combat_cleared = False
        try:
            if worker is None:
                raise RuntimeError(f"worker slot {slot} is not initialized")
            self._cond.record_action(slot, int(action_id))
            trans = worker.step(int(action_id))
            res = tracker.step(trans)
            reward, terminated, truncated, stalled, combat_cleared = res.reward, res.terminated, res.truncated, res.stalled, res.combat_cleared
        except Exception as exc:
            logger.warning("Step failed on slot=%d action=%d: %s — respawning worker", slot, action_id, exc)
            self._respawn_worker(slot)
            reward, terminated, truncated, stalled = self.config.reward.stall_penalty, False, True, True
            trans = tracker.prev  # type: ignore[assignment]

        aux_meta = AuxStepMeta(
            floor=step_floor,
            in_combat=step_in_combat,
            combat_cleared=combat_cleared,
            post_hp_ratio=max(0.0, min(1.0, trans.hp / max(trans.max_hp, 1))) if trans is not None else 0.0,
            victory=bool(terminated and trans is not None and trans.outcome == RunOutcome.VICTORY),
            final_floor=max(tracker.max_floor_seen, trans.total_floor if trans is not None else 0),
        )

        completed: EpisodeSummary | None = None
        if terminated or truncated:
            completed = tracker.build_summary(truncated=truncated, stalled=stalled)
            self._record_episode_completion(completed, trans)
            if stalled:
                logger.warning(
                    "Worker %d stalled/faulted at floor=%d screen=%s steps=%d (seed=%d); resetting",
                    completed.worker_id, completed.final_floor, completed.last_screen.name, completed.steps, completed.seed,
                )
            if self.config.coop_players > 1:
                trans = self._coordinate_coop_reset(slot, next_spec_fn)
            else:
                next_seed, next_char = next_spec_fn(slot) if self._pin_slot_character else next_spec_fn()
                self._slot_characters[slot] = next_char.upper()
                trans = self._reset_slot(slot, next_seed, next_char)
        elif self.config.coop_players > 1 and self._group_needs_reset[slot // self.config.coop_players]:
            completed = tracker.build_summary(truncated=True, stalled=False)
            truncated = True
            trans = self._coordinate_coop_reset(slot, next_spec_fn)

        feat, mask = self._prepare_obs(trans, slot=slot)
        return feat, mask, reward, terminated, truncated, completed, trans, aux_meta

    def step(self, actions: Sequence[int]) -> VecStepResult:
        if len(actions) != self.num_workers:
            raise ValueError(f"expected {self.num_workers} actions, got {len(actions)}")
        spec_lock = threading.Lock()

        def next_spec(slot: int | None = None) -> tuple[int, str]:
            with spec_lock:
                return self._next_episode_spec(slot=slot)

        futures = [self._pool.submit(self._step_slot, slot, int(actions[slot]), next_spec) for slot in range(self.num_workers)]
        features, masks, rewards, terminateds, truncateds, completed, transitions, aux_metas = [], [], [], [], [], [], [], []
        for slot, fut in enumerate(futures):
            feat, mask, rew, term, trunc, ep, trans, aux = fut.result()
            self._current_obs[slot] = (feat, mask)
            self._current_spire_obs[slot] = (trans.spire_obs_frame, trans.spire_action_map)
            features.append(feat); masks.append(mask); rewards.append(rew)
            terminateds.append(term); truncateds.append(trunc); transitions.append(trans); aux_metas.append(aux)
            if ep is not None:
                completed.append(ep)
        return VecStepResult(features, masks, rewards, terminateds, truncateds, completed, transitions, tuple(aux_metas))

    def collect_async_rollout(
        self,
        target_steps: int,
        buffer: Any,
        infer_fn: Callable[..., tuple[Any, ...]],
        *,
        batch_wait_ms: float = 1.0,
        pass_conditioning: bool = False,
        pass_teacher_obs: bool = False,
    ) -> tuple[Any, list[EpisodeSummary], int]:
        return _collect_async(
            self, target_steps, buffer, infer_fn,
            batch_wait_ms=batch_wait_ms, pass_conditioning=pass_conditioning, pass_teacher_obs=pass_teacher_obs,
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            for fut in [self._pool.submit(w.close) for w in self._workers if w is not None]:
                try:
                    fut.result(timeout=15.0)
                except Exception:
                    pass
        finally:
            self._workers = [None] * self.num_workers
            self._pool.shutdown(wait=True, cancel_futures=True)
            if self._job is not None:
                self._job.close()
                self._job = None

    def __enter__(self) -> "Sts2VecEnv": return self
    def __exit__(self, *exc: object) -> None: self.close()
