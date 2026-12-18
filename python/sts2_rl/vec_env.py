"""Vectorized multi-worker headless STS2 environment with strict seed isolation."""

from __future__ import annotations

import logging
import queue
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from .action_mask import ACTION_COUNT, build_action_mask
from .env_client import Sts2WorkerEnv, Transition
from .features import FastFeatureBatch, FeatureBatch, extract_features
from .observation import RunOutcome, ScreenKind
from .reward import EpisodeSummary, EpisodeTracker, RewardConfig
from .runtime_isolation import DEFAULT_GAME_ROOT, DEFAULT_WORKERS_ROOT, JobObject, get_system_memory_gb
from .seeds import PrioritizedTrainingSeedSampler, SeedDomain, domain_of, make_seed

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class VecEnvConfig:
    num_workers: int = 6
    seed_domain: SeedDomain = SeedDomain.TRAINING
    seed_start: int = 0
    characters: tuple[str, ...] = ("IRONCLAD",)
    ascension: int = 10
    fps_limit: int = 0
    startup_timeout: float = 90.0
    step_timeout: float = 120.0
    max_worker_restarts: int = 32
    worker_id_offset: int = 0
    coop_players: int = 1
    coop_base_port: int = 34500
    hard_seed_prob: float = 0.0
    hard_floor_threshold: int = 14
    backend: str = "godot"
    auto_workers: bool = False
    min_workers: int = 8
    min_free_ram_gb: float = 4.0
    game_root: Path = DEFAULT_GAME_ROOT
    workers_root: Path = DEFAULT_WORKERS_ROOT
    reward: RewardConfig = RewardConfig()
    verify_action_mask: bool = False

    def validate(self) -> None:
        if self.num_workers <= 0:
            raise ValueError("num_workers must be positive")
        if self.coop_players < 1 or self.coop_players > 4:
            raise ValueError("coop_players must be in [1, 4]")
        if self.num_workers % self.coop_players != 0:
            raise ValueError(
                f"num_workers ({self.num_workers}) must be divisible by coop_players ({self.coop_players})"
            )
        if not self.characters:
            raise ValueError("characters must be non-empty")
        if self.seed_start < 0:
            raise ValueError("seed_start must be non-negative")


@dataclass(frozen=True)
class AuxStepMeta:
    floor: int = 0
    in_combat: bool = False
    combat_cleared: bool = False
    post_hp_ratio: float = 0.0
    victory: bool = False
    final_floor: int = 0


@dataclass(frozen=True)
class VecStepResult:
    features: list[FeatureBatch]
    action_masks: list[tuple[bool, ...]]
    rewards: list[float]
    terminated: list[bool]
    truncated: list[bool]
    completed_episodes: list[EpisodeSummary]
    transitions: list[Transition]
    aux_meta: tuple[AuxStepMeta, ...] = ()


WorkerFactory = Callable[[int], Sts2WorkerEnv]


class Sts2VecEnv:
    """Concurrent multi-worker wrapper managing N isolated STS2 headless processes.

    Each worker runs in its own isolated directory and loopback TCP bridge under a
    single Windows JobObject (KILL_ON_JOB_CLOSE). Episodes automatically reset on
    terminal/truncated transitions using strictly domain-isolated uint32 seeds.
    """

    def __init__(
        self,
        config: VecEnvConfig,
        *,
        worker_factory: WorkerFactory | None = None,
    ) -> None:
        config.validate()
        self.config = config
        self._seed_cursor = config.seed_start
        self._char_cursor = 0
        self._seed_rng = random.Random(config.seed_start + 1337)
        self._hard_seed_lock = threading.Lock()
        self._hard_seeds: PrioritizedTrainingSeedSampler | None = (
            PrioritizedTrainingSeedSampler(
                hard_seed_prob=config.hard_seed_prob,
                hard_floor_threshold=config.hard_floor_threshold,
            )
            if config.hard_seed_prob > 0.0 and config.seed_domain == SeedDomain.TRAINING
            else None
        )
        self._restarts = [0] * config.num_workers
        self._trackers = [
            EpisodeTracker(config.worker_id_offset + i, config.reward)
            for i in range(config.num_workers)
        ]
        self._job: JobObject | None = None
        self._pool = ThreadPoolExecutor(
            max_workers=config.num_workers,
            thread_name_prefix="sts2-vec",
        )
        self._workers: list[Sts2WorkerEnv | None] = [None] * config.num_workers
        self._current_obs: list[tuple[FeatureBatch, tuple[bool, ...]] | None] = [None] * config.num_workers
        self._active_workers: int = config.num_workers
        self._min_workers: int = max(1, min(config.min_workers, config.num_workers))
        self._est_worker_ram_gb: float = 0.16 if config.backend == "headless-host" else 0.55
        if config.auto_workers and config.coop_players == 1 and worker_factory is None:
            avail_gb, _ = get_system_memory_gb()
            budget_gb = max(0.0, avail_gb - config.min_free_ram_gb)
            safe_start = int(budget_gb / self._est_worker_ram_gb)
            self._active_workers = max(self._min_workers, min(config.num_workers, safe_start))
            if self._active_workers < config.num_workers:
                logger.info(
                    "Auto-workers initial clamp: starting %d/%d workers (free_ram=%.1f GiB, reserve=%.1f GiB)",
                    self._active_workers,
                    config.num_workers,
                    avail_gb,
                    config.min_free_ram_gb,
                )
        self._num_groups = config.num_workers // config.coop_players
        self._group_conds = [threading.Condition() for _ in range(self._num_groups)]
        self._group_waiting = [0] * self._num_groups
        self._group_reset_gen = [0] * self._num_groups
        self._group_reset_results: list[dict[int, Transition]] = [
            {} for _ in range(self._num_groups)
        ]
        self._group_needs_reset = [False] * self._num_groups
        self._closed = False

        if worker_factory is not None:
            self._worker_factory = worker_factory
        else:
            self._job = JobObject()
            self._worker_factory = self._default_worker_factory

        try:
            futures = [
                self._pool.submit(self._worker_factory, config.worker_id_offset + i)
                for i in range(self._active_workers)
            ]
            for i, fut in enumerate(futures):
                self._workers[i] = fut.result()
        except Exception:
            self.close()
            raise

    def _default_worker_factory(self, worker_id: int) -> Sts2WorkerEnv:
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
        )

    @property
    def num_workers(self) -> int:
        return self.config.num_workers

    @property
    def active_workers(self) -> int:
        return self._active_workers

    @property
    def seed_cursor(self) -> int:
        return self._seed_cursor

    def set_shaping_scale(self, scale: float) -> None:
        for tracker in self._trackers:
            tracker.set_shaping_scale(scale)

    def adjust_active_workers(self, target: int) -> int:
        """Dynamically scale active worker count between rollouts (singleplayer only)."""
        if self.config.coop_players > 1:
            return self._active_workers
        clamped = max(self._min_workers, min(self.config.num_workers, int(target)))
        if clamped == self._active_workers:
            return self._active_workers

        if clamped < self._active_workers:
            slots_to_close = list(range(clamped, self._active_workers))
            self._active_workers = clamped
            futs = []
            for slot in slots_to_close:
                w = self._workers[slot]
                self._workers[slot] = None
                self._current_obs[slot] = None
                if w is not None:
                    futs.append(self._pool.submit(w.close))
            for fut in futs:
                try:
                    fut.result(timeout=15.0)
                except Exception:
                    pass
            return self._active_workers

        # Scale up: spawn and reset new worker slots concurrently.
        old_active = self._active_workers
        new_slots = list(range(old_active, clamped))

        def _spawn_and_reset(slot: int, seed: int, char: str) -> tuple[int, Sts2WorkerEnv, Transition]:
            worker = self._worker_factory(self.config.worker_id_offset + slot)
            trans = worker.reset(seed=str(seed), character=char, ascension=self.config.ascension)
            self._trackers[slot].reset(
                trans, seed=seed, character=char, ascension=self.config.ascension
            )
            return slot, worker, trans

        specs = [self._next_episode_spec() for _ in new_slots]
        futs = [
            self._pool.submit(_spawn_and_reset, slot, seed, char)
            for slot, (seed, char) in zip(new_slots, specs)
        ]
        spawned: list[tuple[int, Sts2WorkerEnv, Transition]] = []
        try:
            for fut in futs:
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
            self._current_obs[slot] = self._prepare_obs(trans)
        self._active_workers = clamped
        return self._active_workers

    def auto_tune_workers(self) -> tuple[int, float]:
        """Adjust active_workers smoothly based on live system free RAM (with hysteresis)."""
        avail_gb, _ = get_system_memory_gb()
        if not self.config.auto_workers or self.config.coop_players > 1:
            return self._active_workers, avail_gb

        reserve = self.config.min_free_ram_gb
        if avail_gb < reserve and self._active_workers > self._min_workers:
            deficit_gb = (reserve + 1.0) - avail_gb
            shed = max(4, min(16, int(deficit_gb / self._est_worker_ram_gb) + 1))
            new_n = self.adjust_active_workers(self._active_workers - shed)
            logger.info(
                "Auto-workers scaled DOWN to %d/%d (free_ram=%.2f GiB < %.1f GiB)",
                new_n,
                self.config.num_workers,
                avail_gb,
                reserve,
            )
            return new_n, avail_gb

        if avail_gb > reserve + 2.5 and self._active_workers < self.config.num_workers:
            headroom_gb = avail_gb - (reserve + 1.5)
            add = max(2, min(8, int(headroom_gb / self._est_worker_ram_gb)))
            new_n = self.adjust_active_workers(self._active_workers + add)
            logger.info(
                "Auto-workers scaled UP to %d/%d (free_ram=%.2f GiB)",
                new_n,
                self.config.num_workers,
                avail_gb,
            )
            return new_n, avail_gb

        return self._active_workers, avail_gb

    def _next_episode_spec(self) -> tuple[int, str]:
        if self._hard_seeds is not None:
            with self._hard_seed_lock:
                hard = self._hard_seeds.sample_hard(self._seed_rng)
            if hard is not None:
                return hard
        seed = make_seed(self.config.seed_domain, self._seed_cursor)
        if domain_of(seed) != self.config.seed_domain:
            raise RuntimeError(
                f"seed {seed} violated domain {self.config.seed_domain.name}"
            )
        self._seed_cursor += 1
        character = self.config.characters[self._char_cursor % len(self.config.characters)]
        self._char_cursor += 1
        return seed, character

    def _prepare_obs(
        self, transition: Transition
    ) -> tuple[FastFeatureBatch | FeatureBatch, Any]:
        if transition.fast_features is not None:
            features: FastFeatureBatch | FeatureBatch = transition.fast_features
        else:
            assert transition.observation is not None
            features = extract_features(transition.observation)

        mask = transition.action_mask
        if self.config.verify_action_mask and not transition.is_run_over:
            assert transition.observation is not None
            expected = build_action_mask(transition.observation)
            if tuple(bool(x) for x in mask) != expected:
                logger.warning(
                    "Action mask mismatch on screen=%s floor=%d; using bridge mask",
                    transition.screen_kind.name,
                    transition.total_floor,
                )
        if not bool(mask.any() if hasattr(mask, "any") else any(mask)):
            # Defensive fallback so Categorical never receives all -inf logits.
            fallback = [False] * ACTION_COUNT
            fallback[0] = True
            mask = tuple(fallback)
        return features, mask

    def _respawn_worker(self, slot: int) -> Sts2WorkerEnv:
        self._restarts[slot] += 1
        if self._restarts[slot] > self.config.max_worker_restarts:
            raise RuntimeError(
                f"worker slot {slot} exceeded max_worker_restarts={self.config.max_worker_restarts}"
            )
        old = self._workers[slot]
        self._workers[slot] = None
        if old is not None:
            try:
                old.close()
            except Exception:
                pass
        worker_id = self.config.worker_id_offset + slot
        logger.warning(
            "Respawning worker slot=%d (worker_id=%d, restart=%d/%d)",
            slot,
            worker_id,
            self._restarts[slot],
            self.config.max_worker_restarts,
        )
        new_worker = self._worker_factory(worker_id)
        self._workers[slot] = new_worker
        return new_worker

    def _reset_slot(self, slot: int, seed: int, character: str) -> Transition:
        for attempt in range(2):
            worker = self._workers[slot]
            if worker is None:
                worker = self._respawn_worker(slot)
            try:
                trans = worker.reset(
                    seed=str(seed),
                    character=character,
                    ascension=self.config.ascension,
                )
                self._trackers[slot].reset(
                    trans,
                    seed=seed,
                    character=character,
                    ascension=self.config.ascension,
                )
                return trans
            except Exception as exc:
                logger.warning(
                    "Reset failed on slot=%d (attempt %d): %s", slot, attempt + 1, exc
                )
                if attempt == 0:
                    self._respawn_worker(slot)
                else:
                    raise
        raise RuntimeError("unreachable")

    def _reset_coop_group_leader(self, group_id: int, seed: int) -> dict[int, Transition]:
        """Host + join + ready all peers in one local 127.0.0.1 ENet co-op room."""
        k = self.config.coop_players
        slots = [group_id * k + r for r in range(k)]
        port = self.config.coop_base_port + group_id
        chars = [
            self.config.characters[(group_id * k + r) % len(self.config.characters)]
            for r in range(k)
        ]

        for attempt in range(2):
            try:
                for slot in slots:
                    if self._workers[slot] is None:
                        self._respawn_worker(slot)

                host_slot = slots[0]
                host_worker = self._workers[host_slot]
                assert host_worker is not None
                host_worker.host_multiplayer_lobby(
                    port=port,
                    max_players=k,
                    seed=str(seed),
                    character=chars[0],
                    ascension=self.config.ascension,
                )

                # Join all client peers concurrently on localhost ENet using a local pool
                # (never self._pool, which is already occupied by collect_async_rollout threads).
                with ThreadPoolExecutor(
                    max_workers=k, thread_name_prefix=f"sts2-coop-g{group_id}"
                ) as room_pool:
                    join_futs = []
                    for role in range(1, k):
                        c_slot = slots[role]
                        c_worker = self._workers[c_slot]
                        assert c_worker is not None
                        net_id = 1000 + group_id * 16 + role
                        join_futs.append(
                            room_pool.submit(
                                c_worker.join_multiplayer_lobby,
                                port=port,
                                net_id=net_id,
                                character=chars[role],
                            )
                        )
                    for jf in join_futs:
                        jf.result()

                    # Ready all players simultaneously so StartRunLobby triggers BeginRun.
                    ready_futs = {
                        slot: room_pool.submit(
                            self._workers[slot].ready_and_start_multiplayer,  # type: ignore[union-attr]
                            expected_players=k,
                        )
                        for slot in slots
                    }
                    transitions: dict[int, Transition] = {}
                    for role, slot in enumerate(slots):
                        trans = ready_futs[slot].result()
                        self._trackers[slot].reset(
                            trans,
                            seed=seed,
                            character=chars[role],
                            ascension=self.config.ascension,
                        )
                        transitions[slot] = trans
                return transitions
            except Exception as exc:
                logger.warning(
                    "Co-op group %d reset failed (attempt %d): %s", group_id, attempt + 1, exc
                )
                if attempt == 0:
                    for slot in slots:
                        self._respawn_worker(slot)
                else:
                    raise
        raise RuntimeError("unreachable")

    def reset(
        self,
        *,
        explicit_seeds: Sequence[int] | None = None,
    ) -> tuple[list[FeatureBatch], list[tuple[bool, ...]], list[Transition]]:
        if self.config.coop_players > 1:
            if explicit_seeds is not None:
                if len(explicit_seeds) != self._num_groups:
                    raise ValueError(
                        f"explicit_seeds length {len(explicit_seeds)} != num_groups {self._num_groups}"
                    )
                group_seeds = list(explicit_seeds)
                for s in group_seeds:
                    if domain_of(s) != self.config.seed_domain:
                        raise ValueError(
                            f"seed {s} does not belong to {self.config.seed_domain.name}"
                        )
            else:
                group_seeds = [self._next_episode_spec()[0] for _ in range(self._num_groups)]

            # Launch co-op rooms concurrently using dedicated one-shot threads so _pool stays free for peer joins.
            with ThreadPoolExecutor(max_workers=self._num_groups, thread_name_prefix="sts2-coop-init") as gpool:
                group_futs = [
                    gpool.submit(self._reset_coop_group_leader, gid, group_seeds[gid])
                    for gid in range(self._num_groups)
                ]
                merged: dict[int, Transition] = {}
                for fut in group_futs:
                    merged.update(fut.result())

            transitions = [merged[slot] for slot in range(self.num_workers)]
            features_list: list[FeatureBatch] = []
            masks_list: list[tuple[bool, ...]] = []
            for slot, trans in enumerate(transitions):
                feat, mask = self._prepare_obs(trans)
                self._current_obs[slot] = (feat, mask)
                features_list.append(feat)
                masks_list.append(mask)
            return features_list, masks_list, transitions

        specs: list[tuple[int, str]] = []
        active_n = self._active_workers
        if explicit_seeds is not None:
            if len(explicit_seeds) != active_n:
                raise ValueError(
                    f"explicit_seeds length {len(explicit_seeds)} != active_workers {active_n}"
                )
            for s in explicit_seeds:
                if domain_of(s) != self.config.seed_domain:
                    raise ValueError(
                        f"seed {s} does not belong to {self.config.seed_domain.name}"
                    )
                character = self.config.characters[
                    self._char_cursor % len(self.config.characters)
                ]
                self._char_cursor += 1
                specs.append((s, character))
        else:
            specs = [self._next_episode_spec() for _ in range(active_n)]

        futures = [
            self._pool.submit(self._reset_slot, slot, seed, character)
            for slot, (seed, character) in enumerate(specs)
        ]
        transitions = [fut.result() for fut in futures]

        features_list: list[FeatureBatch] = []
        masks_list: list[tuple[bool, ...]] = []
        for slot, trans in enumerate(transitions):
            feat, mask = self._prepare_obs(trans)
            self._current_obs[slot] = (feat, mask)
            features_list.append(feat)
            masks_list.append(mask)
        return features_list, masks_list, transitions

    def _coordinate_coop_reset(
        self,
        slot: int,
        next_spec_fn: Callable[[], tuple[int, str]],
    ) -> Transition:
        """Synchronize all peers in a co-op group to reset into a fresh local ENet room."""
        group_id = slot // self.config.coop_players
        k = self.config.coop_players
        cond = self._group_conds[group_id]
        with cond:
            my_gen = self._group_reset_gen[group_id]
            self._group_needs_reset[group_id] = True
            self._group_waiting[group_id] += 1
            if self._group_waiting[group_id] == k:
                try:
                    next_seed, _ = next_spec_fn()
                    self._group_reset_results[group_id] = self._reset_coop_group_leader(
                        group_id, next_seed
                    )
                finally:
                    self._group_waiting[group_id] = 0
                    self._group_needs_reset[group_id] = False
                    self._group_reset_gen[group_id] = my_gen + 1
                    cond.notify_all()
            else:
                while self._group_reset_gen[group_id] == my_gen:
                    cond.wait()
            return self._group_reset_results[group_id][slot]

    def _step_slot(
        self,
        slot: int,
        action_id: int,
        next_spec_fn: Callable[[], tuple[int, str]],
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
            trans = worker.step(int(action_id))
            step_res = tracker.step(trans)
            reward = step_res.reward
            terminated = step_res.terminated
            truncated = step_res.truncated
            stalled = step_res.stalled
            combat_cleared = step_res.combat_cleared
        except Exception as exc:
            logger.warning(
                "Step failed on slot=%d action=%d: %s — respawning worker",
                slot,
                action_id,
                exc,
            )
            self._respawn_worker(slot)
            reward = self.config.reward.stall_penalty
            terminated = False
            truncated = True
            stalled = True
            trans = tracker.prev  # type: ignore[assignment]

        post_hp_ratio = (
            max(0.0, min(1.0, trans.hp / max(trans.max_hp, 1)))
            if trans is not None
            else 0.0
        )
        victory = bool(terminated and trans is not None and trans.outcome == RunOutcome.VICTORY)
        final_floor = max(tracker.max_floor_seen, trans.total_floor if trans is not None else 0)
        aux_meta = AuxStepMeta(
            floor=step_floor,
            in_combat=step_in_combat,
            combat_cleared=combat_cleared,
            post_hp_ratio=post_hp_ratio,
            victory=victory,
            final_floor=final_floor,
        )

        completed: EpisodeSummary | None = None
        if terminated or truncated:
            completed = tracker.build_summary(truncated=truncated, stalled=stalled)
            if self._hard_seeds is not None:
                with self._hard_seed_lock:
                    self._hard_seeds.record_episode(
                        seed=completed.seed,
                        character=completed.character,
                        final_floor=completed.final_floor,
                        is_victory=completed.outcome == RunOutcome.VICTORY,
                        stalled=completed.stalled,
                    )
            if stalled:
                logger.warning(
                    "Worker %d stalled/faulted at floor=%d screen=%s steps=%d (seed=%d); resetting",
                    completed.worker_id,
                    completed.final_floor,
                    completed.last_screen.name,
                    completed.steps,
                    completed.seed,
                )
            if self.config.coop_players > 1:
                trans = self._coordinate_coop_reset(slot, next_spec_fn)
            else:
                next_seed, next_char = next_spec_fn()
                trans = self._reset_slot(slot, next_seed, next_char)
        elif self.config.coop_players > 1:
            group_id = slot // self.config.coop_players
            if self._group_needs_reset[group_id]:
                completed = tracker.build_summary(truncated=True, stalled=False)
                truncated = True
                trans = self._coordinate_coop_reset(slot, next_spec_fn)

        feat, mask = self._prepare_obs(trans)
        return feat, mask, reward, terminated, truncated, completed, trans, aux_meta

    def step(self, actions: Sequence[int]) -> VecStepResult:
        if len(actions) != self.num_workers:
            raise ValueError(
                f"expected {self.num_workers} actions, got {len(actions)}"
            )

        # Pre-allocate specs safely on the main thread when needed via lock-free closure?
        # Even simpler: keep a lock or step in threads and allocate next seeds under a tiny lock.
        import threading

        spec_lock = threading.Lock()

        def next_spec() -> tuple[int, str]:
            with spec_lock:
                return self._next_episode_spec()

        futures = [
            self._pool.submit(self._step_slot, slot, int(actions[slot]), next_spec)
            for slot in range(self.num_workers)
        ]

        features: list[FeatureBatch] = []
        masks: list[tuple[bool, ...]] = []
        rewards: list[float] = []
        terminateds: list[bool] = []
        truncateds: list[bool] = []
        completed: list[EpisodeSummary] = []
        transitions: list[Transition] = []
        aux_metas: list[AuxStepMeta] = []

        for slot, fut in enumerate(futures):
            feat, mask, rew, term, trunc, ep, trans, aux = fut.result()
            self._current_obs[slot] = (feat, mask)
            features.append(feat)
            masks.append(mask)
            rewards.append(rew)
            terminateds.append(term)
            truncateds.append(trunc)
            if ep is not None:
                completed.append(ep)
            transitions.append(trans)
            aux_metas.append(aux)

        return VecStepResult(
            features=features,
            action_masks=masks,
            rewards=rewards,
            terminated=terminateds,
            truncated=truncateds,
            completed_episodes=completed,
            transitions=transitions,
            aux_meta=tuple(aux_metas),
        )

    def collect_async_rollout(
        self,
        target_steps: int,
        buffer: Any,
        infer_fn: Callable[
            [list[FeatureBatch], list[tuple[bool, ...]]],
            tuple[Any, Any, Any],
        ],
        *,
        batch_wait_ms: float = 2.5,
    ) -> tuple[Any, list[EpisodeSummary], int]:
        """Collect exactly ``target_steps`` on-policy transitions without lockstep straggler waits.

        Each worker runs in its own thread and sends inference requests to the main
        thread, which micro-batches ready workers onto the GPU. When one worker resets
        or plays a slow enemy turn, all other workers keep stepping at full speed.
        """
        active_n = self._active_workers
        if target_steps <= 0:
            raise ValueError("target_steps must be positive")
        if any(self._current_obs[s] is None for s in range(active_n)):
            raise RuntimeError("Sts2VecEnv.reset() must be called before collect_async_rollout()")

        spec_lock = threading.Lock()
        reserve_lock = threading.Lock()
        reserved = 0
        group_in_step = [0] * self._num_groups
        completed_episodes: list[EpisodeSummary] = []
        ep_lock = threading.Lock()

        def next_spec() -> tuple[int, str]:
            with spec_lock:
                return self._next_episode_spec()

        # Request item: (slot, feat, mask, reply_event, reply_holder)
        req_queue: queue.Queue[tuple[int, FeatureBatch, tuple[bool, ...], threading.Event, list[Any]]] = queue.Queue()

        def worker_loop(slot: int) -> None:
            nonlocal reserved
            group_id = slot // self.config.coop_players
            while True:
                if self.config.coop_players > 1 and self._group_needs_reset[group_id]:
                    trans = self._coordinate_coop_reset(slot, next_spec)
                    self._current_obs[slot] = self._prepare_obs(trans)
                with reserve_lock:
                    if reserved >= target_steps:
                        # In co-op mode, if a teammate is mid-step waiting on our EndTurn or
                        # MapVote synchronization, finish our side of the sync before exiting!
                        if self.config.coop_players == 1 or group_in_step[group_id] == 0:
                            break
                    reserved += 1

                cur = self._current_obs[slot]
                assert cur is not None
                feat, mask = cur
                ev = threading.Event()
                holder: list[Any] = []
                req_queue.put((slot, feat, mask, ev, holder))
                ev.wait()
                if not holder:
                    break
                action, log_prob, value, max_prob = holder[0]

                with reserve_lock:
                    group_in_step[group_id] += 1
                try:
                    next_feat, next_mask, rew, term, trunc, ep, _trans, aux = self._step_slot(
                        slot, int(action), next_spec
                    )
                finally:
                    with reserve_lock:
                        group_in_step[group_id] -= 1

                self._current_obs[slot] = (next_feat, next_mask)
                buffer.add_step(
                    slot,
                    feature=feat,
                    action_mask=mask,
                    action=int(action),
                    log_prob=float(log_prob),
                    value=float(value),
                    reward=float(rew),
                    terminated=bool(term),
                    truncated=bool(trunc),
                    floor=aux.floor,
                    in_combat=aux.in_combat,
                    combat_cleared=aux.combat_cleared,
                    post_hp_ratio=aux.post_hp_ratio,
                    victory=aux.victory,
                    final_floor=aux.final_floor,
                    max_prob=float(max_prob),
                )
                if ep is not None:
                    with ep_lock:
                        completed_episodes.append(ep)

            # Drain any pending co-op room reset initiated by a peer on the final step.
            if self.config.coop_players > 1 and self._group_needs_reset[group_id]:
                trans = self._coordinate_coop_reset(slot, next_spec)
                self._current_obs[slot] = self._prepare_obs(trans)

        futures = [self._pool.submit(worker_loop, slot) for slot in range(active_n)]
        served = 0
        coalesce_sec = max(0.0, batch_wait_ms / 1000.0)
        target_batch = max(4, (active_n * 3) // 4)
        allow_coop_tail = self.config.coop_players > 1

        try:
            while (served < target_steps) or (allow_coop_tail and not all(f.done() for f in futures)):
                try:
                    first = req_queue.get(timeout=0.05)
                except queue.Empty:
                    if all(f.done() for f in futures):
                        break
                    continue

                batch_items = [first]
                if coalesce_sec > 0.0 and len(batch_items) < target_batch:
                    deadline = time.perf_counter() + coalesce_sec
                    while len(batch_items) < active_n:
                        remaining = deadline - time.perf_counter()
                        if remaining <= 0.0:
                            break
                        try:
                            batch_items.append(req_queue.get(timeout=remaining))
                        except queue.Empty:
                            break
                while len(batch_items) < active_n:
                    try:
                        batch_items.append(req_queue.get_nowait())
                    except queue.Empty:
                        break

                feats = [item[1] for item in batch_items]
                masks = [item[2] for item in batch_items]
                infer_out = infer_fn(feats, masks)
                actions, log_probs, values = infer_out[0], infer_out[1], infer_out[2]
                max_probs = infer_out[3] if len(infer_out) >= 4 else None
                for idx, item in enumerate(batch_items):
                    mp = float(max_probs[idx]) if max_probs is not None else 0.0
                    item[4].append((int(actions[idx]), float(log_probs[idx]), float(values[idx]), mp))
                    item[3].set()
                served += len(batch_items)
        except Exception:
            # Unblock any waiting worker threads cleanly before re-raising.
            while not req_queue.empty():
                try:
                    req_queue.get_nowait()[3].set()
                except queue.Empty:
                    break
            raise
        finally:
            for fut in futures:
                fut.result()

        # Bootstrap value for every active worker's current post-rollout state in one GPU batch.
        import numpy as np

        last_feats = [self._current_obs[s][0] for s in range(active_n)]  # type: ignore[index]
        last_masks = [self._current_obs[s][1] for s in range(active_n)]  # type: ignore[index]
        last_out = infer_fn(last_feats, last_masks)
        active_last_vals = last_out[2]
        if active_n == self.num_workers:
            last_values = active_last_vals
        else:
            last_values = np.zeros((self.num_workers,), dtype=np.float32)
            last_values[:active_n] = active_last_vals
        return last_values, completed_episodes, served

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            close_futures = [
                self._pool.submit(w.close) for w in self._workers if w is not None
            ]
            for fut in close_futures:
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

    def __enter__(self) -> "Sts2VecEnv":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


__all__ = [
    "Sts2VecEnv",
    "VecEnvConfig",
    "VecStepResult",
]
