"""Vectorized multi-worker headless STS2 environment with strict seed isolation."""

from __future__ import annotations

import json
import logging
import queue
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from .action_mask import ACTION_COUNT, SELECT_OPTION_START, RoomCycleGuard, build_action_mask
from .curriculum import AscensionCurriculum
from .env_client import Sts2WorkerEnv, Transition
from .features import FastFeatureBatch, FeatureBatch, extract_features
from .observation import OptionKind, RunOutcome, ScreenKind
from .reward import EpisodeSummary, EpisodeTracker, RewardConfig
from .runtime_isolation import (
    DEFAULT_GAME_ROOT,
    DEFAULT_WORKERS_ROOT,
    JobObject,
    get_system_memory_gb,
    get_training_ram_gb,
)
from .seeds import PrioritizedTrainingSeedSampler, SeedDomain, domain_of, make_seed
from .vocab import VocabTable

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
    rare_seed_prob: float = 0.0
    card_ban_prob: float = 0.0
    plans_file: Path | None = None
    plan_free_prob: float = 0.72
    enable_cycle_guard: bool = True
    backend: str = "godot"
    headless_stdio: bool = False
    auto_workers: bool = False
    min_workers: int = 8
    min_free_ram_gb: float = 4.0
    max_training_ram_gb: float = 0.0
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
            if (config.hard_seed_prob > 0.0 or config.rare_seed_prob > 0.0)
            and config.seed_domain == SeedDomain.TRAINING
            else None
        )
        self._restarts = [0] * config.num_workers
        self._card_ban_prob: float = float(config.card_ban_prob)
        self._slot_banned_cards: list[frozenset[int]] = [frozenset()] * config.num_workers
        self._slot_banned_cards_tuple: list[tuple[int, ...]] = [()] * config.num_workers
        self._slot_plan_ids: list[int] = [0] * config.num_workers
        self._plan_ban_sets: list[frozenset[int]] = []
        self._bannable_card_ids: tuple[int, ...] = ()
        if self._card_ban_prob > 0.0 and config.seed_domain == SeedDomain.TRAINING:
            self._ensure_bannable_card_ids()
        if config.plans_file is not None and config.seed_domain == SeedDomain.TRAINING:
            self._load_plans_file(config.plans_file)
        self._cycle_guards: list[RoomCycleGuard] = [
            RoomCycleGuard() for _ in range(config.num_workers)
        ]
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
        self._est_worker_ram_gb: float = 0.13 if config.backend == "headless-host" else 0.55
        _, total_gb = get_system_memory_gb()
        self._training_ram_budget_gb: float = (
            float(config.max_training_ram_gb)
            if config.max_training_ram_gb > 0.0
            else max(4.0, total_gb - config.min_free_ram_gb)
        )
        if config.auto_workers and config.coop_players == 1 and worker_factory is None:
            # Budget strictly against training's own physical RAM (ignoring other apps so
            # Windows Memory Compression / paging reclaims idle apps automatically).
            # Cap initial cold-start burst at 144 workers and ramp up smoothly per update.
            worker_budget_gb = max(0.0, self._training_ram_budget_gb - 4.5)
            safe_start = int(worker_budget_gb / self._est_worker_ram_gb)
            initial_cap = min(config.num_workers, 144) if config.num_workers > 144 else config.num_workers
            self._active_workers = max(self._min_workers, min(initial_cap, safe_start))
            if self._active_workers < config.num_workers:
                logger.info(
                    "Auto-workers initial start: %d/%d workers (train_budget=%.1f GiB / total=%.1f GiB, ignoring other apps)",
                    self._active_workers,
                    config.num_workers,
                    self._training_ram_budget_gb,
                    total_gb,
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
            use_stdio=self.config.headless_stdio,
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
            asc = self._sample_ascension_for_episode(char, seed)
            trans = worker.reset(seed=str(seed), character=char, ascension=asc)
            self._sample_slot_card_bans(slot, seed)
            self._trackers[slot].reset(
                trans, seed=seed, character=char, ascension=asc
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
            self._current_obs[slot] = self._prepare_obs(trans, slot=slot)
        self._active_workers = clamped
        return self._active_workers

    def auto_tune_workers(self) -> tuple[int, float]:
        """Adjust active_workers based ONLY on training's real physical RAM vs budget.

        Ignores Windows and unrelated apps (Chrome/VS Code/Steam) so OS memory compression
        can reclaim idle apps while training smoothly scales up to its dedicated budget.
        """
        worker_pids = [
            int(pid)
            for w in self._workers[: self._active_workers]
            if w is not None and (pid := getattr(w, "pid", None)) is not None
        ]
        train_ram_gb = get_training_ram_gb(worker_pids)
        if not self.config.auto_workers or self.config.coop_players > 1:
            return self._active_workers, train_ram_gb

        budget = self._training_ram_budget_gb
        headroom_gb = budget - train_ram_gb

        if headroom_gb < 0.0 and self._active_workers > self._min_workers:
            deficit_gb = (-headroom_gb) + 0.8
            shed = max(4, min(16, int(deficit_gb / self._est_worker_ram_gb) + 1))
            new_n = self.adjust_active_workers(self._active_workers - shed)
            logger.info(
                "Auto-workers scaled DOWN to %d/%d (train_ram=%.2f GiB > budget=%.1f GiB)",
                new_n,
                self.config.num_workers,
                train_ram_gb,
                budget,
            )
            return new_n, train_ram_gb

        if headroom_gb > 1.2 and self._active_workers < self.config.num_workers:
            add = max(2, min(16, int((headroom_gb - 0.6) / self._est_worker_ram_gb)))
            new_n = self.adjust_active_workers(self._active_workers + add)
            logger.info(
                "Auto-workers scaled UP to %d/%d (train_ram=%.2f / %.1f GiB)",
                new_n,
                self.config.num_workers,
                train_ram_gb,
                budget,
            )
            return new_n, train_ram_gb

        return self._active_workers, train_ram_gb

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

    def _ensure_bannable_card_ids(self) -> None:
        if self._bannable_card_ids:
            return
        try:
            vocab = VocabTable.load()
            starters = {
                "CARD.STRIKE_IRONCLAD",
                "CARD.DEFEND_IRONCLAD",
                "CARD.BASH",
                "CARD.ASCENDERS_BANE",
            }
            self._bannable_card_ids = tuple(
                idx
                for idx, key in enumerate(vocab.entries)
                if isinstance(key, str) and key.startswith("CARD.") and key not in starters
            )
        except Exception as exc:
            logger.warning("Failed to load vocab for random card bans: %s", exc)

    @property
    def card_ban_prob(self) -> float:
        return self._card_ban_prob

    def set_card_ban_prob(self, prob: float) -> None:
        if self.config.seed_domain != SeedDomain.TRAINING:
            return
        self._card_ban_prob = max(0.0, min(0.85, float(prob)))
        if self._card_ban_prob > 0.0:
            self._ensure_bannable_card_ids()

    @property
    def hard_floor_threshold(self) -> int:
        if self._hard_seeds is not None:
            return self._hard_seeds.hard_floor_threshold
        return self.config.hard_floor_threshold

    def set_hard_floor_threshold(self, floor: int) -> None:
        if self._hard_seeds is not None:
            with self._hard_seed_lock:
                self._hard_seeds.hard_floor_threshold = max(1, int(floor))

    def _load_plans_file(self, path: Path) -> None:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            vocab = VocabTable.load()
            plans_raw = raw.get("plans", []) if isinstance(raw, dict) else raw
            sets: list[frozenset[int]] = []
            for entry in plans_raw:
                card_keys = entry.get("ban_cards", []) if isinstance(entry, dict) else entry
                ids = set()
                for ck in card_keys:
                    key = ck if str(ck).startswith("CARD.") else f"CARD.{str(ck).upper()}"
                    vid = vocab.get_id(key)
                    if vid > 1:
                        ids.add(vid)
                if ids:
                    sets.append(frozenset(ids))
            self._plan_ban_sets = sets[:15]
        except Exception as exc:
            logger.warning("Failed to load plans file %s: %s", path, exc)

    def _sample_ascension_for_episode(self, character: str, seed: int) -> int:
        if self._curriculum is None or not self._curriculum.config.enabled:
            return self.config.ascension
        rng = random.Random((int(seed) * 1664525 + 1013904223) & 0xFFFFFFFF)
        with self._curriculum_lock:
            return self._curriculum.sample_ascension(character, rng=rng)

    @property
    def has_active_conditioning(self) -> bool:
        return bool(self._card_ban_prob > 0.0 or self._plan_ban_sets)

    def _sample_slot_card_bans(self, slot: int, seed: int) -> None:
        rng = random.Random((int(seed) * 2654435761 + slot * 1013904223) & 0xFFFFFFFF)
        banned: set[int] = set()
        plan_id = 0
        if self._plan_ban_sets and rng.random() >= self.config.plan_free_prob:
            plan_idx = rng.randrange(len(self._plan_ban_sets))
            plan_id = 1 + plan_idx
            banned.update(self._plan_ban_sets[plan_idx])
        if self._bannable_card_ids and self._card_ban_prob > 0.0:
            k = int(round(len(self._bannable_card_ids) * min(0.85, self._card_ban_prob)))
            if k > 0:
                banned.update(rng.sample(self._bannable_card_ids, k))
        self._slot_plan_ids[slot] = plan_id
        self._slot_banned_cards[slot] = frozenset(banned)
        self._slot_banned_cards_tuple[slot] = tuple(sorted(banned)[:48]) if banned else ()

    def get_slot_conditioning(
        self, slots: Sequence[int] | None = None, *, max_ban_cards: int = 48
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (banned_card_ids [B, max_ban_cards] int64, plan_ids [B] int64) for active slots."""
        idx_list = list(range(self._active_workers)) if slots is None else list(slots)
        bsz = len(idx_list)
        ban_arr = np.zeros((bsz, max_ban_cards), dtype=np.int64)
        plan_arr = np.zeros((bsz,), dtype=np.int64)
        for i, s in enumerate(idx_list):
            if 0 <= s < len(self._slot_plan_ids):
                plan_arr[i] = self._slot_plan_ids[s]
            if 0 <= s < len(self._slot_banned_cards_tuple):
                tup = self._slot_banned_cards_tuple[s]
                if tup:
                    k = min(len(tup), max_ban_cards)
                    ban_arr[i, :k] = tup[:k]
        return ban_arr, plan_arr

    def _prepare_obs(
        self, transition: Transition, *, slot: int = -1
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

        # Training-only per-episode card bans (covers BOTH REWARD CardReward and SHOP ShopCard).
        if (
            0 <= slot < len(self._slot_banned_cards)
            and self._slot_banned_cards[slot]
            and transition.screen_kind in (ScreenKind.REWARD, ScreenKind.SHOP)
            and not transition.is_run_over
        ):
            banned = self._slot_banned_cards[slot]
            target_kind = (
                int(OptionKind.CARD_REWARD)
                if transition.screen_kind == ScreenKind.REWARD
                else int(OptionKind.SHOP_CARD)
            )
            card_actions: list[tuple[int, int]] = []
            opt_indices = features.option_token_indices
            subtypes = features.subtype_ids
            primaries = features.primary_ids
            tcount = features.token_count
            for k in range(len(opt_indices)):
                ti = int(opt_indices[k])
                if ti < 0 or ti >= tcount:
                    continue
                act = SELECT_OPTION_START + k
                if not bool(mask[act]):
                    continue
                if int(subtypes[ti]) != target_kind:
                    continue
                eid = int(primaries[ti])
                if eid > 0:
                    card_actions.append((act, eid))
            if card_actions:
                to_ban = [act for act, eid in card_actions if eid in banned]
                if to_ban:
                    # On REWARD screen, always keep >=1 card choice if all offered cards were banned.
                    if transition.screen_kind == ScreenKind.REWARD and len(to_ban) >= len(card_actions):
                        to_ban = to_ban[:-1]
                    if to_ban:
                        if hasattr(mask, "copy"):
                            cand = mask.copy()
                            for act in to_ban:
                                cand[act] = False
                            if bool(cand.any()):
                                mask = cand
                        else:
                            mask_list = list(mask)
                            for act in to_ban:
                                mask_list[act] = False
                            if any(mask_list):
                                mask = tuple(mask_list)

        # Fair-play room-local menu cycle ban (SpireNet cycle.py).
        if (
            self.config.enable_cycle_guard
            and 0 <= slot < len(self._cycle_guards)
            and not transition.is_run_over
        ):
            guard = self._cycle_guards[slot]
            guard.observe(
                screen_kind=int(transition.screen_kind),
                total_floor=int(transition.total_floor),
                state_key=transition.obs_frame,
            )
            filtered = guard.filter_mask(transition.obs_frame, mask)
            if isinstance(mask, np.ndarray):
                mask = np.asarray(filtered, dtype=np.bool_)
            else:
                mask = filtered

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
        ascension = self._sample_ascension_for_episode(character, seed)
        for attempt in range(2):
            worker = self._workers[slot]
            if worker is None:
                worker = self._respawn_worker(slot)
            try:
                trans = worker.reset(
                    seed=str(seed),
                    character=character,
                    ascension=ascension,
                )
                self._sample_slot_card_bans(slot, seed)
                if 0 <= slot < len(self._cycle_guards):
                    self._cycle_guards[slot].reset()
                self._trackers[slot].reset(
                    trans,
                    seed=seed,
                    character=character,
                    ascension=ascension,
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
                feat, mask = self._prepare_obs(trans, slot=slot)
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
            feat, mask = self._prepare_obs(trans, slot=slot)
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
            if self.config.enable_cycle_guard and 0 <= slot < len(self._cycle_guards):
                self._cycle_guards[slot].record_action(int(action_id))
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
            if self._curriculum is not None and not completed.stalled:
                with self._curriculum_lock:
                    self._curriculum.record(
                        completed.character,
                        completed.ascension,
                        completed.outcome == RunOutcome.VICTORY,
                    )
            if self._hard_seeds is not None:
                item_ids: list[int] | None = None
                if self.config.rare_seed_prob > 0.0 and trans is not None:
                    if trans.fast_features is not None:
                        ff = trans.fast_features
                        # TOKEN_MASTER_DECK_CARD = 5, TOKEN_RELIC = 9
                        item_ids = [
                            int(ff.primary_ids[i])
                            for i in range(ff.token_count)
                            if int(ff.token_types[i]) in (5, 9) and int(ff.primary_ids[i]) > 1
                        ]
                    elif trans.observation is not None:
                        obs_ep = trans.observation
                        item_ids = [
                            int(c.card_id) for c in obs_ep.player.master_deck if c.card_id > 1
                        ] + [int(r.relic_id) for r in obs_ep.player.relics if r.relic_id > 1]
                with self._hard_seed_lock:
                    self._hard_seeds.record_episode(
                        seed=completed.seed,
                        character=completed.character,
                        final_floor=completed.final_floor,
                        is_victory=completed.outcome == RunOutcome.VICTORY,
                        stalled=completed.stalled,
                        item_ids=item_ids,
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

        feat, mask = self._prepare_obs(trans, slot=slot)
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
        infer_fn: Callable[..., tuple[Any, ...]],
        *,
        batch_wait_ms: float = 1.0,
        pass_conditioning: bool = False,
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

        is_coop = self.config.coop_players > 1
        spec_lock = threading.Lock()
        reserve_lock = threading.Lock()
        reserved = 0
        group_in_step = [0] * self._num_groups
        completed_episodes: list[EpisodeSummary] = []
        ep_lock = threading.Lock()

        # Pre-allocate per-slot reusable Events and reply slots (zero per-step Event allocations).
        slot_events = [threading.Event() for _ in range(active_n)]
        slot_replies: list[tuple[int, float, float, float] | None] = [None] * active_n

        def next_spec() -> tuple[int, str]:
            with spec_lock:
                return self._next_episode_spec()

        # Request item: (slot, feat, mask, step_bans, step_plan)
        req_queue: queue.Queue[
            tuple[int, FeatureBatch, tuple[bool, ...], tuple[int, ...], int]
        ] = queue.Queue()

        def worker_loop(slot: int) -> None:
            nonlocal reserved
            group_id = slot // self.config.coop_players
            ev = slot_events[slot]
            while True:
                if is_coop and self._group_needs_reset[group_id]:
                    trans = self._coordinate_coop_reset(slot, next_spec)
                    self._current_obs[slot] = self._prepare_obs(trans, slot=slot)
                with reserve_lock:
                    if reserved >= target_steps:
                        # In co-op mode, if a teammate is mid-step waiting on our EndTurn or
                        # MapVote synchronization, finish our side of the sync before exiting!
                        if not is_coop or group_in_step[group_id] == 0:
                            break
                    reserved += 1

                cur = self._current_obs[slot]
                assert cur is not None
                feat, mask = cur
                step_bans = self._slot_banned_cards_tuple[slot]
                step_plan = self._slot_plan_ids[slot]
                ev.clear()
                slot_replies[slot] = None
                req_queue.put((slot, feat, mask, step_bans, step_plan))
                ev.wait()
                reply = slot_replies[slot]
                if reply is None:
                    break
                action, log_prob, value, max_prob = reply

                if is_coop:
                    with reserve_lock:
                        group_in_step[group_id] += 1
                    try:
                        next_feat, next_mask, rew, term, trunc, ep, _trans, aux = self._step_slot(
                            slot, int(action), next_spec
                        )
                    finally:
                        with reserve_lock:
                            group_in_step[group_id] -= 1
                else:
                    next_feat, next_mask, rew, term, trunc, ep, _trans, aux = self._step_slot(
                        slot, int(action), next_spec
                    )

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
                    banned_cards=step_bans,
                    plan_id=step_plan,
                )
                if ep is not None:
                    with ep_lock:
                        completed_episodes.append(ep)

            # Drain any pending co-op room reset initiated by a peer on the final step.
            if is_coop and self._group_needs_reset[group_id]:
                trans = self._coordinate_coop_reset(slot, next_spec)
                self._current_obs[slot] = self._prepare_obs(trans, slot=slot)

        def _invoke_infer(
            feats: list[FeatureBatch],
            masks: list[tuple[bool, ...]],
            bans_list: list[tuple[int, ...]] | None,
            plans_list: list[int] | None,
        ) -> tuple[Any, ...]:
            if not pass_conditioning:
                return infer_fn(feats, masks)
            ban_arr: np.ndarray | None = None
            plan_arr: np.ndarray | None = None
            if bans_list is not None and any(bans_list):
                ban_arr = np.zeros((len(bans_list), 48), dtype=np.int64)
                for i, tup in enumerate(bans_list):
                    if tup:
                        k = min(len(tup), 48)
                        ban_arr[i, :k] = tup[:k]
            if plans_list is not None and any(plans_list):
                plan_arr = np.asarray(plans_list, dtype=np.int64)
            return infer_fn(feats, masks, ban_arr, plan_arr)

        futures = [self._pool.submit(worker_loop, slot) for slot in range(active_n)]
        served = 0
        coalesce_sec = max(0.0, batch_wait_ms / 1000.0)
        target_batch = max(1, min(active_n, max(4, (active_n * 3) // 4)))
        allow_coop_tail = is_coop

        try:
            while (served < target_steps) or (allow_coop_tail and not all(f.done() for f in futures)):
                try:
                    first = req_queue.get(timeout=0.05)
                except queue.Empty:
                    if all(f.done() for f in futures):
                        break
                    continue

                batch_items = [first]
                remaining_target = max(1, target_steps - served)
                eff_target = min(target_batch, remaining_target)
                if coalesce_sec > 0.0 and len(batch_items) < eff_target:
                    deadline = time.perf_counter() + coalesce_sec
                    while len(batch_items) < eff_target:
                        remaining = deadline - time.perf_counter()
                        if remaining <= 0.0:
                            break
                        try:
                            batch_items.append(req_queue.get(timeout=remaining))
                        except queue.Empty:
                            break
                # Sweep any extra already-queued requests without blocking.
                while len(batch_items) < active_n:
                    try:
                        batch_items.append(req_queue.get_nowait())
                    except queue.Empty:
                        break

                feats = [item[1] for item in batch_items]
                masks = [item[2] for item in batch_items]
                if pass_conditioning and self.has_active_conditioning:
                    bans_list = [item[3] for item in batch_items]
                    plans_list = [item[4] for item in batch_items]
                else:
                    bans_list = None
                    plans_list = None
                infer_out = _invoke_infer(feats, masks, bans_list, plans_list)
                actions, log_probs, values = infer_out[0], infer_out[1], infer_out[2]
                max_probs = infer_out[3] if len(infer_out) >= 4 else None
                for idx, item in enumerate(batch_items):
                    slot = item[0]
                    mp = float(max_probs[idx]) if max_probs is not None else 0.0
                    slot_replies[slot] = (
                        int(actions[idx]),
                        float(log_probs[idx]),
                        float(values[idx]),
                        mp,
                    )
                    slot_events[slot].set()
                served += len(batch_items)
        except Exception:
            # Unblock any waiting worker threads cleanly before re-raising.
            for slot in range(active_n):
                slot_replies[slot] = None
                slot_events[slot].set()
            raise
        finally:
            for fut in futures:
                fut.result()

        # Bootstrap value for every active worker's current post-rollout state in one GPU batch.
        last_feats = [self._current_obs[s][0] for s in range(active_n)]  # type: ignore[index]
        last_masks = [self._current_obs[s][1] for s in range(active_n)]  # type: ignore[index]
        if pass_conditioning and self.has_active_conditioning:
            last_bans = [self._slot_banned_cards_tuple[s] for s in range(active_n)]
            last_plans = [self._slot_plan_ids[s] for s in range(active_n)]
        else:
            last_bans = None
            last_plans = None
        last_out = _invoke_infer(last_feats, last_masks, last_bans, last_plans)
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
