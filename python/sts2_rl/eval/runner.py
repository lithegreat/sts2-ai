"""Async micro-batched policy evaluation and A0->A20 ascension ladder runners."""

from __future__ import annotations

import logging
import queue
import statistics
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Sequence

import torch

from ..action_mask import ACTION_COUNT
from ..env_client import Sts2WorkerEnv, Transition
from ..features import extract_features
from ..model import EntityTokenTransformer
from ..observation import RunOutcome
from ..ppo import select_actions
from ..reward import EpisodeSummary, EpisodeTracker, RewardConfig
from ..runtime_isolation import DEFAULT_GAME_ROOT, DEFAULT_WORKERS_ROOT, JobObject
from ..seeds import SeedDomain, domain_of
from ..vec_env.async_rollout import _drain_batch
from ..vocab import VocabTable
from .stats import (
    AscensionLadderLevel,
    AscensionLadderReport,
    EvalReport,
    aggregate_encounter_diagnostics,
    wilson_interval,
)

logger = logging.getLogger(__name__)


def _prepare_eval_obs(transition: Transition) -> tuple[object, object]:
    feat = transition.fast_features if transition.fast_features is not None else extract_features(transition.observation)  # type: ignore[arg-type]
    mask = transition.action_mask
    if not bool(mask.any() if hasattr(mask, "any") else any(mask)):
        fallback = [False] * ACTION_COUNT
        fallback[0] = True
        mask = tuple(fallback)
    return feat, mask


def evaluate_policy(
    model: EntityTokenTransformer,
    *,
    seeds: Sequence[int],
    character: str = "IRONCLAD",
    ascension: int = 10,
    num_workers: int = 4,
    worker_id_offset: int = 1000,
    device: torch.device,
    use_bf16: bool = True,
    greedy: bool = True,
    temperature: float = 1.0,
    fps_limit: int = 0,
    backend: str = "godot",
    use_stdio: bool = False,
    reward_config: RewardConfig | None = None,
    game_root: Path = DEFAULT_GAME_ROOT,
    workers_root: Path = DEFAULT_WORKERS_ROOT,
    worker_factory: Callable[[int], Sts2WorkerEnv] | None = None,
    reuse_workers: Sequence[Sts2WorkerEnv] | None = None,
    batch_wait_ms: float = 1.0,
) -> EvalReport:
    """Evaluate a policy over an exact manifest of EVALUATION-domain seeds (async micro-batched)."""
    if not seeds:
        raise ValueError("seeds must be non-empty")
    for s in seeds:
        if domain_of(s) != SeedDomain.EVALUATION:
            raise ValueError(f"Evaluation seed {s} is not in SeedDomain.EVALUATION (domain={domain_of(s).name})")

    t0 = time.perf_counter()
    rcfg = reward_config or RewardConfig()
    owns_workers = reuse_workers is None
    active_workers = min(max(1, len(reuse_workers) if reuse_workers is not None else num_workers), len(seeds))

    pending_seeds = list(seeds)
    seed_lock = threading.Lock()
    results_by_seed: dict[int, EpisodeSummary] = {}
    results_lock = threading.Lock()
    job: JobObject | None = None
    workers: list[Sts2WorkerEnv] = []
    pool = ThreadPoolExecutor(max_workers=active_workers, thread_name_prefix="sts2-eval")

    try:
        if reuse_workers is not None:
            workers = list(reuse_workers[:active_workers])
        else:
            if worker_factory is None:
                job = JobObject()
                factory: Callable[[int], Sts2WorkerEnv] = lambda wid: Sts2WorkerEnv(
                    worker_id=wid, backend=backend, game_root=game_root, workers_root=workers_root,
                    fps_limit=fps_limit, job=job, decode_obs=False, use_stdio=use_stdio,
                )
            else:
                factory = worker_factory
            workers = [fut.result() for fut in [pool.submit(factory, worker_id_offset + i) for i in range(active_workers)]]

        trackers = [EpisodeTracker(worker_id_offset + i, rcfg) for i in range(active_workers)]
        slot_events = [threading.Event() for _ in range(active_workers)]
        slot_actions: list[int | None] = [None] * active_workers
        req_queue: queue.Queue[tuple[int, object, object]] = queue.Queue()
        alive_lock = threading.Lock()
        alive_workers = active_workers

        def _eval_worker_loop(slot: int) -> None:
            nonlocal alive_workers
            ev, tracker, worker = slot_events[slot], trackers[slot], workers[slot]
            try:
                while True:
                    with seed_lock:
                        if not pending_seeds:
                            return
                        seed = pending_seeds.pop(0)
                    trans = worker.reset(seed=str(seed), character=character, ascension=ascension)
                    tracker.reset(trans, seed=seed, character=character, ascension=ascension)
                    feat, mask = _prepare_eval_obs(trans)
                    while True:
                        ev.clear()
                        slot_actions[slot] = None
                        req_queue.put((slot, feat, mask))
                        ev.wait()
                        act = slot_actions[slot]
                        if act is None:
                            return
                        trans = worker.step(int(act))
                        res = tracker.step(trans)
                        if res.terminated or res.truncated:
                            summary = tracker.build_summary(truncated=res.truncated, stalled=res.stalled)
                            with results_lock:
                                results_by_seed[summary.seed] = summary
                            break
                        feat, mask = _prepare_eval_obs(trans)
            finally:
                with alive_lock:
                    alive_workers -= 1

        futures = [pool.submit(_eval_worker_loop, slot) for slot in range(active_workers)]
        coalesce_sec = max(0.0, batch_wait_ms / 1000.0)
        try:
            while True:
                try:
                    first = req_queue.get(timeout=0.05)
                except queue.Empty:
                    if all(f.done() for f in futures):
                        break
                    continue

                with alive_lock:
                    cur_alive = max(1, alive_workers)
                batch_items = _drain_batch(
                    req_queue, first,
                    eff_target=max(1, min(cur_alive, (cur_alive * 3 + 3) // 4)),
                    max_items=active_workers, coalesce_sec=coalesce_sec,
                )
                actions, _, _ = select_actions(
                    model, [item[1] for item in batch_items], [item[2] for item in batch_items],  # type: ignore[arg-type]
                    device=device, use_bf16=use_bf16, greedy=greedy, temperature=temperature,
                )
                for idx, item in enumerate(batch_items):
                    slot_actions[item[0]] = int(actions[idx])
                    slot_events[item[0]].set()
        except Exception:
            for slot in range(active_workers):
                slot_actions[slot] = None
                slot_events[slot].set()
            raise
        finally:
            for fut in futures:
                fut.result()
    finally:
        try:
            if owns_workers:
                for fut in [pool.submit(w.close) for w in workers]:
                    try:
                        fut.result(timeout=15.0)
                    except Exception:
                        pass
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
            if job is not None:
                job.close()

    ordered = tuple(results_by_seed[s] for s in seeds)
    floors = [ep.final_floor for ep in ordered]
    wins = sum(1 for ep in ordered if ep.outcome == RunOutcome.VICTORY)
    ci_lo, ci_hi = wilson_interval(wins, len(ordered))
    try:
        vocab: VocabTable | None = VocabTable.load()
    except Exception:
        vocab = None

    return EvalReport(
        num_episodes=len(ordered), character=character, ascension=ascension, greedy=greedy, temperature=temperature,
        win_rate=wins / len(ordered), win_rate_ci_low=ci_lo, win_rate_ci_high=ci_hi,
        mean_floor=statistics.fmean(floors), median_floor=float(statistics.median(floors)), max_floor=max(floors),
        mean_act=statistics.fmean(ep.final_act for ep in ordered),
        mean_reward=statistics.fmean(ep.total_reward for ep in ordered),
        mean_steps=statistics.fmean(ep.steps for ep in ordered),
        mean_combats_cleared=statistics.fmean(ep.combats_cleared for ep in ordered),
        stalled_episodes=sum(1 for ep in ordered if ep.stalled),
        elapsed_sec=time.perf_counter() - t0,
        episodes=ordered,
        encounter_breakdown=aggregate_encounter_diagnostics(ordered, vocab=vocab),
        death_by_screen=dict(Counter(ep.last_screen.name for ep in ordered if ep.outcome == RunOutcome.DEFEAT)),
        stall_by_screen=dict(Counter(ep.last_screen.name for ep in ordered if ep.stalled)),
        free_rewards_skipped=sum(ep.free_rewards_skipped for ep in ordered),
    )


def evaluate_ascension_ladder(
    model: EntityTokenTransformer,
    *,
    seeds: Sequence[int],
    character: str = "IRONCLAD",
    start_ascension: int = 0,
    max_ascension: int = 20,
    advance_threshold: float = 0.5,
    sweep_all: bool = False,
    num_workers: int = 4,
    worker_id_offset: int = 1000,
    device: torch.device,
    use_bf16: bool = True,
    greedy: bool = True,
    temperature: float = 1.0,
    fps_limit: int = 0,
    backend: str = "godot",
    reward_config: RewardConfig | None = None,
    game_root: Path = DEFAULT_GAME_ROOT,
    workers_root: Path = DEFAULT_WORKERS_ROOT,
    worker_factory: Callable[[int], Sts2WorkerEnv] | None = None,
) -> AscensionLadderReport:
    """Evaluate a policy across an A0->A20 ascension ladder using strict EVALUATION seeds."""
    if not (0 <= start_ascension <= max_ascension <= 20):
        raise ValueError(f"Invalid ascension ladder bounds: start={start_ascension}, max={max_ascension}")
    if not (0.0 <= advance_threshold <= 1.0):
        raise ValueError(f"advance_threshold must be in [0, 1], got {advance_threshold}")

    levels: list[AscensionLadderLevel] = []
    highest_cleared: int | None = None
    for asc in range(start_ascension, max_ascension + 1):
        report = evaluate_policy(
            model, seeds=seeds, character=character, ascension=asc, num_workers=num_workers,
            worker_id_offset=worker_id_offset, device=device, use_bf16=use_bf16, greedy=greedy,
            temperature=temperature, fps_limit=fps_limit, backend=backend,
            reward_config=reward_config, game_root=game_root, workers_root=workers_root, worker_factory=worker_factory,
        )
        passed = report.win_rate >= advance_threshold
        if passed:
            highest_cleared = asc
        levels.append(AscensionLadderLevel(ascension=asc, passed=passed, report=report))
        logger.info(
            "Ladder %s A%d: win_rate=%.1f%% (threshold=%.0f%%, %s) | mean_floor=%.2f | stalled=%d",
            character, asc, 100.0 * report.win_rate, 100.0 * advance_threshold,
            "PASS" if passed else "STOP", report.mean_floor, report.stalled_episodes,
        )
        if not passed and not sweep_all:
            break

    return AscensionLadderReport(
        character=character, start_ascension=start_ascension, max_ascension=max_ascension,
        advance_threshold=advance_threshold, highest_cleared_ascension=highest_cleared, levels=tuple(levels),
    )
