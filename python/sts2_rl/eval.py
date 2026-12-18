"""Isolated evaluation runner strictly using SeedDomain.EVALUATION seeds."""

from __future__ import annotations

import argparse
import json
import logging
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Sequence

import torch

from .action_mask import ACTION_COUNT
from .env_client import Sts2WorkerEnv, Transition
from .features import FeatureBatch, extract_features
from .model import EntityTokenTransformer, ModelConfig
from .observation import RunOutcome
from .ppo import check_vram_budget, load_checkpoint, select_actions
from .reward import EpisodeSummary, EpisodeTracker, RewardConfig
from .runtime_isolation import DEFAULT_GAME_ROOT, DEFAULT_WORKERS_ROOT, JobObject
from .seeds import SeedDomain, domain_of, evaluation_seeds

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EvalReport:
    num_episodes: int
    character: str
    ascension: int
    greedy: bool
    temperature: float
    win_rate: float
    mean_floor: float
    median_floor: float
    max_floor: int
    mean_act: float
    mean_reward: float
    mean_steps: float
    mean_combats_cleared: float
    stalled_episodes: int
    elapsed_sec: float
    episodes: tuple[EpisodeSummary, ...]

    def to_dict(self) -> dict[str, object]:
        d = asdict(self)
        for ep in d["episodes"]:  # type: ignore[union-attr]
            ep["outcome"] = RunOutcome(ep["outcome"]).name
            ep["last_screen"] = ep["last_screen"].name if hasattr(ep["last_screen"], "name") else str(ep["last_screen"])
        return d


def _prepare_eval_obs(transition: Transition) -> tuple[object, object]:
    feat = (
        transition.fast_features
        if transition.fast_features is not None
        else extract_features(transition.observation)  # type: ignore[arg-type]
    )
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
    worker_id_offset: int = 100,
    device: torch.device,
    use_bf16: bool = True,
    greedy: bool = True,
    temperature: float = 1.0,
    fps_limit: int = 0,
    reward_config: RewardConfig | None = None,
    game_root: Path = DEFAULT_GAME_ROOT,
    workers_root: Path = DEFAULT_WORKERS_ROOT,
    worker_factory: Callable[[int], Sts2WorkerEnv] | None = None,
) -> EvalReport:
    """Evaluate a policy over an exact manifest of EVALUATION-domain seeds."""
    if not seeds:
        raise ValueError("seeds must be non-empty")
    for s in seeds:
        if domain_of(s) != SeedDomain.EVALUATION:
            raise ValueError(
                f"Evaluation seed {s} is not in SeedDomain.EVALUATION (domain={domain_of(s).name})"
            )

    t0 = time.perf_counter()
    rcfg = reward_config or RewardConfig()
    active_workers = min(max(1, num_workers), len(seeds))
    pending_seeds = list(seeds)
    results_by_seed: dict[int, EpisodeSummary] = {}

    job: JobObject | None = None
    workers: list[Sts2WorkerEnv] = []
    pool = ThreadPoolExecutor(max_workers=active_workers, thread_name_prefix="sts2-eval")

    try:
        if worker_factory is None:
            job = JobObject()

            def _make(wid: int) -> Sts2WorkerEnv:
                return Sts2WorkerEnv(
                    worker_id=wid,
                    game_root=game_root,
                    workers_root=workers_root,
                    fps_limit=fps_limit,
                    job=job,
                    decode_obs=False,
                )

            factory = _make
        else:
            factory = worker_factory

        workers = [
            fut.result()
            for fut in [
                pool.submit(factory, worker_id_offset + i) for i in range(active_workers)
            ]
        ]

        trackers = [EpisodeTracker(worker_id_offset + i, rcfg) for i in range(active_workers)]
        slot_seed: list[int | None] = [None] * active_workers
        slot_obs: list[tuple[FeatureBatch, tuple[bool, ...]] | None] = [None] * active_workers

        def _start_seed(slot: int, seed: int) -> tuple[FeatureBatch, tuple[bool, ...]]:
            trans = workers[slot].reset(
                seed=str(seed), character=character, ascension=ascension
            )
            trackers[slot].reset(trans, seed=seed, character=character, ascension=ascension)
            return _prepare_eval_obs(trans)

        # Initial seed assignment.
        init_futs: list[tuple[int, int, object]] = []
        for slot in range(active_workers):
            if pending_seeds:
                seed = pending_seeds.pop(0)
                slot_seed[slot] = seed
                init_futs.append((slot, seed, pool.submit(_start_seed, slot, seed)))
        for slot, _seed, fut in init_futs:
            slot_obs[slot] = fut.result()  # type: ignore[attr-defined]

        # Step until every evaluation seed finishes.
        while any(s is not None for s in slot_seed):
            active_slots = [i for i, s in enumerate(slot_seed) if s is not None]
            batch_feats = [slot_obs[i][0] for i in active_slots]  # type: ignore[index]
            batch_masks = [slot_obs[i][1] for i in active_slots]  # type: ignore[index]

            actions, _, _ = select_actions(
                model,
                batch_feats,
                batch_masks,
                device=device,
                use_bf16=use_bf16,
                greedy=greedy,
                temperature=temperature,
            )

            step_futs = [
                (slot, pool.submit(workers[slot].step, int(act)))
                for slot, act in zip(active_slots, actions)
            ]

            next_reset_futs: list[tuple[int, int, object]] = []
            for slot, fut in step_futs:
                trans = fut.result()
                res = trackers[slot].step(trans)
                if res.terminated or res.truncated:
                    summary = trackers[slot].build_summary(
                        truncated=res.truncated, stalled=res.stalled
                    )
                    results_by_seed[summary.seed] = summary
                    if pending_seeds:
                        next_seed = pending_seeds.pop(0)
                        slot_seed[slot] = next_seed
                        next_reset_futs.append(
                            (slot, next_seed, pool.submit(_start_seed, slot, next_seed))
                        )
                    else:
                        slot_seed[slot] = None
                        slot_obs[slot] = None
                else:
                    slot_obs[slot] = _prepare_eval_obs(trans)

            for slot, _seed, fut in next_reset_futs:
                slot_obs[slot] = fut.result()  # type: ignore[attr-defined]
    finally:
        try:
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
    elapsed = time.perf_counter() - t0
    floors = [ep.final_floor for ep in ordered]
    wins = sum(1 for ep in ordered if ep.outcome == RunOutcome.VICTORY)
    stalled = sum(1 for ep in ordered if ep.stalled)

    return EvalReport(
        num_episodes=len(ordered),
        character=character,
        ascension=ascension,
        greedy=greedy,
        temperature=temperature,
        win_rate=wins / len(ordered),
        mean_floor=statistics.fmean(floors),
        median_floor=float(statistics.median(floors)),
        max_floor=max(floors),
        mean_act=statistics.fmean(ep.final_act for ep in ordered),
        mean_reward=statistics.fmean(ep.total_reward for ep in ordered),
        mean_steps=statistics.fmean(ep.steps for ep in ordered),
        mean_combats_cleared=statistics.fmean(ep.combats_cleared for ep in ordered),
        stalled_episodes=stalled,
        elapsed_sec=elapsed,
        episodes=ordered,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate a trained STS2 RL checkpoint on held-out seeds.")
    p.add_argument("--checkpoint", type=Path, required=True, help="Path to checkpoint .pt file.")
    p.add_argument("--use-raw-model", action="store_true", help="Evaluate raw weights instead of EMA.")
    p.add_argument("--character", type=str, default="IRONCLAD")
    p.add_argument("--ascension", type=int, default=10)
    p.add_argument("--num-episodes", type=int, default=16)
    p.add_argument("--seed-start", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--worker-id-offset", type=int, default=100)
    p.add_argument("--temperature", type=float, default=0.0, help="0.0 = greedy argmax.")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--output", type=Path, default=None, help="Optional path to write JSON report.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = build_arg_parser().parse_args(argv)
    device = torch.device(args.device)
    check_vram_budget(device, max_fraction=0.75, enforce=True)

    ckpt = load_checkpoint(args.checkpoint, map_location="cpu")
    model_cfg = ModelConfig(**ckpt["model_config"])
    model = EntityTokenTransformer(model_cfg).to(device)
    weights = (
        ckpt["model_state"]
        if args.use_raw_model or ckpt.get("ema_state") is None
        else ckpt["ema_state"]
    )
    model.load_state_dict(weights)
    model.eval()

    seeds = evaluation_seeds(count=args.num_episodes, start=args.seed_start)
    greedy = args.temperature <= 0.0
    report = evaluate_policy(
        model,
        seeds=seeds,
        character=args.character,
        ascension=args.ascension,
        num_workers=args.num_workers,
        worker_id_offset=args.worker_id_offset,
        device=device,
        use_bf16=not args.no_bf16,
        greedy=greedy,
        temperature=1.0 if greedy else args.temperature,
    )

    logger.info(
        "Eval complete (%d eps, %s A%d, %.1fs): win_rate=%.1f%% mean_floor=%.2f median=%.1f max=%d mean_reward=%.2f stalled=%d",
        report.num_episodes,
        report.character,
        report.ascension,
        report.elapsed_sec,
        100.0 * report.win_rate,
        report.mean_floor,
        report.median_floor,
        report.max_floor,
        report.mean_reward,
        report.stalled_episodes,
    )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
        logger.info("Saved evaluation report to %s", args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
