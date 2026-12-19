"""Isolated evaluation runner strictly using SeedDomain.EVALUATION seeds."""

from __future__ import annotations

import argparse
import json
import logging
import math
import queue
import statistics
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Sequence

import torch

from .action_mask import ACTION_COUNT
from .env_client import Sts2WorkerEnv, Transition
from .features import FeatureBatch, extract_features
from .model import EntityTokenTransformer, ModelConfig
from .observation import RunOutcome
from .ppo import check_vram_budget, load_checkpoint, select_actions
from .reward import EncounterRecord, EpisodeSummary, EpisodeTracker, RewardConfig
from .runtime_isolation import DEFAULT_GAME_ROOT, DEFAULT_WORKERS_ROOT, JobObject
from .seeds import (
    SeedDomain,
    blind_panel_seeds,
    dev_panel_seeds,
    domain_of,
    evaluation_seeds,
)
from .vocab import VocabTable

logger = logging.getLogger(__name__)


def wilson_interval(wins: int, total: int, *, z: float = 1.959963984540054) -> tuple[float, float]:
    """Two-sided Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        return (0.0, 0.0)
    p = wins / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)
    return (max(0.0, center - half), min(1.0, center + half))


def _mcnemar_exact_pvalue(b: int, c: int) -> float:
    """Exact two-sided binomial p-value for paired discordant wins (b = A-only, c = B-only)."""
    n = b + c
    if n <= 0:
        return 1.0
    k = min(b, c)
    if n <= 1000:
        tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
        return min(1.0, 2.0 * tail)
    # Normal approximation with continuity correction for very large n.
    z = max(0.0, abs(b - c) - 1.0) / math.sqrt(n)
    return math.erfc(z / math.sqrt(2.0))


@dataclass(frozen=True)
class PairedComparisonReport:
    common_seeds: int
    wins_a: int
    wins_b: int
    win_rate_a: float
    win_rate_b: float
    ci_a: tuple[float, float]
    ci_b: tuple[float, float]
    a_won_b_lost: int
    b_won_a_lost: int
    net_delta: float
    p_value: float


def write_games_jsonl(report: "EvalReport", path: Path) -> Path:
    """Write one JSON line per evaluated seed for reproducible paired model comparison."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for ep in report.episodes:
            fh.write(
                json.dumps(
                    {
                        "seed": ep.seed,
                        "character": ep.character,
                        "ascension": ep.ascension,
                        "won": ep.outcome == RunOutcome.VICTORY,
                        "outcome": ep.outcome.name,
                        "final_floor": ep.final_floor,
                        "final_act": ep.final_act,
                        "steps": ep.steps,
                        "total_reward": round(ep.total_reward, 5),
                        "stalled": ep.stalled,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    return path


def compare_eval_jsonl(path_a: Path, path_b: Path) -> PairedComparisonReport:
    """Compare two models on identical seeds from their games.jsonl logs."""

    def _load(p: Path) -> dict[int, bool]:
        out: dict[int, bool] = {}
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            out[int(row["seed"])] = bool(row["won"])
        return out

    a_map = _load(path_a)
    b_map = _load(path_b)
    common = sorted(set(a_map).intersection(b_map))
    if not common:
        raise ValueError("no overlapping seeds between evaluation logs")
    wins_a = sum(1 for s in common if a_map[s])
    wins_b = sum(1 for s in common if b_map[s])
    a_only = sum(1 for s in common if a_map[s] and not b_map[s])
    b_only = sum(1 for s in common if b_map[s] and not a_map[s])
    n = len(common)
    return PairedComparisonReport(
        common_seeds=n,
        wins_a=wins_a,
        wins_b=wins_b,
        win_rate_a=wins_a / n,
        win_rate_b=wins_b / n,
        ci_a=wilson_interval(wins_a, n),
        ci_b=wilson_interval(wins_b, n),
        a_won_b_lost=a_only,
        b_won_a_lost=b_only,
        net_delta=(wins_a - wins_b) / n,
        p_value=_mcnemar_exact_pvalue(a_only, b_only),
    )


@dataclass(frozen=True)
class EncounterDiagnostics:
    encounter_id: int
    encounter_key: str
    encounters_seen: int
    clears: int
    deaths: int
    death_rate: float
    mean_hp_loss: float
    mean_hp_loss_ratio: float
    max_hp_loss: int
    mean_steps: float
    excess_hp_loss_ratio: float


def aggregate_encounter_diagnostics(
    episodes: Sequence[EpisodeSummary],
    vocab: VocabTable | None = None,
) -> tuple[EncounterDiagnostics, ...]:
    """Aggregate per-encounter HP loss, death rate, and excess damage vs per-act baseline."""
    by_encounter: dict[int, list[EncounterRecord]] = defaultdict(list)
    act_ratios: dict[int, list[float]] = defaultdict(list)
    for ep in episodes:
        for rec in ep.encounters:
            by_encounter[rec.encounter_id].append(rec)
            act_ratios[rec.act_index].append(rec.hp_loss_ratio)

    act_baseline = {
        act: statistics.fmean(vals) for act, vals in act_ratios.items() if vals
    }

    rows: list[EncounterDiagnostics] = []
    for enc_id, recs in by_encounter.items():
        seen = len(recs)
        clears = sum(1 for r in recs if r.cleared)
        deaths = sum(1 for r in recs if r.died)
        mean_loss = statistics.fmean(r.hp_loss for r in recs)
        mean_ratio = statistics.fmean(r.hp_loss_ratio for r in recs)
        max_loss = max(r.hp_loss for r in recs)
        mean_steps = statistics.fmean(r.steps for r in recs)
        baseline = statistics.fmean(act_baseline.get(r.act_index, mean_ratio) for r in recs)
        key = vocab.get_key(enc_id) if vocab is not None else f"ENCOUNTER#{enc_id}"
        rows.append(
            EncounterDiagnostics(
                encounter_id=enc_id,
                encounter_key=key,
                encounters_seen=seen,
                clears=clears,
                deaths=deaths,
                death_rate=deaths / seen,
                mean_hp_loss=mean_loss,
                mean_hp_loss_ratio=mean_ratio,
                max_hp_loss=max_loss,
                mean_steps=mean_steps,
                excess_hp_loss_ratio=mean_ratio - baseline,
            )
        )

    rows.sort(
        key=lambda r: (r.deaths, r.death_rate, r.mean_hp_loss_ratio, r.encounters_seen),
        reverse=True,
    )
    return tuple(rows)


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
    win_rate_ci_low: float = 0.0
    win_rate_ci_high: float = 0.0
    encounter_breakdown: tuple[EncounterDiagnostics, ...] = ()
    death_by_screen: dict[str, int] = field(default_factory=dict)
    stall_by_screen: dict[str, int] = field(default_factory=dict)
    free_rewards_skipped: int = 0

    def to_dict(self) -> dict[str, object]:
        d = asdict(self)
        for ep in d["episodes"]:  # type: ignore[union-attr]
            ep["outcome"] = RunOutcome(ep["outcome"]).name
            ep["last_screen"] = ep["last_screen"].name if hasattr(ep["last_screen"], "name") else str(ep["last_screen"])
        return d


@dataclass(frozen=True)
class AscensionLadderLevel:
    ascension: int
    passed: bool
    report: EvalReport


@dataclass(frozen=True)
class AscensionLadderReport:
    character: str
    start_ascension: int
    max_ascension: int
    advance_threshold: float
    highest_cleared_ascension: int | None
    levels: tuple[AscensionLadderLevel, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "character": self.character,
            "start_ascension": self.start_ascension,
            "max_ascension": self.max_ascension,
            "advance_threshold": self.advance_threshold,
            "highest_cleared_ascension": self.highest_cleared_ascension,
            "levels": [
                {
                    "ascension": lvl.ascension,
                    "passed": lvl.passed,
                    "report": lvl.report.to_dict(),
                }
                for lvl in self.levels
            ],
        }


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
            raise ValueError(
                f"Evaluation seed {s} is not in SeedDomain.EVALUATION (domain={domain_of(s).name})"
            )

    t0 = time.perf_counter()
    rcfg = reward_config or RewardConfig()
    owns_workers = reuse_workers is None
    if reuse_workers is not None:
        active_workers = min(max(1, len(reuse_workers)), len(seeds))
    else:
        active_workers = min(max(1, num_workers), len(seeds))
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

                def _make(wid: int) -> Sts2WorkerEnv:
                    return Sts2WorkerEnv(
                        worker_id=wid,
                        backend=backend,
                        game_root=game_root,
                        workers_root=workers_root,
                        fps_limit=fps_limit,
                        job=job,
                        decode_obs=False,
                        use_stdio=use_stdio,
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
        slot_events = [threading.Event() for _ in range(active_workers)]
        slot_actions: list[int | None] = [None] * active_workers
        req_queue: queue.Queue[tuple[int, object, object]] = queue.Queue()
        alive_lock = threading.Lock()
        alive_workers = active_workers

        def _eval_worker_loop(slot: int) -> None:
            nonlocal alive_workers
            ev = slot_events[slot]
            tracker = trackers[slot]
            worker = workers[slot]
            try:
                while True:
                    with seed_lock:
                        if not pending_seeds:
                            return
                        seed = pending_seeds.pop(0)
                    trans = worker.reset(
                        seed=str(seed), character=character, ascension=ascension
                    )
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
                            summary = tracker.build_summary(
                                truncated=res.truncated, stalled=res.stalled
                            )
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

                batch_items = [first]
                with alive_lock:
                    cur_alive = max(1, alive_workers)
                eff_target = max(1, min(cur_alive, (cur_alive * 3 + 3) // 4))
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
                while len(batch_items) < active_workers:
                    try:
                        batch_items.append(req_queue.get_nowait())
                    except queue.Empty:
                        break

                batch_feats = [item[1] for item in batch_items]
                batch_masks = [item[2] for item in batch_items]
                actions, _, _ = select_actions(
                    model,
                    batch_feats,  # type: ignore[arg-type]
                    batch_masks,  # type: ignore[arg-type]
                    device=device,
                    use_bf16=use_bf16,
                    greedy=greedy,
                    temperature=temperature,
                )
                for idx, item in enumerate(batch_items):
                    slot = item[0]
                    slot_actions[slot] = int(actions[idx])
                    slot_events[slot].set()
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
    elapsed = time.perf_counter() - t0
    floors = [ep.final_floor for ep in ordered]
    wins = sum(1 for ep in ordered if ep.outcome == RunOutcome.VICTORY)
    stalled = sum(1 for ep in ordered if ep.stalled)
    death_by_screen = Counter(
        ep.last_screen.name if hasattr(ep.last_screen, "name") else str(ep.last_screen)
        for ep in ordered
        if ep.outcome == RunOutcome.DEFEAT
    )
    stall_by_screen = Counter(
        ep.last_screen.name if hasattr(ep.last_screen, "name") else str(ep.last_screen)
        for ep in ordered
        if ep.stalled
    )
    free_rewards_skipped = sum(ep.free_rewards_skipped for ep in ordered)
    try:
        vocab: VocabTable | None = VocabTable.load()
    except Exception:
        vocab = None
    encounter_breakdown = aggregate_encounter_diagnostics(ordered, vocab=vocab)

    ci_lo, ci_hi = wilson_interval(wins, len(ordered))
    return EvalReport(
        num_episodes=len(ordered),
        character=character,
        ascension=ascension,
        greedy=greedy,
        temperature=temperature,
        win_rate=wins / len(ordered),
        win_rate_ci_low=ci_lo,
        win_rate_ci_high=ci_hi,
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
        encounter_breakdown=encounter_breakdown,
        death_by_screen=dict(death_by_screen),
        stall_by_screen=dict(stall_by_screen),
        free_rewards_skipped=free_rewards_skipped,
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
        raise ValueError(
            f"Invalid ascension ladder bounds: start={start_ascension}, max={max_ascension}"
        )
    if not (0.0 <= advance_threshold <= 1.0):
        raise ValueError(f"advance_threshold must be in [0, 1], got {advance_threshold}")

    levels: list[AscensionLadderLevel] = []
    highest_cleared: int | None = None

    for asc in range(start_ascension, max_ascension + 1):
        report = evaluate_policy(
            model,
            seeds=seeds,
            character=character,
            ascension=asc,
            num_workers=num_workers,
            worker_id_offset=worker_id_offset,
            device=device,
            use_bf16=use_bf16,
            greedy=greedy,
            temperature=temperature,
            fps_limit=fps_limit,
            backend=backend,
            reward_config=reward_config,
            game_root=game_root,
            workers_root=workers_root,
            worker_factory=worker_factory,
        )
        passed = report.win_rate >= advance_threshold
        if passed:
            highest_cleared = asc
        levels.append(AscensionLadderLevel(ascension=asc, passed=passed, report=report))
        logger.info(
            "Ladder %s A%d: win_rate=%.1f%% (threshold=%.0f%%, %s) | mean_floor=%.2f | stalled=%d",
            character,
            asc,
            100.0 * report.win_rate,
            100.0 * advance_threshold,
            "PASS" if passed else "STOP",
            report.mean_floor,
            report.stalled_episodes,
        )
        if not passed and not sweep_all:
            break

    return AscensionLadderReport(
        character=character,
        start_ascension=start_ascension,
        max_ascension=max_ascension,
        advance_threshold=advance_threshold,
        highest_cleared_ascension=highest_cleared,
        levels=tuple(levels),
    )


def _log_encounter_diagnostics(report: EvalReport, top_k: int = 10) -> None:
    if not report.encounter_breakdown:
        return
    logger.info("Top-%d problem encounters (by deaths & HP loss):", min(top_k, len(report.encounter_breakdown)))
    for row in report.encounter_breakdown[:top_k]:
        logger.info(
            "  %-34s seen=%2d deaths=%2d (%.0f%%) avg_hp_loss=%.1f (%.1f%%, excess=%+.1f%%) max=%d steps=%.1f",
            row.encounter_key,
            row.encounters_seen,
            row.deaths,
            100.0 * row.death_rate,
            row.mean_hp_loss,
            100.0 * row.mean_hp_loss_ratio,
            100.0 * row.excess_hp_loss_ratio,
            row.max_hp_loss,
            row.mean_steps,
        )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate a trained STS2 RL checkpoint on held-out seeds.")
    p.add_argument("--checkpoint", type=Path, default=None, help="Path to checkpoint .pt file.")
    p.add_argument("--compare", type=Path, nargs=2, metavar=("GAMES_A", "GAMES_B"), default=None, help="Compare two games.jsonl files on paired seeds.")
    p.add_argument("--use-raw-model", action="store_true", help="Evaluate raw weights instead of EMA.")
    p.add_argument("--character", type=str, default="IRONCLAD")
    p.add_argument("--ascension", type=int, default=10)
    p.add_argument("--backend", choices=("godot", "headless-host"), default="godot")
    p.add_argument("--panel", choices=("custom", "dev", "blind"), default="custom", help="Evaluation seed panel (disjoint dev/blind panels inside SeedDomain.EVALUATION).")
    p.add_argument("--ascension-ladder", action="store_true", help="Run A0->A20 auto-ascension ladder.")
    p.add_argument("--ascension-start", type=int, default=0)
    p.add_argument("--ascension-max", type=int, default=20)
    p.add_argument("--ladder-threshold", type=float, default=0.5, help="Win-rate threshold to advance ladder.")
    p.add_argument("--ladder-sweep-all", action="store_true", help="Evaluate every ascension in range even after a miss.")
    p.add_argument("--num-episodes", type=int, default=16)
    p.add_argument("--seed-start", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--worker-id-offset", type=int, default=1000)
    p.add_argument("--temperature", type=float, default=0.0, help="0.0 = greedy argmax.")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--output", type=Path, default=None, help="Optional path to write JSON report.")
    p.add_argument("--games-jsonl", type=Path, default=None, help="Optional path to write per-seed games.jsonl.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = build_arg_parser().parse_args(argv)
    if args.compare is not None:
        cmp_rep = compare_eval_jsonl(args.compare[0], args.compare[1])
        print(json.dumps(asdict(cmp_rep), indent=2))
        return 0
    if args.checkpoint is None:
        raise ValueError("--checkpoint is required unless --compare is used")
    device = torch.device(args.device)
    check_vram_budget(device, max_fraction=0.75, enforce=True)

    ckpt = load_checkpoint(args.checkpoint, map_location="cpu")
    raw_cfg = dict(ckpt["model_config"])
    if "value_bins" not in raw_cfg:
        raw_cfg["value_bins"] = 1
    raw_cfg.setdefault("value_symlog", False)
    for k in ("use_film", "use_owner_pooling", "use_additive_pointer", "use_static_prior", "use_deck_relic_mech"):
        raw_cfg.setdefault(k, False)
    model_cfg = ModelConfig(**raw_cfg)
    model = EntityTokenTransformer(model_cfg).to(device)
    weights = (
        ckpt["model_state"]
        if args.use_raw_model or ckpt.get("ema_state") is None
        else ckpt["ema_state"]
    )
    model.load_state_dict(weights)
    model.eval()

    if args.panel == "dev":
        seeds = dev_panel_seeds(count=args.num_episodes)
    elif args.panel == "blind":
        seeds = blind_panel_seeds(count=args.num_episodes)
    else:
        seeds = evaluation_seeds(count=args.num_episodes, start=args.seed_start)
    greedy = args.temperature <= 0.0

    if args.ascension_ladder:
        ladder = evaluate_ascension_ladder(
            model,
            seeds=seeds,
            character=args.character,
            start_ascension=args.ascension_start,
            max_ascension=args.ascension_max,
            advance_threshold=args.ladder_threshold,
            sweep_all=args.ladder_sweep_all,
            num_workers=args.num_workers,
            worker_id_offset=args.worker_id_offset,
            device=device,
            use_bf16=not args.no_bf16,
            backend=args.backend,
            greedy=greedy,
            temperature=1.0 if greedy else args.temperature,
        )
        logger.info(
            "Ascension ladder complete (%s, A%d..A%d): highest_cleared=%s",
            ladder.character,
            ladder.start_ascension,
            ladder.max_ascension,
            f"A{ladder.highest_cleared_ascension}" if ladder.highest_cleared_ascension is not None else "none",
        )
        if ladder.levels:
            _log_encounter_diagnostics(ladder.levels[-1].report)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(ladder.to_dict(), indent=2), encoding="utf-8")
            logger.info("Saved ascension ladder report to %s", args.output)
        return 0

    report = evaluate_policy(
        model,
        seeds=seeds,
        character=args.character,
        ascension=args.ascension,
        num_workers=args.num_workers,
        worker_id_offset=args.worker_id_offset,
        device=device,
        use_bf16=not args.no_bf16,
        backend=args.backend,
        greedy=greedy,
        temperature=1.0 if greedy else args.temperature,
    )

    logger.info(
        "Eval complete (%d eps, %s A%d, %.1fs): win_rate=%.1f%% [%.1f%%, %.1f%%] mean_floor=%.2f median=%.1f max=%d mean_reward=%.2f stalled=%d skipped_free=%d",
        report.num_episodes,
        report.character,
        report.ascension,
        report.elapsed_sec,
        100.0 * report.win_rate,
        100.0 * report.win_rate_ci_low,
        100.0 * report.win_rate_ci_high,
        report.mean_floor,
        report.median_floor,
        report.max_floor,
        report.mean_reward,
        report.stalled_episodes,
        report.free_rewards_skipped,
    )
    _log_encounter_diagnostics(report)

    if args.games_jsonl is not None:
        write_games_jsonl(report, args.games_jsonl)
        logger.info("Saved per-game results to %s", args.games_jsonl)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
        logger.info("Saved evaluation report to %s", args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
