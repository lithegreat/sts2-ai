"""CLI entry point for held-out policy evaluation, paired comparison, and ascension ladder."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

import torch

from ..model import EntityTokenTransformer, ModelConfig
from ..ppo import check_vram_budget, load_checkpoint
from ..seeds import blind_panel_seeds, dev_panel_seeds, evaluation_seeds
from .runner import evaluate_ascension_ladder, evaluate_policy
from .stats import EvalReport, compare_eval_jsonl, write_games_jsonl

logger = logging.getLogger(__name__)


def _log_encounter_diagnostics(report: EvalReport, top_k: int = 10) -> None:
    if not report.encounter_breakdown:
        return
    logger.info("Top-%d problem encounters (by deaths & HP loss):", min(top_k, len(report.encounter_breakdown)))
    for row in report.encounter_breakdown[:top_k]:
        logger.info(
            "  %-34s seen=%2d deaths=%2d (%.0f%%) avg_hp_loss=%.1f (%.1f%%, excess=%+.1f%%) max=%d steps=%.1f",
            row.encounter_key, row.encounters_seen, row.deaths, 100.0 * row.death_rate,
            row.mean_hp_loss, 100.0 * row.mean_hp_loss_ratio, 100.0 * row.excess_hp_loss_ratio,
            row.max_hp_loss, row.mean_steps,
        )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate a trained STS2 RL checkpoint on held-out seeds.")
    p.add_argument("--checkpoint", type=Path, default=None, help="Path to checkpoint .pt file.")
    p.add_argument("--compare", type=Path, nargs=2, metavar=("GAMES_A", "GAMES_B"), default=None, help="Compare two games.jsonl files on paired seeds.")
    p.add_argument("--use-raw-model", action="store_true", help="Evaluate raw weights instead of EMA.")
    p.add_argument("--character", type=str, default="IRONCLAD")
    p.add_argument("--ascension", type=int, default=10)
    p.add_argument("--backend", choices=("godot", "headless-host"), default="godot")
    p.add_argument("--panel", choices=("custom", "dev", "blind"), default="custom")
    p.add_argument("--ascension-ladder", action="store_true", help="Run A0->A20 auto-ascension ladder.")
    p.add_argument("--ascension-start", type=int, default=0)
    p.add_argument("--ascension-max", type=int, default=20)
    p.add_argument("--ladder-threshold", type=float, default=0.5)
    p.add_argument("--ladder-sweep-all", action="store_true")
    p.add_argument("--num-episodes", type=int, default=16)
    p.add_argument("--seed-start", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--worker-id-offset", type=int, default=1000)
    p.add_argument("--temperature", type=float, default=0.0, help="0.0 = greedy argmax.")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--games-jsonl", type=Path, default=None)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    args = build_arg_parser().parse_args(argv)
    if args.compare is not None:
        print(json.dumps(asdict(compare_eval_jsonl(args.compare[0], args.compare[1])), indent=2))
        return 0
    if args.checkpoint is None:
        raise ValueError("--checkpoint is required unless --compare is used")

    device = torch.device(args.device)
    check_vram_budget(device, max_fraction=0.75, enforce=True)

    ckpt = load_checkpoint(args.checkpoint, map_location="cpu")
    raw_cfg = dict(ckpt["model_config"])
    raw_cfg.setdefault("value_bins", 1)
    raw_cfg.setdefault("value_symlog", False)
    for k in ("use_film", "use_owner_pooling", "use_additive_pointer", "use_static_prior", "use_deck_relic_mech"):
        raw_cfg.setdefault(k, False)
    model = EntityTokenTransformer(ModelConfig(**raw_cfg)).to(device)
    model.load_state_dict(ckpt["model_state"] if args.use_raw_model or ckpt.get("ema_state") is None else ckpt["ema_state"])
    model.eval()

    seeds = (
        dev_panel_seeds(count=args.num_episodes) if args.panel == "dev"
        else blind_panel_seeds(count=args.num_episodes) if args.panel == "blind"
        else evaluation_seeds(count=args.num_episodes, start=args.seed_start)
    )
    greedy = args.temperature <= 0.0

    if args.ascension_ladder:
        ladder = evaluate_ascension_ladder(
            model, seeds=seeds, character=args.character, start_ascension=args.ascension_start,
            max_ascension=args.ascension_max, advance_threshold=args.ladder_threshold,
            sweep_all=args.ladder_sweep_all, num_workers=args.num_workers, worker_id_offset=args.worker_id_offset,
            device=device, use_bf16=not args.no_bf16, backend=args.backend, greedy=greedy,
            temperature=1.0 if greedy else args.temperature,
        )
        logger.info(
            "Ascension ladder complete (%s, A%d..A%d): highest_cleared=%s",
            ladder.character, ladder.start_ascension, ladder.max_ascension,
            f"A{ladder.highest_cleared_ascension}" if ladder.highest_cleared_ascension is not None else "none",
        )
        if ladder.levels:
            _log_encounter_diagnostics(ladder.levels[-1].report)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(ladder.to_dict(), indent=2), encoding="utf-8")
        return 0

    report = evaluate_policy(
        model, seeds=seeds, character=args.character, ascension=args.ascension,
        num_workers=args.num_workers, worker_id_offset=args.worker_id_offset,
        device=device, use_bf16=not args.no_bf16, backend=args.backend,
        greedy=greedy, temperature=1.0 if greedy else args.temperature,
    )
    logger.info(
        "Eval complete (%d eps, %s A%d, %.1fs): win_rate=%.1f%% [%.1f%%, %.1f%%] mean_floor=%.2f median=%.1f max=%d mean_reward=%.2f stalled=%d skipped_free=%d",
        report.num_episodes, report.character, report.ascension, report.elapsed_sec,
        100.0 * report.win_rate, 100.0 * report.win_rate_ci_low, 100.0 * report.win_rate_ci_high,
        report.mean_floor, report.median_floor, report.max_floor, report.mean_reward,
        report.stalled_episodes, report.free_rewards_skipped,
    )
    _log_encounter_diagnostics(report)
    if args.games_jsonl is not None:
        write_games_jsonl(report, args.games_jsonl)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    return 0
