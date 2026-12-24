"""Paired blind benchmark: six SpireNet per-role specialists (routed by seat) vs a co-op checkpoint.

Both policies play the autopilot's fixed evaluation panel (same evaluation-domain seeds, same random A10 lineups).

Usage (from the repository root, trainer stopped or paused):
    PYTHONPATH=python python -m sts2_rl.eval_coop_vs_specialists --party-mode 2p --games 200 --workers 48 \
        --coop-ckpt artifacts/runs/<run>/ckpt/latest.pt
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from .spirenet_common import DEFAULT_RUN_ROOT, V22_DIR
from .spirenet_coop_autopilot import EVAL_PANEL_SEED_OFFSET, run_blind_eval_4p_a10


def paired_summary(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """``a`` vs ``b`` on the games both finished: discordant pairs and an exact two-sided sign test."""
    wins = [{(d["seed"], d["lineup"]): d["result"] == "win" for d in s["details"]} for s in (a, b)]
    shared = wins[0].keys() & wins[1].keys()
    only_a = sum(wins[0][k] and not wins[1][k] for k in shared)
    only_b = sum(wins[1][k] and not wins[0][k] for k in shared)
    n = only_a + only_b
    tail = sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2**n
    return {
        "games": len(shared),
        "win_rate_a": round(sum(wins[0][k] for k in shared) / max(1, len(shared)), 4),
        "win_rate_b": round(sum(wins[1][k] for k in shared) / max(1, len(shared)), 4),
        "only_a_wins": only_a,
        "only_b_wins": only_b,
        "p_value": round(min(1.0, 2 * tail), 4),
    }


def win_rate_by_role(summary: dict[str, Any]) -> dict[str, dict[str, float]]:
    out: dict[str, list[bool]] = {}
    for d in summary["details"]:
        for role in set(str(d["lineup"]).split("+")):
            out.setdefault(role, []).append(d["result"] == "win")
    return {k: {"games": len(v), "win_rate": round(sum(v) / len(v), 4)} for k, v in sorted(out.items())}


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark six seat-routed SpireNet specialists against a co-op checkpoint.")
    ap.add_argument("--party-mode", choices=("mixed", "2p", "4p"), default="2p")
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--seed-offset", type=int, default=EVAL_PANEL_SEED_OFFSET)
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    ap.add_argument("--specialists-dir", type=Path, default=V22_DIR)
    ap.add_argument("--coop-ckpt", type=Path, required=True, help="Co-op checkpoint; also supplies the tokenizer config.")
    ap.add_argument("--specialists-only", action="store_true")
    ap.add_argument("--out", type=Path, default=DEFAULT_RUN_ROOT / "specialist_baseline_2p.json")
    args = ap.parse_args()

    common: dict[str, Any] = dict(
        checkpoint_path=args.coop_ckpt,
        games=args.games,
        workers=args.workers,
        seed_offset=args.seed_offset,
        party_mode=args.party_mode,
        eval_device=args.device,
    )
    result: dict[str, Any] = {"specialists": run_blind_eval_4p_a10(**common, specialists_dir=args.specialists_dir)}
    if not args.specialists_only:
        result["coop"] = run_blind_eval_4p_a10(**common)
    for summary in list(result.values()):
        summary["by_role"] = win_rate_by_role(summary)
    if "coop" in result:
        result["paired_specialists_vs_coop"] = paired_summary(result["specialists"], result["coop"])
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: {x: y for x, y in v.items() if x != "details"} for k, v in result.items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
