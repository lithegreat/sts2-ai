"""Pick the co-op checkpoints worth shipping, ranked by their recorded blind-eval results.

Used by ``scripts/package_player_mod.ps1`` and ``scripts/check_spirenet_and_release.ps1``; prints JSON.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Callable

# Slot -> (run directories, best checkpoint file name)
SLOTS: dict[str, tuple[tuple[str, ...], str]] = {
    "coop": (("spirenet_coop_a10_all6",), "best_coop_4p_a10.pt"),
    "coop_2p": (("spirenet_coop_2p_v22_a10_all6", "spirenet_coop_2p_a10_all6"), "best_coop_2p_a10.pt"),
}


def _checkpoint_updates(checkpoint: Path) -> int:
    import torch

    meta = torch.load(checkpoint, map_location="cpu", weights_only=True)
    return int(meta.get("counters", {}).get("updates", -1))


def checkpoint_eval(checkpoint: Path, read_updates: Callable[[Path], int] = _checkpoint_updates) -> dict[str, Any] | None:
    """Blind-eval record of exactly this checkpoint: its sidecar, else the matching ``autopilot_eval.jsonl`` row."""
    updates = read_updates(checkpoint)
    sidecar = checkpoint.with_suffix(".eval.json")
    if sidecar.is_file():
        record = json.loads(sidecar.read_text(encoding="utf-8"))
        if int(record.get("updates", -2)) == updates:
            return record
    log = checkpoint.parent.parent / "autopilot_eval.jsonl"
    found = None
    if log.is_file():
        for line in log.read_text(encoding="utf-8", errors="ignore").splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if int(record.get("updates", -2)) == updates:
                found = record
    return found


def _wilson_lower(wins: int, games: int, z: float = 1.96) -> float:
    p = wins / games
    spread = z * math.sqrt(p * (1 - p) / games + z * z / (4 * games * games))
    return (p + z * z / (2 * games) - spread) / (1 + z * z / games)


def select_coop_models(
    run_root: Path, read_updates: Callable[[Path], int] = _checkpoint_updates
) -> dict[str, Any]:
    """Best evaluated checkpoint per slot; unevaluated checkpoints are never shipped.

    Candidates are ranked by the 95% Wilson lower bound of their win rate, so a lucky short
    panel cannot outrank a long one. The 2P model is dropped only when the universal model it
    would replace has a measured 2P win rate at least as high.
    """
    selected: dict[str, Any] = {}
    notes: list[str] = []
    records: dict[str, dict[str, Any]] = {}
    for slot, (runs, file_name) in SLOTS.items():
        candidates: list[tuple[float, float, Path, dict[str, Any]]] = []
        for run in runs:
            checkpoint = run_root / run / "ckpt" / file_name
            if not checkpoint.is_file():
                continue
            record = checkpoint_eval(checkpoint, read_updates)
            if record is None or not record.get("games"):
                notes.append(f"{slot}: {checkpoint} has no blind-eval record, skipped")
                continue
            score = _wilson_lower(int(record.get("wins", 0)), int(record["games"]))
            candidates.append((score, float(record.get("mean_floor", 0.0)), checkpoint, record))
        if not candidates:
            selected[slot] = None
            continue
        _, mean_floor, checkpoint, record = max(candidates, key=lambda c: (c[0], c[1]))
        records[slot] = record
        selected[slot] = {
            "checkpoint": str(checkpoint),
            "win_rate": float(record["win_rate"]),
            "wins": int(record.get("wins", 0)),
            "games": int(record["games"]),
            "mean_floor": mean_floor,
            "updates": int(record.get("updates", 0)),
        }

    fallback_2p = (records.get("coop", {}).get("by_party") or {}).get("2p")
    if selected.get("coop_2p") and fallback_2p and fallback_2p["win_rate"] >= selected["coop_2p"]["win_rate"]:
        notes.append(
            f"coop_2p: universal co-op model already scores {fallback_2p['win_rate']:.1%} in 2P "
            f"(2P model {selected['coop_2p']['win_rate']:.1%}), 2P model not shipped"
        )
        selected["coop_2p"] = None
    selected["notes"] = notes
    return selected


def main() -> int:
    ap = argparse.ArgumentParser(description="Select co-op checkpoints to package, as JSON.")
    ap.add_argument("--run-root", type=Path, required=True)
    args = ap.parse_args()
    print(json.dumps(select_coop_models(args.run_root)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
