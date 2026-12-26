"""Pick the co-op checkpoints worth shipping, ranked by their recorded blind-eval results.

Used by ``scripts/package_player_mod.py`` and ``scripts/check_spirenet_and_release.py``; prints JSON.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable

# Third-party universal co-op checkpoint that competes for the "coop" slot, pinned with its blind eval.
UNIVERSAL_MANIFEST = Path(__file__).resolve().parents[2] / "schemas" / "spirenet" / "universal_release.json"

# Slot -> (run directories, best checkpoint file name)
SLOTS: dict[str, tuple[tuple[str, ...], str]] = {
    "coop": (("spirenet_coop_universal_a10_all6", "spirenet_coop_a10_all6"), "best_coop_4p_a10.pt"),
    "coop_2p": (
        ("spirenet_coop_2p_universal_a10_all6", "spirenet_coop_2p_v22_a10_all6", "spirenet_coop_2p_a10_all6"),
        "best_coop_2p_a10.pt",
    ),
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


def pinned_universal(weights_dir: Path, manifest: Path = UNIVERSAL_MANIFEST) -> tuple[Path, dict[str, Any]]:
    """The pinned universal checkpoint and its eval record. A missing or altered file is an error,
    so that packaging cannot silently fall back to weaker models. When the manifest pins a refitted
    outcome head (a file next to it), the record carries its path as ``outcome_head``."""
    pinned = json.loads(manifest.read_text(encoding="utf-8"))
    checkpoint = weights_dir / pinned["file"]
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"Missing pinned universal co-op weights {checkpoint}: "
            "run `git submodule update --init third_party/spirenet-universal`"
        )
    record = dict(pinned["eval"])
    files = [(checkpoint, pinned["sha256"])]
    if head := pinned.get("outcome_head"):
        record["outcome_head"] = str(manifest.parent / head["file"])
        files.append((manifest.parent / head["file"], head["sha256"]))
    for path, sha256 in files:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != sha256:
            raise ValueError(f"{path}: sha256 {digest} does not match {manifest.name} ({sha256})")
    return checkpoint, record


def select_coop_models(
    run_root: Path,
    read_updates: Callable[[Path], int] = _checkpoint_updates,
    weights_dir: Path | None = None,
    manifest: Path = UNIVERSAL_MANIFEST,
) -> dict[str, Any]:
    """Best evaluated checkpoint per slot; unevaluated checkpoints are never shipped.

    With ``weights_dir``, the pinned universal checkpoint is also a candidate for "coop".

    Candidates are ranked by the 95% Wilson lower bound of their win rate, so a lucky short
    panel cannot outrank a long one. The 2P model is dropped only when the universal model it
    would replace has a measured 2P win rate at least as high.
    """
    selected: dict[str, Any] = {}
    notes: list[str] = []
    records: dict[str, dict[str, Any]] = {}
    for slot, (runs, file_name) in SLOTS.items():
        found: list[tuple[Path, dict[str, Any]]] = []
        for run in runs:
            checkpoint = run_root / run / "ckpt" / file_name
            if not checkpoint.is_file():
                continue
            record = checkpoint_eval(checkpoint, read_updates)
            if record is None or not record.get("games"):
                notes.append(f"{slot}: {checkpoint} has no blind-eval record, skipped")
                continue
            found.append((checkpoint, record))
        if slot == "coop" and weights_dir is not None:
            found.append(pinned_universal(weights_dir, manifest))
        candidates: list[tuple[float, float, Path, dict[str, Any]]] = []
        for checkpoint, record in found:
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
        if "outcome_head" in record:
            selected[slot]["outcome_head"] = record["outcome_head"]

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
    ap.add_argument("--weights-dir", type=Path, help="Folder holding the pinned universal checkpoint.")
    args = ap.parse_args()
    try:
        result = select_coop_models(args.run_root, weights_dir=args.weights_dir)
    except (FileNotFoundError, ValueError) as exc:
        result = {"error": str(exc)}
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
