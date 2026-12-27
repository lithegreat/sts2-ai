"""Co-op models handed from training to the mod.

``sts2_rl.coop_gate`` writes the release manifest; packaging and release scripts only read it.
Without one they ship the pinned universal checkpoint.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from . import REPO_ROOT

# Third-party universal co-op checkpoint, pinned with its blind eval.
UNIVERSAL_MANIFEST = REPO_ROOT / "schemas" / "spirenet" / "universal_release.json"
RELEASE_MANIFEST_NAME = "coop_release.json"
SLOTS = ("coop", "coop_2p")
REFRESH_HINT = "run `python -m sts2_rl.coop_gate` again"


def file_sha256(path: str | Path) -> str:
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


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
        digest = file_sha256(path)
        if digest != sha256:
            raise ValueError(f"{path}: sha256 {digest} does not match {manifest.name} ({sha256})")
    return checkpoint, record


def load_release(path: Path, weights_dir: Path, manifest: Path = UNIVERSAL_MANIFEST) -> dict[str, Any]:
    """The models to ship: ``{"coop": entry | None, "coop_2p": entry | None, "notes": [...]}``.

    A manifest that no longer matches its checkpoints or the universal pin is an error.
    """
    if not path.is_file():
        checkpoint, record = pinned_universal(weights_dir, manifest)
        note = f"no training release manifest at {path}, shipping the pinned universal weights; {REFRESH_HINT}"
        entry = {**record, "checkpoint": str(checkpoint), "sha256": file_sha256(checkpoint)}
        return {"coop": entry, "coop_2p": None, "notes": [note]}
    release = json.loads(path.read_text(encoding="utf-8"))
    pin = json.loads(manifest.read_text(encoding="utf-8"))["sha256"]
    if release.get("universal_sha256") != pin:
        raise ValueError(f"{path} was selected against another {manifest.name}; {REFRESH_HINT}")
    for slot in SLOTS:
        entry = release.get(slot)
        if not entry:
            continue
        checkpoint = Path(entry["checkpoint"])
        if not checkpoint.is_file() or file_sha256(checkpoint) != entry["sha256"]:
            raise ValueError(f"{path}: {checkpoint} is missing or has changed; {REFRESH_HINT}")
    return release
