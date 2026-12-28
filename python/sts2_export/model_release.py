"""Co-op models handed from training to the mod.

``sts2_rl.coop_gate`` writes the release manifest; packaging and release scripts only read it.
Without one they ship the pinned universal checkpoint. Releases archive what they ship.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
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


def archive_release(
    release: dict[str, Any], archive_root: Path, tag: str, manifest: Path = UNIVERSAL_MANIFEST
) -> Path:
    """Copy the models about to ship out of the run folders, where training overwrites them.

    Returns ``releases/<tag>.json``, a release manifest pointing at the copies so that exactly they
    get packaged. The pinned universal weights are already versioned and stay where they are.
    """
    pin = json.loads(manifest.read_text(encoding="utf-8"))["sha256"]
    archived: dict[str, Any] = {**release, "universal_sha256": pin}
    for slot in SLOTS:
        entry = release.get(slot)
        if not entry or entry["sha256"] == pin:
            continue
        source = Path(entry["checkpoint"])
        folder = archive_root / f"{slot}-u{entry.get('updates', 0)}-{entry['sha256'][:12]}"
        folder.mkdir(parents=True, exist_ok=True)
        copy = folder / source.name
        if not copy.is_file():
            tmp = copy.with_name(copy.name + ".tmp")
            shutil.copyfile(source, tmp)
            if file_sha256(tmp) != entry["sha256"]:
                tmp.unlink()
                raise ValueError(f"{source} changed while it was being archived; {REFRESH_HINT}")
            _archive_training_config(source, folder)
            os.replace(tmp, copy)
        archived[slot] = {**entry, "checkpoint": str(copy)}
        if head := entry.get("outcome_head"):
            head_copy = folder / Path(head).name
            shutil.copyfile(head, head_copy)
            archived[slot]["outcome_head"] = str(head_copy)
    out = archive_root / "releases" / f"{tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(archived, indent=2) + "\n", encoding="utf-8")
    return out


def _archive_training_config(checkpoint: Path, folder: Path) -> None:
    """The run's config history, plus the snapshot that was in effect when the checkpoint was saved."""
    run_dir = checkpoint.parent.parent
    history = run_dir / "config_history.jsonl"
    if not history.is_file():
        return
    shutil.copyfile(history, folder / history.name)
    saved_at = checkpoint.stat().st_mtime
    prepared: dict[str, Any] = {}
    for line in history.read_text(encoding="utf-8", errors="ignore").splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if record.get("event") == "config_prepared" and record.get("t", 0) <= saved_at:
            prepared = record
    for name, saved_as in (
        (f"configs/{prepared.get('config_hash')}.json", "config.json"),
        (prepared.get("git_diff"), "uncommitted.patch"),
    ):
        if name and (run_dir / name).is_file():
            shutil.copyfile(run_dir / name, folder / saved_as)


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
