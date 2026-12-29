"""Co-op models the mod ships, read from the local model store of the training repository.

The training repository (``lithegreat/sts2-ai-research``) writes one directory per model into its
``models/`` folder, each with a ``card.json``. ``schemas/spirenet/coop_models.lock.json`` pins which of
them are shipped; only ``scripts/release.py`` changes it.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from . import DEFAULT_LOC_JSON, REPO_ROOT

LOCK_FILE = REPO_ROOT / "schemas" / "spirenet" / "coop_models.lock.json"
SLOTS = ("coop", "coop_2p")
CARD = "card.json"
CARD_FORMAT = 1


def file_sha256(path: str | Path) -> str:
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_card(store: Path, name: str) -> dict[str, Any]:
    path = store / name / CARD
    if not path.is_file():
        raise FileNotFoundError(f"Model '{name}' is not in the model store {store} (set STS2_MODEL_STORE?)")
    card = json.loads(path.read_text(encoding="utf-8"))
    if card.get("format") != CARD_FORMAT or card.get("name") != name or card.get("slot") not in SLOTS:
        raise ValueError(f"{path}: not a format {CARD_FORMAT} model card for '{name}'")
    return card


def _entry(card: dict[str, Any]) -> dict[str, Any]:
    entry = {"name": card["name"], "sha256": card["checkpoint"]["sha256"], "eval": card["eval"]}
    if head := card.get("outcome_head"):
        entry["outcome_head_sha256"] = head["sha256"]
    return entry


def select_models(store: Path, lock: dict[str, Any], names: list[str] | None = None) -> dict[str, Any]:
    """The lock a release would write: the newest model per slot, or ``lock`` with the named models put in.

    A 2P model is left out when the co-op model scores at least as high in 2P.
    """
    if names:
        cards = [read_card(store, name) for name in names]
    else:
        stored = [read_card(store, path.parent.name) for path in store.glob(f"*/{CARD}")
                  if not path.parent.name.startswith(".")]
        if not stored:
            raise FileNotFoundError(f"No models in the model store {store} (set STS2_MODEL_STORE?)")
        cards = sorted(stored, key=lambda card: card["created"])
    selected = {slot: lock.get(slot) for slot in SLOTS}
    for card in cards:
        selected[card["slot"]] = _entry(card)
    for slot, entry in selected.items():
        if not entry or entry == lock.get(slot):
            continue
        if read_card(store, entry["name"]).get("localization_sha256") != file_sha256(DEFAULT_LOC_JSON):
            raise ValueError(
                f"{entry['name']} was trained with other localisation tables than third_party/sts2-ai-core has; "
                "align the sts2-ai-core commits of the two repositories"
            )
    coop, pair = selected["coop"], selected["coop_2p"]
    fallback = ((coop or {}).get("eval", {}).get("by_party") or {}).get("2p")
    if pair and fallback and fallback["win_rate"] >= pair["eval"]["win_rate"]:
        selected["coop_2p"] = None
    return selected


def locked_models(store: Path, lock: dict[str, Any]) -> dict[str, Any]:
    """Files of the locked models: ``{slot: {"checkpoint", "outcome_head", ...lock entry} | None}``.

    Anything missing or altered is an error, so packaging cannot silently ship other weights.
    """
    models: dict[str, Any] = {}
    for slot in SLOTS:
        entry = lock.get(slot)
        models[slot] = None
        if not entry:
            continue
        card = read_card(store, entry["name"])
        files = {"checkpoint": (card["checkpoint"]["file"], entry["sha256"])}
        if "outcome_head_sha256" in entry:
            files["outcome_head"] = (card["outcome_head"]["file"], entry["outcome_head_sha256"])
        resolved: dict[str, Any] = {**entry, "outcome_head": None}
        for key, (file, sha256) in files.items():
            path = store / entry["name"] / file
            if not path.is_file() or file_sha256(path) != sha256:
                raise ValueError(f"{path} is missing or does not match {LOCK_FILE.name}")
            resolved[key] = path
        models[slot] = resolved
    if not models["coop"]:
        raise ValueError(f"{LOCK_FILE.name} locks no co-op model")
    return models
