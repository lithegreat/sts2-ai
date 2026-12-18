"""Versioned, Ordinal-sorted unified entity vocabulary (loaded from schemas/vocab_v1.json)."""

from __future__ import annotations

import json
from pathlib import Path

NONE_ID = 0
UNKNOWN_ID = 1


class VocabTable:
    """Immutable bidirectional mapping between canonical entity keys and u16 ids."""

    def __init__(self, version: int, source_sha256: str, entries: tuple[str, ...]) -> None:
        if len(entries) < 2 or entries[NONE_ID] != "NONE" or entries[UNKNOWN_ID] != "UNKNOWN":
            raise ValueError("vocab must reserve index 0=NONE and 1=UNKNOWN")
        if len(entries) > 0xFFFF:
            raise ValueError("vocab size exceeds u16 range")
        for idx in range(3, len(entries)):
            if entries[idx - 1] >= entries[idx]:
                raise ValueError(
                    f"vocab entries not strictly Ordinal-sorted at {idx}: "
                    f"{entries[idx - 1]!r} >= {entries[idx]!r}"
                )

        self.version = version
        self.source_assembly_sha256 = source_sha256
        self.entries = entries
        self._key_to_id: dict[str, int] = {key: idx for idx, key in enumerate(entries)}
        if len(self._key_to_id) != len(entries):
            raise ValueError("duplicate vocab entries detected")

    @property
    def vocab_size(self) -> int:
        return len(self.entries)

    def get_id(self, key: str | None) -> int:
        if not key or not key.strip():
            return NONE_ID
        return self._key_to_id.get(key, UNKNOWN_ID)

    def get_model_id(self, category: str, entry: str) -> int:
        if not category or not entry:
            return NONE_ID
        return self.get_id(f"{category}.{entry}")

    def get_key(self, entity_id: int) -> str:
        if 0 <= entity_id < len(self.entries):
            return self.entries[entity_id]
        return self.entries[UNKNOWN_ID]

    def __contains__(self, key: str) -> bool:
        return key in self._key_to_id

    @classmethod
    def load(cls, path: str | Path | None = None) -> "VocabTable":
        if path is None:
            path = Path(__file__).resolve().parents[2] / "schemas" / "vocab_v1.json"
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        entries = tuple(raw["entries"])
        return cls(
            version=int(raw["vocab_version"]),
            source_sha256=str(raw.get("source_assembly_sha256", "")),
            entries=entries,
        )
