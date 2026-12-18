"""Canary field audit: reject suspicious hidden-state names in the visible surface.

The blocked-token list lives in ``schemas/canary_allowlist.json``. The allowlist is
empty by default; any exemption must carry an explicit path and reason.
"""

from __future__ import annotations

import dataclasses
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

_CAMEL_ACRONYM = re.compile(r"([A-Z]+)([A-Z][a-z])")
_CAMEL_WORD = re.compile(r"([a-z0-9])([A-Z])")
_NON_ALNUM = re.compile(r"[^a-z0-9]+")


class CanaryPolicyError(ValueError):
    """Raised for an invalid canary policy or allowlist entry."""


@dataclass(frozen=True)
class CanaryPolicy:
    blocked_tokens: tuple[str, ...]
    allowed_paths: Mapping[str, str]


@dataclass(frozen=True)
class CanaryFinding:
    path: str
    name: str
    token: str


@dataclass(frozen=True)
class CanaryReport:
    findings: tuple[CanaryFinding, ...]
    exemptions: tuple[str, ...]
    checked_names: tuple[tuple[str, str], ...]


def load_policy(path: str | Path) -> CanaryPolicy:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    blocked = []
    for token in raw.get("blocked_tokens", []):
        if not isinstance(token, str) or not token.strip():
            raise CanaryPolicyError("canary policy contains an empty blocked token")
        blocked.append(token.lower())
    allowed: dict[str, str] = {}
    for entry in raw.get("allowed", []):
        if not isinstance(entry, dict):
            raise CanaryPolicyError("canary allowlist entries must be objects")
        entry_path = entry.get("path")
        reason = entry.get("reason")
        if not isinstance(entry_path, str) or not entry_path.strip():
            raise CanaryPolicyError("canary allowlist entry needs a path")
        if not isinstance(reason, str) or not reason.strip():
            raise CanaryPolicyError("canary allowlist entry needs a reason")
        allowed[entry_path] = reason
    return CanaryPolicy(blocked_tokens=tuple(blocked), allowed_paths=allowed)


def tokenize_identifier(identifier: str) -> tuple[str, ...]:
    first = _CAMEL_ACRONYM.sub(r"\1_\2", identifier)
    second = _CAMEL_WORD.sub(r"\1_\2", first)
    return tuple(part for part in _NON_ALNUM.split(second.lower()) if part)


def find_blocked_tokens(identifier: str, blocked_tokens: Iterable[str]) -> tuple[str, ...]:
    tokens = tokenize_identifier(identifier)
    token_set = set(tokens)
    normalized = "_".join(tokens)
    hits = []
    for blocked in sorted(set(blocked_tokens)):
        if "_" in blocked:
            if blocked in normalized:
                hits.append(blocked)
        elif blocked in token_set:
            hits.append(blocked)
    return tuple(hits)


def audit_names(
    names: Iterable[tuple[str, str]],
    policy: CanaryPolicy,
) -> CanaryReport:
    checked: list[tuple[str, str]] = []
    findings: list[CanaryFinding] = []
    exemptions: list[str] = []
    for path, name in sorted(names, key=lambda item: item[0]):
        checked.append((path, name))
        for token in find_blocked_tokens(name, policy.blocked_tokens):
            if path in policy.allowed_paths:
                exemptions.append(f"{path}:{token}")
            else:
                findings.append(CanaryFinding(path=path, name=name, token=token))
    return CanaryReport(
        findings=tuple(findings),
        exemptions=tuple(exemptions),
        checked_names=tuple(checked),
    )


def collect_schema_names(schema_path: str | Path) -> tuple[tuple[str, str], ...]:
    schema = json.loads(Path(schema_path).read_text(encoding="utf-8"))
    names: list[tuple[str, str]] = []

    for key in schema.get("limits", {}):
        names.append((f"schema:limits.{key}", key))

    for layout_name, fields in schema.get("token_layouts", {}).items():
        names.append((f"schema:token_layout.{layout_name}", layout_name))
        for field_def in fields:
            field_name = field_def["name"]
            names.append((f"schema:token_layout.{layout_name}.{field_name}", field_name))

    for section in schema.get("sections", []):
        section_name = section["name"]
        for field_def in section["fields"]:
            field_name = field_def["name"]
            names.append((f"schema:section.{section_name}.{field_name}", field_name))

    for enum_name, members in schema.get("enums", {}).items():
        names.append((f"schema:enum.{enum_name}", enum_name))
        for member_name in members:
            names.append((f"schema:enum.{enum_name}.{member_name}", member_name))

    return tuple(names)


def collect_python_surface_names(feature_columns: Iterable[str]) -> tuple[tuple[str, str], ...]:
    # Imported lazily to avoid a module cycle while features/observation import policy helpers.
    from . import observation as obs_mod

    names: list[tuple[str, str]] = []
    dataclass_types = (
        obs_mod.SummaryState,
        obs_mod.PlayerState,
        obs_mod.CombatView,
        obs_mod.MapState,
        obs_mod.ChoiceState,
        obs_mod.PotionToken,
        obs_mod.OrbToken,
        obs_mod.PowerToken,
        obs_mod.RelicToken,
        obs_mod.CardToken,
        obs_mod.DrawPileEntry,
        obs_mod.VisibleIntent,
        obs_mod.AllyToken,
        obs_mod.EnemyToken,
        obs_mod.MapNodeToken,
        obs_mod.MapEdge,
        obs_mod.OptionToken,
        obs_mod.ObservationSnapshot,
    )
    for cls in dataclass_types:
        names.append((f"python:dataclass.{cls.__name__}", cls.__name__))
        for field_def in dataclasses.fields(cls):
            names.append((f"python:field.{cls.__name__}.{field_def.name}", field_def.name))

    for enum_type in (
        obs_mod.ScreenKind,
        obs_mod.RunOutcome,
        obs_mod.CardCostKind,
        obs_mod.CardTargetKind,
        obs_mod.VisibleIntentKind,
        obs_mod.MapNodeKind,
        obs_mod.OptionKind,
    ):
        names.append((f"python:enum.{enum_type.__name__}", enum_type.__name__))
        for member in enum_type:
            names.append((f"python:enum.{enum_type.__name__}.{member.name}", member.name))

    for index, column in enumerate(feature_columns):
        names.append((f"python:feature_column.{index}", column))

    return tuple(names)


def audit_observation_surface(
    policy_path: str | Path,
    schema_path: str | Path,
    feature_columns: Iterable[str],
) -> CanaryReport:
    policy = load_policy(policy_path)
    names = list(collect_schema_names(schema_path))
    names.extend(collect_python_surface_names(feature_columns))
    return audit_names(names, policy)


__all__ = [
    "CanaryFinding",
    "CanaryPolicy",
    "CanaryPolicyError",
    "CanaryReport",
    "audit_names",
    "audit_observation_surface",
    "collect_python_surface_names",
    "collect_schema_names",
    "find_blocked_tokens",
    "load_policy",
    "tokenize_identifier",
]
