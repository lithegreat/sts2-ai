from __future__ import annotations

import json
from pathlib import Path

import pytest

from sts2_rl.canary_audit import (
    CanaryPolicyError,
    audit_names,
    audit_observation_surface,
    find_blocked_tokens,
    load_policy,
    tokenize_identifier,
)
from sts2_rl.features import FEATURE_COLUMNS

ROOT = Path(__file__).resolve().parents[2]
POLICY_PATH = ROOT / "schemas" / "canary_allowlist.json"
SCHEMA_PATH = ROOT / "schemas" / "observation_v2.json"


def test_production_observation_surface_has_zero_suspicious_names() -> None:
    policy = load_policy(POLICY_PATH)
    assert policy.allowed_paths == {}, "Production canary allowlist must stay empty"
    assert "seed" in policy.blocked_tokens and "rng" in policy.blocked_tokens

    report = audit_observation_surface(POLICY_PATH, SCHEMA_PATH, FEATURE_COLUMNS)
    assert report.findings == (), f"Suspicious visible names: {report.findings}"
    assert report.exemptions == (), "No production field may rely on an exemption"
    assert len(report.checked_names) > 300

    names = {name for _, name in report.checked_names}
    for expected in ("hp", "draw_pile", "visible_intent", "preview_damage", "hand"):
        assert expected in names


def test_positive_controls_are_detected() -> None:
    policy = load_policy(POLICY_PATH)
    planted = [
        ("planted:NextMoveId", "NextMoveId"),
        ("planted:RngState", "RngState"),
        ("planted:HiddenEventId", "HiddenEventId"),
        ("planted:DrawOrder", "DrawOrder"),
        ("planted:NextIntentKind", "NextIntentKind"),
        ("planted:FutureDropId", "FutureDropId"),
        ("planted:Guid", "Guid"),
        ("planted:SeedValue", "SeedValue"),
        ("planted:InstanceId", "InstanceId"),
        ("planted:AIState", "AIState"),
        ("planted:RandomRoll", "RandomRoll"),
    ]
    report = audit_names(planted, policy)
    flagged_paths = {finding.path for finding in report.findings}
    assert flagged_paths == {path for path, _ in planted}
    assert report.exemptions == ()

    assert find_blocked_tokens("NextMoveId", policy.blocked_tokens) == ("next_move",)
    assert find_blocked_tokens("AIState", policy.blocked_tokens) == ("ai_state",)
    assert set(find_blocked_tokens("RandomRoll", policy.blocked_tokens)) == {"random", "roll"}
    assert tokenize_identifier("NextIntentKind") == ("next", "intent", "kind")


def test_clean_names_do_not_trigger_false_positives() -> None:
    policy = load_policy(POLICY_PATH)
    clean = [
        ("clean:PreviewDamage", "PreviewDamage"),
        ("clean:VisibleIntent", "VisibleIntent"),
        ("clean:CounterAttack", "CounterAttack"),
        ("clean:ScrollCount", "ScrollCount"),
        ("clean:UpgradeLevel", "UpgradeLevel"),
    ]
    report = audit_names(clean, policy)
    assert report.findings == ()
    assert report.exemptions == ()


def test_explicit_allowlist_exemption_requires_reason(tmp_path: Path) -> None:
    policy_file = tmp_path / "policy.json"
    policy_file.write_text(
        json.dumps(
            {
                "blocked_tokens": ["seed"],
                "allowed": [
                    {"path": "external:seed_count", "reason": "managed outside observation protocol"}
                ],
            }
        ),
        encoding="utf-8",
    )
    policy = load_policy(policy_file)
    report = audit_names([("external:seed_count", "SeedCount")], policy)
    assert report.findings == ()
    assert report.exemptions == ("external:seed_count:seed",)

    bad_file = tmp_path / "bad_policy.json"
    bad_file.write_text(
        json.dumps(
            {
                "blocked_tokens": ["seed"],
                "allowed": [{"path": "external:seed_count", "reason": ""}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(CanaryPolicyError, match="reason"):
        load_policy(bad_file)
