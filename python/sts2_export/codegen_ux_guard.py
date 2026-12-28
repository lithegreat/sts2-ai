"""Generate C# ``UxGuardTables.g.cs`` directly from ``third_party/sts2-ai-core/third_party/spire-advisor/server/ux_guard.py``.

Keeps pure-.NET 9 UXGuard constant tables (potion discard rules, event option keys,
reward relic ordering sets, unsafe event options) strictly in sync with upstream
SpireAdvisor without hand-copying string sets.

Usage:
    python -m sts2_export.codegen_ux_guard          # regenerate third_party/sts2-ai-core/src/Sts2Rl.Inference/UxGuardTables.g.cs
    python -m sts2_export.codegen_ux_guard --check  # fail if generated output differs
"""
from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CORE_ROOT = REPO_ROOT / "third_party" / "sts2-ai-core"
DEFAULT_SOURCE = CORE_ROOT / "third_party" / "spire-advisor" / "server" / "ux_guard.py"
DEFAULT_OUTPUT = CORE_ROOT / "src" / "Sts2Rl.Inference" / "UxGuardTables.g.cs"

# (upstream python constant name, C# property name, StringComparer name)
EXPORTED_SETS: tuple[tuple[str, str, str], ...] = (
    ("NO_POTION_PROCURE_RELICS", "NoPotionProcureRelics", "StringComparer.OrdinalIgnoreCase"),
    ("POTION_DISCARD_EXEMPT_COMBAT_RELICS", "ExemptCombatRelics", "StringComparer.OrdinalIgnoreCase"),
    ("POTION_DISCARD_EXEMPT_NON_COMBAT_RELICS", "ExemptNonCombatRelics", "StringComparer.OrdinalIgnoreCase"),
    ("POTION_DISCARD_EXEMPT_NON_COMBAT_FULL_RELICS", "ExemptNonCombatFullRelics", "StringComparer.OrdinalIgnoreCase"),
    ("POST_VICTORY_EVENTS", "PostVictoryEvents", "StringComparer.OrdinalIgnoreCase"),
    ("EVENT_POTION_OPTION_KEYS", "EventPotionOptionKeys", "StringComparer.Ordinal"),
    ("POTION_GRANTING_RELICS", "PotionGrantingRelics", "StringComparer.OrdinalIgnoreCase"),
    ("REWARD_RELIC_BEFORE_CARD_RELICS", "RewardRelicBeforeCardRelics", "StringComparer.OrdinalIgnoreCase"),
    ("REWARD_RELIC_BEFORE_GOLD_RELICS", "RewardRelicBeforeGoldRelics", "StringComparer.OrdinalIgnoreCase"),
    ("GOLD_BLOCKING_RELICS", "GoldBlockingRelics", "StringComparer.OrdinalIgnoreCase"),
    ("CARD_REWARD_MUTATING_RELICS", "CardRewardMutatingRelics", "StringComparer.OrdinalIgnoreCase"),
    ("UNSAFE_EVENT_OPTION_KEYS", "UnsafeEventOptionKeys", "StringComparer.Ordinal"),
    ("UNSAFE_ENEMY_POWERS", "UnsafeEnemyPowers", "StringComparer.OrdinalIgnoreCase"),
    ("UNSAFE_PLAYER_POWERS", "UnsafePlayerPowers", "StringComparer.OrdinalIgnoreCase"),
    ("END_TURN_DAMAGE_CARDS", "EndTurnDamageCards", "StringComparer.OrdinalIgnoreCase"),
    ("META_OR_HEAL_CARDS", "MetaOrHealCards", "StringComparer.OrdinalIgnoreCase"),
    ("COUNTER_OR_HEAL_RELICS", "CounterOrHealRelics", "StringComparer.OrdinalIgnoreCase"),
    ("DISCARD_BENEFIT_RELICS", "DiscardBenefitRelics", "StringComparer.OrdinalIgnoreCase"),
    ("DISCARD_BENEFIT_CARDS", "DiscardBenefitCards", "StringComparer.OrdinalIgnoreCase"),
)


def _extract_string_set(node: ast.AST, name: str) -> list[str]:
    """Evaluate a top-level ``frozenset({...})`` or ``frozenset()`` AST expression safely."""
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("frozenset", "set"):
        if not node.args:
            return []
        if len(node.args) == 1:
            arg = node.args[0]
            if isinstance(arg, (ast.Set, ast.List, ast.Tuple)):
                items: list[str] = []
                for elt in arg.elts:
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                        items.append(elt.value)
                    else:
                        raise ValueError(f"Non-string element in {name}: {ast.dump(elt)}")
                return sorted(set(items))
    raise ValueError(f"Unsupported constant initializer for {name}: {ast.dump(node)}")


def parse_ux_guard_sets(source_path: Path) -> dict[str, list[str]]:
    """Extract all ``EXPORTED_SETS`` string collections from upstream ``ux_guard.py`` via AST."""
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    wanted = {py_name for py_name, _, _ in EXPORTED_SETS}
    found: dict[str, list[str]] = {}

    for stmt in tree.body:
        target_name: str | None = None
        value_node: ast.AST | None = None
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            target_name = stmt.targets[0].id
            value_node = stmt.value
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
            target_name = stmt.target.id
            value_node = stmt.value

        if target_name in wanted and value_node is not None:
            found[target_name] = _extract_string_set(value_node, target_name)

    missing = sorted(wanted - found.keys())
    if missing:
        raise KeyError(f"Missing expected constants in {source_path}: {', '.join(missing)}")
    return found


def _cs_string_literal(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def generate_cs(source_path: Path) -> str:
    """Render deterministic C# ``UxGuardTables`` source from upstream ``ux_guard.py``."""
    sets = parse_ux_guard_sets(source_path)
    lines: list[str] = [
        "// <auto-generated>",
        "// Generated from third_party/spire-advisor/server/ux_guard.py by python -m sts2_export.codegen_ux_guard.",
        "// Do not edit manually; re-run the generator after updating the third_party/spire-advisor submodule.",
        "// </auto-generated>",
        "",
        "using System;",
        "using System.Collections.Generic;",
        "",
        "namespace Sts2Rl.Inference;",
        "",
        "/// <summary>",
        "/// Upstream-synced SpireAdvisor UXGuard constant tables (pure managed .NET 9).",
        "/// </summary>",
        "public static class UxGuardTables",
        "{",
    ]

    for idx, (py_name, cs_name, comparer) in enumerate(EXPORTED_SETS):
        items = sets[py_name]
        if idx > 0:
            lines.append("")
        lines.append(f"    // Synced from ux_guard.py::{py_name}")
        if not items:
            lines.append(f"    public static readonly HashSet<string> {cs_name} = new({comparer});")
        else:
            lines.append(f"    public static readonly HashSet<string> {cs_name} = new({comparer})")
            lines.append("    {")
            for item in items:
                lines.append(f"        {_cs_string_literal(item)},")
            lines.append("    };")

    lines.append("}")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE, help="Path to upstream ux_guard.py")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output C# file path")
    parser.add_argument("--check", action="store_true", help="Verify output is up-to-date without writing")
    args = parser.parse_args(argv)

    rendered = generate_cs(args.source)
    if args.check:
        if not args.output.is_file():
            print(f"Missing generated file: {args.output}", file=sys.stderr)
            return 1
        current = args.output.read_text(encoding="utf-8").replace("\r\n", "\n")
        if current != rendered:
            print(
                f"{args.output} is out of sync with {args.source}. "
                "Run: python -m sts2_export.codegen_ux_guard",
                file=sys.stderr,
            )
            return 1
        print(f"OK: {args.output} matches {args.source}")
        return 0

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered, encoding="utf-8", newline="\n")
    print(f"Generated {args.output} from {args.source}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
