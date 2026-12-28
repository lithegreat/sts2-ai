#!/usr/bin/env python3
"""Verify and synchronize third_party/spire-advisor integration invariants.

Usage:
    python scripts/sync_spire_advisor.py --check            # Verify all local sync invariants
    python scripts/sync_spire_advisor.py --check --remote   # Also check GitHub for newer upstream release/commits
    python scripts/sync_spire_advisor.py --diff             # Show upstream diffs for changed tracked overrides
    python scripts/sync_spire_advisor.py --update [--ref X] # Update submodule, regen UxGuardTables, verify patches
    python scripts/sync_spire_advisor.py --ack              # Record current submodule commit & hashes as reviewed
"""
from __future__ import annotations

import argparse
import filecmp
import hashlib
import json
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

from release_common import REPO_ROOT, ScriptError, capture, read_json, run, run_script, write_json

sys.path.insert(0, str(REPO_ROOT / "python"))
from sts2_export.codegen_ux_guard import DEFAULT_OUTPUT as UX_TABLES_OUTPUT  # noqa: E402
from sts2_export.codegen_ux_guard import DEFAULT_SOURCE as UX_GUARD_SOURCE  # noqa: E402
from sts2_export.codegen_ux_guard import generate_cs as generate_ux_tables_cs  # noqa: E402

CORE_ROOT = REPO_ROOT / "third_party" / "sts2-ai-core"
ADVISOR_DIR = CORE_ROOT / "third_party" / "spire-advisor"
ADVISOR_MOD = ADVISOR_DIR / "mod"
SPIRE_OBS_DIR = CORE_ROOT / "src" / "Sts2Rl.SpireObs"
SPIRE_OBS_CSPROJ = SPIRE_OBS_DIR / "Sts2Rl.SpireObs.csproj"
PATCH_SPEC_PATH = SPIRE_OBS_DIR / "upstream_patches.xml"
SHIMS_PATH = SPIRE_OBS_DIR / "Support" / "SpireAdvisorShims.cs"
UPSTREAM_GAME_ASSEMBLIES = ADVISOR_MOD / "HostSrc" / "SpireHost.Core" / "Boot" / "GameAssemblies.cs"
SYNC_MANIFEST_PATH = CORE_ROOT / "schemas" / "spirenet" / "spire_advisor_sync.json"

# Source-level screen for Steam Workshop PE rules 1-5 on compile-time patched upstream files.
BANNED_PATCHED_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("System.IO import", re.compile(r"^\s*using\s+System\.IO\s*;", re.MULTILINE)),
    ("System.Security.Cryptography import", re.compile(r"^\s*using\s+System\.Security\.Cryptography\s*;", re.MULTILINE)),
    ("File/Directory/Path API", re.compile(r"\b(?:System\.IO\.)?(?:File|Directory|Path)\s*\.")),
    ("SHA256 API", re.compile(r"\bSHA256\s*\.")),
    ("System.Environment API", re.compile(r"\b(?:System\.)?Environment\s*\.\s*(?!CurrentManagedThreadId\b)")),
)

PINNED_VERSION_RE = re.compile(r'public\s+const\s+string\s+PinnedVersion\s*=\s*"([^"]+)"\s*;')


@dataclass(frozen=True)
class PatchEdit:
    reason: str
    find: str
    replace: str


@dataclass(frozen=True)
class FilePatch:
    source: str
    link: str
    edits: tuple[PatchEdit, ...]


def lf_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _normalize_snippet(raw: str | None) -> str:
    text = (raw or "").replace("\r\n", "\n")
    return text[1:] if text.startswith("\n") else text


def load_patch_spec(spec_path: Path = PATCH_SPEC_PATH) -> list[FilePatch]:
    tree = ET.parse(spec_path)
    root = tree.getroot()
    patches: list[FilePatch] = []
    for elem in root.findall("Patch"):
        source = elem.attrib["Source"].replace("\\", "/")
        link = elem.attrib["Link"].replace("\\", "/")
        edits: list[PatchEdit] = []
        for edit_el in elem.findall("Edit"):
            edits.append(PatchEdit(
                reason=edit_el.attrib.get("Reason", ""),
                find=_normalize_snippet(edit_el.findtext("Find")),
                replace=_normalize_snippet(edit_el.findtext("Replace")),
            ))
        patches.append(FilePatch(source=source, link=link, edits=tuple(edits)))
    return patches


def apply_patch_text(source_text: str, patch: FilePatch) -> str:
    """Apply all exact-anchor edits of one FilePatch; raises ValueError if any anchor is missing or ambiguous."""
    text = source_text.replace("\r\n", "\n")
    for idx, edit in enumerate(patch.edits, 1):
        if not edit.find:
            raise ValueError(f"{patch.source} edit #{idx} ({edit.reason}): empty <Find> anchor")
        if edit.find == edit.replace:
            raise ValueError(f"{patch.source} edit #{idx} ({edit.reason}): no-op edit (Find == Replace)")
        count = text.count(edit.find)
        if count != 1:
            raise ValueError(
                f"{patch.source} edit #{idx} ({edit.reason}): expected 1 match for anchor, found {count}"
            )
        text = text.replace(edit.find, edit.replace, 1)
    return text


def check_pe_clean_source(text: str, label: str) -> list[str]:
    issues: list[str] = []
    for desc, pattern in BANNED_PATCHED_PATTERNS:
        if pattern.search(text):
            issues.append(f"Patched {label} still references PE-banned API ({desc})")
    return issues


def parse_linked_upstream_files(csproj_path: Path = SPIRE_OBS_CSPROJ) -> list[tuple[str, str]]:
    """Return [(relative_upstream_path, link_path)] for every linked SpireAdvisor <Compile> entry."""
    tree = ET.parse(csproj_path)
    prefix = "$(SpireAdvisorModDir)"
    entries: list[tuple[str, str]] = []
    for elem in tree.iter("Compile"):
        inc = elem.attrib.get("Include", "")
        if not inc.startswith(prefix):
            continue
        rel_up = inc[len(prefix):].replace("\\", "/")
        link_rel = elem.attrib.get("Link", "").replace("\\", "/")
        entries.append((rel_up, link_rel))
    return entries


def extract_pinned_version(path: Path) -> str:
    match = PINNED_VERSION_RE.search(path.read_text(encoding="utf-8"))
    if not match:
        raise ValueError(f"Could not find PinnedVersion constant in {path}")
    return match.group(1)


def submodule_head() -> str:
    head = capture(["git", "-C", str(ADVISOR_DIR), "rev-parse", "HEAD"])
    if not head:
        raise ScriptError("Could not resolve third_party/spire-advisor HEAD")
    return head.strip()


def submodule_tag() -> str:
    exact = capture(["git", "-C", str(ADVISOR_DIR), "describe", "--tags", "--exact-match"])
    if exact:
        return exact.strip()
    nearest = capture(["git", "-C", str(ADVISOR_DIR), "describe", "--tags", "--abbrev=0"])
    return nearest.strip() if nearest else ""


def check_ux_guard_tables() -> list[str]:
    expected = generate_ux_tables_cs(UX_GUARD_SOURCE)
    if not UX_TABLES_OUTPUT.is_file():
        return [f"Missing generated file: {UX_TABLES_OUTPUT.relative_to(REPO_ROOT)}"]
    actual = UX_TABLES_OUTPUT.read_text(encoding="utf-8").replace("\r\n", "\n")
    if actual != expected:
        return [
            f"{UX_TABLES_OUTPUT.relative_to(REPO_ROOT).as_posix()} drifted from "
            f"{UX_GUARD_SOURCE.relative_to(REPO_ROOT).as_posix()}. "
            "Run: python -m sts2_export.codegen_ux_guard"
        ]
    return []


def check_linked_files() -> list[str]:
    issues: list[str] = []
    linked = parse_linked_upstream_files()
    if len(linked) < 28:
        issues.append(f"Expected at least 28 linked upstream files in Sts2Rl.SpireObs.csproj, found {len(linked)}")
    for rel_up, link_rel in linked:
        up_path = ADVISOR_MOD / rel_up
        if not up_path.is_file():
            issues.append(f"Linked upstream file missing: {(ADVISOR_MOD / rel_up).relative_to(REPO_ROOT).as_posix()}")
        if not link_rel:
            issues.append(f"Linked <Compile Include='$(SpireAdvisorModDir){rel_up}'> missing Link attribute")
            continue
        local_dup = SPIRE_OBS_DIR / link_rel
        if local_dup.exists():
            issues.append(f"Duplicate local file exists alongside linked upstream file: {local_dup.relative_to(REPO_ROOT).as_posix()}")
    return issues


def check_patches() -> list[str]:
    issues: list[str] = []
    patches = load_patch_spec()
    linked_sources = {rel_up for rel_up, _ in parse_linked_upstream_files()}
    seen_sources: set[str] = set()
    for patch in patches:
        if patch.source in seen_sources:
            issues.append(f"Duplicate <Patch Source='{patch.source}'> in upstream_patches.xml")
        seen_sources.add(patch.source)
        if patch.source in linked_sources:
            issues.append(f"File is both directly linked and patched: {patch.source}")
        up_path = ADVISOR_MOD / patch.source
        if not up_path.is_file():
            issues.append(f"Patched upstream file missing: {up_path.relative_to(REPO_ROOT).as_posix()}")
            continue
        local_dup = SPIRE_OBS_DIR / patch.link
        if local_dup.exists():
            issues.append(f"Duplicate local file exists alongside patched upstream file: {local_dup.relative_to(REPO_ROOT).as_posix()}")
        try:
            patched = apply_patch_text(up_path.read_text(encoding="utf-8"), patch)
        except ValueError as exc:
            issues.append(f"Patch anchor drift: {exc}")
            continue
        issues.extend(check_pe_clean_source(patched, patch.source))
    return issues


def check_hostsrc_coverage(manifest: dict) -> list[str]:
    issues: list[str] = []
    linked = {rel_up[len("HostSrc/"):] for rel_up, _ in parse_linked_upstream_files() if rel_up.startswith("HostSrc/")}
    patched = {p.source[len("HostSrc/"):] for p in load_patch_spec() if p.source.startswith("HostSrc/")}
    ignored = set(manifest.get("ignored_hostsrc_files", []))
    covered = linked | patched | ignored
    upstream_files = {
        p.relative_to(ADVISOR_MOD / "HostSrc").as_posix()
        for p in (ADVISOR_MOD / "HostSrc").rglob("*.cs")
    }
    untracked = sorted(upstream_files - covered)
    if untracked:
        issues.append(
            "New upstream HostSrc file(s) not linked, patched, or ignored: "
            + ", ".join(untracked)
        )
    stale_ignored = sorted(ignored - upstream_files)
    if stale_ignored:
        issues.append(
            "ignored_hostsrc_files contains file(s) no longer present upstream: "
            + ", ".join(stale_ignored)
        )
    return issues


def check_local_overrides() -> list[str]:
    issues: list[str] = []
    for sub in ("HostSrc", "Game"):
        local_root = SPIRE_OBS_DIR / sub
        if local_root.is_dir():
            leftovers = sorted(p.relative_to(SPIRE_OBS_DIR).as_posix() for p in local_root.rglob("*.cs"))
            if leftovers:
                issues.append(
                    f"Unexpected local override(s) under {local_root.relative_to(REPO_ROOT).as_posix()}/ "
                    f"(should be linked or patched via upstream_patches.xml): {leftovers}"
                )

    for sub, up_root in (
        ("Decisions", ADVISOR_MOD / "src" / "Decisions"),
        ("Advisor", ADVISOR_MOD / "src" / "Advisor"),
        ("Shim", ADVISOR_MOD / "Shim"),
    ):
        local_root = SPIRE_OBS_DIR / sub
        if not local_root.is_dir():
            continue
        for local_file in sorted(local_root.rglob("*.cs")):
            rel = local_file.relative_to(local_root)
            up_file = up_root / rel
            if up_file.is_file() and filecmp.cmp(local_file, up_file, shallow=False):
                issues.append(
                    f"Local override {local_file.relative_to(REPO_ROOT).as_posix()} is identical to upstream "
                    "and should be linked in Sts2Rl.SpireObs.csproj"
                )
    return issues


def check_tracked_baselines(manifest: dict) -> list[str]:
    issues: list[str] = []
    tracked: dict[str, str] = manifest.get("tracked_upstream_sha256", {})

    # Every remaining local override with an upstream counterpart must be tracked by SHA-256.
    for sub, up_rel_prefix in (
        ("Decisions", "mod/src/Decisions"),
        ("Advisor", "mod/src/Advisor"),
        ("Shim", "mod/Shim"),
    ):
        local_root = SPIRE_OBS_DIR / sub
        if not local_root.is_dir():
            continue
        for local_file in sorted(local_root.rglob("*.cs")):
            rel = local_file.relative_to(local_root).as_posix()
            up_rel = f"{up_rel_prefix}/{rel}"
            if (ADVISOR_DIR / up_rel).is_file() and up_rel not in tracked:
                issues.append(f"Local override {sub}/{rel} is missing from tracked_upstream_sha256 ({up_rel})")

    if "server/ux_guard.py" not in tracked:
        issues.append("server/ux_guard.py is missing from tracked_upstream_sha256")

    changed: list[str] = []
    for rel, expected_hash in sorted(tracked.items()):
        path = ADVISOR_DIR / rel
        if not path.is_file():
            issues.append(f"Tracked upstream file disappeared: third_party/spire-advisor/{rel}")
            continue
        actual_hash = lf_sha256(path)
        if actual_hash != expected_hash:
            changed.append(rel)

    if changed:
        issues.append(
            "Tracked upstream file(s) changed since last sync review: "
            + ", ".join(changed)
            + ". Run `python scripts/sync_spire_advisor.py --diff` to review/merge, then `--ack`."
        )
    return issues


def check_pinned_version() -> list[str]:
    up_ver = extract_pinned_version(UPSTREAM_GAME_ASSEMBLIES)
    loc_ver = extract_pinned_version(SHIMS_PATH)
    if up_ver != loc_ver:
        return [
            f"GameAssemblies.PinnedVersion mismatch: SpireAdvisorShims.cs has {loc_ver!r}, "
            f"upstream GameAssemblies.cs has {up_ver!r}"
        ]
    return []


def check_manifest_commit(manifest: dict) -> list[str]:
    expected = str(manifest.get("integrated_commit", "")).strip()
    actual = submodule_head()
    if expected != actual:
        return [
            f"spire_advisor_sync.json integrated_commit ({expected[:10]}) != "
            f"third_party/spire-advisor HEAD ({actual[:10]}). "
            "Review diffs with `python scripts/sync_spire_advisor.py --diff` and record with `--ack`."
        ]
    return []


def check_all(*, check_commit: bool = True) -> list[str]:
    manifest = read_json(SYNC_MANIFEST_PATH)
    issues: list[str] = []
    issues.extend(check_ux_guard_tables())
    issues.extend(check_linked_files())
    issues.extend(check_patches())
    issues.extend(check_hostsrc_coverage(manifest))
    issues.extend(check_local_overrides())
    issues.extend(check_tracked_baselines(manifest))
    issues.extend(check_pinned_version())
    if check_commit:
        issues.extend(check_manifest_commit(manifest))
    return issues


def check_remote(manifest: dict) -> list[str]:
    repo = manifest.get("repository", "YuuLuo/spire-advisor")
    integrated_tag = str(manifest.get("integrated_tag", ""))
    integrated_commit = str(manifest.get("integrated_commit", ""))
    issues: list[str] = []

    raw_rel = capture(["gh", "api", f"repos/{repo}/releases/latest"])
    if raw_rel:
        latest_tag = str(json.loads(raw_rel).get("tag_name", ""))
        if latest_tag and latest_tag != integrated_tag:
            issues.append(f"Newer upstream {repo} release available: {latest_tag} (integrated: {integrated_tag})")
    else:
        issues.append(f"Could not query gh api repos/{repo}/releases/latest")

    raw_commit = capture(["gh", "api", f"repos/{repo}/commits/main"])
    if raw_commit:
        latest_sha = str(json.loads(raw_commit).get("sha", ""))
        if latest_sha and latest_sha != integrated_commit:
            issues.append(
                f"Upstream {repo} main is at {latest_sha[:10]} (integrated: {integrated_commit[:10]})"
            )
    else:
        issues.append(f"Could not query gh api repos/{repo}/commits/main")
    return issues


def show_diffs() -> None:
    manifest = read_json(SYNC_MANIFEST_PATH)
    base_commit = str(manifest.get("integrated_commit", "")).strip()
    tracked: dict[str, str] = manifest.get("tracked_upstream_sha256", {})
    changed = [rel for rel, h in sorted(tracked.items()) if (ADVISOR_DIR / rel).is_file() and lf_sha256(ADVISOR_DIR / rel) != h]
    if not changed:
        print("All tracked upstream files match the reviewed baseline.")
        return
    for rel in changed:
        print(f"=== Upstream diff for {rel} ({base_commit[:10]}..HEAD) ===")
        diff = capture(["git", "-C", str(ADVISOR_DIR), "--no-pager", "diff", f"{base_commit}..HEAD", "--", rel])
        print(diff if diff else "(unable to compute git diff; ensure submodule history is fetched)")


def update_submodule(ref: str | None) -> int:
    run(["git", "-C", str(ADVISOR_DIR), "fetch", "--tags", "origin"])
    target = ref or "origin/main"
    run(["git", "-C", str(ADVISOR_DIR), "checkout", target])

    # Auto-regenerate UxGuardTables.g.cs
    rendered = generate_ux_tables_cs(UX_GUARD_SOURCE)
    UX_TABLES_OUTPUT.write_text(rendered, encoding="utf-8", newline="\n")
    print(f"Regenerated {UX_TABLES_OUTPUT.relative_to(REPO_ROOT)}")

    # Auto-sync PinnedVersion in SpireAdvisorShims.cs
    up_ver = extract_pinned_version(UPSTREAM_GAME_ASSEMBLIES)
    loc_ver = extract_pinned_version(SHIMS_PATH)
    if up_ver != loc_ver:
        shims_text = SHIMS_PATH.read_text(encoding="utf-8")
        updated = PINNED_VERSION_RE.sub(f'public const string PinnedVersion = "{up_ver}";', shims_text, count=1)
        SHIMS_PATH.write_text(updated, encoding="utf-8", newline="\n")
        print(f"Updated GameAssemblies.PinnedVersion: {loc_ver} -> {up_ver}")

    issues = check_all(check_commit=False)
    if issues:
        print("\nRemaining manual sync items after submodule update:")
        for item in issues:
            print(f"  - {item}")
        print("\nRun `python scripts/sync_spire_advisor.py --diff` to inspect upstream changes, then `--ack` once merged.")
        return 1

    print("\nAll patches and tracked overrides are clean! Run `python scripts/sync_spire_advisor.py --ack` to record the new baseline.")
    return 0


def ack_baseline() -> int:
    manifest = read_json(SYNC_MANIFEST_PATH)
    # Refuse to ack if patches, UxGuardTables, HostSrc coverage, or PinnedVersion are broken.
    blockers = (
        check_ux_guard_tables()
        + check_linked_files()
        + check_patches()
        + check_hostsrc_coverage(manifest)
        + check_local_overrides()
        + check_pinned_version()
    )
    if blockers:
        print("Cannot --ack while structural sync checks fail:", file=sys.stderr)
        for item in blockers:
            print(f"  - {item}", file=sys.stderr)
        return 1

    head = submodule_head()
    tag = submodule_tag() or manifest.get("integrated_tag", "")
    tracked = {rel: lf_sha256(ADVISOR_DIR / rel) for rel in sorted(manifest.get("tracked_upstream_sha256", {}))}
    manifest["integrated_tag"] = tag
    manifest["integrated_commit"] = head
    manifest["tracked_upstream_sha256"] = tracked
    write_json(SYNC_MANIFEST_PATH, manifest)
    print(f"Updated {SYNC_MANIFEST_PATH.relative_to(REPO_ROOT)} -> {tag} ({head[:10]})")
    return 0


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true", help="Verify all local sync invariants.")
    group.add_argument("--diff", action="store_true", help="Show upstream diffs for changed tracked overrides.")
    group.add_argument("--update", action="store_true", help="Fetch and update third_party/spire-advisor.")
    group.add_argument("--ack", action="store_true", help="Record current submodule state as reviewed.")
    parser.add_argument("--remote", action="store_true", help="With --check, also check GitHub for newer upstream commits/releases.")
    parser.add_argument("--ref", help="With --update, target tag or commit (default: origin/main).")
    args = parser.parse_args(argv)

    if args.diff:
        show_diffs()
        return
    if args.update:
        raise SystemExit(update_submodule(args.ref))
    if args.ack:
        raise SystemExit(ack_baseline())

    issues = check_all(check_commit=True)
    if args.remote:
        issues.extend(check_remote(read_json(SYNC_MANIFEST_PATH)))
    if issues:
        for item in issues:
            print(f"[SYNC DRIFT] {item}", file=sys.stderr)
        raise SystemExit(1)
    manifest = read_json(SYNC_MANIFEST_PATH)
    print(
        f"OK: third_party/spire-advisor synced ({manifest['integrated_tag']} @ "
        f"{manifest['integrated_commit'][:10]}, {len(parse_linked_upstream_files())} linked, "
        f"{len(load_patch_spec())} patched, {len(manifest['tracked_upstream_sha256'])} tracked)."
    )


if __name__ == "__main__":
    run_script(main)
