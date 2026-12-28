"""Verify upstream SpireAdvisor reuse & anti-drift invariants:
1. UxGuardTables.g.cs stays byte-for-byte synced with third_party/sts2-ai-core/third_party/spire-advisor/server/ux_guard.py.
2. Every upstream C# file linked by Sts2Rl.SpireObs.csproj exists and has no duplicate local copy.
3. Every compile-time patch in third_party/sts2-ai-core/src/Sts2Rl.SpireObs/upstream_patches.xml matches uniquely, has no duplicate
   local copy, and yields PE-audit-clean C# source.
4. Every .cs file under third_party/sts2-ai-core/third_party/spire-advisor/mod/HostSrc/ is linked, patched, or explicitly ignored.
5. No local override duplicates upstream (and HostSrc/ + Game/ have zero local override copies).
6. Every remaining genuine local override + ux_guard.py matches its reviewed upstream SHA-256 baseline
   in third_party/sts2-ai-core/schemas/spirenet/spire_advisor_sync.json.
7. GameAssemblies.PinnedVersion in SpireAdvisorShims.cs matches upstream GameAssemblies.cs.
8. spire_advisor_sync.json integrated_commit matches third_party/sts2-ai-core/third_party/spire-advisor HEAD.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import sync_spire_advisor as sync  # noqa: E402
from release_common import read_json  # noqa: E402

HAS_ADVISOR = (sync.ADVISOR_MOD / "HostSrc").is_dir() and sync.UX_GUARD_SOURCE.is_file()


@pytest.mark.skipif(not HAS_ADVISOR, reason="Requires third_party/spire-advisor submodule")
def test_ux_guard_tables_in_sync_with_upstream() -> None:
    issues = sync.check_ux_guard_tables()
    assert not issues, "\n".join(issues)


@pytest.mark.skipif(not HAS_ADVISOR, reason="Requires third_party/spire-advisor submodule")
def test_spireobs_linked_upstream_files_exist_and_not_duplicated() -> None:
    issues = sync.check_linked_files()
    assert not issues, "\n".join(issues)


@pytest.mark.skipif(not HAS_ADVISOR, reason="Requires third_party/spire-advisor submodule")
def test_spireobs_upstream_patches_apply_cleanly_and_pass_pe_screen() -> None:
    issues = sync.check_patches()
    assert not issues, "\n".join(issues)


@pytest.mark.skipif(not HAS_ADVISOR, reason="Requires third_party/spire-advisor submodule")
def test_spireobs_hostsrc_files_are_100_percent_accounted_for() -> None:
    manifest = read_json(sync.SYNC_MANIFEST_PATH)
    issues = sync.check_hostsrc_coverage(manifest)
    assert not issues, "\n".join(issues)


@pytest.mark.skipif(not HAS_ADVISOR, reason="Requires third_party/spire-advisor submodule")
def test_spireobs_local_overrides_actually_differ_from_upstream() -> None:
    issues = sync.check_local_overrides()
    assert not issues, "\n".join(issues)


@pytest.mark.skipif(not HAS_ADVISOR, reason="Requires third_party/spire-advisor submodule")
def test_spireobs_tracked_override_baselines_and_commit_in_sync() -> None:
    manifest = read_json(sync.SYNC_MANIFEST_PATH)
    issues = (
        sync.check_tracked_baselines(manifest)
        + sync.check_pinned_version()
        + sync.check_manifest_commit(manifest)
    )
    assert not issues, "\n".join(issues)


def test_patch_engine_rejects_missing_ambiguous_and_pe_banned_edits() -> None:
    missing = sync.FilePatch("a.cs", "a.cs", (sync.PatchEdit("test", "absent", "new"),))
    with pytest.raises(ValueError, match="found 0"):
        sync.apply_patch_text("int x = 1;", missing)

    ambiguous = sync.FilePatch("a.cs", "a.cs", (sync.PatchEdit("test", "x", "y"),))
    with pytest.raises(ValueError, match="found 2"):
        sync.apply_patch_text("int x = x;", ambiguous)

    pe_issues = sync.check_pe_clean_source("using System.IO;\nFile.ReadAllText(p);", "a.cs")
    assert len(pe_issues) >= 2
