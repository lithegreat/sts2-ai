#!/usr/bin/env python3
"""Thin wrapper delegating cross-mod compatibility checks to third_party/sts2-ai-core/scripts/check_cross_mod_compat.py."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from release_common import REPO_ROOT, ScriptError, run_script

CORE_ROOT = REPO_ROOT / "third_party/sts2-ai-core"
sys.path.insert(0, str(CORE_ROOT / "scripts"))
import check_cross_mod_compat as core_compat  # noqa: E402

semver_gte = core_compat.semver_gte


def check_host_contracts(repo_root: Path = REPO_ROOT) -> list[str]:
    core = repo_root / "third_party/sts2-ai-core"
    return core_compat.check_core_contracts(core) + core_compat.check_autoplay_repo(repo_root, core)


def check_teammate_repo(
    teammate_root: Path,
    *,
    repo_root: Path = REPO_ROOT,
    strict_submodule: bool = False,
) -> tuple[list[str], list[str]]:
    core = repo_root / "third_party/sts2-ai-core"
    return core_compat.check_teammate_repo(
        teammate_root, core, autoplay_root=repo_root, strict_submodule=strict_submodule
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teammate-repo", type=Path, help="Optional path to a local sts2-ai-teammate checkout.")
    parser.add_argument("--strict-submodule", action="store_true", help="Fail if sts2-ai-core submodule commits differ.")
    parser.add_argument("--build", action="store_true", help="Jointly build both mods against this repo's sts2-ai-core and run PeAudit.")
    args = parser.parse_args(argv)

    fwd = ["--core", str(CORE_ROOT), "--autoplay", str(REPO_ROOT)]
    if args.teammate_repo is not None:
        if not args.teammate_repo.is_dir():
            raise ScriptError(f"Teammate repository not found: {args.teammate_repo}")
        fwd.extend(["--teammate", str(args.teammate_repo.resolve()), "--no-auto-discover"])
    if args.strict_submodule:
        fwd.append("--strict-submodule")
    if args.build:
        fwd.append("--build")
    if core_compat.main(fwd) != 0:
        raise ScriptError("Cross-mod compatibility check failed.")


if __name__ == "__main__":
    run_script(main)
