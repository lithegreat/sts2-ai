#!/usr/bin/env python3
"""Report whether each mod's shipped content changed since its latest stable release tag (read-only)."""
from __future__ import annotations

import argparse
import re
from pathlib import Path

from release_common import REPO_ROOT, ScriptError, capture, main_checkout, run_script

CORE_DIR = "third_party/sts2-ai-core"
STABLE_TAG = re.compile(r"v\d+\.\d+\.\d+")
RELEASE, PAGE_ONLY, REVIEW, SKIP = "需要发版", "只需更新创意工坊页面", "需要人工确认", "不需要发版"

# Git pathspecs of everything that ends up in, or decides, what players download.
AUTOPLAY_PATHS = (
    "src/Sts2Rl.PlayerMod", ":!src/Sts2Rl.PlayerMod/workshop", "schemas/spirenet",
    "python/sts2_export/export_spirenet.py", "scripts/package_player_mod.py",
    "global.json", "LICENSE", "THIRD_PARTY_NOTICES.md",
)
AUTOPLAY_PAGE_PATHS = ("src/Sts2Rl.PlayerMod/workshop",)
CORE_PATHS = (
    "src/Sts2Rl.Inference", "src/Sts2Rl.SpireObs", "schemas/spirenet/vocab.json",
    "schemas/spirenet/fair-localization-eng.json", "third_party/spire-advisor",
)
TEAMMATE_PATHS = (
    "src/Sts2AiTeammate", ":!src/Sts2AiTeammate/workshop", "scripts/package_mod.py",
    "global.json", "LICENSE", "THIRD_PARTY_NOTICES.md",
)
TEAMMATE_PAGE_PATHS = ("src/Sts2AiTeammate/workshop",)


def git(repo: Path, *args: str) -> str:
    output = capture(["git", "-C", repo, *args])
    if output is None:
        raise ScriptError(f"git {' '.join(args)} failed in {repo} (shallow clone or missing submodule?)")
    return output


def latest_stable_tag(repo: Path) -> str:
    for tag in git(repo, "tag", "--list", "v*", "--sort=-v:refname").split():
        if STABLE_TAG.fullmatch(tag):
            return tag
    raise ScriptError(f"No stable vX.Y.Z tag in {repo}; fetch the tags first.")


def changed(repo: Path, base: str, paths: tuple[str, ...]) -> list[str]:
    """Files differing from ``base``, including uncommitted and untracked ones."""
    tracked = git(repo, "diff", "--name-only", base, "--", *paths).splitlines()
    untracked = git(repo, "ls-files", "--others", "--exclude-standard", "--", *paths).splitlines()
    return sorted({*tracked, *untracked})


def removed_public_lines(diff: str) -> list[str]:
    """Public declarations removed or rewritten by a diff; a line merely moved is not reported."""
    lines = diff.splitlines()
    added = {line[1:].strip() for line in lines if line.startswith("+")}
    return [
        text for line in lines
        if line.startswith("-") and not line.startswith("---")
        and re.match(r"public\b", text := line[1:].strip()) and text not in added
    ]


def verdict(shipped: list[str], page: list[str], api: list[str]) -> str:
    if shipped:
        return RELEASE
    if api:
        return REVIEW
    return PAGE_ONLY if page else SKIP


def report(name: str, tag: str, shipped: list[str], page: list[str], api: list[str]) -> None:
    print(f"\n## {name}（对比 {tag}）：{verdict(shipped, page, api)}")
    for title, items in (("随包内容改动", shipped), ("工坊页面改动", page),
                         ("核心库中删除或改写的公共声明（旧版队友 DLL 可能不兼容）", api)):
        if items:
            print(f"\n{title}：\n" + "\n".join(f"- `{item}`" for item in items[:20]))
            if len(items) > 20:
                print(f"- …另有 {len(items) - 20} 项")


def check_autoplay() -> None:
    tag = latest_stable_tag(REPO_ROOT)
    core = REPO_ROOT / CORE_DIR
    old_core = git(REPO_ROOT, "rev-parse", f"{tag}:{CORE_DIR}").strip()
    shipped = changed(REPO_ROOT, tag, AUTOPLAY_PATHS)
    shipped += [f"{CORE_DIR}/{path}" for path in changed(core, old_core, CORE_PATHS)]
    report("Sts2AiAutoPlay", tag, shipped, changed(REPO_ROOT, tag, AUTOPLAY_PAGE_PATHS), [])


def check_teammate(teammate: Path) -> None:
    tag = latest_stable_tag(teammate)
    # The teammate ships no core DLL: the released one runs against whatever AutoPlay ships next.
    old_core = git(teammate, "rev-parse", f"{tag}:{CORE_DIR}").strip()
    diff = git(REPO_ROOT / CORE_DIR, "diff", "-U0", old_core, "--", "src/Sts2Rl.Inference", "src/Sts2Rl.SpireObs")
    report("Sts2AiTeammate", tag, changed(teammate, tag, TEAMMATE_PATHS),
           changed(teammate, tag, TEAMMATE_PAGE_PATHS), removed_public_lines(diff))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teammate-repo", type=Path, help="Defaults to the sibling sts2-ai-teammate checkout.")
    args = parser.parse_args(argv)
    check_autoplay()
    teammate = (args.teammate_repo or main_checkout().parent / "sts2-ai-teammate").resolve()
    if teammate.is_dir():
        check_teammate(teammate)
    elif args.teammate_repo:
        raise ScriptError(f"Teammate repository not found: {teammate}")
    else:
        print("\n## Sts2AiTeammate：未检查（没有找到本地仓库，可用 --teammate-repo 指定）")


if __name__ == "__main__":
    run_script(main)
