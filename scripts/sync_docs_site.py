#!/usr/bin/env python3
"""Sync player-facing GitHub Pages docs with CHANGELOG.md and Workshop metadata.

Usage:
    python scripts/sync_docs_site.py           # regenerate site/docs/changelog*.md and verify
    python scripts/sync_docs_site.py --check   # verify without modifying files (for CI)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CHANGELOG_PATH = REPO_ROOT / "CHANGELOG.md"
MOD_MANIFEST_PATH = REPO_ROOT / "src/Sts2Rl.PlayerMod/Sts2AiAutoPlay.json"
WORKSHOP_EN_PATH = REPO_ROOT / "src/Sts2Rl.PlayerMod/workshop/description.txt"
WORKSHOP_ZH_PATH = REPO_ROOT / "src/Sts2Rl.PlayerMod/workshop/i18n/description.schinese.txt"
SITE_DOCS_DIR = REPO_ROOT / "site/docs"

RELEASE_HEADER_RE = re.compile(r"^## \[([^\]]+)\](?:\s*-\s*(\d{4}-\d{2}-\d{2}))?\s*$")
PLAYER_SECTION_RE = re.compile(r"^### 面向玩家.*$")
NEXT_SUBSECTION_RE = re.compile(r"^### ")
PERCENT_RE = re.compile(r"\b\d{1,3}\.\d%")
WORKSHOP_WINRATE_EN_RE = re.compile(r"\[h2\]A10 Blind Eval Win Rates\[/h2\](.*?)(?:\[h2\]|\[hr\])", re.S)
WORKSHOP_WINRATE_ZH_RE = re.compile(r"\[h2\]A10 盲测胜率参考\[/h2\](.*?)(?:\[h2\]|\[hr\])", re.S)
GITHUB_REPO = "https://github.com/lithegreat/sts2-ai"
WORKSHOP_URL = "https://steamcommunity.com/sharedfiles/filedetails/?id=3858623880"


@dataclass(frozen=True)
class ReleaseNote:
    version: str
    date: str
    zh_lines: tuple[str, ...]
    en_lines: tuple[str, ...]


def _extract_lang_block(section_lines: list[str], label: str) -> tuple[str, ...]:
    marker = f"**{label}**"
    active = False
    collected: list[str] = []
    for raw in section_lines:
        stripped = raw.strip()
        if stripped == marker:
            active = True
            continue
        if active and re.fullmatch(r"\*\*[^*]+\*\*", stripped):
            break
        if active and stripped:
            collected.append(raw.rstrip())
    return tuple(collected)


def parse_player_changelog(markdown_text: str, max_releases: int = 5) -> list[ReleaseNote]:
    """Parse latest stable releases containing player-facing notes from CHANGELOG.md."""
    lines = markdown_text.splitlines()
    entries: list[ReleaseNote] = []
    i = 0
    while i < len(lines) and len(entries) < max_releases:
        match = RELEASE_HEADER_RE.match(lines[i].strip())
        if not match:
            i += 1
            continue
        version, date = match.group(1).strip(), (match.group(2) or "").strip()
        i += 1
        release_lines: list[str] = []
        while i < len(lines) and not RELEASE_HEADER_RE.match(lines[i].strip()):
            release_lines.append(lines[i])
            i += 1
        # Skip Unreleased and prerelease tags (e.g. 0.3.3-rc.1) on the player site.
        if version.lower() == "unreleased" or "-" in version:
            continue

        player_lines: list[str] = []
        in_player = False
        for raw in release_lines:
            if PLAYER_SECTION_RE.match(raw.strip()):
                in_player = True
                continue
            if in_player and NEXT_SUBSECTION_RE.match(raw.strip()):
                break
            if in_player:
                player_lines.append(raw)

        zh_lines = _extract_lang_block(player_lines, "中文")
        en_lines = _extract_lang_block(player_lines, "English")
        if zh_lines or en_lines:
            entries.append(ReleaseNote(version=version, date=date, zh_lines=zh_lines, en_lines=en_lines))
    return entries


def _format_keys(line: str) -> str:
    return re.sub(r"`F(\d{1,2})`", lambda m: f"++f{m.group(1)}++", line)


def render_changelog_page(entries: list[ReleaseNote], lang: str) -> str:
    """Render site/docs/changelog.md ('zh') or changelog.en.md ('en')."""
    if lang == "zh":
        parts = [
            "<!-- 自动生成文件：请修改根目录 CHANGELOG.md 后运行 python scripts/sync_docs_site.py -->",
            "",
            "# 更新记录与致谢",
            "",
            f"这里自动同步自根目录 [CHANGELOG.md]({GITHUB_REPO}/blob/main/CHANGELOG.md) 中最近 {len(entries)} 个正式版本的面向玩家说明。",
            "",
        ]
        for entry in entries:
            heading = f"## v{entry.version}（{entry.date}）" if entry.date else f"## v{entry.version}"
            parts.append(heading)
            parts.append("")
            parts.extend(_format_keys(line) for line in (entry.zh_lines or entry.en_lines))
            parts.append("")
        parts.extend([
            "## 感谢这些开源项目",
            "",
            "- 角色模型权重来自开源项目 [SpireNet](https://github.com/YuuLuo/spirenet)；界面读取与推理代码源自 SpireNet 与 [spire-advisor](https://github.com/YuuLuo/spire-advisor)（作者 YuuLuo，MIT 协议）。",
            "- 联机合作 AI 由本项目在 plebrother 开源的 [SpireNet-Universal](https://github.com/plebrother/spirenet-universal)（MIT 协议）基础上继续微调。",
            f"- 本项目按 [GPL-3.0-or-later]({GITHUB_REPO}/blob/main/LICENSE) 开源；游戏本身与美术素材归《杀戮尖塔 2》官方权利人所有。",
            "",
            f"如果这个小助手帮到了你，欢迎去 [Steam 创意工坊]({WORKSHOP_URL}) 点个赞！",
            "",
        ])
        return "\n".join(parts)

    parts = [
        "<!-- Auto-generated: edit root CHANGELOG.md and run python scripts/sync_docs_site.py -->",
        "",
        "# Updates & Credits",
        "",
        f"Automatically synced from the player-facing notes of the latest {len(entries)} stable releases in [CHANGELOG.md]({GITHUB_REPO}/blob/main/CHANGELOG.md).",
        "",
    ]
    for entry in entries:
        heading = f"## v{entry.version} ({entry.date})" if entry.date else f"## v{entry.version}"
        parts.append(heading)
        parts.append("")
        parts.extend(_format_keys(line) for line in (entry.en_lines or entry.zh_lines))
        parts.append("")
    parts.extend([
        "## Credits",
        "",
        "- Character weights come from [SpireNet](https://github.com/YuuLuo/spirenet); the observation and inference code is derived from SpireNet and [spire-advisor](https://github.com/YuuLuo/spire-advisor), by YuuLuo (MIT License).",
        "- The co-op AI is this project's further fine-tune of [SpireNet-Universal](https://github.com/plebrother/spirenet-universal) by plebrother (MIT License).",
        f"- Open source under [GPL-3.0-or-later]({GITHUB_REPO}/blob/main/LICENSE). Game assets belong to the owners of Slay the Spire 2.",
        "",
        f"If this helper made your runs more fun, consider giving it a thumbs up on the [Steam Workshop]({WORKSHOP_URL})!",
        "",
    ])
    return "\n".join(parts)


def check_consistency(repo_root: Path, generated_zh: str, generated_en: str) -> list[str]:
    """Return human-readable drift errors for version and Workshop win-rate parity."""
    errors: list[str] = []
    manifest = json.loads((repo_root / "src/Sts2Rl.PlayerMod/Sts2AiAutoPlay.json").read_text(encoding="utf-8"))
    version = manifest["version"]
    if "-" not in version:
        token = f"## v{version}"
        if token not in generated_zh:
            errors.append(f"CHANGELOG.md missing player-facing Chinese section for v{version}")
        if token not in generated_en:
            errors.append(f"CHANGELOG.md missing player-facing English section for v{version}")

    def resolve_doc(filename: str) -> Path:
        local = repo_root / "site/docs" / filename
        if local.is_file():
            return local
        return repo_root / "third_party/sts2-ai-core/site/shared" / filename

    checks = [
        (
            repo_root / "src/Sts2Rl.PlayerMod/workshop/description.txt",
            WORKSHOP_WINRATE_EN_RE,
            resolve_doc("win-rates.en.md"),
            "English",
        ),
        (
            repo_root / "src/Sts2Rl.PlayerMod/workshop/i18n/description.schinese.txt",
            WORKSHOP_WINRATE_ZH_RE,
            resolve_doc("win-rates.md"),
            "Chinese",
        ),
    ]
    for ws_path, section_re, site_path, label in checks:
        ws_text = ws_path.read_text(encoding="utf-8")
        match = section_re.search(ws_text)
        if not match:
            errors.append(f"Could not find win-rate section in {ws_path.relative_to(repo_root)}")
            continue
        expected = sorted(set(PERCENT_RE.findall(match.group(1))))
        site_text = site_path.read_text(encoding="utf-8")
        missing = [pct for pct in expected if pct not in site_text]
        if missing:
            errors.append(
                f"{label} win-rate drift: {site_path.relative_to(repo_root)} missing {', '.join(missing)} "
                f"from {ws_path.relative_to(repo_root)}"
            )
    return errors


def sync_docs_site(repo_root: Path = REPO_ROOT, *, check_only: bool = False, max_releases: int = 5) -> list[str]:
    changelog_text = (repo_root / "CHANGELOG.md").read_text(encoding="utf-8")
    entries = parse_player_changelog(changelog_text, max_releases=max_releases)
    if not entries:
        return ["No stable player-facing releases found in CHANGELOG.md"]

    targets = [
        (repo_root / "site/docs/changelog.md", render_changelog_page(entries, "zh")),
        (repo_root / "site/docs/changelog.en.md", render_changelog_page(entries, "en")),
    ]
    errors = check_consistency(repo_root, targets[0][1], targets[1][1])

    for path, content in targets:
        current = path.read_text(encoding="utf-8") if path.is_file() else None
        if current != content:
            if check_only:
                errors.append(
                    f"{path.relative_to(repo_root)} is out of sync with CHANGELOG.md; "
                    "run: python scripts/sync_docs_site.py"
                )
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content, encoding="utf-8")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sync player GitHub Pages docs with CHANGELOG.md and Workshop.")
    parser.add_argument("--check", action="store_true", help="Fail if generated pages or win rates are out of sync.")
    parser.add_argument("--max-releases", type=int, default=5, help="Number of recent stable releases to include.")
    args = parser.parse_args(argv)

    errors = sync_docs_site(REPO_ROOT, check_only=args.check, max_releases=args.max_releases)
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    mode = "check passed" if args.check else "synced successfully"
    print(f"docs site {mode} ({args.max_releases} latest stable releases)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
