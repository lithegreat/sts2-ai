"""Tests for scripts/sync_docs_site.py keeping player site synced with CHANGELOG and Workshop."""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import sync_docs_site as sync  # noqa: E402


def test_parse_player_changelog_skips_unreleased_and_prereleases() -> None:
    sample = """
## [Unreleased]

## [1.2.0-rc.1] - 2026-12-28
### 面向玩家（Steam 创意工坊评论区 / ChangeNote）
**中文**
- 预发布测试
**English**
- Pre-release test

## [1.1.0] - 2026-12-27
### 面向玩家（Steam 创意工坊评论区 / ChangeNote）
**中文**
- 按 `F7` 跳过等待
**English**
- Press `F7` to skip wait
### 开发者变更
- 内部重构
"""
    entries = sync.parse_player_changelog(sample, max_releases=5)
    assert [e.version for e in entries] == ["1.1.0"]
    zh = sync.render_changelog_page(entries, "zh")
    en = sync.render_changelog_page(entries, "en")
    assert "++f7++" in zh
    assert "++f7++" in en
    assert "1.2.0-rc.1" not in zh
    assert "内部重构" not in zh


def test_repo_docs_site_is_in_sync() -> None:
    assert sync.sync_docs_site(REPO_ROOT, check_only=True) == []


def test_sync_detects_changelog_and_winrate_drift(tmp_path: Path) -> None:
    (tmp_path / "src/Sts2Rl.PlayerMod/workshop/i18n").mkdir(parents=True)
    (tmp_path / "site/docs").mkdir(parents=True)

    (tmp_path / "src/Sts2Rl.PlayerMod/Sts2AiAutoPlay.json").write_text(
        json.dumps({"version": "2.0.0"}), encoding="utf-8"
    )
    (tmp_path / "CHANGELOG.md").write_text(
        "## [1.9.0] - 2026-12-20\n\n### 面向玩家\n\n**中文**\n- 旧版本\n\n**English**\n- Old\n",
        encoding="utf-8",
    )
    (tmp_path / "src/Sts2Rl.PlayerMod/workshop/description.txt").write_text(
        "[h2]A10 Blind Eval Win Rates[/h2]\n[*] Defect [b]95.6%[/b]\n[h2]Hotkeys[/h2]\n",
        encoding="utf-8",
    )
    (tmp_path / "src/Sts2Rl.PlayerMod/workshop/i18n/description.schinese.txt").write_text(
        "[h2]A10 盲测胜率参考[/h2]\n[*] 故障机器人 [b]95.6%[/b]\n[h2]快捷键[/h2]\n",
        encoding="utf-8",
    )
    (tmp_path / "site/docs/win-rates.en.md").write_text("Defect 90.0%\n", encoding="utf-8")
    (tmp_path / "site/docs/win-rates.md").write_text("故障机器人 95.6%\n", encoding="utf-8")
    (tmp_path / "site/docs/changelog.md").write_text("stale\n", encoding="utf-8")
    (tmp_path / "site/docs/changelog.en.md").write_text("stale\n", encoding="utf-8")

    errors = sync.sync_docs_site(tmp_path, check_only=True)
    joined = "\n".join(errors)
    assert "v2.0.0" in joined
    assert "95.6%" in joined
    assert "changelog.md is out of sync" in joined
