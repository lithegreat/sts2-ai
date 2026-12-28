"""Packaging and release scripts, plus the repository-wide ban on hardcoded machine paths."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from package_player_mod import AUDIT_PROJECT, write_installer  # noqa: E402

# Drive letters, home folders and WSL mounts. URLs don't match: their ':' follows several letters.
MACHINE_PATH = re.compile(r"(?<![A-Za-z%])[A-Za-z]:(?:\\+|/)[A-Za-z_]|/(?:home|Users)/[a-z]|/mnt/[a-z]\b")


def test_repository_has_no_machine_specific_paths() -> None:
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--", ".", ":!third_party", ":!patches", ":!schemas/spirenet"],
        cwd=REPO_ROOT, capture_output=True, text=True, check=True,
    ).stdout
    found = []
    for name in filter(None, listed.split("\0")):
        path = REPO_ROOT / name
        if not path.is_file() or b"\0" in (data := path.read_bytes()):
            continue
        for number, line in enumerate(data.decode("utf-8", errors="ignore").splitlines(), 1):
            if MACHINE_PATH.search(line):
                found.append(f"{name}:{number}: {line.strip()[:100]}")
    assert not found, "\n".join(found)


def test_mod_side_does_not_depend_on_the_training_package() -> None:
    importing = re.compile(r"^\s*(?:from|import)\s+sts2_rl\b|[\"']sts2_rl\.", re.MULTILINE)
    files = [*(REPO_ROOT / "scripts").glob("*.py"), *(REPO_ROOT / "python" / "sts2_export").glob("*.py")]
    assert not [path.name for path in files if importing.search(path.read_text(encoding="utf-8"))]


def test_upstream_check_opens_one_issue_per_new_release(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import check_spirenet_and_release as check

    issues: list[str] = []
    monkeypatch.setattr(check, "LOG_DIR", tmp_path)
    monkeypatch.setattr(check, "capture", lambda command, **_: json.dumps(
        {"tag_name": "v9"} if command[1] == "api" else [{"title": title} for title in issues]))
    monkeypatch.setattr(check, "run", lambda command, **_: issues.append(command[command.index("--title") + 1]))
    check.report_upstream({"integrated_tag": "v9"}, dry_run=False)
    assert issues == []
    check.report_upstream({"integrated_tag": "v8"}, dry_run=False)
    check.report_upstream({"integrated_tag": "v8"}, dry_run=False)
    assert issues == ["Upstream SpireNet v9 is available"]


def test_advisor_upstream_check_opens_deduped_release_and_commit_issues(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import check_spirenet_and_release as check

    issues: list[str] = []
    state = {"tag": "v1.9.0", "sha": "e4e55d5c72b6e3ef425ffd2249d6d971ad799e6a"}
    monkeypatch.setattr(check, "LOG_DIR", tmp_path)

    def fake_capture(command: list[str], **_kwargs) -> str:
        if command[1] == "api" and command[2].endswith("/releases/latest"):
            return json.dumps({"tag_name": state["tag"]})
        if command[1] == "api" and command[2].endswith("/commits/main"):
            return json.dumps({"sha": state["sha"]})
        return json.dumps([{"title": title} for title in issues])

    monkeypatch.setattr(check, "capture", fake_capture)
    monkeypatch.setattr(check, "run", lambda command, **_: issues.append(command[command.index("--title") + 1]))

    manifest = {"integrated_tag": "v1.9.0", "integrated_commit": "e4e55d5c72b6e3ef425ffd2249d6d971ad799e6a"}
    check.report_advisor_upstream(manifest, dry_run=False)
    assert issues == []

    # Commits ahead on main without a new release open a single open tracking issue.
    state["sha"] = "1111111122222222333333334444444455555555"
    check.report_advisor_upstream(manifest, dry_run=False)
    state["sha"] = "aaaaaaaa22222222333333334444444455555555"
    check.report_advisor_upstream(manifest, dry_run=False)
    assert issues == ["Upstream spire-advisor has new commits since v1.9.0 (11111111)"]

    # New release tag opens exactly one issue per tag.
    state["tag"] = "v1.10.0"
    check.report_advisor_upstream(manifest, dry_run=False)
    check.report_advisor_upstream(manifest, dry_run=False)
    assert issues == [
        "Upstream spire-advisor has new commits since v1.9.0 (11111111)",
        "Upstream spire-advisor v1.10.0 is available",
    ]


def test_prerelease_stays_off_the_workshop_unless_asked(capsys: pytest.CaptureFixture[str]) -> None:
    import release

    release.main(["--version", "9.9.9-rc.1", "--push", "--dry-run"])
    default = capsys.readouterr().out
    assert not any(step in default for step in ("ModUploader", "sync_workshop_i18n", "visibility"))
    release.main(["--version", "9.9.9-rc.1", "--push", "--dry-run", "--workshop"])
    assert "ModUploader" in capsys.readouterr().out


@pytest.mark.parametrize("skipped", ["--no-workshop", "--no-i18n"])
def test_release_stops_before_tagging_without_cmd_exe(monkeypatch: pytest.MonkeyPatch, skipped: str) -> None:
    import release
    import release_common

    def must_not_run(*_args, **_kwargs):
        raise AssertionError("release went past the preflight")

    monkeypatch.setattr(release, "IS_WSL", True)
    monkeypatch.setattr(release_common.shutil, "which", lambda _name: None)
    monkeypatch.setattr(release, "find_uploader", lambda _explicit: Path("ModUploader.exe"))
    for name in ("capture", "run", "write_json"):
        monkeypatch.setattr(release, name, must_not_run)
    with pytest.raises(release_common.ScriptError, match="cmd.exe"):
        release.main(["--version", "9.9.9", "--push", skipped])


def test_sync_workshop_i18n_dry_run_skips_windows_stage_on_wsl(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import sync_workshop_i18n as sync

    ran: list[list] = []
    fake_dll = tmp_path / "Sts2Rl.WorkshopI18n.dll"
    monkeypatch.setattr(sync, "IS_WINDOWS", False)
    monkeypatch.setattr(sync, "IS_WSL", True)
    monkeypatch.setattr(sync, "build", lambda _cfg, *, skip, windows: (assert_false(windows), fake_dll)[1])
    monkeypatch.setattr(sync, "windows_stage", lambda: (_ for _ in ()).throw(AssertionError("should not stage on dry-run")))
    monkeypatch.setattr(sync, "run", lambda cmd: ran.append(list(cmd)))

    def assert_false(flag: bool) -> None:
        assert not flag

    sync.main(["--dry-run"])
    assert len(ran) == 1 and ran[0][:2] == ["dotnet", fake_dll] and "--dry-run" in ran[0]


def test_installer_is_safe_for_cmd_exe(tmp_path: Path) -> None:
    write_installer(tmp_path)
    bat = (tmp_path / "Install_Sts2AiAutoPlay.bat").read_bytes()
    assert b"\n" not in bat.replace(b"\r\n", b"")
    # An unescaped & runs a second command; unescaped < > redirect files.
    for line in bat.split(b"\r\n"):
        if line.startswith((b"title ", b"echo ")):
            assert not any(line.count(c) != line.count(b"^" + c) for c in (b"&", b"<", b">")), line


def test_workshop_audit_rejects_banned_apis(tmp_path: Path) -> None:
    probe = subprocess.run(["dotnet", "--version"], cwd=REPO_ROOT, capture_output=True) if shutil.which("dotnet") else None
    if probe is None or probe.returncode != 0:
        pytest.skip("Requires the .NET SDK pinned in global.json")
    built = tmp_path / "build"
    subprocess.run(["dotnet", "build", str(AUDIT_PROJECT), "-c", "Release", "-o", str(built)], check=True, cwd=REPO_ROOT)
    subject = tmp_path / "content"
    subject.mkdir()
    shutil.copyfile(built / "Sts2Rl.PeAudit.dll", subject / "Sts2Rl.PeAudit.dll")  # itself uses System.IO.File
    result = subprocess.run(["dotnet", str(built / "Sts2Rl.PeAudit.dll"), str(subject)], capture_output=True, text=True)
    assert result.returncode == 1 and "System.IO.File" in result.stderr
    (subject / "Sts2Rl.PeAudit.dll").write_bytes((REPO_ROOT / "README.md").read_bytes())
    result = subprocess.run(["dotnet", str(built / "Sts2Rl.PeAudit.dll"), str(subject)], capture_output=True, text=True)
    assert result.returncode != 0


def test_launch_local_coop_builds_expected_2p_and_4p_specs(tmp_path: Path) -> None:
    import launch_local_coop as coop

    fake_exe = tmp_path / "SlayTheSpire2.exe"
    fake_exe.write_bytes(b"MZ")
    assert coop.find_game_exe(tmp_path) == fake_exe.resolve()

    specs_2p = coop.build_launch_specs(
        fake_exe, players=2, host_mode="host_standard", use_steam=False,
        position_windows=True, step_x=960, step_y=540, client_id_base=1000,
    )
    assert len(specs_2p) == 2
    assert specs_2p[0][1] == [str(fake_exe), "--force-steam=off", "--fastmp", "host_standard", "-wpos", "0", "0"]
    assert specs_2p[0][2] == {}
    assert specs_2p[1][1] == [str(fake_exe), "--force-steam=off", "--fastmp", "join", "--clientId", "1000", "-wpos", "960", "0"]

    assert coop._netstat_has_udp_port("  UDP    0.0.0.0:33771          *:*                                    12345\n", 33771)
    assert coop._netstat_has_udp_port("  UDP    [::]:33771             *:*                                    12345\n", 33771)
    assert not coop._netstat_has_udp_port("  UDP    0.0.0.0:337710         *:*                                    12345\n", 33771)

    specs_steam = coop.build_launch_specs(
        fake_exe, players=4, host_mode="load", use_steam=True,
        position_windows=False, step_x=960, step_y=540, client_id_base=2000,
    )
    assert len(specs_steam) == 4
    assert specs_steam[0][1] == [str(fake_exe), "--fastmp", "load"]
    assert specs_steam[0][2] == {"SteamAppId": "2868840"}
    assert [spec[1][-1] for spec in specs_steam[1:]] == ["2000", "2001", "2002"]

    if coop.IS_WSL:
        wsl_env = coop._with_wslenv({"SteamAppId": "2868840"}, base_wslenv="FOO/p")
        assert wsl_env["WSLENV"] == "FOO/p:SteamAppId"
