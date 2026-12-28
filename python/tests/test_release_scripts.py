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

    release.main(["--version", "9.9.9-rc.1", "--push", "--dry-run", "--skip-git-checks"])
    default = capsys.readouterr().out
    assert not any(step in default for step in ("ModUploader", "sync_workshop_i18n", "visibility"))
    release.main(["--version", "9.9.9-rc.1", "--push", "--dry-run", "--skip-git-checks", "--workshop"])
    assert "ModUploader" in capsys.readouterr().out


def test_workshop_only_runs_upload_and_i18n_without_git(capsys: pytest.CaptureFixture[str]) -> None:
    import release

    release.main(["--workshop-only", "--dry-run"])
    out = capsys.readouterr().out
    assert "ModUploader.exe" in out
    assert "sync_workshop_i18n.py" in out
    assert "git push" not in out


def test_find_wsl_cmd_exe_falls_back_to_mounted_drive(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import release_common

    monkeypatch.setattr(release_common.shutil, "which", lambda _name: None)
    cmd = tmp_path / "c" / "Windows" / "System32" / "cmd.exe"
    cmd.parent.mkdir(parents=True)
    cmd.write_bytes(b"")
    assert release_common._find_wsl_cmd_exe(tmp_path) == cmd


def test_release_requires_a_pushed_main_with_green_ci(monkeypatch: pytest.MonkeyPatch) -> None:
    import release

    state = {"branch": "main", "remote": "abc", "conclusion": "success"}

    def fake_capture(command: list[str], **_kwargs) -> str:
        if command[:2] == ["git", "rev-parse"]:
            return state["branch"] if "--abbrev-ref" in command else "abc"
        if command[:2] == ["git", "ls-remote"]:
            return f"{state['remote']}\trefs/heads/main\n"
        return json.dumps([{"status": "completed", "conclusion": state["conclusion"]}])

    monkeypatch.setattr(release, "capture", fake_capture)
    assert release.git_problems() == []
    for key, bad, expected in (
        ("conclusion", "failure", "CI"), ("remote", "def", "origin/main"), ("branch", "topic", "topic")
    ):
        state[key] = bad
        assert expected in release.git_problems()[0]


def test_failed_packaging_leaves_no_tag_and_restores_the_version(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import release
    from release_common import ScriptError

    manifest, workshop = tmp_path / "manifest.json", tmp_path / "workshop.json"
    manifest.write_text('{"version": "1.0.0"}', encoding="utf-8")
    workshop.write_text('{"visibility": "public"}', encoding="utf-8")
    ran: list[list] = []
    monkeypatch.setattr(release, "MANIFEST", manifest)
    monkeypatch.setattr(release, "WORKSHOP_JSON", workshop)
    monkeypatch.setattr(release, "capture", lambda *_args, **_kwargs: "")
    monkeypatch.setattr(release, "run", lambda command, **_: ran.append(command))
    monkeypatch.setattr(release, "release_note_problems", lambda _version: [])

    def broken_build(*_args) -> None:
        assert json.loads(manifest.read_text(encoding="utf-8"))["version"] == "9.9.9-rc.1"
        raise ScriptError("build failed")

    monkeypatch.setattr(release.package_player_mod, "package_archived_release", broken_build)
    with pytest.raises(ScriptError, match="build failed"):
        release.main(["--version", "9.9.9-rc.1", "--push", "--skip-git-checks"])
    assert ran == []
    assert manifest.read_text(encoding="utf-8") == '{"version": "1.0.0"}'


def test_release_archives_the_models_it_ships(tmp_path: Path) -> None:
    from sts2_export.model_release import archive_release, file_sha256, load_release

    run_dir = tmp_path / "runs" / "coop"
    (run_dir / "ckpt").mkdir(parents=True)
    (run_dir / "configs").mkdir()
    best = run_dir / "ckpt" / "best.pt"
    best.write_bytes(b"released weights")
    (run_dir / "configs" / "old.json").write_text("used", encoding="utf-8")
    (run_dir / "configs" / "new.json").write_text("prepared later", encoding="utf-8")
    (run_dir / "config_history.jsonl").write_text(
        "".join(json.dumps({"event": "config_prepared", "t": t, "config_hash": name}) + "\n"
                for t, name in ((0, "old"), (best.stat().st_mtime + 60, "new"))),
        encoding="utf-8",
    )
    pin = tmp_path / "universal_release.json"
    pin.write_text(json.dumps({"sha256": "pinned"}), encoding="utf-8")
    release = {
        "coop": {"checkpoint": str(best), "sha256": file_sha256(best), "updates": 7},
        "coop_2p": None,
    }

    archived = archive_release(release, tmp_path / "models", "v1.0.0", pin)
    best.write_bytes(b"the next best model")

    copy = Path(load_release(archived, tmp_path, pin)["coop"]["checkpoint"])
    assert copy.read_bytes() == b"released weights"
    assert (copy.parent / "config.json").read_text(encoding="utf-8") == "used"


@pytest.mark.parametrize("skipped", ["--no-workshop", "--no-i18n"])
def test_release_stops_before_tagging_without_cmd_exe(monkeypatch: pytest.MonkeyPatch, skipped: str) -> None:
    import release
    import release_common

    def must_not_run(*_args, **_kwargs):
        raise AssertionError("release went past the preflight")

    monkeypatch.setattr(release, "IS_WSL", True)
    monkeypatch.setattr(release_common, "_find_wsl_cmd_exe", lambda: None)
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


def test_check_teammate_compat_validates_host_and_catches_addon_drift(tmp_path: Path) -> None:
    import check_teammate_compat as compat

    assert compat.check_host_contracts(REPO_ROOT) == []
    assert compat.semver_gte("0.3.4", "0.3.4")
    assert compat.semver_gte("0.3.4", "0.3.4-rc.2")
    assert not compat.semver_gte("0.3.4-rc.2", "0.3.4")

    # Build a synthetic valid Teammate checkout and verify pass + targeted failure detection.
    tm = tmp_path / "tm"
    src = tm / "src/Sts2AiTeammate"
    src.mkdir(parents=True)
    host_manifest = json.loads((REPO_ROOT / "src/Sts2Rl.PlayerMod/Sts2AiAutoPlay.json").read_text(encoding="utf-8"))
    (src / "Sts2AiTeammate.json").write_text(json.dumps({
        "id": "Sts2AiTeammate",
        "version": "0.1.1",
        "min_game_version": host_manifest["min_game_version"],
        "dependencies": [{"id": "Sts2AiAutoPlay", "min_version": host_manifest["version"]}],
    }), encoding="utf-8")
    (src / "Sts2AiTeammate.csproj").write_text(
        "<Project><ItemGroup>"
        '<ProjectReference Include="x\\Sts2Rl.Inference.csproj"><Private>false</Private></ProjectReference>'
        '<ProjectReference Include="x\\Sts2Rl.SpireObs.csproj"><Private>false</Private></ProjectReference>'
        "</ItemGroup></Project>",
        encoding="utf-8",
    )
    (src / "AiTeammateMod.cs").write_text(
        "EnsureObsHooksInstalled(); RegisterRunContextProvider(); HudExtensionRegistry.Register(this);",
        encoding="utf-8",
    )
    errors, _ = compat.check_teammate_repo(tm, repo_root=REPO_ROOT)
    assert errors == []

    # Referencing a non-existent core API symbol must be caught statically.
    (src / "AiTeammateMod.cs").write_text(
        "EnsureObsHooksInstalled(); RegisterRunContextProvider(); HudExtensionRegistry.Register(this); "
        "SpireObsBridge.DeletedMethodName();",
        encoding="utf-8",
    )
    api_errors, _ = compat.check_teammate_repo(tm, repo_root=REPO_ROOT)
    assert any("DeletedMethodName" in e for e in api_errors)

    # Missing <Private>false</Private> or incompatible min_version must fail.
    (src / "Sts2AiTeammate.csproj").write_text(
        "<Project><ItemGroup>"
        '<ProjectReference Include="x\\Sts2Rl.Inference.csproj" />'
        '<ProjectReference Include="x\\Sts2Rl.SpireObs.csproj"><Private>false</Private></ProjectReference>'
        "</ItemGroup></Project>",
        encoding="utf-8",
    )
    (src / "Sts2AiTeammate.json").write_text(json.dumps({
        "id": "Sts2AiTeammate",
        "version": "0.1.1",
        "min_game_version": host_manifest["min_game_version"],
        "dependencies": [{"id": "Sts2AiAutoPlay", "min_version": "9.9.9"}],
    }), encoding="utf-8")
    bad_errors, _ = compat.check_teammate_repo(tm, repo_root=REPO_ROOT)
    assert any("Version mismatch" in e for e in bad_errors)
    assert any("Private>false" in e for e in bad_errors)

