#!/usr/bin/env python3
"""Check upstream SpireNet and publish qualified co-op models as a GitHub Release."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from xml.sax.saxutils import escape

import package_player_mod
from release_common import (
    IS_WINDOWS, IS_WSL, REPO_ROOT, ScriptError, capture, data_path, make_zip, python_env, read_json, run,
    run_script, venv_python, windows_path, write_json,
)

UPSTREAM_FILE = REPO_ROOT / "schemas/spirenet/upstream_release.json"
STATE_FILE = REPO_ROOT / "artifacts/release_state.json"
LOG_DIR = REPO_ROOT / "artifacts/logs"
DAYS = ("Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday")


def log(message: str) -> None:
    line = f"[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] {message}"
    print(line)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with (LOG_DIR / "weekly_release.log").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def scheduled_command() -> tuple[str, list[str]]:
    """Program and arguments Windows Task Scheduler runs; from WSL it starts the distribution first."""
    script = str(Path(__file__).resolve())
    if not IS_WSL:
        return venv_python(), [script]
    # The task has no login shell, so hand over the folders of the tools this script calls.
    tools = [shutil.which(name) for name in ("dotnet", "gh", "git")]
    path = ":".join(dict.fromkeys([*(os.path.dirname(t) for t in tools if t), "/usr/bin", "/bin"]))
    distro = os.environ.get("WSL_DISTRO_NAME")
    if not distro:
        raise ScriptError("WSL_DISTRO_NAME is not set; run this from a WSL shell.")
    return "wsl.exe", ["-d", distro, "--cd", str(REPO_ROOT), "-e", "env", f"PATH={path}", venv_python(), script]


def task_xml(command: str, arguments: str, day: str, time_of_day: str) -> str:
    working_dir = "" if IS_WSL else f"<WorkingDirectory>{escape(str(REPO_ROOT))}</WorkingDirectory>"
    return f"""<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <RegistrationInfo><Description>Weekly SpireNet check and STS2 co-op model release.</Description></RegistrationInfo>
  <Triggers><CalendarTrigger>
    <StartBoundary>{dt.date.today():%Y-%m-%d}T{time_of_day}:00</StartBoundary>
    <ScheduleByWeek><DaysOfWeek><{day} /></DaysOfWeek><WeeksInterval>1</WeeksInterval></ScheduleByWeek>
  </CalendarTrigger></Triggers>
  <Settings>
    <StartWhenAvailable>true</StartWhenAvailable>
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
  </Settings>
  <Actions><Exec>
    <Command>{escape(command)}</Command>
    <Arguments>{escape(arguments)}</Arguments>
    {working_dir}
  </Exec></Actions>
</Task>
"""


def register_weekly_task(name: str, day: str, time_of_day: str) -> None:
    if IS_WINDOWS or IS_WSL:
        command, arguments = scheduled_command()
        # schtasks reads the XML from a Windows path; keep it on the Windows drive under WSL.
        folder = None
        if IS_WSL:
            temp = capture(["cmd.exe", "/d", "/c", "echo %TEMP%"], cwd=Path("/mnt/c"))
            folder = (capture(["wslpath", "-u", temp.strip()]) or "").strip() if temp else None
        with tempfile.TemporaryDirectory(dir=folder or None) as directory:
            xml = Path(directory) / "task.xml"
            xml.write_text(task_xml(command, subprocess.list2cmdline(arguments), day, time_of_day), encoding="utf-16")
            run(["schtasks.exe", "/Create", "/TN", name, "/XML", windows_path(xml), "/F"])
    else:
        hour, minute = (int(part) for part in time_of_day.split(":"))
        marker = f"# sts2-task:{name}"
        current = capture(["crontab", "-l"]) or ""
        lines = [line for line in current.splitlines() if not line.endswith(marker)]
        path = os.environ.get("PATH", "/usr/bin:/bin")
        entry = (f"{minute} {hour} * * {DAYS.index(day)} cd {shlex.quote(str(REPO_ROOT))} && "
                 f"PATH={shlex.quote(path)} {shlex.join([venv_python(), str(Path(__file__).resolve())])}")
        lines.append(f"{entry.replace('%', chr(92) + '%')} >/dev/null 2>&1 {marker}")
        if not shutil.which("crontab"):
            raise ScriptError(f"crontab is not installed. Add this line to your scheduler:\n{lines[-1]}")
        with tempfile.NamedTemporaryFile("w", suffix=".cron") as table:
            table.write("\n".join(lines) + "\n")
            table.flush()
            run(["crontab", table.name])
    print(f"Registered weekly task '{name}' ({day} at {time_of_day}).")


def check_upstream(upstream: dict) -> tuple[str, str]:
    """(integrated tag, latest upstream tag or "")."""
    integrated = str(upstream.get("integrated_tag", "v2.1"))
    repository = upstream.get("repository", "YuuLuo/spirenet")
    raw = capture(["gh", "api", f"repos/{repository}/releases/latest"])
    if not raw:
        log(f"[WARN] Could not query gh api repos/{repository}/releases/latest")
        return integrated, ""
    release = json.loads(raw)
    latest = str(release.get("tag_name", ""))
    if latest != integrated:
        log(f"[NEW SPIRENET MODEL] {repository} latest={latest} (integrated={integrated}) :: {release.get('name')}")
    else:
        log(f"SpireNet upstream is up to date ({integrated}).")
    return integrated, latest


def sha256(path: str) -> str:
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def summary(record: dict) -> str:
    return (f"{record['win_rate']:.1%} ({record['wins']}/{record['games']}, avg F{record['mean_floor']:.1f}, "
            f"u={record['updates']})")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip-github-release", action="store_true")
    parser.add_argument("--register-weekly-task", action="store_true")
    parser.add_argument("--task-name", default="Sts2Ai-WeeklySpireNetAndCoopRelease")
    parser.add_argument("--task-day", choices=DAYS, default="Sunday")
    parser.add_argument("--task-time", default="10:00")
    parser.add_argument("--min-coop-4p-wr", type=float, default=0.50)
    parser.add_argument("--min-coop-2p-wr", type=float, default=0.45)
    args = parser.parse_args(argv)

    if args.register_weekly_task:
        register_weekly_task(args.task_name, args.task_day, args.task_time)
        return

    log("=== Weekly SpireNet & Co-op Release Check ===")
    integrated, latest = check_upstream(read_json(UPSTREAM_FILE) if UPSTREAM_FILE.is_file() else {})

    # The co-op checkpoints packaging will ship, with their own blind-eval records.
    output = capture(
        [venv_python(), "-m", "sts2_rl.coop_gate", "--run-root", data_path("artifacts/runs")], env=python_env()
    )
    if output is None:
        raise ScriptError("sts2_rl.coop_gate failed (run it by hand to see why)")
    gate = json.loads(output)
    for note in gate["notes"]:
        log(f"[WARN] {note}")
    hashes: dict[str, str] = {}
    ready: dict[str, bool] = {}
    previous = read_json(STATE_FILE) if STATE_FILE.is_file() else {}
    for slot, key, minimum, label in (
        ("coop", "coop_4p_sha256", args.min_coop_4p_wr, "Co-op 4P/mixed best"),
        ("coop_2p", "coop_2p_sha256", args.min_coop_2p_wr, "Co-op 2P best"),
    ):
        record = gate.get(slot)
        hashes[key] = sha256(record["checkpoint"]) if record else ""
        ready[slot] = bool(record) and hashes[key] != previous.get(key, "") and record["win_rate"] >= minimum
        if record:
            log(f"{label}: {summary(record)}, hash={hashes[key][:12]}")

    if not args.force and not any(ready.values()):
        log("No new qualified co-op model to release (use --force to release anyway).")
        return

    stamp = f"{dt.datetime.now():%Y%m%d-%H%M}"
    tag = f"coop-models-{stamp}"
    archive = REPO_ROOT / f"dist/Sts2AiAutoPlay-{tag}.zip"
    if args.dry_run:
        log(f"[DRY-RUN] Would package -> {archive} and create GitHub Release '{tag}' "
            f"(new4p={ready['coop']}, new2p={ready['coop_2p']}, skipGH={args.skip_github_release}).")
        return

    log("Packaging Sts2AiAutoPlay with the latest co-op models...")
    package_player_mod.main(["--dtype", "fp16"])
    make_zip(package_player_mod.DEFAULT_OUT_DIR, archive)

    if not args.skip_github_release:
        status = f"(newer available: **{latest}**, pending parity port)" if latest not in ("", integrated) else "(up to date)"
        notes = [f"Automated weekly co-op model release ({stamp}).", "", "### Model Summary",
                 f"- Upstream SpireNet integrated: **{integrated}** {status}"]
        for slot, label in (("coop", "COOP.snm (3P/4P A10 blind best)"), ("coop_2p", "COOP_2P.snm (2P A10 blind best)")):
            if gate.get(slot):
                notes.append(f"- **{label}**: {summary(gate[slot])}")
        notes_file = LOG_DIR / f"release_notes_{tag}.md"
        notes_file.write_text("\n".join(notes) + "\n", encoding="utf-8")
        run(["gh", "release", "create", tag, archive, "--title", f"Sts2AiAutoPlay Co-op Models ({stamp})",
             "--notes-file", notes_file])
        log(f"Published GitHub Release: {tag}")

    write_json(STATE_FILE, {
        "last_release_tag": tag,
        "released_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        **hashes,
        "upstream_integrated_tag": integrated,
        "upstream_latest_seen_tag": latest,
    })
    log(f"Updated release state: {STATE_FILE}")


if __name__ == "__main__":
    run_script(main)
