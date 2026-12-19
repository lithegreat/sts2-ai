"""Isolated worker directory preparation and subprocess launch helpers."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from .win32_proc import CREATE_NO_WINDOW, JobObject

REAL_SETTINGS = Path(r"C:\Users\lithe\AppData\Roaming\SlayTheSpire2\steam\76561199028656798\settings.save")
WORKSPACE = Path(r"D:\ss_ai")
DEFAULT_RUNTIME = WORKSPACE / "runtime"
DEFAULT_GAME_ROOT = DEFAULT_RUNTIME / "game"
DEFAULT_WORKERS_ROOT = DEFAULT_RUNTIME / "workers"
DEFAULT_HEADLESS_HOST_EXE = (
    WORKSPACE / "src" / "Sts2Rl.HeadlessHost" / "bin" / "Release" / "net9.0" / "Sts2Rl.HeadlessHost.exe"
)
DEFAULT_HEADLESS_GAME_DIR = WORKSPACE / "third_party" / "spirenet" / "host" / "game"


@dataclass
class WorkerPaths:
    worker_id: int
    root: Path
    roaming: Path
    local: Path
    temp: Path
    userprofile: Path
    settings: Path
    bridge_log: Path
    bridge_port: Path
    stdout_log: Path

    @property
    def godot_log(self) -> Path:
        return self.roaming / "SlayTheSpire2" / "logs" / "godot.log"

    @property
    def game_user_dir(self) -> Path:
        return self.roaming / "SlayTheSpire2"


def worker_paths(worker_id: int, workers_root: Path = DEFAULT_WORKERS_ROOT) -> WorkerPaths:
    root = workers_root / f"worker_{worker_id}"
    roaming = root / "AppData" / "Roaming"
    return WorkerPaths(
        worker_id=worker_id,
        root=root,
        roaming=roaming,
        local=root / "AppData" / "Local",
        temp=root / "Temp",
        userprofile=root / "UserProfile",
        settings=roaming / "SlayTheSpire2" / "default" / "1" / "settings.save",
        bridge_log=root / "bridge.log",
        bridge_port=root / "bridge.port",
        stdout_log=root / "process_stdout.log",
    )


def write_isolated_settings(path: Path, *, fps_limit: int = 60, extra: Mapping[str, object] | None = None) -> None:
    source = json.loads(REAL_SETTINGS.read_text(encoding="utf-8"))
    source.update({
        "mod_settings": {"mods_enabled": True, "mod_list": []},
        "full_console": True,
        "fps_limit": int(fps_limit),
        "skip_intro_logo": True,
        "language": "eng",
        "volume_master": 0.0,
        "volume_bgm": 0.0,
        "volume_sfx": 0.0,
        "volume_ambience": 0.0,
    })
    if extra:
        source.update(extra)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(source, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")


def prepare_worker(
    worker_id: int,
    *,
    workers_root: Path = DEFAULT_WORKERS_ROOT,
    clean: bool = True,
    fps_limit: int = 60,
    settings_extra: Mapping[str, object] | None = None,
) -> WorkerPaths:
    paths = worker_paths(worker_id, workers_root)
    if clean and paths.root.exists():
        shutil.rmtree(paths.root)
    for d in (paths.roaming, paths.local, paths.temp, paths.userprofile, paths.game_user_dir):
        d.mkdir(parents=True, exist_ok=True)
    write_isolated_settings(paths.settings, fps_limit=fps_limit, extra=settings_extra)
    return paths


def prepare_headless_host_worker(
    worker_id: int,
    *,
    workers_root: Path = DEFAULT_WORKERS_ROOT,
    clean: bool = True,
) -> WorkerPaths:
    paths = worker_paths(worker_id, workers_root)
    if clean and paths.root.exists():
        shutil.rmtree(paths.root)
    paths.temp.mkdir(parents=True, exist_ok=True)
    return paths


def isolated_env(paths: WorkerPaths, *, parent_pid: int | None = None, watch_stdin: bool = True) -> dict[str, str]:
    env = dict(os.environ)
    env.update({
        "APPDATA": str(paths.roaming),
        "LOCALAPPDATA": str(paths.local),
        "TEMP": str(paths.temp),
        "TMP": str(paths.temp),
        "USERPROFILE": str(paths.userprofile),
        "HOME": str(paths.userprofile),
        "STS2RL_PARENT_PID": str(parent_pid if parent_pid is not None else os.getpid()),
        "STS2RL_WATCH_STDIN": "1" if watch_stdin else "0",
        "STS2RL_BRIDGE_LOG": str(paths.bridge_log),
        "STS2RL_BRIDGE_PORT_FILE": str(paths.bridge_port),
        "STS2RL_WORKER_ID": str(paths.worker_id),
    })
    return env


def launch_headless_host(
    paths: WorkerPaths,
    *,
    exe_path: Path = DEFAULT_HEADLESS_HOST_EXE,
    game_dir: Path = DEFAULT_HEADLESS_GAME_DIR,
    job: JobObject | None = None,
    parent_pid: int | None = None,
    watch_stdin: bool = True,
    use_stdio: bool = False,
    spire_obs_flags: int = 0,
    spire_vocab_dir: Path | None = None,
) -> tuple[subprocess.Popen[bytes], object]:
    if not exe_path.exists():
        raise FileNotFoundError(exe_path)
    if not (game_dir / "sts2.dll").exists():
        raise FileNotFoundError(game_dir / "sts2.dll")

    env = isolated_env(paths, parent_pid=parent_pid, watch_stdin=False if use_stdio else watch_stdin)
    # Low-memory .NET 9 GC profile (~140 MiB/worker); disable W^X dual-mapping to save commit.
    env.update({
        "SPIREHOST_GAME_DIR": str(game_dir),
        "DOTNET_gcServer": "0",
        "DOTNET_gcConcurrent": "0",
        "DOTNET_GCConserveMemory": "9",
        "DOTNET_PROCESSOR_COUNT": "1",
        "DOTNET_EnableDiagnostics": "0",
        "DOTNET_EnableWriteXorExecute": "0",
    })
    if spire_obs_flags > 0:
        # Never permit ResetFlag.HIDDEN (bit 10) across the fair-play boundary.
        env["STS2RL_SPIRE_OBS_FLAGS"] = str(int(spire_obs_flags) & ~(1 << 10))
        if spire_vocab_dir is not None:
            env["STS2RL_SPIRE_VOCAB_DIR"] = str(spire_vocab_dir)

    args = [str(exe_path), "--game-dir", str(game_dir)]
    if use_stdio:
        args.append("--stdio")
    paths.stdout_log.parent.mkdir(parents=True, exist_ok=True)
    stdout_file = open(paths.stdout_log, "wb")
    proc = subprocess.Popen(
        args,
        cwd=str(paths.root),
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE if use_stdio else stdout_file,
        stderr=stdout_file if use_stdio else subprocess.STDOUT,
        creationflags=CREATE_NO_WINDOW,
    )
    if job is not None:
        job.assign(int(proc._handle))  # type: ignore[attr-defined]
    return proc, stdout_file


def launch_worker(
    paths: WorkerPaths,
    *,
    game_root: Path = DEFAULT_GAME_ROOT,
    job: JobObject | None = None,
    extra_args: list[str] | None = None,
    fps_limit: int = 60,
    parent_pid: int | None = None,
    watch_stdin: bool = True,
) -> tuple[subprocess.Popen[bytes], object]:
    exe = game_root / "SlayTheSpire2.exe"
    if not exe.exists():
        raise FileNotFoundError(exe)
    env = isolated_env(paths, parent_pid=parent_pid, watch_stdin=watch_stdin)
    args = [
        str(exe),
        "--headless",
        "--force-steam=off",
        "--RiderTestRunner/Sts2RlDisableSentry",
        *(extra_args or []),
    ]
    paths.stdout_log.parent.mkdir(parents=True, exist_ok=True)
    stdout_file = open(paths.stdout_log, "wb")
    started = time.perf_counter()
    proc = subprocess.Popen(
        args,
        cwd=str(paths.root),
        env=env,
        stdin=subprocess.PIPE,
        stdout=stdout_file,
        stderr=subprocess.STDOUT,
        creationflags=CREATE_NO_WINDOW,
    )
    proc._sts2_started_perf = started  # type: ignore[attr-defined]
    proc._sts2_stdout_file = stdout_file  # type: ignore[attr-defined]
    if job is not None:
        try:
            job.assign(int(proc._handle))  # type: ignore[attr-defined]
        except Exception:
            proc.kill()
            stdout_file.close()
            raise
    return proc, stdout_file


def _tail(path: Path, limit: int = 1500) -> str:
    return path.read_text(encoding="utf-8", errors="replace")[-limit:] if path.exists() else "<missing>"


def wait_for_port(paths: WorkerPaths, proc: subprocess.Popen[bytes] | None = None, timeout: float = 60.0) -> int:
    deadline = time.perf_counter() + timeout
    last = ""
    while time.perf_counter() < deadline:
        if paths.bridge_port.exists():
            text = paths.bridge_port.read_text(encoding="utf-8").strip()
            if text.isdigit():
                return int(text)
            last = text
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(
                f"worker exited before IPC port file: rc={proc.returncode} "
                f"stdout={_tail(paths.stdout_log)} bridge={_tail(paths.bridge_log)}"
            )
        time.sleep(0.05)
    raise TimeoutError(
        f"timed out waiting for bridge port; last={last!r} "
        f"stdout={_tail(paths.stdout_log)} bridge={_tail(paths.bridge_log)}"
    )
