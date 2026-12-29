"""Shared helpers for the packaging and release scripts (Windows, WSL and Linux)."""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import zipfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

REPO_ROOT = Path(__file__).resolve().parents[1]
DOTNET_ENV = {"DOTNET_NOLOGO": "1", "DOTNET_CLI_TELEMETRY_OPTOUT": "1"}
IS_WINDOWS = sys.platform == "win32"
IS_WSL = sys.platform == "linux" and "microsoft" in platform.release().lower()


def versioned_change_note(version: str, note: str) -> str:
    """Workshop change notes start with the mod version."""
    tag = f"v{version}"
    if note.split("\n", 1)[0].strip() == tag:
        return note
    return f"{tag}\n{note}" if note else tag


class ScriptError(RuntimeError):
    """A failure with a message meant for the person running the script."""


def _wsl_interop_env() -> dict[str, str]:
    """Ensure WSL_INTEROP points to a live socket when running Windows executables from WSL."""
    if not IS_WSL or os.environ.get("WSL_INTEROP"):
        return {}
    sockets = sorted(
        (p for p in Path("/run/WSL").glob("*_interop") if not p.is_symlink()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    ) if Path("/run/WSL").is_dir() else []
    return {"WSL_INTEROP": str(sockets[0])} if sockets else {}


def _prepare_command(command: list[Any], env: dict[str, str] | None) -> tuple[list[str], dict[str, str]]:
    args = [str(part) for part in command]
    merged_env = {**os.environ, **DOTNET_ENV, **(env or {})}
    if IS_WSL and args and args[0].lower().endswith(".exe"):
        merged_env = {**_wsl_interop_env(), **merged_env}
        # Fall back to /init when systemd-binfmt clears the WSLInterop binfmt registration
        # (/init expects binfmt preserve-argv[0] layout: [/init, exe, argv0, arg1, ...]).
        if not any(Path("/proc/sys/fs/binfmt_misc").glob("WSLInterop*")) and Path("/init").is_file():
            args = ["/init", args[0], args[0], *args[1:]]
    return args, merged_env


def run(command: list[Any], *, cwd: Path = REPO_ROOT, env: dict[str, str] | None = None) -> None:
    args, merged_env = _prepare_command(command, env)
    try:
        code = subprocess.run(args, cwd=cwd, env=merged_env).returncode
    except FileNotFoundError as exc:
        raise ScriptError(f"Command not found: {args[0]}") from exc
    if code != 0:
        raise ScriptError(f"Command failed with exit code {code}: {' '.join(args)}")


def capture(command: list[Any], *, cwd: Path = REPO_ROOT, env: dict[str, str] | None = None) -> str | None:
    """Stdout of a command, or None when it is missing or fails."""
    args, merged_env = _prepare_command(command, env)
    try:
        done = subprocess.run(
            args, cwd=cwd, env=merged_env,
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
    except FileNotFoundError:
        return None
    return done.stdout if done.returncode == 0 else None


def main_checkout() -> Path:
    """The primary checkout, also when called from a git worktree."""
    common = capture(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"])
    return Path(common.strip()).parent if common else REPO_ROOT


def data_path(relative: str) -> Path:
    """An untracked path (venv, run artifacts); git worktrees fall back to the main checkout."""
    local = REPO_ROOT / relative
    if local.exists():
        return local
    main = main_checkout() / relative
    return main if main.exists() else local


def model_store() -> Path:
    """``models/`` of the training repository, by default checked out next to this one."""
    return Path(os.environ.get("STS2_MODEL_STORE") or main_checkout().parent / "sts2-ai-research" / "models")


def venv_python() -> str:
    python = data_path(".venv") / ("Scripts/python.exe" if IS_WINDOWS else "bin/python")
    return str(python) if python.exists() else sys.executable


def python_env() -> dict[str, str]:
    return {"PYTHONPATH": str(REPO_ROOT / "python"), "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def make_zip(source: Path, archive: Path) -> None:
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zipped:
        for file in sorted(source.rglob("*")):
            if file.is_file():
                zipped.write(file, file.relative_to(source).as_posix())
    print(f"Created archive: {archive} ({archive.stat().st_size / 2**20:.1f} MB)")


def windows_path(path: Path) -> str:
    """``path`` as a Windows program expects it."""
    if not IS_WSL:
        return str(path)
    converted = capture(["wslpath", "-w", path])
    if converted is None:
        raise ScriptError(f"wslpath could not convert {path}")
    return converted.strip()


def copy_files(source: Path, target: Path) -> None:
    """Copy contents only: metadata calls can fail on Windows drives mounted in WSL."""
    for file in source.rglob("*"):
        if file.is_file():
            destination = target / file.relative_to(source)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, destination)


def _find_wsl_cmd_exe(mnt_root: Path = Path("/mnt")) -> Path | None:
    """Locate cmd.exe on PATH or any mounted Windows drive when WSL interop PATH is stripped."""
    on_path = shutil.which("cmd.exe")
    if on_path:
        return Path(on_path)
    if mnt_root.is_dir():
        for drive in sorted(mnt_root.iterdir()):
            if len(drive.name) == 1 and drive.name.isalpha():
                candidate = drive / "Windows" / "System32" / "cmd.exe"
                if candidate.is_file():
                    return candidate
    return None


def windows_temp_dir() -> Path:
    """The Windows %TEMP% folder as seen from WSL."""
    cmd = _find_wsl_cmd_exe()
    if not cmd:
        raise ScriptError("cmd.exe not found on PATH or mounted Windows drives; enable Windows interop in WSL")
    # Start in a Windows-drive folder: cmd.exe rejects \\wsl.localhost working directories.
    temp = capture([cmd, "/d", "/c", "echo %TEMP%"], cwd=cmd.parent)
    converted = capture(["wslpath", "-u", temp.strip()]) if temp else None
    if not converted:
        raise ScriptError("Could not locate the Windows %TEMP% folder through cmd.exe")
    return Path(converted.strip())


@contextmanager
def windows_stage() -> Iterator[Path]:
    """A temporary folder on the Windows drive: Windows tools are unreliable on \\\\wsl.localhost paths."""
    stage = Path(tempfile.mkdtemp(prefix="sts2-release-", dir=windows_temp_dir()))
    try:
        yield stage
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def run_script(main: Any) -> None:
    for stream in (sys.stdout, sys.stderr):
        # Keep our output ordered with the child processes' and printable on any console code page.
        stream.reconfigure(line_buffering=True, errors="replace")
    try:
        main()
    except ScriptError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from None
