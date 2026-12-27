#!/usr/bin/env python3
"""Launch 2–4 local Slay the Spire 2 windows connected via native ENet loopback (--fastmp).

Works on Windows 11 and WSL2 without needing Steam friends. Uses Steam saves by default
(sets SteamAppId=2868840 and propagates it through WSLENV on WSL2); pass --no-steam for
--force-steam=off.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

from release_common import (
    IS_WINDOWS, IS_WSL, REPO_ROOT, ScriptError, _prepare_command, capture, run_script,
)

STEAM_APP_ID = "2868840"
ENET_PORT = 33771
GAME_EXE = "SlayTheSpire2.exe"
DEFAULT_CLIENT_ID_BASE = 1000
VALID_HOST_MODES = ("host_standard", "host_blitz", "host_daily", "host_dread", "host_custom", "load", "host")


def _to_host_path(win_path: str) -> Path | None:
    cleaned = win_path.strip().strip('"').replace("\\\\", "\\").replace("/", "\\")
    if not cleaned:
        return None
    if IS_WINDOWS:
        return Path(cleaned)
    if IS_WSL:
        converted = capture(["wslpath", "-u", cleaned])
        if converted:
            return Path(converted.strip())
    return None


def _wsl_windows_drives() -> list[Path]:
    """Discover mounted Windows drive roots in WSL from /proc/mounts without hardcoding drive paths."""
    mounts = Path("/proc/mounts")
    if not IS_WSL or not mounts.is_file():
        return []
    drives: list[Path] = []
    for line in mounts.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if len(parts) < 4:
            continue
        source, target, fstype, options = parts[0], parts[1], parts[2], parts[3]
        if fstype != "drvfs" and "aname=drvfs" not in options:
            continue
        if re.fullmatch(r"[A-Za-z]:(?:\\|\\134)", source):
            mount_path = Path(target.replace(r"\040", " "))
            if mount_path.is_dir() and mount_path not in drives:
                drives.append(mount_path)
    return drives


def _find_system_exe(name: str) -> str | None:
    found = shutil.which(name) or shutil.which(name.removesuffix(".exe"))
    if found:
        return found
    for drive in _wsl_windows_drives():
        candidate = drive / "Windows" / "System32" / name
        if candidate.is_file():
            return str(candidate)
    return None


def _netstat_has_udp_port(output: str, port: int) -> bool:
    pattern = re.compile(rf"^\s*UDP\s+\S+:{port}\s", re.IGNORECASE | re.MULTILINE)
    return pattern.search(output) is not None


def _wait_for_enet_host(port: int, timeout_s: float, fallback_delay_s: float) -> None:
    netstat = _find_system_exe("netstat.exe")
    if not netstat:
        if fallback_delay_s > 0:
            print(f"Waiting {fallback_delay_s:.1f}s for P1 ENet host to open lobby...")
            time.sleep(fallback_delay_s)
        return
    cwd = Path(netstat).parent if IS_WSL else REPO_ROOT
    print(f"Waiting for P1 ENet host to listen on UDP :{port} (timeout {timeout_s:.0f}s)...")
    deadline = time.monotonic() + max(1.0, timeout_s)
    while time.monotonic() < deadline:
        out = capture([netstat, "-ano", "-p", "UDP"], cwd=cwd)
        if out and _netstat_has_udp_port(out, port):
            time.sleep(0.5)
            print(f"P1 ENet host is ready on UDP :{port}.")
            return
        time.sleep(0.5)
    raise ScriptError(
        f"Timed out after {timeout_s:.0f}s waiting for P1 to listen on UDP :{port}. "
        "Close any stuck game window or pass a larger --host-timeout."
    )


def _query_steam_root() -> Path | None:
    reg = _find_system_exe("reg.exe")
    if not reg:
        return None
    cwd = Path(reg).parent if IS_WSL else REPO_ROOT
    out = capture([reg, "query", r"HKCU\Software\Valve\Steam", "/v", "SteamPath"], cwd=cwd)
    if not out:
        return None
    for line in out.splitlines():
        if "SteamPath" in line:
            parts = re.split(r"\s{2,}", line.strip(), maxsplit=2)
            if len(parts) == 3:
                return _to_host_path(parts[2])
    return None


def _steam_libraries(steam_root: Path) -> list[Path]:
    libraries = [steam_root]
    vdf = steam_root / "steamapps" / "libraryfolders.vdf"
    if vdf.is_file():
        text = vdf.read_text(encoding="utf-8", errors="ignore")
        for match in re.finditer(r'"path"\s+"([^"]+)"', text):
            lib = _to_host_path(match.group(1))
            if lib and lib not in libraries:
                libraries.append(lib)
    return libraries


def find_game_exe(explicit_dir: Path | None) -> Path:
    if explicit_dir:
        candidate = explicit_dir if explicit_dir.name.lower() == GAME_EXE.lower() else explicit_dir / GAME_EXE
        if candidate.is_file():
            return candidate.resolve()
        raise ScriptError(f"{GAME_EXE} not found at: {candidate}")

    env_dir = os.environ.get("STS2_GAME_DIR", "").strip()
    if env_dir:
        candidate = Path(env_dir)
        if candidate.is_dir():
            candidate = candidate / GAME_EXE
        if candidate.is_file():
            return candidate.resolve()

    if IS_WINDOWS or IS_WSL:
        steam_root = _query_steam_root()
        if steam_root:
            for lib in _steam_libraries(steam_root):
                candidate = lib / "steamapps" / "common" / "Slay the Spire 2" / GAME_EXE
                if candidate.is_file():
                    return candidate
        for drive in _wsl_windows_drives():
            for rel in (
                Path("Program Files (x86)") / "Steam",
                Path("Program Files") / "Steam",
                Path("SteamLibrary"),
                Path("Steam"),
            ):
                candidate = drive / rel / "steamapps" / "common" / "Slay the Spire 2" / GAME_EXE
                if candidate.is_file():
                    return candidate

    raise ScriptError(
        f"Could not auto-detect {GAME_EXE}. Pass --game-dir <folder> or set STS2_GAME_DIR."
    )


def window_positions(players: int, step_x: int, step_y: int) -> list[tuple[int, int]]:
    grid = [
        (0, 0),
        (step_x, 0),
        (0, step_y),
        (step_x, step_y),
    ]
    return grid[:players]


def _with_wslenv(env: dict[str, str], base_wslenv: str | None = None) -> dict[str, str]:
    if not IS_WSL or not env:
        return dict(env)
    merged = dict(env)
    existing = os.environ.get("WSLENV", "") if base_wslenv is None else base_wslenv
    entries = [part for part in existing.split(":") if part]
    existing_keys = {part.split("/", 1)[0] for part in entries}
    for key in env:
        if key not in existing_keys:
            entries.append(key)
    merged["WSLENV"] = ":".join(entries)
    return merged


def build_launch_specs(
    exe: Path,
    *,
    players: int,
    host_mode: str,
    use_steam: bool,
    position_windows: bool,
    step_x: int,
    step_y: int,
    client_id_base: int,
) -> list[tuple[str, list[str], dict[str, str]]]:
    positions = window_positions(players, step_x, step_y)
    base_env = {"SteamAppId": STEAM_APP_ID} if use_steam else {}
    specs: list[tuple[str, list[str], dict[str, str]]] = []
    for idx in range(players):
        cmd = [str(exe)]
        if not use_steam:
            cmd.append("--force-steam=off")
        if idx == 0:
            label = f"P1 ({host_mode})"
            cmd.extend(["--fastmp", host_mode])
        else:
            client_id = client_id_base + idx - 1
            label = f"P{idx + 1} (join clientId={client_id})"
            cmd.extend(["--fastmp", "join", "--clientId", str(client_id)])
        if position_windows:
            x, y = positions[idx]
            cmd.extend(["-wpos", str(x), str(y)])
        specs.append((label, cmd, base_env))
    return specs


def spawn_window(cmd: list[str], *, cwd: Path, env: dict[str, str]) -> subprocess.Popen[bytes]:
    args, merged_env = _prepare_command(cmd, _with_wslenv(env))
    kwargs: dict[str, object] = {
        "cwd": cwd,
        "env": merged_env,
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
    }
    if IS_WINDOWS:
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
    else:
        kwargs["start_new_session"] = True
    try:
        return subprocess.Popen(args, **kwargs)  # type: ignore[arg-type]
    except FileNotFoundError as exc:
        raise ScriptError(f"Failed to launch {args[0]}") from exc


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--players", "-p", type=int, choices=(2, 3, 4), default=2,
                        help="Number of local windows to launch (default: 2).")
    parser.add_argument("--mode", choices=VALID_HOST_MODES, default="host_standard",
                        help="Host fastmp mode for P1 (default: host_standard auto-creates Standard lobby; 'load' loads co-op save; 'host' stops at multiplayer menu).")
    parser.add_argument("--host-timeout", type=float, default=90.0,
                        help="Max seconds to wait for P1 to bind ENet UDP port 33771 before launching clients (default: 90).")
    parser.add_argument("--delay", type=float, default=5.0,
                        help="Fallback wait seconds if netstat.exe is unavailable (default: 5.0).")
    parser.add_argument("--client-delay", type=float, default=1.0,
                        help="Seconds between launching each client window (default: 1.0).")
    parser.add_argument("--game-dir", type=Path,
                        help="Folder containing SlayTheSpire2.exe (auto-detected from Steam if omitted).")
    parser.add_argument("--no-steam", dest="use_steam", action="store_false",
                        help="Skip Steam initialization (--force-steam=off) and use the non-Steam local save.")
    parser.set_defaults(use_steam=True)
    parser.add_argument("--no-wpos", action="store_true",
                        help="Do not pass -wpos X Y window placement flags.")
    parser.add_argument("--step-x", type=int, default=960,
                        help="Horizontal window spacing in pixels for -wpos (default: 960).")
    parser.add_argument("--step-y", type=int, default=540,
                        help="Vertical window spacing in pixels for -wpos (default: 540).")
    parser.add_argument("--client-id-base", type=int, default=DEFAULT_CLIENT_ID_BASE,
                        help="Starting --clientId for P2..P4 (default: 1000).")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the resolved commands without launching the game.")
    args = parser.parse_args(argv)

    if not (IS_WINDOWS or IS_WSL) and not args.dry_run:
        raise ScriptError("Launching Windows SlayTheSpire2.exe requires Windows or WSL2.")

    exe = find_game_exe(args.game_dir)
    specs = build_launch_specs(
        exe,
        players=args.players,
        host_mode=args.mode,
        use_steam=args.use_steam,
        position_windows=not args.no_wpos,
        step_x=args.step_x,
        step_y=args.step_y,
        client_id_base=args.client_id_base,
    )

    print(f"Game executable: {exe}")
    print(f"Launching {args.players}P local ENet co-op ({'Steam enabled' if args.use_steam else '--force-steam=off'})...")

    for idx, (label, cmd, env) in enumerate(specs):
        env_prefix = " ".join(f"{k}={v}" for k, v in env.items())
        printable = f"{env_prefix} {' '.join(cmd)}".strip()
        if args.dry_run:
            print(f"[DRY-RUN] {label}: {printable}")
            continue
        if idx == 1:
            _wait_for_enet_host(ENET_PORT, args.host_timeout, args.delay)
        elif idx > 1 and args.client_delay > 0:
            time.sleep(args.client_delay)
        proc = spawn_window(cmd, cwd=exe.parent, env=env)
        print(f"Started {label} (pid={proc.pid})")

    if not args.dry_run:
        print("All windows launched. Close the game windows directly when finished.")


if __name__ == "__main__":
    run_script(main)
