"""Lightweight Steam Rich Presence companion for STS2 RL training.

Uses steam_api64.dll's flat C API directly via ctypes with STS2 AppID 2868840.
Only touches ISteamFriends Rich Presence (never Steam Cloud saves, stats, or
achievements) so isolated --force-steam=off training workers stay 100% safe.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import logging
import os
import signal
import threading
import time
from pathlib import Path
from typing import Sequence

from .spirenet_common import REPO_ROOT

logger = logging.getLogger(__name__)

STS2_STEAM_APP_ID = 2868840
DEFAULT_STEAM_API_DLL = REPO_ROOT / "runtime/game/data_sts2_windows_x86_64/steam_api64.dll"


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return True
    if os.name == "nt":
        SYNCHRONIZE = 0x00100000
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        handle = kernel32.OpenProcess(SYNCHRONIZE, False, pid)
        if not handle:
            return False
        try:
            WAIT_TIMEOUT = 0x00000102
            return kernel32.WaitForSingleObject(handle, 0) == WAIT_TIMEOUT
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _act_entry_for_floor(max_floor: int) -> str:
    if max_floor >= 34:
        return "GLORY"
    if max_floor >= 18:
        return "HIVE"
    return "OVERGROWTH"


def format_training_presence(
    *,
    ascension: int = 0,
    update: int = 0,
    mean_floor: float = 0.0,
    max_floor: int = 0,
    win_rate: float = 0.0,
    coop_players: int = 1,
    custom_tag: str = "AI训练中",
) -> tuple[str, str, str]:
    """Return concise, human-friendly (act_entry, ascension_detail, status_line) for Steam Friends."""
    if coop_players > 1:
        if ("多人" in custom_tag) or ("联机" in custom_tag) or ("角色" in custom_tag):
            mode_tag = custom_tag
        else:
            mode_tag = f"{coop_players}人{custom_tag}"
    else:
        mode_tag = custom_tag
    act_entry = _act_entry_for_floor(max_floor)
    total_floors = 46

    if update <= 0 and max_floor <= 0:
        detail = f"{ascension} · {mode_tag}"
        status_line = f"{mode_tag} · A{ascension}"
    elif win_rate > 0.0:
        wr_pct = int(round(win_rate * 100.0))
        detail = f"{ascension} · {mode_tag} · 胜{wr_pct}% · 均{mean_floor:.0f}/{total_floors}层"
        status_line = f"{mode_tag} · A{ascension} · 胜{wr_pct}% · 均{mean_floor:.0f}/{total_floors}层"
    else:
        detail = f"{ascension} · {mode_tag} · 均{mean_floor:.0f}/{total_floors}层"
        status_line = f"{mode_tag} · A{ascension} · 均{mean_floor:.0f}/{total_floors}层"

    return act_entry, detail, status_line


class SteamPresenceClient:
    """Thin ctypes wrapper around steam_api64.dll ISteamFriends Rich Presence."""

    def __init__(
        self,
        *,
        dll_path: Path = DEFAULT_STEAM_API_DLL,
        app_id: int = STS2_STEAM_APP_ID,
    ) -> None:
        self.dll_path = dll_path
        self.app_id = app_id
        self._dll: ctypes.CDLL | None = None
        self._friends_ptr: int = 0
        self._initialized = False

    @property
    def active(self) -> bool:
        return self._initialized

    def start(self) -> bool:
        if self._initialized:
            return True
        if not self.dll_path.exists():
            logger.warning("steam_api64.dll not found at %s; Steam presence disabled.", self.dll_path)
            return False

        os.environ["SteamAppId"] = str(self.app_id)
        os.environ["SteamGameId"] = str(self.app_id)

        try:
            dll = ctypes.CDLL(str(self.dll_path))
            dll.SteamAPI_InitFlat.argtypes = [ctypes.c_char_p]
            dll.SteamAPI_InitFlat.restype = ctypes.c_int
            dll.SteamAPI_RunCallbacks.argtypes = []
            dll.SteamAPI_RunCallbacks.restype = None
            dll.SteamAPI_Shutdown.argtypes = []
            dll.SteamAPI_Shutdown.restype = None
            dll.SteamAPI_SteamFriends_v017.argtypes = []
            dll.SteamAPI_SteamFriends_v017.restype = ctypes.c_void_p
            dll.SteamAPI_ISteamFriends_SetRichPresence.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_char_p,
            ]
            dll.SteamAPI_ISteamFriends_SetRichPresence.restype = ctypes.c_bool
            dll.SteamAPI_ISteamFriends_ClearRichPresence.argtypes = [ctypes.c_void_p]
            dll.SteamAPI_ISteamFriends_ClearRichPresence.restype = None

            err_buf = ctypes.create_string_buffer(1024)
            rc = dll.SteamAPI_InitFlat(err_buf)
            if rc != 0:
                msg = err_buf.value.decode("utf-8", "replace").strip()
                logger.warning("SteamAPI_InitFlat returned %d (%s); Steam presence disabled.", rc, msg)
                return False

            friends = dll.SteamAPI_SteamFriends_v017()
            if not friends:
                dll.SteamAPI_Shutdown()
                logger.warning("SteamAPI_SteamFriends_v017 returned null; Steam presence disabled.")
                return False

            self._dll = dll
            self._friends_ptr = int(friends)
            self._initialized = True
            logger.info("Steam presence connected (AppID=%d: Slay the Spire 2)", self.app_id)
            return True
        except Exception as exc:
            logger.warning("Failed to initialize Steam presence: %s", exc)
            return False

    def set_kv(self, key: str, value: str | None) -> bool:
        if not self._initialized or self._dll is None:
            return False
        key_b = key.encode("utf-8")
        val_b = value.encode("utf-8") if value is not None else None
        return bool(self._dll.SteamAPI_ISteamFriends_SetRichPresence(self._friends_ptr, key_b, val_b))

    def update_training_status(
        self,
        *,
        character: str = "IRONCLAD",
        ascension: int = 0,
        update: int = 0,
        mean_floor: float = 0.0,
        max_floor: int = 0,
        win_rate: float = 0.0,
        sps: float = 0.0,
        coop_players: int = 1,
        custom_tag: str = "AI训练中",
    ) -> None:
        del sps  # Kept in signature for caller compatibility; omitted from Steam Friends text for clarity.
        if not self._initialized or self._dll is None:
            return

        act_entry, detail, status_line = format_training_presence(
            ascension=ascension,
            update=update,
            mean_floor=mean_floor,
            max_floor=max_floor,
            win_rate=win_rate,
            coop_players=coop_players,
            custom_tag=custom_tag,
        )

        # Use STS2's registered #IN_RUN Steam Rich Presence token so friends see
        # "Playing Slay the Spire 2" + live AI progress cleanly inside %Ascension%.
        self.set_kv("Character", character.upper())
        self.set_kv("Act", act_entry)
        self.set_kv("Ascension", detail)
        self.set_kv("status", status_line)
        self.set_kv("steam_display", "#IN_RUN")
        self._dll.SteamAPI_RunCallbacks()

    def pump(self) -> None:
        if self._initialized and self._dll is not None:
            self._dll.SteamAPI_RunCallbacks()

    def close(self) -> None:
        if not self._initialized or self._dll is None:
            return
        try:
            self._dll.SteamAPI_ISteamFriends_ClearRichPresence(self._friends_ptr)
            self._dll.SteamAPI_RunCallbacks()
            self._dll.SteamAPI_Shutdown()
            logger.info("Steam presence disconnected cleanly.")
        except Exception:
            pass
        finally:
            self._initialized = False
            self._friends_ptr = 0
            self._dll = None


def _read_latest_metrics(metrics_path: Path) -> dict[str, object] | None:
    if not metrics_path.exists():
        return None
    try:
        with metrics_path.open("rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - 65536))
            chunk = fh.read().decode("utf-8", "replace")
        spirenet_update = 0
        for line in reversed(chunk.splitlines()):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "update" in obj and obj.get("event") != "eval":
                return obj
            if spirenet_update == 0 and obj.get("kind") == "learner" and "updates" in obj:
                spirenet_update = int(obj["updates"])
                break

        # SpireNet run fallback: derive rolling 100-episode stats from episodes.jsonl.
        episodes_path = metrics_path.parent / "episodes.jsonl"
        if episodes_path.exists():
            with episodes_path.open("rb") as efh:
                efh.seek(0, os.SEEK_END)
                esize = efh.tell()
                efh.seek(max(0, esize - 131072))
                echunk = efh.read().decode("utf-8", "replace")
            recent: list[dict[str, object]] = []
            for line in reversed(echunk.splitlines()):
                s = line.strip()
                if not s:
                    continue
                try:
                    ep = json.loads(s)
                except json.JSONDecodeError:
                    continue
                if "floor" in ep and "result" in ep:
                    src = str(ep.get("ep_source", "normal"))
                    if src != "normal":
                        continue
                    recent.append(ep)
                    if len(recent) >= 100:
                        break
            if recent:
                floors = [int(e.get("floor", 0)) for e in recent]
                wins = sum(1 for e in recent if str(e.get("result", "")).lower() == "win")
                return {
                    "update": spirenet_update or len(recent),
                    "mean_floor_100": sum(floors) / len(floors),
                    "max_floor_100": max(floors),
                    "win_rate_100": wins / len(recent),
                }
        if spirenet_update > 0:
            return {"update": spirenet_update, "mean_floor_100": 0.0, "max_floor_100": 0, "win_rate_100": 0.0}
    except Exception:
        return None
    return None


class SteamPresenceThread:
    """Background daemon thread for embedding Steam Rich Presence inside train.py."""

    def __init__(
        self,
        *,
        run_dir: Path,
        character: str,
        ascension: int,
        coop_players: int = 1,
        custom_tag: str = "AI训练中",
        poll_interval: float = 5.0,
    ) -> None:
        self.run_dir = run_dir
        self.character = character
        self.ascension = ascension
        self.coop_players = coop_players
        self.custom_tag = custom_tag
        self.poll_interval = poll_interval
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="sts2-steam-rp", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        client = SteamPresenceClient()
        if not client.start():
            return
        metrics_path = self.run_dir / "metrics.jsonl"
        try:
            client.update_training_status(
                character=self.character,
                ascension=self.ascension,
                coop_players=self.coop_players,
                custom_tag=self.custom_tag,
            )
            while not self._stop.wait(self.poll_interval):
                m = _read_latest_metrics(metrics_path)
                if m is not None:
                    client.update_training_status(
                        character=self.character,
                        ascension=self.ascension,
                        update=int(m.get("update", 0)),
                        mean_floor=float(m.get("mean_floor_100", 0.0)),
                        max_floor=int(m.get("max_floor_100", 0)),
                        win_rate=float(m.get("win_rate_100", 0.0)),
                        coop_players=self.coop_players,
                        custom_tag=self.custom_tag,
                    )
                else:
                    client.pump()
        finally:
            client.close()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Show STS2 AI training status in Steam Friends.")
    p.add_argument("--run-dir", type=Path, required=True, help="Active training run directory.")
    p.add_argument("--character", type=str, default="IRONCLAD")
    p.add_argument("--ascension", type=int, default=0)
    p.add_argument("--coop-players", type=int, default=1)
    p.add_argument("--tag", type=str, default="AI训练中")
    p.add_argument("--watch-pid", type=int, default=0, help="Auto-exit when this training PID exits.")
    p.add_argument("--poll-interval", type=float, default=5.0)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = build_arg_parser().parse_args(argv)

    # Auto-read character & ascension from config.json if present.
    cfg_path = args.run_dir / "config.json"
    character = args.character
    ascension = args.ascension
    if cfg_path.exists():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            if cfg.get("characters"):
                character = str(cfg["characters"][0])
            if "ascension" in cfg:
                ascension = int(cfg["ascension"])
        except Exception:
            pass

    stop = False

    def _on_sig(_s: int, _f: object) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, _on_sig)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _on_sig)

    client = SteamPresenceClient()
    if not client.start():
        return 1

    metrics_path = args.run_dir / "metrics.jsonl"
    try:
        while not stop:
            if args.watch_pid > 0 and not _is_pid_alive(args.watch_pid):
                logger.info("Watched training PID %d exited; closing Steam presence.", args.watch_pid)
                break
            m = _read_latest_metrics(metrics_path)
            if m is not None:
                client.update_training_status(
                    character=character,
                    ascension=ascension,
                    update=int(m.get("update", 0)),
                    mean_floor=float(m.get("mean_floor_100", 0.0)),
                    max_floor=int(m.get("max_floor_100", 0)),
                    win_rate=float(m.get("win_rate_100", 0.0)),
                    coop_players=args.coop_players,
                    custom_tag=args.tag,
                )
            else:
                client.update_training_status(
                    character=character,
                    ascension=ascension,
                    coop_players=args.coop_players,
                    custom_tag=args.tag,
                )
            deadline = time.monotonic() + args.poll_interval
            while not stop and time.monotonic() < deadline:
                client.pump()
                time.sleep(0.5)
    finally:
        client.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
