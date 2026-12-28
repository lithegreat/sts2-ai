"""Unattended Autopilot Supervisor for A10 4P Random-Role Co-op PPO Fine-Tuning.

Manages the full overnight self-improving loop around ``spire.train`` without restarting unless needed:
1. Live 4-stage curriculum via atomic ``sampling.json`` hot-reloads (polled every 30 s by spire.train):
   - Stage 1 (bootstrap_a0_a5_a10): dense +1.0 win signal across A0/A5/A10 & all 6 roles
   - Stage 2 (ramp_a5_a10_4p): 100% 4P squads (all 15 distinct + 6 duplicate-role combos), A5/A10 mix
   - Stage 3 (master_a10_4p_random): 100% A10, 100% 4P random-role squads
   - Stage 4 (hard_lineup_mining_100pct): dynamic inverse-win-rate weighting on weak 4P A10 squads
2. Periodic strict blind evaluation (disjoint eval seed domain >= 0x80000000, greedy EMA, random 4P A10)
   in a short-lived child process so VRAM is returned immediately after eval:
   - Auto-exports ``best_COOP.snm`` to the run directory and refreshes the release manifest
     (``artifacts/coop_release.json``) on every new best; the player mod folder is never written
   - Escalates to a 50-game certification blind eval once 20-game eval reaches >= 90%
   - Stops cleanly and writes ``GOAL_ACHIEVED.json`` when 50/50 (100.0%) A10 4P random-role is certified
3. Watchdog & idle-machine auto-upgrade:
   - Auto-restarts ``spire.train`` / ``spirenet_tb_bridge`` on crash or stall
   - Automatically upgrades ``lite`` (10 workers) -> ``full`` (32 workers) if other GPU training exits
     and free system RAM stays >= 13 GB for 3 consecutive minutes.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import random
import shutil
import signal
import statistics
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .coop_config import PROFILE_PRESET_MAP, resolve_preset_triad
from .coop_gate import publish_release
from .runtime_overrides import (
    RUNTIME_OVERRIDES_FILENAME,
    compute_closed_loop_overrides,
    write_runtime_overrides,
)
from .spirenet_common import (
    ALL_15_DISTINCT_2P,
    ALL_15_DISTINCT_4P,
    ALL_20_DISTINCT_3P,
    ALL_21_RANDOM_2P,
    ALL_21_RANDOM_4P,
    ALL_ROLES,
    DEFAULT_LOC_JSON as LOC_JSON,
    DEFAULT_RUN_ROOT,
    DUPLICATE_2P,
    DUPLICATE_3P,
    DUPLICATE_4P,
    EVAL_SEED_BASE,
    HOST_EXE,
    HOST_VOCAB_DIR,
    REPO_ROOT,
    SPIRENET_PY,
    SPIRENET_ROOT,
    default_real_host_config,
)

PAIRS_2P = ALL_15_DISTINCT_2P

# Periodic evals replay one fixed seed/lineup panel so checkpoints are compared on identical games.
EVAL_PANEL_SEED_OFFSET = 1

# With the trainer paused the GPU is free, so evals run wide and use a panel large enough to rank checkpoints
# (standard error ~3pp at 200 games vs ~6.5pp at 48).
PAUSED_EVAL_GAMES = 200
PAUSED_EVAL_WORKERS = 64

# Per-seat decision cap for blind eval (host limit = cap * n_seats -> 8k / 12k / 16k for 2P / 3P / 4P).
# Leaves >=2.5x headroom over historical normal wins (2P max ~7985, 3P ~4678, 4P ~5291) while cutting 4P
# infinite-loop tails by 3x compared to 12000 (48k total).
EVAL_MAX_DECISIONS_PER_SEAT = 4000

# --target-win-rate is confirmed on seeds outside the periodic panel, a fresh set per eval round.
TARGET_CONFIRM_SEED_OFFSET = 2000
EVAL_HOST_RAM_GB = 0.26
EVAL_RAM_RESERVE_GB = 3.0

# spire.train writes a final checkpoint on SIGINT; anything harder loses up to checkpoint_interval_s of updates.
GRACEFUL_STOP_TIMEOUT_S = 120.0

# v2: health statistics come from normal episodes only.
HEALTH_METRIC_VERSION = 2
HEALTHY_MAX_AGE_UPDATES = 240
KEEP_CRASH_CHECKPOINTS = 2


def _normal_episodes(episodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep completed normal episodes only: drop replays/forks and interrupted shutdown/lost/aborted runs."""
    return [
        e for e in episodes
        if e.get("ep_source") in (None, "normal") and e.get("result") in ("win", "loss")
    ]


def assess_training_health(
    episodes: list[dict[str, Any]],
    recent_learners: list[dict[str, Any]],
    state: dict[str, Any],
    *,
    latest_updates: int,
    uptime_s: float,
    healthy_exists: bool,
) -> dict[str, Any] | None:
    """Decide whether to snapshot or roll back; ``None`` while the window is too small to judge."""
    window = [
        e for e in _normal_episodes(episodes)
        if int(e.get("ascension", 10)) == 10
        and len(str(e.get("lineup", "")).split("+")) >= 2
        and e.get("result") in ("win", "loss")
    ][-80:]
    if len(window) < 60 or len(recent_learners) < 5:
        return None

    roll_floor = sum(float(e.get("floor", 0)) for e in window) / len(window)
    roll_wr = sum(1 for e in window if e.get("result") == "win") / len(window)
    die_act1 = sum(1 for e in window if int(e.get("floor", 0)) <= 16) / len(window)
    last5_kl = sum(float(r.get("approx_kl", 0.0)) for r in recent_learners[-5:]) / 5.0
    last5_comb_ent = sum(float(r.get("entropy_base_combat", 0.0)) for r in recent_learners[-5:]) / 5.0
    best_floor = float(state.get("best_healthy_floor", 0.0))
    best_wr = float(state.get("best_healthy_wr", 0.0))

    # A stale snapshot is refreshed under looser bars, so one lucky window cannot pin rollback far in the past.
    stale = latest_updates - int(state.get("last_healthy_save_u", -999)) >= HEALTHY_MAX_AGE_UPDATES
    near_peak = roll_wr >= max(0.15, best_wr - 0.04) and roll_floor >= best_floor - 1.0
    stale_refresh = stale and roll_wr >= 0.15 and roll_floor >= best_floor - 2.0
    snapshot = (
        die_act1 <= 0.22
        and last5_kl <= 0.009
        and uptime_s >= 240.0
        and (roll_wr >= best_wr or near_peak or stale_refresh or not healthy_exists)
    )

    # Only roll back on true catastrophic collapse (never on healthy high-WR or post-restart variance).
    floor_collapsed = best_floor >= 35.0 and roll_floor <= 28.5 and roll_wr < 0.05 and die_act1 >= 0.25
    kl_runaway = last5_kl >= 0.018 and last5_comb_ent >= 1.68
    rollback = (
        (floor_collapsed or kl_runaway)
        and uptime_s >= 360.0
        and healthy_exists
        and latest_updates - int(state.get("last_rollback_updates", -999)) >= 25
    )
    return {
        "roll_wr": roll_wr,
        "roll_floor": roll_floor,
        "die_act1": die_act1,
        "kl5": last5_kl,
        "comb_ent5": last5_comb_ent,
        "snapshot": snapshot,
        "stale_refresh": snapshot and stale_refresh and not (roll_wr >= best_wr or near_peak),
        "rollback": rollback,
    }


def _eval_panel_id(party_mode: str, games: int) -> str:
    return f"fixed{EVAL_PANEL_SEED_OFFSET}:{party_mode}:{games}"


def _exact_mcnemar_p(gained: int, lost: int) -> float:
    """Two-sided exact McNemar binomial p-value for discordant pairs (gained vs lost)."""
    n = gained + lost
    if n <= 0:
        return 1.0
    k = min(gained, lost)
    # Sum exact binomial tail P(X <= k) for X ~ Bin(n, 0.5), doubled and capped at 1.0.
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return round(min(1.0, 2.0 * tail), 4)


def compute_paired_eval_comparison(
    cur_details: list[dict[str, Any]],
    ref_details: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Pair fixed-panel blind eval outcomes by ``(seed, lineup)`` and compute McNemar stats overall and by party."""
    ref_map: dict[tuple[str, str], bool] = {}
    for d in ref_details:
        seed = str(d.get("seed", ""))
        lu = str(d.get("lineup", ""))
        if seed and lu:
            ref_map[(seed, lu)] = (d.get("result") == "win")
    if not ref_map:
        return None

    overall = {"paired": 0, "gained": 0, "lost": 0}
    by_party: dict[str, dict[str, int]] = {}
    for d in cur_details:
        key = (str(d.get("seed", "")), str(d.get("lineup", "")))
        if key not in ref_map:
            continue
        cur_win = (d.get("result") == "win")
        ref_win = ref_map[key]
        p_key = f"{len(key[1].split('+'))}p"
        bp = by_party.setdefault(p_key, {"paired": 0, "gained": 0, "lost": 0})
        overall["paired"] += 1
        bp["paired"] += 1
        if cur_win and not ref_win:
            overall["gained"] += 1
            bp["gained"] += 1
        elif ref_win and not cur_win:
            overall["lost"] += 1
            bp["lost"] += 1

    if overall["paired"] == 0:
        return None

    def _pack(c: dict[str, int]) -> dict[str, Any]:
        return {
            "paired": c["paired"],
            "gained": c["gained"],
            "lost": c["lost"],
            "net": c["gained"] - c["lost"],
            "p_value": _exact_mcnemar_p(c["gained"], c["lost"]),
        }

    return {
        **_pack(overall),
        "by_party": {k: _pack(v) for k, v in sorted(by_party.items())},
    }


def _eval_details_path(checkpoint: Path) -> Path:
    return checkpoint.with_suffix(".eval_details.json")


def _write_checkpoint_eval(checkpoint: Path, summary: dict[str, Any]) -> None:
    """Sidecar read by ``sts2_rl.coop_gate`` to rank checkpoints for packaging, plus paired details."""
    _atomic_write_json(checkpoint.with_suffix(".eval.json"), {k: v for k, v in summary.items() if k != "details"})
    details = summary.get("details")
    if isinstance(details, list) and details:
        _atomic_write_json(_eval_details_path(checkpoint), {"version": summary.get("version"), "details": details})


def _free_ram_gb() -> float:
    if sys.platform != "win32":
        try:
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                if line.startswith("MemAvailable:"):
                    kb = float(line.split()[1])
                    return kb / (1024.0 ** 2)
        except Exception:
            return 0.0
        return 0.0

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    stat = MEMORYSTATUSEX()
    stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
    return stat.ullAvailPhys / (1024.0 ** 3)


def _linux_proc_cmdlines() -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return out
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            raw = (entry / "cmdline").read_bytes()
            if not raw:
                continue
            cmd = raw.replace(b"\x00", b" ").decode("utf-8", errors="ignore").strip()
            out.append((int(entry.name), cmd))
        except Exception:
            continue
    return out


def _linux_stat_fields(pid: int) -> list[str]:
    """``/proc/<pid>/stat`` from the state field on (empty when the process is gone)."""
    try:
        stat = (Path("/proc") / str(pid) / "stat").read_text(encoding="utf-8", errors="ignore")
        return stat.rsplit(")", 1)[1].split()
    except (OSError, IndexError):
        return []


def _linux_alive(pid: int) -> bool:
    fields = _linux_stat_fields(pid)
    return bool(fields) and fields[0] != "Z"


def _linux_descendants(roots: list[int]) -> list[int]:
    children: dict[int, list[int]] = {}
    for pid, _ in _linux_proc_cmdlines():
        fields = _linux_stat_fields(pid)
        if len(fields) > 1:
            children.setdefault(int(fields[1]), []).append(pid)
    out: list[int] = []
    stack = list(roots)
    while stack:
        for pid in children.get(stack.pop(), []):
            if pid not in out:
                out.append(pid)
                stack.append(pid)
    return out


def eval_is_due(
    state: dict[str, Any],
    *,
    latest_updates: int,
    now: float,
    every_updates: int,
    interval_s: float,
    min_updates: int,
) -> bool:
    """The wall-clock trigger also needs ``min_updates`` of progress: the clock keeps running while training is down."""
    if latest_updates <= 0:
        return False
    progress = latest_updates - int(state["last_eval_updates"])
    if progress >= every_updates:
        return True
    return progress >= max(1, min_updates) and now - float(state["last_eval_time"]) >= interval_s


def _eval_workers_for_ram(workers: int, free_gb: float) -> int:
    return max(1, min(workers, max(4, int((free_gb - EVAL_RAM_RESERVE_GB) / EVAL_HOST_RAM_GB))))


def _job_party_size(job: Any) -> int:
    chars = getattr(job, "characters", None)
    if chars is not None:
        return len(chars)
    lu = str(getattr(job, "lineup", ""))
    return len(lu.split("+")) if lu else 0


def _order_eval_jobs_lpt(jobs: Sequence[Any]) -> list[Any]:
    """Longest-Processing-Time-first dispatch (4P -> 3P -> 2P) preserving exact panel membership.

    Running long 4P games first absorbs rare slow/capped episodes under full worker concurrency and
    primes large token/entity CUDA-graph buckets up front instead of leaving batch=1 stragglers at the tail.
    """
    return sorted(jobs, key=lambda j: -_job_party_size(j))


def _eval_actor_batch_params(workers: int) -> tuple[int, int, float]:
    """Return ``(max_batch, min_group, max_wait_ms)`` tuned for blind-eval concurrency."""
    max_batch = max(4, min(64, workers))
    if workers > 8:
        min_group = max(8, min(24, (workers * 3) // 8))
        max_wait_ms = 6.0
    else:
        min_group = max(1, workers // 4)
        max_wait_ms = 2.0
    return max_batch, min_group, max_wait_ms


def _popen_bg_kwargs() -> dict[str, Any]:
    if sys.platform == "win32":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | _NO_WINDOW}
    return {"start_new_session": True}


def _subproc_quiet_kwargs() -> dict[str, Any]:
    if sys.platform == "win32":
        return {"creationflags": _NO_WINDOW}
    return {}


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def prune_checkpoints(ckpt_dir: Path, keep_milestones: int) -> list[Path]:
    """Delete old periodic ``u<updates>.pt`` (``keep_milestones <= 0`` keeps all) and ``crash-u<updates>.pt`` files."""
    removed: list[Path] = []
    for prefix, keep in (("u", keep_milestones), ("crash-u", KEEP_CRASH_CHECKPOINTS)):
        if keep <= 0:
            continue
        # Newest by write time: a rollback rewinds the update counter.
        matches = sorted(
            (p for p in ckpt_dir.glob(f"{prefix}*.pt") if p.stem[len(prefix):].isdigit()),
            key=lambda p: p.stat().st_mtime,
        )
        removed += matches[:-keep]
    for path in removed:
        path.unlink(missing_ok=True)
    return removed


def _read_jsonl(path: Path, max_tail: int | None = None) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    if max_tail is None:
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    elif max_tail <= 0:
        return []
    else:
        # Reverse-seek chunked tail reader: avoids loading 200+ MB metrics.jsonl into RAM every 30s.
        chunk_size = 262_144
        chunks: list[bytes] = []
        newlines = 0
        with path.open("rb") as fh:
            fh.seek(0, os.SEEK_END)
            pos = fh.tell()
            while pos > 0 and newlines <= max_tail:
                read_len = min(chunk_size, pos)
                pos -= read_len
                fh.seek(pos)
                buf = fh.read(read_len)
                chunks.append(buf)
                newlines += buf.count(b"\n")
        raw = b"".join(reversed(chunks)).decode("utf-8", errors="ignore")
        lines = raw.splitlines()
        if pos > 0 and lines:
            # Drop the potentially truncated leading partial line when we didn't reach BOF.
            lines = lines[1:]
        if len(lines) > max_tail:
            lines = lines[-max_tail:]
    out: list[dict[str, Any]] = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def _other_gpu_training_running(current_run_name: str = "") -> bool:
    if sys.platform != "win32":
        for _, cmd in _linux_proc_cmdlines():
            if "spire.train" in cmd and (not current_run_name or current_run_name not in cmd):
                return True
        return False
    try:
        filter_clause = (
            f"$_.CommandLine -like '*spire.train*' -and $_.CommandLine -notlike '*{current_run_name}*'"
            if current_run_name
            else "$_.CommandLine -like '*spire.train*'"
        )
        out = subprocess.check_output(
            [
                "powershell.exe",
                "-NoProfile",
                "-Command",
                f"(Get-CimInstance Win32_Process | Where-Object {{ $_.Name -like 'python*' -and {filter_clause} }}).Count",
            ],
            text=True,
            timeout=10,
        ).strip()
        return int(out or "0") > 0
    except Exception:
        return True


def _spire_train_pids(run_name: str) -> list[int]:
    if sys.platform != "win32":
        return [pid for pid, cmd in _linux_proc_cmdlines() if "spire.train" in cmd and run_name in cmd]
    try:
        cmd = (
            f"(Get-CimInstance Win32_Process | Where-Object {{ $_.Name -like 'python*' -and "
            f"$_.CommandLine -like '*spire.train*' -and $_.CommandLine -like '*{run_name}*' }}).ProcessId"
        )
        out = subprocess.check_output(["powershell.exe", "-NoProfile", "-Command", cmd], text=True, timeout=10)
        return [int(x.strip()) for x in out.splitlines() if x.strip().isdigit()]
    except Exception:
        return []


def _tb_bridge_pids(run_name: str) -> list[int]:
    if sys.platform != "win32":
        return [pid for pid, cmd in _linux_proc_cmdlines() if "spirenet_tb_bridge" in cmd and run_name in cmd]
    try:
        cmd = (
            f"(Get-CimInstance Win32_Process | Where-Object {{ $_.Name -like 'python*' -and "
            f"$_.CommandLine -like '*spirenet_tb_bridge*' -and $_.CommandLine -like '*{run_name}*' }}).ProcessId"
        )
        out = subprocess.check_output(["powershell.exe", "-NoProfile", "-Command", cmd], text=True, timeout=10)
        return [int(x.strip()) for x in out.splitlines() if x.strip().isdigit()]
    except Exception:
        return []


_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _terminate_run_processes(run_name: str, grace_s: float = GRACEFUL_STOP_TIMEOUT_S) -> bool:
    """Stop the run's trainer and its hosts. True when the trainer exited by itself (final checkpoint written)."""
    if sys.platform != "win32":
        my_pid = os.getpid()
        cmdlines = [(pid, cmd) for pid, cmd in _linux_proc_cmdlines() if pid != my_pid and run_name in cmd]
        trainers = [pid for pid, cmd in cmdlines if "-m spire.train" in cmd]
        launchers = [pid for pid, cmd in cmdlines if "sts2_rl.spirenet_coop_finetune" in cmd]
        targets = list(dict.fromkeys([*launchers, *trainers, *_linux_descendants([*launchers, *trainers])]))

        def send(pids: list[int], sig: int) -> None:
            for pid in pids:
                try:
                    os.kill(pid, sig)
                except OSError:
                    pass

        send(trainers, signal.SIGINT)
        deadline = time.monotonic() + grace_s
        while any(_linux_alive(p) for p in trainers) and time.monotonic() < deadline:
            time.sleep(0.5)
        graceful = bool(trainers) and not any(_linux_alive(p) for p in trainers)
        for sig in (signal.SIGTERM, signal.SIGKILL):
            left = [p for p in targets if _linux_alive(p)]
            if not left:
                break
            send(left, sig)
            time.sleep(2.0)
        return graceful
    try:
        ps = (
            f"Get-CimInstance Win32_Process | Where-Object {{ "
            f"($_.Name -eq 'SpireHost.exe') -or "
            f"($_.Name -like 'python*' -and ($_.CommandLine -like '*spire.train*' -or $_.CommandLine -like '*spirenet_coop_finetune*') -and $_.CommandLine -like '*{run_name}*') "
            f"}} | ForEach-Object {{ Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }}"
        )
        subprocess.run(
            ["powershell.exe", "-NoProfile", "-Command", ps],
            timeout=20,
            check=False,
            creationflags=_NO_WINDOW,
        )
    except Exception:
        pass
    return False


def _probe_gpu_telemetry() -> dict[str, float]:
    """Query local NVIDIA GPU VRAM / util / memory-bandwidth / power via nvidia-smi (fail-safe)."""
    exe = shutil.which("nvidia-smi")
    if not exe and Path("/usr/lib/wsl/lib/nvidia-smi").is_file():
        exe = "/usr/lib/wsl/lib/nvidia-smi"
    if not exe:
        return {}
    try:
        res = subprocess.run(
            [
                exe,
                "--query-gpu=memory.used,memory.total,utilization.gpu,utilization.memory,power.draw,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        line = (res.stdout or "").strip().splitlines()[0] if res.returncode == 0 and res.stdout.strip() else ""
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 6:
            return {
                "vram_used_mb": float(parts[0]),
                "vram_total_mb": float(parts[1]),
                "gpu_util": float(parts[2]),
                "mem_util": float(parts[3]),
                "power_w": float(parts[4]),
                "temp_c": float(parts[5]),
            }
    except Exception:
        pass
    return {}


def _read_pswpout_kb() -> float | None:
    """Return cumulative Linux swap-out volume in KiB from ``/proc/vmstat`` (None on non-Linux)."""
    if not sys.platform.startswith("linux"):
        return None
    p = Path("/proc/vmstat")
    if not p.is_file():
        return None
    try:
        page_kb = os.sysconf("SC_PAGE_SIZE") / 1024.0
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.startswith("pswpout "):
                return float(line.split()[1]) * page_kb
    except Exception:
        pass
    return None


def assess_hardware_efficiency(
    *,
    gpu: Mapping[str, float],
    mem_avail_gb: float | None,
    pswpout_kb_s: float | None,
    recent_trains: Sequence[Mapping[str, Any]],
    recent_learners: Sequence[Mapping[str, Any]],
    state: dict[str, Any],
    uptime_s: float,
    now: float,
    streak_threshold: int = 4,
    cooldown_s: float = 1200.0,
) -> dict[str, Any]:
    """Detect sustained WDDM VRAM thrashing, host swap thrashing, or throughput collapse.

    Mutates ``state`` counters (``hw_degraded_streak``, ``hw_baseline_update_s``) and returns a
    structured diagnostic dict with ``restart=True`` once degradation persists for
    ``streak_threshold`` consecutive polls outside the post-launch warmup grace window.
    """
    if uptime_s < 360.0:
        state["hw_degraded_streak"] = 0
        return {"degraded": False, "restart": False, "reasons": [], "streak": 0}

    # Learn a per-incarnation steady-state sec/update baseline from post-warmup learner intervals.
    launch_t = float(state.get("last_launch_time", 0.0) or 0.0)
    post_l = [r for r in recent_learners if float(r.get("t", 0.0) or 0.0) > launch_t + 120.0]
    dts = [
        float(post_l[i]["t"]) - float(post_l[i - 1]["t"])
        for i in range(1, len(post_l))
        if 1.0 < (float(post_l[i]["t"]) - float(post_l[i - 1]["t"])) < 300.0
    ]
    recent_upd_s = statistics.median(dts[-5:]) if len(dts) >= 5 else None
    base_upd_s = state.get("hw_baseline_update_s")
    if base_upd_s is None and len(dts) >= 6:
        # Establish baseline once at least 6 post-warmup intervals have completed.
        base_upd_s = round(statistics.median(dts[:12]), 2)
        state["hw_baseline_update_s"] = base_upd_s

    reasons: list[str] = []
    v_used = float(gpu.get("vram_used_mb", 0.0) or 0.0)
    v_tot = float(gpu.get("vram_total_mb", 0.0) or 0.0)
    vram_ratio = (v_used / v_tot) if v_tot > 0.0 else 0.0

    latest_reserved_mb = next(
        (
            float(r["cuda_reserved_mb"])
            for r in reversed(recent_learners)
            if isinstance(r.get("cuda_reserved_mb"), (int, float))
        ),
        None,
    )
    trainer_vram_ratio = (
        (latest_reserved_mb / v_tot) if (v_tot > 0.0 and latest_reserved_mb is not None) else None
    )

    g_util = float(gpu.get("gpu_util", 0.0) or 0.0)
    m_util = float(gpu.get("mem_util", 100.0) if "mem_util" in gpu else 100.0)
    pwr = float(gpu.get("power_w", 999.0) if "power_w" in gpu else 999.0)
    wddm_stall = v_tot > 0.0 and g_util >= 80.0 and m_util <= 15.0 and pwr <= 105.0
    if wddm_stall:
        reasons.append(f"wddm_pcie_stall(gpu={g_util:.0f}%,mem_bw={m_util:.0f}%,pwr={pwr:.0f}W)")

    gpu_us_vals = [
        float((r.get("stage_us") or {}).get("gpu", 0.0))
        for r in recent_trains[-6:]
        if isinstance(r.get("stage_us"), Mapping)
        and isinstance((r.get("stage_us") or {}).get("gpu"), (int, float))
        and float((r.get("stage_us") or {}).get("gpu", 0.0)) > 0.0
    ]
    med_gpu_us = statistics.median(gpu_us_vals[-4:]) if len(gpu_us_vals) >= 4 else None
    gpu_stage_slow = med_gpu_us is not None and med_gpu_us >= 2500.0
    if gpu_stage_slow:
        reasons.append(f"actor_gpu_stage={med_gpu_us:.0f}us>=2500us")

    if mem_avail_gb is not None and mem_avail_gb < 2.0:
        reasons.append(f"mem_avail={mem_avail_gb:.2f}GB<2.0GB")
    elif pswpout_kb_s is not None and pswpout_kb_s >= 256.0 and (mem_avail_gb is None or mem_avail_gb < 4.5):
        reasons.append(f"swap_out={pswpout_kb_s:.0f}KB/s")

    upd_slow = (
        isinstance(base_upd_s, (int, float))
        and base_upd_s > 0.0
        and recent_upd_s is not None
        and recent_upd_s >= max(65.0, 1.8 * float(base_upd_s))
    )
    if upd_slow:
        reasons.append(f"sec_per_upd={recent_upd_s:.1f}s>=1.8x({float(base_upd_s):.1f}s)")

    # On WSL2 nvidia-smi memory.used includes Windows desktop apps; only treat whole-card VRAM as
    # degraded when near hard exhaustion (>=94%) or when paired with trainer/WDDM pressure signals.
    if v_tot > 0.0:
        if vram_ratio >= 0.94:
            reasons.append(f"vram={v_used:.0f}/{v_tot:.0f}MiB ({vram_ratio * 100:.1f}%>=94%)")
        elif trainer_vram_ratio is not None and trainer_vram_ratio >= 0.84 and vram_ratio >= 0.86:
            reasons.append(
                f"trainer_vram={latest_reserved_mb:.0f}/{v_tot:.0f}MiB ({trainer_vram_ratio * 100:.1f}%>=84%)"
            )
        elif vram_ratio >= 0.88 and (wddm_stall or gpu_stage_slow or upd_slow):
            reasons.append(f"vram={v_used:.0f}/{v_tot:.0f}MiB ({vram_ratio * 100:.1f}%>=88%)")

    if reasons:
        streak = int(state.get("hw_degraded_streak", 0)) + 1
    else:
        streak = 0
    state["hw_degraded_streak"] = streak
    last_hw_restart = float(state.get("last_hw_restart_time", 0.0) or 0.0)
    restart = streak >= streak_threshold and (now - last_hw_restart) >= cooldown_s
    return {
        "degraded": bool(reasons),
        "restart": restart,
        "reasons": reasons,
        "streak": streak,
        "recent_update_s": round(recent_upd_s, 2) if recent_upd_s is not None else None,
        "baseline_update_s": base_upd_s,
    }


def compute_curriculum_stage_and_sampling(
    episodes: list[dict[str, Any]],
    *,
    current_stage: str,
    best_eval_wr: float,
    party_mode: str = "mixed",
    solo_anchor_share: float = 0.0,
    focus_2p: bool = False,
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Select the live curriculum stage and sampling.json payload from recent episode outcomes."""
    episodes = _normal_episodes(episodes)
    recent = episodes[-120:]
    by_asc: dict[int, list[dict[str, Any]]] = {}
    for e in recent:
        asc = int(e.get("ascension", 10))
        by_asc.setdefault(asc, []).append(e)

    def _stats(rows: list[dict[str, Any]]) -> tuple[int, float, float]:
        if not rows:
            return 0, 0.0, 0.0
        n = len(rows)
        wr = sum(1 for r in rows if r.get("result") == "win") / n
        fl = sum(float(r.get("floor", 0)) for r in rows) / n
        return n, wr, fl

    n_all, wr_all, fl_all = _stats(recent)
    n0, wr0, fl0 = _stats(by_asc.get(0, []))
    n5, wr5, fl5 = _stats(by_asc.get(5, []))
    n10, wr10, fl10 = _stats(by_asc.get(10, []))

    a10_recent = [e for e in episodes[-400:] if int(e.get("ascension", 10)) == 10]
    a10_2p = [e for e in a10_recent if len(str(e.get("lineup", "")).split("+")) == 2]
    a10_3p = [e for e in a10_recent if len(str(e.get("lineup", "")).split("+")) == 3]
    a10_4p = [e for e in a10_recent if len(str(e.get("lineup", "")).split("+")) == 4]
    a10_mine = [e for e in episodes[-1200:] if int(e.get("ascension", 10)) == 10]
    a10_2p_mine = [e for e in a10_mine if len(str(e.get("lineup", "")).split("+")) == 2]
    a10_3p_mine = [e for e in a10_mine if len(str(e.get("lineup", "")).split("+")) == 3]
    a10_4p_mine = [e for e in a10_mine if len(str(e.get("lineup", "")).split("+")) == 4]
    n10_2p, wr10_2p, fl10_2p = _stats(a10_2p)
    n10_3p, wr10_3p, fl10_3p = _stats(a10_3p)
    n10_4p, wr10_4p, fl10_4p = _stats(a10_4p)

    # Monotonic progression (with safe hysteresis) toward mixed 2P/3P/4P A10 random-role mastery.
    stage = current_stage
    if stage == "bootstrap_a0_a5_a10":
        if (n0 >= 25 and wr0 >= 0.60) or (n5 >= 20 and wr5 >= 0.40) or (n_all >= 40 and fl_all >= 34.0) or best_eval_wr >= 0.30:
            stage = "ramp_a5_a10_4p"
    if stage == "ramp_a5_a10_4p":
        if (n10 >= 30 and wr10 >= 0.35) or (n5 >= 25 and wr5 >= 0.75 and fl10 >= 34.0) or best_eval_wr >= 0.45:
            stage = "master_a10_4p_random"
    if stage == "master_a10_4p_random":
        if n10_4p >= 120 or best_eval_wr >= 0.40:
            stage = "hard_lineup_mining_100pct"

    lineup_ascensions: list[list[Any]] = []
    if party_mode == "2p":
        # Monotonic graduation to 100% pure A10: once graduated, never ping-pong back to A5
        # just because A5 episodes age out of the rolling 120-episode window.
        graduated_2p = (
            current_stage == "hard_lineup_mining_100pct"
            or (n5 >= 25 and wr5 >= 0.72)
            or best_eval_wr >= 0.35
            or (n10_2p >= 40 and wr10_2p >= 0.30)
        )
        if graduated_2p:
            stage = "hard_lineup_mining_100pct"
            ascensions = [[10, 1.0]]
            pool_2p = [
                e for e in episodes[-900:]
                if int(e.get("ascension", 10)) == 10 and len(str(e.get("lineup", "")).split("+")) == 2
            ]
        else:
            stage = "ramp_a5_a10_2p"
            ascensions = [[5, 0.40], [10, 0.60]]
            pool_2p = [e for e in episodes[-900:] if len(str(e.get("lineup", "")).split("+")) == 2]

        per_lu_wins_2p: dict[str, list[int]] = {}
        per_lu_floors_2p: dict[str, list[float]] = {}
        for e in pool_2p:
            lu = str(e.get("lineup", ""))
            per_lu_wins_2p.setdefault(lu, []).append(1 if e.get("result") == "win" else 0)
            per_lu_floors_2p.setdefault(lu, []).append(float(e.get("floor", 0)))
        # Empirical Bayes shrinkage toward the pool mean suppresses small-sample WR swings
        # across 21 lineups so strong squads aren't over-sampled after a brief cold streak.
        prior_n = 8.0
        n_pool = len(pool_2p)
        wr_pool = (sum(1 for e in pool_2p if e.get("result") == "win") / n_pool) if n_pool else 0.25
        fl_pool = (sum(float(e.get("floor", 0)) for e in pool_2p) / n_pool) if n_pool else 34.0
        raw_w_2p: list[tuple[str, float]] = []
        for lu in ALL_21_RANDOM_2P:
            hist = per_lu_wins_2p.get(lu, [])
            fl_hist = per_lu_floors_2p.get(lu, [])
            n_lu = len(hist)
            wr_lu = (sum(hist) + prior_n * wr_pool) / (n_lu + prior_n)
            fl_lu = (sum(fl_hist) + prior_n * fl_pool) / (n_lu + prior_n)
            floor_deficit = max(0.0, (46.0 - fl_lu) / 46.0)
            prior = 1.0 if lu in ALL_15_DISTINCT_2P else (0.75 if wr_lu < 0.15 else 0.55)
            w = prior * min(2.60, max(0.18, ((1.05 - wr_lu) ** 1.8) * (1.0 + 1.10 * floor_deficit)))
            raw_w_2p.append((lu, w))
            # Per-lineup A8 bridge: give chronically stuck 2P squads (<10% raw A10 WR over >=12 games,
            # while overall blind eval < 45%) a 35% A8 stepping stone without diluting strong squads' 100% A10.
            if graduated_2p and best_eval_wr < 0.45 and n_lu >= 12:
                raw_wr = sum(hist) / n_lu
                if raw_wr < 0.10:
                    lineup_ascensions.append([lu, [[8, 0.35], [10, 0.65]]])
        tot2 = sum(w for _, w in raw_w_2p) or 1.0
        solo_share = min(0.40, max(0.0, float(solo_anchor_share)))
        coop_share = 1.0 - solo_share
        lineups = [[lu, round(coop_share * w / tot2, 5)] for lu, w in raw_w_2p]
        if solo_share > 0.0:
            # Weight solo anchor games by each role's inverse 2P win rate so weak roles (e.g. Fool)
            # receive more single-player teacher distillation without starving the rest.
            role_w: list[tuple[str, float]] = []
            for role in ALL_ROLES:
                r_wins = [w for lu, hs in per_lu_wins_2p.items() if role in lu.split("+") for w in hs]
                r_wr = (sum(r_wins) + 6.0 * wr_pool) / (len(r_wins) + 6.0)
                role_w.append((role, min(2.40, max(0.40, (1.05 - r_wr) ** 1.6))))
            tot_r = sum(w for _, w in role_w) or 1.0
            lineups += [[role, round(solo_share * w / tot_r, 5)] for role, w in role_w]
    elif stage == "bootstrap_a0_a5_a10":
        lineups = [[lu, round(0.70 / len(ALL_15_DISTINCT_4P), 5)] for lu in ALL_15_DISTINCT_4P]
        lineups += [[lu, round(0.30 / len(PAIRS_2P), 5)] for lu in PAIRS_2P]
        ascensions = [[0, 0.50], [5, 0.30], [10, 0.20]]
    elif stage == "ramp_a5_a10_4p":
        lineups = [[lu, round(0.80 / len(ALL_15_DISTINCT_4P), 5)] for lu in ALL_15_DISTINCT_4P]
        lineups += [[lu, round(0.20 / len(DUPLICATE_4P), 5)] for lu in DUPLICATE_4P]
        ascensions = [[5, 0.35], [10, 0.65]]
    elif stage == "master_a10_4p_random":
        lineups = [[lu, round(0.78 / len(ALL_15_DISTINCT_4P), 5)] for lu in ALL_15_DISTINCT_4P]
        lineups += [[lu, round(0.22 / len(DUPLICATE_4P), 5)] for lu in DUPLICATE_4P]
        ascensions = [[10, 1.0]]
    else:
        # Stage 4: Mixed 2P (40%) + 3P (25%) + 4P (35%) dynamic hard-lineup mining at pure A10 across all 6 roles.
        # Keeps 4P mastery sharp while rapidly closing the 2P/3P gap with Empirical-Bayes shrunk inverse-WR + floor weights.
        def _mine_group(squad_list: list[str], group_eps: list[dict[str, Any]], group_budget: float) -> list[list[Any]]:
            per_lu_wins: dict[str, list[int]] = {}
            per_lu_floors: dict[str, list[float]] = {}
            for e in group_eps:
                lu = str(e.get("lineup", ""))
                per_lu_wins.setdefault(lu, []).append(1 if e.get("result") == "win" else 0)
                per_lu_floors.setdefault(lu, []).append(float(e.get("floor", 0)))
            # Shrink per-lineup stats toward the party group's own pool mean so low-count 3P/4P squads
            # do not suffer 4x weight spikes from a hardcoded low WR fallback.
            prior_n = 8.0
            n_g = len(group_eps)
            wr_g = (sum(1 for e in group_eps if e.get("result") == "win") / n_g) if n_g else 0.50
            fl_g = (sum(float(e.get("floor", 0)) for e in group_eps) / n_g) if n_g else 38.0
            raw_w: list[tuple[str, float]] = []
            for lu in squad_list:
                hist = per_lu_wins.get(lu, [])
                fl_hist = per_lu_floors.get(lu, [])
                n_lu = len(hist)
                wr_lu = (sum(hist) + prior_n * wr_g) / (n_lu + prior_n)
                fl_lu = (sum(fl_hist) + prior_n * fl_g) / (n_lu + prior_n)
                floor_deficit = max(0.0, (46.0 - fl_lu) / 46.0)
                w = max(0.20, ((1.05 - wr_lu) ** 1.3) * (1.0 + 0.55 * floor_deficit))
                raw_w.append((lu, w))
            tot = sum(w for _, w in raw_w) or 1.0
            return [[lu, round(group_budget * (w / tot), 5)] for lu, w in raw_w]

        # Dynamically adapt 2P/3P/4P budgets. In focus_2p mode (unified Universal COOP.snm), allocate directly
        # in *decision-step* space (~72% 2P / 14% 3P / 14% 4P of co-op gradient steps, auto-boosting 3P/4P if
        # their WR dips below guardrails) and divide by empirical mean episode decisions so longer 3P/4P runs
        # (1.6-2.1x 2P) never silently crowd out 2P training compute.
        solo_share = min(0.40, max(0.0, float(solo_anchor_share)))
        coop_share = 1.0 - solo_share
        step_budget_diag: dict[str, Any] = {}
        if focus_2p:
            wr2 = wr10_2p if n10_2p >= 12 else 0.59
            wr3 = wr10_3p if n10_3p >= 10 else 0.91
            wr4 = wr10_4p if n10_4p >= 10 else 0.95

            def _mean_dec(rows: list[dict[str, Any]], fallback: float) -> float:
                vals = [float(r["decisions"]) for r in rows if isinstance(r.get("decisions"), (int, float)) and float(r["decisions"]) > 0]
                return (sum(vals) / len(vals)) if len(vals) >= 8 else fallback

            avg_dec_2 = _mean_dec(a10_2p_mine, 1500.0)
            avg_dec_3 = _mean_dec(a10_3p_mine, 2400.0)
            avg_dec_4 = _mean_dec(a10_4p_mine, 3150.0)
            # Target co-op decision-step shares (72% / 14% / 14% steady-state); auto-boost 3P/4P on dip.
            step_s3 = min(0.32, 0.14 + max(0.0, 0.88 - wr3) * 0.75)
            step_s4 = min(0.32, 0.14 + max(0.0, 0.93 - wr4) * 0.75)
            step_s2 = max(0.45, 1.0 - step_s3 - step_s4)
            s_tot = step_s2 + step_s3 + step_s4
            step_s2, step_s3, step_s4 = step_s2 / s_tot, step_s3 / s_tot, step_s4 / s_tot
            raw_b2 = step_s2 / avg_dec_2
            raw_b3 = step_s3 / avg_dec_3
            raw_b4 = step_s4 / avg_dec_4
            b_sum = raw_b2 + raw_b3 + raw_b4
            b2, b3, b4 = coop_share * raw_b2 / b_sum, coop_share * raw_b3 / b_sum, coop_share * raw_b4 / b_sum
            step_budget_diag = {
                "target_step_shares": {"2p": round(step_s2, 4), "3p": round(step_s3, 4), "4p": round(step_s4, 4)},
                "avg_decisions": {"2p": round(avg_dec_2, 1), "3p": round(avg_dec_3, 1), "4p": round(avg_dec_4, 1)},
            }
            squads_2p = ALL_21_RANDOM_2P
        else:
            wr2 = wr10_2p if n10_2p >= 12 else 0.15
            wr3 = wr10_3p if n10_3p >= 12 else 0.35
            wr4 = wr10_4p if n10_4p >= 12 else 0.62
            raw_b2 = max(0.25, min(0.55, 0.30 + 0.45 * (1.0 - wr2)))
            raw_b3 = max(0.18, min(0.28, 0.18 + 0.15 * (1.0 - wr3)))
            raw_b4 = max(0.22, min(0.45, 0.25 + 0.25 * (1.0 - wr4)))
            b_sum = raw_b2 + raw_b3 + raw_b4
            b2, b3, b4 = coop_share * raw_b2 / b_sum, coop_share * raw_b3 / b_sum, coop_share * raw_b4 / b_sum
            squads_2p = ALL_15_DISTINCT_2P

        lineups = (
            _mine_group(squads_2p, a10_2p_mine, b2)
            + _mine_group(ALL_20_DISTINCT_3P, a10_3p_mine, b3 * 0.88)
            + _mine_group(DUPLICATE_3P, a10_3p_mine, b3 * 0.12)
            + _mine_group(ALL_21_RANDOM_4P, a10_4p_mine, b4)
        )
        if solo_share > 0.0:
            per_lu_wins_m: dict[str, list[int]] = {}
            for e in a10_2p_mine:
                per_lu_wins_m.setdefault(str(e.get("lineup", "")), []).append(1 if e.get("result") == "win" else 0)
            wr_p = wr10_2p if n10_2p else 0.50
            role_w: list[tuple[str, float]] = []
            for role in ALL_ROLES:
                r_wins = [w for lu, hs in per_lu_wins_m.items() if role in lu.split("+") for w in hs]
                r_wr = (sum(r_wins) + 6.0 * wr_p) / (len(r_wins) + 6.0)
                role_w.append((role, min(2.40, max(0.40, (1.05 - r_wr) ** 1.6))))
            tot_r = sum(w for _, w in role_w) or 1.0
            lineups += [[role, round(solo_share * w / tot_r, 5)] for role, w in role_w]
        ascensions = [[10, 1.0]]

    payload = {
        "comment": f"autopilot stage={stage} updated_at={time.strftime('%Y-%m-%d %H:%M:%S')}",
        "lineups": lineups,
        "ascensions": ascensions,
        "lineup_ascensions": lineup_ascensions,
    }
    diag = {
        "stage": stage,
        "n_recent": n_all,
        "wr_recent": round(wr_all, 4),
        "floor_recent": round(fl_all, 2),
        "a0": {"n": n0, "wr": round(wr0, 4), "floor": round(fl0, 2)},
        "a5": {"n": n5, "wr": round(wr5, 4), "floor": round(fl5, 2)},
        "a10": {"n": n10, "wr": round(wr10, 4), "floor": round(fl10, 2)},
        "a10_2p": {"n": n10_2p, "wr": round(wr10_2p, 4), "floor": round(fl10_2p, 2)},
        "a10_3p": {"n": n10_3p, "wr": round(wr10_3p, 4), "floor": round(fl10_3p, 2)},
        "a10_4p": {"n": n10_4p, "wr": round(wr10_4p, 4), "floor": round(fl10_4p, 2)},
        **(step_budget_diag if stage == "hard_lineup_mining_100pct" and focus_2p else {}),
    }
    return stage, payload, diag


def should_continue_stage2(
    stage1_wins: int,
    stage1_games: int,
    total_games: int,
    best_wr: float,
    *,
    z: float = 1.28,
    target_wr: float | None = None,
) -> bool:
    """Decide whether to extend a Stage-1 fixed-panel eval to the full ``total_games`` panel.

    Continues whenever no positive baseline exists, Stage 1 already reached ``total_games``, or
    Stage 1's one-sided normal upper bound ``p1 + z * se`` still reaches ``best_wr`` (or
    ``target_wr`` when lower). Uses ``best_wr`` variance so the threshold is deterministic.
    """
    if stage1_games <= 0 or stage1_games >= total_games:
        return False
    if best_wr <= 0.0:
        return True
    p1 = stage1_wins / stage1_games
    bar = min(best_wr, target_wr) if (target_wr is not None and target_wr > 0.0) else best_wr
    se = math.sqrt(max(bar * (1.0 - bar), 0.01) / stage1_games)
    return (p1 + float(z) * se) >= bar


def merge_eval_summaries(part_a: dict[str, Any], part_b: dict[str, Any]) -> dict[str, Any]:
    """Combine two disjoint slices of the same fixed-panel blind eval into one exact summary."""
    n_a, n_b = int(part_a.get("games", 0)), int(part_b.get("games", 0))
    n = n_a + n_b
    w_a, w_b = int(part_a.get("wins", 0)), int(part_b.get("wins", 0))
    wins = w_a + w_b
    mean_floor = (float(part_a.get("mean_floor", 0.0)) * n_a + float(part_b.get("mean_floor", 0.0)) * n_b) / max(1, n)
    mean_steps = (float(part_a.get("mean_steps", 0.0)) * n_a + float(part_b.get("mean_steps", 0.0)) * n_b) / max(1, n)

    by_party: dict[str, dict[str, Any]] = {}
    keys = sorted(set((part_a.get("by_party") or {}).keys()) | set((part_b.get("by_party") or {}).keys()))
    for k in keys:
        pa = (part_a.get("by_party") or {}).get(k) or {"games": 0, "wins": 0, "mean_floor": 0.0}
        pb = (part_b.get("by_party") or {}).get(k) or {"games": 0, "wins": 0, "mean_floor": 0.0}
        ga, gb = int(pa["games"]), int(pb["games"])
        g = ga + gb
        if g <= 0:
            continue
        pw = int(pa["wins"]) + int(pb["wins"])
        pf = (float(pa["mean_floor"]) * ga + float(pb["mean_floor"]) * gb) / g
        by_party[k] = {"games": g, "wins": pw, "win_rate": round(pw / g, 4), "mean_floor": round(pf, 2)}

    merged = dict(part_b)
    merged.update(
        {
            "t": part_b.get("t", part_a.get("t")),
            "games": n,
            "wins": wins,
            "win_rate": round(wins / max(1, n), 4),
            "mean_floor": round(mean_floor, 2),
            "mean_steps": round(mean_steps, 1),
            "by_party": by_party,
            "elapsed_s": round(float(part_a.get("elapsed_s", 0.0)) + float(part_b.get("elapsed_s", 0.0)), 1),
            "details": list(part_a.get("details") or []) + list(part_b.get("details") or []),
            "two_stage": True,
            "stage1_games": n_a,
            "stage1_wins": w_a,
        }
    )
    return merged


def run_blind_eval_4p_a10(
    *,
    checkpoint_path: Path,
    games: int,
    workers: int,
    seed_offset: int,
    ascension: int = 10,
    party_mode: str = "mixed",
    eval_device: str = "auto",
    specialists_dir: Path | None = None,
    job_start: int = 0,
    job_end: int | None = None,
    max_episode_decisions: int = EVAL_MAX_DECISIONS_PER_SEAT,
) -> dict[str, Any]:
    """Strict blind greedy EMA evaluation on random co-op all-6-role lineups (eval seed domain).

    ``specialists_dir``: play the same panel with that directory's six single-character networks routed by seat;
    ``checkpoint_path`` then only supplies the tokenizer and input options."""
    if str(SPIRENET_PY) not in sys.path:
        sys.path.insert(0, str(SPIRENET_PY))
    os.environ["SPIREHOST_LOCALIZATION"] = str(LOC_JSON)
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(REPO_ROOT / "artifacts" / "torch_compile_cache"))

    import numpy as np
    import torch
    from spire.actor import Actor, ActorConfig, EpisodeJob, JobList, TorchPolicy, parse_lineup, random_seed
    from spire.evalpanel import load_policy_net
    from spire.schema import reset_flags_for
    from spire.train import HostSection, make_hosts

    if eval_device == "cpu":
        device_str = "cpu"
        # Constrain PyTorch OpenMP threads to avoid severe CPU thrashing alongside 64 training SpireHosts
        torch.set_num_threads(min(4, max(2, (os.cpu_count() or 8) // 4)))
    else:
        device_str = "cuda:0" if torch.cuda.is_available() else "cpu"
    net, tok, version, extra = load_policy_net(
        checkpoint_path,
        device=device_str,
        weights="ema",
        vocab_path=HOST_VOCAB_DIR / "vocab.json",
        catalog_path=HOST_VOCAB_DIR / "catalog.json",
    )
    vocab = tok.vocab
    rf = int(
        extra.get("actor_reset_flags")
        or reset_flags_for(
            True,
            calc=True,
            map_in_combat=True,
            known_draw_positions=True,
            structured_obs=bool(net.config.structured_obs),
            public_inputs_v2=bool(net.config.public_inputs_v2),
        )
    )

    rng = random.Random(EVAL_SEED_BASE + seed_offset)
    seed_rng = np.random.default_rng(EVAL_SEED_BASE + seed_offset * 1000)
    jobs: list[EpisodeJob] = []
    if party_mode == "2p":
        pool_2p = list(ALL_15_DISTINCT_2P)
        rng.shuffle(pool_2p)
        chosen_lineups = [
            pool_2p[i] if i < len(pool_2p) else "+".join(sorted(rng.choices(ALL_ROLES, k=2)))
            for i in range(games)
        ]
    elif party_mode == "4p":
        pool_4p = list(ALL_15_DISTINCT_4P)
        rng.shuffle(pool_4p)
        chosen_lineups = [
            pool_4p[i] if i < len(pool_4p) else "+".join(sorted(rng.choices(ALL_ROLES, k=4)))
            for i in range(games)
        ]
    else:
        # Joint 2P + 3P + 4P blind evaluation (~40% 2P, 25% 3P, 35% 4P) across random all-6-role lineups.
        n_2p = max(1, int(round(games * 0.40)))
        n_3p = max(1, int(round(games * 0.25)))
        n_4p = max(1, games - n_2p - n_3p)
        pool_2p = list(ALL_15_DISTINCT_2P)
        pool_3p = list(ALL_20_DISTINCT_3P)
        pool_4p = list(ALL_15_DISTINCT_4P)
        rng.shuffle(pool_2p)
        rng.shuffle(pool_3p)
        rng.shuffle(pool_4p)
        chosen_lineups = (
            [pool_2p[i % len(pool_2p)] for i in range(n_2p)]
            + [pool_3p[i % len(pool_3p)] for i in range(n_3p)]
            + [pool_4p[i % len(pool_4p)] for i in range(n_4p)]
        )
    for i, lineup_str in enumerate(chosen_lineups[:games]):
        seed_str = random_seed(seed_rng)
        jobs.append(EpisodeJob(parse_lineup(lineup_str, vocab), lineup_str, ascension, seed_str, str(i)))
    lo = max(0, int(job_start))
    hi = games if job_end is None else min(games, max(lo, int(job_end)))
    jobs = _order_eval_jobs_lpt(jobs[lo:hi])
    n_run = len(jobs)

    compile_eval = (
        specialists_dir is None
        and device_str.startswith("cuda")
        and workers > 8
        and sys.platform == "linux"
    )
    # Compiled multi-module evals deserialize TorchInductor caches / capture new bucket graphs lazily on
    # the first batches, which can exceed 90s; give hosts generous reset/step timeouts so they never drop
    # at floor 0 with HostTimeout during warmup.
    eval_timeout_s = 600.0 if compile_eval else 90.0
    hsec = HostSection(
        real=True,
        real_config=str(default_real_host_config(search=False)),
        envs_per_actor=max(1, min(workers, n_run)),
        start_timeout=360.0 if compile_eval else 180.0,
        reset_timeout=eval_timeout_s,
        step_timeout=eval_timeout_s,
        transport="pipe" if sys.platform in ("win32", "linux") else "stdio",
    )
    eval_log_dir = checkpoint_path.parent.parent / "eval-host-logs"
    eval_log_dir.mkdir(parents=True, exist_ok=True)
    hosts = make_hosts(
        hsec,
        max(1, min(workers, n_run)),
        seed=EVAL_SEED_BASE + seed_offset,
        log_dir=eval_log_dir,
        name=f"eval{seed_offset}",
    )
    policy: Any
    if specialists_dir is not None:
        from spire.seat_specialists import SeatSpecialistPolicy, load_seat_specialists
        from spire.vocab import Catalog

        catalog = Catalog.load(HOST_VOCAB_DIR / "catalog.json", vocab)
        specialists = load_seat_specialists(specialists_dir, tok, catalog, net.config)[0]
        policy = SeatSpecialistPolicy({c: n.to(device_str) for c, n in specialists.items()}, tok, version=version)
    else:
        policy = TorchPolicy(
            net,
            tok,
            mode="greedy",
            use_graphs=device_str.startswith("cuda"),
            max_graphs=160 if workers > 8 else min(6, max(2, workers)),
            compile_model=compile_eval,
            version=version,
        )
    records: list[dict[str, Any]] = []

    def on_ep(rec: Any) -> None:
        d = rec.as_dict()
        if d.get("result") != "shutdown":
            records.append(d)
            if len(records) % 20 == 0:
                won = sum(1 for x in records if x.get("result") == "win")
                print(f"  eval {len(records)}/{len(jobs)} games, {won} wins, {time.monotonic() - t0:.0f}s", flush=True)

    max_batch, min_group, max_wait_ms = _eval_actor_batch_params(workers)
    t0 = time.monotonic()
    try:
        actor = Actor(
            hosts,
            policy,
            tok,
            JobList(jobs),
            ActorConfig(
                mode="eval",
                max_batch=max_batch,
                max_wait_ms=max_wait_ms,
                min_group=min_group,
                reset_flags=rf,
                max_episode_decisions=int(max_episode_decisions),
            ),
            on_episode=on_ep,
        )
        actor.run()
    finally:
        for h in hosts:
            try:
                h.close()
            except Exception:
                pass

    wins = sum(1 for r in records if r.get("result") == "win")
    lost_games = sum(1 for r in records if r.get("result") == "lost")
    n = len(records)
    mean_floor = sum(float(r.get("floor", 0)) for r in records) / max(1, n)
    mean_steps = sum(float(r.get("decisions", 0)) for r in records) / max(1, n)
    by_party: dict[str, dict[str, Any]] = {}
    for p_cnt in (2, 3, 4):
        sub = [r for r in records if len(str(r.get("lineup", "")).split("+")) == p_cnt]
        if sub:
            sw = sum(1 for r in sub if r.get("result") == "win")
            by_party[f"{p_cnt}p"] = {
                "games": len(sub),
                "wins": sw,
                "win_rate": round(sw / len(sub), 4),
                "mean_floor": round(sum(float(r.get("floor", 0)) for r in sub) / len(sub), 2),
            }
    ck_meta = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    counters = ck_meta.get("counters", {})
    return {
        "t": time.time(),
        "checkpoint": str(specialists_dir or checkpoint_path),
        "version": int(version),
        "updates": int(counters.get("updates", version)),
        "samples_seen": int(counters.get("samples_seen", 0)),
        "ascension": ascension,
        "games": n,
        "wins": wins,
        "lost_games": lost_games,
        "win_rate": round(wins / max(1, n), 4),
        "mean_floor": round(mean_floor, 2),
        "mean_steps": round(mean_steps, 1),
        "by_party": by_party,
        "elapsed_s": round(time.monotonic() - t0, 1),
        "details": [
            {
                "lineup": r.get("lineup"),
                "seed": r.get("seed"),
                "result": r.get("result"),
                "floor": r.get("floor"),
                "decisions": r.get("decisions"),
            }
            for r in records
        ],
    }


def _run_blind_eval_subprocess(
    *,
    checkpoint_path: Path,
    games: int,
    workers: int,
    seed_offset: int,
    out_json: Path,
    party_mode: str = "mixed",
    eval_device: str = "auto",
    job_start: int = 0,
    job_end: int | None = None,
    max_episode_decisions: int = EVAL_MAX_DECISIONS_PER_SEAT,
) -> dict[str, Any]:
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONPATH"] = str(REPO_ROOT / "python")
    env.setdefault("TORCHINDUCTOR_CACHE_DIR", str(REPO_ROOT / "artifacts" / "torch_compile_cache"))
    cmd = [
        sys.executable,
        "-m",
        "sts2_rl.spirenet_coop_autopilot",
        "--eval-only",
        "--party-mode",
        party_mode,
        "--eval-device",
        eval_device,
        "--checkpoint",
        str(checkpoint_path),
        "--eval-games",
        str(games),
        "--eval-workers",
        str(workers),
        "--eval-seed-offset",
        str(seed_offset),
        "--eval-max-decisions",
        str(int(max_episode_decisions)),
        "--eval-job-start",
        str(int(job_start)),
        "--eval-out",
        str(out_json),
    ]
    if job_end is not None:
        cmd.extend(["--eval-job-end", str(int(job_end))])
    n_slice = (games if job_end is None else min(games, int(job_end))) - max(0, int(job_start))
    timeout_s = max(3600, n_slice * 150) if eval_device == "cpu" else max(1200, n_slice * 40)
    subprocess.run(cmd, env=env, check=True, timeout=timeout_s, **_subproc_quiet_kwargs())
    return json.loads(out_json.read_text(encoding="utf-8"))


def _export_best_snm(checkpoint_path: Path, dst_path: Path) -> None:
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONPATH"] = str(REPO_ROOT / "python")
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "sts2_export.export_spirenet",
        "--checkpoint",
        str(checkpoint_path),
        "--output",
        str(dst_path),
        "--dtype",
        "fp16",
    ]
    subprocess.run(cmd, env=env, check=True, **_subproc_quiet_kwargs())


def _log_eval_tb(tb_dir: Path, summary: dict[str, Any], best_wr: float) -> None:
    # Eval metrics are written to autopilot_eval.jsonl and ingested cleanly by spirenet_tb_bridge.py
    # to keep a single, non-duplicated TensorBoard event file per run.
    _ = (tb_dir, summary, best_wr)


def _launch_trainer(run_name: str, run_root: Path, profile: str, lr: float | None = None) -> None:
    run_dir = run_root / run_name
    log_path = run_dir / "launcher.log"
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONPATH"] = str(REPO_ROOT / "python")
    f = open(log_path, "ab")
    cmd = [
        sys.executable,
        "-m",
        "sts2_rl.spirenet_coop_finetune",
        "--profile",
        profile,
        "--run-name",
        run_name,
        "--run-root",
        str(run_root),
        "--no-tb-bridge",
    ]
    if lr is not None and lr > 0:
        cmd.extend(["--lr", f"{lr:.6g}"])
    subprocess.Popen(
        cmd,
        stdout=f,
        stderr=subprocess.STDOUT,
        env=env,
        **_popen_bg_kwargs(),
    )


def _ensure_tb_bridge(run_name: str, run_dir: Path) -> None:
    if _tb_bridge_pids(run_name):
        return
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONPATH"] = str(REPO_ROOT / "python")
    subprocess.Popen(
        [sys.executable, "-m", "sts2_rl.spirenet_tb_bridge", "--run-dir", str(run_dir)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=env,
        **_popen_bg_kwargs(),
    )


def run_autopilot_loop(args: argparse.Namespace) -> int:
    run_dir = args.run_root / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    state_path = run_dir / "autopilot_state.json"
    eval_log_path = run_dir / "autopilot_eval.jsonl"
    status_log_path = run_dir / "autopilot.log"

    def log(msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        with status_log_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if args.profile and args.profile != "lite":
            state["profile"] = args.profile
    else:
        start_stage = (
            "hard_lineup_mining_100pct"
            if (
                args.profile in ("full_2p_universal_wsl", "full_universal_wsl")
                or (args.party_mode == "2p" and getattr(args, "skip_a5_ramp", False))
            )
            else "bootstrap_a0_a5_a10"
        )
        state = {
            "stage": start_stage,
            "profile": args.profile,
            "best_eval_wr": -1.0,
            "best_eval_floor": 0.0,
            "last_eval_updates": 0,
            "last_eval_time": time.time(),
            "eval_round": 0,
            "idle_high_ram_streak": 0,
            "goal_achieved": False,
        }

    target_lbl = "2P" if args.party_mode == "2p" else ("4P" if args.party_mode == "4p" else "2P/3P/4P")
    target_2p_wr = getattr(args, "target_2p_win_rate", None)
    if target_2p_wr is not None:
        tgt_desc = f"2P {target_2p_wr * 100:.0f}% ({target_lbl} A10 random)"
    else:
        tgt_desc = f"{(args.target_win_rate or 1.0) * 100:.0f}% {target_lbl} A10 random"
    log(f"Autopilot started for {run_dir} (stage={state['stage']}, profile={state['profile']}, target={tgt_desc})")
    prev_pswpout: tuple[float, float] | None = None

    while True:
        if state.get("goal_achieved"):
            log("Goal already achieved (see GOAL_ACHIEVED.json). Exiting.")
            return 0

        # 1. Watchdog: ensure trainer & TB bridge are alive and making progress.
        train_pids = _spire_train_pids(args.run_name)
        metrics_path = run_dir / "metrics.jsonl"
        stale_s = (time.time() - metrics_path.stat().st_mtime) if metrics_path.exists() else 0.0
        # Time spent paused for an eval (or down) before the last launch is not a stall.
        stale_s = min(stale_s, time.time() - float(state.get("last_launch_time", 0.0)))
        default_profile_lr = float(resolve_preset_triad(state["profile"])[2].get("default_lr", 1.8e-5))
        cur_lr = float(state.get("lr", default_profile_lr))
        if not train_pids:
            log(f"Trainer not running; launching with profile={state['profile']} lr={cur_lr:.2e} (--resume)...")
            _launch_trainer(args.run_name, args.run_root, state["profile"], lr=cur_lr)
            state["last_launch_time"] = time.time()
            state["hw_degraded_streak"] = 0
            state["hw_baseline_update_s"] = None
            time.sleep(20)
        elif stale_s > args.stall_timeout_s:
            log(f"Trainer metrics stale for {stale_s:.0f}s (> {args.stall_timeout_s}s); restarting with --resume...")
            _terminate_run_processes(args.run_name)
            time.sleep(5)
            _launch_trainer(args.run_name, args.run_root, state["profile"], lr=cur_lr)
            state["last_launch_time"] = time.time()
            state["hw_degraded_streak"] = 0
            state["hw_baseline_update_s"] = None
            time.sleep(20)
        _ensure_tb_bridge(args.run_name, run_dir)
        prune_checkpoints(run_dir / "ckpt", args.keep_milestones)

        # 2. Check if machine became idle overnight -> auto-upgrade lite -> full (3x faster).
        if args.auto_upgrade_full and state["profile"] == "lite":
            free_gb = _free_ram_gb()
            other_train = _other_gpu_training_running(args.run_name)
            if (not other_train) and free_gb >= 13.0:
                state["idle_high_ram_streak"] = int(state.get("idle_high_ram_streak", 0)) + 1
            else:
                state["idle_high_ram_streak"] = 0
            if state["idle_high_ram_streak"] >= 6:  # ~3 minutes sustained idle
                log(f"Machine idle detected (Free RAM={free_gb:.1f} GB, no other training). Upgrading lite -> full!")
                state["profile"] = "full"
                state["idle_high_ram_streak"] = 0
                _terminate_run_processes(args.run_name)
                time.sleep(5)
                _launch_trainer(args.run_name, args.run_root, "full", lr=cur_lr)
                time.sleep(25)

        # 3. Read recent episodes & learner updates, hot-update sampling.json curriculum.
        # Tail is wide enough to keep ~900 normal episodes after replays/forks are filtered out.
        episodes = _read_jsonl(run_dir / "episodes.jsonl", max_tail=1800)
        metrics_tail = _read_jsonl(metrics_path, max_tail=160)
        recent_learners = [row for row in metrics_tail if row.get("kind") == "learner"]
        recent_trains_all = [row for row in metrics_tail if row.get("kind") == "train"]
        latest_updates = int(recent_learners[-1].get("updates", 0)) if recent_learners else 0
        latest_samples = int(recent_learners[-1].get("samples_seen", 0)) if recent_learners else 0

        # 3a. Hardware efficiency watchdog: catch WDDM VRAM cliff, swap thrashing, or throughput collapse
        # before the trainer silently slows down by 3-10x, and recycle fragmented graph pools / RSS cleanly.
        now_t = time.time()
        uptime_since_launch = now_t - float(state.get("last_launch_time", 0.0))
        cur_pswp = _read_pswpout_kb()
        pswp_rate: float | None = None
        if cur_pswp is not None:
            if prev_pswpout is not None and now_t > prev_pswpout[0]:
                pswp_rate = max(0.0, (cur_pswp - prev_pswpout[1]) / (now_t - prev_pswpout[0]))
            prev_pswpout = (now_t, cur_pswp)
        hw_diag = assess_hardware_efficiency(
            gpu=_probe_gpu_telemetry(),
            mem_avail_gb=_free_ram_gb() if sys.platform.startswith("linux") else None,
            pswpout_kb_s=pswp_rate,
            recent_trains=recent_trains_all,
            recent_learners=recent_learners,
            state=state,
            uptime_s=uptime_since_launch,
            now=now_t,
        )
        state["hw_diag"] = hw_diag
        if hw_diag["restart"] and train_pids:
            log(
                f"HARDWARE EFFICIENCY DEGRADED (streak={hw_diag['streak']}, reasons={', '.join(hw_diag['reasons'])})! "
                "Gracefully restarting trainer (--resume) to reclaim VRAM/graph pool & host RSS..."
            )
            _terminate_run_processes(args.run_name)
            time.sleep(5)
            _launch_trainer(args.run_name, args.run_root, state["profile"], lr=cur_lr)
            now_r = time.time()
            state["last_launch_time"] = now_r
            state["last_hw_restart_time"] = now_r
            state["hw_degraded_streak"] = 0
            state["hw_baseline_update_s"] = None
            _atomic_write_json(state_path, state)
            time.sleep(20)
            continue

        # 3b. Automated regression / policy-destabilization detector & self-healing rollback.
        # Guard against post-restart survivorship bias (early deaths finish first after a fresh launch):
        # only evaluate rollback after >= 360s uptime since last launch AND >= 25 updates since last rollback.
        latest_ckpt = run_dir / "ckpt" / "latest.pt"
        healthy_ckpt = run_dir / "ckpt" / "healthy_best.pt"
        if state.get("health_metric_version") != HEALTH_METRIC_VERSION:
            # Older baselines mixed in replays/forks and are not comparable; keep the old snapshot aside.
            if healthy_ckpt.exists():
                shutil.copy2(healthy_ckpt, healthy_ckpt.with_name("healthy_best.pre_v2.pt"))
            state["best_healthy_floor"] = 0.0
            state["best_healthy_wr"] = 0.0
            state["health_metric_version"] = HEALTH_METRIC_VERSION
        health = None
        if latest_ckpt.exists():
            health = assess_training_health(
                episodes,
                recent_learners,
                state,
                latest_updates=latest_updates,
                uptime_s=uptime_since_launch,
                healthy_exists=healthy_ckpt.exists(),
            )
        if health is not None:
            roll_wr, roll_floor, die_act1 = health["roll_wr"], health["roll_floor"], health["die_act1"]
            last5_kl = health["kl5"]
            if health["snapshot"]:
                # A stale refresh lowers the bar to what the new snapshot actually achieved.
                if health["stale_refresh"] or roll_floor > float(state.get("best_healthy_floor", 0.0)):
                    state["best_healthy_floor"] = round(roll_floor, 2)
                if health["stale_refresh"] or roll_wr > float(state.get("best_healthy_wr", 0.0)):
                    state["best_healthy_wr"] = round(roll_wr, 4)
                if latest_updates - int(state.get("last_healthy_save_u", -999)) >= 15 or not healthy_ckpt.exists():
                    shutil.copy2(latest_ckpt, healthy_ckpt)
                    state["last_healthy_save_u"] = latest_updates
                    log(
                        f"HEALTHY SNAPSHOT saved -> {healthy_ckpt.name} "
                        f"(u={latest_updates}, wr80={roll_wr*100:.1f}%, floor80={roll_floor:.1f}, die_Act1={die_act1*100:.1f}%, kl5={last5_kl:.4f})"
                    )

            if health["rollback"]:
                new_lr = min(cur_lr, max(1e-6, round(cur_lr * 0.75, 8)))
                log(
                    f"REGRESSION DETECTED (wr80={roll_wr*100:.1f}%, floor80={roll_floor:.1f} vs best={float(state.get('best_healthy_floor', 0.0)):.1f}, "
                    f"die_Act1={die_act1*100:.1f}%, kl5={last5_kl:.4f}, comb_ent5={health['comb_ent5']:.3f})! "
                    f"Rolling back to {healthy_ckpt.name} and lowering lr {cur_lr:.2e} -> {new_lr:.2e}."
                )
                state["lr"] = new_lr
                state["last_rollback_updates"] = latest_updates
                state["last_launch_time"] = time.time()
                state["hw_degraded_streak"] = 0
                state["hw_baseline_update_s"] = None
                _terminate_run_processes(args.run_name)
                time.sleep(5)
                shutil.copy2(healthy_ckpt, latest_ckpt)
                _launch_trainer(args.run_name, args.run_root, state["profile"], lr=new_lr)
                _atomic_write_json(state_path, state)
                time.sleep(25)

        pol_live = resolve_preset_triad(state["profile"])[2]
        eff_solo_share = (
            float(args.solo_anchor_share)
            if getattr(args, "solo_anchor_share", None) is not None
            else float(pol_live.get("solo_anchor_share", 0.0))
        )
        eff_focus_2p = bool(pol_live.get("focus_2p", False))
        new_stage, sampling_payload, diag = compute_curriculum_stage_and_sampling(
            episodes,
            current_stage=state["stage"],
            best_eval_wr=float(state.get("best_eval_wr", 0.0)),
            party_mode=args.party_mode,
            solo_anchor_share=eff_solo_share,
            focus_2p=eff_focus_2p,
        )
        sampling_path = run_dir / "sampling.json"
        # Guard periodic lineup re-weighting against post-restart survivorship bias (early Act 1/2
        # deaths finish first in the first 4 minutes after a fresh launch before wins complete).
        periodic_refresh_ok = (
            new_stage == "hard_lineup_mining_100pct"
            and uptime_since_launch >= 240.0
            and sampling_path.exists()
            and (time.time() - sampling_path.stat().st_mtime > 600)
        )
        need_write_sampling = (
            new_stage != state["stage"]
            or not sampling_path.exists()
            or periodic_refresh_ok
            or (state.get("sampling_initialized") is not True)
        )
        if need_write_sampling:
            _atomic_write_json(sampling_path, sampling_payload)
            if new_stage != state["stage"]:
                log(f"CURRICULUM PROMOTED: {state['stage']} -> {new_stage} | diag={json.dumps(diag)}")
            else:
                log(f"Updated sampling.json for stage={new_stage} | diag={json.dumps(diag)}")
            state["stage"] = new_stage
            state["sampling_initialized"] = True

        # 3c. Bounded closed-loop hyperparameter controllers -> zero-restart runtime_overrides.json
        if not getattr(args, "no_auto_tune", False):
            recent_trains = [row for row in metrics_tail if row.get("kind") == "train"]
            cur_params: dict[str, Any] = {}
            cfg_file = run_dir / "coop_train_config.json"
            if cfg_file.exists():
                try:
                    c_raw = json.loads(cfg_file.read_text(encoding="utf-8"))
                    ppo_c = c_raw.get("ppo", {})
                    lrn_c = c_raw.get("learner", {})
                    hc_c = c_raw.get("hard_case", {})
                    cur_params = {
                        "lr": ppo_c.get("lr", cur_lr),
                        "kl_lr_target": ppo_c.get("kl_lr_target", 0.0065),
                        "ent_coef": ppo_c.get("ent_coef", 1.5e-5),
                        "ent_coef_by_kind": ppo_c.get("ent_coef_by_kind", []),
                        "uniform_kl_by_kind": ppo_c.get("uniform_kl_by_kind", []),
                        "exploration_by_kind": ppo_c.get("exploration_by_kind", []),
                        "combat_temperature": ppo_c.get("combat_temperature", 0.96),
                        "v22_shared_lr_mult": ppo_c.get("v22_shared_lr_mult", 1.0),
                        "coop_control_lr_mult": ppo_c.get("coop_control_lr_mult", 1.0),
                        "role_control_lr_mult": ppo_c.get("role_control_lr_mult", 1.0),
                        "confident_tau": lrn_c.get("confident_tau", 0.95),
                        "confident_keep": lrn_c.get("confident_keep", 0.20),
                        "p_hard": hc_c.get("p_hard", 0.12),
                        "max_replays": hc_c.get("max_replays", 2),
                        "seat_distil_coef": ppo_c.get("seat_distil_coef", 0.0),
                        "seat_distil_every": ppo_c.get("seat_distil_every", 4),
                    }
                except Exception:
                    pass
            ov_file = run_dir / RUNTIME_OVERRIDES_FILENAME
            if ov_file.exists():
                try:
                    cur_params.update(json.loads(ov_file.read_text(encoding="utf-8")))
                except Exception:
                    pass
            targets_cfg = None
            man_file = run_dir / "manifest.json"
            if man_file.exists():
                try:
                    targets_cfg = json.loads(man_file.read_text(encoding="utf-8")).get("auto_tune_targets") or None
                except Exception:
                    pass
            patch, reasons = compute_closed_loop_overrides(
                recent_trains=recent_trains,
                recent_learners=recent_learners,
                current_params=cur_params,
                latest_update=latest_updates,
                last_tune_update=int(state.get("last_auto_tune_updates", 0)),
                best_eval_wr=max(0.0, float(state.get("best_eval_wr", 0.0))),
                targets=targets_cfg,
                cooldown_updates=50,
            )
            if patch:
                reason_str = "; ".join(reasons)
                write_runtime_overrides(
                    run_dir,
                    patch,
                    reason=reason_str,
                    source="autopilot",
                    update=latest_updates,
                    merge_existing=True,
                )
                if "lr" in patch:
                    state["lr"] = float(patch["lr"])
                state["last_auto_tune_updates"] = latest_updates
                log(f"AUTO-TUNE (u={latest_updates}): {reason_str}")

        # 4. Periodic strict blind eval on A10 4P random roles (disjoint eval seeds, greedy EMA).
        latest_ckpt = run_dir / "ckpt" / "latest.pt"
        eval_due = eval_is_due(
            state,
            latest_updates=latest_updates,
            now=time.time(),
            every_updates=args.eval_every_updates,
            interval_s=args.eval_interval_s,
            min_updates=args.eval_min_updates,
        )
        if latest_ckpt.exists() and eval_due:
            state["eval_round"] = int(state.get("eval_round", 0)) + 1
            tmp_out = run_dir / "autopilot_eval_tmp.json"
            mode_label = "2P" if args.party_mode == "2p" else ("4P" if args.party_mode == "4p" else "2P/3P/4P")
            paused_for_eval = False
            if getattr(args, "eval_pause_trainer", False):
                log(f"Pausing trainer for exclusive fast blind eval round #{state['eval_round']} (u={latest_updates})...")
                if not _terminate_run_processes(args.run_name):
                    log("Trainer did not stop gracefully; updates since the last periodic checkpoint are lost.")
                time.sleep(4)
                paused_for_eval = True
            eval_workers = _eval_workers_for_ram(args.eval_workers, _free_ram_gb())
            log(f"Starting blind eval round #{state['eval_round']} ({args.eval_games} games, {mode_label} A10 random roles, u={latest_updates}, device={args.eval_device}, workers={eval_workers})...")
            try:
                is_2p_mode = args.party_mode == "2p"
                best_pt = run_dir / "ckpt" / ("best_coop_2p_a10.pt" if is_2p_mode else "best_coop_4p_a10.pt")
                eval_kwargs = {
                    "workers": eval_workers,
                    "out_json": tmp_out,
                    "party_mode": args.party_mode,
                    "eval_device": args.eval_device,
                    "max_episode_decisions": args.eval_max_decisions,
                }
                panel = _eval_panel_id(args.party_mode, args.eval_games)
                if state.get("eval_panel") != panel:
                    # Re-score the incumbent on the new panel so "new best" is a like-for-like comparison.
                    if best_pt.exists():
                        base = _run_blind_eval_subprocess(
                            checkpoint_path=best_pt, games=args.eval_games, seed_offset=EVAL_PANEL_SEED_OFFSET, **eval_kwargs
                        )
                        _write_checkpoint_eval(best_pt, base)
                        state["best_eval_wr"] = float(base["win_rate"])
                        state["best_eval_floor"] = float(base["mean_floor"])
                        log(f"PANEL BASELINE ({panel}): {best_pt.name} = {base['wins']}/{base['games']}, avg_floor = {base['mean_floor']:.1f}")
                    else:
                        state["best_eval_wr"], state["best_eval_floor"] = -1.0, 0.0
                    state["eval_panel"] = panel

                stage1_games = int(getattr(args, "eval_stage1_games", 0) or 0)
                early_stop_z = float(getattr(args, "eval_early_stop_z", 1.28))
                early_stopped = False
                # Mixed-party panels are ordered [2P..., 3P..., 4P...], so a prefix slice only covers 2P and
                # cannot be compared against the mixed 2P/3P/4P best_eval_wr; always run the full mixed panel.
                use_stage1 = (
                    args.party_mode != "mixed"
                    and 0 < stage1_games < args.eval_games
                    and float(state.get("best_eval_wr", -1.0)) > 0.0
                )
                if use_stage1:
                    s1 = _run_blind_eval_subprocess(
                        checkpoint_path=latest_ckpt,
                        games=args.eval_games,
                        seed_offset=EVAL_PANEL_SEED_OFFSET,
                        job_start=0,
                        job_end=stage1_games,
                        **eval_kwargs,
                    )
                    if should_continue_stage2(
                        int(s1["wins"]),
                        int(s1["games"]),
                        args.eval_games,
                        float(state["best_eval_wr"]),
                        z=early_stop_z,
                        target_wr=args.target_win_rate,
                    ):
                        log(
                            f"Stage-1 eval competitive ({s1['wins']}/{s1['games']} = {s1['win_rate']*100:.1f}% vs "
                            f"best {float(state['best_eval_wr'])*100:.1f}%); completing remaining "
                            f"{args.eval_games - stage1_games} games..."
                        )
                        s2 = _run_blind_eval_subprocess(
                            checkpoint_path=latest_ckpt,
                            games=args.eval_games,
                            seed_offset=EVAL_PANEL_SEED_OFFSET,
                            job_start=stage1_games,
                            job_end=args.eval_games,
                            **eval_kwargs,
                        )
                        summary = merge_eval_summaries(s1, s2)
                    else:
                        early_stopped = True
                        summary = {**s1, "early_stopped": True, "panel_games": args.eval_games}
                        log(
                            f"Stage-1 early stop ({s1['wins']}/{s1['games']} = {s1['win_rate']*100:.1f}% << "
                            f"best {float(state['best_eval_wr'])*100:.1f}%, z={early_stop_z}); "
                            f"skipping remaining {args.eval_games - stage1_games} games."
                        )
                else:
                    summary = _run_blind_eval_subprocess(
                        checkpoint_path=latest_ckpt, games=args.eval_games, seed_offset=EVAL_PANEL_SEED_OFFSET, **eval_kwargs
                    )
                panel_summary = summary
                # Escalate to 30-game then 50-game certification eval (fresh seeds) as win rate approaches 100%!
                if not early_stopped and summary["win_rate"] >= 0.83 and summary["games"] < 30:
                    log(f"Blind eval hit {summary['win_rate']*100:.1f}%! Escalating to 30-game blind eval...")
                    summary = _run_blind_eval_subprocess(
                        checkpoint_path=latest_ckpt, games=30, seed_offset=state["eval_round"] + 500, **eval_kwargs
                    )
                if not early_stopped and summary["win_rate"] >= 0.93 and summary["games"] < 50:
                    log(f"Blind eval hit {summary['win_rate']*100:.1f}%! Running 50-game 100% certification eval...")
                    summary = _run_blind_eval_subprocess(
                        checkpoint_path=latest_ckpt, games=50, seed_offset=state["eval_round"] + 1000, **eval_kwargs
                    )

                paired_vs_best: dict[str, Any] | None = None
                ref_details_file = _eval_details_path(best_pt)
                if (
                    not early_stopped
                    and isinstance(panel_summary.get("details"), list)
                    and ref_details_file.is_file()
                ):
                    try:
                        ref_payload = json.loads(ref_details_file.read_text(encoding="utf-8"))
                        paired_vs_best = compute_paired_eval_comparison(
                            panel_summary["details"],
                            list(ref_payload.get("details") or []),
                        )
                    except Exception:
                        paired_vs_best = None
                if paired_vs_best is not None:
                    summary = {**summary, "paired_vs_best": paired_vs_best}

                with eval_log_path.open("a", encoding="utf-8") as efh:
                    efh.write(json.dumps({k: v for k, v in summary.items() if k != "details"}) + "\n")

                wr = float(summary["win_rate"])
                fl = float(summary["mean_floor"])
                bp = summary.get("by_party") or {}
                bp_str = " | ".join(
                    f"{k.upper()}={v['wins']}/{v['games']}({v['win_rate']*100:.0f}%,F{v['mean_floor']:.1f})"
                    for k, v in sorted(bp.items())
                )
                paired_str = ""
                if paired_vs_best is not None:
                    pbp = " | ".join(
                        f"{k.upper()}:+{v['gained']}/-{v['lost']}(p={v['p_value']:.2f})"
                        for k, v in sorted((paired_vs_best.get("by_party") or {}).items())
                    )
                    paired_str = (
                        f", paired vs best: +{paired_vs_best['gained']}/-{paired_vs_best['lost']} "
                        f"(net {paired_vs_best['net']:+d}, p={paired_vs_best['p_value']:.3f}; {pbp})"
                    )
                lost_n = int(summary.get("lost_games", 0) or 0)
                lost_str = f", LOST={lost_n} (host timeout!)" if lost_n > 0 else ""
                log(
                    f"BLIND EVAL #{state['eval_round']} (u={latest_updates}, s={latest_samples}): "
                    f"{mode_label} A10 Random WR = {summary['wins']}/{summary['games']} ({wr*100:.1f}%), "
                    f"avg_floor = {fl:.1f}, [{bp_str}]{paired_str}{lost_str}, elapsed = {summary['elapsed_s']}s"
                )

                wr = float(panel_summary["win_rate"])
                fl = float(panel_summary["mean_floor"])
                panel_bp = panel_summary.get("by_party") or {}
                min_3p = float(pol_live.get("eval_min_3p_wr", 0.0))
                min_4p = float(pol_live.get("eval_min_4p_wr", 0.0))
                regressed_3p = (
                    args.party_mode == "mixed" and min_3p > 0.0
                    and "3p" in panel_bp and int(panel_bp["3p"].get("games", 0)) > 0
                    and float(panel_bp["3p"]["win_rate"]) < min_3p
                )
                regressed_4p = (
                    args.party_mode == "mixed" and min_4p > 0.0
                    and "4p" in panel_bp and int(panel_bp["4p"].get("games", 0)) > 0
                    and float(panel_bp["4p"]["win_rate"]) < min_4p
                )
                higher_wr = (
                    (wr > float(state["best_eval_wr"]))
                    or (math.isclose(wr, float(state["best_eval_wr"])) and fl > float(state["best_eval_floor"]))
                )
                if (not early_stopped) and higher_wr and (regressed_3p or regressed_4p):
                    log(
                        f"Skipping new best (WR={wr*100:.1f}%): non-regression guard blocked promotion "
                        f"(3P={panel_bp.get('3p', {}).get('win_rate', 0.0)*100:.1f}% vs min {min_3p*100:.1f}%, "
                        f"4P={panel_bp.get('4p', {}).get('win_rate', 0.0)*100:.1f}% vs min {min_4p*100:.1f}%)."
                    )
                is_new_best = (not early_stopped) and higher_wr and not (regressed_3p or regressed_4p)
                if is_new_best:
                    state["best_eval_wr"] = wr
                    state["best_eval_floor"] = fl
                    shutil.copy2(latest_ckpt, best_pt)
                    _write_checkpoint_eval(best_pt, panel_summary)
                    _export_best_snm(best_pt, run_dir / ("best_COOP_2P.snm" if is_2p_mode else "best_COOP.snm"))
                    try:
                        release = publish_release(args.run_root)
                        selected = any(
                            entry and Path(entry["checkpoint"]) == best_pt
                            for entry in (release["coop"], release["coop_2p"])
                        )
                        published = "selected for packaging" if selected else "not selected: weaker than the packaged model"
                    except (OSError, ValueError) as exc:
                        published = f"release manifest not updated: {exc}"
                    log(f"NEW BEST {mode_label} A10 MODEL! Saved {best_pt.name}, {published} (WR={wr*100:.1f}%, floor={fl:.1f})")

                _log_eval_tb(run_dir / "tb", summary, float(state["best_eval_wr"]))
                state["last_eval_updates"] = latest_updates
                state["last_eval_time"] = time.time()

                target_wr = args.target_win_rate
                target_2p_wr = getattr(args, "target_2p_win_rate", None)

                def _summary_hits_target(ev_sum: dict[str, Any]) -> bool:
                    if target_wr is None and target_2p_wr is None:
                        return False
                    ev_bp = ev_sum.get("by_party") or {}
                    if args.party_mode == "mixed":
                        if min_3p > 0.0 and "3p" in ev_bp and int(ev_bp["3p"].get("games", 0)) > 0 and float(ev_bp["3p"]["win_rate"]) < min_3p:
                            return False
                        if min_4p > 0.0 and "4p" in ev_bp and int(ev_bp["4p"].get("games", 0)) > 0 and float(ev_bp["4p"]["win_rate"]) < min_4p:
                            return False
                    if target_wr is not None and float(ev_sum.get("win_rate", 0.0)) < target_wr:
                        return False
                    if target_2p_wr is not None:
                        p2 = ev_bp.get("2p") or {}
                        p2_wr = float(p2["win_rate"]) if int(p2.get("games", 0)) > 0 else (float(ev_sum.get("win_rate", 0.0)) if is_2p_mode else 0.0)
                        if p2_wr < target_2p_wr:
                            return False
                    return True

                if (not early_stopped) and not (regressed_3p or regressed_4p) and _summary_hits_target(panel_summary):
                    p2_panel_wr = float((panel_bp.get("2p") or {}).get("win_rate", wr))
                    hit_msg = (
                        f"Panel 2P win rate {p2_panel_wr*100:.1f}% >= target {target_2p_wr*100:.1f}%"
                        if target_2p_wr is not None
                        else f"Panel win rate {wr*100:.1f}% >= target {float(target_wr)*100:.1f}%"
                    )
                    log(f"{hit_msg}; confirming on {args.eval_games} fresh seeds...")
                    confirm = _run_blind_eval_subprocess(
                        checkpoint_path=latest_ckpt,
                        games=args.eval_games,
                        seed_offset=TARGET_CONFIRM_SEED_OFFSET + state["eval_round"],
                        **eval_kwargs,
                    )
                    cbp = confirm.get("by_party") or {}
                    cbp_str = (
                        f" [2P={float((cbp.get('2p') or {}).get('win_rate', 0.0))*100:.1f}%]"
                        if "2p" in cbp
                        else ""
                    )
                    log(f"TARGET CONFIRMATION (u={latest_updates}): {confirm['wins']}/{confirm['games']} ({confirm['win_rate']*100:.1f}%){cbp_str}")
                    if _summary_hits_target(confirm):
                        shutil.copy2(latest_ckpt, run_dir / "ckpt" / f"achieved_target_{args.party_mode}_a10.pt")
                        _atomic_write_json(
                            run_dir / "GOAL_ACHIEVED.json",
                            {
                                **({"target_win_rate": target_wr} if target_wr is not None else {}),
                                **({"target_2p_win_rate": target_2p_wr} if target_2p_wr is not None else {}),
                                "panel": panel_summary,
                                "confirmation": confirm,
                            },
                        )
                        state["goal_achieved"] = True
                        _atomic_write_json(state_path, state)
                        goal_lbl = f"2P {target_2p_wr*100:.1f}%" if target_2p_wr is not None else f"{float(target_wr)*100:.1f}% {mode_label}"
                        log(f"GOAL ACHIEVED: {goal_lbl} A10 win rate confirmed. Stopping trainer cleanly.")
                        _terminate_run_processes(args.run_name)
                        return 0

                # Goal check: 50/50 = 100.0% certified blind eval!
                if summary["games"] >= 50 and summary["wins"] == summary["games"]:
                    achieved_pt = run_dir / "ckpt" / "achieved_100pct_4p_a10.pt"
                    shutil.copy2(latest_ckpt, achieved_pt)
                    _export_best_snm(achieved_pt, run_dir / "achieved_100pct_COOP.snm")
                    _atomic_write_json(run_dir / "GOAL_ACHIEVED.json", summary)
                    state["goal_achieved"] = True
                    _atomic_write_json(state_path, state)
                    log("GOAL ACHIEVED: 50/50 (100.0%) A10 4P Random-Role Co-op Blind Eval! Stopping trainer cleanly.")
                    _terminate_run_processes(args.run_name)
                    return 0
            except Exception as exc:
                log(f"Blind eval failed (will retry next cycle): {exc!r}")
                state["last_eval_updates"] = latest_updates
                state["last_eval_time"] = time.time()
            finally:
                if paused_for_eval and not state.get("goal_achieved"):
                    log(f"Resuming trainer after exclusive blind eval (profile={state['profile']}, lr={cur_lr:.2e})...")
                    _launch_trainer(args.run_name, args.run_root, state["profile"], lr=cur_lr)
                    state["last_launch_time"] = time.time()
                    time.sleep(20)

        state["last_tick"] = time.strftime("%Y-%m-%d %H:%M:%S")
        state["latest_updates"] = latest_updates
        state["latest_samples"] = latest_samples
        state["latest_diag"] = diag
        _atomic_write_json(state_path, state)

        if args.once:
            log("--once tick completed.")
            return 0
        time.sleep(args.poll_s)


def main() -> int:
    ap = argparse.ArgumentParser(description="Autopilot supervisor for A10 4P random-role co-op PPO training.")
    ap.add_argument("--run-name", default="spirenet_coop_a10_all6")
    ap.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    ap.add_argument("--profile", choices=tuple(PROFILE_PRESET_MAP.keys()), default="lite")
    ap.add_argument("--party-mode", choices=("mixed", "2p", "4p"), default="mixed")
    ap.add_argument("--poll-s", type=float, default=30.0)
    ap.add_argument("--keep-milestones", type=int, default=8, help="Periodic ckpt/u<updates>.pt snapshots to retain (0 = keep all).")
    ap.add_argument("--stall-timeout-s", type=float, default=900.0)
    ap.add_argument("--eval-every-updates", type=int, default=240)
    ap.add_argument("--eval-interval-s", type=float, default=14400.0)
    ap.add_argument("--eval-min-updates", type=int, default=120, help="Updates required before --eval-interval-s may trigger an eval.")
    ap.add_argument("--eval-games", type=int, default=None, help=f"Default: {PAUSED_EVAL_GAMES} with --eval-pause-trainer, else 48.")
    ap.add_argument("--eval-stage1-games", type=int, default=0, help="Optional Stage-1 slice size (e.g. 200 of 600) for two-stage early-stopping blind eval (0 = run full panel).")
    ap.add_argument("--eval-early-stop-z", type=float, default=1.28, help="One-sided z threshold for Stage-1 early stopping (higher = more conservative, default 1.28).")
    ap.add_argument("--eval-workers", type=int, default=None, help=f"Default: {PAUSED_EVAL_WORKERS} with --eval-pause-trainer, else 4 (capped by free RAM).")
    ap.add_argument("--eval-max-decisions", type=int, default=EVAL_MAX_DECISIONS_PER_SEAT, help=f"Per-seat decision cap for blind eval (host limit = cap * n_seats; default: {EVAL_MAX_DECISIONS_PER_SEAT}).")
    ap.add_argument("--eval-device", choices=("auto", "cpu", "cuda"), default="auto", help="Device for blind eval subprocess (use 'cuda' with --eval-pause-trainer for fast zero-contention eval).")
    ap.add_argument("--eval-pause-trainer", action="store_true", help="Temporarily pause trainer during periodic blind eval so GPU/CPU are 100% exclusive (prevents WDDM VRAM contention & CPU timeouts), then auto-resume.")
    ap.add_argument("--target-win-rate", type=float, default=None, help="Stop once the panel overall win rate reaches this (0-1) and an equally large eval on fresh seeds confirms it.")
    ap.add_argument("--target-2p-win-rate", type=float, default=None, help="Stop once the panel 2P win rate reaches this (0-1) without 3P/4P regression and an equally large fresh-seed eval confirms it.")
    ap.add_argument("--auto-upgrade-full", action="store_true", default=True)
    ap.add_argument("--skip-a5-ramp", action="store_true", help="Start 2P autopilot directly at pure A10 hard-lineup mining (automatic for full_2p_universal_wsl).")
    ap.add_argument("--solo-anchor-share", type=float, default=None, help="Optional share (0..0.4) of 1P A10 anchor games mixed into 2P curriculum for solo-only teacher distillation (default: from policy preset).")
    ap.add_argument("--no-auto-tune", action="store_true", help="Disable closed-loop runtime_overrides.json auto-tuning.")
    ap.add_argument("--once", action="store_true")
    # Subprocess mode for memory-isolated blind evaluation
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--eval-seed-offset", type=int, default=1)
    ap.add_argument("--eval-job-start", type=int, default=0)
    ap.add_argument("--eval-job-end", type=int, default=None)
    ap.add_argument("--eval-out", type=Path, default=None)
    args = ap.parse_args()
    if args.eval_games is None:
        args.eval_games = PAUSED_EVAL_GAMES if args.eval_pause_trainer else 48
    if args.eval_workers is None:
        args.eval_workers = PAUSED_EVAL_WORKERS if args.eval_pause_trainer else 4

    if args.eval_only:
        ckpt = args.checkpoint or (args.run_root / args.run_name / "ckpt" / "latest.pt")
        summary = run_blind_eval_4p_a10(
            checkpoint_path=ckpt,
            games=args.eval_games,
            workers=args.eval_workers,
            seed_offset=args.eval_seed_offset,
            ascension=10,
            party_mode=args.party_mode,
            eval_device=args.eval_device,
            job_start=args.eval_job_start,
            job_end=args.eval_job_end,
            max_episode_decisions=args.eval_max_decisions,
        )
        if args.eval_out is not None:
            _atomic_write_json(args.eval_out, summary)
        print(json.dumps({k: v for k, v in summary.items() if k != "details"}, indent=2))
        return 0

    return run_autopilot_loop(args)


if __name__ == "__main__":
    raise SystemExit(main())
