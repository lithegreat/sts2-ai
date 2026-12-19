"""Phase 2A isolated worker sandbox and Windows Job Object helpers.

This module intentionally only uses loopback TCP and never writes to the real game
install, real SlayTheSpire2 user-data directory, or Steam userdata directory.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wintypes
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

MAGIC = b"S2RL"
PROTOCOL_VERSION = 3
FRAME_HEADER = struct.Struct("<4sHHI")
MAX_PAYLOAD_BYTES = 1_048_576
REAL_SETTINGS = Path(
    r"C:\Users\lithe\AppData\Roaming\SlayTheSpire2\steam\76561199028656798\settings.save"
)
WORKSPACE = Path(r"D:\ss_ai")
DEFAULT_RUNTIME = WORKSPACE / "runtime"
DEFAULT_GAME_ROOT = DEFAULT_RUNTIME / "game"
DEFAULT_WORKERS_ROOT = DEFAULT_RUNTIME / "workers"
DEFAULT_HEADLESS_HOST_EXE = (
    WORKSPACE / "src" / "Sts2Rl.HeadlessHost" / "bin" / "Release" / "net9.0" / "Sts2Rl.HeadlessHost.exe"
)
DEFAULT_HEADLESS_GAME_DIR = WORKSPACE / "third_party" / "spirenet" / "host" / "game"

CREATE_NO_WINDOW = 0x08000000
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS = 9
PROCESS_SET_QUOTA = 0x0100
PROCESS_TERMINATE = 0x0001
SYNCHRONIZE = 0x00100000
INFINITE = 0xFFFFFFFF


class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", wintypes.LARGE_INTEGER),
        ("PerJobUserTimeLimit", wintypes.LARGE_INTEGER),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class IO_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_uint64),
        ("WriteOperationCount", ctypes.c_uint64),
        ("OtherOperationCount", ctypes.c_uint64),
        ("ReadTransferCount", ctypes.c_uint64),
        ("WriteTransferCount", ctypes.c_uint64),
        ("OtherTransferCount", ctypes.c_uint64),
    ]


class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
        ("IoInfo", IO_COUNTERS),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", wintypes.DWORD),
        ("dwMemoryLoad", wintypes.DWORD),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


def get_system_memory_gb() -> tuple[float, float]:
    """Return (available_ram_gb, total_ram_gb) via Win32 GlobalMemoryStatusEx."""
    if os.name != "nt":
        return (16.0, 32.0)
    stat = MEMORYSTATUSEX()
    stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    if not kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
        return (16.0, 32.0)
    gib = float(1024 ** 3)
    return (stat.ullAvailPhys / gib, stat.ullTotalPhys / gib)


def get_process_memory_gb(pid: int) -> tuple[float, float]:
    """Return (working_set_gb, private_commit_gb) for a single PID via Win32 PSAPI."""
    if os.name != "nt" or pid <= 0:
        return (0.0, 0.0)
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(PROCESS_MEMORY_COUNTERS_EX),
        wintypes.DWORD,
    ]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
    if not handle:
        return (0.0, 0.0)
    try:
        pmc = PROCESS_MEMORY_COUNTERS_EX()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS_EX)
        if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            return (0.0, 0.0)
        gib = float(1024 ** 3)
        return (pmc.WorkingSetSize / gib, pmc.PrivateUsage / gib)
    finally:
        kernel32.CloseHandle(handle)


def get_training_ram_gb(worker_pids: Sequence[int]) -> float:
    """Measure real physical RAM (GiB) used ONLY by training (Python + active workers).

    Ignores Windows and unrelated apps (VS Code, Chrome, Steam, etc.) so OS Memory
    Compression / paging can reclaim idle background apps without throttling workers.
    With DOTNET_EnableWriteXorExecute=0, worker PrivateUsage captures both GC heap and
    per-process JIT code while excluding shared read-only OS/.NET/sts2.dll image pages
    (counted once as a 0.15 GiB shared baseline).
    """
    py_ws, _ = get_process_memory_gb(os.getpid())
    workers_ram = 0.0
    alive = 0
    for pid in worker_pids:
        if pid <= 0:
            continue
        ws, priv = get_process_memory_gb(pid)
        if ws > 0.0 or priv > 0.0:
            alive += 1
            workers_ram += min(ws, priv) if (ws > 0.0 and priv > 0.0) else max(ws, priv)
    shared_img = 0.15 if alive > 0 else 0.0
    return py_ws + workers_ram + shared_img


class JobObject:
    """Kill-on-close Job Object. Closing the handle kills every process in the job."""

    def __init__(self) -> None:
        if os.name != "nt":
            raise RuntimeError("JobObject is Windows-only")
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
        kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        kernel32.SetInformationJobObject.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            wintypes.LPVOID,
            wintypes.DWORD,
        ]
        kernel32.SetInformationJobObject.restype = wintypes.BOOL
        kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        self._kernel32 = kernel32
        self._handle = kernel32.CreateJobObjectW(None, None)
        if not self._handle:
            raise ctypes.WinError(ctypes.get_last_error())
        info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        ok = kernel32.SetInformationJobObject(
            self._handle,
            JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
            ctypes.byref(info),
            ctypes.sizeof(info),
        )
        if not ok:
            self.close()
            raise ctypes.WinError(ctypes.get_last_error())

    def assign(self, process_handle: int) -> None:
        ok = self._kernel32.AssignProcessToJobObject(self._handle, wintypes.HANDLE(process_handle))
        if not ok:
            raise ctypes.WinError(ctypes.get_last_error())

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._kernel32.CloseHandle(self._handle)
            self._handle = None


def _rmtree(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)


def write_isolated_settings(path: Path, *, fps_limit: int = 60, extra: Mapping[str, object] | None = None) -> None:
    source = json.loads(REAL_SETTINGS.read_text(encoding="utf-8"))
    source["mod_settings"] = {"mods_enabled": True, "mod_list": []}
    source["full_console"] = True
    source["fps_limit"] = int(fps_limit)
    source["skip_intro_logo"] = True
    source["language"] = "eng"
    source["volume_master"] = 0.0
    source["volume_bgm"] = 0.0
    source["volume_sfx"] = 0.0
    source["volume_ambience"] = 0.0
    if extra:
        for key, value in extra.items():
            source[key] = value
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(source, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")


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
    local = root / "AppData" / "Local"
    temp = root / "Temp"
    userprofile = root / "UserProfile"
    return WorkerPaths(
        worker_id=worker_id,
        root=root,
        roaming=roaming,
        local=local,
        temp=temp,
        userprofile=userprofile,
        settings=roaming / "SlayTheSpire2" / "default" / "1" / "settings.save",
        bridge_log=root / "bridge.log",
        bridge_port=root / "bridge.port",
        stdout_log=root / "process_stdout.log",
    )


def prepare_worker(
    worker_id: int,
    *,
    workers_root: Path = DEFAULT_WORKERS_ROOT,
    clean: bool = True,
    fps_limit: int = 60,
    settings_extra: Mapping[str, object] | None = None,
) -> WorkerPaths:
    paths = worker_paths(worker_id, workers_root)
    if clean:
        _rmtree(paths.root)
    for d in (paths.roaming, paths.local, paths.temp, paths.userprofile, paths.game_user_dir):
        d.mkdir(parents=True, exist_ok=True)
    write_isolated_settings(paths.settings, fps_limit=fps_limit, extra=settings_extra)
    return paths


def isolated_env(paths: WorkerPaths, *, parent_pid: int | None = None, watch_stdin: bool = True) -> dict[str, str]:
    env = dict(os.environ)
    env["APPDATA"] = str(paths.roaming)
    env["LOCALAPPDATA"] = str(paths.local)
    env["TEMP"] = str(paths.temp)
    env["TMP"] = str(paths.temp)
    env["USERPROFILE"] = str(paths.userprofile)
    env["HOME"] = str(paths.userprofile)
    env["STS2RL_PARENT_PID"] = str(parent_pid if parent_pid is not None else os.getpid())
    env["STS2RL_WATCH_STDIN"] = "1" if watch_stdin else "0"
    env["STS2RL_BRIDGE_LOG"] = str(paths.bridge_log)
    env["STS2RL_BRIDGE_PORT_FILE"] = str(paths.bridge_port)
    env["STS2RL_WORKER_ID"] = str(paths.worker_id)
    return env


def prepare_headless_host_worker(
    worker_id: int,
    *,
    workers_root: Path = DEFAULT_WORKERS_ROOT,
    clean: bool = True,
) -> WorkerPaths:
    paths = worker_paths(worker_id, workers_root)
    if clean:
        _rmtree(paths.root)
    paths.root.mkdir(parents=True, exist_ok=True)
    paths.temp.mkdir(parents=True, exist_ok=True)
    return paths


def launch_headless_host(
    paths: WorkerPaths,
    *,
    exe_path: Path = DEFAULT_HEADLESS_HOST_EXE,
    game_dir: Path = DEFAULT_HEADLESS_GAME_DIR,
    job: JobObject | None = None,
    parent_pid: int | None = None,
    watch_stdin: bool = True,
    use_stdio: bool = False,
) -> tuple[subprocess.Popen[bytes], object]:
    if not exe_path.exists():
        raise FileNotFoundError(exe_path)
    if not (game_dir / "sts2.dll").exists():
        raise FileNotFoundError(game_dir / "sts2.dll")
    env = isolated_env(paths, parent_pid=parent_pid, watch_stdin=False if use_stdio else watch_stdin)
    env["SPIREHOST_GAME_DIR"] = str(game_dir)
    # Low-memory .NET 9 GC profile (~140 MiB/worker) matching SpireHost linux_lowmem/windows settings.
    env["DOTNET_gcServer"] = "0"
    env["DOTNET_gcConcurrent"] = "0"
    env["DOTNET_GCConserveMemory"] = "9"
    env["DOTNET_PROCESSOR_COUNT"] = "1"
    env["DOTNET_EnableDiagnostics"] = "0"
    # Disable W^X anonymous dual-mapping so JIT code lives in standard PrivateUsage
    # (saves ~22 MiB commit/worker and makes per-worker physical RAM directly measurable).
    env["DOTNET_EnableWriteXorExecute"] = "0"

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
        job.assign(int(proc._handle))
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
    # TestMode.IsTestRunFromCmdline() checks for any user arg containing this
    # marker. SentryService.Initialize() returns before creating any SDK state,
    # so no DSN/crashpad/native Sentry session is started. Logger also keeps the
    # normal console printer under --headless.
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
            raise RuntimeError(f"worker exited before IPC port file: rc={proc.returncode} stdout={_tail(paths.stdout_log)} bridge={_tail(paths.bridge_log)}")
        time.sleep(0.05)
    raise TimeoutError(f"timed out waiting for bridge port; last={last!r} stdout={_tail(paths.stdout_log)} bridge={_tail(paths.bridge_log)}")


def _tail(path: Path, limit: int = 1500) -> str:
    if not path.exists():
        return "<missing>"
    text = path.read_text(encoding="utf-8", errors="replace")
    return text[-limit:]


class BridgeClient:
    """One persistent loopback TCP connection with compact binary frames."""

    def __init__(self, port: int, timeout: float = 120.0) -> None:
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sock.settimeout(timeout)
        self.sock.connect(("127.0.0.1", port))
        self.port = port

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass

    def __enter__(self) -> "BridgeClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def command(self, payload: bytes) -> bytes:
        if not payload:
            raise ValueError("empty payload")
        self.sock.sendall(FRAME_HEADER.pack(MAGIC, PROTOCOL_VERSION, 0, len(payload)) + payload)
        header = self._recv_exact(FRAME_HEADER.size)
        magic, version, flags, length = FRAME_HEADER.unpack(header)
        if magic != MAGIC or version != PROTOCOL_VERSION or flags != 0 or length > MAX_PAYLOAD_BYTES:
            raise RuntimeError(f"bad reply header: {header!r}")
        return self._recv_exact(length)

    def _recv_exact(self, count: int) -> bytes:
        chunks = bytearray()
        while len(chunks) < count:
            chunk = self.sock.recv(count - len(chunks))
            if not chunk:
                raise ConnectionError("bridge closed connection")
            chunks.extend(chunk)
        return bytes(chunks)

    def ping(self) -> str:
        reply = self.command(b"\x01")
        if reply[0] != 0:
            raise RuntimeError(f"ping error: {reply[1:].decode('utf-8', 'replace')}")
        return reply[1:].decode("utf-8")

    def read_text(self, opcode: int, arg: bytes = b"") -> str:
        reply = self.command(bytes([opcode]) + arg)
        text = reply[1:].decode("utf-8", "replace")
        if reply[0] != 0:
            raise RuntimeError(f"opcode {opcode} error: {text}")
        return text


class StdioBridgeClient:
    """Zero-TCP binary pipe IPC client speaking S2RL v3 over child stdin/stdout."""

    def __init__(self, proc: subprocess.Popen[bytes]) -> None:
        if proc.stdin is None or proc.stdout is None:
            raise ValueError("process must be started with stdin=PIPE and stdout=PIPE")
        self._stdin = proc.stdin
        self._stdout = proc.stdout
        self.port = 0

    def close(self) -> None:
        for stream in (self._stdin, self._stdout):
            try:
                stream.close()
            except OSError:
                pass

    def __enter__(self) -> "StdioBridgeClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def command(self, payload: bytes) -> bytes:
        if not payload:
            raise ValueError("empty payload")
        self._stdin.write(FRAME_HEADER.pack(MAGIC, PROTOCOL_VERSION, 0, len(payload)) + payload)
        self._stdin.flush()
        header = self._recv_exact(FRAME_HEADER.size)
        magic, version, flags, length = FRAME_HEADER.unpack(header)
        if magic != MAGIC or version != PROTOCOL_VERSION or flags != 0 or length > MAX_PAYLOAD_BYTES:
            raise RuntimeError(f"bad stdio reply header: {header!r}")
        return self._recv_exact(length)

    def _recv_exact(self, count: int) -> bytes:
        chunks = bytearray()
        while len(chunks) < count:
            chunk = self._stdout.read(count - len(chunks))
            if not chunk:
                raise ConnectionError("stdio bridge closed pipe")
            chunks.extend(chunk)
        return bytes(chunks)

    def ping(self) -> str:
        reply = self.command(b"\x01")
        if reply[0] != 0:
            raise RuntimeError(f"ping error: {reply[1:].decode('utf-8', 'replace')}")
        return reply[1:].decode("utf-8")

    def read_text(self, opcode: int, arg: bytes = b"") -> str:
        reply = self.command(bytes([opcode]) + arg)
        text = reply[1:].decode("utf-8", "replace")
        if reply[0] != 0:
            raise RuntimeError(f"opcode {opcode} error: {text}")
        return text


def process_rss_bytes(pid: int) -> tuple[int, int, int]:
    """Return (WorkingSetSize, PeakWorkingSetSize, PrivateUsage) using psutil-free Win32."""
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    PROCESS_VM_READ = 0x0010
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ, False, pid)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
                ("PrivateUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS_EX()
        counters.cb = ctypes.sizeof(counters)
        ok = psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb)
        if not ok:
            raise ctypes.WinError(ctypes.get_last_error())
        return int(counters.WorkingSetSize), int(counters.PeakWorkingSetSize), int(counters.PrivateUsage)
    finally:
        kernel32.CloseHandle(handle)


class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", wintypes.DWORD),
        ("dwMemoryLoad", wintypes.DWORD),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


def memory_status() -> dict[str, int]:
    """Return host physical memory counters in bytes via GlobalMemoryStatusEx."""
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(MEMORYSTATUSEX)]
    kernel32.GlobalMemoryStatusEx.restype = wintypes.BOOL
    status = MEMORYSTATUSEX()
    status.dwLength = ctypes.sizeof(status)
    if not kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise ctypes.WinError(ctypes.get_last_error())
    return {
        "total_phys": int(status.ullTotalPhys),
        "avail_phys": int(status.ullAvailPhys),
        "total_pagefile": int(status.ullTotalPageFile),
        "avail_pagefile": int(status.ullAvailPageFile),
        "memory_load_pct": int(status.dwMemoryLoad),
    }


def visible_windows_for_pid(pid: int) -> list[str]:
    """Return [title/class] for visible top-level windows owned by pid."""
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    user32.EnumWindows.argtypes = [WNDENUMPROC, wintypes.LPARAM]
    user32.EnumWindows.restype = wintypes.BOOL
    user32.IsWindowVisible.argtypes = [wintypes.HWND]
    user32.IsWindowVisible.restype = wintypes.BOOL
    user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    user32.GetWindowThreadProcessId.restype = wintypes.DWORD
    user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    user32.GetWindowTextLengthW.restype = ctypes.c_int
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetWindowTextW.restype = ctypes.c_int
    user32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetClassNameW.restype = ctypes.c_int

    found: list[str] = []

    def _cb(hwnd: int, _lparam: int) -> bool:
        owner = wintypes.DWORD(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
        if owner.value != pid:
            return True
        if not user32.IsWindowVisible(hwnd):
            return True
        tlen = max(0, int(user32.GetWindowTextLengthW(hwnd)))
        tbuf = ctypes.create_unicode_buffer(tlen + 2)
        user32.GetWindowTextW(hwnd, tbuf, tlen + 1)
        cbuf = ctypes.create_unicode_buffer(256)
        user32.GetClassNameW(hwnd, cbuf, 255)
        found.append(f"{cbuf.value}:{tbuf.value}")
        return True

    user32.EnumWindows(WNDENUMPROC(_cb), 0)
    return found


def list_game_processes() -> list[tuple[int, str]]:
    """Return [(pid, name)] for running SlayTheSpire2.exe processes via tasklist."""
    out = subprocess.check_output(
        ["tasklist", "/FI", "IMAGENAME eq SlayTheSpire2.exe", "/FO", "CSV", "/NH"],
        creationflags=CREATE_NO_WINDOW,
    ).decode("utf-8", errors="replace")
    result: list[tuple[int, str]] = []
    for line in out.splitlines():
        line = line.strip()
        if not line or line.upper().startswith("INFO:"):
            continue
        parts = [p.strip('"') for p in line.split('","')]
        if len(parts) >= 2 and parts[0].lower() == "slaythespire2.exe":
            result.append((int(parts[1]), parts[0]))
    return result
