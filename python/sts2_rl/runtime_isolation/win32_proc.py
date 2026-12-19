"""Windows JobObject, process memory telemetry, and window/process helpers."""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wintypes
import os
import subprocess
from typing import Sequence

CREATE_NO_WINDOW = 0x08000000
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS = 9
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
PROCESS_VM_READ = 0x0010
_GIB = float(1024 ** 3)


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


def memory_status() -> dict[str, int]:
    """Return host physical memory counters in bytes via GlobalMemoryStatusEx."""
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(MEMORYSTATUSEX)]
    kernel32.GlobalMemoryStatusEx.restype = wintypes.BOOL
    stat = MEMORYSTATUSEX()
    stat.dwLength = ctypes.sizeof(stat)
    if not kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
        raise ctypes.WinError(ctypes.get_last_error())
    return {
        "total_phys": int(stat.ullTotalPhys),
        "avail_phys": int(stat.ullAvailPhys),
        "total_pagefile": int(stat.ullTotalPageFile),
        "avail_pagefile": int(stat.ullAvailPageFile),
        "memory_load_pct": int(stat.dwMemoryLoad),
    }


def get_system_memory_gb() -> tuple[float, float]:
    """Return (available_ram_gb, total_ram_gb) via Win32 GlobalMemoryStatusEx."""
    if os.name != "nt":
        return (16.0, 32.0)
    try:
        st = memory_status()
        return (st["avail_phys"] / _GIB, st["total_phys"] / _GIB)
    except OSError:
        return (16.0, 32.0)


def process_rss_bytes(pid: int, *, access: int = PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ) -> tuple[int, int, int]:
    """Return (WorkingSetSize, PeakWorkingSetSize, PrivateUsage) in bytes via Win32 PSAPI."""
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS_EX), wintypes.DWORD]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL

    handle = kernel32.OpenProcess(access, False, int(pid))
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        pmc = PROCESS_MEMORY_COUNTERS_EX()
        pmc.cb = ctypes.sizeof(pmc)
        if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return int(pmc.WorkingSetSize), int(pmc.PeakWorkingSetSize), int(pmc.PrivateUsage)
    finally:
        kernel32.CloseHandle(handle)


def get_process_memory_gb(pid: int) -> tuple[float, float]:
    """Return (working_set_gb, private_commit_gb) for a single PID."""
    if os.name != "nt" or pid <= 0:
        return (0.0, 0.0)
    try:
        ws, _, priv = process_rss_bytes(pid, access=PROCESS_QUERY_LIMITED_INFORMATION)
        return (ws / _GIB, priv / _GIB)
    except OSError:
        return (0.0, 0.0)


def get_training_ram_gb(worker_pids: Sequence[int]) -> float:
    """Measure physical RAM (GiB) used only by training (Python + active workers)."""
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
    return py_ws + workers_ram + (0.15 if alive > 0 else 0.0)


class JobObject:
    """Kill-on-close Job Object. Closing the handle kills every process in the job."""

    def __init__(self) -> None:
        if os.name != "nt":
            raise RuntimeError("JobObject is Windows-only")
        self._handle: int | None = None
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
        kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        kernel32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD]
        kernel32.SetInformationJobObject.restype = wintypes.BOOL
        kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        self._kernel32 = kernel32

        handle = kernel32.CreateJobObjectW(None, None)
        if not handle:
            raise ctypes.WinError(ctypes.get_last_error())
        self._handle = handle
        info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not kernel32.SetInformationJobObject(
            handle, JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS, ctypes.byref(info), ctypes.sizeof(info)
        ):
            self.close()
            raise ctypes.WinError(ctypes.get_last_error())

    def assign(self, process_handle: int) -> None:
        if not self._kernel32.AssignProcessToJobObject(self._handle, wintypes.HANDLE(process_handle)):
            raise ctypes.WinError(ctypes.get_last_error())

    def close(self) -> None:
        if self._handle:
            self._kernel32.CloseHandle(self._handle)
            self._handle = None


def visible_windows_for_pid(pid: int) -> list[str]:
    """Return [class:title] for visible top-level windows owned by pid."""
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
        if owner.value != pid or not user32.IsWindowVisible(hwnd):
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
