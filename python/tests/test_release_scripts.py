"""Packaging and release scripts, plus the repository-wide ban on hardcoded machine paths."""
from __future__ import annotations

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
