"""Packaging and release scripts: installer format and the Workshop DLL audit."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from package_player_mod import AUDIT_PROJECT, write_installer  # noqa: E402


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
