from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

TESTS_DIR = Path(__file__).resolve().parent
ROOT = TESTS_DIR.parents[1]
PYTHON_DIR = ROOT / "python"

for candidate in (str(PYTHON_DIR), str(TESTS_DIR)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)


@pytest.fixture(scope="session")
def csharp_fixture_frames() -> dict[str, bytes]:
    """Run the C# contract tests once and capture their emitted binary frames."""
    project = ROOT / "tests" / "Sts2Rl.Tests" / "Sts2Rl.Tests.csproj"
    env = os.environ.copy()
    env["DOTNET_NOLOGO"] = "1"
    env["DOTNET_CLI_TELEMETRY_OPTOUT"] = "1"
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    completed = subprocess.run(
        [
            "dotnet", "run", "--project", str(project),
            "--configuration", "Release", "--", "--emit-fixtures",
        ],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=180,
        check=False,
    )
    if completed.returncode != 0:
        raise AssertionError(
            "C# contract tests failed:\n"
            f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
        )

    frames: dict[str, bytes] = {}
    for line in completed.stdout.splitlines():
        if line.startswith("S2RL_FIXTURE "):
            parts = line.split()
            if len(parts) != 3:
                raise AssertionError(f"Malformed fixture line: {line!r}")
            frames[parts[1]] = bytes.fromhex(parts[2])

    for required in ("world_a", "world_b", "visible_mutation"):
        if required not in frames:
            raise AssertionError(f"Missing C# fixture frame: {required}")
    return frames
