from __future__ import annotations

import sys
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
ROOT = TESTS_DIR.parents[1]
PYTHON_DIR = ROOT / "python"

for candidate in (str(PYTHON_DIR), str(TESTS_DIR)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)
