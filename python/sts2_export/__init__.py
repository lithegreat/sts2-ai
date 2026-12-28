"""Model export and release tooling for the player mod. Never imports the training package ``sts2_rl``."""
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CORE_ROOT = REPO_ROOT / "third_party" / "sts2-ai-core"
# Training observations and exported models must be encoded with the same tables.
DEFAULT_LOC_JSON = CORE_ROOT / "schemas" / "spirenet" / "fair-localization-eng.json"
