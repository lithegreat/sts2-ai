"""Model export and release tooling for the player mod. Never imports the training package ``sts2_rl``."""
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
# Training observations and exported models must be encoded with the same tables.
DEFAULT_LOC_JSON = REPO_ROOT / "schemas" / "spirenet" / "fair-localization-eng.json"
