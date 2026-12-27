"""Shared paths, role lineup combinations, and seed constants for SpireNet co-op tooling."""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

from sts2_export import DEFAULT_LOC_JSON

from .seeds import DOMAIN_BIT

REPO_ROOT = Path(__file__).resolve().parents[2]
SPIRENET_ROOT = REPO_ROOT / "third_party" / "spirenet"
SPIRENET_PY = SPIRENET_ROOT / "py"
HOST_EXE = SPIRENET_ROOT / "host" / "out" / "bin" / "SpireHost" / "release" / (
    "SpireHost.exe" if sys.platform == "win32" else "SpireHost"
)
HOST_VOCAB_DIR = SPIRENET_ROOT / "host" / "vocab"


def default_real_host_config(*, search: bool = False) -> Path:
    """Return the platform-appropriate SpireHost launch TOML (windows.toml vs low-memory Linux configs)."""
    hosts_dir = SPIRENET_PY / "configs" / "hosts"
    if sys.platform == "win32":
        return hosts_dir / "windows.toml"
    if search:
        lowmem_search = REPO_ROOT / "configs" / "coop" / "hosts" / "linux_search_lowmem.toml"
        return lowmem_search if lowmem_search.is_file() else (hosts_dir / "linux_search.toml")
    lowmem_plain = hosts_dir / "linux_lowmem.toml"
    return lowmem_plain if lowmem_plain.is_file() else (hosts_dir / "linux.toml")

DEFAULT_RUN_ROOT = REPO_ROOT / "artifacts" / "runs"
V21_DIR = REPO_ROOT / ".tools" / "spirenet-weights" / "v2.1"
V22_DIR = REPO_ROOT / ".tools" / "spirenet-weights" / "v2.2"
OLD_VOCAB_DIR = REPO_ROOT / "third_party" / "spire-advisor" / "vocab"
DEFAULT_INIT_CKPT = V21_DIR / "FOOL-S44f-v186154-ema.pt"
DEFAULT_UNIVERSAL_CKPT = (
    REPO_ROOT / "third_party" / "spirenet-universal" / "weights" / "UNIVERSAL-distill-u3734-291M-ema.pt"
)
DEFAULT_UNIVERSAL_OUTCOME_HEAD = REPO_ROOT / "schemas" / "spirenet" / "universal_outcome_head.pt"
DEFAULT_COOP_4P_BEST = DEFAULT_RUN_ROOT / "spirenet_coop_a10_all6" / "ckpt" / "best_coop_4p_a10.pt"
DEFAULT_REMOVAL_RATINGS = SPIRENET_PY / "configs" / "removal-ratings.json"

ALL_ROLES: tuple[str, ...] = ("IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL")
ALL_15_DISTINCT_2P: tuple[str, ...] = tuple("+".join(sorted(c)) for c in itertools.combinations(ALL_ROLES, 2))
DUPLICATE_2P: tuple[str, ...] = tuple(f"{r}+{r}" for r in ALL_ROLES)
ALL_21_RANDOM_2P: tuple[str, ...] = ALL_15_DISTINCT_2P + DUPLICATE_2P
ALL_20_DISTINCT_3P: tuple[str, ...] = tuple("+".join(sorted(c)) for c in itertools.combinations(ALL_ROLES, 3))
DUPLICATE_3P: tuple[str, ...] = (
    "+".join(sorted(["IRONCLAD", "IRONCLAD", "SILENT"])),
    "+".join(sorted(["SILENT", "SILENT", "DEFECT"])),
    "+".join(sorted(["DEFECT", "DEFECT", "REGENT"])),
    "+".join(sorted(["REGENT", "REGENT", "NECROBINDER"])),
    "+".join(sorted(["NECROBINDER", "NECROBINDER", "FOOL"])),
    "+".join(sorted(["FOOL", "FOOL", "IRONCLAD"])),
)
ALL_26_RANDOM_3P: tuple[str, ...] = ALL_20_DISTINCT_3P + DUPLICATE_3P
ALL_15_DISTINCT_4P: tuple[str, ...] = tuple("+".join(sorted(c)) for c in itertools.combinations(ALL_ROLES, 4))
DUPLICATE_4P: tuple[str, ...] = (
    "+".join(sorted(["IRONCLAD", "IRONCLAD", "SILENT", "DEFECT"])),
    "+".join(sorted(["SILENT", "SILENT", "REGENT", "NECROBINDER"])),
    "+".join(sorted(["DEFECT", "DEFECT", "IRONCLAD", "FOOL"])),
    "+".join(sorted(["REGENT", "REGENT", "SILENT", "FOOL"])),
    "+".join(sorted(["NECROBINDER", "NECROBINDER", "DEFECT", "REGENT"])),
    "+".join(sorted(["FOOL", "FOOL", "IRONCLAD", "NECROBINDER"])),
)
ALL_21_RANDOM_4P: tuple[str, ...] = ALL_15_DISTINCT_4P + DUPLICATE_4P

# Single source of truth for disjoint evaluation seed domain [0x80000000, 0xFFFFFFFF].
EVAL_SEED_BASE: int = DOMAIN_BIT
