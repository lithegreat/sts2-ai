"""Declarative 3-layer configuration loader (hardware / rewards / policy) and run manifest auditing.

Eliminates editing Python source code to tweak training parameters:
  1. Hardware preset (``configs/coop/hardware/*.json``): VRAM/CPU roofline (workers, micro_tokens, batching).
  2. Reward preset   (``configs/coop/rewards/*.json``): immutable per-phase reward contract & shaping fade.
  3. Policy preset   (``configs/coop/policy/*.json``): PPO exploration, hard-case, and auto-tune target ranges.

All three layers merge cleanly into a ``spire.train`` config dict, support validated dot-path CLI
``--override key.path=value`` patches, and record an immutable provenance snapshot in
``<run_dir>/manifest.json`` + ``<run_dir>/configs/`` + append-only ``<run_dir>/config_history.jsonl``.
"""
from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from .spirenet_common import REPO_ROOT

CONFIGS_COOP_DIR = REPO_ROOT / "configs" / "coop"

# Backward-compatible profile aliases -> (hardware, rewards, policy)
PROFILE_PRESET_MAP: dict[str, tuple[str, str, str]] = {
    "lite": ("lite", "a10_standard", "mixed_a10"),
    "full": ("rtx5070_4p", "a10_standard", "mixed_a10"),
    "full_2p": ("rtx5070_2p", "a10_2p_ramp", "2p_a10"),
    "full_2p_wsl": ("rtx5070_2p_wsl", "a10_2p_ramp", "2p_a10_wsl_fork"),
    "full_2p_universal_wsl": ("rtx5070_2p_universal_wsl", "a10_win_polish", "2p_a10_universal_wsl"),
    "full_universal_wsl": ("rtx5070_universal_wsl", "a10_win_polish", "mixed_a10_universal_wsl"),
    "full_4p_v22": ("rtx5070_4p_v22", "a10_win_polish", "4p_v22_a10"),
}

_ALLOWED_OVERRIDE_ROOTS = frozenset(
    {"ppo", "rewards", "hard_case", "random_ban", "actor", "hosts", "learner", "rollout", "episodes", "model", "tokenizer"}
)


def _load_preset(category: str, name_or_path: str) -> dict[str, Any]:
    candidate = Path(name_or_path)
    if candidate.is_file():
        return json.loads(candidate.read_text(encoding="utf-8"))
    stem = name_or_path[:-5] if name_or_path.endswith(".json") else name_or_path
    path = CONFIGS_COOP_DIR / category / f"{stem}.json"
    if not path.is_file():
        avail = sorted(p.stem for p in (CONFIGS_COOP_DIR / category).glob("*.json"))
        raise FileNotFoundError(f"Unknown {category} preset {name_or_path!r}; available: {avail}")
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_preset_triad(
    profile_name: str,
    *,
    hw_preset: str | None = None,
    reward_preset: str | None = None,
    policy_preset: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, str]]:
    if profile_name not in PROFILE_PRESET_MAP:
        raise ValueError(f"Unknown profile {profile_name!r}; expected one of {tuple(PROFILE_PRESET_MAP)}")
    def_hw, def_rew, def_pol = PROFILE_PRESET_MAP[profile_name]
    hw_name = hw_preset or def_hw
    rew_name = reward_preset or def_rew
    pol_name = policy_preset or def_pol
    return (
        _load_preset("hardware", hw_name),
        _load_preset("rewards", rew_name),
        _load_preset("policy", pol_name),
        {"profile": profile_name, "hardware": hw_name, "rewards": rew_name, "policy": pol_name},
    )


def _parse_override_value(raw: str) -> Any:
    text = raw.strip()
    if text.lower() == "true":
        return True
    if text.lower() == "false":
        return False
    if text.lower() == "null" or text.lower() == "none":
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def apply_dot_overrides(cfg: dict[str, Any], overrides: Sequence[str]) -> dict[str, Any]:
    """Apply ``key.subkey=value`` CLI overrides to a deep copy of ``cfg`` with strict key validation."""
    out = copy.deepcopy(cfg)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Invalid override {item!r}: expected 'section.key=value'")
        key_path, raw_val = item.split("=", 1)
        parts = [p.strip() for p in key_path.split(".") if p.strip()]
        if len(parts) < 2:
            raise ValueError(f"Override {item!r} must target a nested key (e.g. 'ppo.lr=2e-5')")
        if parts[0] not in _ALLOWED_OVERRIDE_ROOTS:
            raise ValueError(
                f"Override root {parts[0]!r} not allowed; allowed roots: {sorted(_ALLOWED_OVERRIDE_ROOTS)}"
            )
        cur: Any = out
        for p in parts[:-1]:
            if not isinstance(cur, dict) or p not in cur:
                raise KeyError(f"Unknown config path {key_path!r} (missing segment {p!r})")
            cur = cur[p]
        leaf = parts[-1]
        if not isinstance(cur, dict) or leaf not in cur:
            raise KeyError(f"Unknown config leaf {key_path!r} (valid keys: {sorted(cur.keys()) if isinstance(cur, dict) else []})")
        cur[leaf] = _parse_override_value(raw_val)
    return out


def _git_head_sha() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return res.stdout.strip() if res.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


def _git_diff() -> bytes:
    """Uncommitted changes to tracked files. Submodules are left out: theirs come from ``patches/``."""
    try:
        res = subprocess.run(
            ["git", "diff", "HEAD", "--ignore-submodules=all"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            timeout=30,
            check=False,
        )
        return res.stdout if res.returncode == 0 else b""
    except (OSError, subprocess.SubprocessError):
        return b""


def config_sha256(cfg: Mapping[str, Any]) -> str:
    blob = json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def write_run_manifest(
    run_dir: Path,
    *,
    cfg: Mapping[str, Any],
    presets: Mapping[str, str],
    init_checkpoint: Path | None,
    overrides: Sequence[str],
    v22_graft: bool,
    auto_tune_targets: Mapping[str, Any] | None = None,
) -> Path:
    """Write ``manifest.json`` and append an entry to ``config_history.jsonl``.

    The merged config is kept in ``configs/<hash>.json``, with any uncommitted changes as a patch next to it,
    so that a run can be reproduced without committing every tweak first.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    now_iso = time.strftime("%Y-%m-%dT%H:%M:%S")
    cfg_hash = config_sha256(cfg)
    snapshot = f"configs/{cfg_hash}.json"
    (run_dir / "configs").mkdir(exist_ok=True)
    (run_dir / snapshot).write_text(json.dumps(cfg, indent=2, sort_keys=True), encoding="utf-8")
    diff = _git_diff()
    diff_file = f"configs/diff-{hashlib.sha256(diff).hexdigest()[:16]}.patch" if diff else ""
    if diff:
        (run_dir / diff_file).write_bytes(diff)
    manifest: dict[str, Any] = {
        "updated_at": now_iso,
        "git_sha": _git_head_sha(),
        "git_diff": diff_file,
        "config_hash": cfg_hash,
        "config_snapshot": snapshot,
        "presets": dict(presets),
        "init_checkpoint": str(init_checkpoint) if init_checkpoint is not None else "",
        "v22_graft": bool(v22_graft),
        "cli_overrides": list(overrides),
        "auto_tune_targets": dict(auto_tune_targets) if auto_tune_targets else {},
    }
    manifest_path = run_dir / "manifest.json"
    tmp_path = run_dir / "manifest.json.tmp"
    tmp_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(manifest_path)

    hist_path = run_dir / "config_history.jsonl"
    hist_entry = {
        "t": round(time.time(), 3),
        "ts": now_iso,
        "event": "config_prepared",
        "git_sha": manifest["git_sha"],
        "git_diff": diff_file,
        "config_hash": cfg_hash,
        "presets": dict(presets),
        "cli_overrides": list(overrides),
        "ppo_lr": cfg.get("ppo", {}).get("lr"),
        "combat_temperature": cfg.get("ppo", {}).get("combat_temperature"),
        "p_hard": cfg.get("hard_case", {}).get("p_hard"),
        "rewards": cfg.get("rewards", {}),
    }
    with hist_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(hist_entry, ensure_ascii=False) + "\n")
    return manifest_path
