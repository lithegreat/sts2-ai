"""Safe zero-restart runtime hyperparameter hot-reload & bounded closed-loop controllers.

Separates safe runtime-tunable knobs (which do NOT alter return scaling or Value Head calibration)
from immutable per-phase reward contracts:

  Allowed hot-reload keys & hard safety bounds:
    - lr:                  [1e-6, 1e-4]
    - kl_lr_target:        [0.002, 0.025]
    - ent_coef:            [0.0, 5e-3]
    - ent_coef_by_kind:    list of [kind_id, coef in [0.0, 0.05]]
    - uniform_kl_by_kind:  list of [kind_id, coef in [0.0, 0.02]]
    - exploration_by_kind: list of [kind_id, eps  in [0.0, 0.15]]
    - combat_temperature:  [0.55, 1.15]
    - confident_tau:       [0.50, 0.995]
    - confident_keep:      [0.05, 1.0]
    - p_hard:              [0.0, 0.60]
    - max_replays:         int in [1, 6]
    - seat_distil_coef:    [0.0, 2.0] (only on a run started with ppo.seat_distil_dir)
    - seat_distil_v_coef:  [0.0, 2.0] (only on a run started with ppo.seat_distil_dir)

  Explicitly forbidden here (require explicit Phase handoff to protect Critic calibration):
    rewards.*, gamma, model.*, tokenizer.*

CLI usage (tweak a running training job without restarting 64 SpireHost workers):
    python -m sts2_rl.runtime_overrides \\
        --run-dir ../artifacts/runs/spirenet_coop_2p_v22_a10_all6 \\
        --set combat_temperature=0.94 --set lr=1.5e-5 \\
        --reason "tighten combat sampling at u=400"
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

RUNTIME_OVERRIDES_FILENAME = "runtime_overrides.json"

SCALAR_BOUNDS: dict[str, tuple[float, float]] = {
    "lr": (1e-6, 1e-4),
    "kl_lr_target": (0.002, 0.025),
    "ent_coef": (0.0, 5e-3),
    "combat_temperature": (0.55, 1.15),
    "confident_tau": (0.50, 0.995),
    "confident_keep": (0.05, 1.0),
    "p_hard": (0.0, 0.60),
    "v22_shared_lr_mult": (0.5, 10.0),
    "coop_control_lr_mult": (0.5, 10.0),
    "role_control_lr_mult": (0.5, 10.0),
    "fool_mech_lr_mult": (0.5, 10.0),
    "seat_distil_coef": (0.0, 2.0),
    "seat_distil_v_coef": (0.0, 2.0),
}

INT_BOUNDS: dict[str, tuple[int, int]] = {
    "max_replays": (1, 6),
    "seat_distil_rows": (64, 2048),
    "seat_distil_every": (1, 16),
}

KIND_TABLE_BOUNDS: dict[str, tuple[float, float]] = {
    "ent_coef_by_kind": (0.0, 0.05),
    "uniform_kl_by_kind": (0.0, 0.02),
    "exploration_by_kind": (0.0, 0.15),
}

META_KEYS = frozenset({"reason", "updated_at", "source", "update"})
ALLOWED_KEYS = frozenset(SCALAR_BOUNDS) | frozenset(INT_BOUNDS) | frozenset(KIND_TABLE_BOUNDS)

# Kind integer -> Kind name used in metrics.jsonl entropy_by_kind (must match spire.schema.Kind)
KIND_ID_TO_NAME: dict[int, str] = {
    1: "MAP",
    2: "COMBAT",
    3: "CARD_SELECT",
    4: "REWARD",
    5: "CARD_REWARD",
    6: "EVENT",
    7: "SHOP",
    8: "REST",
    9: "TREASURE",
}


def validate_runtime_overrides(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and canonicalize a ``runtime_overrides.json`` payload. Raises ``ValueError`` on any invalid key/bound."""
    if not isinstance(raw, Mapping):
        raise ValueError("runtime_overrides must be a JSON object")

    cleaned: dict[str, Any] = {}
    for k, v in raw.items():
        if k in META_KEYS:
            continue
        if k not in ALLOWED_KEYS:
            raise ValueError(
                f"Key {k!r} is not allowed in runtime_overrides.json "
                f"(reward/architecture changes require a new phase; allowed: {sorted(ALLOWED_KEYS)})"
            )
        if k in SCALAR_BOUNDS:
            lo, hi = SCALAR_BOUNDS[k]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                raise ValueError(f"{k}: expected finite number, got {v!r}")
            fv = float(v)
            if not (lo <= fv <= hi):
                raise ValueError(f"{k}={fv} outside safe bounds [{lo}, {hi}]")
            cleaned[k] = fv
        elif k in INT_BOUNDS:
            lo_i, hi_i = INT_BOUNDS[k]
            if isinstance(v, bool) or not isinstance(v, int):
                raise ValueError(f"{k}: expected int, got {v!r}")
            if not (lo_i <= v <= hi_i):
                raise ValueError(f"{k}={v} outside safe bounds [{lo_i}, {hi_i}]")
            cleaned[k] = int(v)
        elif k in KIND_TABLE_BOUNDS:
            lo, hi = KIND_TABLE_BOUNDS[k]
            if not isinstance(v, (list, tuple)):
                raise ValueError(f"{k}: expected list of [kind_int, value] pairs, got {type(v).__name__}")
            pairs: list[list[Any]] = []
            for entry in v:
                if not isinstance(entry, (list, tuple)) or len(entry) != 2:
                    raise ValueError(f"{k}: invalid entry {entry!r}; expected [kind_int, float]")
                kid, val = entry
                if isinstance(kid, bool) or not isinstance(kid, int) or not (0 <= kid <= 15):
                    raise ValueError(f"{k}: invalid kind id {kid!r}")
                if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                    raise ValueError(f"{k}: invalid value {val!r}")
                fval = float(val)
                if not (lo <= fval <= hi):
                    raise ValueError(f"{k}[kind={kid}]={fval} outside safe bounds [{lo}, {hi}]")
                pairs.append([int(kid), round(fval, 8)])
            cleaned[k] = pairs
    return cleaned


def write_runtime_overrides(
    run_dir: Path,
    patch: Mapping[str, Any],
    *,
    reason: str = "",
    source: str = "manual",
    update: int | None = None,
    merge_existing: bool = True,
) -> dict[str, Any]:
    """Validate and atomically write ``<run_dir>/runtime_overrides.json`` + append to ``config_history.jsonl``."""
    validated_patch = validate_runtime_overrides(patch)
    run_dir.mkdir(parents=True, exist_ok=True)
    target = run_dir / RUNTIME_OVERRIDES_FILENAME

    merged: dict[str, Any] = {}
    if merge_existing and target.is_file():
        try:
            prev = json.loads(target.read_text(encoding="utf-8"))
            merged.update(validate_runtime_overrides(prev))
        except Exception:
            merged = {}
    merged.update(validated_patch)

    now_iso = time.strftime("%Y-%m-%dT%H:%M:%S")
    payload: dict[str, Any] = {
        "updated_at": now_iso,
        "source": source,
        "reason": reason,
        **({"update": int(update)} if update is not None else {}),
        **merged,
    }
    tmp = run_dir / f"{RUNTIME_OVERRIDES_FILENAME}.tmp"
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(target)

    hist_path = run_dir / "config_history.jsonl"
    with hist_path.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "t": round(time.time(), 3),
                    "ts": now_iso,
                    "event": "runtime_override_written",
                    "source": source,
                    "update": update,
                    "reason": reason,
                    "patch": validated_patch,
                },
                ensure_ascii=False,
            )
            + "\n"
        )
    return payload


def apply_learner_overrides(learner: Any, validated: Mapping[str, Any]) -> dict[str, Any]:
    """Apply validated runtime overrides to a live ``spire.learner.Learner`` without breaking CUDA graphs."""
    import numpy as np
    import torch

    diff: dict[str, Any] = {}
    cfg = learner.cfg
    cfg_updates: dict[str, Any] = {}

    if "lr" in validated and abs(float(cfg.lr) - float(validated["lr"])) > 1e-12:
        diff["lr"] = [float(cfg.lr), float(validated["lr"])]
        cfg_updates["lr"] = float(validated["lr"])
    if "kl_lr_target" in validated and cfg.kl_lr_target != float(validated["kl_lr_target"]):
        diff["kl_lr_target"] = [cfg.kl_lr_target, float(validated["kl_lr_target"])]
        cfg_updates["kl_lr_target"] = float(validated["kl_lr_target"])
    if "ent_coef" in validated and abs(float(cfg.ent_coef) - float(validated["ent_coef"])) > 1e-12:
        diff["ent_coef"] = [float(cfg.ent_coef), float(validated["ent_coef"])]
        cfg_updates["ent_coef"] = float(validated["ent_coef"])
    new_sd = validated.get("seat_distil_coef")
    if new_sd is not None and getattr(cfg, "seat_distil_dir", "") and float(cfg.seat_distil_coef) != float(new_sd):
        diff["seat_distil_coef"] = [float(cfg.seat_distil_coef), float(new_sd)]
        cfg_updates["seat_distil_coef"] = float(new_sd)
    new_sdv = validated.get("seat_distil_v_coef")
    if new_sdv is not None and getattr(cfg, "seat_distil_dir", "") and float(getattr(cfg, "seat_distil_v_coef", 0.0)) != float(new_sdv):
        diff["seat_distil_v_coef"] = [float(getattr(cfg, "seat_distil_v_coef", 0.0)), float(new_sdv)]
        cfg_updates["seat_distil_v_coef"] = float(new_sdv)
    new_sdr = validated.get("seat_distil_rows")
    if new_sdr is not None and getattr(cfg, "seat_distil_dir", "") and int(getattr(cfg, "seat_distil_rows", 256)) != int(new_sdr):
        diff["seat_distil_rows"] = [int(getattr(cfg, "seat_distil_rows", 256)), int(new_sdr)]
        cfg_updates["seat_distil_rows"] = int(new_sdr)
    new_sde = validated.get("seat_distil_every")
    if new_sde is not None and getattr(cfg, "seat_distil_dir", "") and int(getattr(cfg, "seat_distil_every", 4)) != int(new_sde):
        diff["seat_distil_every"] = [int(getattr(cfg, "seat_distil_every", 4)), int(new_sde)]
        cfg_updates["seat_distil_every"] = int(new_sde)
    if "ent_coef_by_kind" in validated:
        new_ek = tuple((int(k), float(v)) for k, v in validated["ent_coef_by_kind"])
        if tuple(cfg.ent_coef_by_kind) != new_ek:
            diff["ent_coef_by_kind"] = [list(cfg.ent_coef_by_kind), [list(x) for x in new_ek]]
            cfg_updates["ent_coef_by_kind"] = new_ek
    if "uniform_kl_by_kind" in validated:
        new_uk = tuple((int(k), float(v)) for k, v in validated["uniform_kl_by_kind"])
        if tuple(cfg.uniform_kl_by_kind) != new_uk:
            diff["uniform_kl_by_kind"] = [list(cfg.uniform_kl_by_kind), [list(x) for x in new_uk]]
            cfg_updates["uniform_kl_by_kind"] = new_uk

    if cfg_updates:
        learner.cfg = dataclasses.replace(cfg, **cfg_updates)
        if "ent_coef" in cfg_updates or "ent_coef_by_kind" in cfg_updates:
            n_slots = int(learner._ent_by_kind.shape[0])
            ent_arr = np.full(n_slots, float(learner.cfg.ent_coef), np.float32)
            for k, c in learner.cfg.ent_coef_by_kind:
                ent_arr[int(k)] = float(c)
            learner._ent_by_kind[:] = ent_arr
        if "uniform_kl_by_kind" in cfg_updates:
            n_slots = int(learner._uniform_kl.shape[0]) if learner._uniform_kl is not None else 16
            uk_arr = np.zeros(n_slots, np.float32)
            for k, c in learner.cfg.uniform_kl_by_kind:
                if 0 <= int(k) < n_slots:
                    uk_arr[int(k)] = float(c)
            new_t = torch.as_tensor(uk_arr, device=learner.device)
            if learner._uniform_kl is not None:
                # In-place copy preserves static device pointer inside captured Learner CUDA graphs.
                learner._uniform_kl.copy_(new_t)
            else:
                learner._uniform_kl = new_t

    if "confident_tau" in validated and abs(float(learner.confident_tau) - float(validated["confident_tau"])) > 1e-12:
        diff["confident_tau"] = [float(learner.confident_tau), float(validated["confident_tau"])]
        learner.confident_tau = float(validated["confident_tau"])
    if "confident_keep" in validated and abs(float(learner.confident_keep) - float(validated["confident_keep"])) > 1e-12:
        diff["confident_keep"] = [float(learner.confident_keep), float(validated["confident_keep"])]
        learner.confident_keep = float(validated["confident_keep"])
    if "v22_shared_lr_mult" in validated:
        new_m = float(validated["v22_shared_lr_mult"])
        old_m = float(getattr(learner.cfg, "v22_shared_lr_mult", 1.0))
        if abs(old_m - new_m) > 1e-12:
            diff["v22_shared_lr_mult"] = [old_m, new_m]
            upd = {}
            if hasattr(learner.cfg, "v22_shared_lr_mult"):
                upd["v22_shared_lr_mult"] = new_m
            if hasattr(learner.cfg, "crystal_mech_lr_mult"):
                upd["crystal_mech_lr_mult"] = new_m
            if hasattr(learner.cfg, "class_deck_mech_lr_mult"):
                upd["class_deck_mech_lr_mult"] = new_m
            if upd:
                learner.cfg = dataclasses.replace(learner.cfg, **upd)
            opt = getattr(learner, "opt", None)
            if opt is not None:
                for g in opt.param_groups:
                    if g.get("v22_shared") or g.get("crystal_mech") or g.get("class_deck_mech"):
                        g["lr_mult"] = new_m
    if "coop_control_lr_mult" in validated:
        new_cm = float(validated["coop_control_lr_mult"])
        old_cm = float(getattr(learner.cfg, "coop_control_lr_mult", 1.0))
        if abs(old_cm - new_cm) > 1e-12:
            diff["coop_control_lr_mult"] = [old_cm, new_cm]
            if hasattr(learner.cfg, "coop_control_lr_mult"):
                learner.cfg = dataclasses.replace(learner.cfg, coop_control_lr_mult=new_cm)
            opt = getattr(learner, "opt", None)
            if opt is not None:
                for g in opt.param_groups:
                    if g.get("coop_control"):
                        g["lr_mult"] = new_cm
    if "role_control_lr_mult" in validated:
        new_rm = float(validated["role_control_lr_mult"])
        old_rm = float(getattr(learner.cfg, "role_control_lr_mult", 1.0))
        if abs(old_rm - new_rm) > 1e-12:
            diff["role_control_lr_mult"] = [old_rm, new_rm]
            if hasattr(learner.cfg, "role_control_lr_mult"):
                learner.cfg = dataclasses.replace(learner.cfg, role_control_lr_mult=new_rm)
            opt = getattr(learner, "opt", None)
            if opt is not None:
                for g in opt.param_groups:
                    if g.get("role_control"):
                        g["lr_mult"] = new_rm
    if "fool_mech_lr_mult" in validated:
        new_fm = float(validated["fool_mech_lr_mult"])
        old_fm = float(getattr(learner.cfg, "fool_mech_lr_mult", 1.0))
        if abs(old_fm - new_fm) > 1e-12:
            diff["fool_mech_lr_mult"] = [old_fm, new_fm]
            if hasattr(learner.cfg, "fool_mech_lr_mult"):
                learner.cfg = dataclasses.replace(learner.cfg, fool_mech_lr_mult=new_fm)
            opt = getattr(learner, "opt", None)
            if opt is not None:
                for g in opt.param_groups:
                    if g.get("fool_mech"):
                        g["lr_mult"] = new_fm
    return diff


def apply_actor_overrides(policy: Any, actor: Any | None, validated: Mapping[str, Any]) -> dict[str, Any]:
    """Apply validated runtime overrides to a live ``TorchPolicy`` + ``Actor`` without restarting hosts."""
    diff: dict[str, Any] = {}
    if "combat_temperature" in validated:
        new_t = float(validated["combat_temperature"])
        if abs(float(policy.combat_temperature) - new_t) > 1e-12:
            diff["combat_temperature"] = [float(policy.combat_temperature), new_t]
            policy.combat_temperature = new_t
    if "exploration_by_kind" in validated:
        import numpy as np

        pairs = tuple((int(k), float(v)) for k, v in validated["exploration_by_kind"])
        old_tbl = getattr(policy, "_exploration", None)
        n_slots = int(old_tbl.shape[0]) if old_tbl is not None else 16
        if pairs:
            new_tbl = np.zeros(n_slots, np.float32)
            for k, v in pairs:
                if 0 <= int(k) < n_slots:
                    new_tbl[int(k)] = float(v)
        else:
            new_tbl = None
        changed = (old_tbl is None) != (new_tbl is None)
        if not changed and old_tbl is not None and new_tbl is not None:
            changed = bool((old_tbl != new_tbl).any())
        if changed:
            diff["exploration_by_kind"] = [list(x) for x in pairs]
            policy._exploration = new_tbl
    if actor is not None and getattr(actor, "_hc", None) is not None:
        hc = actor._hc
        hc_updates: dict[str, Any] = {}
        if "p_hard" in validated and abs(float(hc.cfg.p_hard) - float(validated["p_hard"])) > 1e-12:
            diff["p_hard"] = [float(hc.cfg.p_hard), float(validated["p_hard"])]
            hc_updates["p_hard"] = float(validated["p_hard"])
        if "max_replays" in validated and int(hc.cfg.max_replays) != int(validated["max_replays"]):
            diff["max_replays"] = [int(hc.cfg.max_replays), int(validated["max_replays"])]
            hc_updates["max_replays"] = int(validated["max_replays"])
        if hc_updates:
            hc.cfg = dataclasses.replace(hc.cfg, **hc_updates)
    return diff


# ---------------------------------------------------------------------------
# 4 Bounded Closed-Loop Controllers (replaces manual mid-run PID babysitting)
# ---------------------------------------------------------------------------

DEFAULT_AUTO_TUNE_TARGETS: dict[str, Any] = {
    "combat_nonargmax_range": [0.09, 0.155],
    "kept_ratio_range": [0.75, 0.85],
    "macro_entropy_ranges": {
        "1": [0.04, 0.38],  # MAP (healthy peak ~0.05)
        "5": [0.22, 0.58],  # CARD_REWARD
        "6": [0.04, 0.38],  # EVENT (Kind.EVENT = 6; healthy peak ~0.05-0.12)
        "7": [0.15, 0.48],  # SHOP
        "8": [0.10, 0.38],  # REST (Kind.REST = 8; campfire HEAL/SMITH/MEND)
    },
}


def compute_closed_loop_overrides(
    *,
    recent_trains: Sequence[Mapping[str, Any]],
    recent_learners: Sequence[Mapping[str, Any]],
    current_params: Mapping[str, Any],
    latest_update: int,
    last_tune_update: int,
    best_eval_wr: float,
    targets: Mapping[str, Any] | None = None,
    cooldown_updates: int = 50,
) -> tuple[dict[str, Any], list[str]]:
    """Compute bounded, hysteresis-guarded runtime overrides from recent telemetry.

    Returns ``(patch_dict, reasons)``. Empty ``patch_dict`` means all metrics are inside target bands
    or cooldown has not elapsed.
    """
    if latest_update < 25 or (latest_update - last_tune_update) < cooldown_updates:
        return {}, []
    if not recent_trains:
        return {}, []

    tgt = dict(DEFAULT_AUTO_TUNE_TARGETS)
    if targets:
        tgt.update(targets)

    patch: dict[str, Any] = {}
    reasons: list[str] = []

    # Filter out empty telemetry windows where no actor report arrived in the interval
    active_trains = [r for r in recent_trains if r.get("envs_alive", 1) != 0]
    if not active_trains:
        return {}, []

    # 1. Combat Temperature closed-loop: keep combat_nonargmax inside [lo, hi]
    c_vals = [
        float(r["combat_nonargmax"])
        for r in active_trains[-6:]
        if isinstance(r.get("combat_nonargmax"), (int, float))
    ]
    if len(c_vals) >= 3:
        c_mean = sum(c_vals) / len(c_vals)
        c_lo, c_hi = float(tgt["combat_nonargmax_range"][0]), float(tgt["combat_nonargmax_range"][1])
        cur_t = float(current_params.get("combat_temperature", 0.96))
        temperature_floor = SCALAR_BOUNDS["combat_temperature"][0]
        if c_mean > c_hi and cur_t > temperature_floor:
            new_t = round(max(temperature_floor, cur_t - 0.01), 4)
            if abs(new_t - cur_t) > 1e-6:
                patch["combat_temperature"] = new_t
                reasons.append(f"combat_nonargmax={c_mean:.3f}>{c_hi:.2f}: T {cur_t:.2f}->{new_t:.2f}")
        elif c_mean < c_lo and cur_t < 1.00:
            new_t = round(min(1.00, cur_t + 0.01), 4)
            if abs(new_t - cur_t) > 1e-6:
                patch["combat_temperature"] = new_t
                reasons.append(f"combat_nonargmax={c_mean:.3f}<{c_lo:.2f}: T {cur_t:.2f}->{new_t:.2f}")

    # 2. Per-screen macro entropy guard: prevent MAP/CARD_REWARD/REST/SHOP/EVENT freeze or overheat.
    # When ent_coef hits its 0.015 cap on a collapsed screen (p_max ~ 0.99 where Shannon entropy
    # gradient vanishes), escalate uniform_kl_by_kind which maintains non-vanishing O(1/K) gradient.
    macro_ranges: Mapping[str, Sequence[float]] = tgt.get("macro_entropy_ranges", {})
    ent_by_kind_cur = {
        int(k): float(v) for k, v in current_params.get("ent_coef_by_kind", [[6, 0.008], [5, 0.008], [7, 0.004], [1, 0.006], [8, 0.004]])
    }
    uk_by_kind_cur = {
        int(k): float(v)
        for k, v in current_params.get(
            "uniform_kl_by_kind",
            [[6, 0.0016], [5, 0.0014], [7, 0.0006], [1, 0.0014], [2, 0.0002], [3, 0.0001], [8, 0.0006]],
        )
    }
    exp_by_kind_cur = {
        int(k): float(v)
        for k, v in current_params.get(
            "exploration_by_kind",
            [[1, 0.030], [5, 0.028], [6, 0.025], [7, 0.012], [8, 0.015]],
        )
    }
    ek_changed = False
    uk_changed = False
    exp_changed = False
    for kid_str, bounds in macro_ranges.items():
        kid = int(kid_str)
        kname = KIND_ID_TO_NAME.get(kid)
        if not kname:
            continue
        vals = [
            float(r["entropy_by_kind"][kname])
            for r in active_trains[-6:]
            if isinstance(r.get("entropy_by_kind"), Mapping)
            and isinstance(r["entropy_by_kind"].get(kname), (int, float))
        ]
        if len(vals) < 3:
            continue
        e_mean = sum(vals) / len(vals)
        e_lo, e_hi = float(bounds[0]), float(bounds[1])
        cur_c = ent_by_kind_cur.get(kid, 0.004)
        cur_uk = uk_by_kind_cur.get(kid, 0.0012)
        cur_exp = exp_by_kind_cur.get(kid, 0.015)
        if e_mean < e_lo:
            if cur_c < 0.015:
                new_c = round(min(0.015, max(cur_c + 0.001, cur_c * 1.25)), 6)
                if abs(new_c - cur_c) > 1e-8:
                    ent_by_kind_cur[kid] = new_c
                    ek_changed = True
                    reasons.append(f"ent[{kname}]={e_mean:.3f}<{e_lo:.2f}: ent_coef {cur_c:.4f}->{new_c:.4f}")
            elif cur_uk < 0.008:
                new_uk = round(min(0.008, max(cur_uk + 0.001, cur_uk * 1.35)), 6)
                if abs(new_uk - cur_uk) > 1e-8:
                    uk_by_kind_cur[kid] = new_uk
                    uk_changed = True
                    reasons.append(f"ent[{kname}]={e_mean:.3f}<{e_lo:.2f} (ent_coef at cap): uniform_kl {cur_uk:.4f}->{new_uk:.4f}")
        elif e_mean > e_hi:
            if cur_uk > 0.0015:
                new_uk = round(max(0.0015, cur_uk * 0.75), 6)
                if abs(new_uk - cur_uk) > 1e-8:
                    uk_by_kind_cur[kid] = new_uk
                    uk_changed = True
                    reasons.append(f"ent[{kname}]={e_mean:.3f}>{e_hi:.2f}: uniform_kl {cur_uk:.4f}->{new_uk:.4f}")
            elif cur_c > 0.003:
                new_c = round(max(0.001, cur_c * 0.80), 6)
                if abs(new_c - cur_c) > 1e-8:
                    ent_by_kind_cur[kid] = new_c
                    ek_changed = True
                    reasons.append(f"ent[{kname}]={e_mean:.3f}>{e_hi:.2f}: ent_coef {cur_c:.4f}->{new_c:.4f}")
            elif cur_exp > 0.006:
                new_exp = round(max(0.006, cur_exp * 0.80), 6)
                if abs(new_exp - cur_exp) > 1e-8:
                    exp_by_kind_cur[kid] = new_exp
                    exp_changed = True
                    reasons.append(f"ent[{kname}]={e_mean:.3f}>{e_hi:.2f}: exploration {cur_exp:.4f}->{new_exp:.4f}")
            elif cur_c > 0.001:
                new_c = round(max(0.001, cur_c * 0.80), 6)
                if abs(new_c - cur_c) > 1e-8:
                    ent_by_kind_cur[kid] = new_c
                    ek_changed = True
                    reasons.append(f"ent[{kname}]={e_mean:.3f}>{e_hi:.2f}: ent_coef {cur_c:.4f}->{new_c:.4f}")
            elif cur_uk > 0.0005:
                new_uk = round(max(0.0005, cur_uk * 0.75), 6)
                if abs(new_uk - cur_uk) > 1e-8:
                    uk_by_kind_cur[kid] = new_uk
                    uk_changed = True
                    reasons.append(f"ent[{kname}]={e_mean:.3f}>{e_hi:.2f}: uniform_kl {cur_uk:.4f}->{new_uk:.4f}")
    if ek_changed:
        patch["ent_coef_by_kind"] = [[k, ent_by_kind_cur[k]] for k in sorted(ent_by_kind_cur)]
    if uk_changed:
        patch["uniform_kl_by_kind"] = [[k, uk_by_kind_cur[k]] for k in sorted(uk_by_kind_cur)]
    if exp_changed:
        patch["exploration_by_kind"] = [[k, exp_by_kind_cur[k]] for k in sorted(exp_by_kind_cur)]

    # 3. Kept-sample ratio guard (confident_tau + confident_keep): keep kept% inside [0.75, 0.85]
    kept_ratios: list[float] = []
    for lr_rec in recent_learners[-8:]:
        taken = lr_rec.get("conf_taken")
        kept = lr_rec.get("kept") if isinstance(lr_rec.get("kept"), (int, float)) else lr_rec.get("conf_kept")
        total = lr_rec.get("samples") or lr_rec.get("n_samples")
        if isinstance(kept, (int, float)) and isinstance(total, (int, float)) and total > 0:
            kept_ratios.append(float(kept) / float(total))
        elif isinstance(taken, (int, float)) and isinstance(total, (int, float)) and total > 0:
            keep_p = float(lr_rec.get("conf_keep", current_params.get("confident_keep", 0.20)))
            kept_ratios.append(1.0 - (float(taken) / float(total)) * (1.0 - keep_p))
    if len(kept_ratios) >= 4:
        k_mean = sum(kept_ratios) / len(kept_ratios)
        k_lo, k_hi = float(tgt["kept_ratio_range"][0]), float(tgt["kept_ratio_range"][1])
        cur_tau = float(current_params.get("confident_tau", 0.95))
        cur_keep = float(current_params.get("confident_keep", 0.35))
        if k_mean < k_lo:
            if cur_tau < 0.97:
                new_tau = round(min(0.97, cur_tau + 0.015), 4)
                if abs(new_tau - cur_tau) > 1e-6:
                    patch["confident_tau"] = new_tau
                    reasons.append(f"kept_ratio={k_mean:.2f}<{k_lo:.2f}: tau {cur_tau:.3f}->{new_tau:.3f}")
            elif cur_keep < 0.70:
                new_keep = round(min(0.70, cur_keep + 0.05), 4)
                if abs(new_keep - cur_keep) > 1e-6:
                    patch["confident_keep"] = new_keep
                    reasons.append(f"kept_ratio={k_mean:.2f}<{k_lo:.2f} (tau at cap): keep {cur_keep:.2f}->{new_keep:.2f}")
        elif k_mean > k_hi:
            if cur_keep > 0.15:
                new_keep = round(max(0.15, cur_keep - 0.05), 4)
                if abs(new_keep - cur_keep) > 1e-6:
                    patch["confident_keep"] = new_keep
                    reasons.append(f"kept_ratio={k_mean:.2f}>{k_hi:.2f}: keep {cur_keep:.2f}->{new_keep:.2f}")
            elif cur_tau > 0.82:
                new_tau = round(max(0.82, cur_tau - 0.015), 4)
                if abs(new_tau - cur_tau) > 1e-6:
                    patch["confident_tau"] = new_tau
                    reasons.append(f"kept_ratio={k_mean:.2f}>{k_hi:.2f}: tau {cur_tau:.3f}->{new_tau:.3f}")

    # 4. Win-rate milestone schedule for hard_case p_hard & polish lr / kl_lr_target
    cur_p_hard = float(current_params.get("p_hard", 0.12))
    cur_lr = float(current_params.get("lr", 2.5e-5))
    cur_kl = float(current_params.get("kl_lr_target", 0.0065))
    if best_eval_wr >= 0.55:
        target_ph, target_lr, target_kl = 0.30, 1.5e-5, 0.0055
    elif best_eval_wr >= 0.35:
        target_ph, target_lr, target_kl = 0.20, 2.0e-5, 0.0060
    else:
        target_ph, target_lr, target_kl = cur_p_hard, cur_lr, cur_kl

    if target_ph > cur_p_hard + 0.02:
        patch["p_hard"] = target_ph
        reasons.append(f"best_wr={best_eval_wr:.1%}: p_hard {cur_p_hard:.2f}->{target_ph:.2f}")
    if target_lr < cur_lr - 1e-6:
        patch["lr"] = target_lr
        reasons.append(f"best_wr={best_eval_wr:.1%}: lr {cur_lr:.2e}->{target_lr:.2e}")
    if target_kl < cur_kl - 1e-4:
        patch["kl_lr_target"] = target_kl
        reasons.append(f"best_wr={best_eval_wr:.1%}: kl_lr_target {cur_kl:.4f}->{target_kl:.4f}")

    # 5. Marginal-gain & stall auto-backoff for auxiliary seat distillation:
    # prevent retired/flat solo teacher distillation from permanently burning GPU time & VRAM.
    cur_sd_coef = float(current_params.get("seat_distil_coef", 0.0) or 0.0)
    cur_sd_every = int(current_params.get("seat_distil_every", 4) or 4)
    if cur_sd_coef > 0.0:
        sd_entries = [
            r["seat_distil"]
            for r in recent_learners
            if isinstance(r.get("seat_distil"), Mapping)
        ]
        if len(sd_entries) >= 8:
            empty_frac = sum(1 for sd in sd_entries[-8:] if int(sd.get("rows", 0) or 0) == 0) / 8.0
            nonempty = [sd for sd in sd_entries if int(sd.get("rows", 0) or 0) > 0]
            mean_ms = (
                sum(float(sd.get("ms", 0.0) or 0.0) for sd in nonempty[-8:]) / len(nonempty[-8:])
                if nonempty
                else 0.0
            )
            kl_vals = [float(sd["kl"]) for sd in nonempty if isinstance(sd.get("kl"), (int, float))]
            flat_kl = False
            if len(kl_vals) >= 16:
                half = len(kl_vals) // 2
                first_kl = sum(kl_vals[:half]) / half
                second_kl = sum(kl_vals[half:]) / max(1, len(kl_vals) - half)
                flat_kl = first_kl >= 0.10 and second_kl >= 0.97 * first_kl

            sd_trigger: str | None = None
            if empty_frac >= 0.40:
                sd_trigger = f"empty_rows={empty_frac:.0%}"
            elif mean_ms >= 8000.0:
                sd_trigger = f"ms={mean_ms:.0f}ms>=8000ms"
            elif flat_kl:
                sd_trigger = f"kl_flat={kl_vals[-1]:.3f}"

            if sd_trigger is not None:
                if cur_sd_every < 16:
                    new_every = min(16, cur_sd_every * 2)
                    patch["seat_distil_every"] = new_every
                    reasons.append(f"seat_distil({sd_trigger}): every {cur_sd_every}->{new_every}")
                else:
                    new_coef = 0.0 if cur_sd_coef <= 0.10 else round(cur_sd_coef * 0.5, 4)
                    patch["seat_distil_coef"] = new_coef
                    reasons.append(f"seat_distil({sd_trigger}, every at cap): coef {cur_sd_coef:.3f}->{new_coef:.3f}")

    if patch:
        patch = validate_runtime_overrides(patch)
    return patch, reasons


def _parse_cli_value(raw: str) -> Any:
    s = raw.strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        return s


def main() -> int:
    ap = argparse.ArgumentParser(description="Safely hot-update runtime_overrides.json for a live SpireNet training run.")
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--set", dest="sets", action="append", required=True, help="key=value (repeatable, e.g. --set lr=1.5e-5)")
    ap.add_argument("--reason", default="manual runtime adjustment")
    ap.add_argument("--replace", action="store_true", help="Replace existing runtime_overrides.json instead of merging.")
    args = ap.parse_args()

    patch: dict[str, Any] = {}
    for item in args.sets:
        if "=" not in item:
            raise SystemExit(f"Invalid --set {item!r}: expected key=value")
        k, v = item.split("=", 1)
        patch[k.strip()] = _parse_cli_value(v)

    payload = write_runtime_overrides(
        args.run_dir,
        patch,
        reason=args.reason,
        source="cli",
        merge_existing=not args.replace,
    )
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
