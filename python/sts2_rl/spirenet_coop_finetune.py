"""Prepare and launch SpireNet 19M Multiplayer Co-op PPO fine-tuning (2P / 3P / 4P, all 6 roles, A10).

Reuses the battle-tested ``third_party/spirenet`` asynchronous PPO stack (``spire.train``),
losslessly migrates any v2.1 EMA checkpoint to the local v0.115.0 SpireHost vocab/catalog,
builds a full trainable checkpoint (``model`` + ``ema`` + fresh AdamW ``optimizer``), and
optionally launches ``spire.train`` alongside ``sts2_rl.spirenet_tb_bridge`` for live TensorBoard.

Usage (from the repository's python/ directory):
    python -m sts2_rl.spirenet_coop_finetune --prepare-only
    python -m sts2_rl.spirenet_coop_finetune --profile lite --run-name spirenet_coop_a10_all6
    python -m sts2_rl.spirenet_coop_finetune --profile full --run-name spirenet_coop_a10_all6
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

from .coop_config import (
    PROFILE_PRESET_MAP,
    apply_dot_overrides,
    resolve_preset_triad,
    write_run_manifest,
)
from .spirenet_common import (
    DEFAULT_COOP_4P_BEST,
    DEFAULT_INIT_CKPT,
    DEFAULT_LOC_JSON,
    DEFAULT_REMOVAL_RATINGS,
    DEFAULT_RUN_ROOT,
    DEFAULT_UNIVERSAL_CKPT,
    DEFAULT_UNIVERSAL_OUTCOME_HEAD,
    HOST_VOCAB_DIR,
    OLD_VOCAB_DIR,
    REPO_ROOT,
    SPIRENET_PY,
    SPIRENET_ROOT,
    V22_DIR,
    default_real_host_config,
)


# Balanced 2P (50%) + 3P (25%) + 4P (25%) A10 co-op lineup curriculum across all 6 roles.
COOP_2P_4P_ALL6_LINEUPS: list[list[Any]] = [
    # 2P pairs (total weight = 0.50, every role covered symmetrically)
    ["IRONCLAD+SILENT", 0.08],
    ["DEFECT+REGENT", 0.07],
    ["NECROBINDER+FOOL", 0.06],
    ["IRONCLAD+DEFECT", 0.06],
    ["SILENT+REGENT", 0.06],
    ["IRONCLAD+NECROBINDER", 0.05],
    ["DEFECT+FOOL", 0.04],
    ["SILENT+NECROBINDER", 0.04],
    ["REGENT+FOOL", 0.04],
    # 3P trios (total weight = 0.25)
    ["IRONCLAD+SILENT+DEFECT", 0.05],
    ["REGENT+NECROBINDER+FOOL", 0.04],
    ["IRONCLAD+DEFECT+REGENT", 0.04],
    ["SILENT+NECROBINDER+FOOL", 0.04],
    ["IRONCLAD+SILENT+REGENT", 0.04],
    ["DEFECT+NECROBINDER+FOOL", 0.04],
    # 4P squads (total weight = 0.25)
    ["IRONCLAD+SILENT+DEFECT+REGENT", 0.08],
    ["IRONCLAD+SILENT+NECROBINDER+FOOL", 0.06],
    ["DEFECT+REGENT+NECROBINDER+FOOL", 0.06],
    ["IRONCLAD+DEFECT+NECROBINDER+FOOL", 0.05],
]

def _load_legacy_profiles() -> dict[str, dict[str, Any]]:
    """Build the backward-compatible PROFILES view from declarative configs/coop/{hardware,rewards,policy}."""
    out: dict[str, dict[str, Any]] = {}
    for pname in PROFILE_PRESET_MAP:
        hw, rew, pol, _ = resolve_preset_triad(pname)
        merged: dict[str, Any] = {}
        merged.update(hw)
        merged.update({k: v for k, v in pol.items() if k not in ("name", "description")})
        merged["shaping_fade_updates"] = rew["shaping_fade_updates"]
        merged["shaping_end_scale"] = rew["shaping_end_scale"]
        out[pname] = merged
    return out


PROFILES: dict[str, dict[str, Any]] = _load_legacy_profiles()


V22_SHARED_MODULES: tuple[str, ...] = (
    "crystal_mech",
    "crystal_mech_v2",
    "class_deck_mech",
    "combat_tactical_v2",
    "pile_forecast_v1",
    "calc5_inputs",
    "calc6_inputs",
    "macro_obs_v1",
)
ROLE_CONTROL_SPECIALIST_MAP: dict[str, str] = {
    "necro_control_v1": "NECROBINDER",
    "necro_control_v2": "NECROBINDER",
    "silent_control_v1": "SILENT",
    "silent_control_v2": "SILENT",
    "regent_control_v1": "REGENT",
    "orb_control_v1": "DEFECT",
    "defect_detail_v1": "DEFECT",
    "ironclad_control_v1": "IRONCLAD",
    "ironclad_control_v2": "IRONCLAD",
    "fool_mech": "FOOL",
    "fool_control_v1": "FOOL",
}
ALL_ROLE_CONTROL_MODULES: tuple[str, ...] = tuple(ROLE_CONTROL_SPECIALIST_MAP.keys())
GRAFTABLE_CONTROL_MODULES: tuple[str, ...] = (
    "coop_control_v1",
    "coop_control_v2",
    *ALL_ROLE_CONTROL_MODULES,
)
V22_RESET_FLAGS: int = 134216475  # Calc3/4/5/6 + StructuredRefs + PublicInputsV2 + Forecast + Calc + MapInCombat


def resolve_default_init_checkpoint(profile_name: str, explicit_ckpt: Path | None = None) -> Path:
    """Resolve init checkpoint: respect explicit override; universal profiles use SpireNet-Universal."""
    if explicit_ckpt is not None:
        return explicit_ckpt
    if profile_name in ("full_2p_universal_wsl", "full_universal_wsl"):
        return DEFAULT_UNIVERSAL_CKPT
    if profile_name == "full_2p" and DEFAULT_COOP_4P_BEST.exists():
        return DEFAULT_COOP_4P_BEST
    return DEFAULT_INIT_CKPT


def build_coop_config(
    *,
    run_name: str,
    run_root: Path,
    ascension: int,
    profile_name: str,
    lr: float,
    max_updates: int | None,
    duration_s: float | None,
    use_fool_mech: bool,
    plan_slots: int,
    structured_obs: bool,
    public_inputs_v2: bool,
    reset_flags: int,
    seed: int,
    random_ban_input: bool = False,
    v22_shared: bool = False,
    coop_control_v1: bool | None = None,
    coop_control_v2: bool | None = None,
    extra_control_modules: list[str] | tuple[str, ...] = (),
    hw_preset: str | None = None,
    reward_preset: str | None = None,
    policy_preset: str | None = None,
    overrides: list[str] | tuple[str, ...] = (),
) -> dict[str, Any]:
    hw, rew, pol, _ = resolve_preset_triad(
        profile_name,
        hw_preset=hw_preset,
        reward_preset=reward_preset,
        policy_preset=policy_preset,
    )
    tok_cfg: dict[str, Any] = {
            "pool_children": True,
            "token_buckets": [64, 128, 192, 256, 384, 512],
            "action_align": 8,
            "child_align": 64,
            "public_history": False,
            "cycle_ban": True,
            "mend_target": True,
            "coop_features": True,
            "commit_select": True,
            "forecast": True,
            "calc": True,
            "removal_rule": False,
            "removal_ratings": "",
            "map_tokens": "no_combat",
            "route_summary": True,
            "second_boss_table": True,
            "rules_mode": "mask",
            "mask_dominated_potion_discard": True,
            "mask_reward_relic_before_card": True,
            "known_draw_positions": True,
            "structured_obs": structured_obs,
            "public_inputs_v2": public_inputs_v2,
            "calc5_inputs": v22_shared,
            "calc6_inputs": v22_shared,
        }
    model_cfg: dict[str, Any] = {
            "preset": "19m",
            "override": None,
            "seat_symmetry": True,
            "value_bins": 51,
            "value_vmin": -0.5,
            "value_vmax": 2.5,
            "value_sigma": 0.05,
            "relic_mech": True,
            "class_mech": True,
            "tactical_mech": True,
            "plan_slots": plan_slots,
            "structured_obs": structured_obs,
            "public_inputs_v2": public_inputs_v2,
            "fool_mech": use_fool_mech,
            **({"random_ban_input": True} if random_ban_input else {}),
        }
    use_coop_ctrl = v22_shared if coop_control_v1 is None else bool(coop_control_v1)
    use_coop_ctrl_v2 = v22_shared if coop_control_v2 is None else bool(coop_control_v2)
    if v22_shared:
        for mod_name in V22_SHARED_MODULES:
            model_cfg[mod_name] = True
    if use_coop_ctrl:
        model_cfg["coop_control_v1"] = True
    if use_coop_ctrl_v2:
        model_cfg["coop_control_v2"] = True
    for mod_name in extra_control_modules:
        if mod_name not in GRAFTABLE_CONTROL_MODULES:
            raise ValueError(f"Unknown control module {mod_name!r}; allowed: {GRAFTABLE_CONTROL_MODULES}")
        model_cfg[mod_name] = True
    has_any_coop_ctrl = bool(model_cfg.get("coop_control_v1")) or bool(model_cfg.get("coop_control_v2"))
    has_any_role_ctrl = any(m != "fool_mech" and bool(model_cfg.get(m)) for m in ALL_ROLE_CONTROL_MODULES)
    has_fool_mech = bool(model_cfg.get("fool_mech"))
    cfg: dict[str, Any] = {
        "run_name": run_name,
        "run_root": str(run_root),
        "topology": hw["topology"],
        "seed": seed,
        "duration_s": duration_s,
        "max_updates": max_updates,
        "vocab": "host",
        "catalog": "host",
        "tokenizer": tok_cfg,
        "model": model_cfg,
        "ppo": {
            "epochs": int(pol.get("epochs", 1)),
            "minibatch": hw["minibatch"],
            "micro_batch": hw["micro_batch"],
            "micro_tokens": hw["micro_tokens"],
            "clip": 0.2,
            "adv_norm": True,
            "ent_coef": pol.get("ent_coef", 0.00025),
            "ent_coef_by_kind": pol.get("ent_coef_by_kind", [[6, 0.006], [5, 0.006], [7, 0.003], [1, 0.004], [8, 0.003]]),
            "ent_coef_seat_scaled": bool(pol.get("ent_coef_seat_scaled", False)),
            "exploration_by_kind": pol.get("exploration_by_kind", [[6, 0.025], [5, 0.025], [7, 0.014], [1, 0.025], [8, 0.010]]),
            "exploration_choice_uniform": True,
            "exclude_discard_potion_uniform": True,
            "uniform_kl_by_kind": pol.get("uniform_kl_by_kind", [[6, 0.0014], [5, 0.0012], [7, 0.0005], [1, 0.0010], [2, 0.0002], [3, 0.0001], [8, 0.0004]]),
            "ent_normalize": False,
            "vf_coef": 0.5,
            "value_clip": None,
            "normalize_returns": False,
            "aux_win": 0.30,
            "aux_floors": 0.1,
            "aux_hp": 0.1,
            "floors_scale": 50.0,
            "lr": lr,
            "lr_schedule": str(pol.get("lr_schedule", "constant")),
            "warmup_updates": int(pol.get("warmup_updates", 0)),
            "total_updates": int(pol.get("total_updates", 0)),
            "min_lr_frac": float(pol.get("min_lr_frac", 0.25)),
            "weight_decay": 0.0001,
            "betas": [0.9, 0.999],
            "adam_eps": 1e-05,
            "grad_clip": 1.0,
            "target_kl": 0.02,
            "kl_lr_target": pol.get("kl_lr_target", 0.0065),
            "ema_decay": pol.get("ema_decay", 0.985),
            "bf16": True,
            "recompute_values": bool(pol.get("recompute_values", False)),
            "decoupled_clip_anchor": False,
            "advice": [],
            "rules": {"coef_removal": 0.0, "fade_updates": 1000, "floor_removal": 0.0},
            "combat_temperature": pol.get("combat_temperature", 0.96),
            **(
                {"potion_exploration": float(pol["potion_exploration"])}
                if float(pol.get("potion_exploration", 0.0)) > 0.0
                else {}
            ),
            "gae": {
                "gamma": 1.0,
                "lam": 0.99,
                "macro_micro": True,
                "lam_macro": 0.99,
                "lam_micro": 0.99,
                "stitch_segments": True,
            },
            "seed": 0,
            "shaping_end_scale": rew.get("shaping_end_scale", 0.10),
            "shaping_fade_updates": rew.get("shaping_fade_updates", 300),
            # per-seat / solo-only distillation from the six single-character specialists ("" = off)
            "seat_distil_dir": str(V22_DIR) if float(pol.get("seat_distil_coef", 0.0)) > 0.0 else "",
            "seat_distil_coef": float(pol.get("seat_distil_coef", 0.0)),
            "seat_distil_v_coef": float(pol.get("seat_distil_v_coef", 0.0)),
            "seat_distil_solo_only": bool(pol.get("seat_distil_solo_only", False)),
            "seat_distil_rows": int(pol.get("seat_distil_rows", 256)),
            "seat_distil_every": int(pol.get("seat_distil_every", 4)),
            **(
                {"seat_distil_max_kl": float(pol["seat_distil_max_kl"])}
                if "seat_distil_max_kl" in pol
                else {}
            ),
            **(
                {"seat_distil_micro_tokens": int(pol["seat_distil_micro_tokens"])}
                if "seat_distil_micro_tokens" in pol
                else {}
            ),
            **(
                {"seat_distil_prioritize_kl": True}
                if bool(pol.get("seat_distil_prioritize_kl", False))
                else {}
            ),
            **(
                {"seat_distil_event_smooth": float(pol["seat_distil_event_smooth"])}
                if float(pol.get("seat_distil_event_smooth", 0.0)) > 0.0
                else {}
            ),
            **(
                {"seat_distil_compile_teachers": True}
                if bool(pol.get("seat_distil_compile_teachers", False))
                else {}
            ),
            **(
                {
                    "crystal_mech_lr_mult": float(pol.get("v22_shared_lr_mult", 1.0)),
                    "class_deck_mech_lr_mult": float(pol.get("v22_shared_lr_mult", 1.0)),
                    "v22_shared_lr_mult": float(pol.get("v22_shared_lr_mult", 1.0)),
                }
                if v22_shared and float(pol.get("v22_shared_lr_mult", 1.0)) != 1.0
                else {}
            ),
            **(
                {
                    "coop_control_lr_mult": float(pol.get("coop_control_lr_mult", pol.get("v22_shared_lr_mult", 1.0))),
                }
                if has_any_coop_ctrl and float(pol.get("coop_control_lr_mult", pol.get("v22_shared_lr_mult", 1.0))) != 1.0
                else {}
            ),
            **(
                {
                    "role_control_lr_mult": float(pol.get("role_control_lr_mult", 3.0)),
                }
                if has_any_role_ctrl and float(pol.get("role_control_lr_mult", 3.0)) != 1.0
                else {}
            ),
            **(
                {
                    "fool_mech_lr_mult": float(pol.get("fool_mech_lr_mult", pol.get("role_control_lr_mult", 3.0))),
                }
                if has_fool_mech and float(pol.get("fool_mech_lr_mult", pol.get("role_control_lr_mult", 3.0))) != 1.0
                else {}
            ),
        },
        "rewards": dict(rew["rewards"]),
        "rollout": {
            "segment_len": 256,
            "max_pending_steps": int(pol.get("max_pending_steps", 4096)),
            "keep_bootstrap_sample": True,
        },
        "episodes": {
            "lineups": COOP_2P_4P_ALL6_LINEUPS,
            "ascensions": [[ascension, 1.0]],
            "seeds": "rng",
            "lineup_ascensions": [],
        },
        **(
            {
                "random_ban": {
                    "p_episode": float(pol["random_ban_p_episode"]),
                    "ban_frac": float(pol.get("random_ban_frac", 0.30)),
                    "seed": int(pol.get("random_ban_seed", seed)),
                }
            }
            if random_ban_input and float(pol.get("random_ban_p_episode", 0.0)) > 0.0
            else {}
        ),
        "hard_case": {
            "mode": str(pol.get("hard_case_mode", "seed_replay")),
            "p_hard": pol.get("p_hard", 0.30),
            "pool_size": 512,
            "max_replays": pol.get("max_replays", 3),
            "max_age_updates": 200,
            **(
                {"seed_min_floor": int(pol["seed_min_floor"])}
                if int(pol.get("seed_min_floor", 0)) > 0
                else {}
            ),
            **(
                {"seed_floor_priority": True}
                if bool(pol.get("seed_floor_priority", False))
                else {}
            ),
            **(
                {
                    "p_fork": float(pol.get("p_fork", 0.60)),
                    "fork_floor_min": int(pol.get("fork_floor_min", 26)),
                    "fork_floor_max": int(pol.get("fork_floor_max", 45)),
                    "fork_on_card_reward": bool(pol.get("fork_on_card_reward", True)),
                    "fork_bank_size": int(pol.get("fork_bank_size", 4)),
                    "max_pending_forks": int(pol.get("max_pending_forks", 4)),
                    "max_snapshots_per_ep": int(pol.get("max_snapshots_per_ep", 2)),
                    **(
                        {
                            "rare_fork_prob": float(pol["rare_fork_prob"]),
                            "rare_fork_top_frac": float(pol.get("rare_fork_top_frac", 0.20)),
                            "rare_fork_bank_size": int(pol.get("rare_fork_bank_size", 4)),
                        }
                        if float(pol.get("rare_fork_prob", 0.0)) > 0.0
                        else {}
                    ),
                    **(
                        {
                            "rloo_alpha": float(pol["rloo_alpha"]),
                            "rloo_sibling_barrier": bool(pol.get("rloo_sibling_barrier", False)),
                        }
                        if float(pol.get("rloo_alpha", 0.0)) > 0.0
                        else {}
                    ),
                }
                if str(pol.get("hard_case_mode", "seed_replay")) in ("midrun_fork", "mixed")
                else {}
            ),
        },
        "actor": {
            "actors": hw["actors"],
            "device": "cuda:0",
            "devices": ["cuda:0"],
            "use_graphs": hw["use_graphs"],
            "temperature": 1.0,
            "max_batch": hw["max_batch"],
            "max_wait_ms": hw["max_wait_ms"],
            "min_group": hw["min_group"],
            "max_inflight": 2,
            "report_interval": 5.0,
            "weight_poll_interval": 2.0,
            "reset_flags": reset_flags,
            "max_episode_decisions": 12000,
            "pile_cap": 600,
            "priority": hw.get("actor_priority", ""),
            "cpus": "",
            "gpu_priority": hw.get("actor_gpu_priority", ""),
            "switch_interval_ms": 5.0 if hw["topology"] == "threads" else 0.0,
            "compile": hw.get("actor_compile", False),
            **(
                {"max_graphs": int(hw["max_actor_graphs"])}
                if int(hw.get("max_actor_graphs", 0) or 0) > 0
                else {}
            ),
        },
        "hosts": {
            "command": [],
            "real": True,
            "real_config": str(
                (REPO_ROOT / hw["host_config"])
                if hw.get("host_config")
                else default_real_host_config(
                    search=str(pol.get("hard_case_mode", "seed_replay")) in ("midrun_fork", "mixed")
                )
            ),
            "extra_args": [],
            "envs_per_actor": hw["envs_per_actor"],
            "start_timeout": 360.0,
            "reset_timeout": 90.0,
            "step_timeout": 90.0,
            "max_restarts": 5,
            "restart_window": 600.0,
            "transport": (
                hw.get("transport", "pipe")
                if sys.platform == "linux"
                else (
                    "stdio"
                    if (sys.platform != "win32" or str(pol.get("hard_case_mode", "seed_replay")) in ("midrun_fork", "mixed"))
                    else hw.get("transport", "stdio")
                )
            ),
            "priority": "",
            "cpus": "",
        },
        "learner": {
            "device": "cuda:0",
            "allow_ppo_config_change": True,
            "iteration_samples": hw["iteration_samples"],
            "ring_capacity_samples": hw["ring_capacity_samples"],
            "max_staleness": 32,
            "checkpoint_interval_s": hw["checkpoint_interval_s"],
            "milestone_every_updates": 25,
            "micro_tokens": hw["micro_tokens"],
            "priority": "",
            "cpus": "",
            "gpu_priority": hw.get("learner_gpu_priority", ""),
            "blocking_sync": hw.get("blocking_sync", False),
            "fast": True,
            "cuda_graphs": hw["cuda_graphs"],
            "compile": hw["compile"],
            "bag_atomic": True,
            "backpressure": "throttle",
            "backlog_high_iterations": float(hw.get("backlog_high_iterations", 1.75)),
            "backlog_low_iterations": float(hw.get("backlog_low_iterations", 1.25)),
            "heartbeat_s": 1800.0,
            "pipeline_prepare": hw["pipeline_prepare"],
            "replica_device": "",
            "acting_weights": str(pol.get("acting_weights", "ema")),
            "confident_keep": pol.get("confident_keep", 0.20),
            "confident_tau": pol.get("confident_tau", 0.95),
            "confident_exempt_kinds": [1, 5, 6, 7, 8],
            **(
                {"confident_policy_only": True}
                if bool(pol.get("confident_policy_only", False))
                else {}
            ),
            **(
                {"confident_unbiased_mode": str(pol["confident_unbiased_mode"])}
                if str(pol.get("confident_unbiased_mode", "off")) != "off"
                else {}
            ),
            **(
                {"cuda_mem_fraction": float(hw["cuda_mem_fraction"])}
                if float(hw.get("cuda_mem_fraction", 0.0) or 0.0) > 0.0
                else {}
            ),
        },
        "shm_mb": hw["shm_mb"],
        "metrics_interval_s": 15.0,
        "gpu_interval_s": 30.0,
        "outcome_window": 500,
        "heartbeat_timeout_s": 1800.0,
        "max_actor_restarts": 20,
        "eval": {"enabled": False},
        "sampling_file": "sampling.json",
        "sampling_poll_s": 30.0,
        "dashboard_interval_s": 120.0,
    }
    if overrides:
        cfg = apply_dot_overrides(cfg, overrides)
    return cfg


def prepare_seed_checkpoint_and_config(
    *,
    init_checkpoint: Path,
    run_name: str,
    run_root: Path,
    ascension: int,
    profile_name: str,
    lr: float,
    max_updates: int | None,
    duration_s: float | None,
    seed: int,
    v22_graft: bool = False,
    hw_preset: str | None = None,
    reward_preset: str | None = None,
    policy_preset: str | None = None,
    overrides: list[str] | tuple[str, ...] = (),
) -> tuple[Path, Path]:
    run_dir = run_root / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = run_dir / "coop_train_config.json"
    seed_ckpt_path = run_dir / "ckpt" / "seed_init.pt"
    _, _, pol_preset_dict, preset_meta = resolve_preset_triad(
        profile_name,
        hw_preset=hw_preset,
        reward_preset=reward_preset,
        policy_preset=policy_preset,
    )
    v22_graft = bool(v22_graft or pol_preset_dict.get("v22_graft", False))

    # Zero-PyTorch fast path on resume: reuse existing model architecture flags from saved config
    # so the launcher wrapper consumes ~25 MB RAM instead of ~540 MB.
    prev_cfg_file = (run_dir / "config.json") if (run_dir / "config.json").exists() else cfg_path
    if seed_ckpt_path.exists() and prev_cfg_file.exists():
        prev = json.loads(prev_cfg_file.read_text(encoding="utf-8"))
        prev_m = prev.get("model", {})
        prev_a = prev.get("actor", {})
        prev_v22 = bool(prev_m.get("calc6_inputs", False)) or v22_graft
        prev_coop_ctrl = bool(prev_m.get("coop_control_v1", False))
        prev_coop_ctrl_v2 = bool(prev_m.get("coop_control_v2", False))
        prev_extra_mods = tuple(
            m for m in GRAFTABLE_CONTROL_MODULES
            if m not in ("coop_control_v1", "coop_control_v2") and bool(prev_m.get(m, False))
        )
        cfg_dict = build_coop_config(
            run_name=run_name,
            run_root=run_root,
            ascension=ascension,
            profile_name=profile_name,
            lr=lr,
            max_updates=max_updates,
            duration_s=duration_s,
            use_fool_mech=bool(prev_m.get("fool_mech", False)),
            plan_slots=int(prev_m.get("plan_slots", 0)),
            structured_obs=bool(prev_m.get("structured_obs", True)),
            public_inputs_v2=bool(prev_m.get("public_inputs_v2", True)),
            reset_flags=int(prev_a.get("reset_flags", V22_RESET_FLAGS if prev_v22 else 15131)),
            seed=seed,
            random_ban_input=bool(prev_m.get("random_ban_input", False)),
            v22_shared=prev_v22,
            coop_control_v1=prev_coop_ctrl,
            coop_control_v2=prev_coop_ctrl_v2,
            extra_control_modules=prev_extra_mods,
            hw_preset=hw_preset,
            reward_preset=reward_preset,
            policy_preset=policy_preset,
            overrides=overrides,
        )
        cfg_path.write_text(json.dumps(cfg_dict, indent=2), encoding="utf-8")
        write_run_manifest(
            run_dir,
            cfg=cfg_dict,
            presets=preset_meta,
            init_checkpoint=init_checkpoint,
            overrides=overrides,
            v22_graft=prev_v22,
            auto_tune_targets=pol_preset_dict.get("auto_tune_targets"),
        )
        print(f"Reusing existing seed checkpoint (zero-torch fast path, v22={prev_v22}) -> {seed_ckpt_path}")
        return cfg_path, seed_ckpt_path

    if str(SPIRENET_PY) not in sys.path:
        sys.path.insert(0, str(SPIRENET_PY))
    os.environ["SPIREHOST_LOCALIZATION"] = str(DEFAULT_LOC_JSON)

    import torch
    from spire.learner import Learner, PPOConfig
    from spire.model import ModelConfig, SpireNet, model_config_dict
    from spire.schema import reset_flags_for
    from spire.tokenize import Tokenizer, TokenizerConfig
    from spire.train import build
    from spire.vocab import Catalog, Vocab
    from spire.vocab_migration import migrate_checkpoint_vocab

    host_vocab_path = HOST_VOCAB_DIR / "vocab.json"
    host_catalog_path = HOST_VOCAB_DIR / "catalog.json"
    host_vocab = Vocab.load(host_vocab_path)

    src_ck = torch.load(init_checkpoint, map_location="cpu", weights_only=False)
    src_extra = src_ck.get("extra", {})
    if src_extra.get("vocab_hash") != host_vocab.hash:
        migrated_path = run_dir / "ckpt" / f"{init_checkpoint.stem}-host-vocab.pt"
        if not migrated_path.exists():
            migrated_path.parent.mkdir(parents=True, exist_ok=True)
            migrate_checkpoint_vocab(
                init_checkpoint,
                migrated_path,
                old_vocab_path=OLD_VOCAB_DIR / "vocab.json",
                old_catalog_path=OLD_VOCAB_DIR / "catalog.json",
                new_vocab_path=host_vocab_path,
                new_catalog_path=host_catalog_path,
            )
            print(f"Migrated checkpoint vocab {src_extra.get('vocab_hash')} -> {host_vocab.hash}: {migrated_path}")
        src_ck = torch.load(migrated_path, map_location="cpu", weights_only=False)
        src_extra = src_ck.get("extra", {})
    src_mc = dict(src_extra["model_config"])
    src_sd = src_ck.get("ema") or src_ck.get("model")
    if src_sd is None:
        raise ValueError(f"Checkpoint {init_checkpoint} has neither 'ema' nor 'model' weights.")

    loaded_universal_head = False
    if bool(src_extra.get("universal", False)) and DEFAULT_UNIVERSAL_OUTCOME_HEAD.is_file():
        head_sd = torch.load(DEFAULT_UNIVERSAL_OUTCOME_HEAD, map_location="cpu", weights_only=True)
        if not (head_sd.keys() <= src_sd.keys() and all(k.startswith("aux_head.") for k in head_sd)):
            raise ValueError(f"Unexpected keys in universal outcome head {DEFAULT_UNIVERSAL_OUTCOME_HEAD}")
        src_sd = {**src_sd, **head_sd}
        loaded_universal_head = True
        print(f"Loaded refitted co-op outcome head into aux_head -> {DEFAULT_UNIVERSAL_OUTCOME_HEAD.name}")

    use_fool_mech = bool(src_mc.get("fool_mech", False))
    plan_slots = int(src_mc.get("plan_slots", 0))
    structured_obs = bool(src_mc.get("structured_obs", True))
    public_inputs_v2 = bool(src_mc.get("public_inputs_v2", True))
    use_random_ban_input = bool(src_mc.get("random_ban_input", False))
    use_v22 = v22_graft or bool(src_mc.get("calc6_inputs", False))
    if use_v22:
        rf = V22_RESET_FLAGS
    else:
        rf = int(
            reset_flags_for(
                True,
                calc=True,
                map_in_combat=True,
                known_draw_positions=True,
                structured_obs=structured_obs,
                public_inputs_v2=public_inputs_v2,
            )
        )

    cfg_dict = build_coop_config(
        run_name=run_name,
        run_root=run_root,
        ascension=ascension,
        profile_name=profile_name,
        lr=lr,
        max_updates=max_updates,
        duration_s=duration_s,
        use_fool_mech=use_fool_mech,
        plan_slots=plan_slots,
        structured_obs=structured_obs,
        public_inputs_v2=public_inputs_v2,
        reset_flags=rf,
        seed=seed,
        random_ban_input=use_random_ban_input,
        v22_shared=use_v22,
        hw_preset=hw_preset,
        reward_preset=reward_preset,
        policy_preset=policy_preset,
        overrides=overrides,
    )

    cfg_path.write_text(json.dumps(cfg_dict, indent=2), encoding="utf-8")
    write_run_manifest(
        run_dir,
        cfg=cfg_dict,
        presets=preset_meta,
        init_checkpoint=init_checkpoint,
        overrides=overrides,
        v22_graft=use_v22,
        auto_tune_targets=pol_preset_dict.get("auto_tune_targets"),
    )
    if not seed_ckpt_path.exists():
        vocab = host_vocab
        catalog = Catalog.load(host_catalog_path, vocab)
        tc = build(TokenizerConfig, cfg_dict["tokenizer"])
        tok = Tokenizer(vocab, tc, native=False)
        mc_kwargs: dict[str, Any] = {
            "d_model": int(src_mc["d_model"]),
            "n_layers": int(src_mc["n_layers"]),
            "n_heads": int(src_mc["n_heads"]),
            "d_ff": int(src_mc["d_ff"]),
            "d_id": int(src_mc["d_id"]),
            "d_cond": int(src_mc["d_cond"]),
            "d_static": int(src_mc.get("d_static", 128)),
            "seat_symmetry": True,
            "value_bins": int(src_mc.get("value_bins", 51)),
            "value_vmin": float(src_mc.get("value_vmin", -0.5)),
            "value_vmax": float(src_mc.get("value_vmax", 2.5)),
            "value_sigma": float(src_mc.get("value_sigma", 0.05)),
            "relic_mech": True,
            "class_mech": True,
            "tactical_mech": True,
            "plan_slots": plan_slots,
            "structured_obs": structured_obs,
            "public_inputs_v2": public_inputs_v2,
            "fool_mech": use_fool_mech,
            **({"random_ban_input": True} if use_random_ban_input else {}),
        }
        if use_v22:
            for mod_name in V22_SHARED_MODULES:
                mc_kwargs[mod_name] = True
            mc_kwargs["coop_control_v1"] = True
            mc_kwargs["coop_control_v2"] = True
        mc = ModelConfig(**mc_kwargs)
        net = SpireNet(tok.layout, mc, catalog)
        if use_v22 and (
            not bool(src_mc.get("calc6_inputs", False))
            or not bool(src_mc.get("coop_control_v1", False))
            or not bool(src_mc.get("coop_control_v2", False))
        ):
            missing, unexpected = net.load_state_dict(src_sd, strict=False)
            if unexpected:
                raise RuntimeError(f"v2.2 graft found unexpected source keys: {unexpected}")
            grafted_sd = copy.deepcopy(net.state_dict())
            print(
                f"Route B-Full surgical graft: preserved {len(src_sd)}/{len(src_sd)} backbone tensors, "
                f"mounted {len(missing)} zero-init v2.2/coop tensors (rf={rf})"
            )
        else:
            net.load_state_dict(src_sd, strict=True)
            grafted_sd = copy.deepcopy(src_sd)

        ppo_cfg = build(PPOConfig, cfg_dict["ppo"])
        # Build Learner on CPU just to construct matching AdamW param_groups & checkpoint envelope.
        learner = Learner(
            net,
            tok,
            ppo_cfg,
            device="cpu",
            fast=False,
            acting_weights="ema",
            confident_keep=cfg_dict["learner"]["confident_keep"],
            confident_tau=cfg_dict["learner"]["confident_tau"],
            confident_exempt_kinds=tuple(cfg_dict["learner"]["confident_exempt_kinds"]),
        )
        learner.rules_mode = "mask"
        learner.ema.load_state_dict(grafted_sd, strict=True)
        learner.version = 0
        learner.updates = 0
        learner.samples_seen = 0
        learner.ema_steps = 0

        extra = {
            "model_config": model_config_dict(mc),
            "tokenizer": cfg_dict["tokenizer"],
            "vocab": str(HOST_VOCAB_DIR / "vocab.json"),
            "catalog": str(HOST_VOCAB_DIR / "catalog.json"),
            "vocab_hash": int(vocab.hash),
            "catalog_hash": int(catalog.hash),
            "vocab_version": int(vocab.vocab_version),
            "game_version": vocab.game_version,
            "run": run_name,
            "init_from": init_checkpoint.name,
            "v22_graft": bool(use_v22),
            "actor_reset_flags": rf,
            **({"multiseat_outcome_heads_refit": True} if loaded_universal_head else {}),
        }
        learner.save(seed_ckpt_path, extra=extra)
        print(f"Prepared trainable co-op seed checkpoint -> {seed_ckpt_path} (from {init_checkpoint.name}, rf={rf})")
    else:
        print(f"Reusing existing seed checkpoint -> {seed_ckpt_path}")

    return cfg_path, seed_ckpt_path


def _load_warm_role_module_weights(
    warm_from_dir: Path,
    modules: Sequence[str],
    expected_sd: Mapping[str, Any],
    *,
    warm_out_scale: float = 0.0,
) -> tuple[dict[str, Any], list[str]]:
    """Load pretrained role-control module tensors from specialist checkpoints in ``warm_from_dir``.

    Output projections (``*out.weight``) are multiplied by ``warm_out_scale`` (``0.0`` gives exact
    Step-0 forward parity while initializing all hidden feature extractors from the specialist).
    """
    import torch

    if not (0.0 <= float(warm_out_scale) <= 1.0):
        raise ValueError(f"warm_out_scale must be in [0.0, 1.0], got {warm_out_scale}")
    loaded: dict[str, Any] = {}
    warmed_modules: list[str] = []
    cache: dict[str, Mapping[str, Any]] = {}
    for mod in modules:
        role = ROLE_CONTROL_SPECIALIST_MAP.get(mod)
        if not role:
            continue
        if role not in cache:
            matches = sorted(warm_from_dir.glob(f"{role}*.pt"))
            if not matches:
                raise FileNotFoundError(f"No {role}*.pt specialist checkpoint found in {warm_from_dir} for {mod}")
            ck = torch.load(matches[0], map_location="cpu", weights_only=False)
            cache[role] = ck.get("ema") or ck.get("model") or {}
        src_sd = cache[role]
        pfx = f"{mod}."
        mod_keys = [k for k in expected_sd if k.startswith(pfx)]
        if not mod_keys:
            continue
        for k in mod_keys:
            if k not in src_sd:
                raise KeyError(f"Specialist checkpoint for {role} missing tensor {k}")
            src_t = src_sd[k]
            exp_t = expected_sd[k]
            if src_t.shape != exp_t.shape:
                raise ValueError(f"Shape mismatch warm-grafting {k}: src={src_t.shape} vs target={exp_t.shape}")
            t = src_t.detach().to(dtype=exp_t.dtype, device="cpu").clone()
            # Scale direct residual output projections by warm_out_scale (0.0 => exact Step-0 forward parity).
            # fool_mech has 4 single-layer bias-free residual output projections (card_in/creature_in/global_in/global_post).
            if k.endswith("out.weight") or (mod == "fool_mech" and k.endswith(".weight")):
                t.mul_(float(warm_out_scale))
            loaded[k] = t
        warmed_modules.append(mod)
    return loaded, warmed_modules


def graft_control_modules_checkpoint(
    ckpt_path: Path,
    *,
    modules: list[str] | tuple[str, ...] = ("coop_control_v1", "coop_control_v2"),
    run_dir: Path | None = None,
    backup: bool = True,
    warm_from_dir: Path | None = None,
    warm_out_scale: float = 0.0,
) -> dict[str, Any]:
    """Surgically graft one or more control modules onto an existing trainable checkpoint.

    Supported modules: ``coop_control_v1/v2`` and all 6 roles' v2.2 control modules
    (``necro_control_v1/v2``, ``silent_control_v1/v2``, ``regent_control_v1``,
    ``orb_control_v1``, ``defect_detail_v1``, ``ironclad_control_v1/v2``, ``fool_control_v1``).

    When ``warm_from_dir`` is provided, newly added role-control modules are warm-initialized from
    the matching ``<ROLE>*.pt`` v2.2 specialist checkpoints with ``*out.weight`` scaled by
    ``warm_out_scale`` (``0.0`` preserves exact Step-0 forward parity while keeping pretrained
    feature extractors).

    Preserves 100% of existing ``model`` weights, ``ema`` weights, per-parameter AdamW moments
    (``step`` / ``exp_avg`` / ``exp_avg_sq``), ``counters``, ``ret_moments``, and ``rng``,
    and updates ``config.json`` / ``coop_train_config.json`` when ``run_dir`` is provided.
    """
    req_mods = tuple(dict.fromkeys(m.strip() for m in modules if m.strip()))
    if not req_mods:
        raise ValueError("modules must be non-empty")
    invalid = [m for m in req_mods if m not in GRAFTABLE_CONTROL_MODULES]
    if invalid:
        raise ValueError(f"Unsupported graft module(s) {invalid}; allowed: {GRAFTABLE_CONTROL_MODULES}")

    if str(SPIRENET_PY) not in sys.path:
        sys.path.insert(0, str(SPIRENET_PY))
    os.environ["SPIREHOST_LOCALIZATION"] = str(DEFAULT_LOC_JSON)

    import shutil
    import torch
    from spire.learner import PPOConfig, _param_groups
    from spire.model import ModelConfig, SpireNet, model_config_dict
    from spire.tokenize import Tokenizer, TokenizerConfig
    from spire.train import build
    from spire.vocab import Catalog, Vocab

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    extra = dict(ck.get("extra") or {})
    old_mc_dict = dict(extra["model_config"])
    to_add = tuple(m for m in req_mods if not bool(old_mc_dict.get(m, False)))
    if not to_add:
        return {"already_grafted": True, "added_modules": [], "warmed_modules": [], "added_tensors": 0, "added_params": 0}

    vocab = Vocab.load(HOST_VOCAB_DIR / "vocab.json")
    catalog = Catalog.load(HOST_VOCAB_DIR / "catalog.json", vocab)
    tok_fields = {f.name for f in TokenizerConfig.__dataclass_fields__.values()}
    tc_kw = {
        k: (tuple(v) if k == "token_buckets" and isinstance(v, list) else v)
        for k, v in (extra.get("tokenizer") or {}).items()
        if k in tok_fields
    }
    tok = Tokenizer(vocab, TokenizerConfig(**tc_kw), native=False)

    old_mc = ModelConfig.from_dict(old_mc_dict)
    new_mc_dict = dict(old_mc_dict)
    for m in to_add:
        new_mc_dict[m] = True
    new_mc = ModelConfig.from_dict(new_mc_dict)

    old_net = SpireNet(tok.layout, old_mc, catalog)
    new_net = SpireNet(tok.layout, new_mc, catalog)

    allowed_prefixes = tuple(f"{m}." for m in to_add)
    missing_m, unexpected_m = new_net.load_state_dict(ck["model"], strict=False)
    if unexpected_m or not missing_m or not all(k.startswith(allowed_prefixes) for k in missing_m):
        raise RuntimeError(f"Unexpected model graft diff: missing={missing_m}, unexpected={unexpected_m}")
    new_model_sd = copy.deepcopy(new_net.state_dict())

    warmed_modules: list[str] = []
    warm_tensors: dict[str, Any] = {}
    if warm_from_dir is not None:
        warm_tensors, warmed_modules = _load_warm_role_module_weights(
            warm_from_dir,
            to_add,
            new_model_sd,
            warm_out_scale=warm_out_scale,
        )
        for k, t in warm_tensors.items():
            new_model_sd[k] = t.clone()

    new_ema_sd: dict[str, Any] | None = None
    if ck.get("ema") is not None:
        ema_net = SpireNet(tok.layout, new_mc, catalog)
        missing_e, unexpected_e = ema_net.load_state_dict(ck["ema"], strict=False)
        if unexpected_e or set(missing_e) != set(missing_m):
            raise RuntimeError(f"Unexpected EMA graft diff: missing={missing_e}, unexpected={unexpected_e}")
        new_ema_sd = copy.deepcopy(ema_net.state_dict())
        for k, t in warm_tensors.items():
            new_ema_sd[k] = t.clone()

    # Preserve per-parameter AdamW moments 1-to-1 by parameter name.
    # Always normalize the saved optimizer against old_net via repartition_public_inputs_v2_optimizer
    # when group count or per-group parameter counts differ (e.g. legacy 10-group checkpoint where
    # coop_control_v1 lived inside v22_shared), and assert exact tensor shapes on every remapped state.
    new_opt_sd = ck.get("optimizer")
    if isinstance(new_opt_sd, dict) and "param_groups" in new_opt_sd:
        from spire.migrate_public_inputs_v2 import repartition_public_inputs_v2_optimizer

        ppo_cfg = build(PPOConfig, ck["config"]) if isinstance(ck.get("config"), dict) else PPOConfig()
        pg_kwargs = dict(
            weight_decay=ppo_cfg.weight_decay,
            plan_lr_mult=ppo_cfg.plans.plan_lr_mult,
            public_inputs_v2_lr_mult=ppo_cfg.public_inputs_v2_lr_mult,
            fool_mech_lr_mult=ppo_cfg.fool_mech_lr_mult,
            crystal_mech_lr_mult=ppo_cfg.crystal_mech_lr_mult,
            class_deck_mech_lr_mult=ppo_cfg.class_deck_mech_lr_mult,
            v22_shared_lr_mult=ppo_cfg.v22_shared_lr_mult,
            coop_control_lr_mult=ppo_cfg.coop_control_lr_mult,
            role_control_lr_mult=ppo_cfg.role_control_lr_mult,
        )
        old_id_to_name = {id(p): n for n, p in old_net.named_parameters()}
        old_groups = _param_groups(old_net, **pg_kwargs)
        old_opt = torch.optim.AdamW(old_groups, lr=ppo_cfg.lr, betas=ppo_cfg.betas, eps=ppo_cfg.adam_eps)

        saved_lens = [len(g["params"]) for g in new_opt_sd["param_groups"]]
        live_lens = [len(g["params"]) for g in old_opt.param_groups]
        if saved_lens != live_lens:
            new_opt_sd = repartition_public_inputs_v2_optimizer(new_opt_sd, old_net, old_opt)

        old_flat_names: list[str] = [old_id_to_name[id(p)] for g in old_opt.param_groups for p in g["params"]]
        old_saved_ids: list[int] = [pid for g in new_opt_sd["param_groups"] for pid in g["params"]]
        if len(old_flat_names) == len(old_saved_ids):
            old_state = new_opt_sd.get("state", {})
            state_by_name = {
                nm: copy.deepcopy(old_state[pid])
                for nm, pid in zip(old_flat_names, old_saved_ids)
                if pid in old_state
            }
            new_id_to_name = {id(p): n for n, p in new_net.named_parameters()}
            new_param_by_name = {n: p for n, p in new_net.named_parameters()}
            new_groups = _param_groups(new_net, **pg_kwargs)
            new_opt = torch.optim.AdamW(new_groups, lr=ppo_cfg.lr, betas=ppo_cfg.betas, eps=ppo_cfg.adam_eps)
            new_template = new_opt.state_dict()
            # Carry over per-group lr/lr_mult/betas from saved optimizer where group tags match
            saved_by_tag = {
                (
                    bool(g.get("role_control")), bool(g.get("coop_control")), bool(g.get("v22_shared")),
                    bool(g.get("class_deck_mech")), bool(g.get("crystal_mech")), bool(g.get("fool_mech")),
                    bool(g.get("public_inputs_v2")), bool(g.get("plan")), float(g.get("weight_decay", 0.0)) > 0.0,
                ): g
                for g in new_opt_sd["param_groups"]
            }
            for ng in new_template["param_groups"]:
                tag = (
                    bool(ng.get("role_control")), bool(ng.get("coop_control")), bool(ng.get("v22_shared")),
                    bool(ng.get("class_deck_mech")), bool(ng.get("crystal_mech")), bool(ng.get("fool_mech")),
                    bool(ng.get("public_inputs_v2")), bool(ng.get("plan")), float(ng.get("weight_decay", 0.0)) > 0.0,
                )
                if tag in saved_by_tag:
                    ng["lr"] = saved_by_tag[tag]["lr"]
                    if "lr_mult" in saved_by_tag[tag]:
                        ng["lr_mult"] = saved_by_tag[tag]["lr_mult"]
            new_flat_names = [new_id_to_name[id(p)] for g in new_opt.param_groups for p in g["params"]]
            new_flat_ids = [pid for g in new_template["param_groups"] for pid in g["params"]]
            remapped_state: dict[int, Any] = {}
            for nm, pid in zip(new_flat_names, new_flat_ids):
                if nm in state_by_name:
                    st = state_by_name[nm]
                    p_shape = new_param_by_name[nm].shape
                    for bk in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                        if bk in st and hasattr(st[bk], "shape") and st[bk].shape != p_shape:
                            raise RuntimeError(
                                f"AdamW state shape mismatch for {nm}.{bk}: {st[bk].shape} != {p_shape}"
                            )
                    remapped_state[pid] = st
            new_template["state"] = remapped_state
            new_opt_sd = new_template

    extra["model_config"] = model_config_dict(new_mc)
    ck["model"] = new_model_sd
    if new_ema_sd is not None:
        ck["ema"] = new_ema_sd
    ck["optimizer"] = new_opt_sd
    ck["extra"] = extra

    if backup:
        tag_sfx = "_".join(to_add) if len(to_add) <= 2 else f"{len(to_add)}mods"
        bak = ckpt_path.with_name(f"{ckpt_path.stem}.pre_{tag_sfx}.pt")
        if not bak.exists():
            shutil.copy2(ckpt_path, bak)
    tmp = ckpt_path.with_suffix(".pt.tmp")
    torch.save(ck, tmp)
    os.replace(tmp, ckpt_path)

    if run_dir is not None:
        for cfg_name in ("config.json", "coop_train_config.json"):
            cp = run_dir / cfg_name
            if cp.is_file():
                d = json.loads(cp.read_text(encoding="utf-8"))
                m_sec = d.setdefault("model", {})
                for m in to_add:
                    m_sec[m] = True
                tmp_c = cp.with_suffix(".json.tmp")
                tmp_c.write_text(json.dumps(d, indent=2), encoding="utf-8")
                os.replace(tmp_c, cp)

    return {
        "already_grafted": False,
        "added_modules": list(to_add),
        "warmed_modules": warmed_modules,
        "warm_out_scale": float(warm_out_scale) if warmed_modules else 0.0,
        "added_tensors": len(missing_m),
        "added_params": sum(int(new_model_sd[k].numel()) for k in missing_m),
    }


def average_checkpoints_swa(
    checkpoint_paths: Sequence[Path],
    output_path: Path,
    *,
    weights_key: str = "ema",
) -> dict[str, Any]:
    """Narrow-window Stochastic Weight Averaging (SWA) over compatible checkpoints.

    Averages floating-point tensors in ``ema`` (and ``model`` when present) across a short window
    of recent checkpoints sharing the same ``model_config`` and ``vocab_hash``, preserving the
    newest checkpoint's metadata envelope (``extra``, ``counters``, ``config``, ``optimizer``).
    """
    import torch

    paths = [Path(p) for p in checkpoint_paths]
    if len(paths) < 2:
        raise ValueError("SWA requires at least 2 checkpoints")
    base_ck = torch.load(paths[-1], map_location="cpu", weights_only=False)
    base_extra = base_ck.get("extra") or {}
    base_mc = base_extra.get("model_config")
    base_vh = base_extra.get("vocab_hash")

    loaded = [torch.load(p, map_location="cpu", weights_only=False) for p in paths[:-1]] + [base_ck]
    for p, ck in zip(paths, loaded):
        ex = ck.get("extra") or {}
        if ex.get("model_config") != base_mc or ex.get("vocab_hash") != base_vh:
            raise ValueError(f"Incompatible checkpoint {p} for SWA (model_config or vocab_hash differs)")

    def _avg_sd(key: str) -> dict[str, Any] | None:
        sds = [ck.get(key) for ck in loaded]
        if any(sd is None for sd in sds):
            return None
        out_sd: dict[str, Any] = {}
        n = float(len(sds))
        for k, ref in sds[-1].items():
            if ref.is_floating_point():
                acc = sum(sd[k].detach().to(torch.float64) for sd in sds) / n
                out_sd[k] = acc.to(dtype=ref.dtype)
            else:
                out_sd[k] = ref.detach().clone()
        return out_sd

    out_ck = copy.deepcopy(base_ck)
    avg_ema = _avg_sd(weights_key)
    if avg_ema is None:
        raise ValueError(f"One or more checkpoints lack {weights_key!r} weights")
    out_ck[weights_key] = avg_ema
    if weights_key == "ema":
        avg_model = _avg_sd("model")
        if avg_model is not None:
            out_ck["model"] = avg_model

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_suffix(".pt.tmp")
    torch.save(out_ck, tmp)
    os.replace(tmp, output_path)
    updates = [int((ck.get("counters") or {}).get("updates", ck.get("version", 0))) for ck in loaded]
    return {"output": str(output_path), "count": len(paths), "updates": updates, "weights_key": weights_key}


def graft_coop_control_v1_checkpoint(
    ckpt_path: Path,
    *,
    run_dir: Path | None = None,
    backup: bool = True,
) -> dict[str, Any]:
    """Backward-compatible wrapper grafting ``coop_control_v1``."""
    return graft_control_modules_checkpoint(
        ckpt_path,
        modules=("coop_control_v1",),
        run_dir=run_dir,
        backup=backup,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="SpireNet 19M Multiplayer Co-op PPO Fine-Tuning launcher.")
    ap.add_argument("--init-checkpoint", type=Path, default=None)
    ap.add_argument("--run-name", default="spirenet_coop_a10_all6")
    ap.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    ap.add_argument("--ascension", type=int, default=10)
    ap.add_argument("--profile", choices=tuple(PROFILES.keys()), default="lite")
    ap.add_argument("--hw-preset", default=None, help="Hardware preset name or JSON path (configs/coop/hardware/*.json).")
    ap.add_argument("--reward-preset", default=None, help="Reward preset name or JSON path (configs/coop/rewards/*.json).")
    ap.add_argument("--policy-preset", default=None, help="Policy preset name or JSON path (configs/coop/policy/*.json).")
    ap.add_argument("--override", action="append", default=[], help="Dot-path config override (repeatable, e.g. --override ppo.lr=2e-5).")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--max-updates", type=int, default=None)
    ap.add_argument("--duration", type=float, default=None)
    ap.add_argument("--seed", type=int, default=20269001)
    ap.add_argument("--v22-graft", action="store_true", help="Surgically graft all 8 shared v2.2 modules + coop_control_v1/v2 (zero-init, rf=134216475) onto a v2.1 co-op backbone.")
    ap.add_argument("--graft-coop-control", action="store_true", help="Surgically graft zero-init coop_control_v1 + coop_control_v2 onto <run_dir>/ckpt/latest.pt and exit.")
    ap.add_argument("--graft-all-roles", action="store_true", help="Surgically graft all 6 roles' v2.2 control modules onto <run_dir>/ckpt/latest.pt and exit.")
    ap.add_argument(
        "--graft-modules",
        default="",
        help="Comma-separated control modules to graft onto <run_dir>/ckpt/latest.pt and exit "
             "(e.g. regent_control_v1,orb_control_v1,defect_detail_v1,ironclad_control_v1,ironclad_control_v2,fool_control_v1).",
    )
    ap.add_argument("--warm-graft", action="store_true", help="Warm-initialize grafted role control modules from v2.2 specialist weights (default dir: .tools/spirenet-weights/v2.2).")
    ap.add_argument("--warm-from-dir", type=Path, default=None, help="Explicit directory containing <ROLE>*.pt v2.2 specialist checkpoints for --warm-graft.")
    ap.add_argument("--warm-out-scale", type=float, default=0.0, help="Scale factor in [0, 1] applied to specialist *out.weight residual projections during --warm-graft (0.0 = exact Step-0 parity).")
    ap.add_argument("--swa-checkpoints", nargs="+", type=Path, default=None, help="Average 2+ compatible checkpoints with narrow-window SWA and exit.")
    ap.add_argument("--swa-out", type=Path, default=None, help="Output path for --swa-checkpoints.")
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--no-tb-bridge", action="store_true")
    args = ap.parse_args()

    if args.swa_checkpoints:
        if not args.swa_out:
            raise SystemExit("--swa-checkpoints requires --swa-out")
        res = average_checkpoints_swa(args.swa_checkpoints, args.swa_out)
        print(f"SWA checkpoint written: {res}")
        return 0

    if args.graft_modules or args.graft_coop_control or args.graft_all_roles:
        run_dir = args.run_root / args.run_name
        if args.graft_modules:
            mods = [m.strip() for m in args.graft_modules.split(",") if m.strip()]
        elif args.graft_all_roles:
            mods = list(ALL_ROLE_CONTROL_MODULES)
        else:
            mods = ["coop_control_v1", "coop_control_v2"]
        warm_dir = args.warm_from_dir or (V22_DIR if args.warm_graft else None)
        res = graft_control_modules_checkpoint(
            run_dir / "ckpt" / "latest.pt",
            modules=mods,
            run_dir=run_dir,
            warm_from_dir=warm_dir,
            warm_out_scale=float(args.warm_out_scale),
        )
        print(f"Control module graft result for {run_dir} ({mods}): {res}")
        return 0

    init_ckpt = resolve_default_init_checkpoint(args.profile, args.init_checkpoint)
    _, _, pol_eff, _ = resolve_preset_triad(
        args.profile,
        hw_preset=args.hw_preset,
        reward_preset=args.reward_preset,
        policy_preset=args.policy_preset,
    )
    effective_lr = float(args.lr) if args.lr is not None else float(pol_eff.get("default_lr", 2.6e-5))

    cfg_path, seed_ckpt = prepare_seed_checkpoint_and_config(
        init_checkpoint=init_ckpt,
        run_name=args.run_name,
        run_root=args.run_root,
        ascension=args.ascension,
        profile_name=args.profile,
        lr=effective_lr,
        max_updates=args.max_updates,
        duration_s=args.duration,
        seed=args.seed,
        v22_graft=bool(args.v22_graft),
        hw_preset=args.hw_preset,
        reward_preset=args.reward_preset,
        policy_preset=args.policy_preset,
        overrides=list(args.override or ()),
    )
    print(f"Config written -> {cfg_path}")
    if args.prepare_only:
        return 0

    run_dir = args.run_root / args.run_name
    latest_ckpt = run_dir / "ckpt" / "latest.pt"

    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["SPIREHOST_LOCALIZATION"] = str(DEFAULT_LOC_JSON)
    # Compiled kernels must outlive the process (and /tmp, a RAM disk on WSL): a cold compile takes ~30 minutes.
    env.setdefault("TORCHINDUCTOR_CACHE_DIR", str(REPO_ROOT / "artifacts" / "torch_compile_cache"))
    # Curb long-run CUDA caching allocator fragmentation on 12 GB WDDM/WSL2 GPUs (avoids >11 GiB VRAM paging slowdown).
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "garbage_collection_threshold:0.75,max_split_size_mb:128")
    env["PYTHONPATH"] = str(SPIRENET_PY) + os.pathsep + str(REPO_ROOT / "python") + os.pathsep + env.get("PYTHONPATH", "")

    tb_proc: subprocess.Popen[bytes] | None = None
    if not args.no_tb_bridge:
        tb_env = dict(os.environ)
        tb_env["PYTHONPATH"] = str(REPO_ROOT / "python")
        tb_proc = subprocess.Popen(
            [sys.executable, "-m", "sts2_rl.spirenet_tb_bridge", "--run-dir", str(run_dir)],
            env=tb_env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        print(f"Started TensorBoard bridge -> {run_dir / 'tb'} (pid={tb_proc.pid})")

    cmd = [sys.executable, "-B", "-m", "spire.train", "--config", str(cfg_path), "--resume"]
    if not latest_ckpt.exists():
        cmd.extend(["--resume-from", str(seed_ckpt)])

    print("Launching:", " ".join(cmd), flush=True)
    try:
        return subprocess.call(cmd, cwd=str(SPIRENET_PY), env=env)
    finally:
        if tb_proc is not None and tb_proc.poll() is None:
            tb_proc.terminate()
            try:
                tb_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                tb_proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
