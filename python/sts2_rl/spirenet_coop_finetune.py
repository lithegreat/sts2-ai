"""Prepare and launch SpireNet 19M Multiplayer Co-op PPO fine-tuning (2P / 3P / 4P, all 6 roles, A10).

Reuses the battle-tested ``third_party/spirenet`` asynchronous PPO stack (``spire.train``),
losslessly migrates any v2.1 EMA checkpoint to the local v0.115.0 SpireHost vocab/catalog,
builds a full trainable checkpoint (``model`` + ``ema`` + fresh AdamW ``optimizer``), and
optionally launches ``spire.train`` alongside ``sts2_rl.spirenet_tb_bridge`` for live TensorBoard.

Usage (from D:\\ss_ai\\python):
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
from typing import Any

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
    HOST_VOCAB_DIR,
    REPO_ROOT,
    SPIRENET_PY,
    SPIRENET_ROOT,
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
V22_RESET_FLAGS: int = 134216475  # Calc3/4/5/6 + StructuredRefs + PublicInputsV2 + Forecast + Calc + MapInCombat


def resolve_default_init_checkpoint(profile_name: str, explicit_ckpt: Path | None = None) -> Path:
    """Resolve init checkpoint: respect explicit override; for full_2p prefer best_coop_4p_a10.pt when available."""
    if explicit_ckpt is not None:
        return explicit_ckpt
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
    v22_shared: bool = False,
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
        }
    if v22_shared:
        for mod_name in V22_SHARED_MODULES:
            model_cfg[mod_name] = True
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
            "epochs": 1,
            "minibatch": hw["minibatch"],
            "micro_batch": hw["micro_batch"],
            "micro_tokens": hw["micro_tokens"],
            "clip": 0.2,
            "adv_norm": True,
            "ent_coef": pol.get("ent_coef", 0.000015),
            "ent_coef_by_kind": pol.get("ent_coef_by_kind", [[8, 0.006], [5, 0.006], [7, 0.003], [1, 0.003]]),
            "ent_coef_seat_scaled": False,
            "exploration_by_kind": pol.get("exploration_by_kind", [[8, 0.025], [5, 0.025], [7, 0.012], [1, 0.025], [6, 0.006]]),
            "exploration_choice_uniform": True,
            "exclude_discard_potion_uniform": True,
            "uniform_kl_by_kind": pol.get("uniform_kl_by_kind", [[8, 0.0012], [5, 0.0012], [7, 0.0004], [1, 0.0008], [3, 0.0001], [6, 0.0003]]),
            "ent_normalize": False,
            "vf_coef": 0.5,
            "value_clip": None,
            "normalize_returns": False,
            "aux_win": 0.30,
            "aux_floors": 0.1,
            "aux_hp": 0.1,
            "floors_scale": 50.0,
            "lr": lr,
            "lr_schedule": "constant",
            "warmup_updates": 0,
            "total_updates": 0,
            "min_lr_frac": 0.25,
            "weight_decay": 0.0001,
            "betas": [0.9, 0.999],
            "adam_eps": 1e-05,
            "grad_clip": 1.0,
            "target_kl": 0.02,
            "kl_lr_target": pol.get("kl_lr_target", 0.0065),
            "ema_decay": 0.95,
            "bf16": True,
            "recompute_values": False,
            "decoupled_clip_anchor": False,
            "advice": [],
            "rules": {"coef_removal": 0.0, "fade_updates": 1000, "floor_removal": 0.0},
            "combat_temperature": pol.get("combat_temperature", 0.96),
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
            **(
                {
                    "crystal_mech_lr_mult": float(pol.get("v22_shared_lr_mult", 1.0)),
                    "class_deck_mech_lr_mult": float(pol.get("v22_shared_lr_mult", 1.0)),
                    "v22_shared_lr_mult": float(pol.get("v22_shared_lr_mult", 1.0)),
                }
                if v22_shared and float(pol.get("v22_shared_lr_mult", 1.0)) != 1.0
                else {}
            ),
        },
        "rewards": dict(rew["rewards"]),
        "rollout": {
            "segment_len": 256,
            "max_pending_steps": 1024,
            "keep_bootstrap_sample": True,
        },
        "episodes": {
            "lineups": COOP_2P_4P_ALL6_LINEUPS,
            "ascensions": [[ascension, 1.0]],
            "seeds": "rng",
            "lineup_ascensions": [],
        },
        "hard_case": {
            "mode": "seed_replay",
            "p_hard": pol.get("p_hard", 0.30),
            "pool_size": 512,
            "max_replays": pol.get("max_replays", 3),
            "max_age_updates": 200,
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
            "report_interval": 15.0,
            "weight_poll_interval": 2.0,
            "reset_flags": reset_flags,
            "max_episode_decisions": 12000,
            "pile_cap": 600,
            "priority": hw.get("actor_priority", ""),
            "cpus": "",
            "gpu_priority": hw.get("actor_gpu_priority", ""),
            "switch_interval_ms": 5.0 if hw["topology"] == "threads" else 0.0,
            "compile": hw.get("actor_compile", False),
        },
        "hosts": {
            "command": [],
            "real": True,
            "real_config": str(SPIRENET_PY / "configs" / "hosts" / "windows.toml"),
            "extra_args": [],
            "envs_per_actor": hw["envs_per_actor"],
            "start_timeout": 180.0,
            "reset_timeout": 90.0,
            "step_timeout": 90.0,
            "max_restarts": 5,
            "restart_window": 600.0,
            "transport": hw.get("transport", "stdio"),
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
            "backlog_high_iterations": 1.75,
            "backlog_low_iterations": 1.25,
            "heartbeat_s": 1800.0,
            "pipeline_prepare": hw["pipeline_prepare"],
            "replica_device": "",
            "acting_weights": "ema",
            "confident_keep": pol.get("confident_keep", 0.20),
            "confident_tau": pol.get("confident_tau", 0.95),
            "confident_exempt_kinds": [1, 5, 6, 7, 8],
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

    # Zero-PyTorch fast path on resume: reuse existing model architecture flags from saved config
    # so the launcher wrapper consumes ~25 MB RAM instead of ~540 MB.
    prev_cfg_file = (run_dir / "config.json") if (run_dir / "config.json").exists() else cfg_path
    if seed_ckpt_path.exists() and prev_cfg_file.exists():
        prev = json.loads(prev_cfg_file.read_text(encoding="utf-8"))
        prev_m = prev.get("model", {})
        prev_a = prev.get("actor", {})
        prev_v22 = bool(prev_m.get("calc6_inputs", False)) or v22_graft
        cfg_dict = build_coop_config(
            run_name=run_name,
            run_root=run_root,
            ascension=ascension,
            profile_name=profile_name,
            lr=lr,
            max_updates=max_updates,
            duration_s=duration_s,
            use_fool_mech=bool(prev_m.get("fool_mech", True)),
            plan_slots=int(prev_m.get("plan_slots", 1)),
            structured_obs=bool(prev_m.get("structured_obs", True)),
            public_inputs_v2=bool(prev_m.get("public_inputs_v2", True)),
            reset_flags=int(prev_a.get("reset_flags", V22_RESET_FLAGS if prev_v22 else 15131)),
            seed=seed,
            v22_shared=prev_v22,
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

    src_ck = torch.load(init_checkpoint, map_location="cpu", weights_only=False)
    src_extra = src_ck.get("extra", {})
    src_mc = dict(src_extra["model_config"])
    src_sd = src_ck.get("ema") or src_ck.get("model")
    if src_sd is None:
        raise ValueError(f"Checkpoint {init_checkpoint} has neither 'ema' nor 'model' weights.")

    use_fool_mech = bool(src_mc.get("fool_mech", False))
    plan_slots = int(src_mc.get("plan_slots", 0))
    structured_obs = bool(src_mc.get("structured_obs", True))
    public_inputs_v2 = bool(src_mc.get("public_inputs_v2", True))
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
        vocab = Vocab.load(HOST_VOCAB_DIR / "vocab.json")
        catalog = Catalog.load(HOST_VOCAB_DIR / "catalog.json", vocab)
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
        }
        if use_v22:
            for mod_name in V22_SHARED_MODULES:
                mc_kwargs[mod_name] = True
        mc = ModelConfig(**mc_kwargs)
        net = SpireNet(tok.layout, mc, catalog)
        if use_v22 and not bool(src_mc.get("calc6_inputs", False)):
            missing, unexpected = net.load_state_dict(src_sd, strict=False)
            if unexpected:
                raise RuntimeError(f"v2.2 graft found unexpected source keys: {unexpected}")
            grafted_sd = copy.deepcopy(net.state_dict())
            print(
                f"Route B-Full surgical graft: preserved {len(src_sd)}/{len(src_sd)} backbone tensors, "
                f"mounted {len(missing)} zero-init v2.2 shared tensors (rf={rf})"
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
        }
        learner.save(seed_ckpt_path, extra=extra)
        print(f"Prepared trainable co-op seed checkpoint -> {seed_ckpt_path} (from {init_checkpoint.name}, rf={rf})")
    else:
        print(f"Reusing existing seed checkpoint -> {seed_ckpt_path}")

    return cfg_path, seed_ckpt_path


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
    ap.add_argument("--v22-graft", action="store_true", help="Surgically graft all 8 shared v2.2 modules (zero-init, rf=134216475) onto a v2.1 co-op backbone.")
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--no-tb-bridge", action="store_true")
    args = ap.parse_args()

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
