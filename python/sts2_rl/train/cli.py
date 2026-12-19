"""CLI argument parser and config builders for full-run PPO training."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

import torch

from ..model import MODEL_PRESETS, ModelConfig
from ..ppo import PPOConfig, parse_screen_coeff_spec
from ..runtime_isolation import get_system_memory_gb


def _parse_num_workers(raw: str) -> int | str:
    s = str(raw).strip().lower()
    if s == "auto":
        return "auto"
    val = int(s)
    if val <= 0:
        raise argparse.ArgumentTypeError(f"--num-workers must be a positive integer or 'auto', got {raw!r}")
    return val


def resolve_auto_num_workers(
    *,
    backend: str,
    min_workers: int,
    min_free_ram_gb: float,
    max_training_ram_gb: float,
    coop_players: int = 1,
) -> int:
    """Estimate initial unbounded worker count from live free/budget RAM (no fixed upper cap)."""
    avail_gb, total_gb = get_system_memory_gb()
    if max_training_ram_gb > 0.0:
        usable_gb = float(max_training_ram_gb) - 4.5
    else:
        usable_gb = min(total_gb - float(min_free_ram_gb), avail_gb - float(min_free_ram_gb)) - 3.0
    est_per_worker = 0.13 if backend == "headless-host" else 0.55
    est = int(max(0.0, usable_gb) / est_per_worker)
    n = max(max(1, int(min_workers)), est)
    cp = max(1, int(coop_players))
    return max(cp, (n // cp) * cp)

SPIRENET_RECIPE_DEFAULTS: dict[str, Any] = {
    "reward_preset": "unbiased",
    "gamma": 0.9998,
    "gae_gamma": 1.0,
    "gae_lambda": 0.99,
    "macro_gae_lambda": 0.99,
    "rollout_steps": 256,
    "ppo_epochs": 1,
    "minibatch_size": 4096,
    "micro_batch_size": 512,
    "max_mb_tokens": 65536,
    "lr": 9.0e-5,
    "min_lr": 1.0e-5,
    "lr_schedule": "constant",
    "weight_decay": 0.0,
    "max_grad_norm": 1.0,
    "kl_lr_target": 0.01,
    "target_kl": 0.03,
    "ema_decay": 0.998,
    "acting_weights": "ema",
    "dropout": 0.0,
    "combat_temperature": 1.0,
    "strategic_temperature": 1.0,
    "strategic_epsilon": 0.0,
    "ent_coef": 0.006,
    "ent_coef_final": 0.006,
    "strategic_ent_mult": 5.0,
    "ent_by_screen": "MAP=2.0,EVENT=2.0,SHOP=5.0,REWARD=5.0,REST_SITE=5.0",
    "explore_by_screen": "MAP=0.01,EVENT=0.02,SHOP=0.02,REWARD=0.02,REST_SITE=0.03",
    "uniform_kl_by_screen": "MAP=0.001,EVENT=0.001,SHOP=0.003,REWARD=0.003,REST_SITE=0.003,CARD_SELECT=0.0005",
    "confident_threshold": 0.90,
    "confident_keep_prob": 0.20,
    "shaping_min_scale": 1.0,
    "hard_seed_prob": 0.0,
    "ppg_every": 0,
    "no_popart": True,
    "no_watchdog": True,
    "episode_gated_rollout": True,
    "max_pending_steps": 1280,
}


def build_arg_parser(*, recipe: str = "default") -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train full-run STS2 RL policy with PPO.")
    p.add_argument("--recipe", choices=("default", "spirenet"), default="default")
    p.add_argument("--run-dir", type=Path, default=Path(r"D:\ss_ai\artifacts\runs\ironclad_a10"))
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--reset-value-head", action="store_true")
    p.add_argument("--migrate-hlgauss", action="store_true")
    p.add_argument("--init-weights", type=Path, default=None)
    p.add_argument("--characters", type=str, default="IRONCLAD")
    p.add_argument("--ascension", type=int, default=10)
    p.add_argument("--model-preset", choices=("4m", "5m", "12m", "19m", "19m-moe"), default="5m")
    p.add_argument("--dropout", type=float, default=None)
    p.add_argument("--id-dropout", type=float, default=0.0)
    p.add_argument("--reward-preset", choices=("legacy", "unbiased"), default="legacy")
    p.add_argument("--auto-curriculum", action="store_true")
    p.add_argument("--curriculum-start", type=int, default=0)
    p.add_argument("--curriculum-threshold", type=float, default=0.15)
    p.add_argument("--curriculum-min-episodes", type=int, default=200)
    p.add_argument("--kickstart-teacher", type=Path, default=None)
    p.add_argument("--spirenet-teacher", type=Path, default=None)
    p.add_argument("--spirenet-teacher-temp", type=float, default=1.0)
    p.add_argument("--spirenet-strategic-smooth", type=float, default=0.0)
    p.add_argument("--spirenet-vocab-dir", type=Path, default=None)
    p.add_argument("--kickstart-phase", type=int, choices=(0, 1), default=1)
    p.add_argument("--kickstart-pi-coef", type=float, default=1.0)
    p.add_argument("--kickstart-v-coef", type=float, default=0.5)
    p.add_argument("--kickstart-fade-updates", type=int, default=1200)
    p.add_argument("--kickstart-wait-release", action="store_true")
    p.add_argument("--plans-file", type=Path, default=None)
    p.add_argument("--plan-free-prob", type=float, default=0.72)
    p.add_argument("--removal-mode", choices=("off", "teach", "free"), default="off")
    p.add_argument("--removal-coef", type=float, default=0.05)
    p.add_argument("--removal-fade-updates", type=int, default=1000)
    p.add_argument("--removal-ratings-file", type=Path, default=None)
    p.add_argument("--taste-prob", type=float, default=0.0)
    p.add_argument("--taste-eps", type=float, default=0.30)
    p.add_argument("--taste-file", type=Path, default=None)
    p.add_argument("--backend", choices=("godot", "headless-host"), default="godot")
    p.add_argument("--headless-stdio", action="store_true")
    p.add_argument("--cuda-graphs", action="store_true")
    p.add_argument("--learner-cuda-graphs", action="store_true")
    p.add_argument("--torch-compile", action="store_true")
    p.add_argument("--num-workers", type=_parse_num_workers, default=6)
    p.add_argument("--actor-procs", type=int, default=0)
    p.add_argument("--actor-device", type=str, default="")
    p.add_argument("--max-staleness", type=int, default=8)
    p.add_argument("--auto-workers", action="store_true")
    p.add_argument("--min-workers", type=int, default=8)
    p.add_argument("--min-free-ram-gb", type=float, default=2.0)
    p.add_argument("--max-training-ram-gb", type=float, default=0.0)
    p.add_argument("--coop-players", type=int, default=1)
    p.add_argument("--coop-base-port", type=int, default=34500)
    p.add_argument("--rollout-steps", type=int, default=128)
    p.add_argument("--episode-gated-rollout", action="store_true")
    p.add_argument("--no-episode-gated-rollout", action="store_true")
    p.add_argument("--max-pending-steps", type=int, default=1280)
    p.add_argument("--no-stitch-segments", action="store_true")
    p.add_argument("--total-updates", type=int, default=1000)
    p.add_argument("--ppo-epochs", type=int, default=2)
    p.add_argument("--minibatch-size", type=int, default=512)
    p.add_argument("--micro-batch-size", type=int, default=0)
    p.add_argument("--lr", type=float, default=1.2e-4)
    p.add_argument("--min-lr", type=float, default=2e-5)
    p.add_argument("--lr-schedule", choices=("cosine", "constant"), default="cosine")
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--target-kl", type=float, default=0.02)
    p.add_argument("--gamma", type=float, default=0.9985)
    p.add_argument("--gae-gamma", type=float, default=None)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--no-macro-micro-gae", action="store_true")
    p.add_argument("--macro-gae-lambda", type=float, default=0.99)
    p.add_argument("--combat-temperature", type=float, default=0.90)
    p.add_argument("--strategic-temperature", type=float, default=1.08)
    p.add_argument("--strategic-epsilon", type=float, default=0.01)
    p.add_argument("--potion-exploration-eps", type=float, default=0.0)
    p.add_argument("--no-choice-uniform", action="store_true")
    p.add_argument("--ent-by-screen", type=str, default="")
    p.add_argument("--explore-by-screen", type=str, default="")
    p.add_argument("--uniform-kl-by-screen", type=str, default="")
    p.add_argument("--value-bins", type=int, default=51)
    p.add_argument("--no-value-symlog", action="store_true")
    p.add_argument("--max-mb-tokens", type=int, default=57344)
    p.add_argument("--ent-coef", type=float, default=0.005)
    p.add_argument("--ent-coef-final", type=float, default=0.002)
    p.add_argument("--strategic-ent-mult", type=float, default=3.0)
    p.add_argument("--confident-threshold", type=float, default=0.92)
    p.add_argument("--confident-keep-prob", type=float, default=0.25)
    p.add_argument("--shaping-min-scale", type=float, default=0.20)
    p.add_argument("--kl-lr-target", type=float, default=0.0)
    p.add_argument("--ema-decay", type=float, default=0.995)
    p.add_argument("--acting-weights", choices=("ema", "online"), default="online")
    p.add_argument("--seed-start", type=int, default=0)
    p.add_argument("--torch-seed", type=int, default=42)
    p.add_argument("--save-every", type=int, default=20)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--eval-episodes", type=int, default=8)
    p.add_argument("--eval-workers", type=int, default=4)
    p.add_argument("--async-eval", action="store_true")
    p.add_argument("--max-steps-per-episode", type=int, default=2000)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--steam-presence", action="store_true")
    p.add_argument("--sync-rollout", action="store_true")
    p.add_argument("--double-buffer", action="store_true")
    p.add_argument("--no-double-buffer", action="store_true")
    p.add_argument("--ppg-every", type=int, default=24)
    p.add_argument("--ppg-epochs", type=int, default=2)
    p.add_argument("--ppg-minibatch-size", type=int, default=512)
    p.add_argument("--ppg-beta-clone", type=float, default=1.0)
    p.add_argument("--ppg-replay-rollouts", type=int, default=2)
    p.add_argument("--no-popart", action="store_true")
    p.add_argument("--hard-seed-prob", type=float, default=0.25)
    p.add_argument("--hard-floor-threshold", type=int, default=24)
    p.add_argument("--rare-seed-prob", type=float, default=0.0)
    p.add_argument("--card-ban-prob", "--card-ban-frac", dest="card_ban_prob", type=float, default=0.0)
    p.add_argument("--card-ban-episode-prob", type=float, default=1.0)
    p.add_argument("--no-watchdog", action="store_true")
    p.add_argument("--no-entity-priors", action="store_true")
    p.add_argument("--prior-blend", type=float, default=0.0)
    p.add_argument("--max-vram-fraction", type=float, default=0.75)
    if recipe == "spirenet":
        p.set_defaults(**SPIRENET_RECIPE_DEFAULTS)
    return p


def parse_train_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Two-pass CLI parser so --recipe spirenet sets defaults while preserving explicit CLI overrides."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--recipe", choices=("default", "spirenet"), default="default")
    known, _ = pre.parse_known_args(argv)
    args = build_arg_parser(recipe=known.recipe).parse_args(argv)
    if getattr(args, "no_episode_gated_rollout", False):
        args.episode_gated_rollout = False
    if args.num_workers == "auto":
        args.auto_workers = True
        args.unbounded_workers = True
        args.num_workers = resolve_auto_num_workers(
            backend=args.backend,
            min_workers=args.min_workers,
            min_free_ram_gb=args.min_free_ram_gb,
            max_training_ram_gb=args.max_training_ram_gb,
            coop_players=args.coop_players,
        )
    else:
        args.unbounded_workers = False
    return args


def build_ppo_config(args: argparse.Namespace) -> PPOConfig:
    cfg = PPOConfig(
        rollout_steps=args.rollout_steps,
        gamma=args.gamma,
        gae_gamma=getattr(args, "gae_gamma", None),
        gae_lambda=args.gae_lambda,
        macro_micro_gae=not args.no_macro_micro_gae,
        macro_gae_lambda=args.macro_gae_lambda,
        combat_temperature=args.combat_temperature,
        strategic_temperature=args.strategic_temperature,
        strategic_epsilon=args.strategic_epsilon,
        max_mb_tokens=args.max_mb_tokens,
        ppo_epochs=args.ppo_epochs,
        minibatch_size=args.minibatch_size,
        micro_batch_size=getattr(args, "micro_batch_size", 0),
        learning_rate=args.lr,
        min_learning_rate=args.min_lr,
        lr_schedule=getattr(args, "lr_schedule", "cosine"),
        weight_decay=getattr(args, "weight_decay", 1e-4),
        max_grad_norm=getattr(args, "max_grad_norm", 0.5),
        target_kl=getattr(args, "target_kl", 0.02) if getattr(args, "target_kl", 0.02) > 0.0 else None,
        ent_coef=args.ent_coef,
        ent_coef_final=args.ent_coef_final,
        strategic_ent_mult=args.strategic_ent_mult,
        use_choice_uniform=not args.no_choice_uniform,
        potion_exploration_eps=args.potion_exploration_eps,
        ent_coef_by_screen=parse_screen_coeff_spec(args.ent_by_screen),
        exploration_by_screen=parse_screen_coeff_spec(args.explore_by_screen),
        uniform_kl_by_screen=parse_screen_coeff_spec(getattr(args, "uniform_kl_by_screen", "")),
        confident_threshold=args.confident_threshold,
        confident_keep_prob=args.confident_keep_prob,
        kl_lr_target=args.kl_lr_target if args.kl_lr_target > 0.0 else None,
        ema_decay=args.ema_decay,
        use_bf16=not args.no_bf16,
        max_vram_fraction=args.max_vram_fraction,
        ppg_every=args.ppg_every,
        ppg_epochs=args.ppg_epochs,
        ppg_minibatch_size=args.ppg_minibatch_size,
        ppg_beta_clone=args.ppg_beta_clone,
        ppg_replay_rollouts=args.ppg_replay_rollouts,
        episode_gated_rollout=bool(getattr(args, "episode_gated_rollout", False)),
        max_pending_steps=int(getattr(args, "max_pending_steps", 1280)),
        stitch_segments=not bool(getattr(args, "no_stitch_segments", False)),
    )
    cfg.validate()
    return cfg


def build_model_config(args: argparse.Namespace, resume_ckpt: dict[str, Any] | None) -> ModelConfig:
    if resume_ckpt is not None:
        raw_cfg = dict(resume_ckpt["model_config"])
        raw_cfg.setdefault("value_bins", 1)
        raw_cfg.setdefault("value_symlog", False)
        for k in ("use_film", "use_owner_pooling", "use_additive_pointer", "use_static_prior", "use_deck_relic_mech"):
            raw_cfg.setdefault(k, False)
        if getattr(args, "migrate_hlgauss", False) and int(raw_cfg.get("value_bins", 1)) == 1:
            target_bins = max(2, int(getattr(args, "value_bins", 51)))
            if args.reward_preset == "unbiased":
                raw_cfg["value_bins"] = target_bins
                raw_cfg["value_symlog"] = False
                raw_cfg["value_min"] = -0.5
                raw_cfg["value_max"] = 2.5
            else:
                use_symlog = not args.no_value_symlog
                raw_cfg["value_bins"] = target_bins
                raw_cfg["value_symlog"] = use_symlog
                raw_cfg["value_min"] = -6.0 if use_symlog else -4.0
                raw_cfg["value_max"] = 6.0 if use_symlog else 4.0
        return ModelConfig(**raw_cfg)

    base_preset = MODEL_PRESETS[args.model_preset]
    if args.reward_preset == "unbiased":
        use_symlog, val_min, val_max = False, -0.5, 2.5
    else:
        use_symlog = (not args.no_value_symlog) and (args.value_bins > 1)
        val_min, val_max = (-6.0, 6.0) if use_symlog else (-4.0, 4.0)
    dropout = base_preset.dropout if getattr(args, "dropout", None) is None else float(args.dropout)
    return replace(
        base_preset,
        dropout=dropout,
        value_bins=args.value_bins,
        value_min=val_min,
        value_max=val_max,
        value_symlog=use_symlog,
        id_dropout=args.id_dropout,
    )
