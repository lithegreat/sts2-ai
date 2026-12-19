"""CLI argument parser and config builders for full-run PPO training."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

from ..model import MODEL_PRESETS, ModelConfig
from ..ppo import PPOConfig, parse_screen_coeff_spec


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train full-run STS2 RL policy with PPO.")
    p.add_argument("--run-dir", type=Path, default=Path(r"D:\ss_ai\artifacts\runs\ironclad_a10"))
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--init-weights", type=Path, default=None)
    p.add_argument("--characters", type=str, default="IRONCLAD")
    p.add_argument("--ascension", type=int, default=10)
    p.add_argument("--model-preset", choices=("5m", "12m", "19m", "19m-moe"), default="5m")
    p.add_argument("--id-dropout", type=float, default=0.0)
    p.add_argument("--reward-preset", choices=("legacy", "unbiased"), default="legacy")
    p.add_argument("--auto-curriculum", action="store_true")
    p.add_argument("--curriculum-start", type=int, default=0)
    p.add_argument("--curriculum-threshold", type=float, default=0.15)
    p.add_argument("--curriculum-min-episodes", type=int, default=200)
    p.add_argument("--kickstart-teacher", type=Path, default=None)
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
    p.add_argument("--torch-compile", action="store_true")
    p.add_argument("--num-workers", type=int, default=6)
    p.add_argument("--auto-workers", action="store_true")
    p.add_argument("--min-workers", type=int, default=8)
    p.add_argument("--min-free-ram-gb", type=float, default=4.0)
    p.add_argument("--max-training-ram-gb", type=float, default=0.0)
    p.add_argument("--coop-players", type=int, default=1)
    p.add_argument("--coop-base-port", type=int, default=34500)
    p.add_argument("--rollout-steps", type=int, default=128)
    p.add_argument("--total-updates", type=int, default=1000)
    p.add_argument("--ppo-epochs", type=int, default=2)
    p.add_argument("--minibatch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=1.2e-4)
    p.add_argument("--min-lr", type=float, default=2e-5)
    p.add_argument("--gamma", type=float, default=0.9985)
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
    p.add_argument("--card-ban-prob", type=float, default=0.0)
    p.add_argument("--no-watchdog", action="store_true")
    p.add_argument("--no-entity-priors", action="store_true")
    p.add_argument("--prior-blend", type=float, default=0.0)
    p.add_argument("--max-vram-fraction", type=float, default=0.75)
    return p


def build_ppo_config(args: argparse.Namespace) -> PPOConfig:
    cfg = PPOConfig(
        rollout_steps=args.rollout_steps,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        macro_micro_gae=not args.no_macro_micro_gae,
        macro_gae_lambda=args.macro_gae_lambda,
        combat_temperature=args.combat_temperature,
        strategic_temperature=args.strategic_temperature,
        strategic_epsilon=args.strategic_epsilon,
        max_mb_tokens=args.max_mb_tokens,
        ppo_epochs=args.ppo_epochs,
        minibatch_size=args.minibatch_size,
        learning_rate=args.lr,
        min_learning_rate=args.min_lr,
        ent_coef=args.ent_coef,
        ent_coef_final=args.ent_coef_final,
        strategic_ent_mult=args.strategic_ent_mult,
        use_choice_uniform=not args.no_choice_uniform,
        potion_exploration_eps=args.potion_exploration_eps,
        ent_coef_by_screen=parse_screen_coeff_spec(args.ent_by_screen),
        exploration_by_screen=parse_screen_coeff_spec(args.explore_by_screen),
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
        return ModelConfig(**raw_cfg)

    base_preset = MODEL_PRESETS[args.model_preset]
    if args.reward_preset == "unbiased":
        use_symlog, val_min, val_max = False, -0.5, 2.5
    else:
        use_symlog = (not args.no_value_symlog) and (args.value_bins > 1)
        val_min, val_max = (-6.0, 6.0) if use_symlog else (-4.0, 4.0)
    return replace(
        base_preset,
        value_bins=args.value_bins,
        value_min=val_min,
        value_max=val_max,
        value_symlog=use_symlog,
        id_dropout=args.id_dropout,
    )
