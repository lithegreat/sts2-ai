"""Full-run PPO training CLI for Slay the Spire 2 on RTX 5070 (bf16 + Entity-Pointer Transformer)."""

from __future__ import annotations

import argparse
import copy
import json
import logging
import random
import signal
import statistics
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from .curriculum import AscensionCurriculum, AscensionCurriculumConfig
from .entity_priors import DEFAULT_PRIORS_PATH, DEFAULT_VOCAB_PATH, apply_entity_priors
from .env_client import Sts2WorkerEnv
from .eval import evaluate_policy
from .kickstart import KickstartConfig, KickstartTeacher
from .removal_rules import RemovalRuleConfig, build_removal_priority_table
from .model import MODEL_PRESETS, EntityTokenTransformer, ModelConfig
from .observation import RunOutcome
from .ppo import (
    BucketedInferenceGraph,
    ExponentialMovingAverage,
    PPOConfig,
    PopArtNormalizer,
    PpgReplayBuffer,
    RolloutBuffer,
    VariableRolloutBuffer,
    adapt_learning_rate,
    check_vram_budget,
    cosine_schedule,
    load_checkpoint,
    parse_screen_coeff_spec,
    ppg_auxiliary_update,
    ppo_update,
    save_checkpoint,
    select_actions,
)
from .reward import EpisodeSummary, RewardConfig
from .runtime_isolation import JobObject
from .seeds import SeedDomain, evaluation_seeds
from .steam_presence import SteamPresenceThread
from .vec_env import Sts2VecEnv, VecEnvConfig
from .vocab import VocabTable
from .watchdog import (
    LocalOptimumWatchdog,
    WatchdogConfig,
    compute_rollout_diversity,
)

logger = logging.getLogger(__name__)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _set_optimizer_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = lr


def _load_init_weights_compatible(
    model: EntityTokenTransformer,
    weights: dict[str, torch.Tensor],
    *,
    src_model_config: dict[str, object] | None = None,
) -> tuple[int, int, list[str]]:
    """Load compatible weights for warm-start (supports feature expansion & value-head schema changes)."""
    target_state = model.state_dict()
    merged: dict[str, torch.Tensor] = {}
    exact_count = 0
    expanded_count = 0
    fresh_keys: list[str] = []

    skip_value_head = False
    if src_model_config is not None:
        src_bins = int(src_model_config.get("value_bins", 1))
        src_min = float(src_model_config.get("value_min", -4.0))
        src_max = float(src_model_config.get("value_max", 4.0))
        src_symlog = bool(src_model_config.get("value_symlog", False))
        dst_cfg = model.config
        if (
            src_bins != dst_cfg.value_bins
            or src_symlog != dst_cfg.value_symlog
            or abs(src_min - dst_cfg.value_min) > 1e-6
            or abs(src_max - dst_cfg.value_max) > 1e-6
        ):
            skip_value_head = True

    for key, dst in target_state.items():
        # Never overwrite deterministic value_bin_centers buffer from an older checkpoint.
        if key == "value_bin_centers" or (
            skip_value_head and key in ("value_head.weight", "value_head.bias")
        ):
            merged[key] = dst
            fresh_keys.append(key)
            continue
        src = weights.get(key)
        if src is not None and src.shape == dst.shape:
            merged[key] = src.to(dtype=dst.dtype, device=dst.device)
            exact_count += 1
        elif (
            src is not None
            and key == "feature_proj.weight"
            and src.ndim == 2
            and dst.ndim == 2
            and src.shape[0] == dst.shape[0]
            and src.shape[1] < dst.shape[1]
        ):
            buf = torch.zeros_like(dst)
            buf[:, : src.shape[1]] = src.to(dtype=dst.dtype, device=dst.device)
            merged[key] = buf
            expanded_count += 1
        else:
            merged[key] = dst
            fresh_keys.append(key)
    model.load_state_dict(merged, strict=True)
    return exact_count, expanded_count, fresh_keys


def _append_jsonl(path: Path, record: dict[str, object]) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train full-run STS2 RL policy with PPO on RTX 5070.")
    p.add_argument(
        "--run-dir",
        type=Path,
        default=Path(r"D:\ss_ai\artifacts\runs\ironclad_a10"),
        help="Directory for checkpoints, metrics.jsonl, and TensorBoard logs.",
    )
    p.add_argument("--resume", type=Path, default=None, help="Checkpoint path to resume from (restores optimizer & step counter).")
    p.add_argument("--init-weights", type=Path, default=None, help="Warm-start model weights from a checkpoint for a new curriculum stage (fresh optimizer & counters).")
    p.add_argument("--characters", type=str, default="IRONCLAD", help="Comma-separated characters.")
    p.add_argument("--ascension", type=int, default=10)
    p.add_argument("--model-preset", choices=("5m", "12m", "19m", "19m-moe"), default="5m", help="EntityTokenTransformer capacity preset.")
    p.add_argument("--id-dropout", type=float, default=0.0, help="Training-only learned entity-ID dropout (forces StaticPrior generalization).")
    p.add_argument("--reward-preset", choices=("legacy", "unbiased"), default="legacy", help="Reward preset: legacy shaped or SpireNet-calibrated unbiased potential-based HP shaping.")
    p.add_argument("--auto-curriculum", action="store_true", help="Enable automated Ascension Curriculum (A0->max_ascension based on rolling win rate).")
    p.add_argument("--curriculum-start", type=int, default=0, help="Initial a* ascension for --auto-curriculum.")
    p.add_argument("--curriculum-threshold", type=float, default=0.15, help="Win rate threshold to advance a* in --auto-curriculum.")
    p.add_argument("--curriculum-min-episodes", type=int, default=200, help="Minimum episodes per ascension before advancing a*.")
    p.add_argument("--kickstart-teacher", type=Path, default=None, help="Teacher checkpoint path for small->large Kickstart distillation.")
    p.add_argument("--kickstart-phase", type=int, choices=(0, 1), default=1, help="0=teacher acts & student distills, 1=student acts & teacher fades.")
    p.add_argument("--kickstart-pi-coef", type=float, default=1.0)
    p.add_argument("--kickstart-v-coef", type=float, default=0.5)
    p.add_argument("--kickstart-fade-updates", type=int, default=1200)
    p.add_argument("--kickstart-wait-release", action="store_true", help="Hold teacher full strength until run_dir/KICK_RELEASE appears.")
    p.add_argument("--plans-file", type=Path, default=None, help="Optional JSON archetype ban-plan file for multi-archetype mastery.")
    p.add_argument("--plan-free-prob", type=float, default=0.72, help="Probability of free (unplanned) episode when --plans-file is set.")
    p.add_argument("--removal-mode", choices=("off", "teach", "free"), default="off", help="Card removal teach->free auxiliary guidance mode.")
    p.add_argument("--removal-coef", type=float, default=0.05, help="Initial removal teach cross-entropy coefficient.")
    p.add_argument("--removal-fade-updates", type=int, default=1000, help="Linear fade horizon in removal free mode.")
    p.add_argument("--removal-ratings-file", type=Path, default=None, help="Optional custom JSON removal ratings table.")
    p.add_argument("--taste-prob", type=float, default=0.0, help="Per-episode Taste card-family exploration probability (0=off).")
    p.add_argument("--taste-eps", type=float, default=0.30, help="Taste mixture weight on active CARD_REWARD decisions.")
    p.add_argument("--taste-file", type=Path, default=None, help="Optional JSON Taste families table (defaults to auto-derived mechanic families).")
    p.add_argument("--backend", choices=("godot", "headless-host"), default="godot", help="Worker backend: godot or pure-.NET headless-host.")
    p.add_argument("--headless-stdio", action="store_true", help="Use zero-TCP stdio binary pipe transport for headless-host workers.")
    p.add_argument("--cuda-graphs", action="store_true", help="Enable bucketed CUDA Graph capture for rollout GPU inference.")
    p.add_argument("--torch-compile", action="store_true", help="Wrap training model with torch.compile for fused kernels.")
    p.add_argument("--num-workers", type=int, default=6)
    p.add_argument("--auto-workers", action="store_true", help="Dynamically scale active workers based on training RAM budget between updates.")
    p.add_argument("--min-workers", type=int, default=8, help="Minimum active workers when --auto-workers is enabled.")
    p.add_argument("--min-free-ram-gb", type=float, default=4.0, help="OS safety margin subtracted from total RAM when --max-training-ram-gb=0.")
    p.add_argument("--max-training-ram-gb", type=float, default=0.0, help="Dedicated physical RAM budget (GiB) for training only (ignores other apps). 0 = total_ram - min_free_ram_gb.")
    p.add_argument("--coop-players", type=int, default=1, help="1=singleplayer, 2..4=local ENet self-play co-op rooms.")
    p.add_argument("--coop-base-port", type=int, default=34500, help="Starting localhost UDP port for co-op rooms.")
    p.add_argument("--rollout-steps", type=int, default=128)
    p.add_argument("--total-updates", type=int, default=1000)
    p.add_argument("--ppo-epochs", type=int, default=2)
    p.add_argument("--minibatch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=1.2e-4)
    p.add_argument("--min-lr", type=float, default=2e-5)
    p.add_argument("--gamma", type=float, default=0.9985)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--no-macro-micro-gae", action="store_true", help="Disable Semi-MDP Macro/Micro dual-stream GAE.")
    p.add_argument("--macro-gae-lambda", type=float, default=0.99, help="GAE lambda for out-of-combat strategic Macro stream.")
    p.add_argument("--combat-temperature", type=float, default=0.90, help="Behavior sampling temperature inside combat (<1.0 = more decisive).")
    p.add_argument("--strategic-temperature", type=float, default=1.08, help="Behavior sampling temperature on strategic non-combat screens (>1.0 = broader deck/route exploration).")
    p.add_argument("--strategic-epsilon", type=float, default=0.01, help="Uniform exploration mixture strictly on multi-action REWARD/REST_SITE screens.")
    p.add_argument("--potion-exploration-eps", type=float, default=0.0, help="Elite/Boss combat potion exploration mixture (exact IS correction).")
    p.add_argument("--no-choice-uniform", action="store_true", help="Disable choice-group uniform exploration (revert to raw action-row uniform).")
    p.add_argument("--ent-by-screen", type=str, default="", help="Optional per-screen entropy multipliers, e.g. 'MAP=2.0,REWARD=3.5,EVENT=3.0,SHOP=2.5,REST_SITE=1.5'.")
    p.add_argument("--explore-by-screen", type=str, default="", help="Optional per-screen exploration epsilons, e.g. 'MAP=0.01,REWARD=0.03,EVENT=0.03,SHOP=0.02,REST_SITE=0.01'.")
    p.add_argument("--value-bins", type=int, default=51, help="Number of HL-Gauss value bins (51 = distributional critic, 1 = scalar MSE critic).")
    p.add_argument("--no-value-symlog", action="store_true", help="Disable symlog spacing on HL-Gauss value bins (reverts to linear [-4, 4] + PopArt).")
    p.add_argument("--max-mb-tokens", type=int, default=57344, help="Max padded tokens per GPU minibatch to prevent VRAM spills on late-game decks.")
    p.add_argument("--ent-coef", type=float, default=0.005)
    p.add_argument("--ent-coef-final", type=float, default=0.002)
    p.add_argument("--strategic-ent-mult", type=float, default=3.0, help="Entropy multiplier on strategic non-combat screens.")
    p.add_argument("--confident-threshold", type=float, default=0.92, help="State-only max_prob threshold for combat confidence filtering.")
    p.add_argument("--confident-keep-prob", type=float, default=0.25, help="Keep fraction for confident combat states (1.0 disables; strategic screens always 100%% kept).")
    p.add_argument("--shaping-min-scale", type=float, default=0.20, help="Final multiplier for intermediate reward shaping annealing.")
    p.add_argument("--kl-lr-target", type=float, default=0.0, help="If >0, adapt LR dynamically to keep approx_kl near this target.")
    p.add_argument("--ema-decay", type=float, default=0.995)
    p.add_argument("--seed-start", type=int, default=0)
    p.add_argument("--torch-seed", type=int, default=42)
    p.add_argument("--save-every", type=int, default=20)
    p.add_argument("--eval-every", type=int, default=50, help="0 disables periodic evaluation.")
    p.add_argument("--eval-episodes", type=int, default=8)
    p.add_argument("--eval-workers", type=int, default=4)
    p.add_argument("--async-eval", action="store_true", help="Run periodic evaluation on a background thread (zero training stall).")
    p.add_argument("--max-steps-per-episode", type=int, default=2000)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--steam-presence", action="store_true", help="Show live AI training status in Steam Friends (AppID 2868840).")
    p.add_argument("--sync-rollout", action="store_true", help="Use lockstep sync stepping instead of async micro-batched rollout.")
    p.add_argument("--double-buffer", action="store_true", help="Opt-in 1-step pipelined double-buffer rollout (faster, slightly off-policy; disabled by default for exact on-policy PPO).")
    p.add_argument("--no-double-buffer", action="store_true", help="Disable overlapping rollout collection with GPU training (default behavior; kept for CLI compatibility).")
    p.add_argument("--ppg-every", type=int, default=24, help="Run PPG auxiliary value+clone phase every N updates (0 disables).")
    p.add_argument("--ppg-epochs", type=int, default=2)
    p.add_argument("--ppg-minibatch-size", type=int, default=512)
    p.add_argument("--ppg-beta-clone", type=float, default=1.0)
    p.add_argument("--ppg-replay-rollouts", type=int, default=2)
    p.add_argument("--no-popart", action="store_true", help="Disable PopArt adaptive value normalization.")
    p.add_argument("--hard-seed-prob", type=float, default=0.25, help="Probability of replaying near-miss high-floor TRAINING seeds.")
    p.add_argument("--hard-floor-threshold", type=int, default=24, help="Minimum floor reached for a defeat seed to enter prioritized pool.")
    p.add_argument("--rare-seed-prob", type=float, default=0.0, help="Probability of replaying empirically rare winning TRAINING builds.")
    p.add_argument("--card-ban-prob", type=float, default=0.0, help="Training-only per-episode random card ban fraction on REWARD screens (e.g. 0.25 prevents single-archetype collapse).")
    p.add_argument("--no-watchdog", action="store_true", help="Disable continuous local-optimum detection and automatic self-correction.")
    p.add_argument("--no-entity-priors", action="store_true", help="Disable structured entity prior initialization on fresh runs.")
    p.add_argument("--prior-blend", type=float, default=0.0, help="Optional >0 blend factor to inject entity priors even on --resume/--init-weights.")
    p.add_argument("--max-vram-fraction", type=float, default=0.75)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = build_arg_parser().parse_args(argv)
    characters = tuple(c.strip().upper() for c in args.characters.split(",") if c.strip())
    if not characters:
        raise ValueError("--characters must specify at least one character")

    run_dir: Path = args.run_dir
    ckpt_dir = run_dir / "checkpoints"
    tb_dir = run_dir / "tb"
    metrics_path = run_dir / "metrics.jsonl"
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    vram_init = check_vram_budget(device, max_fraction=args.max_vram_fraction, enforce=True)
    if vram_init is not None:
        logger.info(
            "GPU: %s | total=%.0f MiB | free=%.0f MiB | budget(%.0f%%)=%.0f MiB",
            vram_init.device_name,
            vram_init.total_bytes / (1024**2),
            vram_init.free_bytes / (1024**2),
            100.0 * args.max_vram_fraction,
            vram_init.budget_bytes / (1024**2),
        )

    _seed_everything(args.torch_seed)

    ppo_cfg = PPOConfig(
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
    ppo_cfg.validate()

    resume_ckpt: dict[str, object] | None = None
    if args.resume is not None:
        resume_ckpt = load_checkpoint(args.resume, map_location=device)
        raw_cfg = dict(resume_ckpt["model_config"])  # type: ignore[arg-type]
        if "value_bins" not in raw_cfg:
            raw_cfg["value_bins"] = 1
        raw_cfg.setdefault("value_symlog", False)
        for k in ("use_film", "use_owner_pooling", "use_additive_pointer", "use_static_prior", "use_deck_relic_mech"):
            raw_cfg.setdefault(k, False)
        model_cfg = ModelConfig(**raw_cfg)
    else:
        base_preset = MODEL_PRESETS[args.model_preset]
        if args.reward_preset == "unbiased":
            use_symlog = False
            val_min, val_max = (-0.5, 2.5)
        else:
            use_symlog = (not args.no_value_symlog) and (args.value_bins > 1)
            val_min, val_max = (-6.0, 6.0) if use_symlog else (-4.0, 4.0)
        model_cfg = replace(
            base_preset,
            value_bins=args.value_bins,
            value_min=val_min,
            value_max=val_max,
            value_symlog=use_symlog,
            id_dropout=args.id_dropout,
        )
    model = EntityTokenTransformer(model_cfg).to(device)
    if args.torch_compile and hasattr(torch, "compile"):
        model = torch.compile(model)  # type: ignore[assignment]
    ema = ExponentialMovingAverage(model, decay=ppo_cfg.ema_decay)

    curriculum = AscensionCurriculum(
        AscensionCurriculumConfig(
            enabled=args.auto_curriculum,
            start_ascension=min(args.curriculum_start, args.ascension),
            max_ascension=args.ascension,
            win_rate_threshold=args.curriculum_threshold,
            min_episodes=args.curriculum_min_episodes,
            window_size=max(400, args.curriculum_min_episodes * 2),
        )
    )
    removal_cfg = RemovalRuleConfig(
        mode=args.removal_mode,
        coef=args.removal_coef,
        fade_updates=args.removal_fade_updates,
        ratings_file=args.removal_ratings_file,
    )
    removal_cfg.validate()
    removal_priority_table: torch.Tensor | None = (
        torch.from_numpy(
            build_removal_priority_table(ratings_file=removal_cfg.ratings_file)
        ).to(device=device)
        if removal_cfg.mode != "off"
        else None
    )

    kickstart_teacher: KickstartTeacher | None = None
    if args.kickstart_teacher is not None:
        kickstart_teacher = KickstartTeacher(
            KickstartConfig(
                teacher_path=args.kickstart_teacher,
                phase=args.kickstart_phase,
                pi_coef=args.kickstart_pi_coef,
                v_coef=args.kickstart_v_coef,
                fade_updates=args.kickstart_fade_updates,
                wait_for_release_file=args.kickstart_wait_release,
            ),
            device=device,
        )
        logger.info(
            "Kickstart enabled: teacher=%s phase=%d pi_coef=%.2f v_coef=%.2f fade=%d",
            args.kickstart_teacher,
            args.kickstart_phase,
            args.kickstart_pi_coef,
            args.kickstart_v_coef,
            args.kickstart_fade_updates,
        )
    adamw_kwargs: dict[str, object] = {
        "lr": ppo_cfg.learning_rate,
        "weight_decay": ppo_cfg.weight_decay,
        "eps": 1e-5,
    }
    if device.type == "cuda":
        adamw_kwargs["fused"] = True
    try:
        optimizer = torch.optim.AdamW(model.parameters(), **adamw_kwargs)  # type: ignore[arg-type]
    except (RuntimeError, TypeError):
        adamw_kwargs.pop("fused", None)
        optimizer = torch.optim.AdamW(model.parameters(), **adamw_kwargs)  # type: ignore[arg-type]

    start_update = 0
    total_env_steps = 0
    episodes_completed = 0
    seed_cursor = args.seed_start
    best_eval_score = float("-inf")
    use_symlog_critic = model_cfg.value_bins > 1 and model_cfg.value_symlog
    popart: PopArtNormalizer | None = (
        None if (args.no_popart or use_symlog_critic) else PopArtNormalizer()
    )
    watchdog = LocalOptimumWatchdog(WatchdogConfig(enabled=not args.no_watchdog))
    try:
        diag_vocab: VocabTable | None = VocabTable.load()
    except Exception:
        diag_vocab = None

    if resume_ckpt is not None:
        ckpt = resume_ckpt
        model.load_state_dict(ckpt["model_state"])
        if ckpt.get("ema_state") is not None:
            ema.load_state_dict(ckpt["ema_state"])
        else:
            ema = ExponentialMovingAverage(model, decay=ppo_cfg.ema_decay)
        optimizer.load_state_dict(ckpt["optimizer_state"])
        start_update = int(ckpt.get("update_count", 0))
        total_env_steps = int(ckpt.get("total_env_steps", 0))
        episodes_completed = int(ckpt.get("episodes_completed", 0))
        seed_cursor = int(ckpt.get("seed_cursor", args.seed_start))
        best_eval_score = float(ckpt.get("best_eval_score", float("-inf")))
        saved_popart = ckpt.get("extra", {}).get("popart_state")
        if saved_popart is not None and popart is not None:
            popart = PopArtNormalizer.from_state_dict(saved_popart)
        saved_wd = ckpt.get("extra", {}).get("watchdog_state")
        if saved_wd is not None:
            watchdog.load_state_dict(saved_wd)
        saved_curr = ckpt.get("extra", {}).get("curriculum_state")
        if saved_curr is not None and args.auto_curriculum:
            curriculum.load_state_dict(saved_curr)
            logger.info(
                "Restored curriculum state: a*=%s",
                {c: curriculum.current_a_star(c) for c in characters},
            )
        if args.prior_blend > 0.0 and DEFAULT_PRIORS_PATH.exists():
            n_priors = apply_entity_priors(
                model,
                vocab_path=DEFAULT_VOCAB_PATH,
                priors_path=DEFAULT_PRIORS_PATH,
                blend=args.prior_blend,
            )
            apply_entity_priors(
                ema.shadow,
                vocab_path=DEFAULT_VOCAB_PATH,
                priors_path=DEFAULT_PRIORS_PATH,
                blend=args.prior_blend,
            )
            logger.info("Blended %d structured entity priors (blend=%.2f) into resumed weights", n_priors, args.prior_blend)
        if ckpt.get("py_random_state") is not None:
            random.setstate(ckpt["py_random_state"])
        if ckpt.get("np_random_state") is not None:
            np.random.set_state(ckpt["np_random_state"])
        if ckpt.get("torch_cpu_state") is not None:
            torch.set_rng_state(ckpt["torch_cpu_state"].cpu())
        logger.info(
            "Resumed from %s at update=%d env_steps=%d episodes=%d seed_cursor=%d",
            args.resume,
            start_update,
            total_env_steps,
            episodes_completed,
            seed_cursor,
        )
    elif args.init_weights is not None:
        ckpt = load_checkpoint(args.init_weights, map_location=device)
        weights = ckpt.get("ema_state") or ckpt["model_state"]
        exact_n, expanded_n, fresh_keys = _load_init_weights_compatible(
            model,
            weights,
            src_model_config=ckpt.get("model_config"),
        )
        saved_popart = ckpt.get("extra", {}).get("popart_state")
        if saved_popart is not None and not use_symlog_critic:
            PopArtNormalizer.from_state_dict(saved_popart).fold_into_linear(model.value_head)
        if args.prior_blend > 0.0 and DEFAULT_PRIORS_PATH.exists():
            n_priors = apply_entity_priors(
                model,
                vocab_path=DEFAULT_VOCAB_PATH,
                priors_path=DEFAULT_PRIORS_PATH,
                blend=args.prior_blend,
            )
            logger.info("Blended %d structured entity priors (blend=%.2f)", n_priors, args.prior_blend)
        ema = ExponentialMovingAverage(model, decay=ppo_cfg.ema_decay)
        logger.info(
            "Warm-started model weights from %s (exact=%d expanded=%d fresh=%d: %s)",
            args.init_weights,
            exact_n,
            expanded_n,
            len(fresh_keys),
            ",".join(fresh_keys[:6]),
        )
    elif not args.no_entity_priors and DEFAULT_PRIORS_PATH.exists():
        n_priors = apply_entity_priors(
            model,
            vocab_path=DEFAULT_VOCAB_PATH,
            priors_path=DEFAULT_PRIORS_PATH,
            blend=0.85,
        )
        ema = ExponentialMovingAverage(model, decay=ppo_cfg.ema_decay)
        logger.info("Initialized %d entity embeddings with structured STS2 priors", n_priors)

    logger.info(
        "Model parameters: %s | workers=%d | rollout=%d (%d samples/update) | bf16=%s | chars=%s A%d",
        f"{model.parameter_count():,}",
        args.num_workers,
        ppo_cfg.rollout_steps,
        args.num_workers * ppo_cfg.rollout_steps,
        ppo_cfg.use_bf16 and device.type == "cuda",
        ",".join(characters),
        args.ascension,
    )

    # Save run configuration snapshot.
    (run_dir / "config.json").write_text(
        json.dumps(
            {
                "characters": list(characters),
                "ascension": args.ascension,
                "num_workers": args.num_workers,
                "total_updates": args.total_updates,
                "model_config": asdict(model_cfg),
                "ppo_config": asdict(ppo_cfg),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    stop_requested = False

    def _handle_stop(signum: int, _frame: object) -> None:
        nonlocal stop_requested
        logger.warning("Received signal %d; finishing current update and saving checkpoint...", signum)
        stop_requested = True

    signal.signal(signal.SIGINT, _handle_stop)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_stop)

    reward_cfg = (
        RewardConfig.unbiased(gamma=ppo_cfg.gamma, max_steps_per_episode=args.max_steps_per_episode)
        if args.reward_preset == "unbiased"
        else RewardConfig(max_steps_per_episode=args.max_steps_per_episode)
    )
    vec_cfg = VecEnvConfig(
        num_workers=args.num_workers,
        seed_domain=SeedDomain.TRAINING,
        seed_start=seed_cursor,
        characters=characters,
        ascension=args.ascension,
        coop_players=args.coop_players,
        coop_base_port=args.coop_base_port,
        hard_seed_prob=args.hard_seed_prob,
        hard_floor_threshold=args.hard_floor_threshold,
        rare_seed_prob=args.rare_seed_prob,
        card_ban_prob=args.card_ban_prob,
        plans_file=args.plans_file,
        plan_free_prob=args.plan_free_prob,
        backend=args.backend,
        headless_stdio=args.headless_stdio,
        auto_workers=args.auto_workers,
        min_workers=args.min_workers,
        min_free_ram_gb=args.min_free_ram_gb,
        max_training_ram_gb=args.max_training_ram_gb,
        reward=reward_cfg,
    )

    writer = SummaryWriter(log_dir=str(tb_dir))
    steam_rp: SteamPresenceThread | None = None
    if args.steam_presence:
        steam_rp = SteamPresenceThread(
            run_dir=run_dir,
            character=characters[0],
            ascension=args.ascension,
            coop_players=args.coop_players,
        )
        steam_rp.start()
    recent_episodes: deque[EpisodeSummary] = deque(maxlen=100)
    use_async = not args.sync_rollout
    use_double_buffer = use_async and args.double_buffer and (not args.no_double_buffer)
    target_rollout_steps = args.num_workers * ppo_cfg.rollout_steps

    ppg_replay = (
        PpgReplayBuffer(max_rollouts=ppo_cfg.ppg_replay_rollouts)
        if ppo_cfg.ppg_every > 0
        else None
    )

    actor_model: EntityTokenTransformer | None = None
    actor_popart: PopArtNormalizer | None = None
    actor_stream = None
    if use_double_buffer:
        actor_model = copy.deepcopy(model).to(device)
        actor_model.eval()
        for p in actor_model.parameters():
            p.requires_grad_(False)
        if device.type == "cuda":
            actor_stream = torch.cuda.Stream(device=device)

    buf_slots: list[VariableRolloutBuffer] = [
        VariableRolloutBuffer(args.num_workers),
        VariableRolloutBuffer(args.num_workers),
    ]
    sync_buffer = RolloutBuffer(ppo_cfg.rollout_steps, args.num_workers)
    pipe_executor = (
        ThreadPoolExecutor(max_workers=1, thread_name_prefix="sts2-pipe")
        if use_double_buffer
        else None
    )

    def _sync_actor_weights() -> None:
        nonlocal actor_popart
        if actor_model is None:
            return
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        actor_model.load_state_dict(model.state_dict())
        actor_model.eval()
        actor_popart = (
            PopArtNormalizer.from_state_dict(popart.state_dict())
            if popart is not None
            else None
        )

    actor_graph_runner: BucketedInferenceGraph | None = None
    if args.cuda_graphs and device.type == "cuda":
        actor_graph_runner = BucketedInferenceGraph(
            actor_model if actor_model is not None else model,
            device=device,
            use_bf16=ppo_cfg.use_bf16,
        )

    def _infer_actor(
        f: list,
        m: list,
        ban_arr: np.ndarray | None = None,
        plan_arr: np.ndarray | None = None,
    ) -> tuple[np.ndarray, ...]:
        if kickstart_teacher is not None and kickstart_teacher.config.phase == 0:
            infer_net = kickstart_teacher.model
            infer_popart = None
            graph_runner = None
        else:
            infer_net = actor_model if actor_model is not None else model
            infer_popart = actor_popart if actor_model is not None else popart
            graph_runner = actor_graph_runner
        if actor_stream is not None:
            with torch.cuda.stream(actor_stream):
                return select_actions(
                    infer_net,
                    f,
                    m,
                    device=device,
                    use_bf16=ppo_cfg.use_bf16,
                    greedy=False,
                    combat_temperature=ppo_cfg.combat_temperature,
                    strategic_temperature=ppo_cfg.strategic_temperature,
                    strategic_epsilon=ppo_cfg.strategic_epsilon,
                    exploration_by_screen=ppo_cfg.exploration_by_screen,
                    potion_exploration_eps=ppo_cfg.potion_exploration_eps,
                    choice_uniform=ppo_cfg.use_choice_uniform,
                    popart=infer_popart,
                    return_max_probs=True,
                    banned_card_ids=ban_arr,
                    plan_id=plan_arr,
                    cuda_graph_runner=graph_runner,
                )
        return select_actions(
            infer_net,
            f,
            m,
            device=device,
            use_bf16=ppo_cfg.use_bf16,
            greedy=False,
            combat_temperature=ppo_cfg.combat_temperature,
            strategic_temperature=ppo_cfg.strategic_temperature,
            strategic_epsilon=ppo_cfg.strategic_epsilon,
            exploration_by_screen=ppo_cfg.exploration_by_screen,
            potion_exploration_eps=ppo_cfg.potion_exploration_eps,
            choice_uniform=ppo_cfg.use_choice_uniform,
            popart=infer_popart,
            return_max_probs=True,
            banned_card_ids=ban_arr,
            plan_id=plan_arr,
            cuda_graph_runner=graph_runner,
        )

    with Sts2VecEnv(vec_cfg, curriculum=curriculum if args.auto_curriculum else None) as vec_env:
        obs_feats, obs_masks, _ = vec_env.reset()
        update = start_update

        def _collect_async_into(buf: VariableRolloutBuffer) -> tuple[np.ndarray, list[EpisodeSummary], int, float]:
            buf.reset()
            t0 = time.perf_counter()
            last_vals, eps, steps = vec_env.collect_async_rollout(
                target_rollout_steps, buf, _infer_actor, pass_conditioning=True
            )
            return last_vals, eps, steps, time.perf_counter() - t0

        pending_rollout: Future | None = None
        cur_slot = 0
        if use_double_buffer and pipe_executor is not None and update < args.total_updates:
            _sync_actor_weights()
            pending_rollout = pipe_executor.submit(_collect_async_into, buf_slots[cur_slot])

        eval_job: JobObject | None = None
        eval_workers_pool: list[Sts2WorkerEnv] = []
        eval_executor: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="sts2-eval-bg")
            if args.async_eval and args.eval_every > 0
            else None
        )
        pending_eval: tuple[int, int, int, Future] | None = None

        def _ensure_eval_workers() -> list[Sts2WorkerEnv]:
            nonlocal eval_job
            if eval_workers_pool:
                return eval_workers_pool
            eval_worker_offset = max(1000, args.num_workers + 100)
            n_eval = min(max(1, args.eval_workers), args.eval_episodes)
            eval_job = JobObject()
            with ThreadPoolExecutor(max_workers=n_eval, thread_name_prefix="sts2-eval-init") as init_pool:
                futs = [
                    init_pool.submit(
                        Sts2WorkerEnv,
                        eval_worker_offset + i,
                        backend=args.backend,
                        job=eval_job,
                        decode_obs=False,
                        use_stdio=args.headless_stdio,
                    )
                    for i in range(n_eval)
                ]
                eval_workers_pool.extend(f.result() for f in futs)
            return eval_workers_pool

        def _handle_eval_result(
            ev_update: int,
            ev_steps: int,
            ev_asc: int,
            eval_report: object,
        ) -> None:
            nonlocal best_eval_score
            from .eval import EvalReport

            assert isinstance(eval_report, EvalReport)
            eval_score = (
                (100.0 * ev_asc if args.auto_curriculum else 0.0)
                + 100.0 * eval_report.win_rate
                + eval_report.mean_floor
            )
            target_hard_floor = max(
                vec_env.hard_floor_threshold,
                min(46, int(round(eval_report.mean_floor - 2.0))),
            )
            if target_hard_floor > vec_env.hard_floor_threshold:
                vec_env.set_hard_floor_threshold(target_hard_floor)
                logger.info(
                    "Advanced hard_floor_threshold -> %d (eval mean_floor=%.2f)",
                    target_hard_floor,
                    eval_report.mean_floor,
                )
            watchdog.observe_eval(
                ev_update,
                eval_win_rate=eval_report.win_rate,
                eval_mean_floor=eval_report.mean_floor,
            )
            writer.add_scalar("eval/win_rate", eval_report.win_rate, ev_steps)
            writer.add_scalar("eval/mean_floor", eval_report.mean_floor, ev_steps)
            writer.add_scalar("eval/max_floor", eval_report.max_floor, ev_steps)
            writer.add_scalar("eval/mean_reward", eval_report.mean_reward, ev_steps)
            top_fatal = [
                {
                    "encounter": r.encounter_key,
                    "seen": r.encounters_seen,
                    "deaths": r.deaths,
                    "death_rate": round(r.death_rate, 3),
                    "mean_hp_loss_ratio": round(r.mean_hp_loss_ratio, 3),
                }
                for r in eval_report.encounter_breakdown[:5]
            ]
            _append_jsonl(
                metrics_path,
                {
                    "event": "eval",
                    "update": ev_update,
                    "env_steps": ev_steps,
                    "ascension": ev_asc,
                    "win_rate": eval_report.win_rate,
                    "mean_floor": eval_report.mean_floor,
                    "median_floor": eval_report.median_floor,
                    "max_floor": eval_report.max_floor,
                    "mean_reward": eval_report.mean_reward,
                    "stalled": eval_report.stalled_episodes,
                    "free_rewards_skipped": eval_report.free_rewards_skipped,
                    "death_by_screen": eval_report.death_by_screen,
                    "top_encounters": top_fatal,
                    "elapsed_sec": round(eval_report.elapsed_sec, 2),
                },
            )
            fatal_tag = (
                " | top_deaths="
                + ", ".join(
                    f"{r['encounter']}({r['deaths']}/{r['seen']})"
                    for r in top_fatal
                    if r["deaths"] > 0
                )
                if any(r["deaths"] > 0 for r in top_fatal)
                else ""
            )
            logger.info(
                "EVAL @ upd %d (A%d): win_rate=%.1f%% mean_floor=%.2f med=%.1f max=%d mean_reward=%.2f free_skip=%d (%.1fs)%s",
                ev_update,
                ev_asc,
                100.0 * eval_report.win_rate,
                eval_report.mean_floor,
                eval_report.median_floor,
                eval_report.max_floor,
                eval_report.mean_reward,
                eval_report.free_rewards_skipped,
                eval_report.elapsed_sec,
                fatal_tag,
            )
            if eval_score > best_eval_score:
                best_eval_score = eval_score
                save_checkpoint(
                    ckpt_dir / "best.pt",
                    model=model,
                    ema=ema,
                    optimizer=optimizer,
                    ppo_config=ppo_cfg,
                    update_count=ev_update,
                    total_env_steps=ev_steps,
                    episodes_completed=episodes_completed,
                    seed_cursor=vec_env.seed_cursor,
                    best_eval_score=best_eval_score,
                    extra={
                        "characters": list(characters),
                        "ascension": ev_asc,
                        "eval_win_rate": eval_report.win_rate,
                        "eval_mean_floor": eval_report.mean_floor,
                        "popart_state": popart.state_dict() if popart is not None else None,
                        "curriculum_state": curriculum.state_dict() if args.auto_curriculum else None,
                    },
                )
                logger.info("New best checkpoint saved (score=%.3f)", best_eval_score)

        try:
            adaptive_lr = ppo_cfg.learning_rate
            watchdog_lr_scale = 1.0
            while update < args.total_updates and not stop_requested:
                update += 1
                t_update_start = time.perf_counter()
                if pending_eval is not None and pending_eval[3].done():
                    ev_u, ev_s, ev_a, ev_f = pending_eval
                    pending_eval = None
                    try:
                        _handle_eval_result(ev_u, ev_s, ev_a, ev_f.result())
                    except Exception as exc:
                        logger.warning("Background eval @ upd %d failed: %s", ev_u, exc)

                progress = (update - 1) / max(args.total_updates - 1, 1)
                sched_lr = max(
                    ppo_cfg.min_learning_rate,
                    min(
                        ppo_cfg.learning_rate,
                        cosine_schedule(ppo_cfg.learning_rate, ppo_cfg.min_learning_rate, progress)
                        * watchdog_lr_scale,
                    ),
                )
                current_lr = min(adaptive_lr, sched_lr) if ppo_cfg.kl_lr_target is not None else sched_lr
                current_ent = cosine_schedule(
                    ppo_cfg.ent_coef, ppo_cfg.ent_coef_final, progress
                )
                current_shaping = cosine_schedule(1.0, args.shaping_min_scale, progress)
                vec_env.set_shaping_scale(current_shaping)
                _set_optimizer_lr(optimizer, current_lr)

                update_episodes: list[EpisodeSummary] = []
                will_eval_this_update = (
                    args.eval_every > 0
                    and (update % args.eval_every == 0)
                    and not stop_requested
                )
                will_ppg_this_update = (
                    ppg_replay is not None
                    and ppo_cfg.ppg_every > 0
                    and (update % ppo_cfg.ppg_every == 0)
                    and not stop_requested
                )

                active_buffer: RolloutBuffer | VariableRolloutBuffer
                if use_double_buffer and pipe_executor is not None:
                    if pending_rollout is None:
                        _sync_actor_weights()
                        pending_rollout = pipe_executor.submit(
                            _collect_async_into, buf_slots[cur_slot]
                        )
                    last_values, update_episodes, steps_collected, rollout_sec = (
                        pending_rollout.result()
                    )
                    pending_rollout = None
                    active_buffer = buf_slots[cur_slot]
                    total_env_steps += steps_collected
                    if update_episodes:
                        recent_episodes.extend(update_episodes)
                        episodes_completed += len(update_episodes)

                    # Sync latest learner weights -> actor_model while no worker is reading it,
                    # optionally auto-tune active worker count based on live free RAM,
                    # then overlap next rollout unless this update will run EVAL or PPG
                    # (which materially moves the shared trunk and would make prefetch stale).
                    if args.auto_workers and (update % 2 == 0):
                        vec_env.auto_tune_workers()
                    next_slot = 1 - cur_slot
                    if (
                        update < args.total_updates
                        and not stop_requested
                        and not will_eval_this_update
                        and not will_ppg_this_update
                    ):
                        _sync_actor_weights()
                        pending_rollout = pipe_executor.submit(
                            _collect_async_into, buf_slots[next_slot]
                        )
                    cur_slot = next_slot
                elif use_async:
                    if args.auto_workers and (update % 2 == 0):
                        vec_env.auto_tune_workers()
                    active_buffer = buf_slots[0]
                    last_values, update_episodes, steps_collected, rollout_sec = (
                        _collect_async_into(buf_slots[0])
                    )
                    total_env_steps += steps_collected
                    if update_episodes:
                        recent_episodes.extend(update_episodes)
                        episodes_completed += len(update_episodes)
                else:
                    sync_buffer.reset()
                    active_buffer = sync_buffer
                    t_rollout_start = time.perf_counter()
                    for _step in range(ppo_cfg.rollout_steps):
                        if vec_env.has_active_conditioning:
                            sync_bans, sync_plans = vec_env.get_slot_conditioning()
                        else:
                            sync_bans, sync_plans = None, None
                        actions, log_probs, values, max_probs = select_actions(
                            model,
                            obs_feats,
                            obs_masks,
                            device=device,
                            use_bf16=ppo_cfg.use_bf16,
                            greedy=False,
                            combat_temperature=ppo_cfg.combat_temperature,
                            strategic_temperature=ppo_cfg.strategic_temperature,
                            strategic_epsilon=ppo_cfg.strategic_epsilon,
                            exploration_by_screen=ppo_cfg.exploration_by_screen,
                            potion_exploration_eps=ppo_cfg.potion_exploration_eps,
                            choice_uniform=ppo_cfg.use_choice_uniform,
                            popart=popart,
                            return_max_probs=True,
                            banned_card_ids=sync_bans,
                            plan_id=sync_plans,
                        )
                        step_res = vec_env.step(actions.tolist())
                        sync_buffer.add(
                            features=obs_feats,
                            action_masks=obs_masks,
                            actions=actions,
                            log_probs=log_probs,
                            values=values,
                            rewards=step_res.rewards,
                            terminated=step_res.terminated,
                            truncated=step_res.truncated,
                            floors=[m.floor for m in step_res.aux_meta] if step_res.aux_meta else None,
                            in_combat=[m.in_combat for m in step_res.aux_meta] if step_res.aux_meta else None,
                            combat_cleared=[m.combat_cleared for m in step_res.aux_meta] if step_res.aux_meta else None,
                            post_hp_ratios=[m.post_hp_ratio for m in step_res.aux_meta] if step_res.aux_meta else None,
                            victory=[m.victory for m in step_res.aux_meta] if step_res.aux_meta else None,
                            final_floors=[m.final_floor for m in step_res.aux_meta] if step_res.aux_meta else None,
                            max_probs=max_probs,
                            banned_cards=(
                                [tuple(int(x) for x in row if x > 0) for row in sync_bans]
                                if sync_bans is not None
                                else None
                            ),
                            plan_ids=sync_plans.tolist() if sync_plans is not None else None,
                        )
                        obs_feats = step_res.features
                        obs_masks = step_res.action_masks
                        total_env_steps += args.num_workers
                        if step_res.completed_episodes:
                            update_episodes.extend(step_res.completed_episodes)
                            recent_episodes.extend(step_res.completed_episodes)
                            episodes_completed += len(step_res.completed_episodes)
                    last_bans, last_plans = (
                        vec_env.get_slot_conditioning()
                        if vec_env.has_active_conditioning
                        else (None, None)
                    )
                    _, _, last_values = select_actions(
                        model,
                        obs_feats,
                        obs_masks,
                        device=device,
                        use_bf16=ppo_cfg.use_bf16,
                        greedy=False,
                        popart=popart,
                        banned_card_ids=last_bans,
                        plan_id=last_plans,
                    )
                    rollout_sec = time.perf_counter() - t_rollout_start

                active_buffer.compute_gae(
                    last_values,
                    gamma=ppo_cfg.gamma,
                    gae_lambda=ppo_cfg.gae_lambda,
                    macro_micro=ppo_cfg.macro_micro_gae,
                    macro_gae_lambda=ppo_cfg.macro_gae_lambda,
                )

                flat_f, flat_m, flat_act, _, _, _, flat_ret = active_buffer.flatten()
                if ppg_replay is not None:
                    ppg_replay.add_rollout(flat_f, flat_m, flat_ret)
                diversity = compute_rollout_diversity(flat_f, flat_act, vocab=diag_vocab)

                vram_pre = check_vram_budget(
                    device, max_fraction=ppo_cfg.max_vram_fraction, enforce=True
                )
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)

                t_train_start = time.perf_counter()
                kick_scale = (
                    kickstart_teacher.current_scale(update, run_dir=run_dir)
                    if kickstart_teacher is not None
                    else 0.0
                )
                metrics = ppo_update(
                    model,
                    optimizer,
                    active_buffer,
                    ppo_cfg,
                    device=device,
                    ent_coef=current_ent,
                    ema=ema,
                    popart=popart,
                    kickstart_teacher=kickstart_teacher,
                    kickstart_scale=kick_scale,
                    kickstart_phase=kickstart_teacher.config.phase if kickstart_teacher is not None else 1,
                    removal_priority_table=removal_priority_table,
                    removal_coef=removal_cfg.current_coef(max(0, update - start_update)),
                )
                if ppo_cfg.kl_lr_target is not None:
                    adaptive_lr = adapt_learning_rate(
                        current_lr,
                        metrics.approx_kl,
                        ppo_cfg.kl_lr_target,
                        min_lr=ppo_cfg.min_learning_rate,
                        max_lr=ppo_cfg.learning_rate,
                    )

                ppg_metrics = None
                if (
                    ppg_replay is not None
                    and ppo_cfg.ppg_every > 0
                    and (update % ppo_cfg.ppg_every == 0)
                    and len(ppg_replay) > 0
                ):
                    _set_optimizer_lr(optimizer, current_lr * 0.5)
                    ppg_metrics = ppg_auxiliary_update(
                        model,
                        optimizer,
                        ppg_replay,
                        ppo_cfg,
                        device=device,
                        ema=ema,
                        popart=popart,
                    )
                    _set_optimizer_lr(optimizer, current_lr)
                    writer.add_scalar("ppg/aux_value_loss", ppg_metrics.aux_value_loss, total_env_steps)
                    writer.add_scalar("ppg/clone_kl", ppg_metrics.clone_kl, total_env_steps)

                train_sec = time.perf_counter() - t_train_start
                update_sec = time.perf_counter() - t_update_start
                sps = target_rollout_steps / max(update_sec, 1e-6)

                # Aggregate episode statistics.
                ep_source = list(recent_episodes) if recent_episodes else update_episodes
                mean_ep_reward = (
                    statistics.fmean(e.total_reward for e in ep_source) if ep_source else 0.0
                )
                mean_floor = (
                    statistics.fmean(e.final_floor for e in ep_source) if ep_source else 0.0
                )
                max_floor = max((e.final_floor for e in ep_source), default=0)
                win_rate = (
                    sum(1 for e in ep_source if e.outcome == RunOutcome.VICTORY) / len(ep_source)
                    if ep_source
                    else 0.0
                )
                stalled_recent = sum(1 for e in update_episodes if e.stalled)
                if device.type == "cuda":
                    vram_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
                else:
                    vram_mb = (
                        vram_pre.allocated_bytes / (1024**2) if vram_pre is not None else 0.0
                    )
                low_hp_rest_total = (
                    diversity.low_hp_rest_heals
                    + diversity.low_hp_rest_smiths
                    + diversity.low_hp_rest_other
                )
                low_hp_heal_rate = (
                    diversity.low_hp_rest_heals / float(low_hp_rest_total)
                    if low_hp_rest_total > 0
                    else None
                )

                curr_summary = curriculum.summary(characters[0]) if args.auto_curriculum else None
                record: dict[str, object] = {
                    "update": update,
                    "env_steps": total_env_steps,
                    "episodes_completed": episodes_completed,
                    "seed_cursor": vec_env.seed_cursor,
                    "lr": current_lr,
                    "ent_coef": current_ent,
                    "rollout_sec": round(rollout_sec, 3),
                    "train_sec": round(train_sec, 3),
                    "update_sec": round(update_sec, 3),
                    "steps_per_sec": round(sps, 2),
                    "policy_loss": round(metrics.policy_loss, 5),
                    "value_loss": round(metrics.value_loss, 5),
                    "aux_loss": round(metrics.aux_loss, 5),
                    "kept_fraction": round(metrics.kept_fraction, 4),
                    "shaping_scale": round(current_shaping, 4),
                    "entropy": round(metrics.entropy, 5),
                    "combat_entropy": round(metrics.combat_entropy, 5),
                    "strategic_entropy": round(metrics.strategic_entropy, 5),
                    "reward_entropy": round(metrics.reward_entropy, 5),
                    "rest_entropy": round(metrics.rest_entropy, 5),
                    "card_pick_unique": diversity.unique_cards_picked,
                    "card_pick_top5_share": round(diversity.top5_card_share, 4),
                    "low_hp_rest_heals": diversity.low_hp_rest_heals,
                    "low_hp_rest_smiths": diversity.low_hp_rest_smiths,
                    "low_hp_heal_rate": round(low_hp_heal_rate, 4) if low_hp_heal_rate is not None else None,
                    "card_ban_prob": round(vec_env.card_ban_prob, 3),
                    "strategic_temperature": round(ppo_cfg.strategic_temperature, 3),
                    "strategic_ent_mult": round(ppo_cfg.strategic_ent_mult, 2),
                    "strategic_epsilon": round(ppo_cfg.strategic_epsilon, 3),
                    "approx_kl": round(metrics.approx_kl, 6),
                    "clip_fraction": round(metrics.clip_fraction, 4),
                    "grad_norm": round(metrics.grad_norm, 4),
                    "explained_variance": round(metrics.explained_variance, 4),
                    "epochs_run": metrics.epochs_run,
                    "mean_ep_reward_100": round(mean_ep_reward, 3),
                    "mean_floor_100": round(mean_floor, 2),
                    "max_floor_100": max_floor,
                    "win_rate_100": round(win_rate, 4),
                    "stalled_in_update": stalled_recent,
                    "active_workers": vec_env.active_workers,
                    "vram_allocated_mb": round(vram_mb, 1),
                    "ppg_aux_value_loss": round(ppg_metrics.aux_value_loss, 5) if ppg_metrics is not None else None,
                    "ppg_clone_kl": round(ppg_metrics.clone_kl, 6) if ppg_metrics is not None else None,
                }
                if curr_summary is not None:
                    record["curriculum_a_star"] = curr_summary["a_star"]
                    record["curriculum_frontier_asc"] = curr_summary["frontier_ascension"]
                    record["curriculum_frontier_wr"] = round(float(curr_summary["frontier_win_rate"]), 4)
                    record["curriculum_frontier_eps"] = curr_summary["frontier_episodes"]
                    writer.add_scalar("curriculum/a_star", float(curr_summary["a_star"]), total_env_steps)
                    writer.add_scalar("curriculum/frontier_win_rate", float(curr_summary["frontier_win_rate"]), total_env_steps)
                    writer.add_scalar("curriculum/frontier_episodes", float(curr_summary["frontier_episodes"]), total_env_steps)
                _append_jsonl(metrics_path, record)

                writer.add_scalar("train/policy_loss", metrics.policy_loss, total_env_steps)
                writer.add_scalar("train/value_loss", metrics.value_loss, total_env_steps)
                writer.add_scalar("train/aux_loss", metrics.aux_loss, total_env_steps)
                writer.add_scalar("train/kept_fraction", metrics.kept_fraction, total_env_steps)
                writer.add_scalar("train/shaping_scale", current_shaping, total_env_steps)
                writer.add_scalar("train/entropy", metrics.entropy, total_env_steps)
                writer.add_scalar("train/approx_kl", metrics.approx_kl, total_env_steps)
                writer.add_scalar("train/clip_fraction", metrics.clip_fraction, total_env_steps)
                writer.add_scalar("train/grad_norm", metrics.grad_norm, total_env_steps)
                writer.add_scalar("train/explained_variance", metrics.explained_variance, total_env_steps)
                writer.add_scalar("train/lr", current_lr, total_env_steps)
                writer.add_scalar("rollout/steps_per_sec", sps, total_env_steps)
                writer.add_scalar("rollout/mean_ep_reward_100", mean_ep_reward, total_env_steps)
                writer.add_scalar("rollout/mean_floor_100", mean_floor, total_env_steps)
                writer.add_scalar("rollout/max_floor_100", max_floor, total_env_steps)
                writer.add_scalar("rollout/win_rate_100", win_rate, total_env_steps)
                writer.add_scalar("system/vram_allocated_mb", vram_mb, total_env_steps)
                writer.add_scalar("system/active_workers", vec_env.active_workers, total_env_steps)
                writer.add_scalar("diag/combat_entropy", metrics.combat_entropy, total_env_steps)
                writer.add_scalar("diag/strategic_entropy", metrics.strategic_entropy, total_env_steps)
                writer.add_scalar("diag/reward_entropy", metrics.reward_entropy, total_env_steps)
                writer.add_scalar("diag/rest_entropy", metrics.rest_entropy, total_env_steps)
                writer.add_scalar("diag/card_pick_unique", diversity.unique_cards_picked, total_env_steps)
                writer.add_scalar("diag/card_pick_top5_share", diversity.top5_card_share, total_env_steps)
                if low_hp_heal_rate is not None:
                    writer.add_scalar("diag/low_hp_heal_rate", low_hp_heal_rate, total_env_steps)
                writer.add_scalar("watchdog/card_ban_prob", vec_env.card_ban_prob, total_env_steps)
                writer.add_scalar("watchdog/strategic_temp", ppo_cfg.strategic_temperature, total_env_steps)
                writer.add_scalar("watchdog/strategic_ent_mult", ppo_cfg.strategic_ent_mult, total_env_steps)
                writer.add_scalar("watchdog/strategic_epsilon", ppo_cfg.strategic_epsilon, total_env_steps)

                # Continuous local-optimum watchdog: diagnose root cause and apply live fixes.
                wd_action = watchdog.observe(
                    update,
                    mean_floor=mean_floor,
                    win_rate=win_rate,
                    explained_variance=metrics.explained_variance,
                    combat_entropy=metrics.combat_entropy,
                    strategic_entropy=metrics.strategic_entropy,
                    reward_entropy=metrics.reward_entropy,
                    rest_entropy=metrics.rest_entropy,
                    diversity=diversity,
                    cur_card_ban_prob=vec_env.card_ban_prob,
                    cur_strategic_temp=ppo_cfg.strategic_temperature,
                    cur_strategic_ent_mult=ppo_cfg.strategic_ent_mult,
                    cur_hard_floor_threshold=vec_env.hard_floor_threshold,
                    cur_strategic_epsilon=ppo_cfg.strategic_epsilon,
                )
                if wd_action is not None:
                    changes: list[str] = []
                    if wd_action.new_card_ban_prob is not None:
                        vec_env.set_card_ban_prob(wd_action.new_card_ban_prob)
                        changes.append(f"card_ban={wd_action.new_card_ban_prob:.2f}")
                    if wd_action.new_hard_floor_threshold is not None:
                        vec_env.set_hard_floor_threshold(wd_action.new_hard_floor_threshold)
                        changes.append(f"hard_floor={wd_action.new_hard_floor_threshold}")
                    if (
                        wd_action.new_strategic_temperature is not None
                        or wd_action.new_strategic_ent_mult is not None
                        or wd_action.new_strategic_epsilon is not None
                    ):
                        ppo_cfg = replace(
                            ppo_cfg,
                            strategic_temperature=(
                                wd_action.new_strategic_temperature
                                if wd_action.new_strategic_temperature is not None
                                else ppo_cfg.strategic_temperature
                            ),
                            strategic_ent_mult=(
                                wd_action.new_strategic_ent_mult
                                if wd_action.new_strategic_ent_mult is not None
                                else ppo_cfg.strategic_ent_mult
                            ),
                            strategic_epsilon=(
                                wd_action.new_strategic_epsilon
                                if wd_action.new_strategic_epsilon is not None
                                else ppo_cfg.strategic_epsilon
                            ),
                        )
                        if wd_action.new_strategic_temperature is not None:
                            changes.append(f"strat_temp={ppo_cfg.strategic_temperature:.2f}")
                        if wd_action.new_strategic_ent_mult is not None:
                            changes.append(f"strat_ent_mult={ppo_cfg.strategic_ent_mult:.1f}")
                        if wd_action.new_strategic_epsilon is not None:
                            changes.append(f"strat_eps={ppo_cfg.strategic_epsilon:.2f}")
                    if wd_action.lr_multiplier is not None:
                        if ppo_cfg.kl_lr_target is not None:
                            adaptive_lr = max(
                                ppo_cfg.min_learning_rate,
                                min(ppo_cfg.learning_rate, current_lr * wd_action.lr_multiplier),
                            )
                            changes.append(f"lr={adaptive_lr:.2e}")
                        else:
                            watchdog_lr_scale = max(
                                0.25, min(1.5, watchdog_lr_scale * wd_action.lr_multiplier)
                            )
                            changes.append(f"lr_scale={watchdog_lr_scale:.2f}")
                    if wd_action.trigger_extra_ppg and ppg_replay is not None and len(ppg_replay) > 0:
                        _set_optimizer_lr(optimizer, current_lr * 0.5)
                        extra_ppg = ppg_auxiliary_update(
                            model,
                            optimizer,
                            ppg_replay,
                            ppo_cfg,
                            device=device,
                            ema=ema,
                            popart=popart,
                        )
                        _set_optimizer_lr(optimizer, current_lr)
                        changes.append(f"extra_PPG(v={extra_ppg.aux_value_loss:.4f})")
                    logger.warning(
                        "[WATCHDOG #%d @ upd %d] %s: %s | applied: %s",
                        watchdog.interventions,
                        update,
                        wd_action.diagnosis,
                        wd_action.reason,
                        ", ".join(changes) if changes else "none",
                    )
                    _append_jsonl(
                        metrics_path,
                        {
                            "event": "watchdog",
                            "update": update,
                            "env_steps": total_env_steps,
                            "diagnosis": wd_action.diagnosis,
                            "reason": wd_action.reason,
                            "applied": changes,
                        },
                    )

                ppg_tag = (
                    f" | PPG(n={ppg_metrics.samples_used} v={ppg_metrics.aux_value_loss:.4f} kl={ppg_metrics.clone_kl:.4f})"
                    if ppg_metrics is not None
                    else ""
                )
                logger.info(
                    "Upd %d/%d | steps=%d (%.1f sps, roll=%.1fs tr=%.2fs) | eps=%d fl=%.2f(max=%d) wr=%.1f%% rew=%.2f | pg=%.4f vf=%.4f ent=%.3f kl=%.4f ev=%.3f%s",
                    update,
                    args.total_updates,
                    total_env_steps,
                    sps,
                    rollout_sec,
                    train_sec,
                    episodes_completed,
                    mean_floor,
                    max_floor,
                    100.0 * win_rate,
                    mean_ep_reward,
                    metrics.policy_loss,
                    metrics.value_loss,
                    metrics.entropy,
                    metrics.approx_kl,
                    metrics.explained_variance,
                    ppg_tag,
                )

                # Periodic checkpointing.
                if update % args.save_every == 0 or update == args.total_updates or stop_requested:
                    ckpt_extra = {
                        "characters": list(characters),
                        "ascension": args.ascension,
                        "popart_state": popart.state_dict() if popart is not None else None,
                        "watchdog_state": watchdog.state_dict(),
                        "curriculum_state": curriculum.state_dict() if args.auto_curriculum else None,
                    }
                    latest_path = ckpt_dir / "latest.pt"
                    save_checkpoint(
                        latest_path,
                        model=model,
                        ema=ema,
                        optimizer=optimizer,
                        ppo_config=ppo_cfg,
                        update_count=update,
                        total_env_steps=total_env_steps,
                        episodes_completed=episodes_completed,
                        seed_cursor=vec_env.seed_cursor,
                        best_eval_score=best_eval_score,
                        extra=ckpt_extra,
                    )
                    if update % (args.save_every * 5) == 0:
                        save_checkpoint(
                            ckpt_dir / f"update_{update:06d}.pt",
                            model=model,
                            ema=ema,
                            optimizer=optimizer,
                            ppo_config=ppo_cfg,
                            update_count=update,
                            total_env_steps=total_env_steps,
                            episodes_completed=episodes_completed,
                            seed_cursor=vec_env.seed_cursor,
                            best_eval_score=best_eval_score,
                            extra=ckpt_extra,
                        )

                # Periodic isolated evaluation on SeedDomain.EVALUATION (reusing persistent eval workers).
                if (
                    args.eval_every > 0
                    and (update % args.eval_every == 0)
                    and not stop_requested
                ):
                    eval_seeds = evaluation_seeds(count=args.eval_episodes, start=0)
                    eval_asc = (
                        int(curriculum.summary(characters[0])["frontier_ascension"])
                        if args.auto_curriculum
                        else args.ascension
                    )
                    eval_worker_offset = max(1000, args.num_workers + 100)
                    reused = _ensure_eval_workers()
                    if eval_executor is not None:
                        if pending_eval is not None:
                            ev_u, ev_s, ev_a, ev_f = pending_eval
                            pending_eval = None
                            try:
                                _handle_eval_result(ev_u, ev_s, ev_a, ev_f.result())
                            except Exception as exc:
                                logger.warning("Background eval @ upd %d failed: %s", ev_u, exc)
                        eval_snapshot = copy.deepcopy(ema.shadow).to(torch.device("cpu"))
                        eval_snapshot.eval()
                        fut = eval_executor.submit(
                            evaluate_policy,
                            eval_snapshot,  # type: ignore[arg-type]
                            seeds=eval_seeds,
                            character=characters[0],
                            ascension=eval_asc,
                            num_workers=args.eval_workers,
                            worker_id_offset=eval_worker_offset,
                            device=torch.device("cpu"),
                            use_bf16=False,
                            backend=args.backend,
                            use_stdio=args.headless_stdio,
                            greedy=True,
                            reward_config=reward_cfg,
                            reuse_workers=reused,
                        )
                        pending_eval = (update, total_env_steps, eval_asc, fut)
                    else:
                        eval_report = evaluate_policy(
                            ema.shadow,  # type: ignore[arg-type]
                            seeds=eval_seeds,
                            character=characters[0],
                            ascension=eval_asc,
                            num_workers=args.eval_workers,
                            worker_id_offset=eval_worker_offset,
                            device=device,
                            use_bf16=ppo_cfg.use_bf16,
                            backend=args.backend,
                            use_stdio=args.headless_stdio,
                            greedy=True,
                            reward_config=reward_cfg,
                            reuse_workers=reused,
                        )
                        _handle_eval_result(update, total_env_steps, eval_asc, eval_report)
        finally:
            if pending_rollout is not None:
                try:
                    pending_rollout.result(timeout=60.0)
                except Exception:
                    pass
            if pending_eval is not None:
                ev_u, ev_s, ev_a, ev_f = pending_eval
                pending_eval = None
                try:
                    _handle_eval_result(ev_u, ev_s, ev_a, ev_f.result(timeout=120.0))
                except Exception as exc:
                    logger.warning("Final background eval @ upd %d failed: %s", ev_u, exc)
            if eval_executor is not None:
                eval_executor.shutdown(wait=True, cancel_futures=True)
            if eval_workers_pool:
                for w in eval_workers_pool:
                    try:
                        w.close()
                    except Exception:
                        pass
                eval_workers_pool.clear()
            if eval_job is not None:
                eval_job.close()
                eval_job = None
            if pipe_executor is not None:
                pipe_executor.shutdown(wait=True, cancel_futures=True)
            if steam_rp is not None:
                steam_rp.stop()
            writer.flush()
            writer.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
