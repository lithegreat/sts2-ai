"""Model/optimizer initialization, warm-start compatibility, and checkpoint restoration."""

from __future__ import annotations

import argparse
import json
import logging
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..curriculum import AscensionCurriculum, AscensionCurriculumConfig
from ..entity_priors import DEFAULT_PRIORS_PATH, DEFAULT_VOCAB_PATH, apply_entity_priors
from ..kickstart import KickstartConfig, KickstartTeacher
from ..model import EntityTokenTransformer, ModelConfig
from ..model_config import project_scalar_value_head_to_hl_gauss
from ..ppo import ExponentialMovingAverage, PPOConfig, PopArtNormalizer, load_checkpoint
from ..removal_rules import RemovalRuleConfig, build_removal_priority_table
from ..spirenet_teacher import SpireNetMultiTeacher, SpireNetTeacher, SpireNetTeacherConfig
from ..vocab import VocabTable
from ..watchdog import LocalOptimumWatchdog, WatchdogConfig
from .cli import build_model_config, build_ppo_config

logger = logging.getLogger(__name__)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def set_optimizer_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = lr


def append_jsonl(path: Path, record: dict[str, object]) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_init_weights_compatible(
    model: EntityTokenTransformer,
    weights: dict[str, torch.Tensor],
    *,
    src_model_config: dict[str, Any] | None = None,
) -> tuple[int, int, list[str]]:
    """Load compatible weights for warm-start (supports feature expansion & value-head schema changes)."""
    target_state = model.state_dict()
    merged: dict[str, torch.Tensor] = {}
    exact_count = expanded_count = 0
    fresh_keys: list[str] = []

    dst_cfg = model.config
    can_project_scalar_to_hlgauss = (
        dst_cfg.value_bins > 1
        and not dst_cfg.value_symlog
        and "value_head.weight" in weights
        and "value_head.bias" in weights
        and weights["value_head.weight"].ndim == 2
        and weights["value_head.weight"].shape[0] == 1
        and weights["value_head.weight"].shape[1] == target_state["value_head.weight"].shape[1]
    )
    projected_vh: tuple[torch.Tensor, torch.Tensor] | None = None
    if can_project_scalar_to_hlgauss:
        w_dist, b_dist = project_scalar_value_head_to_hl_gauss(
            weights["value_head.weight"],
            weights["value_head.bias"],
            v_min=dst_cfg.value_min,
            v_max=dst_cfg.value_max,
            num_bins=dst_cfg.value_bins,
        )
        projected_vh = (
            w_dist.to(dtype=target_state["value_head.weight"].dtype, device=target_state["value_head.weight"].device),
            b_dist.to(dtype=target_state["value_head.bias"].dtype, device=target_state["value_head.bias"].device),
        )

    skip_value_head = False
    if src_model_config is not None:
        skip_value_head = (
            int(src_model_config.get("value_bins", 1)) != dst_cfg.value_bins
            or bool(src_model_config.get("value_symlog", False)) != dst_cfg.value_symlog
            or abs(float(src_model_config.get("value_min", -4.0)) - dst_cfg.value_min) > 1e-6
            or abs(float(src_model_config.get("value_max", 4.0)) - dst_cfg.value_max) > 1e-6
        )

    for key, dst in target_state.items():
        if key == "value_bin_centers":
            merged[key] = dst
            fresh_keys.append(key)
            continue
        if projected_vh is not None and key == "value_head.weight":
            merged[key] = projected_vh[0]
            expanded_count += 1
            continue
        if projected_vh is not None and key == "value_head.bias":
            merged[key] = projected_vh[1]
            expanded_count += 1
            continue
        if skip_value_head and key in ("value_head.weight", "value_head.bias"):
            merged[key] = dst
            fresh_keys.append(key)
            continue
        src = weights.get(key)
        if src is not None and src.shape == dst.shape:
            merged[key] = src.to(dtype=dst.dtype, device=dst.device)
            exact_count += 1
        elif src is not None and key == "feature_proj.weight" and src.ndim == 2 and dst.ndim == 2 and src.shape[0] == dst.shape[0] and src.shape[1] < dst.shape[1]:
            buf = torch.zeros_like(dst)
            buf[:, : src.shape[1]] = src.to(dtype=dst.dtype, device=dst.device)
            merged[key] = buf
            expanded_count += 1
        else:
            merged[key] = dst
            fresh_keys.append(key)

    model.load_state_dict(merged, strict=True)
    return exact_count, expanded_count, fresh_keys


@dataclass
class TrainState:
    characters: tuple[str, ...]
    device: torch.device
    model_cfg: ModelConfig
    ppo_cfg: PPOConfig
    model: EntityTokenTransformer
    ema: ExponentialMovingAverage
    optimizer: torch.optim.Optimizer
    popart: PopArtNormalizer | None
    watchdog: LocalOptimumWatchdog
    curriculum: AscensionCurriculum
    kickstart_teacher: KickstartTeacher | None
    spirenet_teacher: SpireNetTeacher | SpireNetMultiTeacher | None
    removal_cfg: RemovalRuleConfig
    removal_priority_table: torch.Tensor | None
    diag_vocab: VocabTable | None
    start_update: int = 0
    total_env_steps: int = 0
    episodes_completed: int = 0
    seed_cursor: int = 0
    best_eval_score: float = float("-inf")


def init_train_state(args: argparse.Namespace, characters: tuple[str, ...], device: torch.device) -> TrainState:
    ppo_cfg = build_ppo_config(args)
    resume_ckpt = load_checkpoint(args.resume, map_location=device) if args.resume is not None else None
    model_cfg = build_model_config(args, resume_ckpt)

    model = EntityTokenTransformer(model_cfg).to(device)
    if args.torch_compile and hasattr(torch, "compile"):
        model = torch.compile(model)  # type: ignore[assignment]
    ema = ExponentialMovingAverage(model, decay=ppo_cfg.ema_decay)

    curriculum = AscensionCurriculum(AscensionCurriculumConfig(
        enabled=args.auto_curriculum,
        start_ascension=min(args.curriculum_start, args.ascension),
        max_ascension=args.ascension,
        win_rate_threshold=args.curriculum_threshold,
        min_episodes=args.curriculum_min_episodes,
        window_size=max(400, args.curriculum_min_episodes * 2),
    ))
    removal_cfg = RemovalRuleConfig(
        mode=args.removal_mode, coef=args.removal_coef,
        fade_updates=args.removal_fade_updates, ratings_file=args.removal_ratings_file,
    )
    removal_cfg.validate()
    removal_table = (
        torch.from_numpy(build_removal_priority_table(ratings_file=removal_cfg.ratings_file)).to(device=device)
        if removal_cfg.mode != "off" else None
    )

    kickstart_teacher: KickstartTeacher | None = None
    if args.kickstart_teacher is not None:
        kickstart_teacher = KickstartTeacher(KickstartConfig(
            teacher_path=args.kickstart_teacher, phase=args.kickstart_phase,
            pi_coef=args.kickstart_pi_coef, v_coef=args.kickstart_v_coef,
            fade_updates=args.kickstart_fade_updates, wait_for_release_file=args.kickstart_wait_release,
        ), device=device)
        logger.info("Kickstart enabled: teacher=%s phase=%d pi=%.2f v=%.2f fade=%d", args.kickstart_teacher, args.kickstart_phase, args.kickstart_pi_coef, args.kickstart_v_coef, args.kickstart_fade_updates)

    spirenet_teacher: SpireNetTeacher | SpireNetMultiTeacher | None = None
    if getattr(args, "spirenet_teacher", None) is not None:
        if kickstart_teacher is not None:
            raise ValueError("cannot enable both --kickstart-teacher and --spirenet-teacher simultaneously")
        sp_kwargs: dict[str, Any] = dict(
            checkpoint_path=args.spirenet_teacher,
            phase=args.kickstart_phase,
            pi_coef=args.kickstart_pi_coef,
            v_coef=args.kickstart_v_coef,
            fade_updates=args.kickstart_fade_updates,
            strategic_smooth=float(getattr(args, "spirenet_strategic_smooth", 0.0)),
            temperature=float(getattr(args, "spirenet_teacher_temp", 1.0)),
            wait_for_release_file=args.kickstart_wait_release,
        )
        if getattr(args, "spirenet_vocab_dir", None) is not None:
            sp_kwargs["vocab_dir"] = args.spirenet_vocab_dir
        sp_cfg = SpireNetTeacherConfig(**sp_kwargs)
        if args.spirenet_teacher.is_dir() or len(characters) > 1:
            spirenet_teacher = SpireNetMultiTeacher(
                sp_cfg, characters=characters, device=device, use_bf16=ppo_cfg.use_bf16
            )
        else:
            spirenet_teacher = SpireNetTeacher(
                sp_cfg, device=device, use_bf16=ppo_cfg.use_bf16
            )

    adamw_kwargs: dict[str, Any] = {"lr": ppo_cfg.learning_rate, "weight_decay": ppo_cfg.weight_decay, "eps": 1e-5}
    if device.type == "cuda":
        adamw_kwargs["fused"] = True
    try:
        optimizer = torch.optim.AdamW(model.parameters(), **adamw_kwargs)
    except (RuntimeError, TypeError):
        adamw_kwargs.pop("fused", None)
        optimizer = torch.optim.AdamW(model.parameters(), **adamw_kwargs)

    use_distributional_critic = model_cfg.value_bins > 1
    popart: PopArtNormalizer | None = None if (args.no_popart or use_distributional_critic) else PopArtNormalizer()
    watchdog = LocalOptimumWatchdog(WatchdogConfig(enabled=not args.no_watchdog))
    try:
        diag_vocab: VocabTable | None = VocabTable.load()
    except Exception:
        diag_vocab = None

    state = TrainState(
        characters=characters, device=device, model_cfg=model_cfg, ppo_cfg=ppo_cfg,
        model=model, ema=ema, optimizer=optimizer, popart=popart, watchdog=watchdog,
        curriculum=curriculum, kickstart_teacher=kickstart_teacher, spirenet_teacher=spirenet_teacher,
        removal_cfg=removal_cfg, removal_priority_table=removal_table, diag_vocab=diag_vocab,
        seed_cursor=args.seed_start,
    )

    if resume_ckpt is not None:
        src_bins = int(resume_ckpt.get("model_config", {}).get("value_bins", 1))
        migrating_hlgauss = bool(getattr(args, "migrate_hlgauss", False)) and src_bins == 1 and model_cfg.value_bins > 1
        extra = resume_ckpt.get("extra", {})
        if migrating_hlgauss:
            def _fold_popart_scalar(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
                pa_state = extra.get("popart_state")
                if pa_state is None or "value_head.weight" not in sd or "value_head.bias" not in sd:
                    return sd
                pa = PopArtNormalizer.from_state_dict(pa_state)
                out = dict(sd)
                out["value_head.weight"] = sd["value_head.weight"] * pa.std
                out["value_head.bias"] = sd["value_head.bias"] * pa.std + pa.mean
                return out

            load_init_weights_compatible(
                model, _fold_popart_scalar(resume_ckpt["model_state"]), src_model_config=resume_ckpt.get("model_config")
            )
            if resume_ckpt.get("ema_state") is not None:
                load_init_weights_compatible(
                    ema.shadow, _fold_popart_scalar(resume_ckpt["ema_state"]), src_model_config=resume_ckpt.get("model_config")  # type: ignore[arg-type]
                )
            else:
                state.ema = ExponentialMovingAverage(model, decay=ppo_cfg.ema_decay)
            # Load optimizer state while dropping only value_head moments (whose shape changed 1 -> K).
            saved_opt = resume_ckpt["optimizer_state"]
            vh_param_ids = {id(p) for p in model.value_head.parameters()}
            live_id_to_idx: dict[int, int] = {}
            idx_counter = 0
            for grp in optimizer.param_groups:
                for p in grp["params"]:
                    live_id_to_idx[id(p)] = idx_counter
                    idx_counter += 1
            vh_indices = {live_id_to_idx[pid] for pid in vh_param_ids if pid in live_id_to_idx}
            filtered_state = {
                k: v for k, v in saved_opt.get("state", {}).items() if int(k) not in vh_indices
            }
            optimizer.load_state_dict({"state": filtered_state, "param_groups": saved_opt["param_groups"]})
            logger.warning(
                "Migrated scalar value_head -> %d-bin HL-Gauss [%.2f, %.2f] on resume (policy/trunk/optimizer preserved)",
                model_cfg.value_bins, model_cfg.value_min, model_cfg.value_max,
            )
        else:
            model.load_state_dict(resume_ckpt["model_state"])
            if resume_ckpt.get("ema_state") is not None:
                ema.load_state_dict(resume_ckpt["ema_state"])
            else:
                state.ema = ExponentialMovingAverage(model, decay=ppo_cfg.ema_decay)
            optimizer.load_state_dict(resume_ckpt["optimizer_state"])
        state.start_update = int(resume_ckpt.get("update_count", 0))
        state.total_env_steps = int(resume_ckpt.get("total_env_steps", 0))
        state.episodes_completed = int(resume_ckpt.get("episodes_completed", 0))
        state.seed_cursor = int(resume_ckpt.get("seed_cursor", args.seed_start))
        state.best_eval_score = float(resume_ckpt.get("best_eval_score", float("-inf")))
        had_legacy_popart_on_dist = (not migrating_hlgauss) and use_distributional_critic and (extra.get("popart_state") is not None)
        if "ema_updates" in extra and extra["ema_updates"] is not None:
            state.ema.updates = int(extra["ema_updates"])
        elif not migrating_hlgauss and resume_ckpt.get("ema_state") is not None:
            # Mature resumed checkpoints continue at full EMA decay unless value_head is reset below.
            state.ema.updates = max(state.ema.updates, state.start_update * 5)
        if extra.get("popart_state") is not None and state.popart is not None:
            state.popart = PopArtNormalizer.from_state_dict(extra["popart_state"])
        if getattr(args, "reset_value_head", False) or had_legacy_popart_on_dist:
            model.value_head.reset_parameters()
            state.ema.shadow.value_head.load_state_dict(model.value_head.state_dict())  # type: ignore[union-attr]
            state.ema.updates = 0
            for param in model.value_head.parameters():
                optimizer.state.pop(param, None)
            reason = "legacy PopArt contamination on distributional HL-Gauss" if had_legacy_popart_on_dist else "--reset-value-head"
            logger.warning("Reset value_head weights & optimizer moments on resume (%s); backbone & policy preserved", reason)
        if extra.get("watchdog_state") is not None:
            watchdog.load_state_dict(extra["watchdog_state"])
        if extra.get("curriculum_state") is not None and args.auto_curriculum:
            curriculum.load_state_dict(extra["curriculum_state"])
        if args.prior_blend > 0.0 and DEFAULT_PRIORS_PATH.exists():
            n_priors = apply_entity_priors(model, vocab_path=DEFAULT_VOCAB_PATH, priors_path=DEFAULT_PRIORS_PATH, blend=args.prior_blend)
            apply_entity_priors(state.ema.shadow, vocab_path=DEFAULT_VOCAB_PATH, priors_path=DEFAULT_PRIORS_PATH, blend=args.prior_blend)
            logger.info("Blended %d structured entity priors (blend=%.2f)", n_priors, args.prior_blend)
        if resume_ckpt.get("py_random_state") is not None:
            random.setstate(resume_ckpt["py_random_state"])
        if resume_ckpt.get("np_random_state") is not None:
            np.random.set_state(resume_ckpt["np_random_state"])
        if resume_ckpt.get("torch_cpu_state") is not None:
            torch.set_rng_state(resume_ckpt["torch_cpu_state"].cpu())
        logger.info("Resumed from %s at update=%d env_steps=%d episodes=%d", args.resume, state.start_update, state.total_env_steps, state.episodes_completed)
    elif args.init_weights is not None:
        ckpt = load_checkpoint(args.init_weights, map_location=device)
        exact_n, expanded_n, fresh_keys = load_init_weights_compatible(
            model, ckpt.get("ema_state") or ckpt["model_state"], src_model_config=ckpt.get("model_config")
        )
        saved_popart = ckpt.get("extra", {}).get("popart_state")
        if saved_popart is not None and not use_distributional_critic:
            PopArtNormalizer.from_state_dict(saved_popart).fold_into_linear(model.value_head)
        if args.prior_blend > 0.0 and DEFAULT_PRIORS_PATH.exists():
            apply_entity_priors(model, vocab_path=DEFAULT_VOCAB_PATH, priors_path=DEFAULT_PRIORS_PATH, blend=args.prior_blend)
        state.ema = ExponentialMovingAverage(model, decay=ppo_cfg.ema_decay)
        logger.info("Warm-started from %s (exact=%d expanded=%d fresh=%d)", args.init_weights, exact_n, expanded_n, len(fresh_keys))
    elif not args.no_entity_priors and DEFAULT_PRIORS_PATH.exists():
        n_priors = apply_entity_priors(model, vocab_path=DEFAULT_VOCAB_PATH, priors_path=DEFAULT_PRIORS_PATH, blend=0.85)
        state.ema = ExponentialMovingAverage(model, decay=ppo_cfg.ema_decay)
        logger.info("Initialized %d entity embeddings with structured STS2 priors", n_priors)

    (args.run_dir / "config.json").write_text(json.dumps({
        "characters": list(characters), "ascension": args.ascension, "num_workers": args.num_workers,
        "total_updates": args.total_updates, "model_config": asdict(model_cfg), "ppo_config": asdict(ppo_cfg),
    }, indent=2), encoding="utf-8")
    return state
