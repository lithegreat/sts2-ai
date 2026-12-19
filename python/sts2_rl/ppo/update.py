"""Clipped PPO minibatch update with bf16 autocast, HL-Gauss/PopArt, aux heads, and zero-sync stats."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..features import IDX as FEAT_IDX
from ..model import EntityTokenTransformer, hl_gauss_loss
from ..observation import ScreenKind
from .batching import GpuSampleBlock, iter_prefetched_microbatches, partition_logical_minibatches
from .config import (
    ExponentialMovingAverage,
    PPOConfig,
    PopArtNormalizer,
    REST_ENTROPY_HP_THRESHOLD,
    screen_lookup_table,
    uses_distributional_value,
)
from .distributions import (
    is_elite_or_boss_combat,
    masked_behavior_and_entropy,
    masked_categorical_stats,
    uniform_cross_entropy,
)
from .rollout import EpisodeGatedRolloutBuffer, RolloutBuffer, VariableRolloutBuffer
from .train_graph import BucketedTrainStepGraph


@dataclass(frozen=True)
class PPOUpdateMetrics:
    policy_loss: float
    value_loss: float
    entropy: float
    total_loss: float
    approx_kl: float
    clip_fraction: float
    grad_norm: float
    explained_variance: float
    epochs_run: int
    aux_loss: float = 0.0
    kept_fraction: float = 1.0
    combat_entropy: float = 0.0
    strategic_entropy: float = 0.0
    reward_entropy: float = 0.0
    rest_entropy: float = 0.0
    kickstart_pi_kl: float = 0.0
    kickstart_v_loss: float = 0.0
    uniform_kl_loss: float = 0.0
    kl_lr_scale_min: float = 1.0


def _compute_value_loss(
    pv: Any,
    model: EntityTokenTransformer,
    mb_returns: torch.Tensor,
    mb_old_values: torch.Tensor,
    value_clip_eps: float,
) -> torch.Tensor:
    if pv.value_logits is not None and model.config.value_bins > 1:
        return hl_gauss_loss(
            pv.value_logits,
            mb_returns,
            v_min=model.config.value_min,
            v_max=model.config.value_max,
            num_bins=model.config.value_bins,
            symlog_targets=model.config.value_symlog,
        )
    values_f32 = pv.value.float()
    if value_clip_eps > 0.0:
        v_clipped = mb_old_values + torch.clamp(values_f32 - mb_old_values, -value_clip_eps, value_clip_eps)
        return 0.5 * torch.max((values_f32 - mb_returns).pow(2), (v_clipped - mb_returns).pow(2)).mean()
    return 0.5 * (values_f32 - mb_returns).pow(2).mean()


def _compute_aux_loss(
    pv: Any,
    idx_t: torch.Tensor,
    win_t: torch.Tensor,
    win_m: torch.Tensor,
    hp_t: torch.Tensor,
    hp_m: torch.Tensor,
    fl_t: torch.Tensor,
    fl_m: torch.Tensor,
    zero: torch.Tensor,
    *,
    win_denom: float | None = None,
    hp_denom: float | None = None,
    fl_denom: float | None = None,
) -> torch.Tensor:
    if pv.win_logit is None:
        return zero
    mb_win_m = win_m[idx_t]
    bce = F.binary_cross_entropy_with_logits(pv.win_logit.float(), win_t[idx_t], reduction="none")
    if win_denom is not None:
        aux = (bce * mb_win_m).sum() / win_denom if win_denom > 0.0 else zero
    else:
        aux = torch.where(mb_win_m.sum() > 0.0, (bce * mb_win_m).sum() / mb_win_m.sum().clamp_min(1.0), zero)
    for logit, target, mask, denom in (
        (pv.post_hp_logit, hp_t, hp_m, hp_denom),
        (pv.rem_floors_logit, fl_t, fl_m, fl_denom),
    ):
        if logit is not None:
            m = mask[idx_t]
            mse = (torch.sigmoid(logit.float()) - target[idx_t]).pow(2)
            if denom is not None:
                aux = aux + ((mse * m).sum() / denom if denom > 0.0 else zero)
            else:
                aux = aux + torch.where(m.sum() > 0.0, (mse * m).sum() / m.sum().clamp_min(1.0), zero)
    return aux


def ppo_update(
    model: EntityTokenTransformer,
    optimizer: torch.optim.Optimizer,
    buffer: RolloutBuffer | VariableRolloutBuffer | EpisodeGatedRolloutBuffer,
    config: PPOConfig,
    *,
    device: torch.device,
    ent_coef: float | None = None,
    ema: ExponentialMovingAverage | None = None,
    popart: PopArtNormalizer | None = None,
    kickstart_teacher: Any | None = None,
    spirenet_teacher: Any | None = None,
    kickstart_scale: float = 0.0,
    kickstart_phase: int = 1,
    taste_keep: np.ndarray | None = None,
    taste_add: np.ndarray | None = None,
    removal_priority_table: torch.Tensor | None = None,
    removal_coef: float = 0.0,
    train_graph: BucketedTrainStepGraph | None = None,
) -> PPOUpdateMetrics:
    """Run clipped PPO minibatch updates with bf16 autocast, length bucketing, and optional PopArt."""
    model.train()
    is_packed = hasattr(buffer, "flat_feat") and hasattr(buffer, "flat_meta") and hasattr(buffer, "lengths")
    gpu_block: GpuSampleBlock | None = None
    orig_idx_gpu: torch.Tensor | None = None
    flat_features: list[Any] = []
    flat_masks: list[Any] = []

    if is_packed:
        packed: Any = buffer
        raw_lengths = np.asarray(packed.lengths, dtype=np.int32)
        total_samples = int(len(raw_lengths))
        if total_samples == 0:
            raise RuntimeError("empty rollout buffer")
        actions_np = packed.actions
        old_log_probs_np = packed.log_probs
        old_values_np = packed.values
        advantages_np = packed.advantages
        returns_np = packed.returns
        gpu_block = GpuSampleBlock.try_build_from_packed(
            packed.flat_feat, packed.flat_meta, packed.ptrs, packed.action_masks, raw_lengths, device=device
        )
        if gpu_block is not None:
            offsets = np.empty((total_samples,), dtype=np.int64)
            offsets[0] = 0
            if total_samples > 1:
                np.cumsum(raw_lengths[:-1], out=offsets[1:])
            screen_ids_np = np.asarray(packed.flat_meta[6, offsets], dtype=np.int32)
            has_choice_np = (packed.action_masks.sum(axis=1) > 1).astype(np.float32)
            token_counts = raw_lengths
        else:
            flat_features, flat_masks, actions_np, old_log_probs_np, old_values_np, advantages_np, returns_np = buffer.flatten()
            screen_ids_np = np.asarray([int(f.subtype_ids[0]) for f in flat_features], dtype=np.int32)
            has_choice_np = np.asarray(
                [int(np.count_nonzero(m)) > 1 if isinstance(m, np.ndarray) else (sum(1 for x in m if x) > 1) for m in flat_masks],
                dtype=np.float32,
            )
            token_counts = np.asarray([int(f.token_count) for f in flat_features], dtype=np.int32)
    else:
        flat_features, flat_masks, actions_np, old_log_probs_np, old_values_np, advantages_np, returns_np = buffer.flatten()
        total_samples = len(flat_features)
        if total_samples == 0:
            raise RuntimeError("empty rollout buffer")
        screen_ids_np = np.asarray([int(f.subtype_ids[0]) for f in flat_features], dtype=np.int32)
        has_choice_np = np.asarray(
            [int(np.count_nonzero(m)) > 1 if isinstance(m, np.ndarray) else (sum(1 for x in m if x) > 1) for m in flat_masks],
            dtype=np.float32,
        )
        token_counts = np.asarray([int(f.token_count) for f in flat_features], dtype=np.int32)

    y_var = float(np.var(returns_np))
    explained_var = float(1.0 - np.var(returns_np - old_values_np) / (y_var + 1e-8)) if y_var > 1e-8 else 0.0

    active_popart = None if uses_distributional_value(model) else popart
    if active_popart is not None:
        extra_heads = [ema.shadow.value_head] if ema is not None else None  # type: ignore[union-attr]
        active_popart.update_and_preserve(returns_np, model.value_head, extra_heads=extra_heads)

    is_strategic_np = screen_ids_np != int(ScreenKind.COMBAT)
    max_probs_np = buffer.flatten_max_probs()
    win_t_np, win_m_np, hp_t_np, hp_m_np, fl_t_np, fl_m_np = buffer.flatten_aux()
    ban_ids_np, plan_ids_np = buffer.flatten_conditioning()
    t_probs_np, t_vals_np, t_valid_np = (
        buffer.flatten_teacher_targets()
        if (spirenet_teacher is not None and kickstart_scale > 0.0 and hasattr(buffer, "flatten_teacher_targets"))
        else (None, None, None)
    )

    # Unbiased state-only confidence filter: strategic screens are 100% exempt.
    # During Phase 0 pure teacher distillation, keep 100% of teacher-generated demonstrations.
    kept_fraction = 1.0
    use_conf_filter = (
        0.0 < config.confident_keep_prob < 1.0
        and max_probs_np.shape[0] == total_samples
        and not ((kickstart_teacher is not None or spirenet_teacher is not None) and kickstart_scale > 0.0 and kickstart_phase == 0)
    )
    if use_conf_filter:
        confident_combat = (~is_strategic_np) & (max_probs_np >= config.confident_threshold)
        if bool(confident_combat.any()):
            keep_mask = (~confident_combat) | (np.random.random(total_samples) < config.confident_keep_prob)
            if not bool(keep_mask.any()):
                keep_mask[0] = True
            keep_idx = np.nonzero(keep_mask)[0]
            kept_fraction = float(len(keep_idx)) / float(total_samples)
            if len(keep_idx) < total_samples:
                if gpu_block is not None:
                    orig_idx_gpu = torch.from_numpy(keep_idx.astype(np.int64)).to(device=device)
                else:
                    flat_features = [flat_features[i] for i in keep_idx]
                    flat_masks = [flat_masks[i] for i in keep_idx]
                token_counts = token_counts[keep_idx]
                has_choice_np = has_choice_np[keep_idx]
                actions_np, old_log_probs_np, old_values_np = actions_np[keep_idx], old_log_probs_np[keep_idx], old_values_np[keep_idx]
                advantages_np, returns_np = advantages_np[keep_idx], returns_np[keep_idx]
                screen_ids_np, is_strategic_np = screen_ids_np[keep_idx], is_strategic_np[keep_idx]
                win_t_np, win_m_np = win_t_np[keep_idx], win_m_np[keep_idx]
                hp_t_np, hp_m_np = hp_t_np[keep_idx], hp_m_np[keep_idx]
                fl_t_np, fl_m_np = fl_t_np[keep_idx], fl_m_np[keep_idx]
                ban_ids_np = ban_ids_np[keep_idx] if ban_ids_np is not None else None
                plan_ids_np = plan_ids_np[keep_idx] if plan_ids_np is not None else None
                taste_keep = taste_keep[keep_idx] if taste_keep is not None else None
                taste_add = taste_add[keep_idx] if taste_add is not None else None
                if t_probs_np is not None:
                    t_probs_np = t_probs_np[keep_idx]
                    t_vals_np = t_vals_np[keep_idx] if t_vals_np is not None else None
                    t_valid_np = t_valid_np[keep_idx] if t_valid_np is not None else None

    # Normalize advantages strictly over kept policy rows (has_choice > 0.5) matching SpireNet learner.py,
    # preventing dropped confident rows or single-action forced rows from biasing E[mb_adv] away from 0.
    pol_mask_np = has_choice_np > 0.5
    if int(pol_mask_np.sum()) > 1:
        pol_adv = advantages_np[pol_mask_np]
        norm_adv_np = (advantages_np - float(pol_adv.mean())) / (float(pol_adv.std()) + 1e-8)
    else:
        norm_adv_np = (advantages_np - float(advantages_np.mean())) / (float(advantages_np.std()) + 1e-8)

    if gpu_block is None:
        gpu_block = GpuSampleBlock.try_build(flat_features, flat_masks, device=device, token_counts=token_counts)

    to_dev = lambda arr: torch.from_numpy(arr).to(device=device)

    taste_keep_all = to_dev(np.asarray(taste_keep, dtype=np.float32)) if taste_keep is not None else None
    taste_add_all = to_dev(np.asarray(taste_add, dtype=np.float32)) if taste_add is not None else None
    ban_ids_all = to_dev(ban_ids_np) if ban_ids_np is not None else None
    plan_ids_all = to_dev(plan_ids_np) if plan_ids_np is not None else None
    t_probs_all = to_dev(t_probs_np) if t_probs_np is not None else None
    t_vals_all = to_dev(t_vals_np) if t_vals_np is not None else None
    t_valid_all = to_dev(t_valid_np) if t_valid_np is not None else None

    actions_all = to_dev(actions_np)
    old_log_probs_all = to_dev(old_log_probs_np)
    old_values_all = to_dev(old_values_np)
    advantages_all = to_dev(norm_adv_np.astype(np.float32))
    returns_all = to_dev(returns_np.astype(np.float32))
    win_t_all, win_m_all = to_dev(win_t_np), to_dev(win_m_np)
    hp_t_all, hp_m_all = to_dev(hp_t_np), to_dev(hp_m_np)
    fl_t_all, fl_m_all = to_dev(fl_t_np), to_dev(fl_m_np)
    is_strategic_all = to_dev(is_strategic_np)

    ent_tbl_np = screen_lookup_table(config.ent_coef_by_screen, default_combat=1.0, default_strategic=float(config.strategic_ent_mult))
    clamped_screens = np.clip(screen_ids_np, 0, len(ent_tbl_np) - 1)
    ent_weights_all = to_dev(ent_tbl_np[clamped_screens].astype(np.float32))

    ukl_weights_all: torch.Tensor | None = None
    if config.uniform_kl_by_screen:
        ukl_tbl_np = screen_lookup_table(config.uniform_kl_by_screen, default_combat=0.0, default_strategic=0.0)
        ukl_weights_all = to_dev(ukl_tbl_np[clamped_screens].astype(np.float32))

    behavior_temps_all = (
        to_dev(np.where(is_strategic_np, float(config.strategic_temperature), float(config.combat_temperature)).astype(np.float32))
        if (config.combat_temperature != 1.0 or config.strategic_temperature != 1.0)
        else None
    )
    eps_tbl_np = screen_lookup_table(
        config.exploration_by_screen, default_combat=0.0, default_strategic=float(config.strategic_epsilon), default_only_rew_rest=True
    )
    behavior_eps_all = (
        to_dev(eps_tbl_np[clamped_screens].astype(np.float32))
        if (config.strategic_epsilon > 0.0 or bool(config.exploration_by_screen))
        else None
    )

    target_returns_all = active_popart.normalize(returns_all) if active_popart is not None else returns_all
    target_old_values_all = active_popart.normalize(old_values_all) if active_popart is not None else old_values_all

    effective_ent_coef = config.ent_coef if ent_coef is None else ent_coef
    autocast_enabled = config.use_bf16 and device.type == "cuda"
    zero_f32 = torch.zeros((), dtype=torch.float32, device=device)

    use_train_graph = (
        train_graph is not None
        and train_graph.can_run(
            int(config.micro_batch_size if config.micro_batch_size > 0 else config.minibatch_size),
            has_conditioning=(ban_ids_all is not None or plan_ids_all is not None),
            has_kickstart=((kickstart_teacher is not None or spirenet_teacher is not None) and kickstart_scale > 0.0),
            has_taste=(taste_keep_all is not None and taste_add_all is not None),
            has_removal=(removal_priority_table is not None and removal_coef > 0.0),
            has_potion_eps=(config.potion_exploration_eps > 0.0),
        )
    )
    if use_train_graph and train_graph is not None:
        train_graph.ensure_persistent_grads()
        stats_acc = train_graph.stats_acc
        stats_acc.zero_()
    else:
        stats_acc = torch.zeros(20, dtype=torch.float64, device=device)
    mb_total_count = 0
    epochs_run = 0
    base_lrs = [float(g["lr"]) for g in optimizer.param_groups]
    kl_lr_scale_min = 1.0
    use_intra_kl_brake = (
        config.kl_lr_target is not None
        and config.kl_lr_target > 0.0
        and not ((kickstart_teacher is not None or spirenet_teacher is not None) and kickstart_scale > 0.0 and kickstart_phase == 0)
    )

    try:
      for _epoch in range(config.ppo_epochs):
        epochs_run += 1
        if use_train_graph and train_graph is not None:
            epoch_kl_acc = train_graph.epoch_kl_acc
            epoch_kl_acc.zero_()
        else:
            epoch_kl_acc = torch.zeros((), dtype=torch.float64, device=device)
        epoch_mb_count = 0

        logical_mbs = partition_logical_minibatches(
            token_counts,
            config.minibatch_size,
            micro_batch_size=config.micro_batch_size,
            max_mb_tokens=config.max_mb_tokens,
        )
        flat_micros: list[np.ndarray] = []
        micro_meta: list[tuple[bool, bool, float, float, float, float, float]] = []
        for micros in logical_mbs:
            mb_all = np.concatenate(micros) if len(micros) > 1 else micros[0]
            mb_n = float(len(mb_all))
            mb_pol = float(max(1.0, has_choice_np[mb_all].sum()))
            mb_win_d = float(win_m_np[mb_all].sum())
            mb_hp_d = float(hp_m_np[mb_all].sum())
            mb_fl_d = float(fl_m_np[mb_all].sum())
            k_count = len(micros)
            for mi, idx_np in enumerate(micros):
                flat_micros.append(idx_np)
                micro_meta.append((mi == 0, mi == k_count - 1, mb_n, mb_pol, mb_win_d, mb_hp_d, mb_fl_d))

        if gpu_block is not None:
            def _iter_gpu_micros():
                for mb_idx in flat_micros:
                    idx_t_loc = torch.from_numpy(mb_idx).to(device=device, non_blocking=True)
                    gather_idx = orig_idx_gpu[idx_t_loc] if orig_idx_gpu is not None else idx_t_loc
                    yield mb_idx, idx_t_loc, gpu_block.gather(gather_idx, int(token_counts[mb_idx[0]]))
            micro_iter = _iter_gpu_micros()
        else:
            micro_iter = (
                (mb_idx, torch.from_numpy(mb_idx).to(device=device, non_blocking=True), batch_inputs)
                for mb_idx, batch_inputs in iter_prefetched_microbatches(flat_micros, flat_features, flat_masks, device=device, prefetch=False)
            )

        if use_train_graph and train_graph is not None:
            mb_kl_acc = train_graph.mb_kl_acc
            mb_kl_acc.zero_()
        else:
            mb_kl_acc = torch.zeros((), dtype=torch.float64, device=device)
        early_stopped = False
        for step_i, (mb_idx, idx_t, batch_inputs) in enumerate(micro_iter):
            is_first, is_last, mb_n, mb_pol, mb_win_d, mb_hp_d, mb_fl_d = micro_meta[step_i]
            mb_amask = batch_inputs.pop("action_mask")

            if is_first:
                if use_train_graph and train_graph is not None:
                    train_graph.zero_grads_in_place()
                else:
                    optimizer.zero_grad(set_to_none=True)
                mb_kl_acc.zero_()

            if use_train_graph and train_graph is not None and len(mb_idx) <= train_graph._B_BUCKETS[-1]:
                train_graph.run_microbatch(
                    batch_inputs=batch_inputs,
                    amask=mb_amask,
                    actions=actions_all[idx_t],
                    old_log_probs=old_log_probs_all[idx_t],
                    old_values=target_old_values_all[idx_t],
                    advantages=advantages_all[idx_t],
                    returns=target_returns_all[idx_t],
                    ent_weights=ent_weights_all[idx_t],
                    ukl_weights=ukl_weights_all[idx_t] if ukl_weights_all is not None else None,
                    win_t=win_t_all[idx_t],
                    win_m=win_m_all[idx_t],
                    hp_t=hp_t_all[idx_t],
                    hp_m=hp_m_all[idx_t],
                    fl_t=fl_t_all[idx_t],
                    fl_m=fl_m_all[idx_t],
                    beh_temp=behavior_temps_all[idx_t] if behavior_temps_all is not None else None,
                    beh_eps=behavior_eps_all[idx_t] if behavior_eps_all is not None else None,
                    mb_pol=mb_pol,
                    mb_n=mb_n,
                    mb_win_d=mb_win_d,
                    mb_hp_d=mb_hp_d,
                    mb_fl_d=mb_fl_d,
                    eff_ent_coef=float(effective_ent_coef),
                )
            else:
                mb_actions = actions_all[idx_t]
                mb_adv = advantages_all[idx_t]
                micro_weight = float(len(mb_idx)) / mb_n

                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=autocast_enabled):
                    pv = model(
                        **batch_inputs, action_mask=mb_amask,
                        banned_card_ids=ban_ids_all[idx_t] if ban_ids_all is not None else None,
                        plan_id=plan_ids_all[idx_t] if plan_ids_all is not None else None,
                        trim_padding=False,
                    )

                mb_pot_eps: torch.Tensor | None = None
                if config.potion_exploration_eps > 0.0:
                    is_eb = is_elite_or_boss_combat(
                        batch_inputs["token_type"], batch_inputs["subtype_id"], batch_inputs["token_features"], batch_inputs["token_mask"]
                    )
                    mb_pot_eps = torch.where(
                        is_eb,
                        torch.full((mb_amask.shape[0],), float(config.potion_exploration_eps), device=device),
                        torch.zeros((mb_amask.shape[0],), device=device),
                    )

                if behavior_temps_all is not None or behavior_eps_all is not None or mb_pot_eps is not None:
                    new_log_probs, entropy = masked_behavior_and_entropy(
                        pv.logits, mb_amask, mb_actions,
                        temperature=behavior_temps_all[idx_t] if behavior_temps_all is not None else None,
                        epsilon=behavior_eps_all[idx_t] if behavior_eps_all is not None else None,
                        potion_epsilon=mb_pot_eps, choice_uniform=config.use_choice_uniform,
                    )
                else:
                    _, new_log_probs, entropy = masked_categorical_stats(pv.logits, mb_amask, actions=mb_actions, validate=False)

                if taste_keep_all is not None and taste_add_all is not None:
                    from ..taste import taste_log_prob
                    new_log_probs = taste_log_prob(new_log_probs, taste_keep_all[idx_t], taste_add_all[idx_t])

                has_choice_f = (mb_amask.sum(dim=-1) > 1).float()
                log_ratio = new_log_probs - old_log_probs_all[idx_t]
                ratio = torch.exp(log_ratio.clamp(-20.0, 20.0))
                pg_per = -torch.min(mb_adv * ratio, mb_adv * torch.clamp(ratio, 1.0 - config.clip_eps, 1.0 + config.clip_eps))
                pg_loss = (pg_per * has_choice_f).sum() / mb_pol
                v_loss = _compute_value_loss(pv, model, target_returns_all[idx_t], target_old_values_all[idx_t], config.value_clip_eps) * micro_weight
                aux_loss = (
                    _compute_aux_loss(
                        pv, idx_t, win_t_all, win_m_all, hp_t_all, hp_m_all, fl_t_all, fl_m_all, zero_f32,
                        win_denom=mb_win_d, hp_denom=mb_hp_d, fl_denom=mb_fl_d,
                    )
                    if config.aux_coef > 0.0 else zero_f32
                )
                weighted_entropy = (entropy * ent_weights_all[idx_t] * has_choice_f).sum() / mb_pol
                ukl_loss = (
                    (uniform_cross_entropy(pv.logits, mb_amask, choice_uniform=config.use_choice_uniform) * ukl_weights_all[idx_t]).sum() / mb_pol
                    if ukl_weights_all is not None else zero_f32
                )

                kick_pi_val: float | torch.Tensor = 0.0
                kick_v_val: float | torch.Tensor = 0.0
                if spirenet_teacher is not None and t_probs_all is not None and t_vals_all is not None and t_valid_all is not None and kickstart_scale > 0.0:
                    kick_loss, kick_pi_val, kick_v_val = spirenet_teacher.distillation_loss_from_targets(
                        pv,
                        mb_amask,
                        t_probs_all[idx_t],
                        t_vals_all[idx_t],
                        t_valid_all[idx_t],
                        is_strategic=is_strategic_all[idx_t],
                        scale=kickstart_scale,
                        student_cfg=model.config,
                    )
                    kick_loss = kick_loss * micro_weight
                    kick_pi_val = kick_pi_val * micro_weight
                    kick_v_val = kick_v_val * micro_weight
                    if kickstart_phase == 0:
                        loss = kick_loss + config.aux_coef * aux_loss
                    else:
                        loss = pg_loss + config.vf_coef * v_loss + config.aux_coef * aux_loss - effective_ent_coef * weighted_entropy + ukl_loss + kick_loss
                elif kickstart_teacher is not None and kickstart_scale > 0.0:
                    kick_loss, kick_pi_val, kick_v_val = kickstart_teacher.distillation_loss(
                        pv, batch_inputs, mb_amask, is_strategic=is_strategic_all[idx_t],
                        scale=kickstart_scale, student_cfg=model.config, return_tensors=True,
                    )
                    kick_loss = kick_loss * micro_weight
                    kick_pi_val = kick_pi_val * micro_weight
                    kick_v_val = kick_v_val * micro_weight
                    if kickstart_phase == 0:
                        loss = kick_loss + config.vf_coef * v_loss + config.aux_coef * aux_loss
                    else:
                        loss = pg_loss + config.vf_coef * v_loss + config.aux_coef * aux_loss - effective_ent_coef * weighted_entropy + ukl_loss + kick_loss
                else:
                    loss = pg_loss + config.vf_coef * v_loss + config.aux_coef * aux_loss - effective_ent_coef * weighted_entropy + ukl_loss

                if removal_priority_table is not None and removal_coef > 0.0:
                    from ..removal_rules import removal_teach_loss
                    rem_loss, _, _ = removal_teach_loss(pv.logits, mb_amask, batch_inputs, removal_priority_table, coef=removal_coef)
                    loss = loss + rem_loss * micro_weight

                loss.backward()

                with torch.no_grad():
                    approx_kl_t = (((ratio - 1.0) - log_ratio) * has_choice_f).sum() / mb_pol
                    clip_frac_t = (((ratio - 1.0).abs() > config.clip_eps).float() * has_choice_f).sum() / mb_pol
                    has_choice = mb_amask.sum(dim=-1) > 1
                    mb_screens = batch_inputs["subtype_id"][:, 0]
                    is_c = ((mb_screens == int(ScreenKind.COMBAT)) & has_choice).to(torch.float64)
                    is_s = ((mb_screens != int(ScreenKind.COMBAT)) & has_choice).to(torch.float64)
                    is_rew = ((mb_screens == int(ScreenKind.REWARD)) & has_choice).to(torch.float64)
                    is_rest = (
                        (mb_screens == int(ScreenKind.REST_SITE))
                        & has_choice
                        & (batch_inputs["token_features"][:, 0, FEAT_IDX["hp_ratio"]] < REST_ENTROPY_HP_THRESHOLD)
                    ).to(torch.float64)
                    ent64 = entropy.detach().to(torch.float64)

                    stats_acc[0] += pg_loss.detach().to(torch.float64)
                    stats_acc[1] += v_loss.detach().to(torch.float64)
                    stats_acc[2] += aux_loss.detach().to(torch.float64)
                    stats_acc[3] += (entropy.detach() * has_choice_f).sum().to(torch.float64) / mb_pol
                    stats_acc[4] += loss.detach().to(torch.float64)
                    stats_acc[5] += approx_kl_t.to(torch.float64)
                    stats_acc[6] += clip_frac_t.to(torch.float64)
                    stats_acc[8] += (ent64 * is_c).sum()
                    stats_acc[9] += is_c.sum()
                    stats_acc[10] += (ent64 * is_s).sum()
                    stats_acc[11] += is_s.sum()
                    stats_acc[12] += (ent64 * is_rew).sum()
                    stats_acc[13] += is_rew.sum()
                    stats_acc[14] += (ent64 * is_rest).sum()
                    stats_acc[15] += is_rest.sum()
                    stats_acc[16] += kick_pi_val
                    stats_acc[17] += kick_v_val
                    stats_acc[18] += (~torch.isfinite(loss.detach())).to(torch.float64)
                    stats_acc[19] += ukl_loss.detach().to(torch.float64)
                    epoch_kl_acc += approx_kl_t.to(torch.float64)
                    mb_kl_acc += approx_kl_t.to(torch.float64)

            if is_last:
                mb_kl_val: float | None = None
                if use_intra_kl_brake or config.target_kl is not None:
                    mb_kl_val = float(mb_kl_acc.item())
                # SpireNet intra-iteration KL brake: damp Adam LR within this update if minibatch KL > target,
                # retaining the lowest scale through the rest of the iteration and restoring base LR next update.
                if use_intra_kl_brake and config.kl_lr_target is not None and mb_kl_val is not None:
                    if np.isfinite(mb_kl_val) and mb_kl_val > config.kl_lr_target:
                        scale = min(kl_lr_scale_min, float(config.kl_lr_target) / mb_kl_val)
                        if scale < kl_lr_scale_min:
                            kl_lr_scale_min = max(0.05, scale)
                            for g, blr in zip(optimizer.param_groups, base_lrs):
                                g["lr"] = max(config.min_learning_rate, blr * kl_lr_scale_min)
                grad_norm_t = nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
                optimizer.step()
                if ema is not None:
                    ema.update(model)
                with torch.no_grad():
                    stats_acc[7] += grad_norm_t.detach().to(torch.float64)
                epoch_mb_count += 1
                mb_total_count += 1
                # SpireNet per-minibatch hard KL early stop (active even when ppo_epochs == 1; skipped in Phase 0 BC).
                if (
                    config.target_kl is not None
                    and mb_kl_val is not None
                    and np.isfinite(mb_kl_val)
                    and not ((kickstart_teacher is not None or spirenet_teacher is not None) and kickstart_scale > 0.0 and kickstart_phase == 0)
                ):
                    if mb_kl_val > config.target_kl:
                        early_stopped = True
                        break

        if early_stopped:
            break
        if config.target_kl is not None and epoch_mb_count > 0:
            if float(epoch_kl_acc.item()) / float(epoch_mb_count) > 1.5 * config.target_kl:
                break
    finally:
        for g, blr in zip(optimizer.param_groups, base_lrs):
            g["lr"] = blr

    s = stats_acc.cpu().tolist()
    if s[18] > 0.0:
        raise RuntimeError(f"Non-finite PPO loss detected in {int(s[18])} minibatch(es)")
    inv_mb = 1.0 / float(max(mb_total_count, 1))
    return PPOUpdateMetrics(
        policy_loss=float(s[0] * inv_mb),
        value_loss=float(s[1] * inv_mb),
        entropy=float(s[3] * inv_mb),
        total_loss=float(s[4] * inv_mb),
        approx_kl=float(s[5] * inv_mb),
        clip_fraction=float(s[6] * inv_mb),
        grad_norm=float(s[7] * inv_mb),
        explained_variance=explained_var,
        epochs_run=epochs_run,
        aux_loss=float(s[2] * inv_mb),
        kept_fraction=kept_fraction,
        combat_entropy=float(s[8] / s[9]) if s[9] > 0.0 else 0.0,
        strategic_entropy=float(s[10] / s[11]) if s[11] > 0.0 else 0.0,
        reward_entropy=float(s[12] / s[13]) if s[13] > 0.0 else 0.0,
        rest_entropy=float(s[14] / s[15]) if s[15] > 0.0 else 0.0,
        kickstart_pi_kl=float(s[16] * inv_mb),
        kickstart_v_loss=float(s[17] * inv_mb),
        uniform_kl_loss=float(s[19] * inv_mb),
        kl_lr_scale_min=kl_lr_scale_min,
    )
