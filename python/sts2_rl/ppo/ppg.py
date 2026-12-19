"""Phasic Policy Gradient (PPG) replay buffer and auxiliary value + KL distillation phase."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..action_mask import ACTION_COUNT
from ..features import FeatureBatch
from ..model import EntityTokenTransformer, hl_gauss_loss
from .batching import collate_feature_batches, length_bucketed_minibatches
from .config import ExponentialMovingAverage, PPOConfig, PopArtNormalizer, uses_symlog_distributional_value


@dataclass(frozen=True)
class PPGUpdateMetrics:
    aux_value_loss: float
    clone_kl: float
    total_loss: float
    samples_used: int
    epochs_run: int


class PpgReplayBuffer:
    """Bounded CPU ring buffer storing recent policy rollouts for PPG auxiliary phase."""

    def __init__(self, max_rollouts: int = 8) -> None:
        if max_rollouts <= 0:
            raise ValueError("max_rollouts must be positive")
        self.max_rollouts = max_rollouts
        self._chunks: list[tuple[list[FeatureBatch], list[tuple[bool, ...]], np.ndarray]] = []

    def add_rollout(self, features: list[FeatureBatch], action_masks: list[tuple[bool, ...]], returns: np.ndarray) -> None:
        self._chunks.append((list(features), list(action_masks), np.array(returns, dtype=np.float32, copy=True)))
        if len(self._chunks) > self.max_rollouts:
            self._chunks.pop(0)

    def clear(self) -> None:
        self._chunks.clear()

    def __len__(self) -> int:
        return sum(len(chunk[0]) for chunk in self._chunks)

    def all_data(self) -> tuple[list[FeatureBatch], list[tuple[bool, ...]], np.ndarray]:
        feats: list[FeatureBatch] = []
        masks: list[tuple[bool, ...]] = []
        rets: list[np.ndarray] = []
        for f, m, r in self._chunks:
            feats.extend(f)
            masks.extend(m)
            rets.append(r)
        return (feats, masks, np.concatenate(rets, axis=0)) if rets else ([], [], np.empty((0,), dtype=np.float32))


def ppg_auxiliary_update(
    model: EntityTokenTransformer,
    optimizer: torch.optim.Optimizer,
    replay: PpgReplayBuffer,
    config: PPOConfig,
    *,
    device: torch.device,
    ema: ExponentialMovingAverage | None = None,
    popart: PopArtNormalizer | None = None,
) -> PPGUpdateMetrics:
    """PPG auxiliary value regression + masked behavioral-cloning KL anchor."""
    feats, masks, returns_np = replay.all_data()
    total_samples = len(feats)
    if total_samples == 0:
        raise RuntimeError("PpgReplayBuffer is empty")

    autocast_enabled = config.use_bf16 and device.type == "cuda"
    mb_size = max(1, config.ppg_minibatch_size)
    token_counts = np.asarray([int(f.token_count) for f in feats], dtype=np.int32)

    # 1. Snapshot frozen target policy distributions pi_old(a|s).
    model.eval()
    p_old_all = torch.empty((total_samples, ACTION_COUNT), dtype=torch.float32)
    log_p_old_all = torch.empty((total_samples, ACTION_COUNT), dtype=torch.float32)
    with torch.inference_mode():
        for mb_idx in length_bucketed_minibatches(token_counts, mb_size, max_mb_tokens=config.max_mb_tokens, noise_scale=0.0):
            idx_list = mb_idx.tolist()
            batch_inputs = collate_feature_batches([feats[i] for i in idx_list], [masks[i] for i in idx_list], device=device)
            mb_amask = batch_inputs.pop("action_mask")
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=autocast_enabled):
                pv = model(**batch_inputs, action_mask=mb_amask, trim_padding=False)
            safe_logits = torch.where(mb_amask, pv.logits.float(), torch.full_like(pv.logits.float(), float("-inf")))
            log_p = F.log_softmax(safe_logits, dim=-1)
            idx_t = torch.from_numpy(mb_idx)
            p_old_all[idx_t] = torch.where(mb_amask, torch.exp(log_p), torch.zeros_like(log_p)).cpu()
            log_p_old_all[idx_t] = log_p.cpu()

    returns_all = torch.from_numpy(returns_np)
    if popart is not None and not uses_symlog_distributional_value(model):
        returns_all = popart.normalize(returns_all)
    returns_dev = returns_all.to(device=device)

    # 2. Auxiliary value regression + KL anchor with device-side accumulators.
    model.train()
    ppg_stats = torch.zeros(4, dtype=torch.float64, device=device)
    mb_count = 0

    for _epoch in range(config.ppg_epochs):
        for mb_idx in length_bucketed_minibatches(token_counts, mb_size, max_mb_tokens=config.max_mb_tokens):
            idx_list = mb_idx.tolist()
            batch_inputs = collate_feature_batches([feats[i] for i in idx_list], [masks[i] for i in idx_list], device=device)
            mb_amask = batch_inputs.pop("action_mask")
            idx_cpu = torch.from_numpy(mb_idx)
            mb_p_old = p_old_all[idx_cpu].to(device=device, non_blocking=True)
            mb_log_p_old = log_p_old_all[idx_cpu].to(device=device, non_blocking=True)
            mb_returns = returns_dev[idx_cpu.to(device=device)]

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=autocast_enabled):
                pv = model(**batch_inputs, action_mask=mb_amask, trim_padding=False)

            safe_logits = torch.where(mb_amask, pv.logits.float(), torch.full_like(pv.logits.float(), float("-inf")))
            log_p_new = F.log_softmax(safe_logits, dim=-1)
            kl_loss = torch.where(mb_amask & (mb_p_old > 0.0), mb_p_old * (mb_log_p_old - log_p_new), torch.zeros_like(mb_p_old)).sum(dim=-1).mean()
            if pv.value_logits is not None and model.config.value_bins > 1:
                aux_v_loss = hl_gauss_loss(
                    pv.value_logits, mb_returns,
                    v_min=model.config.value_min, v_max=model.config.value_max,
                    num_bins=model.config.value_bins, symlog_targets=model.config.value_symlog,
                )
            else:
                aux_v_loss = 0.5 * (pv.value.float() - mb_returns).pow(2).mean()
            loss = aux_v_loss + config.ppg_beta_clone * kl_loss

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            optimizer.step()
            if ema is not None:
                ema.update(model)

            with torch.no_grad():
                ppg_stats[0] += aux_v_loss.detach().to(torch.float64)
                ppg_stats[1] += kl_loss.detach().to(torch.float64)
                ppg_stats[2] += loss.detach().to(torch.float64)
                ppg_stats[3] += (~torch.isfinite(loss.detach())).to(torch.float64)
                mb_count += 1

    ps = ppg_stats.cpu().tolist()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if ps[3] > 0.0:
        raise RuntimeError(f"Non-finite PPG aux loss detected in {int(ps[3])} minibatch(es)")
    inv_mb = 1.0 / float(max(mb_count, 1))
    return PPGUpdateMetrics(
        aux_value_loss=float(ps[0] * inv_mb),
        clone_kl=float(ps[1] * inv_mb),
        total_loss=float(ps[2] * inv_mb),
        samples_used=total_samples,
        epochs_run=config.ppg_epochs,
    )
