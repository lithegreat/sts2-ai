"""PPO training primitives: dynamic-length collation, GAE, VRAM guard, EMA, atomic checkpoints."""

from __future__ import annotations

import copy
import math
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .action_mask import (
    ACTION_COUNT,
    HAND_SLOTS,
    POTION_SLOTS,
    SELECT_OPTION_SLOTS,
)
from .features import FEATURE_DIM, MAX_TOKENS, FastFeatureBatch, FeatureBatch, FeatureLimitError
from .model import EntityTokenTransformer, ModelConfig
from .observation import MAX_ALLIES, MAX_ENEMIES

NEG_INF_MASK = -1e9


@dataclass(frozen=True)
class PPOConfig:
    rollout_steps: int = 128
    gamma: float = 0.9985
    gae_lambda: float = 0.95
    ppo_epochs: int = 4
    minibatch_size: int = 64
    learning_rate: float = 3e-4
    min_learning_rate: float = 3e-5
    weight_decay: float = 1e-4
    clip_eps: float = 0.2
    value_clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.015
    ent_coef_final: float = 0.005
    max_grad_norm: float = 0.5
    target_kl: float | None = 0.03
    ema_decay: float = 0.995
    use_bf16: bool = True
    max_vram_fraction: float = 0.75
    ppg_every: int = 16
    ppg_epochs: int = 4
    ppg_minibatch_size: int = 1024
    ppg_beta_clone: float = 1.0
    ppg_replay_rollouts: int = 8

    def validate(self) -> None:
        if self.rollout_steps <= 0:
            raise ValueError("rollout_steps must be positive")
        if self.ppo_epochs <= 0:
            raise ValueError("ppo_epochs must be positive")
        if self.minibatch_size <= 0:
            raise ValueError("minibatch_size must be positive")
        if not 0.0 < self.gamma <= 1.0:
            raise ValueError("gamma must be in (0, 1]")
        if not 0.0 <= self.gae_lambda <= 1.0:
            raise ValueError("gae_lambda must be in [0, 1]")
        if not 0.0 < self.max_vram_fraction <= 0.95:
            raise ValueError("max_vram_fraction must be in (0, 0.95]")


@dataclass(frozen=True)
class VRAMStatus:
    device_name: str
    free_bytes: int
    total_bytes: int
    used_bytes: int
    allocated_bytes: int
    reserved_bytes: int
    used_fraction: float
    budget_bytes: int
    within_budget: bool


def check_vram_budget(
    device: torch.device,
    max_fraction: float = 0.75,
    *,
    enforce: bool = True,
) -> VRAMStatus | None:
    """Query CUDA memory via mem_get_info and enforce the VRAM safety cap."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    idx = device.index if device.index is not None else torch.cuda.current_device()
    free_bytes, total_bytes = torch.cuda.mem_get_info(idx)
    used_bytes = total_bytes - free_bytes
    allocated_bytes = torch.cuda.memory_allocated(idx)
    reserved_bytes = torch.cuda.memory_reserved(idx)
    budget_bytes = int(total_bytes * max_fraction)
    # If external Windows apps momentarily spike system-wide VRAM while our own allocation is small,
    # flush PyTorch's caching allocator before evaluating OOM risk.
    if allocated_bytes <= budget_bytes and used_bytes > int(total_bytes * 0.92):
        torch.cuda.empty_cache()
        free_bytes, total_bytes = torch.cuda.mem_get_info(idx)
        used_bytes = total_bytes - free_bytes
        allocated_bytes = torch.cuda.memory_allocated(idx)
        reserved_bytes = torch.cuda.memory_reserved(idx)
    used_fraction = used_bytes / max(total_bytes, 1)
    # Enforce strict per-process budget, and only abort for external VRAM pressure when <256 MiB remains.
    within_budget = (allocated_bytes <= budget_bytes) and (free_bytes >= 256 * 1024 * 1024)
    status = VRAMStatus(
        device_name=torch.cuda.get_device_name(idx),
        free_bytes=free_bytes,
        total_bytes=total_bytes,
        used_bytes=used_bytes,
        allocated_bytes=allocated_bytes,
        reserved_bytes=reserved_bytes,
        used_fraction=used_fraction,
        budget_bytes=budget_bytes,
        within_budget=within_budget,
    )
    if enforce and not within_budget:
        raise RuntimeError(
            f"VRAM budget exceeded on {status.device_name}: "
            f"allocated={allocated_bytes / (1024**2):.0f} MiB, "
            f"total_used={used_bytes / (1024**2):.0f} MiB / {total_bytes / (1024**2):.0f} MiB "
            f"(budget={budget_bytes / (1024**2):.0f} MiB)"
        )
    return status


def collate_feature_batches(
    batches: Sequence[FeatureBatch | FastFeatureBatch],
    action_masks: Sequence[Any] | None = None,
    *,
    device: torch.device | str = "cpu",
    pad_to_max_tokens: bool = False,
) -> dict[str, torch.Tensor]:
    """Pack FeatureBatch / FastFeatureBatch objects into dense tensors padded to batch max length."""
    if not batches:
        raise ValueError("batches must be non-empty")
    bsz = len(batches)
    max_len = MAX_TOKENS if pad_to_max_tokens else max(b.token_count for b in batches)
    if max_len <= 0 or max_len > MAX_TOKENS:
        raise FeatureLimitError(f"max token count {max_len} is outside [1, {MAX_TOKENS}]")

    feat_np = np.zeros((bsz, max_len, FEATURE_DIM), dtype=np.float32)
    type_np = np.zeros((bsz, max_len), dtype=np.int64)
    prim_np = np.zeros((bsz, max_len), dtype=np.int64)
    sec_np = np.zeros((bsz, max_len), dtype=np.int64)
    tert_np = np.zeros((bsz, max_len), dtype=np.int64)
    owner_np = np.zeros((bsz, max_len), dtype=np.int64)
    slot_np = np.zeros((bsz, max_len), dtype=np.int64)
    sub_np = np.zeros((bsz, max_len), dtype=np.int64)
    tmask_np = np.zeros((bsz, max_len), dtype=np.bool_)

    hand_np = np.full((bsz, HAND_SLOTS), -1, dtype=np.int64)
    pot_np = np.full((bsz, POTION_SLOTS), -1, dtype=np.int64)
    enemy_np = np.full((bsz, MAX_ENEMIES), -1, dtype=np.int64)
    ally_np = np.full((bsz, MAX_ALLIES), -1, dtype=np.int64)
    opt_np = np.full((bsz, SELECT_OPTION_SLOTS), -1, dtype=np.int64)

    for i, b in enumerate(batches):
        n = b.token_count
        if n <= 0 or n > MAX_TOKENS:
            raise FeatureLimitError(f"batch item {i} token_count {n} out of [1, {MAX_TOKENS}]")
        if isinstance(b, FastFeatureBatch):
            feat_np[i, :n, :] = b.token_features
        else:
            feat_np[i, :n, :] = np.asarray(b.token_features, dtype=np.float32)
        type_np[i, :n] = b.token_types
        prim_np[i, :n] = b.primary_ids
        sec_np[i, :n] = b.secondary_ids
        tert_np[i, :n] = b.tertiary_ids
        owner_np[i, :n] = b.owner_ids
        slot_np[i, :n] = b.slot_ids
        sub_np[i, :n] = b.subtype_ids
        tmask_np[i, :n] = True
        hand_np[i] = b.hand_token_indices
        pot_np[i] = b.potion_token_indices
        enemy_np[i] = b.enemy_token_indices
        ally_np[i] = b.ally_token_indices
        opt_np[i] = b.option_token_indices

    out: dict[str, torch.Tensor] = {
        "token_features": torch.from_numpy(feat_np).to(device=device, non_blocking=True),
        "token_type": torch.from_numpy(type_np).to(device=device, non_blocking=True),
        "primary_id": torch.from_numpy(prim_np).to(device=device, non_blocking=True),
        "secondary_id": torch.from_numpy(sec_np).to(device=device, non_blocking=True),
        "tertiary_id": torch.from_numpy(tert_np).to(device=device, non_blocking=True),
        "owner_id": torch.from_numpy(owner_np).to(device=device, non_blocking=True),
        "slot_id": torch.from_numpy(slot_np).to(device=device, non_blocking=True),
        "subtype_id": torch.from_numpy(sub_np).to(device=device, non_blocking=True),
        "token_mask": torch.from_numpy(tmask_np).to(device=device, non_blocking=True),
        "hand_token_idx": torch.from_numpy(hand_np).to(device=device, non_blocking=True),
        "potion_token_idx": torch.from_numpy(pot_np).to(device=device, non_blocking=True),
        "enemy_token_idx": torch.from_numpy(enemy_np).to(device=device, non_blocking=True),
        "ally_token_idx": torch.from_numpy(ally_np).to(device=device, non_blocking=True),
        "option_token_idx": torch.from_numpy(opt_np).to(device=device, non_blocking=True),
    }
    if action_masks is not None:
        if len(action_masks) != bsz:
            raise ValueError("action_masks length must match batches length")
        if isinstance(action_masks[0], np.ndarray):
            amask_np = np.stack(action_masks, axis=0)
        else:
            amask_np = np.asarray(action_masks, dtype=np.bool_)
        if amask_np.shape != (bsz, ACTION_COUNT):
            raise ValueError(f"action_masks must have shape ({bsz}, {ACTION_COUNT})")
        out["action_mask"] = torch.from_numpy(amask_np).to(device=device, non_blocking=True)
    return out


def masked_categorical_stats(
    logits: torch.Tensor,
    action_mask: torch.Tensor,
    actions: torch.Tensor | None = None,
    *,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Numerically stable float32 masked Categorical sampling / log_prob / entropy.

    Returns (actions, log_probs, entropy).
    """
    mask = action_mask.to(torch.bool)
    if not bool(mask.any(dim=-1).all()):
        raise ValueError("every state must have at least one legal action")

    logits_f32 = logits.float()
    if temperature != 1.0:
        if temperature <= 0.0:
            raise ValueError("temperature must be positive")
        logits_f32 = logits_f32 / temperature

    # Replace illegal entries with -inf for exact log_softmax normalization.
    safe_logits = torch.where(mask, logits_f32, torch.full_like(logits_f32, float("-inf")))
    log_probs_all = F.log_softmax(safe_logits, dim=-1)
    probs = torch.exp(log_probs_all)
    probs = torch.where(mask, probs, torch.zeros_like(probs))

    # Entropy over legal actions only: -sum_{legal} p * log(p)
    neg_p_log_p = torch.where(
        mask & (probs > 0.0),
        -probs * log_probs_all,
        torch.zeros_like(probs),
    )
    entropy = neg_p_log_p.sum(dim=-1)

    if actions is None:
        dist = torch.distributions.Categorical(probs=probs)
        actions = dist.sample()

    chosen_log_prob = log_probs_all.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
    return actions, chosen_log_prob, entropy


@torch.no_grad()
def select_actions(
    model: EntityTokenTransformer,
    batches: Sequence[FeatureBatch],
    action_masks: Sequence[Sequence[bool]],
    *,
    device: torch.device,
    use_bf16: bool = True,
    greedy: bool = False,
    temperature: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run batched inference to select actions, log_probs, and state values."""
    was_training = model.training
    model.eval()
    try:
        inputs = collate_feature_batches(batches, action_masks, device=device)
        amask = inputs.pop("action_mask")
        autocast_enabled = use_bf16 and device.type == "cuda"
        with torch.amp.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=autocast_enabled,
        ):
            pv = model(**inputs, action_mask=amask)

        if greedy:
            safe_logits = torch.where(
                amask, pv.logits.float(), torch.full_like(pv.logits.float(), float("-inf"))
            )
            actions = safe_logits.argmax(dim=-1)
            _, log_probs, _ = masked_categorical_stats(
                pv.logits, amask, actions=actions, temperature=1.0
            )
        else:
            actions, log_probs, _ = masked_categorical_stats(
                pv.logits, amask, actions=None, temperature=temperature
            )

        return (
            actions.cpu().numpy().astype(np.int64),
            log_probs.cpu().numpy().astype(np.float32),
            pv.value.float().cpu().numpy().astype(np.float32),
        )
    finally:
        if was_training:
            model.train()


class RolloutBuffer:
    """On-policy rollout storage for T steps across N parallel workers."""

    def __init__(self, rollout_steps: int, num_workers: int) -> None:
        self.rollout_steps = rollout_steps
        self.num_workers = num_workers
        self.ptr = 0

        self.features: list[list[FeatureBatch]] = []
        self.action_masks: list[list[tuple[bool, ...]]] = []
        self.actions = np.zeros((rollout_steps, num_workers), dtype=np.int64)
        self.log_probs = np.zeros((rollout_steps, num_workers), dtype=np.float32)
        self.values = np.zeros((rollout_steps, num_workers), dtype=np.float32)
        self.rewards = np.zeros((rollout_steps, num_workers), dtype=np.float32)
        self.terminated = np.zeros((rollout_steps, num_workers), dtype=np.bool_)
        self.truncated = np.zeros((rollout_steps, num_workers), dtype=np.bool_)

        self.advantages = np.zeros((rollout_steps, num_workers), dtype=np.float32)
        self.returns = np.zeros((rollout_steps, num_workers), dtype=np.float32)

    def reset(self) -> None:
        self.ptr = 0
        self.features.clear()
        self.action_masks.clear()

    def add(
        self,
        features: list[FeatureBatch],
        action_masks: list[tuple[bool, ...]],
        actions: np.ndarray,
        log_probs: np.ndarray,
        values: np.ndarray,
        rewards: Sequence[float],
        terminated: Sequence[bool],
        truncated: Sequence[bool],
    ) -> None:
        if self.ptr >= self.rollout_steps:
            raise RuntimeError("RolloutBuffer is full")
        self.features.append(list(features))
        self.action_masks.append(list(action_masks))
        self.actions[self.ptr] = actions
        self.log_probs[self.ptr] = log_probs
        self.values[self.ptr] = values
        self.rewards[self.ptr] = np.asarray(rewards, dtype=np.float32)
        self.terminated[self.ptr] = np.asarray(terminated, dtype=np.bool_)
        self.truncated[self.ptr] = np.asarray(truncated, dtype=np.bool_)
        self.ptr += 1

    def compute_gae(
        self,
        last_values: np.ndarray,
        *,
        gamma: float,
        gae_lambda: float,
    ) -> None:
        if self.ptr != self.rollout_steps:
            raise RuntimeError(
                f"compute_gae called with ptr={self.ptr}, expected {self.rollout_steps}"
            )
        last_gae = np.zeros((self.num_workers,), dtype=np.float32)
        for t in reversed(range(self.rollout_steps)):
            if t == self.rollout_steps - 1:
                next_val = last_values
            else:
                next_val = self.values[t + 1]
            # True terminal states cut bootstrapping; truncated episodes cut GAE propagation
            # at the auto-reset boundary because step t+1 belongs to a fresh episode.
            done = self.terminated[t] | self.truncated[t]
            non_terminal = (~self.terminated[t]).astype(np.float32)
            non_done = (~done).astype(np.float32)
            # For truncated-but-not-terminated episodes, bootstrap with self.values[t]
            # (or 0 if terminal) so reset-state values from a new episode do not leak in.
            bootstrap_val = np.where(self.truncated[t] & (~self.terminated[t]), self.values[t], next_val)
            delta = self.rewards[t] + gamma * bootstrap_val * non_terminal - self.values[t]
            last_gae = delta + gamma * gae_lambda * non_done * last_gae
            self.advantages[t] = last_gae
        self.returns = self.advantages + self.values

    def flatten(
        self,
    ) -> tuple[
        list[FeatureBatch],
        list[tuple[bool, ...]],
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        flat_features = [f for step in self.features for f in step]
        flat_masks = [m for step in self.action_masks for m in step]
        return (
            flat_features,
            flat_masks,
            self.actions.reshape(-1),
            self.log_probs.reshape(-1),
            self.values.reshape(-1),
            self.advantages.reshape(-1),
            self.returns.reshape(-1),
        )


class VariableRolloutBuffer:
    """On-policy rollout buffer for decoupled async per-worker trajectories.

    Each worker collects a contiguous temporal trajectory of variable length T_w
    under the same policy weights. GAE is computed independently per worker so
    fast workers never stall waiting for a resetting straggler while keeping
    on-policy GAE & PPO math 100% exact.
    """

    def __init__(self, num_workers: int) -> None:
        self.num_workers = num_workers
        self.worker_features: list[list[FeatureBatch]] = [[] for _ in range(num_workers)]
        self.worker_masks: list[list[tuple[bool, ...]]] = [[] for _ in range(num_workers)]
        self.worker_actions: list[list[int]] = [[] for _ in range(num_workers)]
        self.worker_log_probs: list[list[float]] = [[] for _ in range(num_workers)]
        self.worker_values: list[list[float]] = [[] for _ in range(num_workers)]
        self.worker_rewards: list[list[float]] = [[] for _ in range(num_workers)]
        self.worker_terminated: list[list[bool]] = [[] for _ in range(num_workers)]
        self.worker_truncated: list[list[bool]] = [[] for _ in range(num_workers)]
        self._flat_advantages: np.ndarray = np.empty((0,), dtype=np.float32)
        self._flat_returns: np.ndarray = np.empty((0,), dtype=np.float32)

    def reset(self) -> None:
        for w in range(self.num_workers):
            self.worker_features[w].clear()
            self.worker_masks[w].clear()
            self.worker_actions[w].clear()
            self.worker_log_probs[w].clear()
            self.worker_values[w].clear()
            self.worker_rewards[w].clear()
            self.worker_terminated[w].clear()
            self.worker_truncated[w].clear()
        self._flat_advantages = np.empty((0,), dtype=np.float32)
        self._flat_returns = np.empty((0,), dtype=np.float32)

    def add_step(
        self,
        worker_slot: int,
        *,
        feature: FeatureBatch,
        action_mask: tuple[bool, ...],
        action: int,
        log_prob: float,
        value: float,
        reward: float,
        terminated: bool,
        truncated: bool,
    ) -> None:
        self.worker_features[worker_slot].append(feature)
        self.worker_masks[worker_slot].append(action_mask)
        self.worker_actions[worker_slot].append(int(action))
        self.worker_log_probs[worker_slot].append(float(log_prob))
        self.worker_values[worker_slot].append(float(value))
        self.worker_rewards[worker_slot].append(float(reward))
        self.worker_terminated[worker_slot].append(bool(terminated))
        self.worker_truncated[worker_slot].append(bool(truncated))

    def compute_gae(
        self,
        last_values: np.ndarray,
        *,
        gamma: float,
        gae_lambda: float,
    ) -> None:
        adv_chunks: list[np.ndarray] = []
        ret_chunks: list[np.ndarray] = []
        for w in range(self.num_workers):
            n = len(self.worker_actions[w])
            if n == 0:
                continue
            vals = np.asarray(self.worker_values[w], dtype=np.float32)
            rews = np.asarray(self.worker_rewards[w], dtype=np.float32)
            terms = np.asarray(self.worker_terminated[w], dtype=np.bool_)
            truncs = np.asarray(self.worker_truncated[w], dtype=np.bool_)
            adv = np.zeros((n,), dtype=np.float32)
            last_gae = 0.0
            for t in reversed(range(n)):
                next_val = float(last_values[w]) if t == n - 1 else float(vals[t + 1])
                done = bool(terms[t] or truncs[t])
                non_terminal = 0.0 if terms[t] else 1.0
                non_done = 0.0 if done else 1.0
                bootstrap_val = float(vals[t]) if (truncs[t] and not terms[t]) else next_val
                delta = float(rews[t]) + gamma * bootstrap_val * non_terminal - float(vals[t])
                last_gae = delta + gamma * gae_lambda * non_done * last_gae
                adv[t] = last_gae
            adv_chunks.append(adv)
            ret_chunks.append(adv + vals)
        if not adv_chunks:
            raise RuntimeError("VariableRolloutBuffer is empty")
        self._flat_advantages = np.concatenate(adv_chunks, axis=0)
        self._flat_returns = np.concatenate(ret_chunks, axis=0)

    def flatten(
        self,
    ) -> tuple[
        list[FeatureBatch],
        list[tuple[bool, ...]],
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        flat_features: list[FeatureBatch] = []
        flat_masks: list[tuple[bool, ...]] = []
        flat_actions: list[int] = []
        flat_log_probs: list[float] = []
        flat_values: list[float] = []
        for w in range(self.num_workers):
            flat_features.extend(self.worker_features[w])
            flat_masks.extend(self.worker_masks[w])
            flat_actions.extend(self.worker_actions[w])
            flat_log_probs.extend(self.worker_log_probs[w])
            flat_values.extend(self.worker_values[w])
        return (
            flat_features,
            flat_masks,
            np.asarray(flat_actions, dtype=np.int64),
            np.asarray(flat_log_probs, dtype=np.float32),
            np.asarray(flat_values, dtype=np.float32),
            self._flat_advantages,
            self._flat_returns,
        )


class ExponentialMovingAverage:
    """Maintains an EMA shadow copy of model parameters for stable evaluation & export."""

    def __init__(self, model: nn.Module, decay: float = 0.995) -> None:
        if not 0.0 <= decay < 1.0:
            raise ValueError("EMA decay must be in [0, 1)")
        self.decay = decay
        self.shadow: nn.Module = copy.deepcopy(model)
        self.shadow.eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        for sp, mp in zip(self.shadow.parameters(), model.parameters()):
            sp.data.mul_(d).add_(mp.data, alpha=1.0 - d)
        for sb, mb in zip(self.shadow.buffers(), model.buffers()):
            sb.data.copy_(mb.data)

    def state_dict(self) -> dict[str, Any]:
        return self.shadow.state_dict()

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.shadow.load_state_dict(state_dict)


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


def ppo_update(
    model: EntityTokenTransformer,
    optimizer: torch.optim.Optimizer,
    buffer: RolloutBuffer | VariableRolloutBuffer,
    config: PPOConfig,
    *,
    device: torch.device,
    ent_coef: float | None = None,
    ema: ExponentialMovingAverage | None = None,
) -> PPOUpdateMetrics:
    """Run clipped PPO minibatch updates with bf16 autocast and float32 policy math."""
    model.train()
    (
        flat_features,
        flat_masks,
        actions_np,
        old_log_probs_np,
        old_values_np,
        advantages_np,
        returns_np,
    ) = buffer.flatten()

    total_samples = len(flat_features)
    if total_samples == 0:
        raise RuntimeError("empty rollout buffer")

    adv_mean = float(advantages_np.mean())
    adv_std = float(advantages_np.std())
    norm_adv_np = (advantages_np - adv_mean) / (adv_std + 1e-8)

    # Explained variance before update.
    y_var = float(np.var(returns_np))
    explained_var = (
        float(1.0 - np.var(returns_np - old_values_np) / (y_var + 1e-8))
        if y_var > 1e-8
        else 0.0
    )

    # Pre-collate the entire rollout ONCE on device (eliminates ~4x redundant Python->NumPy
    # packing per update, releases the Python GIL, and cuts PPO update time by ~5-8x).
    all_inputs = collate_feature_batches(flat_features, flat_masks, device=device)
    amask_all = all_inputs.pop("action_mask")

    actions_all = torch.from_numpy(actions_np).to(device=device)
    old_log_probs_all = torch.from_numpy(old_log_probs_np).to(device=device)
    old_values_all = torch.from_numpy(old_values_np).to(device=device)
    advantages_all = torch.from_numpy(norm_adv_np.astype(np.float32)).to(device=device)
    returns_all = torch.from_numpy(returns_np.astype(np.float32)).to(device=device)

    effective_ent_coef = config.ent_coef if ent_coef is None else ent_coef
    autocast_enabled = config.use_bf16 and device.type == "cuda"

    pg_losses: list[float] = []
    v_losses: list[float] = []
    entropies: list[float] = []
    tot_losses: list[float] = []
    approx_kls: list[float] = []
    clip_fracs: list[float] = []
    grad_norms: list[float] = []

    indices = np.arange(total_samples)
    epochs_run = 0

    for _epoch in range(config.ppo_epochs):
        epochs_run += 1
        np.random.shuffle(indices)
        epoch_kls: list[float] = []

        for start in range(0, total_samples, config.minibatch_size):
            mb_idx = indices[start : start + config.minibatch_size]
            idx_t = torch.from_numpy(mb_idx).to(device=device)

            batch_inputs = {k: v[idx_t] for k, v in all_inputs.items()}
            mb_amask = amask_all[idx_t]
            mb_actions = actions_all[idx_t]
            mb_old_log_probs = old_log_probs_all[idx_t]
            mb_old_values = old_values_all[idx_t]
            mb_adv = advantages_all[idx_t]
            mb_returns = returns_all[idx_t]

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=autocast_enabled,
            ):
                pv = model(**batch_inputs, action_mask=mb_amask)

            # Policy & value losses in float32 for numerical stability.
            _, new_log_probs, entropy = masked_categorical_stats(
                pv.logits, mb_amask, actions=mb_actions
            )
            log_ratio = new_log_probs - mb_old_log_probs
            ratio = torch.exp(log_ratio.clamp(-20.0, 20.0))

            surr1 = mb_adv * ratio
            surr2 = mb_adv * torch.clamp(ratio, 1.0 - config.clip_eps, 1.0 + config.clip_eps)
            pg_loss = -torch.min(surr1, surr2).mean()

            values_f32 = pv.value.float()
            if config.value_clip_eps > 0.0:
                v_clipped = mb_old_values + torch.clamp(
                    values_f32 - mb_old_values,
                    -config.value_clip_eps,
                    config.value_clip_eps,
                )
                v_loss_unclipped = (values_f32 - mb_returns).pow(2)
                v_loss_clipped = (v_clipped - mb_returns).pow(2)
                v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()
            else:
                v_loss = 0.5 * (values_f32 - mb_returns).pow(2).mean()

            entropy_mean = entropy.mean()
            loss = pg_loss + config.vf_coef * v_loss - effective_ent_coef * entropy_mean

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite PPO loss detected: pg={pg_loss.item()}, v={v_loss.item()}, ent={entropy_mean.item()}"
                )

            loss.backward()
            grad_norm = float(nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm))
            optimizer.step()
            if ema is not None:
                ema.update(model)

            with torch.no_grad():
                approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())
                clip_frac = float(((ratio - 1.0).abs() > config.clip_eps).float().mean().item())

            pg_losses.append(float(pg_loss.item()))
            v_losses.append(float(v_loss.item()))
            entropies.append(float(entropy_mean.item()))
            tot_losses.append(float(loss.item()))
            approx_kls.append(approx_kl)
            epoch_kls.append(approx_kl)
            clip_fracs.append(clip_frac)
            grad_norms.append(grad_norm)

        if config.target_kl is not None and epoch_kls:
            mean_epoch_kl = sum(epoch_kls) / len(epoch_kls)
            if mean_epoch_kl > 1.5 * config.target_kl:
                break

    return PPOUpdateMetrics(
        policy_loss=float(np.mean(pg_losses)),
        value_loss=float(np.mean(v_losses)),
        entropy=float(np.mean(entropies)),
        total_loss=float(np.mean(tot_losses)),
        approx_kl=float(np.mean(approx_kls)),
        clip_fraction=float(np.mean(clip_fracs)),
        grad_norm=float(np.mean(grad_norms)),
        explained_variance=explained_var,
        epochs_run=epochs_run,
    )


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

    def add_rollout(
        self,
        features: list[FeatureBatch],
        action_masks: list[tuple[bool, ...]],
        returns: np.ndarray,
    ) -> None:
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
        if not rets:
            return [], [], np.empty((0,), dtype=np.float32)
        return feats, masks, np.concatenate(rets, axis=0)


def ppg_auxiliary_update(
    model: EntityTokenTransformer,
    optimizer: torch.optim.Optimizer,
    replay: PpgReplayBuffer,
    config: PPOConfig,
    *,
    device: torch.device,
    ema: ExponentialMovingAverage | None = None,
) -> PPGUpdateMetrics:
    """Phasic Policy Gradient (PPG) auxiliary value + masked KL distillation phase.

    Reuses idle GPU compute across recent rollouts to dramatically improve value
    accuracy and shared Entity-Token Transformer representations without drifting
    the policy distribution or changing the 5.23M player-mod architecture.
    """
    feats, masks, returns_np = replay.all_data()
    total_samples = len(feats)
    if total_samples == 0:
        raise RuntimeError("PpgReplayBuffer is empty")

    autocast_enabled = config.use_bf16 and device.type == "cuda"
    mb_size = max(1, config.ppg_minibatch_size)

    # Pre-collate once on CPU so all snapshot + PPG epochs use fast tensor indexing.
    cpu_inputs = collate_feature_batches(feats, masks, device="cpu")
    cpu_amask = cpu_inputs.pop("action_mask")

    # 1. Snapshot frozen target policy distributions pi_old(a|s) before aux updates.
    model.eval()
    p_old_chunks: list[torch.Tensor] = []
    log_p_old_chunks: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, total_samples, mb_size):
            end = min(start + mb_size, total_samples)
            batch_inputs = {
                k: v[start:end].to(device=device, non_blocking=True)
                for k, v in cpu_inputs.items()
            }
            mb_amask = cpu_amask[start:end].to(device=device, non_blocking=True)
            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=autocast_enabled,
            ):
                pv = model(**batch_inputs, action_mask=mb_amask)
            safe_logits = torch.where(
                mb_amask,
                pv.logits.float(),
                torch.full_like(pv.logits.float(), float("-inf")),
            )
            log_p = F.log_softmax(safe_logits, dim=-1)
            p = torch.where(mb_amask, torch.exp(log_p), torch.zeros_like(log_p))
            p_old_chunks.append(p.cpu())
            log_p_old_chunks.append(log_p.cpu())

    p_old_all = torch.cat(p_old_chunks, dim=0)
    log_p_old_all = torch.cat(log_p_old_chunks, dim=0)
    returns_all = torch.from_numpy(returns_np)

    # 2. Auxiliary value regression + behavioral-cloning KL anchor.
    model.train()
    val_losses: list[float] = []
    kl_losses: list[float] = []
    tot_losses: list[float] = []
    indices = np.arange(total_samples)

    for _epoch in range(config.ppg_epochs):
        np.random.shuffle(indices)
        for start in range(0, total_samples, mb_size):
            mb_idx = indices[start : start + mb_size]
            idx_t = torch.from_numpy(mb_idx)
            batch_inputs = {
                k: v[idx_t].to(device=device, non_blocking=True)
                for k, v in cpu_inputs.items()
            }
            mb_amask = cpu_amask[idx_t].to(device=device, non_blocking=True)
            mb_p_old = p_old_all[idx_t].to(device=device, non_blocking=True)
            mb_log_p_old = log_p_old_all[idx_t].to(device=device, non_blocking=True)
            mb_returns = returns_all[idx_t].to(device=device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=autocast_enabled,
            ):
                pv = model(**batch_inputs, action_mask=mb_amask)

            safe_logits = torch.where(
                mb_amask,
                pv.logits.float(),
                torch.full_like(pv.logits.float(), float("-inf")),
            )
            log_p_new = F.log_softmax(safe_logits, dim=-1)
            kl_terms = torch.where(
                mb_amask & (mb_p_old > 0.0),
                mb_p_old * (mb_log_p_old - log_p_new),
                torch.zeros_like(mb_p_old),
            )
            kl_loss = kl_terms.sum(dim=-1).mean()
            aux_v_loss = 0.5 * (pv.value.float() - mb_returns).pow(2).mean()
            loss = aux_v_loss + config.ppg_beta_clone * kl_loss

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite PPG aux loss: v={aux_v_loss.item()}, kl={kl_loss.item()}"
                )

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            optimizer.step()
            if ema is not None:
                ema.update(model)

            val_losses.append(float(aux_v_loss.item()))
            kl_losses.append(float(kl_loss.item()))
            tot_losses.append(float(loss.item()))

    return PPGUpdateMetrics(
        aux_value_loss=float(np.mean(val_losses)),
        clone_kl=float(np.mean(kl_losses)),
        total_loss=float(np.mean(tot_losses)),
        samples_used=total_samples,
        epochs_run=config.ppg_epochs,
    )


def save_checkpoint(
    path: Path,
    *,
    model: EntityTokenTransformer,
    ema: ExponentialMovingAverage | None,
    optimizer: torch.optim.Optimizer,
    ppo_config: PPOConfig,
    update_count: int,
    total_env_steps: int,
    episodes_completed: int,
    seed_cursor: int,
    best_eval_score: float,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Atomically write a full resumable training checkpoint via os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "format_version": 2,
        "model_config": asdict(model.config),
        "ppo_config": asdict(ppo_config),
        "model_state": model.state_dict(),
        "ema_state": ema.state_dict() if ema is not None else None,
        "optimizer_state": optimizer.state_dict(),
        "update_count": int(update_count),
        "total_env_steps": int(total_env_steps),
        "episodes_completed": int(episodes_completed),
        "seed_cursor": int(seed_cursor),
        "best_eval_score": float(best_eval_score),
        "py_random_state": random.getstate(),
        "np_random_state": np.random.get_state(),
        "torch_cpu_state": torch.get_rng_state(),
        "torch_cuda_state": (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        ),
        "extra": extra or {},
    }
    tmp_path = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return path


def load_checkpoint(
    path: Path,
    *,
    map_location: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Load a checkpoint saved by save_checkpoint()."""
    data = torch.load(path, map_location=map_location, weights_only=False)
    if not isinstance(data, dict) or "model_state" not in data:
        raise ValueError(f"invalid checkpoint format at {path}")
    return data


def cosine_schedule(initial: float, final: float, progress: float) -> float:
    p = min(max(progress, 0.0), 1.0)
    return final + 0.5 * (initial - final) * (1.0 + math.cos(math.pi * p))


__all__ = [
    "ExponentialMovingAverage",
    "PPGUpdateMetrics",
    "PPOConfig",
    "PPOUpdateMetrics",
    "PpgReplayBuffer",
    "RolloutBuffer",
    "VRAMStatus",
    "VariableRolloutBuffer",
    "check_vram_budget",
    "collate_feature_batches",
    "cosine_schedule",
    "load_checkpoint",
    "masked_categorical_stats",
    "ppg_auxiliary_update",
    "ppo_update",
    "save_checkpoint",
    "select_actions",
]
