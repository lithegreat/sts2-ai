"""PPO configuration, VRAM guard, PopArt, EMA, schedules, and atomic checkpoint I/O."""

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
from torch import nn

from ..model import EntityTokenTransformer
from ..observation import ScreenKind

REST_ENTROPY_HP_THRESHOLD = 0.85


def parse_screen_coeff_spec(spec: str) -> tuple[tuple[int, float], ...]:
    """Parse CLI spec like 'MAP=0.02,REWARD=0.05' into canonical (ScreenKind, float) pairs."""
    if not spec or not spec.strip():
        return ()
    out: dict[int, float] = {}
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"expected NAME=VALUE in screen spec, got {item!r}")
        name, val_s = item.split("=", 1)
        sk = ScreenKind[name.strip().upper()]
        val = float(val_s.strip())
        if val < 0.0:
            raise ValueError(f"screen coefficient for {sk.name} must be non-negative, got {val}")
        out[int(sk)] = val
    return tuple(sorted(out.items()))


def screen_lookup_table(
    pairs: Sequence[tuple[int, float]],
    *,
    default_combat: float,
    default_strategic: float,
    default_only_rew_rest: bool = False,
) -> np.ndarray:
    n_screens = max(int(s) for s in ScreenKind) + 1
    tbl = np.empty((n_screens,), dtype=np.float32)
    for sid in range(n_screens):
        if sid == int(ScreenKind.COMBAT):
            tbl[sid] = float(default_combat)
        elif default_only_rew_rest:
            tbl[sid] = float(default_strategic) if sid in (int(ScreenKind.REWARD), int(ScreenKind.REST_SITE)) else 0.0
        else:
            tbl[sid] = float(default_strategic)
    for sid, val in pairs:
        if 0 <= int(sid) < n_screens:
            tbl[int(sid)] = float(val)
    return tbl


def uses_distributional_value(model: EntityTokenTransformer) -> bool:
    """Any HL-Gauss distributional critic (linear or symlog) operates directly on its bin support without PopArt."""
    return bool(model.config.value_bins > 1)


def uses_symlog_distributional_value(model: EntityTokenTransformer) -> bool:
    return bool(model.config.value_bins > 1 and model.config.value_symlog)


@dataclass(frozen=True)
class PPOConfig:
    rollout_steps: int = 128
    gamma: float = 0.9985
    gae_gamma: float | None = None
    gae_lambda: float = 0.95
    macro_micro_gae: bool = True
    macro_gae_lambda: float = 0.99
    combat_temperature: float = 1.0
    strategic_temperature: float = 1.08
    strategic_epsilon: float = 0.01
    max_mb_tokens: int = 57344
    ppo_epochs: int = 2
    minibatch_size: int = 512
    micro_batch_size: int = 0
    learning_rate: float = 1.2e-4
    min_learning_rate: float = 2e-5
    lr_schedule: str = "cosine"
    weight_decay: float = 1e-4
    clip_eps: float = 0.2
    value_clip_eps: float = 0.2
    vf_coef: float = 0.5
    aux_coef: float = 0.1
    ent_coef: float = 0.005
    ent_coef_final: float = 0.002
    strategic_ent_mult: float = 3.0
    use_choice_uniform: bool = True
    potion_exploration_eps: float = 0.0
    ent_coef_by_screen: tuple[tuple[int, float], ...] = ()
    exploration_by_screen: tuple[tuple[int, float], ...] = ()
    uniform_kl_by_screen: tuple[tuple[int, float], ...] = ()
    confident_threshold: float = 0.92
    confident_keep_prob: float = 0.25
    kl_lr_target: float | None = None
    max_grad_norm: float = 0.5
    target_kl: float | None = 0.02
    ema_decay: float = 0.995
    use_bf16: bool = True
    max_vram_fraction: float = 0.75
    ppg_every: int = 24
    ppg_epochs: int = 2
    ppg_minibatch_size: int = 512
    ppg_beta_clone: float = 1.0
    ppg_replay_rollouts: int = 2
    episode_gated_rollout: bool = False
    max_pending_steps: int = 1280
    stitch_segments: bool = True

    @property
    def effective_gae_gamma(self) -> float:
        return self.gamma if self.gae_gamma is None else float(self.gae_gamma)

    def validate(self) -> None:
        if self.rollout_steps <= 0 or self.ppo_epochs <= 0 or self.minibatch_size <= 0:
            raise ValueError("rollout_steps, ppo_epochs, and minibatch_size must be positive")
        if self.micro_batch_size < 0:
            raise ValueError("micro_batch_size must be non-negative")
        if not 0.0 < self.gamma <= 1.0 or not 0.0 <= self.gae_lambda <= 1.0:
            raise ValueError("invalid gamma or gae_lambda")
        if self.gae_gamma is not None and not 0.0 < self.gae_gamma <= 1.0:
            raise ValueError("invalid gae_gamma")
        if self.lr_schedule not in ("cosine", "constant"):
            raise ValueError(f"unsupported lr_schedule: {self.lr_schedule!r}")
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
    device: torch.device, max_fraction: float = 0.75, *, enforce: bool = True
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
    if allocated_bytes <= budget_bytes and used_bytes > int(total_bytes * 0.92):
        torch.cuda.empty_cache()
        free_bytes, total_bytes = torch.cuda.mem_get_info(idx)
        used_bytes = total_bytes - free_bytes
        allocated_bytes = torch.cuda.memory_allocated(idx)
        reserved_bytes = torch.cuda.memory_reserved(idx)
    within_budget = (allocated_bytes <= budget_bytes) and (free_bytes >= 256 * 1024 * 1024)
    status = VRAMStatus(
        device_name=torch.cuda.get_device_name(idx),
        free_bytes=free_bytes,
        total_bytes=total_bytes,
        used_bytes=used_bytes,
        allocated_bytes=allocated_bytes,
        reserved_bytes=reserved_bytes,
        used_fraction=used_bytes / max(total_bytes, 1),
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


class PopArtNormalizer:
    """Preserving Outputs Precisely while Adaptively Rescaling Targets (van Hasselt et al., 2016)."""

    def __init__(
        self,
        *,
        mean: float = 0.0,
        std: float = 1.0,
        beta: float = 0.05,
        min_std: float = 1e-2,
        max_std: float = 1e3,
        initialized: bool = False,
    ) -> None:
        self.mean = float(mean)
        self.std = float(max(min_std, min(max_std, std)))
        self.second_moment = self.mean * self.mean + self.std * self.std
        self.beta = float(beta)
        self.min_std = float(min_std)
        self.max_std = float(max_std)
        self.initialized = bool(initialized)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.std + self.mean

    @torch.no_grad()
    def update_and_preserve(
        self,
        returns: np.ndarray | torch.Tensor,
        value_head: nn.Linear,
        *,
        extra_heads: Sequence[nn.Linear] | None = None,
    ) -> None:
        arr = returns.detach().float().cpu().numpy() if isinstance(returns, torch.Tensor) else np.asarray(returns, dtype=np.float32)
        if arr.size == 0:
            return
        old_mean, old_std = self.mean, self.std
        batch_mean = float(np.mean(arr))
        batch_sq = float(np.mean(arr * arr))
        if not self.initialized:
            new_mean, new_sq = batch_mean, batch_sq
            self.initialized = True
        else:
            b = self.beta
            new_mean = (1.0 - b) * self.mean + b * batch_mean
            new_sq = (1.0 - b) * self.second_moment + b * batch_sq

        new_var = max(new_sq - new_mean * new_mean, self.min_std * self.min_std)
        new_std = float(max(self.min_std, min(self.max_std, math.sqrt(new_var))))
        self.mean, self.second_moment, self.std = new_mean, new_sq, new_std

        scale = old_std / new_std
        bias_shift = (old_mean - new_mean) / new_std
        for head in (value_head, *(extra_heads or ())):
            if head.out_features != 1:
                continue
            head.weight.mul_(scale)
            if head.bias is not None:
                head.bias.mul_(scale).add_(bias_shift)

    @torch.no_grad()
    def fold_into_linear(self, value_head: nn.Linear) -> None:
        if value_head.out_features != 1:
            return
        value_head.weight.mul_(self.std)
        if value_head.bias is not None:
            value_head.bias.mul_(self.std).add_(self.mean)

    def state_dict(self) -> dict[str, Any]:
        return {
            "mean": self.mean, "std": self.std, "second_moment": self.second_moment,
            "beta": self.beta, "min_std": self.min_std, "max_std": self.max_std, "initialized": self.initialized,
        }

    @classmethod
    def from_state_dict(cls, data: dict[str, Any]) -> "PopArtNormalizer":
        obj = cls(
            mean=float(data.get("mean", 0.0)),
            std=float(data.get("std", 1.0)),
            beta=float(data.get("beta", 0.05)),
            min_std=float(data.get("min_std", 1e-2)),
            max_std=float(data.get("max_std", 1e3)),
            initialized=bool(data.get("initialized", True)),
        )
        if "second_moment" in data:
            obj.second_moment = float(data["second_moment"])
        return obj


class ExponentialMovingAverage:
    """EMA shadow copy of model parameters with SpireNet step warm-up for stable evaluation & acting."""

    def __init__(self, model: nn.Module, decay: float = 0.995, *, updates: int = 0) -> None:
        if not 0.0 <= decay < 1.0:
            raise ValueError("EMA decay must be in [0, 1)")
        self.decay = decay
        self.updates = max(0, int(updates))
        self.shadow: nn.Module = copy.deepcopy(model)
        self.shadow.eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)
        self._shadow_params: list[torch.Tensor] = [p.data for p in self.shadow.parameters()]

    @property
    def effective_decay(self) -> float:
        """SpireNet ema_weight warm-up: min(decay, (1 + t) / (10 + t)) so reset heads converge rapidly."""
        return min(self.decay, (1.0 + float(self.updates)) / (10.0 + float(self.updates)))

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.effective_decay
        self.updates += 1
        model_params = [p.data for p in model.parameters()]
        if self._shadow_params and hasattr(torch, "_foreach_lerp_"):
            torch._foreach_lerp_(self._shadow_params, model_params, 1.0 - d)
        else:
            for sp, mp in zip(self._shadow_params, model_params):
                sp.mul_(d).add_(mp, alpha=1.0 - d)
        for sb, mb in zip(self.shadow.buffers(), model.buffers()):
            sb.data.copy_(mb.data)
        invalidate = getattr(self.shadow, "invalidate_eval_cache", None)
        if callable(invalidate):
            invalidate()

    def state_dict(self) -> dict[str, Any]:
        return self.shadow.state_dict()

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.shadow.load_state_dict(state_dict)
        self._shadow_params = [p.data for p in self.shadow.parameters()]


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
        "torch_cuda_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "extra": extra or {},
    }
    tmp_path = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return path


def load_checkpoint(path: Path, *, map_location: torch.device | str = "cpu") -> dict[str, Any]:
    data = torch.load(path, map_location=map_location, weights_only=False)
    if not isinstance(data, dict) or "model_state" not in data:
        raise ValueError(f"invalid checkpoint format at {path}")
    return data


def cosine_schedule(initial: float, final: float, progress: float) -> float:
    p = min(max(progress, 0.0), 1.0)
    return final + 0.5 * (initial - final) * (1.0 + math.cos(math.pi * p))


def adapt_learning_rate(
    current_lr: float, approx_kl: float, target_kl: float, *, min_lr: float, max_lr: float
) -> float:
    if target_kl <= 0.0:
        return current_lr
    if approx_kl > 1.5 * target_kl:
        return max(min_lr, current_lr * 0.85)
    if approx_kl < 0.5 * target_kl:
        return min(max_lr, current_lr * 1.10)
    return min(max_lr, max(min_lr, current_lr))
