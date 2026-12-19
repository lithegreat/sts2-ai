"""Fair-play Combat-Only Expert Iteration (ExIt) search teacher & learner distillation.

Follows SpireNet's verified findings:
- Only combat decisions (``ScreenKind.COMBAT``) are evaluated (non-combat search yields no
  measurable gain and risks unrevealed pre-generated room boundaries).
- Emits Boltzmann target distributions over legal actions only when search beats the network's
  greedy choice by at least ``min_margin``.
- Learner applies an age-weighted gated cross-entropy loss that stops pushing once the student
  policy already agrees with search's best action.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .action_mask import ACTION_COUNT
from .features import FeatureBatch
from .observation import ScreenKind


@dataclass(frozen=True)
class ExitConfig:
    coef: float = 0.04
    soft_beta: float = 4.0
    min_margin: float = 0.05
    max_age_updates: int = 2000
    shard_dir: Path | None = None

    def validate(self) -> None:
        if self.coef < 0.0:
            raise ValueError("exit.coef must be non-negative")
        if self.soft_beta <= 0.0:
            raise ValueError("exit.soft_beta must be positive")
        if self.min_margin < 0.0:
            raise ValueError("exit.min_margin must be non-negative")
        if self.max_age_updates <= 0:
            raise ValueError("exit.max_age_updates must be positive")


@dataclass(frozen=True)
class ExitLabel:
    screen_kind: int
    legal_actions: tuple[int, ...]
    action_scores: tuple[float, ...]
    best_action: int
    policy_action: int
    margin: float
    created_update: int

    def boltzmann_target(self, beta: float = 4.0) -> np.ndarray:
        target = np.zeros((ACTION_COUNT,), dtype=np.float32)
        if not self.legal_actions:
            return target
        scores = np.asarray(self.action_scores, dtype=np.float64) * float(beta)
        scores -= float(np.max(scores))
        exps = np.exp(scores)
        probs = exps / float(np.sum(exps))
        for aid, p in zip(self.legal_actions, probs):
            if 0 <= aid < ACTION_COUNT:
                target[aid] = float(p)
        return target


def build_combat_exit_label(
    *,
    screen_kind: int,
    candidate_scores: dict[int, float],
    policy_action: int,
    min_margin: float = 0.05,
    created_update: int = 0,
) -> ExitLabel | None:
    """Create an ExIt label strictly on COMBAT screens when search beats policy by >= min_margin."""
    if int(screen_kind) != int(ScreenKind.COMBAT) or len(candidate_scores) < 2:
        return None
    if policy_action not in candidate_scores:
        return None
    best_action = max(candidate_scores, key=lambda a: candidate_scores[a])
    margin = float(candidate_scores[best_action] - candidate_scores[policy_action])
    if best_action == policy_action or margin < min_margin:
        return None
    ordered = sorted(candidate_scores.items())
    return ExitLabel(
        screen_kind=int(ScreenKind.COMBAT),
        legal_actions=tuple(int(a) for a, _ in ordered),
        action_scores=tuple(float(s) for _, s in ordered),
        best_action=int(best_action),
        policy_action=int(policy_action),
        margin=margin,
        created_update=int(created_update),
    )


def write_exit_shard(labels: Sequence[ExitLabel], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for lbl in labels:
            fh.write(
                json.dumps(
                    {
                        "screen_kind": lbl.screen_kind,
                        "legal_actions": list(lbl.legal_actions),
                        "action_scores": list(lbl.action_scores),
                        "best_action": lbl.best_action,
                        "policy_action": lbl.policy_action,
                        "margin": lbl.margin,
                        "created_update": lbl.created_update,
                    }
                )
                + "\n"
            )
    return path


def read_exit_shard(path: Path) -> list[ExitLabel]:
    if not path.exists():
        return []
    out: list[ExitLabel] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        raw = json.loads(line)
        out.append(
            ExitLabel(
                screen_kind=int(raw["screen_kind"]),
                legal_actions=tuple(int(a) for a in raw["legal_actions"]),
                action_scores=tuple(float(s) for s in raw["action_scores"]),
                best_action=int(raw["best_action"]),
                policy_action=int(raw["policy_action"]),
                margin=float(raw["margin"]),
                created_update=int(raw.get("created_update", 0)),
            )
        )
    return out


def age_weight(created_update: int, current_update: int, max_age_updates: int) -> float:
    age = max(0, int(current_update) - int(created_update))
    if age >= max_age_updates:
        return 0.0
    return 1.0 - (age / float(max_age_updates))


def exit_distillation_loss(
    logits: torch.Tensor,
    action_mask: torch.Tensor,
    target_probs: torch.Tensor,
    sample_weights: torch.Tensor,
    *,
    coef: float = 0.04,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gated Boltzmann ExIt cross-entropy (stops pushing once student argmax == search argmax)."""
    zero = logits.new_zeros(())
    if coef <= 0.0:
        return zero, zero
    mask = action_mask.to(torch.bool)
    safe_logits = torch.where(mask, logits.float(), torch.full_like(logits.float(), -1e9))
    log_p = F.log_softmax(safe_logits, dim=-1)

    search_best = target_probs.argmax(dim=-1)
    student_best = safe_logits.argmax(dim=-1)
    disagree = (student_best != search_best).float()
    eff_w = sample_weights.float().clamp_min(0.0) * disagree

    ce = -(target_probs.float() * torch.where(mask, log_p, torch.zeros_like(log_p))).sum(dim=-1)
    w_sum = eff_w.sum()
    loss = torch.where(w_sum > 0.0, (ce * eff_w).sum() / w_sum.clamp_min(1.0), zero)
    return float(coef) * loss, w_sum


__all__ = [
    "ExitConfig",
    "ExitLabel",
    "age_weight",
    "build_combat_exit_label",
    "exit_distillation_loss",
    "read_exit_shard",
    "write_exit_shard",
]
