"""Card removal guidance: teach -> free fading auxiliary cross-entropy (SpireNet rules.py style).

Modes:
- ``off``: disabled (zero loss, no restriction).
- ``teach``: full auxiliary cross-entropy ``T_REMOVAL = -log P(best_removal_option)`` on
  out-of-combat single-card removal prompts so the policy rapidly learns sound removal priors.
- ``free``: full policy freedom while ``coef`` fades linearly to ``floor_scale * coef`` over
  ``fade_updates`` updates, letting RL surpass the static heuristic.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .action_mask import SELECT_OPTION_SLOTS, SELECT_OPTION_START
from .entity_priors import DEFAULT_PRIORS_PATH, DEFAULT_VOCAB_PATH
from .features import IDX as FEAT_IDX, VOCAB_CAPACITY
from .observation import OptionKind, ScreenKind


@dataclass(frozen=True)
class RemovalRuleConfig:
    mode: str = "off"  # "off" | "teach" | "free"
    coef: float = 0.05
    fade_updates: int = 1000
    floor_scale: float = 0.1
    ratings_file: Path | None = None

    def validate(self) -> None:
        if self.mode not in ("off", "teach", "free"):
            raise ValueError(f"removal mode must be off|teach|free, got {self.mode!r}")
        if self.coef < 0.0:
            raise ValueError("removal coef must be non-negative")
        if self.fade_updates <= 0:
            raise ValueError("removal fade_updates must be positive")
        if not 0.0 <= self.floor_scale <= 1.0:
            raise ValueError("removal floor_scale must be in [0, 1]")

    def current_coef(self, free_updates: int = 0) -> float:
        if self.mode == "off" or self.coef <= 0.0:
            return 0.0
        if self.mode == "teach":
            return float(self.coef)
        frac = min(1.0, max(0, int(free_updates)) / float(self.fade_updates))
        return float(self.coef) * (1.0 - (1.0 - float(self.floor_scale)) * frac)


def build_removal_priority_table(
    *,
    vocab_path: Path = DEFAULT_VOCAB_PATH,
    priors_path: Path = DEFAULT_PRIORS_PATH,
    ratings_file: Path | None = None,
    vocab_capacity: int = VOCAB_CAPACITY,
) -> np.ndarray:
    """Return [vocab_capacity] float32 removal desirability score (higher = prefer to remove).

    Built strictly from static public card properties (Curses > Status > Basic Strikes > Basic Defends).
    """
    table = np.zeros((vocab_capacity,), dtype=np.float32)
    if not vocab_path.exists():
        return table
    raw_v = json.loads(vocab_path.read_text(encoding="utf-8"))
    entries = raw_v.get("entries", [])
    key_to_id = (
        {str(k): i for i, k in enumerate(entries)}
        if isinstance(entries, list)
        else {str(k): int(v) for k, v in entries.items()}
    )

    if priors_path.exists():
        priors = json.loads(priors_path.read_text(encoding="utf-8")).get("entries", {})
        for key, info in priors.items():
            if not key.startswith("CARD."):
                continue
            vid = key_to_id.get(key, 0)
            if vid <= 1 or vid >= vocab_capacity:
                continue
            ctype = info.get("card_type", "")
            rarity = info.get("rarity", "")
            if ctype == "Curse" or rarity == "Curse":
                score = 100.0
            elif ctype == "Status" or rarity == "Status":
                score = 80.0
            elif rarity == "Basic":
                if "STRIKE" in key:
                    score = 60.0
                elif "DEFEND" in key:
                    score = 50.0
                else:
                    score = 15.0
            elif rarity == "Common":
                score = 10.0
            elif rarity == "Uncommon":
                score = 4.0
            else:
                score = 1.0
            table[vid] = score

    if ratings_file is not None and ratings_file.exists():
        custom = json.loads(ratings_file.read_text(encoding="utf-8"))
        items = custom.get("ratings", custom) if isinstance(custom, dict) else {}
        for k, v in items.items():
            key = k if str(k).startswith("CARD.") else f"CARD.{str(k).upper()}"
            vid = key_to_id.get(key, 0)
            if 1 < vid < vocab_capacity:
                table[vid] = float(v)

    return table


def removal_teach_loss(
    logits: torch.Tensor,
    action_mask: torch.Tensor,
    batch_inputs: dict[str, torch.Tensor],
    priority_table: torch.Tensor,
    *,
    coef: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute (scaled_loss, covered_count, agree_count) on single-card removal CARD_SELECT prompts.

    Fully vectorized, static-shape, zero ``.item()`` syncs.
    """
    zero = logits.new_zeros(())
    if coef <= 0.0:
        return zero, zero, zero

    mask = action_mask.to(torch.bool)
    screen_ids = batch_inputs["subtype_id"][:, 0]
    feats = batch_inputs["token_features"]
    sel_min = torch.round(feats[:, 0, FEAT_IDX["select_min_scaled"]] * 10.0)
    sel_max = torch.round(feats[:, 0, FEAT_IDX["select_max_scaled"]] * 10.0)
    # Identify single-card selection prompts on CARD_SELECT screen (e.g., Shop/Event removal).
    is_single_select = (screen_ids == int(ScreenKind.CARD_SELECT)) & (sel_min == 1.0) & (sel_max == 1.0)

    opt_tok_idx = batch_inputs["option_token_idx"]  # [B, 64]
    seq_len = batch_inputs["primary_id"].shape[1]
    opt_valid = (opt_tok_idx >= 0) & (opt_tok_idx < seq_len)
    safe_opt = opt_tok_idx.clamp(0, seq_len - 1)
    opt_prim = torch.gather(batch_inputs["primary_id"], 1, safe_opt).long()
    opt_sub = torch.gather(batch_inputs["subtype_id"], 1, safe_opt)
    opt_upg = torch.gather(feats[:, :, FEAT_IDX["upgrade_or_count_scaled"]], 1, safe_opt)

    opt_mask = mask[:, SELECT_OPTION_START : SELECT_OPTION_START + SELECT_OPTION_SLOTS]
    is_card_choice = opt_valid & opt_mask & (opt_sub == int(OptionKind.CARD_SELECT_CHOICE)) & (opt_prim > 1)
    has_multi_choices = is_card_choice.sum(dim=1) >= 2
    active_row = is_single_select & has_multi_choices

    # Priority score: unupgraded cards slightly preferred for removal over upgraded copies of same card.
    base_pri = priority_table[opt_prim.clamp(0, priority_table.shape[0] - 1)] - opt_upg * 5.0
    masked_pri = torch.where(is_card_choice, base_pri, torch.full_like(base_pri, -1e9))
    best_opt_slot = masked_pri.argmax(dim=1)  # [B]
    best_pri = masked_pri.gather(1, best_opt_slot.unsqueeze(-1)).squeeze(-1)
    # Only supervise when a clear removal candidate (Curse / Status / Basic Strike / Basic Defend) exists.
    covered = active_row & (best_pri >= 40.0)

    best_action = SELECT_OPTION_START + best_opt_slot
    safe_logits = torch.where(mask, logits.float(), torch.full_like(logits.float(), -1e9))
    log_p = F.log_softmax(safe_logits, dim=-1)
    nll = -log_p.gather(1, best_action.unsqueeze(-1)).squeeze(-1)

    cov_f = covered.float()
    cov_sum = cov_f.sum()
    agree = ((safe_logits.argmax(dim=-1) == best_action) & covered).float().sum()
    mean_nll = torch.where(cov_sum > 0.0, (nll * cov_f).sum() / cov_sum.clamp_min(1.0), zero)
    return float(coef) * mean_nll, cov_sum, agree


__all__ = [
    "RemovalRuleConfig",
    "build_removal_priority_table",
    "removal_teach_loss",
]
