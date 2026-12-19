"""Taste: per-episode card-family exploration at CARD_REWARD decisions (SpireNet taste.py style).

Pure behaviour-policy exploration with exact PPO importance-ratio accounting:
- At episode start, a deterministic keyed hash selects (with prob ``p_episode``) a card family
  (loaded from JSON or auto-derived from ``schemas/entity_priors_v1.json`` mechanic tags) and
  optionally a "thin deck" mode (``p_thin``).
- At ``ScreenKind.REWARD``, target set ``F(s)`` contains legal ``CARD_REWARD`` actions whose
  card belongs to the chosen family and has fewer than ``cap`` copies in the current deck (or,
  in thin mode when ``F(s)`` is empty and deck size >= ``thin_deck``, the ``SKIP`` action).
- Behaviour distribution is ``b(a|s) = (1 - eps) * q(a|s) + eps * U_F(a)``, recorded as
  ``(t_keep, t_add)`` so the learner evaluates exact ``log b(a) = logaddexp(log q(a) + log t_keep, log t_add)``.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from .action_mask import SELECT_OPTION_SLOTS, SELECT_OPTION_START
from .entity_priors import DEFAULT_PRIORS_PATH, DEFAULT_VOCAB_PATH
from .features import FastFeatureBatch, FeatureBatch, TOKEN_MASTER_DECK_CARD
from .observation import OptionKind, ScreenKind


@dataclass(frozen=True)
class TasteConfig:
    file: Path | None = None
    p_episode: float = 0.0
    eps: float = 0.30
    p_thin: float = 0.50
    thin_deck: int = 24
    start_floor: int = 0
    seed: int = 0
    default_copy_cap: int = 3

    def validate(self) -> None:
        if not 0.0 <= self.p_episode <= 1.0:
            raise ValueError("taste.p_episode must be in [0, 1]")
        if not 0.0 <= self.eps < 1.0:
            raise ValueError("taste.eps must be in [0, 1)")
        if not 0.0 <= self.p_thin <= 1.0:
            raise ValueError("taste.p_thin must be in [0, 1]")
        if self.thin_deck < 0 or self.start_floor < 0 or self.default_copy_cap <= 0:
            raise ValueError("taste deck/floor/cap bounds must be valid")

    @property
    def enabled(self) -> bool:
        return self.p_episode > 0.0 and self.eps > 0.0


@dataclass(frozen=True)
class CardFamily:
    name: str
    card_caps: Mapping[int, int]  # card_vocab_id -> max copies


def _load_vocab_key_to_id(vocab_path: Path = DEFAULT_VOCAB_PATH) -> dict[str, int]:
    raw = json.loads(vocab_path.read_text(encoding="utf-8"))
    entries = raw.get("entries", [])
    if isinstance(entries, list):
        return {str(k): i for i, k in enumerate(entries)}
    return {str(k): int(v) for k, v in entries.items()}


def load_taste_families(
    config: TasteConfig,
    *,
    vocab_path: Path = DEFAULT_VOCAB_PATH,
    priors_path: Path = DEFAULT_PRIORS_PATH,
) -> dict[str, tuple[CardFamily, ...]]:
    """Load character -> CardFamily tuple from explicit JSON or auto-derive from entity_priors_v1.json."""
    key_to_id = _load_vocab_key_to_id(vocab_path)
    if config.file is not None and config.file.exists():
        raw = json.loads(config.file.read_text(encoding="utf-8"))
        chars_raw = raw.get("characters", {})
        out: dict[str, tuple[CardFamily, ...]] = {}
        for ch, cdata in chars_raw.items():
            fams: list[CardFamily] = []
            for fname, fdata in cdata.get("families", {}).items():
                caps: dict[int, int] = {}
                for card_name, cap in fdata.get("cards", {}).items():
                    key = card_name if card_name.startswith("CARD.") else f"CARD.{card_name.upper()}"
                    vid = key_to_id.get(key, 0)
                    if vid > 1 and int(cap) > 0:
                        caps[vid] = int(cap)
                if caps:
                    fams.append(CardFamily(name=str(fname), card_caps=caps))
            if fams:
                out[str(ch).strip().upper()] = tuple(fams)
        return out

    # Auto-derive families from static mechanic tags in schemas/entity_priors_v1.json.
    if not priors_path.exists():
        return {}
    priors = json.loads(priors_path.read_text(encoding="utf-8")).get("entries", {})
    by_mech: dict[str, dict[int, int]] = {}
    for key, info in priors.items():
        if not key.startswith("CARD."):
            continue
        vid = key_to_id.get(key, 0)
        if vid <= 1:
            continue
        if info.get("rarity") in ("Basic", "Curse", "Status"):
            continue
        for mech in info.get("mechanics", ()):
            by_mech.setdefault(str(mech), {})[vid] = config.default_copy_cap

    families = tuple(
        CardFamily(name=m, card_caps=cards)
        for m, cards in sorted(by_mech.items())
        if len(cards) >= 4
    )
    return {"*": families} if families else {}


def _hash_u64_triples(seed: int, ep_seed: int, slot: int) -> tuple[float, float, float]:
    h = hashlib.blake2b(
        f"{seed}:{ep_seed}:{slot}".encode("utf-8"), digest_size=24
    ).digest()
    u0 = int.from_bytes(h[0:8], "little") / float(1 << 64)
    u1 = int.from_bytes(h[8:16], "little") / float(1 << 64)
    u2 = int.from_bytes(h[16:24], "little") / float(1 << 64)
    return u0, u1, u2


class TasteController:
    """Manages per-slot episode Taste assignments and exact behaviour-policy mixing."""

    def __init__(
        self,
        config: TasteConfig,
        *,
        num_slots: int,
        vocab_path: Path = DEFAULT_VOCAB_PATH,
        priors_path: Path = DEFAULT_PRIORS_PATH,
    ) -> None:
        config.validate()
        self.config = config
        self._families_by_char = (
            load_taste_families(config, vocab_path=vocab_path, priors_path=priors_path)
            if config.enabled
            else {}
        )
        self._slot_family: list[CardFamily | None] = [None] * num_slots
        self._slot_thin: list[bool] = [False] * num_slots
        self._rng = random.Random(config.seed + 9001)

    def begin_episode(self, slot: int, *, seed: int, character: str) -> str | None:
        if not self.config.enabled or slot < 0 or slot >= len(self._slot_family):
            return None
        char = character.strip().upper()
        fams = self._families_by_char.get(char) or self._families_by_char.get("*")
        if not fams:
            self._slot_family[slot] = None
            self._slot_thin[slot] = False
            return None
        u0, u1, u2 = _hash_u64_triples(self.config.seed, int(seed), slot)
        if u0 >= self.config.p_episode:
            self._slot_family[slot] = None
            self._slot_thin[slot] = False
            return None
        fam = fams[min(len(fams) - 1, int(u1 * len(fams)))]
        self._slot_family[slot] = fam
        self._slot_thin[slot] = u2 < self.config.p_thin
        return fam.name + ("+thin" if self._slot_thin[slot] else "")

    def target_actions(
        self,
        slot: int,
        feature: FeatureBatch | FastFeatureBatch,
        action_mask: Sequence[bool] | np.ndarray,
    ) -> list[int]:
        """Return target action indices F(s) on CARD_REWARD / REWARD screens, or [] if inactive."""
        if not self.config.enabled or slot < 0 or slot >= len(self._slot_family):
            return []
        fam = self._slot_family[slot]
        if fam is None or feature.token_count <= 0:
            return []
        if int(feature.subtype_ids[0]) != int(ScreenKind.REWARD):
            return []
        # Total floor is encoded at column 14 (total_floor / 200.0).
        total_floor = int(round(float(feature.token_features[0][14]) * 200.0))
        if total_floor < self.config.start_floor:
            return []

        # Count current deck copies from visible TOKEN_MASTER_DECK_CARD tokens.
        deck_counts: dict[int, int] = {}
        deck_size = 0
        types = feature.token_types
        primaries = feature.primary_ids
        for i in range(feature.token_count):
            if int(types[i]) == TOKEN_MASTER_DECK_CARD:
                cid = int(primaries[i])
                deck_size += 1
                deck_counts[cid] = deck_counts.get(cid, 0) + 1

        targets: list[int] = []
        skip_actions: list[int] = []
        opt_indices = feature.option_token_indices
        subtypes = feature.subtype_ids
        for k in range(min(len(opt_indices), SELECT_OPTION_SLOTS)):
            ti = int(opt_indices[k])
            if ti < 0 or ti >= feature.token_count:
                continue
            aid = SELECT_OPTION_START + k
            if not bool(action_mask[aid]):
                continue
            okind = int(subtypes[ti])
            if okind == int(OptionKind.CARD_REWARD):
                cid = int(primaries[ti])
                cap = fam.card_caps.get(cid, 0)
                if cap > 0 and deck_counts.get(cid, 0) < cap:
                    targets.append(aid)
            elif okind == int(OptionKind.SKIP):
                skip_actions.append(aid)

        if not targets and self._slot_thin[slot] and deck_size >= self.config.thin_deck and skip_actions:
            targets = skip_actions
        return targets

    def mix_step(
        self,
        slot: int,
        feature: FeatureBatch | FastFeatureBatch,
        action_mask: Sequence[bool] | np.ndarray,
        policy_action: int,
        policy_log_prob: float,
    ) -> tuple[int, float, float, float]:
        """Apply Taste mixture on one step: returns (chosen_action, beh_log_prob, t_keep, t_add)."""
        targets = self.target_actions(slot, feature, action_mask)
        if not targets:
            return int(policy_action), float(policy_log_prob), 1.0, 0.0

        eps = float(self.config.eps)
        t_keep = 1.0 - eps
        inv_f = eps / float(len(targets))
        if self._rng.random() < eps:
            chosen = int(self._rng.choice(targets))
            # If we replaced the policy draw, caller must supply exact q(chosen); otherwise
            # taste_log_prob_scalar uses the exact action's log_q when evaluated in batch.
        else:
            chosen = int(policy_action)
        t_add = inv_f if chosen in targets else 0.0
        beh_lp = taste_log_prob_scalar(policy_log_prob, t_keep, t_add) if chosen == int(policy_action) else float("nan")
        return chosen, beh_lp, t_keep, t_add


def taste_log_prob_scalar(log_q: float, t_keep: float, t_add: float) -> float:
    if t_keep >= 1.0 - 1e-12 and t_add <= 0.0:
        return float(log_q)
    a = float(log_q) + math.log(max(t_keep, 1e-12))
    if t_add <= 0.0:
        return a
    b = math.log(max(t_add, 1e-12))
    m = a if a > b else b
    return m + math.log(math.exp(a - m) + math.exp(b - m))


def taste_log_prob(
    log_q: torch.Tensor,
    t_keep: torch.Tensor,
    t_add: torch.Tensor,
) -> torch.Tensor:
    """Exact differentiable behaviour log-prob ``log((1-eps)*q(a) + t_add)`` (SpireNet taste.py)."""
    term_q = log_q + torch.log(t_keep.clamp_min(1e-12))
    has_add = t_add > 0.0
    safe_add = torch.where(has_add, torch.log(t_add.clamp_min(1e-12)), torch.full_like(log_q, -1e9))
    mixed = torch.logaddexp(term_q, safe_add)
    return torch.where(has_add, mixed, term_q)


__all__ = [
    "CardFamily",
    "TasteConfig",
    "TasteController",
    "load_taste_families",
    "taste_log_prob",
    "taste_log_prob_scalar",
]
