"""Per-slot card bans, archetype plans, cycle guard, and observation/mask preparation."""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..action_mask import ACTION_COUNT, SELECT_OPTION_START, RoomCycleGuard, build_action_mask
from ..env_client import Transition
from ..features import FastFeatureBatch, FeatureBatch, extract_features
from ..observation import OptionKind, ScreenKind
from ..seeds import SeedDomain
from ..vocab import VocabTable
from .types import VecEnvConfig

logger = logging.getLogger(__name__)
_STARTER_CARDS = frozenset({
    "CARD.STRIKE_IRONCLAD", "CARD.DEFEND_IRONCLAD", "CARD.BASH", "CARD.ASCENDERS_BANE",
    "CARD.STRIKE_SILENT", "CARD.DEFEND_SILENT", "CARD.SURVIVOR", "CARD.NEUTRALIZE",
    "CARD.STRIKE_DEFECT", "CARD.DEFEND_DEFECT", "CARD.ZAP", "CARD.DUALCAST",
    "CARD.STRIKE_REGENT", "CARD.DEFEND_REGENT", "CARD.STRIKE_NECROBINDER", "CARD.DEFEND_NECROBINDER",
    "CARD.STRIKE_FOOL", "CARD.DEFEND_FOOL",
})
_WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
_SPIRENET_CATALOG_PATH = _WORKSPACE_ROOT / "third_party" / "spirenet" / "host" / "vocab" / "catalog.json"
_SPIRENET_VOCAB_PATH = _WORKSPACE_ROOT / "third_party" / "spirenet" / "host" / "vocab" / "vocab.json"


def load_character_draftable_card_pools(vocab: VocabTable) -> dict[str, tuple[int, ...]]:
    """Map each character name to its non-basic draftable card vocab IDs (Common/Uncommon/Rare)."""
    if not _SPIRENET_CATALOG_PATH.exists() or not _SPIRENET_VOCAB_PATH.exists():
        return {}
    try:
        cat = json.loads(_SPIRENET_CATALOG_PATH.read_text(encoding="utf-8"))
        sv = json.loads(_SPIRENET_VOCAB_PATH.read_text(encoding="utf-8"))
        our_index = {key: idx for idx, key in enumerate(vocab.entries) if isinstance(key, str)}
        sp_cards = sv.get("categories", {}).get("card", {})
        names = sp_cards.get("entries", sp_cards) if isinstance(sp_cards, dict) else sp_cards
        pools: dict[str, list[int]] = {}
        for idx_str, levels in cat.get("categories", {}).get("card", {}).items():
            if not levels:
                continue
            info = levels[0]
            if info.get("rarity") not in ("Common", "Uncommon", "Rare"):
                continue
            if info.get("is_basic_strike_or_defend"):
                continue
            ch = str(info.get("character") or "").upper()
            if not ch or ch == "NONE":
                continue
            idx = int(idx_str)
            if 0 <= idx < len(names):
                card_key = f"CARD.{names[idx]}"
                if card_key in _STARTER_CARDS:
                    continue
                vid = our_index.get(card_key, 0)
                if vid > 1:
                    pools.setdefault(ch, []).append(vid)
        return {ch: tuple(sorted(set(ids))) for ch, ids in pools.items() if ids}
    except Exception as exc:
        logger.warning("Failed to load character draftable card pools from catalog.json: %s", exc)
        return {}


class SlotConditioningManager:
    """Manages training-time card bans, archetype plan slots, and room-local menu cycle guards."""

    def __init__(self, config: VecEnvConfig) -> None:
        self.config = config
        self.card_ban_prob: float = float(config.card_ban_prob)
        self.card_ban_episode_prob: float = max(0.0, min(1.0, float(getattr(config, "card_ban_episode_prob", 1.0))))
        self.slot_banned_cards: list[frozenset[int]] = [frozenset()] * config.num_workers
        self.slot_banned_tuples: list[tuple[int, ...]] = [()] * config.num_workers
        self.slot_plan_ids: list[int] = [0] * config.num_workers
        self._plan_ban_sets: list[frozenset[int]] = []
        self._bannable_card_ids: tuple[int, ...] = ()
        self._char_bannable_pools: dict[str, tuple[int, ...]] = {}
        self.cycle_guards: list[RoomCycleGuard] = [RoomCycleGuard() for _ in range(config.num_workers)]

        if config.seed_domain == SeedDomain.TRAINING:
            if self.card_ban_prob > 0.0 and self.card_ban_episode_prob > 0.0:
                self._ensure_bannable_card_ids()
            if config.plans_file is not None:
                self._load_plans_file(config.plans_file)

    @property
    def has_active_conditioning(self) -> bool:
        return bool((self.card_ban_prob > 0.0 and self.card_ban_episode_prob > 0.0) or self._plan_ban_sets)

    def ensure_capacity(self, size: int) -> None:
        cur = len(self.slot_plan_ids)
        if size <= cur:
            return
        add = size - cur
        self.slot_banned_cards.extend([frozenset()] * add)
        self.slot_banned_tuples.extend([()] * add)
        self.slot_plan_ids.extend([0] * add)
        self.cycle_guards.extend(RoomCycleGuard() for _ in range(add))

    def set_card_ban_prob(self, prob: float) -> None:
        if self.config.seed_domain != SeedDomain.TRAINING:
            return
        self.card_ban_prob = max(0.0, min(0.85, float(prob)))
        if self.card_ban_prob > 0.0:
            self._ensure_bannable_card_ids()

    def _ensure_bannable_card_ids(self) -> None:
        if self._bannable_card_ids:
            return
        try:
            vocab = VocabTable.load()
            self._bannable_card_ids = tuple(
                idx for idx, key in enumerate(vocab.entries)
                if isinstance(key, str) and key.startswith("CARD.") and key not in _STARTER_CARDS
            )
            self._char_bannable_pools = load_character_draftable_card_pools(vocab)
        except Exception as exc:
            logger.warning("Failed to load vocab for random card bans: %s", exc)

    def _load_plans_file(self, path: Path) -> None:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            vocab = VocabTable.load()
            plans_raw = raw.get("plans", []) if isinstance(raw, dict) else raw
            sets: list[frozenset[int]] = []
            for entry in plans_raw:
                card_keys = entry.get("ban_cards", []) if isinstance(entry, dict) else entry
                ids = {
                    vid for ck in card_keys
                    if (vid := vocab.get_id(ck if str(ck).startswith("CARD.") else f"CARD.{str(ck).upper()}")) > 1
                }
                if ids:
                    sets.append(frozenset(ids))
            self._plan_ban_sets = sets[:15]
        except Exception as exc:
            logger.warning("Failed to load plans file %s: %s", path, exc)

    def sample_slot(self, slot: int, seed: int, *, character: str | None = None) -> None:
        rng = random.Random((int(seed) * 2654435761 + slot * 1013904223) & 0xFFFFFFFF)
        banned: set[int] = set()
        plan_id = 0
        if self._plan_ban_sets and rng.random() >= self.config.plan_free_prob:
            idx = rng.randrange(len(self._plan_ban_sets))
            plan_id = 1 + idx
            banned.update(self._plan_ban_sets[idx])
        if self._bannable_card_ids and self.card_ban_prob > 0.0 and self.card_ban_episode_prob > 0.0:
            if self.card_ban_episode_prob >= 1.0 or rng.random() < self.card_ban_episode_prob:
                ch_key = (character or (self.config.characters[0] if self.config.characters else "")).upper()
                pool = self._char_bannable_pools.get(ch_key) or self._bannable_card_ids
                k = int(round(len(pool) * min(0.85, self.card_ban_prob)))
                if k > 0:
                    banned.update(rng.sample(pool, min(k, len(pool))))
        self.slot_plan_ids[slot] = plan_id
        self.slot_banned_cards[slot] = frozenset(banned)
        self.slot_banned_tuples[slot] = tuple(sorted(banned)[:48]) if banned else ()

    def pack_slots(self, slots: Sequence[int], *, max_ban_cards: int = 48) -> tuple[np.ndarray, np.ndarray]:
        ban_arr = np.zeros((len(slots), max_ban_cards), dtype=np.int64)
        plan_arr = np.zeros((len(slots),), dtype=np.int64)
        for i, s in enumerate(slots):
            if 0 <= s < len(self.slot_plan_ids):
                plan_arr[i] = self.slot_plan_ids[s]
                tup = self.slot_banned_tuples[s]
                if tup:
                    k = min(len(tup), max_ban_cards)
                    ban_arr[i, :k] = tup[:k]
        return ban_arr, plan_arr

    def reset_cycle_guard(self, slot: int) -> None:
        if 0 <= slot < len(self.cycle_guards):
            self.cycle_guards[slot].reset()

    def record_action(self, slot: int, action_id: int) -> None:
        if self.config.enable_cycle_guard and 0 <= slot < len(self.cycle_guards):
            self.cycle_guards[slot].record_action(int(action_id))

    def _apply_card_bans(
        self, features: FastFeatureBatch | FeatureBatch, mask: Any, screen_kind: ScreenKind, banned: frozenset[int]
    ) -> Any:
        target_kind = int(OptionKind.CARD_REWARD if screen_kind == ScreenKind.REWARD else OptionKind.SHOP_CARD)
        opt_indices, subtypes, primaries = features.option_token_indices, features.subtype_ids, features.primary_ids
        tcount = features.token_count

        card_actions = [
            (SELECT_OPTION_START + k, int(primaries[ti]))
            for k in range(len(opt_indices))
            if 0 <= (ti := int(opt_indices[k])) < tcount
            and bool(mask[SELECT_OPTION_START + k])
            and int(subtypes[ti]) == target_kind
            and int(primaries[ti]) > 0
        ]
        to_ban = [act for act, eid in card_actions if eid in banned]
        if not to_ban:
            return mask
        # On REWARD screen, keep >=1 card option if all offered cards were banned.
        if screen_kind == ScreenKind.REWARD and len(to_ban) >= len(card_actions):
            to_ban = to_ban[:-1]
        if not to_ban:
            return mask
        if isinstance(mask, np.ndarray):
            cand = mask.copy()
            cand[to_ban] = False
            return cand if bool(cand.any()) else mask
        cand_list = list(mask)
        for act in to_ban:
            cand_list[act] = False
        return tuple(cand_list) if any(cand_list) else mask

    def prepare_obs(self, transition: Transition, *, slot: int = -1) -> tuple[FastFeatureBatch | FeatureBatch, Any]:
        if transition.fast_features is not None:
            features: FastFeatureBatch | FeatureBatch = transition.fast_features
        else:
            assert transition.observation is not None
            features = extract_features(transition.observation)

        mask = transition.action_mask
        if self.config.verify_action_mask and not transition.is_run_over:
            assert transition.observation is not None
            if tuple(bool(x) for x in mask) != build_action_mask(transition.observation):
                logger.warning(
                    "Action mask mismatch on screen=%s floor=%d; using bridge mask",
                    transition.screen_kind.name, transition.total_floor,
                )

        if (
            0 <= slot < len(self.slot_banned_cards)
            and self.slot_banned_cards[slot]
            and transition.screen_kind in (ScreenKind.REWARD, ScreenKind.SHOP)
            and not transition.is_run_over
        ):
            mask = self._apply_card_bans(features, mask, transition.screen_kind, self.slot_banned_cards[slot])

        if self.config.enable_cycle_guard and 0 <= slot < len(self.cycle_guards) and not transition.is_run_over:
            guard = self.cycle_guards[slot]
            guard.observe(
                screen_kind=int(transition.screen_kind),
                total_floor=int(transition.total_floor),
                state_key=transition.obs_frame,
            )
            filtered = guard.filter_mask(transition.obs_frame, mask)
            mask = np.asarray(filtered, dtype=np.bool_) if isinstance(mask, np.ndarray) else filtered

        if not bool(mask.any() if isinstance(mask, np.ndarray) else any(mask)):
            fallback = [False] * ACTION_COUNT
            fallback[0] = True
            mask = tuple(fallback)
        return features, mask
