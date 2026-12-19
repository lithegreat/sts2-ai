"""Fixed action space and schema-derived legal action mask (schema v2)."""

from __future__ import annotations

from .observation import (
    MAX_ALLIES,
    MAX_ENEMIES,
    CardTargetKind,
    ObservationSnapshot,
    OptionKind,
    ScreenKind,
    canonicalize,
)

ACTION_COUNT = 539
ACTION_MASK_BYTES = 68
HAND_SLOTS = 10
POTION_SLOTS = 12
ENEMY_TARGET_START = 1
ALLY_TARGET_START = 13
TARGET_SLOTS = 21  # 0=none/self, 1..12=enemies, 13..20=allies
SELECT_OPTION_SLOTS = 64

END_TURN_OR_CONFIRM = 0
PLAY_CARD_START = 1
PLAY_CARD_SPAN = HAND_SLOTS * TARGET_SLOTS  # 210
USE_POTION_START = PLAY_CARD_START + PLAY_CARD_SPAN  # 211
USE_POTION_SPAN = POTION_SLOTS * TARGET_SLOTS  # 252
DISCARD_POTION_START = USE_POTION_START + USE_POTION_SPAN  # 463
DISCARD_POTION_SPAN = POTION_SLOTS  # 12
SELECT_OPTION_START = DISCARD_POTION_START + DISCARD_POTION_SPAN  # 475
SELECT_OPTION_SPAN = SELECT_OPTION_SLOTS  # 64

assert SELECT_OPTION_START + SELECT_OPTION_SPAN == ACTION_COUNT == 539
assert (ACTION_COUNT + 7) // 8 == ACTION_MASK_BYTES == 68


def play_card_action(hand_index: int, target_slot: int) -> int:
    _check_slot(hand_index, HAND_SLOTS, "hand_index")
    _check_slot(target_slot, TARGET_SLOTS, "target_slot")
    return PLAY_CARD_START + hand_index * TARGET_SLOTS + target_slot


def use_potion_action(potion_slot: int, target_slot: int) -> int:
    _check_slot(potion_slot, POTION_SLOTS, "potion_slot")
    _check_slot(target_slot, TARGET_SLOTS, "target_slot")
    return USE_POTION_START + potion_slot * TARGET_SLOTS + target_slot


def discard_potion_action(potion_slot: int) -> int:
    _check_slot(potion_slot, POTION_SLOTS, "potion_slot")
    return DISCARD_POTION_START + potion_slot


def select_option_action(option_index: int) -> int:
    _check_slot(option_index, SELECT_OPTION_SLOTS, "option_index")
    return SELECT_OPTION_START + option_index


def _check_slot(value: int, limit: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0 or value >= limit:
        raise ValueError(f"{name} must be in [0, {limit - 1}], got {value!r}")


def _mark_target_slots(
    mask: list[bool],
    target_kind: int,
    enemy_count: int,
    ally_count: int,
    action_fn,
) -> None:
    if target_kind == CardTargetKind.ENEMY:
        for enemy_index in range(enemy_count):
            mask[action_fn(ENEMY_TARGET_START + enemy_index)] = True
    elif target_kind == CardTargetKind.ALLY:
        for ally_index in range(ally_count):
            mask[action_fn(ALLY_TARGET_START + ally_index)] = True
    elif target_kind == CardTargetKind.ANY_PLAYER:
        mask[action_fn(0)] = True
        for ally_index in range(ally_count):
            mask[action_fn(ALLY_TARGET_START + ally_index)] = True
    else:
        mask[action_fn(0)] = True


def build_action_mask(obs: ObservationSnapshot) -> tuple[bool, ...]:
    """Build a deterministic legal-action mask from the visible state only.

    Target slot 0 means "no explicit target / self". For enemy-targeted cards
    and potions, target slots ``1..12`` select ``1 + enemy_local_index``. For
    ally-targeted or AnyPlayer cards/potions in multiplayer, target slots
    ``13..20`` select ``13 + ally_local_index``.
    """
    c = canonicalize(obs)
    mask = [False] * ACTION_COUNT

    if c.summary.screen_kind == ScreenKind.COMBAT:
        mask[END_TURN_OR_CONFIRM] = True
    elif (
        c.summary.screen_kind == ScreenKind.CARD_SELECT
        and c.summary.selected_count >= c.summary.select_min
    ):
        mask[END_TURN_OR_CONFIRM] = True

    enemy_count = min(len(c.combat.enemies), MAX_ENEMIES)
    ally_count = min(len(c.combat.allies), MAX_ALLIES)
    for hand_index, card in enumerate(c.combat.hand[:HAND_SLOTS]):
        if card.playable != 1:
            continue
        _mark_target_slots(
            mask,
            card.target_kind,
            enemy_count,
            ally_count,
            lambda target_slot, hi=hand_index: play_card_action(hi, target_slot),
        )

    for potion_index, potion in enumerate(c.player.potion_slots[:POTION_SLOTS]):
        if potion.potion_id == 0:
            continue
        if potion.usable == 1:
            _mark_target_slots(
                mask,
                potion.target_kind,
                enemy_count,
                ally_count,
                lambda target_slot, pi=potion_index: use_potion_action(pi, target_slot),
            )
        if potion.discardable == 1:
            mask[discard_potion_action(potion_index)] = True

    for option_index, option in enumerate(c.choices.options[:SELECT_OPTION_SLOTS]):
        if option.enabled == 1:
            mask[select_option_action(option_index)] = True

    return tuple(mask)


def action_mask_bytes(mask: tuple[bool, ...] | list[bool]) -> bytes:
    """Pack mask bits little-endian within each byte (bit i = action i)."""
    if len(mask) != ACTION_COUNT:
        raise ValueError(f"mask must contain exactly {ACTION_COUNT} entries")
    packed = bytearray(ACTION_MASK_BYTES)
    for index, allowed in enumerate(mask):
        if allowed:
            packed[index // 8] |= 1 << (index % 8)
    return bytes(packed)


def validate_action_mask(mask: tuple[bool, ...] | list[bool]) -> None:
    if len(mask) != ACTION_COUNT:
        raise ValueError("invalid action mask length")


# Relics whose deck-addition or gold-gain hooks fire on subsequent reward clicks.
# Claiming them before CardReward / GoldReward strictly dominates taking them after.
REWARD_RELIC_BEFORE_CARD_KEYS: tuple[str, ...] = (
    "RELIC.BOOK_OF_FIVE_RINGS",
    "RELIC.LUCKY_FYSH",
    "RELIC.MOLTEN_EGG",
    "RELIC.TOXIC_EGG",
    "RELIC.FROZEN_EGG",
    "RELIC.FRESNEL_LENS",
)
REWARD_RELIC_BEFORE_GOLD_KEYS: tuple[str, ...] = (
    "RELIC.BOWLER_HAT",
    "RELIC.DRAGON_FRUIT",
)
ECTOPLASM_RELIC_KEY: str = "RELIC.ECTOPLASM"


def apply_dominated_action_filter(
    obs: ObservationSnapshot,
    mask: tuple[bool, ...] | list[bool],
    *,
    relic_before_card_ids: frozenset[int] = frozenset(),
    relic_before_gold_ids: frozenset[int] = frozenset(),
    ectoplasm_id: int = 0,
    mask_dominated_potion_discard: bool = True,
) -> tuple[bool, ...]:
    """Prune strictly dominated actions using ONLY visible public observation fields.

    Always preserves at least one legal action if the input mask had any legal action.
    """
    validate_action_mask(mask)
    out = list(mask)
    if not any(out):
        return tuple(out)

    c = canonicalize(obs)
    options = c.choices.options[:SELECT_OPTION_SLOTS]

    if c.summary.screen_kind == ScreenKind.REWARD and options:
        has_card_relic = False
        has_gold_relic = False
        for i, opt in enumerate(options):
            if opt.enabled != 1 or opt.option_kind != OptionKind.RELIC_REWARD:
                continue
            aid = select_option_action(i)
            if not out[aid]:
                continue
            if opt.entity_id in relic_before_card_ids:
                has_card_relic = True
            if opt.entity_id in relic_before_gold_ids:
                has_gold_relic = True
        if has_card_relic:
            for i, opt in enumerate(options):
                if opt.option_kind == OptionKind.CARD_REWARD:
                    out[select_option_action(i)] = False
        if has_gold_relic:
            has_ectoplasm = ectoplasm_id > 0 and any(r.relic_id == ectoplasm_id for r in c.player.relics)
            if not has_ectoplasm:
                for i, opt in enumerate(options):
                    if opt.option_kind == OptionKind.GOLD_REWARD:
                        out[select_option_action(i)] = False

    if mask_dominated_potion_discard:
        has_non_discard = any(out[:DISCARD_POTION_START]) or any(out[SELECT_OPTION_START:])
        if has_non_discard:
            potions = c.player.potion_slots[:POTION_SLOTS]
            belt_full = bool(potions) and all(p.potion_id != 0 for p in potions)
            potion_offer = belt_full and any(
                o.enabled == 1 and o.option_kind in (OptionKind.POTION_REWARD, OptionKind.SHOP_POTION)
                for o in options
            )
            if not potion_offer:
                for slot in range(POTION_SLOTS):
                    out[discard_potion_action(slot)] = False

    return tuple(out) if any(out) else tuple(mask)


class RoomCycleGuard:
    """Room-local ban on actions observed to close a deterministic non-combat menu cycle."""

    def __init__(self) -> None:
        self._screen: int = -1
        self._floor: int = -1
        self._seen_states: set[bytes] = set()
        self._banned_edges: dict[bytes, set[int]] = {}
        self._last_state: bytes | None = None
        self._last_action: int = -1

    def reset(self) -> None:
        self._screen = -1
        self._floor = -1
        self._seen_states.clear()
        self._banned_edges.clear()
        self._last_state = None
        self._last_action = -1

    def observe(self, *, screen_kind: int, total_floor: int, state_key: bytes) -> None:
        if screen_kind == int(ScreenKind.COMBAT) or screen_kind != self._screen or total_floor != self._floor:
            self._screen = screen_kind
            self._floor = total_floor
            self._seen_states.clear()
            self._banned_edges.clear()
            self._last_state = None
            self._last_action = -1
        elif (
            self._last_state is not None
            and self._last_action >= 0
            and state_key != self._last_state
            and state_key in self._seen_states
        ):
            self._banned_edges.setdefault(self._last_state, set()).add(self._last_action)

        if screen_kind != int(ScreenKind.COMBAT):
            self._seen_states.add(state_key)
        self._last_state = state_key
        self._last_action = -1

    def record_action(self, action_id: int) -> None:
        self._last_action = int(action_id)

    def filter_mask(self, state_key: bytes, mask: tuple[bool, ...] | list[bool]) -> tuple[bool, ...]:
        banned = self._banned_edges.get(state_key)
        if not banned:
            return tuple(mask)
        out = list(mask)
        for aid in banned:
            if 0 <= aid < len(out):
                out[aid] = False
        return tuple(out) if any(out) else tuple(mask)
