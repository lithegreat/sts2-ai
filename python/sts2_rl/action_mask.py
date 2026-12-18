"""Fixed action space and schema-derived legal action mask (schema v2)."""

from __future__ import annotations

from .observation import (
    CardTargetKind,
    ObservationSnapshot,
    ScreenKind,
    canonicalize,
)

ACTION_COUNT = 363
ACTION_MASK_BYTES = 46
HAND_SLOTS = 10
POTION_SLOTS = 12
TARGET_SLOTS = 13
SELECT_OPTION_SLOTS = 64

END_TURN_OR_CONFIRM = 0
PLAY_CARD_START = 1
PLAY_CARD_SPAN = HAND_SLOTS * TARGET_SLOTS  # 130
USE_POTION_START = PLAY_CARD_START + PLAY_CARD_SPAN  # 131
USE_POTION_SPAN = POTION_SLOTS * TARGET_SLOTS  # 156
DISCARD_POTION_START = USE_POTION_START + USE_POTION_SPAN  # 287
DISCARD_POTION_SPAN = POTION_SLOTS  # 12
SELECT_OPTION_START = DISCARD_POTION_START + DISCARD_POTION_SPAN  # 299
SELECT_OPTION_SPAN = SELECT_OPTION_SLOTS  # 64

assert SELECT_OPTION_START + SELECT_OPTION_SPAN == ACTION_COUNT == 363
assert (ACTION_COUNT + 7) // 8 == ACTION_MASK_BYTES == 46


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


def build_action_mask(obs: ObservationSnapshot) -> tuple[bool, ...]:
    """Build a deterministic legal-action mask from the visible state only.

    Target slot 0 means "no explicit target" (self / all / none). For targeted
    cards and potions, target slot ``1 + enemy_local_index`` selects the enemy
    at that current-frame local index.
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

    enemy_count = min(len(c.combat.enemies), TARGET_SLOTS - 1)
    for hand_index, card in enumerate(c.combat.hand[:HAND_SLOTS]):
        if card.playable != 1:
            continue
        if card.target_kind == CardTargetKind.ENEMY:
            for enemy_index in range(enemy_count):
                mask[play_card_action(hand_index, 1 + enemy_index)] = True
        else:
            mask[play_card_action(hand_index, 0)] = True

    for potion_index, potion in enumerate(c.player.potion_slots[:POTION_SLOTS]):
        if potion.potion_id == 0:
            continue
        if potion.usable == 1:
            if potion.target_kind == CardTargetKind.ENEMY:
                for enemy_index in range(enemy_count):
                    mask[use_potion_action(potion_index, 1 + enemy_index)] = True
            else:
                mask[use_potion_action(potion_index, 0)] = True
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
