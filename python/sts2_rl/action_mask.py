"""Fixed action space and schema-derived legal action mask (schema v2)."""

from __future__ import annotations

from .observation import (
    MAX_ALLIES,
    MAX_ENEMIES,
    CardTargetKind,
    ObservationSnapshot,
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
