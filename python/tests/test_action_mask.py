from __future__ import annotations

import dataclasses

import pytest

from sts2_rl.action_mask import (
    ACTION_COUNT,
    ACTION_MASK_BYTES,
    DISCARD_POTION_START,
    END_TURN_OR_CONFIRM,
    PLAY_CARD_START,
    SELECT_OPTION_START,
    action_mask_bytes,
    build_action_mask,
    discard_potion_action,
    play_card_action,
    select_option_action,
    use_potion_action,
)
from sts2_rl.observation import (
    CardTargetKind,
    ChoiceState,
    OptionKind,
    OptionToken,
    PotionToken,
    ScreenKind,
    SummaryState,
)
import fixture_support as fs


def _true_indices(mask: tuple[bool, ...]) -> list[int]:
    return [index for index, allowed in enumerate(mask) if allowed]


def test_combat_mask_from_fixture() -> None:
    mask = build_action_mask(fs.create_visible_base())
    assert len(mask) == ACTION_COUNT == 363
    assert mask[END_TURN_OR_CONFIRM] is True

    # Hand 0 (Strike, enemy-targeted): only enemy targets 1 and 2 are legal.
    assert [mask[play_card_action(0, t)] for t in range(13)] == [
        False, True, True, False, False, False, False, False, False, False, False, False, False
    ]
    # Hand 1 (Defend, self-targeted): only target slot 0 is legal.
    assert [mask[play_card_action(1, t)] for t in range(13)] == [
        True, False, False, False, False, False, False, False, False, False, False, False, False
    ]
    for hand_index in range(2, 10):
        assert not any(mask[play_card_action(hand_index, t)] for t in range(13))

    # Potion slot 0 holds enemy-targeted usable+discardable potion 2.
    assert [mask[use_potion_action(0, t)] for t in range(13)] == [
        False, True, True, False, False, False, False, False, False, False, False, False, False
    ]
    assert mask[discard_potion_action(0)] is True
    assert mask[discard_potion_action(1)] is False
    for slot in range(1, 12):
        assert not any(mask[use_potion_action(slot, t)] for t in range(13))

    assert _true_indices(mask) == [
        END_TURN_OR_CONFIRM,
        play_card_action(0, 1),
        play_card_action(0, 2),
        play_card_action(1, 0),
        use_potion_action(0, 1),
        use_potion_action(0, 2),
        discard_potion_action(0),
    ]


def test_choices_mask_and_noncombat_screen() -> None:
    base = fs.create_visible_base()
    options = (
        OptionToken(OptionKind.CARD_REWARD, 31, 1, 0, 1, 0),
        OptionToken(OptionKind.SKIP, 0, 0, 0, 1, 0),
        OptionToken(OptionKind.GOLD_REWARD, 0, 0, 0, 0, 25),
    )
    noncombat = dataclasses.replace(
        base,
        summary=SummaryState(
            screen_kind=ScreenKind.REWARD,
            act_index=0,
            ascension_level=10,
            run_outcome=0,
            act_floor=5,
            total_floor=12,
            context_id=0,
        ),
        player=dataclasses.replace(
            base.player,
            potion_slots=(
                PotionToken(potion_id=2, target_kind=CardTargetKind.SELF, usable=1, discardable=1),
            ),
        ),
        combat=dataclasses.replace(base.combat, hand=(), enemies=()),
        choices=ChoiceState(options=options),
    )
    mask = build_action_mask(noncombat)
    assert mask[END_TURN_OR_CONFIRM] is False
    assert mask[select_option_action(0)] is True
    assert mask[select_option_action(1)] is True
    assert mask[select_option_action(2)] is False
    assert mask[use_potion_action(0, 0)] is True
    assert mask[discard_potion_action(0)] is True
    assert _true_indices(mask) == [
        use_potion_action(0, 0),
        discard_potion_action(0),
        SELECT_OPTION_START,
        SELECT_OPTION_START + 1,
    ]


def test_card_select_confirm_mask() -> None:
    base = fs.create_visible_base()
    not_enough = dataclasses.replace(
        base,
        summary=dataclasses.replace(
            base.summary, screen_kind=ScreenKind.CARD_SELECT, select_min=2, select_max=3, selected_count=1
        ),
        player=dataclasses.replace(base.player, potion_slots=()),
        combat=dataclasses.replace(base.combat, hand=(), enemies=()),
        choices=ChoiceState(options=(OptionToken(OptionKind.CARD_SELECT_CHOICE, 11, 0, 0, 1, 0),)),
    )
    assert build_action_mask(not_enough)[END_TURN_OR_CONFIRM] is False

    enough = dataclasses.replace(
        not_enough,
        summary=dataclasses.replace(not_enough.summary, selected_count=2),
    )
    assert build_action_mask(enough)[END_TURN_OR_CONFIRM] is True


def test_action_spans_and_bounds() -> None:
    assert play_card_action(0, 0) == 1
    assert play_card_action(0, 12) == 13
    assert play_card_action(9, 12) == 130
    assert use_potion_action(0, 0) == 131
    assert use_potion_action(11, 12) == 286
    assert discard_potion_action(0) == 287 == DISCARD_POTION_START
    assert discard_potion_action(11) == 298
    assert select_option_action(0) == 299 == SELECT_OPTION_START
    assert select_option_action(63) == 362
    assert play_card_action(0, 0) == PLAY_CARD_START

    for bad_call in (
        lambda: play_card_action(10, 0),
        lambda: play_card_action(0, 13),
        lambda: play_card_action(-1, 0),
        lambda: use_potion_action(12, 0),
        lambda: use_potion_action(0, 13),
        lambda: discard_potion_action(12),
        lambda: discard_potion_action(-1),
        lambda: select_option_action(64),
        lambda: select_option_action(-1),
        lambda: play_card_action(True, 0),  # type: ignore[arg-type]
    ):
        with pytest.raises(ValueError):
            bad_call()


def test_mask_packing_is_little_endian_bits() -> None:
    mask = build_action_mask(fs.create_visible_base())
    packed = action_mask_bytes(mask)
    assert len(packed) == ACTION_MASK_BYTES == 46
    unpacked = [
        bool(packed[index // 8] & (1 << (index % 8)))
        for index in range(ACTION_COUNT)
    ]
    assert unpacked == list(mask)
    # 363 bits = 45 full bytes + 3 low bits in byte 45; top 5 bits must be zero.
    assert packed[45] & 0xF8 == 0
    assert packed[0] & 0x01  # action 0
    assert packed[play_card_action(0, 1) // 8] & (1 << (play_card_action(0, 1) % 8))

    with pytest.raises(ValueError):
        action_mask_bytes([True] * 362)
