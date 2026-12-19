from __future__ import annotations

import dataclasses

import pytest

from sts2_rl.action_mask import (
    ACTION_COUNT,
    ACTION_MASK_BYTES,
    ALLY_TARGET_START,
    DISCARD_POTION_START,
    END_TURN_OR_CONFIRM,
    PLAY_CARD_START,
    SELECT_OPTION_START,
    TARGET_SLOTS,
    action_mask_bytes,
    build_action_mask,
    discard_potion_action,
    play_card_action,
    select_option_action,
    use_potion_action,
)
from sts2_rl.observation import (
    AllyToken,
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
    assert len(mask) == ACTION_COUNT == 539
    assert mask[END_TURN_OR_CONFIRM] is True

    # Hand 0 (Strike, enemy-targeted): only enemy targets 1 and 2 are legal.
    assert [t for t in range(TARGET_SLOTS) if mask[play_card_action(0, t)]] == [1, 2]
    # Hand 1 (Defend, self-targeted): only target slot 0 is legal.
    assert [t for t in range(TARGET_SLOTS) if mask[play_card_action(1, t)]] == [0]
    for hand_index in range(2, 10):
        assert not any(mask[play_card_action(hand_index, t)] for t in range(TARGET_SLOTS))

    # Potion slot 0 holds enemy-targeted usable+discardable potion 2.
    assert [t for t in range(TARGET_SLOTS) if mask[use_potion_action(0, t)]] == [1, 2]
    assert mask[discard_potion_action(0)] is True
    assert mask[discard_potion_action(1)] is False
    for slot in range(1, 12):
        assert not any(mask[use_potion_action(slot, t)] for t in range(TARGET_SLOTS))

    assert _true_indices(mask) == [
        END_TURN_OR_CONFIRM,
        play_card_action(0, 1),
        play_card_action(0, 2),
        play_card_action(1, 0),
        use_potion_action(0, 1),
        use_potion_action(0, 2),
        discard_potion_action(0),
    ]


def test_multiplayer_ally_and_any_player_targeting() -> None:
    base = fs.create_visible_base()
    mp = dataclasses.replace(
        base,
        summary=dataclasses.replace(base.summary, player_count=3),
        combat=dataclasses.replace(
            base.combat,
            allies=(
                AllyToken(monster_id=2, is_player=1, hp=55, max_hp=70, block=0, powers=()),
                AllyToken(monster_id=3, is_player=1, hp=40, max_hp=75, block=5, powers=()),
            ),
            hand=(
                fs.card(16, target=CardTargetKind.ALLY, playable=1),
                fs.card(17, target=CardTargetKind.ANY_PLAYER, playable=1),
            ),
        ),
        player=dataclasses.replace(base.player, potion_slots=()),
    )
    mask = build_action_mask(mp)
    # Ally card targets only ally 0 (slot 13) and ally 1 (slot 14).
    assert [t for t in range(TARGET_SLOTS) if mask[play_card_action(0, t)]] == [
        ALLY_TARGET_START,
        ALLY_TARGET_START + 1,
    ]
    # AnyPlayer card targets self (slot 0) plus allies 0 and 1.
    assert [t for t in range(TARGET_SLOTS) if mask[play_card_action(1, t)]] == [
        0,
        ALLY_TARGET_START,
        ALLY_TARGET_START + 1,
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
    assert play_card_action(0, 20) == 21
    assert play_card_action(9, 20) == 210
    assert use_potion_action(0, 0) == 211
    assert use_potion_action(11, 20) == 462
    assert discard_potion_action(0) == 463 == DISCARD_POTION_START
    assert discard_potion_action(11) == 474
    assert select_option_action(0) == 475 == SELECT_OPTION_START
    assert select_option_action(63) == 538
    assert play_card_action(0, 0) == PLAY_CARD_START

    for bad_call in (
        lambda: play_card_action(10, 0),
        lambda: play_card_action(0, 21),
        lambda: play_card_action(-1, 0),
        lambda: use_potion_action(12, 0),
        lambda: use_potion_action(0, 21),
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
    assert len(packed) == ACTION_MASK_BYTES == 68
    unpacked = [
        bool(packed[index // 8] & (1 << (index % 8)))
        for index in range(ACTION_COUNT)
    ]
    assert unpacked == list(mask)
    # 539 bits = 67 full bytes + 3 low bits in byte 67; top 5 bits must be zero.
    assert packed[67] & 0xF8 == 0
    assert packed[0] & 0x01  # action 0
    assert packed[play_card_action(0, 1) // 8] & (1 << (play_card_action(0, 1) % 8))

    with pytest.raises(ValueError):
        action_mask_bytes([True] * 538)


def test_dominated_action_filter_and_room_cycle_guard() -> None:
    from sts2_rl.action_mask import RoomCycleGuard, apply_dominated_action_filter

    base = fs.create_visible_base()
    # Combat: discarding a potion when other legal actions exist is strictly dominated.
    raw_combat = build_action_mask(base)
    assert raw_combat[discard_potion_action(0)] is True
    filtered_combat = apply_dominated_action_filter(base, raw_combat)
    assert filtered_combat[discard_potion_action(0)] is False
    assert filtered_combat[play_card_action(0, 1)] is True

    # Reward screen with MOLTEN_EGG (id=501) and BOWLER_HAT (id=502) must block CardReward & GoldReward.
    reward_obs = dataclasses.replace(
        base,
        summary=dataclasses.replace(base.summary, screen_kind=ScreenKind.REWARD),
        player=dataclasses.replace(
            base.player,
            potion_slots=(PotionToken(potion_id=2, target_kind=CardTargetKind.SELF, usable=0, discardable=1),),
        ),
        combat=dataclasses.replace(base.combat, hand=(), enemies=()),
        choices=ChoiceState(
            options=(
                OptionToken(OptionKind.RELIC_REWARD, 501, 0, 0, 1, 0),
                OptionToken(OptionKind.RELIC_REWARD, 502, 0, 0, 1, 0),
                OptionToken(OptionKind.CARD_REWARD, 31, 0, 0, 1, 0),
                OptionToken(OptionKind.GOLD_REWARD, 0, 0, 0, 1, 25),
                OptionToken(OptionKind.POTION_REWARD, 9, 0, 0, 1, 0),
            )
        ),
    )
    raw_rew = build_action_mask(reward_obs)
    filtered_rew = apply_dominated_action_filter(
        reward_obs,
        raw_rew,
        relic_before_card_ids=frozenset({501}),
        relic_before_gold_ids=frozenset({502}),
    )
    assert filtered_rew[select_option_action(0)] is True
    assert filtered_rew[select_option_action(1)] is True
    assert filtered_rew[select_option_action(2)] is False  # CardReward blocked until egg claimed
    assert filtered_rew[select_option_action(3)] is False  # GoldReward blocked until bowler hat claimed
    # Full 1-slot belt + PotionReward present -> DiscardPotion stays legal.
    assert filtered_rew[discard_potion_action(0)] is True

    # RoomCycleGuard detects A -> B -> A non-combat menu cycle and bans closing edge.
    guard = RoomCycleGuard()
    m = [False] * ACTION_COUNT
    m[select_option_action(0)] = True
    m[select_option_action(1)] = True
    guard.observe(screen_kind=int(ScreenKind.REWARD), total_floor=5, state_key=b"A")
    guard.record_action(select_option_action(0))
    guard.observe(screen_kind=int(ScreenKind.REWARD), total_floor=5, state_key=b"B")
    guard.record_action(select_option_action(1))
    guard.observe(screen_kind=int(ScreenKind.REWARD), total_floor=5, state_key=b"A")
    # Returning from B -> A via action 1 must ban action 1 from state B.
    fb = guard.filter_mask(b"B", m)
    assert fb[select_option_action(1)] is False
    assert fb[select_option_action(0)] is True
