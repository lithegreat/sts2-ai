"""Synthetic visible fixture mirrored from tests/Sts2Rl.Tests/FixtureFactory.cs."""

from __future__ import annotations

from dataclasses import dataclass

from sts2_rl.observation import (
    AllyToken,
    CardCostKind,
    CardTargetKind,
    CardToken,
    ChoiceState,
    CombatView,
    DrawPileEntry,
    EnemyToken,
    MapState,
    ObservationSnapshot,
    OrbToken,
    PlayerState,
    PotionToken,
    PowerToken,
    RelicToken,
    RunOutcome,
    ScreenKind,
    SummaryState,
    VisibleIntent,
    VisibleIntentKind,
)

NO_MAP_NODE = 0xFFFF


def card(
    card_id: int,
    *,
    upgrade: int = 0,
    cost_kind: int = CardCostKind.NORMAL,
    cost: int = 1,
    target: int = CardTargetKind.ENEMY,
    playable: int = 0,
    preview_damage: int = 0,
    preview_block: int = 0,
    preview_hits: int = 0,
    flags: int = 0,
    enchantment_id: int = 0,
    affliction_id: int = 0,
) -> CardToken:
    return CardToken(
        card_id=card_id,
        upgrade_level=upgrade,
        cost_kind=cost_kind,
        cost=cost,
        target_kind=target,
        playable=playable,
        preview_damage=preview_damage,
        preview_block=preview_block,
        preview_hits=preview_hits,
        flags=flags,
        enchantment_id=enchantment_id,
        affliction_id=affliction_id,
    )


def entry(card_id: int, upgrade: int, count: int) -> DrawPileEntry:
    return DrawPileEntry(card_id=card_id, upgrade_level=upgrade, count=count)


def create_visible_base() -> ObservationSnapshot:
    return ObservationSnapshot(
        summary=SummaryState(
            screen_kind=ScreenKind.COMBAT,
            act_index=0,
            ascension_level=10,
            run_outcome=RunOutcome.NONE,
            act_floor=5,
            total_floor=12,
            context_id=0,
            select_min=0,
            select_max=0,
            selected_count=0,
        ),
        player=PlayerState(
            character_id=1,
            hp=64,
            max_hp=80,
            block=0,
            energy=3,
            max_energy=3,
            stars=0,
            orb_slots=0,
            arrow_slots=0,
            available_arrows=0,
            gold=99,
            potion_slots=(
                PotionToken(potion_id=2, target_kind=CardTargetKind.ENEMY, usable=1, discardable=1),
                PotionToken(potion_id=0, target_kind=CardTargetKind.SELF, usable=1, discardable=1),
            ),
            powers=(PowerToken(power_id=3, amount=2, display_amount=2),),
            relics=(RelicToken(relic_id=5, stack_count=1, counter=0, used_up=0),),
            orbs=(),
            master_deck=(
                card(14, upgrade=1, cost_kind=CardCostKind.NORMAL, cost=2,
                     target=CardTargetKind.ENEMY, playable=0,
                     preview_damage=14, preview_hits=1),
                card(11, upgrade=0, cost_kind=CardCostKind.NORMAL, cost=1,
                     target=CardTargetKind.ENEMY, playable=0,
                     preview_damage=6, preview_hits=1),
            ),
        ),
        combat=CombatView(
            turn_number=2,
            round_number=2,
            hand=(
                card(11, upgrade=0, cost_kind=CardCostKind.NORMAL, cost=1,
                     target=CardTargetKind.ENEMY, playable=1,
                     preview_damage=9, preview_block=0, preview_hits=1),
                card(12, upgrade=0, cost_kind=CardCostKind.NORMAL, cost=1,
                     target=CardTargetKind.SELF, playable=1,
                     preview_damage=0, preview_block=8, preview_hits=0),
            ),
            draw_pile=(
                entry(11, 0, 2),
                entry(11, 1, 2),
                entry(12, 0, 1),
                entry(13, 0, 1),
            ),
            discard_pile=(
                card(14, upgrade=1, cost_kind=CardCostKind.NORMAL, cost=2,
                     target=CardTargetKind.ENEMY, playable=0,
                     preview_damage=14, preview_hits=1),
                card(11, upgrade=0, cost_kind=CardCostKind.NORMAL, cost=1,
                     target=CardTargetKind.ENEMY, playable=0,
                     preview_damage=6, preview_hits=1),
            ),
            exhaust_pile=(
                card(15, upgrade=0, cost_kind=CardCostKind.UNPLAYABLE, cost=0,
                     target=CardTargetKind.NONE, playable=0),
            ),
            allies=(),
            enemies=(
                EnemyToken(
                    monster_id=21,
                    hp=34,
                    max_hp=42,
                    block=5,
                    powers=(
                        PowerToken(power_id=2, amount=1, display_amount=1),
                        PowerToken(power_id=1, amount=3, display_amount=3),
                    ),
                    visible_intent=VisibleIntent(kind=VisibleIntentKind.ATTACK, damage=12, hits=1, block=0),
                ),
                EnemyToken(
                    monster_id=22,
                    hp=18,
                    max_hp=50,
                    block=0,
                    powers=(),
                    # Placeholder values: Unknown intent must canonicalize to zeros.
                    visible_intent=VisibleIntent(kind=VisibleIntentKind.UNKNOWN, damage=99, hits=3, block=7),
                ),
            ),
        ),
        map=MapState(nodes=(), edges=(), current_node=NO_MAP_NODE),
        choices=ChoiceState(options=()),
    )


@dataclass(frozen=True)
class HiddenWorld:
    rng_seed: int
    ordered_draw_entries: tuple[DrawPileEntry, ...]
    unrevealed_event_id: int
    future_drop_id: int


def create_world_a() -> HiddenWorld:
    return HiddenWorld(
        rng_seed=111,
        ordered_draw_entries=(
            entry(13, 0, 1),
            entry(11, 1, 1),
            entry(12, 0, 1),
            entry(11, 0, 1),
            entry(11, 1, 1),
            entry(11, 0, 1),
        ),
        unrevealed_event_id=501,
        future_drop_id=701,
    )


def create_world_b() -> HiddenWorld:
    return HiddenWorld(
        rng_seed=987654321,
        ordered_draw_entries=(
            entry(11, 0, 1),
            entry(11, 1, 1),
            entry(11, 0, 1),
            entry(12, 0, 1),
            entry(11, 1, 1),
            entry(13, 0, 1),
        ),
        unrevealed_event_id=999,
        future_drop_id=888,
    )


def materialize_visible(world: HiddenWorld) -> ObservationSnapshot:
    """Simulate the exporter: hidden world properties never enter the snapshot."""
    base = create_visible_base()
    draw_entries = tuple(
        DrawPileEntry(card_id=e.card_id, upgrade_level=e.upgrade_level, count=e.count)
        for e in world.ordered_draw_entries
    )
    return ObservationSnapshot(
        summary=base.summary,
        player=base.player,
        combat=CombatView(
            turn_number=base.combat.turn_number,
            round_number=base.combat.round_number,
            hand=base.combat.hand,
            draw_pile=draw_entries,
            discard_pile=base.combat.discard_pile,
            exhaust_pile=base.combat.exhaust_pile,
            allies=base.combat.allies,
            enemies=base.combat.enemies,
        ),
        map=base.map,
        choices=base.choices,
    )


def create_visible_mutation() -> ObservationSnapshot:
    base = create_visible_base()
    player = base.player
    return ObservationSnapshot(
        summary=base.summary,
        player=PlayerState(
            character_id=player.character_id,
            hp=63,
            max_hp=player.max_hp,
            block=player.block,
            energy=player.energy,
            max_energy=player.max_energy,
            stars=player.stars,
            orb_slots=player.orb_slots,
            arrow_slots=player.arrow_slots,
            available_arrows=player.available_arrows,
            gold=player.gold,
            potion_slots=player.potion_slots,
            powers=player.powers,
            relics=player.relics,
            orbs=player.orbs,
            master_deck=player.master_deck,
        ),
        combat=base.combat,
        map=base.map,
        choices=base.choices,
    )
