"""Versioned, deterministic observation protocol (schema v3).

This module is the Python half of the strict POMDP boundary. Only fields listed
in ``schemas/observation_v3.json`` exist here. Hidden state (RNG, seeds, draw
order, unrevealed events/drops, future intents) has no representation at all.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Iterable

from .protocol import pack_frame, unpack_frame


class ObservationFormatError(ValueError):
    """Raised when an observation violates the v2 protocol or its limits."""


class ScreenKind(IntEnum):
    COMBAT = 0
    MAP = 1
    EVENT = 2
    SHOP = 3
    REWARD = 4
    REST_SITE = 5
    CARD_SELECT = 6
    GAME_OVER = 7


class RunOutcome(IntEnum):
    NONE = 0
    VICTORY = 1
    DEFEAT = 2
    ABANDONED = 3


class CardCostKind(IntEnum):
    NORMAL = 0
    X = 1
    UNPLAYABLE = 2


class CardTargetKind(IntEnum):
    NONE = 0
    ENEMY = 1
    ALLY = 2
    SELF = 3
    ALL_ENEMIES = 4
    ALL_ALLIES = 5
    OTHER = 6
    ANY_PLAYER = 7


class VisibleIntentKind(IntEnum):
    UNKNOWN = 0
    ATTACK = 1
    DEFEND = 2
    BUFF = 3
    DEBUFF = 4
    ESCAPE = 5
    HEAL = 6
    SUMMON = 7
    SLEEP = 8
    STUN = 9
    STATUS_CARD = 10
    DEATH_BLOW = 11


class MapNodeKind(IntEnum):
    UNKNOWN = 0
    MONSTER = 1
    ELITE = 2
    BOSS = 3
    REST_SITE = 4
    SHOP = 5
    TREASURE = 6
    EVENT = 7
    ANCIENT = 8


class OptionKind(IntEnum):
    PROCEED = 0
    SKIP = 1
    LEAVE = 2
    EVENT_OPTION = 3
    CARD_REWARD = 4
    RELIC_REWARD = 5
    POTION_REWARD = 6
    GOLD_REWARD = 7
    SHOP_CARD = 8
    SHOP_RELIC = 9
    SHOP_POTION = 10
    SHOP_CARD_REMOVAL = 11
    REST_OPTION = 12
    CARD_SELECT_CHOICE = 13
    CONFIRM = 14
    MAP_CHOICE = 15


MAX_HAND_CARDS = 10
MAX_DRAW_ENTRIES = 256
MAX_DRAW_CARDS = 1024
MAX_PILE_CARDS = 256
MAX_ALLIES = 8
MAX_ENEMIES = 12
MAX_POWERS = 64
MAX_POTIONS = 12
MAX_ORBS = 10
MAX_RELICS = 64
MAX_MAP_NODES = 128
MAX_MAP_EDGES = 512
MAX_CHOICES = 64
MAX_TARGET_PREVIEWS = 120
MAX_PARENT_ITEMS = 16
NO_MAP_NODE = 0xFFFF


@dataclass(frozen=True)
class SummaryState:
    screen_kind: int = ScreenKind.COMBAT
    act_index: int = 0
    ascension_level: int = 0
    run_outcome: int = RunOutcome.NONE
    act_floor: int = 0
    total_floor: int = 0
    context_id: int = 0
    select_min: int = 0
    select_max: int = 0
    selected_count: int = 0
    player_count: int = 1
    boss_encounter_id: int = 0
    second_boss_encounter_id: int = 0
    shop_removal_count: int = 0
    shop_removal_price: int = 0
    act_combats_done: int = 0
    act_elites_done: int = 0
    last_elite_id: int = 0
    history_room_steps: int = 0
    history_last_action: int = 0
    history_declined_rewards: int = 0


@dataclass(frozen=True)
class PotionToken:
    potion_id: int = 0
    target_kind: int = CardTargetKind.NONE
    usable: int = 0
    discardable: int = 0


@dataclass(frozen=True)
class OrbToken:
    orb_id: int
    passive_value: int
    evoke_value: int


@dataclass(frozen=True)
class PlayerState:
    character_id: int = 0
    hp: int = 0
    max_hp: int = 0
    block: int = 0
    energy: int = 0
    max_energy: int = 0
    stars: int = 0
    orb_slots: int = 0
    arrow_slots: int = 0
    available_arrows: int = 0
    gold: int = 0
    potion_slots: tuple[PotionToken, ...] = ()
    powers: tuple["PowerToken", ...] = ()
    relics: tuple["RelicToken", ...] = ()
    orbs: tuple[OrbToken, ...] = ()
    master_deck: tuple["CardToken", ...] = ()


@dataclass(frozen=True)
class CombatView:
    turn_number: int = 0
    round_number: int = 0
    hand: tuple["CardToken", ...] = ()
    draw_pile: tuple["DrawPileEntry", ...] = ()
    discard_pile: tuple["CardToken", ...] = ()
    exhaust_pile: tuple["CardToken", ...] = ()
    allies: tuple["AllyToken", ...] = ()
    enemies: tuple["EnemyToken", ...] = ()
    target_previews: tuple["HandTargetPreview", ...] = ()


@dataclass(frozen=True)
class MapState:
    nodes: tuple["MapNodeToken", ...] = ()
    edges: tuple["MapEdge", ...] = ()
    current_node: int = NO_MAP_NODE


@dataclass(frozen=True)
class ChoiceState:
    options: tuple["OptionToken", ...] = ()
    parent_screen_kind: int = ScreenKind.COMBAT
    parent_item_ids: tuple[int, ...] = ()


@dataclass(frozen=True)
class PowerToken:
    power_id: int
    amount: int
    display_amount: int


@dataclass(frozen=True)
class RelicToken:
    relic_id: int
    stack_count: int
    counter: int
    used_up: int
    trigger_armed: int = 0


@dataclass(frozen=True)
class CardToken:
    card_id: int
    upgrade_level: int
    cost_kind: int
    cost: int
    target_kind: int
    playable: int
    preview_damage: int
    preview_block: int
    preview_hits: int
    flags: int
    enchantment_id: int
    affliction_id: int


@dataclass(frozen=True)
class DrawPileEntry:
    card_id: int
    upgrade_level: int
    count: int


@dataclass(frozen=True)
class VisibleIntent:
    kind: int
    damage: int
    hits: int
    block: int
    intent_flags: int = 0


@dataclass(frozen=True)
class AllyToken:
    monster_id: int
    is_player: int
    hp: int
    max_hp: int
    block: int
    powers: tuple[PowerToken, ...]


@dataclass(frozen=True)
class EnemyToken:
    monster_id: int
    hp: int
    max_hp: int
    block: int
    powers: tuple[PowerToken, ...]
    visible_intent: VisibleIntent
    passive_turn_damage: int = 0
    passive_lethal: int = 0


@dataclass(frozen=True)
class HandTargetPreview:
    hand_slot: int
    enemy_slot: int
    damage: int
    lethal: int = 0


@dataclass(frozen=True)
class MapNodeToken:
    col: int
    row: int
    kind: int
    visited: int


@dataclass(frozen=True)
class MapEdge:
    from_local: int
    to_local: int


@dataclass(frozen=True)
class OptionToken:
    option_kind: int
    entity_id: int
    upgrade_level: int
    price: int
    enabled: int
    amount: int
    selected: int = 0
    enchantment_id: int = 0
    option_flags: int = 0
    preview_cost_delta: int = 0
    preview_damage_delta: int = 0
    preview_block_delta: int = 0


@dataclass(frozen=True)
class ObservationSnapshot:
    summary: SummaryState = field(default_factory=SummaryState)
    player: PlayerState = field(default_factory=PlayerState)
    combat: CombatView = field(default_factory=CombatView)
    map: MapState = field(default_factory=MapState)
    choices: ChoiceState = field(default_factory=ChoiceState)


# ---------------------------------------------------------------------------
# Validation and canonicalization
# ---------------------------------------------------------------------------

def _require_int(value: object, low: int, high: int, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ObservationFormatError(f"{path} must be an integer")
    if value < low or value > high:
        raise ObservationFormatError(f"{path} out of range [{low}, {high}]: {value}")
    return int(value)


def _u8(value: object, path: str) -> int:
    return _require_int(value, 0, 0xFF, path)


def _i8(value: object, path: str) -> int:
    return _require_int(value, -0x80, 0x7F, path)


def _u16(value: object, path: str) -> int:
    return _require_int(value, 0, 0xFFFF, path)


def _i16(value: object, path: str) -> int:
    return _require_int(value, -0x8000, 0x7FFF, path)


def _u32(value: object, path: str) -> int:
    return _require_int(value, 0, 0xFFFFFFFF, path)


def _i32(value: object, path: str) -> int:
    return _require_int(value, -0x80000000, 0x7FFFFFFF, path)


def _flag(value: object, path: str) -> int:
    result = _u8(value, path)
    if result not in (0, 1):
        raise ObservationFormatError(f"{path} must be 0 or 1")
    return result


def _enum(enum_type: type[IntEnum], value: object, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ObservationFormatError(f"{path} must be an enum integer")
    try:
        return int(enum_type(value))
    except ValueError as exc:
        raise ObservationFormatError(f"{path} has an unknown enum value: {value}") from exc


def _list(value: object, path: str) -> tuple:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Iterable):
        raise ObservationFormatError(f"{path} must be a sequence")
    return tuple(value)


def _canonical_power(power: PowerToken, path: str) -> PowerToken:
    if power is None:
        raise ObservationFormatError(f"{path} is null")
    return PowerToken(
        power_id=_u16(power.power_id, f"{path}.power_id"),
        amount=_i32(power.amount, f"{path}.amount"),
        display_amount=_i32(power.display_amount, f"{path}.display_amount"),
    )


def _power_key(power: PowerToken) -> tuple[int, int, int]:
    return (power.power_id, power.amount, power.display_amount)


def _canonical_relic(relic: RelicToken, path: str) -> RelicToken:
    if relic is None:
        raise ObservationFormatError(f"{path} is null")
    return RelicToken(
        relic_id=_u16(relic.relic_id, f"{path}.relic_id"),
        stack_count=_i32(relic.stack_count, f"{path}.stack_count"),
        counter=_i32(relic.counter, f"{path}.counter"),
        used_up=_flag(relic.used_up, f"{path}.used_up"),
        trigger_armed=_flag(relic.trigger_armed, f"{path}.trigger_armed"),
    )


def _relic_key(relic: RelicToken) -> tuple[int, int, int, int, int]:
    return (relic.relic_id, relic.stack_count, relic.counter, relic.used_up, relic.trigger_armed)


def _canonical_card(card: CardToken, path: str) -> CardToken:
    if card is None:
        raise ObservationFormatError(f"{path} is null")
    return CardToken(
        card_id=_u16(card.card_id, f"{path}.card_id"),
        upgrade_level=_u8(card.upgrade_level, f"{path}.upgrade_level"),
        cost_kind=_enum(CardCostKind, card.cost_kind, f"{path}.cost_kind"),
        cost=_i16(card.cost, f"{path}.cost"),
        target_kind=_enum(CardTargetKind, card.target_kind, f"{path}.target_kind"),
        playable=_flag(card.playable, f"{path}.playable"),
        preview_damage=_i32(card.preview_damage, f"{path}.preview_damage"),
        preview_block=_i32(card.preview_block, f"{path}.preview_block"),
        preview_hits=_u8(card.preview_hits, f"{path}.preview_hits"),
        flags=_u32(card.flags, f"{path}.flags"),
        enchantment_id=_u16(card.enchantment_id, f"{path}.enchantment_id"),
        affliction_id=_u16(card.affliction_id, f"{path}.affliction_id"),
    )


def _card_key(card: CardToken) -> tuple[int, ...]:
    return (
        card.card_id,
        card.upgrade_level,
        int(card.cost_kind),
        card.cost,
        int(card.target_kind),
        card.playable,
        card.preview_damage,
        card.preview_block,
        card.preview_hits,
        card.flags,
        card.enchantment_id,
        card.affliction_id,
    )


def _canonical_draw_pile(entries: object) -> tuple[DrawPileEntry, ...]:
    raw = _list(entries, "combat.draw_pile")
    if len(raw) > MAX_DRAW_ENTRIES:
        raise ObservationFormatError("too many draw pile entries")
    counts: dict[tuple[int, int], int] = {}
    total = 0
    for index, entry in enumerate(raw):
        if entry is None:
            raise ObservationFormatError(f"combat.draw_pile[{index}] is null")
        card_id = _u16(entry.card_id, f"combat.draw_pile[{index}].card_id")
        upgrade = _u8(entry.upgrade_level, f"combat.draw_pile[{index}].upgrade_level")
        count = _u16(entry.count, f"combat.draw_pile[{index}].count")
        if count == 0:
            raise ObservationFormatError("draw pile entry count must be positive")
        total += count
        if total > MAX_DRAW_CARDS:
            raise ObservationFormatError("draw pile card count exceeds limit")
        key = (card_id, upgrade)
        next_count = counts.get(key, 0) + count
        if next_count > 0xFFFF:
            raise ObservationFormatError("draw pile entry count overflows u16")
        counts[key] = next_count
    if len(counts) > MAX_DRAW_ENTRIES:
        raise ObservationFormatError("canonical draw pile entries exceed limit")
    return tuple(
        DrawPileEntry(card_id=card_id, upgrade_level=upgrade, count=counts[(card_id, upgrade)])
        for card_id, upgrade in sorted(counts)
    )


def _canonical_intent(intent: VisibleIntent, path: str) -> VisibleIntent:
    if intent is None:
        raise ObservationFormatError(f"{path} is null")
    kind = _enum(VisibleIntentKind, intent.kind, f"{path}.kind")
    if kind == VisibleIntentKind.UNKNOWN:
        return VisibleIntent(kind=kind, damage=0, hits=0, block=0, intent_flags=0)
    raw_flags = _u16(intent.intent_flags, f"{path}.intent_flags")
    canonical_flags = (raw_flags & 0x0FFE) | (1 << int(kind))
    return VisibleIntent(
        kind=kind,
        damage=_i32(intent.damage, f"{path}.damage"),
        hits=_u8(intent.hits, f"{path}.hits"),
        block=_i32(intent.block, f"{path}.block"),
        intent_flags=canonical_flags,
    )


def _canonical_potion(potion: PotionToken, path: str) -> PotionToken:
    if potion is None:
        raise ObservationFormatError(f"{path} is null")
    potion_id = _u16(potion.potion_id, f"{path}.potion_id")
    target_kind = _enum(CardTargetKind, potion.target_kind, f"{path}.target_kind")
    usable = _flag(potion.usable, f"{path}.usable")
    discardable = _flag(potion.discardable, f"{path}.discardable")
    if potion_id == 0:
        return PotionToken(potion_id=0, target_kind=CardTargetKind.NONE, usable=0, discardable=0)
    return PotionToken(
        potion_id=potion_id,
        target_kind=target_kind,
        usable=usable,
        discardable=discardable,
    )


def _canonical_orb(orb: OrbToken, path: str) -> OrbToken:
    if orb is None:
        raise ObservationFormatError(f"{path} is null")
    return OrbToken(
        orb_id=_u16(orb.orb_id, f"{path}.orb_id"),
        passive_value=_i32(orb.passive_value, f"{path}.passive_value"),
        evoke_value=_i32(orb.evoke_value, f"{path}.evoke_value"),
    )


def _canonical_ally(ally: AllyToken, path: str) -> AllyToken:
    if ally is None:
        raise ObservationFormatError(f"{path} is null")
    powers_raw = _list(ally.powers, f"{path}.powers")
    if len(powers_raw) > MAX_POWERS:
        raise ObservationFormatError("too many ally powers")
    powers = tuple(sorted(
        (_canonical_power(p, f"{path}.powers[{i}]") for i, p in enumerate(powers_raw)),
        key=_power_key,
    ))
    return AllyToken(
        monster_id=_u16(ally.monster_id, f"{path}.monster_id"),
        is_player=_flag(ally.is_player, f"{path}.is_player"),
        hp=_i32(ally.hp, f"{path}.hp"),
        max_hp=_i32(ally.max_hp, f"{path}.max_hp"),
        block=_i32(ally.block, f"{path}.block"),
        powers=powers,
    )


def _canonical_enemy(enemy: EnemyToken, path: str) -> EnemyToken:
    if enemy is None:
        raise ObservationFormatError(f"{path} is null")
    powers_raw = _list(enemy.powers, f"{path}.powers")
    if len(powers_raw) > MAX_POWERS:
        raise ObservationFormatError("too many enemy powers")
    powers = tuple(sorted(
        (_canonical_power(p, f"{path}.powers[{i}]") for i, p in enumerate(powers_raw)),
        key=_power_key,
    ))
    return EnemyToken(
        monster_id=_u16(enemy.monster_id, f"{path}.monster_id"),
        hp=_i32(enemy.hp, f"{path}.hp"),
        max_hp=_i32(enemy.max_hp, f"{path}.max_hp"),
        block=_i32(enemy.block, f"{path}.block"),
        powers=powers,
        visible_intent=_canonical_intent(enemy.visible_intent, f"{path}.visible_intent"),
        passive_turn_damage=_i32(enemy.passive_turn_damage, f"{path}.passive_turn_damage"),
        passive_lethal=_flag(enemy.passive_lethal, f"{path}.passive_lethal"),
    )


def _canonical_target_previews(raw_previews: object) -> tuple[HandTargetPreview, ...]:
    raw = _list(raw_previews, "combat.target_previews")
    if len(raw) > MAX_TARGET_PREVIEWS:
        raise ObservationFormatError("too many target previews")
    items: list[HandTargetPreview] = []
    for idx, tp in enumerate(raw):
        if tp is None:
            raise ObservationFormatError(f"combat.target_previews[{idx}] is null")
        hs = _u8(tp.hand_slot, f"combat.target_previews[{idx}].hand_slot")
        es = _u8(tp.enemy_slot, f"combat.target_previews[{idx}].enemy_slot")
        if hs >= MAX_HAND_CARDS or es >= MAX_ENEMIES:
            raise ObservationFormatError("target preview slot out of range")
        items.append(
            HandTargetPreview(
                hand_slot=hs,
                enemy_slot=es,
                damage=_i32(tp.damage, f"combat.target_previews[{idx}].damage"),
                lethal=_flag(tp.lethal, f"combat.target_previews[{idx}].lethal"),
            )
        )
    items.sort(key=lambda t: (t.hand_slot, t.enemy_slot, t.damage, t.lethal))
    return tuple(items)


def _canonical_map(map_state: MapState) -> tuple[MapState, list[int]]:
    if map_state is None:
        raise ObservationFormatError("map section is null")
    raw_nodes = _list(map_state.nodes, "map.nodes")
    raw_edges = _list(map_state.edges, "map.edges")
    if len(raw_nodes) > MAX_MAP_NODES or len(raw_edges) > MAX_MAP_EDGES:
        raise ObservationFormatError("map exceeds limits")

    cloned_nodes: list[MapNodeToken] = []
    coordinates: set[tuple[int, int]] = set()
    for index, node in enumerate(raw_nodes):
        if node is None:
            raise ObservationFormatError(f"map.nodes[{index}] is null")
        col = _u8(node.col, f"map.nodes[{index}].col")
        row = _u8(node.row, f"map.nodes[{index}].row")
        kind = _enum(MapNodeKind, node.kind, f"map.nodes[{index}].kind")
        visited = _flag(node.visited, f"map.nodes[{index}].visited")
        if (col, row) in coordinates:
            raise ObservationFormatError("duplicate map node coordinates")
        coordinates.add((col, row))
        cloned_nodes.append(MapNodeToken(col=col, row=row, kind=kind, visited=visited))

    order = sorted(
        range(len(cloned_nodes)),
        key=lambda i: (cloned_nodes[i].row, cloned_nodes[i].col,
                       int(cloned_nodes[i].kind), cloned_nodes[i].visited),
    )
    old_to_new = [0] * len(cloned_nodes)
    nodes: list[MapNodeToken] = []
    for new_index, old_index in enumerate(order):
        old_to_new[old_index] = new_index
        nodes.append(cloned_nodes[old_index])

    edges_set: set[tuple[int, int]] = set()
    for index, edge in enumerate(raw_edges):
        if edge is None:
            raise ObservationFormatError(f"map.edges[{index}] is null")
        from_local = _u16(edge.from_local, f"map.edges[{index}].from_local")
        to_local = _u16(edge.to_local, f"map.edges[{index}].to_local")
        if from_local >= len(cloned_nodes) or to_local >= len(cloned_nodes):
            raise ObservationFormatError("map edge references an invalid local node")
        edges_set.add((old_to_new[from_local], old_to_new[to_local]))

    edges = tuple(
        MapEdge(from_local=src, to_local=dst) for src, dst in sorted(edges_set)
    )

    current = _u16(map_state.current_node, "map.current_node")
    if current == NO_MAP_NODE:
        canonical_current = NO_MAP_NODE
    else:
        if current >= len(cloned_nodes):
            raise ObservationFormatError("current map node is out of range")
        canonical_current = old_to_new[current]

    return MapState(nodes=tuple(nodes), edges=edges, current_node=canonical_current), old_to_new


def _canonical_choices(choices: ChoiceState, map_old_to_new: list[int]) -> ChoiceState:
    if choices is None:
        raise ObservationFormatError("choices section is null")
    raw = _list(choices.options, "choices.options")
    if len(raw) > MAX_CHOICES:
        raise ObservationFormatError("too many choice options")
    options: list[OptionToken] = []
    for index, option in enumerate(raw):
        if option is None:
            raise ObservationFormatError(f"choices.options[{index}] is null")
        path = f"choices.options[{index}]"
        kind = _enum(OptionKind, option.option_kind, f"{path}.option_kind")
        amount = _i32(option.amount, f"{path}.amount")
        if kind == OptionKind.MAP_CHOICE and map_old_to_new:
            if amount < 0 or amount >= len(map_old_to_new):
                raise ObservationFormatError("MapChoice option references an invalid map node")
            amount = map_old_to_new[amount]
        options.append(OptionToken(
            option_kind=kind,
            entity_id=_u16(option.entity_id, f"{path}.entity_id"),
            upgrade_level=_u8(option.upgrade_level, f"{path}.upgrade_level"),
            price=_i32(option.price, f"{path}.price"),
            enabled=_flag(option.enabled, f"{path}.enabled"),
            amount=amount,
            selected=_flag(option.selected, f"{path}.selected"),
            enchantment_id=_u16(option.enchantment_id, f"{path}.enchantment_id"),
            option_flags=_u32(option.option_flags, f"{path}.option_flags"),
            preview_cost_delta=_i8(option.preview_cost_delta, f"{path}.preview_cost_delta"),
            preview_damage_delta=_i16(option.preview_damage_delta, f"{path}.preview_damage_delta"),
            preview_block_delta=_i16(option.preview_block_delta, f"{path}.preview_block_delta"),
        ))
    parent_screen = _enum(ScreenKind, choices.parent_screen_kind, "choices.parent_screen_kind")
    parent_raw = _list(choices.parent_item_ids, "choices.parent_item_ids")
    if len(parent_raw) > MAX_PARENT_ITEMS:
        raise ObservationFormatError("too many parent item ids")
    parent_items = tuple(
        sorted(_u16(pid, f"choices.parent_item_ids[{i}]") for i, pid in enumerate(parent_raw))
    )
    return ChoiceState(
        options=tuple(options),
        parent_screen_kind=parent_screen,
        parent_item_ids=parent_items,
    )


def canonicalize(obs: ObservationSnapshot) -> ObservationSnapshot:
    """Return a canonical copy; the input is never mutated."""
    if not isinstance(obs, ObservationSnapshot):
        raise ObservationFormatError("expected ObservationSnapshot")
    summary = obs.summary
    player = obs.player
    combat = obs.combat
    if summary is None or player is None or combat is None:
        raise ObservationFormatError("observation sections are required")

    canonical_summary = SummaryState(
        screen_kind=_enum(ScreenKind, summary.screen_kind, "summary.screen_kind"),
        act_index=_u8(summary.act_index, "summary.act_index"),
        ascension_level=_u8(summary.ascension_level, "summary.ascension_level"),
        run_outcome=_enum(RunOutcome, summary.run_outcome, "summary.run_outcome"),
        act_floor=_u16(summary.act_floor, "summary.act_floor"),
        total_floor=_u16(summary.total_floor, "summary.total_floor"),
        context_id=_u16(summary.context_id, "summary.context_id"),
        select_min=_u8(summary.select_min, "summary.select_min"),
        select_max=_u8(summary.select_max, "summary.select_max"),
        selected_count=_u8(summary.selected_count, "summary.selected_count"),
        player_count=_u8(summary.player_count, "summary.player_count"),
        boss_encounter_id=_u16(summary.boss_encounter_id, "summary.boss_encounter_id"),
        second_boss_encounter_id=_u16(
            summary.second_boss_encounter_id, "summary.second_boss_encounter_id"
        ),
        shop_removal_count=_u8(summary.shop_removal_count, "summary.shop_removal_count"),
        shop_removal_price=_u16(summary.shop_removal_price, "summary.shop_removal_price"),
        act_combats_done=_u8(summary.act_combats_done, "summary.act_combats_done"),
        act_elites_done=_u8(summary.act_elites_done, "summary.act_elites_done"),
        last_elite_id=_u16(summary.last_elite_id, "summary.last_elite_id"),
        history_room_steps=_u16(summary.history_room_steps, "summary.history_room_steps"),
        history_last_action=_u16(summary.history_last_action, "summary.history_last_action"),
        history_declined_rewards=_u8(
            summary.history_declined_rewards, "summary.history_declined_rewards"
        ),
    )

    potions_raw = _list(player.potion_slots, "player.potion_slots")
    if len(potions_raw) > MAX_POTIONS:
        raise ObservationFormatError("too many potion slots")
    potion_slots = tuple(
        _canonical_potion(p, f"player.potion_slots[{i}]") for i, p in enumerate(potions_raw)
    )

    powers_raw = _list(player.powers, "player.powers")
    if len(powers_raw) > MAX_POWERS:
        raise ObservationFormatError("too many player powers")
    powers = tuple(sorted(
        (_canonical_power(p, f"player.powers[{i}]") for i, p in enumerate(powers_raw)),
        key=_power_key,
    ))

    relics_raw = _list(player.relics, "player.relics")
    if len(relics_raw) > MAX_RELICS:
        raise ObservationFormatError("too many relics")
    relics = tuple(sorted(
        (_canonical_relic(r, f"player.relics[{i}]") for i, r in enumerate(relics_raw)),
        key=_relic_key,
    ))

    orbs_raw = _list(player.orbs, "player.orbs")
    if len(orbs_raw) > MAX_ORBS:
        raise ObservationFormatError("too many orbs")
    orbs = tuple(_canonical_orb(o, f"player.orbs[{i}]") for i, o in enumerate(orbs_raw))

    master_deck_raw = _list(player.master_deck, "player.master_deck")
    if len(master_deck_raw) > MAX_PILE_CARDS:
        raise ObservationFormatError("master deck exceeds card limit")
    master_deck = tuple(sorted(
        (_canonical_card(c, f"player.master_deck[{i}]") for i, c in enumerate(master_deck_raw)),
        key=_card_key,
    ))

    canonical_player = PlayerState(
        character_id=_u16(player.character_id, "player.character_id"),
        hp=_i32(player.hp, "player.hp"),
        max_hp=_i32(player.max_hp, "player.max_hp"),
        block=_i32(player.block, "player.block"),
        energy=_i32(player.energy, "player.energy"),
        max_energy=_i32(player.max_energy, "player.max_energy"),
        stars=_i32(player.stars, "player.stars"),
        orb_slots=_u8(player.orb_slots, "player.orb_slots"),
        arrow_slots=_u8(player.arrow_slots, "player.arrow_slots"),
        available_arrows=_u8(player.available_arrows, "player.available_arrows"),
        gold=_i32(player.gold, "player.gold"),
        potion_slots=potion_slots,
        powers=powers,
        relics=relics,
        orbs=orbs,
        master_deck=master_deck,
    )

    hand_raw = _list(combat.hand, "combat.hand")
    discard_raw = _list(combat.discard_pile, "combat.discard_pile")
    exhaust_raw = _list(combat.exhaust_pile, "combat.exhaust_pile")
    allies_raw = _list(combat.allies, "combat.allies")
    enemies_raw = _list(combat.enemies, "combat.enemies")
    if len(hand_raw) > MAX_HAND_CARDS:
        raise ObservationFormatError("too many hand cards")
    if len(discard_raw) > MAX_PILE_CARDS or len(exhaust_raw) > MAX_PILE_CARDS:
        raise ObservationFormatError("pile exceeds card limit")
    if len(allies_raw) > MAX_ALLIES:
        raise ObservationFormatError("too many allies")
    if len(enemies_raw) > MAX_ENEMIES:
        raise ObservationFormatError("too many enemies")

    hand = tuple(_canonical_card(c, f"combat.hand[{i}]") for i, c in enumerate(hand_raw))
    discard = tuple(sorted(
        (_canonical_card(c, f"combat.discard_pile[{i}]") for i, c in enumerate(discard_raw)),
        key=_card_key,
    ))
    exhaust = tuple(sorted(
        (_canonical_card(c, f"combat.exhaust_pile[{i}]") for i, c in enumerate(exhaust_raw)),
        key=_card_key,
    ))
    allies = tuple(_canonical_ally(a, f"combat.allies[{i}]") for i, a in enumerate(allies_raw))
    enemies = tuple(_canonical_enemy(e, f"combat.enemies[{i}]") for i, e in enumerate(enemies_raw))

    canonical_combat = CombatView(
        turn_number=_i32(combat.turn_number, "combat.turn_number"),
        round_number=_i32(combat.round_number, "combat.round_number"),
        hand=hand,
        draw_pile=_canonical_draw_pile(combat.draw_pile),
        discard_pile=discard,
        exhaust_pile=exhaust,
        allies=allies,
        enemies=enemies,
        target_previews=_canonical_target_previews(combat.target_previews),
    )

    canonical_map, old_to_new = _canonical_map(obs.map)
    return ObservationSnapshot(
        summary=canonical_summary,
        player=canonical_player,
        combat=canonical_combat,
        map=canonical_map,
        choices=_canonical_choices(obs.choices, old_to_new),
    )


# ---------------------------------------------------------------------------
# Binary encoding / decoding
# ---------------------------------------------------------------------------

_U8 = struct.Struct("<B")
_I8 = struct.Struct("<b")
_U16 = struct.Struct("<H")
_I16 = struct.Struct("<h")
_U32 = struct.Struct("<I")
_I32 = struct.Struct("<i")


class _Writer:
    __slots__ = ("buf",)

    def __init__(self) -> None:
        self.buf = bytearray()

    def u8(self, value: int) -> None:
        self.buf += _U8.pack(value)

    def i8(self, value: int) -> None:
        self.buf += _I8.pack(value)

    def u16(self, value: int) -> None:
        self.buf += _U16.pack(value)

    def i16(self, value: int) -> None:
        self.buf += _I16.pack(value)

    def u32(self, value: int) -> None:
        self.buf += _U32.pack(value)

    def i32(self, value: int) -> None:
        self.buf += _I32.pack(value)


class _Reader:
    __slots__ = ("data", "offset")

    def __init__(self, data: bytes) -> None:
        self.data = data
        self.offset = 0

    def _take(self, fmt: struct.Struct) -> int:
        end = self.offset + fmt.size
        if end > len(self.data):
            raise ObservationFormatError("truncated observation payload")
        value = fmt.unpack_from(self.data, self.offset)[0]
        self.offset = end
        return int(value)

    def u8(self) -> int:
        return self._take(_U8)

    def i8(self) -> int:
        return self._take(_I8)

    def u16(self) -> int:
        return self._take(_U16)

    def i16(self) -> int:
        return self._take(_I16)

    def u32(self) -> int:
        return self._take(_U32)

    def i32(self) -> int:
        return self._take(_I32)

    @property
    def remaining(self) -> int:
        return len(self.data) - self.offset


def _write_power(w: _Writer, p: PowerToken) -> None:
    w.u16(p.power_id)
    w.i32(p.amount)
    w.i32(p.display_amount)


def _write_card(w: _Writer, c: CardToken) -> None:
    w.u16(c.card_id)
    w.u8(c.upgrade_level)
    w.u8(int(c.cost_kind))
    w.i16(c.cost)
    w.u8(int(c.target_kind))
    w.u8(c.playable)
    w.i32(c.preview_damage)
    w.i32(c.preview_block)
    w.u8(c.preview_hits)
    w.u32(c.flags)
    w.u16(c.enchantment_id)
    w.u16(c.affliction_id)


def encode_observation(obs: ObservationSnapshot) -> bytes:
    """Canonicalize then encode a complete little-endian S2RL frame."""
    c = canonicalize(obs)
    w = _Writer()

    # Summary
    w.u8(int(c.summary.screen_kind))
    w.u8(c.summary.act_index)
    w.u8(c.summary.ascension_level)
    w.u8(int(c.summary.run_outcome))
    w.u16(c.summary.act_floor)
    w.u16(c.summary.total_floor)
    w.u16(c.summary.context_id)
    w.u8(c.summary.select_min)
    w.u8(c.summary.select_max)
    w.u8(c.summary.selected_count)
    w.u8(c.summary.player_count)
    w.u16(c.summary.boss_encounter_id)
    w.u16(c.summary.second_boss_encounter_id)
    w.u8(c.summary.shop_removal_count)
    w.u16(c.summary.shop_removal_price)
    w.u8(c.summary.act_combats_done)
    w.u8(c.summary.act_elites_done)
    w.u16(c.summary.last_elite_id)
    w.u16(c.summary.history_room_steps)
    w.u16(c.summary.history_last_action)
    w.u8(c.summary.history_declined_rewards)

    # Player
    p = c.player
    w.u16(p.character_id)
    w.i32(p.hp)
    w.i32(p.max_hp)
    w.i32(p.block)
    w.i32(p.energy)
    w.i32(p.max_energy)
    w.i32(p.stars)
    w.u8(p.orb_slots)
    w.u8(p.arrow_slots)
    w.u8(p.available_arrows)
    w.i32(p.gold)
    w.u16(len(p.potion_slots))
    for potion in p.potion_slots:
        w.u16(potion.potion_id)
        w.u8(int(potion.target_kind))
        w.u8(potion.usable)
        w.u8(potion.discardable)
    w.u16(len(p.powers))
    for power in p.powers:
        _write_power(w, power)
    w.u16(len(p.relics))
    for relic in p.relics:
        w.u16(relic.relic_id)
        w.i32(relic.stack_count)
        w.i32(relic.counter)
        w.u8(relic.used_up)
        w.u8(relic.trigger_armed)
    w.u16(len(p.orbs))
    for orb in p.orbs:
        w.u16(orb.orb_id)
        w.i32(orb.passive_value)
        w.i32(orb.evoke_value)
    w.u16(len(p.master_deck))
    for card in p.master_deck:
        _write_card(w, card)

    # Combat
    cb = c.combat
    w.i32(cb.turn_number)
    w.i32(cb.round_number)
    w.u16(len(cb.hand))
    for card in cb.hand:
        _write_card(w, card)
    w.u16(len(cb.draw_pile))
    for entry in cb.draw_pile:
        w.u16(entry.card_id)
        w.u8(entry.upgrade_level)
        w.u16(entry.count)
    w.u16(len(cb.discard_pile))
    for card in cb.discard_pile:
        _write_card(w, card)
    w.u16(len(cb.exhaust_pile))
    for card in cb.exhaust_pile:
        _write_card(w, card)
    w.u16(len(cb.allies))
    for ally in cb.allies:
        w.u16(ally.monster_id)
        w.u8(ally.is_player)
        w.i32(ally.hp)
        w.i32(ally.max_hp)
        w.i32(ally.block)
        w.u16(len(ally.powers))
        for power in ally.powers:
            _write_power(w, power)
    w.u16(len(cb.enemies))
    for enemy in cb.enemies:
        w.u16(enemy.monster_id)
        w.i32(enemy.hp)
        w.i32(enemy.max_hp)
        w.i32(enemy.block)
        w.u16(len(enemy.powers))
        for power in enemy.powers:
            _write_power(w, power)
        intent = enemy.visible_intent
        w.u8(int(intent.kind))
        w.i32(intent.damage)
        w.u8(intent.hits)
        w.i32(intent.block)
        w.u16(intent.intent_flags)
        w.i32(enemy.passive_turn_damage)
        w.u8(enemy.passive_lethal)
    w.u16(len(cb.target_previews))
    for tp in cb.target_previews:
        w.u8(tp.hand_slot)
        w.u8(tp.enemy_slot)
        w.i32(tp.damage)
        w.u8(tp.lethal)

    # Map
    m = c.map
    w.u16(len(m.nodes))
    for node in m.nodes:
        w.u8(node.col)
        w.u8(node.row)
        w.u8(int(node.kind))
        w.u8(node.visited)
    w.u16(len(m.edges))
    for edge in m.edges:
        w.u16(edge.from_local)
        w.u16(edge.to_local)
    w.u16(m.current_node)

    # Choices
    w.u16(len(c.choices.options))
    for option in c.choices.options:
        w.u8(int(option.option_kind))
        w.u16(option.entity_id)
        w.u8(option.upgrade_level)
        w.i32(option.price)
        w.u8(option.enabled)
        w.i32(option.amount)
        w.u8(option.selected)
        w.u16(option.enchantment_id)
        w.u32(option.option_flags)
        w.i8(option.preview_cost_delta)
        w.i16(option.preview_damage_delta)
        w.i16(option.preview_block_delta)
    w.u8(int(c.choices.parent_screen_kind))
    w.u16(len(c.choices.parent_item_ids))
    for pid in c.choices.parent_item_ids:
        w.u16(pid)

    return pack_frame(bytes(w.buf))


def _read_count(reader: _Reader, limit: int, name: str) -> int:
    count = reader.u16()
    if count > limit:
        raise ObservationFormatError(f"{name} count exceeds limit: {count}")
    return count


def _read_power(r: _Reader) -> PowerToken:
    return PowerToken(power_id=r.u16(), amount=r.i32(), display_amount=r.i32())


def _read_card(r: _Reader) -> CardToken:
    return CardToken(
        card_id=r.u16(),
        upgrade_level=r.u8(),
        cost_kind=r.u8(),
        cost=r.i16(),
        target_kind=r.u8(),
        playable=r.u8(),
        preview_damage=r.i32(),
        preview_block=r.i32(),
        preview_hits=r.u8(),
        flags=r.u32(),
        enchantment_id=r.u16(),
        affliction_id=r.u16(),
    )


def decode_observation(frame: bytes | bytearray | memoryview) -> ObservationSnapshot:
    """Decode and validate a complete S2RL frame into a canonical observation."""
    payload = unpack_frame(bytes(frame))
    r = _Reader(payload)

    summary = SummaryState(
        screen_kind=r.u8(),
        act_index=r.u8(),
        ascension_level=r.u8(),
        run_outcome=r.u8(),
        act_floor=r.u16(),
        total_floor=r.u16(),
        context_id=r.u16(),
        select_min=r.u8(),
        select_max=r.u8(),
        selected_count=r.u8(),
        player_count=r.u8(),
        boss_encounter_id=r.u16(),
        second_boss_encounter_id=r.u16(),
        shop_removal_count=r.u8(),
        shop_removal_price=r.u16(),
        act_combats_done=r.u8(),
        act_elites_done=r.u8(),
        last_elite_id=r.u16(),
        history_room_steps=r.u16(),
        history_last_action=r.u16(),
        history_declined_rewards=r.u8(),
    )

    character_id = r.u16()
    hp = r.i32()
    max_hp = r.i32()
    block = r.i32()
    energy = r.i32()
    max_energy = r.i32()
    stars = r.i32()
    orb_slots = r.u8()
    arrow_slots = r.u8()
    available_arrows = r.u8()
    gold = r.i32()
    potion_count = _read_count(r, MAX_POTIONS, "player.potion_slots")
    potion_slots = tuple(
        PotionToken(
            potion_id=r.u16(),
            target_kind=r.u8(),
            usable=r.u8(),
            discardable=r.u8(),
        )
        for _ in range(potion_count)
    )
    power_count = _read_count(r, MAX_POWERS, "player.powers")
    powers = tuple(_read_power(r) for _ in range(power_count))
    relic_count = _read_count(r, MAX_RELICS, "player.relics")
    relics = tuple(
        RelicToken(
            relic_id=r.u16(),
            stack_count=r.i32(),
            counter=r.i32(),
            used_up=r.u8(),
            trigger_armed=r.u8(),
        )
        for _ in range(relic_count)
    )
    orb_count = _read_count(r, MAX_ORBS, "player.orbs")
    orbs = tuple(
        OrbToken(orb_id=r.u16(), passive_value=r.i32(), evoke_value=r.i32())
        for _ in range(orb_count)
    )
    master_deck_count = _read_count(r, MAX_PILE_CARDS, "player.master_deck")
    master_deck = tuple(_read_card(r) for _ in range(master_deck_count))
    player = PlayerState(
        character_id=character_id,
        hp=hp,
        max_hp=max_hp,
        block=block,
        energy=energy,
        max_energy=max_energy,
        stars=stars,
        orb_slots=orb_slots,
        arrow_slots=arrow_slots,
        available_arrows=available_arrows,
        gold=gold,
        potion_slots=potion_slots,
        powers=powers,
        relics=relics,
        orbs=orbs,
        master_deck=master_deck,
    )

    turn_number = r.i32()
    round_number = r.i32()
    hand_count = _read_count(r, MAX_HAND_CARDS, "combat.hand")
    hand = tuple(_read_card(r) for _ in range(hand_count))
    draw_count = _read_count(r, MAX_DRAW_ENTRIES, "combat.draw_pile")
    draw_pile = tuple(
        DrawPileEntry(card_id=r.u16(), upgrade_level=r.u8(), count=r.u16())
        for _ in range(draw_count)
    )
    discard_count = _read_count(r, MAX_PILE_CARDS, "combat.discard_pile")
    discard = tuple(_read_card(r) for _ in range(discard_count))
    exhaust_count = _read_count(r, MAX_PILE_CARDS, "combat.exhaust_pile")
    exhaust = tuple(_read_card(r) for _ in range(exhaust_count))
    ally_count = _read_count(r, MAX_ALLIES, "combat.allies")
    allies: list[AllyToken] = []
    for _ in range(ally_count):
        monster_id = r.u16()
        is_player = r.u8()
        hp = r.i32()
        max_hp = r.i32()
        block = r.i32()
        ally_power_count = _read_count(r, MAX_POWERS, "ally.powers")
        ally_powers = tuple(_read_power(r) for _ in range(ally_power_count))
        allies.append(AllyToken(
            monster_id=monster_id,
            is_player=is_player,
            hp=hp,
            max_hp=max_hp,
            block=block,
            powers=ally_powers,
        ))
    enemy_count = _read_count(r, MAX_ENEMIES, "combat.enemies")
    enemies: list[EnemyToken] = []
    for _ in range(enemy_count):
        monster_id = r.u16()
        hp = r.i32()
        max_hp = r.i32()
        block = r.i32()
        enemy_power_count = _read_count(r, MAX_POWERS, "enemy.powers")
        enemy_powers = tuple(_read_power(r) for _ in range(enemy_power_count))
        intent = VisibleIntent(
            kind=r.u8(),
            damage=r.i32(),
            hits=r.u8(),
            block=r.i32(),
            intent_flags=r.u16(),
        )
        enemies.append(EnemyToken(
            monster_id=monster_id,
            hp=hp,
            max_hp=max_hp,
            block=block,
            powers=enemy_powers,
            visible_intent=intent,
            passive_turn_damage=r.i32(),
            passive_lethal=r.u8(),
        ))
    tp_count = _read_count(r, MAX_TARGET_PREVIEWS, "combat.target_previews")
    target_previews = tuple(
        HandTargetPreview(hand_slot=r.u8(), enemy_slot=r.u8(), damage=r.i32(), lethal=r.u8())
        for _ in range(tp_count)
    )
    combat = CombatView(
        turn_number=turn_number,
        round_number=round_number,
        hand=hand,
        draw_pile=draw_pile,
        discard_pile=discard,
        exhaust_pile=exhaust,
        allies=tuple(allies),
        enemies=tuple(enemies),
        target_previews=target_previews,
    )

    node_count = _read_count(r, MAX_MAP_NODES, "map.nodes")
    nodes = tuple(
        MapNodeToken(col=r.u8(), row=r.u8(), kind=r.u8(), visited=r.u8())
        for _ in range(node_count)
    )
    edge_count = _read_count(r, MAX_MAP_EDGES, "map.edges")
    edges = tuple(MapEdge(from_local=r.u16(), to_local=r.u16()) for _ in range(edge_count))
    map_state = MapState(nodes=nodes, edges=edges, current_node=r.u16())

    option_count = _read_count(r, MAX_CHOICES, "choices.options")
    options = tuple(
        OptionToken(
            option_kind=r.u8(),
            entity_id=r.u16(),
            upgrade_level=r.u8(),
            price=r.i32(),
            enabled=r.u8(),
            amount=r.i32(),
            selected=r.u8(),
            enchantment_id=r.u16(),
            option_flags=r.u32(),
            preview_cost_delta=r.i8(),
            preview_damage_delta=r.i16(),
            preview_block_delta=r.i16(),
        )
        for _ in range(option_count)
    )
    parent_screen_kind = r.u8()
    parent_item_count = _read_count(r, MAX_PARENT_ITEMS, "choices.parent_item_ids")
    parent_item_ids = tuple(r.u16() for _ in range(parent_item_count))
    choices = ChoiceState(
        options=options,
        parent_screen_kind=parent_screen_kind,
        parent_item_ids=parent_item_ids,
    )

    if r.remaining != 0:
        raise ObservationFormatError(f"unexpected trailing payload bytes: {r.remaining}")

    return canonicalize(ObservationSnapshot(
        summary=summary,
        player=player,
        combat=combat,
        map=map_state,
        choices=choices,
    ))
