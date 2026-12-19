"""Validation and deterministic canonicalization for ObservationSnapshot."""

from __future__ import annotations

from enum import IntEnum
from typing import Callable, Iterable, TypeVar

from .types import (
    AllyToken,
    CardCostKind,
    CardTargetKind,
    CardToken,
    ChoiceState,
    CombatView,
    DrawPileEntry,
    EnemyToken,
    HandTargetPreview,
    MAX_ALLIES,
    MAX_CHOICES,
    MAX_DRAW_CARDS,
    MAX_DRAW_ENTRIES,
    MAX_ENEMIES,
    MAX_HAND_CARDS,
    MAX_MAP_EDGES,
    MAX_MAP_NODES,
    MAX_ORBS,
    MAX_PARENT_ITEMS,
    MAX_PILE_CARDS,
    MAX_POTIONS,
    MAX_POWERS,
    MAX_RELICS,
    MAX_TARGET_PREVIEWS,
    MapEdge,
    MapNodeKind,
    MapNodeToken,
    MapState,
    NO_MAP_NODE,
    ObservationFormatError,
    ObservationSnapshot,
    OptionKind,
    OptionToken,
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

T = TypeVar("T")


def _int(value: object, low: int, high: int, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ObservationFormatError(f"{path} must be an integer")
    if value < low or value > high:
        raise ObservationFormatError(f"{path} out of range [{low}, {high}]: {value}")
    return int(value)


def _u8(v: object, p: str) -> int: return _int(v, 0, 0xFF, p)
def _i8(v: object, p: str) -> int: return _int(v, -0x80, 0x7F, p)
def _u16(v: object, p: str) -> int: return _int(v, 0, 0xFFFF, p)
def _i16(v: object, p: str) -> int: return _int(v, -0x8000, 0x7FFF, p)
def _u32(v: object, p: str) -> int: return _int(v, 0, 0xFFFFFFFF, p)
def _i32(v: object, p: str) -> int: return _int(v, -0x80000000, 0x7FFFFFFF, p)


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


def _not_null(obj: T | None, path: str) -> T:
    if obj is None:
        raise ObservationFormatError(f"{path} is null")
    return obj


def _seq(value: object, limit: int, path: str, limit_msg: str | None = None) -> tuple:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Iterable):
        raise ObservationFormatError(f"{path} must be a sequence")
    items = tuple(value)
    if len(items) > limit:
        raise ObservationFormatError(limit_msg or f"{path} exceeds limit {limit}")
    return items


def _canonical_seq(
    value: object,
    limit: int,
    path: str,
    item_fn: Callable[[object, str], T],
    sort_key: Callable[[T], tuple] | None = None,
    limit_msg: str | None = None,
) -> tuple[T, ...]:
    items = [item_fn(item, f"{path}[{i}]") for i, item in enumerate(_seq(value, limit, path, limit_msg))]
    if sort_key is not None:
        items.sort(key=sort_key)
    return tuple(items)


def _power_key(p: PowerToken) -> tuple[int, int, int]:
    return (p.power_id, p.amount, p.display_amount)


def _relic_key(r: RelicToken) -> tuple[int, int, int, int, int]:
    return (r.relic_id, r.stack_count, r.counter, r.used_up, r.trigger_armed)


def _card_key(c: CardToken) -> tuple[int, ...]:
    return (
        c.card_id, c.upgrade_level, int(c.cost_kind), c.cost, int(c.target_kind),
        c.playable, c.preview_damage, c.preview_block, c.preview_hits,
        c.flags, c.enchantment_id, c.affliction_id,
    )


def _canonical_power(power: PowerToken, path: str) -> PowerToken:
    p = _not_null(power, path)
    return PowerToken(
        power_id=_u16(p.power_id, f"{path}.power_id"),
        amount=_i32(p.amount, f"{path}.amount"),
        display_amount=_i32(p.display_amount, f"{path}.display_amount"),
    )


def _canonical_relic(relic: RelicToken, path: str) -> RelicToken:
    r = _not_null(relic, path)
    return RelicToken(
        relic_id=_u16(r.relic_id, f"{path}.relic_id"),
        stack_count=_i32(r.stack_count, f"{path}.stack_count"),
        counter=_i32(r.counter, f"{path}.counter"),
        used_up=_flag(r.used_up, f"{path}.used_up"),
        trigger_armed=_flag(r.trigger_armed, f"{path}.trigger_armed"),
    )


def _canonical_card(card: CardToken, path: str) -> CardToken:
    c = _not_null(card, path)
    return CardToken(
        card_id=_u16(c.card_id, f"{path}.card_id"),
        upgrade_level=_u8(c.upgrade_level, f"{path}.upgrade_level"),
        cost_kind=_enum(CardCostKind, c.cost_kind, f"{path}.cost_kind"),
        cost=_i16(c.cost, f"{path}.cost"),
        target_kind=_enum(CardTargetKind, c.target_kind, f"{path}.target_kind"),
        playable=_flag(c.playable, f"{path}.playable"),
        preview_damage=_i32(c.preview_damage, f"{path}.preview_damage"),
        preview_block=_i32(c.preview_block, f"{path}.preview_block"),
        preview_hits=_u8(c.preview_hits, f"{path}.preview_hits"),
        flags=_u32(c.flags, f"{path}.flags"),
        enchantment_id=_u16(c.enchantment_id, f"{path}.enchantment_id"),
        affliction_id=_u16(c.affliction_id, f"{path}.affliction_id"),
    )


def _canonical_potion(potion: PotionToken, path: str) -> PotionToken:
    p = _not_null(potion, path)
    potion_id = _u16(p.potion_id, f"{path}.potion_id")
    target_kind = _enum(CardTargetKind, p.target_kind, f"{path}.target_kind")
    usable = _flag(p.usable, f"{path}.usable")
    discardable = _flag(p.discardable, f"{path}.discardable")
    if potion_id == 0:
        return PotionToken(potion_id=0, target_kind=CardTargetKind.NONE, usable=0, discardable=0)
    return PotionToken(potion_id=potion_id, target_kind=target_kind, usable=usable, discardable=discardable)


def _canonical_orb(orb: OrbToken, path: str) -> OrbToken:
    o = _not_null(orb, path)
    return OrbToken(
        orb_id=_u16(o.orb_id, f"{path}.orb_id"),
        passive_value=_i32(o.passive_value, f"{path}.passive_value"),
        evoke_value=_i32(o.evoke_value, f"{path}.evoke_value"),
    )


def _canonical_intent(intent: VisibleIntent, path: str) -> VisibleIntent:
    it = _not_null(intent, path)
    kind = _enum(VisibleIntentKind, it.kind, f"{path}.kind")
    if kind == VisibleIntentKind.UNKNOWN:
        return VisibleIntent(kind=kind, damage=0, hits=0, block=0, intent_flags=0)
    canonical_flags = (_u16(it.intent_flags, f"{path}.intent_flags") & 0x0FFE) | (1 << int(kind))
    return VisibleIntent(
        kind=kind,
        damage=_i32(it.damage, f"{path}.damage"),
        hits=_u8(it.hits, f"{path}.hits"),
        block=_i32(it.block, f"{path}.block"),
        intent_flags=canonical_flags,
    )


def _canonical_draw_pile(entries: object) -> tuple[DrawPileEntry, ...]:
    raw = _seq(entries, MAX_DRAW_ENTRIES, "combat.draw_pile", "too many draw pile entries")
    counts: dict[tuple[int, int], int] = {}
    total = 0
    for i, entry in enumerate(raw):
        e = _not_null(entry, f"combat.draw_pile[{i}]")
        key = (_u16(e.card_id, f"combat.draw_pile[{i}].card_id"), _u8(e.upgrade_level, f"combat.draw_pile[{i}].upgrade_level"))
        count = _u16(e.count, f"combat.draw_pile[{i}].count")
        if count == 0:
            raise ObservationFormatError("draw pile entry count must be positive")
        total += count
        if total > MAX_DRAW_CARDS:
            raise ObservationFormatError("draw pile card count exceeds limit")
        next_count = counts.get(key, 0) + count
        if next_count > 0xFFFF:
            raise ObservationFormatError("draw pile entry count overflows u16")
        counts[key] = next_count
    return tuple(
        DrawPileEntry(card_id=cid, upgrade_level=upg, count=counts[(cid, upg)])
        for cid, upg in sorted(counts)
    )


def _canonical_ally(ally: AllyToken, path: str) -> AllyToken:
    a = _not_null(ally, path)
    return AllyToken(
        monster_id=_u16(a.monster_id, f"{path}.monster_id"),
        is_player=_flag(a.is_player, f"{path}.is_player"),
        hp=_i32(a.hp, f"{path}.hp"),
        max_hp=_i32(a.max_hp, f"{path}.max_hp"),
        block=_i32(a.block, f"{path}.block"),
        powers=_canonical_seq(a.powers, MAX_POWERS, f"{path}.powers", _canonical_power, _power_key),
    )


def _canonical_enemy(enemy: EnemyToken, path: str) -> EnemyToken:
    e = _not_null(enemy, path)
    vis = _canonical_intent(e.visible_intent, f"{path}.visible_intent")
    is_unknown = vis.kind == VisibleIntentKind.UNKNOWN
    return EnemyToken(
        monster_id=_u16(e.monster_id, f"{path}.monster_id"),
        hp=_i32(e.hp, f"{path}.hp"),
        max_hp=_i32(e.max_hp, f"{path}.max_hp"),
        block=_i32(e.block, f"{path}.block"),
        powers=_canonical_seq(e.powers, MAX_POWERS, f"{path}.powers", _canonical_power, _power_key),
        visible_intent=vis,
        passive_turn_damage=_i32(e.passive_turn_damage, f"{path}.passive_turn_damage"),
        passive_lethal=_flag(e.passive_lethal, f"{path}.passive_lethal"),
        forecast_damage=0 if is_unknown else max(0, _i32(e.forecast_damage, f"{path}.forecast_damage")),
        forecast_attack_pct=0 if is_unknown else min(100, _u8(e.forecast_attack_pct, f"{path}.forecast_attack_pct")),
        forecast_buff_pct=0 if is_unknown else min(100, _u8(e.forecast_buff_pct, f"{path}.forecast_buff_pct")),
        forecast_debuff_pct=0 if is_unknown else min(100, _u8(e.forecast_debuff_pct, f"{path}.forecast_debuff_pct")),
    )


def _canonical_target_preview(tp: HandTargetPreview, path: str) -> HandTargetPreview:
    item = _not_null(tp, path)
    hs = _u8(item.hand_slot, f"{path}.hand_slot")
    es = _u8(item.enemy_slot, f"{path}.enemy_slot")
    if hs >= MAX_HAND_CARDS or es >= MAX_ENEMIES:
        raise ObservationFormatError("target preview slot out of range")
    return HandTargetPreview(
        hand_slot=hs,
        enemy_slot=es,
        damage=_i32(item.damage, f"{path}.damage"),
        lethal=_flag(item.lethal, f"{path}.lethal"),
    )


def _canonical_map(map_state: MapState) -> tuple[MapState, list[int]]:
    ms = _not_null(map_state, "map")
    raw_nodes = _seq(ms.nodes, MAX_MAP_NODES, "map.nodes")
    raw_edges = _seq(ms.edges, MAX_MAP_EDGES, "map.edges")

    cloned: list[MapNodeToken] = []
    coords: set[tuple[int, int]] = set()
    for i, node in enumerate(raw_nodes):
        n = _not_null(node, f"map.nodes[{i}]")
        col = _u8(n.col, f"map.nodes[{i}].col")
        row = _u8(n.row, f"map.nodes[{i}].row")
        if (col, row) in coords:
            raise ObservationFormatError("duplicate map node coordinates")
        coords.add((col, row))
        cloned.append(MapNodeToken(
            col=col,
            row=row,
            kind=_enum(MapNodeKind, n.kind, f"map.nodes[{i}].kind"),
            visited=_flag(n.visited, f"map.nodes[{i}].visited"),
        ))

    order = sorted(range(len(cloned)), key=lambda i: (cloned[i].row, cloned[i].col, int(cloned[i].kind), cloned[i].visited))
    old_to_new = [0] * len(cloned)
    nodes = []
    for new_i, old_i in enumerate(order):
        old_to_new[old_i] = new_i
        nodes.append(cloned[old_i])

    edges_set: set[tuple[int, int]] = set()
    for i, edge in enumerate(raw_edges):
        e = _not_null(edge, f"map.edges[{i}]")
        src = _u16(e.from_local, f"map.edges[{i}].from_local")
        dst = _u16(e.to_local, f"map.edges[{i}].to_local")
        if src >= len(cloned) or dst >= len(cloned):
            raise ObservationFormatError("map edge references an invalid local node")
        edges_set.add((old_to_new[src], old_to_new[dst]))

    current = _u16(ms.current_node, "map.current_node")
    if current != NO_MAP_NODE:
        if current >= len(cloned):
            raise ObservationFormatError("current map node is out of range")
        current = old_to_new[current]

    return MapState(
        nodes=tuple(nodes),
        edges=tuple(MapEdge(from_local=s, to_local=d) for s, d in sorted(edges_set)),
        current_node=current,
    ), old_to_new


def _canonical_choices(choices: ChoiceState, map_old_to_new: list[int]) -> ChoiceState:
    ch = _not_null(choices, "choices")
    options: list[OptionToken] = []
    for i, option in enumerate(_seq(ch.options, MAX_CHOICES, "choices.options")):
        path = f"choices.options[{i}]"
        o = _not_null(option, path)
        kind = _enum(OptionKind, o.option_kind, f"{path}.option_kind")
        amount = _i32(o.amount, f"{path}.amount")
        if kind == OptionKind.MAP_CHOICE and map_old_to_new:
            if amount < 0 or amount >= len(map_old_to_new):
                raise ObservationFormatError("MapChoice option references an invalid map node")
            amount = map_old_to_new[amount]
        options.append(OptionToken(
            option_kind=kind,
            entity_id=_u16(o.entity_id, f"{path}.entity_id"),
            upgrade_level=_u8(o.upgrade_level, f"{path}.upgrade_level"),
            price=_i32(o.price, f"{path}.price"),
            enabled=_flag(o.enabled, f"{path}.enabled"),
            amount=amount,
            selected=_flag(o.selected, f"{path}.selected"),
            enchantment_id=_u16(o.enchantment_id, f"{path}.enchantment_id"),
            option_flags=_u32(o.option_flags, f"{path}.option_flags"),
            preview_cost_delta=_i8(o.preview_cost_delta, f"{path}.preview_cost_delta"),
            preview_damage_delta=_i16(o.preview_damage_delta, f"{path}.preview_damage_delta"),
            preview_block_delta=_i16(o.preview_block_delta, f"{path}.preview_block_delta"),
        ))
    parent_items = tuple(sorted(
        _u16(pid, f"choices.parent_item_ids[{i}]")
        for i, pid in enumerate(_seq(ch.parent_item_ids, MAX_PARENT_ITEMS, "choices.parent_item_ids"))
    ))
    return ChoiceState(
        options=tuple(options),
        parent_screen_kind=_enum(ScreenKind, ch.parent_screen_kind, "choices.parent_screen_kind"),
        parent_item_ids=parent_items,
    )


def _canonical_summary(summary: SummaryState) -> SummaryState:
    s = _not_null(summary, "summary")
    return SummaryState(
        screen_kind=_enum(ScreenKind, s.screen_kind, "summary.screen_kind"),
        act_index=_u8(s.act_index, "summary.act_index"),
        ascension_level=_u8(s.ascension_level, "summary.ascension_level"),
        run_outcome=_enum(RunOutcome, s.run_outcome, "summary.run_outcome"),
        act_floor=_u16(s.act_floor, "summary.act_floor"),
        total_floor=_u16(s.total_floor, "summary.total_floor"),
        context_id=_u16(s.context_id, "summary.context_id"),
        select_min=_u8(s.select_min, "summary.select_min"),
        select_max=_u8(s.select_max, "summary.select_max"),
        selected_count=_u8(s.selected_count, "summary.selected_count"),
        player_count=_u8(s.player_count, "summary.player_count"),
        boss_encounter_id=_u16(s.boss_encounter_id, "summary.boss_encounter_id"),
        second_boss_encounter_id=_u16(s.second_boss_encounter_id, "summary.second_boss_encounter_id"),
        shop_removal_count=_u8(s.shop_removal_count, "summary.shop_removal_count"),
        shop_removal_price=_u16(s.shop_removal_price, "summary.shop_removal_price"),
        act_combats_done=_u8(s.act_combats_done, "summary.act_combats_done"),
        act_elites_done=_u8(s.act_elites_done, "summary.act_elites_done"),
        last_elite_id=_u16(s.last_elite_id, "summary.last_elite_id"),
        history_room_steps=_u16(s.history_room_steps, "summary.history_room_steps"),
        history_last_action=_u16(s.history_last_action, "summary.history_last_action"),
        history_declined_rewards=_u8(s.history_declined_rewards, "summary.history_declined_rewards"),
    )


def _canonical_player(player: PlayerState) -> PlayerState:
    p = _not_null(player, "player")
    return PlayerState(
        character_id=_u16(p.character_id, "player.character_id"),
        hp=_i32(p.hp, "player.hp"),
        max_hp=_i32(p.max_hp, "player.max_hp"),
        block=_i32(p.block, "player.block"),
        energy=_i32(p.energy, "player.energy"),
        max_energy=_i32(p.max_energy, "player.max_energy"),
        stars=_i32(p.stars, "player.stars"),
        orb_slots=_u8(p.orb_slots, "player.orb_slots"),
        arrow_slots=_u8(p.arrow_slots, "player.arrow_slots"),
        available_arrows=_u8(p.available_arrows, "player.available_arrows"),
        gold=_i32(p.gold, "player.gold"),
        potion_slots=_canonical_seq(p.potion_slots, MAX_POTIONS, "player.potion_slots", _canonical_potion, limit_msg="too many potion slots"),
        powers=_canonical_seq(p.powers, MAX_POWERS, "player.powers", _canonical_power, _power_key),
        relics=_canonical_seq(p.relics, MAX_RELICS, "player.relics", _canonical_relic, _relic_key),
        orbs=_canonical_seq(p.orbs, MAX_ORBS, "player.orbs", _canonical_orb),
        master_deck=_canonical_seq(p.master_deck, MAX_PILE_CARDS, "player.master_deck", _canonical_card, _card_key),
    )


def _canonical_combat(combat: CombatView) -> CombatView:
    cb = _not_null(combat, "combat")
    return CombatView(
        turn_number=_i32(cb.turn_number, "combat.turn_number"),
        round_number=_i32(cb.round_number, "combat.round_number"),
        hand=_canonical_seq(cb.hand, MAX_HAND_CARDS, "combat.hand", _canonical_card, limit_msg="too many hand cards"),
        draw_pile=_canonical_draw_pile(cb.draw_pile),
        discard_pile=_canonical_seq(cb.discard_pile, MAX_PILE_CARDS, "combat.discard_pile", _canonical_card, _card_key),
        exhaust_pile=_canonical_seq(cb.exhaust_pile, MAX_PILE_CARDS, "combat.exhaust_pile", _canonical_card, _card_key),
        allies=_canonical_seq(cb.allies, MAX_ALLIES, "combat.allies", _canonical_ally),
        enemies=_canonical_seq(cb.enemies, MAX_ENEMIES, "combat.enemies", _canonical_enemy),
        target_previews=_canonical_seq(
            cb.target_previews, MAX_TARGET_PREVIEWS, "combat.target_previews",
            _canonical_target_preview, lambda t: (t.hand_slot, t.enemy_slot, t.damage, t.lethal),
        ),
    )


def canonicalize(obs: ObservationSnapshot) -> ObservationSnapshot:
    """Return a canonical copy; the input is never mutated."""
    if not isinstance(obs, ObservationSnapshot):
        raise ObservationFormatError("expected ObservationSnapshot")
    canonical_map, old_to_new = _canonical_map(obs.map)
    return ObservationSnapshot(
        summary=_canonical_summary(obs.summary),
        player=_canonical_player(obs.player),
        combat=_canonical_combat(obs.combat),
        map=canonical_map,
        choices=_canonical_choices(obs.choices, old_to_new),
    )
