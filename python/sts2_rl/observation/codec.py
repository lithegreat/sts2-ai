"""Compact little-endian binary wire codec for ObservationSnapshot."""

from __future__ import annotations

import struct

from ..protocol import pack_frame, unpack_frame
from .canonical import canonicalize
from .types import (
    AllyToken,
    CardToken,
    ChoiceState,
    CombatView,
    DrawPileEntry,
    EnemyToken,
    HandTargetPreview,
    MAX_ALLIES,
    MAX_CHOICES,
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
    MapNodeToken,
    MapState,
    ObservationFormatError,
    ObservationSnapshot,
    OptionToken,
    OrbToken,
    PlayerState,
    PotionToken,
    PowerToken,
    RelicToken,
    SummaryState,
    VisibleIntent,
)

_U8 = struct.Struct("<B")
_U16 = struct.Struct("<H")
_I32_PAIR = struct.Struct("<ii")
_SUMMARY = struct.Struct("<BBBBHHHBBBBHHBHBBHHHB")
_PLAYER_HDR = struct.Struct("<HiiiiiiBBBi")
_POTION = struct.Struct("<HBBB")
_POWER = struct.Struct("<Hii")
_RELIC = struct.Struct("<HiiBB")
_ORB = struct.Struct("<Hii")
_CARD = struct.Struct("<HBBhBBiiBIHH")
_DRAW_ENTRY = struct.Struct("<HBH")
_ALLY_HDR = struct.Struct("<HBiii")
_ENEMY_HDR = struct.Struct("<Hiii")
_ENEMY_TAIL = struct.Struct("<BiBiHiBiBBB")
_TARGET_PREVIEW = struct.Struct("<BBiB")
_MAP_NODE = struct.Struct("<BBBB")
_MAP_EDGE = struct.Struct("<HH")
_OPTION = struct.Struct("<BHBiBiBHIbhh")


class _Reader:
    __slots__ = ("data", "offset")

    def __init__(self, data: bytes) -> None:
        self.data = data
        self.offset = 0

    def take(self, fmt: struct.Struct) -> tuple:
        end = self.offset + fmt.size
        if end > len(self.data):
            raise ObservationFormatError("truncated observation payload")
        vals = fmt.unpack_from(self.data, self.offset)
        self.offset = end
        return vals

    def count(self, limit: int, name: str) -> int:
        n = self.take(_U16)[0]
        if n > limit:
            raise ObservationFormatError(f"{name} count exceeds limit: {n}")
        return n

    def take_seq(self, fmt: struct.Struct, cls, limit: int, name: str) -> tuple:
        return tuple(cls(*self.take(fmt)) for _ in range(self.count(limit, name)))

    @property
    def remaining(self) -> int:
        return len(self.data) - self.offset


def _write_seq(buf: bytearray, fmt: struct.Struct, items: tuple, fields) -> None:
    buf += _U16.pack(len(items))
    for item in items:
        buf += fmt.pack(*fields(item))


def _card_fields(c: CardToken) -> tuple:
    return (
        c.card_id, c.upgrade_level, int(c.cost_kind), c.cost, int(c.target_kind),
        c.playable, c.preview_damage, c.preview_block, c.preview_hits,
        c.flags, c.enchantment_id, c.affliction_id,
    )


def _power_fields(p: PowerToken) -> tuple:
    return (p.power_id, p.amount, p.display_amount)


def encode_observation(obs: ObservationSnapshot) -> bytes:
    """Canonicalize then encode a complete little-endian S2RL frame."""
    c = canonicalize(obs)
    buf = bytearray()

    s = c.summary
    buf += _SUMMARY.pack(
        int(s.screen_kind), s.act_index, s.ascension_level, int(s.run_outcome),
        s.act_floor, s.total_floor, s.context_id, s.select_min, s.select_max,
        s.selected_count, s.player_count, s.boss_encounter_id, s.second_boss_encounter_id,
        s.shop_removal_count, s.shop_removal_price, s.act_combats_done, s.act_elites_done,
        s.last_elite_id, s.history_room_steps, s.history_last_action, s.history_declined_rewards,
    )

    p = c.player
    buf += _PLAYER_HDR.pack(
        p.character_id, p.hp, p.max_hp, p.block, p.energy, p.max_energy,
        p.stars, p.orb_slots, p.arrow_slots, p.available_arrows, p.gold,
    )
    _write_seq(buf, _POTION, p.potion_slots, lambda x: (x.potion_id, int(x.target_kind), x.usable, x.discardable))
    _write_seq(buf, _POWER, p.powers, _power_fields)
    _write_seq(buf, _RELIC, p.relics, lambda x: (x.relic_id, x.stack_count, x.counter, x.used_up, x.trigger_armed))
    _write_seq(buf, _ORB, p.orbs, lambda x: (x.orb_id, x.passive_value, x.evoke_value))
    _write_seq(buf, _CARD, p.master_deck, _card_fields)

    cb = c.combat
    buf += _I32_PAIR.pack(cb.turn_number, cb.round_number)
    _write_seq(buf, _CARD, cb.hand, _card_fields)
    _write_seq(buf, _DRAW_ENTRY, cb.draw_pile, lambda x: (x.card_id, x.upgrade_level, x.count))
    _write_seq(buf, _CARD, cb.discard_pile, _card_fields)
    _write_seq(buf, _CARD, cb.exhaust_pile, _card_fields)

    buf += _U16.pack(len(cb.allies))
    for a in cb.allies:
        buf += _ALLY_HDR.pack(a.monster_id, a.is_player, a.hp, a.max_hp, a.block)
        _write_seq(buf, _POWER, a.powers, _power_fields)

    buf += _U16.pack(len(cb.enemies))
    for e in cb.enemies:
        buf += _ENEMY_HDR.pack(e.monster_id, e.hp, e.max_hp, e.block)
        _write_seq(buf, _POWER, e.powers, _power_fields)
        it = e.visible_intent
        buf += _ENEMY_TAIL.pack(
            int(it.kind), it.damage, it.hits, it.block, it.intent_flags,
            e.passive_turn_damage, e.passive_lethal,
            e.forecast_damage, e.forecast_attack_pct, e.forecast_buff_pct, e.forecast_debuff_pct,
        )

    _write_seq(buf, _TARGET_PREVIEW, cb.target_previews, lambda x: (x.hand_slot, x.enemy_slot, x.damage, x.lethal))

    m = c.map
    _write_seq(buf, _MAP_NODE, m.nodes, lambda x: (x.col, x.row, int(x.kind), x.visited))
    _write_seq(buf, _MAP_EDGE, m.edges, lambda x: (x.from_local, x.to_local))
    buf += _U16.pack(m.current_node)

    _write_seq(buf, _OPTION, c.choices.options, lambda o: (
        int(o.option_kind), o.entity_id, o.upgrade_level, o.price, o.enabled, o.amount,
        o.selected, o.enchantment_id, o.option_flags,
        o.preview_cost_delta, o.preview_damage_delta, o.preview_block_delta,
    ))
    buf += _U8.pack(int(c.choices.parent_screen_kind))
    _write_seq(buf, _U16, c.choices.parent_item_ids, lambda pid: (pid,))

    return pack_frame(bytes(buf))


def decode_observation(frame: bytes | bytearray | memoryview) -> ObservationSnapshot:
    """Decode and validate a complete S2RL frame into a canonical observation."""
    r = _Reader(unpack_frame(bytes(frame)))

    summary = SummaryState(*r.take(_SUMMARY))

    char_id, hp, max_hp, block, energy, max_energy, stars, orb_slots, arrow_slots, avail_arrows, gold = r.take(_PLAYER_HDR)
    player = PlayerState(
        character_id=char_id, hp=hp, max_hp=max_hp, block=block,
        energy=energy, max_energy=max_energy, stars=stars,
        orb_slots=orb_slots, arrow_slots=arrow_slots, available_arrows=avail_arrows, gold=gold,
        potion_slots=r.take_seq(_POTION, PotionToken, MAX_POTIONS, "player.potion_slots"),
        powers=r.take_seq(_POWER, PowerToken, MAX_POWERS, "player.powers"),
        relics=r.take_seq(_RELIC, RelicToken, MAX_RELICS, "player.relics"),
        orbs=r.take_seq(_ORB, OrbToken, MAX_ORBS, "player.orbs"),
        master_deck=r.take_seq(_CARD, CardToken, MAX_PILE_CARDS, "player.master_deck"),
    )

    turn_num, round_num = r.take(_I32_PAIR)
    hand = r.take_seq(_CARD, CardToken, MAX_HAND_CARDS, "combat.hand")
    draw_pile = r.take_seq(_DRAW_ENTRY, DrawPileEntry, MAX_DRAW_ENTRIES, "combat.draw_pile")
    discard = r.take_seq(_CARD, CardToken, MAX_PILE_CARDS, "combat.discard_pile")
    exhaust = r.take_seq(_CARD, CardToken, MAX_PILE_CARDS, "combat.exhaust_pile")

    allies = tuple(
        AllyToken(*r.take(_ALLY_HDR), powers=r.take_seq(_POWER, PowerToken, MAX_POWERS, "ally.powers"))
        for _ in range(r.count(MAX_ALLIES, "combat.allies"))
    )

    enemies = []
    for _ in range(r.count(MAX_ENEMIES, "combat.enemies")):
        mid, e_hp, e_mhp, e_blk = r.take(_ENEMY_HDR)
        e_powers = r.take_seq(_POWER, PowerToken, MAX_POWERS, "enemy.powers")
        ik, idmg, ihits, iblk, iflags, pdmg, pleth, fdmg, fatk, fbuff, fdebuff = r.take(_ENEMY_TAIL)
        enemies.append(EnemyToken(
            monster_id=mid, hp=e_hp, max_hp=e_mhp, block=e_blk, powers=e_powers,
            visible_intent=VisibleIntent(kind=ik, damage=idmg, hits=ihits, block=iblk, intent_flags=iflags),
            passive_turn_damage=pdmg, passive_lethal=pleth,
            forecast_damage=fdmg, forecast_attack_pct=fatk, forecast_buff_pct=fbuff, forecast_debuff_pct=fdebuff,
        ))

    combat = CombatView(
        turn_number=turn_num, round_number=round_num,
        hand=hand, draw_pile=draw_pile, discard_pile=discard, exhaust_pile=exhaust,
        allies=allies, enemies=tuple(enemies),
        target_previews=r.take_seq(_TARGET_PREVIEW, HandTargetPreview, MAX_TARGET_PREVIEWS, "combat.target_previews"),
    )

    map_state = MapState(
        nodes=r.take_seq(_MAP_NODE, MapNodeToken, MAX_MAP_NODES, "map.nodes"),
        edges=r.take_seq(_MAP_EDGE, MapEdge, MAX_MAP_EDGES, "map.edges"),
        current_node=r.take(_U16)[0],
    )

    options = r.take_seq(_OPTION, OptionToken, MAX_CHOICES, "choices.options")
    parent_screen_kind = r.take(_U8)[0]
    parent_items = tuple(r.take(_U16)[0] for _ in range(r.count(MAX_PARENT_ITEMS, "choices.parent_item_ids")))
    choices = ChoiceState(options=options, parent_screen_kind=parent_screen_kind, parent_item_ids=parent_items)

    if r.remaining != 0:
        raise ObservationFormatError(f"unexpected trailing payload bytes: {r.remaining}")

    return canonicalize(ObservationSnapshot(
        summary=summary, player=player, combat=combat, map=map_state, choices=choices,
    ))
