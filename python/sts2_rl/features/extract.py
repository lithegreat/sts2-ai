"""Deterministic entity-token extraction from canonical ObservationSnapshot."""

from __future__ import annotations

from ..action_mask import HAND_SLOTS, POTION_SLOTS, SELECT_OPTION_SLOTS
from ..observation import (
    MAX_ALLIES,
    MAX_ENEMIES,
    NO_MAP_NODE,
    AllyToken,
    CardToken,
    DrawPileEntry,
    EnemyToken,
    MapNodeKind,
    MapNodeToken,
    MapState,
    ObservationSnapshot,
    OptionKind,
    OptionToken,
    OrbToken,
    PlayerState,
    PotionToken,
    PowerToken,
    RelicToken,
    ScreenKind,
    SummaryState,
    canonicalize,
)
from .schema import (
    FEATURE_DIM,
    FeatureBatch,
    FeatureLimitError,
    IDX,
    MAX_TOKENS,
    N_OWNER_SLOTS,
    N_SLOT_IDS,
    N_SUBTYPE_IDS,
    OWNER_ALLY_BASE,
    OWNER_ENEMY_BASE,
    OWNER_GLOBAL,
    OWNER_PLAYER,
    TOKEN_ALLY,
    TOKEN_DISCARD_CARD,
    TOKEN_DRAW_ENTRY,
    TOKEN_ENEMY,
    TOKEN_EXHAUST_CARD,
    TOKEN_HAND_CARD,
    TOKEN_MAP_NODE,
    TOKEN_MASTER_DECK_CARD,
    TOKEN_OPTION,
    TOKEN_ORB,
    TOKEN_PLAYER,
    TOKEN_POTION,
    TOKEN_POWER,
    TOKEN_RELIC,
    clamp_vocab,
    symlog_norm,
)
from .topology import CombatCalc, MapTopology, compute_combat_calc, compute_map_topology


def _vec() -> list[float]:
    return [0.0] * FEATURE_DIM


class _TokenBuilder:
    __slots__ = ("rows", "types", "primaries", "secondaries", "tertiaries", "owners", "slots", "subtypes")

    def __init__(self) -> None:
        self.rows: list[list[float]] = []
        self.types: list[int] = []
        self.primaries: list[int] = []
        self.secondaries: list[int] = []
        self.tertiaries: list[int] = []
        self.owners: list[int] = []
        self.slots: list[int] = []
        self.subtypes: list[int] = []

    def add(
        self,
        row: list[float],
        token_type: int,
        *,
        primary_id: int = 0,
        secondary_id: int = 0,
        tertiary_id: int = 0,
        owner_id: int = OWNER_GLOBAL,
        slot_id: int = 0,
        subtype_id: int = 0,
    ) -> int:
        index = len(self.types)
        self.rows.append(row)
        self.types.append(token_type)
        self.primaries.append(clamp_vocab(primary_id))
        self.secondaries.append(clamp_vocab(secondary_id))
        self.tertiaries.append(clamp_vocab(tertiary_id))
        self.owners.append(min(max(owner_id, 0), N_OWNER_SLOTS - 1))
        self.slots.append(min(max(slot_id, 0), N_SLOT_IDS - 1))
        self.subtypes.append(min(max(subtype_id, 0), N_SUBTYPE_IDS - 1))
        return index


def _fill_small_int(f: list[float], val: int) -> None:
    if val == 0:
        f[IDX["small_int_is_zero"]] = 1.0
    elif val == 1:
        f[IDX["small_int_is_one"]] = 1.0
    elif val == 2:
        f[IDX["small_int_is_two"]] = 1.0
    elif val < 0:
        f[IDX["small_int_is_neg"]] = 1.0


def _fill_map_node(f: list[float], node: MapNodeToken, idx: int, topo: MapTopology) -> None:
    f[IDX["map_col_scaled"]] = node.col / 7.0
    f[IDX["map_row_scaled"]] = node.row / 16.0
    f[IDX["used_up_or_visited"]] = float(node.visited)
    f[IDX["map_is_current"]] = topo.is_current[idx]
    f[IDX["map_is_adjacent_step"]] = topo.is_adjacent_step[idx]
    f[IDX["map_is_reachable"]] = topo.is_reachable[idx]
    f[IDX["map_in_degree_scaled"]] = topo.in_degree[idx] / 8.0
    f[IDX["map_out_degree_scaled"]] = topo.out_degree[idx] / 8.0
    f[IDX["map_downstream_elites_scaled"]] = topo.downstream_elites[idx] / 10.0
    f[IDX["map_downstream_rests_scaled"]] = topo.downstream_rests[idx] / 10.0
    f[IDX["map_downstream_shops_scaled"]] = topo.downstream_shops[idx] / 10.0
    f[IDX["map_max_path_elites_scaled"]] = min(topo.max_path_elites[idx], 6) / 6.0
    f[IDX["map_min_path_elites_scaled"]] = min(topo.min_path_elites[idx], 6) / 6.0
    f[IDX["map_dist_rest_scaled"]] = topo.dist_rest[idx] / 16.0
    f[IDX["map_rest_before_elite"]] = topo.rest_before_elite[idx]


def _add_player(
    b: _TokenBuilder,
    summary: SummaryState,
    player: PlayerState,
    turn_number: int,
    round_number: int,
    calc: CombatCalc,
    parent_screen_kind: int,
) -> None:
    f = _vec()
    f[IDX["hp_ratio"]] = player.hp / player.max_hp if player.max_hp > 0 else 0.0
    f[IDX["hp_scaled"]] = player.hp / 100.0
    f[IDX["max_hp_scaled"]] = player.max_hp / 100.0
    f[IDX["block_scaled"]] = player.block / 100.0
    f[IDX["energy_scaled"]] = player.energy / 10.0
    f[IDX["max_energy_scaled"]] = player.max_energy / 10.0
    f[IDX["stars_scaled"]] = player.stars / 10.0
    f[IDX["orb_slots_scaled"]] = player.orb_slots / 10.0
    f[IDX["arrow_slots_scaled"]] = player.arrow_slots / 10.0
    f[IDX["available_arrows_scaled"]] = player.available_arrows / 10.0
    f[IDX["gold_scaled"]] = player.gold / 1000.0
    f[IDX["act_index_scaled"]] = summary.act_index / 10.0
    f[IDX["ascension_scaled"]] = summary.ascension_level / 20.0
    f[IDX["act_floor_scaled"]] = summary.act_floor / 100.0
    f[IDX["total_floor_scaled"]] = summary.total_floor / 200.0
    f[IDX["run_outcome_scaled"]] = int(summary.run_outcome) / 3.0
    f[IDX["turn_number_scaled"]] = turn_number / 50.0
    f[IDX["round_number_scaled"]] = round_number / 50.0
    f[IDX["select_min_scaled"]] = summary.select_min / 10.0
    f[IDX["select_max_scaled"]] = summary.select_max / 10.0
    f[IDX["selected_count_scaled"]] = summary.selected_count / 10.0
    f[IDX["player_count_scaled"]] = summary.player_count / 4.0
    f[IDX["is_player_flag"]] = 1.0
    f[IDX["hp_symlog"]] = symlog_norm(float(player.hp))
    f[IDX["block_symlog"]] = symlog_norm(float(player.block))
    f[IDX["gold_symlog"]] = symlog_norm(float(player.gold))
    f[IDX["calc_incoming_damage_symlog"]] = symlog_norm(float(calc.incoming_total))
    f[IDX["calc_net_hp_loss_symlog"]] = symlog_norm(float(calc.net_hp_loss))
    f[IDX["calc_is_lethal_incoming"]] = calc.is_lethal_incoming
    f[IDX["calc_playable_damage_symlog"]] = symlog_norm(float(calc.playable_damage))
    f[IDX["calc_playable_block_symlog"]] = symlog_norm(float(calc.playable_block))
    f[IDX["calc_killable_flag"]] = calc.any_killable
    f[IDX["calc_clearable_flag"]] = calc.clearable
    f[IDX["shop_removal_count_scaled"]] = summary.shop_removal_count / 10.0
    f[IDX["shop_removal_price_symlog"]] = symlog_norm(float(summary.shop_removal_price))
    f[IDX["act_combats_done_scaled"]] = summary.act_combats_done / 10.0
    f[IDX["act_elites_done_scaled"]] = summary.act_elites_done / 6.0
    f[IDX["parent_screen_scaled"]] = parent_screen_kind / 7.0
    f[IDX["history_room_steps_scaled"]] = summary.history_room_steps / 20.0
    f[IDX["history_last_action_scaled"]] = summary.history_last_action / 539.0
    f[IDX["history_declined_rewards_scaled"]] = summary.history_declined_rewards / 4.0
    b.add(
        f, TOKEN_PLAYER,
        primary_id=player.character_id, secondary_id=summary.context_id,
        tertiary_id=summary.boss_encounter_id, owner_id=OWNER_PLAYER,
        subtype_id=int(summary.screen_kind),
    )


def _add_power(b: _TokenBuilder, power: PowerToken, owner_id: int) -> None:
    f = _vec()
    f[IDX["amount_scaled"]] = power.amount / 100.0
    f[IDX["display_amount_scaled"]] = power.display_amount / 100.0
    f[IDX["amount_symlog"]] = symlog_norm(float(power.amount))
    _fill_small_int(f, power.amount)
    b.add(f, TOKEN_POWER, primary_id=power.power_id, owner_id=owner_id)


def _add_relic(b: _TokenBuilder, relic: RelicToken) -> None:
    f = _vec()
    f[IDX["stack_or_count_scaled"]] = relic.stack_count / 100.0
    f[IDX["counter_scaled"]] = relic.counter / 100.0
    f[IDX["used_up_or_visited"]] = float(relic.used_up)
    f[IDX["amount_symlog"]] = symlog_norm(float(relic.counter))
    f[IDX["relic_trigger_armed"]] = float(relic.trigger_armed)
    _fill_small_int(f, relic.counter)
    b.add(f, TOKEN_RELIC, primary_id=relic.relic_id, owner_id=OWNER_PLAYER)


def _add_potion(b: _TokenBuilder, potion: PotionToken, slot_index: int) -> int:
    f = _vec()
    f[IDX["playable_or_enabled"]] = float(potion.usable)
    f[IDX["selected_or_discardable"]] = float(potion.discardable)
    return b.add(
        f, TOKEN_POTION, primary_id=potion.potion_id, owner_id=OWNER_PLAYER,
        slot_id=1 + slot_index, subtype_id=int(potion.target_kind),
    )


def _add_orb(b: _TokenBuilder, orb: OrbToken, slot_index: int) -> None:
    f = _vec()
    f[IDX["amount_scaled"]] = orb.passive_value / 100.0
    f[IDX["display_amount_scaled"]] = orb.evoke_value / 100.0
    f[IDX["amount_symlog"]] = symlog_norm(float(orb.passive_value))
    b.add(f, TOKEN_ORB, primary_id=orb.orb_id, owner_id=OWNER_PLAYER, slot_id=1 + slot_index)


def _add_ally(b: _TokenBuilder, ally: AllyToken, ally_index: int) -> int:
    owner = OWNER_ALLY_BASE + ally_index
    f = _vec()
    f[IDX["hp_ratio"]] = ally.hp / ally.max_hp if ally.max_hp > 0 else 0.0
    f[IDX["hp_scaled"]] = ally.hp / 100.0
    f[IDX["max_hp_scaled"]] = ally.max_hp / 100.0
    f[IDX["block_scaled"]] = ally.block / 100.0
    f[IDX["is_player_flag"]] = float(ally.is_player)
    f[IDX["hp_symlog"]] = symlog_norm(float(ally.hp))
    f[IDX["block_symlog"]] = symlog_norm(float(ally.block))
    token_idx = b.add(f, TOKEN_ALLY, primary_id=ally.monster_id, owner_id=owner, slot_id=1 + ally_index)
    for power in ally.powers:
        _add_power(b, power, owner)
    return token_idx


def _add_enemy(
    b: _TokenBuilder,
    enemy: EnemyToken,
    enemy_index: int,
    playable_dmg: int,
    tp_max_dmg: int,
    tp_lethal: float,
) -> int:
    owner = OWNER_ENEMY_BASE + enemy_index
    f = _vec()
    f[IDX["hp_ratio"]] = enemy.hp / enemy.max_hp if enemy.max_hp > 0 else 0.0
    f[IDX["hp_scaled"]] = enemy.hp / 100.0
    f[IDX["max_hp_scaled"]] = enemy.max_hp / 100.0
    f[IDX["block_scaled"]] = enemy.block / 100.0
    f[IDX["hp_symlog"]] = symlog_norm(float(enemy.hp))
    f[IDX["block_symlog"]] = symlog_norm(float(enemy.block))
    f[IDX["enemy_passive_damage_symlog"]] = symlog_norm(float(enemy.passive_turn_damage))
    f[IDX["enemy_passive_lethal"]] = float(enemy.passive_lethal)
    f[IDX["enemy_forecast_damage_symlog"]] = symlog_norm(float(enemy.forecast_damage))
    f[IDX["enemy_forecast_attack_prob"]] = enemy.forecast_attack_pct / 100.0
    f[IDX["enemy_forecast_buff_prob"]] = enemy.forecast_buff_pct / 100.0
    f[IDX["enemy_forecast_debuff_prob"]] = enemy.forecast_debuff_pct / 100.0
    f[IDX["target_preview_damage_symlog"]] = symlog_norm(float(tp_max_dmg))
    f[IDX["target_preview_lethal"]] = tp_lethal
    intent = enemy.visible_intent
    f[IDX["intent_damage_scaled"]] = intent.damage / 100.0
    f[IDX["intent_hits_scaled"]] = intent.hits / 10.0
    f[IDX["intent_block_scaled"]] = intent.block / 100.0
    if intent.damage > 0:
        f[IDX["damage_symlog"]] = symlog_norm(float(intent.damage * (intent.hits or 1)))
    if enemy.hp > 0 and enemy.hp + max(enemy.block, 0) <= playable_dmg:
        f[IDX["calc_killable_flag"]] = 1.0
    iflags = intent.intent_flags
    f[IDX["intent_has_attack"]] = 1.0 if (iflags & ((1 << 1) | (1 << 11))) else 0.0
    f[IDX["intent_has_defend"]] = 1.0 if (iflags & (1 << 2)) else 0.0
    f[IDX["intent_has_buff"]] = 1.0 if (iflags & ((1 << 3) | (1 << 6) | (1 << 7))) else 0.0
    f[IDX["intent_has_debuff"]] = 1.0 if (iflags & ((1 << 4) | (1 << 10))) else 0.0
    token_idx = b.add(
        f, TOKEN_ENEMY, primary_id=enemy.monster_id, owner_id=owner,
        slot_id=1 + enemy_index, subtype_id=8 + int(intent.kind),
    )
    for power in enemy.powers:
        _add_power(b, power, owner)
    return token_idx


def _add_card(
    b: _TokenBuilder,
    card: CardToken,
    token_type: int,
    slot_id: int = 0,
    tp_max_dmg: int = 0,
    tp_lethal: float = 0.0,
) -> int:
    f = _vec()
    f[IDX["upgrade_or_count_scaled"]] = card.upgrade_level / 10.0
    f[IDX["cost_kind_scaled"]] = int(card.cost_kind) / 2.0
    f[IDX["cost_scaled"]] = card.cost / 10.0
    f[IDX["playable_or_enabled"]] = float(card.playable)
    f[IDX["preview_damage_scaled"]] = card.preview_damage / 100.0
    f[IDX["preview_block_scaled"]] = card.preview_block / 100.0
    f[IDX["preview_hits_scaled"]] = card.preview_hits / 10.0
    f[IDX["flags_scaled"]] = card.flags / 1000.0
    if card.preview_damage > 0:
        f[IDX["damage_symlog"]] = symlog_norm(float(card.preview_damage * (card.preview_hits or 1)))
    if card.preview_block > 0:
        f[IDX["block_symlog"]] = symlog_norm(float(card.preview_block))
    if tp_max_dmg > 0:
        f[IDX["target_preview_damage_symlog"]] = symlog_norm(float(tp_max_dmg))
    f[IDX["target_preview_lethal"]] = tp_lethal
    _fill_small_int(f, card.cost)
    return b.add(
        f, token_type, primary_id=card.card_id, secondary_id=card.enchantment_id,
        tertiary_id=card.affliction_id, owner_id=OWNER_PLAYER,
        slot_id=slot_id, subtype_id=int(card.target_kind),
    )


def _add_draw_entry(b: _TokenBuilder, entry: DrawPileEntry) -> None:
    f = _vec()
    f[IDX["upgrade_or_count_scaled"]] = entry.upgrade_level / 10.0
    f[IDX["stack_or_count_scaled"]] = entry.count / 1024.0
    b.add(f, TOKEN_DRAW_ENTRY, primary_id=entry.card_id, owner_id=OWNER_PLAYER)


def _add_option(
    b: _TokenBuilder,
    option: OptionToken,
    option_index: int,
    map_state: MapState,
    topo: MapTopology,
    player_gold: int,
) -> int:
    f = _vec()
    f[IDX["upgrade_or_count_scaled"]] = option.upgrade_level / 10.0
    f[IDX["playable_or_enabled"]] = float(option.enabled)
    f[IDX["price_scaled"]] = option.price / 1000.0
    f[IDX["amount_scaled"]] = option.amount / 100.0
    f[IDX["selected_or_discardable"]] = float(option.selected)
    f[IDX["amount_symlog"]] = symlog_norm(float(option.amount))
    if option.price > 0:
        f[IDX["gold_symlog"]] = symlog_norm(float(option.price))
        f[IDX["shop_gold_surplus_symlog"]] = symlog_norm(float(max(player_gold - option.price, 0)))
        f[IDX["shop_price_to_gold_ratio"]] = min(option.price / max(player_gold, 1), 2.0) / 2.0
    oflags = option.option_flags
    f[IDX["option_risk_flag"]] = 1.0 if (oflags & ((1 << 0) | (1 << 2) | (1 << 4) | (1 << 6))) else 0.0
    f[IDX["option_reward_flag"]] = 1.0 if (oflags & ((1 << 1) | (1 << 3) | (1 << 5) | (1 << 7))) else 0.0
    f[IDX["option_key_scaled"]] = ((oflags >> 8) & 0xFF) / 255.0
    f[IDX["option_cost_delta_scaled"]] = option.preview_cost_delta / 5.0
    f[IDX["option_damage_delta_symlog"]] = symlog_norm(float(option.preview_damage_delta))
    f[IDX["option_block_delta_symlog"]] = symlog_norm(float(option.preview_block_delta))
    if option.option_kind == OptionKind.MAP_CHOICE and 0 <= option.amount < len(map_state.nodes):
        _fill_map_node(f, map_state.nodes[option.amount], option.amount, topo)
    return b.add(
        f, TOKEN_OPTION, primary_id=option.entity_id, secondary_id=option.enchantment_id,
        owner_id=OWNER_GLOBAL, slot_id=1 + option_index, subtype_id=int(option.option_kind),
    )


def _add_map_node(
    b: _TokenBuilder,
    node: MapNodeToken,
    node_idx: int,
    topo: MapTopology,
    summary: SummaryState,
) -> None:
    f = _vec()
    _fill_map_node(f, node, node_idx, topo)
    is_boss = node.kind == MapNodeKind.BOSS
    b.add(
        f, TOKEN_MAP_NODE,
        primary_id=summary.boss_encounter_id if is_boss else 0,
        secondary_id=summary.second_boss_encounter_id if is_boss else 0,
        owner_id=OWNER_GLOBAL, slot_id=1 + node_idx, subtype_id=20 + int(node.kind),
    )


def extract_features(obs: ObservationSnapshot) -> FeatureBatch:
    """Extract a deterministic entity sequence and pointer indices from a canonical observation."""
    c = canonicalize(obs)
    b = _TokenBuilder()
    topo = compute_map_topology(c.map)
    calc = compute_combat_calc(c.player, c.combat)

    hand_indices = [-1] * HAND_SLOTS
    potion_indices = [-1] * POTION_SLOTS
    enemy_indices = [-1] * MAX_ENEMIES
    ally_indices = [-1] * MAX_ALLIES
    option_indices = [-1] * SELECT_OPTION_SLOTS

    hand_tp_dmg, hand_tp_lethal = [0] * HAND_SLOTS, [0.0] * HAND_SLOTS
    enemy_tp_dmg, enemy_tp_lethal = [0] * MAX_ENEMIES, [0.0] * MAX_ENEMIES
    for tp in c.combat.target_previews:
        if tp.hand_slot < HAND_SLOTS:
            if tp.damage > hand_tp_dmg[tp.hand_slot]:
                hand_tp_dmg[tp.hand_slot] = tp.damage
            if tp.lethal:
                hand_tp_lethal[tp.hand_slot] = 1.0
        if tp.enemy_slot < MAX_ENEMIES:
            if tp.damage > enemy_tp_dmg[tp.enemy_slot]:
                enemy_tp_dmg[tp.enemy_slot] = tp.damage
            if tp.lethal:
                enemy_tp_lethal[tp.enemy_slot] = 1.0

    _add_player(b, c.summary, c.player, c.combat.turn_number, c.combat.round_number, calc, int(c.choices.parent_screen_kind))
    for power in c.player.powers:
        _add_power(b, power, OWNER_PLAYER)
    for relic in c.player.relics:
        _add_relic(b, relic)
    for slot, potion in enumerate(c.player.potion_slots[:POTION_SLOTS]):
        potion_indices[slot] = _add_potion(b, potion, slot)
    for slot, orb in enumerate(c.player.orbs):
        _add_orb(b, orb, slot)

    for i, ally in enumerate(c.combat.allies[:MAX_ALLIES]):
        ally_indices[i] = _add_ally(b, ally, i)
    for i, enemy in enumerate(c.combat.enemies[:MAX_ENEMIES]):
        enemy_indices[i] = _add_enemy(b, enemy, i, calc.playable_damage, enemy_tp_dmg[i], enemy_tp_lethal[i])

    is_combat_screen = c.summary.screen_kind == ScreenKind.COMBAT
    for i, card in enumerate(c.combat.hand[:HAND_SLOTS]):
        hand_indices[i] = _add_card(b, card, TOKEN_HAND_CARD, 1 + i, hand_tp_dmg[i], hand_tp_lethal[i])
    for entry in c.combat.draw_pile:
        _add_draw_entry(b, entry)
    for card in c.combat.discard_pile:
        _add_card(b, card, TOKEN_DISCARD_CARD)
    for card in c.combat.exhaust_pile:
        _add_card(b, card, TOKEN_EXHAUST_CARD)
    if not is_combat_screen:
        for card in c.player.master_deck:
            _add_card(b, card, TOKEN_MASTER_DECK_CARD)

    for i, option in enumerate(c.choices.options[:SELECT_OPTION_SLOTS]):
        option_indices[i] = _add_option(b, option, i, c.map, topo, c.player.gold)
    if is_combat_screen:
        cur_idx = c.map.current_node
        if cur_idx != NO_MAP_NODE and 0 <= cur_idx < len(c.map.nodes):
            _add_map_node(b, c.map.nodes[cur_idx], cur_idx, topo, c.summary)
    else:
        for i, node in enumerate(c.map.nodes):
            _add_map_node(b, node, i, topo, c.summary)

    if len(b.types) > MAX_TOKENS:
        raise FeatureLimitError(f"visible state produced {len(b.types)} entity tokens; max is {MAX_TOKENS}")

    return FeatureBatch(
        token_features=tuple(tuple(row) for row in b.rows),
        token_types=tuple(b.types),
        primary_ids=tuple(b.primaries),
        secondary_ids=tuple(b.secondaries),
        tertiary_ids=tuple(b.tertiaries),
        owner_ids=tuple(b.owners),
        slot_ids=tuple(b.slots),
        subtype_ids=tuple(b.subtypes),
        hand_token_indices=tuple(hand_indices),
        potion_token_indices=tuple(potion_indices),
        enemy_token_indices=tuple(enemy_indices),
        ally_token_indices=tuple(ally_indices),
        option_token_indices=tuple(option_indices),
    )
