from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path

import pytest

from sts2_rl import observation as obs_mod
from sts2_rl.action_mask import (
    ACTION_COUNT,
    ACTION_MASK_BYTES,
    DISCARD_POTION_SPAN,
    DISCARD_POTION_START,
    END_TURN_OR_CONFIRM,
    HAND_SLOTS,
    PLAY_CARD_SPAN,
    PLAY_CARD_START,
    POTION_SLOTS,
    SELECT_OPTION_SPAN,
    SELECT_OPTION_START,
    TARGET_SLOTS,
    USE_POTION_SPAN,
    USE_POTION_START,
)
from sts2_rl.features import FEATURE_COLUMNS, FEATURE_DIM
from sts2_rl.observation import (
    AllyToken,
    CardTargetKind,
    ChoiceState,
    CombatView,
    DrawPileEntry,
    MapEdge,
    MapNodeKind,
    MapNodeToken,
    MapState,
    ObservationFormatError,
    ObservationSnapshot,
    OptionKind,
    OptionToken,
    OrbToken,
    PotionToken,
    PowerToken,
    VisibleIntent,
    VisibleIntentKind,
    canonicalize,
    decode_observation,
    encode_observation,
)
import fixture_support as fs

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = json.loads((ROOT / "schemas" / "observation_v4.json").read_text(encoding="utf-8"))


def _upper_snake(name: str) -> str:
    first = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", name)
    second = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", first)
    return second.upper()


def test_schema_limits_match_python_constants() -> None:
    limits = SCHEMA["limits"]
    assert limits == {
        "max_hand_cards": obs_mod.MAX_HAND_CARDS,
        "max_draw_entries": obs_mod.MAX_DRAW_ENTRIES,
        "max_draw_cards": obs_mod.MAX_DRAW_CARDS,
        "max_pile_cards": obs_mod.MAX_PILE_CARDS,
        "max_allies": obs_mod.MAX_ALLIES,
        "max_enemies": obs_mod.MAX_ENEMIES,
        "max_powers": obs_mod.MAX_POWERS,
        "max_potions": obs_mod.MAX_POTIONS,
        "max_orbs": obs_mod.MAX_ORBS,
        "max_relics": obs_mod.MAX_RELICS,
        "max_map_nodes": obs_mod.MAX_MAP_NODES,
        "max_map_edges": obs_mod.MAX_MAP_EDGES,
        "max_choices": obs_mod.MAX_CHOICES,
        "max_target_previews": obs_mod.MAX_TARGET_PREVIEWS,
        "max_parent_items": obs_mod.MAX_PARENT_ITEMS,
    }
    assert SCHEMA["protocol_version"] == 4
    assert SCHEMA["magic_ascii"] == "S2RL"
    assert SCHEMA["frame"]["max_payload_bytes"] == 65536


def test_schema_enums_match_python_enums() -> None:
    for enum_name, members in SCHEMA["enums"].items():
        enum_type = getattr(obs_mod, enum_name)
        assert [member.name for member in enum_type] == [_upper_snake(name) for name in members]
        for schema_name, value in members.items():
            assert int(enum_type[_upper_snake(schema_name)]) == value


def test_schema_sections_and_tokens_match_dataclasses() -> None:
    token_types = {
        "PotionToken": obs_mod.PotionToken,
        "OrbToken": obs_mod.OrbToken,
        "PowerToken": obs_mod.PowerToken,
        "RelicToken": obs_mod.RelicToken,
        "CardToken": obs_mod.CardToken,
        "DrawPileEntry": obs_mod.DrawPileEntry,
        "VisibleIntent": obs_mod.VisibleIntent,
        "AllyToken": obs_mod.AllyToken,
        "EnemyToken": obs_mod.EnemyToken,
        "HandTargetPreview": obs_mod.HandTargetPreview,
        "MapNodeToken": obs_mod.MapNodeToken,
        "MapEdge": obs_mod.MapEdge,
        "OptionToken": obs_mod.OptionToken,
    }
    for layout_name, fields in SCHEMA["token_layouts"].items():
        dataclass_type = token_types[layout_name]
        assert tuple(f["name"] for f in fields) == tuple(f.name for f in dataclasses.fields(dataclass_type))

    section_types = {
        "summary": obs_mod.SummaryState,
        "player": obs_mod.PlayerState,
        "combat": obs_mod.CombatView,
        "map": obs_mod.MapState,
        "choices": obs_mod.ChoiceState,
    }
    for section in SCHEMA["sections"]:
        if section["name"] == "header":
            assert tuple(f["name"] for f in section["fields"]) == (
                "magic", "protocol_version", "header_flags"
            )
            continue
        dataclass_type = section_types[section["name"]]
        assert tuple(f["name"] for f in section["fields"]) == tuple(
            f.name for f in dataclasses.fields(dataclass_type)
        )
    data_sections = [section for section in SCHEMA["sections"] if section["name"] != "header"]
    assert tuple(section["name"] for section in data_sections) == tuple(
        f.name for f in dataclasses.fields(obs_mod.ObservationSnapshot)
    )
    assert SCHEMA["frame"]["payload_section_order"] == [section["name"] for section in data_sections]


def test_schema_action_space_matches_python_constants() -> None:
    action_space = SCHEMA["action_space"]
    assert action_space["action_count"] == ACTION_COUNT == 539
    assert action_space["mask_bytes"] == ACTION_MASK_BYTES == 68
    assert action_space["hand_slots"] == HAND_SLOTS == 10
    assert action_space["potion_slots"] == POTION_SLOTS == 12
    assert action_space["target_slots"] == TARGET_SLOTS == 21
    assert action_space["select_option_slots"] == SELECT_OPTION_SPAN == 64
    assert action_space["end_turn_or_confirm"] == END_TURN_OR_CONFIRM == 0
    assert action_space["start_play_card"] == PLAY_CARD_START == 1
    assert action_space["play_card_span"] == PLAY_CARD_SPAN == 210
    assert action_space["start_use_potion"] == USE_POTION_START == 211
    assert action_space["use_potion_span"] == USE_POTION_SPAN == 252
    assert action_space["start_discard_potion"] == DISCARD_POTION_START == 463
    assert action_space["discard_potion_span"] == DISCARD_POTION_SPAN == 12
    assert action_space["start_select_option"] == SELECT_OPTION_START == 475
    assert SELECT_OPTION_START + SELECT_OPTION_SPAN == ACTION_COUNT


def test_feature_dimension_matches_columns() -> None:
    assert FEATURE_DIM == len(FEATURE_COLUMNS) == 100
    assert len(set(FEATURE_COLUMNS)) == len(FEATURE_COLUMNS)


def test_enemy_forecast_canonicalization_and_roundtrip() -> None:
    from dataclasses import replace

    raw = fs.create_visible_base()
    # Enemy 0 has a visible ATTACK intent; enemy 1 has an UNKNOWN intent (must zero forecast).
    e0 = replace(raw.combat.enemies[0], forecast_damage=24, forecast_attack_pct=80, forecast_buff_pct=20, forecast_debuff_pct=150)
    e1 = replace(raw.combat.enemies[1], forecast_damage=99, forecast_attack_pct=100, forecast_buff_pct=50, forecast_debuff_pct=50)
    obs = replace(raw, combat=replace(raw.combat, enemies=(e0, e1)))
    dec = decode_observation(encode_observation(obs))
    assert dec.combat.enemies[0].forecast_damage == 24
    assert dec.combat.enemies[0].forecast_attack_pct == 80
    assert dec.combat.enemies[0].forecast_buff_pct == 20
    assert dec.combat.enemies[0].forecast_debuff_pct == 100
    assert dec.combat.enemies[1].forecast_damage == 0
    assert dec.combat.enemies[1].forecast_attack_pct == 0
    assert dec.combat.enemies[1].forecast_buff_pct == 0
    assert dec.combat.enemies[1].forecast_debuff_pct == 0


def test_roundtrip_and_unknown_intent_zeroing() -> None:
    raw = fs.create_visible_base()
    canonical = canonicalize(raw)
    assert canonical != raw, "Fixture must exercise canonicalization."
    assert canonical.combat.enemies[1].visible_intent == VisibleIntent(
        kind=VisibleIntentKind.UNKNOWN, damage=0, hits=0, block=0
    )
    assert canonical.player.potion_slots[1] == PotionToken(
        potion_id=0, target_kind=CardTargetKind.NONE, usable=0, discardable=0
    )
    assert canonical.player.master_deck[0].card_id == 11
    assert canonical.player.master_deck[1].card_id == 14
    assert canonical.combat.enemies[0].powers == (
        PowerToken(power_id=1, amount=3, display_amount=3),
        PowerToken(power_id=2, amount=1, display_amount=1),
    )
    assert canonical.combat.discard_pile[0].card_id == 11
    assert canonical.combat.discard_pile[1].card_id == 14
    assert [card.card_id for card in canonical.combat.hand] == [11, 12], "Hand UI order must be preserved"
    assert canonical.combat.draw_pile == (
        DrawPileEntry(11, 0, 2),
        DrawPileEntry(11, 1, 2),
        DrawPileEntry(12, 0, 1),
        DrawPileEntry(13, 0, 1),
    )

    frame = encode_observation(raw)
    assert frame == encode_observation(canonical)
    assert canonicalize(raw) == canonical, "canonicalize must not mutate input"
    decoded = decode_observation(frame)
    assert decoded == canonical
    assert encode_observation(decoded) == frame


def test_map_canonicalization_remaps_edges_and_dedupes() -> None:
    base = fs.create_visible_base()
    raw = dataclasses.replace(
        base,
        summary=dataclasses.replace(base.summary, screen_kind=obs_mod.ScreenKind.MAP),
        map=MapState(
            nodes=(
                MapNodeToken(col=2, row=1, kind=MapNodeKind.MONSTER, visited=0),  # old 0 -> new 4
                MapNodeToken(col=0, row=0, kind=MapNodeKind.MONSTER, visited=1),  # old 1 -> new 0
                MapNodeToken(col=1, row=0, kind=MapNodeKind.MONSTER, visited=1),  # old 2 -> new 1
                MapNodeToken(col=0, row=1, kind=MapNodeKind.EVENT, visited=0),    # old 3 -> new 2
                MapNodeToken(col=1, row=1, kind=MapNodeKind.ELITE, visited=0),    # old 4 -> new 3
            ),
            edges=(
                MapEdge(0, 1),
                MapEdge(1, 2),
                MapEdge(1, 2),
                MapEdge(3, 0),
                MapEdge(2, 4),
            ),
            current_node=3,
        ),
    )
    canonical = canonicalize(raw)
    assert canonical.map.current_node == 2
    assert [(n.col, n.row, n.kind) for n in canonical.map.nodes] == [
        (0, 0, MapNodeKind.MONSTER),
        (1, 0, MapNodeKind.MONSTER),
        (0, 1, MapNodeKind.EVENT),
        (1, 1, MapNodeKind.ELITE),
        (2, 1, MapNodeKind.MONSTER),
    ]
    assert canonical.map.edges == (
        MapEdge(0, 1),
        MapEdge(1, 3),
        MapEdge(2, 4),
        MapEdge(4, 0),
    )
    frame = encode_observation(raw)
    assert decode_observation(frame) == canonical


def test_map_invalid_inputs_rejected() -> None:
    base = fs.create_visible_base()
    duplicate = dataclasses.replace(
        base,
        map=MapState(
            nodes=(
                MapNodeToken(1, 1, MapNodeKind.MONSTER, 0),
                MapNodeToken(1, 1, MapNodeKind.EVENT, 0),
            )
        ),
    )
    with pytest.raises(ObservationFormatError, match="duplicate map node"):
        canonicalize(duplicate)

    bad_edge = dataclasses.replace(
        base,
        map=MapState(nodes=(MapNodeToken(0, 0, MapNodeKind.MONSTER, 0),), edges=(MapEdge(0, 4),)),
    )
    with pytest.raises(ObservationFormatError, match="invalid local node"):
        canonicalize(bad_edge)

    bad_current = dataclasses.replace(base, map=MapState(current_node=0))
    with pytest.raises(ObservationFormatError, match="current map node"):
        canonicalize(bad_current)


def test_invalid_visible_values_rejected() -> None:
    base = fs.create_visible_base()

    with pytest.raises(ObservationFormatError, match="unknown enum"):
        canonicalize(dataclasses.replace(base, summary=dataclasses.replace(base.summary, screen_kind=99)))

    bad_card = dataclasses.replace(base.combat.hand[0], playable=2)
    hands = (bad_card,) + base.combat.hand[1:]
    with pytest.raises(ObservationFormatError, match="must be 0 or 1"):
        canonicalize(dataclasses.replace(base, combat=dataclasses.replace(base.combat, hand=hands)))

    eleven_cards = tuple(base.combat.hand[0] for _ in range(11))
    with pytest.raises(ObservationFormatError, match="too many hand cards"):
        canonicalize(dataclasses.replace(base, combat=dataclasses.replace(base.combat, hand=eleven_cards)))

    with pytest.raises(ObservationFormatError, match="count must be positive"):
        canonicalize(dataclasses.replace(
            base, combat=dataclasses.replace(base.combat, draw_pile=(DrawPileEntry(1, 0, 0),))
        ))

    with pytest.raises(ObservationFormatError, match="card count exceeds limit"):
        canonicalize(dataclasses.replace(
            base,
            combat=dataclasses.replace(
                base.combat, draw_pile=(DrawPileEntry(1, 0, 600), DrawPileEntry(2, 0, 425))
            ),
        ))

    with pytest.raises(ObservationFormatError, match="too many potion slots"):
        canonicalize(dataclasses.replace(
            base, player=dataclasses.replace(base.player, potion_slots=(PotionToken(potion_id=1),) * 13)
        ))

    with pytest.raises(ObservationFormatError, match="unknown enum"):
        intent = VisibleIntent(kind=250, damage=0, hits=0, block=0)
        enemy = dataclasses.replace(base.combat.enemies[0], visible_intent=intent)
        enemies = (enemy,) + base.combat.enemies[1:]
        canonicalize(dataclasses.replace(base, combat=dataclasses.replace(base.combat, enemies=enemies)))


def test_noncombat_choices_preserve_ui_order() -> None:
    base = fs.create_visible_base()
    options = (
        OptionToken(OptionKind.CARD_REWARD, 31, 1, 0, 1, 0),
        OptionToken(OptionKind.SKIP, 0, 0, 0, 1, 0),
        OptionToken(OptionKind.GOLD_REWARD, 0, 0, 0, 0, 25),
    )
    raw = dataclasses.replace(
        base,
        summary=dataclasses.replace(base.summary, screen_kind=obs_mod.ScreenKind.REWARD),
        combat=CombatView(),
        choices=ChoiceState(options=options),
    )
    canonical = canonicalize(raw)
    assert canonical.choices.options == options
    decoded = decode_observation(encode_observation(raw))
    assert decoded.choices.options == options


def test_v3_boss_multi_intent_and_event_option_flags_roundtrip() -> None:
    base = fs.create_visible_base()
    multi_flags = (1 << VisibleIntentKind.ATTACK) | (1 << VisibleIntentKind.DEBUFF) | (1 << VisibleIntentKind.DEFEND)
    enemies = (
        dataclasses.replace(
            base.combat.enemies[0],
            visible_intent=VisibleIntent(
                kind=VisibleIntentKind.ATTACK,
                damage=10,
                hits=2,
                block=1,
                intent_flags=multi_flags,
            ),
        ),
        dataclasses.replace(
            base.combat.enemies[1],
            visible_intent=VisibleIntent(
                kind=VisibleIntentKind.UNKNOWN,
                damage=99,
                hits=3,
                block=7,
                intent_flags=0x0FFE,
            ),
        ),
    )
    opt_flags = (1 << 1) | (1 << 2) | (42 << 8)
    raw = dataclasses.replace(
        base,
        summary=dataclasses.replace(
            base.summary,
            boss_encounter_id=301,
            second_boss_encounter_id=302,
        ),
        combat=dataclasses.replace(base.combat, enemies=enemies),
        choices=ChoiceState(
            options=(
                OptionToken(
                    option_kind=OptionKind.EVENT_OPTION,
                    entity_id=55,
                    upgrade_level=0,
                    price=0,
                    enabled=1,
                    amount=0,
                    selected=0,
                    enchantment_id=88,
                    option_flags=opt_flags,
                ),
            )
        ),
    )
    decoded = decode_observation(encode_observation(raw))
    assert decoded.summary.boss_encounter_id == 301
    assert decoded.summary.second_boss_encounter_id == 302
    assert decoded.combat.enemies[0].visible_intent.intent_flags == multi_flags
    assert decoded.combat.enemies[1].visible_intent == VisibleIntent(
        kind=VisibleIntentKind.UNKNOWN, damage=0, hits=0, block=0, intent_flags=0
    )
    assert decoded.choices.options[0].option_flags == opt_flags
    assert decoded.choices.options[0].enchantment_id == 88
