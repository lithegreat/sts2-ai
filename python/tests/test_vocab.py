from __future__ import annotations

import dataclasses

from sts2_rl.features import IDX, TOKEN_MAP_NODE, TOKEN_OPTION, VOCAB_CAPACITY, extract_features
from sts2_rl.observation import (
    ChoiceState,
    MapEdge,
    MapNodeKind,
    MapNodeToken,
    MapState,
    OptionKind,
    OptionToken,
    ScreenKind,
    canonicalize,
)
from sts2_rl.vocab import NONE_ID, UNKNOWN_ID, VocabTable
import fixture_support as fs


def test_vocab_v1_loads_and_covers_all_characters() -> None:
    vocab = VocabTable.load()
    assert vocab.version == 1
    assert 1500 < vocab.vocab_size < VOCAB_CAPACITY
    assert vocab.get_id(None) == NONE_ID == 0
    assert vocab.get_id("NONE") == NONE_ID == 0
    assert vocab.get_id("NOT_A_REAL_ENTITY") == UNKNOWN_ID == 1

    for expected in (
        "CHARACTER.IRONCLAD",
        "CHARACTER.SILENT",
        "CHARACTER.DEFECT",
        "CHARACTER.NECROBINDER",
        "CHARACTER.REGENT",
        "CHARACTER.FOOL",
        "CARD.BASH",
        "RELIC.BURNING_BLOOD",
        "ORB.LIGHTNING_ORB",
        "REST_SITE_OPTION.SMITH_REST_SITE_OPTION",
        "CARD_SELECT_CONTEXT.TO_UPGRADE",
    ):
        entity_id = vocab.get_id(expected)
        assert entity_id >= 2
        assert vocab.get_key(entity_id) == expected


def test_map_topology_features_and_map_choice_remapping() -> None:
    base = fs.create_visible_base()
    # Unsorted nodes: old 0=(row1,col1,Elite), old 1=(row0,col0,Monster), old 2=(row2,col0,RestSite)
    raw = dataclasses.replace(
        base,
        summary=dataclasses.replace(base.summary, screen_kind=ScreenKind.MAP),
        map=MapState(
            nodes=(
                MapNodeToken(col=1, row=1, kind=MapNodeKind.ELITE, visited=0),     # old 0 -> new 1
                MapNodeToken(col=0, row=0, kind=MapNodeKind.MONSTER, visited=1),   # old 1 -> new 0
                MapNodeToken(col=0, row=2, kind=MapNodeKind.REST_SITE, visited=0), # old 2 -> new 2
            ),
            edges=(
                MapEdge(from_local=1, to_local=0),
                MapEdge(from_local=0, to_local=2),
            ),
            current_node=1,
        ),
        choices=ChoiceState(
            options=(
                OptionToken(OptionKind.MAP_CHOICE, entity_id=0, upgrade_level=0, price=0, enabled=1, amount=0),
            )
        ),
    )
    canonical = canonicalize(raw)
    assert canonical.map.current_node == 0
    assert canonical.choices.options[0].amount == 1  # remapped from old 0 to new 1

    batch = extract_features(raw)
    option_positions = [i for i, t in enumerate(batch.token_types) if t == TOKEN_OPTION]
    assert len(option_positions) == 1
    opt_row = batch.token_features[option_positions[0]]
    assert opt_row[IDX["map_is_adjacent_step"]] == 1.0
    assert opt_row[IDX["map_downstream_elites_scaled"]] > 0.0
    assert opt_row[IDX["map_downstream_rests_scaled"]] > 0.0

    map_positions = [i for i, t in enumerate(batch.token_types) if t == TOKEN_MAP_NODE]
    assert len(map_positions) == 3
    assert batch.token_features[map_positions[0]][IDX["map_is_current"]] == 1.0
    assert batch.token_features[map_positions[1]][IDX["map_is_adjacent_step"]] == 1.0
