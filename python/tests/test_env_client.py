from __future__ import annotations

import struct

import numpy as np
import pytest
import torch

from sts2_rl.action_mask import ACTION_COUNT, ACTION_MASK_BYTES, action_mask_bytes, build_action_mask
from sts2_rl.env_client import parse_transition_reply, unpack_action_mask
from sts2_rl.features import extract_features
from sts2_rl.observation import RunOutcome, ScreenKind, encode_observation
from sts2_rl.ppo import collate_feature_batches
import fixture_support as fs


def test_parse_transition_reply_roundtrip() -> None:
    obs = fs.create_visible_base()
    obs_frame = encode_observation(obs)
    mask = build_action_mask(obs)
    mask_bytes = action_mask_bytes(mask)
    assert len(mask_bytes) == ACTION_MASK_BYTES == 68

    header = struct.pack(
        "<BBBBiiiHHiIH",
        0,  # status=OK
        1 | 4 | 8,  # ready | in_combat | non_interactive
        int(RunOutcome.NONE),
        int(ScreenKind.COMBAT),
        64,
        80,
        99,
        12,
        2,
        52,
        7,
        len(mask_bytes),
    )
    reply = header + mask_bytes + struct.pack("<I", len(obs_frame)) + obs_frame
    tr = parse_transition_reply(reply)

    assert tr.is_decision_ready is True
    assert tr.is_run_over is False
    assert tr.in_combat is True
    assert tr.non_interactive is True
    assert tr.outcome == RunOutcome.NONE
    assert tr.screen_kind == ScreenKind.COMBAT
    assert tr.hp == 64 and tr.max_hp == 80 and tr.gold == 99
    assert tr.total_floor == 12 and tr.alive_enemies == 2 and tr.total_enemy_hp == 52
    assert tr.steps_executed == 7
    assert tr.action_mask == mask
    assert tr.action_mask_bytes == mask_bytes
    assert tr.obs_frame == obs_frame
    assert len(unpack_action_mask(mask_bytes)) == ACTION_COUNT


def test_parse_transition_reply_propagates_bridge_errors() -> None:
    with pytest.raises(RuntimeError, match="bridge error: boom"):
        parse_transition_reply(b"\x01boom")


def test_parse_transition_reply_with_fast_features_zero_copy() -> None:
    obs = fs.create_visible_base()
    obs_frame = encode_observation(obs)
    mask = build_action_mask(obs)
    mask_bytes = action_mask_bytes(mask)
    feat = extract_features(obs)
    n = feat.token_count

    feat_bytes = (
        struct.pack("<HBB", n, 2, 0)
        + np.asarray(feat.token_features, dtype="<f4").tobytes()
        + np.asarray(feat.token_types, dtype=np.uint8).tobytes()
        + np.asarray(feat.owner_ids, dtype=np.uint8).tobytes()
        + np.asarray(feat.slot_ids, dtype=np.uint8).tobytes()
        + np.asarray(feat.subtype_ids, dtype=np.uint8).tobytes()
        + np.asarray(feat.primary_ids, dtype="<u2").tobytes()
        + np.asarray(feat.secondary_ids, dtype="<u2").tobytes()
        + np.asarray(feat.tertiary_ids, dtype="<u2").tobytes()
        + np.asarray(
            [
                *feat.hand_token_indices,
                *feat.potion_token_indices,
                *feat.enemy_token_indices,
                *feat.ally_token_indices,
                *feat.option_token_indices,
            ],
            dtype="<i2",
        ).tobytes()
    )

    header = struct.pack(
        "<BBBBiiiHHiIH",
        0,
        1 | 4 | 8 | 16,  # ready | in_combat | non_interactive | has_fast_features
        int(RunOutcome.NONE),
        int(ScreenKind.COMBAT),
        64,
        80,
        99,
        12,
        2,
        52,
        7,
        len(mask_bytes),
    )
    reply = (
        header
        + mask_bytes
        + struct.pack("<I", len(obs_frame))
        + obs_frame
        + struct.pack("<I", len(feat_bytes))
        + feat_bytes
    )

    tr = parse_transition_reply(reply, decode_obs=False)
    assert tr.observation is None
    assert tr.act_index == 2
    assert tr.fast_features is not None
    assert tr.fast_features.token_count == n

    t_py = collate_feature_batches([feat], [mask], device="cpu")
    t_fast = collate_feature_batches([tr.fast_features], [tr.action_mask], device="cpu")
    for k in t_py:
        assert torch.equal(t_py[k], t_fast[k]), f"tensor mismatch on key {k}"


def test_parse_transition_reply_with_telemetry_ext() -> None:
    obs = fs.create_visible_base()
    obs_frame = encode_observation(obs)
    mask = build_action_mask(obs)
    mask_bytes = action_mask_bytes(mask)
    header = struct.pack(
        "<BBBBiiiHHiIH",
        0,
        1 | 8 | 32,  # ready | non_interactive | has_telemetry_ext
        int(RunOutcome.NONE),
        int(ScreenKind.REWARD),
        70,
        80,
        115,
        5,
        0,
        0,
        19,
        len(mask_bytes),
    )
    telemetry = struct.pack("<HHBBBB", 14, 3, 2, 1, 1, 0)
    reply = header + mask_bytes + struct.pack("<I", len(obs_frame)) + obs_frame + telemetry

    tr = parse_transition_reply(reply, decode_obs=True)
    assert tr.telemetry_present is True
    assert tr.deck_size == 14
    assert tr.upgraded_count == 3
    assert tr.relic_count == 2
    assert tr.potion_count == 1
    assert tr.has_unclaimed_free_reward is True
