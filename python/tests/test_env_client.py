from __future__ import annotations

import struct

import pytest

from sts2_rl.action_mask import ACTION_COUNT, ACTION_MASK_BYTES, action_mask_bytes, build_action_mask
from sts2_rl.env_client import parse_transition_reply, unpack_action_mask
from sts2_rl.observation import RunOutcome, ScreenKind, encode_observation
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
