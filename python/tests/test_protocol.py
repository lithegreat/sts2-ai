from __future__ import annotations

import struct

import pytest

from sts2_rl.protocol import (
    ENVELOPE_BYTES,
    HEADER_FLAGS,
    MAGIC,
    MAX_PAYLOAD_BYTES,
    PROTOCOL_VERSION,
    ProtocolError,
    pack_frame,
    unpack_frame,
)


def test_frame_layout_and_roundtrip() -> None:
    payload = b"\x00\x01\x02payload\xff"
    frame = pack_frame(payload)

    assert len(frame) == ENVELOPE_BYTES + len(payload)
    assert frame[:4] == MAGIC == b"S2RL"
    version, flags, length = struct.unpack_from("<HHI", frame, 4)
    assert version == PROTOCOL_VERSION == 2
    assert flags == HEADER_FLAGS == 0
    assert length == len(payload)
    assert frame[ENVELOPE_BYTES:] == payload
    assert unpack_frame(frame) == payload


def test_empty_payload_is_valid() -> None:
    frame = pack_frame(b"")
    assert len(frame) == ENVELOPE_BYTES
    assert unpack_frame(frame) == b""


@pytest.mark.parametrize("payload", [b"x" * 1, b"y" * 4096, b"z" * MAX_PAYLOAD_BYTES])
def test_payload_boundaries_accepted(payload: bytes) -> None:
    assert unpack_frame(pack_frame(payload)) == payload


def test_oversized_payload_rejected() -> None:
    with pytest.raises(ProtocolError, match="too large"):
        pack_frame(b"x" * (MAX_PAYLOAD_BYTES + 1))


def test_bad_magic_rejected() -> None:
    frame = bytearray(pack_frame(b"abc"))
    frame[0] = ord("X")
    with pytest.raises(ProtocolError, match="bad magic"):
        unpack_frame(frame)


def test_bad_version_rejected() -> None:
    frame = bytearray(pack_frame(b"abc"))
    struct.pack_into("<H", frame, 4, 1)
    with pytest.raises(ProtocolError, match="unsupported protocol version"):
        unpack_frame(frame)


def test_bad_flags_rejected() -> None:
    frame = bytearray(pack_frame(b"abc"))
    struct.pack_into("<H", frame, 6, 1)
    with pytest.raises(ProtocolError, match="unsupported header flags"):
        unpack_frame(frame)


def test_truncated_and_trailing_frames_rejected() -> None:
    frame = pack_frame(b"abc")
    with pytest.raises(ProtocolError, match="shorter"):
        unpack_frame(frame[:ENVELOPE_BYTES - 1])
    with pytest.raises(ProtocolError, match="length mismatch"):
        unpack_frame(frame[:-1])
    with pytest.raises(ProtocolError, match="length mismatch"):
        unpack_frame(frame + b"\x00")


def test_declared_length_mismatch_rejected() -> None:
    frame = bytearray(pack_frame(b"abc"))
    struct.pack_into("<I", frame, 8, 4)
    with pytest.raises(ProtocolError, match="length mismatch"):
        unpack_frame(frame)


def test_declared_length_over_limit_rejected_even_if_truncated() -> None:
    frame = bytearray(pack_frame(b"abc"))
    struct.pack_into("<I", frame, 8, MAX_PAYLOAD_BYTES + 1)
    with pytest.raises(ProtocolError, match="exceeds limit"):
        unpack_frame(frame)
