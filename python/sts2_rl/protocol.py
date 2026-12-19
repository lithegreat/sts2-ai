"""Compact binary framing for the S2RL loopback protocol."""

from __future__ import annotations

import struct

MAGIC = b"S2RL"
PROTOCOL_VERSION = 4
HEADER_FLAGS = 0
HEADER_FIELDS_BYTES = 8
LENGTH_PREFIX_BYTES = 4
ENVELOPE_BYTES = HEADER_FIELDS_BYTES + LENGTH_PREFIX_BYTES
MAX_PAYLOAD_BYTES = 65536

_ENVELOPE_PREFIX = struct.Struct("<4sHHI")


class ProtocolError(ValueError):
    """Raised for malformed or unsupported S2RL frames."""


def pack_frame(payload: bytes) -> bytes:
    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise ProtocolError("payload must be bytes-like")
    raw = bytes(payload)
    if len(raw) > MAX_PAYLOAD_BYTES:
        raise ProtocolError(f"payload too large: {len(raw)} > {MAX_PAYLOAD_BYTES}")
    return _ENVELOPE_PREFIX.pack(MAGIC, PROTOCOL_VERSION, HEADER_FLAGS, len(raw)) + raw


def unpack_frame(frame: bytes | bytearray | memoryview) -> bytes:
    raw = bytes(frame)
    if len(raw) < ENVELOPE_BYTES:
        raise ProtocolError("frame is shorter than the S2RL envelope")
    magic, version, flags, payload_length = _ENVELOPE_PREFIX.unpack_from(raw, 0)
    if magic != MAGIC:
        raise ProtocolError(f"bad magic: {magic!r}")
    if version != PROTOCOL_VERSION:
        raise ProtocolError(f"unsupported protocol version: {version}")
    if flags != HEADER_FLAGS:
        raise ProtocolError(f"unsupported header flags: {flags}")
    if payload_length > MAX_PAYLOAD_BYTES:
        raise ProtocolError(f"payload length exceeds limit: {payload_length}")
    expected = ENVELOPE_BYTES + payload_length
    if len(raw) != expected:
        raise ProtocolError(f"frame length mismatch: expected {expected}, got {len(raw)}")
    return raw[ENVELOPE_BYTES:]
