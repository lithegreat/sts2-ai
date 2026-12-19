"""Framed binary S2RL loopback TCP and stdio pipe bridge clients."""

from __future__ import annotations

import socket
import struct
import subprocess

from ..protocol import MAGIC, PROTOCOL_VERSION

FRAME_HEADER = struct.Struct("<4sHHI")
MAX_PAYLOAD_BYTES = 1_048_576


class _FramedBridge:
    """Shared S2RL binary request/response framing."""

    port: int = 0
    _kind: str = "bridge"

    def _send_all(self, data: bytes) -> None:
        raise NotImplementedError

    def _read_chunk(self, count: int) -> bytes:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError

    def __enter__(self):
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def command(self, payload: bytes) -> bytes:
        if not payload:
            raise ValueError("empty payload")
        self._send_all(FRAME_HEADER.pack(MAGIC, PROTOCOL_VERSION, 0, len(payload)) + payload)
        header = self._recv_exact(FRAME_HEADER.size)
        magic, version, flags, length = FRAME_HEADER.unpack(header)
        if magic != MAGIC or version != PROTOCOL_VERSION or flags != 0 or length > MAX_PAYLOAD_BYTES:
            raise RuntimeError(f"bad {self._kind} reply header: {header!r}")
        return self._recv_exact(length)

    def _recv_exact(self, count: int) -> bytes:
        chunks = bytearray()
        while len(chunks) < count:
            chunk = self._read_chunk(count - len(chunks))
            if not chunk:
                raise ConnectionError(f"{self._kind} closed connection")
            chunks.extend(chunk)
        return bytes(chunks)

    def ping(self) -> str:
        reply = self.command(b"\x01")
        if reply[0] != 0:
            raise RuntimeError(f"ping error: {reply[1:].decode('utf-8', 'replace')}")
        return reply[1:].decode("utf-8")

    def read_text(self, opcode: int, arg: bytes = b"") -> str:
        reply = self.command(bytes([opcode]) + arg)
        text = reply[1:].decode("utf-8", "replace")
        if reply[0] != 0:
            raise RuntimeError(f"opcode {opcode} error: {text}")
        return text


class BridgeClient(_FramedBridge):
    """Persistent loopback TCP connection speaking S2RL frames."""

    _kind = "tcp bridge"

    def __init__(self, port: int, timeout: float = 120.0) -> None:
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sock.settimeout(timeout)
        self.sock.connect(("127.0.0.1", port))
        self.port = port

    def _send_all(self, data: bytes) -> None:
        self.sock.sendall(data)

    def _read_chunk(self, count: int) -> bytes:
        return self.sock.recv(count)

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass


class StdioBridgeClient(_FramedBridge):
    """Zero-TCP binary pipe IPC client over child stdin/stdout."""

    _kind = "stdio bridge"

    def __init__(self, proc: subprocess.Popen[bytes]) -> None:
        if proc.stdin is None or proc.stdout is None:
            raise ValueError("process must be started with stdin=PIPE and stdout=PIPE")
        self._stdin = proc.stdin
        self._stdout = proc.stdout
        self.port = 0

    def _send_all(self, data: bytes) -> None:
        self._stdin.write(data)
        self._stdin.flush()

    def _read_chunk(self, count: int) -> bytes:
        return self._stdout.read(count)

    def close(self) -> None:
        for stream in (self._stdin, self._stdout):
            try:
                stream.close()
            except OSError:
                pass
