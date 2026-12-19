"""Full-run RL environment client over persistent loopback TCP (protocol v3)."""

from __future__ import annotations

import struct
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .action_mask import ACTION_COUNT, ACTION_MASK_BYTES
from .features import FastFeatureBatch, decode_fast_features
from .observation import ObservationSnapshot, RunOutcome, ScreenKind, decode_observation
from .runtime_isolation import (
    DEFAULT_GAME_ROOT,
    DEFAULT_HEADLESS_GAME_DIR,
    DEFAULT_HEADLESS_HOST_EXE,
    DEFAULT_WORKERS_ROOT,
    BridgeClient,
    JobObject,
    StdioBridgeClient,
    WorkerPaths,
    launch_headless_host,
    launch_worker,
    prepare_headless_host_worker,
    prepare_worker,
    wait_for_port,
)

# Transition reply header (little-endian):
# [status:u8][flags:u8][outcome:u8][screen_kind:u8]
# [hp:i32][max_hp:i32][gold:i32][total_floor:u16][alive_enemies:u16][total_enemy_hp:i32][steps:u32]
# [mask_len:u16]
_TRANSITION_HEADER = struct.Struct("<BBBBiiiHHiIH")
_OBS_LEN = struct.Struct("<I")
_TELEMETRY_EXT = struct.Struct("<HHBBBB")
_U16 = struct.Struct("<H")
_PAIR_U16 = struct.Struct("<HH")


@dataclass(frozen=True)
class Transition:
    observation: ObservationSnapshot | None
    obs_frame: bytes
    action_mask: tuple[bool, ...] | np.ndarray
    action_mask_bytes: bytes
    is_decision_ready: bool
    is_run_over: bool
    in_combat: bool
    non_interactive: bool
    outcome: RunOutcome
    screen_kind: ScreenKind
    hp: int
    max_hp: int
    gold: int
    total_floor: int
    alive_enemies: int
    total_enemy_hp: int
    steps_executed: int
    act_index: int = 0
    fast_features: FastFeatureBatch | None = None
    deck_size: int = 0
    upgraded_count: int = 0
    relic_count: int = 0
    potion_count: int = 0
    has_unclaimed_free_reward: bool = False
    telemetry_present: bool = False
    spire_obs_frame: bytes = b""
    spire_action_map: tuple[tuple[int, int], ...] = ()


def unpack_action_mask(mask_bytes: bytes) -> tuple[bool, ...]:
    if len(mask_bytes) != ACTION_MASK_BYTES:
        raise ValueError(f"expected {ACTION_MASK_BYTES} mask bytes, got {len(mask_bytes)}")
    return tuple(bool(mask_bytes[i // 8] & (1 << (i % 8))) for i in range(ACTION_COUNT))


def unpack_action_mask_np(mask_bytes: bytes) -> np.ndarray:
    if len(mask_bytes) != ACTION_MASK_BYTES:
        raise ValueError(f"expected {ACTION_MASK_BYTES} mask bytes, got {len(mask_bytes)}")
    arr = np.frombuffer(mask_bytes, dtype=np.uint8)
    return np.unpackbits(arr, bitorder="little")[:ACTION_COUNT].astype(np.bool_, copy=False)


def parse_transition_reply(reply: bytes, *, decode_obs: bool = True) -> Transition:
    if not reply:
        raise RuntimeError("empty bridge reply")
    if reply[0] != 0:
        raise RuntimeError(f"bridge error: {reply[1:].decode('utf-8', 'replace')}")
    if len(reply) < _TRANSITION_HEADER.size:
        raise RuntimeError(f"truncated transition header: {len(reply)} bytes")

    (
        _status,
        flags,
        outcome_raw,
        screen_raw,
        hp,
        max_hp,
        gold,
        total_floor,
        alive_enemies,
        total_enemy_hp,
        steps_executed,
        mask_len,
    ) = _TRANSITION_HEADER.unpack_from(reply, 0)

    offset = _TRANSITION_HEADER.size
    if mask_len != ACTION_MASK_BYTES or offset + mask_len + _OBS_LEN.size > len(reply):
        raise RuntimeError(f"invalid transition mask length: {mask_len}")
    mask_bytes = reply[offset : offset + mask_len]
    offset += mask_len

    (obs_len,) = _OBS_LEN.unpack_from(reply, offset)
    offset += _OBS_LEN.size
    if offset + obs_len > len(reply):
        raise RuntimeError(
            f"transition observation length mismatch: expected >= {offset + obs_len}, got {len(reply)}"
        )
    obs_frame = reply[offset : offset + obs_len]
    offset += obs_len

    has_fast_feat = bool(flags & 16)
    has_telemetry_ext = bool(flags & 32)
    has_spire_ext = bool(flags & 64)
    fast_features: FastFeatureBatch | None = None
    act_index = 0
    if has_fast_feat:
        if offset + _OBS_LEN.size > len(reply):
            raise RuntimeError("truncated fast feature length header")
        (feat_len,) = _OBS_LEN.unpack_from(reply, offset)
        offset += _OBS_LEN.size
        if offset + feat_len > len(reply):
            raise RuntimeError(
                f"transition fast feature length mismatch: expected >= {offset + feat_len}, got {len(reply)}"
            )
        fast_features, act_index = decode_fast_features(memoryview(reply)[offset : offset + feat_len])
        offset += feat_len

    deck_size = 0
    upgraded_count = 0
    relic_count = 0
    potion_count = 0
    has_unclaimed_free_reward = False
    if has_telemetry_ext:
        if offset + _TELEMETRY_EXT.size > len(reply):
            raise RuntimeError(
                f"transition telemetry length mismatch: expected >= {offset + _TELEMETRY_EXT.size}, got {len(reply)}"
            )
        deck_size, upgraded_count, relic_count, potion_count, reward_flags, _pad = _TELEMETRY_EXT.unpack_from(
            reply, offset
        )
        has_unclaimed_free_reward = bool(reward_flags & 1)
        offset += _TELEMETRY_EXT.size

    spire_obs_frame = b""
    spire_action_map: tuple[tuple[int, int], ...] = ()
    if has_spire_ext:
        if offset + _OBS_LEN.size > len(reply):
            raise RuntimeError("truncated spire teacher frame header")
        (spire_len,) = _OBS_LEN.unpack_from(reply, offset)
        offset += _OBS_LEN.size
        if offset + spire_len + _U16.size > len(reply):
            raise RuntimeError("truncated spire teacher frame payload")
        spire_obs_frame = reply[offset : offset + spire_len]
        offset += spire_len
        (pair_count,) = _U16.unpack_from(reply, offset)
        offset += _U16.size
        if offset + pair_count * _PAIR_U16.size > len(reply):
            raise RuntimeError("truncated spire teacher action map")
        pairs = []
        for _ in range(pair_count):
            aid, ci = _PAIR_U16.unpack_from(reply, offset)
            offset += _PAIR_U16.size
            pairs.append((aid, ci))
        spire_action_map = tuple(pairs)

    if offset != len(reply):
        raise RuntimeError(
            f"transition observation length mismatch: expected {offset}, got {len(reply)}"
        )

    observation: ObservationSnapshot | None = None
    if decode_obs or not has_fast_feat:
        observation = decode_observation(obs_frame)
        if not has_fast_feat:
            act_index = observation.summary.act_index

    mask: tuple[bool, ...] | np.ndarray = (
        unpack_action_mask(mask_bytes) if decode_obs else unpack_action_mask_np(mask_bytes)
    )

    return Transition(
        observation=observation,
        obs_frame=obs_frame,
        action_mask=mask,
        action_mask_bytes=mask_bytes,
        is_decision_ready=bool(flags & 1),
        is_run_over=bool(flags & 2),
        in_combat=bool(flags & 4),
        non_interactive=bool(flags & 8),
        outcome=RunOutcome(outcome_raw),
        screen_kind=ScreenKind(screen_raw),
        hp=hp,
        max_hp=max_hp,
        gold=gold,
        total_floor=total_floor,
        alive_enemies=alive_enemies,
        total_enemy_hp=total_enemy_hp,
        steps_executed=steps_executed,
        act_index=act_index,
        fast_features=fast_features,
        deck_size=deck_size,
        upgraded_count=upgraded_count,
        relic_count=relic_count,
        potion_count=potion_count,
        has_unclaimed_free_reward=has_unclaimed_free_reward,
        telemetry_present=has_telemetry_ext,
        spire_obs_frame=spire_obs_frame,
        spire_action_map=spire_action_map,
    )


class Sts2WorkerEnv:
    """Single isolated headless STS2 worker speaking S2RL protocol v3."""

    def __init__(
        self,
        worker_id: int = 0,
        *,
        backend: str = "godot",
        game_root: Path = DEFAULT_GAME_ROOT,
        workers_root: Path = DEFAULT_WORKERS_ROOT,
        headless_host_exe: Path = DEFAULT_HEADLESS_HOST_EXE,
        headless_game_dir: Path = DEFAULT_HEADLESS_GAME_DIR,
        fps_limit: int = 0,
        startup_timeout: float = 90.0,
        step_timeout: float = 120.0,
        job: JobObject | None = None,
        decode_obs: bool = True,
        use_stdio: bool = False,
        spire_obs_flags: int = 0,
        spire_vocab_dir: Path | None = None,
    ) -> None:
        if backend not in ("godot", "headless-host"):
            raise ValueError(f"unsupported worker backend: {backend!r}")
        self.worker_id = worker_id
        self.backend = backend
        self.decode_obs = decode_obs
        self.use_stdio = bool(use_stdio and backend == "headless-host")
        self.paths: WorkerPaths = (
            prepare_headless_host_worker(worker_id, workers_root=workers_root, clean=True)
            if backend == "headless-host"
            else prepare_worker(worker_id, workers_root=workers_root, clean=True, fps_limit=fps_limit)
        )
        self._owns_job = job is None
        self._job = job if job is not None else JobObject()
        self._proc: subprocess.Popen[bytes] | None = None
        self._stdout_file = None
        self._client: BridgeClient | StdioBridgeClient | None = None

        try:
            if backend == "headless-host":
                self._proc, self._stdout_file = launch_headless_host(
                    self.paths,
                    exe_path=headless_host_exe,
                    game_dir=headless_game_dir,
                    job=self._job,
                    use_stdio=self.use_stdio,
                    spire_obs_flags=spire_obs_flags,
                    spire_vocab_dir=spire_vocab_dir,
                )
            else:
                self._proc, self._stdout_file = launch_worker(
                    self.paths, game_root=game_root, job=self._job, fps_limit=fps_limit
                )
            if self.use_stdio:
                assert self._proc is not None
                self._client = StdioBridgeClient(self._proc)
            else:
                port = wait_for_port(self.paths, self._proc, timeout=startup_timeout)
                self._client = BridgeClient(port, timeout=step_timeout)
            self._wait_ready(startup_timeout)
            self.set_options(
                non_interactive=True,
                fast_mode_pref=2,
                compact_obs_hash=not self.decode_obs,
            )
        except Exception:
            self.close()
            raise

    def _wait_ready(self, timeout: float) -> None:
        assert self._client is not None
        deadline = time.perf_counter() + timeout
        while True:
            text = self._client.ping()
            if "startup_done=1" in text and "main_menu=1" in text:
                return
            if time.perf_counter() > deadline:
                raise TimeoutError(f"worker {self.worker_id} not ready: {text}")
            time.sleep(0.05)

    @property
    def pid(self) -> int | None:
        return self._proc.pid if self._proc is not None else None

    def ping(self) -> str:
        assert self._client is not None
        return self._client.ping()

    def set_options(
        self,
        *,
        non_interactive: bool = True,
        fast_mode_pref: int = 2,
        compact_obs_hash: bool = False,
        auto_skip_forced: bool = True,
    ) -> None:
        assert self._client is not None
        options_flags = (1 if compact_obs_hash else 0) | (0 if auto_skip_forced else 2)
        self._client.read_text(
            5,
            bytes([1 if non_interactive else 0, fast_mode_pref, options_flags]),
        )

    def reset(
        self,
        *,
        seed: str,
        character: str = "IRONCLAD",
        ascension: int = 10,
        debug_combat: bool = False,
    ) -> Transition:
        assert self._client is not None
        char_bytes = character.encode("utf-8")
        seed_bytes = seed.encode("utf-8")
        payload = (
            b"\x0a"
            + struct.pack("<H", len(char_bytes))
            + char_bytes
            + bytes([ascension & 0xFF, 1 if debug_combat else 0])
            + struct.pack("<H", len(seed_bytes))
            + seed_bytes
        )
        return parse_transition_reply(self._client.command(payload), decode_obs=self.decode_obs)

    def host_multiplayer_lobby(
        self,
        *,
        port: int,
        max_players: int,
        seed: str,
        character: str = "IRONCLAD",
        ascension: int = 10,
    ) -> str:
        assert self._client is not None
        char_bytes = character.encode("utf-8")
        seed_bytes = seed.encode("utf-8")
        body = (
            struct.pack("<HBBH", port & 0xFFFF, max_players & 0xFF, ascension & 0xFF, len(char_bytes))
            + char_bytes
            + struct.pack("<H", len(seed_bytes))
            + seed_bytes
        )
        return self._client.read_text(13, body)

    def join_multiplayer_lobby(
        self,
        *,
        port: int,
        net_id: int,
        character: str = "IRONCLAD",
    ) -> str:
        assert self._client is not None
        char_bytes = character.encode("utf-8")
        body = struct.pack("<HQH", port & 0xFFFF, net_id, len(char_bytes)) + char_bytes
        return self._client.read_text(14, body)

    def ready_and_start_multiplayer(self, *, expected_players: int) -> Transition:
        assert self._client is not None
        payload = b"\x0f" + bytes([expected_players & 0xFF])
        return parse_transition_reply(self._client.command(payload), decode_obs=self.decode_obs)

    def get_observation(self) -> Transition:
        assert self._client is not None
        return parse_transition_reply(self._client.command(b"\x0b"), decode_obs=self.decode_obs)

    def step(self, action_id: int) -> Transition:
        assert self._client is not None
        if action_id < 0 or action_id >= ACTION_COUNT:
            raise ValueError(f"action_id {action_id} out of [0, {ACTION_COUNT - 1}]")
        payload = b"\x0c" + struct.pack("<H", action_id)
        return parse_transition_reply(self._client.command(payload), decode_obs=self.decode_obs)

    def close(self) -> None:
        if self._client is not None:
            try:
                self._client.command(b"\x02")
            except Exception:
                pass
            self._client.close()
            self._client = None

        if self._proc is not None:
            if self._proc.poll() is None:
                try:
                    self._proc.wait(timeout=8.0)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait(timeout=5.0)
            self._proc = None

        if self._stdout_file is not None and not self._stdout_file.closed:
            self._stdout_file.close()
            self._stdout_file = None

        if self._owns_job and self._job is not None:
            self._job.close()
            self._job = None

    def __enter__(self) -> "Sts2WorkerEnv":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
