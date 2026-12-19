"""Multi-process Actor Sharding (ShardedVecEnv) to scale past the single-process Python GIL.

Partitions ``num_workers`` across ``num_shards`` independent spawned Python child processes,
each owning its own GIL, its own ``Sts2VecEnv`` (with disjoint ``worker_id_offset`` and
disjoint ``SeedDomain.TRAINING`` seed slice), and its own Windows JobObject.
"""

from __future__ import annotations

import multiprocessing as mp
from dataclasses import replace
from typing import Any, Sequence

from .features import FastFeatureBatch, FeatureBatch
from .reward import EpisodeSummary
from .vec_env import AuxStepMeta, Sts2VecEnv, VecEnvConfig, VecStepResult


def _shard_worker_main(conn: Any, cfg: VecEnvConfig) -> None:
    env: Sts2VecEnv | None = None
    try:
        env = Sts2VecEnv(cfg)
        conn.send(("ready", env.num_workers))
        while True:
            msg = conn.recv()
            cmd = msg[0]
            if cmd == "reset":
                feats, masks, _ = env.reset(explicit_seeds=msg[1])
                conn.send(("ok", feats, masks))
            elif cmd == "step":
                res = env.step(msg[1])
                conn.send(
                    (
                        "ok",
                        res.features,
                        res.action_masks,
                        res.rewards,
                        res.terminated,
                        res.truncated,
                        res.completed_episodes,
                        res.aux_meta,
                    )
                )
            elif cmd == "set_shaping_scale":
                env.set_shaping_scale(float(msg[1]))
                conn.send(("ok",))
            elif cmd == "close":
                conn.send(("ok",))
                break
            else:
                conn.send(("err", f"unknown shard command: {cmd!r}"))
    except Exception as exc:  # pragma: no cover - child error propagation
        try:
            conn.send(("err", repr(exc)))
        except Exception:
            pass
    finally:
        if env is not None:
            env.close()
        conn.close()


class ShardedVecEnv:
    """Multi-process vectorized environment distributing workers across K isolated Python shards."""

    def __init__(
        self,
        config: VecEnvConfig,
        *,
        num_shards: int = 2,
        shard_seed_stride: int = 10_000_000,
    ) -> None:
        config.validate()
        if num_shards <= 0:
            raise ValueError("num_shards must be positive")
        self.config = config
        self.num_shards = min(int(num_shards), config.num_workers)
        self._ctx = mp.get_context("spawn")
        self._procs: list[mp.Process] = []
        self._conns: list[Any] = []
        self._shard_sizes: list[int] = []
        self._closed = False

        base = config.num_workers // self.num_shards
        rem = config.num_workers % self.num_shards
        offset = 0
        try:
            for sid in range(self.num_shards):
                n = base + (1 if sid < rem else 0)
                if n <= 0:
                    continue
                shard_cfg = replace(
                    config,
                    num_workers=n,
                    worker_id_offset=config.worker_id_offset + offset,
                    seed_start=config.seed_start + sid * shard_seed_stride,
                )
                parent_conn, child_conn = self._ctx.Pipe(duplex=True)
                proc = self._ctx.Process(
                    target=_shard_worker_main,
                    args=(child_conn, shard_cfg),
                    name=f"sts2-actor-shard-{sid}",
                    daemon=True,
                )
                proc.start()
                child_conn.close()
                self._procs.append(proc)
                self._conns.append(parent_conn)
                self._shard_sizes.append(n)
                offset += n

            for conn in self._conns:
                reply = conn.recv()
                if reply[0] != "ready":
                    raise RuntimeError(f"Actor shard failed to start: {reply}")
        except Exception:
            self.close()
            raise

    @property
    def num_workers(self) -> int:
        return sum(self._shard_sizes)

    def reset(
        self, *, explicit_seeds: Sequence[int] | None = None
    ) -> tuple[list[FeatureBatch | FastFeatureBatch], list[Any]]:
        pos = 0
        for conn, n in zip(self._conns, self._shard_sizes):
            slice_seeds = None if explicit_seeds is None else list(explicit_seeds[pos : pos + n])
            conn.send(("reset", slice_seeds))
            pos += n
        feats: list[FeatureBatch | FastFeatureBatch] = []
        masks: list[Any] = []
        for conn in self._conns:
            reply = conn.recv()
            if reply[0] != "ok":
                raise RuntimeError(f"Actor shard reset error: {reply}")
            feats.extend(reply[1])
            masks.extend(reply[2])
        return feats, masks

    def step(self, actions: Sequence[int]) -> VecStepResult:
        if len(actions) != self.num_workers:
            raise ValueError(f"expected {self.num_workers} actions, got {len(actions)}")
        pos = 0
        for conn, n in zip(self._conns, self._shard_sizes):
            conn.send(("step", [int(a) for a in actions[pos : pos + n]]))
            pos += n
        feats: list[FeatureBatch] = []
        masks: list[tuple[bool, ...]] = []
        rewards: list[float] = []
        terms: list[bool] = []
        truncs: list[bool] = []
        eps: list[EpisodeSummary] = []
        aux_list: list[AuxStepMeta] = []
        for conn in self._conns:
            reply = conn.recv()
            if reply[0] != "ok":
                raise RuntimeError(f"Actor shard step error: {reply}")
            feats.extend(reply[1])
            masks.extend(reply[2])
            rewards.extend(reply[3])
            terms.extend(reply[4])
            truncs.extend(reply[5])
            eps.extend(reply[6])
            aux_list.extend(reply[7])
        return VecStepResult(
            features=feats,
            action_masks=masks,
            rewards=rewards,
            terminated=terms,
            truncated=truncs,
            completed_episodes=eps,
            transitions=[],
            aux_meta=tuple(aux_list),
        )

    def set_shaping_scale(self, scale: float) -> None:
        for conn in self._conns:
            conn.send(("set_shaping_scale", float(scale)))
        for conn in self._conns:
            _ = conn.recv()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for conn in self._conns:
            try:
                conn.send(("close",))
                if conn.poll(5.0):
                    _ = conn.recv()
            except Exception:
                pass
            try:
                conn.close()
            except Exception:
                pass
        for proc in self._procs:
            proc.join(timeout=10.0)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=3.0)
        self._conns.clear()
        self._procs.clear()

    def __enter__(self) -> "ShardedVecEnv":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


__all__ = ["ShardedVecEnv"]
