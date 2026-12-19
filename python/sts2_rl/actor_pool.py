"""Multi-process asynchronous Actor-Learner pool breaking the single-process Python GIL.

Each spawned Actor process owns:
- Its own Python GIL and disjoint slice of headless STS2 workers (disjoint SeedDomain.TRAINING seeds + JobObject);
- Its own inference copy of EntityTokenTransformer (bf16 + optional BucketedInferenceGraph);
- Its own EpisodeGatedRolloutBuffer computing full-episode aux targets & un-truncated Macro/Micro GAE locally;
- Compact contiguous NumPy serialization (PackedTrajectoryChunk) streamed over multiprocessing.Queue to the Learner.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import os
import queue
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .action_mask import ACTION_COUNT, HAND_SLOTS, POTION_SLOTS, SELECT_OPTION_SLOTS
from .features import FEATURE_DIM, FastFeatureBatch
from .model import EntityTokenTransformer, ModelConfig
from .observation import MAX_ALLIES, MAX_ENEMIES
from .ppo.batching import GpuSampleBlock
from .ppo.config import PPOConfig, PopArtNormalizer
from .ppo.inference import BucketedInferenceGraph, select_actions
from .ppo.rollout import EpisodeGatedRolloutBuffer, VariableRolloutBuffer
from .reward import EpisodeSummary
from .vec_env import Sts2VecEnv, VecEnvConfig

logger = logging.getLogger(__name__)

_PTR_TOTAL = HAND_SLOTS + POTION_SLOTS + MAX_ENEMIES + MAX_ALLIES + SELECT_OPTION_SLOTS
_PTR_P1 = HAND_SLOTS
_PTR_P2 = _PTR_P1 + POTION_SLOTS
_PTR_P3 = _PTR_P2 + MAX_ENEMIES
_PTR_P4 = _PTR_P3 + MAX_ALLIES


@dataclass
class PackedTrajectoryChunk:
    """Compact contiguous NumPy representation of a rollout chunk for low-overhead IPC."""

    actor_id: int
    weight_version: int
    num_steps: int
    lengths: np.ndarray        # [M] int32
    flat_feat: np.ndarray      # [SumL, FEATURE_DIM] float32
    flat_meta: np.ndarray      # [7, SumL] int16
    ptrs: np.ndarray           # [M, _PTR_TOTAL] int16
    action_masks: np.ndarray   # [M, ACTION_COUNT] bool
    actions: np.ndarray        # [M] int64
    log_probs: np.ndarray      # [M] float32
    values: np.ndarray         # [M] float32
    advantages: np.ndarray     # [M] float32
    returns: np.ndarray        # [M] float32
    max_probs: np.ndarray      # [M] float32
    aux_win_t: np.ndarray      # [M] float32
    aux_win_m: np.ndarray      # [M] float32
    aux_hp_t: np.ndarray       # [M] float32
    aux_hp_m: np.ndarray       # [M] float32
    aux_fl_t: np.ndarray       # [M] float32
    aux_fl_m: np.ndarray       # [M] float32
    episodes: list[EpisodeSummary]
    ban_ids: np.ndarray | None = None
    plan_ids: np.ndarray | None = None


def pack_buffer_to_chunk(
    buf: EpisodeGatedRolloutBuffer | VariableRolloutBuffer,
    *,
    actor_id: int,
    weight_version: int,
    episodes: list[EpisodeSummary],
) -> PackedTrajectoryChunk:
    """Pack a finalized rollout buffer into contiguous NumPy arrays for zero-object IPC."""
    feats, masks, actions, log_probs, values, advantages, returns = buf.flatten()
    win_t, win_m, hp_t, hp_m, fl_t, fl_m = buf.flatten_aux()
    max_probs = buf.flatten_max_probs()
    ban_ids, plan_ids = buf.flatten_conditioning()

    m = len(feats)
    lengths = np.asarray([int(f.token_count) for f in feats], dtype=np.int32)
    total_tokens = int(lengths.sum())
    all_fast = m > 0 and all(isinstance(f, FastFeatureBatch) for f in feats)

    if all_fast:
        flat_feat = np.concatenate([f.token_features for f in feats], axis=0).astype(np.float32, copy=False)  # type: ignore[arg-type]
        flat_meta = np.empty((7, total_tokens), dtype=np.int16)
        flat_meta[0] = np.concatenate([f.token_types for f in feats], axis=0)  # type: ignore[arg-type]
        flat_meta[1] = np.concatenate([f.primary_ids for f in feats], axis=0)  # type: ignore[arg-type]
        flat_meta[2] = np.concatenate([f.secondary_ids for f in feats], axis=0)  # type: ignore[arg-type]
        flat_meta[3] = np.concatenate([f.tertiary_ids for f in feats], axis=0)  # type: ignore[arg-type]
        flat_meta[4] = np.concatenate([f.owner_ids for f in feats], axis=0)  # type: ignore[arg-type]
        flat_meta[5] = np.concatenate([f.slot_ids for f in feats], axis=0)  # type: ignore[arg-type]
        flat_meta[6] = np.concatenate([f.subtype_ids for f in feats], axis=0)  # type: ignore[arg-type]
        if feats[0].ptr_array is not None:  # type: ignore[union-attr]
            ptrs = np.stack([f.ptr_array for f in feats], axis=0).astype(np.int16, copy=False)  # type: ignore[union-attr]
        else:
            ptrs = np.empty((m, _PTR_TOTAL), dtype=np.int16)
            for i, f in enumerate(feats):
                ptrs[i, :_PTR_P1] = f.hand_token_indices
                ptrs[i, _PTR_P1:_PTR_P2] = f.potion_token_indices
                ptrs[i, _PTR_P2:_PTR_P3] = f.enemy_token_indices
                ptrs[i, _PTR_P3:_PTR_P4] = f.ally_token_indices
                ptrs[i, _PTR_P4:] = f.option_token_indices
    else:
        flat_feat = np.empty((total_tokens, FEATURE_DIM), dtype=np.float32)
        flat_meta = np.empty((7, total_tokens), dtype=np.int16)
        ptrs = np.empty((m, _PTR_TOTAL), dtype=np.int16)
        pos = 0
        for i, f in enumerate(feats):
            k = int(lengths[i])
            flat_feat[pos : pos + k] = f.token_features
            flat_meta[0, pos : pos + k] = f.token_types
            flat_meta[1, pos : pos + k] = f.primary_ids
            flat_meta[2, pos : pos + k] = f.secondary_ids
            flat_meta[3, pos : pos + k] = f.tertiary_ids
            flat_meta[4, pos : pos + k] = f.owner_ids
            flat_meta[5, pos : pos + k] = f.slot_ids
            flat_meta[6, pos : pos + k] = f.subtype_ids
            ptrs[i, :_PTR_P1] = f.hand_token_indices
            ptrs[i, _PTR_P1:_PTR_P2] = f.potion_token_indices
            ptrs[i, _PTR_P2:_PTR_P3] = f.enemy_token_indices
            ptrs[i, _PTR_P3:_PTR_P4] = f.ally_token_indices
            ptrs[i, _PTR_P4:] = f.option_token_indices
            pos += k

    amask_arr = np.stack(masks, axis=0) if (m > 0 and isinstance(masks[0], np.ndarray)) else np.asarray(masks, dtype=np.bool_)
    return PackedTrajectoryChunk(
        actor_id=actor_id,
        weight_version=weight_version,
        num_steps=m,
        lengths=lengths,
        flat_feat=flat_feat,
        flat_meta=flat_meta,
        ptrs=ptrs,
        action_masks=amask_arr,
        actions=np.asarray(actions, dtype=np.int64),
        log_probs=np.asarray(log_probs, dtype=np.float32),
        values=np.asarray(values, dtype=np.float32),
        advantages=np.asarray(advantages, dtype=np.float32),
        returns=np.asarray(returns, dtype=np.float32),
        max_probs=np.asarray(max_probs, dtype=np.float32),
        aux_win_t=np.asarray(win_t, dtype=np.float32),
        aux_win_m=np.asarray(win_m, dtype=np.float32),
        aux_hp_t=np.asarray(hp_t, dtype=np.float32),
        aux_hp_m=np.asarray(hp_m, dtype=np.float32),
        aux_fl_t=np.asarray(fl_t, dtype=np.float32),
        aux_fl_m=np.asarray(fl_m, dtype=np.float32),
        episodes=episodes,
        ban_ids=ban_ids,
        plan_ids=plan_ids,
    )


class PackedRolloutBatch:
    """Merged batch of PackedTrajectoryChunks with RolloutBuffer-compatible API + direct GPU upload."""

    def __init__(self, chunks: list[PackedTrajectoryChunk]) -> None:
        if not chunks:
            raise ValueError("chunks must be non-empty")
        self.lengths = np.concatenate([c.lengths for c in chunks], axis=0)
        self.flat_feat = np.concatenate([c.flat_feat for c in chunks], axis=0)
        self.flat_meta = np.concatenate([c.flat_meta for c in chunks], axis=1)
        self.ptrs = np.concatenate([c.ptrs for c in chunks], axis=0)
        self.action_masks = np.concatenate([c.action_masks for c in chunks], axis=0)
        self.actions = np.concatenate([c.actions for c in chunks], axis=0)
        self.log_probs = np.concatenate([c.log_probs for c in chunks], axis=0)
        self.values = np.concatenate([c.values for c in chunks], axis=0)
        self.advantages = np.concatenate([c.advantages for c in chunks], axis=0)
        self.returns = np.concatenate([c.returns for c in chunks], axis=0)
        self.max_probs = np.concatenate([c.max_probs for c in chunks], axis=0)
        self.aux_win_t = np.concatenate([c.aux_win_t for c in chunks], axis=0)
        self.aux_win_m = np.concatenate([c.aux_win_m for c in chunks], axis=0)
        self.aux_hp_t = np.concatenate([c.aux_hp_t for c in chunks], axis=0)
        self.aux_hp_m = np.concatenate([c.aux_hp_m for c in chunks], axis=0)
        self.aux_fl_t = np.concatenate([c.aux_fl_t for c in chunks], axis=0)
        self.aux_fl_m = np.concatenate([c.aux_fl_m for c in chunks], axis=0)

        has_bans = any(c.ban_ids is not None for c in chunks)
        has_plans = any(c.plan_ids is not None for c in chunks)
        if has_bans:
            ban_parts = [
                c.ban_ids if c.ban_ids is not None else np.zeros((c.num_steps, 48), dtype=np.int64)
                for c in chunks
            ]
            self.ban_ids: np.ndarray | None = np.concatenate(ban_parts, axis=0)
        else:
            self.ban_ids = None
        if has_plans:
            plan_parts = [
                c.plan_ids if c.plan_ids is not None else np.zeros((c.num_steps,), dtype=np.int64)
                for c in chunks
            ]
            self.plan_ids: np.ndarray | None = np.concatenate(plan_parts, axis=0)
        else:
            self.plan_ids = None

        self._features_cache: list[FastFeatureBatch] | None = None
        self._masks_cache: list[np.ndarray] | None = None

    def _build_views(self) -> tuple[list[FastFeatureBatch], list[np.ndarray]]:
        if self._features_cache is not None and self._masks_cache is not None:
            return self._features_cache, self._masks_cache
        n = int(len(self.lengths))
        feats: list[FastFeatureBatch] = []
        pos = 0
        t_arr, p_arr, s_arr, te_arr, o_arr, sl_arr, sub_arr = self.flat_meta
        for i in range(n):
            k = int(self.lengths[i])
            end = pos + k
            pr = self.ptrs[i]
            feats.append(FastFeatureBatch(
                token_features=self.flat_feat[pos:end],
                token_types=t_arr[pos:end],
                primary_ids=p_arr[pos:end],
                secondary_ids=s_arr[pos:end],
                tertiary_ids=te_arr[pos:end],
                owner_ids=o_arr[pos:end],
                slot_ids=sl_arr[pos:end],
                subtype_ids=sub_arr[pos:end],
                hand_token_indices=pr[:_PTR_P1],
                potion_token_indices=pr[_PTR_P1:_PTR_P2],
                enemy_token_indices=pr[_PTR_P2:_PTR_P3],
                ally_token_indices=pr[_PTR_P3:_PTR_P4],
                option_token_indices=pr[_PTR_P4:],
                ptr_array=pr,
            ))
            pos = end
        masks = [self.action_masks[i] for i in range(n)]
        self._features_cache = feats
        self._masks_cache = masks
        return feats, masks

    def flatten(self) -> tuple[list[FastFeatureBatch], list[np.ndarray], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        feats, masks = self._build_views()
        return feats, masks, self.actions, self.log_probs, self.values, self.advantages, self.returns

    def flatten_aux(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return self.aux_win_t, self.aux_win_m, self.aux_hp_t, self.aux_hp_m, self.aux_fl_t, self.aux_fl_m

    def flatten_max_probs(self) -> np.ndarray:
        return self.max_probs

    def flatten_conditioning(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        return self.ban_ids, self.plan_ids


def _actor_process_main(
    actor_id: int,
    vec_cfg: VecEnvConfig,
    model_cfg_dict: dict[str, Any],
    ppo_cfg_dict: dict[str, Any],
    device_str: str,
    use_cuda_graphs: bool,
    chunk_steps: int,
    weights_path_str: str,
    shared_version: Any,
    shared_shaping: Any,
    stop_event: Any,
    out_queue: Any,
    ready_queue: Any,
) -> None:
    """Dedicated Actor process with its own Python GIL, workers, CUDA inference, and local GAE."""
    try:
        device = torch.device(device_str)
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        model_cfg = ModelConfig(**model_cfg_dict)
        ppo_cfg = PPOConfig(**ppo_cfg_dict)
        model = EntityTokenTransformer(model_cfg).to(device)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

        actor_graph = (
            BucketedInferenceGraph(model, device=device, use_bf16=ppo_cfg.use_bf16)
            if (use_cuda_graphs and device.type == "cuda")
            else None
        )
        weights_path = Path(weights_path_str)
        local_version = -1
        popart: PopArtNormalizer | None = None

        def _maybe_reload_weights() -> None:
            nonlocal local_version, popart
            target_v = int(shared_version.value)
            if target_v <= local_version or not weights_path.exists():
                return
            for _attempt in range(5):
                try:
                    payload = torch.load(weights_path, map_location=device, weights_only=False)
                    model.load_state_dict(payload["model_state"])
                    model.eval()
                    model.invalidate_eval_cache()
                    pa_state = payload.get("popart_state")
                    popart = PopArtNormalizer.from_state_dict(pa_state) if pa_state is not None else None
                    local_version = int(payload.get("version", target_v))
                    return
                except Exception:
                    time.sleep(0.01)

        _maybe_reload_weights()

        def _infer(f: list, m: list, ban_arr: np.ndarray | None = None, plan_arr: np.ndarray | None = None) -> tuple[np.ndarray, ...]:
            return select_actions(
                model, f, m, device=device, use_bf16=ppo_cfg.use_bf16, greedy=False,
                combat_temperature=ppo_cfg.combat_temperature, strategic_temperature=ppo_cfg.strategic_temperature,
                strategic_epsilon=ppo_cfg.strategic_epsilon, exploration_by_screen=ppo_cfg.exploration_by_screen,
                potion_exploration_eps=ppo_cfg.potion_exploration_eps, choice_uniform=ppo_cfg.use_choice_uniform,
                popart=popart, return_max_probs=True, banned_card_ids=ban_arr, plan_id=plan_arr,
                cuda_graph_runner=actor_graph,
            )

        use_ep_gated = ppo_cfg.episode_gated_rollout
        buf: EpisodeGatedRolloutBuffer | VariableRolloutBuffer = (
            EpisodeGatedRolloutBuffer(
                vec_cfg.num_workers,
                segment_len=ppo_cfg.rollout_steps,
                max_pending_steps=ppo_cfg.max_pending_steps,
                stitch_segments=ppo_cfg.stitch_segments,
            )
            if use_ep_gated
            else VariableRolloutBuffer(vec_cfg.num_workers)
        )

        with Sts2VecEnv(vec_cfg) as env:
            env.reset()
            ready_queue.put(("ready", actor_id, vec_cfg.num_workers))

            while not stop_event.is_set():
                _maybe_reload_weights()
                env.set_shaping_scale(float(shared_shaping.value))
                if not isinstance(buf, EpisodeGatedRolloutBuffer):
                    buf.reset()

                last_vals, eps, _steps = env.collect_async_rollout(chunk_steps, buf, _infer, pass_conditioning=True)
                if stop_event.is_set():
                    break

                if isinstance(buf, EpisodeGatedRolloutBuffer):
                    buf.compute_gae(
                        last_vals,
                        gamma=ppo_cfg.effective_gae_gamma,
                        gae_lambda=ppo_cfg.gae_lambda,
                        macro_micro=ppo_cfg.macro_micro_gae,
                        macro_gae_lambda=ppo_cfg.macro_gae_lambda,
                        max_batch_steps=None,
                    )
                else:
                    buf.compute_gae(
                        last_vals,
                        gamma=ppo_cfg.effective_gae_gamma,
                        gae_lambda=ppo_cfg.gae_lambda,
                        macro_micro=ppo_cfg.macro_micro_gae,
                        macro_gae_lambda=ppo_cfg.macro_gae_lambda,
                    )

                chunk = pack_buffer_to_chunk(buf, actor_id=actor_id, weight_version=local_version, episodes=eps)
                while not stop_event.is_set():
                    try:
                        out_queue.put(chunk, timeout=0.2)
                        break
                    except queue.Full:
                        _maybe_reload_weights()
    except BaseException as exc:  # pragma: no cover - child error propagation
        try:
            ready_queue.put(("err", actor_id, repr(exc)))
        except Exception:
            pass


class AsyncActorPool:
    """Manages K independent spawned Actor processes streaming packed rollout chunks to the Learner."""

    def __init__(
        self,
        *,
        num_actors: int,
        base_vec_cfg: VecEnvConfig,
        model_cfg: ModelConfig,
        ppo_cfg: PPOConfig,
        run_dir: Path,
        actor_device: str,
        use_cuda_graphs: bool = True,
        max_staleness: int = 8,
        seed_stride: int = 20_000_000,
    ) -> None:
        if num_actors <= 0:
            raise ValueError("num_actors must be positive")
        self.num_actors = min(int(num_actors), base_vec_cfg.num_workers)
        self.max_staleness = max(1, int(max_staleness))
        self.weights_path = run_dir / "_live_actor_weights.pt"
        self._ctx = mp.get_context("spawn")
        self._shared_version = self._ctx.Value("q", 0)
        self._shared_shaping = self._ctx.Value("d", 1.0)
        self._stop_event = self._ctx.Event()
        self._out_queue: Any = self._ctx.Queue(maxsize=max(4, self.num_actors * 2))
        self._ready_queue: Any = self._ctx.Queue()
        self._procs: list[Any] = []
        self._started = False

        self._base_vec_cfg = base_vec_cfg
        self._model_cfg_dict = asdict(model_cfg)
        self._ppo_cfg_dict = asdict(ppo_cfg)
        self._actor_device = actor_device
        self._use_cuda_graphs = use_cuda_graphs
        self._seed_stride = seed_stride
        self._total_workers = base_vec_cfg.num_workers
        self._seed_cursor = base_vec_cfg.seed_start
        self._hard_floor_threshold = base_vec_cfg.hard_floor_threshold
        self._card_ban_prob = base_vec_cfg.card_ban_prob
        self._chunk_steps_per_actor = max(64, (base_vec_cfg.num_workers * ppo_cfg.rollout_steps) // self.num_actors)

    @property
    def active_workers(self) -> int:
        return self._total_workers

    @property
    def seed_cursor(self) -> int:
        return self._seed_cursor

    @property
    def hard_floor_threshold(self) -> int:
        return self._hard_floor_threshold

    def set_hard_floor_threshold(self, floor: int) -> None:
        self._hard_floor_threshold = max(1, int(floor))

    @property
    def card_ban_prob(self) -> float:
        return self._card_ban_prob

    def set_card_ban_prob(self, prob: float) -> None:
        self._card_ban_prob = float(prob)

    def publish_weights(
        self,
        model: EntityTokenTransformer,
        *,
        version: int,
        popart: PopArtNormalizer | None = None,
    ) -> None:
        """Atomically publish lightweight weights for all Actor processes to hot-reload."""
        state_cpu = {
            k: (v.detach().to(device="cpu", dtype=torch.bfloat16) if v.is_floating_point() else v.detach().cpu())
            for k, v in model.state_dict().items()
        }
        payload = {
            "version": int(version),
            "model_state": state_cpu,
            "popart_state": popart.state_dict() if popart is not None else None,
        }
        tmp = self.weights_path.with_name(f"{self.weights_path.name}.tmp.{os.getpid()}")
        torch.save(payload, tmp)
        os.replace(tmp, self.weights_path)
        self._shared_version.value = int(version)

    def set_shaping_scale(self, scale: float) -> None:
        self._shared_shaping.value = float(scale)

    def start(
        self,
        initial_model: EntityTokenTransformer,
        *,
        popart: PopArtNormalizer | None = None,
        initial_version: int = 0,
    ) -> None:
        if self._started:
            return
        self.publish_weights(initial_model, version=int(initial_version), popart=popart)

        base_w = self._base_vec_cfg.num_workers // self.num_actors
        rem_w = self._base_vec_cfg.num_workers % self.num_actors
        offset = 0
        for aid in range(self.num_actors):
            nw = base_w + (1 if aid < rem_w else 0)
            if nw <= 0:
                continue
            shard_cfg = replace(
                self._base_vec_cfg,
                num_workers=nw,
                worker_id_offset=self._base_vec_cfg.worker_id_offset + aid * max(10_000, nw),
                seed_start=self._base_vec_cfg.seed_start + aid * self._seed_stride,
                auto_workers=False,
                unbounded_workers=False,
            )
            chunk_steps = max(1024, nw * min(int(self._ppo_cfg_dict["rollout_steps"]), 64))
            proc = self._ctx.Process(
                target=_actor_process_main,
                args=(
                    aid, shard_cfg, self._model_cfg_dict, self._ppo_cfg_dict,
                    self._actor_device, self._use_cuda_graphs, chunk_steps,
                    str(self.weights_path), self._shared_version, self._shared_shaping,
                    self._stop_event, self._out_queue, self._ready_queue,
                ),
                name=f"sts2-actor-proc-{aid}",
                daemon=True,
            )
            proc.start()
            self._procs.append(proc)
            offset += nw

        ready_count = 0
        deadline = time.perf_counter() + 180.0
        while ready_count < len(self._procs):
            remaining = max(0.5, deadline - time.perf_counter())
            try:
                msg = self._ready_queue.get(timeout=remaining)
            except queue.Empty as exc:
                self.close()
                raise RuntimeError(f"Timed out waiting for {len(self._procs)} actor processes ({ready_count} ready)") from exc
            if msg[0] == "ready":
                ready_count += 1
            else:
                self.close()
                raise RuntimeError(f"Actor process {msg[1]} failed to start: {msg[2]}")

        self._started = True
        logger.info("AsyncActorPool ready: %d actor processes (%d total workers)", len(self._procs), self._total_workers)

    def collect_batch(
        self,
        target_steps: int,
        *,
        current_version: int,
    ) -> tuple[PackedRolloutBatch, list[EpisodeSummary], int, int]:
        """Drain streamed chunks until >= target_steps fresh transitions are assembled."""
        chunks: list[PackedTrajectoryChunk] = []
        episodes: list[EpisodeSummary] = []
        collected = 0
        dropped_stale = 0
        while collected < target_steps:
            try:
                chunk: PackedTrajectoryChunk = self._out_queue.get(timeout=1.0)
            except queue.Empty:
                if all(not p.is_alive() for p in self._procs):
                    raise RuntimeError("All actor processes exited unexpectedly")
                continue
            episodes.extend(chunk.episodes)
            if current_version - chunk.weight_version > self.max_staleness:
                dropped_stale += chunk.num_steps
                continue
            chunks.append(chunk)
            collected += chunk.num_steps
        return PackedRolloutBatch(chunks), episodes, collected, dropped_stale

    def close(self) -> None:
        self._stop_event.set()
        while True:
            try:
                self._out_queue.get_nowait()
            except Exception:
                break
        for p in self._procs:
            p.join(timeout=10.0)
            if p.is_alive():
                p.terminate()
                p.join(timeout=5.0)
        self._procs.clear()
        try:
            self.weights_path.unlink(missing_ok=True)
        except OSError:
            pass
        self._started = False

    def __enter__(self) -> "AsyncActorPool":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
