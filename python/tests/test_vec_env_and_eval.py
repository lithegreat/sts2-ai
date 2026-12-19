"""Vectorized environment, co-op self-play, dynamic workers, and held-out evaluation tests."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from sts2_rl.action_mask import action_mask_bytes, build_action_mask
from sts2_rl.env_client import Transition
from sts2_rl.eval import evaluate_policy
from sts2_rl.features import extract_features
from sts2_rl.model import EntityTokenTransformer, ModelConfig
from sts2_rl.observation import RunOutcome, ScreenKind, encode_observation
from sts2_rl.ppo import (
    ExponentialMovingAverage,
    PPOConfig,
    PpgReplayBuffer,
    RolloutBuffer,
    VariableRolloutBuffer,
    check_vram_budget,
    collate_feature_batches,
    load_checkpoint,
    masked_categorical_stats,
    ppg_auxiliary_update,
    ppo_update,
    save_checkpoint,
    select_actions,
)
from sts2_rl.reward import EpisodeTracker, RewardConfig
from sts2_rl.seeds import SeedDomain, domain_of, evaluation_seeds, training_seeds
from sts2_rl.vec_env import Sts2VecEnv, VecEnvConfig

from fixture_support import create_visible_base
from pipeline_fixtures import _MockWorker, _make_transition


def test_vec_env_parallel_autoreset_fault_recovery_and_seed_isolation() -> None:
    created: list[_MockWorker] = []

    def factory(wid: int) -> _MockWorker:
        # Crash worker 0 once on its very first step to verify auto-respawn.
        crash = 1 if (wid == 0 and not any(w.worker_id == 0 for w in created)) else None
        w = _MockWorker(wid, crash_on_step=crash)
        created.append(w)
        return w

    cfg = VecEnvConfig(
        num_workers=2,
        seed_domain=SeedDomain.TRAINING,
        seed_start=0,
        characters=("IRONCLAD", "DEFECT"),
    )
    with Sts2VecEnv(cfg, worker_factory=factory) as env:  # type: ignore[arg-type]
        # Reject EVALUATION seeds in a TRAINING vec env.
        with pytest.raises(ValueError):
            env.reset(explicit_seeds=evaluation_seeds(2))

        feats, masks, _ = env.reset()
        assert len(feats) == 2 and len(masks) == 2

        completed = []
        for _ in range(4):
            res = env.step([0, 0])
            completed.extend(res.completed_episodes)

        # Worker 0 faulted & truncated on step 1 and respawned; Worker 1 finished victory on step 3.
        assert len(created) == 3
        assert any(ep.stalled and ep.truncated for ep in completed)
        assert any(ep.outcome == RunOutcome.VICTORY for ep in completed)
        for ep in completed:
            assert domain_of(ep.seed) == SeedDomain.TRAINING

    assert all(w.closed for w in created)


def test_evaluate_policy_enforces_eval_domain_and_exact_manifest() -> None:
    device = torch.device("cpu")
    model = EntityTokenTransformer(
        ModelConfig(d_model=32, n_layers=1, n_heads=2, ffn_dim=64, pointer_dim=16)
    ).to(device)

    # Training seeds must be rejected by evaluate_policy.
    with pytest.raises(ValueError):
        evaluate_policy(
            model,
            seeds=training_seeds(2),
            device=device,
            worker_factory=lambda wid: _MockWorker(wid),  # type: ignore[arg-type]
        )

    seeds = evaluation_seeds(count=5, start=10)
    report = evaluate_policy(
        model,
        seeds=seeds,
        num_workers=2,
        device=device,
        use_bf16=False,
        greedy=True,
        worker_factory=lambda wid: _MockWorker(wid),  # type: ignore[arg-type]
    )
    assert report.num_episodes == 5
    assert [ep.seed for ep in report.episodes] == list(seeds)
    assert report.win_rate == pytest.approx(1.0)
    assert report.mean_floor == pytest.approx(3.0)
    assert report.stalled_episodes == 0


def test_async_rollout_decouples_straggler_and_updates_ppo() -> None:
    import time

    class _LagWorker(_MockWorker):
        def __init__(self, wid: int, delay: float) -> None:
            super().__init__(wid)
            self._delay = delay

        def step(self, action_id: int) -> Transition:
            if self._delay > 0:
                time.sleep(self._delay)
            return super().step(action_id)

    cfg = VecEnvConfig(num_workers=2, seed_domain=SeedDomain.TRAINING)
    device = torch.device("cpu")
    model = EntityTokenTransformer(
        ModelConfig(d_model=32, n_layers=1, n_heads=2, ffn_dim=64, pointer_dim=16)
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ppo_cfg = PPOConfig(rollout_steps=8, ppo_epochs=2, minibatch_size=8, use_bf16=False)
    buf = VariableRolloutBuffer(num_workers=2)

    def factory(wid: int) -> _LagWorker:
        # Worker 0 is fast, Worker 1 is a slow straggler (40ms/step).
        return _LagWorker(wid, delay=0.0 if wid == 0 else 0.04)

    with Sts2VecEnv(cfg, worker_factory=factory) as env:  # type: ignore[arg-type]
        env.reset()
        last_vals, eps, collected = env.collect_async_rollout(
            16,
            buf,
            lambda f, m: select_actions(model, f, m, device=device, use_bf16=False),
            batch_wait_ms=0.5,
        )
        assert collected == 16
        # Fast worker 0 should have collected strictly more steps than straggler worker 1.
        assert len(buf.worker_actions[0]) > len(buf.worker_actions[1])
        assert len(buf.worker_actions[0]) + len(buf.worker_actions[1]) == 16
        assert len(eps) >= 1

        buf.compute_gae(last_vals, gamma=ppo_cfg.gamma, gae_lambda=ppo_cfg.gae_lambda)
        metrics = ppo_update(model, opt, buf, ppo_cfg, device=device)
        assert np.isfinite(metrics.policy_loss)
        assert np.isfinite(metrics.value_loss)

        # Verify PPG auxiliary value + masked KL behavioral-cloning phase.
        replay = PpgReplayBuffer(max_rollouts=2)
        flat_f, flat_m, _, _, _, _, flat_ret = buf.flatten()
        replay.add_rollout(flat_f, flat_m, flat_ret)
        replay.add_rollout(flat_f, flat_m, flat_ret)
        replay.add_rollout(flat_f, flat_m, flat_ret)
        assert len(replay) == 32  # ring buffer evicted oldest rollout
        ppg_cfg = PPOConfig(
            rollout_steps=8,
            ppg_epochs=2,
            ppg_minibatch_size=16,
            ppg_beta_clone=1.0,
            use_bf16=False,
        )
        ppg_m = ppg_auxiliary_update(model, opt, replay, ppg_cfg, device=device)
        assert np.isfinite(ppg_m.aux_value_loss)
        assert np.isfinite(ppg_m.clone_kl)
        assert ppg_m.clone_kl >= -1e-5
        assert ppg_m.samples_used == 32


def test_coop_self_play_group_handshake_and_async_rollout() -> None:
    events: list[tuple[int, str, object]] = []

    class _MockCoopWorker(_MockWorker):
        def host_multiplayer_lobby(
            self, *, port: int, max_players: int, seed: str, character: str = "IRONCLAD", ascension: int = 10
        ) -> str:
            events.append((self.worker_id, "host", (port, max_players, seed, character)))
            self.seed = seed
            self.step_idx = 0
            return f"host_ready port={port}"

        def join_multiplayer_lobby(
            self, *, port: int, net_id: int, character: str = "IRONCLAD"
        ) -> str:
            events.append((self.worker_id, "join", (port, net_id, character)))
            self.step_idx = 0
            return f"joined port={port}"

        def ready_and_start_multiplayer(self, *, expected_players: int) -> Transition:
            events.append((self.worker_id, "ready", expected_players))
            return _make_transition(hp=80, total_floor=1, turn_number=1)

    cfg = VecEnvConfig(
        num_workers=4,
        coop_players=2,
        coop_base_port=35000,
        seed_domain=SeedDomain.TRAINING,
        characters=("IRONCLAD", "SILENT"),
    )
    device = torch.device("cpu")
    model = EntityTokenTransformer(
        ModelConfig(d_model=32, n_layers=1, n_heads=2, ffn_dim=64, pointer_dim=16)
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ppo_cfg = PPOConfig(rollout_steps=6, ppo_epochs=2, minibatch_size=8, use_bf16=False)
    buf = VariableRolloutBuffer(num_workers=4)

    with Sts2VecEnv(cfg, worker_factory=lambda wid: _MockCoopWorker(wid)) as env:  # type: ignore[arg-type]
        feats, masks, _ = env.reset()
        assert len(feats) == 4 and len(masks) == 4
        # Room 0 hosted by worker 0 on port 35000, joined by worker 1; Room 1 by worker 2 on 35001, joined by worker 3.
        hosts = [e for e in events if e[1] == "host"]
        joins = [e for e in events if e[1] == "join"]
        assert len(hosts) == 2 and len(joins) == 2
        assert {h[2][0] for h in hosts} == {35000, 35001}
        assert {j[2][0] for j in joins} == {35000, 35001}

        # Collect >= 24 async steps across 2 co-op rooms (co-op tail sync may add a few steps
        # so no peer is stranded mid-EndTurn/MapVote at rollout end).
        last_vals, eps, collected = env.collect_async_rollout(
            24,
            buf,
            lambda f, m: select_actions(model, f, m, device=device, use_bf16=False),
            batch_wait_ms=0.5,
        )
        assert collected >= 24
        assert len(eps) >= 4
        for ep in eps:
            assert domain_of(ep.seed) == SeedDomain.TRAINING

        buf.compute_gae(last_vals, gamma=ppo_cfg.gamma, gae_lambda=ppo_cfg.gae_lambda)
        metrics = ppo_update(model, opt, buf, ppo_cfg, device=device)
        assert np.isfinite(metrics.policy_loss)
        assert np.isfinite(metrics.value_loss)




def test_dynamic_auto_workers_scale_down_and_up(monkeypatch: pytest.MonkeyPatch) -> None:
    import sts2_rl.vec_env as vec_env_mod

    created: list[_MockWorker] = []

    def factory(wid: int) -> _MockWorker:
        w = _MockWorker(wid)
        created.append(w)
        return w

    cfg = VecEnvConfig(
        num_workers=4,
        min_workers=2,
        auto_workers=True,
        max_training_ram_gb=20.0,
        seed_domain=SeedDomain.TRAINING,
    )
    device = torch.device("cpu")
    model = EntityTokenTransformer(
        ModelConfig(d_model=32, n_layers=1, n_heads=2, ffn_dim=64, pointer_dim=16)
    ).to(device)
    buf = VariableRolloutBuffer(num_workers=4)

    with Sts2VecEnv(cfg, worker_factory=factory) as env:  # type: ignore[arg-type]
        env.reset()
        assert env.active_workers == 4

        # Training RAM exceeds its dedicated budget (22.0 > 20.0) -> auto_tune_workers scales DOWN.
        monkeypatch.setattr(vec_env_mod, "get_training_ram_gb", lambda _pids: 22.0)
        new_n, measured = env.auto_tune_workers()
        assert measured == pytest.approx(22.0)
        assert new_n == 2
        assert created[2].closed and created[3].closed
        assert not created[0].closed and not created[1].closed

        buf.reset()
        last_vals, _, steps = env.collect_async_rollout(
            8,
            buf,
            lambda f, m: select_actions(model, f, m, device=device, use_bf16=False, return_max_probs=True),
        )
        assert steps == 8
        assert len(buf.worker_actions[2]) == 0 and len(buf.worker_actions[3]) == 0
        buf.compute_gae(last_vals, gamma=0.99, gae_lambda=0.95)

        # Training RAM comfortably below budget (10.0 vs 20.0) -> auto_tune_workers scales UP to max.
        monkeypatch.setattr(vec_env_mod, "get_training_ram_gb", lambda _pids: 10.0)
        new_n2, _ = env.auto_tune_workers()
        assert new_n2 == 4
        buf.reset()
        last_vals2, _, steps2 = env.collect_async_rollout(
            12,
            buf,
            lambda f, m: select_actions(model, f, m, device=device, use_bf16=False, return_max_probs=True),
        )
        assert steps2 == 12
        assert len(buf.worker_actions[2]) + len(buf.worker_actions[3]) > 0
        buf.compute_gae(last_vals2, gamma=0.99, gae_lambda=0.95)

    assert all(w.closed for w in created)


def test_num_workers_auto_unbounded_scaling(monkeypatch: pytest.MonkeyPatch) -> None:
    import sts2_rl.vec_env as vec_env_mod
    from sts2_rl.ppo import EpisodeGatedRolloutBuffer
    from sts2_rl.train.cli import parse_train_args

    # 1. --num-workers auto enables auto_workers + unbounded_workers without fixed upper cap.
    args = parse_train_args(["--num-workers", "auto", "--backend", "headless-host", "--min-free-ram-gb", "4.0"])
    assert args.auto_workers is True
    assert args.unbounded_workers is True
    assert isinstance(args.num_workers, int) and args.num_workers >= args.min_workers

    # 2. Unbounded auto_tune_workers scales BEYOND initial num_workers and buffers expand seamlessly.
    created: list[_MockWorker] = []

    def factory(wid: int) -> _MockWorker:
        w = _MockWorker(wid)
        created.append(w)
        return w

    cfg = VecEnvConfig(
        num_workers=2,
        min_workers=2,
        auto_workers=True,
        unbounded_workers=True,
        backend="headless-host",
        max_training_ram_gb=20.0,
        seed_domain=SeedDomain.TRAINING,
    )
    device = torch.device("cpu")
    model = EntityTokenTransformer(
        ModelConfig(d_model=32, n_layers=1, n_heads=2, ffn_dim=64, pointer_dim=16)
    ).to(device)
    vbuf = VariableRolloutBuffer(num_workers=2)
    ebuf = EpisodeGatedRolloutBuffer(num_workers=2, segment_len=4, max_pending_steps=16)

    with Sts2VecEnv(cfg, worker_factory=factory) as env:  # type: ignore[arg-type]
        env.reset()
        assert env.active_workers == 2

        monkeypatch.setattr(vec_env_mod, "get_training_ram_gb", lambda _pids: 6.0)
        grown, _ = env.auto_tune_workers()
        assert grown > 2  # Scaled past initial num_workers=2 with no upper cap

        last_vals, _, steps = env.collect_async_rollout(
            grown * 3,
            vbuf,
            lambda f, m: select_actions(model, f, m, device=device, use_bf16=False, return_max_probs=True),
        )
        assert steps == grown * 3
        assert vbuf.num_workers >= grown
        vbuf.compute_gae(last_vals, gamma=0.99, gae_lambda=0.95)

        last_vals2, _, steps2 = env.collect_async_rollout(
            grown * 3,
            ebuf,
            lambda f, m: select_actions(model, f, m, device=device, use_bf16=False, return_max_probs=True),
        )
        assert steps2 == grown * 3
        assert ebuf.num_workers >= grown
        ebuf.compute_gae(last_vals2, gamma=0.99, gae_lambda=0.95)

    assert all(w.closed for w in created)


