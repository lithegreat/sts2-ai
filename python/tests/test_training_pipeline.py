"""Unit tests for Phase 3 training pipeline (reward, ppo, vec_env, eval)."""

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


def _make_transition(
    *,
    hp: int = 80,
    max_hp: int = 80,
    gold: int = 99,
    total_floor: int = 1,
    act_index: int = 0,
    in_combat: bool = True,
    alive_enemies: int = 2,
    total_enemy_hp: int = 40,
    is_run_over: bool = False,
    outcome: RunOutcome = RunOutcome.NONE,
    screen_kind: ScreenKind = ScreenKind.COMBAT,
    turn_number: int = 1,
) -> Transition:
    base = create_visible_base()
    obs = replace(
        base,
        summary=replace(
            base.summary,
            screen_kind=screen_kind,
            act_index=act_index,
            total_floor=total_floor,
            run_outcome=outcome,
        ),
        player=replace(base.player, hp=hp, max_hp=max_hp, gold=gold),
        combat=replace(base.combat, turn_number=turn_number),
    )
    frame = encode_observation(obs)
    mask = build_action_mask(obs)
    mask_bytes = action_mask_bytes(mask)
    return Transition(
        observation=obs,
        obs_frame=frame,
        action_mask=mask,
        action_mask_bytes=mask_bytes,
        is_decision_ready=not is_run_over,
        is_run_over=is_run_over,
        in_combat=in_combat,
        non_interactive=True,
        outcome=outcome,
        screen_kind=screen_kind,
        hp=hp,
        max_hp=max_hp,
        gold=gold,
        total_floor=total_floor,
        alive_enemies=alive_enemies,
        total_enemy_hp=total_enemy_hp,
        steps_executed=1,
    )


def test_reward_shaping_progress_combat_and_anti_heal_loop() -> None:
    cfg = RewardConfig()
    tracker = EpisodeTracker(0, cfg)
    t0 = _make_transition(hp=80, max_hp=80, total_floor=1, alive_enemies=2, total_enemy_hp=40, turn_number=1)
    tracker.reset(t0, seed=1, character="IRONCLAD", ascension=10)

    # Deal 20 damage and kill 1 enemy while taking 10 damage.
    t1 = _make_transition(hp=70, max_hp=80, total_floor=1, alive_enemies=1, total_enemy_hp=20, turn_number=2)
    r1 = tracker.step(t1)
    assert not r1.terminated and not r1.truncated
    expected_r1 = (
        cfg.step_penalty
        + cfg.enemy_damage_coef * 20
        + cfg.enemy_kill_reward * 1
        + cfg.hp_loss_ratio_coef * (10 / 80)
    )
    assert r1.reward == pytest.approx(expected_r1, abs=1e-6)

    # Healing back the same 10 HP must NOT yield net positive HP-farming profit.
    t2 = _make_transition(hp=80, max_hp=80, total_floor=1, alive_enemies=1, total_enemy_hp=20, turn_number=3)
    r2 = tracker.step(t2)
    hp_roundtrip = cfg.hp_loss_ratio_coef * (10 / 80) + cfg.hp_gain_ratio_coef * (10 / 80)
    assert hp_roundtrip < 0.0
    assert r2.reward == pytest.approx(cfg.step_penalty + cfg.hp_gain_ratio_coef * (10 / 80), abs=1e-6)

    # Clear combat and advance floor + act + victory.
    t3 = _make_transition(
        hp=80,
        max_hp=80,
        gold=129,
        total_floor=2,
        act_index=1,
        in_combat=False,
        alive_enemies=0,
        total_enemy_hp=0,
        is_run_over=True,
        outcome=RunOutcome.VICTORY,
        screen_kind=ScreenKind.GAME_OVER,
    )
    r3 = tracker.step(t3)
    assert r3.terminated and not r3.truncated and r3.combat_cleared
    assert r3.reward > cfg.victory_reward
    summary = tracker.build_summary(truncated=False, stalled=False)
    assert summary.combats_cleared == 1
    assert summary.final_floor == 2
    assert summary.final_act == 1
    assert summary.outcome == RunOutcome.VICTORY


def test_reward_stall_detection() -> None:
    cfg = RewardConfig(max_identical_state_streak=3, max_cycle_hits=3, max_noncombat_screen_steps=10)
    assert cfg.stall_penalty < cfg.defeat_penalty  # Stalling must never beat dying honestly.
    tracker = EpisodeTracker(0, cfg)
    same = _make_transition(hp=80, total_floor=1)
    tracker.reset(same, seed=1, character="IRONCLAD", ascension=10)

    r1 = tracker.step(same)
    r2 = tracker.step(same)
    r3 = tracker.step(same)
    assert not r1.stalled and not r2.stalled
    assert r3.stalled and r3.truncated and not r3.terminated
    assert r3.reward == pytest.approx(cfg.step_penalty + cfg.stall_penalty, abs=1e-6)

    # Verify A <-> B toggle loop on CARD_SELECT is caught and penalized strictly worse than defeat.
    a = _make_transition(hp=80, total_floor=5, in_combat=False, screen_kind=ScreenKind.CARD_SELECT, turn_number=1)
    b = _make_transition(hp=80, total_floor=5, in_combat=False, screen_kind=ScreenKind.CARD_SELECT, turn_number=2)
    tracker.reset(a, seed=2, character="IRONCLAD", ascension=10)
    results = [tracker.step(b), tracker.step(a), tracker.step(b), tracker.step(a)]
    assert any(r.stalled and r.truncated for r in results)
    stalled_res = next(r for r in results if r.stalled)
    assert stalled_res.reward < cfg.defeat_penalty


def test_masked_categorical_and_ppo_update_and_atomic_checkpoint(tmp_path: Path) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vram = check_vram_budget(device, max_fraction=0.75, enforce=True)
    if device.type == "cuda":
        assert vram is not None and vram.within_budget

    obs = create_visible_base()
    feat = extract_features(obs)
    mask = build_action_mask(obs)

    # Verify masked categorical ignores extreme illegal logits cleanly.
    raw_logits = torch.full((2, len(mask)), 1e6, device=device)
    amask_t = torch.tensor([mask, mask], dtype=torch.bool, device=device)
    raw_logits[amask_t] = 0.0
    acts, lps, ent = masked_categorical_stats(raw_logits, amask_t)
    assert torch.isfinite(lps).all()
    assert torch.isfinite(ent).all()
    assert bool(amask_t[0, acts[0]]) and bool(amask_t[1, acts[1]])

    # Dynamic collation trims to exact batch max token count (< MAX_TOKENS).
    collated = collate_feature_batches([feat, feat], [mask, mask], device=device)
    assert collated["token_features"].shape == (2, feat.token_count, 51)

    # Run a small rollout + GAE + PPO update + EMA + atomic checkpoint round-trip.
    cfg = ModelConfig(d_model=64, n_layers=2, n_heads=4, ffn_dim=128, pointer_dim=32)
    model = EntityTokenTransformer(cfg).to(device)
    ema = ExponentialMovingAverage(model, decay=0.9)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ppo_cfg = PPOConfig(
        rollout_steps=4,
        ppo_epochs=2,
        minibatch_size=4,
        use_bf16=(device.type == "cuda"),
    )

    buf = RolloutBuffer(rollout_steps=4, num_workers=2)
    for step in range(4):
        actions, log_probs, values = select_actions(
            model, [feat, feat], [mask, mask], device=device, use_bf16=ppo_cfg.use_bf16
        )
        buf.add(
            features=[feat, feat],
            action_masks=[mask, mask],
            actions=actions,
            log_probs=log_probs,
            values=values,
            rewards=[0.5, -0.2],
            terminated=[step == 2, False],
            truncated=[False, step == 3],
        )
    buf.compute_gae(np.array([0.1, 0.2], dtype=np.float32), gamma=0.99, gae_lambda=0.95)
    assert np.isfinite(buf.advantages).all()
    assert np.isfinite(buf.returns).all()

    before_param = next(model.parameters()).detach().clone()
    before_ema = next(ema.shadow.parameters()).detach().clone()

    metrics = ppo_update(model, opt, buf, ppo_cfg, device=device, ema=ema)
    assert np.isfinite(metrics.policy_loss)
    assert np.isfinite(metrics.value_loss)
    assert np.isfinite(metrics.entropy)
    assert not torch.equal(before_param, next(model.parameters()).detach())
    assert not torch.equal(before_ema, next(ema.shadow.parameters()).detach())

    ckpt_path = tmp_path / "latest.pt"
    save_checkpoint(
        ckpt_path,
        model=model,
        ema=ema,
        optimizer=opt,
        ppo_config=ppo_cfg,
        update_count=7,
        total_env_steps=56,
        episodes_completed=3,
        seed_cursor=12,
        best_eval_score=4.5,
    )
    loaded = load_checkpoint(ckpt_path, map_location="cpu")
    assert loaded["update_count"] == 7
    assert loaded["seed_cursor"] == 12
    assert loaded["ema_state"] is not None
    # Verify no leftover temp files.
    assert [p.name for p in tmp_path.iterdir()] == ["latest.pt"]


class _MockWorker:
    """In-memory deterministic fake STS2 worker for testing VecEnv and eval."""

    def __init__(self, worker_id: int, *, crash_on_step: int | None = None) -> None:
        self.worker_id = worker_id
        self.crash_on_step = crash_on_step
        self.closed = False
        self.step_idx = 0
        self.seed = ""

    def reset(self, *, seed: str, character: str = "IRONCLAD", ascension: int = 10) -> Transition:
        self.seed = seed
        self.step_idx = 0
        return _make_transition(hp=80, total_floor=1, turn_number=1)

    def step(self, action_id: int) -> Transition:
        self.step_idx += 1
        if self.crash_on_step is not None and self.step_idx == self.crash_on_step:
            self.crash_on_step = None
            raise ConnectionResetError("simulated worker crash")
        if self.step_idx >= 3:
            return _make_transition(
                hp=50,
                total_floor=3,
                in_combat=False,
                alive_enemies=0,
                total_enemy_hp=0,
                is_run_over=True,
                outcome=RunOutcome.VICTORY,
                screen_kind=ScreenKind.GAME_OVER,
                turn_number=self.step_idx + 1,
            )
        return _make_transition(
            hp=80 - self.step_idx * 5,
            total_floor=1 + self.step_idx,
            turn_number=self.step_idx + 1,
        )

    def close(self) -> None:
        self.closed = True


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
