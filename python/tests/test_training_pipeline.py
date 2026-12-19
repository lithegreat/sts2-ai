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
    deck_size: int = 10,
    upgraded_count: int = 0,
    relic_count: int = 1,
    potion_count: int = 0,
    has_unclaimed_free_reward: bool = False,
    telemetry_present: bool = True,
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
        act_index=act_index,
        deck_size=deck_size,
        upgraded_count=upgraded_count,
        relic_count=relic_count,
        potion_count=potion_count,
        has_unclaimed_free_reward=has_unclaimed_free_reward,
        telemetry_present=telemetry_present,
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


def test_reward_anti_bloat_card_taper_and_free_loot_skip_guard() -> None:
    cfg = RewardConfig()
    tracker = EpisodeTracker(0, cfg)
    t0 = _make_transition(
        total_floor=3,
        in_combat=False,
        screen_kind=ScreenKind.REWARD,
        deck_size=10,
        relic_count=1,
        potion_count=0,
        upgraded_count=0,
        has_unclaimed_free_reward=True,
    )
    tracker.reset(t0, seed=10, character="IRONCLAD", ascension=0)

    # 1. Opening a CardSelect from a RelicReward (e.g. Astrolabe) must NOT trigger skip_free_reward_penalty.
    r_cs = tracker.step(
        _make_transition(
            total_floor=3,
            in_combat=False,
            screen_kind=ScreenKind.CARD_SELECT,
            deck_size=10,
            relic_count=2,
            has_unclaimed_free_reward=False,
        )
    )
    assert r_cs.reward == pytest.approx(cfg.relic_gain_reward, abs=1e-6)

    # 2. Returning to REWARD with free loot still unclaimed, then leaving to MAP triggers skip_free_reward_penalty.
    tracker.step(
        _make_transition(
            total_floor=3,
            in_combat=False,
            screen_kind=ScreenKind.REWARD,
            deck_size=10,
            relic_count=2,
            has_unclaimed_free_reward=True,
        )
    )
    r_skip_free = tracker.step(
        _make_transition(
            total_floor=3,
            in_combat=False,
            screen_kind=ScreenKind.MAP,
            deck_size=10,
            relic_count=2,
            has_unclaimed_free_reward=False,
        )
    )
    assert r_skip_free.reward == pytest.approx(cfg.skip_free_reward_penalty, abs=1e-6)

    # 3. Skipping CardReward alone (has_unclaimed_free_reward=False) has ZERO penalty.
    tracker.step(
        _make_transition(
            total_floor=4,
            in_combat=False,
            screen_kind=ScreenKind.REWARD,
            deck_size=10,
            relic_count=2,
            has_unclaimed_free_reward=False,
        )
    )
    r_skip_card = tracker.step(
        _make_transition(
            total_floor=4,
            in_combat=False,
            screen_kind=ScreenKind.MAP,
            deck_size=10,
            relic_count=2,
            has_unclaimed_free_reward=False,
        )
    )
    assert r_skip_card.reward == pytest.approx(0.0, abs=1e-6)

    # 4. Card additions taper down from deck 11..18 and become strictly 0.0 for deck 19+ (zero bloat).
    prev_card_rew = 1.0
    for d in range(11, 22):
        res = tracker.step(
            _make_transition(
                total_floor=4,
                in_combat=False,
                screen_kind=ScreenKind.REWARD,
                deck_size=d,
                relic_count=2,
                turn_number=d,
            )
        )
        if d <= cfg.card_gain_soft_cap:
            assert 0.0 < res.reward < prev_card_rew
            prev_card_rew = res.reward
        else:
            assert res.reward == pytest.approx(0.0, abs=1e-6)

    # 5. Removing and re-adding a card cannot re-farm reward (monotonic watermark).
    tracker.step(
        _make_transition(total_floor=5, in_combat=False, screen_kind=ScreenKind.SHOP, deck_size=12, relic_count=2)
    )
    r_readd = tracker.step(
        _make_transition(total_floor=5, in_combat=False, screen_kind=ScreenKind.SHOP, deck_size=13, relic_count=2)
    )
    assert r_readd.reward == pytest.approx(0.0, abs=1e-6)

    # 6. Potion pickup is rewarded at most once per floor (anti-discard-farm) and upgrades are monotonic.
    r_pot1 = tracker.step(
        _make_transition(total_floor=5, in_combat=False, screen_kind=ScreenKind.REWARD, deck_size=13, relic_count=2, potion_count=1)
    )
    assert r_pot1.reward == pytest.approx(cfg.potion_gain_reward, abs=1e-6)
    tracker.step(
        _make_transition(total_floor=5, in_combat=False, screen_kind=ScreenKind.REWARD, deck_size=13, relic_count=2, potion_count=0)
    )
    r_pot2 = tracker.step(
        _make_transition(total_floor=5, in_combat=False, screen_kind=ScreenKind.REWARD, deck_size=13, relic_count=2, potion_count=1)
    )
    assert r_pot2.reward == pytest.approx(0.0, abs=1e-6)

    r_upg = tracker.step(
        _make_transition(total_floor=5, in_combat=False, screen_kind=ScreenKind.REST_SITE, deck_size=13, relic_count=2, potion_count=1, upgraded_count=1)
    )
    assert r_upg.reward == pytest.approx(cfg.card_upgrade_reward, abs=1e-6)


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
    from sts2_rl.features import FEATURE_DIM
    collated = collate_feature_batches([feat, feat], [mask, mask], device=device)
    assert collated["token_features"].shape == (2, feat.token_count, FEATURE_DIM)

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


def test_length_bucketed_minibatches_and_popart_and_priors_and_hard_seeds() -> None:
    import json
    import random as _random
    from sts2_rl.entity_priors import DEFAULT_PRIORS_PATH, DEFAULT_VOCAB_PATH, apply_entity_priors
    from sts2_rl.ppo import PopArtNormalizer, _length_bucketed_minibatches
    from sts2_rl.seeds import PrioritizedTrainingSeedSampler, SeedDomainError

    # 1. Length-bucketed minibatching covers every index once and shrinks per-batch padding.
    lengths = np.asarray([30] * 64 + [160] * 64, dtype=np.int32)
    mbs = _length_bucketed_minibatches(lengths, mb_size=32, noise_scale=2.0)
    flat_idx = np.concatenate(mbs)
    assert sorted(flat_idx.tolist()) == list(range(128))
    mean_padded_len = float(np.mean([int(lengths[mb].max()) for mb in mbs]))
    assert mean_padded_len < 120.0  # Much lower than 160 under unbucketed mixing.

    # 2. PopArt preserves exact unnormalized predictions before/after update and folds cleanly for .s2m.
    torch.manual_seed(7)
    head = torch.nn.Linear(32, 1)
    ema_head = torch.nn.Linear(32, 1)
    ema_head.load_state_dict(head.state_dict())
    x = torch.randn(16, 32)
    popart = PopArtNormalizer()
    with torch.no_grad():
        before = popart.denormalize(head(x).squeeze(-1))
        ema_before = popart.denormalize(ema_head(x).squeeze(-1))
    returns = np.linspace(5.0, 55.0, 64, dtype=np.float32)
    popart.update_and_preserve(returns, head, extra_heads=[ema_head])
    with torch.no_grad():
        after = popart.denormalize(head(x).squeeze(-1))
        ema_after = popart.denormalize(ema_head(x).squeeze(-1))
    assert torch.allclose(before, after, atol=1e-5)
    assert torch.allclose(ema_before, ema_after, atol=1e-5)

    # Fold into linear for .s2m export and confirm direct head(x) matches denormalized values.
    restored = PopArtNormalizer.from_state_dict(popart.state_dict())
    restored.fold_into_linear(head)
    with torch.no_grad():
        folded = head(x).squeeze(-1)
    assert torch.allclose(after, folded, atol=1e-5)

    # 3. PrioritizedTrainingSeedSampler enforces SeedDomain.TRAINING and caps replays per seed.
    sampler = PrioritizedTrainingSeedSampler(
        hard_seed_prob=0.89, hard_floor_threshold=14, min_pool_size=2, max_replays_per_seed=2
    )
    with pytest.raises(SeedDomainError):
        sampler.record_episode(
            seed=evaluation_seeds(1)[0], character="IRONCLAD", final_floor=17, is_victory=False, stalled=False
        )
    t_seeds = training_seeds(3, start=10)
    sampler.record_episode(seed=t_seeds[0], character="IRONCLAD", final_floor=16, is_victory=False, stalled=False)
    sampler.record_episode(seed=t_seeds[1], character="IRONCLAD", final_floor=20, is_victory=False, stalled=False)
    sampler.record_episode(seed=t_seeds[2], character="IRONCLAD", final_floor=8, is_victory=False, stalled=False)
    assert sampler.pool_size == 2  # Floor 8 below threshold ignored.
    rng = _random.Random(42)
    replays: list[int] = []
    for _ in range(30):
        pick = sampler.sample_hard(rng)
        if pick is not None:
            assert domain_of(pick[0]) == SeedDomain.TRAINING
            replays.append(pick[0])
    assert len(replays) >= 2 and all(replays.count(s) <= 2 for s in set(replays))

    # 4. Structured entity priors give higher cosine similarity to functionally similar cards.
    if DEFAULT_PRIORS_PATH.exists():
        vocab_raw = json.loads(DEFAULT_VOCAB_PATH.read_text(encoding="utf-8"))
        entries = vocab_raw["entries"]
        key_to_id = {str(k): i for i, k in enumerate(entries)} if isinstance(entries, list) else {str(k): int(v) for k, v in entries.items()}
        tiny = EntityTokenTransformer(ModelConfig(d_model=128, n_layers=1, n_heads=2, ffn_dim=256, pointer_dim=64))
        updated = apply_entity_priors(tiny, vocab_path=DEFAULT_VOCAB_PATH, priors_path=DEFAULT_PRIORS_PATH, blend=1.0)
        assert updated > 1400
        assert float(tiny.entity_embedding.weight[0].abs().sum().item()) == 0.0
        w = tiny.entity_embedding.weight.detach()
        cos = torch.nn.functional.cosine_similarity
        s_strike = w[key_to_id["CARD.STRIKE_IRONCLAD"]].unsqueeze(0)
        s_twin = w[key_to_id["CARD.TWIN_STRIKE"]].unsqueeze(0)
        s_defend = w[key_to_id["CARD.DEFEND_IRONCLAD"]].unsqueeze(0)
        assert float(cos(s_strike, s_twin).item()) > float(cos(s_strike, s_defend).item())


def test_aux_heads_supervised_loss_and_encounter_diagnostics_and_ladder() -> None:
    from sts2_rl.eval import aggregate_encounter_diagnostics, evaluate_ascension_ladder

    # 1. Verify RolloutBuffer backfills exact victory, post-combat HP, and remaining-floor targets.
    obs = create_visible_base()
    feat = extract_features(obs)
    mask = build_action_mask(obs)
    buf = RolloutBuffer(rollout_steps=3, num_workers=1)
    buf.add([feat], [mask], np.array([0]), np.array([-0.5], dtype=np.float32), np.array([0.1], dtype=np.float32),
            [0.1], [False], [False], floors=[1], in_combat=[True], combat_cleared=[False], post_hp_ratios=[0.9], victory=[False], final_floors=[1])
    buf.add([feat], [mask], np.array([0]), np.array([-0.5], dtype=np.float32), np.array([0.2], dtype=np.float32),
            [1.0], [False], [False], floors=[1], in_combat=[True], combat_cleared=[True], post_hp_ratios=[0.75], victory=[False], final_floors=[1])
    buf.add([feat], [mask], np.array([0]), np.array([-0.5], dtype=np.float32), np.array([0.3], dtype=np.float32),
            [30.0], [True], [False], floors=[10], in_combat=[False], combat_cleared=[False], post_hp_ratios=[0.75], victory=[True], final_floors=[16])
    buf.compute_gae(np.array([0.0], dtype=np.float32), gamma=0.99, gae_lambda=0.95)
    win_t, win_m, hp_t, hp_m, fl_t, fl_m = buf.flatten_aux()
    assert win_m.tolist() == [1.0, 1.0, 1.0]
    assert win_t.tolist() == [1.0, 1.0, 1.0]
    assert hp_m.tolist() == [1.0, 1.0, 0.0]
    assert hp_t[0] == pytest.approx(0.75) and hp_t[1] == pytest.approx(0.75)
    assert fl_m.tolist() == [1.0, 1.0, 1.0]
    assert fl_t[0] == pytest.approx(15.0 / 60.0) and fl_t[2] == pytest.approx(6.0 / 60.0)

    device = torch.device("cpu")
    model = EntityTokenTransformer(
        ModelConfig(d_model=32, n_layers=1, n_heads=2, ffn_dim=64, pointer_dim=16)
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ppo_cfg = PPOConfig(rollout_steps=3, ppo_epochs=1, minibatch_size=3, aux_coef=0.2, use_bf16=False)
    metrics = ppo_update(model, opt, buf, ppo_cfg, device=device)
    assert np.isfinite(metrics.aux_loss) and metrics.aux_loss > 0.0

    # 2. Verify EncounterRecord tracking and Ascension Ladder progression/stopping.
    class _LadderMockWorker:
        def __init__(self, wid: int) -> None:
            self.worker_id = wid
            self.asc = 0
            self.step_idx = 0

        def reset(self, *, seed: str, character: str = "IRONCLAD", ascension: int = 0) -> Transition:
            self.asc = ascension
            self.step_idx = 0
            return _make_transition(hp=80, max_hp=80, total_floor=1, in_combat=True)

        def step(self, action_id: int) -> Transition:
            self.step_idx += 1
            if self.asc <= 1:
                return _make_transition(
                    hp=64, max_hp=80, total_floor=2, in_combat=False,
                    is_run_over=True, outcome=RunOutcome.VICTORY, screen_kind=ScreenKind.GAME_OVER,
                )
            return _make_transition(
                hp=0, max_hp=80, total_floor=1, in_combat=True,
                is_run_over=True, outcome=RunOutcome.DEFEAT, screen_kind=ScreenKind.GAME_OVER,
            )

        def close(self) -> None:
            pass

    ladder = evaluate_ascension_ladder(
        model,
        seeds=evaluation_seeds(count=2, start=0),
        character="IRONCLAD",
        start_ascension=0,
        max_ascension=5,
        advance_threshold=0.5,
        num_workers=2,
        device=device,
        use_bf16=False,
        worker_factory=lambda wid: _LadderMockWorker(wid),  # type: ignore[arg-type]
    )
    assert ladder.highest_cleared_ascension == 1
    assert [lvl.ascension for lvl in ladder.levels] == [0, 1, 2]
    assert ladder.levels[0].passed and ladder.levels[1].passed and not ladder.levels[2].passed
    assert len(ladder.levels[2].report.encounter_breakdown) == 1
    diag = ladder.levels[2].report.encounter_breakdown[0]
    assert diag.deaths == 2 and diag.death_rate == pytest.approx(1.0)
    assert aggregate_encounter_diagnostics(ladder.levels[0].report.episodes)[0].mean_hp_loss == pytest.approx(16.0)


def test_tier1_confidence_filter_strategic_entropy_shaping_anneal_and_kl_lr() -> None:
    from sts2_rl.ppo import adapt_learning_rate

    # 1. Adaptive KL learning-rate controller clamps cleanly in both directions.
    assert adapt_learning_rate(2e-4, approx_kl=0.02, target_kl=0.008, min_lr=3e-5, max_lr=3e-4) == pytest.approx(2e-4 * 0.85)
    assert adapt_learning_rate(2e-4, approx_kl=0.002, target_kl=0.008, min_lr=3e-5, max_lr=3e-4) == pytest.approx(2e-4 * 1.10)
    assert adapt_learning_rate(3e-5, approx_kl=0.05, target_kl=0.008, min_lr=3e-5, max_lr=3e-4) == pytest.approx(3e-5)
    assert adapt_learning_rate(3e-4, approx_kl=0.001, target_kl=0.008, min_lr=3e-5, max_lr=3e-4) == pytest.approx(3e-4)

    # 2. Reward shaping annealing scales intermediate floor/combat shaping but preserves terminal victory.
    cfg = RewardConfig()
    tr_full = EpisodeTracker(0, cfg)
    tr_annealed = EpisodeTracker(1, cfg)
    tr_annealed.set_shaping_scale(0.25)
    t0 = _make_transition(hp=80, max_hp=80, total_floor=1, in_combat=True, alive_enemies=1, total_enemy_hp=20)
    t1 = _make_transition(
        hp=80, max_hp=80, total_floor=2, in_combat=False, alive_enemies=0, total_enemy_hp=0,
        is_run_over=True, outcome=RunOutcome.VICTORY, screen_kind=ScreenKind.GAME_OVER,
    )
    tr_full.reset(t0, seed=1, character="IRONCLAD", ascension=0)
    tr_annealed.reset(t0, seed=1, character="IRONCLAD", ascension=0)
    r_full = tr_full.step(t1).reward
    r_ann = tr_annealed.step(t1).reward
    expected_diff = 0.75 * (cfg.floor_advance_reward + cfg.combat_clear_reward)
    assert (r_full - r_ann) == pytest.approx(expected_diff, abs=1e-6)

    # 3. Unbiased state-only confidence filter drops confident combat steps while keeping 100% of strategic steps.
    np.random.seed(0)
    combat_obs = create_visible_base()
    map_obs = replace(
        combat_obs,
        summary=replace(combat_obs.summary, screen_kind=ScreenKind.MAP),
        choices=replace(combat_obs.choices, options=()),
    )
    combat_feat = extract_features(combat_obs)
    map_feat = extract_features(map_obs)
    combat_mask = build_action_mask(combat_obs)
    map_mask = tuple([True] + [False] * (len(combat_mask) - 1))

    buf = VariableRolloutBuffer(num_workers=2)
    for _ in range(40):
        buf.add_step(0, feature=combat_feat, action_mask=combat_mask, action=0, log_prob=-0.05,
                     value=0.1, reward=0.1, terminated=False, truncated=False, max_prob=0.98)
    for _ in range(10):
        buf.add_step(1, feature=map_feat, action_mask=map_mask, action=0, log_prob=-0.05,
                     value=0.1, reward=0.1, terminated=False, truncated=False, max_prob=0.99)
    buf.compute_gae(np.zeros((2,), dtype=np.float32), gamma=0.99, gae_lambda=0.95)

    device = torch.device("cpu")
    model = EntityTokenTransformer(
        ModelConfig(d_model=32, n_layers=1, n_heads=2, ffn_dim=64, pointer_dim=16)
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ppo_cfg = PPOConfig(
        rollout_steps=16,
        ppo_epochs=1,
        minibatch_size=16,
        strategic_ent_mult=1.5,
        confident_threshold=0.92,
        confident_keep_prob=0.2,
        use_bf16=False,
    )
    metrics = ppo_update(model, opt, buf, ppo_cfg, device=device)
    assert np.isfinite(metrics.policy_loss) and np.isfinite(metrics.value_loss)
    # 10 strategic steps are 100% kept + ~20% of 40 confident combat steps -> kept_fraction around 0.2..0.6.
    assert 0.2 <= metrics.kept_fraction < 0.75


def test_macro_micro_gae_token_budget_minibatches_and_combat_temperature() -> None:
    from sts2_rl.ppo import _compute_trajectory_gae, _length_bucketed_minibatches

    # 1. Macro/Micro Semi-MDP GAE propagates terminal victory across a 30-step combat far better than flat GAE.
    # Step 0: strategic CardReward (in_combat=False)
    # Steps 1..30: 30-step combat (in_combat=True, r=0)
    # Step 31: strategic Victory step (in_combat=False, r=50, terminated=True)
    n = 32
    vals = np.zeros((n,), dtype=np.float32)
    rews = np.zeros((n,), dtype=np.float32)
    rews[-1] = 50.0
    terms = np.zeros((n,), dtype=np.bool_)
    terms[-1] = True
    truncs = np.zeros((n,), dtype=np.bool_)
    in_combat = np.zeros((n,), dtype=np.bool_)
    in_combat[1:31] = True

    adv_flat = _compute_trajectory_gae(
        vals, rews, terms, truncs, 0.0, gamma=0.9985, gae_lambda=0.95, in_combat=in_combat, macro_micro=False
    )
    adv_mm = _compute_trajectory_gae(
        vals, rews, terms, truncs, 0.0, gamma=0.9985, gae_lambda=0.95,
        in_combat=in_combat, macro_micro=True, macro_gae_lambda=0.99,
    )
    # Under flat GAE, step 0 decays by 0.95^31 (~0.20x); under Macro/Micro GAE, step 0 decays only by gamma^31 * 0.99 (~0.94x).
    assert adv_mm[0] > 40.0
    assert adv_mm[0] > 3.5 * adv_flat[0]
    # Micro combat step 30 bootstraps cleanly on V(step 31) = 0 (not leaking step 31's strategic reward backward).
    assert abs(float(adv_mm[30])) < 1e-5

    # 2. Token-budgeted minibatches strictly enforce padded token cap while covering all indices once.
    counts = np.asarray([60] * 100 + [320] * 100, dtype=np.int32)
    budget = 16000
    mbs = _length_bucketed_minibatches(counts, mb_size=256, max_mb_tokens=budget)
    assert sorted(np.concatenate(mbs).tolist()) == list(range(200))
    for mb in mbs:
        assert len(mb) * int(counts[mb].max()) <= budget

    # 3. Per-screen combat_temperature sharpens combat sampling while leaving strategic screens at T=1.0.
    combat_obs = create_visible_base()
    map_obs = replace(
        combat_obs,
        summary=replace(combat_obs.summary, screen_kind=ScreenKind.MAP),
        choices=replace(combat_obs.choices, options=()),
    )
    c_feat, m_feat = extract_features(combat_obs), extract_features(map_obs)
    c_mask = build_action_mask(combat_obs)
    m_mask = tuple([True, True] + [False] * (len(c_mask) - 2))
    model = EntityTokenTransformer(ModelConfig(d_model=32, n_layers=1, n_heads=2, ffn_dim=64, pointer_dim=16))
    _, _, _, mp_t1 = select_actions(
        model, [c_feat, m_feat], [c_mask, m_mask], device=torch.device("cpu"),
        use_bf16=False, temperature=1.0, combat_temperature=1.0, return_max_probs=True,
    )
    _, _, _, mp_t05 = select_actions(
        model, [c_feat, m_feat], [c_mask, m_mask], device=torch.device("cpu"),
        use_bf16=False, temperature=1.0, combat_temperature=0.5, return_max_probs=True,
    )
    assert mp_t05[0] >= mp_t1[0] - 1e-6  # Combat sharpened
    assert mp_t05[1] == pytest.approx(mp_t1[1], abs=1e-6)  # Strategic screen untouched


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


def test_unbiased_potential_reward_curriculum_kickstart_and_paired_eval(tmp_path: Path) -> None:
    import random as _random
    from sts2_rl.curriculum import AscensionCurriculum, AscensionCurriculumConfig
    from sts2_rl.eval import EvalReport, compare_eval_jsonl, wilson_interval, write_games_jsonl
    from sts2_rl.kickstart import KickstartConfig, KickstartTeacher
    from sts2_rl.reward import EpisodeSummary

    # 1. Potential-based HP shaping telescopes strictly to -Phi(s_0) over any trajectory (Ng et al. 1999).
    gamma = 0.99
    cfg = RewardConfig.unbiased(gamma=gamma)
    tr = EpisodeTracker(0, cfg)
    s0 = _make_transition(hp=80, max_hp=80, total_floor=1, in_combat=True, turn_number=1)
    s1 = _make_transition(hp=40, max_hp=80, total_floor=1, in_combat=True, turn_number=2)
    s2 = _make_transition(hp=60, max_hp=80, total_floor=1, in_combat=True, turn_number=3)
    s3 = _make_transition(
        hp=60, max_hp=80, total_floor=1, in_combat=False,
        is_run_over=True, outcome=RunOutcome.VICTORY, screen_kind=ScreenKind.GAME_OVER,
    )
    tr.reset(s0, seed=1, character="IRONCLAD", ascension=10)
    r1 = tr.step(s1).reward
    r2 = tr.step(s2).reward
    r3 = tr.step(s3).reward
    discounted_sum = r1 + gamma * r2 + (gamma ** 2) * r3
    expected = (gamma ** 2) * cfg.victory_reward - cfg.potential_hp_coef * 1.0
    assert discounted_sum == pytest.approx(expected, abs=1e-6)

    # 2. Automated Ascension Curriculum promotes a* when win rate >= threshold and samples around a*.
    curr = AscensionCurriculum(
        AscensionCurriculumConfig(enabled=True, start_ascension=0, max_ascension=10, win_rate_threshold=0.20, min_episodes=10, window_size=20)
    )
    assert curr.current_a_star("IRONCLAD") == 0
    for i in range(10):
        curr.record("IRONCLAD", 1, won=(i < 3))  # 30% >= 20% at A1
    assert curr.current_a_star("IRONCLAD") == 1
    rng = _random.Random(7)
    samples = [curr.sample_ascension("IRONCLAD", rng=rng) for _ in range(200)]
    assert min(samples) >= 0 and max(samples) <= 10
    assert any(a == 2 for a in samples) and any(a == 3 for a in samples)

    # 3. Kickstart distillation (teacher -> larger student) produces finite KL/V loss and fades linearly.
    device = torch.device("cpu")
    teacher_net = EntityTokenTransformer(
        ModelConfig(d_model=32, n_layers=1, n_heads=2, ffn_dim=64, pointer_dim=16)
    ).to(device)
    student_net = EntityTokenTransformer(
        ModelConfig(d_model=64, n_layers=2, n_heads=4, ffn_dim=128, pointer_dim=32)
    ).to(device)
    teacher = KickstartTeacher(
        KickstartConfig(phase=1, pi_coef=1.0, v_coef=0.5, fade_updates=10),
        device=device,
        teacher_model=teacher_net,
    )
    assert teacher.current_scale(0) == pytest.approx(1.0)
    assert teacher.current_scale(5) == pytest.approx(0.5)
    assert teacher.current_scale(10) == pytest.approx(0.0)

    obs = create_visible_base()
    feat = extract_features(obs)
    mask = build_action_mask(obs)
    buf = RolloutBuffer(rollout_steps=2, num_workers=1)
    for _ in range(2):
        buf.add([feat], [mask], np.array([0]), np.array([-0.5], dtype=np.float32), np.array([0.1], dtype=np.float32), [0.1], [False], [False])
    buf.compute_gae(np.array([0.0], dtype=np.float32), gamma=0.99, gae_lambda=0.95)
    opt = torch.optim.AdamW(student_net.parameters(), lr=1e-3)
    m_kick = ppo_update(
        student_net, opt, buf, PPOConfig(rollout_steps=2, ppo_epochs=1, minibatch_size=2, use_bf16=False),
        device=device, kickstart_teacher=teacher, kickstart_scale=1.0, kickstart_phase=1,
    )
    assert np.isfinite(m_kick.kickstart_pi_kl) and m_kick.kickstart_pi_kl >= 0.0
    assert np.isfinite(m_kick.kickstart_v_loss) and m_kick.kickstart_v_loss >= 0.0

    # 4. Wilson interval & paired seed comparison from games.jsonl.
    lo, hi = wilson_interval(85, 100)
    assert 0.75 < lo < 0.85 < hi < 0.92

    def _mk_report(wins_flags: list[bool]) -> EvalReport:
        eps = tuple(
            EpisodeSummary(
                worker_id=0, seed=0x80000000 + i, character="IRONCLAD", ascension=10,
                outcome=RunOutcome.VICTORY if w else RunOutcome.DEFEAT, truncated=False, stalled=False,
                total_reward=1.0 if w else -0.1, steps=50, final_floor=50 if w else 20, final_act=3 if w else 1,
                final_hp=40 if w else 0, final_max_hp=80, final_gold=100, combats_cleared=10, last_screen=ScreenKind.GAME_OVER,
            )
            for i, w in enumerate(wins_flags)
        )
        return EvalReport(
            num_episodes=len(eps), character="IRONCLAD", ascension=10, greedy=True, temperature=1.0,
            win_rate=sum(wins_flags) / len(wins_flags), mean_floor=30.0, median_floor=30.0, max_floor=50,
            mean_act=2.0, mean_reward=0.5, mean_steps=50.0, mean_combats_cleared=10.0, stalled_episodes=0,
            elapsed_sec=1.0, episodes=eps,
        )

    pa = write_games_jsonl(_mk_report([True] * 18 + [False] * 2), tmp_path / "a.jsonl")
    pb = write_games_jsonl(_mk_report([True] * 8 + [False] * 12), tmp_path / "b.jsonl")
    cmp_rep = compare_eval_jsonl(pa, pb)
    assert cmp_rep.common_seeds == 20
    assert cmp_rep.a_won_b_lost == 10 and cmp_rep.b_won_a_lost == 0
    assert cmp_rep.net_delta == pytest.approx(0.5)
    assert cmp_rep.p_value < 0.005


def test_steam_presence_concise_formatting() -> None:
    from sts2_rl.steam_presence import format_training_presence

    # Startup state: concise, no jargon.
    act0, detail0, status0 = format_training_presence(ascension=0, update=0)
    assert act0 == "OVERGROWTH"
    assert detail0 == "0 · AI训练中"
    assert "准备中" in status0

    # Climbing into Act 2 / Act 3: Act updates automatically, no Upd/sps jargon.
    act2, detail2, _ = format_training_presence(ascension=0, update=50, mean_floor=15.3, max_floor=25)
    assert act2 == "HIVE"
    assert detail2 == "0 · AI训练中 · 最高25层(均15层)"
    assert "Upd" not in detail2 and "sps" not in detail2

    act3, detail3, _ = format_training_presence(
        ascension=10, update=150, mean_floor=28.4, max_floor=48, win_rate=0.35, coop_players=2
    )
    assert act3 == "GLORY"
    assert detail3 == "10 · 2人联机AI训练中 · 胜率35% · 最高48层"


def test_hl_gauss_distributional_critic_strategic_temp_and_random_card_bans() -> None:
    from sts2_rl.action_mask import SELECT_OPTION_START
    from sts2_rl.model import hl_gauss_loss
    from sts2_rl.observation import ChoiceState, OptionKind, OptionToken
    from sts2_rl.ppo import PopArtNormalizer, PpgReplayBuffer, ppg_auxiliary_update

    # 1. HL-Gauss 51-bin critic works across PPO, PPG, and PopArt without corrupting logits.
    from sts2_rl.ppo import masked_categorical_stats

    # Strategic epsilon penetrates completely saturated logits (+30 vs -30) on multi-action states.
    sat_logits = torch.full((1, 539), -30.0)
    sat_logits[0, 0] = 30.0
    sat_mask = torch.zeros((1, 539), dtype=torch.bool)
    sat_mask[0, 0] = True
    sat_mask[0, 1] = True
    _, lp_eps, _ = masked_categorical_stats(sat_logits, sat_mask, actions=torch.tensor([1]), epsilon=0.10)
    assert float(torch.exp(lp_eps).item()) == pytest.approx(0.05, abs=1e-5)  # 0.10 / 2 legal actions

    device = torch.device("cpu")
    model = EntityTokenTransformer(
        ModelConfig(d_model=32, n_layers=1, n_heads=2, ffn_dim=64, pointer_dim=16, value_bins=51)
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    popart = PopArtNormalizer()

    obs = create_visible_base()
    map_obs = replace(
        obs,
        summary=replace(obs.summary, screen_kind=ScreenKind.MAP),
        choices=replace(obs.choices, options=()),
    )
    c_feat, m_feat = extract_features(obs), extract_features(map_obs)
    c_mask = build_action_mask(obs)
    m_mask = tuple([True, True] + [False] * (len(c_mask) - 2))

    # Strategic temperature softens strategic screens while combat_temperature sharpens combat.
    _, _, _, mp_base = select_actions(
        model, [c_feat, m_feat], [c_mask, m_mask], device=device, use_bf16=False,
        combat_temperature=1.0, strategic_temperature=1.0, return_max_probs=True,
    )
    _, _, _, mp_split = select_actions(
        model, [c_feat, m_feat], [c_mask, m_mask], device=device, use_bf16=False,
        combat_temperature=0.7, strategic_temperature=1.5, return_max_probs=True,
    )
    assert mp_split[0] >= mp_base[0] - 1e-6
    assert mp_split[1] <= mp_base[1] + 1e-6

    buf = RolloutBuffer(rollout_steps=4, num_workers=2)
    for _ in range(4):
        acts, lps, vals, mps = select_actions(
            model, [c_feat, m_feat], [c_mask, m_mask], device=device, use_bf16=False,
            combat_temperature=0.85, strategic_temperature=1.35, strategic_epsilon=0.06,
            popart=popart, return_max_probs=True,
        )
        buf.add([c_feat, m_feat], [c_mask, m_mask], acts, lps, vals, [1.0, 2.0], [False, False], [False, False], max_probs=mps)
    buf.compute_gae(np.zeros((2,), dtype=np.float32), gamma=0.99, gae_lambda=0.95)
    ppo_cfg = PPOConfig(
        rollout_steps=4, ppo_epochs=1, minibatch_size=8,
        combat_temperature=0.85, strategic_temperature=1.35, strategic_epsilon=0.06,
        strategic_ent_mult=10.0, use_bf16=False,
        ppg_epochs=1, ppg_minibatch_size=8,
    )
    metrics = ppo_update(model, opt, buf, ppo_cfg, device=device, popart=popart)
    assert np.isfinite(metrics.value_loss) and metrics.value_loss > 0.0
    assert abs(metrics.approx_kl) < 0.05

    replay = PpgReplayBuffer(max_rollouts=2)
    f_all, m_all, _, _, _, _, ret_all = buf.flatten()
    replay.add_rollout(f_all, m_all, ret_all)
    ppg_m = ppg_auxiliary_update(model, opt, replay, ppo_cfg, device=device, popart=popart)
    assert np.isfinite(ppg_m.aux_value_loss) and ppg_m.aux_value_loss > 0.0

    # HL-Gauss loss is lower when logits peak smoothly around the target bin than on the wrong side.
    good_logits = torch.full((2, 51), -2.0)
    good_logits[0, 24:27] = torch.tensor([1.0, 2.0, 1.0])  # centered at 0.0
    good_logits[1, 49:51] = torch.tensor([1.0, 2.0])       # centered at +4.0
    wrong_logits = torch.full((2, 51), -2.0)
    wrong_logits[0, 0:3] = torch.tensor([2.0, 1.0, 0.5])   # far away at -4.0
    wrong_logits[1, 0:3] = torch.tensor([2.0, 1.0, 0.5])
    targets = torch.tensor([0.0, 4.0])
    assert float(hl_gauss_loss(good_logits, targets)) < float(hl_gauss_loss(wrong_logits, targets))

    # 2. Per-episode random card bans mask banned CARD_REWARD options while keeping >=1 legal card.
    reward_obs = replace(
        obs,
        summary=replace(obs.summary, screen_kind=ScreenKind.REWARD),
        choices=ChoiceState(
            options=(
                OptionToken(option_kind=int(OptionKind.CARD_REWARD), entity_id=101, upgrade_level=0, price=0, enabled=1, amount=0),
                OptionToken(option_kind=int(OptionKind.CARD_REWARD), entity_id=102, upgrade_level=0, price=0, enabled=1, amount=0),
                OptionToken(option_kind=int(OptionKind.CARD_REWARD), entity_id=103, upgrade_level=0, price=0, enabled=1, amount=0),
            )
        ),
    )
    reward_mask = build_action_mask(reward_obs)
    reward_tr = replace(
        _make_transition(screen_kind=ScreenKind.REWARD, in_combat=False, total_floor=5),
        action_mask=reward_mask,
        observation=reward_obs,
    )
    env_cfg = VecEnvConfig(num_workers=1, seed_domain=SeedDomain.TRAINING, card_ban_prob=0.25)
    with Sts2VecEnv(env_cfg, worker_factory=lambda wid: _MockWorker(wid)) as env:  # type: ignore[arg-type]
        # Ban 2 of 3 offered cards -> those 2 masked out, 3rd kept legal.
        env._slot_banned_cards[0] = frozenset({101, 102})
        _, m_banned = env._prepare_obs(reward_tr, slot=0)
        assert not m_banned[SELECT_OPTION_START + 0]
        assert not m_banned[SELECT_OPTION_START + 1]
        assert m_banned[SELECT_OPTION_START + 2]

        # Ban all 3 offered cards -> safety guard keeps at least 1 card choice legal.
        env._slot_banned_cards[0] = frozenset({101, 102, 103})
        _, m_all = env._prepare_obs(reward_tr, slot=0)
        legal_cards = sum(int(bool(m_all[SELECT_OPTION_START + k])) for k in range(3))
        assert legal_cards == 1


def test_local_optimum_watchdog_diagnoses_and_self_corrects() -> None:
    from sts2_rl.action_mask import END_TURN_OR_CONFIRM, SELECT_OPTION_START
    from sts2_rl.observation import ChoiceState, OptionKind, OptionToken
    from sts2_rl.watchdog import (
        LocalOptimumWatchdog,
        RolloutDiversityStats,
        WatchdogConfig,
        compute_rollout_diversity,
    )

    # 1. Rollout diversity helper accurately measures card picks, skips, and top-5 concentration.
    base_obs = create_visible_base()
    rew_obs = replace(
        base_obs,
        summary=replace(base_obs.summary, screen_kind=ScreenKind.REWARD),
        choices=ChoiceState(
            options=(
                OptionToken(option_kind=int(OptionKind.CARD_REWARD), entity_id=101, upgrade_level=0, price=0, enabled=1, amount=0),
                OptionToken(option_kind=int(OptionKind.CARD_REWARD), entity_id=102, upgrade_level=0, price=0, enabled=1, amount=0),
            )
        ),
    )
    rew_feat = extract_features(rew_obs)
    feats = [rew_feat] * 12
    acts = [SELECT_OPTION_START + 0] * 8 + [SELECT_OPTION_START + 1] * 2 + [END_TURN_OR_CONFIRM] * 2
    div = compute_rollout_diversity(feats, acts)
    assert div.card_picks == 10 and div.card_skips == 2 and div.unique_cards_picked == 2
    assert div.top5_card_share == pytest.approx(1.0)

    # 2. Watchdog detects STRATEGIC_COLLAPSE, DECK_FIXATION, CRITIC_STAGNATION, OVER_EXPLORATION, FLOOR_PLATEAU.
    wd = LocalOptimumWatchdog(
        WatchdogConfig(
            warmup_updates=1,
            cooldown_updates=2,
            streak_threshold=2,
            critic_streak_threshold=2,
            plateau_patience=4,
        )
    )
    healthy_div = RolloutDiversityStats(card_picks=80, card_skips=10, unique_cards_picked=40, top5_card_share=0.25)
    fixated_div = RolloutDiversityStats(
        card_picks=80, card_skips=5, unique_cards_picked=10, top5_card_share=0.72,
        top5_cards=(("CARD.ANGER", 30), ("CARD.SETUP_STRIKE", 15)),
    )

    # Strategic collapse (REST_SITE entropy -> 0.004).
    assert wd.observe(1, mean_floor=20.0, win_rate=0.0, explained_variance=0.75, combat_entropy=0.55, strategic_entropy=0.18, reward_entropy=0.15, rest_entropy=0.01, diversity=healthy_div, cur_card_ban_prob=0.20, cur_strategic_temp=1.1, cur_strategic_ent_mult=5.0, cur_hard_floor_threshold=24) is None
    act1 = wd.observe(2, mean_floor=20.0, win_rate=0.0, explained_variance=0.75, combat_entropy=0.55, strategic_entropy=0.18, reward_entropy=0.15, rest_entropy=0.01, diversity=healthy_div, cur_card_ban_prob=0.20, cur_strategic_temp=1.1, cur_strategic_ent_mult=5.0, cur_hard_floor_threshold=24)
    assert act1 is not None and act1.diagnosis == "STRATEGIC_COLLAPSE"
    assert act1.new_strategic_ent_mult is not None and act1.new_strategic_ent_mult > 5.0
    assert act1.new_strategic_temperature is not None and act1.new_strategic_temperature > 1.1

    # Deck fixation -> boosts card_ban_prob and names over-picked cards.
    wd.observe(3, mean_floor=20.0, win_rate=0.0, explained_variance=0.75, combat_entropy=0.55, strategic_entropy=0.55, reward_entropy=0.50, rest_entropy=0.40, diversity=fixated_div, cur_card_ban_prob=0.20, cur_strategic_temp=1.2, cur_strategic_ent_mult=10.0, cur_hard_floor_threshold=24)
    act2 = wd.observe(4, mean_floor=20.0, win_rate=0.0, explained_variance=0.75, combat_entropy=0.55, strategic_entropy=0.55, reward_entropy=0.50, rest_entropy=0.40, diversity=fixated_div, cur_card_ban_prob=0.20, cur_strategic_temp=1.2, cur_strategic_ent_mult=10.0, cur_hard_floor_threshold=24)
    assert act2 is not None and act2.diagnosis == "DECK_FIXATION"
    assert "CARD.ANGER" in act2.reason
    assert act2.new_card_ban_prob is not None and act2.new_card_ban_prob > 0.20

    # Critic stagnation -> triggers extra PPG phase.
    wd.observe(5, mean_floor=20.0, win_rate=0.0, explained_variance=0.20, combat_entropy=0.55, strategic_entropy=0.55, reward_entropy=0.50, rest_entropy=0.40, diversity=healthy_div, cur_card_ban_prob=0.28, cur_strategic_temp=1.2, cur_strategic_ent_mult=10.0, cur_hard_floor_threshold=24)
    act3 = wd.observe(6, mean_floor=20.0, win_rate=0.0, explained_variance=0.20, combat_entropy=0.55, strategic_entropy=0.55, reward_entropy=0.50, rest_entropy=0.40, diversity=healthy_div, cur_card_ban_prob=0.28, cur_strategic_temp=1.2, cur_strategic_ent_mult=10.0, cur_hard_floor_threshold=24)
    assert act3 is not None and act3.diagnosis == "CRITIC_STAGNATION" and act3.trigger_extra_ppg

    # Over-exploration -> cools down exploration parameters.
    wd.observe(7, mean_floor=15.0, win_rate=0.0, explained_variance=0.75, combat_entropy=1.30, strategic_entropy=1.25, reward_entropy=1.10, rest_entropy=0.90, diversity=healthy_div, cur_card_ban_prob=0.35, cur_strategic_temp=1.5, cur_strategic_ent_mult=20.0, cur_hard_floor_threshold=24)
    act4 = wd.observe(8, mean_floor=15.0, win_rate=0.0, explained_variance=0.75, combat_entropy=1.30, strategic_entropy=1.25, reward_entropy=1.10, rest_entropy=0.90, diversity=healthy_div, cur_card_ban_prob=0.35, cur_strategic_temp=1.5, cur_strategic_ent_mult=20.0, cur_hard_floor_threshold=24)
    assert act4 is not None and act4.diagnosis == "OVER_EXPLORATION"
    assert act4.new_strategic_temperature is not None and act4.new_strategic_temperature < 1.5
    assert act4.new_card_ban_prob is not None and act4.new_card_ban_prob < 0.35

    # State round-trip preserves counters cleanly.
    wd2 = LocalOptimumWatchdog(wd.config)
    wd2.load_state_dict(wd.state_dict())
    assert wd2.interventions == wd.interventions == 4
    assert wd2.best_floor == pytest.approx(wd.best_floor)


def test_p0_p1_symlog_hl_gauss_scoped_epsilon_low_hp_rest_and_onpolicy_defaults() -> None:
    from sts2_rl.model import hl_gauss_loss, symexp, symlog
    from sts2_rl.ppo import PopArtNormalizer
    from sts2_rl.train import _load_init_weights_compatible, build_arg_parser
    from sts2_rl.watchdog import LocalOptimumWatchdog, RolloutDiversityStats, WatchdogConfig

    # 1. Symlog HL-Gauss distinguishes high winning returns (220 vs 40) without clamping,
    #    and skips PopArt updates so bin semantics never drift.
    raw = torch.tensor([-120.0, 0.0, 40.0, 220.0])
    assert torch.allclose(symexp(symlog(raw)), raw, atol=1e-4)

    high_bin_logits = torch.full((1, 51), -4.0)
    high_bin_logits[0, 47] = 6.0  # ~symlog(220) = 5.40 in [-6, 6]
    mid_bin_logits = torch.full((1, 51), -4.0)
    mid_bin_logits[0, 39] = 6.0   # ~symlog(40) = 3.71 in [-6, 6]
    win_target = torch.tensor([220.0])
    assert float(
        hl_gauss_loss(high_bin_logits, win_target, v_min=-6.0, v_max=6.0, num_bins=51, symlog_targets=True)
    ) < float(
        hl_gauss_loss(mid_bin_logits, win_target, v_min=-6.0, v_max=6.0, num_bins=51, symlog_targets=True)
    )

    device = torch.device("cpu")
    symlog_model = EntityTokenTransformer(
        ModelConfig(d_model=32, n_layers=1, n_heads=2, ffn_dim=64, pointer_dim=16, value_bins=51, value_min=-6.0, value_max=6.0, value_symlog=True)
    ).to(device)
    assert symlog_model.value_bin_centers is not None
    assert float(symlog_model.value_bin_centers[-1].item()) > 350.0

    # Warm-starting symlog model from linear [-4, 4] checkpoint preserves symlog bin centers & resets value_head.
    linear_model = EntityTokenTransformer(
        ModelConfig(d_model=32, n_layers=1, n_heads=2, ffn_dim=64, pointer_dim=16, value_bins=51, value_min=-4.0, value_max=4.0, value_symlog=False)
    ).to(device)
    _, _, fresh_keys = _load_init_weights_compatible(
        symlog_model,
        linear_model.state_dict(),
        src_model_config={"value_bins": 51, "value_min": -4.0, "value_max": 4.0, "value_symlog": False},
    )
    assert {"value_bin_centers", "value_head.weight", "value_head.bias"} <= set(fresh_keys)
    assert float(symlog_model.value_bin_centers[-1].item()) > 350.0

    # 2. strategic_epsilon is scoped strictly to REWARD/REST_SITE (never MAP) & low-HP REST_SITE gating works.
    base_obs = create_visible_base()
    map_obs = replace(base_obs, summary=replace(base_obs.summary, screen_kind=ScreenKind.MAP), choices=replace(base_obs.choices, options=()))
    full_hp_rest = replace(
        base_obs,
        summary=replace(base_obs.summary, screen_kind=ScreenKind.REST_SITE),
        player=replace(base_obs.player, hp=80, max_hp=80),
        choices=replace(base_obs.choices, options=()),
    )
    low_hp_rest = replace(
        base_obs,
        summary=replace(base_obs.summary, screen_kind=ScreenKind.REST_SITE),
        player=replace(base_obs.player, hp=40, max_hp=80),
        choices=replace(base_obs.choices, options=()),
    )
    map_feat, full_feat, low_feat = extract_features(map_obs), extract_features(full_hp_rest), extract_features(low_hp_rest)
    two_mask = tuple([True, True] + [False] * (len(build_action_mask(base_obs)) - 2))

    # Full-HP rest sites are excluded from rest_entropy; PopArt stays uninitialized for symlog critic.
    buf_full = RolloutBuffer(rollout_steps=2, num_workers=1)
    popart = PopArtNormalizer()
    for _ in range(2):
        acts, lps, vals, mps = select_actions(
            symlog_model, [full_feat], [two_mask], device=device, use_bf16=False,
            strategic_epsilon=0.02, popart=popart, return_max_probs=True,
        )
        buf_full.add([full_feat], [two_mask], acts, lps, vals, [10.0], [False], [False], max_probs=mps)
    buf_full.compute_gae(np.zeros((1,), dtype=np.float32), gamma=0.99, gae_lambda=0.95)
    opt = torch.optim.AdamW(symlog_model.parameters(), lr=1e-3)
    ppo_cfg = PPOConfig(rollout_steps=2, ppo_epochs=1, minibatch_size=2, strategic_epsilon=0.02, use_bf16=False)
    m_full = ppo_update(symlog_model, opt, buf_full, ppo_cfg, device=device, popart=popart)
    assert m_full.rest_entropy == pytest.approx(0.0)
    assert not popart.initialized

    buf_low = RolloutBuffer(rollout_steps=2, num_workers=2)
    for _ in range(2):
        acts, lps, vals, mps = select_actions(
            symlog_model, [map_feat, low_feat], [two_mask, two_mask], device=device, use_bf16=False,
            strategic_epsilon=0.02, popart=popart, return_max_probs=True,
        )
        buf_low.add([map_feat, low_feat], [two_mask, two_mask], acts, lps, vals, [5.0, 5.0], [False, False], [False, False], max_probs=mps)
    buf_low.compute_gae(np.zeros((2,), dtype=np.float32), gamma=0.99, gae_lambda=0.95)
    m_low = ppo_update(symlog_model, opt, buf_low, ppo_cfg, device=device, popart=popart)
    assert m_low.rest_entropy > 0.0
    assert abs(m_low.approx_kl) < 0.05  # MAP(eps=0) and REST(eps=0.02) importance ratios match exactly.

    # 3. Watchdog does NOT escalate global strategic_temperature on isolated rest_entropy dip,
    #    and stops once capped at 0.02.
    wd = LocalOptimumWatchdog(WatchdogConfig(warmup_updates=1, cooldown_updates=1, streak_threshold=2))
    healthy_div = RolloutDiversityStats(card_picks=80, card_skips=10, unique_cards_picked=60, top5_card_share=0.30)
    wd.observe(1, mean_floor=20.0, win_rate=0.0, explained_variance=0.78, combat_entropy=0.80, strategic_entropy=0.42, reward_entropy=0.28, rest_entropy=0.003, diversity=healthy_div, cur_card_ban_prob=0.10, cur_strategic_temp=1.08, cur_strategic_ent_mult=3.0, cur_hard_floor_threshold=24, cur_strategic_epsilon=0.01)
    act = wd.observe(2, mean_floor=20.0, win_rate=0.0, explained_variance=0.78, combat_entropy=0.80, strategic_entropy=0.42, reward_entropy=0.28, rest_entropy=0.003, diversity=healthy_div, cur_card_ban_prob=0.10, cur_strategic_temp=1.08, cur_strategic_ent_mult=3.0, cur_hard_floor_threshold=24, cur_strategic_epsilon=0.01)
    assert act is not None and act.diagnosis == "REST_COLLAPSE"
    assert act.new_strategic_temperature is None
    assert act.new_strategic_epsilon is not None and act.new_strategic_epsilon <= 0.02
    # Once already at cap, no redundant intervention fires.
    wd.observe(3, mean_floor=20.0, win_rate=0.0, explained_variance=0.78, combat_entropy=0.80, strategic_entropy=0.42, reward_entropy=0.28, rest_entropy=0.003, diversity=healthy_div, cur_card_ban_prob=0.10, cur_strategic_temp=1.08, cur_strategic_ent_mult=4.5, cur_hard_floor_threshold=24, cur_strategic_epsilon=0.02)
    act_capped = wd.observe(4, mean_floor=20.0, win_rate=0.0, explained_variance=0.78, combat_entropy=0.80, strategic_entropy=0.42, reward_entropy=0.28, rest_entropy=0.003, diversity=healthy_div, cur_card_ban_prob=0.10, cur_strategic_temp=1.08, cur_strategic_ent_mult=4.5, cur_hard_floor_threshold=24, cur_strategic_epsilon=0.02)
    assert act_capped is None

    # 4. CLI defaults enforce true on-policy rollout, P1 update depth, and symlog critic.
    cli = build_arg_parser().parse_args([])
    assert cli.double_buffer is False
    assert cli.ppo_epochs == 2
    assert cli.minibatch_size == 512
    assert cli.hard_floor_threshold == 24
    assert cli.no_value_symlog is False


def test_training_efficiency_optimizations_curriculum_conditioning_cache_and_cuda_graph() -> None:
    import random as _random
    from sts2_rl.curriculum import AscensionCurriculum, AscensionCurriculumConfig
    from sts2_rl.ppo import BucketedInferenceGraph

    # 1. Curriculum focuses on unmastered start_ascension without wasting early episodes on max_ascension,
    #    round-trips state_dict, and scale-up workers sample from curriculum instead of hardcoding max.
    curr = AscensionCurriculum(
        AscensionCurriculumConfig(
            enabled=True,
            start_ascension=0,
            max_ascension=10,
            win_rate_threshold=0.20,
            min_episodes=5,
            window_size=10,
        )
    )
    rng = _random.Random(123)
    early = [curr.sample_ascension("IRONCLAD", rng=rng) for _ in range(200)]
    assert 10 not in early
    assert early.count(0) > 120  # ~75% focused on mastering A0 first
    for i in range(5):
        curr.record("IRONCLAD", 0, won=(i < 2))  # 40% >= 20% -> A0 mastered
    assert curr.is_mastered("IRONCLAD", 0)
    post = [curr.sample_ascension("IRONCLAD", rng=rng) for _ in range(200)]
    assert 10 in post  # Full mixture unlocks once A0 is mastered

    restored_curr = AscensionCurriculum(curr.config)
    restored_curr.load_state_dict(curr.state_dict())
    assert restored_curr.is_mastered("IRONCLAD", 0)
    assert restored_curr.summary("IRONCLAD")["frontier_ascension"] == 1

    seen_asc: list[int] = []

    class _AscMockWorker(_MockWorker):
        def reset(self, *, seed: str, character: str = "IRONCLAD", ascension: int = 10) -> Transition:
            seen_asc.append(ascension)
            return super().reset(seed=seed, character=character, ascension=ascension)

    curr_fresh = AscensionCurriculum(
        AscensionCurriculumConfig(enabled=True, start_ascension=0, max_ascension=10, min_episodes=10, window_size=20)
    )
    vec_cfg = VecEnvConfig(num_workers=2, min_workers=1, ascension=10, card_ban_prob=0.25, seed_domain=SeedDomain.TRAINING)
    with Sts2VecEnv(vec_cfg, worker_factory=lambda wid: _AscMockWorker(wid), curriculum=curr_fresh) as env:  # type: ignore[arg-type]
        env.reset()
        env.adjust_active_workers(1)
        seen_asc.clear()
        env.adjust_active_workers(2)
        assert len(seen_asc) == 1 and seen_asc[0] < 10

        # 2. Card-ban conditioning flows end-to-end through collect_async_rollout -> ppo_update -> ban_proj grads.
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tiny = EntityTokenTransformer(
            ModelConfig(d_model=32, n_layers=1, n_heads=2, ffn_dim=64, pointer_dim=16, dropout=0.0)
        ).to(device)
        opt = torch.optim.AdamW(tiny.parameters(), lr=1e-2)
        buf = VariableRolloutBuffer(num_workers=2)
        last_v, _, steps = env.collect_async_rollout(
            8,
            buf,
            lambda f, m, b, p: select_actions(
                tiny, f, m, device=device, use_bf16=False, banned_card_ids=b, plan_id=p, return_max_probs=True
            ),
            batch_wait_ms=0.5,
            pass_conditioning=True,
        )
        assert steps == 8
        ban_arr, _ = buf.flatten_conditioning()
        assert ban_arr is not None and bool((ban_arr > 0).any())
        buf.compute_gae(last_v, gamma=0.99, gae_lambda=0.95)
        ban_w_before = tiny.ban_proj.weight.detach().clone()
        ppo_update(
            tiny,
            opt,
            buf,
            PPOConfig(rollout_steps=4, ppo_epochs=1, minibatch_size=8, use_bf16=False),
            device=device,
        )
        assert not torch.equal(ban_w_before, tiny.ban_proj.weight.detach())

    # 3. trim_padding=False matches trim_padding=True, StaticPrior eval cache refreshes on weight update,
    #    and BucketedInferenceGraph captures & replays cleanly on CUDA.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = EntityTokenTransformer(
        ModelConfig(d_model=32, n_layers=1, n_heads=2, ffn_dim=64, pointer_dim=16, dropout=0.0)
    ).to(device)
    net.eval()
    obs = create_visible_base()
    feat = extract_features(obs)
    mask = build_action_mask(obs)
    inputs = collate_feature_batches([feat, feat], [mask, mask], device=device)
    amask = inputs.pop("action_mask")
    with torch.inference_mode():
        pv_trim = net(**inputs, action_mask=amask, trim_padding=True)
        pv_fast = net(**inputs, action_mask=amask, trim_padding=False)
        assert torch.allclose(pv_trim.value, pv_fast.value, atol=1e-5)
        assert torch.allclose(pv_trim.logits[amask], pv_fast.logits[amask], atol=1e-5)

        if device.type == "cuda":
            runner = BucketedInferenceGraph(net, device=device, use_bf16=False)
            g_logits, g_val = runner.forward(inputs, amask)
            g_val_before = g_val.clone()
            assert torch.allclose(g_val_before, pv_fast.value, atol=1e-4)
            assert torch.allclose(g_logits[amask], pv_fast.logits[amask], atol=1e-4)

            # Mutate weights via load_state_dict and confirm CUDA Graph sees refreshed StaticPrior cache.
            sd = {k: v.clone() for k, v in net.state_dict().items()}
            sd["entity_embedding.weight"].mul_(2.5)
            if "static_prior_net.2.weight" in sd:
                sd["static_prior_net.2.weight"].fill_(0.15)
            net.load_state_dict(sd)
            g_logits2, g_val2 = runner.forward(inputs, amask)
            pv_after = net(**inputs, action_mask=amask, trim_padding=False)
            assert torch.allclose(g_val2, pv_after.value, atol=1e-4)
            assert not torch.allclose(g_val2, g_val_before, atol=1e-4)

    # 4. evaluate_policy with reuse_workers preserves worker lifecycle.
    reused = [_MockWorker(50), _MockWorker(51)]
    rep = evaluate_policy(
        net.to("cpu"),
        seeds=evaluation_seeds(count=4, start=20),
        device=torch.device("cpu"),
        use_bf16=False,
        reuse_workers=reused,  # type: ignore[arg-type]
    )
    assert rep.num_episodes == 4
    assert all(not w.closed for w in reused)
    for w in reused:
        w.close()


def test_choice_uniform_potion_exploration_rare_replay_history_and_moe() -> None:
    import random as _random
    from sts2_rl.action_mask import (
        DISCARD_POTION_START,
        END_TURN_OR_CONFIRM,
        play_card_action,
        use_potion_action,
    )
    from sts2_rl.observation import MapNodeKind, MapNodeToken, MapState
    from sts2_rl.ppo import choice_uniform_probs, parse_screen_coeff_spec
    from sts2_rl.public_history import PublicHistory
    from sts2_rl.seeds import PrioritizedTrainingSeedSampler

    # 1. Choice-uniform assigns equal group mass to multi-target card vs 1-target card vs EndTurn,
    #    and assigns 0 mass to DiscardPotion when non-discard actions exist.
    obs = create_visible_base()
    raw_mask = build_action_mask(obs)
    m_t = torch.tensor(raw_mask, dtype=torch.bool).unsqueeze(0)
    cu = choice_uniform_probs(m_t)[0]
    # Legal non-discard choice groups in fixture: EndTurn (1), Hand0/Strike (2 targets), Hand1/Defend (1), Pot0 (2 targets) = 4 groups.
    assert float(cu.sum().item()) == pytest.approx(1.0, abs=1e-6)
    assert float(cu[END_TURN_OR_CONFIRM].item()) == pytest.approx(0.25, abs=1e-6)
    assert float(cu[play_card_action(0, 1)].item() + cu[play_card_action(0, 2)].item()) == pytest.approx(0.25, abs=1e-6)
    assert float(cu[play_card_action(1, 0)].item()) == pytest.approx(0.25, abs=1e-6)
    assert float(cu[use_potion_action(0, 1)].item() + cu[use_potion_action(0, 2)].item()) == pytest.approx(0.25, abs=1e-6)
    assert float(cu[DISCARD_POTION_START].item()) == pytest.approx(0.0, abs=1e-6)

    # 2. Elite/Boss potion exploration + per-screen coeffs produce exact epoch-0 IS ratio (approx_kl == 0).
    elite_obs = replace(
        obs,
        map=MapState(
            nodes=(MapNodeToken(col=0, row=5, kind=MapNodeKind.ELITE, visited=1),),
            edges=(),
            current_node=0,
        ),
    )
    elite_feat = extract_features(elite_obs)
    elite_mask = build_action_mask(elite_obs)
    device = torch.device("cpu")
    moe_net = EntityTokenTransformer(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=2,
            ffn_dim=64,
            pointer_dim=16,
            dropout=0.0,
            char_experts=4,
            char_expert_ff=32,
        )
    ).to(device)
    ent_by_s = parse_screen_coeff_spec("MAP=2.0,REWARD=3.5")
    exp_by_s = parse_screen_coeff_spec("COMBAT=0.02,REWARD=0.05")
    assert len(ent_by_s) == 2 and len(exp_by_s) == 2

    buf = RolloutBuffer(rollout_steps=3, num_workers=1)
    for _ in range(3):
        acts, lps, vals, mps = select_actions(
            moe_net,
            [elite_feat],
            [elite_mask],
            device=device,
            use_bf16=False,
            exploration_by_screen=exp_by_s,
            potion_exploration_eps=0.10,
            choice_uniform=True,
            return_max_probs=True,
        )
        buf.add([elite_feat], [elite_mask], acts, lps, vals, [0.5], [False], [False], max_probs=mps)
    buf.compute_gae(np.zeros((1,), dtype=np.float32), gamma=0.99, gae_lambda=0.95)
    opt = torch.optim.AdamW(moe_net.parameters(), lr=1e-4)
    m_moe = ppo_update(
        moe_net,
        opt,
        buf,
        PPOConfig(
            rollout_steps=3,
            ppo_epochs=1,
            minibatch_size=3,
            use_bf16=False,
            use_choice_uniform=True,
            potion_exploration_eps=0.10,
            ent_coef_by_screen=ent_by_s,
            exploration_by_screen=exp_by_s,
        ),
        device=device,
    )
    assert np.isfinite(m_moe.policy_loss)
    assert abs(m_moe.approx_kl) < 1e-4  # Exact IS behavior matching on Elite combat with potion_eps + choice_uniform!

    # 3. Empirical rare-build winning replay prioritizes rare winning builds strictly in TRAINING domain.
    sampler = PrioritizedTrainingSeedSampler(
        hard_seed_prob=0.0, rare_seed_prob=0.5, min_pool_size=2, max_replays_per_seed=2
    )
    t_seeds = training_seeds(20)
    for i in range(10):
        sampler.record_episode(
            seed=t_seeds[i], character="IRONCLAD", final_floor=50, is_victory=True, stalled=False,
            item_ids=[10, 11, 12, 13],  # Common build
        )
    # Now record 2 rare winning builds with never-seen vocab IDs.
    sampler.record_episode(
        seed=t_seeds[10], character="IRONCLAD", final_floor=50, is_victory=True, stalled=False,
        item_ids=[901, 902, 903, 904],
    )
    sampler.record_episode(
        seed=t_seeds[11], character="IRONCLAD", final_floor=50, is_victory=True, stalled=False,
        item_ids=[905, 906, 907, 908],
    )
    assert sampler.rare_pool_size >= 2
    rng = _random.Random(99)
    drawn = [p[0] for _ in range(30) if (p := sampler.sample_hard(rng)) is not None]
    assert len(drawn) >= 2
    assert all(domain_of(s) == SeedDomain.TRAINING for s in drawn)
    assert t_seeds[10] in drawn or t_seeds[11] in drawn

    # 4. Bounded PublicHistory resets across rooms and tracks declined reward offers.
    hist = PublicHistory(action_window=4)
    s1 = hist.observe(act_index=0, total_floor=3, screen_kind=int(ScreenKind.REWARD), reward_signature=b"rew1")
    assert s1.room_steps == 0 and s1.declined_reward_count == 0
    hist.record(action_id=475, screen_kind=int(ScreenKind.REWARD), opened_reward_sig=b"rew1")
    s2 = hist.observe(act_index=0, total_floor=3, screen_kind=int(ScreenKind.REWARD), reward_signature=b"rew1")
    assert s2.declined_reward_count == 1 and hist.is_reward_declined(b"rew1")
    s3 = hist.observe(act_index=0, total_floor=4, screen_kind=int(ScreenKind.COMBAT))
    assert s3.room_steps == 0 and s3.declined_reward_count == 0


def test_taste_removal_dashboard_fast_collate_midrun_and_exit(tmp_path: Path) -> None:
    import json as _json
    import random as _random
    from sts2_rl.dashboard import generate_dashboard_html
    from sts2_rl.exit_search import (
        age_weight,
        build_combat_exit_label,
        exit_distillation_loss,
        read_exit_shard,
        write_exit_shard,
    )
    from sts2_rl.fast_collate import fast_collate_batches
    from sts2_rl.midrun_replay import MidRunCheckpoint, MidRunPrefixBank, fast_forward_worker
    from sts2_rl.observation import ChoiceState, OptionKind, OptionToken
    from sts2_rl.removal_rules import (
        RemovalRuleConfig,
        build_removal_priority_table,
        removal_teach_loss,
    )
    from sts2_rl.taste import TasteConfig, TasteController, taste_log_prob, taste_log_prob_scalar

    # 1. Taste exact logaddexp IS consistency + auto-derived families from entity_priors_v1.json.
    tc = TasteController(TasteConfig(p_episode=1.0, eps=0.35, seed=7), num_slots=2)
    fam_name = tc.begin_episode(0, seed=42, character="IRONCLAD")
    assert fam_name is not None
    log_q = torch.tensor([-1.2, -0.5])
    tk = torch.tensor([0.65, 1.0])
    ta = torch.tensor([0.175, 0.0])
    lp_vec = taste_log_prob(log_q, tk, ta)
    assert float(lp_vec[0].item()) == pytest.approx(taste_log_prob_scalar(-1.2, 0.65, 0.175), abs=1e-6)
    assert float(lp_vec[1].item()) == pytest.approx(-0.5, abs=1e-6)

    # 2. Removal teach->free guidance fades linearly & supervises single-card removal prompts.
    rcfg = RemovalRuleConfig(mode="free", coef=0.10, fade_updates=100, floor_scale=0.1)
    assert rcfg.current_coef(0) == pytest.approx(0.10)
    assert rcfg.current_coef(50) == pytest.approx(0.055)
    assert rcfg.current_coef(100) == pytest.approx(0.01)
    pri = torch.from_numpy(build_removal_priority_table())
    assert float(pri.max().item()) >= 60.0
    base = create_visible_base()
    # Pick a high-priority Strike/Curse id vs low-priority card id.
    hi_id = int(torch.argmax(pri).item())
    lo_id = int(torch.nonzero((pri > 0) & (pri <= 10.0), as_tuple=False)[0].item())
    rem_obs = replace(
        base,
        summary=replace(base.summary, screen_kind=ScreenKind.CARD_SELECT, select_min=1, select_max=1),
        choices=ChoiceState(
            options=(
                OptionToken(OptionKind.CARD_SELECT_CHOICE, lo_id, 0, 0, 1, 0),
                OptionToken(OptionKind.CARD_SELECT_CHOICE, hi_id, 0, 0, 1, 0),
            )
        ),
    )
    rem_feat = extract_features(rem_obs)
    rem_mask = build_action_mask(rem_obs)
    rem_in = fast_collate_batches([rem_feat], [rem_mask], device="cpu")
    rem_amask = rem_in.pop("action_mask")
    logits = torch.zeros((1, 539), dtype=torch.float32)
    rloss, rcov, ragree = removal_teach_loss(logits, rem_amask, rem_in, pri, coef=0.1)
    assert float(rcov.item()) == 1.0 and float(rloss.item()) > 0.0 and float(ragree.item()) == 0.0

    # 3. fast_collate_batches matches collate_feature_batches bit-for-bit.
    f0 = extract_features(base)
    m0 = build_action_mask(base)
    ref = collate_feature_batches([f0, rem_feat], [m0, rem_mask], device="cpu")
    fast = fast_collate_batches([f0, rem_feat], [m0, rem_mask], device="cpu")
    for k in ref:
        assert torch.equal(ref[k], fast[k]), f"mismatch on {k}"

    # 4. Self-contained HTML SVG dashboard generates cleanly from metrics.jsonl.
    run_dir = tmp_path / "demo_run"
    run_dir.mkdir()
    (run_dir / "metrics.jsonl").write_text(
        "\n".join(
            [
                _json.dumps({"update": 1, "env_steps": 1000, "episodes_completed": 10, "win_rate": 0.1, "mean_floor": 12.0, "max_floor": 20, "steps_per_sec": 500.0, "rollout_sec": 1.5, "train_sec": 0.5, "policy_loss": 0.02, "value_loss": 0.5, "approx_kl": 0.005, "explained_variance": 0.6, "combat_entropy": 0.8, "strategic_entropy": 0.4, "reward_entropy": 0.3, "rest_entropy": 0.1}),
                _json.dumps({"event": "eval", "update": 2, "eval_episodes": 100, "eval_win_rate": 0.25, "eval_mean_floor": 22.0, "top_fatal_encounters": [{"encounter": "ENCOUNTER.SLIME_BOSS", "seen": 10, "deaths": 4, "death_rate": 0.4, "mean_hp_loss_ratio": 0.5}]}),
            ]
        ),
        encoding="utf-8",
    )
    dash = generate_dashboard_html(run_dir)
    html_text = dash.read_text(encoding="utf-8")
    assert "<svg" in html_text and "ENCOUNTER.SLIME_BOSS" in html_text

    # 5. MidRunPrefixBank fast-forwards deterministically and rejects evaluation seeds.
    bank = MidRunPrefixBank(max_entries=8, min_floor=16)
    cp = MidRunCheckpoint(seed=training_seeds(1)[0], character="IRONCLAD", ascension=10, floor=20, action_prefix=(0, 0))
    assert bank.commit(cp)
    picked = bank.sample(_random.Random(1))
    assert picked == cp
    mw = _MockWorker(99)
    tr_ff = fast_forward_worker(mw, cp)
    assert tr_ff is not None and mw.step_idx == 2

    # 6. Combat-only ExIt search teacher rejects non-combat, round-trips shards, and gates loss on agreement.
    assert build_combat_exit_label(screen_kind=int(ScreenKind.REWARD), candidate_scores={0: 0.1, 1: 0.9}, policy_action=0) is None
    lbl = build_combat_exit_label(screen_kind=int(ScreenKind.COMBAT), candidate_scores={0: 0.1, 1: 0.8}, policy_action=0, min_margin=0.05, created_update=10)
    assert lbl is not None and lbl.best_action == 1
    shard = write_exit_shard([lbl], tmp_path / "exit.jsonl")
    assert read_exit_shard(shard) == [lbl]
    assert age_weight(10, 110, 200) == pytest.approx(0.5)
    t_prob = torch.from_numpy(lbl.boltzmann_target(beta=4.0)).unsqueeze(0)
    am = torch.zeros((1, 539), dtype=torch.bool)
    am[0, 0] = True
    am[0, 1] = True
    disagree_logits = torch.zeros((1, 539))
    disagree_logits[0, 0] = 2.0  # student prefers 0, search prefers 1 -> positive loss
    loss_d, w_d = exit_distillation_loss(disagree_logits, am, t_prob, torch.tensor([1.0]), coef=0.05)
    assert float(loss_d.item()) > 0.0 and float(w_d.item()) == 1.0
    agree_logits = torch.zeros((1, 539))
    agree_logits[0, 1] = 2.0  # student already agrees with search -> gated to 0.0
    loss_a, w_a = exit_distillation_loss(agree_logits, am, t_prob, torch.tensor([1.0]), coef=0.05)
    assert float(loss_a.item()) == 0.0 and float(w_a.item()) == 0.0





