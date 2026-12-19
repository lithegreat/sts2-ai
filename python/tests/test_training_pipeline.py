"""Core training pipeline tests: reward shaping, stall guards, PPO update, and checkpoints."""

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


