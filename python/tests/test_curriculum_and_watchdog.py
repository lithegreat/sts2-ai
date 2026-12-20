"""Curriculum, kickstart, paired eval, steam presence, watchdog, and P0/P1 critic tests."""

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
    assert status0 == "AI训练中 · A0"

    # Climbing into Act 2 / Act 3: shows mean_floor/total_floors, no Upd/sps jargon.
    act2, detail2, _ = format_training_presence(ascension=0, update=50, mean_floor=15.3, max_floor=25)
    assert act2 == "HIVE"
    assert detail2 == "0 · AI训练中 · 均15/48层"
    assert "Upd" not in detail2 and "sps" not in detail2

    act3, detail3, _ = format_training_presence(
        ascension=10, update=150, mean_floor=40.8, max_floor=48, win_rate=0.35, coop_players=4, custom_tag="多人AI"
    )
    assert act3 == "GLORY"
    assert detail3 == "10 · 多人AI · 胜35% · 均41/48层"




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


