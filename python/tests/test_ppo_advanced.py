"""Advanced PPO/PPG, PopArt, HL-Gauss, Macro/Micro GAE, and exploration tests."""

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


def test_uniform_kl_barrier_and_logical_minibatch_grad_accumulation() -> None:
    import copy
    from sts2_rl.ppo import partition_logical_minibatches, uniform_cross_entropy

    # 1. uniform_cross_entropy provides non-vanishing gradient on a collapsed logit and 0 on 1-action states.
    collapsed = torch.full((2, 539), -20.0, requires_grad=True)
    with torch.no_grad():
        collapsed[0, 0] = 20.0
        collapsed[0, 1] = -20.0
        collapsed[1, 0] = 5.0
    mask = torch.zeros((2, 539), dtype=torch.bool)
    mask[0, 0] = True
    mask[0, 1] = True
    mask[1, 0] = True  # single legal action
    ce = uniform_cross_entropy(collapsed, mask, choice_uniform=True)
    assert float(ce[0].item()) > 10.0
    assert float(ce[1].item()) == 0.0
    ce.sum().backward()
    assert collapsed.grad is not None
    # Collapsed unchosen action receives strong negative gradient (-0.5) to pull its logit back up.
    assert float(collapsed.grad[0, 1].item()) == pytest.approx(-0.5, abs=1e-4)
    assert float(collapsed.grad[1, 0].item()) == 0.0

    # 2. partition_logical_minibatches covers all indices once and keeps micro-batches length-sorted.
    counts = np.asarray([35, 90, 40, 120, 38, 115, 85, 42] * 4, dtype=np.int32)
    logical = partition_logical_minibatches(counts, minibatch_size=16, micro_batch_size=4, max_mb_tokens=600)
    all_idx = [int(i) for mb in logical for micro in mb for i in micro]
    assert sorted(all_idx) == list(range(len(counts)))
    assert len(logical) == 2

    # 3. Micro-batch gradient accumulation matches single-batch update with uniform_kl_by_screen active.
    torch.manual_seed(11)
    obs = create_visible_base()
    rest_obs = replace(obs, summary=replace(obs.summary, screen_kind=ScreenKind.REST_SITE))
    c_feat, r_feat = extract_features(obs), extract_features(rest_obs)
    c_mask = build_action_mask(obs)
    r_mask = tuple([True, True] + [False] * (len(c_mask) - 2))

    m_single = EntityTokenTransformer(ModelConfig(d_model=32, n_layers=1, n_heads=2, ffn_dim=64, pointer_dim=16, dropout=0.0))
    m_accum = copy.deepcopy(m_single)
    buf = RolloutBuffer(rollout_steps=8, num_workers=2)
    for _ in range(8):
        acts, lps, vals = select_actions(m_single, [c_feat, r_feat], [c_mask, r_mask], device=torch.device("cpu"), use_bf16=False)
        buf.add([c_feat, r_feat], [c_mask, r_mask], acts, lps, vals, [0.05, 0.1], [False, False], [False, False], in_combat=[True, False])
    buf.compute_gae(np.zeros((2,), dtype=np.float32), gamma=1.0, gae_lambda=0.99)

    base_cfg = PPOConfig(
        rollout_steps=8, ppo_epochs=1, minibatch_size=16, max_mb_tokens=0,
        use_bf16=False, confident_keep_prob=1.0,
        uniform_kl_by_screen=((int(ScreenKind.REST_SITE), 0.005),),
    )
    opt_s = torch.optim.AdamW(m_single.parameters(), lr=1e-3, weight_decay=0.0)
    opt_a = torch.optim.AdamW(m_accum.parameters(), lr=1e-3, weight_decay=0.0)
    np.random.seed(123)
    ms = ppo_update(m_single, opt_s, buf, replace(base_cfg, micro_batch_size=16), device=torch.device("cpu"))
    np.random.seed(123)
    ma = ppo_update(m_accum, opt_a, buf, replace(base_cfg, micro_batch_size=4), device=torch.device("cpu"))
    assert ms.uniform_kl_loss > 0.0
    assert ma.uniform_kl_loss == pytest.approx(ms.uniform_kl_loss, rel=1e-3, abs=1e-4)
    for ps, pa in zip(m_single.parameters(), m_accum.parameters()):
        assert torch.allclose(ps, pa, atol=1e-5)


def test_episode_gated_rollout_full_episode_aux_and_stitched_gae() -> None:
    from sts2_rl.ppo import EpisodeGatedRolloutBuffer

    obs = create_visible_base()
    feat = extract_features(obs)
    mask = build_action_mask(obs)

    # Multi-rollout episode: 3 steps in rollout 1 (ongoing) + 2 steps in rollout 2 (victory at floor 50).
    ep_buf = EpisodeGatedRolloutBuffer(num_workers=1, segment_len=3, max_pending_steps=20, stitch_segments=True)
    for step_floor in (1, 2, 3):
        ep_buf.add_step(
            0, feature=feat, action_mask=mask, action=0, log_prob=-0.5, value=0.2,
            reward=0.01, terminated=False, truncated=False, floor=step_floor, in_combat=False,
        )
    assert ep_buf.ready_steps == 0  # Held in pending until episode resolves

    ep_buf.add_step(
        0, feature=feat, action_mask=mask, action=0, log_prob=-0.5, value=0.4,
        reward=0.01, terminated=False, truncated=False, floor=25, in_combat=True, combat_cleared=True, post_hp_ratio=0.8,
    )
    ep_buf.add_step(
        0, feature=feat, action_mask=mask, action=0, log_prob=-0.5, value=0.6,
        reward=1.0, terminated=True, truncated=False, floor=50, in_combat=False, victory=True, final_floor=50,
    )
    assert ep_buf.ready_steps == 5

    ep_buf.compute_gae(np.zeros((1,), dtype=np.float32), gamma=1.0, gae_lambda=0.99, macro_micro=True, macro_gae_lambda=0.99)
    feats, _, _, _, _, advs, rets = ep_buf.flatten()
    win_t, win_m, hp_t, hp_m, fl_t, fl_m = ep_buf.flatten_aux()
    assert len(feats) == 5
    # Floor-1 step from rollout 1 received full terminal win & remaining-floors targets and un-truncated victory return!
    assert win_m.tolist() == [1.0] * 5
    assert win_t.tolist() == [1.0] * 5
    assert fl_t[0] == pytest.approx((50 - 1) / 60.0)
    assert hp_m[3] == 1.0 and hp_t[3] == pytest.approx(0.8)
    assert float(rets[0]) > 1.0  # Un-truncated return from floor 1 propagates the +1.0 victory reward all the way back

    # Force-release guard bounds memory when an episode hits max_pending_steps without ending.
    long_buf = EpisodeGatedRolloutBuffer(num_workers=1, segment_len=16, max_pending_steps=32)
    for k in range(32):
        long_buf.add_step(0, feature=feat, action_mask=mask, action=0, log_prob=-0.5, value=0.1, reward=0.0, terminated=False, truncated=False)
    assert long_buf.ready_steps == 16


def test_spirenet_recipe_cli_and_combat_sequence_trimming() -> None:
    from sts2_rl.features import TOKEN_MAP_NODE, TOKEN_MASTER_DECK_CARD
    from sts2_rl.observation import CardCostKind, CardTargetKind, CardToken, MapEdge, MapNodeKind, MapNodeToken, MapState
    from sts2_rl.train.cli import build_model_config, build_ppo_config, parse_train_args

    # 1. --recipe spirenet populates verified SpireNet defaults while allowing explicit CLI overrides.
    args_default = parse_train_args(["--recipe", "spirenet"])
    assert args_default.lr == pytest.approx(9e-5)
    assert args_default.shaping_min_scale == pytest.approx(1.0)
    assert args_default.hard_seed_prob == pytest.approx(0.0)
    assert args_default.acting_weights == "ema"
    ppo_default = build_ppo_config(args_default)
    assert any(sid == int(ScreenKind.CARD_SELECT) and val == pytest.approx(0.0005) for sid, val in ppo_default.uniform_kl_by_screen)

    args = parse_train_args(["--recipe", "spirenet", "--lr", "5e-5", "--num-workers", "64"])
    ppo_cfg = build_ppo_config(args)
    model_cfg = build_model_config(args, None)
    assert args.reward_preset == "unbiased"
    assert args.num_workers == 64
    assert ppo_cfg.learning_rate == pytest.approx(5e-5)
    assert ppo_cfg.effective_gae_gamma == pytest.approx(1.0)
    assert ppo_cfg.gamma == pytest.approx(0.9998)
    assert ppo_cfg.ppo_epochs == 1
    assert ppo_cfg.ppg_every == 0
    assert ppo_cfg.minibatch_size == 4096
    assert ppo_cfg.micro_batch_size == 512
    assert ppo_cfg.episode_gated_rollout is True
    assert len(ppo_cfg.uniform_kl_by_screen) >= 6
    assert model_cfg.dropout == 0.0
    assert model_cfg.value_symlog is False
    assert model_cfg.value_min == pytest.approx(-0.5)
    assert model_cfg.value_max == pytest.approx(2.5)

    # 2. Combat screen trims redundant MasterDeck and non-current MapNodes while keeping current MapNode.
    base = create_visible_base()
    deck = tuple(
        CardToken(
            card_id=10 + i, upgrade_level=0, cost_kind=CardCostKind.NORMAL, cost=1, playable=0,
            target_kind=CardTargetKind.ENEMY, preview_damage=6, preview_block=0, preview_hits=1,
            flags=0, enchantment_id=0, affliction_id=0,
        )
        for i in range(12)
    )
    nodes = tuple(MapNodeToken(col=i % 4, row=i // 4, kind=MapNodeKind.ELITE if i == 0 else MapNodeKind.MONSTER, visited=0) for i in range(12))
    rich = replace(
        base,
        player=replace(base.player, master_deck=deck),
        map=MapState(nodes=nodes, edges=(MapEdge(0, 4),), current_node=0),
    )
    combat_batch = extract_features(replace(rich, summary=replace(rich.summary, screen_kind=ScreenKind.COMBAT)))
    map_batch = extract_features(replace(rich, summary=replace(rich.summary, screen_kind=ScreenKind.MAP)))
    assert sum(1 for t in combat_batch.token_types if t == TOKEN_MASTER_DECK_CARD) == 0
    assert sum(1 for t in combat_batch.token_types if t == TOKEN_MAP_NODE) == 1
    assert sum(1 for t in map_batch.token_types if t == TOKEN_MASTER_DECK_CARD) == 12
    assert sum(1 for t in map_batch.token_types if t == TOKEN_MAP_NODE) == 12
    assert combat_batch.token_count <= map_batch.token_count - 20


def test_packed_rollout_batch_and_gpu_sample_block_roundtrip() -> None:
    from sts2_rl.actor_pool import PackedRolloutBatch, pack_buffer_to_chunk
    from sts2_rl.ppo.batching import GpuSampleBlock, collate_feature_batches

    obs = create_visible_base()
    feat = extract_features(obs)
    mask = build_action_mask(obs)

    buf = VariableRolloutBuffer(num_workers=2)
    for w in range(2):
        for s in range(4):
            buf.add_step(
                w, feature=feat, action_mask=mask, action=0, log_prob=-0.5, value=0.2,
                reward=0.01, terminated=(s == 3), truncated=False, floor=1 + s,
                in_combat=True, combat_cleared=(s == 3), post_hp_ratio=0.85,
                victory=(w == 1 and s == 3), final_floor=4, max_prob=0.6,
            )
    buf.compute_gae(np.zeros((2,), dtype=np.float32), gamma=1.0, gae_lambda=0.99)
    chunk = pack_buffer_to_chunk(buf, actor_id=0, weight_version=3, episodes=[])
    merged = PackedRolloutBatch([chunk, chunk])
    feats, masks, acts, lps, vals, advs, rets = merged.flatten()
    assert len(feats) == 16 and len(masks) == 16
    assert acts.shape == (16,) and rets.shape == (16,)

    # Verify PPO update consumes PackedRolloutBatch directly on CPU (and GpuSampleBlock on CUDA if available).
    model = EntityTokenTransformer(ModelConfig(d_model=32, n_layers=1, n_heads=2, ffn_dim=64, pointer_dim=16, dropout=0.0))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    cfg = PPOConfig(rollout_steps=4, ppo_epochs=1, minibatch_size=16, micro_batch_size=8, use_bf16=False)
    m = ppo_update(model, opt, merged, cfg, device=torch.device("cpu"))  # type: ignore[arg-type]
    assert np.isfinite(m.policy_loss) and np.isfinite(m.value_loss)

    if torch.cuda.is_available():
        dev = torch.device("cuda")
        counts = np.asarray([b.token_count for b in feats], dtype=np.int32)
        gb = GpuSampleBlock.try_build(feats, masks, device=dev, token_counts=counts)
        assert gb is not None
        idx_np = np.array([0, 3, 7, 15], dtype=np.int64)
        ref = collate_feature_batches([feats[i] for i in idx_np], [masks[i] for i in idx_np], device=dev)
        got = gb.gather(torch.from_numpy(idx_np).to(dev), int(counts[idx_np].max()))
        for k in ref:
            assert torch.equal(ref[k], got[k])


def test_linear_hl_gauss_refuses_popart_normalization() -> None:
    from sts2_rl.ppo import PopArtNormalizer

    # Linear 51-bin HL-Gauss (value_symlog=False, [-0.5, 2.5]) must NEVER invoke PopArt normalization/denormalization.
    device = torch.device("cpu")
    model = EntityTokenTransformer(
        ModelConfig(
            d_model=32, n_layers=1, n_heads=2, ffn_dim=64, pointer_dim=16,
            value_bins=51, value_min=-0.5, value_max=2.5, value_symlog=False, dropout=0.0,
        )
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    popart = PopArtNormalizer(mean=-0.06, std=0.05, initialized=False)

    obs = create_visible_base()
    feat = extract_features(obs)
    mask = build_action_mask(obs)

    _, _, vals_no_pa = select_actions(model, [feat], [mask], device=device, use_bf16=False, popart=None)
    _, _, vals_with_pa = select_actions(model, [feat], [mask], device=device, use_bf16=False, popart=popart)
    assert np.allclose(vals_no_pa, vals_with_pa, atol=1e-6)

    buf = RolloutBuffer(rollout_steps=4, num_workers=1)
    for _ in range(4):
        acts, lps, vals = select_actions(model, [feat], [mask], device=device, use_bf16=False, popart=popart)
        buf.add([feat], [mask], acts, lps, vals, [0.15], [False], [False])
    buf.compute_gae(np.zeros((1,), dtype=np.float32), gamma=1.0, gae_lambda=0.99)
    cfg = PPOConfig(rollout_steps=4, ppo_epochs=1, minibatch_size=4, use_bf16=False)
    ppo_update(model, opt, buf, cfg, device=device, popart=popart)
    assert not popart.initialized

    # Intra-iteration KL brake damps LR when minibatch KL > kl_lr_target and restores base LR after update.
    buf_big_kl = RolloutBuffer(rollout_steps=8, num_workers=1)
    for _ in range(8):
        acts, lps, vals = select_actions(model, [feat], [mask], device=device, use_bf16=False)
        # Artificially shift stored behavior log_prob so KL > kl_lr_target triggers intra-iteration damping.
        buf_big_kl.add([feat], [mask], acts, lps - 0.5, vals, [0.1], [False], [False])
    buf_big_kl.compute_gae(np.zeros((1,), dtype=np.float32), gamma=1.0, gae_lambda=0.99)
    opt_kl = torch.optim.AdamW(model.parameters(), lr=1e-3)
    cfg_kl = PPOConfig(
        rollout_steps=8, ppo_epochs=1, minibatch_size=4, micro_batch_size=4,
        kl_lr_target=0.01, target_kl=0.03, min_learning_rate=1e-5, use_bf16=False,
    )
    m_kl = ppo_update(model, opt_kl, buf_big_kl, cfg_kl, device=device)
    assert m_kl.kl_lr_scale_min < 1.0
    assert opt_kl.param_groups[0]["lr"] == pytest.approx(1e-3)
    # Per-minibatch target_kl stops after the first over-KL minibatch even when ppo_epochs == 1.
    step_counts = [st.get("step", 0) for st in opt_kl.state.values()]
    assert step_counts and int(max(step_counts)) == 1


def test_episode_gated_buffer_drops_pending_slots_on_scale_down() -> None:
    from sts2_rl.ppo.rollout import EpisodeGatedRolloutBuffer

    obs = create_visible_base()
    feat = extract_features(obs)
    mask = build_action_mask(obs)

    buf = EpisodeGatedRolloutBuffer(num_workers=3, segment_len=16, max_pending_steps=64)
    # Slot 0 and slot 2 both accumulate unfinished steps.
    for _ in range(3):
        buf.add_step(0, feature=feat, action_mask=mask, action=0, log_prob=-0.5, value=0.2, reward=0.05, terminated=False, truncated=False, floor=1)
        buf.add_step(2, feature=feat, action_mask=mask, action=0, log_prob=-0.5, value=0.8, reward=0.50, terminated=False, truncated=False, floor=15)

    dropped = buf.drop_pending_slots([2])
    assert dropped == 3

    # Slot 2 respawns later with a brand-new 2-step episode; it must NOT contain the dropped 3 steps.
    buf.add_step(2, feature=feat, action_mask=mask, action=0, log_prob=-0.5, value=0.1, reward=0.01, terminated=False, truncated=False, floor=1)
    buf.add_step(2, feature=feat, action_mask=mask, action=0, log_prob=-0.5, value=0.1, reward=-0.10, terminated=True, truncated=False, floor=2, final_floor=2)
    assert buf.ready_steps == 2

    buf.compute_gae(np.zeros((3,), dtype=np.float32), gamma=1.0, gae_lambda=0.99, max_batch_steps=None)
    feats, _, _, _, _, _, rets = buf.flatten()
    assert len(feats) == 2
    assert np.allclose(rets, [-0.088, -0.10], atol=1e-5)


def test_packed_gpu_sample_block_and_learner_cuda_graph_parity() -> None:
    import copy
    from sts2_rl.actor_pool import PackedRolloutBatch, pack_buffer_to_chunk
    from sts2_rl.ppo.batching import GpuSampleBlock
    from sts2_rl.ppo.train_graph import BucketedTrainStepGraph

    if not torch.cuda.is_available():
        pytest.skip("CUDA required for GpuSampleBlock packed & BucketedTrainStepGraph parity test")

    dev = torch.device("cuda")
    obs = create_visible_base()
    feat = extract_features(obs)
    mask = build_action_mask(obs)

    buf = VariableRolloutBuffer(num_workers=2)
    for w in range(2):
        for s in range(10):
            buf.add_step(
                w, feature=feat, action_mask=mask, action=0, log_prob=-0.7, value=0.15,
                reward=0.01, terminated=(s == 9), truncated=False, floor=1 + s,
                in_combat=True, combat_cleared=(s == 9), post_hp_ratio=0.80,
                victory=(w == 1 and s == 9), final_floor=10, max_prob=0.5,
            )
    buf.compute_gae(np.zeros((2,), dtype=np.float32), gamma=1.0, gae_lambda=0.99)
    chunk = pack_buffer_to_chunk(buf, actor_id=0, weight_version=1, episodes=[])
    merged = PackedRolloutBatch([chunk])

    # 1. Zero-copy packed GpuSampleBlock matches standard GpuSampleBlock bit-for-bit.
    feats, masks, *_ = merged.flatten()
    gb_ref = GpuSampleBlock.try_build(feats, masks, device=dev, token_counts=merged.lengths)
    gb_packed = GpuSampleBlock.try_build_from_packed(
        merged.flat_feat, merged.flat_meta, merged.ptrs, merged.action_masks, merged.lengths, device=dev
    )
    assert gb_ref is not None and gb_packed is not None
    idx_t = torch.tensor([0, 5, 11, 19], dtype=torch.int64, device=dev)
    g1 = gb_ref.gather(idx_t, int(merged.lengths.max()))
    g2 = gb_packed.gather(idx_t, int(merged.lengths.max()))
    for k in g1:
        assert torch.equal(g1[k], g2[k])

    # 2. BucketedTrainStepGraph matches eager ppo_update numerically on losses, KL, and updated weights.
    torch.manual_seed(123)
    m_cfg = ModelConfig(
        d_model=32, n_layers=1, n_heads=2, ffn_dim=64, pointer_dim=16,
        dropout=0.0, value_bins=51, value_min=-0.5, value_max=2.5, value_symlog=False,
    )
    m_eager = EntityTokenTransformer(m_cfg).to(dev)
    m_graph = copy.deepcopy(m_eager).to(dev)
    opt_eager = torch.optim.AdamW(m_eager.parameters(), lr=1e-4, weight_decay=0.0)
    opt_graph = torch.optim.AdamW(m_graph.parameters(), lr=1e-4, weight_decay=0.0)
    cfg = PPOConfig(
        rollout_steps=10, ppo_epochs=1, minibatch_size=20, micro_batch_size=10,
        use_bf16=False, confident_keep_prob=1.0,
        exploration_by_screen=((1, 0.01), (4, 0.02)),
        uniform_kl_by_screen=((1, 0.001), (4, 0.003)),
    )
    t_graph = BucketedTrainStepGraph(m_graph, cfg, device=dev)

    np.random.seed(999)
    res_eager = ppo_update(m_eager, opt_eager, merged, cfg, device=dev)  # type: ignore[arg-type]
    np.random.seed(999)
    res_graph = ppo_update(m_graph, opt_graph, merged, cfg, device=dev, train_graph=t_graph)  # type: ignore[arg-type]

    assert res_graph.policy_loss == pytest.approx(res_eager.policy_loss, abs=1e-4)
    assert res_graph.value_loss == pytest.approx(res_eager.value_loss, abs=1e-4)
    assert res_graph.aux_loss == pytest.approx(res_eager.aux_loss, abs=1e-4)
    assert res_graph.uniform_kl_loss == pytest.approx(res_eager.uniform_kl_loss, abs=1e-4)
    assert res_graph.approx_kl == pytest.approx(res_eager.approx_kl, abs=1e-4)
    assert res_graph.grad_norm == pytest.approx(res_eager.grad_norm, abs=1e-3)
    for (k, pe), (_, pg) in zip(m_eager.state_dict().items(), m_graph.state_dict().items()):
        assert torch.allclose(pe.float(), pg.float(), atol=1e-4), f"parameter mismatch on {k}"

    # 3. BucketedInferenceGraph supports banned_card_ids & plan_id conditioning with numerical parity vs eager.
    from sts2_rl.ppo import BucketedInferenceGraph
    from sts2_rl.ppo.batching import collate_feature_batches

    m_inf = EntityTokenTransformer(m_cfg).to(dev).eval()
    with torch.no_grad():
        m_inf.ban_proj.weight.normal_(0.0, 0.1)
        if m_inf.plan_emb is not None:
            m_inf.plan_emb.weight.normal_(0.0, 0.1)
    inf_graph = BucketedInferenceGraph(m_inf, device=dev, use_bf16=False)
    inp = collate_feature_batches([feat, feat], [mask, mask], device=dev)
    am = inp.pop("action_mask")
    ban_t = torch.zeros((2, 48), dtype=torch.long, device=dev)
    ban_t[0, :3] = torch.tensor([10, 20, 30], device=dev)
    plan_t = torch.tensor([0, 2], dtype=torch.long, device=dev)
    with torch.inference_mode():
        ref_pv = m_inf(**inp, action_mask=am, banned_card_ids=ban_t, plan_id=plan_t, trim_padding=False)
        g_logits, g_val = inf_graph.forward(inp, am, banned_card_ids=ban_t, plan_id=plan_t)
    assert torch.allclose(ref_pv.logits[am], g_logits[am], atol=1e-4)
    assert torch.allclose(ref_pv.value, g_val, atol=1e-4)


def test_adv_norm_excludes_single_action_and_dropped_confident_rows() -> None:
    obs = create_visible_base()
    feat = extract_features(obs)
    multi_mask = build_action_mask(obs)
    single_mask = tuple(i == 0 for i in range(len(multi_mask)))

    device = torch.device("cpu")
    model = EntityTokenTransformer(
        ModelConfig(d_model=32, n_layers=1, n_heads=2, ffn_dim=64, pointer_dim=16, dropout=0.0)
    ).to(device).eval()

    # Exact on-policy log_probs so ratio == 1.0 on the single minibatch: pg_loss == -E[mb_adv | kept & has_choice].
    acts_m, lps_m, vals_m = select_actions(model, [feat], [multi_mask], device=device, use_bf16=False)
    acts_s, lps_s, vals_s = select_actions(model, [feat], [single_mask], device=device, use_bf16=False)

    buf = RolloutBuffer(rollout_steps=8, num_workers=1)
    for t in range(8):
        if t < 4:
            # Forced single-action states with massive positive reward/advantage (must NOT bias choice adv mean).
            buf.add([feat], [single_mask], acts_s, lps_s, vals_s, [10.0], [True], [False], max_probs=[0.99])
        else:
            # Uncertain multi-action states with small varied rewards.
            buf.add([feat], [multi_mask], acts_m, lps_m, vals_m, [0.1 * (t - 4)], [True], [False], max_probs=[0.40])
    buf.compute_gae(np.zeros((1,), dtype=np.float32), gamma=1.0, gae_lambda=0.99)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    cfg = PPOConfig(
        rollout_steps=8, ppo_epochs=1, minibatch_size=8, use_bf16=False,
        confident_threshold=0.90, confident_keep_prob=0.01,
    )
    res = ppo_update(model, opt, buf, cfg, device=device)
    assert abs(res.policy_loss) < 1e-4, f"expected zero-centered pg_loss at ratio=1, got {res.policy_loss}"


def test_spirenet_teacher_projection_and_phase0_phase1_distillation() -> None:
    from sts2_rl.ppo.rollout import EpisodeGatedRolloutBuffer
    from sts2_rl.spirenet_teacher import SpireNetTeacher, SpireNetTeacherConfig, project_spire_probs_to_539

    # 1. project_spire_probs_to_539 projects legal logits accurately and re-normalizes over legal sts2_rl actions.
    mask = np.zeros((539,), dtype=np.bool_)
    mask[0] = True
    mask[5] = True
    mask[475] = True
    logits = np.array([0.0, 2.0, 1.0, 99.0], dtype=np.float32)  # choice 3 is unmapped
    amap = ((0, 0), (5, 1), (475, 2))
    p539 = project_spire_probs_to_539(logits, 3, amap, mask)
    assert p539.sum() == pytest.approx(1.0, abs=1e-5)
    assert p539[5] > p539[475] > p539[0] > 0.0
    assert float(p539[~mask].sum()) == 0.0

    # 2. Phase 0 & Phase 1 distillation via EpisodeGatedRolloutBuffer + ppo_update reduces KL & value loss cleanly.
    obs = create_visible_base()
    feat = extract_features(obs)
    obs_mask = build_action_mask(obs)
    legal_ids = [i for i, ok in enumerate(obs_mask) if ok]
    assert len(legal_ids) >= 2
    target_p = np.zeros((539,), dtype=np.float32)
    target_p[legal_ids[0]] = 0.85
    target_p[legal_ids[1]] = 0.15

    # Lightweight stub teacher using real SpireNetTeacher.distillation_loss_from_targets (no external .pt needed).
    stub_teacher = SpireNetTeacher.__new__(SpireNetTeacher)
    stub_teacher.config = SpireNetTeacherConfig(
        checkpoint_path=Path("dummy.pt"), phase=0, pi_coef=1.0, v_coef=0.5, fade_updates=100, strategic_smooth=0.0
    )

    device = torch.device("cpu")
    model = EntityTokenTransformer(
        ModelConfig(
            d_model=32, n_layers=1, n_heads=2, ffn_dim=64, pointer_dim=16, dropout=0.0,
            value_bins=51, value_min=-0.5, value_max=2.5, value_symlog=False,
        )
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    ppo_cfg = PPOConfig(rollout_steps=6, ppo_epochs=1, minibatch_size=6, use_bf16=False, target_kl=0.03, kl_lr_target=0.01)

    def _make_buf() -> EpisodeGatedRolloutBuffer:
        buf = EpisodeGatedRolloutBuffer(num_workers=1, segment_len=16, max_pending_steps=64)
        for t in range(6):
            buf.add_step(
                0, feature=feat, action_mask=obs_mask, action=legal_ids[0], log_prob=-0.16, value=0.65,
                reward=0.01, terminated=(t == 5), truncated=False, floor=1 + t, in_combat=True,
                final_floor=6, max_prob=0.85,
                teacher_probs=target_p, teacher_value=0.75, teacher_valid=True,
            )
        buf.compute_gae(np.zeros((1,), dtype=np.float32), gamma=1.0, gae_lambda=0.99, max_batch_steps=None)
        return buf

    # Phase 0: pure teacher distillation drives KL(teacher || student) down.
    m0 = ppo_update(model, opt, _make_buf(), ppo_cfg, device=device, spirenet_teacher=stub_teacher, kickstart_scale=1.0, kickstart_phase=0)
    for _ in range(4):
        m_last = ppo_update(model, opt, _make_buf(), ppo_cfg, device=device, spirenet_teacher=stub_teacher, kickstart_scale=1.0, kickstart_phase=0)
    assert m_last.kickstart_pi_kl < m0.kickstart_pi_kl
    assert m_last.kickstart_v_loss < m0.kickstart_v_loss

    # Phase 1: joint PPO + fading SpireNet teacher distillation runs cleanly.
    m_p1 = ppo_update(model, opt, _make_buf(), ppo_cfg, device=device, spirenet_teacher=stub_teacher, kickstart_scale=0.5, kickstart_phase=1)
    assert np.isfinite(m_p1.total_loss) and m_p1.kickstart_pi_kl >= 0.0









