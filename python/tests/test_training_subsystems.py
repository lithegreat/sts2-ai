"""Efficiency, CUDA Graph, choice-uniform/MoE, taste, removal, dashboard, and exit tests."""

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


def test_ema_warmup_character_random_ban_and_free_skip_claim_fix() -> None:
    from sts2_rl.reward import EpisodeTracker, RewardConfig
    from sts2_rl.vec_env.conditioning import SlotConditioningManager

    # 1. EMA step warm-up matches SpireNet min(decay, (1+t)/(10+t)).
    tiny = EntityTokenTransformer(ModelConfig(d_model=32, n_layers=1, n_heads=2, ffn_dim=64, pointer_dim=16, dropout=0.0))
    ema = ExponentialMovingAverage(tiny, decay=0.998)
    assert ema.effective_decay == pytest.approx(0.1)
    with torch.no_grad():
        tiny.value_head.bias.fill_(1.0)
        ema.shadow.value_head.bias.fill_(0.0)
    ema.update(tiny)
    assert ema.updates == 1
    assert float(ema.shadow.value_head.bias.mean().item()) == pytest.approx(0.9, abs=1e-5)

    # 2. Dual-parameter character-pool random ban leaves ~80% episodes free and fits within 48 slots without truncation.
    cfg = VecEnvConfig(
        num_workers=1,
        seed_domain=SeedDomain.TRAINING,
        characters=("IRONCLAD",),
        card_ban_prob=0.30,
        card_ban_episode_prob=0.20,
    )
    mgr = SlotConditioningManager(cfg)
    ban_counts = []
    for seed in range(100):
        mgr.sample_slot(0, seed, character="IRONCLAD")
        ban_counts.append(len(mgr.slot_banned_cards[0]))
    ban_eps = [c for c in ban_counts if c > 0]
    free_eps = [c for c in ban_counts if c == 0]
    assert 5 <= len(ban_eps) <= 40 and len(free_eps) >= 60
    assert all(15 <= c <= 40 for c in ban_eps), f"expected ~25 Ironclad draftable cards banned, got {ban_eps[:5]}"

    # 3. Claiming the final free gold/relic on REWARD and auto-proceeding to MAP must NOT count as free_skip.
    tr_rew = _make_transition(screen_kind=ScreenKind.REWARD, in_combat=False, total_floor=5, gold=50)
    tr_rew = replace(tr_rew, telemetry_present=True, relic_count=1, has_unclaimed_free_reward=True)
    tr_claimed = _make_transition(screen_kind=ScreenKind.MAP, in_combat=False, total_floor=5, gold=75)
    tr_claimed = replace(tr_claimed, telemetry_present=True, relic_count=1, has_unclaimed_free_reward=False)
    tracker = EpisodeTracker(0, RewardConfig())
    tracker.reset(tr_rew, seed=1, character="IRONCLAD", ascension=0)
    res_claim = tracker.step(tr_claimed)
    assert tracker._free_rewards_skipped == 0
    assert res_claim.reward >= 0.0






