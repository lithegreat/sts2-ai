"""Focused unit tests for SpireNet co-op configuration, curriculum, and shared constants."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from sts2_rl.seeds import DOMAIN_BIT, SeedDomain, domain_of
from sts2_rl.spirenet_common import (
    ALL_15_DISTINCT_2P,
    ALL_15_DISTINCT_4P,
    ALL_20_DISTINCT_3P,
    ALL_21_RANDOM_2P,
    ALL_21_RANDOM_4P,
    ALL_ROLES,
    EVAL_SEED_BASE,
)
from sts2_rl.coop_gate import select_coop_models
from sts2_rl.spirenet_coop_autopilot import assess_training_health, compute_curriculum_stage_and_sampling
from sts2_rl.spirenet_coop_finetune import (
    COOP_2P_4P_ALL6_LINEUPS,
    PROFILES,
    V22_RESET_FLAGS,
    V22_SHARED_MODULES,
    build_coop_config,
    prepare_seed_checkpoint_and_config,
    resolve_default_init_checkpoint,
)
from sts2_rl.steam_presence import format_training_presence


def test_shared_lineups_and_eval_seed_domain() -> None:
    assert len(ALL_ROLES) == 6
    assert len(ALL_15_DISTINCT_2P) == 15
    assert len(ALL_21_RANDOM_2P) == 21
    assert len(ALL_20_DISTINCT_3P) == 20
    assert len(ALL_15_DISTINCT_4P) == 15
    assert len(ALL_21_RANDOM_4P) == 21
    assert EVAL_SEED_BASE == DOMAIN_BIT
    assert domain_of(EVAL_SEED_BASE) is SeedDomain.EVALUATION
    assert sum(w for _, w in COOP_2P_4P_ALL6_LINEUPS) == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("profile_name", tuple(PROFILES.keys()))
def test_build_coop_config_profiles_valid(profile_name: str, tmp_path: Path) -> None:
    cfg = build_coop_config(
        run_name="test_coop",
        run_root=tmp_path,
        ascension=10,
        profile_name=profile_name,
        lr=2.6e-5,
        max_updates=100,
        duration_s=None,
        use_fool_mech=True,
        plan_slots=1,
        structured_obs=True,
        public_inputs_v2=True,
        reset_flags=15131,
        seed=42,
    )
    assert cfg["model"]["seat_symmetry"] is True
    assert cfg["tokenizer"]["coop_features"] is True
    assert cfg["ppo"]["minibatch"] % cfg["ppo"]["micro_batch"] == 0
    assert cfg["actor"]["reset_flags"] == 15131


@pytest.mark.parametrize("party_mode", ("mixed", "2p", "4p"))
def test_curriculum_sampling_weights_normalized(party_mode: str) -> None:
    sample_eps = [
        {"ascension": 10, "lineup": "DEFECT+IRONCLAD", "result": "loss", "floor": 34},
        {"ascension": 10, "lineup": "IRONCLAD+SILENT", "result": "win", "floor": 48},
        {"ascension": 10, "lineup": "DEFECT+IRONCLAD+REGENT+SILENT", "result": "win", "floor": 48},
    ] * 10
    stage, sampling, stats = compute_curriculum_stage_and_sampling(
        sample_eps,
        current_stage="hard_lineup_mining_100pct",
        best_eval_wr=0.50,
        party_mode=party_mode,
    )
    assert isinstance(stage, str) and stage
    assert isinstance(stats, dict)
    assert sum(w for _, w in sampling["lineups"]) == pytest.approx(1.0, abs=1e-3)
    assert sum(w for _, w in sampling["ascensions"]) == pytest.approx(1.0, abs=1e-3)
    if party_mode == "2p":
        assert all(len(lu.split("+")) == 2 for lu, _ in sampling["lineups"])


def test_health_window_ignores_replays_and_forks() -> None:
    def ep(source: str, result: str, floor: int) -> dict[str, object]:
        return {"ep_source": source, "ascension": 10, "lineup": "IRONCLAD+SILENT", "result": result, "floor": floor}

    episodes = [ep("normal", "loss", 10)] * 20 + [ep("normal", "win", 48)] * 60 + [ep("hard_fork", "loss", 40)] * 200
    health = assess_training_health(
        episodes,
        [{"approx_kl": 0.005}] * 5,
        {},
        latest_updates=100,
        uptime_s=600.0,
        healthy_exists=True,
    )
    assert health is not None
    assert health["roll_wr"] == pytest.approx(0.75)
    assert health["die_act1"] == pytest.approx(0.25)
    assert health["snapshot"] is False  # forks would have diluted Act-1 deaths below the bar


def test_stale_healthy_snapshot_is_refreshed_below_peak() -> None:
    episodes = [
        {"ascension": 10, "lineup": "IRONCLAD+SILENT", "result": "win" if i % 5 == 0 else "loss", "floor": 39}
        for i in range(80)
    ]
    state = {"best_healthy_wr": 0.34, "best_healthy_floor": 40.0, "last_healthy_save_u": 1000}
    kwargs = {"uptime_s": 600.0, "healthy_exists": True}
    learners = [{"approx_kl": 0.005}] * 5
    fresh = assess_training_health(episodes, learners, state, latest_updates=1100, **kwargs)
    stale = assess_training_health(episodes, learners, state, latest_updates=1240, **kwargs)
    assert fresh is not None and fresh["snapshot"] is False
    assert stale is not None and stale["snapshot"] is True and stale["stale_refresh"] is True


def test_coop_gate_ranks_checkpoints_by_their_own_eval(tmp_path: Path) -> None:
    def make_run(run: str, name: str, records: list[dict[str, object]]) -> None:
        run_dir = tmp_path / run
        (run_dir / "ckpt").mkdir(parents=True)
        (run_dir / "ckpt" / name).write_bytes(b"")
        (run_dir / "autopilot_eval.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))

    def record(updates: int, wr: float, games: int = 24, **extra: object) -> dict[str, object]:
        return {"updates": updates, "win_rate": wr, "wins": round(wr * games), "games": games, "mean_floor": 40.0, **extra}

    # A higher score from a different update must not be credited to the saved checkpoint,
    # and a short panel's higher point estimate must not outrank a long one.
    make_run("spirenet_coop_2p_v22_a10_all6", "best_coop_2p_a10.pt", [record(7, 0.32, games=600), record(9, 0.9)])
    make_run("spirenet_coop_2p_a10_all6", "best_coop_2p_a10.pt", [record(7, 0.375)])
    updates = lambda _ckpt: 7

    picked = select_coop_models(tmp_path, updates)
    assert picked["coop"] is None
    assert picked["coop_2p"]["win_rate"] == pytest.approx(0.32)

    make_run("spirenet_coop_a10_all6", "best_coop_4p_a10.pt", [record(7, 0.6, by_party={"2p": {"win_rate": 0.5}})])
    picked = select_coop_models(tmp_path, updates)
    assert picked["coop"]["win_rate"] == pytest.approx(0.6)
    assert picked["coop_2p"] is None  # the universal model is already better at 2P


def test_2p_curriculum_ramps_a5_a10_before_graduating() -> None:
    low_wr_eps = [
        {"ascension": 10, "lineup": "DEFECT+REGENT", "result": "loss", "floor": 34},
        {"ascension": 10, "lineup": "IRONCLAD+SILENT", "result": "loss", "floor": 39},
    ] * 15
    stage_ramp, samp_ramp, _ = compute_curriculum_stage_and_sampling(
        low_wr_eps,
        current_stage="bootstrap_a0_a5_a10",
        best_eval_wr=0.125,
        party_mode="2p",
    )
    assert stage_ramp == "ramp_a5_a10_2p"
    assert dict(samp_ramp["ascensions"]) == {5: 0.4, 10: 0.6}

    stage_grad, samp_grad, _ = compute_curriculum_stage_and_sampling(
        low_wr_eps,
        current_stage="ramp_a5_a10_2p",
        best_eval_wr=0.38,
        party_mode="2p",
    )
    assert stage_grad == "hard_lineup_mining_100pct"
    assert dict(samp_grad["ascensions"]) == {10: 1.0}

    # Once A5 itself is mastered (>=72% over >=25 games), graduate directly to 100% A10
    mastered_a5_eps = [
        {"ascension": 5, "lineup": "DEFECT+REGENT", "result": "win", "floor": 46},
        {"ascension": 5, "lineup": "IRONCLAD+SILENT", "result": "win", "floor": 46},
    ] * 15 + low_wr_eps[:10]
    stage_a5m, samp_a5m, _ = compute_curriculum_stage_and_sampling(
        mastered_a5_eps,
        current_stage="ramp_a5_a10_2p",
        best_eval_wr=0.15,
        party_mode="2p",
    )
    assert stage_a5m == "hard_lineup_mining_100pct"
    assert dict(samp_a5m["ascensions"]) == {10: 1.0}

    # Once graduated to hard_lineup_mining_100pct, must never demote back to A5 when A5 episodes age out
    stage_stay, samp_stay, _ = compute_curriculum_stage_and_sampling(
        low_wr_eps,
        current_stage="hard_lineup_mining_100pct",
        best_eval_wr=0.0,
        party_mode="2p",
    )
    assert stage_stay == "hard_lineup_mining_100pct"
    assert dict(samp_stay["ascensions"]) == {10: 1.0}


def test_full_2p_profile_and_init_checkpoint_resolution(tmp_path: Path) -> None:
    explicit = tmp_path / "custom.pt"
    assert resolve_default_init_checkpoint("full_2p", explicit) == explicit
    cfg = build_coop_config(
        run_name="test_2p",
        run_root=tmp_path,
        ascension=10,
        profile_name="full_2p",
        lr=PROFILES["full_2p"]["default_lr"],
        max_updates=100,
        duration_s=None,
        use_fool_mech=True,
        plan_slots=1,
        structured_obs=True,
        public_inputs_v2=True,
        reset_flags=15131,
        seed=42,
    )
    assert cfg["ppo"]["shaping_fade_updates"] == 120
    assert cfg["ppo"]["lr"] == pytest.approx(1.5e-5)
    assert "potion_exploration" not in cfg["ppo"]
    assert cfg["actor"]["min_group"] == 28
    assert cfg["actor"]["max_wait_ms"] == pytest.approx(10.0)
    assert cfg["learner"]["iteration_samples"] == 16384
    assert cfg["ppo"]["minibatch"] == 4096
    assert cfg["hard_case"]["seed_min_floor"] == 28
    assert cfg["hard_case"]["seed_floor_priority"] is True
    assert cfg["rollout"]["max_pending_steps"] >= 4096
    assert cfg["ppo"]["ema_decay"] >= 0.98
    assert cfg["learner"]["micro_tokens"] <= 6144
    ent_kinds = dict(cfg["ppo"]["ent_coef_by_kind"])
    assert ent_kinds[1] >= 0.005 and ent_kinds[6] >= 0.006 and ent_kinds[8] >= 0.003


def test_2p_weak_lineup_a8_bridge_and_fork_polish_policy(tmp_path: Path) -> None:
    # Weak lineup (<10% raw A10 WR over >=12 games) gets targeted A8 bridge while best_eval_wr < 0.45
    eps = (
        [{"ascension": 10, "lineup": "NECROBINDER+SILENT", "result": "loss", "floor": 28}] * 14
        + [{"ascension": 10, "lineup": "NECROBINDER+SILENT", "result": "win", "floor": 48}]
        + [{"ascension": 10, "lineup": "IRONCLAD+REGENT", "result": "win", "floor": 48}] * 6
        + [{"ascension": 10, "lineup": "IRONCLAD+REGENT", "result": "loss", "floor": 40}] * 10
    )
    _, samp_bridge, _ = compute_curriculum_stage_and_sampling(
        eps, current_stage="hard_lineup_mining_100pct", best_eval_wr=0.33, party_mode="2p"
    )
    la = dict(samp_bridge["lineup_ascensions"])
    assert "NECROBINDER+SILENT" in la and dict(la["NECROBINDER+SILENT"]) == {8: 0.35, 10: 0.65}
    assert "IRONCLAD+REGENT" not in la

    # Once overall blind eval >= 0.45, bridge withdraws to pure 100% A10
    _, samp_pure, _ = compute_curriculum_stage_and_sampling(
        eps, current_stage="hard_lineup_mining_100pct", best_eval_wr=0.46, party_mode="2p"
    )
    assert samp_pure["lineup_ascensions"] == []

    # Fork polish policy passes through mixed midrun_fork targeting Act 2 late / Act 3 Bosses
    cfg_fork = build_coop_config(
        run_name="test_2p_fork",
        run_root=tmp_path,
        ascension=10,
        profile_name="full_2p",
        policy_preset="2p_a10_fork_polish",
        lr=1.6e-5,
        max_updates=100,
        duration_s=None,
        use_fool_mech=True,
        plan_slots=1,
        structured_obs=True,
        public_inputs_v2=True,
        reset_flags=V22_RESET_FLAGS,
        seed=42,
        v22_shared=True,
    )
    assert cfg_fork["model"]["coop_control_v1"] is True
    assert cfg_fork["model"]["coop_control_v2"] is True
    assert cfg_fork["hard_case"]["mode"] == "seed_replay"
    assert cfg_fork["hard_case"]["seed_min_floor"] == 34
    assert cfg_fork["hard_case"]["seed_floor_priority"] is True

    # Verify LossSeedPool floor filtering and Act-3-Boss priority weighting
    import sys
    import numpy as np
    from types import SimpleNamespace
    from sts2_rl.spirenet_common import SPIRENET_PY
    if str(SPIRENET_PY) not in sys.path:
        sys.path.insert(0, str(SPIRENET_PY))
    from spire.hard_case import HardCaseConfig, LossSeedPool

    hc_cfg = HardCaseConfig(mode="seed_replay", p_hard=0.16, seed_min_floor=28, seed_floor_priority=True, max_replays=100)
    pool = LossSeedPool(hc_cfg)
    assert pool.add(SimpleNamespace(seed="AAAAAAAAAAAA"), version=1, floor=12) is False  # filtered out
    assert pool.add(SimpleNamespace(seed="BBBBBBBBBBBB"), version=1, floor=28) is True
    assert pool.add(SimpleNamespace(seed="CCCCCCCCCCCC"), version=1, floor=46) is True
    rng = np.random.default_rng(7)
    draws = [pool.sample(rng, current_version=1).seed for _ in range(120)]
    assert draws.count("CCCCCCCCCCCC") > draws.count("BBBBBBBBBBBB") * 1.5

    # Verify WSL2/Linux profile enables Triton compile, stdio transport, and POSIX mixed midrun_fork
    cfg_wsl = build_coop_config(
        run_name="test_2p_wsl",
        run_root=tmp_path,
        ascension=10,
        profile_name="full_2p_wsl",
        lr=1.5e-5,
        max_updates=100,
        duration_s=None,
        use_fool_mech=True,
        plan_slots=1,
        structured_obs=True,
        public_inputs_v2=True,
        reset_flags=V22_RESET_FLAGS,
        seed=42,
        v22_shared=True,
    )
    assert cfg_wsl["actor"]["use_graphs"] is True
    assert cfg_wsl["learner"]["cuda_graphs"] is True
    assert cfg_wsl["actor"]["report_interval"] == pytest.approx(5.0)
    assert cfg_wsl["hosts"]["transport"] == "stdio"
    assert cfg_wsl["hosts"]["envs_per_actor"] == 64
    assert cfg_wsl["actor"]["max_batch"] == 64
    assert cfg_wsl["actor"]["min_group"] == 28
    assert cfg_wsl["learner"]["confident_unbiased_mode"] == "ipw_value"
    assert cfg_wsl["learner"]["confident_tau"] == pytest.approx(0.93)
    assert cfg_wsl["learner"]["confident_keep"] == pytest.approx(0.30)
    assert cfg_wsl["ppo"]["combat_temperature"] == pytest.approx(0.78)
    assert cfg_wsl["ppo"]["ema_decay"] == pytest.approx(0.992)
    assert cfg_wsl["ppo"]["kl_lr_target"] == pytest.approx(0.0052)
    assert cfg_wsl["hard_case"]["mode"] == "mixed"
    assert cfg_wsl["hard_case"]["p_fork"] == pytest.approx(0.85)
    assert cfg_wsl["hard_case"]["fork_floor_min"] == 31
    assert cfg_wsl["hard_case"]["fork_floor_max"] == 45
    assert cfg_wsl["hard_case"]["fork_bank_size"] == 6
    assert cfg_wsl["hard_case"]["max_pending_forks"] == 6
    assert cfg_wsl["hard_case"]["seed_min_floor"] == 31
    assert cfg_wsl["hard_case"]["seed_floor_priority"] is True


def test_graft_control_modules_preserves_adamw_and_step0_parity(tmp_path: Path) -> None:
    import sys
    import torch
    from sts2_rl.spirenet_common import HOST_VOCAB_DIR, SPIRENET_PY
    from sts2_rl.spirenet_coop_finetune import graft_control_modules_checkpoint

    if not all((HOST_VOCAB_DIR / name).exists() for name in ("vocab.json", "catalog.json")):
        pytest.skip("Requires host vocab")
    for mod in [m for m in list(sys.modules) if m == "spire" or m.startswith("spire.")]:
        del sys.modules[mod]
    sys.path.insert(0, str(SPIRENET_PY))

    from spire.learner import Learner, PPOConfig
    from spire.model import ModelConfig, SpireNet, model_config_dict
    from spire.tokenize import Tokenizer, TokenizerConfig
    from spire.vocab import Catalog, Vocab

    vocab = Vocab.load(HOST_VOCAB_DIR / "vocab.json")
    catalog = Catalog.load(HOST_VOCAB_DIR / "catalog.json", vocab)
    tc = TokenizerConfig(token_buckets=(64, 128), coop_features=True, forecast=False, calc=False, structured_obs=False, public_inputs_v2=False)
    tok = Tokenizer(vocab, tc, native=False)
    mc = ModelConfig(
        d_model=64, n_layers=1, n_heads=2, d_ff=128, d_id=32, d_cond=32, d_static=32,
        seat_symmetry=True, value_bins=51, value_vmin=-0.5, value_vmax=2.5, value_sigma=0.05,
        coop_control_v1=True,
    )
    net = SpireNet(tok.layout, mc, catalog)
    ppo_cfg = PPOConfig(lr=2.0e-5, v22_shared_lr_mult=1.5, coop_control_lr_mult=3.5)
    lrn = Learner(net, tok, ppo_cfg, device="cpu", fast=False, graphs=False)
    # Seed a synthetic AdamW state entry on a backbone param to verify 1-to-1 preservation
    first_p = lrn.opt.param_groups[0]["params"][0]
    lrn.opt.state[first_p] = {
        "step": torch.tensor(42.0),
        "exp_avg": torch.ones_like(first_p) * 0.123,
        "exp_avg_sq": torch.ones_like(first_p) * 0.456,
    }
    ck_path = tmp_path / "latest.pt"
    lrn.save(ck_path, extra={"model_config": model_config_dict(mc), "tokenizer": {"token_buckets": [64, 128], "coop_features": True, "forecast": False, "calc": False, "structured_obs": False, "public_inputs_v2": False}})

    res = graft_control_modules_checkpoint(
        ck_path,
        modules=("coop_control_v2", "necro_control_v1", "silent_control_v1"),
        run_dir=tmp_path,
        backup=True,
    )
    assert res["already_grafted"] is False
    assert set(res["added_modules"]) == {"coop_control_v2", "necro_control_v1", "silent_control_v1"}
    assert res["added_params"] > 0

    ck2 = torch.load(ck_path, map_location="cpu", weights_only=False)
    assert ck2["extra"]["model_config"]["coop_control_v2"] is True
    assert ck2["extra"]["model_config"]["necro_control_v1"] is True
    assert ck2["extra"]["model_config"]["silent_control_v1"] is True
    assert len(ck2["optimizer"]["state"]) >= 1
    assert any(float(st["step"]) == 42.0 for st in ck2["optimizer"]["state"].values())

    # Verify the grafted checkpoint loads cleanly into Learner with split coop_control + role_control groups
    mc2 = ModelConfig.from_dict(ck2["extra"]["model_config"])
    net2 = SpireNet(tok.layout, mc2, catalog)
    ppo2 = PPOConfig(lr=2.0e-5, v22_shared_lr_mult=1.5, coop_control_lr_mult=3.5, role_control_lr_mult=3.0)
    lrn2 = Learner(net2, tok, ppo2, device="cpu", fast=False, graphs=False)
    lrn2.load(ck_path, allow_config_change=True)
    assert any(g.get("coop_control") and g["lr_mult"] == pytest.approx(3.5) for g in lrn2.opt.param_groups)
    assert any(g.get("role_control") and g["lr_mult"] == pytest.approx(3.0) for g in lrn2.opt.param_groups)


def test_steam_presence_formats_coop_and_solo() -> None:
    act, detail, line = format_training_presence(
        ascension=10,
        update=500,
        mean_floor=39.4,
        max_floor=48,
        win_rate=0.667,
        coop_players=4,
    )
    assert act == "GLORY"
    assert "4人" in detail
    assert "46" in detail or "46" in line


def test_v22_graft_config_enables_all_shared_modules_and_reset_flags(tmp_path: Path) -> None:
    cfg = build_coop_config(
        run_name="test_2p_v22",
        run_root=tmp_path,
        ascension=10,
        profile_name="full_2p",
        lr=3.0e-5,
        max_updates=100,
        duration_s=None,
        use_fool_mech=True,
        plan_slots=1,
        structured_obs=True,
        public_inputs_v2=True,
        reset_flags=V22_RESET_FLAGS,
        seed=42,
        v22_shared=True,
    )
    assert cfg["actor"]["reset_flags"] == 134216475
    assert cfg["tokenizer"]["calc5_inputs"] is True
    assert cfg["tokenizer"]["calc6_inputs"] is True
    for mod in V22_SHARED_MODULES:
        assert cfg["model"][mod] is True, f"missing v2.2 shared module {mod}"


def test_v22_graft_prepare_and_export_snm(tmp_path: Path) -> None:
    src = Path(__file__).resolve().parents[2] / "artifacts/runs/spirenet_coop_2p_a10_all6/ckpt/best_coop_2p_a10.pt"
    if not src.exists():
        pytest.skip("best_coop_2p_a10.pt not present")
    from sts2_rl.export_spirenet import export_spirenet_checkpoint

    cfg_path, seed_ckpt = prepare_seed_checkpoint_and_config(
        init_checkpoint=src,
        run_name="smoke_v22_graft",
        run_root=tmp_path,
        ascension=10,
        profile_name="full_2p",
        lr=3.0e-5,
        max_updates=10,
        duration_s=None,
        seed=42,
        v22_graft=True,
    )
    assert cfg_path.exists() and seed_ckpt.exists()
    snm = tmp_path / "COOP_2P_v22.snm"
    export_spirenet_checkpoint(seed_ckpt, snm, dtype="fp16", character="COOP_2P")
    assert snm.exists() and snm.stat().st_size > 35 * 1024 * 1024
