"""Focused unit tests for SpireNet co-op configuration, curriculum, and shared constants."""
from __future__ import annotations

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
from sts2_rl.spirenet_coop_autopilot import compute_curriculum_stage_and_sampling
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
    assert cfg["ppo"]["lr"] == pytest.approx(3.0e-5)
    ent_kinds = dict(cfg["ppo"]["ent_coef_by_kind"])
    assert ent_kinds[1] >= 0.005 and ent_kinds[6] >= 0.004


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
    src = Path(r"D:\ss_ai\artifacts\runs\spirenet_coop_2p_a10_all6\ckpt\best_coop_2p_a10.pt")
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
