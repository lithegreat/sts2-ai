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
from sts2_rl.spirenet_coop_finetune import COOP_2P_4P_ALL6_LINEUPS, PROFILES, build_coop_config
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
