"""Focused unit tests for SpireNet co-op configuration, curriculum, and shared constants."""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import time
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
    SPIRENET_PY,
)
from sts2_rl.eval_coop_vs_specialists import paired_summary
from sts2_export.model_release import load_release
from sts2_rl.coop_gate import publish_release, select_coop_models
from sts2_rl.spirenet_coop_autopilot import (
    _linux_alive,
    _terminate_run_processes,
    assess_training_health,
    compute_curriculum_stage_and_sampling,
    eval_is_due,
    prune_checkpoints,
)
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
from sts2_rl import train_ab
from sts2_rl.train_ab import variant_config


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


def test_mixed_mining_empirical_bayes_prevents_low_count_4p_weight_spikes() -> None:
    # 4P has ~96% WR; a lineup with 0-2 games must shrink toward the 4P pool mean rather than a 30% fallback.
    eps = (
        [{"ascension": 10, "lineup": "DEFECT+IRONCLAD+REGENT+SILENT", "result": "win", "floor": 46}] * 40
        + [{"ascension": 10, "lineup": "FOOL+IRONCLAD+NECROBINDER+SILENT", "result": "win", "floor": 46}] * 1
        + [{"ascension": 10, "lineup": "FOOL+FOOL", "result": "loss", "floor": 36}] * 20
        + [{"ascension": 10, "lineup": "IRONCLAD+REGENT", "result": "win", "floor": 46}] * 20
        + [{"ascension": 10, "lineup": "DEFECT+IRONCLAD+SILENT", "result": "win", "floor": 46}] * 20
    )
    _, samp, _ = compute_curriculum_stage_and_sampling(
        eps,
        current_stage="hard_lineup_mining_100pct",
        best_eval_wr=0.80,
        party_mode="mixed",
        focus_2p=True,
        solo_anchor_share=0.15,
    )
    w_map = dict(samp["lineups"])
    # Both 100%-winning 4P squads (n=40 vs n=1) must receive near-equal weights (ratio < 1.3x, not 4x!).
    ratio = w_map["FOOL+IRONCLAD+NECROBINDER+SILENT"] / w_map["DEFECT+IRONCLAD+REGENT+SILENT"]
    assert 0.8 <= ratio <= 1.3
    # 3P duplicate squads are included (~12% of 3P budget) and remain normalized with all distinct squads.
    from sts2_rl.spirenet_common import DUPLICATE_3P
    assert all(lu in w_map and w_map[lu] > 0 for lu in DUPLICATE_3P)


def test_paired_eval_mcnemar_and_seat_kl_event_smoothing() -> None:
    import sys
    import torch
    from sts2_rl.spirenet_coop_autopilot import compute_paired_eval_comparison

    ref = [
        {"seed": f"S{i}", "lineup": "FOOL+SILENT" if i < 10 else "DEFECT+IRONCLAD+REGENT", "result": "loss" if i < 8 else "win"}
        for i in range(15)
    ]
    # Candidate flips 8 losses -> wins and 0 wins -> losses => significant exact McNemar p = 2 * 0.5^8 = 0.0078
    cur = [
        {"seed": f"S{i}", "lineup": "FOOL+SILENT" if i < 10 else "DEFECT+IRONCLAD+REGENT", "result": "win"}
        for i in range(15)
    ]
    cmp = compute_paired_eval_comparison(cur, ref)
    assert cmp is not None
    assert cmp["paired"] == 15 and cmp["gained"] == 8 and cmp["lost"] == 0 and cmp["net"] == 8
    assert cmp["p_value"] == pytest.approx(0.0078, abs=1e-4)
    assert cmp["by_party"]["2p"]["gained"] == 8 and cmp["by_party"]["3p"]["paired"] == 5

    if str(SPIRENET_PY) not in sys.path:
        sys.path.insert(0, str(SPIRENET_PY))
    from spire.seat_specialists import seat_kl

    s_log = torch.tensor([[0.0, 0.0, 0.0]])
    t_log = torch.tensor([[10.0, 0.0, 0.0]])
    seat = torch.tensor([[0, 0, 0]])
    verb = torch.tensor([[1, 1, 1]])
    who = torch.tensor([0])
    kl_sharp, v1, _ = seat_kl(s_log, t_log, seat, verb, who)
    kl_smooth, v2, _ = seat_kl(s_log, t_log, seat, verb, who, smooth=torch.tensor([0.05]))
    assert bool(v1.item()) and bool(v2.item())
    # Label smoothing softens peaked teacher distribution toward uniform, strictly reducing KL against uniform student
    assert float(kl_smooth.item()) < float(kl_sharp.item())


def test_read_jsonl_reverse_tail_handles_large_files_without_full_read(tmp_path: Path) -> None:
    from sts2_rl.spirenet_coop_autopilot import _read_jsonl

    p = tmp_path / "big.jsonl"
    # > 600 KB so reverse seek must read multiple 256 KB chunks and discard truncated leading partial lines.
    pad = "x" * 1024
    with p.open("w", encoding="utf-8") as fh:
        for i in range(600):
            fh.write(json.dumps({"i": i, "pad": pad}) + "\n")
    tail = _read_jsonl(p, max_tail=5)
    assert [r["i"] for r in tail] == [595, 596, 597, 598, 599]
    all_rows = _read_jsonl(p)
    assert len(all_rows) == 600 and all_rows[0]["i"] == 0 and all_rows[-1]["i"] == 599
    assert _read_jsonl(p, max_tail=0) == []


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

    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "u.pt").write_bytes(b"pinned")
    manifest = tmp_path / "universal.json"
    pinned = {
        "file": "u.pt", "url": "https://example.invalid/u.pt", "sha256": hashlib.sha256(b"pinned").hexdigest(),
        "eval": record(1, 0.8, games=80),
    }
    manifest.write_text(json.dumps(pinned))
    picked = select_coop_models(tmp_path, updates, weights, manifest)
    assert picked["coop"]["checkpoint"] == str(weights / "u.pt")
    assert "outcome_head" not in picked["coop"]

    (tmp_path / "head.pt").write_bytes(b"head")
    pinned["outcome_head"] = {"file": "head.pt", "sha256": hashlib.sha256(b"head").hexdigest()}
    manifest.write_text(json.dumps(pinned))
    assert select_coop_models(tmp_path, updates, weights, manifest)["coop"]["outcome_head"] == str(tmp_path / "head.pt")

    (tmp_path / "head.pt").write_bytes(b"altered")
    with pytest.raises(ValueError, match="sha256"):
        select_coop_models(tmp_path, updates, weights, manifest)
    (tmp_path / "head.pt").write_bytes(b"head")

    (weights / "u.pt").write_bytes(b"altered")
    with pytest.raises(ValueError, match="sha256"):
        select_coop_models(tmp_path, updates, weights, manifest)


def test_release_manifest_hands_the_selected_models_to_packaging(tmp_path: Path) -> None:
    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "u.pt").write_bytes(b"pinned")
    pin = tmp_path / "universal.json"
    pinned = {
        "file": "u.pt", "sha256": hashlib.sha256(b"pinned").hexdigest(),
        "eval": {"updates": 1, "games": 80, "wins": 40, "win_rate": 0.5, "mean_floor": 40.0},
    }
    pin.write_text(json.dumps(pinned))
    run_root = tmp_path / "artifacts" / "runs"
    release_path = tmp_path / "artifacts" / "coop_release.json"

    fallback = load_release(release_path, weights, pin)
    assert fallback["coop"]["checkpoint"] == str(weights / "u.pt")
    assert "no training release manifest" in fallback["notes"][0]

    run_dir = run_root / "spirenet_coop_a10_all6"
    (run_dir / "ckpt").mkdir(parents=True)
    best = run_dir / "ckpt" / "best_coop_4p_a10.pt"
    best.write_bytes(b"trained")
    record = {"updates": 7, "games": 80, "wins": 72, "win_rate": 0.9, "mean_floor": 45.0}
    (run_dir / "autopilot_eval.jsonl").write_text(json.dumps(record) + "\n")
    publish_release(run_root, weights, read_updates=lambda _ckpt: 7, manifest=pin)
    released = load_release(release_path, weights, pin)
    assert released["coop"]["checkpoint"] == str(best)
    assert released["coop"]["sha256"] == hashlib.sha256(b"trained").hexdigest()

    best.write_bytes(b"overwritten by a later best")
    with pytest.raises(ValueError, match="has changed"):
        load_release(release_path, weights, pin)

    best.write_bytes(b"trained")
    pin.write_text(json.dumps({**pinned, "sha256": "0" * 64}))
    with pytest.raises(ValueError, match="another universal.json"):
        load_release(release_path, weights, pin)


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
    assert cfg_wsl["hosts"]["transport"] == ("pipe" if sys.platform == "linux" else "stdio")
    assert cfg_wsl["hosts"]["envs_per_actor"] == 76
    assert cfg_wsl["hosts"]["start_timeout"] == pytest.approx(360.0)
    assert cfg_wsl["actor"]["max_batch"] == 64
    assert cfg_wsl["actor"]["min_group"] == 28
    assert cfg_wsl["learner"]["confident_unbiased_mode"] == "state_only"
    assert cfg_wsl["learner"]["confident_tau"] == pytest.approx(0.93)
    assert cfg_wsl["learner"]["confident_keep"] == pytest.approx(0.45)
    assert cfg_wsl["learner"]["acting_weights"] == "online"
    assert cfg_wsl["ppo"]["ent_coef_seat_scaled"] is True
    assert cfg_wsl["ppo"]["combat_temperature"] == pytest.approx(0.75)
    assert cfg_wsl["ppo"]["ema_decay"] == pytest.approx(0.992)
    assert cfg_wsl["ppo"]["kl_lr_target"] == pytest.approx(0.0052)
    assert cfg_wsl["hard_case"]["mode"] == "mixed"
    assert cfg_wsl["hard_case"]["p_hard"] == pytest.approx(0.25)
    assert cfg_wsl["hard_case"]["p_fork"] == pytest.approx(0.85)
    assert cfg_wsl["hard_case"]["fork_floor_min"] == 24
    assert cfg_wsl["hard_case"]["fork_floor_max"] == 40
    assert cfg_wsl["hard_case"]["fork_bank_size"] == 6
    assert cfg_wsl["hard_case"]["max_pending_forks"] == 6
    assert cfg_wsl["hard_case"]["rare_fork_prob"] == pytest.approx(0.05)
    assert cfg_wsl["hard_case"]["rare_fork_top_frac"] == pytest.approx(0.20)
    assert cfg_wsl["hard_case"]["rloo_alpha"] == pytest.approx(0.5)
    assert cfg_wsl["hard_case"]["seed_min_floor"] == 28
    assert cfg_wsl["hard_case"]["seed_floor_priority"] is True
    assert cfg_wsl["hosts"]["real_config"].endswith("linux_search_lowmem_1c.toml")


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
        modules=("coop_control_v2", "fool_mech", "necro_control_v1", "silent_control_v1"),
        run_dir=tmp_path,
        backup=True,
    )
    assert res["already_grafted"] is False
    assert set(res["added_modules"]) == {"coop_control_v2", "fool_mech", "necro_control_v1", "silent_control_v1"}
    assert res["added_params"] > 0

    ck2 = torch.load(ck_path, map_location="cpu", weights_only=False)
    assert ck2["extra"]["model_config"]["coop_control_v2"] is True
    assert ck2["extra"]["model_config"]["fool_mech"] is True
    assert ck2["extra"]["model_config"]["necro_control_v1"] is True
    assert ck2["extra"]["model_config"]["silent_control_v1"] is True
    assert len(ck2["optimizer"]["state"]) >= 1
    assert any(float(st["step"]) == 42.0 for st in ck2["optimizer"]["state"].values())

    # Verify the grafted checkpoint loads cleanly into Learner with split coop_control + role_control + fool_mech groups
    mc2 = ModelConfig.from_dict(ck2["extra"]["model_config"])
    net2 = SpireNet(tok.layout, mc2, catalog)
    ppo2 = PPOConfig(lr=2.0e-5, v22_shared_lr_mult=1.5, coop_control_lr_mult=3.5, role_control_lr_mult=3.0, fool_mech_lr_mult=3.0)
    lrn2 = Learner(net2, tok, ppo2, device="cpu", fast=False, graphs=False)
    lrn2.load(ck_path, allow_config_change=True)
    assert any(g.get("coop_control") and g["lr_mult"] == pytest.approx(3.5) for g in lrn2.opt.param_groups)
    assert any(g.get("role_control") and g["lr_mult"] == pytest.approx(3.0) for g in lrn2.opt.param_groups)
    assert any(g.get("fool_mech") and g["lr_mult"] == pytest.approx(3.0) for g in lrn2.opt.param_groups)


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
    from sts2_export.export_spirenet import export_spirenet_checkpoint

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


def test_eval_time_trigger_needs_training_progress() -> None:
    state = {"last_eval_updates": 2185, "last_eval_time": 0.0}
    due = lambda updates, now: eval_is_due(  # noqa: E731
        state, latest_updates=updates, now=now, every_updates=240, interval_s=14400.0, min_updates=120
    )
    assert not due(2192, 14_401.0)  # downtime alone must not trigger an eval
    assert not due(2305, 14_399.0)
    assert due(2305, 14_401.0)
    assert due(2425, 1.0)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="POSIX signal path")
@pytest.mark.parametrize("obeys_sigint", [True, False])
def test_terminate_is_graceful_and_scoped_to_the_run(tmp_path: Path, obeys_sigint: bool) -> None:
    run_name = f"pytest_term_{os.getpid()}_{obeys_sigint}"
    saved, ready = tmp_path / "saved", tmp_path / "ready"
    on_sigint = f"open({str(saved)!r}, 'w').close(); sys.exit(0)" if obeys_sigint else "None"
    trainer_code = (
        "import signal, subprocess, sys, time\n"
        f"def h(*_):\n    {on_sigint}\n"
        "signal.signal(signal.SIGINT, h)\n"
        "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)', 'SpireHost'], start_new_session=True)\n"
        f"open({str(ready)!r}, 'w').write(str(c.pid))\n"
        "while True: time.sleep(0.05)\n"
    )
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "SpireHost"])
    trainer = subprocess.Popen([sys.executable, "-c", trainer_code, "-m", "spire.train", run_name])
    try:
        deadline = time.monotonic() + 20
        while not (ready.exists() and ready.read_text()) and time.monotonic() < deadline:
            time.sleep(0.05)
        child = int(ready.read_text())
        assert _terminate_run_processes(run_name, grace_s=5.0 if obeys_sigint else 0.5) is obeys_sigint
        assert saved.exists() is obeys_sigint
        assert trainer.wait(timeout=5) is not None
        assert not _linux_alive(child)
        assert other.poll() is None  # another run's hosts are untouched
    finally:
        for p in (trainer, other):
            p.kill()
            p.wait()


def test_paired_summary_uses_only_shared_games() -> None:
    def summary(results: dict[str, str]) -> dict[str, object]:
        return {"details": [{"seed": k, "lineup": "FOOL+SILENT", "result": v} for k, v in results.items()]}

    a = summary({"s1": "win", "s2": "win", "s3": "win", "s4": "loss", "only_a": "win"})
    b = summary({"s1": "win", "s2": "loss", "s3": "loss", "s4": "loss"})
    out = paired_summary(a, b)
    assert (out["games"], out["only_a_wins"], out["only_b_wins"]) == (4, 2, 0)
    assert out["win_rate_a"] == 0.75 and out["win_rate_b"] == 0.25
    assert out["p_value"] == 0.5


def test_seat_kl_teaches_only_the_choice_within_one_seat() -> None:
    torch = pytest.importorskip("torch")
    if str(SPIRENET_PY) not in sys.path:
        sys.path.insert(0, str(SPIRENET_PY))
    from spire.schema import Verb
    from spire.seat_specialists import seat_kl

    inf, play, undo = float("inf"), int(Verb.PLAY_CARD), int(Verb.UNDO_END_TURN)
    student = torch.tensor([[2.0, 0.0, 1.0, -inf, 0.5, 9.0]] * 3, requires_grad=True)
    seat = torch.tensor([[0, 0, 1, 1, 1, 1]] * 3)
    verb = torch.tensor([[play, play, play, play, play, undo]] * 3)
    teacher = torch.tensor([[0.0, 1.0, 100.0, 105.0, 101.0, 100.0]] * 3)
    kl, valid, agree = seat_kl(student, teacher, seat, verb, torch.tensor([0, 1, 2]))

    p, q = torch.tensor([0.0, 1.0]).softmax(0), torch.tensor([2.0, 0.0]).softmax(0)
    assert kl[0].item() == pytest.approx((p * (p / q).log()).sum().item(), rel=1e-5)
    assert valid.tolist() == [True, True, False] and kl[2].item() == 0.0
    assert not agree[0]
    kl.sum().backward()
    grad = student.grad
    assert grad is not None and torch.isfinite(grad).all()
    assert grad[0, 2:].abs().max() == 0.0  # seat 0's lesson leaves seat 1 alone
    assert grad[0, :2].sum().item() == pytest.approx(0.0, abs=1e-6)  # and never shifts weight between seats
    assert grad[1, 3] == 0.0 and grad[1, 5] == 0.0  # illegal and UNDO_END_TURN rows


def test_train_ab_variant_changes_only_the_listed_keys(tmp_path: Path) -> None:
    base = build_coop_config(
        run_name="base", run_root=tmp_path, ascension=10, profile_name="full_2p_wsl", lr=1.5e-5, max_updates=None,
        duration_s=None, use_fool_mech=True, plan_slots=1, structured_obs=True, public_inputs_v2=True,
        reset_flags=V22_RESET_FLAGS, seed=1, v22_shared=True,
    )
    plain = variant_config(base, run_root=tmp_path, name="a", duration_s=60, overrides=[])
    changed = variant_config(
        base, run_root=tmp_path, name="a", duration_s=60,
        overrides=["topology=processes", "ppo.shaping_end_scale=0.3", "learner.confident_unbiased_mode=state_only"],
    )
    assert (changed["topology"], changed["ppo"]["shaping_end_scale"]) == ("processes", 0.3)
    changed["topology"] = plain["topology"]
    changed["ppo"]["shaping_end_scale"] = plain["ppo"]["shaping_end_scale"]
    changed["learner"]["confident_unbiased_mode"] = plain["learner"]["confident_unbiased_mode"]
    assert changed == plain
    with pytest.raises(KeyError):
        variant_config(base, run_root=tmp_path, name="a", duration_s=60, overrides=["ppo.no_such_key=1"])


@pytest.mark.parametrize("confirm_wr", [0.48, 0.51])
def test_target_win_rate_needs_confirmation_on_fresh_seeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, confirm_wr: float
) -> None:
    from sts2_rl import spirenet_coop_autopilot as ap

    run_dir = tmp_path / "run"
    (run_dir / "ckpt").mkdir(parents=True)
    (run_dir / "ckpt" / "latest.pt").write_bytes(b"x")
    metrics = run_dir / "metrics.jsonl"
    metrics.write_text(json.dumps({"kind": "learner", "updates": 600, "samples_seen": 1}) + "\n", encoding="utf-8")
    os.utime(metrics, (0, 0))  # stale from an eval pause, but the trainer was only just launched
    (run_dir / "autopilot_state.json").write_text(json.dumps({
        "stage": "hard_lineup_mining_100pct", "profile": "full_2p_wsl", "best_eval_wr": 0.4, "best_eval_floor": 40.0,
        "last_eval_updates": 0, "last_eval_time": 0.0, "eval_panel": "fixed1:2p:600", "last_launch_time": time.time(),
    }), encoding="utf-8")
    offsets, stops = [], []

    def fake_eval(*, seed_offset: int, games: int, **_: object) -> dict[str, object]:
        offsets.append(seed_offset)
        wr = 0.52 if seed_offset == ap.EVAL_PANEL_SEED_OFFSET else confirm_wr
        return {"win_rate": wr, "wins": int(wr * games), "games": games, "mean_floor": 42.0, "elapsed_s": 1.0}

    monkeypatch.setattr(ap, "_run_blind_eval_subprocess", fake_eval)
    monkeypatch.setattr(ap, "_spire_train_pids", lambda *_: [1])
    monkeypatch.setattr(ap, "_terminate_run_processes", lambda *_: stops.append(1) or True)
    monkeypatch.setattr(ap, "_export_best_snm", lambda *_: None)
    monkeypatch.setattr(ap, "publish_release", lambda *_: {"coop": None, "coop_2p": None})
    monkeypatch.setattr(ap, "_ensure_tb_bridge", lambda *_: None)
    monkeypatch.setattr("sys.argv", [
        "autopilot", "--run-name", "run", "--run-root", str(tmp_path), "--profile", "full_2p_wsl", "--party-mode", "2p",
        "--eval-games", "600", "--no-auto-tune", "--target-win-rate", "0.5", "--once",
    ])
    assert ap.main() == 0
    assert offsets == [1, 2001]
    reached = confirm_wr >= 0.5
    assert (run_dir / "GOAL_ACHIEVED.json").exists() == reached
    assert len(stops) == int(reached)


@pytest.mark.parametrize("p2_wr,expect_goal", [(0.75, False), (0.81, True)])
def test_target_2p_win_rate_in_mixed_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, p2_wr: float, expect_goal: bool
) -> None:
    from sts2_rl import spirenet_coop_autopilot as ap

    run_dir = tmp_path / "run"
    (run_dir / "ckpt").mkdir(parents=True)
    (run_dir / "ckpt" / "latest.pt").write_bytes(b"x")
    (run_dir / "metrics.jsonl").write_text(json.dumps({"kind": "learner", "updates": 600, "samples_seen": 1}) + "\n", encoding="utf-8")
    (run_dir / "autopilot_state.json").write_text(json.dumps({
        "stage": "hard_lineup_mining_100pct", "profile": "full_universal_wsl", "best_eval_wr": 0.84, "best_eval_floor": 44.0,
        "last_eval_updates": 0, "last_eval_time": 0.0, "eval_panel": "fixed1:mixed:400", "last_launch_time": time.time(),
    }), encoding="utf-8")
    offsets, stops = [], []

    def fake_eval(*, seed_offset: int, games: int, **_: object) -> dict[str, object]:
        offsets.append(seed_offset)
        overall = round(0.4 * p2_wr + 0.25 * 0.94 + 0.35 * 1.0, 4)
        return {
            "win_rate": overall,
            "wins": int(round(overall * games)),
            "games": games,
            "mean_floor": 45.0,
            "elapsed_s": 1.0,
            "by_party": {
                "2p": {"games": 160, "wins": int(round(p2_wr * 160)), "win_rate": p2_wr, "mean_floor": 43.0},
                "3p": {"games": 100, "wins": 94, "win_rate": 0.94, "mean_floor": 45.5},
                "4p": {"games": 140, "wins": 140, "win_rate": 1.0, "mean_floor": 46.4},
            },
        }

    monkeypatch.setattr(ap, "_run_blind_eval_subprocess", fake_eval)
    monkeypatch.setattr(ap, "_spire_train_pids", lambda *_: [1])
    monkeypatch.setattr(ap, "_terminate_run_processes", lambda *_: stops.append(1) or True)
    monkeypatch.setattr(ap, "_export_best_snm", lambda *_: None)
    monkeypatch.setattr(ap, "publish_release", lambda *_: {"coop": None, "coop_2p": None})
    monkeypatch.setattr(ap, "_ensure_tb_bridge", lambda *_: None)
    monkeypatch.setattr("sys.argv", [
        "autopilot", "--run-name", "run", "--run-root", str(tmp_path), "--profile", "full_universal_wsl", "--party-mode", "mixed",
        "--eval-games", "400", "--no-auto-tune", "--target-2p-win-rate", "0.80", "--once",
    ])
    assert ap.main() == 0
    assert (run_dir / "GOAL_ACHIEVED.json").exists() == expect_goal
    assert len(stops) == int(expect_goal)
    assert offsets == ([1, 2001] if expect_goal else [1])


def test_curriculum_ignores_shutdown_and_lost_episodes() -> None:
    eps = (
        [{"ep_source": "normal", "ascension": 10, "lineup": "IRONCLAD+SILENT", "result": "win", "floor": 46}] * 10
        + [{"ep_source": "normal", "ascension": 10, "lineup": "IRONCLAD+SILENT", "result": "loss", "floor": 40}] * 10
        + [{"ep_source": "normal", "ascension": 10, "lineup": "IRONCLAD+SILENT", "result": "shutdown", "floor": 1}] * 64
        + [{"ep_source": "normal", "ascension": 10, "lineup": "DEFECT+SILENT", "result": "lost", "floor": 0}] * 30
    )
    _, samp, diag = compute_curriculum_stage_and_sampling(
        eps, current_stage="hard_lineup_mining_100pct", best_eval_wr=0.37, party_mode="2p"
    )
    assert diag["n_recent"] == 20
    assert diag["wr_recent"] == pytest.approx(0.5)
    assert diag["floor_recent"] == pytest.approx(43.0)
    assert samp["lineup_ascensions"] == []  # shutdown/lost must not falsely trigger A8 bridge


def test_two_stage_eval_decision_and_merge() -> None:
    from sts2_rl.spirenet_coop_autopilot import merge_eval_summaries, should_continue_stage2

    # Clearly trailing best_wr=0.3733 on 200 games (<33%) -> stop early
    assert should_continue_stage2(60, 200, 600, 0.3733, z=1.28) is False
    # Competitive (68/200 = 34%, within 1.28 SE of 37.3%) -> continue to full 600
    assert should_continue_stage2(68, 200, 600, 0.3733, z=1.28) is True
    # No baseline yet -> always continue
    assert should_continue_stage2(20, 200, 600, -1.0, z=1.28) is True

    s1 = {
        "t": 10.0, "games": 200, "wins": 72, "win_rate": 0.36, "mean_floor": 40.0, "mean_steps": 1200.0,
        "by_party": {"2p": {"games": 200, "wins": 72, "win_rate": 0.36, "mean_floor": 40.0}},
        "elapsed_s": 500.0, "details": [{"seed": "A", "result": "win"}],
    }
    s2 = {
        "t": 20.0, "games": 400, "wins": 168, "win_rate": 0.42, "mean_floor": 41.5, "mean_steps": 1260.0,
        "by_party": {"2p": {"games": 400, "wins": 168, "win_rate": 0.42, "mean_floor": 41.5}},
        "elapsed_s": 980.0, "details": [{"seed": "B", "result": "loss"}],
    }
    merged = merge_eval_summaries(s1, s2)
    assert merged["games"] == 600 and merged["wins"] == 240
    assert merged["win_rate"] == pytest.approx(0.4)
    assert merged["mean_floor"] == pytest.approx(41.0)
    assert merged["mean_steps"] == pytest.approx(1240.0)
    assert merged["elapsed_s"] == pytest.approx(1480.0)
    assert merged["by_party"]["2p"]["wins"] == 240 and merged["by_party"]["2p"]["games"] == 600
    assert len(merged["details"]) == 2


def test_mixed_party_eval_skips_unstratified_stage1_early_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sts2_rl import spirenet_coop_autopilot as ap

    run_dir = tmp_path / "run"
    (run_dir / "ckpt").mkdir(parents=True)
    (run_dir / "ckpt" / "latest.pt").write_bytes(b"x")
    (run_dir / "metrics.jsonl").write_text(
        json.dumps({"kind": "learner", "updates": 480, "samples_seen": 100}) + "\n", encoding="utf-8"
    )
    (run_dir / "autopilot_state.json").write_text(json.dumps({
        "stage": "hard_lineup_mining_100pct", "profile": "full_universal_wsl",
        "best_eval_wr": 0.78, "best_eval_floor": 44.1,
        "last_eval_updates": 240, "last_eval_time": 0.0,
        "eval_panel": "fixed1:mixed:400", "last_launch_time": time.time(),
    }), encoding="utf-8")

    calls: list[tuple[int, int | None]] = []

    def fake_eval(*, games: int, job_start: int = 0, job_end: int | None = None, **_: object) -> dict[str, object]:
        calls.append((job_start, job_end))
        return {
            "t": 1.0, "games": games, "wins": 324, "win_rate": 0.81, "mean_floor": 44.6, "mean_steps": 2200.0,
            "by_party": {
                "2p": {"games": 160, "wins": 98, "win_rate": 0.6125, "mean_floor": 42.7},
                "3p": {"games": 100, "wins": 90, "win_rate": 0.90, "mean_floor": 45.0},
                "4p": {"games": 140, "wins": 136, "win_rate": 0.9714, "mean_floor": 46.4},
            },
            "elapsed_s": 10.0,
        }

    monkeypatch.setattr(ap, "_run_blind_eval_subprocess", fake_eval)
    monkeypatch.setattr(ap, "_spire_train_pids", lambda *_: [1])
    monkeypatch.setattr(ap, "_terminate_run_processes", lambda *_: True)
    monkeypatch.setattr(ap, "_export_best_snm", lambda *_: None)
    monkeypatch.setattr(ap, "publish_release", lambda *_: {"coop": None, "coop_2p": None})
    monkeypatch.setattr(ap, "_ensure_tb_bridge", lambda *_: None)
    monkeypatch.setattr("sys.argv", [
        "autopilot", "--run-name", "run", "--run-root", str(tmp_path), "--profile", "full_universal_wsl",
        "--party-mode", "mixed", "--eval-games", "400", "--eval-stage1-games", "150",
        "--no-auto-tune", "--target-win-rate", "0.88", "--once",
    ])
    assert ap.main() == 0
    assert calls == [(0, None)]
    state = json.loads((run_dir / "autopilot_state.json").read_text(encoding="utf-8"))
    assert state["best_eval_wr"] == pytest.approx(0.81)


def test_p0_p1_variant_overrides_and_swa(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from sts2_rl.spirenet_coop_finetune import average_checkpoints_swa

    base = build_coop_config(
        run_name="base", run_root=tmp_path, ascension=10, profile_name="full_2p_wsl", lr=1.5e-5, max_updates=None,
        duration_s=None, use_fool_mech=True, plan_slots=1, structured_obs=True, public_inputs_v2=True,
        reset_flags=V22_RESET_FLAGS, seed=1, v22_shared=True,
    )
    cfg = variant_config(
        base, run_root=tmp_path, name="p0p1", duration_s=120,
        overrides=[
            "ppo.ent_coef_seat_scaled=true",
            "ppo.lr_schedule=cosine",
            "ppo.total_updates=2000",
            "learner.acting_weights=online",
            "learner.confident_policy_only=true",
            "hard_case.rare_fork_prob=0.05",
            "hard_case.rare_fork_top_frac=0.2",
            "hard_case.rloo_alpha=0.5",
        ],
    )
    assert cfg["ppo"]["ent_coef_seat_scaled"] is True
    assert cfg["ppo"]["lr_schedule"] == "cosine" and cfg["ppo"]["total_updates"] == 2000
    assert cfg["learner"]["acting_weights"] == "online"
    assert cfg["learner"]["confident_policy_only"] is True
    assert cfg["hard_case"]["rare_fork_prob"] == pytest.approx(0.05)
    assert cfg["hard_case"]["rloo_alpha"] == pytest.approx(0.5)

    # SWA averages float tensors accurately and rejects incompatible model_config
    p1, p2, out_p = tmp_path / "c1.pt", tmp_path / "c2.pt", tmp_path / "swa.pt"
    meta = {"model_config": {"d_model": 64}, "vocab_hash": 123}
    torch.save({"ema": {"w": torch.tensor([1.0, 3.0]), "i": torch.tensor([7])}, "model": {"w": torch.tensor([2.0, 4.0])}, "counters": {"updates": 100}, "extra": meta}, p1)
    torch.save({"ema": {"w": torch.tensor([3.0, 5.0]), "i": torch.tensor([9])}, "model": {"w": torch.tensor([4.0, 6.0])}, "counters": {"updates": 125}, "extra": meta}, p2)
    info = average_checkpoints_swa([p1, p2], out_p)
    assert info["updates"] == [100, 125]
    ck_swa = torch.load(out_p, map_location="cpu", weights_only=False)
    assert ck_swa["ema"]["w"].tolist() == pytest.approx([2.0, 4.0])
    assert ck_swa["ema"]["i"].tolist() == [9]
    assert ck_swa["model"]["w"].tolist() == pytest.approx([3.0, 5.0])


def test_coop_monitor_supports_2p_4p_and_mixed_runs(tmp_path: Path) -> None:
    from sts2_rl.coop_monitor import build_dashboard_snapshot, discover_runs

    run_dir = tmp_path / "spirenet_coop_mixed_test"
    run_dir.mkdir()
    (run_dir / "autopilot_state.json").write_text(json.dumps({
        "stage": "hard_lineup_mining_100pct",
        "profile": "full_2p_wsl",
        "best_eval_wr": 0.42,
        "last_eval_updates": 1000,
        "latest_updates": 1250,
    }), encoding="utf-8")
    (run_dir / "config.json").write_text(json.dumps({
        "model": {"coop_control_v1": True, "regent_control_v1": True},
        "hosts": {"envs_per_actor": 76, "transport": "pipe"},
        "learner": {"acting_weights": "online"},
        "hard_case": {"rloo_alpha": 0.5},
    }), encoding="utf-8")
    (run_dir / "sampling.active.json").write_text(json.dumps({
        "lineups": [
            ["DEFECT+IRONCLAD", 0.4],
            ["DEFECT+IRONCLAD+REGENT+SILENT", 0.6],
        ],
        "lineup_ascensions": [["DEFECT+IRONCLAD", [[8, 0.35], [10, 0.65]]]],
    }), encoding="utf-8")
    (run_dir / "autopilot_eval.jsonl").write_text(
        json.dumps({"t": 100.0, "updates": 1000, "games": 200, "wins": 84, "win_rate": 0.42, "mean_floor": 41.2,
                    "by_party": {"2p": {"games": 100, "wins": 36, "win_rate": 0.36, "mean_floor": 39.5},
                                 "4p": {"games": 100, "wins": 48, "win_rate": 0.48, "mean_floor": 43.0}}}) + "\n",
        encoding="utf-8",
    )
    eps = [
        {"t": 101.0, "ep_source": "normal", "ascension": 10, "lineup": "DEFECT+IRONCLAD", "result": "win", "floor": 48, "decisions": 1200, "seconds": 80.0},
        {"t": 102.0, "ep_source": "normal", "ascension": 10, "lineup": "DEFECT+IRONCLAD", "result": "loss", "floor": 46, "enemies": ["AEONGLASS"], "decisions": 1100, "seconds": 75.0},
        {"t": 103.0, "ep_source": "normal", "ascension": 10, "lineup": "DEFECT+IRONCLAD+REGENT+SILENT", "result": "win", "floor": 48, "decisions": 1600, "seconds": 110.0},
        {"t": 104.0, "ep_source": "normal", "ascension": 10, "lineup": "DEFECT+IRONCLAD+REGENT+SILENT", "result": "loss", "floor": 31, "enemies": ["QUEEN"], "decisions": 900, "seconds": 60.0},
        {"t": 105.0, "ep_source": "normal", "ascension": 10, "lineup": "DEFECT+IRONCLAD", "result": "shutdown", "floor": 2, "decisions": 50, "seconds": 3.0},
        {"t": 106.0, "ep_source": "rare_fork", "ascension": 10, "lineup": "DEFECT+IRONCLAD", "result": "win", "floor": 48, "decisions": 400, "seconds": 25.0},
    ]
    (run_dir / "episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in eps), encoding="utf-8")
    (run_dir / "metrics.jsonl").write_text(
        json.dumps({"kind": "learner", "t": 100.0, "updates": 1249, "samples_seen": 10_000_000, "samples": 16384, "kept": 11000, "time_train": 6.5, "wait_s": 5.0, "approx_kl": 0.0035, "explained_variance": 0.72, "staleness_mean": 2.8, "rloo_groups": 1}) + "\n"
        + json.dumps({"kind": "learner", "t": 115.0, "updates": 1250, "samples_seen": 10_016_384, "samples": 16384, "kept": 11200, "time_train": 6.8, "wait_s": 5.2, "approx_kl": 0.0037, "explained_variance": 0.74, "staleness_mean": 2.9, "rloo_groups": 0}) + "\n"
        + json.dumps({"kind": "train", "t": 115.0, "decisions_per_s": 1250.0, "host_latency_ms_p99": 22.0, "actor_latency_ms_p50": 55.0, "combat_nonargmax": 0.11}) + "\n",
        encoding="utf-8",
    )

    runs = discover_runs(tmp_path)
    assert len(runs) == 1 and runs[0]["party_mode"] == "mixed"

    snap_all = build_dashboard_snapshot(run_dir, run_root=tmp_path, party_filter="all")
    assert snap_all["party_mode"] == "mixed"
    assert snap_all["window_summary"]["games"] == 4  # shutdown & rare_fork excluded from normal A10
    assert set(snap_all["window_summary"]["by_party"]) == {"2p", "4p"}
    assert len(snap_all["heatmap_2p"]) == 6 and len(snap_all["heatmap_2p"][0]) == 6
    assert snap_all["best_eval"]["wins"] == 84
    assert snap_all["progress"]["control_modules_count"] == 2
    assert len(snap_all["funnel"]) == 8
    assert snap_all["top_killers"][0]["name"] in ("AEONGLASS", "QUEEN")

    snap_4p = build_dashboard_snapshot(run_dir, run_root=tmp_path, party_filter="4p")
    assert snap_4p["window_summary"]["games"] == 2
    assert snap_4p["window_summary"]["win_rate"] == pytest.approx(0.5)
    assert all(r["party"] == "4P" for r in snap_4p["lineup_weakest"])


def test_2p_curriculum_solo_anchor_share_prioritizes_weak_roles() -> None:
    eps = (
        [{"ep_source": "normal", "ascension": 10, "lineup": "FOOL+SILENT", "result": "loss", "floor": 26}] * 20
        + [{"ep_source": "normal", "ascension": 10, "lineup": "IRONCLAD+REGENT", "result": "win", "floor": 46}] * 20
    )
    stage, samp, _ = compute_curriculum_stage_and_sampling(
        eps, current_stage="hard_lineup_mining_100pct", best_eval_wr=0.59, party_mode="2p", solo_anchor_share=0.15
    )
    assert stage == "hard_lineup_mining_100pct"
    solo = {lu: w for lu, w in samp["lineups"] if "+" not in lu}
    duo = {lu: w for lu, w in samp["lineups"] if "+" in lu}
    assert len(solo) == 6 and len(duo) == 21
    assert sum(solo.values()) == pytest.approx(0.15, abs=1e-3)
    assert sum(duo.values()) == pytest.approx(0.85, abs=1e-3)
    assert solo["FOOL"] > solo["REGENT"] * 1.5


def test_mixed_focus_2p_curriculum_and_3p_4p_dip_guard() -> None:
    # Steady state (3P ~91%, 4P ~95%): step-normalized co-op budget targets 72% 2P / 14% 3P / 14% 4P
    # decision steps -> with default avg_decisions (1500/2400/3150), episode split is ~82.4% / 10.0% / 7.6%
    # when solo_anchor_share=0.0, and ~70.0% / 8.5% / 6.5% / 15% when solo_anchor_share=0.15.
    steady = (
        [{"ep_source": "normal", "ascension": 10, "lineup": "FOOL+SILENT", "result": "loss", "floor": 30}] * 15
        + [{"ep_source": "normal", "ascension": 10, "lineup": "IRONCLAD+REGENT", "result": "win", "floor": 46}] * 25
        + [{"ep_source": "normal", "ascension": 10, "lineup": "DEFECT+IRONCLAD+REGENT", "result": "win", "floor": 46}] * 14
        + [{"ep_source": "normal", "ascension": 10, "lineup": "DEFECT+IRONCLAD+REGENT", "result": "loss", "floor": 40}] * 1
        + [{"ep_source": "normal", "ascension": 10, "lineup": "DEFECT+IRONCLAD+REGENT+SILENT", "result": "win", "floor": 46}] * 19
        + [{"ep_source": "normal", "ascension": 10, "lineup": "DEFECT+IRONCLAD+REGENT+SILENT", "result": "loss", "floor": 42}] * 1
    )
    stage, samp, diag = compute_curriculum_stage_and_sampling(
        steady, current_stage="hard_lineup_mining_100pct", best_eval_wr=0.79, party_mode="mixed",
        solo_anchor_share=0.15, focus_2p=True,
    )
    assert stage == "hard_lineup_mining_100pct"
    by_n = {k: sum(w for lu, w in samp["lineups"] if len(lu.split("+")) == k) for k in (1, 2, 3, 4)}
    assert by_n[1] == pytest.approx(0.15, abs=2e-3)
    assert by_n[2] == pytest.approx(0.70, abs=5e-3)
    assert by_n[3] == pytest.approx(0.085, abs=5e-3)
    assert by_n[4] == pytest.approx(0.065, abs=5e-3)
    assert diag["target_step_shares"] == {"2p": pytest.approx(0.72), "3p": pytest.approx(0.14), "4p": pytest.approx(0.14)}
    assert sum(1 for lu, _ in samp["lineups"] if len(lu.split("+")) == 2) == 21  # includes mirror pairs

    _, samp_no_solo, _ = compute_curriculum_stage_and_sampling(
        steady, current_stage="hard_lineup_mining_100pct", best_eval_wr=0.845, party_mode="mixed",
        solo_anchor_share=0.0, focus_2p=True,
    )
    by_n0 = {k: sum(w for lu, w in samp_no_solo["lineups"] if len(lu.split("+")) == k) for k in (1, 2, 3, 4)}
    assert by_n0[1] == 0.0
    assert by_n0[2] == pytest.approx(0.824, abs=6e-3)
    assert by_n0[3] == pytest.approx(0.100, abs=5e-3)
    assert by_n0[4] == pytest.approx(0.076, abs=5e-3)

    # Longer 4P episodes automatically receive lower episode probability so decision-step share stays fixed.
    long_4p = [
        {**e, "decisions": 1500 if len(e["lineup"].split("+")) == 2 else (2400 if len(e["lineup"].split("+")) == 3 else 4800)}
        for e in steady
    ]
    _, samp_l4, _ = compute_curriculum_stage_and_sampling(
        long_4p, current_stage="hard_lineup_mining_100pct", best_eval_wr=0.845, party_mode="mixed",
        solo_anchor_share=0.0, focus_2p=True,
    )
    b4_long = sum(w for lu, w in samp_l4["lineups"] if len(lu.split("+")) == 4)
    assert b4_long < by_n0[4] - 0.015

    # When 3P dips to 75%, its share automatically rises to protect 3P mastery.
    dipped = [e for e in steady if len(e["lineup"].split("+")) != 3] + (
        [{"ep_source": "normal", "ascension": 10, "lineup": "DEFECT+IRONCLAD+REGENT", "result": "win", "floor": 46}] * 12
        + [{"ep_source": "normal", "ascension": 10, "lineup": "DEFECT+IRONCLAD+REGENT", "result": "loss", "floor": 38}] * 4
    )
    _, samp_dip, _ = compute_curriculum_stage_and_sampling(
        dipped, current_stage="hard_lineup_mining_100pct", best_eval_wr=0.79, party_mode="mixed",
        solo_anchor_share=0.15, focus_2p=True,
    )
    b3_dip = sum(w for lu, w in samp_dip["lineups"] if len(lu.split("+")) == 3)
    assert b3_dip > by_n[3] + 0.04


def test_coop_monitor_tracks_1p_distillation_random_ban_and_guardrails(tmp_path: Path) -> None:
    from sts2_rl.coop_monitor import build_dashboard_snapshot

    run_dir = tmp_path / "spirenet_coop_universal_test"
    run_dir.mkdir()
    (run_dir / "autopilot_state.json").write_text(json.dumps({
        "stage": "hard_lineup_mining_100pct",
        "profile": "full_universal_wsl",
        "last_eval_updates": 0,
        "latest_updates": 27,
    }), encoding="utf-8")
    (run_dir / "config.json").write_text(json.dumps({
        "model": {"coop_control_v1": True, "coop_control_v2": True},
        "ppo": {"lr": 2e-5, "warmup_updates": 100, "seat_distil_dir": "/tmp/v22",
                "seat_distil_coef": 0.5, "seat_distil_v_coef": 0.5, "seat_distil_solo_only": True,
                "seat_distil_rows": 512, "seat_distil_every": 2},
        "random_ban": {"p_episode": 0.15, "ban_frac": 0.30, "seed": 1},
        "hosts": {"envs_per_actor": 64, "transport": "pipe"},
        "learner": {"acting_weights": "online"},
    }), encoding="utf-8")
    (run_dir / "sampling.json").write_text(json.dumps({
        "lineups": [["FOOL", 0.15], ["FOOL+SILENT", 0.60], ["DEFECT+IRONCLAD+REGENT", 0.125], ["DEFECT+IRONCLAD+REGENT+SILENT", 0.125]],
    }), encoding="utf-8")
    (run_dir / "episodes.jsonl").write_text("\n".join(json.dumps(e) for e in [
        {"t": 10.0, "ep_source": "normal", "ascension": 10, "lineup": "FOOL", "result": "win", "floor": 48},
        {"t": 11.0, "ep_source": "normal", "ascension": 10, "lineup": "FOOL+SILENT", "result": "loss", "floor": 34},
        {"t": 12.0, "ep_source": "normal", "ascension": 10, "lineup": "DEFECT+IRONCLAD+REGENT", "result": "win", "floor": 48},
        {"t": 13.0, "ep_source": "normal", "ascension": 10, "lineup": "DEFECT+IRONCLAD+REGENT+SILENT", "result": "win", "floor": 48},
    ]) + "\n", encoding="utf-8")
    (run_dir / "metrics.jsonl").write_text(
        json.dumps({"kind": "learner", "t": 12.0, "updates": 27, "samples_seen": 880_000, "lr": 5.4e-6,
                    "approx_kl": 0.0019, "explained_variance": 0.856, "time_train": 25.0, "wait_s": 10.0,
                    "seat_distil": {"rows": 512, "solo_only": True, "kl": 0.229, "v_mse": 0.295, "agree": 0.744,
                                    "lr_scale": 1.0, "ms": 5700, "kl_by_character": {"FOOL": 0.31, "IRONCLAD": 0.10}}}) + "\n"
        + json.dumps({"kind": "train", "t": 13.0, "decisions_per_s": 1150.0, "host_latency_ms_p99": 45.0,
                      "random_ban": {"totals": {"ban_episode_share": 0.143, "ban_win_rate": 0.26, "free_win_rate": 0.50,
                                                "ban_wins": 21, "ban_losses": 59, "free_wins": 255, "free_losses": 254}}}) + "\n",
        encoding="utf-8",
    )

    snap = build_dashboard_snapshot(run_dir, run_root=tmp_path, party_filter="all")
    assert set(snap["window_summary"]["by_party"]) == {"1p", "2p", "3p", "4p"}
    assert snap["window_summary"]["by_party"]["1p"]["target_weight"] == pytest.approx(0.15)
    assert snap["progress"]["next_eval_updates"] == 240
    assert snap["guardrails"] == {"min_3p_wr": pytest.approx(0.88), "min_4p_wr": pytest.approx(0.92)}
    assert snap["distillation"]["enabled"] is True and snap["distillation"]["solo_only"] is True
    assert snap["distillation"]["kl"] == pytest.approx(0.229)
    assert snap["distillation"]["agree"] == pytest.approx(0.744)
    assert snap["random_ban"]["enabled"] is True and snap["random_ban"]["free_win_rate"] == pytest.approx(0.50)

    snap_1p = build_dashboard_snapshot(run_dir, run_root=tmp_path, party_filter="1p")
    assert snap_1p["window_summary"]["games"] == 1 and snap_1p["window_summary"]["wins"] == 1


def test_prune_checkpoints_keeps_latest_written_and_named_files(tmp_path: Path) -> None:
    named = {"latest.pt", "healthy_best.pt", "UNIVERSAL-distill-u3734.pt"}
    # Written oldest first; after a rollback the newest files carry lower update numbers.
    written = ["u000900.pt", "crash-u000001.pt", "u000950.pt", "crash-u000002.pt", "u000700.pt", "crash-u000003.pt"]
    for age, name in enumerate(written):
        (tmp_path / name).touch()
        os.utime(tmp_path / name, (age, age))
    for name in named:
        (tmp_path / name).touch()
    prune_checkpoints(tmp_path, 2)
    assert {p.name for p in tmp_path.iterdir()} == named | {
        "u000950.pt", "u000700.pt", "crash-u000002.pt", "crash-u000003.pt"}


@pytest.mark.parametrize("ok,extra,kept", [(True, [], False), (True, ["--keep-checkpoints"], True), (False, [], True)])
def test_train_ab_drops_variant_checkpoints_after_a_good_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ok: bool, extra: list[str], kept: bool
) -> None:
    ckpt = tmp_path / "ab" / "t-a" / "ckpt" / "latest.pt"

    def fake_variant(*_args, **_kwargs) -> Path:
        ckpt.parent.mkdir(parents=True)
        ckpt.touch()
        return ckpt.parent.parent

    monkeypatch.setattr(train_ab, "run_variant", fake_variant)
    monkeypatch.setattr(train_ab, "summarize_run", lambda *_a, **_k: {"ok": ok})
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["train_ab", "--base-run", str(tmp_path), "--run-root", str(tmp_path / "ab"),
                                      "--tag", "t", "--variant", "a", "--duration-s", "1", *extra])
    assert train_ab.main() == 0
    assert ckpt.exists() is kept


def test_blind_eval_lpt_scheduling_batching_and_decision_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace
    from sts2_rl import spirenet_coop_autopilot as ap

    raw_jobs = [
        SimpleNamespace(characters=(1, 2), lineup="DEFECT+SILENT", seed="S2A"),
        SimpleNamespace(characters=(1, 2, 3), lineup="DEFECT+IRONCLAD+SILENT", seed="S3A"),
        SimpleNamespace(characters=(1, 2), lineup="FOOL+REGENT", seed="S2B"),
        SimpleNamespace(characters=(1, 2, 3, 4), lineup="DEFECT+FOOL+IRONCLAD+SILENT", seed="S4A"),
        SimpleNamespace(characters=(1, 2, 3, 4), lineup="FOOL+IRONCLAD+REGENT+SILENT", seed="S4B"),
        SimpleNamespace(lineup="DEFECT+FOOL+REGENT", seed="S3B"),
    ]
    ordered = ap._order_eval_jobs_lpt(raw_jobs)
    assert [j.seed for j in ordered] == ["S4A", "S4B", "S3A", "S3B", "S2A", "S2B"]
    assert {(j.lineup, j.seed) for j in ordered} == {(j.lineup, j.seed) for j in raw_jobs}

    assert ap._eval_actor_batch_params(64) == (64, 24, 6.0)
    assert ap._eval_actor_batch_params(48) == (48, 18, 6.0)
    assert ap._eval_actor_batch_params(4) == (4, 1, 2.0)

    seen_cmd: list[str] = []

    def fake_run(cmd: list[str], **_: object) -> None:
        seen_cmd.extend(cmd)
        out_path = Path(cmd[cmd.index("--eval-out") + 1])
        out_path.write_text(json.dumps({"games": 4, "wins": 4, "win_rate": 1.0}), encoding="utf-8")

    monkeypatch.setattr(ap.subprocess, "run", fake_run)
    res = ap._run_blind_eval_subprocess(
        checkpoint_path=tmp_path / "latest.pt",
        games=4,
        workers=64,
        seed_offset=1,
        out_json=tmp_path / "out.json",
        party_mode="mixed",
        eval_device="cuda",
    )
    assert res["wins"] == 4
    idx = seen_cmd.index("--eval-max-decisions")
    assert seen_cmd[idx + 1] == str(ap.EVAL_MAX_DECISIONS_PER_SEAT)
    assert ap.EVAL_MAX_DECISIONS_PER_SEAT == 4000
    assert ap.PAUSED_EVAL_WORKERS == 64


def test_assess_hardware_efficiency_detects_wddm_swap_and_throughput_collapse() -> None:
    from sts2_rl.spirenet_coop_autopilot import assess_hardware_efficiency

    healthy_gpu = {"vram_used_mb": 7800.0, "vram_total_mb": 12227.0, "gpu_util": 99.0, "mem_util": 52.0, "power_w": 180.0}
    wddm_gpu = {"vram_used_mb": 10800.0, "vram_total_mb": 12227.0, "gpu_util": 99.0, "mem_util": 8.0, "power_w": 71.0}
    state: dict[str, object] = {"last_launch_time": 1000.0}
    learners = [{"t": 1200.0 + i * 35.0} for i in range(10)]

    # Warmup grace (< 360s) must never trigger even under bad telemetry
    d_warm = assess_hardware_efficiency(
        gpu=wddm_gpu, mem_avail_gb=1.2, pswpout_kb_s=900.0,
        recent_trains=[], recent_learners=learners, state=state, uptime_s=120.0, now=1120.0,
    )
    assert d_warm["degraded"] is False and d_warm["restart"] is False

    # Healthy steady state learns baseline ~35s/upd and stays at streak 0
    d_ok = assess_hardware_efficiency(
        gpu=healthy_gpu, mem_avail_gb=6.5, pswpout_kb_s=0.0,
        recent_trains=[{"stage_us": {"gpu": 250.0}}] * 4, recent_learners=learners,
        state=state, uptime_s=600.0, now=1600.0,
    )
    assert d_ok["degraded"] is False and d_ok["baseline_update_s"] == pytest.approx(35.0)

    # Whole-card VRAM at ~88% (e.g. Windows desktop + trainer under 80% cap) with healthy bandwidth/power/speed
    # must NOT falsely trip a restart, whereas >=94% near-OOM or trainer_vram >=84% does.
    desktop_busy_gpu = {**healthy_gpu, "vram_used_mb": 10800.0}
    d_desktop = assess_hardware_efficiency(
        gpu=desktop_busy_gpu, mem_avail_gb=6.5, pswpout_kb_s=0.0,
        recent_trains=[{"stage_us": {"gpu": 250.0}}] * 4,
        recent_learners=[{**r, "cuda_reserved_mb": 8400.0} for r in learners],
        state=state, uptime_s=700.0, now=1700.0,
    )
    assert d_desktop["degraded"] is False and d_desktop["streak"] == 0

    d_trainer_leak = assess_hardware_efficiency(
        gpu=desktop_busy_gpu, mem_avail_gb=6.5, pswpout_kb_s=0.0,
        recent_trains=[{"stage_us": {"gpu": 250.0}}] * 4,
        recent_learners=[{**r, "cuda_reserved_mb": 10400.0} for r in learners],
        state=state, uptime_s=730.0, now=1730.0,
    )
    assert d_trainer_leak["degraded"] is True
    assert any("trainer_vram" in r for r in d_trainer_leak["reasons"])
    state["hw_degraded_streak"] = 0

    # WDDM + swap + slow updates must accumulate streak and request restart at threshold=3
    slow_learners = learners + [{"t": 1515.0 + i * 80.0} for i in range(1, 7)]
    for tick in range(1, 4):
        d = assess_hardware_efficiency(
            gpu=wddm_gpu, mem_avail_gb=1.5, pswpout_kb_s=500.0,
            recent_trains=[{"stage_us": {"gpu": 8000.0}}] * 4, recent_learners=slow_learners,
            state=state, uptime_s=900.0, now=2000.0 + tick * 30.0, streak_threshold=3,
        )
        assert d["degraded"] is True
        assert d["restart"] is (tick == 3)
        assert any("wddm_pcie_stall" in r for r in d["reasons"])
        assert any("mem_avail" in r for r in d["reasons"])
        assert any("sec_per_upd" in r for r in d["reasons"])

    # Cooldown suppresses immediate re-restart
    state["last_hw_restart_time"] = 2050.0
    d_cd = assess_hardware_efficiency(
        gpu=wddm_gpu, mem_avail_gb=1.5, pswpout_kb_s=500.0,
        recent_trains=[], recent_learners=slow_learners,
        state=state, uptime_s=900.0, now=2200.0, streak_threshold=3, cooldown_s=1200.0,
    )
    assert d_cd["degraded"] is True and d_cd["restart"] is False


def test_coop_monitor_exposes_decision_share_macro_2p_drift_and_wddm_lights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sts2_rl import coop_monitor as cm

    run_dir = tmp_path / "spirenet_coop_guard_test"
    run_dir.mkdir()
    (run_dir / "autopilot_state.json").write_text(json.dumps({
        "stage": "hard_lineup_mining_100pct",
        "profile": "full_universal_wsl",
        "latest_updates": 2900,
    }), encoding="utf-8")
    (run_dir / "config.json").write_text(json.dumps({
        "model": {"coop_control_v1": True},
        "hosts": {"envs_per_actor": 48, "transport": "pipe"},
        "learner": {"acting_weights": "online"},
    }), encoding="utf-8")
    (run_dir / "runtime_overrides.json").write_text(json.dumps({
        "lr": 1.2e-5,
        "fool_mech_lr_mult": 3.5,
    }), encoding="utf-8")
    (run_dir / "sampling.json").write_text(json.dumps({
        "lineups": [["FOOL+SILENT", 0.80], ["DEFECT+IRONCLAD+REGENT+SILENT", 0.20]],
    }), encoding="utf-8")
    eps = (
        [{"t": 10.0, "ep_source": "normal", "ascension": 10, "lineup": "FOOL+SILENT", "result": "loss", "floor": 38, "decisions": 1000}] * 3
        + [{"t": 11.0, "ep_source": "normal", "ascension": 10, "lineup": "IRONCLAD+REGENT", "result": "win", "floor": 46, "decisions": 1000}] * 3
        + [{"t": 12.0, "ep_source": "normal", "ascension": 10, "lineup": "DEFECT+IRONCLAD+REGENT+SILENT", "result": "win", "floor": 46, "decisions": 3000}] * 2
    )
    (run_dir / "episodes.jsonl").write_text("\n".join(json.dumps(e) for e in eps) + "\n", encoding="utf-8")
    (run_dir / "metrics.jsonl").write_text(
        json.dumps({"kind": "learner", "t": 20.0, "updates": 2900, "samples_seen": 85_000_000,
                    "approx_kl": 0.002, "explained_variance": 0.85, "time_train": 20.0, "wait_s": 10.0,
                    "cuda_reserved_mb": 7200.0,
                    "stepper": {"graphs": True, "captures": 160, "graph_shapes": 30, "superseded_graphs": 130, "pool_reclaims": 1}}) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(cm, "_gpu_info", lambda: {
        "name": "RTX 5070", "mem_used_mb": 10900, "mem_total_mb": 12227,
        "util_pct": 99, "mem_util_pct": 8, "power_w": 72.0, "temp_c": 56,
    })
    monkeypatch.setattr(cm, "_mem_info_gb", lambda: {"MemTotal": 27.0, "MemAvailable": 3.5, "SwapTotal": 8.0, "SwapFree": 4.5})

    snap = cm.build_dashboard_snapshot(run_dir, run_root=tmp_path)
    # 2P has 6*1000=6000 decisions, 4P has 2*3000=6000 decisions -> 50% / 50% decision_share (despite 75%/25% game share)
    assert snap["window_summary"]["by_party"]["2p"]["decision_share"] == pytest.approx(0.5)
    assert snap["window_summary"]["by_party"]["4p"]["decision_share"] == pytest.approx(0.5)
    assert snap["window_summary"]["macro_2p"]["macro_wr"] == pytest.approx(0.5)
    assert snap["window_summary"]["macro_2p"]["fool_wr"] == pytest.approx(0.0)
    assert snap["window_summary"]["macro_2p"]["nofool_wr"] == pytest.approx(1.0)
    assert any("fool_mech_lr_mult" in item for item in snap["config_drift"])
    lights_by_title = {h["title"]: h for h in snap["health"]}
    assert lights_by_title["GPU 显存 / 功耗"]["level"] == "bad"
    assert "WDDM" in lights_by_title["GPU 显存 / 功耗"]["hint"]
    assert lights_by_title["CUDA 图池"]["level"] == "bad"
    assert lights_by_title["系统可用内存"]["level"] == "bad"  # Swap 3.5 GB >= 3.0 GB
    assert lights_by_title["配置漂移提示"]["level"] == "warn"


def test_rollback_lowers_sub_1e5_lr_and_persists_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sts2_rl import spirenet_coop_autopilot as ap

    run_dir = tmp_path / "run"
    (run_dir / "ckpt").mkdir(parents=True)
    (run_dir / "ckpt" / "latest.pt").write_bytes(b"bad")
    (run_dir / "ckpt" / "healthy_best.pt").write_bytes(b"good")
    (run_dir / "metrics.jsonl").write_text(
        json.dumps({"kind": "learner", "t": time.time(), "updates": 500, "samples_seen": 100}) + "\n",
        encoding="utf-8",
    )
    (run_dir / "autopilot_state.json").write_text(json.dumps({
        "stage": "hard_lineup_mining_100pct",
        "profile": "full_universal_wsl",
        "lr": 8.0e-6,
        "best_eval_wr": 0.80,
        "best_eval_floor": 44.0,
        "best_healthy_floor": 44.0,
        "best_healthy_wr": 0.70,
        "health_metric_version": ap.HEALTH_METRIC_VERSION,
        "last_eval_updates": 480,
        "last_eval_time": time.time(),
        "eval_panel": "fixed1:mixed:400",
        "last_launch_time": time.time() - 600.0,
    }), encoding="utf-8")

    launched_lrs: list[float] = []
    monkeypatch.setattr(ap, "_spire_train_pids", lambda *_: [1])
    monkeypatch.setattr(ap, "_terminate_run_processes", lambda *_: True)
    monkeypatch.setattr(ap, "_launch_trainer", lambda *_a, lr, **_kw: launched_lrs.append(lr))
    monkeypatch.setattr(ap, "_ensure_tb_bridge", lambda *_: None)
    monkeypatch.setattr(ap, "_probe_gpu_telemetry", lambda: {})
    monkeypatch.setattr(ap, "assess_training_health", lambda *_a, **_kw: {
        "roll_wr": 0.25, "roll_floor": 25.0, "die_act1": 0.40, "kl5": 0.02, "comb_ent5": 0.1,
        "snapshot": False, "stale_refresh": False, "rollback": True,
    })
    monkeypatch.setattr(ap.time, "sleep", lambda *_: None)
    monkeypatch.setattr("sys.argv", [
        "autopilot", "--run-name", "run", "--run-root", str(tmp_path),
        "--profile", "full_universal_wsl", "--party-mode", "mixed", "--no-auto-tune", "--once",
    ])
    assert ap.main() == 0
    assert launched_lrs == [pytest.approx(6.0e-6)]
    state = json.loads((run_dir / "autopilot_state.json").read_text(encoding="utf-8"))
    assert state["lr"] == pytest.approx(6.0e-6)
    assert (run_dir / "ckpt" / "latest.pt").read_bytes() == b"good"
