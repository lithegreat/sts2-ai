"""Unit tests for the declarative 3-layer co-op config loader, CLI overrides, and run manifest."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from sts2_rl import coop_config
from sts2_rl.coop_config import (
    PROFILE_PRESET_MAP,
    apply_dot_overrides,
    config_sha256,
    resolve_preset_triad,
    write_run_manifest,
)
from sts2_rl.spirenet_coop_finetune import build_coop_config


@pytest.mark.parametrize("profile_name", tuple(PROFILE_PRESET_MAP.keys()))
def test_all_declarative_presets_load_and_build(profile_name: str, tmp_path: Path) -> None:
    hw, rew, pol, meta = resolve_preset_triad(profile_name)
    assert hw["minibatch"] % hw["micro_batch"] == 0
    assert rew["rewards"]["win"] == pytest.approx(1.0)
    assert 0.0 < pol["default_lr"] < 1e-3
    assert meta["profile"] == profile_name

    cfg = build_coop_config(
        run_name=f"test_{profile_name}",
        run_root=tmp_path,
        ascension=10,
        profile_name=profile_name,
        lr=pol["default_lr"],
        max_updates=50,
        duration_s=None,
        use_fool_mech=True,
        plan_slots=1,
        structured_obs=True,
        public_inputs_v2=True,
        reset_flags=134216475,
        seed=7,
        v22_shared=(profile_name == "full_4p_v22"),
    )
    assert cfg["hosts"]["envs_per_actor"] == hw["envs_per_actor"]
    assert cfg["learner"]["micro_tokens"] == hw["micro_tokens"]
    assert cfg["rewards"]["elite"] == pytest.approx(rew["rewards"]["elite"])
    assert cfg["ppo"]["shaping_fade_updates"] == rew["shaping_fade_updates"]


def test_universal_2p_wsl_profile_enables_random_ban_and_warmup(tmp_path: Path) -> None:
    cfg = build_coop_config(
        run_name="test_u2p",
        run_root=tmp_path,
        ascension=10,
        profile_name="full_2p_universal_wsl",
        lr=2.0e-5,
        max_updates=200,
        duration_s=None,
        use_fool_mech=False,
        plan_slots=0,
        structured_obs=True,
        public_inputs_v2=True,
        reset_flags=15131,
        seed=42,
        random_ban_input=True,
    )
    assert cfg["model"]["random_ban_input"] is True
    assert cfg["random_ban"] == {"p_episode": 0.15, "ban_frac": 0.30, "seed": 20261226}
    assert cfg["topology"] == "threads"
    assert cfg["learner"]["pipeline_prepare"] is False
    assert cfg["learner"]["backlog_high_iterations"] == pytest.approx(1.5)
    assert cfg["learner"]["backlog_low_iterations"] == pytest.approx(1.1)
    assert cfg["learner"]["iteration_samples"] == 24576
    assert cfg["learner"]["micro_tokens"] == 8192
    assert cfg["ppo"]["warmup_updates"] == 100
    assert cfg["ppo"]["ent_coef"] == pytest.approx(0.00025)
    assert cfg["ppo"]["combat_temperature"] == pytest.approx(0.72)
    assert cfg["ppo"]["ema_decay"] == pytest.approx(0.994)
    assert cfg["ppo"]["seat_distil_coef"] == pytest.approx(0.5)
    assert cfg["ppo"]["seat_distil_v_coef"] == pytest.approx(0.0)
    assert cfg["ppo"]["seat_distil_solo_only"] is True
    assert cfg["ppo"]["seat_distil_rows"] == 384
    assert cfg["ppo"]["seat_distil_every"] == 2
    assert cfg["ppo"]["seat_distil_max_kl"] == pytest.approx(0.006)
    assert cfg["ppo"]["seat_distil_micro_tokens"] == 3072
    assert cfg["ppo"]["seat_distil_prioritize_kl"] is True
    assert cfg["ppo"]["seat_distil_event_smooth"] == pytest.approx(0.05)
    assert "seat_distil_compile_teachers" not in cfg["ppo"]
    assert cfg["hard_case"]["fork_floor_min"] == 22
    assert cfg["hard_case"]["fork_floor_max"] == 44
    assert cfg["hard_case"]["seed_min_floor"] == 14
    assert cfg["hard_case"]["rloo_sibling_barrier"] is False
    assert "rare_fork_prob" not in cfg["hard_case"]


def test_prepare_fast_path_preserves_false_fool_mech_and_zero_plan_slots(tmp_path: Path) -> None:
    from sts2_rl.spirenet_coop_finetune import prepare_seed_checkpoint_and_config

    run_dir = tmp_path / "u_fast"
    (run_dir / "ckpt").mkdir(parents=True)
    (run_dir / "ckpt" / "seed_init.pt").write_bytes(b"placeholder")
    # spire.train strips false/zero model defaults (fool_mech=False, plan_slots=0) from config.json.
    (run_dir / "config.json").write_text(json.dumps({
        "model": {"structured_obs": True, "public_inputs_v2": True, "calc6_inputs": True,
                  "coop_control_v1": True, "coop_control_v2": True, "random_ban_input": True},
        "actor": {"reset_flags": 134216475},
    }), encoding="utf-8")
    cfg_path, _ = prepare_seed_checkpoint_and_config(
        init_checkpoint=tmp_path / "unused.pt",
        run_name="u_fast",
        run_root=tmp_path,
        ascension=10,
        profile_name="full_2p_universal_wsl",
        lr=2.0e-5,
        max_updates=None,
        duration_s=None,
        seed=7,
    )
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert cfg["model"]["fool_mech"] is False
    assert cfg["model"]["plan_slots"] == 0
    assert cfg["model"]["random_ban_input"] is True



def test_preset_mixing_and_dot_overrides_strict_validation(tmp_path: Path) -> None:
    cfg = build_coop_config(
        run_name="test_mix",
        run_root=tmp_path,
        ascension=10,
        profile_name="full_2p",
        lr=2.5e-5,
        max_updates=100,
        duration_s=None,
        use_fool_mech=True,
        plan_slots=1,
        structured_obs=True,
        public_inputs_v2=True,
        reset_flags=134216475,
        seed=9,
        v22_shared=True,
        hw_preset="rtx5070_4p_v22",
        reward_preset="a10_win_polish",
        policy_preset="4p_v22_a10",
        overrides=["ppo.lr=1.5e-5", "hard_case.p_hard=0.28", "ppo.combat_temperature=0.93"],
    )
    assert cfg["hosts"]["envs_per_actor"] == 44
    assert cfg["learner"]["micro_tokens"] == 8192
    assert cfg["ppo"]["shaping_fade_updates"] == 1
    assert cfg["ppo"]["lr"] == pytest.approx(1.5e-5)
    assert cfg["hard_case"]["p_hard"] == pytest.approx(0.28)
    assert cfg["ppo"]["combat_temperature"] == pytest.approx(0.93)

    # Typo or disallowed root must raise immediately
    with pytest.raises(ValueError):
        apply_dot_overrides(cfg, ["unknown_root.foo=1"])
    with pytest.raises(KeyError):
        apply_dot_overrides(cfg, ["ppo.nonexistent_param=1"])


def test_write_run_manifest_and_config_history(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_a"
    cfg = {"ppo": {"lr": 2e-5, "combat_temperature": 0.95}, "hard_case": {"p_hard": 0.12}, "rewards": {"win": 1.0}}
    mpath = write_run_manifest(
        run_dir,
        cfg=cfg,
        presets={"profile": "full_2p", "hardware": "rtx5070_2p", "rewards": "a10_2p_ramp", "policy": "2p_a10"},
        init_checkpoint=tmp_path / "best.pt",
        overrides=["ppo.lr=2e-5"],
        v22_graft=True,
    )
    assert mpath.is_file()
    m = json.loads(mpath.read_text(encoding="utf-8"))
    assert m["config_hash"] == config_sha256(cfg)
    assert m["v22_graft"] is True
    hist = (run_dir / "config_history.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(hist) == 1
    assert json.loads(hist[0])["config_hash"] == m["config_hash"]


def test_run_manifest_keeps_every_config_and_uncommitted_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    presets = {"profile": "lite"}

    def write(p_hard: float) -> dict:
        cfg = {"hard_case": {"p_hard": p_hard}}
        path = write_run_manifest(
            tmp_path, cfg=cfg, presets=presets, init_checkpoint=None, overrides=[], v22_graft=False
        )
        return json.loads(path.read_text(encoding="utf-8"))

    monkeypatch.setattr(coop_config, "_git_diff", lambda: b"-old\n+new\n")
    first = write(0.1)
    monkeypatch.setattr(coop_config, "_git_diff", lambda: b"")
    second = write(0.2)

    saved = [json.loads((tmp_path / m["config_snapshot"]).read_text(encoding="utf-8")) for m in (first, second)]
    assert [cfg["hard_case"]["p_hard"] for cfg in saved] == [0.1, 0.2]
    assert (tmp_path / first["git_diff"]).read_bytes() == b"-old\n+new\n"
    assert second["git_diff"] == ""


def test_universal_wsl_profile_sets_vram_cap_actor_graph_limit_and_retired_distil(tmp_path: Path) -> None:
    cfg = build_coop_config(
        run_name="test_u_wsl",
        run_root=tmp_path,
        ascension=10,
        profile_name="full_universal_wsl",
        lr=8.0e-6,
        max_updates=100,
        duration_s=None,
        use_fool_mech=True,
        plan_slots=0,
        structured_obs=True,
        public_inputs_v2=True,
        reset_flags=134216475,
        seed=7,
        random_ban_input=True,
        v22_shared=True,
    )
    assert cfg["hosts"]["envs_per_actor"] == 48
    assert cfg["actor"]["max_graphs"] == 64
    assert cfg["learner"]["cuda_mem_fraction"] == pytest.approx(0.80)
    assert cfg["learner"]["ring_capacity_samples"] == 65536
    assert cfg["ppo"]["seat_distil_coef"] == pytest.approx(0.0)
    assert cfg["ppo"]["seat_distil_dir"] == ""
    assert cfg["hard_case"]["fork_floor_min"] == 30

