"""Focused unit tests for runtime_overrides validation, zero-restart application, and closed-loop controllers."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sts2_rl.runtime_overrides import (
    KIND_ID_TO_NAME,
    RUNTIME_OVERRIDES_FILENAME,
    apply_actor_overrides,
    apply_learner_overrides,
    compute_closed_loop_overrides,
    validate_runtime_overrides,
    write_runtime_overrides,
)


def test_kind_id_to_name_matches_spire_schema() -> None:
    import sys
    from sts2_rl.spirenet_common import SPIRENET_PY

    if str(SPIRENET_PY) not in sys.path:
        sys.path.insert(0, str(SPIRENET_PY))
    from spire.schema import Kind

    assert KIND_ID_TO_NAME[int(Kind.MAP)] == "MAP"
    assert KIND_ID_TO_NAME[int(Kind.COMBAT)] == "COMBAT"
    assert KIND_ID_TO_NAME[int(Kind.CARD_REWARD)] == "CARD_REWARD"
    assert KIND_ID_TO_NAME[int(Kind.EVENT)] == "EVENT"
    assert KIND_ID_TO_NAME[int(Kind.SHOP)] == "SHOP"
    assert KIND_ID_TO_NAME[int(Kind.REST)] == "REST"
    assert int(Kind.EVENT) == 6 and int(Kind.REST) == 8


def test_validate_runtime_overrides_accepts_safe_and_rejects_unsafe() -> None:
    ok = validate_runtime_overrides(
        {
            "lr": 1.8e-5,
            "kl_lr_target": 0.006,
            "combat_temperature": 0.94,
            "ent_coef": 0.0012,
            "ent_coef_by_kind": [[1, 0.005], [5, 0.008]],
            "confident_tau": 0.95,
            "p_hard": 0.25,
            "max_replays": 3,
            "reason": "safe tweak",
        }
    )
    assert ok["lr"] == pytest.approx(1.8e-5)
    assert ok["max_replays"] == 3
    assert "reason" not in ok

    # Forbidden reward / architecture keys must be rejected
    with pytest.raises(ValueError, match="not allowed"):
        validate_runtime_overrides({"rewards": {"win": 2.0}})
    with pytest.raises(ValueError, match="not allowed"):
        validate_runtime_overrides({"gamma": 0.99})

    # Out-of-bounds values must be rejected
    with pytest.raises(ValueError, match="outside safe bounds"):
        validate_runtime_overrides({"lr": 1.0})
    with pytest.raises(ValueError, match="outside safe bounds"):
        validate_runtime_overrides({"combat_temperature": 3.0})
    with pytest.raises(ValueError, match="outside safe bounds"):
        validate_runtime_overrides({"ent_coef_by_kind": [[1, 0.9]]})


def test_write_runtime_overrides_merges_and_logs_audit(tmp_path: Path) -> None:
    write_runtime_overrides(tmp_path, {"lr": 2.0e-5, "p_hard": 0.15}, reason="step 1", update=100)
    payload = write_runtime_overrides(tmp_path, {"combat_temperature": 0.93}, reason="step 2", update=160)
    assert payload["lr"] == pytest.approx(2.0e-5)
    assert payload["p_hard"] == pytest.approx(0.15)
    assert payload["combat_temperature"] == pytest.approx(0.93)

    on_disk = json.loads((tmp_path / RUNTIME_OVERRIDES_FILENAME).read_text(encoding="utf-8"))
    assert on_disk["combat_temperature"] == pytest.approx(0.93)

    hist = [json.loads(ln) for ln in (tmp_path / "config_history.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(hist) == 2
    assert hist[1]["reason"] == "step 2"


def test_apply_learner_and_actor_overrides_preserves_cuda_graph_buffer_address() -> None:
    @dataclass(frozen=True)
    class FakePPO:
        lr: float = 2.5e-5
        kl_lr_target: float = 0.0065
        ent_coef: float = 1.5e-5
        ent_coef_by_kind: tuple[tuple[int, float], ...] = ((1, 0.004),)
        uniform_kl_by_kind: tuple[tuple[int, float], ...] = ((1, 0.0008),)

    ukl_buf = torch.zeros(16, dtype=torch.float32)
    orig_ptr = ukl_buf.data_ptr()
    learner = SimpleNamespace(
        cfg=FakePPO(),
        device=torch.device("cpu"),
        _ent_by_kind=np.full(16, 1.5e-5, dtype=np.float32),
        _uniform_kl=ukl_buf,
        confident_tau=0.95,
        confident_keep=0.20,
    )
    validated = validate_runtime_overrides(
        {
            "lr": 1.6e-5,
            "ent_coef_by_kind": [[1, 0.007], [5, 0.009]],
            "uniform_kl_by_kind": [[1, 0.0012]],
            "confident_tau": 0.96,
        }
    )
    diff = apply_learner_overrides(learner, validated)
    assert "lr" in diff and learner.cfg.lr == pytest.approx(1.6e-5)
    assert learner._ent_by_kind[5] == pytest.approx(0.009)
    assert learner.confident_tau == pytest.approx(0.96)
    # Critical: _uniform_kl must be updated in-place to keep captured CUDA graph addresses valid
    assert learner._uniform_kl.data_ptr() == orig_ptr
    assert float(learner._uniform_kl[1]) == pytest.approx(0.0012)

    @dataclass(frozen=True)
    class FakeHC:
        p_hard: float = 0.12
        max_replays: int = 2

    policy = SimpleNamespace(combat_temperature=0.96, _exploration=None)
    actor = SimpleNamespace(_hc=SimpleNamespace(cfg=FakeHC()))
    adiff = apply_actor_overrides(
        policy,
        actor,
        validate_runtime_overrides({"combat_temperature": 0.92, "p_hard": 0.25, "max_replays": 3}),
    )
    assert adiff["combat_temperature"] == [0.96, 0.92]
    assert policy.combat_temperature == pytest.approx(0.92)
    assert actor._hc.cfg.p_hard == pytest.approx(0.25)
    assert actor._hc.cfg.max_replays == 3


def test_closed_loop_controllers_cooldown_clamping_and_all_four_guards() -> None:
    # Respects cooldown
    patch_cd, _ = compute_closed_loop_overrides(
        recent_trains=[{"combat_nonargmax": 0.22}] * 5,
        recent_learners=[],
        current_params={"combat_temperature": 0.96},
        latest_update=120,
        last_tune_update=100,
        best_eval_wr=0.20,
        cooldown_updates=50,
    )
    assert patch_cd == {}

    # Triggers all 4 controllers cleanly when outside bounds
    hot_trains = [
        {
            "combat_nonargmax": 0.19,
            "entropy_by_kind": {"MAP": 0.02, "CARD_REWARD": 0.72, "REST": 0.20, "SHOP": 0.25, "EVENT": 0.20},
        }
    ] * 5
    low_kept_learners = [{"conf_taken": 7000, "conf_keep": 0.20, "samples": 16384}] * 5  # kept_ratio ~ 0.658 < 0.75
    patch, reasons = compute_closed_loop_overrides(
        recent_trains=hot_trains,
        recent_learners=low_kept_learners,
        current_params={
            "combat_temperature": 0.96,
            "ent_coef_by_kind": [[1, 0.004], [5, 0.008], [6, 0.003], [7, 0.004], [8, 0.004]],
            "confident_tau": 0.92,
            "confident_keep": 0.20,
            "p_hard": 0.12,
            "lr": 2.5e-5,
            "kl_lr_target": 0.0065,
        },
        latest_update=200,
        last_tune_update=100,
        best_eval_wr=0.60,
        cooldown_updates=50,
    )
    assert patch["combat_temperature"] == pytest.approx(0.95)
    ek_map = dict(patch["ent_coef_by_kind"])
    assert ek_map[1] > 0.004  # MAP unfrozen
    assert ek_map[5] < 0.008  # CARD_REWARD damped
    assert patch["confident_tau"] == pytest.approx(0.935)
    assert patch["p_hard"] == pytest.approx(0.30)
    assert patch["lr"] == pytest.approx(1.5e-5)
    assert patch["kl_lr_target"] == pytest.approx(0.0055)
    assert len(reasons) >= 6

    # When kept/samples is still low and confident_tau is already at its 0.97 cap, nudge confident_keep up
    low_kept_direct = [{"kept": 11000, "samples": 16400}] * 5  # kept_ratio = 0.671 < 0.75
    patch_keep, reasons_keep = compute_closed_loop_overrides(
        recent_trains=[{"combat_nonargmax": 0.10}] * 5,
        recent_learners=low_kept_direct,
        current_params={
            "combat_temperature": 0.90,
            "ent_coef_by_kind": [[1, 0.015], [5, 0.008], [6, 0.004], [7, 0.004], [8, 0.015]],
            "confident_tau": 0.97,
            "confident_keep": 0.35,
            "p_hard": 0.12,
            "lr": 1.8e-5,
            "kl_lr_target": 0.0065,
        },
        latest_update=250,
        last_tune_update=100,
        best_eval_wr=0.20,
        cooldown_updates=50,
    )
    assert "confident_tau" not in patch_keep
    assert patch_keep["confident_keep"] == pytest.approx(0.40)
    assert any("tau at cap" in r for r in reasons_keep)

    # When MAP/EVENT ent_coef is already at 0.015 cap and entropy is still frozen, escalate uniform_kl_by_kind;
    # and allow combat_temperature to step below 0.88 down to 0.84 when combat_nonargmax is still hot.
    frozen_trains = [
        {
            "combat_nonargmax": 0.175,
            "entropy_by_kind": {"MAP": 0.025, "EVENT": 0.018, "REST": 0.18, "SHOP": 0.40, "CARD_REWARD": 0.35},
        }
    ] * 5
    patch_uk, reasons_uk = compute_closed_loop_overrides(
        recent_trains=frozen_trains,
        recent_learners=[{"kept": 13000, "samples": 16400}] * 5,
        current_params={
            "combat_temperature": 0.88,
            "ent_coef_by_kind": [[1, 0.015], [5, 0.008], [6, 0.015], [7, 0.004], [8, 0.004]],
            "uniform_kl_by_kind": [[1, 0.0014], [2, 0.0002], [3, 0.0001], [5, 0.0014], [6, 0.0016], [7, 0.0006], [8, 0.0006]],
            "confident_tau": 0.97,
            "confident_keep": 0.55,
            "p_hard": 0.15,
            "lr": 1.8e-5,
            "kl_lr_target": 0.0065,
        },
        latest_update=300,
        last_tune_update=200,
        best_eval_wr=0.125,
        cooldown_updates=50,
    )
    assert patch_uk["combat_temperature"] == pytest.approx(0.87)
    uk_map = dict(patch_uk["uniform_kl_by_kind"])
    assert uk_map[1] > 0.0014
    assert uk_map[6] > 0.0016  # Kind.EVENT = 6, must NOT touch Kind.REST = 8
    assert uk_map[8] == pytest.approx(0.0006)
    assert any("uniform_kl" in r for r in reasons_uk)


def test_coop_control_lr_mult_override_and_shop_exploration_damping() -> None:
    @dataclass(frozen=True)
    class FakePPO:
        lr: float = 2.0e-5
        kl_lr_target: float = 0.0065
        ent_coef: float = 2.5e-4
        ent_coef_by_kind: tuple[tuple[int, float], ...] = ((1, 0.006),)
        uniform_kl_by_kind: tuple[tuple[int, float], ...] = ((1, 0.0018),)
        v22_shared_lr_mult: float = 1.5
        coop_control_lr_mult: float = 1.5
        role_control_lr_mult: float = 1.0

    g_v22 = {"v22_shared": True, "lr_mult": 1.5}
    g_cc = {"coop_control": True, "lr_mult": 1.5}
    g_rc = {"role_control": True, "lr_mult": 1.0}
    learner = SimpleNamespace(
        cfg=FakePPO(),
        device=torch.device("cpu"),
        _ent_by_kind=np.full(16, 2.5e-4, dtype=np.float32),
        _uniform_kl=torch.zeros(16, dtype=torch.float32),
        confident_tau=0.97,
        confident_keep=0.65,
        opt=SimpleNamespace(param_groups=[g_v22, g_cc, g_rc]),
    )
    diff = apply_learner_overrides(
        learner, validate_runtime_overrides({"coop_control_lr_mult": 3.5, "role_control_lr_mult": 3.0})
    )
    assert diff["coop_control_lr_mult"] == [1.5, 3.5]
    assert diff["role_control_lr_mult"] == [1.0, 3.0]
    assert g_cc["lr_mult"] == pytest.approx(3.5)
    assert g_rc["lr_mult"] == pytest.approx(3.0)
    assert g_v22["lr_mult"] == pytest.approx(1.5)  # decoupled!

    # Overheated SHOP with ent_coef already <= 0.003 must damp exploration_by_kind[7]
    hot_shop = [{"combat_nonargmax": 0.09, "entropy_by_kind": {"SHOP": 0.58}}] * 5
    patch, reasons = compute_closed_loop_overrides(
        recent_trains=hot_shop,
        recent_learners=[{"kept": 13000, "samples": 16400}] * 5,
        current_params={
            "combat_temperature": 0.87,
            "ent_coef_by_kind": [[1, 0.006], [5, 0.008], [6, 0.008], [7, 0.003], [8, 0.004]],
            "uniform_kl_by_kind": [[7, 0.0006]],
            "exploration_by_kind": [[1, 0.036], [5, 0.028], [6, 0.032], [7, 0.018], [8, 0.015]],
        },
        latest_update=400,
        last_tune_update=300,
        best_eval_wr=0.33,
        targets={"combat_nonargmax_range": [0.065, 0.11], "macro_entropy_ranges": {"7": [0.18, 0.50]}},
        cooldown_updates=50,
    )
    assert "exploration_by_kind" in patch
    assert dict(patch["exploration_by_kind"])[7] < 0.018
    assert any("exploration" in r for r in reasons)


def test_combat_temperature_steps_below_084_and_ignores_zero_env_rows() -> None:
    trains = [
        {"envs_alive": 0, "combat_nonargmax": None, "entropy_by_kind": {}},
        {"envs_alive": 56, "combat_nonargmax": 0.140, "entropy_by_kind": {"MAP": 0.15}},
        {"envs_alive": 0, "combat_nonargmax": None, "entropy_by_kind": {}},
        {"envs_alive": 56, "combat_nonargmax": 0.138, "entropy_by_kind": {"MAP": 0.15}},
        {"envs_alive": 56, "combat_nonargmax": 0.142, "entropy_by_kind": {"MAP": 0.15}},
    ]
    patch, reasons = compute_closed_loop_overrides(
        recent_trains=trains,
        recent_learners=[{"kept": 9500, "samples": 16384}] * 5,
        current_params={
            "combat_temperature": 0.84,
            "confident_tau": 0.93,
            "confident_keep": 0.30,
        },
        latest_update=1800,
        last_tune_update=1700,
        best_eval_wr=0.33,
        targets={"combat_nonargmax_range": [0.065, 0.105], "kept_ratio_range": [0.50, 0.65]},
        cooldown_updates=50,
    )
    assert patch["combat_temperature"] == pytest.approx(0.83)
    assert any("T 0.84->0.83" in r for r in reasons)


def test_combat_temperature_controller_uses_runtime_lower_bound() -> None:
    trains = [{"envs_alive": 56, "combat_nonargmax": 0.14}] * 5
    patch, _ = compute_closed_loop_overrides(
        recent_trains=trains,
        recent_learners=[],
        current_params={"combat_temperature": 0.70},
        latest_update=2100,
        last_tune_update=2000,
        best_eval_wr=0.25,
        targets={"combat_nonargmax_range": [0.065, 0.105]},
    )
    assert patch["combat_temperature"] == pytest.approx(0.69)


def test_seat_distil_auto_backoff_on_stall_empty_or_flat_kl() -> None:
    trains = [{"envs_alive": 48, "combat_nonargmax": 0.10}] * 5
    # 1. Slow distillation (>8s/step) steps seat_distil_every 4 -> 8
    slow_sd = [{"seat_distil": {"rows": 384, "kl": 0.16, "ms": 11500.0}}] * 8
    patch1, reasons1 = compute_closed_loop_overrides(
        recent_trains=trains,
        recent_learners=slow_sd,
        current_params={"combat_temperature": 0.72, "seat_distil_coef": 0.5, "seat_distil_every": 4},
        latest_update=400,
        last_tune_update=300,
        best_eval_wr=0.80,
        targets={"combat_nonargmax_range": [0.06, 0.14]},
    )
    assert patch1["seat_distil_every"] == 8
    assert any("seat_distil" in r for r in reasons1)

    # 2. Once seat_distil_every is at cap (16) and KL stays flat, halve seat_distil_coef
    flat_sd = [{"seat_distil": {"rows": 384, "kl": 0.165, "ms": 2000.0}}] * 16
    patch2, reasons2 = compute_closed_loop_overrides(
        recent_trains=trains,
        recent_learners=flat_sd,
        current_params={"combat_temperature": 0.72, "seat_distil_coef": 0.5, "seat_distil_every": 16},
        latest_update=500,
        last_tune_update=400,
        best_eval_wr=0.80,
        targets={"combat_nonargmax_range": [0.06, 0.14]},
    )
    assert patch2["seat_distil_coef"] == pytest.approx(0.25)
    assert any("kl_flat" in r for r in reasons2)


    floor_patch, _ = compute_closed_loop_overrides(
        recent_trains=trains,
        recent_learners=[],
        current_params={"combat_temperature": 0.55},
        latest_update=2200,
        last_tune_update=2100,
        best_eval_wr=0.25,
        targets={"combat_nonargmax_range": [0.065, 0.105]},
    )
    assert "combat_temperature" not in floor_patch


def test_seat_distil_v_coef_override_and_shop_uniform_kl_cooldown() -> None:
    @dataclass(frozen=True)
    class FakePPO:
        lr: float = 1.5e-5
        kl_lr_target: float = 0.0045
        ent_coef: float = 2.5e-4
        ent_coef_by_kind: tuple[tuple[int, float], ...] = ((7, 0.001),)
        uniform_kl_by_kind: tuple[tuple[int, float], ...] = ((7, 0.0015),)
        seat_distil_dir: str = "/tmp/teachers"
        seat_distil_coef: float = 0.5
        seat_distil_v_coef: float = 0.5
        seat_distil_rows: int = 256
        seat_distil_every: int = 4

    learner = SimpleNamespace(
        cfg=FakePPO(),
        device=torch.device("cpu"),
        _ent_by_kind=np.full(16, 2.5e-4, dtype=np.float32),
        _uniform_kl=torch.zeros(16, dtype=torch.float32),
        confident_tau=0.95,
        confident_keep=0.50,
    )
    diff = apply_learner_overrides(
        learner,
        validate_runtime_overrides({"seat_distil_v_coef": 0.0, "seat_distil_rows": 768, "seat_distil_every": 1}),
    )
    assert diff["seat_distil_v_coef"] == [0.5, 0.0]
    assert diff["seat_distil_rows"] == [256, 768]
    assert diff["seat_distil_every"] == [4, 1]
    assert learner.cfg.seat_distil_v_coef == pytest.approx(0.0)
    assert learner.cfg.seat_distil_rows == 768
    assert learner.cfg.seat_distil_every == 1

    # When SHOP ent_coef and exploration are already at floors, cool uniform_kl below 0.0015 down to 0.0005.
    hot_shop = [{"combat_nonargmax": 0.12, "entropy_by_kind": {"SHOP": 0.69}}] * 5
    patch, reasons = compute_closed_loop_overrides(
        recent_trains=hot_shop,
        recent_learners=[{"kept": 13000, "samples": 16400}] * 5,
        current_params={
            "combat_temperature": 0.65,
            "ent_coef_by_kind": [[7, 0.001]],
            "uniform_kl_by_kind": [[7, 0.0015]],
            "exploration_by_kind": [[7, 0.006]],
        },
        latest_update=1400,
        last_tune_update=1300,
        best_eval_wr=0.50,
        targets={"combat_nonargmax_range": [0.10, 0.20], "macro_entropy_ranges": {"7": [0.22, 0.65]}},
        cooldown_updates=50,
    )
    assert dict(patch["uniform_kl_by_kind"])[7] < 0.0015
    assert any("uniform_kl" in r for r in reasons)
