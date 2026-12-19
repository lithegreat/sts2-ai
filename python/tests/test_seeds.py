from __future__ import annotations

import json
from pathlib import Path

import pytest

from sts2_rl.seeds import (
    DEFAULT_EVALUATION_SET_SIZE,
    DOMAIN_BIT,
    MAX_SEED,
    MAX_SEED_INDEX,
    SeedDomain,
    SeedDomainError,
    assert_disjoint_manifests,
    domain_of,
    evaluation_seeds,
    is_in_domain,
    make_seed,
    training_seeds,
)

ROOT = Path(__file__).resolve().parents[2]
SEED_SCHEMA = json.loads((ROOT / "schemas" / "seed_domains_v1.json").read_text(encoding="utf-8"))


def test_boundary_values_and_schema_alignment() -> None:
    assert DOMAIN_BIT == 0x80000000
    assert MAX_SEED_INDEX == 0x7FFFFFFF
    assert MAX_SEED == 0xFFFFFFFF
    assert make_seed(SeedDomain.TRAINING, 0) == 0
    assert make_seed(SeedDomain.TRAINING, MAX_SEED_INDEX) == 0x7FFFFFFF
    assert make_seed(SeedDomain.EVALUATION, 0) == 0x80000000
    assert make_seed(SeedDomain.EVALUATION, MAX_SEED_INDEX) == 0xFFFFFFFF

    domains = SEED_SCHEMA["domains"]
    assert domains["Training"]["seed_range"] == [0, 0x7FFFFFFF]
    assert domains["Evaluation"]["seed_range"] == [0x80000000, 0xFFFFFFFF]
    assert domains["Training"]["bit"] == 0
    assert domains["Evaluation"]["bit"] == 1
    assert SEED_SCHEMA["domain_bit"] == 31
    assert SEED_SCHEMA["seed_bits"] == 32
    assert SEED_SCHEMA["eval_set_size"] == DEFAULT_EVALUATION_SET_SIZE == 256


def test_domain_of_and_is_in_domain_agree_with_manifest() -> None:
    training = training_seeds(1024)
    evaluation = evaluation_seeds(1024)
    assert all(domain_of(seed) is SeedDomain.TRAINING for seed in training)
    assert all(domain_of(seed) is SeedDomain.EVALUATION for seed in evaluation)
    assert all(is_in_domain(seed, SeedDomain.TRAINING) for seed in training)
    assert all(is_in_domain(seed, 1) for seed in evaluation)
    assert is_in_domain(0x7FFFFFFF, SeedDomain.TRAINING)
    assert is_in_domain(0x80000000, SeedDomain.EVALUATION)


def test_training_and_evaluation_manifests_are_disjoint() -> None:
    training = training_seeds(4096)
    evaluation = evaluation_seeds()
    assert len(training) == 4096
    assert len(evaluation) == 256
    assert len(set(training)) == len(training)
    assert len(set(evaluation)) == len(evaluation)
    assert set(training).isdisjoint(evaluation)
    assert_disjoint_manifests(training, evaluation)


def test_manifest_offset_ranges_stay_in_domain() -> None:
    train_tail = training_seeds(3, start=MAX_SEED_INDEX - 2)
    eval_tail = evaluation_seeds(3, start=MAX_SEED_INDEX - 2)
    assert train_tail == (0x7FFFFFFD, 0x7FFFFFFE, 0x7FFFFFFF)
    assert eval_tail == (0xFFFFFFFD, 0xFFFFFFFE, 0xFFFFFFFF)
    assert set(train_tail).isdisjoint(eval_tail)


def test_invalid_seed_inputs_rejected() -> None:
    with pytest.raises(SeedDomainError):
        make_seed(SeedDomain.TRAINING, MAX_SEED_INDEX + 1)
    with pytest.raises(SeedDomainError):
        make_seed(SeedDomain.EVALUATION, -1)
    with pytest.raises(SeedDomainError):
        make_seed(2, 0)  # type: ignore[arg-type]
    with pytest.raises(SeedDomainError):
        make_seed(True, 0)  # type: ignore[arg-type]
    with pytest.raises(SeedDomainError):
        domain_of(-1)
    with pytest.raises(SeedDomainError):
        domain_of(1 << 32)
    with pytest.raises(SeedDomainError):
        domain_of(True)
    with pytest.raises(SeedDomainError):
        is_in_domain(0, 7)
    with pytest.raises(SeedDomainError):
        training_seeds(2, start=MAX_SEED_INDEX)
    with pytest.raises(SeedDomainError):
        training_seeds(-1)
    with pytest.raises(SeedDomainError):
        evaluation_seeds(1, start=-1)


def test_manifest_disjointness_guard_catches_contamination() -> None:
    with pytest.raises(SeedDomainError, match="non-evaluation seed"):
        assert_disjoint_manifests(training_seeds(4), (5,))
    with pytest.raises(SeedDomainError, match="non-training seed"):
        assert_disjoint_manifests((0x80000005,), evaluation_seeds(4))
    with pytest.raises(SeedDomainError, match="overlap"):
        assert_disjoint_manifests([1, 2], [2, 0x80000003])


def test_dev_and_blind_eval_panels_are_disjoint_and_in_eval_domain() -> None:
    from sts2_rl.seeds import blind_panel_seeds, dev_panel_seeds

    dev = dev_panel_seeds(1000)
    blind = blind_panel_seeds(1000)
    assert len(dev) == 1000 and len(blind) == 1000
    assert all(domain_of(s) is SeedDomain.EVALUATION for s in dev)
    assert all(domain_of(s) is SeedDomain.EVALUATION for s in blind)
    assert set(dev).isdisjoint(blind)
