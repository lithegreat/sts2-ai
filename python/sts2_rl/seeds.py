"""Physical seed-domain isolation for training versus evaluation runs."""

from __future__ import annotations

from enum import IntEnum

DOMAIN_BIT = 1 << 31
MAX_SEED_INDEX = DOMAIN_BIT - 1
MAX_SEED = 0xFFFFFFFF
DEFAULT_EVALUATION_SET_SIZE = 256


class SeedDomainError(ValueError):
    """Raised when a seed or index crosses a domain boundary."""


class SeedDomain(IntEnum):
    TRAINING = 0
    EVALUATION = 1


def _validate_index(index: int) -> int:
    if isinstance(index, bool) or not isinstance(index, int):
        raise SeedDomainError("seed index must be an integer")
    if index < 0 or index > MAX_SEED_INDEX:
        raise SeedDomainError(f"seed index must be in [0, {MAX_SEED_INDEX}], got {index}")
    return index


def make_seed(domain: SeedDomain | int, index: int) -> int:
    if isinstance(domain, bool) or not isinstance(domain, int):
        raise SeedDomainError("seed domain must be 0 (training) or 1 (evaluation)")
    try:
        normalized_domain = SeedDomain(domain)
    except ValueError as exc:
        raise SeedDomainError(f"unknown seed domain: {domain}") from exc
    validated_index = _validate_index(index)
    high_bit = DOMAIN_BIT if normalized_domain == SeedDomain.EVALUATION else 0
    return high_bit | validated_index


def domain_of(seed: int) -> SeedDomain:
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 or seed > MAX_SEED:
        raise SeedDomainError(f"seed must be a uint32, got {seed!r}")
    return SeedDomain.EVALUATION if (seed & DOMAIN_BIT) else SeedDomain.TRAINING


def is_in_domain(seed: int, domain: SeedDomain | int) -> bool:
    try:
        expected = SeedDomain(domain)
    except (ValueError, TypeError) as exc:
        raise SeedDomainError(f"unknown seed domain: {domain}") from exc
    return domain_of(seed) == expected


def _manifest(domain: SeedDomain, start: int, count: int) -> tuple[int, ...]:
    if isinstance(start, bool) or not isinstance(start, int):
        raise SeedDomainError("seed start must be an integer")
    if isinstance(count, bool) or not isinstance(count, int):
        raise SeedDomainError("seed count must be an integer")
    if count < 0:
        raise SeedDomainError("seed count must be non-negative")
    if start < 0 or start > MAX_SEED_INDEX:
        raise SeedDomainError("seed start is outside the 31-bit index space")
    if count > 0 and start + count - 1 > MAX_SEED_INDEX:
        raise SeedDomainError("seed range crosses the domain boundary")
    return tuple(make_seed(domain, start + offset) for offset in range(count))


def training_seeds(count: int, start: int = 0) -> tuple[int, ...]:
    return _manifest(SeedDomain.TRAINING, start, count)


def evaluation_seeds(count: int = DEFAULT_EVALUATION_SET_SIZE, start: int = 0) -> tuple[int, ...]:
    return _manifest(SeedDomain.EVALUATION, start, count)


def assert_disjoint_manifests(training: tuple[int, ...] | list[int],
                              evaluation: tuple[int, ...] | list[int]) -> None:
    """Fail if any manifest entry is outside its domain or if they intersect."""
    overlap = set(training).intersection(evaluation)
    if overlap:
        raise SeedDomainError(f"training/evaluation seed manifests overlap: {sorted(overlap)[:4]}")

    for seed in training:
        if domain_of(seed) != SeedDomain.TRAINING:
            raise SeedDomainError(f"non-training seed in training manifest: {seed}")
    for seed in evaluation:
        if domain_of(seed) != SeedDomain.EVALUATION:
            raise SeedDomainError(f"non-evaluation seed in evaluation manifest: {seed}")
