"""Physical seed-domain isolation for training versus evaluation runs."""

from __future__ import annotations

from collections import Counter, deque
from enum import IntEnum
import math
from typing import Sequence

DOMAIN_BIT = 1 << 31
MAX_SEED_INDEX = DOMAIN_BIT - 1
MAX_SEED = 0xFFFFFFFF
DEFAULT_EVALUATION_SET_SIZE = 256
DEV_PANEL_START = 0
BLIND_PANEL_START = 1_000_000
MAX_DEV_PANEL_SIZE = BLIND_PANEL_START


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


def dev_panel_seeds(count: int = 1000) -> tuple[int, ...]:
    """Fixed development-monitoring evaluation panel strictly inside SeedDomain.EVALUATION."""
    if count > MAX_DEV_PANEL_SIZE:
        raise SeedDomainError(f"dev panel size {count} exceeds boundary {MAX_DEV_PANEL_SIZE}")
    return _manifest(SeedDomain.EVALUATION, DEV_PANEL_START, count)


def blind_panel_seeds(count: int = 1000) -> tuple[int, ...]:
    """Disjoint blind holdout evaluation panel strictly inside SeedDomain.EVALUATION."""
    return _manifest(SeedDomain.EVALUATION, BLIND_PANEL_START, count)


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


class PrioritizedTrainingSeedSampler:
    """Curriculum seed scheduler strictly within SeedDomain.TRAINING.

    Replays recent near-miss high-floor defeat seeds (capped per seed to prevent
    memorization) alongside fresh unseen training seeds to concentrate gradient
    updates on late Act 1 / Boss / Act 2+ decisions.
    """

    def __init__(
        self,
        *,
        hard_seed_prob: float = 0.25,
        hard_floor_threshold: int = 14,
        rare_seed_prob: float = 0.0,
        rare_top_frac: float = 0.25,
        max_pool_size: int = 128,
        min_pool_size: int = 8,
        max_replays_per_seed: int = 3,
        prevalence_window: int = 200,
    ) -> None:
        if not 0.0 <= hard_seed_prob <= 0.9:
            raise ValueError("hard_seed_prob must be in [0, 0.9]")
        if not 0.0 <= rare_seed_prob <= 0.5:
            raise ValueError("rare_seed_prob must be in [0, 0.5]")
        if hard_seed_prob + rare_seed_prob > 0.95:
            raise ValueError("hard_seed_prob + rare_seed_prob must be <= 0.95")
        self.hard_seed_prob = float(hard_seed_prob)
        self.hard_floor_threshold = int(hard_floor_threshold)
        self.rare_seed_prob = float(rare_seed_prob)
        self.rare_top_frac = max(0.05, min(0.95, float(rare_top_frac)))
        self.max_pool_size = max(1, int(max_pool_size))
        self.min_pool_size = max(1, int(min_pool_size))
        self.max_replays_per_seed = max(1, int(max_replays_per_seed))
        # seed -> (character, weight, remaining_replays)
        self._pool: dict[int, tuple[str, float, int]] = {}
        self._rare_pool: dict[int, tuple[str, float, int]] = {}
        self._replay_count: int = 0
        self._rare_replay_count: int = 0
        # Sliding prevalence window of unique item IDs (cards + relics) across normal episodes.
        self._item_window: deque[frozenset[int]] = deque(maxlen=max(20, int(prevalence_window)))
        self._item_counts: Counter[int] = Counter()
        self._rarity_scores: deque[float] = deque(maxlen=max(20, int(prevalence_window)))

    def _update_prevalence_and_score(self, item_ids: Sequence[int]) -> float:
        unique = frozenset(int(x) for x in item_ids if int(x) > 1)
        if not unique:
            return 0.0
        n_before = len(self._item_window)
        if n_before > 0:
            score = sum(
                -math.log((self._item_counts.get(i, 0) + 1.0) / (n_before + 2.0)) for i in unique
            ) / len(unique)
        else:
            score = 0.0
        if len(self._item_window) == self._item_window.maxlen:
            evicted = self._item_window.popleft()
            for i in evicted:
                c = self._item_counts[i] - 1
                if c <= 0:
                    del self._item_counts[i]
                else:
                    self._item_counts[i] = c
        self._item_window.append(unique)
        for i in unique:
            self._item_counts[i] += 1
        return score

    def record_episode(
        self,
        *,
        seed: int,
        character: str,
        final_floor: int,
        is_victory: bool,
        stalled: bool,
        item_ids: Sequence[int] | None = None,
    ) -> None:
        if domain_of(seed) != SeedDomain.TRAINING:
            raise SeedDomainError(f"refusing non-training seed {seed} in prioritized sampler")
        rarity_score = 0.0
        if item_ids is not None and not stalled:
            rarity_score = self._update_prevalence_and_score(item_ids)

        if is_victory:
            self._pool.pop(seed, None)
            if (
                self.rare_seed_prob > 0.0
                and not stalled
                and rarity_score > 0.0
                and len(self._item_window) >= 8
            ):
                self._rarity_scores.append(rarity_score)
                ordered = sorted(self._rarity_scores)
                cutoff_idx = max(0, int((1.0 - self.rare_top_frac) * (len(ordered) - 1)))
                if rarity_score >= ordered[cutoff_idx]:
                    if seed not in self._rare_pool and len(self._rare_pool) >= self.max_pool_size:
                        oldest_key = next(iter(self._rare_pool))
                        del self._rare_pool[oldest_key]
                    self._rare_pool[seed] = (character, rarity_score, self.max_replays_per_seed)
            return

        if stalled or final_floor < self.hard_floor_threshold:
            return
        weight = float(max(1, final_floor - self.hard_floor_threshold + 1))
        if seed in self._pool:
            ch, old_w, rem = self._pool[seed]
            self._pool[seed] = (ch, max(old_w, weight), rem)
            return
        if len(self._pool) >= self.max_pool_size:
            oldest_key = next(iter(self._pool))
            del self._pool[oldest_key]
        self._pool[seed] = (character, weight, self.max_replays_per_seed)

    def _draw_from_pool(
        self, pool: dict[int, tuple[str, float, int]], rng: object
    ) -> tuple[int, str]:
        keys = list(pool.keys())
        weights = [pool[k][1] for k in keys]
        chosen = rng.choices(keys, weights=weights, k=1)[0]  # type: ignore[attr-defined]
        ch, w, rem = pool[chosen]
        if rem <= 1:
            del pool[chosen]
        else:
            pool[chosen] = (ch, w, rem - 1)
        return chosen, ch

    def sample_hard(self, rng: object) -> tuple[int, str] | None:
        """Return (seed, character) from hard-loss or rare-win pools, or None for a fresh seed."""
        r = rng.random()  # type: ignore[attr-defined]
        can_hard = self.hard_seed_prob > 0.0 and len(self._pool) >= self.min_pool_size
        can_rare = self.rare_seed_prob > 0.0 and len(self._rare_pool) >= max(2, self.min_pool_size // 2)
        if can_hard and r < self.hard_seed_prob:
            self._replay_count += 1
            return self._draw_from_pool(self._pool, rng)
        if can_rare and r < (self.hard_seed_prob + self.rare_seed_prob):
            self._rare_replay_count += 1
            return self._draw_from_pool(self._rare_pool, rng)
        return None

    @property
    def pool_size(self) -> int:
        return len(self._pool)

    @property
    def rare_pool_size(self) -> int:
        return len(self._rare_pool)

    @property
    def total_replays(self) -> int:
        return self._replay_count

    @property
    def total_rare_replays(self) -> int:
        return self._rare_replay_count
