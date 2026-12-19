"""Windows-native deterministic mid-run checkpoint replay bank (SpireNet midrun_fork counterpart).

Because Windows lacks POSIX ``fork(2)``, this module captures safe out-of-combat Act 2/3
decision checkpoints as compact ``(seed, character, ascension, action_prefix, floor)``
records strictly within ``SeedDomain.TRAINING``. Replaying a checkpoint fast-forwards a
worker deterministically through ``action_prefix`` so the policy resumes directly at the
high-stakes mid/late-game decision point.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from .observation import ScreenKind
from .seeds import SeedDomain, SeedDomainError, domain_of

SAFE_CHECKPOINT_SCREENS = frozenset(
    (
        int(ScreenKind.MAP),
        int(ScreenKind.SHOP),
        int(ScreenKind.REST_SITE),
        int(ScreenKind.REWARD),
    )
)


@dataclass(frozen=True)
class MidRunCheckpoint:
    seed: int
    character: str
    ascension: int
    floor: int
    action_prefix: tuple[int, ...]
    source: str = "loss"  # "loss" | "rare_win"


class MidRunPrefixBank:
    """Bounded FIFO bank of deterministic mid-run checkpoints strictly in SeedDomain.TRAINING."""

    def __init__(
        self,
        *,
        max_entries: int = 128,
        min_floor: int = 16,
        max_replays: int = 3,
    ) -> None:
        self.max_entries = max(1, int(max_entries))
        self.min_floor = max(1, int(min_floor))
        self.max_replays = max(1, int(max_replays))
        # (seed, floor) -> (MidRunCheckpoint, remaining_replays)
        self._bank: dict[tuple[int, int], tuple[MidRunCheckpoint, int]] = {}
        self._total_replays: int = 0

    def commit(self, checkpoint: MidRunCheckpoint) -> bool:
        if domain_of(checkpoint.seed) != SeedDomain.TRAINING:
            raise SeedDomainError(
                f"refusing non-training seed {checkpoint.seed} in MidRunPrefixBank"
            )
        if checkpoint.floor < self.min_floor or not checkpoint.action_prefix:
            return False
        key = (checkpoint.seed, checkpoint.floor)
        if key not in self._bank and len(self._bank) >= self.max_entries:
            oldest = next(iter(self._bank))
            del self._bank[oldest]
        self._bank[key] = (checkpoint, self.max_replays)
        return True

    def sample(self, rng: random.Random | None = None) -> MidRunCheckpoint | None:
        if not self._bank:
            return None
        r = rng or random
        keys = list(self._bank.keys())
        weights = [float(max(1, self._bank[k][0].floor - self.min_floor + 1)) for k in keys]
        chosen_key = r.choices(keys, weights=weights, k=1)[0]
        cp, rem = self._bank[chosen_key]
        if rem <= 1:
            del self._bank[chosen_key]
        else:
            self._bank[chosen_key] = (cp, rem - 1)
        self._total_replays += 1
        return cp

    def __len__(self) -> int:
        return len(self._bank)

    @property
    def total_replays(self) -> int:
        return self._total_replays


def fast_forward_worker(worker: Any, checkpoint: MidRunCheckpoint) -> Any:
    """Deterministically fast-forward ``worker`` to the exact checkpoint state via action_prefix."""
    if domain_of(checkpoint.seed) != SeedDomain.TRAINING:
        raise SeedDomainError(f"refusing non-training seed {checkpoint.seed}")
    trans = worker.reset(
        seed=str(checkpoint.seed),
        character=checkpoint.character,
        ascension=checkpoint.ascension,
    )
    for aid in checkpoint.action_prefix:
        if trans.is_run_over:
            break
        if not bool(trans.action_mask[aid]):
            break
        trans = worker.step(int(aid))
    return trans


__all__ = [
    "MidRunCheckpoint",
    "MidRunPrefixBank",
    "SAFE_CHECKPOINT_SCREENS",
    "fast_forward_worker",
]
