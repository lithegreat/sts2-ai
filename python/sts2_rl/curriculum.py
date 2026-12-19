"""Automated Ascension Curriculum (SpireNet solo_curriculum style).

Tracks recent episode win rates per (character, ascension) and smoothly raises the
active ascension distribution once the highest mastered ascension reaches the win-rate
promotion threshold (default 15% over >=200 episodes).
"""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class AscensionCurriculumConfig:
    enabled: bool = False
    start_ascension: int = 0
    max_ascension: int = 10
    win_rate_threshold: float = 0.15
    min_episodes: int = 200
    window_size: int = 400

    def validate(self) -> None:
        if not 0 <= self.start_ascension <= self.max_ascension <= 10:
            raise ValueError("ascension bounds must satisfy 0 <= start <= max <= 10")
        if not 0.0 < self.win_rate_threshold <= 1.0:
            raise ValueError("win_rate_threshold must be in (0, 1]")
        if self.min_episodes <= 0 or self.window_size < self.min_episodes:
            raise ValueError("window_size must be >= min_episodes > 0")


class AscensionCurriculum:
    """Rolling per-(character, ascension) win-rate tracker and curriculum sampler."""

    def __init__(self, config: AscensionCurriculumConfig | None = None) -> None:
        self.config = config or AscensionCurriculumConfig()
        self.config.validate()
        self._history: dict[tuple[str, int], deque[int]] = {}
        self._a_star: dict[str, int] = {}

    def record(self, character: str, ascension: int, won: bool) -> int:
        """Record one completed episode outcome and return updated a* for character."""
        char = character.strip().upper()
        asc = max(0, min(self.config.max_ascension, int(ascension)))
        key = (char, asc)
        hist = self._history.get(key)
        if hist is None:
            hist = deque(maxlen=self.config.window_size)
            self._history[key] = hist
        hist.append(1 if won else 0)
        return self.recompute_a_star(char)

    def win_rate(self, character: str, ascension: int) -> tuple[float, int]:
        hist = self._history.get((character.strip().upper(), int(ascension)))
        if not hist:
            return 0.0, 0
        return sum(hist) / len(hist), len(hist)

    def is_mastered(self, character: str, ascension: int) -> bool:
        rate, n = self.win_rate(character, ascension)
        return n >= self.config.min_episodes and rate >= self.config.win_rate_threshold

    def recompute_a_star(self, character: str) -> int:
        char = character.strip().upper()
        best = self._a_star.get(char, self.config.start_ascension)
        for asc in range(self.config.max_ascension, -1, -1):
            rate, n = self.win_rate(char, asc)
            if n >= self.config.min_episodes and rate >= self.config.win_rate_threshold:
                best = max(best, asc)
                break
        self._a_star[char] = min(best, self.config.max_ascension)
        return self._a_star[char]

    def current_a_star(self, character: str) -> int:
        return self._a_star.get(character.strip().upper(), self.config.start_ascension)

    def summary(self, character: str) -> dict[str, Any]:
        char = character.strip().upper()
        a_star = self.current_a_star(char)
        frontier = a_star if (a_star == self.config.start_ascension and not self.is_mastered(char, a_star)) else min(self.config.max_ascension, a_star + 1)
        f_wr, f_n = self.win_rate(char, frontier)
        return {
            "a_star": a_star,
            "frontier_ascension": frontier,
            "frontier_win_rate": f_wr,
            "frontier_episodes": f_n,
            "start_mastered": self.is_mastered(char, self.config.start_ascension),
        }

    def sample_ascension(self, character: str, rng: random.Random | None = None) -> int:
        """Sample next episode ascension using SpireNet's curriculum mixture around a*.

        Before start_ascension itself reaches the mastery threshold, concentrates 75% on
        start_ascension (20% a*+1, 5% a*+2) to avoid wasting early rollouts on guaranteed
        Act-1 defeats at max_ascension. Once mastered (or a* > start_ascension), uses
        SpireNet's mixture: 30% a*+1, 20% a*+2, 20% a*, 10% a*-1, 10% max_ascension, 10% lower.
        """
        if not self.config.enabled:
            return self.config.max_ascension
        r = (rng or random).random()
        a = self.current_a_star(character)
        hi = self.config.max_ascension
        if a >= hi:
            return hi
        if a == self.config.start_ascension and not self.is_mastered(character, a):
            if r < 0.75:
                return a
            if r < 0.95:
                return min(hi, a + 1)
            return min(hi, a + 2)
        if r < 0.30:
            return min(hi, a + 1)
        if r < 0.50:
            return min(hi, a + 2)
        if r < 0.70:
            return a
        if r < 0.80:
            return max(0, a - 1)
        if r < 0.90:
            return hi
        low_hi = max(0, a - 2)
        return (rng or random).randint(0, low_hi)

    def state_dict(self) -> dict[str, Any]:
        return {
            "a_star": dict(self._a_star),
            "history": {f"{c}:{a}": list(q) for (c, a), q in self._history.items()},
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._a_star = {str(k): int(v) for k, v in state.get("a_star", {}).items()}
        self._history.clear()
        for key_str, vals in state.get("history", {}).items():
            char, asc_s = key_str.rsplit(":", 1)
            q: deque[int] = deque(maxlen=self.config.window_size)
            for v in vals[-self.config.window_size :]:
                q.append(1 if v else 0)
            self._history[(char, int(asc_s))] = q


__all__ = ["AscensionCurriculum", "AscensionCurriculumConfig"]
