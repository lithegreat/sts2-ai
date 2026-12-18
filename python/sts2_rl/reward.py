"""Full-run fair-play reward shaping and episode progress tracking.

All reward signals are computed strictly from observable Transition state deltas
without accessing any hidden game state.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from .env_client import Transition
from .observation import RunOutcome, ScreenKind


@dataclass(frozen=True)
class RewardConfig:
    victory_reward: float = 30.0
    defeat_penalty: float = -1.0
    abandoned_penalty: float = -2.0
    floor_advance_reward: float = 1.5
    act_advance_bonus: float = 6.0
    combat_clear_reward: float = 1.0
    enemy_kill_reward: float = 0.20
    enemy_damage_coef: float = 0.006
    enemy_damage_cap: int = 200
    hp_loss_ratio_coef: float = -1.5
    hp_gain_ratio_coef: float = 0.5
    max_hp_gain_coef: float = 0.02
    gold_gain_coef: float = 0.001
    step_penalty: float = -0.002
    stall_penalty: float = -8.0
    max_steps_per_episode: int = 2000
    max_identical_state_streak: int = 20
    max_noncombat_screen_steps: int = 25
    max_cycle_hits: int = 6


@dataclass(frozen=True)
class EpisodeSummary:
    worker_id: int
    seed: int
    character: str
    ascension: int
    outcome: RunOutcome
    truncated: bool
    stalled: bool
    total_reward: float
    steps: int
    final_floor: int
    final_act: int
    final_hp: int
    final_max_hp: int
    final_gold: int
    combats_cleared: int
    last_screen: ScreenKind


@dataclass(frozen=True)
class StepRewardResult:
    reward: float
    terminated: bool
    truncated: bool
    stalled: bool
    combat_cleared: bool


class EpisodeTracker:
    """Tracks per-worker episode statistics and computes step-level shaped rewards."""

    def __init__(self, worker_id: int, config: RewardConfig | None = None) -> None:
        self.worker_id = worker_id
        self.config = config or RewardConfig()
        self.seed: int = 0
        self.character: str = "IRONCLAD"
        self.ascension: int = 10
        self.prev: Transition | None = None
        self.steps: int = 0
        self.total_reward: float = 0.0
        self.combats_cleared: int = 0
        self.identical_streak: int = 0
        self.noncombat_screen_steps: int = 0
        self.cycle_hits: int = 0
        self._recent_frames: deque[bytes] = deque(maxlen=6)
        self.max_floor_seen: int = 0
        self.max_act_seen: int = 0

    def reset(
        self,
        initial: Transition,
        *,
        seed: int,
        character: str,
        ascension: int,
    ) -> None:
        self.seed = seed
        self.character = character
        self.ascension = ascension
        self.prev = initial
        self.steps = 0
        self.total_reward = 0.0
        self.combats_cleared = 0
        self.identical_streak = 0
        self.noncombat_screen_steps = 0
        self.cycle_hits = 0
        self._recent_frames.clear()
        self._recent_frames.append(initial.obs_frame)
        self.max_floor_seen = initial.total_floor
        self.max_act_seen = (
            initial.act_index
            if initial.observation is None
            else initial.observation.summary.act_index
        )

    def step(self, curr: Transition) -> StepRewardResult:
        if self.prev is None:
            raise RuntimeError("EpisodeTracker.reset() must be called before step()")

        prev = self.prev
        cfg = self.config
        self.steps += 1

        if curr.obs_frame == prev.obs_frame and not curr.is_run_over:
            self.identical_streak += 1
        else:
            self.identical_streak = 0

        # Detect A<->B toggle loops and prolonged stalling on non-combat menus (e.g. CARD_SELECT).
        if (
            not curr.is_run_over
            and curr.screen_kind != ScreenKind.COMBAT
            and curr.screen_kind == prev.screen_kind
            and curr.total_floor == prev.total_floor
        ):
            self.noncombat_screen_steps += 1
            if curr.obs_frame in self._recent_frames:
                self.cycle_hits += 1
            else:
                self.cycle_hits = max(0, self.cycle_hits - 1)
        else:
            self.noncombat_screen_steps = 0
            self.cycle_hits = 0
            if curr.screen_kind != prev.screen_kind or curr.total_floor != prev.total_floor:
                self._recent_frames.clear()
        self._recent_frames.append(curr.obs_frame)

        reward = cfg.step_penalty
        combat_cleared = False

        # Floor & act progression (monotonic watermarks prevent double-counting).
        if curr.total_floor > self.max_floor_seen:
            reward += cfg.floor_advance_reward * (curr.total_floor - self.max_floor_seen)
            self.max_floor_seen = curr.total_floor

        curr_act = (
            curr.act_index
            if curr.observation is None
            else curr.observation.summary.act_index
        )
        if curr_act > self.max_act_seen:
            reward += cfg.act_advance_bonus * (curr_act - self.max_act_seen)
            self.max_act_seen = curr_act

        # Combat shaping (same combat instance: both in combat on same floor).
        if prev.in_combat and curr.in_combat and curr.total_floor == prev.total_floor:
            damage_dealt = prev.total_enemy_hp - curr.total_enemy_hp
            if damage_dealt > 0:
                reward += cfg.enemy_damage_coef * min(damage_dealt, cfg.enemy_damage_cap)
            enemies_killed = prev.alive_enemies - curr.alive_enemies
            if enemies_killed > 0:
                reward += cfg.enemy_kill_reward * enemies_killed
        elif prev.in_combat and not curr.in_combat and curr.outcome not in (
            RunOutcome.DEFEAT,
            RunOutcome.ABANDONED,
        ):
            combat_cleared = True
            self.combats_cleared += 1
            reward += cfg.combat_clear_reward

        # HP preservation (scale-invariant across characters).
        prev_ratio = prev.hp / max(prev.max_hp, 1)
        curr_ratio = curr.hp / max(curr.max_hp, 1)
        delta_ratio = curr_ratio - prev_ratio
        if delta_ratio < 0.0:
            reward += cfg.hp_loss_ratio_coef * (-delta_ratio)
        elif delta_ratio > 0.0:
            reward += cfg.hp_gain_ratio_coef * delta_ratio

        if curr.max_hp > prev.max_hp:
            reward += cfg.max_hp_gain_coef * (curr.max_hp - prev.max_hp)

        # Gold gain (spending gold is neutral).
        if curr.gold > prev.gold:
            reward += cfg.gold_gain_coef * (curr.gold - prev.gold)

        # Terminal outcomes.
        terminated = bool(curr.is_run_over)
        if terminated:
            if curr.outcome == RunOutcome.VICTORY:
                reward += cfg.victory_reward
            elif curr.outcome == RunOutcome.DEFEAT:
                reward += cfg.defeat_penalty
            elif curr.outcome == RunOutcome.ABANDONED:
                reward += cfg.abandoned_penalty

        stalled = (not terminated) and (
            self.identical_streak >= cfg.max_identical_state_streak
            or self.noncombat_screen_steps >= cfg.max_noncombat_screen_steps
            or self.cycle_hits >= cfg.max_cycle_hits
        )
        truncated = (not terminated) and (
            stalled or self.steps >= cfg.max_steps_per_episode
        )
        if stalled:
            reward += cfg.stall_penalty

        self.total_reward += reward
        self.prev = curr

        return StepRewardResult(
            reward=reward,
            terminated=terminated,
            truncated=truncated,
            stalled=stalled,
            combat_cleared=combat_cleared,
        )

    def build_summary(self, *, truncated: bool, stalled: bool) -> EpisodeSummary:
        assert self.prev is not None
        last = self.prev
        return EpisodeSummary(
            worker_id=self.worker_id,
            seed=self.seed,
            character=self.character,
            ascension=self.ascension,
            outcome=last.outcome,
            truncated=truncated,
            stalled=stalled,
            total_reward=self.total_reward,
            steps=self.steps,
            final_floor=max(self.max_floor_seen, last.total_floor),
            final_act=max(
                self.max_act_seen,
                last.act_index if last.observation is None else last.observation.summary.act_index,
            ),
            final_hp=last.hp,
            final_max_hp=last.max_hp,
            final_gold=last.gold,
            combats_cleared=self.combats_cleared,
            last_screen=last.screen_kind,
        )


__all__ = [
    "EpisodeSummary",
    "EpisodeTracker",
    "RewardConfig",
    "StepRewardResult",
]
