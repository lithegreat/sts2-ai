"""Full-run fair-play reward shaping and episode progress tracking.

All reward signals are computed strictly from observable Transition state deltas
without accessing any hidden game state.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from .env_client import Transition
from .observation import MapNodeKind, NO_MAP_NODE, OptionKind, RunOutcome, ScreenKind


@dataclass(frozen=True)
class RewardConfig:
    victory_reward: float = 160.0
    defeat_penalty: float = -3.0
    abandoned_penalty: float = -4.0
    floor_advance_reward: float = 1.0
    act_advance_bonus: float = 18.0
    combat_clear_reward: float = 1.0
    elite_clear_reward: float = 0.0
    boss_clear_reward: float = 0.0
    enemy_kill_reward: float = 0.20
    enemy_damage_coef: float = 0.006
    enemy_damage_cap: int = 200
    hp_loss_ratio_coef: float = -0.9
    hp_gain_ratio_coef: float = 0.40
    potential_hp_shaping: bool = False
    potential_hp_coef: float = 0.1
    potential_gamma: float = 0.9985
    max_hp_gain_coef: float = 0.02
    gold_gain_coef: float = 0.006
    relic_gain_reward: float = 0.35
    potion_gain_reward: float = 0.12
    card_gain_base_reward: float = 0.16
    card_gain_baseline_deck: int = 10
    card_gain_soft_cap: int = 18
    card_upgrade_reward: float = 0.25
    skip_free_reward_penalty: float = -1.50
    step_penalty: float = -0.002
    stall_penalty: float = -8.0
    max_steps_per_episode: int = 2000
    max_identical_state_streak: int = 20
    max_noncombat_screen_steps: int = 40
    max_cycle_hits: int = 6
    shaping_scale: float = 1.0

    @classmethod
    def unbiased(cls, *, gamma: float = 0.9985, max_steps_per_episode: int = 2000) -> "RewardConfig":
        """SpireNet-calibrated unbiased reward with potential-based HP shaping (fits HL-Gauss [-0.5, 2.5])."""
        return cls(
            victory_reward=1.0,
            defeat_penalty=-0.1,
            abandoned_penalty=-0.1,
            floor_advance_reward=0.01,
            act_advance_bonus=0.0,
            combat_clear_reward=0.0,
            elite_clear_reward=0.02,
            boss_clear_reward=0.10,
            enemy_kill_reward=0.0,
            enemy_damage_coef=0.0,
            hp_loss_ratio_coef=0.0,
            hp_gain_ratio_coef=0.0,
            potential_hp_shaping=True,
            potential_hp_coef=0.10,
            potential_gamma=gamma,
            max_hp_gain_coef=0.0,
            gold_gain_coef=0.0,
            relic_gain_reward=0.0,
            potion_gain_reward=0.0,
            card_gain_base_reward=0.0,
            card_upgrade_reward=0.0,
            skip_free_reward_penalty=0.0,
            step_penalty=0.0,
            stall_penalty=-0.25,
            max_steps_per_episode=max_steps_per_episode,
        )


def _act_of(tr: Transition) -> int:
    return tr.act_index if tr.observation is None else tr.observation.summary.act_index


def _extract_telemetry(tr: Transition) -> tuple[int, int, int, int, bool]:
    """Return (deck_size, upgraded_count, relic_count, potion_count, has_unclaimed_free_reward)."""
    if tr.telemetry_present:
        return (tr.deck_size, tr.upgraded_count, tr.relic_count, tr.potion_count, tr.has_unclaimed_free_reward)
    obs = tr.observation
    if obs is None:
        return (0, 0, 0, 0, False)
    deck = obs.player.master_deck
    has_unclaimed_free = tr.screen_kind == ScreenKind.REWARD and any(
        o.enabled and o.option_kind in (OptionKind.GOLD_REWARD, OptionKind.RELIC_REWARD)
        for o in obs.choices.options
    )
    return (
        len(deck),
        sum(max(0, c.upgrade_level) for c in deck),
        len(obs.player.relics),
        sum(1 for p in obs.player.potion_slots if p.potion_id != 0),
        has_unclaimed_free,
    )


def _extract_context_id(tr: Transition) -> int:
    if tr.observation is not None:
        return int(tr.observation.summary.context_id)
    if tr.fast_features is not None and tr.fast_features.token_count > 0:
        return int(tr.fast_features.secondary_ids[0])
    return 0


def _current_map_node_kind(tr: Transition) -> MapNodeKind:
    if tr.observation is not None:
        m = tr.observation.map
        if m.current_node != NO_MAP_NODE and m.current_node < len(m.nodes):
            return m.nodes[m.current_node].kind
    if tr.fast_features is not None:
        ff = tr.fast_features
        # TOKEN_MAP_NODE = 13, IDX["map_is_current"] = 43, map subtype = 20 + MapNodeKind
        for i in range(ff.token_count):
            if int(ff.token_types[i]) == 13 and float(ff.token_features[i, 43]) > 0.5:
                kind_val = int(ff.subtype_ids[i]) - 20
                if 0 <= kind_val <= 8:
                    return MapNodeKind(kind_val)
    return MapNodeKind.UNKNOWN


@dataclass(frozen=True)
class EncounterRecord:
    encounter_id: int
    act_index: int
    floor: int
    hp_before: int
    hp_after: int
    max_hp: int
    hp_loss: int
    hp_loss_ratio: float
    steps: int
    cleared: bool
    died: bool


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
    encounters: tuple[EncounterRecord, ...] = ()
    free_rewards_skipped: int = 0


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
        self._shaping_scale: float = float(self.config.shaping_scale)
        self.seed = 0
        self.character = "IRONCLAD"
        self.ascension = 10
        self.prev: Transition | None = None
        self.steps = 0
        self.total_reward = 0.0
        self.combats_cleared = 0
        self.identical_streak = 0
        self.noncombat_screen_steps = 0
        self.cycle_hits = 0
        self._recent_frames: deque[bytes] = deque(maxlen=6)
        self.max_floor_seen = 0
        self.max_act_seen = 0
        self.max_deck_seen = 0
        self.max_upgrades_seen = 0
        self.max_relics_seen = 0
        self._last_potion_count = 0
        self._potion_reward_floor = -1
        self._prev_unclaimed_free_reward = False
        self._free_rewards_skipped = 0
        self._encounters: list[EncounterRecord] = []
        self._combat_active = False
        self._combat_context_id = 0
        self._combat_start_hp = 0
        self._combat_start_max_hp = 1
        self._combat_start_floor = 0
        self._combat_start_act = 0
        self._combat_steps = 0

    def set_shaping_scale(self, scale: float) -> None:
        self._shaping_scale = max(0.0, float(scale))

    def _begin_combat(self, tr: Transition, act_index: int) -> None:
        self._combat_active = True
        self._combat_context_id = _extract_context_id(tr)
        self._combat_start_hp = max(0, tr.hp)
        self._combat_start_max_hp = max(1, tr.max_hp)
        self._combat_start_floor = tr.total_floor
        self._combat_start_act = act_index
        self._combat_steps = 0

    def _close_combat(self, *, hp_after: int, cleared: bool, died: bool) -> None:
        if not self._combat_active:
            return
        after = max(0, hp_after)
        hp_loss = max(0, self._combat_start_hp - after)
        self._encounters.append(EncounterRecord(
            encounter_id=self._combat_context_id,
            act_index=self._combat_start_act,
            floor=self._combat_start_floor,
            hp_before=self._combat_start_hp,
            hp_after=after,
            max_hp=self._combat_start_max_hp,
            hp_loss=hp_loss,
            hp_loss_ratio=hp_loss / max(self._combat_start_max_hp, 1),
            steps=self._combat_steps,
            cleared=cleared,
            died=died,
        ))
        self._combat_active = False

    def reset(self, initial: Transition, *, seed: int, character: str, ascension: int) -> None:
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
        self.max_act_seen = _act_of(initial)
        deck_sz, upg_cnt, relic_cnt, pot_cnt, unclaimed_free = _extract_telemetry(initial)
        self.max_deck_seen = deck_sz
        self.max_upgrades_seen = upg_cnt
        self.max_relics_seen = relic_cnt
        self._last_potion_count = pot_cnt
        self._potion_reward_floor = -1
        self._prev_unclaimed_free_reward = unclaimed_free
        self._free_rewards_skipped = 0
        self._encounters.clear()
        self._combat_active = False
        if initial.in_combat:
            self._begin_combat(initial, self.max_act_seen)

    def _update_stall_counters(self, prev: Transition, curr: Transition) -> None:
        self.identical_streak = self.identical_streak + 1 if (curr.obs_frame == prev.obs_frame and not curr.is_run_over) else 0
        if (
            not curr.is_run_over
            and curr.screen_kind != ScreenKind.COMBAT
            and curr.screen_kind == prev.screen_kind
            and curr.total_floor == prev.total_floor
        ):
            self.noncombat_screen_steps += 1
            self.cycle_hits = self.cycle_hits + 1 if curr.obs_frame in self._recent_frames else max(0, self.cycle_hits - 1)
        else:
            self.noncombat_screen_steps = 0
            self.cycle_hits = 0
            if curr.screen_kind != prev.screen_kind or curr.total_floor != prev.total_floor:
                self._recent_frames.clear()
        self._recent_frames.append(curr.obs_frame)

    def _loot_shaping(self, prev: Transition, curr: Transition, prev_act: int, curr_act: int) -> float:
        cfg, shaping = self.config, self._shaping_scale
        curr_deck, curr_upg, curr_relics, curr_pots, curr_unclaimed_free = _extract_telemetry(curr)
        reward = 0.0

        # Penalize leaving REWARD while free Gold/Relic is unclaimed (skipping CardReward is never penalized).
        # If gold or relic count increased on this transition, the player claimed the final free reward and auto-proceeded.
        claimed_free_this_step = (curr.gold > prev.gold) or (curr_relics > self.max_relics_seen)
        if (
            not curr.is_run_over
            and prev.screen_kind == ScreenKind.REWARD
            and self._prev_unclaimed_free_reward
            and not claimed_free_this_step
            and (curr.screen_kind == ScreenKind.MAP or curr.total_floor > prev.total_floor or curr_act > prev_act)
        ):
            reward += cfg.skip_free_reward_penalty
            self._free_rewards_skipped += 1

        if curr_relics > self.max_relics_seen:
            reward += shaping * cfg.relic_gain_reward * (curr_relics - self.max_relics_seen)
            self.max_relics_seen = curr_relics
        if curr_upg > self.max_upgrades_seen:
            reward += shaping * cfg.card_upgrade_reward * (curr_upg - self.max_upgrades_seen)
            self.max_upgrades_seen = curr_upg
        if curr_deck > self.max_deck_seen:
            if cfg.card_gain_base_reward > 0.0 and cfg.card_gain_soft_cap > cfg.card_gain_baseline_deck:
                span = float(cfg.card_gain_soft_cap - cfg.card_gain_baseline_deck)
                for k in range(max(self.max_deck_seen + 1, cfg.card_gain_baseline_deck + 1), min(curr_deck, cfg.card_gain_soft_cap) + 1):
                    reward += shaping * cfg.card_gain_base_reward * ((cfg.card_gain_soft_cap - k + 1) / span)
            self.max_deck_seen = curr_deck
        if curr_pots > self._last_potion_count and curr.total_floor != self._potion_reward_floor:
            reward += shaping * cfg.potion_gain_reward
            self._potion_reward_floor = curr.total_floor
        self._last_potion_count = curr_pots
        self._prev_unclaimed_free_reward = curr_unclaimed_free
        return reward

    def _combat_shaping(self, prev: Transition, curr: Transition, prev_act: int, curr_act: int) -> tuple[float, bool]:
        cfg, shaping = self.config, self._shaping_scale
        reward = 0.0
        combat_cleared = False

        if not prev.in_combat and curr.in_combat:
            self._begin_combat(curr, curr_act)
        elif prev.in_combat and curr.in_combat and curr.total_floor == prev.total_floor:
            if not self._combat_active:
                self._begin_combat(prev, prev_act)
            self._combat_steps += 1
            if self._combat_context_id == 0:
                self._combat_context_id = _extract_context_id(curr)
            dmg = prev.total_enemy_hp - curr.total_enemy_hp
            if dmg > 0:
                reward += shaping * cfg.enemy_damage_coef * min(dmg, cfg.enemy_damage_cap)
            kills = prev.alive_enemies - curr.alive_enemies
            if kills > 0:
                reward += shaping * cfg.enemy_kill_reward * kills
        elif prev.in_combat and curr.in_combat:
            self._close_combat(hp_after=prev.hp, cleared=True, died=False)
            self._begin_combat(curr, curr_act)
        elif prev.in_combat and not curr.in_combat and curr.outcome not in (RunOutcome.DEFEAT, RunOutcome.ABANDONED):
            combat_cleared = True
            self.combats_cleared += 1
            reward += shaping * cfg.combat_clear_reward
            room_kind = _current_map_node_kind(prev)
            if room_kind == MapNodeKind.ELITE:
                reward += shaping * cfg.elite_clear_reward
            elif room_kind == MapNodeKind.BOSS:
                reward += shaping * cfg.boss_clear_reward
            self._combat_steps += 1
            self._close_combat(hp_after=curr.hp, cleared=True, died=False)
        return reward, combat_cleared

    def step(self, curr: Transition) -> StepRewardResult:
        if self.prev is None:
            raise RuntimeError("EpisodeTracker.reset() must be called before step()")

        prev, cfg, shaping = self.prev, self.config, self._shaping_scale
        self.steps += 1
        self._update_stall_counters(prev, curr)

        reward = cfg.step_penalty if (prev.in_combat or curr.in_combat) else 0.0
        if curr.total_floor > self.max_floor_seen:
            reward += shaping * cfg.floor_advance_reward * (curr.total_floor - self.max_floor_seen)
            self.max_floor_seen = curr.total_floor

        prev_act, curr_act = _act_of(prev), _act_of(curr)
        if curr_act > self.max_act_seen:
            act_mult = 1.5 if curr_act >= 2 else 1.0
            reward += shaping * cfg.act_advance_bonus * act_mult * (curr_act - self.max_act_seen)
            self.max_act_seen = curr_act

        reward += self._loot_shaping(prev, curr, prev_act, curr_act)
        combat_r, combat_cleared = self._combat_shaping(prev, curr, prev_act, curr_act)
        reward += combat_r

        prev_ratio = max(0.0, min(1.0, prev.hp / max(prev.max_hp, 1)))
        curr_ratio = max(0.0, min(1.0, curr.hp / max(curr.max_hp, 1)))
        if cfg.potential_hp_shaping:
            phi_curr = 0.0 if curr.is_run_over else (cfg.potential_hp_coef * curr_ratio)
            reward += cfg.potential_gamma * phi_curr - (cfg.potential_hp_coef * prev_ratio)
        else:
            delta_ratio = curr_ratio - prev_ratio
            reward += cfg.hp_loss_ratio_coef * (-delta_ratio) if delta_ratio < 0.0 else cfg.hp_gain_ratio_coef * delta_ratio

        if curr.max_hp > prev.max_hp:
            reward += shaping * cfg.max_hp_gain_coef * (curr.max_hp - prev.max_hp)
        if curr.gold > prev.gold:
            reward += shaping * cfg.gold_gain_coef * (curr.gold - prev.gold)

        terminated = bool(curr.is_run_over)
        if terminated:
            if curr.outcome == RunOutcome.VICTORY:
                reward += cfg.victory_reward
            elif curr.outcome == RunOutcome.DEFEAT:
                reward += cfg.defeat_penalty
                if self._combat_active:
                    self._combat_steps += 1
                    self._close_combat(hp_after=0, cleared=False, died=True)
            elif curr.outcome == RunOutcome.ABANDONED:
                reward += cfg.abandoned_penalty
                self._close_combat(hp_after=curr.hp, cleared=False, died=False)

        stalled = (not terminated) and (
            self.identical_streak >= cfg.max_identical_state_streak
            or self.noncombat_screen_steps >= cfg.max_noncombat_screen_steps
            or self.cycle_hits >= cfg.max_cycle_hits
        )
        truncated = (not terminated) and (stalled or self.steps >= cfg.max_steps_per_episode)
        if stalled:
            reward += cfg.stall_penalty

        self.total_reward += reward
        self.prev = curr
        return StepRewardResult(reward, terminated, truncated, stalled, combat_cleared)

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
            final_act=max(self.max_act_seen, _act_of(last)),
            final_hp=last.hp,
            final_max_hp=last.max_hp,
            final_gold=last.gold,
            combats_cleared=self.combats_cleared,
            last_screen=last.screen_kind,
            encounters=tuple(self._encounters),
            free_rewards_skipped=self._free_rewards_skipped,
        )


__all__ = [
    "EncounterRecord",
    "EpisodeSummary",
    "EpisodeTracker",
    "RewardConfig",
    "StepRewardResult",
]
