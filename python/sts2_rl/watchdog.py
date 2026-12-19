"""Continuous local-optimum detection, root-cause diagnosis, and closed-loop self-correction."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from .action_mask import END_TURN_OR_CONFIRM, SELECT_OPTION_START, SELECT_OPTION_SPAN
from .features import IDX as FEAT_IDX, FastFeatureBatch, FeatureBatch
from .observation import OptionKind, ScreenKind
from .vocab import VocabTable

_SELECT_OPTION_END = SELECT_OPTION_START + SELECT_OPTION_SPAN
_HP_RATIO_COL = FEAT_IDX["hp_ratio"]


@dataclass(frozen=True)
class RolloutDiversityStats:
    card_picks: int = 0
    card_skips: int = 0
    unique_cards_picked: int = 0
    top5_card_share: float = 0.0
    top5_cards: tuple[tuple[str, int], ...] = ()
    low_hp_rest_heals: int = 0
    low_hp_rest_smiths: int = 0
    low_hp_rest_other: int = 0


def compute_rollout_diversity(
    features: Sequence[FastFeatureBatch | FeatureBatch],
    actions: np.ndarray | Sequence[int],
    vocab: VocabTable | None = None,
) -> RolloutDiversityStats:
    """Measure card-pick diversity on REWARD screens and low-HP Heal vs Smith rates on REST_SITE."""
    picked_ids: Counter[int] = Counter()
    skips = 0
    low_hp_heals = 0
    low_hp_smiths = 0
    low_hp_other = 0
    reward_kind = int(ScreenKind.REWARD)
    rest_kind = int(ScreenKind.REST_SITE)
    card_opt_kind = int(OptionKind.CARD_REWARD)

    heal_id = -1
    smith_id = -1
    if vocab is not None:
        try:
            heal_id = vocab.get_id("REST_SITE_OPTION.HEAL_REST_SITE_OPTION")
            smith_id = vocab.get_id("REST_SITE_OPTION.SMITH_REST_SITE_OPTION")
        except Exception:
            heal_id = smith_id = -1

    for feat, act_raw in zip(features, actions):
        if feat.token_count <= 0:
            continue
        screen = int(feat.subtype_ids[0])
        act = int(act_raw)
        opt_indices = feat.option_token_indices
        subtypes = feat.subtype_ids
        primaries = feat.primary_ids
        tcount = feat.token_count

        if screen == reward_kind:
            if SELECT_OPTION_START <= act < _SELECT_OPTION_END:
                slot = act - SELECT_OPTION_START
                if slot < len(opt_indices):
                    ti = int(opt_indices[slot])
                    if 0 <= ti < tcount and int(subtypes[ti]) == card_opt_kind:
                        eid = int(primaries[ti])
                        if eid > 0:
                            picked_ids[eid] += 1
            elif act == END_TURN_OR_CONFIRM:
                for ti_raw in opt_indices:
                    ti = int(ti_raw)
                    if 0 <= ti < tcount and int(subtypes[ti]) == card_opt_kind:
                        skips += 1
                        break
        elif screen == rest_kind and SELECT_OPTION_START <= act < _SELECT_OPTION_END:
            hp_ratio = float(feat.token_features[0][_HP_RATIO_COL])
            if hp_ratio < 0.85:
                slot = act - SELECT_OPTION_START
                if slot < len(opt_indices):
                    ti = int(opt_indices[slot])
                    if 0 <= ti < tcount:
                        eid = int(primaries[ti])
                        if eid == heal_id and heal_id > 0:
                            low_hp_heals += 1
                        elif eid == smith_id and smith_id > 0:
                            low_hp_smiths += 1
                        elif eid > 0:
                            low_hp_other += 1

    total_picks = sum(picked_ids.values())
    if total_picks == 0:
        return RolloutDiversityStats(
            card_picks=0,
            card_skips=skips,
            low_hp_rest_heals=low_hp_heals,
            low_hp_rest_smiths=low_hp_smiths,
            low_hp_rest_other=low_hp_other,
        )

    top5 = picked_ids.most_common(5)
    top5_share = sum(c for _, c in top5) / float(total_picks) if total_picks >= 10 else 0.0

    def _name(eid: int) -> str:
        if vocab is not None:
            try:
                if 0 <= eid < len(vocab.entries):
                    return str(vocab.entries[eid])
            except Exception:
                pass
        return f"#{eid}"

    return RolloutDiversityStats(
        card_picks=total_picks,
        card_skips=skips,
        unique_cards_picked=len(picked_ids),
        top5_card_share=top5_share,
        top5_cards=tuple((_name(eid), int(cnt)) for eid, cnt in top5),
        low_hp_rest_heals=low_hp_heals,
        low_hp_rest_smiths=low_hp_smiths,
        low_hp_rest_other=low_hp_other,
    )


@dataclass(frozen=True)
class WatchdogConfig:
    enabled: bool = True
    warmup_updates: int = 20
    cooldown_updates: int = 15
    streak_threshold: int = 5
    critic_streak_threshold: int = 8
    plateau_patience: int = 40
    min_floor_gain: float = 0.8
    min_win_rate_gain: float = 0.015
    min_strategic_entropy: float = 0.22
    min_rest_entropy: float = 0.04
    min_reward_entropy: float = 0.18
    max_top5_card_share: float = 0.50
    min_unique_cards: int = 22
    min_picks_for_fixation: int = 50
    min_explained_variance: float = 0.45
    max_combat_entropy: float = 0.95
    max_strategic_entropy: float = 1.10
    card_ban_bounds: tuple[float, float] = (0.00, 0.28)
    strategic_temp_bounds: tuple[float, float] = (1.00, 1.20)
    strategic_ent_mult_bounds: tuple[float, float] = (1.5, 6.0)
    strategic_epsilon_bounds: tuple[float, float] = (0.00, 0.03)


@dataclass(frozen=True)
class WatchdogAction:
    diagnosis: str
    reason: str
    new_card_ban_prob: float | None = None
    new_strategic_temperature: float | None = None
    new_strategic_ent_mult: float | None = None
    new_strategic_epsilon: float | None = None
    new_hard_floor_threshold: int | None = None
    trigger_extra_ppg: bool = False
    lr_multiplier: float | None = None


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


class LocalOptimumWatchdog:
    """Continuously monitors per-screen entropy, deck diversity, critic EV, and progress plateaus.

    When a local-optimum signature persists past its streak threshold (and outside cooldown),
    returns a targeted WatchdogAction so train.py applies surgical live corrections without
    restarting workers or losing weights.
    """

    def __init__(self, config: WatchdogConfig | None = None) -> None:
        self.config = config or WatchdogConfig()
        self.best_floor: float = 0.0
        self.best_win_rate: float = 0.0
        self.best_eval_score: float = float("-inf")
        self.updates_since_progress: int = 0
        self.last_action_update: int = -10_000
        self.interventions: int = 0

        self._strategic_collapse_streak: int = 0
        self._deck_fixation_streak: int = 0
        self._critic_stagnation_streak: int = 0
        self._over_explore_streak: int = 0

    def observe_eval(self, update: int, *, eval_win_rate: float, eval_mean_floor: float) -> None:
        score = 100.0 * eval_win_rate + eval_mean_floor
        if score >= self.best_eval_score + self.config.min_floor_gain:
            self.best_eval_score = score
            self.updates_since_progress = 0

    def observe(
        self,
        update: int,
        *,
        mean_floor: float,
        win_rate: float,
        explained_variance: float,
        combat_entropy: float,
        strategic_entropy: float,
        reward_entropy: float,
        rest_entropy: float,
        diversity: RolloutDiversityStats,
        cur_card_ban_prob: float,
        cur_strategic_temp: float,
        cur_strategic_ent_mult: float,
        cur_hard_floor_threshold: int,
        cur_strategic_epsilon: float = 0.0,
    ) -> WatchdogAction | None:
        cfg = self.config
        if not cfg.enabled:
            return None

        # Track progress watermark.
        improved = False
        if mean_floor >= self.best_floor + cfg.min_floor_gain:
            self.best_floor = mean_floor
            improved = True
        if win_rate >= self.best_win_rate + cfg.min_win_rate_gain:
            self.best_win_rate = win_rate
            improved = True
        if improved:
            self.updates_since_progress = 0
        elif update >= cfg.warmup_updates:
            self.updates_since_progress += 1

        if update < cfg.warmup_updates:
            return None

        # Update consecutive diagnostic streaks.
        # Distinguish genuine broad strategic collapse from an isolated low-HP REST_SITE dip
        # so an already-healthy Map/Shop/Reward policy is never flooded with global noise.
        broad_strat_collapsed = (
            (strategic_entropy > 0.0 and strategic_entropy < cfg.min_strategic_entropy)
            or (
                reward_entropy > 0.0
                and reward_entropy < cfg.min_reward_entropy
                and (strategic_entropy <= 0.0 or strategic_entropy < 0.35)
            )
        )
        rest_only_collapsed = (
            not broad_strat_collapsed
            and rest_entropy > 0.0
            and rest_entropy < cfg.min_rest_entropy
        )
        self._strategic_collapse_streak = (
            self._strategic_collapse_streak + 1
            if (broad_strat_collapsed or rest_only_collapsed)
            else 0
        )

        deck_fixated = diversity.card_picks >= cfg.min_picks_for_fixation and (
            diversity.top5_card_share > cfg.max_top5_card_share
            or diversity.unique_cards_picked < cfg.min_unique_cards
        )
        self._deck_fixation_streak = self._deck_fixation_streak + 1 if deck_fixated else 0

        critic_weak = explained_variance < cfg.min_explained_variance
        self._critic_stagnation_streak = (
            self._critic_stagnation_streak + 1 if critic_weak else 0
        )

        floor_dropped = self.best_floor > 12.0 and mean_floor < (self.best_floor - 3.0)
        over_exploring = (combat_entropy > cfg.max_combat_entropy) or (
            strategic_entropy > cfg.max_strategic_entropy and floor_dropped
        )
        self._over_explore_streak = self._over_explore_streak + 1 if over_exploring else 0

        if (update - self.last_action_update) < cfg.cooldown_updates:
            return None

        # Priority 1: Strategic screen policy collapse.
        # - Broad collapse (overall strategic or reward entropy collapsed): gentle nudge within tight bounds.
        # - Isolated low-HP rest collapse while Map/Reward are healthy: only apply minimal REWARD/REST
        #   epsilon (<=0.02) without raising global strategic_temperature, and stop once capped.
        if self._strategic_collapse_streak >= cfg.streak_threshold:
            if broad_strat_collapsed:
                new_mult = _clamp(cur_strategic_ent_mult * 1.15, *cfg.strategic_ent_mult_bounds)
                new_temp = _clamp(cur_strategic_temp + 0.03, *cfg.strategic_temp_bounds)
                new_eps = _clamp(cur_strategic_epsilon + 0.01, *cfg.strategic_epsilon_bounds)
                if (
                    abs(new_mult - cur_strategic_ent_mult) > 1e-6
                    or abs(new_temp - cur_strategic_temp) > 1e-6
                    or abs(new_eps - cur_strategic_epsilon) > 1e-6
                ):
                    self._strategic_collapse_streak = 0
                    self.last_action_update = update
                    self.interventions += 1
                    return WatchdogAction(
                        diagnosis="STRATEGIC_COLLAPSE",
                        reason=(
                            f"strategic_ent={strategic_entropy:.3f} reward_ent={reward_entropy:.3f} "
                            f"rest_ent={rest_entropy:.3f} collapsed for {cfg.streak_threshold} updates"
                        ),
                        new_strategic_ent_mult=new_mult,
                        new_strategic_temperature=new_temp,
                        new_strategic_epsilon=new_eps,
                    )
            else:
                rest_eps_cap = min(0.02, cfg.strategic_epsilon_bounds[1])
                rest_mult_cap = min(4.5, cfg.strategic_ent_mult_bounds[1])
                new_eps = _clamp(cur_strategic_epsilon + 0.005, cfg.strategic_epsilon_bounds[0], rest_eps_cap)
                new_mult = _clamp(cur_strategic_ent_mult * 1.10, cfg.strategic_ent_mult_bounds[0], rest_mult_cap)
                if (
                    new_eps > cur_strategic_epsilon + 1e-6
                    or new_mult > cur_strategic_ent_mult + 1e-6
                ):
                    self._strategic_collapse_streak = 0
                    self.last_action_update = update
                    self.interventions += 1
                    return WatchdogAction(
                        diagnosis="REST_COLLAPSE",
                        reason=(
                            f"low-HP rest_ent={rest_entropy:.3f} collapsed for {cfg.streak_threshold} updates "
                            f"(strategic_ent={strategic_entropy:.3f}, reward_ent={reward_entropy:.3f} healthy)"
                        ),
                        new_strategic_ent_mult=new_mult if new_mult > cur_strategic_ent_mult + 1e-6 else None,
                        new_strategic_epsilon=new_eps if new_eps > cur_strategic_epsilon + 1e-6 else None,
                    )

        # Priority 2: Single-archetype deck fixation (e.g. forcing Anger / Setup Strike).
        if self._deck_fixation_streak >= cfg.streak_threshold:
            new_ban = _clamp(cur_card_ban_prob + 0.05, *cfg.card_ban_bounds)
            new_temp = _clamp(cur_strategic_temp + 0.04, *cfg.strategic_temp_bounds)
            top_desc = ", ".join(f"{name}({cnt})" for name, cnt in diversity.top5_cards)
            self._deck_fixation_streak = 0
            self.last_action_update = update
            self.interventions += 1
            return WatchdogAction(
                diagnosis="DECK_FIXATION",
                reason=(
                    f"top5_share={diversity.top5_card_share:.1%} unique={diversity.unique_cards_picked} "
                    f"over {diversity.card_picks} picks; top5=[{top_desc}]"
                ),
                new_card_ban_prob=new_ban,
                new_strategic_temperature=new_temp,
            )

        # Priority 3: Critic underfitting / high variance value predictions.
        if self._critic_stagnation_streak >= cfg.critic_streak_threshold:
            self._critic_stagnation_streak = 0
            self.last_action_update = update
            self.interventions += 1
            return WatchdogAction(
                diagnosis="CRITIC_STAGNATION",
                reason=(
                    f"explained_variance={explained_variance:.3f} < {cfg.min_explained_variance:.2f} "
                    f"for {cfg.critic_streak_threshold} updates; running extra PPG value phase"
                ),
                trigger_extra_ppg=True,
                lr_multiplier=0.90,
            )

        # Priority 4: Over-exploration guardrail (cool down so discovered archetypes consolidate).
        if self._over_explore_streak >= cfg.streak_threshold:
            new_temp = _clamp(cur_strategic_temp - 0.08, *cfg.strategic_temp_bounds)
            new_mult = _clamp(cur_strategic_ent_mult * 0.85, *cfg.strategic_ent_mult_bounds)
            new_ban = _clamp(cur_card_ban_prob - 0.05, *cfg.card_ban_bounds)
            new_eps = _clamp(cur_strategic_epsilon - 0.02, *cfg.strategic_epsilon_bounds)
            self._over_explore_streak = 0
            self.last_action_update = update
            self.interventions += 1
            return WatchdogAction(
                diagnosis="OVER_EXPLORATION",
                reason=(
                    f"combat_ent={combat_entropy:.3f} strategic_ent={strategic_entropy:.3f} "
                    f"mean_floor={mean_floor:.2f} (peak={self.best_floor:.2f}); cooling exploration to consolidate"
                ),
                new_strategic_temperature=new_temp,
                new_strategic_ent_mult=new_mult,
                new_card_ban_prob=new_ban,
                new_strategic_epsilon=new_eps,
            )

        # Priority 5: Long floor/win-rate plateau with nominally healthy entropy.
        if self.updates_since_progress >= cfg.plateau_patience:
            new_ban = _clamp(cur_card_ban_prob + 0.05, *cfg.card_ban_bounds)
            target_hard_floor = max(24, min(46, int(round(mean_floor + 10.0))))
            new_hard_floor = (
                target_hard_floor if target_hard_floor != cur_hard_floor_threshold else None
            )
            self.updates_since_progress = 0
            self.last_action_update = update
            self.interventions += 1
            return WatchdogAction(
                diagnosis="FLOOR_PLATEAU",
                reason=(
                    f"no >=+{cfg.min_floor_gain:.1f} floor or +{cfg.min_win_rate_gain*100:.1f}% win_rate gain "
                    f"in {cfg.plateau_patience} updates (best_floor={self.best_floor:.2f}, cur={mean_floor:.2f})"
                ),
                new_card_ban_prob=new_ban,
                new_hard_floor_threshold=new_hard_floor,
                lr_multiplier=1.20,
            )

        return None

    def state_dict(self) -> dict[str, Any]:
        return {
            "best_floor": self.best_floor,
            "best_win_rate": self.best_win_rate,
            "best_eval_score": self.best_eval_score,
            "updates_since_progress": self.updates_since_progress,
            "last_action_update": self.last_action_update,
            "interventions": self.interventions,
            "strategic_collapse_streak": self._strategic_collapse_streak,
            "deck_fixation_streak": self._deck_fixation_streak,
            "critic_stagnation_streak": self._critic_stagnation_streak,
            "over_explore_streak": self._over_explore_streak,
        }

    def load_state_dict(self, data: dict[str, Any]) -> None:
        self.best_floor = float(data.get("best_floor", 0.0))
        self.best_win_rate = float(data.get("best_win_rate", 0.0))
        self.best_eval_score = float(data.get("best_eval_score", float("-inf")))
        self.updates_since_progress = int(data.get("updates_since_progress", 0))
        self.last_action_update = int(data.get("last_action_update", -10_000))
        self.interventions = int(data.get("interventions", 0))
        self._strategic_collapse_streak = int(data.get("strategic_collapse_streak", 0))
        self._deck_fixation_streak = int(data.get("deck_fixation_streak", 0))
        self._critic_stagnation_streak = int(data.get("critic_stagnation_streak", 0))
        self._over_explore_streak = int(data.get("over_explore_streak", 0))
