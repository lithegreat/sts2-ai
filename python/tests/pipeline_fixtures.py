"""Shared mock worker and Transition builders for training pipeline tests."""

from __future__ import annotations

from dataclasses import replace

from sts2_rl.action_mask import action_mask_bytes, build_action_mask
from sts2_rl.env_client import Transition
from sts2_rl.observation import RunOutcome, ScreenKind, encode_observation
from fixture_support import create_visible_base


def _make_transition(
    *,
    hp: int = 80,
    max_hp: int = 80,
    gold: int = 99,
    total_floor: int = 1,
    act_index: int = 0,
    in_combat: bool = True,
    alive_enemies: int = 2,
    total_enemy_hp: int = 40,
    is_run_over: bool = False,
    outcome: RunOutcome = RunOutcome.NONE,
    screen_kind: ScreenKind = ScreenKind.COMBAT,
    turn_number: int = 1,
    deck_size: int = 10,
    upgraded_count: int = 0,
    relic_count: int = 1,
    potion_count: int = 0,
    has_unclaimed_free_reward: bool = False,
    telemetry_present: bool = True,
) -> Transition:
    base = create_visible_base()
    obs = replace(
        base,
        summary=replace(
            base.summary,
            screen_kind=screen_kind,
            act_index=act_index,
            total_floor=total_floor,
            run_outcome=outcome,
        ),
        player=replace(base.player, hp=hp, max_hp=max_hp, gold=gold),
        combat=replace(base.combat, turn_number=turn_number),
    )
    frame = encode_observation(obs)
    mask = build_action_mask(obs)
    mask_bytes = action_mask_bytes(mask)
    return Transition(
        observation=obs,
        obs_frame=frame,
        action_mask=mask,
        action_mask_bytes=mask_bytes,
        is_decision_ready=not is_run_over,
        is_run_over=is_run_over,
        in_combat=in_combat,
        non_interactive=True,
        outcome=outcome,
        screen_kind=screen_kind,
        hp=hp,
        max_hp=max_hp,
        gold=gold,
        total_floor=total_floor,
        alive_enemies=alive_enemies,
        total_enemy_hp=total_enemy_hp,
        steps_executed=1,
        act_index=act_index,
        deck_size=deck_size,
        upgraded_count=upgraded_count,
        relic_count=relic_count,
        potion_count=potion_count,
        has_unclaimed_free_reward=has_unclaimed_free_reward,
        telemetry_present=telemetry_present,
    )




class _MockWorker:
    """In-memory deterministic fake STS2 worker for testing VecEnv and eval."""

    def __init__(self, worker_id: int, *, crash_on_step: int | None = None) -> None:
        self.worker_id = worker_id
        self.crash_on_step = crash_on_step
        self.closed = False
        self.step_idx = 0
        self.seed = ""

    def reset(self, *, seed: str, character: str = "IRONCLAD", ascension: int = 10) -> Transition:
        self.seed = seed
        self.step_idx = 0
        return _make_transition(hp=80, total_floor=1, turn_number=1)

    def step(self, action_id: int) -> Transition:
        self.step_idx += 1
        if self.crash_on_step is not None and self.step_idx == self.crash_on_step:
            self.crash_on_step = None
            raise ConnectionResetError("simulated worker crash")
        if self.step_idx >= 3:
            return _make_transition(
                hp=50,
                total_floor=3,
                in_combat=False,
                alive_enemies=0,
                total_enemy_hp=0,
                is_run_over=True,
                outcome=RunOutcome.VICTORY,
                screen_kind=ScreenKind.GAME_OVER,
                turn_number=self.step_idx + 1,
            )
        return _make_transition(
            hp=80 - self.step_idx * 5,
            total_floor=1 + self.step_idx,
            turn_number=self.step_idx + 1,
        )

    def close(self) -> None:
        self.closed = True


