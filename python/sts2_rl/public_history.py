"""Bounded room-local public decision history (SpireNet history.py style).

Maintains only strictly public, already-observed UI history within the current
(act, floor, screen) room: previous observed action/screen, consecutive steps in the
current room, and declined reward offer signatures. Zero hidden state is ever stored.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from .observation import ScreenKind


@dataclass(frozen=True)
class PublicHistorySnapshot:
    room_steps: int
    last_action: int
    last_screen: int
    declined_reward_count: int
    recent_actions: tuple[int, ...]


class PublicHistory:
    """Per-worker bounded room-local history tracker (100% public UI state only)."""

    def __init__(self, *, action_window: int = 8) -> None:
        if action_window <= 0:
            raise ValueError("action_window must be positive")
        self._action_window = int(action_window)
        self._room_key: tuple[int, int] | None = None
        self._room_steps: int = 0
        self._last_action: int = -1
        self._last_screen: int = -1
        self._recent_actions: deque[int] = deque(maxlen=self._action_window)
        self._declined_rewards: set[bytes] = set()
        self._pending_reward_sig: bytes | None = None

    def reset(self) -> None:
        self._room_key = None
        self._room_steps = 0
        self._last_action = -1
        self._last_screen = -1
        self._recent_actions.clear()
        self._declined_rewards.clear()
        self._pending_reward_sig = None

    def observe(
        self,
        *,
        act_index: int,
        total_floor: int,
        screen_kind: int,
        reward_signature: bytes | None = None,
    ) -> PublicHistorySnapshot:
        """Observe the current public decision state before selecting an action."""
        key = (int(act_index), int(total_floor))
        if key != self._room_key:
            self._room_key = key
            self._room_steps = 0
            self._last_action = -1
            self._last_screen = -1
            self._recent_actions.clear()
            self._declined_rewards.clear()
            self._pending_reward_sig = None

        # Returning to REWARD with the same unopened reward offer still visible is public evidence it was declined.
        if (
            int(screen_kind) == int(ScreenKind.REWARD)
            and self._pending_reward_sig is not None
            and reward_signature is not None
            and self._pending_reward_sig == reward_signature
        ):
            self._declined_rewards.add(self._pending_reward_sig)
            self._pending_reward_sig = None

        snap = PublicHistorySnapshot(
            room_steps=self._room_steps,
            last_action=self._last_action,
            last_screen=self._last_screen,
            declined_reward_count=len(self._declined_rewards),
            recent_actions=tuple(self._recent_actions),
        )
        self._last_screen = int(screen_kind)
        return snap

    def record(
        self,
        *,
        action_id: int,
        screen_kind: int,
        opened_reward_sig: bytes | None = None,
    ) -> None:
        """Record an executed public action after inference."""
        self._room_steps += 1
        self._last_action = int(action_id)
        self._last_screen = int(screen_kind)
        self._recent_actions.append(int(action_id))
        if int(screen_kind) == int(ScreenKind.REWARD) and opened_reward_sig is not None:
            self._pending_reward_sig = opened_reward_sig

    def is_reward_declined(self, reward_signature: bytes) -> bool:
        return reward_signature in self._declined_rewards


__all__ = ["PublicHistory", "PublicHistorySnapshot"]
