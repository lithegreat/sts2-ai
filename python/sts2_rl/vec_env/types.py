"""Configuration and step result DTOs for Sts2VecEnv."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from ..env_client import Sts2WorkerEnv, Transition
from ..features import FeatureBatch
from ..reward import EpisodeSummary, RewardConfig
from ..runtime_isolation import DEFAULT_GAME_ROOT, DEFAULT_WORKERS_ROOT
from ..seeds import SeedDomain


@dataclass(frozen=True)
class VecEnvConfig:
    num_workers: int = 6
    seed_domain: SeedDomain = SeedDomain.TRAINING
    seed_start: int = 0
    characters: tuple[str, ...] = ("IRONCLAD",)
    ascension: int = 10
    fps_limit: int = 0
    startup_timeout: float = 90.0
    step_timeout: float = 120.0
    max_worker_restarts: int = 32
    worker_id_offset: int = 0
    coop_players: int = 1
    coop_base_port: int = 34500
    hard_seed_prob: float = 0.0
    hard_floor_threshold: int = 14
    rare_seed_prob: float = 0.0
    card_ban_prob: float = 0.0
    card_ban_episode_prob: float = 1.0
    plans_file: Path | None = None
    plan_free_prob: float = 0.72
    enable_cycle_guard: bool = True
    backend: str = "godot"
    headless_stdio: bool = False
    auto_workers: bool = False
    unbounded_workers: bool = False
    min_workers: int = 8
    min_free_ram_gb: float = 2.0
    max_training_ram_gb: float = 0.0
    game_root: Path = DEFAULT_GAME_ROOT
    workers_root: Path = DEFAULT_WORKERS_ROOT
    reward: RewardConfig = RewardConfig()
    verify_action_mask: bool = False
    spire_obs_flags: int = 0
    spire_obs_flags_by_char: tuple[tuple[str, int], ...] = ()
    spire_vocab_dir: Path | None = None

    def validate(self) -> None:
        if self.num_workers <= 0:
            raise ValueError("num_workers must be positive")
        if not 1 <= self.coop_players <= 4:
            raise ValueError("coop_players must be in [1, 4]")
        if self.num_workers % self.coop_players != 0:
            raise ValueError(f"num_workers ({self.num_workers}) must be divisible by coop_players ({self.coop_players})")
        if not self.characters:
            raise ValueError("characters must be non-empty")
        if self.seed_start < 0:
            raise ValueError("seed_start must be non-negative")


@dataclass(frozen=True)
class AuxStepMeta:
    floor: int = 0
    in_combat: bool = False
    combat_cleared: bool = False
    post_hp_ratio: float = 0.0
    victory: bool = False
    final_floor: int = 0


@dataclass(frozen=True)
class VecStepResult:
    features: list[FeatureBatch]
    action_masks: list[tuple[bool, ...]]
    rewards: list[float]
    terminated: list[bool]
    truncated: list[bool]
    completed_episodes: list[EpisodeSummary]
    transitions: list[Transition]
    aux_meta: tuple[AuxStepMeta, ...] = ()


WorkerFactory = Callable[[int], Sts2WorkerEnv]
