"""Vectorized multi-worker headless STS2 environment with strict seed isolation."""

from ..runtime_isolation import get_training_ram_gb
from .env import Sts2VecEnv
from .types import AuxStepMeta, VecEnvConfig, VecStepResult, WorkerFactory

__all__ = [
    "AuxStepMeta",
    "Sts2VecEnv",
    "VecEnvConfig",
    "VecStepResult",
    "WorkerFactory",
    "get_training_ram_gb",
]
