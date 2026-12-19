"""PPO/PPG training primitives: collation, masked distributions, GAE, updates, and checkpoints."""

from .batching import collate_feature_batches, length_bucketed_minibatches as _length_bucketed_minibatches
from .config import (
    ExponentialMovingAverage,
    PPOConfig,
    PopArtNormalizer,
    REST_ENTROPY_HP_THRESHOLD,
    VRAMStatus,
    adapt_learning_rate,
    check_vram_budget,
    cosine_schedule,
    load_checkpoint,
    parse_screen_coeff_spec,
    save_checkpoint,
)
from .distributions import choice_uniform_probs, masked_categorical_stats
from .inference import BucketedInferenceGraph, select_actions
from .ppg import PPGUpdateMetrics, PpgReplayBuffer, ppg_auxiliary_update
from .rollout import RolloutBuffer, VariableRolloutBuffer, compute_trajectory_gae as _compute_trajectory_gae
from .update import PPOUpdateMetrics, ppo_update

__all__ = [
    "BucketedInferenceGraph",
    "ExponentialMovingAverage",
    "PPGUpdateMetrics",
    "PPOConfig",
    "PPOUpdateMetrics",
    "PopArtNormalizer",
    "PpgReplayBuffer",
    "REST_ENTROPY_HP_THRESHOLD",
    "RolloutBuffer",
    "VRAMStatus",
    "VariableRolloutBuffer",
    "_compute_trajectory_gae",
    "_length_bucketed_minibatches",
    "adapt_learning_rate",
    "check_vram_budget",
    "choice_uniform_probs",
    "collate_feature_batches",
    "cosine_schedule",
    "load_checkpoint",
    "masked_categorical_stats",
    "parse_screen_coeff_spec",
    "ppg_auxiliary_update",
    "ppo_update",
    "save_checkpoint",
    "select_actions",
]
