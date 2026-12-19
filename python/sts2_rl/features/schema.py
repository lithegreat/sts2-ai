"""Feature schema constants, binary fast-feature decoder, and FeatureBatch DTOs."""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..action_mask import HAND_SLOTS, POTION_SLOTS, SELECT_OPTION_SLOTS
from ..observation import MAX_ALLIES, MAX_ENEMIES
from ..vocab import UNKNOWN_ID

if TYPE_CHECKING:  # pragma: no cover
    import torch

SYMLOG_CLIP = 8.0


def symlog_norm(x: float) -> float:
    if x == 0.0:
        return 0.0
    v = math.copysign(math.log1p(abs(x)), x)
    if v > SYMLOG_CLIP:
        v = SYMLOG_CLIP
    elif v < -SYMLOG_CLIP:
        v = -SYMLOG_CLIP
    return v / SYMLOG_CLIP


FEATURE_COLUMNS: tuple[str, ...] = (
    "hp_ratio",
    "hp_scaled",
    "max_hp_scaled",
    "block_scaled",
    "energy_scaled",
    "max_energy_scaled",
    "stars_scaled",
    "orb_slots_scaled",
    "arrow_slots_scaled",
    "available_arrows_scaled",
    "gold_scaled",
    "act_index_scaled",
    "ascension_scaled",
    "act_floor_scaled",
    "total_floor_scaled",
    "run_outcome_scaled",
    "turn_number_scaled",
    "round_number_scaled",
    "select_min_scaled",
    "select_max_scaled",
    "selected_count_scaled",
    "player_count_scaled",
    "is_player_flag",
    "upgrade_or_count_scaled",
    "cost_kind_scaled",
    "cost_scaled",
    "playable_or_enabled",
    "preview_damage_scaled",
    "preview_block_scaled",
    "preview_hits_scaled",
    "flags_scaled",
    "amount_scaled",
    "display_amount_scaled",
    "stack_or_count_scaled",
    "counter_scaled",
    "used_up_or_visited",
    "selected_or_discardable",
    "price_scaled",
    "intent_damage_scaled",
    "intent_hits_scaled",
    "intent_block_scaled",
    "map_col_scaled",
    "map_row_scaled",
    "map_is_current",
    "map_is_adjacent_step",
    "map_is_reachable",
    "map_in_degree_scaled",
    "map_out_degree_scaled",
    "map_downstream_elites_scaled",
    "map_downstream_rests_scaled",
    "map_downstream_shops_scaled",
    "intent_has_attack",
    "intent_has_defend",
    "intent_has_buff",
    "intent_has_debuff",
    "option_risk_flag",
    "option_reward_flag",
    "option_key_scaled",
    # Fair-play derived features (v4: symlog, small-int buckets, CALC summary, shop budget, 16-step Map DAG DP)
    "hp_symlog",
    "block_symlog",
    "amount_symlog",
    "gold_symlog",
    "damage_symlog",
    "small_int_is_zero",
    "small_int_is_one",
    "small_int_is_two",
    "small_int_is_neg",
    "calc_incoming_damage_symlog",
    "calc_net_hp_loss_symlog",
    "calc_is_lethal_incoming",
    "calc_playable_damage_symlog",
    "calc_playable_block_symlog",
    "calc_killable_flag",
    "calc_clearable_flag",
    "shop_gold_surplus_symlog",
    "shop_price_to_gold_ratio",
    "map_max_path_elites_scaled",
    "map_min_path_elites_scaled",
    "map_dist_rest_scaled",
    "map_rest_before_elite",
    # Observation protocol v4 public fields
    "shop_removal_count_scaled",
    "shop_removal_price_symlog",
    "act_combats_done_scaled",
    "act_elites_done_scaled",
    "parent_screen_scaled",
    "relic_trigger_armed",
    "enemy_passive_damage_symlog",
    "enemy_passive_lethal",
    "option_cost_delta_scaled",
    "option_damage_delta_symlog",
    "option_block_delta_symlog",
    "target_preview_damage_symlog",
    "target_preview_lethal",
    "history_room_steps_scaled",
    "history_last_action_scaled",
    "history_declined_rewards_scaled",
    # Public enemy move-pattern forecast (zero when intent is Unknown)
    "enemy_forecast_damage_symlog",
    "enemy_forecast_attack_prob",
    "enemy_forecast_buff_prob",
    "enemy_forecast_debuff_prob",
)
FEATURE_DIM = len(FEATURE_COLUMNS)
IDX = {name: index for index, name in enumerate(FEATURE_COLUMNS)}

MAX_TOKENS = 640
VOCAB_CAPACITY = 2048

N_TOKEN_TYPES = 14
TOKEN_PLAYER = 0
TOKEN_HAND_CARD = 1
TOKEN_DRAW_ENTRY = 2
TOKEN_DISCARD_CARD = 3
TOKEN_EXHAUST_CARD = 4
TOKEN_MASTER_DECK_CARD = 5
TOKEN_ENEMY = 6
TOKEN_ALLY = 7
TOKEN_POWER = 8
TOKEN_RELIC = 9
TOKEN_POTION = 10
TOKEN_ORB = 11
TOKEN_OPTION = 12
TOKEN_MAP_NODE = 13

# Owner slot encoding: 0=none/global, 1=player, 2..13=enemy 0..11, 14..21=ally 0..7
OWNER_GLOBAL = 0
OWNER_PLAYER = 1
OWNER_ENEMY_BASE = 2
OWNER_ALLY_BASE = 14
N_OWNER_SLOTS = 22

N_SLOT_IDS = 129
N_SUBTYPE_IDS = 32

_PTR_TOTAL = HAND_SLOTS + POTION_SLOTS + MAX_ENEMIES + MAX_ALLIES + SELECT_OPTION_SLOTS


class FeatureLimitError(ValueError):
    """Raised when a visible state needs more entity slots than the model supports."""


def clamp_vocab(entity_id: int) -> int:
    return entity_id if 0 <= entity_id < VOCAB_CAPACITY else UNKNOWN_ID


@dataclass(frozen=True)
class FastFeatureBatch:
    """Zero-copy NumPy feature sequence emitted natively by C# Sts2Rl.Inference."""

    token_features: object
    token_types: object
    primary_ids: object
    secondary_ids: object
    tertiary_ids: object
    owner_ids: object
    slot_ids: object
    subtype_ids: object
    hand_token_indices: object
    potion_token_indices: object
    enemy_token_indices: object
    ally_token_indices: object
    option_token_indices: object
    ptr_array: object | None = None

    @property
    def token_count(self) -> int:
        return int(self.token_types.shape[0])  # type: ignore[attr-defined]


def decode_fast_features(buf: bytes | memoryview) -> tuple[FastFeatureBatch, int]:
    """Decode binary FeatureSequence emitted natively by C# into zero-copy NumPy views."""
    import numpy as np

    raw: bytes | memoryview = buf if isinstance(buf, (bytes, memoryview)) else bytes(buf)
    if len(raw) < 4:
        raise ValueError(f"fast feature buffer too short: {len(raw)}")
    n, act_index, _ = struct.unpack_from("<HBB", raw, 0)
    if n <= 0 or n > MAX_TOKENS:
        raise FeatureLimitError(f"fast feature token count {n} out of [1, {MAX_TOKENS}]")

    expected = 4 + n * FEATURE_DIM * 4 + n * 4 + n * 6 + _PTR_TOTAL * 2
    if len(raw) != expected:
        raise ValueError(f"fast feature buffer size mismatch: got {len(raw)}, expected {expected}")

    off = 4
    feat_bytes = n * FEATURE_DIM * 4
    token_features = np.frombuffer(raw, dtype="<f4", count=n * FEATURE_DIM, offset=off).reshape(n, FEATURE_DIM)
    off += feat_bytes

    token_types = np.frombuffer(raw, dtype=np.uint8, count=n, offset=off); off += n
    owner_ids = np.frombuffer(raw, dtype=np.uint8, count=n, offset=off); off += n
    slot_ids = np.frombuffer(raw, dtype=np.uint8, count=n, offset=off); off += n
    subtype_ids = np.frombuffer(raw, dtype=np.uint8, count=n, offset=off); off += n

    u16_bytes = n * 2
    primary_ids = np.frombuffer(raw, dtype="<u2", count=n, offset=off); off += u16_bytes
    secondary_ids = np.frombuffer(raw, dtype="<u2", count=n, offset=off); off += u16_bytes
    tertiary_ids = np.frombuffer(raw, dtype="<u2", count=n, offset=off); off += u16_bytes

    ptrs = np.frombuffer(raw, dtype="<i2", count=_PTR_TOTAL, offset=off)
    p1 = HAND_SLOTS
    p2 = p1 + POTION_SLOTS
    p3 = p2 + MAX_ENEMIES
    p4 = p3 + MAX_ALLIES

    return FastFeatureBatch(
        token_features=token_features,
        token_types=token_types,
        primary_ids=primary_ids,
        secondary_ids=secondary_ids,
        tertiary_ids=tertiary_ids,
        owner_ids=owner_ids,
        slot_ids=slot_ids,
        subtype_ids=subtype_ids,
        hand_token_indices=ptrs[:p1],
        potion_token_indices=ptrs[p1:p2],
        enemy_token_indices=ptrs[p2:p3],
        ally_token_indices=ptrs[p3:p4],
        option_token_indices=ptrs[p4:],
        ptr_array=ptrs,
    ), act_index


@dataclass(frozen=True)
class FeatureBatch:
    token_features: tuple[tuple[float, ...], ...]
    token_types: tuple[int, ...]
    primary_ids: tuple[int, ...]
    secondary_ids: tuple[int, ...]
    tertiary_ids: tuple[int, ...]
    owner_ids: tuple[int, ...]
    slot_ids: tuple[int, ...]
    subtype_ids: tuple[int, ...]
    hand_token_indices: tuple[int, ...]
    potion_token_indices: tuple[int, ...]
    enemy_token_indices: tuple[int, ...]
    ally_token_indices: tuple[int, ...]
    option_token_indices: tuple[int, ...]

    @property
    def token_count(self) -> int:
        return len(self.token_types)

    def feature_bytes(self) -> bytes:
        flat = [value for row in self.token_features for value in row]
        n = self.token_count
        return b"".join((
            struct.pack("<II", n, FEATURE_DIM),
            struct.pack(f"<{len(flat)}f", *flat) if flat else b"",
            bytes(self.token_types),
            bytes(self.owner_ids),
            bytes(self.slot_ids),
            bytes(self.subtype_ids),
            struct.pack(f"<{n}H", *self.primary_ids) if n else b"",
            struct.pack(f"<{n}H", *self.secondary_ids) if n else b"",
            struct.pack(f"<{n}H", *self.tertiary_ids) if n else b"",
            struct.pack(
                f"<{_PTR_TOTAL}h",
                *self.hand_token_indices,
                *self.potion_token_indices,
                *self.enemy_token_indices,
                *self.ally_token_indices,
                *self.option_token_indices,
            ),
        ))

    def to_tensors(self, device: str = "cpu") -> dict[str, "torch.Tensor"]:
        import torch

        n = self.token_count
        if n == 0 or n > MAX_TOKENS:
            raise FeatureLimitError(f"token count {n} is outside [1, {MAX_TOKENS}]")

        def _pad_long(seq: tuple[int, ...]) -> "torch.Tensor":
            t = torch.zeros((MAX_TOKENS,), dtype=torch.long, device=device)
            t[:n] = torch.tensor(seq, dtype=torch.long, device=device)
            return t

        features = torch.zeros((MAX_TOKENS, FEATURE_DIM), dtype=torch.float32, device=device)
        features[:n] = torch.tensor(self.token_features, dtype=torch.float32, device=device)
        token_mask = torch.zeros((MAX_TOKENS,), dtype=torch.bool, device=device)
        token_mask[:n] = True

        return {
            "token_features": features,
            "token_type": _pad_long(self.token_types),
            "primary_id": _pad_long(self.primary_ids),
            "secondary_id": _pad_long(self.secondary_ids),
            "tertiary_id": _pad_long(self.tertiary_ids),
            "owner_id": _pad_long(self.owner_ids),
            "slot_id": _pad_long(self.slot_ids),
            "subtype_id": _pad_long(self.subtype_ids),
            "token_mask": token_mask,
            "hand_token_idx": torch.tensor(self.hand_token_indices, dtype=torch.long, device=device),
            "potion_token_idx": torch.tensor(self.potion_token_indices, dtype=torch.long, device=device),
            "enemy_token_idx": torch.tensor(self.enemy_token_indices, dtype=torch.long, device=device),
            "ally_token_idx": torch.tensor(self.ally_token_indices, dtype=torch.long, device=device),
            "option_token_idx": torch.tensor(self.option_token_indices, dtype=torch.long, device=device),
        }
