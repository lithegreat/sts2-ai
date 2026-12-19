"""Deterministic entity-token features derived only from the canonical v2 observation.

Discrete entity identifiers (card, power, relic, potion, orb, monster, character,
enchantment, affliction, context) are emitted as integer embedding indices instead
of float-scaled scalars. Entity-pointer index arrays map each actionable slot
directly to its token position for the Entity-Pointer action heads.
"""

from __future__ import annotations

import math
import struct
from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

from .action_mask import HAND_SLOTS, POTION_SLOTS, SELECT_OPTION_SLOTS
from .observation import (
    MAX_ALLIES,
    MAX_ENEMIES,
    NO_MAP_NODE,
    AllyToken,
    CardCostKind,
    CardToken,
    CombatView,
    DrawPileEntry,
    EnemyToken,
    MapNodeKind,
    MapNodeToken,
    MapState,
    ObservationSnapshot,
    OptionKind,
    OptionToken,
    OrbToken,
    PlayerState,
    PotionToken,
    PowerToken,
    RelicToken,
    SummaryState,
    canonicalize,
)
from .vocab import UNKNOWN_ID

if TYPE_CHECKING:  # pragma: no cover
    import torch

SYMLOG_CLIP = 8.0


def _symlog_norm(x: float) -> float:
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
    # Observation protocol v4 public fields (PUB_RUN, TriggerArmed, PUB_FOE_PASSIVE, TargetPreviews, UpgradePreviews, PublicHistory)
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

# Local slot encoding: 0=unordered/none, 1..128=1-based slot index
N_SLOT_IDS = 129

# Subtype encoding: 0..31 (screen kind, card/potion target kind, intent kind, map node kind, option kind)
N_SUBTYPE_IDS = 32


class FeatureLimitError(ValueError):
    """Raised when a visible state needs more entity slots than the model supports."""


@dataclass(frozen=True)
class _MapTopology:
    is_current: tuple[float, ...]
    is_adjacent_step: tuple[float, ...]
    is_reachable: tuple[float, ...]
    in_degree: tuple[int, ...]
    out_degree: tuple[int, ...]
    downstream_elites: tuple[int, ...]
    downstream_rests: tuple[int, ...]
    downstream_shops: tuple[int, ...]
    max_path_elites: tuple[int, ...]
    min_path_elites: tuple[int, ...]
    dist_rest: tuple[int, ...]
    rest_before_elite: tuple[float, ...]


@lru_cache(maxsize=256)
def _compute_map_topology(map_state: MapState) -> _MapTopology:
    n = len(map_state.nodes)
    if n == 0:
        return _MapTopology((), (), (), (), (), (), (), (), (), (), (), ())

    adj: list[list[int]] = [[] for _ in range(n)]
    in_deg = [0] * n
    out_deg = [0] * n
    for edge in map_state.edges:
        adj[edge.from_local].append(edge.to_local)
        out_deg[edge.from_local] += 1
        in_deg[edge.to_local] += 1

    is_current = [0.0] * n
    is_adjacent = [0.0] * n
    is_reachable = [0.0] * n

    if map_state.current_node != NO_MAP_NODE and map_state.current_node < n:
        cur = map_state.current_node
        is_current[cur] = 1.0
        for nxt in adj[cur]:
            is_adjacent[nxt] = 1.0
        q: deque[int] = deque([cur])
        visited = {cur}
        while q:
            u = q.popleft()
            is_reachable[u] = 1.0
            for v in adj[u]:
                if v not in visited:
                    visited.add(v)
                    q.append(v)
    else:
        min_row = min(node.row for node in map_state.nodes)
        q = deque()
        visited = set()
        for idx, node in enumerate(map_state.nodes):
            if node.row == min_row:
                is_adjacent[idx] = 1.0
                visited.add(idx)
                q.append(idx)
        while q:
            u = q.popleft()
            is_reachable[u] = 1.0
            for v in adj[u]:
                if v not in visited:
                    visited.add(v)
                    q.append(v)

    downstream_elites = [0] * n
    downstream_rests = [0] * n
    downstream_shops = [0] * n
    for start in range(n):
        seen = {start}
        dq: deque[int] = deque([start])
        elites = rests = shops = 0
        while dq:
            u = dq.popleft()
            kind = map_state.nodes[u].kind
            if kind == MapNodeKind.ELITE:
                elites += 1
            elif kind == MapNodeKind.REST_SITE:
                rests += 1
            elif kind == MapNodeKind.SHOP:
                shops += 1
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    dq.append(v)
        downstream_elites[start] = elites
        downstream_rests[start] = rests
        downstream_shops[start] = shops

    # 16-step synchronous DAG DP for single-path elite bounds and nearest Rest/Elite hop distances.
    is_elite = [1 if node.kind == MapNodeKind.ELITE else 0 for node in map_state.nodes]
    is_rest = [1 if node.kind == MapNodeKind.REST_SITE else 0 for node in map_state.nodes]
    max_e = list(is_elite)
    min_e = list(is_elite)
    dist_r = [0 if r else 16 for r in is_rest]
    dist_e = [0 if e else 16 for e in is_elite]
    for _ in range(16):
        n_max_e = list(max_e)
        n_min_e = list(min_e)
        n_dist_r = list(dist_r)
        n_dist_e = list(dist_e)
        for u in range(n):
            nbrs = adj[u]
            if not nbrs:
                continue
            n_max_e[u] = is_elite[u] + max(max_e[v] for v in nbrs)
            n_min_e[u] = is_elite[u] + min(min_e[v] for v in nbrs)
            n_dist_r[u] = 0 if is_rest[u] else min(16, 1 + min(dist_r[v] for v in nbrs))
            n_dist_e[u] = 0 if is_elite[u] else min(16, 1 + min(dist_e[v] for v in nbrs))
        max_e, min_e, dist_r, dist_e = n_max_e, n_min_e, n_dist_r, n_dist_e

    rest_before_elite = tuple(
        1.0 if (dist_r[u] < 16 and dist_r[u] < dist_e[u]) else 0.0 for u in range(n)
    )

    return _MapTopology(
        is_current=tuple(is_current),
        is_adjacent_step=tuple(is_adjacent),
        is_reachable=tuple(is_reachable),
        in_degree=tuple(in_deg),
        out_degree=tuple(out_deg),
        downstream_elites=tuple(downstream_elites),
        downstream_rests=tuple(downstream_rests),
        downstream_shops=tuple(downstream_shops),
        max_path_elites=tuple(max_e),
        min_path_elites=tuple(min_e),
        dist_rest=tuple(dist_r),
        rest_before_elite=rest_before_elite,
    )


def _clamp_vocab(entity_id: int) -> int:
    if 0 <= entity_id < VOCAB_CAPACITY:
        return entity_id
    return UNKNOWN_ID


@dataclass(frozen=True)
class FastFeatureBatch:
    """Zero-copy NumPy feature sequence emitted natively by C# Sts2Rl.Inference."""

    token_features: "object"  # np.ndarray[float32, (N, 51)]
    token_types: "object"  # np.ndarray[uint8, (N,)]
    primary_ids: "object"  # np.ndarray[uint16, (N,)]
    secondary_ids: "object"  # np.ndarray[uint16, (N,)]
    tertiary_ids: "object"  # np.ndarray[uint16, (N,)]
    owner_ids: "object"  # np.ndarray[uint8, (N,)]
    slot_ids: "object"  # np.ndarray[uint8, (N,)]
    subtype_ids: "object"  # np.ndarray[uint8, (N,)]
    hand_token_indices: "object"  # np.ndarray[int16, (10,)]
    potion_token_indices: "object"  # np.ndarray[int16, (12,)]
    enemy_token_indices: "object"  # np.ndarray[int16, (12,)]
    ally_token_indices: "object"  # np.ndarray[int16, (8,)]
    option_token_indices: "object"  # np.ndarray[int16, (64,)]

    @property
    def token_count(self) -> int:
        return int(self.token_types.shape[0])  # type: ignore[attr-defined]


def decode_fast_features(buf: bytes | memoryview) -> tuple[FastFeatureBatch, int]:
    """Decode binary FeatureSequence emitted by C# FullRunHarness.PackFastFeatures (zero-copy views)."""
    import numpy as np

    raw = buf if isinstance(buf, bytes) else bytes(buf)
    if len(raw) < 4:
        raise ValueError(f"fast feature buffer too short: {len(raw)}")
    n, act_index, _reserved = struct.unpack_from("<HBB", raw, 0)
    if n <= 0 or n > MAX_TOKENS:
        raise FeatureLimitError(f"fast feature token count {n} out of [1, {MAX_TOKENS}]")

    ptr_total = HAND_SLOTS + POTION_SLOTS + MAX_ENEMIES + MAX_ALLIES + SELECT_OPTION_SLOTS
    expected = 4 + n * FEATURE_DIM * 4 + n * 4 + n * 6 + ptr_total * 2
    if len(raw) != expected:
        raise ValueError(f"fast feature buffer size mismatch: got {len(raw)}, expected {expected}")

    off = 4
    feat_bytes = n * FEATURE_DIM * 4
    token_features = np.frombuffer(raw, dtype="<f4", count=n * FEATURE_DIM, offset=off).reshape(n, FEATURE_DIM)
    off += feat_bytes

    token_types = np.frombuffer(raw, dtype=np.uint8, count=n, offset=off)
    off += n
    owner_ids = np.frombuffer(raw, dtype=np.uint8, count=n, offset=off)
    off += n
    slot_ids = np.frombuffer(raw, dtype=np.uint8, count=n, offset=off)
    off += n
    subtype_ids = np.frombuffer(raw, dtype=np.uint8, count=n, offset=off)
    off += n

    u16_bytes = n * 2
    primary_ids = np.frombuffer(raw, dtype="<u2", count=n, offset=off)
    off += u16_bytes
    secondary_ids = np.frombuffer(raw, dtype="<u2", count=n, offset=off)
    off += u16_bytes
    tertiary_ids = np.frombuffer(raw, dtype="<u2", count=n, offset=off)
    off += u16_bytes

    ptrs = np.frombuffer(raw, dtype="<i2", count=ptr_total, offset=off)
    p0 = 0
    p1 = p0 + HAND_SLOTS
    p2 = p1 + POTION_SLOTS
    p3 = p2 + MAX_ENEMIES
    p4 = p3 + MAX_ALLIES
    p5 = p4 + SELECT_OPTION_SLOTS

    return (
        FastFeatureBatch(
            token_features=token_features,
            token_types=token_types,
            primary_ids=primary_ids,
            secondary_ids=secondary_ids,
            tertiary_ids=tertiary_ids,
            owner_ids=owner_ids,
            slot_ids=slot_ids,
            subtype_ids=subtype_ids,
            hand_token_indices=ptrs[p0:p1],
            potion_token_indices=ptrs[p1:p2],
            enemy_token_indices=ptrs[p2:p3],
            ally_token_indices=ptrs[p3:p4],
            option_token_indices=ptrs[p4:p5],
        ),
        act_index,
    )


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
        header = struct.pack("<II", n, FEATURE_DIM)
        values = struct.pack(f"<{len(flat)}f", *flat) if flat else b""
        types = bytes(self.token_types)
        owners = bytes(self.owner_ids)
        slots = bytes(self.slot_ids)
        subtypes = bytes(self.subtype_ids)
        primaries = struct.pack(f"<{n}H", *self.primary_ids) if n else b""
        secondaries = struct.pack(f"<{n}H", *self.secondary_ids) if n else b""
        tertiaries = struct.pack(f"<{n}H", *self.tertiary_ids) if n else b""
        ptr_indices = struct.pack(
            f"<{HAND_SLOTS + POTION_SLOTS + MAX_ENEMIES + MAX_ALLIES + SELECT_OPTION_SLOTS}h",
            *self.hand_token_indices,
            *self.potion_token_indices,
            *self.enemy_token_indices,
            *self.ally_token_indices,
            *self.option_token_indices,
        )
        return (
            header
            + values
            + types
            + owners
            + slots
            + subtypes
            + primaries
            + secondaries
            + tertiaries
            + ptr_indices
        )

    def to_tensors(self, device: str = "cpu") -> dict[str, "torch.Tensor"]:
        import torch

        n = self.token_count
        if n == 0 or n > MAX_TOKENS:
            raise FeatureLimitError(f"token count {n} is outside [1, {MAX_TOKENS}]")

        features = torch.zeros((MAX_TOKENS, FEATURE_DIM), dtype=torch.float32, device=device)
        features[:n] = torch.tensor(self.token_features, dtype=torch.float32, device=device)

        token_type = torch.zeros((MAX_TOKENS,), dtype=torch.long, device=device)
        token_type[:n] = torch.tensor(self.token_types, dtype=torch.long, device=device)

        primary_id = torch.zeros((MAX_TOKENS,), dtype=torch.long, device=device)
        primary_id[:n] = torch.tensor(self.primary_ids, dtype=torch.long, device=device)

        secondary_id = torch.zeros((MAX_TOKENS,), dtype=torch.long, device=device)
        secondary_id[:n] = torch.tensor(self.secondary_ids, dtype=torch.long, device=device)

        tertiary_id = torch.zeros((MAX_TOKENS,), dtype=torch.long, device=device)
        tertiary_id[:n] = torch.tensor(self.tertiary_ids, dtype=torch.long, device=device)

        owner_id = torch.zeros((MAX_TOKENS,), dtype=torch.long, device=device)
        owner_id[:n] = torch.tensor(self.owner_ids, dtype=torch.long, device=device)

        slot_id = torch.zeros((MAX_TOKENS,), dtype=torch.long, device=device)
        slot_id[:n] = torch.tensor(self.slot_ids, dtype=torch.long, device=device)

        subtype_id = torch.zeros((MAX_TOKENS,), dtype=torch.long, device=device)
        subtype_id[:n] = torch.tensor(self.subtype_ids, dtype=torch.long, device=device)

        token_mask = torch.zeros((MAX_TOKENS,), dtype=torch.bool, device=device)
        token_mask[:n] = True

        hand_idx = torch.tensor(self.hand_token_indices, dtype=torch.long, device=device)
        potion_idx = torch.tensor(self.potion_token_indices, dtype=torch.long, device=device)
        enemy_idx = torch.tensor(self.enemy_token_indices, dtype=torch.long, device=device)
        ally_idx = torch.tensor(self.ally_token_indices, dtype=torch.long, device=device)
        option_idx = torch.tensor(self.option_token_indices, dtype=torch.long, device=device)

        return {
            "token_features": features,
            "token_type": token_type,
            "primary_id": primary_id,
            "secondary_id": secondary_id,
            "tertiary_id": tertiary_id,
            "owner_id": owner_id,
            "slot_id": slot_id,
            "subtype_id": subtype_id,
            "token_mask": token_mask,
            "hand_token_idx": hand_idx,
            "potion_token_idx": potion_idx,
            "enemy_token_idx": enemy_idx,
            "ally_token_idx": ally_idx,
            "option_token_idx": option_idx,
        }


def _vector() -> list[float]:
    return [0.0] * FEATURE_DIM


class _TokenBuilder:
    __slots__ = (
        "rows",
        "types",
        "primaries",
        "secondaries",
        "tertiaries",
        "owners",
        "slots",
        "subtypes",
    )

    def __init__(self) -> None:
        self.rows: list[list[float]] = []
        self.types: list[int] = []
        self.primaries: list[int] = []
        self.secondaries: list[int] = []
        self.tertiaries: list[int] = []
        self.owners: list[int] = []
        self.slots: list[int] = []
        self.subtypes: list[int] = []

    def add(
        self,
        row: list[float],
        token_type: int,
        *,
        primary_id: int = 0,
        secondary_id: int = 0,
        tertiary_id: int = 0,
        owner_id: int = OWNER_GLOBAL,
        slot_id: int = 0,
        subtype_id: int = 0,
    ) -> int:
        index = len(self.types)
        self.rows.append(row)
        self.types.append(token_type)
        self.primaries.append(_clamp_vocab(primary_id))
        self.secondaries.append(_clamp_vocab(secondary_id))
        self.tertiaries.append(_clamp_vocab(tertiary_id))
        self.owners.append(min(max(owner_id, 0), N_OWNER_SLOTS - 1))
        self.slots.append(min(max(slot_id, 0), N_SLOT_IDS - 1))
        self.subtypes.append(min(max(subtype_id, 0), N_SUBTYPE_IDS - 1))
        return index


@dataclass(frozen=True)
class _CombatCalc:
    incoming_total: int
    net_hp_loss: int
    is_lethal_incoming: float
    playable_damage: int
    playable_block: int
    any_killable: float
    clearable: float


def _greedy_playable_sum(items: list[tuple[int, int, int]], energy: int) -> int:
    total = 0
    paid: list[tuple[int, int, int]] = []
    for val, cost, slot in items:
        if val <= 0:
            continue
        if cost <= 0:
            total += val
        elif cost <= energy:
            paid.append((val, cost, slot))
    paid.sort(key=lambda t: (-t[0], t[1], t[2]))
    rem = energy
    for val, cost, _ in paid:
        if cost <= rem:
            total += val
            rem -= cost
    return total


def _compute_combat_calc(player: PlayerState, combat: CombatView) -> _CombatCalc:
    incoming = 0
    for enemy in combat.enemies[:MAX_ENEMIES]:
        if enemy.hp <= 0:
            continue
        intent = enemy.visible_intent
        if intent.damage > 0:
            hits = intent.hits if intent.hits > 0 else 1
            incoming += intent.damage * hits

    player_block = player.block if player.block > 0 else 0
    net_loss = incoming - player_block if incoming > player_block else 0
    is_lethal = 1.0 if (player.hp > 0 and net_loss >= player.hp) else 0.0

    energy = player.energy if player.energy > 0 else 0
    dmg_items: list[tuple[int, int, int]] = []
    blk_items: list[tuple[int, int, int]] = []
    for slot, card in enumerate(combat.hand[:HAND_SLOTS]):
        if card.playable != 1:
            continue
        if card.cost_kind == CardCostKind.NORMAL:
            eff_cost = card.cost if card.cost > 0 else 0
        elif card.cost_kind == CardCostKind.X:
            eff_cost = energy
        else:
            continue
        if card.preview_damage > 0:
            hits = card.preview_hits if card.preview_hits > 0 else 1
            dmg_items.append((card.preview_damage * hits, eff_cost, slot))
        if card.preview_block > 0:
            blk_items.append((card.preview_block, eff_cost, slot))

    playable_dmg = _greedy_playable_sum(dmg_items, energy)
    playable_blk = _greedy_playable_sum(blk_items, energy)

    any_killable = 0.0
    total_eff_hp = 0
    for enemy in combat.enemies[:MAX_ENEMIES]:
        if enemy.hp <= 0:
            continue
        eff_hp = enemy.hp + (enemy.block if enemy.block > 0 else 0)
        total_eff_hp += eff_hp
        if eff_hp <= playable_dmg:
            any_killable = 1.0
    clearable = 1.0 if (total_eff_hp > 0 and total_eff_hp <= playable_dmg) else 0.0
    return _CombatCalc(
        incoming_total=incoming,
        net_hp_loss=net_loss,
        is_lethal_incoming=is_lethal,
        playable_damage=playable_dmg,
        playable_block=playable_blk,
        any_killable=any_killable,
        clearable=clearable,
    )


def _fill_small_int_buckets(f: list[float], val: int) -> None:
    if val == 0:
        f[IDX["small_int_is_zero"]] = 1.0
    elif val == 1:
        f[IDX["small_int_is_one"]] = 1.0
    elif val == 2:
        f[IDX["small_int_is_two"]] = 1.0
    elif val < 0:
        f[IDX["small_int_is_neg"]] = 1.0


def _add_player(
    b: _TokenBuilder,
    summary: SummaryState,
    player: PlayerState,
    turn_number: int,
    round_number: int,
    calc: _CombatCalc,
    parent_screen_kind: int,
) -> None:
    f = _vector()
    f[IDX["hp_ratio"]] = player.hp / player.max_hp if player.max_hp > 0 else 0.0
    f[IDX["hp_scaled"]] = player.hp / 100.0
    f[IDX["max_hp_scaled"]] = player.max_hp / 100.0
    f[IDX["block_scaled"]] = player.block / 100.0
    f[IDX["energy_scaled"]] = player.energy / 10.0
    f[IDX["max_energy_scaled"]] = player.max_energy / 10.0
    f[IDX["stars_scaled"]] = player.stars / 10.0
    f[IDX["orb_slots_scaled"]] = player.orb_slots / 10.0
    f[IDX["arrow_slots_scaled"]] = player.arrow_slots / 10.0
    f[IDX["available_arrows_scaled"]] = player.available_arrows / 10.0
    f[IDX["gold_scaled"]] = player.gold / 1000.0
    f[IDX["act_index_scaled"]] = summary.act_index / 10.0
    f[IDX["ascension_scaled"]] = summary.ascension_level / 20.0
    f[IDX["act_floor_scaled"]] = summary.act_floor / 100.0
    f[IDX["total_floor_scaled"]] = summary.total_floor / 200.0
    f[IDX["run_outcome_scaled"]] = int(summary.run_outcome) / 3.0
    f[IDX["turn_number_scaled"]] = turn_number / 50.0
    f[IDX["round_number_scaled"]] = round_number / 50.0
    f[IDX["select_min_scaled"]] = summary.select_min / 10.0
    f[IDX["select_max_scaled"]] = summary.select_max / 10.0
    f[IDX["selected_count_scaled"]] = summary.selected_count / 10.0
    f[IDX["player_count_scaled"]] = summary.player_count / 4.0
    f[IDX["is_player_flag"]] = 1.0
    f[IDX["hp_symlog"]] = _symlog_norm(float(player.hp))
    f[IDX["block_symlog"]] = _symlog_norm(float(player.block))
    f[IDX["gold_symlog"]] = _symlog_norm(float(player.gold))
    f[IDX["calc_incoming_damage_symlog"]] = _symlog_norm(float(calc.incoming_total))
    f[IDX["calc_net_hp_loss_symlog"]] = _symlog_norm(float(calc.net_hp_loss))
    f[IDX["calc_is_lethal_incoming"]] = calc.is_lethal_incoming
    f[IDX["calc_playable_damage_symlog"]] = _symlog_norm(float(calc.playable_damage))
    f[IDX["calc_playable_block_symlog"]] = _symlog_norm(float(calc.playable_block))
    f[IDX["calc_killable_flag"]] = calc.any_killable
    f[IDX["calc_clearable_flag"]] = calc.clearable
    f[IDX["shop_removal_count_scaled"]] = summary.shop_removal_count / 10.0
    f[IDX["shop_removal_price_symlog"]] = _symlog_norm(float(summary.shop_removal_price))
    f[IDX["act_combats_done_scaled"]] = summary.act_combats_done / 10.0
    f[IDX["act_elites_done_scaled"]] = summary.act_elites_done / 6.0
    f[IDX["parent_screen_scaled"]] = parent_screen_kind / 7.0
    f[IDX["history_room_steps_scaled"]] = summary.history_room_steps / 20.0
    f[IDX["history_last_action_scaled"]] = summary.history_last_action / 539.0
    f[IDX["history_declined_rewards_scaled"]] = summary.history_declined_rewards / 4.0
    b.add(
        f,
        TOKEN_PLAYER,
        primary_id=player.character_id,
        secondary_id=summary.context_id,
        tertiary_id=summary.boss_encounter_id,
        owner_id=OWNER_PLAYER,
        subtype_id=int(summary.screen_kind),
    )


def _add_power(b: _TokenBuilder, power: PowerToken, owner_id: int) -> None:
    f = _vector()
    f[IDX["amount_scaled"]] = power.amount / 100.0
    f[IDX["display_amount_scaled"]] = power.display_amount / 100.0
    f[IDX["amount_symlog"]] = _symlog_norm(float(power.amount))
    _fill_small_int_buckets(f, power.amount)
    b.add(f, TOKEN_POWER, primary_id=power.power_id, owner_id=owner_id)


def _add_relic(b: _TokenBuilder, relic: RelicToken) -> None:
    f = _vector()
    f[IDX["stack_or_count_scaled"]] = relic.stack_count / 100.0
    f[IDX["counter_scaled"]] = relic.counter / 100.0
    f[IDX["used_up_or_visited"]] = float(relic.used_up)
    f[IDX["amount_symlog"]] = _symlog_norm(float(relic.counter))
    f[IDX["relic_trigger_armed"]] = float(relic.trigger_armed)
    _fill_small_int_buckets(f, relic.counter)
    b.add(f, TOKEN_RELIC, primary_id=relic.relic_id, owner_id=OWNER_PLAYER)


def _add_potion(b: _TokenBuilder, potion: PotionToken, slot_index: int) -> int:
    f = _vector()
    f[IDX["playable_or_enabled"]] = float(potion.usable)
    f[IDX["selected_or_discardable"]] = float(potion.discardable)
    return b.add(
        f,
        TOKEN_POTION,
        primary_id=potion.potion_id,
        owner_id=OWNER_PLAYER,
        slot_id=1 + slot_index,
        subtype_id=int(potion.target_kind),
    )


def _add_orb(b: _TokenBuilder, orb: OrbToken, slot_index: int) -> None:
    f = _vector()
    f[IDX["amount_scaled"]] = orb.passive_value / 100.0
    f[IDX["display_amount_scaled"]] = orb.evoke_value / 100.0
    f[IDX["amount_symlog"]] = _symlog_norm(float(orb.passive_value))
    b.add(
        f,
        TOKEN_ORB,
        primary_id=orb.orb_id,
        owner_id=OWNER_PLAYER,
        slot_id=1 + slot_index,
    )


def _add_ally(b: _TokenBuilder, ally: AllyToken, ally_index: int) -> int:
    owner = OWNER_ALLY_BASE + ally_index
    f = _vector()
    f[IDX["hp_ratio"]] = ally.hp / ally.max_hp if ally.max_hp > 0 else 0.0
    f[IDX["hp_scaled"]] = ally.hp / 100.0
    f[IDX["max_hp_scaled"]] = ally.max_hp / 100.0
    f[IDX["block_scaled"]] = ally.block / 100.0
    f[IDX["is_player_flag"]] = float(ally.is_player)
    f[IDX["hp_symlog"]] = _symlog_norm(float(ally.hp))
    f[IDX["block_symlog"]] = _symlog_norm(float(ally.block))
    token_idx = b.add(
        f,
        TOKEN_ALLY,
        primary_id=ally.monster_id,
        owner_id=owner,
        slot_id=1 + ally_index,
    )
    for power in ally.powers:
        _add_power(b, power, owner)
    return token_idx


def _add_enemy(
    b: _TokenBuilder,
    enemy: EnemyToken,
    enemy_index: int,
    playable_dmg: int,
    tp_max_dmg: int,
    tp_lethal: float,
) -> int:
    owner = OWNER_ENEMY_BASE + enemy_index
    f = _vector()
    f[IDX["hp_ratio"]] = enemy.hp / enemy.max_hp if enemy.max_hp > 0 else 0.0
    f[IDX["hp_scaled"]] = enemy.hp / 100.0
    f[IDX["max_hp_scaled"]] = enemy.max_hp / 100.0
    f[IDX["block_scaled"]] = enemy.block / 100.0
    f[IDX["hp_symlog"]] = _symlog_norm(float(enemy.hp))
    f[IDX["block_symlog"]] = _symlog_norm(float(enemy.block))
    f[IDX["enemy_passive_damage_symlog"]] = _symlog_norm(float(enemy.passive_turn_damage))
    f[IDX["enemy_passive_lethal"]] = float(enemy.passive_lethal)
    f[IDX["target_preview_damage_symlog"]] = _symlog_norm(float(tp_max_dmg))
    f[IDX["target_preview_lethal"]] = tp_lethal
    intent = enemy.visible_intent
    f[IDX["intent_damage_scaled"]] = intent.damage / 100.0
    f[IDX["intent_hits_scaled"]] = intent.hits / 10.0
    f[IDX["intent_block_scaled"]] = intent.block / 100.0
    if intent.damage > 0:
        hits = intent.hits if intent.hits > 0 else 1
        f[IDX["damage_symlog"]] = _symlog_norm(float(intent.damage * hits))
    if enemy.hp > 0:
        eff_hp = enemy.hp + (enemy.block if enemy.block > 0 else 0)
        if eff_hp <= playable_dmg:
            f[IDX["calc_killable_flag"]] = 1.0
    iflags = intent.intent_flags
    f[IDX["intent_has_attack"]] = 1.0 if (iflags & ((1 << 1) | (1 << 11))) else 0.0
    f[IDX["intent_has_defend"]] = 1.0 if (iflags & (1 << 2)) else 0.0
    f[IDX["intent_has_buff"]] = 1.0 if (iflags & ((1 << 3) | (1 << 6) | (1 << 7))) else 0.0
    f[IDX["intent_has_debuff"]] = 1.0 if (iflags & ((1 << 4) | (1 << 10))) else 0.0
    token_idx = b.add(
        f,
        TOKEN_ENEMY,
        primary_id=enemy.monster_id,
        owner_id=owner,
        slot_id=1 + enemy_index,
        subtype_id=8 + int(intent.kind),
    )
    for power in enemy.powers:
        _add_power(b, power, owner)
    return token_idx


def _add_card(
    b: _TokenBuilder,
    card: CardToken,
    token_type: int,
    slot_id: int = 0,
    tp_max_dmg: int = 0,
    tp_lethal: float = 0.0,
) -> int:
    f = _vector()
    f[IDX["upgrade_or_count_scaled"]] = card.upgrade_level / 10.0
    f[IDX["cost_kind_scaled"]] = int(card.cost_kind) / 2.0
    f[IDX["cost_scaled"]] = card.cost / 10.0
    f[IDX["playable_or_enabled"]] = float(card.playable)
    f[IDX["preview_damage_scaled"]] = card.preview_damage / 100.0
    f[IDX["preview_block_scaled"]] = card.preview_block / 100.0
    f[IDX["preview_hits_scaled"]] = card.preview_hits / 10.0
    f[IDX["flags_scaled"]] = card.flags / 1000.0
    if card.preview_damage > 0:
        hits = card.preview_hits if card.preview_hits > 0 else 1
        f[IDX["damage_symlog"]] = _symlog_norm(float(card.preview_damage * hits))
    if card.preview_block > 0:
        f[IDX["block_symlog"]] = _symlog_norm(float(card.preview_block))
    if tp_max_dmg > 0:
        f[IDX["target_preview_damage_symlog"]] = _symlog_norm(float(tp_max_dmg))
    f[IDX["target_preview_lethal"]] = tp_lethal
    _fill_small_int_buckets(f, card.cost)
    return b.add(
        f,
        token_type,
        primary_id=card.card_id,
        secondary_id=card.enchantment_id,
        tertiary_id=card.affliction_id,
        owner_id=OWNER_PLAYER,
        slot_id=slot_id,
        subtype_id=int(card.target_kind),
    )


def _add_draw_entry(b: _TokenBuilder, entry: DrawPileEntry) -> None:
    f = _vector()
    f[IDX["upgrade_or_count_scaled"]] = entry.upgrade_level / 10.0
    f[IDX["stack_or_count_scaled"]] = entry.count / 1024.0
    b.add(
        f,
        TOKEN_DRAW_ENTRY,
        primary_id=entry.card_id,
        owner_id=OWNER_PLAYER,
    )


def _fill_map_node_features(
    f: list[float],
    node: MapNodeToken,
    node_idx: int,
    topo: _MapTopology,
) -> None:
    f[IDX["map_col_scaled"]] = node.col / 7.0
    f[IDX["map_row_scaled"]] = node.row / 16.0
    f[IDX["used_up_or_visited"]] = float(node.visited)
    f[IDX["map_is_current"]] = topo.is_current[node_idx]
    f[IDX["map_is_adjacent_step"]] = topo.is_adjacent_step[node_idx]
    f[IDX["map_is_reachable"]] = topo.is_reachable[node_idx]
    f[IDX["map_in_degree_scaled"]] = topo.in_degree[node_idx] / 8.0
    f[IDX["map_out_degree_scaled"]] = topo.out_degree[node_idx] / 8.0
    f[IDX["map_downstream_elites_scaled"]] = topo.downstream_elites[node_idx] / 10.0
    f[IDX["map_downstream_rests_scaled"]] = topo.downstream_rests[node_idx] / 10.0
    f[IDX["map_downstream_shops_scaled"]] = topo.downstream_shops[node_idx] / 10.0
    f[IDX["map_max_path_elites_scaled"]] = min(topo.max_path_elites[node_idx], 6) / 6.0
    f[IDX["map_min_path_elites_scaled"]] = min(topo.min_path_elites[node_idx], 6) / 6.0
    f[IDX["map_dist_rest_scaled"]] = topo.dist_rest[node_idx] / 16.0
    f[IDX["map_rest_before_elite"]] = topo.rest_before_elite[node_idx]


def _add_option(
    b: _TokenBuilder,
    option: OptionToken,
    option_index: int,
    map_state: MapState,
    topo: _MapTopology,
    player_gold: int,
) -> int:
    f = _vector()
    f[IDX["upgrade_or_count_scaled"]] = option.upgrade_level / 10.0
    f[IDX["playable_or_enabled"]] = float(option.enabled)
    f[IDX["price_scaled"]] = option.price / 1000.0
    f[IDX["amount_scaled"]] = option.amount / 100.0
    f[IDX["selected_or_discardable"]] = float(option.selected)
    f[IDX["amount_symlog"]] = _symlog_norm(float(option.amount))
    if option.price > 0:
        f[IDX["gold_symlog"]] = _symlog_norm(float(option.price))
        surplus = player_gold - option.price if player_gold > option.price else 0
        f[IDX["shop_gold_surplus_symlog"]] = _symlog_norm(float(surplus))
        denom = player_gold if player_gold > 1 else 1
        ratio = option.price / denom
        f[IDX["shop_price_to_gold_ratio"]] = (2.0 if ratio > 2.0 else ratio) / 2.0
    oflags = option.option_flags
    f[IDX["option_risk_flag"]] = 1.0 if (oflags & ((1 << 0) | (1 << 2) | (1 << 4) | (1 << 6))) else 0.0
    f[IDX["option_reward_flag"]] = 1.0 if (oflags & ((1 << 1) | (1 << 3) | (1 << 5) | (1 << 7))) else 0.0
    f[IDX["option_key_scaled"]] = ((oflags >> 8) & 0xFF) / 255.0
    f[IDX["option_cost_delta_scaled"]] = option.preview_cost_delta / 5.0
    f[IDX["option_damage_delta_symlog"]] = _symlog_norm(float(option.preview_damage_delta))
    f[IDX["option_block_delta_symlog"]] = _symlog_norm(float(option.preview_block_delta))
    if (
        option.option_kind == OptionKind.MAP_CHOICE
        and 0 <= option.amount < len(map_state.nodes)
    ):
        node_idx = option.amount
        _fill_map_node_features(f, map_state.nodes[node_idx], node_idx, topo)
    return b.add(
        f,
        TOKEN_OPTION,
        primary_id=option.entity_id,
        secondary_id=option.enchantment_id,
        owner_id=OWNER_GLOBAL,
        slot_id=1 + option_index,
        subtype_id=int(option.option_kind),
    )


def _add_map_node(
    b: _TokenBuilder,
    node: MapNodeToken,
    node_idx: int,
    topo: _MapTopology,
    summary: SummaryState,
) -> None:
    f = _vector()
    _fill_map_node_features(f, node, node_idx, topo)
    b.add(
        f,
        TOKEN_MAP_NODE,
        primary_id=summary.boss_encounter_id if node.kind == MapNodeKind.BOSS else 0,
        secondary_id=summary.second_boss_encounter_id if node.kind == MapNodeKind.BOSS else 0,
        owner_id=OWNER_GLOBAL,
        slot_id=1 + node_idx,
        subtype_id=20 + int(node.kind),
    )


def extract_features(obs: ObservationSnapshot) -> FeatureBatch:
    """Extract a deterministic entity sequence and pointer indices from a canonical observation."""
    c = canonicalize(obs)
    b = _TokenBuilder()
    topo = _compute_map_topology(c.map)
    calc = _compute_combat_calc(c.player, c.combat)

    hand_indices = [-1] * HAND_SLOTS
    potion_indices = [-1] * POTION_SLOTS
    enemy_indices = [-1] * MAX_ENEMIES
    ally_indices = [-1] * MAX_ALLIES
    option_indices = [-1] * SELECT_OPTION_SLOTS

    hand_tp_dmg = [0] * HAND_SLOTS
    hand_tp_lethal = [0.0] * HAND_SLOTS
    enemy_tp_dmg = [0] * MAX_ENEMIES
    enemy_tp_lethal = [0.0] * MAX_ENEMIES
    for tp in c.combat.target_previews:
        if tp.hand_slot < HAND_SLOTS:
            if tp.damage > hand_tp_dmg[tp.hand_slot]:
                hand_tp_dmg[tp.hand_slot] = tp.damage
            if tp.lethal:
                hand_tp_lethal[tp.hand_slot] = 1.0
        if tp.enemy_slot < MAX_ENEMIES:
            if tp.damage > enemy_tp_dmg[tp.enemy_slot]:
                enemy_tp_dmg[tp.enemy_slot] = tp.damage
            if tp.lethal:
                enemy_tp_lethal[tp.enemy_slot] = 1.0

    _add_player(
        b,
        c.summary,
        c.player,
        c.combat.turn_number,
        c.combat.round_number,
        calc,
        int(c.choices.parent_screen_kind),
    )
    for power in c.player.powers:
        _add_power(b, power, OWNER_PLAYER)
    for relic in c.player.relics:
        _add_relic(b, relic)
    for potion_slot, potion in enumerate(c.player.potion_slots[:POTION_SLOTS]):
        potion_indices[potion_slot] = _add_potion(b, potion, potion_slot)
    for orb_slot, orb in enumerate(c.player.orbs):
        _add_orb(b, orb, orb_slot)

    for ally_index, ally in enumerate(c.combat.allies[:MAX_ALLIES]):
        ally_indices[ally_index] = _add_ally(b, ally, ally_index)
    for enemy_index, enemy in enumerate(c.combat.enemies[:MAX_ENEMIES]):
        enemy_indices[enemy_index] = _add_enemy(
            b,
            enemy,
            enemy_index,
            calc.playable_damage,
            enemy_tp_dmg[enemy_index],
            enemy_tp_lethal[enemy_index],
        )

    for hand_index, card in enumerate(c.combat.hand[:HAND_SLOTS]):
        hand_indices[hand_index] = _add_card(
            b,
            card,
            TOKEN_HAND_CARD,
            slot_id=1 + hand_index,
            tp_max_dmg=hand_tp_dmg[hand_index],
            tp_lethal=hand_tp_lethal[hand_index],
        )
    for entry in c.combat.draw_pile:
        _add_draw_entry(b, entry)
    for card in c.combat.discard_pile:
        _add_card(b, card, TOKEN_DISCARD_CARD)
    for card in c.combat.exhaust_pile:
        _add_card(b, card, TOKEN_EXHAUST_CARD)
    for card in c.player.master_deck:
        _add_card(b, card, TOKEN_MASTER_DECK_CARD)

    for option_index, option in enumerate(c.choices.options[:SELECT_OPTION_SLOTS]):
        option_indices[option_index] = _add_option(b, option, option_index, c.map, topo, c.player.gold)
    for node_index, node in enumerate(c.map.nodes):
        _add_map_node(b, node, node_index, topo, c.summary)

    if len(b.types) > MAX_TOKENS:
        raise FeatureLimitError(
            f"visible state produced {len(b.types)} entity tokens; max is {MAX_TOKENS}"
        )

    return FeatureBatch(
        token_features=tuple(tuple(row) for row in b.rows),
        token_types=tuple(b.types),
        primary_ids=tuple(b.primaries),
        secondary_ids=tuple(b.secondaries),
        tertiary_ids=tuple(b.tertiaries),
        owner_ids=tuple(b.owners),
        slot_ids=tuple(b.slots),
        subtype_ids=tuple(b.subtypes),
        hand_token_indices=tuple(hand_indices),
        potion_token_indices=tuple(potion_indices),
        enemy_token_indices=tuple(enemy_indices),
        ally_token_indices=tuple(ally_indices),
        option_token_indices=tuple(option_indices),
    )
