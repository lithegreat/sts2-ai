"""Pure fair-play derived topology (Map DAG DP) and combat-calculation helpers."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from functools import lru_cache

from ..action_mask import HAND_SLOTS
from ..observation import (
    MAX_ENEMIES,
    NO_MAP_NODE,
    CardCostKind,
    CombatView,
    MapNodeKind,
    MapState,
    PlayerState,
)


@dataclass(frozen=True)
class MapTopology:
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
def compute_map_topology(map_state: MapState) -> MapTopology:
    n = len(map_state.nodes)
    if n == 0:
        return MapTopology((), (), (), (), (), (), (), (), (), (), (), ())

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
        seeds = [cur]
    else:
        min_row = min(node.row for node in map_state.nodes)
        seeds = [idx for idx, node in enumerate(map_state.nodes) if node.row == min_row]
        for idx in seeds:
            is_adjacent[idx] = 1.0

    visited = set(seeds)
    q: deque[int] = deque(seeds)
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

    # 16-step synchronous DAG DP for single-path elite bounds and nearest Rest/Elite hops.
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
    return MapTopology(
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


@dataclass(frozen=True)
class CombatCalc:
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


def compute_combat_calc(player: PlayerState, combat: CombatView) -> CombatCalc:
    incoming = 0
    for enemy in combat.enemies[:MAX_ENEMIES]:
        if enemy.hp <= 0:
            continue
        intent = enemy.visible_intent
        if intent.damage > 0:
            incoming += intent.damage * (intent.hits or 1)

    player_block = max(player.block, 0)
    net_loss = max(incoming - player_block, 0)
    is_lethal = 1.0 if (player.hp > 0 and net_loss >= player.hp) else 0.0

    energy = max(player.energy, 0)
    dmg_items: list[tuple[int, int, int]] = []
    blk_items: list[tuple[int, int, int]] = []
    for slot, card in enumerate(combat.hand[:HAND_SLOTS]):
        if card.playable != 1:
            continue
        if card.cost_kind == CardCostKind.NORMAL:
            eff_cost = max(card.cost, 0)
        elif card.cost_kind == CardCostKind.X:
            eff_cost = energy
        else:
            continue
        if card.preview_damage > 0:
            dmg_items.append((card.preview_damage * (card.preview_hits or 1), eff_cost, slot))
        if card.preview_block > 0:
            blk_items.append((card.preview_block, eff_cost, slot))

    playable_dmg = _greedy_playable_sum(dmg_items, energy)
    playable_blk = _greedy_playable_sum(blk_items, energy)

    any_killable = 0.0
    total_eff_hp = 0
    for enemy in combat.enemies[:MAX_ENEMIES]:
        if enemy.hp <= 0:
            continue
        eff_hp = enemy.hp + max(enemy.block, 0)
        total_eff_hp += eff_hp
        if eff_hp <= playable_dmg:
            any_killable = 1.0

    return CombatCalc(
        incoming_total=incoming,
        net_hp_loss=net_loss,
        is_lethal_incoming=is_lethal,
        playable_damage=playable_dmg,
        playable_block=playable_blk,
        any_killable=any_killable,
        clearable=1.0 if (0 < total_eff_hp <= playable_dmg) else 0.0,
    )
