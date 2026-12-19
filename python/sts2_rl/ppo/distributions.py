"""Masked categorical distributions, choice-group uniform exploration, and entropy."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..action_mask import (
    ACTION_COUNT,
    DISCARD_POTION_START,
    HAND_SLOTS,
    PLAY_CARD_START,
    POTION_SLOTS,
    SELECT_OPTION_SLOTS,
    SELECT_OPTION_START,
    TARGET_SLOTS,
    USE_POTION_START,
)
from ..features import IDX as FEAT_IDX, TOKEN_MAP_NODE
from ..observation import MapNodeKind, ScreenKind

_N_CHOICE_GROUPS = 1 + HAND_SLOTS + POTION_SLOTS + POTION_SLOTS + SELECT_OPTION_SLOTS  # 99


def _make_action_choice_groups() -> list[int]:
    groups = [0] * ACTION_COUNT
    for h in range(HAND_SLOTS):
        base = PLAY_CARD_START + h * TARGET_SLOTS
        groups[base : base + TARGET_SLOTS] = [1 + h] * TARGET_SLOTS
    for p in range(POTION_SLOTS):
        base = USE_POTION_START + p * TARGET_SLOTS
        groups[base : base + TARGET_SLOTS] = [1 + HAND_SLOTS + p] * TARGET_SLOTS
        groups[DISCARD_POTION_START + p] = 1 + HAND_SLOTS + POTION_SLOTS + p
    for o in range(SELECT_OPTION_SLOTS):
        groups[SELECT_OPTION_START + o] = 1 + HAND_SLOTS + 2 * POTION_SLOTS + o
    return groups


_CHOICE_GROUP_CPU = torch.tensor(_make_action_choice_groups(), dtype=torch.long)
_NON_DISCARD_CPU = torch.ones((ACTION_COUNT,), dtype=torch.bool)
_NON_DISCARD_CPU[DISCARD_POTION_START:SELECT_OPTION_START] = False
_USE_POTION_CPU = torch.zeros((ACTION_COUNT,), dtype=torch.bool)
_USE_POTION_CPU[USE_POTION_START:DISCARD_POTION_START] = True
_DEVICE_TABLES_CACHE: dict[torch.device, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _action_group_tables(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    cached = _DEVICE_TABLES_CACHE.get(device)
    if cached is None:
        cached = (_CHOICE_GROUP_CPU.to(device), _NON_DISCARD_CPU.to(device), _USE_POTION_CPU.to(device))
        _DEVICE_TABLES_CACHE[device] = cached
    return cached


def _group_uniform_over_mask(eff_mask: torch.Tensor, groups: torch.Tensor) -> torch.Tensor:
    bsz = eff_mask.shape[0]
    grp_exp = groups.unsqueeze(0).expand(bsz, ACTION_COUNT)
    grp_counts = torch.zeros((bsz, _N_CHOICE_GROUPS), device=eff_mask.device, dtype=torch.float32)
    grp_counts.scatter_add_(1, grp_exp, eff_mask.float())
    n_active = (grp_counts > 0.5).float().sum(dim=-1, keepdim=True).clamp_min(1.0)
    per_act = grp_counts.gather(1, grp_exp).clamp_min(1.0)
    return torch.where(eff_mask, 1.0 / (n_active * per_act), torch.zeros_like(eff_mask, dtype=torch.float32))


def choice_uniform_probs(action_mask: torch.Tensor, *, exclude_discard_potion: bool = True) -> torch.Tensor:
    """Uniform distribution over (source, verb) choice groups, then uniform over targets inside each group."""
    mask = action_mask.to(torch.bool)
    groups, non_discard, _ = _action_group_tables(mask.device)
    if exclude_discard_potion:
        keep = mask & non_discard.unsqueeze(0)
        eff = torch.where(keep.any(dim=-1, keepdim=True), keep, mask)
    else:
        eff = mask
    return _group_uniform_over_mask(eff, groups)


def is_elite_or_boss_combat(
    token_type: torch.Tensor,
    subtype_id: torch.Tensor,
    token_features: torch.Tensor,
    token_mask: torch.Tensor,
) -> torch.Tensor:
    """Detect Elite/Boss combat strictly from visible current MapNode tokens (zero hidden state)."""
    is_combat = subtype_id[:, 0] == int(ScreenKind.COMBAT)
    is_cur_map = (
        token_mask.to(torch.bool)
        & (token_type == TOKEN_MAP_NODE)
        & (token_features[..., FEAT_IDX["map_is_current"]] > 0.5)
    )
    is_eb = is_cur_map & ((subtype_id == 20 + int(MapNodeKind.ELITE)) | (subtype_id == 20 + int(MapNodeKind.BOSS)))
    return is_combat & is_eb.any(dim=1)


def _as_col_tensor(value: float | torch.Tensor, bsz: int, device: torch.device) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        t = value.to(device=device, dtype=torch.float32)
        return t.unsqueeze(-1) if t.ndim == 1 else t
    return torch.full((bsz, 1), float(value), device=device, dtype=torch.float32)


def _mix_exploration_probs(
    probs: torch.Tensor,
    mask: torch.Tensor,
    epsilon: float | torch.Tensor | None,
    potion_epsilon: float | torch.Tensor | None,
    choice_uniform: bool,
) -> torch.Tensor:
    bsz, device = probs.shape[0], probs.device
    n_legal = mask.sum(dim=-1, keepdim=True).float().clamp_min(1.0)
    has_choice = n_legal > 1.5

    if epsilon is not None:
        eps_eff = torch.where(has_choice, _as_col_tensor(epsilon, bsz, device).clamp(0.0, 0.5), torch.zeros((bsz, 1), device=device))
    else:
        eps_eff = torch.zeros((bsz, 1), device=device, dtype=torch.float32)

    pot_unif: torch.Tensor | None = None
    if potion_epsilon is not None:
        groups, _, use_pot = _action_group_tables(device)
        pot_eff = mask & use_pot.unsqueeze(0)
        has_pot = pot_eff.any(dim=-1, keepdim=True)
        pot_unif = _group_uniform_over_mask(pot_eff, groups)
        pot_eps_eff = torch.where(has_choice & has_pot, _as_col_tensor(potion_epsilon, bsz, device).clamp(0.0, 0.25), torch.zeros((bsz, 1), device=device))
    else:
        pot_eps_eff = torch.zeros((bsz, 1), device=device, dtype=torch.float32)

    mix_sum = eps_eff + pot_eps_eff
    total_mix = mix_sum.clamp_max(0.5)
    scale = torch.where(mix_sum > 0.5, 0.5 / mix_sum.clamp_min(1e-8), torch.ones_like(mix_sum))
    eps_eff = eps_eff * scale
    pot_eps_eff = pot_eps_eff * scale

    unif = choice_uniform_probs(mask) if choice_uniform else torch.where(mask, 1.0 / n_legal, torch.zeros_like(probs))
    out = (1.0 - total_mix) * probs + eps_eff * unif
    if pot_unif is not None:
        out = out + pot_eps_eff * pot_unif
    return out


def _masked_log_softmax_and_entropy(logits_f32: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    safe = torch.where(mask, logits_f32, torch.full_like(logits_f32, float("-inf")))
    log_p = F.log_softmax(safe, dim=-1)
    p = torch.where(mask, torch.exp(log_p), torch.zeros_like(log_p))
    ent = torch.where(mask & (p > 0.0), -p * log_p, torch.zeros_like(p)).sum(dim=-1)
    return log_p, p, ent


def masked_categorical_stats(
    logits: torch.Tensor,
    action_mask: torch.Tensor,
    actions: torch.Tensor | None = None,
    *,
    temperature: float | torch.Tensor = 1.0,
    epsilon: float | torch.Tensor = 0.0,
    potion_epsilon: float | torch.Tensor = 0.0,
    choice_uniform: bool = True,
    validate: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Numerically stable float32 masked Categorical sampling / log_prob / entropy."""
    mask = action_mask.to(torch.bool)
    if validate and not bool(mask.any(dim=-1).all()):
        raise ValueError("every state must have at least one legal action")

    logits_f32 = logits.float()
    if isinstance(temperature, torch.Tensor):
        temp_t = _as_col_tensor(temperature, logits_f32.shape[0], logits_f32.device)
        if validate and not bool((temp_t > 0.0).all()):
            raise ValueError("temperature must be positive")
        logits_f32 = logits_f32 / temp_t
    elif temperature != 1.0:
        if validate and temperature <= 0.0:
            raise ValueError("temperature must be positive")
        logits_f32 = logits_f32 / temperature

    log_probs_all, probs, entropy = _masked_log_softmax_and_entropy(logits_f32, mask)
    use_eps = isinstance(epsilon, torch.Tensor) or float(epsilon) > 0.0
    use_pot_eps = isinstance(potion_epsilon, torch.Tensor) or float(potion_epsilon) > 0.0

    if use_eps or use_pot_eps:
        sample_probs = _mix_exploration_probs(
            probs, mask, epsilon if use_eps else None, potion_epsilon if use_pot_eps else None, choice_uniform
        )
        if actions is None:
            actions = torch.distributions.Categorical(probs=sample_probs).sample()
        chosen_log_prob = torch.log(sample_probs.gather(-1, actions.unsqueeze(-1)).squeeze(-1).clamp_min(1e-12))
        return actions, chosen_log_prob, entropy

    if actions is None:
        actions = torch.distributions.Categorical(probs=probs).sample()
    return actions, log_probs_all.gather(-1, actions.unsqueeze(-1)).squeeze(-1), entropy


def masked_behavior_and_entropy(
    logits: torch.Tensor,
    action_mask: torch.Tensor,
    actions: torch.Tensor,
    *,
    temperature: torch.Tensor | None = None,
    epsilon: torch.Tensor | None = None,
    potion_epsilon: torch.Tensor | None = None,
    choice_uniform: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-sync behavior log_prob (with optional temp/eps/pot_eps) and unscaled (T=1) entropy."""
    mask = action_mask.to(torch.bool)
    raw_f32 = logits.float()
    log_p_unscaled, p_unscaled, entropy = _masked_log_softmax_and_entropy(raw_f32, mask)

    if temperature is None:
        log_p_beh, p_beh = log_p_unscaled, p_unscaled
    else:
        temp_t = temperature.unsqueeze(-1) if temperature.ndim == 1 else temperature
        log_p_beh, p_beh, _ = _masked_log_softmax_and_entropy(raw_f32 / temp_t, mask)

    if epsilon is not None or potion_epsilon is not None:
        sample_p = _mix_exploration_probs(p_beh, mask, epsilon, potion_epsilon, choice_uniform)
        return torch.log(sample_p.gather(-1, actions.unsqueeze(-1)).squeeze(-1).clamp_min(1e-12)), entropy

    return log_p_beh.gather(-1, actions.unsqueeze(-1)).squeeze(-1), entropy


def uniform_cross_entropy(
    logits: torch.Tensor,
    action_mask: torch.Tensor,
    *,
    choice_uniform: bool = True,
) -> torch.Tensor:
    """CE(uniform_ref, base_policy) barrier (SpireNet uniform_kl_by_kind).

    Gradient w.r.t. legal logits is pi(a) - u(a), continuously restoring collapsed
    actions even when pi(a) -> 0. Returns 0 for states with <= 1 legal action.
    """
    mask = action_mask.to(torch.bool)
    n_legal = mask.sum(dim=-1, keepdim=True)
    has_choice = (n_legal > 1).squeeze(-1)
    safe = torch.where(mask, logits.float(), torch.full_like(logits.float(), -1e30))
    log_p = F.log_softmax(safe, dim=-1)
    log_p = torch.where(mask, log_p, torch.zeros_like(log_p))
    if choice_uniform:
        ref = choice_uniform_probs(mask, exclude_discard_potion=True)
        ce = -(ref * log_p).sum(dim=-1)
    else:
        ce = -log_p.sum(dim=-1) / n_legal.squeeze(-1).float().clamp_min(1.0)
    return torch.where(has_choice, ce, torch.zeros_like(ce))
