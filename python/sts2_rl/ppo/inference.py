"""Bucketed CUDA Graph inference runner and batched policy action selection."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from ..action_mask import ACTION_COUNT, HAND_SLOTS, POTION_SLOTS, SELECT_OPTION_SLOTS
from ..features import FEATURE_DIM, MAX_TOKENS, FeatureBatch
from ..model import EntityTokenTransformer
from ..observation import MAX_ALLIES, MAX_ENEMIES, ScreenKind
from .batching import SEQ_TENSOR_KEYS, collate_feature_batches
from .config import PopArtNormalizer, screen_lookup_table, uses_distributional_value
from .distributions import is_elite_or_boss_combat, masked_categorical_stats


def _bucket_size(n: int, buckets: tuple[int, ...]) -> int:
    for b in buckets:
        if n <= b:
            return b
    return n


class BucketedInferenceGraph:
    """Fixed-shape token-bucketed CUDA Graph runner for low-overhead rollout inference."""

    _B_BUCKETS: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128, 256)
    _L_BUCKETS: tuple[int, ...] = (32, 64, 96, 128, 192, 256, 384, 512, MAX_TOKENS)
    _MAX_BAN_CARDS: int = 48

    def __init__(self, model: EntityTokenTransformer, *, device: torch.device, use_bf16: bool = True) -> None:
        self.model = model
        self.device = device
        self.use_bf16 = bool(use_bf16 and device.type == "cuda")
        self._graphs: dict[
            tuple[int, int, bool, bool],
            tuple[
                torch.cuda.CUDAGraph,
                dict[str, torch.Tensor],
                torch.Tensor,
                torch.Tensor | None,
                torch.Tensor | None,
                torch.Tensor,
                torch.Tensor,
            ],
        ] = {}
        self._mem_pool = torch.cuda.graph_pool_handle() if (self.device.type == "cuda" and torch.cuda.is_available()) else None
        self._capture_stream = torch.cuda.Stream(device=self.device) if (self.device.type == "cuda" and torch.cuda.is_available()) else None

    def clear(self) -> None:
        self._graphs.clear()

    @torch.inference_mode()
    def forward(
        self,
        inputs: dict[str, torch.Tensor],
        action_mask: torch.Tensor,
        *,
        banned_card_ids: torch.Tensor | None = None,
        plan_id: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len = inputs["token_mask"].shape
        ban_w = int(banned_card_ids.shape[1]) if (banned_card_ids is not None and banned_card_ids.ndim == 2) else 0
        if (
            self.device.type != "cuda"
            or not torch.cuda.is_available()
            or bsz > self._B_BUCKETS[-1]
            or ban_w > self._MAX_BAN_CARDS
        ):
            with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_bf16):
                pv = self.model(
                    **inputs, action_mask=action_mask, banned_card_ids=banned_card_ids, plan_id=plan_id, trim_padding=False
                )
            return pv.logits, pv.value

        b_pad = _bucket_size(bsz, self._B_BUCKETS)
        l_pad = _bucket_size(seq_len, self._L_BUCKETS)
        has_ban = banned_card_ids is not None
        has_plan = plan_id is not None
        key = (b_pad, l_pad, has_ban, has_plan)
        entry = self._graphs.get(key)
        if entry is None:
            static_in: dict[str, torch.Tensor] = {
                "token_features": torch.zeros((b_pad, l_pad, FEATURE_DIM), dtype=torch.float32, device=self.device),
                **{k: torch.zeros((b_pad, l_pad), dtype=torch.int32, device=self.device)
                   for k in ("token_type", "primary_id", "secondary_id", "tertiary_id", "owner_id", "slot_id", "subtype_id")},
                "token_mask": torch.zeros((b_pad, l_pad), dtype=torch.bool, device=self.device),
                "hand_token_idx": torch.full((b_pad, HAND_SLOTS), -1, dtype=torch.int64, device=self.device),
                "potion_token_idx": torch.full((b_pad, POTION_SLOTS), -1, dtype=torch.int64, device=self.device),
                "enemy_token_idx": torch.full((b_pad, MAX_ENEMIES), -1, dtype=torch.int64, device=self.device),
                "ally_token_idx": torch.full((b_pad, MAX_ALLIES), -1, dtype=torch.int64, device=self.device),
                "option_token_idx": torch.full((b_pad, SELECT_OPTION_SLOTS), -1, dtype=torch.int64, device=self.device),
            }
            static_in["token_mask"][:, 0] = True
            static_amask = torch.zeros((b_pad, ACTION_COUNT), dtype=torch.bool, device=self.device)
            static_amask[:, 0] = True
            static_ban = (
                torch.zeros((b_pad, self._MAX_BAN_CARDS), dtype=torch.int64, device=self.device) if has_ban else None
            )
            static_plan = torch.zeros((b_pad,), dtype=torch.int64, device=self.device) if has_plan else None

            self.model.eval()
            self.model.ensure_eval_cache()
            caller_stream = torch.cuda.current_stream(self.device)
            cap_stream = self._capture_stream if self._capture_stream is not None else caller_stream
            cap_stream.wait_stream(caller_stream)
            with torch.cuda.stream(cap_stream):
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
                    _ = self.model(
                        **static_in, action_mask=static_amask,
                        banned_card_ids=static_ban, plan_id=static_plan, trim_padding=False,
                    )
                cap_stream.synchronize()

                graph = torch.cuda.CUDAGraph()
                # Thread-local capture prevents concurrent training on the main thread's default stream
                # from failing with cudaErrorStreamCaptureUnsupported under --double-buffer.
                graph.capture_begin(pool=self._mem_pool, capture_error_mode="thread_local")
                try:
                    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
                        pv_cap = self.model(
                            **static_in, action_mask=static_amask,
                            banned_card_ids=static_ban, plan_id=static_plan, trim_padding=False,
                        )
                    out_logits, out_value = pv_cap.logits, pv_cap.value
                finally:
                    graph.capture_end()
            caller_stream.wait_stream(cap_stream)
            entry = (graph, static_in, static_amask, static_ban, static_plan, out_logits, out_value)
            self._graphs[key] = entry

        self.model.ensure_eval_cache()
        graph, static_in, static_amask, static_ban, static_plan, out_logits, out_value = entry
        for k, t in inputs.items():
            dst = static_in[k]
            if k in SEQ_TENSOR_KEYS:
                dst[:bsz, :seq_len].copy_(t, non_blocking=True)
                if seq_len < l_pad:
                    dst[:bsz, seq_len:].zero_()
                if bsz < b_pad:
                    dst[bsz:].zero_()
            else:
                dst[:bsz].copy_(t, non_blocking=True)
                if bsz < b_pad:
                    dst[bsz:].fill_(-1)
        static_in["token_mask"][:, 0] = True
        static_amask[:bsz].copy_(action_mask, non_blocking=True)
        if bsz < b_pad:
            static_amask[bsz:].zero_()
            static_amask[bsz:, 0] = True
        if static_ban is not None and banned_card_ids is not None:
            static_ban[:bsz, :ban_w].copy_(banned_card_ids, non_blocking=True)
            if ban_w < self._MAX_BAN_CARDS:
                static_ban[:bsz, ban_w:].zero_()
            if bsz < b_pad:
                static_ban[bsz:].zero_()
        if static_plan is not None and plan_id is not None:
            static_plan[:bsz].copy_(plan_id, non_blocking=True)
            if bsz < b_pad:
                static_plan[bsz:].zero_()

        graph.replay()
        return out_logits[:bsz], out_value[:bsz]


@torch.inference_mode()
def select_actions(
    model: EntityTokenTransformer,
    batches: Sequence[FeatureBatch],
    action_masks: Sequence[Sequence[bool]],
    *,
    device: torch.device,
    use_bf16: bool = True,
    greedy: bool = False,
    temperature: float = 1.0,
    combat_temperature: float = 1.0,
    strategic_temperature: float | None = None,
    strategic_epsilon: float = 0.0,
    exploration_by_screen: Sequence[tuple[int, float]] = (),
    potion_exploration_eps: float = 0.0,
    choice_uniform: bool = True,
    popart: PopArtNormalizer | None = None,
    return_max_probs: bool = False,
    banned_card_ids: np.ndarray | torch.Tensor | None = None,
    plan_id: np.ndarray | torch.Tensor | None = None,
    cuda_graph_runner: BucketedInferenceGraph | None = None,
) -> tuple[np.ndarray, ...]:
    """Run batched inference to select actions, log_probs, state values (and optional max_probs)."""
    was_training = model.training
    model.eval()
    try:
        inputs = collate_feature_batches(batches, action_masks, device=device)
        amask = inputs.pop("action_mask")
        ban_t = torch.as_tensor(banned_card_ids, dtype=torch.long, device=device) if banned_card_ids is not None else None
        plan_t = torch.as_tensor(plan_id, dtype=torch.long, device=device) if plan_id is not None else None

        if cuda_graph_runner is not None:
            logits_out, val_out = cuda_graph_runner.forward(inputs, amask, banned_card_ids=ban_t, plan_id=plan_t)
        else:
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16 and device.type == "cuda"):
                pv = model(**inputs, action_mask=amask, banned_card_ids=ban_t, plan_id=plan_t, trim_padding=False)
            logits_out, val_out = pv.logits, pv.value

        safe_logits = torch.where(amask, logits_out.float(), torch.full_like(logits_out.float(), float("-inf")))
        strat_temp = temperature if strategic_temperature is None else strategic_temperature
        eff_temp: float | torch.Tensor = temperature
        if not greedy and (combat_temperature != temperature or strat_temp != temperature):
            if combat_temperature <= 0.0 or strat_temp <= 0.0:
                raise ValueError("combat_temperature and strategic_temperature must be positive")
            is_combat = inputs["subtype_id"][:, 0] == int(ScreenKind.COMBAT)
            eff_temp = torch.where(
                is_combat,
                torch.full((len(batches),), float(combat_temperature), device=device),
                torch.full((len(batches),), float(strat_temp), device=device),
            )

        eff_eps: float | torch.Tensor = 0.0
        if not greedy and (strategic_epsilon > 0.0 or exploration_by_screen):
            screen_ids = inputs["subtype_id"][:, 0].long().clamp(0, max(int(s) for s in ScreenKind))
            eps_tbl = torch.from_numpy(
                screen_lookup_table(
                    exploration_by_screen, default_combat=0.0, default_strategic=strategic_epsilon, default_only_rew_rest=True
                )
            ).to(device=device)
            eff_eps = eps_tbl[screen_ids]

        eff_pot_eps: float | torch.Tensor = 0.0
        if not greedy and potion_exploration_eps > 0.0:
            is_eb = is_elite_or_boss_combat(
                inputs["token_type"], inputs["subtype_id"], inputs["token_features"], inputs["token_mask"]
            )
            eff_pot_eps = torch.where(
                is_eb,
                torch.full((len(batches),), float(potion_exploration_eps), device=device),
                torch.zeros((len(batches),), device=device),
            )

        if greedy:
            actions = safe_logits.argmax(dim=-1)
            _, log_probs, _ = masked_categorical_stats(logits_out, amask, actions=actions, temperature=1.0, validate=False)
        else:
            actions, log_probs, _ = masked_categorical_stats(
                logits_out, amask, actions=None, temperature=eff_temp, epsilon=eff_eps,
                potion_epsilon=eff_pot_eps, choice_uniform=choice_uniform, validate=False,
            )

        vals = val_out.float()
        if popart is not None and not uses_distributional_value(model):
            vals = popart.denormalize(vals)

        if return_max_probs:
            scaled = safe_logits if greedy else safe_logits / (eff_temp.unsqueeze(-1) if isinstance(eff_temp, torch.Tensor) else eff_temp)
            max_probs_t = F.softmax(scaled, dim=-1).max(dim=-1).values
            packed = torch.stack([actions.to(torch.float32), log_probs, vals, max_probs_t], dim=0).cpu().numpy()
            return packed[0].astype(np.int64), packed[1].astype(np.float32, copy=False), packed[2].astype(np.float32, copy=False), packed[3].astype(np.float32, copy=False)

        packed = torch.stack([actions.to(torch.float32), log_probs, vals], dim=0).cpu().numpy()
        return packed[0].astype(np.int64), packed[1].astype(np.float32, copy=False), packed[2].astype(np.float32, copy=False)
    finally:
        if was_training:
            model.train()
