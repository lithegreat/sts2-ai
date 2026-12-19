"""Bucketed static-shape CUDA Graph runner for PPO forward + loss + backward micro-steps.

Mirrors SpireNet's MicroStepper (spire/trainstep.py): each padded (B_pad, L_pad) bucket captures
forward, masked PPO/value/aux/entropy/uniform-KL losses, backward gradient accumulation into
persistent .grad buffers, and device-side diagnostics accumulation into one CUDA Graph replay,
removing Python/WDDM kernel-launch overhead on Windows single-GPU training.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from ..action_mask import ACTION_COUNT, HAND_SLOTS, POTION_SLOTS, SELECT_OPTION_SLOTS
from ..features import FEATURE_DIM, IDX as FEAT_IDX, MAX_TOKENS
from ..model import EntityTokenTransformer, hl_gauss_loss
from ..observation import MAX_ALLIES, MAX_ENEMIES, ScreenKind
from .batching import SEQ_TENSOR_KEYS
from .config import PPOConfig, REST_ENTROPY_HP_THRESHOLD
from .distributions import masked_behavior_and_entropy, masked_categorical_stats, uniform_cross_entropy


def _bucket_size(n: int, buckets: tuple[int, ...]) -> int:
    for b in buckets:
        if n <= b:
            return b
    return n


@dataclass
class _CapturedBucket:
    graph: torch.cuda.CUDAGraph
    static_in: dict[str, torch.Tensor]
    static_amask: torch.Tensor
    actions: torch.Tensor
    old_log_probs: torch.Tensor
    old_values: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor
    ent_weights: torch.Tensor
    ukl_weights: torch.Tensor
    win_t: torch.Tensor
    win_m: torch.Tensor
    hp_t: torch.Tensor
    hp_m: torch.Tensor
    fl_t: torch.Tensor
    fl_m: torch.Tensor
    valid_f: torch.Tensor
    beh_temp: torch.Tensor
    beh_eps: torch.Tensor
    # [mb_pol, mb_n, mb_win_d, mb_hp_d, mb_fl_d, eff_ent_coef]
    scalars: torch.Tensor
    stats_acc: torch.Tensor
    epoch_kl_acc: torch.Tensor
    mb_kl_acc: torch.Tensor


class BucketedTrainStepGraph:
    """Static-shape bucketed CUDA Graph runner for PPO micro-batch forward + loss + backward."""

    _B_BUCKETS: tuple[int, ...] = (16, 32, 64, 128, 256, 512)
    _L_BUCKETS: tuple[int, ...] = (24, 32, 48, 64, 96, 128, 192, 256, 384, 512, MAX_TOKENS)

    def __init__(
        self,
        model: EntityTokenTransformer,
        config: PPOConfig,
        *,
        device: torch.device,
    ) -> None:
        self.model = model
        self.config = config
        self.device = device
        self.use_bf16 = bool(config.use_bf16 and device.type == "cuda")
        self._buckets: dict[tuple[int, int, bool, bool], _CapturedBucket] = {}
        self._mem_pool = (
            torch.cuda.graph_pool_handle() if (device.type == "cuda" and torch.cuda.is_available()) else None
        )
        self._capture_stream = (
            torch.cuda.Stream(device=device) if (device.type == "cuda" and torch.cuda.is_available()) else None
        )
        # Persistent device accumulators shared across all captured buckets.
        self.stats_acc = torch.zeros(20, dtype=torch.float64, device=device)
        self.epoch_kl_acc = torch.zeros((), dtype=torch.float64, device=device)
        self.mb_kl_acc = torch.zeros((), dtype=torch.float64, device=device)
        try:
            self._scalars_host = torch.zeros((7,), dtype=torch.float32, pin_memory=(device.type == "cuda"))
        except RuntimeError:
            self._scalars_host = torch.zeros((7,), dtype=torch.float32)

    def clear(self) -> None:
        self._buckets.clear()

    def ensure_persistent_grads(self) -> None:
        """Allocate fixed-address zero .grad buffers once so captured backward graphs always accumulate safely."""
        for p in self.model.parameters():
            if p.requires_grad and p.grad is None:
                p.grad = torch.zeros_like(p)

    def zero_grads_in_place(self) -> None:
        """Zero persistent .grad buffers in place without changing tensor addresses."""
        for p in self.model.parameters():
            if p.requires_grad:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                else:
                    p.grad.zero_()

    def can_run(
        self,
        bsz: int,
        *,
        has_conditioning: bool,
        has_kickstart: bool,
        has_taste: bool,
        has_removal: bool,
        has_potion_eps: bool,
    ) -> bool:
        return (
            self.device.type == "cuda"
            and torch.cuda.is_available()
            and self.model.config.dropout == 0.0
            and bsz <= self._B_BUCKETS[-1]
            and not has_conditioning
            and not has_kickstart
            and not has_taste
            and not has_removal
            and not has_potion_eps
        )

    def _run_body(
        self,
        static_in: dict[str, torch.Tensor],
        static_amask: torch.Tensor,
        actions: torch.Tensor,
        old_log_probs: torch.Tensor,
        old_values: torch.Tensor,
        advantages: torch.Tensor,
        returns: torch.Tensor,
        ent_weights: torch.Tensor,
        ukl_weights: torch.Tensor,
        win_t: torch.Tensor,
        win_m: torch.Tensor,
        hp_t: torch.Tensor,
        hp_m: torch.Tensor,
        fl_t: torch.Tensor,
        fl_m: torch.Tensor,
        valid_f: torch.Tensor,
        beh_temp: torch.Tensor,
        beh_eps: torch.Tensor,
        scalars: torch.Tensor,
        *,
        use_behavior_mix: bool,
        use_ukl: bool,
    ) -> None:
        cfg = self.config
        mb_pol = scalars[0]
        mb_n = scalars[1]
        mb_win_d = scalars[2]
        mb_hp_d = scalars[3]
        mb_fl_d = scalars[4]
        eff_ent_coef = scalars[5]
        zero = scalars[6]

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
            pv = self.model(**static_in, action_mask=static_amask, trim_padding=False)

        if use_behavior_mix:
            new_log_probs, entropy = masked_behavior_and_entropy(
                pv.logits, static_amask, actions,
                temperature=beh_temp,
                epsilon=beh_eps,
                potion_epsilon=None,
                choice_uniform=cfg.use_choice_uniform,
            )
        else:
            _, new_log_probs, entropy = masked_categorical_stats(pv.logits, static_amask, actions=actions, validate=False)

        has_choice_b = (static_amask.sum(dim=-1) > 1) & (valid_f > 0.5)
        has_choice_f = has_choice_b.float()

        log_ratio = new_log_probs - old_log_probs
        ratio = torch.exp(log_ratio.clamp(-20.0, 20.0))
        pg_per = -torch.min(advantages * ratio, advantages * torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps))
        pg_loss = (pg_per * has_choice_f).sum() / mb_pol

        if pv.value_logits is not None and self.model.config.value_bins > 1:
            v_per = hl_gauss_loss(
                pv.value_logits,
                returns,
                v_min=self.model.config.value_min,
                v_max=self.model.config.value_max,
                num_bins=self.model.config.value_bins,
                symlog_targets=self.model.config.value_symlog,
                reduction="none",
            )
        else:
            values_f32 = pv.value.float()
            if cfg.value_clip_eps > 0.0:
                v_clipped = old_values + torch.clamp(values_f32 - old_values, -cfg.value_clip_eps, cfg.value_clip_eps)
                v_per = 0.5 * torch.max((values_f32 - returns).pow(2), (v_clipped - returns).pow(2))
            else:
                v_per = 0.5 * (values_f32 - returns).pow(2)
        v_loss = (v_per * valid_f).sum() / mb_n

        if cfg.aux_coef > 0.0 and pv.win_logit is not None:
            wm = win_m * valid_f
            bce = F.binary_cross_entropy_with_logits(pv.win_logit.float(), win_t, reduction="none")
            aux_loss = torch.where(mb_win_d > 0.0, (bce * wm).sum() / mb_win_d.clamp_min(1.0), zero)
            if pv.post_hp_logit is not None:
                hm = hp_m * valid_f
                mse_hp = (torch.sigmoid(pv.post_hp_logit.float()) - hp_t).pow(2)
                aux_loss = aux_loss + torch.where(mb_hp_d > 0.0, (mse_hp * hm).sum() / mb_hp_d.clamp_min(1.0), zero)
            if pv.rem_floors_logit is not None:
                fm = fl_m * valid_f
                mse_fl = (torch.sigmoid(pv.rem_floors_logit.float()) - fl_t).pow(2)
                aux_loss = aux_loss + torch.where(mb_fl_d > 0.0, (mse_fl * fm).sum() / mb_fl_d.clamp_min(1.0), zero)
        else:
            aux_loss = zero

        weighted_entropy = (entropy * ent_weights * has_choice_f).sum() / mb_pol
        if use_ukl:
            ukl_loss = (
                uniform_cross_entropy(pv.logits, static_amask, choice_uniform=cfg.use_choice_uniform)
                * ukl_weights
                * valid_f
            ).sum() / mb_pol
        else:
            ukl_loss = zero

        loss = pg_loss + cfg.vf_coef * v_loss + cfg.aux_coef * aux_loss - eff_ent_coef * weighted_entropy + ukl_loss
        loss.backward()

        with torch.no_grad():
            approx_kl_t = (((ratio - 1.0) - log_ratio) * has_choice_f).sum() / mb_pol
            clip_frac_t = (((ratio - 1.0).abs() > cfg.clip_eps).float() * has_choice_f).sum() / mb_pol
            mb_screens = static_in["subtype_id"][:, 0]
            is_c = ((mb_screens == int(ScreenKind.COMBAT)) & has_choice_b).to(torch.float64)
            is_s = ((mb_screens != int(ScreenKind.COMBAT)) & has_choice_b).to(torch.float64)
            is_rew = ((mb_screens == int(ScreenKind.REWARD)) & has_choice_b).to(torch.float64)
            is_rest = (
                (mb_screens == int(ScreenKind.REST_SITE))
                & has_choice_b
                & (static_in["token_features"][:, 0, FEAT_IDX["hp_ratio"]] < REST_ENTROPY_HP_THRESHOLD)
            ).to(torch.float64)
            ent64 = entropy.detach().to(torch.float64)

            self.stats_acc[0] += pg_loss.detach().to(torch.float64)
            self.stats_acc[1] += v_loss.detach().to(torch.float64)
            self.stats_acc[2] += aux_loss.detach().to(torch.float64)
            self.stats_acc[3] += (entropy.detach() * has_choice_f).sum().to(torch.float64) / mb_pol
            self.stats_acc[4] += loss.detach().to(torch.float64)
            self.stats_acc[5] += approx_kl_t.to(torch.float64)
            self.stats_acc[6] += clip_frac_t.to(torch.float64)
            self.stats_acc[8] += (ent64 * is_c).sum()
            self.stats_acc[9] += is_c.sum()
            self.stats_acc[10] += (ent64 * is_s).sum()
            self.stats_acc[11] += is_s.sum()
            self.stats_acc[12] += (ent64 * is_rew).sum()
            self.stats_acc[13] += is_rew.sum()
            self.stats_acc[14] += (ent64 * is_rest).sum()
            self.stats_acc[15] += is_rest.sum()
            self.stats_acc[18] += (~torch.isfinite(loss.detach())).to(torch.float64)
            self.stats_acc[19] += ukl_loss.detach().to(torch.float64)
            self.epoch_kl_acc += approx_kl_t.to(torch.float64)
            self.mb_kl_acc += approx_kl_t.to(torch.float64)

    def _get_or_capture(self, b_pad: int, l_pad: int, *, use_behavior_mix: bool, use_ukl: bool) -> _CapturedBucket:
        key = (b_pad, l_pad, use_behavior_mix, use_ukl)
        bucket = self._buckets.get(key)
        if bucket is not None:
            return bucket

        dev = self.device
        static_in: dict[str, torch.Tensor] = {
            "token_features": torch.zeros((b_pad, l_pad, FEATURE_DIM), dtype=torch.float32, device=dev),
            **{
                k: torch.zeros((b_pad, l_pad), dtype=torch.int32, device=dev)
                for k in ("token_type", "primary_id", "secondary_id", "tertiary_id", "owner_id", "slot_id", "subtype_id")
            },
            "token_mask": torch.zeros((b_pad, l_pad), dtype=torch.bool, device=dev),
            "hand_token_idx": torch.full((b_pad, HAND_SLOTS), -1, dtype=torch.int64, device=dev),
            "potion_token_idx": torch.full((b_pad, POTION_SLOTS), -1, dtype=torch.int64, device=dev),
            "enemy_token_idx": torch.full((b_pad, MAX_ENEMIES), -1, dtype=torch.int64, device=dev),
            "ally_token_idx": torch.full((b_pad, MAX_ALLIES), -1, dtype=torch.int64, device=dev),
            "option_token_idx": torch.full((b_pad, SELECT_OPTION_SLOTS), -1, dtype=torch.int64, device=dev),
        }
        static_in["token_mask"][:, 0] = True
        static_amask = torch.zeros((b_pad, ACTION_COUNT), dtype=torch.bool, device=dev)
        static_amask[:, 0] = True

        actions = torch.zeros((b_pad,), dtype=torch.int64, device=dev)
        old_log_probs = torch.zeros((b_pad,), dtype=torch.float32, device=dev)
        old_values = torch.zeros((b_pad,), dtype=torch.float32, device=dev)
        advantages = torch.zeros((b_pad,), dtype=torch.float32, device=dev)
        returns = torch.zeros((b_pad,), dtype=torch.float32, device=dev)
        ent_weights = torch.ones((b_pad,), dtype=torch.float32, device=dev)
        ukl_weights = torch.zeros((b_pad,), dtype=torch.float32, device=dev)
        win_t = torch.zeros((b_pad,), dtype=torch.float32, device=dev)
        win_m = torch.zeros((b_pad,), dtype=torch.float32, device=dev)
        hp_t = torch.zeros((b_pad,), dtype=torch.float32, device=dev)
        hp_m = torch.zeros((b_pad,), dtype=torch.float32, device=dev)
        fl_t = torch.zeros((b_pad,), dtype=torch.float32, device=dev)
        fl_m = torch.zeros((b_pad,), dtype=torch.float32, device=dev)
        valid_f = torch.zeros((b_pad,), dtype=torch.float32, device=dev)
        beh_temp = torch.ones((b_pad,), dtype=torch.float32, device=dev)
        beh_eps = torch.zeros((b_pad,), dtype=torch.float32, device=dev)
        scalars = torch.tensor([1.0, float(b_pad), 1.0, 1.0, 1.0, float(self.config.ent_coef), 0.0], dtype=torch.float32, device=dev)

        self.ensure_persistent_grads()
        # Save live grads & accumulators before warmup/capture so capture leaves training state untouched.
        saved_grads = [p.grad.clone() for p in self.model.parameters() if p.requires_grad and p.grad is not None]
        saved_stats = self.stats_acc.clone()
        saved_ekl = self.epoch_kl_acc.clone()
        saved_mkl = self.mb_kl_acc.clone()

        caller_stream = torch.cuda.current_stream(dev)
        cap_stream = self._capture_stream if self._capture_stream is not None else caller_stream
        cap_stream.wait_stream(caller_stream)
        with torch.cuda.stream(cap_stream):
            # Two warmup passes populate cuBLAS/SDPA workspaces before capture.
            for _ in range(2):
                self._run_body(
                    static_in, static_amask, actions, old_log_probs, old_values, advantages, returns,
                    ent_weights, ukl_weights, win_t, win_m, hp_t, hp_m, fl_t, fl_m, valid_f,
                    beh_temp, beh_eps, scalars, use_behavior_mix=use_behavior_mix, use_ukl=use_ukl,
                )
            cap_stream.synchronize()

            graph = torch.cuda.CUDAGraph()
            graph.capture_begin(pool=self._mem_pool, capture_error_mode="thread_local")
            try:
                self._run_body(
                    static_in, static_amask, actions, old_log_probs, old_values, advantages, returns,
                    ent_weights, ukl_weights, win_t, win_m, hp_t, hp_m, fl_t, fl_m, valid_f,
                    beh_temp, beh_eps, scalars, use_behavior_mix=use_behavior_mix, use_ukl=use_ukl,
                )
            finally:
                graph.capture_end()
        caller_stream.wait_stream(cap_stream)

        # Restore live grads & accumulators modified by dummy warmup/capture.
        gi = 0
        for p in self.model.parameters():
            if p.requires_grad and p.grad is not None:
                p.grad.copy_(saved_grads[gi])
                gi += 1
        self.stats_acc.copy_(saved_stats)
        self.epoch_kl_acc.copy_(saved_ekl)
        self.mb_kl_acc.copy_(saved_mkl)

        bucket = _CapturedBucket(
            graph=graph,
            static_in=static_in,
            static_amask=static_amask,
            actions=actions,
            old_log_probs=old_log_probs,
            old_values=old_values,
            advantages=advantages,
            returns=returns,
            ent_weights=ent_weights,
            ukl_weights=ukl_weights,
            win_t=win_t,
            win_m=win_m,
            hp_t=hp_t,
            hp_m=hp_m,
            fl_t=fl_t,
            fl_m=fl_m,
            valid_f=valid_f,
            beh_temp=beh_temp,
            beh_eps=beh_eps,
            scalars=scalars,
            stats_acc=self.stats_acc,
            epoch_kl_acc=self.epoch_kl_acc,
            mb_kl_acc=self.mb_kl_acc,
        )
        self._buckets[key] = bucket
        return bucket

    def run_microbatch(
        self,
        *,
        batch_inputs: dict[str, torch.Tensor],
        amask: torch.Tensor,
        actions: torch.Tensor,
        old_log_probs: torch.Tensor,
        old_values: torch.Tensor,
        advantages: torch.Tensor,
        returns: torch.Tensor,
        ent_weights: torch.Tensor,
        ukl_weights: torch.Tensor | None,
        win_t: torch.Tensor,
        win_m: torch.Tensor,
        hp_t: torch.Tensor,
        hp_m: torch.Tensor,
        fl_t: torch.Tensor,
        fl_m: torch.Tensor,
        beh_temp: torch.Tensor | None,
        beh_eps: torch.Tensor | None,
        mb_pol: float,
        mb_n: float,
        mb_win_d: float,
        mb_hp_d: float,
        mb_fl_d: float,
        eff_ent_coef: float,
    ) -> None:
        bsz, seq_len = batch_inputs["token_mask"].shape
        b_pad = _bucket_size(bsz, self._B_BUCKETS)
        l_pad = _bucket_size(seq_len, self._L_BUCKETS)
        use_behavior_mix = (beh_temp is not None) or (beh_eps is not None)
        use_ukl = ukl_weights is not None
        bucket = self._get_or_capture(b_pad, l_pad, use_behavior_mix=use_behavior_mix, use_ukl=use_ukl)

        for k, t in batch_inputs.items():
            dst = bucket.static_in[k]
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
        bucket.static_in["token_mask"][:, 0] = True
        bucket.static_amask[:bsz].copy_(amask, non_blocking=True)
        if bsz < b_pad:
            bucket.static_amask[bsz:].zero_()
            bucket.static_amask[bsz:, 0] = True

        bucket.actions[:bsz].copy_(actions, non_blocking=True)
        bucket.old_log_probs[:bsz].copy_(old_log_probs, non_blocking=True)
        bucket.old_values[:bsz].copy_(old_values, non_blocking=True)
        bucket.advantages[:bsz].copy_(advantages, non_blocking=True)
        bucket.returns[:bsz].copy_(returns, non_blocking=True)
        bucket.ent_weights[:bsz].copy_(ent_weights, non_blocking=True)
        bucket.win_t[:bsz].copy_(win_t, non_blocking=True)
        bucket.win_m[:bsz].copy_(win_m, non_blocking=True)
        bucket.hp_t[:bsz].copy_(hp_t, non_blocking=True)
        bucket.hp_m[:bsz].copy_(hp_m, non_blocking=True)
        bucket.fl_t[:bsz].copy_(fl_t, non_blocking=True)
        bucket.fl_m[:bsz].copy_(fl_m, non_blocking=True)
        bucket.valid_f[:bsz].fill_(1.0)
        if bsz < b_pad:
            bucket.actions[bsz:].zero_()
            bucket.old_log_probs[bsz:].zero_()
            bucket.old_values[bsz:].zero_()
            bucket.advantages[bsz:].zero_()
            bucket.returns[bsz:].zero_()
            bucket.ent_weights[bsz:].zero_()
            bucket.win_t[bsz:].zero_()
            bucket.win_m[bsz:].zero_()
            bucket.hp_t[bsz:].zero_()
            bucket.hp_m[bsz:].zero_()
            bucket.fl_t[bsz:].zero_()
            bucket.fl_m[bsz:].zero_()
            bucket.valid_f[bsz:].zero_()

        if use_ukl and ukl_weights is not None:
            bucket.ukl_weights[:bsz].copy_(ukl_weights, non_blocking=True)
            if bsz < b_pad:
                bucket.ukl_weights[bsz:].zero_()

        if use_behavior_mix:
            if beh_temp is not None:
                bucket.beh_temp[:bsz].copy_(beh_temp, non_blocking=True)
                if bsz < b_pad:
                    bucket.beh_temp[bsz:].fill_(1.0)
            else:
                bucket.beh_temp.fill_(1.0)
            if beh_eps is not None:
                bucket.beh_eps[:bsz].copy_(beh_eps, non_blocking=True)
                if bsz < b_pad:
                    bucket.beh_eps[bsz:].zero_()
            else:
                bucket.beh_eps.zero_()

        sh = self._scalars_host
        sh[0] = mb_pol
        sh[1] = mb_n
        sh[2] = mb_win_d
        sh[3] = mb_hp_d
        sh[4] = mb_fl_d
        sh[5] = eff_ent_coef
        sh[6] = 0.0
        bucket.scalars.copy_(sh, non_blocking=True)
        bucket.graph.replay()
