"""Cross-architecture online distillation from a frozen SpireNet (.pt) teacher into sts2_rl.

Runs a pre-trained SpireNet v2.1 (19M) or 4M EMA checkpoint directly on SpireHost.Obs frames
emitted alongside sts2_rl transitions by Sts2Rl.HeadlessHost (strict POMDP, ResetFlag.HIDDEN
always masked off), projects SpireNet's legal action distribution 1:1 onto sts2_rl's 539-action
space via ActionIdToChoiceIndex, and computes masked KL + HL-Gauss value distillation targets.
"""

from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .action_mask import ACTION_COUNT
from .model import ModelConfig, PolicyValue, hl_gauss_loss

logger = logging.getLogger(__name__)

_WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
_SPIRENET_PY = _WORKSPACE_ROOT / "third_party" / "spirenet" / "py"
_DEFAULT_HOST_VOCAB_DIR = _WORKSPACE_ROOT / "third_party" / "spirenet" / "host" / "vocab"
_DEFAULT_LEGACY_VOCAB = _WORKSPACE_ROOT / "schemas" / "spirenet" / "vocab.json"
_DEFAULT_LOCALIZATION = _WORKSPACE_ROOT / "schemas" / "spirenet" / "fair-localization-eng.json"


def _ensure_spirenet_importable() -> None:
    if _SPIRENET_PY.exists():
        sp = str(_SPIRENET_PY)
        if sp not in sys.path:
            sys.path.insert(0, sp)
    if not os.environ.get("SPIREHOST_LOCALIZATION") and _DEFAULT_LOCALIZATION.exists():
        os.environ["SPIREHOST_LOCALIZATION"] = str(_DEFAULT_LOCALIZATION)


@dataclass(frozen=True)
class SpireNetTeacherConfig:
    checkpoint_path: Path
    phase: int = 0
    pi_coef: float = 1.0
    v_coef: float = 0.5
    fade_updates: int = 400
    strategic_smooth: float = 0.03
    temperature: float = 1.0
    wait_for_release_file: bool = False
    vocab_dir: Path = _DEFAULT_HOST_VOCAB_DIR

    def validate(self) -> None:
        if self.phase not in (0, 1):
            raise ValueError("SpireNetTeacher phase must be 0 or 1")
        if self.pi_coef < 0.0 or self.v_coef < 0.0:
            raise ValueError("pi_coef and v_coef must be non-negative")
        if self.fade_updates < 0:
            raise ValueError("fade_updates must be non-negative")
        if not 0.0 <= self.strategic_smooth < 1.0:
            raise ValueError("strategic_smooth must be in [0, 1)")
        if self.temperature < 0.0:
            raise ValueError("temperature must be non-negative (0 = greedy)")


def project_spire_probs_to_539(
    teacher_logits: np.ndarray,
    n_actions: int,
    action_map: Sequence[tuple[int, int]],
    sts2_mask: np.ndarray | Sequence[bool],
) -> np.ndarray:
    """Project SpireNet logits over [0..n_actions-1] onto a valid 539-dim probability vector."""
    mask = np.asarray(sts2_mask, dtype=np.bool_)
    out = np.zeros((ACTION_COUNT,), dtype=np.float32)
    if n_actions > 0 and action_map:
        sub = np.asarray(teacher_logits[:n_actions], dtype=np.float64)
        finite = np.isfinite(sub)
        if bool(finite.any()):
            m_val = float(np.max(sub[finite]))
            ex = np.where(finite, np.exp(np.clip(sub - m_val, -60.0, 0.0)), 0.0)
            s = float(ex.sum())
            if s > 0.0:
                probs_ci = ex / s
                for aid, ci in action_map:
                    if 0 <= aid < ACTION_COUNT and mask[aid] and 0 <= ci < n_actions:
                        out[aid] = float(probs_ci[ci])
    total = float(out.sum())
    if total > 1e-8:
        out /= total
    else:
        n_legal = int(mask.sum())
        if n_legal > 0:
            out[mask] = 1.0 / float(n_legal)
    return out


class SpireNetTeacher:
    """Frozen SpireNet (4M / 19M v2.1) EMA teacher for cross-architecture distillation."""

    def __init__(
        self,
        config: SpireNetTeacherConfig,
        *,
        device: torch.device,
        use_bf16: bool = True,
    ) -> None:
        config.validate()
        self.config = config
        self.device = device
        self.use_bf16 = bool(use_bf16 and device.type == "cuda")
        self._release_update: int | None = None if config.wait_for_release_file else 0

        _ensure_spirenet_importable()
        from spire.evalpanel import load_catalog, require_localization_tables
        from spire.model import ModelConfig as SpireModelConfig, SpireNet
        from spire.proto import parse_frame
        from spire.schema import ResetFlag, reset_flags_for
        from spire.tokenize import Tokenizer, TokenizerConfig
        from spire.train import build
        from spire.vocab import Vocab
        from spire.vocab_migration import assert_append_only_vocab, assert_same_token_layout

        self._parse_frame = parse_frame
        vocab_path = config.vocab_dir / "vocab.json"
        catalog_path = config.vocab_dir / "catalog.json"
        if not vocab_path.exists() or not catalog_path.exists():
            raise FileNotFoundError(f"SpireHost vocab/catalog not found in {config.vocab_dir}")

        ck = torch.load(config.checkpoint_path, map_location="cpu", weights_only=True)
        extra = ck.get("extra")
        if not extra:
            raise ValueError(f"{config.checkpoint_path}: missing SpireNet 'extra' metadata")

        v_host = Vocab.load(vocab_path)
        tcfg = build(TokenizerConfig, extra["tokenizer"])
        if v_host.hash != extra["vocab_hash"]:
            if not _DEFAULT_LEGACY_VOCAB.exists():
                raise ValueError(
                    f"SpireNet checkpoint vocab_hash=0x{extra['vocab_hash'] & 0xFFFFFFFF:08X} differs from host "
                    f"vocab_hash=0x{v_host.hash & 0xFFFFFFFF:08X} and legacy {_DEFAULT_LEGACY_VOCAB} is missing"
                )
            v_old = Vocab.load(_DEFAULT_LEGACY_VOCAB)
            if v_old.hash != extra["vocab_hash"]:
                raise ValueError(
                    f"SpireNet checkpoint vocab_hash=0x{extra['vocab_hash'] & 0xFFFFFFFF:08X} does not match "
                    f"host or {_DEFAULT_LEGACY_VOCAB}"
                )
            assert_append_only_vocab(v_old, v_host)
            assert_same_token_layout(Tokenizer(v_old, tcfg).layout, Tokenizer(v_host, tcfg).layout)

        catalog = load_catalog(catalog_path, v_host)
        self.tok = Tokenizer(v_host, tcfg)
        mcfg = build(SpireModelConfig, extra["model_config"])
        if (mcfg.tactical_mech or mcfg.class_deck_mech) and catalog is not None:
            require_localization_tables()

        net = SpireNet(self.tok.layout, mcfg, catalog)
        weights = ck["ema"] if "ema" in ck else ck["model"]
        net.load_state_dict(weights, strict=True)
        self.net = net.to(device).eval()
        for p in self.net.parameters():
            p.requires_grad_(False)

        rf = extra.get("actor_reset_flags")
        if rf is None:
            rf = reset_flags_for(
                tcfg.forecast,
                calc=tcfg.calc,
                map_in_combat=tcfg.route_summary,
                known_draw_positions=tcfg.known_draw_positions,
                structured_obs=tcfg.structured_obs,
                public_inputs_v2=tcfg.public_inputs_v2,
            )
        # Strict POMDP: strip ResetFlag.HIDDEN unconditionally.
        self.reset_flags: int = int(rf) & ~int(ResetFlag.HIDDEN)
        self.version: int = int(ck.get("counters", {}).get("version", 0))
        logger.info(
            "Loaded SpireNet teacher %s (ver=%d, params=%s, reset_flags=%d, phase=%d)",
            config.checkpoint_path.name,
            self.version,
            f"{sum(p.numel() for p in self.net.parameters()):,}",
            self.reset_flags,
            config.phase,
        )

    def current_scale(self, update_idx: int, *, run_dir: Path | None = None) -> float:
        if self.config.phase == 0:
            return 1.0
        if self._release_update is None:
            if run_dir is not None and (run_dir / "KICK_RELEASE").exists():
                self._release_update = update_idx
            else:
                return 1.0
        if self.config.fade_updates <= 0:
            return 0.0
        elapsed = max(0, update_idx - self._release_update)
        if elapsed >= self.config.fade_updates:
            return 0.0
        return 1.0 - (elapsed / float(self.config.fade_updates))

    @torch.inference_mode()
    def predict_539(
        self,
        spire_frames: Sequence[bytes],
        spire_action_maps: Sequence[Sequence[tuple[int, int]]],
        action_masks: Sequence[np.ndarray | Sequence[bool]],
        *,
        batch_size: int = 256,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run length-sorted batched SpireNet inference and project onto sts2_rl's 539-action space.

        Returns (teacher_probs_539 [B, 539] float32, teacher_values [B] float32, valid [B] bool).
        """
        bsz = len(spire_frames)
        probs_539 = np.zeros((bsz, ACTION_COUNT), dtype=np.float32)
        values = np.zeros((bsz,), dtype=np.float32)
        valid = np.zeros((bsz,), dtype=np.bool_)

        skip_single_action = self.config.phase == 1 and self.config.v_coef <= 0.0
        active_items: list[tuple[int, int, bytes]] = []
        for i in range(bsz):
            raw = spire_frames[i]
            if not raw:
                continue
            if skip_single_action:
                m = action_masks[i]
                n_leg = int(np.count_nonzero(m)) if isinstance(m, np.ndarray) else sum(1 for x in m if x)
                if n_leg <= 1:
                    continue
            active_items.append((len(raw), i, raw))

        if not active_items:
            return probs_539, values, valid

        # Sort by raw SpireNet frame byte length so every chunk has homogeneous token lengths (minimal padding).
        if len(active_items) > batch_size:
            active_items.sort(key=lambda item: item[0])

        active_indices = [item[1] for item in active_items]
        frames = [self._parse_frame(item[2]) for item in active_items]
        n_actions_list = [int(f.n_actions) for f in frames]

        chunk_cap = max(1, int(batch_size))
        for start in range(0, len(frames), chunk_cap):
            end = min(len(frames), start + chunk_cap)
            sub_frames = frames[start:end]
            enc = self.tok.encode_batch(sub_frames)
            batch_cpu = self.tok.collate_encoded(enc)
            batch_dev = {k: v.to(device=self.device, non_blocking=True) for k, v in batch_cpu.items()}
            with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_bf16):
                out = self.net(batch_dev)

            logits_np = out["logits"].float().cpu().numpy()
            vals_np = out["value"].float().cpu().numpy()
            for local_i in range(end - start):
                global_i = active_indices[start + local_i]
                probs_539[global_i] = project_spire_probs_to_539(
                    logits_np[local_i],
                    n_actions_list[start + local_i],
                    spire_action_maps[global_i],
                    action_masks[global_i],
                )
                values[global_i] = float(vals_np[local_i])
                valid[global_i] = True
        return probs_539, values, valid

    @torch.inference_mode()
    def select_actions_phase0(
        self,
        spire_frames: Sequence[bytes],
        spire_action_maps: Sequence[Sequence[tuple[int, int]]],
        action_masks: Sequence[np.ndarray | Sequence[bool]],
        *,
        characters: Sequence[str] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Select rollout actions directly from the SpireNet teacher (Phase 0 behavior cloning).

        Returns (actions, log_probs, values, max_probs, teacher_probs_539, teacher_values, teacher_valid).
        """
        del characters
        probs_539, t_vals, valid = self.predict_539(spire_frames, spire_action_maps, action_masks)
        bsz = len(spire_frames)
        actions = np.zeros((bsz,), dtype=np.int64)
        log_probs = np.zeros((bsz,), dtype=np.float32)
        max_probs = np.zeros((bsz,), dtype=np.float32)
        temp = float(self.config.temperature)

        for i in range(bsz):
            p = probs_539[i]
            if not valid[i]:
                mask = np.asarray(action_masks[i], dtype=np.bool_)
                legal = np.flatnonzero(mask)
                act = int(legal[0]) if len(legal) > 0 else 0
                actions[i] = act
                log_probs[i] = 0.0
                max_probs[i] = 1.0
                continue
            if temp <= 0.0:
                act = int(np.argmax(p))
                prob = float(max(p[act], 1e-12))
                actions[i] = act
                log_probs[i] = float(np.log(prob))
                max_probs[i] = float(np.max(p))
            else:
                if abs(temp - 1.0) > 1e-6:
                    mask = p > 1e-12
                    scaled = np.zeros_like(p, dtype=np.float64)
                    scaled[mask] = np.power(p[mask].astype(np.float64), 1.0 / temp)
                    s = float(scaled.sum())
                    p_samp = (scaled / s) if s > 0.0 else p.astype(np.float64)
                else:
                    p_samp = p.astype(np.float64)
                    p_samp /= max(float(p_samp.sum()), 1e-12)
                act = int(np.random.choice(ACTION_COUNT, p=p_samp))
                actions[i] = act
                log_probs[i] = float(np.log(max(p_samp[act], 1e-12)))
                max_probs[i] = float(np.max(p_samp))
        return actions, log_probs, t_vals, max_probs, probs_539, t_vals, valid

    def distillation_loss_from_targets(
        self,
        student_pv: PolicyValue,
        action_mask: torch.Tensor,
        teacher_probs: torch.Tensor,
        teacher_values: torch.Tensor,
        teacher_valid: torch.Tensor,
        *,
        is_strategic: torch.Tensor | None = None,
        scale: float = 1.0,
        student_cfg: ModelConfig | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute masked KL(teacher || student) + HL-Gauss/MSE value loss from pre-computed teacher targets."""
        zero = student_pv.value.new_zeros(())
        if scale <= 0.0:
            return zero, zero, zero

        valid_f = teacher_valid.float()
        denom = valid_f.sum()
        if float(denom.item()) <= 0.0:
            return zero, zero, zero

        mask = action_mask.to(torch.bool)
        t_probs = torch.where(mask, teacher_probs.float().clamp_min(0.0), torch.zeros_like(teacher_probs, dtype=torch.float32))
        t_sum = t_probs.sum(dim=-1, keepdim=True)
        n_legal = mask.sum(dim=-1, keepdim=True).float().clamp_min(1.0)
        unif = torch.where(mask, 1.0 / n_legal, torch.zeros_like(t_probs))
        t_probs = torch.where(t_sum > 1e-8, t_probs / t_sum.clamp_min(1e-8), unif)

        if self.config.strategic_smooth > 0.0 and is_strategic is not None:
            eps = torch.where(
                is_strategic.to(torch.bool).unsqueeze(-1) & (n_legal > 1.5),
                torch.full_like(n_legal, self.config.strategic_smooth),
                torch.zeros_like(n_legal),
            )
            t_probs = (1.0 - eps) * t_probs + eps * unif

        s_logits = torch.where(mask, student_pv.logits.float(), torch.full_like(student_pv.logits.float(), float("-inf")))
        s_logp = F.log_softmax(s_logits, dim=-1)
        safe_s_logp = torch.where(mask, s_logp, torch.zeros_like(s_logp))
        t_logp = torch.where(t_probs > 1e-12, torch.log(t_probs.clamp_min(1e-12)), torch.zeros_like(t_probs))
        kl_per = (-(t_probs * safe_s_logp).sum(dim=-1) + (t_probs * t_logp).sum(dim=-1)).clamp_min(0.0)

        has_choice = (mask.sum(dim=-1) > 1).float() * valid_f
        pi_denom = has_choice.sum().clamp_min(1.0)
        pi_kl = (kl_per * has_choice).sum() / pi_denom

        if self.config.v_coef <= 0.0:
            v_loss = zero
        elif student_pv.value_logits is not None and student_cfg is not None and student_cfg.value_bins > 1:
            v_per = hl_gauss_loss(
                student_pv.value_logits,
                teacher_values.float(),
                v_min=student_cfg.value_min,
                v_max=student_cfg.value_max,
                num_bins=student_cfg.value_bins,
                symlog_targets=student_cfg.value_symlog,
                reduction="none",
            )
            v_loss = (v_per * valid_f).sum() / denom.clamp_min(1.0)
        else:
            v_loss = (0.5 * (student_pv.value.float() - teacher_values.float()).pow(2) * valid_f).sum() / denom.clamp_min(1.0)

        total = scale * (self.config.pi_coef * pi_kl + self.config.v_coef * v_loss)
        return total, pi_kl.detach(), v_loss.detach()


def _resolve_character_checkpoint(teacher_dir: Path, character: str) -> Path:
    ch = character.upper()
    matches = sorted(p for p in teacher_dir.glob("*.pt") if p.name.upper().startswith(f"{ch}-") or p.stem.upper() == ch)
    if not matches:
        raise FileNotFoundError(f"No SpireNet checkpoint matching character {ch!r} found in {teacher_dir}")
    # Prefer EMA checkpoint if multiple exist.
    ema_matches = [p for p in matches if "ema" in p.name.lower()]
    return ema_matches[-1] if ema_matches else matches[-1]


class SpireNetMultiTeacher:
    """Routes each character's observations to its dedicated frozen SpireNet v2.1 19M specialist teacher.

    All 6 characters' 19M teachers fit in ~233 MiB of bf16 GPU memory simultaneously, enabling
    unified single-model multi-character distillation across all 6 characters at Ascension 10.
    """

    def __init__(
        self,
        config: SpireNetTeacherConfig,
        *,
        characters: Sequence[str],
        device: torch.device,
        use_bf16: bool = True,
    ) -> None:
        config.validate()
        self.config = config
        self.device = device
        self.teachers: dict[str, SpireNetTeacher] = {}
        self.reset_flags_by_character: dict[str, int] = {}

        base_path = config.checkpoint_path
        if base_path.is_dir():
            for ch in characters:
                ch_u = ch.upper()
                if ch_u in self.teachers:
                    continue
                ckpt_p = _resolve_character_checkpoint(base_path, ch_u)
                sub_cfg = SpireNetTeacherConfig(
                    checkpoint_path=ckpt_p,
                    phase=config.phase,
                    pi_coef=config.pi_coef,
                    v_coef=config.v_coef,
                    fade_updates=config.fade_updates,
                    strategic_smooth=config.strategic_smooth,
                    temperature=config.temperature,
                    wait_for_release_file=config.wait_for_release_file,
                    vocab_dir=config.vocab_dir,
                )
                t = SpireNetTeacher(sub_cfg, device=device, use_bf16=use_bf16)
                self.teachers[ch_u] = t
                self.reset_flags_by_character[ch_u] = t.reset_flags
        else:
            t = SpireNetTeacher(config, device=device, use_bf16=use_bf16)
            for ch in characters:
                ch_u = ch.upper()
                self.teachers[ch_u] = t
                self.reset_flags_by_character[ch_u] = t.reset_flags

        self._default_teacher = next(iter(self.teachers.values()))
        self.reset_flags: int = self._default_teacher.reset_flags
        logger.info(
            "SpireNetMultiTeacher ready for %d character(s): %s",
            len(self.teachers),
            ", ".join(f"{k}(rf={v})" for k, v in self.reset_flags_by_character.items()),
        )

    def current_scale(self, update_idx: int, *, run_dir: Path | None = None) -> float:
        return self._default_teacher.current_scale(update_idx, run_dir=run_dir)

    @torch.inference_mode()
    def predict_539(
        self,
        spire_frames: Sequence[bytes],
        spire_action_maps: Sequence[Sequence[tuple[int, int]]],
        action_masks: Sequence[np.ndarray | Sequence[bool]],
        *,
        characters: Sequence[str] | None = None,
        batch_size: int = 256,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        bsz = len(spire_frames)
        if len(self.teachers) == 1 or characters is None:
            return self._default_teacher.predict_539(
                spire_frames, spire_action_maps, action_masks, batch_size=batch_size
            )

        probs_539 = np.zeros((bsz, ACTION_COUNT), dtype=np.float32)
        values = np.zeros((bsz,), dtype=np.float32)
        valid = np.zeros((bsz,), dtype=np.bool_)

        groups: dict[str, list[int]] = {}
        for i, ch in enumerate(characters):
            groups.setdefault(ch.upper(), []).append(i)

        for ch_u, idxs in groups.items():
            teacher = self.teachers.get(ch_u, self._default_teacher)
            sub_p, sub_v, sub_ok = teacher.predict_539(
                [spire_frames[i] for i in idxs],
                [spire_action_maps[i] for i in idxs],
                [action_masks[i] for i in idxs],
                batch_size=batch_size,
            )
            for li, gi in enumerate(idxs):
                probs_539[gi] = sub_p[li]
                values[gi] = sub_v[li]
                valid[gi] = sub_ok[li]
        return probs_539, values, valid

    @torch.inference_mode()
    def select_actions_phase0(
        self,
        spire_frames: Sequence[bytes],
        spire_action_maps: Sequence[Sequence[tuple[int, int]]],
        action_masks: Sequence[np.ndarray | Sequence[bool]],
        *,
        characters: Sequence[str] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        probs_539, t_vals, valid = self.predict_539(
            spire_frames, spire_action_maps, action_masks, characters=characters
        )
        bsz = len(spire_frames)
        actions = np.zeros((bsz,), dtype=np.int64)
        log_probs = np.zeros((bsz,), dtype=np.float32)
        max_probs = np.zeros((bsz,), dtype=np.float32)
        temp = float(self.config.temperature)

        for i in range(bsz):
            p = probs_539[i]
            if not valid[i]:
                mask = np.asarray(action_masks[i], dtype=np.bool_)
                legal = np.flatnonzero(mask)
                act = int(legal[0]) if len(legal) > 0 else 0
                actions[i] = act
                log_probs[i] = 0.0
                max_probs[i] = 1.0
                continue
            if temp <= 0.0:
                act = int(np.argmax(p))
                actions[i] = act
                log_probs[i] = float(np.log(max(float(p[act]), 1e-12)))
                max_probs[i] = float(np.max(p))
            else:
                if abs(temp - 1.0) > 1e-6:
                    mask = p > 1e-12
                    scaled = np.zeros_like(p, dtype=np.float64)
                    scaled[mask] = np.power(p[mask].astype(np.float64), 1.0 / temp)
                    s = float(scaled.sum())
                    p_samp = (scaled / s) if s > 0.0 else p.astype(np.float64)
                else:
                    p_samp = p.astype(np.float64)
                    p_samp /= max(float(p_samp.sum()), 1e-12)
                act = int(np.random.choice(ACTION_COUNT, p=p_samp))
                actions[i] = act
                log_probs[i] = float(np.log(max(p_samp[act], 1e-12)))
                max_probs[i] = float(np.max(p_samp))
        return actions, log_probs, t_vals, max_probs, probs_539, t_vals, valid

    def distillation_loss_from_targets(
        self,
        student_pv: PolicyValue,
        action_mask: torch.Tensor,
        teacher_probs: torch.Tensor,
        teacher_values: torch.Tensor,
        teacher_valid: torch.Tensor,
        *,
        is_strategic: torch.Tensor | None = None,
        scale: float = 1.0,
        student_cfg: ModelConfig | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._default_teacher.distillation_loss_from_targets(
            student_pv, action_mask, teacher_probs, teacher_values, teacher_valid,
            is_strategic=is_strategic, scale=scale, student_cfg=student_cfg,
        )


__all__ = [
    "SpireNetMultiTeacher",
    "SpireNetTeacher",
    "SpireNetTeacherConfig",
    "project_spire_probs_to_539",
]
