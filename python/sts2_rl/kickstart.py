"""Kickstart policy + value distillation (small teacher -> larger student, SpireNet style).

Supports:
- Phase 0: teacher generates rollouts while student imitates teacher's masked policy + value.
- Phase 1: student generates rollouts while teacher KL + value anchor stays active until
  optional KICK_RELEASE marker (or immediately) and fades linearly to 0 over fade_updates.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from .model import EntityTokenTransformer, ModelConfig, PolicyValue, hl_gauss_loss
from .ppo import load_checkpoint


@dataclass(frozen=True)
class KickstartConfig:
    teacher_path: Path | None = None
    phase: int = 1
    pi_coef: float = 1.0
    v_coef: float = 0.5
    fade_updates: int = 1200
    strategic_smooth: float = 0.05
    wait_for_release_file: bool = False

    def validate(self) -> None:
        if self.phase not in (0, 1):
            raise ValueError("kickstart phase must be 0 or 1")
        if self.pi_coef < 0.0 or self.v_coef < 0.0:
            raise ValueError("kickstart coefficients must be non-negative")
        if self.fade_updates < 0:
            raise ValueError("fade_updates must be non-negative")
        if not 0.0 <= self.strategic_smooth < 1.0:
            raise ValueError("strategic_smooth must be in [0, 1)")


class KickstartTeacher:
    """Frozen teacher wrapper computing masked policy KL & value distillation losses."""

    def __init__(
        self,
        config: KickstartConfig,
        *,
        device: torch.device,
        teacher_model: EntityTokenTransformer | None = None,
    ) -> None:
        config.validate()
        self.config = config
        self.device = device
        self._release_update: int | None = None if config.wait_for_release_file else 0

        if teacher_model is not None:
            self.model = teacher_model.to(device)
        elif config.teacher_path is not None:
            ckpt = load_checkpoint(config.teacher_path, map_location=device)
            raw_cfg = dict(ckpt["model_config"])
            if "value_bins" not in raw_cfg:
                raw_cfg["value_bins"] = 1
            raw_cfg.setdefault("value_symlog", False)
            # Fill defaults cleanly when loading older v2 checkpoints.
            for k in ("use_film", "use_owner_pooling", "use_additive_pointer", "use_static_prior", "use_deck_relic_mech"):
                raw_cfg.setdefault(k, False)
            t_cfg = ModelConfig(**raw_cfg)
            self.model = EntityTokenTransformer(t_cfg).to(device)
            weights = ckpt.get("ema_state") or ckpt["model_state"]
            self.model.load_state_dict(weights, strict=False)
        else:
            raise ValueError("either teacher_model or config.teacher_path must be provided")

        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    def current_scale(self, update_idx: int, *, run_dir: Path | None = None) -> float:
        """Return multiplier in [0, 1] for teacher distillation loss at update_idx."""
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

    @torch.no_grad()
    def predict(
        self,
        inputs: dict[str, torch.Tensor],
        action_mask: torch.Tensor,
    ) -> PolicyValue:
        t_feat_dim = self.model.config.feature_dim
        if inputs["token_features"].shape[-1] != t_feat_dim:
            trimmed = dict(inputs)
            trimmed["token_features"] = inputs["token_features"][..., :t_feat_dim]
            return self.model(**trimmed, action_mask=action_mask, trim_padding=False)
        return self.model(**inputs, action_mask=action_mask, trim_padding=False)

    def distillation_loss(
        self,
        student_pv: PolicyValue,
        inputs: dict[str, torch.Tensor],
        action_mask: torch.Tensor,
        *,
        is_strategic: torch.Tensor | None = None,
        scale: float = 1.0,
        student_cfg: ModelConfig | None = None,
        return_tensors: bool = False,
    ) -> tuple[torch.Tensor, float | torch.Tensor, float | torch.Tensor]:
        """Compute scaled (total_loss, pi_kl, v_loss)."""
        if scale <= 0.0:
            zero = student_pv.value.new_zeros(())
            return (zero, zero, zero) if return_tensors else (zero, 0.0, 0.0)

        mask = action_mask.to(torch.bool)
        with torch.no_grad():
            t_pv = self.predict(inputs, mask)
            t_logits = torch.where(mask, t_pv.logits.float(), torch.full_like(t_pv.logits.float(), float("-inf")))
            t_probs = torch.where(mask, F.softmax(t_logits, dim=-1), torch.zeros_like(t_logits))
            if self.config.strategic_smooth > 0.0 and is_strategic is not None:
                n_legal = mask.sum(dim=-1, keepdim=True).float().clamp_min(1.0)
                unif = torch.where(mask, 1.0 / n_legal, torch.zeros_like(t_probs))
                eps = torch.where(
                    is_strategic.to(torch.bool).unsqueeze(-1) & (n_legal > 1.5),
                    torch.full_like(n_legal, self.config.strategic_smooth),
                    torch.zeros_like(n_legal),
                )
                t_probs = (1.0 - eps) * t_probs + eps * unif
            t_val = t_pv.value.float()

        s_logits = torch.where(mask, student_pv.logits.float(), torch.full_like(student_pv.logits.float(), float("-inf")))
        s_logp = F.log_softmax(s_logits, dim=-1)
        # Cross-entropy H(t_probs, s_probs) over legal actions (masked safely against 0 * -inf).
        safe_s_logp = torch.where(mask, s_logp, torch.zeros_like(s_logp))
        pi_ce = -(t_probs * safe_s_logp).sum(dim=-1).mean()
        # Subtract teacher entropy so metric is true KL(teacher || student) >= 0.
        t_logp = torch.where(t_probs > 1e-12, torch.log(t_probs.clamp_min(1e-12)), torch.zeros_like(t_probs))
        t_ent = -(t_probs * t_logp).sum(dim=-1).mean()
        pi_kl = (pi_ce - t_ent).clamp_min(0.0)

        if student_pv.value_logits is not None and student_cfg is not None and student_cfg.value_bins > 1:
            v_loss = hl_gauss_loss(
                student_pv.value_logits,
                t_val,
                v_min=student_cfg.value_min,
                v_max=student_cfg.value_max,
                num_bins=student_cfg.value_bins,
                symlog_targets=student_cfg.value_symlog,
            )
        else:
            v_loss = 0.5 * ((student_pv.value.float() - t_val) ** 2).mean()

        total = scale * (self.config.pi_coef * pi_kl + self.config.v_coef * v_loss)
        if return_tensors:
            return total, pi_kl.detach(), v_loss.detach()
        return total, float(pi_kl.detach().item()), float(v_loss.detach().item())


__all__ = ["KickstartConfig", "KickstartTeacher"]
