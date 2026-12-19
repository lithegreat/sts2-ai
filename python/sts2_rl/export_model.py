"""Export EntityTokenTransformer PyTorch weights to compact FP16 .s2m format for pure-C# inference."""

from __future__ import annotations

import argparse
import struct
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from .model import EntityTokenTransformer, ModelConfig
from .ppo import PopArtNormalizer, load_checkpoint

S2AI_MAGIC = b"S2AI"
S2AI_VERSION = 3
# Header: magic(4s) + version(u32) + 12 x u32 config fields + tensor_count(u32)
_HEADER_STRUCT = struct.Struct("<4sI12II")


def _tensor_order(
    cfg: ModelConfig,
    *,
    include_value_bins: bool = False,
) -> list[str]:
    names = [
        "feature_proj.weight",
        "feature_proj.bias",
        "entity_embedding.weight",
        "secondary_proj.weight",
        "tertiary_proj.weight",
        "type_embedding.weight",
        "owner_embedding.weight",
        "slot_embedding.weight",
        "subtype_embedding.weight",
    ]
    if cfg.use_deck_relic_mech:
        names.extend(
            [
                "deck_mech_table",
                "deck_mech_proj.weight",
                "relic_counter_emb.weight",
                "relic_global_proj.weight",
                "power_amt_emb.weight",
            ]
        )
    if cfg.use_owner_pooling:
        names.extend(
            [
                "child_pool.0.weight",
                "child_pool.0.bias",
                "child_pool.1.weight",
                "child_pool.1.bias",
                "child_pool.3.weight",
                "child_pool.3.bias",
            ]
        )
    if cfg.use_film:
        names.extend(
            [
                "cond_char_proj.weight",
                "cond_char_proj.bias",
                "cond_scalar_proj.weight",
                "cond_scalar_proj.bias",
                "cond_mlp.1.weight",
                "cond_mlp.1.bias",
            ]
        )
    for i in range(cfg.n_layers):
        p = f"blocks.{i}"
        names.extend(
            [
                f"{p}.norm1.weight",
                f"{p}.norm1.bias",
                f"{p}.qkv.weight",
                f"{p}.qkv.bias",
                f"{p}.out_proj.weight",
                f"{p}.out_proj.bias",
                f"{p}.norm2.weight",
                f"{p}.norm2.bias",
                f"{p}.ffn.up.weight",
                f"{p}.ffn.up.bias",
                f"{p}.ffn.down.weight",
                f"{p}.ffn.down.bias",
                *([f"{p}.film.weight", f"{p}.film.bias"] if cfg.use_film else []),
            ]
        )
    names.extend(
        [
            "final_norm.weight",
            "final_norm.bias",
            "context_proj.0.weight",
            "context_proj.0.bias",
            "context_proj.2.weight",
            "context_proj.2.bias",
            "value_head.weight",
            "value_head.bias",
            *(["value_bin_centers"] if include_value_bins else []),
            "win_prob_head.weight",
            "win_prob_head.bias",
            "post_hp_head.weight",
            "post_hp_head.bias",
            "rem_floors_head.weight",
            "rem_floors_head.bias",
            "end_turn_head.weight",
            "end_turn_head.bias",
            "no_target_key.weight",
            "no_target_key.bias",
            "enemy_target_key.weight",
            "enemy_target_key.bias",
            "ally_target_key.weight",
            "ally_target_key.bias",
            "card_query.weight",
            "card_query.bias",
            "card_bias.weight",
            "card_bias.bias",
            "potion_query.weight",
            "potion_query.bias",
            "potion_bias.weight",
            "potion_bias.bias",
            "discard_potion_head.weight",
            "discard_potion_head.bias",
            "option_head.weight",
            "option_head.bias",
            *(
                [
                    "ctx_pointer_key.weight",
                    "ctx_pointer_key.bias",
                    "option_add_q.weight",
                    "option_add_q.bias",
                    "pointer_add_score.weight",
                ]
                if cfg.use_additive_pointer
                else []
            ),
        ]
    )
    return names


def export_model_to_s2m(
    model: EntityTokenTransformer,
    output_path: Path,
    *,
    dtype: str = "fp16",
) -> Path:
    """Serialize EntityTokenTransformer weights into deterministic binary .s2m v3 format."""
    if dtype not in ("fp16", "fp32"):
        raise ValueError(f"unsupported export dtype: {dtype}")
    dtype_code = 1 if dtype == "fp16" else 0
    np_dtype = np.float16 if dtype == "fp16" else np.float32

    cfg = model.config
    was_training = model.training
    model.eval()
    try:
        state = dict(model.state_dict())
        # Fold differentiable StaticPrior directly into entity_embedding.weight (zero C# runtime cost).
        with torch.no_grad():
            state["entity_embedding.weight"] = model.effective_entity_embedding_weight().detach().clone()
            if cfg.use_deck_relic_mech and model.deck_mech_table is not None:
                state["deck_mech_table"] = model.deck_mech_table.detach().clone()
    finally:
        if was_training:
            model.train()

    expected_names = _tensor_order(cfg, include_value_bins=(cfg.value_bins > 1))
    missing = [name for name in expected_names if name not in state]
    if missing:
        raise KeyError(f"missing tensors for export: {missing}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")

    with tmp_path.open("wb") as fh:
        fh.write(
            _HEADER_STRUCT.pack(
                S2AI_MAGIC,
                S2AI_VERSION,
                cfg.d_model,
                cfg.n_layers,
                cfg.n_heads,
                cfg.ffn_dim,
                cfg.pointer_dim,
                cfg.feature_dim,
                cfg.vocab_size,
                cfg.n_token_types,
                cfg.n_owner_slots,
                cfg.n_slot_ids,
                cfg.n_subtype_ids,
                dtype_code,
                len(expected_names),
            )
        )
        for name in expected_names:
            arr = state[name].detach().cpu().float().numpy()
            name_bytes = name.encode("utf-8")
            fh.write(struct.pack("<HB", len(name_bytes), arr.ndim))
            fh.write(name_bytes)
            for dim in arr.shape:
                fh.write(struct.pack("<I", int(dim)))
            raw = np.ascontiguousarray(arr, dtype=np_dtype).tobytes()
            fh.write(raw)

    tmp_path.replace(output_path)
    return output_path


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Export STS2 RL PyTorch checkpoint to C# .s2m format.")
    p.add_argument("--checkpoint", type=Path, default=None, help="Checkpoint .pt path (omit to export fresh initialized weights for mod testing).")
    p.add_argument("--use-raw-model", action="store_true", help="Export raw model weights instead of EMA.")
    p.add_argument("--dtype", choices=("fp16", "fp32"), default="fp16")
    p.add_argument("--output", type=Path, required=True, help="Output .s2m file path.")
    args = p.parse_args(argv)

    if args.checkpoint is not None:
        ckpt = load_checkpoint(args.checkpoint, map_location="cpu")
        raw_cfg = dict(ckpt["model_config"])
        if "value_bins" not in raw_cfg:
            raw_cfg["value_bins"] = 1
        raw_cfg.setdefault("value_symlog", False)
        for k in ("use_film", "use_owner_pooling", "use_additive_pointer", "use_static_prior", "use_deck_relic_mech"):
            raw_cfg.setdefault(k, False)
        cfg = ModelConfig(**raw_cfg)
        model = EntityTokenTransformer(cfg)
        weights = (
            ckpt["model_state"]
            if args.use_raw_model or ckpt.get("ema_state") is None
            else ckpt["ema_state"]
        )
        model.load_state_dict(weights)
        popart_state = ckpt.get("extra", {}).get("popart_state") or ckpt.get("popart_state")
        if popart_state is not None and not (cfg.value_bins > 1 and cfg.value_symlog):
            pa = PopArtNormalizer.from_state_dict(popart_state)
            if cfg.value_bins > 1 and model.value_bin_centers is not None:
                model.value_bin_centers.mul_(pa.std).add_(pa.mean)
            else:
                pa.fold_into_linear(model.value_head)
    else:
        torch.manual_seed(0)
        model = EntityTokenTransformer(ModelConfig())

    model.eval()
    out = export_model_to_s2m(model, args.output, dtype=args.dtype)
    size_mb = out.stat().st_size / (1024 * 1024)
    print(f"Exported {model.parameter_count():,} params ({args.dtype}) to {out} ({size_mb:.2f} MiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
