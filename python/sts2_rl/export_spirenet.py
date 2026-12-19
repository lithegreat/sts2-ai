"""Export MIT-licensed SpireNet (rf=795 base architecture) PyTorch checkpoints to compact .snm binary format
for zero-dependency pure-.NET 9 SIMD inference inside Sts2AiAutoPlay.

Binary format (SNM1, little-endian):
  [u32 magic = 0x314D4E53 ("SNM1")]
  [u32 format_version = 1]
  [u32 meta_json_len][utf8 meta_json]
  [u32 decoder_table_count]
    for each decoder table:
      [u16 name_len][utf8 name]
      [u8 dtype: 0=f32, 1=i32, 2=u8]
      [u8 ndim][u32 shape[0..ndim-1]]
      [raw little-endian bytes]
  [u32 weight_tensor_count]
    for each weight tensor:
      [u16 name_len][utf8 name]
      [u8 dtype: 0=f32, 1=f16]
      [u8 ndim][u32 shape[0..ndim-1]]
      [raw little-endian bytes]

Notes:
  - StaticPrior (5 static catalog MLPs) is evaluated once in FP32 and pre-baked into
    ``merged_id_table = cat([ids.weight, static(ids.weight)], dim=0)``, eliminating both
    ``catalog.json`` and static MLP computation at runtime.
  - All 1D tensors (biases, LayerNorm params, gates) are always stored in FP32 for numeric fidelity;
    2D matrices are stored in FP16 (when ``--dtype fp16``) or FP32.
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch


SNM_MAGIC = 0x314D4E53  # "SNM1"
SNM_VERSION = 1

SUPPORTED_DISABLED_MODULES = (
    "relic_mech",
    "class_mech",
    "tactical_mech",
    "fool_mech",
    "crystal_mech",
    "crystal_mech_v2",
    "class_deck_mech",
    "combat_tactical_v2",
    "pile_forecast_v1",
    "pile_forecast_v2",
    "structured_obs",
    "public_inputs_v2",
    "calc5_inputs",
    "calc6_inputs",
    "calc6r6_inputs_v1",
    "macro_obs_v1",
    "orb_control_v1",
    "fool_control_v1",
    "defect_detail_v1",
    "ironclad_control_v1",
    "ironclad_control_v2",
    "silent_control_v1",
    "silent_control_v2",
    "regent_control_v1",
    "regent_control_v2",
    "necro_control_v1",
    "necro_control_v2",
    "draw_top_select_v1",
    "dominated_and_power_first_v1",
    "enchant_select_v1",
)


def _find_spire_server_dir(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if (p / "spire" / "model.py").exists():
            return p
        raise FileNotFoundError(f"Spire server directory not found at {p}")
    repo_root = Path(__file__).resolve().parents[2]
    candidates = [
        repo_root / ".tools" / "spire-advisor" / "server",
        repo_root / "third_party" / "spirenet" / "py",
    ]
    for c in candidates:
        if (c / "spire" / "model.py").exists():
            return c
    raise FileNotFoundError(
        "Could not locate spire-advisor/server or third_party/spirenet/py. Pass --spire-server-dir."
    )


def _find_vocab_dir(explicit: str | None, server_dir: Path) -> Path:
    if explicit:
        return Path(explicit)
    candidates = [
        server_dir.parent / "vocab",
        Path(__file__).resolve().parents[2] / "src" / "Sts2Rl.PlayerMod" / "data" / "spirenet",
    ]
    for c in candidates:
        if (c / "vocab.json").exists() and (c / "catalog.json").exists():
            return c
    raise FileNotFoundError("Could not locate vocab.json + catalog.json. Pass --vocab-dir.")


def _write_array(buf: bytearray, name: str, arr: np.ndarray, dtype_code: int) -> None:
    name_bytes = name.encode("utf-8")
    buf.extend(struct.pack("<HBB", len(name_bytes), dtype_code, arr.ndim))
    buf.extend(name_bytes)
    for dim in arr.shape:
        buf.extend(struct.pack("<I", int(dim)))
    buf.extend(np.ascontiguousarray(arr).tobytes())


def export_spirenet_checkpoint(
    checkpoint_path: Path,
    output_path: Path,
    *,
    dtype: str = "fp16",
    spire_server_dir: str | None = None,
    vocab_dir: str | None = None,
    character: str = "",
) -> dict[str, Any]:
    server_dir = _find_spire_server_dir(spire_server_dir)
    if str(server_dir) not in sys.path:
        sys.path.insert(0, str(server_dir))

    from spire.model import ModelConfig, SpireNet
    from spire.tokenize import AHEAD_TYPES, Ent, TokenLayout, Tokenizer, TokenizerConfig
    from spire.vocab import Catalog, Vocab

    vdir = _find_vocab_dir(vocab_dir, server_dir)
    vocab = Vocab.load(vdir / "vocab.json")
    catalog = Catalog.load(vdir / "catalog.json", vocab)

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    extra = ckpt.get("extra", {})
    raw_mc = dict(extra["model_config"])
    raw_tc = dict(extra["tokenizer"])

    for mod_flag in SUPPORTED_DISABLED_MODULES:
        if raw_mc.get(mod_flag, False):
            raise ValueError(
                f"Checkpoint {checkpoint_path.name} enables '{mod_flag}', which is not yet supported by SNM1 base engine. "
                "Use an rf=795 base checkpoint (e.g., SpireNet v2.0 ironclad-4m-ema.pt)."
            )

    if int(extra.get("vocab_hash", vocab.hash)) != vocab.hash:
        raise ValueError(
            f"Vocab hash mismatch: checkpoint={extra.get('vocab_hash')} vs local={vocab.hash}"
        )
    if int(extra.get("catalog_hash", catalog.hash)) != catalog.hash:
        raise ValueError(
            f"Catalog hash mismatch: checkpoint={extra.get('catalog_hash')} vs local={catalog.hash}"
        )

    # Normalize TokenizerConfig fields cleanly.
    tok_fields = {f.name for f in TokenizerConfig.__dataclass_fields__.values()}
    tc_kwargs: dict[str, Any] = {}
    for k, v in raw_tc.items():
        if k not in tok_fields:
            continue
        if k == "token_buckets" and isinstance(v, list):
            v = tuple(int(x) for x in v)
        tc_kwargs[k] = v
    tc = TokenizerConfig(**tc_kwargs)
    mc = ModelConfig.from_dict(raw_mc)

    tok = Tokenizer(vocab, tc, native=False)
    layout: TokenLayout = tok.layout
    net = SpireNet(layout, mc, catalog)
    sd = ckpt.get("ema") or ckpt.get("model") or ckpt.get("state_dict")
    if sd is None:
        raise ValueError("Checkpoint missing ema/model/state_dict weights.")
    net.load_state_dict(sd, strict=True)
    net.eval()

    with torch.no_grad():
        static_table = net.static(net.ids.weight).detach().float()
        merged_id_table = torch.cat([net.ids.weight.detach().float(), static_table], dim=0).cpu().numpy()

    n_ent_export = int(layout.n_types)  # 25 for route_summary (Ent 0..24)

    # Build metadata JSON describing layout, configs, and lookup tables.
    train_cfg = ckpt.get("config", {})
    floors_scale = float(train_cfg.get("floors_scale", 50.0))

    char_name = character.strip().upper()
    if not char_name:
        stem_up = checkpoint_path.stem.upper()
        for cname in ("IRONCLAD", "SILENT", "DEFECT", "FOOL", "REGENT", "NECROBINDER"):
            if cname in stem_up:
                char_name = cname
                break

    slot_cols_map: dict[str, list[int]] = {}
    derived_slot_map: dict[str, dict[str, int]] = {}
    for e in Ent:
        ei = int(e)
        if ei >= n_ent_export:
            continue
        slot_cols_map[str(ei)] = [int(c) for c in layout.slot_cols[e]]
        derived_slot_map[str(ei)] = {k: int(v) for k, v in layout.derived_slot[e].items()}

    static_meta: dict[str, dict[str, int]] = {}
    for cat, (off, rows, levels) in layout.static.items():
        static_meta[cat] = {"off": int(off), "rows": int(rows), "levels": int(levels)}

    meta: dict[str, Any] = {
        "format": "SNM1",
        "source_checkpoint": checkpoint_path.name,
        "run": str(extra.get("run", "")),
        "character": char_name,
        "vocab_hash": int(vocab.hash),
        "catalog_hash": int(catalog.hash),
        "reset_flags": int(extra.get("actor_reset_flags", 795)),
        "floors_scale": floors_scale,
        "model_config": {
            "d_model": int(mc.d_model),
            "n_layers": int(mc.n_layers),
            "n_heads": int(mc.n_heads),
            "d_ff": int(mc.d_ff),
            "d_id": int(mc.d_id),
            "d_cond": int(mc.d_cond),
            "seat_symmetry": bool(mc.seat_symmetry),
            "value_bins": int(mc.value_bins),
            "value_vmin": float(mc.value_vmin),
            "value_vmax": float(mc.value_vmax),
        },
        "tokenizer_config": {
            "pool_children": bool(tc.pool_children),
            "forecast": bool(tc.forecast),
            "calc": bool(tc.calc),
            "route_summary": bool(tc.route_summary),
            "map_tokens": str(tc.map_tokens),
            "coop_features": bool(tc.coop_features),
            "mend_target": bool(tc.mend_target),
            "second_boss_table": bool(tc.second_boss_table),
            "cycle_ban": bool(tc.cycle_ban),
            "rules_mode": str(tc.rules_mode),
        },
        "layout": {
            "n_types": n_ent_export,
            "width": int(layout.width),
            "n_wide": int(layout.n_wide),
            "n_id_slots": int(layout.n_id_slots),
            "n_num": int(layout.n_num),
            "n_learned": int(layout.n_learned),
            "n_rows": int(layout.n_rows),
            "fc_lo": int(layout.forecast_cols[0]),
            "fc_hi": int(layout.forecast_cols[1]),
            "cc_lo": int(layout.calc_cols[0]),
            "cc_hi": int(layout.calc_cols[1]),
            "ah_lo": int(layout.ahead_cols[0]),
            "ah_hi": int(layout.ahead_cols[1]),
            "legacy_input_width": int(net._legacy_input_width),
            "seat_screen_slot": int(net._seat_screen_slot),
            "mend_key": int(tok._mend_key),
            "pt_ids": [int(vocab.id("enum:MapPointType", n)) for n in AHEAD_TYPES],
            "intent_missing_columns": [int(x) for x in net._intent_missing_columns.tolist()],
            "slot_cols": slot_cols_map,
            "derived_slot": derived_slot_map,
            "static": static_meta,
            "creature_off": [int(x) for x in layout.creature_off.tolist()],
            "creature_rows": [int(x) for x in layout.creature_rows.tolist()],
            "opt_key_off": [int(x) for x in layout.opt_key_off.tolist()],
            "opt_key_rows": [int(x) for x in layout.opt_key_rows.tolist()],
            "ref_off": [int(x) for x in layout.ref_off.tolist()],
            "ref_rows": [int(x) for x in layout.ref_rows.tolist()],
        },
    }

    dec = layout.decoder_tables()
    decoder_arrays: list[tuple[str, np.ndarray, int]] = []
    for name in (
        "id_slot", "id_add", "id_max", "id_off",
        "num_src", "num_src2", "num_mode", "num_arg",
        "num_scale", "num_null", "num_wcol",
    ):
        arr = dec[name][:n_ent_export]
        if name == "num_scale":
            decoder_arrays.append((name, arr.astype("<f4"), 0))
        elif name == "num_null":
            decoder_arrays.append((name, arr.astype(np.uint8), 2))
        else:
            decoder_arrays.append((name, arr.astype("<i4"), 1))

    # Collect learned tensors (excluding static.mlps.* and raw ids.weight which are merged into merged_id_table).
    use_fp16 = dtype.lower() == "fp16"
    weight_tensors: list[tuple[str, np.ndarray, int]] = []

    def add_tensor(tname: str, np_arr: np.ndarray) -> None:
        arr32 = np.ascontiguousarray(np_arr, dtype="<f4")
        if use_fp16 and arr32.ndim >= 2:
            weight_tensors.append((tname, arr32.astype("<f2"), 1))
        else:
            weight_tensors.append((tname, arr32, 0))

    add_tensor("merged_id_table", merged_id_table)
    for k in sorted(sd.keys()):
        if k == "ids.weight" or k.startswith("static."):
            continue
        add_tensor(k, sd[k].detach().float().cpu().numpy())

    if mc.value_bins > 0 and hasattr(net, "val_centers"):
        add_tensor("val_centers", net.val_centers.detach().float().cpu().numpy())

    meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    buf = bytearray()
    buf.extend(struct.pack("<III", SNM_MAGIC, SNM_VERSION, len(meta_bytes)))
    buf.extend(meta_bytes)

    buf.extend(struct.pack("<I", len(decoder_arrays)))
    for name, arr, dc in decoder_arrays:
        _write_array(buf, name, arr, dc)

    buf.extend(struct.pack("<I", len(weight_tensors)))
    for name, arr, dc in weight_tensors:
        _write_array(buf, name, arr, dc)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(buf)
    return {
        "output": str(output_path),
        "bytes": len(buf),
        "dtype": "fp16" if use_fp16 else "fp32",
        "tensors": len(weight_tensors),
        "merged_id_shape": list(merged_id_table.shape),
        "character": char_name,
        "reset_flags": meta["reset_flags"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export SpireNet rf=795 checkpoint to .snm for pure .NET 9 inference.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to SpireNet .pt checkpoint")
    parser.add_argument("--output", type=Path, required=True, help="Output .snm file path")
    parser.add_argument("--dtype", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument("--spire-server-dir", default=None)
    parser.add_argument("--vocab-dir", default=None)
    parser.add_argument("--character", default="")
    args = parser.parse_args()

    info = export_spirenet_checkpoint(
        args.checkpoint,
        args.output,
        dtype=args.dtype,
        spire_server_dir=args.spire_server_dir,
        vocab_dir=args.vocab_dir,
        character=args.character,
    )
    print(
        f"Exported SpireNet ({info['dtype']}, char={info['character'] or 'GENERIC'}, rf={info['reset_flags']}) "
        f"-> {info['output']} ({info['bytes'] / (1024 * 1024):.2f} MiB, {info['tensors']} tensors, "
        f"merged_id={info['merged_id_shape']})"
    )


if __name__ == "__main__":
    main()
