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
      [u8 dtype: 0=f32, 1=f16, 2=int8 with per-row f16 scales]
      [u8 ndim][u32 shape[0..ndim-1]]
      [raw little-endian bytes]   (int8: shape[0] f16 scales, then the int8 values)

Notes:
  - StaticPrior (5 static catalog MLPs) is evaluated once in FP32 and pre-baked into
    ``merged_id_table = cat([ids.weight, static(ids.weight)], dim=0)``, eliminating both
    ``catalog.json`` and static MLP computation at runtime.
  - All 1D tensors (biases, LayerNorm params, gates) are always stored in FP32 for numeric fidelity;
    2D matrices are stored in FP16 (``--dtype fp16`` / ``int8``) or FP32.
  - ``--dtype int8`` additionally stores the Transformer block matrices (most of the file) as int8.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import struct
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from . import DEFAULT_LOC_JSON


SNM_MAGIC = 0x314D4E53  # "SNM1"
SNM_VERSION = 1
# Quantizing only these keeps 99.8%+ of greedy decisions unchanged; all matrices would be nearer 99.5%.
INT8_TENSORS = re.compile(r"^blocks\.\d+\.")


def has_multiseat_outcome_heads(extra: Mapping[str, Any]) -> bool:
    """Whether the checkpoint's win / remaining-floors heads are valid on multi-seat frames."""
    return bool(extra.get("multiseat_outcome_heads_refit")) or not bool(extra.get("universal", False))

SUPPORTED_DISABLED_MODULES = (
    "pile_forecast_v2",
    "calc6r6_inputs_v1",
    "regent_control_v2",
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
        repo_root / "third_party" / "spirenet" / "py",
        repo_root / "third_party" / "sts2-ai-core" / "third_party" / "spire-advisor" / "server",
        repo_root / "third_party" / "spire-advisor" / "server",
        repo_root / ".tools" / "spire-advisor" / "server",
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
    repo_root = Path(__file__).resolve().parents[2]
    candidates = [
        server_dir.parent / "vocab",
        repo_root / "third_party" / "sts2-ai-core" / "third_party" / "spire-advisor" / "vocab",
        repo_root / "third_party" / "spire-advisor" / "vocab",
        repo_root / ".tools" / "spire-advisor" / "vocab",
        server_dir.parent / "host" / "vocab",
        repo_root / "third_party" / "spirenet" / "host" / "vocab",
        repo_root / "src" / "Sts2Rl.PlayerMod" / "data" / "spirenet",
    ]
    for c in candidates:
        if (c / "vocab.json").exists() and (c / "catalog.json").exists():
            return c
    raise FileNotFoundError("Could not locate vocab.json + catalog.json. Pass --vocab-dir.")


def quantize_int8_rows(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-row int8 of a matrix after fp16 rounding: ``(fp16 scales, int8 values)``."""
    rows = arr.astype(np.float16).astype(np.float32).reshape(arr.shape[0], -1)
    scales = (np.abs(rows).max(axis=1) / 127.0).astype("<f2")
    safe = np.maximum(scales.astype(np.float32), 1e-12)
    values = np.clip(np.rint(rows / safe[:, None]), -127, 127).astype(np.int8)
    return scales, values.reshape(arr.shape)


def _write_array(buf: bytearray, name: str, arr: np.ndarray, dtype_code: int, scales: bytes = b"") -> None:
    name_bytes = name.encode("utf-8")
    buf.extend(struct.pack("<HBB", len(name_bytes), dtype_code, arr.ndim))
    buf.extend(name_bytes)
    for dim in arr.shape:
        buf.extend(struct.pack("<I", int(dim)))
    buf.extend(scales)
    buf.extend(np.ascontiguousarray(arr).tobytes())


def export_spirenet_checkpoint(
    checkpoint_path: Path,
    output_path: Path,
    *,
    dtype: str = "fp16",
    spire_server_dir: str | None = None,
    vocab_dir: str | None = None,
    character: str = "",
    outcome_head: Path | None = None,
) -> dict[str, Any]:
    # Event-option and power mech tables are parsed from localisation text; without it they
    # silently come out empty and the .snm no longer matches the trained model.
    os.environ.setdefault("SPIREHOST_LOCALIZATION", str(DEFAULT_LOC_JSON))
    server_dir = _find_spire_server_dir(spire_server_dir)
    if str(server_dir) not in sys.path:
        sys.path.insert(0, str(server_dir))

    from spire.model import ModelConfig, SpireNet
    from spire.schema import reset_flags_for
    from spire.tokenize import AHEAD_TYPES, Ent, TokenLayout, Tokenizer, TokenizerConfig
    from spire.vocab import Catalog, Vocab

    try:
        from spire.tactical_mech import require_localization_tables
    except ImportError:  # older spire-advisor server without text-derived mech tables
        pass
    else:
        require_localization_tables()

    if vocab_dir is None:
        # Auto-select v0.115.0 host/vocab when checkpoint was fine-tuned on v0.115.0, else v0.114.0 advisor vocab.
        ckpt_peek = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        peek_vh = int(ckpt_peek.get("extra", {}).get("vocab_hash", 0))
        host_vocab = Path(__file__).resolve().parents[2] / "third_party" / "spirenet" / "host" / "vocab"
        if host_vocab.exists() and (host_vocab / "vocab.json").exists():
            hv = Vocab.load(host_vocab / "vocab.json")
            if peek_vh == hv.hash:
                vocab_dir = str(host_vocab)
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
                f"Checkpoint {checkpoint_path.name} enables '{mod_flag}', which is not yet supported by SNM1. "
                "Port this module to export_spirenet.py and third_party/sts2-ai-core/src/Sts2Rl.Inference/SpireNet/ before exporting."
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
    if outcome_head is not None:  # refitted by coop_outcome_heads; replaces aux_head only
        head = torch.load(outcome_head, map_location="cpu", weights_only=True)
        assert head.keys() <= sd.keys() and all(k.startswith("aux_head.") for k in head)
        sd = {**sd, **head}
        extra = {**extra, "multiseat_outcome_heads_refit": True}
    net.load_state_dict(sd, strict=True)
    net.eval()

    with torch.no_grad():
        static_table = net.static(net.ids.weight).detach().float()
        merged_id_table = torch.cat([net.ids.weight.detach().float(), static_table], dim=0).cpu().numpy()

    n_ent_type_emb = int(layout.n_types)  # 25 for route_summary (type_emb rows 0..24)
    if getattr(tc, "calc6_inputs", False):
        n_ent_all = 37
    elif getattr(tc, "calc5_inputs", False):
        n_ent_all = 35
    elif tc.public_inputs_v2:
        n_ent_all = 32
    elif tc.structured_obs:
        n_ent_all = 26
    else:
        n_ent_all = n_ent_type_emb

    # Build metadata JSON describing layout, configs, and lookup tables.
    train_cfg = ckpt.get("config", {})
    floors_scale = float(train_cfg.get("floors_scale", 50.0))

    computed_rf = int(
        reset_flags_for(
            tc.forecast,
            calc=tc.calc,
            map_in_combat=tc.route_summary,
            known_draw_positions=tc.known_draw_positions,
            structured_obs=tc.structured_obs,
            public_inputs_v2=tc.public_inputs_v2,
        )
    )
    reset_flags = int(extra["actor_reset_flags"]) if extra.get("actor_reset_flags") else computed_rf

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
        if ei >= n_ent_all:
            continue
        if e in layout.slot_cols:
            slot_cols_map[str(ei)] = [int(c) for c in layout.slot_cols[e]]
            derived_slot_map[str(ei)] = {k: int(v) for k, v in layout.derived_slot[e].items()}

    static_meta: dict[str, dict[str, int]] = {}
    for cat, (off, rows, levels) in layout.static.items():
        static_meta[cat] = {"off": int(off), "rows": int(rows), "levels": int(levels)}

    # Collect optional v2.1 mech & structured/pubv2 metadata and static lookup buffers.
    mech_meta: dict[str, Any] = {}
    extra_decoder_arrays: list[tuple[str, np.ndarray, int]] = []

    def add_dec_buf(bname: str, tensor: torch.Tensor) -> None:
        arr = tensor.detach().cpu().numpy()
        if arr.dtype == np.bool_:
            extra_decoder_arrays.append((bname, arr.astype(np.uint8), 2))
        elif np.issubdtype(arr.dtype, np.floating):
            extra_decoder_arrays.append((bname, arr.astype("<f4"), 0))
        else:
            extra_decoder_arrays.append((bname, arr.astype("<i4"), 1))

    if net._mech_slots is not None:
        ms = net._mech_slots
        mech_meta["shared"] = {
            "s_seat": int(ms.s_seat), "s_acts": int(ms.s_acts),
            "r_seat": int(ms.r_seat), "r_zone": int(ms.r_zone), "r_flags": int(ms.r_flags),
            "cr_kind": int(ms.cr_kind), "cr_seat": int(ms.cr_seat), "cr_hp": int(ms.cr_hp),
            "cr_block": int(ms.cr_block), "cr_alive": int(ms.cr_alive), "cr_hit": int(ms.cr_hit),
            "pw_pid": int(ms.pw_pid), "pw_amt": int(ms.pw_amt),
            "orb_seat": int(ms.orb_seat), "orb_pos": int(ms.orb_pos), "orb_id": int(ms.orb_id),
            "orb_pas": int(ms.orb_pas), "orb_evo": int(ms.orb_evo),
            "c_zone": int(ms.c_zone), "c_seat": int(ms.c_seat),
            "pt_zone": int(ms.pt_zone), "pt_seat": int(ms.pt_seat), "pt_flags": int(ms.pt_flags),
            "has_turn": bool(ms.has_turn), "n_orb_rows": int(ms.n_orb_rows),
            "seat_cols": [int(x) for x in ms.seat_cols_tuple],
            "turn_cols": [int(x) for x in ms.turn_cols_tuple],
        }
        if net._mech_orb_type_tbl is not None:
            add_dec_buf("mech.orb_type_tbl", net._mech_orb_type_tbl)

    if net.relic_mech is not None:
        rm = net.relic_mech
        mech_meta["relic_mech"] = {
            "n_relic_rows": int(rm.n_relic_rows),
            "v2": bool(rm.v2),
            "global_in_dim": int(rm.global_in_dim),
            "active_status_id": int(rm._active_status_id),
            "id_stone_calendar": int(rm._id_stone_calendar),
            "id_brilliant_scarf": int(rm._id_brilliant_scarf),
            "id_metronome": int(rm._id_metronome),
            "id_joss_paper": int(rm._id_joss_paper),
            "id_galactic_dust": int(rm._id_galactic_dust),
            "r_rid": int(rm._r_rid), "r_cnt": int(rm._r_cnt), "r_status": int(rm._r_status),
            "r_zone": int(rm._r_zone), "r_flags": int(rm._r_flags),
        }
        add_dec_buf("rm.relic_mech", rm.relic_mech)
        add_dec_buf("rm.relic_thresh", rm._relic_thresh_i32)
        add_dec_buf("rm.relic_countdown", rm.relic_countdown)
        add_dec_buf("rm.is_rep_turn", rm._is_rep_turn_tbl)
        add_dec_buf("rm.g_mech_table", rm._g_mech_table)
        add_dec_buf("rm.g_scale_idx", rm._g_scale_idx)

    if net.class_mech is not None:
        cm = net.class_mech
        mech_meta["class_mech"] = {
            "n_card_rows": int(cm.n_card_rows),
            "n_potion_rows": int(cm.n_potion_rows),
            "n_var_rows": int(cm.n_var_rows),
            "cr_maxhp": int(cm._cr_maxhp), "cr_model": int(cm._cr_model),
            "osty_model_val": int(cm._osty_model_val),
            "v_vid": int(cm._v_vid), "v_shown": int(cm._v_shown), "v_flags": int(cm._v_flags), "v_tgt": int(cm._v_tgt),
            "r_rid": int(cm._r_rid),
            "arr_seat": int(cm._arr_seat), "arr_status": int(cm._arr_status),
            "c_id": int(cm._c_id), "c_up": int(cm._c_up), "c_hflags": int(cm._c_hflags), "c_replay": int(cm._c_replay),
            "pt_id": int(cm._pt_id), "opt_reft": int(cm._opt_reft),
            "id_doom": int(cm._id_doom), "id_accuracy": int(cm._id_accuracy),
            "id_strength": int(cm._id_strength), "id_plating": int(cm._id_plating),
            "id_orichalcum": int(cm._id_orichalcum), "id_fake_orichalcum": int(cm._id_fake_orichalcum),
            "id_arr_avail": int(cm._id_arr_avail), "id_arr_away": int(cm._id_arr_away), "id_arr_dest": int(cm._id_arr_dest),
            "id_knife_trap": int(cm._id_knife_trap), "id_sov_blade": int(cm._id_sov_blade),
        }
        add_dec_buf("cm.card_mech", cm.card_mech)
        add_dec_buf("cm.potion_mech", cm.potion_mech)
        add_dec_buf("cm.var_flags", cm.var_flags)
        add_dec_buf("cm.var_agg_tbl", cm._var_agg_tbl)
        add_dec_buf("cm.c_fool_shoot_tbl", cm._c_fool_shoot_tbl)

    if net.tactical_mech is not None:
        tm = net.tactical_mech
        mech_meta["tactical_mech"] = {
            "n_power_rows": int(tm.n_power_rows),
            "n_event_opt_rows": int(tm.n_event_opt_rows),
            "n_relic_rows": int(tm.n_relic_rows),
            "n_mp_rows": int(tm._n_mp_rows),
            "has_forecast": bool(tm._has_forecast),
            "dark_orb_fix": bool(tm._dark_orb_fix),
            "g_kind": int(tm._g_kind),
            "cr_poison": int(tm._cr_poison),
            "fc_dmg0": int(tm._fc_dmg0), "fc_hits": int(tm._fc_hits),
            "fc_prob": int(tm._fc_prob), "fc_ahead": int(tm._fc_ahead),
            "mn_type": int(tm._mn_type), "mn_state": int(tm._mn_state), "mn_flags": int(tm._mn_flags),
            "r_rid": int(tm._r_rid), "r_cnt": int(tm._r_cnt),
            "pt_id": int(tm._pt_id),
            "opt_kind": int(tm._opt_kind), "opt_flags": int(tm._opt_flags),
            "opt_price": int(tm._opt_price), "opt_key": int(tm._opt_key),
            "event_opt_off": int(tm._event_opt_off),
            "c_id": int(tm._c_id), "c_kw": int(tm._c_kw),
            "id_foul_potion": int(tm._id_foul_potion), "id_shiv": int(tm._id_shiv),
            "id_intangible": int(tm._id_intangible), "id_buffer": int(tm._id_buffer),
            "id_slippery": int(tm._id_slippery), "id_hard_to_kill": int(tm._id_hard_to_kill),
            "id_hardened_shell": int(tm._id_hardened_shell),
        }
        add_dec_buf("tm.power_mech", tm.power_mech)
        add_dec_buf("tm.event_opt_mech", tm.event_opt_mech)
        add_dec_buf("tm.mp_type_tbl", tm._mp_type_tbl)
        add_dec_buf("tm.pw_g_table", tm._pw_g_table)
        add_dec_buf("tm.pw_g_mask_idx", tm._pw_g_mask_idx)
        add_dec_buf("tm.rel_flag_tbl", tm._rel_flag_tbl)

    if net.fool_mech is not None:
        fm = net.fool_mech
        mech_meta["fool_mech"] = {
            "n_card_rows": int(fm.n_card_rows),
            "g_in_combat": int(fm._g_in_combat),
            "c_zone": int(fm._c_zone), "c_seat": int(fm._c_seat), "c_cnt": int(fm._c_cnt),
            "c_id": int(fm._c_id), "c_hflags": int(fm._c_hflags),
            "arr_seat": int(fm._arr_seat), "arr_status": int(fm._arr_status),
            "id_arr_avail": int(fm._id_arr_avail), "id_joy": int(fm._id_joy),
            "id_aim": int(fm._id_aim), "id_stretch": int(fm._id_stretch), "id_quietus": int(fm._id_quietus),
            "id_honing": int(fm._id_honing), "id_serrated": int(fm._id_serrated),
            "id_explosive_arr": int(fm._id_explosive_arr), "id_ki_verse": int(fm._id_ki_verse),
            "id_lullaby": int(fm._id_lullaby), "id_song_path": int(fm._id_song_path),
            "id_impaled": int(fm._id_impaled), "id_yah": int(fm._id_yah),
            "id_dislike_you": int(fm._id_dislike_you), "id_extra_turn": int(fm._id_extra_turn),
            "deck_cols_idx": [int(x) for x in fm._deck_cols_idx.tolist()],
        }
        add_dec_buf("fm.fool_card_table", fm.fool_card_table)

    if net.structured_obs is not None:
        so = net.structured_obs
        so_dict: dict[str, Any] = {
            "has_forecast": bool(so.has_forecast),
            "char_off": int(so._char_off), "char_rows": int(so._char_rows),
            "card_off": int(so._card_off), "card_rows": int(so._card_rows),
            "relic_off": int(so._relic_off), "relic_rows": int(so._relic_rows),
            "ench_off": int(so._ench_off), "ench_rows": int(so._ench_rows),
            "card_st_off": int(so._card_st_off), "card_st_rows": int(so._card_st_rows), "card_levels": int(so._card_levels),
            "relic_st_off": int(so._relic_st_off), "relic_st_rows": int(so._relic_st_rows),
            "it_off": int(so._it_off), "it_rows": int(so._it_rows),
            "sr_role": int(so._sr_role), "sr_vid": int(so._sr_vid), "sr_up": int(so._sr_up),
            "sr_ench": int(so._sr_ench), "sr_cnt": int(so._sr_cnt),
        }
        if so.has_forecast:
            so_dict.update({
                "fc_itype": int(so._fc_itype), "fc_hits": int(so._fc_hits), "fc_ccnt": int(so._fc_ccnt),
                "fc_dmg0": int(so._fc_dmg0), "fc_dmg1": int(so._fc_dmg1), "fc_dmg2": int(so._fc_dmg2), "fc_dmg3": int(so._fc_dmg3),
                "fc_flags": int(so._fc_flags), "fc_ahead": int(so._fc_ahead), "fc_cand": int(so._fc_cand),
                "fc_ncand": int(so._fc_ncand), "fc_cls": int(so._fc_cls), "fc_prob": int(so._fc_prob),
                "fc_mord": int(so._fc_mord), "fc_sord": int(so._fc_sord),
            })
        mech_meta["structured_obs"] = so_dict

    if net.public_inputs_v2 is not None:
        pv2 = net.public_inputs_v2
        mech_meta["public_inputs_v2"] = {
            "card_off": int(pv2._card_off), "card_rows": int(pv2._card_rows),
            "card_st_off": int(pv2._card_st_off), "card_st_rows": int(pv2._card_st_rows), "card_levels": int(pv2._card_levels),
            "ench_off": int(pv2._ench_off), "ench_rows": int(pv2._ench_rows),
            "relic_off": int(pv2._relic_off), "relic_rows": int(pv2._relic_rows),
            "enc_off": int(pv2._enc_off), "enc_rows": int(pv2._enc_rows),
            "r_id": int(pv2._r_id), "r_flags": int(pv2._r_flags),
            "dec_act_seat": int(pv2._dec_act_seat), "seat_id": int(pv2._seat_id), "seat_gold": int(pv2._seat_gold),
            "cre_hp": int(pv2._cre_hp), "cre_block": int(pv2._cre_block),
            "c_cnt": int(pv2._c_cnt), "c_zone": int(pv2._c_zone),
            "pr_rem_used": int(pv2._pr_rem_used), "pr_rem_price": int(pv2._pr_rem_price),
            "pr_norm_vis": int(pv2._pr_norm_vis), "pr_elite_vis": int(pv2._pr_elite_vis),
            "pr_weak_len": int(pv2._pr_weak_len), "pr_last_norm": int(pv2._pr_last_norm), "pr_last_elite": int(pv2._pr_last_elite),
            "pr_p_mon": int(pv2._pr_p_mon), "pr_p_el": int(pv2._pr_p_el), "pr_p_tr": int(pv2._pr_p_tr),
            "pr_p_sh": int(pv2._pr_p_sh), "pr_p_ev": int(pv2._pr_p_ev),
            "pcm_role": int(pv2._pcm_role), "pcm_cid": int(pv2._pcm_cid), "pcm_up": int(pv2._pcm_up),
            "pcm_ench": int(pv2._pcm_ench), "pcm_eamt": int(pv2._pcm_eamt), "pcm_ecost": int(pv2._pcm_ecost),
            "pcm_bdmg": int(pv2._pcm_bdmg), "pcm_bblk": int(pv2._pcm_bblk), "pcm_rep": int(pv2._pcm_rep),
            "pcm_flags": int(pv2._pcm_flags), "pcm_cnt": int(pv2._pcm_cnt),
            "pf_end": int(pv2._pf_end), "pf_next": int(pv2._pf_next), "pf_stuck": int(pv2._pf_stuck), "pf_flags": int(pv2._pf_flags),
            "pce_ret": int(pv2._pce_ret), "pce_mstype": int(pv2._pce_mstype), "pce_msrider": int(pv2._pce_msrider),
            "pce_vcnt": int(pv2._pce_vcnt), "pce_flags": int(pv2._pce_flags),
            "pmno_mon": int(pv2._pmno_mon), "pmno_el": int(pv2._pmno_el), "pmno_tr": int(pv2._pmno_tr),
            "pmno_sh": int(pv2._pmno_sh), "pmno_ev": int(pv2._pmno_ev), "pmno_fl": int(pv2._pmno_fl),
            "ppm_pkind": int(pv2._ppm_pkind), "ppm_ikind": int(pv2._ppm_ikind), "ppm_vcat": int(pv2._ppm_vcat),
            "ppm_vid": int(pv2._ppm_vid), "ppm_price": int(pv2._ppm_price), "ppm_amt": int(pv2._ppm_amt),
            "ppm_fl": int(pv2._ppm_fl), "ppm_slot": int(pv2._ppm_slot),
            "ppm_cat_off": [int(x) for x in pv2._ppm_cat_off.tolist()],
            "ppm_cat_lim": [int(x) for x in pv2._ppm_cat_lim.tolist()],
        }

    if getattr(net, "calc5_inputs", None) is not None:
        c5 = net.calc5_inputs
        mech_meta["calc5_inputs"] = {
            "pot_off": int(c5._pot_off), "pot_rows": int(c5._pot_rows),
            "pot_st_off": int(c5._pot_st_off), "pot_st_rows": int(c5._pot_st_rows),
            "g_dom_id": int(c5._g_dom_id), "g_dom_flags": int(c5._g_dom_flags),
            "pot_id": int(c5._pot_id), "cre_hp": int(c5._cre_hp), "cre_block": int(c5._cre_block),
            "dec_act_seat": int(c5._dec_act_seat), "seat_id": int(c5._seat_id),
            "seat_hp": int(c5._seat_hp), "seat_max_hp": int(c5._seat_max_hp), "seat_block": int(c5._seat_block),
            "pc_dmg_s": int(c5._pc_dmg_s), "pc_dmg_a": int(c5._pc_dmg_a), "pc_blk": int(c5._pc_blk),
            "pc_heal": int(c5._pc_heal), "pc_en": int(c5._pc_en), "pc_draw": int(c5._pc_draw),
            "pc_vuln": int(c5._pc_vuln), "pc_weak": int(c5._pc_weak), "pc_str": int(c5._pc_str),
            "pc_dex": int(c5._pc_dex), "pc_poi": int(c5._pc_poi), "pc_aux": int(c5._pc_aux),
            "pc_hploss": int(c5._pc_hploss), "pc_kills": int(c5._pc_kills),
            "pc_flo": int(c5._pc_flo), "pc_fhi": int(c5._pc_fhi),
            "cx_sent": int(c5._cx_sent), "cx_raw": int(c5._cx_raw), "cx_eff_x": int(c5._cx_eff_x),
            "cx_hits": int(c5._cx_hits), "cx_dmg": int(c5._cx_dmg), "cx_flags": int(c5._cx_flags),
            "fc5_slip": int(c5._fc5_slip), "fc5_hits": int(c5._fc5_hits), "fc5_hpdmg": int(c5._fc5_hpdmg),
            "fc5_poi": int(c5._fc5_poi), "fc5_exp": int(c5._fc5_exp), "fc5_exp_now": int(c5._fc5_exp_now),
            "fc5_exp_min": int(c5._fc5_exp_min), "fc5_db": int(c5._fc5_db), "fc5_cd": int(c5._fc5_cd),
            "fc5_flags": int(c5._fc5_flags),
        }

    if getattr(net, "calc6_inputs", None) is not None:
        c6 = net.calc6_inputs
        mech_meta["calc6_inputs"] = {
            "cre_hp": int(c6._cre_hp), "cre_block": int(c6._cre_block), "cre_seat": int(c6._cre_seat),
            "dec_act_seat": int(c6._dec_act_seat), "seat_id": int(c6._seat_id),
            "seat_hp": int(c6._seat_hp), "seat_max_hp": int(c6._seat_max_hp), "seat_block": int(c6._seat_block),
            "fc6_phase_dmg": int(c6._fc6_phase_dmg), "fc6_ko_gap": int(c6._fc6_ko_gap),
            "fc6_stun_thr": int(c6._fc6_stun_thr), "fc6_hp_to_stun": int(c6._fc6_hp_to_stun),
            "fc6_stun_def": int(c6._fc6_stun_def), "fc6_doom_play": int(c6._fc6_doom_play),
            "fc6_doom_gap": int(c6._fc6_doom_gap), "fc6_art": int(c6._fc6_art),
            "fc6_orb_dmg": int(c6._fc6_orb_dmg), "fc6_bs_now": int(c6._fc6_bs_now),
            "fc6_bs_flip": int(c6._fc6_bs_flip), "fc6_partner_str": int(c6._fc6_partner_str),
            "fc6_flo": int(c6._fc6_flo), "fc6_fhi": int(c6._fc6_fhi),
            "tc6_b_hand": int(c6._tc6_b_hand), "tc6_b_play": int(c6._tc6_b_play),
            "tc6_b_rem": int(c6._tc6_b_rem), "tc6_b_blk": int(c6._tc6_b_blk), "tc6_b_dmg": int(c6._tc6_b_dmg),
            "tc6_orb_kind": int(c6._tc6_orb_kind), "tc6_evoke_v": int(c6._tc6_evoke_v),
            "tc6_frost_blk": int(c6._tc6_frost_blk), "tc6_plasma_en": int(c6._tc6_plasma_en),
            "tc6_orb_best_dmg": int(c6._tc6_orb_best_dmg), "tc6_orb_hp_min": int(c6._tc6_orb_hp_min),
            "tc6_osty_hp": int(c6._tc6_osty_hp), "tc6_osty_hp_min": int(c6._tc6_osty_hp_min),
            "tc6_unpow_dmg": int(c6._tc6_unpow_dmg), "tc6_facing": int(c6._tc6_facing),
            "tc6_flip_delta": int(c6._tc6_flip_delta), "tc6_hp_now_flip": int(c6._tc6_hp_now_flip),
            "tc6_hp_min_flip": int(c6._tc6_hp_min_flip), "tc6_flags": int(c6._tc6_flags),
        }

    if getattr(net, "orb_control_v1", None) is not None:
        oc = net.orb_control_v1
        mech_meta["orb_control_v1"] = {
            "n_card_rows": int(oc._n_card_rows), "id_dark": int(oc._id_dark),
            "id_loop": int(oc._id_loop), "id_cables": int(oc._id_cables),
            "dec_act_seat": int(oc._dec_act_seat), "c_zone": int(oc._c_zone),
            "c_seat": int(oc._c_seat), "c_id": int(oc._c_id), "c_hflags": int(oc._c_hflags),
            "orb_seat": int(oc._orb_seat), "orb_pos": int(oc._orb_pos),
            "orb_id": int(oc._orb_id), "orb_evoke": int(oc._orb_evoke),
            "cr_kind": int(oc._cr_kind), "cr_seat": int(oc._cr_seat), "cr_hp": int(oc._cr_hp),
            "cr_block": int(oc._cr_block), "cr_alive": int(oc._cr_alive), "cr_hit": int(oc._cr_hit),
            "pw_pid": int(oc._pw_pid), "pw_amt": int(oc._pw_amt),
            "r_seat": int(oc._r_seat), "r_zone": int(oc._r_zone), "r_rid": int(oc._r_rid), "r_flags": int(oc._r_flags),
        }
        add_dec_buf("oc1.card_is_evoker", oc._card_is_evoker)

    if getattr(net, "defect_detail_v1", None) is not None:
        dd1 = net.defect_detail_v1
        mech_meta["defect_detail_v1"] = {
            k.lstrip("_"): (bool(v) if isinstance(v, bool) else int(v))
            for k, v in dd1.__dict__.items()
            if k != "training" and isinstance(v, (int, bool))
        }
        add_dec_buf("dd1.card_tbl", dd1._card_tbl)
        add_dec_buf("dd1.pot_tbl", dd1._pot_tbl)

    if getattr(net, "fool_control_v1", None) is not None:
        fc1 = net.fool_control_v1
        mech_meta["fool_control_v1"] = {
            k.lstrip("_"): (bool(v) if isinstance(v, bool) else int(v))
            for k, v in fc1.__dict__.items()
            if k != "training" and isinstance(v, (int, bool))
        }
        add_dec_buf("fc1.card_tbl", fc1._card_tbl)

    if getattr(net, "ironclad_control_v1", None) is not None:
        ic1 = net.ironclad_control_v1
        mech_meta["ironclad_control_v1"] = {
            k.lstrip("_"): (bool(v) if isinstance(v, bool) else int(v))
            for k, v in ic1.__dict__.items()
            if k != "training" and isinstance(v, (int, bool))
        }
        for bname, buf in (
            ("ic1.c_bits", ic1._c_bits),
            ("ic1.c_vals", ic1._c_vals),
            ("ic1.p_bits", ic1._p_bits),
            ("ic1.pw_p_vec", ic1._pw_p_vec),
            ("ic1.pw_p_unit", ic1._pw_p_unit),
            ("ic1.pw_e_vec", ic1._pw_e_vec),
            ("ic1.v_vec", ic1._v_vec),
            ("ic1.pot_vals", ic1._pot_vals),
        ):
            add_dec_buf(bname, buf)

    if getattr(net, "ironclad_control_v2", None) is not None:
        ic2 = net.ironclad_control_v2
        mech_meta["ironclad_control_v2"] = {
            k.lstrip("_"): (bool(v) if isinstance(v, bool) else int(v))
            for k, v in ic2.__dict__.items()
            if k != "training" and isinstance(v, (int, bool))
        }
        for bname, buf in (
            ("ic2.c_bits", ic2._c_bits),
            ("ic2.c_vals", ic2._c_vals),
            ("ic2.pw_p_vec", ic2._pw_p_vec),
            ("ic2.pw_p_unit", ic2._pw_p_unit),
            ("ic2.pw_e_vec", ic2._pw_e_vec),
            ("ic2.pw_e_unit", ic2._pw_e_unit),
            ("ic2.v_vec", ic2._v_vec),
            ("ic2.pot_vals", ic2._pot_vals),
        ):
            add_dec_buf(bname, buf)

    if getattr(net, "silent_control_v1", None) is not None:
        sc1 = net.silent_control_v1
        mech_meta["silent_control_v1"] = {
            k.lstrip("_"): (bool(v) if isinstance(v, bool) else int(v))
            for k, v in sc1.__dict__.items()
            if k != "training" and isinstance(v, (int, bool))
        }
        add_dec_buf("sc1.card_tbl", sc1._card_tbl)

    if getattr(net, "coop_control_v1", None) is not None:
        cc1 = net.coop_control_v1
        mech_meta["coop_control_v1"] = {
            k.lstrip("_"): (bool(v) if isinstance(v, bool) else int(v))
            for k, v in cc1.__dict__.items()
            if k != "training" and isinstance(v, (int, bool))
        }
        add_dec_buf("cc1.card_tbl", cc1._card_tbl)

    if getattr(net, "coop_control_v2", None) is not None:
        cc2 = net.coop_control_v2
        mech_meta["coop_control_v2"] = {
            k.lstrip("_"): (bool(v) if isinstance(v, bool) else int(v))
            for k, v in cc2.__dict__.items()
            if k != "training" and isinstance(v, (int, bool))
        }
        add_dec_buf("cc2.card_tbl", cc2._card_tbl)

    if getattr(net, "silent_control_v2", None) is not None:
        sc2 = net.silent_control_v2
        mech_meta["silent_control_v2"] = {
            k.lstrip("_"): (bool(v) if isinstance(v, bool) else int(v))
            for k, v in sc2.__dict__.items()
            if k != "training" and isinstance(v, (int, bool))
        }
        add_dec_buf("sc2.card_tbl", sc2._card_tbl)

    if getattr(net, "regent_control_v1", None) is not None:
        rc1 = net.regent_control_v1
        mech_meta["regent_control_v1"] = {
            k.lstrip("_"): (bool(v) if isinstance(v, bool) else int(v))
            for k, v in rc1.__dict__.items()
            if k != "training" and isinstance(v, (int, bool))
        }
        for bname, buf in (
            ("rc1.card_star_gain", rc1._card_star_gain),
            ("rc1.card_forge_amt", rc1._card_forge_amt),
            ("rc1.card_creates_cnt", rc1._card_creates_cnt),
            ("rc1.card_energy_gain", rc1._card_energy_gain),
            ("rc1.card_is_skill", rc1._card_is_skill),
            ("rc1.card_is_status", rc1._card_is_status),
            ("rc1.card_is_curse", rc1._card_is_curse),
            ("rc1.card_is_basic", rc1._card_is_basic),
            ("rc1.card_is_single_tgt_atk", rc1._card_is_single_tgt_atk),
            ("rc1.card_is_draw", rc1._card_is_draw),
            ("rc1.card_is_energy_relief", rc1._card_is_energy_relief),
            ("rc1.card_is_future_star", rc1._card_is_future_star),
            ("rc1.prompt_polarity", rc1._prompt_polarity),
        ):
            add_dec_buf(bname, buf)

    if getattr(net, "necro_control_v1", None) is not None:
        nc1 = net.necro_control_v1
        mech_meta["necro_control_v1"] = {
            k.lstrip("_"): (bool(v) if isinstance(v, bool) else int(v))
            for k, v in nc1.__dict__.items()
            if k != "training" and isinstance(v, (int, bool))
        }
        for bname, buf in (
            ("nc1.card_static", nc1._card_static),
            ("nc1.card_roles", nc1._card_roles),
            ("nc1.var_slots", nc1._var_slots),
            ("nc1.prompt_is_remove", nc1._prompt_is_remove),
            ("nc1.prompt_is_retrieve", nc1._prompt_is_retrieve),
            ("nc1.in_dmg_slots", nc1._in_dmg_slots),
        ):
            add_dec_buf(bname, buf)

    if getattr(net, "necro_control_v2", None) is not None:
        nc2 = net.necro_control_v2
        mech_meta["necro_control_v2"] = {
            k.lstrip("_"): (bool(v) if isinstance(v, bool) else int(v))
            for k, v in nc2.__dict__.items()
            if k != "training" and isinstance(v, (int, bool))
        }
        for bname, buf in (
            ("nc2.card_static", nc2._card_static),
            ("nc2.card_roles", nc2._card_roles),
            ("nc2.var_slots", nc2._var_slots),
            ("nc2.in_dmg_slots", nc2._in_dmg_slots),
        ):
            add_dec_buf(bname, buf)

    if getattr(net, "crystal_mech", None) is not None:
        cm1 = net.crystal_mech
        mech_meta["crystal_mech"] = {
            "id_curse": int(cm1._id_curse), "id_big_tool": int(cm1._id_big_tool), "id_small_tool": int(cm1._id_small_tool),
            "g_kind": int(cm1._g_kind), "d_divinations": int(cm1._d_divinations),
            "cell_x": int(cm1._cell_x), "cell_y": int(cm1._cell_y), "cell_hidden": int(cm1._cell_hidden),
            "cell_item_type": int(cm1._cell_item_type), "cell_item_good": int(cm1._cell_item_good),
            "a_verb": int(cm1._a_verb), "a_aux": int(cm1._a_aux),
        }

    if getattr(net, "crystal_mech_v2", None) is not None:
        cm2 = net.crystal_mech_v2
        mech_meta["crystal_mech_v2"] = {
            "id_card_reward": int(cm2._id_card_reward), "id_curse": int(cm2._id_curse),
            "id_gold": int(cm2._id_gold), "id_potion": int(cm2._id_potion), "id_relic": int(cm2._id_relic),
            "id_big_tool": int(cm2._id_big_tool), "id_small_tool": int(cm2._id_small_tool),
            "g_kind": int(cm2._g_kind), "d_divinations": int(cm2._d_divinations),
            "s_seat": int(cm2._s_seat), "s_acts": int(cm2._s_acts), "s_pot_slots": int(cm2._s_pot_slots),
            "pt_zone": int(cm2._pt_zone), "pt_seat": int(cm2._pt_seat),
            "cell_x": int(cm2._cell_x), "cell_y": int(cm2._cell_y), "cell_hidden": int(cm2._cell_hidden),
            "cell_item_type": int(cm2._cell_item_type), "cell_item_good": int(cm2._cell_item_good),
            "cell_item_idx": int(cm2._cell_item_idx), "a_verb": int(cm2._a_verb), "a_aux": int(cm2._a_aux),
        }

    if getattr(net, "pile_forecast_v1", None) is not None:
        pf1 = net.pile_forecast_v1
        mech_meta["pile_forecast_v1"] = {
            "n_card_rows": int(pf1.n_card_rows), "n_relic_rows": int(pf1.n_relic_rows), "n_power_rows": int(pf1.n_power_rows),
            "id_var_dmg": int(pf1._id_var_dmg), "id_var_blk": int(pf1._id_var_blk), "id_var_psn": int(pf1._id_var_psn),
            "g_kind": int(pf1._g_kind), "g_in_combat": int(pf1._g_in_combat),
            "s_max_energy": int(pf1._s_max_energy), "s_turn_num": int(pf1._s_turn_num),
            "c_zone": int(pf1._c_zone), "c_seat": int(pf1._c_seat), "c_cnt": int(pf1._c_cnt),
            "c_id": int(pf1._c_id), "c_upg": int(pf1._c_upg), "c_ecost": int(pf1._c_ecost),
            "c_cflags": int(pf1._c_cflags), "c_star": int(pf1._c_star), "c_kw": int(pf1._c_kw),
            "r_id": int(pf1._r_id), "pw_pid": int(pf1._pw_pid), "pw_amt": int(pf1._pw_amt),
            "v_vid": int(pf1._v_vid), "v_shown": int(pf1._v_shown), "v_flags": int(pf1._v_flags), "v_tgt": int(pf1._v_tgt),
        }
        add_dec_buf("pf1.card_table", pf1.card_table)
        add_dec_buf("pf1.relic_table", pf1._relic_table)
        add_dec_buf("pf1.pw_amt_table", pf1._pw_amt_table)
        add_dec_buf("pf1.pw_has_table", pf1._pw_has_table)

    if getattr(net, "combat_tactical_v2", None) is not None:
        ct2 = net.combat_tactical_v2
        mech_meta["combat_tactical_v2"] = {
            k.lstrip("_"): (bool(v) if isinstance(v, bool) else int(v))
            for k, v in ct2.__dict__.items()
            if k != "training" and isinstance(v, (int, bool))
        }
        add_dec_buf("ct2.card_table", ct2.card_table)
        add_dec_buf("ct2.potion_table", ct2.potion_table)

    if getattr(net, "class_deck_mech", None) is not None:
        cdm = net.class_deck_mech
        mech_meta["class_deck_mech"] = {
            k.lstrip("_"): (bool(v) if isinstance(v, bool) else int(v))
            for k, v in cdm.__dict__.items()
            if k != "training" and isinstance(v, (int, bool))
        }
        add_dec_buf("cdm.card_table", cdm.card_table)
        add_dec_buf("cdm.card_is_attack", cdm._card_is_attack)
        add_dec_buf("cdm.card_base_cost", cdm._card_base_cost)
        add_dec_buf("cdm.power_table", cdm.power_table)
        add_dec_buf("cdm.relic_table", cdm.relic_table)
        add_dec_buf("cdm.relic_cd_thresh", cdm._relic_cd_thresh)
        add_dec_buf("cdm.relic_trader_table", cdm.relic_trader_table)

    if getattr(net, "macro_obs_v1", None) is not None:
        mo1 = net.macro_obs_v1
        mech_meta["macro_obs_v1"] = {
            k.lstrip("_"): (bool(v) if isinstance(v, bool) else int(v))
            for k, v in mo1.__dict__.items()
            if k != "training" and isinstance(v, (int, bool))
        }
        add_dec_buf("mo1.card_upg_delta_tbl", mo1.card_upg_delta_tbl)
        add_dec_buf("mo1.card_macro_tbl", mo1.card_macro_tbl)
        add_dec_buf("mo1.event_opt_v2_tbl", mo1.event_opt_v2_tbl)
        add_dec_buf("mo1.boss_mech_tbl", mo1.boss_mech_tbl)
        add_dec_buf("mo1.relic_trait_tbl", mo1.relic_trait_tbl)
        add_dec_buf("mo1.var_role_tbl", mo1.var_role_tbl)
        add_dec_buf("mo1.mp_type_tbl", mo1._mp_type_tbl)
        add_dec_buf("mo1.rel_macro_tbl", mo1._rel_macro_tbl)
        add_dec_buf("mo1.orobas_pool12_tbl", mo1._orobas_pool12_tbl)

    if getattr(net, "draw_top_select_v1", None) is not None:
        dts1 = net.draw_top_select_v1
        mech_meta["draw_top_select_v1"] = {
            k.lstrip("_"): (bool(v) if isinstance(v, bool) else int(v))
            for k, v in dts1.__dict__.items()
            if k != "training" and isinstance(v, (int, bool))
        }
        add_dec_buf("dts1.prompt_tbl", dts1._prompt_tbl)
        add_dec_buf("dts1.card_tbl", dts1._card_tbl)

    meta: dict[str, Any] = {
        "format": "SNM1",
        "source_checkpoint": checkpoint_path.name,
        "run": str(extra.get("run", "")),
        "character": char_name,
        "vocab_hash": int(vocab.hash),
        "catalog_hash": int(catalog.hash),
        "reset_flags": reset_flags,
        "floors_scale": floors_scale,
        # SpireNet-Universal trained its win / floors heads with long multi-seat episodes masked
        # (rollout.max_pending_steps), so they are unusable there until refitted by coop_outcome_heads.
        "multiseat_outcome_heads": has_multiseat_outcome_heads(extra),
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
            "plan_slots": int(mc.plan_slots),
            "relic_mech": bool(mc.relic_mech),
            "class_mech": bool(mc.class_mech),
            "tactical_mech": bool(mc.tactical_mech),
            "fool_mech": bool(mc.fool_mech),
            "structured_obs": bool(mc.structured_obs),
            "public_inputs_v2": bool(mc.public_inputs_v2),
            "calc5_inputs": bool(getattr(mc, "calc5_inputs", False)),
            "calc6_inputs": bool(getattr(mc, "calc6_inputs", False)),
            "orb_control_v1": bool(getattr(mc, "orb_control_v1", False)),
            "defect_detail_v1": bool(getattr(mc, "defect_detail_v1", False)),
            "fool_control_v1": bool(getattr(mc, "fool_control_v1", False)),
            "regent_control_v1": bool(getattr(mc, "regent_control_v1", False)),
            "crystal_mech": bool(getattr(mc, "crystal_mech", False)),
            "crystal_mech_v2": bool(getattr(mc, "crystal_mech_v2", False)),
            "pile_forecast_v1": bool(getattr(mc, "pile_forecast_v1", False)),
            "combat_tactical_v2": bool(getattr(mc, "combat_tactical_v2", False)),
            "class_deck_mech": bool(getattr(mc, "class_deck_mech", False)),
            "macro_obs_v1": bool(getattr(mc, "macro_obs_v1", False)),
            "draw_top_select_v1": bool(getattr(mc, "draw_top_select_v1", False)),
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
            "known_draw_positions": bool(tc.known_draw_positions),
            "structured_obs": bool(tc.structured_obs),
            "public_inputs_v2": bool(tc.public_inputs_v2),
            "calc5_inputs": bool(getattr(tc, "calc5_inputs", False)),
            "calc6_inputs": bool(getattr(tc, "calc6_inputs", False)),
        },
        "layout": {
            "n_types": n_ent_type_emb,
            "n_ent_all": n_ent_all,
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
        "mech": mech_meta,
    }

    dec = layout.decoder_tables()
    decoder_arrays: list[tuple[str, np.ndarray, int]] = []
    for name in (
        "id_slot", "id_add", "id_max", "id_off",
        "num_src", "num_src2", "num_mode", "num_arg",
        "num_scale", "num_null", "num_wcol",
    ):
        arr = dec[name][:n_ent_type_emb]
        if name == "num_scale":
            decoder_arrays.append((name, arr.astype("<f4"), 0))
        elif name == "num_null":
            decoder_arrays.append((name, arr.astype(np.uint8), 2))
        else:
            decoder_arrays.append((name, arr.astype("<i4"), 1))
    decoder_arrays.extend(extra_decoder_arrays)

    # Collect learned tensors (excluding static.mlps.*, raw ids.weight, and unused random_ban_input ban_cond_proj).
    use_int8 = dtype.lower() == "int8"
    use_fp16 = use_int8 or dtype.lower() == "fp16"
    weight_tensors: list[tuple[str, np.ndarray, int, bytes]] = []

    def add_tensor(tname: str, np_arr: np.ndarray) -> None:
        arr32 = np.ascontiguousarray(np_arr, dtype="<f4")
        if use_int8 and arr32.ndim >= 2 and INT8_TENSORS.match(tname):
            scales, values = quantize_int8_rows(arr32)
            weight_tensors.append((tname, values, 2, scales.tobytes()))
        elif use_fp16 and arr32.ndim >= 2:
            weight_tensors.append((tname, arr32.astype("<f2"), 1, b""))
        else:
            weight_tensors.append((tname, arr32, 0, b""))

    add_tensor("merged_id_table", merged_id_table)
    for k in sorted(sd.keys()):
        if k == "ids.weight" or k.startswith("static.") or k.startswith("ban_cond_proj."):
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
    for name, arr, dc, scales in weight_tensors:
        _write_array(buf, name, arr, dc, scales)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(buf)
    return {
        "output": str(output_path),
        "bytes": len(buf),
        "dtype": dtype.lower(),
        "tensors": len(weight_tensors),
        "merged_id_shape": list(merged_id_table.shape),
        "character": char_name,
        "reset_flags": meta["reset_flags"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export SpireNet rf=795 checkpoint to .snm for pure .NET 9 inference.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to SpireNet .pt checkpoint")
    parser.add_argument("--output", type=Path, required=True, help="Output .snm file path")
    parser.add_argument("--dtype", choices=("int8", "fp16", "fp32"), default="fp16")
    parser.add_argument("--spire-server-dir", default=None)
    parser.add_argument("--vocab-dir", default=None)
    parser.add_argument("--character", default="")
    parser.add_argument("--outcome-head", type=Path, help="Refitted win / floors head to put on the checkpoint.")
    args = parser.parse_args()

    info = export_spirenet_checkpoint(
        args.checkpoint,
        args.output,
        dtype=args.dtype,
        spire_server_dir=args.spire_server_dir,
        vocab_dir=args.vocab_dir,
        character=args.character,
        outcome_head=args.outcome_head,
    )
    print(
        f"Exported SpireNet ({info['dtype']}, char={info['character'] or 'GENERIC'}, rf={info['reset_flags']}) "
        f"-> {info['output']} ({info['bytes'] / (1024 * 1024):.2f} MiB, {info['tensors']} tensors, "
        f"merged_id={info['merged_id_shape']})"
    )


if __name__ == "__main__":
    main()
