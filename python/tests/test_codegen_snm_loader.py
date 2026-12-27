from __future__ import annotations

import json
import struct
from pathlib import Path

from sts2_export.codegen_snm_loader import (
    build_spec_from_snm,
    render_cs_module_loader,
    snake_to_pascal,
)


def _pack_array(name: str, dtype_code: int, shape: tuple[int, ...], payload: bytes) -> bytes:
    nb = name.encode("utf-8")
    out = bytearray()
    out.extend(struct.pack("<HBB", len(nb), dtype_code, len(shape)))
    out.extend(nb)
    for d in shape:
        out.extend(struct.pack("<I", d))
    out.extend(payload)
    return bytes(out)


def test_snake_to_pascal() -> None:
    assert snake_to_pascal("silent_control_v1") == "SilentControlV1"
    assert snake_to_pascal("_n_card_rows") == "NCardRows"
    assert snake_to_pascal("sc1.hand_in_w") == "Sc1HandInW"


def test_render_cs_module_loader_from_spec() -> None:
    spec = {
        "module": "silent_control_v1",
        "meta": {
            "has_turn": True,
            "n_card_rows": 42,
            "scale": 0.5,
        },
        "dec_f32": ["sc1.card_tbl"],
        "dec_u8": ["sc1.flags"],
        "tensors": ["silent_control_v1.hand_in.weight"],
        "dec_prefix": "sc1.",
        "tensor_prefix": "silent_control_v1.",
    }
    cs = render_cs_module_loader(spec)
    assert "internal sealed class SilentControlV1Data" in cs
    assert "private static SilentControlV1Data LoadSilentControlV1(" in cs
    assert "public bool HasTurn;" in cs
    assert "public int NCardRows;" in cs
    assert "public float Scale;" in cs
    assert "public required float[] CardTbl;" in cs
    assert "public required byte[] Flags;" in cs
    assert "public required float[] HandInWeight;" in cs
    assert 'HasTurn = Gb(j, "has_turn"),' in cs
    assert 'NCardRows = Gi(j, "n_card_rows"),' in cs
    assert 'CardTbl = decF32["sc1.card_tbl"],' in cs
    assert 'Flags = decU8["sc1.flags"],' in cs
    assert 'HandInWeight = T("silent_control_v1.hand_in.weight"),' in cs


def test_build_spec_from_synthetic_snm(tmp_path: Path) -> None:
    meta = {
        "mech_meta": {
            "silent_control_v2": {
                "has_foe": False,
                "hand_hid": 16,
            }
        }
    }
    meta_bytes = json.dumps(meta).encode("utf-8")
    buf = bytearray()
    buf.extend(struct.pack("<III", 0x314D4E53, 1, len(meta_bytes)))
    buf.extend(meta_bytes)
    # 2 decoder arrays: 1 float32 (2 elems), 1 uint8 (3 elems)
    buf.extend(struct.pack("<I", 2))
    buf.extend(_pack_array("sc2.card_tbl", 0, (2,), b"\x00" * 8))
    buf.extend(_pack_array("other.buf", 3, (3,), b"\x00" * 3))
    # 1 weight tensor: float16 (4 elems)
    buf.extend(struct.pack("<I", 1))
    buf.extend(_pack_array("sc2.hand_out.w", 1, (2, 2), b"\x00" * 8))

    snm_path = tmp_path / "SILENT.snm"
    snm_path.write_bytes(bytes(buf))

    spec = build_spec_from_snm(
        snm_path,
        module_name="silent_control_v2",
        dec_prefix="sc2.",
        tensor_prefix="sc2.",
    )
    assert spec["dec_f32"] == ["sc2.card_tbl"]
    assert spec["dec_u8"] == []
    assert spec["tensors"] == ["sc2.hand_out.w"]

    cs = render_cs_module_loader(spec)
    assert "internal sealed class SilentControlV2Data" in cs
    assert 'HandHid = Gi(j, "hand_hid"),' in cs
    assert 'HandOutW = T("sc2.hand_out.w"),' in cs
