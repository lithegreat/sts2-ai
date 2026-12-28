"""Generate C# ``*Data`` classes and ``Load*()`` helpers for SpireNet ``.snm`` side-modules.

Eliminates manual boilerplate copying between ``export_spirenet.py`` and
``third_party/sts2-ai-core/src/Sts2Rl.Inference/SpireNet/SpireNetModel.V22*.cs`` (and cuts token usage
when porting new upstream SpireNet control/detail modules).

Examples:
    # From a standalone JSON spec:
    python -m sts2_export.codegen_snm_loader --spec spec.json --output out.g.cs

    # Directly from an exported .snm file header:
    python -m sts2_export.codegen_snm_loader \\
        --snm .tools/spirenet-weights/v2.2/SILENT.snm \\
        --module silent_control_v1 \\
        --dec-prefix sc1. \\
        --tensor-prefix silent_control_v1. \\
        --output third_party/sts2-ai-core/src/Sts2Rl.Inference/SpireNet/SpireNetModel.SilentV1.g.cs
"""
from __future__ import annotations

import argparse
import json
import re
import struct
from pathlib import Path
from typing import Any

# Matches export_spirenet.py binary layout:
#   <III: magic, version, meta_len
#   meta JSON bytes
#   <I: n_decoder_arrays -> repeated (_write_array)
#   <I: n_weight_tensors -> repeated (_write_array)
_DTYPE_BYTES: dict[int, int] = {
    0: 4,  # float32
    1: 2,  # float16
    2: 4,  # int32
    3: 1,  # uint8
}


def snake_to_pascal(name: str) -> str:
    """Convert ``snake_case`` (optionally dotted) identifier to C# ``PascalCase``."""
    clean = name.lstrip("_")
    parts = [p for p in re.split(r"[._]+", clean) if p]
    if not parts:
        return "Field"
    out = "".join(p[:1].upper() + p[1:] for p in parts)
    if out[0].isdigit():
        out = "F" + out
    return out


def _cs_type_for_value(value: Any) -> str:
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "string"
    raise TypeError(f"Unsupported metadata field value type: {type(value).__name__} ({value!r})")


def _cs_getter_for_type(cs_type: str, key: str) -> str:
    if cs_type == "bool":
        return f'Gb(j, "{key}")'
    if cs_type == "int":
        return f'Gi(j, "{key}")'
    if cs_type == "float":
        return f'Gf(j, "{key}")'
    if cs_type == "string":
        return f'Gs(j, "{key}")'
    raise ValueError(f"Unsupported C# scalar type: {cs_type}")


def _skip_array_table(data: memoryview, offset: int) -> tuple[list[tuple[str, int, tuple[int, ...]]], int]:
    """Read array metadata (name, dtype_code, shape) from an SNM section without loading payloads."""
    (count,) = struct.unpack_from("<I", data, offset)
    offset += 4
    entries: list[tuple[str, int, tuple[int, ...]]] = []
    for _ in range(count):
        name_len, dtype_code, ndim = struct.unpack_from("<HBB", data, offset)
        offset += 4
        name = bytes(data[offset : offset + name_len]).decode("utf-8")
        offset += name_len
        shape = struct.unpack_from(f"<{ndim}I", data, offset) if ndim > 0 else ()
        offset += 4 * ndim
        elem_size = _DTYPE_BYTES.get(dtype_code)
        if elem_size is None:
            raise ValueError(f"Unknown SNM dtype_code={dtype_code} for array {name!r}")
        n_elems = 1
        for d in shape:
            n_elems *= d
        offset += n_elems * elem_size
        entries.append((name, dtype_code, shape))
    return entries, offset


def read_snm_header(snm_path: Path) -> tuple[dict[str, Any], list[tuple[str, int, tuple[int, ...]]], list[tuple[str, int, tuple[int, ...]]]]:
    """Read JSON metadata and array inventories from an ``.snm`` file."""
    raw = snm_path.read_bytes()
    mv = memoryview(raw)
    _magic, version, meta_len = struct.unpack_from("<III", mv, 0)
    if version < 1 or meta_len <= 0 or 12 + meta_len > len(raw):
        raise ValueError(f"Invalid SNM header in {snm_path}: version={version}, meta_len={meta_len}")
    meta = json.loads(bytes(mv[12 : 12 + meta_len]).decode("utf-8"))
    dec_entries, off = _skip_array_table(mv, 12 + meta_len)
    tensor_entries, _ = _skip_array_table(mv, off)
    return meta, dec_entries, tensor_entries


def _strip_prefix(name: str, prefix: str) -> str:
    if prefix and name.startswith(prefix):
        return name[len(prefix) :]
    return name


def _dtype_to_cs_array(dtype_code: int) -> str:
    if dtype_code in (0, 1):
        return "float[]"
    if dtype_code == 2:
        return "int[]"
    if dtype_code == 3:
        return "byte[]"
    raise ValueError(f"Unsupported dtype_code: {dtype_code}")


def render_cs_module_loader(spec: dict[str, Any]) -> str:
    """Render a deterministic C# partial file with ``*Data`` class and ``Load*()`` method.

    Expected ``spec`` keys:
        - ``module`` (str): snake_case module name, e.g. ``silent_control_v1``
        - ``meta`` (dict[str, bool|int|float|str]): JSON metadata keys & example values
        - ``dec_f32`` (list[str], optional): decoder float32 buffer keys
        - ``dec_i32`` (list[str], optional): decoder int32 buffer keys
        - ``dec_u8`` (list[str], optional): decoder byte buffer keys
        - ``tensors`` (list[str], optional): weight tensor keys
        - ``dec_prefix`` (str, optional): prefix stripped when naming C# properties for decoder buffers
        - ``tensor_prefix`` (str, optional): prefix stripped when naming C# properties for tensors
    """
    module_name = str(spec["module"])
    pascal = snake_to_pascal(module_name)
    class_name = f"{pascal}Data"
    loader_name = f"Load{pascal}"

    meta: dict[str, Any] = dict(spec.get("meta") or {})
    dec_f32: list[str] = list(spec.get("dec_f32") or [])
    dec_i32: list[str] = list(spec.get("dec_i32") or [])
    dec_u8: list[str] = list(spec.get("dec_u8") or [])
    tensors: list[str] = list(spec.get("tensors") or [])
    dec_prefix = str(spec.get("dec_prefix") or "")
    tensor_prefix = str(spec.get("tensor_prefix") or "")

    scalar_types: dict[str, str] = {}
    used_cs_types: set[str] = set()
    for key, val in meta.items():
        cs_t = _cs_type_for_value(val)
        scalar_types[key] = cs_t
        used_cs_types.add(cs_t)

    lines: list[str] = [
        "// <auto-generated by python/sts2_export/codegen_snm_loader.py />",
        "using System.Collections.Generic;",
        "using System.Text.Json;",
        "",
        "namespace Sts2Rl.Inference.SpireNet;",
        "",
        f"internal sealed class {class_name}",
        "{",
    ]

    # Group scalar fields by C# type for compact readable output.
    for cs_t in ("bool", "int", "float", "string"):
        names = [snake_to_pascal(k) for k, t in scalar_types.items() if t == cs_t]
        if names:
            lines.append(f"    public {cs_t} " + ", ".join(names) + ";")

    array_decls: list[tuple[str, str]] = []
    if dec_f32:
        array_decls.append(("float[]", ", ".join(snake_to_pascal(_strip_prefix(k, dec_prefix)) for k in dec_f32)))
    if dec_i32:
        array_decls.append(("int[]", ", ".join(snake_to_pascal(_strip_prefix(k, dec_prefix)) for k in dec_i32)))
    if dec_u8:
        array_decls.append(("byte[]", ", ".join(snake_to_pascal(_strip_prefix(k, dec_prefix)) for k in dec_u8)))
    if tensors:
        array_decls.append(("float[]", ", ".join(snake_to_pascal(_strip_prefix(k, tensor_prefix)) for k in tensors)))
    if array_decls:
        if any(True for _ in scalar_types):
            lines.append("")
        for arr_t, names_csv in array_decls:
            lines.append(f"    public required {arr_t} {names_csv};")

    lines.extend([
        "}",
        "",
        "public sealed partial class SpireNetModel",
        "{",
    ])

    params = ["JsonElement j"]
    if dec_f32:
        params.append("Dictionary<string, float[]> decF32")
    if dec_i32:
        params.append("Dictionary<string, int[]> decI32")
    if dec_u8:
        params.append("Dictionary<string, byte[]> decU8")
    if tensors:
        params.append("Dictionary<string, (float[] Data, int[] Shape)> tensors")

    lines.append(f"    private static {class_name} {loader_name}(")
    lines.append("        " + ",\n        ".join(params) + ")")
    lines.append("    {")

    if "int" in used_cs_types:
        lines.append("        static int Gi(JsonElement e, string k) => e.GetProperty(k).GetInt32();")
    if "bool" in used_cs_types:
        lines.append("        static bool Gb(JsonElement e, string k) => e.TryGetProperty(k, out var v) && v.GetBoolean();")
    if "float" in used_cs_types:
        lines.append("        static float Gf(JsonElement e, string k) => e.GetProperty(k).GetSingle();")
    if "string" in used_cs_types:
        lines.append('        static string Gs(JsonElement e, string k) => e.GetProperty(k).GetString() ?? "";')
    if tensors:
        lines.append("        float[] T(string k) => tensors[k].Data;")

    lines.append(f"        return new {class_name}")
    lines.append("        {")

    assignments: list[str] = []
    for key, cs_t in scalar_types.items():
        assignments.append(f"            {snake_to_pascal(key)} = {_cs_getter_for_type(cs_t, key)},")
    for key in dec_f32:
        assignments.append(f'            {snake_to_pascal(_strip_prefix(key, dec_prefix))} = decF32["{key}"],')
    for key in dec_i32:
        assignments.append(f'            {snake_to_pascal(_strip_prefix(key, dec_prefix))} = decI32["{key}"],')
    for key in dec_u8:
        assignments.append(f'            {snake_to_pascal(_strip_prefix(key, dec_prefix))} = decU8["{key}"],')
    for key in tensors:
        assignments.append(f'            {snake_to_pascal(_strip_prefix(key, tensor_prefix))} = T("{key}"),')

    lines.extend(assignments)
    lines.extend([
        "        };",
        "    }",
        "}",
        "",
    ])
    return "\n".join(lines)


def build_spec_from_snm(
    snm_path: Path,
    module_name: str,
    dec_prefix: str = "",
    tensor_prefix: str = "",
) -> dict[str, Any]:
    """Extract a codegen spec dict for ``module_name`` from an exported ``.snm`` file."""
    meta, dec_entries, tensor_entries = read_snm_header(snm_path)
    mech_meta = meta.get("mech_meta") or {}
    if module_name not in mech_meta:
        available = sorted(mech_meta.keys())
        raise KeyError(f"Module {module_name!r} not found in mech_meta of {snm_path}. Available: {available}")

    dec_f32: list[str] = []
    dec_i32: list[str] = []
    dec_u8: list[str] = []
    if dec_prefix:
        for name, dtype_code, _shape in dec_entries:
            if not name.startswith(dec_prefix):
                continue
            cs_arr = _dtype_to_cs_array(dtype_code)
            if cs_arr == "float[]":
                dec_f32.append(name)
            elif cs_arr == "int[]":
                dec_i32.append(name)
            elif cs_arr == "byte[]":
                dec_u8.append(name)

    tensors: list[str] = []
    if tensor_prefix:
        for name, _dtype_code, _shape in tensor_entries:
            if name.startswith(tensor_prefix):
                tensors.append(name)

    return {
        "module": module_name,
        "meta": mech_meta[module_name],
        "dec_f32": dec_f32,
        "dec_i32": dec_i32,
        "dec_u8": dec_u8,
        "tensors": tensors,
        "dec_prefix": dec_prefix,
        "tensor_prefix": tensor_prefix,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate C# *Data class and Load*() method for an SNM side-module.")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--spec", type=Path, help="Path to a JSON module spec file")
    src.add_argument("--snm", type=Path, help="Path to an exported .snm file to inspect")
    parser.add_argument("--module", type=str, default="", help="Module name inside meta.mech_meta (required with --snm)")
    parser.add_argument("--dec-prefix", type=str, default="", help="Decoder buffer key prefix to include/strip")
    parser.add_argument("--tensor-prefix", type=str, default="", help="Weight tensor key prefix to include/strip")
    parser.add_argument("--output", type=Path, required=True, help="Output .cs file path")
    args = parser.parse_args(argv)

    if args.spec is not None:
        spec = json.loads(args.spec.read_text(encoding="utf-8"))
    else:
        if not args.module:
            parser.error("--module is required when using --snm")
        spec = build_spec_from_snm(
            args.snm,
            module_name=args.module,
            dec_prefix=args.dec_prefix,
            tensor_prefix=args.tensor_prefix,
        )

    cs_code = render_cs_module_loader(spec)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(cs_code, encoding="utf-8")
    print(f"Generated {args.output} ({len(cs_code.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
