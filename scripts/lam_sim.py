#!/usr/bin/env python3
"""
Minimal C99 Laminate kernel compiler & binary-I/O runner builder for Python fixture generators
(`scripts/gen_lam_hullwave*.py` and `bazel/lam_build_tool.py`).

Bridges `lam compile -corpus <file.lay> -entry <kernel> -out <dir>` to packed f32/f64
binary-I/O `bench_c` (and optional `sim_c`) executables, staging prebuilt artifacts from
`LAM_PREBUILT_MANIFEST` when present.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import stat
import subprocess
from dataclasses import dataclass

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _normalize_corpus_rel(corpus_lay: str) -> str:
    ap = os.path.abspath(corpus_lay)
    try:
        rel = os.path.relpath(ap, ROOT).replace(os.sep, "/")
        if not rel.startswith(".."):
            return rel
    except ValueError:
        pass
    parts = ap.replace(os.sep, "/").split("/")
    if len(parts) >= 2:
        return "/".join(parts[-2:])
    return os.path.basename(ap)


def _load_prebuilt_manifests() -> list[tuple[str, dict]]:
    raw = os.environ.get("LAM_PREBUILT_MANIFEST", "").strip()
    if not raw:
        return []
    manifests: list[tuple[str, dict]] = []
    for path in raw.split(os.pathsep):
        path = path.strip()
        if not path or not os.path.isfile(path):
            continue
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            manifests.append((os.path.dirname(os.path.abspath(path)), data))
    return manifests


def _resolve_prebuilt_dir(manifest_dir: str, entry_dir: str) -> str:
    if os.path.isabs(entry_dir):
        return entry_dir
    for base in (os.getcwd(), manifest_dir, ROOT):
        cand = os.path.abspath(os.path.join(base, entry_dir))
        if os.path.isdir(cand):
            return cand
    return os.path.abspath(os.path.join(manifest_dir, entry_dir))


def _stage_prebuilt_files(src_dir: str, out_dir: str, filenames: list[str]) -> None:
    os.makedirs(out_dir, exist_ok=True)
    for name in filenames:
        src = os.path.join(src_dir, name)
        if not os.path.isfile(src):
            continue
        dst = os.path.join(out_dir, name)
        if os.path.lexists(dst):
            if os.path.realpath(src) == os.path.realpath(dst):
                continue
            os.unlink(dst)
        shutil.copy2(src, dst)
        mode = stat.S_IMODE(os.lstat(dst).st_mode)
        if not (mode & stat.S_IWUSR):
            os.chmod(dst, mode | stat.S_IWUSR)


def _try_stage_prebuilt_kernel(
    corpus_lay: str,
    entry: str,
    out_dir: str,
    dims: str,
    build_sim: bool,
    io_dtype: str,
    allow_cli_dims: bool,
) -> bool:
    manifests = _load_prebuilt_manifests()
    if not manifests:
        return False
    corpus_rel = _normalize_corpus_rel(corpus_lay)
    req_bins = ["bench_c"] + (["sim_c"] if build_sim else [])
    optional_files = ["kernel.h", "kernel.c", "bench_c", "sim_c"]

    for manifest_dir, data in manifests:
        for item in data.get("kernels", ()):
            if item.get("corpus") != corpus_rel or item.get("entry") != entry:
                continue
            if item.get("io_dtype", "f32") != io_dtype:
                continue
            if bool(item.get("allow_cli_dims", False)) != bool(allow_cli_dims):
                continue
            if item.get("dims", "") != dims:
                continue
            if build_sim and not bool(item.get("build_sim", False)):
                continue
            src_dir = _resolve_prebuilt_dir(manifest_dir, item.get("dir", ""))
            if not all(os.path.isfile(os.path.join(src_dir, b)) for b in req_bins):
                continue
            _stage_prebuilt_files(src_dir, out_dir, optional_files)
            return True
    return False


def _clang_cmd() -> list[str]:
    clt = "/Library/Developer/CommandLineTools/usr/bin/clang"
    sdk = "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk"
    if os.path.isfile(clt) and os.path.isdir(sdk):
        return [clt, "-isysroot", sdk]
    return ["clang"]


@dataclass
class FieldSpec:
    c_type: str
    name: str
    array_len: int = 0


@dataclass
class ParamSpec:
    name: str
    c_type: str
    is_buf: bool
    is_const: bool
    dim_expr: str = ""
    elem_bytes: int = 0


@dataclass
class KernelABI:
    fn_name: str
    dims: list[str]
    inputs: list[ParamSpec]
    outputs: list[ParamSpec]
    structs: dict[str, list[FieldSpec]]


def _is_aux_state_param(name: str) -> bool:
    low = name.lower()
    if low.startswith("in_"):
        low = low[3:]
    return (
        low in {"kw", "aux", "turb", "sst"}
        or low.startswith(("aux_", "kw_", "sst_", "turb_"))
        or low.endswith(("_aux", "_state"))
    )


def _detect_aux_pairs(abi: KernelABI) -> list[tuple[int, int, ParamSpec]]:
    pairs: list[tuple[int, int, ParamSpec]] = []
    for oi, outp in enumerate(abi.outputs[1:], start=1):
        if not outp.is_buf or oi >= len(abi.inputs):
            continue
        inp = abi.inputs[oi]
        if not inp.is_buf or not _is_aux_state_param(inp.name):
            continue
        if inp.c_type == outp.c_type and (inp.dim_expr or "dim_N") == (outp.dim_expr or "dim_N"):
            pairs.append((oi, oi, inp))
    return pairs


_PRIM_TYPES = {"double", "float", "uint64_t", "df64", "int32_t", "int", "bool", "uint8_t"}


def parse_structs(src: str) -> dict[str, list[FieldSpec]]:
    structs: dict[str, list[FieldSpec]] = {}
    for m in re.finditer(r"typedef\s+struct\s*\{([^}]*)\}\s*(\w+)\s*;", src, re.S):
        body, name = m.group(1), m.group(2)
        if name == "df64" or name == "df64_pair":
            continue
        fields: list[FieldSpec] = []
        for raw_line in body.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("//"):
                continue
            fm = re.match(r"^(\w+)\s+(\w+)(?:\[(\d+)\])?\s*;$", line)
            if fm:
                fields.append(FieldSpec(fm.group(1), fm.group(2), int(fm.group(3) or 0)))
        structs[name] = fields
    return structs


def count_leaves(c_type: str, structs: dict[str, list[FieldSpec]]) -> int:
    if c_type in _PRIM_TYPES:
        return 1
    if c_type not in structs:
        raise ValueError(f"Unknown ABI struct type: {c_type}")
    total = 0
    for f in structs[c_type]:
        n = count_leaves(f.c_type, structs)
        total += n * (f.array_len if f.array_len > 0 else 1)
    return total


def emit_read_val(
    c_type: str,
    expr: str,
    ptr_var: str,
    structs: dict[str, list[FieldSpec]],
    indent: str = "    ",
    depth: int = 0,
    io_c: str = "float",
) -> list[str]:
    if c_type == "double":
        return [f"{indent}{expr} = (double)(*{ptr_var}++);"]
    if c_type == "uint64_t":
        return [f"{indent}{{ double _d = (double)(*{ptr_var}++); memcpy(&({expr}), &_d, 8); }}"]
    if c_type == "float":
        return [f"{indent}{expr} = (float)(*{ptr_var}++);"]
    if c_type == "df64":
        return [f"{indent}{expr} = df64_from_f32((float)(*{ptr_var}++));"]
    if c_type in ("int32_t", "int"):
        rnd = "lround" if io_c == "double" else "lroundf"
        return [f"{indent}{expr} = (int32_t){rnd}(*{ptr_var}++);"]
    if c_type == "bool":
        return [f"{indent}{expr} = (*{ptr_var}++ != 0.0);"]
    if c_type == "uint8_t":
        return [f"{indent}{expr} = (*{ptr_var}++ != 0.0) ? 1u : 0u;"]
    lines: list[str] = []
    for f in structs[c_type]:
        if f.array_len > 0:
            iv = f"_i{depth}"
            lines.append(f"{indent}for (int {iv} = 0; {iv} < {f.array_len}; {iv}++) {{")
            lines.extend(emit_read_val(f.c_type, f"({expr}).{f.name}[{iv}]", ptr_var, structs, indent + "    ", depth + 1, io_c=io_c))
            lines.append(f"{indent}}}")
        else:
            lines.extend(emit_read_val(f.c_type, f"({expr}).{f.name}", ptr_var, structs, indent, depth + 1, io_c=io_c))
    return lines


def emit_write_val(
    c_type: str,
    expr: str,
    ptr_var: str,
    structs: dict[str, list[FieldSpec]],
    indent: str = "    ",
    depth: int = 0,
    io_c: str = "float",
) -> list[str]:
    if c_type == "double":
        return [f"{indent}*{ptr_var}++ = ({io_c})({expr});"]
    if c_type == "uint64_t":
        return [f"{indent}{{ double _d; memcpy(&_d, &({expr}), 8); *{ptr_var}++ = ({io_c})_d; }}"]
    if c_type == "float":
        return [f"{indent}*{ptr_var}++ = ({io_c})({expr});"]
    if c_type == "df64":
        return [f"{indent}*{ptr_var}++ = ({io_c})df64_to_f32({expr});"]
    if c_type in ("int32_t", "int"):
        return [f"{indent}*{ptr_var}++ = ({io_c})({expr});"]
    if c_type in ("bool", "uint8_t"):
        one = "1.0" if io_c == "double" else "1.0f"
        zero = "0.0" if io_c == "double" else "0.0f"
        return [f"{indent}*{ptr_var}++ = ({expr}) ? {one} : {zero};"]
    lines: list[str] = []
    for f in structs[c_type]:
        if f.array_len > 0:
            iv = f"_i{depth}"
            lines.append(f"{indent}for (int {iv} = 0; {iv} < {f.array_len}; {iv}++) {{")
            lines.extend(emit_write_val(f.c_type, f"({expr}).{f.name}[{iv}]", ptr_var, structs, indent + "    ", depth + 1, io_c=io_c))
            lines.append(f"{indent}}}")
        else:
            lines.extend(emit_write_val(f.c_type, f"({expr}).{f.name}", ptr_var, structs, indent, depth + 1, io_c=io_c))
    return lines


def parse_c_abi(out_dir: str) -> KernelABI:
    with open(os.path.join(out_dir, "kernel.h"), encoding="utf-8") as f:
        h_text = f.read()
    with open(os.path.join(out_dir, "bench_c.c"), encoding="utf-8") as f:
        bc_text = f.read()
    structs = parse_structs(h_text)

    pm = re.search(r"void\s+(\w+)\s*\(([^)]+)\)\s*;", h_text)
    if not pm:
        raise RuntimeError(f"Could not parse kernel prototype from {out_dir}/kernel.h")
    fn_name = pm.group(1)
    raw_params = [p.strip() for p in pm.group(2).split(",")]

    dims: list[str] = []
    inputs: list[ParamSpec] = []
    outputs: list[ParamSpec] = []

    for rp in raw_params:
        if rp.endswith("fault_bits"):
            continue
        if rp.startswith("int32_t dim_"):
            dims.append(rp.split()[-1])
            continue
        m_ptr = re.match(r"^(const\s+)?(\w+)\*\s*(?:restrict\s+)?(\w+)$", rp)
        if m_ptr:
            is_const = bool(m_ptr.group(1))
            ty, nm = m_ptr.group(2), m_ptr.group(3)
            if nm.startswith("out_"):
                outputs.append(ParamSpec(nm, ty, is_buf=False, is_const=False))
            else:
                inputs.append(ParamSpec(nm, ty, is_buf=True, is_const=is_const))
        else:
            parts = rp.split()
            ty, nm = parts[-2], parts[-1]
            inputs.append(ParamSpec(nm, ty, is_buf=False, is_const=True))

    for idx, inp in enumerate(inputs):
        if inp.is_buf:
            cm = re.search(rf"_in_{idx}\s*=\s*\([^)]+\)calloc\(\(size_t\)\((.+?)\),\s*sizeof\(", bc_text)
            if cm:
                inp.dim_expr = cm.group(1)
    for idx, outp in enumerate(outputs):
        cm = re.search(rf"_out_{idx}\s*=\s*\([^)]+\)calloc\(\(size_t\)\((.+?)\),\s*sizeof\(", bc_text)
        if cm:
            outp.is_buf = True
            outp.dim_expr = cm.group(1)

    return KernelABI(fn_name=fn_name, dims=dims, inputs=inputs, outputs=outputs, structs=structs)


def _parse_dims_map(dims_spec: str, dim_names: list[str]) -> dict[str, int]:
    res: dict[str, int] = {}
    if not dims_spec:
        return res
    parts = [p.strip() for p in dims_spec.split(",") if p.strip()]
    pos_idx = 0
    for part in parts:
        if "=" in part:
            k, v = part.split("=", 1)
            k = k.strip()
            res[f"dim_{k}" if not k.startswith("dim_") else k] = int(v.strip())
        else:
            if pos_idx < len(dim_names):
                res[dim_names[pos_idx]] = int(part)
                pos_idx += 1
    return res


def _emit_dim_decls(abi: KernelABI, dims_map: dict[str, int], allow_cli_override: bool = False) -> list[str]:
    lines: list[str] = []
    for d in abi.dims:
        if d not in dims_map and not allow_cli_override:
            raise ValueError(f"Missing required runtime dimension {d} for {abi.fn_name}")
        lines.append(f"    int32_t {d} = {dims_map.get(d, 0)};")
    if allow_cli_override and abi.dims:
        lines.append("    for (int _ai = 4; _ai < argc; _ai++) {")
        lines.append("        const char* _eq = strchr(argv[_ai], '=');")
        lines.append("        if (!_eq) continue;")
        lines.append("        size_t _kl = (size_t)(_eq - argv[_ai]);")
        lines.append("        int32_t _kv = atoi(_eq + 1);")
        for d in abi.dims:
            short = d[4:] if d.startswith("dim_") else d
            lines.append(
                f'        if ((_kl == {len(d)}u && strncmp(argv[_ai], "{d}", {len(d)}u) == 0) || '
                f'(_kl == {len(short)}u && strncmp(argv[_ai], "{short}", {len(short)}u) == 0)) {{ {d} = _kv; }}'
            )
        lines.append("    }")
    return lines


def _emit_read_all_io(io_c: str) -> list[str]:
    return [
        f"static {io_c}* read_all_io(const char* path, size_t expected) {{",
        '    FILE* f = fopen(path, "rb");',
        '    if (!f) { fprintf(stderr, "cannot open input %s\\n", path); exit(2); }',
        f"    {io_c}* buf = ({io_c}*)malloc(expected * sizeof({io_c}));",
        '    if (!buf) { fprintf(stderr, "oom\\n"); exit(3); }',
        f"    size_t got = fread(buf, sizeof({io_c}), expected, f);",
        "    fclose(f);",
        "    if (got != expected) {",
        '        fprintf(stderr, "short read on %s: got %zu vals, expected %zu\\n", path, got, expected);',
        "        exit(4);",
        "    }",
        "    return buf;",
        "}",
    ]


def _emit_io_terms(params: list[ParamSpec], structs: dict[str, list[FieldSpec]]) -> list[str]:
    terms: list[str] = []
    for p in params:
        nl = count_leaves(p.c_type, structs)
        terms.append(f"((size_t)({p.dim_expr}) * {nl}u)" if p.is_buf else f"{nl}u")
    return terms


def _emit_sim_aux_pingpong(
    abi: KernelABI,
    call_args: list[str],
    in0_pos: int,
    out0_pos: int,
    type_for_spec,
    indent: str,
) -> tuple[list[str], list[str], list[str], list[str]]:
    sim_args = list(call_args)
    sim_args[in0_pos] = "_cur_in"
    sim_args[out0_pos] = "_cur_out"
    decls: list[str] = []
    swaps: list[str] = []
    finis: list[str] = []
    for pid, (pi, oi, spec) in enumerate(_detect_aux_pairs(abi)):
        ty = type_for_spec(spec)
        sim_args[in0_pos + pi] = f"_cur_aux_in_{pid}"
        sim_args[out0_pos + oi] = f"_cur_aux_out_{pid}"
        decls.append(f"{indent}{ty} _cur_aux_in_{pid} = _in_{pi};")
        decls.append(f"{indent}{ty} _cur_aux_out_{pid} = _out_{oi};")
        swaps.append(
            f"{indent}    {ty} _atmp_{pid} = _cur_aux_in_{pid}; _cur_aux_in_{pid} = _cur_aux_out_{pid}; _cur_aux_out_{pid} = _atmp_{pid};"
        )
        finis.append(f"{indent}_out_{oi} = _cur_aux_in_{pid};")
    return sim_args, decls, swaps, finis


def _build_c_bench_or_sim(
    out_dir: str,
    abi: KernelABI,
    dims_map: dict[str, int],
    mode: str,
    io_dtype: str = "f32",
    allow_cli_dims: bool = False,
) -> str:
    """Builds `bench_c` (mode='bench') or `sim_c` (mode='sim') with `<in.bin> <out.bin> [steps] [K=V ...]` CLI."""
    io_c = "double" if io_dtype == "f64" else "float"
    lines = [
        "#include <math.h>",
        "#include <stdbool.h>",
        "#include <stdint.h>",
        "#include <stdio.h>",
        "#include <stdlib.h>",
        "#include <string.h>",
        "#include <time.h>",
        '#include "kernel.h"',
        "",
        *_emit_read_all_io(io_c),
        "",
        "int main(int argc, char** argv) {",
        '    if (argc < 3) { fprintf(stderr, "Usage: %s <in.bin> <out.bin> [iters_or_steps] [DIM=VAL ...]\\n", argv[0]); return 1; }',
        "    const char* in_path = argv[1];",
        "    const char* out_path = argv[2];",
        "    int steps = argc > 3 ? atoi(argv[3]) : 1;",
        "    if (steps <= 0) steps = 1;",
    ]
    lines.extend(_emit_dim_decls(abi, dims_map, allow_cli_override=allow_cli_dims))

    in_terms = _emit_io_terms(abi.inputs, abi.structs)
    lines.append(f"    size_t total_in = {' + '.join(in_terms) if in_terms else '0u'};")
    lines.append(f"    {io_c}* raw_in = total_in > 0 ? read_all_io(in_path, total_in) : NULL;")
    lines.append(f"    const {io_c}* _rp = raw_in;")

    call_args = list(abi.dims)
    for i, inp in enumerate(abi.inputs):
        if inp.is_buf:
            lines.append(f"    size_t _in_{i}_n = (size_t)({inp.dim_expr});")
            lines.append(f"    {inp.c_type}* _in_{i} = ({inp.c_type}*)calloc(_in_{i}_n > 0 ? _in_{i}_n : 1u, sizeof({inp.c_type}));")
            lines.append(f"    for (size_t _k = 0; _k < _in_{i}_n; _k++) {{")
            lines.extend(emit_read_val(inp.c_type, f"_in_{i}[_k]", "_rp", abi.structs, "        ", io_c=io_c))
            lines.append("    }")
            call_args.append(f"_in_{i}")
        else:
            lines.append(f"    {inp.c_type} _in_{i}; memset(&_in_{i}, 0, sizeof(_in_{i}));")
            lines.extend(emit_read_val(inp.c_type, f"_in_{i}", "_rp", abi.structs, "    ", io_c=io_c))
            call_args.append(f"_in_{i}")
    lines.append("    free(raw_in);")

    out_terms = _emit_io_terms(abi.outputs, abi.structs)
    for i, outp in enumerate(abi.outputs):
        if outp.is_buf:
            lines.append(f"    size_t _out_{i}_n = (size_t)({outp.dim_expr});")
            lines.append(f"    {outp.c_type}* _out_{i} = ({outp.c_type}*)calloc(_out_{i}_n > 0 ? _out_{i}_n : 1u, sizeof({outp.c_type}));")
            call_args.append(f"_out_{i}")
        else:
            lines.append(f"    {outp.c_type} _out_{i}; memset(&_out_{i}, 0, sizeof(_out_{i}));")
            call_args.append(f"&_out_{i}")
    call_args.append("&_flt")
    lines.append("    uint32_t _flt = 0u;")
    lines.append("    struct timespec _t0, _t1;")
    lines.append("    clock_gettime(CLOCK_MONOTONIC, &_t0);")

    if mode == "sim":
        sim_args, aux_decl_lines, aux_swap_lines, aux_fini_lines = _emit_sim_aux_pingpong(
            abi, call_args, len(abi.dims), len(abi.dims) + len(abi.inputs), lambda s: f"{s.c_type}*", "    "
        )
        lines.extend([
            f"    {abi.inputs[0].c_type}* _cur_in = _in_0;",
            f"    {abi.outputs[0].c_type}* _cur_out = _out_0;",
            *aux_decl_lines,
            "    for (int _s = 0; _s < steps; _s++) {",
            f"        {abi.fn_name}({', '.join(sim_args)});",
            f"        {abi.inputs[0].c_type}* _tmp = _cur_in; _cur_in = _cur_out; _cur_out = _tmp;",
            *aux_swap_lines,
            "    }",
            "    _out_0 = _cur_in;",
            *aux_fini_lines,
        ])
    else:
        lines.extend([
            "    for (int _s = 0; _s < steps; _s++) {",
            f"        {abi.fn_name}({', '.join(call_args)});",
            "    }",
        ])

    lines.extend([
        "    clock_gettime(CLOCK_MONOTONIC, &_t1);",
        "    double total_ms = (_t1.tv_sec - _t0.tv_sec) * 1e3 + (_t1.tv_nsec - _t0.tv_nsec) * 1e-6;",
        f"    size_t total_out = {' + '.join(out_terms) if out_terms else '0u'};",
        f"    {io_c}* raw_out = ({io_c}*)malloc((total_out > 0 ? total_out : 1u) * sizeof({io_c}));",
        f"    {io_c}* _wp = raw_out;",
    ])
    for i, outp in enumerate(abi.outputs):
        if outp.is_buf:
            lines.append(f"    for (size_t _k = 0; _k < _out_{i}_n; _k++) {{")
            lines.extend(emit_write_val(outp.c_type, f"_out_{i}[_k]", "_wp", abi.structs, "        ", io_c=io_c))
            lines.append("    }")
        else:
            lines.extend(emit_write_val(outp.c_type, f"_out_{i}", "_wp", abi.structs, "    ", io_c=io_c))

    lines.extend([
        '    FILE* fo = fopen(out_path, "wb");',
        '    if (!fo) { fprintf(stderr, "cannot open output %s\\n", out_path); return 5; }',
        f"    fwrite(raw_out, sizeof({io_c}), total_out, fo);",
        "    fclose(fo);",
        "    free(raw_out);",
    ])
    if mode == "sim":
        cells_expr = abi.inputs[0].dim_expr or "1"
        lines.extend([
            f"    long long n_cells = (long long)({cells_expr});",
            "    double ms_per_step = total_ms / (double)steps;",
            "    double mlups = ((double)n_cells * (double)steps) / (total_ms * 1e3);",
            '    printf("steps=%d cells=%lld total_ms=%.3f ms_per_step=%.4f MLUPS=%.2f fault=0x%x\\n", steps, n_cells, total_ms, ms_per_step, mlups, _flt);',
            "    if (_flt != 0u) {",
            f'        fprintf(stderr, "FATAL: runtime fault detected in {abi.fn_name} sim_c (fault=0x%x)\\n", _flt);',
            "        return 10;",
            "    }",
        ])
    else:
        lines.append(
            f'    printf("{abi.fn_name} C99: %.4f ms/iter (fault=0x%x)\\n", total_ms / (double)steps, _flt);'
        )
    lines.append("    return 0;")
    lines.append("}")

    bin_name = "sim_c" if mode == "sim" else "bench_c"
    src_path = os.path.join(out_dir, f"{bin_name}_io.c")
    bin_path = os.path.join(out_dir, bin_name)
    with open(src_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    subprocess.run(
        _clang_cmd() + ["-O3", "-ffp-contract=off", "-o", bin_path, src_path, os.path.join(out_dir, "kernel.c"), "-lm"],
        check=True,
    )
    return bin_path


def compile_kernel(
    lam_bin: str,
    corpus_lay: str,
    entry: str,
    out_dir: str,
    dims: str = "",
    build_sim: bool = False,
    io_dtype: str = "f32",
    allow_cli_dims: bool = False,
    build_metal: bool = False,
) -> str:
    """
    Compiles a `.lay` kernel via `lam compile` and builds packed-f32/f64 binary-I/O
    C99 `bench_c` (plus optional `sim_c` when `build_sim=True`).
    """
    if build_metal:
        raise RuntimeError(
            "Python Metal host compilation has been retired; use native Rust `lam_rust_bundle` kernels instead."
        )
    if _try_stage_prebuilt_kernel(
        corpus_lay=corpus_lay,
        entry=entry,
        out_dir=out_dir,
        dims=dims,
        build_sim=build_sim,
        io_dtype=io_dtype,
        allow_cli_dims=allow_cli_dims,
    ):
        return out_dir
    os.makedirs(out_dir, exist_ok=True)
    cmd = [lam_bin, "compile", "-corpus", corpus_lay, "-entry", entry, "-out", out_dir]
    if dims:
        cmd.extend(["-dims", dims])
    subprocess.run(cmd, check=True)

    c_abi = parse_c_abi(out_dir)
    dims_map = _parse_dims_map(dims, c_abi.dims)

    _build_c_bench_or_sim(out_dir, c_abi, dims_map, mode="bench", io_dtype=io_dtype, allow_cli_dims=allow_cli_dims)
    if build_sim:
        _build_c_bench_or_sim(out_dir, c_abi, dims_map, mode="sim", io_dtype=io_dtype, allow_cli_dims=allow_cli_dims)
    return out_dir
