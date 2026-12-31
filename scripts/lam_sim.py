#!/usr/bin/env python3
"""
Laminate v2 simulation & pipeline runner builder for `laminate-physics`.

Bridges Laminate v2's `lam compile -corpus <file.lay> -entry <kernel> -out <dir>`
to the packed float32 binary-I/O simulation drivers used across `scripts/run_*.py`
and `scripts/gen_*.py`:

  - `compile_kernel(...)`   -> `bench_c`, `bench_metal`, and optional `sim_c` / `sim_metal`
  - `compile_pipeline(...)` -> `pipe_c`, `pipe_metal`, and combined `pipeline.metal`
  - `compile_kernel_objects(...)` -> reusable per-kernel C99 & Metal `.o` modules (for 6-DOF FSI)

All multi-step Metal runners (`sim_metal`, `pipe_metal`) batch dispatches into
shared `MTLCommandBuffer`s with cached scratch `MTLBuffer`s and report hardware
`GPUEndTime - GPUStartTime` (`gpu_ms`) alongside wall time (`wall_ms`).
"""
from __future__ import annotations

import bisect
import ctypes
import glob
import hashlib
import json
import math
import os
import re
import shutil
import stat
import subprocess
import sys
from dataclasses import dataclass

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STDLIB_DIR = os.path.join(ROOT, "stdlib")


def _escape_c_string_chunk(text: str) -> str:
    out: list[str] = []
    for ch in text:
        code = ord(ch)
        if ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif 32 <= code <= 126:
            out.append(ch)
        else:
            for b in ch.encode("utf-8"):
                out.append(f"\\{b:03o}")
    return "".join(out)


def emit_embedded_msl_source(metal_path: str, var_prefix: str = "_lam_msl") -> list[str]:
    """
    Embeds a `.metal` shader file into generated Objective-C source as chunked C string
    literals so compiled Metal runners (`bench_metal`, `sim_metal`, `pipe_metal`, `mod_m.o`)
    contain zero absolute build paths and are 100% relocatable across Bazel disk caches
    and git worktrees.
    """
    with open(metal_path, "r", encoding="utf-8") as f:
        text = f.read()
    chunk_size = 2048
    chunks = [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)] or [""]
    lines = [f"static const char* const {var_prefix}_chunks[] = {{"]
    for chunk in chunks:
        lines.append(f'    "{_escape_c_string_chunk(chunk)}",')
    lines.append("};")
    lines.append(f"static NSString* {var_prefix}_source(void) {{")
    lines.append(f"    NSMutableString* s = [NSMutableString stringWithCapacity:{len(text) + 1}u];")
    lines.append(f"    for (size_t i = 0; i < {len(chunks)}u; i++) {{")
    lines.append(f"        [s appendString:[NSString stringWithUTF8String:{var_prefix}_chunks[i]]];")
    lines.append("    }")
    lines.append("    return s;")
    lines.append("}")
    return lines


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


def _canonical_schedule(schedule: str) -> str:
    unique, steps = parse_schedule(schedule)
    return ",".join(f"{unique[uidx]}:{rep}" for uidx, rep in steps)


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
    want_metal: bool,
) -> bool:
    manifests = _load_prebuilt_manifests()
    if not manifests:
        return False
    corpus_rel = _normalize_corpus_rel(corpus_lay)
    req_bins = ["bench_c"]
    if want_metal:
        req_bins.append("bench_metal")
    if build_sim:
        req_bins.append("sim_c")
        if want_metal:
            req_bins.append("sim_metal")
    optional_files = ["kernel.h", "kernel.c", "kernel.metal", "bench_c", "bench_metal", "sim_c", "sim_metal"]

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
            if want_metal and not bool(item.get("has_metal", False)):
                continue
            src_dir = _resolve_prebuilt_dir(manifest_dir, item.get("dir", ""))
            if not all(os.path.isfile(os.path.join(src_dir, b)) for b in req_bins):
                continue
            _stage_prebuilt_files(src_dir, out_dir, optional_files)
            return True
    return False


def _try_stage_prebuilt_pipeline(
    corpus_lay: str,
    schedule: str,
    n_cells: int,
    out_dir: str,
    want_metal: bool,
) -> tuple[str, str] | None:
    manifests = _load_prebuilt_manifests()
    if not manifests:
        return None
    corpus_rel = _normalize_corpus_rel(corpus_lay)
    canon_sched = _canonical_schedule(schedule)
    req_bins = ["pipe_c"] + (["pipe_metal"] if want_metal else [])
    optional_files = ["pipe_c", "pipe_metal", "pipeline.metal"]

    for manifest_dir, data in manifests:
        for item in data.get("pipelines", ()):
            if item.get("corpus") != corpus_rel:
                continue
            if int(item.get("n_cells", -1)) != int(n_cells):
                continue
            if _canonical_schedule(item.get("schedule", "")) != canon_sched:
                continue
            if want_metal and not bool(item.get("has_metal", False)):
                continue
            src_dir = _resolve_prebuilt_dir(manifest_dir, item.get("dir", ""))
            if not all(os.path.isfile(os.path.join(src_dir, b)) for b in req_bins):
                continue
            _stage_prebuilt_files(src_dir, out_dir, optional_files)
            pipe_c_bin = os.path.join(out_dir, "pipe_c")
            pipe_m_bin = os.path.join(out_dir, "pipe_metal") if want_metal else ""
            return pipe_c_bin, pipe_m_bin
    return None


def _clang_cmd() -> list[str]:
    clt = "/Library/Developer/CommandLineTools/usr/bin/clang"
    sdk = "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk"
    if os.path.isfile(clt) and os.path.isdir(sdk):
        return [clt, "-isysroot", sdk]
    return ["clang"]


class Vec3F64(ctypes.Structure):
    _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double), ("z", ctypes.c_double)]


def enc_i32(n: int) -> dict:
    return {"int": int(n)}


def enc_pair(xs: list) -> object:
    acc = xs[-1]
    for x in reversed(xs[:-1]):
        acc = {"pair": [x, acc]}
    return acc


def enc_v3(v) -> dict:
    if isinstance(v, ctypes.Structure):
        return enc_pair([float(v.x), float(v.y), float(v.z)])
    return enc_pair([float(v[0]), float(v[1]), float(v[2])])


def enc_struct(s: ctypes.Structure) -> object:
    """Encode a `ctypes.Structure` into Laminate fixture JSON nested `{"pair": [...]}` format."""
    vals = []
    for name, ftype in s._fields_:
        v = getattr(s, name)
        if isinstance(v, ctypes.Structure):
            vals.append(enc_struct(v))
        elif ftype in (ctypes.c_int32, ctypes.c_int64, ctypes.c_uint32, ctypes.c_int):
            vals.append(enc_i32(int(v)))
        else:
            vals.append(float(v))
    return enc_pair(vals)


def compile_c_so(lam_bin: str, corpus: str, entry: str, work_dir: str) -> ctypes.CDLL:
    """Compile a Laminate kernel's C99 backend into a shared library and load via ctypes."""
    tag = entry.replace(".", "_")
    ed = os.path.join(work_dir, tag)
    os.makedirs(ed, exist_ok=True)
    subprocess.run(
        [lam_bin, "compile", "-corpus", corpus, "-entry", entry, "-out", ed],
        check=True,
        capture_output=True,
        text=True,
    )
    so_ext = ".dylib" if sys.platform == "darwin" else ".so"
    so_path = os.path.join(ed, f"lib{tag}{so_ext}")
    subprocess.run(
        [*_clang_cmd(), "-O3", "-ffp-contract=off", "-shared", "-fPIC", os.path.join(ed, "kernel.c"), "-o", so_path, "-lm"],
        check=True,
    )
    return ctypes.CDLL(so_path)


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
    pso_names: list[str]
    metal_path: str = ""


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
    """Detect explicit persistent auxiliary ping-pong buffers via positional 1-to-1 match (`pi == oi`)
    between extra output `oi >= 1` and extra input `pi >= 1` with matching `(c_type, dim_expr)` and
    an explicit aux/state parameter name (e.g. `kw` for k-omega SST `(k, omega)`).
    """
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


def is_all_float32(c_type: str, structs: dict[str, list[FieldSpec]]) -> bool:
    if c_type == "float":
        return True
    if c_type in _PRIM_TYPES:
        return False
    return all(is_all_float32(f.c_type, structs) for f in structs[c_type])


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
    h_text = open(os.path.join(out_dir, "kernel.h"), encoding="utf-8").read()
    bc_text = open(os.path.join(out_dir, "bench_c.c"), encoding="utf-8").read()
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
        # Output params are named out_<k>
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

    # Extract dim expressions from bench_c.c calloc lines for buffer inputs/outputs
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

    return KernelABI(fn_name=fn_name, dims=dims, inputs=inputs, outputs=outputs, structs=structs, pso_names=[])


def parse_metal_abi(out_dir: str) -> tuple[KernelABI, str]:
    bm_text = open(os.path.join(out_dir, "bench_metal.m"), encoding="utf-8").read()
    main_idx = bm_text.index("\nint main(")
    driver_src = bm_text[:main_idx]
    main_src = bm_text[main_idx:]

    structs = parse_structs(driver_src)
    pm = re.search(r"static\s+void\s+(\w+)_metal_run\s*\(([^)]+)\)\s*\{", driver_src)
    if not pm:
        raise RuntimeError(f"Could not parse _metal_run prototype from {out_dir}/bench_metal.m")
    fn_name = pm.group(1)
    raw_params = [p.strip() for p in pm.group(2).split(",")]

    dims: list[str] = []
    inputs: list[ParamSpec] = []
    outputs: list[ParamSpec] = []

    for rp in raw_params[3:]:  # skip dev, queue, psos
        if rp.endswith("fault_bits"):
            continue
        if rp.startswith("int32_t dim_"):
            dims.append(rp.split()[-1])
            continue
        if rp.startswith("id<MTLBuffer>"):
            nm = rp.split()[-1]
            if nm.startswith("out_"):
                outputs.append(ParamSpec(nm, "", is_buf=True, is_const=False))
            else:
                inputs.append(ParamSpec(nm, "", is_buf=True, is_const=True))
        elif "*" in rp:
            m_ptr = re.match(r"^(\w+)\*\s*(\w+)$", rp)
            if not m_ptr:
                raise RuntimeError(f"Unrecognized Metal pointer param: {rp}")
            outputs.append(ParamSpec(m_ptr.group(2), m_ptr.group(1), is_buf=False, is_const=False))
        else:
            parts = rp.split()
            inputs.append(ParamSpec(parts[-1], parts[-2], is_buf=False, is_const=True))

    # Match C ABI element types to Metal structs (same struct names, float/df64 leaves!)
    c_abi = parse_c_abi(out_dir)
    for m_in, c_in in zip(inputs, c_abi.inputs):
        if m_in.is_buf:
            m_in.c_type = c_in.c_type
            # Map double -> float/df64 via elem_bytes from main_src
    for m_out, c_out in zip(outputs, c_abi.outputs):
        if m_out.is_buf:
            m_out.c_type = c_out.c_type

    for idx, inp in enumerate(inputs):
        if inp.is_buf:
            bm = re.search(rf"_in_{idx}\s*=\s*\[dev newBufferWithLength:\(NSUInteger\)\((.+?)\)\s*\*\s*(\d+)u", main_src)
            if bm:
                inp.dim_expr = bm.group(1)
                inp.elem_bytes = int(bm.group(2))
                if inp.c_type == "double":
                    inp.c_type = "uint64_t" if inp.elem_bytes == 8 else "float"
    for idx, outp in enumerate(outputs):
        if outp.is_buf:
            bm = re.search(rf"_out_{idx}\s*=\s*\[dev newBufferWithLength:\(NSUInteger\)\((.+?)\)\s*\*\s*(\d+)u", main_src)
            if bm:
                outp.dim_expr = bm.group(1)
                outp.elem_bytes = int(bm.group(2))
                if outp.c_type == "double":
                    outp.c_type = "uint64_t" if outp.elem_bytes == 8 else "float"

    pso_names = re.findall(r'newFunctionWithName:@"([^"]+)"', main_src)
    metal_path = os.path.join(out_dir, "kernel.metal")
    return (
        KernelABI(
            fn_name=fn_name,
            dims=dims,
            inputs=inputs,
            outputs=outputs,
            structs=structs,
            pso_names=pso_names,
            metal_path=metal_path,
        ),
        driver_src,
    )


def _patch_metal_driver_for_batching(driver_src: str, fn_name: str) -> str:
    """
    Rewrites `static void <fn>_metal_run(...)` into `static void <fn>_metal_encode(...)`
    taking caller-managed `(cb_ptr, enc_ptr, fault_buf)` and caching intermediate
    scratch `MTLBuffer`s (`static id<MTLBuffer> buf_K`) so multi-step loops execute
    back-to-back on the GPU with zero per-step buffer allocations or CPU flushes.
    """
    run_sig = re.search(rf"static\s+void\s+{re.escape(fn_name)}_metal_run\s*\(([^)]+)\)\s*\{{", driver_src)
    if not run_sig:
        raise RuntimeError(f"Could not find {fn_name}_metal_run in Metal driver")

    prefix = driver_src[: run_sig.start()]
    body = driver_src[run_sig.end() :]
    old_params = run_sig.group(1)
    new_params = (
        "id<MTLDevice> dev, id<MTLCommandQueue> queue, id<MTLCommandBuffer>* _cb_ptr, "
        "id<MTLComputeCommandEncoder>* _enc_ptr, id<MTLBuffer> fault_buf, "
        + ", ".join(p.strip() for p in old_params.split(",")[2:])
    )

    # Remove per-call fault_buf / cb / enc locals
    body = re.sub(
        r"\s*id<MTLBuffer>\s+fault_buf\s*=\s*\[dev newBufferWithLength:sizeof\(uint32_t\)[^\n]+\n\s*\*\(uint32_t\*\)\[fault_buf contents\]\s*=\s*0u;\n",
        "\n",
        body,
        count=1,
    )
    body = re.sub(
        r"\s*id<MTLCommandBuffer>\s+cb\s*=\s*nil;\n\s*id<MTLComputeCommandEncoder>\s+enc\s*=\s*nil;\n",
        "\n",
        body,
        count=1,
    )

    # Cache intermediate scratch buffers `id<MTLBuffer> buf_K = nil;` across steps
    body = re.sub(r"\bid<MTLBuffer>\s+(buf_\d+)\s*=\s*nil;", r"static id<MTLBuffer> \1 = nil;", body)
    body = re.sub(
        r"if\s*\((buf_\d+)\s*==\s*nil\)\s*\{\s*\n(\s*NSUInteger\s+_bytes\s*=\s*[^\n]+)\n(\s*\1\s*=\s*\[dev newBufferWithLength:_bytes[^\n]+)\n(\s*)\}",
        r"{\n\2\n    if (\1 == nil || [\1 length] < _bytes) {\n\3\n    }\n\4}",
        body,
    )

    # Route lam_ensure_gpu / [enc ...] / lam_bind_args(enc, ...) / lam_k_*(enc, ...) through *_cb_ptr / *_enc_ptr
    body = body.replace("lam_ensure_gpu(queue, &cb, &enc);", "lam_ensure_gpu(queue, _cb_ptr, _enc_ptr);")
    body = body.replace("[enc ", "[(*_enc_ptr) ")
    body = body.replace("lam_bind_args(enc,", "lam_bind_args((*_enc_ptr),")
    body = re.sub(r"\b(lam_k_\w+)\(enc,", r"\1((*_enc_ptr),", body)

    # Replace ONLY the final lam_flush_gpu(&cb, &enc) + fault readback at function end
    # (keep any mid-function flushes if a kernel reads back a host reduction!)
    body = re.sub(
        r"\s*lam_flush_gpu\(&cb,\s*&enc\);\s*\n\s*\*fault_bits\s*\|=\s*\*\(const uint32_t\*\)\[fault_buf contents\];\s*\n\}\s*$",
        "\n}\n",
        body,
        count=1,
    )
    # Any remaining mid-function flushes use _cb_ptr / _enc_ptr
    body = body.replace("lam_flush_gpu(&cb, &enc);", "lam_flush_gpu(_cb_ptr, _enc_ptr);")

    # Track hardware GPU time across any mid-kernel flushes (e.g. PCG / adaptive-CFL fold reductions).
    prefix = "static double _lam_internal_gpu_ms = 0.0;\n" + prefix
    _flush_pat = "if (*cb != nil) { [*cb commit]; [*cb waitUntilCompleted]; *cb = nil; }"
    if "lam_flush_gpu(" in prefix:
        if _flush_pat not in prefix:
            raise RuntimeError("lam_flush_gpu body changed; update _patch_metal_driver_for_batching timing hook")
        prefix = prefix.replace(
            _flush_pat,
            "if (*cb != nil) { [*cb commit]; [*cb waitUntilCompleted]; _lam_internal_gpu_ms += ((*cb).GPUEndTime - (*cb).GPUStartTime) * 1e3; *cb = nil; }",
        )

    # Also keep a helper that records GPU time when flushing
    return prefix + f"static void {fn_name}_metal_encode({new_params}) {{" + body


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
        f"static {io_c}* read_all_io(const char* path, size_t expected) {{",
        '    FILE* f = fopen(path, "rb");',
        '    if (!f) { fprintf(stderr, "cannot open input %s\\n", path); exit(2); }',
        f"    {io_c}* buf = ({io_c}*)malloc(expected * sizeof({io_c}));",
        "    if (!buf) { fprintf(stderr, \"oom\\n\"); exit(3); }",
        f"    size_t got = fread(buf, sizeof({io_c}), expected, f);",
        "    fclose(f);",
        "    if (got != expected) {",
        '        fprintf(stderr, "short read on %s: got %zu vals, expected %zu\\n", path, got, expected);',
        "        exit(4);",
        "    }",
        "    return buf;",
        "}",
        "",
        "int main(int argc, char** argv) {",
        '    if (argc < 3) { fprintf(stderr, "Usage: %s <in.bin> <out.bin> [iters_or_steps] [DIM=VAL ...]\\n", argv[0]); return 1; }',
        "    const char* in_path = argv[1];",
        "    const char* out_path = argv[2];",
        "    int steps = argc > 3 ? atoi(argv[3]) : 1;",
        "    if (steps <= 0) steps = 1;",
    ]
    lines.extend(_emit_dim_decls(abi, dims_map, allow_cli_override=allow_cli_dims))

    # Compute total expected input values
    in_terms = []
    for inp in abi.inputs:
        nl = count_leaves(inp.c_type, abi.structs)
        if inp.is_buf:
            in_terms.append(f"((size_t)({inp.dim_expr}) * {nl}u)")
        else:
            in_terms.append(f"{nl}u")
    lines.append(f"    size_t total_in = {' + '.join(in_terms) if in_terms else '0u'};")
    lines.append(f"    {io_c}* raw_in = total_in > 0 ? read_all_io(in_path, total_in) : NULL;")
    lines.append(f"    const {io_c}* _rp = raw_in;")

    # Allocate & unpack inputs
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

    # Allocate outputs
    out_terms = []
    for i, outp in enumerate(abi.outputs):
        nl = count_leaves(outp.c_type, abi.structs)
        if outp.is_buf:
            out_terms.append(f"((size_t)({outp.dim_expr}) * {nl}u)")
            lines.append(f"    size_t _out_{i}_n = (size_t)({outp.dim_expr});")
            lines.append(f"    {outp.c_type}* _out_{i} = ({outp.c_type}*)calloc(_out_{i}_n > 0 ? _out_{i}_n : 1u, sizeof({outp.c_type}));")
            call_args.append(f"_out_{i}")
        else:
            out_terms.append(f"{nl}u")
            lines.append(f"    {outp.c_type} _out_{i}; memset(&_out_{i}, 0, sizeof(_out_{i}));")
            call_args.append(f"&_out_{i}")
    call_args.append("&_flt")
    lines.append("    uint32_t _flt = 0u;")
    lines.append("    struct timespec _t0, _t1;")
    lines.append("    clock_gettime(CLOCK_MONOTONIC, &_t0);")

    if mode == "sim":
        # Ping-pong _in_0/_out_0 and any persistent auxiliary state buffers
        sim_aux_pairs = _detect_aux_pairs(abi)
        sim_args = list(call_args)
        sim_args[len(abi.dims)] = "_cur_in"
        sim_args[len(abi.dims) + len(abi.inputs)] = "_cur_out"
        aux_decl_lines: list[str] = []
        aux_swap_lines: list[str] = []
        aux_fini_lines: list[str] = []
        for pid, (pi, oi, spec) in enumerate(sim_aux_pairs):
            sim_args[len(abi.dims) + pi] = f"_cur_aux_in_{pid}"
            sim_args[len(abi.dims) + len(abi.inputs) + oi] = f"_cur_aux_out_{pid}"
            aux_decl_lines.append(f"    {spec.c_type}* _cur_aux_in_{pid} = _in_{pi};")
            aux_decl_lines.append(f"    {spec.c_type}* _cur_aux_out_{pid} = _out_{oi};")
            aux_swap_lines.append(
                f"        {spec.c_type}* _atmp_{pid} = _cur_aux_in_{pid}; _cur_aux_in_{pid} = _cur_aux_out_{pid}; _cur_aux_out_{pid} = _atmp_{pid};"
            )
            aux_fini_lines.append(f"    _out_{oi} = _cur_aux_in_{pid};")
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


def _build_metal_bench_or_sim(
    out_dir: str,
    abi: KernelABI,
    driver_src: str,
    dims_map: dict[str, int],
    mode: str,
    io_dtype: str = "f32",
    allow_cli_dims: bool = False,
) -> str:
    """Builds `bench_metal` (mode='bench') or `sim_metal` (mode='sim') with `<in.bin> <out.bin> [steps] [K=V ...]` CLI."""
    io_c = "double" if io_dtype == "f64" else "float"
    patched = _patch_metal_driver_for_batching(driver_src, abi.fn_name)
    lines = [
        patched,
        *emit_embedded_msl_source(abi.metal_path, var_prefix="_lam_msl"),
        "static double lam_flush_timed(id<MTLCommandBuffer>* cb, id<MTLComputeCommandEncoder>* enc) {",
        "    if (*enc != nil) { [*enc endEncoding]; *enc = nil; }",
        "    double gpu_ms = 0.0;",
        "    if (*cb != nil) {",
        "        [*cb commit];",
        "        [*cb waitUntilCompleted];",
        "        gpu_ms = ((*cb).GPUEndTime - (*cb).GPUStartTime) * 1e3;",
        "        *cb = nil;",
        "    }",
        "    return gpu_ms;",
        "}",
        "",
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
        "",
        "int main(int argc, char** argv) {",
        "    @autoreleasepool {",
        '        if (argc < 3) { fprintf(stderr, "Usage: %s <in.bin> <out.bin> [iters_or_steps] [DIM=VAL ...]\\n", argv[0]); return 1; }',
        "        const char* in_path = argv[1];",
        "        const char* out_path = argv[2];",
        "        int steps = argc > 3 ? atoi(argv[3]) : 1;",
        "        if (steps <= 0) steps = 1;",
        "        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();",
        "        if (!dev) return 3;",
        "        NSError* err = nil;",
        "        NSString* mslSrc = _lam_msl_source();",
        "        if (!mslSrc) return 4;",
        "        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];",
        "#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000",
        "        if (@available(macOS 15.0, *)) {",
        "            opts.mathMode = MTLMathModeSafe;",
        "            opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;",
        "        } else {",
        "            #pragma clang diagnostic push",
        '            #pragma clang diagnostic ignored "-Wdeprecated-declarations"',
        "            opts.fastMathEnabled = NO;",
        "            #pragma clang diagnostic pop",
        "        }",
        "#else",
        "        opts.fastMathEnabled = NO;",
        "#endif",
        "        id<MTLLibrary> lib = [dev newLibraryWithSource:mslSrc options:opts error:&err];",
        '        if (!lib) { fprintf(stderr, "Metal lib error: %s\\n", [[err localizedDescription] UTF8String]); return 5; }',
    ]

    n_psos = max(1, len(abi.pso_names))
    lines.append(f"        id<MTLComputePipelineState> psos[{n_psos}];")
    if not abi.pso_names:
        lines.append("        psos[0] = nil;")
    else:
        for i, sn in enumerate(abi.pso_names):
            lines.append(
                f'        psos[{i}] = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"{sn}"] error:&err];'
            )
            lines.append(f"        if (!psos[{i}]) return 6;")
    lines.append("        id<MTLCommandQueue> queue = [dev newCommandQueue];")
    lines.append("        id<MTLBuffer> fault_buf = [dev newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];")
    lines.append("        *(uint32_t*)[fault_buf contents] = 0u;")

    for d_line in _emit_dim_decls(abi, dims_map, allow_cli_override=allow_cli_dims):
        lines.append("    " + d_line)

    in_terms = []
    for inp in abi.inputs:
        nl = count_leaves(inp.c_type, abi.structs)
        if inp.is_buf:
            in_terms.append(f"((size_t)({inp.dim_expr}) * {nl}u)")
        else:
            in_terms.append(f"{nl}u")
    lines.append(f"        size_t total_in = {' + '.join(in_terms) if in_terms else '0u'};")
    lines.append(f"        {io_c}* raw_in = total_in > 0 ? read_all_io(in_path, total_in) : NULL;")
    lines.append(f"        const {io_c}* _rp = raw_in;")

    call_args = ["dev", "queue", "&cb", "&enc", "fault_buf", "psos"] + list(abi.dims)
    for i, inp in enumerate(abi.inputs):
        if inp.is_buf:
            nl = count_leaves(inp.c_type, abi.structs)
            lines.append(f"        size_t _in_{i}_n = (size_t)({inp.dim_expr});")
            lines.append(
                f"        id<MTLBuffer> _in_{i} = [dev newBufferWithLength:(_in_{i}_n > 0 ? _in_{i}_n : 1u) * {inp.elem_bytes}u options:MTLResourceStorageModeShared];"
            )
            if io_dtype == "f32" and is_all_float32(inp.c_type, abi.structs) and inp.elem_bytes == nl * 4:
                lines.append(f"        memcpy([_in_{i} contents], _rp, _in_{i}_n * {inp.elem_bytes}u);")
                lines.append(f"        _rp += _in_{i}_n * {nl}u;")
            else:
                lines.append(f"        {inp.c_type}* _in_{i}_p = ({inp.c_type}*)[_in_{i} contents];")
                lines.append(f"        for (size_t _k = 0; _k < _in_{i}_n; _k++) {{")
                lines.extend(emit_read_val(inp.c_type, f"_in_{i}_p[_k]", "_rp", abi.structs, "            ", io_c=io_c))
                lines.append("        }")
            call_args.append(f"_in_{i}")
        else:
            lines.append(f"        {inp.c_type} _in_{i}; memset(&_in_{i}, 0, sizeof(_in_{i}));")
            lines.extend(emit_read_val(inp.c_type, f"_in_{i}", "_rp", abi.structs, "        ", io_c=io_c))
            call_args.append(f"_in_{i}")
    lines.append("        free(raw_in);")

    out_terms = []
    for i, outp in enumerate(abi.outputs):
        nl = count_leaves(outp.c_type, abi.structs)
        if outp.is_buf:
            out_terms.append(f"((size_t)({outp.dim_expr}) * {nl}u)")
            lines.append(f"        size_t _out_{i}_n = (size_t)({outp.dim_expr});")
            lines.append(
                f"        id<MTLBuffer> _out_{i} = [dev newBufferWithLength:(_out_{i}_n > 0 ? _out_{i}_n : 1u) * {outp.elem_bytes}u options:MTLResourceStorageModeShared];"
            )
            call_args.append(f"_out_{i}")
        else:
            out_terms.append(f"{nl}u")
            lines.append(f"        {outp.c_type} _out_{i}; memset(&_out_{i}, 0, sizeof(_out_{i}));")
            call_args.append(f"&_out_{i}")
    call_args.append("&_flt")

    lines.extend([
        "        uint32_t _flt = 0u;",
        "        id<MTLCommandBuffer> cb = nil;",
        "        id<MTLComputeCommandEncoder> enc = nil;",
        "        double gpu_ms = 0.0;",
        "        double t0 = CACurrentMediaTime();",
    ])

    if mode == "sim":
        sim_aux_pairs = _detect_aux_pairs(abi)
        sim_args = list(call_args)
        in0_pos = 6 + len(abi.dims)
        out0_pos = 6 + len(abi.dims) + len(abi.inputs)
        sim_args[in0_pos] = "_cur_in"
        sim_args[out0_pos] = "_cur_out"
        m_aux_decl: list[str] = []
        m_aux_swap: list[str] = []
        m_aux_fini: list[str] = []
        for pid, (pi, oi, _spec) in enumerate(sim_aux_pairs):
            sim_args[in0_pos + pi] = f"_cur_aux_in_{pid}"
            sim_args[out0_pos + oi] = f"_cur_aux_out_{pid}"
            m_aux_decl.append(f"        id<MTLBuffer> _cur_aux_in_{pid} = _in_{pi};")
            m_aux_decl.append(f"        id<MTLBuffer> _cur_aux_out_{pid} = _out_{oi};")
            m_aux_swap.append(
                f"            id<MTLBuffer> _atmp_{pid} = _cur_aux_in_{pid}; _cur_aux_in_{pid} = _cur_aux_out_{pid}; _cur_aux_out_{pid} = _atmp_{pid};"
            )
            m_aux_fini.append(f"        _out_{oi} = _cur_aux_in_{pid};")
        lines.extend([
            "        id<MTLBuffer> _cur_in = _in_0;",
            "        id<MTLBuffer> _cur_out = _out_0;",
            *m_aux_decl,
            "        _lam_internal_gpu_ms = 0.0;",
            "        for (int _s = 0; _s < steps; _s++) {",
            f"            {abi.fn_name}_metal_encode({', '.join(sim_args)});",
            "            id<MTLBuffer> _tmp = _cur_in; _cur_in = _cur_out; _cur_out = _tmp;",
            *m_aux_swap,
            "            if (((_s + 1) % 64) == 0) { gpu_ms += lam_flush_timed(&cb, &enc); }",
            "        }",
            "        gpu_ms += lam_flush_timed(&cb, &enc) + _lam_internal_gpu_ms; _lam_internal_gpu_ms = 0.0;",
            "        _out_0 = _cur_in;",
            *m_aux_fini,
        ])
    else:
        lines.extend([
            "        _lam_internal_gpu_ms = 0.0;",
            "        for (int _s = 0; _s < steps; _s++) {",
            f"            {abi.fn_name}_metal_encode({', '.join(call_args)});",
            "            gpu_ms += lam_flush_timed(&cb, &enc);",
            "        }",
            "        gpu_ms += _lam_internal_gpu_ms; _lam_internal_gpu_ms = 0.0;",
        ])

    lines.extend([
        "        double wall_ms = (CACurrentMediaTime() - t0) * 1e3;",
        "        _flt |= *(const uint32_t*)[fault_buf contents];",
        f"        size_t total_out = {' + '.join(out_terms) if out_terms else '0u'};",
        f"        {io_c}* raw_out = ({io_c}*)malloc((total_out > 0 ? total_out : 1u) * sizeof({io_c}));",
        f"        {io_c}* _wp = raw_out;",
    ])
    for i, outp in enumerate(abi.outputs):
        nl = count_leaves(outp.c_type, abi.structs)
        if outp.is_buf:
            if io_dtype == "f32" and is_all_float32(outp.c_type, abi.structs) and outp.elem_bytes == nl * 4:
                lines.append(f"        memcpy(_wp, [_out_{i} contents], _out_{i}_n * {outp.elem_bytes}u);")
                lines.append(f"        _wp += _out_{i}_n * {nl}u;")
            else:
                lines.append(f"        const {outp.c_type}* _out_{i}_p = (const {outp.c_type}*)[_out_{i} contents];")
                lines.append(f"        for (size_t _k = 0; _k < _out_{i}_n; _k++) {{")
                lines.extend(emit_write_val(outp.c_type, f"_out_{i}_p[_k]", "_wp", abi.structs, "            ", io_c=io_c))
                lines.append("        }")
        else:
            lines.extend(emit_write_val(outp.c_type, f"_out_{i}", "_wp", abi.structs, "        ", io_c=io_c))

    lines.extend([
        '        FILE* fo = fopen(out_path, "wb");',
        '        if (!fo) { fprintf(stderr, "cannot open output %s\\n", out_path); return 5; }',
        f"        fwrite(raw_out, sizeof({io_c}), total_out, fo);",
        "        fclose(fo);",
        "        free(raw_out);",
    ])
    if mode == "sim":
        cells_expr = abi.inputs[0].dim_expr or "1"
        lines.extend([
            f"        long long n_cells = (long long)({cells_expr});",
            "        double ms_per_step = gpu_ms / (double)steps;",
            "        double mlups = ((double)n_cells * (double)steps) / (gpu_ms * 1e3);",
            '        printf("steps=%d cells=%lld gpu_ms=%.3f wall_ms=%.3f ms_per_step=%.4f MLUPS=%.2f fault=0x%x\\n", steps, n_cells, gpu_ms, wall_ms, ms_per_step, mlups, _flt);',
            "        if (_flt != 0u) {",
            f'            fprintf(stderr, "FATAL: runtime fault detected in {abi.fn_name} sim_metal (fault=0x%x)\\n", _flt);',
            "            return 10;",
            "        }",
        ])
    else:
        lines.append(
            f'        printf("{abi.fn_name} Metal: %.4f ms/iter (gpu=%.4f ms, fault=0x%x)\\n", wall_ms / (double)steps, gpu_ms / (double)steps, _flt);'
        )
    lines.extend([
        "        return 0;",
        "    }",
        "}",
    ])

    bin_name = "sim_metal" if mode == "sim" else "bench_metal"
    src_path = os.path.join(out_dir, f"{bin_name}_io.m")
    bin_path = os.path.join(out_dir, bin_name)
    with open(src_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    subprocess.run(
        _clang_cmd()
        + [
            "-O3",
            "-ffp-contract=off",
            "-fobjc-arc",
            "-framework",
            "Foundation",
            "-framework",
            "Metal",
            "-framework",
            "QuartzCore",
            "-o",
            bin_path,
            src_path,
            "-lm",
        ],
        check=True,
    )
    return bin_path


def _resolve_build_metal(build_metal: bool | None) -> bool:
    want = (sys.platform == "darwin") if build_metal is None else bool(build_metal)
    if want and sys.platform != "darwin":
        raise RuntimeError(
            "Metal host compilation (-fobjc-arc / Metal.framework) is only supported on macOS (darwin); "
            "pass build_metal=False on non-macOS platforms."
        )
    return want


def compile_kernel(
    lam_bin: str,
    corpus_lay: str,
    entry: str,
    out_dir: str,
    dims: str = "",
    build_sim: bool = False,
    io_dtype: str = "f32",
    allow_cli_dims: bool = False,
    build_metal: bool | None = None,
) -> str:
    """
    Compiles a `.lay` kernel via `lam compile` and builds packed-f32 (or f64) binary-I/O
    `bench_c`, and on macOS `bench_metal` (plus `sim_c` / `sim_metal` when `build_sim=True`).
    When `build_metal` is `None`, Metal host compilation defaults to `sys.platform == "darwin"`.
    """
    want_metal = _resolve_build_metal(build_metal)
    if _try_stage_prebuilt_kernel(
        corpus_lay=corpus_lay,
        entry=entry,
        out_dir=out_dir,
        dims=dims,
        build_sim=build_sim,
        io_dtype=io_dtype,
        allow_cli_dims=allow_cli_dims,
        want_metal=want_metal,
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
    if want_metal:
        m_abi, m_driver = parse_metal_abi(out_dir)
        _build_metal_bench_or_sim(out_dir, m_abi, m_driver, dims_map, mode="bench", io_dtype=io_dtype, allow_cli_dims=allow_cli_dims)
    if build_sim:
        _build_c_bench_or_sim(out_dir, c_abi, dims_map, mode="sim", io_dtype=io_dtype, allow_cli_dims=allow_cli_dims)
        if want_metal:
            m_abi, m_driver = parse_metal_abi(out_dir)
            _build_metal_bench_or_sim(out_dir, m_abi, m_driver, dims_map, mode="sim", io_dtype=io_dtype, allow_cli_dims=allow_cli_dims)
    return out_dir


def parse_schedule(schedule: str) -> tuple[list[str], list[tuple[int, int]]]:
    """Parses `'k1:1,k2:12,k3:1'` -> (unique_names, [(uidx, reps), ...])."""
    unique: list[str] = []
    idx_of: dict[str, int] = {}
    steps: list[tuple[int, int]] = []
    for tok in schedule.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if ":" in tok:
            nm, rep_s = tok.split(":", 1)
            rep = int(rep_s.strip())
        else:
            nm, rep = tok, 1
        nm = nm.strip()
        if nm not in idx_of:
            idx_of[nm] = len(unique)
            unique.append(nm)
        steps.append((idx_of[nm], rep))
    return unique, steps


def compile_kernel_modules(
    lam_bin: str,
    corpus_lay: str,
    entries: list[str],
    n_cells: int,
    out_dir: str,
    build_metal: bool | None = None,
) -> dict:
    """
    Compiles each `.lay` kernel in `entries` into isolated C99 (`.o`) and optional Metal (`.o`)
    modules exposing uniform C entrypoints:
      - C99:   `void lam_mod_c_<idx>(int32_t dim_N, const float* state_in, const float* tail_in, float* state_out, uint32_t* fault_out)`
      - Metal: `void lam_mod_m_init_<idx>(id<MTLDevice> dev)`
               `void lam_mod_m_encode_<idx>(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLCommandBuffer>* cb, id<MTLComputeCommandEncoder>* enc, id<MTLBuffer> flt, int32_t dim_N, id<MTLBuffer> state_in, const float* tail_in, id<MTLBuffer> state_out, uint32_t* fault_out)`
               `void lam_mod_m_reduce_<idx>(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLBuffer> flt, int32_t dim_N, id<MTLBuffer> state_in, const float* tail_in, float* out_f32, uint32_t* fault_out)`
    Assumes each kernel takes `(Buf[StateCell, N], scalar_tail...) -> Buf[StateCell, N]` or scalar reduction output.
    When `build_metal` is `None`, Metal object compilation defaults to `sys.platform == "darwin"`.
    """
    want_metal = _resolve_build_metal(build_metal)
    os.makedirs(out_dir, exist_ok=True)
    c_objs: list[str] = []
    m_objs: list[str] = []
    msl_parts: list[str] = []
    state_floats_per_cell = None
    tail_floats = None
    metas = []

    for idx, entry in enumerate(entries):
        kdir = os.path.join(out_dir, f"k_{idx}_{entry}")
        os.makedirs(kdir, exist_ok=True)
        subprocess.run(
            [lam_bin, "compile", "-corpus", corpus_lay, "-entry", entry, "-out", kdir],
            check=True,
        )
        c_abi = parse_c_abi(kdir)
        m_abi = None
        m_driver = None
        if want_metal:
            m_abi, m_driver = parse_metal_abi(kdir)
            msl_parts.append(f"// === Kernel: {entry} ===\n" + open(os.path.join(kdir, "kernel.metal"), encoding="utf-8").read())

        st_leaves = count_leaves(c_abi.inputs[0].c_type, c_abi.structs)
        tl_leaves = sum(count_leaves(p.c_type, c_abi.structs) for p in c_abi.inputs[1:] if not p.is_buf)
        out_is_buf = c_abi.outputs[0].is_buf
        out_leaves = count_leaves(c_abi.outputs[0].c_type, c_abi.structs)
        if state_floats_per_cell is None:
            state_floats_per_cell = st_leaves
            tail_floats = tl_leaves
        else:
            tail_floats = max(tail_floats, tl_leaves)

        extra_dims = list(c_abi.dims[1:])

        # Detect persistent auxiliary ping-pong buffers via explicit positional + semantic pairing
        # (e.g. `kw: Buf[Complex[F32], N]` for k-omega SST `(k, omega)` carried across timesteps).
        aux_pairs = _detect_aux_pairs(c_abi)
        aux_in_to_pair = {pi: pid for pid, (pi, _oi, _spec) in enumerate(aux_pairs)}
        aux_out_to_pair = {oi: pid for pid, (_pi, oi, _spec) in enumerate(aux_pairs)}

        # 1. C99 module object (isolated translation unit, zero typedef collisions!)
        c_mod = [
            "#include <math.h>",
            "#include <stdbool.h>",
            "#include <stdint.h>",
            "#include <stdio.h>",
            "#include <stdlib.h>",
            "#include <string.h>",
            '#include "kernel.h"',
            "",
        ]
        for pair_id, (_pi, _oi, spec) in enumerate(aux_pairs):
            c_mod.extend([
                f"static {spec.c_type}* _aux_a_{pair_id} = NULL;",
                f"static {spec.c_type}* _aux_b_{pair_id} = NULL;",
                f"static int32_t _aux_cap_{pair_id} = 0;",
                f"static int32_t _aux_last_n_{pair_id} = 0;",
                f"static int _aux_flip_{pair_id} = 0;",
            ])
        c_mod.append(f"void lam_mod_c_reset_{idx}(void) {{")
        for pair_id, (_pi, _oi, spec) in enumerate(aux_pairs):
            c_mod.extend([
                f"    if (_aux_a_{pair_id} && _aux_cap_{pair_id} > 0) memset(_aux_a_{pair_id}, 0, (size_t)_aux_cap_{pair_id} * sizeof({spec.c_type}));",
                f"    if (_aux_b_{pair_id} && _aux_cap_{pair_id} > 0) memset(_aux_b_{pair_id}, 0, (size_t)_aux_cap_{pair_id} * sizeof({spec.c_type}));",
                f"    _aux_last_n_{pair_id} = 0;",
                f"    _aux_flip_{pair_id} = 0;",
            ])
        c_mod.append("}")
        c_mod.append(f"int lam_mod_c_load_aux_{idx}(int32_t dim_N, const float* tail_in, FILE* fp) {{")
        if not aux_pairs:
            c_mod.append("    (void)dim_N; (void)tail_in; (void)fp; return 0;")
        else:
            if extra_dims:
                c_mod.extend([
                    "    int32_t _mg_x = (int32_t)lroundf(tail_in[0]);",
                    "    int32_t _mg_y = (int32_t)lroundf(tail_in[1]);",
                    "    int32_t _mg_z = (int32_t)lroundf(tail_in[2]);",
                ])
                for dn in extra_dims:
                    c_mod.extend([
                        "    _mg_x = (_mg_x + 1) / 2; _mg_y = (_mg_y + 1) / 2; _mg_z = (_mg_z + 1) / 2;",
                        f"    int32_t {dn} = (_mg_x > 0 && _mg_y > 0 && _mg_z > 0) ? (_mg_x * _mg_y * _mg_z) : 1;",
                    ])
            else:
                c_mod.append("    (void)tail_in;")
            for pair_id, (_pi, _oi, spec) in enumerate(aux_pairs):
                d_expr = spec.dim_expr or "dim_N"
                c_mod.extend([
                    f"    int32_t _an_{pair_id} = ({d_expr}) > 0 ? ({d_expr}) : 1;",
                    f"    if (_aux_cap_{pair_id} < _an_{pair_id}) {{ free(_aux_a_{pair_id}); free(_aux_b_{pair_id}); _aux_a_{pair_id} = ({spec.c_type}*)calloc((size_t)_an_{pair_id}, sizeof({spec.c_type})); _aux_b_{pair_id} = ({spec.c_type}*)calloc((size_t)_an_{pair_id}, sizeof({spec.c_type})); if (!_aux_a_{pair_id} || !_aux_b_{pair_id}) {{ fprintf(stderr, \"FATAL: OOM allocating C99 aux buffer\\n\"); return 12; }} _aux_cap_{pair_id} = _an_{pair_id}; }}",
                    f"    if (fread(_aux_a_{pair_id}, sizeof({spec.c_type}), (size_t)_an_{pair_id}, fp) != (size_t)_an_{pair_id}) return 1;",
                    f"    memset(_aux_b_{pair_id}, 0, (size_t)_an_{pair_id} * sizeof({spec.c_type}));",
                    f"    _aux_last_n_{pair_id} = _an_{pair_id};",
                    f"    _aux_flip_{pair_id} = 0;",
                ])
            c_mod.append("    return 0;")
        c_mod.append("}")
        c_mod.append(f"int lam_mod_c_save_aux_{idx}(int32_t dim_N, const float* tail_in, FILE* fp) {{")
        if not aux_pairs:
            c_mod.append("    (void)dim_N; (void)tail_in; (void)fp; return 0;")
        else:
            if extra_dims:
                c_mod.extend([
                    "    int32_t _mg_x = (int32_t)lroundf(tail_in[0]);",
                    "    int32_t _mg_y = (int32_t)lroundf(tail_in[1]);",
                    "    int32_t _mg_z = (int32_t)lroundf(tail_in[2]);",
                ])
                for dn in extra_dims:
                    c_mod.extend([
                        "    _mg_x = (_mg_x + 1) / 2; _mg_y = (_mg_y + 1) / 2; _mg_z = (_mg_z + 1) / 2;",
                        f"    int32_t {dn} = (_mg_x > 0 && _mg_y > 0 && _mg_z > 0) ? (_mg_x * _mg_y * _mg_z) : 1;",
                    ])
            else:
                c_mod.append("    (void)tail_in;")
            for pair_id, (_pi, _oi, spec) in enumerate(aux_pairs):
                d_expr = spec.dim_expr or "dim_N"
                c_mod.extend([
                    f"    int32_t _an_{pair_id} = ({d_expr}) > 0 ? ({d_expr}) : 1;",
                    f"    const {spec.c_type}* _src_{pair_id} = _aux_flip_{pair_id} ? _aux_b_{pair_id} : _aux_a_{pair_id};",
                    f"    if (!_src_{pair_id} || _aux_last_n_{pair_id} != _an_{pair_id}) return 2;",
                    f"    if (fwrite(_src_{pair_id}, sizeof({spec.c_type}), (size_t)_an_{pair_id}, fp) != (size_t)_an_{pair_id}) return 1;",
                ])
            c_mod.append("    return 0;")
        c_mod.append("}")
        c_mod.extend([
            f"void lam_mod_c_{idx}(int32_t dim_N, const float* state_in, const float* tail_in, float* out_f32, uint32_t* fault_out) {{",
            f"    static {c_abi.inputs[0].c_type}* _in_buf = NULL;",
            "    static int32_t _in_cap = 0;",
            f"    if (_in_cap < dim_N) {{ free(_in_buf); _in_buf = ({c_abi.inputs[0].c_type}*)malloc((size_t)dim_N * sizeof({c_abi.inputs[0].c_type})); if (!_in_buf) {{ fprintf(stderr, \"FATAL: OOM allocating C99 input buffer\\n\"); exit(12); }} _in_cap = dim_N; }}",
            "    const float* _rp = state_in;",
            "    for (int32_t _k = 0; _k < dim_N; _k++) {",
        ])
        c_mod.extend(emit_read_val(c_abi.inputs[0].c_type, "_in_buf[_k]", "_rp", c_abi.structs, "        "))
        c_mod.append("    }")
        if extra_dims:
            c_mod.extend([
                "    int32_t _mg_x = (int32_t)lroundf(tail_in[0]);",
                "    int32_t _mg_y = (int32_t)lroundf(tail_in[1]);",
                "    int32_t _mg_z = (int32_t)lroundf(tail_in[2]);",
            ])
            for dn in extra_dims:
                c_mod.extend([
                    "    _mg_x = (_mg_x + 1) / 2; _mg_y = (_mg_y + 1) / 2; _mg_z = (_mg_z + 1) / 2;",
                    f"    int32_t {dn} = (_mg_x > 0 && _mg_y > 0 && _mg_z > 0) ? (_mg_x * _mg_y * _mg_z) : 1;",
                ])
        for pair_id, (_pi, _oi, spec) in enumerate(aux_pairs):
            d_expr = spec.dim_expr or "dim_N"
            c_mod.extend([
                f"    int32_t _an_{pair_id} = ({d_expr}) > 0 ? ({d_expr}) : 1;",
                f"    if (_aux_cap_{pair_id} < _an_{pair_id}) {{ free(_aux_a_{pair_id}); free(_aux_b_{pair_id}); _aux_a_{pair_id} = ({spec.c_type}*)calloc((size_t)_an_{pair_id}, sizeof({spec.c_type})); _aux_b_{pair_id} = ({spec.c_type}*)calloc((size_t)_an_{pair_id}, sizeof({spec.c_type})); if (!_aux_a_{pair_id} || !_aux_b_{pair_id}) {{ fprintf(stderr, \"FATAL: OOM allocating C99 aux buffer\\n\"); exit(12); }} _aux_cap_{pair_id} = _an_{pair_id}; _aux_last_n_{pair_id} = _an_{pair_id}; _aux_flip_{pair_id} = 0; }}",
                f"    else if (_aux_last_n_{pair_id} != _an_{pair_id}) {{ memset(_aux_a_{pair_id}, 0, (size_t)_an_{pair_id} * sizeof({spec.c_type})); memset(_aux_b_{pair_id}, 0, (size_t)_an_{pair_id} * sizeof({spec.c_type})); _aux_last_n_{pair_id} = _an_{pair_id}; _aux_flip_{pair_id} = 0; }}",
                f"    {spec.c_type}* _aux_in_{pair_id} = _aux_flip_{pair_id} ? _aux_b_{pair_id} : _aux_a_{pair_id};",
                f"    {spec.c_type}* _aux_out_{pair_id} = _aux_flip_{pair_id} ? _aux_a_{pair_id} : _aux_b_{pair_id};",
            ])
        c_mod.append("    const float* _tp = tail_in;")
        call_args = list(c_abi.dims) + ["_in_buf"]
        for pi, inp in enumerate(c_abi.inputs[1:], start=1):
            if pi in aux_in_to_pair:
                call_args.append(f"_aux_in_{aux_in_to_pair[pi]}")
            elif inp.is_buf:
                d_expr = inp.dim_expr or "1"
                c_mod.extend([
                    f"    static {inp.c_type}* _wit_{pi} = NULL;",
                    f"    static int32_t _wit_cap_{pi} = 0;",
                    f"    int32_t _wn_{pi} = ({d_expr}) > 0 ? ({d_expr}) : 1;",
                    f"    if (_wit_cap_{pi} < _wn_{pi}) {{ free(_wit_{pi}); _wit_{pi} = ({inp.c_type}*)calloc((size_t)_wn_{pi}, sizeof({inp.c_type})); _wit_cap_{pi} = _wn_{pi}; }}",
                ])
                call_args.append(f"_wit_{pi}")
            else:
                c_mod.append(f"    {inp.c_type} _in_{pi}; memset(&_in_{pi}, 0, sizeof(_in_{pi}));")
                c_mod.extend(emit_read_val(inp.c_type, f"_in_{pi}", "_tp", c_abi.structs, "    "))
                call_args.append(f"_in_{pi}")

        extra_out_args_c: list[str] = []
        for oi, outp in enumerate(c_abi.outputs[1:], start=1):
            if oi in aux_out_to_pair:
                extra_out_args_c.append(f"_aux_out_{aux_out_to_pair[oi]}")
            elif outp.is_buf:
                d_expr = outp.dim_expr or "dim_N"
                c_mod.extend([
                    f"    static {outp.c_type}* _xout_{oi} = NULL;",
                    f"    static int32_t _xout_cap_{oi} = 0;",
                    f"    int32_t _xon_{oi} = ({d_expr}) > 0 ? ({d_expr}) : 1;",
                    f"    if (_xout_cap_{oi} < _xon_{oi}) {{ free(_xout_{oi}); _xout_{oi} = ({outp.c_type}*)calloc((size_t)_xon_{oi}, sizeof({outp.c_type})); _xout_cap_{oi} = _xon_{oi}; }}",
                ])
                extra_out_args_c.append(f"_xout_{oi}")
            else:
                c_mod.append(f"    {outp.c_type} _xout_s_{oi}; memset(&_xout_s_{oi}, 0, sizeof(_xout_s_{oi}));")
                extra_out_args_c.append(f"&_xout_s_{oi}")

        if out_is_buf:
            out_call_c = ", ".join(["_out_buf"] + extra_out_args_c)
            c_mod.extend([
                f"    static {c_abi.outputs[0].c_type}* _out_buf = NULL;",
                "    static int32_t _out_cap = 0;",
                f"    if (_out_cap < dim_N) {{ free(_out_buf); _out_buf = ({c_abi.outputs[0].c_type}*)malloc((size_t)dim_N * sizeof({c_abi.outputs[0].c_type})); _out_cap = dim_N; }}",
                "    uint32_t _flt = 0u;",
                f"    {c_abi.fn_name}({', '.join(call_args)}, {out_call_c}, &_flt);",
                *[f"    _aux_flip_{pair_id} ^= 1;" for pair_id in range(len(aux_pairs))],
                "    if (fault_out) *fault_out |= _flt;",
                "    float* _wp = out_f32;",
                "    for (int32_t _k = 0; _k < dim_N; _k++) {",
            ])
            c_mod.extend(emit_write_val(c_abi.outputs[0].c_type, "_out_buf[_k]", "_wp", c_abi.structs, "        "))
            c_mod.append("    }")
        else:
            out_call_c = ", ".join(["&_out_s"] + extra_out_args_c)
            c_mod.extend([
                f"    {c_abi.outputs[0].c_type} _out_s; memset(&_out_s, 0, sizeof(_out_s));",
                "    uint32_t _flt = 0u;",
                f"    {c_abi.fn_name}({', '.join(call_args)}, {out_call_c}, &_flt);",
                *[f"    _aux_flip_{pair_id} ^= 1;" for pair_id in range(len(aux_pairs))],
                "    if (fault_out) *fault_out |= _flt;",
                "    float* _wp = out_f32;",
            ])
            c_mod.extend(emit_write_val(c_abi.outputs[0].c_type, "_out_s", "_wp", c_abi.structs, "    "))
        c_mod.append("}")

        c_mod_src = os.path.join(kdir, "mod_c.c")
        c_mod_obj = os.path.join(kdir, "mod_c.o")
        k_obj = os.path.join(kdir, "kernel.o")
        with open(c_mod_src, "w", encoding="utf-8") as f:
            f.write("\n".join(c_mod) + "\n")
        subprocess.run(_clang_cmd() + ["-O3", "-ffp-contract=off", "-c", "-o", k_obj, os.path.join(kdir, "kernel.c")], check=True)
        subprocess.run(_clang_cmd() + ["-O3", "-ffp-contract=off", "-c", "-o", c_mod_obj, c_mod_src], check=True)
        c_objs.extend([k_obj, c_mod_obj])

        # 2. Metal module object (isolated translation unit, zero typedef/PSO collisions!)
        if want_metal:
            assert m_abi is not None and m_driver is not None
            patched = _patch_metal_driver_for_batching(m_driver, m_abi.fn_name)
            n_psos = max(1, len(m_abi.pso_names))
            m_mod = [
                patched,
                *emit_embedded_msl_source(m_abi.metal_path, var_prefix=f"_lam_msl_mod_{idx}"),
                f"static id<MTLComputePipelineState> _mod_psos_{idx}[{n_psos}];",
            ]
            for pair_id in range(len(aux_pairs)):
                m_mod.extend([
                    f"static id<MTLBuffer> _aux_m_a_{pair_id} = nil;",
                    f"static id<MTLBuffer> _aux_m_b_{pair_id} = nil;",
                    f"static NSUInteger _aux_m_last_b_{pair_id} = 0;",
                    f"static int _aux_m_flip_{pair_id} = 0;",
                ])
            m_mod.append(f"void lam_mod_m_reset_{idx}(void) {{")
            for pair_id in range(len(aux_pairs)):
                m_mod.extend([
                    f"    if (_aux_m_a_{pair_id} != nil) memset([_aux_m_a_{pair_id} contents], 0, [_aux_m_a_{pair_id} length]);",
                    f"    if (_aux_m_b_{pair_id} != nil) memset([_aux_m_b_{pair_id} contents], 0, [_aux_m_b_{pair_id} length]);",
                    f"    _aux_m_last_b_{pair_id} = 0;",
                    f"    _aux_m_flip_{pair_id} = 0;",
                ])
            m_mod.append("}")
            m_mod.append(f"int lam_mod_m_load_aux_{idx}(id<MTLDevice> dev, int32_t dim_N, const float* tail_in, FILE* fp) {{")
            if not aux_pairs:
                m_mod.append("    (void)dev; (void)dim_N; (void)tail_in; (void)fp; return 0;")
            else:
                if extra_dims:
                    m_mod.extend([
                        "    int32_t _mg_x = (int32_t)lroundf(tail_in[0]);",
                        "    int32_t _mg_y = (int32_t)lroundf(tail_in[1]);",
                        "    int32_t _mg_z = (int32_t)lroundf(tail_in[2]);",
                    ])
                    for dn in extra_dims:
                        m_mod.extend([
                            "    _mg_x = (_mg_x + 1) / 2; _mg_y = (_mg_y + 1) / 2; _mg_z = (_mg_z + 1) / 2;",
                            f"    int32_t {dn} = (_mg_x > 0 && _mg_y > 0 && _mg_z > 0) ? (_mg_x * _mg_y * _mg_z) : 1;",
                        ])
                else:
                    m_mod.append("    (void)tail_in;")
                for pair_id, (pi, _oi, _spec) in enumerate(aux_pairs):
                    m_inp = m_abi.inputs[pi]
                    if m_inp.elem_bytes <= 0:
                        raise RuntimeError(f"Failed to determine Metal element byte size for aux param '{m_inp.name}' in {entry}")
                    d_expr = m_inp.dim_expr or "dim_N"
                    eb = m_inp.elem_bytes
                    m_mod.extend([
                        f"    NSUInteger _ab_{pair_id} = (NSUInteger)(({d_expr}) > 0 ? ({d_expr}) : 1) * {eb}u;",
                        f"    if (_aux_m_a_{pair_id} == nil || [_aux_m_a_{pair_id} length] < _ab_{pair_id}) {{ _aux_m_a_{pair_id} = [dev newBufferWithLength:_ab_{pair_id} options:MTLResourceStorageModeShared]; _aux_m_b_{pair_id} = [dev newBufferWithLength:_ab_{pair_id} options:MTLResourceStorageModeShared]; if (_aux_m_a_{pair_id} == nil || _aux_m_b_{pair_id} == nil) {{ fprintf(stderr, \"FATAL: OOM allocating Metal aux buffer\\n\"); return 12; }} }}",
                        f"    if (fread([_aux_m_a_{pair_id} contents], 1, (size_t)_ab_{pair_id}, fp) != (size_t)_ab_{pair_id}) return 1;",
                        f"    memset([_aux_m_b_{pair_id} contents], 0, (size_t)_ab_{pair_id});",
                        f"    _aux_m_last_b_{pair_id} = _ab_{pair_id};",
                        f"    _aux_m_flip_{pair_id} = 0;",
                    ])
                m_mod.append("    return 0;")
            m_mod.append("}")
            m_mod.append(f"int lam_mod_m_save_aux_{idx}(int32_t dim_N, const float* tail_in, FILE* fp) {{")
            if not aux_pairs:
                m_mod.append("    (void)dim_N; (void)tail_in; (void)fp; return 0;")
            else:
                if extra_dims:
                    m_mod.extend([
                        "    int32_t _mg_x = (int32_t)lroundf(tail_in[0]);",
                        "    int32_t _mg_y = (int32_t)lroundf(tail_in[1]);",
                        "    int32_t _mg_z = (int32_t)lroundf(tail_in[2]);",
                    ])
                    for dn in extra_dims:
                        m_mod.extend([
                            "    _mg_x = (_mg_x + 1) / 2; _mg_y = (_mg_y + 1) / 2; _mg_z = (_mg_z + 1) / 2;",
                            f"    int32_t {dn} = (_mg_x > 0 && _mg_y > 0 && _mg_z > 0) ? (_mg_x * _mg_y * _mg_z) : 1;",
                        ])
                else:
                    m_mod.append("    (void)tail_in;")
                for pair_id, (pi, _oi, _spec) in enumerate(aux_pairs):
                    m_inp = m_abi.inputs[pi]
                    d_expr = m_inp.dim_expr or "dim_N"
                    eb = m_inp.elem_bytes
                    m_mod.extend([
                        f"    NSUInteger _ab_{pair_id} = (NSUInteger)(({d_expr}) > 0 ? ({d_expr}) : 1) * {eb}u;",
                        f"    id<MTLBuffer> _src_{pair_id} = _aux_m_flip_{pair_id} ? _aux_m_b_{pair_id} : _aux_m_a_{pair_id};",
                        f"    if (_src_{pair_id} == nil || _aux_m_last_b_{pair_id} != _ab_{pair_id}) return 2;",
                        f"    if (fwrite([_src_{pair_id} contents], 1, (size_t)_ab_{pair_id}, fp) != (size_t)_ab_{pair_id}) return 1;",
                    ])
                m_mod.append("    return 0;")
            m_mod.append("}")
            m_mod.extend([
                "",
                f"void lam_mod_m_init_{idx}(id<MTLDevice> dev) {{",
                *[f"    _aux_m_a_{pair_id} = nil; _aux_m_b_{pair_id} = nil; _aux_m_last_b_{pair_id} = 0; _aux_m_flip_{pair_id} = 0;" for pair_id in range(len(aux_pairs))],
                "    NSError* err = nil;",
                f"    NSString* mslSrc = _lam_msl_mod_{idx}_source();",
                '    if (!mslSrc) { fprintf(stderr, "cannot load embedded MSL for mod %d\\n", ' + str(idx) + '); exit(4); }',
                "    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];",
                "#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000",
                "    if (@available(macOS 15.0, *)) {",
                "        opts.mathMode = MTLMathModeSafe;",
                "        opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;",
                "    } else {",
                "        #pragma clang diagnostic push",
                '        #pragma clang diagnostic ignored "-Wdeprecated-declarations"',
                "        opts.fastMathEnabled = NO;",
                "        #pragma clang diagnostic pop",
                "    }",
                "#else",
                "    opts.fastMathEnabled = NO;",
                "#endif",
                "    id<MTLLibrary> lib = [dev newLibraryWithSource:mslSrc options:opts error:&err];",
                '    if (!lib) { fprintf(stderr, "Metal lib error: %s\\n", [[err localizedDescription] UTF8String]); exit(5); }',
            ])
            if not m_abi.pso_names:
                m_mod.append(f"    _mod_psos_{idx}[0] = nil;")
            else:
                for pi, sn in enumerate(m_abi.pso_names):
                    m_mod.append(
                        f'    _mod_psos_{idx}[{pi}] = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"{sn}"] error:&err];'
                    )
                    m_mod.append(f"    if (!_mod_psos_{idx}[{pi}]) exit(6);")
            m_mod.append("}")
            m_mod.append("")

            def _emit_metal_aux_setup(target_lines: list[str]) -> tuple[list[str], list[str]]:
                for pair_id, (pi, _oi, _spec) in enumerate(aux_pairs):
                    m_inp = m_abi.inputs[pi]
                    if m_inp.elem_bytes <= 0:
                        raise RuntimeError(f"Failed to determine Metal element byte size for aux param '{m_inp.name}' in {entry}")
                    d_expr = m_inp.dim_expr or "dim_N"
                    eb = m_inp.elem_bytes
                    target_lines.extend([
                        f"    NSUInteger _ab_{pair_id} = (NSUInteger)(({d_expr}) > 0 ? ({d_expr}) : 1) * {eb}u;",
                        f"    if (_aux_m_a_{pair_id} == nil || [_aux_m_a_{pair_id} length] < _ab_{pair_id}) {{ _aux_m_a_{pair_id} = [dev newBufferWithLength:_ab_{pair_id} options:MTLResourceStorageModeShared]; _aux_m_b_{pair_id} = [dev newBufferWithLength:_ab_{pair_id} options:MTLResourceStorageModeShared]; if (_aux_m_a_{pair_id} == nil || _aux_m_b_{pair_id} == nil) {{ fprintf(stderr, \"FATAL: OOM allocating Metal aux buffer\\n\"); exit(12); }} memset([_aux_m_a_{pair_id} contents], 0, _ab_{pair_id}); memset([_aux_m_b_{pair_id} contents], 0, _ab_{pair_id}); _aux_m_last_b_{pair_id} = _ab_{pair_id}; _aux_m_flip_{pair_id} = 0; }}",
                        f"    else if (_aux_m_last_b_{pair_id} != _ab_{pair_id}) {{ memset([_aux_m_a_{pair_id} contents], 0, _ab_{pair_id}); memset([_aux_m_b_{pair_id} contents], 0, _ab_{pair_id}); _aux_m_last_b_{pair_id} = _ab_{pair_id}; _aux_m_flip_{pair_id} = 0; }}",
                        f"    id<MTLBuffer> _aux_m_in_{pair_id} = _aux_m_flip_{pair_id} ? _aux_m_b_{pair_id} : _aux_m_a_{pair_id};",
                        f"    id<MTLBuffer> _aux_m_out_{pair_id} = _aux_m_flip_{pair_id} ? _aux_m_a_{pair_id} : _aux_m_b_{pair_id};",
                    ])
                in_args: list[str] = []
                for pi, inp in enumerate(m_abi.inputs[1:], start=1):
                    if pi in aux_in_to_pair:
                        in_args.append(f"_aux_m_in_{aux_in_to_pair[pi]}")
                    elif inp.is_buf:
                        if inp.elem_bytes <= 0:
                            raise RuntimeError(f"Failed to determine Metal element byte size for witness param '{inp.name}' in {entry}")
                        d_expr = inp.dim_expr or "1"
                        eb = inp.elem_bytes
                        target_lines.extend([
                            f"    static id<MTLBuffer> _wit_{pi} = nil;",
                            f"    NSUInteger _wb_{pi} = (NSUInteger)(({d_expr}) > 0 ? ({d_expr}) : 1) * {eb}u;",
                            f"    if (_wit_{pi} == nil || [_wit_{pi} length] < _wb_{pi}) {{ _wit_{pi} = [dev newBufferWithLength:_wb_{pi} options:MTLResourceStorageModeShared]; if (_wit_{pi} == nil) {{ fprintf(stderr, \"FATAL: OOM allocating Metal witness buffer\\n\"); exit(12); }} }}",
                        ])
                        in_args.append(f"_wit_{pi}")
                    else:
                        target_lines.append(f"    {inp.c_type} _in_{pi}; memset(&_in_{pi}, 0, sizeof(_in_{pi}));")
                        target_lines.extend(emit_read_val(inp.c_type, f"_in_{pi}", "_tp", m_abi.structs, "    "))
                        in_args.append(f"_in_{pi}")
                extra_out_args_m: list[str] = []
                for oi, outp in enumerate(m_abi.outputs[1:], start=1):
                    if oi in aux_out_to_pair:
                        extra_out_args_m.append(f"_aux_m_out_{aux_out_to_pair[oi]}")
                    elif outp.is_buf:
                        if outp.elem_bytes <= 0:
                            raise RuntimeError(f"Failed to determine Metal element byte size for extra output '{outp.name}' in {entry}")
                        d_expr = outp.dim_expr or "dim_N"
                        eb = outp.elem_bytes
                        target_lines.extend([
                            f"    static id<MTLBuffer> _xout_m_{oi} = nil;",
                            f"    NSUInteger _xob_{oi} = (NSUInteger)(({d_expr}) > 0 ? ({d_expr}) : 1) * {eb}u;",
                            f"    if (_xout_m_{oi} == nil || [_xout_m_{oi} length] < _xob_{oi}) {{ _xout_m_{oi} = [dev newBufferWithLength:_xob_{oi} options:MTLResourceStorageModeShared]; if (_xout_m_{oi} == nil) {{ fprintf(stderr, \"FATAL: OOM allocating Metal extra output buffer\\n\"); exit(12); }} }}",
                        ])
                        extra_out_args_m.append(f"_xout_m_{oi}")
                    else:
                        target_lines.append(f"    {outp.c_type} _xout_ms_{oi}; memset(&_xout_ms_{oi}, 0, sizeof(_xout_ms_{oi}));")
                        extra_out_args_m.append(f"&_xout_ms_{oi}")
                return in_args, extra_out_args_m

            if out_is_buf:
                m_mod.append(
                    f"void lam_mod_m_encode_{idx}(id<MTLDevice> dev, id<MTLCommandQueue> queue, "
                    "id<MTLCommandBuffer>* cb, id<MTLComputeCommandEncoder>* enc, id<MTLBuffer> fault_buf, "
                    "int32_t dim_N, id<MTLBuffer> state_in, const float* tail_in, id<MTLBuffer> state_out, uint32_t* fault_out) {"
                )
                if extra_dims:
                    m_mod.extend([
                        "    int32_t _mg_x = (int32_t)lroundf(tail_in[0]);",
                        "    int32_t _mg_y = (int32_t)lroundf(tail_in[1]);",
                        "    int32_t _mg_z = (int32_t)lroundf(tail_in[2]);",
                    ])
                    for dn in extra_dims:
                        m_mod.extend([
                            "    _mg_x = (_mg_x + 1) / 2; _mg_y = (_mg_y + 1) / 2; _mg_z = (_mg_z + 1) / 2;",
                            f"    int32_t {dn} = (_mg_x > 0 && _mg_y > 0 && _mg_z > 0) ? (_mg_x * _mg_y * _mg_z) : 1;",
                        ])
                m_mod.append("    const float* _tp = tail_in;")
                m_in_args, m_extra_out = _emit_metal_aux_setup(m_mod)
                m_args = ["dev", "queue", "cb", "enc", "fault_buf", f"_mod_psos_{idx}"] + list(m_abi.dims) + ["state_in"] + m_in_args
                m_out_call = ", ".join(["state_out"] + m_extra_out)
                m_mod.extend([
                    "    uint32_t _flt = 0u;",
                    f"    {m_abi.fn_name}_metal_encode({', '.join(m_args)}, {m_out_call}, &_flt);",
                    *[f"    _aux_m_flip_{pair_id} ^= 1;" for pair_id in range(len(aux_pairs))],
                    "    if (fault_out) *fault_out |= _flt;",
                    "}",
                    f"double lam_mod_m_take_gpu_ms_{idx}(void) {{ double v = _lam_internal_gpu_ms; _lam_internal_gpu_ms = 0.0; return v; }}",
                ])
            else:
                m_mod.append(
                    f"void lam_mod_m_reduce_{idx}(id<MTLDevice> dev, id<MTLCommandQueue> queue, "
                    "id<MTLBuffer> fault_buf, int32_t dim_N, id<MTLBuffer> state_in, const float* tail_in, float* out_f32, uint32_t* fault_out) {"
                )
                if extra_dims:
                    m_mod.extend([
                        "    int32_t _mg_x = (int32_t)lroundf(tail_in[0]);",
                        "    int32_t _mg_y = (int32_t)lroundf(tail_in[1]);",
                        "    int32_t _mg_z = (int32_t)lroundf(tail_in[2]);",
                    ])
                    for dn in extra_dims:
                        m_mod.extend([
                            "    _mg_x = (_mg_x + 1) / 2; _mg_y = (_mg_y + 1) / 2; _mg_z = (_mg_z + 1) / 2;",
                            f"    int32_t {dn} = (_mg_x > 0 && _mg_y > 0 && _mg_z > 0) ? (_mg_x * _mg_y * _mg_z) : 1;",
                        ])
                m_mod.append("    const float* _tp = tail_in;")
                m_in_args, m_extra_out = _emit_metal_aux_setup(m_mod)
                m_args = ["dev", "queue", "&cb", "&enc", "fault_buf", f"_mod_psos_{idx}"] + list(m_abi.dims) + ["state_in"] + m_in_args
                m_out_call = ", ".join(["&_out_s"] + m_extra_out)
                m_mod.extend([
                    "    id<MTLCommandBuffer> cb = nil;",
                    "    id<MTLComputeCommandEncoder> enc = nil;",
                    f"    {m_abi.outputs[0].c_type} _out_s; memset(&_out_s, 0, sizeof(_out_s));",
                    "    uint32_t _flt = 0u;",
                    f"    {m_abi.fn_name}_metal_encode({', '.join(m_args)}, {m_out_call}, &_flt);",
                    *[f"    _aux_m_flip_{pair_id} ^= 1;" for pair_id in range(len(aux_pairs))],
                    "    lam_flush_gpu(&cb, &enc);",
                    "    _flt |= *(const uint32_t*)[fault_buf contents];",
                    "    if (fault_out) *fault_out |= _flt;",
                    "    float* _wp = out_f32;",
                ])
                m_mod.extend(emit_write_val(m_abi.outputs[0].c_type, "_out_s", "_wp", m_abi.structs, "    "))
                m_mod.append("}")
                m_mod.append(f"double lam_mod_m_take_gpu_ms_{idx}(void) {{ double v = _lam_internal_gpu_ms; _lam_internal_gpu_ms = 0.0; return v; }}")

            m_mod_src = os.path.join(kdir, "mod_m.m")
            m_mod_obj = os.path.join(kdir, "mod_m.o")
            with open(m_mod_src, "w", encoding="utf-8") as f:
                f.write("\n".join(m_mod) + "\n")
            subprocess.run(
                _clang_cmd() + ["-O3", "-ffp-contract=off", "-fobjc-arc", "-c", "-o", m_mod_obj, m_mod_src],
                check=True,
            )
            m_objs.append(m_mod_obj)
        metas.append({"entry": entry, "st_leaves": st_leaves, "tl_leaves": tl_leaves, "out_is_buf": out_is_buf, "out_leaves": out_leaves})

    pipe_metal_path = os.path.join(out_dir, "pipeline.metal")
    if want_metal:
        with open(pipe_metal_path, "w", encoding="utf-8") as f:
            f.write("\n\n".join(msl_parts) + "\n")
    else:
        pipe_metal_path = ""

    return {
        "c_objs": c_objs,
        "m_objs": m_objs,
        "state_floats": state_floats_per_cell,
        "tail_floats": tail_floats,
        "pipeline_metal": pipe_metal_path,
        "metas": metas,
    }


def compile_pipeline(
    lam_bin: str,
    corpus_lay: str,
    schedule: str,
    n_cells: int,
    out_dir: str,
    build_metal: bool | None = None,
) -> tuple[str, str]:
    """
    Replaces retired `lam pipeline -schedule ... -resize-arrays N -out out_dir`.
    Builds `pipe_c` (and, on macOS unless `build_metal=False`, `pipe_metal` and `pipeline.metal`) in `out_dir`.
    Returns `(pipe_c_bin, pipe_m_bin)` where `pipe_m_bin` is `""` when Metal compilation is disabled.
    """
    want_metal = _resolve_build_metal(build_metal)
    staged = _try_stage_prebuilt_pipeline(
        corpus_lay=corpus_lay,
        schedule=schedule,
        n_cells=n_cells,
        out_dir=out_dir,
        want_metal=want_metal,
    )
    if staged is not None:
        return staged
    unique, steps = parse_schedule(schedule)
    sched_flat: list[int] = []
    for uidx, rep in steps:
        sched_flat.extend([uidx] * rep)
    dispatches_per_step = len(sched_flat)

    mod_info = compile_kernel_modules(lam_bin, corpus_lay, unique, n_cells, out_dir, build_metal=want_metal)
    st_f = mod_info["state_floats"]
    tl_f = mod_info["tail_floats"]
    sched_init = ", ".join(str(x) for x in sched_flat)

    # 1. pipe_c main
    c_decls = [f"extern void lam_mod_c_{i}(int32_t, const float*, const float*, float*, uint32_t*);" for i in range(len(unique))]
    c_load_decls = [f"extern int lam_mod_c_load_aux_{i}(int32_t, const float*, FILE*);" for i in range(len(unique))]
    c_save_decls = [f"extern int lam_mod_c_save_aux_{i}(int32_t, const float*, FILE*);" for i in range(len(unique))]
    c_fn_arr = ", ".join(f"lam_mod_c_{i}" for i in range(len(unique)))
    c_load_calls = "\n        ".join(
        f'if (lam_mod_c_load_aux_{i}(n_cells, tail, fa_in) != 0) {{ fprintf(stderr, "short aux read from %s\\n", aux_in_path); fclose(fa_in); return 7; }}'
        for i in range(len(unique))
    )
    c_save_calls = "\n        ".join(
        f'if (lam_mod_c_save_aux_{i}(n_cells, tail, fa_out) != 0) {{ fprintf(stderr, "short aux write to %s\\n", aux_out_path); fclose(fa_out); return 8; }}'
        for i in range(len(unique))
    )
    pipe_c_src = f"""#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

{chr(10).join(c_decls)}
{chr(10).join(c_load_decls)}
{chr(10).join(c_save_decls)}
typedef void (*lam_step_fn_t)(int32_t, const float*, const float*, float*, uint32_t*);
static lam_step_fn_t kFns[{len(unique)}] = {{ {c_fn_arr} }};
static const int kSched[{dispatches_per_step}] = {{ {sched_init} }};

int main(int argc, char** argv) {{
    if (argc < 4) {{ fprintf(stderr, "Usage: %s <in.bin> <out.bin> <steps> [--aux-in <path>] [--aux-out <path>]\\n", argv[0]); return 1; }}
    const char* in_path = argv[1];
    const char* out_path = argv[2];
    int steps = atoi(argv[3]);
    if (steps <= 0) steps = 1;
    const char* aux_in_path = NULL;
    const char* aux_out_path = NULL;
    for (int ai = 4; ai < argc; ai++) {{
        if (strcmp(argv[ai], "--aux-in") == 0 && ai + 1 < argc) {{ aux_in_path = argv[++ai]; }}
        else if (strcmp(argv[ai], "--aux-out") == 0 && ai + 1 < argc) {{ aux_out_path = argv[++ai]; }}
        else {{ fprintf(stderr, "Unknown option: %s\\n", argv[ai]); return 1; }}
    }}
    const int32_t n_cells = {n_cells};
    const size_t st_count = (size_t)n_cells * {st_f}u;
    const size_t tl_count = {tl_f}u;
    float* bufA = (float*)malloc(st_count * sizeof(float));
    float* bufB = (float*)malloc(st_count * sizeof(float));
    float* tail = (float*)malloc((tl_count > 0 ? tl_count : 1u) * sizeof(float));
    FILE* fi = fopen(in_path, "rb");
    if (!fi) {{ fprintf(stderr, "cannot open %s\\n", in_path); return 2; }}
    if (fread(bufA, sizeof(float), st_count, fi) != st_count) {{ fprintf(stderr, "short state read\\n"); return 3; }}
    if (tl_count > 0 && fread(tail, sizeof(float), tl_count, fi) != tl_count) {{ fprintf(stderr, "short tail read\\n"); return 4; }}
    fclose(fi);
    if (aux_in_path) {{
        FILE* fa_in = fopen(aux_in_path, "rb");
        if (!fa_in) {{ fprintf(stderr, "cannot open aux-in %s\\n", aux_in_path); return 7; }}
        {c_load_calls}
        fclose(fa_in);
    }}

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    float* cur_in = bufA;
    float* cur_out = bufB;
    uint32_t fault_bits = 0u;
    for (int s = 0; s < steps; s++) {{
        for (int d = 0; d < {dispatches_per_step}; d++) {{
            kFns[kSched[d]](n_cells, cur_in, tail, cur_out, &fault_bits);
            if (fault_bits != 0u) {{
                fprintf(stderr, "FATAL: pipeline C99 runtime fault at step %d dispatch %d (fault=0x%x)\\n", s + 1, d, fault_bits);
                free(bufA); free(bufB); free(tail);
                return 10;
            }}
            float* tmp = cur_in; cur_in = cur_out; cur_out = tmp;
        }}
    }}
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double total_ms = (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) * 1e-6;

    FILE* fo = fopen(out_path, "wb");
    if (!fo) {{ fprintf(stderr, "cannot open %s\\n", out_path); return 5; }}
    fwrite(cur_in, sizeof(float), st_count, fo);
    fclose(fo);
    if (aux_out_path) {{
        FILE* fa_out = fopen(aux_out_path, "wb");
        if (!fa_out) {{ fprintf(stderr, "cannot open aux-out %s\\n", aux_out_path); return 8; }}
        {c_save_calls}
        fclose(fa_out);
    }}
    free(bufA); free(bufB); free(tail);

    double ms_per_step = total_ms / (double)steps;
    double mcups = ((double)n_cells * (double)steps) / (total_ms * 1e3);
    double mdups = ((double)n_cells * (double)steps * {dispatches_per_step}.0) / (total_ms * 1e3);
    printf("steps=%d dispatches_per_step=%d cells=%d total_ms=%.3f ms_per_step=%.4f MCUPS=%.2f MDUPS=%.2f fault=0x%x\\n",
           steps, {dispatches_per_step}, n_cells, total_ms, ms_per_step, mcups, mdups, fault_bits);
    return 0;
}}
"""
    pipe_c_file = os.path.join(out_dir, "pipe_c_main.c")
    pipe_c_bin = os.path.join(out_dir, "pipe_c")
    with open(pipe_c_file, "w", encoding="utf-8") as f:
        f.write(pipe_c_src)
    subprocess.run(
        _clang_cmd() + ["-O3", "-ffp-contract=off", "-o", pipe_c_bin, pipe_c_file] + mod_info["c_objs"] + ["-lm"],
        check=True,
    )
    # 2. pipe_metal main (macOS only)
    if not want_metal:
        return pipe_c_bin, ""

    m_init_decls = [f"extern void lam_mod_m_init_{i}(id<MTLDevice>);" for i in range(len(unique))]
    m_gpu_decls = [f"extern double lam_mod_m_take_gpu_ms_{i}(void);" for i in range(len(unique))]
    m_gpu_adds = "\n        ".join(f"gpu_ms += lam_mod_m_take_gpu_ms_{i}();" for i in range(len(unique)))
    m_load_decls = [f"extern int lam_mod_m_load_aux_{i}(id<MTLDevice>, int32_t, const float*, FILE*);" for i in range(len(unique))]
    m_save_decls = [f"extern int lam_mod_m_save_aux_{i}(int32_t, const float*, FILE*);" for i in range(len(unique))]
    m_enc_decls = [
        f"extern void lam_mod_m_encode_{i}(id<MTLDevice>, id<MTLCommandQueue>, id<MTLCommandBuffer>*, id<MTLComputeCommandEncoder>*, id<MTLBuffer>, int32_t, id<MTLBuffer>, const float*, id<MTLBuffer>, uint32_t*);"
        for i in range(len(unique))
    ]
    m_init_calls = "\n        ".join(f"lam_mod_m_init_{i}(dev);" for i in range(len(unique)))
    m_load_calls = "\n            ".join(
        f'if (lam_mod_m_load_aux_{i}(dev, n_cells, tail, fa_in) != 0) {{ fprintf(stderr, "short aux read from %s\\n", aux_in_path); fclose(fa_in); return 7; }}'
        for i in range(len(unique))
    )
    m_save_calls = "\n            ".join(
        f'if (lam_mod_m_save_aux_{i}(n_cells, tail, fa_out) != 0) {{ fprintf(stderr, "short aux write to %s\\n", aux_out_path); fclose(fa_out); return 8; }}'
        for i in range(len(unique))
    )
    m_fn_arr = ", ".join(f"lam_mod_m_encode_{i}" for i in range(len(unique)))
    batch_flush = max(1, min(32, 256 // max(1, dispatches_per_step)))

    pipe_m_src = f"""#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

{chr(10).join(m_init_decls)}
{chr(10).join(m_gpu_decls)}
{chr(10).join(m_load_decls)}
{chr(10).join(m_save_decls)}
{chr(10).join(m_enc_decls)}
typedef void (*lam_m_enc_fn_t)(id<MTLDevice>, id<MTLCommandQueue>, id<MTLCommandBuffer>*, id<MTLComputeCommandEncoder>*, id<MTLBuffer>, int32_t, id<MTLBuffer>, const float*, id<MTLBuffer>, uint32_t*);
static lam_m_enc_fn_t kMFns[{len(unique)}] = {{ {m_fn_arr} }};
static const int kSched[{dispatches_per_step}] = {{ {sched_init} }};

static double flush_timed(id<MTLCommandBuffer>* cb, id<MTLComputeCommandEncoder>* enc) {{
    if (*enc != nil) {{ [*enc endEncoding]; *enc = nil; }}
    double ms = 0.0;
    if (*cb != nil) {{
        [*cb commit];
        [*cb waitUntilCompleted];
        ms = ((*cb).GPUEndTime - (*cb).GPUStartTime) * 1e3;
        *cb = nil;
    }}
    return ms;
}}

int main(int argc, char** argv) {{
    @autoreleasepool {{
        if (argc < 4) {{ fprintf(stderr, "Usage: %s <in.bin> <out.bin> <steps> [--aux-in <path>] [--aux-out <path>]\\n", argv[0]); return 1; }}
        const char* in_path = argv[1];
        const char* out_path = argv[2];
        int steps = atoi(argv[3]);
        if (steps <= 0) steps = 1;
        const char* aux_in_path = NULL;
        const char* aux_out_path = NULL;
        for (int ai = 4; ai < argc; ai++) {{
            if (strcmp(argv[ai], "--aux-in") == 0 && ai + 1 < argc) {{ aux_in_path = argv[++ai]; }}
            else if (strcmp(argv[ai], "--aux-out") == 0 && ai + 1 < argc) {{ aux_out_path = argv[++ai]; }}
            else {{ fprintf(stderr, "Unknown option: %s\\n", argv[ai]); return 1; }}
        }}
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return 2;
        {m_init_calls}
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        id<MTLBuffer> fault_buf = [dev newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
        *(uint32_t*)[fault_buf contents] = 0u;

        const int32_t n_cells = {n_cells};
        const size_t st_count = (size_t)n_cells * {st_f}u;
        const size_t tl_count = {tl_f}u;
        id<MTLBuffer> bufA = [dev newBufferWithLength:st_count * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufB = [dev newBufferWithLength:st_count * sizeof(float) options:MTLResourceStorageModeShared];
        float* tail = (float*)malloc((tl_count > 0 ? tl_count : 1u) * sizeof(float));

        FILE* fi = fopen(in_path, "rb");
        if (!fi) {{ fprintf(stderr, "cannot open %s\\n", in_path); return 3; }}
        if (fread([bufA contents], sizeof(float), st_count, fi) != st_count) {{ fprintf(stderr, "short state read\\n"); return 4; }}
        if (tl_count > 0 && fread(tail, sizeof(float), tl_count, fi) != tl_count) {{ fprintf(stderr, "short tail read\\n"); return 5; }}
        fclose(fi);
        if (aux_in_path) {{
            FILE* fa_in = fopen(aux_in_path, "rb");
            if (!fa_in) {{ fprintf(stderr, "cannot open aux-in %s\\n", aux_in_path); return 7; }}
            {m_load_calls}
            fclose(fa_in);
        }}

        id<MTLCommandBuffer> cb = nil;
        id<MTLComputeCommandEncoder> enc = nil;
        id<MTLBuffer> cur_in = bufA;
        id<MTLBuffer> cur_out = bufB;
        uint32_t fault_bits = 0u;
        double gpu_ms = 0.0;
        double t0 = CACurrentMediaTime();
        for (int s = 0; s < steps; s++) {{
            for (int d = 0; d < {dispatches_per_step}; d++) {{
                kMFns[kSched[d]](dev, queue, &cb, &enc, fault_buf, n_cells, cur_in, tail, cur_out, &fault_bits);
                id<MTLBuffer> tmp = cur_in; cur_in = cur_out; cur_out = tmp;
            }}
            if (((s + 1) % {batch_flush}) == 0) {{
                gpu_ms += flush_timed(&cb, &enc);
                fault_bits |= *(const uint32_t*)[fault_buf contents];
                if (fault_bits != 0u) {{
                    fprintf(stderr, "FATAL: pipeline Metal runtime fault at step %d (fault=0x%x)\\n", s + 1, fault_bits);
                    free(tail);
                    return 10;
                }}
            }}
        }}
        gpu_ms += flush_timed(&cb, &enc);
        {m_gpu_adds}
        fault_bits |= *(const uint32_t*)[fault_buf contents];
        if (fault_bits != 0u) {{
            fprintf(stderr, "FATAL: pipeline Metal runtime fault at step %d (fault=0x%x)\\n", steps, fault_bits);
            free(tail);
            return 10;
        }}
        double wall_ms = (CACurrentMediaTime() - t0) * 1e3;

        FILE* fo = fopen(out_path, "wb");
        if (!fo) {{ fprintf(stderr, "cannot open %s\\n", out_path); return 6; }}
        fwrite([cur_in contents], sizeof(float), st_count, fo);
        fclose(fo);
        if (aux_out_path) {{
            FILE* fa_out = fopen(aux_out_path, "wb");
            if (!fa_out) {{ fprintf(stderr, "cannot open aux-out %s\\n", aux_out_path); return 8; }}
            {m_save_calls}
            fclose(fa_out);
        }}
        free(tail);

        double ms_per_step = gpu_ms / (double)steps;
        double mcups = ((double)n_cells * (double)steps) / (gpu_ms * 1e3);
        double mdups = ((double)n_cells * (double)steps * {dispatches_per_step}.0) / (gpu_ms * 1e3);
        printf("steps=%d dispatches_per_step=%d cells=%d gpu_ms=%.3f wall_ms=%.3f ms_per_step=%.4f MCUPS=%.2f MDUPS=%.2f fault=0x%x\\n",
               steps, {dispatches_per_step}, n_cells, gpu_ms, wall_ms, ms_per_step, mcups, mdups, fault_bits);
        return 0;
    }}
}}
"""
    pipe_m_file = os.path.join(out_dir, "pipe_metal_main.m")
    pipe_m_bin = os.path.join(out_dir, "pipe_metal")
    with open(pipe_m_file, "w", encoding="utf-8") as f:
        f.write(pipe_m_src)
    subprocess.run(
        _clang_cmd()
        + [
            "-O3",
            "-ffp-contract=off",
            "-fobjc-arc",
            "-framework",
            "Foundation",
            "-framework",
            "Metal",
            "-framework",
            "QuartzCore",
            "-o",
            pipe_m_bin,
            pipe_m_file,
        ]
        + mod_info["m_objs"]
        + ["-lm"],
        check=True,
    )
    return pipe_c_bin, pipe_m_bin


def compute_corpus_digest(lam_bin: str, corpus_lay: str, key: str) -> str:
    h = hashlib.sha256()
    h.update(f"v2:{key}\n".encode("utf-8"))
    corpus_dir = os.path.dirname(os.path.abspath(corpus_lay))
    files = (
        [lam_bin, corpus_lay]
        + sorted(glob.glob(os.path.join(corpus_dir, "*.lam")))
        + sorted(glob.glob(os.path.join(corpus_dir, "*.lay")))
        + sorted(glob.glob(os.path.join(STDLIB_DIR, "*.lam")))
        + sorted(glob.glob(os.path.join(STDLIB_DIR, "*.lay")))
    )
    seen = set()
    for p in files:
        ap = os.path.abspath(p)
        if ap in seen or not os.path.isfile(ap):
            continue
        seen.add(ap)
        h.update(os.path.basename(ap).encode("utf-8"))
        with open(ap, "rb") as f:
            while True:
                chunk = f.read(1 << 16)
                if not chunk:
                    break
                h.update(chunk)
    return h.hexdigest()[:12]


def parse_fault_bits(stdout: str, label: str = "") -> int:
    """
    Parses mandatory `fault=0x...` from a Laminate runner's stdout and raises
    `RuntimeError` if missing or non-zero.
    """
    m = re.search(r"fault=0x([0-9a-fA-F]+)", stdout)
    if not m:
        prefix = f"[{label}] " if label else ""
        raise RuntimeError(f"{prefix}Missing fault=0x... field in runner output:\n{stdout}")
    flt = int(m.group(1), 16)
    if flt != 0:
        prefix = f"[{label}] " if label else ""
        raise RuntimeError(f"{prefix}Non-zero runtime fault detected: fault=0x{flt:x}")
    return flt


def eval_volume_drift(vol0: float, vol_cur: float, max_rel_drift: float, label: str = "") -> tuple[float, str | None]:
    """
    Computes relative water-volume drift `(vol_cur - vol0) / vol0` and returns
    `(rel_drift, violation_msg)` where `violation_msg` is `None` if within threshold.
    Use this in multi-case campaign scripts to record all results to JSON before failing.
    """
    prefix = f"[{label}] " if label else ""
    if not (math.isfinite(vol0) and math.isfinite(vol_cur)) or vol0 <= 0.0:
        return float("nan"), f"{prefix}Invalid water volume: vol0={vol0}, vol_cur={vol_cur}"
    rel = (vol_cur - vol0) / vol0
    if abs(rel) > max_rel_drift:
        msg = (
            f"{prefix}Water volume conservation violated: rel_vol_drift={rel:+.4e} "
            f"(vol0={vol0:.6f} -> vol={vol_cur:.6f}) exceeds max_rel_drift={max_rel_drift:.4e}"
        )
        return rel, msg
    return rel, None


def check_volume_drift(vol0: float, vol_cur: float, max_rel_drift: float, label: str = "") -> float:
    """
    Computes relative water-volume drift `(vol_cur - vol0) / vol0` and raises
    `RuntimeError` (failing with non-zero exit) if non-finite or `|rel_drift| > max_rel_drift`.
    """
    rel, err = eval_volume_drift(vol0, vol_cur, max_rel_drift, label=label)
    if err is not None:
        raise RuntimeError(err)
    return rel


def check_cfl_limits(
    state,
    dx: float,
    dt: float,
    n_subcycles: int = 16,
    vel_slice: tuple[int, int] = (4, 7),
    bc_index: int | None = 3,
    bc_fluid_min: float = -0.5,
    co_vel_limit: float = 2.5,
    label: str = "",
    warn: bool = True,
    raise_on_vel_cap: bool = False,
) -> tuple[float, int, int]:
    """
    Inspects active fluid-cell velocity components against BOTH two-phase CFL ceilings
    so silent clamping is made observable to hosts and tests (REVIEW.md P1-2 / #174):
      1. Adaptive VOF face-Courant ceiling (`stdlib/vof.lam` `vofAdaptiveSubcycles`):
         `Co_vof = 0.165 * n_subcycles` (`2.64 * dx / dt` for the adaptive `n_subcycles=16`
         ceiling; pass `n_subcycles=2` to check the legacy 2-subcycle `0.33 * dx / dt` band).
      2. Velocity projection overflow safety guard (`lam_interfoam` / `lam_seakeeping`):
         `Co_vel = 2.5` (`uCap = 2.5 * dx / max(dt, 1e-12)` by default, aligned with the
         16-subcycle adaptive VOF range). Components at/above `0.99 * Co_vel` hit the
         overflow guard and violate discrete `div(u) = 0`.

    Accepts either a full cell-state tensor `(..., C)` (default `interFoam` 10-float layout with
    `bc` at `bc_index=3` and `(u, v, w)` at `vel_slice=(4, 7)`) or a raw velocity array `(..., 3)`.

    Returns `(max_co, n_vof_capped, n_vel_capped)` and emits a loud `WARNING` to `stderr`
    whenever either ceiling is reached.
    """
    import numpy as np

    arr = np.asarray(state, dtype=np.float64)
    if arr.ndim == 0 or arr.size == 0:
        return 0.0, 0, 0
    if dx <= 0.0 or dt <= 0.0 or n_subcycles <= 0 or co_vel_limit <= 0.0:
        raise ValueError(
            f"dx, dt, n_subcycles, and co_vel_limit must be positive: "
            f"dx={dx}, dt={dt}, n_subcycles={n_subcycles}, co_vel_limit={co_vel_limit}"
        )

    if arr.shape[-1] == 3:
        vel = arr
    else:
        v0, v1 = vel_slice
        if bc_index is not None:
            fl = arr[..., bc_index] > bc_fluid_min
            vel = arr[..., v0:v1][fl]
        else:
            vel = arr[..., v0:v1]

    if vel.size == 0:
        return 0.0, 0, 0

    co_vof_limit = 0.165 * float(n_subcycles)
    vel_abs = np.abs(vel)
    co = vel_abs * (dt / dx)
    max_co = float(np.max(co))
    u_max = float(np.max(vel_abs))
    u_vof_cap = co_vof_limit * dx / dt
    u_vel_cap = co_vel_limit * dx / dt

    n_vel_capped = int(np.sum(co >= 0.99 * co_vel_limit))
    n_vof_capped = int(np.sum(co >= co_vof_limit))
    n_vof_only = int(np.sum((co >= co_vof_limit) & (co < 0.99 * co_vel_limit)))

    prefix = f"[{label}] " if label else ""
    if warn and n_vel_capped > 0:
        print(
            f"WARNING {prefix}CFL velocity guard tripped (Co >= {co_vel_limit:.2f}): "
            f"max_Co={max_co:.4f} (max|u_i|={u_max:.4f} m/s vs uCap={u_vel_cap:.4f} m/s), "
            f"n_vel_capped={n_vel_capped}, n_vof_capped={n_vof_capped} "
            f"(VOF limit Co={co_vof_limit:.3f}, u={u_vof_cap:.4f} m/s). "
            f"Clamped cells violate discrete div(u)=0; reduce dt.",
            file=sys.stderr,
        )
    elif warn and n_vof_capped > 0:
        print(
            f"WARNING {prefix}CFL VOF face-Courant ceiling exceeded "
            f"(Co >= {co_vof_limit:.3f}): "
            f"max_Co={max_co:.4f} (max|u_i|={u_max:.4f} m/s vs VOF cap={u_vof_cap:.4f} m/s), "
            f"n_vof_capped={n_vof_only}, n_vel_capped=0. "
            f"Interface speed is capped and discrete flux divergence is broken; "
            f"reduce dt or increase VOF subcycles (n_subcycles={n_subcycles}).",
            file=sys.stderr,
        )

    if raise_on_vel_cap and n_vel_capped > 0:
        raise RuntimeError(
            f"{prefix}CFL velocity safety guard tripped on {n_vel_capped} component(s): "
            f"max_Co={max_co:.4f} >= {co_vel_limit:.2f} (max|u_i|={u_max:.4f} vs uCap={u_vel_cap:.4f} m/s)"
        )

    return max_co, n_vof_capped, n_vel_capped


def check_wall_clearance(
    cells,
    dx: float,
    layout: str = "interfoam",
    min_cells: float = 3.0,
    allow: tuple[str, ...] = (),
    label: str = "",
    raise_on_contact: bool = False,
) -> dict[str, float]:
    """
    Smallest gap between an SDF body and each tank wall, in cells. A negative gap means the body passes through the wall.

    `cells` is an `(nx, ny, nz, C)` interFoam (15 floats) or seakeeping (17 floats) state after its geometry kernel.
    Warns on `stderr` when the body touches a wall (gap under half a cell) or the gap is under `min_cells`, where the
    flow is poorly resolved. `raise_on_contact` turns contact into an error. Name walls in `allow` (`-x`, `+x`, `-y`,
    `+y`, `floor`, `lid`) where contact is intended. Open boundaries and the atmosphere are not walls.
    """
    import numpy as np

    i_bc, i_phi, lo, hi = {"interfoam": (3, 4, -1.125, -0.5), "seakeeping": (2, 3, -1.75, -1.125)}[layout]
    st = np.asarray(cells)
    bc, phi = st[..., i_bc], st[..., i_phi]
    gaps = {}
    for ax, names in enumerate((("-x", "+x"), ("-y", "+y"), ("floor", "lid"))):
        for name, edge, inner in ((names[0], 0, 1), (names[1], -1, -2)):
            b = np.take(bc, edge, axis=ax)
            wall = (b > lo) & (b <= hi) & (np.take(bc, inner, axis=ax) > hi)
            if wall.any():
                # The wall cell's center is half a cell behind the wall face.
                gaps[name] = float(np.take(phi, edge, axis=ax)[wall].min()) / dx - 0.5

    prefix = f"[{label}] " if label else ""
    checked = {k: g for k, g in gaps.items() if k not in allow}
    touching = {k: g for k, g in checked.items() if g < 0.5}
    if touching:
        where = ", ".join(f"{k} (gap {g:.2f} cells)" for k, g in touching.items())
        msg = f"{prefix}body touches the tank: {where}; use a larger tank, or allow it if intended"
        if raise_on_contact:
            raise RuntimeError(msg)
        print(f"WARNING {msg}", file=sys.stderr)
    close = {k: g for k, g in checked.items() if 0.5 <= g < min_cells}
    if close:
        where = ", ".join(f"{k} (gap {g:.1f} cells)" for k, g in close.items())
        print(
            f"WARNING {prefix}body is under {min_cells:g} cells from the tank: {where}; flow there is poorly resolved",
            file=sys.stderr,
        )
    return gaps


# Default open-water tank-size thresholds grounded by width/depth/speed sweeps on Wigley
# (Fn = 0.25, 0.35) and Hummingbird demihull (Fn = 0.818); see docs/tank_size_limits.md.
TANK_MIN_WIDTH_OVER_L = 1.0
TANK_MIN_DEPTH_OVER_L = 0.45
TANK_MAX_BLOCKAGE = 0.015
TANK_MAX_DEPTH_FROUDE = 0.55


def check_tank_size(
    cells,
    dx: float,
    layout: str = "interfoam",
    u_inf: float = 0.0,
    symmetry_wall: str | None = None,
    body_length_m: float | None = None,
    hull_area_m2: float | None = None,
    min_width_over_L: float = TANK_MIN_WIDTH_OVER_L,
    min_depth_over_L: float = TANK_MIN_DEPTH_OVER_L,
    max_blockage: float = TANK_MAX_BLOCKAGE,
    max_depth_froude: float = TANK_MAX_DEPTH_FROUDE,
    allow_confined: str | None = None,
    label: str = "",
    raise_on_confined: bool = False,
) -> dict[str, float | bool | str | list[str] | None]:
    """
    Check whether a numerical towing tank is large enough relative to the SDF body for open-water forces.

    Complements `check_wall_clearance` (which only measures cell-count gaps) by checking hull-relative
    confinement directly from an `(nx, ny, nz, C)` interFoam (15-float) or seakeeping (17-float) state:
      - `width_over_L`: effective tank fluid width / body length (`>= min_width_over_L`, default `1.0`).
      - `depth_over_L`: water depth / body length (`>= min_depth_over_L`, default `0.45`, free-surface only).
      - `blockage`: max underwater body transverse area / tank wet cross-section (`<= max_blockage`, default `1.5%`).
      - `depth_froude`: `u_inf / sqrt(9.81 * h)` (`<= max_depth_froude`, default `0.55`, free-surface with `u_inf > 0`).

    Set `symmetry_wall` to `"-y"` or `"+y"` for half-tank setups (e.g. a catamaran centreline or half-span foil),
    which doubles the effective open-water width while keeping blockage invariant under mirror reflection.
    Pass a non-empty reason in `allow_confined` when walls are part of the physical case (such as MARIN or a
    narrow towing-tank comparison) to silence the warning while still returning the measured ratios.
    """
    import numpy as np

    if layout not in ("interfoam", "seakeeping"):
        raise ValueError(f"Unknown layout {layout!r}; expected 'interfoam' or 'seakeeping'")
    if symmetry_wall not in (None, "-y", "+y"):
        raise ValueError(f"symmetry_wall must be None, '-y', or '+y', got {symmetry_wall!r}")

    st = np.asarray(cells)
    if layout == "interfoam":
        alpha, gz, bc, phi = st[..., 0], st[..., 2], st[..., 3], st[..., 4]
        fl = bc > -0.5
        has_fs = bool((fl & (alpha < 0.5)).any() and (fl & (alpha > 0.5)).any())
        underwater = gz < 0.0 if has_fs else np.ones_like(fl, dtype=bool)
    else:
        alpha, bc, phi, z = st[..., 0], st[..., 2], st[..., 3], st[..., 7]
        fl = bc > -1.125
        has_fs = bool((fl & (alpha < 0.5)).any() and (fl & (alpha > 0.5)).any())
        underwater = z < 0.0 if has_fs else np.ones_like(fl, dtype=bool)

    # Effective fluid tank width and still-water depth (excluding impermeable walls, bed, atmosphere, and wave crests)
    ny_fluid = int(np.count_nonzero(fl.any(axis=(0, 2))))
    if has_fs:
        nz_wet = int(np.count_nonzero((fl & underwater).any(axis=(0, 1))))
    else:
        nz_wet = int(np.count_nonzero(fl.any(axis=(0, 1))))
    w_fluid = ny_fluid * dx
    h_water = nz_wet * dx
    w_eff = (2.0 * w_fluid) if symmetry_wall is not None else w_fluid

    # Body length and max submerged cross-section area (in y-z slices)
    body = fl & (phi <= 0.0)
    body_sub = body & underwater
    if not body_sub.any():
        body_sub = body

    if body_length_m is not None:
        length_m = float(body_length_m)
    elif body_sub.any():
        ix_body = np.flatnonzero(body_sub.any(axis=(1, 2)))
        length_m = float(ix_body[-1] - ix_body[0] + 1) * dx
    else:
        length_m = 0.0

    if hull_area_m2 is not None:
        a_hull: float | None = float(hull_area_m2)
    elif body_sub.any():
        a_hull = float(np.max(np.sum(body_sub, axis=(1, 2)))) * (dx * dx)
    else:
        a_hull = None
    a_tank = w_fluid * h_water

    width_over_L = (w_eff / length_m) if length_m > 0.0 else float("inf")
    depth_over_L = (h_water / length_m) if (has_fs and length_m > 0.0) else float("inf")
    blockage: float | None = (a_hull / a_tank) if (a_hull is not None and a_tank > 0.0) else None
    depth_froude = (abs(float(u_inf)) / math.sqrt(9.81 * h_water)) if (has_fs and u_inf != 0.0 and h_water > 0.0) else 0.0

    issues: list[str] = []
    if length_m > 0.0:
        if width_over_L < min_width_over_L:
            sym_note = " (reflected half-tank)" if symmetry_wall else ""
            issues.append(f"W/L={width_over_L:.2f}{sym_note} < {min_width_over_L:g} (W={w_eff:.2f} m, L={length_m:.2f} m)")
        if has_fs and depth_over_L < min_depth_over_L:
            issues.append(f"h/L={depth_over_L:.2f} < {min_depth_over_L:g} (h={h_water:.2f} m, L={length_m:.2f} m)")
        if blockage is not None and blockage > max_blockage:
            issues.append(f"blockage={100.0 * blockage:.2f}% > {100.0 * max_blockage:g}% (A_hull={a_hull:.4f} m^2, A_tank={a_tank:.2f} m^2)")
        if has_fs and depth_froude > max_depth_froude:
            regime = "supercritical" if depth_froude > 1.2 else "transcritical/shallow"
            issues.append(f"Fn_h={depth_froude:.2f} > {max_depth_froude:g} ({regime}, U={u_inf:.2f} m/s, h={h_water:.2f} m)")

    confined = len(issues) > 0
    if confined and not allow_confined:
        prefix = f"[{label}] " if label else ""
        msg = (
            f"{prefix}tank may be too small for open-water forces: {'; '.join(issues)}; "
            f"use a wider/deeper tank, or pass allow_confined=<reason> if tank walls are intended"
        )
        if raise_on_confined:
            raise RuntimeError(msg)
        print(f"WARNING {msg}", file=sys.stderr)

    return {
        "has_free_surface": has_fs,
        "width_m": w_fluid,
        "effective_width_m": w_eff,
        "water_depth_m": h_water,
        "body_length_m": length_m,
        "hull_area_m2": a_hull,
        "tank_area_m2": a_tank,
        "width_over_L": width_over_L,
        "depth_over_L": depth_over_L,
        "blockage": blockage,
        "depth_froude": depth_froude,
        "symmetry_wall": symmetry_wall,
        "confined": confined,
        "issues": issues,
        "opt_out_reason": allow_confined,
    }


def moving_average_25ms(samples: list[tuple[float, float]], half_s: float = 0.0125) -> list[tuple[float, float]]:
    """Centred 25 ms trapezoidal average of `(t, value)` samples, for comparison with 25 ms-averaged P1 data.

    Skips times whose window runs past either end of the record.
    """
    ts = [t for t, _ in samples]
    vs = [v for _, v in samples]

    def _interp(x: float) -> float:
        k = min(max(bisect.bisect_right(ts, x) - 1, 0), len(ts) - 2)
        return vs[k] + (vs[k + 1] - vs[k]) * (x - ts[k]) / (ts[k + 1] - ts[k])

    out = []
    for t in ts:
        a, b = t - half_s, t + half_s
        if a < ts[0] - 1e-9 or b > ts[-1] + 1e-9:
            continue
        xs = [a] + [x for x in ts if a < x < b] + [b]
        ys = [_interp(x) for x in xs]
        area = sum(0.5 * (ys[k] + ys[k + 1]) * (xs[k + 1] - xs[k]) for k in range(len(xs) - 1))
        out.append((t, area / (b - a)))
    return out


def eval_marin_accuracy_gate(
    p1_peak_kpa: float,
    p1_exp_25ms_kpa: float,
    rmse_h4_m: float,
    rmse_h2_m: float,
    rmse_p1_plateau_kpa: float,
    max_abs_dvol: float,
    baselines: dict,
    use_pcg: bool = False,
    max_pcg_res: float | None = None,
    gate_mode: str = "regression",
    label: str = "",
) -> dict:
    """
    Shared MARIN / SPHERIC Test 2 accuracy gate used by both `run_interfoam_marin.py`
    (SA) and `run_interfoam_les_validation.py` (Vreman-LES) so neither solver can
    silently regress against `validation/baselines.json`.
    """
    v1_targets = baselines["future_phase_gates"]["V1_vof_stage3"]
    reg_bounds = baselines["marin_v1_regression_bounds"]
    prefix = f"[{label}] " if label else ""

    if p1_exp_25ms_kpa <= 0.0 or not math.isfinite(p1_exp_25ms_kpa):
        raise ValueError(f"Invalid MARIN reference peak pressure: {p1_exp_25ms_kpa}")

    p1_peak_rel = (
        abs(p1_peak_kpa - p1_exp_25ms_kpa) / p1_exp_25ms_kpa
        if math.isfinite(p1_peak_kpa)
        else float("inf")
    )
    rmse_h4_mm = rmse_h4_m * 1000.0 if math.isfinite(rmse_h4_m) else float("inf")
    rmse_h2_mm = rmse_h2_m * 1000.0 if math.isfinite(rmse_h2_m) else float("inf")
    rmse_p1_plat = rmse_p1_plateau_kpa if math.isfinite(rmse_p1_plateau_kpa) else float("inf")
    dvol_abs = max_abs_dvol if math.isfinite(max_abs_dvol) else float("inf")

    reg_violations: list[str] = []
    if p1_peak_rel > float(reg_bounds["p1_peak_rel_max"]):
        reg_violations.append(
            f"{prefix}P1_peak rel error {p1_peak_rel*100:.2f}% "
            f"({p1_peak_kpa:.2f} vs {p1_exp_25ms_kpa:.2f} kPa) > "
            f"{float(reg_bounds['p1_peak_rel_max'])*100:.1f}%"
        )
    if rmse_h4_mm > float(reg_bounds["h4_rmse_mm_max"]):
        reg_violations.append(
            f"{prefix}H4 RMSE {rmse_h4_mm:.2f} mm > {float(reg_bounds['h4_rmse_mm_max']):.1f} mm"
        )
    if rmse_h2_mm > float(reg_bounds["h2_rmse_mm_max"]):
        reg_violations.append(
            f"{prefix}H2 RMSE {rmse_h2_mm:.2f} mm > {float(reg_bounds['h2_rmse_mm_max']):.1f} mm"
        )
    if rmse_p1_plat > float(reg_bounds["p1_plateau_rmse_kpa_max"]):
        reg_violations.append(
            f"{prefix}P1 plateau RMSE {rmse_p1_plat:.3f} kPa > "
            f"{float(reg_bounds['p1_plateau_rmse_kpa_max']):.3f} kPa"
        )
    if dvol_abs > float(reg_bounds["mass_conservation_rel_max"]):
        reg_violations.append(
            f"{prefix}max |dV/V0| {dvol_abs:.3e} > {float(reg_bounds['mass_conservation_rel_max']):.3e}"
        )
    if use_pcg and max_pcg_res is not None:
        if (not math.isfinite(max_pcg_res)) or max_pcg_res > float(reg_bounds["pcg_poisson_residual_max"]):
            reg_violations.append(
                f"{prefix}PCG max Poisson residual {max_pcg_res:.3e} > "
                f"{float(reg_bounds['pcg_poisson_residual_max']):.3e}"
            )

    v1_gaps: list[str] = []
    if p1_peak_rel > float(v1_targets["marin_p1_peak_rel"]):
        v1_gaps.append(
            f"{prefix}P1_peak rel error {p1_peak_rel*100:.2f}% > "
            f"V1 {float(v1_targets['marin_p1_peak_rel'])*100:.1f}%"
        )
    if rmse_h4_mm > float(v1_targets["marin_h4_rmse_mm"]):
        v1_gaps.append(
            f"{prefix}H4 RMSE {rmse_h4_mm:.2f} mm > V1 {float(v1_targets['marin_h4_rmse_mm']):.1f} mm"
        )
    if rmse_h2_mm > float(v1_targets["marin_h2_rmse_mm"]):
        v1_gaps.append(
            f"{prefix}H2 RMSE {rmse_h2_mm:.2f} mm > V1 {float(v1_targets['marin_h2_rmse_mm']):.1f} mm"
        )
    if dvol_abs > float(v1_targets["mass_conservation_rel"]):
        v1_gaps.append(
            f"{prefix}max |dV/V0| {dvol_abs:.3e} > V1 {float(v1_targets['mass_conservation_rel']):.3e}"
        )
    if use_pcg and max_pcg_res is not None:
        if (not math.isfinite(max_pcg_res)) or max_pcg_res > float(v1_targets["poisson_residual_max"]):
            v1_gaps.append(
                f"{prefix}PCG residual {max_pcg_res:.3e} > V1 {float(v1_targets['poisson_residual_max']):.3e}"
            )

    return {
        "mode": gate_mode,
        "p1_peak_rel_err": round(p1_peak_rel, 4) if math.isfinite(p1_peak_rel) else p1_peak_rel,
        "regression_bounds": reg_bounds,
        "regression_passed": len(reg_violations) == 0,
        "regression_violations": reg_violations,
        "v1_targets": {
            "marin_p1_peak_rel": v1_targets["marin_p1_peak_rel"],
            "marin_h4_rmse_mm": v1_targets["marin_h4_rmse_mm"],
            "marin_h2_rmse_mm": v1_targets["marin_h2_rmse_mm"],
            "mass_conservation_rel": v1_targets["mass_conservation_rel"],
            "poisson_residual_max": v1_targets["poisson_residual_max"],
        },
        "v1_passed": len(v1_gaps) == 0,
        "v1_gaps": v1_gaps,
    }
