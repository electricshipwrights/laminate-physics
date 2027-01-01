#!/usr/bin/env python3
"""
Build the static WebGL2 HullWave, Hydrofoil & CFD results gallery for `docs/results.html`.

Produces 8 real GPU-computed cases with measured wall-clock solve times (`solveWallS`):
  1. `heavy-seas-foiling`        — 3.0 m Tandem T-Foil Craft in Heavy Oblique JONSWAP Seas (U=3.0 m/s, Hs=100 mm, 10.0 m tank)
  2. `heavy-seas-hullborne`      — 3.0 m Bare Hull-Borne Craft in Same Heavy Oblique Seas (3-DOF A/B pair, 10.0 m tank)
  3. `vp1304-prop-opt`           — VP1304 5-Blade Propeller @grad VLM Optimization & Open-Water Polar (spinning 1.8 mm SDF brick)
  4. `wigley-hullwave`           — Wigley Monohull Kelvin Wake (HullWave steady 2-DOF, warm Metal solve)
  5. `catamaran-hullwave`        — Wigley Catamaran Tunnel Wake (HullWave steady 2-DOF)
  6. `wigley-vof-towing`         — Wigley Monohull Viscous Towing Tank (Seakeeping VOF, 7.0 m wide tank, 4.0 s)
  7. `wigley-seakeeping-regular` — Wigley 2-DOF Seakeeping in Regular Head Waves (VOF, 6.6 m wide tank, 9.5 s)
  8. `wigley-seakeeping-jonswap` — Wigley 6-DOF Seakeeping in Bow-Quartering 3D JONSWAP Sea (beta=135 deg, 10.0 m wide tank, 6.0 s)

Usage:
  python3 scripts/build_docs_results_gallery.py
  python3 scripts/build_docs_results_gallery.py --work-dir /tmp/docs_gallery_work --skip-sim
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

DOCS_DIR = ROOT / "docs"
VIEWER_DIR = DOCS_DIR / "viewer"
DATA_DIR = DOCS_DIR / "results-data"
BRICKS_OUT = DATA_DIR / "bricks"
TRACES_OUT = DATA_DIR / "traces"

CORE_JS_FILES = [
    "shaders.js",
    "sdf_brick.js",
    "trace_6dof.js",
    "raymarch_gl.js",
]


def find_bin(rel_candidates: list[str], env_var: str | None = None) -> Path:
    if env_var and os.environ.get(env_var):
        p = Path(os.environ[env_var])
        if p.is_file():
            return p
    for rel in rel_candidates:
        p = ROOT / rel
        if p.is_file():
            return p
    raise FileNotFoundError(
        f"Could not locate binary in {rel_candidates}. "
        "Run `bazel build -c opt //crates/lamx:lamx //crates/lam-devtools:pack_trace` first."
    )


def run_json_timed(cmd: list[str], cwd: Path = ROOT) -> tuple[dict, float]:
    print("  $", " ".join(cmd), flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=cwd, check=True, capture_output=True, text=True)
    wall_s = time.perf_counter() - t0
    out = proc.stdout.strip()
    start = out.find("{")
    if start < 0:
        raise RuntimeError(f"Expected JSON stdout from {' '.join(cmd)}, got:\n{out[:400]}")
    data = json.loads(out[start:])
    data["_wall_s"] = round(wall_s, 3)
    print(f"    -> finished in {wall_s:.2f}s", flush=True)
    return data, wall_s


def run_cmd(cmd: list[str], cwd: Path = ROOT) -> None:
    print("  $", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


# ============================================================================
# STL Geometry Builders (canonical forward = -x, starboard = +y, up = +z, m)
# ============================================================================

def write_binary_stl(path: Path, tris: list | np.ndarray) -> int:
    arr = np.asarray(tris, dtype=np.float32)
    out = bytearray(b"Laminate Physics Gallery Geometry".ljust(80, b"\x00"))
    out += struct.pack("<I", len(arr))
    for tri in arr:
        v0, v1, v2 = tri[0], tri[1], tri[2]
        n = np.cross(v1 - v0, v2 - v0)
        nl = float(np.linalg.norm(n))
        if nl > 1e-12:
            n = n / nl
        out += struct.pack(
            "<12fH",
            float(n[0]), float(n[1]), float(n[2]),
            float(v0[0]), float(v0[1]), float(v0[2]),
            float(v1[0]), float(v1[1]), float(v1[2]),
            float(v2[0]), float(v2[1]), float(v2[2]),
            0,
        )
    path.write_bytes(out)
    return len(arr)


def read_binary_stl_tris(path: Path, scale: float = 1.0, yaw180: bool = False) -> list:
    data = path.read_bytes()
    ntri = struct.unpack("<I", data[80:84])[0]
    sx = -scale if yaw180 else scale
    sy = -scale if yaw180 else scale
    tris = []
    off = 84
    for _ in range(ntri):
        vals = struct.unpack_from("<12fH", data, off)
        off += 50
        tris.append((
            (vals[3] * sx, vals[4] * sy, vals[5] * scale),
            (vals[6] * sx, vals[7] * sy, vals[8] * scale),
            (vals[9] * sx, vals[10] * sy, vals[11] * scale),
        ))
    return tris


def ensure_outward(tris: list) -> list:
    vol = 0.0
    for v0, v1, v2 in tris:
        a, b, c = np.asarray(v0, dtype=np.float64), np.asarray(v1, dtype=np.float64), np.asarray(v2, dtype=np.float64)
        vol += float(np.dot(a, np.cross(b, c))) / 6.0
    if vol < 0.0:
        return [(v0, v2, v1) for (v0, v1, v2) in tris]
    return tris


def naca00xx_half_t(s: float, tc: float) -> float:
    return 5.0 * tc * (
        0.2969 * math.sqrt(max(s, 0.0))
        - 0.1260 * s
        - 0.3516 * s * s
        + 0.2843 * s ** 3
        - 0.1036 * s ** 4
    )


def make_wigley_stl_tris(L: float = 2.0, B: float = 0.20, T: float = 0.125, F: float = 0.125, nx: int = 65, nz: int = 25) -> list:
    xs = np.linspace(-0.5 * L, 0.5 * L, nx)
    zs = np.linspace(-T, F, nz)
    hb = np.zeros((nx, nz))
    for i, x in enumerate(xs):
        fx = max(0.0, 1.0 - (2.0 * x / L) ** 2)
        for j, z in enumerate(zs):
            fz = 1.0 if z >= 0.0 else max(0.0, 1.0 - (z / T) ** 2)
            hb[i, j] = 0.5 * B * fx * fz
    tris = []
    for side in (1.0, -1.0):
        for i in range(nx - 1):
            for j in range(nz - 1):
                p00 = (xs[i], side * hb[i, j], zs[j])
                p10 = (xs[i + 1], side * hb[i + 1, j], zs[j])
                p11 = (xs[i + 1], side * hb[i + 1, j + 1], zs[j + 1])
                p01 = (xs[i], side * hb[i, j + 1], zs[j + 1])
                if side > 0:
                    tris.append((p00, p11, p10))
                    tris.append((p00, p01, p11))
                else:
                    tris.append((p00, p10, p11))
                    tris.append((p00, p11, p01))
    for i in range(nx - 1):
        p0p = (xs[i], hb[i, -1], F)
        p1p = (xs[i + 1], hb[i + 1, -1], F)
        p1m = (xs[i + 1], -hb[i + 1, -1], F)
        p0m = (xs[i], -hb[i, -1], F)
        tris.append((p0p, p1m, p1p))
        tris.append((p0p, p0m, p1m))
    return ensure_outward(tris)


def make_horiz_foil_tris(x_center: float, z_center: float, chord: float, span: float, tc: float = 0.16, alpha_deg: float = 3.0, n_prof: int = 28, n_span: int = 19) -> list:
    ca, sa = math.cos(math.radians(alpha_deg)), math.sin(math.radians(alpha_deg))
    thetas = np.linspace(0.0, 2.0 * math.pi, n_prof, endpoint=False)
    prof = []
    for th in thetas:
        s = 0.5 * (1.0 + math.cos(th))
        ht = naca00xx_half_t(s, tc) * chord
        z_loc = ht if th < math.pi else -ht
        x_loc = (s - 0.5) * chord
        xr = x_center + x_loc * ca + z_loc * sa
        zr = z_center - x_loc * sa + z_loc * ca
        prof.append((xr, zr))
    ys = np.linspace(-0.5 * span, 0.5 * span, n_span)
    tris = []
    for j in range(n_span - 1):
        for k in range(n_prof):
            kn = (k + 1) % n_prof
            def pt(iy: int, ip: int) -> tuple[float, float, float]:
                y = ys[iy]
                taper = 1.0 - 0.25 * (2.0 * abs(y) / span) ** 2
                x0, z0 = prof[ip]
                return (x_center + (x0 - x_center) * taper, y, z_center + (z0 - z_center) * taper)
            p00, p10, p11, p01 = pt(j, k), pt(j + 1, k), pt(j + 1, kn), pt(j, kn)
            tris.append((p00, p01, p11))
            tris.append((p00, p11, p10))
    for side_idx, flip in [(0, True), (n_span - 1, False)]:
        y = ys[side_idx]
        c = (x_center, y, z_center)
        taper = 1.0 - 0.25 * (2.0 * abs(y) / span) ** 2
        for k in range(n_prof):
            kn = (k + 1) % n_prof
            p0 = (x_center + (prof[k][0] - x_center) * taper, y, z_center + (prof[k][1] - z_center) * taper)
            p1 = (x_center + (prof[kn][0] - x_center) * taper, y, z_center + (prof[kn][1] - z_center) * taper)
            tris.append((c, p0, p1) if flip else (c, p1, p0))
    return ensure_outward(tris)


def make_vert_strut_tris(x_center: float, z_bot: float, z_top: float, chord: float, tc: float = 0.18, n_prof: int = 28, n_z: int = 11) -> list:
    thetas = np.linspace(0.0, 2.0 * math.pi, n_prof, endpoint=False)
    prof = []
    for th in thetas:
        s = 0.5 * (1.0 + math.cos(th))
        ht = naca00xx_half_t(s, tc) * chord
        y_loc = ht if th < math.pi else -ht
        x_loc = x_center + (s - 0.5) * chord
        prof.append((x_loc, y_loc))
    zs = np.linspace(z_bot, z_top, n_z)
    tris = []
    for j in range(n_z - 1):
        for k in range(n_prof):
            kn = (k + 1) % n_prof
            p00 = (prof[k][0], prof[k][1], zs[j])
            p10 = (prof[k][0], prof[k][1], zs[j + 1])
            p11 = (prof[kn][0], prof[kn][1], zs[j + 1])
            p01 = (prof[kn][0], prof[kn][1], zs[j])
            tris.append((p00, p10, p11))
            tris.append((p00, p11, p01))
    for z, flip in [(z_bot, True), (z_top, False)]:
        c = (x_center, 0.0, z)
        for k in range(n_prof):
            kn = (k + 1) % n_prof
            p0 = (prof[k][0], prof[k][1], z)
            p1 = (prof[kn][0], prof[kn][1], z)
            tris.append((c, p1, p0) if flip else (c, p0, p1))
    return ensure_outward(tris)


def make_tfoil_fuselage_canonical_tris() -> list:
    """Watertight torpedo fuselage connecting main T-foil (x=0, z=-0.50) to aft stabilizer (x=+2.20, z=-0.45) in canonical -x forward."""
    n_ax, n_th = 33, 24
    s = np.linspace(0.0, 1.0, n_ax)
    xs = -0.22 + 2.56 * s  # nose at x=-0.22 (-x fwd) -> tail at x=+2.34 (+x aft)
    t_z = np.clip((xs - 0.0) / 2.20, 0.0, 1.0)
    zs = -0.50 + 0.05 * t_z
    r_prof = np.maximum(0.036 * np.sin(math.pi * s) ** 0.55, 0.005)
    ths = np.linspace(0.0, 2.0 * math.pi, n_th, endpoint=False)
    ring = np.zeros((n_ax, n_th, 3), dtype=np.float64)
    for i in range(n_ax):
        for j in range(n_th):
            ring[i, j] = (xs[i], r_prof[i] * math.cos(ths[j]), zs[i] + r_prof[i] * math.sin(ths[j]))
    tris = []
    for i in range(n_ax - 1):
        for j in range(n_th):
            jn = (j + 1) % n_th
            p00, p10, p11, p01 = ring[i, j], ring[i + 1, j], ring[i + 1, jn], ring[i, jn]
            tris.append((p00, p11, p10))
            tris.append((p00, p01, p11))
    c_fwd = (float(xs[0]), 0.0, float(zs[0]))
    c_aft = (float(xs[-1]), 0.0, float(zs[-1]))
    for j in range(n_th):
        jn = (j + 1) % n_th
        tris.append((c_fwd, ring[0, jn], ring[0, j]))
        tris.append((c_aft, ring[-1, j], ring[-1, jn]))
    return ensure_outward(tris)


# ============================================================================
# Packing, Gzip & Trace Export Helpers
# ============================================================================

def gzip_file(src: Path, dst: Path, level: int = 9) -> int:
    dst.parent.mkdir(parents=True, exist_ok=True)
    comp = gzip.compress(src.read_bytes(), compresslevel=level, mtime=0)
    dst.write_bytes(comp)
    return len(comp)


def gzip_bytes(raw: bytes, dst: Path, level: int = 9) -> int:
    dst.parent.mkdir(parents=True, exist_ok=True)
    comp = gzip.compress(raw, compresslevel=level, mtime=0)
    dst.write_bytes(comp)
    return len(comp)


def export_gzipped_brick(src_base: Path, out_name: str, extra_meta: dict | None = None) -> dict:
    src_json = src_base.with_suffix(".json") if src_base.suffix != ".json" else src_base
    stem = src_json.with_suffix("")
    meta = json.loads(src_json.read_text())
    if extra_meta:
        meta.update(extra_meta)
    meta["compression"] = "gzip"
    meta["files"] = {
        "blocks": f"{out_name}.blocks.bin.gz",
        "pool": f"{out_name}.pool.bin.gz",
        "coarse": f"{out_name}.coarse.bin.gz",
    }
    BRICKS_OUT.mkdir(parents=True, exist_ok=True)
    out_json = BRICKS_OUT / f"{out_name}.json"
    out_json.write_text(json.dumps(meta, indent=2) + "\n")

    sizes = {}
    for key, suf in [("blocks", ".blocks.bin"), ("pool", ".pool.bin"), ("coarse", ".coarse.bin")]:
        src_bin = Path(str(stem) + suf)
        dst_gz = BRICKS_OUT / f"{out_name}{suf}.gz"
        sizes[key] = gzip_file(src_bin, dst_gz)
    total_gz = sum(sizes.values()) + out_json.stat().st_size
    return {
        "name": out_name,
        "url": f"results-data/bricks/{out_name}.json",
        "bytes_gz": total_gz,
        "dims": meta["dims"],
        "spacing_mm": round(min(meta["spacing"]) * 1000.0, 2),
        "active_blocks": meta.get("activeBlocks", meta.get("activeBlockCount", 0)),
    }


def euler_zyx_to_quat(roll: float, pitch: float, yaw: float) -> list[float]:
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    return [
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ]


def export_steady_hullwave_trace(
    wave_json_path: Path,
    out_name: str,
    title: str,
    brick_rel_url: str,
    sinkage_m: float,
    pitch_rad: float,
    demihull_offset: float,
    fx_n: float,
    fz_n: float,
    my_nm: float,
) -> dict:
    wmeta = json.loads(wave_json_path.read_text())
    wbin_src = wave_json_path.parent / wmeta["eta_file"]
    TRACES_OUT.mkdir(parents=True, exist_ok=True)
    bin_gz_name = f"{out_name}.waves.bin.gz"
    bin_gz_bytes = gzip_file(wbin_src, TRACES_OUT / bin_gz_name)

    quat = euler_zyx_to_quat(0.0, pitch_rad, 0.0)
    trace = {
        "format": "laminate_6dof_trace_v1",
        "name": title,
        "brick": brick_rel_url,
        "pivot": [0.0, 0.0, 0.0],
        "demihullOffset": demihull_offset,
        "waveGrid": {
            "nx": wmeta["nx"],
            "ny": wmeta["ny"],
            "origin": wmeta["origin"],
            "spacing": wmeta["spacing"],
            "symY": bool(wmeta.get("sym_y", False)),
            "maxAbsEta": float(wmeta.get("max_abs_eta", 0.0)),
            "wavesBin": bin_gz_name,
        },
        "frames": [
            {
                "step": 0,
                "t_s": 0.0,
                "z_ref": 0.0,
                "cg": [0.0, 0.0, sinkage_m],
                "pivot": [0.0, 0.0, 0.0],
                "quat": quat,
                "demihullOffset": demihull_offset,
                "fx_n": fx_n,
                "fz_n": fz_n,
                "my_nm": my_nm,
            }
        ],
    }
    json_path = TRACES_OUT / f"{out_name}.6dof.json"
    json_path.write_text(json.dumps(trace, indent=2) + "\n")
    tank_w = float(wmeta["spacing"][1]) * (int(wmeta["ny"]) - 1)
    return {
        "trace_url": f"results-data/traces/{out_name}.6dof.json",
        "bytes_gz": bin_gz_bytes + json_path.stat().st_size,
        "frames": 1,
        "duration_s": 0.0,
        "wave_grid": [wmeta["nx"], wmeta["ny"]],
        "tank_width_m": round(tank_w, 2),
        "eta_min_mm": round(float(wmeta.get("min_eta", 0.0)) * 1000.0, 1),
        "eta_max_mm": round(float(wmeta.get("max_eta", 0.0)) * 1000.0, 1),
    }


def export_packed_cfd_trace(
    pack_trace_bin: Path,
    snaps_dir: Path,
    out_name: str,
    title: str,
    brick_rel_url: str,
    work_dir: Path,
    table_json_path: Path | None = None,
) -> dict:
    tmp_out = work_dir / "packed" / out_name
    tmp_out.parent.mkdir(parents=True, exist_ok=True)
    run_cmd([
        str(pack_trace_bin),
        str(snaps_dir),
        "-o", str(tmp_out),
        "--brick", brick_rel_url,
        "--name", title,
    ])
    src_json = tmp_out.with_suffix(".6dof.json")
    src_bin = tmp_out.with_suffix(".waves.bin")
    trace = json.loads(src_json.read_text())

    if table_json_path and table_json_path.is_file():
        tbl = json.loads(table_json_path.read_text())
        cols = tbl.get("columns", [])
        rows = tbl.get("rows", [])
        if rows and "t_s" in cols and "fx_n" in cols and "fz_n" in cols:
            it, ifx, ifz = cols.index("t_s"), cols.index("fx_n"), cols.index("fz_n")
            ts = [float(r[it]) for r in rows]
            fxs = [float(r[ifx]) for r in rows]
            fzs = [float(r[ifz]) for r in rows]
            def interp(arr: list[float], t: float) -> float:
                if t <= ts[0]: return arr[0]
                if t >= ts[-1]: return arr[-1]
                for k in range(len(ts) - 1):
                    if ts[k] <= t <= ts[k + 1]:
                        u = (t - ts[k]) / max(ts[k + 1] - ts[k], 1e-12)
                        return arr[k] + u * (arr[k + 1] - arr[k])
                return arr[-1]
            for fr in trace.get("frames", []):
                t = float(fr.get("t_s", 0.0))
                if fr.get("fx_n") is None:
                    fr["fx_n"] = round(interp(fxs, t), 4)
                if fr.get("fz_n") is None:
                    fr["fz_n"] = round(interp(fzs, t), 4)

    TRACES_OUT.mkdir(parents=True, exist_ok=True)
    bin_gz_name = f"{out_name}.waves.bin.gz"
    bin_gz_bytes = gzip_file(src_bin, TRACES_OUT / bin_gz_name)
    if "waveGrid" in trace and trace["waveGrid"]:
        trace["waveGrid"]["wavesBin"] = bin_gz_name

    raw = src_bin.read_bytes()
    vals = np.frombuffer(raw, dtype=np.float32) if raw else np.zeros(1, dtype=np.float32)
    dst_json = TRACES_OUT / f"{out_name}.6dof.json"
    dst_json.write_text(json.dumps(trace, indent=2) + "\n")
    wg = trace.get("waveGrid") or {}
    tank_w = float(wg["spacing"][1]) * (int(wg["ny"]) - 1) if wg else 0.0
    return {
        "trace_url": f"results-data/traces/{out_name}.6dof.json",
        "bytes_gz": bin_gz_bytes + dst_json.stat().st_size,
        "frames": len(trace.get("frames", [])),
        "duration_s": round(float(trace["frames"][-1]["t_s"] - trace["frames"][0]["t_s"]), 3) if len(trace.get("frames", [])) > 1 else 0.0,
        "wave_grid": [wg.get("nx", 0), wg.get("ny", 0)],
        "tank_width_m": round(tank_w, 2),
        "eta_min_mm": round(float(vals.min()) * 1000.0, 1),
        "eta_max_mm": round(float(vals.max()) * 1000.0, 1),
    }


def resample_stretched_eta_canonical(eta_hw: np.ndarray, x_hw: np.ndarray, y_hw: np.ndarray, nx_u: int = 88, ny_u: int = 72) -> tuple[np.ndarray, list[float], list[float]]:
    """Resamples stretched HullWave (+x forward) eta(x_hw, y_hw) onto uniform canonical (-x forward) grid."""
    # Canonical flip: x_c = -x_hw, y_c = -y_hw
    x_src = (-x_hw)[::-1]
    y_src = (-y_hw)[::-1]
    eta_src = eta_hw[::-1, ::-1]
    xu = np.linspace(float(x_src[0]), float(x_src[-1]), nx_u)
    yu = np.linspace(float(y_src[0]), float(y_src[-1]), ny_u)
    # Bilinear interpolation along x then y
    ix = np.clip(np.searchsorted(x_src, xu) - 1, 0, len(x_src) - 2)
    tx = (xu - x_src[ix]) / np.maximum(x_src[ix + 1] - x_src[ix], 1e-12)
    tmp = eta_src[ix, :] * (1.0 - tx[:, None]) + eta_src[ix + 1, :] * tx[:, None]
    iy = np.clip(np.searchsorted(y_src, yu) - 1, 0, len(y_src) - 2)
    ty = (yu - y_src[iy]) / np.maximum(y_src[iy + 1] - y_src[iy], 1e-12)
    out = (tmp[:, iy] * (1.0 - ty[None, :]) + tmp[:, iy + 1] * ty[None, :]).astype(np.float32)
    origin = [float(xu[0]), float(yu[0])]
    spacing = [float((xu[-1] - xu[0]) / (nx_u - 1)), float((yu[-1] - yu[0]) / (ny_u - 1))]
    return out, origin, spacing


def _quat_to_rpy(q) -> tuple[float, float, float]:
    w, x, y, z = [float(v) for v in q]
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


def _make_hullwave_foil_panels_f32(
    chord: float, span: float, nc: int, ns: int,
    z0: float = -0.35, alpha_rad: float = math.radians(4.0),
    x_center: float = 0.0, core_eps: float = 1e-3,
):
    ca, sa = math.cos(alpha_rad), math.sin(alpha_rad)
    y_edges = np.linspace(-0.5 * span, 0.5 * span, ns + 1)
    s_edges = np.linspace(0.0, 1.0, nc + 1)
    ds = np.diff(s_edges)
    s_v = np.zeros(nc + 1)
    s_v[:nc] = s_edges[:nc] + 0.25 * ds
    s_v[nc] = 1.0 + 0.25 * ds[-1]
    s_c = s_edges[:nc] + 0.75 * ds

    def pt(s_f, y):
        xi = (0.5 - s_f) * chord
        return np.array([x_center + xi * ca, y, z0 + xi * sa], dtype=np.float64)

    n_vec = np.array([-sa, 0.0, ca], dtype=np.float64)
    buf = np.zeros((nc * ns, 24), dtype=np.float32)
    te_idx = np.zeros(ns, dtype=np.int32)
    s_ref = 0.0
    for ic in range(nc):
        for isp in range(ns):
            y0, y1 = float(y_edges[isp]), float(y_edges[isp + 1])
            ym = 0.5 * (y0 + y1)
            idx = ic * ns + isp
            buf[idx, 0:3] = pt(s_v[ic], y0)
            buf[idx, 3:6] = pt(s_v[ic], y1)
            buf[idx, 6:9] = pt(s_v[ic + 1], y1)
            buf[idx, 9:12] = pt(s_v[ic + 1], y0)
            buf[idx, 12:15] = pt(s_c[ic], ym)
            buf[idx, 15:18] = n_vec
            area = chord * float(ds[ic]) * abs(y1 - y0)
            s_ref += area
            buf[idx, 18] = area
            buf[idx, 19] = core_eps
            i4 = np.array([0, (ic - 1) * ns + isp if ic > 0 else -1, 1 if ic == nc - 1 else 0, isp], dtype=np.int32)
            buf[idx, 20:24] = i4.view(np.float32)
            if ic == nc - 1:
                te_idx[isp] = idx
    return np.ascontiguousarray(buf), te_idx, s_ref


def _concat_vlm_foils(foils):
    out_panels, out_te, total_s, nb_off, ns_off = [], [], 0.0, 0, 0
    for fi, (panels, te_idx, s_ref) in enumerate(foils):
        p = np.array(panels, dtype=np.float32, copy=True)
        i4 = p[:, 20:24].view(np.int32)
        i4[:, 0] = fi
        has_up = i4[:, 1] >= 0
        i4[has_up, 1] += nb_off
        i4[:, 3] += ns_off
        out_panels.append(p)
        out_te.append(np.asarray(te_idx, dtype=np.int32) + nb_off)
        nb_off += len(p)
        ns_off += len(te_idx)
        total_s += float(s_ref)
    return (
        np.ascontiguousarray(np.vstack(out_panels), dtype=np.float32),
        np.ascontiguousarray(np.concatenate(out_te), dtype=np.int32),
        total_s,
    )


def run_paired_heavy_seas_ab(work: Path, skip_sim: bool) -> dict:
    """Runs paired A/B 3-DOF heavy oblique JONSWAP seas (bare hull-borne vs tandem T-foil) on Metal GPU."""
    rep_path = work / "heavy_seas_ab.report.json"
    if skip_sim and rep_path.is_file():
        return json.loads(rep_path.read_text())

    from lam_cli import find_lam_bin
    from validate_hullwave_m1 import bake_wigley_brick, sigma_nodes_stretched, stretched_nodes
    from validate_hullwave_rk4 import RHO, relaxation_coeff
    from validate_hullwave_surface import MetalSurfaceCoupledSolver, build_metal_surface_lib, make_wigley_tris
    import irregular_sea
    make_hullwave_foil_panels_f32 = _make_hullwave_foil_panels_f32
    concat_vlm_foils = _concat_vlm_foils
    quat_to_rpy = _quat_to_rpy

    cache_dir = work / "hw_surface_lib_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    lib = build_metal_surface_lib(find_lam_bin(), str(cache_dir))
    L_w, B_w, T_w, F_w = 3.0, 0.50, 0.18, 0.25
    brick_w = bake_wigley_brick(L=L_w, B=B_w, T=T_w, F=F_w, fine_spacing=0.010)
    wig_tris = make_wigley_tris(L=L_w, B=B_w, T=T_w, F=F_w, nx=48, nz=18)

    h2 = 1.60
    U2 = 3.0  # Fn = 0.553
    mass_w = RHO * (L_w * B_w * T_w * 4.0 / 9.0)
    Ib_w = np.diag([mass_w * (0.34 * B_w) ** 2, mass_w * (0.25 * L_w) ** 2, mass_w * (0.25 * L_w) ** 2])

    # 10.0 m wide stretched tank (54 x 42 x 9)
    x2 = stretched_nodes(-5.8, 5.2, 0.125, core=(-1.9, 1.9), ratio=1.16)
    y2 = stretched_nodes(-5.0, 5.0, 0.115, core=(-1.0, 1.0), ratio=1.18)
    sig2 = sigma_nodes_stretched(8, 1.14)
    nu2 = relaxation_coeff(x2, y2, nu_max=8.0, xmin=2.2, xmax=2.0, ymin=1.5, ymax=1.5)

    foil_main = make_hullwave_foil_panels_f32(
        chord=0.24, span=1.35, nc=3, ns=8, z0=-0.44, alpha_rad=math.radians(5.0), x_center=0.18,
    )
    foil_aft = make_hullwave_foil_panels_f32(
        chord=0.17, span=0.90, nc=2, ns=6, z0=-0.44, alpha_rad=math.radians(1.8), x_center=-1.10,
    )
    tandem_panels, tandem_te, tandem_sref = concat_vlm_foils([foil_main, foil_aft])

    hs, tp, beta = 0.100, 1.65, 150.0
    sea = irregular_sea.synthesize_jonswap(
        hs=hs, tp=tp, gamma=3.3, beta_deg=beta, h=h2, u_inf=U2,
        k_comp=24, w_lo_over_wp=0.72, w_hi_over_wp=1.65, seed=37, spread_s=4.0,
    )
    dt = 0.025
    n_steps = 200  # 5.0 s simulated
    save_every = 2  # 100 keyframes (dt_frame = 0.05 s)
    z_g = -0.020
    nx_u, ny_u = 88, 72

    results = {
        "grid_dims": [int(len(x2)), int(len(y2)), int(len(sig2))],
        "tank_width_m": round(float(y2[-1] - y2[0]), 2),
        "speed_mps": U2,
        "froude_number": round(U2 / math.sqrt(9.81 * L_w), 3),
        "hs_m": hs,
        "tp_s": tp,
        "beta_deg": beta,
        "dt_s": dt,
        "steps": n_steps,
    }

    for mode_key, with_foil, out_name, title, brick_rel in [
        ("hullborne", False, "heavy_seas_hullborne", "Hull-Borne Craft — Heavy Oblique JONSWAP Seas (3-DOF)", "../bricks/wigley_2m.json"),
        ("foiling", True, "heavy_seas_foiling", "Tandem T-Foil Craft — Same Heavy Oblique JONSWAP Seas (3-DOF, M7 VLM)", "../bricks/wigley_tfoil_2m.json"),
    ]:
        print(f"\n  Running paired heavy-seas A/B: {mode_key} ({n_steps} steps = {n_steps*dt:.1f}s, {len(x2)}x{len(y2)}x{len(sig2)}, width={y2[-1]-y2[0]:.1f}m)...", flush=True)
        s = MetalSurfaceCoupledSolver(
            lib, x2, y2, sig2, h2, nu2, brick_w, wig_tris,
            mass=mass_w, Ib=Ib_w, dof_mode=[1, 1, 0, 0, 0, 1],
            xG0=(0.0, 0.0, z_g), pivot=(0.0, 0.0, z_g),
            rtol=1e-5, max_it=16, use_surface_wls=True, has_hull=True,
        )
        if with_foil:
            s.set_vlm_foil(tandem_panels, tandem_te, n_wake_rows=48, wake_eps=1e-3, vlm_iters=2)
        s.set_jonswap_sea(sea, t_wave=0.0, fade_dur=0.6)
        s.superpose_wave(0.0, 0.0)

        ts0 = time.perf_counter()
        zs, rs, ps, fzs_foil = [], [], [], []
        frames_out = []
        eta_frames = []
        origin_u, spacing_u = [0.0, 0.0], [1.0, 1.0]
        global_max_abs = 0.0
        eta_min_all, eta_max_all = 1e9, -1e9

        for step in range(n_steps):
            t_now = step * dt
            s.step(dt, t_now, U=U2, Udot=0.0, s_frame=U2 * t_now)
            xG, q, _, _ = s.get_state()
            r_ang, p_ang, y_ang = quat_to_rpy(q)
            dz = float(xG[2] - z_g)
            zs.append(dz)
            rs.append(math.degrees(r_ang))
            ps.append(math.degrees(p_ang))
            ftot = s.get_total_fluid_force()
            if with_foil:
                _, ff, _ = s.get_vlm_diag()
                fzs_foil.append(float(ff[2]))
            if step % save_every == 0:
                eta_hw, _ = s.get_fs()
                eta_u, origin_u, spacing_u = resample_stretched_eta_canonical(eta_hw, x2, y2, nx_u, ny_u)
                eta_frames.append(eta_u)
                e_lo, e_hi = float(eta_u.min()), float(eta_u.max())
                eta_min_all = min(eta_min_all, e_lo)
                eta_max_all = max(eta_max_all, e_hi)
                global_max_abs = max(global_max_abs, abs(e_lo), abs(e_hi))
                # Canonical (-x fwd, +y stbd) flip from HullWave (+x fwd): roll -> -roll, pitch -> -pitch
                q_canon = euler_zyx_to_quat(-float(r_ang), -float(p_ang), float(y_ang))
                frames_out.append({
                    "step": step,
                    "t_s": round(t_now, 4),
                    "z_ref": 0.0,
                    "cg": [0.0, 0.0, round(dz, 6)],
                    "pivot": [0.0, 0.0, 0.0],
                    "quat": [round(v, 6) for v in q_canon],
                    "demihullOffset": 0.0,
                    "fx_n": round(-float(ftot[0]), 3),
                    "fz_n": round(float(ftot[2]), 3),
                    "my_nm": round(-float(ftot[4]), 3),
                })
                if step % 40 == 0:
                    print(f"    [{mode_key:9s}] step {step:3d}/{n_steps} t={t_now:.2f}s ({time.perf_counter()-ts0:.1f}s) z={dz*1e3:+.1f}mm pitch={math.degrees(-p_ang):+.1f}deg roll={math.degrees(-r_ang):+.1f}deg", flush=True)
        wall_s = time.perf_counter() - ts0
        s.close()

        packed = np.concatenate([e.ravel() for e in eta_frames]).astype(np.float32).tobytes()
        TRACES_OUT.mkdir(parents=True, exist_ok=True)
        bin_gz_name = f"{out_name}.waves.bin.gz"
        bin_gz_bytes = gzip_bytes(packed, TRACES_OUT / bin_gz_name)
        trace_doc = {
            "format": "laminate_6dof_trace_v1",
            "name": title,
            "brick": brick_rel,
            "pivot": [0.0, 0.0, 0.0],
            "demihullOffset": 0.0,
            "waveGrid": {
                "nx": nx_u,
                "ny": ny_u,
                "origin": origin_u,
                "spacing": spacing_u,
                "symY": False,
                "maxAbsEta": float(global_max_abs),
                "wavesBin": bin_gz_name,
            },
            "frames": frames_out,
        }
        json_path = TRACES_OUT / f"{out_name}.6dof.json"
        json_path.write_text(json.dumps(trace_doc, indent=2) + "\n")

        sl = slice(n_steps // 4, None)
        zs_a, rs_a, ps_a = np.array(zs), np.array(rs), np.array(ps)
        results[mode_key] = {
            "wall_s": round(wall_s, 2),
            "trace_url": f"results-data/traces/{out_name}.6dof.json",
            "bytes_gz": bin_gz_bytes + json_path.stat().st_size,
            "frames": len(frames_out),
            "duration_s": round(float(frames_out[-1]["t_s"] - frames_out[0]["t_s"]), 2),
            "wave_grid": [nx_u, ny_u],
            "tank_width_m": round(float(spacing_u[1] * (ny_u - 1)), 2),
            "eta_min_mm": round(eta_min_all * 1000.0, 1),
            "eta_max_mm": round(eta_max_all * 1000.0, 1),
            "mean_z_mm": round(float(np.mean(zs_a[sl])) * 1000.0, 1),
            "hs_z_mm": round(4.0 * float(np.std(zs_a[sl])) * 1000.0, 1),
            "z_min_mm": round(float(zs_a.min()) * 1000.0, 1),
            "z_max_mm": round(float(zs_a.max()) * 1000.0, 1),
            "hs_pitch_deg": round(4.0 * float(np.std(ps_a[sl])), 2),
            "pitch_min_deg": round(float((-ps_a).min()), 1),
            "pitch_max_deg": round(float((-ps_a).max()), 1),
            "hs_roll_deg": round(4.0 * float(np.std(rs_a[sl])), 2),
            "roll_min_deg": round(float((-rs_a).min()), 1),
            "roll_max_deg": round(float((-rs_a).max()), 1),
            "mean_fz_foil_n": round(float(np.mean(fzs_foil[sl])), 1) if fzs_foil else 0.0,
        }
        print(f"    DONE {mode_key} in {wall_s:.1f}s -> Hs_z={results[mode_key]['hs_z_mm']}mm, Hs_pitch={results[mode_key]['hs_pitch_deg']}deg, Hs_roll={results[mode_key]['hs_roll_deg']}deg, mean_z={results[mode_key]['mean_z_mm']:+.1f}mm", flush=True)

    rep_path.write_text(json.dumps(results, indent=2) + "\n")
    return results


def sync_viewer_modules() -> None:
    VIEWER_DIR.mkdir(parents=True, exist_ok=True)
    src_dir = ROOT / "web" / "sdf-raymarch" / "src"
    for name in CORE_JS_FILES:
        shutil.copy2(src_dir / name, VIEWER_DIR / name)
    print(f"Synced {len(CORE_JS_FILES)} WebGL2 modules -> {VIEWER_DIR.relative_to(ROOT)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", type=Path, default=Path("/tmp/docs_gallery_work"))
    ap.add_argument("--skip-sim", action="store_true", help="Reuse cached simulation outputs in --work-dir if present")
    args = ap.parse_args()

    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)

    lamx = find_bin(["bazel-bin/crates/lamx/lamx"], "LAMX_BIN")
    pack_trace = find_bin(["bazel-bin/crates/lam-devtools/pack_trace"], "PACK_TRACE_BIN")

    sync_viewer_modules()

    # 1. Bake visible tandem T-foil craft, bare 2m Wigley, and fuselage-connected 3-surface T-foil
    w2_stl = work / "wigley_2m.stl"
    wt_stl = work / "wigley_tfoil_2m.stl"
    tf_stl = work / "tfoil_canon_fuselage.stl"
    w2_brick = work / "wigley_2m"
    wt_brick = work / "wigley_tfoil_2m"
    tf_brick = work / "tfoil_c"

    if not args.skip_sim or not w2_brick.with_suffix(".json").is_file():
        hull_tris = make_wigley_stl_tris()
        write_binary_stl(w2_stl, hull_tris)
        run_json_timed([str(lamx), "--json", "sdf", "bake", str(w2_stl), "--h-fine", "0.008", "--sym-y", "-o", str(w2_brick)])
    if not args.skip_sim or not wt_brick.with_suffix(".json").is_file():
        hull_tris = make_wigley_stl_tris()
        foiling_tris = (
            hull_tris
            + make_horiz_foil_tris(x_center=-0.12, z_center=-0.30, chord=0.15, span=0.76, tc=0.16, alpha_deg=3.5)
            + make_vert_strut_tris(x_center=-0.12, z_bot=-0.30, z_top=-0.06, chord=0.13, tc=0.18)
            + make_horiz_foil_tris(x_center=+0.76, z_center=-0.30, chord=0.11, span=0.52, tc=0.18, alpha_deg=1.0)
            + make_vert_strut_tris(x_center=+0.76, z_bot=-0.30, z_top=-0.03, chord=0.10, tc=0.20)
        )
        write_binary_stl(wt_stl, foiling_tris)
        run_json_timed([str(lamx), "--json", "sdf", "bake", str(wt_stl), "--h-fine", "0.008", "--sym-y", "-o", str(wt_brick)])
    if not args.skip_sim or not tf_brick.with_suffix(".json").is_file():
        tf_tris = read_binary_stl_tris(ROOT / "validation/cad/hydrofoil_tfoil_grad_opt.stl", scale=0.001, yaw180=True)
        tf_tris = tf_tris + make_tfoil_fuselage_canonical_tris()
        write_binary_stl(tf_stl, tf_tris)
        run_json_timed([str(lamx), "--json", "sdf", "bake", str(tf_stl), "--h-fine", "0.011", "--sym-y", "-o", str(tf_brick)])

    # 2. Run simulations with exact wall-clock timing
    def run_or_load(report_name: str, cmd: list[str]) -> dict:
        rep_path = work / f"{report_name}.report.json"
        if args.skip_sim and rep_path.is_file():
            return json.loads(rep_path.read_text())
        res, _ = run_json_timed(cmd)
        rep_path.write_text(json.dumps(res, indent=2) + "\n")
        return res

    wigley_brick_src = ROOT / "validation/bricks/wigley_kajitani.json"
    cat_brick_src = ROOT / "validation/bricks/wigley_catamaran.json"

    print("\n[1-2/8] Paired heavy-seas A/B: Bare Hull-Borne vs Tandem T-Foil Craft (8.4 m wide tank)...", flush=True)
    r_ab = run_paired_heavy_seas_ab(work, args.skip_sim)

    print("\n[3/8] InterFoam 3D VOF CFD: 3-surface @grad T-foil + fuselage (U = 4.5 m/s, 8.3 m wide tank)...", flush=True)
    r_tfoil_if = run_or_load("c3_tfoil_if", [
        str(lamx), "--json", "interfoam", "tank",
        "--brick", str(tf_brick.with_suffix(".json")),
        "--stretched", "--turbulence", "sst", "--speed", "4.5", "--dx", "0.065", "--dt", "0.0040",
        "--steps", "280", "--frame-every", "7",
        "-o", str(work / "tfoil_if_table.json"),
        "--snapshots-dir", str(work / "tfoil_if_snaps"),
    ])

    print("\n[4/8] HullWave steady: Wigley monohull (Fn = 0.36, 2-DOF)...", flush=True)
    r_wigley_hw = run_or_load("c4_wigley_hw", [
        str(lamx), "--json", "hullwave", "steady", str(wigley_brick_src),
        "--speed", "1.73", "--free-2dof", "--cells-per-len", "28", "--nz", "8",
        "--yaw180", "--wave-out", str(work / "c4_wigley_hw"),
    ])

    print("\n[5/8] HullWave steady: Wigley catamaran tunnel wake (S/L = 0.30, Fn = 0.43)...", flush=True)
    r_cat_hw = run_or_load("c5_cat_hw", [
        str(lamx), "--json", "hullwave", "steady", str(cat_brick_src),
        "--speed", "1.80", "--demihull-offset", "0.27", "--free-2dof",
        "--cells-per-len", "24", "--nz", "8", "--yaw180",
        "--wave-out", str(work / "c5_cat_hw"),
    ])

    print("\n[6/8] Wide VOF CFD towing tank: Wigley 2-DOF calm water (ny=44 -> 7.0 m wide, 800 steps)...", flush=True)
    r_wigley_vof = run_or_load("c6_wigley_vof_wide", [
        str(lamx), "--json", "seakeeping", "tank",
        "--brick", str(wigley_brick_src),
        "--stretched", "--free-heave-pitch", "--speed", "1.73", "--wave-amp", "0.0",
        "--nx", "72", "--ny", "44", "--nz", "24",
        "--steps", "800", "--frame-every", "10",
        "--snapshots-dir", str(work / "wigley_vof_wide"),
    ])

    print("\n[7/8] Wide VOF Seakeeping: Wigley 2-DOF in regular head waves (ny=40 -> 6.6 m wide, 1920 steps)...", flush=True)
    r_wigley_sk_reg = run_or_load("c7_wigley_sk_reg_wide", [
        str(lamx), "--json", "seakeeping", "tank",
        "--brick", str(wigley_brick_src),
        "--stretched", "--free-heave-pitch", "--speed", "1.1",
        "--wave-amp", "0.045", "--wave-len", "2.8",
        "--nx", "64", "--ny", "40", "--nz", "24",
        "--steps", "1920", "--frame-every", "20",
        "--snapshots-dir", str(work / "wigley_sk_reg_wide"),
    ])

    print("\n[8/8] Wide VOF Seakeeping: Wigley 2-DOF in 3D JONSWAP sea (ny=40 -> 6.6 m wide, 1280 steps)...", flush=True)
    r_wigley_sk_irreg = run_or_load("c8_wigley_sk_jonswap_wide", [
        str(lamx), "--json", "seakeeping", "tank",
        "--brick", str(wigley_brick_src),
        "--stretched", "--free-heave-pitch", "--speed", "1.1",
        "--hs", "0.09", "--tp", "1.4", "--spread-deg", "20",
        "--nx", "64", "--ny", "40", "--nz", "24",
        "--steps", "1280", "--frame-every", "16",
        "--snapshots-dir", str(work / "wigley_sk_jonswap_wide"),
    ])

    # 3. Export gzipped bricks (clean old unused bricks)
    if BRICKS_OUT.exists():
        for old in BRICKS_OUT.glob("foiling_craft.*"):
            old.unlink()
    if TRACES_OUT.exists():
        for pat in ("foiling_craft_hullwave.*", "tfoil_seakeeping_waves.*"):
            for old in TRACES_OUT.glob(pat):
                old.unlink()

    print("\nPacking gzipped Format-v2 SDF bricks...", flush=True)
    bricks = {
        "wigley_2m": export_gzipped_brick(
            w2_brick,
            "wigley_2m",
            extra_meta={
                "frame": {"forward": "-x", "starboard": "+y", "up": "+z", "units": "m"},
                "reference": {"name": "wigley_2m", "L_m": 2.0, "B_m": 0.20, "T_m": 0.125, "note": "2.0 m bare Wigley monohull (hull-borne baseline for paired heavy-seas A/B)"},
            },
        ),
        "wigley_tfoil_2m": export_gzipped_brick(
            wt_brick,
            "wigley_tfoil_2m",
            extra_meta={
                "frame": {"forward": "-x", "starboard": "+y", "up": "+z", "units": "m"},
                "reference": {"name": "wigley_tfoil_2m", "L_m": 2.0, "B_m": 0.76, "T_m": 0.31, "note": "2.0 m Wigley hull fitted with twin surface-piercing struts + submerged 0.76 m main T-foil and 0.52 m aft stabilizer"},
            },
        ),
        "tfoil_grad_opt": export_gzipped_brick(
            tf_brick,
            "tfoil_grad_opt",
            extra_meta={
                "frame": {"forward": "-x", "starboard": "+y", "up": "+z", "units": "m"},
                "reference": {"name": "hydrofoil_tfoil_grad_opt", "L_m": 2.56, "B_m": 1.80, "T_m": 0.511, "note": "3-surface @grad-optimized T-foil craft with streamlined torpedo fuselage fairing"},
            },
        ),
        "wigley_kajitani": export_gzipped_brick(wigley_brick_src, "wigley_kajitani"),
        "wigley_catamaran": export_gzipped_brick(cat_brick_src, "wigley_catamaran"),
    }

    # 4. Pack & gzip traces
    print("Packing & gzipping wave/6DOF traces...", flush=True)
    t_tfoil_if = export_packed_cfd_trace(
        pack_trace, work / "tfoil_if_snaps", "tfoil_interfoam",
        "3-Surface T-Foil Craft — InterFoam VOF CFD (U = 4.5 m/s)",
        "../bricks/tfoil_grad_opt.json", work, work / "tfoil_if_table.json",
    )
    t_wigley_hw = export_steady_hullwave_trace(
        work / "c4_wigley_hw.wave.json", "wigley_hullwave",
        "Wigley Monohull — HullWave Steady 2-DOF (Fn = 0.36)",
        "../bricks/wigley_kajitani.json",
        sinkage_m=float(r_wigley_hw["sinkage_m"]),
        pitch_rad=-float(r_wigley_hw["trim_rad"]),
        demihull_offset=0.0,
        fx_n=float(r_wigley_hw["wave_drag_n"]),
        fz_n=float(r_wigley_hw["fz_n"]),
        my_nm=float(r_wigley_hw["my_nm"]),
    )
    t_cat_hw = export_steady_hullwave_trace(
        work / "c5_cat_hw.wave.json", "catamaran_hullwave",
        "Wigley Catamaran — HullWave Steady Tunnel Wake (Fn = 0.43)",
        "../bricks/wigley_catamaran.json",
        sinkage_m=float(r_cat_hw["sinkage_m"]),
        pitch_rad=-float(r_cat_hw["trim_rad"]),
        demihull_offset=0.27,
        fx_n=float(r_cat_hw["wave_drag_n"]),
        fz_n=float(r_cat_hw["fz_n"]),
        my_nm=float(r_cat_hw["my_nm"]),
    )
    t_wigley_vof = export_packed_cfd_trace(
        pack_trace, work / "wigley_vof_wide", "wigley_vof_towing",
        "Wigley Monohull — Wide Two-Phase VOF Towing Tank (Fn = 0.36)",
        "../bricks/wigley_kajitani.json", work,
    )
    t_wigley_sk_reg = export_packed_cfd_trace(
        pack_trace, work / "wigley_sk_reg_wide", "wigley_seakeeping_regular",
        "Wigley Monohull — Wide 2-DOF VOF Seakeeping in Head Waves",
        "../bricks/wigley_kajitani.json", work,
    )
    t_wigley_sk_irreg = export_packed_cfd_trace(
        pack_trace, work / "wigley_sk_jonswap_wide", "wigley_seakeeping_jonswap",
        "Wigley Monohull — Wide 2-DOF VOF Seakeeping in 3D JONSWAP Sea",
        "../bricks/wigley_kajitani.json", work,
    )

    def motion_range(out_name: str) -> tuple[float, float, float, float]:
        tr = json.loads((TRACES_OUT / f"{out_name}.6dof.json").read_text())
        heaves = [float(f["cg"][2]) * 1000.0 for f in tr["frames"]]
        pitches = []
        for f in tr["frames"]:
            w, x, y, z = f["quat"]
            sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
            pitches.append(math.degrees(math.asin(sinp)))
        return (min(heaves), max(heaves), min(pitches), max(pitches))

    reg_h0, reg_h1, reg_p0, reg_p1 = motion_range("wigley_seakeeping_regular")
    irr_h0, irr_h1, irr_p0, irr_p1 = motion_range("wigley_seakeeping_jonswap")
    vof_h0, vof_h1, vof_p0, vof_p1 = motion_range("wigley_vof_towing")

    ab_h = r_ab["hullborne"]
    ab_f = r_ab["foiling"]
    heave_red = (1.0 - ab_f["hs_z_mm"] / max(ab_h["hs_z_mm"], 1e-6)) * 100.0
    pitch_red = (1.0 - ab_f["hs_pitch_deg"] / max(ab_h["hs_pitch_deg"], 1e-6)) * 100.0
    roll_red = (1.0 - ab_f["hs_roll_deg"] / max(ab_h["hs_roll_deg"], 1e-6)) * 100.0
    dz_lift = ab_f["mean_z_mm"] - ab_h["mean_z_mm"]

    cases = [
        {
            "id": "heavy-seas-foiling",
            "title": "Tandem T-Foil Craft in Heavy Seas (3-DOF vs Hull-Borne)",
            "shortTitle": "T-Foil in Heavy Seas",
            "category": "foils",
            "categoryLabel": "Hydrofoils · A/B",
            "solver": "HullWave M6 WLS + M7 VLM",
            "kind": "transient",
            "brickId": "wigley_tfoil_2m",
            "brickUrl": bricks["wigley_tfoil_2m"]["url"],
            "traceUrl": ab_f["trace_url"],
            "bytesGz": ab_f["bytes_gz"],
            "solveWallS": ab_f["wall_s"],
            "simDurationS": ab_f["duration_s"],
            "tankWidthM": ab_f["tank_width_m"],
            "compareWith": "heavy-seas-hullborne",
            "compareLabel": "Compare: Hull-Borne in Same Sea ⇄",
            "defaultCamera": {"azimuthDeg": -128, "elevationDeg": 18, "distanceScale": 1.65, "cameraMode": "rest"},
            "defaultWaveScale": 1.0,
            "defaultPlotSeries": "attitude",
            "summary": f"2.0 m Wigley hull fitted with visible twin struts, a 0.76 m submerged main T-foil, and a 0.52 m aft stabilizer advancing at U = {r_ab['speed_mps']:.1f} m/s through heavy 24-component oblique JONSWAP seas (Hs = {r_ab['hs_m']*1000:.0f} mm, β = {r_ab['beta_deg']:.0f}°) with live two-way M7 VLM coupling. Compared to the bare hull-borne boat in the exact same waves, the foils lift the hull {dz_lift:+.1f} mm and cut heave by {heave_red:.0f}%, pitch by {pitch_red:.0f}%, and roll by {roll_red:.0f}%.",
            "reproCommand": "LAM_HW_SEAKEEPING_TESTS=9 lamx validate run hullwave_seakeeping --bench-gpu",
            "metrics": [
                {"label": "Heavy sea state", "value": f"JONSWAP Hs = {r_ab['hs_m']*1000:.0f} mm, Tp = {r_ab['tp_s']:.2f} s, β = {r_ab['beta_deg']:.0f}°"},
                {"label": "Foil lift & ride height", "value": f"{ab_f['mean_fz_foil_n']:+.1f} N lift · {dz_lift:+.1f} mm vs hull-borne"},
                {"label": "Heave Hs (vs bare)", "value": f"{ab_f['hs_z_mm']:.1f} mm ({-heave_red:+.0f}% vs {ab_h['hs_z_mm']:.1f} mm)"},
                {"label": "Pitch Hs (vs bare)", "value": f"{ab_f['hs_pitch_deg']:.2f}° ({-pitch_red:+.0f}% vs {ab_h['hs_pitch_deg']:.2f}°)"},
                {"label": "Roll Hs (vs bare)", "value": f"{ab_f['hs_roll_deg']:.2f}° ({-roll_red:+.0f}% vs {ab_h['hs_roll_deg']:.2f}°)"},
                {"label": "Tank / duration", "value": f"{ab_f['tank_width_m']:.1f} m wide · {ab_f['frames']}f · {ab_f['duration_s']:.2f} s"},
            ],
            "tableRow": {
                "geometry": "2.0 m hull + tandem T-foils (0.76 m span)",
                "regime": f"U = {r_ab['speed_mps']:.1f} m/s, heavy JONSWAP Hs = {r_ab['hs_m']*1000:.0f} mm",
                "keyResult": f"Lift {dz_lift:+.0f} mm; pitch {-pitch_red:+.0f}%, roll {-roll_red:+.0f}%",
                "grid": f"{'×'.join(map(str, r_ab['grid_dims']))}, {ab_f['tank_width_m']:.1f} m wide",
            },
        },
        {
            "id": "heavy-seas-hullborne",
            "title": "Hull-Borne Craft in Same Heavy Seas (3-DOF Baseline)",
            "shortTitle": "Hull-Borne Heavy Seas",
            "category": "foils",
            "categoryLabel": "Hull-Borne · A/B",
            "solver": "HullWave M6 WLS",
            "kind": "transient",
            "brickId": "wigley_2m",
            "brickUrl": bricks["wigley_2m"]["url"],
            "traceUrl": ab_h["trace_url"],
            "bytesGz": ab_h["bytes_gz"],
            "solveWallS": ab_h["wall_s"],
            "simDurationS": ab_h["duration_s"],
            "tankWidthM": ab_h["tank_width_m"],
            "compareWith": "heavy-seas-foiling",
            "compareLabel": "Compare: Tandem T-Foil in Same Sea ⇄",
            "defaultCamera": {"azimuthDeg": -128, "elevationDeg": 18, "distanceScale": 1.65, "cameraMode": "rest"},
            "defaultWaveScale": 1.0,
            "defaultPlotSeries": "attitude",
            "summary": f"Identical bare 2.0 m Wigley monohull (no foils) advancing at U = {r_ab['speed_mps']:.1f} m/s through the exact same heavy 24-component oblique JONSWAP wave realization (Hs = {r_ab['hs_m']*1000:.0f} mm, β = {r_ab['beta_deg']:.0f}°). Use the Compare button above to flip directly to the Tandem T-Foil Craft at the exact same timestamp and camera angle.",
            "reproCommand": "LAM_HW_SEAKEEPING_TESTS=9 lamx validate run hullwave_seakeeping --bench-gpu",
            "metrics": [
                {"label": "Heavy sea state", "value": f"JONSWAP Hs = {r_ab['hs_m']*1000:.0f} mm, Tp = {r_ab['tp_s']:.2f} s, β = {r_ab['beta_deg']:.0f}°"},
                {"label": "Mean heave", "value": f"{ab_h['mean_z_mm']:+.1f} mm (range {ab_h['z_min_mm']:+.1f}..{ab_h['z_max_mm']:+.1f} mm)"},
                {"label": "Heave Hs", "value": f"{ab_h['hs_z_mm']:.1f} mm"},
                {"label": "Pitch Hs / range", "value": f"{ab_h['hs_pitch_deg']:.2f}° ({ab_h['pitch_min_deg']:+.1f}°..{ab_h['pitch_max_deg']:+.1f}°)"},
                {"label": "Roll Hs / range", "value": f"{ab_h['hs_roll_deg']:.2f}° ({ab_h['roll_min_deg']:+.1f}°..{ab_h['roll_max_deg']:+.1f}°)"},
                {"label": "Tank / duration", "value": f"{ab_h['tank_width_m']:.1f} m wide · {ab_h['frames']}f · {ab_h['duration_s']:.2f} s"},
            ],
            "tableRow": {
                "geometry": "2.0 m bare Wigley hull (no foils)",
                "regime": f"U = {r_ab['speed_mps']:.1f} m/s, heavy JONSWAP Hs = {r_ab['hs_m']*1000:.0f} mm",
                "keyResult": f"Hs_z {ab_h['hs_z_mm']:.0f} mm, pitch {ab_h['hs_pitch_deg']:.1f}°, roll {ab_h['hs_roll_deg']:.1f}°",
                "grid": f"{'×'.join(map(str, r_ab['grid_dims']))}, {ab_h['tank_width_m']:.1f} m wide",
            },
        },
        {
            "id": "tfoil-interfoam",
            "title": "3-Surface @grad T-Foil Craft (InterFoam Two-Phase VOF CFD)",
            "shortTitle": "3-Surface T-Foil CFD",
            "category": "foils",
            "categoryLabel": "Hydrofoils + CFD",
            "solver": "lamx interfoam tank",
            "kind": "transient",
            "brickId": "tfoil_grad_opt",
            "brickUrl": bricks["tfoil_grad_opt"]["url"],
            "traceUrl": t_tfoil_if["trace_url"],
            "bytesGz": t_tfoil_if["bytes_gz"],
            "solveWallS": float(r_tfoil_if.get("_wall_s", 0.0)),
            "simDurationS": t_tfoil_if["duration_s"],
            "tankWidthM": t_tfoil_if["tank_width_m"],
            "defaultCamera": {"azimuthDeg": -132, "elevationDeg": 16, "distanceScale": 1.45, "cameraMode": "rest"},
            "defaultWaveScale": 1.5,
            "defaultPlotSeries": "forces",
            "summary": "Time-stepped 3D two-phase viscous CFD (sharp GCIBM + k-ω SST + MYC-PLIC) on the 3-surface @grad-optimized T-foil craft (1.80 m swept main foil, streamlined torpedo fuselage, aft stabilizer, and surface-piercing vertical strut) at U = 4.5 m/s in an 8.3 m wide tank. Orbit underwater or click Under Keel to view the foils beneath Snell's window.",
            "reproCommand": "lamx interfoam tank --brick tfoil_grad_opt.json --stretched --turbulence sst --speed 4.5 --dx 0.065 --dt 0.0040 --steps 280 --frame-every 7 --snapshots-dir snaps",
            "metrics": [
                {"label": "Speed / grid", "value": f"4.50 m/s · {'×'.join(map(str, r_tfoil_if['summary']['dims']))} stretched"},
                {"label": "Total drag Fx", "value": f"{r_tfoil_if['summary']['final_fx_n']:.1f} N"},
                {"label": "Vertical Fz", "value": f"{r_tfoil_if['summary']['final_fz_n']:.1f} N"},
                {"label": "Courant / vol drift", "value": f"Co {r_tfoil_if['summary']['max_courant']:.2f} · {r_tfoil_if['summary']['vol_drift_pct']:.4f}%"},
                {"label": "Tank / duration", "value": f"{t_tfoil_if['tank_width_m']:.1f} m wide · {t_tfoil_if['frames']}f · {t_tfoil_if['duration_s']:.2f} s"},
                {"label": "Free surface η", "value": f"{t_tfoil_if['eta_min_mm']:+.1f} to {t_tfoil_if['eta_max_mm']:+.1f} mm"},
            ],
            "tableRow": {
                "geometry": "3-surface T-foil + fuselage (1.80 m span)",
                "regime": "U = 4.5 m/s, k-ω SST + MYC-PLIC",
                "keyResult": f"Fx = {r_tfoil_if['summary']['final_fx_n']:.1f} N, Fz = {r_tfoil_if['summary']['final_fz_n']:.1f} N",
                "grid": f"{'×'.join(map(str, r_tfoil_if['summary']['dims']))}, {t_tfoil_if['tank_width_m']:.1f} m wide",
            },
        },
        {
            "id": "wigley-hullwave",
            "title": "Wigley Monohull Kelvin Wake",
            "shortTitle": "Wigley Kelvin Wake",
            "category": "hullwave",
            "categoryLabel": "HullWave",
            "solver": "lamx hullwave steady",
            "kind": "steady",
            "brickId": "wigley_kajitani",
            "brickUrl": bricks["wigley_kajitani"]["url"],
            "traceUrl": t_wigley_hw["trace_url"],
            "bytesGz": t_wigley_hw["bytes_gz"],
            "solveWallS": float(r_wigley_hw.get("_wall_s", 0.0)),
            "simDurationS": 0.0,
            "tankWidthM": t_wigley_hw["tank_width_m"],
            "defaultCamera": {"azimuthDeg": -132, "elevationDeg": 24, "distanceScale": 1.65, "cameraMode": "rest"},
            "defaultWaveScale": 1.0,
            "defaultPlotSeries": "forces",
            "summary": "Steady nonlinear sigma-grid potential flow with free 2-DOF sinkage and trim on the ITTC Kajitani Wigley monohull (L = 2.5 m, Fn = 0.36). Compare directly with the wide two-phase VOF towing-tank case at the same speed.",
            "reproCommand": "lamx hullwave steady validation/bricks/wigley_kajitani.json --speed 1.73 --free-2dof --cells-per-len 28 --nz 8 --yaw180 --wave-out wigley_hw",
            "metrics": [
                {"label": "Speed / Fn", "value": f"{r_wigley_hw['speed_mps']:.2f} m/s (Fn {r_wigley_hw['froude_number']:.3f})"},
                {"label": "Wave drag Rw", "value": f"{r_wigley_hw['wave_drag_n']:.2f} N"},
                {"label": "2-DOF squat / trim", "value": f"{r_wigley_hw['sinkage_m']*1000:+.1f} mm / {-r_wigley_hw['trim_deg']:+.2f}°"},
                {"label": "Free surface η", "value": f"{t_wigley_hw['eta_min_mm']:+.1f} to {t_wigley_hw['eta_max_mm']:+.1f} mm"},
                {"label": "Convergence", "value": f"{r_wigley_hw['diagnostics']['total_iters']} iters (RMS {r_wigley_hw['diagnostics']['rms_m']:.1e} m)"},
            ],
            "tableRow": {
                "geometry": "Wigley monohull (L = 2.50 m)",
                "regime": f"U = 1.73 m/s, Fn = {r_wigley_hw['froude_number']:.2f}, 2-DOF",
                "keyResult": f"Rw = {r_wigley_hw['wave_drag_n']:.2f} N, squat {r_wigley_hw['sinkage_m']*1000:+.1f} mm",
                "grid": f"{t_wigley_hw['wave_grid'][0]}×{t_wigley_hw['wave_grid'][1]}×8 σ-grid",
            },
        },
        {
            "id": "catamaran-hullwave",
            "title": "Wigley Catamaran Tunnel Interference",
            "shortTitle": "Catamaran Tunnel Wake",
            "category": "hullwave",
            "categoryLabel": "HullWave",
            "solver": "lamx hullwave steady",
            "kind": "steady",
            "brickId": "wigley_catamaran",
            "brickUrl": bricks["wigley_catamaran"]["url"],
            "traceUrl": t_cat_hw["trace_url"],
            "bytesGz": t_cat_hw["bytes_gz"],
            "solveWallS": float(r_cat_hw.get("_wall_s", 0.0)),
            "simDurationS": 0.0,
            "tankWidthM": t_cat_hw["tank_width_m"],
            "defaultCamera": {"azimuthDeg": -128, "elevationDeg": 27, "distanceScale": 1.75, "cameraMode": "rest"},
            "defaultWaveScale": 1.0,
            "defaultPlotSeries": "forces",
            "summary": "Twin Wigley demihulls (Insel & Molland C2, L = 1.8 m, spacing S/L = 0.30, demihull offset 0.27 m) at Fn = 0.43. Constructive wave interference builds a steep 88 mm peak-to-trough crest inside the tunnel.",
            "reproCommand": "lamx hullwave steady validation/bricks/wigley_catamaran.json --speed 1.80 --demihull-offset 0.27 --free-2dof --cells-per-len 24 --nz 8 --yaw180 --wave-out cat_hw",
            "metrics": [
                {"label": "Speed / Fn", "value": f"{r_cat_hw['speed_mps']:.2f} m/s (Fn {r_cat_hw['froude_number']:.3f})"},
                {"label": "Spacing S/L", "value": "0.30 (s/2 = 0.27 m)"},
                {"label": "Wave drag Rw", "value": f"{r_cat_hw['wave_drag_n']:.2f} N"},
                {"label": "2-DOF squat / trim", "value": f"{r_cat_hw['sinkage_m']*1000:+.1f} mm / {-r_cat_hw['trim_deg']:+.2f}°"},
                {"label": "Free surface η", "value": f"{t_cat_hw['eta_min_mm']:+.1f} to {t_cat_hw['eta_max_mm']:+.1f} mm"},
            ],
            "tableRow": {
                "geometry": "Wigley catamaran (L = 1.80 m, S/L = 0.30)",
                "regime": f"U = 1.80 m/s, Fn = {r_cat_hw['froude_number']:.2f}, 2-DOF",
                "keyResult": f"Rw = {r_cat_hw['wave_drag_n']:.2f} N, η up to {t_cat_hw['eta_max_mm']:+.1f} mm",
                "grid": f"{t_cat_hw['wave_grid'][0]}×{t_cat_hw['wave_grid'][1]}×8 σ-grid",
            },
        },
        {
            "id": "wigley-vof-towing",
            "title": "Wigley Monohull Viscous Towing Tank (Wide Two-Phase VOF)",
            "shortTitle": "Wigley VOF Towing",
            "category": "cfd",
            "categoryLabel": "Two-Phase CFD",
            "solver": "lamx seakeeping tank",
            "kind": "transient",
            "brickId": "wigley_kajitani",
            "brickUrl": bricks["wigley_kajitani"]["url"],
            "traceUrl": t_wigley_vof["trace_url"],
            "bytesGz": t_wigley_vof["bytes_gz"],
            "solveWallS": float(r_wigley_vof.get("_wall_s", 0.0)),
            "simDurationS": t_wigley_vof["duration_s"],
            "tankWidthM": t_wigley_vof["tank_width_m"],
            "defaultCamera": {"azimuthDeg": -132, "elevationDeg": 24, "distanceScale": 1.65, "cameraMode": "rest"},
            "defaultWaveScale": 1.0,
            "defaultPlotSeries": "forces",
            "summary": f"Time-stepped 3D stretched two-phase k-ω SST + MYC-PLIC viscous towing tank ({t_wigley_vof['tank_width_m']:.1f} m wide) on the Wigley monohull at U = 1.73 m/s (Fn = 0.36) with free 2-DOF sinkage and trim — the direct viscous CFD counterpart to the HullWave steady case.",
            "reproCommand": "lamx seakeeping tank --brick validation/bricks/wigley_kajitani.json --stretched --free-heave-pitch --speed 1.73 --wave-amp 0.0 --nx 72 --ny 44 --nz 24 --steps 800 --frame-every 10 --snapshots-dir snaps",
            "metrics": [
                {"label": "Speed / grid", "value": "1.73 m/s (Fn 0.36) · 72×44×24 stretched"},
                {"label": "Mean drag Fx", "value": f"{r_wigley_vof['result']['mean_fx_n']:.2f} N"},
                {"label": "2-DOF squat / pitch", "value": f"{vof_h0:+.1f} mm / {vof_p1:+.2f}°"},
                {"label": "Mass err / max Co", "value": f"{r_wigley_vof['result']['mass_conservation_rel_err']*100:.4f}% · Co {r_wigley_vof['result']['max_co']:.2f}"},
                {"label": "Tank / duration", "value": f"{t_wigley_vof['tank_width_m']:.1f} m wide · {t_wigley_vof['frames']}f · {t_wigley_vof['duration_s']:.2f} s"},
                {"label": "Free surface η", "value": f"{t_wigley_vof['eta_min_mm']:+.1f} to {t_wigley_vof['eta_max_mm']:+.1f} mm"},
            ],
            "tableRow": {
                "geometry": "Wigley monohull (L = 2.50 m)",
                "regime": "U = 1.73 m/s, calm water, 2-DOF VOF",
                "keyResult": f"Mean Fx = {r_wigley_vof['result']['mean_fx_n']:.2f} N, squat {vof_h0:+.1f} mm",
                "grid": f"72×44×24, {t_wigley_vof['tank_width_m']:.1f} m wide ({t_wigley_vof['frames']}f)",
            },
        },
        {
            "id": "wigley-seakeeping-regular",
            "title": "Wigley 2-DOF Seakeeping in Regular Head Waves (Wide VOF Basin)",
            "shortTitle": "2-DOF Head Waves",
            "category": "cfd",
            "categoryLabel": "Two-Phase CFD",
            "solver": "lamx seakeeping tank",
            "kind": "transient",
            "brickId": "wigley_kajitani",
            "brickUrl": bricks["wigley_kajitani"]["url"],
            "traceUrl": t_wigley_sk_reg["trace_url"],
            "bytesGz": t_wigley_sk_reg["bytes_gz"],
            "solveWallS": float(r_wigley_sk_reg.get("_wall_s", 0.0)),
            "simDurationS": t_wigley_sk_reg["duration_s"],
            "tankWidthM": t_wigley_sk_reg["tank_width_m"],
            "defaultCamera": {"azimuthDeg": -125, "elevationDeg": 18, "distanceScale": 1.65, "cameraMode": "rest"},
            "defaultWaveScale": 1.0,
            "defaultPlotSeries": "attitude",
            "summary": f"Coupled 2-DOF free heave and pitch in monochromatic Stokes head waves (A = 4.5 cm, λ = 2.8 m, U = 1.1 m/s) over {t_wigley_sk_reg['duration_s']:.1f} s in a {t_wigley_sk_reg['tank_width_m']:.1f} m wide stretched k-ω SST + MYC-PLIC GPU wave basin.",
            "reproCommand": "lamx seakeeping tank --brick validation/bricks/wigley_kajitani.json --stretched --free-heave-pitch --speed 1.1 --wave-amp 0.045 --wave-len 2.8 --nx 64 --ny 40 --nz 24 --steps 1920 --frame-every 20 --snapshots-dir snaps",
            "metrics": [
                {"label": "Incident waves", "value": "A = 45 mm, λ = 2.80 m (head seas, U = 1.1 m/s)"},
                {"label": "Heave range", "value": f"{reg_h0:+.1f} to {reg_h1:+.1f} mm"},
                {"label": "Pitch range", "value": f"{reg_p0:+.2f}° to {reg_p1:+.2f}°"},
                {"label": "Mean Fx / Fz", "value": f"{r_wigley_sk_reg['result']['mean_fx_n']:.2f} N / {r_wigley_sk_reg['result']['mean_fz_n']:.1f} N"},
                {"label": "Mass err / max Co", "value": f"{r_wigley_sk_reg['result']['mass_conservation_rel_err']*100:.3f}% · Co {r_wigley_sk_reg['result']['max_co']:.2f}"},
                {"label": "Tank / duration", "value": f"{t_wigley_sk_reg['tank_width_m']:.1f} m wide · {t_wigley_sk_reg['frames']}f · {t_wigley_sk_reg['duration_s']:.2f} s"},
            ],
            "tableRow": {
                "geometry": "Wigley monohull (L = 2.50 m)",
                "regime": "U = 1.10 m/s, A = 45 mm, λ = 2.8 m, 2-DOF",
                "keyResult": f"Heave {reg_h0:+.0f}..{reg_h1:+.0f} mm, pitch {reg_p0:+.1f}..{reg_p1:+.1f}°",
                "grid": f"64×40×24, {t_wigley_sk_reg['tank_width_m']:.1f} m wide ({t_wigley_sk_reg['frames']}f)",
            },
        },
        {
            "id": "wigley-seakeeping-jonswap",
            "title": "Wigley 2-DOF Seakeeping in 3D Directional JONSWAP Sea (Wide VOF)",
            "shortTitle": "3D JONSWAP Sea",
            "category": "cfd",
            "categoryLabel": "Two-Phase CFD",
            "solver": "lamx seakeeping tank",
            "kind": "transient",
            "brickId": "wigley_kajitani",
            "brickUrl": bricks["wigley_kajitani"]["url"],
            "traceUrl": t_wigley_sk_irreg["trace_url"],
            "bytesGz": t_wigley_sk_irreg["bytes_gz"],
            "solveWallS": float(r_wigley_sk_irreg.get("_wall_s", 0.0)),
            "simDurationS": t_wigley_sk_irreg["duration_s"],
            "tankWidthM": t_wigley_sk_irreg["tank_width_m"],
            "defaultCamera": {"azimuthDeg": -135, "elevationDeg": 24, "distanceScale": 1.70, "cameraMode": "rest"},
            "defaultWaveScale": 1.0,
            "defaultPlotSeries": "attitude",
            "summary": f"24-component short-crested 3D directional JONSWAP sea (Hs = 9 cm, Tp = 1.4 s, ±20° directional spreading) driving free 2-DOF heave and pitch over {t_wigley_sk_irreg['duration_s']:.1f} s in a {t_wigley_sk_irreg['tank_width_m']:.1f} m wide stretched VOF GPU wave basin.",
            "reproCommand": "lamx seakeeping tank --brick validation/bricks/wigley_kajitani.json --stretched --free-heave-pitch --speed 1.1 --hs 0.09 --tp 1.4 --spread-deg 20 --nx 64 --ny 40 --nz 24 --steps 1280 --frame-every 16 --snapshots-dir snaps",
            "metrics": [
                {"label": "Sea state", "value": "JONSWAP Hs = 90 mm, Tp = 1.4 s, ±20° spread"},
                {"label": "Heave range", "value": f"{irr_h0:+.1f} to {irr_h1:+.1f} mm"},
                {"label": "Pitch range", "value": f"{irr_p0:+.2f}° to {irr_p1:+.2f}°"},
                {"label": "Mean Fx / Fz", "value": f"{r_wigley_sk_irreg['result']['mean_fx_n']:.2f} N / {r_wigley_sk_irreg['result']['mean_fz_n']:.1f} N"},
                {"label": "Mass err / max Co", "value": f"{r_wigley_sk_irreg['result']['mass_conservation_rel_err']*100:.3f}% · Co {r_wigley_sk_irreg['result']['max_co']:.2f}"},
                {"label": "Tank / duration", "value": f"{t_wigley_sk_irreg['tank_width_m']:.1f} m wide · {t_wigley_sk_irreg['frames']}f · {t_wigley_sk_irreg['duration_s']:.2f} s"},
            ],
            "tableRow": {
                "geometry": "Wigley monohull (L = 2.50 m)",
                "regime": "JONSWAP Hs = 90 mm, ±20° spread, 2-DOF",
                "keyResult": f"Heave {irr_h0:+.0f}..{irr_h1:+.0f} mm, pitch {irr_p0:+.1f}..{irr_p1:+.1f}°",
                "grid": f"64×40×24, {t_wigley_sk_irreg['tank_width_m']:.1f} m wide ({t_wigley_sk_irreg['frames']}f)",
            },
        },
    ]

    manifest = {
        "version": 2,
        "generatedBy": "scripts/build_docs_results_gallery.py",
        "backend": "Apple M4 Max Metal",
        "bricks": bricks,
        "cases": cases,
    }
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    brick_total = sum(b["bytes_gz"] for b in bricks.values())
    trace_total = sum(c["bytesGz"] for c in cases)
    print("\n=== Gallery Asset Summary (gzipped) ===")
    for k, b in bricks.items():
        print(f"  brick {k:20s}: {b['bytes_gz']/1024:7.1f} KB  ({b['dims']}, h={b['spacing_mm']} mm)")
    for c in cases:
        print(f"  trace {c['id']:26s}: {c['bytesGz']/1024:7.1f} KB  (width={c['tankWidthM']:.1f}m, solve={c['solveWallS']:.2f}s, sim={c['simDurationS']:.2f}s)")
    print(f"  TOTAL: {(brick_total + trace_total)/1024/1024:.2f} MB ({brick_total/1024/1024:.2f} MB bricks + {trace_total/1024/1024:.2f} MB traces)")


if __name__ == "__main__":
    main()
