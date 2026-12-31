#!/usr/bin/env python3
"""
Build the static WebGL2 HullWave, Hydrofoil & CFD results gallery for `docs/results.html`.

Runs real `lamx` simulations (HullWave steady 2-DOF, M6 WLS foiling craft, InterFoam
stretched k-omega SST + MYC-PLIC viscous towing tank on a 3-surface T-foil and foiling
craft, and stretched 2-DOF Seakeeping in calm water, regular head waves, and 3D directional
JONSWAP seas), packs time-stepped snapshots with `//crates/lam-devtools:pack_trace`,
gzip-compresses all binary payloads, syncs the WebGL2 core modules from
`web/sdf-raymarch/src/` into `docs/viewer/`, and writes `docs/results-data/manifest.json`.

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
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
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


def run_json(cmd: list[str], cwd: Path = ROOT) -> dict:
    print("  $", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=cwd, check=True, capture_output=True, text=True)
    out = proc.stdout.strip()
    # lamx --json emits a single JSON object (occasionally preceded by status lines if any)
    start = out.find("{")
    if start < 0:
        raise RuntimeError(f"Expected JSON stdout from {' '.join(cmd)}, got:\n{out[:400]}")
    return json.loads(out[start:])


def run_cmd(cmd: list[str], cwd: Path = ROOT) -> None:
    print("  $", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def convert_stl_to_canonical_m(src: Path, dst: Path, scale: float = 0.001, yaw180: bool = True) -> int:
    data = src.read_bytes()
    hdr = data[:80]
    ntri = struct.unpack("<I", data[80:84])[0]
    out = bytearray(hdr) + struct.pack("<I", ntri)
    off = 84
    sx = -scale if yaw180 else scale
    sy = -scale if yaw180 else scale
    sn = -1.0 if yaw180 else 1.0
    for _ in range(ntri):
        nx, ny, nz, x1, y1, z1, x2, y2, z2, x3, y3, z3, attr = struct.unpack_from("<12fH", data, off)
        off += 50
        out += struct.pack(
            "<12fH",
            nx * sn, ny * sn, nz,
            x1 * sx, y1 * sy, z1 * scale,
            x2 * sx, y2 * sy, z2 * scale,
            x3 * sx, y3 * sy, z3 * scale,
            attr,
        )
    dst.write_bytes(out)
    return ntri


def gzip_file(src: Path, dst: Path, level: int = 9) -> int:
    dst.parent.mkdir(parents=True, exist_ok=True)
    raw = src.read_bytes()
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
    return {
        "trace_url": f"results-data/traces/{out_name}.6dof.json",
        "bytes_gz": bin_gz_bytes + json_path.stat().st_size,
        "frames": 1,
        "wave_grid": [wmeta["nx"], wmeta["ny"]],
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

    # If InterFoam emitted a companion force table, interpolate Fx/Fz onto each snapshot frame
    if table_json_path and table_json_path.is_file():
        tbl = json.loads(table_json_path.read_text())
        cols = tbl.get("columns", [])
        rows = tbl.get("rows", [])
        if rows and "t_s" in cols and "fx_n" in cols and "fz_n" in cols:
            it = cols.index("t_s")
            ifx = cols.index("fx_n")
            ifz = cols.index("fz_n")
            ts = [float(r[it]) for r in rows]
            fxs = [float(r[ifx]) for r in rows]
            fzs = [float(r[ifz]) for r in rows]
            def interp(arr: list[float], t: float) -> float:
                if t <= ts[0]:
                    return arr[0]
                if t >= ts[-1]:
                    return arr[-1]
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

    # Compute exact min/max eta from packed float32 binary
    raw = src_bin.read_bytes()
    n_floats = len(raw) // 4
    vals = struct.unpack(f"<{n_floats}f", raw) if n_floats else (0.0,)
    eta_min = min(vals)
    eta_max = max(vals)

    dst_json = TRACES_OUT / f"{out_name}.6dof.json"
    dst_json.write_text(json.dumps(trace, indent=2) + "\n")
    wg = trace.get("waveGrid") or {}
    return {
        "trace_url": f"results-data/traces/{out_name}.6dof.json",
        "bytes_gz": bin_gz_bytes + dst_json.stat().st_size,
        "frames": len(trace.get("frames", [])),
        "duration_s": round(float(trace["frames"][-1]["t_s"] - trace["frames"][0]["t_s"]), 3) if len(trace.get("frames", [])) > 1 else 0.0,
        "wave_grid": [wg.get("nx", 0), wg.get("ny", 0)],
        "eta_min_mm": round(eta_min * 1000.0, 1),
        "eta_max_mm": round(eta_max * 1000.0, 1),
    }


def sync_viewer_modules() -> None:
    VIEWER_DIR.mkdir(parents=True, exist_ok=True)
    src_dir = ROOT / "web" / "sdf-raymarch" / "src"
    for name in CORE_JS_FILES:
        shutil.copy2(src_dir / name, VIEWER_DIR / name)
    print(f"Synced {len(CORE_JS_FILES)} WebGL2 modules -> {VIEWER_DIR.relative_to(ROOT)}")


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

    # 1. Convert & bake canonical (-x forward, +y starboard, +z up, metres) foil CAD bricks
    fc_stl = work / "foiling_craft_canon.stl"
    tf_stl = work / "tfoil_canon.stl"
    fc_brick = work / "foiling_craft_c"
    tf_brick = work / "tfoil_c"

    if not args.skip_sim or not fc_brick.with_suffix(".json").is_file():
        convert_stl_to_canonical_m(ROOT / "validation/cad/foiling_craft_vbs_opt.stl", fc_stl, 0.001, True)
        run_json([str(lamx), "--json", "sdf", "bake", str(fc_stl), "--h-fine", "0.010", "--sym-y", "-o", str(fc_brick)])
    if not args.skip_sim or not tf_brick.with_suffix(".json").is_file():
        convert_stl_to_canonical_m(ROOT / "validation/cad/hydrofoil_tfoil_grad_opt.stl", tf_stl, 0.001, True)
        run_json([str(lamx), "--json", "sdf", "bake", str(tf_stl), "--h-fine", "0.011", "--sym-y", "-o", str(tf_brick)])

    # 2. Run simulations (or load cached solver JSON reports)
    def run_or_load(report_name: str, cmd: list[str]) -> dict:
        rep_path = work / f"{report_name}.report.json"
        if args.skip_sim and rep_path.is_file():
            return json.loads(rep_path.read_text())
        res = run_json(cmd)
        rep_path.write_text(json.dumps(res, indent=2) + "\n")
        return res

    wigley_brick_src = ROOT / "validation/bricks/wigley_kajitani.json"
    cat_brick_src = ROOT / "validation/bricks/wigley_catamaran.json"

    print("\n[1/8] HullWave steady: Wigley monohull (Fn = 0.36, 2-DOF)...")
    r_wigley_hw = run_or_load("c1_wigley_hw", [
        str(lamx), "--json", "hullwave", "steady", str(wigley_brick_src),
        "--speed", "1.73", "--free-2dof", "--cells-per-len", "28", "--nz", "8",
        "--yaw180", "--wave-out", str(work / "c1_wigley_hw"),
    ])

    print("[2/8] HullWave steady: Wigley catamaran tunnel wake (S/L = 0.30, Fn = 0.43)...")
    r_cat_hw = run_or_load("c2_cat_hw", [
        str(lamx), "--json", "hullwave", "steady", str(cat_brick_src),
        "--speed", "1.80", "--demihull-offset", "0.27", "--free-2dof",
        "--cells-per-len", "24", "--nz", "8", "--yaw180",
        "--wave-out", str(work / "c2_cat_hw"),
    ])

    print("[3/8] HullWave M6 WLS steady: B-spline hull + stern hydrofoil craft (Fn = 0.34)...")
    r_fc_hw = run_or_load("c3_foilcraft_hw", [
        str(lamx), "--json", "hullwave", "steady", str(fc_brick.with_suffix(".json")),
        "--mesh", str(fc_stl), "--speed", "1.45", "--free-2dof",
        "--cells-per-len", "24", "--nz", "8", "--yaw180",
        "--wave-out", str(work / "c3_foilcraft_hw"),
    ])

    print("[4/8] InterFoam 3D VOF CFD: 3-surface @grad T-foil craft (U = 4.5 m/s, k-omega SST, 280 steps)...")
    r_tfoil_if = run_or_load("c4_tfoil_if6", [
        str(lamx), "--json", "interfoam", "tank",
        "--brick", str(tf_brick.with_suffix(".json")),
        "--stretched", "--turbulence", "sst", "--speed", "4.5", "--dx", "0.065", "--dt", "0.0040",
        "--steps", "280", "--frame-every", "7",
        "-o", str(work / "tfoil_if6_table.json"),
        "--snapshots-dir", str(work / "tfoil_if6_snaps"),
    ])

    print("[5/8] Seakeeping VOF CFD: 3-surface T-foil craft in head waves (U = 3.5 m/s, 800 steps)...")
    r_tfoil_sk = run_or_load("c5_tfoil_sk_waves", [
        str(lamx), "--json", "seakeeping", "tank",
        "--brick", str(tf_brick.with_suffix(".json")),
        "--stretched", "--speed", "3.5", "--wave-amp", "0.035", "--wave-len", "3.2",
        "--nx", "64", "--ny", "32", "--nz", "24",
        "--steps", "800", "--frame-every", "10",
        "--snapshots-dir", str(work / "tfoil_sk_waves"),
    ])

    print("[6/8] Stretched VOF CFD towing tank: Wigley monohull 2-DOF calm water (Fn = 0.36, 800 steps)...")
    r_wigley_vof = run_or_load("c6_wigley_vof_calm", [
        str(lamx), "--json", "seakeeping", "tank",
        "--brick", str(wigley_brick_src),
        "--stretched", "--free-heave-pitch", "--speed", "1.73", "--wave-amp", "0.0",
        "--nx", "72", "--ny", "32", "--nz", "24",
        "--steps", "800", "--frame-every", "10",
        "--snapshots-dir", str(work / "wigley_vof_calm"),
    ])

    print("[7/8] Seakeeping 2-DOF VOF CFD: Wigley in regular Stokes head waves (1920 steps)...")
    r_wigley_sk_reg = run_or_load("c7_wigley_sk_reg", [
        str(lamx), "--json", "seakeeping", "tank",
        "--brick", str(wigley_brick_src),
        "--stretched", "--free-heave-pitch", "--speed", "1.1",
        "--wave-amp", "0.045", "--wave-len", "2.8",
        "--nx", "64", "--ny", "28", "--nz", "24",
        "--steps", "1920", "--frame-every", "16",
        "--snapshots-dir", str(work / "wigley_sk_reg480"),
    ])

    print("[8/8] Seakeeping 2-DOF VOF CFD: Wigley in 3D directional JONSWAP sea (1280 steps)...")
    r_wigley_sk_irreg = run_or_load("c8_wigley_sk_jonswap", [
        str(lamx), "--json", "seakeeping", "tank",
        "--brick", str(wigley_brick_src),
        "--stretched", "--free-heave-pitch", "--speed", "1.1",
        "--hs", "0.09", "--tp", "1.4", "--spread-deg", "20",
        "--nx", "64", "--ny", "28", "--nz", "24",
        "--steps", "1280", "--frame-every", "16",
        "--snapshots-dir", str(work / "wigley_sk_jonswap"),
    ])

    # 3. Export gzipped bricks
    print("\nPacking gzipped Format-v2 SDF bricks...")
    bricks = {
        "wigley_kajitani": export_gzipped_brick(wigley_brick_src, "wigley_kajitani"),
        "wigley_catamaran": export_gzipped_brick(cat_brick_src, "wigley_catamaran"),
        "foiling_craft": export_gzipped_brick(
            fc_brick,
            "foiling_craft",
            extra_meta={
                "frame": {"forward": "-x", "starboard": "+y", "up": "+z", "units": "m"},
                "reference": {
                    "name": "foiling_craft_vbs_opt",
                    "L_m": 2.066,
                    "B_m": 0.30,
                    "T_m": 0.112,
                    "note": "4-solid variational B-spline hull + submerged stern hydrofoil + canted V-struts (validation/cad/foiling_craft_vbs_opt.stl)",
                },
            },
        ),
        "tfoil_grad_opt": export_gzipped_brick(
            tf_brick,
            "tfoil_grad_opt",
            extra_meta={
                "frame": {"forward": "-x", "starboard": "+y", "up": "+z", "units": "m"},
                "reference": {
                    "name": "hydrofoil_tfoil_grad_opt",
                    "L_m": 2.328,
                    "B_m": 1.80,
                    "T_m": 0.511,
                    "note": "3-surface @grad-optimized T-foil craft: swept main foil, aft stabilizer & surface-piercing strut (validation/cad/hydrofoil_tfoil_grad_opt.stl)",
                },
            },
        ),
    }

    # 4. Pack & gzip traces
    print("Packing & gzipping wave/6DOF traces...")
    t_wigley_hw = export_steady_hullwave_trace(
        work / "c1_wigley_hw.wave.json",
        "wigley_hullwave",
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
        work / "c2_cat_hw.wave.json",
        "catamaran_hullwave",
        "Wigley Catamaran — HullWave Steady Tunnel Wake (Fn = 0.43)",
        "../bricks/wigley_catamaran.json",
        sinkage_m=float(r_cat_hw["sinkage_m"]),
        pitch_rad=-float(r_cat_hw["trim_rad"]),
        demihull_offset=0.27,
        fx_n=float(r_cat_hw["wave_drag_n"]),
        fz_n=float(r_cat_hw["fz_n"]),
        my_nm=float(r_cat_hw["my_nm"]),
    )
    t_fc_hw = export_steady_hullwave_trace(
        work / "c3_foilcraft_hw.wave.json",
        "foiling_craft_hullwave",
        "Foiling Hull + Stern Hydrofoil — HullWave M6 WLS (Fn = 0.34)",
        "../bricks/foiling_craft.json",
        sinkage_m=float(r_fc_hw["sinkage_m"]),
        pitch_rad=-float(r_fc_hw["trim_rad"]),
        demihull_offset=0.0,
        fx_n=float(r_fc_hw["total_drag_n"]),
        fz_n=float(r_fc_hw["fz_n"]),
        my_nm=float(r_fc_hw["my_nm"]),
    )
    t_tfoil_if = export_packed_cfd_trace(
        pack_trace,
        work / "tfoil_if6_snaps",
        "tfoil_interfoam",
        "3-Surface T-Foil Craft — InterFoam VOF CFD (U = 4.5 m/s)",
        "../bricks/tfoil_grad_opt.json",
        work,
        work / "tfoil_if6_table.json",
    )
    t_tfoil_sk = export_packed_cfd_trace(
        pack_trace,
        work / "tfoil_sk_waves",
        "tfoil_seakeeping_waves",
        "3-Surface T-Foil Craft — VOF CFD in Head Waves (U = 3.5 m/s)",
        "../bricks/tfoil_grad_opt.json",
        work,
    )
    t_wigley_vof = export_packed_cfd_trace(
        pack_trace,
        work / "wigley_vof_calm",
        "wigley_vof_towing",
        "Wigley Monohull — Two-Phase VOF Towing Tank (Fn = 0.36)",
        "../bricks/wigley_kajitani.json",
        work,
    )
    t_wigley_sk_reg = export_packed_cfd_trace(
        pack_trace,
        work / "wigley_sk_reg480",
        "wigley_seakeeping_regular",
        "Wigley Monohull — 2-DOF VOF Seakeeping in Head Waves",
        "../bricks/wigley_kajitani.json",
        work,
    )
    t_wigley_sk_irreg = export_packed_cfd_trace(
        pack_trace,
        work / "wigley_sk_jonswap",
        "wigley_seakeeping_jonswap",
        "Wigley Monohull — 2-DOF VOF Seakeeping in 3D JONSWAP Sea",
        "../bricks/wigley_kajitani.json",
        work,
    )

    # Helper to extract motion range from a packed trace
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

    cases = [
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
            "defaultCamera": {"azimuthDeg": -132, "elevationDeg": 24, "distanceScale": 1.65, "cameraMode": "rest"},
            "defaultWaveScale": 1.0,
            "defaultPlotSeries": "forces",
            "summary": "Steady nonlinear sigma-grid potential flow with free 2-DOF sinkage and trim on the ITTC Kajitani Wigley monohull (L = 2.5 m, Fn = 0.36). Compare directly with the two-phase VOF towing-tank case at the same speed.",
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
            "id": "tfoil-interfoam",
            "title": "3-Surface @grad T-Foil Craft (Two-Phase VOF CFD)",
            "shortTitle": "3-Surface T-Foil CFD",
            "category": "foils",
            "categoryLabel": "Hydrofoils + CFD",
            "solver": "lamx interfoam tank",
            "kind": "transient",
            "brickId": "tfoil_grad_opt",
            "brickUrl": bricks["tfoil_grad_opt"]["url"],
            "traceUrl": t_tfoil_if["trace_url"],
            "bytesGz": t_tfoil_if["bytes_gz"],
            "defaultCamera": {"azimuthDeg": -132, "elevationDeg": 16, "distanceScale": 1.45, "cameraMode": "rest"},
            "defaultWaveScale": 1.5,
            "defaultPlotSeries": "forces",
            "summary": "Time-stepped 3D two-phase viscous CFD (sharp GCIBM + k-ω SST + MYC-PLIC) on the 3-surface @grad-optimized T-foil craft (1.80 m swept main foil, aft stabilizer, and surface-piercing vertical strut) at U = 4.5 m/s over 1.12 s. Orbit underwater or click Under Keel to inspect the submerged foils through the Beer-Lambert ocean refraction.",
            "reproCommand": "lamx interfoam tank --brick tfoil_grad_opt.json --stretched --turbulence sst --speed 4.5 --dx 0.065 --dt 0.0040 --steps 280 --frame-every 7 --snapshots-dir snaps",
            "metrics": [
                {"label": "Speed / grid", "value": f"4.50 m/s · {'×'.join(map(str, r_tfoil_if['summary']['dims']))} stretched"},
                {"label": "Total drag Fx", "value": f"{r_tfoil_if['summary']['final_fx_n']:.1f} N"},
                {"label": "Vertical Fz", "value": f"{r_tfoil_if['summary']['final_fz_n']:.1f} N (dyn {r_tfoil_if['summary']['dynamic_lift_n']:+.1f} N)"},
                {"label": "Courant / vol drift", "value": f"Co {r_tfoil_if['summary']['max_courant']:.2f} · {r_tfoil_if['summary']['vol_drift_pct']:.4f}%"},
                {"label": "Frames / duration", "value": f"{t_tfoil_if['frames']} frames · {t_tfoil_if['duration_s']:.2f} s"},
                {"label": "Free surface η", "value": f"{t_tfoil_if['eta_min_mm']:+.1f} to {t_tfoil_if['eta_max_mm']:+.1f} mm"},
            ],
            "tableRow": {
                "geometry": "3-surface T-foil craft (span 1.80 m)",
                "regime": "U = 4.5 m/s, k-ω SST + MYC-PLIC",
                "keyResult": f"Fx = {r_tfoil_if['summary']['final_fx_n']:.1f} N, Fz = {r_tfoil_if['summary']['final_fz_n']:.1f} N ({t_tfoil_if['duration_s']:.2f} s)",
                "grid": f"{'×'.join(map(str, r_tfoil_if['summary']['dims']))} stretched ({t_tfoil_if['frames']}f)",
            },
        },
        {
            "id": "foiling-craft-hullwave",
            "title": "B-Spline Foiling Hull + Stern Hydrofoil (HullWave M6 WLS)",
            "shortTitle": "Foiling Craft HullWave",
            "category": "foils",
            "categoryLabel": "Hydrofoils + HullWave",
            "solver": "lamx hullwave steady",
            "kind": "steady",
            "brickId": "foiling_craft",
            "brickUrl": bricks["foiling_craft"]["url"],
            "traceUrl": t_fc_hw["trace_url"],
            "bytesGz": t_fc_hw["bytes_gz"],
            "defaultCamera": {"azimuthDeg": -52, "elevationDeg": 16, "distanceScale": 1.50, "cameraMode": "rest"},
            "defaultWaveScale": 1.5,
            "defaultPlotSeries": "forces",
            "summary": "4-solid @grad co-designed variational B-spline hull with stern hydrofoil vane (L = 2.07 m, Fn = 0.34). HullWave solves waterline-clipped harmonic WLS across all 11,148 wetted CAD triangles with free 2-DOF sinkage and trim; the 10 mm display SDF resolves the fair B-spline hull.",
            "reproCommand": "lamx hullwave steady foiling_craft.json --mesh foiling_craft.stl --speed 1.45 --free-2dof --cells-per-len 24 --nz 8 --yaw180 --wave-out fc_hw",
            "metrics": [
                {"label": "Speed / Fn", "value": f"{r_fc_hw['speed_mps']:.2f} m/s (Fn {r_fc_hw['froude_number']:.3f})"},
                {"label": "Drag (Rw / Rt)", "value": f"{r_fc_hw['wave_drag_n']:.2f} N / {r_fc_hw['total_drag_n']:.2f} N"},
                {"label": "M6 WLS triangles", "value": f"{r_fc_hw['diagnostics']['n_wet_tris']:,} wetted tris"},
                {"label": "2-DOF squat / trim", "value": f"{r_fc_hw['sinkage_m']*1000:+.1f} mm / {-r_fc_hw['trim_deg']:+.2f}°"},
                {"label": "Free surface η", "value": f"{t_fc_hw['eta_min_mm']:+.1f} to {t_fc_hw['eta_max_mm']:+.1f} mm"},
            ],
            "tableRow": {
                "geometry": "B-spline hull + stern hydrofoil (L = 2.07 m)",
                "regime": f"U = 1.45 m/s, Fn = {r_fc_hw['froude_number']:.2f}, M6 WLS",
                "keyResult": f"Rw = {r_fc_hw['wave_drag_n']:.2f} N, Rt = {r_fc_hw['total_drag_n']:.2f} N",
                "grid": f"{t_fc_hw['wave_grid'][0]}×{t_fc_hw['wave_grid'][1]}×8 σ-grid + WLS",
            },
        },
        {
            "id": "tfoil-seakeeping-waves",
            "title": "3-Surface @grad T-Foil Craft in Head Waves (VOF CFD)",
            "shortTitle": "T-Foil in Head Waves",
            "category": "foils",
            "categoryLabel": "Hydrofoils + CFD",
            "solver": "lamx seakeeping tank",
            "kind": "transient",
            "brickId": "tfoil_grad_opt",
            "brickUrl": bricks["tfoil_grad_opt"]["url"],
            "traceUrl": t_tfoil_sk["trace_url"],
            "bytesGz": t_tfoil_sk["bytes_gz"],
            "defaultCamera": {"azimuthDeg": -128, "elevationDeg": 18, "distanceScale": 1.50, "cameraMode": "rest"},
            "defaultWaveScale": 1.0,
            "defaultPlotSeries": "forces",
            "summary": "The same 3-surface @grad-optimized T-foil craft (1.80 m swept main foil, aft stabilizer, and surface-piercing strut) advancing at U = 3.5 m/s through 35 mm Stokes head waves (λ = 3.2 m) on a stretched k-ω SST + MYC-PLIC GPU wave basin. Switch to Under Keel or Cutaway to inspect the submerged foil sections beneath the passing wave crests.",
            "reproCommand": "lamx seakeeping tank --brick tfoil_grad_opt.json --stretched --speed 3.5 --wave-amp 0.035 --wave-len 3.2 --nx 64 --ny 32 --nz 24 --steps 800 --frame-every 10 --snapshots-dir snaps",
            "metrics": [
                {"label": "Speed / waves", "value": "3.50 m/s · A = 35 mm, λ = 3.20 m head seas"},
                {"label": "Mean Fx / Fz", "value": f"{r_tfoil_sk['result']['mean_fx_n']:.1f} N / {r_tfoil_sk['result']['mean_fz_n']:.1f} N"},
                {"label": "Mean pitch My", "value": f"{r_tfoil_sk['result']['mean_my_nm']:+.1f} N·m"},
                {"label": "Mass err / max Co", "value": f"{r_tfoil_sk['result']['mass_conservation_rel_err']*100:.3f}% · Co {r_tfoil_sk['result']['max_co']:.2f}"},
                {"label": "Frames / duration", "value": f"{t_tfoil_sk['frames']} frames · {t_tfoil_sk['duration_s']:.2f} s"},
                {"label": "Free surface η", "value": f"{t_tfoil_sk['eta_min_mm']:+.1f} to {t_tfoil_sk['eta_max_mm']:+.1f} mm"},
            ],
            "tableRow": {
                "geometry": "3-surface T-foil craft (span 1.80 m)",
                "regime": "U = 3.5 m/s, A = 35 mm, λ = 3.2 m head seas",
                "keyResult": f"Mean Fx = {r_tfoil_sk['result']['mean_fx_n']:.1f} N, Fz = {r_tfoil_sk['result']['mean_fz_n']:.1f} N",
                "grid": f"64×32×24 stretched ({t_tfoil_sk['frames']}f)",
            },
        },
        {
            "id": "wigley-vof-towing",
            "title": "Wigley Monohull Viscous Towing Tank (Two-Phase VOF)",
            "shortTitle": "Wigley VOF Towing",
            "category": "cfd",
            "categoryLabel": "Two-Phase CFD",
            "solver": "lamx seakeeping tank",
            "kind": "transient",
            "brickId": "wigley_kajitani",
            "brickUrl": bricks["wigley_kajitani"]["url"],
            "traceUrl": t_wigley_vof["trace_url"],
            "bytesGz": t_wigley_vof["bytes_gz"],
            "defaultCamera": {"azimuthDeg": -132, "elevationDeg": 24, "distanceScale": 1.65, "cameraMode": "rest"},
            "defaultWaveScale": 1.0,
            "defaultPlotSeries": "forces",
            "summary": "Time-stepped 3D stretched two-phase k-ω SST + MYC-PLIC viscous towing tank on the Wigley monohull at U = 1.73 m/s (Fn = 0.36) with free 2-DOF sinkage and trim — the direct viscous CFD counterpart to the HullWave steady case.",
            "reproCommand": "lamx seakeeping tank --brick validation/bricks/wigley_kajitani.json --stretched --free-heave-pitch --speed 1.73 --wave-amp 0.0 --nx 72 --ny 32 --nz 24 --steps 800 --frame-every 10 --snapshots-dir snaps",
            "metrics": [
                {"label": "Speed / grid", "value": "1.73 m/s (Fn 0.36) · 72×32×24 stretched"},
                {"label": "Mean drag Fx", "value": f"{r_wigley_vof['result']['mean_fx_n']:.2f} N"},
                {"label": "2-DOF squat / pitch", "value": f"{vof_h0:+.1f} mm / {vof_p1:+.2f}°"},
                {"label": "Mass err / max Co", "value": f"{r_wigley_vof['result']['mass_conservation_rel_err']*100:.4f}% · Co {r_wigley_vof['result']['max_co']:.2f}"},
                {"label": "Frames / duration", "value": f"{t_wigley_vof['frames']} frames · {t_wigley_vof['duration_s']:.2f} s"},
                {"label": "Free surface η", "value": f"{t_wigley_vof['eta_min_mm']:+.1f} to {t_wigley_vof['eta_max_mm']:+.1f} mm"},
            ],
            "tableRow": {
                "geometry": "Wigley monohull (L = 2.50 m)",
                "regime": "U = 1.73 m/s, calm water, 2-DOF VOF",
                "keyResult": f"Mean Fx = {r_wigley_vof['result']['mean_fx_n']:.2f} N, squat {vof_h0:+.1f} mm",
                "grid": f"72×32×24 stretched ({t_wigley_vof['frames']}f)",
            },
        },
        {
            "id": "wigley-seakeeping-regular",
            "title": "Wigley 2-DOF Seakeeping in Regular Head Waves",
            "shortTitle": "2-DOF Head Waves",
            "category": "cfd",
            "categoryLabel": "Two-Phase CFD",
            "solver": "lamx seakeeping tank",
            "kind": "transient",
            "brickId": "wigley_kajitani",
            "brickUrl": bricks["wigley_kajitani"]["url"],
            "traceUrl": t_wigley_sk_reg["trace_url"],
            "bytesGz": t_wigley_sk_reg["bytes_gz"],
            "defaultCamera": {"azimuthDeg": -125, "elevationDeg": 18, "distanceScale": 1.65, "cameraMode": "rest"},
            "defaultWaveScale": 1.0,
            "defaultPlotSeries": "attitude",
            "summary": f"Coupled 2-DOF free heave and pitch in monochromatic Stokes head waves (A = 4.5 cm, λ = 2.8 m, U = 1.1 m/s) over {t_wigley_sk_reg['duration_s']:.1f} s on a stretched k-ω SST + MYC-PLIC GPU wave basin. Scrub or click the telemetry plot to jump to peak pitch or bow immersion.",
            "reproCommand": "lamx seakeeping tank --brick validation/bricks/wigley_kajitani.json --stretched --free-heave-pitch --speed 1.1 --wave-amp 0.045 --wave-len 2.8 --nx 64 --ny 28 --nz 24 --steps 1920 --frame-every 16 --snapshots-dir snaps",
            "metrics": [
                {"label": "Incident waves", "value": "A = 45 mm, λ = 2.80 m (head seas, U = 1.1 m/s)"},
                {"label": "Heave range", "value": f"{reg_h0:+.1f} to {reg_h1:+.1f} mm"},
                {"label": "Pitch range", "value": f"{reg_p0:+.2f}° to {reg_p1:+.2f}°"},
                {"label": "Mean Fx / Fz", "value": f"{r_wigley_sk_reg['result']['mean_fx_n']:.2f} N / {r_wigley_sk_reg['result']['mean_fz_n']:.1f} N"},
                {"label": "Mass err / max Co", "value": f"{r_wigley_sk_reg['result']['mass_conservation_rel_err']*100:.3f}% · Co {r_wigley_sk_reg['result']['max_co']:.2f}"},
                {"label": "Frames / duration", "value": f"{t_wigley_sk_reg['frames']} frames · {t_wigley_sk_reg['duration_s']:.2f} s"},
            ],
            "tableRow": {
                "geometry": "Wigley monohull (L = 2.50 m)",
                "regime": "U = 1.10 m/s, A = 45 mm, λ = 2.8 m, 2-DOF",
                "keyResult": f"Heave {reg_h0:+.0f}..{reg_h1:+.0f} mm, pitch {reg_p0:+.1f}..{reg_p1:+.1f}°",
                "grid": f"64×28×24 stretched ({t_wigley_sk_reg['frames']}f)",
            },
        },
        {
            "id": "wigley-seakeeping-jonswap",
            "title": "Wigley 2-DOF Seakeeping in 3D Directional JONSWAP Sea",
            "shortTitle": "3D JONSWAP Sea",
            "category": "cfd",
            "categoryLabel": "Two-Phase CFD",
            "solver": "lamx seakeeping tank",
            "kind": "transient",
            "brickId": "wigley_kajitani",
            "brickUrl": bricks["wigley_kajitani"]["url"],
            "traceUrl": t_wigley_sk_irreg["trace_url"],
            "bytesGz": t_wigley_sk_irreg["bytes_gz"],
            "defaultCamera": {"azimuthDeg": -135, "elevationDeg": 24, "distanceScale": 1.70, "cameraMode": "rest"},
            "defaultWaveScale": 1.0,
            "defaultPlotSeries": "attitude",
            "summary": "24-component short-crested 3D directional JONSWAP sea (Hs = 9 cm, Tp = 1.4 s, ±20° directional spreading) driving free 2-DOF heave and pitch on the stretched VOF GPU wave basin.",
            "reproCommand": "lamx seakeeping tank --brick validation/bricks/wigley_kajitani.json --stretched --free-heave-pitch --speed 1.1 --hs 0.09 --tp 1.4 --spread-deg 20 --nx 64 --ny 28 --nz 24 --steps 1280 --frame-every 16 --snapshots-dir snaps",
            "metrics": [
                {"label": "Sea state", "value": "JONSWAP Hs = 90 mm, Tp = 1.4 s, ±20° spread"},
                {"label": "Heave range", "value": f"{irr_h0:+.1f} to {irr_h1:+.1f} mm"},
                {"label": "Pitch range", "value": f"{irr_p0:+.2f}° to {irr_p1:+.2f}°"},
                {"label": "Mean Fx / Fz", "value": f"{r_wigley_sk_irreg['result']['mean_fx_n']:.2f} N / {r_wigley_sk_irreg['result']['mean_fz_n']:.1f} N"},
                {"label": "Mass err / max Co", "value": f"{r_wigley_sk_irreg['result']['mass_conservation_rel_err']*100:.3f}% · Co {r_wigley_sk_irreg['result']['max_co']:.2f}"},
                {"label": "Frames / duration", "value": f"{t_wigley_sk_irreg['frames']} frames · {t_wigley_sk_irreg['duration_s']:.2f} s"},
            ],
            "tableRow": {
                "geometry": "Wigley monohull (L = 2.50 m)",
                "regime": "JONSWAP Hs = 90 mm, ±20° spread, 2-DOF",
                "keyResult": f"Heave {irr_h0:+.0f}..{irr_h1:+.0f} mm, pitch {irr_p0:+.1f}..{irr_p1:+.1f}°",
                "grid": f"64×28×24 stretched ({t_wigley_sk_irreg['frames']}f)",
            },
        },
    ]

    manifest = {
        "version": 1,
        "generatedBy": "scripts/build_docs_results_gallery.py",
        "backend": "Apple Metal (M4 Max) via lamx",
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
        print(f"  trace {c['id']:26s}: {c['bytesGz']/1024:7.1f} KB  ({c['kind']})")
    print(f"  TOTAL: {(brick_total + trace_total)/1024/1024:.2f} MB ({brick_total/1024/1024:.2f} MB bricks + {trace_total/1024/1024:.2f} MB traces)")


if __name__ == "__main__":
    main()
