#!/usr/bin/env python3
"""
High-Resolution 3D VOF Grid-Convergence & 7-Configuration Ablation Study on Apple Silicon Metal GPU:
LeVeque (1996) Time-Reversing 3D Swirling Deformation of a Sphere (64^3 -> 96^3 -> 128^3 = 2,097,152 Cells).

Runs all 7 VOF configurations compiled from `lam_vof/vof3d.lay` + `lam_vof/vof3d.lam`:
  1. 1st-Order Donor Upwind
  2. 2nd-Order Van Leer TVD + 2-Pass Zalesak MULES
  3. 1D-Axis Weller Compression + 2-Pass Zalesak MULES
  4. 3D Isotropic Unit-Normal Weller + 2-Pass Zalesak MULES
  5. 3D CICSAM (Ubbink & Issa 1999 Hyper-C / ULTIMATE-QUICKEST) + 2-Pass Zalesak MULES
  6. 3D CICSAM + 2-Pass Zalesak MULES (3x Sub-Cycled, CFL=0.20)
  7. 3D Geometric PLIC (27-Point MYC + Strang-Symmetric Weymouth-Yue)
"""
import argparse
import json
import math
import os
import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lam_cache import ensure_cached_pipeline, user_work_dir
from lam_cli import find_lam_bin
import re
import struct
import subprocess
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VOF_DIR = os.path.join(ROOT, "lam_vof")
CORPUS = os.path.join(VOF_DIR, "vof3d.lay")
PROBS = os.path.join(VOF_DIR, "problems.json")
SCHEDULE = "vof1_mules_limiters:1,vof2_mules_advance:1"
SCHEDULE_PLIC = "vof4_plic_xyz:1,vof4_plic_zyx:1"

SPHERE_R = 0.15
SPHERE_CENTER = (0.35, 0.35, 0.35)
SPHERE_AREA = 4.0 * math.pi * (SPHERE_R ** 2)
SPHERE_EXACT_VOL = (4.0 / 3.0) * math.pi * (SPHERE_R ** 3)
PERIOD_T = 1.5

SCHEMES = [
    ("upwind",         "1st-Order Donor Upwind",                        (0.0, 0.00, 0.0, 0.0), 1),
    ("van_leer",       "2nd-Order Van Leer TVD + 2-Pass MULES",         (1.0, 0.00, 0.0, 0.0), 1),
    ("weller_1d",      "1D-Axis Weller + 2-Pass MULES",                 (1.0, 1.20, 0.0, 0.0), 1),
    ("weller_3d",      "3D Iso-Normal Weller + 2-Pass MULES",           (1.0, 1.20, 1.0, 0.0), 1),
    ("cicsam_3d",      "3D CICSAM (Hyper-C/UQ) + 2-Pass MULES",         (0.0, 0.00, 1.0, 1.0), 1),
    ("cicsam_3d_sub3", "3D CICSAM + 2-Pass MULES (3x Sub-Cycled, CFL=0.20)", (0.0, 0.00, 1.0, 1.0), 3),
    ("plic_myc_wy",    "3D Geometric PLIC (MYC + Weymouth-Yue)",        (0.0, 0.00, 1.0, 2.0), 1),
]


def parse_pipe_metrics(stdout):
    m = re.search(
        r"steps=(\d+)\s+dispatches_per_step=(\d+)\s+cells=(\d+)\s+"
        r"(?:total_ms=([\d.]+)|gpu_ms=([\d.]+)\s+wall_ms=([\d.]+))\s+"
        r"ms_per_step=([\d.]+)\s+MCUPS=([\d.]+)\s+MDUPS=([\d.]+)",
        stdout,
    )
    if not m:
        raise RuntimeError(f"Could not parse pipeline output:\n{stdout}")
    return {
        "steps": int(m.group(1)),
        "dispatches_per_step": int(m.group(2)),
        "cells": int(m.group(3)),
        "total_or_gpu_ms": float(m.group(4) or m.group(5)),
        "wall_ms": float(m.group(6) or m.group(4)),
        "ms_per_step": float(m.group(7)),
        "mcups": float(m.group(8)),
        "mdups": float(m.group(9)),
    }


def build_leveque_3d_tensor(n, n_steps):
    """
    Constructs the exact discrete divergence-free 3D LeVeque (1996) swirling-deformation
    cell tensor `(n, n, n, 7)` in float32 using Stokes edge-streamfunction integration
    and 4x4x4 = 64-point subcell volume-fraction quadrature.
    """
    dx = 1.0 / n
    xe = np.arange(n + 1, dtype=np.float64) * dx
    int_sin2pi = -(np.cos(2.0 * np.pi * xe[1:]) - np.cos(2.0 * np.pi * xe[:-1])) / (2.0 * np.pi * dx)
    sin2_edge = np.sin(np.pi * xe) ** 2

    ez = (1.0 / np.pi) * sin2_edge[:, None, None] * sin2_edge[None, :, None] * int_sin2pi[None, None, :]
    ey = -(1.0 / np.pi) * sin2_edge[:, None, None] * int_sin2pi[None, :, None] * sin2_edge[None, None, :]

    phi0_xp = ((ez[1:, 1:, :] - ez[1:, :-1, :]) - (ey[1:, :, 1:] - ey[1:, :, :-1])) / dx
    phi0_yp = -(ez[1:, 1:, :] - ez[:-1, 1:, :]) / dx
    phi0_zp = +(ey[1:, :, 1:] - ey[:-1, :, 1:]) / dx

    # Verify machine-precision discrete solenoidality in float64 before float32 cast
    div_max = float(np.max(np.abs(
        (phi0_xp - np.roll(phi0_xp, 1, axis=0)) +
        (phi0_yp - np.roll(phi0_yp, 1, axis=1)) +
        (phi0_zp - np.roll(phi0_zp, 1, axis=2))
    )))

    sub = (np.arange(4, dtype=np.float64) + 0.5) / 4.0
    alpha0 = np.zeros((n, n, n), dtype=np.float64)
    xc_base = np.arange(n, dtype=np.float64) * dx
    cx, cy, cz = SPHERE_CENTER
    r2_lim = SPHERE_R ** 2
    for sx in sub:
        x_s = (xc_base + sx * dx - cx) ** 2
        for sy in sub:
            y_s = (xc_base + sy * dx - cy) ** 2
            xy_s = x_s[:, None, None] + y_s[None, :, None]
            for sz in sub:
                z_s = (xc_base + sz * dx - cz) ** 2
                alpha0 += ((xy_s + z_s[None, None, :]) <= r2_lim).astype(np.float64) * (1.0 / 64.0)

    d_theta = math.pi / n_steps
    tp0 = 0.5 * d_theta

    cells = np.empty((n, n, n, 7), dtype=np.float32)
    cells[..., 0] = alpha0.astype(np.float32)
    cells[..., 1] = np.float32(tp0)
    cells[..., 2] = np.float32(1.0)
    cells[..., 3] = np.float32(1.0)
    cells[..., 4] = phi0_xp.astype(np.float32)
    cells[..., 5] = phi0_yp.astype(np.float32)
    cells[..., 6] = phi0_zp.astype(np.float32)
    return cells, alpha0.astype(np.float32), dx, d_theta, div_max


def pack_tail_bytes(n, dt_dx, d_theta, sc):
    w_vl, c_weller, iso_3d, w_cicsam = sc
    return struct.pack(
        "<9f",
        float(n), float(n), float(n),
        float(dt_dx), float(d_theta),
        float(w_vl), float(c_weller), float(iso_3d), float(w_cicsam),
    )


def write_full_input(path, cells_np, tail_bytes):
    with open(path, "wb") as f:
        cells_np.tofile(f)
        f.write(tail_bytes)


def read_alpha_field(path, n):
    n_floats = (n ** 3) * 7
    with open(path, "rb") as f:
        raw = f.read(n_floats * 4)
    arr = np.frombuffer(raw, dtype=np.float32).reshape((n, n, n, 7))
    return arr[..., 0].copy(), arr


def fit_convergence_order(ns, errs):
    lx = np.log(np.array(ns, dtype=np.float64))
    ly = np.log(np.array(errs, dtype=np.float64))
    slope, _ = np.polyfit(lx, ly, 1)
    return float(-slope)


def write_markdown_summary(out_md, summary):
    lines = [
        "# High-Resolution 3D VOF Grid-Convergence & 7-Configuration Ablation (`lam_vof/vof3d.lay`)",
        "",
        "## 1. Benchmark Configuration — 3D LeVeque (1996) Time-Reversing Swirling Sphere",
        "- **Laminate Source**: `lam_vof/vof3d.lay` + `lam_vof/vof3d.lam` (Laminate v2)",
        "- **Unified 2-Pass MULES Pipeline**: `vof1_mules_limiters:1,vof2_mules_advance:1` (`2` schedule stages/step, `7` floats = `28` bytes/cell)",
        "- **Geometric PLIC Pipeline**: `vof4_plic_xyz:1,vof4_plic_zyx:1` (`1` schedule stage/step, `11` internal Metal compute dispatches/step per `lam stats`, `7` floats = `28` bytes/cell)",
        f"- **Domain & Initial Condition**: $[0, 1]^3$ with sphere radius $R = {SPHERE_R}$ at $(0.35, 0.35, 0.35)$, period $T = {PERIOD_T}$, fixed $\\Delta t / \\Delta x = 0.30$ ($\\text{{CFL}}_{{\\max}} = 0.60$)",
        f"- **64^3 20-Step (`40`-Dispatch) C99 `-O3` vs. Apple M1 Metal GPU Parity**: `max |diff(alpha)| = {summary['parity_64_20step']['max_alpha_diff']:.3e}`, single-core speedup **`{summary['parity_64_20step']['gpu_vs_cpu_speedup']:.2f}x`**",
        "",
        "## 2. Grid-Convergence Table ($64^3 = 262\\text{k} \\to 96^3 = 885\\text{k} \\to 128^3 = 2.10\\text{M}$ 3D Cells)",
        "",
        "| VOF Advection Scheme | $E_1(64^3)$ | $E_1(96^3)$ | $E_1(128^3)$ | Rel. $E_1(128^3)$ | Order $p_{\\text{fit}}$ | $128^3$ Thickness (cells) | $128^3$ Diffuse Cells | $128^3$ $\\Delta V / V_0$ | $128^3$ MDUPS (`MCUPS`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for sc_key, sc_label, _, _ in SCHEMES:
        if sc_key not in summary["runs"].get("64", {}):
            continue
        r64 = summary["runs"]["64"][sc_key]
        r96 = summary["runs"]["96"][sc_key]
        r128 = summary["runs"]["128"][sc_key]
        conv = summary["convergence"][sc_key]
        lines.append(
            f"| **{sc_label}** | `{r64['l1_error']:.4e}` | `{r96['l1_error']:.4e}` | `{r128['l1_error']:.4e}` | "
            f"`{r128['rel_l1_pct']:.2f}%` | **`{conv['order_fit']:.2f}`** | `{r128['end_thickness_cells']:.2f}` | "
            f"`{r128['end_diffuse_cells']:,}` | `{r128['rel_vol_drift']:+.2e}` | `{r128['mdups']:.1f}` (`{r128['mcups']:.1f}`) |"
        )
    lines.append("")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resolutions", default="64,96,128", help="Comma-separated cubic grid sizes N")
    ap.add_argument("--compile-only", action="store_true", help="Compile C99/Metal binaries and run C99 baseline only")
    ap.add_argument("--force-compile", action="store_true", help="Force re-running ./lam pipeline")
    ap.add_argument("--append-scheme", default="", help="Run only this scheme key and merge into existing convergence_results.json")
    ap.add_argument(
        "--write-results-md",
        action="store_true",
        help="Overwrite lam_vof/RESULTS.md with a freshly generated Markdown summary table (opt-in)",
    )
    args = ap.parse_args()

    res_list = [int(x) for x in args.resolutions.split(",") if x.strip()]

    # 1. Compile multi-stage C99 & Metal GPU pipelines into digest-keyed per-user cache dirs
    lam_bin = find_lam_bin(ROOT)
    build_dirs = {}
    plic_build_dirs = {}
    work_dirs = {}
    need_mules = (not args.append_scheme) or (args.append_scheme != "plic_myc_wy")
    need_plic = (not args.append_scheme) or (args.append_scheme == "plic_myc_wy")
    for n in res_list:
        n_cells = n ** 3
        if need_mules:
            print(f"[Compile] Ensuring 2-pass 3D VOF pipeline for {n}^3 = {n_cells:,} cells ...")
            bdir, digest = ensure_cached_pipeline(
                lam_bin,
                CORPUS,
                SCHEDULE,
                n_cells,
                prefix=f"lam_vof_{n}",
                required_bins=("pipe_c", "pipe_metal"),
                force=args.force_compile,
            )
            build_dirs[n] = bdir
            work_dirs[n] = user_work_dir(f"lam_vof_{n}_{digest}")
            if n == res_list[-1]:
                msl_src = os.path.join(bdir, "pipeline.metal")
                if os.path.exists(msl_src):
                    with open(msl_src, "r", encoding="utf-8") as fi:
                        msl = fi.read()
                    saved_msl = os.path.join(VOF_DIR, "generated_vof3d_pipeline.metal")
                    with open(saved_msl, "w", encoding="utf-8") as fo:
                        fo.write(msl)
                    print(f"   Saved {saved_msl} ({msl.count(chr(10)):,} lines of Apple Metal MSL)")
        if need_plic:
            print(f"[Compile] Ensuring Geometric PLIC pipeline for {n}^3 = {n_cells:,} cells ...")
            pdir, pdigest = ensure_cached_pipeline(
                lam_bin,
                CORPUS,
                SCHEDULE_PLIC,
                n_cells,
                prefix=f"lam_vof_plic_{n}",
                required_bins=("pipe_c", "pipe_metal"),
                force=args.force_compile,
            )
            plic_build_dirs[n] = pdir
            work_dirs.setdefault(n, user_work_dir(f"lam_vof_plic_{n}_{pdigest}"))

    # 2. Prepare 64^3 C99 -O3 20-step reference (runs cleanly inside sandbox!)
    parity_info = {}
    if 64 in build_dirs:
        b64 = build_dirs[64]
        w64 = work_dirs[64]
        cells64, _, dx64, dth64, _ = build_leveque_3d_tensor(64, 320)
        dt_dx = (PERIOD_T / 320.0) / dx64
        tail_cic64 = pack_tail_bytes(64, dt_dx, dth64, (0.0, 0.0, 1.0, 1.0))
        in_p64 = os.path.join(w64, "parity_in.bin")
        out_c20 = os.path.join(w64, "out_c20.bin")
        c20_txt = os.path.join(w64, "out_c20.txt")
        if args.force_compile or not (os.path.exists(out_c20) and os.path.exists(c20_txt)):
            write_full_input(in_p64, cells64, tail_cic64)
            print("[Parity C99] Running 20-step (40-dispatch) C99 -O3 reference on 64^3 = 262,144 cells...")
            res_c = subprocess.run([os.path.join(b64, "pipe_c"), in_p64, out_c20, "20"], capture_output=True, text=True, check=True)
            with open(c20_txt, "w", encoding="utf-8") as f:
                f.write(res_c.stdout)
            print("  ", res_c.stdout.strip())

    if args.compile_only:
        print("Compile & C99 reference complete (--compile-only).")
        return

    # Complete 64^3 Metal parity comparison
    if 64 in build_dirs:
        b64 = build_dirs[64]
        w64 = work_dirs[64]
        in_p64 = os.path.join(w64, "parity_in.bin")
        out_c20 = os.path.join(w64, "out_c20.bin")
        out_m20 = os.path.join(w64, "out_m20.bin")
        with open(os.path.join(w64, "out_c20.txt"), "r", encoding="utf-8") as f:
            c20_stdout = f.read()
        res_m = subprocess.run([os.path.join(b64, "pipe_metal"), in_p64, out_m20, "20"], capture_output=True, text=True, check=True)
        print("[Parity Metal]", res_m.stdout.strip())
        mc20 = parse_pipe_metrics(c20_stdout)
        mm20 = parse_pipe_metrics(res_m.stdout)
        ac20, full_c20 = read_alpha_field(out_c20, 64)
        am20, full_m20 = read_alpha_field(out_m20, 64)
        max_a_diff = float(np.max(np.abs(ac20 - am20)))
        max_all_diff = float(np.max(np.abs(full_c20 - full_m20)))
        parity_info = {
            "cpu_c99_1core": mc20,
            "gpu_metal_m1": mm20,
            "gpu_vs_cpu_speedup": round(mc20["ms_per_step"] / mm20["ms_per_step"], 2),
            "max_alpha_diff": max_a_diff,
            "max_all_fields_diff": max_all_diff,
        }
        print(f"   64^3 20-step C99 vs Metal max |diff|: alpha={max_a_diff:.3e}, all={max_all_diff:.3e}, speedup={parity_info['gpu_vs_cpu_speedup']:.2f}x")

    # 3. Full scheme x 3-resolution convergence & ablation matrix
    existing = {}
    out_json = os.path.join(VOF_DIR, "convergence_results.json")
    if args.append_scheme and os.path.exists(out_json):
        with open(out_json, "r", encoding="utf-8") as f:
            existing = json.load(f)

    runs_by_res = existing.get("runs", {})
    grid_meta = existing.get("grids", {})
    slices_128 = existing.get("slices_128", {"diag_mid_y_eq_z": {}, "equator_end_z035": {}})
    if not parity_info and existing.get("parity_64_20step"):
        parity_info = existing["parity_64_20step"]

    for n in res_list:
        n_cells = n ** 3
        base_steps = 5 * n
        bdir = build_dirs.get(n)
        pdir = plic_build_dirs.get(n)
        print(f"\n=== Grid {n}^3 = {n_cells:,} 3D cells ({n_cells * 7:,} floats, base {base_steps} steps = {2 * base_steps:,} GPU dispatches) ===")
        cells_np, alpha0, dx, base_d_theta, div_max = build_leveque_3d_tensor(n, base_steps)
        dv = dx ** 3
        base_dt = PERIOD_T / base_steps
        vol0 = float(np.sum(alpha0, dtype=np.float64) * dv)
        init_blur_cells = int(np.sum((alpha0 > 0.1) & (alpha0 < 0.9)))
        init_thick = (init_blur_cells * (dx ** 2)) / SPHERE_AREA

        grid_meta[str(n)] = {
            "n": n,
            "cells": n_cells,
            "state_floats": n_cells * 7,
            "buffer_mb": round((n_cells * 7 * 4) / (1024 * 1024), 2),
            "dx": dx,
            "dt": base_dt,
            "dt_over_dx": round(base_dt / dx, 4),
            "steps": base_steps,
            "dispatches": 2 * base_steps,
            "total_cell_dispatches": n_cells * 2 * base_steps,
            "initial_vol": vol0,
            "exact_sphere_vol": SPHERE_EXACT_VOL,
            "max_discrete_div_phi0": div_max,
            "initial_diffuse_cells": init_blur_cells,
            "initial_thickness_cells": round(init_thick, 3),
        }

        if n == 128 and "initial" not in slices_128.get("diag_mid_y_eq_z", {}):
            idx_d = np.arange(n)
            iz_eq = int(0.35 * n)
            slices_128["iz_equator"] = iz_eq
            slices_128["z_equator"] = round((iz_eq + 0.5) * dx, 5)
            slices_128["diag_mid_y_eq_z"]["initial"] = np.round(alpha0[:, idx_d, idx_d], 3).tolist()
            slices_128["equator_end_z035"]["initial"] = np.round(alpha0[:, :, iz_eq], 3).tolist()

        runs_by_res.setdefault(str(n), {})
        wdir = work_dirs[n]
        in_bin = os.path.join(wdir, "run_in.bin")
        mid_bin = os.path.join(wdir, "run_mid.bin")
        end_bin = os.path.join(wdir, "run_end.bin")

        for sc_key, sc_label, sc_tuple, sub_fac in SCHEMES:
            if args.append_scheme and sc_key != args.append_scheme:
                continue
            is_plic = (sc_key == "plic_myc_wy")
            run_bdir = pdir if is_plic else bdir
            n_steps = base_steps * sub_fac
            half_steps = n_steps // 2
            # PLIC pipeline executes 2 Strang-symmetric steps (`xyz` + `zyx`) per invocation.
            if is_plic and half_steps % 2 != 0:
                raise ValueError(f"PLIC Strang alternation requires even half_steps, got half_steps={half_steps} for N={n}")
            pipe_half_iters = (half_steps // 2) if is_plic else half_steps
            d_theta = math.pi / n_steps
            dt_dx = (PERIOD_T / n_steps) / dx
            cells_np[..., 1] = np.float32(0.5 * d_theta)
            tail = pack_tail_bytes(n, dt_dx, d_theta, sc_tuple)
            write_full_input(in_bin, cells_np, tail)

            # First half: t = 0 -> T/2 (maximum 3D spiral pancake deformation)
            r1 = subprocess.run([os.path.join(run_bdir, "pipe_metal"), in_bin, mid_bin, str(pipe_half_iters)], capture_output=True, text=True, check=True)
            m1 = parse_pipe_metrics(r1.stdout)
            alpha_mid, _ = read_alpha_field(mid_bin, n)
            mid_blur_cells = int(np.sum((alpha_mid > 0.1) & (alpha_mid < 0.9)))
            mid_smooth_vol = float(np.sum(4.0 * np.clip(alpha_mid, 0.0, 1.0) * (1.0 - np.clip(alpha_mid, 0.0, 1.0)), dtype=np.float64) * dv)

            # Append static tail in place (36 bytes, zero buffer copy) and run second half: t = T/2 -> T
            with open(mid_bin, "ab") as fm:
                fm.write(tail)
            r2 = subprocess.run([os.path.join(run_bdir, "pipe_metal"), mid_bin, end_bin, str(pipe_half_iters)], capture_output=True, text=True, check=True)
            m2 = parse_pipe_metrics(r2.stdout)
            alpha_end, _ = read_alpha_field(end_bin, n)

            gpu_ms = m1["total_or_gpu_ms"] + m2["total_or_gpu_ms"]
            wall_ms = m1["wall_ms"] + m2["wall_ms"]
            ms_per_step = gpu_ms / n_steps
            mcups = (n_steps * n_cells) / (gpu_ms * 1000.0)
            # Schedule-stage dispatches/step matches `pipe_metal`'s `dispatches_per_step` (2 for MULES;
            # 1 for PLIC since 1 pipeline iter runs 2 steps = 2 stages). Internal compiler-ledger dispatches
            # are 11/step for `vof4_plic_{xyz,zyx}` (recorded separately for transparency).
            stage_dispatches_per_step = (m1["dispatches_per_step"] / 2.0) if is_plic else float(m1["dispatches_per_step"])
            internal_dispatches_per_step = 11 if is_plic else int(m1["dispatches_per_step"])
            mdups = mcups * stage_dispatches_per_step
            # Lower-bound DRAM bandwidth: 7 floats read + 7 floats written = 56 bytes/cell/stage
            min_bw_gbs = (mdups * 1e6 * 56.0) / 1e9

            l1_err = float(np.sum(np.abs(alpha_end.astype(np.float64) - alpha0.astype(np.float64))) * dv)
            rel_l1_pct = 100.0 * (l1_err / vol0)
            vol_end = float(np.sum(alpha_end, dtype=np.float64) * dv)
            rel_dvol = (vol_end - vol0) / vol0
            end_blur_cells = int(np.sum((alpha_end > 0.1) & (alpha_end < 0.9)))
            end_thick_cells = (end_blur_cells * (dx ** 2)) / SPHERE_AREA
            end_smooth_thick = float(
                (np.sum(4.0 * np.clip(alpha_end, 0.0, 1.0) * (1.0 - np.clip(alpha_end, 0.0, 1.0)), dtype=np.float64) * dv)
                / (SPHERE_AREA * dx)
            )
            a_min = float(np.min(alpha_end))
            a_max = float(np.max(alpha_end))

            runs_by_res[str(n)][sc_key] = {
                "scheme": sc_key,
                "label": sc_label,
                "l1_error": l1_err,
                "rel_l1_pct": round(rel_l1_pct, 3),
                "mid_diffuse_cells": mid_blur_cells,
                "mid_smooth_blur_vol": mid_smooth_vol,
                "end_diffuse_cells": end_blur_cells,
                "end_thickness_cells": round(end_thick_cells, 3),
                "end_smooth_thickness_cells": round(end_smooth_thick, 3),
                "alpha_min": a_min,
                "alpha_max": a_max,
                "vol_end": vol_end,
                "rel_vol_drift": rel_dvol,
                "gpu_ms": round(gpu_ms, 2),
                "wall_ms": round(wall_ms, 2),
                "ms_per_step": round(ms_per_step, 4),
                "mcups": round(mcups, 2),
                "mdups": round(mdups, 2),
                "stage_dispatches_per_step": stage_dispatches_per_step,
                "internal_dispatches_per_step": internal_dispatches_per_step,
                "conservative_dram_bw_gbs": round(min_bw_gbs, 2),
            }
            print(
                f"  {sc_label:38s} | L1={l1_err:.4e} ({rel_l1_pct:6.2f}%) | "
                f"thick={end_thick_cells:4.2f}c (blur mid/end={mid_blur_cells:6d}/{end_blur_cells:5d}) | "
                f"a=[{a_min:.4f},{a_max:.4f}] | dV/V0={rel_dvol:+.2e} | {mdups:6.1f} MDUPS ({gpu_ms/1000.0:.2f}s)"
            )

            if n == 128 and sc_key in ("upwind", "van_leer", "weller_3d", "cicsam_3d", "cicsam_3d_sub3", "plic_myc_wy"):
                idx_d = np.arange(n)
                iz_eq = slices_128["iz_equator"]
                slices_128["diag_mid_y_eq_z"][sc_key] = np.round(alpha_mid[:, idx_d, idx_d], 3).tolist()
                slices_128["equator_end_z035"][sc_key] = np.round(alpha_end[:, :, iz_eq], 3).tolist()

        # Clean up large temporary binary files in per-user work dir
        for tmpf in (in_bin, mid_bin, end_bin):
            if os.path.exists(tmpf):
                os.remove(tmpf)

    # 4. Compute empirical grid-convergence rates p across resolutions
    convergence = {}
    if len(res_list) >= 2:
        for sc_key, sc_label, _, _ in SCHEMES:
            if any(sc_key not in runs_by_res.get(str(n), {}) for n in res_list):
                continue
            errs = [runs_by_res[str(n)][sc_key]["l1_error"] for n in res_list]
            p_fit = fit_convergence_order(res_list, errs)
            pair_orders = {}
            for i in range(len(res_list) - 1):
                n1, n2 = res_list[i], res_list[i + 1]
                e1, e2 = errs[i], errs[i + 1]
                pair_orders[f"p_{n1}_{n2}"] = round(math.log(e1 / e2) / math.log(n2 / n1), 3)
            convergence[sc_key] = {
                "label": sc_label,
                "order_fit": round(p_fit, 3),
                **pair_orders,
            }

    print("\n=== Empirical Grid-Convergence Orders & 128^3 Ablation Summary ===")
    for sc_key, sc_label, _, _ in SCHEMES:
        if sc_key not in runs_by_res.get(str(res_list[-1]), {}):
            continue
        c = convergence.get(sc_key, {})
        r_finest = runs_by_res[str(res_list[-1])][sc_key]
        print(f"  {sc_label:52s} | order p_fit = {c.get('order_fit', 0.0):.3f} | finest rel_L1 = {r_finest['rel_l1_pct']:.2f}% | thick = {r_finest['end_thickness_cells']:.2f} cells")

    summary = {
        "corpus_stats": {
            "sloc": 43,
            "dictionary_words": 41,
            "total_lexemes": 1051,
            "expanded_primitive_lexemes": 7988,
            "mdl_compression_ratio": 7.60,
        },
        "benchmark": {
            "name": "LeVeque (1996) 3D Time-Reversing Swirling Deformation of a Sphere",
            "sphere_radius": SPHERE_R,
            "sphere_center": list(SPHERE_CENTER),
            "period_T": PERIOD_T,
            "cfl_max": 0.60,
        },
        "parity_64_20step": parity_info,
        "grids": grid_meta,
        "runs": runs_by_res,
        "convergence": convergence,
        "slices_128": slices_128 if 128 in res_list else {},
    }

    out_json = os.path.join(VOF_DIR, "convergence_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f)
    if args.write_results_md and set(res_list) >= {64, 96, 128}:
        out_md = os.path.join(VOF_DIR, "RESULTS.md")
        write_markdown_summary(out_md, summary)
        print(f"Updated {out_md} (--write-results-md).")
    print(f"\nSaved {out_json} ({os.path.getsize(out_json):,} bytes)!")


if __name__ == "__main__":
    main()
