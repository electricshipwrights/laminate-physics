#!/usr/bin/env python3
"""
High-Resolution Coupled Two-Phase Benchmark (Step 5):
1.11-Million-Cell (`192 x 72 x 80 = 1,105,920` 3D Cells = `11,059,200` State Floats, `dx = 2.0 cm`)
3D Shallow-Submergence Hydrofoil Wave-Breaking & Yawed Surface-Piercing T-Strut Ventilation Study
on Apple M1 Metal GPU (Laminate `interfoam.lam`, 19 dispatches/step).

Compares 3 coupled 1.11M-cell 3D free-surface runs using the exact same compiled Metal GPU binary:
  1. `deep_cicsam`    : Deep submergence (h/C = 0.75) + 3D Isotropic CICSAM (`c_alpha = 1.0`)
  2. `shallow_cicsam` : Shallow breaking regime (h/C = 0.28, Duncan 1983) + 3D Isotropic CICSAM (`c_alpha = 1.0`)
  3. `shallow_tvd`    : Shallow breaking regime (h/C = 0.28) + Unsharpened Van Leer TVD (`c_alpha = 0.0`)
"""
import argparse
import json
import math
import os
import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lam_cache import (
    compute_source_digest,
    ensure_cached_kernel,
    ensure_cached_pipeline,
    invalidate_work_digest,
    user_work_dir,
    verify_work_digest,
    write_work_digest,
)
from lam_cli import find_lam_bin
from lam_sim import eval_volume_drift, parse_fault_bits
import re
import struct
import subprocess
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IF_DIR = os.path.join(ROOT, "lam_interfoam")
CORPUS = os.path.join(IF_DIR, "interfoam.lay")
PROBS = os.path.join(IF_DIR, "problems.json")
SCHEDULE = "if2_mom_sa_predict:1,if3_prgh_rhs_init:1,if4_prgh_poisson:14,if5_vof_vel_step:1"
DISP_PER_STEP = 17

GRAV = 9.81
RHO_A = 1.2
DRHO = 998.8


def parse_pipe_metrics(stdout):
    m = re.search(
        r"steps=(\d+)\s+dispatches_per_step=(\d+)\s+cells=(\d+)\s+"
        r"(?:total_ms=([\d.]+)|gpu_ms=([\d.]+)\s+wall_ms=([\d.]+))\s+"
        r"ms_per_step=([\d.]+)\s+MCUPS=([\d.]+)\s+MDUPS=([\d.]+)",
        stdout,
    )
    if not m:
        raise RuntimeError(f"Could not parse pipeline output:\n{stdout}")
    flt = parse_fault_bits(stdout, "pipe")
    return {
        "steps": int(m.group(1)),
        "dispatches_per_step": int(m.group(2)),
        "cells": int(m.group(3)),
        "total_or_gpu_ms": float(m.group(4) or m.group(5)),
        "wall_ms": float(m.group(6) or m.group(4)),
        "ms_per_step": float(m.group(7)),
        "mcups": float(m.group(8)),
        "mdups": float(m.group(9)),
        "fault": flt,
    }


def pack_tail_bytes(dims, cfg):
    nx, ny, nz = dims
    dt, dx, u_inf, c_alpha, omega_j, beta_hb = cfg
    return struct.pack(
        "<9f",
        float(nx), float(ny), float(nz),
        float(dt), float(dx), float(u_inf), float(c_alpha), float(omega_j), float(beta_hb),
    )


def write_full_input(path, cells_np, tail_bytes):
    with open(path, "wb") as f:
        cells_np.tofile(f)
        f.write(tail_bytes)


def read_state_tensor(bin_path, nx, ny, nz):
    n_floats = nx * ny * nz * 10
    with open(bin_path, "rb") as f:
        raw = f.read(n_floats * 4)
    return np.frombuffer(raw, dtype=np.float32).reshape((nx, ny, nz, 10))


def build_1m_towing_state(nx=192, ny=72, nz=80, dx=0.020, u_inf=1.85, h_over_c=0.28):
    """
    Constructs the 1,105,920-cell (3.84 m x 1.44 m x 1.60 m, dx = 2.0 cm) 3D free-surface
    towing tank with:
      - Calm waterplane at `z_ref = 1.00 m` (50 cells water depth, 30 cells air headroom)
      - Pitched NACA-4415 cambered hydrofoil (`chord = 0.56 m` = 28 cells, `aoa = 12 deg`,
        `span |y| <= 0.44 m`, submergence `h = h_over_c * chord` below `z_ref`)
      - Surface-piercing vertical NACA-0015 T-strut (`chord = 0.40 m` = 20 cells, leeway yaw `7 deg`)
        connecting `z_foil` through `z_ref = 1.00 m` up into air `z = 1.46 m`!
    """
    ix, iy, iz = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    x = (ix + 0.5) * dx
    y = (iy + 0.5) * dx - 0.5 * ny * dx  # [-0.72, +0.72 m]
    z = (iz + 0.5) * dx                  # [ 0.00, +1.60 m]

    z_ref = 1.00
    gz = (GRAV * (z - z_ref)).astype(np.float32)

    bc = np.zeros((nx, ny, nz), dtype=np.float32)
    # Smooth quadratic inlet (10 cells) and outlet (18 cells) wave-damping sponge zones
    for i in range(nx):
        if i < 10:
            bc[i, :, :] = ((10 - i) / 10.0) ** 2 * 0.65
        elif i >= nx - 18:
            bc[i, :, :] = ((i - (nx - 18) + 1) / 18.0) ** 2 * 0.65

    bc[:, 0, :] = -1.0
    bc[:, -1, :] = -1.0
    bc[:, :, 0] = -1.0
    bc[:, 1:-1, -1] = -2.0

    chord = 0.56
    h_sub = h_over_c * chord
    z_foil = z_ref - h_sub
    x_foil = 1.24
    aoa = math.radians(12.0)

    dx_f = x - x_foil
    dz_f = z - z_foil
    xr = dx_f * math.cos(aoa) - dz_f * math.sin(aoa) + 0.5 * chord
    zr = dx_f * math.sin(aoa) + dz_f * math.cos(aoa)
    xi = np.clip(xr / chord, 0.0, 1.0)
    yt = 5.0 * 0.15 * chord * (
        0.2969 * np.sqrt(xi) - 0.1260 * xi - 0.3516 * xi**2 + 0.2843 * xi**3 - 0.1015 * xi**4
    )
    yc = 0.04 * chord * np.where(
        xi < 0.4,
        (2 * 0.4 * xi - xi**2) / 0.16,
        ((1 - 2 * 0.4) + 2 * 0.4 * xi - xi**2) / 0.36,
    )
    in_foil = (xr >= 0.0) & (xr <= chord) & (np.abs(y) <= 0.44) & (zr >= yc - yt - 0.008) & (zr <= yc + yt + 0.008)

    # Yawed surface-piercing vertical NACA-0015 T-strut (leeway beta = 7 deg -> induces suction-side ventilation pocket!)
    c_st = 0.40
    yaw = math.radians(7.0)
    dx_s = x - x_foil
    dy_s = y
    xs_rot = dx_s * math.cos(yaw) + dy_s * math.sin(yaw) + 0.45 * c_st
    ys_rot = -dx_s * math.sin(yaw) + dy_s * math.cos(yaw)
    xs_n = np.clip(xs_rot / c_st, 0.0, 1.0)
    ys_half = 5.0 * 0.15 * c_st * (
        0.2969 * np.sqrt(xs_n) - 0.1260 * xs_n - 0.3516 * xs_n**2 + 0.2843 * xs_n**3 - 0.1015 * xs_n**4
    ) + 0.008
    in_strut = (xs_rot >= 0.0) & (xs_rot <= c_st) & (np.abs(ys_rot) <= ys_half) & (z >= z_foil) & (z <= 1.46)

    craft_mask = in_foil | in_strut
    bc[craft_mask] = -1.25

    is_fluid = (bc > -0.5).astype(np.float32)
    is_atm = (bc < -1.75).astype(np.float32)

    alpha = ((gz < 0.0).astype(np.float32)) * is_fluid
    nu_t = np.full((nx, ny, nz), 8.0e-5, dtype=np.float32) * is_fluid
    u_vel = np.full((nx, ny, nz), u_inf, dtype=np.float32) * (is_fluid + is_atm)
    zeros = np.zeros((nx, ny, nz), dtype=np.float32)
    ones = np.ones((nx, ny, nz), dtype=np.float32)

    cells = np.stack([alpha, nu_t, gz, bc, u_vel, zeros, zeros, zeros, ones, ones], axis=-1).astype(np.float32)
    return cells, in_foil, in_strut, z_ref, z_foil, x, y, z


def analyze_final_state(st, in_foil, in_strut, dx, z_ref, u_inf, z_g, x_g, y_g):
    nx, ny, nz, _ = st.shape
    a3 = st[..., 0]
    bc3 = st[..., 3]
    is_fl = bc3 > -0.5

    strut_cols = np.any(in_strut, axis=2)
    foil_cols = np.any(in_foil, axis=2)

    # 2D wave elevation map eta(x, y) [mm]
    solid_sub_z = np.sum(((bc3[:, :, 1:-1] < -0.5) & (st[:, :, 1:-1, 2] < 0.0)).astype(np.float32), axis=2) * dx
    eta_mm = ((np.sum(a3 * dx, axis=2) + solid_sub_z + dx) - z_ref) * 1000.0
    clean = ~strut_cols
    clean[:10, :] = False
    clean[-18:, :] = False
    clean[:, :2] = False
    clean[:, -2:] = False

    eta_min = float(np.min(eta_mm[clean]))
    eta_max = float(np.max(eta_mm[clean]))

    # Maximum wave slope |d(eta)/dx| along mid-semispan foil wake (`iy_semi`, x in [1.0, 3.2 m])
    iy_semi = int(round(0.5 * ny + 0.22 / dx))  # y = +0.22 m (cleanly through mid-semispan of hydrofoil!)
    eta_semi_m = eta_mm[12:-20, iy_semi] / 1000.0
    max_wave_slope = float(np.max(np.abs(np.diff(eta_semi_m)) / dx))

    # Strut suction-side air-ventilation drawdown depth [mm below z_ref = 1.00 m]:
    # Inspect fluid cells within 3 cells (6 cm) of the piercing T-strut below calm waterplane `z < z_ref`
    # where air volume fraction `(1 - alpha) > 0.5` (`alpha < 0.5`)!
    strut_near_xy = np.zeros((nx, ny), dtype=bool)
    for ox in range(-3, 4):
        for oy in range(-3, 4):
            strut_near_xy |= np.roll(np.roll(strut_cols, ox, axis=0), oy, axis=1)
    vent_mask = is_fl & strut_near_xy[:, :, None] & (z_g < z_ref) & (a3 < 0.50)
    if np.any(vent_mask):
        z_min_vent = float(np.min(z_g[vent_mask]))
        vent_depth_mm = round((z_ref - z_min_vent) * 1000.0, 1)
        vent_pocket_vol_cm3 = round(float(np.sum(1.0 - a3[vent_mask]) * (dx ** 3) * 1e6), 2)
    else:
        vent_depth_mm = 0.0
        vent_pocket_vol_cm3 = 0.0

    # Interface sharpness across active test section (`ix in [12, nx-20]`):
    active_a = a3[12:-20, 2:-2, 1:-1]
    diffuse_cells = int(np.sum((active_a > 0.1) & (active_a < 0.9)))
    planform_cells = (nx - 32) * (ny - 4)
    eff_interface_thickness_cells = round(diffuse_cells / float(planform_cells), 3)

    # Extract compact slices for interactive visualization:
    # 1) Mid-semispan vertical slice (x-z at y = +0.22 m, subsampled 2x in x to 96x80 for compact JSON, or full 192x80? 96x80 = 7,680 floats!)
    sl_a = st[::2, iy_semi, :, 0]
    sl_spd = np.sqrt(st[::2, iy_semi, :, 4]**2 + st[::2, iy_semi, :, 5]**2 + st[::2, iy_semi, :, 6]**2) / u_inf
    sl_bc = st[::2, iy_semi, :, 3]

    # 2) Horizontal waterplane / ventilation slice at z = z_ref - 0.05 m (`iz_vent` = 5 cm below calm surface!)
    iz_vent = int(round((z_ref - 0.05) / dx - 0.5))
    wp_a = st[::2, :, iz_vent, 0]
    wp_bc = st[::2, :, iz_vent, 3]

    return {
        "eta_trough_mm": round(eta_min, 1),
        "eta_crest_mm": round(eta_max, 1),
        "max_wave_slope_deta_dx": round(max_wave_slope, 4),
        "strut_ventilation_depth_mm": vent_depth_mm,
        "strut_ventilation_vol_cm3": vent_pocket_vol_cm3,
        "diffuse_cells_active": diffuse_cells,
        "eff_interface_thickness_cells": eff_interface_thickness_cells,
        "free_surface_xy_96x72": {
            "nx": nx // 2,
            "ny": ny,
            "dx_x_m": dx * 2,
            "dx_y_m": dx,
            "eta_mm": np.round(eta_mm[::2, :], 1).tolist(),
            "strut_mask": strut_cols[::2, :].astype(int).tolist(),
            "foil_mask": foil_cols[::2, :].astype(int).tolist(),
        },
        "semispan_xz_96x80": {
            "nx": nx // 2,
            "nz": nz,
            "iy_semi": iy_semi,
            "y_m": round(float(y_g[0, iy_semi, 0]), 3),
            "z_ref_cell": z_ref / dx,
            "alpha": np.round(sl_a, 3).tolist(),
            "speed_ratio": np.round(sl_spd, 3).tolist(),
            "solid": ((sl_bc < -0.5) & (sl_bc > -1.75)).astype(int).tolist(),
        },
        "subsurface_vent_xy_96x72": {
            "iz": iz_vent,
            "z_below_surface_mm": round((z_ref - (iz_vent + 0.5) * dx) * 1000.0, 1),
            "alpha": np.round(wp_a, 3).tolist(),
            "solid": ((wp_bc < -0.5) & (wp_bc > -1.75)).astype(int).tolist(),
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compile-only", action="store_true")
    ap.add_argument("--force-compile", action="store_true")
    ap.add_argument("--max-vol-drift", type=float, default=0.05, help="Fail if |dV/V0| exceeds this relative threshold")
    args = ap.parse_args()

    nx, ny, nz = 192, 72, 80
    n_cells = nx * ny * nz  # 1,105,920 3D cells = 11,059,200 state floats!
    dx = 0.020
    dt = 0.00080
    u_inf = 1.85
    dims = (nx, ny, nz)

    lam_bin = find_lam_bin(ROOT)
    print(f"1. Ensuring {DISP_PER_STEP}-dispatch/step Laminate interFoam pipeline for {nx}x{ny}x{nz} = {n_cells:,} cells ({n_cells*10:,} floats)...")
    pipe_dir, _ = ensure_cached_pipeline(
        lam_bin, CORPUS, SCHEDULE, n_cells, prefix="lam_if_vent1m", force=args.force_compile,
    )
    diag_dir = ensure_cached_kernel(
        lam_bin,
        CORPUS,
        "if6_two_phase_forces",
        prefix="lam_if_vent1m_diag",
        required_bins=("bench_c", "bench_metal"),
        dims=f"N={n_cells}",
        force=args.force_compile,
    )
    work_dir = user_work_dir("if_vent1m")

    pipe_c = os.path.join(pipe_dir, "pipe_c")
    pipe_m = os.path.join(pipe_dir, "pipe_metal")
    diag_m = os.path.join(diag_dir, "bench_metal")

    # 5-step C99 -O3 baseline on 1,105,920 cells inside sandbox
    work_digest = compute_source_digest(
        lam_bin,
        CORPUS,
        f"vent_work:{SCHEDULE}:N={n_cells}",
        extra_files=[os.path.abspath(__file__)],
    )
    c5_txt = os.path.join(work_dir, "out_c5.txt")
    out_c5 = os.path.join(work_dir, "out_c5.bin")
    in_c5 = os.path.join(work_dir, "in_c5.bin")
    c5_fresh = False
    if not args.force_compile and os.path.exists(in_c5) and os.path.exists(c5_txt) and os.path.exists(out_c5):
        try:
            verify_work_digest(work_dir, work_digest, context="run_interfoam_ventilation c5")
            c5_fresh = True
        except RuntimeError:
            c5_fresh = False
    if not c5_fresh:
        invalidate_work_digest(work_dir)
        cells_sh, _, _, _, _, _, _, _ = build_1m_towing_state(nx, ny, nz, dx, u_inf, 0.28)
        tail_sh = pack_tail_bytes(dims, (dt, dx, u_inf, 1.0, 0.75, 0.45))
        write_full_input(in_c5, cells_sh, tail_sh)
        print("2. Running 5-step (105-dispatch) C99 -O3 reference on 1,105,920 cells...")
        res_c = subprocess.run([pipe_c, in_c5, out_c5, "5"], capture_output=True, text=True, check=True)
        with open(c5_txt, "w", encoding="utf-8") as f:
            f.write(res_c.stdout)
        write_work_digest(work_dir, work_digest, context="run_interfoam_ventilation c5")
        print("  ", res_c.stdout.strip())

    if args.compile_only:
        return

    with open(c5_txt, "r", encoding="utf-8") as f:
        mc5 = parse_pipe_metrics(f.read())

    if not os.path.exists(in_c5):
        cells_sh, _, _, _, _, _, _, _ = build_1m_towing_state(nx, ny, nz, dx, u_inf, 0.28)
        write_full_input(in_c5, cells_sh, pack_tail_bytes(dims, (dt, dx, u_inf, 1.0, 0.75, 0.45)))
    out_m5 = os.path.join(work_dir, "out_m5.bin")
    res_m5 = subprocess.run([pipe_m, in_c5, out_m5, "5"], capture_output=True, text=True, check=True)
    print("  ", res_m5.stdout.strip())
    arr_c5 = read_state_tensor(out_c5, nx, ny, nz)
    arr_m5 = read_state_tensor(out_m5, nx, ny, nz)
    max_a_diff5 = float(np.max(np.abs(arr_c5[..., 0] - arr_m5[..., 0])))
    max_all_diff5 = float(np.max(np.abs(arr_c5 - arr_m5)))
    print(f"   5-step (105-dispatch) 1.11M-cell C99 vs Metal max |diff|: alpha={max_a_diff5:.3e}, all={max_all_diff5:.3e}")

    CASES = [
        ("deep_cicsam",    "Deep Submergence (h/C = 0.75) + 3D CICSAM",         0.75, 1.0),
        ("shallow_cicsam", "Shallow Breaking (h/C = 0.28) + 3D CICSAM",         0.28, 1.0),
        ("shallow_tvd",    "Shallow Breaking (h/C = 0.28) + Unsharpened TVD",   0.28, 0.0),
    ]

    total_steps = 480  # t = 0.384 s (480 * 21 = 10,080 dispatches = 11.15 Billion cell-dispatches per case!)
    chunk_steps = 80
    n_chunks = total_steps // chunk_steps

    cases_out = {}
    vol_violations = []
    cur_in = os.path.join(work_dir, "case_in.bin")
    state_tmp = os.path.join(work_dir, "case_state.bin")
    diag_out = os.path.join(work_dir, "case_diag.bin")

    for c_key, c_label, h_oc, c_alpha in CASES:
        print(f"\n=== Running 1.11M-Cell Case `{c_key}`: {c_label} ({total_steps} steps = {total_steps * DISP_PER_STEP:,} dispatches) ===")
        cells_np, in_foil, in_strut, z_ref, z_foil, x_g, y_g, z_g = build_1m_towing_state(nx, ny, nz, dx, u_inf, h_oc)
        vol0 = float(np.sum(cells_np[..., 0], dtype=np.float64) * (dx ** 3))
        cfg = (dt, dx, u_inf, c_alpha, 0.75, 0.45)
        tail = pack_tail_bytes(dims, cfg)
        write_full_input(cur_in, cells_np, tail)

        tot_gpu_ms = 0.0
        tot_wall_ms = 0.0
        hist = []
        for ch in range(1, n_chunks + 1):
            step_num = ch * chunk_steps
            r = subprocess.run([pipe_m, cur_in, state_tmp, str(chunk_steps)], capture_output=True, text=True, check=True)
            mm = parse_pipe_metrics(r.stdout)
            tot_gpu_ms += mm["total_or_gpu_ms"]
            tot_wall_ms += mm["wall_ms"]

            with open(state_tmp, "ab") as fa:
                fa.write(tail)
            os.replace(state_tmp, cur_in)

            r_dg = subprocess.run([diag_m, cur_in, diag_out, "1"], capture_output=True, text=True, check=True)
            parse_fault_bits(r_dg.stdout, f"ventilation/{c_key} diag step={step_num}")
            with open(diag_out, "rb") as fd:
                wv, ke, px, pz, fx, fz = struct.unpack("<6f", fd.read(24))
            rel_dvol, v_err = eval_volume_drift(vol0, wv, args.max_vol_drift, f"ventilation/{c_key} step={step_num}")
            if v_err is not None:
                vol_violations.append(v_err)
            hist.append({
                "step": step_num,
                "t_sec": round(step_num * dt, 4),
                "water_vol_m3": round(wv, 5),
                "rel_vol_drift": rel_dvol,
                "craft_drag_fx_N": round(fx, 2),
                "craft_lift_fz_N": round(fz, 2),
                "kinetic_energy_J": round(ke, 2),
            })
            print(f"   step {step_num:3d} (t={step_num*dt:.3f}s): Drag Fx={fx:7.2f} N, Lift Fz={fz:7.2f} N, Vol={wv:.4f} m^3 (dV/V0={rel_dvol:+.2e})")

        st_final = read_state_tensor(cur_in, nx, ny, nz)
        analysis = analyze_final_state(st_final, in_foil, in_strut, dx, z_ref, u_inf, z_g, x_g, y_g)

        ms_per_step = tot_gpu_ms / total_steps
        mcups = (total_steps * n_cells) / (tot_gpu_ms * 1000.0)
        mdups = mcups * DISP_PER_STEP
        h_sub = h_oc * 0.56

        print(
            f"   -> Final `{c_key}`: eta=[{analysis['eta_trough_mm']:+.1f}, {analysis['eta_crest_mm']:+.1f}] mm, "
            f"max_slope={analysis['max_wave_slope_deta_dx']:.3f}, vent_depth={analysis['strut_ventilation_depth_mm']:.1f} mm, "
            f"thickness={analysis['eff_interface_thickness_cells']:.2f} cells ({analysis['diffuse_cells_active']:,} blur cells), "
            f"{mdups:.1f} MDUPS ({tot_gpu_ms/1000.0:.2f}s)"
        )

        cases_out[c_key] = {
            "label": c_label,
            "h_over_c": h_oc,
            "submergence_m": round(h_sub, 4),
            "froude_chord": round(u_inf / math.sqrt(GRAV * 0.56), 3),
            "froude_submergence": round(u_inf / math.sqrt(GRAV * h_sub), 3),
            "c_alpha": c_alpha,
            "foil_cells": int(np.sum(in_foil)),
            "strut_cells": int(np.sum(in_strut)),
            "gpu_ms": round(tot_gpu_ms, 2),
            "wall_ms": round(tot_wall_ms, 2),
            "ms_per_step": round(ms_per_step, 4),
            "mcups": round(mcups, 2),
            "mdups": round(mdups, 2),
            "final_drag_fx_N": hist[-1]["craft_drag_fx_N"],
            "final_lift_fz_N": hist[-1]["craft_lift_fz_N"],
            "history": hist,
            **analysis,
        }

    for tmpf in (in_c5, out_c5, out_m5, cur_in, diag_out):
        if os.path.exists(tmpf):
            os.remove(tmpf)

    best_mdups = max(c["mdups"] for c in cases_out.values())
    best_ms = min(c["ms_per_step"] for c in cases_out.values())
    speedup = mc5["ms_per_step"] / best_ms

    summary = {
        "benchmark": "1.11M-Cell 3D Shallow-Submergence Hydrofoil Wave-Breaking & Yawed T-Strut Ventilation Study",
        "grid": {
            "nx": nx, "ny": ny, "nz": nz,
            "cells": n_cells,
            "state_floats": n_cells * 10,
            "buffer_mb": round((n_cells * 10 * 4) / (1024 * 1024), 2),
            "dx_m": dx,
            "dt_s": dt,
            "u_inf_mps": u_inf,
            "chord_m": 0.56,
            "strut_chord_m": 0.40,
            "strut_yaw_deg": 7.0,
            "steps_per_case": total_steps,
            "dispatches_per_step": DISP_PER_STEP,
            "cell_dispatches_per_case": total_steps * DISP_PER_STEP * n_cells,
        },
        "cpu_c99_1core": mc5,
        "peak_gpu_mdups": round(best_mdups, 2),
        "gpu_vs_cpu_speedup": round(speedup, 2),
        "conservative_dram_bw_gbs": round((best_mdups * 1e6 * 80.0) / 1e9, 2),
        "parity_5step_105disp": {
            "max_alpha_diff": max_a_diff5,
            "max_all_fields_diff": max_all_diff5,
        },
        "cases": cases_out,
        "volume_drift_gate": {
            "max_rel_drift": args.max_vol_drift,
            "passed": len(vol_violations) == 0,
            "violations": vol_violations,
        },
    }

    out_json = os.path.join(IF_DIR, "ventilation_1m_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f)
    print(f"\nSaved {out_json} ({os.path.getsize(out_json):,} bytes)! Peak 1.11M-cell M1 GPU = {best_mdups:.2f} MDUPS ({speedup:.2f}x CPU)!")
    if vol_violations:
        raise RuntimeError("Volume conservation gate failed:\n  " + "\n  ".join(vol_violations))


if __name__ == "__main__":
    main()
