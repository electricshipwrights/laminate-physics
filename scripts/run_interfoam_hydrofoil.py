#!/usr/bin/env python3
"""
Step 6 Flagship 3D Naval Hydrodynamics Benchmark:
3D Two-Phase Free-Surface `interFoam` Towing Tank — Submerged Cambered NACA-4415 Hydrofoil
(alpha = 11 deg, h/C = 0.375) + Surface-Piercing NACA-0012 Vertical T-Strut
(`96 x 48 x 48 = 221,184` 3D cells = `2,211,840` state floats, 833.3:1 water-air density ratio,
17 GPU PIMPLE/MULES/Poisson kernel dispatches per physical time step = `3,760,128` cell-dispatches/step).
"""
import argparse
import json
import math
import os
import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lam_cache import ensure_cached_kernel, ensure_cached_pipeline, user_work_dir
from lam_cli import find_lam_bin
from lam_sim import eval_volume_drift, parse_fault_bits
import re
import struct
import subprocess
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from gen_lam_interfoam import GRAV, RHO_A, DRHO, pack_input_binary
from run_interfoam_dambreak import parse_pipe_metrics, read_state_tensor, append_static_tail

IF_DIR = os.path.join(ROOT, "lam_interfoam")
CORPUS = os.path.join(IF_DIR, "interfoam.lay")
PROBS  = os.path.join(IF_DIR, "problems.json")
SCHEDULE = "if2_mom_sa_predict:1,if3_prgh_rhs_init:1,if4_prgh_poisson:12,if5_vof_vel_step:1"


def build_towing_tank_initial_state(nx=96, ny=48, nz=48, dx=0.040, u_inf=1.95):
    ix, iy, iz = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    x = (ix + 0.5) * dx
    y = (iy + 0.5) * dx - 0.5 * ny * dx  # centered in [-0.96, +0.96 m]
    z = (iz + 0.5) * dx

    z_ref = 1.04  # 26 water cells deep (1.04 m), 22 air cells headroom (0.88 m)
    gz = GRAV * (z - z_ref)

    bc = np.zeros((nx, ny, nz), dtype=np.float32)
    # Inlet (ix < 6) and outlet (ix >= nx - 10) quadratic wave-absorption sponge layers
    for i in range(nx):
        sp = 0.0
        if i < 6:
            sp = ((6 - i) / 6.0) ** 2 * 0.65
        elif i >= nx - 10:
            sp = ((i - (nx - 10) + 1) / 10.0) ** 2 * 0.65
        if sp > 0.0:
            bc[i, :, :] = sp

    # Tank sidewalls & floor (-1.0), open top atmosphere (-2.0)
    bc[:, 0, :] = -1.0; bc[:, -1, :] = -1.0
    bc[:, :, 0] = -1.0
    bc[:, 1:-1, -1] = -2.0

    # 1) Submerged pitched NACA-4415 cambered hydrofoil (chord = 0.64 m, alpha = 11 deg, span |y| <= 0.48 m)
    #    Centered at x_c = 1.24 m, z_c = 0.80 m (submergence h = 0.24 m below z_ref = 1.04 m -> h/C = 0.375!)
    chord = 0.64
    aoa = math.radians(11.0)
    dx_f = x - 1.24
    dz_f = z - 0.80
    xr = dx_f * math.cos(aoa) - dz_f * math.sin(aoa) + 0.5 * chord
    zr = dx_f * math.sin(aoa) + dz_f * math.cos(aoa)
    xi = np.clip(xr / chord, 0.0, 1.0)
    yt = 5.0 * 0.16 * chord * (
        0.2969 * np.sqrt(xi) - 0.1260 * xi - 0.3516 * xi**2 + 0.2843 * xi**3 - 0.1015 * xi**4
    )
    yc = 0.04 * chord * np.where(
        xi < 0.4,
        (2 * 0.4 * xi - xi**2) / 0.16,
        ((1 - 2 * 0.4) + 2 * 0.4 * xi - xi**2) / 0.36,
    )
    in_foil = (xr >= 0.0) & (xr <= chord) & (np.abs(y) <= 0.48) & (zr >= yc - yt - 0.012) & (zr <= yc + yt + 0.012)

    # 2) Surface-piercing vertical NACA-0012 T-strut (chord = 0.48 m) piercing z_ref = 1.04 m up to z = 1.56 m
    c_st = 0.48
    xs = (x - 1.00) / c_st
    xs_c = np.clip(xs, 0.0, 1.0)
    ys_half = 5.0 * 0.15 * c_st * (
        0.2969 * np.sqrt(xs_c) - 0.1260 * xs_c - 0.3516 * xs_c**2 + 0.2843 * xs_c**3 - 0.1015 * xs_c**4
    ) + 0.014
    in_strut = (xs >= 0.0) & (xs <= 1.0) & (np.abs(y) <= ys_half) & (z >= 0.80) & (z <= 1.56)

    craft_mask = in_foil | in_strut
    bc[craft_mask] = -1.25  # immersed craft code tracked by @if6_two_phase_forces!

    is_fluid = (bc > -0.5).astype(np.float32)
    is_atm   = (bc < -1.75).astype(np.float32)

    alpha = ((gz < 0.0).astype(np.float32)) * is_fluid
    nu_t  = np.full((nx, ny, nz), 1.0e-4, dtype=np.float32) * is_fluid
    u_vel = np.full((nx, ny, nz), u_inf, dtype=np.float32) * (is_fluid + is_atm)
    zeros = np.zeros((nx, ny, nz), dtype=np.float32)

    cells = np.stack([alpha, nu_t, gz.astype(np.float32), bc, u_vel, zeros, zeros, zeros, zeros, zeros], axis=-1)
    return cells.reshape(-1).tolist(), in_foil, in_strut, z_ref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-vol-drift", type=float, default=0.05, help="Fail if |dV/V0| exceeds this relative threshold")
    args = ap.parse_args()

    nx, ny, nz = 96, 48, 48
    n_cells = nx * ny * nz  # 221,184 cells = 2,211,840 state floats!
    dx = 0.040
    dt = 0.0032
    u_inf = 1.95
    dims = (nx, ny, nz)
    cfg = (dt, dx, u_inf, 1.25, 0.78, 0.58)

    print(f"1. Ensuring 17-dispatch/step 3D interFoam pipeline for {nx}x{ny}x{nz} = {n_cells:,} cells...")
    lam_bin = find_lam_bin(ROOT)
    pipe_dir, _ = ensure_cached_pipeline(lam_bin, CORPUS, SCHEDULE, n_cells, prefix="lam_if_towing")
    diag_dir = ensure_cached_kernel(
        lam_bin,
        CORPUS,
        "if6_two_phase_forces",
        prefix="lam_if_towing_diag",
        required_bins=("bench_c", "bench_metal"),
        dims=f"N={n_cells}",
    )
    work_dir = user_work_dir("if_towing")

    cells_flat, in_foil, in_strut, z_ref = build_towing_tank_initial_state(nx, ny, nz, dx, u_inf)
    init_bin = os.path.join(work_dir, "init.bin")
    pack_input_binary(init_bin, cells_flat, dims, cfg)
    print(f"   Craft solid cells: foil={int(np.sum(in_foil))}, strut={int(np.sum(in_strut))}, total={int(np.sum(in_foil | in_strut))}")

    # 2. 15-step (255 dispatches) single-core C99 -O3 vs Apple M1 Metal GPU parity & speedup
    out_c15 = os.path.join(work_dir, "out_c15.bin")
    out_m15 = os.path.join(work_dir, "out_m15.bin")
    print("2. Running 15-step (255 dispatches) C99 -O3 vs. Apple M1 Metal GPU parity & baseline speed...")
    res_c = subprocess.run([os.path.join(pipe_dir, "pipe_c"), init_bin, out_c15, "15"], capture_output=True, text=True, check=True)
    res_m = subprocess.run([os.path.join(pipe_dir, "pipe_metal"), init_bin, out_m15, "15"], capture_output=True, text=True, check=True)
    print("  ", res_c.stdout.strip())
    print("  ", res_m.stdout.strip())
    mc_15 = parse_pipe_metrics(res_c.stdout)
    arr_c15 = read_state_tensor(out_c15, nx, ny, nz)
    arr_m15 = read_state_tensor(out_m15, nx, ny, nz)
    max_diff_15 = float(np.max(np.abs(arr_c15 - arr_m15)))
    max_alpha_15 = float(np.max(np.abs(arr_c15[..., 0] - arr_m15[..., 0])))
    print(f"   15-step (255 dispatches) C99 vs Metal max |diff|: alpha={max_alpha_15:.3e}, all={max_diff_15:.3e}")

    # 3. Full 320-step (5,440 GPU kernel dispatches = 1.203 BILLION 3D cell-stage updates!) uninterrupted GPU benchmark
    print("3. Running uninterrupted 320-step (5,440 GPU dispatches, 1.20B cell-updates) Metal GPU benchmark...")
    out_m320 = os.path.join(work_dir, "out_m320.bin")
    res_m320 = subprocess.run([os.path.join(pipe_dir, "pipe_metal"), init_bin, out_m320, "320"], capture_output=True, text=True, check=True)
    print("  ", res_m320.stdout.strip())
    mm_320 = parse_pipe_metrics(res_m320.stdout)

    # 4. Step 8 x 40 steps to record hydrodynamic lift/drag transient & final 3D free-surface elevation eta(x, y)
    cur_file  = os.path.join(work_dir, "cur_full.bin")
    state_tmp = os.path.join(work_dir, "step_state.bin")
    diag_out  = os.path.join(work_dir, "diag_out.bin")
    with open(init_bin, "rb") as fi, open(cur_file, "wb") as fo:
        fo.write(fi.read())

    arr0 = read_state_tensor(init_bin, nx, ny, nz)
    vol0 = float(np.sum(arr0[..., 0], dtype=np.float64) * (dx ** 3))

    history = []
    vol_violations = []
    strut_cols = np.any(in_strut, axis=2)
    foil_cols  = np.any(in_foil, axis=2)

    for s_idx in range(1, 9):
        step_num = s_idx * 40
        r_ch = subprocess.run([os.path.join(pipe_dir, "pipe_metal"), cur_file, state_tmp, "40"], capture_output=True, text=True, check=True)
        parse_fault_bits(r_ch.stdout, f"hydrofoil step={step_num}")
        append_static_tail(state_tmp, cur_file, dims, cfg)
        r_dg = subprocess.run([os.path.join(diag_dir, "bench_c"), cur_file, diag_out, "1"], capture_output=True, text=True, check=True)
        parse_fault_bits(r_dg.stdout, f"hydrofoil diag step={step_num}")
        with open(diag_out, "rb") as f:
            wv, ke, px, pz, fx, fz = struct.unpack("<6f", f.read(24))
        rel_dvol, v_err = eval_volume_drift(vol0, wv, args.max_vol_drift, f"hydrofoil step={step_num}")
        if v_err is not None:
            vol_violations.append(v_err)
        st = read_state_tensor(state_tmp, nx, ny, nz)
        alpha_3d = st[..., 0]
        # Free-surface elevation eta(x, y) outside solid-piercing strut columns:
        # Column water height + submerged foil solid displacement height + floor cell dx - z_ref
        solid_sub_z = np.sum(((st[:, :, 1:-1, 3] < -0.5) & (st[:, :, 1:-1, 2] < 0.0)).astype(np.float32), axis=2) * dx
        eta_xy_mm = ((np.sum(alpha_3d * dx, axis=2) + solid_sub_z + dx) - z_ref) * 1000.0
        clean = ~strut_cols
        clean[:, 0] = False; clean[:, -1] = False
        eta_min = float(np.min(eta_xy_mm[clean]))
        eta_max = float(np.max(eta_xy_mm[clean]))
        umax = float(np.max(np.sqrt(st[..., 4]**2 + st[..., 5]**2 + st[..., 6]**2)))
        history.append({
            "step": step_num,
            "t_sec": round(step_num * dt, 4),
            "water_vol_m3": round(wv, 5),
            "rel_vol_drift": rel_dvol,
            "craft_drag_fx_N": round(fx, 2),
            "craft_lift_fz_N": round(fz, 2),
            "eta_trough_mm": round(eta_min, 1),
            "eta_crest_mm": round(eta_max, 1),
            "u_max_mps": round(umax, 3),
        })
        print(
            f"   step {step_num:3d} (t={step_num*dt:.3f}s): eta=[{eta_min:+.1f} mm, {eta_max:+.1f} mm], "
            f"Drag Fx={fx:7.2f} N, Lift Fz={fz:7.2f} N, |U|max={umax:.2f} m/s, dV/V0={rel_dvol:+.2e}"
        )

    # Extract final 2D free-surface wave elevation map eta(x, y) [mm] & mid-semispan vertical slice (y = +0.24 m -> iy = 30)
    final_st = read_state_tensor(out_m320, nx, ny, nz)
    alpha_f = final_st[..., 0]
    solid_sub_z = np.sum(((final_st[:, :, 1:-1, 3] < -0.5) & (final_st[:, :, 1:-1, 2] < 0.0)).astype(np.float32), axis=2) * dx
    eta_map_mm = ((np.sum(alpha_f * dx, axis=2) + solid_sub_z + dx) - z_ref) * 1000.0

    iy_semi = 30  # y = +0.26 m (cuts cleanly through cambered NACA-4415 hydrofoil mid-semispan, clear of center strut!)
    sl_a   = final_st[:, iy_semi, :, 0]
    sl_nu  = final_st[:, iy_semi, :, 1]
    sl_bc  = final_st[:, iy_semi, :, 3]
    sl_spd = np.sqrt(final_st[:, iy_semi, :, 4]**2 + final_st[:, iy_semi, :, 5]**2 + final_st[:, iy_semi, :, 6]**2) / u_inf

    speedup = mc_15["ms_per_step"] / mm_320["ms_per_step"]
    # Exact minimum bytes/dispatch: each of the 17 dispatches reads at least center cell (40 B) + writes center cell (40 B) + neighbor pulls (~88 B avg) = ~168 B/cell/dispatch
    # Report both strict 80 B/cell/dispatch lower-bound BW and actual stencil-pull traffic BW!
    strict_min_bw_gbs = (mm_320["mdups"] * 1e6 * 80.0) / 1e9
    stencil_bw_gbs    = (mm_320["mdups"] * 1e6 * 156.0) / 1e9

    results = {
        "grid": {"nx": nx, "ny": ny, "nz": nz, "cells": n_cells, "state_floats": n_cells * 10, "dx_m": dx, "dt_s": dt},
        "physics": {
            "u_inf_mps": u_inf,
            "chord_m": 0.64,
            "submergence_m": 0.24,
            "froude_chord": round(u_inf / math.sqrt(GRAV * 0.64), 3),
            "froude_submergence": round(u_inf / math.sqrt(GRAV * 0.24), 3),
            "density_ratio": round((RHO_A + DRHO) / RHO_A, 2),
        },
        "cpu_c99_1core": mc_15,
        "gpu_metal_m1": mm_320,
        "gpu_vs_cpu_speedup": round(speedup, 2),
        "strict_rw_bw_gbs": round(strict_min_bw_gbs, 2),
        "stencil_traffic_bw_gbs": round(stencil_bw_gbs, 2),
        "parity_15step_255disp": {
            "max_alpha_diff": max_alpha_15,
            "max_all_fields_diff": max_diff_15,
        },
        "history": history,
        "volume_drift_gate": {
            "max_rel_drift": args.max_vol_drift,
            "passed": len(vol_violations) == 0,
            "violations": vol_violations,
        },
        "free_surface_xy": {
            "nx": nx,
            "ny": ny,
            "dx_m": dx,
            "eta_mm": np.round(eta_map_mm, 1).tolist(),
            "strut_mask": strut_cols.astype(int).tolist(),
            "foil_mask": foil_cols.astype(int).tolist(),
        },
        "semispan_xz_slice": {
            "nx": nx,
            "nz": nz,
            "iy": iy_semi,
            "z_ref_cell": z_ref / dx,
            "alpha": np.round(sl_a, 3).tolist(),
            "speed_ratio": np.round(sl_spd, 3).tolist(),
            "nu_t_mm2s": np.round(sl_nu * 1e6, 1).tolist(),
            "solid": ((sl_bc < -0.5) & (sl_bc > -1.75)).astype(int).tolist(),
        },
    }
    out_json = os.path.join(IF_DIR, "towing_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f)
    print(f"\nSaved {out_json} ({os.path.getsize(out_json):,} bytes)! GPU speedup = {speedup:.2f}x ({mm_320['mdups']:.2f} MDUPS)!")
    if vol_violations:
        raise RuntimeError("Volume conservation gate failed:\n  " + "\n  ".join(vol_violations))


if __name__ == "__main__":
    main()
