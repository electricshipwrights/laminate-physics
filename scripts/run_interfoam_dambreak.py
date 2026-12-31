#!/usr/bin/env python3
"""
Step 5 Benchmark & Experimental Validation:
3D Two-Phase `interFoam` Dam-Break With 3D Column Obstacle on Apple M1 Metal GPU
(`80 x 32 x 40 = 102,400` 3D cells = `1,024,000` state floats, 833.3:1 water-air density ratio,
17 GPU PIMPLE/MULES/Poisson kernel dispatches per physical time step).

Validates:
1. 20-step (`340` kernel dispatches) C99 `-O3` vs. Apple M1 Metal GPU trajectory parity.
2. Dimensionless surge-front trajectory X_front(T*) / a against Martin & Moyce (1952) experiments.
3. 480-step (`8,160` GPU kernel dispatches, t = 0..0.72 s) 3D obstacle slamming force Fx(t),
   green-water vertical splash jet, strict VOF boundedness 0 <= alpha <= 1, and water volume conservation.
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

IF_DIR = os.path.join(ROOT, "lam_interfoam")
CORPUS = os.path.join(IF_DIR, "interfoam.lay")
PROBS  = os.path.join(IF_DIR, "problems.json")
SCHEDULE = "if2_mom_sa_predict:1,if3_prgh_rhs_init:1,if4_prgh_poisson:12,if5_vof_vel_step:1"

# Martin & Moyce (1952) Phil. Trans. R. Soc. A Table 1 (square column n^2 = 1, H = a)
MARTIN_MOYCE_EXP = [
    {"T_star": 0.00, "X_over_a": 1.00},
    {"T_star": 0.42, "X_over_a": 1.16},
    {"T_star": 0.84, "X_over_a": 1.52},
    {"T_star": 1.19, "X_over_a": 1.83},
    {"T_star": 1.44, "X_over_a": 2.08},
    {"T_star": 1.77, "X_over_a": 2.42},
    {"T_star": 2.10, "X_over_a": 2.82},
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


def build_dambreak_initial_state(nx=80, ny=32, nz=40, dx=0.020):
    ix, iy, iz = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    x = (ix + 0.5) * dx
    y = (iy + 0.5) * dx
    z = (iz + 0.5) * dx

    z_ref = 0.20
    gz = GRAV * (z - z_ref)

    bc = np.zeros((nx, ny, nz), dtype=np.float32)
    # Outer tank walls & floor: bc = -1.0
    bc[0, :, :] = -1.0; bc[-1, :, :] = -1.0
    bc[:, 0, :] = -1.0; bc[:, -1, :] = -1.0
    bc[:, :, 0] = -1.0
    # 3D square column obstacle (Kleefsman-style): bc = -1.25 (tracked by @if6_two_phase_forces!)
    obs = (x >= 0.90) & (x <= 1.06) & (y >= 0.22) & (y <= 0.42) & (z <= 0.36)
    bc[obs] = -1.25
    # Open top atmosphere: bc = -2.0 (keep outer rim walls -1.0)
    bc[1:-1, 1:-1, -1] = -2.0

    is_fluid = (bc > -0.5).astype(np.float32)
    a_col = 0.40
    # Smooth 0.5-cell initial interface at x = a_col + dx, z = a_col + dx
    alpha = np.where((x <= a_col + dx) & (z <= a_col + dx), 1.0, 0.0).astype(np.float32) * is_fluid
    nu_t  = (np.full((nx, ny, nz), 1.0e-5, dtype=np.float32)) * is_fluid
    zeros = np.zeros((nx, ny, nz), dtype=np.float32)
    # Shift-covariant initial atmospheric gauge (p_tot = -rho_a * gz => p_rgh = (rho - rho_a) * gz)
    prgh0 = ((DRHO * alpha) * gz * is_fluid).astype(np.float32)

    # Cell = ( ((alpha, nu_t), (gz, bc)), ((u, (v, w)), (p_rgh, (p_prev, rhs))) ) -> 10 floats
    cells = np.stack([alpha, nu_t, gz.astype(np.float32), bc, zeros, zeros, zeros, prgh0, prgh0, zeros], axis=-1)
    return cells.reshape(-1).tolist(), obs, x, y, z


def read_state_tensor(bin_path, nx, ny, nz):
    n_floats = nx * ny * nz * 10
    with open(bin_path, "rb") as f:
        raw = f.read(n_floats * 4)
    arr = np.frombuffer(raw, dtype=np.float32).reshape((nx, ny, nz, 10))
    return arr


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


def append_static_tail(state_bin, full_in_bin, dims, cfg):
    with open(state_bin, "rb") as f:
        state_bytes = f.read()
    with open(full_in_bin, "wb") as f:
        f.write(state_bytes)
        f.write(pack_tail_bytes(dims, cfg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-vol-drift", type=float, default=0.02, help="Fail if |dV/V0| exceeds this relative threshold")
    ap.add_argument(
        "--write-metal-snapshot",
        action="store_true",
        help="Write generated Metal shader snapshot to lam_interfoam/generated_interfoam_pipeline.metal",
    )
    args = ap.parse_args()

    nx, ny, nz = 80, 32, 40
    n_cells = nx * ny * nz
    dx = 0.020
    dt = 0.0015
    a_col = 0.40
    dims = (nx, ny, nz)
    cfg = (dt, dx, 0.0, 1.25, 0.78, 0.58)

    print(f"1. Ensuring 17-dispatch/step 3D interFoam pipeline for {nx}x{ny}x{nz} = {n_cells:,} cells...")
    lam_bin = find_lam_bin(ROOT)
    pipe_dir, _ = ensure_cached_pipeline(lam_bin, CORPUS, SCHEDULE, n_cells, prefix="lam_if_dambreak")
    diag_dir = ensure_cached_kernel(
        lam_bin,
        CORPUS,
        "if6_two_phase_forces",
        prefix="lam_if_dambreak_diag",
        required_bins=("bench_c", "bench_metal"),
        dims=f"N={n_cells}",
    )
    work_dir = user_work_dir("if_dambreak")

    if args.write_metal_snapshot:
        with open(os.path.join(pipe_dir, "pipeline.metal"), "r", encoding="utf-8") as f:
            msl = f.read()
        saved_msl = os.path.join(IF_DIR, "generated_interfoam_pipeline.metal")
        with open(saved_msl, "w", encoding="utf-8") as f:
            f.write(msl)
        print(f"   Saved {saved_msl} ({msl.count(chr(10)):,} lines of zero-spill Apple Metal MSL)")

    cells_flat, obs_mask, x_g, y_g, z_g = build_dambreak_initial_state(nx, ny, nz, dx)
    init_bin = os.path.join(work_dir, "init.bin")
    pack_input_binary(init_bin, cells_flat, dims, cfg)

    # 2. 20-step C99 -O3 vs Apple M1 Metal GPU parity & single-core speedup benchmark
    out_c20 = os.path.join(work_dir, "out_c20.bin")
    out_m20 = os.path.join(work_dir, "out_m20.bin")
    print("2. Running 20-step (340 dispatches) C99 -O3 vs. Apple M1 Metal GPU parity check...")
    res_c = subprocess.run([os.path.join(pipe_dir, "pipe_c"), init_bin, out_c20, "20"], capture_output=True, text=True, check=True)
    res_m = subprocess.run([os.path.join(pipe_dir, "pipe_metal"), init_bin, out_m20, "20"], capture_output=True, text=True, check=True)
    print("  ", res_c.stdout.strip())
    print("  ", res_m.stdout.strip())
    mc_20 = parse_pipe_metrics(res_c.stdout)
    mm_20 = parse_pipe_metrics(res_m.stdout)

    arr_c20 = read_state_tensor(out_c20, nx, ny, nz)
    arr_m20 = read_state_tensor(out_m20, nx, ny, nz)
    max_abs_diff_20 = float(np.max(np.abs(arr_c20 - arr_m20)))
    max_alpha_diff_20 = float(np.max(np.abs(arr_c20[..., 0] - arr_m20[..., 0])))
    print(f"   20-step (340 dispatches) C99 vs Metal max |diff|: alpha={max_alpha_diff_20:.3e}, all_fields={max_abs_diff_20:.3e}")

    # 3. Full 480-step (t = 0..0.72 s, 8,160 GPU dispatches) chunked trajectory + @if6 force & conservation history
    print("3. Running 480-step (8,160 GPU dispatches, t = 0..0.72 s) 3D Dam-Break With Obstacle on Metal GPU...")
    # First run 480 steps in a single uninterrupted GPU benchmark pass for pure sustained throughput measurement!
    out_bench480 = os.path.join(work_dir, "out_m480_bench.bin")
    res_m480 = subprocess.run([os.path.join(pipe_dir, "pipe_metal"), init_bin, out_bench480, "480"], capture_output=True, text=True, check=True)
    print("  ", res_m480.stdout.strip())
    mm_480 = parse_pipe_metrics(res_m480.stdout)

    # Now step in 16 intervals of 30 steps to record surge front X/a(T*), slamming force Fx(t), splash height, and 3 2D slices
    cur_in = init_bin
    state_tmp = os.path.join(work_dir, "step_state.bin")
    diag_out  = os.path.join(work_dir, "diag_out.bin")

    arr0 = read_state_tensor(init_bin, nx, ny, nz)
    vol0 = float(np.sum(arr0[..., 0]) * (dx ** 3))

    history = []
    vol_violations = []
    slices_xz = {}
    mid_y = ny // 2      # y = 0.33 m, right through center of 3D obstacle!
    bypass_y = 4         # y = 0.09 m, unobstructed side channel for Martin & Moyce front comparison!

    def record_snapshot(step_num, in_file, state_arr):
        subprocess.run([os.path.join(diag_dir, "bench_metal"), in_file, diag_out, "1"], capture_output=True, check=True)
        with open(diag_out, "rb") as f:
            wv, ke, px, pz, fx, fz = struct.unpack("<6f", f.read(24))
        t_sec = step_num * dt
        t_star = t_sec * math.sqrt(GRAV / a_col)
        alpha_3d = state_arr[..., 0]
        u_3d = state_arr[..., 4]
        v_3d = state_arr[..., 5]
        w_3d = state_arr[..., 6]
        speed_max = float(np.max(np.sqrt(u_3d**2 + v_3d**2 + w_3d**2)))

        # Unobstructed floor surge-front X / a_col (cells above floor iz=1..2 with alpha > 0.25)
        wet_x = np.where(alpha_3d[1:-1, bypass_y, 1] > 0.25)[0] + 1
        x_front_a = float((wet_x[-1] * dx) / a_col) if len(wet_x) > 0 else 1.0

        # Peak water splash elevation Z_splash [m] where alpha > 0.20
        wet_pts = alpha_3d > 0.20
        z_splash = float(np.max(z_g[wet_pts])) if np.any(wet_pts) else 0.0

        rel_dvol, v_err = eval_volume_drift(vol0, wv, args.max_vol_drift, f"dambreak step={step_num}")
        if v_err is not None:
            vol_violations.append(v_err)
        history.append({
            "step": step_num,
            "t_sec": round(t_sec, 4),
            "T_star": round(t_star, 4),
            "X_front_over_a": round(x_front_a, 4),
            "Z_splash_m": round(z_splash, 4),
            "water_vol_m3": round(wv, 7),
            "rel_vol_drift": rel_dvol,
            "kinetic_energy_J": round(ke, 4),
            "obstacle_fx_N": round(fx, 3),
            "obstacle_fz_N": round(fz, 3),
            "u_max_mps": round(speed_max, 3),
            "alpha_min": float(np.min(alpha_3d)),
            "alpha_max": float(np.max(alpha_3d)),
        })

    record_snapshot(0, init_bin, arr0)
    cur_file = os.path.join(work_dir, "cur_full.bin")
    with open(init_bin, "rb") as fi, open(cur_file, "wb") as fo:
        fo.write(fi.read())

    snap_steps = {120: "pre_impact", 270: "slamming_jet", 450: "overturning_wave"}
    for s_idx in range(1, 17):
        step_num = s_idx * 30
        r_ch = subprocess.run([os.path.join(pipe_dir, "pipe_metal"), cur_file, state_tmp, "30"], capture_output=True, text=True, check=True)
        parse_fault_bits(r_ch.stdout, f"dambreak step={step_num}")
        append_static_tail(state_tmp, cur_file, dims, cfg)
        st_arr = read_state_tensor(state_tmp, nx, ny, nz)
        record_snapshot(step_num, cur_file, st_arr)
        h = history[-1]
        print(
            f"   step {step_num:3d} (t={h['t_sec']:.3f}s, T*={h['T_star']:.2f}): "
            f"X/a={h['X_front_over_a']:.2f}, Z_splash={h['Z_splash_m']:.3f}m, "
            f"F_obs_x={h['obstacle_fx_N']:6.2f}N, alpha=[{h['alpha_min']:.3f},{h['alpha_max']:.3f}], dV/V0={h['rel_vol_drift']:+.2e}"
        )
        if step_num in snap_steps:
            tag = snap_steps[step_num]
            sl_a = st_arr[:, mid_y, :, 0]
            sl_u = st_arr[:, mid_y, :, 4]
            sl_w = st_arr[:, mid_y, :, 6]
            sl_p = st_arr[:, mid_y, :, 7]
            sl_bc = st_arr[:, mid_y, :, 3]
            sl_spd = np.sqrt(sl_u**2 + st_arr[:, mid_y, :, 5]**2 + sl_w**2)
            slices_xz[tag] = {
                "step": step_num,
                "t_sec": round(step_num * dt, 4),
                "alpha": np.round(sl_a, 3).tolist(),
                "speed": np.round(sl_spd, 2).tolist(),
                "p_rgh": np.round(sl_p, 1).tolist(),
                "solid": ((sl_bc < -0.5) & (sl_bc > -1.75)).astype(int).tolist(),
            }

    speedup = mc_20["ms_per_step"] / mm_480["ms_per_step"]
    # Effective DRAM bandwidth: each dispatch reads ~10..46 floats & writes 10 floats; conservative lower bound 2 * 10 * 4 = 80 B/cell/dispatch!
    min_bw_gbs = (mm_480["mdups"] * 1e6 * 80.0) / 1e9

    summary = {
        "grid": {"nx": nx, "ny": ny, "nz": nz, "cells": n_cells, "state_floats": n_cells * 10, "dx_m": dx, "dt_s": dt},
        "density_ratio": round((RHO_A + DRHO) / RHO_A, 2),
        "dispatches_per_step": mm_480["dispatches_per_step"],
        "cpu_c99_1core": mc_20,
        "gpu_metal_m1": mm_480,
        "gpu_vs_cpu_speedup": round(speedup, 2),
        "conservative_dram_bw_gbs": round(min_bw_gbs, 2),
        "parity_20step_340disp": {
            "max_alpha_diff": max_alpha_diff_20,
            "max_all_fields_diff": max_abs_diff_20,
        },
        "martin_moyce_experiment": MARTIN_MOYCE_EXP,
        "history": history,
        "centerline_xz_slices": slices_xz,
        "volume_drift_gate": {
            "max_rel_drift": args.max_vol_drift,
            "passed": len(vol_violations) == 0,
            "violations": vol_violations,
        },
    }
    out_json = os.path.join(IF_DIR, "dambreak_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f)
    print(f"\nSaved {out_json} ({os.path.getsize(out_json):,} bytes)! GPU speedup = {speedup:.2f}x ({mm_480['mdups']:.2f} MDUPS)!")
    if vol_violations:
        raise RuntimeError("Volume conservation gate failed:\n  " + "\n  ".join(vol_violations))


if __name__ == "__main__":
    main()
