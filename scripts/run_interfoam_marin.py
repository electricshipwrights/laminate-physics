#!/usr/bin/env python3
"""
High-Resolution Coupled Two-Phase Benchmark:
MARIN / Kleefsman et al. (J. Comput. Phys. 206, 2005) / SPHERIC Validation Test 2
3D Dam-Break With Instrumented Box on Apple M1 Metal GPU (`160 x 56 x 64 = 573,440` 3D cells =
`5,734,400` state floats, 23 pipeline stages/step with Laminate coupled frozen-flux `if5_vof_vel_step`
2-Pass Zalesak-MULES + 3D CICSAM and 20 Heavy-Ball variable-density `p_rgh` sweeps/step, or 4 stages/step
with `--poisson pcg` 4-level MG-PCG).

Validates against official 1,000 Hz SPHERIC Test 2 / MARIN experimental dataset
(`lam_interfoam/marin_spheric_test2_exp.json`, extracted from `test_case_2_exp_data.xls`):
1. C99 `-O3` vs. Apple M1 Metal GPU parity across 10 steps (`270` kernel dispatches).
2. MARIN wave-height probes `H4` (reservoir x = 0.582 m) and `H2` (upstream of box x = 2.228 m).
3. MARIN box front-face slamming pressure sensor `P1` (x = 2.3955 m, y = -0.0255 m, z = 0.021 m) & 3D box drag Fx(t).
4. Strict VOF boundedness `alpha in [0, 1]`, sharp interface thickness, and closed-tank water mass conservation.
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
EXP_JSON = os.path.join(IF_DIR, "marin_spheric_test2_exp.json")

N_POISSON_SWEEPS = 20
DISPATCHES_PER_STEP = 1 + 1 + N_POISSON_SWEEPS + 1  # 23 pipeline stages/step
SCHEDULE_JACOBI = f"if2_mom_sa_predict:1,if3_prgh_rhs_init:1,if4_prgh_poisson:{N_POISSON_SWEEPS},if5_vof_vel_step:1"
SCHEDULE_PCG = "if2_mom_sa_predict:1,if3_prgh_rhs_init:1,if4_prgh_poisson_pcg:1,if5_vof_vel_step:1"
SCHEDULE = SCHEDULE_JACOBI

GRAV = 9.81
RHO_A = 1.2
DRHO = 998.8

# Official SPHERIC Test 2 / MARIN experimental reference series (Kleefsman et al., 2005; test_case_2_exp_data.xls)
with open(EXP_JSON, "r", encoding="utf-8") as _ef:
    _EXP_DATA = json.load(_ef)

MARIN_EXP_H4 = _EXP_DATA["H4"]
MARIN_EXP_H2 = _EXP_DATA["H2"]
MARIN_EXP_P1 = _EXP_DATA["P1"]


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


def solve_initial_release_prgh_2d(nx, nz, dx, z_ref):
    """
    Solves the discrete t = 0+ incompressible gate-release Poisson equation on the 2D (x, z)
    tank cross-section for `p_rgh` at `U = 0` so Step 1 starts from the exact initial pressure field
    (avoiding cold-start `p_rgh = 0` hydrostatic inflation lag inside the 1.228 m x 0.550 m reservoir).
    """
    ix2, iz2 = np.meshgrid(np.arange(nx), np.arange(nz), indexing="ij")
    x2 = (ix2 - 0.5) * dx
    z2 = (iz2 - 0.5) * dx
    gz2 = GRAV * (z2 - z_ref)

    bc2 = np.zeros((nx, nz), dtype=np.float64)
    bc2[0, :] = -1.0
    bc2[-1, :] = -1.0
    bc2[:, 0] = -1.0
    bc2[1:-1, -1] = -2.0

    fl2 = (bc2 > -0.5).astype(np.float64)
    ns2 = fl2 + (bc2 < -1.75).astype(np.float64)
    alpha2 = np.where((x2 <= 1.228) & (z2 <= 0.550), 1.0, 0.0) * fl2
    rho2 = RHO_A + DRHO * alpha2

    rx_p = np.roll(rho2, -1, axis=0)
    rx_m = np.roll(rho2, 1, axis=0)
    rz_p = np.roll(rho2, -1, axis=1)
    rz_m = np.roll(rho2, 1, axis=1)
    nsx_p = ns2 * np.roll(ns2, -1, axis=0)
    nsx_m = ns2 * np.roll(ns2, 1, axis=0)
    nsz_p = ns2 * np.roll(ns2, -1, axis=1)
    nsz_m = ns2 * np.roll(ns2, 1, axis=1)

    bx_p = (2.0 / (rho2 + rx_p)) * nsx_p
    bx_m = (2.0 / (rho2 + rx_m)) * nsx_m
    bz_p = (2.0 / (rho2 + rz_p)) * nsz_p
    bz_m = (2.0 / (rho2 + rz_m)) * nsz_m

    gzx_p = 0.5 * (gz2 + np.roll(gz2, -1, axis=0))
    gzx_m = 0.5 * (np.roll(gz2, 1, axis=0) + gz2)
    gzz_p = 0.5 * (gz2 + np.roll(gz2, -1, axis=1))
    gzz_m = 0.5 * ( np.roll(gz2, 1, axis=1) + gz2)

    rhs0 = (
        bx_p * gzx_p * (rx_p - rho2) - bx_m * gzx_m * (rho2 - rx_m)
        + bz_p * gzz_p * (rz_p - rho2) - bz_m * gzz_m * (rho2 - rz_m)
    ) * fl2

    b_tot = bx_p + bx_m + bz_p + bz_m + 1e-12
    p2 = np.zeros((nx, nz), dtype=np.float64)
    cb = ((ix2 + iz2) % 2 == 0)
    omega = 1.92
    for _ in range(1500):
        for m in (cb, ~cb):
            pw = (
                bx_p * np.roll(p2, -1, axis=0) + bx_m * np.roll(p2, 1, axis=0)
                + bz_p * np.roll(p2, -1, axis=1) + bz_m * np.roll(p2, 1, axis=1)
            )
            p_star = ((pw - rhs0) / b_tot) * fl2
            p2[m] = ((1.0 - omega) * p2[m] + omega * p_star[m]) * fl2[m]
    return p2.astype(np.float32)


def build_marin_tank_state(nx=160, ny=56, nz=64):
    """
    Matches Kleefsman et al. (2005) / SPHERIC Test 2 MARIN tank (`3.22 m x 1.00 m x 1.26 m`):
      - `dx = 3.22 / 158 = 0.0203797 m` (`ix = 1..158` spans `[0, 3.22 m]`)
      - Side walls at `iy <= 2` and `iy >= 53` (`50` interior cells = `1.019 m` centered around `y = 0`)
      - Floor at `iz = 0`, open atmosphere at `iz = 63` (`62` interior cells = `1.264 m` height)
      - Initial water reservoir: `x in [0, 1.228 m]`, `z in [0, 0.550 m]`
      - 3D Box obstacle (`bc = -1.25`): `x in [2.3955, 2.5565 m]`, `y in [-0.2015, +0.2015 m]`, `z in [0, 0.161 m]`
    """
    dx = 3.22 / (nx - 2)
    ix, iy, iz = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    x = (ix - 0.5) * dx
    y = (iy - 0.5 * (ny - 1)) * dx
    z = (iz - 0.5) * dx

    z_ref = 0.275
    gz = (GRAV * (z - z_ref)).astype(np.float32)

    bc = np.zeros((nx, ny, nz), dtype=np.float32)
    bc[0, :, :] = -1.0
    bc[-1, :, :] = -1.0
    bc[:, :3, :] = -1.0
    bc[:, -3:, :] = -1.0
    bc[:, :, 0] = -1.0

    obs = (x >= 2.3955) & (x <= 2.5565) & (np.abs(y) <= 0.2015) & (z >= 0.0) & (z <= 0.161)
    bc[obs] = -1.25
    bc[1:-1, 3:-3, -1] = -2.0

    is_fluid = (bc > -0.5).astype(np.float32)
    alpha = np.where((x <= 1.228) & (z <= 0.550), 1.0, 0.0).astype(np.float32) * is_fluid
    nu_t = np.full((nx, ny, nz), 1.5e-5, dtype=np.float32) * is_fluid
    zeros = np.zeros((nx, ny, nz), dtype=np.float32)

    prgh2d = solve_initial_release_prgh_2d(nx, nz, dx, z_ref)
    prgh0 = (prgh2d[:, None, :] * is_fluid).astype(np.float32)

    cells = np.stack([alpha, nu_t, gz, bc, zeros, zeros, zeros, prgh0, prgh0, zeros], axis=-1).astype(np.float32)
    return cells, dx, x, y, z, obs


def interp_exp(series, val_key, t_query):
    ts = np.array([pt["t"] for pt in series], dtype=np.float64)
    vs = np.array([pt[val_key] for pt in series], dtype=np.float64)
    return float(np.interp(t_query, ts, vs))


def compute_poisson_rel_residual(st_after_if4):
    """Computes exact discrete L2 relative residual ||A p - (-rhs)|| / ||rhs|| for `if4_prgh_poisson*`."""
    alpha = st_after_if4[..., 0].astype(np.float64)
    bc = st_after_if4[..., 3].astype(np.float64)
    p = st_after_if4[..., 7].astype(np.float64)
    rhs = st_after_if4[..., 9].astype(np.float64)
    fl = (bc > -0.5).astype(np.float64)
    ns = fl + (bc < -1.75).astype(np.float64)
    rho = RHO_A + DRHO * alpha
    pm = p * fl
    b_sum = np.full_like(rho, 1e-12)
    off = np.zeros_like(rho)
    for ax in (0, 1, 2):
        for sh in (1, -1):
            rn = np.roll(rho, sh, axis=ax)
            nsn = np.roll(ns, sh, axis=ax)
            bf = (2.0 / (rho + rn)) * ns * nsn
            b_sum += bf
            off += bf * np.roll(pm, sh, axis=ax)
    ap = (b_sum * pm - off) * fl
    bvec = (-rhs) * fl
    bnorm = float(np.linalg.norm(bvec))
    if bnorm <= 0.0:
        return 0.0
    return float(np.linalg.norm(bvec - ap) / bnorm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compile-only", action="store_true")
    ap.add_argument("--force-compile", action="store_true")
    ap.add_argument("--max-vol-drift", type=float, default=0.02, help="Fail if |dV/V0| exceeds this relative threshold")
    ap.add_argument("--poisson", choices=("jacobi", "pcg"), default="jacobi",
                    help="Pressure-Poisson solver: fixed 20-sweep Heavy-Ball Jacobi (default) or 4-level MG-preconditioned Solver.pcg (tol=1e-6)")
    ap.add_argument(
        "--write-metal-snapshot",
        action="store_true",
        help="Write generated Metal shader snapshot to lam_interfoam/generated_interfoam_pipeline.metal (Jacobi mode only)",
    )
    ap.add_argument(
        "--gate-mode",
        choices=("regression", "v1"),
        default="regression",
        help="Accuracy gate enforcement from validation/baselines.json: 'regression' enforces marin_v1_regression_bounds (including V1 P1 <= 10%%, mass <= 0.1%%, PCG residual <= 1e-6); 'v1' also fails on any gap to future_phase_gates.V1_vof_stage3 H4/H2 targets.",
    )
    args = ap.parse_args()

    use_pcg = args.poisson == "pcg"
    schedule = SCHEDULE_PCG if use_pcg else SCHEDULE_JACOBI
    dispatches_per_step = 4 if use_pcg else DISPATCHES_PER_STEP

    nx, ny, nz = 160, 56, 64
    n_cells = nx * ny * nz
    cells_np, dx, x_g, y_g, z_g, obs_mask = build_marin_tank_state(nx, ny, nz)
    dt = 0.000625
    dims = (nx, ny, nz)
    cfg = (dt, dx, 0.0, 1.0, 0.75, 0.45)
    tail_bytes = pack_tail_bytes(dims, cfg)

    lam_bin = find_lam_bin(ROOT)
    mode_label = "MG4-PCG (tol=1e-6)" if use_pcg else f"{N_POISSON_SWEEPS}-sweep Heavy-Ball Jacobi"
    print(f"1. Ensuring {dispatches_per_step}-stage/step Laminate 3D interFoam pipeline [{mode_label}] for {nx}x{ny}x{nz} = {n_cells:,} cells...")
    pipe_dir, _ = ensure_cached_pipeline(
        lam_bin,
        CORPUS,
        schedule,
        n_cells,
        prefix="lam_if_marin573k_pcg" if use_pcg else "lam_if_marin573k",
        force=args.force_compile,
    )
    diag_dir = ensure_cached_kernel(
        lam_bin,
        CORPUS,
        "if6_two_phase_forces",
        prefix="lam_if_marin573k_diag",
        required_bins=("bench_c", "bench_metal"),
        dims=f"N={n_cells}",
        force=args.force_compile,
    )
    probe_dir = None
    if use_pcg:
        probe_dir, _ = ensure_cached_pipeline(
            lam_bin,
            CORPUS,
            "if2_mom_sa_predict:1,if3_prgh_rhs_init:1,if4_prgh_poisson_pcg:1",
            n_cells,
            prefix="lam_if_marin573k_pcg_probe",
            force=args.force_compile,
        )
    work_dir = user_work_dir("if_marin573k_pcg" if use_pcg else "if_marin573k")

    pipe_c = os.path.join(pipe_dir, "pipe_c")
    pipe_m = os.path.join(pipe_dir, "pipe_metal")
    probe_m = os.path.join(probe_dir, "pipe_metal") if probe_dir else None

    if args.write_metal_snapshot and not use_pcg:
        with open(os.path.join(pipe_dir, "pipeline.metal"), "r", encoding="utf-8") as fi:
            msl = fi.read()
        saved_msl = os.path.join(IF_DIR, "generated_interfoam_pipeline.metal")
        with open(saved_msl, "w", encoding="utf-8") as fo:
            fo.write(msl)
        print(f"   Saved {saved_msl} ({msl.count(chr(10)):,} lines of Apple Metal MSL)")

    work_digest = compute_source_digest(
        lam_bin,
        CORPUS,
        f"marin_work:{schedule}:N={n_cells}",
        extra_files=[os.path.abspath(__file__)],
    )
    init_bin = os.path.join(work_dir, "init.bin")
    out_c10 = os.path.join(work_dir, "out_c10.bin")
    c10_txt = os.path.join(work_dir, "out_c10.txt")
    c10_fresh = False
    if not args.force_compile and os.path.exists(init_bin) and os.path.exists(out_c10) and os.path.exists(c10_txt):
        try:
            verify_work_digest(work_dir, work_digest, context="run_interfoam_marin c10")
            c10_fresh = True
        except RuntimeError:
            c10_fresh = False
    if not c10_fresh:
        invalidate_work_digest(work_dir)
        write_full_input(init_bin, cells_np, tail_bytes)
        print(f"2. Running 10-step ({10 * dispatches_per_step}-stage) C99 -O3 reference on 573,440 cells...")
        res_c = subprocess.run([pipe_c, init_bin, out_c10, "10"], capture_output=True, text=True, check=True)
        with open(c10_txt, "w", encoding="utf-8") as f:
            f.write(res_c.stdout)
        write_work_digest(work_dir, work_digest, context="run_interfoam_marin c10")
        print("  ", res_c.stdout.strip())

    if args.compile_only:
        return

    if not os.path.exists(init_bin):
        write_full_input(init_bin, cells_np, tail_bytes)

    out_m10 = os.path.join(work_dir, "out_m10.bin")
    with open(c10_txt, "r", encoding="utf-8") as f:
        c10_stdout = f.read()
    res_m10 = subprocess.run([pipe_m, init_bin, out_m10, "10"], capture_output=True, text=True, check=True)
    print("  ", res_m10.stdout.strip())
    mc10 = parse_pipe_metrics(c10_stdout)
    arr_c10 = read_state_tensor(out_c10, nx, ny, nz)
    arr_m10 = read_state_tensor(out_m10, nx, ny, nz)
    max_a_diff = float(np.max(np.abs(arr_c10[..., 0] - arr_m10[..., 0])))
    max_all_diff = float(np.max(np.abs(arr_c10 - arr_m10)))
    print(f"   10-step ({10 * dispatches_per_step}-stage) C99 vs Metal max |diff|: alpha={max_a_diff:.3e}, all={max_all_diff:.3e}")

    # Sensor indices on the 160 x 56 x 64 mesh (SPHERIC Test 2 coordinates: H4@x=0.582m, H2@x=2.228m, P1@(2.3955, -0.0255, 0.021)m)
    mid_y = ny // 2
    ix_h4 = int(round(0.582 / dx + 0.5))
    ix_h2 = int(round(2.228 / dx + 0.5))
    obs_ix_min = int(np.min(np.where(obs_mask[:, mid_y, 1])[0]))
    ix_p1 = obs_ix_min - 1  # fluid cell immediately in front of the box front face

    # Exact vertical interpolation weights between iz=1 (z=0.5*dx=0.0102m) and iz=2 (z=1.5*dx=0.0306m) for P1 at z=0.021m,
    # averaged across the 2 spanwise cells straddling y = -0.0255 m (iy = 26, 27 where y = -0.0306, -0.0102 m)
    z1 = float(z_g[ix_p1, mid_y, 1])
    z2 = float(z_g[ix_p1, mid_y, 2])
    wz2 = float(np.clip((0.021 - z1) / (z2 - z1), 0.0, 1.0))
    wz1 = 1.0 - wz2
    iy_p1_lo = int(np.argmin(np.abs(y_g[ix_p1, :, 1] - (-0.0255))))
    p1_y_slice = slice(max(3, iy_p1_lo - 1), min(ny - 3, iy_p1_lo + 2))
    print(
        f"   MARIN virtual sensors: H4@x={x_g[ix_h4,mid_y,1]:.3f}m (ix={ix_h4}), "
        f"H2@x={x_g[ix_h2,mid_y,1]:.3f}m (ix={ix_h2}), "
        f"P1@(x={x_g[ix_p1,mid_y,1]:.3f}m, y=-0.026m, z=0.021m [wz1={wz1:.2f}, wz2={wz2:.2f}])"
    )

    # Step 0 -> 2,000 (t = 0..1.25 s), sampled every 20 steps (dt_sample = 0.0125 s -> 101 samples)
    total_steps = 2000
    chunk_steps = 20
    n_chunks = total_steps // chunk_steps

    vol0 = float(np.sum(cells_np[..., 0], dtype=np.float64) * (dx ** 3))
    cur_in = os.path.join(work_dir, "cur_in.bin")
    write_full_input(cur_in, cells_np, tail_bytes)
    state_tmp = os.path.join(work_dir, "step_state.bin")
    diag_out = os.path.join(work_dir, "diag_out.bin")
    diag_bin = os.path.join(diag_dir, "bench_metal")

    history = []
    vol_violations = []
    slices_xz = {}
    poisson_residuals = {}
    snap_steps = {680: "impact_t042", 1040: "vertical_jet_t060", 1760: "overturning_t105"}
    probe_steps = {0, 680, 1040, 1760}
    probe_out = os.path.join(work_dir, "probe_if4.bin")
    tot_gpu_ms = 0.0
    tot_wall_ms = 0.0

    def record_step(step_num, in_file, st):
        subprocess.run([diag_bin, in_file, diag_out, "1"], capture_output=True, check=True)
        with open(diag_out, "rb") as fd:
            wv, ke, px, pz, fx, fz = struct.unpack("<6f", fd.read(24))
        t_s = step_num * dt
        a3 = st[..., 0]
        h4_m = float(np.sum(a3[ix_h4, mid_y - 1:mid_y + 2, 1:-1]) / 3.0 * dx)
        h2_m = float(np.sum(a3[ix_h2, mid_y - 1:mid_y + 2, 1:-1]) / 3.0 * dx)

        # Total static + dynamic gauge pressure p_tot = p_rgh - rho(alpha) * gz interpolated to P1 (z = 0.021 m)
        a_patch = st[ix_p1, p1_y_slice, 1:3, 0]
        gz_patch = st[ix_p1, p1_y_slice, 1:3, 2]
        pr_patch = st[ix_p1, p1_y_slice, 1:3, 7]
        rho_patch = RHO_A + DRHO * a_patch
        ptot_patch = (pr_patch - rho_patch * gz_patch) * a_patch
        ptot_p1_pa = float(np.mean(wz1 * ptot_patch[:, 0] + wz2 * ptot_patch[:, 1]))
        p1_kpa = max(0.0, ptot_p1_pa / 1000.0)

        blur_cells = int(np.sum((a3 > 0.1) & (a3 < 0.9)))
        wet_pts = a3 > 0.20
        z_splash = float(np.max(z_g[wet_pts])) if np.any(wet_pts) else 0.0
        spd_max = float(np.max(np.sqrt(st[..., 4]**2 + st[..., 5]**2 + st[..., 6]**2)))

        rel_dvol, v_err = eval_volume_drift(vol0, wv, args.max_vol_drift, f"marin step={step_num}")
        if v_err is not None:
            vol_violations.append(v_err)
        history.append({
            "step": step_num,
            "t_sec": round(t_s, 4),
            "H4_m": round(h4_m, 4),
            "H2_m": round(h2_m, 4),
            "P1_kPa": round(p1_kpa, 3),
            "box_fx_N": round(fx, 2),
            "box_fz_N": round(fz, 2),
            "Z_splash_m": round(z_splash, 4),
            "water_vol_m3": round(wv, 6),
            "rel_vol_drift": rel_dvol,
            "diffuse_cells": blur_cells,
            "u_max_mps": round(spd_max, 3),
            "alpha_min": float(np.min(a3)),
            "alpha_max": float(np.max(a3)),
        })

    print(
        f"3. Running {total_steps}-step ({total_steps * dispatches_per_step:,} pipeline stages, t = 0..1.25 s) MARIN Dam-Break..."
    )
    record_step(0, cur_in, cells_np)
    if probe_m and 0 in probe_steps:
        subprocess.run([probe_m, cur_in, probe_out, "1"], capture_output=True, check=True)
        res0 = compute_poisson_rel_residual(read_state_tensor(probe_out, nx, ny, nz))
        poisson_residuals["step_0"] = res0
        print(f"   [V1 Poisson residual @ step    0]: ||Ap - b|| / ||b|| = {res0:.3e}")

    for c_idx in range(1, n_chunks + 1):
        step_num = c_idx * chunk_steps
        r = subprocess.run([pipe_m, cur_in, state_tmp, str(chunk_steps)], capture_output=True, text=True, check=True)
        mm = parse_pipe_metrics(r.stdout)
        tot_gpu_ms += mm["total_or_gpu_ms"]
        tot_wall_ms += mm["wall_ms"]

        st_arr = read_state_tensor(state_tmp, nx, ny, nz)
        with open(state_tmp, "ab") as fa:
            fa.write(tail_bytes)
        os.replace(state_tmp, cur_in)

        record_step(step_num, cur_in, st_arr)
        if probe_m and step_num in probe_steps:
            subprocess.run([probe_m, cur_in, probe_out, "1"], capture_output=True, check=True)
            res_k = compute_poisson_rel_residual(read_state_tensor(probe_out, nx, ny, nz))
            poisson_residuals[f"step_{step_num}"] = res_k
            print(f"   [V1 Poisson residual @ step {step_num:4d}]: ||Ap - b|| / ||b|| = {res_k:.3e}")
        h = history[-1]
        if c_idx % 10 == 0 or step_num in snap_steps:
            print(
                f"   step {step_num:4d} (t={h['t_sec']:.3f}s): H4={h['H4_m']:.3f}m, H2={h['H2_m']:.3f}m, "
                f"P1={h['P1_kPa']:5.2f}kPa, Fx={h['box_fx_N']:6.1f}N, umax={h['u_max_mps']:5.2f}m/s, "
                f"blur={h['diffuse_cells']:5d}, dV/V0={h['rel_vol_drift']:+.2e}"
            )
        if step_num in snap_steps:
            tag = snap_steps[step_num]
            sl_a = st_arr[:, mid_y, :, 0]
            sl_spd = np.sqrt(st_arr[:, mid_y, :, 4]**2 + st_arr[:, mid_y, :, 5]**2 + st_arr[:, mid_y, :, 6]**2)
            sl_bc = st_arr[:, mid_y, :, 3]
            slices_xz[tag] = {
                "step": step_num,
                "t_sec": round(step_num * dt, 4),
                "alpha": np.round(sl_a, 3).tolist(),
                "speed": np.round(sl_spd, 2).tolist(),
                "solid": ((sl_bc < -0.5) & (sl_bc > -1.75)).astype(int).tolist(),
            }

    eff_ms = tot_wall_ms if use_pcg else tot_gpu_ms
    ms_per_step = eff_ms / total_steps
    mcups = (total_steps * n_cells) / (eff_ms * 1000.0)
    mdups = mcups * float(dispatches_per_step)
    speedup = mc10["ms_per_step"] / ms_per_step
    min_bw_gbs = (mdups * 1e6 * 80.0) / 1e9

    p1_peak_item = max(history, key=lambda h: h["P1_kPa"])
    p1_peak = p1_peak_item["P1_kPa"]
    p1_peak_t = p1_peak_item["t_sec"]
    fx_peak = max(h["box_fx_N"] for h in history)
    h2_peak = max(h["H2_m"] for h in history)
    umax_all = max(h["u_max_mps"] for h in history)

    h4_errs = [h["H4_m"] - interp_exp(MARIN_EXP_H4, "h_m", h["t_sec"]) for h in history]
    h2_errs = [h["H2_m"] - interp_exp(MARIN_EXP_H2, "h_m", h["t_sec"]) for h in history]
    p1_plateau_errs = [
        h["P1_kPa"] - interp_exp(MARIN_EXP_P1, "p_25ms_avg_kpa", h["t_sec"])
        for h in history if h["t_sec"] >= 0.50
    ]
    rmse_h4 = float(np.sqrt(np.mean(np.square(h4_errs))))
    rmse_h2 = float(np.sqrt(np.mean(np.square(h2_errs))))
    rmse_p1_plateau = float(np.sqrt(np.mean(np.square(p1_plateau_errs))))

    baselines_path = os.path.join(ROOT, "validation", "baselines.json")
    with open(baselines_path, "r", encoding="utf-8") as bf:
        baselines = json.load(bf)
    v1_targets = baselines["future_phase_gates"]["V1_vof_stage3"]
    reg_bounds = baselines["marin_v1_regression_bounds"]

    p1_exp_25ms = float(_EXP_DATA["P1_25ms_avg_peak_kPa"])
    p1_peak_rel = abs(p1_peak - p1_exp_25ms) / p1_exp_25ms
    rmse_h4_mm = rmse_h4 * 1000.0
    rmse_h2_mm = rmse_h2 * 1000.0
    max_abs_dvol = max(abs(h["rel_vol_drift"]) for h in history)
    max_pcg_res = max(poisson_residuals.values()) if poisson_residuals else None

    reg_violations = []
    if p1_peak_rel > float(reg_bounds["p1_peak_rel_max"]):
        reg_violations.append(
            f"P1_peak rel error {p1_peak_rel*100:.2f}% ({p1_peak:.2f} vs {p1_exp_25ms:.2f} kPa) > {float(reg_bounds['p1_peak_rel_max'])*100:.1f}%"
        )
    if rmse_h4_mm > float(reg_bounds["h4_rmse_mm_max"]):
        reg_violations.append(f"H4 RMSE {rmse_h4_mm:.2f} mm > {float(reg_bounds['h4_rmse_mm_max']):.1f} mm")
    if rmse_h2_mm > float(reg_bounds["h2_rmse_mm_max"]):
        reg_violations.append(f"H2 RMSE {rmse_h2_mm:.2f} mm > {float(reg_bounds['h2_rmse_mm_max']):.1f} mm")
    if rmse_p1_plateau > float(reg_bounds["p1_plateau_rmse_kpa_max"]):
        reg_violations.append(
            f"P1 plateau RMSE {rmse_p1_plateau:.3f} kPa > {float(reg_bounds['p1_plateau_rmse_kpa_max']):.3f} kPa"
        )
    if max_abs_dvol > float(reg_bounds["mass_conservation_rel_max"]):
        reg_violations.append(
            f"max |dV/V0| {max_abs_dvol:.3e} > {float(reg_bounds['mass_conservation_rel_max']):.3e}"
        )
    if use_pcg and max_pcg_res is not None and max_pcg_res > float(reg_bounds["pcg_poisson_residual_max"]):
        reg_violations.append(
            f"PCG max Poisson residual {max_pcg_res:.3e} > {float(reg_bounds['pcg_poisson_residual_max']):.3e}"
        )

    v1_gaps = []
    if p1_peak_rel > float(v1_targets["marin_p1_peak_rel"]):
        v1_gaps.append(
            f"P1_peak rel error {p1_peak_rel*100:.2f}% > V1 {float(v1_targets['marin_p1_peak_rel'])*100:.1f}%"
        )
    if rmse_h4_mm > float(v1_targets["marin_h4_rmse_mm"]):
        v1_gaps.append(f"H4 RMSE {rmse_h4_mm:.2f} mm > V1 {float(v1_targets['marin_h4_rmse_mm']):.1f} mm")
    if rmse_h2_mm > float(v1_targets["marin_h2_rmse_mm"]):
        v1_gaps.append(f"H2 RMSE {rmse_h2_mm:.2f} mm > V1 {float(v1_targets['marin_h2_rmse_mm']):.1f} mm")
    if max_abs_dvol > float(v1_targets["mass_conservation_rel"]):
        v1_gaps.append(f"max |dV/V0| {max_abs_dvol:.3e} > V1 {float(v1_targets['mass_conservation_rel']):.3e}")
    if use_pcg and max_pcg_res is not None and max_pcg_res > float(v1_targets["poisson_residual_max"]):
        v1_gaps.append(f"PCG residual {max_pcg_res:.3e} > V1 {float(v1_targets['poisson_residual_max']):.3e}")

    parity_key = f"parity_10step_{10 * dispatches_per_step}disp"
    summary = {
        "benchmark": "Kleefsman et al. (2005) / SPHERIC Test 2 MARIN 3D Dam-Break With Instrumented Box",
        "experiment_source": _EXP_DATA["source"],
        "poisson_solver": "4-level Exact-Galerkin MG-preconditioned Solver.pcg (tol=1e-6)" if use_pcg else f"{N_POISSON_SWEEPS}-sweep Heavy-Ball Jacobi",
        "grid": {
            "nx": nx, "ny": ny, "nz": nz,
            "cells": n_cells,
            "state_floats": n_cells * 10,
            "dx_m": round(dx, 6),
            "dt_s": dt,
            "total_steps": total_steps,
            "dispatches_per_step": dispatches_per_step,
            "poisson_sweeps_per_step": 0 if use_pcg else N_POISSON_SWEEPS,
            "total_dispatches": total_steps * dispatches_per_step,
            "total_cell_dispatches": total_steps * dispatches_per_step * n_cells,
        },
        "vof_scheme": "Laminate 2-Pass Zalesak-MULES + 3D Isotropic CICSAM (2x sub-cycled, 0 extra memory)",
        "cpu_c99_1core": mc10,
        "gpu_metal_m1": {
            "steps": total_steps,
            "dispatches_per_step": dispatches_per_step,
            "cells": n_cells,
            "gpu_ms": round(tot_gpu_ms, 2),
            "wall_ms": round(tot_wall_ms, 2),
            "ms_per_step": round(ms_per_step, 4),
            "mcups": round(mcups, 2),
            "mdups": round(mdups, 2),
        },
        "gpu_vs_cpu_speedup": round(speedup, 2),
        "conservative_dram_bw_gbs": round(min_bw_gbs, 2),
        "poisson_rel_residuals": poisson_residuals,
        parity_key: {
            "max_alpha_diff": max_a_diff,
            "max_all_fields_diff": max_all_diff,
        },
        "peaks": {
            "P1_peak_kPa": round(p1_peak, 3),
            "P1_peak_t_s": round(p1_peak_t, 4),
            "P1_exp_raw_1000Hz_peak_kPa": _EXP_DATA["P1_raw_1000Hz_peak_kPa"],
            "P1_exp_25ms_avg_peak_kPa": _EXP_DATA["P1_25ms_avg_peak_kPa"],
            "P1_exp_peak_t_s": _EXP_DATA["P1_raw_1000Hz_peak_t_s"],
            "H2_peak_m": round(h2_peak, 4),
            "box_Fx_peak_N": round(fx_peak, 2),
            "u_max_mps": round(umax_all, 3),
        },
        "accuracy_vs_marin_spheric_test2": {
            "H4_rmse_m": round(rmse_h4, 4),
            "H2_rmse_m": round(rmse_h2, 4),
            "P1_post_impact_plateau_rmse_kPa": round(rmse_p1_plateau, 3),
        },
        "marin_experiment": {
            "H4": MARIN_EXP_H4,
            "H2": MARIN_EXP_H2,
            "P1": MARIN_EXP_P1,
        },
        "history": history,
        "centerline_xz_slices": slices_xz,
        "volume_drift_gate": {
            "max_rel_drift": args.max_vol_drift,
            "passed": len(vol_violations) == 0,
            "violations": vol_violations,
        },
        "accuracy_gate": {
            "mode": args.gate_mode,
            "p1_peak_rel_err": round(p1_peak_rel, 4),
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
        },
    }

    for tmpf in (init_bin, cur_in, out_c10, out_m10, diag_out, probe_out):
        if os.path.exists(tmpf):
            os.remove(tmpf)

    out_json = os.path.join(IF_DIR, "marin_highres_pcg_results.json" if use_pcg else "marin_highres_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f)
    print(
        f"\nSaved {out_json} ({os.path.getsize(out_json):,} bytes)!\n"
        f"  M1 GPU = {ms_per_step:.2f} ms/step ({mcups:.2f} MCUPS, {speedup:.2f}x CPU)\n"
        f"  P1_peak = {p1_peak:.2f} kPa @ {p1_peak_t:.3f}s (rel={p1_peak_rel*100:.1f}%; MARIN 1kHz: {_EXP_DATA['P1_raw_1000Hz_peak_kPa']:.2f} kPa, 25ms-avg: {_EXP_DATA['P1_25ms_avg_peak_kPa']:.2f} kPa @ {_EXP_DATA['P1_raw_1000Hz_peak_t_s']:.3f}s)\n"
        f"  RMSE vs official MARIN: H4 = {rmse_h4_mm:.1f} mm, H2 = {rmse_h2_mm:.1f} mm, P1 plateau (t>=0.5s) = {rmse_p1_plateau:.3f} kPa | u_max = {umax_all:.2f} m/s\n"
        f"  Accuracy regression gate ({args.gate_mode}): {'PASS' if not reg_violations else 'FAIL'} | V1 targets: {'PASS' if not v1_gaps else 'GAPS (' + '; '.join(v1_gaps) + ')'}"
    )
    if vol_violations:
        print("Volume conservation gate failed:\n  " + "\n  ".join(vol_violations), file=_sys.stderr)
        raise SystemExit(2)
    if reg_violations:
        print("MARIN accuracy regression gate failed:\n  " + "\n  ".join(reg_violations), file=_sys.stderr)
        raise SystemExit(2)
    if args.gate_mode == "v1" and v1_gaps:
        print("MARIN V1 roadmap targets not met:\n  " + "\n  ".join(v1_gaps), file=_sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
