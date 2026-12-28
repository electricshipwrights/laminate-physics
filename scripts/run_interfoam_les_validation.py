#!/usr/bin/env python3
"""
Phase 3 Two-Phase VOF-LES vs. SA-Upwind Validation & Speed Benchmark Suite (`lam_interfoam/interfoam.lam`):
Compares `@if2_mom_sa_predict` (1st-order upwind momentum + Spalart-Allmaras URANS) against
`@if2_mom_les_predict` (2nd-order Favre TVD-LW momentum + interface-damped Vreman 2004 SGS + Patankar harmonic viscosity)
on identical grids, time steps, and initial conditions on Apple M1 Metal GPU:

  1. `stokes`       : 3D Periodic 2nd-Order Stokes Wave Attenuation & Free-Surface nu_t Overproduction Test
                      (`96 x 8 x 40 = 30,720` cells, `2,400` steps = ~3.05 wave periods, Larsen & Fuhrman 2018 test)
  2. `dambreak102k` : 3D Dam-Break + Column Obstacle (`80 x 32 x 40 = 102,400` cells, `480` steps, Martin & Moyce 1952)
  3. `marin573k`    : SPHERIC Test 2 / MARIN 3D Dam-Break (`160 x 56 x 64 = 573,440` cells, `2,000` steps vs. 1 kHz lab gauges)
  4. `foil1m`       : 1.11M-Cell Shallow-Submergence Breaking Hydrofoil (`h/C = 0.28`) & Yawed Strut Ventilation (`480` steps)
"""
import argparse
import json
import math
import os
import struct
import subprocess
import sys
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)

from lam_cache import ensure_cached_kernel, ensure_cached_pipeline, user_work_dir
from lam_cli import find_lam_bin
from lam_sim import eval_marin_accuracy_gate, eval_volume_drift, moving_average_25ms, parse_fault_bits
from run_interfoam_dambreak import (
    MARTIN_MOYCE_EXP,
    build_dambreak_initial_state,
    parse_pipe_metrics,
)
from run_interfoam_marin import (
    MARIN_EXP_H2,
    MARIN_EXP_H4,
    MARIN_EXP_P1,
    _EXP_DATA as MARIN_EXP_DATA,
    build_marin_tank_state,
    interp_exp,
    pack_tail_bytes,
    read_state_tensor,
    write_full_input,
)
from run_interfoam_ventilation import (
    analyze_final_state,
    build_1m_towing_state,
)

IF_DIR = os.path.join(ROOT, "lam_interfoam")
CORPUS = os.path.join(IF_DIR, "interfoam.lay")
PROBS = os.path.join(IF_DIR, "problems.json")
OUT_JSON = os.path.join(IF_DIR, "les_validation_results.json")

GRAV = 9.81
RHO_A = 1.2
DRHO = 998.8
NU_WATER = 1.0e-6


def compile_if_pipeline(lam_bin, schedule, n_cells, prefix):
    pipe_dir, _ = ensure_cached_pipeline(lam_bin, CORPUS, schedule, n_cells, prefix=prefix)
    return os.path.join(pipe_dir, "pipe_c"), os.path.join(pipe_dir, "pipe_metal")


def compile_if_diag(lam_bin, n_cells, prefix):
    diag_dir = ensure_cached_kernel(
        lam_bin,
        CORPUS,
        "if6_two_phase_forces",
        prefix=prefix,
        required_bins=("bench_c", "bench_metal"),
        dims=f"N={n_cells}",
    )
    return os.path.join(diag_dir, "bench_metal")


# =============================================================================
# 1. Progressive 2nd-Order Stokes Wave Attenuation Benchmark (30,720 cells)
# =============================================================================

def build_stokes_wave_state(nx=96, ny=8, nz=40, dx=0.020):
    """
    Periodic-x, periodic-y 3D wave flume (`L_x = 1.92 m`, 2 full wavelengths `lambda = 0.96 m`,
    calm depth `h0 = 0.44 m`, amplitude `A0 = 0.025 m`, `k*A0 = 0.1636`).
    """
    ix, iy, iz = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    x = (ix + 0.5) * dx
    z = (iz - 0.5) * dx  # iz=0 is solid floor at z=-0.5*dx; water spans iz=1..22 -> z in [0, 0.44 m]

    h0 = 0.44
    z_ref = h0
    lam_w = 0.96
    k = 2.0 * math.pi / lam_w
    a0 = 0.025
    omega = math.sqrt(GRAV * k * math.tanh(k * h0))
    period = 2.0 * math.pi / omega

    sh = math.sinh(k * h0)
    ch = math.cosh(k * h0)
    a2 = 0.5 * k * (a0 ** 2) * ch * (2.0 + math.cosh(2.0 * k * h0)) / (sh ** 3)
    eta = a0 * np.cos(k * x) + a2 * np.cos(2.0 * k * x)

    bc = np.zeros((nx, ny, nz), dtype=np.float32)
    bc[:, :, 0] = -1.0   # tank floor
    bc[:, :, -1] = -2.0  # open top atmosphere
    is_fl = (bc > -0.5).astype(np.float32)
    is_atm = (bc < -1.75).astype(np.float32)

    z_top_water = h0 + eta
    alpha = np.clip((z_top_water - (z - 0.5 * dx)) / dx, 0.0, 1.0).astype(np.float32) * is_fl
    gz = (GRAV * (z - z_ref)).astype(np.float32)

    # Orbital velocity inside water + smooth exponential air decay above crest (solenoidal potential flow)
    z_eff_w = np.clip(z, 0.0, z_top_water)
    u_water = a0 * omega * (np.cosh(k * z_eff_w) / sh) * np.cos(k * x)
    w_water = a0 * omega * (np.sinh(k * z_eff_w) / sh) * np.sin(k * x)

    dz_air = np.maximum(0.0, z - z_top_water)
    u_air = -a0 * omega * (ch / sh) * np.exp(-k * dz_air) * np.cos(k * x)
    w_air = a0 * omega * np.exp(-k * dz_air) * np.sin(k * x)

    u0 = (alpha * u_water + (1.0 - alpha) * u_air).astype(np.float32) * (is_fl + is_atm)
    w0 = (alpha * w_water + (1.0 - alpha) * w_air).astype(np.float32) * (is_fl + is_atm)
    v0 = np.zeros((nx, ny, nz), dtype=np.float32)

    # Dynamic wave pressure p_dyn = rho_w * g * eta * cosh(k*z)/cosh(k*h0); p_rgh = p_tot + rho*gz
    # In calm water p_tot = -rho_w*gz => p_rgh = p_dyn inside water!
    p_dyn = (1000.0 * GRAV * eta * (np.cosh(k * z_eff_w) / ch) * alpha).astype(np.float32) * is_fl
    nu0 = np.full((nx, ny, nz), 1.0e-5, dtype=np.float32) * is_fl
    zeros = np.zeros((nx, ny, nz), dtype=np.float32)

    cells = np.stack([alpha, nu0, gz, bc, u0, v0, w0, p_dyn, p_dyn, zeros], axis=-1).astype(np.float32)
    meta = {"nx": nx, "ny": ny, "nz": nz, "dx": dx, "h0": h0, "lambda_m": lam_w, "k": k, "A0_m": a0, "omega": omega, "T_s": period}
    return cells, x, z, meta


def measure_stokes_metrics(st, x_g, dx, meta):
    a3 = st[..., 0]
    nu3 = st[..., 1]
    u3, v3, w3 = st[..., 4], st[..., 5], st[..., 6]
    bc3 = st[..., 3]
    fl = bc3 > -0.5

    # Column water depth h(x, y) over iz = 1..nz-2
    h_xy = np.sum(a3[:, :, 1:-1], axis=2) * dx
    eta_x = np.mean(h_xy, axis=1) - meta["h0"]
    x_1d = x_g[:, 0, 1]
    k = meta["k"]
    # Fundamental Fourier mode amplitude A1 = 2/Lx * |int eta(x) e^{-i k x} dx|
    c_cos = 2.0 * float(np.mean(eta_x * np.cos(k * x_1d)))
    c_sin = 2.0 * float(np.mean(eta_x * np.sin(k * x_1d)))
    a1_m = math.hypot(c_cos, c_sin)

    rho3 = RHO_A + DRHO * a3
    ke_j = float(np.sum(fl * 0.5 * rho3 * (u3**2 + v3**2 + w3**2)) * (dx**3))
    pe_wave_j = float(np.sum(0.5 * 1000.0 * GRAV * ((h_xy - meta["h0"]) ** 2)) * (dx**2))

    iface = fl & (a3 > 0.10) & (a3 < 0.90)
    nu_iface_mean = float(np.mean(nu3[iface])) if np.any(iface) else 0.0
    nu_iface_max = float(np.max(nu3[iface])) if np.any(iface) else 0.0
    water_bulk = fl & (a3 >= 0.90)
    nu_bulk_mean = float(np.mean(nu3[water_bulk])) if np.any(water_bulk) else 0.0

    return {
        "A1_mm": round(a1_m * 1000.0, 3),
        "eta_crest_mm": round(float(np.max(eta_x)) * 1000.0, 2),
        "eta_trough_mm": round(float(np.min(eta_x)) * 1000.0, 2),
        "ke_J": round(ke_j, 5),
        "pe_wave_J": round(pe_wave_j, 5),
        "mech_energy_J": round(ke_j + pe_wave_j, 5),
        "iface_nu_over_nuw_mean": round(nu_iface_mean / NU_WATER, 1),
        "iface_nu_over_nuw_max": round(nu_iface_max / NU_WATER, 1),
        "bulk_nu_over_nuw_mean": round(nu_bulk_mean / NU_WATER, 1),
        "diffuse_cells": int(np.sum(iface)),
    }


def run_stokes_suite(lam_bin, max_vol_drift=0.02, violations=None, models=None):
    print("\n=== [1/4] 3D Progressive Stokes Wave Attenuation & Free-Surface nu_t Test (30,720 cells) ===")
    cells0, x_g, z_g, meta = build_stokes_wave_state()
    nx, ny, nz = meta["nx"], meta["ny"], meta["nz"]
    n_cells = nx * ny * nz
    dx = meta["dx"]
    dt = 0.0010
    total_steps = 2400  # 2.40 s = 3.052 wave periods
    dims = (nx, ny, nz)
    cfg = (dt, dx, 0.0, 1.0, 0.78, 0.50)
    tail = pack_tail_bytes(dims, cfg)
    m0 = measure_stokes_metrics(cells0, x_g, dx, meta)

    results = {"setup": {**meta, "dt_s": dt, "steps": total_steps, "periods": round(total_steps * dt / meta["T_s"], 3)}, "initial": m0, "models": {}}
    if models is None:
        models = [
            ("sa_upwind", "if2_mom_sa_predict:1,if3_prgh_rhs_init:1,if4_prgh_poisson:16,if5_vof_vel_step:1"),
            ("vreman_les", "if2_mom_les_predict:1,if3_prgh_rhs_init:1,if4_prgh_poisson:16,if5_vof_vel_step:1"),
        ]
    for key, sched in models:
        _, pipe_m = compile_if_pipeline(lam_bin, sched, n_cells, f"lam_les_stokes_{key}")
        wdir = user_work_dir(f"les_stokes_{key}")
        in_bin = os.path.join(wdir, "in.bin")
        out_bin = os.path.join(wdir, "out.bin")
        write_full_input(in_bin, cells0, tail)
        r = subprocess.run([pipe_m, in_bin, out_bin, str(total_steps)], capture_output=True, text=True, check=True)
        mm = parse_pipe_metrics(r.stdout)
        raw_gpu_ms = mm["total_or_gpu_ms"]
        raw_wall_ms = mm["wall_ms"]
        eff_ms = raw_wall_ms if raw_gpu_ms < 0.25 * raw_wall_ms else raw_gpu_ms
        eff_ms_step = eff_ms / total_steps
        eff_mcups = (total_steps * n_cells) / (eff_ms * 1000.0)
        eff_mdups = eff_mcups * mm["dispatches_per_step"]
        st_end = read_state_tensor(out_bin, nx, ny, nz)
        m_end = measure_stokes_metrics(st_end, x_g, dx, meta)
        amp_ret = m_end["A1_mm"] / m0["A1_mm"]
        eng_ret = m_end["mech_energy_J"] / m0["mech_energy_J"]
        vol0 = float(np.sum(cells0[..., 0]))
        vol1 = float(np.sum(st_end[..., 0]))
        rel_dvol, v_err = eval_volume_drift(vol0, vol1, max_vol_drift, f"stokes/{key}")
        if v_err is not None and violations is not None:
            violations.append(v_err)
        results["models"][key] = {
            "schedule": sched,
            "dispatches_per_step": mm["dispatches_per_step"],
            "gpu_ms": round(raw_gpu_ms, 3),
            "wall_ms": round(raw_wall_ms, 3),
            "ms_per_step": round(eff_ms_step, 4),
            "mcups": round(eff_mcups, 2),
            "mdups": round(eff_mdups, 2),
            "final": m_end,
            "amplitude_retention": round(amp_ret, 4),
            "energy_retention": round(eng_ret, 4),
            "rel_vol_drift": rel_dvol,
            "vol_drift_passed": v_err is None,
        }
        print(
            f"  [{key:10s}] {eff_ms_step:.3f} ms/step ({eff_mdups:.1f} MDUPS) | "
            f"A1: {m0['A1_mm']:.2f} -> {m_end['A1_mm']:.2f} mm ({amp_ret*100:.1f}% retained) | "
            f"E_mech: {eng_ret*100:.1f}% | iface nu_t/nu_w mean={m_end['iface_nu_over_nuw_mean']:.1f}x (max={m_end['iface_nu_over_nuw_max']:.1f}x)"
        )
    return results


# =============================================================================
# 2. 102,400-Cell Dam-Break + Column Obstacle Speed & Martin-Moyce Validation
# =============================================================================

def run_dambreak102k_suite(lam_bin, max_vol_drift=0.02, violations=None):
    print("\n=== [2/4] 102,400-Cell 3D Dam-Break Speed, C99/Metal Parity & Martin-Moyce Validation ===")
    nx, ny, nz = 80, 32, 40
    n_cells = nx * ny * nz
    dx, dt = 0.020, 0.0015
    a_col = 0.40
    dims = (nx, ny, nz)
    cfg = (dt, dx, 0.0, 1.25, 0.78, 0.58)
    tail = pack_tail_bytes(dims, cfg)
    cells_list, _, _, _, _ = build_dambreak_initial_state(nx, ny, nz, dx)
    cells0 = np.array(cells_list, dtype=np.float32).reshape((nx, ny, nz, 10))
    fl_mask = cells0[..., 3] > -0.5
    vol0 = float(np.sum(cells0[..., 0][fl_mask], dtype=np.float64) * (dx ** 3))
    bypass_y = 4  # y = 0.09 m unobstructed side channel matching run_interfoam_dambreak.py

    out = {"models": {}}
    for key, mom_word in [("sa_upwind", "if2_mom_sa_predict"), ("vreman_les", "if2_mom_les_predict")]:
        sched = f"{mom_word}:1,if3_prgh_rhs_init:1,if4_prgh_poisson:12,if5_vof_vel_step:1"
        pipe_c, pipe_m = compile_if_pipeline(lam_bin, sched, n_cells, f"lam_les_db102k_{key}")
        wdir = user_work_dir(f"les_db102k_{key}")
        in_bin = os.path.join(wdir, "in.bin")
        c20_bin = os.path.join(wdir, "c20.bin")
        m20_bin = os.path.join(wdir, "m20.bin")
        write_full_input(in_bin, cells0, tail)

        rc = subprocess.run([pipe_c, in_bin, c20_bin, "20"], capture_output=True, text=True, check=True)
        rm = subprocess.run([pipe_m, in_bin, m20_bin, "20"], capture_output=True, text=True, check=True)
        mc20 = parse_pipe_metrics(rc.stdout)
        ac = read_state_tensor(c20_bin, nx, ny, nz)
        am = read_state_tensor(m20_bin, nx, ny, nz)
        diff_a = float(np.max(np.abs(ac[..., 0] - am[..., 0])))
        diff_all = float(np.max(np.abs(ac - am)))

        # Pure uninterrupted 480-step GPU timing pass
        m480_bin = os.path.join(wdir, "m480.bin")
        r480 = subprocess.run([pipe_m, in_bin, m480_bin, "480"], capture_output=True, text=True, check=True)
        mm480 = parse_pipe_metrics(r480.stdout)

        # Sample surge front every 30 steps against Martin & Moyce (1952)
        cur_in = os.path.join(wdir, "cur.bin")
        tmp_out = os.path.join(wdir, "step.bin")
        write_full_input(cur_in, cells0, tail)
        sim_pts = [(0.0, 1.0)]
        for ch in range(1, 17):
            subprocess.run([pipe_m, cur_in, tmp_out, "30"], capture_output=True, check=True)
            st = read_state_tensor(tmp_out, nx, ny, nz)
            with open(tmp_out, "ab") as fa:
                fa.write(tail)
            os.replace(tmp_out, cur_in)
            t_s = ch * 30 * dt
            t_star = t_s * math.sqrt(GRAV / a_col)
            wet_x = np.where(st[1:-1, bypass_y, 1, 0] > 0.25)[0] + 1
            x_over_a = float((wet_x[-1] * dx) / a_col) if len(wet_x) > 0 else 1.0
            sim_pts.append((t_star, x_over_a))

        st_end = read_state_tensor(m480_bin, nx, ny, nz)
        vol_end = float(np.sum(st_end[..., 0][fl_mask], dtype=np.float64) * (dx ** 3))
        rel_dvol, v_err = eval_volume_drift(vol0, vol_end, max_vol_drift, f"dambreak102k/{key}")
        if v_err is not None and violations is not None:
            violations.append(v_err)
        ts_arr = np.array([p[0] for p in sim_pts])
        xs_arr = np.array([p[1] for p in sim_pts])
        mm_errs = [float(np.interp(pt["T_star"], ts_arr, xs_arr)) - pt["X_over_a"] for pt in MARTIN_MOYCE_EXP[1:]]
        mm_rmse = float(np.sqrt(np.mean(np.square(mm_errs))))

        out["models"][key] = {
            "cpu_c99_ms_per_step": mc20["ms_per_step"],
            "gpu_ms_480": mm480["total_or_gpu_ms"],
            "gpu_ms_per_step": mm480["ms_per_step"],
            "mcups": mm480["mcups"],
            "mdups": mm480["mdups"],
            "parity_20step_alpha": diff_a,
            "parity_20step_all": diff_all,
            "martin_moyce_rmse": round(mm_rmse, 4),
            "surge_series": [{"T_star": round(t, 3), "X_over_a": round(x, 3)} for t, x in sim_pts[:9]],
            "rel_vol_drift": rel_dvol,
            "vol_drift_passed": v_err is None,
            "alpha_bounds": [float(np.min(st_end[..., 0])), float(np.max(st_end[..., 0]))],
        }
        print(
            f"  [{key:10s}] GPU={mm480['ms_per_step']:.4f} ms/step ({mm480['mcups']:.2f} MCUPS / {mm480['mdups']:.1f} MDUPS, "
            f"total={mm480['total_or_gpu_ms']:.1f} ms) | C99/Metal 20-step alpha_diff={diff_a:.2e} | "
            f"Martin-Moyce RMSE={mm_rmse:.4f} | dV/V0={(vol_end-vol0)/vol0:+.2e}"
        )
    return out


# =============================================================================
# 3. 573,440-Cell SPHERIC Test 2 / MARIN 3D Dam-Break Re-Validation
# =============================================================================

def run_marin573k_les(lam_bin, max_vol_drift=0.02, violations=None, accuracy_violations=None, gate_mode="regression", sched_override=None, cache_tag="lam_les_marin573k", model_label="marin573k/vreman_les"):
    print(f"\n=== [3/4] 573,440-Cell SPHERIC Test 2 / MARIN 3D Dam-Break ({model_label} vs. SA-Upwind Baseline) ===")
    nx, ny, nz = 160, 56, 64
    n_cells = nx * ny * nz
    cells_np, dx, x_g, y_g, z_g, obs_mask = build_marin_tank_state(nx, ny, nz)
    dt = 0.000625
    dims = (nx, ny, nz)
    cfg = (dt, dx, 0.0, 1.0, 0.75, 0.45)
    tail = pack_tail_bytes(dims, cfg)

    sched_les = sched_override or "if2_mom_les_predict:1,if3_prgh_rhs_init:1,if4_prgh_poisson:20,if5_vof_vel_step:1"
    pipe_c, pipe_m = compile_if_pipeline(lam_bin, sched_les, n_cells, cache_tag)
    diag_bin = compile_if_diag(lam_bin, n_cells, "lam_les_marin573k_diag")
    wdir = user_work_dir(cache_tag)

    init_bin = os.path.join(wdir, "init.bin")
    c10_bin = os.path.join(wdir, "c10.bin")
    m10_bin = os.path.join(wdir, "m10.bin")
    write_full_input(init_bin, cells_np, tail)
    rc10 = subprocess.run([pipe_c, init_bin, c10_bin, "10"], capture_output=True, text=True, check=True)
    rm10 = subprocess.run([pipe_m, init_bin, m10_bin, "10"], capture_output=True, text=True, check=True)
    mc10 = parse_pipe_metrics(rc10.stdout)
    ac10 = read_state_tensor(c10_bin, nx, ny, nz)
    am10 = read_state_tensor(m10_bin, nx, ny, nz)
    max_a_diff = float(np.max(np.abs(ac10[..., 0] - am10[..., 0])))
    max_all_diff = float(np.max(np.abs(ac10 - am10)))
    print(f"  10-step (270-dispatch) C99 vs Metal parity: alpha={max_a_diff:.3e}, all={max_all_diff:.3e}")

    mid_y = ny // 2
    ix_h4 = int(round(0.582 / dx + 0.5))
    ix_h2 = int(round(2.228 / dx + 0.5))
    obs_ix_min = int(np.min(np.where(obs_mask[:, mid_y, 1])[0]))
    ix_p1 = obs_ix_min - 1
    z1 = float(z_g[ix_p1, mid_y, 1])
    z2 = float(z_g[ix_p1, mid_y, 2])
    wz2 = float(np.clip((0.021 - z1) / (z2 - z1), 0.0, 1.0))
    wz1 = 1.0 - wz2
    iy_p1_lo = int(np.argmin(np.abs(y_g[ix_p1, :, 1] - (-0.0255))))
    p1_y_slice = slice(max(3, iy_p1_lo - 1), min(ny - 3, iy_p1_lo + 2))

    total_steps = 2000
    chunk_steps = 20
    vol0 = float(np.sum(cells_np[..., 0], dtype=np.float64) * (dx ** 3))
    cur_in = os.path.join(wdir, "cur.bin")
    state_tmp = os.path.join(wdir, "step.bin")
    diag_out = os.path.join(wdir, "diag.bin")
    write_full_input(cur_in, cells_np, tail)

    history = []
    tot_gpu_ms = 0.0
    tot_wall_ms = 0.0
    tot_eff_ms = 0.0
    dispatches_per_step = None

    def p1_kpa_of(st):
        # Total static + dynamic gauge pressure p_tot = p_rgh - rho(alpha) * gz interpolated to P1 (z = 0.021 m)
        a_patch = st[ix_p1, p1_y_slice, 1:3, 0]
        gz_patch = st[ix_p1, p1_y_slice, 1:3, 2]
        pr_patch = st[ix_p1, p1_y_slice, 1:3, 7]
        rho_patch = RHO_A + DRHO * a_patch
        ptot_patch = (pr_patch - rho_patch * gz_patch) * a_patch
        ptot_p1_pa = float(np.mean(wz1 * ptot_patch[:, 0] + wz2 * ptot_patch[:, 1]))
        return max(0.0, ptot_p1_pa / 1000.0)

    p1_samples = []

    def sample(step_num, in_path, st):
        subprocess.run([diag_bin, in_path, diag_out, "1"], capture_output=True, check=True)
        with open(diag_out, "rb") as fd:
            wv, _, _, _, fx, fz = struct.unpack("<6f", fd.read(24))
        a3 = st[..., 0]
        h4_m = float(np.sum(a3[ix_h4, mid_y - 1:mid_y + 2, 1:-1]) / 3.0 * dx)
        h2_m = float(np.sum(a3[ix_h2, mid_y - 1:mid_y + 2, 1:-1]) / 3.0 * dx)
        p1_kpa = p1_kpa_of(st)
        spd_max = float(np.max(np.sqrt(st[..., 4]**2 + st[..., 5]**2 + st[..., 6]**2)))
        rel_dvol, v_err = eval_volume_drift(vol0, wv, max_vol_drift, f"{model_label} step={step_num}")
        if v_err is not None and violations is not None:
            violations.append(v_err)
        history.append({
            "step": step_num,
            "t_sec": round(step_num * dt, 4),
            "H4_m": round(h4_m, 4),
            "H2_m": round(h2_m, 4),
            "P1_kPa": round(p1_kpa, 3),
            "box_fx_N": round(fx, 2),
            "box_fz_N": round(fz, 2),
            "rel_vol_drift": rel_dvol,
            "diffuse_cells": int(np.sum((a3 > 0.1) & (a3 < 0.9))),
            "u_max_mps": round(spd_max, 3),
        })

    sample(0, cur_in, cells_np)
    p1_samples.append((0.0, p1_kpa_of(cells_np)))
    for c_idx in range(1, (total_steps // chunk_steps) + 1):
        step_num = c_idx * chunk_steps
        # Through the impact, sample P1 every 2.5 ms so it can be averaged over 25 ms like the experiment.
        n_sub = 5 if 0.35 < step_num * dt <= 0.65 else 1
        for sub in range(1, n_sub + 1):
            r = subprocess.run([pipe_m, cur_in, state_tmp, str(chunk_steps // n_sub)], capture_output=True, text=True, check=True)
            mm = parse_pipe_metrics(r.stdout)
            if dispatches_per_step is None:
                dispatches_per_step = mm["dispatches_per_step"]
            tot_gpu_ms += mm["total_or_gpu_ms"]
            tot_wall_ms += mm["wall_ms"]
            tot_eff_ms += mm["wall_ms"] if mm["total_or_gpu_ms"] < 0.25 * mm["wall_ms"] else mm["total_or_gpu_ms"]
            st_arr = read_state_tensor(state_tmp, nx, ny, nz)
            with open(state_tmp, "ab") as fa:
                fa.write(tail)
            os.replace(state_tmp, cur_in)
            t_sub = (step_num - chunk_steps + sub * (chunk_steps // n_sub)) * dt
            p1_samples.append((t_sub, p1_kpa_of(st_arr)))
        sample(step_num, cur_in, st_arr)
        if c_idx % 20 == 0 or step_num in (660, 680, 700, 720, 740, 760):
            h = history[-1]
            print(f"  step {step_num:4d} (t={h['t_sec']:.4f}s): H4={h['H4_m']:.3f}m H2={h['H2_m']:.3f}m P1={h['P1_kPa']:6.3f}kPa Fx={h['box_fx_N']:6.1f}N")

    ms_per_step = tot_eff_ms / total_steps
    mcups = (total_steps * n_cells) / (tot_eff_ms * 1000.0)
    mdups = mcups * float(dispatches_per_step or 1)

    p1_peak_pt = max(history, key=lambda h: h["P1_kPa"])
    p1_avg = moving_average_25ms(p1_samples)
    p1_avg_peak_t, p1_avg_peak = max(p1_avg, key=lambda q: q[1])
    h4_rmse = float(np.sqrt(np.mean([(h["H4_m"] - interp_exp(MARIN_EXP_H4, "h_m", h["t_sec"])) ** 2 for h in history])))
    h2_rmse = float(np.sqrt(np.mean([(h["H2_m"] - interp_exp(MARIN_EXP_H2, "h_m", h["t_sec"])) ** 2 for h in history])))
    p1_plat_rmse = float(np.sqrt(np.mean([
        (h["P1_kPa"] - interp_exp(MARIN_EXP_P1, "p_25ms_avg_kpa", h["t_sec"])) ** 2
        for h in history if h["t_sec"] >= 0.50
    ])))

    baselines_path = os.path.join(ROOT, "validation", "baselines.json")
    with open(baselines_path, "r", encoding="utf-8") as bf:
        baselines = json.load(bf)
    max_abs_dvol = max(abs(h["rel_vol_drift"]) for h in history)
    accuracy_gate = eval_marin_accuracy_gate(
        p1_peak_kpa=p1_peak_pt["P1_kPa"],
        p1_exp_25ms_kpa=float(MARIN_EXP_DATA["P1_25ms_avg_peak_kPa"]),
        rmse_h4_m=h4_rmse,
        rmse_h2_m=h2_rmse,
        rmse_p1_plateau_kpa=p1_plat_rmse,
        max_abs_dvol=max_abs_dvol,
        baselines=baselines,
        use_pcg=False,
        gate_mode=gate_mode,
        label=model_label,
    )
    if accuracy_violations is not None:
        accuracy_violations.extend(accuracy_gate["regression_violations"])
        if gate_mode == "v1":
            accuracy_violations.extend(accuracy_gate["v1_gaps"])

    base = json.load(open(os.path.join(IF_DIR, "marin_highres_results.json")))
    res = {
        "baseline_sa_upwind": {
            "gpu_ms": base["gpu_metal_m1"]["gpu_ms"],
            "ms_per_step": base["gpu_metal_m1"]["ms_per_step"],
            "mcups": base["gpu_metal_m1"]["mcups"],
            "mdups": base["gpu_metal_m1"]["mdups"],
            "P1_peak_kPa": base["peaks"]["P1_peak_kPa"],
            "P1_peak_t_s": base["peaks"]["P1_peak_t_s"],
            "P1_25ms_avg_peak_kPa": base["peaks"]["P1_25ms_avg_peak_kPa"],
            "P1_25ms_avg_peak_t_s": base["peaks"]["P1_25ms_avg_peak_t_s"],
            "box_Fx_peak_N": base["peaks"]["box_Fx_peak_N"],
            "H4_rmse_m": base["accuracy_vs_marin_spheric_test2"]["H4_rmse_m"],
            "H2_rmse_m": base["accuracy_vs_marin_spheric_test2"]["H2_rmse_m"],
            "P1_plateau_rmse_kPa": base["accuracy_vs_marin_spheric_test2"]["P1_post_impact_plateau_rmse_kPa"],
        },
        "vreman_les": {
            "schedule": sched_les,
            "dispatches_per_step": dispatches_per_step,
            "cpu_c99_ms_per_step": mc10["ms_per_step"],
            "gpu_ms": round(tot_gpu_ms, 2),
            "wall_ms": round(tot_wall_ms, 2),
            "ms_per_step": round(ms_per_step, 4),
            "mcups": round(mcups, 2),
            "mdups": round(mdups, 2),
            "parity_10step_alpha": max_a_diff,
            "parity_10step_all": max_all_diff,
            "P1_peak_kPa": p1_peak_pt["P1_kPa"],
            "P1_peak_t_s": p1_peak_pt["t_sec"],
            "P1_25ms_avg_peak_kPa": round(p1_avg_peak, 3),
            "P1_25ms_avg_peak_t_s": round(p1_avg_peak_t, 4),
            "P1_25ms_avg": [{"t_sec": round(t, 4), "P1_kPa": round(v, 3)} for t, v in p1_avg],
            "box_Fx_peak_N": max(h["box_fx_N"] for h in history),
            "H4_rmse_m": round(h4_rmse, 4),
            "H2_rmse_m": round(h2_rmse, 4),
            "P1_plateau_rmse_kPa": round(p1_plat_rmse, 3),
            "final_rel_vol_drift": history[-1]["rel_vol_drift"],
            "max_abs_rel_vol_drift": max_abs_dvol,
            "accuracy_gate": accuracy_gate,
        },
    }
    print(
        f"  -> MARIN LES Summary: {ms_per_step:.3f} ms/step ({mcups:.2f} MCUPS / {mdups:.1f} MDUPS) | "
        f"P1 peak={p1_peak_pt['P1_kPa']:.3f} kPa @ t={p1_peak_pt['t_sec']:.4f} s (exp 0.415 s, SA-upwind 0.475 s) | "
        f"H4 RMSE={h4_rmse*1000:.2f} mm, H2 RMSE={h2_rmse*1000:.2f} mm, P1 plateau RMSE={p1_plat_rmse:.3f} kPa | "
        f"Accuracy gate ({gate_mode}): {'PASS' if accuracy_gate['regression_passed'] else 'FAIL'}"
    )
    return res


# =============================================================================
# 4. 1,105,920-Cell Shallow-Submergence Breaking Hydrofoil & Strut Ventilation
# =============================================================================

def run_foil1m_les(lam_bin, max_vol_drift=0.05, violations=None):
    print("\n=== [4/4] 1,105,920-Cell Shallow Breaking Hydrofoil (h/C = 0.28) & Strut Ventilation ===")
    nx, ny, nz = 192, 72, 80
    n_cells = nx * ny * nz
    dx, dt, u_inf = 0.020, 0.00080, 1.85
    dims = (nx, ny, nz)
    cfg = (dt, dx, u_inf, 1.0, 0.75, 0.45)
    tail = pack_tail_bytes(dims, cfg)
    cells_np, in_foil, in_strut, z_ref, _, x_g, y_g, z_g = build_1m_towing_state(nx, ny, nz, dx, u_inf, 0.28)
    vol0 = float(np.sum(cells_np[..., 0], dtype=np.float64) * (dx ** 3))

    sched_les = "if2_mom_les_predict:1,if3_prgh_rhs_init:1,if4_prgh_poisson:14,if5_vof_vel_step:1"
    _, pipe_m = compile_if_pipeline(lam_bin, sched_les, n_cells, "lam_les_foil1m")
    diag_m = compile_if_diag(lam_bin, n_cells, "lam_les_foil1m_diag")
    wdir = user_work_dir("les_foil1m")

    cur_in = os.path.join(wdir, "in.bin")
    state_tmp = os.path.join(wdir, "step.bin")
    diag_out = os.path.join(wdir, "diag.bin")
    write_full_input(cur_in, cells_np, tail)

    tot_gpu_ms = 0.0
    fx = fz = wv = 0.0
    for ch in range(1, 7):
        r = subprocess.run([pipe_m, cur_in, state_tmp, "80"], capture_output=True, text=True, check=True)
        mm = parse_pipe_metrics(r.stdout)
        tot_gpu_ms += mm["total_or_gpu_ms"]
        with open(state_tmp, "ab") as fa:
            fa.write(tail)
        os.replace(state_tmp, cur_in)
        r_dg = subprocess.run([diag_m, cur_in, diag_out, "1"], capture_output=True, text=True, check=True)
        parse_fault_bits(r_dg.stdout, f"foil1m/vreman_les diag step={ch*80}")
        with open(diag_out, "rb") as fd:
            wv, _, _, _, fx, fz = struct.unpack("<6f", fd.read(24))
        rel_dvol, v_err = eval_volume_drift(vol0, wv, max_vol_drift, f"foil1m/vreman_les step={ch*80}")
        if v_err is not None and violations is not None:
            violations.append(v_err)
        print(f"  step {ch*80:3d} (t={ch*80*dt:.3f}s): Drag Fx={fx:7.2f} N, Lift Fz={fz:7.2f} N, Vol={wv:.4f} m^3 (dV/V0={rel_dvol:+.2e})")

    st_final = read_state_tensor(cur_in, nx, ny, nz)
    an = analyze_final_state(st_final, in_foil, in_strut, dx, z_ref, u_inf, z_g, x_g, y_g)
    ms_per_step = tot_gpu_ms / 480.0
    mcups = (480.0 * n_cells) / (tot_gpu_ms * 1000.0)
    mdups = mcups * 17.0

    base_all = json.load(open(os.path.join(IF_DIR, "ventilation_1m_results.json")))
    base_sh = base_all["cases"]["shallow_cicsam"]
    res = {
        "baseline_sa_upwind": {
            "gpu_ms": base_sh["gpu_ms"],
            "ms_per_step": base_sh["ms_per_step"],
            "mcups": base_sh["mcups"],
            "mdups": base_sh["mdups"],
            "final_lift_fz_N": base_sh["final_lift_fz_N"],
            "final_drag_fx_N": base_sh["final_drag_fx_N"],
            "eta_trough_mm": base_sh["eta_trough_mm"],
            "eta_crest_mm": base_sh["eta_crest_mm"],
            "max_wave_slope_deta_dx": base_sh["max_wave_slope_deta_dx"],
            "strut_ventilation_depth_mm": base_sh["strut_ventilation_depth_mm"],
            "eff_interface_thickness_cells": base_sh["eff_interface_thickness_cells"],
            "diffuse_cells_active": base_sh["diffuse_cells_active"],
        },
        "vreman_les": {
            "gpu_ms": round(tot_gpu_ms, 2),
            "ms_per_step": round(ms_per_step, 4),
            "mcups": round(mcups, 2),
            "mdups": round(mdups, 2),
            "final_lift_fz_N": round(fz, 2),
            "final_drag_fx_N": round(fx, 2),
            "eta_trough_mm": an["eta_trough_mm"],
            "eta_crest_mm": an["eta_crest_mm"],
            "max_wave_slope_deta_dx": an["max_wave_slope_deta_dx"],
            "strut_ventilation_depth_mm": an["strut_ventilation_depth_mm"],
            "strut_ventilation_vol_cm3": an["strut_ventilation_vol_cm3"],
            "eff_interface_thickness_cells": an["eff_interface_thickness_cells"],
            "diffuse_cells_active": an["diffuse_cells_active"],
        },
    }
    print(
        f"  -> 1.11M Foil LES: {ms_per_step:.3f} ms/step ({mcups:.2f} MCUPS / {mdups:.1f} MDUPS) | "
        f"Lift={fz:.2f} N, Drag={fx:.2f} N | slope={an['max_wave_slope_deta_dx']:.3f} ({math.degrees(math.atan(an['max_wave_slope_deta_dx'])):.1f} deg) | "
        f"vent_depth={an['strut_ventilation_depth_mm']:.1f} mm | thickness={an['eff_interface_thickness_cells']:.2f} cells"
    )
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="all", choices=["stokes", "dambreak102k", "marin573k", "foil1m", "fast", "all"])
    ap.add_argument("--max-vol-drift", type=float, default=0.02, help="Max relative water-volume drift for closed/periodic cases")
    ap.add_argument("--max-open-vol-drift", type=float, default=0.05, help="Max relative water-volume drift for open towing cases")
    ap.add_argument(
        "--gate-mode",
        choices=("regression", "v1"),
        default="regression",
        help="MARIN accuracy gate enforcement from validation/baselines.json",
    )
    ap.add_argument(
        "--append-plic",
        action="store_true",
        help="Append consistent mass-momentum Geometric PLIC (sa_plic, vreman_les_plic) results to existing JSON.",
    )
    ap.add_argument(
        "--include-plic",
        action="store_true",
        help="Also run consistent mass-momentum Geometric PLIC (sa_plic, vreman_les_plic) in the same pass.",
    )
    args = ap.parse_args()

    lam_bin = find_lam_bin(ROOT)
    data = json.load(open(OUT_JSON)) if os.path.exists(OUT_JSON) else {}
    vol_violations = []
    accuracy_violations = []

    def run_plic_into(target):
        if args.suite in ("stokes", "fast", "all"):
            st_plic = run_stokes_suite(
                lam_bin,
                max_vol_drift=args.max_vol_drift,
                violations=vol_violations,
                models=[
                    ("sa_plic", "if1_plic_advect:1,if2_mom_sa_visc:1,if3_prgh_rhs_init:1,if4_prgh_poisson:16,if5_vel_correct:1"),
                    ("vreman_les_plic", "if1_plic_advect:1,if2_mom_les_visc:1,if3_prgh_rhs_init:1,if4_prgh_poisson:16,if5_vel_correct:1"),
                ],
            )
            target.setdefault("stokes_wave_31k", {}).setdefault("models", {}).update(st_plic["models"])
        if args.suite in ("marin573k", "all"):
            m_plic = run_marin573k_les(
                lam_bin,
                max_vol_drift=args.max_vol_drift,
                violations=vol_violations,
                accuracy_violations=accuracy_violations,
                gate_mode=args.gate_mode,
                sched_override="if1_plic_advect:1,if2_mom_les_visc:1,if3_prgh_rhs_init:1,if4_prgh_poisson:20,if5_vel_correct:1",
                cache_tag="lam_les_marin573k_plic",
                model_label="marin573k/vreman_les_plic",
            )
            target.setdefault("marin_573k", {})["vreman_les_plic"] = m_plic["vreman_les"]

    if args.append_plic:
        run_plic_into(data)
        with open(OUT_JSON, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        print(f"\nAppended PLIC results to {OUT_JSON}!")
        if vol_violations:
            raise RuntimeError("Volume conservation gate failed:\n  " + "\n  ".join(vol_violations))
        if accuracy_violations:
            raise RuntimeError("MARIN accuracy gate failed:\n  " + "\n  ".join(accuracy_violations))
        return

    if args.suite in ("stokes", "fast", "all"):
        data["stokes_wave_31k"] = run_stokes_suite(lam_bin, max_vol_drift=args.max_vol_drift, violations=vol_violations)
    if args.suite in ("dambreak102k", "fast", "all"):
        data["dambreak_102k"] = run_dambreak102k_suite(lam_bin, max_vol_drift=args.max_vol_drift, violations=vol_violations)
    if args.suite in ("marin573k", "all"):
        data["marin_573k"] = run_marin573k_les(
            lam_bin,
            max_vol_drift=args.max_vol_drift,
            violations=vol_violations,
            accuracy_violations=accuracy_violations,
            gate_mode=args.gate_mode,
        )
    if args.suite in ("foil1m", "all"):
        data["foil_breaking_1m"] = run_foil1m_les(lam_bin, max_vol_drift=args.max_open_vol_drift, violations=vol_violations)
    if args.include_plic:
        run_plic_into(data)

    data["volume_drift_gate"] = {
        "max_rel_drift": args.max_vol_drift,
        "max_open_rel_drift": args.max_open_vol_drift,
        "passed": len(vol_violations) == 0,
        "violations": vol_violations,
    }
    if args.suite in ("marin573k", "all"):
        data["marin_accuracy_gate"] = data["marin_573k"]["vreman_les"]["accuracy_gate"]
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"\nSaved {OUT_JSON}!")
    if vol_violations:
        raise RuntimeError("Volume conservation gate failed:\n  " + "\n  ".join(vol_violations))
    if accuracy_violations:
        raise RuntimeError("MARIN accuracy gate failed:\n  " + "\n  ".join(accuracy_violations))


if __name__ == "__main__":
    main()
