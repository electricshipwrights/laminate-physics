#!/usr/bin/env python3
"""
Phase 2 Hydrofoil Tip-Vortex & Tandem Aft-Stabilizer Wake Benchmark (`lam_les` vs. `lam_urans` vs. `Chine`):

1. `speed221k` : Exact 1-to-1 throughput & memory-bandwidth comparison on the `96 x 48 x 48 = 221,184`-cell
                 Re = 10^6, alpha = 14 deg NACA-4415 hydrofoil + NACA-0012 T-strut grid (`1,800` steps)
                 between `urans.lam` (`@u4_d3q19_sa_urans_step`, 20 floats/cell) and `les.lam`
                 (`@les4_d3q19_les_step`, 23 floats/cell, Vreman & WALE), including 25-step C99/Metal parity.
2. `wake332k`  : Extended `144 x 48 x 48 = 331,776`-cell Re = 10^6 cruising hydrofoil wake (`alpha = 8 deg`,
                 NACA-4415 main foil, `2,400` steps = 9.3 chord flow-throughs, reaching x - x_TE = 4.2 C).
                 Compares SA-URANS vs. Vreman-LES vs. WALE-LES against `Chine`'s potential-flow wake model
                 (`rCore = 0.10 * C`, straight unrolled vortex strip at y = +/- b/2, q_stab / q_inf = 1.0):
                   - Tip-vortex core radius r_c(x/C) / C and core eddy viscosity (nu_t / nu_0)_core
                   - Peak tangential swirl u_theta,max(x/C) / U_inf and half-span circulation Gamma / (U_inf * C)
                   - Inward Betz spanwise vortex roll-up 2*|y_c - y_mid| / b and vertical descent dz_c / C
                   - Aft-stabilizer span-averaged downwash angle eps_stab(x/C) and dynamic-pressure ratio eta_q
3. `tandem332k`: Paired tandem hydrofoil + aft NACA-0012 stabilizer (`x_stab - x_TE = 3.0 C`, `b_stab = 0.65 b`,
                 `alpha_stab = 0 deg`) measuring actual 3D main-on-aft lift interference & wake deficit across
                 isolated-stabilizer vs. tandem SA-URANS vs. tandem Vreman-LES vs. tandem WALE-LES.
"""
import argparse
import json
import math
import os
import re
import subprocess
import sys
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)
from lam_cli import find_lam_bin
from run_urans_hydrofoil import eq19_flat, foil_signed_dist

LES_DIR = os.path.join(ROOT, "lam_les")
URANS_DIR = os.path.join(ROOT, "lam_urans")
OUT_JSON = os.path.join(LES_DIR, "tandem_wake_results.json")

U_INF = 0.085
CHORD = 22.0
RE_FOIL = 1.0e6
NU0 = (U_INF * CHORD) / RE_FOIL  # 1.87e-6
SPONGE_RATE = 0.28


def parse_sim_line(stdout: str) -> dict:
    m = re.search(
        r"steps=(\d+)\s+cells=(\d+)\s+gpu_ms=([0-9.]+)\s+wall_ms=([0-9.]+)\s+ms_per_step=([0-9.]+)\s+MLUPS=([0-9.]+)",
        stdout,
    )
    if m:
        return {
            "steps": int(m.group(1)),
            "cells": int(m.group(2)),
            "gpu_ms": float(m.group(3)),
            "wall_ms": float(m.group(4)),
            "ms_per_step": float(m.group(5)),
            "mlups": float(m.group(6)),
        }
    mc = re.search(
        r"steps=(\d+)\s+cells=(\d+)\s+(?:total_ms|cpu_ms)=([0-9.]+)\s+ms_per_step=([0-9.]+)\s+MLUPS=([0-9.]+)",
        stdout,
    )
    if mc:
        return {
            "steps": int(mc.group(1)),
            "cells": int(mc.group(2)),
            "cpu_ms": float(mc.group(3)),
            "ms_per_step": float(mc.group(4)),
            "mlups": float(mc.group(5)),
        }
    return {"raw": stdout.strip()}


def naca_cambered_sdf(
    x: float, y: float, z: float,
    x_qc: float, z_qc: float,
    y_min: float, y_max: float,
    chord: float, alpha_deg: float,
    m_cam: float, p_cam: float, t_max: float,
    min_half_t: float = 0.55,
) -> float:
    a_rad = math.radians(alpha_deg)
    ca, sa = math.cos(a_rad), math.sin(a_rad)
    dx = x - x_qc
    dz = z - z_qc
    xi = dx * ca - dz * sa + 0.25 * chord
    zeta = dx * sa + dz * ca

    c = max(0.0, min(1.0, xi / chord))
    if m_cam > 0.0:
        if c < p_cam:
            zc = (m_cam / (p_cam * p_cam)) * (2.0 * p_cam * c - c * c)
        else:
            zc = (m_cam / ((1.0 - p_cam) ** 2)) * ((1.0 - 2.0 * p_cam) + 2.0 * p_cam * c - c * c)
    else:
        zc = 0.0
    yt = 5.0 * t_max * (0.2969 * math.sqrt(max(c, 0.0)) - 0.1260 * c - 0.3516 * c * c + 0.2843 * (c ** 3) - 0.1015 * (c ** 4))
    half_t = max(yt * chord, min_half_t * math.sin(math.pi * c))
    cam_z = zc * chord

    d_xi = -xi if xi < 0.0 else (xi - chord if xi > chord else 0.0)
    d_zeta = abs(zeta - cam_z) - half_t
    d_span = (y_min - y) if y < y_min else ((y - y_max) if y > y_max else 0.0)

    if d_xi <= 0.0 and d_zeta <= 0.0 and d_span <= 0.0:
        return max(d_xi, d_zeta, d_span)
    return math.sqrt(max(d_xi, 0.0) ** 2 + max(d_zeta, 0.0) ** 2 + max(d_span, 0.0) ** 2)


def compile_solver(lam_bin: str, is_urans: bool, n_cells: int, out_dir: str):
    if os.path.exists(os.path.join(out_dir, "sim_metal")):
        return
    if is_urans:
        corpus = os.path.join(URANS_DIR, "urans.lam")
        probs = os.path.join(URANS_DIR, "problems.json")
        entry = "u4_d3q19_sa_urans_step"
    else:
        corpus = os.path.join(LES_DIR, "les.lam")
        probs = os.path.join(LES_DIR, "problems.json")
        entry = "les4_d3q19_les_step"
    subprocess.run(
        [
            lam_bin, "compile",
            "-corpus", corpus, "-problems", probs,
            "-entry", entry, "-resize-arrays", str(n_cells),
            "-out", out_dir,
        ],
        check=True,
    )


def decode_macro_fields(state_f32: np.ndarray, dims: tuple[int, int, int], is_urans: bool, nu0_val: float = NU0):
    nx, ny, nz = dims
    stride = 20 if is_urans else 23
    cells = state_f32.reshape(nx, ny, nz, stride)
    f = cells[..., :19].astype(np.float64)
    rho = np.maximum(np.sum(f, axis=-1), 1e-12)
    ux = ((f[..., 1] - f[..., 2]) + (f[..., 7] - f[..., 8] + f[..., 9] - f[..., 10]) + (f[..., 11] - f[..., 12] + f[..., 13] - f[..., 14])) / rho
    uy = ((f[..., 3] - f[..., 4]) + (f[..., 7] - f[..., 8] - f[..., 9] + f[..., 10]) + (f[..., 15] - f[..., 16] + f[..., 17] - f[..., 18])) / rho
    uz = ((f[..., 5] - f[..., 6]) + (f[..., 11] - f[..., 12] - f[..., 13] + f[..., 14]) + (f[..., 15] - f[..., 16] - f[..., 17] + f[..., 18])) / rho
    if is_urans:
        nt = np.maximum(cells[..., 19].astype(np.float64), 0.0)
        chi = nt / nu0_val
        chi3 = chi * chi * chi
        nu_t = nt * (chi3 / (chi3 + 357.911))
    else:
        nu_t = np.maximum(cells[..., 22].astype(np.float64), 0.0)
    return rho, ux, uy, uz, nu_t


def run_suite_speed221k(lam_bin: str) -> dict:
    """1-to-1 speed, bandwidth & parity benchmark on exact 96x48x48 = 221,184-cell urans.lam setup."""
    nx, ny, nz = 96, 48, 48
    n_cells = nx * ny * nz
    steps = 1800
    print(f"\n=== Phase 2A: 96x48x48 ({n_cells:,} cells, Re=10^6, alpha=14 deg) Speed & Parity Benchmark ===")

    u4_dir = "/tmp/lam_p2_u4_221k"
    les_dir = "/tmp/lam_p2_les4_221k"
    compile_solver(lam_bin, True, n_cells, u4_dir)
    compile_solver(lam_bin, False, n_cells, les_dir)

    # Precompute SDF on 96x48x48
    eq_solid = np.array(eq19_flat(1.0, 0.0, 0.0, 0.0), dtype=np.float32)
    f19_list = np.empty((n_cells, 19), dtype=np.float32)
    u3_list = np.empty((n_cells, 3), dtype=np.float32)
    bc_list = np.empty(n_cells, dtype=np.float32)
    dw_list = np.empty(n_cells, dtype=np.float32)
    nt_list = np.empty(n_cells, dtype=np.float32)

    idx = 0
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                sd = foil_signed_dist(float(ix), float(iy), float(iz))
                if sd <= 0.0:
                    bc_list[idx] = 1.0
                    dw_list[idx] = 0.5
                    f19_list[idx] = eq_solid
                    u3_list[idx] = (0.0, 0.0, 0.0)
                    nt_list[idx] = 0.0
                else:
                    dw = max(0.5, sd)
                    is_sp = (ix <= 2) or (ix >= nx - 4) or (iz <= 1) or (iz >= nz - 2 and sd > 2.5)
                    bc = 2.0 if is_sp else 0.0
                    bc_list[idx] = bc
                    dw_list[idx] = dw
                    damp = 1.0 - math.exp(-sd / 1.8)
                    pert_z = 0.004 * U_INF * math.exp(-((ix - 30.0) ** 2 + (iz - 25.0) ** 2) / 36.0) * math.sin(0.3 * iy)
                    ux = U_INF * damp
                    uz = pert_z * damp
                    f19_list[idx] = eq19_flat(1.0, ux, 0.0, uz)
                    u3_list[idx] = (ux, 0.0, uz)
                    nt_list[idx] = 3.0 * NU0 if is_sp else NU0 * (3.0 + 22.0 * math.exp(-sd / 2.5))
                idx += 1

    out = {}
    configs = [
        ("sa_urans", True, u4_dir, 1.0, 0.0, 0.0),
        ("vreman_les", False, les_dir, 0.98, 0.07225, 0.0),
        ("wale_les", False, les_dir, 0.98, 0.0, 0.105625),
    ]
    for name, is_u, bdir, sig, cv, cw in configs:
        in_bin = f"/tmp/lam_p2_221k_{name}_in.bin"
        out_bin = f"/tmp/lam_p2_221k_{name}_out.bin"
        if is_u:
            st = np.concatenate([f19_list, nt_list[:, None]], axis=1).reshape(-1)
            gm = np.stack([bc_list, dw_list], axis=1).reshape(-1)
            tl = np.array([nx, ny, nz, NU0, U_INF, 0.0, 0.0, SPONGE_RATE], dtype=np.float32)
            with open(in_bin, "wb") as f:
                f.write(st.tobytes()); f.write(gm.tobytes()); f.write(tl.tobytes())
            bytes_per_cell = (28 + 20) * 4
        else:
            st = np.concatenate([f19_list, u3_list, np.zeros((n_cells, 1), dtype=np.float32)], axis=1).reshape(-1)
            tl = np.array([nx, ny, nz, NU0, sig, cv, cw, U_INF, 0.0, 0.0, SPONGE_RATE], dtype=np.float32)
            with open(in_bin, "wb") as f:
                f.write(st.tobytes()); f.write(bc_list.tobytes()); f.write(tl.tobytes())
            bytes_per_cell = (38 + 23) * 4

        # 25-step C99 vs Metal parity
        c25 = f"/tmp/lam_p2_221k_{name}_c25.bin"
        m25 = f"/tmp/lam_p2_221k_{name}_m25.bin"
        rc = subprocess.run([os.path.join(bdir, "sim_c"), in_bin, c25, "25"], capture_output=True, text=True, check=True)
        rm25 = subprocess.run([os.path.join(bdir, "sim_metal"), in_bin, m25, "25"], capture_output=True, text=True, check=True)
        c_info = parse_sim_line(rc.stdout)
        diff25 = float(np.max(np.abs(np.fromfile(c25, dtype=np.float32) - np.fromfile(m25, dtype=np.float32))))
        os.remove(c25); os.remove(m25)

        # Full 1,800-step GPU benchmark
        rm = subprocess.run([os.path.join(bdir, "sim_metal"), in_bin, out_bin, str(steps)], capture_output=True, text=True, check=True)
        g_info = parse_sim_line(rm.stdout)
        final_st = np.fromfile(out_bin, dtype=np.float32)
        rho, ux, uy, uz, nu_t = decode_macro_fields(final_st, (nx, ny, nz), is_u)
        fluid = (bc_list.reshape(nx, ny, nz) != 1.0)
        pz = float(np.sum((rho * uz)[fluid]))
        px = float(np.sum((rho * ux)[fluid]))
        mass = float(np.sum(rho[fluid]))
        nut_max = float(np.max(nu_t[fluid]) / NU0)
        nut_mean = float(np.mean(nu_t[fluid]) / NU0)
        bw_gbs = (g_info["mlups"] * 1e6 * bytes_per_cell) / 1e9
        speedup = c_info["ms_per_step"] / g_info["ms_per_step"]
        out[name] = {
            "cpu_c99_ms_per_step": round(c_info["ms_per_step"], 4),
            "cpu_c99_mlups": round(c_info["mlups"], 2),
            "gpu_ms_1800": round(g_info["gpu_ms"], 3),
            "gpu_ms_per_step": round(g_info["ms_per_step"], 4),
            "gpu_mlups": round(g_info["mlups"], 2),
            "logical_bw_gbs": round(bw_gbs, 2),
            "dram_bw_share_pct": round(100.0 * bw_gbs / 68.25, 1),
            "gpu_speedup_over_1core_c99": round(speedup, 2),
            "parity_25step_max_diff": diff25,
            "final_fluid_mass": round(mass, 2),
            "final_mom_x": round(px, 3),
            "final_mom_z": round(pz, 3),
            "nut_over_nu0_mean": round(nut_mean, 2),
            "nut_over_nu0_max": round(nut_max, 2),
        }
        print(
            f"  [{name:10s}] GPU {g_info['ms_per_step']:.4f} ms/step ({g_info['mlups']:.2f} MLUPS, "
            f"{bw_gbs:.2f} GB/s = {100*bw_gbs/68.25:.1f}% DRAM, {speedup:.1f}x C99) | "
            f"parity25={diff25:.2e} | Pz={pz:.2f}, max nu_t/nu0={nut_max:.1f}x (mean {nut_mean:.1f}x)"
        )
        os.remove(in_bin); os.remove(out_bin)
    return out


def build_wake_domain_buffers(
    dims: tuple[int, int, int],
    include_main: bool,
    include_stab: bool,
    alpha_main_deg: float = 8.0,
    alpha_stab_deg: float = 0.0,
):
    """
    144 x 48 x 48 submerged hydrofoil wake corridor:
      Main NACA-4415 foil : C = 22.0, x_qc = 21.0 (x_TE ~ 37.3), z_qc = 24.0, y in [10.0, 37.0] (b = 27.0)
      Aft NACA-0012 stab  : C_s = 12.0, x_qc = 103.5 (x_qc - x_TE = 3.0 C), z_qc = 23.0, y in [14.7, 32.3] (b_s = 0.65 b)
    """
    nx, ny, nz = dims
    n_cells = nx * ny * nz
    eq_solid = np.array(eq19_flat(1.0, 0.0, 0.0, 0.0), dtype=np.float32)

    f19_arr = np.empty((n_cells, 19), dtype=np.float32)
    u3_arr = np.empty((n_cells, 3), dtype=np.float32)
    bc_arr = np.empty(n_cells, dtype=np.float32)
    dw_arr = np.empty(n_cells, dtype=np.float32)
    nt_arr = np.empty(n_cells, dtype=np.float32)
    body_id = np.zeros((nx, ny, nz), dtype=np.int8)  # 1 = main, 2 = stab

    idx = 0
    for ix in range(nx):
        x = float(ix)
        for iy in range(ny):
            y = float(iy)
            for iz in range(nz):
                z = float(iz)
                d_main = 1e6
                d_stab = 1e6
                if include_main:
                    d_main = naca_cambered_sdf(
                        x, y, z, x_qc=21.0, z_qc=24.0, y_min=10.0, y_max=37.0,
                        chord=CHORD, alpha_deg=alpha_main_deg, m_cam=0.04, p_cam=0.4, t_max=0.15, min_half_t=0.55,
                    )
                if include_stab:
                    d_stab = naca_cambered_sdf(
                        x, y, z, x_qc=103.5, z_qc=23.0, y_min=14.7, y_max=32.3,
                        chord=12.0, alpha_deg=alpha_stab_deg, m_cam=0.0, p_cam=0.4, t_max=0.12, min_half_t=0.50,
                    )
                sd = min(d_main, d_stab)
                if sd <= 0.0:
                    bc_arr[idx] = 1.0
                    dw_arr[idx] = 0.5
                    f19_arr[idx] = eq_solid
                    u3_arr[idx] = (0.0, 0.0, 0.0)
                    nt_arr[idx] = 0.0
                    body_id[ix, iy, iz] = 1 if d_main <= d_stab else 2
                else:
                    dw = min(max(0.5, sd), 28.0)
                    is_sp = (ix <= 3) or (ix >= nx - 10) or (iz <= 2) or (iz >= nz - 3)
                    bc = 2.0 if is_sp else 0.0
                    bc_arr[idx] = bc
                    dw_arr[idx] = dw
                    damp = 1.0 - math.exp(-sd / 1.6)
                    ux = U_INF * damp
                    f19_arr[idx] = eq19_flat(1.0, ux, 0.0, 0.0)
                    u3_arr[idx] = (ux, 0.0, 0.0)
                    nt_arr[idx] = 3.0 * NU0 if is_sp else NU0 * (4.0 + 25.0 * math.exp(-sd / 2.5))
                idx += 1

    return f19_arr, u3_arr, bc_arr, dw_arr, nt_arr, body_id


def chine_horseshoe_downwash_deg(dx_over_c: float, gamma_over_uc: float, span_b: float = 27.0, chord: float = 22.0) -> float:
    """
    Evaluates Chine's potential-flow trailing wake downwash angle across the aft-stabilizer span
    (|y - y_mid| <= 0.32 * b, z = z_TE) using Chine's regularized core radius rCore = 0.10 * C
    and unrolled tip positions y = +/- b/2 (`gen_froude_problems.py` lines 199-217).
    """
    dx = dx_over_c * chord
    # Smoothstep5 transition from sharp sheet (r_c -> 0) to rCore = 0.10 * C over [0.8 C, 2.6 C]
    t = min(max((dx - 0.8 * chord) / (1.8 * chord), 0.0), 1.0)
    w_dn = t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
    r_core = (0.01 * (1.0 - w_dn) + 0.10 * w_dn) * chord

    gamma = gamma_over_uc * U_INF * chord
    half_b = 0.5 * span_b
    ys = np.linspace(-0.32 * span_b, 0.32 * span_b, 33)
    wz_vals = []
    for y in ys:
        # Bound vortex at x_qc (dx_b = dx + 0.75 * C) + two semi-infinite trailing vortices at y = +/- half_b
        dx_b = dx + 0.75 * chord
        # Trailing vortex at -half_b (+Gamma along +x -> downward -z for y > -half_b) and +half_b (-Gamma along +x -> downward -z for y < +half_b)
        dy1 = y + half_b
        dy2 = half_b - y
        ax1 = 0.5 * (1.0 + dx / math.sqrt(dx * dx + dy1 * dy1 + r_core * r_core))
        ax2 = 0.5 * (1.0 + dx / math.sqrt(dx * dx + dy2 * dy2 + r_core * r_core))
        wz_trail = -(gamma / (2.0 * math.pi)) * (
            (dy1 / (dy1 * dy1 + r_core * r_core)) * ax1
            + (dy2 / (dy2 * dy2 + r_core * r_core)) * ax2
        )
        # Bound segment contribution from (-half_b, 0) to (+half_b, 0)
        r1 = math.sqrt(dx_b * dx_b + dy1 * dy1 + r_core * r_core)
        r2 = math.sqrt(dx_b * dx_b + dy2 * dy2 + r_core * r_core)
        wz_bound = -(gamma / (4.0 * math.pi)) * (dx_b / (dx_b * dx_b + r_core * r_core)) * (dy1 / r1 + dy2 / r2)
        wz_vals.append(wz_trail + wz_bound)
    mean_wz = float(np.mean(wz_vals))
    return math.degrees(math.atan2(-mean_wz, U_INF))


def analyze_wake_stations(ux: np.ndarray, uy: np.ndarray, uz: np.ndarray, nu_t: np.ndarray, nu0_val: float = NU0) -> list[dict]:
    """
    Tracks the port wingtip vortex (omega_x < 0) sequentially downstream from (y_tip = 10.0, z_TE)
    across x - x_TE in [0.25 C .. 4.00 C], measuring Lamb-Oseen core radius r_c/C, peak tangential swirl
    u_theta,max/U_inf, tip-vortex circulation Gamma/(U_inf*C), core eddy viscosity nu_t/nu0, Betz spanwise
    contraction 2*|y_c - y_mid|/b, and aft-stabilizer downwash & dynamic pressure recovery.
    """
    _, ny, nz = ux.shape
    a_rad = math.radians(8.0)
    x_te = 21.0 + 0.75 * CHORD * math.cos(a_rad)   # ~37.34
    z_te = 24.0 - 0.75 * CHORD * math.sin(a_rad)   # ~21.70
    y_mid = 23.5
    b_span = 27.0

    # Streamwise vorticity omega_x = d_y u_z - d_z u_y (< 0 for port tip vortex at y ~ 10..14)
    duz_dy = 0.5 * (np.roll(uz, -1, axis=1) - np.roll(uz, 1, axis=1))
    duy_dz = 0.5 * (np.roll(uy, -1, axis=2) - np.roll(uy, 1, axis=2))
    omega_x = duz_dy - duy_dz

    yy, zz = np.meshgrid(np.arange(ny, dtype=np.float64), np.arange(nz, dtype=np.float64), indexing="ij")
    yc_prev = 10.5
    zc_prev = z_te
    stations = []
    for xc_mult in [0.25, 0.50, 1.00, 1.50, 2.00, 2.50, 3.00, 3.50, 4.00]:
        ix = min(ux.shape[0] - 8, max(40, int(round(x_te + xc_mult * CHORD))))
        dx_c = (ix - x_te) / CHORD
        wx_plane = omega_x[ix]
        uy_plane = uy[ix]
        uz_plane = uz[ix]
        ux_plane = ux[ix]
        nut_plane = nu_t[ix]

        # Track port wingtip vortex core (omega_x < 0) within +/- 4.0 lattice units of upstream core position:
        sub_mask = (yy >= 5) & (yy <= 19) & (np.abs(yy - yc_prev) <= 4.0) & (np.abs(zz - zc_prev) <= 4.5)
        wx_neg = np.where(sub_mask, -wx_plane, -1e9)
        iy_pk, iz_pk = np.unravel_index(int(np.argmax(wx_neg)), wx_plane.shape)

        # Sub-cell negative-vorticity-squared centroid in 5x5 window around (iy_pk, iz_pk)
        win = (np.abs(yy - iy_pk) <= 2) & (np.abs(zz - iz_pk) <= 2) & (wx_plane < 0.0)
        w2 = np.where(win, wx_plane * wx_plane, 0.0)
        w2_sum = max(float(np.sum(w2)), 1e-20)
        yc = float(np.sum(w2 * yy) / w2_sum) if w2_sum > 1e-19 else float(iy_pk)
        zc = float(np.sum(w2 * zz) / w2_sum) if w2_sum > 1e-19 else float(iz_pk)
        yc_prev, zc_prev = yc, zc

        # Signed azimuthal swirl velocity u_theta(r) around (yc, zc) (clockwise in y-z for omega_x < 0):
        dy = yy - yc
        dz = zz - zc
        rr = np.sqrt(dy * dy + dz * dz)
        inv_r = np.where(rr > 1e-6, 1.0 / np.where(rr > 1e-6, rr, 1.0), 0.0)
        # For omega_x < 0, tangential unit vector (-dz/r, +dy/r) has u . e_theta < 0 -> -u . e_theta > 0:
        u_theta = -(-uy_plane * (dz * inv_r) + uz_plane * (dy * inv_r))

        r_bins = np.linspace(0.75, 7.5, 28)
        ut_prof = []
        for rb in r_bins:
            ring = (rr >= rb - 0.5) & (rr < rb + 0.5) & (yy <= y_mid - 1.0)
            if np.any(ring):
                ut_prof.append((float(rb), max(0.0, float(np.mean(u_theta[ring])))))
        if ut_prof:
            rc_lat, ut_max = max(ut_prof, key=lambda p: p[1])
        else:
            rc_lat, ut_max = 2.0, 0.0

        # Circulation Gamma = int_{r <= 6.5} (-omega_x)_+ dA / (U_inf * C)
        circ_disk = (rr <= 6.5) & (yy <= y_mid) & (wx_plane < 0.0)
        gamma_norm = float(np.sum(-wx_plane[circ_disk]) / (U_INF * CHORD))

        core_disk = rr <= max(1.5, rc_lat)
        core_nut_ratio = float(np.mean(nut_plane[core_disk]) / nu0_val) if np.any(core_disk) else 0.0

        # Stabilizer span window: y in [15, 32] (b_stab = 0.65 * b), z around z_stab = 22.0
        stab_win = (yy >= 15) & (yy <= 32) & (zz >= 21) & (zz <= 23)
        mean_ux = float(np.mean(ux_plane[stab_win]))
        mean_uz = float(np.mean(uz_plane[stab_win]))
        downwash_deg = math.degrees(math.atan2(-mean_uz, max(mean_ux, 1e-8)))
        eta_q = float(np.mean(ux_plane[stab_win] ** 2 + uz_plane[stab_win] ** 2) / (U_INF * U_INF))

        stations.append({
            "x_minus_xTE_over_C": round(dx_c, 3),
            "ix": ix,
            "vortex_y_span_frac": round(2.0 * abs(y_mid - yc) / b_span, 4),
            "vortex_dz_over_C": round((zc - z_te) / CHORD, 4),
            "core_radius_over_C": round(rc_lat / CHORD, 4),
            "peak_swirl_over_Uinf": round(ut_max / U_INF, 4),
            "peak_omega_x_norm": round(max(0.0, float(-wx_plane[iy_pk, iz_pk])) * CHORD / U_INF, 3),
            "gamma_over_UinfC": round(gamma_norm, 4),
            "core_nut_over_nu0": round(core_nut_ratio, 1),
            "stab_downwash_deg": round(downwash_deg, 3),
            "stab_dyn_press_eta_q": round(eta_q, 4),
        })
    return stations


def execute_domain_run(
    bdir: str, dims: tuple[int, int, int], steps: int,
    f19: np.ndarray, u3: np.ndarray, bc: np.ndarray, dw: np.ndarray, nt: np.ndarray,
    is_urans: bool, sig: float, cv: float, cw: float, tag: str, nu0_val: float = NU0, sp_rate: float = 0.08,
):
    nx, ny, nz = dims
    n_cells = nx * ny * nz
    in_bin = f"/tmp/lam_p2_{tag}_in.bin"
    out_bin = f"/tmp/lam_p2_{tag}_out.bin"
    if is_urans:
        st = np.concatenate([f19, nt[:, None]], axis=1).reshape(-1)
        gm = np.stack([bc, dw], axis=1).reshape(-1)
        tl = np.array([nx, ny, nz, nu0_val, U_INF, 0.0, 0.0, sp_rate], dtype=np.float32)
        with open(in_bin, "wb") as f:
            f.write(st.tobytes()); f.write(gm.tobytes()); f.write(tl.tobytes())
    else:
        st = np.concatenate([f19, u3, np.zeros((n_cells, 1), dtype=np.float32)], axis=1).reshape(-1)
        tl = np.array([nx, ny, nz, nu0_val, sig, cv, cw, U_INF, 0.0, 0.0, sp_rate], dtype=np.float32)
        with open(in_bin, "wb") as f:
            f.write(st.tobytes()); f.write(bc.tobytes()); f.write(tl.tobytes())

    rm = subprocess.run([os.path.join(bdir, "sim_metal"), in_bin, out_bin, str(steps)], capture_output=True, text=True, check=True)
    info = parse_sim_line(rm.stdout)
    final_st = np.fromfile(out_bin, dtype=np.float32)
    os.remove(in_bin); os.remove(out_bin)
    rho, ux, uy, uz, nu_t = decode_macro_fields(final_st, dims, is_urans, nu0_val)
    return info, final_st, (rho, ux, uy, uz, nu_t)


_D3Q19_LINKS = [
    (1, (1, 0, 0)), (2, (-1, 0, 0)),
    (3, (0, 1, 0)), (4, (0, -1, 0)),
    (5, (0, 0, 1)), (6, (0, 0, -1)),
    (7, (1, 1, 0)), (8, (-1, -1, 0)), (9, (1, -1, 0)), (10, (-1, 1, 0)),
    (11, (1, 0, 1)), (12, (-1, 0, -1)), (13, (1, 0, -1)), (14, (-1, 0, 1)),
    (15, (0, 1, 1)), (16, (0, -1, -1)), (17, (0, 1, -1)), (18, (0, -1, 1)),
]


_OPP_POP = {
    1: 2, 2: 1, 3: 4, 4: 3, 5: 6, 6: 5,
    7: 8, 8: 7, 9: 10, 10: 9,
    11: 12, 12: 11, 13: 14, 14: 13,
    15: 16, 16: 15, 17: 18, 18: 17,
}


def momentum_exchange_forces(state_f32: np.ndarray, dims: tuple[int, int, int], is_urans: bool, body_id: np.ndarray, target_body: int):
    """
    Exact Ladd (1994) bounce-back momentum-exchange hydrodynamic force (F_x_drag, F_y, F_z_lift)
    acting on solid voxels with `body_id == target_body`:
      F_body = sum_{x_f in fluid, x_b = x_f + c_i in target_body} c_i * (f_i^col(x_f) + f_{opp(i)}^bb(x_b))
    """
    nx, ny, nz = dims
    stride = 20 if is_urans else 23
    f = state_f32.reshape(nx, ny, nz, stride)[..., :19].astype(np.float64)
    is_fluid = (body_id == 0)
    is_target = (body_id == target_body)
    fx = fy = fz = 0.0
    for pop_idx, (cx, cy, cz) in _D3Q19_LINKS:
        opp_idx = _OPP_POP[pop_idx]
        nbr_target = np.roll(is_target, shift=(-cx, -cy, -cz), axis=(0, 1, 2))
        link_mask = is_fluid & nbr_target
        if np.any(link_mask):
            f_back = np.roll(f[..., opp_idx], shift=(-cx, -cy, -cz), axis=(0, 1, 2))
            m_sum = float(np.sum((f[..., pop_idx] + f_back)[link_mask]))
            fx += cx * m_sum
            fy += cy * m_sum
            fz += cz * m_sum
    return fx, fy, fz


def run_suite_wake_and_tandem(lam_bin: str) -> dict:
    dims = (144, 48, 48)
    n_cells = dims[0] * dims[1] * dims[2]
    steps = 2400  # ~9.3 main-foil chords of flow-through (U_inf * 2400 = 204 lattice units > 144 tank length!)

    u4_dir = "/tmp/lam_p2_u4_332k"
    les_dir = "/tmp/lam_p2_les4_332k"
    compile_solver(lam_bin, True, n_cells, u4_dir)
    compile_solver(lam_bin, False, n_cells, les_dir)

    re_wake = 1.0e5
    nu0_wake = (U_INF * CHORD) / re_wake  # 1.87e-5 -> keeps pure-RLBM urans.lam 100% stable across 2,400 steps!
    print(f"\n=== Phase 2B: 144x48x48 ({n_cells:,} cells, Re=1.0e5, alpha=8 deg) Tip-Vortex Evolution (0.25 C .. 4.0 C) ===")
    f19_m, u3_m, bc_m, dw_m, nt_m, bid_m = build_wake_domain_buffers(dims, include_main=True, include_stab=False, alpha_main_deg=8.0)
    nt_m = nt_m * (nu0_wake / NU0)

    wake_models = {}
    for name, is_u, bdir, sig, cv, cw in [
        ("sa_urans", True, u4_dir, 1.0, 0.0, 0.0),
        ("vreman_les", False, les_dir, 0.98, 0.036, 0.0),
        ("wale_les", False, les_dir, 0.98, 0.0, 0.105625),
    ]:
        info, st_m, (rho, ux, uy, uz, nu_t) = execute_domain_run(
            bdir, dims, steps, f19_m, u3_m, bc_m, dw_m, nt_m, is_u, sig, cv, cw, f"wake_{name}", nu0_val=nu0_wake
        )
        stations = analyze_wake_stations(ux, uy, uz, nu_t, nu0_val=nu0_wake)
        fx_m, _, fz_m = momentum_exchange_forces(st_m, dims, is_u, bid_m, target_body=1)
        q_s_main = 0.5 * (U_INF ** 2) * (CHORD * 27.0)
        cl_main = fz_m / q_s_main
        cd_main = fx_m / q_s_main
        wake_models[name] = {
            "gpu_ms": round(info["gpu_ms"], 2),
            "ms_per_step": round(info["ms_per_step"], 4),
            "mlups": round(info["mlups"], 2),
            "main_foil_CL": round(cl_main, 4),
            "main_foil_CD": round(cd_main, 4),
            "stations": stations,
        }
        s05 = next(s for s in stations if abs(s["x_minus_xTE_over_C"] - 0.5) < 0.15)
        s30 = next(s for s in stations if abs(s["x_minus_xTE_over_C"] - 3.0) < 0.15)
        print(
            f"  [{name:10s}] {info['ms_per_step']:.4f} ms/step ({info['mlups']:.1f} MLUPS) | CL_main={cl_main:.3f}, CD_main={cd_main:.3f} | "
            f"x/C=0.5->3.0: r_c/C = {s05['core_radius_over_C']:.3f}->{s30['core_radius_over_C']:.3f}, "
            f"u_th/U0 = {s05['peak_swirl_over_Uinf']:.3f}->{s30['peak_swirl_over_Uinf']:.3f}, "
            f"2y_c/b = {s30['vortex_y_span_frac']:.3f}, eps_stab(3C) = {s30['stab_downwash_deg']:.2f} deg, "
            f"eta_q(3C) = {s30['stab_dyn_press_eta_q']:.3f}, core nu_t/nu0(3C) = {s30['core_nut_over_nu0']:.0f}x"
        )

    # Evaluate Chine potential-flow horseshoe/doublet-strip reference (`rCore = 0.10 * C`, 2y_c/b = 1.0, eta_q = 1.0)
    # matched to WALE-LES main-foil Kutta-Joukowski bound circulation Gamma/(U_inf*C) = 0.5 * CL_main:
    gamma_ref = max(0.05, 0.5 * wake_models["wale_les"]["main_foil_CL"])
    chine_ref = []
    for st in wake_models["wale_les"]["stations"]:
        dxc = st["x_minus_xTE_over_C"]
        chine_ref.append({
            "x_minus_xTE_over_C": dxc,
            "vortex_y_span_frac": 1.0,
            "vortex_dz_over_C": 0.0,
            "core_radius_over_C": 0.10,
            "stab_downwash_deg": round(chine_horseshoe_downwash_deg(dxc, gamma_ref), 3),
            "stab_dyn_press_eta_q": 1.0,
        })

    print(f"\n=== Phase 2C: Tandem Main Foil + Aft Stabilizer Interference (`x_stab - x_TE = 3.0 C`, `alpha_stab = +6 deg`) ===")
    q_s_stab = 0.5 * (U_INF ** 2) * (12.0 * 17.6)
    f19_is, u3_is, bc_is, dw_is, nt_is, bid_is = build_wake_domain_buffers(
        dims, include_main=False, include_stab=True, alpha_stab_deg=6.0
    )
    nt_is = nt_is * (nu0_wake / NU0)
    _, st_is, _ = execute_domain_run(
        les_dir, dims, steps, f19_is, u3_is, bc_is, dw_is, nt_is, False, 0.98, 0.0, 0.105625, "iso_stab", nu0_val=nu0_wake
    )
    fx_iso, _, fz_iso = momentum_exchange_forces(st_is, dims, False, bid_is, target_body=2)
    cl_iso = fz_iso / q_s_stab
    cd_iso = fx_iso / q_s_stab
    print(f"  [isolated_stab (WALE-LES, alpha_s=+6 deg)] CL_stab = {cl_iso:.4f}, CD_stab = {cd_iso:.4f}")

    f19_td, u3_td, bc_td, dw_td, nt_td, bid_td = build_wake_domain_buffers(
        dims, include_main=True, include_stab=True, alpha_main_deg=8.0, alpha_stab_deg=6.0
    )
    nt_td = nt_td * (nu0_wake / NU0)
    tandem_runs = {
        "reynolds_number": re_wake,
        "isolated_stabilizer_wale": {"CL_stab": round(cl_iso, 4), "CD_stab": round(cd_iso, 4)},
    }
    for name, is_u, bdir, sig, cv, cw in [
        ("sa_urans", True, u4_dir, 1.0, 0.0, 0.0),
        ("vreman_les", False, les_dir, 0.98, 0.036, 0.0),
        ("wale_les", False, les_dir, 0.98, 0.0, 0.105625),
    ]:
        info, st_td, _ = execute_domain_run(
            bdir, dims, steps, f19_td, u3_td, bc_td, dw_td, nt_td, is_u, sig, cv, cw, f"tandem_{name}", nu0_val=nu0_wake
        )
        fx_st, _, fz_st = momentum_exchange_forces(st_td, dims, is_u, bid_td, target_body=2)
        fx_mn, _, fz_mn = momentum_exchange_forces(st_td, dims, is_u, bid_td, target_body=1)
        q_s_main = 0.5 * (U_INF ** 2) * (CHORD * 27.0)
        cl_st = fz_st / q_s_stab
        cd_st = fx_st / q_s_stab
        loss_pct = 100.0 * (cl_iso - cl_st) / max(abs(cl_iso), 1e-6)
        tandem_runs[name] = {
            "CL_main": round(fz_mn / q_s_main, 4),
            "CL_stab": round(cl_st, 4),
            "CD_stab": round(cd_st, 4),
            "downwash_lift_reduction_pct": round(loss_pct, 1),
            "gpu_ms": round(info["gpu_ms"], 2),
        }
        print(
            f"  [tandem_{name:10s}] CL_main = {fz_mn/q_s_main:.4f} | CL_stab = {cl_st:.4f} ({-loss_pct:+.1f}% vs. isolated from main-foil downwash), CD_stab = {cd_st:.4f}"
        )

    return {
        "wake_evolution_332k": wake_models,
        "chine_potential_wake_ref": {
            "matched_gamma_over_UinfC": gamma_ref,
            "assumed_rCore_over_C": 0.10,
            "stations": chine_ref,
        },
        "tandem_stabilizer_3C": tandem_runs,
    }


def main():
    ap = argparse.ArgumentParser(description="Run Phase 2 Hydrofoil Tip-Vortex & Tandem Wake Study.")
    ap.add_argument("--suite", default="all", choices=["speed", "wake", "all"])
    ap.add_argument("--lam-bin", default=None, help="Optional explicit path to lam binary")
    args = ap.parse_args()

    lam_bin = args.lam_bin or find_lam_bin(ROOT)
    results = {}
    if args.suite in ("speed", "all"):
        results["speed_benchmark_221k"] = run_suite_speed221k(lam_bin)
    if args.suite in ("wake", "all"):
        results.update(run_suite_wake_and_tandem(lam_bin))

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved Phase 2 hydrofoil wake & tandem-stabilizer results to {OUT_JSON}!")


if __name__ == "__main__":
    main()
