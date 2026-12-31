#!/usr/bin/env python3
"""
Phase 2 Hydrofoil Tip-Vortex & Tandem Aft-Stabilizer Wake Benchmark (`lam_les` vs. `lam_urans` vs. `Chine`):

1. `speed221k` : Exact 1-to-1 throughput & memory-bandwidth comparison on the `96 x 48 x 48 = 221,184`-cell
                 Re = 10^6, alpha = 14 deg NACA-4415 hydrofoil + NACA-0012 T-strut grid (`1,800` steps)
                 between `urans.lam` (`@u4_d3q19_sa_urans_step`, 20 floats/cell) and `les.lam`
                 (`@les4_d3q19_les_step`, 23 floats/cell, Vreman & WALE), including 25-step C99/Metal parity.
2. `wake332k`  : Extended `144 x 48 x 48 = 331,776`-cell Re = 10^5 cruising hydrofoil wake (`alpha = 8 deg`,
                 NACA-4415 main foil, `2,000` spin-up steps + `600`-step / `24`-snapshot time-averaging window
                 covering 2.32 main-foil chords, reaching x - x_TE = 4.0 C).
                 Compares SA-URANS vs. Vreman-LES vs. WALE-LES on time-averaged 3D fields against `Chine`'s
                 potential-flow wake model (`rCore = 0.10 * C`, unrolled vortex strip at y = +/- b/2, eta_q = 1.0):
                   - Tip-vortex core radius r_c(x/C) / C (wide [0.75, 13.5]-cell radial bins + 2.0-cell resolution floor)
                   - Peak tangential swirl u_theta,max(x/C) / U_inf and half-span circulation Gamma / (U_inf * C)
                   - Validated port/starboard Betz spanwise vortex roll-up 2*|y_c - y_mid| / b and descent dz_c / C
                   - Multi-station aft-stabilizer downwash eps_stab(x/C) & dynamic-pressure ratio eta_q spread (2.0..3.5 C)
3. `tandem332k`: Paired tandem hydrofoil + aft NACA-0012 stabilizer (`x_stab - x_TE = 3.0 C`, `b_stab = 0.65 b`,
                 `alpha_stab = +6 deg`) measuring time-averaged (mean +/- std over 24 late-window samples) 3D
                 main-on-aft lift interference across isolated-stabilizer vs. SA-URANS vs. Vreman-LES vs. WALE-LES.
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
from lam_cache import user_work_dir
from lam_cli import find_lam_bin
from run_les_taylor_green import compile_cached_target

LES_DIR = os.path.join(ROOT, "lam_les")
OUT_JSON = os.path.join(LES_DIR, "tandem_wake_results.json")

U_INF = 0.085
CHORD = 22.0
RE_FOIL = 1.0e6
NU0 = (U_INF * CHORD) / RE_FOIL  # 1.87e-6
ALPHA_RAD = math.radians(14.0)
FOIL_X_QC = 23.0
FOIL_Z_QC = 23.5
FOIL_Y_MIN = 9.0
FOIL_Y_MAX = 38.0
STRUT_Y_MID = 23.5
STRUT_CHORD = 13.0


def foil_signed_dist(x: float, y: float, z: float) -> float:
    """Analytical SDF (< 0 inside solid) to 3D pitched NACA-4415 hydrofoil + NACA-0012 T-strut."""
    cos_a, sin_a = math.cos(ALPHA_RAD), math.sin(ALPHA_RAD)
    dx, dz = x - FOIL_X_QC, z - FOIL_Z_QC
    xi = dx * cos_a - dz * sin_a + 0.25 * CHORD
    zeta = dx * sin_a + dz * cos_a
    c = max(0.0, min(1.0, xi / CHORD))
    m_cam, p_cam, t_max = 0.04, 0.4, 0.16
    if c < p_cam:
        zc = m_cam / (p_cam * p_cam) * (2.0 * p_cam * c - c * c)
    else:
        zc = m_cam / ((1.0 - p_cam) ** 2) * ((1.0 - 2.0 * p_cam) + 2.0 * p_cam * c - c * c)
    yt = 5.0 * t_max * (0.2969 * math.sqrt(max(c, 0.0)) - 0.1260 * c - 0.3516 * (c ** 2) + 0.2843 * (c ** 3) - 0.1015 * (c ** 4))
    half_t = max(yt * CHORD, 0.55 * math.sin(math.pi * c))
    d_xi = -xi if xi < 0.0 else (xi - CHORD if xi > CHORD else 0.0)
    d_zeta = abs(zeta - zc * CHORD) - half_t
    d_span = (FOIL_Y_MIN - y) if y < FOIL_Y_MIN else ((y - FOIL_Y_MAX) if y > FOIL_Y_MAX else 0.0)
    if d_xi <= 0.0 and d_zeta <= 0.0 and d_span <= 0.0:
        dist_foil = max(d_xi, d_zeta, d_span)
    else:
        dist_foil = math.sqrt(max(d_xi, 0.0) ** 2 + max(d_zeta, 0.0) ** 2 + max(d_span, 0.0) ** 2)
    s_xi = (x - (FOIL_X_QC - 1.5)) + 0.25 * STRUT_CHORD
    sc = max(0.0, min(1.0, s_xi / STRUT_CHORD))
    s_yt = 5.0 * 0.15 * (0.2969 * math.sqrt(max(sc, 0.0)) - 0.1260 * sc - 0.3516 * sc * sc + 0.2843 * (sc ** 3) - 0.1015 * (sc ** 4))
    s_half_w = max(s_yt * STRUT_CHORD, 0.45 * math.sin(math.pi * sc))
    ds_x = -s_xi if s_xi < 0.0 else (s_xi - STRUT_CHORD if s_xi > STRUT_CHORD else 0.0)
    ds_y = abs(y - STRUT_Y_MID) - s_half_w
    ds_z = (FOIL_Z_QC - z) if z < FOIL_Z_QC else 0.0
    if ds_x <= 0.0 and ds_y <= 0.0 and ds_z <= 0.0:
        dist_strut = max(ds_x, ds_y, ds_z)
    else:
        dist_strut = math.sqrt(max(ds_x, 0.0) ** 2 + max(ds_y, 0.0) ** 2 + max(ds_z, 0.0) ** 2)
    return min(dist_foil, dist_strut)


def eq19_flat(rho: float, ux: float, uy: float, uz: float) -> list[float]:
    u2 = ux * ux + uy * uy + uz * uz
    b0 = 1.0 - 1.5 * u2
    f0 = (1.0 / 3.0) * rho * b0
    w_ax, w_ed = (1.0 / 18.0) * rho, (1.0 / 36.0) * rho

    def ep(wr: float, cu: float) -> tuple[float, float]:
        ev, od = wr * (b0 + 4.5 * cu * cu), 3.0 * wr * cu
        return ev + od, ev - od

    fxp, fxm = ep(w_ax, ux)
    fyp, fym = ep(w_ax, uy)
    fzp, fzm = ep(w_ax, uz)
    xy_pp, xy_mm = ep(w_ed, ux + uy)
    xy_pm, xy_mp = ep(w_ed, ux - uy)
    xz_pp, xz_mm = ep(w_ed, ux + uz)
    xz_pm, xz_mp = ep(w_ed, ux - uz)
    yz_pp, yz_mm = ep(w_ed, uy + uz)
    yz_pm, yz_mp = ep(w_ed, uy - uz)
    return [f0, fxp, fxm, fyp, fym, fzp, fzm, xy_pp, xy_mm, xy_pm, xy_mp, xz_pp, xz_mm, xz_pm, xz_mp, yz_pp, yz_mm, yz_pm, yz_mp]

# Sponge relaxation rates:
# - SPEED_SPONGE_RATE matches `lam_urans/urans.lam`'s compact 4-cell outlet buffer on 96x48x48.
# - WAKE_SPONGE_RATE uses a gentler ramp across the wider 10-cell outlet buffer (`ix >= nx - 10`)
#   on the 144x48x48 wake corridor so trailing tip vortices exit without sharp acoustic reflection.
SPEED_SPONGE_RATE = 0.28
WAKE_SPONGE_RATE = 0.08

# Central-difference velocity gradients cannot resolve vortex core radii narrower than ~2 lattice cells:
MIN_RESOLVED_CORE_CELLS = 2.0

# Time-averaging schedule for 144x48x48 wake & tandem runs:
# 2,000 spin-up steps (7.73 C = 1.18 domain lengths) + 24 snapshots x 25 steps = 600 averaging steps
# (steps 2,025..2,600 = 2.32 main-foil chords / 4.25 aft-stabilizer chords).
WAKE_SPINUP_STEPS = 2000
WAKE_AVG_SAMPLES = 24
WAKE_AVG_INTERVAL = 25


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
    yt = 5.0 * t_max * (0.2969 * math.sqrt(max(c, 0.0)) - 0.1260 * c - 0.3516 * (c ** 2) + 0.2843 * (c ** 3) - 0.1015 * (c ** 4))
    half_t = max(yt * chord, min_half_t * math.sin(math.pi * c))
    cam_z = zc * chord

    d_xi = -xi if xi < 0.0 else (xi - chord if xi > chord else 0.0)
    d_zeta = abs(zeta - cam_z) - half_t
    d_span = (y_min - y) if y < y_min else ((y - y_max) if y > y_max else 0.0)

    if d_xi <= 0.0 and d_zeta <= 0.0 and d_span <= 0.0:
        return max(d_xi, d_zeta, d_span)
    return math.sqrt(max(d_xi, 0.0) ** 2 + max(d_zeta, 0.0) ** 2 + max(d_span, 0.0) ** 2)


def compile_solver(lam_bin: str, n_cells: int, prefix: str) -> str:
    corpus = os.path.join(LES_DIR, "les.lay")
    probs = os.path.join(LES_DIR, "problems.json")
    entry = "les4_d3q19_les_step"
    return compile_cached_target(
        lam_bin, corpus, probs, entry, n_cells, prefix, ("sim_metal", "sim_c")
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
    """1-to-1 speed, bandwidth & parity benchmark on exact 96x48x48 = 221,184-cell setup."""
    nx, ny, nz = 96, 48, 48
    n_cells = nx * ny * nz
    steps = 1800
    print(f"\n=== Phase 2A: 96x48x48 ({n_cells:,} cells, Re=10^6, alpha=14 deg) Speed & Parity Benchmark ===")

    les_dir = compile_solver(lam_bin, n_cells, "lam_p2_les4_221k")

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
        ("vreman_les", False, les_dir, 0.98, 0.07225, 0.0),
        ("wale_les", False, les_dir, 0.98, 0.0, 0.105625),
    ]
    work_dir = user_work_dir("les_tandem_wake")
    for name, is_u, bdir, sig, cv, cw in configs:
        in_bin = os.path.join(work_dir, f"lam_p2_221k_{name}_in.bin")
        out_bin = os.path.join(work_dir, f"lam_p2_221k_{name}_out.bin")
        if is_u:
            st = np.concatenate([f19_list, nt_list[:, None]], axis=1).reshape(-1)
            gm = np.stack([bc_list, dw_list], axis=1).reshape(-1)
            tl = np.array([nx, ny, nz, NU0, U_INF, 0.0, 0.0, SPEED_SPONGE_RATE], dtype=np.float32)
            with open(in_bin, "wb") as f:
                f.write(st.tobytes()); f.write(gm.tobytes()); f.write(tl.tobytes())
            bytes_per_cell = (28 + 20) * 4
        else:
            st = np.concatenate([f19_list, u3_list, np.zeros((n_cells, 1), dtype=np.float32)], axis=1).reshape(-1)
            tl = np.array([nx, ny, nz, NU0, sig, cv, cw, U_INF, 0.0, 0.0, SPEED_SPONGE_RATE], dtype=np.float32)
            with open(in_bin, "wb") as f:
                f.write(st.tobytes()); f.write(bc_list.tobytes()); f.write(tl.tobytes())
            bytes_per_cell = (38 + 23) * 4

        # 25-step C99 vs Metal parity
        c25 = os.path.join(work_dir, f"lam_p2_221k_{name}_c25.bin")
        m25 = os.path.join(work_dir, f"lam_p2_221k_{name}_m25.bin")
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


def _measure_tip_vortex_at_plane(
    wx_plane: np.ndarray,
    swirl_plane: np.ndarray,
    uy_plane: np.ndarray,
    uz_plane: np.ndarray,
    nut_plane: np.ndarray,
    yy: np.ndarray,
    zz: np.ndarray,
    yc_seed: float,
    zc_seed: float,
    search_radius: float,
    sign: float,
    y_mid: float,
    nu0_val: float,
    r_bins: np.ndarray,
) -> dict:
    """
    Locates and characterizes the port (`sign = -1.0`, omega_x < 0) or starboard
    (`sign = +1.0`, omega_x > 0) wingtip vortex core using 2D y-z Q-criterion swirling
    strength `sqrt(max(0, 4*Q_yz))` (which vanishes identically in pure planar shear layers),
    verifying that the discrete peak lies strictly inside the search disk AND is a genuine
    unconstrained 3x3 local maximum.
    """
    ny, nz = wx_plane.shape
    if sign < 0.0:
        y_dom_lo, y_dom_hi = 4.0, y_mid - 2.5
        half_mask = (yy >= 2.0) & (yy <= y_mid - 1.0)
    else:
        y_dom_lo, y_dom_hi = y_mid + 2.5, float(ny - 5)
        half_mask = (yy >= y_mid + 1.0) & (yy <= float(ny - 3))
    z_dom_lo, z_dom_hi = 4.0, float(nz - 5)

    signed_wx = sign * wx_plane
    signed_swirl = np.where(signed_wx > 0.0, swirl_plane, 0.0)

    dist2_seed = (yy - yc_seed) ** 2 + (zz - zc_seed) ** 2
    sub_mask = (
        (yy >= y_dom_lo)
        & (yy <= y_dom_hi)
        & (zz >= z_dom_lo)
        & (zz <= z_dom_hi)
        & (dist2_seed <= search_radius * search_radius)
    )
    swirl_masked = np.where(sub_mask, signed_swirl, -1e9)
    iy_pk, iz_pk = np.unravel_index(int(np.argmax(swirl_masked)), wx_plane.shape)
    omega_pk = max(0.0, float(signed_wx[iy_pk, iz_pk]))
    swirl_pk = max(0.0, float(signed_swirl[iy_pk, iz_pk]))

    # Check both (a) peak did not land on the search-disk or domain-mask boundary and
    # (b) peak is a true unconstrained 3x3 local maximum of signed swirling strength:
    dist_pk = math.sqrt((float(iy_pk) - yc_seed) ** 2 + (float(iz_pk) - zc_seed) ** 2)
    on_dom_edge = (
        iy_pk <= int(math.ceil(y_dom_lo))
        or iy_pk >= int(math.floor(y_dom_hi))
        or iz_pk <= int(math.ceil(z_dom_lo))
        or iz_pk >= int(math.floor(z_dom_hi))
    )
    nbr_3x3 = signed_swirl[max(0, iy_pk - 1):min(ny, iy_pk + 2), max(0, iz_pk - 1):min(nz, iz_pk + 2)]
    is_local_max = (swirl_pk > 0.0) and (swirl_pk >= float(np.max(nbr_3x3)) - 1e-12)
    hit_search_edge = (dist_pk >= max(1.5, search_radius - 0.35)) or on_dom_edge or (not is_local_max)

    win = (np.abs(yy - iy_pk) <= 2) & (np.abs(zz - iz_pk) <= 2) & (signed_swirl > 0.0)
    w2 = np.where(win, signed_swirl * signed_swirl, 0.0)
    w2_sum = float(np.sum(w2))
    if w2_sum > 1e-19:
        yc = float(np.sum(w2 * yy) / w2_sum)
        zc = float(np.sum(w2 * zz) / w2_sum)
    else:
        yc, zc = float(iy_pk), float(iz_pk)

    dy = yy - yc
    dz = zz - zc
    rr = np.sqrt(dy * dy + dz * dz)
    inv_r = np.where(rr > 1e-6, 1.0 / np.where(rr > 1e-6, rr, 1.0), 0.0)
    u_theta = sign * (-uy_plane * (dz * inv_r) + uz_plane * (dy * inv_r))

    interior_z = (zz >= 3.0) & (zz <= float(nz - 4))
    ut_prof = []
    for rb in r_bins:
        ring = (rr >= rb - 0.5) & (rr < rb + 0.5) & half_mask & interior_z
        if int(np.count_nonzero(ring)) >= 4:
            ut_prof.append((float(rb), max(0.0, float(np.mean(u_theta[ring])))))

    if ut_prof:
        idx_best = int(np.argmax([p[1] for p in ut_prof]))
        rc_lat, ut_max = ut_prof[idx_best]
        hit_lower_bin = (idx_best == 0)
        hit_upper_bin = (idx_best == len(ut_prof) - 1)
    else:
        rc_lat, ut_max = MIN_RESOLVED_CORE_CELLS, 0.0
        hit_lower_bin = True
        hit_upper_bin = False

    circ_disk = (rr <= 7.5) & half_mask & interior_z & (signed_wx > 0.0)
    gamma_norm = float(np.sum(signed_wx[circ_disk]) / (U_INF * CHORD))

    core_disk = rr <= max(MIN_RESOLVED_CORE_CELLS, rc_lat)
    core_nut_ratio = float(np.mean(nut_plane[core_disk]) / nu0_val) if np.any(core_disk) else 0.0

    return {
        "yc": yc,
        "zc": zc,
        "iy_pk": int(iy_pk),
        "iz_pk": int(iz_pk),
        "omega_pk_norm": omega_pk * CHORD / U_INF,
        "swirl_pk_norm": swirl_pk * CHORD / U_INF,
        "is_local_max": bool(is_local_max),
        "hit_search_edge": bool(hit_search_edge),
        "rc_lat": rc_lat,
        "ut_max": ut_max,
        "hit_lower_bin": bool(hit_lower_bin),
        "hit_upper_bin": bool(hit_upper_bin),
        "gamma_norm": gamma_norm,
        "core_nut_ratio": core_nut_ratio,
    }


def analyze_wake_stations(
    ux: np.ndarray, uy: np.ndarray, uz: np.ndarray, nu_t: np.ndarray, nu0_val: float = NU0
) -> tuple[list[dict], dict]:
    """
    Analyzes the time-averaged 3D wake across x - x_TE in [0.25 C .. 4.00 C]:
      - Follows both port (omega_x < 0) and starboard (omega_x > 0) tip-vortex filaments
        plane-by-plane (Delta ix = 1 lattice cell) using 2D y-z Q-criterion swirling strength
        so mid-span planar wake shear layers (Q_yz <= 0) cannot hijack the tracker.
      - Uses wide radial bins r in [0.75, 13.5] lattice cells (0.034 C .. 0.614 C) so diffused URANS
        cores sit strictly inside the radial interior rather than clipping at 7.5 cells.
      - Flags any core radius < 2.0 lattice cells (0.0909 C) as grid-resolution-limited rather than
        quoting sub-cell core radii as resolved.
      - Rejects stations where the peak hits the search boundary / fails the unconstrained 3x3 local-max
        test, circulation drops below 35% of the near-wake (0.5 C) tip vortex, swirling strength drops
        below 0.35 U_inf/C, or port/starboard span fractions diverge by > 0.12.
      - Aggregates multi-station mean & spread over x - x_TE in [2.0 C .. 3.5 C].
    """
    nx, ny, nz = ux.shape
    a_rad = math.radians(8.0)
    x_te = 21.0 + 0.75 * CHORD * math.cos(a_rad)   # ~37.34
    z_te = 24.0 - 0.75 * CHORD * math.sin(a_rad)   # ~21.70
    y_mid = 23.5
    b_span = 27.0

    duy_dy = 0.5 * (np.roll(uy, -1, axis=1) - np.roll(uy, 1, axis=1))
    duz_dy = 0.5 * (np.roll(uz, -1, axis=1) - np.roll(uz, 1, axis=1))
    duy_dz = 0.5 * (np.roll(uy, -1, axis=2) - np.roll(uy, 1, axis=2))
    duz_dz = 0.5 * (np.roll(uz, -1, axis=2) - np.roll(uz, 1, axis=2))
    omega_x = duz_dy - duy_dz
    shear_yz = duz_dy + duy_dz
    q_yz = 0.25 * (omega_x * omega_x - 2.0 * (duy_dy * duy_dy + duz_dz * duz_dz) - shear_yz * shear_yz)
    swirl_3d = np.sqrt(np.maximum(4.0 * q_yz, 0.0))

    yy, zz = np.meshgrid(np.arange(ny, dtype=np.float64), np.arange(nz, dtype=np.float64), indexing="ij")
    r_bins = np.linspace(0.75, 13.5, 52)
    min_resolved_over_c = MIN_RESOLVED_CORE_CELLS / CHORD

    target_ixs = {}
    for xc_mult in [0.25, 0.50, 1.00, 1.50, 2.00, 2.50, 3.00, 3.50, 4.00]:
        ix_t = min(nx - 11, max(40, int(round(x_te + xc_mult * CHORD))))
        target_ixs[ix_t] = xc_mult

    yc_port_prev, zc_port_prev = 10.5, z_te
    yc_stbd_prev, zc_stbd_prev = 2.0 * y_mid - 10.5, z_te
    ix_min = min(target_ixs.keys())
    ix_max = max(target_ixs.keys())

    gamma_ref_near = None
    stations = []
    for ix in range(ix_min, ix_max + 1):
        s_rad = 3.5 if ix == ix_min else 2.6
        port = _measure_tip_vortex_at_plane(
            omega_x[ix], swirl_3d[ix], uy[ix], uz[ix], nu_t[ix], yy, zz,
            yc_port_prev, zc_port_prev, s_rad, -1.0, y_mid, nu0_val, r_bins,
        )
        stbd = _measure_tip_vortex_at_plane(
            omega_x[ix], swirl_3d[ix], uy[ix], uz[ix], nu_t[ix], yy, zz,
            yc_stbd_prev, zc_stbd_prev, s_rad, +1.0, y_mid, nu0_val, r_bins,
        )
        if (not port["hit_search_edge"]) and port["swirl_pk_norm"] >= 0.35:
            yc_port_prev, zc_port_prev = port["yc"], port["zc"]
        if (not stbd["hit_search_edge"]) and stbd["swirl_pk_norm"] >= 0.35:
            yc_stbd_prev, zc_stbd_prev = stbd["yc"], stbd["zc"]

        if ix not in target_ixs:
            continue

        xc_mult = target_ixs[ix]
        dx_c = (ix - x_te) / CHORD
        ux_plane = ux[ix]
        uz_plane = uz[ix]

        span_port = 2.0 * abs(y_mid - port["yc"]) / b_span
        span_stbd = 2.0 * abs(stbd["yc"] - y_mid) / b_span
        span_asym = abs(span_port - span_stbd)
        gamma_avg = 0.5 * (port["gamma_norm"] + stbd["gamma_norm"])
        if xc_mult <= 0.55 and gamma_avg > 0.01:
            gamma_ref_near = gamma_avg if gamma_ref_near is None else max(gamma_ref_near, gamma_avg)

        reject_reasons = []
        if port["hit_search_edge"] or stbd["hit_search_edge"]:
            reject_reasons.append("hit_search_edge_or_non_local_max")
        if min(port["swirl_pk_norm"], stbd["swirl_pk_norm"]) < 0.35:
            reject_reasons.append("low_swirling_strength")
        if min(port["omega_pk_norm"], stbd["omega_pk_norm"]) < 0.50:
            reject_reasons.append("low_peak_vorticity")
        if gamma_ref_near is not None and gamma_avg < 0.35 * gamma_ref_near:
            reject_reasons.append("circulation_drop_below_35pct_near_wake")
        if span_asym > 0.12:
            reject_reasons.append("port_starboard_asymmetry")

        vortex_tracked = (len(reject_reasons) == 0)

        rc_cells_mean = 0.5 * (port["rc_lat"] + stbd["rc_lat"])
        hit_lower = port["hit_lower_bin"] or stbd["hit_lower_bin"]
        hit_upper = port["hit_upper_bin"] or stbd["hit_upper_bin"]
        sub_2cell = (rc_cells_mean < MIN_RESOLVED_CORE_CELLS)
        grid_resolved = vortex_tracked and (not sub_2cell) and (not hit_lower) and (not hit_upper)
        reported_rc_over_c = max(rc_cells_mean, MIN_RESOLVED_CORE_CELLS) / CHORD

        stab_win = (yy >= 15) & (yy <= 32) & (zz >= 21) & (zz <= 24)
        mean_ux = float(np.mean(ux_plane[stab_win]))
        mean_uz = float(np.mean(uz_plane[stab_win]))
        downwash_deg = math.degrees(math.atan2(-mean_uz, max(mean_ux, 1e-8)))
        eta_q = float(np.mean(ux_plane[stab_win] ** 2 + uz_plane[stab_win] ** 2) / (U_INF * U_INF))

        stations.append({
            "x_minus_xTE_over_C": round(dx_c, 3),
            "ix": ix,
            "vortex_tracked": vortex_tracked,
            "reject_reasons": reject_reasons,
            "vortex_y_span_frac": round(0.5 * (span_port + span_stbd), 4),
            "port_starboard_span_asym": round(span_asym, 4),
            "vortex_dz_over_C": round((0.5 * (port["zc"] + stbd["zc"]) - z_te) / CHORD, 4),
            "raw_core_radius_cells": round(rc_cells_mean, 3),
            "raw_core_radius_over_C": round(rc_cells_mean / CHORD, 4),
            "core_radius_over_C": round(reported_rc_over_c, 4),
            "core_grid_resolved": grid_resolved,
            "core_sub_2cell_floor": bool(sub_2cell),
            "core_hit_lower_bin": bool(hit_lower),
            "core_hit_upper_bin": bool(hit_upper),
            "min_resolved_core_over_C": round(min_resolved_over_c, 4),
            "peak_swirl_over_Uinf": round(0.5 * (port["ut_max"] + stbd["ut_max"]) / U_INF, 4),
            "peak_omega_x_norm": round(0.5 * (port["omega_pk_norm"] + stbd["omega_pk_norm"]), 3),
            "peak_swirl_strength_norm": round(0.5 * (port["swirl_pk_norm"] + stbd["swirl_pk_norm"]), 3),
            "gamma_over_UinfC": round(gamma_avg, 4),
            "core_nut_over_nu0": round(0.5 * (port["core_nut_ratio"] + stbd["core_nut_ratio"]), 1),
            "stab_downwash_deg": round(downwash_deg, 3),
            "stab_dyn_press_eta_q": round(eta_q, 4),
        })

    # Multi-station summary across aft-stabilizer region x - x_TE in [2.0 C, 3.5 C]:
    aft_candidates = [s for s in stations if 1.90 <= s["x_minus_xTE_over_C"] <= 3.60]
    aft_tracked = [s for s in aft_candidates if s["vortex_tracked"]]
    use_st = aft_tracked if aft_tracked else aft_candidates
    spans = [s["vortex_y_span_frac"] for s in use_st]
    dws = [s["stab_downwash_deg"] for s in aft_candidates]
    etas = [s["stab_dyn_press_eta_q"] for s in aft_candidates]
    nuts = [s["core_nut_over_nu0"] for s in use_st]
    raw_cells = [s["raw_core_radius_cells"] for s in use_st]
    rep_rcs = [s["core_radius_over_C"] for s in use_st]

    summary = {
        "x_over_C_window": [2.0, 3.5],
        "n_stations_in_window": len(aft_candidates),
        "n_vortex_tracked": len(aft_tracked),
        "span_frac_mean": round(float(np.mean(spans)), 4),
        "span_frac_range": [round(min(spans), 4), round(max(spans), 4)],
        "raw_core_radius_cells_range": [round(min(raw_cells), 3), round(max(raw_cells), 3)],
        "reported_core_radius_over_C_range": [round(min(rep_rcs), 4), round(max(rep_rcs), 4)],
        "any_core_sub_2cell_floor": any(s["core_sub_2cell_floor"] for s in use_st),
        "any_core_hit_upper_bin": any(s["core_hit_upper_bin"] for s in use_st),
        "core_nut_over_nu0_mean": round(float(np.mean(nuts)), 1),
        "core_nut_over_nu0_range": [round(min(nuts), 1), round(max(nuts), 1)],
        "stab_downwash_deg_mean": round(float(np.mean(dws)), 3),
        "stab_downwash_deg_std": round(float(np.std(dws)), 3),
        "stab_downwash_deg_range": [round(min(dws), 3), round(max(dws), 3)],
        "stab_eta_q_mean": round(float(np.mean(etas)), 4),
        "stab_eta_q_range": [round(min(etas), 4), round(max(etas), 4)],
    }
    return stations, summary


def execute_time_averaged_domain_run(
    bdir: str,
    dims: tuple[int, int, int],
    spinup_steps: int,
    avg_samples: int,
    avg_interval: int,
    f19: np.ndarray,
    u3: np.ndarray,
    bc: np.ndarray,
    dw: np.ndarray,
    nt: np.ndarray,
    is_urans: bool,
    sig: float,
    cv: float,
    cw: float,
    tag: str,
    body_id: np.ndarray,
    tracked_bodies: tuple[int, ...],
    nu0_val: float,
    sp_rate: float,
):
    """
    Runs `spinup_steps` to flush startup transients out of the 144x48x48 domain, then advances
    `avg_samples` sub-intervals of `avg_interval` steps while accumulating time-averaged 3D
    macroscopic fields (rho, ux, uy, uz, nu_t) and hydrodynamic force histories (mean +/- std).
    """
    nx, ny, nz = dims
    n_cells = nx * ny * nz
    work_dir = user_work_dir("les_tandem_wake")
    in_bin = os.path.join(work_dir, f"lam_p2_{tag}_in.bin")
    out_bin = os.path.join(work_dir, f"lam_p2_{tag}_out.bin")
    if is_urans:
        cur_state = np.concatenate([f19, nt[:, None]], axis=1).reshape(-1)
        gm = np.stack([bc, dw], axis=1).reshape(-1)
        tl = np.array([nx, ny, nz, nu0_val, U_INF, 0.0, 0.0, sp_rate], dtype=np.float32)
        static_bytes = gm.tobytes() + tl.tobytes()
    else:
        cur_state = np.concatenate([f19, u3, np.zeros((n_cells, 1), dtype=np.float32)], axis=1).reshape(-1)
        tl = np.array([nx, ny, nz, nu0_val, sig, cv, cw, U_INF, 0.0, 0.0, sp_rate], dtype=np.float32)
        static_bytes = bc.tobytes() + tl.tobytes()

    with open(in_bin, "wb") as f:
        f.write(cur_state.tobytes())
        f.write(static_bytes)
    rm0 = subprocess.run(
        [os.path.join(bdir, "sim_metal"), in_bin, out_bin, str(spinup_steps)],
        capture_output=True, text=True, check=True,
    )
    info0 = parse_sim_line(rm0.stdout)
    total_gpu_ms = float(info0["gpu_ms"])
    total_steps = spinup_steps
    cur_state = np.fromfile(out_bin, dtype=np.float32)

    rho_acc = np.zeros(dims, dtype=np.float64)
    ux_acc = np.zeros(dims, dtype=np.float64)
    uy_acc = np.zeros(dims, dtype=np.float64)
    uz_acc = np.zeros(dims, dtype=np.float64)
    nut_acc = np.zeros(dims, dtype=np.float64)
    force_hist = {b: [] for b in tracked_bodies}

    for _ in range(avg_samples):
        with open(in_bin, "wb") as f:
            f.write(cur_state.tobytes())
            f.write(static_bytes)
        rms = subprocess.run(
            [os.path.join(bdir, "sim_metal"), in_bin, out_bin, str(avg_interval)],
            capture_output=True, text=True, check=True,
        )
        inf_s = parse_sim_line(rms.stdout)
        total_gpu_ms += float(inf_s["gpu_ms"])
        total_steps += avg_interval
        cur_state = np.fromfile(out_bin, dtype=np.float32)

        rho, ux, uy, uz, nu_t = decode_macro_fields(cur_state, dims, is_urans, nu0_val)
        rho_acc += rho
        ux_acc += ux
        uy_acc += uy
        uz_acc += uz
        nut_acc += nu_t
        for b in tracked_bodies:
            force_hist[b].append(momentum_exchange_forces(cur_state, dims, is_urans, body_id, target_body=b))

    os.remove(in_bin)
    if os.path.exists(out_bin):
        os.remove(out_bin)

    inv_n = 1.0 / float(avg_samples)
    mean_fields = (rho_acc * inv_n, ux_acc * inv_n, uy_acc * inv_n, uz_acc * inv_n, nut_acc * inv_n)
    ms_per_step = total_gpu_ms / float(total_steps)
    mlups = (total_steps * n_cells) / (total_gpu_ms * 1000.0)
    perf_info = {
        "total_steps": total_steps,
        "spinup_steps": spinup_steps,
        "avg_window_steps": avg_samples * avg_interval,
        "avg_samples": avg_samples,
        "gpu_ms": total_gpu_ms,
        "ms_per_step": ms_per_step,
        "mlups": mlups,
    }
    force_stats = {}
    for b, samples in force_hist.items():
        arr = np.array(samples, dtype=np.float64)  # [avg_samples, 3]
        force_stats[b] = {
            "mean": (float(np.mean(arr[:, 0])), float(np.mean(arr[:, 1])), float(np.mean(arr[:, 2]))),
            "std": (float(np.std(arr[:, 0])), float(np.std(arr[:, 1])), float(np.std(arr[:, 2]))),
        }
    return perf_info, mean_fields, force_stats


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
    total_steps = WAKE_SPINUP_STEPS + WAKE_AVG_SAMPLES * WAKE_AVG_INTERVAL

    les_dir = compile_solver(lam_bin, n_cells, "lam_p2_les4_332k")

    re_wake = 1.0e5
    nu0_wake = (U_INF * CHORD) / re_wake  # 1.87e-5 -> keeps pure-RLBM urans.lam 100% stable across 2,600 steps!
    print(
        f"\n=== Phase 2B: 144x48x48 ({n_cells:,} cells, Re=1.0e5, alpha=8 deg, sp_rate={WAKE_SPONGE_RATE}) "
        f"Time-Averaged Tip-Vortex Evolution ({WAKE_SPINUP_STEPS} spinup + {WAKE_AVG_SAMPLES}x{WAKE_AVG_INTERVAL} avg = {total_steps} steps) ==="
    )
    f19_m, u3_m, bc_m, dw_m, nt_m, bid_m = build_wake_domain_buffers(dims, include_main=True, include_stab=False, alpha_main_deg=8.0)
    nt_m = nt_m * (nu0_wake / NU0)

    q_s_main = 0.5 * (U_INF ** 2) * (CHORD * 27.0)
    wake_models = {}
    wake_cfgs = [
        ("vreman_les", False, les_dir, 0.98, 0.036, 0.0),
        ("wale_les", False, les_dir, 0.98, 0.0, 0.105625),
    ]
    for name, is_u, bdir, sig, cv, cw in wake_cfgs:
        info, (_rho, ux, uy, uz, nu_t), fstats = execute_time_averaged_domain_run(
            bdir, dims, WAKE_SPINUP_STEPS, WAKE_AVG_SAMPLES, WAKE_AVG_INTERVAL,
            f19_m, u3_m, bc_m, dw_m, nt_m, is_u, sig, cv, cw,
            f"wake_{name}", bid_m, (1,), nu0_val=nu0_wake, sp_rate=WAKE_SPONGE_RATE,
        )
        stations, aft_summary = analyze_wake_stations(ux, uy, uz, nu_t, nu0_val=nu0_wake)
        fx_m, _, fz_m = fstats[1]["mean"]
        fx_m_std, _, fz_m_std = fstats[1]["std"]
        cl_main = fz_m / q_s_main
        cl_main_std = fz_m_std / q_s_main
        cd_main = fx_m / q_s_main
        cd_main_std = fx_m_std / q_s_main
        wake_models[name] = {
            "sponge_rate": WAKE_SPONGE_RATE,
            "total_steps": info["total_steps"],
            "spinup_steps": info["spinup_steps"],
            "avg_window_steps": info["avg_window_steps"],
            "avg_samples": info["avg_samples"],
            "gpu_ms": round(info["gpu_ms"], 2),
            "ms_per_step": round(info["ms_per_step"], 4),
            "mlups": round(info["mlups"], 2),
            "main_foil_CL": round(cl_main, 4),
            "main_foil_CL_std": round(cl_main_std, 4),
            "main_foil_CD": round(cd_main, 4),
            "main_foil_CD_std": round(cd_main_std, 4),
            "aft_region_summary_2C_to_3p5C": aft_summary,
            "stations": stations,
        }
        s05 = next(s for s in stations if abs(s["x_minus_xTE_over_C"] - 0.5) < 0.15)
        s30 = next(s for s in stations if abs(s["x_minus_xTE_over_C"] - 3.0) < 0.15)
        rc_tag = (
            f"<= {s30['min_resolved_core_over_C']:.3f} (raw {s30['raw_core_radius_cells']:.2f} cells)"
            if s30["core_sub_2cell_floor"]
            else f"{s30['core_radius_over_C']:.3f} ({s30['raw_core_radius_cells']:.2f} cells)"
        )
        print(
            f"  [{name:10s}] {info['ms_per_step']:.4f} ms/step ({info['mlups']:.1f} MLUPS) | "
            f"CL_main={cl_main:.3f}+/-{cl_main_std:.3f}, CD_main={cd_main:.3f} | "
            f"tracked(2..3.5C)={aft_summary['n_vortex_tracked']}/{aft_summary['n_stations_in_window']} | "
            f"r_c/C(3C)={rc_tag}, 2y_c/b(2..3.5C)={aft_summary['span_frac_range'][0]:.3f}..{aft_summary['span_frac_range'][1]:.3f} "
            f"(mean {aft_summary['span_frac_mean']:.3f}), eps_stab(2..3.5C)={aft_summary['stab_downwash_deg_mean']:.2f}+/-{aft_summary['stab_downwash_deg_std']:.2f} deg, "
            f"eta_q={aft_summary['stab_eta_q_mean']:.3f}, core nu_t/nu0(3C)={s30['core_nut_over_nu0']:.1f}x"
        )

    # Evaluate Chine potential-flow horseshoe/doublet-strip reference (`rCore = 0.10 * C`, 2y_c/b = 1.0, eta_q = 1.0)
    # matched to WALE-LES time-averaged main-foil Kutta-Joukowski bound circulation Gamma/(U_inf*C) = 0.5 * CL_main:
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
    chine_aft_dws = [s["stab_downwash_deg"] for s in chine_ref if 1.90 <= s["x_minus_xTE_over_C"] <= 3.60]

    print(
        f"\n=== Phase 2C: Time-Averaged Tandem Main Foil + Aft Stabilizer Interference "
        f"(`x_stab - x_TE = 3.0 C`, `alpha_stab = +6 deg`, {WAKE_AVG_SAMPLES} samples over {WAKE_AVG_SAMPLES * WAKE_AVG_INTERVAL} steps) ==="
    )
    q_s_stab = 0.5 * (U_INF ** 2) * (12.0 * 17.6)
    f19_is, u3_is, bc_is, dw_is, nt_is, bid_is = build_wake_domain_buffers(
        dims, include_main=False, include_stab=True, alpha_stab_deg=6.0
    )
    nt_is = nt_is * (nu0_wake / NU0)
    _, _, fstats_iso = execute_time_averaged_domain_run(
        les_dir, dims, WAKE_SPINUP_STEPS, WAKE_AVG_SAMPLES, WAKE_AVG_INTERVAL,
        f19_is, u3_is, bc_is, dw_is, nt_is, False, 0.98, 0.0, 0.105625,
        "iso_stab", bid_is, (2,), nu0_val=nu0_wake, sp_rate=WAKE_SPONGE_RATE,
    )
    fx_iso, _, fz_iso = fstats_iso[2]["mean"]
    fx_iso_std, _, fz_iso_std = fstats_iso[2]["std"]
    cl_iso = fz_iso / q_s_stab
    cl_iso_std = fz_iso_std / q_s_stab
    cd_iso = fx_iso / q_s_stab
    cd_iso_std = fx_iso_std / q_s_stab
    print(
        f"  [isolated_stab (WALE-LES, alpha_s=+6 deg)] "
        f"CL_stab = {cl_iso:.4f} +/- {cl_iso_std:.4f}, CD_stab = {cd_iso:.4f} +/- {cd_iso_std:.4f}"
    )

    f19_td, u3_td, bc_td, dw_td, nt_td, bid_td = build_wake_domain_buffers(
        dims, include_main=True, include_stab=True, alpha_main_deg=8.0, alpha_stab_deg=6.0
    )
    nt_td = nt_td * (nu0_wake / NU0)
    tandem_runs = {
        "reynolds_number": re_wake,
        "sponge_rate": WAKE_SPONGE_RATE,
        "spinup_steps": WAKE_SPINUP_STEPS,
        "avg_window_steps": WAKE_AVG_SAMPLES * WAKE_AVG_INTERVAL,
        "avg_samples": WAKE_AVG_SAMPLES,
        "isolated_stabilizer_wale": {
            "CL_stab": round(cl_iso, 4),
            "CL_stab_std": round(cl_iso_std, 4),
            "CD_stab": round(cd_iso, 4),
            "CD_stab_std": round(cd_iso_std, 4),
        },
    }
    wake_cfgs = [
        ("vreman_les", False, les_dir, 0.98, 0.036, 0.0),
        ("wale_les", False, les_dir, 0.98, 0.0, 0.105625),
    ]
    for name, is_u, bdir, sig, cv, cw in wake_cfgs:
        info, _, fstats_td = execute_time_averaged_domain_run(
            bdir, dims, WAKE_SPINUP_STEPS, WAKE_AVG_SAMPLES, WAKE_AVG_INTERVAL,
            f19_td, u3_td, bc_td, dw_td, nt_td, is_u, sig, cv, cw,
            f"tandem_{name}", bid_td, (1, 2), nu0_val=nu0_wake, sp_rate=WAKE_SPONGE_RATE,
        )
        fx_mn, _, fz_mn = fstats_td[1]["mean"]
        _, _, fz_mn_std = fstats_td[1]["std"]
        fx_st, _, fz_st = fstats_td[2]["mean"]
        fx_st_std, _, fz_st_std = fstats_td[2]["std"]
        cl_mn = fz_mn / q_s_main
        cl_mn_std = fz_mn_std / q_s_main
        cl_st = fz_st / q_s_stab
        cl_st_std = fz_st_std / q_s_stab
        cd_st = fx_st / q_s_stab
        cd_st_std = fx_st_std / q_s_stab
        loss_pct = 100.0 * (cl_iso - cl_st) / max(abs(cl_iso), 1e-6)
        tandem_runs[name] = {
            "CL_main": round(cl_mn, 4),
            "CL_main_std": round(cl_mn_std, 4),
            "CL_stab": round(cl_st, 4),
            "CL_stab_std": round(cl_st_std, 4),
            "CD_stab": round(cd_st, 4),
            "CD_stab_std": round(cd_st_std, 4),
            "downwash_lift_reduction_pct": round(loss_pct, 1),
            "gpu_ms": round(info["gpu_ms"], 2),
        }
        print(
            f"  [tandem_{name:10s}] CL_main = {cl_mn:.4f}+/-{cl_mn_std:.4f} | "
            f"CL_stab = {cl_st:.4f}+/-{cl_st_std:.4f} ({-loss_pct:+.1f}% vs. isolated), "
            f"CD_stab = {cd_st:.4f}+/-{cd_st_std:.4f}"
        )

    return {
        "wake_evolution_332k": wake_models,
        "chine_potential_wake_ref": {
            "matched_gamma_over_UinfC": round(gamma_ref, 4),
            "assumed_rCore_over_C": 0.10,
            "aft_downwash_deg_mean_2C_to_3p5C": round(float(np.mean(chine_aft_dws)), 3),
            "aft_downwash_deg_range_2C_to_3p5C": [round(min(chine_aft_dws), 3), round(max(chine_aft_dws), 3)],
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

    # Preserve unselected sections when running `--suite speed` or `--suite wake`:
    results = {}
    if os.path.exists(OUT_JSON):
        try:
            with open(OUT_JSON, "r", encoding="utf-8") as f:
                prev = json.load(f)
            if isinstance(prev, dict):
                results = dict(prev)
        except (OSError, json.JSONDecodeError):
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
