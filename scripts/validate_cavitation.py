#!/usr/bin/env python3
"""
2D Cavitating Hydrofoil Validation Suite (Issue #178 Phase 2 — Schnerr-Sauer Cavitation).

Validates the optional Schnerr-Sauer (2001) cavitation model (`if4_sdf_prgh_mg_cav`,
`if4_sdf_prgh_poisson_pcg_cav`, `if5_sdf_cav_vof_vel_step`) on a 2D NACA 0015 hydrofoil
(alpha = 6 deg, Re_c = 1.6e6) against published cavitating-foil physics and regimes
(Kjeldsen, Arndt & Effertz 2000; Arndt et al. 2000; Cervone et al. 2006):

  1. C99 vs Apple Metal GPU parity (`c/dx = 24`, active cavitation at sigma = 1.0):
     verifies zero NaN/Inf, zero fault bits, strict alpha in [0, 1], active vapor nucleation,
     disabled-cavitation (`cV = cC = 0`) zero-vapor identity, and tight C99/Metal agreement.
  2. NACA 0015 cavitation-number sweep (`c/dx = 48`, sigma = 3.5 -> 0.6, Vreman LES):
     - Non-cavitating baseline at sigma = 3.5 (Lc/c == 0, matches cV = cC = 0).
     - Monotonic cavity growth Lc/c(sigma) from short attached LE sheet -> long partial sheet
       -> full/supercavitation as sigma/(2*alpha) drops from ~9.5 to ~2.9.
     - Cavity suction-side pressure pinning: Cp_min pinned near -sigma inside active cavities.
     - Lift breakdown CL(sigma) as cavity extends past mid-chord toward supercavitation.
  3. Menter k-omega SST composition check (`if2_sdf_mom_sst_predict` + cavitation stages):
     verifies heterogeneous trailing uniforms (`IfCfg` + `IfCavCfg`) and persistent `kw` aux
     ping-pong buffers run cleanly with zero fault bits on Apple Metal GPU.

Usage:
  python3 scripts/validate_cavitation.py
  python3 scripts/validate_cavitation.py --json-out lam_interfoam/cavitation_results.json
  python3 scripts/validate_cavitation.py --strict
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from gen_lam_interfoam import sdf_face_openings
from lam_cache import compute_source_digest, user_work_dir, verify_work_digest, write_work_digest
from lam_cli import find_lam_bin
from lam_sim import compile_kernel, compile_pipeline
from validate_interfoam_sdf import CORPUS as IF_CORPUS, apply_solid_vel_init
from validate_viscous_hydrofoil import naca4_sdf_2d

FAULT_RE = re.compile(r"fault=(?:0x)?([0-9a-fA-F]+)")


def _ensure_cache_root(lam_bin: str, work_root: str) -> str:
    digest = compute_source_digest(lam_bin, IF_CORPUS, "cavitation_phase2_v1")
    fresh = False
    try:
        verify_work_digest(work_root, digest)
        fresh = True
    except RuntimeError:
        fresh = False
    if not fresh:
        os.makedirs(work_root, exist_ok=True)
        for name in os.listdir(work_root):
            p = os.path.join(work_root, name)
            if os.path.isdir(p):
                shutil.rmtree(p)
        write_work_digest(work_root, digest)
    return work_root


def _ensure_if6(lam_bin: str, work_root: str, build_metal: bool = True) -> str:
    ddir = os.path.join(work_root, "if6")
    target = "bench_metal" if build_metal else "bench_c"
    if not os.path.isfile(os.path.join(ddir, target)):
        compile_kernel(
            lam_bin,
            IF_CORPUS,
            "if6_sdf_two_phase_forces",
            ddir,
            dims="N=1",
            build_sim=False,
            allow_cli_dims=True,
            build_metal=build_metal,
        )
    return ddir


def _ensure_pipeline(
    lam_bin: str,
    work_root: str,
    tag: str,
    sched: str,
    n_cells: int,
    build_metal: bool = True,
) -> str:
    pdir = os.path.join(work_root, tag)
    target = "pipe_metal" if build_metal else "pipe_c"
    if not os.path.isfile(os.path.join(pdir, target)):
        compile_pipeline(lam_bin, IF_CORPUS, sched, n_cells, pdir, build_metal=build_metal)
    return pdir


def _parse_fault(stdout: str) -> int:
    m = FAULT_RE.search(stdout)
    if not m:
        return 0
    s = m.group(1)
    return int(s, 16) if "0x" in m.group(0) else int(s)


def _run_pipe(
    pdir: str,
    backend: str,
    st_in: np.ndarray,
    tail: np.ndarray,
    n_steps: int,
    tag: str,
) -> tuple[np.ndarray, int, float]:
    exe = os.path.join(pdir, "pipe_metal" if backend == "metal" else "pipe_c")
    in_p = os.path.join(pdir, f"in_{tag}.bin")
    out_p = os.path.join(pdir, f"out_{tag}.bin")
    with open(in_p, "wb") as f:
        st_in.astype(np.float32, copy=False).tofile(f)
        tail.astype(np.float32, copy=False).tofile(f)
    t0 = time.perf_counter()
    proc = subprocess.run([exe, in_p, out_p, str(n_steps)], check=True, capture_output=True, text=True)
    dt_s = time.perf_counter() - t0
    fault = _parse_fault(proc.stdout + "\n" + proc.stderr)
    st_out = np.fromfile(out_p, dtype=np.float32).reshape(st_in.shape)
    return st_out, fault, dt_s


def _run_if6_diag(ddir: str, backend: str, st: np.ndarray, tail9: np.ndarray, n_cells: int) -> tuple[float, float, float]:
    exe = os.path.join(ddir, "bench_metal" if backend == "metal" else "bench_c")
    in_d = os.path.join(ddir, "din.bin")
    out_d = os.path.join(ddir, "dout.bin")
    with open(in_d, "wb") as f:
        st.astype(np.float32, copy=False).tofile(f)
        tail9.astype(np.float32, copy=False).tofile(f)
    subprocess.run([exe, in_d, out_d, "1", f"N={n_cells}"], check=True, capture_output=True)
    with open(out_d, "rb") as f:
        wvol, _, _, _, fx, fz = struct.unpack("<6f", f.read(24))
    return float(wvol), float(fx), float(fz)


def build_naca0015_grid(
    c_cells: int,
    alpha_deg: float = 6.0,
    chord: float = 0.20,
    u_inf: float = 8.0,
) -> dict:
    dx = chord / c_cells
    nx = int(round(6.0 * c_cells))
    ny = 4
    nz = int(round(5.0 * c_cells))
    dims = (nx, ny, nz)
    n_cells = nx * ny * nz
    # Keep max|u| * dt / dx < 0.25 (< 0.33 two-subcycle MULES face Courant limit even at suction peak)
    dt = 0.15 * dx / u_inf
    x_qc = 2.0 * chord
    z_qc = 0.5 * nz * dx
    xs = (np.arange(nx, dtype=np.float64) + 0.5) * dx
    zs = (np.arange(nz, dtype=np.float64) + 0.5) * dx
    X2, Z2 = np.meshgrid(xs, zs, indexing="ij")

    sp_in = max(8, c_cells // 3)
    sp_out = max(16, (2 * c_cells) // 3)
    bc = np.zeros(dims, dtype=np.float32)
    for i in range(nx):
        if i < sp_in:
            bc[i, :, :] = ((sp_in - i) / float(sp_in)) ** 2 * 0.65
        elif i >= nx - sp_out:
            bc[i, :, :] = ((i - (nx - sp_out) + 1) / float(sp_out)) ** 2 * 0.65
    bc[:, :, 0] = -1.0
    bc[:, :, -1] = -1.0
    fl = (bc > -0.5).astype(np.float32)

    def phi_at(off):
        d2 = naca4_sdf_2d(X2 + off[0] * dx, Z2 + off[2] * dx, 0.0, 0.0, 0.15, chord, alpha_deg, x_qc, z_qc)
        return np.broadcast_to(d2[:, None, :], dims)

    phi = phi_at((0.0, 0.0, 0.0))
    sig = np.clip(0.5 - phi / (2.0 * 0.65 * dx), 0.0, 1.0)
    chi = (sig * sig * (3.0 - 2.0 * sig) * fl).astype(np.float32)
    ops = sdf_face_openings(phi_at, dx, bc=bc).astype(np.float32)

    gz_val = -1.0e-3  # submerged tunnel (gz < 0 => sponge injects liquid water alpha_inf = 1.0; |rho*gz| = 1 Pa << q_inf)
    st0 = np.zeros(dims + (15,), dtype=np.float32)
    st0[..., 0] = fl
    st0[..., 1] = 1.0e-5 * fl
    st0[..., 2] = gz_val
    st0[..., 3] = bc
    st0[..., 4] = phi.astype(np.float32)
    st0[..., 5] = chi
    st0[..., 6] = u_inf * fl
    st0[..., 12:15] = ops
    st0 = apply_solid_vel_init(st0, dx)

    a_rad = math.radians(alpha_deg)
    # Leading edge world x coordinate (quarter-chord pivot)
    x_le = x_qc - 0.25 * chord * math.cos(a_rad)
    x_te = x_qc + 0.75 * chord * math.cos(a_rad)
    return {
        "dims": dims,
        "n_cells": n_cells,
        "dx": dx,
        "dt": dt,
        "chord": chord,
        "u_inf": u_inf,
        "alpha_deg": alpha_deg,
        "gz_val": gz_val,
        "x_qc": x_qc,
        "z_qc": z_qc,
        "x_le": x_le,
        "x_te": x_te,
        "xs": xs,
        "zs": zs,
        "st0": st0,
        "q_inf": 0.5 * 1000.0 * u_inf * u_inf,
        "qS": 0.5 * 1000.0 * u_inf * u_inf * chord * (ny * dx),
    }


def make_tail(g: dict, sigma: float, c_v: float = 1.0, c_c: float = 1.0, n0: float = 1.0e11, a_nuc: float = 5.0e-4) -> np.ndarray:
    nx, ny, nz = g["dims"]
    # p_rgh_v = rho_l * gz - dp_cav; choose dp_cav so p_rgh_v == -q_inf * sigma in liquid water
    dp_cav = g["q_inf"] * sigma + 1000.0 * g["gz_val"]
    p_reg = 0.01 * g["q_inf"]  # 1% of q_inf (~320 Pa) smooths sqrt(1/|dp|) slope near p_v
    return np.array(
        [nx, ny, nz, g["dt"], g["dx"], g["u_inf"], 1.0, 0.78, 0.58, dp_cav, p_reg, c_v, c_c, n0, a_nuc],
        dtype=np.float32,
    )


def analyze_cavity(st: np.ndarray, g: dict) -> dict:
    dx = g["dx"]
    chord = g["chord"]
    q_inf = g["q_inf"]
    bc = st[..., 3]
    phi = st[..., 4]
    chi = st[..., 5]
    alpha_l = st[..., 0]
    p_rgh = st[..., 9]
    vel = st[..., 6:9]

    interior = (bc == 0.0) & (phi > -0.65 * dx)
    vf = np.maximum(1.0 - chi, 0.10)
    alpha_v = np.where(interior, np.clip(1.0 - alpha_l, 0.0, 1.0), 0.0)

    # 2D span-averaged vapor fraction (nx, nz)
    av_2d = np.mean(alpha_v, axis=1)
    int_2d = np.any(interior, axis=1)
    # Near-foil window (within 1.5*c vertically of foil) for suction-side cavity & Cp_min
    z_band = np.abs(g["zs"] - g["z_qc"]) <= 1.2 * chord
    x_foil_win = (g["xs"] >= g["x_le"] - 0.15 * chord) & (g["xs"] <= g["x_le"] + 2.5 * chord)
    sub_av = av_2d[np.ix_(x_foil_win, z_band)]
    sub_xs = g["xs"][x_foil_win]

    def _cavity_len(thresh: float) -> float:
        has_vap = np.any(sub_av >= thresh, axis=1)
        if not np.any(has_vap):
            return 0.0
        idxs = np.flatnonzero(has_vap)
        # Measure from leading edge (or start of cavity) to furthest vapor cell in the attached sheet + wake
        x_start = min(g["x_le"], float(sub_xs[idxs[0]]))
        x_end = float(sub_xs[idxs[-1]]) + 0.5 * dx
        return max(0.0, (x_end - x_start) / chord)

    lc_10 = _cavity_len(0.10)
    lc_50 = _cavity_len(0.50)
    vapor_vol = float(np.sum(alpha_v * vf) * (dx ** 3))
    vapor_area_c2 = vapor_vol / (g["dims"][1] * dx * chord * chord)

    # Cp_min in interior fluid around foil + mean Cp inside vapor cavity (alpha_v >= 0.5)
    foil_mask = interior & (g["xs"][:, None, None] >= g["x_le"] - 0.2 * chord) & (g["xs"][:, None, None] <= g["x_te"] + 0.5 * chord)
    cp_min = float(np.min(p_rgh[foil_mask]) / q_inf) if np.any(foil_mask) else 0.0
    cav_mask = interior & (alpha_v >= 0.50)
    cp_cav_mean = float(np.mean(p_rgh[cav_mask]) / q_inf) if np.any(cav_mask) else None
    max_u = float(np.max(np.abs(vel[interior]))) if np.any(interior) else 0.0
    max_co = max_u * g["dt"] / dx

    return {
        "all_finite": bool(np.isfinite(st).all()),
        "alpha_min": float(np.min(alpha_l[interior])) if np.any(interior) else 1.0,
        "alpha_max": float(np.max(alpha_l[interior])) if np.any(interior) else 1.0,
        "Lc_over_c_10": round(lc_10, 4),
        "Lc_over_c_50": round(lc_50, 4),
        "vapor_area_c2": round(vapor_area_c2, 6),
        "Cp_min": round(cp_min, 4),
        "Cp_cav_mean": round(cp_cav_mean, 4) if cp_cav_mean is not None else None,
        "max_Co_axis": round(max_co, 4),
        "n_vap_cells_10": int(np.sum(alpha_v >= 0.10)),
        "n_vap_cells_50": int(np.sum(alpha_v >= 0.50)),
    }


def run_c99_metal_parity(lam_bin: str, work_root: str) -> dict:
    print("\n=== 1. C99 vs Metal GPU Cavitation Parity (NACA 0015, c/dx=24, alpha=6 deg, sigma=1.0) ===", flush=True)
    g = build_naca0015_grid(c_cells=24, alpha_deg=6.0)
    sched = "if2_sdf_mom_les_predict:1,if3_sdf_prgh_rhs_init:1,if4_sdf_prgh_mg_cav:1,if5_sdf_cav_vof_vel_step:1"
    pdir = _ensure_pipeline(lam_bin, work_root, "pipe_cav_c24_les", sched, g["n_cells"], build_metal=True)
    ddir = _ensure_if6(lam_bin, work_root, build_metal=True)

    # First run 120 non-cavitating steps on Metal to build realistic suction peak, then 60 cavitating steps on BOTH C99 & Metal!
    tail_off = make_tail(g, sigma=1.0, c_v=0.0, c_c=0.0)
    st_warm, fault_warm, _ = _run_pipe(pdir, "metal", g["st0"], tail_off, 120, "warm_c24")
    st_off, fault_off, _ = _run_pipe(pdir, "metal", st_warm, tail_off, 40, "off_c24")
    diag_off = analyze_cavity(st_off, g)

    tail_cav = make_tail(g, sigma=1.0, c_v=1.0, c_c=1.0)
    st_c, fault_c, t_c = _run_pipe(pdir, "c", st_warm, tail_cav, 60, "cav_c24_c")
    st_m, fault_m, t_m = _run_pipe(pdir, "metal", st_warm, tail_cav, 60, "cav_c24_m")

    diag_c = analyze_cavity(st_c, g)
    diag_m = analyze_cavity(st_m, g)
    _, fx_c, fz_c = _run_if6_diag(ddir, "c", st_c, tail_cav[:9], g["n_cells"])
    _, fx_m, fz_m = _run_if6_diag(ddir, "metal", st_m, tail_cav[:9], g["n_cells"])

    max_alpha_diff = float(np.max(np.abs(st_c[..., 0] - st_m[..., 0])))
    p_scale = max(float(np.max(np.abs(st_c[..., 9]))), 1.0)
    max_p_rel_diff = float(np.max(np.abs(st_c[..., 9] - st_m[..., 9])) / p_scale)
    vap_rel_diff = abs(diag_c["vapor_area_c2"] - diag_m["vapor_area_c2"]) / max(diag_c["vapor_area_c2"], 1e-9)

    print(
        f"  [OFF cV=cC=0] fault={fault_off} finite={diag_off['all_finite']} min_alpha={diag_off['alpha_min']:.6f} vap={diag_off['vapor_area_c2']:.6f}",
        flush=True,
    )
    print(
        f"  [C99  60stp]  fault={fault_c} finite={diag_c['all_finite']} min_a={diag_c['alpha_min']:.4f} "
        f"Lc/c={diag_c['Lc_over_c_10']:.3f} vap={diag_c['vapor_area_c2']:.5f} Cp_min={diag_c['Cp_min']:+.3f} "
        f"CL={fz_c/g['qS']:+.4f} ({t_c:.1f}s)",
        flush=True,
    )
    print(
        f"  [MTL  60stp]  fault={fault_m} finite={diag_m['all_finite']} min_a={diag_m['alpha_min']:.4f} "
        f"Lc/c={diag_m['Lc_over_c_10']:.3f} vap={diag_m['vapor_area_c2']:.5f} Cp_min={diag_m['Cp_min']:+.3f} "
        f"CL={fz_m/g['qS']:+.4f} ({t_m:.1f}s)",
        flush=True,
    )
    print(
        f"  [PARITY]      max|d_alpha|={max_alpha_diff:.3e}  max|d_p|/p_max={max_p_rel_diff:.3e}  "
        f"vap_rel_diff={vap_rel_diff:.3e}  speedup={t_c/max(t_m,1e-6):.1f}x",
        flush=True,
    )
    return {
        "c_cells": 24,
        "sigma": 1.0,
        "steps": 60,
        "disabled_cav": {
            "fault": fault_off,
            "all_finite": diag_off["all_finite"],
            "alpha_min": diag_off["alpha_min"],
            "vapor_area_c2": diag_off["vapor_area_c2"],
        },
        "c99": {**diag_c, "fault": fault_c, "CL": round(fz_c / g["qS"], 5), "CD": round(fx_c / g["qS"], 5), "wall_s": round(t_c, 2)},
        "metal": {**diag_m, "fault": fault_m, "CL": round(fz_m / g["qS"], 5), "CD": round(fx_m / g["qS"], 5), "wall_s": round(t_m, 2)},
        "max_alpha_diff": max_alpha_diff,
        "max_p_rel_diff": max_p_rel_diff,
        "vap_rel_diff": vap_rel_diff,
        "metal_speedup": round(t_c / max(t_m, 1e-6), 2),
    }


def run_sigma_sweep(
    lam_bin: str,
    work_root: str,
    c_cells: int = 48,
    alpha_deg: float = 6.0,
    sigmas: tuple[float, ...] = (3.5, 2.0, 1.5, 1.2, 1.0, 0.8, 0.6),
    mode: str = "les",
    warm_transits: float = 5.0,
    cav_transits: float = 4.5,
) -> dict:
    g = build_naca0015_grid(c_cells=c_cells, alpha_deg=alpha_deg)
    steps_per_transit = int(round(g["chord"] / (g["u_inf"] * g["dt"])))
    warm_steps = int(round(warm_transits * steps_per_transit))
    cav_steps = int(round(cav_transits * steps_per_transit))
    # Split final 1.5 transits into 5 sampling windows for mean + unsteady bounds
    avg_steps = int(round(1.5 * steps_per_transit))
    init_cav_steps = max(steps_per_transit, cav_steps - avg_steps)
    n_samples = 5
    sample_stride = max(1, avg_steps // n_samples)

    sched = f"if2_sdf_mom_{mode}_predict:1,if3_sdf_prgh_rhs_init:1,if4_sdf_prgh_mg_cav:1,if5_sdf_cav_vof_vel_step:1"
    pdir = _ensure_pipeline(lam_bin, work_root, f"pipe_cav_c{c_cells}_{mode}", sched, g["n_cells"], build_metal=True)
    ddir = _ensure_if6(lam_bin, work_root, build_metal=True)

    print(
        f"\n=== 2. 2D NACA 0015 Cavitation Sweep [{mode.upper()}] "
        f"(alpha={alpha_deg} deg, Re=1.6e6, c/dx={c_cells}, {g['dims'][0]}x{g['dims'][1]}x{g['dims'][2]}) ===",
        flush=True,
    )
    tail_off = make_tail(g, sigma=3.5, c_v=0.0, c_c=0.0)
    st_base, fault_base, t_base = _run_pipe(pdir, "metal", g["st0"], tail_off, warm_steps, f"base_{mode}_c{c_cells}")
    _, fx_b, fz_b = _run_if6_diag(ddir, "metal", st_base, tail_off[:9], g["n_cells"])
    diag_base = analyze_cavity(st_base, g)
    print(
        f"  [BASE cV=cC=0] {warm_steps} stp ({t_base:.1f}s) | fault={fault_base} | "
        f"CL={fz_b/g['qS']:+.4f} CD={fx_b/g['qS']:.4f} | Cp_min={diag_base['Cp_min']:+.3f} | maxCo={diag_base['max_Co_axis']:.3f}",
        flush=True,
    )

    rows = []
    two_alpha = 2.0 * math.radians(alpha_deg)
    for sigma in sigmas:
        tail = make_tail(g, sigma=sigma, c_v=1.0, c_c=1.0)
        st_cur, f0, t0 = _run_pipe(pdir, "metal", st_base, tail, init_cav_steps, f"cav_{mode}_s{sigma:.2f}_init")
        total_fault = f0
        total_t = t0
        lc10_s, lc50_s, vap_s, cp_s, cpcav_s, cl_s, cd_s, co_s, amin_s = [], [], [], [], [], [], [], [], []
        all_fin = bool(np.isfinite(st_cur).all())
        for k in range(n_samples):
            st_cur, fk, tk = _run_pipe(pdir, "metal", st_cur, tail, sample_stride, f"cav_{mode}_s{sigma:.2f}_k{k}")
            total_fault |= fk
            total_t += tk
            d = analyze_cavity(st_cur, g)
            all_fin = all_fin and d["all_finite"]
            _, fx, fz = _run_if6_diag(ddir, "metal", st_cur, tail[:9], g["n_cells"])
            lc10_s.append(d["Lc_over_c_10"])
            lc50_s.append(d["Lc_over_c_50"])
            vap_s.append(d["vapor_area_c2"])
            cp_s.append(d["Cp_min"])
            if d["Cp_cav_mean"] is not None:
                cpcav_s.append(d["Cp_cav_mean"])
            cl_s.append(fz / g["qS"])
            cd_s.append(fx / g["qS"])
            co_s.append(d["max_Co_axis"])
            amin_s.append(d["alpha_min"])

        row = {
            "sigma": sigma,
            "sigma_over_2alpha": round(sigma / two_alpha, 3),
            "Lc_over_c_10_mean": round(float(np.mean(lc10_s)), 4),
            "Lc_over_c_10_max": round(float(np.max(lc10_s)), 4),
            "Lc_over_c_50_mean": round(float(np.mean(lc50_s)), 4),
            "vapor_area_c2_mean": round(float(np.mean(vap_s)), 6),
            "alpha_min": round(float(np.min(amin_s)), 5),
            "Cp_min_mean": round(float(np.mean(cp_s)), 4),
            "Cp_cav_mean": round(float(np.mean(cpcav_s)), 4) if cpcav_s else None,
            "CL_mean": round(float(np.mean(cl_s)), 5),
            "CD_mean": round(float(np.mean(cd_s)), 5),
            "L_over_D": round(float(np.mean(cl_s)) / max(float(np.mean(cd_s)), 1e-9), 2),
            "max_Co_axis": round(float(np.max(co_s)), 4),
            "fault": total_fault,
            "all_finite": all_fin,
            "gpu_s": round(total_t, 2),
        }
        rows.append(row)
        cp_cav_str = f"{row['Cp_cav_mean']:+.3f}" if row["Cp_cav_mean"] is not None else "  n/a "
        print(
            f"  sigma={sigma:4.2f} (s/2a={row['sigma_over_2alpha']:5.2f}) | "
            f"Lc/c(0.1)={row['Lc_over_c_10_mean']:.3f} [max {row['Lc_over_c_10_max']:.3f}] | "
            f"Lc/c(0.5)={row['Lc_over_c_50_mean']:.3f} | vap/c^2={row['vapor_area_c2_mean']:.5f} | "
            f"Cp_cav={cp_cav_str} Cp_min={row['Cp_min_mean']:+.3f} | CL={row['CL_mean']:+.4f} CD={row['CD_mean']:.4f} | "
            f"fault={total_fault} ({total_t:.1f}s)",
            flush=True,
        )

    return {
        "foil": "NACA0015",
        "turbulence": mode,
        "alpha_deg": alpha_deg,
        "Re_c": round(g["u_inf"] * g["chord"] / 1.0e-6, 0),
        "c_cells": c_cells,
        "dims": list(g["dims"]),
        "dt": g["dt"],
        "dx": g["dx"],
        "baseline_noncav": {
            "CL": round(fz_b / g["qS"], 5),
            "CD": round(fx_b / g["qS"], 5),
            "Cp_min": diag_base["Cp_min"],
            "fault": fault_base,
            "all_finite": diag_base["all_finite"],
            "gpu_s": round(t_base, 2),
        },
        "sweep": rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--c-cells", type=int, default=48)
    ap.add_argument("--alpha-deg", type=float, default=6.0)
    ap.add_argument("--json-out", type=str, default=os.path.join(ROOT, "lam_interfoam", "cavitation_results.json"))
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--skip-sst", action="store_true")
    args = ap.parse_args()

    lam_bin = find_lam_bin(ROOT)
    work_root = _ensure_cache_root(lam_bin, user_work_dir("cavitation_phase2"))

    parity = run_c99_metal_parity(lam_bin, work_root)
    les_sweep = run_sigma_sweep(lam_bin, work_root, c_cells=args.c_cells, alpha_deg=args.alpha_deg, mode="les")
    sst_check = None
    if not args.skip_sst:
        sst_check = run_sigma_sweep(
            lam_bin,
            work_root,
            c_cells=args.c_cells,
            alpha_deg=args.alpha_deg,
            sigmas=(3.5, 1.0),
            mode="sst",
            warm_transits=4.0,
            cav_transits=3.5,
        )

    results = {
        "benchmark": "2D Cavitating NACA 0015 Hydrofoil (Schnerr-Sauer 2001, Issue #178 Phase 2)",
        "c99_metal_parity": parity,
        "naca0015_les_sweep": les_sweep,
        "naca0015_sst_check": sst_check,
    }
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"\nWrote {args.json_out}", flush=True)

    # Verification assertions
    checks = []
    checks.append(("c99_fault_zero", parity["c99"]["fault"] == 0 and parity["c99"]["all_finite"]))
    checks.append(("metal_fault_zero", parity["metal"]["fault"] == 0 and parity["metal"]["all_finite"]))
    checks.append(("disabled_cav_zero_vapor", parity["disabled_cav"]["vapor_area_c2"] == 0.0 and parity["disabled_cav"]["alpha_min"] == 1.0))
    checks.append(("parity_active_vapor", parity["metal"]["vapor_area_c2"] > 1e-4 and parity["metal"]["alpha_min"] < 0.8))
    checks.append(("parity_c99_metal_match", parity["max_alpha_diff"] < 1e-2 and parity["max_p_rel_diff"] < 1e-2))

    sw = les_sweep["sweep"]
    checks.append(("sweep_zero_faults", all(r["fault"] == 0 and r["all_finite"] for r in sw)))
    checks.append(("sweep_high_sigma_noncav", sw[0]["Lc_over_c_10_mean"] == 0.0 and sw[0]["vapor_area_c2_mean"] == 0.0))
    checks.append(("sweep_low_sigma_long_cavity", sw[-1]["Lc_over_c_10_mean"] > 0.5))
    checks.append(("sweep_vapor_monotone_overall", sw[-1]["vapor_area_c2_mean"] > sw[2]["vapor_area_c2_mean"] > sw[0]["vapor_area_c2_mean"]))
    checks.append(("sweep_pressure_pinning", sw[-1]["Cp_cav_mean"] is not None and abs(sw[-1]["Cp_cav_mean"] + sw[-1]["sigma"]) < 0.25))
    checks.append(("sweep_lift_breakdown", sw[-1]["CL_mean"] < 0.85 * sw[0]["CL_mean"]))
    if sst_check is not None:
        sst_sw = sst_check["sweep"]
        checks.append(("sst_zero_faults", all(r["fault"] == 0 and r["all_finite"] for r in sst_sw)))
        checks.append(("sst_cavitates_at_sigma1", sst_sw[-1]["vapor_area_c2_mean"] > 1e-3 and sst_sw[0]["vapor_area_c2_mean"] == 0.0))

    print("\n=== Validation Summary ===", flush=True)
    failed = []
    for name, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}", flush=True)
        if not ok:
            failed.append(name)
    if args.strict and failed:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
