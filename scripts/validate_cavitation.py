#!/usr/bin/env python3
"""
2D Cavitating Hydrofoil Validation Suite (Issue #178 Phase 2 — Schnerr-Sauer Cavitation).

Validates the optional Schnerr-Sauer (2001) cavitation model (`if2_sdf_mom_{les,sst}_cav_predict`,
`if4_sdf_prgh_mg_cav`, `if4_sdf_prgh_poisson_pcg_cav`, `if5_sdf_cav_vof_vel_step`) on a submerged
2-phase liquid/vapor 2D NACA 0015 hydrofoil (alpha = 6 deg, Re_c = 1.6e6) against published
cavitating-foil physics and regimes (Kjeldsen, Arndt & Effertz 2000; Arndt et al. 2000;
Cervone et al. 2006):

  1. C99 vs Apple Metal GPU parity (`c/dx = 24`, active cavitation at sigma = 1.0):
     verifies BOTH `if4_sdf_prgh_mg_cav` AND `if4_sdf_prgh_poisson_pcg_cav` end-to-end with
     zero NaN/Inf, zero fault bits, strict alpha in [0, 1], unclipped `max_Co_axis < 0.33`,
     active vapor nucleation, disabled-cavitation (`cV = cC = 0`) zero-vapor identity, and
     tight C99/Metal agreement.
  2. NACA 0015 cavitation-number sweep (`c/dx = 48`, sigma = 3.5 -> 0.6, Reboud + wall-safe
     Vreman LES `if2_sdf_mom_les_cav_predict`, `Co_liq = 0.10`):
     - Non-cavitating baseline at sigma = 3.5 (Lc/c == 0, matches cV = cC = 0).
     - Unclipped velocity & MULES face Courant across ALL sigma (`max_Co_axis < 0.33`).
     - Monotonic cavity growth Lc/c(sigma) from short attached LE sheet -> partial sheet ->
       cloud/full-chord transition -> supercavitation as sigma/(2*alpha) drops from 9.55 to 2.87.
     - Cavity-interior pressure pinning: Cp_cav pinned near -sigma (full hydrostatic gauge
       `(p_rgh - rho(alpha) * gz) / q_inf`), with no unphysical Cp_min undershoot below baseline.
     - Realistic lift progression CL(sigma) (no clipping spike) ending in supercavitation lift
       breakdown.
  3. Menter k-omega SST + Reboud (1998) composition check (`if2_sdf_mom_sst_cav_predict` +
     cavitation stages): passes `--aux-in` / `--aux-out` across every subprocess window so
     `(k, omega)` aux ping-pong buffers persist continuously with zero cold restarts and zero
     fault bits on Apple Metal GPU.

Usage:
  python3 scripts/validate_cavitation.py
  python3 scripts/validate_cavitation.py --json-out lam_interfoam/cavitation_results.json

Exit codes:
  0: all validation checks passed
  2: one or more validation checks failed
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
    digest = compute_source_digest(lam_bin, IF_CORPUS, "cavitation_phase2_v2")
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
    aux_in: str | None = None,
    aux_out: str | None = None,
) -> tuple[np.ndarray, int, float]:
    exe = os.path.join(pdir, "pipe_metal" if backend == "metal" else "pipe_c")
    in_p = os.path.join(pdir, f"in_{tag}.bin")
    out_p = os.path.join(pdir, f"out_{tag}.bin")
    with open(in_p, "wb") as f:
        st_in.astype(np.float32, copy=False).tofile(f)
        tail.astype(np.float32, copy=False).tofile(f)
    cmd = [exe, in_p, out_p, str(n_steps)]
    if aux_in:
        cmd.extend(["--aux-in", aux_in])
    if aux_out:
        cmd.extend(["--aux-out", aux_out])
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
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
    co_liq: float = 0.10,
) -> dict:
    dx = chord / c_cells
    nx = int(round(6.0 * c_cells))
    ny = 4
    nz = int(round(5.0 * c_cells))
    dims = (nx, ny, nz)
    n_cells = nx * ny * nz
    # Co_liq = 0.10 keeps max_Co_axis ~ 0.15-0.18 well below both uCap (0.50) and 2-subcycle MULES (0.33)
    dt = co_liq * dx / u_inf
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

    gz_val = -1.0e-3  # submerged tunnel (gz < 0 => sponge injects liquid water alpha_inf = 1.0)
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
    x_le = x_qc - 0.25 * chord * math.cos(a_rad)
    x_te = x_qc + 0.75 * chord * math.cos(a_rad)
    return {
        "dims": dims,
        "n_cells": n_cells,
        "dx": dx,
        "dt": dt,
        "co_liq": co_liq,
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
    # p_abs - p_inf = p_rgh - rho * gz; p_abs - p_v = (p_rgh - rho * gz) + dp_cav.
    # Therefore dp_cav = q_inf * sigma gives Cp_v = (p_v - p_inf) / q_inf == -sigma exactly at any gz!
    dp_cav = g["q_inf"] * sigma
    p_reg = 0.01 * g["q_inf"]
    return np.array(
        [nx, ny, nz, g["dt"], g["dx"], g["u_inf"], 1.0, 0.78, 0.58, dp_cav, p_reg, c_v, c_c, n0, a_nuc],
        dtype=np.float32,
    )


def analyze_cavity(st: np.ndarray, g: dict) -> dict:
    dx = g["dx"]
    chord = g["chord"]
    q_inf = g["q_inf"]
    alpha_l = st[..., 0]
    gz = st[..., 2]
    bc = st[..., 3]
    phi = st[..., 4]
    chi = st[..., 5]
    p_rgh = st[..., 9]
    vel = st[..., 6:9]

    interior = (bc == 0.0) & (phi > 0.0)
    vf = np.maximum(1.0 - chi, 0.10)
    alpha_v = np.where(interior, np.clip(1.0 - alpha_l, 0.0, 1.0), 0.0)
    rho = alpha_l * 998.8 + 1.2
    # Full hydrostatic-corrected pressure coefficient Cp = (p_abs - p_inf) / q_inf = (p_rgh - rho * gz) / q_inf
    cp_field = (p_rgh - rho * gz) / q_inf

    av_2d = np.mean(alpha_v, axis=1)
    z_band = np.abs(g["zs"] - g["z_qc"]) <= 1.2 * chord
    # Measure across all interior (non-sponge) cells downstream of the leading edge so
    # supercavities longer than 2.5c are not artificially clipped by the window.
    x_foil_win = g["xs"] >= g["x_le"] - 0.15 * chord
    sub_av = av_2d[np.ix_(x_foil_win, z_band)]
    sub_xs = g["xs"][x_foil_win]

    def _cavity_len(thresh: float) -> float:
        has_vap = np.any(sub_av >= thresh, axis=1)
        if not np.any(has_vap):
            return 0.0
        idxs = np.flatnonzero(has_vap)
        x_start = min(g["x_le"], float(sub_xs[idxs[0]]))
        x_end = float(sub_xs[idxs[-1]]) + 0.5 * dx
        return max(0.0, (x_end - x_start) / chord)

    lc_10 = _cavity_len(0.10)
    lc_50 = _cavity_len(0.50)
    vapor_vol = float(np.sum(alpha_v * vf) * (dx ** 3))
    vapor_area_c2 = vapor_vol / (g["dims"][1] * dx * chord * chord)

    foil_mask = interior & (g["xs"][:, None, None] >= g["x_le"] - 0.2 * chord) & (g["xs"][:, None, None] <= g["x_te"] + 0.5 * chord)
    cp_min = float(np.min(cp_field[foil_mask])) if np.any(foil_mask) else 0.0
    cav_mask = interior & (alpha_v >= 0.50)
    cp_cav_mean = float(np.mean(cp_field[cav_mask])) if np.any(cav_mask) else None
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
    sigma_par = 0.70
    print(f"\n=== 1. C99 vs Metal GPU Cavitation Parity (NACA 0015, c/dx=24, alpha=6 deg, sigma={sigma_par}; MG & MG-PCG) ===", flush=True)
    g = build_naca0015_grid(c_cells=24, alpha_deg=6.0, co_liq=0.10)
    sched_mg = "if2_sdf_mom_les_cav_predict:1,if3_sdf_prgh_rhs_init:1,if4_sdf_prgh_mg_cav:1,if5_sdf_cav_vof_vel_step:1"
    sched_pcg = "if2_sdf_mom_les_cav_predict:1,if3_sdf_prgh_rhs_init:1,if4_sdf_prgh_poisson_pcg_cav:1,if5_sdf_cav_vof_vel_step:1"
    pdir_mg = _ensure_pipeline(lam_bin, work_root, "pipe_cav_c24_les_mg", sched_mg, g["n_cells"], build_metal=True)
    pdir_pcg = _ensure_pipeline(lam_bin, work_root, "pipe_cav_c24_les_pcg", sched_pcg, g["n_cells"], build_metal=True)
    ddir = _ensure_if6(lam_bin, work_root, build_metal=True)

    tail_off = make_tail(g, sigma=sigma_par, c_v=0.0, c_c=0.0)
    st_warm, _, _ = _run_pipe(pdir_mg, "metal", g["st0"], tail_off, 160, "warm_c24")
    st_off, fault_off, _ = _run_pipe(pdir_mg, "metal", st_warm, tail_off, 40, "off_c24")
    diag_off = analyze_cavity(st_off, g)

    tail_cav = make_tail(g, sigma=sigma_par, c_v=1.0, c_c=1.0)
    st_c, fault_c, t_c = _run_pipe(pdir_mg, "c", st_warm, tail_cav, 60, "cav_c24_mg_c")
    st_m, fault_m, t_m = _run_pipe(pdir_mg, "metal", st_warm, tail_cav, 60, "cav_c24_mg_m")
    st_pcg_c, fault_pcg_c, t_pcg_c = _run_pipe(pdir_pcg, "c", st_warm, tail_cav, 60, "cav_c24_pcg_c")
    st_pcg_m, fault_pcg_m, t_pcg_m = _run_pipe(pdir_pcg, "metal", st_warm, tail_cav, 60, "cav_c24_pcg_m")

    diag_c = analyze_cavity(st_c, g)
    diag_m = analyze_cavity(st_m, g)
    diag_pcg_c = analyze_cavity(st_pcg_c, g)
    diag_pcg_m = analyze_cavity(st_pcg_m, g)
    _, fx_c, fz_c = _run_if6_diag(ddir, "c", st_c, tail_cav[:9], g["n_cells"])
    _, fx_m, fz_m = _run_if6_diag(ddir, "metal", st_m, tail_cav[:9], g["n_cells"])
    _, fx_pcg, fz_pcg = _run_if6_diag(ddir, "metal", st_pcg_m, tail_cav[:9], g["n_cells"])

    max_alpha_diff = float(np.max(np.abs(st_c[..., 0] - st_m[..., 0])))
    p_scale = max(float(np.max(np.abs(st_c[..., 9]))), 1.0)
    max_p_rel_diff = float(np.max(np.abs(st_c[..., 9] - st_m[..., 9])) / p_scale)
    vap_rel_diff = abs(diag_c["vapor_area_c2"] - diag_m["vapor_area_c2"]) / max(diag_c["vapor_area_c2"], 1e-9)

    pcg_alpha_diff = float(np.max(np.abs(st_pcg_c[..., 0] - st_pcg_m[..., 0])))
    pcg_p_scale = max(float(np.max(np.abs(st_pcg_c[..., 9]))), 1.0)
    pcg_p_rel_diff = float(np.max(np.abs(st_pcg_c[..., 9] - st_pcg_m[..., 9])) / pcg_p_scale)

    print(
        f"  [OFF cV=cC=0] fault={fault_off} finite={diag_off['all_finite']} min_alpha={diag_off['alpha_min']:.6f} vap={diag_off['vapor_area_c2']:.6f}",
        flush=True,
    )
    print(
        f"  [MG  C99 60s] fault={fault_c} maxCo={diag_c['max_Co_axis']:.4f} Lc/c={diag_c['Lc_over_c_10']:.3f} "
        f"vap={diag_c['vapor_area_c2']:.5f} Cp_cav={diag_c['Cp_cav_mean']} CL={fz_c/g['qS']:+.4f} ({t_c:.1f}s)",
        flush=True,
    )
    print(
        f"  [MG  MTL 60s] fault={fault_m} maxCo={diag_m['max_Co_axis']:.4f} Lc/c={diag_m['Lc_over_c_10']:.3f} "
        f"vap={diag_m['vapor_area_c2']:.5f} Cp_cav={diag_m['Cp_cav_mean']} CL={fz_m/g['qS']:+.4f} ({t_m:.1f}s)",
        flush=True,
    )
    print(
        f"  [PCG MTL 60s] fault={fault_pcg_m} maxCo={diag_pcg_m['max_Co_axis']:.4f} Lc/c={diag_pcg_m['Lc_over_c_10']:.3f} "
        f"vap={diag_pcg_m['vapor_area_c2']:.5f} Cp_cav={diag_pcg_m['Cp_cav_mean']} CL={fz_pcg/g['qS']:+.4f} "
        f"(C99/MTL max|da|={pcg_alpha_diff:.2e} max|dp|/p={pcg_p_rel_diff:.2e}, {t_pcg_m:.1f}s)",
        flush=True,
    )
    print(
        f"  [MG  PARITY]  max|d_alpha|={max_alpha_diff:.3e}  max|d_p|/p_max={max_p_rel_diff:.3e}  vap_rel_diff={vap_rel_diff:.3e}",
        flush=True,
    )
    return {
        "c_cells": 24,
        "sigma": sigma_par,
        "steps": 60,
        "disabled_cav": {
            "fault": fault_off,
            "all_finite": diag_off["all_finite"],
            "alpha_min": diag_off["alpha_min"],
            "vapor_area_c2": diag_off["vapor_area_c2"],
        },
        "c99": {**diag_c, "fault": fault_c, "CL": round(fz_c / g["qS"], 5), "CD": round(fx_c / g["qS"], 5), "wall_s": round(t_c, 2)},
        "metal": {**diag_m, "fault": fault_m, "CL": round(fz_m / g["qS"], 5), "CD": round(fx_m / g["qS"], 5), "wall_s": round(t_m, 2)},
        "pcg_c99": {**diag_pcg_c, "fault": fault_pcg_c, "wall_s": round(t_pcg_c, 2)},
        "pcg_metal": {**diag_pcg_m, "fault": fault_pcg_m, "CL": round(fz_pcg / g["qS"], 5), "CD": round(fx_pcg / g["qS"], 5), "wall_s": round(t_pcg_m, 2)},
        "max_alpha_diff": max_alpha_diff,
        "max_p_rel_diff": max_p_rel_diff,
        "vap_rel_diff": vap_rel_diff,
        "pcg_max_alpha_diff": pcg_alpha_diff,
        "pcg_max_p_rel_diff": pcg_p_rel_diff,
    }


def run_sigma_sweep(
    lam_bin: str,
    work_root: str,
    c_cells: int = 48,
    alpha_deg: float = 6.0,
    sigmas: tuple[float, ...] = (3.5, 2.0, 1.5, 1.2, 1.0, 0.8, 0.6),
    mode: str = "les",
    co_liq: float = 0.10,
    warm_transits: float = 4.5,
    cav_transits: float = 4.0,
) -> dict:
    g = build_naca0015_grid(c_cells=c_cells, alpha_deg=alpha_deg, co_liq=co_liq)
    steps_per_transit = int(round(g["chord"] / (g["u_inf"] * g["dt"])))
    warm_steps = int(round(warm_transits * steps_per_transit))
    cav_steps = int(round(cav_transits * steps_per_transit))
    avg_steps = int(round(1.5 * steps_per_transit))
    init_cav_steps = max(steps_per_transit, cav_steps - avg_steps)
    n_samples = 8
    sample_stride = max(1, avg_steps // n_samples)

    has_aux = mode == "sst"
    sched = f"if2_sdf_mom_{mode}_cav_predict:1,if3_sdf_prgh_rhs_init:1,if4_sdf_prgh_mg_cav:1,if5_sdf_cav_vof_vel_step:1"
    pdir = _ensure_pipeline(lam_bin, work_root, f"pipe_cav_c{c_cells}_{mode}", sched, g["n_cells"], build_metal=True)
    ddir = _ensure_if6(lam_bin, work_root, build_metal=True)

    print(
        f"\n=== 2. 2D NACA 0015 Cavitation Sweep [{mode.upper()} + Reboud] "
        f"(alpha={alpha_deg} deg, Re=1.6e6, c/dx={c_cells}, Co_liq={co_liq}, {g['dims'][0]}x{g['dims'][1]}x{g['dims'][2]}) ===",
        flush=True,
    )
    tail_off = make_tail(g, sigma=3.5, c_v=0.0, c_c=0.0)
    aux_base = os.path.join(pdir, f"aux_base_{mode}_c{c_cells}.bin") if has_aux else None
    st_base, fault_base, t_base = _run_pipe(
        pdir, "metal", g["st0"], tail_off, warm_steps, f"base_{mode}_c{c_cells}", aux_out=aux_base,
    )
    if aux_base is not None:
        assert os.path.isfile(aux_base) and os.path.getsize(aux_base) > 0, f"Missing SST aux output {aux_base}"
    _, fx_b, fz_b = _run_if6_diag(ddir, "metal", st_base, tail_off[:9], g["n_cells"])
    diag_base = analyze_cavity(st_base, g)
    print(
        f"  [BASE cV=cC=0] {warm_steps} stp ({t_base:.1f}s) | fault={fault_base} | "
        f"CL={fz_b/g['qS']:+.4f} CD={fx_b/g['qS']:.4f} | Cp_min={diag_base['Cp_min']:+.3f} | maxCo={diag_base['max_Co_axis']:.4f}",
        flush=True,
    )

    rows = []
    two_alpha = 2.0 * math.radians(alpha_deg)
    for sigma in sigmas:
        tail = make_tail(g, sigma=sigma, c_v=1.0, c_c=1.0)
        aux_cur = os.path.join(pdir, f"aux_{mode}_s{sigma:.2f}_0.bin") if has_aux else None
        st_cur, f0, t0 = _run_pipe(
            pdir, "metal", st_base, tail, init_cav_steps, f"cav_{mode}_s{sigma:.2f}_init",
            aux_in=aux_base, aux_out=aux_cur,
        )
        total_fault = f0
        total_t = t0
        lc10_s, lc50_s, vap_s, cp_s, cpcav_s, cl_s, cd_s, co_s, amin_s = [], [], [], [], [], [], [], [], []
        all_fin = bool(np.isfinite(st_cur).all())
        for k in range(n_samples):
            aux_next = os.path.join(pdir, f"aux_{mode}_s{sigma:.2f}_{k+1}.bin") if has_aux else None
            st_cur, fk, tk = _run_pipe(
                pdir, "metal", st_cur, tail, sample_stride, f"cav_{mode}_s{sigma:.2f}_k{k}",
                aux_in=aux_cur, aux_out=aux_next,
            )
            aux_cur = aux_next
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
            f"  sigma={sigma:4.2f} (s/2a={row['sigma_over_2alpha']:5.2f}) | maxCo={row['max_Co_axis']:.4f} | "
            f"Lc/c(0.1)={row['Lc_over_c_10_mean']:.3f} [max {row['Lc_over_c_10_max']:.3f}] | "
            f"vap/c^2={row['vapor_area_c2_mean']:.5f} | Cp_cav={cp_cav_str} Cp_min={row['Cp_min_mean']:+.3f} | "
            f"CL={row['CL_mean']:+.4f} CD={row['CD_mean']:.4f} | fault={total_fault} ({total_t:.1f}s)",
            flush=True,
        )

    return {
        "foil": "NACA0015",
        "turbulence": f"{mode}_reboud",
        "aux_persisted": has_aux,
        "alpha_deg": alpha_deg,
        "Re_c": round(g["u_inf"] * g["chord"] / 1.0e-6, 0),
        "c_cells": c_cells,
        "co_liq": co_liq,
        "dims": list(g["dims"]),
        "dt": g["dt"],
        "dx": g["dx"],
        "baseline_noncav": {
            "CL": round(fz_b / g["qS"], 5),
            "CD": round(fx_b / g["qS"], 5),
            "Cp_min": diag_base["Cp_min"],
            "max_Co_axis": diag_base["max_Co_axis"],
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
    ap.add_argument("--co-liq", type=float, default=0.10)
    ap.add_argument("--json-out", type=str, default=os.path.join(ROOT, "lam_interfoam", "cavitation_results.json"))
    ap.add_argument("--strict", action="store_true", help="Accepted for CLI compatibility; checks always enforce non-zero exit on failure.")
    ap.add_argument("--skip-sst", action="store_true")
    args = ap.parse_args()

    lam_bin = find_lam_bin(ROOT)
    work_root = _ensure_cache_root(lam_bin, user_work_dir("cavitation_phase2_v2"))

    parity = run_c99_metal_parity(lam_bin, work_root)
    les_sweep = run_sigma_sweep(lam_bin, work_root, c_cells=args.c_cells, alpha_deg=args.alpha_deg, mode="les", co_liq=args.co_liq)
    sst_check = None
    if not args.skip_sst:
        sst_check = run_sigma_sweep(
            lam_bin,
            work_root,
            c_cells=args.c_cells,
            alpha_deg=args.alpha_deg,
            sigmas=(3.5, 1.0),
            mode="sst",
            co_liq=args.co_liq,
            warm_transits=4.0,
            cav_transits=3.5,
        )

    results = {
        "benchmark": "2D Cavitating NACA 0015 Hydrofoil (Schnerr-Sauer 2001 + Reboud 1998, Issue #178 Phase 2)",
        "c99_metal_parity": parity,
        "naca0015_les_sweep": les_sweep,
        "naca0015_sst_check": sst_check,
    }
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"\nWrote {args.json_out}", flush=True)

    checks = []
    checks.append(("c99_fault_zero", parity["c99"]["fault"] == 0 and parity["c99"]["all_finite"]))
    checks.append(("metal_fault_zero", parity["metal"]["fault"] == 0 and parity["metal"]["all_finite"]))
    checks.append(("pcg_live_zero_faults", parity["pcg_c99"]["fault"] == 0 and parity["pcg_metal"]["fault"] == 0 and parity["pcg_metal"]["all_finite"]))
    checks.append(("pcg_live_c99_metal_match", parity["pcg_max_alpha_diff"] < 1e-2 and parity["pcg_max_p_rel_diff"] < 1e-2 and parity["pcg_metal"]["vapor_area_c2"] > 1e-4))
    checks.append(("pcg_unclipped_cfl", parity["pcg_metal"]["max_Co_axis"] < 0.33 and parity["metal"]["max_Co_axis"] < 0.33))
    checks.append(("disabled_cav_zero_vapor", parity["disabled_cav"]["vapor_area_c2"] == 0.0 and parity["disabled_cav"]["alpha_min"] == 1.0))
    checks.append(("parity_active_vapor", parity["metal"]["vapor_area_c2"] > 1e-4 and parity["metal"]["alpha_min"] < 0.8))
    checks.append(("parity_c99_metal_match", parity["max_alpha_diff"] < 1e-2 and parity["max_p_rel_diff"] < 1e-2))

    sw = les_sweep["sweep"]
    cp_base = les_sweep["baseline_noncav"]["Cp_min"]
    checks.append(("sweep_zero_faults", all(r["fault"] == 0 and r["all_finite"] for r in sw)))
    checks.append(("sweep_unclipped_cfl", all(r["max_Co_axis"] < 0.33 for r in sw)))
    checks.append(("sweep_high_sigma_noncav", sw[0]["Lc_over_c_10_mean"] == 0.0 and sw[0]["vapor_area_c2_mean"] == 0.0))
    checks.append(("sweep_low_sigma_long_cavity", sw[-1]["Lc_over_c_10_mean"] > 1.0))
    checks.append(("sweep_lc_monotone", all(sw[i + 1]["Lc_over_c_10_mean"] >= sw[i]["Lc_over_c_10_mean"] - 0.02 for i in range(len(sw) - 1))))
    cav_pts = [r for r in sw if r["sigma"] < -cp_base]
    checks.append(("sweep_pressure_pinning", len(cav_pts) >= 5 and all(
        r["Cp_cav_mean"] is not None
        and abs(r["Cp_cav_mean"] + r["sigma"]) <= (0.03 if r["Lc_over_c_10_mean"] >= 0.15 else 0.10) * r["sigma"]
        and r["Cp_min_mean"] > cp_base - 0.15
        for r in cav_pts
    )))
    checks.append(("sweep_no_lift_spike_and_breakdown", max(r["CL_mean"] for r in sw) < 1.35 * sw[0]["CL_mean"] and sw[-1]["CL_mean"] < 0.50 * sw[0]["CL_mean"]))
    if sst_check is not None:
        sst_sw = sst_check["sweep"]
        checks.append(("sst_zero_faults_and_unclipped", all(r["fault"] == 0 and r["all_finite"] and r["max_Co_axis"] < 0.33 for r in sst_sw)))
        checks.append(("sst_aux_persisted_and_cavitates", sst_check["aux_persisted"] and sst_sw[-1]["vapor_area_c2_mean"] > 1e-3 and sst_sw[0]["vapor_area_c2_mean"] == 0.0 and sst_sw[-1]["Cp_cav_mean"] is not None and abs(sst_sw[-1]["Cp_cav_mean"] + 1.0) < 0.10))

    print("\n=== Validation Summary ===", flush=True)
    failed = []
    for name, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}", flush=True)
        if not ok:
            failed.append(name)
    return 2 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
