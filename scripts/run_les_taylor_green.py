#!/usr/bin/env python3
"""
Phase 1 Benchmark & DNS Validation Suite (`lam_les/les.lam` vs. `lam_urans/urans.lam`):
3D Taylor-Green Vortex Breakdown & Turbulence Cascade at Re = 1600 (Brachet et al. 1983;
van Rees et al. 2011; NASA HiOCFD Case C3.3).

Compares all four turbulence closures on both 64^3 (262,144 cells) and 128^3 (2,097,152 cells)
periodic lattices on live Apple M1 Metal GPU against 256^3-equivalent float64 spectral DNS
(`scripts/gen_tgv_dns_ref.py` -> `lam_les/tgv_dns_re1600_ref.json`):
  1. `sa_urans`   : `lam_urans/urans.lam` (`@u4_d3q19_sa_urans_step`, Spalart-Allmaras URANS, nu_tilde_0 = 3*nu0)
  2. `hrr_nosgs`  : `lam_les/les.lam` (`@les4_d3q19_les_step`, sigma_hrr = 0.98, c_vreman = 0, c_wale = 0)
  3. `vreman_les` : `lam_les/les.lam` (`@les4_d3q19_les_step`, sigma_hrr = 0.98, c_vreman = 0.036 [C_S = 0.12])
  4. `wale_les`   : `lam_les/les.lam` (`@les4_d3q19_les_step`, sigma_hrr = 0.98, c_wale = 0.105625 [C_w = 0.325])
"""
import argparse
import glob
import hashlib
import json
import math
import os
import re
import struct
import subprocess
import sys
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)
from lam_cli import find_lam_bin
from lam_sim import compile_kernel, compute_corpus_digest

LES_DIR = os.path.join(ROOT, "lam_les")
URANS_DIR = os.path.join(ROOT, "lam_urans")
STDLIB_DIR = os.path.join(ROOT, "stdlib")
DNS_REF_JSON = os.path.join(LES_DIR, "tgv_dns_re1600_ref.json")
OUT_JSON = os.path.join(LES_DIR, "tgv_validation_results.json")

RE_TGV = 1600.0
U0_LBM = 0.08  # Ma = 0.08 * sqrt(3) = 0.1386 (low-Mach incompressible LBM regime)


def parse_sim_line(stdout: str) -> dict:
    m = re.search(
        r"steps=(\d+)\s+cells=(\d+)\s+gpu_ms=([0-9.]+)\s+wall_ms=([0-9.]+)\s+ms_per_step=([0-9.]+)\s+MLUPS=([0-9.]+)",
        stdout,
    )
    if m:
        return {
            "steps": int(m.group(1)),
            "cells": int(m.group(2)),
            "ms": float(m.group(3)),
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
            "ms": float(mc.group(3)),
            "ms_per_step": float(mc.group(4)),
            "mlups": float(mc.group(5)),
        }
    return {"raw": stdout.strip()}


def build_tgv_initial_fields(N: int, u0: float = U0_LBM, re_num: float = RE_TGV):
    """
    Constructs exact Chapman-Enskog consistent D3Q19 initial populations f_i(0) = f_i^eq + (1 - omega_0) * f_i^(1)
    for the 3D Taylor-Green Vortex on an N^3 periodic box [0, 2*pi)^3.
    Returns (f19_flat [N^3, 19], u3_flat [N^3, 3], nu0, L_ref).
    """
    L_ref = N / (2.0 * math.pi)
    nu0 = (u0 * L_ref) / re_num
    omega0 = 1.0 / (0.5 + 3.0 * nu0)
    gam0 = 1.0 - omega0

    idx = np.arange(N, dtype=np.float64)
    x = (2.0 * math.pi * idx) / N
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")

    ux = u0 * np.sin(X) * np.cos(Y) * np.cos(Z)
    uy = -u0 * np.cos(X) * np.sin(Y) * np.cos(Z)
    uz = np.zeros_like(ux)

    # Analytical initial pressure p(0) -> rho = 1 + 3 * p(0)
    p0 = (u0 * u0 / 16.0) * (np.cos(2.0 * X) + np.cos(2.0 * Y)) * (np.cos(2.0 * Z) + 2.0)
    rho = 1.0 + 3.0 * p0

    # Analytical initial strain derivatives d_i u_j (note d/dx_lattice = (1/L_ref) * d/dx_rad)
    inv_L = 1.0 / L_ref
    dux_dx = (u0 * inv_L) * np.cos(X) * np.cos(Y) * np.cos(Z)
    dux_dy = -(u0 * inv_L) * np.sin(X) * np.sin(Y) * np.cos(Z)
    dux_dz = -(u0 * inv_L) * np.sin(X) * np.cos(Y) * np.sin(Z)

    duy_dx = (u0 * inv_L) * np.sin(X) * np.sin(Y) * np.cos(Z)
    duy_dy = -(u0 * inv_L) * np.cos(X) * np.cos(Y) * np.cos(Z)
    duy_dz = (u0 * inv_L) * np.cos(X) * np.sin(Y) * np.sin(Z)

    # Non-equilibrium stress Pi_ab^(1) = -(rho / (3 * omega0)) * (d_a u_b + d_b u_a)
    fac = -rho / (3.0 * omega0)
    pxx = fac * (2.0 * dux_dx)
    pyy = fac * (2.0 * duy_dy)
    pzz = np.zeros_like(pxx)
    pxy = fac * (dux_dy + duy_dx)  # identically 0 at t=0, included for completeness
    pxz = fac * dux_dz
    pyz = fac * duy_dz
    tr3 = (pxx + pyy + pzz) / 3.0

    u2 = ux * ux + uy * uy + uz * uz
    b0 = 1.0 - 1.5 * u2

    def ep(wr, cu, f1_val):
        ev = wr * (b0 + 4.5 * cu * cu) + gam0 * f1_val
        od = 3.0 * wr * cu
        return ev + od, ev - od

    f0 = (1.0 / 3.0) * rho * b0 + gam0 * (-1.5 * tr3)
    w_ax = (1.0 / 18.0) * rho
    w_ed = (1.0 / 36.0) * rho

    fxp, fxm = ep(w_ax, ux, 0.25 * (pxx - tr3))
    fyp, fym = ep(w_ax, uy, 0.25 * (pyy - tr3))
    fzp, fzm = ep(w_ax, uz, 0.25 * (pzz - tr3))

    bxy = pxx + pyy - tr3
    bxz = pxx + pzz - tr3
    byz = pyy + pzz - tr3
    xy_pp, xy_mm = ep(w_ed, ux + uy, 0.125 * (bxy + 2.0 * pxy))
    xy_pm, xy_mp = ep(w_ed, ux - uy, 0.125 * (bxy - 2.0 * pxy))
    xz_pp, xz_mm = ep(w_ed, ux + uz, 0.125 * (bxz + 2.0 * pxz))
    xz_pm, xz_mp = ep(w_ed, ux - uz, 0.125 * (bxz - 2.0 * pxz))
    yz_pp, yz_mm = ep(w_ed, uy + uz, 0.125 * (byz + 2.0 * pyz))
    yz_pm, yz_mp = ep(w_ed, uy - uz, 0.125 * (byz - 2.0 * pyz))

    f19 = np.stack(
        [
            f0,
            fxp, fxm, fyp, fym, fzp, fzm,
            xy_pp, xy_mm, xy_pm, xy_mp,
            xz_pp, xz_mm, xz_pm, xz_mp,
            yz_pp, yz_mm, yz_pm, yz_mp,
        ],
        axis=-1,
    ).astype(np.float32).reshape(-1, 19)

    u3 = np.stack([ux, uy, uz], axis=-1).astype(np.float32).reshape(-1, 3)
    return f19, u3, float(nu0), float(L_ref)


def analyze_snapshot(state_f32: np.ndarray, N: int, stride: int, nu0: float, L_ref: float, is_urans: bool):
    """
    Vectorized extraction of normalized Ek / U0^2, resolved enstrophy E_res * (L/U0)^2,
    molecular dissipation 2*nu*E_res, and mean/max eddy-viscosity ratio nu_t / nu0.
    """
    cells = state_f32.reshape(N, N, N, stride)
    f = cells[..., :19].astype(np.float64)
    rho = np.maximum(np.sum(f, axis=-1), 1e-12)
    ux = ((f[..., 1] - f[..., 2]) + (f[..., 7] - f[..., 8] + f[..., 9] - f[..., 10]) + (f[..., 11] - f[..., 12] + f[..., 13] - f[..., 14])) / rho
    uy = ((f[..., 3] - f[..., 4]) + (f[..., 7] - f[..., 8] - f[..., 9] + f[..., 10]) + (f[..., 15] - f[..., 16] + f[..., 17] - f[..., 18])) / rho
    uz = ((f[..., 5] - f[..., 6]) + (f[..., 11] - f[..., 12] - f[..., 13] + f[..., 14]) + (f[..., 15] - f[..., 16] - f[..., 17] + f[..., 18])) / rho

    ek_norm = float(0.5 * np.mean(rho * (ux * ux + uy * uy + uz * uz)) / (U0_LBM * U0_LBM))

    # Central-difference vorticity curl(u) on periodic lattice:
    duz_dy = 0.5 * (np.roll(uz, -1, axis=1) - np.roll(uz, 1, axis=1))
    duy_dz = 0.5 * (np.roll(uy, -1, axis=2) - np.roll(uy, 1, axis=2))
    dux_dz = 0.5 * (np.roll(ux, -1, axis=2) - np.roll(ux, 1, axis=2))
    duz_dx = 0.5 * (np.roll(uz, -1, axis=0) - np.roll(uz, 1, axis=0))
    duy_dx = 0.5 * (np.roll(uy, -1, axis=0) - np.roll(uy, 1, axis=0))
    dux_dy = 0.5 * (np.roll(ux, -1, axis=1) - np.roll(ux, 1, axis=1))

    wx = duz_dy - duy_dz
    wy = dux_dz - duz_dx
    wz = duy_dx - dux_dy
    scale_t = L_ref / U0_LBM
    enst_norm = float(0.5 * np.mean(wx * wx + wy * wy + wz * wz) * (scale_t * scale_t))
    eps_mol = (2.0 / RE_TGV) * enst_norm

    if is_urans:
        nt = np.maximum(cells[..., 19].astype(np.float64), 0.0)
        chi = nt / nu0
        chi3 = chi * chi * chi
        nu_t = nt * (chi3 / (chi3 + 357.911))
    else:
        nu_t = np.maximum(cells[..., 22].astype(np.float64), 0.0)

    nut_ratio_mean = float(np.mean(nu_t) / nu0)
    nut_ratio_max = float(np.max(nu_t) / nu0)
    return {
        "ek": round(ek_norm, 6),
        "enst_res": round(enst_norm, 4),
        "eps_mol": round(eps_mol, 6),
        "nut_over_nu0_mean": round(nut_ratio_mean, 3),
        "nut_over_nu0_max": round(nut_ratio_max, 2),
    }


def compute_build_digest(lam_bin: str, corpus_path: str, probs_path: str, entry: str, n_cells: int) -> str:
    """Content fingerprint over compiler binary, target corpus/problems, and stdlib/*.lam."""
    h = hashlib.sha256()
    h.update(f"{entry}:{n_cells}\n".encode("utf-8"))
    for path in [lam_bin, corpus_path, probs_path] + sorted(glob.glob(os.path.join(STDLIB_DIR, "*.lam"))):
        h.update(os.path.basename(path).encode("utf-8"))
        with open(path, "rb") as f:
            while True:
                chunk = f.read(1 << 16)
                if not chunk:
                    break
                h.update(chunk)
    return h.hexdigest()[:12]


def compile_cached_target(
    lam_bin: str,
    corpus_path: str,
    probs_path: str,
    entry: str,
    n_cells: int,
    prefix: str,
    required_bins: tuple[str, ...],
) -> str:
    corpus_lay = corpus_path[:-4] + ".lay" if corpus_path.endswith(".lam") else corpus_path
    digest = compute_corpus_digest(lam_bin, corpus_lay, f"{entry}:{n_cells}")
    out_dir = f"/tmp/{prefix}_{digest}"
    stamp_path = os.path.join(out_dir, ".build_stamp")
    have_all = os.path.isfile(stamp_path) and all(
        os.path.isfile(os.path.join(out_dir, b)) and os.access(os.path.join(out_dir, b), os.X_OK)
        for b in required_bins
    )
    if have_all:
        with open(stamp_path, "r", encoding="utf-8") as f:
            if f.read().strip() == digest:
                return out_dir
    build_sim = any(b in ("sim_c", "sim_metal") for b in required_bins)
    compile_kernel(lam_bin, corpus_lay, entry, out_dir, dims=f"N={n_cells}", build_sim=build_sim)
    missing = [b for b in required_bins if not os.path.isfile(os.path.join(out_dir, b))]
    if missing:
        raise RuntimeError(f"lam compile into {out_dir} did not emit expected binaries: {missing}")
    with open(stamp_path, "w", encoding="utf-8") as f:
        f.write(digest + "\n")
    return out_dir


def compile_les_targets(N: int, lam_bin: str):
    n_cells = N * N * N
    corpus = os.path.join(LES_DIR, "les.lay")
    probs = os.path.join(LES_DIR, "problems.json")
    step_dir = compile_cached_target(
        lam_bin, corpus, probs, "les4_d3q19_les_step", n_cells,
        f"lam_tgv_les4_{N}", ("sim_metal", "sim_c"),
    )
    diag_dir = compile_cached_target(
        lam_bin, corpus, probs, "les5_flow_diagnostics", n_cells,
        f"lam_tgv_les5_{N}", ("bench_c",),
    )
    return step_dir, diag_dir


def compile_urans_target(N: int, lam_bin: str):
    n_cells = N * N * N
    return compile_cached_target(
        lam_bin,
        os.path.join(URANS_DIR, "urans.lay"),
        os.path.join(URANS_DIR, "problems.json"),
        "u4_d3q19_sa_urans_step",
        n_cells,
        f"lam_tgv_u4_{N}",
        ("sim_metal", "sim_c"),
    )


def interp_dns(dns_series, t_val: float, key: str) -> float:
    ts = [row["t_star"] for row in dns_series]
    vs = [row[key] for row in dns_series]
    return float(np.interp(t_val, ts, vs))


def run_model_tgv(
    N: int,
    model_key: str,
    step_dir: str,
    diag_dir: str | None,
    f19_init: np.ndarray,
    u3_init: np.ndarray,
    nu0: float,
    L_ref: float,
    dns_series: list[dict],
    sigma_hrr: float = 0.98,
    c_vreman: float = 0.0,
    c_wale: float = 0.0,
    is_urans: bool = False,
    parity_steps: int = 0,
):
    n_cells = N * N * N
    t_conv = L_ref / U0_LBM
    # Step to exact t*_k = 0.5 * k (k = 1..32, t* in [0, 16.0]) carrying cumulative fractional remainder
    # so 64^3 (2,037 steps, t*_end = 15.9986) and 128^3 (4,074 steps, t*_end = 15.9986) cover identical windows:
    n_chunks = 32
    target_steps = [max(chk, int(round((chk * 0.5) * t_conv))) for chk in range(1, n_chunks + 1)]
    total_steps = target_steps[-1]

    work_dir = f"/tmp/lam_tgv_run_{N}_{model_key}"
    os.makedirs(work_dir, exist_ok=True)
    in_bin = os.path.join(work_dir, "in.bin")
    out_bin = os.path.join(work_dir, "out.bin")

    if is_urans:
        stride = 20
        nt0 = np.full((n_cells, 1), 3.0 * nu0, dtype=np.float32)
        state0 = np.concatenate([f19_init, nt0], axis=1).reshape(-1)
        # geom_grid = (bc=0, dw=L_ref) -> 2 floats/cell, tail = (NX, NY, NZ, nu0, 0, 0, 0, 0)
        geom = np.empty((n_cells, 2), dtype=np.float32)
        geom[:, 0] = 0.0
        geom[:, 1] = float(L_ref)
        tail = np.array([N, N, N, nu0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        static_bytes = geom.tobytes() + tail.tobytes()
        logical_bytes_per_cell = (28 + 20) * 4  # 19 f + 7 nu_tilde + 2 geom reads + 20 writes = 192 B
    else:
        stride = 23
        nu_init = np.zeros((n_cells, 1), dtype=np.float32)
        state0 = np.concatenate([f19_init, u3_init, nu_init], axis=1).reshape(-1)
        bc_arr = np.zeros(n_cells, dtype=np.float32)
        tail = np.array(
            [N, N, N, nu0, sigma_hrr, c_vreman, c_wale, 0.0, 0.0, 0.0, 0.0],
            dtype=np.float32,
        )
        static_bytes = bc_arr.tobytes() + tail.tobytes()
        logical_bytes_per_cell = (38 + 23) * 4  # 19 f + 18 neighbor u + 1 bc reads + 23 writes = 244 B

    with open(in_bin, "wb") as f:
        f.write(state0.tobytes())
        f.write(static_bytes)

    parity_max_diff = None
    c_bench = None
    if parity_steps > 0:
        out_c = os.path.join(work_dir, f"out_c_{parity_steps}.bin")
        out_m = os.path.join(work_dir, f"out_m_{parity_steps}.bin")
        rc = subprocess.run(
            [os.path.join(step_dir, "sim_c"), in_bin, out_c, str(parity_steps)],
            capture_output=True, text=True, check=True,
        )
        rm = subprocess.run(
            [os.path.join(step_dir, "sim_metal"), in_bin, out_m, str(parity_steps)],
            capture_output=True, text=True, check=True,
        )
        c_bench = parse_sim_line(rc.stdout)
        arr_c = np.fromfile(out_c, dtype=np.float32)
        arr_m = np.fromfile(out_m, dtype=np.float32)
        parity_max_diff = float(np.max(np.abs(arr_c - arr_m)))
        os.remove(out_c)
        os.remove(out_m)

    # Initial t* = 0 snapshot analysis
    series = []
    snap0 = analyze_snapshot(state0, N, stride, nu0, L_ref, is_urans)
    snap0["step"] = 0
    snap0["t_star"] = 0.0
    series.append(snap0)

    total_gpu_ms = 0.0
    cur_state = state0
    prev_step = 0
    for step_now in target_steps:
        chunk_steps = step_now - prev_step
        prev_step = step_now
        with open(in_bin, "wb") as f:
            f.write(cur_state.tobytes())
            f.write(static_bytes)
        res = subprocess.run(
            [os.path.join(step_dir, "sim_metal"), in_bin, out_bin, str(chunk_steps)],
            capture_output=True, text=True, check=True,
        )
        info = parse_sim_line(res.stdout)
        total_gpu_ms += info.get("ms", 0.0)
        cur_state = np.fromfile(out_bin, dtype=np.float32)
        t_star = step_now / t_conv
        snap = analyze_snapshot(cur_state, N, stride, nu0, L_ref, is_urans)
        snap["step"] = step_now
        snap["t_star"] = round(t_star, 4)
        series.append(snap)

    # Cross-check final snapshot via @les5_flow_diagnostics compiled C99 reduction
    les5_diag = None
    if (not is_urans) and diag_dir is not None:
        d_in = os.path.join(work_dir, "diag_in.bin")
        d_out = os.path.join(work_dir, "diag_out.bin")
        with open(d_in, "wb") as f:
            f.write(cur_state.tobytes())
            f.write(np.zeros(n_cells, dtype=np.float32).tobytes())
            f.write(struct.pack("<f", nu0))
        subprocess.run([os.path.join(diag_dir, "bench_c"), d_in, d_out, "1"], check=True, stdout=subprocess.DEVNULL)
        with open(d_out, "rb") as f:
            m_tot, ke_tot, rat_max, mx, my, mz = struct.unpack("<6f", f.read(24))
        les5_diag = {
            "fluid_mass": round(float(m_tot), 3),
            "ek_norm_from_les5": round(float(ke_tot) / (n_cells * U0_LBM * U0_LBM), 6),
            "max_eddy_ratio": round(float(rat_max), 2),
            "mom_l2": round(math.sqrt(mx * mx + my * my + mz * mz), 6),
        }
        os.remove(d_in)
        os.remove(d_out)

    os.remove(in_bin)
    if os.path.exists(out_bin):
        os.remove(out_bin)

    # Compute total dissipation rate -dEk/dt* and RMSE vs spectral DNS across all 33 checkpoints t* in [0, 16]:
    sq_err_ek = []
    sq_err_eps = []
    peak_eps = -1.0
    peak_t = 0.0
    for k in range(len(series)):
        if k == 0:
            dt_s = series[1]["t_star"] - series[0]["t_star"]
            eps_tot = -(series[1]["ek"] - series[0]["ek"]) / dt_s
        elif k == len(series) - 1:
            dt_s = series[-1]["t_star"] - series[-2]["t_star"]
            eps_tot = -(series[-1]["ek"] - series[-2]["ek"]) / dt_s
        else:
            dt_s = series[k + 1]["t_star"] - series[k - 1]["t_star"]
            eps_tot = -(series[k + 1]["ek"] - series[k - 1]["ek"]) / dt_s
        series[k]["eps_tot"] = round(float(eps_tot), 6)
        series[k]["eps_sgs"] = round(float(eps_tot - series[k]["eps_mol"]), 6)
        if eps_tot > peak_eps:
            peak_eps = float(eps_tot)
            peak_t = series[k]["t_star"]
        t_k = series[k]["t_star"]
        dns_ek = interp_dns(dns_series, t_k, "ek")
        dns_eps = interp_dns(dns_series, t_k, "eps_dns")
        sq_err_ek.append((series[k]["ek"] - dns_ek) ** 2)
        if 0 < k < len(series) - 1:
            sq_err_eps.append((eps_tot - dns_eps) ** 2)

    ms_per_step = total_gpu_ms / total_steps
    mlups = (total_steps * n_cells) / (total_gpu_ms * 1000.0)
    bw_gbs = (mlups * 1e6 * logical_bytes_per_cell) / 1e9

    res_obj = {
        "grid_N": N,
        "n_cells": n_cells,
        "total_steps": total_steps,
        "t_star_end": series[-1]["t_star"],
        "n_rmse_ek_samples": len(sq_err_ek),
        "n_rmse_eps_samples": len(sq_err_eps),
        "gpu_ms": round(total_gpu_ms, 2),
        "ms_per_step": round(ms_per_step, 4),
        "mlups": round(mlups, 2),
        "logical_bw_gbs": round(bw_gbs, 2),
        "dram_bw_share_pct": round(100.0 * bw_gbs / 68.25, 1),
        "c_bench": c_bench,
        "parity_steps": parity_steps,
        "c_vs_metal_max_diff": parity_max_diff,
        "peak_dissipation_rate": round(peak_eps, 6),
        "peak_dissipation_t_star": round(peak_t, 3),
        "rmse_ek_vs_dns": round(math.sqrt(float(np.mean(sq_err_ek))), 6),
        "rmse_eps_vs_dns": round(math.sqrt(float(np.mean(sq_err_eps))), 6),
        "les5_final_check": les5_diag,
        "series": series,
    }
    print(
        f"  [{N}^3 {model_key:10s}] {total_steps} steps (t*_end={series[-1]['t_star']:.4f}) | "
        f"{ms_per_step:.4f} ms/step ({mlups:6.2f} MLUPS, {bw_gbs:5.2f} GB/s) | "
        f"peak -dEk/dt* = {peak_eps:.5f} at t* = {peak_t:5.2f} | "
        f"RMSE(Ek) = {res_obj['rmse_ek_vs_dns']:.5f}, RMSE(eps) = {res_obj['rmse_eps_vs_dns']:.5f}"
        + (f" | parity({parity_steps}) = {parity_max_diff:.2e}" if parity_max_diff is not None else "")
    )
    return res_obj


def build_same_grid_comparisons(runs: dict) -> dict:
    summary = {}
    for N in (64, 128):
        sa_key = f"{N}_sa_urans"
        if sa_key not in runs:
            continue
        sa_ek = runs[sa_key]["rmse_ek_vs_dns"]
        sa_eps = runs[sa_key]["rmse_eps_vs_dns"]
        grid_cmp = {}
        for m in ("hrr_nosgs", "vreman_les", "wale_les"):
            mk = f"{N}_{m}"
            if mk in runs:
                ek_r = runs[mk]["rmse_ek_vs_dns"]
                ep_r = runs[mk]["rmse_eps_vs_dns"]
                grid_cmp[m] = {
                    "same_grid_ek_rmse_gain_over_sa": round(sa_ek / max(ek_r, 1e-12), 2),
                    "same_grid_eps_rmse_gain_over_sa": round(sa_eps / max(ep_r, 1e-12), 2),
                }
        summary[f"{N}^3"] = grid_cmp
    return summary


def main():
    ap = argparse.ArgumentParser(description="Run Re=1600 3D Taylor-Green Vortex LBM-LES vs. Spectral DNS validation.")
    ap.add_argument("--grids", default="all", choices=["64", "128", "all"])
    ap.add_argument("--lam-bin", default=None, help="Optional explicit path to lam binary")
    args = ap.parse_args()

    if not os.path.exists(DNS_REF_JSON):
        raise RuntimeError(
            f"Missing spectral DNS reference file: {DNS_REF_JSON} (run `python3 scripts/gen_tgv_dns_ref.py` first)"
        )
    with open(DNS_REF_JSON, "r", encoding="utf-8") as f:
        dns_ref = json.load(f)
    dns_series = dns_ref["series"]
    print(
        f"Loaded Spectral DNS reference ({dns_ref['method']}):\n"
        f"  peak -dEk/dt* = {dns_ref['peak_eps']:.6f} (2*nu*E = {dns_ref.get('peak_eps_enst', 0.0):.6f}) "
        f"at t* = {dns_ref['peak_t_star']:.2f}"
    )

    lam_bin = args.lam_bin or find_lam_bin(ROOT)

    # Preserve existing runs when executing a subset (--grids 64 or --grids 128):
    existing_runs = {}
    if os.path.exists(OUT_JSON):
        try:
            with open(OUT_JSON, "r", encoding="utf-8") as f:
                prev = json.load(f)
            if isinstance(prev, dict) and isinstance(prev.get("runs"), dict):
                existing_runs = dict(prev["runs"])
        except (OSError, json.JSONDecodeError):
            existing_runs = {}

    results = {
        "reynolds_number": RE_TGV,
        "u0_lbm": U0_LBM,
        "dns_reference_summary": {
            "generator": dns_ref.get("generator", "scripts/gen_tgv_dns_ref.py"),
            "method": dns_ref["method"],
            "peak_eps": dns_ref["peak_eps"],
            "peak_eps_enst": dns_ref.get("peak_eps_enst"),
            "peak_t_star": dns_ref["peak_t_star"],
        },
        "runs": existing_runs,
    }

    if args.grids in ("64", "all"):
        print("\n=== Phase 1A: 64^3 (262,144 cells) 4-Way Same-Grid SGS Turbulence Ablation ===")
        les4_64, les5_64 = compile_les_targets(64, lam_bin)
        u4_64 = compile_urans_target(64, lam_bin)
        f19_64, u3_64, nu0_64, L_64 = build_tgv_initial_fields(64)

        results["runs"]["64_sa_urans"] = run_model_tgv(
            64, "sa_urans", u4_64, None, f19_64, u3_64, nu0_64, L_64, dns_series,
            is_urans=True, parity_steps=25,
        )
        results["runs"]["64_hrr_nosgs"] = run_model_tgv(
            64, "hrr_nosgs", les4_64, les5_64, f19_64, u3_64, nu0_64, L_64, dns_series,
            sigma_hrr=0.98, c_vreman=0.0, c_wale=0.0,
        )
        results["runs"]["64_vreman_les"] = run_model_tgv(
            64, "vreman_les", les4_64, les5_64, f19_64, u3_64, nu0_64, L_64, dns_series,
            sigma_hrr=0.98, c_vreman=0.036, c_wale=0.0, parity_steps=25,
        )
        results["runs"]["64_wale_les"] = run_model_tgv(
            64, "wale_les", les4_64, les5_64, f19_64, u3_64, nu0_64, L_64, dns_series,
            sigma_hrr=0.98, c_vreman=0.0, c_wale=0.105625, parity_steps=25,
        )

    if args.grids in ("128", "all"):
        print("\n=== Phase 1B: 128^3 (2,097,152 cells = 48.23M DOFs/step) 4-Way Same-Grid Mesh-Refinement ===")
        les4_128, les5_128 = compile_les_targets(128, lam_bin)
        u4_128 = compile_urans_target(128, lam_bin)
        f19_128, u3_128, nu0_128, L_128 = build_tgv_initial_fields(128)

        results["runs"]["128_sa_urans"] = run_model_tgv(
            128, "sa_urans", u4_128, None, f19_128, u3_128, nu0_128, L_128, dns_series,
            is_urans=True, parity_steps=5,
        )
        results["runs"]["128_hrr_nosgs"] = run_model_tgv(
            128, "hrr_nosgs", les4_128, les5_128, f19_128, u3_128, nu0_128, L_128, dns_series,
            sigma_hrr=0.98, c_vreman=0.0, c_wale=0.0,
        )
        results["runs"]["128_vreman_les"] = run_model_tgv(
            128, "vreman_les", les4_128, les5_128, f19_128, u3_128, nu0_128, L_128, dns_series,
            sigma_hrr=0.98, c_vreman=0.036, c_wale=0.0, parity_steps=5,
        )
        results["runs"]["128_wale_les"] = run_model_tgv(
            128, "wale_les", les4_128, les5_128, f19_128, u3_128, nu0_128, L_128, dns_series,
            sigma_hrr=0.98, c_vreman=0.0, c_wale=0.105625, parity_steps=5,
        )

    results["same_grid_comparisons"] = build_same_grid_comparisons(results["runs"])

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved Taylor-Green Vortex DNS validation results to {OUT_JSON}!")


if __name__ == "__main__":
    main()
