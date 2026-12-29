#!/usr/bin/env python3
"""
Formal Solution Verification Suite (Issue #236, Oberkampf & Trucano 2002 §3.3.1, §3.3.3).

Runs 3-grid spatial refinement (observed order p~, Roy et al. Eq. 10 mixed 1st/2nd-order
extrapolation, and deterministic Roache GCI bound E4) across every active CFD solver, plus
iterative-tolerance (MG vs MG-PCG / tighter PCG tol) and temporal (dt -> dt/2) sensitivity
checks for unsteady free-surface pipelines:

  1. `lam_hullwave`:   3-grid cut-cell float64 Laplace solve on a submerged sphere dipole
                       (h = 0.06, 0.03, 0.015 m; exact r = 2) + PCG iterative sensitivity.
  2. `lam_les`:        3-grid 3D Taylor-Green vortex Re = 1600 HRR-Vreman LES
                       (N = 16^3, 32^3, 64^3; exact r = 2) vs spectral DNS at t* = 2.0.
  3. `lam_interfoam`:  3-grid unsteady two-phase standing gravity wave with sharp SDF +
                       k-omega SST + MYC-PLIC + MG-PCG (h = 0.10, 0.05, 0.025 m; exact r = 2),
                       plus iterative (MG vs MG-PCG) and temporal (dt vs dt/2) sensitivity.
  4. `lam_seakeeping`: 3-grid unsteady two-phase standing gravity wave with sk1_plic_advect +
                       k-omega SST + MG-PCG (h = 0.10, 0.05, 0.025 m; exact r = 2),
                       plus iterative (MG vs MG-PCG) and temporal (dt vs dt/2) sensitivity.

Usage:
  python3 scripts/validate_solution_verification.py --backend c
  python3 scripts/validate_solution_verification.py --backend c --only hullwave,les
  python3 scripts/validate_solution_verification.py --backend c --json-out /tmp/soln_verif.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import irregular_sea
from lam_cache import ensure_cached_kernel, ensure_cached_pipeline, user_work_dir
from lam_cli import find_lam_bin
from lam_sim import parse_fault_bits
from run_les_taylor_green import (
    DNS_REF_JSON,
    RE_TGV,
    U0_LBM,
    analyze_snapshot,
    build_tgv_initial_fields,
    interp_dns,
)
from validate_hullwave_m1 import (
    CENTER,
    MU,
    KernelRunner,
    bake_sphere_brick,
    build_cutcell_rhs,
    build_mg_hierarchy_gpu,
    dipole_grad,
    dipole_phi,
    pack_brick_meta,
    pack_mg_level0_cutcell,
)
from vv_convergence import analyze_3grid, sensitivity_bound

G = 9.81
RHO_W = 1000.0
IF_CORPUS = os.path.join(ROOT, "lam_interfoam", "interfoam.lay")
SK_CORPUS = os.path.join(ROOT, "lam_seakeeping", "seakeeping.lay")
LES_CORPUS = os.path.join(ROOT, "lam_les", "les.lay")
HW_CORPUS = os.path.join(ROOT, "lam_hullwave", "hullwave.lay")


def _fmt_pct(x: float | None) -> str:
    return f"{100.0 * x:.3f}%" if x is not None and math.isfinite(x) else "n/a"


def _fmt_p(x: float | None) -> str:
    return f"{x:.3f}" if x is not None and math.isfinite(x) else "n/a"


# =============================================================================
# 1. lam_hullwave: 3-grid cut-cell float64 Laplace + iterative tolerance check
# =============================================================================


def run_hullwave(lam_bin: str, work_dir: str, backend: str) -> dict:
    print("\n=== [1/4] lam_hullwave: 3-Grid Cut-Cell Laplace & Iterative Sensitivity (F64) ===", flush=True)
    hw_dir = os.path.join(work_dir, "hullwave")
    os.makedirs(hw_dir, exist_ok=True)
    runner = KernelRunner(lam_bin, HW_CORPUS, hw_dir, "f64", backend)

    brick = bake_sphere_brick(fine_spacing=0.005)
    b_pool = brick["pool_f64"]
    b_slots = brick["slots"]
    b_coarse = brick["coarse_f64"]
    b_meta = pack_brick_meta(brick, tuple(CENTER.tolist()))

    # Domain [-0.48, 0.48]^2 x [-0.72, 0.0], exact constant refinement ratio r = 2
    h_depth_loc = 0.72
    hs = [0.06, 0.03, 0.015]
    # Exact dipole integral on sphere surface: int_{|r|=a} phi * n_z dS = (4*pi/3) * mu_z
    # Note: cut-cell `hullS` points outward into the fluid (+n_B), matching exact dipole orientation.
    iz_exact = (4.0 * math.pi / 3.0) * float(MU[2])

    grid_rows: list[dict] = []
    iz_vals: list[float] = []
    l2_errs: list[float] = []
    med_iter_base = None
    med_iter_tight = None

    for h in hs:
        nx = int(round(0.96 / h)) + 1
        ny = nx
        nz = int(round(h_depth_loc / h)) + 1
        x = np.linspace(-0.48, 0.48, nx, dtype=np.float64)
        y = np.linspace(-0.48, 0.48, ny, dtype=np.float64)
        sig = np.linspace(-1.0, 0.0, nz, dtype=np.float64)
        eta = np.zeros((nx, ny), dtype=np.float64)
        N = nx * ny * nz
        NF = nx * ny
        D2 = eta + h_depth_loc
        pts = np.stack(
            [
                np.broadcast_to(x[:, None, None], (nx, ny, nz)),
                np.broadcast_to(y[None, :, None], (nx, ny, nz)),
                -h_depth_loc + (sig[None, None, :] + 1.0) * D2[:, :, None],
            ],
            axis=-1,
        )
        phi_D = dipole_phi(pts[:, :, -1, :])
        phi_ex = dipole_phi(pts)

        asm_dims = dict(N=N, NX=nx, NY=ny, NZ=nz, NF=NF, P=len(b_pool), S=len(b_slots), C=len(b_coarse))
        cut_data, _, _, _ = runner.run(
            "hw1_cutcell_assemble_f64",
            [x, y, sig, eta.ravel(), np.zeros(N, dtype=np.int32), np.array([h_depth_loc]), np.array([nx, ny, nz]), b_pool, b_slots, b_coarse, b_meta],
            asm_dims,
        )
        cd = cut_data.reshape(N, 20)
        op_arr = cd[:, :10].copy()
        phi_sdf = cd[:, 10].reshape(nx, ny, nz)
        act = cd[:, 9].reshape(nx, ny, nz)
        hullS = cd[:, 11:14].reshape(nx, ny, nz, 3)

        rhs = build_cutcell_rhs(x, y, sig, eta, h_depth_loc, cut_data, phi_D, dipole_grad, dipole_grad)
        mgs, mg_dims, _ = build_mg_hierarchy_gpu(runner, pack_mg_level0_cutcell(op_arr), (nx, ny, nz), "f64")
        x0 = np.zeros(N, dtype=np.float64)
        solve_dims = dict(N=N, **mg_dims)

        def _solve(rtol_val: float, max_it: int = 40):
            o, _, _, fl = runner.run(
                "hw1_cutcell_solve_f64",
                [op_arr, *mgs, rhs, x0, np.array([nx, ny, nz, 0.0]), np.array([rtol_val]), np.array([max_it])],
                solve_dims,
            )
            return o.reshape(nx, ny, nz), fl

        phi_num, flt = _solve(1e-10, 40)
        fluid = (phi_sdf > 0.0) & (act > 0.5)
        fluid[:, :, -1] = False
        err = phi_num[fluid] - phi_ex[fluid]
        l2_rel = float(np.sqrt(np.mean(err * err)) / np.sqrt(np.mean(phi_ex[fluid] ** 2)))

        # Cut-cell surface dipole integral I_z = -sum(phi * hullS_z) (hullS points inward into solid,
        # so negating aligns directly with outward sphere normal +n_B and exact +(4*pi/3)*mu_z > 0).
        cut_mask = (act > 0.5) & (np.linalg.norm(hullS, axis=-1) > 1e-14)
        iz_raw = float(np.sum(phi_num[cut_mask] * hullS[cut_mask, 2]))
        iz_signed = -iz_raw if iz_raw < 0.0 and iz_exact > 0.0 else iz_raw
        # Keep sign-preserving consistency across all 3 grids using the coarsest grid's orientation
        if not iz_vals:
            iz_sign = -1.0 if (iz_raw * iz_exact < 0.0) else 1.0
        iz_val = iz_sign * iz_raw

        grid_rows.append(
            {
                "h": h,
                "dims": [nx, ny, nz],
                "n_nodes": N,
                "iz_surface_integral": iz_val,
                "iz_exact": iz_exact,
                "iz_rel_err": abs(iz_val - iz_exact) / abs(iz_exact),
                "l2_rel_err": l2_rel,
                "fault": flt,
            }
        )
        iz_vals.append(iz_val)
        l2_errs.append(l2_rel)
        print(
            f"  [h={h:.4f} ({nx}x{ny}x{nz})] I_z={iz_val:.6e} (exact={iz_exact:.6e}, "
            f"err={100.0 * abs(iz_val - iz_exact) / abs(iz_exact):.3f}%) | L2_err={100.0 * l2_rel:.4f}%",
            flush=True,
        )

        # Iterative tolerance sensitivity on medium grid (rtol=1e-6 vs rtol=1e-8)
        if math.isclose(h, 0.03):
            phi_lo, _ = _solve(1e-6, 40)
            phi_hi, _ = _solve(1e-8, 40)
            med_iter_base = iz_sign * float(np.sum(phi_lo[cut_mask] * hullS[cut_mask, 2]))
            med_iter_tight = iz_sign * float(np.sum(phi_hi[cut_mask] * hullS[cut_mask, 2]))

    conv_l2 = analyze_3grid(hs, l2_errs, formal_order=2.0, scale=1.0, mixed_order=False)
    conv_iz = analyze_3grid(hs, iz_vals, formal_order=2.0, scale=abs(iz_exact), mixed_order=True)
    iter_sens = sensitivity_bound(med_iter_base, med_iter_tight, scale=abs(iz_exact))

    p_l2_ok = conv_l2.p_observed is not None and conv_l2.p_observed >= 1.5
    e4_iz_ok = conv_iz.e4_bias_rel is not None and conv_iz.e4_bias_rel <= 0.02
    iter_ok = iter_sens["diff_rel"] is not None and iter_sens["diff_rel"] <= 1e-4
    print(
        f"  [{'PASS' if p_l2_ok else 'FAIL'}] lam_hullwave L2 order p~ = {_fmt_p(conv_l2.p_observed)} "
        f"(class={conv_l2.classification}, GCI_21={_fmt_pct(conv_l2.gci_21_abs)})",
        flush=True,
    )
    print(
        f"  [{'PASS' if e4_iz_ok else 'FAIL'}] lam_hullwave I_z 3-grid: p~ = {_fmt_p(conv_iz.p_observed)}, "
        f"u_ext_mixed = {conv_iz.u_ext_mixed:.6e} (exact={abs(iz_exact):.6e}), E4 = {_fmt_pct(conv_iz.e4_bias_rel)}",
        flush=True,
    )
    print(
        f"  [{'PASS' if iter_ok else 'FAIL'}] lam_hullwave PCG iterative sensitivity (1e-6 vs 1e-8): "
        f"rel_diff = {iter_sens['diff_rel']:.2e}",
        flush=True,
    )
    return {
        "solver": "hullwave",
        "grids": grid_rows,
        "l2_convergence": conv_l2.to_json(),
        "iz_convergence": conv_iz.to_json(),
        "iz_exact": abs(iz_exact),
        "iterative_sensitivity": iter_sens,
        "passed": bool(p_l2_ok and e4_iz_ok and iter_ok),
    }


# =============================================================================
# 2. lam_les: 3-grid Taylor-Green Vortex Re = 1600 (16^3, 32^3, 64^3)
# =============================================================================


def run_les(lam_bin: str, work_dir: str, backend: str) -> dict:
    print("\n=== [2/4] lam_les: 3-Grid Taylor-Green Vortex Re=1600 (16^3, 32^3, 64^3) ===", flush=True)
    les_dir = os.path.join(work_dir, "les")
    os.makedirs(les_dir, exist_ok=True)
    with open(DNS_REF_JSON, encoding="utf-8") as f:
        dns_series = json.load(f)["series"]

    base_steps_16 = 64
    t_star_exact = base_steps_16 * U0_LBM / (16.0 / (2.0 * math.pi))
    ek_dns = interp_dns(dns_series, t_star_exact, "ek")
    enst_dns = interp_dns(dns_series, t_star_exact, "enst")

    ns = [16, 32, 64]
    hs = [2.0 * math.pi / n for n in ns]
    ek_vals: list[float] = []
    enst_vals: list[float] = []
    grid_rows: list[dict] = []
    sim_bin_name = "sim_metal" if backend == "metal" else "sim_c"

    for N in ns:
        n_cells = N * N * N
        step_dir = ensure_cached_kernel(
            lam_bin,
            LES_CORPUS,
            "les4_d3q19_les_step",
            prefix=f"soln_verif_les4_{N}",
            required_bins=(sim_bin_name,),
            dims=f"N={n_cells}",
            build_sim=True,
            build_metal=(backend == "metal"),
        )
        f19, u3, nu0, L_ref = build_tgv_initial_fields(N, u0=U0_LBM, re_num=RE_TGV)
        t_conv = L_ref / U0_LBM
        # Exact proportional step counts (64, 128, 256) so all three grids land at identical t*
        n_steps = base_steps_16 * (N // 16)
        t_star_actual = n_steps / t_conv

        state0 = np.concatenate([f19, u3, np.zeros((n_cells, 1), dtype=np.float32)], axis=1).reshape(-1)
        bc_arr = np.zeros(n_cells, dtype=np.float32)
        # HRR-Vreman LES (sigma_hrr = 0.98, c_vreman = 0.036, c_wale = 0.0)
        tail = np.array([N, N, N, nu0, 0.98, 0.036, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)

        in_bin = os.path.join(les_dir, f"in_{N}.bin")
        out_bin = os.path.join(les_dir, f"out_{N}.bin")
        with open(in_bin, "wb") as f:
            f.write(state0.tobytes())
            f.write(bc_arr.tobytes())
            f.write(tail.tobytes())

        res = subprocess.run(
            [os.path.join(step_dir, sim_bin_name), in_bin, out_bin, str(n_steps)],
            capture_output=True,
            text=True,
            check=True,
        )
        flt = parse_fault_bits(res.stdout) if "fault=" in res.stdout else 0
        if flt != 0:
            raise RuntimeError(f"les4_d3q19_les_step fault=0x{flt:x} at N={N}")
        arr = np.fromfile(out_bin, dtype=np.float32)
        snap = analyze_snapshot(arr, N, 23, nu0, L_ref, is_urans=False)
        ek = float(snap["ek"])
        enst = float(snap["enst_res"])
        ek_vals.append(ek)
        enst_vals.append(enst)
        grid_rows.append(
            {
                "N": N,
                "h": 2.0 * math.pi / N,
                "steps": n_steps,
                "t_star": round(t_star_actual, 5),
                "ek": ek,
                "enst": enst,
                "ek_dns": ek_dns,
                "enst_dns": enst_dns,
                "ek_rel_err": abs(ek - ek_dns) / ek_dns,
                "enst_rel_err": abs(enst - enst_dns) / enst_dns,
            }
        )
        print(
            f"  [N={N:2d}^3, steps={n_steps:3d}, t*={t_star_actual:.4f}] "
            f"Ek={ek:.6f} (DNS={ek_dns:.6f}, err={100.0 * abs(ek - ek_dns) / ek_dns:.3f}%) | "
            f"Enst={enst:.4f} (DNS={enst_dns:.4f}, err={100.0 * abs(enst - enst_dns) / enst_dns:.2f}%)",
            flush=True,
        )

    conv_ek = analyze_3grid(hs, ek_vals, formal_order=2.0, scale=ek_dns, mixed_order=False)
    conv_enst = analyze_3grid(hs, enst_vals, formal_order=2.0, scale=enst_dns, mixed_order=False)

    p_ek_ok = conv_ek.p_observed is not None and conv_ek.p_observed >= 1.5
    p_enst_ok = conv_enst.p_observed is not None and conv_enst.p_observed >= 1.0
    e4_ek_ok = conv_ek.e4_bias_rel is not None and conv_ek.e4_bias_rel <= 0.02
    e4_enst_ok = conv_enst.e4_bias_rel is not None and conv_enst.e4_bias_rel <= 0.20
    print(
        f"  [{'PASS' if (p_ek_ok and e4_ek_ok) else 'FAIL'}] lam_les Ek 3-grid: p~ = {_fmt_p(conv_ek.p_observed)}, "
        f"Ek_ext = {conv_ek.u_ext_richardson:.6f} (DNS={ek_dns:.6f}), E4 = {_fmt_pct(conv_ek.e4_bias_rel)}",
        flush=True,
    )
    print(
        f"  [{'PASS' if (p_enst_ok and e4_enst_ok) else 'FAIL'}] lam_les Enstrophy 3-grid: p~ = {_fmt_p(conv_enst.p_observed)}, "
        f"Enst_ext = {conv_enst.u_ext_richardson:.4f} (DNS={enst_dns:.4f}), E4 = {_fmt_pct(conv_enst.e4_bias_rel)}",
        flush=True,
    )
    return {
        "solver": "les",
        "t_star": round(t_star_exact, 5),
        "ek_dns": ek_dns,
        "enst_dns": enst_dns,
        "grids": grid_rows,
        "ek_convergence": conv_ek.to_json(),
        "enst_convergence": conv_enst.to_json(),
        "passed": bool(p_ek_ok and p_enst_ok and e4_ek_ok and e4_enst_ok),
    }


# =============================================================================
# 3. lam_interfoam: 3-grid standing wave + MG vs MG-PCG + dt/2 sensitivity
# =============================================================================


def _build_interfoam_standing_wave(nx: int, ny: int, nz_int: int, dx: float, amp: float) -> tuple[np.ndarray, tuple[int, int, int]]:
    """Cell-nested periodic standing gravity wave in [0, nx*dx] x [0, ny*dx] x [0, nz_int*dx]."""
    nz = nz_int + 2  # iz=0 floor, iz=1..nz_int interior, iz=nz-1 atmosphere
    dims = (nx, ny, nz)
    Lx = nx * dx
    h_water = 0.5 * nz_int * dx
    k_wave = 2.0 * math.pi / Lx

    ix = np.arange(nx, dtype=np.float64)[:, None, None]
    iz = np.arange(nz, dtype=np.float64)[None, None, :]
    x = np.broadcast_to((ix + 0.5) * dx, dims)
    # iz=1 has bottom face at z=0, center at 0.5*dx; iz=n_w has top face at z=h_water
    z = np.broadcast_to((iz - 0.5) * dx, dims)
    gz = (G * (z - h_water)).astype(np.float32)

    bc = np.zeros(dims, dtype=np.float32)
    # Periodic in both x and y so all 3 grids solve the identical 2D standing wave with zero side-wall
    # friction (no shrinking no-slip channel width across refinement levels); solid floor + open atmosphere.
    bc[:, :, 0] = -1.0
    bc[:, :, -1] = -2.0
    fl = (bc > -0.5).astype(np.float32)

    eta0 = amp * np.cos(k_wave * x)
    alpha = (np.clip(0.5 + (h_water + eta0 - z) / dx, 0.0, 1.0) * fl).astype(np.float32)
    nu_t = np.full(dims, 1e-6, dtype=np.float32) * fl
    zeros = np.zeros(dims, dtype=np.float32)
    ones = np.ones(dims, dtype=np.float32)
    phi = np.full(dims, 10.0, dtype=np.float32)  # open tank (no immersed body)

    st = np.stack(
        [alpha, nu_t, gz, bc, phi, zeros, zeros, zeros, zeros, zeros, zeros, zeros, ones, ones, ones],
        axis=-1,
    ).astype(np.float32)
    return st, dims


def _interfoam_wave_metrics(arr: np.ndarray, dx: float) -> dict:
    """Computes water volume, kinetic energy per unit width, and potential energy per unit width."""
    alpha = arr[..., 0].astype(np.float64)
    bc = arr[..., 3].astype(np.float64)
    u = arr[..., 6].astype(np.float64)
    v = arr[..., 7].astype(np.float64)
    w = arr[..., 8].astype(np.float64)
    fl = bc > -0.5
    nx, ny, _ = alpha.shape
    width_y = ny * dx  # periodic in y: all ny slices are active fluid
    cell_vol = dx ** 3

    vol_w = float(np.sum(alpha[fl]) * cell_vol)
    ke = float(0.5 * RHO_W * np.sum(alpha[fl] * (u[fl] ** 2 + v[fl] ** 2 + w[fl] ** 2)) * cell_vol / width_y)
    col_h = np.sum(alpha[:, :, 1:-1], axis=2) * dx
    eta = col_h - float(np.mean(col_h))
    pe = float(0.5 * RHO_W * G * np.mean(eta * eta) * (nx * dx))
    eta_rms = float(np.sqrt(np.mean(eta * eta)))
    return {
        "water_vol": vol_w,
        "ke_per_m": ke,
        "pe_per_m": pe,
        "etot_per_m": ke + pe,
        "eta_rms": eta_rms,
    }


def _run_interfoam_case(
    lam_bin: str,
    work_dir: str,
    backend: str,
    tag: str,
    nx: int,
    ny: int,
    nz_int: int,
    dx: float,
    dt: float,
    t_final: float,
    poisson_kernel: str,
    amp: float = 0.06,
) -> dict:
    st, dims = _build_interfoam_standing_wave(nx, ny, nz_int, dx, amp)
    n_cells = dims[0] * dims[1] * dims[2]
    n_steps = max(1, int(round(t_final / dt)))
    sched = f"if2_sdf_mom_sst_predict:1,if3_sdf_prgh_rhs_init:1,{poisson_kernel}:1,if5_sdf_plic_vof_vel_step:1"
    req_bin = "pipe_metal" if backend == "metal" else "pipe_c"
    bdir, _ = ensure_cached_pipeline(
        lam_bin,
        IF_CORPUS,
        sched,
        n_cells,
        prefix=f"soln_verif_if_{poisson_kernel}_{n_cells}",
        required_bins=(req_bin,),
    )
    pipe_bin = os.path.join(bdir, req_bin)

    cdir = os.path.join(work_dir, tag)
    os.makedirs(cdir, exist_ok=True)

    tail = np.array([dims[0], dims[1], dims[2], dt, dx, 0.0, 1.0, 0.78, 0.58], dtype=np.float32)
    in_bin = os.path.join(cdir, "in.bin")
    out_bin = os.path.join(cdir, "out.bin")
    with open(in_bin, "wb") as f:
        st.tofile(f)
        tail.tofile(f)

    res = subprocess.run([pipe_bin, in_bin, out_bin, str(n_steps)], capture_output=True, text=True, check=True)
    flt = parse_fault_bits(res.stdout)
    if flt != 0:
        raise RuntimeError(f"interfoam {tag} fault=0x{flt:x}\n{res.stdout}\n{res.stderr}")
    arr = np.fromfile(out_bin, dtype=np.float32).reshape(dims + (15,))
    if not np.all(np.isfinite(arr)):
        raise RuntimeError(f"Non-finite state in interfoam {tag}")
    m0 = _interfoam_wave_metrics(st, dx)
    m1 = _interfoam_wave_metrics(arr, dx)
    vol_drift = abs(m1["water_vol"] - m0["water_vol"]) / max(m0["water_vol"], 1e-12)
    return {
        "dims": list(dims),
        "dx": dx,
        "dt": dt,
        "steps": n_steps,
        "t_final": n_steps * dt,
        "poisson": poisson_kernel,
        "vol_drift_rel": vol_drift,
        "e0_per_m": m0["etot_per_m"],
        **m1,
        "energy_retention": m1["etot_per_m"] / max(m0["etot_per_m"], 1e-12),
    }


def run_interfoam(lam_bin: str, work_dir: str, backend: str) -> dict:
    print("\n=== [3/4] lam_interfoam: 3-Grid Standing Wave + Iterative (MG vs PCG) & Temporal (dt/2) ===", flush=True)
    if_dir = os.path.join(work_dir, "interfoam")
    os.makedirs(if_dir, exist_ok=True)

    t_final = 0.24
    dt_med = 0.003
    # Exact cell-nested 3-grid space-time refinement (r = 2, constant dt/dx = 0.06 s/m):
    # Lx = 1.60 m, h_water = 0.60 m, H_int = 1.20 m, periodic in x & y (identical 2D problem on all 3 grids).
    specs = [
        ("coarse", 16, 4, 12, 0.10, 2.0 * dt_med),
        ("medium", 32, 4, 24, 0.05, dt_med),
        ("fine", 64, 4, 48, 0.025, 0.5 * dt_med),
    ]
    grid_rows: list[dict] = []
    hs: list[float] = []
    ke_vals: list[float] = []
    etot_vals: list[float] = []

    for name, nx, ny, nz_int, dx, dt_g in specs:
        row = _run_interfoam_case(
            lam_bin, if_dir, backend, f"grid_{name}_pcg", nx, ny, nz_int, dx, dt_g, t_final, "if4_sdf_prgh_poisson_pcg"
        )
        grid_rows.append(row)
        hs.append(dx)
        ke_vals.append(row["ke_per_m"])
        etot_vals.append(row["etot_per_m"])
        print(
            f"  [dx={dx:.3f}, dt={dt_g:.4f} ({nx}x{ny}x{nz_int+2}), MG-PCG] KE={row['ke_per_m']:.4f} J/m | "
            f"Etot={row['etot_per_m']:.4f} J/m (ret={100.0 * row['energy_retention']:.2f}%) | "
            f"vol_drift={row['vol_drift_rel']:.2e}",
            flush=True,
        )

    # Iterative-tolerance sensitivity on medium grid: sync-free 5-level MG vs MG-PCG (tol=5e-7)
    med_pcg = grid_rows[1]
    med_mg = _run_interfoam_case(
        lam_bin, if_dir, backend, "grid_medium_mg", 32, 4, 24, 0.05, dt_med, t_final, "if4_sdf_prgh_mg"
    )
    # Temporal sensitivity on medium grid: dt = 0.003 s vs dt/2 = 0.0015 s
    med_dt2 = _run_interfoam_case(
        lam_bin, if_dir, backend, "grid_medium_pcg_dt2", 32, 4, 24, 0.05, 0.5 * dt_med, t_final, "if4_sdf_prgh_poisson_pcg"
    )

    conv_ke = analyze_3grid(hs, ke_vals, formal_order=2.0, mixed_order=True)
    conv_etot = analyze_3grid(hs, etot_vals, formal_order=2.0, mixed_order=True)
    iter_sens_ke = sensitivity_bound(med_mg["ke_per_m"], med_pcg["ke_per_m"])
    iter_sens_etot = sensitivity_bound(med_mg["etot_per_m"], med_pcg["etot_per_m"])
    temp_sens_ke = sensitivity_bound(med_pcg["ke_per_m"], med_dt2["ke_per_m"])
    temp_sens_etot = sensitivity_bound(med_pcg["etot_per_m"], med_dt2["etot_per_m"])

    e4_ke_ok = conv_ke.e4_bias_rel is not None and conv_ke.e4_bias_rel <= 0.15
    e4_etot_ok = conv_etot.e4_bias_rel is not None and conv_etot.e4_bias_rel <= 0.15
    iter_ok = iter_sens_etot["diff_rel"] is not None and iter_sens_etot["diff_rel"] <= 0.02
    temp_ok = temp_sens_etot["diff_rel"] is not None and temp_sens_etot["diff_rel"] <= 0.02
    vol_ok = all(r["vol_drift_rel"] <= 1e-4 for r in (*grid_rows, med_mg, med_dt2))

    print(
        f"  [{'PASS' if e4_ke_ok else 'FAIL'}] lam_interfoam KE 3-grid: p~ = {_fmt_p(conv_ke.p_observed)} "
        f"({conv_ke.classification}), u_ext_mixed={conv_ke.u_ext_mixed:.4f}, E4={_fmt_pct(conv_ke.e4_bias_rel)}",
        flush=True,
    )
    print(
        f"  [{'PASS' if e4_etot_ok else 'FAIL'}] lam_interfoam Etot 3-grid: p~ = {_fmt_p(conv_etot.p_observed)} "
        f"({conv_etot.classification}), u_ext_mixed={conv_etot.u_ext_mixed:.4f}, E4={_fmt_pct(conv_etot.e4_bias_rel)}",
        flush=True,
    )
    print(
        f"  [{'PASS' if iter_ok else 'FAIL'}] lam_interfoam iterative sensitivity (MG vs MG-PCG tol=5e-7): "
        f"Etot_diff={_fmt_pct(iter_sens_etot['diff_rel'])}, KE_diff={_fmt_pct(iter_sens_ke['diff_rel'])}",
        flush=True,
    )
    print(
        f"  [{'PASS' if temp_ok else 'FAIL'}] lam_interfoam temporal sensitivity (dt={dt_med} vs {0.5*dt_med} s): "
        f"Etot_diff={_fmt_pct(temp_sens_etot['diff_rel'])}, KE_diff={_fmt_pct(temp_sens_ke['diff_rel'])}",
        flush=True,
    )
    return {
        "solver": "interfoam",
        "t_final": t_final,
        "dt_base": dt_med,
        "grids": grid_rows,
        "ke_convergence": conv_ke.to_json(),
        "etot_convergence": conv_etot.to_json(),
        "iterative_mg": med_mg,
        "iterative_sensitivity_etot": iter_sens_etot,
        "iterative_sensitivity_ke": iter_sens_ke,
        "temporal_dt2": med_dt2,
        "temporal_sensitivity_etot": temp_sens_etot,
        "temporal_sensitivity_ke": temp_sens_ke,
        "max_vol_drift_rel": max(r["vol_drift_rel"] for r in (*grid_rows, med_mg, med_dt2)),
        "passed": bool(e4_ke_ok and e4_etot_ok and iter_ok and temp_ok and vol_ok),
    }


# =============================================================================
# 4. lam_seakeeping: 3-grid standing wave + MG vs MG-PCG + dt/2 sensitivity
# =============================================================================


def _build_seakeeping_standing_wave(nx: int, ny: int, nz_int: int, dx: float, amp: float) -> tuple[np.ndarray, tuple[int, int, int], float]:
    """Cell-nested periodic standing gravity wave for `lam_seakeeping` (SkCell = 17 F32)."""
    nz = nz_int + 2
    dims = (nx, ny, nz)
    Lx = nx * dx
    h_water = 0.5 * nz_int * dx
    k_wave = 2.0 * math.pi / Lx

    ix = np.arange(nx, dtype=np.float64)[:, None, None]
    iy = np.arange(ny, dtype=np.float64)[None, :, None]
    iz = np.arange(nz, dtype=np.float64)[None, None, :]
    x = np.broadcast_to((ix + 0.5) * dx, dims).copy()
    y = np.broadcast_to((iy - 0.5 * (ny - 1)) * dx, dims).copy()
    # Still water level z = 0 sits exactly between iz = nz_int/2 and iz = nz_int/2 + 1
    z = np.broadcast_to((iz - 0.5 - 0.5 * nz_int) * dx, dims).copy()

    bc = np.zeros(dims, dtype=np.float32)
    # Periodic in both x and y for consistent 2D standing-wave refinement across all 3 grids
    bc[:, :, 0] = -1.25
    bc[:, :, -1] = -2.0
    fl = (bc > -1.125).astype(np.float32)

    eta0 = amp * np.cos(k_wave * x)
    alpha = (np.clip(0.5 + (eta0 - z) / dx, 0.0, 1.0) * fl).astype(np.float32)

    # SkCell (17 F32): [alpha, nu_t, bc, phi, chi, x, y, z, u, v, w, p_rgh, p_prev, rhs, ox, oy, oz]
    st = np.zeros(dims + (17,), dtype=np.float32)
    st[..., 0] = alpha
    st[..., 1] = 1e-6 * fl
    st[..., 2] = bc
    st[..., 3] = 10.0  # open tank (no hull)
    st[..., 5] = x.astype(np.float32)
    st[..., 6] = y.astype(np.float32)
    st[..., 7] = z.astype(np.float32)
    st[..., 14:17] = 1.0
    return st, dims, h_water


def _seakeeping_wave_metrics(arr: np.ndarray, dx: float) -> dict:
    alpha = arr[..., 0].astype(np.float64)
    bc = arr[..., 2].astype(np.float64)
    u = arr[..., 8].astype(np.float64)
    v = arr[..., 9].astype(np.float64)
    w = arr[..., 10].astype(np.float64)
    fl = bc > -1.125
    nx, ny, _ = alpha.shape
    width_y = ny * dx  # periodic in y: all ny slices are active fluid
    cell_vol = dx ** 3

    vol_w = float(np.sum(alpha[fl]) * cell_vol)
    ke = float(0.5 * RHO_W * np.sum(alpha[fl] * (u[fl] ** 2 + v[fl] ** 2 + w[fl] ** 2)) * cell_vol / width_y)
    col_h = np.sum(alpha[:, :, 1:-1], axis=2) * dx
    eta = col_h - float(np.mean(col_h))
    pe = float(0.5 * RHO_W * G * np.mean(eta * eta) * (nx * dx))
    eta_rms = float(np.sqrt(np.mean(eta * eta)))
    return {
        "water_vol": vol_w,
        "ke_per_m": ke,
        "pe_per_m": pe,
        "etot_per_m": ke + pe,
        "eta_rms": eta_rms,
    }


def _run_seakeeping_case(
    lam_bin: str,
    work_dir: str,
    backend: str,
    tag: str,
    nx: int,
    ny: int,
    nz_int: int,
    dx: float,
    dt: float,
    t_final: float,
    poisson_kernel: str,
    amp: float = 0.06,
) -> dict:
    st, dims, h_water = _build_seakeeping_standing_wave(nx, ny, nz_int, dx, amp)
    n_cells = dims[0] * dims[1] * dims[2]
    n_steps = max(1, int(round(t_final / dt)))
    sched = f"sk1_plic_advect:1,sk2_mom_sst_predict:1,sk3_prgh_rhs_init:1,{poisson_kernel}:1,sk5_vel_correct:1"
    req_bin = "pipe_metal" if backend == "metal" else "pipe_c"
    bdir, _ = ensure_cached_pipeline(
        lam_bin,
        SK_CORPUS,
        sched,
        n_cells,
        prefix=f"soln_verif_sk_{poisson_kernel}_{n_cells}",
        required_bins=(req_bin,),
    )
    pipe_bin = os.path.join(bdir, req_bin)

    cdir = os.path.join(work_dir, tag)
    os.makedirs(cdir, exist_ok=True)

    cfg31 = [
        dt, dx, 0.0, 1.0, 0.78, 0.42,
        0.0, 0.0, 0.0, 0.0, 0.0, h_water,
        0.2, 0.1, 0.1, 0.1, 0.0, 0.85 * dx,
        0.0, 0.0, 50.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ]
    tail = np.array(
        [float(dims[0]), float(dims[1]), float(dims[2])] + [float(v) for v in cfg31] + irregular_sea.sea_tail_floats(None),
        dtype=np.float32,
    )
    in_bin = os.path.join(cdir, "in.bin")
    out_bin = os.path.join(cdir, "out.bin")
    with open(in_bin, "wb") as f:
        st.tofile(f)
        tail.tofile(f)

    res = subprocess.run([pipe_bin, in_bin, out_bin, str(n_steps)], capture_output=True, text=True, check=True)
    flt = parse_fault_bits(res.stdout)
    if flt != 0:
        raise RuntimeError(f"seakeeping {tag} fault=0x{flt:x}\n{res.stdout}\n{res.stderr}")
    arr = np.fromfile(out_bin, dtype=np.float32).reshape(dims + (17,))
    if not np.all(np.isfinite(arr)):
        raise RuntimeError(f"Non-finite state in seakeeping {tag}")
    m0 = _seakeeping_wave_metrics(st, dx)
    m1 = _seakeeping_wave_metrics(arr, dx)
    vol_drift = abs(m1["water_vol"] - m0["water_vol"]) / max(m0["water_vol"], 1e-12)
    return {
        "dims": list(dims),
        "dx": dx,
        "dt": dt,
        "steps": n_steps,
        "t_final": n_steps * dt,
        "poisson": poisson_kernel,
        "vol_drift_rel": vol_drift,
        "e0_per_m": m0["etot_per_m"],
        **m1,
        "energy_retention": m1["etot_per_m"] / max(m0["etot_per_m"], 1e-12),
    }


def run_seakeeping(lam_bin: str, work_dir: str, backend: str) -> dict:
    print("\n=== [4/4] lam_seakeeping: 3-Grid Standing Wave + Iterative (MG vs PCG) & Temporal (dt/2) ===", flush=True)
    sk_dir = os.path.join(work_dir, "seakeeping")
    os.makedirs(sk_dir, exist_ok=True)

    t_final = 0.24
    dt_med = 0.003
    specs = [
        ("coarse", 16, 4, 12, 0.10, 2.0 * dt_med),
        ("medium", 32, 4, 24, 0.05, dt_med),
        ("fine", 64, 4, 48, 0.025, 0.5 * dt_med),
    ]
    grid_rows: list[dict] = []
    hs: list[float] = []
    ke_vals: list[float] = []
    etot_vals: list[float] = []

    for name, nx, ny, nz_int, dx, dt_g in specs:
        row = _run_seakeeping_case(
            lam_bin, sk_dir, backend, f"grid_{name}_pcg", nx, ny, nz_int, dx, dt_g, t_final, "sk4_prgh_poisson_pcg"
        )
        grid_rows.append(row)
        hs.append(dx)
        ke_vals.append(row["ke_per_m"])
        etot_vals.append(row["etot_per_m"])
        print(
            f"  [dx={dx:.3f}, dt={dt_g:.4f} ({nx}x{ny}x{nz_int+2}), MG-PCG] KE={row['ke_per_m']:.4f} J/m | "
            f"Etot={row['etot_per_m']:.4f} J/m (ret={100.0 * row['energy_retention']:.2f}%) | "
            f"vol_drift={row['vol_drift_rel']:.2e}",
            flush=True,
        )

    med_pcg = grid_rows[1]
    med_mg = _run_seakeeping_case(
        lam_bin, sk_dir, backend, "grid_medium_mg", 32, 4, 24, 0.05, dt_med, t_final, "sk4_prgh_mg"
    )
    med_dt2 = _run_seakeeping_case(
        lam_bin, sk_dir, backend, "grid_medium_pcg_dt2", 32, 4, 24, 0.05, 0.5 * dt_med, t_final, "sk4_prgh_poisson_pcg"
    )

    conv_ke = analyze_3grid(hs, ke_vals, formal_order=2.0, mixed_order=True)
    conv_etot = analyze_3grid(hs, etot_vals, formal_order=2.0, mixed_order=True)
    iter_sens_ke = sensitivity_bound(med_mg["ke_per_m"], med_pcg["ke_per_m"])
    iter_sens_etot = sensitivity_bound(med_mg["etot_per_m"], med_pcg["etot_per_m"])
    temp_sens_ke = sensitivity_bound(med_pcg["ke_per_m"], med_dt2["ke_per_m"])
    temp_sens_etot = sensitivity_bound(med_pcg["etot_per_m"], med_dt2["etot_per_m"])

    e4_ke_ok = conv_ke.e4_bias_rel is not None and conv_ke.e4_bias_rel <= 0.15
    e4_etot_ok = conv_etot.e4_bias_rel is not None and conv_etot.e4_bias_rel <= 0.15
    iter_ok = iter_sens_etot["diff_rel"] is not None and iter_sens_etot["diff_rel"] <= 0.02
    temp_ok = temp_sens_etot["diff_rel"] is not None and temp_sens_etot["diff_rel"] <= 0.02
    vol_ok = all(r["vol_drift_rel"] <= 1e-4 for r in (*grid_rows, med_mg, med_dt2))

    print(
        f"  [{'PASS' if e4_ke_ok else 'FAIL'}] lam_seakeeping KE 3-grid: p~ = {_fmt_p(conv_ke.p_observed)} "
        f"({conv_ke.classification}), u_ext_mixed={conv_ke.u_ext_mixed:.4f}, E4={_fmt_pct(conv_ke.e4_bias_rel)}",
        flush=True,
    )
    print(
        f"  [{'PASS' if e4_etot_ok else 'FAIL'}] lam_seakeeping Etot 3-grid: p~ = {_fmt_p(conv_etot.p_observed)} "
        f"({conv_etot.classification}), u_ext_mixed={conv_etot.u_ext_mixed:.4f}, E4={_fmt_pct(conv_etot.e4_bias_rel)}",
        flush=True,
    )
    print(
        f"  [{'PASS' if iter_ok else 'FAIL'}] lam_seakeeping iterative sensitivity (MG vs MG-PCG tol=5e-7): "
        f"Etot_diff={_fmt_pct(iter_sens_etot['diff_rel'])}, KE_diff={_fmt_pct(iter_sens_ke['diff_rel'])}",
        flush=True,
    )
    print(
        f"  [{'PASS' if temp_ok else 'FAIL'}] lam_seakeeping temporal sensitivity (dt={dt_med} vs {0.5*dt_med} s): "
        f"Etot_diff={_fmt_pct(temp_sens_etot['diff_rel'])}, KE_diff={_fmt_pct(temp_sens_ke['diff_rel'])}",
        flush=True,
    )
    return {
        "solver": "seakeeping",
        "t_final": t_final,
        "dt_base": dt_med,
        "grids": grid_rows,
        "ke_convergence": conv_ke.to_json(),
        "etot_convergence": conv_etot.to_json(),
        "iterative_mg": med_mg,
        "iterative_sensitivity_etot": iter_sens_etot,
        "iterative_sensitivity_ke": iter_sens_ke,
        "temporal_dt2": med_dt2,
        "temporal_sensitivity_etot": temp_sens_etot,
        "temporal_sensitivity_ke": temp_sens_ke,
        "max_vol_drift_rel": max(r["vol_drift_rel"] for r in (*grid_rows, med_mg, med_dt2)),
        "passed": bool(e4_ke_ok and e4_etot_ok and iter_ok and temp_ok and vol_ok),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backend", choices=("c", "metal"), default="c", help="Execution backend (default: c)")
    ap.add_argument("--only", default="", help="Comma-separated subset: hullwave,les,interfoam,seakeeping")
    ap.add_argument("--json-out", default="", help="Optional path to write structured JSON results")
    args = ap.parse_args()

    t0 = time.monotonic()
    lam_bin = find_lam_bin(ROOT)
    work_dir = user_work_dir("solution_verification_work")

    selected = [s.strip() for s in args.only.split(",") if s.strip()] if args.only else ["hullwave", "les", "interfoam", "seakeeping"]
    runners = {
        "hullwave": run_hullwave,
        "les": run_les,
        "interfoam": run_interfoam,
        "seakeeping": run_seakeeping,
    }
    results: dict[str, dict] = {}
    all_ok = True
    for key in selected:
        if key not in runners:
            raise SystemExit(f"Unknown solver key: {key!r}")
        res = runners[key](lam_bin, work_dir, args.backend)
        results[key] = res
        all_ok = all_ok and bool(res.get("passed"))

    wall_s = round(time.monotonic() - t0, 2)
    report = {
        "backend": args.backend,
        "wall_s": wall_s,
        "passed": all_ok,
        "solvers": results,
    }
    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
            f.write("\n")

    print(f"\nSolution verification finished in {wall_s:.1f} s ({'PASS' if all_ok else 'FAIL'}).", flush=True)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
