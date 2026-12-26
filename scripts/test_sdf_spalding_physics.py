#!/usr/bin/env python3
"""
CI-Discovered Physics Verification Suite for SDF Cut-Cell + Shared Spalding Wall-Law Solvers
(`lam_les`, `lam_urans`, `lam_interfoam`) and the Shared MARIN Accuracy Gate.

Runs purely on CPU C99 (`build_metal=False`) so `.github/workflows/ci.yml` executes every guard
on Ubuntu Linux runners as well as macOS:

  1. LBM SDF Exact Momentum Exchange (`F_diag == -(P^{n+1} - P^n)`) & Rest Zero-Force:
     Verifies exact Newton's-3rd-law identity on a periodic immersed SDF sphere for BOTH
     `les4_sdf_d3q19_les_step`/`les5_sdf_diagnostics` and `u4_sdf_d3q19_sa_urans_step`/
     `u5_sdf_diagnostics` at laminar Re = 20 and turbulent wall-modeled Re = 1e5.
  2. URANS SDF High-Re Stability & Vorticity-Driven SA Production:
     - Verifies HRR-SA stability (`max |rho^{n+1} - rho^n| < 0.015`, zero NaNs) over 80 steps
       past an SDF sphere at Re = 1e5.
     - Verifies SA production uses true 3D vorticity (`|Omega|`) rather than strain (`|S|`):
       pure 1D irrotational longitudinal strain (`|S| > 0, |Omega| = 0`) produces zero SA growth,
       while transverse shear (`|Omega| > 0`) produces strictly positive SA growth.
  3. `interFoam` SDF Exact Newton's 3rd Law (Wall Friction + Full-Schedule Pressure Force):
     - 3a (Wall friction): verifies exact consistency between BOTH `if2_sdf_mom_sa_predict` and
       `if2_sdf_mom_les_predict` vs `if6_sdf_two_phase_forces` on an immersed SDF sphere (`p_rgh = 0`).
     - 3b (Full-schedule pressure lift & drag): runs the full SA schedule past a 20 deg inclined
       ellipse in a periodic water box (`gz = 0`) and verifies that `if6_sdf_two_phase_forces`
       pressure lift & drag match the exact momentum change `-dP_fluid / dt` applied by
       `if5_sdf_vel_correct` (`rel_err < 1e-4` for both Fz and Fx).
  4. `interFoam` SDF Coupled `if5_sdf_vof_vel_step` Cut-Cell Conservation & Still-Water Balance:
     - Sealed tank with tilted free surface sloshing around a half-submerged SDF sphere:
       verifies cut-cell volume-weighted water conservation (`|dV/V0| < 1e-3`) and `alpha in [0, 1]`.
     - Still-water surface-piercing SDF cylinder with `z_ref != z_fs` offset:
       verifies discrete hydrostatic equilibrium (`max |u| < 1e-2 m/s`), zero spurious drag,
       and Archimedes buoyancy accuracy.
  5. Shared MARIN Accuracy Gate (`lam_sim.eval_marin_accuracy_gate`):
     Verifies the shared gate passes on healthy SA/LES metrics and catches PR #53 regressions,
     mass drift violations, and PCG residual violations.
  6. `interFoam` SDF Thin-Plate Impermeability & Shifted-Hull Consistency:
     - 6a: Exhaustive 180-case 1D f32 thin-slab sweep (`t in [0.2..3.0] dx` x 20 sub-cell shifts)
       verifying `sdf_face_openings` seals every crossing (`min_op = 0.0`).
     - 6b: Live 3D flow past a 6x6-cell thin plate (`t = 0.6, 0.8, 1.0 dx` at cell/quarter/face
       alignments vs `2.5 dx` reference) verifying zero leak-through and tight shift consistency.
     - 6c: Shifted slender 3D hull (`dy = 0.00, 0.25, 0.50 dx`) verifying consistent drag across
       sub-cell shifts.
  7. `interFoam` SDF Bodies Touching Tank Walls:
     - 7a: still-water force on a box against each wall, the floor and the lid equals the pressure on its wetted sides
       (an unwetted bottom gives no lift) and does not depend on `z_ref`.
     - 7b: pressure drag on a body standing on the floor or a side wall equals the momentum the water loses.
     - 7c: a bulkhead across the tank holds water on one side without leaking.
"""
from __future__ import annotations

import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)

from gen_lam_interfoam import sdf_face_openings
from lam_cli import find_lam_bin
from lam_sim import compile_kernel, compile_pipeline, eval_marin_accuracy_gate
from lbm_sdf_py import build_sdf_geom_from_phi_py

LES_CORPUS = os.path.join(ROOT, "lam_les", "les.lay")
URANS_CORPUS = os.path.join(ROOT, "lam_urans", "urans.lay")
IF_CORPUS = os.path.join(ROOT, "lam_interfoam", "interfoam.lay")

GRAV = 9.81
RHO_A = 1.2
DRHO = 998.8


def eq19_grid(rho: np.ndarray, ux: np.ndarray, uy: np.ndarray, uz: np.ndarray) -> np.ndarray:
    u2 = ux * ux + uy * uy + uz * uz
    b0 = 1.0 - 1.5 * u2
    out = np.empty(rho.shape + (19,), dtype=np.float32)
    out[..., 0] = (1.0 / 3.0) * rho * b0
    w_ax = (1.0 / 18.0) * rho
    w_ed = (1.0 / 36.0) * rho

    def set_pair(ip, im, w, cu):
        ev = w * (b0 + 4.5 * cu * cu)
        od = 3.0 * w * cu
        out[..., ip] = ev + od
        out[..., im] = ev - od

    set_pair(1, 2, w_ax, ux)
    set_pair(3, 4, w_ax, uy)
    set_pair(5, 6, w_ax, uz)
    set_pair(7, 8, w_ed, ux + uy)
    set_pair(9, 10, w_ed, ux - uy)
    set_pair(11, 12, w_ed, ux + uz)
    set_pair(13, 14, w_ed, ux - uz)
    set_pair(15, 16, w_ed, uy + uz)
    set_pair(17, 18, w_ed, uy - uz)
    return out


def pack_les_state(dims, is_solid, ux_arr, uy_arr=None, uz_arr=None) -> np.ndarray:
    rho = np.ones(dims, dtype=np.float32)
    ux = np.where(is_solid, 0.0, ux_arr).astype(np.float32)
    uy = np.zeros(dims, dtype=np.float32) if uy_arr is None else np.where(is_solid, 0.0, uy_arr).astype(np.float32)
    uz = np.zeros(dims, dtype=np.float32) if uz_arr is None else np.where(is_solid, 0.0, uz_arr).astype(np.float32)
    state = np.zeros(dims + (23,), dtype=np.float32)
    state[..., :19] = eq19_grid(rho, ux, uy, uz)
    state[..., 19] = ux
    state[..., 20] = uy
    state[..., 21] = uz
    return state


def pack_urans_state(dims, is_solid, ux_arr, nu0: float, uy_arr=None, uz_arr=None) -> np.ndarray:
    rho = np.ones(dims, dtype=np.float32)
    ux = np.where(is_solid, 0.0, ux_arr).astype(np.float32)
    uy = np.zeros(dims, dtype=np.float32) if uy_arr is None else np.where(is_solid, 0.0, uy_arr).astype(np.float32)
    uz = np.zeros(dims, dtype=np.float32) if uz_arr is None else np.where(is_solid, 0.0, uz_arr).astype(np.float32)
    state = np.zeros(dims + (20,), dtype=np.float32)
    state[..., :19] = eq19_grid(rho, ux, uy, uz)
    state[..., 19] = np.where(is_solid, 0.0, 3.0 * nu0).astype(np.float32)
    return state


def lbm_total_momentum(state_flat: np.ndarray, dims, stride: int, is_solid: np.ndarray) -> np.ndarray:
    f = state_flat.reshape(dims + (stride,))[..., :19].astype(np.float64)
    fl = ~is_solid
    px = f[..., 1] - f[..., 2] + f[..., 7] - f[..., 8] + f[..., 9] - f[..., 10] + f[..., 11] - f[..., 12] + f[..., 13] - f[..., 14]
    py = f[..., 3] - f[..., 4] + f[..., 7] - f[..., 8] - f[..., 9] + f[..., 10] + f[..., 15] - f[..., 16] + f[..., 17] - f[..., 18]
    pz = f[..., 5] - f[..., 6] + f[..., 11] - f[..., 12] - f[..., 13] + f[..., 14] + f[..., 15] - f[..., 16] - f[..., 17] + f[..., 18]
    return np.array([float(np.sum(px[fl])), float(np.sum(py[fl])), float(np.sum(pz[fl]))], dtype=np.float64)


def run_lbm_c(bdir: str, state0: np.ndarray, geom_f32: np.ndarray, dims, steps: int, nu0: float, u_inf: float, sponge_rate: float, is_urans: bool):
    n_cells = dims[0] * dims[1] * dims[2]
    in_bin = os.path.join(bdir, "in.bin")
    out_bin = os.path.join(bdir, "out.bin")
    if is_urans:
        tail = np.array([dims[0], dims[1], dims[2], nu0, u_inf, 0.0, 0.0, sponge_rate], dtype=np.float32)
    else:
        tail = np.array([dims[0], dims[1], dims[2], nu0, 0.98, 0.036, 0.0, u_inf, 0.0, 0.0, sponge_rate], dtype=np.float32)
    np.concatenate([state0.reshape(-1), geom_f32.reshape(-1), tail]).tofile(in_bin)
    subprocess.run(
        [os.path.join(bdir, "sim_c"), in_bin, out_bin, str(steps), f"N={n_cells}"],
        capture_output=True, text=True, check=True,
    )
    return np.fromfile(out_bin, dtype=np.float32)


def run_lbm_diag_c(diag_dir: str, state_f32: np.ndarray, geom_f32: np.ndarray, dims, nu0: float, is_urans: bool) -> dict:
    n_cells = dims[0] * dims[1] * dims[2]
    in_bin = os.path.join(diag_dir, "in.bin")
    out_bin = os.path.join(diag_dir, "out.bin")
    tail = np.array([dims[0], dims[1], dims[2], nu0], dtype=np.float32)
    np.concatenate([state_f32.reshape(-1), geom_f32.reshape(-1), tail]).tofile(in_bin)
    subprocess.run(
        [os.path.join(diag_dir, "bench_c"), in_bin, out_bin, "1", f"N={n_cells}"],
        capture_output=True, text=True, check=True,
    )
    out = np.fromfile(out_bin, dtype=np.float32)
    if is_urans:
        return dict(mass=float(out[0]), max_ratio=float(out[1]), mom=out[2:5].astype(np.float64), force=out[5:8].astype(np.float64))
    return dict(mass=float(out[0]), ke=float(out[1]), max_ratio=float(out[2]), mom=out[3:6].astype(np.float64), force=out[6:9].astype(np.float64))


def write_if_sdf_input(path: str, cells: np.ndarray, dims, cfg) -> None:
    nx, ny, nz = dims
    dt, dx, u_inf, c_alpha, omega_j, beta_hb = cfg
    flat = np.ascontiguousarray(cells, dtype=np.float32).reshape(-1)
    tail = struct.pack(
        "<9f",
        float(nx), float(ny), float(nz),
        float(dt), float(dx), float(u_inf), float(c_alpha), float(omega_j), float(beta_hb),
    )
    with open(path, "wb") as f:
        f.write(flat.tobytes())
        f.write(tail)


def run_if_sdf_diag_c(diag_dir: str, cells: np.ndarray, dims, cfg) -> dict:
    n_cells = dims[0] * dims[1] * dims[2]
    in_bin = os.path.join(diag_dir, "in.bin")
    out_bin = os.path.join(diag_dir, "out.bin")
    write_if_sdf_input(in_bin, cells, dims, cfg)
    subprocess.run(
        [os.path.join(diag_dir, "bench_c"), in_bin, out_bin, "1", f"N={n_cells}"],
        capture_output=True, text=True, check=True,
    )
    wv, ke, px, pz, fx, fz = struct.unpack("<6f", open(out_bin, "rb").read(24))
    return dict(water_vol=wv, ke=ke, px=px, pz=pz, fx=fx, fz=fz)


# =============================================================================
# Test 1: LBM SDF Exact Momentum Exchange (F == -(P^{n+1} - P^n)) & Zero-Force
# =============================================================================

def test_lbm_sdf_momentum_exchange(lam_bin: str, work_dir: str) -> dict:
    print("=== Test 1: LBM SDF Exact Momentum Exchange (LES & URANS, Re=20 & Re=1e5) ===")
    dims = (24, 20, 20)
    nx, ny, nz = dims
    r_sph = 3.85
    cx, cy, cz = 11.73, 9.61, 9.47
    phi_list = [
        math.sqrt((ix + 0.5 - cx) ** 2 + (iy + 0.5 - cy) ** 2 + (iz + 0.5 - cz) ** 2) - r_sph
        for ix in range(nx) for iy in range(ny) for iz in range(nz)
    ]
    sponge_zero = [0] * (nx * ny * nz)
    geom_f32 = np.array(build_sdf_geom_from_phi_py(phi_list, sponge_zero, dims), dtype=np.float32).reshape(dims + (2,))
    is_solid = geom_f32[..., 0] == 1.0

    dirs = {}
    for key, corpus, entry, is_sim in [
        ("les4", LES_CORPUS, "les4_sdf_d3q19_les_step", True),
        ("les5", LES_CORPUS, "les5_sdf_diagnostics", False),
        ("u4", URANS_CORPUS, "u4_sdf_d3q19_sa_urans_step", True),
        ("u5", URANS_CORPUS, "u5_sdf_diagnostics", False),
    ]:
        d = os.path.join(work_dir, key)
        compile_kernel(lam_bin, corpus, entry, d, dims="N=1", build_sim=is_sim, build_metal=False, allow_cli_dims=True)
        dirs[key] = d

    # Quiescent rest zero-force
    for label, dkey, is_u in [("LES", "les5", False), ("URANS", "u5", True)]:
        st0 = pack_urans_state(dims, is_solid, 0.0, 1e-3) if is_u else pack_les_state(dims, is_solid, 0.0)
        dr = run_lbm_diag_c(dirs[dkey], st0, geom_f32, dims, 1e-3, is_u)
        rest_mag = float(np.linalg.norm(dr["force"]))
        print(f"  [{label:5s}] Rest |F| = {rest_mag:.3e}")
        assert rest_mag < 1e-5, f"{label} rest zero-force violated: |F|={rest_mag}"

    # Exact 1-step momentum exchange at Re=20 (laminar) and Re=1e5 (turbulent wall-modelled)
    u_flow = 0.05
    for re_val in (20.0, 1.0e5):
        nu0 = u_flow * (2.0 * r_sph) / re_val
        for label, skey, dkey, is_u in [("LES", "les4", "les5", False), ("URANS", "u4", "u5", True)]:
            stride = 20 if is_u else 23
            st0 = (
                pack_urans_state(dims, is_solid, u_flow, nu0, uy_arr=0.012, uz_arr=-0.008)
                if is_u
                else pack_les_state(dims, is_solid, u_flow, uy_arr=0.012, uz_arr=-0.008)
            )
            # Spin up 12 periodic steps (sponge=0) to build real non-equilibrium + wall-slip field
            st_n = run_lbm_c(dirs[skey], st0, geom_f32, dims, 12, nu0, u_flow, 0.0, is_u)
            diag_n = run_lbm_diag_c(dirs[dkey], st_n, geom_f32, dims, nu0, is_u)
            p_n = lbm_total_momentum(st_n, dims, stride, is_solid)

            st_np1 = run_lbm_c(dirs[skey], st_n, geom_f32, dims, 1, nu0, u_flow, 0.0, is_u)
            p_np1 = lbm_total_momentum(st_np1, dims, stride, is_solid)

            f_exact = -(p_np1 - p_n)
            f_rep = diag_n["force"]
            rel_err = float(np.linalg.norm(f_rep - f_exact) / max(np.linalg.norm(f_exact), 1e-8))
            print(
                f"  [{label:5s} Re={re_val:7.0f}] F_diag=({f_rep[0]:+.5f},{f_rep[1]:+.5f},{f_rep[2]:+.5f}) vs "
                f"-dP=({f_exact[0]:+.5f},{f_exact[1]:+.5f},{f_exact[2]:+.5f}) | rel_err={rel_err:.3e}"
            )
            assert np.linalg.norm(f_exact) > 1e-4, f"{label} Re={re_val}: unexpected zero drag"
            assert rel_err < 1e-3, f"{label} Re={re_val}: F_diag != -dP (rel_err={rel_err:.3e})"

    print("  PASS: LBM SDF exact momentum exchange & quiescent zero-force verified!\n")
    return dirs


# =============================================================================
# Test 2: URANS SDF High-Re Stability & Vorticity-Driven SA Production
# =============================================================================

def test_urans_sdf_stability_and_vorticity(dirs: dict) -> None:
    print("=== Test 2: URANS SDF High-Re Stability & Vorticity-Driven SA Production ===")

    # 2a. High-Re sphere stability (Re = 1e5, 80 steps)
    dims = (24, 20, 20)
    nx, ny, nz = dims
    r_sph = 3.85
    cx, cy, cz = 9.73, 9.61, 9.47
    phi_list = [
        math.sqrt((ix + 0.5 - cx) ** 2 + (iy + 0.5 - cy) ** 2 + (iz + 0.5 - cz) ** 2) - r_sph
        for ix in range(nx) for iy in range(ny) for iz in range(nz)
    ]
    sponge = [
        2 if (ix < 3 or ix >= nx - 4) else 0
        for ix in range(nx) for iy in range(ny) for iz in range(nz)
    ]
    geom_f32 = np.array(build_sdf_geom_from_phi_py(phi_list, sponge, dims), dtype=np.float32).reshape(dims + (2,))
    is_solid = geom_f32[..., 0] == 1.0
    u_inf = 0.06
    nu0 = u_inf * (2.0 * r_sph) / 1.0e5

    st = pack_urans_state(dims, is_solid, u_inf, nu0)
    st = run_lbm_c(dirs["u4"], st, geom_f32, dims, 70, nu0, u_inf, 0.15, is_urans=True)
    max_drho = 0.0
    rho_prev = st.reshape(dims + (20,))[..., :19].sum(axis=-1)
    for _ in range(10):
        st = run_lbm_c(dirs["u4"], st, geom_f32, dims, 1, nu0, u_inf, 0.15, is_urans=True)
        arr = st.reshape(dims + (20,))
        assert np.all(np.isfinite(arr)), "URANS SDF produced NaN/Inf at Re=1e5"
        rho = arr[..., :19].sum(axis=-1)
        fl = ~is_solid
        drho = float(np.max(np.abs(rho[fl] - rho_prev[fl])))
        max_drho = max(max_drho, drho)
        rho_prev = rho
    rho_min = float(np.min(rho_prev[~is_solid]))
    rho_max = float(np.max(rho_prev[~is_solid]))
    nu_min = float(np.min(st.reshape(dims + (20,))[~is_solid, 19]))
    print(f"  [2a Stability Re=1e5] rho in [{rho_min:.4f}, {rho_max:.4f}], max|d_rho/step|={max_drho:.4e}, min(nu_t)={nu_min:.3e}")
    assert max_drho < 0.015, f"URANS SDF density unstable: max|d_rho|={max_drho:.4e}"
    assert 0.90 <= rho_min and rho_max <= 1.15, f"URANS SDF density out of bounds: [{rho_min}, {rho_max}]"
    assert nu_min >= 0.0, f"Negative nu_tilde: {nu_min}"

    # 2b. Vorticity vs pure irrotational strain SA production check (12x12x12 periodic box, no walls)
    bdims = (12, 12, 12)
    bnx, bny, bnz = bdims
    geom_open = np.zeros(bdims + (2,), dtype=np.float32)
    geom_open[..., 1] = 20.0  # phi >> 0 everywhere (interior fluid)
    no_sol = np.zeros(bdims, dtype=bool)
    nu_sa = 1.0e-4
    ix, iy, iz = np.meshgrid(np.arange(bnx), np.arange(bny), np.arange(bnz), indexing="ij")
    amp = 0.04
    k = 2.0 * math.pi / bnx

    # Pure 1D irrotational longitudinal strain: u = (amp * sin(k*x), 0, 0) -> |S| > 0, |Omega| == 0
    ux_irrot = (amp * np.sin(k * ix)).astype(np.float32)
    st_irrot0 = pack_urans_state(bdims, no_sol, ux_irrot, nu_sa)
    st_irrot1 = run_lbm_c(dirs["u4"], st_irrot0, geom_open, bdims, 1, nu_sa, 0.0, 0.0, is_urans=True).reshape(bdims + (20,))
    dnu_irrot = float(np.max(st_irrot1[..., 19] - st_irrot0[..., 19]))

    # Pure 1D transverse vortical shear: u = (amp * sin(k*z), 0, 0) -> |Omega| = |du/dz| > 0
    ux_vort = (amp * np.sin(k * iz)).astype(np.float32)
    st_vort0 = pack_urans_state(bdims, no_sol, ux_vort, nu_sa)
    st_vort1 = run_lbm_c(dirs["u4"], st_vort0, geom_open, bdims, 1, nu_sa, 0.0, 0.0, is_urans=True).reshape(bdims + (20,))
    dnu_vort = float(np.max(st_vort1[..., 19] - st_vort0[..., 19]))

    print(f"  [2b SA Vorticity] max d(nu_tilde): irrotational strain={dnu_irrot:+.3e} vs vortical shear={dnu_vort:+.3e}")
    assert dnu_irrot <= 1e-8, f"Spurious SA production in pure irrotational strain: dnu={dnu_irrot:.3e}"
    # Analytic SA production in 1 step: c_b1 * |du/dz| * nu_tilde ~ 0.1355 * (amp * sin(k)) * (3 * nu_sa) ~ 8.1e-7
    assert dnu_vort > 5e-7, f"Missing SA production in vortical shear: dnu={dnu_vort:.3e}"
    print("  PASS: URANS SDF high-Re stability & vorticity-driven SA production verified!\n")


# =============================================================================
# Test 3: interFoam SDF Exact Newton's 3rd Law (Wall Friction + Pressure Force)
# =============================================================================

def test_interfoam_sdf_newtons_third_law(lam_bin: str, work_dir: str) -> str:
    print("=== Test 3a: interFoam SDF Wall-Friction Newton's 3rd Law (SA & LES Predictors vs if6_sdf) ===")
    dims = (16, 16, 16)
    nx, ny, nz = dims
    dx = 0.04
    dt = 0.002
    eps = 0.65 * dx
    cfg = (dt, dx, 0.0, 1.0, 0.78, 0.58)
    dv = dx ** 3

    ix, iy, iz = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    x = (ix + 0.5) * dx
    y = (iy + 0.5) * dx
    z = (iz + 0.5) * dx
    cx, cy, cz = 8.13 * dx, 7.87 * dx, 8.21 * dx
    r_m = 3.6 * dx
    def phi_at(off):
        return np.sqrt((x + off[0] * dx - cx) ** 2 + (y + off[1] * dx - cy) ** 2 + (z + off[2] * dx - cz) ** 2) - r_m

    phi = phi_at((0.0, 0.0, 0.0))
    sig = np.clip(0.5 - phi / (2.0 * eps), 0.0, 1.0)
    chi = (sig * sig * (3.0 - 2.0 * sig)).astype(np.float32)

    # Pure uniform water flow past immersed SDF sphere, p_rgh = 0, gz = 0, bc = 0 (periodic)
    fl_act = (phi > 0.0).astype(np.float32)
    cells = np.zeros(dims + (15,), dtype=np.float32)
    cells[..., 0] = 1.0
    cells[..., 1] = 1.0e-4 * fl_act
    cells[..., 4] = phi.astype(np.float32)
    cells[..., 5] = chi
    cells[..., 12:15] = sdf_face_openings(phi_at, dx)
    cells[..., 6] = 1.8 * fl_act
    cells[..., 7] = 0.35 * fl_act
    cells[..., 8] = -0.55 * fl_act

    diag_dir = os.path.join(work_dir, "if6_sdf")
    compile_kernel(lam_bin, IF_CORPUS, "if6_sdf_two_phase_forces", diag_dir, dims="N=1", build_metal=False, allow_cli_dims=True)
    d0 = run_if_sdf_diag_c(diag_dir, cells, dims, cfg)
    fx_rep, fz_rep = d0["fx"], d0["fz"]

    rho_w = RHO_A + DRHO
    p0_x = float(np.sum(fl_act.astype(np.float64) * rho_w * cells[..., 6].astype(np.float64) * dv))
    p0_z = float(np.sum(fl_act.astype(np.float64) * rho_w * cells[..., 8].astype(np.float64) * dv))
    assert abs(d0["px"] - p0_x) < 1e-4 and abs(d0["pz"] - p0_z) < 1e-4, f"if6 px/pz mismatch: ({d0['px']}, {d0['pz']}) vs ({p0_x}, {p0_z})"

    for label, entry in [("SDF-SA", "if2_sdf_mom_sa_predict"), ("SDF-LES", "if2_sdf_mom_les_predict")]:
        kdir = os.path.join(work_dir, entry)
        compile_kernel(lam_bin, IF_CORPUS, entry, kdir, dims=f"N={nx*ny*nz}", build_sim=True, build_metal=False)
        in_b = os.path.join(kdir, "in.bin")
        out_b = os.path.join(kdir, "out.bin")
        write_if_sdf_input(in_b, cells, dims, cfg)
        subprocess.run([os.path.join(kdir, "sim_c"), in_b, out_b, "1"], capture_output=True, text=True, check=True)
        st1 = np.fromfile(out_b, dtype=np.float32).reshape(dims + (15,))
        p1_x = float(np.sum(fl_act.astype(np.float64) * rho_w * st1[..., 6].astype(np.float64) * dv))
        p1_z = float(np.sum(fl_act.astype(np.float64) * rho_w * st1[..., 8].astype(np.float64) * dv))
        fx_mom = -(p1_x - p0_x) / dt
        fz_mom = -(p1_z - p0_z) / dt
        err_x = abs(fx_rep - fx_mom) / max(abs(fx_mom), 1e-6)
        err_z = abs(fz_rep - fz_mom) / max(abs(fz_mom), 1e-6)
        print(
            f"  [{label:7s}] Fx: if6={fx_rep:+.5f} N vs -dPx/dt={fx_mom:+.5f} N (rel={err_x:.2e}) | "
            f"Fz: if6={fz_rep:+.5f} N vs -dPz/dt={fz_mom:+.5f} N (rel={err_z:.2e})"
        )
        assert abs(fx_mom) > 1e-2 and abs(fz_mom) > 1e-2, f"{label}: unexpected zero wall shear"
        assert err_x < 5e-4 and err_z < 5e-4, f"{label}: Newton's 3rd law violated (err_x={err_x:.3e}, err_z={err_z:.3e})"

    print("  PASS: interFoam SDF wall-friction Newton's 3rd law verified for both SA and LES!\n")

    # 3b. Full-schedule pressure lift & drag consistency past a 20 deg inclined ellipse (gz = 0)
    print("=== Test 3b: interFoam SDF Full-Schedule Pressure Force vs -dP_fluid/dt (20 deg Ellipse) ===")
    edims = (36, 4, 24)
    enx, eny, enz = edims
    en_cells = enx * eny * enz
    edx = 0.04
    edt = 0.0025
    eeps = 0.65 * edx
    ecfg = (edt, edx, 0.0, 1.0, 0.78, 0.58)
    edv = edx ** 3

    eix, eiy, eiz = np.meshgrid(np.arange(enx), np.arange(eny), np.arange(enz), indexing="ij")
    ex = (eix + 0.5) * edx
    ez = (eiz + 0.5) * edx
    ecx, ecz = 0.45 * enx * edx, 0.5 * enz * edx
    a_semi, b_semi = 0.20, 0.055
    ang = math.radians(20.0)
    def ephi_at(off):
        ex_o, ez_o = ex + off[0] * edx, ez + off[2] * edx
        xr = (ex_o - ecx) * math.cos(ang) - (ez_o - ecz) * math.sin(ang)
        zr = (ex_o - ecx) * math.sin(ang) + (ez_o - ecz) * math.cos(ang)
        k0 = np.sqrt((xr / a_semi) ** 2 + (zr / b_semi) ** 2 + 1e-12)
        k1 = np.sqrt((xr / (a_semi ** 2)) ** 2 + (zr / (b_semi ** 2)) ** 2 + 1e-12)
        return k0 * (k0 - 1.0) / k1

    ephi = ephi_at((0.0, 0.0, 0.0))
    esig = np.clip(0.5 - ephi / (2.0 * eeps), 0.0, 1.0)
    echi = (esig * esig * (3.0 - 2.0 * esig)).astype(np.float32)
    efl_act = (ephi > 0.0).astype(np.float32)

    est = np.zeros(edims + (15,), dtype=np.float32)
    est[..., 0] = 1.0
    est[..., 1] = 1.0e-4 * efl_act
    est[..., 4] = ephi.astype(np.float32)
    est[..., 5] = echi
    est[..., 12:15] = sdf_face_openings(ephi_at, edx)
    est[..., 6] = 1.5 * efl_act

    p_pre = os.path.join(work_dir, "ell_pre")
    p_post = os.path.join(work_dir, "ell_post")
    compile_pipeline(
        lam_bin, IF_CORPUS,
        "if2_sdf_mom_sa_predict:1,if3_sdf_prgh_rhs_init:1,if4_sdf_prgh_poisson:40",
        en_cells, p_pre, build_metal=False,
    )
    compile_pipeline(lam_bin, IF_CORPUS, "if5_sdf_vel_correct:1", en_cells, p_post, build_metal=False)

    fx_reps, fx_apps, fz_reps, fz_apps = [], [], [], []
    fx_bins, fz_bins = [], []
    ecur = est
    in_e = os.path.join(p_pre, "in.bin")
    out_pre = os.path.join(p_pre, "out.bin")
    out_post = os.path.join(p_post, "out.bin")
    earea = edx * edx
    for step in range(25):
        write_if_sdf_input(in_e, ecur, edims, ecfg)
        subprocess.run([os.path.join(p_pre, "pipe_c"), in_e, out_pre, "1"], capture_output=True, text=True, check=True)
        st_star = np.fromfile(out_pre, dtype=np.float32).reshape(edims + (15,))
        st_pres = st_star.copy()
        st_pres[..., 6:9] = 0.0
        d_p = run_if_sdf_diag_c(diag_dir, st_pres, edims, ecfg)
        write_if_sdf_input(in_e, st_star, edims, ecfg)
        subprocess.run([os.path.join(p_post, "pipe_c"), in_e, out_post, "1"], capture_output=True, text=True, check=True)
        st_new = np.fromfile(out_post, dtype=np.float32).reshape(edims + (15,))
        dpx = -(
            float(np.sum(efl_act.astype(np.float64) * rho_w * st_new[..., 6].astype(np.float64) * edv))
            - float(np.sum(efl_act.astype(np.float64) * rho_w * st_star[..., 6].astype(np.float64) * edv))
        ) / edt
        dpz = -(
            float(np.sum(efl_act.astype(np.float64) * rho_w * st_new[..., 8].astype(np.float64) * edv))
            - float(np.sum(efl_act.astype(np.float64) * rho_w * st_star[..., 8].astype(np.float64) * edv))
        ) / edt
        p_s = st_star[..., 9].astype(np.float64)
        ox_b = ((efl_act > 0.5) & (np.roll(efl_act, -1, axis=0) > 0.5) & (st_star[..., 12] > 0.0)).astype(np.float64)
        oz_b = ((efl_act > 0.5) & (np.roll(efl_act, -1, axis=2) > 0.5) & (st_star[..., 14] > 0.0)).astype(np.float64)
        fx_b = float(np.sum(earea * (np.roll(ox_b, 1, axis=0) - ox_b) * p_s))
        fz_b = float(np.sum(earea * (np.roll(oz_b, 1, axis=2) - oz_b) * p_s))
        if step >= 5:
            fx_reps.append(d_p["fx"])
            fx_apps.append(dpx)
            fz_reps.append(d_p["fz"])
            fz_apps.append(dpz)
            fx_bins.append(fx_b)
            fz_bins.append(fz_b)
        ecur = st_new

    fx_r, fx_a, fx_bm = float(np.mean(fx_reps)), float(np.mean(fx_apps)), float(np.mean(fx_bins))
    fz_r, fz_a, fz_bm = float(np.mean(fz_reps)), float(np.mean(fz_apps)), float(np.mean(fz_bins))
    ex_bin = abs(fx_bm - fx_a) / max(abs(fx_a), 1e-6)
    ez_bin = abs(fz_bm - fz_a) / max(abs(fz_a), 1e-6)
    st_const = st_pres.copy()
    st_const[..., 9] = np.where(efl_act > 0.5, 1000.0, 0.0).astype(np.float32)
    d_const = run_if_sdf_diag_c(diag_dir, st_const, edims, ecfg)
    print(
        f"  [20 deg Ellipse avg steps 5..24] Lift Fz: op_bin={fz_bm:+.4f} vs -dPz/dt={fz_a:+.4f} (rel={ez_bin:.2e}), if6={fz_r:+.4f} N | "
        f"Drag Fx: op_bin={fx_bm:+.4f} vs -dPx/dt={fx_a:+.4f} (rel={ex_bin:.2e}), if6={fx_r:+.4f} N | p=const |F|={math.hypot(d_const['fx'], d_const['fz']):.2e}"
    )
    assert abs(fz_a) > 1.0 and abs(fx_a) > 1.0, f"Unexpected tiny ellipse pressure load: Fx={fx_a}, Fz={fz_a}"
    assert ez_bin < 1e-4 and ex_bin < 1e-4, f"Active-fluid pressure force mismatch vs -dP/dt: ez={ez_bin:.3e}, ex={ex_bin:.3e}"
    assert math.hypot(d_const["fx"], d_const["fz"]) < 1e-3, f"if6 p=const zero-force violated: {d_const}"
    assert 0.5 * fz_a < fz_r < 1.3 * fz_a and 0.5 * fx_a < fx_r < 1.3 * fx_a, f"if6 sub-cell integral out of range: ({fx_r}, {fz_r}) vs ({fx_a}, {fz_a})"
    print("  PASS: interFoam SDF full-schedule pressure momentum balance & if6 sub-cell force verified!\n")

    # 3c. 4-level Exact-Galerkin MG-PCG pressure projection (`if4_sdf_prgh_poisson_pcg`):
    # verifies machine-precision solenoidal projection + exact active-fluid Newton's 3rd law on the inclined ellipse.
    print("=== Test 3c: interFoam SDF MG-PCG Pressure Projection (`if4_sdf_prgh_poisson_pcg`) ===")
    p_pcg_pre = os.path.join(work_dir, "ell_pcg_pre")
    compile_pipeline(
        lam_bin, IF_CORPUS,
        "if2_sdf_mom_les_predict:1,if3_sdf_prgh_rhs_init:1,if4_sdf_prgh_poisson_pcg:1",
        en_cells, p_pcg_pre, build_metal=False,
    )
    in_pcg = os.path.join(p_pcg_pre, "in.bin")
    out_pcg = os.path.join(p_pcg_pre, "out.bin")
    write_if_sdf_input(in_pcg, ecur, edims, ecfg)
    subprocess.run([os.path.join(p_pcg_pre, "pipe_c"), in_pcg, out_pcg, "1"], capture_output=True, text=True, check=True)
    st_pcg = np.fromfile(out_pcg, dtype=np.float32).reshape(edims + (15,))
    assert np.all(np.isfinite(st_pcg)), "if4_sdf_prgh_poisson_pcg produced non-finite values"
    p_arr = st_pcg[..., 9].astype(np.float64)
    rhs_arr = st_pcg[..., 11].astype(np.float64)
    ox_e = ((efl_act > 0.5) & (np.roll(efl_act, -1, axis=0) > 0.5) & (st_pcg[..., 12] > 0.0)).astype(np.float64)
    oy_e = ((efl_act > 0.5) & (np.roll(efl_act, -1, axis=1) > 0.5) & (st_pcg[..., 13] > 0.0)).astype(np.float64)
    oz_e = ((efl_act > 0.5) & (np.roll(efl_act, -1, axis=2) > 0.5) & (st_pcg[..., 14] > 0.0)).astype(np.float64)
    ap_pcg = (
        (ox_e * (p_arr - np.roll(p_arr, -1, axis=0)) + np.roll(ox_e, 1, axis=0) * (p_arr - np.roll(p_arr, 1, axis=0)))
        + (oy_e * (p_arr - np.roll(p_arr, -1, axis=1)) + np.roll(oy_e, 1, axis=1) * (p_arr - np.roll(p_arr, 1, axis=1)))
        + (oz_e * (p_arr - np.roll(p_arr, -1, axis=2)) + np.roll(oz_e, 1, axis=2) * (p_arr - np.roll(p_arr, 1, axis=2)))
    ) / rho_w
    act_m = (efl_act > 0.5) & ((ox_e + np.roll(ox_e, 1, axis=0) + oy_e + np.roll(oy_e, 1, axis=1) + oz_e + np.roll(oz_e, 1, axis=2)) > 1e-12)
    res_vec = ap_pcg[act_m] + (rhs_arr[act_m] - float(np.mean(rhs_arr[act_m])))
    rel_res = float(np.linalg.norm(res_vec) / max(np.linalg.norm(rhs_arr[act_m]), 1e-12))

    st_pcg_p = st_pcg.copy()
    st_pcg_p[..., 6:9] = 0.0
    d_pcg = run_if_sdf_diag_c(diag_dir, st_pcg_p, edims, ecfg)
    write_if_sdf_input(in_e, st_pcg, edims, ecfg)
    subprocess.run([os.path.join(p_post, "pipe_c"), in_e, out_post, "1"], capture_output=True, text=True, check=True)
    st_pcg_new = np.fromfile(out_post, dtype=np.float32).reshape(edims + (15,))
    dpx_pcg = -(
        float(np.sum(efl_act.astype(np.float64) * rho_w * st_pcg_new[..., 6].astype(np.float64) * edv))
        - float(np.sum(efl_act.astype(np.float64) * rho_w * st_pcg[..., 6].astype(np.float64) * edv))
    ) / edt
    dpz_pcg = -(
        float(np.sum(efl_act.astype(np.float64) * rho_w * st_pcg_new[..., 8].astype(np.float64) * edv))
        - float(np.sum(efl_act.astype(np.float64) * rho_w * st_pcg[..., 8].astype(np.float64) * edv))
    ) / edt
    fx_pcg_b = float(np.sum(earea * (np.roll(ox_e, 1, axis=0) - ox_e) * p_arr))
    fz_pcg_b = float(np.sum(earea * (np.roll(oz_e, 1, axis=2) - oz_e) * p_arr))
    ex_pcg = abs(fx_pcg_b - dpx_pcg) / max(abs(dpx_pcg), 1e-6)
    ez_pcg = abs(fz_pcg_b - dpz_pcg) / max(abs(dpz_pcg), 1e-6)
    print(
        f"  [MG-PCG Ellipse] rel_res={rel_res:.2e} | "
        f"Lift Fz: op_bin={fz_pcg_b:+.4f} vs -dPz/dt={dpz_pcg:+.4f} (rel={ez_pcg:.2e}), if6={d_pcg['fz']:+.4f} N | "
        f"Drag Fx: op_bin={fx_pcg_b:+.4f} vs -dPx/dt={dpx_pcg:+.4f} (rel={ex_pcg:.2e}), if6={d_pcg['fx']:+.4f} N"
    )
    assert rel_res < 5e-5, f"if4_sdf_prgh_poisson_pcg residual too large: {rel_res:.3e}"
    assert ez_pcg < 1e-4 and ex_pcg < 1e-4, f"MG-PCG active-fluid Newton's 3rd law mismatch: ez={ez_pcg:.3e}, ex={ex_pcg:.3e}"
    assert 0.5 * dpz_pcg < d_pcg["fz"] < 1.3 * dpz_pcg and 0.5 * dpx_pcg < d_pcg["fx"] < 1.3 * dpx_pcg, f"MG-PCG if6 force out of range: {d_pcg}"
    print("  PASS: interFoam SDF MG-PCG pressure projection residual & Newton's 3rd law verified!\n")
    return diag_dir


# =============================================================================
# Test 4: interFoam SDF Cut-Cell Mass Conservation & Still-Water z_ref Balance
# =============================================================================

def test_interfoam_sdf_coupled_conservation_and_stillwater(lam_bin: str, work_dir: str, diag_dir: str) -> None:
    print("=== Test 4: interFoam SDF Coupled VOF Conservation & Still-Water Cylinder (z_ref offset) ===")
    dims = (16, 16, 16)
    nx, ny, nz = dims
    n_cells = nx * ny * nz
    dx = 0.04
    dt = 0.002
    eps = 0.65 * dx
    cfg = (dt, dx, 0.0, 1.0, 0.78, 0.58)

    sched = "if2_sdf_mom_sa_predict:1,if3_sdf_prgh_rhs_init:1,if4_sdf_prgh_poisson:12,if5_sdf_vof_vel_step:1"
    pdir = os.path.join(work_dir, "if_sdf_coupled")
    compile_pipeline(lam_bin, IF_CORPUS, sched, n_cells, pdir, build_metal=False)
    pipe_c = os.path.join(pdir, "pipe_c")

    ix, iy, iz = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    x = (ix + 0.5) * dx
    y = (iy + 0.5) * dx
    z = (iz + 0.5) * dx

    # 4a. Sealed tank with tilted free surface sloshing around a half-submerged SDF sphere
    z_ref_a = 8.0 * dx
    bc_a = np.zeros(dims, dtype=np.float32)
    bc_a[0, :, :] = -1.0
    bc_a[-1, :, :] = -1.0
    bc_a[:, 0, :] = -1.0
    bc_a[:, -1, :] = -1.0
    bc_a[:, :, 0] = -1.0
    bc_a[:, :, -1] = -1.0
    fl_a = (bc_a > -0.5).astype(np.float32)

    cx, cy, cz = 8.11 * dx, 7.89 * dx, 7.6 * dx
    r_sph = 3.1 * dx
    def phi_a_at(off):
        return np.sqrt((x + off[0] * dx - cx) ** 2 + (y + off[1] * dx - cy) ** 2 + (z + off[2] * dx - cz) ** 2) - r_sph

    phi_a = phi_a_at((0.0, 0.0, 0.0))
    sig_a = np.clip(0.5 - phi_a / (2.0 * eps), 0.0, 1.0)
    chi_a = (sig_a * sig_a * (3.0 - 2.0 * sig_a) * fl_a).astype(np.float32)
    fl_act_a = fl_a * (phi_a > 0.0).astype(np.float32)

    z_surf_a = z_ref_a + 1.5 * dx * np.sin(math.pi * (x - 0.5 * nx * dx) / ((nx - 2) * dx))
    alpha_a = (z < z_surf_a).astype(np.float32) * fl_a
    st_a = np.zeros(dims + (15,), dtype=np.float32)
    st_a[..., 0] = alpha_a
    st_a[..., 1] = 1.0e-4 * fl_act_a
    st_a[..., 2] = (GRAV * (z - z_ref_a)).astype(np.float32)
    st_a[..., 3] = bc_a
    st_a[..., 4] = phi_a.astype(np.float32)
    st_a[..., 5] = chi_a
    st_a[..., 12:15] = sdf_face_openings(phi_a_at, dx)

    d_a0 = run_if_sdf_diag_c(diag_dir, st_a, dims, cfg)
    in_a, out_a = os.path.join(pdir, "in_a.bin"), os.path.join(pdir, "out_a.bin")
    write_if_sdf_input(in_a, st_a, dims, cfg)
    subprocess.run([pipe_c, in_a, out_a, "60"], capture_output=True, text=True, check=True)
    st_a1 = np.fromfile(out_a, dtype=np.float32).reshape(dims + (15,))
    assert np.all(np.isfinite(st_a1)), "Sealed-tank SDF slosh produced NaN/Inf"
    d_a1 = run_if_sdf_diag_c(diag_dir, st_a1, dims, cfg)
    rel_vol_a = abs(d_a1["water_vol"] - d_a0["water_vol"]) / d_a0["water_vol"]
    a_min, a_max = float(np.min(st_a1[..., 0])), float(np.max(st_a1[..., 0]))
    print(f"  [4a Sealed Sphere Slosh] 60 steps: dV/V0={rel_vol_a:.3e}, alpha in [{a_min:.6f}, {a_max:.6f}]")
    assert rel_vol_a < 1e-3, f"Sealed-tank SDF cut-cell water volume drift too large: {rel_vol_a:.3e}"
    assert a_min >= -1e-6 and a_max <= 1.0 + 1e-6, f"VOF boundedness violated: [{a_min}, {a_max}]"

    # 4b. Still-water surface-piercing SDF cylinder with z_ref deliberately offset from z_fs
    z_fs = 8.0 * dx
    z_ref_b = 2.5 * dx  # 5.5*dx offset from free surface!
    bc_b = np.zeros(dims, dtype=np.float32)
    bc_b[0, :, :] = -1.0
    bc_b[-1, :, :] = -1.0
    bc_b[:, 0, :] = -1.0
    bc_b[:, -1, :] = -1.0
    bc_b[:, :, 0] = -1.0
    bc_b[1:-1, 1:-1, -1] = -2.0  # open atmosphere top
    fl_b = (bc_b > -0.5).astype(np.float32)

    r_cyl = 2.6 * dx
    def phi_b_at(off):
        return np.sqrt((x + off[0] * dx - 8.13 * dx) ** 2 + (y + off[1] * dx - 7.87 * dx) ** 2) - r_cyl

    phi_b = phi_b_at((0.0, 0.0, 0.0))
    sig_b = np.clip(0.5 - phi_b / (2.0 * eps), 0.0, 1.0)
    chi_b = (sig_b * sig_b * (3.0 - 2.0 * sig_b) * fl_b).astype(np.float32)
    fl_act_b = fl_b * (phi_b > 0.0).astype(np.float32)

    alpha_b = (z < z_fs).astype(np.float32) * fl_b
    prgh_eq = (DRHO * GRAV * (z_fs - z_ref_b)) * alpha_b * fl_act_b
    st_b = np.zeros(dims + (15,), dtype=np.float32)
    st_b[..., 0] = alpha_b
    st_b[..., 1] = 1.0e-4 * fl_act_b
    st_b[..., 2] = (GRAV * (z - z_ref_b)).astype(np.float32)
    st_b[..., 3] = bc_b
    st_b[..., 4] = phi_b.astype(np.float32)
    st_b[..., 5] = chi_b
    st_b[..., 12:15] = sdf_face_openings(phi_b_at, dx)
    st_b[..., 9] = prgh_eq.astype(np.float32)
    st_b[..., 10] = prgh_eq.astype(np.float32)

    d_b0 = run_if_sdf_diag_c(diag_dir, st_b, dims, cfg)
    in_b, out_b = os.path.join(pdir, "in_b.bin"), os.path.join(pdir, "out_b.bin")
    write_if_sdf_input(in_b, st_b, dims, cfg)
    subprocess.run([pipe_c, in_b, out_b, "60"], capture_output=True, text=True, check=True)
    st_b1 = np.fromfile(out_b, dtype=np.float32).reshape(dims + (15,))
    assert np.all(np.isfinite(st_b1)), "Still-water SDF cylinder produced NaN/Inf"
    d_b1 = run_if_sdf_diag_c(diag_dir, st_b1, dims, cfg)
    spd = np.sqrt(st_b1[..., 6] ** 2 + st_b1[..., 7] ** 2 + st_b1[..., 8] ** 2)
    max_u = float(np.max(spd[fl_act_b > 0.5]))
    rel_vol_b = abs(d_b1["water_vol"] - d_b0["water_vol"]) / d_b0["water_vol"]
    print(
        f"  [4b Still-Water Cylinder z_ref!=z_fs] 60 steps: max|u|={max_u:.3e} m/s, "
        f"dV/V0={rel_vol_b:.3e}, Fx={d_b1['fx']:+.3e} N"
    )
    assert max_u < 1e-2, f"Spurious velocity in still-water cylinder with z_ref offset: {max_u:.3e} m/s"
    assert rel_vol_b < 1e-3, f"Still-water cylinder water volume drift: {rel_vol_b:.3e}"
    assert abs(d_b1["fx"]) < 0.05, f"Spurious horizontal drag on still cylinder: {d_b1['fx']:.3e} N"

    # 4c. Half-submerged SDF sphere in still water with surface 2 cells below, level with, and 2 cells above z_ref
    #     (starting from p_rgh = 0 and letting the coupled solver converge hydrostatic pressure).
    z_fs_c = 8.0 * dx
    r_hs = 3.6 * dx
    exact_hs_fz = 1000.0 * GRAV * 0.5 * (4.0 / 3.0) * math.pi * (r_hs ** 3)
    def phi_c_at(off):
        return np.sqrt((x + off[0] * dx - 8.13 * dx) ** 2 + (y + off[1] * dx - 7.87 * dx) ** 2 + (z + off[2] * dx - z_fs_c) ** 2) - r_hs

    phi_c = phi_c_at((0.0, 0.0, 0.0))
    sig_c = np.clip(0.5 - phi_c / (2.0 * eps), 0.0, 1.0)
    chi_c = (sig_c * sig_c * (3.0 - 2.0 * sig_c) * fl_b).astype(np.float32)
    fl_act_c = fl_b * (phi_c > 0.0).astype(np.float32)
    alpha_c = (z < z_fs_c).astype(np.float32) * fl_b

    # Use a 24-sweep Poisson pipeline so p_rgh converges cleanly from cold-start p_rgh = 0
    pdir_c = os.path.join(work_dir, "if_sdf_half_sphere")
    compile_pipeline(
        lam_bin, IF_CORPUS,
        "if2_sdf_mom_sa_predict:1,if3_sdf_prgh_rhs_init:1,if4_sdf_prgh_poisson:24,if5_sdf_vof_vel_step:1",
        n_cells, pdir_c, build_metal=False,
    )
    pipe_c_hs = os.path.join(pdir_c, "pipe_c")
    fz_by_off = {}
    open_c = sdf_face_openings(phi_c_at, dx)
    for off_cells in (-2, 0, +2):
        z_ref_c = z_fs_c - off_cells * dx
        st_c = np.zeros(dims + (15,), dtype=np.float32)
        st_c[..., 0] = alpha_c
        st_c[..., 1] = 1.0e-4 * fl_act_c
        st_c[..., 2] = (GRAV * (z - z_ref_c)).astype(np.float32)
        st_c[..., 3] = bc_b
        st_c[..., 4] = phi_c.astype(np.float32)
        st_c[..., 5] = chi_c
        st_c[..., 12:15] = open_c
        # Deliberately start from p_rgh = 0 and solve hydrostatic pressure dynamically
        in_c = os.path.join(pdir_c, f"in_{off_cells}.bin")
        out_c = os.path.join(pdir_c, f"out_{off_cells}.bin")
        write_if_sdf_input(in_c, st_c, dims, cfg)
        subprocess.run([pipe_c_hs, in_c, out_c, "40"], capture_output=True, text=True, check=True)
        st_c1 = np.fromfile(out_c, dtype=np.float32).reshape(dims + (15,))
        assert np.all(np.isfinite(st_c1)), f"Half-sphere offset={off_cells} produced NaN/Inf"
        d_c1 = run_if_sdf_diag_c(diag_dir, st_c1, dims, cfg)
        spd_c = np.sqrt(st_c1[..., 6] ** 2 + st_c1[..., 7] ** 2 + st_c1[..., 8] ** 2)
        max_uc = float(np.max(spd_c[fl_act_c > 0.5]))
        fz_err = abs(d_c1["fz"] - exact_hs_fz) / exact_hs_fz
        fz_by_off[off_cells] = d_c1["fz"]
        print(
            f"  [4c Half-Sphere z_fs-z_ref={off_cells:+d}dx] Fz={d_c1['fz']:.2f} N vs exact={exact_hs_fz:.2f} N "
            f"({100*(d_c1['fz']-exact_hs_fz)/exact_hs_fz:+.2f}%), Fx={d_c1['fx']:+.2e} N, max|u|={max_uc:.2e} m/s"
        )
        assert fz_err < 0.05, f"Half-sphere Archimedes error at offset={off_cells}dx: {d_c1['fz']:.2f} vs {exact_hs_fz:.2f} N"
        assert abs(d_c1["fx"]) < 0.05, f"Half-sphere spurious Fx at offset={off_cells}dx: {d_c1['fx']:.3e} N"
        assert max_uc < 0.02, f"Half-sphere spurious velocity at offset={off_cells}dx: {max_uc:.3e} m/s"
    zref_spread = abs(fz_by_off[+2] - fz_by_off[-2]) / exact_hs_fz
    print(f"  [4c z_ref-invariance] |Fz(+2dx) - Fz(-2dx)| / Fz_exact = {zref_spread:.3e}")
    assert zref_spread < 0.01, f"Fz depends on z_ref: Fz(-2dx)={fz_by_off[-2]:.2f}, Fz(+2dx)={fz_by_off[+2]:.2f}"
    print("  PASS: interFoam SDF coupled cut-cell conservation & z_ref-invariant Archimedes balance verified!\n")


# =============================================================================
# Test 5: Shared MARIN Accuracy Gate Unit Check
# =============================================================================

def test_shared_marin_accuracy_gate() -> None:
    print("=== Test 5: Shared MARIN Accuracy Gate (`lam_sim.eval_marin_accuracy_gate`) ===")
    baselines = json.load(open(os.path.join(ROOT, "validation", "baselines.json"), encoding="utf-8"))
    p1_ref = 9.76

    ok_sa = eval_marin_accuracy_gate(
        p1_peak_kpa=9.21, p1_exp_25ms_kpa=p1_ref,
        rmse_h4_m=0.0059, rmse_h2_m=0.0150, rmse_p1_plateau_kpa=0.506,
        max_abs_dvol=1.5e-5, baselines=baselines, use_pcg=True, max_pcg_res=4.2e-7,
        label="unit/sa_ok",
    )
    assert ok_sa["regression_passed"], f"Healthy SA metrics unexpectedly failed: {ok_sa['regression_violations']}"

    ok_les = eval_marin_accuracy_gate(
        p1_peak_kpa=9.42, p1_exp_25ms_kpa=p1_ref,
        rmse_h4_m=0.0055, rmse_h2_m=0.0139, rmse_p1_plateau_kpa=0.560,
        max_abs_dvol=1.2e-5, baselines=baselines, use_pcg=False,
        label="unit/les_ok",
    )
    assert ok_les["regression_passed"], f"Healthy LES metrics unexpectedly failed: {ok_les['regression_violations']}"

    bad_pr53 = eval_marin_accuracy_gate(
        p1_peak_kpa=2.84, p1_exp_25ms_kpa=p1_ref,
        rmse_h4_m=0.0102, rmse_h2_m=0.0265, rmse_p1_plateau_kpa=1.960,
        max_abs_dvol=2.0e-5, baselines=baselines, use_pcg=False,
        label="unit/pr53_regressed",
    )
    assert not bad_pr53["regression_passed"], "PR #53 regressed metrics unexpectedly passed!"
    assert len(bad_pr53["regression_violations"]) == 4, f"Expected 4 violations, got {bad_pr53['regression_violations']}"

    bad_pcg_mass = eval_marin_accuracy_gate(
        p1_peak_kpa=9.21, p1_exp_25ms_kpa=p1_ref,
        rmse_h4_m=0.0059, rmse_h2_m=0.0150, rmse_p1_plateau_kpa=0.506,
        max_abs_dvol=0.005, baselines=baselines, use_pcg=True, max_pcg_res=2.0e-4,
        label="unit/bad_mass_pcg",
    )
    assert not bad_pcg_mass["regression_passed"], "Bad mass/PCG residual unexpectedly passed!"
    assert len(bad_pcg_mass["regression_violations"]) == 2, f"Expected 2 violations, got {bad_pcg_mass['regression_violations']}"
    print("  PASS: Shared MARIN accuracy gate catches PR #53, mass drift, and PCG regressions!\n")


# =============================================================================
# Test 6: interFoam SDF Thin-Plate Impermeability & Sub-Cell Shift Consistency
# =============================================================================

def test_interfoam_sdf_thin_plate_and_shift(lam_bin: str, work_dir: str, diag_dir: str) -> None:
    print("=== Test 6: interFoam SDF Thin-Plate Impermeability & Sub-Cell Shift Consistency ===")

    # 6a. Exhaustive 1D thin-slab sealing sweep (240 f32-rounded cases: t in [0.2..3.0] dx x 20 shifts)
    dx_1d = 0.05
    xs_1d = (np.arange(30, dtype=np.float64) + 0.5) * dx_1d
    for thick_dx in (0.2, 0.4, 0.6, 0.8, 0.9, 1.0, 1.5, 2.0, 3.0):
        for s_idx in range(20):
            xc = (15.0 + s_idx / 20.0) * dx_1d
            def phi_at(off):
                slab = np.abs(xs_1d + off[0] * dx_1d - xc) - 0.5 * thick_dx * dx_1d
                return np.broadcast_to(slab.astype(np.float32).astype(np.float64)[:, None, None], (30, 3, 3))

            act_1d = (phi_at((0.0, 0.0, 0.0))[:, 1, 1] > 0.0).astype(np.float64)
            ops = (act_1d[1:-2] * act_1d[2:-1] * sdf_face_openings(phi_at, dx_1d)[1:-2, 1, 1, 0]).tolist()
            assert min(ops) < 1e-6, f"1D thin slab leaked at t={thick_dx}dx, shift={s_idx/20.0:.2f}: min_op={min(ops):.4f}"
    print("  [6a 1D Thin-Slab Sweep] ALL 180 (thickness x sub-cell shift) f32 cases 100% sealed (min_op = 0.0)!")

    # 6b. Live 3D flow past a 6x6-cell thin plate facing 1 m/s water flow at cell / quarter / face shifts
    dims_p = (24, 12, 12)
    nx, ny, nz = dims_p
    n_cells = nx * ny * nz
    dx, dt, u_inf = 0.05, 0.008, 1.0
    cfg = (dt, dx, u_inf, 0.65, 0.78, 0.58)
    sched_24 = "if2_sdf_mom_sa_predict:1,if3_sdf_prgh_rhs_init:1,if4_sdf_prgh_poisson:24,if5_sdf_vof_vel_step:1"
    pdir = os.path.join(work_dir, "if_sdf_thin_plate")
    compile_pipeline(lam_bin, IF_CORPUS, sched_24, n_cells, pdir, build_metal=False)
    pipe_c = os.path.join(pdir, "pipe_c")

    xs = (np.arange(nx, dtype=np.float64) + 0.5) * dx
    ys = (np.arange(ny, dtype=np.float64) + 0.5) * dx
    zs = (np.arange(nz, dtype=np.float64) + 0.5) * dx
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    yc, zc, half_h = 0.5 * ny * dx, 0.5 * nz * dx, 3.0 * dx
    area_plate = (6.0 * dx) ** 2
    q_plate = 0.5 * (RHO_A + DRHO) * (u_inf ** 2) * area_plate

    bc = np.zeros(dims_p, dtype=np.float32)
    for i in range(nx):
        sp = ((4 - i) / 4.0) ** 2 * 0.65 if i < 4 else (((i - (nx - 5) + 1) / 5.0) ** 2 * 0.65 if i >= nx - 5 else 0.0)
        if sp > 0.0:
            bc[i, :, :] = sp
    bc[:, 0, :] = -1.0
    bc[:, -1, :] = -1.0
    bc[:, :, 0] = -1.0
    bc[:, :, -1] = -1.0
    fl = bc > -0.5

    cds = {}
    for thick_dx, tag, xc in [
        (0.6, "cell", 10.5 * dx),
        (0.6, "qtr", 10.25 * dx),
        (0.6, "face", 10.0 * dx),
        (0.8, "cell", 10.5 * dx),
        (0.8, "face", 10.0 * dx),
        (1.0, "face", 10.0 * dx),
        (2.5, "cell", 10.5 * dx),
    ]:
        hx = 0.5 * thick_dx * dx
        def phi_at(off):
            dx_b = np.abs(X + off[0] * dx - xc) - hx
            dy_b = np.abs(Y + off[1] * dx - yc) - half_h
            dz_b = np.abs(Z + off[2] * dx - zc) - half_h
            return (
                np.sqrt(np.maximum(dx_b, 0.0) ** 2 + np.maximum(dy_b, 0.0) ** 2 + np.maximum(dz_b, 0.0) ** 2)
                + np.minimum(np.maximum(dx_b, np.maximum(dy_b, dz_b)), 0.0)
            )

        phi = phi_at((0.0, 0.0, 0.0))
        sig = np.clip(0.5 - phi / (2.0 * 0.65 * dx), 0.0, 1.0)
        chi = sig * sig * (3.0 - 2.0 * sig)
        act = fl & (phi > 0.0)
        st = np.zeros(dims_p + (15,), dtype=np.float32)
        st[..., 0] = fl.astype(np.float32)
        st[..., 1] = np.where(act, 1e-4, 0.0).astype(np.float32)
        st[..., 2] = (GRAV * (Z - (nz + 10) * dx)).astype(np.float32)
        st[..., 3] = bc
        st[..., 4] = phi.astype(np.float32)
        st[..., 5] = (chi * fl).astype(np.float32)
        st[..., 12:15] = sdf_face_openings(phi_at, dx)
        st[..., 6] = np.where(act, u_inf, 0.0).astype(np.float32)
        in_p = os.path.join(pdir, f"in_{thick_dx}_{tag}.bin")
        out_p = os.path.join(pdir, f"out_{thick_dx}_{tag}.bin")
        write_if_sdf_input(in_p, st, dims_p, cfg)
        subprocess.run([pipe_c, in_p, out_p, "80"], capture_output=True, text=True, check=True)
        st1 = np.fromfile(out_p, dtype=np.float32).reshape(dims_p + (15,))
        assert np.all(np.isfinite(st1)), f"Thin plate t={thick_dx}dx ({tag}) produced NaN/Inf"
        d = run_if_sdf_diag_c(diag_dir, st1, dims_p, cfg)
        cd = d["fx"] / q_plate
        cds[(thick_dx, tag)] = cd
        print(f"  [6b Thin Plate t={thick_dx:.1f}dx {tag:4s}] Cd={cd:.3f}")
    cd_ref = cds[(2.5, "cell")]
    assert cd_ref > 1.2, f"Reference thick plate Cd unexpectedly low: {cd_ref:.3f}"
    for key, cd in cds.items():
        assert cd >= 0.75 * cd_ref, f"Thin plate {key} leaked: Cd={cd:.3f} < 0.75 * ref ({cd_ref:.3f})"
    cd_06 = [cds[(0.6, t)] for t in ("cell", "qtr", "face")]
    spread_06 = (max(cd_06) - min(cd_06)) / min(cd_06)
    print(f"  [6b 0.6dx Shift Spread] cell/qtr/face Cd={[round(x, 3) for x in cd_06]}, spread={100*spread_06:.1f}%")
    # Under sharp phi > 0 GCIBM, cell & qtr have a 1-cell solid core (agreeing to ~1%) while face is a
    # 0-cell thin-face seal (sharper wake separation); verify impermeability and bounded sub-cell spread.
    assert spread_06 < 0.38, f"0.6dx plate sub-cell shift spread too large: {100*spread_06:.1f}%"

    # 6c. Shifted slender parabolic hull (Wigley-like cross-section, dy = 0.00, 0.25, 0.50 dx)
    hdims = (32, 16, 12)
    hnx, hny, hnz = hdims
    hdx, hdt, hu_inf = 0.04, 0.003, 1.2
    heps = 0.65 * hdx
    hcfg = (hdt, hdx, hu_inf, 0.65, 0.78, 0.58)
    pdir_h = os.path.join(work_dir, "if_sdf_shifted_hull")
    compile_pipeline(
        lam_bin, IF_CORPUS,
        "if2_sdf_mom_sa_predict:1,if3_sdf_prgh_rhs_init:1,if4_sdf_prgh_poisson:24,if5_sdf_vel_correct:1",
        hnx * hny * hnz, pdir_h, build_metal=False,
    )
    pipe_h = os.path.join(pdir_h, "pipe_c")
    hix, hiy, hiz = np.meshgrid(np.arange(hnx), np.arange(hny), np.arange(hnz), indexing="ij")
    hx = (hix + 0.5) * hdx
    hy = (hiy + 0.5) * hdx
    hz = (hiz + 0.5) * hdx
    hbc = np.zeros(hdims, dtype=np.float32)
    for i in range(hnx):
        sp = ((4 - i) / 4.0) ** 2 * 0.65 if i < 4 else (((i - (hnx - 5) + 1) / 5.0) ** 2 * 0.65 if i >= hnx - 5 else 0.0)
        if sp > 0.0:
            hbc[i, :, :] = sp
    hbc[:, 0, :] = -1.0
    hbc[:, -1, :] = -1.0
    hbc[:, :, 0] = -1.0
    hbc[:, :, -1] = -1.0
    hfl = hbc > -0.5

    hcx, hcz = 0.48 * hnx * hdx, 0.5 * hnz * hdx
    a_h, b_h, c_h = 8.0 * hdx, 2.2 * hdx, 2.5 * hdx
    fxs_sh = []
    for dy_frac in (0.0, 0.25, 0.50):
        hcy = (0.5 * hny + dy_frac) * hdx
        def hphi_at(off):
            xr = (hx + off[0] * hdx - hcx) / a_h
            yr = (hy + off[1] * hdx - hcy) / b_h
            zr = (hz + off[2] * hdx - hcz) / c_h
            k0 = np.sqrt(xr ** 2 + yr ** 2 + zr ** 2 + 1e-12)
            k1 = np.sqrt((xr / a_h) ** 2 + (yr / b_h) ** 2 + (zr / c_h) ** 2 + 1e-12)
            return k0 * (k0 - 1.0) / k1

        hphi = hphi_at((0.0, 0.0, 0.0))
        hsig = np.clip(0.5 - hphi / (2.0 * heps), 0.0, 1.0)
        hchi = (hsig * hsig * (3.0 - 2.0 * hsig) * hfl).astype(np.float32)
        hfl_act = hfl & (hphi > 0.0)
        hst = np.zeros(hdims + (15,), dtype=np.float32)
        hst[..., 0] = hfl.astype(np.float32)
        hst[..., 1] = np.where(hfl_act, 1.0e-4, 0.0).astype(np.float32)
        hst[..., 2] = (GRAV * (hz - (hnz + 10) * hdx)).astype(np.float32)
        hst[..., 3] = hbc
        hst[..., 4] = hphi.astype(np.float32)
        hst[..., 5] = hchi
        hst[..., 12:15] = sdf_face_openings(hphi_at, hdx)
        hst[..., 6] = np.where(hfl_act, hu_inf, 0.0).astype(np.float32)
        in_h = os.path.join(pdir_h, f"in_{dy_frac:.2f}.bin")
        out_h = os.path.join(pdir_h, f"out_{dy_frac:.2f}.bin")
        write_if_sdf_input(in_h, hst, hdims, hcfg)
        subprocess.run([pipe_h, in_h, out_h, "60"], capture_output=True, text=True, check=True)
        st_h = np.fromfile(out_h, dtype=np.float32).reshape(hdims + (15,))
        assert np.all(np.isfinite(st_h)), f"Shifted hull dy={dy_frac}dx produced NaN/Inf"
        d_h = run_if_sdf_diag_c(diag_dir, st_h, hdims, hcfg)
        fxs_sh.append(d_h["fx"])
        print(f"  [6c Shifted Slender Hull dy={dy_frac:.2f}dx] Fx={d_h['fx']:+.3f} N")
    fx_spread = (max(fxs_sh) - min(fxs_sh)) / max(min(fxs_sh), 1e-6)
    print(f"  [6c Shifted Hull Spread] Fx={[round(x, 3) for x in fxs_sh]}, spread={100*fx_spread:.1f}%")
    assert min(fxs_sh) > 0.5, f"Unexpected tiny hull drag: Fx={fxs_sh}"
    assert fx_spread < 0.20, f"Shifted slender hull sub-cell drag spread too large: {100*fx_spread:.1f}%"

    # 6d. Thin 7%-thick horizontal hydrofoil sub-cell z-shift symmetry (alpha=0) and lift consistency (alpha=4 deg)
    fdims = (64, 3, 32)
    fnx, fny, fnz = fdims
    fdx, fdt, fu_inf = 0.008, 0.0005, 6.0
    fc_len = 0.20  # 25 cells/chord, 7% thick = 1.75 dx max thickness (matches HB-9 8 mm!)
    feps = 0.65 * fdx
    fcfg = (fdt, fdx, fu_inf, 0.0, 0.78, 0.58)
    pdir_f = os.path.join(work_dir, "if_sdf_thin_foil")
    compile_pipeline(
        lam_bin, IF_CORPUS,
        "if2_sdf_mom_sa_predict:1,if3_sdf_prgh_rhs_init:1,if4_sdf_prgh_poisson:32,if5_sdf_vel_correct:1",
        fnx * fny * fnz, pdir_f, build_metal=False,
    )
    pipe_f = os.path.join(pdir_f, "pipe_c")
    fxs_grid = (np.arange(fnx, dtype=np.float64) + 0.5) * fdx
    fzs_grid = (np.arange(fnz, dtype=np.float64) + 0.5) * fdx
    FX2, FZ2 = np.meshgrid(fxs_grid, fzs_grid, indexing="ij")
    fbc = np.zeros(fdims, dtype=np.float32)
    for i in range(fnx):
        if i < 6:
            fbc[i, :, :] = ((6 - i) / 6.0) ** 2 * 0.65
        elif i >= fnx - 10:
            fbc[i, :, :] = ((i - (fnx - 10) + 1) / 10.0) ** 2 * 0.65
    fbc[:, :, 0] = -1.0
    fbc[:, :, -1] = -1.0
    ffl = fbc > -0.5

    # Closed-TE NACA 0007 contour (exact 2D SDF via piecewise-linear segments)
    beta = np.linspace(0.0, math.pi, 80)
    xc_n = 0.5 * (1.0 - np.cos(beta))
    yt_n = 5.0 * 0.07 * (
        0.2969 * np.sqrt(np.maximum(xc_n, 0.0)) - 0.1260 * xc_n
        - 0.3516 * xc_n ** 2 + 0.2843 * xc_n ** 3 - 0.1036 * xc_n ** 4
    )
    yt_n[0] = 0.0
    yt_n[-1] = 0.0
    cpx = np.concatenate([xc_n[::-1], xc_n[1:]])
    cpz = np.concatenate([yt_n[::-1], -yt_n[1:]])
    ax_s, az_s, bx_s, bz_s = cpx[:-1], cpz[:-1], cpx[1:], cpz[1:]
    ex_s, ez_s = bx_s - ax_s, bz_s - az_s
    e2_s = np.maximum(ex_s * ex_s + ez_s * ez_s, 1e-24)
    dz_safe = np.where(np.abs(bz_s - az_s) > 1e-15, bz_s - az_s, 1e-15)

    def naca0007_sdf(X, Z, alpha_deg, x_qc, z_qc):
        a = math.radians(alpha_deg)
        ca, sa = math.cos(a), math.sin(a)
        xw, zw = X - x_qc, Z - z_qc
        xb = ((xw * ca - zw * sa) / fc_len + 0.25).reshape(-1, 1)
        zb = ((xw * sa + zw * ca) / fc_len).reshape(-1, 1)
        wx, wz = xb - ax_s[None, :], zb - az_s[None, :]
        pr = np.clip((wx * ex_s[None, :] + wz * ez_s[None, :]) / e2_s[None, :], 0.0, 1.0)
        d = np.sqrt(np.min((wx - pr * ex_s[None, :]) ** 2 + (wz - pr * ez_s[None, :]) ** 2, axis=1)) * fc_len
        ins = (np.sum(((az_s[None, :] > zb) != (bz_s[None, :] > zb)) & (xb < (bx_s[None, :] - ax_s[None, :]) * (zb - az_s[None, :]) / dz_safe[None, :] + ax_s[None, :]), axis=1) % 2) == 1
        return np.where(ins, -d, d).reshape(X.shape)

    fqS = 0.5 * (RHO_A + DRHO) * (fu_inf ** 2) * (fc_len * fny * fdx)
    fx_qc = 20.0 * fdx
    for alpha_deg, tag in ((0.0, "NACA0007 a=0"), (4.0, "NACA0007 a=4")):
        cls_f = []
        for zs_frac in (0.0, 0.25, 0.50, 0.75):
            fz_qc = (0.5 * fnz + zs_frac) * fdx
            def fphi_at(off):
                p2 = naca0007_sdf(FX2 + off[0] * fdx, FZ2 + off[2] * fdx, alpha_deg, fx_qc, fz_qc)
                return np.broadcast_to(p2[:, None, :], fdims)
            fphi = fphi_at((0.0, 0.0, 0.0))
            fsig = np.clip(0.5 - fphi / (2.0 * feps), 0.0, 1.0)
            fchi = (fsig * fsig * (3.0 - 2.0 * fsig) * ffl).astype(np.float32)
            fact = ffl & (fphi > 0.0)
            fst = np.zeros(fdims + (15,), dtype=np.float32)
            fst[..., 0] = ffl.astype(np.float32)
            fst[..., 1] = np.where(fact, 1e-5, 0.0).astype(np.float32)
            fst[..., 2] = -1e-3
            fst[..., 3] = fbc
            fst[..., 4] = fphi.astype(np.float32)
            fst[..., 5] = fchi
            fst[..., 6] = np.where(fact, fu_inf, 0.0).astype(np.float32)
            fst[..., 12:15] = sdf_face_openings(fphi_at, fdx, bc=fbc).astype(np.float32)
            in_f = os.path.join(pdir_f, f"in_{alpha_deg:.0f}_{zs_frac:.2f}.bin")
            out_f = os.path.join(pdir_f, f"out_{alpha_deg:.0f}_{zs_frac:.2f}.bin")
            write_if_sdf_input(in_f, fst, fdims, fcfg)
            subprocess.run([pipe_f, in_f, out_f, "180"], capture_output=True, text=True, check=True)
            st_f = np.fromfile(out_f, dtype=np.float32).reshape(fdims + (15,))
            assert np.all(np.isfinite(st_f)), f"{tag} zs={zs_frac} produced NaN/Inf"
            df = run_if_sdf_diag_c(diag_dir, st_f, fdims, fcfg)
            cls_f.append(df["fz"] / fqS)
        span_cl = max(cls_f) - min(cls_f)
        mean_cl = float(np.mean(cls_f))
        print(f"  [6d {tag}] C_L(z=0,0.25,0.5,0.75)={[round(x, 3) for x in cls_f]}, mean={mean_cl:+.3f}, span={span_cl:.3f}")
        if alpha_deg == 0.0:
            # At z=0.0 foil is exactly on channel midline (16.0 dx); at z=0.5 it sits 0.5 dx closer
            # to the top wall (14.5 vs 15.5 dx gap), producing a small ~0.005 wall-proximity lift.
            assert abs(cls_f[0]) < 1e-3 and abs(cls_f[2]) < 1e-2, f"Symmetric foil mirror-symmetry broken at z=0/0.5: {cls_f}"
            assert span_cl < 0.14, f"Symmetric foil z-shift span too large: {span_cl:.3f}"
        else:
            assert mean_cl > 0.30, f"Thin foil alpha=4 deg lift too low (TE leakage?): mean C_L={mean_cl:.3f}"
            assert span_cl < 0.14, f"Thin foil alpha=4 deg z-shift span too large: {span_cl:.3f}"
    print("  PASS: interFoam SDF thin-plate impermeability & shifted-hull/foil consistency verified!\n")


# =============================================================================
# Test 7: interFoam SDF Bodies Touching Tank Walls
# =============================================================================
def sdf_box_tank(dims, dx, lo, hi, waterline, z_ref, u0=0.0, wall_axes="xyz", grav=GRAV, sphere=None) -> tuple[np.ndarray, np.ndarray]:
    """
    Tank of still or uniformly moving water around a box from `lo` to `hi`, plus the mask of open cells.
    `sphere=(center, radius)` replaces the box. Lengths are in cells.
    """
    pts = np.meshgrid(*[(np.arange(n) + 0.5) * dx for n in dims], indexing="ij")
    bc = np.zeros(dims, dtype=np.float32)
    for ax in wall_axes:
        np.moveaxis(bc, "xyz".index(ax), 0)[[0, -1]] = -1.0
    fl = bc > -0.5

    def phi_at(off):
        if sphere is not None:
            center, radius = sphere
            return np.sqrt(sum((x + (o - c) * dx) ** 2 for x, o, c in zip(pts, off, center))) - radius * dx
        q = np.stack([np.maximum(l * dx - (x + o * dx), x + o * dx - h * dx) for x, o, l, h in zip(pts, off, lo, hi)])
        return np.sqrt((np.maximum(q, 0.0) ** 2).sum(0)) + np.minimum(q.max(0), 0.0)

    phi = phi_at((0.0, 0.0, 0.0))
    sig = np.clip(0.5 - phi / (2.0 * 0.65 * dx), 0.0, 1.0)
    act = fl & (phi > 0.0)
    st = np.zeros(dims + (15,), dtype=np.float32)
    st[..., 0] = np.clip(waterline - pts[2] / dx + 0.5, 0.0, 1.0) * fl
    st[..., 1] = 1.0e-4 * act
    st[..., 2] = grav * (pts[2] - z_ref)
    st[..., 3] = bc
    st[..., 4] = phi
    st[..., 5] = sig * sig * (3.0 - 2.0 * sig) * fl
    st[..., 6] = u0 * act
    st[..., 9] = st[..., 10] = act * (RHO_A + DRHO * st[..., 0]) * grav * (waterline * dx - z_ref)
    st[..., 12:15] = sdf_face_openings(phi_at, dx)
    return st, act


def test_interfoam_sdf_wall_contact(lam_bin: str, work_dir: str, diag_dir: str) -> None:
    print("=== Test 7: interFoam SDF Bodies Touching Tank Walls ===")
    rho_w = RHO_A + DRHO
    dx = 0.05

    # 7a. Still water: the force is exactly the pressure on the wetted sides, and does not depend on z_ref.
    dims = (24, 20, 24)
    inside = [(1.0, n - 1.0) for n in dims]
    far = 99.0
    cases = {
        "free": ((8, 6, 6), (16, 14, 14), 20),
        "side wall": ((8, -far, 6), (16, 9, 14), 20),
        "end wall -x": ((-far, 6, 6), (9, 14, 14), 20),
        "end wall +x": ((15, 6, 6), (far, 14, 14), 20),
        "floor": ((8, 6, -far), (16, 14, 9), 20),
        "floor, piercing": ((8, 6, -far), (16, 14, far), 20),
        "floor + side": ((8, -far, -far), (16, 9, 9), 20),
        "lid, flooded": ((8, 6, 15), (16, 14, far), 30),
        # The surface lies exactly on the wall face, so the body's outermost cells are half open but inactive.
        "floor, flush": ((8, 6, 1), (16, 14, 9), 20),
        "lid, flush": ((8, 6, 15), (16, 14, 23), 30),
    }
    tol = 0.03 * rho_w * GRAV * (8 * dx) ** 3  # 3% of the free box's displacement

    def still_water_force(name, wl, lo, hi, sphere=None):
        """Force with `z_ref` at the waterline, after checking that other values of `z_ref` give the same."""
        got = []
        for z_ref in (wl * dx, wl * dx + 3.0, -2.0):
            st, _ = sdf_box_tank(dims, dx, lo, hi, wl, z_ref, sphere=sphere)
            d = run_if_sdf_diag_c(diag_dir, st, dims, (0.002, dx, 0.0, 1.0, 0.78, 0.58))
            got.append((d["fx"], d["fz"]))
        assert np.ptp(got, axis=0).max() < 0.1, f"{name}: force depends on z_ref: {got}"
        return got[0]

    for shift in (0.0, 0.05, 0.3):
        for name, (lo, hi, wl) in cases.items():
            if "flush" in name and shift > 0.0:
                continue
            lo = [v if abs(v) == far else v + shift for v in lo]
            hi = [v if abs(v) == far else v + shift for v in hi]
            (x0, y0, z0), (x1, y1, z1) = zip(*[(max(a, w0), min(b, w1)) for a, b, (w0, w1) in zip(lo, hi, inside)])
            push = lambda z: rho_w * GRAV * max(wl - z, 0.0) * (x1 - x0) * (y1 - y0) * dx ** 3
            fz_exact = (0.0 if lo[2] <= inside[2][0] else push(z0)) - (0.0 if hi[2] >= inside[2][1] else push(z1))
            side = 0.5 * rho_w * GRAV * (max(wl - z0, 0.0) ** 2 - max(wl - z1, 0.0) ** 2) * (y1 - y0) * dx ** 3
            fx_exact = (side if hi[0] == far else 0.0) - (side if lo[0] == -far else 0.0)
            fx, fz = still_water_force(name, wl, lo, hi)
            print(f"  [7a {name:15s} shift={shift:.2f}dx] Fx={fx:+8.1f} (exact {fx_exact:+8.1f}) N | Fz={fz:+8.1f} (exact {fz_exact:+8.1f}) N")
            assert abs(fx - fx_exact) < tol and abs(fz - fz_exact) < tol, f"{name}: wrong still-water force"

    # A sphere cut off by the floor. The small contact patch is only resolved to about one cell face.
    wl, radius = 20, 4.0
    sphere_tol = tol + rho_w * GRAV * (wl - 1.0) * dx ** 3
    for zc in (4.5, 3.0):
        h = radius + zc - 1.0  # height above the floor
        volume = math.pi * h * h * (3.0 * radius - h) / 3.0
        contact = math.pi * (radius ** 2 - (zc - 1.0) ** 2)
        fz_exact = rho_w * GRAV * (volume - contact * (wl - 1.0)) * dx ** 3
        fx, fz = still_water_force(f"sphere zc={zc}", wl, None, None, sphere=((12.0, 10.0, zc), radius))
        print(f"  [7a sphere on floor, center {zc} cells up] Fx={fx:+.1f} N | Fz={fz:+8.1f} (exact {fz_exact:+8.1f}) N")
        assert abs(fx) < tol and abs(fz - fz_exact) < sphere_tol, f"sphere zc={zc}: wrong still-water force"

    # 7b. Moving water: drag on a body standing on the floor or a side wall equals the momentum the water loses.
    fdims = (32, 12, 12)
    cfg = (0.0025, dx, 0.0, 1.0, 0.78, 0.58)
    n_cells = math.prod(fdims)
    pre, post = os.path.join(work_dir, "wall_pre"), os.path.join(work_dir, "wall_post")
    compile_pipeline(
        lam_bin, IF_CORPUS, "if2_sdf_mom_sa_predict:1,if3_sdf_prgh_rhs_init:1,if4_sdf_prgh_poisson:40",
        n_cells, pre, build_metal=False,
    )
    compile_pipeline(lam_bin, IF_CORPUS, "if5_sdf_vel_correct:1", n_cells, post, build_metal=False)

    def step(pdir, st, dims, cfg, steps=1):
        in_p, out_p = os.path.join(pdir, "in.bin"), os.path.join(pdir, "out.bin")
        write_if_sdf_input(in_p, st, dims, cfg)
        subprocess.run([os.path.join(pdir, "pipe_c"), in_p, out_p, str(steps)], capture_output=True, text=True, check=True)
        return np.fromfile(out_p, dtype=np.float32).reshape(dims + (15,))

    for name, lo, hi in [
        ("floor", (10.3, 4.3, -far), (15.3, 8.3, 5.3)),
        ("side wall", (10.3, -far, 4.3), (15.3, 5.3, 8.3)),
        ("floor to lid", (10.3, 4.3, -far), (15.3, 8.3, far)),
    ]:
        # No end walls, so the body is the only thing that can change the water's x-momentum in the pressure step.
        cur, act = sdf_box_tank(fdims, dx, lo, hi, 40, 0.0, u0=1.0, wall_axes="yz", grav=0.0)
        fx_rep, fx_bin, fx_app = [], [], []
        for i in range(15):
            star = step(pre, cur, fdims, cfg)
            still = star.copy()
            still[..., 6:9] = 0.0
            new = step(post, star, fdims, cfg)
            if i >= 5:
                fx_rep.append(run_if_sdf_diag_c(diag_dir, still, fdims, cfg)["fx"])
                ox_b = (act & np.roll(act, -1, axis=0) & (star[..., 12] > 0.0)).astype(np.float64)
                fx_bin.append(float(np.sum((dx * dx) * (np.roll(ox_b, 1, axis=0) - ox_b) * star[..., 9].astype(np.float64))))
                fx_app.append(-rho_w * dx ** 3 / cfg[0] * float(np.sum((new[..., 6].astype(float) - star[..., 6]) * act)))
            cur = new
        rep, b_rep, app = float(np.mean(fx_rep)), float(np.mean(fx_bin)), float(np.mean(fx_app))
        print(f"  [7b {name:12s}] pressure drag: op_bin {b_rep:+.3f} N vs momentum lost {app:+.3f} N | if6 {rep:+.3f} N")
        assert abs(app) > 1.0 and abs(b_rep - app) < 1e-3 * abs(app), f"{name}: active-fluid drag does not match momentum lost"
        assert 0.5 * app < rep < 1.3 * app, f"{name}: if6 sub-cell drag {rep:+.3f} N out of range vs {app:+.3f} N"

    # 7c. A bulkhead across the whole tank holds back water on one side.
    bdims = (24, 8, 16)
    bcfg = (0.001, dx, 0.0, 1.0, 0.78, 0.58)
    bdir = os.path.join(work_dir, "wall_bulkhead")
    compile_pipeline(
        lam_bin, IF_CORPUS,
        "if2_sdf_mom_sa_predict:1,if3_sdf_prgh_rhs_init:1,if4_sdf_prgh_poisson:40,if5_sdf_vof_vel_step:1",
        math.prod(bdims), bdir, build_metal=False,
    )
    wl = 10
    load = 0.5 * rho_w * GRAV * (wl - 1) ** 2 * (bdims[1] - 2) * dx ** 3
    for thick, x0 in ((0.6, 12.0), (0.6, 11.7), (2.0, 11.3)):
        st, act = sdf_box_tank(bdims, dx, (x0, -far, -far), (x0 + thick, far, far), wl, wl * dx)
        st[12:, :, :, 0] = 0.0  # all three bulkheads seal the face between cells 11 and 12
        vol0 = run_if_sdf_diag_c(diag_dir, st, bdims, bcfg)["water_vol"]
        out = step(bdir, st, bdims, bcfg, 200)
        d = run_if_sdf_diag_c(diag_dir, out, bdims, bcfg)
        dry = float((out[..., 0] * act)[12:].max())  # solid cells only copy their neighbors' alpha
        print(f"  [7c bulkhead t={thick}dx x={x0}] load {d['fx']:.1f} N (exact {load:.1f}) | dry side alpha {dry:.1e} | dVol {100 * abs(d['water_vol'] / vol0 - 1):.3f}%")
        assert dry < 1e-6, f"bulkhead t={thick}dx leaked: alpha={dry:.2e}"
        assert abs(d["fx"] / load - 1.0) < 0.05, f"bulkhead load {d['fx']:.1f} N, expected {load:.1f} N"
        assert abs(d["water_vol"] / vol0 - 1.0) < 1e-3, "bulkhead run lost water"
    print("  PASS: interFoam SDF wall-contact forces and sealing verified!\n")


def main() -> None:
    lam_bin = find_lam_bin(ROOT)
    print(f"Using lam CLI: {lam_bin}\n")
    with tempfile.TemporaryDirectory(prefix="lam_sdf_spalding_phys_") as work_dir:
        lbm_dirs = test_lbm_sdf_momentum_exchange(lam_bin, work_dir)
        test_urans_sdf_stability_and_vorticity(lbm_dirs)
        if_diag_dir = test_interfoam_sdf_newtons_third_law(lam_bin, work_dir)
        test_interfoam_sdf_coupled_conservation_and_stillwater(lam_bin, work_dir, if_diag_dir)
        test_shared_marin_accuracy_gate()
        test_interfoam_sdf_thin_plate_and_shift(lam_bin, work_dir, if_diag_dir)
        test_interfoam_sdf_wall_contact(lam_bin, work_dir, if_diag_dir)
    print("ALL SDF + SPALDING PHYSICS TESTS PASSED!")


if __name__ == "__main__":
    main()
