#!/usr/bin/env python3
"""
V&V [A2] (Issue #238): Method of Manufactured Solutions (MMS) and BC / Symmetry /
Domain-Size / GCIBM Grid-Shift Consistency Verification Suite for Core PDE Solvers.

Implements Oberkampf & Trucano (2002, SAND2002-0529 §3.4.3) code-verification checks
directly on unmodified production Laminate v2 kernels (`lam_interfoam` & `lam_hullwave`):

  1. interfoam_proj   — 3-grid Helmholtz-Hodge projection MMS (`if3 -> if4_pcg -> if5`):
                        (a) Uniform periodic 2D-in-3D slab (16, 32, 64): p_rgh & u_sol order ~2
                        (b) Rectilinear stretched periodic slab (smooth diffeomorphism, 16, 32, 64):
                            p_rgh & u_sol order ~2
                        (c) Closed-wall Neumann BC box (`bc = -1`, 16, 32, 64): wall BC order ~2
  2. interfoam_mom    — 3-grid Momentum + Menter k-omega SST operator MMS & Taylor-Green vortex:
                        (a) Uniform `if2_sdf_mom_les_predict` & `if2_sdf_mom_sst_predict` spatial
                            operator MMS (16, 32, 64): advection+SGS order ~1.5-2, pure rank-1
                            shear molecular viscous diffusion order ~2 (Vreman B_beta = 0),
                            SST k/omega diffusion+F1 order ~2, SST production+F1/F2+Larsen-Fuhrman
                            order ~2, and SST upwind advection order ~1
                        (b) Stretched `if2_sdf_stretched_mom_les_predict` & `..._sst_predict`
                            spatial operator MMS (16, 32, 64)
                        (c) Multi-step 2D Taylor-Green vortex unbiased 3-grid temporal
                            self-convergence (N_steps = 4, 8, 16): observed order q~ ~ 1.0
  3. hullwave_laplace — 3-grid 3D wavy sigma-grid elliptic Laplace MMS (`hw1_cutcell_assemble_f64`
                        + `hw1_cutcell_solve_f64`, `useCross = 1`) with non-flat free surface
                        eta*(x, y) and non-harmonic phi*(x, y, z) on uniform & stretched sigma
                        (9^3, 17^3, 33^3): observed order p~ ~ 2.0
  4. hullwave_fs_wls  — 3-grid nonlinear Zakharov free-surface BC MMS (`hw_fs_rhs_f64`,
                        9^3 -> 17^3 -> 33^3, observed order ~4.0) + Degree-3 harmonic WLS
                        surface reconstruction MMS (`hw_wls_eval_f64` on submerged sphere,
                        observed order >= 3.0 on phi, >= 2.0 on grad phi)
  5. consistency      — Boundary-condition & symmetry consistency checks (§3.4.3 p. 50):
                        (a) `lam_hullwave` full-domain vs half-domain y=0 symmetry plane
                        (b) `lam_hullwave` unbounded far-field domain-size truncation sweep
                            (W = 0.5, 0.8, 1.1 m vs W_ref = 1.5 m)
                        (c) `lam_interfoam` reflection symmetry on symmetric submerged sphere
                        (d) `lam_interfoam` standardized 3-offset GCIBM sub-cell shift sweep
                            (0, 1/4, 1/2 dx — face, quarter-cell, cell-center) via production
                            `if0_sdf_two_level_geom` (uniform) & `if0_sdf_stretched_two_level_geom`

Usage:
  python3 scripts/validate_mms_and_consistency.py
  python3 scripts/validate_mms_and_consistency.py --backend metal --only interfoam_proj,hullwave_laplace
  python3 scripts/validate_mms_and_consistency.py --json-out /tmp/mms.json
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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from lam_cache import user_work_dir
from lam_cli import find_lam_bin
from lam_sim import compile_kernel
from sdf_brick_py import build_two_level_brick_py
from validate_hullwave_m1 import (
    A_RAD,
    CENTER,
    H_DEPTH,
    KernelRunner,
    bake_sphere_brick,
    build_cutcell_rhs,
    dipole_grad,
    dipole_phi,
    mg_level_dims,
    pack_brick_meta,
    pack_mg_level0_cutcell,
)
from validate_hullwave_rk4 import build_hstencil, build_wsig
from validate_interfoam_sdf import (
    pack_pose_f32,
    pack_two_level_dims_f32,
    pack_two_level_geom_f32,
)

IF_CORPUS = os.path.join(ROOT, "lam_interfoam", "interfoam.lay")
HW_CORPUS = os.path.join(ROOT, "lam_hullwave", "hullwave.lay")
HW_RK4_CORPUS = os.path.join(ROOT, "lam_hullwave", "hullwave_rk4.lay")
HW_SURF_CORPUS = os.path.join(ROOT, "lam_hullwave", "hullwave_surface.lay")

RHO_W = 1000.0
MU_W = 1.0e-3
NU_W = MU_W / RHO_W
GRAV = 9.81

# Menter (2003) k-omega SST constants (matching stdlib/turbulence.lam)
SST_BETA_STAR = 0.09
SST_BETA1 = 0.075
SST_BETA2 = 0.0828
SST_GAMMA1 = 5.0 / 9.0
SST_GAMMA2 = 0.44
SST_SIGMA_K1 = 0.85
SST_SIGMA_K2 = 1.0
SST_SIGMA_W1 = 0.5
SST_SIGMA_W2 = 0.856
SST_A1 = 0.31


def obs_order(e_coarse: float, e_fine: float, ratio: float = 2.0) -> float:
    """Observed order of accuracy p~ = ln(e_coarse / e_fine) / ln(r)."""
    if e_coarse <= 0.0 or e_fine <= 0.0 or not (math.isfinite(e_coarse) and math.isfinite(e_fine)):
        return float("nan")
    return math.log(e_coarse / e_fine) / math.log(ratio)


def make_smooth_stretched_1d(n: int, length: float = 1.0, eps: float = 0.12) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smooth periodic diffeomorphism x(xi) = L * (xi + eps/(2*pi) * sin(2*pi*xi)) on [0, L].
    Refining n -> 2n -> 4n halves every local cell width cleanly with max/min ratio ~ (1+eps)/(1-eps).
    Returns (cell_centers, cell_widths, faces).
    """
    xi_f = np.linspace(0.0, 1.0, n + 1, dtype=np.float64)
    faces = length * (xi_f + (eps / (2.0 * math.pi)) * np.sin(2.0 * math.pi * xi_f))
    widths = np.diff(faces)
    centers = 0.5 * (faces[:-1] + faces[1:])
    return centers, widths, faces


def _run_bin(bin_path: str, in_path: str, out_path: str, dims_args: list[str], reps: int = 1) -> None:
    cmd = [bin_path, in_path, out_path, str(reps), *dims_args]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"{os.path.basename(bin_path)} failed (rc={res.returncode}):\n{res.stdout}\n{res.stderr}")
    if "fault=0x0" not in res.stdout and "fault=0x" in res.stdout:
        raise RuntimeError(f"{os.path.basename(bin_path)} reported Laminate fault:\n{res.stdout}")


class InterFoamRunner:
    """Thin cached kernel compiler/runner for `lam_interfoam/interfoam.lay` (F32, dynamic N)."""

    def __init__(self, lam_bin: str, work_dir: str, backend: str):
        self.lam_bin = lam_bin
        self.work_dir = work_dir
        self.backend = backend
        self._bins: dict[str, str] = {}

    def get_bin(self, entry: str) -> str:
        if entry not in self._bins:
            kdir = os.path.join(self.work_dir, f"if_{entry}_{self.backend}")
            compile_kernel(
                self.lam_bin,
                IF_CORPUS,
                entry,
                kdir,
                dims="",
                io_dtype="f32",
                allow_cli_dims=True,
                build_metal=(self.backend == "metal"),
            )
            self._bins[entry] = os.path.join(kdir, "bench_metal" if self.backend == "metal" else "bench_c")
        return self._bins[entry]

    def run(self, entry: str, arrays: list[np.ndarray], dims: dict[str, int], reps: int = 1) -> np.ndarray:
        bin_path = self.get_bin(entry)
        kdir = os.path.dirname(bin_path)
        in_p = os.path.join(kdir, "in.bin")
        out_p = os.path.join(kdir, "out.bin")
        flat = np.concatenate([np.asarray(a, dtype=np.float32).ravel() for a in arrays])
        flat.tofile(in_p)
        _run_bin(bin_path, in_p, out_p, [f"{k}={v}" for k, v in dims.items()], reps=reps)
        return np.fromfile(out_p, dtype=np.float32)


def _pack_if_tail(dims: tuple[int, int, int], dt: float, dx: float, u_inf: float = 0.0) -> np.ndarray:
    return np.array([float(dims[0]), float(dims[1]), float(dims[2]), dt, dx, u_inf, 1.0, 0.78, 0.58], dtype=np.float32)


def _make_if_cells(
    dims: tuple[int, int, int],
    stretched: bool,
    u: np.ndarray,
    v: np.ndarray,
    w: np.ndarray,
    dxyz: np.ndarray | None = None,
    bc: np.ndarray | None = None,
    phi: np.ndarray | None = None,
    nu_t: np.ndarray | None = None,
) -> np.ndarray:
    nx, ny, nz = dims
    n_floats = 18 if stretched else 15
    cells = np.zeros((nx, ny, nz, n_floats), dtype=np.float32)
    cells[..., 0] = 1.0  # pure water (alpha = 1)
    if nu_t is not None:
        cells[..., 1] = nu_t.astype(np.float32)
    cells[..., 2] = 0.0  # gz = 0 (single-phase constant density)
    if bc is not None:
        cells[..., 3] = bc.astype(np.float32)
    cells[..., 4] = 1.0 if phi is None else phi.astype(np.float32)
    cells[..., 5] = 0.0  # chi
    cells[..., 6] = u.astype(np.float32)
    cells[..., 7] = v.astype(np.float32)
    cells[..., 8] = w.astype(np.float32)
    cells[..., 12:15] = 1.0  # open faces
    if bc is not None:
        solid = bc <= -0.5
        cells[..., 0][solid] = 0.0
        cells[..., 6:9][solid] = 0.0
    if stretched:
        assert dxyz is not None
        cells[..., 15:18] = dxyz.astype(np.float32)
    return cells


# =============================================================================
# Suite 1: lam_interfoam Helmholtz-Hodge Projection MMS (Uniform, Stretched, Neumann BC)
# =============================================================================


def run_interfoam_proj_mms(if_run: InterFoamRunner) -> dict:
    """3-grid MMS for `if3 -> if4_pcg -> if5` on uniform, stretched, and closed-wall Neumann grids."""
    print("\n=== Suite 1: lam_interfoam Helmholtz-Hodge Projection MMS ===")
    ny = 4
    dt = 0.01
    L = 1.0
    results: dict = {}

    # 1a & 1b: Periodic 2D-in-3D slab (uniform & stretched)
    for mode, stretched in (("uniform_periodic", False), ("stretched_periodic", True)):
        p_errs, u_errs = [], []
        k_rhs = "if3_sdf_stretched_prgh_rhs_init" if stretched else "if3_sdf_prgh_rhs_init"
        k_pcg = "if4_sdf_stretched_prgh_poisson_pcg" if stretched else "if4_sdf_prgh_poisson_pcg"
        k_cor = "if5_sdf_stretched_vel_correct" if stretched else "if5_sdf_vel_correct"
        for n in (16, 32, 64):
            if stretched:
                xc, dx_v, _ = make_smooth_stretched_1d(n, L, eps=0.20)
                zc, dz_v, _ = make_smooth_stretched_1d(n, L, eps=0.20)
                dx_ref = L / n
                dxyz = np.empty((n, ny, n, 3), dtype=np.float64)
                dxyz[..., 0] = dx_v[:, None, None]
                dxyz[..., 1] = dx_ref
                dxyz[..., 2] = dz_v[None, None, :]
                vol = dxyz[..., 0] * dxyz[..., 1] * dxyz[..., 2]
            else:
                dx_ref = L / n
                xc = (np.arange(n) + 0.5) * dx_ref
                zc = (np.arange(n) + 0.5) * dx_ref
                dxyz = None
                vol = np.full((n, ny, n), dx_ref ** 3, dtype=np.float64)

            X = xc[:, None, None]
            Z = zc[None, None, :]
            twopi = 2.0 * math.pi / L
            # Exact divergence-free velocity u_sol
            u_sol = np.broadcast_to(np.sin(twopi * X) * np.cos(twopi * Z), (n, ny, n)).copy()
            v_sol = np.zeros((n, ny, n), dtype=np.float64)
            w_sol = np.broadcast_to(-np.cos(twopi * X) * np.sin(twopi * Z), (n, ny, n)).copy()
            # Smooth manufactured pressure p* (zero mean, scaled so (dt/rho)*grad(p*) ~ O(1) comparable to u_sol)
            p_amp = 10000.0
            p_ex = np.broadcast_to(p_amp * np.cos(twopi * X) * np.cos(twopi * Z), (n, ny, n)).copy()
            dp_dx = -p_amp * twopi * np.sin(twopi * X) * np.cos(twopi * Z)
            dp_dz = -p_amp * twopi * np.cos(twopi * X) * np.sin(twopi * Z)

            # Input tentative velocity u* = u_sol + (dt / rho) * grad p*
            u_star = u_sol + (dt / RHO_W) * dp_dx
            w_star = w_sol + (dt / RHO_W) * dp_dz

            dims = (n, ny, n)
            n_tot = n * ny * n
            cells = _make_if_cells(dims, stretched, u_star, v_sol, w_star, dxyz=dxyz)
            tail = _pack_if_tail(dims, dt, dx_ref)
            n_f = 18 if stretched else 15

            c1 = if_run.run(k_rhs, [cells, tail], {"N": n_tot}).reshape(n, ny, n, n_f)
            c2 = if_run.run(k_pcg, [c1, tail], {"N": n_tot}).reshape(n, ny, n, n_f)
            c3 = if_run.run(k_cor, [c2, tail], {"N": n_tot}).reshape(n, ny, n, n_f)

            p_num = c2[..., 9].astype(np.float64)
            # Remove volume-weighted mean (periodic Neumann nullspace)
            p_num -= np.sum(p_num * vol) / np.sum(vol)
            p_ref = p_ex - np.sum(p_ex * vol) / np.sum(vol)
            p_err = math.sqrt(np.sum(((p_num - p_ref) ** 2) * vol) / np.sum((p_ref ** 2) * vol))

            u_num = c3[..., 6].astype(np.float64)
            w_num = c3[..., 8].astype(np.float64)
            u_err = math.sqrt(
                np.sum((((u_num - u_sol) ** 2) + ((w_num - w_sol) ** 2)) * vol)
                / np.sum(((u_sol ** 2) + (w_sol ** 2)) * vol)
            )
            p_errs.append(p_err)
            u_errs.append(u_err)

        p_ord_12 = obs_order(p_errs[0], p_errs[1])
        p_ord_23 = obs_order(p_errs[1], p_errs[2])
        u_ord_12 = obs_order(u_errs[0], u_errs[1])
        u_ord_23 = obs_order(u_errs[1], u_errs[2])
        ok = (p_ord_23 >= 1.80) and (u_ord_23 >= 1.80) and (p_errs[2] < 5e-3)
        tag = "PASS" if ok else "FAIL"
        print(
            f"  [{tag}] {mode:20s}: p L2={p_errs[0]:.3e}->{p_errs[1]:.3e}->{p_errs[2]:.3e} "
            f"(p~={p_ord_12:.2f}, {p_ord_23:.2f}) | u L2={u_errs[0]:.3e}->{u_errs[1]:.3e}->{u_errs[2]:.3e} "
            f"(p~={u_ord_12:.2f}, {u_ord_23:.2f})"
        )
        results[mode] = {
            "N": [16, 32, 64],
            "p_l2_rel": p_errs,
            "u_l2_rel": u_errs,
            "p_order_12": p_ord_12,
            "p_order_23": p_ord_23,
            "u_order_12": u_ord_12,
            "u_order_23": u_ord_23,
            "pass": ok,
        }

    # 1c: Closed-wall Neumann BC box (`bc = -1.0` on outer x/z faces, uniform)
    p_errs, u_errs = [], []
    for n_int in (16, 32, 64):
        nx = n_int + 2
        nz = n_int + 2
        dx = L / n_int
        # Interior cells i=1..n_int sit at (i - 0.5)*dx in [0, L]
        xc = (np.arange(nx) - 0.5) * dx
        zc = (np.arange(nz) - 0.5) * dx
        X = xc[:, None, None]
        Z = zc[None, None, :]
        bc = np.zeros((nx, ny, nz), dtype=np.float64)
        bc[0, :, :] = -1.0
        bc[-1, :, :] = -1.0
        bc[:, :, 0] = -1.0
        bc[:, :, -1] = -1.0
        fl = bc > -0.5

        # Closed-box divergence-free velocity with zero normal component on x=0,L and z=0,L:
        # psi = sin(pi x/L) sin(pi z/L) -> u = sin(pi x/L) cos(pi z/L), w = -cos(pi x/L) sin(pi z/L).
        piL = math.pi / L
        u_sol = np.broadcast_to(np.sin(piL * X) * np.cos(piL * Z), (nx, ny, nz)).copy()
        v_sol = np.zeros((nx, ny, nz), dtype=np.float64)
        w_sol = np.broadcast_to(-np.cos(piL * X) * np.sin(piL * Z), (nx, ny, nz)).copy()
        # Manufactured pressure with exact homogeneous Neumann BC dp/dn = 0 on x=0,L and z=0,L
        # (p_amp = 10000 matches 1a/1b so (dt/rho)*grad(p*) ~ O(1) stays well above F32 round-off):
        p_amp_w = 10000.0
        p_ex = np.broadcast_to(p_amp_w * np.cos(piL * X) * np.cos(piL * Z), (nx, ny, nz)).copy()
        dp_dx = -p_amp_w * piL * np.sin(piL * X) * np.cos(piL * Z)
        dp_dz = -p_amp_w * piL * np.cos(piL * X) * np.sin(piL * Z)

        u_star = np.where(fl, u_sol + (dt / RHO_W) * dp_dx, 0.0)
        w_star = np.where(fl, w_sol + (dt / RHO_W) * dp_dz, 0.0)
        dims = (nx, ny, nz)
        n_tot = nx * ny * nz
        cells = _make_if_cells(dims, False, u_star, v_sol, w_star, bc=bc)
        tail = _pack_if_tail(dims, dt, dx)

        c1 = if_run.run("if3_sdf_prgh_rhs_init", [cells, tail], {"N": n_tot}).reshape(nx, ny, nz, 15)
        c2 = if_run.run("if4_sdf_prgh_poisson_pcg", [c1, tail], {"N": n_tot}).reshape(nx, ny, nz, 15)
        c3 = if_run.run("if5_sdf_vel_correct", [c2, tail], {"N": n_tot}).reshape(nx, ny, nz, 15)

        p_num = c2[..., 9].astype(np.float64)[fl]
        p_ref = p_ex[fl]
        p_num = p_num - np.mean(p_num)
        p_ref = p_ref - np.mean(p_ref)
        p_err = float(np.linalg.norm(p_num - p_ref) / np.linalg.norm(p_ref))

        u_num = c3[..., 6].astype(np.float64)[fl]
        w_num = c3[..., 8].astype(np.float64)[fl]
        u_err = float(
            math.sqrt(np.mean((u_num - u_sol[fl]) ** 2 + (w_num - w_sol[fl]) ** 2))
            / math.sqrt(np.mean(u_sol[fl] ** 2 + w_sol[fl] ** 2))
        )
        p_errs.append(p_err)
        u_errs.append(u_err)

    p_ord_12 = obs_order(p_errs[0], p_errs[1])
    p_ord_23 = obs_order(p_errs[1], p_errs[2])
    u_ord_12 = obs_order(u_errs[0], u_errs[1])
    u_ord_23 = obs_order(u_errs[1], u_errs[2])
    ok = (p_ord_23 >= 1.80) and (u_ord_23 >= 1.80)
    print(
        f"  [{'PASS' if ok else 'FAIL'}] {'closed_wall_neumann':20s}: "
        f"p L2={p_errs[0]:.3e}->{p_errs[1]:.3e}->{p_errs[2]:.3e} (p~={p_ord_12:.2f}, {p_ord_23:.2f}) | "
        f"u L2={u_errs[0]:.3e}->{u_errs[1]:.3e}->{u_errs[2]:.3e} (p~={u_ord_12:.2f}, {u_ord_23:.2f})"
    )
    results["closed_wall_neumann"] = {
        "N": [16, 32, 64],
        "p_l2_rel": p_errs,
        "u_l2_rel": u_errs,
        "p_order_12": p_ord_12,
        "p_order_23": p_ord_23,
        "u_order_12": u_ord_12,
        "u_order_23": u_ord_23,
        "pass": ok,
    }
    return results


# =============================================================================
# Suite 2: lam_interfoam Momentum + Menter k-omega SST MMS & Taylor-Green Temporal Order
# =============================================================================


def _analytic_sst_step_rhs(
    X: np.ndarray,
    Z: np.ndarray,
    u: np.ndarray,
    w: np.ndarray,
    du_dx: np.ndarray,
    du_dz: np.ndarray,
    dw_dx: np.ndarray,
    dw_dz: np.ndarray,
    k: np.ndarray,
    dk_dx: np.ndarray,
    dk_dz: np.ndarray,
    lap_k: np.ndarray,
    om: np.ndarray,
    dom_dx: np.ndarray,
    dom_dz: np.ndarray,
    lap_om: np.ndarray,
    y_wall: float,
    dt: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact continuum Menter (2003) k-omega SST single-step rate matching `sstStepCell`
    (with `hasWall = 0`, `gradAlpha = 0`, `lam2 = 0.05`). Returns (k_exact_new, w_exact_new, nu_t_new).
    """
    # S^2 = 2*(du_dx^2 + dw_dz^2) + (du_dz + dw_dx)^2, Omega^2 = (du_dz - dw_dx)^2
    s2 = 2.0 * (du_dx ** 2 + dw_dz ** 2) + (du_dz + dw_dx) ** 2
    om2 = (du_dz - dw_dx) ** 2
    s_mag = np.sqrt(s2 + 1e-12)
    gkw = dk_dx * dom_dx + dk_dz * dom_dz
    cd_kw = np.maximum(2.0 * SST_SIGMA_W2 * gkw / np.maximum(om, 1e-6), 1e-10)
    arg1 = np.minimum(
        np.maximum(np.sqrt(k) / (SST_BETA_STAR * om * y_wall), 500.0 * NU_W / (y_wall * y_wall * om)),
        4.0 * SST_SIGMA_W2 * k / (cd_kw * y_wall * y_wall),
    )
    arg1 = np.minimum(arg1, 10.0)
    f1 = np.tanh(arg1 ** 4)
    arg2 = np.minimum(
        np.maximum(2.0 * np.sqrt(k) / (SST_BETA_STAR * om * y_wall), 500.0 * NU_W / (y_wall * y_wall * om)),
        10.0,
    )
    f2 = np.tanh(arg2 ** 2)

    sigma_k = SST_SIGMA_K2 + f1 * (SST_SIGMA_K1 - SST_SIGMA_K2)
    sigma_w = SST_SIGMA_W2 + f1 * (SST_SIGMA_W1 - SST_SIGMA_W2)
    beta = SST_BETA2 + f1 * (SST_BETA1 - SST_BETA2)
    gamma = SST_GAMMA2 + f1 * (SST_GAMMA1 - SST_GAMMA2)

    # Larsen-Fuhrman (2018) Eq. (3.9) irrotational wave-stability limiter matching `sstEddyVisc`
    # (`stdlib/turbulence.lam:363-376`): pRatio = min(s2 / (om2 + 1e-10*s2 + 1e-12), 1e6),
    # wLf = lam2 * (beta2 / (beta* * gamma2)) * pRatio * wPos, wEff = max(wPos, wLf).
    lam2 = 0.05
    w_pos = np.maximum(om, 1e-6)
    p_ratio = np.minimum(s2 / (om2 + 1e-10 * s2 + 1e-12), 1e6)
    w_lf = lam2 * (SST_BETA2 / (SST_BETA_STAR * SST_GAMMA2)) * p_ratio * w_pos
    w_eff = np.maximum(w_pos, w_lf)
    nu_t = SST_A1 * np.maximum(k, 0.0) / np.maximum(np.maximum(SST_A1 * w_eff, s_mag * f2), 1e-12)

    pk = np.minimum(nu_t * s2, 10.0 * SST_BETA_STAR * k * om)
    w_denom = np.maximum(w_eff, s_mag * f2 / SST_A1)
    pw = gamma * np.minimum(s2, 10.0 * SST_BETA_STAR * om * w_denom)
    cd_term = 2.0 * (1.0 - f1) * SST_SIGMA_W2 * gkw / om
    cd_pos = np.maximum(cd_term, 0.0)
    cd_neg = np.maximum(-cd_term, 0.0)

    adv_k = u * dk_dx + w * dk_dz
    adv_om = u * dom_dx + w * dom_dz
    nu_dk = NU_W + sigma_k * nu_t
    nu_dw = NU_W + sigma_w * nu_t

    k_new = (k + dt * (pk + nu_dk * lap_k - adv_k)) / (1.0 + dt * SST_BETA_STAR * om)
    om_new = (om + dt * (pw + cd_pos + nu_dw * lap_om - adv_om)) / (1.0 + dt * (beta * om + cd_neg / om))
    return k_new, om_new, nu_t


def run_interfoam_mom_mms(if_run: InterFoamRunner) -> dict:
    """3-grid operator MMS for uniform & stretched momentum + k-omega SST, plus Taylor-Green temporal order."""
    print("\n=== Suite 2: lam_interfoam Momentum & k-omega SST Operator MMS ===")
    ny = 4
    L = 1.0
    twopi = 2.0 * math.pi / L
    results: dict = {}

    # 2a & 2b: Spatial operator MMS on uniform and stretched grids (16, 32, 64)
    # Test both `mom_les_predict` (advection + viscous diffusion, 2nd order) and
    # `mom_sst_predict` (k-omega SST pure diffusion u=0 -> 2nd order; advection u!=0 -> 1st order upwind).
    for mode, stretched in (("uniform", False), ("stretched", True)):
        adv_errs, visc_errs, sst_diff_errs, sst_prod_errs, sst_adv_errs = [], [], [], [], []
        visc_nu_sgs_max = 0.0
        sst_f1_min, sst_f1_max, sst_lf_active_frac = 1.0, 0.0, 0.0
        k_les = "if2_sdf_stretched_mom_les_predict" if stretched else "if2_sdf_mom_les_predict"
        k_sst = "if2_sdf_stretched_mom_sst_predict" if stretched else "if2_sdf_mom_sst_predict"
        n_f = 18 if stretched else 15
        for n in (16, 32, 64):
            if stretched:
                xc, dx_v, _ = make_smooth_stretched_1d(n, L, eps=0.16)
                zc, dz_v, _ = make_smooth_stretched_1d(n, L, eps=0.16)
                dx_ref = L / n
                dxyz = np.empty((n, ny, n, 3), dtype=np.float64)
                dxyz[..., 0] = dx_v[:, None, None]
                dxyz[..., 1] = dx_ref
                dxyz[..., 2] = dz_v[None, None, :]
                vol = dxyz[..., 0] * dxyz[..., 1] * dxyz[..., 2]
            else:
                dx_ref = L / n
                xc = (np.arange(n) + 0.5) * dx_ref
                zc = (np.arange(n) + 0.5) * dx_ref
                dxyz = None
                vol = np.full((n, ny, n), dx_ref ** 3, dtype=np.float64)

            X = np.broadcast_to(xc[:, None, None], (n, ny, n))
            Z = np.broadcast_to(zc[None, None, :], (n, ny, n))
            dims = (n, ny, n)
            n_tot = n * ny * n

            # (i-a) Momentum advection + Vreman LES MMS (smooth 2D Taylor-Green + uniform drift).
            # For 2D Taylor-Green, det(grad_xz u) != 0 so Vreman nu_sgs = O(Delta^2) != 0 (vanishes at O(h^2));
            # the continuum target is -(u . grad u) + nu_w * lap u (molecular viscous diffusion is isolated
            # separately in (i-b) below so it is not masked by advection/SGS discretization error).
            dt_op = 5.0e-4
            u0 = 0.6
            au = 0.35
            u = u0 + au * np.sin(twopi * X) * np.cos(twopi * Z)
            v = np.zeros_like(u)
            w = -au * np.cos(twopi * X) * np.sin(twopi * Z)
            du_dx = au * twopi * np.cos(twopi * X) * np.cos(twopi * Z)
            du_dz = -au * twopi * np.sin(twopi * X) * np.sin(twopi * Z)
            dw_dx = au * twopi * np.sin(twopi * X) * np.sin(twopi * Z)
            dw_dz = -au * twopi * np.cos(twopi * X) * np.cos(twopi * Z)
            lap_u = -2.0 * (twopi ** 2) * (u - u0)
            lap_w = -2.0 * (twopi ** 2) * w
            rhs_u_ex = -(u * du_dx + w * du_dz) + NU_W * lap_u
            rhs_w_ex = -(u * dw_dx + w * dw_dz) + NU_W * lap_w

            cells = _make_if_cells(dims, stretched, u, v, w, dxyz=dxyz, phi=np.full(dims, 10.0))
            tail = _pack_if_tail(dims, dt_op, dx_ref, u_inf=0.0)
            out_les = if_run.run(k_les, [cells, tail], {"N": n_tot}).reshape(n, ny, n, n_f)
            rhs_u_num = (out_les[..., 6].astype(np.float64) - u) / dt_op
            rhs_w_num = (out_les[..., 8].astype(np.float64) - w) / dt_op
            err_mom = math.sqrt(
                np.sum((((rhs_u_num - rhs_u_ex) ** 2) + ((rhs_w_num - rhs_w_ex) ** 2)) * vol)
                / np.sum(((rhs_u_ex ** 2) + (rhs_w_ex ** 2)) * vol)
            )
            adv_errs.append(err_mom)

            # (i-b) Isolated molecular viscous diffusion MMS via pure rank-1 shear u(z) = sin(4*pi*z), v = w = 0:
            # Here u . grad u == 0 identically AND rank(grad u) = 1 => Vreman B_beta == 0 => nu_sgs == 0 identically,
            # so the entire nonzero RHS is purely molecular viscous diffusion nu_w * d^2u/dz^2 (dt_visc = 0.80 s keeps
            # du = dt * nu_w * lap_u ~ 1.26e-4 > 1000x F32 epsilon while nu_w = 1e-6 << nuCap = 2.4e-5 at N=64).
            dt_visc = 0.80
            k_visc = 2.0 * twopi
            u_sh = np.sin(k_visc * Z)
            z0 = np.zeros_like(u)
            rhs_visc_ex = -NU_W * (k_visc ** 2) * u_sh
            cells_v = _make_if_cells(dims, stretched, u_sh, z0, z0, dxyz=dxyz, phi=np.full(dims, 10.0))
            tail_v = _pack_if_tail(dims, dt_visc, dx_ref, u_inf=0.0)
            out_v = if_run.run(k_les, [cells_v, tail_v], {"N": n_tot}).reshape(n, ny, n, n_f)
            visc_nu_sgs_max = max(visc_nu_sgs_max, float(np.max(np.abs(out_v[..., 1].astype(np.float64)))))
            rhs_visc_num = (out_v[..., 6].astype(np.float64) - u_sh) / dt_visc
            err_visc = math.sqrt(
                np.sum(((rhs_visc_num - rhs_visc_ex) ** 2) * vol)
                / np.sum((rhs_visc_ex ** 2) * vol)
            )
            visc_errs.append(err_visc)

            # (ii) k-omega SST diffusion + cross-diffusion + F1 blending MMS (u = w = 0, y_wall = 0.16 m):
            # y_wall = 0.16 m (> 0.5*dx for all N >= 16, hasWall = 0) places F1 in the active (0.1, 0.99) blending zone.
            dt_sst = 2.0e-3
            y_wall_sst = 0.16
            k0, w0 = 0.004, 5.0
            k_wn = 2.0 * twopi
            k_f = k0 * (1.0 + 0.3 * np.sin(k_wn * X) * np.cos(k_wn * Z))
            om_f = w0 * (1.0 + 0.3 * np.cos(k_wn * X) * np.sin(k_wn * Z))
            dk_dx = k0 * 0.3 * k_wn * np.cos(k_wn * X) * np.cos(k_wn * Z)
            dk_dz = -k0 * 0.3 * k_wn * np.sin(k_wn * X) * np.sin(k_wn * Z)
            lap_k = -2.0 * (k_wn ** 2) * (k_f - k0)
            dom_dx = -w0 * 0.3 * k_wn * np.sin(k_wn * X) * np.sin(k_wn * Z)
            dom_dz = w0 * 0.3 * k_wn * np.cos(k_wn * X) * np.cos(k_wn * Z)
            lap_om = -2.0 * (k_wn ** 2) * (om_f - w0)
            kw_in = np.stack([k_f, om_f], axis=-1).astype(np.float32)

            cells_0 = _make_if_cells(dims, stretched, z0, z0, z0, dxyz=dxyz, phi=np.full(dims, y_wall_sst))
            tail_sst = _pack_if_tail(dims, dt_sst, dx_ref, u_inf=0.0)
            raw_sst0 = if_run.run(k_sst, [cells_0, kw_in, tail_sst], {"N": n_tot})
            kw_out0 = raw_sst0[n_tot * n_f :].reshape(n, ny, n, 2).astype(np.float64)
            k_ex0, om_ex0, _ = _analytic_sst_step_rhs(
                X, Z, z0, z0, z0, z0, z0, z0, k_f, dk_dx, dk_dz, lap_k, om_f, dom_dx, dom_dz, lap_om, y_wall_sst, dt_sst
            )
            rate_k_num = (kw_out0[..., 0] - k_f) / dt_sst
            rate_k_ex = (k_ex0 - k_f) / dt_sst
            rate_w_num = (kw_out0[..., 1] - om_f) / dt_sst
            rate_w_ex = (om_ex0 - om_f) / dt_sst
            err_sst_diff = math.sqrt(
                np.sum((((rate_k_num - rate_k_ex) / k0) ** 2 + ((rate_w_num - rate_w_ex) / w0) ** 2) * vol)
                / np.sum(((rate_k_ex / k0) ** 2 + (rate_w_ex / w0) ** 2) * vol)
            )
            sst_diff_errs.append(err_sst_diff)

            # (ii-b) k-omega SST production + F1/F2 blending + Larsen-Fuhrman wave-limiter MMS:
            # Uniform (k0, w0) zeroes upwind advection (grad k = grad w = 0) while 2D straining Taylor-Green
            # velocity (grad u != 0) exercises Pk, Pw, Bradshaw F2, F1 in (0.1, 0.9), and Larsen-Fuhrman wLf > wPos!
            ku_p = np.full_like(u, k0)
            wu_p = np.full_like(u, w0)
            kw_u = np.stack([ku_p, wu_p], axis=-1).astype(np.float32)
            a_p = 0.5
            up = a_p * np.sin(twopi * X) * np.cos(twopi * Z)
            wp = -a_p * np.cos(twopi * X) * np.sin(twopi * Z)
            dup_dx = a_p * twopi * np.cos(twopi * X) * np.cos(twopi * Z)
            dup_dz = -a_p * twopi * np.sin(twopi * X) * np.sin(twopi * Z)
            dwp_dx = a_p * twopi * np.sin(twopi * X) * np.sin(twopi * Z)
            dwp_dz = -a_p * twopi * np.cos(twopi * X) * np.cos(twopi * Z)
            cells_p = _make_if_cells(dims, stretched, up, z0, wp, dxyz=dxyz, phi=np.full(dims, y_wall_sst))
            raw_sstp = if_run.run(k_sst, [cells_p, kw_u, tail_sst], {"N": n_tot})
            kw_outp = raw_sstp[n_tot * n_f :].reshape(n, ny, n, 2).astype(np.float64)
            k_exp, om_exp, _ = _analytic_sst_step_rhs(
                X, Z, up, wp, dup_dx, dup_dz, dwp_dx, dwp_dz, ku_p, z0, z0, z0, wu_p, z0, z0, z0, y_wall_sst, dt_sst
            )
            if n == 64:
                # Record active F1 range and Larsen-Fuhrman activation fraction for verification transparency
                s2_chk = 2.0 * (dup_dx ** 2 + dwp_dz ** 2) + (dup_dz + dwp_dx) ** 2
                om2_chk = (dup_dz - dwp_dx) ** 2
                pr_chk = np.minimum(s2_chk / (om2_chk + 1e-10 * s2_chk + 1e-12), 1e6)
                wlf_chk = 0.05 * (SST_BETA2 / (SST_BETA_STAR * SST_GAMMA2)) * pr_chk * w0
                sst_lf_active_frac = float(np.mean(wlf_chk > w0))
                arg1_chk = np.minimum(
                    np.maximum(np.sqrt(k_f) / (SST_BETA_STAR * om_f * y_wall_sst), 500.0 * NU_W / (y_wall_sst ** 2 * om_f)),
                    4.0 * SST_SIGMA_W2 * k_f / (np.maximum(2.0 * SST_SIGMA_W2 * (dk_dx * dom_dx + dk_dz * dom_dz) / om_f, 1e-10) * y_wall_sst ** 2),
                )
                f1_chk = np.tanh(np.minimum(arg1_chk, 10.0) ** 4)
                sst_f1_min = float(np.min(f1_chk))
                sst_f1_max = float(np.max(f1_chk))
            rkp_num = (kw_outp[..., 0] - k0) / dt_sst
            rkp_ex = (k_exp - k0) / dt_sst
            rwp_num = (kw_outp[..., 1] - w0) / dt_sst
            rwp_ex = (om_exp - w0) / dt_sst
            err_sst_prod = math.sqrt(
                np.sum((((rkp_num - rkp_ex) / k0) ** 2 + ((rwp_num - rwp_ex) / w0) ** 2) * vol)
                / np.sum(((rkp_ex / k0) ** 2 + (rwp_ex / w0) ** 2) * vol)
            )
            sst_prod_errs.append(err_sst_prod)

            # (iii) k-omega SST with nonzero uniform advection (u = 0.8, w = -0.4 -> verifies 1st-order upwind advection)
            u_adv = np.full_like(u, 0.8)
            w_adv = np.full_like(u, -0.4)
            cells_a = _make_if_cells(dims, stretched, u_adv, z0, w_adv, dxyz=dxyz, phi=np.full(dims, y_wall_sst))
            raw_ssta = if_run.run(k_sst, [cells_a, kw_in, tail_sst], {"N": n_tot})
            kw_outa = raw_ssta[n_tot * n_f :].reshape(n, ny, n, 2).astype(np.float64)
            k_exa, om_exa, _ = _analytic_sst_step_rhs(
                X, Z, u_adv, w_adv, z0, z0, z0, z0, k_f, dk_dx, dk_dz, lap_k, om_f, dom_dx, dom_dz, lap_om, y_wall_sst, dt_sst
            )
            rk_num = (kw_outa[..., 0] - k_f) / dt_sst
            rk_ex = (k_exa - k_f) / dt_sst
            rw_num = (kw_outa[..., 1] - om_f) / dt_sst
            rw_ex = (om_exa - om_f) / dt_sst
            err_sst_adv = math.sqrt(
                np.sum((((rk_num - rk_ex) / k0) ** 2 + ((rw_num - rw_ex) / w0) ** 2) * vol)
                / np.sum(((rk_ex / k0) ** 2 + (rw_ex / w0) ** 2) * vol)
            )
            sst_adv_errs.append(err_sst_adv)

        p_mom = obs_order(adv_errs[1], adv_errs[2])
        p_visc = obs_order(visc_errs[1], visc_errs[2])
        p_sst_diff = obs_order(sst_diff_errs[1], sst_diff_errs[2])
        p_sst_prod = obs_order(sst_prod_errs[1], sst_prod_errs[2])
        p_sst_adv = obs_order(sst_adv_errs[1], sst_adv_errs[2])
        ok_mom = p_mom >= 1.40  # bounded TVD/QUICK has theoretical L2 asymptote ~1.5 near extrema
        ok_visc = (p_visc >= 1.85) and (visc_nu_sgs_max < 1e-12)
        ok_sdiff = p_sst_diff >= 1.75
        ok_sprod = (p_sst_prod >= 1.75) and (sst_lf_active_frac > 0.1) and (sst_f1_min < 0.5 < sst_f1_max)
        ok_sadv = 0.85 <= p_sst_adv <= 1.25  # 1st-order upwind scalar transport
        print(
            f"  [{'PASS' if ok_mom else 'FAIL'}] {mode:9s} mom_les_predict : "
            f"L2={adv_errs[0]:.3e}->{adv_errs[1]:.3e}->{adv_errs[2]:.3e} (p~={obs_order(adv_errs[0], adv_errs[1]):.2f}, {p_mom:.2f})"
        )
        print(
            f"  [{'PASS' if ok_visc else 'FAIL'}] {mode:9s} mom_visc rank-1 : "
            f"L2={visc_errs[0]:.3e}->{visc_errs[1]:.3e}->{visc_errs[2]:.3e} (p~={obs_order(visc_errs[0], visc_errs[1]):.2f}, {p_visc:.2f}, max_nu_sgs={visc_nu_sgs_max:.1e})"
        )
        print(
            f"  [{'PASS' if ok_sdiff else 'FAIL'}] {mode:9s} sst diff/F1     : "
            f"L2={sst_diff_errs[0]:.3e}->{sst_diff_errs[1]:.3e}->{sst_diff_errs[2]:.3e} "
            f"(p~={obs_order(sst_diff_errs[0], sst_diff_errs[1]):.2f}, {p_sst_diff:.2f}, F1=[{sst_f1_min:.2f},{sst_f1_max:.2f}])"
        )
        print(
            f"  [{'PASS' if ok_sprod else 'FAIL'}] {mode:9s} sst prod/LF/F2  : "
            f"L2={sst_prod_errs[0]:.3e}->{sst_prod_errs[1]:.3e}->{sst_prod_errs[2]:.3e} "
            f"(p~={obs_order(sst_prod_errs[0], sst_prod_errs[1]):.2f}, {p_sst_prod:.2f}, LF_frac={100*sst_lf_active_frac:.1f}%)"
        )
        print(
            f"  [{'PASS' if ok_sadv else 'FAIL'}] {mode:9s} sst upwind adv  : "
            f"L2={sst_adv_errs[0]:.3e}->{sst_adv_errs[1]:.3e}->{sst_adv_errs[2]:.3e} "
            f"(p~={obs_order(sst_adv_errs[0], sst_adv_errs[1]):.2f}, {p_sst_adv:.2f})"
        )
        results[mode] = {
            "N": [16, 32, 64],
            "mom_l2_rel": adv_errs,
            "mom_order_23": p_mom,
            "mom_pass": ok_mom,
            "visc_l2_rel": visc_errs,
            "visc_order_23": p_visc,
            "visc_nu_sgs_max": visc_nu_sgs_max,
            "visc_pass": ok_visc,
            "sst_diff_l2_rel": sst_diff_errs,
            "sst_diff_order_23": p_sst_diff,
            "sst_f1_range": [sst_f1_min, sst_f1_max],
            "sst_diff_pass": ok_sdiff,
            "sst_prod_l2_rel": sst_prod_errs,
            "sst_prod_order_23": p_sst_prod,
            "sst_lf_active_frac": sst_lf_active_frac,
            "sst_prod_pass": ok_sprod,
            "sst_adv_l2_rel": sst_adv_errs,
            "sst_adv_order_23": p_sst_adv,
            "sst_adv_pass": ok_sadv,
        }

    # 2c: Multi-step 2D Taylor-Green vortex unbiased 3-grid temporal self-convergence (N_steps = 4, 8, 16 -> q~ ~ 1.0)
    # Standard 3-grid self-convergence ||u_4 - u_8|| / ||u_8 - u_16|| removes finite-reference bias; we also report
    # bounded L2 accuracy at N_steps = 16 against the analytical TGV (dominated by spatial + SGS dissipation at T=0.08 s).
    n_tg = 32
    dx_tg = L / n_tg
    dims_tg = (n_tg, ny, n_tg)
    n_tot_tg = n_tg * ny * n_tg
    xc = (np.arange(n_tg) + 0.5) * dx_tg
    zc = (np.arange(n_tg) + 0.5) * dx_tg
    X = np.broadcast_to(xc[:, None, None], dims_tg)
    Z = np.broadcast_to(zc[None, None, :], dims_tg)
    u_init = 0.5 * np.sin(twopi * X) * np.cos(twopi * Z)
    w_init = -0.5 * np.cos(twopi * X) * np.sin(twopi * Z)
    v_init = np.zeros_like(u_init)
    T_end = 0.08

    def run_tg_steps(n_steps: int) -> tuple[np.ndarray, np.ndarray]:
        dt_s = T_end / n_steps
        cells = _make_if_cells(dims_tg, False, u_init, v_init, w_init, phi=np.full(dims_tg, 10.0))
        tail = _pack_if_tail(dims_tg, dt_s, dx_tg)
        for _ in range(n_steps):
            cells = if_run.run("if2_sdf_mom_les_predict", [cells, tail], {"N": n_tot_tg}).reshape(n_tg, ny, n_tg, 15)
            cells = if_run.run("if3_sdf_prgh_rhs_init", [cells, tail], {"N": n_tot_tg}).reshape(n_tg, ny, n_tg, 15)
            cells = if_run.run("if4_sdf_prgh_poisson_pcg", [cells, tail], {"N": n_tot_tg}).reshape(n_tg, ny, n_tg, 15)
            cells = if_run.run("if5_sdf_vel_correct", [cells, tail], {"N": n_tot_tg}).reshape(n_tg, ny, n_tg, 15)
        return cells[..., 6].astype(np.float64), cells[..., 8].astype(np.float64)

    tg_fields = {ns: run_tg_steps(ns) for ns in (4, 8, 16)}
    u_fine_t, w_fine_t = tg_fields[16]
    norm_t = math.sqrt(float(np.mean(u_fine_t ** 2 + w_fine_t ** 2)))
    diff_4_8 = math.sqrt(float(np.mean((tg_fields[4][0] - tg_fields[8][0]) ** 2 + (tg_fields[4][1] - tg_fields[8][1]) ** 2))) / norm_t
    diff_8_16 = math.sqrt(float(np.mean((tg_fields[8][0] - u_fine_t) ** 2 + (tg_fields[8][1] - w_fine_t) ** 2))) / norm_t
    q_self = obs_order(diff_4_8, diff_8_16)
    decay = math.exp(-2.0 * (twopi ** 2) * NU_W * T_end)
    u_ex_t = u_init * decay
    w_ex_t = w_init * decay
    tg_analytic_err = math.sqrt(float(np.mean((u_fine_t - u_ex_t) ** 2 + (w_fine_t - w_ex_t) ** 2))) / math.sqrt(
        float(np.mean(u_ex_t ** 2 + w_ex_t ** 2))
    )
    ok_t = (0.80 <= q_self <= 1.25) and (diff_8_16 < diff_4_8) and (tg_analytic_err < 0.02)
    print(
        f"  [{'PASS' if ok_t else 'FAIL'}] tgv temporal order : "
        f"self-conv ||u4-u8||={diff_4_8:.3e}, ||u8-u16||={diff_8_16:.3e} "
        f"(q~={q_self:.2f}) | bounded TGV L2={tg_analytic_err:.3e}"
    )
    results["tgv_temporal"] = {
        "n_steps": [4, 8, 16],
        "self_diff_l2_rel": [diff_4_8, diff_8_16],
        "q_order_self": q_self,
        "analytic_l2_rel": tg_analytic_err,
        "pass": ok_t,
    }
    return results


# =============================================================================
# Suite 3: lam_hullwave 3D Nonlinear Wavy Sigma-Grid Elliptic Laplace MMS
# =============================================================================


def _empty_far_brick() -> dict:
    """Tiny valid two-level SDF brick positioned far outside [0, 1]^2 x [-h, eta] (pure fluid domain)."""
    def far_phi(x, y, z):
        return math.sqrt((x - 100.0) ** 2 + (y - 100.0) ** 2 + (z - 100.0) ** 2) - 0.1

    return build_two_level_brick_py(
        exact_fn=far_phi,
        fine_dims=(9, 9, 9),
        fine_origin=(99.8, 99.8, 99.8),
        fine_spacing=(0.05, 0.05, 0.05),
        coarse_dims=(5, 5, 5),
        coarse_origin=(99.8, 99.8, 99.8),
        coarse_spacing=(0.1, 0.1, 0.1),
        block_size=4,
        band=0.1,
        sym_axis=-1,
        sym_value=0.0,
    )


def _hw_mms_phi_and_lap(x: np.ndarray, y: np.ndarray, z: np.ndarray, h: float) -> tuple[np.ndarray, np.ndarray]:
    """Smooth non-harmonic manufactured potential with exact homogeneous Neumann BCs on
    x=0,1, y=0,1, and z=-h:
      phi*(x,y,z) = cos(pi x) cos(pi y) cos(pi (z+h)/(2h)) + 0.3 cos(2pi x) cos(pi y) ((z+h)/h)^2
    Returns (phi*, -laplacian(phi*)).
    """
    pi = math.pi
    zh = (z + h) / h
    cx, cy = np.cos(pi * x), np.cos(pi * y)
    cz = np.cos(0.5 * pi * zh)
    c2x = np.cos(2.0 * pi * x)

    t1 = cx * cy * cz
    lap1 = -(pi * pi + pi * pi + (0.5 * pi / h) ** 2) * t1

    t2 = 0.3 * c2x * cy * (zh * zh)
    lap2 = 0.3 * c2x * cy * (-(4.0 * pi * pi + pi * pi) * (zh * zh) + 2.0 / (h * h))
    return t1 + t2, -(lap1 + lap2)


def _hw_mms_eta(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Smooth non-flat wavy free surface with zero normal slope on x=0,1 and y=0,1."""
    return 0.08 * np.cos(math.pi * x) * np.cos(math.pi * y)


def _solve_hw_cutcell(
    hw_run: KernelRunner,
    x: np.ndarray,
    y: np.ndarray,
    sig: np.ndarray,
    eta: np.ndarray,
    h: float,
    brick: dict,
    cg: tuple[float, float, float],
    rhs: np.ndarray,
    use_cross: int = 1,
    tol: float = 1e-12,
    max_it: int = 200,
    cut_data: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Coarsen 4 MG levels and solve via `hw1_cutcell_solve_f64` (reuses `cut_data` when provided)."""
    nx, ny, nz = len(x), len(y), len(sig)
    n = nx * ny * nz
    nf = nx * ny
    if cut_data is None:
        meta = pack_brick_meta(brick, cg)
        dims_a = {
            "N": n,
            "NX": nx,
            "NY": ny,
            "NZ": nz,
            "NF": nf,
            "P": len(brick["pool_f32"]),
            "S": len(brick["slots"]),
            "C": len(brick["coarse_f32"]),
        }
        cut_data, _, _, _ = hw_run.run(
            "hw1_cutcell_assemble_f64",
            [
                x,
                y,
                sig,
                eta.ravel(),
                np.zeros(n, dtype=np.float64),
                np.array([h], dtype=np.float64),
                np.array([nx, ny, nz], dtype=np.float64),
                brick["pool_f32"].astype(np.float64),
                brick["slots"].astype(np.float64),
                brick["coarse_f32"].astype(np.float64),
                meta,
            ],
            dims_a,
        )
    cd = cut_data.reshape(n, 20)
    op = cd[:, :10].copy()
    lvls = mg_level_dims(nx, ny, nz)
    mg = [pack_mg_level0_cutcell(op)]
    for li in range(4):
        fx, fy, fz = lvls[li]
        cx, cy, cz = lvls[li + 1]
        c_mg, _, _, _ = hw_run.run(
            "hw_mg_coarsen_f64",
            [mg[-1], np.zeros(cx * cy * cz, dtype=np.float64), np.array([fx, fy, fz], dtype=np.float64)],
            {"NF": fx * fy * fz, "NC": cx * cy * cz},
        )
        mg.append(c_mg.reshape(cx * cy * cz, 9))

    sol_dims = {
        "N": n,
        "N1": lvls[1][0] * lvls[1][1] * lvls[1][2],
        "N2": lvls[2][0] * lvls[2][1] * lvls[2][2],
        "N3": lvls[3][0] * lvls[3][1] * lvls[3][2],
        "N4": lvls[4][0] * lvls[4][1] * lvls[4][2],
    }
    phi, _, _, _ = hw_run.run(
        "hw1_cutcell_solve_f64",
        [
            op,
            mg[1],
            mg[2],
            mg[3],
            mg[4],
            rhs.ravel(),
            np.zeros(n, dtype=np.float64),
            np.array([nx, ny, nz, use_cross, tol, max_it], dtype=np.float64),
        ],
        sol_dims,
    )
    return phi.reshape(nx, ny, nz), cut_data


def run_hullwave_laplace_mms(hw_run: KernelRunner) -> dict:
    """3-grid 3D wavy sigma-grid elliptic Laplace MMS on uniform and stretched sigma."""
    print("\n=== Suite 3: lam_hullwave 3D Wavy Sigma-Grid Laplace MMS ===")
    h = 0.8
    brick = _empty_far_brick()
    results: dict = {}

    # 2-pt Gauss-Legendre nodes/weights on [-1, 1] for exact CV volume-source integration
    gp = np.array([-1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0)], dtype=np.float64)

    for mode, stretched_sig in (("uniform_wavy_sigma", False), ("stretched_wavy_sigma", True)):
        l2_errs, linf_errs = [], []
        for n1d in (9, 17, 33):
            x = np.linspace(0.0, 1.0, n1d, dtype=np.float64)
            y = np.linspace(0.0, 1.0, n1d, dtype=np.float64)
            if stretched_sig:
                # Smooth analytic sigma mapping s(xi) = -1 + xi + 0.15*sin(pi*xi) so refinement is truly nested!
                xi = np.linspace(0.0, 1.0, n1d, dtype=np.float64)
                sig = -1.0 + xi + 0.15 * np.sin(math.pi * xi)
            else:
                sig = np.linspace(-1.0, 0.0, n1d, dtype=np.float64)

            X2, Y2 = np.meshgrid(x, y, indexing="ij")
            eta = _hw_mms_eta(X2, Y2)
            D2 = eta + h
            phi_D, _ = _hw_mms_phi_and_lap(X2, Y2, eta, h)

            # Assemble operator first via zero-RHS dry run or direct assemble
            nx, ny, nz = n1d, n1d, n1d
            n = nx * ny * nz
            nf = nx * ny
            meta = pack_brick_meta(brick, (100.0, 100.0, 100.0))
            cut_data, _, _, _ = hw_run.run(
                "hw1_cutcell_assemble_f64",
                [
                    x,
                    y,
                    sig,
                    eta.ravel(),
                    np.zeros(n, dtype=np.float64),
                    np.array([h], dtype=np.float64),
                    np.array([nx, ny, nz], dtype=np.float64),
                    brick["pool_f32"].astype(np.float64),
                    brick["slots"].astype(np.float64),
                    brick["coarse_f32"].astype(np.float64),
                    meta,
                ],
                {
                    "N": n,
                    "NX": nx,
                    "NY": ny,
                    "NZ": nz,
                    "NF": nf,
                    "P": len(brick["pool_f32"]),
                    "S": len(brick["slots"]),
                    "C": len(brick["coarse_f32"]),
                },
            )
            # Top Dirichlet lifting (exact homogeneous Neumann on all 4 side walls + bottom!)
            rhs = build_cutcell_rhs(x, y, sig, eta, h, cut_data, phi_D, g_hull_fn=lambda pts: np.zeros_like(pts))
            rhs = rhs.reshape(nx, ny, nz)

            # Add exact volume integral int_{Omega_ijk} (-lap phi*) dV via 2x2x2 Gauss quadrature
            xc_f = np.concatenate([[x[0]], 0.5 * (x[:-1] + x[1:]), [x[-1]]])
            yc_f = np.concatenate([[y[0]], 0.5 * (y[:-1] + y[1:]), [y[-1]]])
            sc_f = np.concatenate([[sig[0]], 0.5 * (sig[:-1] + sig[1:]), [sig[-1]]])
            wx, wy, ws = np.diff(xc_f), np.diff(yc_f), np.diff(sc_f)
            xm_c = 0.5 * (xc_f[:-1] + xc_f[1:])
            ym_c = 0.5 * (yc_f[:-1] + yc_f[1:])
            sm_c = 0.5 * (sc_f[:-1] + sc_f[1:])
            src = np.zeros((nx, ny, nz), dtype=np.float64)
            for gx in gp:
                xq = xm_c + 0.5 * wx * gx
                for gy in gp:
                    yq = ym_c + 0.5 * wy * gy
                    Xq2, Yq2 = np.meshgrid(xq, yq, indexing="ij")
                    Dq = _hw_mms_eta(Xq2, Yq2) + h
                    for gs in gp:
                        sq = sm_c + 0.5 * ws * gs
                        Zq = -h + (sq[None, None, :] + 1.0) * Dq[:, :, None]
                        _, neg_lap = _hw_mms_phi_and_lap(Xq2[:, :, None], Yq2[:, :, None], Zq, h)
                        src += 0.125 * neg_lap * (wx[:, None, None] * wy[None, :, None] * ws[None, None, :] * Dq[:, :, None])

            act = cut_data.reshape(nx, ny, nz, 20)[..., 9] > 0.5
            rhs[act] += src[act]

            phi_num, _ = _solve_hw_cutcell(hw_run, x, y, sig, eta, h, brick, (100.0, 100.0, 100.0), rhs, use_cross=1, cut_data=cut_data)
            X3 = np.broadcast_to(x[:, None, None], (nx, ny, nz))
            Y3 = np.broadcast_to(y[None, :, None], (nx, ny, nz))
            Z3 = -h + (sig[None, None, :] + 1.0) * D2[:, :, None]
            phi_ex, _ = _hw_mms_phi_and_lap(X3, Y3, Z3, h)

            vol = wx[:, None, None] * wy[None, :, None] * ws[None, None, :] * D2[:, :, None]
            diff = (phi_num - phi_ex)[act]
            v_act = vol[act]
            l2 = math.sqrt(float(np.sum((diff ** 2) * v_act) / np.sum((phi_ex[act] ** 2) * v_act)))
            linf = float(np.max(np.abs(diff)) / np.max(np.abs(phi_ex[act])))
            l2_errs.append(l2)
            linf_errs.append(linf)

        p_l2_12 = obs_order(l2_errs[0], l2_errs[1])
        p_l2_23 = obs_order(l2_errs[1], l2_errs[2])
        p_inf_23 = obs_order(linf_errs[1], linf_errs[2])
        ok = (p_l2_23 >= 1.85) and (p_inf_23 >= 1.80) and (l2_errs[2] < 2e-3)
        print(
            f"  [{'PASS' if ok else 'FAIL'}] {mode:22s}: "
            f"L2={l2_errs[0]:.3e}->{l2_errs[1]:.3e}->{l2_errs[2]:.3e} (p~={p_l2_12:.2f}, {p_l2_23:.2f}) | "
            f"Linf={linf_errs[2]:.3e} (p~={p_inf_23:.2f})"
        )
        results[mode] = {
            "N": [9, 17, 33],
            "l2_rel": l2_errs,
            "linf_rel": linf_errs,
            "l2_order_12": p_l2_12,
            "l2_order_23": p_l2_23,
            "linf_order_23": p_inf_23,
            "pass": ok,
        }
    return results


# =============================================================================
# Suite 4: lam_hullwave Nonlinear Free-Surface Zakharov BCs + Harmonic WLS MMS
# =============================================================================


def run_hullwave_fs_wls_mms(hw_run: KernelRunner, rk4_run: KernelRunner, surf_run: KernelRunner) -> dict:
    """3-grid MMS for `hw_fs_rhs_f64` (Zakharov kinematic/dynamic BCs) & `hw_wls_eval_f64` (degree-3 harmonic WLS)."""
    print("\n=== Suite 4: lam_hullwave Free-Surface Zakharov BC & Harmonic WLS MMS ===")
    results: dict = {}

    # 4a: Zakharov free-surface RHS (`hw_fs_rhs_f64`) on wavy domain with forward speed U
    h = 0.8
    u_frame = 1.5
    pi = math.pi
    de_errs, dp_errs, w_errs = [], [], []
    for n1d in (9, 17, 33):
        x = np.linspace(0.0, 1.0, n1d, dtype=np.float64)
        y = np.linspace(0.0, 1.0, n1d, dtype=np.float64)
        sig = np.linspace(-1.0, 0.0, n1d, dtype=np.float64)
        nx, ny, nz = n1d, n1d, n1d
        n, nf = nx * ny * nz, nx * ny
        X2, Y2 = np.meshgrid(x, y, indexing="ij")
        eta = 0.06 * np.cos(pi * X2) * np.cos(pi * Y2)
        eta_x = -0.06 * pi * np.sin(pi * X2) * np.cos(pi * Y2)
        eta_y = -0.06 * pi * np.cos(pi * X2) * np.sin(pi * Y2)
        D2 = eta + h

        # Smooth manufactured 3D potential phi*(x, y, z) = cos(pi x) cos(pi y) cosh(k_z (z+h)) / cosh(k_z h)
        # (even symmetry at x=0,1 and y=0,1 so mirror-wall Fornberg stencils are exact to 4th order!)
        kz = math.sqrt(2.0) * pi
        ch_h = math.cosh(kz * h)
        X3 = np.broadcast_to(x[:, None, None], (nx, ny, nz))
        Y3 = np.broadcast_to(y[None, :, None], (nx, ny, nz))
        Z3 = -h + (sig[None, None, :] + 1.0) * D2[:, :, None]
        phi3 = np.cos(pi * X3) * np.cos(pi * Y3) * np.cosh(kz * (Z3 + h)) / ch_h

        # Surface potential phi_S(x, y) = phi*(x, y, eta(x, y)) and its exact horizontal/vertical derivatives
        ch_s = np.cosh(kz * D2) / ch_h
        sh_s = np.sinh(kz * D2) / ch_h
        cx2, cy2 = np.cos(pi * X2), np.cos(pi * Y2)
        sx2, sy2 = np.sin(pi * X2), np.sin(pi * Y2)
        phi_s = cx2 * cy2 * ch_s
        w_ex = cx2 * cy2 * kz * sh_s  # dphi/dz at z = eta
        # Chain rule: d(phi_S)/dx = phi_x + w * eta_x
        phi_s_x = -pi * sx2 * cy2 * ch_s + w_ex * eta_x
        phi_s_y = -pi * cx2 * sy2 * ch_s + w_ex * eta_y

        g_eta2 = 1.0 + eta_x ** 2 + eta_y ** 2
        de_ex = u_frame * eta_x - (eta_x * phi_s_x + eta_y * phi_s_y) + w_ex * g_eta2
        dp_ex = u_frame * phi_s_x - GRAV * eta - 0.5 * (phi_s_x ** 2 + phi_s_y ** 2) + 0.5 * (w_ex ** 2) * g_eta2

        # Pack HwCutCellData[N, 20] (only act = 1.0 at col+nz-2..col+nz-5 is read by hw_fs_rhs_f64)
        cut_data = np.zeros((n, 20), dtype=np.float64)
        cut_data[:, 9] = 1.0
        # Pack HwWaterplaneNode[NF, 5]: (eta, phiS, layer, nh.re, nh.im)
        wp = np.zeros((nf, 5), dtype=np.float64)
        wp[:, 0] = eta.ravel()
        wp[:, 1] = phi_s.ravel()
        wp[:, 2] = 0.0  # layer 0 (TOP_S)

        sx_idx, sx_d1, sx_d4 = build_hstencil(x)
        sy_idx, sy_d1, sy_d4 = build_hstencil(y)
        wsig = build_wsig(sig)
        zeros_nf = np.zeros(nf, dtype=np.float64)

        out, _, _, _ = rk4_run.run(
            "hw_fs_rhs_f64",
            [
                phi3.ravel(),
                cut_data,
                wp,
                zeros_nf,  # nu
                zeros_nf,  # etaT
                zeros_nf,  # phiT
                x,
                y,
                sig,
                sx_idx.astype(np.float64),
                sx_d1,
                sx_d4,
                sy_idx.astype(np.float64),
                sy_d1,
                sy_d4,
                np.array([wsig[0], wsig[1], wsig[2], wsig[3], wsig[4], h, GRAV, u_frame, 0.0, nx, ny, nz], dtype=np.float64),
            ],
            {"N": n, "NX": nx, "NY": ny, "NZ": nz, "NF": nf, "NX5": 5 * nx, "NY5": 5 * ny},
        )
        res3 = out.reshape(nx, ny, 3)
        de_num, dp_num, w_num = res3[..., 0], res3[..., 1], res3[..., 2]
        de_errs.append(float(np.linalg.norm(de_num - de_ex) / np.linalg.norm(de_ex)))
        dp_errs.append(float(np.linalg.norm(dp_num - dp_ex) / np.linalg.norm(dp_ex)))
        w_errs.append(float(np.linalg.norm(w_num - w_ex) / np.linalg.norm(w_ex)))

    p_de = obs_order(de_errs[1], de_errs[2])
    p_dp = obs_order(dp_errs[1], dp_errs[2])
    p_w = obs_order(w_errs[1], w_errs[2])
    ok_fs = (p_de >= 3.7) and (p_dp >= 3.7) and (p_w >= 3.7)
    print(
        f"  [{'PASS' if ok_fs else 'FAIL'}] hw_fs_rhs_f64       : "
        f"dEta L2={de_errs[0]:.2e}->{de_errs[2]:.2e} (p~={p_de:.2f}) | "
        f"dPhi L2={dp_errs[0]:.2e}->{dp_errs[2]:.2e} (p~={p_dp:.2f}) | "
        f"w L2={w_errs[0]:.2e}->{w_errs[2]:.2e} (p~={p_w:.2f})"
    )
    results["zakharov_fs_rhs"] = {
        "N": [9, 17, 33],
        "deta_l2_rel": de_errs,
        "dphi_l2_rel": dp_errs,
        "w_l2_rel": w_errs,
        "deta_order_23": p_de,
        "dphi_order_23": p_dp,
        "w_order_23": p_w,
        "pass": ok_fs,
    }

    # 4b: Degree-3 harmonic WLS surface reconstruction MMS (`hw_wls_eval_f64`) on submerged sphere
    brick = bake_sphere_brick(fine_spacing=0.005)
    # 24 Fibonacci-spiral surface query points on the submerged sphere (centered at CENTER, radius A_RAD)
    nq = 24
    golden = (1.0 + math.sqrt(5.0)) / 2.0
    q_pts, q_norms = [], []
    for k in range(nq):
        z_u = 1.0 - 2.0 * (k + 0.5) / nq
        r_xy = math.sqrt(max(1.0 - z_u * z_u, 0.0))
        th = 2.0 * math.pi * k / golden
        n_vec = np.array([r_xy * math.cos(th), r_xy * math.sin(th), z_u], dtype=np.float64)
        q_norms.append(n_vec)
        q_pts.append(CENTER + A_RAD * n_vec)
    q_pts = np.array(q_pts, dtype=np.float64)
    q_norms = np.array(q_norms, dtype=np.float64)
    q_phi_ex = dipole_phi(q_pts)
    q_grad_ex = dipole_grad(q_pts)
    q_gn = np.sum(q_grad_ex * q_norms, axis=-1)
    # Pack HwWlsQuery[NQ, 8]: pos(3), norm(3), gn(1), active(1)
    queries = np.zeros((nq, 8), dtype=np.float64)
    queries[:, 0:3] = q_pts
    queries[:, 3:6] = q_norms
    queries[:, 6] = q_gn
    queries[:, 7] = 1.0

    phi_wls_errs, grad_wls_errs = [], []
    for dx_s in (0.05, 0.025, 0.0125):
        x = np.arange(-0.6, 0.6 + 0.5 * dx_s, dx_s, dtype=np.float64)
        y = np.arange(-0.6, 0.6 + 0.5 * dx_s, dx_s, dtype=np.float64)
        nz = int(round(H_DEPTH / dx_s)) + 1
        sig = np.linspace(-1.0, 0.0, nz, dtype=np.float64)
        nx, ny = len(x), len(y)
        n, nf = nx * ny * nz, nx * ny
        eta = np.zeros((nx, ny), dtype=np.float64)
        meta = pack_brick_meta(brick, tuple(CENTER))
        cut_data, _, _, _ = hw_run.run(
            "hw1_cutcell_assemble_f64",
            [
                x,
                y,
                sig,
                eta.ravel(),
                np.zeros(n, dtype=np.float64),
                np.array([H_DEPTH], dtype=np.float64),
                np.array([nx, ny, nz], dtype=np.float64),
                brick["pool_f32"].astype(np.float64),
                brick["slots"].astype(np.float64),
                brick["coarse_f32"].astype(np.float64),
                meta,
            ],
            {
                "N": n,
                "NX": nx,
                "NY": ny,
                "NZ": nz,
                "NF": nf,
                "P": len(brick["pool_f32"]),
                "S": len(brick["slots"]),
                "C": len(brick["coarse_f32"]),
            },
        )
        X3 = np.broadcast_to(x[:, None, None], (nx, ny, nz))
        Y3 = np.broadcast_to(y[None, :, None], (nx, ny, nz))
        Z3 = np.broadcast_to(-H_DEPTH + (sig[None, None, :] + 1.0) * H_DEPTH, (nx, ny, nz))
        pts3 = np.stack([X3, Y3, Z3], axis=-1)
        phi_exact_grid = dipole_phi(pts3)
        phi_s_top = dipole_phi(pts3[:, :, -1, :])

        wls_raw, _, _, _ = surf_run.run(
            "hw_wls_eval_f64",
            [
                queries,
                phi_exact_grid.ravel(),
                cut_data,
                eta.ravel(),
                phi_s_top.ravel(),
                x,
                y,
                sig,
                np.zeros(1, dtype=np.float64),  # rowShape placeholder
                np.zeros(1, dtype=np.float64),  # augShape placeholder
                np.array(
                    [H_DEPTH, 2.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, nx, ny, nz],
                    dtype=np.float64,
                ),
            ],
            {"NQ": nq, "NQ15": 1, "NQ240": 1, "N": n, "NX": nx, "NY": ny, "NZ": nz, "NF": nf},
        )
        wls = wls_raw.reshape(nq, 14)
        ok_cnt = int(np.sum(wls[:, 13] > 0.5))
        if ok_cnt != nq:
            raise RuntimeError(f"hw_wls_eval_f64 only succeeded on {ok_cnt}/{nq} queries at dx={dx_s}")
        phi_err = float(np.linalg.norm(wls[:, 0] - q_phi_ex) / np.linalg.norm(q_phi_ex))
        grad_err = float(np.linalg.norm(wls[:, 1:4] - q_grad_ex) / np.linalg.norm(q_grad_ex))
        phi_wls_errs.append(phi_err)
        grad_wls_errs.append(grad_err)

    p_wls_phi = obs_order(phi_wls_errs[1], phi_wls_errs[2])
    p_wls_grad = obs_order(grad_wls_errs[1], grad_wls_errs[2])
    ok_wls = (p_wls_phi >= 3.0) and (p_wls_grad >= 2.0) and (grad_wls_errs[2] < 1e-2)
    print(
        f"  [{'PASS' if ok_wls else 'FAIL'}] hw_wls_eval_f64     : "
        f"phi L2={phi_wls_errs[0]:.2e}->{phi_wls_errs[1]:.2e}->{phi_wls_errs[2]:.2e} (p~={p_wls_phi:.2f}) | "
        f"grad L2={grad_wls_errs[0]:.2e}->{grad_wls_errs[1]:.2e}->{grad_wls_errs[2]:.2e} (p~={p_wls_grad:.2f})"
    )
    results["harmonic_wls"] = {
        "dx": [0.05, 0.025, 0.0125],
        "phi_l2_rel": phi_wls_errs,
        "grad_l2_rel": grad_wls_errs,
        "phi_order_23": p_wls_phi,
        "grad_order_23": p_wls_grad,
        "pass": ok_wls,
    }
    return results


# =============================================================================
# Suite 5: Symmetry-Plane, Unbounded Domain-Size Doubling, and GCIBM Sub-Cell Shift Consistency
# =============================================================================


def run_consistency_suite(hw_run: KernelRunner, if_run: InterFoamRunner) -> dict:
    """Symmetry-plane, domain-size doubling, and GCIBM sub-cell shift consistency checks (§3.4.3)."""
    print("\n=== Suite 5: Symmetry, Domain-Size & GCIBM Grid-Shift Consistency ===")
    results: dict = {}

    # 5a: lam_hullwave full-domain vs half-domain y=0 symmetry plane
    # (i) Pure wavy sigma-grid (no body cutting y=0) -> exact machine-precision half-vs-full equivalence
    far_brick = _empty_far_brick()
    n_sym = 17
    x_w = np.linspace(0.0, 1.0, n_sym, dtype=np.float64)
    y_w_full = np.linspace(-0.5, 0.5, n_sym, dtype=np.float64)
    y_w_half = np.linspace(0.0, 0.5, (n_sym + 1) // 2, dtype=np.float64)
    sig_w = np.linspace(-1.0, 0.0, n_sym, dtype=np.float64)

    def solve_wavy_sym(y_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        nx, ny, nz = len(x_w), len(y_arr), len(sig_w)
        X2, Y2 = np.meshgrid(x_w, y_arr, indexing="ij")
        eta = 0.06 * np.cos(math.pi * X2) * np.cos(2.0 * math.pi * Y2)
        phi_D = np.cos(math.pi * X2) * np.cos(2.0 * math.pi * Y2)
        n, nf = nx * ny * nz, nx * ny
        meta = pack_brick_meta(far_brick, (100.0, 100.0, 100.0))
        cut_data, _, _, _ = hw_run.run(
            "hw1_cutcell_assemble_f64",
            [
                x_w,
                y_arr,
                sig_w,
                eta.ravel(),
                np.zeros(n, dtype=np.float64),
                np.array([H_DEPTH], dtype=np.float64),
                np.array([nx, ny, nz], dtype=np.float64),
                far_brick["pool_f32"].astype(np.float64),
                far_brick["slots"].astype(np.float64),
                far_brick["coarse_f32"].astype(np.float64),
                meta,
            ],
            {
                "N": n,
                "NX": nx,
                "NY": ny,
                "NZ": nz,
                "NF": nf,
                "P": len(far_brick["pool_f32"]),
                "S": len(far_brick["slots"]),
                "C": len(far_brick["coarse_f32"]),
            },
        )
        rhs = build_cutcell_rhs(x_w, y_arr, sig_w, eta, H_DEPTH, cut_data, phi_D, lambda pts: np.zeros_like(pts))
        phi, _ = _solve_hw_cutcell(hw_run, x_w, y_arr, sig_w, eta, H_DEPTH, far_brick, (100.0, 100.0, 100.0), rhs, use_cross=1, tol=1e-13, cut_data=cut_data)
        act = cut_data.reshape(nx, ny, nz, 20)[..., 9] > 0.5
        return phi, act

    phi_wf, act_wf = solve_wavy_sym(y_w_full)
    phi_wh, act_wh = solve_wavy_sym(y_w_half)
    j0_w = len(y_w_full) // 2
    denom_w = float(np.max(np.abs(phi_wf[:, j0_w:, :][act_wf[:, j0_w:, :]])))
    hw_wavy_mirror = float(np.max(np.abs(phi_wf[:, j0_w:, :] - phi_wf[:, j0_w::-1, :])[act_wf[:, j0_w:, :]])) / denom_w
    hw_wavy_half_vs_full = float(np.max(np.abs(phi_wh[act_wh] - phi_wf[:, j0_w:, :][act_wh]))) / denom_w

    # (ii) Immersed sphere cutting y=0: full-domain mirror symmetry + half-vs-full boundary-CV consistency
    brick = bake_sphere_brick(fine_spacing=0.005)
    mu_sym = np.array([0.3, 0.0, 0.25], dtype=np.float64) * (A_RAD ** 2)

    def sym_phi(pts: np.ndarray) -> np.ndarray:
        r = pts - CENTER
        R = np.maximum(np.linalg.norm(r, axis=-1), 1e-30)
        return np.sum(r * mu_sym, axis=-1) / (R ** 3)

    def sym_grad(pts: np.ndarray) -> np.ndarray:
        r = pts - CENTER
        R = np.maximum(np.linalg.norm(r, axis=-1, keepdims=True), 1e-30)
        mr = np.sum(r * mu_sym, axis=-1, keepdims=True)
        return mu_sym / (R ** 3) - 3.0 * mr * r / (R ** 5)

    dx_sym = 0.05
    x_s = np.arange(-0.6, 0.6 + 0.5 * dx_sym, dx_sym, dtype=np.float64)
    y_full = np.arange(-0.6, 0.6 + 0.5 * dx_sym, dx_sym, dtype=np.float64)
    y_half = np.arange(0.0, 0.6 + 0.5 * dx_sym, dx_sym, dtype=np.float64)
    sig_s = np.linspace(-1.0, 0.0, int(round(H_DEPTH / dx_sym)) + 1, dtype=np.float64)

    def solve_sym_box(y_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        nx, ny, nz = len(x_s), len(y_arr), len(sig_s)
        eta = np.zeros((nx, ny), dtype=np.float64)
        X2, Y2 = np.meshgrid(x_s, y_arr, indexing="ij")
        pts_top = np.stack([X2, Y2, eta], axis=-1)
        phi_D = sym_phi(pts_top)
        n, nf = nx * ny * nz, nx * ny
        meta = pack_brick_meta(brick, tuple(CENTER))
        cut_data, _, _, _ = hw_run.run(
            "hw1_cutcell_assemble_f64",
            [
                x_s,
                y_arr,
                sig_s,
                eta.ravel(),
                np.zeros(n, dtype=np.float64),
                np.array([H_DEPTH], dtype=np.float64),
                np.array([nx, ny, nz], dtype=np.float64),
                brick["pool_f32"].astype(np.float64),
                brick["slots"].astype(np.float64),
                brick["coarse_f32"].astype(np.float64),
                meta,
            ],
            {
                "N": n,
                "NX": nx,
                "NY": ny,
                "NZ": nz,
                "NF": nf,
                "P": len(brick["pool_f32"]),
                "S": len(brick["slots"]),
                "C": len(brick["coarse_f32"]),
            },
        )
        rhs = build_cutcell_rhs(x_s, y_arr, sig_s, eta, H_DEPTH, cut_data, phi_D, sym_grad, wall_grad_fn=sym_grad)
        phi, _ = _solve_hw_cutcell(hw_run, x_s, y_arr, sig_s, eta, H_DEPTH, brick, tuple(CENTER), rhs, use_cross=0, tol=1e-13, cut_data=cut_data)
        act = cut_data.reshape(nx, ny, nz, 20)[..., 9] > 0.5
        return phi, act

    phi_full, act_full = solve_sym_box(y_full)
    phi_half, act_half = solve_sym_box(y_half)
    j0 = len(y_full) // 2
    phi_pos = phi_full[:, j0:, :]
    phi_neg = phi_full[:, j0::-1, :]
    act_pos = act_full[:, j0:, :]
    denom_sym = float(np.max(np.abs(phi_pos[act_pos])))
    hw_mirror_err = float(np.max(np.abs(phi_pos[act_pos] - phi_neg[act_pos]))) / denom_sym
    hw_half_vs_full = float(np.max(np.abs(phi_half[act_half] - phi_pos[act_half]))) / denom_sym
    ok_hw_sym = (
        (hw_wavy_mirror < 1e-11)
        and (hw_wavy_half_vs_full < 1e-11)
        and (hw_mirror_err < 1e-11)
        and (hw_half_vs_full < 1e-3)
    )
    print(
        f"  [{'PASS' if ok_hw_sym else 'FAIL'}] hullwave y=0 symmetry : "
        f"wavy half-vs-full={hw_wavy_half_vs_full:.2e}, sphere mirror={hw_mirror_err:.2e}, "
        f"sphere half-vs-full={hw_half_vs_full:.2e}"
    )
    results["hullwave_symmetry_plane"] = {
        "wavy_mirror_rel": hw_wavy_mirror,
        "wavy_half_vs_full_rel": hw_wavy_half_vs_full,
        "sphere_mirror_rel": hw_mirror_err,
        "sphere_half_vs_full_rel": hw_half_vs_full,
        "pass": ok_hw_sym,
    }

    # 5b: lam_hullwave unbounded domain-size convergence (homog. Neumann outer lateral walls at W = 0.5, 0.8, 1.1, 1.5 m)
    # Isolates pure far-field domain-truncation error by comparing each box size inside the fixed core |x|,|y| <= 0.4 m
    # against the largest domain W_ref = 1.5 m at identical dx = 0.05 m (Oberkampf & Trucano §3.4.3 p. 50).
    dom_widths = [0.5, 0.8, 1.1, 1.5]
    dx_d = 0.05
    sig_d = np.linspace(-1.0, 0.0, int(round(H_DEPTH / dx_d)) + 1, dtype=np.float64)
    dom_core_fields = []
    dom_core_acts = []
    for half_w in dom_widths:
        xd = np.arange(-half_w, half_w + 0.5 * dx_d, dx_d, dtype=np.float64)
        yd = np.arange(-half_w, half_w + 0.5 * dx_d, dx_d, dtype=np.float64)
        nx, ny, nz = len(xd), len(yd), len(sig_d)
        eta = np.zeros((nx, ny), dtype=np.float64)
        X2, Y2 = np.meshgrid(xd, yd, indexing="ij")
        phi_D = sym_phi(np.stack([X2, Y2, eta], axis=-1))
        n, nf = nx * ny * nz, nx * ny
        meta = pack_brick_meta(brick, tuple(CENTER))
        cut_data, _, _, _ = hw_run.run(
            "hw1_cutcell_assemble_f64",
            [
                xd,
                yd,
                sig_d,
                eta.ravel(),
                np.zeros(n, dtype=np.float64),
                np.array([H_DEPTH], dtype=np.float64),
                np.array([nx, ny, nz], dtype=np.float64),
                brick["pool_f32"].astype(np.float64),
                brick["slots"].astype(np.float64),
                brick["coarse_f32"].astype(np.float64),
                meta,
            ],
            {
                "N": n,
                "NX": nx,
                "NY": ny,
                "NZ": nz,
                "NF": nf,
                "P": len(brick["pool_f32"]),
                "S": len(brick["slots"]),
                "C": len(brick["coarse_f32"]),
            },
        )

        def bottom_only_grad(pts: np.ndarray) -> np.ndarray:
            g = sym_grad(pts)
            out_g = np.zeros_like(g)
            out_g[..., 2] = g[..., 2]
            return out_g

        rhs = build_cutcell_rhs(xd, yd, sig_d, eta, H_DEPTH, cut_data, phi_D, sym_grad, wall_grad_fn=bottom_only_grad)
        phi, _ = _solve_hw_cutcell(hw_run, xd, yd, sig_d, eta, H_DEPTH, brick, tuple(CENTER), rhs, use_cross=0, tol=1e-12, cut_data=cut_data)
        act = cut_data.reshape(nx, ny, nz, 20)[..., 9] > 0.5
        ix_c = np.where(np.abs(xd) <= 0.4001)[0]
        iy_c = np.where(np.abs(yd) <= 0.4001)[0]
        dom_core_fields.append(phi[np.ix_(ix_c, iy_c, np.arange(nz))])
        dom_core_acts.append(act[np.ix_(ix_c, iy_c, np.arange(nz))])

    phi_ref_d = dom_core_fields[-1]
    act_ref_d = dom_core_acts[-1]
    dom_trunc_errs = [
        float(np.linalg.norm((pf - phi_ref_d)[act_ref_d]) / np.linalg.norm(phi_ref_d[act_ref_d]))
        for pf in dom_core_fields[:-1]
    ]
    ok_dom = (dom_trunc_errs[2] < dom_trunc_errs[1] < dom_trunc_errs[0]) and (dom_trunc_errs[2] < 1e-2)
    print(
        f"  [{'PASS' if ok_dom else 'FAIL'}] hullwave domain size  : "
        f"W={dom_widths[:-1]} vs {dom_widths[-1]} m -> trunc L2="
        f"{dom_trunc_errs[0]:.3e}->{dom_trunc_errs[1]:.3e}->{dom_trunc_errs[2]:.3e}"
    )
    results["hullwave_domain_size"] = {
        "half_widths_m": dom_widths[:-1],
        "ref_half_width_m": dom_widths[-1],
        "truncation_l2_rel": dom_trunc_errs,
        "monotonic": bool(dom_trunc_errs[2] < dom_trunc_errs[1] < dom_trunc_errs[0]),
        "pass": ok_dom,
    }

    # 5c & 5d: lam_interfoam reflection symmetry & 3-offset GCIBM sub-cell shift sweep via production
    # `if0_sdf_two_level_geom` (uniform) and `if0_sdf_stretched_two_level_geom` (stretched).
    nx_i, ny_i, nz_i = 24, 20, 20
    dx_i = 0.06
    dt_i = 0.004
    r_sph = 0.25
    u_inf_i = 1.0
    dims_i = (nx_i, ny_i, nz_i)
    n_tot_i = nx_i * ny_i * nz_i
    origin_i = (-0.5 * nx_i * dx_i, -0.5 * ny_i * dx_i, -0.5 * nz_i * dx_i)
    zc_i = origin_i[2] + (np.arange(nz_i, dtype=np.float64) + 0.5) * dx_i

    # Bake format-v2 two-level SDF brick for R = 0.25 m sphere centered at origin (sym_axis=1, y>=0)
    def _bake_r25_sphere_brick() -> dict:
        sp = 0.005
        pad = 0.06
        lo, hi = -r_sph - pad, r_sph + pad
        fnx = int(math.ceil((hi - lo) / sp)) + 1
        fny = int(math.ceil((hi - 0.0) / sp)) + 1
        ch = sp * 4.0
        cnx = int(math.ceil((hi - lo) / ch)) + 1
        cny = int(math.ceil((hi - 0.0) / ch)) + 1
        return build_two_level_brick_py(
            exact_fn=lambda x, y, z: math.sqrt(x * x + y * y + z * z) - r_sph,
            fine_dims=(fnx, fny, fnx),
            fine_origin=(lo, 0.0, lo),
            fine_spacing=(sp, sp, sp),
            coarse_dims=(cnx, cny, cnx),
            coarse_origin=(lo, 0.0, lo),
            coarse_spacing=(ch, ch, ch),
            block_size=8,
            band=0.05,
            sym_axis=1,
            sym_value=0.0,
        )

    sph_bk = _bake_r25_sphere_brick()
    bk_pool = sph_bk["pool_f32"]
    bk_slots = sph_bk["slots"].astype(np.float32)
    bk_coarse = sph_bk["coarse_f32"]
    bk_dims_f32 = np.array(pack_two_level_dims_f32(sph_bk), dtype=np.float32)
    bk_geom_f32 = np.array(pack_two_level_geom_f32(sph_bk), dtype=np.float32)
    if0_dims = {"N": n_tot_i, "P": len(bk_pool), "S": len(bk_slots), "C": len(bk_coarse)}

    bc_i = np.zeros(dims_i, dtype=np.float64)
    bc_i[0, :, :] = 1.0
    bc_i[-1, :, :] = 1.0
    bc_i[:, 0, :] = -1.0
    bc_i[:, -1, :] = -1.0
    bc_i[:, :, 0] = -1.0
    bc_i[:, :, -1] = -1.0

    def build_sphere_if(shift_z: float, u_flow: float) -> tuple[np.ndarray, np.ndarray]:
        """Rasterize sphere via production `if0_sdf_two_level_geom` (cubic chi + 5x5 sub-cell apertures)."""
        z_arr = np.zeros(dims_i, dtype=np.float64)
        u_arr = np.where(bc_i > -0.5, u_flow, 0.0)
        base = _make_if_cells(dims_i, False, u_arr, z_arr, z_arr, bc=bc_i, phi=np.full(dims_i, 10.0))
        base[..., 2] = np.broadcast_to((GRAV * zc_i)[None, None, :], dims_i).astype(np.float32)
        pose_f32 = np.array(pack_pose_f32((0.0, 0.0, shift_z), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), 0.0), dtype=np.float32)
        g_tail = np.array([nx_i, ny_i, nz_i, origin_i[0], origin_i[1], origin_i[2], dx_i, 0.65 * dx_i], dtype=np.float32)
        cells = if_run.run(
            "if0_sdf_two_level_geom",
            [base, bk_pool, bk_slots, bk_coarse, bk_dims_f32, bk_geom_f32, pose_f32, g_tail],
            if0_dims,
        ).reshape(*dims_i, 15)
        # Zero velocity inside inactive solid cells (phi <= 0), matching `apply_solid_vel_init`
        act_f = (cells[..., 4] > 0.0).astype(np.float32)
        cells[..., 6] *= act_f
        cells[..., 7] *= act_f
        cells[..., 8] *= act_f
        return cells, _pack_if_tail(dims_i, dt_i, dx_i, u_inf=u_flow)

    # Mildly stretched rectilinear grid centered at origin (exact cell-face symmetry across y = 0)
    def _make_sym_stretched_axis(n_ax: int, length: float, eps: float = 0.14) -> tuple[np.ndarray, np.ndarray]:
        xi = np.linspace(0.0, 1.0, n_ax + 1, dtype=np.float64)
        # Smooth symmetric mapping around 0.5: finer near center (sphere), coarser near outer walls
        xf = length * (xi - 0.5 - (eps / (2.0 * math.pi)) * np.sin(2.0 * math.pi * xi))
        return 0.5 * (xf[:-1] + xf[1:]), np.diff(xf)

    xs_i, dxs_i = _make_sym_stretched_axis(nx_i, nx_i * dx_i)
    ys_i, dys_i = _make_sym_stretched_axis(ny_i, ny_i * dx_i)
    zs_i, dzs_i = _make_sym_stretched_axis(nz_i, nz_i * dx_i)
    pos_s = np.stack(
        [
            np.broadcast_to(xs_i[:, None, None], dims_i),
            np.broadcast_to(ys_i[None, :, None], dims_i),
            np.broadcast_to(zs_i[None, None, :], dims_i),
        ],
        axis=-1,
    ).astype(np.float32)
    dxyz_s = np.stack(
        [
            np.broadcast_to(dxs_i[:, None, None], dims_i),
            np.broadcast_to(dys_i[None, :, None], dims_i),
            np.broadcast_to(dzs_i[None, None, :], dims_i),
        ],
        axis=-1,
    ).astype(np.float64)
    dz_center_s = float(dzs_i[nz_i // 2])

    def build_sphere_if_stretched(shift_z: float, u_flow: float) -> tuple[np.ndarray, np.ndarray]:
        """Rasterize sphere via production `if0_sdf_stretched_two_level_geom`."""
        z_arr = np.zeros(dims_i, dtype=np.float64)
        u_arr = np.where(bc_i > -0.5, u_flow, 0.0)
        base = _make_if_cells(dims_i, True, u_arr, z_arr, z_arr, bc=bc_i, phi=np.full(dims_i, 10.0), dxyz=dxyz_s)
        base[..., 2] = np.broadcast_to((GRAV * zs_i)[None, None, :], dims_i).astype(np.float32)
        pose_f32 = np.array(pack_pose_f32((0.0, 0.0, shift_z), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), 0.0), dtype=np.float32)
        g_tail = np.array([nx_i, ny_i, nz_i, 0.65], dtype=np.float32)
        cells = if_run.run(
            "if0_sdf_stretched_two_level_geom",
            [base, pos_s, bk_pool, bk_slots, bk_coarse, bk_dims_f32, bk_geom_f32, pose_f32, g_tail],
            if0_dims,
        ).reshape(*dims_i, 18)
        act_f = (cells[..., 4] > 0.0).astype(np.float32)
        cells[..., 6] *= act_f
        cells[..., 7] *= act_f
        cells[..., 8] *= act_f
        return cells, _pack_if_tail(dims_i, dt_i, dz_center_s, u_inf=u_flow)

    # Reflection symmetry check (6 coupled steps at u_flow = 1.0 m/s)
    cells_sym, tail_sym = build_sphere_if(0.0, u_inf_i)
    for _ in range(6):
        cells_sym = if_run.run("if2_sdf_mom_les_predict", [cells_sym, tail_sym], {"N": n_tot_i}).reshape(*dims_i, 15)
        cells_sym = if_run.run("if3_sdf_prgh_rhs_init", [cells_sym, tail_sym], {"N": n_tot_i}).reshape(*dims_i, 15)
        cells_sym = if_run.run("if4_sdf_prgh_poisson_pcg", [cells_sym, tail_sym], {"N": n_tot_i}).reshape(*dims_i, 15)
        cells_sym = if_run.run("if5_sdf_vel_correct", [cells_sym, tail_sym], {"N": n_tot_i}).reshape(*dims_i, 15)

    ux_f = cells_sym[..., 6].astype(np.float64)
    uy_f = cells_sym[..., 7].astype(np.float64)
    uz_f = cells_sym[..., 8].astype(np.float64)
    p_f = cells_sym[..., 9].astype(np.float64)
    u_scale_sym = max(float(np.max(np.abs(ux_f))), 1e-12)
    # y_c is symmetric around 0: index j pairs with ny_i - 1 - j
    ux_sym_err = float(np.max(np.abs(ux_f - ux_f[:, ::-1, :])) / u_scale_sym)
    uy_asym_err = float(np.max(np.abs(uy_f + uy_f[:, ::-1, :])) / u_scale_sym)
    uz_sym_err = float(np.max(np.abs(uz_f - uz_f[:, ::-1, :])) / u_scale_sym)
    p_sym_err = float(np.max(np.abs(p_f - p_f[:, ::-1, :])) / max(float(np.max(np.abs(p_f))), 1e-12))
    ok_if_sym = (ux_sym_err < 1e-4) and (uy_asym_err < 1e-4) and (uz_sym_err < 1e-4) and (p_sym_err < 1e-4)
    print(
        f"  [{'PASS' if ok_if_sym else 'FAIL'}] interfoam y=0 mirror  : "
        f"ux={ux_sym_err:.2e}, uy_anti={uy_asym_err:.2e}, uz={uz_sym_err:.2e}, p={p_sym_err:.2e}"
    )
    results["interfoam_reflection_symmetry"] = {
        "ux_mirror_rel": ux_sym_err,
        "uy_antisym_rel": uy_asym_err,
        "uz_mirror_rel": uz_sym_err,
        "p_mirror_rel": p_sym_err,
        "pass": ok_if_sym,
    }

    # 5d: Standardized 3-offset GCIBM sub-cell grid-shift invariance check on BOTH uniform & stretched grids.
    # Offsets (0, 1/4, 1/2 dx) are 3 genuinely distinct non-mirror-equivalent sub-cell alignments on the even
    # nz = 20 grid: face-aligned (z=0), quarter-cell-aligned (z=+0.25 dx), and cell-center-aligned (z=+0.50 dx).
    exact_buoy = RHO_W * GRAV * (4.0 / 3.0) * math.pi * (r_sph ** 3)
    offsets_frac = (0.0, 0.25, 0.50)
    buoy_vals, rest_fx_vals, run_fx_vals = [], [], []
    buoy_vals_s, rest_fx_vals_s = [], []
    for frac in offsets_frac:
        # Uniform grid via production `if0_sdf_two_level_geom` + `if6_sdf_two_phase_forces`
        c_rest, t_rest = build_sphere_if(frac * dx_i, 0.0)
        f_rest = if_run.run("if6_sdf_two_phase_forces", [c_rest, t_rest], {"N": n_tot_i})
        rest_fx_vals.append(abs(float(f_rest[4])))
        buoy_vals.append(float(f_rest[5]))
        # Running drag (6 steps at u=1.0 m/s)
        c_run, t_run = build_sphere_if(frac * dx_i, u_inf_i)
        for _ in range(6):
            c_run = if_run.run("if2_sdf_mom_les_predict", [c_run, t_run], {"N": n_tot_i}).reshape(*dims_i, 15)
            c_run = if_run.run("if3_sdf_prgh_rhs_init", [c_run, t_run], {"N": n_tot_i}).reshape(*dims_i, 15)
            c_run = if_run.run("if4_sdf_prgh_poisson_pcg", [c_run, t_run], {"N": n_tot_i}).reshape(*dims_i, 15)
            c_run = if_run.run("if5_sdf_vel_correct", [c_run, t_run], {"N": n_tot_i}).reshape(*dims_i, 15)
        f_run = if_run.run("if6_sdf_two_phase_forces", [c_run, t_run], {"N": n_tot_i})
        run_fx_vals.append(float(f_run[4]))

        # Stretched grid via production `if0_sdf_stretched_two_level_geom` + `if6_sdf_stretched_two_phase_forces`
        cs_rest, ts_rest = build_sphere_if_stretched(frac * dz_center_s, 0.0)
        fs_rest = if_run.run("if6_sdf_stretched_two_phase_forces", [cs_rest, ts_rest], {"N": n_tot_i})
        rest_fx_vals_s.append(abs(float(fs_rest[4])))
        buoy_vals_s.append(float(fs_rest[5]))

    buoy_mean_err = abs(float(np.mean(buoy_vals)) - exact_buoy) / exact_buoy
    buoy_spread = (max(buoy_vals) - min(buoy_vals)) / exact_buoy
    rest_fx_max = max(rest_fx_vals)
    run_fx_mean = float(np.mean(run_fx_vals))
    run_fx_spread = (max(run_fx_vals) - min(run_fx_vals)) / max(abs(run_fx_mean), 1e-12)
    buoy_mean_err_s = abs(float(np.mean(buoy_vals_s)) - exact_buoy) / exact_buoy
    buoy_spread_s = (max(buoy_vals_s) - min(buoy_vals_s)) / exact_buoy
    rest_fx_max_s = max(rest_fx_vals_s)
    ok_shift = (
        (buoy_mean_err < 0.03)
        and (buoy_spread < 0.03)
        and (rest_fx_max < 1e-2)
        and (buoy_mean_err_s < 0.03)
        and (buoy_spread_s < 0.03)
        and (rest_fx_max_s < 1e-2)
    )
    print(
        f"  [{'PASS' if ok_shift else 'FAIL'}] interfoam 3-offset    : "
        f"unif buoy err={100*buoy_mean_err:.2f}% (spread {100*buoy_spread:.2f}%), |Fx_rest|={rest_fx_max:.2e} N | "
        f"str buoy err={100*buoy_mean_err_s:.2f}% (spread {100*buoy_spread_s:.2f}%), |Fx_rest|={rest_fx_max_s:.2e} N | "
        f"Fx_run spread={100*run_fx_spread:.1f}%"
    )
    results["interfoam_gcibm_3offset"] = {
        "offsets_dx": list(offsets_frac),
        "exact_buoy_N": exact_buoy,
        "buoy_N": buoy_vals,
        "buoy_mean_rel_err": buoy_mean_err,
        "buoy_spread_rel": buoy_spread,
        "rest_fx_max_N": rest_fx_max,
        "run_fx_N": run_fx_vals,
        "run_fx_spread_rel": run_fx_spread,
        "stretched_buoy_N": buoy_vals_s,
        "stretched_buoy_mean_rel_err": buoy_mean_err_s,
        "stretched_buoy_spread_rel": buoy_spread_s,
        "stretched_rest_fx_max_N": rest_fx_max_s,
        "pass": ok_shift,
    }
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=("c", "metal"), default="c", help="Laminate backend (default: c)")
    ap.add_argument(
        "--only",
        default="interfoam_proj,interfoam_mom,hullwave_laplace,hullwave_fs_wls,consistency",
        help="Comma-separated suites to run",
    )
    ap.add_argument("--json-out", default="", help="Optional path to write structured JSON results")
    args = ap.parse_args()

    wanted = {s.strip() for s in args.only.split(",") if s.strip()}
    lam_bin = find_lam_bin(ROOT)
    work_dir = user_work_dir("mms_consistency")
    os.makedirs(work_dir, exist_ok=True)

    t0 = time.monotonic()
    if_run = InterFoamRunner(lam_bin, work_dir, args.backend)
    hw_run = KernelRunner(lam_bin, HW_CORPUS, work_dir, "f64", args.backend)
    rk4_run = KernelRunner(lam_bin, HW_RK4_CORPUS, work_dir, "f64", args.backend)
    surf_run = KernelRunner(lam_bin, HW_SURF_CORPUS, work_dir, "f64", args.backend)

    out: dict = {"backend": args.backend, "suites": {}}
    if "interfoam_proj" in wanted:
        out["suites"]["interfoam_proj"] = run_interfoam_proj_mms(if_run)
    if "interfoam_mom" in wanted:
        out["suites"]["interfoam_mom"] = run_interfoam_mom_mms(if_run)
    if "hullwave_laplace" in wanted:
        out["suites"]["hullwave_laplace"] = run_hullwave_laplace_mms(hw_run)
    if "hullwave_fs_wls" in wanted:
        out["suites"]["hullwave_fs_wls"] = run_hullwave_fs_wls_mms(hw_run, rk4_run, surf_run)
    if "consistency" in wanted:
        out["suites"]["consistency"] = run_consistency_suite(hw_run, if_run)

    out["wall_s"] = round(time.monotonic() - t0, 2)

    # Check overall pass status across all leaf `pass` / `*_pass` booleans
    def _collect_passes(obj) -> list[bool]:
        flags: list[bool] = []
        if isinstance(obj, dict):
            for k, v in obj.items():
                if (k == "pass" or k.endswith("_pass")) and isinstance(v, bool):
                    flags.append(v)
                else:
                    flags.extend(_collect_passes(v))
        return flags

    all_flags = _collect_passes(out["suites"])
    n_pass = sum(all_flags)
    n_tot = len(all_flags)
    out["all_pass"] = (n_pass == n_tot) and (n_tot > 0)

    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"\nWrote {args.json_out}")

    print(f"\nSummary: {n_pass}/{n_tot} MMS & consistency checks passed in {out['wall_s']:.1f}s")
    return 0 if out["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
