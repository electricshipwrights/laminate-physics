#!/usr/bin/env python3
"""
Deterministic fixture generator & G4 `@grad` verifier for `lam_hullwave/problems_grad.json`
(Issue #87 Milestone 5 — End-to-End Differentiable Nonlinear Steady Wave Drag).

Generates compact, physically valid F64 fixtures for both `@grad` entry kernels in
`lam_hullwave/hullwave_grad.lay`:
  - hw_grad_laplace_drag_f64     (1-solve Cut-Cell Laplace + Bernoulli wave drag objective)
  - hw_grad_steady_wave_drag_f64 (full nonlinear steady wave drag via `Solver.converge` +
                                  `Solver.pcg` + Kelvin DtN preconditioner + `SDFBrick` AD)

Cross-validates exact Kelvin-preconditioned convergence and writes `lam_hullwave/problems_grad.json`
for exhaustive `lam check -grad` central-finite-difference verification wrt `(pool, coarse, geom, pose)`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from gen_lam_hullwave import (
    encode_float_buf,
    encode_int_buf,
    encode_pose,
    encode_two_level_dims,
    encode_two_level_geom,
    jcplx,
    jflt,
    jint,
    jvec3,
    rtuple,
)
from lam_cli import find_lam_bin
from sdf_brick_py import build_two_level_brick_py
from validate_hullwave_m1 import KernelRunner, pack_brick_meta
from validate_hullwave_rk4 import GRAV, RHO, build_hstencil, build_wsig, relaxation_coeff
from validate_hullwave_steady import _column_dtn_fv, _second_diff_modes_fv


def bake_submerged_sphere_brick(radius: float = 0.24):
    """Compact two-level SDF brick for a submerged sphere (fast exhaustive G4 `@grad` checks)."""
    pad = 0.12
    lo, hi = -radius - pad, radius + pad
    h_fine = 0.12
    h_coarse = 0.24
    nx = int(math.ceil((hi - lo) / h_fine)) + 1
    ny = int(math.ceil((hi - 0.0) / h_fine)) + 1
    nz = nx
    cnx = int(math.ceil((hi - lo) / h_coarse)) + 1
    cny = int(math.ceil((hi - 0.0) / h_coarse)) + 1
    cnz = cnx

    def exact_sphere(x, y, z):
        return np.sqrt(x * x + y * y + z * z) - radius

    return build_two_level_brick_py(
        exact_fn=exact_sphere,
        fine_dims=(nx, ny, nz),
        fine_origin=(lo, 0.0, lo),
        fine_spacing=(h_fine, h_fine, h_fine),
        coarse_dims=(cnx, cny, cnz),
        coarse_origin=(lo, 0.0, lo),
        coarse_spacing=(h_coarse, h_coarse, h_coarse),
        block_size=4,
        band=0.14,
        sym_axis=1,
        sym_value=0.0,
    )


def bake_surface_piercing_hull_brick(a: float = 0.42, b: float = 0.31, c: float = 0.34):
    """Compact two-level SDF brick for a surface-piercing half-ellipsoid hull (dry waterplane + solid interior)."""
    h_fine = 0.28
    h_coarse = 0.56
    x0, x1 = -a - 0.14, a + 0.14
    y0, y1 = 0.0, b + 0.14
    z0, z1 = -c - 0.14, 0.22
    nx = int(math.ceil((x1 - x0) / h_fine)) + 1
    ny = int(math.ceil((y1 - y0) / h_fine)) + 1
    nz = int(math.ceil((z1 - z0) / h_fine)) + 1
    cnx = max(4, int(math.ceil((x1 - x0) / h_coarse)) + 1)
    cny = max(4, int(math.ceil((y1 - y0) / h_coarse)) + 1)
    cnz = max(4, int(math.ceil((z1 - z0) / h_coarse)) + 1)

    def exact_sp_hull(x, y, z):
        ze = np.minimum(z, 0.0)
        q = np.sqrt((x / a) ** 2 + (y / b) ** 2 + (ze / c) ** 2 + 1.0e-12)
        return np.maximum((q - 1.0) * min(a, b, c), z - 0.22)

    return build_two_level_brick_py(
        exact_fn=exact_sp_hull,
        fine_dims=(nx, ny, nz),
        fine_origin=(x0, y0, z0),
        fine_spacing=(h_fine, h_fine, h_fine),
        coarse_dims=(cnx, cny, cnz),
        coarse_origin=(x0, y0, z0),
        coarse_spacing=(h_coarse, h_coarse, h_coarse),
        block_size=4,
        band=0.22,
        sym_axis=1,
        sym_value=0.0,
    )


def build_shift3d_stencil_1d(a: np.ndarray):
    """Folds PR #99's exact mirror-wall 5-point `build_hstencil` (Neumann-compatible D1 + positive-definite D4)
    into `.shift3d` offsets `{-2, -1, 0, +1, +2}` (all reflected boundary indices already lie inside `+-2`)."""
    N = len(a)
    sx_i, sx_d1, sx_d4 = build_hstencil(a)
    sx_i2 = sx_i.reshape(N, 5)
    sx_d12 = sx_d1.reshape(N, 5)
    sx_d42 = sx_d4.reshape(N, 5)
    D1 = np.zeros((N, N), dtype=np.float64)
    D4 = np.zeros((N, N), dtype=np.float64)
    w1 = np.zeros((N, 5), dtype=np.float64)
    w4 = np.zeros((N, 5), dtype=np.float64)
    for i in range(N):
        for m in range(5):
            j = int(sx_i2[i, m])
            off = j - i + 2
            assert 0 <= off <= 4, f"Mirror stencil index j={j} outside +-2 range for i={i}"
            w1[i, off] += sx_d12[i, m]
            w4[i, off] += sx_d42[i, m]
            D1[i, j] += sx_d12[i, m]
            D4[i, j] += sx_d42[i, m]
    return w1, w4, D1, D4


def build_kelvin_for_shift3d(x, y, sig, h, nu, U, upwind=1.0, grav=GRAV):
    wx1, wx4, D1x, D4x = build_shift3d_stencil_1d(x)
    wy1, wy4, _, _ = build_shift3d_stencil_1d(y)
    wsig = build_wsig(sig)
    Nx, Ny = len(x), len(y)
    nu_x = np.min(nu, axis=1)
    nu_y = np.min(nu, axis=0)
    A = U * D1x - (upwind * abs(U)) * D4x - np.diag(nu_x)

    lam_x, Vx, Vxinv, Wx = _second_diff_modes_fv(x)
    lam_y, Vy, Vyinv, Wy = _second_diff_modes_fv(y)
    nu_m = np.array([float(np.sum(Wy * nu_y * (Vy[:, m] ** 2))) for m in range(Ny)], dtype=np.float64)

    k_inv = np.empty((Ny, Nx, Nx), dtype=np.float64)
    eye_x = np.eye(Nx, dtype=np.float64)
    for m in range(Ny):
        kap = _column_dtn_fv(lam_x + lam_y[m], sig, h, wsig)
        Am = A - nu_m[m] * eye_x
        Km = (Am @ Am) / grav + (Vx * kap[None, :]) @ Vxinv
        k_inv[m] = np.linalg.inv(Km)
    sW = np.sqrt(Wx[:, None] * Wy[None, :])
    return wx1, wx4, wy1, wy4, wsig, A, k_inv, Vy, Vyinv, nu_m, sW


def pack_hwg_grid_cells(x, y, sig, h, eps_scale=0.6):
    Nx, Ny, Nz = len(x), len(y), len(sig)
    N = Nx * Ny * Nz
    arr = np.zeros((N, 29), dtype=np.float64)
    idx = 0
    for ix in range(Nx):
        xm = 0.5 * (x[ix - 1] + x[ix]) if ix > 0 else x[0]
        xp = 0.5 * (x[ix] + x[ix + 1]) if ix + 1 < Nx else x[-1]
        wx = xp - xm
        dxm = (x[ix] - x[ix - 1]) if ix > 0 else (x[1] - x[0])
        dxp = (x[ix + 1] - x[ix]) if ix + 1 < Nx else (x[-1] - x[-2])
        dxspan = (x[ix + 1] - x[ix - 1]) if (0 < ix < Nx - 1) else (dxp if ix == 0 else dxm)
        for iy in range(Ny):
            ym = 0.5 * (y[iy - 1] + y[iy]) if iy > 0 else y[0]
            yp = 0.5 * (y[iy] + y[iy + 1]) if iy + 1 < Ny else y[-1]
            wy = yp - ym
            dym = (y[iy] - y[iy - 1]) if iy > 0 else (y[1] - y[0])
            dyp = (y[iy + 1] - y[iy]) if iy + 1 < Ny else (y[-1] - y[-2])
            dyspan = (y[iy + 1] - y[iy - 1]) if (0 < iy < Ny - 1) else (dyp if iy == 0 else dym)
            for iz in range(Nz):
                sm = 0.5 * (sig[iz - 1] + sig[iz]) if iz > 0 else sig[0]
                sp = 0.5 * (sig[iz] + sig[iz + 1]) if iz + 1 < Nz else sig[-1]
                ws = sp - sm
                dsm = (sig[iz] - sig[iz - 1]) if iz > 0 else (sig[1] - sig[0])
                dsp = (sig[iz + 1] - sig[iz]) if iz + 1 < Nz else (sig[-1] - sig[-2])
                dsspan = (sig[iz + 1] - sig[iz - 1]) if (0 < iz < Nz - 1) else (dsp if iz == 0 else dsm)
                dz_phys = ws * h
                arr[idx] = [
                    x[ix], y[iy], sig[iz],
                    wx, wy, ws,
                    dxm, dym, dsm,
                    dxp, dyp, dsp,
                    dxspan, dyspan, dsspan,
                    sm, sp,
                    1.0 if iz == Nz - 1 else 0.0,
                    1.0 if iz == Nz - 2 else 0.0,
                    1.0 if (0 < ix < Nx - 1) else 0.0,
                    1.0 if ix > 0 else 0.0,
                    1.0 if ix + 1 < Nx else 0.0,
                    1.0 if iy > 0 else 0.0,
                    1.0 if iy + 1 < Ny else 0.0,
                    1.0 if iz > 0 else 0.0,
                    1.0 if iz + 1 < Nz else 0.0,
                    eps_scale * wx, eps_scale * wy, eps_scale * dz_phys,
                ]
                idx += 1
    return arr


def encode_hwg_grid_cell(row):
    return rtuple(
        jvec3(row[0:3], False),
        jvec3(row[3:6], False),
        jvec3(row[6:9], False),
        jvec3(row[9:12], False),
        jvec3(row[12:15], False),
        jcplx(row[15], row[16], False),
        jvec3(row[17:20], False),
        jvec3(row[20:23], False),
        jvec3(row[23:26], False),
        jvec3(row[26:29], False),
    )


def pack_hwg_fs_cells(x, y, sW, nu, wx1, wx4, wy1, wy4):
    Nx, Ny = len(x), len(y)
    NF = Nx * Ny
    arr = np.zeros((NF, 24), dtype=np.float64)
    idx = 0
    for ix in range(Nx):
        for iy in range(Ny):
            arr[idx] = [
                x[ix], y[iy], sW[ix, iy], nu[ix, iy],
                *wx1[ix], *wx4[ix], *wy1[iy], *wy4[iy],
            ]
            idx += 1
    return arr


def encode_hwg_fs_cell(row):
    return rtuple(
        jcplx(row[0], row[1], False),
        *[jflt(v, False) for v in row[2:24]],
    )


def main():
    ap = argparse.ArgumentParser(description="Generate hullwave_grad & hullwave_grad_2dof fixtures.")
    ap.add_argument("--only-0dof", action="store_true", help="Only generate lam_hullwave/problems_grad.json")
    ap.add_argument("--only-2dof", action="store_true", help="Only generate lam_hullwave/problems_grad_2dof.json")
    args = ap.parse_args()
    do_0dof = not args.only_2dof
    do_2dof = not args.only_0dof

    lam_bin = find_lam_bin(ROOT)
    grad_lay = os.path.join(ROOT, "lam_hullwave", "hullwave_grad.lay")
    grad_2dof_lay = os.path.join(ROOT, "lam_hullwave", "hullwave_grad_2dof.lay")

    def build_case(
        label, brick, cg, x, y, sig, h_depth, u_frame, upwind, beta_mix,
        eps_scale, eta_amp, phi_amp, pcg_tol, pcg_max_it, conv_tol, conv_max_it,
        w_fz, w_my, runner,
    ):
        Nx, Ny, Nz = len(x), len(y), len(sig)
        N = Nx * Ny * Nz
        NF = Nx * Ny
        nu = relaxation_coeff(x, y, nu_max=4.0, xmin=0.55, xmax=0.45, ymin=0.0, ymax=0.0)
        wx1, wx4, wy1, wy4, wsig, A, k_inv, Vy, Vyinv, nu_m, sW = build_kelvin_for_shift3d(
            x, y, sig, h_depth, nu, u_frame, upwind=upwind, grav=GRAV,
        )
        grid_cells = pack_hwg_grid_cells(x, y, sig, h_depth, eps_scale=eps_scale)
        fs_cells = pack_hwg_fs_cells(x, y, sW, nu, wx1, wx4, wy1, wy4)

        X2, Y2 = np.meshgrid(x, y, indexing="ij")
        eta2_k1 = eta_amp * np.cos(2.0 * X2) * np.cos(1.5 * Y2)
        phiS2_k1 = phi_amp * np.sin(2.0 * X2) * np.cos(1.5 * Y2)
        eta3_k1 = np.repeat(eta2_k1.ravel(), Nz)
        phiS3_k1 = np.repeat(phiS2_k1.ravel(), Nz)

        u0_k2 = np.zeros((NF, 2), dtype=np.float64)
        b_pool = brick["pool_f64"]
        b_slots = brick["slots"]
        b_coarse = brick["coarse_f64"]
        b_meta = pack_brick_meta(brick, cg)

        j1_out, _, _, _ = runner.run(
            "hw_grad_laplace_drag_f64",
            [
                grid_cells, eta3_k1, phiS3_k1,
                np.array([h_depth]), np.array([RHO]), np.array([GRAV]), np.array([u_frame]),
                np.array([Nx, Ny, Nz]), np.array([pcg_tol]), np.array([pcg_max_it]),
                np.array([w_fz]), np.array([w_my]),
                b_pool, b_slots, b_coarse, b_meta,
            ],
            dict(N=N, P=len(b_pool), S=len(b_slots), C=len(b_coarse)),
        )
        j1 = float(j1_out[0])
        assert math.isfinite(j1), f"non-finite j1={j1}"
        print(f"  [{label}] hw_grad_laplace_drag_f64     J = {j1:.12e}")

        j2_out, _, _, _ = runner.run(
            "hw_grad_steady_wave_drag_f64",
            [
                grid_cells, fs_cells, u0_k2, x,
                np.array(wsig), A.ravel(), k_inv.ravel(), Vy.ravel(), Vyinv.ravel(), nu_m,
                np.array([h_depth]), np.array([RHO]), np.array([GRAV]), np.array([u_frame]),
                np.array([upwind]), np.array([beta_mix]),
                np.array([Nx, Ny, Nz]), np.array([pcg_tol]), np.array([pcg_max_it]),
                np.array([conv_tol]), np.array([conv_max_it]),
                np.array([w_fz]), np.array([w_my]),
                b_pool, b_slots, b_coarse, b_meta,
            ],
            dict(
                N=N, NX=Nx, NY=Ny, NF=NF,
                NX2=Nx * Nx, NY2=Ny * Ny, NXXY=Ny * Nx * Nx,
                P=len(b_pool), S=len(b_slots), C=len(b_coarse),
            ),
        )
        j2 = float(j2_out[0])
        assert math.isfinite(j2), f"non-finite j2={j2}"
        print(f"  [{label}] hw_grad_steady_wave_drag_f64 J = {j2:.12e}")

        j_grid = [encode_hwg_grid_cell(grid_cells[i]) for i in range(N)]
        j_fs = [encode_hwg_fs_cell(fs_cells[i]) for i in range(NF)]
        j_dims3 = rtuple(jint(Nx), jint(Ny), jint(Nz))
        j_bdims = encode_two_level_dims(brick)
        j_bgeom = encode_two_level_geom(brick, False)
        j_pose = encode_pose(cg, False)
        j_pool = encode_float_buf(b_pool, False)
        j_slots = encode_int_buf(b_slots)
        j_coarse = encode_float_buf(b_coarse, False)

        t1 = {
            "in": [
                j_grid,
                encode_float_buf(eta3_k1, False),
                encode_float_buf(phiS3_k1, False),
                jflt(h_depth, False),
                jflt(RHO, False),
                jflt(GRAV, False),
                jflt(u_frame, False),
                j_dims3,
                jflt(pcg_tol, False),
                jint(pcg_max_it),
                jflt(w_fz, False),
                jflt(w_my, False),
                j_pool,
                j_slots,
                j_coarse,
                j_bdims,
                j_bgeom,
                j_pose,
            ],
            "out": jflt(j1, False),
        }
        t2 = {
            "in": [
                j_grid,
                j_fs,
                [jcplx(0.0, 0.0, False) for _ in range(NF)],
                encode_float_buf(x, False),
                rtuple(*[jflt(v, False) for v in wsig]),
                encode_float_buf(A.ravel(), False),
                encode_float_buf(k_inv.ravel(), False),
                encode_float_buf(Vy.ravel(), False),
                encode_float_buf(Vyinv.ravel(), False),
                encode_float_buf(nu_m, False),
                jflt(h_depth, False),
                jflt(RHO, False),
                jflt(GRAV, False),
                jflt(u_frame, False),
                jflt(upwind, False),
                jflt(beta_mix, False),
                j_dims3,
                jflt(pcg_tol, False),
                jint(pcg_max_it),
                jflt(conv_tol, False),
                jint(conv_max_it),
                jflt(w_fz, False),
                jflt(w_my, False),
                j_pool,
                j_slots,
                j_coarse,
                j_bdims,
                j_bgeom,
                j_pose,
            ],
            "out": jflt(j2, False),
        }
        return t1, t2, (grid_cells, fs_cells, x, wsig, A, k_inv, Vy, Vyinv, nu_m, b_pool, b_slots, b_coarse, b_meta)

    brick_sp = bake_surface_piercing_hull_brick(a=0.42, b=0.31, c=0.34)
    print(f"Surface-piercing hull brick: pool={brick_sp['pool_f64'].size}, slots={brick_sp['slots'].size}, coarse={brick_sp['coarse_f64'].size}")

    x_sp = np.array([-1.35, -0.80, -0.22, 0.0, 0.22, 0.75, 1.25], dtype=np.float64)
    y_sp = np.array([-0.85, -0.35, -0.08, 0.08, 0.35, 0.85], dtype=np.float64)
    sig_sp = np.array([-1.0, -0.68, -0.42, -0.22, -0.09, 0.0], dtype=np.float64)

    with tempfile.TemporaryDirectory(prefix="gen_lam_hullwave_grad_") as work_dir:
        runner = KernelRunner(lam_bin, grad_lay, os.path.join(work_dir, "grad_c"), dtype="f64", backend="c")

        if do_0dof:
            brick_sub = bake_submerged_sphere_brick(radius=0.16)
            print(f"Submerged sphere brick: pool={brick_sub['pool_f64'].size}, slots={brick_sub['slots'].size}, coarse={brick_sub['coarse_f64'].size}")

            # Case 0: Submerged sphere (7x6x6, N=252, NF=42; offset cg.y=0.011 away from y=0 coarse-brick clamp)
            t1_sub, t2_sub, _ = build_case(
                "submerged-sphere", brick_sub, (0.017, 0.011, -0.393),
                np.linspace(-1.2, 1.0, 7), np.linspace(-0.65, 0.65, 6), np.linspace(-1.0, 0.0, 6),
                h_depth=0.80, u_frame=1.05, upwind=1.0, beta_mix=0.65,
                eps_scale=0.65, eta_amp=0.015, phi_amp=0.030,
                pcg_tol=1e-13, pcg_max_it=250, conv_tol=1e-12, conv_max_it=80,
                w_fz=0.15, w_my=0.25, runner=runner,
            )

            # Case 1: Surface-piercing hull on stretched 7x6x6 tank (N=252, NF=42):
            # exercises 6 dry waterplane nodes (sMask == 0), 2 interior solid nodes (act == 0),
            # off-S harmonic fill + Kelvin recombination, active-neighbor one-sided FD, and GCL stretched grid!
            t1_sp, t2_sp, sp_arrs = build_case(
                "surface-piercing-hull", brick_sp, (0.017, 0.013, -0.013),
                x_sp, y_sp, sig_sp,
                h_depth=0.80, u_frame=0.65, upwind=1.0, beta_mix=0.50,
                eps_scale=0.35, eta_amp=0.012, phi_amp=0.025,
                pcg_tol=1e-11, pcg_max_it=300, conv_tol=1e-10, conv_max_it=150,
                w_fz=0.15, w_my=0.25, runner=runner,
            )

            # Forward field-export fixture for `hw_steady_wave_fields_f64`
            (g_c, fs_c, x_c, wsig_c, A_c, k_inv_c, Vy_c, Vyinv_c, nu_m_c, bp_c, bs_c, bc_c, bm_c) = sp_arrs
            Nx0, Ny0, Nz0 = len(x_sp), len(y_sp), len(sig_sp)
            N0, NF0 = Nx0 * Ny0 * Nz0, Nx0 * Ny0
            f0_out, _, _, flt0f = runner.run(
                "hw_steady_wave_fields_f64",
                [
                    g_c, fs_c, np.zeros((NF0, 2), dtype=np.float64), x_c,
                    np.array(wsig_c), A_c.ravel(), k_inv_c.ravel(), Vy_c.ravel(), Vyinv_c.ravel(), nu_m_c,
                    np.array([0.80]), np.array([RHO]), np.array([GRAV]), np.array([0.65]),
                    np.array([1.0]), np.array([0.50]),
                    np.array([Nx0, Ny0, Nz0]), np.array([1e-11]), np.array([300]),
                    np.array([1e-10]), np.array([150]),
                    bp_c, bs_c, bc_c, bm_c,
                ],
                dict(
                    N=N0, NX=Nx0, NY=Ny0, NF=NF0,
                    NX2=Nx0 * Nx0, NY2=Ny0 * Ny0, NXXY=Ny0 * Nx0 * Nx0,
                    P=len(bp_c), S=len(bs_c), C=len(bc_c),
                ),
            )
            assert flt0f == 0 and len(f0_out) == 2 * NF0 + N0 + 3, f"hw_steady_wave_fields_f64 failed flt=0x{flt0f:x} len={len(f0_out)}"
            u0_f = f0_out[: 2 * NF0].reshape((NF0, 2))
            phi0_f = f0_out[2 * NF0 : 2 * NF0 + N0]
            frc0_f = f0_out[2 * NF0 + N0 : 2 * NF0 + N0 + 3]
            t2_fields = {
                "in": t2_sp["in"][:21] + t2_sp["in"][23:],
                "out": rtuple(
                    rtuple(
                        [jcplx(float(u0_f[i, 0]), float(u0_f[i, 1]), False) for i in range(NF0)],
                        encode_float_buf(phi0_f, False),
                    ),
                    jvec3(frc0_f, False),
                ),
            }

            problems_0dof = [
                {
                    "id": "hw_grad_laplace_drag_f64",
                    "tol": 1.0e-9,
                    "max_dispatches": 204,
                    "max_w_dyn": 13800.0,
                    # Differentiate wrt ALL physical & SDF brick inputs (eta3D, phiS3D, h, rho, grav, uFrame,
                    # wFz, wMy, pool, coarse, brickGeom, pose); exclude static discrete grid table & pcgTol.
                    "grad_active": [
                        False, True, True, True, True, True, True, False,
                        False, False, True, True,
                        True, False, True, False, True, True,
                    ],
                    "tests": [t1_sub, t1_sp],
                },
                {
                    "id": "hw_grad_steady_wave_drag_f64",
                    "tol": 1.0e-8,
                    "max_dispatches": 2157,
                    "max_w_dyn": 145350.0,
                    # Differentiate wrt ALL physical & SDF brick inputs (h, rho, grav, uFrame, upwind,
                    # wFz, wMy, pool, coarse, brickGeom, pose); exclude static mesh/preconditioner tables & tolerances.
                    # Test the surface-piercing hull directly (strict superset of submerged: exercises dry waterplane
                    # nodes, interior solid nodes, harmonic fill, off-S Kelvin recombination, and cross terms).
                    "grad_active": [
                        False, False, False, False, False, False, False, False, False, False,
                        True, True, True, True, True, False, False,
                        False, False, False, False,
                        True, True,
                        True, False, True, False, True, True,
                    ],
                    "tests": [t2_sp],
                },
                {
                    "id": "hw_steady_wave_fields_f64",
                    "tol": 1.0e-8,
                    "tests": [t2_fields],
                },
            ]
            out_path = os.path.join(ROOT, "lam_hullwave", "problems_grad.json")
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(problems_0dof, f, separators=(",", ":"))
            print(f"Wrote {len(problems_0dof)} fixtures to {out_path} ({os.path.getsize(out_path) / 1024:.1f} KiB)")

        if do_2dof:
            runner_2dof = KernelRunner(lam_bin, grad_2dof_lay, os.path.join(work_dir, "grad_2dof_c"), dtype="f64", backend="c")

            # Case 2: 2-DOF free sinkage+trim steady wave drag on surface-piercing hull (7x6x6)
            Nx, Ny, Nz = len(x_sp), len(y_sp), len(sig_sp)
            N, NF = Nx * Ny * Nz, Nx * Ny
            nu_sp = relaxation_coeff(x_sp, y_sp, nu_max=4.0, xmin=0.55, xmax=0.45, ymin=0.0, ymax=0.0)
            wx1, wx4, wy1, wy4, wsig, A, k_inv, Vy, Vyinv, nu_m, sW = build_kelvin_for_shift3d(
                x_sp, y_sp, sig_sp, 0.80, nu_sp, 0.65, upwind=1.0, grav=GRAV,
            )
            grid_sp = pack_hwg_grid_cells(x_sp, y_sp, sig_sp, 0.80, eps_scale=0.35)
            fs_sp = pack_hwg_fs_cells(x_sp, y_sp, sW, nu_sp, wx1, wx4, wy1, wy4)
            # Match discrete calm-water buoyancy on the coarse 7x6x6 grid (plus +2% weight so
            # equilibrium sinkage & trim are genuinely non-zero in the 2-DOF @grad fixture).
            b_pool = brick_sp["pool_f64"]
            b_slots = brick_sp["slots"]
            b_coarse = brick_sp["coarse_f64"]
            b_meta = pack_brick_meta(brick_sp, (0.017, 0.013, -0.013))
            j_fz0, _, _, _ = runner.run(
                "hw_grad_laplace_drag_f64",
                [
                    grid_sp, np.zeros(N, dtype=np.float64), np.zeros(N, dtype=np.float64),
                    np.array([0.80]), np.array([RHO]), np.array([GRAV]), np.array([0.0]),
                    np.array([Nx, Ny, Nz]), np.array([1e-11]), np.array([300]),
                    np.array([1.0]), np.array([0.0]),
                    b_pool, b_slots, b_coarse, b_meta,
                ],
                dict(N=N, P=len(b_pool), S=len(b_slots), C=len(b_coarse)),
            )
            mass_sp = 1.02 * float(j_fz0[0]) / GRAV
            awp_sp = math.pi * 0.42 * 0.31
            il_sp = 0.25 * math.pi * (0.42 ** 3) * 0.31
            j3_out, _, _, flt3 = runner_2dof.run(
                "hw_grad_steady_2dof_wave_drag_f64",
                [
                    grid_sp, fs_sp, np.zeros((NF, 2), dtype=np.float64), np.array([0.0, 0.0]), x_sp,
                    np.array(wsig), A.ravel(), k_inv.ravel(), Vy.ravel(), Vyinv.ravel(), nu_m,
                    np.array([0.80]), np.array([RHO]), np.array([GRAV]), np.array([0.65]),
                    np.array([1.0]), np.array([0.50]),
                    np.array([mass_sp]), np.array([awp_sp]), np.array([il_sp]),
                    np.array([Nx, Ny, Nz]), np.array([1e-11]), np.array([300]),
                    np.array([1e-10]), np.array([150]),
                    np.array([2.5]), np.array([1.5]),
                    b_pool, b_slots, b_coarse, b_meta,
                ],
                dict(
                    N=N, NX=Nx, NY=Ny, NF=NF,
                    NX2=Nx * Nx, NY2=Ny * Ny, NXXY=Ny * Nx * Nx,
                    P=len(b_pool), S=len(b_slots), C=len(b_coarse),
                ),
            )
            j3 = float(j3_out[0])
            assert flt3 == 0 and math.isfinite(j3), f"2DOF steady failed flt=0x{flt3:x} j3={j3}"
            print(f"  [surface-piercing-hull] hw_grad_steady_2dof_wave_drag_f64 J = {j3:.12e}")
            t3_sp = {
                "in": [
                    [encode_hwg_grid_cell(grid_sp[i]) for i in range(N)],
                    [encode_hwg_fs_cell(fs_sp[i]) for i in range(NF)],
                    [jcplx(0.0, 0.0, False) for _ in range(NF)],
                    jcplx(0.0, 0.0, False),
                    encode_float_buf(x_sp, False),
                    rtuple(*[jflt(v, False) for v in wsig]),
                    encode_float_buf(A.ravel(), False),
                    encode_float_buf(k_inv.ravel(), False),
                    encode_float_buf(Vy.ravel(), False),
                    encode_float_buf(Vyinv.ravel(), False),
                    encode_float_buf(nu_m, False),
                    jflt(0.80, False),
                    jflt(RHO, False),
                    jflt(GRAV, False),
                    jflt(0.65, False),
                    jflt(1.0, False),
                    jflt(0.50, False),
                    jflt(mass_sp, False),
                    jflt(awp_sp, False),
                    jflt(il_sp, False),
                    rtuple(jint(Nx), jint(Ny), jint(Nz)),
                    jflt(1e-11, False),
                    jint(300),
                    jflt(1e-10, False),
                    jint(150),
                    jflt(2.5, False),
                    jflt(1.5, False),
                    encode_float_buf(b_pool, False),
                    encode_int_buf(b_slots),
                    encode_float_buf(b_coarse, False),
                    encode_two_level_dims(brick_sp),
                    encode_two_level_geom(brick_sp, False),
                    encode_pose((0.017, 0.013, -0.013), False),
                ],
                "out": jflt(j3, False),
            }
            # Case 3: 2-DOF transom + ITTC-78 viscous drag on surface-piercing hull (7x6x6)
            transom_cfg = np.array([-0.15, 0.22, 0.14], dtype=np.float64)
            visc_cfg = np.array([1.15, 0.84, 1.004], dtype=np.float64)
            j4_out, _, _, flt4 = runner_2dof.run(
                "hw_grad_steady_2dof_transom_drag_f64",
                [
                    grid_sp, fs_sp, np.zeros((NF, 2), dtype=np.float64), np.array([0.0, 0.0]), x_sp,
                    np.array(wsig), A.ravel(), k_inv.ravel(), Vy.ravel(), Vyinv.ravel(), nu_m,
                    np.array([0.80]), np.array([RHO]), np.array([GRAV]), np.array([0.65]),
                    np.array([1.0]), np.array([0.50]),
                    np.array([mass_sp]), np.array([awp_sp]), np.array([il_sp]),
                    np.array([Nx, Ny, Nz]), np.array([1e-11]), np.array([300]),
                    np.array([1e-10]), np.array([150]),
                    np.array([2.5]), np.array([1.5]),
                    transom_cfg, visc_cfg,
                    b_pool, b_slots, b_coarse, b_meta,
                ],
                dict(
                    N=N, NX=Nx, NY=Ny, NF=NF,
                    NX2=Nx * Nx, NY2=Ny * Ny, NXXY=Ny * Nx * Nx,
                    P=len(b_pool), S=len(b_slots), C=len(b_coarse),
                ),
            )
            j4 = float(j4_out[0])
            assert flt4 == 0 and math.isfinite(j4), f"2DOF transom steady failed flt=0x{flt4:x} j4={j4}"
            print(f"  [surface-piercing-hull] hw_grad_steady_2dof_transom_drag_f64 J = {j4:.12e}")
            t4_tr = {
                "in": [
                    [encode_hwg_grid_cell(grid_sp[i]) for i in range(N)],
                    [encode_hwg_fs_cell(fs_sp[i]) for i in range(NF)],
                    [jcplx(0.0, 0.0, False) for _ in range(NF)],
                    jcplx(0.0, 0.0, False),
                    encode_float_buf(x_sp, False),
                    rtuple(*[jflt(v, False) for v in wsig]),
                    encode_float_buf(A.ravel(), False),
                    encode_float_buf(k_inv.ravel(), False),
                    encode_float_buf(Vy.ravel(), False),
                    encode_float_buf(Vyinv.ravel(), False),
                    encode_float_buf(nu_m, False),
                    jflt(0.80, False),
                    jflt(RHO, False),
                    jflt(GRAV, False),
                    jflt(0.65, False),
                    jflt(1.0, False),
                    jflt(0.50, False),
                    jflt(mass_sp, False),
                    jflt(awp_sp, False),
                    jflt(il_sp, False),
                    rtuple(jint(Nx), jint(Ny), jint(Nz)),
                    jflt(1e-11, False),
                    jint(300),
                    jflt(1e-10, False),
                    jint(150),
                    jflt(2.5, False),
                    jflt(1.5, False),
                    jvec3(transom_cfg, False),
                    jvec3(visc_cfg, False),
                    encode_float_buf(b_pool, False),
                    encode_int_buf(b_slots),
                    encode_float_buf(b_coarse, False),
                    encode_two_level_dims(brick_sp),
                    encode_two_level_geom(brick_sp, False),
                    encode_pose((0.017, 0.013, -0.013), False),
                ],
                "out": jflt(j4, False),
            }
            # Forward field-export fixture for `hw_steady_2dof_fields_f64`
            f2_out, _, _, flt2f = runner_2dof.run(
                "hw_steady_2dof_fields_f64",
                [
                    grid_sp, fs_sp, np.zeros((NF, 2), dtype=np.float64), np.array([0.0, 0.0]), x_sp,
                    np.array(wsig), A.ravel(), k_inv.ravel(), Vy.ravel(), Vyinv.ravel(), nu_m,
                    np.array([0.80]), np.array([RHO]), np.array([GRAV]), np.array([0.65]),
                    np.array([1.0]), np.array([0.50]),
                    np.array([mass_sp]), np.array([awp_sp]), np.array([il_sp]),
                    np.array([Nx, Ny, Nz]), np.array([1e-11]), np.array([300]),
                    np.array([1e-10]), np.array([150]),
                    b_pool, b_slots, b_coarse, b_meta,
                ],
                dict(
                    N=N, NX=Nx, NY=Ny, NF=NF,
                    NX2=Nx * Nx, NY2=Ny * Ny, NXXY=Ny * Nx * Nx,
                    P=len(b_pool), S=len(b_slots), C=len(b_coarse),
                ),
            )
            assert flt2f == 0 and len(f2_out) == 2 * NF + N + 3, f"hw_steady_2dof_fields_f64 failed flt=0x{flt2f:x} len={len(f2_out)}"
            u2_f = f2_out[: 2 * NF].reshape((NF, 2))
            phi2_f = f2_out[2 * NF : 2 * NF + N]
            out2_f = f2_out[2 * NF + N : 2 * NF + N + 3]
            t3_fields = {
                "in": t3_sp["in"][:25] + t3_sp["in"][27:],
                "out": rtuple(
                    rtuple(
                        [jcplx(float(u2_f[i, 0]), float(u2_f[i, 1]), False) for i in range(NF)],
                        encode_float_buf(phi2_f, False),
                    ),
                    jvec3(out2_f, False),
                ),
            }

            problems_2dof = [
                {
                    "id": "hw_grad_steady_2dof_wave_drag_f64",
                    "tol": 1.0e-8,
                    "max_dispatches": 2710,
                    "max_w_dyn": 190200.0,
                    # Differentiate wrt ALL physical & SDF brick inputs (h, rho, grav, uFrame, upwind, mass,
                    # wZ, wTh, pool, coarse, brickGeom, pose) through coupled 2-DOF free sinkage+trim equilibrium!
                    "grad_active": [
                        False, False, False, False, False, False, False, False, False, False, False,
                        True, True, True, True, True, False,
                        True, False, False,
                        False, False, False, False, False,
                        True, True,
                        True, False, True, False, True, True,
                    ],
                    "tests": [t3_sp],
                },
                {
                    "id": "hw_grad_steady_2dof_transom_drag_f64",
                    "tol": 1.0e-8,
                    "max_dispatches": 2800,
                    "max_w_dyn": 195000.0,
                    # Differentiate wrt ALL physical, transomCfg, viscCfg & SDF brick inputs!
                    "grad_active": [
                        False, False, False, False, False, False, False, False, False, False, False,
                        True, True, True, True, True, False,
                        True, False, False,
                        False, False, False, False, False,
                        True, True,
                        True, True,
                        True, False, True, False, True, True,
                    ],
                    "tests": [t4_tr],
                },
                {
                    "id": "hw_steady_2dof_fields_f64",
                    "tol": 1.0e-8,
                    "tests": [t3_fields],
                },
            ]
            out_2dof = os.path.join(ROOT, "lam_hullwave", "problems_grad_2dof.json")
            with open(out_2dof, "w", encoding="utf-8") as f:
                json.dump(problems_2dof, f, separators=(",", ":"))
            print(f"Wrote {len(problems_2dof)} fixtures to {out_2dof} ({os.path.getsize(out_2dof) / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
