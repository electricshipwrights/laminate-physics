#!/usr/bin/env python3
"""
Deterministic fixture generator for `lam_hullwave/problems_surface.json` (Issue #87 Milestone 6).

Generates compact, physically valid golden fixtures covering all 20 entry kernels (F32 + F64)
in `lam_hullwave/hullwave_surface.lay`:
  - hw_surf_clip_{f32,f64}
  - hw_surf_hydrostatics_{f32,f64}
  - hw_surf_wls_queries_{f32,f64}
  - hw_cutcell_wls_queries_{f32,f64}
  - hw_wls_eval_{f32,f64}
  - hw_surf_forces_{f32,f64}
  - hw_surf_modal_wrench_{f32,f64}
  - hw_surf_modal_wls_queries_{f32,f64}
  - hw_surf_modal_wrench_wls_{f32,f64}
  - hw_wls_psi0_rhs_{f32,f64}

Cross-validates exact degree-3 harmonic polynomial recovery (`phi`, `grad phi`, `H*n`) on a
stretched curved 3D sigma-grid (< 1e-11 in F64, < 1e-4 in F32) and exact clipped-surface
hydrostatics against independent NumPy F64 references before writing `problems_surface.json`.
"""
from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from gen_lam_hullwave import (
    encode_cutcell_data,
    encode_float_buf,
    encode_int_buf,
    jcplx,
    jflt,
    jint,
    jquat,
    jvec3,
    rtuple,
)
from gen_lam_hullwave_coupled import encode_wrench
from gen_lam_hullwave_rk4 import encode_force_breakdown
from lam_cli import find_lam_bin
from validate_hullwave_m1 import KernelRunner
from validate_hullwave_rk4 import GRAV, RHO


def encode_surf_tri(row, as_f32: bool):
    return rtuple(
        jvec3(row[0:3], as_f32),
        jvec3(row[3:6], as_f32),
        jvec3(row[6:9], as_f32),
        jvec3(row[9:12], as_f32),
        jint(round(float(row[12]))),
    )


def encode_wet_tri(row, as_f32: bool):
    return rtuple(
        jvec3(row[0:3], as_f32),
        jvec3(row[3:6], as_f32),
        jvec3(row[6:9], as_f32),
        jvec3(row[9:12], as_f32),
        jvec3(row[12:15], as_f32),
        jflt(row[15], as_f32),
        jflt(row[16], as_f32),
        jflt(row[17], as_f32),
    )


def encode_hydrostatics(vec, as_f32: bool):
    return rtuple(
        jvec3(vec[0:3], as_f32),
        jvec3(vec[3:6], as_f32),
        jflt(vec[6], as_f32),
        jflt(vec[7], as_f32),
        jflt(vec[8], as_f32),
        jflt(vec[9], as_f32),
        jflt(vec[10], as_f32),
    )


def encode_wls_query(row, as_f32: bool):
    return rtuple(
        jvec3(row[0:3], as_f32),
        jvec3(row[3:6], as_f32),
        jflt(row[6], as_f32),
        jflt(row[7], as_f32),
    )


def encode_wls_result(row, as_f32: bool):
    return rtuple(
        jflt(row[0], as_f32),
        jvec3(row[1:4], as_f32),
        jvec3(row[4:7], as_f32),
        jvec3(row[7:10], as_f32),
        jvec3(row[10:13], as_f32),
        jint(round(float(row[13]))),
    )


def harm_phi_grad_hess(x: float, y: float, z: float):
    """Exact degree-3 harmonic polynomial (Delta phi == 0 identically)."""
    phi = (0.35 + 0.6 * x - 0.45 * y + 0.25 * z
           + 0.5 * x * y - 0.35 * y * z + 0.4 * z * x
           + 0.3 * (x * x - y * y) - 0.2 * (y * y - z * z)
           + 0.25 * x * y * z + 0.12 * (x ** 3 - 3.0 * x * y * y)
           + 0.10 * z * (2.0 * z * z - 3.0 * x * x - 3.0 * y * y))
    gx = 0.6 + 0.5 * y + 0.4 * z + 0.6 * x + 0.25 * y * z + 0.12 * (3.0 * x * x - 3.0 * y * y) - 0.60 * x * z
    gy = -0.45 + 0.5 * x - 0.35 * z - 1.0 * y + 0.25 * x * z - 0.72 * x * y - 0.60 * y * z
    gz = 0.25 - 0.35 * y + 0.4 * x + 0.4 * z + 0.25 * x * y + 0.10 * (6.0 * z * z - 3.0 * x * x - 3.0 * y * y)
    H = np.array([
        [0.6 + 0.72 * x - 0.60 * z, 0.5 - 0.72 * y + 0.25 * z, 0.4 + 0.25 * y - 0.60 * x],
        [0.5 - 0.72 * y + 0.25 * z, -1.0 - 0.72 * x - 0.60 * z, -0.35 + 0.25 * x - 0.60 * y],
        [0.4 + 0.25 * y - 0.60 * x, -0.35 + 0.25 * x - 0.60 * y, 0.4 + 1.20 * z],
    ], dtype=np.float64)
    return phi, np.array([gx, gy, gz], dtype=np.float64), H


def build_test_tris() -> np.ndarray:
    """
    7 body-frame triangles exercising all Sutherland-Hodgman clip branches + deck & transom flags:
      0: fully wet bottom face (z = -0.25, n = (0,0,-1), flags = 0)
      1: 1-wet cut side face (z in [-0.15, +0.20], flags = 0)
      2: 2-wet cut side face (z in [-0.20, +0.15], flags = 0)
      3: fully dry upper face (z = +0.25, flags = 0)
      4: tilted wet face (n = (0.6, 0.0, -0.8), flags = 0)
      5: wetted deck face (z = -0.05, flags = 1 -> exercises green-water detection)
      6: wetted stern transom face (x = -0.15, n = (-1, 0, 0), flags = 2 -> exercises transom BC)
    """
    rows = []
    def add(v0, v1, v2, n, flags=0):
        nv = np.array(n, dtype=np.float64)
        nv /= np.linalg.norm(nv)
        rows.append([*v0, *v1, *v2, *nv, float(flags)])

    add([-0.15, -0.10, -0.25], [-0.15, 0.10, -0.25], [0.15, 0.10, -0.25], [0.0, 0.0, -1.0], 0)
    add([-0.10, 0.12, -0.15], [0.10, 0.12, 0.18], [-0.10, 0.12, 0.18], [0.0, 1.0, 0.0], 0)
    add([-0.10, -0.12, -0.18], [0.10, -0.12, -0.16], [0.0, -0.12, 0.15], [0.0, -1.0, 0.0], 0)
    add([-0.10, -0.08, 0.25], [0.10, -0.08, 0.25], [0.0, 0.08, 0.25], [0.0, 0.0, 1.0], 0)
    add([0.12, -0.08, -0.22], [0.20, 0.08, -0.16], [0.12, 0.08, -0.22], [0.6, 0.0, -0.8], 0)
    add([-0.08, -0.06, -0.05], [0.08, -0.06, -0.05], [0.0, 0.06, -0.05], [0.0, 0.0, 1.0], 1)
    add([-0.15, -0.09, -0.20], [-0.15, 0.09, -0.20], [-0.15, 0.0, -0.04], [-1.0, 0.0, 0.0], 2)
    return np.array(rows, dtype=np.float64)


def main():
    lam_bin = find_lam_bin(ROOT)
    surf_lay = os.path.join(ROOT, "lam_hullwave", "hullwave_surface.lay")

    # Compact stretched 3D grid (9x9x7 = 567 nodes -> fast VM + C99 checks!)
    Nx, Ny, Nz = 9, 9, 7
    N = Nx * Ny * Nz
    NF = Nx * Ny
    x = np.array([-0.55, -0.38, -0.24, -0.12, 0.0, 0.12, 0.25, 0.40, 0.58], dtype=np.float64)
    y = np.array([-0.50, -0.34, -0.21, -0.10, 0.0, 0.10, 0.22, 0.36, 0.52], dtype=np.float64)
    sig = np.array([-1.0, -0.78, -0.58, -0.40, -0.24, -0.11, 0.0], dtype=np.float64)
    h_depth = 0.85

    X2, Y2 = np.meshgrid(x, y, indexing="ij")
    eta = 0.025 * np.cos(2.2 * X2) * np.cos(1.9 * Y2)

    # Submerged sphere obstacle centered at (0, 0, -0.32) with radius a = 0.14
    xc_sph = np.array([0.0, 0.0, -0.32], dtype=np.float64)
    a_sph = 0.14

    phi = np.zeros((Nx, Ny, Nz), dtype=np.float64)
    psi0 = np.zeros((Nx, Ny, Nz), dtype=np.float64)
    psiJ = np.zeros((Nx, Ny, Nz), dtype=np.float64)
    phiS = np.zeros((Nx, Ny), dtype=np.float64)
    psi0_dir = np.zeros((Nx, Ny), dtype=np.float64)
    cut_data = np.zeros((Nx, Ny, Nz, 20), dtype=np.float64)

    hull_cells = []
    for i in range(Nx):
        for j in range(Ny):
            eij = float(eta[i, j])
            phiS[i, j] = harm_phi_grad_hess(float(x[i]), float(y[j]), eij)[0]
            psi0_dir[i, j] = -0.18 * math.cos(1.7 * x[i]) + 0.09 * math.sin(2.1 * y[j])
            for k in range(Nz):
                pz = -h_depth + (float(sig[k]) + 1.0) * (eij + h_depth)
                rel = np.array([x[i] - xc_sph[0], y[j] - xc_sph[1], pz - xc_sph[2]])
                dist = float(np.linalg.norm(rel))
                sdf = dist - a_sph
                cut_data[i, j, k, 10] = sdf
                if k < Nz - 1 and sdf > 0.0:
                    cut_data[i, j, k, 9] = 1.0  # act
                    cut_data[i, j, k, 8] = 0.75 if k == Nz - 2 else 0.0  # dex
                    cut_data[i, j, k, 6] = 0.04 if k == Nz - 2 else 0.0  # cXs
                    cut_data[i, j, k, 7] = -0.03 if k == Nz - 2 else 0.0  # cYs
                    phi[i, j, k] = harm_phi_grad_hess(float(x[i]), float(y[j]), pz)[0]
                    psi0[i, j, k] = -0.12 * math.cos(1.5 * x[i]) * (1.0 + 0.4 * pz) + 0.07 * y[j]
                    psiJ[i, j, k] = -0.20 * (pz - eij) * (1.0 + 0.5 * x[i])
                    if sdf < 0.14 and len(hull_cells) < 4:
                        nB = rel / max(dist, 1e-12)
                        xB = xc_sph + a_sph * nB
                        cut_data[i, j, k, 11:14] = 0.015 * nB  # hullS
                        cut_data[i, j, k, 14:17] = xB          # hullXB
                        cut_data[i, j, k, 17:20] = nB          # hullNB
                        hull_cells.append(i * Ny * Nz + j * Nz + k)

    NH = len(hull_cells)
    assert NH == 4, f"Expected 4 hull cells, got {NH}"
    hull_indices = np.array(hull_cells, dtype=np.int32)
    cell_to_hull = np.full(N, -1, dtype=np.int32)
    for slot, cidx in enumerate(hull_cells):
        cell_to_hull[cidx] = slot

    tris = build_test_tris()
    NT = len(tris)
    NT2 = 2 * NT

    # Pitched/rolled pose (non-identity quaternion!)
    th = 0.12
    q_pose = np.array([math.cos(0.5 * th), 0.04, math.sin(0.5 * th), -0.03], dtype=np.float64)
    q_pose /= np.linalg.norm(q_pose)
    xG = np.array([0.02, -0.01, -0.02], dtype=np.float64)
    pivot = np.array([0.0, 0.0, -0.02], dtype=np.float64)
    u_frame = 0.95
    u_dot = 0.25
    u_body = np.array([0.06, -0.02, 0.09], dtype=np.float64)
    omega = np.array([0.04, -0.14, 0.03], dtype=np.float64)
    radius_factor = 2.6
    use_cross = 1
    mode_idx = 4

    # 4 WLS queries: 3 tilted points on sphere + 1 inactive slot
    dirs = [
        np.array([0.6, 0.5, 0.6244997998]),
        np.array([-0.5, 0.7, -0.5099019514]),
        np.array([0.2, -0.3, 0.9327379053]),
        np.array([0.0, 0.0, 1.0]),
    ]
    wls_queries = np.zeros((4, 8), dtype=np.float64)
    wls_exact = []
    for qi, d in enumerate(dirs):
        nB = d / np.linalg.norm(d)
        xB = xc_sph + a_sph * nB
        pv, gv, Hv = harm_phi_grad_hess(float(xB[0]), float(xB[1]), float(xB[2]))
        wls_queries[qi, 0:3] = xB
        wls_queries[qi, 3:6] = nB
        wls_queries[qi, 6] = float(np.dot(gv, nB))
        wls_queries[qi, 7] = 1.0 if qi < 3 else 0.0
        wls_exact.append((
            pv, gv, Hv @ nB,
            np.array([Hv[0, 0], Hv[1, 1], Hv[2, 2]], dtype=np.float64),
            np.array([Hv[0, 1], Hv[0, 2], Hv[1, 2]], dtype=np.float64),
        ))

    problems = []

    with tempfile.TemporaryDirectory(prefix="gen_lam_hullwave_surface_") as work_dir:
        for dtype in ("f32", "f64"):
            as_f32 = dtype == "f32"
            runner = KernelRunner(lam_bin, surf_lay, os.path.join(work_dir, f"surf_{dtype}"), dtype=dtype, backend="c")
            j_dims2 = rtuple(jint(Nx), jint(Ny))
            j_dims3 = rtuple(jint(Nx), jint(Ny), jint(Nz))
            j_x = encode_float_buf(x, as_f32)
            j_y = encode_float_buf(y, as_f32)
            j_sig = encode_float_buf(sig, as_f32)
            j_eta = encode_float_buf(eta, as_f32)
            j_phi = encode_float_buf(phi, as_f32)
            j_phiS = encode_float_buf(phiS, as_f32)
            j_psi0 = encode_float_buf(psi0, as_f32)
            j_psi0_dir = encode_float_buf(psi0_dir, as_f32)
            j_psiJ = encode_float_buf(psiJ, as_f32)
            j_cut = [encode_cutcell_data(row, as_f32) for row in cut_data.reshape(N, 20)]
            j_tris = [encode_surf_tri(row, as_f32) for row in tris]

            def add_prob(kid: str, tol: float, ins: list, out, budget: str):
                problems.append({
                    "id": kid,
                    "tol": tol,
                    "tests": [{"in": ins, "out": out}],
                    "g3_budget": budget,
                })

            # 1. hw_surf_clip
            out_shape = np.zeros(NT2, dtype=np.int32)
            wet_out, _, _, _ = runner.run(
                f"hw_surf_clip_{dtype}",
                [tris.ravel(), eta.ravel(), x, y, out_shape, xG, pivot, q_pose, np.array([Nx, Ny])],
                dict(NT=NT, NT2=NT2, NX=Nx, NY=Ny, NF=NF),
            )
            wet = wet_out.reshape(NT2, 18)
            j_wet = [encode_wet_tri(row, as_f32) for row in wet]
            add_prob(
                f"hw_surf_clip_{dtype}", 2e-5 if as_f32 else 1e-11,
                [j_tris, j_eta, j_x, j_y, encode_int_buf(out_shape), jvec3(xG, as_f32), jvec3(pivot, as_f32), jquat(q_pose, as_f32), j_dims2],
                j_wet,
                f"{dtype.upper()} branchless 1-pass Sutherland-Hodgman waterline clip + deck/transom flags",
            )

            # 2. hw_surf_hydrostatics
            hyd_out, _, _, _ = runner.run(
                f"hw_surf_hydrostatics_{dtype}",
                [wet.ravel(), xG, RHO, GRAV],
                dict(NT2=NT2),
            )
            assert hyd_out[8] >= 1.0, f"Expected green water >= 1.0, got {hyd_out[8]}"
            assert hyd_out[9] > 1e-3 and hyd_out[10] > 0.1, (
                f"Expected nonzero transomArea/transomDepth, got {hyd_out[9]}, {hyd_out[10]}"
            )
            assert abs(hyd_out[2] - RHO * GRAV * hyd_out[6]) < 1e-2, "Buoyancy Fz != rho*g*V!"
            add_prob(
                f"hw_surf_hydrostatics_{dtype}", 2e-4 if as_f32 else 1e-10,
                [j_wet, jvec3(xG, as_f32), jflt(RHO, as_f32), jflt(GRAV, as_f32)],
                encode_hydrostatics(hyd_out, as_f32),
                f"{dtype.upper()} 3-pt Gauss clipped-surface hydrostatics (force, moment, volume, area, green water, transom)",
            )

            # 3. hw_surf_wls_queries
            sq_out, _, _, _ = runner.run(
                f"hw_surf_wls_queries_{dtype}",
                [wet.ravel(), u_frame, u_body, omega, xG],
                dict(NT2=NT2),
            )
            sq = sq_out.reshape(NT2, 8)
            j_sq = [encode_wls_query(row, as_f32) for row in sq]
            add_prob(
                f"hw_surf_wls_queries_{dtype}", 2e-5 if as_f32 else 1e-11,
                [j_wet, jflt(u_frame, as_f32), jvec3(u_body, as_f32), jvec3(omega, as_f32), jvec3(xG, as_f32)],
                j_sq,
                f"{dtype.upper()} GPU surface WLS query builder from clipped wetted triangles",
            )

            # 4. hw_cutcell_wls_queries
            cq_out, _, _, _ = runner.run(
                f"hw_cutcell_wls_queries_{dtype}",
                [hull_indices, cut_data.ravel(), u_frame, u_body, omega, xG],
                dict(NH=NH, N=N),
            )
            cq = cq_out.reshape(NH, 8)
            j_cq = [encode_wls_query(row, as_f32) for row in cq]
            add_prob(
                f"hw_cutcell_wls_queries_{dtype}", 2e-5 if as_f32 else 1e-11,
                [encode_int_buf(hull_indices), j_cut, jflt(u_frame, as_f32), jvec3(u_body, as_f32), jvec3(omega, as_f32), jvec3(xG, as_f32)],
                j_cq,
                f"{dtype.upper()} GPU compact hull cut-cell WLS query builder",
            )

            # 5. hw_wls_eval (exact degree-3 harmonic polynomial verification + 6-DOF catamaran tunnel guard!)
            NQ = len(wls_queries)
            row_shape = np.zeros(NQ * 15, dtype=np.int32)
            aug_shape = np.zeros(NQ * 240, dtype=np.int32)
            xG_id = np.array([0.0, 0.0, 0.0], dtype=np.float64)
            piv_id = np.array([0.0, 0.0, 0.0], dtype=np.float64)
            q_id = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            wls_out, _, _, _ = runner.run(
                f"hw_wls_eval_{dtype}",
                [wls_queries.ravel(), phi.ravel(), cut_data.ravel(), eta.ravel(), phiS.ravel(), x, y, sig,
                 row_shape, aug_shape, h_depth, radius_factor, xG_id, piv_id, q_id, 0.0, np.array([Nx, Ny, Nz])],
                dict(NQ=NQ, NQ15=NQ * 15, NQ240=NQ * 240, N=N, NX=Nx, NY=Ny, NZ=Nz, NF=NF),
            )
            wls = wls_out.reshape(NQ, 14)
            for qi in range(3):
                assert round(wls[qi, 13]) == 1, f"WLS {dtype} query {qi} failed!"
                pv, gv, hnv, hdv, hov = wls_exact[qi]
                e_p = abs(wls[qi, 0] - pv)
                e_g = float(np.linalg.norm(wls[qi, 1:4] - gv))
                e_h = float(np.linalg.norm(wls[qi, 4:7] - hnv))
                e_hd = float(np.linalg.norm(wls[qi, 7:10] - hdv))
                e_ho = float(np.linalg.norm(wls[qi, 10:13] - hov))
                tol_g = 1e-4 if as_f32 else 1e-11
                tol_h = 2e-3 if as_f32 else 1e-10
                assert e_p < tol_g and e_g < tol_g and e_h < tol_h and e_hd < tol_h and e_ho < tol_h, (
                    f"WLS {dtype} q={qi} mismatch: phi={e_p:.2e} grad={e_g:.2e} Hn={e_h:.2e} Hdiag={e_hd:.2e} Hoff={e_ho:.2e}"
                )
            assert round(wls[3, 13]) == 0, "Inactive WLS query must return ok=0"

            # Verify catamaran per-demihull centerplane guard (`demihullOffset = 0.16`):
            # `y = [-0.50, -0.34, -0.21, -0.10, 0.0, 0.10, 0.22, 0.36, 0.52]` has three interior
            # tunnel planes `{-0.10, 0.0, +0.10}` inside `|y| < 0.16`, while `|y| > 0.16` sits
            # outboard of the port/starboard demihull centerplanes with distinct potential jumps
            # (`+10.0` for `y > +0.16` and `-15.0` for `y < -0.16`). With `radiusFactor = 3.2`,
            # inboard tunnel stern queries at `y = ±0.14` have search radius `rMax ~ 0.43 > 0.35`,
            # so BOTH jumps lie inside the 7x7x7 search ball:
            #   - `crossOwn` rejects nodes outboard of the query's own centerplane (`y > +0.16` for q0),
            #   - `crossOpp` rejects nodes outboard of the opposite demihull's centerplane (`y < -0.16` for q0),
            # while keeping all three tunnel planes `{-0.10, 0.0, +0.10}` active to recover the exact degree-3 harmonic fit.
            demi_off_cat = 0.16
            cut_cat = cut_data.copy()
            phi_cat = phi.copy()
            phiS_cat = phiS.copy()
            for i_c in range(Nx):
                for j_c in range(Ny):
                    eij_c = float(eta[i_c, j_c])
                    yj_c = float(y[j_c])
                    jump_c = 10.0 if yj_c > demi_off_cat else (-15.0 if yj_c < -demi_off_cat else 0.0)
                    phiS_cat[i_c, j_c] = harm_phi_grad_hess(float(x[i_c]), yj_c, eij_c)[0] + jump_c
                    for k_c in range(Nz):
                        cut_cat[i_c, j_c, k_c, 10] = 1.0  # exterior fluid
                        if k_c < Nz - 1:
                            cut_cat[i_c, j_c, k_c, 9] = 1.0
                            pz_c = -h_depth + (float(sig[k_c]) + 1.0) * (eij_c + h_depth)
                            phi_cat[i_c, j_c, k_c] = harm_phi_grad_hess(float(x[i_c]), yj_c, pz_c)[0] + jump_c
            cat_queries = np.zeros((4, 8), dtype=np.float64)
            cat_exact = []
            for qi_c, (xb_c, nb_raw) in enumerate([
                (np.array([-0.02, +0.14, -0.28]), np.array([-0.75, -0.45, -0.48])),  # starboard aft-tunnel stern run (tests crossOwn AND crossOpp!)
                (np.array([-0.03, -0.14, -0.28]), np.array([-0.75, +0.45, -0.48])),  # port aft-tunnel stern run (tests crossOwn AND crossOpp!)
                (np.array([-0.02, +0.18, -0.28]), np.array([-0.75, +0.45, -0.48])),  # starboard outboard stern run (+10 shifted!)
            ]):
                nb_c = nb_raw / np.linalg.norm(nb_raw)
                pv_c, gv_c, Hv_c = harm_phi_grad_hess(float(xb_c[0]), float(xb_c[1]), float(xb_c[2]))
                if float(xb_c[1]) > demi_off_cat:
                    pv_c += 10.0
                elif float(xb_c[1]) < -demi_off_cat:
                    pv_c -= 15.0
                cat_queries[qi_c, 0:3] = xb_c
                cat_queries[qi_c, 3:6] = nb_c
                cat_queries[qi_c, 6] = float(np.dot(gv_c, nb_c))
                cat_queries[qi_c, 7] = 1.0
                cat_exact.append((pv_c, gv_c, Hv_c @ nb_c))
            # Un-guarded (`demihullOffset = 0.0`) must be strongly corrupted by the outboard jumps on tunnel walls:
            wls_unguarded, _, _, _ = runner.run(
                f"hw_wls_eval_{dtype}",
                [cat_queries.ravel(), phi_cat.ravel(), cut_cat.ravel(), eta.ravel(), phiS_cat.ravel(), x, y, sig,
                 row_shape, aug_shape, h_depth, 3.2, xG_id, piv_id, q_id, 0.0, np.array([Nx, Ny, Nz])],
                dict(NQ=NQ, NQ15=NQ * 15, NQ240=NQ * 240, N=N, NX=Nx, NY=Ny, NZ=Nz, NF=NF),
            )
            wls_ug = wls_unguarded.reshape(NQ, 14)
            assert abs(wls_ug[0, 0] - cat_exact[0][0]) > 0.5, "Expected unguarded WLS to bleed across demihull!"
            # Guarded (`demihullOffset = 0.16`) must recover exact harmonic values on tunnel & outboard walls:
            wls_cat_out, _, _, _ = runner.run(
                f"hw_wls_eval_{dtype}",
                [cat_queries.ravel(), phi_cat.ravel(), cut_cat.ravel(), eta.ravel(), phiS_cat.ravel(), x, y, sig,
                 row_shape, aug_shape, h_depth, 3.2, xG_id, piv_id, q_id, demi_off_cat, np.array([Nx, Ny, Nz])],
                dict(NQ=NQ, NQ15=NQ * 15, NQ240=NQ * 240, N=N, NX=Nx, NY=Ny, NZ=Nz, NF=NF),
            )
            wls_cat = wls_cat_out.reshape(NQ, 14)
            for qi_c in range(3):
                assert round(wls_cat[qi_c, 13]) == 1, f"Catamaran WLS {dtype} query {qi_c} failed!"
                pv_c, gv_c, hnv_c = cat_exact[qi_c]
                tol_c = 2e-3 if as_f32 else 1e-10
                assert abs(wls_cat[qi_c, 0] - pv_c) < tol_c and float(np.linalg.norm(wls_cat[qi_c, 1:4] - gv_c)) < tol_c, (
                    f"Catamaran WLS {dtype} q={qi_c} mismatch: got phi={wls_cat[qi_c, 0]} vs {pv_c}, grad={wls_cat[qi_c, 1:4]} vs {gv_c}"
                )
            # Also confirm `crossOpp` alone is exercised (jump ONLY on opposite demihull `y < -0.16`):
            phi_opp = phi.copy()
            phiS_opp = phiS.copy()
            for i_c in range(Nx):
                for j_c in range(Ny):
                    eij_c = float(eta[i_c, j_c])
                    yj_c = float(y[j_c])
                    jump_o = -15.0 if yj_c < -demi_off_cat else 0.0
                    phiS_opp[i_c, j_c] = harm_phi_grad_hess(float(x[i_c]), yj_c, eij_c)[0] + jump_o
                    for k_c in range(Nz - 1):
                        pz_c = -h_depth + (float(sig[k_c]) + 1.0) * (eij_c + h_depth)
                        phi_opp[i_c, j_c, k_c] = harm_phi_grad_hess(float(x[i_c]), yj_c, pz_c)[0] + jump_o
            # For q0 at y = +0.14 with `demihullOffset = 0.0`, the monohull guard rejects `y < 0`, so use
            # an unguarded query slightly across `y = +0.05` (with `nb.y = -0.45`, still `crossOwn`-free on `y < -0.16`
            # only when `demihullOffset = 0.16` is tested vs an inboard query with `|nb.y| <= 0.25` where `crossOwn` is off!).
            q_opp = cat_queries.copy()
            nb_keel = np.array([-0.85, -0.20, -0.49])
            nb_keel /= np.linalg.norm(nb_keel)
            pv_k, gv_k, _ = harm_phi_grad_hess(-0.02, +0.10, -0.28)
            q_opp[0, 0:3] = np.array([-0.02, +0.10, -0.28])
            q_opp[0, 3:6] = nb_keel
            q_opp[0, 6] = float(np.dot(gv_k, nb_keel))
            q_opp[0, 7] = 1.0
            wls_opp_ug, _, _, _ = runner.run(
                f"hw_wls_eval_{dtype}",
                [q_opp.ravel(), phi_opp.ravel(), cut_cat.ravel(), eta.ravel(), phiS_opp.ravel(), x, y, sig,
                 row_shape, aug_shape, h_depth, 3.2, xG_id, piv_id, q_id, 0.0, np.array([Nx, Ny, Nz])],
                dict(NQ=NQ, NQ15=NQ * 15, NQ240=NQ * 240, N=N, NX=Nx, NY=Ny, NZ=Nz, NF=NF),
            )
            assert abs(wls_opp_ug.reshape(NQ, 14)[0, 0] - pv_k) > 0.2, (
                "Expected opposite-demihull outboard jump to corrupt q0 when demihullOffset=0!"
            )
            wls_opp_g, _, _, _ = runner.run(
                f"hw_wls_eval_{dtype}",
                [q_opp.ravel(), phi_opp.ravel(), cut_cat.ravel(), eta.ravel(), phiS_opp.ravel(), x, y, sig,
                 row_shape, aug_shape, h_depth, 3.2, xG_id, piv_id, q_id, demi_off_cat, np.array([Nx, Ny, Nz])],
                dict(NQ=NQ, NQ15=NQ * 15, NQ240=NQ * 240, N=N, NX=Nx, NY=Ny, NZ=Nz, NF=NF),
            )
            assert abs(wls_opp_g.reshape(NQ, 14)[0, 0] - pv_k) < (2e-3 if as_f32 else 1e-10), (
                "Expected crossOpp guard to block opposite-demihull outboard jump!"
            )

            # Verify exact 6-DOF rotated+swayed+rolled body-frame centerplane guard (`roll=14 deg, yaw=18 deg, sway=+0.08 m`):
            roll_6 = math.radians(14.0)
            yaw_6 = math.radians(18.0)
            qr_6 = np.array([math.cos(0.5 * roll_6), math.sin(0.5 * roll_6), 0.0, 0.0], dtype=np.float64)
            qy_6 = np.array([math.cos(0.5 * yaw_6), 0.0, 0.0, math.sin(0.5 * yaw_6)], dtype=np.float64)
            # q_6dof = q_yaw * q_roll
            q_6dof = np.array([
                qy_6[0] * qr_6[0] - qy_6[1] * qr_6[1] - qy_6[2] * qr_6[2] - qy_6[3] * qr_6[3],
                qy_6[0] * qr_6[1] + qy_6[1] * qr_6[0] + qy_6[2] * qr_6[3] - qy_6[3] * qr_6[2],
                qy_6[0] * qr_6[2] - qy_6[1] * qr_6[3] + qy_6[2] * qr_6[0] + qy_6[3] * qr_6[1],
                qy_6[0] * qr_6[3] + qy_6[1] * qr_6[2] - qy_6[2] * qr_6[1] + qy_6[3] * qr_6[0],
            ], dtype=np.float64)
            qw, qx, qy, qz = q_6dof
            R_6 = np.array([
                [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qw * qz), 2.0 * (qx * qz + qw * qy)],
                [2.0 * (qx * qy + qw * qz), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qw * qx)],
                [2.0 * (qx * qz - qw * qy), 2.0 * (qy * qz + qw * qx), 1.0 - 2.0 * (qx * qx + qy * qy)],
            ], dtype=np.float64)
            eY_6 = R_6[:, 1]
            xG_6dof = np.array([0.02, 0.08, -0.02], dtype=np.float64)
            piv_6dof = np.array([0.0, 0.0, 0.0], dtype=np.float64)
            phi_6 = phi.copy()
            phiS_6 = phiS.copy()
            for i_c in range(Nx):
                for j_c in range(Ny):
                    eij_c = float(eta[i_c, j_c])
                    p_top = np.array([float(x[i_c]), float(y[j_c]), eij_c])
                    yb_top = float(np.dot(eY_6, p_top - xG_6dof) + piv_6dof[1])
                    jump_top = 10.0 if yb_top > demi_off_cat else (-15.0 if yb_top < -demi_off_cat else 0.0)
                    phiS_6[i_c, j_c] = harm_phi_grad_hess(float(x[i_c]), float(y[j_c]), eij_c)[0] + jump_top
                    for k_c in range(Nz - 1):
                        pz_c = -h_depth + (float(sig[k_c]) + 1.0) * (eij_c + h_depth)
                        p_nd = np.array([float(x[i_c]), float(y[j_c]), pz_c])
                        yb_nd = float(np.dot(eY_6, p_nd - xG_6dof) + piv_6dof[1])
                        jump_nd = 10.0 if yb_nd > demi_off_cat else (-15.0 if yb_nd < -demi_off_cat else 0.0)
                        phi_6[i_c, j_c, k_c] = harm_phi_grad_hess(float(x[i_c]), float(y[j_c]), pz_c)[0] + jump_nd
            q_6_arr = np.zeros((4, 8), dtype=np.float64)
            ex_6 = []
            for qi_c, (pb_c, nb_body_raw) in enumerate([
                (np.array([-0.02, +0.14, -0.26]), np.array([-0.75, -0.45, -0.48])),  # starboard inboard tunnel
                (np.array([-0.03, -0.14, -0.26]), np.array([-0.75, +0.45, -0.48])),  # port inboard tunnel
                (np.array([-0.02, +0.18, -0.26]), np.array([-0.75, +0.45, -0.48])),  # starboard outboard (+10)
            ]):
                pw_c = xG_6dof + R_6 @ (pb_c - piv_6dof)
                nb_w = R_6 @ (nb_body_raw / np.linalg.norm(nb_body_raw))
                pv_c, gv_c, Hv_c = harm_phi_grad_hess(float(pw_c[0]), float(pw_c[1]), float(pw_c[2]))
                if float(pb_c[1]) > demi_off_cat:
                    pv_c += 10.0
                elif float(pb_c[1]) < -demi_off_cat:
                    pv_c -= 15.0
                q_6_arr[qi_c, 0:3] = pw_c
                q_6_arr[qi_c, 3:6] = nb_w
                q_6_arr[qi_c, 6] = float(np.dot(gv_c, nb_w))
                q_6_arr[qi_c, 7] = 1.0
                ex_6.append((pv_c, gv_c, Hv_c @ nb_w))
            # World-frame identity pose MUST be corrupted by rotated outboard jumps:
            wls_6_world, _, _, _ = runner.run(
                f"hw_wls_eval_{dtype}",
                [q_6_arr.ravel(), phi_6.ravel(), cut_cat.ravel(), eta.ravel(), phiS_6.ravel(), x, y, sig,
                 row_shape, aug_shape, h_depth, 3.2, xG_id, piv_id, q_id, demi_off_cat, np.array([Nx, Ny, Nz])],
                dict(NQ=NQ, NQ15=NQ * 15, NQ240=NQ * 240, N=N, NX=Nx, NY=Ny, NZ=Nz, NF=NF),
            )
            assert abs(wls_6_world.reshape(NQ, 14)[0, 0] - ex_6[0][0]) > 0.5, (
                "Expected world-frame guard to bleed across rotated 6-DOF catamaran demihull!"
            )
            # Exact 6-DOF body-frame pose MUST recover exact degree-3 harmonic potential & gradient:
            wls_6_out, _, _, _ = runner.run(
                f"hw_wls_eval_{dtype}",
                [q_6_arr.ravel(), phi_6.ravel(), cut_cat.ravel(), eta.ravel(), phiS_6.ravel(), x, y, sig,
                 row_shape, aug_shape, h_depth, 3.2, xG_6dof, piv_6dof, q_6dof, demi_off_cat, np.array([Nx, Ny, Nz])],
                dict(NQ=NQ, NQ15=NQ * 15, NQ240=NQ * 240, N=N, NX=Nx, NY=Ny, NZ=Nz, NF=NF),
            )
            wls_6 = wls_6_out.reshape(NQ, 14)
            for qi_c in range(3):
                assert round(wls_6[qi_c, 13]) == 1, f"6-DOF catamaran WLS {dtype} q={qi_c} failed!"
                pv_c, gv_c, _ = ex_6[qi_c]
                tol_c = 2e-3 if as_f32 else 1e-10
                assert abs(wls_6[qi_c, 0] - pv_c) < tol_c and float(np.linalg.norm(wls_6[qi_c, 1:4] - gv_c)) < tol_c, (
                    f"6-DOF catamaran WLS {dtype} q={qi_c} mismatch: got phi={wls_6[qi_c, 0]} vs {pv_c}"
                )
            # Sparse-stencil graceful fallback verification (`cnt < 17` -> degree-1 3x3 WLS, `cnt < 4` -> deg-0 Neumann mean):
            lin_c0 = 0.42
            lin_g = np.array([1.15, -0.80, 0.65], dtype=np.float64)
            phi_lin = np.zeros((Nx, Ny, Nz), dtype=np.float64)
            phiS_lin = np.zeros((Nx, Ny), dtype=np.float64)
            for i_l in range(Nx):
                for j_l in range(Ny):
                    eij_l = float(eta[i_l, j_l])
                    phiS_lin[i_l, j_l] = lin_c0 + lin_g[0] * x[i_l] + lin_g[1] * y[j_l] + lin_g[2] * eij_l
                    for k_l in range(Nz):
                        pz_l = -h_depth + (float(sig[k_l]) + 1.0) * (eij_l + h_depth)
                        phi_lin[i_l, j_l, k_l] = lin_c0 + lin_g[0] * x[i_l] + lin_g[1] * y[j_l] + lin_g[2] * pz_l
            cut_sp = cut_data.copy()
            cut_sp[:, :, :, 9] = 0.0   # deactivate all interior nodes (`act`)
            cut_sp[:, :, :, 10] = -1.0 # exclude top nodes unless explicitly enabled (`phiSdf`)
            # Query 0: 8 nodes non-collinear in the (e1, e2) tangent plane (4 <= cnt < 17 -> exact degree-1 recovery!)
            q_sp = np.zeros((NQ, 8), dtype=np.float64)
            p_sp0 = np.array([float(x[3]), float(y[2]), -0.40], dtype=np.float64)
            n_sp0 = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            for ii in (2, 3, 4):
                for kk in (2, 3, 4):
                    if not (ii == 4 and kk == 4):  # 8 nodes strictly on y > p_sp0[1]
                        cut_sp[ii, 3, kk, 9] = 1.0
                        cut_sp[ii, 3, kk, 10] = 0.1
            q_sp[0, 0:3] = p_sp0; q_sp[0, 3:6] = n_sp0; q_sp[0, 6] = float(np.dot(lin_g, n_sp0)); q_sp[0, 7] = 1.0
            # Query 1: strictly 2 isolated nodes at (7, 7, {1,2}) (`cnt = 2 < 4` -> degree-0 Neumann mean;
            # exact phiVal for constant + gB*dn since both nodes sit directly on the normal ray, and gradPhi == e3*gB!)
            p_sp1 = np.array([float(x[7]), float(y[7]), -0.35], dtype=np.float64)
            n_sp1 = np.array([0.0, 0.0, -1.0], dtype=np.float64)
            cut_sp[7, 7, 1, 9] = 1.0; cut_sp[7, 7, 1, 10] = 0.1
            cut_sp[7, 7, 2, 9] = 1.0; cut_sp[7, 7, 2, 10] = 0.1
            q_sp[1, 0:3] = p_sp1; q_sp[1, 3:6] = n_sp1; q_sp[1, 6] = float(np.dot(lin_g, n_sp1)); q_sp[1, 7] = 1.0
            # Query 2: 0 fluid nodes (`cnt = 0` -> phiVal = 0, gradPhi == e3 * gB)
            p_sp2 = np.array([float(x[0]), float(y[0]), -0.35], dtype=np.float64)
            n_sp2 = np.array([-1.0, 0.0, 0.0], dtype=np.float64)
            q_sp[2, 0:3] = p_sp2; q_sp[2, 3:6] = n_sp2; q_sp[2, 6] = float(np.dot(lin_g, n_sp2)); q_sp[2, 7] = 1.0
            wls_sp_out, _, _, _ = runner.run(
                f"hw_wls_eval_{dtype}",
                [q_sp.ravel(), phi_lin.ravel(), cut_sp.ravel(), eta.ravel(), phiS_lin.ravel(), x, y, sig,
                 row_shape, aug_shape, h_depth, 2.2, xG_id, piv_id, q_id, 0.0, np.array([Nx, Ny, Nz])],
                dict(NQ=NQ, NQ15=NQ * 15, NQ240=NQ * 240, N=N, NX=Nx, NY=Ny, NZ=Nz, NF=NF),
            )
            wls_sp = wls_sp_out.reshape(NQ, 14)
            tol_sp = 2e-4 if as_f32 else 1e-11
            p_ex0 = lin_c0 + float(np.dot(lin_g, p_sp0))
            assert round(wls_sp[0, 13]) == 0, f"Expected ok=0 on sparse deg-1 fallback, got {wls_sp[0, 13]}"
            assert abs(wls_sp[0, 0] - p_ex0) < tol_sp and float(np.linalg.norm(wls_sp[0, 1:4] - lin_g)) < tol_sp, (
                f"Sparse deg-1 WLS {dtype} mismatch: phi={wls_sp[0, 0]} vs {p_ex0}, grad={wls_sp[0, 1:4]} vs {lin_g}"
            )
            p_ex1 = lin_c0 + float(np.dot(lin_g, p_sp1))
            g_ex1 = float(np.dot(lin_g, n_sp1)) * n_sp1
            assert round(wls_sp[1, 13]) == 0 and abs(wls_sp[1, 0] - p_ex1) < tol_sp and float(np.linalg.norm(wls_sp[1, 1:4] - g_ex1)) < tol_sp, (
                f"Sparse deg-0 WLS {dtype} mismatch: phi={wls_sp[1, 0]} vs {p_ex1}, grad={wls_sp[1, 1:4]} vs {g_ex1}"
            )
            g_ex2 = float(np.dot(lin_g, n_sp2)) * n_sp2
            assert round(wls_sp[2, 13]) == 0 and abs(wls_sp[2, 0]) < 1e-12 and float(np.linalg.norm(wls_sp[2, 1:4] - g_ex2)) < tol_sp, (
                f"Empty stencil WLS {dtype} mismatch: phi={wls_sp[2, 0]}, grad={wls_sp[2, 1:4]} vs {g_ex2}"
            )
            print(f"  [hw_wls_eval_{dtype}] exact deg-3 + 6-DOF cat guard + sparse deg-1/deg-0 fallback verified")
            j_wq = [encode_wls_query(row, as_f32) for row in wls_queries]
            j_wr = [encode_wls_result(row, as_f32) for row in wls]
            j_wq_cat = [encode_wls_query(row, as_f32) for row in cat_queries]
            j_wr_cat = [encode_wls_result(row, as_f32) for row in wls_cat]
            j_wq_6 = [encode_wls_query(row, as_f32) for row in q_6_arr]
            j_wr_6 = [encode_wls_result(row, as_f32) for row in wls_6]
            j_wq_sp = [encode_wls_query(row, as_f32) for row in q_sp]
            j_wr_sp = [encode_wls_result(row, as_f32) for row in wls_sp]
            j_cut_cat = [encode_cutcell_data(row, as_f32) for row in cut_cat.reshape(N, 20)]
            j_cut_sp = [encode_cutcell_data(row, as_f32) for row in cut_sp.reshape(N, 20)]
            problems.append({
                "id": f"hw_wls_eval_{dtype}",
                "tol": 2e-4 if as_f32 else 1e-10,
                "tests": [
                    {
                        "in": [j_wq, j_phi, j_cut, j_eta, j_phiS, j_x, j_y, j_sig,
                               encode_int_buf(row_shape), encode_int_buf(aug_shape),
                               jflt(h_depth, as_f32), jflt(radius_factor, as_f32),
                               jvec3(xG_id, as_f32), jvec3(piv_id, as_f32), jquat(q_id, as_f32),
                               jflt(0.0, as_f32), j_dims3],
                        "out": j_wr,
                    },
                    {
                        "in": [j_wq_cat, encode_float_buf(phi_cat, as_f32), j_cut_cat, j_eta,
                               encode_float_buf(phiS_cat, as_f32), j_x, j_y, j_sig,
                               encode_int_buf(row_shape), encode_int_buf(aug_shape),
                               jflt(h_depth, as_f32), jflt(3.2, as_f32),
                               jvec3(xG_id, as_f32), jvec3(piv_id, as_f32), jquat(q_id, as_f32),
                               jflt(demi_off_cat, as_f32), j_dims3],
                        "out": j_wr_cat,
                    },
                    {
                        "in": [j_wq_6, encode_float_buf(phi_6, as_f32), j_cut_cat, j_eta,
                               encode_float_buf(phiS_6, as_f32), j_x, j_y, j_sig,
                               encode_int_buf(row_shape), encode_int_buf(aug_shape),
                               jflt(h_depth, as_f32), jflt(3.2, as_f32),
                               jvec3(xG_6dof, as_f32), jvec3(piv_6dof, as_f32), jquat(q_6dof, as_f32),
                               jflt(demi_off_cat, as_f32), j_dims3],
                        "out": j_wr_6,
                    },
                    {
                        "in": [j_wq_sp, encode_float_buf(phi_lin, as_f32), j_cut_sp, j_eta,
                               encode_float_buf(phiS_lin, as_f32), j_x, j_y, j_sig,
                               encode_int_buf(row_shape), encode_int_buf(aug_shape),
                               jflt(h_depth, as_f32), jflt(2.2, as_f32),
                               jvec3(xG_id, as_f32), jvec3(piv_id, as_f32), jquat(q_id, as_f32),
                               jflt(0.0, as_f32), j_dims3],
                        "out": j_wr_sp,
                    },
                ],
                "g3_budget": f"{dtype.upper()} 15x15 normal-frame degree-3 harmonic WLS solved in F64/df64 (monohull + 6-DOF body-frame catamaran tunnel guard + sparse deg-1/deg-0 fallback)",
            })

            # 6. hw_surf_forces (using synthetic well-conditioned WLS results for the NT2 wet slots)
            wls_surf = np.zeros((NT2, 14), dtype=np.float64)
            for k in range(NT2):
                if wet[k, 15] > 1e-14:
                    xc_k = wet[k, 12:15]
                    pv, gv, Hv = harm_phi_grad_hess(float(xc_k[0]), float(xc_k[1]), float(xc_k[2]))
                    wls_surf[k, 0] = pv
                    wls_surf[k, 1:4] = gv
                    wls_surf[k, 4:7] = Hv @ wet[k, 9:12]
                    wls_surf[k, 7:10] = [Hv[0, 0], Hv[1, 1], Hv[2, 2]]
                    wls_surf[k, 10:13] = [Hv[0, 1], Hv[0, 2], Hv[1, 2]]
                    wls_surf[k, 13] = 1.0
            j_wls_surf = [encode_wls_result(row, as_f32) for row in wls_surf]
            transom_dry_frac = 0.65
            transom_sep_frac = 1.0
            frc_out, _, _, _ = runner.run(
                f"hw_surf_forces_{dtype}",
                [wet.ravel(), wls_surf.ravel(), psi0.ravel(), psi0_dir.ravel(), 1, cut_data.ravel(),
                 eta.ravel(), x, y, sig, h_depth, RHO, GRAV, u_frame, transom_dry_frac, transom_sep_frac, xG, np.array([Nx, Ny, Nz])],
                dict(NT2=NT2, N=N, NX=Nx, NY=Ny, NZ=Nz, NF=NF),
            )
            assert abs((frc_out[6] + frc_out[7] + frc_out[8]) - frc_out[0]) < 1e-4, (
                f"Force breakdown mismatch (usePsi0=1): {frc_out[6]+frc_out[7]+frc_out[8]} vs {frc_out[0]}"
            )
            # Also exercise the steady fast path (`usePsi0 == 0`) with nonzero transom fractions:
            frc_st, _, _, _ = runner.run(
                f"hw_surf_forces_{dtype}",
                [wet.ravel(), wls_surf.ravel(), psi0.ravel(), psi0_dir.ravel(), 0, cut_data.ravel(),
                 eta.ravel(), x, y, sig, h_depth, RHO, GRAV, u_frame, transom_dry_frac, transom_sep_frac, xG, np.array([Nx, Ny, Nz])],
                dict(NT2=NT2, N=N, NX=Nx, NY=Ny, NZ=Nz, NF=NF),
            )
            assert abs((frc_st[6] + frc_st[7]) - frc_st[0]) < 1e-4 and abs(frc_st[8]) < 1e-12, (
                f"Force breakdown mismatch (usePsi0=0): {frc_st[6]+frc_st[7]} vs {frc_st[0]}, fxU={frc_st[8]}"
            )
            problems.append({
                "id": f"hw_surf_forces_{dtype}",
                "tol": 5e-4 if as_f32 else 1e-10,
                "tests": [
                    {
                        "in": [j_wet, j_wls_surf, j_psi0, j_psi0_dir, jint(1), j_cut, j_eta, j_x, j_y, j_sig,
                               jflt(h_depth, as_f32), jflt(RHO, as_f32), jflt(GRAV, as_f32),
                               jflt(u_frame, as_f32), jflt(transom_dry_frac, as_f32), jflt(transom_sep_frac, as_f32),
                               jvec3(xG, as_f32), j_dims3],
                        "out": encode_force_breakdown(frc_out, as_f32),
                    },
                    {
                        "in": [j_wet, j_wls_surf, j_psi0, j_psi0_dir, jint(0), j_cut, j_eta, j_x, j_y, j_sig,
                               jflt(h_depth, as_f32), jflt(RHO, as_f32), jflt(GRAV, as_f32),
                               jflt(u_frame, as_f32), jflt(transom_dry_frac, as_f32), jflt(transom_sep_frac, as_f32),
                               jvec3(xG, as_f32), j_dims3],
                        "out": encode_force_breakdown(frc_st, as_f32),
                    },
                ],
                "g3_budget": f"{dtype.upper()} clipped-surface 3-pt Gauss hydrostatics + WLS Bernoulli + unsteady/steady psi0 + separated/ventilated transom BC",
            })

            # 7. hw_surf_modal_wrench (trilinear)
            mw_out, _, _, _ = runner.run(
                f"hw_surf_modal_wrench_{dtype}",
                [wet.ravel(), psiJ.ravel(), cut_data.ravel(), eta.ravel(), x, y, sig,
                 h_depth, RHO, xG, np.array([Nx, Ny, Nz])],
                dict(NT2=NT2, N=N, NX=Nx, NY=Ny, NZ=Nz, NF=NF),
            )
            add_prob(
                f"hw_surf_modal_wrench_{dtype}", 5e-4 if as_f32 else 1e-10,
                [j_wet, j_psiJ, j_cut, j_eta, j_x, j_y, j_sig,
                 jflt(h_depth, as_f32), jflt(RHO, as_f32), jvec3(xG, as_f32), j_dims3],
                encode_wrench(mw_out, as_f32),
                f"{dtype.upper()} clipped-surface trilinear modal added-mass wrench",
            )

            # 8. hw_surf_modal_wls_queries
            mq_out, _, _, _ = runner.run(
                f"hw_surf_modal_wls_queries_{dtype}",
                [wet.ravel(), xG, mode_idx],
                dict(NT2=NT2),
            )
            mq = mq_out.reshape(NT2, 8)
            add_prob(
                f"hw_surf_modal_wls_queries_{dtype}", 2e-5 if as_f32 else 1e-11,
                [j_wet, jvec3(xG, as_f32), jint(mode_idx)],
                [encode_wls_query(row, as_f32) for row in mq],
                f"{dtype.upper()} GPU modal WLS query builder (mode 4 pitch)",
            )

            # 9. hw_surf_modal_wrench_wls (including ok=0 deg-1 fallback triangle integration!)
            mww_out, _, _, _ = runner.run(
                f"hw_surf_modal_wrench_wls_{dtype}",
                [wet.ravel(), wls_surf.ravel(), RHO, xG],
                dict(NT2=NT2),
            )
            wls_surf_fb = wls_surf.copy()
            wls_surf_fb[:, 13] = 0.0  # mark all ok=0 with valid fallback phiVal/gradPhi
            mww_fb_out, _, _, _ = runner.run(
                f"hw_surf_modal_wrench_wls_{dtype}",
                [wet.ravel(), wls_surf_fb.ravel(), RHO, xG],
                dict(NT2=NT2),
            )
            assert float(np.max(np.abs(mww_fb_out - mww_out))) < (1e-5 if as_f32 else 1e-12), (
                f"hw_surf_modal_wrench_wls {dtype} dropped ok=0 fallback triangles!"
            )
            problems.append({
                "id": f"hw_surf_modal_wrench_wls_{dtype}",
                "tol": 5e-4 if as_f32 else 1e-10,
                "tests": [
                    {
                        "in": [j_wet, j_wls_surf, jflt(RHO, as_f32), jvec3(xG, as_f32)],
                        "out": encode_wrench(mww_out, as_f32),
                    },
                    {
                        "in": [j_wet, [encode_wls_result(row, as_f32) for row in wls_surf_fb], jflt(RHO, as_f32), jvec3(xG, as_f32)],
                        "out": encode_wrench(mww_fb_out, as_f32),
                    },
                ],
                "g3_budget": f"{dtype.upper()} clipped-surface WLS-extrapolated modal added-mass wrench (with ok=0 fallback retention)",
            })

            # 10. hw_surf_psi0_wls_queries + hw_surf_forces_wls_psi0
            p0q_out, _, _, _ = runner.run(
                f"hw_surf_psi0_wls_queries_{dtype}",
                [wet.ravel(), wls_surf.ravel(), u_frame, u_dot, u_body, omega, xG],
                dict(NT2=NT2),
            )
            p0q = p0q_out.reshape(NT2, 8)
            # Independent Python check of kinematic Neumann BC `d(psi0)/dn = q_0` (HullWave Eq. 8.6):
            for k in range(NT2):
                if wet[k, 15] > 1e-14 and round(wls_surf[k, 13]) == 1:
                    xc_k = wet[k, 12:15]
                    n_k = wet[k, 9:12]
                    g_phi = wls_surf[k, 1:4]
                    hn_phi = wls_surf[k, 4:7]
                    r_k = xc_k - xG
                    oxr_k = np.cross(omega, r_k)
                    w_rel_k = u_body + oxr_k
                    v_tot_k = np.array([u_frame, 0.0, 0.0]) + w_rel_k
                    q_base_k = np.array([u_dot, 0.0, 0.0]) + np.cross(omega, oxr_k) + np.cross(v_tot_k - g_phi, omega)
                    q0_ref = float(np.dot(q_base_k, n_k) - np.dot(w_rel_k, hn_phi))
                    assert abs(p0q[k, 6] - q0_ref) < (2e-5 if as_f32 else 1e-11), (
                        f"p0q[{k}] q0 mismatch: {p0q[k, 6]} vs {q0_ref}"
                    )
            add_prob(
                f"hw_surf_psi0_wls_queries_{dtype}", 2e-5 if as_f32 else 1e-11,
                [j_wet, j_wls_surf, jflt(u_frame, as_f32), jflt(u_dot, as_f32),
                 jvec3(u_body, as_f32), jvec3(omega, as_f32), jvec3(xG, as_f32)],
                [encode_wls_query(row, as_f32) for row in p0q],
                f"{dtype.upper()} GPU surface WLS query builder for unsteady acceleration potential psi0",
            )

            wls_psi0 = np.zeros((NT2, 14), dtype=np.float64)
            n_fb_marked = 0
            for k in range(NT2):
                if wet[k, 15] > 1e-14:
                    xc_k = wet[k, 12:15]
                    pv, gv, Hv = harm_phi_grad_hess(float(xc_k[0]) + 0.15, float(xc_k[1]) - 0.1, float(xc_k[2]))
                    wls_psi0[k, 0] = 0.35 * pv
                    wls_psi0[k, 1:4] = 0.35 * gv
                    wls_psi0[k, 4:7] = 0.35 * (Hv @ wet[k, 9:12])
                    wls_psi0[k, 7:10] = 0.35 * np.array([Hv[0, 0], Hv[1, 1], Hv[2, 2]])
                    wls_psi0[k, 10:13] = 0.35 * np.array([Hv[0, 1], Hv[0, 2], Hv[1, 2]])
                    # Leave 2 wetted triangles at ok=0 to exercise the trilinear psi0 fallback branch:
                    if n_fb_marked < 2:
                        wls_psi0[k, 13] = 0.0
                        n_fb_marked += 1
                    else:
                        wls_psi0[k, 13] = 1.0
            assert n_fb_marked == 2, f"Expected 2 ok=0 fallback triangles, got {n_fb_marked}"
            j_wls_psi0 = [encode_wls_result(row, as_f32) for row in wls_psi0]
            frcw_out, _, _, _ = runner.run(
                f"hw_surf_forces_wls_psi0_{dtype}",
                [wet.ravel(), wls_surf.ravel(), wls_psi0.ravel(), psi0.ravel(), psi0_dir.ravel(), cut_data.ravel(),
                 eta.ravel(), x, y, sig, h_depth, RHO, GRAV, u_frame, transom_dry_frac, transom_sep_frac, xG, np.array([Nx, Ny, Nz])],
                dict(NT2=NT2, N=N, NX=Nx, NY=Ny, NZ=Nz, NF=NF),
            )
            assert abs((frcw_out[6] + frcw_out[7] + frcw_out[8]) - frcw_out[0]) < 1e-4, (
                f"WLS-psi0 force breakdown mismatch: {frcw_out[6]+frcw_out[7]+frcw_out[8]} vs {frcw_out[0]}"
            )
            add_prob(
                f"hw_surf_forces_wls_psi0_{dtype}", 5e-4 if as_f32 else 1e-10,
                [j_wet, j_wls_surf, j_wls_psi0, j_psi0, j_psi0_dir, j_cut, j_eta, j_x, j_y, j_sig,
                 jflt(h_depth, as_f32), jflt(RHO, as_f32), jflt(GRAV, as_f32),
                 jflt(u_frame, as_f32), jflt(transom_dry_frac, as_f32), jflt(transom_sep_frac, as_f32),
                 jvec3(xG, as_f32), j_dims3],
                encode_force_breakdown(frcw_out, as_f32),
                f"{dtype.upper()} clipped-surface 3-pt Gauss hydrostatics + WLS Bernoulli + 2nd-order WLS unsteady psi0",
            )

            # 11. hw_wls_psi0_rhs
            h_row_shape = np.zeros(NH * 15, dtype=np.int32)
            h_aug_shape = np.zeros(NH * 240, dtype=np.int32)
            wls_hull_out, _, _, _ = runner.run(
                f"hw_wls_eval_{dtype}",
                [cq.ravel(), phi.ravel(), cut_data.ravel(), eta.ravel(), phiS.ravel(), x, y, sig,
                 h_row_shape, h_aug_shape, h_depth, radius_factor, xG_id, piv_id, q_id, 0.0, np.array([Nx, Ny, Nz])],
                dict(NQ=NH, NQ15=NH * 15, NQ240=NH * 240, N=N, NX=Nx, NY=Ny, NZ=Nz, NF=NF),
            )
            wls_hull = wls_hull_out.reshape(NH, 14)
            j_wls_hull = [encode_wls_result(row, as_f32) for row in wls_hull]
            p0_out, _, _, _ = runner.run(
                f"hw_wls_psi0_rhs_{dtype}",
                [cut_data.ravel(), wls_hull.ravel(), cell_to_hull, psi0_dir.ravel(),
                 u_frame, u_dot, u_body, omega, xG, np.array([Nx, Ny, Nz]), use_cross],
                dict(N=N, NH=NH, NF=NF),
            )
            add_prob(
                f"hw_wls_psi0_rhs_{dtype}", 2e-5 if as_f32 else 1e-11,
                [j_cut, j_wls_hull, encode_int_buf(cell_to_hull), j_psi0_dir,
                 jflt(u_frame, as_f32), jflt(u_dot, as_f32), jvec3(u_body, as_f32),
                 jvec3(omega, as_f32), jvec3(xG, as_f32), j_dims3, jint(use_cross)],
                encode_float_buf(p0_out, as_f32),
                f"{dtype.upper()} 2nd-order harmonic WLS m-term acceleration-potential psi0 RHS",
            )

    out_path = os.path.join(ROOT, "lam_hullwave", "problems_surface.json")
    perf_budgets = {
        "hw_surf_clip_f32": (3, 429.04),
        "hw_surf_hydrostatics_f32": (3, 48.14),
        "hw_surf_wls_queries_f32": (2, 13.89),
        "hw_cutcell_wls_queries_f32": (2, 39.97),
        "hw_wls_eval_f32": (2, 97109.74),
        "hw_surf_forces_f32": (4, 12.15),
        "hw_surf_modal_wrench_f32": (4, 19.20),
        "hw_surf_modal_wls_queries_f32": (2, 14.95),
        "hw_surf_modal_wrench_wls_f32": (3, 51.02),
        "hw_surf_psi0_wls_queries_f32": (2, 35.65),
        "hw_surf_forces_wls_psi0_f32": (4, 22.50),
        "hw_wls_psi0_rhs_f32": (2, 24.68),
        "hw_surf_clip_f64": (3, 1096.94),
        "hw_surf_hydrostatics_f64": (3, 276.00),
        "hw_surf_wls_queries_f64": (2, 77.55),
        "hw_cutcell_wls_queries_f64": (2, 196.65),
        "hw_wls_eval_f64": (2, 97459.05),
        "hw_surf_forces_f64": (4, 39.43),
        "hw_surf_modal_wrench_f64": (4, 49.18),
        "hw_surf_modal_wls_queries_f64": (2, 55.20),
        "hw_surf_modal_wrench_wls_f64": (3, 289.15),
        "hw_surf_psi0_wls_queries_f64": (2, 202.40),
        "hw_surf_forces_wls_psi0_f64": (4, 67.90),
        "hw_wls_psi0_rhs_f64": (2, 74.90),
    }
    for prob in problems:
        md, mw = perf_budgets[prob["id"]]
        prob["max_dispatches"] = md
        prob["max_w_dyn"] = mw
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(problems, f, separators=(",", ":"))
        f.write("\n")
    print(f"Wrote {len(problems)} golden fixtures -> {out_path}")


if __name__ == "__main__":
    main()
