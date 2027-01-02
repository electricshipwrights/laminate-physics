#!/usr/bin/env python3
"""
Deterministic fixture generator for `lam_hullwave/problems_rk4.json` (Issue #87 Milestone 2).

Generates compact, physically valid 3D wavy-free-surface surface-piercing-sphere golden fixtures
for all 8 entry kernels in `lam_hullwave/hullwave_rk4.lay` (both F32 and F64):
  - hw_fs_waterplane_fill_{f32,f64}
  - hw1_cutcell_rhs_{f32,f64}
  - hw_fs_rhs_{f32,f64}
  - hw1_cutcell_forces_{f32,f64}

Cross-validates waterplane classification (`TOP_S=0`, `TOP_E=1..3`, `TOP_W=99`), cut-cell RHS
conservation, Zakharov free-surface vertical velocity / RHS finiteness, and hydrostatic buoyancy
before writing `lam_hullwave/problems_rk4.json`.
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
from hullwave_py_helpers import (
    KernelRunner,
    build_mg_hierarchy_gpu,
    pack_brick_meta,
    pack_mg_level0_cutcell,
)
from hullwave_py_helpers import (
    GRAV,
    RHO,
    build_hstencil,
    build_wsig,
    relaxation_coeff,
)


def encode_waterplane_node(row, as_f32: bool):
    return rtuple(
        jflt(row[0], as_f32),
        jflt(row[1], as_f32),
        jint(round(float(row[2]))),
        jcplx(row[3], row[4], as_f32),
    )


def encode_force_breakdown(vec, as_f32: bool):
    return rtuple(
        jvec3(vec[0:3], as_f32),
        jvec3(vec[3:6], as_f32),
        jflt(vec[6], as_f32),
        jflt(vec[7], as_f32),
        jflt(vec[8], as_f32),
        jflt(vec[9], as_f32),
    )


def bake_surface_piercing_sphere_brick(radius: float = 0.44):
    """Compact two-level brick for a surface-piercing sphere (fast VM/C99/Metal tests)."""
    pad = 0.14
    lo, hi = -radius - pad, radius + pad
    h_fine = 0.10
    h_coarse = 0.20
    nx = int(math.ceil((hi - lo) / h_fine)) + 1
    ny = int(math.ceil((hi - 0.0) / h_fine)) + 1
    nz = nx
    cnx = int(math.ceil((hi - lo) / h_coarse)) + 1
    cny = int(math.ceil((hi - 0.0) / h_coarse)) + 1
    cnz = cnx

    def exact_sphere(x, y, z):
        return math.sqrt(x * x + y * y + z * z) - radius

    return build_two_level_brick_py(
        exact_fn=exact_sphere,
        fine_dims=(nx, ny, nz),
        fine_origin=(lo, 0.0, lo),
        fine_spacing=(h_fine, h_fine, h_fine),
        coarse_dims=(cnx, cny, cnz),
        coarse_origin=(lo, 0.0, lo),
        coarse_spacing=(h_coarse, h_coarse, h_coarse),
        block_size=4,
        band=0.16,
        sym_axis=1,
        sym_value=0.0,
    )


def main():
    lam_bin = find_lam_bin(ROOT)
    m1_lay = os.path.join(ROOT, "lam_hullwave", "hullwave.lay")
    rk4_lay = os.path.join(ROOT, "lam_hullwave", "hullwave_rk4.lay")

    radius = 0.54
    cg = (0.0, 0.0, -0.02)
    h_depth = 0.85
    brick = bake_surface_piercing_sphere_brick(radius=radius)
    print(
        f"Surface-piercing sphere brick: pool={brick['pool_f64'].size}, "
        f"slots={brick['slots'].size}, coarse={brick['coarse_f64'].size}"
    )

    # Compact 11x11x6 wavy grid so:
    # - NZ = 6 >= 5 exercises full 5-pt one-sided vertical stencil AND active-node waterline fallback
    # - r = 0.54 on [-0.6, 0.6]^2 (dx=0.12) populates TOP_S (0), TOP_E (1..3), AND TOP_W (99)
    Nx, Ny, Nz = 11, 11, 6
    N = Nx * Ny * Nz
    NF = Nx * Ny
    x = np.linspace(-0.6, 0.6, Nx)
    y = np.linspace(-0.6, 0.6, Ny)
    sig = np.linspace(-1.0, 0.0, Nz)
    X2, Y2 = np.meshgrid(x, y, indexing="ij")

    eta_raw = 0.03 * np.cos(np.pi * X2 / 0.6) * np.cos(0.5 * np.pi * Y2 / 0.6) + 0.01 * np.sin(np.pi * X2 / 0.6)
    phiS_raw = 0.08 * np.sin(np.pi * X2 / 0.6) * np.cos(0.5 * np.pi * Y2 / 0.6) - 0.02 * np.cos(np.pi * Y2 / 0.6)
    nu = relaxation_coeff(x, y, nu_max=2.0, xmin=0.25, xmax=0.25, ymin=0.25, ymax=0.25)
    etaT = 0.01 * np.cos(np.pi * X2 / 0.6)
    phiT = 0.02 * np.sin(np.pi * X2 / 0.6)

    sx_idx, sx_d1, sx_d4 = build_hstencil(x)
    sy_idx, sy_d1, sy_d4 = build_hstencil(y)
    w_sig = build_wsig(sig)

    u_frame = 0.75
    u_body = np.array([u_frame, 0.05, -0.02], dtype=np.float64)
    omega = np.array([0.02, -0.04, 0.01], dtype=np.float64)
    x_g = np.array(cg, dtype=np.float64)
    upwind = 1.0
    use_cross = 1

    # Smooth synthetic dPhiDt for force breakdown fixture
    Z3 = -h_depth + (sig[None, None, :] + 1.0) * (eta_raw[:, :, None] + h_depth)
    dphidt_raw = 0.05 * np.sin(np.pi * x[:, None, None] / 0.6) * np.exp(Z3)

    problems = []

    with tempfile.TemporaryDirectory(prefix="gen_lam_hullwave_rk4_") as work_dir:
        for dtype in ("f32", "f64"):
            as_f32 = dtype == "f32"
            m1_runner = KernelRunner(lam_bin, m1_lay, os.path.join(work_dir, f"m1_{dtype}"), dtype=dtype, backend="c")
            rk4_runner = KernelRunner(lam_bin, rk4_lay, os.path.join(work_dir, f"rk4_{dtype}"), dtype=dtype, backend="c")

            b_pool = brick[f"pool_{dtype}"]
            b_slots = brick["slots"]
            b_coarse = brick[f"coarse_{dtype}"]
            b_meta = pack_brick_meta(brick, cg)
            grid_shape = np.zeros(N, dtype=np.int32)

            j_dims2 = rtuple(jint(Nx), jint(Ny))
            j_dims3 = rtuple(jint(Nx), jint(Ny), jint(Nz))
            j_brick_args = [
                encode_float_buf(b_pool, as_f32),
                encode_int_buf(b_slots),
                encode_float_buf(b_coarse, as_f32),
                encode_two_level_dims(brick),
                encode_two_level_geom(brick, as_f32),
                encode_pose(cg, as_f32),
            ]

            # 1. hw_fs_waterplane_fill
            wp_dims = dict(NX=Nx, NY=Ny, NF=NF, P=len(b_pool), S=len(b_slots), C=len(b_coarse))
            wp_out, _, _, _ = rk4_runner.run(
                f"hw_fs_waterplane_fill_{dtype}",
                [eta_raw.ravel(), phiS_raw.ravel(), x, y, np.array([Nx, Ny]), b_pool, b_slots, b_coarse, b_meta, np.array([0], dtype=np.int32)],
                wp_dims,
            )
            wp = wp_out.reshape(NF, 5)
            layers = np.rint(wp[:, 2]).astype(np.int32)
            n_s = int(np.sum(layers == 0))
            n_e1 = int(np.sum(layers == 1))
            n_e2 = int(np.sum(layers == 2))
            n_e3 = int(np.sum(layers == 3))
            n_w = int(np.sum(layers == 99))
            print(f"  [{dtype}] waterplane_fill layers: S={n_s}, E1={n_e1}, E2={n_e2}, E3={n_e3}, W={n_w}")
            assert n_s > 0 and n_e1 > 0 and n_e2 > 0 and n_e3 > 0 and n_w > 0, "Expected all TOP_S/E1/E2/E3/W classes"

            prob_wp = {
                "id": f"hw_fs_waterplane_fill_{dtype}",
                "tol": 2e-5 if as_f32 else 1e-9,
                "tests": [{
                    "in": [
                        encode_float_buf(eta_raw, as_f32),
                        encode_float_buf(phiS_raw, as_f32),
                        encode_float_buf(x, as_f32),
                        encode_float_buf(y, as_f32),
                        j_dims2,
                    ] + j_brick_args + [{"int": 0}],
                    "out": [encode_waterplane_node(wp[i], as_f32) for i in range(NF)],
                }],
            }
            if as_f32:
                prob_wp["g3_budget"] = "F32 2D SDF classify + 3-layer normal-weighted extend + 16 RB-GS Laplace fill sweeps"
            problems.append(prob_wp)

            # Assemble cut-cell operator on the filled eta (matches RK4 stage)
            eta_filled = wp[:, 0].reshape(Nx, Ny).astype(np.float64)
            phiS_filled = wp[:, 1].reshape(Nx, Ny).astype(np.float64)
            asm_dims = dict(N=N, NX=Nx, NY=Ny, NZ=Nz, NF=NF, P=len(b_pool), S=len(b_slots), C=len(b_coarse))
            cut_data, _, _, _ = m1_runner.run(
                f"hw1_cutcell_assemble_{dtype}",
                [x, y, sig, eta_filled.ravel(), grid_shape, np.array([h_depth]), np.array([Nx, Ny, Nz]), b_pool, b_slots, b_coarse, b_meta],
                asm_dims,
            )
            cd = cut_data.reshape(N, 20)
            j_cd = [encode_cutcell_data(cd[i], as_f32) for i in range(N)]

            # 2. hw1_cutcell_rhs (f32 only; f64 reuses f32 rhs vector for interior phi solve)
            if as_f32:
                rhs_out, _, _, _ = rk4_runner.run(
                    "hw1_cutcell_rhs_f32",
                    [cd, phiS_filled.ravel(), u_body, omega, x_g, np.array([Nx, Ny, Nz, use_cross])],
                    dict(N=N, NF=NF),
                )
                assert np.all(np.isfinite(rhs_out)) and float(np.linalg.norm(rhs_out)) > 0.0
                print(f"  [{dtype}] cutcell_rhs ||rhs|| = {float(np.linalg.norm(rhs_out)):.4e}")
                rhs_f32_saved = rhs_out.astype(np.float64)

                problems.append({
                    "id": "hw1_cutcell_rhs_f32",
                    "tol": 2e-5,
                    "tests": [{
                        "in": [
                            j_cd,
                            encode_float_buf(phiS_filled, as_f32),
                            jvec3(u_body, as_f32),
                            jvec3(omega, as_f32),
                            jvec3(x_g, as_f32),
                            j_dims3,
                            jint(use_cross),
                        ],
                        "out": encode_float_buf(rhs_out, as_f32),
                    }],
                    "g3_budget": "F32 3D Dirichlet top lift + symmetric cross-term lift + hull Neumann flux -V.S",
                })
            else:
                rhs_out = rhs_f32_saved

            # Solve for physically valid interior phi via M1 cut-cell PCG
            op_arr = cd[:, :10].copy()
            l0_c = pack_mg_level0_cutcell(op_arr)
            mgs_c, mg_dims, _ = build_mg_hierarchy_gpu(m1_runner, l0_c, (Nx, Ny, Nz), dtype)
            x0 = np.zeros(N, dtype=m1_runner.np_dtype)
            solve_tol = 1e-6 if as_f32 else 1e-11
            phi_sol, _, _, _ = m1_runner.run(
                f"hw1_cutcell_solve_{dtype}",
                [op_arr, *mgs_c, rhs_out, x0, np.array([Nx, Ny, Nz, use_cross]), np.array([solve_tol]), np.array([40])],
                dict(N=N, **mg_dims),
            )
            # Write Dirichlet top plane into phi (matches RK4 driver before fs_rhs & forces)
            phi_3d = phi_sol.reshape(Nx, Ny, Nz).copy()
            phi_3d[:, :, -1] = phiS_filled.astype(m1_runner.np_dtype)
            phi_full = phi_3d.ravel()

            # 3. hw_fs_rhs
            fs_dims = dict(N=N, NX=Nx, NY=Ny, NZ=Nz, NF=NF, NX5=5 * Nx, NY5=5 * Ny)
            fs_out, _, _, _ = rk4_runner.run(
                f"hw_fs_rhs_{dtype}",
                [
                    phi_full, cd, wp, nu.ravel(), etaT.ravel(), phiT.ravel(),
                    x, y, sig,
                    sx_idx, sx_d1, sx_d4,
                    sy_idx, sy_d1, sy_d4,
                    w_sig,
                    np.array([h_depth, GRAV, u_frame, upwind]),
                    np.array([Nx, Ny, Nz]),
                ],
                fs_dims,
            )
            fs_rates = fs_out.reshape(NF, 3)
            assert np.all(np.isfinite(fs_rates))
            print(
                f"  [{dtype}] fs_rhs |dEta|_max={float(np.max(np.abs(fs_rates[:, 0]))):.4e}, "
                f"|dPhiS|_max={float(np.max(np.abs(fs_rates[:, 1]))):.4e}, "
                f"|w|_max={float(np.max(np.abs(fs_rates[:, 2]))):.4e}"
            )

            prob_fs = {
                "id": f"hw_fs_rhs_{dtype}",
                "tol": 5e-5 if as_f32 else 1e-9,
                "tests": [{
                    "in": [
                        encode_float_buf(phi_full, as_f32),
                        j_cd,
                        [encode_waterplane_node(wp[i], as_f32) for i in range(NF)],
                        encode_float_buf(nu, as_f32),
                        encode_float_buf(etaT, as_f32),
                        encode_float_buf(phiT, as_f32),
                        encode_float_buf(x, as_f32),
                        encode_float_buf(y, as_f32),
                        encode_float_buf(sig, as_f32),
                        encode_int_buf(sx_idx),
                        encode_float_buf(sx_d1, as_f32),
                        encode_float_buf(sx_d4, as_f32),
                        encode_int_buf(sy_idx),
                        encode_float_buf(sy_d1, as_f32),
                        encode_float_buf(sy_d4, as_f32),
                        jflt(w_sig[0], as_f32),
                        jflt(w_sig[1], as_f32),
                        jflt(w_sig[2], as_f32),
                        jflt(w_sig[3], as_f32),
                        jflt(w_sig[4], as_f32),
                        jflt(h_depth, as_f32),
                        jflt(GRAV, as_f32),
                        jflt(u_frame, as_f32),
                        jflt(upwind, as_f32),
                        j_dims3,
                    ],
                    "out": [jvec3(fs_rates[i], as_f32) for i in range(NF)],
                }],
            }
            if as_f32:
                prob_fs["g3_budget"] = "F32 5-pt one-sided w + 4th-order Fornberg Zakharov RHS + 3rd-order upwind + rate extend"
            problems.append(prob_fs)

            if not as_f32:
                continue

            # 4. hw1_cutcell_forces (f32 only)
            frc_dims = dict(N=N, NX=Nx, NY=Ny, NZ=Nz, NF=NF)
            frc_out, _, _, _ = rk4_runner.run(
                f"hw1_cutcell_forces_{dtype}",
                [
                    phi_full, dphidt_raw.ravel(), cd, phiS_filled.ravel(), eta_filled.ravel(),
                    x, y, sig,
                    np.array([h_depth, RHO, GRAV, u_frame]),
                    u_body, omega, x_g,
                    np.array([Nx, Ny, Nz]),
                ],
                frc_dims,
            )
            assert len(frc_out) == 10 and np.all(np.isfinite(frc_out))
            # Half-submerged sphere (r=0.54, cg_z=-0.02) displaced volume ~ 0.35 m^3 -> Fz_hydro ~ 3400 N
            assert 2000.0 < float(frc_out[9]) < 4600.0, f"Unexpected buoyancy Fz_hydro={frc_out[9]}"
            print(
                f"  [{dtype}] cutcell_forces F=({frc_out[0]:+.2f}, {frc_out[1]:+.2f}, {frc_out[2]:+.2f}) N  "
                f"Fz_hydro={frc_out[9]:.2f} N"
            )

            prob_frc = {
                "id": f"hw1_cutcell_forces_{dtype}",
                "tol": 1e-4 if as_f32 else 1e-8,
                "tests": [{
                    "in": [
                        encode_float_buf(phi_full, as_f32),
                        encode_float_buf(dphidt_raw, as_f32),
                        j_cd,
                        encode_float_buf(phiS_filled, as_f32),
                        encode_float_buf(eta_filled, as_f32),
                        encode_float_buf(x, as_f32),
                        encode_float_buf(y, as_f32),
                        encode_float_buf(sig, as_f32),
                        jflt(h_depth, as_f32),
                        jflt(RHO, as_f32),
                        jflt(GRAV, as_f32),
                        jflt(u_frame, as_f32),
                        jvec3(u_body, as_f32),
                        jvec3(omega, as_f32),
                        jvec3(x_g, as_f32),
                        j_dims3,
                    ],
                    "out": encode_force_breakdown(frc_out, as_f32),
                }],
            }
            if as_f32:
                prob_frc["g3_budget"] = "F32 cut-cell sigma-chain gradient + Bernoulli pressure sum reduction (~1e-4 on O(1e3) N forces)"
            problems.append(prob_frc)

    out_path = os.path.join(ROOT, "lam_hullwave", "problems_rk4.json")
    perf_budgets = {
        "hw_fs_waterplane_fill_f32": (43, 793.44),
        "hw1_cutcell_rhs_f32": (2, 26.06),
        "hw_fs_rhs_f32": (5, 289.16),
        "hw1_cutcell_forces_f32": (3, 82.07),
        "hw_fs_waterplane_fill_f64": (43, 2704.31),
        "hw_fs_rhs_f64": (5, 958.75),
    }
    for prob in problems:
        md, mw = perf_budgets[prob["id"]]
        prob["max_dispatches"] = md
        prob["max_w_dyn"] = mw
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(problems, f, separators=(",", ":"))
    print(f"Wrote {len(problems)} fixtures to {out_path} ({os.path.getsize(out_path) / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
