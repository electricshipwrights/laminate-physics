#!/usr/bin/env python3
"""
Deterministic fixture generator for `lam_hullwave/problems.json` (Issue #87 Milestone 1).

Generates compact, physically valid 3D wavy-free-surface sphere-in-box golden fixtures for all 14
entry kernels in `lam_hullwave/hullwave.lay` (both F32 and F64):
  - hw_mg_coarsen_{f32,f64}
  - hw1_cutcell_assemble_{f32,f64}
  - hw1_cutcell_apply_{f32,f64}
  - hw1_cutcell_solve_{f32,f64}
  - hw2_ghost_classify_project_{f32,f64}
  - hw2_ghost_apply_{f32,f64}
  - hw2_ghost_solve_{f32,f64}

Cross-validates symmetry (PCG operator), residual convergence (both solvers), and SDF oracle parity
before writing `lam_hullwave/problems.json`.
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
from lam_cli import find_lam_bin
from sdf_brick_py import build_two_level_brick_py, sample_two_level_brick_py
from validate_hullwave_m1 import (
    A_RAD,
    CENTER,
    H_DEPTH,
    KernelRunner,
    assemble_ghost_system_from_geom,
    build_cutcell_rhs,
    build_mg_hierarchy_gpu,
    dipole_grad,
    dipole_phi,
    mg_level_dims,
    pack_brick_meta,
    pack_mg_level0_cutcell,
    pack_mg_level0_ghost,
)


def jpair(a, b):
    return {"pair": [a, b]}


def rtuple(*xs):
    acc = xs[-1]
    for x in reversed(xs[:-1]):
        acc = jpair(x, acc)
    return acc


def jint(n: int):
    return {"int": int(n)}


def jflt(v: float, as_f32: bool) -> float:
    return float(np.float32(v)) if as_f32 else float(v)


def jvec3(v, as_f32: bool):
    return rtuple(jflt(v[0], as_f32), jflt(v[1], as_f32), jflt(v[2], as_f32))


def jcplx(a, b, as_f32: bool):
    return jpair(jflt(a, as_f32), jflt(b, as_f32))


def jquat(q, as_f32: bool):
    return jpair(jcplx(q[0], q[1], as_f32), jcplx(q[2], q[3], as_f32))


def encode_two_level_dims(brick: dict):
    nx, ny, nz = brick["fine_dims"]
    bdx, bdy, bdz = brick["block_dims"]
    cnx, cny, cnz = brick["coarse_dims"]
    return rtuple(
        jint(nx), jint(ny), jint(nz), jint(brick["block_size"]),
        jint(bdx), jint(bdy), jint(bdz),
        jint(cnx), jint(cny), jint(cnz),
        jint(brick["sym_axis"]),
    )


def encode_two_level_geom(brick: dict, as_f32: bool):
    return rtuple(
        jvec3(brick["fine_origin"], as_f32),
        jvec3(brick["fine_spacing"], as_f32),
        jvec3(brick["coarse_origin"], as_f32),
        jvec3(brick["coarse_spacing"], as_f32),
        jflt(brick["sym_value"], as_f32),
    )


def encode_pose(cg, as_f32: bool):
    return rtuple(
        jvec3(cg, as_f32),
        jvec3((0.0, 0.0, 0.0), as_f32),
        jquat((1.0, 0.0, 0.0, 0.0), as_f32),
        jflt(0.0, as_f32),
    )


def encode_mg_cell(row, as_f32: bool):
    return rtuple(
        jcplx(row[0], row[1], as_f32),
        jcplx(row[2], row[3], as_f32),
        jcplx(row[4], row[5], as_f32),
        jflt(row[6], as_f32),
        jflt(row[7], as_f32),
        jflt(row[8], as_f32),
    )


def encode_cutcell_data(row, as_f32: bool):
    return rtuple(
        jcplx(row[0], row[1], as_f32),
        jcplx(row[2], row[3], as_f32),
        jcplx(row[4], row[5], as_f32),
        jflt(row[6], as_f32),
        jflt(row[7], as_f32),
        jflt(row[8], as_f32),
        jflt(row[9], as_f32),
        jflt(row[10], as_f32),
        jvec3(row[11:14], as_f32),
        jvec3(row[14:17], as_f32),
        jvec3(row[17:20], as_f32),
    )


def encode_cutcell_op(row, as_f32: bool):
    return rtuple(
        jcplx(row[0], row[1], as_f32),
        jcplx(row[2], row[3], as_f32),
        jcplx(row[4], row[5], as_f32),
        jflt(row[6], as_f32),
        jflt(row[7], as_f32),
        jflt(row[8], as_f32),
        jflt(row[9], as_f32),
    )


def encode_ghost_geom(row, as_f32: bool):
    return rtuple(
        jint(round(float(row[0]))),
        jflt(row[1], as_f32),
        jvec3(row[2:5], as_f32),
        jvec3(row[5:8], as_f32),
    )


def encode_ghost_fop(row, as_f32: bool):
    return rtuple(
        jcplx(row[0], row[1], as_f32),
        jcplx(row[2], row[3], as_f32),
        jcplx(row[4], row[5], as_f32),
        jflt(row[6], as_f32),
        jflt(row[7], as_f32),
        jflt(row[8], as_f32),
        jcplx(row[9], row[10], as_f32),
        jcplx(row[11], row[12], as_f32),
        jcplx(row[13], row[14], as_f32),
        jflt(row[15], as_f32),
        jflt(row[16], as_f32),
        jint(round(float(row[17]))),
        jint(round(float(row[18]))),
        jflt(row[19], as_f32),
    )


def encode_float_buf(arr: np.ndarray, as_f32: bool):
    return [jflt(v, as_f32) for v in np.asarray(arr).ravel()]


def encode_int_buf(arr: np.ndarray):
    return [jint(round(float(v))) for v in np.asarray(arr).ravel()]


def bake_compact_sphere_brick():
    """Compact two-level sphere brick (small pool/coarse for fast VM + C99 + Metal checks)."""
    r = A_RAD
    pad = 0.12
    lo, hi = -r - pad, r + pad
    h_fine = 0.08
    h_coarse = 0.16
    nx = int(math.ceil((hi - lo) / h_fine)) + 1
    ny = int(math.ceil((hi - 0.0) / h_fine)) + 1
    nz = nx
    cnx = int(math.ceil((hi - lo) / h_coarse)) + 1
    cny = int(math.ceil((hi - 0.0) / h_coarse)) + 1
    cnz = cnx

    def exact_sphere(x, y, z):
        return math.sqrt(x * x + y * y + z * z) - r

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


def main():
    lam_bin = find_lam_bin(ROOT)
    corpus_lay = os.path.join(ROOT, "lam_hullwave", "hullwave.lay")
    brick = bake_compact_sphere_brick()
    print(f"Compact sphere brick: pool={brick['pool_f64'].size}, slots={brick['slots'].size}, coarse={brick['coarse_f64'].size}")

    # Compact 7x7x5 wavy sigma grid around sphere (exercises 7-pt + 8-pt cross terms + cut-cells + ghosts + 5-level MG)
    Nx, Ny, Nz = 7, 7, 5
    N = Nx * Ny * Nz
    NF = Nx * Ny
    x = np.linspace(-0.5, 0.5, Nx)
    y = np.linspace(-0.5, 0.5, Ny)
    sig = np.linspace(-1.0, 0.0, Nz)
    X2, Y2 = np.meshgrid(x, y, indexing="ij")
    eta = 0.04 * np.cos(2.0 * np.pi * (X2 + 0.5)) * np.cos(2.0 * np.pi * (Y2 + 0.5))
    D2 = eta + H_DEPTH
    pts = np.stack([
        np.broadcast_to(x[:, None, None], (Nx, Ny, Nz)),
        np.broadcast_to(y[None, :, None], (Nx, Ny, Nz)),
        -H_DEPTH + (sig[None, None, :] + 1.0) * D2[:, :, None],
    ], axis=-1)
    phi_D = dipole_phi(pts[:, :, -1, :])
    use_cross = 1
    k_max = 48

    rng = np.random.default_rng(2026)
    v_test = rng.standard_normal(N)
    u_test = rng.standard_normal(N)

    problems = []

    with tempfile.TemporaryDirectory(prefix="gen_lam_hullwave_") as work_dir:
        for dtype in ("f32", "f64"):
            as_f32 = (dtype == "f32")
            runner = KernelRunner(lam_bin, corpus_lay, work_dir, dtype=dtype, backend="c")
            b_pool = brick[f"pool_{dtype}"]
            b_slots = brick["slots"]
            b_coarse = brick[f"coarse_{dtype}"]
            b_meta = pack_brick_meta(brick, tuple(CENTER))
            asm_dims = dict(N=N, NX=Nx, NY=Ny, NZ=Nz, NF=NF, P=len(b_pool), S=len(b_slots), C=len(b_coarse))
            grid_shape = np.zeros(N, dtype=np.int32)

            # 1. hw1_cutcell_assemble
            cut_data, _, _, _ = runner.run(
                f"hw1_cutcell_assemble_{dtype}",
                [x, y, sig, eta.ravel(), grid_shape, np.array([H_DEPTH]), np.array([Nx, Ny, Nz]), b_pool, b_slots, b_coarse, b_meta],
                asm_dims,
            )
            cd = cut_data.reshape(N, 20)
            # Cross-check vertex SDF against independent Python two-level oracle
            max_sdf_diff = 0.0
            for idx in range(N):
                ix = idx // (Ny * Nz)
                iy = (idx % (Ny * Nz)) // Nz
                iz = idx % Nz
                p = pts[ix, iy, iz]
                phi_ref, _ = sample_two_level_brick_py(
                    brick,
                    tuple(CENTER),
                    (0.0, 0.0, 0.0),
                    ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
                    0.0,
                    (float(p[0]), float(p[1]), float(p[2])),
                )
                max_sdf_diff = max(max_sdf_diff, abs(float(cd[idx, 10]) - phi_ref))
            print(f"  [{dtype}] cutcell_assemble SDF oracle max diff = {max_sdf_diff:.3e}")
            assert max_sdf_diff < (5e-5 if as_f32 else 1e-12)

            j_dims = rtuple(jint(Nx), jint(Ny), jint(Nz))
            j_brick_args = [
                encode_float_buf(b_pool, as_f32),
                encode_int_buf(b_slots),
                encode_float_buf(b_coarse, as_f32),
                encode_two_level_dims(brick),
                encode_two_level_geom(brick, as_f32),
                encode_pose(tuple(CENTER), as_f32),
            ]
            j_grid_args = [
                encode_float_buf(x, as_f32),
                encode_float_buf(y, as_f32),
                encode_float_buf(sig, as_f32),
                encode_float_buf(eta, as_f32),
                [jint(0) for _ in range(N)],
                jflt(H_DEPTH, as_f32),
                j_dims,
            ]
            prob_asm = {
                "id": f"hw1_cutcell_assemble_{dtype}",
                "tol": 1e-5 if as_f32 else 1e-9,
                "tests": [{
                    "in": j_grid_args + j_brick_args,
                    "out": [encode_cutcell_data(cd[i], as_f32) for i in range(N)],
                }],
            }
            if as_f32:
                prob_asm["g3_budget"] = "F32 two-level SDF brick 2x2 face open-fraction & Newton projection (~1e-6 rel vs C99/Metal F32)"
            problems.append(prob_asm)

            # 2. hw1_cutcell_apply + symmetry cross-check
            op_arr = cd[:, :10].copy()
            v_cast = v_test.astype(runner.np_dtype)
            u_cast = u_test.astype(runner.np_dtype)
            Av, _, _, _ = runner.run(f"hw1_cutcell_apply_{dtype}", [v_cast, op_arr, np.array([Nx, Ny, Nz, use_cross])], dict(N=N))
            Au, _, _, _ = runner.run(f"hw1_cutcell_apply_{dtype}", [u_cast, op_arr, np.array([Nx, Ny, Nz, use_cross])], dict(N=N))
            sym_err = abs(float(np.dot(u_cast.astype(np.float64), Av.astype(np.float64)) - np.dot(v_cast.astype(np.float64), Au.astype(np.float64)))) / (
                float(np.linalg.norm(u_cast)) * float(np.linalg.norm(Av))
            )
            print(f"  [{dtype}] cutcell_apply symmetry = {sym_err:.3e}")
            assert sym_err < (1e-6 if as_f32 else 1e-14)

            j_op = [encode_cutcell_op(op_arr[i], as_f32) for i in range(N)]
            prob_app = {
                "id": f"hw1_cutcell_apply_{dtype}",
                "tol": 1e-5 if as_f32 else 1e-9,
                "tests": [{
                    "in": [encode_float_buf(v_cast, as_f32), j_op, j_dims, jint(use_cross)],
                    "out": encode_float_buf(Av, as_f32),
                }],
            }
            if as_f32:
                prob_app["g3_budget"] = "F32 15-point symmetric sigma cut-cell matvec (~1e-6 rel across VM/C99/Metal)"
            problems.append(prob_app)

            # 3. hw_mg_coarsen (L0 -> L1 -> L2 -> L3 -> L4)
            l0_c = pack_mg_level0_cutcell(op_arr)
            mgs_c, mg_dims, _ = build_mg_hierarchy_gpu(runner, l0_c, (Nx, Ny, Nz), dtype)
            prob_mg = {
                "id": f"hw_mg_coarsen_{dtype}",
                "tol": 1e-5 if as_f32 else 1e-9,
                "tests": [{
                    "in": [[encode_mg_cell(l0_c[i], as_f32) for i in range(N)], [jint(0) for _ in range(mg_dims["N1"])], j_dims],
                    "out": [encode_mg_cell(mgs_c[0][i], as_f32) for i in range(mg_dims["N1"])],
                }],
            }
            if as_f32:
                prob_mg["g3_budget"] = "F32 2x trilinear MG series-conductance coarsening (~1e-6 rel across VM/C99/Metal)"
            problems.append(prob_mg)

            # 4. hw1_cutcell_solve + residual cross-check
            rhs_c = build_cutcell_rhs(x, y, sig, eta, H_DEPTH, cut_data, phi_D, dipole_grad, dipole_grad)
            x0 = np.zeros(N, dtype=runner.np_dtype)
            solve_tol = 1e-6 if as_f32 else 1e-10
            max_it = 30
            phi_c, _, _, _ = runner.run(
                f"hw1_cutcell_solve_{dtype}",
                [op_arr, *mgs_c, rhs_c, x0, np.array([Nx, Ny, Nz, use_cross]), np.array([solve_tol]), np.array([max_it])],
                dict(N=N, **mg_dims),
            )
            Aphi_c, _, _, _ = runner.run(f"hw1_cutcell_apply_{dtype}", [phi_c, op_arr, np.array([Nx, Ny, Nz, use_cross])], dict(N=N))
            res_c = float(np.linalg.norm(Aphi_c.astype(np.float64) - rhs_c.astype(np.float64))) / float(np.linalg.norm(rhs_c))
            print(f"  [{dtype}] cutcell_solve residual = {res_c:.3e}")
            assert res_c < (5e-5 if as_f32 else 1e-9)

            prob_cs = {
                "id": f"hw1_cutcell_solve_{dtype}",
                "tol": 1e-4 if as_f32 else 1e-7,
                "tests": [{
                    "in": [
                        j_op,
                        [encode_mg_cell(mgs_c[0][i], as_f32) for i in range(mg_dims["N1"])],
                        [encode_mg_cell(mgs_c[1][i], as_f32) for i in range(mg_dims["N2"])],
                        [encode_mg_cell(mgs_c[2][i], as_f32) for i in range(mg_dims["N3"])],
                        [encode_mg_cell(mgs_c[3][i], as_f32) for i in range(mg_dims["N4"])],
                        encode_float_buf(rhs_c, as_f32),
                        encode_float_buf(x0, as_f32),
                        j_dims,
                        jint(use_cross),
                        float(solve_tol),
                        jint(max_it),
                    ],
                    "out": encode_float_buf(phi_c, as_f32),
                }],
            }
            if as_f32:
                prob_cs["g3_budget"] = "F32 5-level Trilinear-GMG PCG iterative solve to rtol=1e-6 across VM/C99/Metal"
            problems.append(prob_cs)

            # 5. hw2_ghost_classify_project
            g_geom, _, _, _ = runner.run(
                f"hw2_ghost_classify_project_{dtype}",
                [x, y, sig, eta.ravel(), grid_shape, np.array([H_DEPTH]), np.array([Nx, Ny, Nz]), b_pool, b_slots, b_coarse, b_meta],
                asm_dims,
            )
            gg = g_geom.reshape(N, 8)
            prob_gp = {
                "id": f"hw2_ghost_classify_project_{dtype}",
                "tol": 1e-5 if as_f32 else 1e-9,
                "tests": [{
                    "in": j_grid_args + j_brick_args,
                    "out": [encode_ghost_geom(gg[i], as_f32) for i in range(N)],
                }],
            }
            if as_f32:
                prob_gp["g3_budget"] = "F32 two-level SDF brick ghost classification & thin-bow-guarded Newton projection (~1e-6 rel)"
            problems.append(prob_gp)

            # 6. hw2_ghost_apply
            gg3 = g_geom.reshape(Nx, Ny, Nz, 8)
            cls = np.rint(gg3[..., 0]).astype(np.int32)
            xB_g = gg3[..., 2:5].astype(np.float64)
            nB_g = gg3[..., 5:8].astype(np.float64)
            fop, g_diag, g_idx, g_val, rhs_g, ng = assemble_ghost_system_from_geom(
                x, y, sig, eta, H_DEPTH, cls, xB_g, nB_g, phi_D,
                gB_fn=lambda xb, nb: float(np.dot(dipole_grad(xb), nb)),
                wall_grad_fn=dipole_grad,
                k_max=k_max,
            )
            g_dims = dict(N=N, NG=ng, NGK=ng * k_max)
            Agv, _, _, _ = runner.run(
                f"hw2_ghost_apply_{dtype}",
                [v_cast, fop, g_diag, g_idx, g_val, np.array([Nx, Ny, Nz, k_max, use_cross])],
                g_dims,
            )
            j_fop = [encode_ghost_fop(fop[i], as_f32) for i in range(N)]
            j_gdiag = encode_float_buf(g_diag, as_f32)
            j_gidx = encode_int_buf(g_idx)
            j_gval = encode_float_buf(g_val, as_f32)
            prob_ga = {
                "id": f"hw2_ghost_apply_{dtype}",
                "tol": 1e-5 if as_f32 else 1e-8,
                "tests": [{
                    "in": [encode_float_buf(v_cast, as_f32), j_fop, j_gdiag, j_gidx, j_gval, j_dims, jint(k_max), jint(use_cross)],
                    "out": encode_float_buf(Agv, as_f32),
                }],
            }
            if as_f32:
                prob_ga["g3_budget"] = "F32 15-point fluid + fixed-K=48 ghost-row gather matvec (~1e-6 rel across VM/C99/Metal)"
            problems.append(prob_ga)

            # 7. hw2_ghost_solve + residual cross-check
            mgs_g, _, _ = build_mg_hierarchy_gpu(runner, pack_mg_level0_ghost(fop), (Nx, Ny, Nz), dtype)
            phi_g, _, _, _ = runner.run(
                f"hw2_ghost_solve_{dtype}",
                [fop, *mgs_g, g_diag, g_idx, g_val, rhs_g, x0, np.array([Nx, Ny, Nz, k_max, use_cross]), np.array([solve_tol]), np.array([max_it])],
                dict(N=N, **mg_dims, NG=ng, NGK=ng * k_max),
            )
            Aphi_g, _, _, _ = runner.run(
                f"hw2_ghost_apply_{dtype}",
                [phi_g, fop, g_diag, g_idx, g_val, np.array([Nx, Ny, Nz, k_max, use_cross])],
                g_dims,
            )
            res_g = float(np.linalg.norm(Aphi_g.astype(np.float64) - rhs_g.astype(np.float64))) / float(np.linalg.norm(rhs_g))
            print(f"  [{dtype}] ghost_solve residual   = {res_g:.3e} (NG={ng})")
            assert res_g < (5e-5 if as_f32 else 1e-9)

            prob_gs = {
                "id": f"hw2_ghost_solve_{dtype}",
                "tol": 1e-4 if as_f32 else 1e-7,
                "tests": [{
                    "in": [
                        j_fop,
                        [encode_mg_cell(mgs_g[0][i], as_f32) for i in range(mg_dims["N1"])],
                        [encode_mg_cell(mgs_g[1][i], as_f32) for i in range(mg_dims["N2"])],
                        [encode_mg_cell(mgs_g[2][i], as_f32) for i in range(mg_dims["N3"])],
                        [encode_mg_cell(mgs_g[3][i], as_f32) for i in range(mg_dims["N4"])],
                        j_gdiag,
                        j_gidx,
                        j_gval,
                        encode_float_buf(rhs_g, as_f32),
                        encode_float_buf(x0, as_f32),
                        j_dims,
                        jint(k_max),
                        jint(use_cross),
                        float(solve_tol),
                        jint(max_it),
                    ],
                    "out": encode_float_buf(phi_g, as_f32),
                }],
            }
            if as_f32:
                prob_gs["g3_budget"] = "F32 5-level Staircase-GMG + local band BiCGSTAB iterative solve to rtol=1e-6 across VM/C99/Metal"
            problems.append(prob_gs)

    out_path = os.path.join(ROOT, "lam_hullwave", "problems.json")
    perf_budgets = {
        "hw1_cutcell_assemble_f32": (5, 3181.56),
        "hw1_cutcell_apply_f32": (2, 83.64),
        "hw_mg_coarsen_f32": (3, 1061.19),
        "hw1_cutcell_solve_f32": (197, 1401.59),
        "hw2_ghost_classify_project_f32": (3, 460.26),
        "hw2_ghost_apply_f32": (3, 59.94),
        "hw2_ghost_solve_f32": (301, 2082.23),
        "hw1_cutcell_assemble_f64": (5, 10849.71),
        "hw1_cutcell_apply_f64": (2, 326.74),
        "hw_mg_coarsen_f64": (3, 3467.28),
        "hw1_cutcell_solve_f64": (329, 8871.73),
        "hw2_ghost_classify_project_f64": (3, 1665.87),
        "hw2_ghost_apply_f64": (3, 159.58),
        "hw2_ghost_solve_f64": (479, 10108.93),
    }
    for prob in problems:
        md, mw = perf_budgets[prob["id"]]
        prob["max_dispatches"] = md
        prob["max_w_dyn"] = mw
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(problems, f, separators=(",", ":"))
    size_kb = os.path.getsize(out_path) / 1024.0
    print(f"\nWrote {len(problems)} golden kernel fixtures to {out_path} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
