#!/usr/bin/env python3
"""
Deterministic fixture generator for `lam_hullwave/problems_grad_foiling.json`
(Differentiable Two-Way Potential-Split VLM Hydrofoil + Coupled 2-DOF Hull-Wave Co-Design).

Generates compact, physically valid F64 fixtures for all 3 entry kernels in
`lam_hullwave/hullwave_grad_foiling.lay`:
  - hw_grad_laplace_foiling_drag_f64     (2-pass coupled VLM + Cut-Cell Laplace + viscous foil polar)
  - hw_foiling_steady_2dof_diag_f64      (8-scalar diagnostic breakdown at 2-DOF + VLM equilibrium)
  - hw_grad_steady_2dof_foiling_drag_f64 (simultaneous Anderson(m=8) 2-DOF hull + potential-split VLM
                                          steady equilibrium with factored single-site BiCGSTAB IFT)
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
from gen_lam_hullwave_grad import (
    bake_surface_piercing_hull_brick,
    build_kelvin_for_shift3d,
    encode_hwg_fs_cell,
    encode_hwg_grid_cell,
    pack_hwg_fs_cells,
    pack_hwg_grid_cells,
)
from lam_cli import find_lam_bin
from validate_hullwave_m1 import KernelRunner, pack_brick_meta
from validate_hullwave_rk4 import GRAV, RHO, relaxation_coeff


def build_foil_ref_lattice(nc: int, ns: int, cosine_span: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Builds dimensionless reference lattice `(foilRef[NB, 6], foilTopo[NB])` for `NC x NS = NB` panels.
    Spanwise coordinate `eta` runs from `+1` (port) to `-1` (starboard) so `p0 -> p1` points in `-Y`."""
    if cosine_span:
        th = np.linspace(0.0, math.pi, ns + 1, dtype=np.float64)
        eta_edges = np.cos(th)
    else:
        eta_edges = np.linspace(1.0, -1.0, ns + 1, dtype=np.float64)
    s_edges = np.linspace(0.0, 1.0, nc + 1, dtype=np.float64)
    ds = 1.0 / nc

    nb = nc * ns
    foil_ref = np.zeros((nb, 6), dtype=np.float64)
    foil_topo = np.zeros(nb, dtype=np.int32)
    for ic in range(nc):
        s0 = float(s_edges[ic] + 0.25 * ds)
        s1 = float(1.0 if ic == nc - 1 else (s_edges[ic + 1] + 0.25 * ds))
        sc = float(s_edges[ic] + 0.75 * ds)
        is_te = 1 if ic == nc - 1 else 0
        for isp in range(ns):
            idx = ic * ns + isp
            up_idx = (ic - 1) * ns + isp if ic > 0 else -1
            foil_ref[idx] = [s0, s1, sc, ds, float(eta_edges[isp]), float(eta_edges[isp + 1])]
            foil_topo[idx] = (up_idx + 1) * 2 + is_te
    return foil_ref, foil_topo


def encode_hwg_foil_ref_panel(row: np.ndarray) -> dict:
    return rtuple(*[jflt(float(v), False) for v in row[0:6]])


def main() -> int:
    lam_bin = find_lam_bin(ROOT)
    grad_lay = os.path.join(ROOT, "lam_hullwave", "hullwave_grad.lay")
    foiling_lay = os.path.join(ROOT, "lam_hullwave", "hullwave_grad_foiling.lay")

    brick_sp = bake_surface_piercing_hull_brick(a=0.42, b=0.31, c=0.34)
    print(
        f"Surface-piercing hull brick: pool={brick_sp['pool_f64'].size}, "
        f"slots={brick_sp['slots'].size}, coarse={brick_sp['coarse_f64'].size}"
    )

    x_sp = np.array([-1.35, -0.80, -0.22, 0.0, 0.22, 0.75, 1.25], dtype=np.float64)
    y_sp = np.array([-0.85, -0.35, -0.08, 0.08, 0.35, 0.85], dtype=np.float64)
    sig_sp = np.array([-1.0, -0.68, -0.42, -0.22, -0.09, 0.0], dtype=np.float64)
    Nx, Ny, Nz = len(x_sp), len(y_sp), len(sig_sp)
    N, NF = Nx * Ny * Nz, Nx * Ny

    h_depth = 0.80
    u_frame = 0.65
    upwind = 1.0
    beta_mix = 0.50
    cg = (0.017, 0.013, -0.013)

    nu_sp = relaxation_coeff(x_sp, y_sp, nu_max=4.0, xmin=0.55, xmax=0.45, ymin=0.0, ymax=0.0)
    wx1, wx4, wy1, wy4, wsig, A, k_inv, Vy, Vyinv, nu_m, sW = build_kelvin_for_shift3d(
        x_sp, y_sp, sig_sp, h_depth, nu_sp, u_frame, upwind=upwind, grav=GRAV,
    )
    grid_sp = pack_hwg_grid_cells(x_sp, y_sp, sig_sp, h_depth, eps_scale=0.35)
    fs_sp = pack_hwg_fs_cells(x_sp, y_sp, sW, nu_sp, wx1, wx4, wy1, wy4)

    # 2x2 = 4-panel lattice for `hw_grad_laplace_foiling_drag_f64` (exercises multi-row `upIdx >= 0` + TE wake),
    # and 1x2 = 2-panel full-span horseshoe lattice for the iterative 2-DOF steady equilibrium fixture
    # (keeps Linux Go-VM CI check well under 200s while exercising taper, twist, dihedral, camber, and thickness).
    foil_ref_lap, foil_topo_lap = build_foil_ref_lattice(nc=2, ns=2, cosine_span=False)
    NB_lap = len(foil_ref_lap)
    foil_ref, foil_topo = build_foil_ref_lattice(nc=1, ns=2, cosine_span=False)
    NB = len(foil_ref)
    foil_pos = np.array([-0.52, 0.055, -0.24], dtype=np.float64)
    foil_angles = np.array([0.045, -0.015, 0.025], dtype=np.float64)
    foil_geom = np.array([0.14, 0.11, 0.34], dtype=np.float64)
    foil_sec = np.array([0.028, 0.12], dtype=np.float64)
    nu_visc = 1.09  # Kinematic viscosity in Centistokes [mm^2/s = 1e-6 m^2/s]
    wake_len = 4.0

    X2, Y2 = np.meshgrid(x_sp, y_sp, indexing="ij")
    eta2_k1 = 0.012 * np.cos(2.0 * X2) * np.cos(1.5 * Y2)
    phiS2_k1 = 0.025 * np.sin(2.0 * X2) * np.cos(1.5 * Y2)
    eta3_k1 = np.repeat(eta2_k1.ravel(), Nz)
    phiS3_k1 = np.repeat(phiS2_k1.ravel(), Nz)

    b_pool = brick_sp["pool_f64"]
    b_slots = brick_sp["slots"]
    b_coarse = brick_sp["coarse_f64"]
    b_meta = pack_brick_meta(brick_sp, cg)

    with tempfile.TemporaryDirectory(prefix="gen_lam_hw_grad_foiling_") as work_dir:
        runner_base = KernelRunner(lam_bin, grad_lay, os.path.join(work_dir, "base_c"), dtype="f64", backend="c")
        runner_foil = KernelRunner(lam_bin, foiling_lay, os.path.join(work_dir, "foil_c"), dtype="f64", backend="c")

        # Calm-water hull buoyancy reference for realistic coupled 2-DOF mass
        j_fz0, _, _, _ = runner_base.run(
            "hw_grad_laplace_drag_f64",
            [
                grid_sp, np.zeros(N, dtype=np.float64), np.zeros(N, dtype=np.float64),
                np.array([h_depth]), np.array([RHO]), np.array([GRAV]), np.array([0.0]),
                np.array([Nx, Ny, Nz]), np.array([1e-11]), np.array([300]),
                np.array([1.0]), np.array([0.0]),
                b_pool, b_slots, b_coarse, b_meta,
            ],
            dict(N=N, P=len(b_pool), S=len(b_slots), C=len(b_coarse)),
        )
        mass_sp = 1.02 * float(j_fz0[0]) / GRAV
        awp_sp = math.pi * 0.42 * 0.31
        il_sp = 0.25 * math.pi * (0.42 ** 3) * 0.31

        # 1. Direct 2-pass coupled VLM + Cut-Cell Laplace `@grad` kernel (2x2 = 4 panels)
        j1_out, _, _, flt1 = runner_foil.run(
            "hw_grad_laplace_foiling_drag_f64",
            [
                grid_sp, eta3_k1, phiS3_k1,
                foil_ref_lap, foil_topo_lap, foil_pos, foil_angles, foil_geom, foil_sec,
                np.array([nu_visc]), np.array([wake_len]),
                np.array([h_depth]), np.array([RHO]), np.array([GRAV]), np.array([u_frame]),
                np.array([Nx, Ny, Nz]), np.array([1e-14]), np.array([400]),
                np.array([0.15]), np.array([0.25]),
                b_pool, b_slots, b_coarse, b_meta,
            ],
            dict(N=N, NB=NB_lap, P=len(b_pool), S=len(b_slots), C=len(b_coarse)),
        )
        j1 = float(j1_out[0])
        assert flt1 == 0 and math.isfinite(j1), f"laplace_foiling failed flt=0x{flt1:x} j1={j1}"
        print(f"  [foiling-hull] hw_grad_laplace_foiling_drag_f64     J = {j1:.12e}")

        # 2. Simultaneous 2-DOF + potential-split VLM equilibrium diagnostic & `@grad` kernels
        steady_dims = dict(
            N=N, NX=Nx, NY=Ny, NF=NF,
            NX2=Nx * Nx, NY2=Ny * Ny, NXXY=Ny * Nx * Nx,
            NB=NB, P=len(b_pool), S=len(b_slots), C=len(b_coarse),
        )
        # Solve cold-started equilibrium once in compiled C99 (<0.1s). `hw_foiling_steady_2dof_diag_f64`
        # (primal diagnostic kernel) is tested directly at the equilibrium fixed point (1 verification
        # sweep in Go-VM), while `hw_grad_steady_2dof_foiling_drag_f64` (`@grad`) starts from a smooth
        # `0.99 * eq` non-equilibrium state (~11 Anderson(m=8) iterations, cutting Go-VM CI >2.2x while
        # driving central-FD perturbations symmetrically to `< 1e-11`).
        cold_arrays = [
            grid_sp, fs_sp,
            np.zeros((NF, 2), dtype=np.float64), np.zeros(2, dtype=np.float64), np.zeros(NB, dtype=np.float64), x_sp,
            foil_ref, foil_topo, foil_pos, foil_angles, foil_geom, foil_sec,
            np.array([nu_visc]), np.array([wake_len]),
            np.array(wsig), A.ravel(), k_inv.ravel(), Vy.ravel(), Vyinv.ravel(), nu_m,
            np.array([h_depth]), np.array([RHO]), np.array([GRAV]), np.array([u_frame]),
            np.array([upwind]), np.array([beta_mix]),
            np.array([mass_sp]), np.array([awp_sp]), np.array([il_sp]),
            np.array([Nx, Ny, Nz]), np.array([1e-12]), np.array([300]),
            np.array([1e-12]), np.array([160]),
            np.array([2.0]), np.array([1.2]),
            b_pool, b_slots, b_coarse, b_meta,
        ]
        eq_out, _, _, flt_eq = runner_foil.run("hw_foiling_steady_2dof_diag_f64", cold_arrays, steady_dims)
        assert flt_eq == 0 and np.all(np.isfinite(eq_out)), f"cold eq failed flt=0x{flt_eq:x}"
        u_eq = eq_out[8 : 8 + 2 * NF].reshape(NF, 2)
        att_eq = eq_out[8 + 2 * NF : 10 + 2 * NF]
        g_eq = eq_out[10 + 2 * NF : 10 + 2 * NF + NB]
        u0_warm = 0.99 * u_eq
        att0_warm = 0.99 * att_eq
        g0_warm = 0.99 * g_eq

        diag_arrays = list(cold_arrays)
        diag_arrays[2] = u_eq
        diag_arrays[3] = att_eq
        diag_arrays[4] = g_eq
        diag_arrays[30] = np.array([1e-12])
        diag_arrays[32] = np.array([1e-9])
        diag_arrays[33] = np.array([40])

        steady_arrays = list(cold_arrays)
        steady_arrays[2] = u0_warm
        steady_arrays[3] = att0_warm
        steady_arrays[4] = g0_warm
        steady_arrays[30] = np.array([1e-12])
        steady_arrays[32] = np.array([1e-11])
        steady_arrays[33] = np.array([80])

        diag_out, _, _, flt_d = runner_foil.run("hw_foiling_steady_2dof_diag_f64", diag_arrays, steady_dims)
        assert flt_d == 0 and np.all(np.isfinite(diag_out)), f"diag failed flt=0x{flt_d:x} out={diag_out}"
        print(
            f"  [foiling-hull] hw_foiling_steady_2dof_diag_f64      J = {diag_out[0]:.12e} "
            f"(Rw={diag_out[1]:.4f}, Di={diag_out[2]:.4f}, D0={diag_out[3]:.4f}, "
            f"Fz_h={diag_out[4]:.2f}, Fz_f={diag_out[5]:.2f}, z={diag_out[6]*1e3:+.2f}mm, th={math.degrees(diag_out[7]):+.3f}deg)"
        )

        j2_out, _, _, flt2 = runner_foil.run("hw_grad_steady_2dof_foiling_drag_f64", steady_arrays, steady_dims)
        j2 = float(j2_out[0])
        assert flt2 == 0 and math.isfinite(j2), f"steady_2dof_foiling failed flt=0x{flt2:x} j2={j2}"
        print(f"  [foiling-hull] hw_grad_steady_2dof_foiling_drag_f64 J = {j2:.12e}")

    j_grid = [encode_hwg_grid_cell(grid_sp[i]) for i in range(N)]
    j_fs = [encode_hwg_fs_cell(fs_sp[i]) for i in range(NF)]
    j_fref_lap = [encode_hwg_foil_ref_panel(foil_ref_lap[i]) for i in range(NB_lap)]
    j_ftopo_lap = encode_int_buf(foil_topo_lap)
    j_fref = [encode_hwg_foil_ref_panel(foil_ref[i]) for i in range(NB)]
    j_ftopo = encode_int_buf(foil_topo)
    j_fpos = jvec3(foil_pos, False)
    j_fang = jvec3(foil_angles, False)
    j_fgeom = jvec3(foil_geom, False)
    j_fsec = jcplx(float(foil_sec[0]), float(foil_sec[1]), False)
    j_dims3 = rtuple(jint(Nx), jint(Ny), jint(Nz))
    j_bdims = encode_two_level_dims(brick_sp)
    j_bgeom = encode_two_level_geom(brick_sp, False)
    j_pose = encode_pose(cg, False)
    j_pool = encode_float_buf(b_pool, False)
    j_slots = encode_int_buf(b_slots)
    j_coarse = encode_float_buf(b_coarse, False)

    t1 = {
        "in": [
            j_grid,
            encode_float_buf(eta3_k1, False),
            encode_float_buf(phiS3_k1, False),
            j_fref_lap,
            j_ftopo_lap,
            j_fpos,
            j_fang,
            j_fgeom,
            j_fsec,
            jflt(nu_visc, False),
            jflt(wake_len, False),
            jflt(h_depth, False),
            jflt(RHO, False),
            jflt(GRAV, False),
            jflt(u_frame, False),
            j_dims3,
            jflt(1e-14, False),
            jint(400),
            jflt(0.15, False),
            jflt(0.25, False),
            j_pool,
            j_slots,
            j_coarse,
            j_bdims,
            j_bgeom,
            j_pose,
        ],
        "out": jflt(j1, False),
    }

    def make_steady_in(u_init: np.ndarray, att_init: np.ndarray, g_init: np.ndarray, conv_tol_val: float, conv_max_it_val: int) -> list:
        return [
            j_grid,
            j_fs,
            [jcplx(float(u_init[i, 0]), float(u_init[i, 1]), False) for i in range(NF)],
            jcplx(float(att_init[0]), float(att_init[1]), False),
            encode_float_buf(g_init, False),
            encode_float_buf(x_sp, False),
            j_fref,
            j_ftopo,
            j_fpos,
            j_fang,
            j_fgeom,
            j_fsec,
            jflt(nu_visc, False),
            jflt(wake_len, False),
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
            jflt(mass_sp, False),
            jflt(awp_sp, False),
            jflt(il_sp, False),
            j_dims3,
            jflt(1e-12, False),
            jint(300),
            jflt(conv_tol_val, False),
            jint(conv_max_it_val),
            jflt(2.0, False),
            jflt(1.2, False),
            j_pool,
            j_slots,
            j_coarse,
            j_bdims,
            j_bgeom,
            j_pose,
        ]

    diag_in = make_steady_in(u_eq, att_eq, g_eq, 1e-9, 40)
    steady_in = make_steady_in(u0_warm, att0_warm, g0_warm, 1e-11, 80)

    d_diag8 = diag_out[:8]
    d_u = diag_out[8 : 8 + 2 * NF].reshape(NF, 2)
    d_att = diag_out[8 + 2 * NF : 10 + 2 * NF]
    d_g = diag_out[10 + 2 * NF : 10 + 2 * NF + NB]
    j_diag_out = rtuple(
        encode_float_buf(d_diag8, False),
        [jcplx(float(d_u[i, 0]), float(d_u[i, 1]), False) for i in range(NF)],
        jcplx(float(d_att[0]), float(d_att[1]), False),
        encode_float_buf(d_g, False),
    )

    problems = [
        {
            "id": "hw_grad_laplace_foiling_drag_f64",
            "tol": 1.0e-9,
            "max_dispatches": 290,
            "max_w_dyn": 27300.0,
            "grad_active": [
                False, True, True,
                False, False, True, True, True, True, True, True,
                True, True, True, True,
                False, False, False, True, True,
                True, False, True, False, True, True,
            ],
            "tests": [t1],
        },
        {
            "id": "hw_foiling_steady_2dof_diag_f64",
            "tol": 1.0e-8,
            "max_dispatches": 324,
            "max_w_dyn": 20900.0,
            "tests": [{"in": diag_in, "out": j_diag_out}],
        },
        {
            "id": "hw_grad_steady_2dof_foiling_drag_f64",
            "tol": 1.0e-8,
            "max_dispatches": 3870,
            "max_w_dyn": 264000.0,
            "grad_active": [
                False, False, False, False, False, False,
                False, False, True, True, True, True, True, True,
                False, False, False, False, False, False,
                True, True, True, True, True, False,
                True, False, False,
                False, False, False, False, False,
                True, True,
                True, False, True, False, True, True,
            ],
            "tests": [{"in": steady_in, "out": jflt(j2, False)}],
        },
    ]

    out_path = os.path.join(ROOT, "lam_hullwave", "problems_grad_foiling.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(problems, f, separators=(",", ":"))
    print(f"Wrote {len(problems)} fixtures to {out_path} ({os.path.getsize(out_path) / 1024:.1f} KiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
