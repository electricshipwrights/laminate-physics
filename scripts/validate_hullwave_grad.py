#!/usr/bin/env python3
"""
Milestone 5 Validation & Reproducible Benchmark Suite (`lam_hullwave/hullwave_grad.lay`).

Reproduces all Issue #87 Milestone 5 claims end-to-end:
  - Test 5.1: Surface-piercing geometry stress suite (all 3 reviewer surface-piercing
              spheres + stretched surface-piercing hull with dry waterplane nodes and
              interior solid nodes) for `hw_grad_laplace_drag_f64` and
              `hw_grad_steady_wave_drag_f64`.
  - Test 5.2: Surface-piercing Wigley hull wave drag (`Fn = 0.30`), d'Alembert calm-water
              check (`R(eta=0) == 0`), and optional head-to-head comparison against PR #99
              (`hullwave_steady.lay` 2x2 sub-quad apertures + Anderson acceleration) on
              the exact same grid.
  - Test 5.3: Reproducible primal vs full reverse-mode `.vjp` timing benchmark (reporting
              implicit-adjoint cost ratio on the 252-cell hull and 20.8k-cell Wigley grid)
              + central FD gradient spot-check wrt `pose.cg` on both the 252-cell hull
  - Test 5.4: Waterline cell-flip continuity & Fundamental-Theorem-of-Calculus gradient
              consistency sweep across `cg.x` (including the 22.14619 -> 22.14624 mm
              waterline boundary and 0 -> 31.25 mm half-cell sweep) and `cg.y` (0 -> 25 mm
              including 16 mm) on the 62.5x50 mm (20.8k-cell) Wigley hull.
  - Test 5.5: 2-DOF free sinkage + trim equilibrium (`hw_grad_steady_2dof_wave_drag_f64`)
              vs PR #99 (`hullwave_steady`, `free_heave_pitch=True`), coupled 2-DOF `@grad`
              VJP timing & FD check wrt `pose.cg` (with `mass` covered exhaustively in G4
              `problems_grad_2dof.json`), and a constant-displacement 2-DOF `@grad` hull-shape
              optimization demo through `SDFBrick` (`pool`/`coarse`).
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import tempfile
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from gen_lam_hullwave_grad import (
    bake_submerged_sphere_brick,
    bake_surface_piercing_hull_brick,
    build_kelvin_for_shift3d,
    pack_hwg_fs_cells,
    pack_hwg_grid_cells,
)
from lam_cli import find_lam_bin
from sdf_brick_py import build_two_level_brick_py
from validate_hullwave_m1 import (
    KernelRunner,
    bake_wigley_brick,
    pack_brick_meta,
    sigma_nodes_stretched,
    stretched_nodes,
)
from validate_hullwave_rk4 import GRAV, RHO, relaxation_coeff


def bake_sphere_brick(radius: float, h_fine: float = 0.06):
    pad = 0.12
    lo, hi = -radius - pad, radius + pad
    h_coarse = 2.0 * h_fine
    nx = int(math.ceil((hi - lo) / h_fine)) + 1
    ny = int(math.ceil(hi / h_fine)) + 1
    cnx = int(math.ceil((hi - lo) / h_coarse)) + 1
    cny = int(math.ceil(hi / h_coarse)) + 1
    return build_two_level_brick_py(
        exact_fn=lambda x, y, z: np.sqrt(x * x + y * y + z * z) - radius,
        fine_dims=(nx, ny, nx),
        fine_origin=(lo, 0.0, lo),
        fine_spacing=(h_fine, h_fine, h_fine),
        coarse_dims=(cnx, cny, cnx),
        coarse_origin=(lo, 0.0, lo),
        coarse_spacing=(h_coarse, h_coarse, h_coarse),
        block_size=4,
        band=0.14,
        sym_axis=1,
        sym_value=0.0,
    )


def make_laplace_args(
    grid_cells, eta3, phiS3, h, u_frame, dims, pcg_tol, pcg_max_it, w_fz, w_my, brick, cg
):
    Nx, Ny, Nz = dims
    b_pool, b_slots, b_coarse = brick["pool_f64"], brick["slots"], brick["coarse_f64"]
    b_meta = pack_brick_meta(brick, cg)
    arrs = [
        grid_cells, eta3, phiS3,
        np.array([h]), np.array([RHO]), np.array([GRAV]), np.array([u_frame]),
        np.array([Nx, Ny, Nz]), np.array([pcg_tol]), np.array([pcg_max_it]),
        np.array([w_fz]), np.array([w_my]),
        b_pool, b_slots, b_coarse, b_meta,
    ]
    dim_map = dict(N=Nx * Ny * Nz, P=len(b_pool), S=len(b_slots), C=len(b_coarse))
    return arrs, dim_map


def make_steady_args(
    grid_cells, fs_cells, x, wsig, A, k_inv, Vy, Vyinv, nu_m,
    h, u_frame, upwind, beta_mix, dims, pcg_tol, pcg_max_it, conv_tol, conv_max_it,
    w_fz, w_my, brick, cg,
):
    Nx, Ny, Nz = dims
    N, NF = Nx * Ny * Nz, Nx * Ny
    b_pool, b_slots, b_coarse = brick["pool_f64"], brick["slots"], brick["coarse_f64"]
    b_meta = pack_brick_meta(brick, cg)
    arrs = [
        grid_cells, fs_cells, np.zeros((NF, 2), dtype=np.float64), x,
        np.array(wsig), A.ravel(), k_inv.ravel(), Vy.ravel(), Vyinv.ravel(), nu_m,
        np.array([h]), np.array([RHO]), np.array([GRAV]), np.array([u_frame]),
        np.array([upwind]), np.array([beta_mix]),
        np.array([Nx, Ny, Nz]), np.array([pcg_tol]), np.array([pcg_max_it]),
        np.array([conv_tol]), np.array([conv_max_it]),
        np.array([w_fz]), np.array([w_my]),
        b_pool, b_slots, b_coarse, b_meta,
    ]
    dim_map = dict(
        N=N, NX=Nx, NY=Ny, NF=NF,
        NX2=Nx * Nx, NY2=Ny * Ny, NXXY=Ny * Nx * Nx,
        P=len(b_pool), S=len(b_slots), C=len(b_coarse),
    )
    return arrs, dim_map


def make_steady_2dof_args(
    grid_cells, fs_cells, x, wsig, A, k_inv, Vy, Vyinv, nu_m,
    h, u_frame, upwind, beta_mix, mass, awp, il, dims, pcg_tol, pcg_max_it, conv_tol, conv_max_it,
    w_z, w_th, brick, cg, att0=(0.0, 0.0),
):
    Nx, Ny, Nz = dims
    N, NF = Nx * Ny * Nz, Nx * Ny
    b_pool, b_slots, b_coarse = brick["pool_f64"], brick["slots"], brick["coarse_f64"]
    b_meta = pack_brick_meta(brick, cg)
    arrs = [
        grid_cells, fs_cells, np.zeros((NF, 2), dtype=np.float64),
        np.array([float(att0[0]), float(att0[1])], dtype=np.float64), x,
        np.array(wsig), A.ravel(), k_inv.ravel(), Vy.ravel(), Vyinv.ravel(), nu_m,
        np.array([h]), np.array([RHO]), np.array([GRAV]), np.array([u_frame]),
        np.array([upwind]), np.array([beta_mix]),
        np.array([mass]), np.array([awp]), np.array([il]),
        np.array([Nx, Ny, Nz]), np.array([pcg_tol]), np.array([pcg_max_it]),
        np.array([conv_tol]), np.array([conv_max_it]),
        np.array([w_z]), np.array([w_th]),
        b_pool, b_slots, b_coarse, b_meta,
    ]
    dim_map = dict(
        N=N, NX=Nx, NY=Ny, NF=NF,
        NX2=Nx * Nx, NY2=Ny * Ny, NXXY=Ny * Nx * Nx,
        P=len(b_pool), S=len(b_slots), C=len(b_coarse),
    )
    return arrs, dim_map


def make_steady_2dof_transom_args(
    grid_cells, fs_cells, x, wsig, A, k_inv, Vy, Vyinv, nu_m,
    h, u_frame, upwind, beta_mix, mass, awp, il, dims, pcg_tol, pcg_max_it, conv_tol, conv_max_it,
    w_z, w_th, transom_cfg, visc_cfg, brick, cg, att0=(0.0, 0.0), demihull_offset: float = 0.0,
):
    Nx, Ny, Nz = dims
    N, NF = Nx * Ny * Nz, Nx * Ny
    b_pool, b_slots, b_coarse = brick["pool_f64"], brick["slots"], brick["coarse_f64"]
    b_meta = pack_brick_meta(brick, cg)
    b_meta[34] = float(demihull_offset)
    arrs = [
        grid_cells, fs_cells, np.zeros((NF, 2), dtype=np.float64),
        np.array([float(att0[0]), float(att0[1])], dtype=np.float64), x,
        np.array(wsig), A.ravel(), k_inv.ravel(), Vy.ravel(), Vyinv.ravel(), nu_m,
        np.array([h]), np.array([RHO]), np.array([GRAV]), np.array([u_frame]),
        np.array([upwind]), np.array([beta_mix]),
        np.array([mass]), np.array([awp]), np.array([il]),
        np.array([Nx, Ny, Nz]), np.array([pcg_tol]), np.array([pcg_max_it]),
        np.array([conv_tol]), np.array([conv_max_it]),
        np.array([w_z]), np.array([w_th]),
        np.asarray(transom_cfg, dtype=np.float64),
        np.asarray(visc_cfg, dtype=np.float64),
        b_pool, b_slots, b_coarse, b_meta,
    ]
    dim_map = dict(
        N=N, NX=Nx, NY=Ny, NF=NF,
        NX2=Nx * Nx, NY2=Ny * Ny, NXXY=Ny * Nx * Nx,
        P=len(b_pool), S=len(b_slots), C=len(b_coarse),
    )
    return arrs, dim_map


def test_surface_piercing_suite(runner: KernelRunner):
    print("\n================ TEST 5.1: SURFACE-PIERCING GEOMETRY STRESS SUITE ================")
    cases = [
        ("Sphere r=0.30 z=-0.10 15x10x8", bake_sphere_brick(0.30), (0.0, 0.0, -0.10),
         np.linspace(-2.0, 2.0, 15), np.linspace(-1.4, 1.4, 10), np.linspace(-1.0, 0.0, 8),
         1.0, 0.85, 0.60, (0.70, 0.50), True),
        ("Sphere r=0.30 z=-0.05 11x8x8", bake_sphere_brick(0.30), (0.0, 0.0, -0.05),
         np.linspace(-2.0, 2.0, 11), np.linspace(-1.4, 1.4, 8), np.linspace(-1.0, 0.0, 8),
         1.0, 0.85, 0.60, (0.70, 0.50), True),
        ("Sphere r=0.40 z=0.00  13x10x9", bake_sphere_brick(0.40), (0.0, 0.0, 0.00),
         np.linspace(-2.0, 2.0, 13), np.linspace(-1.4, 1.4, 10), np.linspace(-1.0, 0.0, 9),
         1.0, 0.85, 0.60, (0.70, 0.50), True),
        ("SP-Hull stretched 7x6x6", bake_surface_piercing_hull_brick(0.42, 0.31, 0.34), (0.017, 0.0, -0.013),
         np.array([-1.35, -0.80, -0.22, 0.0, 0.22, 0.75, 1.25]),
         np.array([-0.85, -0.35, -0.08, 0.08, 0.35, 0.85]),
         np.array([-1.0, -0.68, -0.42, -0.22, -0.09, 0.0]),
         0.80, 0.65, 0.35, (0.70,), True),
    ]

    for label, br, cg, x, y, sig, h, U, eps_scale, betas, require_steady in cases:
        Nx, Ny, Nz = len(x), len(y), len(sig)
        N = Nx * Ny * Nz
        nu = relaxation_coeff(x, y, nu_max=4.0, xmin=0.55, xmax=0.45, ymin=0.0, ymax=0.0)
        wx1, wx4, wy1, wy4, wsig, A, k_inv, Vy, Vyinv, nu_m, sW = build_kelvin_for_shift3d(
            x, y, sig, h, nu, U, upwind=1.0, grav=GRAV,
        )
        grid_cells = pack_hwg_grid_cells(x, y, sig, h, eps_scale=eps_scale)
        fs_cells = pack_hwg_fs_cells(x, y, sW, nu, wx1, wx4, wy1, wy4)

        # 1. Single-solve Laplace drag must succeed with zero faults on ALL surface-piercing cases
        lap_arrs, lap_dims = make_laplace_args(
            grid_cells, np.zeros(N), np.zeros(N), h, U, (Nx, Ny, Nz), 1e-11, 400, 0.0, 0.0, br, cg,
        )
        j_lap, lap_ms, _, flt_lap = runner.run("hw_grad_laplace_drag_f64", lap_arrs, lap_dims)
        val_lap = float(j_lap[0])
        assert flt_lap == 0 and math.isfinite(val_lap), f"{label}: laplace failed flt=0x{flt_lap:x} val={val_lap}"

        # 2. Nonlinear steady wave drag
        conv_ok = False
        val_st = float("nan")
        st_ms = 0.0
        used_beta = betas[0]
        last_flt = 0
        for bt in betas:
            used_beta = bt
            st_arrs, st_dims = make_steady_args(
                grid_cells, fs_cells, x, wsig, A, k_inv, Vy, Vyinv, nu_m,
                h, U, 1.0, bt, (Nx, Ny, Nz), 1e-10, 400, 1e-8, 300, 0.0, 0.0, br, cg,
            )
            try:
                j_st, st_ms, _, flt_st = runner.run(
                    "hw_grad_steady_wave_drag_f64", st_arrs, st_dims, allow_noconverge=True,
                )
            except RuntimeError as exc:
                last_flt = 0x14 if "0x14" in str(exc) else 0x10
                continue
            last_flt = flt_st
            val_st = float(j_st[0])
            if flt_st == 0 and math.isfinite(val_st):
                conv_ok = True
                break

        status = f"CONVERGED (beta={used_beta}, R={val_st:+.4f} N, {st_ms:.1f} ms)" if conv_ok else f"FAILED (flt=0x{last_flt:x})"
        print(f"  {label:30s} | laplace={val_lap:+.6f} N ({lap_ms:5.2f} ms) | steady: {status}")
        if require_steady:
            assert conv_ok, f"{label}: steady failed to converge (flt=0x{last_flt:x})"

    print("  -> Test 5.1 PASSED (all 4 surface-piercing Laplace & Anderson steady solves converged)")


def _make_face_aligned_wigley_grid(dx_c: float, dy_c: float, nz_m1: int):
    # Fore-aft and port-starboard symmetric core (`x = +-(0.5 + k)*dx_c`, `y = +-(0.5 + k)*dy_c`)
    # so when `1.0 / dx_c` is an integer (`62.5mm`, `50mm`, `40mm`), BOTH `x = +-1.0` and `y = 0` are exact cell faces!
    n_x_half = int(math.ceil(1.2 / dx_c))
    x_pos = (0.5 + np.arange(n_x_half, dtype=np.float64)) * dx_c
    xc_core = np.concatenate([-x_pos[::-1], x_pos])
    left, cur, step = [], float(xc_core[0]), dx_c * 1.12
    while cur - step > -3.6 + 0.5 * step:
        cur -= step
        left.append(cur)
        step *= 1.12
    left.append(-3.6)
    left.reverse()
    right, cur, step = [], float(xc_core[-1]), dx_c * 1.12
    while cur + step < 2.6 - 0.5 * step:
        cur += step
        right.append(cur)
        step *= 1.12
    right.append(2.6)
    x_c = np.concatenate([left, xc_core, right])

    y_pos = [0.5 * dy_c]
    while y_pos[-1] + dy_c <= 0.25:
        y_pos.append(y_pos[-1] + dy_c)
    step = dy_c * 1.18
    while y_pos[-1] + step < 1.8 - 0.5 * step:
        y_pos.append(y_pos[-1] + step)
        step *= 1.18
    y_pos.append(1.8)
    y_c = np.concatenate([-np.array(y_pos[::-1]), np.array(y_pos)])
    sig_c = sigma_nodes_stretched(nz_m1, 1.15)
    return x_c, y_c, sig_c


def test_wigley_and_pr99_comparison(runner: KernelRunner, compare_pr99: bool = False, full_sweep: bool = False):
    print("\n================ TEST 5.2: SURFACE-PIERCING WIGLEY HULL & GRID REFINEMENT VS PR #99 ================")
    brick_w = bake_wigley_brick()
    cg = (0.0, 0.0, 0.0)
    fn = 0.30
    U = fn * math.sqrt(GRAV * 2.0)
    h_c = 0.80

    # Multi-grid face-aligned symmetric Wigley refinement check (fast 62.5x50mm in default CI;
    # 50x40mm + 40x30mm + PR #99 head-to-head with --compare-pr99 or --full-sweep)
    grid_specs = [
        ("62.5x50mm", 0.0625, 0.050, 9),
    ]
    if compare_pr99 or full_sweep:
        grid_specs.append(("50x40mm", 0.050, 0.040, 11))
    if compare_pr99:
        grid_specs.append(("40x30mm", 0.040, 0.030, 12))

    lib = None
    mdir_ctx = None
    if compare_pr99:
        from validate_hullwave_steady import (
            MetalSteadySolver,
            build_metal_steady_lib,
            solve_steady_anderson,
        )
        mdir_ctx = tempfile.TemporaryDirectory(prefix="cmp_pr99_")
        try:
            lib = build_metal_steady_lib(runner.lam_bin, mdir_ctx.name)
        except RuntimeError as exc:
            if "hw_steady_init" in str(exc) or "Metal" in str(exc):
                print(f"    (PR #99 Metal comparison skipped: {exc})")
                lib = None
            else:
                raise

    try:
        for idx_g, (glabel, dx_c, dy_c, nz_m1) in enumerate(grid_specs):
            x_c, y_c, sig_c = _make_face_aligned_wigley_grid(dx_c, dy_c, nz_m1)
            ncx, ncy, ncz = len(x_c), len(y_c), len(sig_c)
            nc_tot = ncx * ncy * ncz
            nu_c = relaxation_coeff(x_c, y_c, nu_max=4.0, xmin=1.2, xmax=1.2, ymin=0.6, ymax=0.6)
            xc2, yc2 = np.meshgrid(x_c, y_c, indexing="ij")
            dry_c = int(np.sum((np.abs(xc2) <= 1.0) & (np.abs(yc2) <= 0.10 * (1.0 - xc2 ** 2))))
            wx1c, wx4c, wy1c, wy4c, wsigc, Ac, k_invc, Vyc, Vyinvc, nu_mc, sWc = build_kelvin_for_shift3d(
                x_c, y_c, sig_c, h_c, nu_c, U, upwind=1.0, grav=GRAV,
            )
            fc_c = pack_hwg_fs_cells(x_c, y_c, sWc, nu_c, wx1c, wx4c, wy1c, wy4c)

            # d'Alembert check (eta=0 symmetric hull -> R_laplace == 0) on the first grid
            if idx_g == 0:
                gc_lap = pack_hwg_grid_cells(x_c, y_c, sig_c, h_c, eps_scale=0.25)
                lap_arrs, lap_dims = make_laplace_args(
                    gc_lap, np.zeros(nc_tot), np.zeros(nc_tot), h_c, U, (ncx, ncy, ncz),
                    1e-10, 4000, 0.0, 0.0, brick_w, cg,
                )
                j_lap, lap_ms, _, flt_lap = runner.run("hw_grad_laplace_drag_f64", lap_arrs, lap_dims)
                r_lap = float(j_lap[0])
                assert flt_lap == 0 and abs(r_lap) < 1e-3, f"d'Alembert check failed: R_lap={r_lap}, flt=0x{flt_lap:x}"
                print(f"  d'Alembert check ({glabel} {ncx}x{ncy}x{ncz}): R_laplace(eta=0) = {r_lap:+.6f} N ({lap_ms:.1f} ms)")

            r_pr99_c = None
            if lib is not None:
                solver = MetalSteadySolver(
                    lib, x_c, y_c, sig_c, h=h_c, U=U, nu=nu_c, brick=brick_w,
                    xG0=(0.0, 0.0, 0.0), upwind=1.0, rtol=1e-7, max_it=80,
                    use_cross=1, has_hull=True,
                )
                try:
                    res99 = solve_steady_anderson(solver, free_heave_pitch=False, maxiter=40, tol=1e-5, rtol=1e-4)
                finally:
                    solver.close()
                r_pr99_c = float(res99["R"])
                assert res99["converged"], f"PR #99 failed to converge on {glabel} ({ncx}x{ncy}x{ncz}): rms={res99['rms']:.2e}"
                print(
                    f"  Face-aligned Wigley {glabel} {ncx}x{ncy}x{ncz} (N={nc_tot}, dry_wp={dry_c}, Fn={fn:.2f}):\n"
                    f"    hullwave_steady (PR #99, 2x2 sub-quad + Anderson): R_steady = {r_pr99_c:+.4f} N "
                    f"(conv={res99['converged']}, iters={res99['iters']}, rms={res99['rms']:.2e})"
                )
            else:
                print(f"  Face-aligned Wigley {glabel} {ncx}x{ncy}x{ncz} (N={nc_tot}, dry_wp={dry_c}, Fn={fn:.2f}):")

            eps_list = (0.15, 0.25, 0.35) if compare_pr99 else (0.25,)
            for eps_s in eps_list:
                gc_c = pack_hwg_grid_cells(x_c, y_c, sig_c, h_c, eps_scale=eps_s)
                st_c_arrs, st_c_dims = make_steady_args(
                    gc_c, fc_c, x_c, wsigc, Ac, k_invc, Vyc, Vyinvc, nu_mc,
                    h_c, U, 1.0, 0.70, (ncx, ncy, ncz), 1e-7, 20000, 1e-6, 60, 0.0, 0.0, brick_w, cg,
                )
                j_c, st_c_ms, _, flt_c = runner.run("hw_grad_steady_wave_drag_f64", st_c_arrs, st_c_dims)
                r_grad_c = float(j_c[0])
                assert flt_c == 0, f"Anderson @grad failed to converge on {glabel} eps={eps_s}: flt=0x{flt_c:x}"
                assert math.isfinite(r_grad_c) and r_grad_c > 0.5, f"Invalid drag on {glabel} eps={eps_s}: {r_grad_c}"
                if r_pr99_c is not None:
                    rel_diff = (r_grad_c - r_pr99_c) / max(abs(r_pr99_c), 1e-12) * 100.0
                    print(
                        f"    hullwave_grad   (eps_scale={eps_s:.2f}): R_steady = {r_grad_c:+.4f} N "
                        f"({rel_diff:+6.1f}% vs PR #99, flt=0x{flt_c:x}, {st_c_ms:.1f} ms)"
                    )
                else:
                    print(
                        f"    hullwave_grad   (eps_scale={eps_s:.2f}): R_steady = {r_grad_c:+.4f} N "
                        f"(flt=0x{flt_c:x}, {st_c_ms:.1f} ms)"
                    )
    finally:
        if mdir_ctx is not None:
            mdir_ctx.cleanup()

    print("  -> Test 5.2 PASSED (surface-piercing Wigley d'Alembert == 0 & multi-grid Anderson convergence)")


def test_vjp_benchmark_and_fd_spotcheck(runner: KernelRunner):
    print("\n================ TEST 5.3: PRIMAL VS FULL .VJP TIMING & FD SPOT-CHECK ================")
    # Surface-piercing hull (7x6x6, N=252, NF=42: 6 dry waterplane nodes + 2 interior solid nodes)
    br_sp = bake_surface_piercing_hull_brick(0.42, 0.31, 0.34)
    cg_sp = (0.017, 0.0, -0.013)
    x_sp = np.array([-1.35, -0.80, -0.22, 0.0, 0.22, 0.75, 1.25], dtype=np.float64)
    y_sp = np.array([-0.85, -0.35, -0.08, 0.08, 0.35, 0.85], dtype=np.float64)
    sig_sp = np.array([-1.0, -0.68, -0.42, -0.22, -0.09, 0.0], dtype=np.float64)
    h_sp, u_sp = 0.80, 0.65
    Nx, Ny, Nz = len(x_sp), len(y_sp), len(sig_sp)
    N = Nx * Ny * Nz
    nu_sp = relaxation_coeff(x_sp, y_sp, nu_max=4.0, xmin=0.55, xmax=0.45, ymin=0.0, ymax=0.0)
    wx1, wx4, wy1, wy4, wsig, A, k_inv, Vy, Vyinv, nu_m, sW = build_kelvin_for_shift3d(
        x_sp, y_sp, sig_sp, h_sp, nu_sp, u_sp, upwind=1.0, grav=GRAV,
    )
    grid_sp = pack_hwg_grid_cells(x_sp, y_sp, sig_sp, h_sp, eps_scale=0.35)
    fs_sp = pack_hwg_fs_cells(x_sp, y_sp, sW, nu_sp, wx1, wx4, wy1, wy4)

    X2, Y2 = np.meshgrid(x_sp, y_sp, indexing="ij")
    eta3 = np.repeat((0.012 * np.cos(2.0 * X2) * np.cos(1.5 * Y2)).ravel(), Nz)
    phiS3 = np.repeat((0.025 * np.sin(2.0 * X2) * np.cos(1.5 * Y2)).ravel(), Nz)

    # 1. Laplace primal vs .vjp
    lap_arrs, lap_dims = make_laplace_args(
        grid_sp, eta3, phiS3, h_sp, u_sp, (Nx, Ny, Nz), 1e-13, 300, 0.15, 0.25, br_sp, cg_sp,
    )
    # Warmup + timed reps
    runner.run("hw_grad_laplace_drag_f64", lap_arrs, lap_dims, reps=2)
    runner.run("hw_grad_laplace_drag_f64.vjp", lap_arrs + [np.array([1.0])], lap_dims, reps=2)
    _, lap_p_ms, _, _ = runner.run("hw_grad_laplace_drag_f64", lap_arrs, lap_dims, reps=10)
    _, lap_v_ms, _, _ = runner.run("hw_grad_laplace_drag_f64.vjp", lap_arrs + [np.array([1.0])], lap_dims, reps=10)
    lap_ratio = lap_v_ms / max(lap_p_ms, 1e-9)
    print(f"  hw_grad_laplace_drag_f64     (SP 7x6x6): primal={lap_p_ms:7.3f} ms, vjp={lap_v_ms:7.3f} ms, ratio={lap_ratio:.2f}x")

    # 2. Steady primal vs .vjp
    st_arrs, st_dims = make_steady_args(
        grid_sp, fs_sp, x_sp, wsig, A, k_inv, Vy, Vyinv, nu_m,
        h_sp, u_sp, 1.0, 0.45, (Nx, Ny, Nz), 1e-13, 300, 1e-12, 150, 0.15, 0.25, br_sp, cg_sp,
    )
    runner.run("hw_grad_steady_wave_drag_f64", st_arrs, st_dims, reps=1)
    vjp_out, _, _, _ = runner.run("hw_grad_steady_wave_drag_f64.vjp", st_arrs + [np.array([1.0])], st_dims, reps=1)
    _, st_p_ms, _, _ = runner.run("hw_grad_steady_wave_drag_f64", st_arrs, st_dims, reps=5)
    _, st_v_ms, _, _ = runner.run("hw_grad_steady_wave_drag_f64.vjp", st_arrs + [np.array([1.0])], st_dims, reps=5)
    st_ratio = st_v_ms / max(st_p_ms, 1e-9)
    print(f"  hw_grad_steady_wave_drag_f64 (SP 7x6x6): primal={st_p_ms:7.3f} ms, vjp={st_v_ms:7.3f} ms, ratio={st_ratio:.2f}x")

    # 3. Spot-check dJ/d(cg.x) and dJ/d(cg.z) from the tail of vjp_out (SdfPose is the last output: 11 f64s)
    d_pose = vjp_out[-11:]
    eps_fd = 1e-6
    for idx_c, cname in ((0, "cg.x"), (2, "cg.z")):
        cg_p = list(cg_sp); cg_p[idx_c] += eps_fd
        cg_m = list(cg_sp); cg_m[idx_c] -= eps_fd
        a_p, _ = make_steady_args(
            grid_sp, fs_sp, x_sp, wsig, A, k_inv, Vy, Vyinv, nu_m,
            h_sp, u_sp, 1.0, 0.45, (Nx, Ny, Nz), 1e-13, 300, 1e-12, 150, 0.15, 0.25, br_sp, tuple(cg_p),
        )
        a_m, _ = make_steady_args(
            grid_sp, fs_sp, x_sp, wsig, A, k_inv, Vy, Vyinv, nu_m,
            h_sp, u_sp, 1.0, 0.45, (Nx, Ny, Nz), 1e-13, 300, 1e-12, 150, 0.15, 0.25, br_sp, tuple(cg_m),
        )
        jp, _, _, _ = runner.run("hw_grad_steady_wave_drag_f64", a_p, st_dims)
        jm, _, _, _ = runner.run("hw_grad_steady_wave_drag_f64", a_m, st_dims)
        g_fd = (float(jp[0]) - float(jm[0])) / (2.0 * eps_fd)
        g_ad = float(d_pose[idx_c])
        rel = abs(g_ad - g_fd) / max(abs(g_fd), 1e-12)
        print(f"  FD check dJ/d({cname}): ad={g_ad:+.10e}, fd={g_fd:+.10e}, rel_err={rel:.2e}")
        assert rel < 1e-4, f"dJ/d({cname}) mismatch: rel={rel:.2e}"

    print(f"  SP 7x6x6 implicit-adjoint VJP ratio: {st_ratio:.2f}x primal (pose FD rel_err < 1e-4)")

    # 4. Realistic-grid pose FD spot-check on 62.5x50mm Wigley (65x32x10, N=20,800, tight tolerances)
    # Use cg = (0.007, 0.0, -0.003) safely away from both waterline cell flips and the h_fine=0.01
    # C1 quadratic B-spline knot at 0.005 so central FD cleanly matches exact AD.
    brick_w = bake_wigley_brick()
    x_w, y_w, sig_w = _make_face_aligned_wigley_grid(0.0625, 0.050, 9)
    nwx, nwy, nwz = len(x_w), len(y_w), len(sig_w)
    h_w = 0.80
    u_w = 0.30 * math.sqrt(GRAV * 2.0)
    cg_w = (0.007, 0.0, -0.003)
    nu_w = relaxation_coeff(x_w, y_w, nu_max=4.0, xmin=1.2, xmax=1.2, ymin=0.6, ymax=0.6)
    wx1w, wx4w, wy1w, wy4w, wsigw, Aw, k_invw, Vyw, Vyinvw, nu_mw, sWw = build_kelvin_for_shift3d(
        x_w, y_w, sig_w, h_w, nu_w, u_w, upwind=1.0, grav=GRAV,
    )
    gc_w = pack_hwg_grid_cells(x_w, y_w, sig_w, h_w, eps_scale=0.25)
    fc_w = pack_hwg_fs_cells(x_w, y_w, sWw, nu_w, wx1w, wx4w, wy1w, wy4w)
    w_arrs, w_dims = make_steady_args(
        gc_w, fc_w, x_w, wsigw, Aw, k_invw, Vyw, Vyinvw, nu_mw,
        h_w, u_w, 1.0, 0.70, (nwx, nwy, nwz), 1e-10, 20000, 1e-9, 60, 0.0, 0.0, brick_w, cg_w,
    )
    _, w_p_ms, _, flt_wp = runner.run("hw_grad_steady_wave_drag_f64", w_arrs, w_dims)
    w_vjp_out, w_v_ms, _, flt_wv = runner.run("hw_grad_steady_wave_drag_f64.vjp", w_arrs + [np.array([1.0])], w_dims)
    assert flt_wp == 0 and flt_wv == 0, f"Wigley 62.5x50mm VJP faulted: primal=0x{flt_wp:x}, vjp=0x{flt_wv:x}"
    w_ratio = w_v_ms / max(w_p_ms, 1e-9)
    print(f"  hw_grad_steady_wave_drag_f64 (Wigley {nwx}x{nwy}x{nwz}): primal={w_p_ms:7.1f} ms, vjp={w_v_ms:7.1f} ms, ratio={w_ratio:.2f}x")
    d_pose_w = w_vjp_out[-11:]
    eps_w = 1e-6
    for idx_c, cname in ((0, "cg.x"), (2, "cg.z")):
        cg_p = list(cg_w); cg_p[idx_c] += eps_w
        cg_m = list(cg_w); cg_m[idx_c] -= eps_w
        a_p, _ = make_steady_args(
            gc_w, fc_w, x_w, wsigw, Aw, k_invw, Vyw, Vyinvw, nu_mw,
            h_w, u_w, 1.0, 0.70, (nwx, nwy, nwz), 1e-10, 20000, 1e-9, 60, 0.0, 0.0, brick_w, tuple(cg_p),
        )
        a_m, _ = make_steady_args(
            gc_w, fc_w, x_w, wsigw, Aw, k_invw, Vyw, Vyinvw, nu_mw,
            h_w, u_w, 1.0, 0.70, (nwx, nwy, nwz), 1e-10, 20000, 1e-9, 60, 0.0, 0.0, brick_w, tuple(cg_m),
        )
        jp, _, _, fp = runner.run("hw_grad_steady_wave_drag_f64", a_p, w_dims)
        jm, _, _, fm = runner.run("hw_grad_steady_wave_drag_f64", a_m, w_dims)
        assert fp == 0 and fm == 0, f"Wigley FD perturb faulted on {cname}"
        g_fd = (float(jp[0]) - float(jm[0])) / (2.0 * eps_w)
        g_ad = float(d_pose_w[idx_c])
        rel = abs(g_ad - g_fd) / max(abs(g_fd), 1e-12)
        print(f"  Wigley {nwx}x{nwy}x{nwz} FD check dJ/d({cname}): ad={g_ad:+.6e}, fd={g_fd:+.6e}, rel_err={rel:.2e}")
        assert rel < 1e-3, f"Wigley dJ/d({cname}) mismatch: rel={rel:.2e}"

    print("  -> Test 5.3 PASSED (SP 7x6x6 & Wigley 65x32x10 pose FD spot-checks passed)")


def test_waterline_cell_flip_sweep(runner: KernelRunner, full_sweep: bool = False):
    print("\n================ TEST 5.4: WATERLINE CELL-FLIP CONTINUITY & FTC GRADIENT SWEEP ================")
    brick_w = bake_wigley_brick()
    x_w, y_w, sig_w = _make_face_aligned_wigley_grid(0.0625, 0.050, 9)
    nwx, nwy, nwz = len(x_w), len(y_w), len(sig_w)
    h_w = 0.80
    u_w = 0.30 * math.sqrt(GRAV * 2.0)
    nu_w = relaxation_coeff(x_w, y_w, nu_max=4.0, xmin=1.2, xmax=1.2, ymin=0.6, ymax=0.6)
    wx1w, wx4w, wy1w, wy4w, wsigw, Aw, k_invw, Vyw, Vyinvw, nu_mw, sWw = build_kelvin_for_shift3d(
        x_w, y_w, sig_w, h_w, nu_w, u_w, upwind=1.0, grav=GRAV,
    )
    gc_w = pack_hwg_grid_cells(x_w, y_w, sig_w, h_w, eps_scale=0.25)
    fc_w = pack_hwg_fs_cells(x_w, y_w, sWw, nu_w, wx1w, wx4w, wy1w, wy4w)

    def eval_drag(cg, pcg_tol: float = 1e-9, conv_tol: float = 1e-8):
        arrs, dims = make_steady_args(
            gc_w, fc_w, x_w, wsigw, Aw, k_invw, Vyw, Vyinvw, nu_mw,
            h_w, u_w, 1.0, 0.70, (nwx, nwy, nwz), pcg_tol, 20000, conv_tol, 80, 0.0, 0.0, brick_w, cg,
        )
        j_out, _, _, fp = runner.run("hw_grad_steady_wave_drag_f64", arrs, dims)
        assert fp == 0, f"Cell-flip primal faulted at cg={cg}: primal=0x{fp:x}"
        return float(j_out[0]), arrs, dims

    def eval_drag_and_grad(cg, pcg_tol: float = 1e-10, conv_tol: float = 1e-9):
        j_val, arrs, dims = eval_drag(cg, pcg_tol=pcg_tol, conv_tol=conv_tol)
        v_out, _, _, fv = runner.run("hw_grad_steady_wave_drag_f64.vjp", arrs + [np.array([1.0])], dims)
        assert fv == 0, f"Cell-flip VJP faulted at cg={cg}: vjp=0x{fv:x}"
        return j_val, v_out[-11:]

    # 1. Micro-bracket across the former +27% waterline cell-flip boundary (22.14619 -> 22.14624 mm, 0.05 um)
    r_lo, g_lo = eval_drag_and_grad((0.02214619, 0.0, 0.0), pcg_tol=1e-10, conv_tol=1e-9)
    r_hi, _, _ = eval_drag((0.02214624, 0.0, 0.0), pcg_tol=1e-10, conv_tol=1e-9)
    dr_micro = r_hi - r_lo
    pred_micro = float(g_lo[0]) * (0.02214624 - 0.02214619)
    print(
        f"  Micro-bracket cg.x = 22.14619 -> 22.14624 mm (0.05 um): "
        f"R = {r_lo:.6f} -> {r_hi:.6f} N (dR={dr_micro:+.3e} N, vjp_pred={pred_micro:+.3e} N)"
    )
    assert abs(dr_micro) < 1e-4, f"Discontinuous drag jump across waterline boundary: dR={dr_micro:+.3e} N"
    assert abs(dr_micro - pred_micro) < 1e-6, f"Waterline micro-bracket VJP mismatch: dR={dr_micro:+.3e}, pred={pred_micro:+.3e}"

    # 2. Micro-bracket across the former 0.2% cross-term step (cg.x = 18.4375 -> 18.4625 mm, 25 um)
    rx1, _, _ = eval_drag((0.0184375, 0.0, 0.0), pcg_tol=1e-9, conv_tol=1e-8)
    rx2, _, _ = eval_drag((0.0184625, 0.0, 0.0), pcg_tol=1e-9, conv_tol=1e-8)
    dr_xstep = rx2 - rx1
    if full_sweep:
        _, gx_mid = eval_drag_and_grad((0.0184500, 0.0, 0.0), pcg_tol=1e-10, conv_tol=1e-9)
        pred_xstep = float(gx_mid[0]) * (0.0184625 - 0.0184375)
        print(
            f"  Micro-bracket cg.x = 18.4375 -> 18.4625 mm (25 um): "
            f"R = {rx1:.6f} -> {rx2:.6f} N (dR={dr_xstep:+.3e} N, vjp_pred={pred_xstep:+.3e} N)"
        )
        assert abs(dr_xstep - pred_xstep) < 1e-4, f"Cross-term micro-step regression: dR={dr_xstep:+.3e}, pred={pred_xstep:+.3e}"
    else:
        print(f"  Micro-bracket cg.x = 18.4375 -> 18.4625 mm (25 um): R = {rx1:.6f} -> {rx2:.6f} N (dR={dr_xstep:+.3e} N)")
        assert abs(dr_xstep) < 5e-4, f"Cross-term micro-step regression: dR={dr_xstep:+.3e} N"

    # 3. Micro-bracket across the former 0.2% force-FD denominator cliff (cg.z = -0.74895 -> -0.74880 mm, 0.15 um)
    rz1, _, _ = eval_drag((0.0, 0.0, -0.00074895), pcg_tol=1e-9, conv_tol=1e-8)
    rz2, _, _ = eval_drag((0.0, 0.0, -0.00074880), pcg_tol=1e-9, conv_tol=1e-8)
    dr_zstep = rz2 - rz1
    if full_sweep:
        _, gz1 = eval_drag_and_grad((0.0, 0.0, -0.00074895), pcg_tol=1e-10, conv_tol=1e-9)
        pred_zstep = float(gz1[2]) * (-0.00074880 - (-0.00074895))
        print(
            f"  Micro-bracket cg.z = -0.74895 -> -0.74880 mm (0.15 um): "
            f"R = {rz1:.6f} -> {rz2:.6f} N (dR={dr_zstep:+.3e} N, vjp_pred={pred_zstep:+.3e} N)"
        )
        assert abs(dr_zstep - pred_zstep) < 1e-6, f"cg.z micro-bracket VJP mismatch: dR={dr_zstep:+.3e}, pred={pred_zstep:+.3e}"
    else:
        print(f"  Micro-bracket cg.z = -0.74895 -> -0.74880 mm (0.15 um): R = {rz1:.6f} -> {rz2:.6f} N (dR={dr_zstep:+.3e} N)")
    assert abs(dr_zstep) < 1e-4, f"Force-FD cg.z step regression: dR={dr_zstep:+.3e} N"

    # 4. Regression check at cg.y = 16.0 mm (previously fault=0x10)
    if full_sweep:
        ry16, gy16 = eval_drag_and_grad((0.0, 0.016, 0.0), pcg_tol=1e-10, conv_tol=1e-9)
        eps_y = 1e-5
        ry16_p, _, _ = eval_drag((0.0, 0.016 + eps_y, 0.0), pcg_tol=1e-10, conv_tol=1e-9)
        ry16_m, _, _ = eval_drag((0.0, 0.016 - eps_y, 0.0), pcg_tol=1e-10, conv_tol=1e-9)
        fd_y16 = (ry16_p - ry16_m) / (2.0 * eps_y)
        ad_y16 = float(gy16[1])
        rel_y16 = abs(ad_y16 - fd_y16) / max(abs(fd_y16), 1e-12)
        print(
            f"  cg.y = 16.0 mm regression (flt=0x0): R = {ry16:.4f} N, "
            f"dJ/d(cg.y) ad={ad_y16:+.6e} vs fd={fd_y16:+.6e} (rel_err={rel_y16:.2e})"
        )
        assert rel_y16 < 1e-3, f"cg.y = 16.0 mm gradient mismatch: rel_err={rel_y16:.2e}"
    else:
        ry16, _, _ = eval_drag((0.0, 0.016, 0.0), pcg_tol=1e-9, conv_tol=1e-8)
        assert math.isfinite(ry16) and ry16 > 0.3, f"Unexpected cg.y = 16.0 mm drag: {ry16}"
        print(f"  cg.y = 16.0 mm regression (flt=0x0): R = {ry16:.4f} N")
        print("  (Full half-cell FTC sweeps skipped in default CI; pass --full-sweep to run 13-pt cg.x / 51-pt cg.y FTC sweeps)")
        print("  -> Test 5.4 PASSED (3 micro-brackets & cg.y = 16 mm regression verified)")
        return

    trapz_fn = np.trapezoid if hasattr(np, "trapezoid") else np.trapz

    # 5. Full half-cell cg.x sweep (0 -> 31.25 mm) with total & per-interval FTC check
    xs_mm = np.linspace(0.0, 31.25, 13)
    rx_vals, gx_vals = [], []
    for xmm in xs_mm:
        rv, gv = eval_drag_and_grad((float(xmm) * 1e-3, 0.0, 0.0))
        rx_vals.append(rv)
        gx_vals.append(float(gv[0]))
    rx_arr = np.array(rx_vals)
    gx_arr = np.array(gx_vals)
    xs_m = xs_mm * 1e-3
    int_gx = float(trapz_fn(gx_arr, xs_m))
    dj_x = float(rx_arr[-1] - rx_arr[0])
    ftc_err_x = abs(int_gx - dj_x)
    seg_err_x = np.abs(0.5 * (gx_arr[:-1] + gx_arr[1:]) * np.diff(xs_m) - np.diff(rx_arr))
    max_seg_x = float(np.max(seg_err_x))
    print(
        f"  cg.x sweep [0..31.25 mm] ({len(xs_mm)} pts, all flt=0x0): "
        f"R in [{rx_arr.min():.4f}, {rx_arr.max():.4f}] N, "
        f"dJ={dj_x:+.5f} N, int(dJ/dx)={int_gx:+.5f} N, |err|={ftc_err_x:.2e} N, max_seg={max_seg_x:.2e} N"
    )
    assert ftc_err_x < 5e-3 and max_seg_x < 5e-3, f"cg.x FTC inconsistency: |err|={ftc_err_x:.2e}, max_seg={max_seg_x:.2e}"

    # 6. Full half-cell cg.y sweep (0 -> 25 mm at 0.5 mm spacing, incl. 16 mm) with total & per-interval FTC check
    ys_mm = np.linspace(0.0, 25.0, 51)
    ry_vals, gy_vals = [], []
    for ymm in ys_mm:
        rv, gv = eval_drag_and_grad((0.0, float(ymm) * 1e-3, 0.0))
        ry_vals.append(rv)
        gy_vals.append(float(gv[1]))
    ry_arr = np.array(ry_vals)
    gy_arr = np.array(gy_vals)
    ys_m = ys_mm * 1e-3
    int_gy = float(trapz_fn(gy_arr, ys_m))
    dj_y = float(ry_arr[-1] - ry_arr[0])
    ftc_err_y = abs(int_gy - dj_y)
    seg_err_y = np.abs(0.5 * (gy_arr[:-1] + gy_arr[1:]) * np.diff(ys_m) - np.diff(ry_arr))
    max_seg_y = float(np.max(seg_err_y))
    print(
        f"  cg.y sweep [0..25.00 mm] ({len(ys_mm)} pts at 0.5 mm incl. 16mm, all flt=0x0): "
        f"R in [{ry_arr.min():.4f}, {ry_arr.max():.4f}] N, "
        f"dJ={dj_y:+.5f} N, int(dJ/dy)={int_gy:+.5f} N, |err|={ftc_err_y:.2e} N, max_seg={max_seg_y:.2e} N"
    )
    assert ftc_err_y < 5.0e-3 and max_seg_y < 5.0e-3, f"cg.y FTC inconsistency: |err|={ftc_err_y:.2e}, max_seg={max_seg_y:.2e}"
    print("  -> Test 5.4 PASSED (micro-brackets, cg.y = 16 mm, and per-interval FTC sweeps verified)")


def test_steady_2dof_and_shape_opt(runner: KernelRunner, runner_2dof: KernelRunner, compare_pr99: bool = False):
    print("\n================ TEST 5.5: 2-DOF FREE SINKAGE+TRIM EQUILIBRIUM, @GRAD & SHAPE OPT ================")
    # Part A: Coupled 2-DOF @grad timing & FD check on SP 7x6x6
    br_sp = bake_surface_piercing_hull_brick(0.42, 0.31, 0.34)
    cg_sp = (0.017, 0.013, -0.013)
    x_sp = np.array([-1.35, -0.80, -0.22, 0.0, 0.22, 0.75, 1.25], dtype=np.float64)
    y_sp = np.array([-0.85, -0.35, -0.08, 0.08, 0.35, 0.85], dtype=np.float64)
    sig_sp = np.array([-1.0, -0.68, -0.42, -0.22, -0.09, 0.0], dtype=np.float64)
    h_sp, u_sp = 0.80, 0.65
    Nx, Ny, Nz = len(x_sp), len(y_sp), len(sig_sp)
    N = Nx * Ny * Nz
    nu_sp = relaxation_coeff(x_sp, y_sp, nu_max=4.0, xmin=0.55, xmax=0.45, ymin=0.0, ymax=0.0)
    wx1, wx4, wy1, wy4, wsig, A, k_inv, Vy, Vyinv, nu_m, sW = build_kelvin_for_shift3d(
        x_sp, y_sp, sig_sp, h_sp, nu_sp, u_sp, upwind=1.0, grav=GRAV,
    )
    grid_sp = pack_hwg_grid_cells(x_sp, y_sp, sig_sp, h_sp, eps_scale=0.35)
    fs_sp = pack_hwg_fs_cells(x_sp, y_sp, sW, nu_sp, wx1, wx4, wy1, wy4)
    lap0, lap0_dims = make_laplace_args(
        grid_sp, np.zeros(N), np.zeros(N), h_sp, 0.0, (Nx, Ny, Nz), 1e-11, 300, 1.0, 0.0, br_sp, cg_sp,
    )
    j_fz0, _, _, _ = runner.run("hw_grad_laplace_drag_f64", lap0, lap0_dims)
    mass_sp = 1.02 * float(j_fz0[0]) / GRAV
    awp_sp = math.pi * 0.42 * 0.31
    il_sp = 0.25 * math.pi * (0.42 ** 3) * 0.31

    a2_sp, d2_sp = make_steady_2dof_args(
        grid_sp, fs_sp, x_sp, wsig, A, k_inv, Vy, Vyinv, nu_m,
        h_sp, u_sp, 1.0, 0.50, mass_sp, awp_sp, il_sp, (Nx, Ny, Nz),
        1e-11, 300, 1e-10, 150, 2.5, 1.5, br_sp, cg_sp,
    )
    j2_sp, p2_ms, _, flt_p2 = runner_2dof.run("hw_grad_steady_2dof_wave_drag_f64", a2_sp, d2_sp)
    v2_sp, v2_ms, _, flt_v2 = runner_2dof.run("hw_grad_steady_2dof_wave_drag_f64.vjp", a2_sp + [np.array([1.0])], d2_sp)
    assert flt_p2 == 0 and flt_v2 == 0, f"SP 2DOF faulted: primal=0x{flt_p2:x}, vjp=0x{flt_v2:x}"
    print(f"  hw_grad_steady_2dof_wave_drag_f64 (SP 7x6x6): J={float(j2_sp[0]):+.6f}, primal={p2_ms:.2f} ms, vjp={v2_ms:.2f} ms ({v2_ms / max(p2_ms, 1e-9):.2f}x)")

    # Spot-check dJ/d(pose.cg) from the tail of v2_sp (`SdfPose` is the last 11 f64s;
    # `mass` and all other active parameters are verified exhaustively in G4 `problems_grad_2dof.json`).
    d_pose_2 = v2_sp[-11:]
    eps_fd = 1e-6
    for idx_c, cname in ((0, "cg.x"), (2, "cg.z")):
        cg_p = list(cg_sp); cg_p[idx_c] += eps_fd
        cg_m = list(cg_sp); cg_m[idx_c] -= eps_fd
        ap, _ = make_steady_2dof_args(
            grid_sp, fs_sp, x_sp, wsig, A, k_inv, Vy, Vyinv, nu_m,
            h_sp, u_sp, 1.0, 0.50, mass_sp, awp_sp, il_sp, (Nx, Ny, Nz),
            1e-11, 300, 1e-10, 150, 2.5, 1.5, br_sp, tuple(cg_p),
        )
        am, _ = make_steady_2dof_args(
            grid_sp, fs_sp, x_sp, wsig, A, k_inv, Vy, Vyinv, nu_m,
            h_sp, u_sp, 1.0, 0.50, mass_sp, awp_sp, il_sp, (Nx, Ny, Nz),
            1e-11, 300, 1e-10, 150, 2.5, 1.5, br_sp, tuple(cg_m),
        )
        jp, _, _, _ = runner_2dof.run("hw_grad_steady_2dof_wave_drag_f64", ap, d2_sp)
        jm, _, _, _ = runner_2dof.run("hw_grad_steady_2dof_wave_drag_f64", am, d2_sp)
        g_fd = (float(jp[0]) - float(jm[0])) / (2.0 * eps_fd)
        g_ad = float(d_pose_2[idx_c])
        rel = abs(g_ad - g_fd) / max(abs(g_fd), 1e-12)
        print(f"  SP 2DOF FD check dJ/d({cname}): ad={g_ad:+.8e}, fd={g_fd:+.8e}, rel_err={rel:.2e}")
        assert rel < 1e-4, f"SP 2DOF dJ/d({cname}) mismatch: rel={rel:.2e}"

    # Part B: Wigley 62.5x50mm 2-DOF free sinkage + trim vs PR #99
    brick_w = bake_wigley_brick()
    x_w, y_w, sig_w = _make_face_aligned_wigley_grid(0.0625, 0.050, 9)
    nwx, nwy, nwz = len(x_w), len(y_w), len(sig_w)
    h_w = 0.80
    u_w = 0.30 * math.sqrt(GRAV * 2.0)
    nu_w = relaxation_coeff(x_w, y_w, nu_max=4.0, xmin=1.2, xmax=1.2, ymin=0.6, ymax=0.6)
    wx1w, wx4w, wy1w, wy4w, wsigw, Aw, k_invw, Vyw, Vyinvw, nu_mw, sWw = build_kelvin_for_shift3d(
        x_w, y_w, sig_w, h_w, nu_w, u_w, upwind=1.0, grav=GRAV,
    )
    gc_w = pack_hwg_grid_cells(x_w, y_w, sig_w, h_w, eps_scale=0.25)
    fc_w = pack_hwg_fs_cells(x_w, y_w, sWw, nu_w, wx1w, wx4w, wy1w, wy4w)

    # Analytic Wigley hydrostatics: L=2, B=0.2, T=0.125 -> V=22.222 L, Awp=0.2667 m^2, I_L=0.05333 m^4
    awp_w = 2.0 * 0.10 * (4.0 / 3.0)
    vol_w = awp_w * 0.125 * (2.0 / 3.0)
    mass_w = RHO * vol_w
    il_w = 2.0 * 0.10 * (2.0 / 3.0 - 2.0 / 5.0)

    def eval_wigley_2dof(br, cg=(0.0, 0.0, 0.0), w_z=0.0, w_th=0.0, pcg_tol=1e-8, conv_tol=1e-7):
        arrs, dims = make_steady_2dof_args(
            gc_w, fc_w, x_w, wsigw, Aw, k_invw, Vyw, Vyinvw, nu_mw,
            h_w, u_w, 1.0, 0.70, mass_w, awp_w, il_w, (nwx, nwy, nwz),
            pcg_tol, 20000, conv_tol, 80, w_z, w_th, br, cg,
        )
        out, ms, _, flt = runner_2dof.run("hw_grad_steady_2dof_wave_drag_f64", arrs, dims)
        assert flt == 0, f"Wigley 2DOF primal faulted: flt=0x{flt:x}"
        return float(out[0]), ms, arrs, dims

    r_2dof, ms_2dof, _, _ = eval_wigley_2dof(brick_w, w_z=0.0, w_th=0.0)
    rz_2dof, _, _, _ = eval_wigley_2dof(brick_w, w_z=1.0, w_th=0.0)
    rt_2dof, _, _, _ = eval_wigley_2dof(brick_w, w_z=0.0, w_th=1.0)
    z_eq_mm = (rz_2dof - r_2dof) * 1e3
    th_eq_deg = math.degrees(rt_2dof - r_2dof)
    print(f"  Wigley 62.5x50mm grad 2DOF: R={r_2dof:+.4f} N, z_eq={z_eq_mm:+.2f} mm, trim={th_eq_deg:+.3f} deg ({ms_2dof:.1f} ms)")
    assert 0.5 < r_2dof < 1.3 and -12.0 < z_eq_mm < -3.0 and abs(th_eq_deg) < 0.3, (
        f"Unexpected Wigley 2DOF equilibrium: R={r_2dof}, z={z_eq_mm} mm, th={th_eq_deg} deg"
    )

    if compare_pr99:
        from validate_hullwave_steady import (
            MetalSteadySolver,
            build_metal_steady_lib,
            solve_steady_anderson,
        )
        with tempfile.TemporaryDirectory(prefix="cmp_pr99_2dof_") as mdir:
            lib = build_metal_steady_lib(runner.lam_bin, mdir)
            solver = MetalSteadySolver(
                lib, x_w, y_w, sig_w, h=h_w, U=u_w, nu=nu_w, brick=brick_w,
                xG0=(0.0, 0.0, 0.0), upwind=1.0, rtol=1e-7, max_it=80,
                use_cross=1, has_hull=True,
            )
            try:
                res99 = solve_steady_anderson(
                    solver, free_heave_pitch=True, mass=mass_w, A_wp=awp_w, I_L=il_w,
                    maxiter=40, tol=1e-5, rtol=1e-4,
                )
            finally:
                solver.close()
        r99 = float(res99["R"])
        z99_mm = float(res99["z"]) * 1e3
        th99_deg = math.degrees(float(res99["pitch"]))
        rel_r = (r_2dof - r99) / max(abs(r99), 1e-12) * 100.0
        print(
            f"  Wigley 62.5x50mm PR99 2DOF: R={r99:+.4f} N, z_eq={z99_mm:+.2f} mm, trim={th99_deg:+.3f} deg "
            f"(grad vs PR99: dR={rel_r:+.1f}%, dz={z_eq_mm - z99_mm:+.2f} mm, dth={th_eq_deg - th99_deg:+.3f} deg)"
        )
        assert abs(rel_r) < 10.0 and abs(z_eq_mm - z99_mm) < 2.0 and abs(th_eq_deg - th99_deg) < 0.2

    # Part C: Constant-displacement 2-DOF @grad shape optimization demo!
    # Optimize a 2-parameter compactly-supported smooth hull-section morph applied directly to SDFBrick (`pool` & `coarse`):
    #   w(x) = max(0, 1 - x^2)^2   (C1-smoothly vanishes at bow/stern |x| >= 1 so hull length stays fixed at L=2m)
    #   phi(x,y,z) = phi_Wigley(x,y,z) + c0 * w(x) * (x^2 - 0.25) + c1 * w(x) * x
    # Because `mass_w` is held fixed and 2-DOF sinkage + trim adjust to exact hydrostatic equilibrium
    # (`Fz = mass_w * g, My = 0`) at every iterate, the optimizer genuinely reduces wave-making drag
    # at constant displacement using exact reverse-mode `@grad` through `pool` & `coarse`!
    def _shape_modes(xs):
        w = np.maximum(0.0, 1.0 - xs * xs) ** 2
        return w * (xs * xs - 0.25), w * xs

    def build_basis_arrays(br):
        bs = int(br["block_size"])
        eb = bs + 2
        nbx, nby, nbz = [int(v) for v in br["block_dims"]]
        ox = float(br["fine_origin"][0])
        hx = float(br["fine_spacing"][0])
        slots = br["slots"]
        n_pool = len(br["pool_f64"])
        b0_pool = np.zeros(n_pool, dtype=np.float64)
        b1_pool = np.zeros(n_pool, dtype=np.float64)
        lx = np.arange(eb, dtype=np.float64)
        blk_len = eb ** 3
        for bx in range(nbx):
            for by in range(nby):
                for bz in range(nbz):
                    slot = int(slots[(bx * nby + by) * nbz + bz])
                    if slot < 0:
                        continue
                    xs = ox + (bx * bs + lx - 1.0) * hx
                    m0, m1 = _shape_modes(xs)
                    base = slot * blk_len
                    b0_pool[base:base + blk_len] = np.broadcast_to(m0[:, None, None], (eb, eb, eb)).ravel()
                    b1_pool[base:base + blk_len] = np.broadcast_to(m1[:, None, None], (eb, eb, eb)).ravel()
        cnx, cny, cnz = [int(v) for v in br["coarse_dims"]]
        cox = float(br["coarse_origin"][0])
        chx = float(br["coarse_spacing"][0])
        cx = cox + (np.arange(cnx + 2, dtype=np.float64) - 1.0) * chx
        cm0, cm1 = _shape_modes(cx)
        b0_coarse = np.broadcast_to(cm0[:, None, None], (cnx + 2, cny + 2, cnz + 2)).ravel()
        b1_coarse = np.broadcast_to(cm1[:, None, None], (cnx + 2, cny + 2, cnz + 2)).ravel()
        return b0_pool, b1_pool, b0_coarse, b1_coarse

    b0_p, b1_p, b0_c, b1_c = build_basis_arrays(brick_w)
    p0_base = brick_w["pool_f64"].copy()
    c0_base = brick_w["coarse_f64"].copy()
    P_len = len(p0_base)
    C_len = len(c0_base)

    def make_morphed_brick(c_vec):
        br = dict(brick_w)
        br["pool_f64"] = p0_base + c_vec[0] * b0_p + c_vec[1] * b1_p
        br["coarse_f64"] = c0_base + c_vec[0] * b0_c + c_vec[1] * b1_c
        return br

    def eval_opt_val_and_grad(c_vec, pcg_tol=1e-9, conv_tol=1e-8):
        br = make_morphed_brick(c_vec)
        val, _, arrs, dims = eval_wigley_2dof(br, w_z=0.0, w_th=0.0, pcg_tol=pcg_tol, conv_tol=conv_tol)
        v_out, _, _, fv = runner_2dof.run("hw_grad_steady_2dof_wave_drag_f64.vjp", arrs + [np.array([1.0])], dims)
        assert fv == 0, f"Shape opt VJP faulted at c={c_vec}: flt=0x{fv:x}"
        # Tail of .vjp output for differentiable args:
        # [..., pool(P), coarse(C), brickGeom(13), pose(11)] (slots and brickDims are int -> non-diff)
        d_coarse = v_out[-(11 + 13 + C_len):-(11 + 13)]
        d_pool = v_out[-(11 + 13 + C_len + P_len):-(11 + 13 + C_len)]
        g0 = float(np.dot(d_pool, b0_p) + np.dot(d_coarse, b0_c))
        g1 = float(np.dot(d_pool, b1_p) + np.dot(d_coarse, b1_c))
        return val, np.array([g0, g1], dtype=np.float64)

    # First verify our pool+coarse chain-rule gradient against central FD at c = (0.005, -0.003)
    c_chk = np.array([0.005, -0.003], dtype=np.float64)
    _, g_chk = eval_opt_val_and_grad(c_chk, pcg_tol=1e-11, conv_tol=1e-10)
    eps_c = 1e-5
    for k, kname in ((0, "c_prismatic"), (1, "c_lcb")):
        cp = c_chk.copy(); cp[k] += eps_c
        cm = c_chk.copy(); cm[k] -= eps_c
        vp, _, _, _ = eval_wigley_2dof(make_morphed_brick(cp), pcg_tol=1e-11, conv_tol=1e-10)
        vm, _, _, _ = eval_wigley_2dof(make_morphed_brick(cm), pcg_tol=1e-11, conv_tol=1e-10)
        g_fd = (vp - vm) / (2.0 * eps_c)
        rel = abs(g_chk[k] - g_fd) / max(abs(g_fd), 1e-12)
        print(f"  2DOF SDF shape-grad FD check dR/d({kname}): ad={g_chk[k]:+.6e}, fd={g_fd:+.6e}, rel_err={rel:.2e}")
        assert rel < 1e-3, f"Shape grad dR/d({kname}) mismatch: rel={rel:.2e}"

    # Run 4-step backtracking steepest-descent minimization (bounded |c_k| <= 0.025 m, keeping hull smooth & valid)
    c_cur = np.array([0.0, 0.0], dtype=np.float64)
    r_cur, g_cur = eval_opt_val_and_grad(c_cur)
    r_init = r_cur
    print(f"  2DOF @grad shape opt iter 0: c=({c_cur[0]:+.4f}, {c_cur[1]:+.4f}) m, R={r_cur:.4f} N, |g|={np.linalg.norm(g_cur):.2f} N/m")
    step_scale = 0.006 / max(float(np.linalg.norm(g_cur)), 1e-12)
    for it in range(1, 5):
        alpha = step_scale
        accepted = False
        for _ in range(6):
            c_try = np.clip(c_cur - alpha * g_cur, -0.025, 0.025)
            r_try, _, _, _ = eval_wigley_2dof(make_morphed_brick(c_try), pcg_tol=1e-8, conv_tol=1e-7)
            if r_try < r_cur - 1e-5:
                c_cur = c_try
                r_cur, g_cur = eval_opt_val_and_grad(c_cur)
                accepted = True
                break
            alpha *= 0.5
        print(f"  2DOF @grad shape opt iter {it}: c=({c_cur[0]:+.4f}, {c_cur[1]:+.4f}) m, R={r_cur:.4f} N, |g|={np.linalg.norm(g_cur):.2f} N/m")
        if not accepted:
            break
    pct_drop = (r_cur - r_init) / max(abs(r_init), 1e-12) * 100.0
    print(f"  2DOF @grad constant-displacement shape optimization: R = {r_init:.4f} -> {r_cur:.4f} N ({pct_drop:+.1f}%)")
    assert 0.3 < r_cur < r_init - 0.02, f"Expected physical 2DOF drag reduction, got {r_init:.4f} -> {r_cur:.4f} N"
    if compare_pr99:
        br_opt = make_morphed_brick(c_cur)
        br_opt["pool_f32"] = br_opt["pool_f64"].astype(np.float32)
        br_opt["coarse_f32"] = br_opt["coarse_f64"].astype(np.float32)
        with tempfile.TemporaryDirectory(prefix="cmp_pr99_opt_") as mdir:
            lib = build_metal_steady_lib(runner.lam_bin, mdir)
            solver = MetalSteadySolver(
                lib, x_w, y_w, sig_w, h=h_w, U=u_w, nu=nu_w, brick=br_opt,
                xG0=(0.0, 0.0, 0.0), upwind=1.0, rtol=1e-7, max_it=80,
                use_cross=1, has_hull=True,
            )
            try:
                res_opt99 = solve_steady_anderson(
                    solver, free_heave_pitch=True, mass=mass_w, A_wp=awp_w, I_L=il_w,
                    maxiter=40, tol=1e-5, rtol=1e-4,
                )
            finally:
                solver.close()
        r99_opt = float(res_opt99["R"])
        pct99 = (r99_opt - r99) / max(abs(r99), 1e-12) * 100.0
        print(
            f"  Independent PR #99 verification of @grad-optimized hull: "
            f"R_PR99 = {r99:.4f} -> {r99_opt:.4f} N ({pct99:+.1f}%, z={res_opt99['z']*1e3:+.2f} mm, trim={math.degrees(res_opt99['pitch']):+.3f} deg)"
        )
        assert r99_opt < r99 - 0.01, f"PR #99 did not confirm drag reduction: {r99:.4f} -> {r99_opt:.4f} N"
    print("  -> Test 5.5 PASSED (2-DOF free-trim equilibrium, coupled @grad FD, and constant-displacement shape opt verified)")


def test_steady_2dof_transom_grad(runner: KernelRunner, runner_2dof: KernelRunner):
    print("\n================ TEST 5.6: 2-DOF WET-TO-DRY TRANSOM + ITTC-78 VISCOUS @GRAD ================")
    br_tr = bake_surface_piercing_hull_brick(0.42, 0.31, 0.34)
    cg_tr = (0.017, 0.013, -0.013)
    x_sp = np.array([-1.35, -0.80, -0.22, 0.0, 0.22, 0.75, 1.25], dtype=np.float64)
    y_sp = np.array([-0.85, -0.35, -0.08, 0.08, 0.35, 0.85], dtype=np.float64)
    sig_sp = np.array([-1.0, -0.68, -0.42, -0.22, -0.09, 0.0], dtype=np.float64)
    h_sp = 0.80
    Nx, Ny, Nz = len(x_sp), len(y_sp), len(sig_sp)
    N = Nx * Ny * Nz
    nu_sp = relaxation_coeff(x_sp, y_sp, nu_max=4.0, xmin=0.55, xmax=0.45, ymin=0.0, ymax=0.0)
    grid_sp = pack_hwg_grid_cells(x_sp, y_sp, sig_sp, h_sp, eps_scale=0.35)

    lap_arrs, lap_dims = make_laplace_args(
        grid_sp, np.zeros(N), np.zeros(N), h_sp, 0.0, (Nx, Ny, Nz), 1e-11, 300, 1.0, 0.0, br_tr, cg_tr,
    )
    fz0, _, _, _ = runner.run("hw_grad_laplace_drag_f64", lap_arrs, lap_dims)
    mass_tr = 1.02 * float(fz0[0]) / GRAV
    awp_tr = math.pi * 0.42 * 0.31
    il_tr = 0.25 * math.pi * (0.42 ** 3) * 0.31

    u_tr = 0.65
    wx1, wx4, wy1, wy4, wsig, A, k_inv, Vy, Vyinv, nu_m, sW = build_kelvin_for_shift3d(
        x_sp, y_sp, sig_sp, h_sp, nu_sp, u_tr, upwind=1.0, grav=GRAV,
    )
    fs_tr = pack_hwg_fs_cells(x_sp, y_sp, sW, nu_sp, wx1, wx4, wy1, wy4)
    tr_cfg = np.array([-0.15, 0.22, 0.14], dtype=np.float64)
    vs_cfg = np.array([1.15, 0.84, 1.004], dtype=np.float64)

    arrs, dims = make_steady_2dof_transom_args(
        grid_sp, fs_tr, x_sp, wsig, A, k_inv, Vy, Vyinv, nu_m,
        h_sp, u_tr, 1.0, 0.50, mass_tr, awp_tr, il_tr, (Nx, Ny, Nz),
        1e-13, 300, 1e-12, 150, 0.0, 0.0, tr_cfg, vs_cfg, br_tr, cg_tr,
    )
    j_tot, p_ms, _, flt = runner_2dof.run("hw_grad_steady_2dof_transom_drag_f64", arrs, dims)
    assert flt == 0, f"Transom 2DOF primal faulted: flt=0x{flt:x}"

    # Verify wet-transom base drag (cBase > 0) and ITTC-78 friction (1+k > 0) strictly increase positive drag
    arrs_inv, _ = make_steady_2dof_transom_args(
        grid_sp, fs_tr, x_sp, wsig, A, k_inv, Vy, Vyinv, nu_m,
        h_sp, u_tr, 1.0, 0.50, mass_tr, awp_tr, il_tr, (Nx, Ny, Nz),
        1e-13, 300, 1e-12, 150, 0.0, 0.0, np.array([-0.15, 0.22, 0.0]), np.array([0.0, 0.84, 1.004]), br_tr, cg_tr,
    )
    j_inv, _, _, _ = runner_2dof.run("hw_grad_steady_2dof_transom_drag_f64", arrs_inv, dims)
    assert float(j_tot[0]) > float(j_inv[0]) + 0.05, f"Expected base suction + friction drag rise: {j_inv[0]} -> {j_tot[0]}"

    vjp_out, v_ms, _, fv = runner_2dof.run("hw_grad_steady_2dof_transom_drag_f64.vjp", arrs + [np.array([1.0])], dims)
    assert fv == 0, f"Transom 2DOF VJP faulted: flt=0x{fv:x}"
    P_len = len(br_tr["pool_f64"])
    C_len = len(br_tr["coarse_f64"])
    # Tail of Grad: [..., transomCfg(3), viscCfg(3), pool(P), coarse(C), brickGeom(13), pose(11)]
    tail_off = 11 + 13 + C_len + P_len
    d_visc = vjp_out[-(tail_off + 3):-tail_off]
    d_tr = vjp_out[-(tail_off + 6):-(tail_off + 3)]
    d_pose = vjp_out[-11:]

    eps_fd = 1e-6
    checks = []
    # 1. dJ/d(cBase) (transomCfg.z)
    tp, tm = tr_cfg.copy(), tr_cfg.copy()
    tp[2] += eps_fd; tm[2] -= eps_fd
    ap, _ = make_steady_2dof_transom_args(grid_sp, fs_tr, x_sp, wsig, A, k_inv, Vy, Vyinv, nu_m, h_sp, u_tr, 1.0, 0.50, mass_tr, awp_tr, il_tr, (Nx, Ny, Nz), 1e-13, 300, 1e-12, 150, 0.0, 0.0, tp, vs_cfg, br_tr, cg_tr)
    am, _ = make_steady_2dof_transom_args(grid_sp, fs_tr, x_sp, wsig, A, k_inv, Vy, Vyinv, nu_m, h_sp, u_tr, 1.0, 0.50, mass_tr, awp_tr, il_tr, (Nx, Ny, Nz), 1e-13, 300, 1e-12, 150, 0.0, 0.0, tm, vs_cfg, br_tr, cg_tr)
    jp, _, _, _ = runner_2dof.run("hw_grad_steady_2dof_transom_drag_f64", ap, dims)
    jm, _, _, _ = runner_2dof.run("hw_grad_steady_2dof_transom_drag_f64", am, dims)
    checks.append(("transomCfg.cBase", float(d_tr[2]), (float(jp[0]) - float(jm[0])) / (2 * eps_fd)))

    # 2. dJ/d(1+k) (viscCfg.x)
    vp, vm = vs_cfg.copy(), vs_cfg.copy()
    vp[0] += eps_fd; vm[0] -= eps_fd
    ap, _ = make_steady_2dof_transom_args(grid_sp, fs_tr, x_sp, wsig, A, k_inv, Vy, Vyinv, nu_m, h_sp, u_tr, 1.0, 0.50, mass_tr, awp_tr, il_tr, (Nx, Ny, Nz), 1e-13, 300, 1e-12, 150, 0.0, 0.0, tr_cfg, vp, br_tr, cg_tr)
    am, _ = make_steady_2dof_transom_args(grid_sp, fs_tr, x_sp, wsig, A, k_inv, Vy, Vyinv, nu_m, h_sp, u_tr, 1.0, 0.50, mass_tr, awp_tr, il_tr, (Nx, Ny, Nz), 1e-13, 300, 1e-12, 150, 0.0, 0.0, tr_cfg, vm, br_tr, cg_tr)
    jp, _, _, _ = runner_2dof.run("hw_grad_steady_2dof_transom_drag_f64", ap, dims)
    jm, _, _, _ = runner_2dof.run("hw_grad_steady_2dof_transom_drag_f64", am, dims)
    checks.append(("viscCfg.k_form", float(d_visc[0]), (float(jp[0]) - float(jm[0])) / (2 * eps_fd)))

    # 3. dJ/d(cg.x) through coupled 2-DOF equilibrium + Fr_T(T_eff)
    cp, cm = list(cg_tr), list(cg_tr)
    cp[0] += eps_fd; cm[0] -= eps_fd
    ap, _ = make_steady_2dof_transom_args(grid_sp, fs_tr, x_sp, wsig, A, k_inv, Vy, Vyinv, nu_m, h_sp, u_tr, 1.0, 0.50, mass_tr, awp_tr, il_tr, (Nx, Ny, Nz), 1e-13, 300, 1e-12, 150, 0.0, 0.0, tr_cfg, vs_cfg, br_tr, tuple(cp))
    am, _ = make_steady_2dof_transom_args(grid_sp, fs_tr, x_sp, wsig, A, k_inv, Vy, Vyinv, nu_m, h_sp, u_tr, 1.0, 0.50, mass_tr, awp_tr, il_tr, (Nx, Ny, Nz), 1e-13, 300, 1e-12, 150, 0.0, 0.0, tr_cfg, vs_cfg, br_tr, tuple(cm))
    jp, _, _, _ = runner_2dof.run("hw_grad_steady_2dof_transom_drag_f64", ap, dims)
    jm, _, _, _ = runner_2dof.run("hw_grad_steady_2dof_transom_drag_f64", am, dims)
    checks.append(("pose.cg.x", float(d_pose[0]), (float(jp[0]) - float(jm[0])) / (2 * eps_fd)))

    # 4. Catamaran tunnel-spacing sensitivity dJ/d(pose.demihullOffset) through 2-DOF equilibrium + tunnel interference
    y_cat = np.array([-1.05, -0.64, -0.32, -0.11, 0.11, 0.32, 0.64, 1.05], dtype=np.float64)
    Ny_c = len(y_cat)
    N_c = Nx * Ny_c * Nz
    nu_cat = relaxation_coeff(x_sp, y_cat, nu_max=4.0, xmin=0.55, xmax=0.45, ymin=0.0, ymax=0.0)
    grid_cat = pack_hwg_grid_cells(x_sp, y_cat, sig_sp, h_sp, eps_scale=0.35)
    cg_cat = (0.017, 0.0, -0.013)
    demi_cat = 0.42
    lap_c, lap_cdims = make_laplace_args(
        grid_cat, np.zeros(N_c), np.zeros(N_c), h_sp, 0.0, (Nx, Ny_c, Nz), 1e-11, 300, 1.0, 0.0, br_tr, cg_cat,
    )
    lap_c[-1][34] = demi_cat
    fz_cat0, _, _, _ = runner.run("hw_grad_laplace_drag_f64", lap_c, lap_cdims)
    mass_cat = 1.02 * float(fz_cat0[0]) / GRAV
    wx1c, wx4c, wy1c, wy4c, wsigc, Ac, k_invc, Vyc, Vyinvc, nu_mc, sWc = build_kelvin_for_shift3d(
        x_sp, y_cat, sig_sp, h_sp, nu_cat, u_tr, upwind=1.0, grav=GRAV,
    )
    fs_cat = pack_hwg_fs_cells(x_sp, y_cat, sWc, nu_cat, wx1c, wx4c, wy1c, wy4c)
    vs_cat = np.array([1.35, 2.0 * 0.84, 1.004], dtype=np.float64)
    arrs_cat, dims_cat = make_steady_2dof_transom_args(
        grid_cat, fs_cat, x_sp, wsigc, Ac, k_invc, Vyc, Vyinvc, nu_mc,
        h_sp, u_tr, 1.0, 0.50, mass_cat, 2.0 * awp_tr, 2.0 * il_tr, (Nx, Ny_c, Nz),
        1e-13, 300, 1e-12, 150, 0.0, 0.0, tr_cfg, vs_cat, br_tr, cg_cat,
        demihull_offset=demi_cat,
    )
    j_cat, _, _, flt_c = runner_2dof.run("hw_grad_steady_2dof_transom_drag_f64", arrs_cat, dims_cat)
    vjp_cat, _, _, fv_c = runner_2dof.run("hw_grad_steady_2dof_transom_drag_f64.vjp", arrs_cat + [np.array([1.0])], dims_cat)
    assert flt_c == 0 and fv_c == 0, f"Catamaran transom 2DOF faulted: primal=0x{flt_c:x}, vjp=0x{fv_c:x}"
    ap_c, _ = make_steady_2dof_transom_args(
        grid_cat, fs_cat, x_sp, wsigc, Ac, k_invc, Vyc, Vyinvc, nu_mc,
        h_sp, u_tr, 1.0, 0.50, mass_cat, 2.0 * awp_tr, 2.0 * il_tr, (Nx, Ny_c, Nz),
        1e-13, 300, 1e-12, 150, 0.0, 0.0, tr_cfg, vs_cat, br_tr, cg_cat,
        demihull_offset=demi_cat + eps_fd,
    )
    am_c, _ = make_steady_2dof_transom_args(
        grid_cat, fs_cat, x_sp, wsigc, Ac, k_invc, Vyc, Vyinvc, nu_mc,
        h_sp, u_tr, 1.0, 0.50, mass_cat, 2.0 * awp_tr, 2.0 * il_tr, (Nx, Ny_c, Nz),
        1e-13, 300, 1e-12, 150, 0.0, 0.0, tr_cfg, vs_cat, br_tr, cg_cat,
        demihull_offset=demi_cat - eps_fd,
    )
    jp_c, _, _, _ = runner_2dof.run("hw_grad_steady_2dof_transom_drag_f64", ap_c, dims_cat)
    jm_c, _, _, _ = runner_2dof.run("hw_grad_steady_2dof_transom_drag_f64", am_c, dims_cat)
    checks.append(("pose.demiOffset", float(vjp_cat[-1]), (float(jp_c[0]) - float(jm_c[0])) / (2 * eps_fd)))

    for name, g_ad, g_fd in checks:
        rel = abs(g_ad - g_fd) / max(abs(g_fd), 1e-12)
        print(f"  FD check dJ/d({name:16s}): ad={g_ad:+.10e}, fd={g_fd:+.10e}, rel_err={rel:.2e}")
        assert abs(g_fd) > 1e-3, f"Expected non-trivial sensitivity on {name}, got fd={g_fd:.3e}"
        assert rel < 1e-5, f"Transom 2DOF grad mismatch on {name}: rel={rel:.2e}"
    print(f"  -> Test 5.6 PASSED (primal={p_ms:.2f} ms, vjp={v_ms:.2f} ms, R_inv={j_inv[0]:.3f} -> R_tot={j_tot[0]:.3f} N)")


def main():
    ap = argparse.ArgumentParser(description="Validate Milestone 5 differentiable wave drag kernels.")
    ap.add_argument("--compare-pr99", action="store_true", help="Also run PR #99 Metal steady solver on the same Wigley grid.")
    ap.add_argument("--full-sweep", action="store_true", help="Run 50x40mm grid + full half-cell cg.x/cg.y per-interval FTC sweeps.")
    args = ap.parse_args()

    lam_bin = find_lam_bin(ROOT)
    grad_lay = os.path.join(ROOT, "lam_hullwave", "hullwave_grad.lay")
    grad_2dof_lay = os.path.join(ROOT, "lam_hullwave", "hullwave_grad_2dof.lay")

    with tempfile.TemporaryDirectory(prefix="val_hullwave_grad_") as wd:
        runner = KernelRunner(lam_bin, grad_lay, os.path.join(wd, "grad_c"), dtype="f64", backend="c")
        runner_2dof = KernelRunner(lam_bin, grad_2dof_lay, os.path.join(wd, "grad_2dof_c"), dtype="f64", backend="c")
        test_surface_piercing_suite(runner)
        test_wigley_and_pr99_comparison(runner, compare_pr99=args.compare_pr99, full_sweep=args.full_sweep)
        test_vjp_benchmark_and_fd_spotcheck(runner)
        test_waterline_cell_flip_sweep(runner, full_sweep=args.full_sweep)
        test_steady_2dof_and_shape_opt(runner, runner_2dof, compare_pr99=args.compare_pr99)
        test_steady_2dof_transom_grad(runner, runner_2dof)

    print("\nALL MILESTONE 5 VALIDATION TESTS PASSED!")


if __name__ == "__main__":
    main()
