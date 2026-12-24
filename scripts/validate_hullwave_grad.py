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
    # Use a small offset cg = (0.005, 0.0, -0.003) safely away from waterline cell flips so central FD
    # tests the smooth interior gradient at realistic hull-optimization scale.
    brick_w = bake_wigley_brick()
    x_w, y_w, sig_w = _make_face_aligned_wigley_grid(0.0625, 0.050, 9)
    nwx, nwy, nwz = len(x_w), len(y_w), len(sig_w)
    h_w = 0.80
    u_w = 0.30 * math.sqrt(GRAV * 2.0)
    cg_w = (0.005, 0.0, -0.003)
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
    eps_w = 1e-5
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


def main():
    ap = argparse.ArgumentParser(description="Validate Milestone 5 differentiable wave drag kernels.")
    ap.add_argument("--compare-pr99", action="store_true", help="Also run PR #99 Metal steady solver on the same Wigley grid.")
    ap.add_argument("--full-sweep", action="store_true", help="Run 50x40mm grid + full half-cell cg.x/cg.y per-interval FTC sweeps.")
    args = ap.parse_args()

    lam_bin = find_lam_bin(ROOT)
    grad_lay = os.path.join(ROOT, "lam_hullwave", "hullwave_grad.lay")

    with tempfile.TemporaryDirectory(prefix="val_hullwave_grad_") as wd:
        runner = KernelRunner(lam_bin, grad_lay, os.path.join(wd, "grad_c"), dtype="f64", backend="c")
        test_surface_piercing_suite(runner)
        test_wigley_and_pr99_comparison(runner, compare_pr99=args.compare_pr99, full_sweep=args.full_sweep)
        test_vjp_benchmark_and_fd_spotcheck(runner)
        test_waterline_cell_flip_sweep(runner, full_sweep=args.full_sweep)

    print("\nALL MILESTONE 5 VALIDATION TESTS PASSED!")


if __name__ == "__main__":
    main()
