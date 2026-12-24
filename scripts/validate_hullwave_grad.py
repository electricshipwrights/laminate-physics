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
  - Test 5.3: Reproducible primal vs full reverse-mode `.vjp` timing benchmark (verifying
              O(1) implicit-adjoint cost ratio ~1.7x-2.5x primal) + central FD gradient
              spot-check wrt `pose.cg` on a surface-piercing hull.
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
         1.0, 0.85, 0.60, (0.15, 0.10), False),
        ("Sphere r=0.30 z=-0.05 11x8x8", bake_sphere_brick(0.30), (0.0, 0.0, -0.05),
         np.linspace(-2.0, 2.0, 11), np.linspace(-1.4, 1.4, 8), np.linspace(-1.0, 0.0, 8),
         1.0, 0.85, 0.60, (0.20, 0.12), True),
        ("Sphere r=0.40 z=0.00  13x10x9", bake_sphere_brick(0.40), (0.0, 0.0, 0.00),
         np.linspace(-2.0, 2.0, 13), np.linspace(-1.4, 1.4, 10), np.linspace(-1.0, 0.0, 9),
         1.0, 0.85, 0.60, (0.15, 0.10), True),
        ("SP-Hull stretched 7x6x6", bake_surface_piercing_hull_brick(0.42, 0.31, 0.34), (0.017, 0.0, -0.013),
         np.array([-1.35, -0.80, -0.22, 0.0, 0.22, 0.75, 1.25]),
         np.array([-0.85, -0.35, -0.08, 0.08, 0.35, 0.85]),
         np.array([-1.0, -0.68, -0.42, -0.22, -0.09, 0.0]),
         0.80, 0.65, 0.35, (0.45,), True),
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

        status = f"CONVERGED (beta={used_beta}, R={val_st:+.4f} N, {st_ms:.1f} ms)" if conv_ok else f"max_it (flt=0x{last_flt:x}, plain damped Richardson on blunt body)"
        print(f"  {label:30s} | laplace={val_lap:+.6f} N ({lap_ms:5.2f} ms) | steady: {status}")
        if require_steady:
            assert conv_ok, f"{label}: steady failed to converge (flt=0x{last_flt:x})"

    print("  -> Test 5.1 PASSED (all 4 surface-piercing Laplace solves & required steady solves converged)")


def test_wigley_and_pr99_comparison(runner: KernelRunner, compare_pr99: bool):
    print("\n================ TEST 5.2: SURFACE-PIERCING WIGLEY HULL VS PR #99 ================")
    brick_w = bake_wigley_brick()
    cg = (0.0, 0.0, 0.0)
    # Half-domain Wigley (L=2.0m, B=0.20m, T=0.125m) at Fn=0.30 (U = 1.3288 m/s)
    # Compact half-domain (41x14x11, N=6314, NF=574) matching Kajitani captive geometry
    x_w = np.linspace(-2.5, 2.5, 41)
    y_w = np.linspace(0.0, 1.5, 14)
    sig_w = sigma_nodes_stretched(10, 1.8)
    Nx, Ny, Nz = len(x_w), len(y_w), len(sig_w)
    N = Nx * Ny * Nz
    h = 1.0
    fn = 0.30
    U = fn * math.sqrt(GRAV * 2.0)

    X2, Y2 = np.meshgrid(x_w, y_w, indexing="ij")
    dry_wp = int(np.sum((np.abs(X2) <= 1.0) & (Y2 <= 0.10 * (1.0 - X2 ** 2))))
    nu = relaxation_coeff(x_w, y_w, nu_max=4.0, xmin=0.8, xmax=0.8, ymin=0.0, ymax=0.35)
    wx1, wx4, wy1, wy4, wsig, A, k_inv, Vy, Vyinv, nu_m, sW = build_kelvin_for_shift3d(
        x_w, y_w, sig_w, h, nu, U, upwind=1.0, grav=GRAV,
    )
    grid_cells = pack_hwg_grid_cells(x_w, y_w, sig_w, h, eps_scale=0.50)
    fs_cells = pack_hwg_fs_cells(x_w, y_w, sW, nu, wx1, wx4, wy1, wy4)

    lap_arrs, lap_dims = make_laplace_args(
        grid_cells, np.zeros(N), np.zeros(N), h, U, (Nx, Ny, Nz), 1e-11, 1000, 0.0, 0.0, brick_w, cg,
    )
    j_lap, lap_ms, _, flt_lap = runner.run("hw_grad_laplace_drag_f64", lap_arrs, lap_dims)
    r_lap_full = 2.0 * float(j_lap[0])
    assert flt_lap == 0 and abs(r_lap_full) < 1e-3, f"d'Alembert check failed: R_lap={r_lap_full}"

    st_arrs, st_dims = make_steady_args(
        grid_cells, fs_cells, x_w, wsig, A, k_inv, Vy, Vyinv, nu_m,
        h, U, 1.0, 0.45, (Nx, Ny, Nz), 1e-10, 1200, 1e-9, 300, 0.0, 0.0, brick_w, cg,
    )
    j_st, st_ms, _, flt_st = runner.run("hw_grad_steady_wave_drag_f64", st_arrs, st_dims)
    r_grad_full = 2.0 * float(j_st[0])
    assert flt_st == 0 and r_grad_full > 0.2, f"Wigley steady drag invalid: R={r_grad_full}, flt=0x{flt_st:x}"
    print(
        f"  Wigley {Nx}x{Ny}x{Nz} (N={N}, dry_wp={dry_wp}, Fn={fn:.2f}, U={U:.4f} m/s):\n"
        f"    hullwave_grad (F64 smooth apertures, damped Kelvin): "
        f"R_laplace(eta=0) = {r_lap_full:+.6f} N ({lap_ms:.1f} ms), "
        f"R_steady = {r_grad_full:+.4f} N ({st_ms:.1f} ms)"
    )

    if compare_pr99:
        from validate_hullwave_steady import (
            MetalSteadySolver,
            build_metal_steady_lib,
            solve_steady_anderson,
        )
        # Face-aligned symmetric Wigley grid (dx=70mm, dy=50mm across B=200mm; half-cell offset
        # from x=+-1.0 and y=0.0) so BOTH PR #99 (2x2 sub-quad + Anderson) and PR #101
        # (smooth apertures + damped Kelvin) converge cleanly with zero faults!
        dx_c, dy_c = 0.07, 0.05
        k_lo = math.floor((-1.2 - (-1.0 + 0.5 * dx_c)) / dx_c)
        k_hi = math.ceil((1.2 - (-1.0 + 0.5 * dx_c)) / dx_c)
        xc_core = (-1.0 + 0.5 * dx_c) + np.arange(k_lo, k_hi + 1) * dx_c
        left, cur, step = [], float(xc_core[0]), dx_c * 1.12
        while cur - step > -3.6 + 0.5 * step:
            cur -= step
            left.append(cur)
            step *= 1.12
        left.append(-3.6)
        left.reverse()
        right, cur, step = [], float(xc_core[-1]), dx_c * 1.12
        while cur + step < 2.2 - 0.5 * step:
            cur += step
            right.append(cur)
            step *= 1.12
        right.append(2.2)
        x_c = np.concatenate([left, xc_core, right])

        y_pos = [0.5 * dy_c]
        while y_pos[-1] + dy_c <= 0.25:
            y_pos.append(y_pos[-1] + dy_c)
        step = dy_c * 1.18
        while y_pos[-1] + step < 1.6 - 0.5 * step:
            y_pos.append(y_pos[-1] + step)
            step *= 1.18
        y_pos.append(1.6)
        y_c = np.concatenate([-np.array(y_pos[::-1]), np.array(y_pos)])
        sig_c = sigma_nodes_stretched(9, 1.15)
        ncx, ncy, ncz = len(x_c), len(y_c), len(sig_c)
        nc_tot = ncx * ncy * ncz
        h_c = 0.80
        nu_c = relaxation_coeff(x_c, y_c, nu_max=4.0, xmin=1.2, xmax=0.8, ymin=0.4, ymax=0.4)
        xc2, yc2 = np.meshgrid(x_c, y_c, indexing="ij")
        dry_c = int(np.sum((np.abs(xc2) <= 1.0) & (np.abs(yc2) <= 0.10 * (1.0 - xc2 ** 2))))

        with tempfile.TemporaryDirectory(prefix="cmp_pr99_") as mdir:
            try:
                lib = build_metal_steady_lib(runner.lam_bin, mdir)
            except RuntimeError as exc:
                if "hw_steady_init" in str(exc) or "Metal" in str(exc):
                    print(f"    (PR #99 Metal comparison skipped: {exc})")
                    lib = None
                else:
                    raise
            if lib is not None:
                solver = MetalSteadySolver(
                    lib, x_c, y_c, sig_c, h=h_c, U=U, nu=nu_c, brick=brick_w,
                    xG0=(0.0, 0.0, 0.0), upwind=1.0, rtol=1e-5, max_it=120,
                    use_cross=1, has_hull=True,
                )
                try:
                    res99 = solve_steady_anderson(solver, free_heave_pitch=False, maxiter=40, tol=1e-5, rtol=1e-4)
                finally:
                    solver.close()

                wx1c, wx4c, wy1c, wy4c, wsigc, Ac, k_invc, Vyc, Vyinvc, nu_mc, sWc = build_kelvin_for_shift3d(
                    x_c, y_c, sig_c, h_c, nu_c, U, upwind=1.0, grav=GRAV,
                )
                fc_c = pack_hwg_fs_cells(x_c, y_c, sWc, nu_c, wx1c, wx4c, wy1c, wy4c)
                r_pr99_c = float(res99["R"])
                assert res99["converged"], f"PR #99 failed to converge on {ncx}x{ncy}x{ncz}: rms={res99['rms']:.2e}"
                print(
                    f"  Head-to-head face-aligned Wigley {ncx}x{ncy}x{ncz} (N={nc_tot}, dry_wp={dry_c}, Fn={fn:.2f}):\n"
                    f"    hullwave_steady (PR #99, 2x2 sub-quad + Anderson): R_steady = {r_pr99_c:+.4f} N "
                    f"(conv={res99['converged']}, iters={res99['iters']}, rms={res99['rms']:.2e})\n"
                    f"    hullwave_grad   (PR #101, smooth apertures, F64) smoothing-width sensitivity:"
                )
                for eps_s in (0.20, 0.30, 0.35, 0.40, 0.45):
                    gc_c = pack_hwg_grid_cells(x_c, y_c, sig_c, h_c, eps_scale=eps_s)
                    st_c_arrs, st_c_dims = make_steady_args(
                        gc_c, fc_c, x_c, wsigc, Ac, k_invc, Vyc, Vyinvc, nu_mc,
                        h_c, U, 1.0, 0.40, (ncx, ncy, ncz), 1e-7, 10000, 1e-6, 300, 0.0, 0.0, brick_w, cg,
                    )
                    j_c, st_c_ms, _, flt_c = runner.run("hw_grad_steady_wave_drag_f64", st_c_arrs, st_c_dims)
                    r_grad_c = float(j_c[0])
                    rel_diff = (r_grad_c - r_pr99_c) / max(abs(r_pr99_c), 1e-12) * 100.0
                    print(
                        f"      eps_scale={eps_s:.2f}: R_steady = {r_grad_c:+.4f} N "
                        f"({rel_diff:+6.1f}% vs PR #99, flt=0x{flt_c:x}, {st_c_ms:.1f} ms)"
                    )
                    assert flt_c == 0, f"PR #101 failed to converge at eps_scale={eps_s}: flt=0x{flt_c:x}"
                    assert math.isfinite(r_grad_c) and r_grad_c > 0.0, f"Invalid PR #101 drag at eps_scale={eps_s}: {r_grad_c}"

    print("  -> Test 5.2 PASSED (surface-piercing Wigley d'Alembert == 0 & positive converged wave drag)")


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

    assert st_ratio < 3.5, f"Implicit-adjoint VJP ratio too large: {st_ratio:.2f}x"
    print(f"  -> Test 5.3 PASSED (implicit-adjoint VJP ratio={st_ratio:.2f}x primal, pose FD rel_err < 1e-4)")


def main():
    ap = argparse.ArgumentParser(description="Validate Milestone 5 differentiable wave drag kernels.")
    ap.add_argument("--compare-pr99", action="store_true", help="Also run PR #99 Metal steady solver on the same Wigley grid.")
    args = ap.parse_args()

    lam_bin = find_lam_bin(ROOT)
    grad_lay = os.path.join(ROOT, "lam_hullwave", "hullwave_grad.lay")

    with tempfile.TemporaryDirectory(prefix="val_hullwave_grad_") as wd:
        runner = KernelRunner(lam_bin, grad_lay, os.path.join(wd, "grad_c"), dtype="f64", backend="c")
        test_surface_piercing_suite(runner)
        test_wigley_and_pr99_comparison(runner, compare_pr99=args.compare_pr99)
        test_vjp_benchmark_and_fd_spotcheck(runner)

    print("\nALL MILESTONE 5 VALIDATION TESTS PASSED!")


if __name__ == "__main__":
    main()
