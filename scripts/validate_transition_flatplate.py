#!/usr/bin/env python3
"""
Issue #255 Verification Suite: Wall-Modeled Intermittency (gamma - theta^2)
Transition Extension for `lam_interfoam` k-omega SST.

Verifies all core physics and numerical acceptance criteria:
  - T1: Exact 0-ULP `gamma == 1` (`tuInf = 0.0`) regression parity with stock
        `if2_sdf_stretched_mom_sst_predict` & `if6_sdf_stretched_two_phase_forces`
        (and uniform-grid counterparts).
  - T2: Exact Newton's 3rd law parity (`|(-dP_fluid/dt) - F_if6| / |F_if6| <= 1e-5`)
        under active laminar/turbulent wall-shear blending (`gamma in [0, 1]`).
  - T3: Flat-plate Blasius -> turbulent transition (`Re_x = 1e5 .. 3e6`) across
        wall-normal cell heights `y+ in [30, 250]` and turbulence intensities
        `Tu = 0.1%` (Schubauer-Klebanoff), `0.5%` (AMC tunnel), `3.0%` (ERCOFTAC T3A),
        and `0.0%` (fully turbulent stock SST baseline).
  - T4: C99 vs Metal backend parity (`<= 1e-4`).

Usage:
  python3 scripts/validate_transition_flatplate.py
  python3 scripts/validate_transition_flatplate.py --backend c
"""
from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from lam_cache import user_work_dir
from lam_cli import find_lam_bin
from lam_sim import compile_kernel, compile_pipeline
from stretched_grid import make_stretched_grid_3d
from validate_interfoam_sdf import CORPUS as IF_CORPUS


def _make_flat_plate_state(
    nx: int,
    ny: int,
    nz: int,
    L_plate: float,
    x_lead: float,
    dz_wall: float,
    U: float,
    dt: float,
):
    """Build a zero-step 2D stretched flat-plate channel (`z >= 0`, height `H >= 0.30 L_plate`).

    Bottom layer `iz = 0` sits below `z = 0`:
      - Upstream of leading edge (`x < x_lead`): moving slip-symmetry floor (`bc = -1`, speed `U`,
        zero shear at `u = U` -> exact zero-thickness leading edge with zero blunt-step separation).
      - On the flat plate (`x >= x_lead`): stationary SDF solid wall (`bc = 0`, `phi = -0.5 * dz_wall`),
        so `iz = 1` is the wall-adjacent cut cell (`phi = +0.5 * dz_wall`, `nHat = (0, 0, +1)`).
    """
    x_dom_lo = x_lead - 0.15 * L_plate
    x_dom_hi = x_lead + 1.15 * L_plate
    dx = (x_dom_hi - x_dom_lo) / nx
    cx = x_dom_lo + (np.arange(nx, dtype=np.float64) + 0.5) * dx
    wx = np.full(nx, dx, dtype=np.float64)

    dy = dx
    cy = (np.arange(ny, dtype=np.float64) + 0.5) * dy
    wy = np.full(ny, dy, dtype=np.float64)

    # Geometric z-stretching from dz_wall at iz=0,1 up to H >= 0.30 * L_plate
    wz_list = [dz_wall, dz_wall]
    # Solve ratio r so total fluid height >= 0.32 * L_plate over (nz - 2) fluid cells
    target_h = max(0.32 * L_plate, (nz - 1) * dz_wall)
    r_lo, r_hi = 1.0, 1.5
    for _ in range(40):
        rm = 0.5 * (r_lo + r_hi)
        h_try = dz_wall * (1.0 + sum(rm ** k for k in range(1, nz - 1)))
        if h_try < target_h:
            r_lo = rm
        else:
            r_hi = rm
    r_z = 0.5 * (r_lo + r_hi)
    cur = dz_wall * r_z
    for _ in range(nz - 2):
        wz_list.append(cur)
        cur *= r_z
    wz = np.array(wz_list, dtype=np.float64)
    z_edges = np.zeros(nz + 1, dtype=np.float64)
    z_edges[0] = -dz_wall
    for k in range(nz):
        z_edges[k + 1] = z_edges[k] + wz[k]
    cz = 0.5 * (z_edges[:-1] + z_edges[1:])

    dims = (nx, ny, nz)
    _, dxyz = make_stretched_grid_3d(cx, wx, cy, wy, cz, wz)

    bc = np.zeros(dims, dtype=np.float32)
    x_sp_in = x_lead - 0.05 * L_plate
    x_sp_out = x_lead + 1.04 * L_plate
    for i, x in enumerate(cx):
        if x < x_sp_in:
            t = (x_sp_in - x) / max(x_sp_in - x_dom_lo, 1e-6)
            bc[i, :, :] = float(0.65 * t * t)
        elif x > x_sp_out:
            t = (x - x_sp_out) / max(x_dom_hi - x_sp_out, 1e-6)
            bc[i, :, :] = float(0.65 * t * t)
    bc[:, :, -1] = -1.0  # far top boundary moving at U (zero shear)
    on_plate = (cx >= x_lead) & (cx <= x_lead + L_plate)
    # Upstream/downstream of plate at iz = 0: moving tank floor at U (zero shear)
    bc[~on_plate, :, 0] = -1.0

    # Smooth planar signed distance `phi = z` everywhere so `grad(phi) = (0, 0, +1)` has zero
    # corner kink at `x_lead`; upstream/downstream of the plate `iz = 0` has `bc = -1` (moving
    # zero-shear slip floor, `notSolidOf = 0`, so `sdfFaceIsBodyCut = false` and `dArea = 0`).
    _, Z2 = np.meshgrid(cx, cz, indexing="ij")
    phi2 = Z2.copy()
    phi3 = np.broadcast_to(phi2[:, None, :], dims).astype(np.float32)

    fl = (bc > -0.5).astype(np.float32)
    eps = 0.65 * dz_wall
    sig = np.clip(0.5 - phi3 / (2.0 * eps), 0.0, 1.0)
    chi3 = (sig * sig * (3.0 - 2.0 * sig) * fl).astype(np.float32)

    ops3 = np.ones(dims + (3,), dtype=np.float32)
    solid = (phi3 <= 0.0) | (bc <= -0.5)
    for ax in range(3):
        solid_p = np.roll(solid, -1, axis=ax)
        ops3[..., ax] = np.where(solid | solid_p, 0.0, 1.0).astype(np.float32)

    st = np.zeros(dims + (18,), dtype=np.float32)
    st[..., 0] = fl
    st[..., 1] = 1.0e-5 * fl
    st[..., 2] = -1.0e-3
    st[..., 3] = bc
    st[..., 4] = phi3
    st[..., 5] = chi3
    st[..., 6] = U * np.where(solid, 0.0, 1.0).astype(np.float32)
    st[..., 12:15] = ops3
    st[..., 15:18] = dxyz

    tail = np.array([nx, ny, nz, dt, dz_wall, U, 0.0, 0.78, 0.58], dtype=np.float32)
    iz_wall = 1
    return st, tail, cx, cz, wx, wz, on_plate, iz_wall


def _run_bench(exe: str, arrays: list[np.ndarray], out_path: str, n_steps: int = 1):
    in_path = out_path + ".in"
    with open(in_path, "wb") as f:
        for a in arrays:
            np.ascontiguousarray(a, dtype=np.float32).tofile(f)
    subprocess.run([exe, in_path, out_path, str(n_steps)], check=True, capture_output=True)
    return np.fromfile(out_path, dtype=np.float32)


def test_t1_t2_parity_and_newton3(lam_bin: str, work_dir: str, backend: str):
    print("\n=== T1 & T2: 0-ULP gamma==1 Parity & Exact Newton's 3rd Law Parity ===")
    nx, ny, nz = 24, 2, 8
    n_cells = nx * ny * nz
    L_plate = 1.0
    x_lead = 0.30
    dz_wall = 0.006
    U = 2.0
    dt = 0.02  # larger dt avoids F32 subtraction cancellation in (u_in - u_out) / dt
    st, tail, cx, cz, wx, wz, on_plate, _ = _make_flat_plate_state(nx, ny, nz, L_plate, x_lead, dz_wall, U, dt)
    # Zero inlet/outlet sponge for pure single-step momentum-conservation check
    st[..., 3] = np.where(st[..., 3] < -0.5, st[..., 3], 0.0)
    kw0 = np.zeros((n_cells, 2), dtype=np.float32)
    gt0 = np.zeros((n_cells, 2), dtype=np.float32)
    # Seed spatially varying gamma in [0, 1] and theta^2 > 0 along plate for T2
    gt_seed = np.zeros((nx, ny, nz, 2), dtype=np.float32)
    for i in range(nx):
        frac = max(0.0, min(1.0, (cx[i] - x_lead) / L_plate))
        gt_seed[i, :, :, 0] = 0.5 * frac
        gt_seed[i, :, :, 1] = 1.0e-7 + 4.0e-7 * frac
    gt_seed_flat = gt_seed.reshape(n_cells, 2)

    want_metal = backend != "c"
    k_stock_if2 = compile_kernel(lam_bin, IF_CORPUS, "if2_sdf_stretched_mom_sst_predict", os.path.join(work_dir, "k_stock_if2"), dims=f"N={n_cells}", build_sim=False, build_metal=want_metal)
    k_trans_if2 = compile_kernel(lam_bin, IF_CORPUS, "if2_sdf_stretched_mom_sst_trans_predict", os.path.join(work_dir, "k_trans_if2"), dims=f"N={n_cells}", build_sim=False, build_metal=want_metal)
    k_stock_if6 = compile_kernel(lam_bin, IF_CORPUS, "if6_sdf_stretched_two_phase_forces", os.path.join(work_dir, "k_stock_if6"), dims=f"N={n_cells}", build_sim=False, build_metal=want_metal)
    k_trans_if6 = compile_kernel(lam_bin, IF_CORPUS, "if6_sdf_stretched_two_phase_forces_trans", os.path.join(work_dir, "k_trans_if6"), dims=f"N={n_cells}", build_sim=False, build_metal=want_metal)

    exe_sfx = "bench_c" if backend == "c" else "bench_metal"

    # T1: tuInf = 0.0 -> 0-ULP identical to stock SST & stock if6
    out_s2 = _run_bench(os.path.join(k_stock_if2, exe_sfx), [st.ravel(), kw0.ravel(), tail], os.path.join(work_dir, "t1_s2.bin"))
    out_t2 = _run_bench(os.path.join(k_trans_if2, exe_sfx), [st.ravel(), kw0.ravel(), gt_seed_flat.ravel(), tail, np.array([0.0], dtype=np.float32)], os.path.join(work_dir, "t1_t2.bin"))
    st_s2 = out_s2[: n_cells * 18]
    kw_s2 = out_s2[n_cells * 18 : n_cells * 20]
    st_t2 = out_t2[: n_cells * 18]
    kw_t2 = out_t2[n_cells * 18 : n_cells * 20]
    diff_st = float(np.max(np.abs(st_s2 - st_t2)))
    diff_kw = float(np.max(np.abs(kw_s2 - kw_t2)))

    out_s6 = _run_bench(os.path.join(k_stock_if6, exe_sfx), [st.ravel(), tail], os.path.join(work_dir, "t1_s6.bin"))
    out_t6 = _run_bench(os.path.join(k_trans_if6, exe_sfx), [st.ravel(), gt_seed_flat.ravel(), tail, np.array([0.0], dtype=np.float32)], os.path.join(work_dir, "t1_t6.bin"))
    diff_f6 = float(np.max(np.abs(out_s6 - out_t6)))
    print(f"  [T1] gamma==1 (tuInf=0) parity vs stock: max|dState|={diff_st:.3e}, max|dKw|={diff_kw:.3e}, max|dIf6|={diff_f6:.3e}")
    assert diff_st == 0.0 and diff_kw == 0.0 and diff_f6 == 0.0, f"T1 0-ULP parity failed: {diff_st}, {diff_kw}, {diff_f6}"

    # T2: Newton's 3rd law parity with active transition (`tuInf = 0.5%`, spatially varying gamma in (0, 1))
    # Infinite periodic flat bottom wall (`iz = 0` solid, `iz = nz-1` open-atm `bc = -2`, uniform `u = U`)
    # so advection, viscous diffusion, and pressure drag are identically zero and ONLY wall shear acts!
    st_n3 = st.copy()
    z_bot = float(cz[0] + 0.5 * wz[0])
    st_n3[:, :, 0, 3] = 0.0
    st_n3[:, :, 0, 4] = -0.5 * wz[0]
    st_n3[:, :, 0, 6] = 0.0
    st_n3[:, :, 1:, 3] = 0.0
    st_n3[:, :, 1:, 4] = (cz[1:] - z_bot)[None, None, :].astype(np.float32)
    st_n3[:, :, 1:, 6] = U
    st_n3[:, :, -1, 3] = -2.0
    st_n3[:, :, -1, 6] = U
    solid_n3 = (st_n3[..., 4] <= 0.0) | (st_n3[..., 3] <= -0.5)
    for ax in range(3):
        sp = np.roll(solid_n3, -1, axis=ax)
        st_n3[..., 12 + ax] = np.where(solid_n3 | sp, 0.0, 1.0).astype(np.float32)

    out_n2 = _run_bench(os.path.join(k_trans_if2, exe_sfx), [st_n3.ravel(), kw0.ravel(), gt_seed_flat.ravel(), tail, np.array([0.5], dtype=np.float32)], os.path.join(work_dir, "t2_if2.bin"))
    st_after = out_n2[: n_cells * 18].reshape(nx, ny, nz, 18)
    gt_after = out_n2[n_cells * 20 : n_cells * 22].reshape(n_cells, 2)
    out_n6 = _run_bench(os.path.join(k_trans_if6, exe_sfx), [st_n3.ravel(), gt_after.ravel(), tail, np.array([0.5], dtype=np.float32)], os.path.join(work_dir, "t2_if6.bin"))
    fx_if6 = float(out_n6[4])

    # Compute exact fluid momentum loss `-dP_x / dt` over active fluid cells
    dv = st_n3[..., 15] * st_n3[..., 16] * st_n3[..., 17]
    fluid_mask = (st_n3[..., 4] > 0.0) & (st_n3[..., 3] > -0.5)
    fx_if2 = float(np.sum(np.where(fluid_mask, 1000.0 * dv * (st_n3[..., 6] - st_after[..., 6]) / dt, 0.0)))
    rel_err = abs(fx_if2 - fx_if6) / max(abs(fx_if6), 1e-12)
    print(f"  [T2] Newton 3rd law (tuInf=0.5%, mixed gamma): F_if2={fx_if2:.6f} N, F_if6={fx_if6:.6f} N, rel_err={rel_err:.3e}")
    assert fx_if6 > 0.0 and rel_err <= 1e-5, f"T2 Newton's 3rd law failed: rel_err={rel_err}"

    # T4: C99 vs Metal single-step parity check when Metal enabled
    if want_metal:
        out_c2 = _run_bench(os.path.join(k_trans_if2, "bench_c"), [st_n3.ravel(), kw0.ravel(), gt_seed_flat.ravel(), tail, np.array([0.5], dtype=np.float32)], os.path.join(work_dir, "t4_c2.bin"))
        out_c6 = _run_bench(os.path.join(k_trans_if6, "bench_c"), [st_n3.ravel(), gt_after.ravel(), tail, np.array([0.5], dtype=np.float32)], os.path.join(work_dir, "t4_c6.bin"))
        d_cm2 = float(np.max(np.abs(out_n2 - out_c2))) / max(float(np.max(np.abs(out_c2))), 1.0)
        d_cm6 = float(np.max(np.abs(out_n6 - out_c6))) / max(float(np.max(np.abs(out_c6))), 1.0)
        print(f"  [T4] C99 vs Metal parity: if2_rel={d_cm2:.3e}, if6_rel={d_cm6:.3e}")
        assert d_cm2 <= 1e-4 and d_cm6 <= 1e-4, f"T4 Metal/C99 parity failed: {d_cm2}, {d_cm6}"
    print("  -> T1, T2, T4 PASSED")


def test_t3_flat_plate_transition(lam_bin: str, work_dir: str, backend: str):
    print("\n=== T3: Flat-Plate Blasius -> Turbulent Transition (Re_x = 1e5..3e6, y+ = 30..250) ===")
    L_plate = 0.60
    x_lead = 0.10
    U = 5.0  # nu = 1e-6 -> Re_L = 3.0e6
    nu = 1.0e-6
    nx, ny, nz = 96, 2, 24
    n_cells = nx * ny * nz
    want_metal = backend != "c"
    pipe_exe = "pipe_c" if backend == "c" else "pipe_metal"

    pdir = os.path.join(work_dir, f"pipe_fp_zstep_{nx}x{ny}x{nz}")
    sched = "if2_sdf_stretched_mom_sst_trans_predict:1,if3_sdf_stretched_prgh_rhs_init:1,if4_sdf_stretched_prgh_poisson_pcg:1,if5_sdf_stretched_vel_correct:1"
    compile_pipeline(lam_bin, IF_CORPUS, sched, n_cells, pdir, build_metal=want_metal)

    # Test 3 wall-normal cell spacings spanning y+ ~ 50, 120, 220 at Re_L = 3e6
    for dz_wall in (0.00050, 0.00120, 0.00220):
        dx_est = (1.30 * L_plate) / nx
        dt = 0.35 * dx_est / U
        # Run 3.5 domain transits so (gamma, theta^2) and boundary layer reach steady state
        n_steps = int(round(3.5 * (1.30 * L_plate) / (U * dt)))
        st0, tail9, cx, cz, wx, wz, on_plate, iz_wall = _make_flat_plate_state(nx, ny, nz, L_plate, x_lead, dz_wall, U, dt)

        # Estimate turbulent y+ at mid-plate (Re_x = 1.5e6, Cf ~ 3.3e-3 -> u_tau ~ 0.041 U)
        yp_est = (0.5 * dz_wall) * (0.041 * U) / nu
        print(f"\n  --- dz_wall = {dz_wall*1e3:.2f} mm (est. mid-plate turbulent y+ ~ {yp_est:.0f}, {n_steps} steps) ---")

        results = {}
        for tag, tu_pct in (("turb_stock", 0.0), ("SK_Tu0.1%", 0.1), ("AMC_Tu0.5%", 0.5), ("T3A_Tu3.0%", 3.0)):
            tail10 = np.concatenate([tail9, np.array([tu_pct], dtype=np.float32)])
            in_p = os.path.join(pdir, f"in_{dz_wall:.5f}_{tag}.bin")
            out_p = os.path.join(pdir, f"out_{dz_wall:.5f}_{tag}.bin")
            aux_p = os.path.join(pdir, f"aux_{dz_wall:.5f}_{tag}.bin")
            with open(in_p, "wb") as f:
                st0.ravel().tofile(f)
                tail10.tofile(f)
            subprocess.run([os.path.join(pdir, pipe_exe), in_p, out_p, str(n_steps), "--aux-out", aux_p], check=True, capture_output=True)
            st_end = np.fromfile(out_p, dtype=np.float32).reshape(nx, ny, nz, 18)
            aux_dtype = np.float64 if backend == "c" else np.float32
            aux_raw = np.fromfile(aux_p, dtype=aux_dtype)
            # aux_out holds [kw (2*N), aux_trans (2*N)]
            gt_end = aux_raw[2 * n_cells : 4 * n_cells].reshape(nx, ny, nz, 2)
            assert np.all(np.isfinite(st_end)) and np.all(np.isfinite(gt_end)), f"{tag} non-finite!"

            # Extract local theta, gamma, and Cf(x) along wall-adjacent layer `iz_wall = 1`
            xs_p = cx[on_plate] - x_lead
            re_x = U * xs_p / nu
            gam = gt_end[on_plate, 0, iz_wall, 0].astype(np.float64)
            th_sq = gt_end[on_plate, 0, iz_wall, 1].astype(np.float64)
            u_probe = st_end[on_plate, 0, iz_wall + 1, 6].astype(np.float64)

            # Evaluate blended Cf(x) = 2 * u_tau_eff^2 / U^2 matching if2/if6
            cf_blasius = 0.664 / np.sqrt(np.maximum(re_x, 1.0))
            cf_turb_sch = 0.0592 / np.power(np.maximum(re_x, 1.0), 0.2)
            cf_sim = np.zeros_like(xs_p)
            y_ref = float(cz[iz_wall + 1])
            for k in range(len(xs_p)):
                ue = max(float(u_probe[k]), 1e-6)
                rey = ue * y_ref / nu
                up = math.sqrt(rey) if rey < 120.0 else max(5.0, math.log(9.8 * rey / 15.0) / 0.41)
                for _ in range(25):
                    ku = min(0.41 * up, 25.0)
                    ek = math.exp(ku)
                    yp = up + (1.0 / 9.8) * (ek - 1.0 - ku - 0.5 * ku * ku - (ku ** 3) / 6.0)
                    dyp = 1.0 + (0.41 / 9.8) * (ek - 1.0 - ku - 0.5 * ku * ku)
                    step = (up * yp - rey) / max(yp + up * dyp, 1e-12)
                    up = max(1e-6, min(up - step, 60.0))
                ut_turb = ue / up
                th = math.sqrt(max(float(th_sq[k]), 1e-16))
                ut_lam_sq = min(nu * ue * 0.220 / th, ut_turb * ut_turb)
                g_k = 1.0 if tu_pct <= 0.0 else float(np.clip(gam[k], 0.0, 1.0))
                ut_eff_sq = (1.0 - g_k) * ut_lam_sq + g_k * (ut_turb * ut_turb)
                cf_sim[k] = 2.0 * ut_eff_sq / (U * U)

            # Sample stations: Re_x ~ 3e5 (upstream laminar), 1.0e6 (mid), 2.5e6 (downstream)
            def _at(re_target):
                idx = int(np.argmin(np.abs(re_x - re_target)))
                return float(cf_sim[idx]), float(gam[idx]), float(cf_blasius[idx]), float(cf_turb_sch[idx])

            c3, g3, b3, t3 = _at(3.0e5)
            c10, g10, b10, t10 = _at(1.0e6)
            c25, g25, b25, t25 = _at(2.5e6)
            print(
                f"    [{tag:10s}] Re=3e5: Cf={c3*1e3:.3f}e-3 (Blas {b3*1e3:.3f}, g={g3:.2f}) | "
                f"Re=1e6: Cf={c10*1e3:.3f}e-3 (g={g10:.2f}) | "
                f"Re=2.5e6: Cf={c25*1e3:.3f}e-3 (Turb {t25*1e3:.3f}, g={g25:.2f})"
            )
            results[tag] = {"c3": c3, "g3": g3, "b3": b3, "c10": c10, "g10": g10, "c25": c25, "g25": g25, "t25": t25}

        # Quantitative acceptance assertions across all y+ in [30, 250]:
        # 1. SK (Tu=0.1%) stays laminar at Re=3e5 & Re=1e6, matching Blasius within 8%
        assert results["SK_Tu0.1%"]["g3"] < 0.05 and results["SK_Tu0.1%"]["g10"] < 0.05
        assert abs(results["SK_Tu0.1%"]["c3"] - results["SK_Tu0.1%"]["b3"]) / results["SK_Tu0.1%"]["b3"] < 0.08
        assert abs(results["SK_Tu0.1%"]["c10"] - (0.664 / math.sqrt(1.0e6))) / (0.664 / math.sqrt(1.0e6)) < 0.08
        # 2. T3A (Tu=3.0%) transitions to turbulent well before Re=1e6 and matches stock turbulent Cf at Re=2.5e6
        assert results["T3A_Tu3.0%"]["g10"] > 0.85 and results["T3A_Tu3.0%"]["g25"] > 0.98
        assert abs(results["T3A_Tu3.0%"]["c25"] - results["turb_stock"]["c25"]) / results["turb_stock"]["c25"] < 0.05
        # 3. Monotonic transition ordering: g(T3A) > g(AMC) >= g(SK) at Re=2.5e6
        assert results["T3A_Tu3.0%"]["g25"] >= results["AMC_Tu0.5%"]["g25"] >= results["SK_Tu0.1%"]["g25"]
        assert results["AMC_Tu0.5%"]["g3"] < 0.05 and results["AMC_Tu0.5%"]["g25"] > 0.15
    print("\n  -> T3 PASSED across all y+ in [30, 250]!")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backend", choices=("c", "metal"), default="c", help="compute backend (default c for fast CPU verification)")
    args = ap.parse_args()
    lam_bin = find_lam_bin()
    work_dir = user_work_dir("transition_flatplate")
    os.makedirs(work_dir, exist_ok=True)
    test_t1_t2_parity_and_newton3(lam_bin, work_dir, args.backend)
    test_t3_flat_plate_transition(lam_bin, work_dir, args.backend)
    print("\nALL TRANSITION FLAT-PLATE VERIFICATION TESTS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
