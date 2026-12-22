#!/usr/bin/env python3
"""
Focused Physics Verification Suite for REVIEW.md P1-3, P1-4, and P1-5 (`lam_interfoam`):

  1. P1-3 / P1-4 (`if2_mom_sa_predict` explicit air-diffusion stability & diffusive-CFL cap):
     - Test 1a: 3D air-water shear flow at dx=0.02, dt=1.5e-3 with high nu_t(water)=1e-2 m^2/s
       (previously arithmetic-mean viscosity gave diffusion number 15.6 in air -> instant blowup).
       Verifies Patankar harmonic mean + 0.08*dx^2/dt cap gives 0 NaNs, 0 clamp hits, strict
       boundedness, and nu_eff <= 0.08*dx^2/dt even under extreme initial nu_t=1.0 m^2/s.
     - Test 1b: Full 3D dam-break PIMPLE pipeline at dx=0.02, dt=1.5e-3 with nu_t(water)=1e-2
       over 150 steps (0.225 s). Verifies zero explicit air-diffusion blowup, 0 cells hitting
       the CFL-derived +/-0.5*dx/dt velocity safety guard, and tight water volume conservation.

  2. P1-5 (no-slip wall shear consistency between momentum predictors & force diagnostic):
     - Test 2a: Exact Newton's-3rd-law force balance on a 3D immersed craft block (bc=-1.25)
       in BOTH `if2_mom_sa_predict` and `if2_mom_les_predict` vs `if6_two_phase_forces`
       (including normal-face isolation confirming +/-x craft faces exert zero viscous x-shear).
     - Test 2b: Wall-bounded 3D channel boundary-layer development in BOTH predictors:
       monotonic tangential velocity decay next to no-slip walls and quantitative agreement
       of laminar `if2_mom_les_predict` against the exact analytical Dirichlet Fourier solution.
"""
from __future__ import annotations

import math
import os
import struct
import subprocess
import sys
import tempfile
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)

from lam_cli import find_lam_bin
from lam_sim import check_cfl_limits, compile_kernel, compile_pipeline

CORPUS = os.path.join(ROOT, "lam_interfoam", "interfoam.lay")
RHO_A = 1.2
DRHO = 998.8
MU_A = 1.8e-5
DMU = 9.82e-4
GRAV = 9.81


def rho_of(alpha):
    return RHO_A + DRHO * alpha


def mu_of(alpha):
    return MU_A + DMU * alpha


def write_state_and_tail(path: str, cells: np.ndarray, dims: tuple[int, int, int], cfg: tuple[float, ...]) -> None:
    nx, ny, nz = dims
    dt, dx, u_inf, c_alpha, omega_j, beta_hb = cfg
    flat = np.ascontiguousarray(cells, dtype=np.float32).reshape(-1)
    tail = struct.pack(
        "<9f",
        float(nx), float(ny), float(nz),
        float(dt), float(dx), float(u_inf), float(c_alpha), float(omega_j), float(beta_hb),
    )
    with open(path, "wb") as f:
        f.write(flat.tobytes())
        f.write(tail)


def read_state(path: str, dims: tuple[int, int, int]) -> np.ndarray:
    nx, ny, nz = dims
    raw = np.fromfile(path, dtype=np.float32)
    assert raw.size == nx * ny * nz * 10, f"Expected {nx*ny*nz*10} floats, got {raw.size}"
    return raw.reshape((nx, ny, nz, 10))


def read_diag6(path: str) -> tuple[float, ...]:
    raw = np.fromfile(path, dtype=np.float32)
    assert raw.size == 6, f"Expected 6 floats from if6_two_phase_forces, got {raw.size}"
    return tuple(float(x) for x in raw)


def run_bin(binary: str, in_path: str, out_path: str, steps: int = 1) -> str:
    res = subprocess.run([binary, in_path, out_path, str(steps)], capture_output=True, text=True, check=True)
    return res.stdout.strip()


# =============================================================================
# Test 1a: P1-3 Air-Water Shear Stability & P1-4 Diffusive-CFL Cap
# =============================================================================

def test_p1_3_air_water_shear(lam_bin: str, work_dir: str) -> None:
    print("=== Test 1a (P1-3/P1-4): Air-Water Shear Stability at dx=0.02, dt=1.5e-3, nu_t(water)=1e-2 ===")
    dims = (16, 8, 16)
    nx, ny, nz = dims
    n_cells = nx * ny * nz
    dx = 0.02
    dt = 1.5e-3
    cfg = (dt, dx, 0.0, 1.0, 0.78, 0.58)
    nu_eff_cap = 0.08 * (dx * dx) / dt

    kdir = os.path.join(work_dir, "sa_shear")
    compile_kernel(lam_bin, CORPUS, "if2_mom_sa_predict", kdir, dims=f"N={n_cells}", build_sim=True, build_metal=False)
    sim_c = os.path.join(kdir, "sim_c")

    # 1) High-turbulence water (nu_t = 1e-2) underneath air (nu_t = 1e-5) with shear
    cells = np.zeros((nx, ny, nz, 10), dtype=np.float32)
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                z = (iz - 0.5) * dx
                cells[ix, iy, iz, 2] = GRAV * (z - 7.0 * dx)
                if iz == 0:
                    cells[ix, iy, iz, 3] = -1.0  # solid floor
                elif iz == nz - 1:
                    cells[ix, iy, iz, 3] = -2.0  # open top atmosphere
                    cells[ix, iy, iz, 4] = 0.2
                elif iz <= 7:
                    cells[ix, iy, iz, 0] = 1.0   # water
                    cells[ix, iy, iz, 1] = 1.0e-2
                    cells[ix, iy, iz, 4] = 1.5
                else:
                    cells[ix, iy, iz, 0] = 0.0   # air
                    cells[ix, iy, iz, 1] = 1.0e-5
                    cells[ix, iy, iz, 4] = 0.2

    in_path = os.path.join(kdir, "in.bin")
    out_path = os.path.join(kdir, "out.bin")
    write_state_and_tail(in_path, cells, dims, cfg)
    run_bin(sim_c, in_path, out_path, steps=60)
    st = read_state(out_path, dims)

    assert np.all(np.isfinite(st)), "NaN/Inf detected in air-water shear run"
    fl = st[..., 3] > -0.5
    u_fl = st[..., 4][fl]
    v_fl = st[..., 5][fl]
    w_fl = st[..., 6][fl]
    speed_max = float(np.max(np.sqrt(u_fl**2 + v_fl**2 + w_fl**2)))
    air_mask = fl & (st[..., 0] < 0.5)
    u_air_min = float(np.min(st[..., 4][air_mask]))
    u_air_max = float(np.max(st[..., 4][air_mask]))
    nu_eff = (mu_of(st[..., 0]) / rho_of(st[..., 0]) + st[..., 1])[fl]
    nu_eff_max = float(np.max(nu_eff))

    print(f"  60 steps: speed_max={speed_max:.4f} m/s, u_air in [{u_air_min:.4f}, {u_air_max:.4f}] m/s")
    print(f"  max(nu_mol + nu_t) = {nu_eff_max:.6f} m^2/s (diffusive CFL cap = {nu_eff_cap:.6f} m^2/s)")
    assert speed_max <= 1.5001, f"Velocity overshoot (instability): speed_max={speed_max}"
    assert u_air_min >= 0.0 and u_air_max <= 1.5001, f"Air checkerboard oscillation: [{u_air_min}, {u_air_max}]"
    assert nu_eff_max <= nu_eff_cap * (1.0 + 1e-5), f"nu_eff exceeded cap: {nu_eff_max} > {nu_eff_cap}"

    # 2) Extreme initial nu_t = 1.0 m^2/s must be strictly clamped by diffusive-CFL cap on step 1
    cells_ext = cells.copy()
    cells_ext[fl, 1] = 1.0
    write_state_and_tail(in_path, cells_ext, dims, cfg)
    run_bin(sim_c, in_path, out_path, steps=20)
    st_ext = read_state(out_path, dims)
    assert np.all(np.isfinite(st_ext)), "NaN/Inf under extreme initial nu_t=1.0"
    nu_eff_ext_max = float(np.max((mu_of(st_ext[..., 0]) / rho_of(st_ext[..., 0]) + st_ext[..., 1])[fl]))
    u_ext_max = float(np.max(np.abs(st_ext[..., 4:7][fl])))
    print(f"  Extreme nu_t=1.0 (20 steps): max|u|={u_ext_max:.4f} m/s, max(nu_eff)={nu_eff_ext_max:.6f} m^2/s")
    assert u_ext_max <= 1.5001, f"Velocity blew up under extreme nu_t: {u_ext_max}"
    assert nu_eff_ext_max <= nu_eff_cap * (1.0 + 1e-5), f"Diffusive CFL cap violated: {nu_eff_ext_max}"
    print("  [PASS] Test 1a\n")


# =============================================================================
# Test 1b: P1-3 Full 3D Dam-Break Pipeline Stability & Volume Conservation
# =============================================================================

def test_p1_3_dambreak_pipeline(lam_bin: str, work_dir: str) -> None:
    print("=== Test 1b (P1-3): 3D Dam-Break PIMPLE Pipeline at dx=0.02, dt=1.5e-3, init nu_t(water)=1e-2 ===")
    dims = (24, 8, 16)
    nx, ny, nz = dims
    n_cells = nx * ny * nz
    dx = 0.02
    dt = 1.5e-3
    cfg = (dt, dx, 0.0, 1.0, 0.78, 0.58)
    nu_eff_cap = 0.08 * (dx * dx) / dt

    # Same PIMPLE schedule used in run_interfoam_les_validation.py (SA predictor)
    sched = (
        "if2_mom_sa_predict:1,"
        "if3_prgh_rhs_init:1,"
        "if4_prgh_poisson:20,"
        "if1a_cicsam_limiters:1,"
        "if1b_cicsam_advance:1,"
        "if1a_cicsam_limiters:1,"
        "if1b_cicsam_advance:1,"
        "if5_vel_correct:1"
    )
    pdir = os.path.join(work_dir, "sa_dambreak_pipe")
    pipe_c, _ = compile_pipeline(lam_bin, CORPUS, sched, n_cells, pdir, build_metal=False)

    cells = np.zeros((nx, ny, nz, 10), dtype=np.float32)
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                z = (iz - 0.5) * dx
                cells[ix, iy, iz, 2] = GRAV * (z - 10.0 * dx)
                if iz == nz - 1:
                    cells[ix, iy, iz, 3] = -2.0  # open top atmosphere
                elif iz == 0 or ix == 0 or ix == nx - 1 or iy == 0 or iy == ny - 1:
                    cells[ix, iy, iz, 3] = -1.0  # closed tank walls
                else:
                    cells[ix, iy, iz, 3] = 0.0
                    if ix <= 8 and iz <= 10:
                        cells[ix, iy, iz, 0] = 1.0     # water column
                        cells[ix, iy, iz, 1] = 1.0e-2  # high initial turbulent nu_t!
                    else:
                        cells[ix, iy, iz, 0] = 0.0     # air
                        cells[ix, iy, iz, 1] = 1.0e-5

    fl = cells[..., 3] > -0.5
    vol0 = float(np.sum(cells[..., 0][fl]) * (dx**3))

    in_path = os.path.join(pdir, "in.bin")
    out_path = os.path.join(pdir, "out.bin")
    write_state_and_tail(in_path, cells, dims, cfg)
    out_str = run_bin(pipe_c, in_path, out_path, steps=150)
    st = read_state(out_path, dims)

    assert np.all(np.isfinite(st)), "NaN/Inf in 3D dam-break pipeline"
    vol1 = float(np.sum(st[..., 0][fl]) * (dx**3))
    rel_vol_drift = (vol1 - vol0) / vol0
    vel_fl = st[..., 4:7][fl]
    max_comp = float(np.max(np.abs(vel_fl)))
    u_cap = 0.5 * dx / dt
    max_co, vof_capped, clamp_hits = check_cfl_limits(st, dx, dt, label="dambreak_p1_3")
    assert clamp_hits == int(np.sum(np.abs(vel_fl) >= 0.99 * u_cap))
    nu_eff_max = float(np.max((mu_of(st[..., 0]) / rho_of(st[..., 0]) + st[..., 1])[fl]))
    alpha_min = float(np.min(st[..., 0][fl]))
    alpha_max = float(np.max(st[..., 0][fl]))

    # Check that water actually collapsed forward (front moved well past initial column ix=8)
    col_depth_far = float(np.sum(st[12:-1, 1:-1, 1:-1, 0]) * (dx**3))
    print(f"  {out_str}")
    print(f"  150 steps (t={150*dt:.3f}s): max|u_i|={max_comp:.4f} m/s (Co={max_co:.3f}, uCap={u_cap:.3f}), "
          f"vof_capped={vof_capped}, clamp_hits={clamp_hits}, "
          f"rel_vol_drift={rel_vol_drift*100:+.4f}%, max(nu_eff)={nu_eff_max:.6f}")
    print(f"  water shifted past ix>=12: {col_depth_far*1e6:.2f} cm^3 (initial col vol={vol0*1e6:.2f} cm^3)")

    assert clamp_hits == 0, f"Velocity hit +/-{u_cap:.3f} m/s CFL guard on {clamp_hits} components (air-diffusion blowup!)"
    assert max_comp < 4.0, f"Unphysically high velocity in dam break: max|u_i|={max_comp}"
    assert abs(rel_vol_drift) < 0.02, f"Excessive water volume drift: {rel_vol_drift*100:+.3f}%"
    assert 0.0 <= alpha_min and alpha_max <= 1.0, f"alpha out of [0,1]: [{alpha_min}, {alpha_max}]"
    assert nu_eff_max <= nu_eff_cap * (1.0 + 1e-5), f"nu_eff exceeded cap: {nu_eff_max}"
    assert col_depth_far > 0.10 * vol0, "Dam-break front did not advance"
    print("  [PASS] Test 1b\n")


# =============================================================================
# Test 2a: P1-5 Exact Newton's-3rd-Law Force Balance (if2 vs if6)
# =============================================================================

def test_p1_5_newton_third_law(lam_bin: str, work_dir: str) -> None:
    print("=== Test 2a (P1-5): Exact Newton's-3rd-Law Force Balance (if2_sa & if2_les vs if6_two_phase_forces) ===")
    dims = (10, 10, 10)
    nx, ny, nz = dims
    n_cells = nx * ny * nz
    # Choose dx=0.005, dt=0.01 so even pure laminar water (nu_mol=1e-6, Vreman nu_sgs=0) has
    # du/u = 2*nu*dt/dx^2 = 8e-4 (~7000 F32 ULPs, avoiding F32 cancellation in u_after - u_before)
    # while staying well inside the explicit diffusive CFL cap (0.08*dx^2/dt = 2e-4 >> nu_mol).
    dx = 0.005
    dt = 0.01
    dv = dx**3
    cfg = (dt, dx, 0.0, 1.0, 0.78, 0.58)

    bins = {}
    for entry in ("if2_mom_sa_predict", "if2_mom_les_predict", "if6_two_phase_forces"):
        kdir = os.path.join(work_dir, f"n3l_{entry}")
        compile_kernel(lam_bin, CORPUS, entry, kdir, dims=f"N={n_cells}", build_sim=False, build_metal=False)
        bins[entry] = os.path.join(kdir, "bench_c")

    # Case A: Periodic box with a 2x2x2 immersed craft cube (bc=-1.25) and uniform oblique fluid velocity.
    # Because all fluid cells have identical velocity and alpha, interior viscous fluxes and advection are
    # identically 0; the ENTIRE momentum change in the fluid is due to craft wall shear!
    for phase_name, alpha_val, vel_vec in [
        ("water_oblique", 1.0, (1.25, -0.45, 0.75)),
        ("air_oblique", 0.0, (1.25, -0.45, 0.75)),
        ("water_x_only", 1.0, (1.80, 0.0, 0.0)),
    ]:
        cells = np.zeros((nx, ny, nz, 10), dtype=np.float32)
        for ix in range(nx):
            for iy in range(ny):
                for iz in range(nz):
                    cells[ix, iy, iz, 2] = 0.0  # gz = 0, p_rgh = 0 => p_tot == 0 identically (pure viscous drag)
                    if 4 <= ix <= 5 and 4 <= iy <= 5 and 4 <= iz <= 5:
                        cells[ix, iy, iz, 3] = -1.25  # immersed craft obstacle
                    else:
                        cells[ix, iy, iz, 0] = alpha_val
                        cells[ix, iy, iz, 1] = 5.0e-4
                        cells[ix, iy, iz, 3] = 0.0
                        cells[ix, iy, iz, 4] = vel_vec[0]
                        cells[ix, iy, iz, 5] = vel_vec[1]
                        cells[ix, iy, iz, 6] = vel_vec[2]
                        cells[ix, iy, iz, 7] = 0.0

        fl = cells[..., 3] > -0.5
        rho_arr = rho_of(cells[..., 0])

        for pred_name in ("if2_mom_sa_predict", "if2_mom_les_predict"):
            in_p = os.path.join(work_dir, f"n3l_{phase_name}_{pred_name}_in.bin")
            out_p = os.path.join(work_dir, f"n3l_{phase_name}_{pred_name}_out.bin")
            write_state_and_tail(in_p, cells, dims, cfg)
            run_bin(bins[pred_name], in_p, out_p, steps=1)
            st1 = read_state(out_p, dims)

            # Total momentum impulse exerted BY craft walls ON fluid during this step:
            dpx = float(np.sum(rho_arr[fl] * (st1[..., 4][fl] - cells[..., 4][fl]) * dv))
            dpz = float(np.sum(rho_arr[fl] * (st1[..., 6][fl] - cells[..., 6][fl]) * dv))
            fx_from_mom = -dpx / dt
            fz_from_mom = -dpz / dt

            # Evaluate if6_two_phase_forces using the exact step muC (from st1[..., 1]) and pre-step vel (cells[..., 4:7])
            diag_state = cells.copy()
            diag_state[..., 1] = st1[..., 1]
            diag_in = os.path.join(work_dir, f"n3l_{phase_name}_{pred_name}_diag_in.bin")
            diag_out = os.path.join(work_dir, f"n3l_{phase_name}_{pred_name}_diag_out.bin")
            write_state_and_tail(diag_in, diag_state, dims, cfg)
            run_bin(bins["if6_two_phase_forces"], diag_in, diag_out, steps=1)
            _, _, _, _, fx_if6, fz_if6 = read_diag6(diag_out)

            rel_x = abs(fx_from_mom - fx_if6) / max(abs(fx_if6), 1e-12)
            rel_z = abs(fz_from_mom - fz_if6) / max(abs(fz_if6), 1e-12)
            print(
                f"  [{phase_name:13s} | {pred_name:19s}] "
                f"Fx: mom={fx_from_mom:+.8e} vs if6={fx_if6:+.8e} (rel={rel_x:.2e}) | "
                f"Fz: mom={fz_from_mom:+.8e} vs if6={fz_if6:+.8e} (rel={rel_z:.2e})"
            )
            # F32 rounding tolerance: laminar water has du/u = 8e-4 (~7000 F32 ULPs -> ~1.5e-4 rel),
            # while turbulent SA and air have du/u >= 1.2e-2 (< 1e-5 rel).
            tol = 5e-4 if (pred_name == "if2_mom_les_predict" and alpha_val > 0.5) else 2e-5
            assert abs(fx_if6) > 1e-8, f"Expected nonzero Fx viscous drag, got {fx_if6}"
            assert rel_x < tol, f"Newton 3rd law Fx mismatch: {fx_from_mom} vs {fx_if6} (rel={rel_x}, tol={tol})"
            if abs(vel_vec[2]) > 0.0:
                assert abs(fz_if6) > 1e-8, f"Expected nonzero Fz viscous drag, got {fz_if6}"
                assert rel_z < tol, f"Newton 3rd law Fz mismatch: {fz_from_mom} vs {fz_if6} (rel={rel_z}, tol={tol})"
            else:
                assert abs(fx_from_mom) > 0.0 and abs(fz_from_mom) < 1e-12 and abs(fz_if6) < 1e-12

    # Case B: Normal-face isolation test — solid craft baffle wall spanning the full y-z plane at ix=5.
    # Pure x-velocity (u=1.0, v=0, w=0) is strictly NORMAL to all craft faces (+/-x), so tangential
    # wall shear on u MUST be identically zero in both momentum predictors AND if6_two_phase_forces!
    baffle = np.zeros((nx, ny, nz, 10), dtype=np.float32)
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                baffle[ix, iy, iz, 2] = 0.0
                if ix == 5:
                    baffle[ix, iy, iz, 3] = -1.25
                else:
                    baffle[ix, iy, iz, 0] = 1.0
                    baffle[ix, iy, iz, 1] = 1.0e-3
                    baffle[ix, iy, iz, 3] = 0.0
                    baffle[ix, iy, iz, 4] = 1.0
                    baffle[ix, iy, iz, 7] = 0.0
    fl_b = baffle[..., 3] > -0.5
    for pred_name in ("if2_mom_sa_predict", "if2_mom_les_predict"):
        in_p = os.path.join(work_dir, f"n3l_baffle_{pred_name}_in.bin")
        out_p = os.path.join(work_dir, f"n3l_baffle_{pred_name}_out.bin")
        write_state_and_tail(in_p, baffle, dims, cfg)
        run_bin(bins[pred_name], in_p, out_p, steps=1)
        st_b = read_state(out_p, dims)
        max_du_normal = float(np.max(np.abs(st_b[..., 4][fl_b] - baffle[..., 4][fl_b])))

        diag_in = os.path.join(work_dir, f"n3l_baffle_{pred_name}_diag_in.bin")
        diag_out = os.path.join(work_dir, f"n3l_baffle_{pred_name}_diag_out.bin")
        baffle_d = baffle.copy()
        baffle_d[..., 1] = st_b[..., 1]
        write_state_and_tail(diag_in, baffle_d, dims, cfg)
        run_bin(bins["if6_two_phase_forces"], diag_in, diag_out, steps=1)
        _, _, _, _, fx_b, fz_b = read_diag6(diag_out)
        print(f"  [baffle normal | {pred_name:19s}] max|du|={max_du_normal:.2e}, Fx_if6={fx_b:.2e}, Fz_if6={fz_b:.2e}")
        assert max_du_normal < 1e-6, f"Normal solid face produced spurious x-momentum change: {max_du_normal}"
        assert abs(fx_b) < 1e-6 and abs(fz_b) < 1e-6, f"Normal solid face produced spurious shear force: ({fx_b}, {fz_b})"
    print("  [PASS] Test 2a\n")


# =============================================================================
# Test 2b: P1-5 Boundary Layer Formation & Exact Laminar Channel Decay
# =============================================================================

def exact_channel_decay(z_arr: np.ndarray, h: float, nu: float, t: float, u0: float, n_modes: int = 200) -> np.ndarray:
    """Exact Fourier series solution to u_t = nu * u_zz, u(0,t)=u(H,t)=0, u(z,0)=u0."""
    out = np.zeros_like(z_arr, dtype=np.float64)
    for k in range(n_modes):
        n = 2 * k + 1
        kn = n * math.pi / h
        out += (4.0 * u0 / (n * math.pi)) * np.sin(kn * z_arr) * math.exp(-nu * kn * kn * t)
    return out


def test_p1_5_boundary_layer(lam_bin: str, work_dir: str) -> None:
    print("=== Test 2b (P1-5): No-Slip Wall Boundary Layer & Analytical Laminar Channel Decay ===")
    # Periodic x/y channel with stationary no-slip walls at iz=0 and iz=nz-1 (H = 16 * dx = 0.032 m)
    # Air (alpha=0, nu = 1.5e-5 m^2/s), dx=0.002 m, dt=0.004 s -> r = nu*dt/dx^2 = 0.015 <= 0.08
    dims = (4, 4, 18)
    nx, ny, nz = dims
    n_cells = nx * ny * nz
    dx = 0.002
    dt = 0.004
    n_fluid_z = nz - 2  # 16 cells across channel
    h_chan = n_fluid_z * dx
    u0 = 1.0
    cfg = (dt, dx, 0.0, 1.0, 0.78, 0.58)

    cells = np.zeros((nx, ny, nz, 10), dtype=np.float32)
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                if iz == 0 or iz == nz - 1:
                    cells[ix, iy, iz, 3] = -1.0  # no-slip floor and ceiling
                else:
                    cells[ix, iy, iz, 0] = 0.0   # air (nu_mol = 1.5e-5 m^2/s)
                    cells[ix, iy, iz, 1] = 0.0
                    cells[ix, iy, iz, 3] = 0.0
                    cells[ix, iy, iz, 4] = u0

    z_centers = (np.arange(n_fluid_z) + 0.5) * dx
    nu_air = MU_A / RHO_A

    for pred_name in ("if2_mom_les_predict", "if2_mom_sa_predict"):
        kdir = os.path.join(work_dir, f"bl_{pred_name}")
        compile_kernel(lam_bin, CORPUS, pred_name, kdir, dims=f"N={n_cells}", build_sim=True, build_metal=False)
        sim_c = os.path.join(kdir, "sim_c")

        in_p = os.path.join(kdir, "in.bin")
        out_p = os.path.join(kdir, "out.bin")
        write_state_and_tail(in_p, cells, dims, cfg)

        # Verify strict monotonic tangential velocity decay near the wall over multiple snapshots
        wall_u_hist = [u0]
        cur_in = in_p
        for snap in range(1, 6):
            snap_out = os.path.join(kdir, f"snap_{snap}.bin")
            run_bin(sim_c, cur_in, snap_out, steps=100)
            st_snap = read_state(snap_out, dims)
            # Re-pack with tail for next run
            wall_u_hist.append(float(st_snap[0, 0, 1, 4]))
            next_in = os.path.join(kdir, f"in_{snap}.bin")
            write_state_and_tail(next_in, st_snap, dims, cfg)
            cur_in = next_in

        st_final = read_state(os.path.join(kdir, "snap_5.bin"), dims)
        u_prof = st_final[0, 0, 1:-1, 4].astype(np.float64)
        u_wall = float(u_prof[0])
        u_mid = float(u_prof[n_fluid_z // 2])
        t_final = 500 * dt  # 2.0 s

        print(f"  [{pred_name:19s}] t={t_final:.1f}s wall-cell u history: {[round(x, 4) for x in wall_u_hist]}")
        print(f"  [{pred_name:19s}] profile: u_wall={u_wall:.4f}, u_mid={u_mid:.4f}, sym_err={abs(u_prof[0]-u_prof[-1]):.2e}")

        # Strict monotonic decay next to walls + real boundary layer (centerline > wall-adjacent)
        for a, b in zip(wall_u_hist, wall_u_hist[1:]):
            assert b < a, f"Wall-adjacent tangential velocity did not decay monotonically: {wall_u_hist}"
        assert 0.0 < u_wall < 0.5 * u_mid, f"Expected developed boundary layer: u_wall={u_wall}, u_mid={u_mid}"
        assert abs(u_prof[0] - u_prof[-1]) < 1e-5, "Channel profile broke symmetry"

        if pred_name == "if2_mom_les_predict":
            # In 1D pure shear, Vreman nu_sgs == 0 identically, so LES reproduces the exact laminar Fourier profile!
            nu_sgs_max = float(np.max(st_final[0, 0, 1:-1, 1]))
            u_exact = exact_channel_decay(z_centers, h_chan, nu_air, t_final, u0)
            max_err = float(np.max(np.abs(u_prof - u_exact)))
            l2_rel = float(np.linalg.norm(u_prof - u_exact) / np.linalg.norm(u_exact))
            print(f"  [if2_mom_les_predict] laminar check: max(nu_sgs)={nu_sgs_max:.2e}, "
                  f"max|u - u_exact|={max_err:.4e}, rel_L2={l2_rel*100:.3f}%")
            assert nu_sgs_max < 1e-10, f"Vreman nu_sgs should vanish in 1D shear, got {nu_sgs_max}"
            assert l2_rel < 0.01, f"Laminar no-slip channel profile mismatch vs analytical Fourier: {l2_rel*100:.3f}%"
    print("  [PASS] Test 2b\n")


def main() -> int:
    lam_bin = find_lam_bin(ROOT)
    print(f"Using lam CLI: {lam_bin}")
    print(f"Corpus:        {CORPUS}\n")
    with tempfile.TemporaryDirectory(prefix="test_interfoam_p1_3_5_") as work_dir:
        test_p1_3_air_water_shear(lam_bin, work_dir)
        test_p1_3_dambreak_pipeline(lam_bin, work_dir)
        test_p1_5_newton_third_law(lam_bin, work_dir)
        test_p1_5_boundary_layer(lam_bin, work_dir)
    print("ALL P1-3 / P1-4 / P1-5 INTERFOAM PHYSICS VERIFICATION TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
