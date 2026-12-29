#!/usr/bin/env python3
"""
Automated physics & numerics verification for REVIEW.md fixes in `lam_seakeeping/seakeeping.lam`:
  1. P1-6: Cut-cell VOF `(1 - chi)` fluid-volume factor & single-power aperture flux:
     - Partially solid channel (`chi = 0.5`) advects a water slug at 1.0x physical speed (not 0.5x/0.25x)
       and matches the pure-fluid (`chi = 0`) translation while conserving `sum((1 - chi) * alpha) * dx^3`.
     - `sk6_forces_moments` reports the exact same conserved fluid volume `sum(fl * (1 - chi) * alpha * dx^3)`.
     - Fixed-hull still water (`<= 1e-5`), fixed-hull active dam-break sloshing (`<= 1e-3`), and
       frozen-geometry piston velocity (`vz = -0.25 m/s`, constant `hull_z`, `<= 5e-4`) conserve
       cut-cell water volume with zero runtime faults.
     - True moving-pose heaving hull (advancing `hull_z += vz * dt` every step so `chi` changes) is
       measured and reported explicitly as a diagnostic for the remaining `chi_old` P1-6 follow-up.
  2. P3: Wave kinematics delegated to `stdlib.waves` (`waveChPr`, `waveEtaFiniteDepth`, `waveHypVel`):
     - Shallow-water `waveChPr` at `kh = 0.001` returns `1.0` (not `1.0499`).
     - Intermediate-depth (`kh = 1.0`) 2nd-order Stokes harmonic matches finite-depth `c2 = 1.36948` (2.74x deep).
     - Deep-water (`kh = 10.0`) smoothly approaches `c2 = 0.5`.
  3. P1-3 / P1-4: `sk2_mom_sa_predict` explicit 3D diffusive-CFL cap `max(0, 0.08 * dx^2 / dt - nuMol)`
     scales cleanly as `dx^2 / dt` (`[m^2/s]`) and remains stable across 833:1 air-water jumps.
  4. P1-2: `sk5_vel_correct` CFL-derived velocity ceiling `uCap = 0.5 * dx / dt` preserves `U_inf = 12 m/s`
     (no hard-coded `+/-7.5 m/s` truncation) while capping extreme velocity spikes at `uCap`.
  5. Tank-wall contact: `sk6_forces_moments` counts only wetted surface on a craft touching a side wall or the floor:
     - Still-water force and moment on a box against each wall match the pressure on its exposed sides.
     - A Wigley hull grounded on the floor, through the real `sk0_sdf_hull` geometry, gets the right force and trim moment.
"""
from __future__ import annotations

import contextlib
import io
import math
import os
import subprocess
import sys
import tempfile
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)

from gen_lam_interfoam import sdf_face_openings
from gen_lam_seakeeping import euler_zyx_to_quat, hull_sdf_phi_py
from lam_cli import find_lam_bin
from lam_sim import check_tank_size, check_volume_drift, check_wall_clearance, compile_kernel, compile_pipeline, parse_fault_bits
from sdf_brick_py import build_two_level_brick_py
from stretched_grid import make_stretched_axis, make_stretched_grid_3d
from validate_interfoam_sdf import pack_two_level_dims_f32, pack_two_level_geom_f32
import validate_seakeeping_6dof as v6

SK_CORPUS = os.path.join(ROOT, "lam_seakeeping", "seakeeping.lay")
SK_FSI_CORPUS = os.path.join(ROOT, "lam_seakeeping", "seakeeping_fsi_grad.lay")
GRAV = 9.81
RHO_W = 1000.0
RHO_A = 1.2
DRHO = 998.8
MU_W = 1.0e-3
MU_A = 1.8e-5


def make_cfg31(
    dt=0.004,
    dx=0.05,
    u_inf=0.0,
    c_alpha=1.0,
    omega_j=0.78,
    beta_hb=0.42,
    w_amp=0.0,
    w_kx=2.0,
    w_ky=0.0,
    w_om0=4.4,
    w_phase=0.0,
    w_h=0.40,
    hull_z=20.0,
    hull_vz=0.0,
):
    return [
        dt, dx, u_inf, c_alpha, omega_j, beta_hb,
        w_amp, w_kx, w_ky, w_om0, w_phase, w_h,
        0.30, 0.12, 0.06, 0.05, 0.0, 0.85 * dx,
        0.0, 0.0, hull_z, 1.0, 0.0, 0.0, 0.0,
        0.0, 0.0, hull_vz, 0.0, 0.0, 0.0,
    ]


def write_sk_input(path, cells, dims, cfg31, with_sea=True):
    nx, ny, nz = dims
    tail_list = [float(nx), float(ny), float(nz)] + [float(v) for v in cfg31]
    if with_sea:
        tail_list += [0.0] * 161
    tail = np.array(tail_list, dtype=np.float32)
    with open(path, "wb") as f:
        cells.astype(np.float32).ravel().tofile(f)
        tail.tofile(f)


def read_sk_state(path, dims):
    nx, ny, nz = dims
    return np.fromfile(path, dtype=np.float32).reshape((nx, ny, nz, 17))


def open_water_vol(st, dx):
    fl_act = ((st[..., 2] > -1.125) & (st[..., 3] > -0.45 * dx)).astype(np.float64)
    return float(np.sum(fl_act * np.maximum(1.0 - st[..., 4], 0.10) * st[..., 0], dtype=np.float64) * (dx ** 3))


def test_cutcell_advection_speed_and_sk6_vol(lam_bin, work_dir):
    print("=== [Test 1] P1-6 Cut-cell advection speed (chi=0.5 vs chi=0.0) & sk6 waterVol ===")
    nx, ny, nz = 32, 3, 3
    dims = (nx, ny, nz)
    n_cells = nx * ny * nz
    dx, dt = 0.05, 0.004
    u0 = 1.0
    steps = 25  # physical displacement = 1.0 * 25 * 0.004 = 0.10 m = 2.0 * dx
    expected_dx = u0 * steps * dt

    ix, iy, iz = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    x = (ix + 0.5) * dx
    y = (iy + 0.5) * dx
    # Set z = 0 so gz = 0 identically: isolates pure VOF advection from hydrostatic gravity slump
    z = np.zeros((nx, ny, nz), dtype=np.float32)

    pdir = os.path.join(work_dir, "t1_advect")
    pipe_c, _ = compile_pipeline(lam_bin, SK_CORPUS, "sk5_vof_vel_step:1", n_cells, pdir, build_metal=False)
    sk6_dir = os.path.join(work_dir, "t1_sk6")
    compile_kernel(lam_bin, SK_CORPUS, "sk6_forces_moments", sk6_dir, dims=f"N={n_cells}", build_metal=False)
    sk6_bin = os.path.join(sk6_dir, "bench_c")

    cfg31 = make_cfg31(dt=dt, dx=dx, u_inf=u0, c_alpha=1.0, hull_z=50.0)

    shifts = {}
    for label, chi_val in [("fluid_chi0", 0.0), ("cut_chi05", 0.5)]:
        alpha = np.where((ix >= 6) & (ix < 14), 1.0, 0.0).astype(np.float32)
        nu_t = np.full((nx, ny, nz), 1e-5, dtype=np.float32)
        bc = np.zeros((nx, ny, nz), dtype=np.float32)
        phi = np.full((nx, ny, nz), 0.0 if chi_val > 0.0 else 10.0 * dx, dtype=np.float32)
        chi = np.full((nx, ny, nz), chi_val, dtype=np.float32)
        op_val = np.full((nx, ny, nz), 1.0 - chi_val, dtype=np.float32)
        u = np.full((nx, ny, nz), u0, dtype=np.float32)
        zeros = np.zeros((nx, ny, nz), dtype=np.float32)
        cells = np.stack(
            [alpha, nu_t, bc, phi, chi, x, y, z, u, zeros, zeros, zeros, zeros, zeros, op_val, op_val, op_val],
            axis=-1,
        )

        in_bin = os.path.join(pdir, f"{label}_in.bin")
        out_bin = os.path.join(pdir, f"{label}_out.bin")
        write_sk_input(in_bin, cells, dims, cfg31, with_sea=True)
        r = subprocess.run([pipe_c, in_bin, out_bin, str(steps)], capture_output=True, text=True, check=True)
        parse_fault_bits(r.stdout, label)

        st = read_sk_state(out_bin, dims)
        w0 = np.maximum(1.0 - cells[..., 4], 0.10) * cells[..., 0]
        w1 = np.maximum(1.0 - st[..., 4], 0.10) * st[..., 0]
        xcm0 = float(np.sum(x * w0, dtype=np.float64) / np.sum(w0, dtype=np.float64))
        xcm1 = float(np.sum(x * w1, dtype=np.float64) / np.sum(w1, dtype=np.float64))
        dx_cm = xcm1 - xcm0
        speed_ratio = dx_cm / expected_dx
        vol0 = open_water_vol(cells, dx)
        vol1 = open_water_vol(st, dx)
        rel_vol = check_volume_drift(vol0, vol1, 1e-5, label)

        # Verify sk6_forces_moments waterVol matches conserved sum((1 - chi) * alpha) * dx^3
        sk6_in = os.path.join(sk6_dir, f"{label}_sk6_in.bin")
        sk6_out = os.path.join(sk6_dir, f"{label}_sk6_out.bin")
        write_sk_input(sk6_in, st, dims, cfg31, with_sea=False)
        r6 = subprocess.run([sk6_bin, sk6_in, sk6_out, "1"], capture_output=True, text=True, check=True)
        parse_fault_bits(r6.stdout, f"{label}/sk6")
        wrench = np.fromfile(sk6_out, dtype=np.float32)
        sk6_vol = float(wrench[0])
        rel_sk6 = abs(sk6_vol - vol1) / vol1
        if rel_sk6 > 1e-5:
            raise RuntimeError(f"[{label}] sk6 waterVol={sk6_vol:.6e} != open_water_vol={vol1:.6e}")

        print(
            f"  [{label:10s}] dx_cm={dx_cm:.5f} m (expected {expected_dx:.5f} m, speed={speed_ratio:.4f}x) | "
            f"dV/V0={rel_vol:+.3e} | sk6_vol_err={rel_sk6:.2e}"
        )
        if abs(speed_ratio - 1.0) > 0.02:
            raise RuntimeError(f"[{label}] Cut-cell advection speed mismatch: {speed_ratio:.4f}x != 1.0x")
        shifts[label] = dx_cm

    parity = abs(shifts["cut_chi05"] - shifts["fluid_chi0"]) / expected_dx
    if parity > 0.02:
        raise RuntimeError(f"Cut-cell vs pure-fluid advection mismatch: {parity:.4e}")
    print(f"  -> Cut-cell (chi=0.5) vs pure-fluid (chi=0.0) speed parity: {parity:.4e} (PASS)")


def test_cutcell_hull_conservation(lam_bin, work_dir):
    print("\n=== [Test 2] P1-6 Cut-cell volume conservation (fixed hull, frozen-geom piston, moving-pose diagnostic) ===")
    nx, ny, nz = 12, 6, 8
    dims = (nx, ny, nz)
    n_cells = nx * ny * nz
    dx, dt = 0.05, 0.004
    ix, iy, iz = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    x = (-0.5 * nx + ix + 0.5) * dx
    y = (-0.5 * ny + iy + 0.5) * dx
    z = (-0.5 * nz + iz + 0.5) * dx

    sched = "sk0_sdf_hull:1,sk2_mom_sa_predict:1,sk3_prgh_rhs_init:1,sk4_prgh_poisson:14,sk5_vof_vel_step:1"
    pdir = os.path.join(work_dir, "t2_hull")
    pipe_c, _ = compile_pipeline(lam_bin, SK_CORPUS, sched, n_cells, pdir, build_metal=False)

    def run_case(tag, dam, hull_vz, steps, max_drift, expected_rel=None):
        bc = np.zeros((nx, ny, nz), dtype=np.float32)
        if dam:
            bc[0, :, :] = -1.25
            bc[-1, :, :] = -1.25
            bc[:, 0, :] = -1.25
            bc[:, -1, :] = -1.25
        bc[:, :, 0] = -1.25
        bc[:, :, -1] = -2.0
        fl = (bc > -1.125).astype(np.float32)
        if dam:
            alpha = np.where((x <= 0.02) & (iz <= 4), 1.0, 0.0).astype(np.float32) * fl
            prgh0 = (DRHO * alpha * GRAV * z * fl).astype(np.float32)
        else:
            alpha = np.where(iz <= 3, 1.0, 0.0).astype(np.float32) * fl
            z_surf = 0.5 * (float(z[0, 0, 3]) + float(z[0, 0, 4]))
            prgh0 = np.where(iz <= 3, DRHO * GRAV * z_surf, 0.0).astype(np.float32) * fl
        zeros = np.zeros((nx, ny, nz), dtype=np.float32)
        ones = np.ones((nx, ny, nz), dtype=np.float32)
        nu_t = (1e-5 * fl).astype(np.float32)
        cells = np.stack(
            [alpha, nu_t, bc, ones, zeros, x, y, z, zeros, zeros, zeros, prgh0, prgh0, zeros, ones, ones, ones],
            axis=-1,
        )
        cfg31 = make_cfg31(dt=dt, dx=dx, hull_z=0.0, hull_vz=hull_vz)
        in_bin = os.path.join(pdir, f"{tag}_in.bin")
        out1 = os.path.join(pdir, f"{tag}_out1.bin")
        outn = os.path.join(pdir, f"{tag}_out{steps}.bin")
        write_sk_input(in_bin, cells, dims, cfg31, with_sea=True)
        r1 = subprocess.run([pipe_c, in_bin, out1, "1"], capture_output=True, text=True, check=True)
        rn = subprocess.run([pipe_c, in_bin, outn, str(steps)], capture_output=True, text=True, check=True)
        parse_fault_bits(r1.stdout, f"{tag}/step1")
        parse_fault_bits(rn.stdout, f"{tag}/step{steps}")
        s1 = read_sk_state(out1, dims)
        sn = read_sk_state(outn, dims)
        if not np.all(np.isfinite(sn)) or float(np.min(sn[..., 0])) < 0.0 or float(np.max(sn[..., 0])) > 1.0:
            raise RuntimeError(f"[{tag}] Bounds/finiteness violated")
        v1 = open_water_vol(s1, dx)
        vn = open_water_vol(sn, dx)
        if expected_rel is not None:
            rel = (vn - v1) / v1
            exp_val = expected_rel(v1) if callable(expected_rel) else expected_rel
            if abs(rel - exp_val) > max_drift:
                raise RuntimeError(
                    f"[{tag}] Pumped water volume drift mismatch: rel={rel:+.4e}, "
                    f"expected={exp_val:+.4e} (|diff|={abs(rel - exp_val):.3e} > tol={max_drift:.1e})"
                )
        else:
            rel = check_volume_drift(v1, vn, max_drift, tag)
        umax = float(np.max(np.abs(sn[..., 8:11])))
        n_cut = int(np.sum((sn[..., 4] > 0.01) & (sn[..., 4] < 0.99)))
        if expected_rel is not None:
            exp_val = expected_rel(v1) if callable(expected_rel) else expected_rel
            print(
                f"  [{tag:16s}] {steps:2d} steps ({n_cut} cut cells): max|u|={umax:.3e} m/s, "
                f"dV/V1={rel:+.3e} vs expected={exp_val:+.3e} (|err|={abs(rel - exp_val):.2e} <= {max_drift:.0e} PASS)"
            )
        else:
            print(f"  [{tag:16s}] {steps:2d} steps ({n_cut} cut cells): max|u|={umax:.3e} m/s, dV/V1={rel:+.3e} (gate <= {max_drift:.0e} PASS)")
        return sn, umax

    _, u_rest = run_case("fixed_hull_rest", dam=False, hull_vz=0.0, steps=15, max_drift=1e-5)
    if u_rest > 1e-4:
        raise RuntimeError(f"Fixed-hull still water disturbed: max|u|={u_rest:.3e}")
    run_case("fixed_hull_dam", dam=True, hull_vz=0.0, steps=20, max_drift=1e-3)
    # Frozen-geometry piston velocity: pipe_c holds cfg (and hull_z/chi) constant while sk3 injects `hap * u_body`
    # and sk5's Reynolds-transport `-aCur * divPhi` prevents spurious air ingestion under the keel, so water
    # volume rises by the exact pumped piston displacement A_wp * |vz| * (steps - 1) * dt.
    a_wp_mini = (2.0 / 3.0) * 0.30 * 0.12  # exact Wigley waterplane area for L=0.30, B=0.12
    run_case(
        "frozen_piston", dam=False, hull_vz=-0.25, steps=15, max_drift=1e-3,
        expected_rel=lambda v1: (a_wp_mini * 0.25 * 14 * dt) / v1,
    )

    # True moving-pose heaving hull diagnostic: advance `hull_z += hull_vz * dt` each step so `sk0_sdf_hull`
    # actually moves `(phi, chi, open)` across cells. Verifies stability, bounds, fault=0x0, and moving-boundary conservation.
    bc = np.zeros((nx, ny, nz), dtype=np.float32)
    bc[:, :, 0] = -1.25
    bc[:, :, -1] = -2.0
    fl = (bc > -1.125).astype(np.float32)
    alpha = np.where(iz <= 3, 1.0, 0.0).astype(np.float32) * fl
    z_surf = 0.5 * (float(z[0, 0, 3]) + float(z[0, 0, 4]))
    prgh0 = np.where(iz <= 3, DRHO * GRAV * z_surf, 0.0).astype(np.float32) * fl
    zeros = np.zeros((nx, ny, nz), dtype=np.float32)
    ones = np.ones((nx, ny, nz), dtype=np.float32)
    nu_t = (1e-5 * fl).astype(np.float32)
    cur_cells = np.stack(
        [alpha, nu_t, bc, ones, zeros, x, y, z, zeros, zeros, zeros, prgh0, prgh0, zeros, ones, ones, ones],
        axis=-1,
    )
    hull_vz = -0.25
    hull_z = 0.0
    moving_steps = 20
    in_step = os.path.join(pdir, "moving_pose_in.bin")
    out_step = os.path.join(pdir, "moving_pose_out.bin")
    v_start = None
    chi_start = None
    for s in range(moving_steps):
        cfg_s = make_cfg31(dt=dt, dx=dx, hull_z=hull_z, hull_vz=hull_vz)
        write_sk_input(in_step, cur_cells, dims, cfg_s, with_sea=True)
        rs = subprocess.run([pipe_c, in_step, out_step, "1"], capture_output=True, text=True, check=True)
        parse_fault_bits(rs.stdout, f"moving_pose/step{s + 1}")
        cur_cells = read_sk_state(out_step, dims)
        if not np.all(np.isfinite(cur_cells)) or float(np.min(cur_cells[..., 0])) < 0.0 or float(np.max(cur_cells[..., 0])) > 1.0:
            raise RuntimeError(f"[moving_pose] Bounds/finiteness violated at step {s + 1}")
        if s == 0:
            v_start = open_water_vol(cur_cells, dx)
            chi_start = cur_cells[..., 4].copy()
        hull_z += hull_vz * dt
    v_end = open_water_vol(cur_cells, dx)
    rel_mov = check_volume_drift(v_start, v_end, 5e-3, "moving_pose")
    dchi_max = float(np.max(np.abs(cur_cells[..., 4] - chi_start)))
    umax_mov = float(np.max(np.abs(cur_cells[..., 8:11])))
    if dchi_max < 0.05:
        raise RuntimeError(f"[moving_pose] Expected geometry to move significantly, max|d_chi|={dchi_max:.3e}")
    print(
        f"  [moving_pose     ] {moving_steps:2d} steps (dz={hull_vz * moving_steps * dt:+.3f}m, max|d_chi|={dchi_max:.3f}): "
        f"fault=0x0, max|u|={umax_mov:.3e} m/s, dV/V1={rel_mov:+.3e} (gate <= 5e-3 PASS)"
    )


def test_wave_kinematics(lam_bin, work_dir):
    print("\n=== [Test 3] P3 Wave kinematics via stdlib.waves (waveChPr & waveEtaFiniteDepth) ===")
    nx, ny, nz = 4, 3, 4
    dims = (nx, ny, nz)
    n_cells = nx * ny * nz
    dx, dt = 0.05, 0.004

    sk3_dir = os.path.join(work_dir, "t3_sk3")
    compile_kernel(lam_bin, SK_CORPUS, "sk3_prgh_rhs_init", sk3_dir, dims=f"N={n_cells}", build_metal=False)
    sk3_bin = os.path.join(sk3_dir, "bench_c")

    sk1b_dir = os.path.join(work_dir, "t3_sk1b")
    compile_kernel(lam_bin, SK_CORPUS, "sk1b_cicsam_advance", sk1b_dir, dims=f"N={n_cells}", build_metal=False)
    sk1b_bin = os.path.join(sk1b_dir, "bench_c")

    def eval_wave_cell(tag, wk, depth, amp, psi, z_pt):
        # Single wave-maker grid with spIn = 1.0 everywhere so sk3 outputs pClean = prghWave
        # and sk1b outputs aNew = waveAlphaOf(z_pt, eta).
        ix, iy, iz = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
        x = np.zeros((nx, ny, nz), dtype=np.float32)
        y = np.zeros((nx, ny, nz), dtype=np.float32)
        z = np.full((nx, ny, nz), z_pt, dtype=np.float32)
        bc = np.ones((nx, ny, nz), dtype=np.float32)  # spIn = 1.0
        zeros = np.zeros((nx, ny, nz), dtype=np.float32)
        ones = np.ones((nx, ny, nz), dtype=np.float32)
        cells = np.stack(
            [zeros, zeros, bc, ones, zeros, x, y, z, zeros, zeros, zeros, zeros, zeros, zeros, ones, ones, ones],
            axis=-1,
        )
        # psi = w_kx * x + w_ky * y - w_phase; at x=y=0, w_phase = -psi
        om0 = math.sqrt(GRAV * wk * math.tanh(wk * depth))
        cfg31 = make_cfg31(dt=dt, dx=dx, w_amp=amp, w_kx=wk, w_ky=0.0, w_om0=om0, w_phase=-psi, w_h=depth)

        in3 = os.path.join(sk3_dir, f"{tag}_in.bin")
        out3 = os.path.join(sk3_dir, f"{tag}_out.bin")
        write_sk_input(in3, cells, dims, cfg31, with_sea=True)
        r3 = subprocess.run([sk3_bin, in3, out3, "1"], capture_output=True, text=True, check=True)
        parse_fault_bits(r3.stdout, f"{tag}/sk3")
        p_wave = float(read_sk_state(out3, dims)[1, 1, 1, 11])

        in1b = os.path.join(sk1b_dir, f"{tag}_in.bin")
        out1b = os.path.join(sk1b_dir, f"{tag}_out.bin")
        write_sk_input(in1b, cells, dims, cfg31, with_sea=True)
        r1b = subprocess.run([sk1b_bin, in1b, out1b, "1"], capture_output=True, text=True, check=True)
        parse_fault_bits(r1b.stdout, f"{tag}/sk1b")
        a_wave = float(read_sk_state(out1b, dims)[1, 1, 1, 0])
        return p_wave, a_wave

    # 3a. Shallow water: kh = 0.001 => cosh(k*(z+h))/cosh(kh) = 1.0000 (old max(kh,0.05) gave 1.0499)
    h_sh = 0.40
    k_sh = 0.001 / h_sh
    amp_sh = 1.0e-5  # tiny amplitude so Stokes 2nd order is negligible and Ur << 1
    p_sh, a_sh = eval_wave_cell("shallow_kh0001", k_sh, h_sh, amp_sh, psi=0.0, z_pt=-0.10)
    assert abs(a_sh - 1.0) < 1e-6
    kh = k_sh * h_sh
    c2_sh = math.cosh(kh) * (2.0 + math.cosh(2.0 * kh)) / (4.0 * (math.sinh(kh) ** 3))
    eta_sh_exact = amp_sh + c2_sh * k_sh * (amp_sh ** 2)
    ch_pr_got = p_sh / (RHO_W * GRAV * eta_sh_exact)
    ch_pr_exact = math.cosh(k_sh * (-0.10 - eta_sh_exact + h_sh)) / math.cosh(kh)
    err_sh = abs(ch_pr_got - ch_pr_exact)
    print(f"  [shallow kh=0.001] waveChPr={ch_pr_got:.6f} vs exact={ch_pr_exact:.6f} (err={err_sh:.2e}, old bug=1.0499)")
    if err_sh > 1e-4:
        raise RuntimeError(f"Shallow-water waveChPr failed: got {ch_pr_got:.6f} vs {ch_pr_exact:.6f}")

    # 3b. Intermediate depth: kh = 1.0 => finite-depth c2 = 1.36948 (2.74x deep-water 0.5)
    h_int = 0.40
    k_int = 1.0 / h_int
    amp_int = 0.03
    c2_int_exact = math.cosh(1.0) * (2.0 + math.cosh(2.0)) / (4.0 * (math.sinh(1.0) ** 3))
    eta_int_exact = amp_int + c2_int_exact * k_int * (amp_int ** 2)
    eta_int_deep = amp_int + 0.5 * k_int * (amp_int ** 2)
    # Probe free-surface cell near z_pt = eta_int_exact so a_wave in (0, 1) directly recovers eta!
    _, a_int_fs = eval_wave_cell("interm_kh1_fs", k_int, h_int, amp_int, psi=0.0, z_pt=0.03)
    eta_int_got = 0.03 + (a_int_fs - 0.5) * dx
    err_int = abs(eta_int_got - eta_int_exact)
    print(
        f"  [interm  kh=1.0  ] eta_crest={eta_int_got:.6f} m vs finite-depth={eta_int_exact:.6f} m "
        f"(deep-only={eta_int_deep:.6f} m, c2={c2_int_exact:.5f}, err={err_int:.2e})"
    )
    if err_int > 1e-5:
        raise RuntimeError(f"Intermediate-depth Stokes 2nd-order mismatch: {eta_int_got:.6f} vs {eta_int_exact:.6f}")

    # 3c. Deep water: kh = 10.0 => smoothly reduces to deep-water c2 = 0.5
    h_dp = 0.40
    k_dp = 10.0 / h_dp
    amp_dp = 0.01
    eta_dp_exact = amp_dp + 0.5 * k_dp * (amp_dp ** 2)
    _, a_dp_fs = eval_wave_cell("deep_kh10_fs", k_dp, h_dp, amp_dp, psi=0.0, z_pt=0.01)
    eta_dp_got = 0.01 + (a_dp_fs - 0.5) * dx
    err_dp = abs(eta_dp_got - eta_dp_exact)
    print(f"  [deep    kh=10.0 ] eta_crest={eta_dp_got:.6f} m vs deep-exact={eta_dp_exact:.6f} m (err={err_dp:.2e})")
    if err_dp > 1e-5:
        raise RuntimeError(f"Deep-water Stokes 2nd-order mismatch: {eta_dp_got:.6f} vs {eta_dp_exact:.6f}")


def test_sa_diffusive_cfl_cap_and_stability(lam_bin, work_dir):
    print("\n=== [Test 4] P1-3/P1-4 sk2_mom_sa_predict diffusive-CFL cap scaling & 833:1 stability ===")
    nx, ny, nz = 6, 6, 6
    dims = (nx, ny, nz)
    n_cells = nx * ny * nz

    pdir = os.path.join(work_dir, "t4_sk2")
    pipe_c, _ = compile_pipeline(lam_bin, SK_CORPUS, "sk2_mom_sa_predict:1", n_cells, pdir, build_metal=False)

    ix, iy, iz = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    for tag, dx, dt in [("base_dx004_dt0002", 0.04, 0.002), ("4x_dt_dx004_dt0008", 0.04, 0.008), ("half_dx_dx002_dt0002", 0.02, 0.002)]:
        x = (ix + 0.5) * dx
        y = (iy + 0.5) * dx
        z = (iz + 0.5) * dx
        alpha = np.where(iz < 3, 1.0, 0.0).astype(np.float32)  # bottom half water, top half air
        nu_t = np.full((nx, ny, nz), 1.0, dtype=np.float32)    # deliberately far above cap
        chi = np.zeros((nx, ny, nz), dtype=np.float32)
        bc = np.zeros((nx, ny, nz), dtype=np.float32)
        ones = np.ones((nx, ny, nz), dtype=np.float32)
        u = np.where(iz < 3, 1.0, -1.0).astype(np.float32)     # sharp 833:1 air-water shear layer
        zeros = np.zeros((nx, ny, nz), dtype=np.float32)
        cells = np.stack(
            [alpha, nu_t, bc, ones, chi, x, y, z, u, zeros, zeros, zeros, zeros, zeros, ones, ones, ones],
            axis=-1,
        )
        cfg31 = make_cfg31(dt=dt, dx=dx, hull_z=50.0)

        in_bin = os.path.join(pdir, f"{tag}_in.bin")
        out1 = os.path.join(pdir, f"{tag}_out1.bin")
        write_sk_input(in_bin, cells, dims, cfg31, with_sea=True)
        r = subprocess.run([pipe_c, in_bin, out1, "1"], capture_output=True, text=True, check=True)
        parse_fault_bits(r.stdout, tag)
        st = read_sk_state(out1, dims)

        nu_w_got = float(st[3, 3, 1, 1])
        nu_a_got = float(st[3, 3, 4, 1])
        nu_w_cap = max(0.0, 0.08 * (dx ** 2) / dt - MU_W / RHO_W)
        nu_a_cap = max(0.0, 0.08 * (dx ** 2) / dt - MU_A / RHO_A)
        rel_w = abs(nu_w_got - nu_w_cap) / nu_w_cap
        rel_a = abs(nu_a_got - nu_a_cap) / nu_a_cap
        print(
            f"  [{tag:20s}] nuT_water={nu_w_got:.6f} (cap={nu_w_cap:.6f}), "
            f"nuT_air={nu_a_got:.6f} (cap={nu_a_cap:.6f})"
        )
        if rel_w > 1e-4 or rel_a > 1e-4:
            raise RuntimeError(f"[{tag}] Diffusive-CFL cap mismatch: rel_w={rel_w:.3e}, rel_a={rel_a:.3e}")

        # 30-step explicit stability test across the 833:1 air-water shear interface
        out30 = os.path.join(pdir, f"{tag}_out30.bin")
        r30 = subprocess.run([pipe_c, in_bin, out30, "30"], capture_output=True, text=True, check=True)
        parse_fault_bits(r30.stdout, f"{tag}/30steps")
        st30 = read_sk_state(out30, dims)
        umax30 = float(np.max(np.abs(st30[..., 8:11])))
        if not np.all(np.isfinite(st30)) or umax30 > 1.05:
            raise RuntimeError(f"[{tag}] 30-step air-water viscous instability: max|u|={umax30:.3e}")
        print(f"    -> 30-step 833:1 air-water shear stability OK: max|u|={umax30:.4f} m/s (bounded <= 1.0 m/s)")


def test_sk5_cfl_velocity_cap(lam_bin, work_dir):
    print("\n=== [Test 5] #174 sk5_vel_correct CFL-derived overflow ceiling (uCap = 2.5*dx/dt) ===")
    nx, ny, nz = 6, 4, 4
    dims = (nx, ny, nz)
    n_cells = nx * ny * nz
    dx, dt = 0.10, 0.002  # uCap = 2.5 * 0.10 / 0.002 = 125.0 m/s (>> legacy 7.5 m/s & 25.0 m/s)
    u_cap_expected = 2.5 * dx / dt

    pdir = os.path.join(work_dir, "t5_sk5")
    pipe_c, _ = compile_pipeline(lam_bin, SK_CORPUS, "sk5_vel_correct:1", n_cells, pdir, build_metal=False)

    ix, iy, iz = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    x = (ix + 0.5) * dx
    y = (iy + 0.5) * dx
    z = np.zeros((nx, ny, nz), dtype=np.float32)

    for tag, u_in, u_expected in [
        ("high_speed_12ms", 12.0, 12.0),
        ("high_speed_100ms", 100.0, 100.0),
        ("extreme_spike_500ms", 500.0, u_cap_expected),
    ]:
        alpha = np.ones((nx, ny, nz), dtype=np.float32)
        nu_t = np.full((nx, ny, nz), 1e-5, dtype=np.float32)
        chi = np.zeros((nx, ny, nz), dtype=np.float32)
        bc = np.zeros((nx, ny, nz), dtype=np.float32)
        ones = np.ones((nx, ny, nz), dtype=np.float32)
        u = np.full((nx, ny, nz), u_in, dtype=np.float32)
        zeros = np.zeros((nx, ny, nz), dtype=np.float32)
        cells = np.stack(
            [alpha, nu_t, bc, ones, chi, x, y, z, u, zeros, zeros, zeros, zeros, zeros, ones, ones, ones],
            axis=-1,
        )
        cfg31 = make_cfg31(dt=dt, dx=dx, u_inf=12.0, hull_z=50.0)

        in_bin = os.path.join(pdir, f"{tag}_in.bin")
        out_bin = os.path.join(pdir, f"{tag}_out.bin")
        write_sk_input(in_bin, cells, dims, cfg31, with_sea=True)
        r = subprocess.run([pipe_c, in_bin, out_bin, "1"], capture_output=True, text=True, check=True)
        parse_fault_bits(r.stdout, tag)
        u_got = float(read_sk_state(out_bin, dims)[3, 2, 2, 8])
        err = abs(u_got - u_expected)
        print(f"  [{tag:20s}] u_in={u_in:6.1f} m/s -> u_out={u_got:6.3f} m/s (expected {u_expected:6.3f}, uCap={u_cap_expected:.1f})")
        if err > 1e-4:
            raise RuntimeError(f"[{tag}] Velocity ceiling mismatch: got {u_got:.6f}, expected {u_expected:.6f}")


def still_water_cells(dims, dx, origin, p0=0.0):
    """Tank with walls on the floor, lid and sides, water below z = 0 and an extra pressure `p0` everywhere."""
    x, y, z = np.meshgrid(*[o + (np.arange(n) + 0.5) * dx for o, n in zip(origin, dims)], indexing="ij")
    cells = np.zeros(dims + (17,), dtype=np.float32)
    bc = cells[..., 2]
    bc[:, [0, -1], :] = bc[:, :, [0, -1]] = -1.25
    fl = bc > -1.125
    cells[..., 0] = np.clip(0.5 - z / dx, 0.0, 1.0) * fl
    cells[..., 1] = 1.0e-4 * fl
    cells[..., 3] = 10.0 * dx
    cells[..., 5:8] = np.stack([x, y, z], axis=-1)
    cells[..., 11] = cells[..., 12] = p0 * fl
    cells[..., 14:17] = 1.0
    return cells, fl


def run_sk6(sk6_dir, cells, dims, cfg31):
    in_p, out_p = os.path.join(sk6_dir, "in.bin"), os.path.join(sk6_dir, "out.bin")
    write_sk_input(in_p, cells, dims, cfg31, with_sea=False)
    subprocess.run([os.path.join(sk6_dir, "bench_c"), in_p, out_p, "1"], capture_output=True, text=True, check=True)
    out = np.fromfile(out_p, dtype=np.float32).astype(float)
    return out[2:5], out[5:8]


def test_tank_wall_contact(lam_bin, work_dir):
    print("=== [Test 5] Force and moment on a craft touching the tank walls ===")
    dims, dx = (24, 20, 24), 0.05
    n_cells = int(np.prod(dims))
    sk6_dir = os.path.join(work_dir, "t5_sk6")
    compile_kernel(lam_bin, SK_CORPUS, "sk6_forces_moments", sk6_dir, dims=f"N={n_cells}", build_metal=False)

    # 5a. Box against each wall. `far` puts a side beyond the wall, so that side is dry.
    far = 99.0
    origin = np.array([-0.6, -0.5, -1.0])
    cg = np.array([0.03, -0.02, -0.41])
    cfg31 = make_cfg31(dx=dx)
    cfg31[17:21] = [0.65 * dx, *cg]
    cases = {
        "free": ((8, 6, 6), (16, 14, 14)),
        "low side wall": ((8, -far, 6), (16, 9, 14)),
        "high side wall": ((8, 11, 6), (16, far, 14)),
        "floor": ((8, 6, -far), (16, 14, 9)),
        "floor, piercing": ((8, 6, -far), (16, 14, far)),
        "floor + side": ((8, -far, -far), (16, 9, 9)),
        # The bottom lies exactly on the floor, so the lowest body cells are half open but inactive.
        "floor, flush": ((8, 6, 1), (16, 14, 9)),
    }
    f_tol = 0.03 * RHO_W * GRAV * (8 * dx) ** 3  # 3% of the free box's displacement
    pts = [o + (np.arange(n) + 0.5) * dx for o, n in zip(origin, dims)]
    grid = np.meshgrid(*pts, indexing="ij")
    for name, (lo_c, hi_c) in cases.items():
        for shift in (0.0,) if "flush" in name else (0.0, 0.05, 0.3):
            lo = np.array([v if abs(v) == far else origin[a] + (v + shift) * dx for a, v in enumerate(lo_c)])
            hi = np.array([v if abs(v) == far else origin[a] + (v + shift) * dx for a, v in enumerate(hi_c)])

            def phi_at(off):
                q = np.stack([np.maximum(lo[a] - (grid[a] + off[a] * dx), grid[a] + off[a] * dx - hi[a]) for a in range(3)])
                return np.sqrt((np.maximum(q, 0.0) ** 2).sum(0)) + np.minimum(q.max(0), 0.0)

            for p0 in (0.0, 2000.0):
                cells, fl = still_water_cells(dims, dx, origin, p0)
                phi = phi_at((0.0, 0.0, 0.0))
                sig = np.clip(0.5 - phi / (2.0 * 0.65 * dx), 0.0, 1.0)
                cells[..., 3] = phi
                cells[..., 4] = sig * sig * (3.0 - 2.0 * sig) * fl
                cells[..., 14:17] = sdf_face_openings(phi_at, dx)
                cells[..., 11:13] *= (phi > -0.45 * dx)[..., None]
                force, moment = run_sk6(sk6_dir, cells, dims, cfg31)

                # Exact load: pressure on every side of the box that is inside the tank.
                w0 = origin + dx
                w1 = origin + (np.array(dims) - 1) * dx
                a, b = np.maximum(lo, w0), np.minimum(hi, w1)
                zs = a[2] + (np.arange(4000) + 0.5) / 4000 * (b[2] - a[2])
                f_ex, m_ex = np.zeros(3), np.zeros(3)
                for ax in range(3):
                    for side, end, sign in ((a, lo, 1.0), (b, hi, -1.0)):
                        if abs(end[ax]) == far or (ax == 2 and sign > 0 and end[2] <= w0[2] + 1e-9):
                            continue
                        zf = side[2:3] if ax == 2 else zs
                        pos = np.tile(0.5 * (a + b), (len(zf), 1))
                        pos[:, ax], pos[:, 2] = side[ax], zf
                        area = np.prod(np.delete(b - a, ax)) / len(zf)
                        df = np.zeros((len(zf), 3))
                        df[:, ax] = sign * area * (RHO_W * GRAV * np.maximum(-zf, 0.0) + p0)
                        f_ex += df.sum(0)
                        m_ex += np.cross(pos - cg, df).sum(0)
                print(
                    f"  [5a {name:15s} shift={shift:.2f} p0={p0:6.0f}] F={np.round(force, 1)} (exact {np.round(f_ex, 1)}) N"
                    f" | M={np.round(moment, 1)} (exact {np.round(m_ex, 1)}) N m"
                )
                assert np.abs(force - f_ex).max() < f_tol + 0.03 * p0 * (8 * dx) ** 2, f"{name}: wrong force"
                assert np.abs(moment - m_ex).max() < 0.5 * (f_tol + 0.03 * p0 * (8 * dx) ** 2), f"{name}: wrong moment"

    # 5b. A Wigley hull sunk through the tank floor, sampled by the real geometry kernel.
    dims, dx = (44, 24, 20), 0.03
    n_cells = int(np.prod(dims))
    sk0_dir, sk6_dir = os.path.join(work_dir, "t5_sk0_hull"), os.path.join(work_dir, "t5_sk6_hull")
    compile_kernel(lam_bin, SK_CORPUS, "sk0_sdf_hull", sk0_dir, dims=f"N={n_cells}", build_metal=False)
    compile_kernel(lam_bin, SK_CORPUS, "sk6_forces_moments", sk6_dir, dims=f"N={n_cells}", build_metal=False)
    origin = np.array([-0.66, -0.36, -0.48])
    floor = origin[2] + dx
    cells0, _ = still_water_cells(dims, dx, origin)
    for name, z_cg, pitch in (("level", -0.20, 0.0), ("pitched", -0.20, 0.10), ("clear of floor", -0.12, 0.0)):
        cfg31 = make_cfg31(dx=dx)
        cfg31[12:18] = [1.0, 0.36, 0.30, 0.40, 0.0, 0.65 * dx]
        cfg31[18:25] = [0.02, 0.0, z_cg, *euler_zyx_to_quat(0.0, pitch, 0.0)]
        in_p, out_p = os.path.join(sk0_dir, "in.bin"), os.path.join(sk0_dir, "out.bin")
        write_sk_input(in_p, cells0, dims, cfg31, with_sea=False)
        subprocess.run([os.path.join(sk0_dir, "bench_c"), in_p, out_p, "1"], capture_output=True, text=True, check=True)
        force, moment = run_sk6(sk6_dir, read_sk_state(out_p, dims), dims, cfg31)

        # Exact load: buoyancy of the submerged volume, less the pressure the contact patch on the floor does not get.
        h = 0.0125
        fz_ex = my_ex = contact = 0.0
        nz_ref = int(round(-floor / h))
        for x in np.arange(-0.6 + 0.5 * h, 0.6, h):
            for y in np.arange(-0.24 + 0.5 * h, 0.24, h):
                column = [RHO_W * GRAV * h ** 3 for k in range(nz_ref) if hull_sdf_phi_py(x, y, floor + (k + 0.5) * h, cfg31) < 0.0]
                dry = RHO_W * GRAV * -floor * h * h if hull_sdf_phi_py(x, y, floor, cfg31) < 0.0 else 0.0
                dfz = sum(column) - dry
                contact += dry
                fz_ex += dfz
                my_ex -= (x - cfg31[18]) * dfz
        print(f"  [5b hull {name:14s}] Fz={force[2]:+7.1f} (exact {fz_ex:+7.1f}, {contact:.0f} blocked by the floor) N | Fx={force[0]:+.1f} Fy={force[1]:+.2f} N | My={moment[1]:+.1f} (exact {my_ex:+.1f}) N m")
        # The contact patch is resolved to whole cells, so allow 10% of the push it blocks.
        assert abs(force[2] - fz_ex) < 10.0 + 0.1 * contact, f"hull {name}: vertical force {force[2]:.1f} N, expected {fz_ex:.1f} N"
        assert max(abs(force[0]), abs(force[1])) < 10.0, f"hull {name}: still water pushes it sideways"
        assert abs(moment[1] - my_ex) < 5.0, f"hull {name}: trim moment {moment[1]:.1f} N m, expected {my_ex:.1f} N m"
    print("  -> PASS\n")


def test_6dof_wall_hits(lam_bin, work_dir):
    print("=== [Test 6] In-kernel 6-DOF contact counter ===")
    dirs = {}
    for entry in ("sk_evolve_two_level_6dof_f64", "sk_step_two_level_6dof_f64"):
        dirs[entry] = os.path.join(work_dir, entry)
        compile_kernel(lam_bin, SK_FSI_CORPUS, entry, dirs[entry], dims="", io_dtype="f64", allow_cli_dims=True, build_metal=False)
    step_lib = v6.build_step_shared_lib(dirs["sk_step_two_level_6dof_f64"])
    hull = v6.build_wigley_brick()  # half beam 0.3 m, draft 0.1875 m

    dims, dx, dt, steps = (20, 10, 10), 0.24, 0.005, 3
    grid = v6.make_basin_grid(dims, dx, z_bot=-1.0, u_inf=0.0, open_x=True)
    phys = dict(
        rhoWater=1000.0, rhoAir=1.0, nu=1.0e-3, nuAlpha=1.0e-4,
        gammaBrink=60.0, uInf=0.0, gravZ=9.81, zRef=0.0, cAlphaSmooth=0.75, pcgMaxIt=120,
    )
    zero = (0.0, 0.0, 0.0)
    # The floor is at z = -0.76 m and the side walls at y = -0.96 m and +0.96 m.
    cases = {
        "clear": (zero, 0),
        "half a cell above the floor": ((0.0, 0.0, -0.76 + 0.1875 + 0.6 * dx), 0),
        "resting on the floor": ((0.0, 0.0, -0.76 + 0.1875), steps),
        "through the high side wall": ((0.0, 0.70, 0.0), steps),
        "through the low side wall": ((0.0, -0.70, 0.0), steps),
    }
    for name, (cg, expected) in cases.items():
        rigid = dict(cg=cg, quat=(1.0, 0.0, 0.0, 0.0), vel=zero, omega=zero, accEff=zero, alphaBEff=zero)
        cfg = dict(
            mass=150.0, inertiaB=(6.615, 84.375, 84.375), gammaRelax=0.45, omegaMoor=0.0,
            fTare=zero, mTare=zero, posLim=(0.35, 0.45, 0.14), cgRef=cg, dofMask=0,
        )
        args = (*grid, rigid, dims, dx, dt, steps, phys, cfg, hull)
        vals, dim_map = v6.pack_6dof_evolve_input(*args, eps_sdf=0.02)
        out, _ = v6.run_compiled(dirs["sk_evolve_two_level_6dof_f64"], "c", vals, dim_map, 23, work_dir)
        evolve_hits = v6.unpack_6dof_out(out)["wallHits"]
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            trace, _, _ = v6.run_step_trace(step_lib, *args, eps_sdf=0.02)
        step_hits = int(np.count_nonzero(trace[:, 27]))
        print(f"  [{name}] wallHits: evolve={evolve_hits}, step={step_hits} (expected {expected})")
        assert evolve_hits == step_hits == expected, f"{name}: evolve={evolve_hits}, step={step_hits}, expected {expected}"
        assert ("touched a tank wall" in err.getvalue()) == (expected > 0), f"{name}: stderr {err.getvalue()!r}"
    print("  -> PASS\n")


def test_check_wall_clearance():
    print("=== [Test 7] Host check of the gap between a body and the tank ===")
    dx = 0.1
    # (bc index, phi index, floats per cell, wall, atmosphere)
    for layout, (i_bc, i_phi, width, wall, air) in {
        "interfoam": (3, 4, 15, -1.0, -2.0), "seakeeping": (2, 3, 17, -1.25, -2.0),
    }.items():
        cells = np.zeros((14, 14, 12, width), dtype=np.float32)
        cells[:, 0, :, i_bc] = cells[:, -1, :, i_bc] = wall
        cells[:, :, -1, i_bc] = air
        cells[:, :, 0, i_bc] = wall
        cells[0, 1:-1, 1:-1, i_bc] = -0.4 if layout == "interfoam" else -1.0  # a beach, not a wall
        x, y, z = np.meshgrid(*(np.arange(n) + 0.5 for n in cells.shape[:3]), indexing="ij")

        def check(center, radius, **kw):
            """Sphere given in cells. The floor is at z = 1, the side walls at y = 1 and 13."""
            cells[..., i_phi] = dx * (np.sqrt((x - center[0]) ** 2 + (y - center[1]) ** 2 + (z - center[2]) ** 2) - radius)
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                gaps = check_wall_clearance(cells, dx, layout, **kw)
            return gaps, err.getvalue()

        gaps, err = check((6.5, 6.5, 6.5), 2.0)
        assert set(gaps) == {"-y", "+y", "floor"} and err == "", (gaps, err)
        assert np.allclose([gaps["floor"], gaps["-y"], gaps["+y"]], [3.5, 3.5, 4.5], atol=1e-4), gaps
        # Reaching the open top and the beach end is fine.
        assert check((1.5, 6.5, 9.5), 2.0)[1] == ""
        gaps, err = check((6.5, 6.5, 4.5), 2.0)
        assert "under 3 cells" in err and "floor (gap 1.5 cells)" in err and "touches" not in err, err
        gaps, err = check((6.5, 6.5, 2.5), 2.0, label="hull")
        assert gaps["floor"] < 0.0 and "WARNING [hull] body touches the tank: floor" in err, (gaps, err)
        assert check((6.5, 6.5, 2.5), 2.0, allow=("floor",))[1] == ""
        try:
            check((6.5, 6.5, 2.5), 2.0, raise_on_contact=True)
        except RuntimeError as e:
            assert "floor" in str(e)
        else:
            raise AssertionError("raise_on_contact did not raise")
    print("  -> PASS\n")


def test_check_tank_size():
    print("=== [Test 8] Host check of tank size relative to the hull (Issue #129) ===")

    def make_box_tank(nx, ny, nz, dx, water_cells, hx, hy, hz, layout="interfoam", single_phase=False):
        width = 15 if layout == "interfoam" else 17
        wall = -1.0 if layout == "interfoam" else -1.25
        i_bc = 3 if layout == "interfoam" else 2
        i_phi = 4 if layout == "interfoam" else 3
        cells = np.zeros((nx, ny, nz, width), dtype=np.float32)
        cells[:, 0, :, i_bc] = cells[:, -1, :, i_bc] = wall
        cells[:, :, 0, i_bc] = wall
        cells[:, :, -1, i_bc] = wall if single_phase else -2.0
        ix, iy, iz = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
        x = (ix + 0.5) * dx
        y = (iy + 0.5) * dx
        z = (iz - water_cells + 0.5) * dx
        if layout == "interfoam":
            cells[..., 2] = -1.0 if single_phase else (9.81 * z)
        else:
            cells[..., 5] = x
            cells[..., 6] = y
            cells[..., 7] = z
        fl = cells[..., i_bc] > (-0.5 if layout == "interfoam" else -1.125)
        cells[..., 0] = (1.0 if single_phase else (z < 0.0).astype(np.float32)) * fl
        cx, cy = 0.5 * nx * dx, 0.5 * ny * dx
        cz = (0.5 * nz - water_cells) * dx if single_phase else 0.0
        phi = np.maximum(np.maximum(np.abs(x - cx) - hx, np.abs(y - cy) - hy), np.abs(z - cz) - hz)
        cells[..., i_phi] = phi.astype(np.float32)
        return cells

    for layout in ("interfoam", "seakeeping"):
        # Original Wigley tank proportions (4.7 x 1.5 x 1.5 m, h = 0.80 m, L = 2.5 m, B = 0.25 m, T = 0.16 m)
        small = make_box_tank(56, 18, 18, 0.084, 10, 1.25, 0.125, 0.16, layout=layout)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            info_s = check_tank_size(small, 0.084, layout=layout, u_inf=1.24, label="wigley_small")
        assert info_s["confined"] is True, info_s
        assert "W/L=" in err.getvalue() and "h/L=" in err.getvalue() and "blockage=" in err.getvalue(), err.getvalue()

        # Opt-out silences stderr while preserving computed metrics & confined=True
        err_opt = io.StringIO()
        with contextlib.redirect_stderr(err_opt):
            info_opt = check_tank_size(
                small, 0.084, layout=layout, u_inf=1.24, allow_confined="narrow towing-tank comparison",
            )
        assert info_opt["confined"] is True and info_opt["opt_out_reason"] == "narrow towing-tank comparison"
        assert err_opt.getvalue() == "", err_opt.getvalue()

        # raise_on_confined raises RuntimeError
        try:
            check_tank_size(small, 0.084, layout=layout, u_inf=1.24, raise_on_confined=True)
        except RuntimeError as e:
            assert "W/L=" in str(e)
        else:
            raise AssertionError("raise_on_confined did not raise")

        # Wide/deep tank (wigley_wide proportions: 7.2 x 6.0 x 3.2 m, h = 2.5 m) passes with zero warnings
        wide = make_box_tank(60, 50, 26, 0.12, 21, 1.25, 0.125, 0.16, layout=layout)
        err_w = io.StringIO()
        with contextlib.redirect_stderr(err_w):
            info_w = check_tank_size(wide, 0.12, layout=layout, u_inf=1.24, label="wigley_wide")
        assert info_w["confined"] is False and err_w.getvalue() == "", (info_w, err_w.getvalue())

        # High speed in shallow water triggers depth Froude number warning
        err_fn = io.StringIO()
        with contextlib.redirect_stderr(err_fn):
            info_fn = check_tank_size(wide, 0.12, layout=layout, u_inf=4.0, label="fast_shallow")
        assert info_fn["confined"] is True and "Fn_h=" in err_fn.getvalue(), (info_fn, err_fn.getvalue())

        # Half-tank symmetry doubles effective W/L while keeping blockage unchanged
        half = make_box_tank(60, 18, 26, 0.12, 21, 1.25, 0.09, 0.16, layout=layout)
        info_full = check_tank_size(half, 0.12, layout=layout, u_inf=1.24, allow_confined="probe")
        err_sym = io.StringIO()
        with contextlib.redirect_stderr(err_sym):
            info_sym = check_tank_size(half, 0.12, layout=layout, u_inf=1.24, symmetry_wall="-y")
        assert math.isclose(info_sym["width_over_L"], 2.0 * info_full["width_over_L"], rel_tol=1e-9), (info_full, info_sym)
        assert math.isclose(info_sym["blockage"], info_full["blockage"], rel_tol=1e-9), (info_full, info_sym)
        assert info_full["confined"] is True and info_sym["confined"] is False and err_sym.getvalue() == "", (info_full, info_sym, err_sym.getvalue())

        # Single-phase submerged body ignores h/L and Fn_h while still checking W/L and blockage
        sp = make_box_tank(40, 30, 14, 0.10, 14, 0.50, 0.05, 0.05, layout=layout, single_phase=True)
        err_sp = io.StringIO()
        with contextlib.redirect_stderr(err_sp):
            info_sp = check_tank_size(sp, 0.10, layout=layout, u_inf=6.0)
        assert info_sp["has_free_surface"] is False and info_sp["confined"] is False and err_sp.getvalue() == ""

        # Wavy initial crest (alpha > 0.5 above z = 0) must not inflate still-water depth h
        wavy = wide.copy()
        wavy[:10, 1:-1, 21, 0] = 1.0  # flood 1 air layer with a wave crest
        info_wavy = check_tank_size(wavy, 0.12, layout=layout, u_inf=1.24)
        assert math.isclose(info_wavy["water_depth_m"], info_w["water_depth_m"], rel_tol=1e-9), (info_wavy, info_w)

        # Pre-sk0 buffer (phi > 0 everywhere) reports blockage=None unless hull_area_m2 is supplied
        pre = wide.copy()
        pre[..., 4 if layout == "interfoam" else 3] = 1.0
        info_pre = check_tank_size(pre, 0.12, layout=layout, u_inf=1.24, body_length_m=2.5)
        assert info_pre["hull_area_m2"] is None and info_pre["blockage"] is None, info_pre
        info_pre_area = check_tank_size(pre, 0.12, layout=layout, u_inf=1.24, body_length_m=2.5, hull_area_m2=0.5, allow_confined="probe")
        assert info_pre_area["blockage"] is not None and info_pre_area["confined"] is True, info_pre_area
    print("  -> PASS\n")


def test_stretched_curved_bilge_keel_sealing(lam_bin, work_dir):
    print("=== [Test 9] Curved hull + thin (<0.5 dy) curved bilge-keel 5-pt segment sealing ===")
    nx, ny, nz = 24, 16, 14
    dims = (nx, ny, nz)
    n_cells = nx * ny * nz
    cx, wx, _ = make_stretched_axis(nx, -0.48, 0.48, 0.06, max_ratio=1.14)
    cy, wy, _ = make_stretched_axis(ny, -0.20, 0.20, 0.05, max_ratio=1.14, snap_face=0.0)
    cz, wz, _ = make_stretched_axis(nz, -0.20, 0.06, 0.035, max_ratio=1.14, snap_face=0.0)
    pos, dxyz = make_stretched_grid_3d(cx, wx, cy, wy, cz, wz)
    dx_ref = float(np.cbrt(wx.min() * wy.min() * wz.min()))

    # Curved Wigley hull (L=1.2m, B=0.16m, T=0.10m) with symmetric curved thin bilge keels
    # (thickness = 1.2 cm = 0.24 * dy_min < 0.5 dy) whose lateral offset sweeps continuously
    # across cell faces and off-face interiors between y = 0.062 m and y = 0.088 m.
    L_h, B_h, T_h, F_h = 1.20, 0.16, 0.10, 0.08
    hull_cfg = make_cfg31(dt=0.003, dx=dx_ref, hull_z=0.0)
    hull_cfg[12], hull_cfg[13], hull_cfg[14], hull_cfg[15] = L_h, B_h, T_h, F_h
    bk_x0, bk_x1 = -0.42, 0.42
    bk_z0, bk_z1 = -0.17, -0.06
    bk_half_t = 0.006  # 1.2 cm total thickness (~0.24 * dy)

    def y_bk_fn(x_val):
        s = max(-1.0, min(1.0, x_val / 0.42))
        return 0.062 + 0.026 * math.cos(0.5 * math.pi * s)

    def hull_with_curved_bilge_keels_sdf(x_val, y_val, z_val):
        phi_hull = hull_sdf_phi_py(x_val, y_val, z_val, hull_cfg)
        ay = abs(y_val)
        yb = y_bk_fn(x_val)
        dx_o = max(bk_x0 - x_val, x_val - bk_x1, 0.0)
        dz_o = max(bk_z0 - z_val, z_val - bk_z1, 0.0)
        dy_o = max(abs(ay - yb) - bk_half_t, 0.0)
        if dx_o == 0.0 and dz_o == 0.0 and dy_o == 0.0:
            phi_bk = max(bk_x0 - x_val, x_val - bk_x1, bk_z0 - z_val, z_val - bk_z1, abs(ay - yb) - bk_half_t)
        else:
            phi_bk = math.sqrt(dx_o * dx_o + dy_o * dy_o + dz_o * dz_o)
        return min(phi_hull, phi_bk)

    bk = build_two_level_brick_py(
        hull_with_curved_bilge_keels_sdf,
        fine_dims=(65, 33, 33),
        fine_origin=(-0.64, 0.0, -0.22),
        fine_spacing=(0.02, 0.004, 0.01),
        coarse_dims=(17, 9, 9),
        coarse_origin=(-0.72, 0.0, -0.26),
        coarse_spacing=(0.09, 0.03, 0.05),
        block_size=8,
        band=0.06,
        sym_axis=1,
        sym_value=0.0,
    )
    bp, bs, bc_len = len(bk["pool_f32"]), len(bk["slots"]), len(bk["coarse_f32"])

    k0_dir = os.path.join(work_dir, "t9_sk0_seal")
    compile_kernel(
        lam_bin,
        SK_CORPUS,
        "sk0_sdf_stretched_two_level_hull",
        k0_dir,
        dims=f"N={n_cells},P={bp},S={bs},C={bc_len}",
        build_sim=False,
        build_metal=False,
    )

    st = np.zeros((nx, ny, nz, 20), dtype=np.float32)
    st[..., 0] = (pos[..., 2] < 0.0).astype(np.float32)
    st[..., 2] = 0.0
    st[0, :, :, 2] = -2.0
    st[-1, :, :, 2] = -2.0
    st[:, 0, :, 2] = -2.0
    st[:, -1, :, 2] = -2.0
    st[:, :, 0, 2] = -2.0
    st[:, :, -1, 2] = -1.25
    st[..., 3] = 1.0
    st[..., 5:8] = pos
    st[..., 14:17] = 1.0
    st[..., 17:20] = dxyz

    cfg31 = make_cfg31(dt=0.003, dx=dx_ref, hull_z=0.0)
    cfg31[17] = 0.85 * dx_ref
    ip0, op0 = os.path.join(k0_dir, "in.bin"), os.path.join(k0_dir, "out.bin")
    with open(ip0, "wb") as f:
        st.ravel().tofile(f)
        bk["pool_f32"].astype(np.float32).tofile(f)
        bk["slots"].astype(np.float32).tofile(f)
        bk["coarse_f32"].astype(np.float32).tofile(f)
        np.array(pack_two_level_dims_f32(bk), dtype=np.float32).tofile(f)
        np.array(pack_two_level_geom_f32(bk), dtype=np.float32).tofile(f)
        np.array([0.0], dtype=np.float32).tofile(f)
        np.array(cfg31, dtype=np.float32).tofile(f)
    res0 = subprocess.run([os.path.join(k0_dir, "bench_c"), ip0, op0, "1"], check=True, capture_output=True, text=True)
    assert parse_fault_bits(res0.stdout) == 0, res0.stdout

    out0 = np.fromfile(op0, dtype=np.float32).reshape((nx, ny, nz, 20))
    phi = out0[..., 3]
    open_y = out0[..., 15]

    # Check every interior (ix, iz) station where the thin curved bilge keel crosses between
    # two fluid cell centers (phi[iy] > 0 and phi[iy+1] > 0): open_y[iy] MUST be 0.0,
    # including off-face crossings where phi at the geometric face midpoint is strictly positive!
    crossings = 0
    off_face_crossings = 0
    leaks = 0
    for ix in range(1, nx - 1):
        xv = float(cx[ix])
        if not (bk_x0 + 0.04 <= xv <= bk_x1 - 0.04):
            continue
        yb = y_bk_fn(xv)
        for iz in range(1, nz - 1):
            zv = float(cz[iz])
            if not (bk_z0 + 0.02 <= zv <= bk_z1 - 0.02):
                continue
            for sign in (-1.0, 1.0):
                yt = sign * yb
                for iy in range(1, ny - 2):
                    if cy[iy] < yt < cy[iy + 1] and phi[ix, iy, iz] > 0.0 and phi[ix, iy + 1, iz] > 0.0:
                        crossings += 1
                        y_face = float(cy[iy] + 0.5 * wy[iy])
                        if hull_with_curved_bilge_keels_sdf(xv, y_face, zv) > 0.0:
                            off_face_crossings += 1
                        if open_y[ix, iy, iz] != 0.0:
                            leaks += 1
    print(
        f"  [curved bilge-keel t={2*bk_half_t*1e3:.1f}mm (~0.24*dy)] "
        f"straddling crossings={crossings} (off-face={off_face_crossings}), leaks={leaks}"
    )
    assert crossings >= 12, f"Expected >=12 thin bilge-keel straddling crossings, got {crossings}"
    assert off_face_crossings >= 4, f"Expected >=4 off-face crossings, got {off_face_crossings}"
    assert leaks == 0, f"Detected {leaks} unsealed thin-sheet crossings across curved bilge keel!"
    print("  -> PASS\n")


def main():
    lam_bin = find_lam_bin(ROOT)
    print(f"Using lam CLI: {lam_bin}\n")
    with tempfile.TemporaryDirectory(prefix="lam_test_sk_p1_6_") as work_dir:
        test_cutcell_advection_speed_and_sk6_vol(lam_bin, work_dir)
        test_cutcell_hull_conservation(lam_bin, work_dir)
        test_wave_kinematics(lam_bin, work_dir)
        test_sa_diffusive_cfl_cap_and_stability(lam_bin, work_dir)
        test_sk5_cfl_velocity_cap(lam_bin, work_dir)
        test_tank_wall_contact(lam_bin, work_dir)
        test_6dof_wall_hits(lam_bin, work_dir)
        test_stretched_curved_bilge_keel_sealing(lam_bin, work_dir)
    test_check_wall_clearance()
    test_check_tank_size()
    print("\nALL SEAKEEPING P1-6 / P1-3 / P1-4 / P1-2 / P3 / WALL-CONTACT & CLEARANCE TESTS PASSED!")


if __name__ == "__main__":
    main()
