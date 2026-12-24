#!/usr/bin/env python3
"""
Automated end-to-end verification for REVIEW.md P0-3 (two-phase step ordering,
z_ref shift-invariance, and volume conservation) and P1-1 (pipeline fault-bit
checking and loud failure reporting).

Compiles real Laminate `.lay` pipelines (`lam_interfoam/interfoam.lay` and
`lam_seakeeping/seakeeping.lay`) to C99 `-O3` via `scripts/lam_sim.py` and verifies:
  1. Shifting `z_ref` by +10 m leaves velocity and `alpha` invariant over 40 steps
     on the consistent `if5_vof_vel_step` schedule (both SA and Vreman LES), while
     demonstrating the O(1) violation on the legacy broken schedules.
  2. Closed-tank water volume is conserved tightly and `alpha in [0, 1]` holds
     over 80 steps (and hydrostatic rest remains quiescent).
  3. `lam_seakeeping`'s `sk5_vof_vel_step` schedule runs fault-free with bounded,
     conserved VOF.
  4. Runtime faults (e.g., division by zero `dx = 0` or NaN injection) are
     propagated out of `pipe_c` with non-zero exit code and loud stderr diagnostic.
"""
from __future__ import annotations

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
from lam_sim import check_volume_drift, compile_pipeline, parse_fault_bits

IF_CORPUS = os.path.join(ROOT, "lam_interfoam", "interfoam.lay")
SK_CORPUS = os.path.join(ROOT, "lam_seakeeping", "seakeeping.lay")

GRAV = 9.81
RHO_A = 1.2
DRHO = 998.8


def build_mini_dambreak(nx=16, ny=4, nz=12, dx=0.04, z_ref=0.20, flat_rest=False):
    ix, iy, iz = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    x = (ix + 0.5) * dx
    z = (iz + 0.5) * dx
    gz = (GRAV * (z - z_ref)).astype(np.float32)

    bc = np.zeros((nx, ny, nz), dtype=np.float32)
    bc[0, :, :] = -1.0
    bc[-1, :, :] = -1.0
    bc[:, 0, :] = -1.0
    bc[:, -1, :] = -1.0
    bc[:, :, 0] = -1.0
    bc[1:-1, 1:-1, -1] = -2.0

    is_fl = (bc > -0.5).astype(np.float32)
    if flat_rest:
        # Exact discrete flat interface at iz=1..4 (z_top_water = 4.5*dx, z_bot_air = 5.5*dx -> z_surf = 5.0*dx = 0.20 m)
        alpha = np.where(iz <= 4, 1.0, 0.0).astype(np.float32) * is_fl
        z_surf = 5.0 * dx
        prgh0 = np.where(iz <= 4, DRHO * GRAV * (z_surf - z_ref), 0.0).astype(np.float32) * is_fl
    else:
        alpha = np.where((x <= 0.24) & (z <= 0.24), 1.0, 0.0).astype(np.float32) * is_fl
        # Shift-covariant initial atmospheric gauge p_tot = -rho_a * gz => p_rgh = (rho - rho_a) * gz
        prgh0 = ((DRHO * alpha) * gz * is_fl).astype(np.float32)

    nu_t = np.full((nx, ny, nz), 1.0e-5, dtype=np.float32) * is_fl
    zeros = np.zeros((nx, ny, nz), dtype=np.float32)
    cells = np.stack([alpha, nu_t, gz, bc, zeros, zeros, zeros, prgh0, prgh0, zeros], axis=-1).astype(np.float32)
    return cells


def write_if_input(path, cells, dims, cfg):
    nx, ny, nz = dims
    dt, dx, u_inf, c_alpha, omega_j, beta_hb = cfg
    tail = struct.pack(
        "<9f",
        float(nx), float(ny), float(nz),
        float(dt), float(dx), float(u_inf), float(c_alpha), float(omega_j), float(beta_hb),
    )
    with open(path, "wb") as f:
        cells.tofile(f)
        f.write(tail)


def read_if_state(path, dims):
    nx, ny, nz = dims
    return np.fromfile(path, dtype=np.float32).reshape((nx, ny, nz, 10))


def test_interfoam_zref_and_volume(lam_bin, work_dir):
    print("=== [Test 1 & 2] interFoam z_ref shift-invariance & volume conservation ===")
    nx, ny, nz = 16, 4, 12
    dims = (nx, ny, nz)
    n_cells = nx * ny * nz
    dx, dt = 0.04, 0.0015
    cfg = (dt, dx, 0.0, 1.0, 0.78, 0.50)
    steps_zref = 40
    steps_vol = 80

    cells_z0 = build_mini_dambreak(nx, ny, nz, dx, z_ref=0.20)
    cells_z10 = build_mini_dambreak(nx, ny, nz, dx, z_ref=10.20)
    fl = cells_z0[..., 3] > -0.5
    vol0 = float(np.sum(cells_z0[..., 0][fl], dtype=np.float64) * (dx ** 3))

    in_z0 = os.path.join(work_dir, "if_z0.bin")
    in_z10 = os.path.join(work_dir, "if_z10.bin")
    write_if_input(in_z0, cells_z0, dims, cfg)
    write_if_input(in_z10, cells_z10, dims, cfg)

    schedules = [
        ("legacy_old_sa", "if1a_cicsam_limiters:1,if1b_cicsam_advance:1,if1a_cicsam_limiters:1,if1b_cicsam_advance:1,if2_mom_sa_predict:1,if3_prgh_rhs_init:1,if4_prgh_poisson:16,if5_vel_correct:1", False),
        ("legacy_new_sa", "if2_mom_sa_predict:1,if3_prgh_rhs_init:1,if4_prgh_poisson:16,if1a_cicsam_limiters:1,if1b_cicsam_advance:1,if1a_cicsam_limiters:1,if1b_cicsam_advance:1,if5_vel_correct:1", False),
        ("fixed_sa",      "if2_mom_sa_predict:1,if3_prgh_rhs_init:1,if4_prgh_poisson:16,if5_vof_vel_step:1", True),
        ("fixed_les",     "if2_mom_les_predict:1,if3_prgh_rhs_init:1,if4_prgh_poisson:16,if5_vof_vel_step:1", True),
    ]

    fixed_pipe_c = None
    for name, sched, is_fixed in schedules:
        pdir = os.path.join(work_dir, f"pipe_{name}")
        pipe_c, _ = compile_pipeline(lam_bin, IF_CORPUS, sched, n_cells, pdir, build_metal=False)
        if name == "fixed_les":
            fixed_pipe_c = pipe_c

        out_z0 = os.path.join(pdir, "out_z0.bin")
        out_z10 = os.path.join(pdir, "out_z10.bin")
        r0 = subprocess.run([pipe_c, in_z0, out_z0, str(steps_zref)], capture_output=True, text=True, check=True)
        r10 = subprocess.run([pipe_c, in_z10, out_z10, str(steps_zref)], capture_output=True, text=True, check=True)
        parse_fault_bits(r0.stdout, f"{name} z0")
        parse_fault_bits(r10.stdout, f"{name} z10")

        s0 = read_if_state(out_z0, dims)
        s10 = read_if_state(out_z10, dims)
        da = float(np.max(np.abs(s0[..., 0] - s10[..., 0])))
        du = float(np.max(np.abs(s0[..., 4:7] - s10[..., 4:7])))
        v0_end = float(np.sum(s0[..., 0][fl], dtype=np.float64) * (dx ** 3))
        v10_end = float(np.sum(s10[..., 0][fl], dtype=np.float64) * (dx ** 3))
        dv0 = (v0_end - vol0) / vol0
        dv10 = (v10_end - vol0) / vol0
        print(
            f"  [{name:14s}] {steps_zref} steps: "
            f"z_ref(+10m) max|d_alpha|={da:.3e}, max|d_u|={du:.3e} m/s | "
            f"dV/V0(z0)={dv0:+.3e}, dV/V0(z10)={dv10:+.3e}"
        )

        if is_fixed:
            # In F32, +10m shifts p_rgh by ~1e5 Pa (1 ULP ~ 7.8e-3 Pa), so <1e-4 proves exact invariance
            if not (da < 1e-4 and du < 1e-4):
                raise RuntimeError(f"[{name}] z_ref shift-invariance failed: da={da:.3e}, du={du:.3e}")
            # Longer 80-step volume conservation & boundedness check
            out_80 = os.path.join(pdir, "out_80.bin")
            r80 = subprocess.run([pipe_c, in_z0, out_80, str(steps_vol)], capture_output=True, text=True, check=True)
            parse_fault_bits(r80.stdout, f"{name} 80-step")
            s80 = read_if_state(out_80, dims)
            a80 = s80[..., 0]
            if not (np.all(np.isfinite(s80)) and float(np.min(a80)) >= 0.0 and float(np.max(a80)) <= 1.0):
                raise RuntimeError(f"[{name}] VOF bounds or finiteness violated")
            v80 = float(np.sum(a80[fl], dtype=np.float64) * (dx ** 3))
            rel80 = check_volume_drift(vol0, v80, 1e-3, f"{name} 80-step")
            print(f"    -> 80-step boundedness OK [0, 1], rel_vol_drift={rel80:+.3e} (< 1e-3)")

    # Hydrostatic rest check on fixed_les
    cells_rest = build_mini_dambreak(nx, ny, nz, dx, z_ref=10.20, flat_rest=True)
    in_rest = os.path.join(work_dir, "if_rest.bin")
    out_rest = os.path.join(work_dir, "if_rest_out.bin")
    write_if_input(in_rest, cells_rest, dims, cfg)
    rr = subprocess.run([fixed_pipe_c, in_rest, out_rest, "20"], capture_output=True, text=True, check=True)
    parse_fault_bits(rr.stdout, "hydrostatic_rest")
    sr = read_if_state(out_rest, dims)
    u_rest_max = float(np.max(np.abs(sr[..., 4:7])))
    v_rest0 = float(np.sum(cells_rest[..., 0][fl], dtype=np.float64) * (dx ** 3))
    v_rest1 = float(np.sum(sr[..., 0][fl], dtype=np.float64) * (dx ** 3))
    dv_rest = check_volume_drift(v_rest0, v_rest1, 1e-5, "hydrostatic_rest")
    print(f"  [hydrostatic   ] 20 steps at z_ref=10.2m: max|u|={u_rest_max:.3e} m/s, dV/V0={dv_rest:+.3e}")
    if u_rest_max > 1e-3:
        raise RuntimeError(f"Hydrostatic rest disturbed: max|u|={u_rest_max:.3e}")

    return fixed_pipe_c, dims, cfg


def test_seakeeping_pipeline(lam_bin, work_dir):
    print("\n=== [Test 3] seakeeping consistent sk5_vof_vel_step pipeline ===")
    nx, ny, nz = 12, 6, 8
    n_cells = nx * ny * nz
    dx, dt = 0.05, 0.004
    ix, iy, iz = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    x = (-0.5 * nx + ix + 0.5) * dx
    y = (-0.5 * ny + iy + 0.5) * dx
    z_base = (-0.5 * nz + iz + 0.5) * dx

    sched = "sk0_sdf_hull:1,sk2_mom_sa_predict:1,sk3_prgh_rhs_init:1,sk4_prgh_poisson:14,sk5_vof_vel_step:1"
    pdir = os.path.join(work_dir, "pipe_sk")
    pipe_c, _ = compile_pipeline(lam_bin, SK_CORPUS, sched, n_cells, pdir, build_metal=False)

    def make_sk_case(tag, z_shift=0.0, hull_z=0.0, hull_vz=0.0, dam=False):
        z = z_base + z_shift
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
            alpha = np.where((x <= 0.0) & (iz <= 4), 1.0, 0.0).astype(np.float32) * fl
            prgh0 = (DRHO * alpha * GRAV * z * fl).astype(np.float32)
        else:
            # Exact discrete flat interface between iz=3 and iz=4 (z_surf = z_shift)
            alpha = np.where(iz <= 3, 1.0, 0.0).astype(np.float32) * fl
            z_surf = 0.5 * (float(z[0, 0, 3]) + float(z[0, 0, 4]))
            prgh0 = np.where(iz <= 3, DRHO * GRAV * z_surf, 0.0).astype(np.float32) * fl
        chi = np.zeros((nx, ny, nz), dtype=np.float32)
        nu_t = (1e-5 * fl).astype(np.float32)
        zeros = np.zeros((nx, ny, nz), dtype=np.float32)
        ones = np.ones((nx, ny, nz), dtype=np.float32)
        cells = np.stack(
            [alpha, nu_t, bc, ones, chi, x, y, z, zeros, zeros, zeros, prgh0, prgh0, zeros, ones, ones, ones],
            axis=-1,
        ).astype(np.float32)
        cfg31 = [
            dt, dx, 0.0, 1.0, 0.78, 0.42,
            0.0, 2.0, 0.0, 4.4, 0.0, 0.20,
            0.30, 0.12, 0.06, 0.05, 0.0, 0.85 * dx,
            0.0, 0.0, hull_z, 1.0, 0.0, 0.0, 0.0,
            0.0, 0.0, hull_vz, 0.0, 0.0, 0.0,
        ]
        tail = np.array([float(nx), float(ny), float(nz)] + cfg31 + [0.0] * 161, dtype=np.float32)
        in_bin = os.path.join(pdir, f"sk_{tag}_in.bin")
        with open(in_bin, "wb") as f:
            cells.ravel().tofile(f)
            tail.tofile(f)
        return in_bin, cells

    def run_sk(tag, in_bin, steps):
        out_bin = os.path.join(pdir, f"sk_{tag}_out{steps}.bin")
        r = subprocess.run([pipe_c, in_bin, out_bin, str(steps)], capture_output=True, text=True, check=True)
        parse_fault_bits(r.stdout, f"seakeeping/{tag}")
        st = np.fromfile(out_bin, dtype=np.float32).reshape((nx, ny, nz, 17))
        if not np.all(np.isfinite(st)):
            raise RuntimeError(f"Non-finite value in seakeeping/{tag}")
        a = st[..., 0]
        if float(np.min(a)) < 0.0 or float(np.max(a)) > 1.0:
            raise RuntimeError(f"seakeeping/{tag} VOF out of [0,1]: [{np.min(a)}, {np.max(a)}]")
        return st

    def open_water_vol(st):
        fl_act = ((st[..., 2] > -1.125) & (st[..., 3] > -0.45 * dx)).astype(np.float64)
        return float(np.sum(fl_act * np.maximum(1.0 - st[..., 4], 0.10) * st[..., 0], dtype=np.float64) * (dx ** 3))

    # 3a. Hull-absent still water (chi == 0 everywhere): isolates step ordering from P1-6 cut-cell drift
    in_nohull, c_nohull = make_sk_case("nohull_rest", z_shift=0.0, hull_z=20.0, hull_vz=0.0, dam=False)
    st_nohull = run_sk("nohull_rest", in_nohull, 15)
    vol0_nh = open_water_vol(c_nohull)
    vol15_nh = open_water_vol(st_nohull)
    rel_nh = check_volume_drift(vol0_nh, vol15_nh, 1e-5, "seakeeping/nohull_rest")
    u_nh_max = float(np.max(np.abs(st_nohull[..., 8:11])))
    if u_nh_max > 1e-4:
        raise RuntimeError(f"seakeeping/nohull_rest disturbed: max|u|={u_nh_max:.3e}")
    print(f"  [sk nohull rest] 15 steps: fault=0x0, max|u|={u_nh_max:.3e} m/s, dV/V0={rel_nh:+.3e} (gate <= 1e-5 PASS)")

    # 3b. Hull-absent z-shift invariance (no sponge, miniature dam-break shifted by +10 m)
    in_z0, _ = make_sk_case("nohull_dam_z0", z_shift=0.0, hull_z=50.0, dam=True)
    in_z10, _ = make_sk_case("nohull_dam_z10", z_shift=10.0, hull_z=60.0, dam=True)
    st_z0 = run_sk("nohull_dam_z0", in_z0, 20)
    st_z10 = run_sk("nohull_dam_z10", in_z10, 20)
    sk_da = float(np.max(np.abs(st_z0[..., 0] - st_z10[..., 0])))
    sk_du = float(np.max(np.abs(st_z0[..., 8:11] - st_z10[..., 8:11])))
    if not (sk_da < 1e-4 and sk_du < 1e-4):
        raise RuntimeError(f"seakeeping z-shift invariance failed: da={sk_da:.3e}, du={sk_du:.3e}")
    print(f"  [sk z-shift+10m] 20 steps (no hull/sponge): max|d_alpha|={sk_da:.3e}, max|d_u|={sk_du:.3e} m/s (PASS)")

    # 3c. Fixed hull in still water: verifies P1-6 cut-cell (1-chi) volume conservation & zero still-water smearing
    in_hull, _ = make_sk_case("fixed_hull_rest", z_shift=0.0, hull_z=0.0, hull_vz=0.0, dam=False)
    st_h1 = run_sk("fixed_hull_rest", in_hull, 1)
    st_h15 = run_sk("fixed_hull_rest", in_hull, 15)
    rel_h = check_volume_drift(open_water_vol(st_h1), open_water_vol(st_h15), 1e-5, "seakeeping/fixed_hull_rest")
    print(f"  [sk fixed hull ] 15 steps: fault=0x0, dV/V1={rel_h:+.3e} (gate <= 1e-5 PASS)")

    # 3d. Frozen-geometry piston velocity: constant cfg keeps hull_z/chi fixed while sk3 injects `hap * u_body`
    #     and sk5's Reynolds-transport `-aCur * divPhi` raises water volume by the exact pumped displacement
    #     A_wp * |vz| * (steps - 1) * dt.
    in_mov, _ = make_sk_case("frozen_geom_piston", z_shift=0.0, hull_z=0.0, hull_vz=-0.25, dam=False)
    st_m1 = run_sk("frozen_geom_piston", in_mov, 1)
    st_m15 = run_sk("frozen_geom_piston", in_mov, 15)
    v_m1 = open_water_vol(st_m1)
    v_m15 = open_water_vol(st_m15)
    rel_m = (v_m15 - v_m1) / v_m1
    a_wp_mini = (2.0 / 3.0) * 0.30 * 0.12
    exp_m = (a_wp_mini * 0.25 * 14 * dt) / v_m1
    if abs(rel_m - exp_m) > 1e-3:
        raise RuntimeError(
            f"seakeeping/frozen_geom_piston pumped volume mismatch: rel={rel_m:+.4e}, "
            f"expected={exp_m:+.4e} (|diff|={abs(rel_m - exp_m):.3e} > 1e-3)"
        )
    u_m_max = float(np.max(np.abs(st_m15[..., 8:11])))
    print(
        f"  [sk piston vel ] 15 steps (frozen geom, vz=-0.25 m/s): fault=0x0, max|u|={u_m_max:.3f} m/s, "
        f"dV/V1={rel_m:+.3e} vs expected={exp_m:+.3e} (|err|={abs(rel_m - exp_m):.2e} <= 1e-3 PASS)"
    )


def test_fault_propagation(pipe_c, dims, cfg, work_dir):
    print("\n=== [Test 4] P1-1 Fault-bit detection & loud failure in pipe_c ===")
    nx, ny, nz = dims
    cells = build_mini_dambreak(nx, ny, nz, cfg[1], z_ref=0.20)
    # Trigger division-by-zero fault via dx = 0.0 in cfg!
    bad_cfg = (cfg[0], 0.0, cfg[2], cfg[3], cfg[4], cfg[5])
    bad_in = os.path.join(work_dir, "bad_dx0.bin")
    bad_out = os.path.join(work_dir, "bad_out.bin")
    write_if_input(bad_in, cells, dims, bad_cfg)

    res = subprocess.run([pipe_c, bad_in, bad_out, "2"], capture_output=True, text=True)
    if res.returncode == 0:
        raise RuntimeError(f"Expected non-zero exit on dx=0 fault, got exit 0! stdout={res.stdout}")
    if "FATAL" not in res.stderr or "fault=0x" not in res.stderr:
        raise RuntimeError(f"Expected FATAL fault message on stderr, got: {res.stderr!r}")
    print(f"  [pipe_c fault  ] dx=0 correctly failed with exit={res.returncode}: {res.stderr.strip()}")

    # Also test volume-drift check & parse_fault_bits failure modes
    for label, fn in [
        ("missing fault", lambda: parse_fault_bits("steps=1 cells=10", "test")),
        ("non-zero fault", lambda: parse_fault_bits("steps=1 fault=0x4", "test")),
        ("excess vol drift", lambda: check_volume_drift(1.0, 1.05, 0.02, "test")),
    ]:
        raised = False
        try:
            fn()
        except RuntimeError as e:
            raised = True
            print(f"  [guard check   ] {label} raised RuntimeError: {e}")
        if not raised:
            raise RuntimeError(f"Guard {label} failed to raise RuntimeError!")


def main():
    lam_bin = find_lam_bin(ROOT)
    print(f"Using lam CLI: {lam_bin}\n")
    with tempfile.TemporaryDirectory(prefix="lam_test_p0_3_") as work_dir:
        fixed_pipe_c, dims, cfg = test_interfoam_zref_and_volume(lam_bin, work_dir)
        test_seakeeping_pipeline(lam_bin, work_dir)
        test_fault_propagation(fixed_pipe_c, dims, cfg, work_dir)
    print("\nALL P0-3 AND P1-1 VERIFICATION TESTS PASSED!")


if __name__ == "__main__":
    main()
