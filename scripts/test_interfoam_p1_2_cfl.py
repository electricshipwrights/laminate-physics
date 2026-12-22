#!/usr/bin/env python3
"""
Focused Verification Suite for REVIEW.md P1-2 (CFL-derived velocity safety guard
in `lam_interfoam/interfoam.lam`, replacing the hard-coded +/-7.5 m/s clamp):

  1. High-speed uniform & oblique flow (`U_inf = 12.0 m/s` at `dx = 0.1, dt = 2e-3`,
     where `Co = 0.24`, `Co_sub = 0.12 < 0.165`, `uCap = 0.5 * dx / dt = 25.0 m/s`):
     - Single-step `if5_vof_vel_step` preserves `(12.0, 0, 0)` and oblique `(12.0, -9.5, 8.2)`
       with zero truncation (NOT clamped to 7.5 m/s!).
     - 10-step coupled PIMPLE pipeline (`if2_mom_les_predict` + `if3_prgh_rhs_init` +
       `if4_prgh_poisson:12` + `if5_vof_vel_step:1`) advects a water slab at the true
       12.0 m/s speed (~2.4 cells in 20 ms, vs 1.5 cells under a 7.5 m/s clamp) with
       exact velocity preservation and tight water volume conservation.
  2. Extreme spike (`u = +/-100 m/s` at `dx = 0.02, dt = 1.5e-3`):
     - Both `if5_vel_correct` and `if5_vof_vel_step` safely cap every component at
       `+/-uCap = +/-0.5 * dx / dt = +/-6.6667 m/s` with zero NaNs and `fault=0x0`.
  3. Linear CFL scaling of `uCap = 0.5 * dx / dt` across multiple `(dx, dt)` regimes:
     - Verifies `100 m/s` spikes cap to `0.5 * dx / dt` and `0.8 * uCap` passes unclamped.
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
from lam_sim import check_volume_drift, compile_kernel, compile_pipeline, parse_fault_bits

CORPUS = os.path.join(ROOT, "lam_interfoam", "interfoam.lay")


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


def run_bin(binary: str, in_path: str, out_path: str, steps: int = 1, label: str = "run") -> str:
    res = subprocess.run([binary, in_path, out_path, str(steps)], capture_output=True, text=True, check=True)
    parse_fault_bits(res.stdout, label)
    return res.stdout.strip()


def test_high_speed_no_truncation(lam_bin: str, work_dir: str) -> None:
    print("=== Test 1 (P1-2): High-speed 12.0 m/s flow (dx=0.1, dt=2e-3, Co=0.24, uCap=25.0 m/s) ===")
    dims = (16, 4, 4)
    nx, ny, nz = dims
    n_cells = nx * ny * nz
    dx = 0.1
    dt = 2.0e-3
    u_inf = 12.0
    u_cap = 0.5 * dx / dt  # 25.0 m/s
    cfg = (dt, dx, u_inf, 1.0, 0.78, 0.50)

    # 1a. Single-step if5_vof_vel_step on uniform 12.0 m/s flow carrying a periodic water slab
    kdir = os.path.join(work_dir, "vof_vel_step")
    compile_kernel(lam_bin, CORPUS, "if5_vof_vel_step", kdir, dims=f"N={n_cells}", build_sim=False, build_metal=False)
    step_bin = os.path.join(kdir, "bench_c")

    cells = np.zeros((nx, ny, nz, 10), dtype=np.float32)
    cells[3:8, :, :, 0] = 1.0   # 5-cell-wide water slab in periodic box (gz = 0, p_rgh = 0)
    cells[..., 1] = 1.0e-5
    cells[..., 3] = 0.0         # all periodic fluid cells
    cells[..., 4] = u_inf       # 12.0 m/s (>> legacy 7.5 m/s clamp!)

    in_p = os.path.join(kdir, "in_12ms.bin")
    out_p = os.path.join(kdir, "out_12ms.bin")
    write_state_and_tail(in_p, cells, dims, cfg)
    run_bin(step_bin, in_p, out_p, steps=1, label="if5_vof_vel_step_12ms")
    st1 = read_state(out_p, dims)

    assert np.all(np.isfinite(st1)), "Non-finite values in 12 m/s if5_vof_vel_step"
    u_min = float(np.min(st1[..., 4]))
    u_max = float(np.max(st1[..., 4]))
    v_max = float(np.max(np.abs(st1[..., 5:7])))
    vol0 = float(np.sum(cells[..., 0], dtype=np.float64) * (dx ** 3))
    vol1 = float(np.sum(st1[..., 0], dtype=np.float64) * (dx ** 3))
    rel_dv1 = check_volume_drift(vol0, vol1, 1e-5, "if5_vof_vel_step_12ms")
    print(f"  [1-step uniform] u in [{u_min:.6f}, {u_max:.6f}] m/s (expected 12.0, uCap={u_cap:.1f}), max|v,w|={v_max:.2e}, dV/V0={rel_dv1:+.2e}")
    assert abs(u_min - 12.0) < 1e-5 and abs(u_max - 12.0) < 1e-5, f"12 m/s flow was truncated: [{u_min}, {u_max}]"
    assert v_max < 1e-6, f"Spurious transverse velocity: {v_max}"

    # 1b. Oblique 3D high-speed flow where ALL 3 components exceed legacy 7.5 m/s clamp
    cells_ob = cells.copy()
    cells_ob[..., 4] = 12.0
    cells_ob[..., 5] = -9.5
    cells_ob[..., 6] = 8.2
    in_ob = os.path.join(kdir, "in_oblique.bin")
    out_ob = os.path.join(kdir, "out_oblique.bin")
    write_state_and_tail(in_ob, cells_ob, dims, cfg)
    run_bin(step_bin, in_ob, out_ob, steps=1, label="if5_vof_vel_step_oblique")
    st_ob = read_state(out_ob, dims)
    du_ob = float(np.max(np.abs(st_ob[..., 4] - 12.0)))
    dv_ob = float(np.max(np.abs(st_ob[..., 5] - (-9.5))))
    dw_ob = float(np.max(np.abs(st_ob[..., 6] - 8.2)))
    print(f"  [1-step oblique] (12.0, -9.5, 8.2) max errors = ({du_ob:.2e}, {dv_ob:.2e}, {dw_ob:.2e}) m/s")
    assert max(du_ob, dv_ob, dw_ob) < 1e-5, f"Oblique high-speed flow truncated: ({du_ob}, {dv_ob}, {dw_ob})"

    # 1c. 10-step full PIMPLE pipeline on uniform 12.0 m/s slab advection (verifies physical travel distance)
    sched = "if2_mom_les_predict:1,if3_prgh_rhs_init:1,if4_prgh_poisson:12,if5_vof_vel_step:1"
    pdir = os.path.join(work_dir, "pipe_12ms")
    pipe_c, _ = compile_pipeline(lam_bin, CORPUS, sched, n_cells, pdir)
    out_10 = os.path.join(pdir, "out_10.bin")
    n_steps = 10
    run_bin(pipe_c, in_p, out_10, steps=n_steps, label="pimple_12ms_10steps")
    st10 = read_state(out_10, dims)

    assert np.all(np.isfinite(st10)), "Non-finite values in 10-step 12 m/s PIMPLE pipeline"
    u10_min = float(np.min(st10[..., 4]))
    u10_max = float(np.max(st10[..., 4]))
    vol10 = float(np.sum(st10[..., 0], dtype=np.float64) * (dx ** 3))
    rel_dv10 = check_volume_drift(vol0, vol10, 1e-4, "pimple_12ms_10steps")

    ix = np.arange(nx, dtype=np.float64)[:, None, None]
    x_com0 = float(np.sum(ix * cells[..., 0]) / np.sum(cells[..., 0])) * dx
    x_com10 = float(np.sum(ix * st10[..., 0]) / np.sum(st10[..., 0])) * dx
    dx_com = x_com10 - x_com0
    dx_expected = u_inf * n_steps * dt  # 12.0 * 10 * 2e-3 = 0.24 m (2.4 cells; 7.5 m/s would be 0.15 m!)
    rel_shift = abs(dx_com - dx_expected) / dx_expected
    print(
        f"  [10-step PIMPLE] u in [{u10_min:.5f}, {u10_max:.5f}] m/s, "
        f"slab COM shift={dx_com:.4f} m (expected {dx_expected:.4f} m, err={rel_shift*100:.2f}%), "
        f"dV/V0={rel_dv10:+.2e}"
    )
    assert abs(u10_min - 12.0) < 1e-3 and abs(u10_max - 12.0) < 1e-3, f"10-step u drifted: [{u10_min}, {u10_max}]"
    assert rel_shift < 0.02, f"Water slab advection speed mismatch: got {dx_com:.4f} m vs expected {dx_expected:.4f} m"
    print("  [PASS] Test 1\n")


def test_extreme_spike_and_cfl_scaling(lam_bin: str, work_dir: str) -> None:
    print("=== Test 2 & 3 (P1-2): Extreme spike capping & linear CFL scaling of uCap = 0.5 * dx / dt ===")
    dims = (8, 4, 4)
    nx, ny, nz = dims
    n_cells = nx * ny * nz

    bins = {}
    for entry in ("if5_vel_correct", "if5_vof_vel_step"):
        kdir = os.path.join(work_dir, f"cap_{entry}")
        compile_kernel(lam_bin, CORPUS, entry, kdir, dims=f"N={n_cells}", build_sim=False, build_metal=False)
        bins[entry] = os.path.join(kdir, "bench_c")

    # Test 2: Exact dambreak regime dx=0.02, dt=1.5e-3 -> uCap = 0.5 * 0.02 / 1.5e-3 = 6.666667 m/s
    regimes = [
        (0.02, 1.5e-3),  # uCap =  6.6667 m/s (dambreak102k)
        (0.05, 2.5e-3),  # uCap = 10.0000 m/s
        (0.10, 2.0e-3),  # uCap = 25.0000 m/s (high-speed hydrofoil)
        (0.04, 5.0e-4),  # uCap = 40.0000 m/s
    ]

    for dx, dt in regimes:
        u_cap = 0.5 * dx / dt
        u_pass = 0.8 * u_cap
        cfg = (dt, dx, 0.0, 1.0, 0.78, 0.50)

        cells = np.zeros((nx, ny, nz, 10), dtype=np.float32)
        cells[..., 0] = 1.0   # uniform water, gz = 0, p_rgh = 0 -> zero pressure gradient
        cells[..., 1] = 1.0e-5
        cells[..., 3] = 0.0
        # Cell (2, 1, 1): extreme positive/negative spikes
        cells[2, 1, 1, 4] = 100.0
        cells[2, 1, 1, 5] = -100.0
        cells[2, 1, 1, 6] = 150.0
        # Cell (5, 2, 2): below-ceiling speed 0.8 * uCap (must NOT be clamped!)
        cells[5, 2, 2, 4] = u_pass
        cells[5, 2, 2, 5] = -u_pass
        cells[5, 2, 2, 6] = 0.5 * u_pass

        for entry in ("if5_vel_correct", "if5_vof_vel_step"):
            in_p = os.path.join(work_dir, f"spike_{entry}_{dx}_{dt}_in.bin")
            out_p = os.path.join(work_dir, f"spike_{entry}_{dx}_{dt}_out.bin")
            write_state_and_tail(in_p, cells, dims, cfg)
            run_bin(bins[entry], in_p, out_p, steps=1, label=f"{entry}_dx{dx}_dt{dt}")
            st = read_state(out_p, dims)

            assert np.all(np.isfinite(st)), f"Non-finite output in {entry} at dx={dx}, dt={dt}"
            a_min, a_max = float(np.min(st[..., 0])), float(np.max(st[..., 0]))
            assert 0.0 <= a_min and a_max <= 1.0, f"alpha out of [0,1]: [{a_min}, {a_max}]"

            sp_u, sp_v, sp_w = [float(x) for x in st[2, 1, 1, 4:7]]
            ok_u, ok_v, ok_w = [float(x) for x in st[5, 2, 2, 4:7]]
            print(
                f"  [{entry:16s} dx={dx:.2f} dt={dt:.4f}] uCap={u_cap:7.4f} | "
                f"spike->({sp_u:+.4f}, {sp_v:+.4f}, {sp_w:+.4f}) | "
                f"0.8*uCap->({ok_u:+.4f}, {ok_v:+.4f}, {ok_w:+.4f})"
            )
            tol = max(1e-4, 1e-5 * u_cap)
            assert abs(sp_u - u_cap) < tol, f"Positive spike mismatch: {sp_u} vs {u_cap}"
            assert abs(sp_v - (-u_cap)) < tol, f"Negative spike mismatch: {sp_v} vs {-u_cap}"
            assert abs(sp_w - u_cap) < tol, f"Z spike mismatch: {sp_w} vs {u_cap}"
            assert abs(ok_u - u_pass) < tol, f"Below-ceiling +u truncated: {ok_u} vs {u_pass}"
            assert abs(ok_v - (-u_pass)) < tol, f"Below-ceiling -v truncated: {ok_v} vs {-u_pass}"
            assert abs(ok_w - 0.5 * u_pass) < tol, f"Below-ceiling w truncated: {ok_w} vs {0.5*u_pass}"

    print("  [PASS] Test 2 & 3\n")


def main() -> int:
    lam_bin = find_lam_bin(ROOT)
    print(f"Using lam CLI: {lam_bin}")
    print(f"Corpus:        {CORPUS}\n")
    with tempfile.TemporaryDirectory(prefix="test_interfoam_p1_2_cfl_") as work_dir:
        test_high_speed_no_truncation(lam_bin, work_dir)
        test_extreme_spike_and_cfl_scaling(lam_bin, work_dir)
    print("ALL P1-2 CFL VELOCITY SAFETY GUARD VERIFICATION TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
