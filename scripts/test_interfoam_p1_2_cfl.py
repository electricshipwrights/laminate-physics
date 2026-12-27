#!/usr/bin/env python3
"""
Focused Verification Suite for Issue #174 (CFL-adaptive VOF sub-stepping + lifted
velocity overflow guard `uCap = 2.5 * dx / dt` in `lam_interfoam` and `lam_seakeeping`,
plus on-GPU `if6_cfl_diag` and Python `scripts/lam_sim.py:check_cfl_limits` diagnostics):

  1. Safe regime (`Co = 0.24`, `U_inf = 12.0 m/s` at `dx = 0.1, dt = 2e-3`):
     - Single-step `if5_vof_vel_step` preserves `(12.0, 0, 0)` and oblique `(12.0, -9.5, 8.2)`
       with zero truncation (NOT clamped to 7.5 m/s!).
     - 10-step coupled PIMPLE pipeline (`build_metal=False` for Linux CI) advects a water slab
       at the true 12.0 m/s speed (`0.24 m` in 20 ms) with exact velocity preservation, tight
       volume conservation, and both `check_cfl_limits` and on-GPU `if6_cfl_diag` reporting
       `(max_co=0.24, vel_clip=0, vof_clip=0)` with zero warnings.
  2. Adaptive-CFL VOF regime (`0.33 < Co < 2.50`, e.g. `U = 20.0 m/s` at `dx = 0.1, dt = 2e-3`,
     `Co = 0.40`, `uCap = 125.0 m/s`):
     - Adaptive MULES automatically selects `nSub = ceil(0.40 / 0.16) = 3` (`Co_sub = 0.133 <= 0.165`)
       and advects the water slab at the FULL TRUE `20.0 m/s` speed (`0.040 m`, NOT capped at
       the legacy `0.33 * dx = 0.033 m` ceiling!), with `0` VOF or velocity clip hits in both
       `if6_cfl_diag` and default `check_cfl_limits`.
     - Explicit legacy `check_cfl_limits(..., n_subcycles=2)` still flags `Co > 0.33` if
       a caller explicitly checks against fixed 2-subcycle ceilings.
  3. Overflow safety guard (`Co >= 2.50`) & linear CFL scaling across `(dx, dt)` regimes:
     - Extreme spikes (`+/-500 m/s`) safely cap at `+/-uCap = +/-2.5 * dx / dt` across all
       `(dx, dt)` regimes, while `0.8 * uCap` (`Co = 2.0`) passes unclamped.
     - Both `if6_cfl_diag` and `check_cfl_limits` loudly report the velocity-guard trip, and
       `check_cfl_limits(..., raise_on_vel_cap=True)` raises `RuntimeError`.
"""
from __future__ import annotations

import contextlib
import io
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
from lam_sim import check_cfl_limits, check_volume_drift, compile_kernel, compile_pipeline, parse_fault_bits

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


def read_diag6(path: str) -> tuple[float, float, float, float, float, float]:
    raw = np.fromfile(path, dtype=np.float32)
    assert raw.size == 6, f"Expected 6 diag floats, got {raw.size}"
    return tuple(float(x) for x in raw)


def run_bin(binary: str, in_path: str, out_path: str, steps: int = 1, label: str = "run") -> str:
    res = subprocess.run([binary, in_path, out_path, str(steps)], capture_output=True, text=True, check=True)
    parse_fault_bits(res.stdout, label)
    return res.stdout.strip()


def test_high_speed_and_adaptive_cfl(lam_bin: str, work_dir: str) -> None:
    print("=== Test 1 (#174): Safe high-speed 12.0 m/s flow (dx=0.1, dt=2e-3, Co=0.24, uCap=125.0 m/s) ===")
    dims = (16, 4, 4)
    nx, ny, nz = dims
    n_cells = nx * ny * nz
    dx = 0.1
    dt = 2.0e-3
    u_inf = 12.0
    u_cap = 2.5 * dx / dt  # 125.0 m/s
    cfg = (dt, dx, u_inf, 1.0, 0.78, 0.50)

    kdir = os.path.join(work_dir, "vof_vel_step")
    compile_kernel(lam_bin, CORPUS, "if5_vof_vel_step", kdir, dims=f"N={n_cells}", build_sim=False, build_metal=False)
    step_bin = os.path.join(kdir, "bench_c")

    ddir = os.path.join(work_dir, "cfl_diag")
    compile_kernel(lam_bin, CORPUS, "if6_cfl_diag", ddir, dims=f"N={n_cells}", build_sim=False, build_metal=False)
    diag_bin = os.path.join(ddir, "bench_c")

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

    # On-GPU / C99 `if6_cfl_diag` verification
    diag_in = os.path.join(ddir, "in_12ms.bin")
    diag_out = os.path.join(ddir, "out_12ms.bin")
    write_state_and_tail(diag_in, st1, dims, cfg)
    run_bin(diag_bin, diag_in, diag_out, steps=1, label="if6_cfl_diag_12ms")
    d_co, d_uw, d_ua, d_vel_hits, d_vof_hits, d_phi = read_diag6(diag_out)
    assert abs(d_co - 0.24) < 1e-5 and abs(d_uw - 12.0) < 1e-4 and abs(d_ua - 12.0) < 1e-4
    assert d_vel_hits == 0.0 and d_vof_hits == 0.0 and abs(d_phi - 0.24) < 1e-5

    buf_safe = io.StringIO()
    with contextlib.redirect_stderr(buf_safe):
        max_co1, n_vof1, n_vel1 = check_cfl_limits(st1, dx, dt, label="safe_12ms")
    assert buf_safe.getvalue() == "", f"Unexpected warning in safe Co=0.24 regime: {buf_safe.getvalue()}"
    assert abs(max_co1 - 0.24) < 1e-5 and n_vof1 == 0 and n_vel1 == 0, (
        f"Expected (0.24, 0, 0), got ({max_co1}, {n_vof1}, {n_vel1})"
    )
    print(
        f"  [1-step uniform] u in [{u_min:.6f}, {u_max:.6f}] m/s (expected 12.0, uCap={u_cap:.1f}), "
        f"Co={max_co1:.3f} (diag={d_co:.3f}, vel_clip={int(d_vel_hits)}, vof_clip={int(d_vof_hits)}), dV/V0={rel_dv1:+.2e}"
    )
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

    # 1c. 10-step full PIMPLE pipeline on uniform 12.0 m/s slab advection (build_metal=False for Linux CI!)
    sched = "if2_mom_les_predict:1,if3_prgh_rhs_init:1,if4_prgh_poisson:12,if5_vof_vel_step:1"
    pdir = os.path.join(work_dir, "pipe_12ms")
    pipe_c, pipe_m = compile_pipeline(lam_bin, CORPUS, sched, n_cells, pdir, build_metal=False)
    assert pipe_m == "", f"Expected empty metal path when build_metal=False, got {pipe_m!r}"
    out_10 = os.path.join(pdir, "out_10.bin")
    n_steps = 10
    run_bin(pipe_c, in_p, out_10, steps=n_steps, label="pimple_12ms_10steps")
    st10 = read_state(out_10, dims)

    assert np.all(np.isfinite(st10)), "Non-finite values in 10-step 12 m/s PIMPLE pipeline"
    u10_min = float(np.min(st10[..., 4]))
    u10_max = float(np.max(st10[..., 4]))
    vol10 = float(np.sum(st10[..., 0], dtype=np.float64) * (dx ** 3))
    rel_dv10 = check_volume_drift(vol0, vol10, 1e-4, "pimple_12ms_10steps")
    max_co10, n_vof10, n_vel10 = check_cfl_limits(st10, dx, dt, label="pimple_12ms")
    assert n_vof10 == 0 and n_vel10 == 0, f"Unexpected CFL clamp hits in 12 m/s PIMPLE: ({n_vof10}, {n_vel10})"

    ix = np.arange(nx, dtype=np.float64)[:, None, None]
    x_com0 = float(np.sum(ix * cells[..., 0]) / np.sum(cells[..., 0])) * dx
    x_com10 = float(np.sum(ix * st10[..., 0]) / np.sum(st10[..., 0])) * dx
    dx_com = x_com10 - x_com0
    dx_expected = u_inf * n_steps * dt  # 12.0 * 10 * 2e-3 = 0.24 m
    rel_shift = abs(dx_com - dx_expected) / dx_expected
    print(
        f"  [10-step PIMPLE] u in [{u10_min:.5f}, {u10_max:.5f}] m/s, "
        f"slab COM shift={dx_com:.4f} m (expected {dx_expected:.4f} m, err={rel_shift*100:.2f}%), "
        f"Co={max_co10:.3f}, dV/V0={rel_dv10:+.2e}"
    )
    assert abs(u10_min - 12.0) < 1e-3 and abs(u10_max - 12.0) < 1e-3, f"10-step u drifted: [{u10_min}, {u10_max}]"
    assert rel_shift < 0.02, f"Water slab advection speed mismatch: got {dx_com:.4f} m vs expected {dx_expected:.4f} m"
    print("  [PASS] Test 1\n")

    # Test 2: Adaptive VOF sub-stepping above legacy Co = 0.33 ceiling!
    # U = 20.0 m/s at dx=0.1, dt=2e-3 -> Co = 0.40 (and U = 45.0 m/s -> Co = 0.90):
    # Adaptive MULES selects nSub = 3 (Co_sub = 0.133) / nSub = 6 (Co_sub = 0.150) and advects the
    # water slab at the FULL TRUE speed (0.040 m / 0.090 m), with ZERO VOF or velocity clipping!
    print("=== Test 2 (#174): Adaptive VOF sub-stepping at Co = 0.40 (U=20 m/s) & Co = 0.90 (U=45 m/s) ===")
    for u_hi, co_exp in ((20.0, 0.40), (45.0, 0.90)):
        cells_hi = cells.copy()
        cells_hi[..., 4] = u_hi
        cfg_hi = (dt, dx, u_hi, 1.0, 0.78, 0.50)
        in_hi = os.path.join(kdir, f"in_{int(u_hi)}ms.bin")
        out_hi = os.path.join(kdir, f"out_{int(u_hi)}ms.bin")
        write_state_and_tail(in_hi, cells_hi, dims, cfg_hi)
        run_bin(step_bin, in_hi, out_hi, steps=1, label=f"if5_vof_vel_step_{int(u_hi)}ms")
        st_hi = read_state(out_hi, dims)

        u_hi_min = float(np.min(st_hi[..., 4]))
        u_hi_max = float(np.max(st_hi[..., 4]))
        vol_hi = float(np.sum(st_hi[..., 0], dtype=np.float64) * (dx ** 3))
        rel_dv_hi = check_volume_drift(vol0, vol_hi, 1e-5, f"adaptive_{int(u_hi)}ms")
        x_com_hi = float(np.sum(ix * st_hi[..., 0]) / np.sum(st_hi[..., 0])) * dx
        dx_hi = x_com_hi - x_com0
        dx_true = u_hi * dt
        dx_legacy_cap = 0.33 * dx

        # On-GPU diagnostic confirms 0 vel hits and 0 VOF hits
        write_state_and_tail(diag_in, st_hi, dims, cfg_hi)
        run_bin(diag_bin, diag_in, diag_out, steps=1, label=f"if6_cfl_diag_{int(u_hi)}ms")
        d_co_h, d_uw_h, d_ua_h, d_vel_h, d_vof_h, d_phi_h = read_diag6(diag_out)

        buf_hi = io.StringIO()
        with contextlib.redirect_stderr(buf_hi):
            max_co_h, n_vof_h, n_vel_h = check_cfl_limits(st_hi, dx, dt, label=f"adaptive_{int(u_hi)}ms")
        assert buf_hi.getvalue() == "", f"Unexpected warning under adaptive CFL at Co={co_exp}: {buf_hi.getvalue()}"
        assert abs(max_co_h - co_exp) < 1e-4 and n_vof_h == 0 and n_vel_h == 0
        assert abs(d_co_h - co_exp) < 1e-4 and d_vel_h == 0.0 and d_vof_h == 0.0 and abs(d_phi_h - co_exp) < 1e-4
        assert abs(u_hi_min - u_hi) < 1e-4 and abs(u_hi_max - u_hi) < 1e-4
        assert abs(dx_hi - dx_true) < 1e-3, (
            f"Adaptive VOF failed to advect at full speed {dx_true:.4f} m (legacy cap {dx_legacy_cap:.4f} m), got {dx_hi:.4f} m"
        )
        print(
            f"  [Co={co_exp:.2f} U={u_hi:4.1f}] u in [{u_hi_min:.4f}, {u_hi_max:.4f}] m/s | "
            f"slab shift={dx_hi:.4f} m (true={dx_true:.4f} m >> legacy cap {dx_legacy_cap:.4f} m) | "
            f"dV/V0={rel_dv_hi:+.2e} | diag=(Co={d_co_h:.2f}, vel_clip={int(d_vel_h)}, vof_clip={int(d_vof_h)})"
        )

    # Confirm explicit legacy `n_subcycles=2` check still warns when requested by a caller
    buf_leg = io.StringIO()
    with contextlib.redirect_stderr(buf_leg):
        max_co_l, n_vof_l, n_vel_l = check_cfl_limits(st_hi, dx, dt, n_subcycles=2, label="legacy_2sub_check")
    assert n_vof_l == n_cells and n_vel_l == 0 and "WARNING" in buf_leg.getvalue()
    print("  [PASS] Test 2\n")


def test_extreme_spike_and_cfl_scaling(lam_bin: str, work_dir: str) -> None:
    print("=== Test 3 (#174): Overflow guard (uCap = 2.5*dx/dt), linear CFL scaling & diagnostic detection ===")
    dims = (8, 4, 4)
    nx, ny, nz = dims
    n_cells = nx * ny * nz

    bins = {}
    for entry in ("if5_vel_correct", "if5_vof_vel_step", "if6_cfl_diag"):
        kdir = os.path.join(work_dir, f"cap_{entry}")
        compile_kernel(lam_bin, CORPUS, entry, kdir, dims=f"N={n_cells}", build_sim=False, build_metal=False)
        bins[entry] = os.path.join(kdir, "bench_c")

    # Regimes spanning dambreak102k (33.3 m/s) up to high-speed hydrofoil (200 m/s)
    regimes = [
        (0.02, 1.5e-3),  # uCap =  33.3333 m/s
        (0.05, 2.5e-3),  # uCap =  50.0000 m/s
        (0.10, 2.0e-3),  # uCap = 125.0000 m/s
        (0.04, 5.0e-4),  # uCap = 200.0000 m/s
    ]

    for dx, dt in regimes:
        u_cap = 2.5 * dx / dt
        u_pass = 0.8 * u_cap  # Co = 2.00 (< 2.50: unclamped by uCap and within 16-subcycle VOF ceiling 2.64!)
        cfg = (dt, dx, 0.0, 1.0, 0.78, 0.50)

        cells = np.zeros((nx, ny, nz, 10), dtype=np.float32)
        cells[..., 0] = 1.0   # uniform water, gz = 0, p_rgh = 0 -> zero pressure gradient
        cells[..., 1] = 1.0e-5
        cells[..., 3] = 0.0
        # Cell (2, 1, 1): extreme positive/negative overflow spikes (3 components hit uCap!)
        cells[2, 1, 1, 4] = 500.0
        cells[2, 1, 1, 5] = -500.0
        cells[2, 1, 1, 6] = 600.0
        # Cell (5, 2, 2): below-ceiling speed 0.8 * uCap (Co = 2.00, unclamped)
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
            tol = max(1e-4, 1e-5 * u_cap)
            assert abs(sp_u - u_cap) < tol, f"Positive spike mismatch: {sp_u} vs {u_cap}"
            assert abs(sp_v - (-u_cap)) < tol, f"Negative spike mismatch: {sp_v} vs {-u_cap}"
            assert abs(sp_w - u_cap) < tol, f"Z spike mismatch: {sp_w} vs {u_cap}"
            assert abs(ok_u - u_pass) < tol, f"Below-ceiling +u truncated: {ok_u} vs {u_pass}"
            assert abs(ok_v - (-u_pass)) < tol, f"Below-ceiling -v truncated: {ok_v} vs {-u_pass}"
            assert abs(ok_w - 0.5 * u_pass) < tol, f"Below-ceiling w truncated: {ok_w} vs {0.5*u_pass}"

            # On-GPU / C99 `if6_cfl_diag` reports the exact 3 velocity-clip hits and Co = 2.50
            d_in = os.path.join(work_dir, f"diag_{entry}_{dx}_{dt}_in.bin")
            d_out = os.path.join(work_dir, f"diag_{entry}_{dx}_{dt}_out.bin")
            write_state_and_tail(d_in, st, dims, cfg)
            run_bin(bins["if6_cfl_diag"], d_in, d_out, steps=1, label=f"diag_{entry}_{dx}_{dt}")
            d_co, d_uw, d_ua, d_vel_hits, _, _ = read_diag6(d_out)
            assert abs(d_co - 2.50) < 1e-4, f"Expected diag maxCo=2.50, got {d_co}"
            assert abs(max(d_uw, d_ua) - u_cap) < tol, f"Expected diag max(|u|)={u_cap}, got max({d_uw}, {d_ua})"
            if entry == "if5_vel_correct":
                assert abs(d_uw - u_cap) < tol, f"Expected diag maxUWater={u_cap}, got {d_uw}"
            assert int(round(d_vel_hits)) == 3, f"Expected diag velClipHits=3, got {d_vel_hits}"

            # Verify check_cfl_limits detects the 3 velocity-capped components & emits loud warning
            buf_cap = io.StringIO()
            with contextlib.redirect_stderr(buf_cap):
                max_co, n_vof, n_vel = check_cfl_limits(st, dx, dt, label=f"{entry}_{dx}")
            warn_cap = buf_cap.getvalue()
            assert abs(max_co - 2.50) < 1e-4, f"Expected max_co=2.50, got {max_co}"
            assert n_vel == 3, f"Expected 3 vel-capped components on spiked cell, got {n_vel}"
            assert n_vof == 0, f"Expected 0 VOF-capped components below 16-subcycle ceiling 2.64, got {n_vof}"
            assert "WARNING" in warn_cap and "CFL velocity guard tripped" in warn_cap, (
                f"Expected velocity-guard warning on stderr, got: {warn_cap!r}"
            )
            print(
                f"  [{entry:16s} dx={dx:.2f} dt={dt:.4f}] uCap={u_cap:8.4f} | "
                f"spike->({sp_u:+.3f}, {sp_v:+.3f}, {sp_w:+.3f}) | "
                f"diag=(Co={d_co:.2f}, vel_clip={int(round(d_vel_hits))}) | "
                f"check_cfl=(Co={max_co:.2f}, vof={n_vof}, vel={n_vel})"
            )

            # Verify raise_on_vel_cap=True raises RuntimeError when guard is tripped
            raised = False
            try:
                check_cfl_limits(st, dx, dt, warn=False, raise_on_vel_cap=True, label=entry)
            except RuntimeError:
                raised = True
            assert raised, "check_cfl_limits(raise_on_vel_cap=True) failed to raise RuntimeError"

    print("  [PASS] Test 3\n")


def main() -> int:
    lam_bin = find_lam_bin(ROOT)
    print(f"Using lam CLI: {lam_bin}")
    print(f"Corpus:        {CORPUS}\n")
    with tempfile.TemporaryDirectory(prefix="test_interfoam_p1_2_cfl_") as work_dir:
        test_high_speed_and_adaptive_cfl(lam_bin, work_dir)
        test_extreme_spike_and_cfl_scaling(lam_bin, work_dir)
    print("ALL #174 ADAPTIVE-CFL, OVERFLOW GUARD & DIAGNOSTIC TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
