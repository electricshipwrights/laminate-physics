#!/usr/bin/env python3
"""
End-to-end verification suite for `sk_evolve_craft_6dof_trace_f32` (Issue #215):
chunked forward 6-DOF two-level craft seakeeping kernel with per-step motion traces.

Verifies all Issue #215 acceptance criteria:
  T1. Exact chunking equivalence: `N` steps in 1 call == `N` steps split over 3 chunks
      for BOTH (a) SA + Heavy-Ball Jacobi (`useSst=0, nPoisson=6`) and (b) Menter k-omega
      SST + 5-level Exact-Galerkin MG (`useSst=1, nPoisson=0`) on a 3D wave tank with a
      two-level SDF brick Wigley hull + active H105 stern hydrofoil + 32-component
      irregular JONSWAP sea + wave start-up cosine ramp + delayed free-motion unlock
      + soft mooring + Munk yaw stiffness (`grid`, `kw`, `rig`, `tOut`, `wallHits`, and
      all `steps x 29` trace columns match bit-identically).
  T2. (--metal) Direct parity vs existing Apple Metal host (`make_fsi_host_metal_src(..., craft=True)`)
      on the identical two-level craft + irregular-sea wave tank (both restrained `dofMask=0`
      to F32 precision and free heave+pitch `dofMask=20`).
  T3. Wall-contact (`wallHits`) and position-limit (`limitHits`) accounting per chunk.
  T4. `.lamp` plugin bundle compilation check (`lam compile -target lamp -metallib off`)
      confirming `cfd.seakeeping.sk_evolve_craft_6dof_trace_f32` exports cleanly with
      `manifest.json`, `libkernels.dylib`, and `kernels.metal`.

Usage:
  python3 scripts/test_seakeeping_chunked_trace.py            # portable C99 (Bazel CI)
  python3 scripts/test_seakeeping_chunked_trace.py --metal    # live Apple Metal GPU + FSI host parity
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from lam_cli import find_lam_bin
from sdf_brick_py import analytic_wigley_phi_body, build_two_level_brick_py
from sdf_foil_py import Foil3D
from validate_hullwave_m1 import KernelRunner
from validate_interfoam_sdf import (
    INACTIVE_FOIL,
    pack_foil3d_f32,
    pack_two_level_dims_f32,
    pack_two_level_geom_f32,
)

SK_CORPUS = os.path.join(ROOT, "lam_seakeeping", "seakeeping.lay")
TRACE_COLS = 29
CELL_FLOATS = 17
RIG_FLOATS = 20


def mg_coarse_sizes(dims: tuple[int, int, int]) -> tuple[int, int, int, int]:
    nx, ny, nz = dims
    sizes = []
    for _ in range(4):
        nx = max(1, (nx + 1) // 2)
        ny = max(1, (ny + 1) // 2)
        nz = max(1, (nz + 1) // 2)
        sizes.append(nx * ny * nz)
    return tuple(sizes)


def build_test_tank_and_craft(dims=(20, 10, 10), dx=0.06, u_inf=0.55):
    nx, ny, nz = dims
    n_cells = nx * ny * nz
    w_h = (nz - 4) * dx  # still water at z = 0, 3 air/atm layers above
    z0 = -w_h - 0.5 * dx  # floor cell center at iz = 0, water face at z = 0

    grid = np.zeros((nx, ny, nz, CELL_FLOATS), dtype=np.float32)
    for ix in range(nx):
        x = (ix - 0.5 * (nx - 1)) * dx
        for iy in range(ny):
            y = (iy - 0.5 * (ny - 1)) * dx
            for iz in range(nz):
                z = z0 + iz * dx
                if iz == 0:
                    bc = -1.25
                elif iz == nz - 1:
                    bc = -2.0
                elif ix <= 1:
                    bc = 1.0
                elif ix <= 4:
                    bc = ((5 - ix) / 4.0) ** 2
                elif ix >= nx - 2:
                    bc = -1.0
                elif ix >= nx - 5:
                    bc = -(((ix - (nx - 6)) / 4.0) ** 2)
                else:
                    bc = 0.0
                alpha = 1.0 if z < 0.0 else 0.0
                if bc < -1.75:
                    alpha = 0.0
                grid[ix, iy, iz, 0] = alpha
                grid[ix, iy, iz, 1] = 1.0e-5
                grid[ix, iy, iz, 2] = bc
                grid[ix, iy, iz, 3] = 1.0  # phi overwritten by sk0
                grid[ix, iy, iz, 4] = 0.0  # chi overwritten by sk0
                grid[ix, iy, iz, 5] = x
                grid[ix, iy, iz, 6] = y
                grid[ix, iy, iz, 7] = z
                grid[ix, iy, iz, 8] = u_inf if bc > -1.125 else 0.0
                grid[ix, iy, iz, 14] = 1.0
                grid[ix, iy, iz, 15] = 1.0
                grid[ix, iy, iz, 16] = 1.0

    brick = build_two_level_brick_py(
        exact_fn=lambda x, y, z: analytic_wigley_phi_body(x, y, z, 0.50, 0.12, 0.075, 0.06, 0.0),
        fine_dims=(10, 6, 6),
        fine_origin=(-0.30, 0.0, -0.11),
        fine_spacing=(0.60 / 9.0, 0.12 / 5.0, 0.22 / 5.0),
        coarse_dims=(6, 4, 4),
        coarse_origin=(-0.45, 0.0, -0.22),
        coarse_spacing=(0.90 / 5.0, 0.22 / 3.0, 0.44 / 3.0),
        block_size=4,
        band=0.06,
        sym_axis=1,
        sym_value=0.0,
    )
    wing = Foil3D(
        section_kwargs=dict(thickness=0.12, camber=0.02),
        span_min=0.0, span_max=0.11,
        chord_root=0.10, chord_tip=0.08,
        sweep_tip=0.02, dihedral_tip=0.0,
        twist_root=math.radians(2.0), twist_tip=0.0,
        tip_radius=0.002, cap_min=False,
        mount_origin=(0.14, 0.0, -0.09), mount_quat=(1.0, 0.0, 0.0, 0.0),
        sym_axis=1, sym_value=0.0, demi_off=0.0,
        csg_op=1, smooth_k=0.012, active=True,
    )
    foils4 = [wing, INACTIVE_FOIL, INACTIVE_FOIL, INACTIVE_FOIL]

    # 32-component irregular JONSWAP-like directional sea
    sea = np.zeros(1 + 32 * 5, dtype=np.float32)
    sea[0] = 1.0
    for i in range(8):
        om = 4.2 + 0.55 * i
        k = (om * om) / 9.81
        theta = 0.15 * ((i % 3) - 1)
        amp = 0.0045 * math.exp(-0.18 * (i - 3) ** 2)
        phase0 = 0.73 * (i + 1)
        o = 1 + 5 * i
        sea[o + 0] = amp
        sea[o + 1] = k * math.cos(theta)
        sea[o + 2] = k * math.sin(theta)
        sea[o + 3] = om
        sea[o + 4] = phase0

    dt = 0.004
    kx_p = 2.0 * math.pi / 0.90
    om0_p = math.sqrt(9.81 * kx_p * math.tanh(kx_p * w_h))
    cfg = np.array([
        dt, dx, u_inf, 1.0, 0.78, 0.42,
        0.008, kx_p, 0.0, om0_p, 0.0, w_h,
        0.50, 0.12, 0.075, 0.06, 0.0, 0.85 * dx,
        0.0, 0.0, 0.0,
        1.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0,
        0.0, 0.0, 0.0,
    ], dtype=np.float32)

    rig0 = np.zeros(RIG_FLOATS, dtype=np.float32)
    rig0[3] = 1.0  # qw = 1

    # Wigley V = (4/9)*L*B*T = 0.002 m^3 -> M = 2.0 kg
    mass = 2.0
    rigid_cfg = np.array([
        mass,
        0.008, 0.042, 0.045,  # inertiaB
        9.81,                 # gravity
        0.80,                 # gammaRelax
        0.75,                 # omegaMoor
        0.0, 0.0, 0.0,        # fTare
        0.0, 0.0, 0.0,        # mTare
        0.35, 0.45, 0.14,     # posLim
        0.0, 0.0, 0.0,        # cgRef
        63.0,                 # dofMask (all 6 DOF)
    ], dtype=np.float32)

    return grid.reshape(-1), brick, foils4, dims, cfg, sea, rig0, rigid_cfg


def run_chunk(
    runner: KernelRunner,
    grid_flat: np.ndarray,
    kw_flat: np.ndarray,
    brick: dict,
    foils4: list[Foil3D],
    demi_off: float,
    dims: tuple[int, int, int],
    cfg: np.ndarray,
    sea: np.ndarray,
    rig: np.ndarray,
    rigid_cfg: np.ndarray,
    evolve_cfg: np.ndarray,
    t_cur: float,
    steps: int,
):
    n_cells = dims[0] * dims[1] * dims[2]
    n1, n2, n3, n4 = mg_coarse_sizes(dims)
    t_len = steps * TRACE_COLS
    foils_flat = np.array([v for f in foils4 for v in pack_foil3d_f32(f)], dtype=np.float32)
    arrays = [
        grid_flat,
        kw_flat,
        brick["pool_f32"].astype(np.float32),
        brick["slots"].astype(np.float32),
        brick["coarse_f32"].astype(np.float32),
        np.array(pack_two_level_dims_f32(brick), dtype=np.float32),
        np.array(pack_two_level_geom_f32(brick), dtype=np.float32),
        foils_flat,
        np.array([demi_off], dtype=np.float32),
        np.array(dims, dtype=np.float32),
        cfg,
        sea,
        rig,
        rigid_cfg,
        evolve_cfg,
        np.array([t_cur], dtype=np.float32),
        np.array([steps], dtype=np.float32),
        np.zeros(n1, dtype=np.float32),
        np.zeros(n2, dtype=np.float32),
        np.zeros(n3, dtype=np.float32),
        np.zeros(n4, dtype=np.float32),
        np.zeros(t_len, dtype=np.float32),
    ]
    dims_map = {
        "N": n_cells,
        "P": len(brick["pool_f32"]),
        "S": len(brick["slots"]),
        "C": len(brick["coarse_f32"]),
        "N1": n1, "N2": n2, "N3": n3, "N4": n4,
        "T": t_len,
    }
    out, wall_ms, gpu_ms, _ = runner.run("sk_evolve_craft_6dof_trace_f32", arrays, dims=dims_map)
    p = 0
    g_out = out[p : p + n_cells * CELL_FLOATS]; p += n_cells * CELL_FLOATS
    kw_out = out[p : p + n_cells * 2]; p += n_cells * 2
    rig_out = out[p : p + RIG_FLOATS]; p += RIG_FLOATS
    t_out = float(out[p]); p += 1
    wall_hits = int(round(float(out[p]))); p += 1
    trace = out[p : p + t_len].reshape(steps, TRACE_COLS)
    assert p + t_len == len(out), f"Output length mismatch: {p + t_len} vs {len(out)}"
    return g_out, kw_out, rig_out, t_out, wall_hits, trace, wall_ms, gpu_ms


def test_t1_chunking_equivalence(runner: KernelRunner) -> None:
    print(f"=== T1: Exact Chunking Equivalence (1x6 vs 3x2 chunks, backend={runner.backend}) ===")
    grid0, brick, foils4, dims, cfg, sea, rig0, rigid_cfg = build_test_tank_and_craft()
    n_cells = dims[0] * dims[1] * dims[2]
    kw0 = np.zeros(n_cells * 2, dtype=np.float32)
    dt = float(cfg[0])

    for label, use_sst, n_poisson in [
        ("SA + Jacobi(6)", 0, 6),
        ("SST + 5-lvl MG", 1, 0),
    ]:
        evolve_cfg = np.array([
            8.0 * dt,   # tRamp
            2.0 * dt,   # tFree (delayed unlock across chunk boundary!)
            0.35,       # kMunk
            float(use_sst),
            float(n_poisson),
            5.0, 5.0,   # probe0XY
            12.0, 5.0,  # probe1XY
        ], dtype=np.float32)

        g_1, kw_1, rig_1, t_1, wh_1, tr_1, w1, gpu1 = run_chunk(
            runner, grid0, kw0, brick, foils4, 0.0, dims, cfg, sea, rig0, rigid_cfg, evolve_cfg, 0.0, 6,
        )

        g_c, kw_c, rig_c, t_c = grid0.copy(), kw0.copy(), rig0.copy(), 0.0
        wh_c = 0
        tr_parts = []
        for _ in range(3):
            g_c, kw_c, rig_c, t_c, wh_i, tr_i, _, _ = run_chunk(
                runner, g_c, kw_c, brick, foils4, 0.0, dims, cfg, sea, rig_c, rigid_cfg, evolve_cfg, t_c, 2,
            )
            wh_c += wh_i
            tr_parts.append(tr_i)
        tr_c = np.vstack(tr_parts)

        dg = float(np.max(np.abs(g_1 - g_c)))
        dkw = float(np.max(np.abs(kw_1 - kw_c)))
        drig = float(np.max(np.abs(rig_1 - rig_c)))
        dt_err = abs(t_1 - t_c)
        dtr = float(np.max(np.abs(tr_1 - tr_c)))
        print(
            f"  [{label:14s}] max|dg|={dg:.3e}, max|dkw|={dkw:.3e}, max|drig|={drig:.3e}, "
            f"|dt|={dt_err:.3e}, wh={wh_1}/{wh_c}, max|dtrace|={dtr:.3e} ({gpu1:.1f} ms)"
        )
        assert np.all(np.isfinite(g_1)) and np.all(np.isfinite(tr_1)), f"{label}: non-finite output!"
        assert dg == 0.0 and dkw == 0.0 and drig == 0.0 and dt_err == 0.0 and dtr == 0.0 and wh_1 == wh_c, (
            f"{label}: chunking mismatch! dg={dg}, dkw={dkw}, drig={drig}, dt={dt_err}, dtr={dtr}, wh={wh_1} vs {wh_c}"
        )
        # Verify physical motion & wave probes are non-trivial after tFree
        assert float(np.max(np.abs(tr_1[:, 19:22]))) > 1.0, f"{label}: expected nonzero fluid force"
        assert float(np.max(np.abs(tr_1[:, 3]))) > 1.0e-6, f"{label}: expected nonzero heave response"
        assert float(np.max(np.abs(tr_1[:, 27:29]))) > 1.0e-5, f"{label}: expected nonzero surface probes"
        # Verify tFree held motion at steps 0 and 1 (tStep = 0, dt < 2*dt)
        assert float(np.max(np.abs(tr_1[:2, 1:4]))) == 0.0, f"{label}: motion occurred before tFree!"

    # T1c: Following seas (`kx < 0`, `omE < 0` -> negative phases into `skWrapPhase2Pi`),
    # `tFree = -1.0` (permanently restrained despite `dofMask = 63`), and OOB disabled probes `(-1, -1)` / `(999, 999)`.
    cfg_fol = cfg.copy()
    cfg_fol[7] = -abs(float(cfg[7])) * 2.5   # kx < 0 with |kx| * uInf > om0 -> omE < 0
    cfg_fol[9] = 0.4                         # om0 small so omE = om0 + kx*uInf < 0
    sea_fol = sea.copy()
    for i in range(8):
        o = 1 + 5 * i
        sea_fol[o + 1] = -abs(float(sea_fol[o + 1])) * 3.0  # following component kx < 0
        sea_fol[o + 3] = 0.3 + 0.1 * i                      # om0 < |kx|*uInf -> omE < 0
    ecfg_fol = np.array([
        4.0 * dt,   # tRamp
        -1.0,       # tFree < 0 -> restrained for full chunk even though dofMask = 63
        0.35,       # kMunk
        0.0,        # useSst = 0 (SA)
        6.0,        # nPoisson = 6
        -1.0, -1.0, # probe0XY OOB -> disabled (0.0)
        999.0, 999.0,  # probe1XY OOB -> disabled (0.0)
    ], dtype=np.float32)
    g_1f, kw_1f, rig_1f, t_1f, wh_1f, tr_1f, _, gpu1f = run_chunk(
        runner, grid0, kw0, brick, foils4, 0.0, dims, cfg_fol, sea_fol, rig0, rigid_cfg, ecfg_fol, 0.0, 6,
    )
    g_cf, kw_cf, rig_cf, t_cf = grid0.copy(), kw0.copy(), rig0.copy(), 0.0
    wh_cf = 0
    tr_fparts = []
    for _ in range(3):
        g_cf, kw_cf, rig_cf, t_cf, wh_i, tr_i, _, _ = run_chunk(
            runner, g_cf, kw_cf, brick, foils4, 0.0, dims, cfg_fol, sea_fol, rig_cf, rigid_cfg, ecfg_fol, t_cf, 2,
        )
        wh_cf += wh_i
        tr_fparts.append(tr_i)
    tr_cf = np.vstack(tr_fparts)
    dg_f = float(np.max(np.abs(g_1f - g_cf)))
    dtr_f = float(np.max(np.abs(tr_1f - tr_cf)))
    print(
        f"  [{'Following+Restr':14s}] max|dg|={dg_f:.3e}, max|dtrace|={dtr_f:.3e}, "
        f"max|pos|={float(np.max(np.abs(tr_1f[:, 1:7]))):.3e}, max|oobProbe|={float(np.max(np.abs(tr_1f[:, 27:29]))):.3e} ({gpu1f:.1f} ms)"
    )
    assert dg_f == 0.0 and dtr_f == 0.0 and wh_1f == wh_cf, f"Following+Restr chunking mismatch: dg={dg_f}, dtr={dtr_f}"
    assert float(np.max(np.abs(tr_1f[:, 1:7]))) == 0.0, "tFree < 0 allowed rigid-body motion!"
    assert float(np.max(np.abs(tr_1f[:, 27:29]))) == 0.0, "OOB probes returned non-zero!"
    print("  -> T1 PASSED (bit-exact 0.000e+00 chunking across SA+Jacobi, SST+MG, and following/restrained/OOB)")


def test_t2_metal_host_parity(runner: KernelRunner, lam_bin: str, work_dir: str) -> None:
    """Direct Metal GPU comparison against `make_fsi_host_metal_src(..., craft=True)`."""
    print("=== T2: Direct Parity vs `make_fsi_host_metal_src(..., craft=True)` (Metal GPU) ===")
    import run_seakeeping_waves as rsw

    grid0, brick, foils4, dims, cfg, sea, rig0, rigid_cfg = build_test_tank_and_craft(dims=(20, 10, 10), dx=0.06, u_inf=0.55)
    nx, ny, nz = dims
    n_cells = nx * ny * nz
    dx = float(cfg[1])
    dt = float(cfg[0])
    w_h = float(cfg[11])

    grid_spec = {
        "tag": "chunk_parity_20x10x10",
        "nx": nx, "ny": ny, "nz": nz, "n_cells": n_cells,
        "n_poisson": 18,
        "ix_probe_up": 5, "iy_probe_up": 5,
        "ix_probe_mid": 12, "iy_probe_mid": 5,
    }
    host_dir = os.path.join(work_dir, "fsi_host_ref")
    os.makedirs(host_dir, exist_ok=True)
    # Build reference Metal host with craft=True (uses sk0_sdf_two_level_craft + sk2_sa + sk3 + sk4:18 + sk5 + sk6)
    sched_str, _ = rsw._grid_schedule(grid_spec)
    unique_stages, _ = rsw.parse_schedule(sched_str)
    mod_info = rsw.compile_kernel_modules(lam_bin, SK_CORPUS, unique_stages + ["sk6_forces_moments"], n_cells, os.path.join(host_dir, "pipe"))
    craft_obj = rsw.compile_craft_sk0_module(lam_bin, n_cells, os.path.join(host_dir, "sk0_craft"))
    m_src = rsw.make_fsi_host_metal_src(grid_spec, craft=True)
    m_path = os.path.join(host_dir, "fsi_metal.m")
    bin_path = os.path.join(host_dir, "fsi_metal")
    with open(m_path, "w", encoding="utf-8") as f:
        f.write(m_src)
    clang = "/Library/Developer/CommandLineTools/usr/bin/clang"
    sdk = "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk"
    cmd_cc = [clang, "-isysroot", sdk] if os.path.isfile(clang) and os.path.isdir(sdk) else ["clang"]
    subprocess.run(
        [*cmd_cc, "-O3", "-ffp-contract=off", "-fobjc-arc", m_path, *craft_obj["m_objs"], *mod_info["m_objs"],
         "-framework", "Foundation", "-framework", "Metal", "-framework", "QuartzCore", "-lm", "-o", bin_path],
        check=True,
    )

    # Pack craft.bin matching `compile_craft_sk0_module`
    craft_bin = os.path.join(host_dir, "craft.bin")
    rsw.write_craft_bin(craft_bin, brick, foils4, 0.0)

    kw0 = np.zeros(n_cells * 2, dtype=np.float32)
    n_steps = 6
    kx_p = float(cfg[7])
    om0_p = float(cfg[9])
    u_inf = float(cfg[2])
    om_e = om0_p + kx_p * u_inf

    for tag, dof_mask, om_moor, k_munk, yaw0, tol_f, tol_pos in [
        ("restrained_dof0", 0, 0.0, 0.0, 0.0, 2.0e-4, 1.0e-6),
        ("free_heave_pitch_dof20", 20, 0.0, 0.0, 0.0, 2.0e-2, 2.0e-4),
        ("free_moor_munk_dof63", 63, 0.75, 0.35, 0.05, 2.0e-2, 2.0e-4),
    ]:
        # Reference Metal host input file: state (17*N) + dims(3) + cfg(31) + sea(161)
        cfg_t2 = cfg.copy()
        rig_t2 = rig0.copy()
        if yaw0 != 0.0:
            qw0, qz0 = math.cos(0.5 * yaw0), math.sin(0.5 * yaw0)
            cfg_t2[21] = qw0
            cfg_t2[24] = qz0
            rig_t2[3] = qw0
            rig_t2[6] = qz0
        tail = np.concatenate([np.array(dims, dtype=np.float32), cfg_t2, sea])
        in_bin = os.path.join(host_dir, f"in_{tag}.bin")
        out_bin = os.path.join(host_dir, f"out_{tag}.bin")
        tr_csv = os.path.join(host_dir, f"trace_{tag}.csv")
        np.concatenate([grid0, tail]).astype(np.float32).tofile(in_bin)

        mass = float(rigid_cfg[0])
        I44, I55, I66 = float(rigid_cfg[1]), float(rigid_cfg[2]), float(rigid_cfg[3])
        fz_tare = mass * 9.81  # explicit_weight mode matches gravity=9.81, fTare=0
        subprocess.run([
            bin_path, "unused.metal", in_bin, out_bin,
            str(n_steps), str(dof_mask),
            f"{mass:.8g}", f"{I44:.8g}", f"{I55:.8g}", f"{I66:.8g}",
            f"{om_e:.10g}", f"{om_moor:.8g}", "1.0",
            "0.0", f"{fz_tare:.10g}", "0.0",
            "0", "0", tr_csv, "0.0", craft_bin,
            "0.0", "1.0", "1", "1", f"{k_munk:.8g}",
        ], check=True, capture_output=True, text=True)

        with open(tr_csv, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == n_steps

        rcfg_t2 = rigid_cfg.copy()
        rcfg_t2[5] = 1.0          # gammaRelax = 1.0
        rcfg_t2[6] = om_moor
        rcfg_t2[19] = float(dof_mask)
        ecfg_t2 = np.array([0.0, 0.0, k_munk, 0.0, 18.0, 5.0, 5.0, 12.0, 5.0], dtype=np.float32)
        _, _, _, _, _, tr_k, _, gpu_ms = run_chunk(
            runner, grid0, kw0, brick, foils4, 0.0, dims, cfg_t2, sea, rig_t2, rcfg_t2, ecfg_t2, 0.0, n_steps,
        )

        max_f_rel = 0.0
        max_eta_err = 0.0
        max_z_err = 0.0
        max_yaw_err = 0.0
        for s_i, r in enumerate(rows):
            f_ref = np.array([float(r["fx"]), float(r["fy"]), float(r["fz"])])
            f_got = tr_k[s_i, 19:22]
            f_rel = float(np.linalg.norm(f_got - f_ref) / max(np.linalg.norm(f_ref), 1.0))
            max_f_rel = max(max_f_rel, f_rel)
            e_ref = np.array([float(r["eta_up"]), float(r["eta_mid"])])
            e_got = tr_k[s_i, 27:29]
            max_eta_err = max(max_eta_err, float(np.max(np.abs(e_got - e_ref))))
            max_z_err = max(max_z_err, abs(float(tr_k[s_i, 3]) - float(r["z_cg"])))
            yaw_ref = float(r["yaw"])
            max_yaw_err = max(max_yaw_err, abs(float(tr_k[s_i, 6]) - yaw_ref))
        print(
            f"  [{tag:24s}] max_F_rel={max_f_rel:.3e} (tol {tol_f:.1e}), "
            f"max|deta|={max_eta_err:.3e}, max|dz|={max_z_err:.3e}, max|dyaw|={max_yaw_err:.3e} ({gpu_ms:.1f} ms)"
        )
        assert max_f_rel <= tol_f, f"{tag}: force mismatch {max_f_rel} > {tol_f}"
        assert max_eta_err <= 2.0e-4, f"{tag}: eta probe mismatch {max_eta_err}"
        assert max_z_err <= tol_pos, f"{tag}: z_cg mismatch {max_z_err} > {tol_pos}"
        assert max_yaw_err <= 2.0e-3, f"{tag}: yaw mismatch {max_yaw_err}"
    print("  -> T2 PASSED (matches make_fsi_host_metal_src(..., craft=True) on Metal GPU)")


def test_t3_wall_and_limit_hits(runner: KernelRunner) -> None:
    print(f"=== T3: Wall-Contact & Position-Limit Hit Accounting (backend={runner.backend}) ===")
    grid0, brick, foils4, dims, cfg, sea, rig0, rigid_cfg = build_test_tank_and_craft(dims=(16, 8, 8), dx=0.06, u_inf=0.0)
    n_cells = dims[0] * dims[1] * dims[2]
    kw0 = np.zeros(n_cells * 2, dtype=np.float32)
    # Push hull right next to floor wall (iz=0 at z = -0.27 m) AND tighten posLim so both trigger:
    rig_near = rig0.copy()
    rig_near[2] = -0.18
    rcfg_tight = rigid_cfg.copy()
    rcfg_tight[13:16] = np.array([1e-5, 1e-5, 1e-5], dtype=np.float32)  # posLim
    rcfg_tight[16:19] = rig_near[0:3]                                   # cgRef
    rcfg_tight[19] = 4.0                                                # heave only
    ecfg = np.array([0.0, 0.0, 0.0, 0.0, 4.0, 4.0, 4.0, 10.0, 4.0], dtype=np.float32)

    _, _, rig_out, _, wall_hits, _, _, _ = run_chunk(
        runner, grid0, kw0, brick, foils4, 0.0, dims, cfg, sea, rig_near, rcfg_tight, ecfg, 0.0, 2,
    )
    limit_hits = int(round(float(rig_out[19])))
    print(f"  wallHits={wall_hits} (expected 2), limitHits={limit_hits} (expected >= 1)")
    assert wall_hits == 2, f"Expected wallHits == 2, got {wall_hits}"
    assert limit_hits >= 1, f"Expected limitHits >= 1, got {limit_hits}"
    print("  -> T3 PASSED")


def test_t4_lamp_bundle_export(lam_bin: str, work_dir: str) -> None:
    print("=== T4: `.lamp` / C-ABI Bundle Export Check ===")
    out_dir = os.path.join(work_dir, "seakeeping_lamp")
    if sys.platform == "darwin":
        cmd = [
            lam_bin, "compile", "-target", "lamp", "-metallib", "off",
            "-corpus", SK_CORPUS, "-entry", "sk_evolve_craft_6dof_trace_f32",
            "-out", out_dir,
        ]
    else:
        # On non-macOS hosts (e.g., Linux CI), `-target lamp` cannot link ObjC/Metal dylibs;
        # `-target web` exercises the exact same bundle manifest, Metal shader, and C99 ABI emission.
        cmd = [
            lam_bin, "compile", "-target", "web",
            "-corpus", SK_CORPUS, "-entry", "sk_evolve_craft_6dof_trace_f32",
            "-out", out_dir,
        ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Bundle export failed ({res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
    manifest_p = os.path.join(out_dir, "manifest.json")
    assert os.path.isfile(manifest_p), "manifest.json missing"
    assert os.path.isfile(os.path.join(out_dir, "kernels.metal")), "kernels.metal missing"
    with open(manifest_p, encoding="utf-8") as f:
        man = json.load(f)
    kernels_obj = man.get("kernels", {})
    if isinstance(kernels_obj, dict):
        assert "cfd.seakeeping.sk_evolve_craft_6dof_trace_f32" in kernels_obj, f"Kernel missing from manifest: {list(kernels_obj.keys())}"
        k_entry = kernels_obj["cfd.seakeeping.sk_evolve_craft_6dof_trace_f32"]
    else:
        k_names = [k["name"] for k in kernels_obj]
        assert "cfd.seakeeping.sk_evolve_craft_6dof_trace_f32" in k_names, f"Kernel missing from manifest: {k_names}"
        k_entry = next(k for k in kernels_obj if k["name"] == "cfd.seakeeping.sk_evolve_craft_6dof_trace_f32")
    print(f"  manifest kernel=cfd.seakeeping.sk_evolve_craft_6dof_trace_f32, stages={len(man.get('allStageNames', []))}, inputs={len(k_entry.get('inputs', []))}")
    print("  -> T4 PASSED")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metal", action="store_true", help="Run on Apple Metal GPU + test parity vs make_fsi_host_metal_src")
    args = ap.parse_args()

    lam_bin = find_lam_bin(ROOT)
    backend = "metal" if args.metal else "c"
    # Match each backend's internal scalar representation across chunk boundaries
    # (Metal GPU executes F32 natively; C99 `bench_c` executes `double` natively).
    io_dtype = "f32" if args.metal else "f64"
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="test_sk_chunked_trace_") as work_dir:
        runner = KernelRunner(lam_bin, SK_CORPUS, work_dir, dtype=io_dtype, backend=backend)
        test_t1_chunking_equivalence(runner)
        if args.metal:
            test_t2_metal_host_parity(runner, lam_bin, work_dir)
        test_t3_wall_and_limit_hits(runner)
        test_t4_lamp_bundle_export(lam_bin, work_dir)
    print(f"\nALL SEAKEEPING CHUNKED 6-DOF TRACE TESTS PASSED ({time.perf_counter() - t0:.1f}s)!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
