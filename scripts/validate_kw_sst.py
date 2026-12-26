#!/usr/bin/env python3
"""
Issue #177 Validation Suite: Menter (2003) k-omega SST Turbulence Closure
across `lam_interfoam` (SDF cut-cell URANS) and `lam_seakeeping` (6-DOF two-phase waves).

Covers five live validation pillars on Apple Metal GPU (+ C99 parity):
  1. [parity]    Multi-step Metal GPU vs C99 parity, positivity (`nuT >= 0`, finite, `fault=0x0`),
                 and persistent ping-pong `(k, omega)` aux-buffer + checkpoint (`--aux-in`/`--aux-out`)
                 continuity verification for BOTH `if2_sdf_mom_sst_predict` and `sk2_mom_sst_predict`.
  2. [waves60s]  60 s irregular JONSWAP seakeeping wave propagation (`lam_seakeeping`,
                 `sk2_mom_sst_predict` vs `sk2_mom_sa_predict`, `Hs = 0.06 m`, `Tp = 1.6 s`,
                 10,000 steps = 60.0 s): verifies wave `Hs` retention >= 95% and zero free-surface
                 `nu_t` blowup (Larsen-Fuhrman 2018 + Egorov 2004).
  3. [foils]     `U1_urans_foil` 2D NACA 0012 (alpha = 0, 4, 8, 12 deg, Re = 3e6) and NACA 2412
                 (alpha = -2, 0, +2, +5 deg, Re = 3e6) polars (`if2_sdf_mom_sst_predict` vs SA
                 and Abbott & von Doenhoff / Ladson EFD).
  4. [hb5]       `HB-5` Hummingbird catamaran calm-water hull drag (`U = 6.0 m/s`, `lam_interfoam`)
                 comparing `k-omega SST` (with continuous aux checkpointing) vs `SA` vs OpenFOAM `kOmegaSST`.
  5. [dtmb5415]  SIMMAN 2008 DTMB 5415 static drift (`beta = 10 deg`, `Fn = 0.280`, `Lpp = 5.72 m`,
                 `lam_seakeeping` full-ship signed SNAME wrench `(FX, FY, MZ)`) comparing `k-omega SST`
                 (with continuous aux checkpointing) vs `SA` vs INSEAN C.2340 EFD.

Usage:
  python3 scripts/validate_kw_sst.py
  python3 scripts/validate_kw_sst.py --only parity,waves60s
  python3 scripts/validate_kw_sst.py --strict --json-out /tmp/kw_sst_report.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import irregular_sea
from gen_lam_interfoam import sdf_face_openings
from lam_cache import compute_source_digest, user_work_dir, verify_work_digest, write_work_digest
from lam_cli import find_lam_bin
from lam_sim import (
    _clang_cmd,
    compile_kernel,
    compile_kernel_modules,
    compile_pipeline,
    parse_fault_bits,
    parse_schedule,
)
from run_interfoam_dambreak import parse_pipe_metrics
from sdf_brick_py import read_two_level_brick_laminate
from validate_interfoam_sdf import (
    CORPUS as IF_CORPUS,
    INACTIVE_FOIL,
    SCHED_SDF_SA,
    SCHED_SDF_SST,
    append_tail,
    apply_solid_vel_init,
    build_base_tank_sdf,
    pack_pose_f32,
    pack_sdf_input_binary,
    pack_two_level_dims_f32,
    pack_two_level_geom_f32,
    run_diag_metal,
)
from validate_viscous_hydrofoil import (
    LADSON_PATH,
    LIT_PATH,
    _run_2d_naca_polar,
    load_json,
    naca4_sdf_2d,
)

SK_CORPUS = os.path.join(ROOT, "lam_seakeeping", "seakeeping.lay")
BRICKS_DIR = os.path.join(ROOT, "validation", "bricks")
G = 9.81


# =============================================================================
# Pillar 1: Metal vs C99 Parity + Persistent Aux-Buffer Verification
# =============================================================================

def run_parity(lam_bin: str, work_dir: str) -> dict:
    print("\n=== [Pillar 1] Metal vs C99 Parity & Positivity (`if2_sdf_mom_sst_predict` & `sk2_mom_sst_predict`) ===", flush=True)
    pdir = os.path.join(work_dir, "parity")
    os.makedirs(pdir, exist_ok=True)

    # 1a. lam_interfoam SDF SST pipeline (24 x 4 x 20, submerged NACA 0012 at 4 deg, 20 steps)
    dims_if = (24, 4, 20)
    nx, ny, nz = dims_if
    n_if = nx * ny * nz
    dx = 0.05
    U = 4.0
    dt = 0.30 * dx / U
    xs = (np.arange(nx, dtype=np.float64) + 0.5) * dx
    zs = (np.arange(nz, dtype=np.float64) + 0.5) * dx
    X2, Z2 = np.meshgrid(xs, zs, indexing="ij")

    def phi_if(off):
        d2 = naca4_sdf_2d(X2 + off[0] * dx, Z2 + off[2] * dx, 0.0, 0.0, 0.12, 0.40, 4.0, 0.45, 0.50)
        return np.broadcast_to(d2[:, None, :], dims_if)

    bc = np.zeros(dims_if, dtype=np.float32)
    bc[:3, :, :] = 0.65
    bc[-3:, :, :] = 0.65
    bc[:, :, 0] = -1.0
    bc[:, :, -1] = -1.0
    fl = (bc > -0.5).astype(np.float32)
    phi = phi_if((0.0, 0.0, 0.0))
    sig = np.clip(0.5 - phi / (2.0 * 0.65 * dx), 0.0, 1.0)
    chi = (sig * sig * (3.0 - 2.0 * sig) * fl).astype(np.float32)
    ops = sdf_face_openings(phi_if, dx, bc=bc).astype(np.float32)

    st_if = np.zeros(dims_if + (15,), dtype=np.float32)
    st_if[..., 0] = fl
    st_if[..., 1] = 1e-5 * fl
    st_if[..., 2] = -1e-3
    st_if[..., 3] = bc
    st_if[..., 4] = phi.astype(np.float32)
    st_if[..., 5] = chi
    st_if[..., 6] = U * fl
    st_if[..., 12:15] = ops
    st_if = apply_solid_vel_init(st_if, dx)

    sched_if = "if2_sdf_mom_sst_predict:1,if3_sdf_prgh_rhs_init:1,if4_sdf_prgh_mg:1,if5_sdf_vel_correct:1"
    if_dir = os.path.join(pdir, "if_sst")
    pipe_c_if, pipe_m_if = compile_pipeline(lam_bin, IF_CORPUS, sched_if, n_if, if_dir)
    tail_if = np.array([nx, ny, nz, dt, dx, U, 0.0, 0.78, 0.58], dtype=np.float32)
    in_if = os.path.join(if_dir, "in.bin")
    out_c_if = os.path.join(if_dir, "out_c.bin")
    out_m_if = os.path.join(if_dir, "out_m.bin")
    with open(in_if, "wb") as f:
        st_if.tofile(f)
        tail_if.tofile(f)

    rc_if = subprocess.run([pipe_c_if, in_if, out_c_if, "20"], capture_output=True, text=True, check=True)
    rm_if = subprocess.run([pipe_m_if, in_if, out_m_if, "20"], capture_output=True, text=True, check=True)
    flt_c_if = parse_fault_bits(rc_if.stdout)
    flt_m_if = parse_fault_bits(rm_if.stdout)
    assert flt_c_if == 0 and flt_m_if == 0, f"Fault in if2_sdf_mom_sst_predict: C99={flt_c_if}, Metal={flt_m_if}"
    arr_c_if = np.fromfile(out_c_if, dtype=np.float32).reshape(dims_if + (15,))
    arr_m_if = np.fromfile(out_m_if, dtype=np.float32).reshape(dims_if + (15,))
    assert np.all(np.isfinite(arr_c_if)) and np.all(np.isfinite(arr_m_if)), "Non-finite state in if2_sdf_mom_sst_predict!"
    assert float(np.min(arr_c_if[..., 1])) >= 0.0 and float(np.min(arr_m_if[..., 1])) >= 0.0, (
        f"Negative nuT in if2_sdf_mom_sst_predict: C99={np.min(arr_c_if[..., 1])}, Metal={np.min(arr_m_if[..., 1])}"
    )
    vel_rel_if = float(np.max(np.abs(arr_c_if[..., 6:9] - arr_m_if[..., 6:9])) / max(float(np.max(np.abs(arr_c_if[..., 6:9]))), 1e-6))
    nut_max_if = float(np.max(arr_m_if[..., 1]))
    nut_rel_if = float(np.max(np.abs(arr_c_if[..., 1] - arr_m_if[..., 1])) / max(nut_max_if, 1e-9))
    assert vel_rel_if < 1e-4, f"IF-SST C99/Metal vel_rel too large: {vel_rel_if:.2e}"
    assert nut_rel_if < 5e-3, f"IF-SST C99/Metal nuT_rel too large: {nut_rel_if:.2e}"

    # Verify persistent ping-pong `(k, omega)` aux buffer + `--aux-in`/`--aux-out` checkpoint continuity:
    # 10 + 10 steps with aux checkpoint must match 20 contiguous steps to ~0, while cold restart must differ.
    out_10 = os.path.join(if_dir, "out_m_10.bin")
    in_10 = os.path.join(if_dir, "in_m_10.bin")
    aux_10 = os.path.join(if_dir, "aux_m_10.bin")
    out_10_10 = os.path.join(if_dir, "out_m_10_10.bin")
    out_cold = os.path.join(if_dir, "out_m_cold.bin")
    subprocess.run([pipe_m_if, in_if, out_10, "10", "--aux-out", aux_10], capture_output=True, text=True, check=True)
    with open(in_10, "wb") as f:
        np.fromfile(out_10, dtype=np.float32).tofile(f)
        tail_if.tofile(f)
    subprocess.run([pipe_m_if, in_10, out_10_10, "10", "--aux-in", aux_10], capture_output=True, text=True, check=True)
    subprocess.run([pipe_m_if, in_10, out_cold, "10"], capture_output=True, text=True, check=True)
    arr_cont = np.fromfile(out_10_10, dtype=np.float32).reshape(dims_if + (15,))
    arr_cold = np.fromfile(out_cold, dtype=np.float32).reshape(dims_if + (15,))
    aux_cont_diff = float(np.max(np.abs(arr_cont - arr_m_if)))
    aux_cold_nut_diff = float(np.max(np.abs(arr_cold[..., 1] - arr_m_if[..., 1])))
    assert aux_cont_diff <= 1e-6, f"IF-SST aux checkpoint continuity broken: max_diff={aux_cont_diff:.2e}"
    assert aux_cold_nut_diff > 1e-7, f"IF-SST aux buffer did not persist across steps (cold==cont, diff={aux_cold_nut_diff:.2e})"
    print(
        f"  [IF-SST 20 steps] C99 vs Metal: vel_rel={vel_rel_if:.2e}, nuT_rel={nut_rel_if:.2e}, max_nuT={nut_max_if:.3e} m^2/s | "
        f"aux_cont_diff={aux_cont_diff:.2e}, cold_diff={aux_cold_nut_diff:.2e} | fault=0x{flt_c_if | flt_m_if:x}",
        flush=True,
    )

    # 1b. lam_seakeeping SST pipeline (24 x 4 x 16 two-phase wave tank, 20 steps)
    dims_sk = (24, 4, 16)
    nx_s, ny_s, nz_s = dims_sk
    n_sk = nx_s * ny_s * nz_s
    dx_s = 0.08
    dt_s = 0.008
    water_depth = 8.0 * dx_s
    ix = np.arange(nx_s, dtype=np.float64)[:, None, None]
    iy = np.arange(ny_s, dtype=np.float64)[None, :, None]
    iz = np.arange(nz_s, dtype=np.float64)[None, None, :]
    x = np.broadcast_to((ix - 0.5 * nx_s) * dx_s, dims_sk).copy()
    y = np.broadcast_to((iy - 0.5 * ny_s + 0.5) * dx_s, dims_sk).copy()
    z = np.broadcast_to((iz - 8.5) * dx_s, dims_sk).copy()
    bc_s = np.zeros(dims_sk, dtype=np.float32)
    bc_s[:3, :, :] = 0.75
    bc_s[-3:, :, :] = -0.75
    bc_s[:, 0, :] = -1.25
    bc_s[:, -1, :] = -1.25
    bc_s[:, :, 0] = -1.25
    bc_s[:, :, -1] = -2.0
    fl_s = (bc_s > -1.125).astype(np.float32)
    eta0 = 0.03 * np.cos(2.0 * math.pi * x / 1.6)
    alpha_s = np.clip(0.5 + (eta0 - z) / dx_s, 0.0, 1.0) * fl_s

    st_sk = np.zeros(dims_sk + (17,), dtype=np.float32)
    st_sk[..., 0] = alpha_s
    st_sk[..., 1] = 1e-5 * fl_s
    st_sk[..., 2] = bc_s
    st_sk[..., 3] = 10.0  # open tank (no hull)
    st_sk[..., 5] = x
    st_sk[..., 6] = y
    st_sk[..., 7] = z
    st_sk[..., 8] = 0.6 * fl_s
    st_sk[..., 14:17] = 1.0

    cfg31 = [dt_s, dx_s, 0.6, 1.0, 0.78, 0.42, 0.03, 2.0 * math.pi / 1.6, 0.0, math.sqrt(G * 2.0 * math.pi / 1.6), 0.0, water_depth, 0.2, 0.1, 0.1, 0.1, 0.0, 0.85 * dx_s, 0.0, 0.0, 50.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    tail_sk = np.array([float(nx_s), float(ny_s), float(nz_s)] + [float(v) for v in cfg31] + irregular_sea.sea_tail_floats(None), dtype=np.float32)

    sched_sk = "sk2_mom_sst_predict:1,sk3_prgh_rhs_init:1,sk4_prgh_mg:1,sk5_vof_vel_step:1"
    sk_dir = os.path.join(pdir, "sk_sst")
    pipe_c_sk, pipe_m_sk = compile_pipeline(lam_bin, SK_CORPUS, sched_sk, n_sk, sk_dir)
    in_sk = os.path.join(sk_dir, "in.bin")
    out_c_sk = os.path.join(sk_dir, "out_c.bin")
    out_m_sk = os.path.join(sk_dir, "out_m.bin")
    with open(in_sk, "wb") as f:
        st_sk.tofile(f)
        tail_sk.tofile(f)

    rc_sk = subprocess.run([pipe_c_sk, in_sk, out_c_sk, "20"], capture_output=True, text=True, check=True)
    rm_sk = subprocess.run([pipe_m_sk, in_sk, out_m_sk, "20"], capture_output=True, text=True, check=True)
    flt_c_sk = parse_fault_bits(rc_sk.stdout)
    flt_m_sk = parse_fault_bits(rm_sk.stdout)
    assert flt_c_sk == 0 and flt_m_sk == 0, f"Fault in sk2_mom_sst_predict: C99={flt_c_sk}, Metal={flt_m_sk}"
    arr_c_sk = np.fromfile(out_c_sk, dtype=np.float32).reshape(dims_sk + (17,))
    arr_m_sk = np.fromfile(out_m_sk, dtype=np.float32).reshape(dims_sk + (17,))
    assert np.all(np.isfinite(arr_c_sk)) and np.all(np.isfinite(arr_m_sk)), "Non-finite state in sk2_mom_sst_predict!"
    assert float(np.min(arr_c_sk[..., 1])) >= 0.0 and float(np.min(arr_m_sk[..., 1])) >= 0.0, (
        f"Negative nuT in sk2_mom_sst_predict: C99={np.min(arr_c_sk[..., 1])}, Metal={np.min(arr_m_sk[..., 1])}"
    )
    vel_rel_sk = float(np.max(np.abs(arr_c_sk[..., 8:11] - arr_m_sk[..., 8:11])) / max(float(np.max(np.abs(arr_c_sk[..., 8:11]))), 1e-6))
    alpha_max_sk = float(np.max(np.abs(arr_c_sk[..., 0] - arr_m_sk[..., 0])))
    nut_max_sk = float(np.max(arr_m_sk[..., 1]))
    nut_rel_sk = float(np.max(np.abs(arr_c_sk[..., 1] - arr_m_sk[..., 1])) / max(nut_max_sk, 1e-9))
    assert vel_rel_sk < 1e-4, f"SK-SST C99/Metal vel_rel too large: {vel_rel_sk:.2e}"
    assert alpha_max_sk < 1e-4, f"SK-SST C99/Metal alpha_diff too large: {alpha_max_sk:.2e}"
    assert nut_rel_sk < 5e-3, f"SK-SST C99/Metal nuT_rel too large: {nut_rel_sk:.2e}"

    # Verify SK-SST aux checkpoint continuity (10 + 10 with --aux-out/--aux-in == 20 contiguous)
    sk_out_10 = os.path.join(sk_dir, "out_m_10.bin")
    sk_in_10 = os.path.join(sk_dir, "in_m_10.bin")
    sk_aux_10 = os.path.join(sk_dir, "aux_m_10.bin")
    sk_out_10_10 = os.path.join(sk_dir, "out_m_10_10.bin")
    subprocess.run([pipe_m_sk, in_sk, sk_out_10, "10", "--aux-out", sk_aux_10], capture_output=True, text=True, check=True)
    with open(sk_in_10, "wb") as f:
        np.fromfile(sk_out_10, dtype=np.float32).tofile(f)
        tail_sk.tofile(f)
    subprocess.run([pipe_m_sk, sk_in_10, sk_out_10_10, "10", "--aux-in", sk_aux_10], capture_output=True, text=True, check=True)
    sk_cont_diff = float(np.max(np.abs(np.fromfile(sk_out_10_10, dtype=np.float32).reshape(dims_sk + (17,)) - arr_m_sk)))
    assert sk_cont_diff <= 1e-6, f"SK-SST aux checkpoint continuity broken: max_diff={sk_cont_diff:.2e}"
    print(
        f"  [SK-SST 20 steps] C99 vs Metal: vel_rel={vel_rel_sk:.2e}, nuT_rel={nut_rel_sk:.2e}, alpha_diff={alpha_max_sk:.2e}, "
        f"max_nuT={nut_max_sk:.3e} m^2/s | aux_cont_diff={sk_cont_diff:.2e} | fault=0x{flt_c_sk | flt_m_sk:x}",
        flush=True,
    )
    return {
        "if_sst": {
            "vel_rel": vel_rel_if,
            "nut_rel": nut_rel_if,
            "max_nuT": nut_max_if,
            "aux_cont_diff": aux_cont_diff,
            "aux_cold_nut_diff": aux_cold_nut_diff,
            "fault": flt_c_if | flt_m_if,
            "c_stdout": rc_if.stdout.strip(),
            "m_stdout": rm_if.stdout.strip(),
        },
        "sk_sst": {
            "vel_rel": vel_rel_sk,
            "nut_rel": nut_rel_sk,
            "alpha_diff": alpha_max_sk,
            "max_nuT": nut_max_sk,
            "aux_cont_diff": sk_cont_diff,
            "fault": flt_c_sk | flt_m_sk,
        },
    }


# =============================================================================
# Pillar 2: 60 s Irregular JONSWAP Seakeeping Wave Propagation (`lam_seakeeping`)
# =============================================================================

def _build_wave_flume_metal_bin(lam_bin: str, work_dir: str, tag: str, mom_stage: str, nx: int, ny: int, nz: int) -> str:
    """Builds a standalone Metal GPU runner for 60 s irregular-sea propagation with live wave-gauge & nuT logging."""
    bdir = os.path.join(work_dir, f"flume_{tag}")
    os.makedirs(bdir, exist_ok=True)
    host_bin = os.path.join(bdir, "run_flume_metal")
    host_m = os.path.join(bdir, "run_flume_metal.m")

    n_cells = nx * ny * nz
    sched = f"{mom_stage}:1,sk3_prgh_rhs_init:1,sk4_prgh_mg:1,sk5_vof_vel_step:1"
    unique_stages, sched_pairs = parse_schedule(sched)
    sched_flat = [uidx for uidx, rep in sched_pairs for _ in range(rep)]
    n_stages = len(unique_stages)
    n_disp = len(sched_flat)

    mod_info = compile_kernel_modules(lam_bin, SK_CORPUS, unique_stages, n_cells, bdir, build_metal=True)
    cell_floats = 17
    tail_floats = mod_info["tail_floats"]
    state_floats = cell_floats * n_cells

    m_init_decls = "\n".join(f"extern void lam_mod_m_init_{i}(id<MTLDevice>);" for i in range(n_stages))
    m_enc_decls = "\n".join(
        f"extern void lam_mod_m_encode_{i}(id<MTLDevice>, id<MTLCommandQueue>, id<MTLCommandBuffer>*, id<MTLComputeCommandEncoder>*, id<MTLBuffer>, int32_t, id<MTLBuffer>, const float*, id<MTLBuffer>, uint32_t*);"
        for i in range(n_stages)
    )
    m_init_calls = "\n        ".join(f"lam_mod_m_init_{i}(dev);" for i in range(n_stages))
    m_fn_arr = ", ".join(f"lam_mod_m_encode_{i}" for i in range(n_stages))
    sched_init = ", ".join(str(x) for x in sched_flat)

    src = f"""#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

{m_init_decls}
{m_enc_decls}
typedef void (*lam_m_enc_fn_t)(id<MTLDevice>, id<MTLCommandQueue>, id<MTLCommandBuffer>*, id<MTLComputeCommandEncoder>*, id<MTLBuffer>, int32_t, id<MTLBuffer>, const float*, id<MTLBuffer>, uint32_t*);
static lam_m_enc_fn_t kMFns[{n_stages}] = {{ {m_fn_arr} }};
static const int kSched[{n_disp}] = {{ {sched_init} }};

static void flush_gpu(id<MTLCommandBuffer>* cb, id<MTLComputeCommandEncoder>* enc) {{
    if (*enc != nil) {{ [*enc endEncoding]; *enc = nil; }}
    if (*cb != nil) {{ [*cb commit]; [*cb waitUntilCompleted]; *cb = nil; }}
}}

int main(int argc, char** argv) {{
    @autoreleasepool {{
        if (argc < 7) {{ fprintf(stderr, "Usage: %s <in.bin> <omega_e_32.bin> <steps> <ix1> <ix2> <csv_out>\\n", argv[0]); return 1; }}
        const char* in_path = argv[1];
        const char* om_path = argv[2];
        int steps = atoi(argv[3]);
        int ix1 = atoi(argv[4]);
        int ix2 = atoi(argv[5]);
        const char* csv_path = argv[6];

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return 2;
        {m_init_calls}
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        id<MTLBuffer> fault_buf = [dev newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
        *(uint32_t*)[fault_buf contents] = 0u;

        id<MTLBuffer> bufA = [dev newBufferWithLength:(size_t){state_floats} * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufB = [dev newBufferWithLength:(size_t){state_floats} * sizeof(float) options:MTLResourceStorageModeShared];
        float* tail = (float*)malloc((size_t){tail_floats} * sizeof(float));
        float om_e[32], eps0[32];

        FILE* fi = fopen(in_path, "rb");
        if (!fi || fread([bufA contents], sizeof(float), {state_floats}, fi) != {state_floats}) return 3;
        if (fread(tail, sizeof(float), {tail_floats}, fi) != {tail_floats}) return 4;
        fclose(fi);

        FILE* fo = fopen(om_path, "rb");
        if (!fo || fread(om_e, sizeof(float), 32, fo) != 32) return 5;
        fclose(fo);
        // Sea components start at tail[35]: 32 * (amp, kx, ky, omega0, phase)
        for (int k = 0; k < 32; k++) eps0[k] = tail[35 + 5 * k + 4];

        const double dt = (double)tail[3];
        const double dx = (double)tail[4];
        const int ny = {ny}, nz = {nz};
        const int iy_mid = ny / 2;

        FILE* fc = fopen(csv_path, "w");
        if (!fc) return 6;
        fprintf(fc, "step,t_s,eta1_m,eta2_m,max_nut_fs,mean_nut_fs,max_nut_all\\n");

        id<MTLCommandBuffer> cb = nil;
        id<MTLComputeCommandEncoder> enc = nil;
        id<MTLBuffer> cur_in = bufA;
        id<MTLBuffer> cur_out = bufB;
        uint32_t flt = 0u;
        double t0 = CACurrentMediaTime();

        const int sample_every = 5;
        for (int s = 0; s < steps; s++) {{
            double t_next = (double)(s + 1) * dt;
            for (int k = 0; k < 32; k++) {{
                tail[35 + 5 * k + 4] = (float)(eps0[k] + (double)om_e[k] * t_next);
            }}
            for (int d = 0; d < {n_disp}; d++) {{
                kMFns[kSched[d]](dev, queue, &cb, &enc, fault_buf, {n_cells}, cur_in, tail, cur_out, &flt);
                id<MTLBuffer> tmp = cur_in; cur_in = cur_out; cur_out = tmp;
            }}
            if (((s + 1) % sample_every) == 0) {{
                flush_gpu(&cb, &enc);
                flt |= *(const uint32_t*)[fault_buf contents];
                if (flt != 0u) {{ fprintf(stderr, "FAULT at step %d: 0x%x\\n", s + 1, flt); fclose(fc); return 10; }}
                const float* st = (const float*)[cur_in contents];
                double z_bot = (double)st[((ix1 * ny + iy_mid) * nz + 1) * 17 + 7] - 0.5 * dx;
                double h1 = 0.0, h2 = 0.0;
                for (int iz = 1; iz < nz - 1; iz++) {{
                    h1 += (double)st[((ix1 * ny + iy_mid) * nz + iz) * 17 + 0] * dx;
                    h2 += (double)st[((ix2 * ny + iy_mid) * nz + iz) * 17 + 0] * dx;
                }}
                double eta1 = z_bot + h1;
                double eta2 = z_bot + h2;
                double max_nut_fs = 0.0, sum_nut_fs = 0.0, max_nut_all = 0.0;
                int n_fs = 0;
                for (int ix = ix1; ix <= ix2; ix++) {{
                    for (int iz = 1; iz < nz - 1; iz++) {{
                        const float* c = st + ((ix * ny + iy_mid) * nz + iz) * 17;
                        double a = (double)c[0];
                        double nt = (double)c[1];
                        if (nt > max_nut_all) max_nut_all = nt;
                        if (a > 0.05 && a < 0.95) {{
                            if (nt > max_nut_fs) max_nut_fs = nt;
                            sum_nut_fs += nt;
                            n_fs++;
                        }}
                    }}
                }}
                double mean_nut_fs = n_fs > 0 ? sum_nut_fs / (double)n_fs : 0.0;
                fprintf(fc, "%d,%.4f,%.6f,%.6f,%.6e,%.6e,%.6e\\n", s + 1, t_next, eta1, eta2, max_nut_fs, mean_nut_fs, max_nut_all);
            }}
        }}
        flush_gpu(&cb, &enc);
        double wall_s = CACurrentMediaTime() - t0;
        fclose(fc);
        free(tail);
        printf("steps=%d wall_s=%.2f ms_per_step=%.3f fault=0x%x\\n", steps, wall_s, wall_s * 1e3 / (double)steps, flt);
        return 0;
    }}
}}
"""
    with open(host_m, "w", encoding="utf-8") as f:
        f.write(src)
    subprocess.run(
        [*_clang_cmd(), "-O3", "-ffp-contract=off", "-fobjc-arc", host_m, *mod_info["m_objs"],
         "-framework", "Foundation", "-framework", "Metal", "-framework", "QuartzCore", "-lm", "-o", host_bin],
        check=True,
    )
    return host_bin


def run_waves_60s(lam_bin: str, work_dir: str) -> dict:
    print("\n=== [Pillar 2] 60 s Irregular JONSWAP Seakeeping Wave Propagation (`sk2_mom_sst_predict` vs `sk2_mom_sa_predict`) ===", flush=True)
    # 160 x 4 x 32 periodic-y wave flume, dx = 0.05 m (L = 8.0 m, h = 1.00 m), Tp = 1.6 s (lambda_p ~ 3.9 m), Hs = 0.06 m
    # Wave-maker sponge: i = 0..28 (1.45 m), test section: i = 29..119 (4.55 m), beach sponge: i = 120..159 (2.00 m)
    # Wave gauges at ix1 = 36 (x = 1.80 m, just past wave maker) and ix2 = 66 (x = 3.30 m, 1.50 m midship test fetch)
    dims = (160, 4, 32)
    nx, ny, nz = dims
    dx = 0.05
    dt = 0.006  # 10,000 steps = 60.0 s physical time
    n_steps = 10000
    n_water_z = 20
    water_depth = n_water_z * dx
    hs_target = 0.06
    tp_target = 1.60
    sea = irregular_sea.synthesize_jonswap(
        hs=hs_target, tp=tp_target, gamma=3.3, beta_deg=180.0,
        h=water_depth, u_inf=0.0, k_comp=32, w_lo_over_wp=0.70, w_hi_over_wp=1.80, seed=177,
    )
    ix = np.arange(nx, dtype=np.float64)[:, None, None]
    iy = np.arange(ny, dtype=np.float64)[None, :, None]
    iz = np.arange(nz, dtype=np.float64)[None, None, :]
    x = np.broadcast_to(ix * dx, dims).copy()
    y = np.broadcast_to((iy - 0.5 * ny + 0.5) * dx, dims).copy()
    z = np.broadcast_to((iz - (n_water_z + 0.5)) * dx, dims).copy()

    bc_x = np.zeros(nx, dtype=np.float64)
    for i in range(nx):
        if i <= 3:
            bc_x[i] = 1.0
        elif i <= 28:
            bc_x[i] = ((29.0 - i) / 26.0) ** 2
        elif i >= nx - 4:
            bc_x[i] = -1.0
        elif i >= nx - 40:
            bc_x[i] = -(((i - (nx - 41.0)) / 37.0) ** 2)
    bc = np.broadcast_to(bc_x[:, None, None], dims).copy()
    # Periodic y (frictionless infinite-width wave flume); rigid bottom + atmosphere top
    bc[:, :, 0] = -1.25
    bc[:, :, nz - 1] = -2.0
    fl = (bc > -1.125).astype(np.float64)

    # Pre-populate the entire test section with the exact t=0 JONSWAP wave field (zero startup transient)
    eta0 = np.zeros((nx, ny), dtype=np.float64)
    u0 = np.zeros(dims, dtype=np.float64)
    w0 = np.zeros(dims, dtype=np.float64)
    p0 = np.zeros(dims, dtype=np.float64)
    sp_out = fl * np.clip(-bc, 0.0, 1.0)
    for amp, kx, ky, om0, eps in sea["comps"]:
        psi = kx * x[:, :, 0] + ky * y[:, :, 0] - eps
        eta0 += amp * np.cos(psi)
    eta3 = eta0[:, :, None]
    a_wave = np.clip(0.5 + (eta3 - z) / dx, 0.0, 1.0)
    a_calm = np.clip(0.5 - z / dx, 0.0, 1.0)
    alpha0 = ((1.0 - sp_out) * a_wave + sp_out * a_calm) * fl
    zw = np.minimum(z - eta3, 0.0)
    sz = np.clip(zw + water_depth, 0.0, water_depth)
    for amp, kx, ky, om0, eps in sea["comps"]:
        k = math.hypot(kx, ky)
        psi3 = kx * x + ky * y - eps
        cp, sp = np.cos(psi3), np.sin(psi3)
        ep = np.exp(k * (sz - water_depth))
        em = np.exp(-k * (sz + water_depth))
        e0 = math.exp(-2.0 * k * water_depth)
        u0 += amp * om0 * ((ep + em) / max(1.0 - e0, 1e-6)) * cp
        w0 += amp * om0 * ((ep - em) / max(1.0 - e0, 1e-6)) * sp
        p0 += a_wave * (amp * cp) * ((ep + em) / (1.0 + e0)) * (1000.0 * G)

    cells = np.zeros(dims + (17,), dtype=np.float32)
    cells[..., 0] = alpha0
    cells[..., 1] = 1e-6 * fl
    cells[..., 2] = bc
    cells[..., 3] = 10.0  # open wave flume (no hull)
    cells[..., 5] = x
    cells[..., 6] = y
    cells[..., 7] = z
    cells[..., 8] = (1.0 - sp_out) * u0 * fl
    cells[..., 10] = (1.0 - sp_out) * w0 * fl
    cells[..., 11] = (1.0 - sp_out) * p0 * fl
    cells[..., 12] = cells[..., 11]
    cells[..., 14:17] = 1.0

    cfg31 = [dt, dx, 0.0, 1.0, 0.78, 0.42, 0.0, 0.0, 0.0, 0.0, 0.0, water_depth, 0.2, 0.1, 0.1, 0.1, 0.0, 0.85 * dx, 0.0, 0.0, 50.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    sea_tail = irregular_sea.sea_tail_floats(sea)
    tail = np.array([float(nx), float(ny), float(nz)] + [float(v) for v in cfg31] + sea_tail, dtype=np.float32)
    om_e = np.zeros(32, dtype=np.float32)
    for k_idx, c_item in enumerate(sea["comps"]):
        om_e[k_idx] = float(c_item[3])  # u_inf = 0 => omega_e = omega0

    fdir = os.path.join(work_dir, "waves60s")
    os.makedirs(fdir, exist_ok=True)
    in_bin = os.path.join(fdir, "flume_in.bin")
    om_bin = os.path.join(fdir, "omega_e.bin")
    with open(in_bin, "wb") as f:
        cells.ravel().tofile(f)
        tail.tofile(f)
    om_e.tofile(om_bin)

    ix1, ix2 = 36, 66  # 1.50 m midship test fetch (x = 1.80 m -> 3.30 m, matching 3.20 m basin)
    out = {}
    for label, stage in [("sst", "sk2_mom_sst_predict"), ("sa", "sk2_mom_sa_predict")]:
        bin_m = _build_wave_flume_metal_bin(lam_bin, work_dir, label, stage, nx, ny, nz)
        csv_out = os.path.join(fdir, f"gauges_{label}.csv")
        res = subprocess.run([bin_m, in_bin, om_bin, str(n_steps), str(ix1), str(ix2), csv_out], capture_output=True, text=True, check=True)
        flt = parse_fault_bits(res.stdout)
        assert flt == 0, f"Runtime fault in 60 s wave flume ({label}): fault=0x{flt:x}"
        data = np.loadtxt(csv_out, delimiter=",", skiprows=1)
        assert np.all(np.isfinite(data)), f"Non-finite gauge data in 60 s wave flume ({label})"
        t_arr = data[:, 1]
        eta1 = data[:, 2]
        eta2 = data[:, 3]
        max_nut_fs = data[:, 4]
        mean_nut_fs = data[:, 5]
        max_nut_all = data[:, 6]
        # Stationary window: t in [12 s, 60 s]
        m = t_arr >= 12.0
        hs1 = 4.0 * float(np.std(eta1[m]))
        hs2 = 4.0 * float(np.std(eta2[m]))
        retention = hs2 / max(hs1, 1e-9)
        m_early = (t_arr >= 12.0) & (t_arr <= 25.0)
        m_late = t_arr >= 45.0
        nut_fs_early = float(np.mean(mean_nut_fs[m_early]))
        nut_fs_late = float(np.mean(mean_nut_fs[m_late]))
        nut_fs_peak = float(np.max(max_nut_fs[m]))
        nut_all_peak = float(np.max(max_nut_all[m]))
        out[label] = {
            "t_end_s": float(t_arr[-1]),
            "Hs_in_m": round(hs1, 5),
            "Hs_mid_m": round(hs2, 5),
            "Hs_retention": round(retention, 4),
            "nut_fs_early": nut_fs_early,
            "nut_fs_late": nut_fs_late,
            "nut_fs_peak": nut_fs_peak,
            "nut_all_peak": nut_all_peak,
            "fault": flt,
            "stdout": res.stdout.strip(),
        }
        print(
            f"  [{label.upper():3s} 60.0s] Hs_in={hs1:.4f} m -> Hs_mid={hs2:.4f} m (retention={retention:.1%}) | "
            f"mean_nuT_fs={nut_fs_early:.2e} -> {nut_fs_late:.2e} m^2/s (peak={nut_fs_peak:.2e}) | {res.stdout.strip()}",
            flush=True,
        )
    return out


# =============================================================================
# Pillar 3: U1_urans_foil NACA 0012 (0..12 deg) & NACA 2412 (-2..5 deg)
# =============================================================================

def run_foils(lam_bin: str, work_dir: str) -> dict:
    print("\n=== [Pillar 3] U1_urans_foil NACA 0012 (incl. 12 deg high-AoA) & NACA 2412 (SST vs SA) ===", flush=True)
    lit = load_json(LIT_PATH)
    ladson = load_json(LADSON_PATH)
    n0 = lit["abbott_von_doenhoff_1959"]["naca0012"]
    cd0_ref = 0.5 * (n0["cd0_smooth_re3e6_lo"] + n0["cd0_smooth_re3e6_hi"])
    slope_lad = float(ladson["mccroskey_1988_best_fit_slope"]["Re6e6_M015_cl_per_deg"])
    pts_0012 = [
        (0.0, 0.000, cd0_ref),
        (4.0, 4.0 * slope_lad, 0.0080),
        (8.0, 8.0 * slope_lad, 0.0110),
        (12.0, 1.290, 0.0165),  # Abbott & von Doenhoff / Ladson Re=3e6 pre-stall high-AoA
    ]
    n24 = lit["abbott_von_doenhoff_1959"]["naca2412"]["polar_re3e6"]
    pts_2412 = [(float(r["alpha_deg"]), float(r["Cl"]), float(r["Cd"])) for r in n24 if r["alpha_deg"] in (-2.0, 0.0, 2.0, 5.0)]
    fdir = os.path.join(work_dir, "foils")
    os.makedirs(fdir, exist_ok=True)
    foil_digest = compute_source_digest(
        lam_bin,
        IF_CORPUS,
        "kw_sst_foils",
        extra_files=[
            os.path.join(ROOT, "stdlib", "turbulence.lam"),
            os.path.join(ROOT, "scripts", "lam_sim.py"),
            os.path.join(ROOT, "scripts", "validate_viscous_hydrofoil.py"),
            os.path.abspath(__file__),
        ],
    )
    try:
        verify_work_digest(fdir, foil_digest, context="kw_sst_foils")
    except RuntimeError:
        import shutil
        shutil.rmtree(fdir, ignore_errors=True)
        os.makedirs(fdir, exist_ok=True)
        write_work_digest(fdir, foil_digest, context="kw_sst_foils")
    r0012 = _run_2d_naca_polar(lam_bin, fdir, "NACA0012", 0.0, 0.0, 0.12, pts_0012, c_cells=48, n_p=64, modes=("sa", "sst"))
    r2412 = _run_2d_naca_polar(lam_bin, fdir, "NACA2412", 0.02, 0.4, 0.12, pts_2412, c_cells=48, n_p=64, modes=("sa", "sst"))
    return {"naca0012": r0012, "naca2412": r2412}


# =============================================================================
# Pillar 4: HB-5 Hummingbird Calm-Water Hull Drag (SST vs SA vs OpenFOAM)
# =============================================================================

def run_hb5(lam_bin: str, work_dir: str) -> dict:
    print("\n=== [Pillar 4] HB-5 Hummingbird Calm-Water Hull Drag (k-omega SST vs SA vs OpenFOAM) ===", flush=True)
    hb = load_json(os.path.join(ROOT, "validation", "literature", "hummingbird_openfoam.json"))
    U = 6.0
    of_fixed = hb["calm_water_openfoam"]["bare_hull_fixed"][0]
    bk = read_two_level_brick_laminate(os.path.join(BRICKS_DIR, "hummingbird"))
    dims = (140, 36, 30)
    nx, ny, nz = dims
    n_cells = nx * ny * nz
    dx = 0.08
    dt = 0.004
    origin = (-2.0, -0.5 * ny * dx, -1.40)
    eps = 0.65 * dx
    pose = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), 0.0)
    cfg = (dt, dx, U, 1.0, 0.78, 0.58)

    hdir = os.path.join(work_dir, "hb5")
    os.makedirs(hdir, exist_ok=True)
    if0_dir = os.path.join(hdir, "if0")
    ddir = os.path.join(hdir, "if6")
    bp, bs, bc_len = len(bk["pool_f32"]), len(bk["slots"]), len(bk["coarse_f32"])
    compile_kernel(lam_bin, IF_CORPUS, "if6_sdf_two_phase_forces", ddir, dims="N=1", build_sim=False, allow_cli_dims=True)
    compile_kernel(lam_bin, IF_CORPUS, "if0_sdf_two_level_geom", if0_dir, dims=f"N={n_cells},P={bp},S={bs},C={bc_len}", build_sim=False)

    base = build_base_tank_sdf(dims, origin, dx, z_ref=0.0, u_inf=U)
    hb_in = np.concatenate([
        base.reshape(-1), bk["pool_f32"], bk["slots"].astype(np.float32), bk["coarse_f32"],
        np.array(pack_two_level_dims_f32(bk), dtype=np.float32),
        np.array(pack_two_level_geom_f32(bk), dtype=np.float32),
        np.array(pack_pose_f32(*pose), dtype=np.float32),
        np.array([nx, ny, nz, *origin, dx, eps], dtype=np.float32),
    ])
    in_b, out_b = os.path.join(if0_dir, "in.bin"), os.path.join(if0_dir, "out.bin")
    hb_in.tofile(in_b)
    subprocess.run([os.path.join(if0_dir, "bench_metal"), in_b, out_b, "1"], capture_output=True, text=True, check=True)
    st0 = apply_solid_vel_init(np.fromfile(out_b, dtype=np.float32).reshape(dims + (15,)), dx)
    d0 = run_diag_metal(ddir, st0, dims, cfg, is_sdf=True)

    q_s = 0.5 * 1025.0 * U * U * float(hb["S_boat_m2"])
    out = {"openfoam_w6_m2_N": float(of_fixed["Fx_total_N"]), "models": {}}
    for label, sched in [("sa", SCHED_SDF_SA), ("sst", SCHED_SDF_SST)]:
        pdir = os.path.join(hdir, f"pipe_{label}")
        compile_pipeline(lam_bin, IF_CORPUS, sched, n_cells, pdir)
        ip, op = os.path.join(pdir, "in.bin"), os.path.join(pdir, "out.bin")
        aux_cur = os.path.join(pdir, "aux_cur.bin")
        aux_nxt = os.path.join(pdir, "aux_nxt.bin")
        pack_sdf_input_binary(ip, st0.reshape(-1).tolist(), dims, cfg)
        r = subprocess.run([os.path.join(pdir, "pipe_metal"), ip, op, "360", "--aux-out", aux_cur], capture_output=True, text=True, check=True)
        assert parse_fault_bits(r.stdout) == 0, f"HB-5 spinup fault ({label}): {r.stdout}"
        met = parse_pipe_metrics(r.stdout)
        cur_in, cur_out = os.path.join(pdir, "cur.bin"), os.path.join(pdir, "cur_out.bin")
        append_tail(op, cur_in, dims, cfg)
        fxs = []
        for _ in range(4):
            r_chunk = subprocess.run(
                [os.path.join(pdir, "pipe_metal"), cur_in, cur_out, "10", "--aux-in", aux_cur, "--aux-out", aux_nxt],
                capture_output=True,
                text=True,
                check=True,
            )
            assert parse_fault_bits(r_chunk.stdout) == 0, f"HB-5 sampling fault ({label}): {r_chunk.stdout}"
            os.replace(aux_nxt, aux_cur)
            st_cur = np.fromfile(cur_out, dtype=np.float32)
            assert np.all(np.isfinite(st_cur)), f"Non-finite state in HB-5 ({label})"
            d = run_diag_metal(ddir, st_cur, dims, cfg, is_sdf=True)
            fxs.append(d["fx"])
            append_tail(cur_out, cur_in, dims, cfg)
        d_last = run_diag_metal(ddir, st_cur, dims, cfg, is_sdf=True)
        fx_boat = 2.0 * (1025.0 / 1000.0) * float(np.mean(fxs))
        dvol_pct = 100.0 * abs(d_last["water_vol"] - d0["water_vol"]) / max(d0["water_vol"], 1e-9)
        rel = (fx_boat - float(of_fixed["Fx_total_N"])) / float(of_fixed["Fx_total_N"])
        out["models"][label] = {
            "Fx_boat_1025_N": round(fx_boat, 2),
            "CT_e3": round(fx_boat / q_s * 1e3, 3),
            "rel_vs_of": round(rel, 4),
            "dvol_pct": round(dvol_pct, 4),
            "mcups": met["mcups"],
            "ms_per_step": met["ms_per_step"],
        }
        print(
            f"  [HB-5 {label.upper():3s}] Fx_boat={fx_boat:6.1f} N (OF {of_fixed['Fx_total_N']:.1f} N, {rel:+.1%}) | "
            f"dVol={dvol_pct:.3f}% | {met['ms_per_step']:.2f} ms/st ({met['mcups']:.1f} MCUPS)",
            flush=True,
        )
    return out


# =============================================================================
# Pillar 5: SIMMAN 2008 DTMB 5415 Static Drift (`beta = 10 deg`, `Fn = 0.280`)
# =============================================================================

def run_dtmb5415_static_drift(lam_bin: str, work_dir: str) -> dict:
    print("\n=== [Pillar 5] SIMMAN 2008 DTMB 5415 Static Drift (beta=10 deg, Fn=0.280, SST vs SA vs INSEAN EFD) ===", flush=True)
    pmm = load_json(os.path.join(ROOT, "validation", "literature", "dtmb5415_roll_decay_pmm.json"))
    ref_meta = pmm["dtmb5415_insean_c2340_pmm_bare_plus_bk"]
    efd = [r for r in ref_meta["static_drift_beta10deg_tables8_4_to_8_6"] if abs(r["Fn"] - 0.280) < 1e-3][0]
    Lpp = float(ref_meta["Lpp_m"])       # 5.720 m
    U = float(efd["Uc_m_s"])             # 2.097 m/s
    A0 = float(ref_meta["A0_Lpp_Tm_m2"]) # 1.41856 m^2
    rho_ref = float(ref_meta["rho_kg_m3"])
    qA0 = 0.5 * rho_ref * U * U * A0

    bk_raw = read_two_level_brick_laminate(os.path.join(BRICKS_DIR, "dtmb5415"))
    # Shift origin to midship (x_mid = 0.5 * Lpp, z = 0 at WL)
    lcg = 0.50 * Lpp
    bk = dict(bk_raw)
    bk["fine_origin"] = (float(bk_raw["fine_origin"][0]) - lcg, float(bk_raw["fine_origin"][1]), float(bk_raw["fine_origin"][2]))
    bk["coarse_origin"] = (float(bk_raw["coarse_origin"][0]) - lcg, float(bk_raw["coarse_origin"][1]), float(bk_raw["coarse_origin"][2]))

    # Full-width tank: 128 x 44 x 28, dx = Lpp / 44 = 0.13 m (L_tank = 16.64 m, W_tank = 5.72 m, h = 2.08 m)
    dims = (128, 44, 28)
    nx, ny, nz = dims
    n_cells = nx * ny * nz
    dx = Lpp / 44.0
    dt = 0.22 * dx / U
    n_water_z = 16
    water_depth = n_water_z * dx
    x_min = -62.0 * dx
    y_min = -0.5 * (ny - 1) * dx
    z_min = -(n_water_z + 0.5) * dx
    eps_sdf = 0.85 * dx
    beta_rad = math.radians(10.0)
    # Yaw hull +10 deg about +z (bow at -x turned toward -y -> +x inflow hits starboard bow at +10 deg drift)
    qw, qz = math.cos(0.5 * beta_rad), math.sin(0.5 * beta_rad)

    ddir = os.path.join(work_dir, "dtmb5415_drift")
    os.makedirs(ddir, exist_ok=True)
    sk0_dir = os.path.join(ddir, "sk0")
    sk6_dir = os.path.join(ddir, "sk6")
    bp, bs, bc_len = len(bk["pool_f32"]), len(bk["slots"]), len(bk["coarse_f32"])
    compile_kernel(lam_bin, SK_CORPUS, "sk0_sdf_two_level_craft", sk0_dir, dims=f"N={n_cells},P={bp},S={bs},C={bc_len}", build_sim=False)
    compile_kernel(lam_bin, SK_CORPUS, "sk6_forces_moments", sk6_dir, dims=f"N={n_cells}", build_sim=False)

    ix = np.arange(nx, dtype=np.float64)[:, None, None]
    iy = np.arange(ny, dtype=np.float64)[None, :, None]
    iz = np.arange(nz, dtype=np.float64)[None, None, :]
    x = np.broadcast_to(x_min + ix * dx, dims).copy()
    y = np.broadcast_to(y_min + iy * dx, dims).copy()
    z = np.broadcast_to(z_min + iz * dx, dims).copy()

    bc_x = np.zeros(nx, dtype=np.float64)
    for i in range(nx):
        if i <= 3:
            bc_x[i] = 1.0
        elif i <= 20:
            bc_x[i] = ((21.0 - i) / 18.0) ** 2
        elif i >= nx - 4:
            bc_x[i] = -1.0
        elif i >= nx - 24:
            bc_x[i] = -(((i - (nx - 25.0)) / 21.0) ** 2)
    bc = np.broadcast_to(bc_x[:, None, None], dims).copy()
    bc[:, 0, :] = -1.25
    bc[:, ny - 1, :] = -1.25
    bc[:, :, 0] = -1.25
    bc[:, :, nz - 1] = -2.0
    fl = (bc > -1.125).astype(np.float64)
    alpha0 = np.clip(0.5 - z / dx, 0.0, 1.0) * fl

    cells = np.zeros(dims + (17,), dtype=np.float32)
    cells[..., 0] = alpha0
    cells[..., 1] = 1e-5 * fl
    cells[..., 2] = bc
    cells[..., 3] = 1.0
    cells[..., 5] = x
    cells[..., 6] = y
    cells[..., 7] = z
    cells[..., 8] = U * fl
    cells[bc < -1.75, 8] = U
    cells[..., 14:17] = 1.0

    cfg31 = [
        dt, dx, U, 1.0, 0.78, 0.42,
        0.0, 0.0, 0.0, 0.0, 0.0, water_depth,
        Lpp, 0.769, 0.248, 0.25, 0.0, eps_sdf,
        0.0, 0.0, 0.0, qw, 0.0, 0.0, qz,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ]
    from validate_interfoam_sdf import pack_foil3d_f32
    foils_flat = [x0 for _ in range(4) for x0 in pack_foil3d_f32(INACTIVE_FOIL)]
    sk0_in = np.concatenate([
        cells.reshape(-1),
        bk["pool_f32"],
        bk["slots"].astype(np.float32),
        bk["coarse_f32"],
        np.array(pack_two_level_dims_f32(bk), dtype=np.float32),
        np.array(pack_two_level_geom_f32(bk), dtype=np.float32),
        np.array(foils_flat, dtype=np.float32),
        np.array([0.0], dtype=np.float32),
        np.array(cfg31, dtype=np.float32),
    ])
    sk0_in_b, sk0_out_b = os.path.join(sk0_dir, "in.bin"), os.path.join(sk0_dir, "out.bin")
    sk0_in.tofile(sk0_in_b)
    subprocess.run([os.path.join(sk0_dir, "bench_metal"), sk0_in_b, sk0_out_b, "1"], capture_output=True, text=True, check=True)
    st0 = np.fromfile(sk0_out_b, dtype=np.float32).reshape(dims + (17,))
    # Zero velocity inside solid core
    solid_m = st0[..., 3] <= -0.45 * dx
    st0[solid_m, 8:11] = 0.0

    tail_sk = np.array([float(nx), float(ny), float(nz)] + [float(v) for v in cfg31] + irregular_sea.sea_tail_floats(None), dtype=np.float32)
    tail_sk6 = np.array([float(nx), float(ny), float(nz)] + [float(v) for v in cfg31], dtype=np.float32)

    def eval_sk6(st_flat: np.ndarray) -> tuple[float, float, float]:
        in6, out6 = os.path.join(sk6_dir, "in.bin"), os.path.join(sk6_dir, "out.bin")
        with open(in6, "wb") as f:
            st_flat.astype(np.float32, copy=False).tofile(f)
            tail_sk6.tofile(f)
        subprocess.run([os.path.join(sk6_dir, "bench_metal"), in6, out6, "1"], capture_output=True, text=True, check=True)
        w8 = struct.unpack("<8f", open(out6, "rb").read(32))
        # w8 = (waterVol, mixKe, fx, fy, fz, mx, my, mz)
        return float(w8[2]), float(w8[3]), float(w8[7])

    # Run 420 steps (~1.0 hull length flow-through, steady lateral lift & yaw moment)
    n_steps = 420
    out = {
        "efd_insean_Fn0280_beta10": {
            "FX_N": float(efd["FX_N"]),
            "FY_N": float(efd["FY_N"]),
            "MZ_Nm": float(efd["MZ_Nm"]),
        },
        "models": {},
    }
    for label, stage in [("sa", "sk2_mom_sa_predict"), ("sst", "sk2_mom_sst_predict")]:
        sched = f"{stage}:1,sk3_prgh_rhs_init:1,sk4_prgh_mg:1,sk5_vof_vel_step:1"
        pdir = os.path.join(ddir, f"pipe_{label}")
        compile_pipeline(lam_bin, SK_CORPUS, sched, n_cells, pdir)
        ip, op = os.path.join(pdir, "in.bin"), os.path.join(pdir, "out.bin")
        aux_cur = os.path.join(pdir, "aux_cur.bin")
        aux_nxt = os.path.join(pdir, "aux_nxt.bin")
        with open(ip, "wb") as f:
            st0.ravel().tofile(f)
            tail_sk.tofile(f)
        r = subprocess.run([os.path.join(pdir, "pipe_metal"), ip, op, str(n_steps), "--aux-out", aux_cur], capture_output=True, text=True, check=True)
        assert parse_fault_bits(r.stdout) == 0, f"DTMB5415 spinup fault ({label}): {r.stdout}"
        met = parse_pipe_metrics(r.stdout)
        # Average over final 40 steps (4 x 10 steps) with continuous aux-buffer checkpointing
        fxs, fys, mzs = [], [], []
        cur_in, cur_out = os.path.join(pdir, "cur.bin"), os.path.join(pdir, "cur_out.bin")
        st_cur = np.fromfile(op, dtype=np.float32)
        for _ in range(4):
            with open(cur_in, "wb") as f:
                st_cur.tofile(f)
                tail_sk.tofile(f)
            r_chunk = subprocess.run(
                [os.path.join(pdir, "pipe_metal"), cur_in, cur_out, "10", "--aux-in", aux_cur, "--aux-out", aux_nxt],
                capture_output=True,
                text=True,
                check=True,
            )
            assert parse_fault_bits(r_chunk.stdout) == 0, f"DTMB5415 sampling fault ({label}): {r_chunk.stdout}"
            os.replace(aux_nxt, aux_cur)
            st_cur = np.fromfile(cur_out, dtype=np.float32)
            assert np.all(np.isfinite(st_cur)), f"Non-finite state in DTMB5415 ({label})"
            fx_i, fy_i, mz_i = eval_sk6(st_cur)
            fxs.append(fx_i)
            fys.append(fy_i)
            mzs.append(mz_i)
        # Signed Chine (-X bow, +Y stbd, +Z up) -> SNAME/INSEAN (+X bow, +Y stbd, +Z down) transform:
        # hull yawed +beta about +Z => X_sname = -(fx_e*cos(b) + fy_e*sin(b)), Y_sname = -fx_e*sin(b) + fy_e*cos(b), N_sname = -mz_e.
        fx_e = float(np.mean(fxs)) * (rho_ref / 1000.0)
        fy_e = float(np.mean(fys)) * (rho_ref / 1000.0)
        mz_e = float(np.mean(mzs)) * (rho_ref / 1000.0)
        cb, sb = math.cos(beta_rad), math.sin(beta_rad)
        fx_sname = -(fx_e * cb + fy_e * sb)
        fy_sname = -fx_e * sb + fy_e * cb
        mz_sname = -mz_e
        out["models"][label] = {
            "FX_body_N": round(fx_sname, 2),
            "FY_body_N": round(fy_sname, 2),
            "MZ_Nm": round(mz_sname, 2),
            "X_prime_A0": round(fx_sname / qA0, 4),
            "Y_prime_A0": round(fy_sname / qA0, 4),
            "N_prime_A0": round(mz_sname / (qA0 * Lpp), 4),
            "mcups": met["mcups"],
            "ms_per_step": met["ms_per_step"],
        }
        print(
            f"  [DTMB5415 {label.upper():3s}] FX={fx_sname:+6.1f} N (EFD {float(efd['FX_N']):+6.1f}) | "
            f"FY={fy_sname:+6.1f} N (EFD {float(efd['FY_N']):+6.1f}) | "
            f"MZ={mz_sname:+6.1f} Nm (EFD {float(efd['MZ_Nm']):+6.1f}) | {met['ms_per_step']:.2f} ms/st ({met['mcups']:.1f} MCUPS)",
            flush=True,
        )
    return out


def evaluate_gates(results: dict) -> list[dict]:
    gates: list[dict] = []

    def add(name: str, ok: bool, detail: str) -> None:
        gates.append({"gate": name, "pass": bool(ok), "detail": detail})

    if "parity" in results:
        p = results["parity"]
        add("parity.if_sst", p["if_sst"]["vel_rel"] < 1e-4 and p["if_sst"]["nut_rel"] < 5e-3 and p["if_sst"]["fault"] == 0, f"vel_rel={p['if_sst']['vel_rel']:.2e}, nut_rel={p['if_sst']['nut_rel']:.2e}")
        add("parity.if_sst_aux_continuity", p["if_sst"]["aux_cont_diff"] <= 1e-6 and p["if_sst"]["aux_cold_nut_diff"] > 1e-7, f"cont={p['if_sst']['aux_cont_diff']:.2e}, cold={p['if_sst']['aux_cold_nut_diff']:.2e}")
        add("parity.sk_sst", p["sk_sst"]["vel_rel"] < 1e-4 and p["sk_sst"]["nut_rel"] < 5e-3 and p["sk_sst"]["alpha_diff"] < 1e-4 and p["sk_sst"]["fault"] == 0, f"vel_rel={p['sk_sst']['vel_rel']:.2e}, nut_rel={p['sk_sst']['nut_rel']:.2e}")
        add("parity.sk_sst_aux_continuity", p["sk_sst"]["aux_cont_diff"] <= 1e-6, f"cont={p['sk_sst']['aux_cont_diff']:.2e}")

    if "waves60s" in results:
        w_sst = results["waves60s"]["sst"]
        w_sa = results["waves60s"]["sa"]
        add("waves60s.sst_hs_retention", w_sst["Hs_retention"] >= 0.95, f"retention={w_sst['Hs_retention']:.4f} >= 0.95")
        add(
            "waves60s.sst_no_fs_nut_blowup",
            w_sst["nut_fs_late"] < 5e-5 and w_sst["nut_fs_peak"] < 5e-4 and w_sst["nut_fs_late"] < 0.1 * w_sa["nut_fs_late"] and w_sst["fault"] == 0,
            f"mean_late={w_sst['nut_fs_late']:.2e} (SA {w_sa['nut_fs_late']:.2e}), peak={w_sst['nut_fs_peak']:.2e}",
        )

    if "foils" in results:
        f0 = results["foils"]["naca0012"]["modes"]
        f24 = results["foils"]["naca2412"]["modes"]
        cl_0012_0 = next(r["CL"] for r in f0["sst"] if abs(r["alpha_deg"] - 0.0) < 1e-6)
        r12_sst = next(r for r in f0["sst"] if abs(r["alpha_deg"] - 12.0) < 1e-6)
        r12_sa = next(r for r in f0["sa"] if abs(r["alpha_deg"] - 12.0) < 1e-6)
        cl_0012_12_sst = r12_sst["CL"]
        ld_0012_12_sst = r12_sst["L_over_D"]
        ld_0012_12_sa = r12_sa["L_over_D"]
        cl_2412_5_sst = next(r["CL"] for r in f24["sst"] if abs(r["alpha_deg"] - 5.0) < 1e-6)
        add("foils.naca0012_0deg_symmetry", abs(cl_0012_0) < 0.01, f"|CL(0)|={abs(cl_0012_0):.4f} < 0.01")
        # Sharp GCIBM removes SA's prior smeared-wall 12 deg stall collapse (0.575 -> 0.832);
        # verify SST maintains high lift without collapse (>= 0.75) and higher L/D than SA via its Bradshaw limiter.
        add(
            "foils.naca0012_12deg_sst_high_aoa",
            cl_0012_12_sst >= 0.75 and ld_0012_12_sst >= ld_0012_12_sa,
            f"SST CL={cl_0012_12_sst:.4f} >= 0.75, SST L/D={ld_0012_12_sst:.1f} >= SA L/D={ld_0012_12_sa:.1f}",
        )
        add("foils.naca2412_5deg_cl", abs(cl_2412_5_sst - 0.76) / 0.76 <= 0.10, f"SST CL={cl_2412_5_sst:.4f} vs EFD 0.76")

    if "hb5" in results:
        hb = results["hb5"]["models"]["sst"]
        add("hb5.sst_drag_and_dvol", abs(hb["rel_vs_of"]) <= 0.25 and hb["dvol_pct"] < 1.0, f"rel={hb['rel_vs_of']:+.1%}, dVol={hb['dvol_pct']:.3f}%")

    if "dtmb5415" in results:
        dt = results["dtmb5415"]["models"]["sst"]
        efd_dt = results["dtmb5415"]["efd_insean_Fn0280_beta10"]
        signs_ok = (dt["FX_body_N"] < 0.0) and (dt["FY_body_N"] < 0.0) and (dt["MZ_Nm"] < 0.0)
        fx_rel = abs(dt["FX_body_N"] - efd_dt["FX_N"]) / abs(efd_dt["FX_N"])
        add("dtmb5415.sst_signed_sname_wrench", signs_ok and fx_rel <= 0.25, f"FX={dt['FX_body_N']:+.1f} (EFD {efd_dt['FX_N']:+.1f}), FY={dt['FY_body_N']:+.1f}, MZ={dt['MZ_Nm']:+.1f}")

    return gates


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="parity,waves60s,foils,hb5,dtmb5415", help="Comma-separated pillars to run")
    ap.add_argument("--json-out", default="", help="Optional JSON report path")
    ap.add_argument("--strict", action="store_true", help="Exit non-zero if any validation gate fails (default: also fails on gate failure)")
    args = ap.parse_args()

    pillars = [s.strip() for s in args.only.split(",") if s.strip()]
    lam_bin = find_lam_bin(ROOT)
    work_dir = user_work_dir("kw_sst_val")
    os.makedirs(work_dir, exist_ok=True)
    print(f"Using lam CLI: {lam_bin}")
    print(f"Work dir:      {work_dir}")

    report: dict = {"pillars": pillars, "results": {}}
    if "parity" in pillars:
        report["results"]["parity"] = run_parity(lam_bin, work_dir)
    if "waves60s" in pillars:
        report["results"]["waves60s"] = run_waves_60s(lam_bin, work_dir)
    if "foils" in pillars:
        report["results"]["foils"] = run_foils(lam_bin, work_dir)
    if "hb5" in pillars:
        report["results"]["hb5"] = run_hb5(lam_bin, work_dir)
    if "dtmb5415" in pillars:
        report["results"]["dtmb5415"] = run_dtmb5415_static_drift(lam_bin, work_dir)

    gates = evaluate_gates(report["results"])
    report["gates"] = gates
    all_pass = all(g["pass"] for g in gates)
    report["all_pass"] = all_pass
    print("\n=== Issue #177 Validation Gates ===", flush=True)
    for g in gates:
        status = "PASS" if g["pass"] else "FAIL"
        print(f"  [{status}] {g['gate']}: {g['detail']}", flush=True)

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"\nWrote JSON report: {args.json_out}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
