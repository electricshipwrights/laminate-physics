#!/usr/bin/env python3
"""
Pass 2 Multi-Solver Empirical Literature Validation Suite:
  1. vlm          — `lam_hullwave` VLM (C99) vs McAlister & Takahashi (1991, NASA TP-3151) 3D NACA 0015 wing
                    (AR=6.6 full-span CL/CDi + 12-station spanwise cl), Molland & Turnock (1993) NACA 0020
                    low-AR spade rudder (AR_E=3.0), and Ladson (1988, NASA TM-4074) NACA 0012 slope.
  2. swath        — `lam_wave_ib` (Metal df64) + `lam_interfoam` (Metal SA/LES) on Chun (1988) Glasgow
                    SWATH 3 (single strut, C1) vs SWATH 1 (tandem strut, C5) twin-hull interference.
  3. drift_roll   — `lam_seakeeping` (Metal GPU 6-DOF):
                    (a) SIMMAN 2008 INSEAN C. 2340 DTMB 5415 static drift (beta = 10 deg, Fn = 0.138, 0.280, 0.410)
                    (b) DTMB 5512/5415 free roll decay (Irvine/Longo/Stern 2004 / Bekhit 2021, phi0 = -10 deg)
                    (c) ONR Tumblehome 5613 full-appendage direct-mesh brick (Tokyo 2015 Case 3.12 head waves)
  4. planing      — `lam_seakeeping` (Metal GPU 2-DOF) on DTMB Series 62 Model 4667-1 (Clement & Blount 1963 +
                    Newcastle tank, Fn_nabla = 1.21..2.73) and USNA N15 double-stepped planing hull (STL brick).

Usage:
  python3 scripts/validate_literature_pass2.py --only vlm,swath,drift_roll,planing --json-out /tmp/lit_pass2.json
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import subprocess
import sys
import time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from gen_lam_interfoam import pack_sdf_input_binary
from lam_cache import compute_source_digest, user_work_dir, verify_work_digest, write_work_digest
from lam_cli import find_lam_bin
from lam_sim import _clang_cmd, compile_kernel, compile_kernel_modules, compile_pipeline, parse_schedule
from run_interfoam_dambreak import parse_pipe_metrics
from sdf_brick_py import read_two_level_brick_laminate
from stretched_grid import make_dual_focus_axis, make_stretched_axis, make_stretched_grid_3d
from validate_hullwave_vlm import VlmKernelLib, make_foil_mesh, solve_steady_vlm
from validate_interfoam_sdf import (
    CORPUS as IF_CORPUS,
    INACTIVE_FOIL,
    SCHED_SDF_LES,
    SCHED_SDF_SA,
    append_tail,
    apply_solid_vel_init,
    build_base_tank_sdf,
    pack_pose_f32,
    pack_two_level_dims_f32,
    pack_two_level_geom_f32,
    run_diag_metal,
)
from validate_literature_viscous import G, SK_SCHEDULE, _shift_brick_origin, ittc57_cf, load_lit
from validate_wave_ib import (
    build_wave_ib_grid,
    load_reference_brick,
    pack_wave_ib_forces_input,
    parse_fault as wave_ib_parse_fault,
    read_f64 as wave_ib_read_f64,
    write_f64 as wave_ib_write_f64,
)

LIT_DIR = os.path.join(ROOT, "validation", "literature")
BRICKS_DIR = os.path.join(ROOT, "validation", "bricks")
RHO_FW = 999.0
NU_FW = 1.139e-6


# =============================================================================
# SHARED 6-DOF METAL SEAKEEPING RUNNER (supports 0-DOF drift, 1-DOF roll, 2-DOF heave+pitch)
# =============================================================================

def _make_sk_pass2_metal_src(nx: int, ny: int, nz: int) -> str:
    from run_seakeeping_waves import CELL_FLOATS, SK6_OUT_FLOATS, TAIL_FLOATS
    n_cells = nx * ny * nz
    state_floats = CELL_FLOATS * n_cells
    in_floats = state_floats + TAIL_FLOATS
    unique_stages, sched_pairs = parse_schedule(SK_SCHEDULE)
    sched_flat = [uidx for uidx, rep in sched_pairs for _ in range(rep)]
    n_stages = len(unique_stages)
    sk6_idx = n_stages
    n_disp = len(sched_flat)

    m_init_decls = "\n".join(f"extern void lam_mod_m_init_{i}(id<MTLDevice>);" for i in range(n_stages + 1))
    m_enc_decls = "\n".join(
        f"extern void lam_mod_m_encode_{i}(id<MTLDevice>, id<MTLCommandQueue>, id<MTLCommandBuffer>*, id<MTLComputeCommandEncoder>*, id<MTLBuffer>, int32_t, id<MTLBuffer>, const float*, id<MTLBuffer>, uint32_t*);"
        for i in range(n_stages)
    )
    m_red_decl = f"extern void lam_mod_m_reduce_{sk6_idx}(id<MTLDevice>, id<MTLCommandQueue>, id<MTLBuffer>, int32_t, id<MTLBuffer>, const float*, float*, uint32_t*);"
    m_stage_fns = ["lam_mod_craft_m_encode_0"] + [f"lam_mod_m_encode_{i}" for i in range(1, n_stages)]
    m_init_calls = "\n        ".join(f"lam_mod_m_init_{i}(dev);" for i in range(n_stages + 1))

    return f"""#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

{m_init_decls}
{m_enc_decls}
extern void lam_mod_craft_m_init_0(id<MTLDevice>);
extern void lam_mod_craft_m_0_load(id<MTLDevice>, const char*);
extern void lam_mod_craft_m_encode_0(id<MTLDevice>, id<MTLCommandQueue>, id<MTLCommandBuffer>*, id<MTLComputeCommandEncoder>*, id<MTLBuffer>, int32_t, id<MTLBuffer>, const float*, id<MTLBuffer>, uint32_t*);
{m_red_decl}

typedef void (*lam_m_enc_fn_t)(id<MTLDevice>, id<MTLCommandQueue>, id<MTLCommandBuffer>*, id<MTLComputeCommandEncoder>*, id<MTLBuffer>, int32_t, id<MTLBuffer>, const float*, id<MTLBuffer>, uint32_t*);
static lam_m_enc_fn_t kMFns[{n_stages}] = {{ {", ".join(m_stage_fns)} }};
static const int kSchedule[{n_disp}] = {{ {", ".join(str(x) for x in sched_flat)} }};

static void euler_zyx_to_quat(double roll, double pitch, double yaw, float* q4) {{
    double cr = cos(0.5 * roll), sr = sin(0.5 * roll);
    double cp = cos(0.5 * pitch), sp = sin(0.5 * pitch);
    double cy = cos(0.5 * yaw), sy = sin(0.5 * yaw);
    q4[0] = (float)(cr * cp * cy + sr * sp * sy);
    q4[1] = (float)(sr * cp * cy - cr * sp * sy);
    q4[2] = (float)(cr * sp * cy + sr * cp * sy);
    q4[3] = (float)(cr * cp * sy - sr * sp * cy);
}}

int main(int argc, char** argv) {{
    @autoreleasepool {{
        if (argc < 16) {{ fprintf(stderr, "args\\n"); return 1; }}
        const char* in_path = argv[1];
        const char* craft_path = argv[2];
        int steps = atoi(argv[3]);
        int dof_mask = atoi(argv[4]);
        double mass_full = atof(argv[5]);
        double I44_full = atof(argv[6]);
        double I55_full = atof(argv[7]);
        double omega_e = atof(argv[8]);
        double fz_tare = atof(argv[9]);
        double init_roll_rad = atof(argv[10]);
        double init_yaw_rad = atof(argv[11]);
        double gamma_r = atof(argv[12]);
        int ramp_steps = atoi(argv[13]);
        int free_step = atoi(argv[14]);
        const char* trace_path = argv[15];
        int fsi_iters = (argc >= 17) ? atoi(argv[16]) : 0;

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return 2;
        {m_init_calls}
        lam_mod_craft_m_init_0(dev);
        lam_mod_craft_m_0_load(dev, craft_path);
        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLBuffer> fault_buf = [dev newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
        *(uint32_t*)[fault_buf contents] = 0u;

        size_t bufBytes = (size_t){in_floats} * sizeof(float);
        id<MTLBuffer> bufA = [dev newBufferWithLength:bufBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufB = [dev newBufferWithLength:bufBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf0 = (fsi_iters > 1 && dof_mask != 0 && free_step >= 0)
            ? [dev newBufferWithLength:bufBytes options:MTLResourceStorageModeShared]
            : nil;
        float* bA = (float*)[bufA contents];
        float* bB = (float*)[bufB contents];
        FILE* fi = fopen(in_path, "rb");
        if (!fi) return 3;
        if (fread(bA, sizeof(float), {in_floats}, fi) != {in_floats}) {{ fclose(fi); return 3; }}
        fclose(fi);
        memcpy(bB + {state_floats}, bA + {state_floats}, {TAIL_FLOATS} * sizeof(float));

        float* tailA = bA + {state_floats};
        float* tailB = bB + {state_floats};
        double dt = (double)tailA[3];
        double w_amp_target = (double)tailA[9];
        double L_hull = (double)tailA[15];
        double B_hull = (double)tailA[16];
        double z_cg = (double)tailA[23];
        double z_cg0 = z_cg;
        double roll = init_roll_rad, pitch = 0.0, yaw = init_yaw_rad;
        double vz = 0.0, wx = 0.0, wy = 0.0;
        double az_eff = 0.0, ax_eff = 0.0, ay_eff = 0.0;
        double z_lim = 0.45 * L_hull;
        if (z_lim < 0.25) z_lim = 0.25;
        // Geometry-based strip-theory virtual added-mass preconditioner for implicit fixed-point
        // FSI sub-iterations: (M + A_virt) * a^(k+1) = F_net(a^k) + A_virt * a^k.
        // Uses semi-circular 2D strip added mass (pi/8)*rho*B^2*L (heave) and (pi/96)*rho*B^2*L^3
        // (pitch) floored at M / I55, covering both slender displacement hulls and wide B/T planing
        // hulls (stable for A_true < M + 2*A_virt). At convergence a^(k+1) == a^k, A_virt cancels
        // identically -> exact Newton's 2nd law with zero causal lag and zero negative damping.
        double av_z_strip = (M_PI / 8.0) * 1000.0 * B_hull * B_hull * L_hull;
        double av_y_strip = (M_PI / 96.0) * 1000.0 * B_hull * B_hull * L_hull * L_hull * L_hull;
        double av_z = fmax(mass_full, av_z_strip);
        double av_x = 0.25 * I44_full;
        double av_y = fmax(I55_full, av_y_strip);

        // Apply initial roll/yaw quaternion before step 0
        euler_zyx_to_quat(roll, pitch, yaw, tailA + 24);
        euler_zyx_to_quat(roll, pitch, yaw, tailB + 24);

        FILE* ft = fopen(trace_path, "w");
        if (!ft) return 4;
        fprintf(ft, "step,t_s,heave_m,roll_deg,pitch_deg,fx_N,fy_N,fz_N,mx_Nm,my_Nm,mz_Nm\\n");
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        uint32_t flt = 0u;
        int clamp_hits = 0;
        long fsi_steps = 0;
        long fsi_total_iters = 0;
        long fsi_unconverged = 0;
        double fsi_max_resid = 0.0;

        for (int step = 0; step < steps; step++) {{
            double t_next = (step + 1) * dt;
            double ramp = (ramp_steps > 0 && step < ramp_steps) ? ((double)(step + 1) / (double)ramp_steps) : 1.0;
            int use_implicit_fsi = (free_step >= 0 && step >= free_step && dof_mask != 0 && fsi_iters > 1);
            int n_fsi = use_implicit_fsi ? fsi_iters : 1;

            double z0 = z_cg, r0 = roll, p0 = pitch;
            double vz0 = vz, wx0 = wx, wy0 = wy;
            double az_k = az_eff, ax_k = ax_eff, ay_k = ay_eff;
            float sk6[{SK6_OUT_FLOATS}] = {{0}};
            int iters_used = 0;
            double last_rmax = 0.0;
            int converged = 0;

            if (use_implicit_fsi) {{
                memcpy([buf0 contents], [bufA contents], bufBytes);
            }}

            for (int it = 0; it < n_fsi; it++) {{
                if (use_implicit_fsi) {{
                    if (it > 0) {{
                        memcpy([bufA contents], [buf0 contents], bufBytes);
                        bA = (float*)[bufA contents];
                        tailA = bA + {state_floats};
                        memcpy(tailB, tailA, {TAIL_FLOATS} * sizeof(float));
                    }}
                    double vz_t = (dof_mask & 4) ? (vz0 + dt * az_k) : 0.0;
                    double z_t = (dof_mask & 4) ? (z0 + 0.5 * dt * (vz0 + vz_t)) : z0;
                    if (z_t - z_cg0 > z_lim) {{ z_t = z_cg0 + z_lim; if (vz_t > 0) vz_t = 0; }}
                    if (z_t - z_cg0 < -z_lim) {{ z_t = z_cg0 - z_lim; if (vz_t < 0) vz_t = 0; }}
                    double wx_t = (dof_mask & 8) ? (wx0 + dt * ax_k) : 0.0;
                    double r_t = (dof_mask & 8) ? (r0 + 0.5 * dt * (wx0 + wx_t)) : r0;
                    if (r_t > 0.70) {{ r_t = 0.70; if (wx_t > 0) wx_t = 0; }}
                    if (r_t < -0.70) {{ r_t = -0.70; if (wx_t < 0) wx_t = 0; }}
                    double wy_t = (dof_mask & 16) ? (wy0 + dt * ay_k) : 0.0;
                    double p_t = (dof_mask & 16) ? (p0 + 0.5 * dt * (wy0 + wy_t)) : p0;
                    if (p_t > 0.65) {{ p_t = 0.65; if (wy_t > 0) wy_t = 0; }}
                    if (p_t < -0.65) {{ p_t = -0.65; if (wy_t < 0) wy_t = 0; }}
                    tailA[23] = (float)z_t;
                    euler_zyx_to_quat(r_t, p_t, yaw, tailA + 24);
                    tailA[30] = (float)vz_t;
                    tailA[31] = (float)wx_t;
                    tailA[32] = (float)wy_t;
                    memcpy(tailB, tailA, 34 * sizeof(float));
                }}

                id<MTLCommandBuffer> cmd = nil;
                id<MTLComputeCommandEncoder> enc = nil;
                id<MTLBuffer> src = bufA;
                id<MTLBuffer> dst = bufB;
                for (int d = 0; d < {n_disp}; d++) {{
                    kMFns[kSchedule[d]](dev, q, &cmd, &enc, fault_buf, {n_cells}, src, tailA, dst, &flt);
                    id<MTLBuffer> tmp = src; src = dst; dst = tmp;
                }}
                if (enc != nil) {{ [enc endEncoding]; enc = nil; }}
                if (cmd != nil) {{
                    [cmd commit];
                    [cmd waitUntilCompleted];
                }}
                flt |= *(const uint32_t*)[fault_buf contents];
                if (src != bufA) {{
                    id<MTLBuffer> tmp = bufA; bufA = bufB; bufB = tmp;
                    bA = (float*)[bufA contents]; bB = (float*)[bufB contents];
                    tailA = bA + {state_floats}; tailB = bB + {state_floats};
                }}

                memset(sk6, 0, sizeof(sk6));
                lam_mod_m_reduce_{sk6_idx}(dev, q, fault_buf, {n_cells}, bufA, tailA, sk6, &flt);
                if (flt != 0u) {{ fprintf(stderr, "FAULT step=%d flt=0x%x\\n", step + 1, flt); fclose(ft); return 10; }}

                if (use_implicit_fsi) {{
                    double az_n = (dof_mask & 4) ? (((double)sk6[4] - fz_tare + av_z * az_k) / (mass_full + av_z)) : 0.0;
                    double ax_n = (dof_mask & 8) ? (((double)sk6[5] + av_x * ax_k) / (I44_full + av_x)) : 0.0;
                    double ay_n = (dof_mask & 16) ? (((double)sk6[6] + av_y * ay_k) / (I55_full + av_y)) : 0.0;
                    double dz_r = fabs(az_n - az_k) / (fabs(az_n) + 0.1);
                    double dx_r = fabs(ax_n - ax_k) / (fabs(ax_n) + 0.1);
                    double dy_r = fabs(ay_n - ay_k) / (fabs(ay_n) + 0.1);
                    double rmax = fmax(dz_r, fmax(dx_r, dy_r));
                    iters_used = it + 1;
                    last_rmax = rmax;
                    az_k = az_n; ax_k = ax_n; ay_k = ay_n;
                    if (it >= 1 && rmax < 0.02) {{ converged = 1; break; }}
                }}
            }}
            if (use_implicit_fsi) {{
                fsi_steps++;
                fsi_total_iters += iters_used;
                if (last_rmax > fsi_max_resid) fsi_max_resid = last_rmax;
                if (!converged) fsi_unconverged++;
            }}

            if (free_step >= 0 && step >= free_step) {{
                if (use_implicit_fsi) {{
                    az_eff = az_k; ax_eff = ax_k; ay_eff = ay_k;
                    if (dof_mask & 4) {{
                        double vz_new = vz0 + dt * az_eff;
                        z_cg = z0 + 0.5 * dt * (vz0 + vz_new);
                        vz = vz_new;
                        if (z_cg - z_cg0 > z_lim) {{ z_cg = z_cg0 + z_lim; if (vz > 0) vz = 0; clamp_hits++; }}
                        if (z_cg - z_cg0 < -z_lim) {{ z_cg = z_cg0 - z_lim; if (vz < 0) vz = 0; clamp_hits++; }}
                    }}
                    if (dof_mask & 8) {{
                        double wx_new = wx0 + dt * ax_eff;
                        roll = r0 + 0.5 * dt * (wx0 + wx_new);
                        wx = wx_new;
                        if (roll > 0.70) {{ roll = 0.70; if (wx > 0) wx = 0; clamp_hits++; }}
                        if (roll < -0.70) {{ roll = -0.70; if (wx < 0) wx = 0; clamp_hits++; }}
                    }}
                    if (dof_mask & 16) {{
                        double wy_new = wy0 + dt * ay_eff;
                        pitch = p0 + 0.5 * dt * (wy0 + wy_new);
                        wy = wy_new;
                        if (pitch > 0.65) {{ pitch = 0.65; if (wy > 0) wy = 0; clamp_hits++; }}
                        if (pitch < -0.65) {{ pitch = -0.65; if (wy < 0) wy = 0; clamp_hits++; }}
                    }}
                }} else {{
                    if (dof_mask & 4) {{
                        double az_raw = ((double)sk6[4] - fz_tare) / mass_full;
                        az_eff = gamma_r * az_raw + (1.0 - gamma_r) * az_eff;
                        double vz_new = vz + dt * az_eff;
                        z_cg += 0.5 * dt * (vz + vz_new);
                        vz = vz_new;
                        if (z_cg - z_cg0 > z_lim) {{ z_cg = z_cg0 + z_lim; if (vz > 0) vz = 0; clamp_hits++; }}
                        if (z_cg - z_cg0 < -z_lim) {{ z_cg = z_cg0 - z_lim; if (vz < 0) vz = 0; clamp_hits++; }}
                    }}
                    if (dof_mask & 8) {{
                        double ax_raw = (double)sk6[5] / I44_full;
                        ax_eff = gamma_r * ax_raw + (1.0 - gamma_r) * ax_eff;
                        double wx_new = wx + dt * ax_eff;
                        roll += 0.5 * dt * (wx + wx_new);
                        wx = wx_new;
                        if (roll > 0.70) {{ roll = 0.70; if (wx > 0) wx = 0; clamp_hits++; }}
                        if (roll < -0.70) {{ roll = -0.70; if (wx < 0) wx = 0; clamp_hits++; }}
                    }}
                    if (dof_mask & 16) {{
                        double al_raw = (double)sk6[6] / I55_full;
                        ay_eff = gamma_r * al_raw + (1.0 - gamma_r) * ay_eff;
                        double wy_new = wy + dt * ay_eff;
                        pitch += 0.5 * dt * (wy + wy_new);
                        wy = wy_new;
                        if (pitch > 0.65) {{ pitch = 0.65; if (wy > 0) wy = 0; clamp_hits++; }}
                        if (pitch < -0.65) {{ pitch = -0.65; if (wy < 0) wy = 0; clamp_hits++; }}
                    }}
                }}
            }}

            float vals[34];
            memcpy(vals, tailA, 34 * sizeof(float));
            vals[9]  = (float)(w_amp_target * ramp);
            vals[13] = (float)(omega_e * t_next);
            vals[23] = (float)z_cg;
            euler_zyx_to_quat(roll, pitch, yaw, vals + 24);
            vals[30] = (float)vz;
            vals[31] = (float)wx;
            vals[32] = (float)wy;
            memcpy(tailA, vals, 34 * sizeof(float));
            memcpy(tailB, vals, 34 * sizeof(float));

            fprintf(ft, "%d,%.5f,%.6f,%.5f,%.5f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\\n",
                step + 1, t_next, z_cg - z_cg0, roll * 57.29577951308232, pitch * 57.29577951308232,
                sk6[2], sk6[3], sk6[4], sk6[5], sk6[6], sk6[7]);
        }}
        clock_gettime(CLOCK_MONOTONIC, &t1);
        fclose(ft);
        double wall_ms = (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) * 1e-6;
        double fsi_avg = (fsi_steps > 0) ? ((double)fsi_total_iters / (double)fsi_steps) : 1.0;
        printf("steps=%d wall_ms=%.1f ms_per_step=%.2f MCUPS=%.1f clamp_hits=%d fsi_avg_iters=%.2f fsi_max_resid=%.4f fsi_unconverged=%ld fault=0x%x\\n",
            steps, wall_ms, wall_ms / steps, ((double){n_cells} * steps) / (wall_ms * 1e3), clamp_hits,
            fsi_avg, fsi_max_resid, fsi_unconverged, flt);
        return 0;
    }}
}}
"""


def compile_sk_runner(lam_bin: str, work_dir: str, nx: int, ny: int, nz: int) -> tuple[str, str]:
    import shutil
    from run_seakeeping_waves import CORPUS as SK_CORPUS, compile_craft_sk0_module
    n_cells = nx * ny * nz
    bdir = os.path.join(work_dir, f"sk_{nx}x{ny}x{nz}")
    sk0_dir = os.path.join(bdir, "sk0")
    st_dir = os.path.join(bdir, "stages")
    host_m = os.path.join(bdir, "pass2_sk_metal.m")
    host_bin = os.path.join(bdir, "pass2_sk_metal")
    os.makedirs(bdir, exist_ok=True)
    k_digest = compute_source_digest(
        lam_bin, SK_CORPUS, f"pass2_sk_k:{nx}x{ny}x{nz}:{SK_SCHEDULE}",
        extra_files=[os.path.join(ROOT, "scripts", "run_seakeeping_waves.py")],
    )
    unique_stages, _ = parse_schedule(SK_SCHEDULE)
    need_kernels = True
    if os.path.isdir(sk0_dir) and os.path.isdir(st_dir) and not os.path.islink(sk0_dir) and not os.path.islink(st_dir):
        try:
            verify_work_digest(bdir, k_digest, context="pass2_sk_k")
            need_kernels = False
        except Exception:
            need_kernels = True
    if need_kernels:
        for d in (sk0_dir, st_dir):
            if os.path.islink(d):
                os.unlink(d)
            elif os.path.exists(d):
                shutil.rmtree(d)
        sk0_objs = compile_craft_sk0_module(lam_bin, n_cells, sk0_dir)["m_objs"]
        st_objs = compile_kernel_modules(lam_bin, SK_CORPUS, unique_stages + ["sk6_forces_moments"], n_cells, st_dir)["m_objs"]
        write_work_digest(bdir, k_digest, context="pass2_sk_k")
    else:
        sk0_objs = sorted(o for o in glob.glob(os.path.join(sk0_dir, "**", "*.o"), recursive=True) if not o.endswith("_c.o"))
        st_objs = sorted(o for o in glob.glob(os.path.join(st_dir, "**", "*.o"), recursive=True) if not o.endswith("_c.o"))

    host_src = _make_sk_pass2_metal_src(nx, ny, nz)
    prev_src = None
    if os.path.isfile(host_m):
        with open(host_m, encoding="utf-8") as fh:
            prev_src = fh.read()
    if need_kernels or not os.path.isfile(host_bin) or prev_src != host_src:
        with open(host_m, "w", encoding="utf-8") as f:
            f.write(host_src)
        subprocess.run(
            [*_clang_cmd(), "-O3", "-ffp-contract=off", "-fobjc-arc", host_m, *sk0_objs, *st_objs,
             "-framework", "Foundation", "-framework", "Metal", "-framework", "QuartzCore", "-lm", "-o", host_bin],
            check=True,
        )
    return bdir, host_bin


def run_sk_case(
    bdir: str,
    host_bin: str,
    nx: int,
    ny: int,
    nz: int,
    tag: str,
    brick_name: str,
    L: float,
    B: float,
    T: float,
    F: float,
    lcg: float,
    vcg: float,
    mass_full: float,
    kxx: float,
    kyy: float,
    U: float,
    *,
    dof_mask: int = 20,
    lam_over_L: float | None = None,
    amp_m: float = 0.0,
    init_roll_deg: float = 0.0,
    init_yaw_deg: float = 0.0,
    dx_override: float | None = None,
    n_steps_override: int | None = None,
    n_enc_periods: float = 5.0,
    gamma_r: float = 1.0,
    fsi_iters: int = 6,
    free_step: int = 20,
) -> dict:
    import irregular_sea
    from run_seakeeping_waves import CELL_FLOATS, write_craft_bin

    bk_raw = read_two_level_brick_laminate(os.path.join(BRICKS_DIR, brick_name))
    bk_sh = _shift_brick_origin(bk_raw, lcg, vcg)
    craft_path = os.path.join(bdir, f"craft_{brick_name}_{lcg:.3f}_{vcg:.3f}.bin")
    if not os.path.isfile(craft_path):
        write_craft_bin(craft_path, bk_sh, [INACTIVE_FOIL, INACTIVE_FOIL, INACTIVE_FOIL, INACTIVE_FOIL], demi_off=0.0)

    dx = dx_override if dx_override is not None else (L / 50.0)
    water_depth = (nz - 12.0) * dx
    x_min = -max(56.0, (lcg / dx) + 38.0) * dx
    y_min = -(0.5 * ny - 0.5) * dx
    z_min = -water_depth - 0.5 * dx
    eps_sdf = 0.85 * dx
    cfl_fac = 0.14 if (U / math.sqrt(G * L)) > 0.6 else 0.24
    dt = min(cfl_fac * dx / max(U, 0.5), 0.012 * math.sqrt(L))

    if lam_over_L is None:
        w_kx, w_om0, w_ome, T_e = 0.0, 0.0, 0.0, 1.5 * L / max(U, 0.5)
        n_steps = n_steps_override if n_steps_override is not None else int(round(3.2 * L / max(U, 0.5) / dt))
    else:
        lam = lam_over_L * L
        w_kx = 2.0 * math.pi / lam
        w_om0 = math.sqrt(G * w_kx * math.tanh(w_kx * water_depth))
        w_ome = w_om0 + w_kx * U
        T_e = 2.0 * math.pi / w_ome
        n_steps = n_steps_override if n_steps_override is not None else int(round(n_enc_periods * T_e / dt))
    n_steps = max(300, min(n_steps, 6000))

    def write_tank(path: str, w_a: float, u_val: float):
        ix = np.arange(nx, dtype=np.float64)[:, None, None]
        iy = np.arange(ny, dtype=np.float64)[None, :, None]
        iz = np.arange(nz, dtype=np.float64)[None, None, :]
        x = np.broadcast_to(x_min + ix * dx, (nx, ny, nz)).copy()
        y = np.broadcast_to(y_min + iy * dx, (nx, ny, nz)).copy()
        z = np.broadcast_to(z_min + iz * dx, (nx, ny, nz)).copy()
        bc_x = np.zeros(nx, dtype=np.float64)
        for i in range(nx):
            if i <= 3: bc_x[i] = 1.0
            elif i <= 32: bc_x[i] = ((33.0 - i) / 29.0) ** 2
            elif i >= nx - 4: bc_x[i] = -1.0
            elif i >= nx - 36: bc_x[i] = -(((i - (nx - 37.0)) / 33.0) ** 2)
        bc = np.broadcast_to(bc_x[:, None, None], (nx, ny, nz)).copy()
        bc[:, 0, :] = -1.25; bc[:, ny - 1, :] = -1.25; bc[:, :, 0] = -1.25; bc[:, :, nz - 1] = -2.00
        fl = (bc > -1.125).astype(np.float64)
        sp_out = fl * np.clip(-bc, 0.0, 1.0)
        k_safe = max(abs(w_kx), 1e-4)
        psi = w_kx * x
        cp, sp = np.cos(psi), np.sin(psi)
        eta = w_a * cp + 0.5 * k_safe * (w_a * w_a) * (2.0 * cp * cp - 1.0)
        a_wave = np.clip(0.5 + (eta - z) / dx, 0.0, 1.0)
        a_calm = np.clip(0.5 - z / dx, 0.0, 1.0)
        alpha = ((1.0 - sp_out) * a_wave + sp_out * a_calm) * fl
        zw = np.minimum(z - eta, 0.0)
        sz = np.clip(zw + water_depth, 0.0, water_depth)
        kh_safe = max(k_safe * water_depth, 0.05)
        ep = np.exp(k_safe * (sz - water_depth))
        em = np.exp(-k_safe * (sz + water_depth))
        e0 = math.exp(-2.0 * kh_safe)
        du_w = w_a * w_om0 * ((ep + em) / max(1.0 - e0, 1e-6)) * cp
        w_w = w_a * w_om0 * ((ep - em) / max(1.0 - e0, 1e-6)) * sp
        p_w = a_wave * eta * ((ep + em) / (1.0 + e0)) * (1000.0 * G)

        cells = np.zeros((nx, ny, nz, CELL_FLOATS), dtype=np.float32)
        cells[..., 0] = alpha; cells[..., 1] = 1e-5 * fl; cells[..., 2] = bc
        cells[..., 3] = 1.0; cells[..., 5] = x; cells[..., 6] = y; cells[..., 7] = z
        cells[..., 8] = (u_val + (1.0 - sp_out) * du_w) * fl
        cells[..., 10] = ((1.0 - sp_out) * w_w) * fl
        cells[..., 11] = ((1.0 - sp_out) * p_w) * fl
        cells[..., 12] = cells[..., 11]
        cells[..., 14] = 1.0; cells[..., 15] = 1.0; cells[..., 16] = 1.0
        cells[bc < -1.75, 8] = u_val
        cfg31 = [dt, dx, u_val, 1.0, 0.78, 0.42, w_a, w_kx, 0.0, w_om0, 0.0, water_depth, L, B, T, F, 0.0, eps_sdf, 0.0, 0.0, vcg, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        tail = np.array([float(nx), float(ny), float(nz)] + [float(v0) for v0 in cfg31] + irregular_sea.sea_tail_floats(None), dtype=np.float32)
        with open(path, "wb") as fh:
            cells.ravel().tofile(fh); tail.tofile(fh)

    I44 = mass_full * kxx * kxx
    I55 = mass_full * kyy * kyy
    # 2-step upright rest calibration for exact tare buoyancy Fz_tare
    in_cal = os.path.join(bdir, f"cal_{tag}.bin")
    tr_cal = os.path.join(bdir, f"cal_{tag}.csv")
    write_tank(in_cal, 0.0, 0.0)
    subprocess.run(
        [host_bin, in_cal, craft_path, "2", "0", str(mass_full), str(I44), str(I55), "0", "0", "0", "0", "1.0", "0", "-1", tr_cal, "0"],
        capture_output=True, text=True, check=True,
    )
    with open(tr_cal, encoding="utf-8") as fc:
        fz_tare = float(list(csv.DictReader(fc))[-1]["fz_N"])

    in_run = os.path.join(bdir, f"in_{tag}.bin")
    tr_run = os.path.join(bdir, f"tr_{tag}.csv")
    write_tank(in_run, amp_m, U)
    r_sim = subprocess.run(
        [host_bin, in_run, craft_path, str(n_steps), str(dof_mask), str(mass_full), str(I44), str(I55),
         str(w_ome), str(fz_tare), str(math.radians(init_roll_deg)), str(math.radians(init_yaw_deg)),
         str(gamma_r), "0", str(free_step if dof_mask != 0 else -1), tr_run, str(fsi_iters if dof_mask != 0 else 0)],
        capture_output=True, text=True, check=True,
    )
    with open(tr_run, encoding="utf-8") as fr_csv:
        rows_csv = list(csv.DictReader(fr_csv))
    ts = np.array([float(r["t_s"]) for r in rows_csv])
    hv = np.array([float(r["heave_m"]) for r in rows_csv])
    rl = np.array([float(r["roll_deg"]) for r in rows_csv])
    pt = np.array([float(r["pitch_deg"]) for r in rows_csv])
    fx = np.array([float(r["fx_N"]) for r in rows_csv])
    fy = np.array([float(r["fy_N"]) for r in rows_csv])
    mz = np.array([float(r["mz_Nm"]) for r in rows_csv])

    out = {
        "tag": tag, "dt": dt, "n_steps": n_steps, "t_end_s": float(ts[-1]),
        "fz_tare_N": fz_tare, "stdout": r_sim.stdout.strip(), "trace_csv": tr_run,
    }
    if lam_over_L is None:
        m = ts >= 0.70 * ts[-1]
        out.update({
            "mean_fx_N": float(np.mean(fx[m])),
            "mean_fy_N": float(np.mean(fy[m])),
            "mean_mz_Nm": float(np.mean(mz[m])),
            "mean_heave_mm": float(np.mean(hv[m]) * 1e3),
            "mean_roll_deg": float(np.mean(rl[m])),
            "mean_pitch_deg": float(np.mean(pt[m])),
        })
        return out

    m = ts >= (ts[-1] - 2.0 * T_e)
    M_mat = np.column_stack([np.ones(np.sum(m)), np.cos(w_ome * ts[m]), np.sin(w_ome * ts[m])])
    ch, *_ = np.linalg.lstsq(M_mat, hv[m], rcond=None)
    cp_fit, *_ = np.linalg.lstsq(M_mat, np.radians(pt[m]), rcond=None)
    out.update({
        "lam_over_L": lam_over_L,
        "rao_heave": math.hypot(ch[1], ch[2]) / max(amp_m, 1e-9),
        "rao_pitch": math.hypot(cp_fit[1], cp_fit[2]) / max(w_kx * amp_m, 1e-9),
        "mean_fx_N": float(np.mean(fx[m])),
        "mean_heave_mm": float(ch[0] * 1e3),
        "mean_pitch_deg": float(math.degrees(cp_fit[0])),
    })
    return out


# =============================================================================
# SUITE 1: 3D HYDROFOILS, WINGS & RUDDERS (`lam_hullwave` VLM C99)
# =============================================================================

def run_vlm_suite(lam_bin: str, work_dir: str) -> dict:
    print("\n" + "=" * 78)
    print("PASS 2 SUITE 1: 3D WINGS & MARINE RUDDERS (`lam_hullwave` VLM C99)")
    print("=" * 78)
    vdir = os.path.join(work_dir, "vlm_pass2")
    os.makedirs(vdir, exist_ok=True)
    lib = VlmKernelLib(lam_bin, vdir)
    out = {}

    # 1a. McAlister & Takahashi (1991, NASA TP-3151) NACA 0015 3D Wing (AR = 6.6)
    mc = load_lit("mcalister_1991_naca0015_wing.json")
    c = mc["geometry"]["chord_large_m"]
    ar = mc["geometry"]["aspect_ratio_full_span"]
    b = c * ar
    u_inf = 10.0
    nc, ns = 8, 24
    mc_rows = []
    print(f"  [NASA TP-3151 NACA 0015 3D Wing] AR={ar}, c={c} m, b={b:.3f} m ({nc}x{ns} cosine panels):")
    for pt in mc["integrated_3d_wing_pressure_loads_fig25_plot_read"]["points"]:
        alp = float(pt["alpha_deg"])
        wp, te, s_ref = make_foil_mesh(c, b, nc, ns, alpha_rad=math.radians(alp), cosine_span=True, cosine_chord=True)
        _, _, f_circ = solve_steady_vlm(lib, wp, te, u_inf)
        qS = 0.5 * 1000.0 * u_inf * u_inf * s_ref
        cl = float(f_circ[2] / qS)
        cdi = float(f_circ[0] / qS)
        cl_err = (cl - pt["CL"]) / pt["CL"]
        mc_rows.append({"alpha_deg": alp, "CL_vlm": cl, "CL_efd": pt["CL"], "CL_rel_err": cl_err, "CDi_vlm": cdi, "CDp_efd": pt["CD_pressure"]})
        print(f"    alpha={alp:4.1f} deg: CL={cl:.4f} vs EFD {pt['CL']:.2f} ({cl_err:+.1%}) | CDi={cdi:.4f} vs EFD CDp={pt['CD_pressure']:.3f}")

    # Exact printed spanwise cl(y/s) at alpha = 4, 8, 12 deg (NASA TP-3151 Fig. 21)
    fig21 = mc["spanwise_section_loads_exact_printed"]["square_tip_Re1p5e6_fig21"]
    span_res = {}
    for alp, key in [(4.0, "alpha4"), (8.0, "alpha8"), (12.0, "alpha12")]:
        wp, te, _ = make_foil_mesh(c, b, nc, ns, alpha_rad=math.radians(alp), cosine_span=True, cosine_chord=True)
        gamma, _, _ = solve_steady_vlm(lib, wp, te, u_inf)
        y_te = np.array([wp[idx]["xc"]["y"] for idx in te])
        g_te = np.array([gamma[idx] for idx in te])
        stbd = y_te >= 0
        ys_vlm = y_te[stbd] / (0.5 * b)
        # TE bound circulation has negative sign for +z lift in `hullwave_vlm` CCW panel orientation
        cl_vlm_s = -2.0 * g_te[stbd] / (u_inf * c)
        ord_i = np.argsort(ys_vlm)
        ys_vlm, cl_vlm_s = ys_vlm[ord_i], cl_vlm_s[ord_i]
        yq = np.array([r["y_over_s"] for r in fig21])
        cl_efd_s = np.array([r[key]["cl"] for r in fig21])
        cl_pred_q = np.interp(yq, ys_vlm, cl_vlm_s)
        inboard = yq < 0.96
        r_all = float(np.corrcoef(cl_pred_q, cl_efd_s)[0, 1])
        r_inb = float(np.corrcoef(cl_pred_q[inboard], cl_efd_s[inboard])[0, 1])
        rmse_inb = float(np.sqrt(np.mean((cl_pred_q[inboard] - cl_efd_s[inboard]) ** 2)))
        span_res[key] = {"r_all12": r_all, "r_inboard10": r_inb, "rmse_inboard10": rmse_inb,
                         "root_pred": float(cl_pred_q[-1]), "root_efd": float(cl_efd_s[-1])}
        print(f"    Spanwise cl ({key}): r(inboard 10)={r_inb:.4f}, RMSE={rmse_inb:.4f}, root cl={cl_pred_q[-1]:.3f} vs EFD {cl_efd_s[-1]:.2f} (r_all12={r_all:.4f})")
    out["mcalister_naca0015_ar6p6"] = {"polar": mc_rows, "spanwise": span_res}

    # 1b. Molland & Turnock (1993) Low-AR NACA 0020 Spade Rudder (AR_E = 3.0)
    mt = load_lit("molland_turnock_naca0020_rudder.json")
    c_r = mt["geometry"]["chord_m"]
    ar_e = mt["geometry"]["effective_aspect_ratio"]
    b_r = c_r * ar_e
    mt_rows = []
    print(f"  [Molland & Turnock NACA 0020 Spade Rudder] AR_E={ar_e}, c={c_r} m, b_eff={b_r:.3f} m:")
    cd0 = mt["free_stream_polar"][0]["CD"]
    for pt in mt["free_stream_polar"]:
        d_deg = float(pt["delta_deg"])
        if d_deg <= 0 or d_deg > 20:
            continue
        wp, te, s_ref = make_foil_mesh(c_r, b_r, 8, 20, alpha_rad=math.radians(d_deg), cosine_span=True, cosine_chord=True)
        _, _, f_circ = solve_steady_vlm(lib, wp, te, u_inf)
        qS = 0.5 * 1000.0 * u_inf * u_inf * s_ref
        cl = float(f_circ[2] / qS)
        cdi = float(f_circ[0] / qS)
        cl_err = (cl - pt["CL"]) / pt["CL"]
        cd_est = cd0 + cdi
        cd_err = (cd_est - pt["CD"]) / pt["CD"]
        mt_rows.append({"delta_deg": d_deg, "CL_vlm": cl, "CL_efd": pt["CL"], "CL_rel_err": cl_err, "CDi_vlm": cdi, "CD_est": cd_est, "CD_efd": pt["CD"], "CD_rel_err": cd_err})
        print(f"    delta={d_deg:4.1f} deg: CL={cl:.4f} vs EFD {pt['CL']:.3f} ({cl_err:+.1%}) | CD0+CDi={cd_est:.4f} vs EFD {pt['CD']:.3f} ({cd_err:+.1%})")
    slope_vlm = (mt_rows[2]["CL_vlm"] - mt_rows[0]["CL_vlm"]) / 10.0
    print(f"    Linear slope 5-15 deg: VLM={slope_vlm:.4f}/deg vs Molland={mt['whicker_fehlner_1958_dtmb933_correlation']['measured_molland_linear_slope_0_15deg_per_deg']:.4f} & Whicker-Fehlner={mt['whicker_fehlner_1958_dtmb933_correlation']['predicted_slope_AR3_unswept_per_deg']:.4f}")
    out["molland_naca0020_ar3"] = {"polar": mt_rows, "slope_vlm_per_deg": slope_vlm}

    # 1c. Ladson (1988, NASA TM-4074) 2D NACA 0012 linear slope check (AR=40 high-AR VLM limit)
    lad = load_lit("naca0012_ladson_tmr.json")
    wp, te, s_ref = make_foil_mesh(1.0, 40.0, 8, 32, alpha_rad=math.radians(6.0), cosine_span=True, cosine_chord=True)
    _, _, f_circ = solve_steady_vlm(lib, wp, te, u_inf)
    cl6 = float(f_circ[2] / (0.5 * 1000.0 * u_inf * u_inf * s_ref))
    slope_2d_vlm = cl6 / 6.0
    slope_ladson = lad["mccroskey_1988_best_fit_slope"]["Re6e6_M015_cl_per_deg"]
    err_slope = (slope_2d_vlm - slope_ladson) / slope_ladson
    print(f"  [NASA TMR Ladson NACA 0012 Re=6e6] High-AR VLM slope={slope_2d_vlm:.4f}/deg vs McCroskey/Ladson={slope_ladson:.4f}/deg ({err_slope:+.1%})")
    out["ladson_naca0012_slope"] = {"vlm_ar40_per_deg": slope_2d_vlm, "ladson_per_deg": slope_ladson, "rel_err": err_slope}
    return out


# =============================================================================
# SUITE 2: GLASGOW SWATH 3 (SINGLE STRUT) VS SWATH 1 (TANDEM STRUT)
# =============================================================================

def run_swath_suite(lam_bin: str, work_dir: str, include_archived: bool = False) -> dict:
    print("\n" + "=" * 78)
    print("PASS 2 SUITE 2: GLASGOW SWATH 3 & SWATH 1 (Chun 1988) — `lam_interfoam`" + (" & archived `lam_wave_ib`" if include_archived else ""))
    print("=" * 78)
    sw = load_lit("glasgow_swath_chun1988.json")
    out = {"wave_ib": {}, "interfoam": {}}

    # 2a. Archived `lam_wave_ib` (Metal df64) twin-hull wave resistance across Fn = 0.26..0.52 (opt-in)
    if include_archived:
        kdir_wib = os.path.join(work_dir, "lam_wave_ib__wave_ib_forces_f64")
        compile_kernel(
            lam_bin,
            os.path.join(ROOT, "archive", "lam_wave_ib", "wave_ib.lay"),
            "wave_ib_forces_f64",
            kdir_wib,
            dims="",
            io_dtype="f64",
            allow_cli_dims=True,
            build_metal=True,
        )
        wib_bin = os.path.join(kdir_wib, "bench_metal")
        fn_targets = [0.260, 0.312, 0.365, 0.443, 0.519]

        for bname, cond_key, mkey in [("glasgow_swath3", "SWATH3_C1", "SWATH3"), ("glasgow_swath1", "SWATH1_C5", "SWATH1")]:
            cond = sw["towing_tank_resistance"][cond_key]
            mod = sw["models"][mkey]
            Lb = cond["Lb_m"]
            S_tot = cond["S_total_m2"]
            T_m = cond["T_m"]
            D_ib = mod["D_ib_m"]
            struts = mod.get("struts") or mod["struts_baseline_Lb1p51"]
            Ls_each = struts[0]["Ls_m"]
            Ls_sum = sum(s["Ls_m"] for s in struts)
            # Separate lower-hull (Lb) + strut (Ls_each) wetted areas matching Chun (1988) ITTC-57 RF decomposition
            S_strut_tot = min(S_tot, 4.0 * (T_m - 0.5 * D_ib) * Ls_sum)
            S_hull_tot = S_tot - S_strut_tot
            demi_off = 0.5 * cond["spacing_2b_m"]  # 0.2875 m
            bk, _ = load_reference_brick(BRICKS_DIR, bname)
            runs = cond["runs"]
            fns_efd = [r["Fn"] for r in runs]
            crs_efd = [r["CR_S"] * 1e3 for r in runs]
            cts_efd = [r["CT_S"] * 1e3 for r in runs]
            rows = []
            print(f"  [{cond_key} via `archive/lam_wave_ib` Metal df64] Lb={Lb} m, Ls={Ls_each} m (S_strut/S={S_strut_tot/S_tot:.3f}), 2b={cond['spacing_2b_m']} m, S_tot={S_tot:.4f} m^2:")
            for fn in fn_targets:
                U = fn * math.sqrt(G * Lb)
                grid = build_wave_ib_grid(Lb, 0.0892, 0.1784, U, g=G, demi_off=demi_off, dx_core=0.036 * Lb, dy_core=0.020 * Lb, dz_core=0.014 * Lb)
                flow = dict(uInf=U, g=G, rho=RHO_FW, symFactor=2.0, epsScale=0.55, aMin=1e-5, diagReg=0.0, bicgTol=1e-7, bicgMaxIt=1200)
                vals, dims = pack_wave_ib_forces_input(grid, flow, bk, demi_off=demi_off, pivot=(0.5 * Lb, 0.0, 0.0), cg=(0.0, 0.0, 0.0), trim_rad=0.0)
                in_b, out_b = os.path.join(kdir_wib, "in.bin"), os.path.join(kdir_wib, "out.bin")
                wave_ib_write_f64(in_b, vals)
                t0 = time.perf_counter()
                r_sub = subprocess.run([wib_bin, in_b, out_b, "1"] + [f"{k}={v}" for k, v in dims.items()], check=True, capture_output=True, text=True)
                ms = (time.perf_counter() - t0) * 1000.0
                flt = wave_ib_parse_fault(r_sub.stdout, r_sub.stderr, f"wave_ib_{cond_key}")
                if flt != 0:
                    raise RuntimeError(f"wave_ib fault=0x{flt:x}")
                res = wave_ib_read_f64(out_b)
                rw_full, rp_full = res[0], res[1]
                qS = 0.5 * RHO_FW * U * U * S_tot
                cw_rw = (rw_full / qS) * 1e3
                cw_rp = (rp_full / qS) * 1e3
                cr_efd = float(np.interp(fn, fns_efd, crs_efd))
                ct_efd = float(np.interp(fn, fns_efd, cts_efd))
                cf_e3 = ((S_hull_tot * ittc57_cf(U * Lb / NU_FW) + S_strut_tot * ittc57_cf(U * Ls_each / NU_FW)) / S_tot) * 1e3
                rows.append({"Fn": fn, "U": U, "Cw_Rw_e3": cw_rw, "Cw_Rp_e3": cw_rp, "Cf_split_e3": cf_e3, "Ct_Rp_e3": cw_rp + cf_e3, "CR_S_efd_e3": cr_efd, "CT_S_efd_e3": ct_efd, "ms": ms})
                print(f"    Fn={fn:.3f} {grid['dims']}: Cw_Rw={cw_rw:6.3f} Cw_Rp={cw_rp:+6.3f} (EFD CR_S={cr_efd:5.3f}) | Cf={cf_e3:4.2f} Ct_Rp={cw_rp+cf_e3:5.2f} vs EFD CT_S={ct_efd:5.2f} ({(cw_rp+cf_e3-ct_efd)/ct_efd:+.1%}) | {ms:.0f} ms")
            out["wave_ib"][cond_key] = rows

    # 2b. `lam_interfoam` rectilinear stretched grid (96 x 66 x 36 = 228,096 cells; Metal GPU SA, LES, SST & SST+PLIC):
    #     Dual-focus y packs dy = 9.45 mm across both twin demihulls at y = +-0.2875 m (5.3 cells across the 50 mm
    #     strut, 9.4 cells across D_ib = 89.2 mm vs 2.0/3.6 on legacy uniform 25 mm) and stretches to y = +-0.73 m;
    #     z packs dz = 14.0 mm across [-0.195, +0.041] m (exact z = 0 face, T/dz = 12.7) and stretches to h = 1.41 m.
    Lb_ref = 1.510
    demi_ref = 0.2875
    cx_sw, wx_sw, fx_sw = make_stretched_axis(96, -0.05 * Lb_ref, 1.08 * Lb_ref, Lb_ref / 60.0, n_lo=12, max_ratio=1.15)
    cy_sw, wy_sw, fy_sw = make_dual_focus_axis(
        -demi_ref - 0.052, -demi_ref + 0.052, 11,
        demi_ref - 0.052, demi_ref + 0.052, 11,
        20, 12, 12, max_ratio=1.18,
    )
    cz_sw, wz_sw, fz_sw = make_stretched_axis(36, -0.195, 0.041, 0.014, n_hi=4, max_ratio=1.20, snap_face=0.0)
    pos_sw, dxyz_sw = make_stretched_grid_3d(cx_sw, wx_sw, cy_sw, wy_sw, cz_sw, wz_sw)
    dims = (len(wx_sw), len(wy_sw), len(wz_sw))
    nx, ny, nz = dims
    n_cells = nx * ny * nz
    sp_sw = 8
    if_scell_floats = 18
    dx_ref_sw = float(np.cbrt(wx_sw.min() * wy_sw.min() * wz_sw.min()))

    idir = os.path.join(work_dir, f"if_swath_stretched_{nx}x{ny}x{nz}")
    ddir = os.path.join(idir, "if6_s")
    pdir_sa = os.path.join(idir, "pipe_sa_s")
    pdir_les = os.path.join(idir, "pipe_les_s")
    pdir_sst = os.path.join(idir, "pipe_sst_s")
    pdir_sst_plic = os.path.join(idir, "pipe_sst_plic_s")
    sched_sa = "if2_sdf_stretched_mom_sa_predict:1,if3_sdf_stretched_prgh_rhs_init:1,if4_sdf_stretched_prgh_mg:1,if5_sdf_stretched_vof_vel_step:1"
    sched_les = "if2_sdf_stretched_mom_les_predict:1,if3_sdf_stretched_prgh_rhs_init:1,if4_sdf_stretched_prgh_mg:1,if5_sdf_stretched_vof_vel_step:1"
    sched_sst = "if2_sdf_stretched_mom_sst_predict:1,if3_sdf_stretched_prgh_rhs_init:1,if4_sdf_stretched_prgh_mg:1,if5_sdf_stretched_vof_vel_step:1"
    sched_sst_plic = "if2_sdf_stretched_mom_sst_predict:1,if3_sdf_stretched_prgh_rhs_init:1,if4_sdf_stretched_prgh_mg:1,if5_sdf_stretched_plic_vof_vel_step:1"
    compile_kernel(lam_bin, IF_CORPUS, "if6_sdf_stretched_two_phase_forces", ddir, dims=f"N={n_cells}", build_sim=False)
    compile_pipeline(lam_bin, IF_CORPUS, sched_sa, n_cells, pdir_sa)
    compile_pipeline(lam_bin, IF_CORPUS, sched_les, n_cells, pdir_les)
    compile_pipeline(lam_bin, IF_CORPUS, sched_sst, n_cells, pdir_sst)
    compile_pipeline(lam_bin, IF_CORPUS, sched_sst_plic, n_cells, pdir_sst_plic)
    diag_bin = os.path.join(ddir, "bench_metal")

    def _run_if6_sw(st_arr: np.ndarray, cfg6: tuple[float, ...], tag_s: str) -> dict:
        ip_d = os.path.join(idir, f"diag_{tag_s}_in.bin")
        op_d = os.path.join(idir, f"diag_{tag_s}_out.bin")
        with open(ip_d, "wb") as f:
            st_arr.astype(np.float32).ravel().tofile(f)
            np.array([float(nx), float(ny), float(nz), *[float(v) for v in cfg6]], dtype=np.float32).tofile(f)
        subprocess.run([diag_bin, ip_d, op_d, "1"], capture_output=True, text=True, check=True)
        vals = np.fromfile(op_d, dtype=np.float32)
        return {"water_vol": float(vals[0]), "fx": float(vals[4]), "fz": float(vals[5])}

    for bname, cond_key in [("glasgow_swath3", "SWATH3_C1"), ("glasgow_swath1", "SWATH1_C5")]:
        cond = sw["towing_tank_resistance"][cond_key]
        Lb = cond["Lb_m"]
        Vol_tot = cond["Vol_total_m3"]
        demi_off = 0.5 * cond["spacing_2b_m"]
        bk = read_two_level_brick_laminate(os.path.join(BRICKS_DIR, bname))
        bp, bs, bc_len = len(bk["pool_f32"]), len(bk["slots"]), len(bk["coarse_f32"])
        gdir = os.path.join(idir, f"if0_s_{bname}")
        compile_kernel(lam_bin, IF_CORPUS, "if0_sdf_stretched_two_level_geom", gdir, dims=f"N={n_cells},P={bp},S={bs},C={bc_len}", build_sim=False)
        pose = ((0.5 * Lb, 0.0, 0.0), (0.5 * Lb, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), demi_off)

        runs = cond["runs"]
        fns_efd = [r["Fn"] for r in runs]
        rts_efd = [r["RT_N"] for r in runs]
        for fn in [0.312, 0.519]:
            U = fn * math.sqrt(G * Lb)
            rt_efd = float(np.interp(fn, fns_efd, rts_efd))
            dt = min(0.24 * float(wx_sw.min()) / U, 0.50 * float(min(wy_sw.min(), wz_sw.min())) / U)
            n_steps = max(360, min(600, int(round(1.50 * Lb / (U * dt)))))
            cfg = (dt, dx_ref_sw, U, 1.0, 0.78, 0.58)

            base_st = np.zeros((nx, ny, nz, if_scell_floats), dtype=np.float32)
            z_c = pos_sw[..., 2].astype(np.float64)
            dz_c = dxyz_sw[..., 2].astype(np.float64)
            alpha_c = np.clip(0.5 - z_c / np.maximum(dz_c, 1e-6), 0.0, 1.0)
            bc_c = np.zeros(dims, dtype=np.float64)
            for i in range(nx):
                if i == 0:
                    bc_c[i, :, :] = 1.0
                elif i < sp_sw:
                    bc_c[i, :, :] = ((sp_sw - i) / float(sp_sw)) ** 2
                elif i == nx - 1:
                    bc_c[i, :, :] = 1.0
                elif i >= nx - sp_sw:
                    bc_c[i, :, :] = ((i - (nx - 1 - sp_sw)) / float(sp_sw)) ** 2
            bc_c[:, 0, :] = -1.0; bc_c[:, -1, :] = -1.0; bc_c[:, :, 0] = -1.0; bc_c[:, 1:-1, -1] = -2.0
            fl_c = bc_c > -0.5
            base_st[..., 0] = np.where(fl_c, alpha_c, 0.0)
            base_st[..., 1] = np.where(fl_c, 1e-5, 0.0)
            base_st[..., 2] = 9.81 * z_c
            base_st[..., 3] = bc_c
            base_st[..., 4] = 1.0
            base_st[..., 6] = np.where(fl_c | (bc_c < -1.75), U, 0.0)
            base_st[..., 12:15] = 1.0
            base_st[..., 15:18] = dxyz_sw

            in_b, out_b = os.path.join(gdir, "in.bin"), os.path.join(gdir, "out.bin")
            with open(in_b, "wb") as f:
                base_st.ravel().tofile(f)
                pos_sw.ravel().tofile(f)
                bk["pool_f32"].tofile(f)
                bk["slots"].astype(np.float32).tofile(f)
                bk["coarse_f32"].tofile(f)
                np.array(pack_two_level_dims_f32(bk), dtype=np.float32).tofile(f)
                np.array(pack_two_level_geom_f32(bk), dtype=np.float32).tofile(f)
                np.array(pack_pose_f32(*pose), dtype=np.float32).tofile(f)
                np.array([nx, ny, nz, 0.65], dtype=np.float32).tofile(f)
            subprocess.run([os.path.join(gdir, "bench_metal"), in_b, out_b, "1"], capture_output=True, text=True, check=True)
            st0 = np.fromfile(out_b, dtype=np.float32).reshape((nx, ny, nz, if_scell_floats))
            solid = st0[..., 4] <= 0.0
            st0[..., 6][solid] = 0.0; st0[..., 7][solid] = 0.0; st0[..., 8][solid] = 0.0

            st_rest = st0.copy(); st_rest[..., 6:9] = 0.0
            d_rest = _run_if6_sw(st_rest, cfg, f"{cond_key}_fn{fn:.3f}_rest")
            buoy_err = (d_rest["fz"] - 1000.0 * 9.81 * Vol_tot) / (1000.0 * 9.81 * Vol_tot)

            tail_arr = np.array([float(nx), float(ny), float(nz), *[float(v) for v in cfg]], dtype=np.float32)
            row_if = {
                "Fn": fn, "U": U, "grid": f"{nx}x{ny}x{nz}", "cells": n_cells,
                "dx_fine_mm": float(wx_sw.min() * 1e3), "dy_fine_mm": float(wy_sw.min() * 1e3), "dz_fine_mm": float(wz_sw.min() * 1e3),
                "rest_buoy_err": buoy_err, "RT_efd_N": rt_efd,
            }
            for tag, pdir, has_aux in [
                ("SA", pdir_sa, False),
                ("LES", pdir_les, False),
                ("SST", pdir_sst, True),
                ("SST_PLIC", pdir_sst_plic, True),
            ]:
                ip, op = os.path.join(pdir, "in.bin"), os.path.join(pdir, "out.bin")
                aux_p = os.path.join(pdir, "aux.bin")
                with open(ip, "wb") as f:
                    st0.ravel().tofile(f)
                    tail_arr.tofile(f)
                cmd0 = [os.path.join(pdir, "pipe_metal"), ip, op, str(n_steps)] + (["--aux-out", aux_p] if has_aux else [])
                r_run = subprocess.run(cmd0, capture_output=True, text=True, check=True)
                met = parse_pipe_metrics(r_run.stdout)
                cur_in, cur_out = os.path.join(pdir, "cur.bin"), os.path.join(pdir, "cur_out.bin")
                st_cur = np.fromfile(op, dtype=np.float32)
                fxs = []
                for s_i in range(4):
                    with open(cur_in, "wb") as f:
                        st_cur.tofile(f)
                        tail_arr.tofile(f)
                    cmd_s = [os.path.join(pdir, "pipe_metal"), cur_in, cur_out, "10"] + (["--aux-in", aux_p, "--aux-out", aux_p] if has_aux else [])
                    subprocess.run(cmd_s, capture_output=True, text=True, check=True)
                    st_cur = np.fromfile(cur_out, dtype=np.float32)
                    d = _run_if6_sw(st_cur, cfg, f"{cond_key}_fn{fn:.3f}_{tag}_{s_i}")
                    fxs.append(d["fx"])
                fx_mean = float(np.mean(fxs))
                row_if[f"RT_{tag}_N"] = fx_mean
                row_if[f"rel_{tag}"] = (fx_mean - rt_efd) / rt_efd
                row_if[f"mcups_{tag}"] = met["mcups"]
            print(
                f"  [{cond_key} Stretched {nx}x{ny}x{nz} Fn={fn:.3f}] buoy={buoy_err:+.1%} | EFD={rt_efd:6.2f} N | "
                f"SA={row_if['RT_SA_N']:6.2f} ({row_if['rel_SA']:+.1%}) | "
                f"LES={row_if['RT_LES_N']:6.2f} ({row_if['rel_LES']:+.1%}) | "
                f"SST={row_if['RT_SST_N']:6.2f} ({row_if['rel_SST']:+.1%}) | "
                f"SST+PLIC={row_if['RT_SST_PLIC_N']:6.2f} ({row_if['rel_SST_PLIC']:+.1%})"
            )
            out["interfoam"][f"{cond_key}_Fn{fn:.3f}"] = row_if
    return out


# =============================================================================
# SUITE 3: SIMMAN 2008 DTMB 5415 DRIFT & ROLL DECAY + ONRT 5613 SEAKEEPING
# =============================================================================

def run_drift_and_onrt_suite(lam_bin: str, work_dir: str) -> dict:
    print("\n" + "=" * 78)
    print("PASS 2 SUITE 3: DTMB 5415 STATIC DRIFT & ROLL DECAY + ONRT 5613 (`lam_seakeeping`)")
    print("=" * 78)
    out = {}

    # 3a. SIMMAN 2008 INSEAN C. 2340 DTMB 5415 Static Drift (beta = 10 deg) on stretched 128x48x48 = 294,912
    #     (all dims divisible by 16 for exact 5-level MG `sk4_stretched_prgh_mg`, T/dz = 8.3 cells across
    #     sonar dome + hull, deep water h >= 3.5 m with Fnh <= 0.52, tall air ceiling z_hi >= 0.90 m > 1.8x
    #     stagnation wave head U^2/(2g)=0.48 m at Fn=0.41, and wide y in [-5.5, +5.5] m with lateral sponges)
    import irregular_sea
    from run_seakeeping_waves import CORPUS as SK_CORPUS

    pmm = load_lit("dtmb5415_roll_decay_pmm.json")
    ins = pmm["dtmb5415_insean_c2340_pmm_bare_plus_bk"]
    L5 = ins["Lpp_m"]     # 5.720 m
    B5 = ins["Bwl_m"]     # 0.769 m
    T5 = ins["Tm_m"]      # 0.248 m
    m5 = ins["mass_kg"]   # 554.0 kg
    A0 = ins["A0_Lpp_Tm_m2"]
    beta_deg = 10.0
    beta_rad = math.radians(beta_deg)
    cb, sb = math.cos(beta_rad), math.sin(beta_rad)
    qw_y, qz_y = math.cos(0.5 * beta_rad), math.sin(0.5 * beta_rad)

    nx_d, ny_d, nz_d = 128, 48, 48
    n_cells_d = nx_d * ny_d * nz_d
    cx_d, wx_d, fx_d = make_stretched_axis(nx_d, -3.50, 3.20, 0.075, n_lo=18, max_ratio=1.14)
    cy_d, wy_d, fy_d = make_stretched_axis(ny_d, -0.96, 0.96, 0.064, lo_target=-5.5, hi_target=5.5, max_ratio=1.22, snap_face=0.0)
    cz_d, wz_d, fz_d = make_stretched_axis(nz_d, -0.42, 0.16, 0.030, lo_target=-4.0, hi_target=1.0, n_hi=8, max_ratio=1.20, snap_face=0.0)
    pos_d, dxyz_d = make_stretched_grid_3d(cx_d, wx_d, cy_d, wy_d, cz_d, wz_d)
    water_depth_d = float(-fz_d[1])
    dx_ref_d = float(np.cbrt(wx_d.min() * wy_d.min() * wz_d.min()))

    ddir_sk = os.path.join(work_dir, f"sk_drift_stretched_{nx_d}x{ny_d}x{nz_d}")
    sk0_d = os.path.join(ddir_sk, "sk0_s")
    sk6_d = os.path.join(ddir_sk, "sk6_s")
    sk6h_d = os.path.join(ddir_sk, "sk6_sh")
    skp_sst_d = os.path.join(ddir_sk, "pipe_sst_s")
    skp_sa_d = os.path.join(ddir_sk, "pipe_sa_s")
    bk_5415 = _shift_brick_origin(read_two_level_brick_laminate(os.path.join(BRICKS_DIR, "dtmb5415")), 0.50 * L5, 0.0)
    bp5, bs5, bc5 = len(bk_5415["pool_f32"]), len(bk_5415["slots"]), len(bk_5415["coarse_f32"])
    compile_kernel(lam_bin, SK_CORPUS, "sk0_sdf_stretched_two_level_hull", sk0_d, dims=f"N={n_cells_d},P={bp5},S={bs5},C={bc5}", build_sim=False)
    compile_kernel(lam_bin, SK_CORPUS, "sk6_stretched_forces_moments", sk6_d, dims=f"N={n_cells_d}", build_sim=False)
    compile_kernel(lam_bin, SK_CORPUS, "sk6_stretched_forces_moments_hybrid", sk6h_d, dims=f"N={n_cells_d}", build_sim=False)
    sched_sk_sst = "sk2_stretched_mom_sst_hybrid_predict:1,sk3_stretched_prgh_rhs_init:1,sk4_stretched_prgh_mg:1,sk5_stretched_vof_vel_step:1"
    sched_sk_sa = "sk2_stretched_mom_sa_predict:1,sk3_stretched_prgh_rhs_init:1,sk4_stretched_prgh_mg:1,sk5_stretched_vof_vel_step:1"
    compile_pipeline(lam_bin, SK_CORPUS, sched_sk_sst, n_cells_d, skp_sst_d)
    compile_pipeline(lam_bin, SK_CORPUS, sched_sk_sa, n_cells_d, skp_sa_d)
    sk0_bin_d = os.path.join(sk0_d, "bench_metal")
    sk6_bin_d = os.path.join(sk6_d, "bench_metal")
    sk6h_bin_d = os.path.join(sk6h_d, "bench_metal")

    sk_bc_x = np.zeros(nx_d, dtype=np.float64)
    for i in range(nx_d):
        if i <= 1:
            sk_bc_x[i] = 1.0
        elif i <= 12:
            sk_bc_x[i] = ((13.0 - i) / 11.0) ** 2
        elif i >= nx_d - 2:
            sk_bc_x[i] = -1.0
        elif i >= nx_d - 14:
            sk_bc_x[i] = -(((i - (nx_d - 15.0)) / 13.0) ** 2)
    sk_bc_y = np.zeros(ny_d, dtype=np.float64)
    ny_sp_d = 6
    for j in range(1, ny_d - 1):
        if j < ny_sp_d:
            sk_bc_y[j] = ((float(ny_sp_d) - j) / float(ny_sp_d - 1)) ** 2
        elif j >= ny_d - ny_sp_d:
            sk_bc_y[j] = ((j - float(ny_d - 1 - ny_sp_d)) / float(ny_sp_d - 1)) ** 2
    sk_bc = np.broadcast_to(sk_bc_x[:, None, None], (nx_d, ny_d, nz_d)).copy()
    # Apply lateral velocity-relaxation sponges where |sk_bc_y| > |sk_bc_x| (preserving outlet sign)
    lat_mask = sk_bc_y[None, :, None] > np.abs(sk_bc)
    sk_bc = np.where(lat_mask, sk_bc_y[None, :, None], sk_bc)
    sk_bc[:, 0, :] = -1.25; sk_bc[:, -1, :] = -1.25; sk_bc[:, :, 0] = -1.25; sk_bc[:, :, -1] = -2.00
    sk_fl = sk_bc > -1.125

    drift_rows = []
    print(
        f"  [SIMMAN 2008 INSEAN C. 2340 DTMB 5415 Static Drift, beta=+{beta_deg:.0f} deg, Stretched {nx_d}x{ny_d}x{nz_d}={n_cells_d:,} cells "
        f"(dz={wz_d.min()*1e3:.1f}mm, T/dz={T5/wz_d.min():.1f}, h={water_depth_d:.2f}m, z_hi={float(fz_d[-1]):.2f}m, W={float(fy_d[-1]-fy_d[0]):.1f}m)]:"
    )
    for row in ins["static_drift_beta10deg_tables8_4_to_8_6"]:
        fn = row["Fn"]
        U = row["Uc_m_s"]
        dt_d = min(0.24 * float(wx_d.min()) / U, 0.45 * float(min(wy_d.min(), wz_d.min())) / U)
        n_steps_d = max(700, min(1400, int(round(3.5 * L5 / (U * dt_d)))))
        cfg31_d = [
            dt_d, dx_ref_d, U, 1.0, 0.78, 0.42,
            0.0, 1.0, 0.0, 1.0, 0.0, water_depth_d,
            L5, B5, T5, 0.30, 0.0, 0.85 * dx_ref_d,
            0.0, 0.0, 0.0, qw_y, 0.0, 0.0, qz_y,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ]
        sk_base = np.zeros((nx_d, ny_d, nz_d, 20), dtype=np.float32)
        sk_base[..., 0] = np.where(sk_fl, np.clip(0.5 - pos_d[..., 2] / np.maximum(dxyz_d[..., 2], 1e-6), 0.0, 1.0), 0.0)
        sk_base[..., 1] = np.where(sk_fl, 1e-5, 0.0)
        sk_base[..., 2] = sk_bc
        sk_base[..., 3] = 1.0
        sk_base[..., 5:8] = pos_d
        sk_base[..., 8] = np.where(sk_fl | (sk_bc < -1.75), U, 0.0)
        sk_base[..., 14:17] = 1.0
        sk_base[..., 17:20] = dxyz_d

        sk0_in, sk0_out = os.path.join(sk0_d, "in.bin"), os.path.join(sk0_d, "out.bin")
        with open(sk0_in, "wb") as f:
            sk_base.ravel().tofile(f)
            bk_5415["pool_f32"].tofile(f)
            bk_5415["slots"].astype(np.float32).tofile(f)
            bk_5415["coarse_f32"].tofile(f)
            np.array(pack_two_level_dims_f32(bk_5415), dtype=np.float32).tofile(f)
            np.array(pack_two_level_geom_f32(bk_5415), dtype=np.float32).tofile(f)
            np.array([0.0], dtype=np.float32).tofile(f)
            np.array([float(x) for x in cfg31_d], dtype=np.float32).tofile(f)
        subprocess.run([sk0_bin_d, sk0_in, sk0_out, "1"], capture_output=True, text=True, check=True)
        st0_d_arr = np.fromfile(sk0_out, dtype=np.float32).reshape((nx_d, ny_d, nz_d, 20))
        solid_d = st0_d_arr[..., 3] <= 0.0
        st0_d_arr[..., 8][solid_d] = 0.0; st0_d_arr[..., 9][solid_d] = 0.0; st0_d_arr[..., 10][solid_d] = 0.0
        st0_d = st0_d_arr.ravel()

        tail_sea = np.array([float(nx_d), float(ny_d), float(nz_d), *[float(x) for x in cfg31_d], *irregular_sea.sea_tail_floats(None)], dtype=np.float32)
        tail_nosea = np.array([float(nx_d), float(ny_d), float(nz_d), *[float(x) for x in cfg31_d]], dtype=np.float32)

        model_res = {}
        for mtag, pdir_m, has_aux, f_bin, f_dir in [
            ("SST", skp_sst_d, True, sk6h_bin_d, sk6h_d),
            ("SA", skp_sa_d, False, sk6_bin_d, sk6_d),
        ]:
            ip_m, op_m = os.path.join(pdir_m, "in.bin"), os.path.join(pdir_m, "out.bin")
            aux_m = os.path.join(pdir_m, "aux.bin")
            with open(ip_m, "wb") as f:
                st0_d.tofile(f)
                tail_sea.tofile(f)
            cmd0 = [os.path.join(pdir_m, "pipe_metal"), ip_m, op_m, str(n_steps_d)] + (["--aux-out", aux_m] if has_aux else [])
            r_sim = subprocess.run(cmd0, capture_output=True, text=True, check=True)
            cur_in, cur_out = os.path.join(pdir_m, "cur.bin"), os.path.join(pdir_m, "cur_out.bin")
            st_cur = np.fromfile(op_m, dtype=np.float32)
            wrenches = []
            for _ in range(4):
                with open(cur_in, "wb") as f:
                    st_cur.tofile(f)
                    tail_sea.tofile(f)
                cmd_s = [os.path.join(pdir_m, "pipe_metal"), cur_in, cur_out, "12"] + (["--aux-in", aux_m, "--aux-out", aux_m] if has_aux else [])
                subprocess.run(cmd_s, capture_output=True, text=True, check=True)
                st_cur = np.fromfile(cur_out, dtype=np.float32)
                sk6_in, sk6_out = os.path.join(f_dir, "in.bin"), os.path.join(f_dir, "out.bin")
                with open(sk6_in, "wb") as f:
                    st_cur.tofile(f)
                    tail_nosea.tofile(f)
                subprocess.run([f_bin, sk6_in, sk6_out, "1"], capture_output=True, text=True, check=True)
                wrenches.append(np.fromfile(sk6_out, dtype=np.float32))
            wm = np.mean(wrenches, axis=0)
            fx_w_m, fy_w_m, mz_w_m = float(wm[2]), float(wm[3]), float(wm[7])
            fx_b_m = -(fx_w_m * cb + fy_w_m * sb)
            fy_b_m = -fx_w_m * sb + fy_w_m * cb
            mz_b_m = -mz_w_m
            model_res[mtag] = (fx_w_m, fy_w_m, mz_w_m, fx_b_m, fy_b_m, mz_b_m, r_sim.stdout.strip())

        fx_w, fy_w, mz_w, fx_body, fy_body, mz_body, stdout_sst = model_res["SST"]
        _, _, _, fx_sa, fy_sa, mz_sa, _ = model_res["SA"]
        qA = 0.5 * ins["rho_kg_m3"] * U * U * A0
        xp = fx_body / qA
        yp = fy_body / qA
        np_v = mz_body / (qA * L5)
        fx_err = (fx_body - row["FX_N"]) / row["FX_N"]
        fy_err = (fy_body - row["FY_N"]) / row["FY_N"]
        mz_err = (mz_body - row["MZ_Nm"]) / row["MZ_Nm"]
        drift_rows.append({
            "Fn": fn, "U_m_s": U, "grid": f"{nx_d}x{ny_d}x{nz_d}", "cells": n_cells_d,
            "FX_world_N": fx_w, "FY_world_N": fy_w,
            "FX_body_N": fx_body, "FX_SA_body_N": fx_sa, "FX_efd_N": row["FX_N"], "FX_rel_err": fx_err, "FX_SA_rel_err": (fx_sa - row["FX_N"]) / row["FX_N"],
            "FY_body_N": fy_body, "FY_SA_body_N": fy_sa, "FY_efd_N": row["FY_N"], "FY_rel_err": fy_err, "FY_SA_rel_err": (fy_sa - row["FY_N"]) / row["FY_N"],
            "MZ_body_Nm": mz_body, "MZ_SA_body_Nm": mz_sa, "MZ_efd_Nm": row["MZ_Nm"], "MZ_rel_err": mz_err, "MZ_SA_rel_err": (mz_sa - row["MZ_Nm"]) / row["MZ_Nm"],
            "X_prime_pred": xp, "X_prime_efd": row["X_prime_A0"],
            "Y_prime_pred": yp, "Y_prime_efd": row["Y_prime_A0"],
            "N_prime_pred": np_v, "N_prime_efd": row["N_prime_A0"],
            "stdout": stdout_sst,
        })
        print(
            f"    Fn={fn:.3f}: SST FX_b={fx_body:+7.1f} vs {row['FX_N']:+6.1f} N ({fx_err:+.1%}, SA {fx_sa:+7.1f}) | "
            f"FY_b={fy_body:+7.1f} vs {row['FY_N']:+6.1f} N ({fy_err:+.1%}, SA {fy_sa:+7.1f}) | "
            f"MZ={mz_body:+8.1f} vs {row['MZ_Nm']:+7.1f} Nm ({mz_err:+.1%}, SA {mz_sa:+8.1f})"
        )
    out["dtmb5415_static_drift"] = drift_rows

    # 3b. DTMB 5415 / 5512 Free Roll Decay (Irvine/Longo/Stern 2004 / Bekhit 2021, Froude-scaled to Lpp=5.720 m)
    bdir_w, bin_w = compile_sk_runner(lam_bin, work_dir, 144, 48, 30)
    rd = pmm["dtmb5512_iihr_roll_decay_bilge_keels"]
    scale_ratio = L5 / rd["Lpp_m"]
    T_phi_efd_wet = rd["T_phi_wet_table5_mean_s"] * math.sqrt(scale_ratio)  # 1.6783 * sqrt(5.720/3.048) = 2.299 s
    T_phi_efd_dry = rd["T_phi_dry_published_s"] * math.sqrt(scale_ratio)    # 1.540 * sqrt(5.720/3.048) = 2.110 s
    GM_target = rd["GM_m"] * scale_ratio                     # 0.0807 m
    kxx_5415 = rd["k_xx_m"] * scale_ratio                    # 0.2965 m
    U_roll = rd["Fr"] * math.sqrt(G * L5)                    # 1.034 m/s (Fn=0.138)
    vcg_roll = (9.463 / 24.83 - T5) - GM_target
    roll_free_step = 5
    print(f"  [DTMB 5415 Free Roll Decay, Fr=0.138, phi0=-10 deg] Scaled wet T_phi_efd={T_phi_efd_wet:.3f} s (dry {T_phi_efd_dry:.3f} s), GM={GM_target*1e3:.1f} mm:")
    r_roll = run_sk_case(
        bdir_w, bin_w, 144, 48, 30,
        "dtmb5415_roll_decay", "dtmb5415",
        L5, B5, T5, 0.30, 0.50 * L5, vcg_roll, m5, kxx_5415, 0.25 * L5, U_roll,
        dof_mask=8, init_roll_deg=-10.0, dx_override=L5 / 44.0, n_steps_override=550, free_step=roll_free_step,
    )
    # Extract roll peaks from trace CSV starting at the actual release step (free_step)
    with open(r_roll["trace_csv"], encoding="utf-8") as fr:
        tr_rows = list(csv.DictReader(fr))
    t_r = np.array([float(r["t_s"]) for r in tr_rows])
    phi_r = np.array([float(r["roll_deg"]) for r in tr_rows])
    t0_rel = float(t_r[roll_free_step - 1])
    peaks = [(0.0, float(phi_r[roll_free_step - 1]))]
    for i in range(roll_free_step + 8, len(phi_r) - 10):
        win = phi_r[i - 8 : i + 9]
        if (phi_r[i] == np.max(win) and phi_r[i] > 0.5) or (phi_r[i] == np.min(win) and phi_r[i] < -0.5):
            t_rel = float(t_r[i] - t0_rel)
            if t_rel - peaks[-1][0] > 0.5:
                peaks.append((t_rel, float(phi_r[i])))
    T_phi_pred = None
    zeta_pred = None
    if len(peaks) >= 3:
        # Use peaks[1:] half-cycle intervals (full oscillations after release transient)
        half_Ts = [peaks[k + 1][0] - peaks[k][0] for k in range(1, len(peaks) - 1)]
        T_phi_pred = 2.0 * float(np.median(half_Ts))
        if abs(peaks[2][1]) > 0.1 and abs(peaks[0][1]) > 0.1:
            dec = math.log(abs(peaks[0][1]) / abs(peaks[2][1]))
            zeta_pred = dec / math.sqrt(4.0 * math.pi * math.pi + dec * dec)
    efd_dec = math.log(10.0 / 7.1727)
    zeta_efd = efd_dec / math.sqrt(4.0 * math.pi * math.pi + efd_dec * efd_dec)
    print(f"    Release t0={t0_rel:.3f} s; {len(peaks)} half-cycle peaks (t-t0): {[(round(t,2), round(p,2)) for t,p in peaks[:6]]}")
    if T_phi_pred:
        print(
            f"    T_phi={T_phi_pred:.3f} s vs scaled Table-5 wet EFD {T_phi_efd_wet:.3f} s ({(T_phi_pred-T_phi_efd_wet)/T_phi_efd_wet:+.1%}) "
            f"[dry {T_phi_efd_dry:.3f} s] | zeta={zeta_pred:.4f} vs EFD {zeta_efd:.4f} (with BK) | {r_roll['stdout']}"
        )
    out["dtmb5415_roll_decay"] = {
        "T_phi_pred_s": T_phi_pred,
        "T_phi_efd_wet_scaled_s": T_phi_efd_wet,
        "T_phi_efd_dry_scaled_s": T_phi_efd_dry,
        "T_phi_wet_rel_err": (T_phi_pred - T_phi_efd_wet) / T_phi_efd_wet if T_phi_pred else None,
        "zeta_pred": zeta_pred, "zeta_efd_with_bk": zeta_efd,
        "release_t0_s": t0_rel,
        "peaks_t_phi": peaks[:8], "stdout": r_roll["stdout"],
    }

    # 3c. ONR Tumblehome 5613 Full-Appendage Direct-Mesh Brick (Tokyo 2015 Case 3.12 head waves)
    #     Upgraded from legacy 176x32x36 rigid-wall channel to PR #311's stretched 144x40x40 4-wall
    #     Stokes perimeter absorbing basin + implicit added-mass FSI (`fsi_iters=6`) + static rest tare.
    import shutil
    from lam_sim import parse_fault_bits
    from validate_literature_viscous import (
        SK_STRETCHED_STAGES,
        _harmonic_dc_fit,
        _make_stretched_sk_metal_src,
    )
    from validate_stretched_grid import _compile_stretched_sk0_module

    onrt = load_lit("t2015_onrt_5613.json")
    mp = onrt["model_particulars"]
    tc = onrt["test_conditions"]
    L_o, B_o, T_o = mp["Lwl_m"], mp["Bwl_m"], mp["T_m"]
    F_o = mp["D_m"] - T_o
    m_o = mp["displacement_kg"]
    U_o = tc["nominal_speed_m_s"]
    lam_L = tc["lambda_over_Lwl"]
    amp_o = 0.5 * tc["H_over_lambda"] * lam_L * L_o
    # Hydrostatic LCB of the baked ONRT 5613 brick (1.619 m = 0.5144 Lwl, matching IIHR LCG = 1.625 m)
    lcg_o = 0.5144 * L_o
    I55_o = m_o * ((mp["kyy_over_Lwl"] * L_o) ** 2)

    nx_o, ny_o, nz_o = 144, 40, 40
    n_cells_o = nx_o * ny_o * nz_o
    bdir_o = os.path.join(work_dir, f"sk_stretched_onrt_{nx_o}x{ny_o}x{nz_o}")
    sk0_o_dir = os.path.join(bdir_o, "sk0s")
    st_o_dir = os.path.join(bdir_o, "stages")
    host_o_m = os.path.join(bdir_o, "lit_sk_stretched_metal.m")
    host_o_bin = os.path.join(bdir_o, "lit_sk_stretched_metal")
    os.makedirs(bdir_o, exist_ok=True)
    k_digest_o = compute_source_digest(
        lam_bin, SK_CORPUS, f"pass2_sk_stretched_k:{nx_o}x{ny_o}x{nz_o}:{','.join(SK_STRETCHED_STAGES)}",
        extra_files=[os.path.join(ROOT, "scripts", "validate_stretched_grid.py")],
    )
    need_k_o = True
    if os.path.isdir(sk0_o_dir) and os.path.isdir(st_o_dir):
        try:
            verify_work_digest(bdir_o, k_digest_o, context="pass2_sk_stretched_k")
            need_k_o = False
        except Exception:
            need_k_o = True
    if need_k_o:
        for d in (sk0_o_dir, st_o_dir):
            if os.path.exists(d):
                shutil.rmtree(d)
        sk0_o_objs = [_compile_stretched_sk0_module(lam_bin, n_cells_o, sk0_o_dir)["m_obj"]]
        st_o_objs = compile_kernel_modules(lam_bin, SK_CORPUS, SK_STRETCHED_STAGES, n_cells_o, st_o_dir, build_metal=True)["m_objs"]
        write_work_digest(bdir_o, k_digest_o, context="pass2_sk_stretched_k")
    else:
        sk0_o_objs = sorted(o for o in glob.glob(os.path.join(sk0_o_dir, "**", "*.o"), recursive=True) if not o.endswith("_c.o"))
        st_o_objs = sorted(o for o in glob.glob(os.path.join(st_o_dir, "**", "*.o"), recursive=True) if not o.endswith("_c.o"))

    host_o_src = _make_stretched_sk_metal_src(nx_o, ny_o, nz_o)
    prev_o_src = open(host_o_m, encoding="utf-8").read() if os.path.isfile(host_o_m) else None
    if need_k_o or not os.path.isfile(host_o_bin) or prev_o_src != host_o_src:
        with open(host_o_m, "w", encoding="utf-8") as fh:
            fh.write(host_o_src)
        subprocess.run(
            [*_clang_cmd(), "-O3", "-ffp-contract=off", "-fobjc-arc", host_o_m, *sk0_o_objs, *st_o_objs,
             "-framework", "Foundation", "-framework", "Metal", "-framework", "QuartzCore", "-lm", "-o", host_o_bin],
            check=True,
        )

    bk_o = _shift_brick_origin(read_two_level_brick_laminate(os.path.join(BRICKS_DIR, "onrt_5613")), lcg_o, 0.0)
    hull_o_path = os.path.join(bdir_o, "hull_onrt_5613.bin")
    with open(hull_o_path, "wb") as fh:
        np.array([len(bk_o["pool_f32"]), len(bk_o["slots"]), len(bk_o["coarse_f32"])], dtype=np.int32).tofile(fh)
        bk_o["pool_f32"].tofile(fh)
        bk_o["slots"].astype(np.float32).tofile(fh)
        bk_o["coarse_f32"].tofile(fh)
        np.array(pack_two_level_dims_f32(bk_o), dtype=np.float32).tofile(fh)
        np.array(pack_two_level_geom_f32(bk_o), dtype=np.float32).tofile(fh)
        np.array([0.0], dtype=np.float32).tofile(fh)

    dx_fo = L_o / 56.0
    dy_fo = min(B_o / 9.0, dx_fo)
    dz_fo = min(max(T_o / 4.0, 0.65 * dx_fo), dx_fo)
    cx_o, wx_o, fx_o = make_stretched_axis(nx_o, -lcg_o - 0.10 * L_o, (L_o - lcg_o) + 0.10 * L_o, dx_fo, lo_target=-2.2 * L_o, hi_target=2.4 * L_o, n_lo=36, max_ratio=1.10)
    cy_o, wy_o, fy_o = make_stretched_axis(ny_o, -0.75 * B_o, 0.75 * B_o, dy_fo, lo_target=-1.5 * L_o, hi_target=1.5 * L_o, max_ratio=1.22, snap_face=0.0)
    cz_o, wz_o, fz_o = make_stretched_axis(nz_o, -max(1.20 * T_o, 2.0 * amp_o), max(0.70 * F_o, 2.0 * amp_o), dz_fo, lo_target=-1.1 * L_o, hi_target=0.5 * L_o, n_lo=18, max_ratio=1.22, snap_face=0.0)
    pos_o, dxyz_o = make_stretched_grid_3d(cx_o, wx_o, cy_o, wy_o, cz_o, wz_o)
    water_depth_o = float(-fz_o[1])
    dx_ref_o = min(dx_fo, dy_fo, dz_fo)
    eps_sdf_o = 0.85 * dx_ref_o

    wx_sp_o = np.zeros(nx_o, dtype=np.float64)
    wy_sp_o = np.zeros(ny_o, dtype=np.float64)
    for i in range(nx_o):
        if i <= 2:
            wx_sp_o[i] = 1.0
        elif i < 20:
            wx_sp_o[i] = ((20.0 - i) / 18.0) ** 2
        elif i >= nx_o - 3:
            wx_sp_o[i] = 1.0
        elif i >= nx_o - 20:
            wx_sp_o[i] = ((i - float(nx_o - 21)) / 18.0) ** 2
    for j in range(1, ny_o - 1):
        if j < 8:
            wy_sp_o[j] = ((8.0 - j) / 7.0) ** 2
        elif j >= ny_o - 8:
            wy_sp_o[j] = ((j - float(ny_o - 9)) / 7.0) ** 2
    bc_o = np.broadcast_to(np.maximum(wx_sp_o[:, None], wy_sp_o[None, :])[:, :, None], (nx_o, ny_o, nz_o)).copy()
    bc_o[:, 0, :] = -1.25; bc_o[:, ny_o - 1, :] = -1.25; bc_o[:, :, 0] = -1.25; bc_o[:, :, nz_o - 1] = -2.00

    def _write_onrt_tank(path: str, dt: float, u_val: float, w_a: float, w_kx: float, w_om0: float):
        x = pos_o[..., 0].astype(np.float64)
        z = pos_o[..., 2].astype(np.float64)
        dz_c = np.maximum(dxyz_o[..., 2].astype(np.float64), 1e-6)
        fl = (bc_o > -1.125).astype(np.float64)
        k_safe = max(abs(w_kx), 1e-4)
        psi = w_kx * x
        cp_w, sp_w = np.cos(psi), np.sin(psi)
        eta = w_a * cp_w + 0.5 * k_safe * (w_a * w_a) * (2.0 * cp_w * cp_w - 1.0)
        a_wave = np.clip(0.5 + (eta - z) / dz_c, 0.0, 1.0)
        zw = np.minimum(z - eta, 0.0)
        sz = np.clip(zw + water_depth_o, 0.0, water_depth_o)
        kh_safe = max(k_safe * water_depth_o, 0.05)
        ep = np.exp(k_safe * (sz - water_depth_o))
        em = np.exp(-k_safe * (sz + water_depth_o))
        e0 = math.exp(-2.0 * kh_safe)
        du_w = w_a * w_om0 * ((ep + em) / max(1.0 - e0, 1e-6)) * cp_w
        w_w = w_a * w_om0 * ((ep - em) / max(1.0 - e0, 1e-6)) * sp_w
        p_w = a_wave * eta * ((ep + em) / (1.0 + e0)) * (1000.0 * G)

        cells = np.zeros((nx_o, ny_o, nz_o, 20), dtype=np.float32)
        cells[..., 0] = a_wave * fl
        cells[..., 1] = 1e-5 * fl
        cells[..., 2] = bc_o
        cells[..., 3] = 1.0
        cells[..., 5:8] = pos_o
        cells[..., 8] = (u_val + du_w) * fl
        cells[..., 10] = w_w * fl
        cells[..., 11] = p_w * fl
        cells[..., 12] = cells[..., 11]
        cells[..., 14:17] = 1.0
        cells[..., 17:20] = dxyz_o
        cells[bc_o < -1.75, 8] = u_val
        cfg31_o = [
            dt, dx_ref_o, u_val, 1.0, 0.78, 0.42,
            w_a, w_kx, 0.0, w_om0, 0.0, water_depth_o,
            L_o, B_o, T_o, F_o, 0.0, eps_sdf_o,
            0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ]
        tail_o = np.array([float(nx_o), float(ny_o), float(nz_o)] + [float(v0) for v0 in cfg31_o] + irregular_sea.sea_tail_floats(None), dtype=np.float32)
        with open(path, "wb") as fh:
            cells.ravel().tofile(fh)
            tail_o.tofile(fh)

    in_cal_o = os.path.join(bdir_o, "cal_onrt.bin")
    tr_cal_o = os.path.join(bdir_o, "cal_onrt.csv")
    _write_onrt_tank(in_cal_o, 0.005 * math.sqrt(L_o), 0.0, 0.0, 0.0, 0.0)
    r_cal_o = subprocess.run(
        [host_o_bin, in_cal_o, hull_o_path, "2", "0", str(m_o), str(I55_o), "0", "0", "0", "0", "-1", "0", tr_cal_o],
        capture_output=True, text=True, check=True,
    )
    if parse_fault_bits(r_cal_o.stdout + "\n" + r_cal_o.stderr):
        raise RuntimeError(f"ONRT rest calibration fault: {r_cal_o.stdout}")
    with open(tr_cal_o, encoding="utf-8") as fc:
        cal_o_row = list(csv.DictReader(fc))[-1]
        fz_tare_o = float(cal_o_row["fz_N"])
        my_tare_o = float(cal_o_row["my_Nm"])

    def _run_onrt_basin(tag: str, lam_ov_L: float | None, amp_val: float, n_enc: float = 5.0) -> dict:
        if lam_ov_L is None:
            w_kx, w_om0, w_ome = 0.0, 0.0, 0.0
            dt_o = min(0.24 * dx_fo / U_o, 0.012 * math.sqrt(L_o))
            n_st_o = max(350, min(6000, int(round(3.5 * L_o / (U_o * dt_o)))))
        else:
            lam_val = lam_ov_L * L_o
            w_kx = 2.0 * math.pi / lam_val
            w_om0 = math.sqrt(G * w_kx * math.tanh(w_kx * water_depth_o))
            w_ome = w_om0 + w_kx * U_o
            T_e = 2.0 * math.pi / w_ome
            w_est = max(2.5 * w_om0 * amp_val, 0.35)
            dt_o = min(0.24 * dx_fo / U_o, 0.22 * dz_fo / w_est, T_e / 120.0, 0.012 * math.sqrt(L_o))
            n_st_o = max(350, min(6000, int(round(n_enc * T_e / dt_o))))
        in_r = os.path.join(bdir_o, f"in_{tag}.bin")
        tr_r = os.path.join(bdir_o, f"tr_{tag}.csv")
        _write_onrt_tank(in_r, dt_o, U_o, amp_val, w_kx, w_om0)
        r_sim = subprocess.run(
            [host_o_bin, in_r, hull_o_path, str(n_st_o), "20", str(m_o), str(I55_o), str(w_ome),
             str(fz_tare_o), str(my_tare_o), "0", "20", "6", tr_r],
            capture_output=True, text=True, check=True,
        )
        if parse_fault_bits(r_sim.stdout + "\n" + r_sim.stderr):
            raise RuntimeError(f"ONRT {tag} fault: {r_sim.stdout}")
        with open(tr_r, encoding="utf-8") as fr_c:
            rows_c = list(csv.DictReader(fr_c))
        ts = np.array([float(r["t_s"]) for r in rows_c])
        hv = np.array([float(r["heave_m"]) for r in rows_c])
        pt = np.array([float(r["pitch_deg"]) for r in rows_c])
        fx = np.array([float(r["fx_N"]) for r in rows_c])
        if lam_ov_L is None:
            m = ts >= 0.70 * ts[-1]
            return {
                "tag": tag, "mean_fx_N": float(np.mean(fx[m])),
                "mean_heave_mm": float(np.mean(hv[m]) * 1e3),
                "mean_pitch_deg": float(np.mean(pt[m])),
                "stdout": r_sim.stdout.strip(),
            }
        m = ts >= float(ts[-1]) - 2.0 * T_e
        M_mat = np.column_stack([np.ones(np.sum(m)), np.cos(w_ome * ts[m]), np.sin(w_ome * ts[m])])
        ch, *_ = np.linalg.lstsq(M_mat, hv[m], rcond=None)
        cp_f, *_ = np.linalg.lstsq(M_mat, np.radians(pt[m]), rcond=None)
        return {
            "tag": tag, "lam_over_L": lam_ov_L,
            "rao_heave": math.hypot(ch[1], ch[2]) / max(amp_val, 1e-9),
            "rao_pitch": math.hypot(cp_f[1], cp_f[2]) / max(w_kx * amp_val, 1e-9),
            "mean_fx_N": _harmonic_dc_fit(ts[m], fx[m], w_ome),
            "mean_heave_mm": float(ch[0] * 1e3),
            "mean_pitch_deg": float(math.degrees(cp_f[0])),
            "stdout": r_sim.stdout.strip(),
        }

    print(
        f"  [ONRT 5613 Full-Appendage Brick, Stretched 4-Wall Basin {nx_o}x{ny_o}x{nz_o}] "
        f"Lwl={L_o} m, m={m_o} kg, lcg={lcg_o:.3f} m, U={U_o} m/s (Fn=0.20), lam/L={lam_L}, H/lam={tc['H_over_lambda']}:"
    )
    c0_o = _run_onrt_basin("onrt_calm", None, 0.0)
    print(f"    Calm: Fx={c0_o['mean_fx_N']:.2f} N, heave={c0_o['mean_heave_mm']:+.2f} mm, pitch={c0_o['mean_pitch_deg']:+.2f} deg | {c0_o['stdout']}")
    cw_o = _run_onrt_basin("onrt_head000", lam_L, amp_o, n_enc=5.0)
    st_h0 = onrt["wave_cases"]["head_000"]["steady_statistics"]
    efd_h_rao = math.sqrt(2.0) * st_h0["Z/zeta_a"]["std"]
    efd_p_rao = math.sqrt(2.0) * st_h0["Pitch/k/zeta_a"]["std"]
    print(f"    Head wave (lam/L=1.0): Heave RAO={cw_o['rao_heave']:.3f} (EFD ~{efd_h_rao:.3f}) | Pitch RAO={cw_o['rao_pitch']:.3f} (EFD ~{efd_p_rao:.3f}) | Fx={cw_o['mean_fx_N']:.2f} N | {cw_o['stdout']}")
    out["onrt_5613"] = {"calm": c0_o, "head_000": cw_o, "efd_heave_rao_rms": efd_h_rao, "efd_pitch_rao_rms": efd_p_rao}
    return out


# =============================================================================
# SUITE 4: DTMB SERIES 62 MODEL 4667-1 & USNA N15 STEPPED PLANING (`lam_seakeeping`)
# =============================================================================

def run_planing_suite(lam_bin: str, work_dir: str) -> dict:
    print("\n" + "=" * 78)
    print("PASS 2 SUITE 4: DTMB SERIES 62 (4667-1) & USNA N15 STEPPED PLANING (`lam_seakeeping`)")
    print("=" * 78)
    out = {}
    bdir_sk, bin_sk = compile_sk_runner(lam_bin, work_dir, 176, 32, 36)

    # 4a. DTMB Series 62 Model 4667-1 (scaled 6.0 kg, Lp = 1.023 m)
    s62 = load_lit("dtmb_series62_4667.json")
    p = s62["model_4667_1_particulars"]["scaled_newcastle_model"]
    Lp = p["Lp_m"]
    Bp = p["Bpx_m"]
    mass = p["displacement_kg"]  # 6.0 kg
    W = mass * G
    lcg_from_bow = Lp - p["LCG_fwd_transom_m"]  # 0.528 m
    cb_map = {round(r["Fn_nabla"], 2): r["interp_4667_1"] for r in s62["clement_blount_1963_deep_water_R_over_W"]["by_Lp_over_Bpx_and_Ap_over_vol23"]}

    s62_rows = []
    # Match VCG_above_keel = 0.045 m against static waterline T_static = 0.04495 m -> vcg ~ 0.0 m above WL
    vcg_s62 = float(p["VCG_above_keel_m"]) - 0.04495
    h_sim_s62 = 24.0 * (Lp / 50.0)  # 0.491 m water depth on 176x32x36 grid
    print(f"  [DTMB Series 62 Model 4667-1] Lp={Lp} m, m={mass} kg (W={W:.2f} N), LCG={lcg_from_bow:.3f} m, vcg={vcg_s62*1e3:+.1f} mm, sim h={h_sim_s62:.3f} m (shallow Fnh=0.73..1.66):")
    for row in s62["newcastle_tank_scaled_4667_1_bare"]:
        fn_v = row["Fn_nabla"]
        if round(fn_v, 2) not in (1.21, 1.68, 2.08, 2.50, 2.73):
            continue
        U = row["V_m_s"]
        fnh_sim = U / math.sqrt(G * h_sim_s62)
        res = run_sk_case(
            bdir_sk, bin_sk, 176, 32, 36, f"s62_fn{fn_v:.2f}", "dtmb_series62_4667",
            Lp, Bp, 0.045, 0.09, lcg_from_bow, vcg_s62, mass, 0.35 * Bp, 0.25 * Lp, U,
            dof_mask=20, lam_over_L=None, amp_m=0.0,
        )
        r_over_w = res["mean_fx_N"] / W
        cb_ref = cb_map.get(round(fn_v, 2))
        cb_err = (r_over_w - cb_ref) / cb_ref if cb_ref else 0.0
        s62_rows.append({
            "Fn_nabla": fn_v, "U_m_s": U, "Fnh_sim": fnh_sim, "R_N": res["mean_fx_N"], "R_over_W": r_over_w,
            "CB1963_R_over_W": cb_ref, "CB1963_rel_err": cb_err,
            "tank_shallow_R_over_W": row["RT_over_Delta"],
            "trim_deg": res["mean_pitch_deg"], "tank_trim_deg": row["trim_deg"],
            "rise_mm": res["mean_heave_mm"], "tank_rise_mm": row["cg_rise_mm"],
            "stdout": res["stdout"],
        })
        print(
            f"    Fn_v={fn_v:.2f} (U={U:.2f} m/s, Fnh_sim={fnh_sim:.2f}): R/W={r_over_w:.3f} vs C&B63 {cb_ref:.3f} ({cb_err:+.1%}) [tank {row['RT_over_Delta']:.3f}] | "
            f"trim={res['mean_pitch_deg']:+.2f} deg (tank {row['trim_deg']:+.2f}) | rise={res['mean_heave_mm']:+.1f} mm (tank {row['cg_rise_mm']:+.1f})"
        )
    out["dtmb_series62_4667"] = s62_rows

    # 4b. USNA N15 double-stepped planing hull (14.7 kg, L = 1.560 m, direct-mesh STL brick)
    L_n15, B_n15, T_n15 = 1.55976, 0.340, 0.085
    m_n15 = 14.7
    W_n15 = m_n15 * G
    U_n15 = 4.0 * math.sqrt(G * (m_n15 / RHO_FW) ** (1.0 / 3.0))  # Fr_nabla = 4.0 -> 6.19 m/s
    print(f"  [USNA N15 Double-Stepped Planing Hull] L={L_n15:.3f} m, m={m_n15} kg (W={W_n15:.1f} N), Fr_nabla=4.0 (U={U_n15:.2f} m/s):")
    r_n15 = run_sk_case(
        bdir_sk, bin_sk, 176, 32, 36, "usna_n15_fr4", "usna_n15",
        L_n15, B_n15, T_n15, 0.12, 0.62 * L_n15, 0.02, m_n15, 0.35 * B_n15, 0.25 * L_n15, U_n15,
        dof_mask=20, lam_over_L=None, amp_m=0.0,
    )
    print(
        f"    Calm Fr_nabla=4.0: Fx={r_n15['mean_fx_N']:.2f} N (R/W={r_n15['mean_fx_N']/W_n15:.3f}) | "
        f"trim={r_n15['mean_pitch_deg']:+.2f} deg | rise={r_n15['mean_heave_mm']:+.1f} mm | {r_n15['stdout']}"
    )
    out["usna_n15_fr4"] = r_n15
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="vlm,swath,drift_roll,planing")
    ap.add_argument("--include-archived", action="store_true", help="Also run archived `archive/lam_wave_ib` inside the swath suite")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    VALID = {"vlm", "swath", "drift_roll", "planing"}
    suites = [s.strip() for s in args.only.split(",") if s.strip()]
    unknown = [s for s in suites if s not in VALID]
    if unknown:
        print(f"Unknown suite(s): {', '.join(unknown)}; valid: {', '.join(sorted(VALID))}", file=sys.stderr)
        return 2

    lam_bin = find_lam_bin(ROOT)
    work_dir = user_work_dir("lit_pass2")
    os.makedirs(work_dir, exist_ok=True)
    out = {"suites": {}}

    if "vlm" in suites:
        out["suites"]["vlm"] = run_vlm_suite(lam_bin, work_dir)
    if "swath" in suites:
        out["suites"]["swath"] = run_swath_suite(lam_bin, work_dir, include_archived=args.include_archived)
    if "drift_roll" in suites:
        out["suites"]["drift_roll"] = run_drift_and_onrt_suite(lam_bin, work_dir)
    if "planing" in suites:
        out["suites"]["planing"] = run_planing_suite(lam_bin, work_dir)

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"\nWrote {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
