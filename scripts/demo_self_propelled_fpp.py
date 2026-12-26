#!/usr/bin/env python3
"""
Demo 1: Self-Propelled 3D Free-Surface Vessel with FPP Actuator Disk (`lam_seakeeping`, Metal GPU)
==================================================================================================

Demonstrates closed-loop fixed-pitch propeller (FPP) self-propulsion on the Tokyo 2015
Japan Bulk Carrier (JBC, Lpp = 7.00 m, B = 1.125 m, T = 0.4125 m, Fn = 0.142, U = 1.179 m/s)
using its exact NMRI MP687 FPP open-water curve (`validation/literature/t2015_jbc_wave_wake.json`)
and pre-baked CAD brick (`validation/bricks/jbc`).

Physics & zero-edit architecture:
  - Leaves `lam_seakeeping/seakeeping.{lam,lay}` 100% untouched (zero ABI / CI impact).
  - Encodes a dedicated Metal compute kernel (`prop_actuator_disk`) inside the same
    `MTLCommandBuffer` immediately after `sk2_mom_sa_predict` and before `sk3_prgh_rhs_init`,
    injecting Hough-Ordway / Goldstein axial thrust + right-handed tangential swirl momentum
    into the stern propeller disk (`x_prop = 6.905 m`, `z_prop = -0.2875 m`, `Dp = 0.203 m`).
  - The subsequent `sk3`/`sk4` (MG-PCG Poisson) + `sk5` projection enforces div(u) = 0,
    automatically producing real stern suction (physical thrust deduction `t = (R_SP - R_T)/T`)
    and an accelerated, swirling turbulent prop-wash jet behind the stern.
  - Closed-loop self-propulsion samples live VOF wake velocity in the disk (momentum-corrected
    for axial self-induction `V_A = u_disk - u_ind`) and evaluates the exact MP687 FPP curves
    `K_T(J), 10K_Q(J)`.

Three live Apple Silicon Metal GPU runs:
  1. Bare towed JBC (`n = 0`, 2-DOF heave+pitch) -> bare resistance `R_T` & nominal wake `1 - w_nom`
  2. Calm self-propelled JBC (PI RPM governor, `T == R_SP`) -> thrust deduction `t`, effective wake
     `w_T`, self-propulsion RPM `n_SP`, hull efficiency `eta_H`, and stern prop-wash jet profile
  3. Free-running 3-DOF (surge + heave + pitch) self-propelled JBC in regular head waves
     (constant RPM, zero tow rope / zero surge spring) -> rendered to Metal GPU raymarched H.264 MP4

Outputs:
  - `validation/results/demo_self_propelled_jbc_fpp.json`
  - `docs/video_self_propelled_jbc_fpp.mp4`
  - `docs/self_propelled_jbc_fpp_preview.png`
  - `docs/self_propelled_jbc_fpp_analysis.png`

Usage:
  python3 scripts/demo_self_propelled_fpp.py
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import struct
import subprocess
import sys
import time
import zlib
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
BRICKS_DIR = os.path.join(ROOT, "validation", "bricks")
DOCS_DIR = os.path.join(ROOT, "docs")
sys.path.insert(0, SCRIPT_DIR)

from lam_cache import user_work_dir
from lam_cli import find_lam_bin
from lam_sim import _clang_cmd, compile_kernel_modules, parse_schedule
from render_sdf_craft import _euler_to_quat, write_png_rgb
from render_validation_videos import BRICKS_DIR, _pack_raymarch_and_encode, compile_mp4_raymarcher
from sdf_brick_py import read_two_level_brick_laminate
import irregular_sea
from run_seakeeping_waves import (
    CELL_FLOATS,
    CORPUS as SK_CORPUS,
    SK6_OUT_FLOATS,
    TAIL_FLOATS,
    compile_craft_sk0_module,
    write_craft_bin,
)
from validate_literature_viscous import INACTIVE_FOIL, SK_SCHEDULE, _shift_brick_origin

G = 9.81
RHO = 1000.0
WORK_DIR = user_work_dir("demo_self_propelled_fpp")


def load_jbc_mp687_polys() -> tuple[dict, list[float], list[float]]:
    """Load JBC particulars and fit exact quadratics to NMRI MP687 FPP open-water curves."""
    path = os.path.join(ROOT, "validation", "literature", "t2015_jbc_wave_wake.json")
    with open(path, "r", encoding="utf-8") as f:
        ds = json.load(f)
    pts = ds["propeller_mp687_open_water"]["points"]
    js = np.array([p["J"] for p in pts], dtype=np.float64)
    kts = np.array([p["KT"] for p in pts], dtype=np.float64)
    kq10s = np.array([p["10KQ"] for p in pts], dtype=np.float64)
    # Quadratic fits in [a0, a1, a2] order (c0 + c1*J + c2*J^2)
    c_kt = np.polyfit(js, kts, 2)[::-1].tolist()
    c_kq10 = np.polyfit(js, kq10s, 2)[::-1].tolist()
    max_kt_err = float(np.max(np.abs(np.polyval(c_kt[::-1], js) - kts)))
    max_kq_err = float(np.max(np.abs(np.polyval(c_kq10[::-1], js) - kq10s)))
    assert max_kt_err < 5e-3 and max_kq_err < 5e-3, f"poly errs: {max_kt_err}, {max_kq_err}"
    print(f"Loaded JBC MP687 FPP curves (Dp=0.203 m): KT poly err={max_kt_err:.5f}, 10KQ poly err={max_kq_err:.5f}")
    return ds, c_kt, c_kq10


def compile_sk_fpp_runner(lam_bin: str, nx: int, ny: int, nz: int) -> tuple[str, str]:
    """
    Compile Metal GPU `lam_seakeeping` runner with an in-buffer FPP actuator-disk
    momentum source kernel injected directly between `sk2_mom_sa_predict` and `sk3_prgh_rhs_init`.
    Reuses cached compiled `sk0` & `stages` Metal modules if available.
    """
    n_cells = nx * ny * nz
    bdir = os.path.join(WORK_DIR, f"sk_fpp_{nx}x{ny}x{nz}")
    sk0_dir = os.path.join(bdir, "sk0")
    st_dir = os.path.join(bdir, "stages")
    os.makedirs(bdir, exist_ok=True)

    # Reuse cached compiled Metal stage objects from validation_videos or literature runs
    for legacy_name in ["validation_videos", f"lam_lit_seakeeping_{nx}x{ny}x{nz}"]:
        cand = user_work_dir(legacy_name)
        for sub in [f"sk_cap_{nx}x{ny}x{nz}", f"sk_{nx}x{ny}x{nz}", ""]:
            base_c = os.path.join(cand, sub) if sub else cand
            for dname, dst_d in [("sk0", sk0_dir), ("stages", st_dir)]:
                src_d = os.path.join(base_c, dname)
                if os.path.isdir(src_d) and not os.path.exists(dst_d):
                    os.symlink(src_d, dst_d)

    unique_stages, sched_pairs = parse_schedule(SK_SCHEDULE)
    sched_flat = [uidx for uidx, rep in sched_pairs for _ in range(rep)]
    n_stages = len(unique_stages)
    sk6_idx = n_stages
    n_disp = len(sched_flat)
    # Find exact dispatch index of `sk2_mom_sa_predict` so actuator disk injects right after it
    sk2_stage_uid = unique_stages.index("sk2_mom_sa_predict")
    sk2_disp_pos = sched_flat.index(sk2_stage_uid)

    sk0_objs = sorted(o for o in glob.glob(os.path.join(sk0_dir, "**", "*.o"), recursive=True) if not o.endswith("_c.o"))
    if not sk0_objs:
        sk0_objs = compile_craft_sk0_module(lam_bin, n_cells, sk0_dir)["m_objs"]
    st_objs = sorted(o for o in glob.glob(os.path.join(st_dir, "**", "*.o"), recursive=True) if not o.endswith("_c.o"))
    if len(st_objs) < n_stages + 1:
        st_objs = compile_kernel_modules(lam_bin, SK_CORPUS, unique_stages + ["sk6_forces_moments"], n_cells, st_dir)["m_objs"]

    state_floats = n_cells * CELL_FLOATS
    in_floats = state_floats + TAIL_FLOATS
    m_init_decls = "\n".join(f"extern void lam_mod_m_init_{i}(id<MTLDevice>);" for i in range(n_stages + 1))
    m_enc_decls = "\n".join(
        f"extern void lam_mod_m_encode_{i}(id<MTLDevice>, id<MTLCommandQueue>, id<MTLCommandBuffer>*, id<MTLComputeCommandEncoder>*, id<MTLBuffer>, int32_t, id<MTLBuffer>, const float*, id<MTLBuffer>, uint32_t*);"
        for i in range(n_stages)
    )
    m_red_decl = f"extern void lam_mod_m_reduce_{sk6_idx}(id<MTLDevice>, id<MTLCommandQueue>, id<MTLBuffer>, int32_t, id<MTLBuffer>, const float*, float*, uint32_t*);"
    m_stage_fns = ["lam_mod_craft_m_encode_0"] + [f"lam_mod_m_encode_{i}" for i in range(1, n_stages)]
    m_init_calls = "\n        ".join(f"lam_mod_m_init_{i}(dev);" for i in range(n_stages + 1))
    sched_str = ", ".join(str(x) for x in sched_flat)

    host_src = f"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

{m_init_decls}
{m_enc_decls}
extern void lam_mod_craft_m_init_0(id<MTLDevice>);
extern void lam_mod_craft_m_0_load(id<MTLDevice>, const char*);
extern void lam_mod_craft_m_encode_0(id<MTLDevice>, id<MTLCommandQueue>, id<MTLCommandBuffer>*, id<MTLComputeCommandEncoder>*, id<MTLBuffer>, int32_t, id<MTLBuffer>, const float*, id<MTLBuffer>, uint32_t*);
{m_red_decl}

typedef void (*StageFnM)(id<MTLDevice>, id<MTLCommandQueue>, id<MTLCommandBuffer>*, id<MTLComputeCommandEncoder>*, id<MTLBuffer>, int32_t, id<MTLBuffer>, const float*, id<MTLBuffer>, uint32_t*);
static StageFnM kMFns[{n_stages}] = {{ {", ".join(m_stage_fns)} }};
static const int kSchedule[{n_disp}] = {{ {sched_str} }};

typedef struct {{
    float cx, cy, cz;
    float ax, ay, az;
    float r_hub, r_eff, half_thick, dx, dt;
    float f_axial_norm, f_tang_norm, u_cap;
    int32_t n_cells;
    int32_t _pad;
}} PropDiskParams;

static NSString* kPropDiskMSL = @R"MSL(
#include <metal_stdlib>
using namespace metal;

struct PropDiskParams {{
    float cx, cy, cz;
    float ax, ay, az;
    float r_hub, r_eff, half_thick, dx, dt;
    float f_axial_norm, f_tang_norm, u_cap;
    int n_cells;
    int _pad;
}};

kernel void prop_actuator_disk(
    device float* grid [[buffer(0)]],
    constant PropDiskParams& P [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {{
    if ((int)gid >= P.n_cells) return;
    if (P.f_axial_norm == 0.0f && P.f_tang_norm == 0.0f) return;
    uint base = gid * 17u;
    float alpha = grid[base + 0u];
    float bc    = grid[base + 2u];
    float phi   = grid[base + 3u];
    if (bc <= -1.125f || phi <= -0.45f * P.dx || alpha <= 0.25f) return;

    float3 pos = float3(grid[base + 5u], grid[base + 6u], grid[base + 7u]);
    float3 ctr = float3(P.cx, P.cy, P.cz);
    float3 axis = float3(P.ax, P.ay, P.az);
    float3 rel = pos - ctr;
    float xa = dot(rel, axis);
    if (fabs(xa) > 2.5f * P.half_thick) return;

    float3 rvec = rel - xa * axis;
    float r = length(rvec);
    if (r > P.r_eff + 0.5f * P.dx) return;

    float wx = exp(-0.5f * (xa / P.half_thick) * (xa / P.half_thick));
    float r_span = max(P.r_eff - P.r_hub, 1e-4f);
    float r_star = clamp((r - P.r_hub) / r_span, 0.0f, 1.0f);
    // Smooth Hough-Ordway / Goldstein radial loading: peaks near 0.7R, smooth at hub & tip
    float wr = (r_star + 0.12f) * sqrt(max(1.0f - r_star * 0.96f, 0.0f));
    float tip_fade = clamp((P.r_eff + 0.5f * P.dx - r) / (0.6f * P.dx), 0.0f, 1.0f);
    float w = wx * wr * tip_fade * alpha;
    if (w <= 1e-8f) return;

    float rho = mix(1.2f, 1000.0f, clamp(alpha, 0.0f, 1.0f));
    float inv_rho = 1.0f / rho;
    // Axial thrust pushes water AFT along +axis; swirl pushes right-handed around -axis (CW looking fwd)
    float3 dv = axis * (P.f_axial_norm * w * inv_rho * P.dt);
    if (r > 1e-4f && P.f_tang_norm != 0.0f) {{
        float3 rhat = rvec / r;
        float3 that = cross(-axis, rhat); // +y at top blade (0,0,+r)
        float r_safe = max(r, max(P.r_hub, 0.35f * P.r_eff));
        dv += that * ((P.f_tang_norm * w / r_safe) * inv_rho * P.dt);
    }}
    float3 v = float3(grid[base + 8u], grid[base + 9u], grid[base + 10u]) + dv;
    v = clamp(v, -P.u_cap, P.u_cap);
    grid[base + 8u]  = v.x;
    grid[base + 9u]  = v.y;
    grid[base + 10u] = v.z;
}}
)MSL";

static inline void eval_mp687(double J, const double c_kt[3], const double c_kq10[3], double* kt, double* kq10) {{
    double Jc = fmax(-0.2, fmin(1.0, J));
    *kt = c_kt[0] + c_kt[1] * Jc + c_kt[2] * Jc * Jc;
    *kq10 = c_kq10[0] + c_kq10[1] * Jc + c_kq10[2] * Jc * Jc;
}}

static inline double disk_weight_host(
    double px, double py, double pz, double alpha, double bc, double phi,
    const PropDiskParams* P, double* r_out
) {{
    if (bc <= -1.125 || phi <= -0.45 * P->dx || alpha <= 0.25) return 0.0;
    double rx = px - P->cx, ry = py - P->cy, rz = pz - P->cz;
    double xa = rx * P->ax + ry * P->ay + rz * P->az;
    if (fabs(xa) > 2.5 * P->half_thick) return 0.0;
    double rvx = rx - xa * P->ax, rvy = ry - xa * P->ay, rvz = rz - xa * P->az;
    double r = sqrt(rvx * rvx + rvy * rvy + rvz * rvz);
    if (r > P->r_eff + 0.5 * P->dx) return 0.0;
    double wx = exp(-0.5 * (xa / P->half_thick) * (xa / P->half_thick));
    double r_span = fmax((double)(P->r_eff - P->r_hub), 1e-4);
    double r_star = fmax(0.0, fmin(1.0, (r - P->r_hub) / r_span));
    double wr = (r_star + 0.12) * sqrt(fmax(1.0 - r_star * 0.96, 0.0));
    double tip_fade = fmax(0.0, fmin(1.0, (P->r_eff + 0.5 * P->dx - r) / (0.6 * P->dx)));
    *r_out = r;
    return wx * wr * tip_fade * alpha;
}}

// Args:
//   1:in.bin 2:craft.bin 3:steps 4:dof_mask 5:mass 6:I44 7:I55 8:omega_e 9:fz_tare
//   10:ramp_steps 11:free_step 12:gamma_r 13:cap_start 14:cap_stride 15:eta_out.bin
//   16:pose_out.csv 17:wake_out.csv 18:prop_mode(0=off,1=gov_rpm,2=fixed_rpm)
//   19:n_init_rps 20:px_body 21:py_body 22:pz_body 23:Dp 24:sfc_N
//   25:kt0 26:kt1 27:kt2 28:kq0 29:kq1 30:kq2 31:x_surge_lim
int main(int argc, char** argv) {{
    @autoreleasepool {{
        if (argc < 32) {{ fprintf(stderr, "need 31 args, got %d\\n", argc - 1); return 2; }}
        const char* in_path = argv[1];
        const char* craft_path = argv[2];
        int steps = atoi(argv[3]);
        int dof_mask = atoi(argv[4]);
        double mass_full = atof(argv[5]);
        double I44_full = atof(argv[6]);
        double I55_full = atof(argv[7]);
        double omega_e = atof(argv[8]);
        double fz_tare = atof(argv[9]);
        int ramp_steps = atoi(argv[10]);
        int free_step = atoi(argv[11]);
        double gamma_r = atof(argv[12]);
        int cap_start = atoi(argv[13]);
        int cap_stride = atoi(argv[14]);
        const char* eta_path = argv[15];
        const char* pose_path = argv[16];
        const char* wake_path = argv[17];
        int prop_mode = atoi(argv[18]);
        double n_rps = atof(argv[19]);
        double px_b = atof(argv[20]), py_b = atof(argv[21]), pz_b = atof(argv[22]);
        double Dp = atof(argv[23]);
        double sfc_N = atof(argv[24]);
        double c_kt[3] = {{ atof(argv[25]), atof(argv[26]), atof(argv[27]) }};
        double c_kq10[3] = {{ atof(argv[28]), atof(argv[29]), atof(argv[30]) }};
        double x_lim = atof(argv[31]);

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return 1;
        {m_init_calls}
        lam_mod_craft_m_init_0(dev);
        lam_mod_craft_m_0_load(dev, craft_path);

        NSError* err = nil;
        id<MTLLibrary> propLib = [dev newLibraryWithSource:kPropDiskMSL options:nil error:&err];
        if (!propLib) {{ fprintf(stderr, "MSL compile err: %s\\n", [[err localizedDescription] UTF8String]); return 5; }}
        id<MTLFunction> propFn = [propLib newFunctionWithName:@"prop_actuator_disk"];
        id<MTLComputePipelineState> propPso = [dev newComputePipelineStateWithFunction:propFn error:&err];
        if (!propPso) {{ fprintf(stderr, "PSO err\\n"); return 6; }}

        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLBuffer> fault_buf = [dev newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
        *(uint32_t*)[fault_buf contents] = 0u;

        size_t bufBytes = (size_t){in_floats} * sizeof(float);
        id<MTLBuffer> bufA = [dev newBufferWithLength:bufBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufB = [dev newBufferWithLength:bufBytes options:MTLResourceStorageModeShared];
        float* bA = (float*)[bufA contents];
        float* bB = (float*)[bufB contents];
        FILE* fi = fopen(in_path, "rb");
        if (!fi || fread(bA, sizeof(float), {in_floats}, fi) != {in_floats}) return 3;
        fclose(fi);
        memcpy(bB + {state_floats}, bA + {state_floats}, {TAIL_FLOATS} * sizeof(float));

        float* tailA = bA + {state_floats};
        float* tailB = bB + {state_floats};
        double dt = (double)tailA[3];
        double dx = (double)tailA[4];
        double u_inf = (double)tailA[5];
        double w_amp_target = (double)tailA[9];
        double water_depth = (double)tailA[14];
        double x_cg = (double)tailA[21], x_cg0 = x_cg;
        double y_cg = (double)tailA[22];
        double z_cg = (double)tailA[23], z_cg0 = z_cg;
        double qw0 = (double)tailA[24], qx0 = (double)tailA[25], qy0 = (double)tailA[26], qz0 = (double)tailA[27];
        double roll = 2.0 * atan2(qx0, qw0), pitch = 2.0 * atan2(qy0, qw0), yaw = 2.0 * atan2(qz0, qw0);
        double vx = 0.0, vz = 0.0, wx = 0.0, wy = 0.0;
        double ax_s_eff = 0.0, az_eff = 0.0, ax_eff = 0.0, ay_eff = 0.0;
        double z_lim = 0.45 * (double)tailA[15];
        if (z_lim < 0.25) z_lim = 0.25;

        double Rp = 0.5 * Dp;
        double R_hub = 0.18 * Rp;
        double R_eff = fmax(Rp, 1.35 * dx);
        double half_thick = 0.85 * dx;
        double dV = dx * dx * dx;
        double A0 = M_PI * Rp * Rp;

        // Track filtered propulsion state
        double T_prop = 0.0, Q_prop = 0.0, J_cur = 0.5, KT_cur = 0.18, KQ10_cur = 0.25;
        double u_disk_filt = 0.65 * u_inf;
        double fx_filt = 0.0;
        double int_err = 0.0;
        PropDiskParams p_params;
        memset(&p_params, 0, sizeof(p_params));
        p_params.r_hub = (float)R_hub;
        p_params.r_eff = (float)R_eff;
        p_params.half_thick = (float)half_thick;
        p_params.dx = (float)dx;
        p_params.dt = (float)dt;
        p_params.u_cap = 7.4f;
        p_params.n_cells = {n_cells};

        FILE* fe = (strcmp(eta_path, "-") != 0) ? fopen(eta_path, "wb") : NULL;
        FILE* fp = fopen(pose_path, "w");
        if (!fp) return 4;
        fprintf(fp, "step,t_s,surge_m,vx_m_s,heave_m,pitch_deg,fx_hull_N,fz_N,n_rps,VA_m_s,u_disk_m_s,J,KT,10KQ,T_prop_N,Q_prop_Nm\\n");
        float* eta_buf = (float*)malloc((size_t)({nx} * {ny}) * sizeof(float));
        uint8_t* solid_col = (uint8_t*)malloc((size_t)({nx} * {ny}));
        float* eta_tmp = (float*)malloc((size_t)({nx} * {ny}) * sizeof(float));

        uint32_t flt = 0u;
        int n_cap = 0;
        double t0_wall = CFAbsoluteTimeGetCurrent();

        for (int step = 0; step < steps; step++) {{
            double t_next = (step + 1) * dt;
            double ramp = (ramp_steps > 0 && step < ramp_steps) ? ((double)(step + 1) / (double)ramp_steps) : 1.0;

            // Compute current world propeller center & shaft axis (+x body rotated by R(roll,pitch,yaw))
            double cr = cos(roll), sr = sin(roll);
            double cp = cos(pitch), sp = sin(pitch);
            double cy = cos(yaw), sy = sin(yaw);
            // Body-to-world R (ZYX Euler)
            double r00 = cy * cp, r01 = cy * sp * sr - sy * cr, r02 = cy * sp * cr + sy * sr;
            double r10 = sy * cp, r11 = sy * sp * sr + cy * cr, r12 = sy * sp * cr - cy * sr;
            double r20 = -sp,     r21 = cp * sr,                r22 = cp * cr;
            p_params.cx = (float)(x_cg + r00 * px_b + r01 * py_b + r02 * pz_b);
            p_params.cy = (float)(y_cg + r10 * px_b + r11 * py_b + r12 * pz_b);
            p_params.cz = (float)(z_cg + r20 * px_b + r21 * py_b + r22 * pz_b);
            p_params.ax = (float)r00;
            p_params.ay = (float)r10;
            p_params.az = (float)r20;

            // Sample live disk velocity + exact weight normalization integrals on shared buffer `bA`
            double w_sum = 0.0, wr_sum = 0.0, u_sum = 0.0;
            int ix_lo = (int)floor((p_params.cx - 3.0 * half_thick - bA[5]) / dx);
            int ix_hi = (int)ceil((p_params.cx + 3.0 * half_thick - bA[5]) / dx);
            int iy_lo = (int)floor((p_params.cy - R_eff - dx - bA[6]) / dx);
            int iy_hi = (int)ceil((p_params.cy + R_eff + dx - bA[6]) / dx);
            int iz_lo = (int)floor((p_params.cz - R_eff - dx - bA[7]) / dx);
            int iz_hi = (int)ceil((p_params.cz + R_eff + dx - bA[7]) / dx);
            if (ix_lo < 1) ix_lo = 1; if (ix_hi > {nx} - 2) ix_hi = {nx} - 2;
            if (iy_lo < 1) iy_lo = 1; if (iy_hi > {ny} - 2) iy_hi = {ny} - 2;
            if (iz_lo < 1) iz_lo = 1; if (iz_hi > {nz} - 2) iz_hi = {nz} - 2;

            for (int ix = ix_lo; ix <= ix_hi; ix++) {{
                for (int iy = iy_lo; iy <= iy_hi; iy++) {{
                    for (int iz = iz_lo; iz <= iz_hi; iz++) {{
                        size_t cidx = ((size_t)(ix * {ny} + iy) * {nz} + iz) * {CELL_FLOATS};
                        double r_loc = 0.0;
                        double w = disk_weight_host(
                            bA[cidx + 5], bA[cidx + 6], bA[cidx + 7],
                            bA[cidx + 0], bA[cidx + 2], bA[cidx + 3],
                            &p_params, &r_loc
                        );
                        if (w > 1e-8) {{
                            double u_ax = bA[cidx + 8] * r00 + bA[cidx + 9] * r10 + bA[cidx + 10] * r20;
                            // Relative to moving hull velocity vx (world x)
                            u_ax -= vx * r00;
                            double r_safe = fmax(r_loc, fmax(R_hub, 0.35 * R_eff));
                            w_sum += w;
                            wr_sum += w * (r_loc / r_safe);
                            u_sum += w * u_ax;
                        }}
                    }}
                }}
            }}
            double u_disk_raw = (w_sum > 1e-6) ? (u_sum / w_sum) : (0.65 * u_inf);
            if (step == 0) u_disk_filt = u_disk_raw;
            else u_disk_filt = 0.90 * u_disk_filt + 0.10 * u_disk_raw;

            // Momentum-corrected effective inflow velocity: V_A = u_disk - u_ind
            // where u_disk = V_A + u_ind and T = 2 * rho * A0 * (V_A + u_ind) * u_ind
            double u_ind = 0.0;
            if (prop_mode > 0 && T_prop > 0.0 && u_disk_filt > 0.05) {{
                u_ind = T_prop / (2.0 * 1000.0 * A0 * fmax(u_disk_filt, 0.25));
                if (u_ind > 0.65 * u_disk_filt) u_ind = 0.65 * u_disk_filt;
            }}
            double VA = fmax(0.05, u_disk_filt - u_ind);

            if (prop_mode > 0 && n_rps > 0.1) {{
                // Smooth ramp-in of propeller thrust over first 40 steps to avoid pressure impulse
                double p_ramp = (step < 40) ? ((double)(step + 1) / 40.0) : 1.0;
                J_cur = VA / (n_rps * Dp);
                eval_mp687(J_cur, c_kt, c_kq10, &KT_cur, &KQ10_cur);
                T_prop = p_ramp * 1000.0 * n_rps * n_rps * pow(Dp, 4.0) * fmax(KT_cur, 0.0);
                Q_prop = p_ramp * 1000.0 * n_rps * n_rps * pow(Dp, 5.0) * fmax(KQ10_cur * 0.1, 0.0);
                if (w_sum > 1e-6) {{
                    p_params.f_axial_norm = (float)(T_prop / (w_sum * dV));
                    p_params.f_tang_norm  = (wr_sum > 1e-6) ? (float)(Q_prop / (wr_sum * dV)) : 0.0f;
                }} else {{
                    p_params.f_axial_norm = 0.0f;
                    p_params.f_tang_norm  = 0.0f;
                }}
            }} else {{
                T_prop = 0.0; Q_prop = 0.0;
                p_params.f_axial_norm = 0.0f;
                p_params.f_tang_norm  = 0.0f;
            }}

            // Execute Metal seakeeping pipeline with `prop_actuator_disk` injected immediately after sk2
            id<MTLCommandBuffer> cmd = nil;
            id<MTLComputeCommandEncoder> enc = nil;
            id<MTLBuffer> src = bufA, dst = bufB;
            for (int d = 0; d < {n_disp}; d++) {{
                kMFns[kSchedule[d]](dev, q, &cmd, &enc, fault_buf, {n_cells}, src, tailA, dst, &flt);
                id<MTLBuffer> tmp = src; src = dst; dst = tmp;
                if (d == {sk2_disp_pos} && prop_mode > 0 && p_params.f_axial_norm > 0.0f) {{
                    if (enc == nil) {{
                        if (cmd == nil) cmd = [q commandBuffer];
                        enc = [cmd computeCommandEncoder];
                    }}
                    [enc setComputePipelineState:propPso];
                    [enc setBuffer:src offset:0 atIndex:0];
                    [enc setBytes:&p_params length:sizeof(PropDiskParams) atIndex:1];
                    NSUInteger tgs = [propPso maxTotalThreadsPerThreadgroup];
                    if (tgs > 256) tgs = 256;
                    [enc dispatchThreads:MTLSizeMake({n_cells}, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgs, 1, 1)];
                }}
            }}
            if (enc != nil) {{ [enc endEncoding]; enc = nil; }}
            if (cmd != nil) {{ [cmd commit]; [cmd waitUntilCompleted]; }}
            flt |= *(const uint32_t*)[fault_buf contents];
            if (src != bufA) {{
                id<MTLBuffer> tmp = bufA; bufA = bufB; bufB = tmp;
                bA = (float*)[bufA contents]; bB = (float*)[bufB contents];
                tailA = bA + {state_floats}; tailB = bB + {state_floats};
            }}

            float sk6[{SK6_OUT_FLOATS}] = {{0}};
            lam_mod_m_reduce_{sk6_idx}(dev, q, fault_buf, {n_cells}, bufA, tailA, sk6, &flt);
            if (flt != 0u) {{ fprintf(stderr, "FAULT step=%d flt=0x%x\\n", step + 1, flt); return 10; }}

            double fx_hull = (double)sk6[2]; // +x = aft drag on hull
            if (step == 0) fx_filt = fx_hull;
            else fx_filt = 0.92 * fx_filt + 0.08 * fx_hull;

            // Mode 1: Well-damped PI RPM governor starting after startup transient (step >= 180)
            // targeting self-propulsion equilibrium T_prop == fx_hull - sfc_N
            if (prop_mode == 1 && step >= 180) {{
                double t_target = fmax(2.0, fx_filt - sfc_N);
                double err_N = t_target - T_prop;
                int_err += err_N * dt;
                if (int_err > 150.0) int_err = 150.0;
                if (int_err < -150.0) int_err = -150.0;
                double dT_dn = fmax(8.0, 2.0 * fmax(T_prop, 20.0) / fmax(n_rps, 2.0));
                double dn = (0.35 * err_N + 0.12 * int_err) / dT_dn * dt * 2.5;
                if (dn > 0.06) dn = 0.06;
                if (dn < -0.06) dn = -0.06;
                n_rps = fmax(2.0, fmin(25.0, n_rps + dn));
            }}

            // 6-DOF rigid-body dynamics:
            //   - Surge (+x aft): net force = fx_hull - T_prop - sfc_N (so T_prop pushes hull FORWARD -x!)
            //   - Pitch (+y bow-down / stern-up): shaft below CG (pz_b < 0) gives bow-up moment M_y_prop = T_prop * pz_b
            if (free_step >= 0 && step >= free_step) {{
                if (dof_mask & 1) {{
                    double m_surge = mass_full * 1.08; // ~8% longitudinal added mass for full-form bulk carrier
                    double ax_s_raw = (fx_hull - T_prop - sfc_N) / m_surge;
                    ax_s_eff = gamma_r * ax_s_raw + (1.0 - gamma_r) * ax_s_eff;
                    double vx_new = vx + dt * ax_s_eff;
                    x_cg += 0.5 * dt * (vx + vx_new);
                    vx = vx_new;
                    if (x_cg - x_cg0 > x_lim) {{ x_cg = x_cg0 + x_lim; if (vx > 0) vx = 0; }}
                    if (x_cg - x_cg0 < -x_lim) {{ x_cg = x_cg0 - x_lim; if (vx < 0) vx = 0; }}
                }}
                if (dof_mask & 4) {{
                    double az_raw = ((double)sk6[4] - fz_tare) / mass_full;
                    az_eff = gamma_r * az_raw + (1.0 - gamma_r) * az_eff;
                    double vz_new = vz + dt * az_eff;
                    z_cg += 0.5 * dt * (vz + vz_new);
                    vz = vz_new;
                    if (z_cg - z_cg0 > z_lim) {{ z_cg = z_cg0 + z_lim; if (vz > 0) vz = 0; }}
                    if (z_cg - z_cg0 < -z_lim) {{ z_cg = z_cg0 - z_lim; if (vz < 0) vz = 0; }}
                }}
                if (dof_mask & 8) {{
                    // Right-handed shaft reaction torque on hull about +x: +Q_prop
                    double ax_raw = ((double)sk6[5] + Q_prop) / I44_full;
                    ax_eff = gamma_r * ax_raw + (1.0 - gamma_r) * ax_eff;
                    double wx_new = wx + dt * ax_eff;
                    roll += 0.5 * dt * (wx + wx_new);
                    wx = wx_new;
                }}
                if (dof_mask & 16) {{
                    // Forward thrust (-T_prop, 0, 0) at (px_b, 0, pz_b): r x F = (0, -pz_b * T_prop, 0) -> bow-up when pz_b < 0!
                    // Wait: in right-handed (x=aft, y=stbd, z=up), pitch > 0 rotates +z toward +x (stern down, bow up)
                    // Check: (px, 0, pz) x (-T, 0, 0) = (0, pz*(-T), 0) = (0, -pz*T, 0). With pz < 0 -> +y moment -> bow up!
                    double my_prop = -pz_b * T_prop;
                    double ay_raw = ((double)sk6[6] + my_prop) / I55_full;
                    ay_eff = gamma_r * ay_raw + (1.0 - gamma_r) * ay_eff;
                    double wy_new = wy + dt * ay_eff;
                    pitch += 0.5 * dt * (wy + wy_new);
                    wy = wy_new;
                    if (pitch > 0.65) {{ pitch = 0.65; if (wy > 0) wy = 0; }}
                    if (pitch < -0.65) {{ pitch = -0.65; if (wy < 0) wy = 0; }}
                }}
            }}

            double cr2 = cos(0.5 * roll), sr2 = sin(0.5 * roll);
            double cp2 = cos(0.5 * pitch), sp2 = sin(0.5 * pitch);
            double cy2 = cos(0.5 * yaw), sy2 = sin(0.5 * yaw);
            float vals[34];
            memcpy(vals, tailA, 34 * sizeof(float));
            vals[9]  = (float)(w_amp_target * ramp);
            vals[13] = (float)(omega_e * t_next);
            vals[21] = (float)x_cg;
            vals[23] = (float)z_cg;
            vals[24] = (float)(cr2 * cp2 * cy2 + sr2 * sp2 * sy2);
            vals[25] = (float)(sr2 * cp2 * cy2 - cr2 * sp2 * sy2);
            vals[26] = (float)(cr2 * sp2 * cy2 + sr2 * cp2 * sy2);
            vals[27] = (float)(cr2 * cp2 * sy2 - sr2 * sp2 * cy2);
            vals[28] = (float)vx;
            vals[30] = (float)vz;
            vals[31] = (float)wx;
            vals[32] = (float)wy;
            memcpy(tailA, vals, 34 * sizeof(float));
            memcpy(tailB, vals, 34 * sizeof(float));

            if (fe && step >= cap_start && ((step - cap_start) % cap_stride == 0)) {{
                for (int ix = 0; ix < {nx}; ix++) {{
                    for (int iy = 0; iy < {ny}; iy++) {{
                        float h_sum = 0.0f, max_chi = 0.0f;
                        for (int iz = 1; iz < {nz} - 1; iz++) {{
                            size_t cidx = ((size_t)(ix * {ny} + iy) * {nz} + iz) * {CELL_FLOATS};
                            float a = bA[cidx + 0], chi = bA[cidx + 4];
                            if (chi > max_chi) max_chi = chi;
                            h_sum += a;
                        }}
                        int idx2 = ix * {ny} + iy;
                        eta_buf[idx2] = (float)(-water_depth + (double)h_sum * dx);
                        solid_col[idx2] = (max_chi > 0.12f || ix == 0 || ix == {nx} - 1 || iy == 0 || iy == {ny} - 1) ? 1 : 0;
                    }}
                }}
                for (int ix = 0; ix < {nx}; ix++) {{
                    eta_buf[ix * {ny} + 0] = eta_buf[ix * {ny} + 1];
                    eta_buf[ix * {ny} + ({ny} - 1)] = eta_buf[ix * {ny} + ({ny} - 2)];
                }}
                for (int iy = 0; iy < {ny}; iy++) {{
                    eta_buf[0 * {ny} + iy] = eta_buf[1 * {ny} + iy];
                    eta_buf[({nx} - 1) * {ny} + iy] = eta_buf[({nx} - 2) * {ny} + iy];
                }}
                for (int sw = 0; sw < 24; sw++) {{
                    memcpy(eta_tmp, eta_buf, (size_t)({nx} * {ny}) * sizeof(float));
                    for (int ix = 1; ix < {nx} - 1; ix++) {{
                        for (int iy = 1; iy < {ny} - 1; iy++) {{
                            int idx2 = ix * {ny} + iy;
                            if (solid_col[idx2]) {{
                                eta_tmp[idx2] = 0.25f * (eta_buf[(ix - 1) * {ny} + iy] + eta_buf[(ix + 1) * {ny} + iy] +
                                                         eta_buf[ix * {ny} + (iy - 1)] + eta_buf[ix * {ny} + (iy + 1)]);
                            }}
                        }}
                    }}
                    memcpy(eta_buf, eta_tmp, (size_t)({nx} * {ny}) * sizeof(float));
                }}
                fwrite(eta_buf, sizeof(float), (size_t)({nx} * {ny}), fe);
                n_cap++;
            }}

            if (!fe || (step % 2 == 0)) {{
                fprintf(fp, "%d,%.5f,%.6f,%.5f,%.6f,%.5f,%.4f,%.4f,%.4f,%.5f,%.5f,%.5f,%.5f,%.5f,%.4f,%.5f\\n",
                    step + 1, t_next, x_cg - x_cg0, vx, z_cg - z_cg0, pitch * 57.2957795,
                    fx_hull, sk6[4], n_rps, VA, u_disk_filt, J_cur, KT_cur, KQ10_cur, T_prop, Q_prop);
            }}
        }}

        // Dump stern wake slice (y-z cross-section at x_prop + 1.5*Dp) for prop-wash jet & swirl verification
        if (strcmp(wake_path, "-") != 0) {{
            FILE* fw = fopen(wake_path, "w");
            if (fw) {{
                fprintf(fw, "iy,iz,x,y,z,alpha,phi,ux,uy,uz\\n");
                double x_slice = p_params.cx + 1.5 * Dp;
                int ix_s = (int)llround((x_slice - bA[5]) / dx);
                if (ix_s < 1) ix_s = 1; if (ix_s > {nx} - 2) ix_s = {nx} - 2;
                for (int iy = 1; iy < {ny} - 1; iy++) {{
                    for (int iz = 1; iz < {nz} - 1; iz++) {{
                        size_t cidx = ((size_t)(ix_s * {ny} + iy) * {nz} + iz) * {CELL_FLOATS};
                        fprintf(fw, "%d,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.5f,%.5f,%.5f\\n",
                            iy, iz, bA[cidx+5], bA[cidx+6], bA[cidx+7],
                            bA[cidx+0], bA[cidx+3], bA[cidx+8], bA[cidx+9], bA[cidx+10]);
                    }}
                }}
                fclose(fw);
            }}
        }}

        double wall_s = CFAbsoluteTimeGetCurrent() - t0_wall;
        if (fe) fclose(fe);
        fclose(fp);
        free(eta_buf); free(solid_col); free(eta_tmp);
        printf("Done %d steps in %.2fs (cap=%d, final n=%.2f rps, T=%.2f N, Fx=%.2f N, VA=%.3f m/s, flt=0x%x)\\n",
            steps, wall_s, n_cap, n_rps, T_prop, fx_filt, u_disk_filt, flt);
        return 0;
    }}
}}
"""
    host_m = os.path.join(bdir, "sk_fpp.m")
    host_bin = os.path.join(bdir, "sk_fpp")
    prev = open(host_m, encoding="utf-8").read() if os.path.isfile(host_m) else None
    if not os.path.isfile(host_bin) or prev != host_src:
        with open(host_m, "w", encoding="utf-8") as f:
            f.write(host_src)
        subprocess.run(
            [*_clang_cmd(), "-O3", "-ffp-contract=off", "-fobjc-arc", host_m, *sk0_objs, *st_objs,
             "-framework", "Foundation", "-framework", "Metal", "-framework", "QuartzCore", "-lm", "-o", host_bin],
            check=True,
        )
    return bdir, host_bin


def build_jbc_tank(
    path: str, nx: int, ny: int, nz: int, dx: float, x_min: float, y_min: float, z_min: float,
    water_depth: float, dt: float, L: float, B: float, T: float, F: float, vcg: float,
    eps_sdf: float, U: float, w_amp: float, w_kx: float, w_om0: float,
):
    ix = np.arange(nx, dtype=np.float64)[:, None, None]
    iy = np.arange(ny, dtype=np.float64)[None, :, None]
    iz = np.arange(nz, dtype=np.float64)[None, None, :]
    x = np.broadcast_to(x_min + ix * dx, (nx, ny, nz)).copy()
    y = np.broadcast_to(y_min + iy * dx, (nx, ny, nz)).copy()
    z = np.broadcast_to(z_min + iz * dx, (nx, ny, nz)).copy()
    bc_x = np.zeros(nx, dtype=np.float64)
    for i in range(nx):
        if i <= 3: bc_x[i] = 1.0
        elif i <= 31: bc_x[i] = ((32.0 - i) / 28.0) ** 2
        elif i >= nx - 4: bc_x[i] = -1.0
        elif i >= nx - 36: bc_x[i] = -(((i - (nx - 37.0)) / 33.0) ** 2)
    bc = np.broadcast_to(bc_x[:, None, None], (nx, ny, nz)).copy()
    bc[:, 0, :] = -1.25; bc[:, ny - 1, :] = -1.25; bc[:, :, 0] = -1.25; bc[:, :, nz - 1] = -2.00
    fl = (bc > -1.125).astype(np.float64)
    sp_out = fl * np.clip(-bc, 0.0, 1.0)
    k_safe = max(abs(w_kx), 1e-4)
    psi = w_kx * x
    cp, sp = np.cos(psi), np.sin(psi)
    eta = w_amp * cp + 0.5 * k_safe * (w_amp * w_amp) * (2.0 * cp * cp - 1.0)
    a_wave = np.clip(0.5 + (eta - z) / dx, 0.0, 1.0)
    a_calm = np.clip(0.5 - z / dx, 0.0, 1.0)
    alpha = ((1.0 - sp_out) * a_wave + sp_out * a_calm) * fl
    zw = np.minimum(z - eta, 0.0)
    sz = np.clip(zw + water_depth, 0.0, water_depth)
    kh_safe = max(k_safe * water_depth, 0.05)
    ep = np.exp(k_safe * (sz - water_depth))
    em = np.exp(-k_safe * (sz + water_depth))
    e0 = math.exp(-2.0 * kh_safe)
    du_w = w_amp * w_om0 * ((ep + em) / max(1.0 - e0, 1e-6)) * cp
    w_w = w_amp * w_om0 * ((ep - em) / max(1.0 - e0, 1e-6)) * sp
    p_w = RHO * G * w_amp * ((ep + em) / max(1.0 + e0, 1e-6)) * cp * alpha

    cells = np.zeros((nx, ny, nz, CELL_FLOATS), dtype=np.float32)
    cells[..., 0] = alpha
    cells[..., 2] = bc
    cells[..., 3] = 1.0
    cells[..., 5] = x; cells[..., 6] = y; cells[..., 7] = z
    cells[..., 8] = (U + (1.0 - sp_out) * du_w) * fl
    cells[..., 10] = ((1.0 - sp_out) * w_w) * fl
    cells[..., 11] = ((1.0 - sp_out) * p_w) * fl
    cells[..., 12] = cells[..., 11]
    cells[..., 14] = 1.0; cells[..., 15] = 1.0; cells[..., 16] = 1.0
    cells[bc < -1.75, 8] = U

    cfg31 = [
        dt, dx, U, 1.0, 0.78, 0.42,
        w_amp, w_kx, 0.0, w_om0, 0.0, water_depth,
        L, B, T, F, 0.0, eps_sdf,
        0.0, 0.0, vcg, 1.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ]
    tail = np.array([float(nx), float(ny), float(nz)] + [float(v) for v in cfg31] + irregular_sea.sea_tail_floats(None), dtype=np.float32)
    with open(path, "wb") as fh:
        cells.ravel().tofile(fh)
        tail.tofile(fh)


def read_csv_dict(path: str) -> dict[str, np.ndarray]:
    with open(path, "r", encoding="utf-8") as f:
        hdr = f.readline().strip().split(",")
        rows = np.loadtxt(f, delimiter=",")
    if rows.ndim == 1:
        rows = rows[None, :]
    return {k: rows[:, i] for i, k in enumerate(hdr)}


def draw_line(img, x0, y0, x1, y1, col, thick=1):
    h, w, _ = img.shape
    n = max(abs(x1 - x0), abs(y1 - y0), 1)
    xs = np.linspace(x0, x1, n + 1).astype(np.int32)
    ys = np.linspace(y0, y1, n + 1).astype(np.int32)
    for ox in range(-thick + 1, thick):
        for oy in range(-thick + 1, thick):
            xx = xs + ox; yy = ys + oy
            m = (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
            img[yy[m], xx[m]] = col


def render_analysis_png(
    out_png: str,
    sp_hist: dict[str, np.ndarray],
    bare_rt: float,
    wake_bare: dict[str, np.ndarray],
    wake_sp: dict[str, np.ndarray],
    wave_hist: dict[str, np.ndarray],
    U: float,
):
    """Render a crisp 1320x440 3-panel PNG:
       Left:   Calm self-propulsion convergence (Thrust T vs Hull Drag R_SP vs Bare R_T)
       Center: Stern prop-wash axial jet excess Delta_u_x(y, z) + swirl arrows at x_prop + 1.5*Dp
       Right:  Free-running 3-DOF self-propelled wave surge & pitch time histories
    """
    W, H = 1320, 440
    img = np.full((H, W, 3), 248, dtype=np.uint8)

    def panel_box(x0, x1, y0, y1, bg=(255, 255, 255)):
        img[y0:y1, x0:x1] = bg
        draw_line(img, x0, y0, x0, y1, (65, 75, 90), 1)
        draw_line(img, x0, y1, x1, y1, (65, 75, 90), 1)

    # --- Panel 1: Self-propulsion thrust & drag convergence ---
    p1x0, p1x1, py0, py1 = 42, 415, 36, H - 42
    panel_box(p1x0, p1x1, py0, py1)
    ts = sp_hist["t_s"]
    fx = sp_hist["fx_hull_N"]
    tp = sp_hist["T_prop_N"]
    y_hi = max(float(np.percentile(fx[len(fx)//4:], 98)), float(np.max(tp)), bare_rt) * 1.25
    y_lo = 0.0
    t_hi = max(float(ts[-1]), 1.0)

    def m1(t, y):
        return (int(p1x0 + t / t_hi * (p1x1 - p1x0)), int(py1 - np.clip((y - y_lo) / (y_hi - y_lo), 0, 1) * (py1 - py0)))

    # Grid & bare resistance horizontal line
    for frac in [0.25, 0.5, 0.75]:
        yg = int(py1 - frac * (py1 - py0))
        draw_line(img, p1x0, yg, p1x1, yg, (232, 236, 242), 1)
    b0, b1 = m1(0.0, bare_rt), m1(t_hi, bare_rt)
    draw_line(img, b0[0], b0[1], b1[0], b1[1], (140, 150, 165), 2)
    for arr, col in [(fx, (215, 65, 50)), (tp, (24, 118, 225))]:
        pts = [m1(float(ts[i]), float(arr[i])) for i in range(0, len(ts), max(1, len(ts) // 200))]
        for a, b in zip(pts[:-1], pts[1:]):
            draw_line(img, a[0], a[1], b[0], b[1], col, 2)

    # --- Panel 2: Stern Prop-Wash Cross-Section (Delta u_x = u_sp - u_bare + swirl vectors) ---
    p2x0, p2x1 = 468, 845
    panel_box(p2x0, p2x1, py0, py1, bg=(16, 26, 40))
    iy = wake_sp["iy"].astype(np.int32)
    iz = wake_sp["iz"].astype(np.int32)
    ny_s = int(iy.max() - iy.min() + 1)
    nz_s = int(iz.max() - iz.min() + 1)
    du = (wake_sp["ux"] - wake_bare["ux"]).reshape(ny_s, nz_s)
    vy_s = (wake_sp["uy"] - wake_bare["uy"]).reshape(ny_s, nz_s)
    vz_s = (wake_sp["uz"] - wake_bare["uz"]).reshape(ny_s, nz_s)
    al_s = wake_sp["alpha"].reshape(ny_s, nz_s)
    du_scale = max(float(np.max(np.abs(du[al_s > 0.5]))), 0.15)
    for j in range(ny_s):
        for k in range(nz_s):
            if al_s[j, k] < 0.3:
                continue
            val = float(du[j, k]) / du_scale
            # Diverging colormap: navy (0) -> cyan/gold/red (+jet excess)
            vpos = max(0.0, min(1.0, val))
            vneg = max(0.0, min(1.0, -val))
            r = int(18 + 235 * (vpos ** 0.8))
            g = int(34 + 185 * min(1.0, vpos * 1.4) * (1.0 - 0.35 * vpos) + 40 * vneg)
            b = int(68 + 150 * vneg + 90 * (1.0 - vpos) * vpos)
            cx0 = int(p2x0 + j / ny_s * (p2x1 - p2x0))
            cx1 = int(p2x0 + (j + 1) / ny_s * (p2x1 - p2x0))
            cy1 = int(py1 - k / nz_s * (py1 - py0))
            cy0 = int(py1 - (k + 1) / nz_s * (py1 - py0))
            img[cy0:cy1, cx0:cx1] = (min(255, r), min(255, g), min(255, b))
    # Overlay swirl vectors where jet is active
    v_swirl_max = max(float(np.max(np.hypot(vy_s, vz_s))), 0.05)
    for j in range(0, ny_s, 1):
        for k in range(0, nz_s, 1):
            if al_s[j, k] < 0.5:
                continue
            vm = math.hypot(float(vy_s[j, k]), float(vz_s[j, k]))
            if vm < 0.12 * v_swirl_max:
                continue
            xc = int(p2x0 + (j + 0.5) / ny_s * (p2x1 - p2x0))
            yc = int(py1 - (k + 0.5) / nz_s * (py1 - py0))
            dxv = int(14.0 * float(vy_s[j, k]) / v_swirl_max)
            dyv = int(-14.0 * float(vz_s[j, k]) / v_swirl_max)
            draw_line(img, xc, yc, xc + dxv, yc + dyv, (255, 255, 255), 1)

    # --- Panel 3: Free-running 3-DOF self-propelled head waves (surge, heave, pitch) ---
    p3x0, p3x1 = 900, W - 36
    panel_box(p3x0, p3x1, py0, py1)
    tw = wave_hist["t_s"]
    tw_hi = max(float(tw[-1]), 1.0)
    # Normalize each curve nicely around mid-height
    heave = wave_hist["heave_m"] * 100.0  # cm
    pitch = wave_hist["pitch_deg"]        # deg
    surge = wave_hist["surge_m"] * 100.0  # cm
    y_span = max(float(np.max(np.abs(heave))), float(np.max(np.abs(pitch))) * 3.0, float(np.max(np.abs(surge))), 4.0) * 1.15
    y_mid = (py0 + py1) // 2
    draw_line(img, p3x0, y_mid, p3x1, y_mid, (210, 216, 224), 1)

    def m3(t, v):
        return (int(p3x0 + t / tw_hi * (p3x1 - p3x0)), int(y_mid - np.clip(v / y_span, -0.98, 0.98) * (py1 - py0) * 0.48))

    for arr, col in [(surge, (28, 120, 235)), (heave, (32, 168, 88)), (pitch * 3.0, (220, 90, 40))]:
        pts = [m3(float(tw[i]), float(arr[i])) for i in range(0, len(tw), max(1, len(tw) // 240))]
        for a, b in zip(pts[:-1], pts[1:]):
            draw_line(img, a[0], a[1], b[0], b[1], col, 2)

    write_png_rgb(out_png, img)
    print(f"Saved self-propulsion analysis figure: {out_png} ({W}x{H})")


def main():
    ap = argparse.ArgumentParser(description="Self-propelled JBC FPP actuator-disk demo (Metal GPU + MP4)")
    ap.add_argument("--no-video", action="store_true", help="Skip MP4 raymarch rendering")
    ap.add_argument("--out-json", default=os.path.join(ROOT, "validation", "results", "demo_self_propelled_jbc_fpp.json"))
    ap.add_argument("--out-mp4", default=os.path.join(DOCS_DIR, "video_self_propelled_jbc_fpp.mp4"))
    ap.add_argument("--out-preview", default=os.path.join(DOCS_DIR, "self_propelled_jbc_fpp_preview.png"))
    ap.add_argument("--out-analysis", default=os.path.join(DOCS_DIR, "self_propelled_jbc_fpp_analysis.png"))
    args = ap.parse_args()

    os.makedirs(WORK_DIR, exist_ok=True)
    ds, c_kt, c_kq10 = load_jbc_mp687_polys()
    lam_bin = find_lam_bin(ROOT)

    # Tokyo 2015 JBC model-scale particulars (scale 1:40, Lpp=7.0 m, Fn=0.142, U=1.179 m/s)
    L, B, T, F = 7.000, 1.125, 0.4125, 0.300
    mass_full = 2787.0
    lcg = 3.3217     # 2.5475% Lpp forward of midship (3.5 - 0.1783)
    vcg = -0.100     # ballasted CG
    kxx, kyy = 0.38 * B, 0.25 * L
    I44, I55 = mass_full * kxx * kxx, mass_full * kyy * kyy
    U = 1.179        # Fn = 0.142
    Dp = 0.203       # NMRI MP687 FPP diameter
    # Exact JBC propeller center from Description_Of_JBC_CAD_Data_New.pdf:
    # x_prop = 6.9048 m (95.2 mm forward of AP=7.000 m), z_prop = -0.2875 m (5.0 W.L. = 125 mm above keel)
    px_body = 6.9048 - lcg
    py_body = 0.0
    pz_body = -0.2875 - vcg

    # Reuse pre-compiled 176x32x36 Metal stage cache (202,752 cells)
    nx, ny, nz = 176, 32, 36
    dx = 0.090
    water_depth = 22.0 * dx  # 1.98 m = 4.8 T (deep water)
    x_min = -72.0 * dx       # bow at -3.32 m, stern at +3.68 m, 5.7 m downstream wake room
    y_min = -(0.5 * ny - 0.5) * dx
    z_min = -water_depth - 0.5 * dx
    eps_sdf = 0.85 * dx
    dt = 0.015               # CFL = U*dt/dx = 0.20 (smooth & fast)

    bdir, sk_bin = compile_sk_fpp_runner(lam_bin, nx, ny, nz)
    brick_base = os.path.join(BRICKS_DIR, "jbc")
    bk_raw = read_two_level_brick_laminate(brick_base)
    bk_sh = _shift_brick_origin(bk_raw, lcg, vcg)
    craft_path = os.path.join(bdir, "craft_jbc.bin")
    write_craft_bin(craft_path, bk_sh, [INACTIVE_FOIL] * 4, demi_off=0.0)

    # ---- Step 0: Rest buoyancy tare (25 steps, U=0) ----
    in_rest = os.path.join(bdir, "in_rest.bin")
    pose_rest = os.path.join(bdir, "pose_rest.csv")
    build_jbc_tank(in_rest, nx, ny, nz, dx, x_min, y_min, z_min, water_depth, dt, L, B, T, F, vcg, eps_sdf, 0.0, 0.0, 0.0, 0.0)
    common_poly = [str(x) for x in (*c_kt, *c_kq10, 1.2)]
    subprocess.run([
        sk_bin, in_rest, craft_path, "25", "0", str(mass_full), str(I44), str(I55), "0.0",
        str(mass_full * G), "0", "-1", "1.0", "999999", "1", "-", pose_rest, "-",
        "0", "0.0", str(px_body), str(py_body), str(pz_body), str(Dp), "0.0", *common_poly
    ], check=True)
    rest_d = read_csv_dict(pose_rest)
    fz_tare = float(np.mean(rest_d["fz_N"][-5:]))
    print(f"JBC rest buoyancy tare: {fz_tare:.1f} N (exact {mass_full * G:.1f} N, err {100*(fz_tare/(mass_full*G)-1):+.2f}%)")

    # ---- Run 1: Bare Towed JBC (Fn=0.142, U=1.179 m/s, 2-DOF heave+pitch, n=0) ----
    print("\n=== Run 1: Bare Towed JBC (Fn=0.142, U=1.179 m/s, FPP off) ===")
    in_calm = os.path.join(bdir, "in_calm.bin")
    pose_bare = os.path.join(bdir, "pose_bare.csv")
    wake_bare_p = os.path.join(bdir, "wake_bare.csv")
    build_jbc_tank(in_calm, nx, ny, nz, dx, x_min, y_min, z_min, water_depth, dt, L, B, T, F, vcg, eps_sdf, U, 0.0, 0.0, 0.0)
    n_calm_steps = 800  # 12.0 s (~2.0 hull flow-throughs for settled R_T)
    subprocess.run([
        sk_bin, in_calm, craft_path, str(n_calm_steps), "20", str(mass_full), str(I44), str(I55), "0.0",
        str(fz_tare), "0", "40", "0.5", "999999", "1", "-", pose_bare, wake_bare_p,
        "0", "0.0", str(px_body), str(py_body), str(pz_body), str(Dp), "0.0", *common_poly
    ], check=True)
    bare_d = read_csv_dict(pose_bare)
    wake_bare = read_csv_dict(wake_bare_p)
    tail_sl = slice(-200, None)
    R_T = float(np.mean(bare_d["fx_hull_N"][tail_sl]))
    VA_nom = float(np.mean(bare_d["u_disk_m_s"][tail_sl]))
    w_nom = 1.0 - VA_nom / U
    sink_bare_mm = float(np.mean(bare_d["heave_m"][tail_sl])) * 1000.0
    trim_bare_deg = float(np.mean(bare_d["pitch_deg"][tail_sl]))
    print(f"  Bare towed JBC: R_T = {R_T:.2f} N, VA_nom = {VA_nom:.3f} m/s (1-w_nom = {1-w_nom:.3f}), "
          f"sink = {sink_bare_mm:+.2f} mm, trim = {trim_bare_deg:+.3f} deg")

    # ---- Run 2: Self-Propelled JBC (MP687 FPP actuator disk + PI RPM governor, T == R_SP) ----
    print("\n=== Run 2: Self-Propelled JBC (MP687 FPP Actuator Disk, PI RPM Governor) ===")
    pose_sp = os.path.join(bdir, "pose_sp.csv")
    wake_sp_p = os.path.join(bdir, "wake_sp.csv")
    # Initial RPM guess for R_T / (1 - t_est) at J~0.20 (KT~0.295)
    n_init = math.sqrt(max(R_T * 1.15, 20.0) / (RHO * (Dp ** 4) * 0.295))
    n_sp_steps = 960  # 14.4 s for rock-steady PI governor convergence & thrust deduction
    subprocess.run([
        sk_bin, in_calm, craft_path, str(n_sp_steps), "20", str(mass_full), str(I44), str(I55), "0.0",
        str(fz_tare), "0", "40", "0.5", "999999", "1", "-", pose_sp, wake_sp_p,
        "1", f"{n_init:.3f}", str(px_body), str(py_body), str(pz_body), str(Dp), "0.0", *common_poly
    ], check=True)
    sp_d = read_csv_dict(pose_sp)
    wake_sp = read_csv_dict(wake_sp_p)
    R_SP = float(np.mean(sp_d["fx_hull_N"][tail_sl]))
    T_SP = float(np.mean(sp_d["T_prop_N"][tail_sl]))
    Q_SP = float(np.mean(sp_d["Q_prop_Nm"][tail_sl]))
    n_SP = float(np.mean(sp_d["n_rps"][tail_sl]))
    VA_SP = float(np.mean(sp_d["VA_m_s"][tail_sl]))
    J_SP = float(np.mean(sp_d["J"][tail_sl]))
    KT_SP = float(np.mean(sp_d["KT"][tail_sl]))
    KQ10_SP = float(np.mean(sp_d["10KQ"][tail_sl]))
    etaO_SP = (J_SP / (2.0 * math.pi)) * (KT_SP / (KQ10_SP / 10.0)) if KQ10_SP > 0 else 0.0
    t_ded = (R_SP - R_T) / max(T_SP, 1e-6)
    w_eff = 1.0 - VA_SP / U
    eta_H = (1.0 - t_ded) / max(1.0 - w_eff, 0.1)
    P_D = 2.0 * math.pi * n_SP * Q_SP
    sink_sp_mm = float(np.mean(sp_d["heave_m"][tail_sl])) * 1000.0
    trim_sp_deg = float(np.mean(sp_d["pitch_deg"][tail_sl]))

    # Measure peak axial prop-wash jet & swirl at x_prop + 1.5*Dp
    wet_m = wake_sp["alpha"] > 0.5
    du_jet = wake_sp["ux"][wet_m] - wake_bare["ux"][wet_m]
    swirl_mag = np.hypot(wake_sp["uy"][wet_m] - wake_bare["uy"][wet_m], wake_sp["uz"][wet_m] - wake_bare["uz"][wet_m])
    peak_jet_excess = float(np.max(du_jet))
    peak_swirl = float(np.max(swirl_mag))

    print(f"  Self-propelled JBC: n_SP = {n_SP:.2f} rps, T = {T_SP:.2f} N vs R_SP = {R_SP:.2f} N (balance {100*(T_SP/R_SP - 1):+.1f}%)")
    print(f"  Thrust deduction t = {t_ded:.3f} (1-t = {1-t_ded:.3f} vs T2015 EFD 0.803)")
    print(f"  Effective wake   w = {w_eff:.3f} (1-w = {1-w_eff:.3f} vs T2015 EFD 0.552)")
    print(f"  Operating point: J = {J_SP:.3f}, KT = {KT_SP:.4f}, 10KQ = {KQ10_SP:.4f}, etaO = {etaO_SP:.3f}, etaH = {eta_H:.3f}, PD = {P_D:.1f} W")
    print(f"  Stern prop wash @ +1.5 Dp: peak axial jet excess = +{peak_jet_excess:.3f} m/s, peak swirl = {peak_swirl:.3f} m/s")

    # ---- Run 3: Free-Running 3-DOF (Surge + Heave + Pitch) Self-Propelled JBC in Head Waves ----
    print("\n=== Run 3: Free-Running 3-DOF Self-Propelled JBC in Regular Head Waves ===")
    lam_w = 1.0 * L  # lambda/L = 1.0 -> 7.0 m head waves
    amp_w = 0.090    # H = 0.18 m (~2.6% L steepness)
    w_kx = 2.0 * math.pi / lam_w
    w_om0 = math.sqrt(G * w_kx * math.tanh(w_kx * water_depth))
    w_ome = w_om0 + w_kx * U
    T_enc = 2.0 * math.pi / w_ome
    n_video_frames = 120
    fps = 24
    steps_total = int(round(5.5 * T_enc / dt))
    steps_cap = int(round(3.5 * T_enc / dt))
    cap_stride = max(1, int(round(steps_cap / n_video_frames)))
    cap_start = max(60, steps_total - cap_stride * n_video_frames)
    steps_run = cap_start + cap_stride * n_video_frames

    in_wave = os.path.join(bdir, "in_wave.bin")
    pose_wave = os.path.join(bdir, "pose_wave.csv")
    eta_wave = os.path.join(bdir, "eta_wave.bin")
    build_jbc_tank(in_wave, nx, ny, nz, dx, x_min, y_min, z_min, water_depth, dt, L, B, T, F, vcg, eps_sdf, U, amp_w, w_kx, w_om0)
    # Use constant FPP RPM (~1.05 * n_SP to compensate head-wave added resistance) with FREE SURGE (dof_mask = 1|4|16 = 21)
    n_wave_rps = n_SP * 1.05
    subprocess.run([
        sk_bin, in_wave, craft_path, str(steps_run), "21", str(mass_full), str(I44), str(I55), f"{w_ome:.6f}",
        str(fz_tare), "80", "160", "0.5", str(cap_start), str(cap_stride), eta_wave, pose_wave, "-",
        "2", f"{n_wave_rps:.3f}", str(px_body), str(py_body), str(pz_body), str(Dp), "0.0", *common_poly
    ], check=True)
    wave_d = read_csv_dict(pose_wave)
    w_tail = slice(len(wave_d["t_s"]) // 2, None)
    heave_amp_cm = 0.5 * float(np.max(wave_d["heave_m"][w_tail]) - np.min(wave_d["heave_m"][w_tail])) * 100.0
    pitch_amp_deg = 0.5 * float(np.max(wave_d["pitch_deg"][w_tail]) - np.min(wave_d["pitch_deg"][w_tail]))
    surge_span_cm = float(np.max(wave_d["surge_m"][w_tail]) - np.min(wave_d["surge_m"][w_tail])) * 100.0
    T_wave_mean = float(np.mean(wave_d["T_prop_N"][w_tail]))
    Fx_wave_mean = float(np.mean(wave_d["fx_hull_N"][w_tail]))
    print(f"  3-DOF Self-Propelled Waves (n={n_wave_rps:.2f} rps, H={2*amp_w:.2f} m, lam=L): "
          f"heave amp={heave_amp_cm:.2f} cm, pitch amp={pitch_amp_deg:.2f} deg, surge span={surge_span_cm:.2f} cm, "
          f"mean T={T_wave_mean:.1f} N vs mean Fx={Fx_wave_mean:.1f} N")

    # ---- Render analysis dashboard PNG ----
    render_analysis_png(args.out_analysis, sp_d, R_T, wake_bare, wake_sp, wave_d, U)

    # ---- Render Metal GPU Raymarched H.264 MP4 Video ----
    if not args.no_video:
        print(f"\n=== Raymarching Self-Propelled JBC Video -> {args.out_mp4} ===")
        rm_bin = compile_mp4_raymarcher()
        eta_all = np.fromfile(eta_wave, dtype=np.float32)
        n_frames = len(eta_all) // (nx * ny)
        eta_all = eta_all[:n_frames * nx * ny].reshape(n_frames, nx, ny)
        # Match pose rows to captured steps (cap_start + k*cap_stride)
        cap_steps = np.array([cap_start + k * cap_stride + 1 for k in range(n_frames)], dtype=np.float64)
        p_steps = wave_d["step"]
        t_f = np.interp(cap_steps, p_steps, wave_d["t_s"])
        surge_f = np.interp(cap_steps, p_steps, wave_d["surge_m"])
        heave_f = np.interp(cap_steps, p_steps, wave_d["heave_m"])
        pitch_f = np.interp(cap_steps, p_steps, wave_d["pitch_deg"])

        # Smoothly embed JBC's 3D VOF wave tank into a wide open-ocean Stokes-2 wave patch so there are zero tank seams!
        i0, i1 = 16, nx - 16
        j0, j1 = 2, ny - 2
        eta_crop = eta_all[:, i0:i1, j0:j1].copy()
        for _ in range(2):
            e = eta_crop
            e[:, 1:-1, 1:-1] = (
                0.25 * e[:, 1:-1, 1:-1]
                + 0.125 * (e[:, :-2, 1:-1] + e[:, 2:, 1:-1] + e[:, 1:-1, :-2] + e[:, 1:-1, 2:])
                + 0.0625 * (e[:, :-2, :-2] + e[:, :-2, 2:] + e[:, 2:, :-2] + e[:, 2:, 2:])
            )
        nx_c, ny_c = eta_crop.shape[1], eta_crop.shape[2]
        x_c = x_min + (i0 + np.arange(nx_c, dtype=np.float64)) * dx
        y_c = y_min + (j0 + np.arange(ny_c, dtype=np.float64)) * dx
        pad_y = max(0, int(round((3.4 * L - 0.5 * ny_c * dx) / dx)))
        pad_x = max(0, int(round(1.5 * L / dx)))
        nx_w, ny_w = nx_c + 2 * pad_x, ny_c + 2 * pad_y
        x_w = (x_c[0] - pad_x * dx) + np.arange(nx_w, dtype=np.float64) * dx
        y_w = (y_c[0] - pad_y * dx) + np.arange(ny_w, dtype=np.float64) * dx

        def _cos_mask(n, b):
            m = np.ones(n, dtype=np.float32)
            bb = min(b, n // 3)
            if bb > 0:
                rmp = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, bb, dtype=np.float32)))
                m[:bb] = rmp; m[-bb:] = rmp[::-1]
            return m

        w_in = _cos_mask(nx_c, 16)[:, None] * _cos_mask(ny_c, 10)[None, :]
        w_out = _cos_mask(nx_w, max(16, nx_w // 7))[:, None] * _cos_mask(ny_w, max(16, ny_w // 7))[None, :]
        eta_wide = np.zeros((n_frames, nx_w, ny_w), dtype=np.float32)
        for k in range(n_frames):
            psi = w_kx * x_w - w_ome * float(t_f[k])
            cp = np.cos(psi)
            eta_inc = (amp_w * cp + 0.5 * w_kx * (amp_w * amp_w) * (2.0 * cp * cp - 1.0)).astype(np.float32)
            fld = np.broadcast_to(eta_inc[:, None], (nx_w, ny_w)).copy()
            sub = fld[pad_x : pad_x + nx_c, pad_y : pad_y + ny_c]
            fld[pad_x : pad_x + nx_c, pad_y : pad_y + ny_c] = w_in * eta_crop[k] + (1.0 - w_in) * sub
            eta_wide[k] = fld * w_out

        # Smooth oblique camera panning from stern-quarter (showing prop wash) around toward bow-quarter!
        frames_meta = []
        cam_dist = 1.42 * L
        el = math.radians(17.0)
        t0_f = float(t_f[0])
        for k in range(n_frames):
            frac = k / max(n_frames - 1, 1)
            az = math.radians(-42.0 - 92.0 * frac)  # stern-quarter -> starboard beam -> bow-quarter
            cx = float(surge_f[k])
            cz = float(vcg + heave_f[k])
            look = [cx + 0.15, 0.0, 0.02]
            eye = [
                look[0] + cam_dist * math.cos(el) * math.cos(az),
                look[1] + cam_dist * math.cos(el) * math.sin(az),
                look[2] + cam_dist * math.sin(el),
            ]
            q = _euler_to_quat(0.0, float(pitch_f[k]), 0.0)
            frames_meta.append({
                "cg": [cx, 0.0, cz],
                "pivot": [lcg, 0.0, vcg],
                "quat": list(q),
                "demi": 0.0,
                "eye": eye,
                "look": look,
                "tan_half_fov": 0.34,
                "world_travel": U * (float(t_f[k]) - t0_f) - cx,
                "ship_L": L,
                "ref_dir": 1.0,
                "show_refs": True,
            })

        wave_cfg = {
            "nx": nx_w, "ny": ny_w,
            "origin_x": float(x_w[0]), "origin_y": float(y_w[0]),
            "dx": dx, "dy": dx,
            "max_amp": float(max(np.max(np.abs(eta_wide)), 0.15)),
            "amp_scale": 1.0,
            "sym_y": False,
            "active": True,
        }
        _pack_raymarch_and_encode(
            rm_bin, brick_base, args.out_mp4, args.out_preview,
            frames_meta, wave_cfg, eta_wide.reshape(-1), dynamic_wave=True,
            width=640, height=360, fps=fps, ssaa=4, bitrate=1800000,
        )

    # ---- Write summary JSON ----
    out = {
        "demo": "self_propelled_jbc_fpp_actuator_disk",
        "solver": "lam_seakeeping (Metal GPU, 176x32x36, dx=90 mm) + in-buffer MSL prop_actuator_disk",
        "vessel": {"name": "Tokyo 2015 JBC", "Lpp_m": L, "B_m": B, "T_m": T, "mass_kg": mass_full, "Fn": 0.142, "U_m_s": U},
        "propeller": {"name": "NMRI MP687 FPP", "Dp_m": Dp, "x_prop_m": 6.9048, "z_prop_m": -0.2875},
        "rest_buoyancy_tare_N": round(fz_tare, 2),
        "run1_bare_towed": {
            "R_T_N": round(R_T, 2),
            "VA_nom_m_s": round(VA_nom, 4),
            "w_nom": round(w_nom, 4),
            "one_minus_w_nom": round(1.0 - w_nom, 4),
            "sinkage_mm": round(sink_bare_mm, 2),
            "trim_deg": round(trim_bare_deg, 3),
        },
        "run2_self_propelled_calm": {
            "R_SP_N": round(R_SP, 2),
            "T_prop_N": round(T_SP, 2),
            "Q_prop_Nm": round(Q_SP, 3),
            "n_SP_rps": round(n_SP, 3),
            "VA_eff_m_s": round(VA_SP, 4),
            "J": round(J_SP, 4),
            "KT": round(KT_SP, 4),
            "10KQ": round(KQ10_SP, 4),
            "eta_O": round(etaO_SP, 4),
            "thrust_deduction_t": round(t_ded, 4),
            "one_minus_t": round(1.0 - t_ded, 4),
            "wake_fraction_w": round(w_eff, 4),
            "one_minus_w": round(1.0 - w_eff, 4),
            "hull_efficiency_eta_H": round(eta_H, 4),
            "delivered_power_W": round(P_D, 2),
            "sinkage_mm": round(sink_sp_mm, 2),
            "trim_deg": round(trim_sp_deg, 3),
            "stern_jet_peak_excess_m_s": round(peak_jet_excess, 4),
            "stern_swirl_peak_m_s": round(peak_swirl, 4),
            "t2015_case1_5a_efd_ref": {"one_minus_t": 0.803, "one_minus_wT": 0.552, "note": "EFD uses SFC tow assist; VOF run is full model self-propulsion (SFC=0)"},
        },
        "run3_free_running_3dof_head_waves": {
            "n_rps": round(n_wave_rps, 3),
            "wave_H_m": round(2.0 * amp_w, 3),
            "wave_lam_over_L": 1.0,
            "heave_amp_cm": round(heave_amp_cm, 2),
            "pitch_amp_deg": round(pitch_amp_deg, 2),
            "surge_span_cm": round(surge_span_cm, 2),
            "mean_T_prop_N": round(T_wave_mean, 2),
            "mean_Fx_hull_N": round(Fx_wave_mean, 2),
            "video_mp4": os.path.relpath(args.out_mp4, ROOT) if not args.no_video else None,
        },
    }
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote {args.out_json}")


if __name__ == "__main__":
    main()
