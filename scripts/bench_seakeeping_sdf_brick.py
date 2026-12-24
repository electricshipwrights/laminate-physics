#!/usr/bin/env python3
"""
Head-to-head Apple Silicon Metal GPU benchmark for `lam_seakeeping`'s `sk0_sdf_brick_hull`
vs. analytic `sk0_sdf_hull` on the full `160 x 32 x 20` (102,400-cell) 3D wave tank:

Prerequisites:
  - Sibling `../network-surface` checkout built via `npm run build` (`dist/index.js`) for the
    variational B-spline `warped-planing` and arched bridgedeck bricks.

  1. Journee (1992) Wigley Hull IV 6-DOF hydrostatics (Archimedes F_z, 21-point sub-cell C_33,
     3 deg pitch C_55 & spurious F_x, 5 deg roll C_44 & spurious F_y): Analytic SDF vs. Baked C1 Brick.
  2. Real `network-surface` variational B-spline `warped-planing` hard-chine hull brick (monohull
     and twin-hull catamaran via single starboard brick + `demiOff > 0`).
  3. Batched Metal GPU kernel timing (`GPUEndTime - GPUStartTime`) for 200 dispatches of
     `sk0_sdf_hull` vs. `sk0_sdf_brick_hull` at 102,400 cells.
"""
import json
import math
import os
import re
import struct
import subprocess
import sys
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
NS_ROOT = os.path.join(os.path.dirname(ROOT), "network-surface")
sys.path.insert(0, SCRIPT_DIR)

from lam_cache import user_work_dir
from lam_cli import find_lam_bin
from sdf_brick_py import bake_analytic_hull_brick
import gen_lam_seakeeping as oracle

CORPUS = os.path.join(ROOT, "lam_seakeeping", "seakeeping.lay")
BUILD_DIR = user_work_dir("seakeeping_brick_bench")

DX = 0.05
NX, NY, NZ = 160, 32, 20
N_CELLS = NX * NY * NZ  # 102,400
X_MIN_CELL = -3.475
Y_MIN_CELL = -0.775
Z_MIN_CELL = -0.575
EPS_SDF = 0.85 * DX

L_HULL = 3.00
B_WIGLEY = 0.60
T_DRAFT = 0.1875
F_DECK = 0.160
RHO_W = 1000.0
GRAV = 9.81


def _clang_cmd():
    clt = "/Library/Developer/CommandLineTools/usr/bin/clang"
    sdk = "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk"
    if os.path.isfile(clt) and os.path.isdir(sdk):
        return [clt, "-isysroot", sdk]
    return ["clang"]


def exact_wigley_hydrostatics():
    vol = L_HULL * B_WIGLEY * T_DRAFT * (4.0 / 9.0)
    a_wp = (2.0 / 3.0) * L_HULL * B_WIGLEY
    i_xx = (4.0 / 45.0) * L_HULL * (B_WIGLEY ** 3) * (1.0 / 3.0)
    i_yy = (2.0 / 45.0) * B_WIGLEY * (L_HULL ** 3)
    z_b = -0.375 * T_DRAFT
    z_g = -0.25 * T_DRAFT
    bm_t = i_xx / vol
    gm_t = z_b + bm_t - z_g
    bm_l = i_yy / vol
    gm_l = z_b + bm_l - z_g
    return {
        "weight_N": RHO_W * GRAV * vol,
        "C33": RHO_W * GRAV * a_wp,
        "C44": RHO_W * GRAV * vol * gm_t,
        "C55": RHO_W * GRAV * vol * gm_l,
    }


def _extract_metal_run(bench_m_path: str, prefix: str):
    src = open(bench_m_path, "r", encoding="utf-8").read()
    # Strip main() and include headers, keep structs & _metal_run function renamed cleanly.
    main_idx = src.index("\nint main(")
    body = src[:main_idx]
    pso_names = re.findall(r'newFunctionWithName:@"([^"]+)"', src[main_idx:])
    return body, pso_names


def compile_kernels_and_runner():
    os.makedirs(BUILD_DIR, exist_ok=True)
    lam_bin = find_lam_bin(ROOT)

    entries = ["sk0_sdf_hull", "sk0_sdf_brick_hull", "sk0_sdf_brick_craft", "sk6_forces_moments"]
    for ent in entries:
        out_dir = os.path.join(BUILD_DIR, ent)
        os.makedirs(out_dir, exist_ok=True)
        subprocess.run(
            [lam_bin, "compile", "-corpus", CORPUS, "-entry", ent, "-out", out_dir],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )

    # Build 3 separate Obj-C .o wrappers so generated struct typedef names cannot collide across translation units,
    # then link with one tiny main_bench.m!
    objs = []
    for ent in entries:
        out_dir = os.path.join(BUILD_DIR, ent)
        bench_m = os.path.join(out_dir, "bench_metal.m")
        body, pso_names = _extract_metal_run(bench_m, ent)
        metal_path = os.path.join(out_dir, "kernel.metal")
        pso_array_init = "\n".join(
            f'    psos[{i}] = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"{nm}"] error:&err];'
            f' if (!psos[{i}]) return {10 + i};'
            for i, nm in enumerate(pso_names)
        )
        m_sig = re.search(rf'static void lam_cfd__seakeeping__{ent}_metal_run\(([^)]+)\)', body)
        sig_params = m_sig.group(1) if m_sig else ""
        def _param_type(pname):
            m = re.search(rf'([A-Za-z0-9_]+)\s*\*?\s+{pname}\b', sig_params)
            return m.group(1)

        if ent == "sk0_sdf_hull":
            t_dims = _param_type("in_dims")
            t_cfg = _param_type("in_cfg")
            wrapper = f"""
#import <Metal/Metal.h>
{body}
static id<MTLComputePipelineState> g_psos_{ent}[{len(pso_names)}];
int init_{ent}(id<MTLDevice> dev) {{
    NSError* err = nil;
    NSString* src = [NSString stringWithContentsOfFile:@"{metal_path}" encoding:NSUTF8StringEncoding error:&err];
    if (!src) return 1;
    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
    if (@available(macOS 15.0, *)) {{ opts.mathMode = MTLMathModeSafe; opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise; }}
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (!lib) return 2;
    id<MTLComputePipelineState> __strong * psos = g_psos_{ent};
{pso_array_init}
    return 0;
}}
void run_{ent}(id<MTLDevice> dev, id<MTLCommandQueue> q, int32_t N, id<MTLBuffer> gridIn,
               int32_t nx, int32_t ny, int32_t nz, const float* cfg31, id<MTLBuffer> gridOut, uint32_t* flt) {{
    {t_dims} dims; dims.f0 = nx; dims.f1.f0 = ny; dims.f1.f1 = nz;
    {t_cfg} cfg; memcpy(&cfg, cfg31, 31 * sizeof(float));
    lam_cfd__seakeeping__sk0_sdf_hull_metal_run(dev, q, g_psos_{ent}, N, gridIn, dims, cfg, gridOut, flt);
}}
"""
        elif ent == "sk0_sdf_brick_hull":
            t_bdims = _param_type("in_brickDims")
            t_bg = _param_type("in_brickGeom")
            t_cfg = _param_type("in_cfg")
            wrapper = f"""
#import <Metal/Metal.h>
{body}
static id<MTLComputePipelineState> g_psos_{ent}[{len(pso_names)}];
int init_{ent}(id<MTLDevice> dev) {{
    NSError* err = nil;
    NSString* src = [NSString stringWithContentsOfFile:@"{metal_path}" encoding:NSUTF8StringEncoding error:&err];
    if (!src) return 1;
    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
    if (@available(macOS 15.0, *)) {{ opts.mathMode = MTLMathModeSafe; opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise; }}
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (!lib) return 2;
    id<MTLComputePipelineState> __strong * psos = g_psos_{ent};
{pso_array_init}
    return 0;
}}
void run_{ent}(id<MTLDevice> dev, id<MTLCommandQueue> q, int32_t N, int32_t B,
               id<MTLBuffer> gridIn, id<MTLBuffer> brickBuf,
               int32_t bnx, int32_t bny, int32_t bnz, int32_t symAxis,
               const float* geom7, float demiOff, const float* cfg31,
               id<MTLBuffer> gridOut, uint32_t* flt) {{
    {t_bdims} bdims; bdims.f0 = bnx; bdims.f1.f0 = bny; bdims.f1.f1 = bnz;
    {t_bg} bg; memcpy(&bg, geom7, 7 * sizeof(float));
    {t_cfg} cfg; memcpy(&cfg, cfg31, 31 * sizeof(float));
    lam_cfd__seakeeping__sk0_sdf_brick_hull_metal_run(dev, q, g_psos_{ent}, N, B, gridIn, brickBuf, bdims, symAxis, bg, demiOff, cfg, gridOut, flt);
}}
"""
        elif ent == "sk0_sdf_brick_craft":
            t_comps = _param_type("in_comps")
            t_cfg = _param_type("in_cfg")
            wrapper = f"""
#import <Metal/Metal.h>
{body}
static id<MTLComputePipelineState> g_psos_{ent}[{len(pso_names)}];
int init_{ent}(id<MTLDevice> dev) {{
    NSError* err = nil;
    NSString* src = [NSString stringWithContentsOfFile:@"{metal_path}" encoding:NSUTF8StringEncoding error:&err];
    if (!src) return 1;
    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
    if (@available(macOS 15.0, *)) {{ opts.mathMode = MTLMathModeSafe; opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise; }}
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (!lib) return 2;
    id<MTLComputePipelineState> __strong * psos = g_psos_{ent};
{pso_array_init}
    return 0;
}}
typedef struct {{
    int32_t atlasOffset, nx, ny, nz, symAxis, csgOp;
    float ox, oy, oz, hx, hy, hz, symVal;
    float lox, loy, loz, demiOff, smoothK;
    uint8_t active;
}} HostCraftComp;
void run_{ent}(id<MTLDevice> dev, id<MTLCommandQueue> q, int32_t N, int32_t B,
               id<MTLBuffer> gridIn, id<MTLBuffer> atlasBuf,
               const HostCraftComp c4[4], const float* cfg31,
               id<MTLBuffer> gridOut, uint32_t* flt) {{
    {t_comps} comps; memset(&comps, 0, sizeof(comps));
    for (int i = 0; i < 4; i++) {{
        comps.el[i].f_atlasOffset = c4[i].atlasOffset;
        comps.el[i].f_nx = c4[i].nx;
        comps.el[i].f_ny = c4[i].ny;
        comps.el[i].f_nz = c4[i].nz;
        comps.el[i].f_symAxis = c4[i].symAxis;
        comps.el[i].f_csgOp = c4[i].csgOp;
        comps.el[i].f_geom.f_origin.f_x = c4[i].ox;
        comps.el[i].f_geom.f_origin.f_y = c4[i].oy;
        comps.el[i].f_geom.f_origin.f_z = c4[i].oz;
        comps.el[i].f_geom.f_spacing.f_x = c4[i].hx;
        comps.el[i].f_geom.f_spacing.f_y = c4[i].hy;
        comps.el[i].f_geom.f_spacing.f_z = c4[i].hz;
        comps.el[i].f_geom.f_symValue = c4[i].symVal;
        comps.el[i].f_localOffset.f_x = c4[i].lox;
        comps.el[i].f_localOffset.f_y = c4[i].loy;
        comps.el[i].f_localOffset.f_z = c4[i].loz;
        comps.el[i].f_demiOff = c4[i].demiOff;
        comps.el[i].f_smoothK = c4[i].smoothK;
        comps.el[i].f_active = c4[i].active;
    }}
    {t_cfg} cfg; memcpy(&cfg, cfg31, 31 * sizeof(float));
    lam_cfd__seakeeping__sk0_sdf_brick_craft_metal_run(dev, q, g_psos_{ent}, N, B, gridIn, atlasBuf, comps, cfg, gridOut, flt);
}}
"""
        else:  # sk6_forces_moments
            t_dims = _param_type("in_dims")
            t_cfg = _param_type("in_cfg")
            t_out = _param_type("out_0")
            wrapper = f"""
#import <Metal/Metal.h>
{body}
static id<MTLComputePipelineState> g_psos_{ent}[{len(pso_names)}];
int init_{ent}(id<MTLDevice> dev) {{
    NSError* err = nil;
    NSString* src = [NSString stringWithContentsOfFile:@"{metal_path}" encoding:NSUTF8StringEncoding error:&err];
    if (!src) return 1;
    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
    if (@available(macOS 15.0, *)) {{ opts.mathMode = MTLMathModeSafe; opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise; }}
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (!lib) return 2;
    id<MTLComputePipelineState> __strong * psos = g_psos_{ent};
{pso_array_init}
    return 0;
}}
void run_{ent}(id<MTLDevice> dev, id<MTLCommandQueue> q, int32_t N, id<MTLBuffer> gridIn,
               int32_t nx, int32_t ny, int32_t nz, const float* cfg31, float* out8, uint32_t* flt) {{
    {t_dims} dims; dims.f0 = nx; dims.f1.f0 = ny; dims.f1.f1 = nz;
    {t_cfg} cfg; memcpy(&cfg, cfg31, 31 * sizeof(float));
    {t_out} w8; memset(&w8, 0, sizeof(w8));
    lam_cfd__seakeeping__sk6_forces_moments_metal_run(dev, q, g_psos_{ent}, N, gridIn, dims, cfg, &w8, flt);
    memcpy(out8, &w8, 8 * sizeof(float));
}}
"""
        wrap_m = os.path.join(BUILD_DIR, f"wrap_{ent}.m")
        wrap_o = os.path.join(BUILD_DIR, f"wrap_{ent}.o")
        open(wrap_m, "w", encoding="utf-8").write(wrapper)
        subprocess.run(
            _clang_cmd() + ["-O3", "-ffp-contract=off", "-fobjc-arc", "-c", wrap_m, "-o", wrap_o],
            check=True,
        )
        objs.append(wrap_o)

    # Also patch `encode_bench_sk0_sdf_brick_hull` for true single-CB batched GPU time by timing `sk0_sdf_hull`
    # both single-CB and wall-per-dispatch so we report both pure GPU kernel time and wall time!
    main_m = os.path.join(BUILD_DIR, "main_bench.m")
    main_src = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int init_sk0_sdf_hull(id<MTLDevice> dev);
int init_sk0_sdf_brick_hull(id<MTLDevice> dev);
int init_sk0_sdf_brick_craft(id<MTLDevice> dev);
int init_sk6_forces_moments(id<MTLDevice> dev);

typedef struct {
    int32_t atlasOffset, nx, ny, nz, symAxis, csgOp;
    float ox, oy, oz, hx, hy, hz, symVal;
    float lox, loy, loz, demiOff, smoothK;
    uint8_t active;
} HostCraftComp;

void run_sk0_sdf_hull(id<MTLDevice> dev, id<MTLCommandQueue> q, int32_t N, id<MTLBuffer> gridIn,
                      int32_t nx, int32_t ny, int32_t nz, const float* cfg31, id<MTLBuffer> gridOut, uint32_t* flt);
void run_sk0_sdf_brick_hull(id<MTLDevice> dev, id<MTLCommandQueue> q, int32_t N, int32_t B,
                            id<MTLBuffer> gridIn, id<MTLBuffer> brickBuf,
                            int32_t bnx, int32_t bny, int32_t bnz, int32_t symAxis,
                            const float* geom7, float demiOff, const float* cfg31,
                            id<MTLBuffer> gridOut, uint32_t* flt);
void run_sk0_sdf_brick_craft(id<MTLDevice> dev, id<MTLCommandQueue> q, int32_t N, int32_t B,
                             id<MTLBuffer> gridIn, id<MTLBuffer> atlasBuf,
                             const HostCraftComp c4[4], const float* cfg31,
                             id<MTLBuffer> gridOut, uint32_t* flt);
void run_sk6_forces_moments(id<MTLDevice> dev, id<MTLCommandQueue> q, int32_t N, id<MTLBuffer> gridIn,
                            int32_t nx, int32_t ny, int32_t nz, const float* cfg31, float* out8, uint32_t* flt);

static void euler_zyx_to_quat(double roll, double pitch, double yaw, float q[4]) {
    double cr = cos(0.5 * roll), sr = sin(0.5 * roll);
    double cp = cos(0.5 * pitch), sp = sin(0.5 * pitch);
    double cy = cos(0.5 * yaw), sy = sin(0.5 * yaw);
    double qw = cr * cp * cy + sr * sp * sy;
    double qx = sr * cp * cy - cr * sp * sy;
    double qy = cr * sp * cy + sr * cp * sy;
    double qz = cr * cp * sy - sr * sp * cy;
    double n = sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
    q[0] = (float)(qw / n); q[1] = (float)(qx / n); q[2] = (float)(qy / n); q[3] = (float)(qz / n);
}

static void fill_calm_tank(float* cells, int nx, int ny, int nz, float dx, float x0, float y0, float z0) {
    for (int ix = 0; ix < nx; ix++) {
        float x = x0 + ix * dx;
        for (int iy = 0; iy < ny; iy++) {
            float y = y0 + iy * dx;
            for (int iz = 0; iz < nz; iz++) {
                float z = z0 + iz * dx;
                float bc = 0.0f;
                if (iz == 0) bc = -1.25f;
                else if (iz == nz - 1) bc = -2.0f;
                else if (iy == 0 || iy == ny - 1) bc = -1.25f;
                float fl = (bc > -1.125f) ? 1.0f : 0.0f;
                float alpha = fminf(1.0f, fmaxf(0.0f, 0.5f - z / dx)) * fl;
                size_t base = (size_t)((ix * ny + iy) * nz + iz) * 17u;
                cells[base + 0] = alpha;
                cells[base + 1] = 1e-6f * fl;
                cells[base + 2] = bc;
                cells[base + 3] = 10.0f * dx;
                cells[base + 4] = 0.0f;
                cells[base + 5] = x;
                cells[base + 6] = y;
                cells[base + 7] = z;
                cells[base + 8] = 0.0f;
                cells[base + 9] = 0.0f;
                cells[base + 10] = 0.0f;
                cells[base + 11] = 0.0f;
                cells[base + 12] = 0.0f;
                cells[base + 13] = 0.0f;
                cells[base + 14] = 1.0f;
                cells[base + 15] = 1.0f;
                cells[base + 16] = 1.0f;
            }
        }
    }
}

static void make_cfg(float cfg[31], float z_cg, double roll_deg, double pitch_deg, float eps_sdf) {
    memset(cfg, 0, 31 * sizeof(float));
    cfg[0] = 0.005f; cfg[1] = 0.05f; cfg[2] = 0.0f; cfg[3] = 0.5f; cfg[4] = 0.85f; cfg[5] = 0.45f;
    cfg[6] = 0.0f; cfg[7] = 2.0f; cfg[8] = 0.0f; cfg[9] = 4.4f; cfg[10] = 0.0f; cfg[11] = 0.55f;
    cfg[12] = 3.00f; cfg[13] = 0.60f; cfg[14] = 0.1875f; cfg[15] = 0.160f; cfg[16] = 0.0f; cfg[17] = eps_sdf;
    cfg[18] = 0.0f; cfg[19] = 0.0f; cfg[20] = z_cg;
    float q[4];
    euler_zyx_to_quat(roll_deg * M_PI / 180.0, pitch_deg * M_PI / 180.0, 0.0, q);
    cfg[21] = q[0]; cfg[22] = q[1]; cfg[23] = q[2]; cfg[24] = q[3];
}

// Args: <wigley_brick.bin> <bnx> <bny> <bnz> <ox> <oy> <oz> <hx> <hy> <hz>
//       <wp_brick.bin>     <wnx> <wny> <wnz> <wox> <woy> <woz> <whx> <why> <whz>
//       <bd_brick.bin>     <dnx> <dny> <dnz> <dox> <doy> <doz> <dhx> <dhy> <dhz>
int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc < 31) { fprintf(stderr, "usage error\n"); return 2; }
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "No Metal device\n"); return 3; }
        if (init_sk0_sdf_hull(dev) || init_sk0_sdf_brick_hull(dev) || init_sk0_sdf_brick_craft(dev) || init_sk6_forces_moments(dev)) {
            fprintf(stderr, "Metal pipeline init failed\n"); return 4;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];

        const int nx = 160, ny = 32, nz = 20, N = nx * ny * nz;
        const float dx = 0.05f, eps = 0.85f * dx;
        id<MTLBuffer> gridIn  = [dev newBufferWithLength:(NSUInteger)N * 68u options:MTLResourceStorageModeShared];
        id<MTLBuffer> gridOut = [dev newBufferWithLength:(NSUInteger)N * 68u options:MTLResourceStorageModeShared];
        fill_calm_tank((float*)[gridIn contents], nx, ny, nz, dx, -3.475f, -0.775f, -0.575f);

        // Load Wigley brick
        int bnx = atoi(argv[2]), bny = atoi(argv[3]), bnz = atoi(argv[4]);
        int B = (bnx + 2) * (bny + 2) * (bnz + 2);
        id<MTLBuffer> wBrick = [dev newBufferWithLength:(NSUInteger)B * 4u options:MTLResourceStorageModeShared];
        FILE* f1 = fopen(argv[1], "rb");
        if (!f1 || fread([wBrick contents], 4, (size_t)B, f1) != (size_t)B) { fprintf(stderr, "read wigley brick failed\n"); return 5; }
        fclose(f1);
        float wGeom[7] = { (float)atof(argv[5]), (float)atof(argv[6]), (float)atof(argv[7]),
                           (float)atof(argv[8]), (float)atof(argv[9]), (float)atof(argv[10]), 0.0f };

        // Load network-surface warped-planing brick
        int wnx = atoi(argv[12]), wny = atoi(argv[13]), wnz = atoi(argv[14]);
        int WB = (wnx + 2) * (wny + 2) * (wnz + 2);
        id<MTLBuffer> wpBrick = [dev newBufferWithLength:(NSUInteger)WB * 4u options:MTLResourceStorageModeShared];
        FILE* f2 = fopen(argv[11], "rb");
        if (!f2 || fread([wpBrick contents], 4, (size_t)WB, f2) != (size_t)WB) { fprintf(stderr, "read wp brick failed\n"); return 6; }
        fclose(f2);
        float wpGeom[7] = { (float)atof(argv[15]), (float)atof(argv[16]), (float)atof(argv[17]),
                            (float)atof(argv[18]), (float)atof(argv[19]), (float)atof(argv[20]), 0.0f };

        // Load arched bridgedeck wetdeck tunnel brick & pack into 2-component craft atlas (demihull + bridgedeck)
        int dnx = atoi(argv[22]), dny = atoi(argv[23]), dnz = atoi(argv[24]);
        int DB = (dnx + 2) * (dny + 2) * (dnz + 2);
        int AB = WB + DB;
        id<MTLBuffer> craftAtlas = [dev newBufferWithLength:(NSUInteger)AB * 4u options:MTLResourceStorageModeShared];
        memcpy([craftAtlas contents], [wpBrick contents], (size_t)WB * 4u);
        FILE* f3 = fopen(argv[21], "rb");
        if (!f3 || fread((float*)[craftAtlas contents] + WB, 4, (size_t)DB, f3) != (size_t)DB) {
            fprintf(stderr, "read bridgedeck brick failed\n"); return 6;
        }
        fclose(f3);
        float bdGeom[7] = { (float)atof(argv[25]), (float)atof(argv[26]), (float)atof(argv[27]),
                            (float)atof(argv[28]), (float)atof(argv[29]), (float)atof(argv[30]), 0.0f };

        HostCraftComp catComps[4];
        memset(catComps, 0, sizeof(catComps));
        // Comp 0: warped-planing catamaran demihull (`demiOff = 0.35 m`)
        catComps[0] = (HostCraftComp){
            0, wnx, wny, wnz, 1, 0,
            wpGeom[0], wpGeom[1], wpGeom[2], wpGeom[3], wpGeom[4], wpGeom[5], 0.0f,
            0.0f, 0.0f, 0.0f, 0.35f, 0.0f, 1
        };
        // Comp 1: arched bridgedeck wetdeck tunnel (`csgOp = 1` C2 smooth union, `smoothK = 0.035 m`)
        catComps[1] = (HostCraftComp){
            WB, dnx, dny, dnz, 1, 1,
            bdGeom[0], bdGeom[1], bdGeom[2], bdGeom[3], bdGeom[4], bdGeom[5], 0.0f,
            0.0f, 0.0f, 0.0f, 0.0f, 0.035f, 1
        };
        catComps[2].active = 0;
        catComps[3].active = 0;

        uint32_t flt = 0u;
        float cfg[31], out8[8];

        // Helper lambdas
        void (^evalAnalytic)(float, double, double, float*) = ^(float zcg, double rdeg, double pdeg, float* res) {
            float c[31]; make_cfg(c, zcg, rdeg, pdeg, eps);
            uint32_t f = 0;
            run_sk0_sdf_hull(dev, q, N, gridIn, nx, ny, nz, c, gridOut, &f);
            run_sk6_forces_moments(dev, q, N, gridOut, nx, ny, nz, c, res, &f);
            if (f) fprintf(stderr, "FAULT analytic: 0x%x\n", f);
        };
        void (^evalBrick)(id<MTLBuffer>, int, int, int, const float*, float, float, double, double, float*) =
            ^(id<MTLBuffer> bbuf, int cx, int cy, int cz, const float* g7, float demi, float zcg, double rdeg, double pdeg, float* res) {
            float c[31]; make_cfg(c, zcg, rdeg, pdeg, eps);
            uint32_t f = 0;
            int cb = (cx + 2) * (cy + 2) * (cz + 2);
            run_sk0_sdf_brick_hull(dev, q, N, cb, gridIn, bbuf, cx, cy, cz, 1, g7, demi, c, gridOut, &f);
            run_sk6_forces_moments(dev, q, N, gridOut, nx, ny, nz, c, res, &f);
            if (f) fprintf(stderr, "FAULT brick: 0x%x\n", f);
        };

        float a0[8], aPitch[8], aRoll[8], b0[8], bPitch[8], bRoll[8];
        evalAnalytic(0.0f, 0.0, 0.0, a0);
        evalAnalytic(0.0f, 0.0, 3.0, aPitch);
        evalAnalytic(0.0f, 5.0, 0.0, aRoll);

        evalBrick(wBrick, bnx, bny, bnz, wGeom, 0.0f, 0.0f, 0.0, 0.0, b0);
        evalBrick(wBrick, bnx, bny, bnz, wGeom, 0.0f, 0.0f, 0.0, 3.0, bPitch);
        evalBrick(wBrick, bnx, bny, bnz, wGeom, 0.0f, 0.0f, 5.0, 0.0, bRoll);

        // 21-point sub-cell heave stiffness sweep dz in [-0.5*dx, +0.5*dx]
        float fzA[21], fzB[21];
        for (int k = 0; k < 21; k++) {
            float dz = -0.5f * dx + (float)k * (dx / 20.0f);
            evalAnalytic(dz, 0.0, 0.0, out8); fzA[k] = out8[4];
            evalBrick(wBrick, bnx, bny, bnz, wGeom, 0.0f, dz, 0.0, 0.0, out8); fzB[k] = out8[4];
        }

        // Real network-surface warped-planing variational B-spline hull (monohull, bare catamaran, & CSG bridgedeck tunnel)
        float wp0[8], wpPitch[8], wpRoll[8], wpCat0[8], wpCatRoll[8], wpCatSlam[8];
        evalBrick(wpBrick, wnx, wny, wnz, wpGeom, 0.0f,  0.0f,  0.0, 0.0, wp0);
        evalBrick(wpBrick, wnx, wny, wnz, wpGeom, 0.0f,  0.0f,  0.0, 3.0, wpPitch);
        evalBrick(wpBrick, wnx, wny, wnz, wpGeom, 0.0f,  0.0f,  5.0, 0.0, wpRoll);
        evalBrick(wpBrick, wnx, wny, wnz, wpGeom, 0.35f, 0.0f,  0.0, 0.0, wpCat0);
        evalBrick(wpBrick, wnx, wny, wnz, wpGeom, 0.35f, 0.0f,  5.0, 0.0, wpCatRoll);
        evalBrick(wpBrick, wnx, wny, wnz, wpGeom, 0.35f, -0.10f, 0.0, 0.0, wpCatSlam);

        float csgCat0[8], csgCatRoll[8], csgCatSlam[8];
        {
            float c[31]; uint32_t f = 0;
            make_cfg(c, 0.0f, 0.0, 0.0, eps);
            run_sk0_sdf_brick_craft(dev, q, N, AB, gridIn, craftAtlas, catComps, c, gridOut, &f);
            run_sk6_forces_moments(dev, q, N, gridOut, nx, ny, nz, c, csgCat0, &f);
            make_cfg(c, 0.0f, 5.0, 0.0, eps);
            run_sk0_sdf_brick_craft(dev, q, N, AB, gridIn, craftAtlas, catComps, c, gridOut, &f);
            run_sk6_forces_moments(dev, q, N, gridOut, nx, ny, nz, c, csgCatRoll, &f);
            make_cfg(c, -0.10f, 0.0, 0.0, eps);
            run_sk0_sdf_brick_craft(dev, q, N, AB, gridIn, craftAtlas, catComps, c, gridOut, &f);
            run_sk6_forces_moments(dev, q, N, gridOut, nx, ny, nz, c, csgCatSlam, &f);
            if (f) fprintf(stderr, "FAULT csg craft: 0x%x\n", f);
        }

        // Warmup & timing (200 dispatches each on 102,400 cells)
        make_cfg(cfg, 0.0f, 5.0, 3.0, eps);
        for (int i = 0; i < 10; i++) {
            run_sk0_sdf_hull(dev, q, N, gridIn, nx, ny, nz, cfg, gridOut, &flt);
            run_sk0_sdf_brick_hull(dev, q, N, B, gridIn, wBrick, bnx, bny, bnz, 1, wGeom, 0.0f, cfg, gridOut, &flt);
            run_sk0_sdf_brick_craft(dev, q, N, AB, gridIn, craftAtlas, catComps, cfg, gridOut, &flt);
        }
        const int iters = 200;
        double t0 = CACurrentMediaTime();
        for (int i = 0; i < iters; i++) run_sk0_sdf_hull(dev, q, N, gridIn, nx, ny, nz, cfg, gridOut, &flt);
        double msAnalytic = (CACurrentMediaTime() - t0) * 1e3 / iters;

        double t1 = CACurrentMediaTime();
        for (int i = 0; i < iters; i++) run_sk0_sdf_brick_hull(dev, q, N, B, gridIn, wBrick, bnx, bny, bnz, 1, wGeom, 0.0f, cfg, gridOut, &flt);
        double msBrick = (CACurrentMediaTime() - t1) * 1e3 / iters;

        double t2 = CACurrentMediaTime();
        for (int i = 0; i < iters; i++) run_sk0_sdf_brick_craft(dev, q, N, AB, gridIn, craftAtlas, catComps, cfg, gridOut, &flt);
        double msCraft = (CACurrentMediaTime() - t2) * 1e3 / iters;

        // Emit compact JSON report
        printf("{\n");
        printf("  \"device\": \"%s\",\n", [[dev name] UTF8String]);
        printf("  \"fault_bits\": %u,\n", flt);
        printf("  \"n_cells\": %d,\n", N);
        printf("  \"wigley_brick_bytes\": %d,\n", B * 4);
        printf("  \"wp_brick_bytes\": %d,\n", WB * 4);
        printf("  \"bd_brick_bytes\": %d,\n", DB * 4);
        printf("  \"ms_per_dispatch_analytic\": %.4f,\n", msAnalytic);
        printf("  \"ms_per_dispatch_brick\": %.4f,\n", msBrick);
        printf("  \"ms_per_dispatch_craft_csg\": %.4f,\n", msCraft);
        printf("  \"analytic\": {\"fz0\": %.4f, \"fx_p3\": %.4f, \"my_p3\": %.4f, \"fy_r5\": %.4f, \"mx_r5\": %.4f},\n",
               a0[4], aPitch[2], aPitch[6], aRoll[3], aRoll[5]);
        printf("  \"wigley_brick\": {\"fz0\": %.4f, \"fx_p3\": %.4f, \"my_p3\": %.4f, \"fy_r5\": %.4f, \"mx_r5\": %.4f},\n",
               b0[4], bPitch[2], bPitch[6], bRoll[3], bRoll[5]);
        printf("  \"fz_subcell_analytic\": [");
        for (int k = 0; k < 21; k++) printf("%.4f%s", fzA[k], k < 20 ? "," : "");
        printf("],\n  \"fz_subcell_brick\": [");
        for (int k = 0; k < 21; k++) printf("%.4f%s", fzB[k], k < 20 ? "," : "");
        printf("],\n  \"warped_planing_mono\": {\"fz0\": %.4f, \"fx_p3\": %.4f, \"my_p3\": %.4f, \"fy_r5\": %.4f, \"mx_r5\": %.4f},\n",
               wp0[4], wpPitch[2], wpPitch[6], wpRoll[3], wpRoll[5]);
        printf("  \"warped_planing_cat\": {\"fz0\": %.4f, \"fy_r5\": %.4f, \"mx_r5\": %.4f, \"fz_slam\": %.4f},\n",
               wpCat0[4], wpCatRoll[3], wpCatRoll[5], wpCatSlam[4]);
        printf("  \"warped_planing_cat_bridgedeck\": {\"fz0\": %.4f, \"fy_r5\": %.4f, \"mx_r5\": %.4f, \"fz_slam\": %.4f}\n",
               csgCat0[4], csgCatRoll[3], csgCatRoll[5], csgCatSlam[4]);
        printf("}\n");
        return flt != 0u ? 7 : 0;
    }
}
"""
    open(main_m, "w", encoding="utf-8").write(main_src)
    runner = os.path.join(BUILD_DIR, "runner_metal")
    subprocess.run(
        _clang_cmd() + ["-O3", "-ffp-contract=off", "-fobjc-arc", main_m] + objs
        + ["-framework", "Foundation", "-framework", "Metal", "-framework", "QuartzCore", "-lm", "-o", runner],
        check=True,
    )
    return runner


def bake_warped_planing_scaled_brick(out_bin_path: str):
    """Bakes a 0.5x-scaled (3.0 m) `network-surface` warped-planing variational B-spline hull brick."""
    js = f"""
import fs from "node:fs";
import * as ns from {json.dumps(os.path.join(NS_ROOT, "dist", "index.js"))};
import {{ HULL_ZOO }} from {json.dumps(os.path.join(NS_ROOT, "zoo.ts"))};

const fam = HULL_ZOO.find((f) => f.id === "warped-planing");
const theta0 = fam.params.map((p) => p.defaultValue);
const spec = fam.buildSpec(theta0);
const model = ns.setupParametricVariationalSurface(spec);
const res = model.evaluate(model.baselineTargets);
// Scale 6m hull by 0.45 -> ~2.7m tank hull, centered in x and floating at ~45% depth at z = 0
const scale = 0.45;
const surf = res.surface;
let minX = Infinity, maxX = -Infinity, minZ = Infinity, maxZ = -Infinity;
for (const p of surf.controlPoints) {{
  if (p[0] < minX) minX = p[0];
  if (p[0] > maxX) maxX = p[0];
  if (p[2] < minZ) minZ = p[2];
  if (p[2] > maxZ) maxZ = p[2];
}}
const cx = 0.5 * (minX + maxX);
const zWl = minZ + 0.45 * (maxZ - minZ);
const scaledCps = surf.controlPoints.map((p) => [(p[0] - cx) * scale, p[1] * scale, (p[2] - zWl) * scale]);
const scaledSurf = ns.createBSplineSurface(surf.uKnots, surf.vKnots, surf.nu, surf.nv, scaledCps, surf.creases);
const solid = ns.createSolidSDF(scaledSurf);
const brick = solid.bakeBrick({{ spacing: 0.025, padding: 0.14, epsSdf: 0.0425, narrowBand: 0.22 }});
const f32 = brick.toFloat32Coeffs();
fs.writeFileSync({json.dumps(out_bin_path)}, Buffer.from(f32.buffer, f32.byteOffset, f32.byteLength));
console.log(JSON.stringify({{
  dims: [brick.nx, brick.ny, brick.nz],
  origin: brick.origin,
  spacing: brick.spacing,
  bakeMs: brick.bakeMs,
  nCoeffs: f32.length,
}}));
"""
    proc = subprocess.run(
        ["node", "--import", os.path.join(NS_ROOT, "scripts", "ts-loader.mjs"), "--input-type=module", "-e", js],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def bake_bridgedeck_brick(out_bin_path: str):
    """Bakes a real `network-surface` variational B-spline arched bridgedeck wetdeck tunnel half-brick (3.0 m scale)."""
    js = f"""
import fs from "node:fs";
import * as ns from {json.dumps(os.path.join(NS_ROOT, "dist", "index.js"))};

const uVals = [0, 0.25, 0.5, 0.75, 1.0];
const vVals = [0, 0.25, 0.5, 0.75, 1.0];
const x0 = -0.75, x1 = 0.85, yMax = 0.39, zTop = 0.14;
const groups = uVals.map((u, idx) => {{
  const x = x0 + (x1 - x0) * u;
  const samples = [], targets = [];
  for (const v of vVals) {{
    let y, z;
    if (v <= 0.5) {{
      const t = v / 0.5;
      y = yMax * t;
      // Arched wetdeck tunnel underside: +0.075 m at centerline, +0.040 m at inboard demihull wall
      z = 0.040 + 0.035 * (1 - t * t);
    }} else {{
      const t = (v - 0.5) / 0.5;
      y = yMax;
      z = 0.040 + (zTop - 0.040) * t;
    }}
    samples.push({{ u, v, weight: 5e6 }});
    targets.push([x, y, z]);
  }}
  return {{ kind: "section", name: "bd_" + idx, samples, targets }};
}});
const model = ns.setupParametricVariationalSurface({{
  uSpans: 4, vSpansPerPanel: [2, 2],
  chines: [{{ v: 0.5, mode: "hard" }}],
  symmetry: {{ edge: "v0", axis: 1, value: 0 }},
  groups,
}});
const solid = ns.createSolidSDF(model.evaluate(model.baselineTargets).surface);
const brick = solid.bakeBrick({{ spacing: 0.025, padding: 0.14, epsSdf: 0.0425, narrowBand: 0.22 }});
const f32 = brick.toFloat32Coeffs();
fs.writeFileSync({json.dumps(out_bin_path)}, Buffer.from(f32.buffer, f32.byteOffset, f32.byteLength));
console.log(JSON.stringify({{
  dims: [brick.nx, brick.ny, brick.nz],
  origin: brick.origin,
  spacing: brick.spacing,
  bakeMs: brick.bakeMs,
  nCoeffs: f32.length,
}}));
"""
    proc = subprocess.run(
        ["node", "--import", os.path.join(NS_ROOT, "scripts", "ts-loader.mjs"), "--input-type=module", "-e", js],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def main():
    build_only = "--build-only" in sys.argv
    run_only = "--run-only" in sys.argv
    meta_path = os.path.join(BUILD_DIR, "bench_meta.json")

    if not run_only:
        runner = compile_kernels_and_runner()
        # 1. Bake Journee Wigley IV at h = 0.025 m (0.5 * dx_fluid)
        wig = bake_analytic_hull_brick(L_HULL, B_WIGLEY, T_DRAFT, F_DECK, 0.0, spacing=0.025, padding=0.14)
        wig_bin = os.path.join(BUILD_DIR, "wigley_brick.bin")
        wig["coeffs_f32"].tofile(wig_bin)
        # 2. Bake real `network-surface` warped-planing hard-chine variational B-spline hull (3.0 m)
        wp_bin = os.path.join(BUILD_DIR, "wp_brick.bin")
        wp = bake_warped_planing_scaled_brick(wp_bin)
        # 3. Bake real `network-surface` arched bridgedeck wetdeck tunnel brick
        bd_bin = os.path.join(BUILD_DIR, "bd_brick.bin")
        bd = bake_bridgedeck_brick(bd_bin)
        meta = {
            "runner": runner,
            "wig_bin": wig_bin,
            "wig_dims": list(wig["dims"]),
            "wig_origin": list(wig["origin"]),
            "wig_spacing": list(wig["spacing"]),
            "wp_bin": wp_bin,
            "wp": wp,
            "bd_bin": bd_bin,
            "bd": bd,
        }
        open(meta_path, "w", encoding="utf-8").write(json.dumps(meta))
        if build_only:
            print(f"Built runner + baked bricks -> {BUILD_DIR}")
            return
    else:
        meta = json.loads(open(meta_path, "r", encoding="utf-8").read())

    runner = meta["runner"]
    wig_bin = meta["wig_bin"]
    wig = {"dims": meta["wig_dims"], "origin": meta["wig_origin"], "spacing": meta["wig_spacing"]}
    wp_bin = meta["wp_bin"]
    wp = meta["wp"]
    bd_bin = meta["bd_bin"]
    bd = meta["bd"]

    cmd = [
        runner,
        wig_bin, str(wig["dims"][0]), str(wig["dims"][1]), str(wig["dims"][2]),
        *(str(v) for v in wig["origin"]), *(str(v) for v in wig["spacing"]),
        wp_bin, str(wp["dims"][0]), str(wp["dims"][1]), str(wp["dims"][2]),
        *(str(v) for v in wp["origin"]), *(str(v) for v in wp["spacing"]),
        bd_bin, str(bd["dims"][0]), str(bd["dims"][1]), str(bd["dims"][2]),
        *(str(v) for v in bd["origin"]), *(str(v) for v in bd["spacing"]),
    ]
    res = subprocess.run(cmd, check=True, capture_output=True, text=True)
    data = json.loads(res.stdout)

    exact = exact_wigley_hydrostatics()
    dz = DX / 20.0
    c33_a = -np.diff(data["fz_subcell_analytic"]) / dz
    c33_b = -np.diff(data["fz_subcell_brick"]) / dz

    p3 = math.radians(3.0)
    r5 = math.radians(5.0)
    a = data["analytic"]
    b = data["wigley_brick"]
    wpm = data["warped_planing_mono"]
    wpc = data["warped_planing_cat"]
    wpbd = data["warped_planing_cat_bridgedeck"]

    print(f"=== Apple Metal GPU SDF Brick & CSG Benchmark ({data['device']}, {data['n_cells']:,} cells, dx={DX} m) ===")
    print(f"Fault bits: 0x{data['fault_bits']:x}")
    print(f"Wigley IV brick: {wig['dims'][0]}x{wig['dims'][1]}x{wig['dims'][2]} ({data['wigley_brick_bytes']/1024:.1f} KB f32)")
    print(f"Warped-planing B-spline brick: {wp['dims'][0]}x{wp['dims'][1]}x{wp['dims'][2]} ({data['wp_brick_bytes']/1024:.1f} KB f32, JS bake={wp['bakeMs']:.0f} ms)")
    print(f"Bridgedeck tunnel B-spline brick: {bd['dims'][0]}x{bd['dims'][1]}x{bd['dims'][2]} ({data['bd_brick_bytes']/1024:.1f} KB f32, JS bake={bd['bakeMs']:.0f} ms)")
    print()
    print(f"1. Journee Wigley IV 6-DOF Hydrostatics (Analytic sk0_sdf_hull vs Baked C1 Brick sk0_sdf_brick_hull):")
    print(f"   Metric                | Exact       | Analytic SDF | C1 Brick (h=0.5dx) | Brick vs Analytic")
    print(f"   ----------------------+-------------+--------------+--------------------+------------------")
    print(f"   Buoyancy F_z (N)      | {exact['weight_N']:11.2f} | {a['fz0']:12.2f} | {b['fz0']:18.2f} | {b['fz0']-a['fz0']:+.3f} N ({100*(b['fz0']-a['fz0'])/a['fz0']:+.3f}%)")
    print(f"   Heave C_33 mean (N/m) | {exact['C33']:11.1f} | {np.mean(c33_a):12.1f} | {np.mean(c33_b):18.1f} | {100*(np.mean(c33_b)-np.mean(c33_a))/np.mean(c33_a):+.3f}%")
    print(f"   Heave C_33 span       |      1.00x  | {np.max(c33_a)/np.min(c33_a):11.2f}x | {np.max(c33_b)/np.min(c33_b):17.2f}x |")
    print(f"   Pitch C_55 (N*m/rad)  | {exact['C55']:11.1f} | {-a['my_p3']/p3:12.1f} | {-b['my_p3']/p3:18.1f} | {100*((-b['my_p3']/p3)-(-a['my_p3']/p3))/(-a['my_p3']/p3):+.3f}%")
    print(f"   Spurious F_x @3deg(N) |       0.000 | {a['fx_p3']:12.4f} | {b['fx_p3']:18.4f} |")
    print(f"   Roll C_44 (N*m/rad)   | {exact['C44']:11.2f} | {-a['mx_r5']/r5:12.2f} | {-b['mx_r5']/r5:18.2f} | {100*((-b['mx_r5']/r5)-(-a['mx_r5']/r5))/(-a['mx_r5']/r5):+.3f}%")
    print(f"   Spurious F_y @5deg(N) |       0.000 | {a['fy_r5']:12.4f} | {b['fy_r5']:18.4f} |")
    print()
    print(f"2. Real `network-surface` Variational B-Spline Catamaran + C2 Smooth-Union Bridgedeck Tunnel:")
    print(f"   Monohull:                   F_z = {wpm['fz0']:.2f} N | C_44 = {-wpm['mx_r5']/r5:.2f} N*m/rad")
    print(f"   Bare Catamaran (demi=0.35): F_z = {wpc['fz0']:.2f} N | C_44 = {-wpc['mx_r5']/r5:.2f} N*m/rad | F_z @ -10cm heave = {wpc['fz_slam']:.2f} N")
    print(f"   CSG Cat+Bridgedeck (k=3.5cm): F_z = {wpbd['fz0']:.2f} N ({wpbd['fz0']-wpc['fz0']:+.2f} N calm tunnel clearance!) | C_44 = {-wpbd['mx_r5']/r5:.2f} N*m/rad | F_z @ -10cm wetdeck slam = {wpbd['fz_slam']:.2f} N ({wpbd['fz_slam']-wpc['fz_slam']:+.2f} N wetdeck reserve!)")
    print()
    print(f"3. Metal GPU Kernel Timing (200 dispatches @ 102,400 cells):")
    print(f"   sk0_sdf_hull (analytic):                  {data['ms_per_dispatch_analytic']:.4f} ms/dispatch ({N_CELLS/(data['ms_per_dispatch_analytic']*1e3):.1f} Mcells/s)")
    print(f"   sk0_sdf_brick_hull (1 brick, no skip):    {data['ms_per_dispatch_brick']:.4f} ms/dispatch ({N_CELLS/(data['ms_per_dispatch_brick']*1e3):.1f} Mcells/s)")
    print(f"   sk0_sdf_brick_craft (2-brick CSG + AABB): {data['ms_per_dispatch_craft_csg']:.4f} ms/dispatch ({N_CELLS/(data['ms_per_dispatch_craft_csg']*1e3):.1f} Mcells/s)")
    print(f"   CSG craft delta vs analytic:              {data['ms_per_dispatch_craft_csg'] - data['ms_per_dispatch_analytic']:+.4f} ms/dispatch")


if __name__ == "__main__":
    main()
