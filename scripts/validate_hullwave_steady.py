#!/usr/bin/env python3
"""
Milestone 4 Direct Steady Nonlinear Wave Drag Solver & Kajitani (1983) Benchmark (`lam_hullwave`).

Compiles all 10 F32 Apple Metal GPU kernels from `hullwave.lay`, `hullwave_rk4.lay`, and
`hullwave_steady.lay` into a single persistent in-process Metal shared library
(`libhw_steady_metal.dylib`) implementing HullWave's flat-tank Kelvin-preconditioned
Anderson acceleration (`steady!`) 100% GPU-resident with zero triangles and zero sparse LU.

Validation tests:
  - Test 4.1: Exact flat-tank GPU Kelvin preconditioner identity check (`||P(J v) - v|| / ||v||`)
  - Test 4.2: Free heave+pitch Wigley (Fn = 0.30, 40 mm) direct steady equilibrium vs RK4 & HullWave
  - Test 4.3: All 6 Kajitani (1983) captive Wigley speeds (Fn = 0.250..0.408) at 40 mm (180k) & 25 mm (551k)
"""
from __future__ import annotations

import argparse
import ctypes
import math
import os
import subprocess
import sys
import time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from lam_cli import find_lam_bin
from lam_sim import _clang_cmd
from validate_hullwave_m1 import (
    bake_wigley_brick,
    pack_brick_meta,
    sigma_nodes_stretched,
    stretched_nodes,
)
from validate_hullwave_rk4 import (
    GRAV,
    RHO,
    _make_kernel_unit_m,
    bake_dummy_far_brick,
    build_hstencil,
    build_hullwave_wigley_grid,
    build_wsig,
    relaxation_coeff,
)


DRIVER_STEADY_M = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern int k_asm_init(void*);
extern int k_asm_run(void*, void*, const int32_t*, void**, const double*, double*);
extern int k_mg_init(void*);
extern int k_mg_run(void*, void*, const int32_t*, void**, const double*, double*);
extern int k_sol_init(void*);
extern int k_sol_run(void*, void*, const int32_t*, void**, const double*, double*);
extern int k_wp_init(void*);
extern int k_wp_run(void*, void*, const int32_t*, void**, const double*, double*);
extern int k_rhs_init(void*);
extern int k_rhs_run(void*, void*, const int32_t*, void**, const double*, double*);
extern int k_fs_init(void*);
extern int k_fs_run(void*, void*, const int32_t*, void**, const double*, double*);
extern int k_frc_init(void*);
extern int k_frc_run(void*, void*, const int32_t*, void**, const double*, double*);
extern int k_sres_init(void*);
extern int k_sres_run(void*, void*, const int32_t*, void**, const double*, double*);
extern int k_kelv_init(void*);
extern int k_kelv_run(void*, void*, const int32_t*, void**, const double*, double*);
extern int k_wpf_init(void*);
extern int k_wpf_run(void*, void*, const int32_t*, void**, const double*, double*);

static id<MTLDevice> g_dev = nil;
static id<MTLCommandQueue> g_queue = nil;
static int g_inited = 0;

int hw_steady_init(void) {
    if (g_inited) return 0;
    @autoreleasepool {
        g_dev = MTLCreateSystemDefaultDevice();
        if (!g_dev) return 1;
        g_queue = [g_dev newCommandQueue];
        if (!g_queue) return 2;
        void* dp = (__bridge void*)g_dev;
        int rc = 0;
        if ((rc = k_asm_init(dp)))  return 100 + rc;
        if ((rc = k_mg_init(dp)))   return 200 + rc;
        if ((rc = k_sol_init(dp)))  return 300 + rc;
        if ((rc = k_wp_init(dp)))   return 400 + rc;
        if ((rc = k_rhs_init(dp)))  return 500 + rc;
        if ((rc = k_fs_init(dp)))   return 600 + rc;
        if ((rc = k_frc_init(dp)))  return 700 + rc;
        if ((rc = k_sres_init(dp))) return 800 + rc;
        if ((rc = k_kelv_init(dp))) return 900 + rc;
        if ((rc = k_wpf_init(dp)))  return 1000 + rc;
        g_inited = 1;
        return 0;
    }
}

static id<MTLBuffer> mk_buf(size_t nbytes) {
    return [g_dev newBufferWithLength:(nbytes > 0 ? nbytes : 4u) options:MTLResourceStorageModeShared];
}

static void unpack_cutcell_for_solve(const float* cd, float* op, float* mg0, int32_t N) {
    for (int32_t i = 0; i < N; i++) {
        const float* s = cd + (size_t)i * 20u;
        float* o = op + (size_t)i * 10u;
        float* m = mg0 + (size_t)i * 9u;
        float cx0 = s[0], cx1 = s[1], cy0 = s[2], cy1 = s[3], cz0 = s[4], cz1 = s[5];
        float cXs = s[6], cYs = s[7], dex = s[8], act = s[9];
        o[0] = cx0; o[1] = cx1; o[2] = cy0; o[3] = cy1; o[4] = cz0; o[5] = cz1;
        o[6] = cXs; o[7] = cYs; o[8] = dex; o[9] = act;
        float d = cx0 + cx1 + cy0 + cy1 + cz0 + cz1 + dex;
        float invD = (d > 0.0f) ? (1.0f / (d > 1e-24f ? d : 1e-24f)) : 0.0f;
        m[0] = cx0; m[1] = cx1; m[2] = cy0; m[3] = cy1; m[4] = cz0; m[5] = cz1;
        m[6] = invD; m[7] = dex; m[8] = act;
    }
}

static void extract_wp_fields(const void* wp_raw, float* eta, float* phiS, int32_t NF) {
    const uint8_t* p = (const uint8_t*)wp_raw;
    for (int32_t i = 0; i < NF; i++) {
        const float* fp = (const float*)(p + (size_t)i * 20u);
        eta[i] = fp[0];
        phiS[i] = fp[1];
    }
}

typedef struct {
    int32_t Nx, Ny, Nz, N, NF;
    int32_t N1, N2, N3, N4;
    int32_t d1[3], d2[3], d3[3], d4[3];
    int32_t P, S, C;
    double h, grav, rho, upwind, rtol;
    int32_t max_it, use_cross, has_hull;
    double brick_meta[35];
    double pivot[3];
    double wsig[5];
    id<MTLBuffer> bx, by, bsig, bgrid_shape;
    id<MTLBuffer> bpool, bslots, bcoarse;
    id<MTLBuffer> bsx_idx, bsx_d1, bsx_d4, bsy_idx, bsy_d1, bsy_d4;
    id<MTLBuffer> bnu, betaT, bphiT, bsW;
    id<MTLBuffer> bcs1, bcs2, bcs3, bcs4;
    id<MTLBuffer> beta_raw, bphiS_raw, beta, bphiS, bwp;
    id<MTLBuffer> bcut, bop, bmg0, bmg1, bmg2, bmg3, bmg4;
    id<MTLBuffer> brhs, bsol_tmp, bphi, bzeroN;
    id<MTLBuffer> bfs_out, bres_c, bd_raw, bd_out;
    // Precomputed Kelvin preconditioner buffers
    id<MTLBuffer> baMat, bkInv, bvy, bvyInv, bnuM;
    double last_forces[10];
    double t_asm_ms, t_mg_ms, t_sol_ms, t_fs_ms, t_frc_ms, t_kelv_ms;
    int32_t n_evals, n_noconverge;
} HwSteadyCtx;

void* hw_ssim_create(
    int32_t Nx, int32_t Ny, int32_t Nz,
    const float* x, const float* y, const float* sig,
    const int32_t* sx_idx, const float* sx_d1, const float* sx_d4,
    const int32_t* sy_idx, const float* sy_d1, const float* sy_d4,
    const double* wsig,
    const float* nu, const float* sW,
    int32_t P, const float* pool,
    int32_t S, const int32_t* slots,
    int32_t C, const float* coarse,
    const double* brick_meta, const double* pivot,
    double h, double grav, double rho, double upwind, double rtol,
    int32_t max_it, int32_t use_cross, int32_t has_hull
) {
    if (!g_inited && hw_steady_init() != 0) return NULL;
    HwSteadyCtx* c = (HwSteadyCtx*)calloc(1, sizeof(HwSteadyCtx));
    c->Nx = Nx; c->Ny = Ny; c->Nz = Nz;
    c->N = Nx * Ny * Nz; c->NF = Nx * Ny;
    c->d1[0] = (Nx + 1) / 2; c->d1[1] = (Ny + 1) / 2; c->d1[2] = (Nz + 1) / 2;
    c->d2[0] = (c->d1[0] + 1) / 2; c->d2[1] = (c->d1[1] + 1) / 2; c->d2[2] = (c->d1[2] + 1) / 2;
    c->d3[0] = (c->d2[0] + 1) / 2; c->d3[1] = (c->d2[1] + 1) / 2; c->d3[2] = (c->d2[2] + 1) / 2;
    c->d4[0] = (c->d3[0] + 1) / 2; c->d4[1] = (c->d3[1] + 1) / 2; c->d4[2] = (c->d3[2] + 1) / 2;
    c->N1 = c->d1[0] * c->d1[1] * c->d1[2];
    c->N2 = c->d2[0] * c->d2[1] * c->d2[2];
    c->N3 = c->d3[0] * c->d3[1] * c->d3[2];
    c->N4 = c->d4[0] * c->d4[1] * c->d4[2];
    c->P = P; c->S = S; c->C = C;
    c->h = h; c->grav = grav; c->rho = rho; c->upwind = upwind; c->rtol = rtol;
    c->max_it = max_it; c->use_cross = use_cross; c->has_hull = has_hull;
    memcpy(c->brick_meta, brick_meta, 35 * sizeof(double));
    memcpy(c->pivot, pivot, 3 * sizeof(double));
    memcpy(c->wsig, wsig, 5 * sizeof(double));

    c->bx = mk_buf((size_t)Nx * 4u); memcpy([c->bx contents], x, (size_t)Nx * 4u);
    c->by = mk_buf((size_t)Ny * 4u); memcpy([c->by contents], y, (size_t)Ny * 4u);
    c->bsig = mk_buf((size_t)Nz * 4u); memcpy([c->bsig contents], sig, (size_t)Nz * 4u);
    c->bgrid_shape = mk_buf((size_t)c->N * 4u); memset([c->bgrid_shape contents], 0, (size_t)c->N * 4u);

    c->bpool = mk_buf((size_t)P * 4u); memcpy([c->bpool contents], pool, (size_t)P * 4u);
    c->bslots = mk_buf((size_t)S * 4u); memcpy([c->bslots contents], slots, (size_t)S * 4u);
    c->bcoarse = mk_buf((size_t)C * 4u); memcpy([c->bcoarse contents], coarse, (size_t)C * 4u);

    c->bsx_idx = mk_buf((size_t)Nx * 5u * 4u); memcpy([c->bsx_idx contents], sx_idx, (size_t)Nx * 5u * 4u);
    c->bsx_d1  = mk_buf((size_t)Nx * 5u * 4u); memcpy([c->bsx_d1 contents], sx_d1, (size_t)Nx * 5u * 4u);
    c->bsx_d4  = mk_buf((size_t)Nx * 5u * 4u); memcpy([c->bsx_d4 contents], sx_d4, (size_t)Nx * 5u * 4u);
    c->bsy_idx = mk_buf((size_t)Ny * 5u * 4u); memcpy([c->bsy_idx contents], sy_idx, (size_t)Ny * 5u * 4u);
    c->bsy_d1  = mk_buf((size_t)Ny * 5u * 4u); memcpy([c->bsy_d1 contents], sy_d1, (size_t)Ny * 5u * 4u);
    c->bsy_d4  = mk_buf((size_t)Ny * 5u * 4u); memcpy([c->bsy_d4 contents], sy_d4, (size_t)Ny * 5u * 4u);

    c->bnu = mk_buf((size_t)c->NF * 4u); memcpy([c->bnu contents], nu, (size_t)c->NF * 4u);
    c->betaT = mk_buf((size_t)c->NF * 4u); memset([c->betaT contents], 0, (size_t)c->NF * 4u);
    c->bphiT = mk_buf((size_t)c->NF * 4u); memset([c->bphiT contents], 0, (size_t)c->NF * 4u);
    c->bsW = mk_buf((size_t)c->NF * 4u); memcpy([c->bsW contents], sW, (size_t)c->NF * 4u);

    c->bcs1 = mk_buf((size_t)c->N1 * 4u); memset([c->bcs1 contents], 0, (size_t)c->N1 * 4u);
    c->bcs2 = mk_buf((size_t)c->N2 * 4u); memset([c->bcs2 contents], 0, (size_t)c->N2 * 4u);
    c->bcs3 = mk_buf((size_t)c->N3 * 4u); memset([c->bcs3 contents], 0, (size_t)c->N3 * 4u);
    c->bcs4 = mk_buf((size_t)c->N4 * 4u); memset([c->bcs4 contents], 0, (size_t)c->N4 * 4u);

    c->beta_raw = mk_buf((size_t)c->NF * 4u);
    c->bphiS_raw = mk_buf((size_t)c->NF * 4u);
    c->beta = mk_buf((size_t)c->NF * 4u);
    c->bphiS = mk_buf((size_t)c->NF * 4u);
    c->bwp = mk_buf((size_t)c->NF * 20u);

    c->bcut = mk_buf((size_t)c->N * 80u);
    c->bop  = mk_buf((size_t)c->N * 40u);
    c->bmg0 = mk_buf((size_t)c->N * 36u);
    c->bmg1 = mk_buf((size_t)c->N1 * 36u);
    c->bmg2 = mk_buf((size_t)c->N2 * 36u);
    c->bmg3 = mk_buf((size_t)c->N3 * 36u);
    c->bmg4 = mk_buf((size_t)c->N4 * 36u);
    c->brhs = mk_buf((size_t)c->N * 4u);
    c->bsol_tmp = mk_buf((size_t)c->N * 4u);
    c->bphi = mk_buf((size_t)c->N * 4u); memset([c->bphi contents], 0, (size_t)c->N * 4u);
    c->bzeroN = mk_buf((size_t)c->N * 4u); memset([c->bzeroN contents], 0, (size_t)c->N * 4u);
    c->bfs_out = mk_buf((size_t)c->NF * 12u);
    c->bres_c = mk_buf((size_t)c->NF * 8u);
    c->bd_raw = mk_buf((size_t)c->NF * 8u);
    c->bd_out = mk_buf((size_t)c->NF * 8u);

    c->baMat  = mk_buf((size_t)Nx * (size_t)Nx * 4u);
    c->bkInv  = mk_buf((size_t)Ny * (size_t)Nx * (size_t)Nx * 4u);
    c->bvy    = mk_buf((size_t)Ny * (size_t)Ny * 4u);
    c->bvyInv = mk_buf((size_t)Ny * (size_t)Ny * 4u);
    c->bnuM   = mk_buf((size_t)Ny * 4u);
    return (void*)c;
}

void hw_ssim_destroy(void* ptr) {
    if (!ptr) return;
    HwSteadyCtx* c = (HwSteadyCtx*)ptr;
    c->bx = nil; c->by = nil; c->bsig = nil; c->bgrid_shape = nil;
    c->bpool = nil; c->bslots = nil; c->bcoarse = nil;
    c->bsx_idx = nil; c->bsx_d1 = nil; c->bsx_d4 = nil;
    c->bsy_idx = nil; c->bsy_d1 = nil; c->bsy_d4 = nil;
    c->bnu = nil; c->betaT = nil; c->bphiT = nil; c->bsW = nil;
    c->bcs1 = nil; c->bcs2 = nil; c->bcs3 = nil; c->bcs4 = nil;
    c->beta_raw = nil; c->bphiS_raw = nil; c->beta = nil; c->bphiS = nil; c->bwp = nil;
    c->bcut = nil; c->bop = nil; c->bmg0 = nil;
    c->bmg1 = nil; c->bmg2 = nil; c->bmg3 = nil; c->bmg4 = nil;
    c->brhs = nil; c->bsol_tmp = nil; c->bphi = nil; c->bzeroN = nil;
    c->bfs_out = nil; c->bres_c = nil; c->bd_raw = nil; c->bd_out = nil;
    c->baMat = nil; c->bkInv = nil; c->bvy = nil; c->bvyInv = nil; c->bnuM = nil;
    free(c);
}

void hw_ssim_set_kelvin(
    void* ptr, const float* aMat, const float* kInv,
    const float* vy, const float* vyInv, const float* nuM
) {
    HwSteadyCtx* c = (HwSteadyCtx*)ptr;
    memcpy([c->baMat contents], aMat, (size_t)c->Nx * (size_t)c->Nx * 4u);
    memcpy([c->bkInv contents], kInv, (size_t)c->Ny * (size_t)c->Nx * (size_t)c->Nx * 4u);
    memcpy([c->bvy contents], vy, (size_t)c->Ny * (size_t)c->Ny * 4u);
    memcpy([c->bvyInv contents], vyInv, (size_t)c->Ny * (size_t)c->Ny * 4u);
    memcpy([c->bnuM contents], nuM, (size_t)c->Ny * 4u);
}

void hw_ssim_reset_warm(void* ptr) {
    HwSteadyCtx* c = (HwSteadyCtx*)ptr;
    memset([c->bphi contents], 0, (size_t)c->N * 4u);
}

// Evaluates steady residual at (eta_in, phiS_in, xG, q, U) -> outputs scaled residual (rEta, rPhi),
// raw rates (dEta, dPhiS), forces[10], and optionally applies GPU Kelvin preconditioner -> (dEta, dPhi/U).
int hw_ssim_eval_and_precond(
    void* ptr,
    const float* eta_in, const float* phiS_in,
    const double* xG, const double* q, double U,
    int32_t do_forces, int32_t do_precond,
    float* r_eta_out, float* r_phi_out,
    float* d_eta_out, float* d_phi_out,
    double* forces_out
) {
    HwSteadyCtx* c = (HwSteadyCtx*)ptr;
    void* dp = (__bridge void*)g_dev;
    void* qp = (__bridge void*)g_queue;
    int rc = 0;

    c->brick_meta[24] = xG[0]; c->brick_meta[25] = xG[1]; c->brick_meta[26] = xG[2];
    c->brick_meta[27] = c->pivot[0]; c->brick_meta[28] = c->pivot[1]; c->brick_meta[29] = c->pivot[2];
    c->brick_meta[30] = q[0]; c->brick_meta[31] = q[1]; c->brick_meta[32] = q[2]; c->brick_meta[33] = q[3];
    c->brick_meta[34] = 0.0;

    memcpy([c->beta_raw contents], eta_in, (size_t)c->NF * 4u);
    memcpy([c->bphiS_raw contents], phiS_in, (size_t)c->NF * 4u);
    memcpy([c->beta contents], eta_in, (size_t)c->NF * 4u);
    memcpy([c->bphiS contents], phiS_in, (size_t)c->NF * 4u);

    // 1. Waterplane classify + extend + harmonic fill (2 passes)
    double t0 = CACurrentMediaTime();
    if (c->has_hull) {
        int32_t d_wp[6] = { c->Nx, c->Ny, c->NF, c->P, c->S, c->C };
        double sc_wp[37];
        sc_wp[0] = (double)c->Nx; sc_wp[1] = (double)c->Ny;
        memcpy(sc_wp + 2, c->brick_meta, 35 * sizeof(double));
        void* b_wp[8] = {
            (__bridge void*)c->beta, (__bridge void*)c->bphiS, (__bridge void*)c->bx, (__bridge void*)c->by,
            (__bridge void*)c->bpool, (__bridge void*)c->bslots, (__bridge void*)c->bcoarse, (__bridge void*)c->bwp
        };
        for (int pass = 0; pass < 2; pass++) {
            if ((rc = k_wp_run(dp, qp, d_wp, b_wp, sc_wp, NULL))) return 1000 + rc;
            extract_wp_fields([c->bwp contents], (float*)[c->beta contents], (float*)[c->bphiS contents], c->NF);
        }
    } else {
        uint8_t* wpp = (uint8_t*)[c->bwp contents];
        for (int32_t i = 0; i < c->NF; i++) {
            float* fp = (float*)(wpp + (size_t)i * 20u);
            int32_t* ip = (int32_t*)(wpp + (size_t)i * 20u + 8u);
            fp[0] = eta_in[i]; fp[1] = phiS_in[i]; *ip = 0; fp[3] = 0.0f; fp[4] = 0.0f;
        }
    }

    // 2. Cut-cell assemble
    int32_t d_asm[8] = { c->N, c->Nx, c->Ny, c->Nz, c->NF, c->P, c->S, c->C };
    double sc_asm[39];
    sc_asm[0] = c->h; sc_asm[1] = (double)c->Nx; sc_asm[2] = (double)c->Ny; sc_asm[3] = (double)c->Nz;
    memcpy(sc_asm + 4, c->brick_meta, 35 * sizeof(double));
    void* b_asm[9] = {
        (__bridge void*)c->bx, (__bridge void*)c->by, (__bridge void*)c->bsig, (__bridge void*)c->beta,
        (__bridge void*)c->bgrid_shape, (__bridge void*)c->bpool, (__bridge void*)c->bslots, (__bridge void*)c->bcoarse,
        (__bridge void*)c->bcut
    };
    if ((rc = k_asm_run(dp, qp, d_asm, b_asm, sc_asm, NULL))) return 2000 + rc;
    double t1 = CACurrentMediaTime();

    // 3. MG coarsen
    unpack_cutcell_for_solve((const float*)[c->bcut contents], (float*)[c->bop contents], (float*)[c->bmg0 contents], c->N);
    id<MTLBuffer> mg_in[4] = { c->bmg0, c->bmg1, c->bmg2, c->bmg3 };
    id<MTLBuffer> mg_out[4] = { c->bmg1, c->bmg2, c->bmg3, c->bmg4 };
    id<MTLBuffer> mg_cs[4] = { c->bcs1, c->bcs2, c->bcs3, c->bcs4 };
    int32_t mg_nf[4] = { c->N, c->N1, c->N2, c->N3 };
    int32_t mg_nc[4] = { c->N1, c->N2, c->N3, c->N4 };
    int32_t mg_fd[4][3] = {
        {c->Nx, c->Ny, c->Nz}, {c->d1[0], c->d1[1], c->d1[2]},
        {c->d2[0], c->d2[1], c->d2[2]}, {c->d3[0], c->d3[1], c->d3[2]}
    };
    for (int lv = 0; lv < 4; lv++) {
        int32_t d_mg[2] = { mg_nf[lv], mg_nc[lv] };
        double sc_mg[3] = { (double)mg_fd[lv][0], (double)mg_fd[lv][1], (double)mg_fd[lv][2] };
        void* b_mg[3] = { (__bridge void*)mg_in[lv], (__bridge void*)mg_cs[lv], (__bridge void*)mg_out[lv] };
        if ((rc = k_mg_run(dp, qp, d_mg, b_mg, sc_mg, NULL))) return 3000 + lv*10 + rc;
    }
    double t2 = CACurrentMediaTime();

    // 4. Cut-cell RHS + warm-started PCG solve (ONLY ONE Laplace solve per steady iteration!)
    int32_t d_rhs[2] = { c->N, c->NF };
    double sc_rhs[13] = {
        U, 0.0, 0.0, 0.0, 0.0, 0.0, xG[0], xG[1], xG[2],
        (double)c->Nx, (double)c->Ny, (double)c->Nz, (double)c->use_cross
    };
    void* b_rhs[3] = { (__bridge void*)c->bcut, (__bridge void*)c->bphiS, (__bridge void*)c->brhs };
    if ((rc = k_rhs_run(dp, qp, d_rhs, b_rhs, sc_rhs, NULL))) return 4000 + rc;

    int32_t d_sol[5] = { c->N, c->N1, c->N2, c->N3, c->N4 };
    double sc_sol[6] = { (double)c->Nx, (double)c->Ny, (double)c->Nz, (double)c->use_cross, c->rtol, (double)c->max_it };
    void* b_sol[8] = {
        (__bridge void*)c->bop, (__bridge void*)c->bmg1, (__bridge void*)c->bmg2, (__bridge void*)c->bmg3, (__bridge void*)c->bmg4,
        (__bridge void*)c->brhs, (__bridge void*)c->bphi, (__bridge void*)c->bsol_tmp
    };
    rc = k_sol_run(dp, qp, d_sol, b_sol, sc_sol, NULL);
    if (rc & 0x10) c->n_noconverge += 1;
    if (rc & ~0x10) return 4100 + rc;
    memcpy([c->bphi contents], [c->bsol_tmp contents], (size_t)c->N * 4u);
    {
        float* ph = (float*)[c->bphi contents];
        const float* pS = (const float*)[c->bphiS contents];
        for (int32_t ix = 0; ix < c->Nx; ix++)
            for (int32_t iy = 0; iy < c->Ny; iy++)
                ph[(ix * c->Ny + iy) * c->Nz + (c->Nz - 1)] = pS[ix * c->Ny + iy];
    }
    double t3 = CACurrentMediaTime();

    // 5. Free-surface Zakharov RHS + GPU scaled steady residual
    int32_t d_fs[7] = { c->N, c->Nx, c->Ny, c->Nz, c->NF, 5*c->Nx, 5*c->Ny };
    double sc_fs[12] = {
        c->wsig[0], c->wsig[1], c->wsig[2], c->wsig[3], c->wsig[4],
        c->h, c->grav, U, c->upwind,
        (double)c->Nx, (double)c->Ny, (double)c->Nz
    };
    void* b_fs[16] = {
        (__bridge void*)c->bphi, (__bridge void*)c->bcut, (__bridge void*)c->bwp,
        (__bridge void*)c->bnu, (__bridge void*)c->betaT, (__bridge void*)c->bphiT,
        (__bridge void*)c->bx, (__bridge void*)c->by, (__bridge void*)c->bsig,
        (__bridge void*)c->bsx_idx, (__bridge void*)c->bsx_d1, (__bridge void*)c->bsx_d4,
        (__bridge void*)c->bsy_idx, (__bridge void*)c->bsy_d1, (__bridge void*)c->bsy_d4,
        (__bridge void*)c->bfs_out
    };
    if ((rc = k_fs_run(dp, qp, d_fs, b_fs, sc_fs, NULL))) return 5000 + rc;

    int32_t d_sr[1] = { c->NF };
    double sc_sr[2] = { U, c->grav };
    void* b_sr[6] = {
        (__bridge void*)c->beta_raw, (__bridge void*)c->bphiS_raw, (__bridge void*)c->bwp,
        (__bridge void*)c->bfs_out, (__bridge void*)c->bsW, (__bridge void*)c->bres_c
    };
    if ((rc = k_sres_run(dp, qp, d_sr, b_sr, sc_sr, NULL))) return 5100 + rc;
    const float* rc_ptr = (const float*)[c->bres_c contents];
    for (int32_t i = 0; i < c->NF; i++) {
        r_eta_out[i] = rc_ptr[2*i + 0];
        r_phi_out[i] = rc_ptr[2*i + 1];
    }
    double t4 = CACurrentMediaTime();

    // 6. Steady Bernoulli forces (dPhiDt == 0!)
    if (do_forces && c->has_hull) {
        int32_t d_frc[5] = { c->N, c->Nx, c->Ny, c->Nz, c->NF };
        double sc_frc[16] = {
            c->h, c->rho, c->grav, U,
            U, 0.0, 0.0, 0.0, 0.0, 0.0, xG[0], xG[1], xG[2],
            (double)c->Nx, (double)c->Ny, (double)c->Nz
        };
        void* b_frc[8] = {
            (__bridge void*)c->bphi, (__bridge void*)c->bzeroN, (__bridge void*)c->bcut,
            (__bridge void*)c->bphiS, (__bridge void*)c->beta,
            (__bridge void*)c->bx, (__bridge void*)c->by, (__bridge void*)c->bsig
        };
        if ((rc = k_frc_run(dp, qp, d_frc, b_frc, sc_frc, c->last_forces))) return 6000 + rc;
        if (forces_out) memcpy(forces_out, c->last_forces, 10 * sizeof(double));
    }
    double t5 = CACurrentMediaTime();

    // 7. GPU Kelvin preconditioner + mask-reusing waterplane fill
    if (do_precond) {
        int32_t d_kv[6] = { c->Nx, c->Ny, c->NF, c->Nx * c->Nx, c->Ny * c->Ny, c->Ny * c->Nx * c->Nx };
        double sc_kv[4] = { U, c->grav, (double)c->Nx, (double)c->Ny };
        void* b_kv[10] = {
            (__bridge void*)c->bres_c, (__bridge void*)c->bwp, (__bridge void*)c->bsW, (__bridge void*)c->bx,
            (__bridge void*)c->baMat, (__bridge void*)c->bkInv, (__bridge void*)c->bvy,
            (__bridge void*)c->bvyInv, (__bridge void*)c->bnuM, (__bridge void*)c->bd_raw
        };
        if ((rc = k_kelv_run(dp, qp, d_kv, b_kv, sc_kv, NULL))) return 7000 + rc;

        if (c->has_hull) {
            int32_t d_wf[3] = { c->Nx, c->Ny, c->NF };
            double sc_wf[3] = { U, (double)c->Nx, (double)c->Ny };
            void* b_wf[7] = {
                (__bridge void*)c->bd_raw, (__bridge void*)c->bres_c, (__bridge void*)c->bwp,
                (__bridge void*)c->bsW, (__bridge void*)c->bx, (__bridge void*)c->by, (__bridge void*)c->bd_out
            };
            if ((rc = k_wpf_run(dp, qp, d_wf, b_wf, sc_wf, NULL))) return 7100 + rc;
            const float* dp_ptr = (const float*)[c->bd_out contents];
            for (int32_t i = 0; i < c->NF; i++) {
                d_eta_out[i] = dp_ptr[2*i + 0];
                d_phi_out[i] = dp_ptr[2*i + 1];
            }
        } else {
            const float* dp_ptr = (const float*)[c->bd_raw contents];
            float invU = (float)(1.0 / (U > 1e-12 ? U : 1e-12));
            for (int32_t i = 0; i < c->NF; i++) {
                d_eta_out[i] = dp_ptr[2*i + 0];
                d_phi_out[i] = dp_ptr[2*i + 1] * invU;
            }
        }
    }
    double t6 = CACurrentMediaTime();

    c->t_asm_ms  += (t1 - t0) * 1e3;
    c->t_mg_ms   += (t2 - t1) * 1e3;
    c->t_sol_ms  += (t3 - t2) * 1e3;
    c->t_fs_ms   += (t4 - t3) * 1e3;
    c->t_frc_ms  += (t5 - t4) * 1e3;
    c->t_kelv_ms += (t6 - t5) * 1e3;
    c->n_evals += 1;
    return 0;
}

void hw_ssim_get_timing(void* ptr, double* out8) {
    HwSteadyCtx* c = (HwSteadyCtx*)ptr;
    out8[0] = c->t_asm_ms; out8[1] = c->t_mg_ms; out8[2] = c->t_sol_ms;
    out8[3] = c->t_fs_ms;  out8[4] = c->t_frc_ms; out8[5] = c->t_kelv_ms;
    out8[6] = (double)c->n_evals; out8[7] = (double)c->n_noconverge;
}

void hw_ssim_get_fields(void* ptr, float* eta_out, float* phi_out) {
    HwSteadyCtx* c = (HwSteadyCtx*)ptr;
    if (eta_out) memcpy(eta_out, [c->beta contents], (size_t)c->NF * 4u);
    if (phi_out) memcpy(phi_out, [c->bphi contents], (size_t)c->N * 4u);
}
"""


def build_metal_steady_lib(lam_bin: str, build_dir: str) -> ctypes.CDLL:
    os.makedirs(build_dir, exist_ok=True)
    dylib_path = os.path.join(build_dir, "libhw_steady_metal.dylib")
    src_files = [
        os.path.join(ROOT, "lam_hullwave", "hullwave_common.lay"),
        os.path.join(ROOT, "lam_hullwave", "hullwave.lay"),
        os.path.join(ROOT, "lam_hullwave", "hullwave_rk4.lay"),
        os.path.join(ROOT, "lam_hullwave", "hullwave_steady.lay"),
        os.path.abspath(__file__),
    ]
    newest_src = max(os.path.getmtime(p) for p in src_files)
    if not os.path.exists(dylib_path) or os.path.getmtime(dylib_path) < newest_src:
        t0 = time.perf_counter()
        m1_lay = os.path.join(ROOT, "lam_hullwave", "hullwave.lay")
        m2_lay = os.path.join(ROOT, "lam_hullwave", "hullwave_rk4.lay")
        m4_lay = os.path.join(ROOT, "lam_hullwave", "hullwave_steady.lay")
        specs = [
            (m1_lay, "hw1_cutcell_assemble_f32", "k_asm"),
            (m1_lay, "hw_mg_coarsen_f32", "k_mg"),
            (m1_lay, "hw1_cutcell_solve_f32", "k_sol"),
            (m2_lay, "hw_fs_waterplane_fill_f32", "k_wp"),
            (m2_lay, "hw1_cutcell_rhs_f32", "k_rhs"),
            (m2_lay, "hw_fs_rhs_f32", "k_fs"),
            (m2_lay, "hw1_cutcell_forces_f32", "k_frc"),
            (m4_lay, "hw_steady_residual_f32", "k_sres"),
            (m4_lay, "hw_kelvin_precond_apply_f32", "k_kelv"),
            (m4_lay, "hw_wp_fill_from_mask_f32", "k_wpf"),
        ]
        objs = []
        for lay_p, entry, tag in specs:
            kdir = os.path.join(build_dir, tag)
            os.makedirs(kdir, exist_ok=True)
            o_path = os.path.join(kdir, f"{tag}.o")
            if not os.path.exists(o_path) or os.path.getmtime(o_path) < os.path.getmtime(lay_p):
                subprocess.run([lam_bin, "compile", "-corpus", lay_p, "-entry", entry, "-out", kdir], check=True, stdout=subprocess.DEVNULL)
                m_path = _make_kernel_unit_m(kdir, entry, tag)
                subprocess.run(
                    _clang_cmd() + ["-O3", "-ffp-contract=off", "-fobjc-arc", "-fPIC", "-c", m_path, "-o", o_path],
                    check=True,
                )
            objs.append(o_path)

        drv_m = os.path.join(build_dir, "driver_steady.m")
        with open(drv_m, "w", encoding="utf-8") as f:
            f.write(DRIVER_STEADY_M)
        drv_o = os.path.join(build_dir, "driver_steady.o")
        subprocess.run(
            _clang_cmd() + ["-O3", "-ffp-contract=off", "-fobjc-arc", "-fPIC", "-c", drv_m, "-o", drv_o],
            check=True,
        )
        objs.append(drv_o)
        subprocess.run(
            _clang_cmd() + ["-dynamiclib", "-O3", "-fobjc-arc", *objs, "-o", dylib_path,
                            "-framework", "Foundation", "-framework", "Metal", "-framework", "QuartzCore", "-lm"],
            check=True,
        )
        print(f"Built persistent Metal Steady library in {time.perf_counter() - t0:.2f}s -> {dylib_path}")

    lib = ctypes.CDLL(dylib_path)
    c_f32p = ctypes.POINTER(ctypes.c_float)
    c_i32p = ctypes.POINTER(ctypes.c_int32)
    c_f64p = ctypes.POINTER(ctypes.c_double)

    lib.hw_steady_init.restype = ctypes.c_int
    lib.hw_ssim_create.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        c_f32p, c_f32p, c_f32p,
        c_i32p, c_f32p, c_f32p,
        c_i32p, c_f32p, c_f32p,
        c_f64p, c_f32p, c_f32p,
        ctypes.c_int32, c_f32p, ctypes.c_int32, c_i32p, ctypes.c_int32, c_f32p,
        c_f64p, c_f64p,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
    ]
    lib.hw_ssim_create.restype = ctypes.c_void_p
    lib.hw_ssim_destroy.argtypes = [ctypes.c_void_p]
    lib.hw_ssim_set_kelvin.argtypes = [ctypes.c_void_p, c_f32p, c_f32p, c_f32p, c_f32p, c_f32p]
    lib.hw_ssim_reset_warm.argtypes = [ctypes.c_void_p]
    lib.hw_ssim_eval_and_precond.argtypes = [
        ctypes.c_void_p, c_f32p, c_f32p, c_f64p, c_f64p, ctypes.c_double,
        ctypes.c_int32, ctypes.c_int32,
        c_f32p, c_f32p, c_f32p, c_f32p, c_f64p,
    ]
    lib.hw_ssim_eval_and_precond.restype = ctypes.c_int
    lib.hw_ssim_get_timing.argtypes = [ctypes.c_void_p, c_f64p]
    lib.hw_ssim_get_fields.argtypes = [ctypes.c_void_p, c_f32p, c_f32p]

    rc = lib.hw_steady_init()
    if rc != 0:
        raise RuntimeError(f"hw_steady_init failed rc={rc}")
    return lib


# ---------------------------------------------------------------------------
# Flat-Tank Cut-Cell FV Kelvin Preconditioner Builder (exact discrete Jacobian)
# ---------------------------------------------------------------------------
def _second_diff_modes_fv(x: np.ndarray):
    """Exact eigenvectors/values of 1D FV second difference D = W^-1 S (mirror Neumann walls)."""
    N = len(x)
    if N == 1:
        return np.array([0.0]), np.ones((1, 1)), np.ones((1, 1)), np.array([1.0])
    dx = np.diff(x)
    W = np.empty(N, dtype=np.float64)
    W[0] = 0.5 * dx[0]
    W[-1] = 0.5 * dx[-1]
    W[1:-1] = 0.5 * (dx[:-1] + dx[1:])
    S = np.zeros((N, N), dtype=np.float64)
    for i in range(N - 1):
        c = 1.0 / dx[i]
        S[i, i + 1] = c
        S[i + 1, i] = c
        S[i, i] -= c
        S[i + 1, i + 1] -= c
    sw = np.sqrt(W)
    B = (S / sw[:, None]) / sw[None, :]
    evals, Q = np.linalg.eigh(B)
    # Canonicalize eigenvector signs across LAPACK backends (macOS Accelerate vs Linux OpenBLAS).
    first = np.argmax(np.abs(Q) > 1e-8, axis=0)
    signs = np.where(Q[first, np.arange(Q.shape[1])] < 0.0, -1.0, 1.0)
    Q = Q * signs[None, :]
    V = Q / sw[:, None]
    Vinv = Q.T * sw[None, :]
    return evals, V, Vinv, W


def _column_dtn_fv(lam_s: np.ndarray, sig: np.ndarray, h: float, wsig: np.ndarray) -> np.ndarray:
    """Exact discrete vertical DtN kappa(lambda) matching `hw1_cutcell_assemble` FV operator + 5-pt w."""
    Nz = len(sig)
    n = Nz - 1
    sc = np.concatenate([[sig[0]], 0.5 * (sig[:-1] + sig[1:]), [sig[-1]]])
    ws = np.diff(sc)
    ds = np.diff(sig)
    # Build base vertical FV stiffness matrix (without -lam * h * ws)
    K_base = np.zeros((n, n), dtype=np.float64)
    rhs = np.zeros(n, dtype=np.float64)
    for iz in range(n):
        if iz > 0:
            c = 1.0 / (h * ds[iz - 1])
            K_base[iz, iz] += c
            K_base[iz, iz - 1] -= c
        c_p = 1.0 / (h * ds[iz])
        K_base[iz, iz] += c_p
        if iz + 1 < n:
            K_base[iz, iz + 1] -= c_p
        else:
            rhs[iz] = c_p
    kappa = np.empty(len(lam_s), dtype=np.float64)
    diag_w = h * ws[:n]
    for q, lam in enumerate(lam_s):
        M = K_base.copy()
        M[np.arange(n), np.arange(n)] -= lam * diag_w
        phi_col = np.linalg.solve(M, rhs)
        phi_all = np.append(phi_col, 1.0)
        kappa[q] = float(np.dot(wsig, phi_all[-1:-6:-1])) / h
    return kappa


def build_kelvin_precond_data(
    x: np.ndarray, y: np.ndarray, sig: np.ndarray, h: float, nu: np.ndarray, U: float,
    upwind: float = 1.0, grav: float = GRAV,
):
    """Precomputes (aMat, kInv, Vy, VyInv, nuM, sW) for GPU `hw_kelvin_precond_apply_f32`."""
    Nx, Ny = len(x), len(y)
    sx_i, sx_d1, sx_d4 = build_hstencil(x)
    wsig = build_wsig(sig)
    D1 = np.zeros((Nx, Nx), dtype=np.float64)
    D4 = np.zeros((Nx, Nx), dtype=np.float64)
    sx_i2 = sx_i.reshape(Nx, 5)
    sx_d12 = sx_d1.reshape(Nx, 5)
    sx_d42 = sx_d4.reshape(Nx, 5)
    for i in range(Nx):
        for m in range(5):
            D1[i, sx_i2[i, m]] += sx_d12[i, m]
            D4[i, sx_i2[i, m]] += sx_d42[i, m]

    nu_x = np.min(nu, axis=1)
    nu_y = np.min(nu, axis=0)
    A = U * D1 - (upwind * abs(U)) * D4 - np.diag(nu_x)

    lam_x, Vx, Vxinv, Wx = _second_diff_modes_fv(x)
    lam_y, Vy, Vyinv, Wy = _second_diff_modes_fv(y)
    nu_m = np.array([float(np.sum(Wy * nu_y * (Vy[:, m] ** 2))) for m in range(Ny)], dtype=np.float64)

    k_inv = np.empty((Ny, Nx, Nx), dtype=np.float64)
    eye_x = np.eye(Nx, dtype=np.float64)
    for m in range(Ny):
        kap = _column_dtn_fv(lam_x + lam_y[m], sig, h, wsig)
        Am = A - nu_m[m] * eye_x
        Km = (Am @ Am) / grav + (Vx * kap[None, :]) @ Vxinv
        k_inv[m] = np.linalg.inv(Km)

    sW = np.sqrt(Wx[:, None] * Wy[None, :])
    return A, k_inv, Vy, Vyinv, nu_m, sW


class MetalSteadySolver:
    def __init__(
        self,
        lib: ctypes.CDLL,
        x: np.ndarray, y: np.ndarray, sig: np.ndarray, h: float,
        brick: dict, nu: np.ndarray, U: float,
        xG0: tuple[float, float, float] = (0.0, 0.0, 0.0),
        pivot: tuple[float, float, float] = (0.0, 0.0, 0.0),
        upwind: float = 1.0, rtol: float = 1e-7, max_it: int = 40,
        use_cross: int = 1, has_hull: bool = True, yaw180: bool = False,
    ):
        self.lib = lib
        self.x, self.y, self.sig, self.h = x, y, sig, h
        self.Nx, self.Ny, self.Nz = len(x), len(y), len(sig)
        self.NF = self.Nx * self.Ny
        self.U = U
        self.xG0 = np.array(xG0, dtype=np.float64)
        self.yaw180 = bool(yaw180)

        t_k0 = time.perf_counter()
        A, k_inv, Vy, Vyinv, nu_m, sW = build_kelvin_precond_data(x, y, sig, h, nu, U, upwind=upwind)
        self.t_kelvin_build = time.perf_counter() - t_k0
        self.sW = sW
        self.area = float(np.sum(sW * sW))

        sx_i, sx_d1, sx_d4 = build_hstencil(x)
        sy_i, sy_d1, sy_d4 = build_hstencil(y)
        wsig = build_wsig(sig)

        xf = np.ascontiguousarray(x, dtype=np.float32)
        yf = np.ascontiguousarray(y, dtype=np.float32)
        sf = np.ascontiguousarray(sig, dtype=np.float32)
        sx_i32 = np.ascontiguousarray(sx_i, dtype=np.int32)
        sx_1f = np.ascontiguousarray(sx_d1, dtype=np.float32)
        sx_4f = np.ascontiguousarray(sx_d4, dtype=np.float32)
        sy_i32 = np.ascontiguousarray(sy_i, dtype=np.int32)
        sy_1f = np.ascontiguousarray(sy_d1, dtype=np.float32)
        sy_4f = np.ascontiguousarray(sy_d4, dtype=np.float32)
        wsig64 = np.ascontiguousarray(wsig, dtype=np.float64)
        nuf = np.ascontiguousarray(nu.ravel(), dtype=np.float32)
        sWf = np.ascontiguousarray(sW.ravel(), dtype=np.float32)
        pool = np.ascontiguousarray(brick["pool_f32"], dtype=np.float32)
        slots = np.ascontiguousarray(brick["slots"], dtype=np.int32)
        coarse = np.ascontiguousarray(brick["coarse_f32"], dtype=np.float32)
        meta = np.ascontiguousarray(pack_brick_meta(brick, xG0), dtype=np.float64)
        piv64 = np.ascontiguousarray(pivot, dtype=np.float64)

        self.ptr = lib.hw_ssim_create(
            self.Nx, self.Ny, self.Nz,
            xf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            yf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            sf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            sx_i32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            sx_1f.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            sx_4f.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            sy_i32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            sy_1f.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            sy_4f.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            wsig64.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            nuf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            sWf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            len(pool), pool.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            len(slots), slots.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            len(coarse), coarse.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            meta.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            piv64.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            float(h), float(GRAV), float(RHO), float(upwind), float(rtol),
            int(max_it), int(use_cross), int(1 if has_hull else 0),
        )
        if not self.ptr:
            raise RuntimeError("hw_ssim_create returned NULL")
        self.set_kelvin_mats(A, k_inv, Vy, Vyinv, nu_m)

    def set_kelvin_mats(self, A, k_inv, Vy, Vyinv, nu_m):
        Af = np.ascontiguousarray(A, dtype=np.float32)
        Kf = np.ascontiguousarray(k_inv, dtype=np.float32)
        Vf = np.ascontiguousarray(Vy, dtype=np.float32)
        Vif = np.ascontiguousarray(Vyinv, dtype=np.float32)
        nmf = np.ascontiguousarray(nu_m, dtype=np.float32)
        self.lib.hw_ssim_set_kelvin(
            self.ptr,
            Af.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            Kf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            Vf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            Vif.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            nmf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )

    def reset_warm(self):
        self.lib.hw_ssim_reset_warm(self.ptr)

    def eval_and_precond(
        self,
        eta: np.ndarray,
        phiS: np.ndarray,
        z_off: float = 0.0,
        pitch_rad: float = 0.0,
        do_forces: bool = True,
        do_precond: bool = True,
        u_override: float | None = None,
    ):
        ef = np.ascontiguousarray(eta.ravel(), dtype=np.float32)
        pf = np.ascontiguousarray(phiS.ravel(), dtype=np.float32)
        xG = np.array([self.xG0[0], self.xG0[1], self.xG0[2] + z_off], dtype=np.float64)
        cp, sp = math.cos(0.5 * pitch_rad), math.sin(0.5 * pitch_rad)
        if self.yaw180:
            # Compose world-frame pitch about +y with body 180-deg yaw about +z:
            # q_pitch * q_yaw180 = (0, sp, 0, cp) so canonical forward=-x bricks face +x.
            q = np.array([0.0, sp, 0.0, cp], dtype=np.float64)
        else:
            q = np.array([cp, 0.0, sp, 0.0], dtype=np.float64)
        u_eff = float(self.U if u_override is None else u_override)
        r_eta = np.zeros(self.NF, dtype=np.float32)
        r_phi = np.zeros(self.NF, dtype=np.float32)
        d_eta = np.zeros(self.NF, dtype=np.float32)
        d_phi = np.zeros(self.NF, dtype=np.float32)
        frc = np.zeros(10, dtype=np.float64)
        rc = self.lib.hw_ssim_eval_and_precond(
            self.ptr,
            ef.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            pf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            xG.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            q.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            u_eff,
            int(1 if do_forces else 0),
            int(1 if do_precond else 0),
            r_eta.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            r_phi.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            d_eta.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            d_phi.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            frc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        if rc != 0:
            raise RuntimeError(f"hw_ssim_eval_and_precond failed rc={rc}")
        return (
            r_eta.astype(np.float64), r_phi.astype(np.float64),
            d_eta.astype(np.float64), d_phi.astype(np.float64),
            frc,
        )

    def get_timing(self):
        tm = np.empty(8, dtype=np.float64)
        self.lib.hw_ssim_get_timing(self.ptr, tm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
        return tm

    def get_fields(self) -> tuple[np.ndarray, np.ndarray]:
        """Return converged waterplane-filled `(eta[Nx, Ny], phi[Nx, Ny, Nz])` from GPU memory."""
        eta = np.empty(self.NF, dtype=np.float32)
        phi = np.empty(self.Nx * self.Ny * self.Nz, dtype=np.float32)
        self.lib.hw_ssim_get_fields(
            self.ptr,
            eta.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            phi.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return (
            eta.reshape((self.Nx, self.Ny)).astype(np.float64),
            phi.reshape((self.Nx, self.Ny, self.Nz)).astype(np.float64),
        )

    def close(self):
        if self.ptr:
            self.lib.hw_ssim_destroy(self.ptr)
            self.ptr = None


def solve_steady_anderson(
    solver: MetalSteadySolver,
    free_heave_pitch: bool = False,
    mass: float = 0.0,
    A_wp: float = 0.0,
    I_L: float = 0.0,
    maxiter: int = 35,
    depth: int = 8,
    mixing: float = 0.85,
    tol: float = 1e-5,
    rtol: float = 2e-3,
    verbose: bool = False,
    tare_static: bool = False,
):
    """Exact port of HullWave `steady/solve.jl` `_anderson!` using GPU Kelvin preconditioner."""
    NF = solver.NF
    U = solver.U
    nb = 2 if free_heave_pitch else 0
    L_th = math.sqrt(I_L / A_wp) if free_heave_pitch else 1.0
    rho_g = RHO * GRAV

    # Measure exact Cut-Cell hydrostatic stiffness C33, C55 (and optional static buoyancy/LCB tare)
    C_inv = None
    fz_tare = mass * GRAV
    my_tare = 0.0
    if free_heave_pitch:
        z_0 = np.zeros(NF, dtype=np.float64)
        if tare_static:
            _, _, _, _, f_stat = solver.eval_and_precond(
                z_0, z_0, z_off=0.0, pitch_rad=0.0, do_forces=True, do_precond=False, u_override=0.0,
            )
            fz_tare = float(f_stat[2])
            my_tare = float(f_stat[4])
        dz, dth = 0.002, 0.002
        _, _, _, _, f_zp = solver.eval_and_precond(z_0, z_0, z_off=+dz, pitch_rad=0.0, do_forces=True, do_precond=False)
        _, _, _, _, f_zm = solver.eval_and_precond(z_0, z_0, z_off=-dz, pitch_rad=0.0, do_forces=True, do_precond=False)
        _, _, _, _, f_tp = solver.eval_and_precond(z_0, z_0, z_off=0.0, pitch_rad=+dth, do_forces=True, do_precond=False)
        _, _, _, _, f_tm = solver.eval_and_precond(z_0, z_0, z_off=0.0, pitch_rad=-dth, do_forces=True, do_precond=False)
        C = np.array([
            [-(f_zp[2] - f_zm[2]) / (2 * dz), -(f_tp[2] - f_tm[2]) / (2 * dth)],
            [-(f_zp[4] - f_zm[4]) / (2 * dz), -(f_tp[4] - f_tm[4]) / (2 * dth)],
        ], dtype=np.float64)
        Dr = np.array([1.0 / (rho_g * math.sqrt(A_wp)), 1.0 / (rho_g * math.sqrt(I_L))], dtype=np.float64)
        Du = np.array([1.0, L_th], dtype=np.float64)
        Jb = -(Dr[:, None] * C / Du[None, :])
        C_inv = np.linalg.inv(Jb)
        solver.reset_warm()

    sW_flat = solver.sW.ravel()
    weights = np.concatenate([sW_flat, sW_flat, np.full(nb, math.sqrt(A_wp) if free_heave_pitch else 1.0)])

    u = np.zeros(2 * NF + nb, dtype=np.float64)

    def eval_u(u_vec):
        eta = u_vec[:NF]
        phiS = u_vec[NF:2 * NF] * U
        z_off = float(u_vec[2 * NF]) if free_heave_pitch else 0.0
        pitch = float(u_vec[2 * NF + 1] / L_th) if free_heave_pitch else 0.0
        re, rp, de, dp, frc = solver.eval_and_precond(eta, phiS, z_off=z_off, pitch_rad=pitch, do_forces=True, do_precond=True)
        if free_heave_pitch:
            rb = np.array([
                (frc[2] - fz_tare) / (rho_g * math.sqrt(A_wp)),
                (frc[4] - my_tare) / (rho_g * math.sqrt(I_L)),
            ], dtype=np.float64)
            db = C_inv @ rb
            r = np.concatenate([re, rp, rb])
            f = -np.concatenate([de, dp, db])
        else:
            r = np.concatenate([re, rp])
            f = -np.concatenate([de, dp])
        return r, f, frc

    t0 = time.perf_counter()
    r, f, frc = eval_u(u)
    rms0 = float(np.linalg.norm(r)) / math.sqrt(solver.area)
    best = (rms0, u.copy(), frc.copy())
    if verbose:
        z_mm = (u[2 * NF] * 1e3) if free_heave_pitch else 0.0
        th_deg = math.degrees(u[2 * NF + 1] / L_th) if free_heave_pitch else 0.0
        print(f"    it  0: rms={rms0:.3e} m  R={-frc[0]:7.4f} N  z={z_mm:+6.2f}mm  pitch={th_deg:+6.3f}deg")

    X_hist, F_hist = [], []
    xprev = u.copy()
    fprev = f.copy()
    beta = float(mixing)
    fresh = True
    converged = False
    iters_done = 0

    for k in range(1, maxiter + 1):
        iters_done = k
        if fresh:
            unew = u + beta * f
            fresh = False
        else:
            X_hist.append(u - xprev)
            F_hist.append(f - fprev)
            if len(X_hist) > depth:
                X_hist.pop(0)
                F_hist.pop(0)
            m = len(X_hist)
            Fm = np.column_stack(F_hist) * weights[:, None]
            fw = f * weights
            G = Fm.T @ Fm
            tr = float(np.linalg.norm(Fm)) ** 2
            G[np.arange(m), np.arange(m)] += 1e-10 * max(tr, 1e-24)
            gamma = np.linalg.solve(G, Fm.T @ fw)
            unew = u + beta * f
            for i in range(m):
                unew -= gamma[i] * (X_hist[i] + beta * F_hist[i])

        xprev = u.copy()
        fprev = f.copy()
        u = unew
        r, f, frc = eval_u(u)
        rms = float(np.linalg.norm(r)) / math.sqrt(solver.area)
        if rms < best[0]:
            best = (rms, u.copy(), frc.copy())
        if verbose and (k <= 5 or k % 5 == 0 or rms <= tol or rms <= rtol * rms0):
            z_mm = (u[2 * NF] * 1e3) if free_heave_pitch else 0.0
            th_deg = math.degrees(u[2 * NF + 1] / L_th) if free_heave_pitch else 0.0
            print(f"    it {k:2d}: rms={rms:.3e} m  R={-frc[0]:7.4f} N  z={z_mm:+6.2f}mm  pitch={th_deg:+6.3f}deg  ({time.perf_counter()-t0:.2f}s)")
        if rms > 10.0 * best[0]:
            u = best[1].copy()
            beta *= 0.5
            X_hist.clear(); F_hist.clear()
            r, f, frc = eval_u(u)
            fresh = True
            continue
        if rms <= tol or rms <= rtol * rms0:
            converged = True
            break

    wall_s = time.perf_counter() - t0
    rms_b, u_b, frc_b = best
    z_out = float(u_b[2 * NF]) if free_heave_pitch else 0.0
    th_out = float(u_b[2 * NF + 1] / L_th) if free_heave_pitch else 0.0
    return dict(
        converged=converged, iters=iters_done, wall_s=wall_s,
        rms0=rms0, rms=rms_b, R=-float(frc_b[0]), forces=frc_b,
        eta=u_b[:NF].reshape(solver.Nx, solver.Ny),
        z=z_out, pitch=th_out,
    )


# ---------------------------------------------------------------------------
# Tests 4.1 – 4.3
# ---------------------------------------------------------------------------
def run_kelvin_unit_test(lib: ctypes.CDLL):
    print("\n================ TEST 4.1: FLAT-TANK GPU KELVIN PRECONDITIONER IDENTITY ================")
    x = stretched_nodes(-3.0, 2.0, 0.08, core=(-1.5, 1.0), ratio=1.1)
    y = stretched_nodes(0.0, 1.5, 0.08, core=(0.0, 0.6), ratio=1.1)
    sig = sigma_nodes_stretched(14, ratio=1.10)
    Nx, Ny, Nz = len(x), len(y), len(sig)
    h = 0.8
    U = 1.2

    rng = np.random.default_rng(3)
    def smooth4(a):
        b = a.copy()
        for _ in range(4):
            b[1:-1, :] = 0.25 * (b[:-2, :] + 2.0 * b[1:-1, :] + b[2:, :])
            b[:, 1:-1] = 0.25 * (b[:, :-2] + 2.0 * b[:, 1:-1] + b[:, 2:])
        return b

    v_eta = smooth4(rng.standard_normal((Nx, Ny)))
    v_phi = smooth4(rng.standard_normal((Nx, Ny)))
    amp = 1e-5  # small enough that O(|amp|) transverse upwind |phi_y|*D4_y vanishes, well above F32 floor

    nu = relaxation_coeff(x, y, nu_max=4.0, xmin=1.0, xmax=0.8)
    db = bake_dummy_far_brick()
    sim = MetalSteadySolver(lib, x, y, sig, h, db, nu, U, upwind=1.0, rtol=1e-7, max_it=60, use_cross=0, has_hull=False)
    _, _, d_eta_p, d_phi_p, _ = sim.eval_and_precond(amp * v_eta, amp * v_phi, do_forces=False, do_precond=True)
    _, _, d_eta_m, d_phi_m, _ = sim.eval_and_precond(-amp * v_eta, -amp * v_phi, do_forces=False, do_precond=True)
    sim.close()

    d_eta = 0.5 * (d_eta_p - d_eta_m) / amp
    d_phi = 0.5 * (d_phi_p - d_phi_m) * U / amp
    e_eta = float(np.linalg.norm(d_eta - v_eta.ravel())) / float(np.linalg.norm(v_eta))
    e_phi = float(np.linalg.norm(d_phi - v_phi.ravel())) / float(np.linalg.norm(v_phi))
    print(f"  [Flat tank {Nx}x{Ny}x{Nz}, x-sponges, F32 Metal] ||P(Jv)_eta - v_eta||/||v|| = {e_eta:.3e}  phi = {e_phi:.3e}")
    assert e_eta < 2e-3 and e_phi < 2e-3
    print("  >> TEST 4.1 PASSED (exact discrete FV Jacobian inverse on GPU)!")


def wigley_wetted_area(L=2.0, B=0.2, T=0.125):
    xi = np.linspace(-1.0, 1.0, 401)
    zt = np.linspace(-1.0, 0.0, 201)
    XI, ZT = np.meshgrid(xi, zt, indexing="ij")
    dydx = (B / L) * (-2.0 * XI) * (1.0 - ZT * ZT)
    dydz = (B / (2.0 * T)) * (1.0 - XI * XI) * (-2.0 * ZT)
    return 2.0 * float(np.trapezoid(np.trapezoid(np.sqrt(1.0 + dydx ** 2 + dydz ** 2), zt * T, axis=1), xi * (0.5 * L), axis=0))


def run_wigley_free_steady(lib: ctypes.CDLL, brick_h: float = 0.0025):
    L, B, T = 2.0, 0.2, 0.125
    S_wet = wigley_wetted_area(L, B, T)
    M = RHO * (4.0 / 9.0) * L * B * T
    A_wp = (2.0 / 3.0) * L * B
    I_L = (1.0 / 15.0) * B * (L ** 3) / 2.0
    zG0 = -0.02
    fn = 0.30
    U = fn * math.sqrt(GRAV * L)
    xw, yw, sigw, h = build_hullwave_wigley_grid(0.04, avoid_hull_x=True)
    nu = relaxation_coeff(xw, yw, nu_max=4.0, xmin=1.2, xmax=1.2, ymin=1.2, ymax=1.2)
    wb = bake_wigley_brick(fine_spacing=brick_h)

    print(f"\n================ TEST 4.2: FREE-TRIM WIGLEY STEADY EQUILIBRIUM (Fn=0.30, 40mm, {len(xw)}x{len(yw)}x{len(sigw)}={len(xw)*len(yw)*len(sigw)//1000}k) ================")
    sim = MetalSteadySolver(lib, xw, yw, sigw, h, wb, nu, U, xG0=(0.0, 0.0, zG0), pivot=(0.0, 0.0, zG0), upwind=1.0, rtol=1e-7, max_it=35, use_cross=1)
    res = solve_steady_anderson(sim, free_heave_pitch=True, mass=M, A_wp=A_wp, I_L=I_L, maxiter=35, depth=8, mixing=0.85, tol=2e-5, rtol=3e-3, verbose=True)
    tm = sim.get_timing()
    sim.close()

    Cw = res["R"] / (0.5 * RHO * U * U * S_wet)
    ne = max(1.0, tm[6])
    print(
        f"  >> STEADY FREE-TRIM (converged={res['converged']}, {res['iters']} iters in {res['wall_s']:.2f}s + kelvin {sim.t_kelvin_build:.2f}s): "
        f"R={res['R']:.4f} N  C_w={Cw*1e3:.3f}e-3  sinkage={res['z']*1e3:+.2f} mm  trim={math.degrees(res['pitch']):+.3f} deg  "
        f"(rms {res['rms0']:.2e} -> {res['rms']:.2e} m)"
    )
    print(
        f"  >> Per eval ({ne:.0f} evals, unconv_pcg={int(tm[7])}/{int(tm[6])}): asm={tm[0]/ne:.2f}ms mg={tm[1]/ne:.2f}ms sol={tm[2]/ne:.2f}ms "
        f"fs={tm[3]/ne:.2f}ms frc={tm[4]/ne:.2f}ms kelv={tm[5]/ne:.2f}ms"
    )
    assert res["converged"], f"Free-trim Fn=0.30 did not converge (rms={res['rms']:.2e})"
    assert 1.5e-3 <= Cw <= 2.3e-3, f"Free-trim C_w={Cw*1e3:.3f}e-3 out of expected range"
    assert -7.0 <= res["z"] * 1e3 <= -3.0, f"Free-trim sinkage={res['z']*1e3:+.2f} mm out of expected range"
    return res


def build_wigley_grid_face_aligned(delta: float):
    """Wigley grid with x=+-1.0 and y=0.0 strictly on cell faces (no node on keel medial axis)."""
    xw, _, sigw, h = build_hullwave_wigley_grid(delta, avoid_hull_x=True)
    nhalf = max(2, int(round(0.9 / delta)))
    yc = (np.arange(-nhalf, nhalf) + 0.5) * delta
    ratio = 1.06
    left, cur, step = [], float(yc[0]), delta * ratio
    while cur - step > -2.4 + 0.5 * step:
        cur -= step; left.append(cur); step *= ratio
    left.append(-2.4); left.reverse()
    right, cur, step = [], float(yc[-1]), delta * ratio
    while cur + step < 2.4 - 0.5 * step:
        cur += step; right.append(cur); step *= ratio
    right.append(2.4)
    yw = np.concatenate([left, yc, right])
    return xw, yw, sigw, h


def run_kajitani_steady_sweep(lib: ctypes.CDLL, delta: float = 0.04, brick_h: float = 0.0025, free_heave_pitch: bool = False):
    L, B, T = 2.0, 0.2, 0.125
    S_wet = wigley_wetted_area(L, B, T)
    M = RHO * (4.0 / 9.0) * L * B * T
    A_wp = (2.0 / 3.0) * L * B
    I_L = (1.0 / 15.0) * B * (L ** 3) / 2.0
    zG0 = -0.02 if free_heave_pitch else 0.0
    xw, yw, sigw, h = build_wigley_grid_face_aligned(delta)
    Nx, Ny, Nz = len(xw), len(yw), len(sigw)
    nu = relaxation_coeff(xw, yw, nu_max=4.0, xmin=1.2, xmax=1.2, ymin=1.2, ymax=1.2)
    t_b0 = time.perf_counter()
    wb = bake_wigley_brick(fine_spacing=brick_h)
    mode_tag = "FREE-TRIM" if free_heave_pitch else "CAPTIVE"
    print(f"\n================ TEST 4.3 ({mode_tag}): KAJITANI (1983) 6-SPEED STEADY SWEEP (delta={delta*1e3:.0f}mm, {Nx}x{Ny}x{Nz}={Nx*Ny*Nz//1000}k, brick={brick_h*1e3:.2f}mm, baked {time.perf_counter()-t_b0:.1f}s) ================")

    # All 6 Kajitani (1983) speeds from HULLWAVE_COMPARISON.md: (Fn, Tank, HW_40mm, HW_25mm)
    refs = [
        (0.250, 1.03, 0.91, 1.22),
        (0.267, 1.12, 0.85, float("nan")),
        (0.289, 1.47, 1.39, 1.75),
        (0.316, 1.75, 1.94, 1.88),
        (0.354, 1.72, 1.63, float("nan")),
        (0.408, 2.69, 2.56, 2.57),
    ]
    rows = []
    for fn, tank_cw, hw40, hw25 in refs:
        U = fn * math.sqrt(GRAV * L)
        sim = MetalSteadySolver(lib, xw, yw, sigw, h, wb, nu, U, xG0=(0.0, 0.0, zG0), pivot=(0.0, 0.0, zG0), upwind=1.0, rtol=1e-7, max_it=35, use_cross=1)
        res = solve_steady_anderson(
            sim, free_heave_pitch=free_heave_pitch, mass=M, A_wp=A_wp, I_L=I_L,
            maxiter=35, depth=8, mixing=0.85, tol=2e-5, rtol=3e-3, verbose=False,
        )
        tm = sim.get_timing()
        sim.close()
        Cw = res["R"] / (0.5 * RHO * U * U * S_wet)
        eta_max = float(np.max(np.abs(res["eta"]))) * 1e3
        ne = max(1.0, tm[6])
        n_nc = int(tm[7])
        rows.append((
            fn, tank_cw, hw40, hw25, Cw * 1e3, res["iters"], res["converged"],
            res["wall_s"], sim.t_kelvin_build, res["rms"], n_nc, int(tm[6]),
        ))
        trim_s = f" z={res['z']*1e3:+5.2f}mm pitch={math.degrees(res['pitch']):+5.2f}deg" if free_heave_pitch else ""
        conv_s = "conv" if res["converged"] else "STALLED"
        print(
            f"  Fn={fn:.3f}: R={res['R']:.4f} N  C_w={Cw*1e3:5.2f}e-3 (Tank {tank_cw:4.2f}, {(Cw*1e3/tank_cw-1)*100:+5.1f}%)  "
            f"|eta|={eta_max:4.1f}mm{trim_s}  iters={res['iters']:2d} [{conv_s}]  rms={res['rms0']:.1e}->{res['rms']:.1e}  "
            f"solve={res['wall_s']:.2f}s (kelv_b={sim.t_kelvin_build:.2f}s, sol={tm[2]/ne:.1f}ms, kv={tm[5]/ne:.1f}ms, unconv_pcg={n_nc}/{int(tm[6])})"
        )

    print(f"\n  {'Fn':>6s} | {'Tank':>6s} | {'HW 40mm':>7s} | {'HW 25mm':>7s} | {'Steady CC':>9s} | {'vs Tank':>7s} | {'Conv':>4s} | {'Iters':>5s} | {'Solve s':>7s} | {'UnconvPCG':>9s}")
    for fn, tank_cw, hw40, hw25, our_cw, iters, conv, wall_s, _, rms, n_nc, n_ev in rows:
        h25s = f"{hw25:7.2f}" if not math.isnan(hw25) else "    n/a"
        cs = "yes" if conv else "NO"
        print(f"  {fn:6.3f} | {tank_cw:6.2f} | {hw40:7.2f} | {h25s} | {our_cw:9.2f} | {(our_cw/tank_cw-1)*100:+6.1f}% | {cs:>4s} | {iters:5d} | {wall_s:7.2f} | {n_nc:3d}/{n_ev:<5d}")
        assert math.isfinite(our_cw) and our_cw > 0.0, f"Fn={fn:.3f} invalid C_w={our_cw}"
        if delta >= 0.035:
            assert conv, f"40mm Fn={fn:.3f} did not converge (rms={rms:.2e})"
            rel_lim = 0.15 if free_heave_pitch else (0.10 if fn in (0.250, 0.289, 0.316, 0.354) else 0.22)
        else:
            assert conv or rms < 5e-4, f"25mm Fn={fn:.3f} diverged (rms={rms:.2e})"
            rel_lim = 0.25
        assert abs(our_cw / tank_cw - 1.0) <= rel_lim, f"Fn={fn:.3f} C_w={our_cw:.2f} vs Tank {tank_cw:.2f} exceeded ±{rel_lim*100:.0f}%"


def main():
    ap = argparse.ArgumentParser(description="Milestone 4 Direct Steady Nonlinear Wave Drag Solver Validation.")
    ap.add_argument("--skip-unit", action="store_true")
    ap.add_argument("--free-trim", action="store_true")
    ap.add_argument("--kajitani-40mm", action="store_true")
    ap.add_argument("--kajitani-25mm", action="store_true")
    ap.add_argument("--free-kajitani", action="store_true")
    ap.add_argument("--brick-h", type=float, default=0.0025)
    ap.add_argument("--build-dir", default="/tmp/hw_steady_metal_lib")
    args = ap.parse_args()

    lam_bin = find_lam_bin(ROOT)
    print(f"Using lam CLI: {lam_bin}")
    lib = build_metal_steady_lib(lam_bin, args.build_dir)

    if not args.skip_unit:
        run_kelvin_unit_test(lib)
    if args.free_trim:
        run_wigley_free_steady(lib, brick_h=args.brick_h)
    if args.kajitani_40mm:
        run_kajitani_steady_sweep(lib, delta=0.04, brick_h=args.brick_h, free_heave_pitch=False)
    if args.free_kajitani:
        run_kajitani_steady_sweep(lib, delta=0.04, brick_h=args.brick_h, free_heave_pitch=True)
    if args.kajitani_25mm:
        run_kajitani_steady_sweep(lib, delta=0.025, brick_h=args.brick_h, free_heave_pitch=False)


if __name__ == "__main__":
    main()
