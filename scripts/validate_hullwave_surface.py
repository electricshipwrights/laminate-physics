#!/usr/bin/env python3
"""
Milestone 6 Validation & Head-to-Head Benchmark Suite:
Hybrid Static Surface Quadrature + Branchless GPU Waterline Clipping + Degree-3 Harmonic WLS (`lam_hullwave`).

Compiles the M1-M4 Metal GPU kernels together with all 8 F32 surface/WLS kernels from
`lam_hullwave/hullwave_surface.lay` (using internal Metal `df64` for exact 15x15 normal-frame
degree-3 harmonic WLS linear algebra) into a single persistent in-process Metal shared library
(`libhw_surface_metal.dylib`).

Validation tests:
  - Test 6.1: Exact GPU waterline clipping & 3-pt Gauss hydrostatics (sphere, half-sphere, Wigley, green water)
  - Test 6.2: Degree-3 harmonic polynomial WLS exactness (`phi`, `grad phi`, `H*n`) on stretched curved 3D sigma-grid
  - Test 6.3: Submerged sphere added mass A33 vs analytic (2/3)*pi*rho*a^3 & coupled release (cut-cell vs surface+WLS)
  - Test 6.4: Kajitani (1983) Wigley steady wave drag Cw(Fn) (captive + free heave/pitch, cut-cell vs surface+WLS)
  - Test 6.5: Wigley IV head-wave seakeeping RAOs vs Journee (1992) (cut-cell vs surface+WLS)
  - Test 6.6 (--cad): DTMB 5415 real CAD hull hydrostatics & steady nonlinear wave drag (Fn = 0.28, 0.41)
  - Test 6.7: Southampton NPL 4b transom-stern hull (Molland 1994, Fn = 0.25..0.45, built-in offsets)
  - Test 6.8 (--cad): KCS Tokyo 2015 real CAD hull hydrostatics, sinkage/trim & wave drag (Fn = 0.195..0.282)
"""
from __future__ import annotations

import argparse
import ctypes
import json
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
    bake_sphere_brick,
    bake_wigley_brick,
    pack_brick_meta,
    sigma_nodes_stretched,
    stretched_nodes,
)
from validate_hullwave_rk4 import (
    GRAV,
    RHO,
    _make_kernel_unit_m,
    build_hstencil,
    build_hullwave_wigley_grid,
    build_wsig,
    relaxation_coeff,
)
from validate_hullwave_steady import (
    build_kelvin_precond_data,
    build_wigley_grid_face_aligned,
    solve_steady_anderson,
    wigley_wetted_area,
)


DRIVER_SURFACE_M = r"""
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
extern int k_mrhs_init(void*);
extern int k_mrhs_run(void*, void*, const int32_t*, void**, const double*, double*);
extern int k_wrhs_init(void*);
extern int k_wrhs_run(void*, void*, const int32_t*, void**, const double*, double*);
extern int k_itgt_init(void*);
extern int k_itgt_run(void*, void*, const int32_t*, void**, const double*, double*);
extern int k_iwrhs_init(void*);
extern int k_iwrhs_run(void*, void*, const int32_t*, void**, const double*, double*);
extern int k_p0rhs_init(void*);
extern int k_p0rhs_run(void*, void*, const int32_t*, void**, const double*, double*);
extern int k_mw_init(void*);
extern int k_mw_run(void*, void*, const int32_t*, void**, const double*, double*);

extern int k_clip_init(void*);
extern int k_clip_run(void*, void*, const int32_t*, void**, const double*, double*);
extern int k_hyd_init(void*);
extern int k_hyd_run(void*, void*, const int32_t*, void**, const double*, double*);
extern int k_sq_init(void*);
extern int k_sq_run(void*, void*, const int32_t*, void**, const double*, double*);
extern int k_cq_init(void*);
extern int k_cq_run(void*, void*, const int32_t*, void**, const double*, double*);
extern int k_wls_init(void*);
extern int k_wls_run(void*, void*, const int32_t*, void**, const double*, double*);
extern int k_sfrc_init(void*);
extern int k_sfrc_run(void*, void*, const int32_t*, void**, const double*, double*);
extern int k_sp0q_init(void*);
extern int k_sp0q_run(void*, void*, const int32_t*, void**, const double*, double*);
extern int k_sfrcw_init(void*);
extern int k_sfrcw_run(void*, void*, const int32_t*, void**, const double*, double*);
extern int k_smw_init(void*);
extern int k_smw_run(void*, void*, const int32_t*, void**, const double*, double*);
extern int k_smq_init(void*);
extern int k_smq_run(void*, void*, const int32_t*, void**, const double*, double*);
extern int k_smww_init(void*);
extern int k_smww_run(void*, void*, const int32_t*, void**, const double*, double*);
extern int k_wp0_init(void*);
extern int k_wp0_run(void*, void*, const int32_t*, void**, const double*, double*);

extern int k_vlm_xf_init(void*);
extern int k_vlm_xf_run(void*, void*, const int32_t*, void**, const double*, double*);
extern int k_vlm_gam_init(void*);
extern int k_vlm_gam_run(void*, void*, const int32_t*, void**, const double*, double*);
extern int k_vlm_am_init(void*);
extern int k_vlm_am_run(void*, void*, const int32_t*, void**, const double*, double*);
extern int k_vlm_frc_init(void*);
extern int k_vlm_frc_run(void*, void*, const int32_t*, void**, const double*, double*);
extern int k_vlm_efs_init(void*);
extern int k_vlm_efs_run(void*, void*, const int32_t*, void**, const double*, double*);
extern int k_vlm_ep_init(void*);
extern int k_vlm_ep_run(void*, void*, const int32_t*, void**, const double*, double*);
extern int k_vlm_crhs_init(void*);
extern int k_vlm_crhs_run(void*, void*, const int32_t*, void**, const double*, double*);
extern int k_vlm_igv_init(void*);
extern int k_vlm_igv_run(void*, void*, const int32_t*, void**, const double*, double*);
extern int k_vlm_wk_init(void*);
extern int k_vlm_wk_run(void*, void*, const int32_t*, void**, const double*, double*);

static id<MTLDevice> g_dev = nil;
static id<MTLCommandQueue> g_queue = nil;
static int g_inited = 0;

int hw_surf_init(void) {
    if (g_inited) return 0;
    @autoreleasepool {
        g_dev = MTLCreateSystemDefaultDevice();
        if (!g_dev) return 1;
        g_queue = [g_dev newCommandQueue];
        if (!g_queue) return 2;
        void* dp = (__bridge void*)g_dev;
        int rc = 0;
        if ((rc = k_asm_init(dp)))   return 100 + rc;
        if ((rc = k_mg_init(dp)))    return 200 + rc;
        if ((rc = k_sol_init(dp)))   return 300 + rc;
        if ((rc = k_wp_init(dp)))    return 400 + rc;
        if ((rc = k_rhs_init(dp)))   return 500 + rc;
        if ((rc = k_fs_init(dp)))    return 600 + rc;
        if ((rc = k_frc_init(dp)))   return 700 + rc;
        if ((rc = k_sres_init(dp)))  return 800 + rc;
        if ((rc = k_kelv_init(dp)))  return 900 + rc;
        if ((rc = k_wpf_init(dp)))   return 1000 + rc;
        if ((rc = k_mrhs_init(dp)))  return 1100 + rc;
        if ((rc = k_wrhs_init(dp)))  return 1200 + rc;
        if ((rc = k_itgt_init(dp)))  return 1240 + rc;
        if ((rc = k_iwrhs_init(dp))) return 1260 + rc;
        if ((rc = k_p0rhs_init(dp))) return 1300 + rc;
        if ((rc = k_mw_init(dp)))    return 1400 + rc;
        if ((rc = k_clip_init(dp)))  return 1500 + rc;
        if ((rc = k_hyd_init(dp)))   return 1600 + rc;
        if ((rc = k_sq_init(dp)))    return 1700 + rc;
        if ((rc = k_cq_init(dp)))    return 1800 + rc;
        if ((rc = k_wls_init(dp)))   return 1900 + rc;
        if ((rc = k_sfrc_init(dp)))  return 2000 + rc;
        if ((rc = k_sp0q_init(dp)))  return 2020 + rc;
        if ((rc = k_sfrcw_init(dp))) return 2040 + rc;
        if ((rc = k_smw_init(dp)))   return 2100 + rc;
        if ((rc = k_smq_init(dp)))   return 2150 + rc;
        if ((rc = k_smww_init(dp)))  return 2180 + rc;
        if ((rc = k_wp0_init(dp)))   return 2200 + rc;
        if ((rc = k_vlm_xf_init(dp)))   return 2300 + rc;
        if ((rc = k_vlm_gam_init(dp)))  return 2310 + rc;
        if ((rc = k_vlm_am_init(dp)))   return 2320 + rc;
        if ((rc = k_vlm_frc_init(dp)))  return 2330 + rc;
        if ((rc = k_vlm_efs_init(dp)))  return 2340 + rc;
        if ((rc = k_vlm_ep_init(dp)))   return 2345 + rc;
        if ((rc = k_vlm_crhs_init(dp))) return 2350 + rc;
        if ((rc = k_vlm_igv_init(dp)))  return 2360 + rc;
        if ((rc = k_vlm_wk_init(dp)))   return 2370 + rc;
        g_inited = 1;
        return 0;
    }
}

static id<MTLBuffer> mk_buf(size_t nbytes) {
    return [g_dev newBufferWithLength:(nbytes > 0 ? nbytes : 4u) options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> mk_buf_copy(const void* data, size_t nbytes) {
    id<MTLBuffer> b = mk_buf(nbytes);
    if (data && nbytes > 0) memcpy([b contents], data, nbytes);
    return b;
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
        m[0] = cx0; m[1] = cx1; m[2] = cy0; m[3] = cy1; m[4] = cz0; m[5] = cz1;
        m[6] = (act > 0.5f && d > 1e-14f) ? d : 1.0f;
        m[7] = (act > 0.5f && d > 1e-14f) ? (1.0f / d) : 0.0f;
        m[8] = act;
    }
}

static void extract_wp_fields(const void* wp_ptr, float* eta_out, float* phiS_out, int32_t NF) {
    const uint8_t* p = (const uint8_t*)wp_ptr;
    for (int32_t i = 0; i < NF; i++) {
        const float* fp = (const float*)(p + (size_t)i * 20u);
        eta_out[i]  = fp[0];
        phiS_out[i] = fp[1];
    }
}

// =========================================================================
// Unit Test Entrypoints
// =========================================================================
int hw_surf_unit_clip_hyd(
    int32_t NT, int32_t Nx, int32_t Ny,
    const float* tris, const float* eta, const float* x, const float* y,
    const double* xG, const double* pivot, const double* quat4,
    double rho, double grav,
    float* wet_out, double* hyd_out
) {
    @autoreleasepool {
        int32_t NT2 = 2 * NT;
        int32_t NF = Nx * Ny;
        id<MTLBuffer> btris = mk_buf_copy(tris, (size_t)NT * 13 * sizeof(float));
        id<MTLBuffer> beta  = mk_buf_copy(eta,  (size_t)NF * sizeof(float));
        id<MTLBuffer> bx    = mk_buf_copy(x,    (size_t)Nx * sizeof(float));
        id<MTLBuffer> by    = mk_buf_copy(y,    (size_t)Ny * sizeof(float));
        id<MTLBuffer> bout_s = mk_buf((size_t)NT2 * sizeof(int32_t)); memset([bout_s contents], 0, (size_t)NT2 * sizeof(int32_t));
        id<MTLBuffer> bwet  = mk_buf((size_t)NT2 * 18 * sizeof(float));

        int32_t d_clip[5] = { NT, NT2, Nx, Ny, NF };
        double sc_clip[12] = {
            xG[0], xG[1], xG[2],
            pivot[0], pivot[1], pivot[2],
            quat4[0], quat4[1], quat4[2], quat4[3],
            (double)Nx, (double)Ny
        };
        void* bufs_clip[6] = {
            (__bridge void*)btris, (__bridge void*)beta, (__bridge void*)bx,
            (__bridge void*)by, (__bridge void*)bout_s, (__bridge void*)bwet
        };
        void* dp = (__bridge void*)g_dev;
        void* qp = (__bridge void*)g_queue;
        int rc = k_clip_run(dp, qp, d_clip, bufs_clip, sc_clip, NULL);
        if (rc) return 1000 + rc;

        int32_t d_hyd[1] = { NT2 };
        double sc_hyd[5] = { xG[0], xG[1], xG[2], rho, grav };
        void* bufs_hyd[1] = { (__bridge void*)bwet };
        rc = k_hyd_run(dp, qp, d_hyd, bufs_hyd, sc_hyd, hyd_out);
        if (rc) return 2000 + rc;
        if (wet_out) memcpy(wet_out, [bwet contents], (size_t)NT2 * 18 * sizeof(float));
        return 0;
    }
}

int hw_surf_unit_wls(
    int32_t NQ, int32_t Nx, int32_t Ny, int32_t Nz,
    const float* queries, const float* phi, const float* cutData,
    const float* eta, const float* phiS, const float* x, const float* y, const float* sig,
    double h, double radiusFactor,
    float* wls_out, double* elapsed_ms
) {
    @autoreleasepool {
        int32_t N = Nx * Ny * Nz;
        int32_t NF = Nx * Ny;
        id<MTLBuffer> bq    = mk_buf_copy(queries, (size_t)NQ * 8 * sizeof(float));
        id<MTLBuffer> bphi  = mk_buf_copy(phi,     (size_t)N * sizeof(float));
        id<MTLBuffer> bcut  = mk_buf_copy(cutData, (size_t)N * 20 * sizeof(float));
        id<MTLBuffer> beta  = mk_buf_copy(eta,     (size_t)NF * sizeof(float));
        id<MTLBuffer> bphiS = mk_buf_copy(phiS,    (size_t)NF * sizeof(float));
        id<MTLBuffer> bx    = mk_buf_copy(x,       (size_t)Nx * sizeof(float));
        id<MTLBuffer> by    = mk_buf_copy(y,       (size_t)Ny * sizeof(float));
        id<MTLBuffer> bsig  = mk_buf_copy(sig,     (size_t)Nz * sizeof(float));
        id<MTLBuffer> brow_s = mk_buf((size_t)NQ * 15 * sizeof(int32_t)); memset([brow_s contents], 0, (size_t)NQ * 15 * sizeof(int32_t));
        id<MTLBuffer> baug_s = mk_buf((size_t)NQ * 240 * sizeof(int32_t)); memset([baug_s contents], 0, (size_t)NQ * 240 * sizeof(int32_t));
        id<MTLBuffer> bres  = mk_buf((size_t)NQ * 14 * sizeof(float));

        int32_t dims[8] = { NQ, NQ * 15, NQ * 240, N, Nx, Ny, Nz, NF };
        double sc[16] = {
            h, radiusFactor,
            0.0, 0.0, 0.0,
            0.0, 0.0, 0.0,
            1.0, 0.0, 0.0, 0.0,
            0.0,
            (double)Nx, (double)Ny, (double)Nz
        };
        void* bufs[11] = {
            (__bridge void*)bq, (__bridge void*)bphi, (__bridge void*)bcut,
            (__bridge void*)beta, (__bridge void*)bphiS, (__bridge void*)bx,
            (__bridge void*)by, (__bridge void*)bsig, (__bridge void*)brow_s,
            (__bridge void*)baug_s, (__bridge void*)bres
        };
        void* dp = (__bridge void*)g_dev;
        void* qp = (__bridge void*)g_queue;
        int rc = k_wls_run(dp, qp, dims, bufs, sc, NULL);
        if (rc) return 3000 + rc;
        double t0 = CACurrentMediaTime();
        rc = k_wls_run(dp, qp, dims, bufs, sc, NULL);
        double t1 = CACurrentMediaTime();
        if (rc) return 3000 + rc;
        if (elapsed_ms) *elapsed_ms = (t1 - t0) * 1e3;
        memcpy(wls_out, [bres contents], (size_t)NQ * 14 * sizeof(float));
        return 0;
    }
}

// =========================================================================
// Steady Solver with Hybrid Static Surface Quadrature + Harmonic WLS
// =========================================================================
typedef struct {
    int32_t Nx, Ny, Nz, N, NF;
    int32_t d1[3], d2[3], d3[3], d4[3];
    int32_t N1, N2, N3, N4;
    int32_t P, S, C;
    int32_t NT, NT2;
    double h, grav, rho, upwind, rtol, radiusFactor;
    int32_t max_it, use_cross, has_hull, use_surface_forces;
    double brick_meta[35];
    double wls_demi_off;
    double wsig[5];
    double pivot[3];

    id<MTLBuffer> bx, by, bsig, bgrid_shape;
    id<MTLBuffer> bpool, bslots, bcoarse;
    id<MTLBuffer> bsx_idx, bsx_d1, bsx_d4, bsy_idx, bsy_d1, bsy_d4;
    id<MTLBuffer> bnu, betaT, bphiT, bsW;
    id<MTLBuffer> bcs1, bcs2, bcs3, bcs4;
    id<MTLBuffer> beta_raw, bphiS_raw, beta, bphiS, bwp;
    id<MTLBuffer> bcut, bop, bmg0, bmg1, bmg2, bmg3, bmg4;
    id<MTLBuffer> brhs, bsol_tmp, bphi, bzeroN, bzeroNF;
    id<MTLBuffer> bfs_out, bres_c, bzero_c, bd_raw, bd_out;
    id<MTLBuffer> baMat, bkInv, bvy, bvyInv, bnuM;
    id<MTLBuffer> btris, bwet, bsq, bwls, bshape_nt2, bshape_r, bshape_a;

    double last_cut_forces[10];
    double last_surf_forces[10];
    double last_hyd[11];
    int32_t last_n_wet, last_n_ok, last_wp_flips, has_wp_mask, has_transom;
    int32_t* prev_wp_layer;
    double transom_dry_frac;
    double transom_sep_frac;
    double transom_x_max;
    double transom_z_min;
    double t_asm_ms, t_sol_ms, t_surf_ms, t_kelv_ms;
    int32_t n_evals, n_noconverge;

    // Optional live two-way M7 VLM submerged lifting foil (`phi = phi_r + phi_v`)
    int32_t has_vlm, NB, NS, NW, vlm_nw_x, vlm_iters, vlm_phi_valid, vlm_qcap;
    double vlm_wake_len, vlm_wake_eps;
    id<MTLBuffer> bvlm_panels, bvlm_wpanels, bvlm_wake, bvlm_eta_eval;
    id<MTLBuffer> bvlm_gamma, bvlm_gammadot, bvlm_uext, bvlm_pts, bvlm_fs, bvlm_crhs, bphiS_r;
    id<MTLBuffer> bvlm_qpts, bvlm_qfld;
    int32_t *vlm_te_idx, *vlm_qmap;
    float *phi_top4_save;
    double last_foil_F[12];
    double last_foil_upwash;
} HwSurfSteadyCtx;

void* hw_ss_create(
    int32_t Nx, int32_t Ny, int32_t Nz,
    const float* x, const float* y, const float* sig,
    const int32_t* sx_idx, const float* sx_d1, const float* sx_d4,
    const int32_t* sy_idx, const float* sy_d1, const float* sy_d4,
    const double* wsig, const float* nu, const float* sW,
    int32_t P, const float* pool,
    int32_t S, const int32_t* slots,
    int32_t C, const float* coarse,
    const double* brick_meta, const double* pivot,
    int32_t NT, const float* tris,
    double h, double grav, double rho, double upwind, double rtol, double radiusFactor,
    int32_t max_it, int32_t use_cross, int32_t has_hull, int32_t use_surface_forces
) {
    if (!g_inited && hw_surf_init() != 0) return NULL;
    HwSurfSteadyCtx* c = (HwSurfSteadyCtx*)calloc(1, sizeof(HwSurfSteadyCtx));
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
    c->NT = NT; c->NT2 = 2 * NT;
    c->h = h; c->grav = grav; c->rho = rho; c->upwind = upwind;
    c->rtol = rtol; c->radiusFactor = radiusFactor;
    c->max_it = max_it; c->use_cross = use_cross; c->has_hull = has_hull;
    c->use_surface_forces = use_surface_forces;
    memcpy(c->brick_meta, brick_meta, 35 * sizeof(double));
    c->wls_demi_off = fabs(c->brick_meta[34]);
    memcpy(c->wsig, wsig, 5 * sizeof(double));
    memcpy(c->pivot, pivot, 3 * sizeof(double));

    c->bx = mk_buf_copy(x, (size_t)Nx * 4u);
    c->by = mk_buf_copy(y, (size_t)Ny * 4u);
    c->bsig = mk_buf_copy(sig, (size_t)Nz * 4u);
    c->bgrid_shape = mk_buf((size_t)c->N * 4u); memset([c->bgrid_shape contents], 0, (size_t)c->N * 4u);
    c->bpool = mk_buf_copy(pool, (size_t)P * 4u);
    c->bslots = mk_buf_copy(slots, (size_t)S * 4u);
    c->bcoarse = mk_buf_copy(coarse, (size_t)C * 4u);
    c->bsx_idx = mk_buf_copy(sx_idx, (size_t)Nx * 5u * 4u);
    c->bsx_d1  = mk_buf_copy(sx_d1,  (size_t)Nx * 5u * 4u);
    c->bsx_d4  = mk_buf_copy(sx_d4,  (size_t)Nx * 5u * 4u);
    c->bsy_idx = mk_buf_copy(sy_idx, (size_t)Ny * 5u * 4u);
    c->bsy_d1  = mk_buf_copy(sy_d1,  (size_t)Ny * 5u * 4u);
    c->bsy_d4  = mk_buf_copy(sy_d4,  (size_t)Ny * 5u * 4u);
    c->bnu = mk_buf_copy(nu, (size_t)c->NF * 4u);
    c->betaT = mk_buf((size_t)c->NF * 4u); memset([c->betaT contents], 0, (size_t)c->NF * 4u);
    c->bphiT = mk_buf((size_t)c->NF * 4u); memset([c->bphiT contents], 0, (size_t)c->NF * 4u);
    c->bsW = mk_buf_copy(sW, (size_t)c->NF * 4u);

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
    c->bzeroNF = mk_buf((size_t)c->NF * 4u); memset([c->bzeroNF contents], 0, (size_t)c->NF * 4u);
    c->bfs_out = mk_buf((size_t)c->NF * 12u);
    c->bres_c = mk_buf((size_t)c->NF * 8u);
    c->bzero_c = mk_buf((size_t)c->NF * 8u); memset([c->bzero_c contents], 0, (size_t)c->NF * 8u);
    c->bd_raw = mk_buf((size_t)c->NF * 8u);
    c->bd_out = mk_buf((size_t)c->NF * 8u);
    c->prev_wp_layer = (int32_t*)calloc((size_t)c->NF, sizeof(int32_t));
    c->has_wp_mask = 0;
    c->transom_dry_frac = 0.0;
    c->transom_sep_frac = 0.0;

    c->baMat  = mk_buf((size_t)Nx * (size_t)Nx * 4u);
    c->bkInv  = mk_buf((size_t)Ny * (size_t)Nx * (size_t)Nx * 4u);
    c->bvy    = mk_buf((size_t)Ny * (size_t)Ny * 4u);
    c->bvyInv = mk_buf((size_t)Ny * (size_t)Ny * 4u);
    c->bnuM   = mk_buf((size_t)Ny * 4u);

    if (NT > 0) {
        c->btris = mk_buf_copy(tris, (size_t)NT * 13u * 4u);
        c->bwet  = mk_buf((size_t)c->NT2 * 18u * 4u);
        c->bsq   = mk_buf((size_t)c->NT2 * 8u * 4u);
        c->bwls  = mk_buf((size_t)c->NT2 * 14u * 4u);
        c->bshape_nt2 = mk_buf((size_t)c->NT2 * 4u); memset([c->bshape_nt2 contents], 0, (size_t)c->NT2 * 4u);
        c->bshape_r = mk_buf((size_t)c->NT2 * 15u * 4u); memset([c->bshape_r contents], 0, (size_t)c->NT2 * 15u * 4u);
        c->bshape_a = mk_buf((size_t)c->NT2 * 240u * 4u); memset([c->bshape_a contents], 0, (size_t)c->NT2 * 240u * 4u);
        double x_lo_all = 1.0e30, x_hi_all = -1.0e30;
        double tx_min = 1.0e30, tz_min = 1.0e30, tr_v_area = 0.0;
        for (int32_t k = 0; k < NT; k++) {
            const float* tk = tris + (size_t)k * 13u;
            for (int v = 0; v < 3; v++) {
                double vx = (double)tk[3*v + 0];
                if (vx < x_lo_all) x_lo_all = vx;
                if (vx > x_hi_all) x_hi_all = vx;
            }
            int32_t fl = 0;
            memcpy(&fl, &tk[12], sizeof(int32_t));
            if ((fl & 2) != 0 && tk[9] < -0.85f) {
                double z0 = (double)tk[2], z1 = (double)tk[5], z2 = (double)tk[8];
                double z_min_t = fmin(z0, fmin(z1, z2));
                if (z_min_t < -1.0e-4) {
                    double ax = (double)(tk[3] - tk[0]), ay = (double)(tk[4] - tk[1]), az = (double)(tk[5] - tk[2]);
                    double bx = (double)(tk[6] - tk[0]), by = (double)(tk[7] - tk[1]), bz = (double)(tk[8] - tk[2]);
                    double cx = ay*bz - az*by, cy = az*bx - ax*bz, cz = ax*by - ay*bx;
                    tr_v_area += 0.5 * sqrt(cx*cx + cy*cy + cz*cz);
                    for (int v = 0; v < 3; v++) {
                        double vx = (double)tk[3*v + 0];
                        double vz = (double)tk[3*v + 2];
                        if (vx < tx_min) tx_min = vx;
                        if (vz < tz_min) tz_min = vz;
                    }
                }
            }
        }
        double L_all = fmax(x_hi_all - x_lo_all, 1.0e-3);
        c->has_transom = (tr_v_area > 2.5e-4 * L_all * L_all) ? 1 : 0;
        c->transom_x_max = tx_min + 2.5 * c->brick_meta[14];
        c->transom_z_min = tz_min - 2.0 * c->brick_meta[16];
    }
    return (void*)c;
}

void hw_ss_destroy(void* ptr) {
    if (!ptr) return;
    HwSurfSteadyCtx* c = (HwSurfSteadyCtx*)ptr;
    free(c->prev_wp_layer);
    free(c->vlm_te_idx);
    free(c->vlm_qmap);
    free(c->phi_top4_save);
    c->bvlm_panels = nil; c->bvlm_wpanels = nil; c->bvlm_wake = nil; c->bvlm_eta_eval = nil;
    c->bvlm_gamma = nil; c->bvlm_gammadot = nil; c->bvlm_uext = nil;
    c->bvlm_pts = nil; c->bvlm_fs = nil; c->bvlm_crhs = nil; c->bphiS_r = nil;
    c->bvlm_qpts = nil; c->bvlm_qfld = nil;
    c->bx = nil; c->by = nil; c->bsig = nil; c->bgrid_shape = nil;
    c->bpool = nil; c->bslots = nil; c->bcoarse = nil;
    c->bsx_idx = nil; c->bsx_d1 = nil; c->bsx_d4 = nil;
    c->bsy_idx = nil; c->bsy_d1 = nil; c->bsy_d4 = nil;
    c->bnu = nil; c->betaT = nil; c->bphiT = nil; c->bsW = nil;
    c->bcs1 = nil; c->bcs2 = nil; c->bcs3 = nil; c->bcs4 = nil;
    c->beta_raw = nil; c->bphiS_raw = nil; c->beta = nil; c->bphiS = nil; c->bwp = nil;
    c->bcut = nil; c->bop = nil; c->bmg0 = nil;
    c->bmg1 = nil; c->bmg2 = nil; c->bmg3 = nil; c->bmg4 = nil;
    c->brhs = nil; c->bsol_tmp = nil; c->bphi = nil; c->bzeroN = nil; c->bzeroNF = nil;
    c->bfs_out = nil; c->bres_c = nil; c->bzero_c = nil; c->bd_raw = nil; c->bd_out = nil;
    c->baMat = nil; c->bkInv = nil; c->bvy = nil; c->bvyInv = nil; c->bnuM = nil;
    c->btris = nil; c->bwet = nil; c->bsq = nil; c->bwls = nil;
    c->bshape_nt2 = nil; c->bshape_r = nil; c->bshape_a = nil;
    free(c);
}

void hw_ss_set_transom_bc(void* ptr, double dry_frac, double sep_frac) {
    HwSurfSteadyCtx* c = (HwSurfSteadyCtx*)ptr;
    c->transom_dry_frac = dry_frac;
    c->transom_sep_frac = sep_frac;
}

void hw_ss_set_kelvin(void* ptr, const float* aMat, const float* kInv, const float* vy, const float* vyInv, const float* nuM) {
    HwSurfSteadyCtx* c = (HwSurfSteadyCtx*)ptr;
    memcpy([c->baMat contents], aMat, (size_t)c->Nx * (size_t)c->Nx * 4u);
    memcpy([c->bkInv contents], kInv, (size_t)c->Ny * (size_t)c->Nx * (size_t)c->Nx * 4u);
    memcpy([c->bvy contents], vy, (size_t)c->Ny * (size_t)c->Ny * 4u);
    memcpy([c->bvyInv contents], vyInv, (size_t)c->Ny * (size_t)c->Ny * 4u);
    memcpy([c->bnuM contents], nuM, (size_t)c->Ny * 4u);
}

void hw_ss_reset_warm(void* ptr) {
    HwSurfSteadyCtx* c = (HwSurfSteadyCtx*)ptr;
    memset([c->bphi contents], 0, (size_t)c->N * 4u);
    if (c->has_vlm) {
        c->vlm_phi_valid = 0;
        memset([c->bvlm_gamma contents], 0, (size_t)c->NB * 4u);
        memset([c->bvlm_uext contents], 0, (size_t)c->NB * 3u * 4u);
        memset([c->bphiS_r contents], 0, (size_t)c->NF * 4u);
    }
}

void hw_ss_set_vlm_foil(
    void* ptr, int32_t NB, const float* panels_f32,
    int32_t NS, const int32_t* te_idx,
    double wake_len, double wake_eps, int32_t vlm_iters
) {
    HwSurfSteadyCtx* c = (HwSurfSteadyCtx*)ptr;
    free(c->vlm_te_idx); c->vlm_te_idx = NULL;
    free(c->vlm_qmap); c->vlm_qmap = NULL;
    free(c->phi_top4_save); c->phi_top4_save = NULL;
    c->bvlm_panels = nil; c->bvlm_wpanels = nil; c->bvlm_wake = nil; c->bvlm_eta_eval = nil;
    c->bvlm_gamma = nil; c->bvlm_gammadot = nil; c->bvlm_uext = nil;
    c->bvlm_pts = nil; c->bvlm_fs = nil; c->bvlm_crhs = nil; c->bphiS_r = nil;
    c->bvlm_qpts = nil; c->bvlm_qfld = nil;
    c->vlm_qcap = 0;

    c->has_vlm = (NB > 0 && NS > 0 && panels_f32 != NULL && te_idx != NULL) ? 1 : 0;
    c->NB = c->has_vlm ? NB : 0;
    c->NS = c->has_vlm ? NS : 0;
    c->vlm_nw_x = c->has_vlm ? 16 : 0;
    c->NW = c->NS * c->vlm_nw_x;
    c->vlm_wake_len = (wake_len > 0.0) ? wake_len : 3.0;
    c->vlm_wake_eps = (wake_eps > 0.0) ? wake_eps : 1.0e-3;
    c->vlm_iters = (vlm_iters > 0) ? vlm_iters : 12;
    c->vlm_phi_valid = 0;
    memset(c->last_foil_F, 0, sizeof(c->last_foil_F));
    c->last_foil_upwash = 0.0;
    if (!c->has_vlm) return;
    for (int32_t s = 0; s < NS; s++) {
        if (te_idx[s] < 0 || te_idx[s] >= NB) {
            c->has_vlm = 0; c->NB = 0; c->NS = 0; c->vlm_nw_x = 0; c->NW = 0;
            return;
        }
    }

    c->vlm_te_idx = (int32_t*)malloc((size_t)NS * sizeof(int32_t));
    memcpy(c->vlm_te_idx, te_idx, (size_t)NS * sizeof(int32_t));
    c->phi_top4_save = (float*)calloc((size_t)c->NF * 4u, sizeof(float));

    c->bvlm_panels   = mk_buf_copy(panels_f32, (size_t)NB * 24u * 4u);
    c->bvlm_wpanels  = mk_buf((size_t)NB * 23u * 4u);
    c->bvlm_wake     = mk_buf((size_t)c->NW * 14u * 4u); memset([c->bvlm_wake contents], 0, (size_t)c->NW * 14u * 4u);
    c->bvlm_eta_eval = mk_buf((size_t)c->NF * 4u); memset([c->bvlm_eta_eval contents], 0, (size_t)c->NF * 4u);
    c->bvlm_gamma    = mk_buf((size_t)NB * 4u); memset([c->bvlm_gamma contents], 0, (size_t)NB * 4u);
    c->bvlm_gammadot = mk_buf((size_t)NB * 4u); memset([c->bvlm_gammadot contents], 0, (size_t)NB * 4u);
    c->bvlm_uext     = mk_buf((size_t)NB * 3u * 4u); memset([c->bvlm_uext contents], 0, (size_t)NB * 3u * 4u);
    c->bvlm_pts      = mk_buf((size_t)NB * 3u * 4u);
    c->bvlm_fs       = mk_buf((size_t)c->NF * 4u * 4u); memset([c->bvlm_fs contents], 0, (size_t)c->NF * 4u * 4u);
    c->bvlm_crhs     = mk_buf((size_t)c->N * 4u); memset([c->bvlm_crhs contents], 0, (size_t)c->N * 4u);
    c->bphiS_r       = mk_buf((size_t)c->NF * 4u); memset([c->bphiS_r contents], 0, (size_t)c->NF * 4u);
}

void hw_ss_get_vlm_diag(void* ptr, double* foil_F_out, double* upwash_out) {
    HwSurfSteadyCtx* c = (HwSurfSteadyCtx*)ptr;
    if (foil_F_out) memcpy(foil_F_out, c->last_foil_F, 12 * sizeof(double));
    if (upwash_out) *upwash_out = c->last_foil_upwash;
}

static double ss_interp_eta(const HwSurfSteadyCtx* c, double xq, double yq) {
    const float* x = (const float*)[c->bx contents];
    const float* y = (const float*)[c->by contents];
    const float* eta = (const float*)[c->beta contents];
    int32_t nx = c->Nx, ny = c->Ny;
    if (nx < 2 || ny < 2) return 0.0;
    int32_t ix = 0;
    if (xq <= (double)x[0]) { ix = 0; xq = (double)x[0]; }
    else if (xq >= (double)x[nx - 1]) { ix = nx - 2; xq = (double)x[nx - 1]; }
    else {
        int32_t lo = 0, hi = nx - 1;
        while (hi - lo > 1) {
            int32_t mid = (lo + hi) >> 1;
            if ((double)x[mid] <= xq) lo = mid; else hi = mid;
        }
        ix = lo;
    }
    int32_t iy = 0;
    if (yq <= (double)y[0]) { iy = 0; yq = (double)y[0]; }
    else if (yq >= (double)y[ny - 1]) { iy = ny - 2; yq = (double)y[ny - 1]; }
    else {
        int32_t lo = 0, hi = ny - 1;
        while (hi - lo > 1) {
            int32_t mid = (lo + hi) >> 1;
            if ((double)y[mid] <= yq) lo = mid; else hi = mid;
        }
        iy = lo;
    }
    double dx = (double)x[ix + 1] - (double)x[ix];
    double dy = (double)y[iy + 1] - (double)y[iy];
    double tx = (dx > 1.0e-12) ? (xq - (double)x[ix]) / dx : 0.0;
    double ty = (dy > 1.0e-12) ? (yq - (double)y[iy]) / dy : 0.0;
    if (tx < 0.0) tx = 0.0; else if (tx > 1.0) tx = 1.0;
    if (ty < 0.0) ty = 0.0; else if (ty > 1.0) ty = 1.0;
    double e00 = (double)eta[ix * ny + iy];
    double e10 = (double)eta[(ix + 1) * ny + iy];
    double e01 = (double)eta[ix * ny + (iy + 1)];
    double e11 = (double)eta[(ix + 1) * ny + (iy + 1)];
    return (1.0 - tx) * ((1.0 - ty) * e00 + ty * e01) + tx * ((1.0 - ty) * e10 + ty * e11);
}

// Constant-depth-fraction free-surface-conforming steady trailing vortex sheet:
// In steady potential flow the shed vortex sheet is a material stream surface that cannot
// cross `z = eta(x, y)`. Mapping each TE vertex to its constant depth fraction
// `zfrac = (z_te + h) / (h + eta(x_te, y_te))` in `[0, 1]` keeps the trailing wake strictly
// submerged under downstream stern wave troughs (eliminating unphysical wake-surface piercing
// singularities) while reducing identically to a horizontal horseshoe wake when `eta == 0`.
static void ss_update_steady_wake(HwSurfSteadyCtx* c, double c_foil) {
    const float* wp = (const float*)[c->bvlm_wpanels contents];
    const float* gam = (const float*)[c->bvlm_gamma contents];
    const float* x_arr = (const float*)[c->bx contents];
    float* wk = (float*)[c->bvlm_wake contents];
    double wlen = c->vlm_wake_len;
    float weps = (float)c->vlm_wake_eps;
    int32_t nwx = c->vlm_nw_x;
    int32_t n_in = (nwx > 1) ? (nwx - 1) : 1;
    double x_outflow = (double)x_arr[0] - 0.10;
    double wake_clear = 0.25 * c_foil;
    for (int32_t s = 0; s < c->NS; s++) {
        int32_t k = c->vlm_te_idx[s];
        const float* p2 = wp + 23 * k + 6;
        const float* p3 = wp + 23 * k + 9;
        double x3 = (double)p3[0], y3 = (double)p3[1], z3 = (double)p3[2];
        double x2 = (double)p2[0], y2 = (double)p2[1], z2 = (double)p2[2];
        double eta3 = ss_interp_eta(c, x3, y3);
        double eta2 = ss_interp_eta(c, x2, y2);
        double h3 = c->h + eta3; if (h3 < 1.0e-3) h3 = 1.0e-3;
        double h2 = c->h + eta2; if (h2 < 1.0e-3) h2 = 1.0e-3;
        double zfrac3 = (z3 + c->h) / h3;
        double zfrac2 = (z2 + c->h) / h2;
        double zfmax3 = 1.0 - fmin(wake_clear, 0.25 * h3) / h3;
        double zfmax2 = 1.0 - fmin(wake_clear, 0.25 * h2) / h2;
        if (zfrac3 < 0.05) zfrac3 = 0.05; else if (zfrac3 > zfmax3) zfrac3 = zfmax3;
        if (zfrac2 < 0.05) zfrac2 = 0.05; else if (zfrac2 > zfmax2) zfrac2 = zfmax2;

        double x3_dom = fmin(x_outflow, x3 - 0.25);
        double x2_dom = fmin(x_outflow, x2 - 0.25);
        double x3_far = fmin(x3 - wlen, x3_dom - 1.0);
        double x2_far = fmin(x2 - wlen, x2_dom - 1.0);

        double xp3 = x3, zp3 = z3;
        double xp2 = x2, zp2 = z2;
        for (int32_t m = 0; m < nwx; m++) {
            double xn3, zn3, xn2, zn2;
            if (m < n_in) {
                double u = (double)(m + 1) / (double)n_in;
                double frac = 0.5 * u + 0.5 * u * u; // clustered near-wake spacing behind TE
                xn3 = x3 + frac * (x3_dom - x3);
                xn2 = x2 + frac * (x2_dom - x2);
                zn3 = -c->h + (c->h + ss_interp_eta(c, xn3, y3)) * zfrac3;
                zn2 = -c->h + (c->h + ss_interp_eta(c, xn2, y2)) * zfrac2;
            } else {
                xn3 = x3_far; zn3 = zp3;
                xn2 = x2_far; zn2 = zp2;
            }
            float* r = wk + 14 * (s * nwx + m);
            r[0] = (float)xp3; r[1] = (float)y3; r[2] = (float)zp3;
            r[3] = (float)xp2; r[4] = (float)y2; r[5] = (float)zp2;
            r[6] = (float)xn2; r[7] = (float)y2; r[8] = (float)zn2;
            r[9] = (float)xn3; r[10] = (float)y3; r[11] = (float)zn3;
            r[12] = gam[k];
            r[13] = weps;
            xp3 = xn3; zp3 = zn3;
            xp2 = xn2; zp2 = zn2;
        }
    }
}

static int ss_solve_gamma_steady(HwSurfSteadyCtx* c, const double xG[3], double U) {
    void* dp = (__bridge void*)g_dev;
    void* qp = (__bridge void*)g_queue;
    int32_t d_gam[2] = { c->NB, c->NW };
    double sc_gam[11] = {
        xG[0], xG[1], xG[2],
        U, 0.0, 0.0,
        0.0, 0.0, 0.0,
        0.0, 0.0
    };
    void* b_gam[4] = {
        (__bridge void*)c->bvlm_wpanels, (__bridge void*)c->bvlm_wake,
        (__bridge void*)c->bvlm_uext, (__bridge void*)c->bvlm_gamma
    };
    float* gam = (float*)[c->bvlm_gamma contents];
    float* wk = (float*)[c->bvlm_wake contents];
    float* prev_te = (float*)malloc((size_t)c->NS * sizeof(float));
    if (!prev_te) return 3829;
    int rc = 0;
    for (int sub = 0; sub < 12; sub++) {
        float prev_max = 1.0e-6f;
        for (int32_t s = 0; s < c->NS; s++) {
            float g = gam[c->vlm_te_idx[s]];
            prev_te[s] = g;
            if (fabsf(g) > prev_max) prev_max = fabsf(g);
        }
        rc = k_vlm_gam_run(dp, qp, d_gam, b_gam, sc_gam, NULL);
        if (rc) break;
        float diff_max = 0.0f;
        for (int32_t s = 0; s < c->NS; s++) {
            float g_new = gam[c->vlm_te_idx[s]];
            for (int32_t m = 0; m < c->vlm_nw_x; m++) {
                wk[14 * (s * c->vlm_nw_x + m) + 12] = g_new;
            }
            float d = fabsf(g_new - prev_te[s]);
            if (d > diff_max) diff_max = d;
        }
        if (sub >= 1 && diff_max <= 1.0e-6f * prev_max) break;
    }
    free(prev_te);
    return rc;
}

static int ss_run_pcg(HwSurfSteadyCtx* c, const double xG[3], double U, id<MTLBuffer> bphiS_top) {
    void* dp = (__bridge void*)g_dev;
    void* qp = (__bridge void*)g_queue;
    double rtol_f32 = (c->rtol < 2.0e-6) ? 2.0e-6 : c->rtol;
    int32_t d_sol[5] = { c->N, c->N1, c->N2, c->N3, c->N4 };
    double sc_sol[6] = { (double)c->Nx, (double)c->Ny, (double)c->Nz, (double)c->use_cross, rtol_f32, (double)c->max_it };
    void* b_sol[8] = {
        (__bridge void*)c->bop, (__bridge void*)c->bmg1, (__bridge void*)c->bmg2, (__bridge void*)c->bmg3, (__bridge void*)c->bmg4,
        (__bridge void*)c->brhs, (__bridge void*)c->bphi, (__bridge void*)c->bsol_tmp
    };
    int rc = k_sol_run(dp, qp, d_sol, b_sol, sc_sol, NULL);
    if (rc != 0) {
        int32_t d_rhs[2] = { c->N, c->NF };
        double sc_rhs_fb[13] = {
            U, 0.0, 0.0, 0.0, 0.0, 0.0, xG[0], xG[1], xG[2],
            (double)c->Nx, (double)c->Ny, (double)c->Nz, 0.0
        };
        void* b_rhs[3] = { (__bridge void*)c->bcut, (__bridge void*)bphiS_top, (__bridge void*)c->brhs };
        if ((rc = k_rhs_run(dp, qp, d_rhs, b_rhs, sc_rhs_fb, NULL))) return 4050 + rc;
        if (c->has_vlm && c->has_hull) {
            float* rhs_p = (float*)[c->brhs contents];
            const float* cr_p = (const float*)[c->bvlm_crhs contents];
            for (int32_t i = 0; i < c->N; i++) rhs_p[i] += cr_p[i];
        }
        memset([c->bphi contents], 0, (size_t)c->N * 4u);
        double sc_sol_fb[6] = { (double)c->Nx, (double)c->Ny, (double)c->Nz, 0.0, rtol_f32, (double)(c->max_it * 3) };
        rc = k_sol_run(dp, qp, d_sol, b_sol, sc_sol_fb, NULL);
    }
    if (rc & 0x10) c->n_noconverge += 1;
    if (rc & ~0x10) return 4100 + rc;
    {
        const float* sol_p = (const float*)[c->bsol_tmp contents];
        for (int32_t i = 0; i < c->N; i++) {
            if (!isfinite(sol_p[i])) return 4104;
        }
        memcpy([c->bphi contents], sol_p, (size_t)c->N * 4u);
    }
    {
        float* ph = (float*)[c->bphi contents];
        const float* pS = (const float*)[bphiS_top contents];
        for (int32_t ix = 0; ix < c->Nx; ix++)
            for (int32_t iy = 0; iy < c->Ny; iy++)
                ph[(ix * c->Ny + iy) * c->Nz + (c->Nz - 1)] = pS[ix * c->Ny + iy];
    }
    return 0;
}

static int ss_wls_eval_split(
    HwSurfSteadyCtx* c, int32_t nq, id<MTLBuffer> bq, id<MTLBuffer> bwls_out,
    const double xG[3], const double q[4]
) {
    void* dp = (__bridge void*)g_dev;
    void* qp = (__bridge void*)g_queue;
    int rc = 0;
    int32_t n_act = 0;
    if (c->has_vlm && nq > 0) {
        if (nq > c->vlm_qcap) {
            c->vlm_qcap = nq;
            c->bvlm_qpts = mk_buf((size_t)nq * 3u * 4u);
            c->bvlm_qfld = mk_buf((size_t)nq * 10u * 4u);
            free(c->vlm_qmap);
            c->vlm_qmap = (int32_t*)malloc((size_t)nq * sizeof(int32_t));
        }
        float* q_p = (float*)[bq contents];
        float* pt_p = (float*)[c->bvlm_qpts contents];
        for (int32_t k = 0; k < nq; k++) {
            if (q_p[k * 8 + 7] > 0.5f) {
                pt_p[n_act * 3 + 0] = q_p[k * 8 + 0];
                pt_p[n_act * 3 + 1] = q_p[k * 8 + 1];
                pt_p[n_act * 3 + 2] = q_p[k * 8 + 2];
                c->vlm_qmap[n_act] = k;
                n_act++;
            }
        }
        if (n_act > 0) {
            int32_t d_ep[3] = { c->NB, c->NW, n_act };
            void* b_ep[5] = {
                (__bridge void*)c->bvlm_wpanels, (__bridge void*)c->bvlm_gamma,
                (__bridge void*)c->bvlm_wake, (__bridge void*)c->bvlm_qpts,
                (__bridge void*)c->bvlm_qfld
            };
            if ((rc = k_vlm_ep_run(dp, qp, d_ep, b_ep, NULL, NULL))) return rc;
            const float* fld = (const float*)[c->bvlm_qfld contents];
            for (int32_t m = 0; m < n_act; m++) {
                int32_t k = c->vlm_qmap[m];
                float nx = q_p[k * 8 + 3], ny = q_p[k * 8 + 4], nz = q_p[k * 8 + 5];
                float uvn = fld[m * 10 + 1] * nx + fld[m * 10 + 2] * ny + fld[m * 10 + 3] * nz;
                q_p[k * 8 + 6] -= uvn;
            }
        }
    }

    int32_t d_wls[8] = { nq, nq * 15, nq * 240, c->N, c->Nx, c->Ny, c->Nz, c->NF };
    double sc_wls[16] = {
        c->h, c->radiusFactor,
        xG[0], xG[1], xG[2],
        c->pivot[0], c->pivot[1], c->pivot[2],
        q[0], q[1], q[2], q[3],
        c->wls_demi_off,
        (double)c->Nx, (double)c->Ny, (double)c->Nz
    };
    void* b_wls[11] = {
        (__bridge void*)bq, (__bridge void*)c->bphi, (__bridge void*)c->bcut,
        (__bridge void*)c->beta, (__bridge void*)(c->has_vlm ? c->bphiS_r : c->bphiS), (__bridge void*)c->bx,
        (__bridge void*)c->by, (__bridge void*)c->bsig, (__bridge void*)c->bshape_r,
        (__bridge void*)c->bshape_a, (__bridge void*)bwls_out
    };
    if ((rc = k_wls_run(dp, qp, d_wls, b_wls, sc_wls, NULL))) return rc;

    if (c->has_vlm && n_act > 0) {
        const float* fld = (const float*)[c->bvlm_qfld contents];
        const float* q_p = (const float*)[bq contents];
        float* wl = (float*)[bwls_out contents];
        for (int32_t m = 0; m < n_act; m++) {
            int32_t k = c->vlm_qmap[m];
            float nx = q_p[k * 8 + 3], ny = q_p[k * 8 + 4], nz = q_p[k * 8 + 5];
            float hxx = fld[m * 10 + 4], hyy = fld[m * 10 + 5], hzz = fld[m * 10 + 6];
            float hxy = fld[m * 10 + 7], hxz = fld[m * 10 + 8], hyz = fld[m * 10 + 9];
            wl[k * 14 + 0] += fld[m * 10 + 0];
            wl[k * 14 + 1] += fld[m * 10 + 1];
            wl[k * 14 + 2] += fld[m * 10 + 2];
            wl[k * 14 + 3] += fld[m * 10 + 3];
            wl[k * 14 + 4] += hxx * nx + hxy * ny + hxz * nz;
            wl[k * 14 + 5] += hxy * nx + hyy * ny + hyz * nz;
            wl[k * 14 + 6] += hxz * nx + hyz * ny + hzz * nz;
            wl[k * 14 + 7] += hxx;
            wl[k * 14 + 8] += hyy;
            wl[k * 14 + 9] += hzz;
            wl[k * 14 + 10] += hxy;
            wl[k * 14 + 11] += hxz;
            wl[k * 14 + 12] += hyz;
        }
    }
    return 0;
}

int hw_ss_eval_and_precond(
    void* ptr,
    const float* eta_in, const float* phiS_in,
    const double* xG, const double* q, double U,
    int32_t do_forces, int32_t do_precond, int32_t freeze_wp_mask,
    float* r_eta_out, float* r_phi_out,
    float* d_eta_out, float* d_phi_out,
    double* forces_out,
    double* cut_forces_out,
    double* surf_forces_out,
    double* hyd_out,
    int32_t* wls_stats_out
) {
    HwSurfSteadyCtx* c = (HwSurfSteadyCtx*)ptr;
    void* dp = (__bridge void*)g_dev;
    void* qp = (__bridge void*)g_queue;
    int rc = 0;

    c->brick_meta[24] = xG[0]; c->brick_meta[25] = xG[1]; c->brick_meta[26] = c->has_hull ? xG[2] : 1.0e6;
    c->brick_meta[27] = c->pivot[0]; c->brick_meta[28] = c->pivot[1]; c->brick_meta[29] = c->pivot[2];
    c->brick_meta[30] = q[0]; c->brick_meta[31] = q[1]; c->brick_meta[32] = q[2]; c->brick_meta[33] = q[3];
    c->brick_meta[34] = c->wls_demi_off;

    memcpy([c->beta_raw contents], eta_in, (size_t)c->NF * 4u);
    memcpy([c->bphiS_raw contents], phiS_in, (size_t)c->NF * 4u);
    memcpy([c->beta contents], eta_in, (size_t)c->NF * 4u);
    memcpy([c->bphiS contents], phiS_in, (size_t)c->NF * 4u);

    double t0 = CACurrentMediaTime();
    if (c->has_hull) {
        if (freeze_wp_mask && c->has_wp_mask) {
            // Active-set frozen-mask extension: reuse cached `wp.layer` & `wp.nh` via `hw_wp_fill_from_mask_f32`
            // so flared / overhanging hulls cannot oscillate in a TOP_S <-> TOP_E 2-cycle during inner Anderson.
            float* raw_c = (float*)[c->bd_raw contents];
            for (int32_t i = 0; i < c->NF; i++) {
                raw_c[2 * i + 0] = eta_in[i];
                raw_c[2 * i + 1] = phiS_in[i];
            }
            int32_t d_wf[3] = { c->Nx, c->Ny, c->NF };
            double sc_wf[3] = { 1.0, (double)c->Nx, (double)c->Ny };
            void* b_wf[7] = {
                (__bridge void*)c->bd_raw, (__bridge void*)c->bzero_c, (__bridge void*)c->bwp,
                (__bridge void*)c->bsW, (__bridge void*)c->bx, (__bridge void*)c->by, (__bridge void*)c->bd_out
            };
            if ((rc = k_wpf_run(dp, qp, d_wf, b_wf, sc_wf, NULL))) return 1050 + rc;
            const float* out_c = (const float*)[c->bd_out contents];
            float* ef = (float*)[c->beta contents];
            float* pf = (float*)[c->bphiS contents];
            uint8_t* wpp = (uint8_t*)[c->bwp contents];
            for (int32_t i = 0; i < c->NF; i++) {
                float ev = out_c[2 * i + 0], pv = out_c[2 * i + 1];
                ef[i] = ev; pf[i] = pv;
                float* fp = (float*)(wpp + (size_t)i * 20u);
                fp[0] = ev; fp[1] = pv;
            }
            c->last_wp_flips = 0;
        } else {
            int32_t d_wp[6] = { c->Nx, c->Ny, c->NF, c->P, c->S, c->C };
            double sc_wp[37];
            sc_wp[0] = (double)c->Nx; sc_wp[1] = (double)c->Ny;
            memcpy(sc_wp + 2, c->brick_meta, 35 * sizeof(double));
            void* b_wp[8] = {
                (__bridge void*)c->beta, (__bridge void*)c->bphiS, (__bridge void*)c->bx, (__bridge void*)c->by,
                (__bridge void*)c->bpool, (__bridge void*)c->bslots, (__bridge void*)c->bcoarse, (__bridge void*)c->bwp
            };
            if ((rc = k_wp_run(dp, qp, d_wp, b_wp, sc_wp, NULL))) return 1000 + rc;
            extract_wp_fields([c->bwp contents], (float*)[c->beta contents], (float*)[c->bphiS contents], c->NF);
            const uint8_t* wpp = (const uint8_t*)[c->bwp contents];
            int32_t flips = 0;
            for (int32_t i = 0; i < c->NF; i++) {
                int32_t lv;
                memcpy(&lv, wpp + (size_t)i * 20u + 8u, sizeof(int32_t));
                int32_t is_s = (lv == 0) ? 1 : 0;
                if (c->has_wp_mask && is_s != c->prev_wp_layer[i]) flips++;
                c->prev_wp_layer[i] = is_s;
            }
            c->last_wp_flips = flips;
            c->has_wp_mask = 1;
        }
    } else {
        uint8_t* wpp = (uint8_t*)[c->bwp contents];
        for (int32_t i = 0; i < c->NF; i++) {
            float* fp = (float*)(wpp + (size_t)i * 20u);
            int32_t* ip = (int32_t*)(wpp + (size_t)i * 20u + 8u);
            fp[0] = eta_in[i]; fp[1] = phiS_in[i]; *ip = 0; fp[3] = 0.0f; fp[4] = 0.0f;
        }
    }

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
        if ((rc = k_mg_run(dp, qp, d_mg, b_mg, sc_mg, NULL))) return 3000 + lv * 10 + rc;
    }

    if (c->has_hull && c->has_transom && c->transom_dry_frac > 1e-6) {
        // Detach ventilated stern-transom cut-cell Neumann source into the dry stern hollow (Doctors 2003).
        float* cd = (float*)[c->bcut contents];
        double r_tr = 1.0 - c->transom_dry_frac;
        if (r_tr < 0.0) r_tr = 0.0;
        double qw = q[0], qx = q[1], qy = q[2], qz = q[3];
        double rt00 = 1.0 - 2.0*(qy*qy + qz*qz), rt01 = 2.0*(qx*qy + qw*qz),       rt02 = 2.0*(qx*qz - qw*qy);
        double rt20 = 2.0*(qx*qz + qw*qy),       rt21 = 2.0*(qy*qz - qw*qx),       rt22 = 1.0 - 2.0*(qx*qx + qy*qy);
        for (int32_t idx = 0; idx < c->N; idx++) {
            float* cs = cd + (size_t)idx * 20u;
            if (cs[9] > 0.5f) {
                double nbx = rt00*(double)cs[17] + rt01*(double)cs[18] + rt02*(double)cs[19];
                if (nbx < -0.85) {
                    double dxw = (double)cs[14] - xG[0];
                    double dyw = (double)cs[15] - xG[1];
                    double dzw = (double)cs[16] - xG[2];
                    double xb_x = c->pivot[0] + rt00*dxw + rt01*dyw + rt02*dzw;
                    double xb_z = c->pivot[2] + rt20*dxw + rt21*dyw + rt22*dzw;
                    if (xb_x <= c->transom_x_max && xb_z >= c->transom_z_min) {
                        cs[11] *= (float)r_tr;
                        cs[12] *= (float)r_tr;
                        cs[13] *= (float)r_tr;
                    }
                }
            }
        }
    }
    if (c->has_vlm) {
        int32_t d_xf[1] = { c->NB };
        double sc_xf[10] = {
            xG[0], xG[1], xG[2],
            c->pivot[0], c->pivot[1], c->pivot[2],
            q[0], q[1], q[2], q[3]
        };
        void* b_xf[2] = { (__bridge void*)c->bvlm_panels, (__bridge void*)c->bvlm_wpanels };
        if ((rc = k_vlm_xf_run(dp, qp, d_xf, b_xf, sc_xf, NULL))) return 3800 + rc;

        const float* wp_v = (const float*)[c->bvlm_wpanels contents];
        float* pts_v = (float*)[c->bvlm_pts contents];
        double f_xmin = 1.0e30, f_xmax = -1.0e30, f_ymin = 1.0e30, f_ymax = -1.0e30, f_zmax = -1.0e30;
        for (int32_t k = 0; k < c->NB; k++) {
            pts_v[3 * k + 0] = wp_v[23 * k + 12];
            pts_v[3 * k + 1] = wp_v[23 * k + 13];
            pts_v[3 * k + 2] = wp_v[23 * k + 14];
            for (int v = 0; v < 4; v++) {
                double vx = (double)wp_v[23 * k + 3 * v + 0];
                double vy = (double)wp_v[23 * k + 3 * v + 1];
                double vz = (double)wp_v[23 * k + 3 * v + 2];
                if (vx < f_xmin) f_xmin = vx; if (vx > f_xmax) f_xmax = vx;
                if (vy < f_ymin) f_ymin = vy; if (vy > f_ymax) f_ymax = vy;
                if (vz > f_zmax) f_zmax = vz;
            }
        }
        // C^2-smooth, Froude-scale-invariant sub-chord vortex-sheet clearance regularization for
        // `k_vlm_efs_run`: prevents a discontinuous `+/-Gamma` solid-angle branch-cut flip when a
        // steep wave trough approaches or crosses the zero-thickness bound VLM sheet (`eta <= z_foil`).
        // Scaled strictly to the foil's characteristic chord `c_foil = max(f_xmax - f_xmin, 1e-3)`
        // (floor h0 = 0.25*c_foil, blend ceiling h1 = 2.5*h0 = 0.625*c_foil, horizontal quintic
        // pad = 2.0*c_foil). Bit-exact `eta_eval == eta` whenever submerged > 0.625*c_foil or
        // horizontally > 2*c_foil outside the foil footprint.
        double c_foil = f_xmax - f_xmin;
        if (c_foil < 1.0e-3) c_foil = 1.0e-3;
        {
            const float* x_v = (const float*)[c->bx contents];
            const float* y_v = (const float*)[c->by contents];
            const float* e_in = (const float*)[c->beta contents];
            float* e_ev = (float*)[c->bvlm_eta_eval contents];
            double h0 = 0.25 * c_foil;
            double h1 = 2.5 * h0;
            double pad = 2.0 * c_foil;
            for (int32_t ix = 0; ix < c->Nx; ix++) {
                double xi = (double)x_v[ix];
                double dx_out = 0.0;
                if (xi < f_xmin) dx_out = f_xmin - xi;
                else if (xi > f_xmax) dx_out = xi - f_xmax;
                double wx = 0.0;
                if (dx_out < pad) {
                    double rx = dx_out / pad;
                    wx = 1.0 - rx * rx * rx * (10.0 - 15.0 * rx + 6.0 * rx * rx);
                }
                for (int32_t iy = 0; iy < c->Ny; iy++) {
                    int32_t ij = ix * c->Ny + iy;
                    double ei = (double)e_in[ij];
                    if (wx > 0.0) {
                        double yi = (double)y_v[iy];
                        double dy_out = 0.0;
                        if (yi < f_ymin) dy_out = f_ymin - yi;
                        else if (yi > f_ymax) dy_out = yi - f_ymax;
                        if (dy_out < pad) {
                            double d = ei - f_zmax;
                            if (d < h1) {
                                double ry = dy_out / pad;
                                double wy = 1.0 - ry * ry * ry * (10.0 - 15.0 * ry + 6.0 * ry * ry);
                                double f_d = h0;
                                if (d > 0.0) {
                                    double t = d / h1;
                                    // Unique C^2 monotonic quintic joining (0, 0.4, 0, 0) to (1, 1, 1, 0)
                                    f_d = h1 * (0.4 + t * t * t * (2.0 - 2.0 * t + 0.6 * t * t));
                                }
                                ei = ei + (wx * wy) * (f_d - d);
                            }
                        }
                    }
                    e_ev[ij] = (float)ei;
                }
            }
        }
        ss_update_steady_wake(c, c_foil);

        int32_t max_vlm_it = c->vlm_iters;
        float* g_in = (float*)malloc((size_t)c->NB * sizeof(float));
        float* r_prev = (float*)calloc((size_t)c->NB, sizeof(float));
        double omega_aitken = 0.65;
        int has_r_prev = 0;

        for (int32_t it = 0; it < max_vlm_it; it++) {
            if (c->vlm_phi_valid) {
                int32_t d_igv[6] = { c->NB, c->N, c->Nx, c->Ny, c->Nz, c->NF };
                double sc_igv[5] = { 1.0, c->h, (double)c->Nx, (double)c->Ny, (double)c->Nz };
                void* b_igv[9] = {
                    (__bridge void*)c->bvlm_pts, (__bridge void*)c->bphi, (__bridge void*)c->bphiS_r,
                    (__bridge void*)c->bcut, (__bridge void*)c->beta, (__bridge void*)c->bx,
                    (__bridge void*)c->by, (__bridge void*)c->bsig, (__bridge void*)c->bvlm_uext
                };
                if ((rc = k_vlm_igv_run(dp, qp, d_igv, b_igv, sc_igv, NULL))) { free(g_in); free(r_prev); return 3810 + rc; }
            } else {
                memset([c->bvlm_uext contents], 0, (size_t)c->NB * 3u * 4u);
            }

            float* gam_p = (float*)[c->bvlm_gamma contents];
            memcpy(g_in, gam_p, (size_t)c->NB * sizeof(float));

            if ((rc = ss_solve_gamma_steady(c, xG, U))) { free(g_in); free(r_prev); return 3820 + rc; }

            double r_inf = 0.0, g_inf = 1.0e-6;
            double num_a = 0.0, den_a = 0.0;
            for (int32_t k = 0; k < c->NB; k++) {
                double rk = (double)gam_p[k] - (double)g_in[k];
                if (fabs(rk) > r_inf) r_inf = fabs(rk);
                if (fabs((double)gam_p[k]) > g_inf) g_inf = fabs((double)gam_p[k]);
                if (has_r_prev) {
                    double dr = rk - (double)r_prev[k];
                    num_a += (double)r_prev[k] * dr;
                    den_a += dr * dr;
                }
            }
            double w_step = 1.0;
            if (c->vlm_phi_valid) {
                if (has_r_prev && den_a > 1.0e-24) {
                    omega_aitken = -omega_aitken * (num_a / den_a);
                    if (omega_aitken < 0.20) omega_aitken = 0.20;
                    if (omega_aitken > 0.95) omega_aitken = 0.95;
                }
                w_step = omega_aitken;
                for (int32_t k = 0; k < c->NB; k++) {
                    double rk = (double)gam_p[k] - (double)g_in[k];
                    r_prev[k] = (float)rk;
                    gam_p[k] = (float)((double)g_in[k] + w_step * rk);
                }
                has_r_prev = 1;
                float* wk_p = (float*)[c->bvlm_wake contents];
                for (int32_t s = 0; s < c->NS; s++) {
                    float gs = gam_p[c->vlm_te_idx[s]];
                    for (int32_t m = 0; m < c->vlm_nw_x; m++) {
                        wk_p[14 * (s * c->vlm_nw_x + m) + 12] = gs;
                    }
                }
            }

            int32_t d_efs[5] = { c->NB, c->NW, c->NF, c->Nx, c->Ny };
            double sc_efs[1] = { (double)c->Ny };
            void* b_efs[7] = {
                (__bridge void*)c->bvlm_wpanels, (__bridge void*)c->bvlm_gamma, (__bridge void*)c->bvlm_wake,
                (__bridge void*)c->bx, (__bridge void*)c->by, (__bridge void*)c->bvlm_eta_eval, (__bridge void*)c->bvlm_fs
            };
            if ((rc = k_vlm_efs_run(dp, qp, d_efs, b_efs, sc_efs, NULL))) { free(g_in); free(r_prev); return 3830 + rc; }

            const float* pS_tot = (const float*)[c->bphiS contents];
            const float* fs_vlm = (const float*)[c->bvlm_fs contents];
            float* pS_r = (float*)[c->bphiS_r contents];
            for (int32_t ij = 0; ij < c->NF; ij++) pS_r[ij] = pS_tot[ij] - fs_vlm[4 * ij + 0];

            int32_t d_rhs[2] = { c->N, c->NF };
            double sc_rhs[13] = {
                U, 0.0, 0.0, 0.0, 0.0, 0.0, xG[0], xG[1], xG[2],
                (double)c->Nx, (double)c->Ny, (double)c->Nz, (double)c->use_cross
            };
            void* b_rhs[3] = { (__bridge void*)c->bcut, (__bridge void*)c->bphiS_r, (__bridge void*)c->brhs };
            if ((rc = k_rhs_run(dp, qp, d_rhs, b_rhs, sc_rhs, NULL))) { free(g_in); free(r_prev); return 4000 + rc; }

            if (c->has_hull) {
                int32_t d_crhs[3] = { c->N, c->NB, c->NW };
                void* b_crhs[5] = {
                    (__bridge void*)c->bcut, (__bridge void*)c->bvlm_wpanels,
                    (__bridge void*)c->bvlm_gamma, (__bridge void*)c->bvlm_wake,
                    (__bridge void*)c->bvlm_crhs
                };
                if ((rc = k_vlm_crhs_run(dp, qp, d_crhs, b_crhs, NULL, NULL))) { free(g_in); free(r_prev); return 3840 + rc; }
                float* rhs_p = (float*)[c->brhs contents];
                const float* cr_p = (const float*)[c->bvlm_crhs contents];
                for (int32_t i = 0; i < c->N; i++) rhs_p[i] += cr_p[i];
            }

            if ((rc = ss_run_pcg(c, xG, U, c->bphiS_r))) { free(g_in); free(r_prev); return rc; }
            int was_valid = c->vlm_phi_valid;
            c->vlm_phi_valid = 1;
            // Require `it >= 1` so warm-started calls always re-solve Gamma against the updated `phi_r`.
            if (was_valid && it >= 1 && r_inf <= 1.0e-5 * g_inf) break;
        }
        free(g_in);
        free(r_prev);

        // Update diagnostic `u_r = grad(phi_r)` at foil collocation points for `k_vlm_frc_run`
        // WITHOUT mutating `bvlm_gamma`, `bvlm_fs`, or `bphiS_r` so `phi_r` remains exact for `k_fs_run`.
        {
            int32_t d_igv[6] = { c->NB, c->N, c->Nx, c->Ny, c->Nz, c->NF };
            double sc_igv[5] = { 1.0, c->h, (double)c->Nx, (double)c->Ny, (double)c->Nz };
            void* b_igv[9] = {
                (__bridge void*)c->bvlm_pts, (__bridge void*)c->bphi, (__bridge void*)c->bphiS_r,
                (__bridge void*)c->bcut, (__bridge void*)c->beta, (__bridge void*)c->bx,
                (__bridge void*)c->by, (__bridge void*)c->bsig, (__bridge void*)c->bvlm_uext
            };
            if ((rc = k_vlm_igv_run(dp, qp, d_igv, b_igv, sc_igv, NULL))) return 3850 + rc;
            const float* ue = (const float*)[c->bvlm_uext contents];
            double w_sum = 0.0;
            for (int32_t k = 0; k < c->NB; k++) w_sum += (double)ue[3 * k + 2];
            c->last_foil_upwash = w_sum / (double)(c->NB > 0 ? c->NB : 1);
        }
    } else {
        int32_t d_rhs[2] = { c->N, c->NF };
        double sc_rhs[13] = {
            U, 0.0, 0.0, 0.0, 0.0, 0.0, xG[0], xG[1], xG[2],
            (double)c->Nx, (double)c->Ny, (double)c->Nz, (double)c->use_cross
        };
        void* b_rhs[3] = { (__bridge void*)c->bcut, (__bridge void*)c->bphiS, (__bridge void*)c->brhs };
        if ((rc = k_rhs_run(dp, qp, d_rhs, b_rhs, sc_rhs, NULL))) return 4000 + rc;
        if ((rc = ss_run_pcg(c, xG, U, c->bphiS))) return rc;
    }
    double t2 = CACurrentMediaTime();

    if (c->has_vlm) {
        float* ph = (float*)[c->bphi contents];
        const float* fs_vlm = (const float*)[c->bvlm_fs contents];
        const float* e_cur = (const float*)[c->beta contents];
        const float* sig_p = (const float*)[c->bsig contents];
        int32_t nz = c->Nz;
        for (int32_t ij = 0; ij < c->NF; ij++) {
            float pv = fs_vlm[4 * ij + 0];
            float wv = fs_vlm[4 * ij + 3];
            float dcol = (float)c->h + e_cur[ij];
            if (dcol < 1.0e-6f) dcol = 1.0e-6f;
            int32_t base = ij * nz;
            for (int k = 1; k <= 4 && k < nz; k++) {
                int32_t idx = base + (nz - 1 - k);
                c->phi_top4_save[4 * ij + (k - 1)] = ph[idx];
                ph[idx] += pv + dcol * sig_p[nz - 1 - k] * wv;
            }
        }
    }
    int32_t d_fs[7] = { c->N, c->Nx, c->Ny, c->Nz, c->NF, 5 * c->Nx, 5 * c->Ny };
    double sc_fs[12] = {
        c->wsig[0], c->wsig[1], c->wsig[2], c->wsig[3], c->wsig[4],
        c->h, c->grav, U, c->upwind, (double)c->Nx, (double)c->Ny, (double)c->Nz
    };
    void* b_fs[16] = {
        (__bridge void*)c->bphi, (__bridge void*)c->bcut, (__bridge void*)c->bwp,
        (__bridge void*)c->bnu, (__bridge void*)c->betaT, (__bridge void*)c->bphiT,
        (__bridge void*)c->bx, (__bridge void*)c->by, (__bridge void*)c->bsig,
        (__bridge void*)c->bsx_idx, (__bridge void*)c->bsx_d1, (__bridge void*)c->bsx_d4,
        (__bridge void*)c->bsy_idx, (__bridge void*)c->bsy_d1, (__bridge void*)c->bsy_d4,
        (__bridge void*)c->bfs_out
    };
    rc = k_fs_run(dp, qp, d_fs, b_fs, sc_fs, NULL);
    if (c->has_vlm) {
        float* ph = (float*)[c->bphi contents];
        int32_t nz = c->Nz;
        for (int32_t ij = 0; ij < c->NF; ij++) {
            int32_t base = ij * nz;
            for (int k = 1; k <= 4 && k < nz; k++) {
                ph[base + (nz - 1 - k)] = c->phi_top4_save[4 * ij + (k - 1)];
            }
        }
    }
    if (rc) return 5000 + rc;

    int32_t d_sr[1] = { c->NF };
    double sc_sr[2] = { U, c->grav };
    void* b_sr[6] = {
        (__bridge void*)c->beta_raw, (__bridge void*)c->bphiS_raw, (__bridge void*)c->bwp,
        (__bridge void*)c->bfs_out, (__bridge void*)c->bsW, (__bridge void*)c->bres_c
    };
    if ((rc = k_sres_run(dp, qp, d_sr, b_sr, sc_sr, NULL))) return 5100 + rc;
    const float* rc_ptr = (const float*)[c->bres_c contents];
    for (int32_t i = 0; i < c->NF; i++) {
        r_eta_out[i] = rc_ptr[2 * i + 0];
        r_phi_out[i] = rc_ptr[2 * i + 1];
    }

    double t3 = CACurrentMediaTime();
    if (do_forces) {
        // Cut-cell forces (baseline comparison)
        int32_t d_frc[5] = { c->N, c->Nx, c->Ny, c->Nz, c->NF };
        double sc_frc[16] = {
            c->h, c->rho, c->grav, U,
            U, 0.0, 0.0, 0.0, 0.0, 0.0, xG[0], xG[1], xG[2],
            (double)c->Nx, (double)c->Ny, (double)c->Nz
        };
        void* b_frc[8] = {
            (__bridge void*)c->bphi, (__bridge void*)c->bzeroN, (__bridge void*)c->bcut,
            (__bridge void*)(c->has_vlm ? c->bphiS_r : c->bphiS), (__bridge void*)c->beta,
            (__bridge void*)c->bx, (__bridge void*)c->by, (__bridge void*)c->bsig
        };
        if ((rc = k_frc_run(dp, qp, d_frc, b_frc, sc_frc, c->last_cut_forces))) return 6000 + rc;

        // Hybrid Static Surface Quadrature + GPU Waterline Clipping + Degree-3 Harmonic WLS
        if (c->NT > 0) {
            int32_t d_clip[5] = { c->NT, c->NT2, c->Nx, c->Ny, c->NF };
            double sc_clip[12] = {
                xG[0], xG[1], xG[2],
                c->pivot[0], c->pivot[1], c->pivot[2],
                q[0], q[1], q[2], q[3],
                (double)c->Nx, (double)c->Ny
            };
            void* b_clip[6] = {
                (__bridge void*)c->btris, (__bridge void*)c->beta, (__bridge void*)c->bx,
                (__bridge void*)c->by, (__bridge void*)c->bshape_nt2, (__bridge void*)c->bwet
            };
            if ((rc = k_clip_run(dp, qp, d_clip, b_clip, sc_clip, NULL))) return 6100 + rc;

            int32_t d_hyd[1] = { c->NT2 };
            double sc_hyd[5] = { xG[0], xG[1], xG[2], c->rho, c->grav };
            void* b_hyd[1] = { (__bridge void*)c->bwet };
            if ((rc = k_hyd_run(dp, qp, d_hyd, b_hyd, sc_hyd, c->last_hyd))) return 6200 + rc;

            int32_t d_sq[1] = { c->NT2 };
            double sc_sq[10] = { U, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, xG[0], xG[1], xG[2] };
            void* b_sq[2] = { (__bridge void*)c->bwet, (__bridge void*)c->bsq };
            if ((rc = k_sq_run(dp, qp, d_sq, b_sq, sc_sq, NULL))) return 6300 + rc;

            if ((rc = ss_wls_eval_split(c, c->NT2, c->bsq, c->bwls, xG, q))) return 6400 + rc;

            int32_t d_sfrc[6] = { c->NT2, c->N, c->Nx, c->Ny, c->Nz, c->NF };
            // hw_surf_forces_f32 scalar args: usePsi0(I32), h, rho, grav, uFrame, transomDryFrac, transomSepFrac, xG(3), dims(3) = 13 doubles
            double sc_sfrc[13] = {
                0.0, c->h, c->rho, c->grav, U, c->transom_dry_frac, c->transom_sep_frac,
                xG[0], xG[1], xG[2],
                (double)c->Nx, (double)c->Ny, (double)c->Nz
            };
            void* b_sfrc[9] = {
                (__bridge void*)c->bwet, (__bridge void*)c->bwls, (__bridge void*)c->bzeroN,
                (__bridge void*)c->bzeroNF, (__bridge void*)c->bcut, (__bridge void*)c->beta,
                (__bridge void*)c->bx, (__bridge void*)c->by, (__bridge void*)c->bsig
            };
            if ((rc = k_sfrc_run(dp, qp, d_sfrc, b_sfrc, sc_sfrc, c->last_surf_forces))) return 6500 + rc;

            const float* wt_p = (const float*)[c->bwet contents];
            const float* wl_p = (const float*)[c->bwls contents];
            int32_t nwet = 0, nok = 0;
            for (int32_t k = 0; k < c->NT2; k++) {
                if (wt_p[k * 18 + 15] > 1e-14f) {
                    nwet++;
                    int32_t okv;
                    memcpy(&okv, &wl_p[k * 14 + 13], sizeof(int32_t));
                    if (okv != 0) nok++;
                }
            }
            c->last_n_wet = nwet;
            c->last_n_ok = nok;
        }
        if (c->has_vlm) {
            int32_t d_vfrc[2] = { c->NB, c->NW };
            double sc_vfrc[12] = {
                xG[0], xG[1], xG[2],
                U, 0.0, 0.0,
                0.0, 0.0, 0.0,
                c->rho, 0.0, 0.0
            };
            void* b_vfrc[5] = {
                (__bridge void*)c->bvlm_wpanels, (__bridge void*)c->bvlm_gamma,
                (__bridge void*)c->bvlm_gammadot, (__bridge void*)c->bvlm_wake,
                (__bridge void*)c->bvlm_uext
            };
            if ((rc = k_vlm_frc_run(dp, qp, d_vfrc, b_vfrc, sc_vfrc, c->last_foil_F))) return 6600 + rc;
        }
        if (cut_forces_out) memcpy(cut_forces_out, c->last_cut_forces, 10 * sizeof(double));
        if (surf_forces_out) memcpy(surf_forces_out, c->last_surf_forces, 10 * sizeof(double));
        if (hyd_out) memcpy(hyd_out, c->last_hyd, 11 * sizeof(double));
        if (wls_stats_out) {
            wls_stats_out[0] = c->last_n_wet;
            wls_stats_out[1] = c->last_n_ok;
            wls_stats_out[2] = c->last_wp_flips;
        }
        if (forces_out) {
            const double* src = (c->use_surface_forces && c->NT > 0) ? c->last_surf_forces : c->last_cut_forces;
            memcpy(forces_out, src, 10 * sizeof(double));
        }
    }
    double t4 = CACurrentMediaTime();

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
                d_eta_out[i] = dp_ptr[2 * i + 0];
                d_phi_out[i] = dp_ptr[2 * i + 1];
            }
        } else {
            const float* dp_ptr = (const float*)[c->bd_raw contents];
            float invU = (float)(1.0 / (U > 1e-12 ? U : 1e-12));
            for (int32_t i = 0; i < c->NF; i++) {
                d_eta_out[i] = dp_ptr[2 * i + 0];
                d_phi_out[i] = dp_ptr[2 * i + 1] * invU;
            }
        }
    }
    double t5 = CACurrentMediaTime();
    c->t_asm_ms  += (t1 - t0) * 1e3;
    c->t_sol_ms  += (t2 - t1) * 1e3;
    c->t_surf_ms += (t4 - t3) * 1e3;
    c->t_kelv_ms += (t5 - t4) * 1e3;
    c->n_evals += 1;
    return 0;
}

void hw_ss_get_timing(void* ptr, double* out6) {
    HwSurfSteadyCtx* c = (HwSurfSteadyCtx*)ptr;
    out6[0] = c->t_asm_ms; out6[1] = c->t_sol_ms; out6[2] = c->t_surf_ms;
    out6[3] = c->t_kelv_ms; out6[4] = (double)c->n_evals; out6[5] = (double)c->n_noconverge;
}

void hw_ss_get_fields(void* ptr, float* eta_out, float* phi_out) {
    HwSurfSteadyCtx* c = (HwSurfSteadyCtx*)ptr;
    if (eta_out) memcpy(eta_out, [c->beta contents], (size_t)c->NF * sizeof(float));
    if (phi_out) {
        // When `has_vlm == 1`, `c->bphi` stores the smooth regular component `phi_r` everywhere
        // including its top Dirichlet plane `bphiS_r = phiS - phi_v`, keeping `phi_out` continuous.
        memcpy(phi_out, [c->bphi contents], (size_t)c->N * sizeof(float));
        const float* ps = (const float*)[(c->has_vlm ? c->bphiS_r : c->bphiS) contents];
        int32_t nzM1 = c->Nz - 1;
        for (int32_t ix = 0; ix < c->Nx; ix++) {
            for (int32_t iy = 0; iy < c->Ny; iy++) {
                int32_t ij = ix * c->Ny + iy;
                phi_out[ij * c->Nz + nzM1] = ps[ij];
            }
        }
    }
}

// =========================================================================
// Coupled 6-DOF RK4 Solver (Cut-Cell vs Hybrid Surface Quadrature + WLS)
// =========================================================================
typedef struct {
    double xG[3];
    double q[4];
    double vG[3];
    double omega[3];
} BodyState;

typedef struct {
    int32_t Nx, Ny, Nz, N, NF;
    int32_t d1[3], d2[3], d3[3], d4[3];
    int32_t N1, N2, N3, N4;
    int32_t P, S, C;
    int32_t NT, NT2, maxNH;
    double h, grav, rho, upwind, rtol, radiusFactor;
    int32_t max_it, use_cross, has_hull, use_surface_wls;
    double brick_meta[35];
    double wls_demi_off;
    double wsig[5];

    double mass, Ib[9], pivot[3];
    int32_t dof_mode[6];
    BodyState x0, state;
    double wave_amp, wave_k, wave_omega, wave_beta, wave_phase, t_wave, fade_dur;
    int32_t n_waves;
    double* wave_comps; // n_waves * 6: [amp, k, omega, cosB, sinB, phase]
    id<MTLBuffer> bwaves, bitgt_out;
    double transom_dry_frac, transom_sep_frac, last_dry_frac;
    int32_t transom_auto;
    // Optional bare-hull viscous roll damping (Kato linear + Ikeda/Kawahara quadratic, B_W excluded)
    double roll_damp_lin, roll_damp_quad;
    // Optional sectional viscous vertical/pitch cross-flow eddy damping (B_W excluded)
    int32_t vert_damp_n;
    double* vert_damp_st; // vert_damp_n * 3: [r_x, b_lin_s, b_quad_s] relative to CG
    // Optional prescribed harmonic translational motion (forced_dof in 0..2; -1 = disabled)
    int32_t forced_dof;
    double forced_amp, forced_omega, forced_ramp_t;

    // Optional live M7 VLM submerged lifting foil + circular-buffer wake (potential split phi = phi_r + phi_v)
    int32_t has_vlm, NB, NS, n_wake_rows, NW;
    int32_t vlm_head_row, vlm_prev_row, vlm_has_prev, vlm_iters, vlm_phi_valid, vlm_qcap;
    int32_t vlm_am_image_mode, vlm_enable_gammadot, vlm_has_gamma_prev, vlm_has_stage0;
    double vlm_wake_eps, vlm_t_prev, vlm_t_stage0;
    double vlm_vG_prev[3], vlm_omega_prev[3], vlm_vG_stage0[3], vlm_omega_stage0[3];
    float *vlm_gamma_prev, *vlm_gamma_stage0, *vlm_gam_it_prev, *vlm_gam_r_prev;
    id<MTLBuffer> bvlm_panels, bvlm_wpanels, bvlm_te_idx, bvlm_wake, bvlm_wake_tmp;
    id<MTLBuffer> bvlm_wake_zero, bvlm_uext_zero, bvlm_gamma_acc, bvlm_gamma_stage0_buf;
    id<MTLBuffer> bvlm_gamma, bvlm_gammadot, bvlm_uext, bvlm_pts, bvlm_am, bvlm_fs, bvlm_crhs, bphiS_r;
    id<MTLBuffer> bvlm_qpts, bvlm_qfld;
    int32_t *vlm_qmap;
    float *phi_top4_save;
    double last_foil_A[36], last_foil_F[12];

    id<MTLBuffer> bx, by, bsig, bgrid_shape;
    id<MTLBuffer> bpool, bslots, bcoarse;
    id<MTLBuffer> bsx_idx, bsx_d1, bsx_d4, bsy_idx, bsy_d1, bsy_d4;
    id<MTLBuffer> bnu, betaT, bphiT;
    id<MTLBuffer> bcs1, bcs2, bcs3, bcs4;
    id<MTLBuffer> beta, bphiS, bwp;
    id<MTLBuffer> bcut, bop, bmg0, bmg1, bmg2, bmg3, bmg4;
    id<MTLBuffer> brhs, bsol_tmp, bphi, bpsi0, bpsi[6], bfs_out, bpsi0_dir, bzeroNF;
    id<MTLBuffer> btris, bwet, bsq, bwls, bp0q, bwls_p0, bshape_nt2, bshape_r, bshape_a;
    id<MTLBuffer> bhull_idx, bcell_to_hull, bcq, bcwls;

    float *eta0, *phiS0, *k_eta[4], *k_phiS[4];
    double last_A[36], last_F0[6], last_accel[6], last_Q[6];
    int32_t last_n_wet, last_n_ok, last_nh, last_nh_ok;
    int32_t n_steps, n_solves, n_noconverge;
} HwSurfCoupledCtx;

static void quat_normalize(double* q) {
    double n = sqrt(q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3]);
    if (n > 1e-15) { q[0] /= n; q[1] /= n; q[2] /= n; q[3] /= n; }
    else { q[0] = 1.0; q[1] = 0.0; q[2] = 0.0; q[3] = 0.0; }
}

static void quat_to_rot(const double* q, double* R) {
    double w = q[0], x = q[1], y = q[2], z = q[3];
    R[0] = 1.0 - 2.0*(y*y + z*z); R[1] = 2.0*(x*y - w*z);       R[2] = 2.0*(x*z + w*y);
    R[3] = 2.0*(x*y + w*z);       R[4] = 1.0 - 2.0*(x*x + z*z); R[5] = 2.0*(y*z - w*x);
    R[6] = 2.0*(x*z - w*y);       R[7] = 2.0*(y*z + w*x);       R[8] = 1.0 - 2.0*(x*x + y*y);
}

static void quat_deriv(const double* q, const double* om, double* dq) {
    double w = q[0], x = q[1], y = q[2], z = q[3];
    double ox = om[0], oy = om[1], oz = om[2];
    dq[0] = 0.5 * (-ox*x - oy*y - oz*z);
    dq[1] = 0.5 * ( ox*w + oy*z - oz*y);
    dq[2] = 0.5 * (-ox*z + oy*w + oz*x);
    dq[3] = 0.5 * ( ox*y - oy*x + oz*w);
}

static void solve_small_linear(int n, double* A, double* b, double* x) {
    double M[6][7];
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) M[i][j] = A[i*n + j];
        M[i][n] = b[i];
    }
    for (int k = 0; k < n; k++) {
        int piv = k;
        double mx = fabs(M[k][k]);
        for (int i = k + 1; i < n; i++) {
            if (fabs(M[i][k]) > mx) { mx = fabs(M[i][k]); piv = i; }
        }
        if (piv != k) {
            for (int j = k; j <= n; j++) { double t = M[k][j]; M[k][j] = M[piv][j]; M[piv][j] = t; }
        }
        double d = M[k][k];
        if (fabs(d) < 1e-18) d = 1e-18;
        for (int i = k + 1; i < n; i++) {
            double f = M[i][k] / d;
            for (int j = k; j <= n; j++) M[i][j] -= f * M[k][j];
        }
    }
    for (int i = n - 1; i >= 0; i--) {
        double s = M[i][n];
        for (int j = i + 1; j < n; j++) s -= M[i][j] * x[j];
        x[i] = s / (fabs(M[i][i]) > 1e-18 ? M[i][i] : 1e-18);
    }
}

static double wave_transparency(const HwSurfCoupledCtx* c, double t) {
    if (c->n_waves <= 0 && c->wave_amp <= 0.0) return 0.0;
    if (c->fade_dur <= 0.0) return (t < c->t_wave) ? 1.0 : 0.0;
    if (t <= c->t_wave) return 1.0;
    if (t >= c->t_wave + c->fade_dur) return 0.0;
    double s = (t - c->t_wave) / c->fade_dur;
    return 0.5 * (1.0 + cos(M_PI * s));
}

static double doctors_dry_frac_c(double U, double t_tr, double grav) {
    if (t_tr <= 1e-6 || fabs(U) <= 1e-6) return 0.0;
    double fr_t = fabs(U) / sqrt(grav * t_tr);
    double s = (fr_t - 1.5) / (2.5 - 1.5);
    if (s <= 0.0) return 0.0;
    if (s >= 1.0) return 1.0;
    return s * s * (3.0 - 2.0 * s);
}

static void sc_add_airy_vel_at_pts(const HwSurfCoupledCtx* c, double t, double s_frame, int32_t n_pts, const float* pts, float* vel_io) {
    if (c->n_waves > 0 && c->wave_comps != NULL) {
        for (int32_t m = 0; m < c->n_waves; m++) {
            const double* w = c->wave_comps + (size_t)m * 6u;
            double amp = w[0], k = w[1], om = w[2], cb = w[3], sb = w[4], ph = w[5];
            if (amp <= 0.0 || om <= 1e-12) continue;
            double e2kh = exp(-2.0 * k * c->h);
            double c_inv = (c->grav * amp * k / om) / (1.0 + e2kh);
            double kx = k * cb, ky = k * sb;
            double ph_base = kx * s_frame - om * t + ph;
            for (int32_t i = 0; i < n_pts; i++) {
                double px = (double)pts[3*i + 0];
                double py = (double)pts[3*i + 1];
                double pz = (double)pts[3*i + 2];
                double th = kx * px + ky * py + ph_base;
                double ekz = exp(k * pz);
                double e2kzh = exp(-2.0 * k * (pz + c->h));
                double cekz = c_inv * ekz;
                double uh = cekz * (1.0 + e2kzh) * cos(th);
                double uz = cekz * (1.0 - e2kzh) * sin(th);
                vel_io[3*i + 0] += (float)(uh * cb);
                vel_io[3*i + 1] += (float)(uh * sb);
                vel_io[3*i + 2] += (float)uz;
            }
        }
        return;
    }
    if (c->wave_amp <= 0.0) return;
    double cb = cos(c->wave_beta), sb = sin(c->wave_beta);
    double k = c->wave_k;
    double kh = k * c->h;
    double amp_v = c->grav * c->wave_amp * k / c->wave_omega;
    double cosh_kh = cosh(kh);
    for (int32_t i = 0; i < n_pts; i++) {
        double px = (double)pts[3*i + 0];
        double py = (double)pts[3*i + 1];
        double pz = (double)pts[3*i + 2];
        double kz = k * (pz + c->h);
        if (kz < 0.0) kz = 0.0;
        double th = k * (px + s_frame) * cb + k * py * sb - c->wave_omega * t + c->wave_phase;
        double cth = cos(th), sth = sin(th);
        double f_h = cosh(kz) / cosh_kh;
        double f_v = sinh(kz) / cosh_kh;
        vel_io[3*i + 0] += (float)(amp_v * f_h * cb * cth);
        vel_io[3*i + 1] += (float)(amp_v * f_h * sb * cth);
        vel_io[3*i + 2] += (float)(amp_v * f_v * sth);
    }
}

static int sc_update_airy_target(HwSurfCoupledCtx* c, double t, double s_frame) {
    float* eT = (float*)[c->betaT contents];
    float* pT = (float*)[c->bphiT contents];
    if (c->n_waves > 0 && c->bwaves != nil) {
        int32_t d_itgt[4] = { c->Nx, c->Ny, c->NF, c->n_waves };
        double sc_itgt[5] = { t, s_frame, c->grav, (double)c->Nx, (double)c->Ny };
        void* b_itgt[5] = {
            (__bridge void*)c->bx, (__bridge void*)c->by, (__bridge void*)c->bzeroNF,
            (__bridge void*)c->bwaves, (__bridge void*)c->bitgt_out
        };
        int rc = k_itgt_run((__bridge void*)g_dev, (__bridge void*)g_queue, d_itgt, b_itgt, sc_itgt, NULL);
        if (rc) return rc;
        const float* out_c = (const float*)[c->bitgt_out contents];
        for (int32_t i = 0; i < c->NF; i++) {
            eT[i] = out_c[2*i + 0];
            pT[i] = out_c[2*i + 1];
        }
        return 0;
    }
    if (c->wave_amp <= 0.0) {
        memset(eT, 0, (size_t)c->NF * 4u);
        memset(pT, 0, (size_t)c->NF * 4u);
        return 0;
    }
    const float* x = (const float*)[c->bx contents];
    const float* y = (const float*)[c->by contents];
    double cb = cos(c->wave_beta), sb = sin(c->wave_beta);
    double amp_phi = c->grav * c->wave_amp / c->wave_omega;
    for (int32_t ix = 0; ix < c->Nx; ix++) {
        for (int32_t iy = 0; iy < c->Ny; iy++) {
            double th = c->wave_k * ((double)x[ix] + s_frame) * cb + c->wave_k * (double)y[iy] * sb
                        - c->wave_omega * t + c->wave_phase;
            int32_t ij = ix * c->Ny + iy;
            eT[ij] = (float)(c->wave_amp * cos(th));
            pT[ij] = (float)(amp_phi * sin(th));
        }
    }
    return 0;
}

static void sc_solve_body_accel(
    const HwSurfCoupledCtx* c, const BodyState* s, double Udot, double forced_acc,
    const double* A_mat, const double* F0,
    double* a_out, double* Q_out
) {
    double R[9], I[9], tmp[9];
    quat_to_rot(s->q, R);
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            double acc = 0.0;
            for (int k = 0; k < 3; k++) acc += R[i*3 + k] * c->Ib[k*3 + j];
            tmp[i*3 + j] = acc;
        }
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            double acc = 0.0;
            for (int k = 0; k < 3; k++) acc += tmp[i*3 + k] * R[j*3 + k];
            I[i*3 + j] = acc;
        }
    double Io[3] = {
        I[0]*s->omega[0] + I[1]*s->omega[1] + I[2]*s->omega[2],
        I[3]*s->omega[0] + I[4]*s->omega[1] + I[5]*s->omega[2],
        I[6]*s->omega[0] + I[7]*s->omega[1] + I[8]*s->omega[2]
    };
    double gyro[3] = {
        s->omega[1]*Io[2] - s->omega[2]*Io[1],
        s->omega[2]*Io[0] - s->omega[0]*Io[2],
        s->omega[0]*Io[1] - s->omega[1]*Io[0]
    };
    double S[36];
    for (int i = 0; i < 36; i++) S[i] = A_mat[i];
    S[0] += c->mass; S[7] += c->mass; S[14] += c->mass;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            S[(3 + i)*6 + (3 + j)] += I[i*3 + j];

    double r[6] = {
        F0[0] - c->mass * Udot,
        F0[1],
        F0[2] - c->mass * c->grav,
        F0[3] - gyro[0],
        F0[4] - gyro[1],
        F0[5] - gyro[2]
    };
    int fd = (c->forced_dof >= 0 && c->forced_dof < 3 && c->dof_mode[c->forced_dof] == 1) ? c->forced_dof : -1;
    int fr[6], kn[6], nfr = 0, nkn = 0;
    for (int i = 0; i < 6; i++) {
        a_out[i] = (i == fd) ? forced_acc : 0.0;
        if (c->dof_mode[i] == 0) fr[nfr++] = i;
        else kn[nkn++] = i;
    }
    if (nfr > 0) {
        double Sff[36], rhs[6], af[6];
        for (int i = 0; i < nfr; i++) {
            rhs[i] = r[fr[i]] - ((fd >= 0) ? S[fr[i]*6 + fd] * forced_acc : 0.0);
            for (int j = 0; j < nfr; j++) Sff[i*nfr + j] = S[fr[i]*6 + fr[j]];
        }
        solve_small_linear(nfr, Sff, rhs, af);
        for (int i = 0; i < nfr; i++) a_out[fr[i]] = af[i];
    }
    for (int i = 0; i < 6; i++) Q_out[i] = 0.0;
    for (int idx = 0; idx < nkn; idx++) {
        int i = kn[idx];
        double sa = 0.0;
        for (int j = 0; j < 6; j++) sa += S[i*6 + j] * a_out[j];
        Q_out[i] = sa - r[i];
    }
}

static int sc_run_pcg(HwSurfCoupledCtx* c, id<MTLBuffer> b_rhs, id<MTLBuffer> b_sol) {
    void* dp = (__bridge void*)g_dev;
    void* qp = (__bridge void*)g_queue;
    int32_t d_sol[5] = { c->N, c->N1, c->N2, c->N3, c->N4 };
    double sc_sol[6] = { (double)c->Nx, (double)c->Ny, (double)c->Nz, (double)c->use_cross, c->rtol, (double)c->max_it };
    void* b_sol_arr[8] = {
        (__bridge void*)c->bop, (__bridge void*)c->bmg1, (__bridge void*)c->bmg2, (__bridge void*)c->bmg3, (__bridge void*)c->bmg4,
        (__bridge void*)b_rhs, (__bridge void*)b_sol, (__bridge void*)c->bsol_tmp
    };
    int rc = k_sol_run(dp, qp, d_sol, b_sol_arr, sc_sol, NULL);
    c->n_solves += 1;
    if (rc & 0x10) c->n_noconverge += 1;
    memcpy([b_sol contents], [c->bsol_tmp contents], (size_t)c->N * 4u);
    return rc & ~0x10;
}

void* hw_sc_create(
    int32_t Nx, int32_t Ny, int32_t Nz,
    const float* x, const float* y, const float* sig,
    const int32_t* sx_idx, const float* sx_d1, const float* sx_d4,
    const int32_t* sy_idx, const float* sy_d1, const float* sy_d4,
    const double* wsig, const float* nu,
    int32_t P, const float* pool,
    int32_t S, const int32_t* slots,
    int32_t C, const float* coarse,
    const double* brick_meta,
    int32_t NT, const float* tris,
    double h, double grav, double rho, double upwind, double rtol, double radiusFactor,
    int32_t max_it, int32_t use_cross, int32_t has_hull, int32_t use_surface_wls,
    double mass, const double* Ib, const double* pivot, const int32_t* dof_mode,
    const double* xG0, const double* q0
) {
    if (!g_inited && hw_surf_init() != 0) return NULL;
    HwSurfCoupledCtx* c = (HwSurfCoupledCtx*)calloc(1, sizeof(HwSurfCoupledCtx));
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
    c->NT = NT; c->NT2 = 2 * NT;
    c->maxNH = (c->N < 16384) ? c->N : 16384;
    c->h = h; c->grav = grav; c->rho = rho; c->upwind = upwind;
    c->rtol = rtol; c->radiusFactor = radiusFactor;
    c->max_it = max_it; c->use_cross = use_cross; c->has_hull = has_hull;
    c->use_surface_wls = use_surface_wls;
    memcpy(c->brick_meta, brick_meta, 35 * sizeof(double));
    c->wls_demi_off = fabs(c->brick_meta[34]);
    memcpy(c->wsig, wsig, 5 * sizeof(double));
    c->mass = mass;
    c->forced_dof = -1;
    memcpy(c->Ib, Ib, 9 * sizeof(double));
    memcpy(c->pivot, pivot, 3 * sizeof(double));
    memcpy(c->dof_mode, dof_mode, 6 * sizeof(int32_t));
    memcpy(c->x0.xG, xG0, 3 * sizeof(double));
    memcpy(c->x0.q, q0, 4 * sizeof(double));
    quat_normalize(c->x0.q);
    c->state = c->x0;

    c->bx = mk_buf_copy(x, (size_t)Nx * 4u);
    c->by = mk_buf_copy(y, (size_t)Ny * 4u);
    c->bsig = mk_buf_copy(sig, (size_t)Nz * 4u);
    c->bgrid_shape = mk_buf((size_t)c->N * 4u); memset([c->bgrid_shape contents], 0, (size_t)c->N * 4u);
    c->bpool = mk_buf_copy(pool, (size_t)P * 4u);
    c->bslots = mk_buf_copy(slots, (size_t)S * 4u);
    c->bcoarse = mk_buf_copy(coarse, (size_t)C * 4u);
    c->bsx_idx = mk_buf_copy(sx_idx, (size_t)Nx * 5u * 4u);
    c->bsx_d1  = mk_buf_copy(sx_d1,  (size_t)Nx * 5u * 4u);
    c->bsx_d4  = mk_buf_copy(sx_d4,  (size_t)Nx * 5u * 4u);
    c->bsy_idx = mk_buf_copy(sy_idx, (size_t)Ny * 5u * 4u);
    c->bsy_d1  = mk_buf_copy(sy_d1,  (size_t)Ny * 5u * 4u);
    c->bsy_d4  = mk_buf_copy(sy_d4,  (size_t)Ny * 5u * 4u);
    c->bnu = mk_buf_copy(nu, (size_t)c->NF * 4u);
    c->betaT = mk_buf((size_t)c->NF * 4u); memset([c->betaT contents], 0, (size_t)c->NF * 4u);
    c->bphiT = mk_buf((size_t)c->NF * 4u); memset([c->bphiT contents], 0, (size_t)c->NF * 4u);
    c->bitgt_out = mk_buf((size_t)c->NF * 8u); memset([c->bitgt_out contents], 0, (size_t)c->NF * 8u);
    c->bcs1 = mk_buf((size_t)c->N1 * 4u); memset([c->bcs1 contents], 0, (size_t)c->N1 * 4u);
    c->bcs2 = mk_buf((size_t)c->N2 * 4u); memset([c->bcs2 contents], 0, (size_t)c->N2 * 4u);
    c->bcs3 = mk_buf((size_t)c->N3 * 4u); memset([c->bcs3 contents], 0, (size_t)c->N3 * 4u);
    c->bcs4 = mk_buf((size_t)c->N4 * 4u); memset([c->bcs4 contents], 0, (size_t)c->N4 * 4u);
    c->beta = mk_buf((size_t)c->NF * 4u); memset([c->beta contents], 0, (size_t)c->NF * 4u);
    c->bphiS = mk_buf((size_t)c->NF * 4u); memset([c->bphiS contents], 0, (size_t)c->NF * 4u);
    c->bwp = mk_buf((size_t)c->NF * 20u); memset([c->bwp contents], 0, (size_t)c->NF * 20u);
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
    c->bpsi0 = mk_buf((size_t)c->N * 4u); memset([c->bpsi0 contents], 0, (size_t)c->N * 4u);
    for (int j = 0; j < 6; j++) {
        c->bpsi[j] = mk_buf((size_t)c->N * 4u);
        memset([c->bpsi[j] contents], 0, (size_t)c->N * 4u);
    }
    c->bfs_out = mk_buf((size_t)c->NF * 12u);
    c->bpsi0_dir = mk_buf((size_t)c->NF * 4u);
    c->bzeroNF = mk_buf((size_t)c->NF * 4u); memset([c->bzeroNF contents], 0, (size_t)c->NF * 4u);
    if (NT > 0) {
        c->btris = mk_buf_copy(tris, (size_t)NT * 13u * 4u);
        c->bwet  = mk_buf((size_t)c->NT2 * 18u * 4u);
        c->bsq   = mk_buf((size_t)c->NT2 * 8u * 4u);
        c->bwls  = mk_buf((size_t)c->NT2 * 14u * 4u);
        c->bp0q  = mk_buf((size_t)c->NT2 * 8u * 4u);
        c->bwls_p0 = mk_buf((size_t)c->NT2 * 14u * 4u);
        c->bshape_nt2 = mk_buf((size_t)c->NT2 * 4u); memset([c->bshape_nt2 contents], 0, (size_t)c->NT2 * 4u);
    }
    int32_t max_q = (c->NT2 > c->maxNH) ? c->NT2 : c->maxNH;
    if (max_q < 1) max_q = 1;
    c->bshape_r = mk_buf((size_t)max_q * 15u * 4u); memset([c->bshape_r contents], 0, (size_t)max_q * 15u * 4u);
    c->bshape_a = mk_buf((size_t)max_q * 240u * 4u); memset([c->bshape_a contents], 0, (size_t)max_q * 240u * 4u);
    c->bhull_idx = mk_buf((size_t)c->maxNH * 4u);
    c->bcell_to_hull = mk_buf((size_t)c->N * 4u);
    c->bcq = mk_buf((size_t)c->maxNH * 8u * 4u);
    c->bcwls = mk_buf((size_t)c->maxNH * 14u * 4u);

    c->eta0 = (float*)calloc((size_t)c->NF, 4u);
    c->phiS0 = (float*)calloc((size_t)c->NF, 4u);
    for (int s = 0; s < 4; s++) {
        c->k_eta[s] = (float*)calloc((size_t)c->NF, 4u);
        c->k_phiS[s] = (float*)calloc((size_t)c->NF, 4u);
    }
    return (void*)c;
}

void hw_sc_destroy(void* ptr) {
    if (!ptr) return;
    HwSurfCoupledCtx* c = (HwSurfCoupledCtx*)ptr;
    free(c->eta0); free(c->phiS0); free(c->phi_top4_save); free(c->vlm_qmap); free(c->wave_comps); free(c->vert_damp_st);
    free(c->vlm_gamma_prev); free(c->vlm_gamma_stage0);
    free(c->vlm_gam_it_prev); free(c->vlm_gam_r_prev);
    for (int s = 0; s < 4; s++) { free(c->k_eta[s]); free(c->k_phiS[s]); }
    c->bwaves = nil; c->bitgt_out = nil;
    c->bvlm_panels = nil; c->bvlm_wpanels = nil; c->bvlm_te_idx = nil;
    c->bvlm_wake = nil; c->bvlm_wake_tmp = nil; c->bvlm_gamma = nil;
    c->bvlm_wake_zero = nil; c->bvlm_uext_zero = nil; c->bvlm_gamma_acc = nil;
    c->bvlm_gamma_stage0_buf = nil;
    c->bvlm_gammadot = nil; c->bvlm_uext = nil; c->bvlm_pts = nil;
    c->bvlm_am = nil; c->bvlm_fs = nil; c->bvlm_crhs = nil; c->bphiS_r = nil;
    c->bvlm_qpts = nil; c->bvlm_qfld = nil;
    c->bx = nil; c->by = nil; c->bsig = nil; c->bgrid_shape = nil;
    c->bpool = nil; c->bslots = nil; c->bcoarse = nil;
    c->bsx_idx = nil; c->bsx_d1 = nil; c->bsx_d4 = nil;
    c->bsy_idx = nil; c->bsy_d1 = nil; c->bsy_d4 = nil;
    c->bnu = nil; c->betaT = nil; c->bphiT = nil;
    c->bcs1 = nil; c->bcs2 = nil; c->bcs3 = nil; c->bcs4 = nil;
    c->beta = nil; c->bphiS = nil; c->bwp = nil;
    c->bcut = nil; c->bop = nil; c->bmg0 = nil;
    c->bmg1 = nil; c->bmg2 = nil; c->bmg3 = nil; c->bmg4 = nil;
    c->brhs = nil; c->bsol_tmp = nil; c->bphi = nil; c->bpsi0 = nil;
    for (int j = 0; j < 6; j++) c->bpsi[j] = nil;
    c->bfs_out = nil; c->bpsi0_dir = nil; c->bzeroNF = nil;
    c->btris = nil; c->bwet = nil; c->bsq = nil; c->bwls = nil; c->bp0q = nil; c->bwls_p0 = nil;
    c->bshape_nt2 = nil; c->bshape_r = nil; c->bshape_a = nil;
    c->bhull_idx = nil; c->bcell_to_hull = nil; c->bcq = nil; c->bcwls = nil;
    free(c);
}

void hw_sc_set_wave(void* ptr, double amp, double k, double omega, double beta, double phase, double t_wave, double fade_dur) {
    HwSurfCoupledCtx* c = (HwSurfCoupledCtx*)ptr;
    c->n_waves = 0;
    c->wave_amp = amp; c->wave_k = k; c->wave_omega = omega;
    c->wave_beta = beta; c->wave_phase = phase;
    c->t_wave = t_wave; c->fade_dur = fade_dur;
}

void hw_sc_set_irreg_wave(void* ptr, int32_t n_waves, const double* comps6, double t_wave, double fade_dur) {
    HwSurfCoupledCtx* c = (HwSurfCoupledCtx*)ptr;
    c->wave_amp = 0.0;
    free(c->wave_comps);
    c->wave_comps = NULL;
    c->bwaves = nil;
    c->n_waves = (n_waves > 0 && comps6 != NULL) ? n_waves : 0;
    c->t_wave = t_wave;
    c->fade_dur = fade_dur;
    if (c->n_waves <= 0) return;
    size_t nf6 = (size_t)c->n_waves * 6u;
    c->wave_comps = (double*)malloc(nf6 * sizeof(double));
    memcpy(c->wave_comps, comps6, nf6 * sizeof(double));
    c->bwaves = mk_buf(nf6 * sizeof(float));
    float* dst = (float*)[c->bwaves contents];
    for (size_t i = 0; i < nf6; i++) dst[i] = (float)comps6[i];
}

void hw_sc_set_transom_bc(void* ptr, double dry_frac, double sep_frac, int32_t auto_mode) {
    HwSurfCoupledCtx* c = (HwSurfCoupledCtx*)ptr;
    c->transom_dry_frac = dry_frac;
    c->transom_sep_frac = sep_frac;
    c->transom_auto = auto_mode;
    c->last_dry_frac = dry_frac;
}

void hw_sc_set_roll_damping(void* ptr, double b_lin, double b_quad) {
    HwSurfCoupledCtx* c = (HwSurfCoupledCtx*)ptr;
    c->roll_damp_lin = (b_lin > 0.0) ? b_lin : 0.0;
    c->roll_damp_quad = (b_quad > 0.0) ? b_quad : 0.0;
}

void hw_sc_set_vertical_damping(void* ptr, int32_t n_stations, const double* stations3) {
    HwSurfCoupledCtx* c = (HwSurfCoupledCtx*)ptr;
    free(c->vert_damp_st);
    c->vert_damp_st = NULL;
    c->vert_damp_n = (n_stations > 0 && stations3 != NULL) ? n_stations : 0;
    if (c->vert_damp_n <= 0) return;
    size_t n3 = (size_t)c->vert_damp_n * 3u;
    c->vert_damp_st = (double*)malloc(n3 * sizeof(double));
    if (!c->vert_damp_st) {
        c->vert_damp_n = 0;
        return;
    }
    for (int32_t k = 0; k < c->vert_damp_n; k++) {
        c->vert_damp_st[3*k + 0] = stations3[3*k + 0];
        c->vert_damp_st[3*k + 1] = (stations3[3*k + 1] > 0.0) ? stations3[3*k + 1] : 0.0;
        c->vert_damp_st[3*k + 2] = (stations3[3*k + 2] > 0.0) ? stations3[3*k + 2] : 0.0;
    }
}

void hw_sc_set_forced_motion(void* ptr, int32_t dof, double amp, double omega, double ramp_t) {
    HwSurfCoupledCtx* c = (HwSurfCoupledCtx*)ptr;
    if (dof < -1 || dof > 2 || (dof >= 0 && c->dof_mode[dof] != 1)) {
        c->forced_dof = -1;
        c->forced_amp = 0.0;
        c->forced_omega = 0.0;
        c->forced_ramp_t = 0.0;
        return;
    }
    c->forced_dof = dof;
    c->forced_amp = amp;
    c->forced_omega = omega;
    c->forced_ramp_t = (ramp_t > 0.0) ? ramp_t : 0.0;
}

void hw_sc_set_vlm_foil(
    void* ptr, int32_t NB, const float* panels_f32,
    int32_t NS, const int32_t* te_idx,
    int32_t n_wake_rows, double wake_eps, int32_t vlm_iters
) {
    HwSurfCoupledCtx* c = (HwSurfCoupledCtx*)ptr;
    c->has_vlm = (NB > 0 && NS > 0) ? 1 : 0;
    c->NB = NB;
    c->NS = NS;
    c->n_wake_rows = (n_wake_rows > 0) ? n_wake_rows : 1;
    c->NW = c->n_wake_rows * NS;
    c->vlm_head_row = 0;
    c->vlm_prev_row = 0;
    c->vlm_has_prev = 0;
    c->vlm_phi_valid = 0;
    c->vlm_am_image_mode = 1;    // Free-surface impulsive modal BC (psi_k = 0 on z = eta)
    c->vlm_enable_gammadot = 1;  // Acceleration-split unsteady circulatory gammaDot_0
    c->vlm_has_gamma_prev = 0;
    c->vlm_has_stage0 = 0;
    c->vlm_wake_eps = (wake_eps > 0.0) ? wake_eps : 1e-3;
    c->vlm_iters = (vlm_iters > 0) ? vlm_iters : 6;
    free(c->vlm_gamma_prev); c->vlm_gamma_prev = NULL;
    free(c->vlm_gamma_stage0); c->vlm_gamma_stage0 = NULL;
    free(c->vlm_gam_it_prev); c->vlm_gam_it_prev = NULL;
    free(c->vlm_gam_r_prev); c->vlm_gam_r_prev = NULL;
    if (!c->has_vlm) return;

    c->vlm_gamma_prev   = (float*)calloc((size_t)NB, 4u);
    c->vlm_gamma_stage0 = (float*)calloc((size_t)NB, 4u);
    c->vlm_gam_it_prev  = (float*)calloc((size_t)NB, 4u);
    c->vlm_gam_r_prev   = (float*)calloc((size_t)NB, 4u);
    c->bvlm_panels    = mk_buf_copy(panels_f32, (size_t)NB * 24u * 4u);
    c->bvlm_wpanels   = mk_buf((size_t)NB * 23u * 4u);
    c->bvlm_te_idx    = mk_buf_copy(te_idx, (size_t)NS * 4u);
    c->bvlm_wake      = mk_buf((size_t)c->NW * 14u * 4u); memset([c->bvlm_wake contents], 0, (size_t)c->NW * 14u * 4u);
    c->bvlm_wake_tmp  = mk_buf((size_t)c->NW * 14u * 4u); memset([c->bvlm_wake_tmp contents], 0, (size_t)c->NW * 14u * 4u);
    // 1-ring zero buffer avoids O(NW^2) zero-wake dedup scan during g_acc evaluation
    c->bvlm_wake_zero = mk_buf(14u * 4u);                 memset([c->bvlm_wake_zero contents], 0, 14u * 4u);
    c->bvlm_uext_zero = mk_buf((size_t)NB * 3u * 4u);     memset([c->bvlm_uext_zero contents], 0, (size_t)NB * 3u * 4u);
    c->bvlm_gamma_acc = mk_buf((size_t)NB * 4u);          memset([c->bvlm_gamma_acc contents], 0, (size_t)NB * 4u);
    c->bvlm_gamma_stage0_buf = mk_buf((size_t)NB * 4u);   memset([c->bvlm_gamma_stage0_buf contents], 0, (size_t)NB * 4u);
    c->bvlm_gamma     = mk_buf((size_t)NB * 4u); memset([c->bvlm_gamma contents], 0, (size_t)NB * 4u);
    c->bvlm_gammadot  = mk_buf((size_t)NB * 4u); memset([c->bvlm_gammadot contents], 0, (size_t)NB * 4u);
    c->bvlm_uext      = mk_buf((size_t)NB * 3u * 4u); memset([c->bvlm_uext contents], 0, (size_t)NB * 3u * 4u);
    c->bvlm_pts       = mk_buf((size_t)NB * 3u * 4u);
    c->bvlm_am        = mk_buf(36u * 4u); memset([c->bvlm_am contents], 0, 36u * 4u);
    c->bvlm_fs        = mk_buf((size_t)c->NF * 4u * 4u); memset([c->bvlm_fs contents], 0, (size_t)c->NF * 4u * 4u);
    c->bvlm_crhs      = mk_buf((size_t)c->N * 4u); memset([c->bvlm_crhs contents], 0, (size_t)c->N * 4u);
    c->bphiS_r        = mk_buf((size_t)c->NF * 4u); memset([c->bphiS_r contents], 0, (size_t)c->NF * 4u);
    if (!c->phi_top4_save) c->phi_top4_save = (float*)calloc((size_t)c->NF * 4u, 4u);
}

void hw_sc_set_vlm_options(void* ptr, int32_t am_image_mode, int32_t enable_gammadot) {
    HwSurfCoupledCtx* c = (HwSurfCoupledCtx*)ptr;
    c->vlm_am_image_mode = am_image_mode;
    c->vlm_enable_gammadot = enable_gammadot ? 1 : 0;
}

// Area-weighted bilinear free-surface elevation above a submerged VLM foil with local panel-scale
// clearance guard checking all four vortex-ring corners `p0..p3` and collocation centers `xc`.
// Assumes submerged foils (`max_z <= mean_eta`); if a panel broaches, clamps `z_img` slightly above
// the highest corner so mirror images remain strictly non-singular.
static double sc_vlm_mean_eta(const HwSurfCoupledCtx* c) {
    const float* xs = (const float*)[c->bx contents];
    const float* ys = (const float*)[c->by contents];
    const float* eta = (const float*)[c->beta contents];
    const float* pts = (const float*)[c->bvlm_pts contents];
    const float* wp = (const float*)[c->bvlm_wpanels contents];
    int32_t nx = c->Nx, ny = c->Ny;
    double eta_wsum = 0.0;
    double eta_usum = 0.0;
    double area_sum = 0.0;
    double max_panel_area = 0.0;
    double max_z = -1e30;
    for (int32_t k = 0; k < c->NB; k++) {
        double px = (double)pts[3*k + 0];
        double py = (double)pts[3*k + 1];
        double pz = (double)pts[3*k + 2];
        if (pz > max_z) max_z = pz;
        // Check all 4 vortex ring corners `p0..p3` (z components at offsets 2, 5, 8, 11)
        for (int corner = 0; corner < 4; corner++) {
            double cz = (double)wp[23*k + 3*corner + 2];
            if (cz > max_z) max_z = cz;
        }
        double ak = fabs((double)wp[23*k + 18]);
        if (ak > max_panel_area) max_panel_area = ak;
        area_sum += ak;
        double e_loc = 0.0;
        if (nx >= 2 && ny >= 2) {
            int32_t lo_x = 0, hi_x = nx - 2;
            while (lo_x < hi_x) {
                int32_t mid = (lo_x + hi_x + 1) >> 1;
                if ((double)xs[mid] <= px) lo_x = mid;
                else hi_x = mid - 1;
            }
            int32_t lo_y = 0, hi_y = ny - 2;
            while (lo_y < hi_y) {
                int32_t mid = (lo_y + hi_y + 1) >> 1;
                if ((double)ys[mid] <= py) lo_y = mid;
                else hi_y = mid - 1;
            }
            int32_t ix = lo_x, iy = lo_y;
            double dx = (double)xs[ix + 1] - (double)xs[ix];
            double dy = (double)ys[iy + 1] - (double)ys[iy];
            double tx = (dx > 1e-12) ? fmin(1.0, fmax(0.0, (px - (double)xs[ix]) / dx)) : 0.0;
            double ty = (dy > 1e-12) ? fmin(1.0, fmax(0.0, (py - (double)ys[iy]) / dy)) : 0.0;
            double e00 = (double)eta[ix * ny + iy];
            double e10 = (double)eta[(ix + 1) * ny + iy];
            double e01 = (double)eta[ix * ny + (iy + 1)];
            double e11 = (double)eta[(ix + 1) * ny + (iy + 1)];
            e_loc = (1.0 - tx)*(1.0 - ty)*e00 + tx*(1.0 - ty)*e10 + (1.0 - tx)*ty*e01 + tx*ty*e11;
        } else if (nx >= 1 && ny >= 1) {
            e_loc = (double)eta[0];
        }
        eta_wsum += ak * e_loc;
        eta_usum += e_loc;
    }
    double mean_eta = (area_sum > 1e-12) ? (eta_wsum / area_sum) : ((c->NB > 0) ? (eta_usum / (double)c->NB) : 0.0);
    // Local panel-size clearance (does not scale with sqrt(AR) on high-AR foils)
    double h_panel = sqrt(fmax(max_panel_area, 1e-10));
    double z_min = max_z + 0.05 * h_panel;
    return (mean_eta > z_min) ? mean_eta : z_min;
}

void hw_sc_set_state(void* ptr, const float* eta, const float* phiS, const double* xG, const double* q, const double* vG, const double* omega) {
    HwSurfCoupledCtx* c = (HwSurfCoupledCtx*)ptr;
    memcpy([c->beta contents], eta, (size_t)c->NF * 4u);
    memcpy([c->bphiS contents], phiS, (size_t)c->NF * 4u);
    memcpy(c->state.xG, xG, 3 * sizeof(double));
    memcpy(c->state.q, q, 4 * sizeof(double));
    quat_normalize(c->state.q);
    memcpy(c->state.vG, vG, 3 * sizeof(double));
    memcpy(c->state.omega, omega, 3 * sizeof(double));
    memset([c->bphi contents], 0, (size_t)c->N * 4u);
    memset([c->bpsi0 contents], 0, (size_t)c->N * 4u);
    for (int j = 0; j < 6; j++) memset([c->bpsi[j] contents], 0, (size_t)c->N * 4u);
    c->vlm_phi_valid = 0;
    c->vlm_has_gamma_prev = 0;
    c->vlm_has_stage0 = 0;
}

// Dynamically consistent potential-split WLS evaluation (`phi_total = phi_r + phi_v`):
// When `c->has_vlm`, evaluates `hw_vlm_eval_points_grad_f32` at all active query points, subtracts
// `u_v . n` from each query's Neumann BC `gn` before fitting `phi_r` with `k_wls_run`, and adds
// `(phi_v, u_v, H_v, H_v * n)` back into `(phiVal, gradPhi, hessDiag, hessOff, hessN)` so hull
// Bernoulli pressure & `psi_0` m-terms see the full foil-induced velocity and gradient field.
static int sc_wls_eval_split(
    HwSurfCoupledCtx* c, int32_t nq, id<MTLBuffer> bq, id<MTLBuffer> bwls_out,
    const double xG[3], const double q[4]
) {
    void* dp = (__bridge void*)g_dev;
    void* qp = (__bridge void*)g_queue;
    int rc = 0;
    int32_t n_act = 0;
    if (c->has_vlm && nq > 0) {
        if (nq > c->vlm_qcap) {
            c->vlm_qcap = nq;
            c->bvlm_qpts = mk_buf((size_t)nq * 3u * 4u);
            c->bvlm_qfld = mk_buf((size_t)nq * 10u * 4u);
            free(c->vlm_qmap);
            c->vlm_qmap = (int32_t*)malloc((size_t)nq * sizeof(int32_t));
        }
        float* q_p = (float*)[bq contents];
        float* pt_p = (float*)[c->bvlm_qpts contents];
        for (int32_t k = 0; k < nq; k++) {
            if (q_p[k * 8 + 7] > 0.5f) {
                pt_p[n_act * 3 + 0] = q_p[k * 8 + 0];
                pt_p[n_act * 3 + 1] = q_p[k * 8 + 1];
                pt_p[n_act * 3 + 2] = q_p[k * 8 + 2];
                c->vlm_qmap[n_act] = k;
                n_act++;
            }
        }
        if (n_act > 0) {
            int32_t d_ep[3] = { c->NB, c->NW, n_act };
            void* b_ep[5] = {
                (__bridge void*)c->bvlm_wpanels, (__bridge void*)c->bvlm_gamma,
                (__bridge void*)c->bvlm_wake, (__bridge void*)c->bvlm_qpts,
                (__bridge void*)c->bvlm_qfld
            };
            if ((rc = k_vlm_ep_run(dp, qp, d_ep, b_ep, NULL, NULL))) return rc;
            const float* fld = (const float*)[c->bvlm_qfld contents];
            for (int32_t m = 0; m < n_act; m++) {
                int32_t k = c->vlm_qmap[m];
                float nx = q_p[k * 8 + 3], ny = q_p[k * 8 + 4], nz = q_p[k * 8 + 5];
                float uvn = fld[m * 10 + 1] * nx + fld[m * 10 + 2] * ny + fld[m * 10 + 3] * nz;
                q_p[k * 8 + 6] -= uvn;
            }
        }
    }

    int32_t d_wls[8] = { nq, nq * 15, nq * 240, c->N, c->Nx, c->Ny, c->Nz, c->NF };
    double sc_wls[16] = {
        c->h, c->radiusFactor,
        xG[0], xG[1], xG[2],
        c->pivot[0], c->pivot[1], c->pivot[2],
        q[0], q[1], q[2], q[3],
        c->wls_demi_off,
        (double)c->Nx, (double)c->Ny, (double)c->Nz
    };
    void* b_wls[11] = {
        (__bridge void*)bq, (__bridge void*)c->bphi, (__bridge void*)c->bcut,
        (__bridge void*)c->beta, (__bridge void*)(c->has_vlm ? c->bphiS_r : c->bphiS), (__bridge void*)c->bx,
        (__bridge void*)c->by, (__bridge void*)c->bsig, (__bridge void*)c->bshape_r,
        (__bridge void*)c->bshape_a, (__bridge void*)bwls_out
    };
    if ((rc = k_wls_run(dp, qp, d_wls, b_wls, sc_wls, NULL))) return rc;

    if (c->has_vlm && n_act > 0) {
        const float* fld = (const float*)[c->bvlm_qfld contents];
        const float* q_p = (const float*)[bq contents];
        float* wl = (float*)[bwls_out contents];
        for (int32_t m = 0; m < n_act; m++) {
            int32_t k = c->vlm_qmap[m];
            float nx = q_p[k * 8 + 3], ny = q_p[k * 8 + 4], nz = q_p[k * 8 + 5];
            float hxx = fld[m * 10 + 4], hyy = fld[m * 10 + 5], hzz = fld[m * 10 + 6];
            float hxy = fld[m * 10 + 7], hxz = fld[m * 10 + 8], hyz = fld[m * 10 + 9];
            wl[k * 14 + 0] += fld[m * 10 + 0];
            wl[k * 14 + 1] += fld[m * 10 + 1];
            wl[k * 14 + 2] += fld[m * 10 + 2];
            wl[k * 14 + 3] += fld[m * 10 + 3];
            wl[k * 14 + 4] += hxx * nx + hxy * ny + hxz * nz;
            wl[k * 14 + 5] += hxy * nx + hyy * ny + hyz * nz;
            wl[k * 14 + 6] += hxz * nx + hyz * ny + hzz * nz;
            wl[k * 14 + 7] += hxx;
            wl[k * 14 + 8] += hyy;
            wl[k * 14 + 9] += hzz;
            wl[k * 14 + 10] += hxy;
            wl[k * 14 + 11] += hxz;
            wl[k * 14 + 12] += hyz;
        }
    }
    return 0;
}

void hw_sc_superpose_wave(void* ptr, double t, double s_frame) {
    HwSurfCoupledCtx* c = (HwSurfCoupledCtx*)ptr;
    if (c->n_waves <= 0 && c->wave_amp <= 0.0) return;
    if (sc_update_airy_target(c, t, s_frame) != 0) return;
    float* eta = (float*)[c->beta contents];
    float* phiS = (float*)[c->bphiS contents];
    const float* eT = (const float*)[c->betaT contents];
    const float* pT = (const float*)[c->bphiT contents];
    for (int32_t i = 0; i < c->NF; i++) {
        eta[i] += eT[i];
        phiS[i] += pT[i];
    }
}

static int sc_eval_stage(
    HwSurfCoupledCtx* c, const BodyState* st_in, double t, double U, double Udot, double s_frame,
    int save_filled_y0, double vlm_stage_dt,
    float* k_eta_out, float* k_phiS_out, BodyState* k_body_out
) {
    void* dp = (__bridge void*)g_dev;
    void* qp = (__bridge void*)g_queue;
    int rc = 0;

    BodyState s = *st_in;
    double forced_acc = 0.0;
    if (c->forced_dof >= 0 && c->forced_dof < 3 && c->dof_mode[c->forced_dof] == 1) {
        int fd = c->forced_dof;
        double A = c->forced_amp, w = c->forced_omega, Tr = c->forced_ramp_t;
        double r = 1.0, dr = 0.0, d2r = 0.0;
        if (Tr > 1e-12 && t < Tr) {
            // Exact C^2 quintic smoothstep ramp: r(0)=r'(0)=r''(0)=0, r(1)=1, r'(1)=r''(1)=0
            double u = t / Tr;
            double u2 = u * u;
            double om = 1.0 - u;
            r = u2 * u * (10.0 - 15.0 * u + 6.0 * u2);
            dr = (30.0 * u2 * om * om) / Tr;
            d2r = (60.0 * u * om * (1.0 - 2.0 * u)) / (Tr * Tr);
        }
        double sw = sin(w * t), cw_t = cos(w * t);
        s.xG[fd] = c->x0.xG[fd] + r * A * sw;
        s.vG[fd] = dr * A * sw + r * A * w * cw_t;
        forced_acc = d2r * A * sw + 2.0 * dr * A * w * cw_t - r * A * w * w * sw;
    }
    quat_normalize(s.q);
    c->brick_meta[24] = s.xG[0]; c->brick_meta[25] = s.xG[1];
    c->brick_meta[26] = c->has_hull ? s.xG[2] : 1.0e6;
    c->brick_meta[27] = c->pivot[0]; c->brick_meta[28] = c->pivot[1]; c->brick_meta[29] = c->pivot[2];
    c->brick_meta[30] = s.q[0]; c->brick_meta[31] = s.q[1]; c->brick_meta[32] = s.q[2]; c->brick_meta[33] = s.q[3];
    c->brick_meta[34] = c->wls_demi_off;

    if ((rc = sc_update_airy_target(c, t, s_frame))) return 900 + rc;
    double cw = wave_transparency(c, t);

    // 1. Waterplane fill (or open-water copy when `!c->has_hull`)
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
        const float* e_src = (const float*)[c->beta contents];
        const float* p_src = (const float*)[c->bphiS contents];
        float* wp_dst = (float*)[c->bwp contents];
        memset(wp_dst, 0, (size_t)c->NF * 20u);
        for (int32_t i = 0; i < c->NF; i++) {
            wp_dst[5*i + 0] = e_src[i];
            wp_dst[5*i + 1] = p_src[i];
        }
    }
    if (save_filled_y0) {
        memcpy(c->eta0, [c->beta contents], (size_t)c->NF * 4u);
        memcpy(c->phiS0, [c->bphiS contents], (size_t)c->NF * 4u);
    }

    // 2. Cut-cell assemble + MG coarsen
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

    // 3. Clip surface triangles ONCE per stage if surface_wls enabled
    if (c->has_hull && c->use_surface_wls && c->NT > 0) {
        int32_t d_clip[5] = { c->NT, c->NT2, c->Nx, c->Ny, c->NF };
        double sc_clip[12] = {
            s.xG[0], s.xG[1], s.xG[2],
            c->pivot[0], c->pivot[1], c->pivot[2],
            s.q[0], s.q[1], s.q[2], s.q[3],
            (double)c->Nx, (double)c->Ny
        };
        void* b_clip[6] = {
            (__bridge void*)c->btris, (__bridge void*)c->beta, (__bridge void*)c->bx,
            (__bridge void*)c->by, (__bridge void*)c->bshape_nt2, (__bridge void*)c->bwet
        };
        if ((rc = k_clip_run(dp, qp, d_clip, b_clip, sc_clip, NULL))) return 3500 + rc;
    }

    // 4. Velocity potential `phi` solve (or 2-way potential split `phi = phi_r + phi_v` when VLM foil enabled!)
    id<MTLBuffer> vlm_wake_use = c->bvlm_wake;
    if (c->has_vlm) {
        int32_t d_xf[1] = { c->NB };
        double sc_xf[10] = {
            s.xG[0], s.xG[1], s.xG[2],
            c->pivot[0], c->pivot[1], c->pivot[2],
            s.q[0], s.q[1], s.q[2], s.q[3]
        };
        void* b_xf[2] = { (__bridge void*)c->bvlm_panels, (__bridge void*)c->bvlm_wpanels };
        if ((rc = k_vlm_xf_run(dp, qp, d_xf, b_xf, sc_xf, NULL))) return 3800 + rc;

        const float* wp_v = (const float*)[c->bvlm_wpanels contents];
        float* pts_v = (float*)[c->bvlm_pts contents];
        for (int32_t k = 0; k < c->NB; k++) {
            pts_v[3*k + 0] = wp_v[23*k + 12];
            pts_v[3*k + 1] = wp_v[23*k + 13];
            pts_v[3*k + 2] = wp_v[23*k + 14];
        }

        // For RK4 stages 2-4 (`vlm_stage_dt > 0`), advance a temporary scratch wake from the
        // step-start `bvlm_wake` to `t0 + vlm_stage_dt` using Stage 1's `bvlm_gamma_stage0_buf`
        // so the moving TE stays attached to the wake LE and wake-shedding `gammaDot_0` is
        // captured consistently across all four RK4 stages.
        if (vlm_stage_dt > 0.0 && c->vlm_has_stage0) {
            int32_t d_wk[3] = { c->NB, c->NW, c->NS };
            double sc_wk[9] = {
                (double)c->vlm_head_row, (double)c->vlm_prev_row, (double)c->vlm_has_prev,
                -U, 0.0, 0.0,
                vlm_stage_dt, c->vlm_wake_eps, (double)c->NS
            };
            void* b_wk[5] = {
                (__bridge void*)c->bvlm_wake, (__bridge void*)c->bvlm_wpanels,
                (__bridge void*)c->bvlm_gamma_stage0_buf, (__bridge void*)c->bvlm_te_idx,
                (__bridge void*)c->bvlm_wake_tmp
            };
            if ((rc = k_vlm_wk_run(dp, qp, d_wk, b_wk, sc_wk, NULL))) return 3805 + rc;
            vlm_wake_use = c->bvlm_wake_tmp;
        }

        // Seed uExt from previously solved regular potential `phi_r` (which already contains
        // incident Airy wave `phi_I + phi_scattered`); only seed with analytic Airy orbital
        // velocity on cold start before the first PCG solve so `grad(phi_I)` is never double-counted.
        if (c->vlm_phi_valid) {
            int32_t d_igv[6] = { c->NB, c->N, c->Nx, c->Ny, c->Nz, c->NF };
            double sc_igv[5] = { 1.0, c->h, (double)c->Nx, (double)c->Ny, (double)c->Nz };
            void* b_igv[9] = {
                (__bridge void*)c->bvlm_pts, (__bridge void*)c->bphi, (__bridge void*)c->bphiS_r,
                (__bridge void*)c->bcut, (__bridge void*)c->beta, (__bridge void*)c->bx,
                (__bridge void*)c->by, (__bridge void*)c->bsig, (__bridge void*)c->bvlm_uext
            };
            if ((rc = k_vlm_igv_run(dp, qp, d_igv, b_igv, sc_igv, NULL))) return 3810 + rc;
        } else {
            memset([c->bvlm_uext contents], 0, (size_t)c->NB * 3u * 4u);
            sc_add_airy_vel_at_pts(c, t, s_frame, c->NB, pts_v, (float*)[c->bvlm_uext contents]);
        }

        // Aitken-relaxed VLM <-> 3D sigma-grid `phi_r` fixed-point coupling: converges the
        // free-surface reflection operator even at shallow submergence (`rho_img -> 1`) so
        // `gam_cur` matches the `imageMode = +1` added-mass operator in `g_acc` / `A_foil`.
        int32_t n_it = (c->vlm_iters > 8) ? c->vlm_iters : 8;
        double omega_ait = 0.5;
        for (int32_t it = 0; it < n_it; it++) {
            int32_t d_gam[2] = { c->NB, c->NW };
            double sc_gam[11] = {
                s.xG[0], s.xG[1], s.xG[2],
                U + s.vG[0], s.vG[1], s.vG[2],
                s.omega[0], s.omega[1], s.omega[2],
                0.0, 0.0
            };
            void* b_gam[4] = {
                (__bridge void*)c->bvlm_wpanels, (__bridge void*)vlm_wake_use,
                (__bridge void*)c->bvlm_uext, (__bridge void*)c->bvlm_gamma
            };
            if ((rc = k_vlm_gam_run(dp, qp, d_gam, b_gam, sc_gam, NULL))) return 3820 + rc;

            float* gam_p = (float*)[c->bvlm_gamma contents];
            int converged = 0;
            if (it > 0) {
                double r_norm2 = 0.0, g_norm2 = 0.0, dr_norm2 = 0.0, rp_dot_dr = 0.0;
                for (int32_t i = 0; i < c->NB; i++) {
                    double g_raw = (double)gam_p[i];
                    double g_old = (double)c->vlm_gam_it_prev[i];
                    double r_k = g_raw - g_old;
                    r_norm2 += r_k * r_k;
                    g_norm2 += g_raw * g_raw;
                    if (it >= 2) {
                        double r_p = (double)c->vlm_gam_r_prev[i];
                        double dr = r_k - r_p;
                        dr_norm2 += dr * dr;
                        rp_dot_dr += r_p * dr;
                    }
                }
                double rel_r = sqrt(r_norm2) / fmax(sqrt(g_norm2), 1e-12);
                if (rel_r < 1e-4) {
                    converged = 1;
                } else {
                    if (it >= 2 && dr_norm2 > 1e-24) {
                        double w_new = -omega_ait * rp_dot_dr / dr_norm2;
                        if (w_new < 0.25) w_new = 0.25;
                        if (w_new > 1.0) w_new = 1.0;
                        omega_ait = w_new;
                    } else {
                        omega_ait = 0.5;
                    }
                    for (int32_t i = 0; i < c->NB; i++) {
                        double g_old = (double)c->vlm_gam_it_prev[i];
                        double r_k = (double)gam_p[i] - g_old;
                        c->vlm_gam_r_prev[i] = (float)r_k;
                        double g_mix = g_old + omega_ait * r_k;
                        gam_p[i] = (float)g_mix;
                        c->vlm_gam_it_prev[i] = (float)g_mix;
                    }
                }
            } else {
                memcpy(c->vlm_gam_it_prev, gam_p, (size_t)c->NB * 4u);
            }
            if (converged) break;

            int32_t d_efs[5] = { c->NB, c->NW, c->NF, c->Nx, c->Ny };
            double sc_efs[1] = { (double)c->Ny };
            void* b_efs[7] = {
                (__bridge void*)c->bvlm_wpanels, (__bridge void*)c->bvlm_gamma, (__bridge void*)vlm_wake_use,
                (__bridge void*)c->bx, (__bridge void*)c->by, (__bridge void*)c->beta, (__bridge void*)c->bvlm_fs
            };
            if ((rc = k_vlm_efs_run(dp, qp, d_efs, b_efs, sc_efs, NULL))) return 3830 + rc;

            const float* pS_tot = (const float*)[c->bphiS contents];
            const float* fs_vlm = (const float*)[c->bvlm_fs contents];
            float* pS_r = (float*)[c->bphiS_r contents];
            for (int32_t ij = 0; ij < c->NF; ij++) pS_r[ij] = pS_tot[ij] - fs_vlm[4*ij + 0];

            if (c->n_waves > 0) {
                int32_t d_iwrhs[3] = { c->N, c->NF, c->n_waves };
                double sc_iwrhs[18] = {
                    U + s.vG[0], s.vG[1], s.vG[2],
                    s.omega[0], s.omega[1], s.omega[2],
                    s.xG[0], s.xG[1], s.xG[2],
                    cw, t, s_frame, c->h, c->grav,
                    (double)c->Nx, (double)c->Ny, (double)c->Nz, (double)c->use_cross
                };
                void* b_iwrhs[4] = {
                    (__bridge void*)c->bcut, (__bridge void*)c->bphiS_r,
                    (__bridge void*)c->bwaves, (__bridge void*)c->brhs
                };
                if ((rc = k_iwrhs_run(dp, qp, d_iwrhs, b_iwrhs, sc_iwrhs, NULL))) return 4000 + rc;
            } else {
                int32_t d_wrhs[2] = { c->N, c->NF };
                double sc_wrhs[23] = {
                    U + s.vG[0], s.vG[1], s.vG[2],
                    s.omega[0], s.omega[1], s.omega[2],
                    s.xG[0], s.xG[1], s.xG[2],
                    c->wave_amp, c->wave_k, c->wave_omega, c->wave_beta, c->wave_phase,
                    cw, t, s_frame, c->h, c->grav,
                    (double)c->Nx, (double)c->Ny, (double)c->Nz, (double)c->use_cross
                };
                void* b_wrhs[3] = { (__bridge void*)c->bcut, (__bridge void*)c->bphiS_r, (__bridge void*)c->brhs };
                if ((rc = k_wrhs_run(dp, qp, d_wrhs, b_wrhs, sc_wrhs, NULL))) return 4000 + rc;
            }

            if (c->has_hull) {
                int32_t d_crhs[3] = { c->N, c->NB, c->NW };
                void* b_crhs[5] = {
                    (__bridge void*)c->bcut, (__bridge void*)c->bvlm_wpanels,
                    (__bridge void*)c->bvlm_gamma, (__bridge void*)vlm_wake_use,
                    (__bridge void*)c->bvlm_crhs
                };
                if ((rc = k_vlm_crhs_run(dp, qp, d_crhs, b_crhs, NULL, NULL))) return 3840 + rc;
                float* rhs_p = (float*)[c->brhs contents];
                const float* cr_p = (const float*)[c->bvlm_crhs contents];
                for (int32_t i = 0; i < c->N; i++) rhs_p[i] += cr_p[i];
            }

            if ((rc = sc_run_pcg(c, c->brhs, c->bphi))) return 4100 + rc;
            float* ph = (float*)[c->bphi contents];
            for (int32_t ix = 0; ix < c->Nx; ix++)
                for (int32_t iy = 0; iy < c->Ny; iy++)
                    ph[(ix * c->Ny + iy) * c->Nz + (c->Nz - 1)] = pS_r[ix * c->Ny + iy];
            c->vlm_phi_valid = 1;

            if (it + 1 < n_it) {
                int32_t d_igv[6] = { c->NB, c->N, c->Nx, c->Ny, c->Nz, c->NF };
                double sc_igv[5] = { 1.0, c->h, (double)c->Nx, (double)c->Ny, (double)c->Nz };
                void* b_igv[9] = {
                    (__bridge void*)c->bvlm_pts, (__bridge void*)c->bphi, (__bridge void*)c->bphiS_r,
                    (__bridge void*)c->bcut, (__bridge void*)c->beta, (__bridge void*)c->bx,
                    (__bridge void*)c->by, (__bridge void*)c->bsig, (__bridge void*)c->bvlm_uext
                };
                if ((rc = k_vlm_igv_run(dp, qp, d_igv, b_igv, sc_igv, NULL))) return 3850 + rc;
            }
        }
    } else {
        if (c->n_waves > 0) {
            int32_t d_iwrhs[3] = { c->N, c->NF, c->n_waves };
            double sc_iwrhs[18] = {
                U + s.vG[0], s.vG[1], s.vG[2],
                s.omega[0], s.omega[1], s.omega[2],
                s.xG[0], s.xG[1], s.xG[2],
                cw, t, s_frame, c->h, c->grav,
                (double)c->Nx, (double)c->Ny, (double)c->Nz, (double)c->use_cross
            };
            void* b_iwrhs[4] = {
                (__bridge void*)c->bcut, (__bridge void*)c->bphiS,
                (__bridge void*)c->bwaves, (__bridge void*)c->brhs
            };
            if ((rc = k_iwrhs_run(dp, qp, d_iwrhs, b_iwrhs, sc_iwrhs, NULL))) return 4000 + rc;
        } else {
            int32_t d_wrhs[2] = { c->N, c->NF };
            double sc_wrhs[23] = {
                U + s.vG[0], s.vG[1], s.vG[2],
                s.omega[0], s.omega[1], s.omega[2],
                s.xG[0], s.xG[1], s.xG[2],
                c->wave_amp, c->wave_k, c->wave_omega, c->wave_beta, c->wave_phase,
                cw, t, s_frame, c->h, c->grav,
                (double)c->Nx, (double)c->Ny, (double)c->Nz, (double)c->use_cross
            };
            void* b_wrhs[3] = { (__bridge void*)c->bcut, (__bridge void*)c->bphiS, (__bridge void*)c->brhs };
            if ((rc = k_wrhs_run(dp, qp, d_wrhs, b_wrhs, sc_wrhs, NULL))) return 4000 + rc;
        }
        if ((rc = sc_run_pcg(c, c->brhs, c->bphi))) return 4100 + rc;
        {
            float* ph = (float*)[c->bphi contents];
            const float* pS = (const float*)[c->bphiS contents];
            for (int32_t ix = 0; ix < c->Nx; ix++)
                for (int32_t iy = 0; iy < c->Ny; iy++)
                    ph[(ix * c->Ny + iy) * c->Nz + (c->Nz - 1)] = pS[ix * c->Ny + iy];
        }
    }

    // 5. Modal potentials `psi_j` + added mass A[:, j] (hull + optional VLM foil A_foil!)
    double A_mat[36] = {0};
    if (c->has_hull) {
        for (int j = 0; j < 6; j++) {
            if (c->dof_mode[j] == 1 && j != c->forced_dof) continue;
            int32_t d_mr[1] = { c->N };
            double sc_mr[4] = { s.xG[0], s.xG[1], s.xG[2], (double)j };
            void* b_mr[2] = { (__bridge void*)c->bcut, (__bridge void*)c->brhs };
            if ((rc = k_mrhs_run(dp, qp, d_mr, b_mr, sc_mr, NULL))) return 4200 + j*10 + rc;
            if ((rc = sc_run_pcg(c, c->brhs, c->bpsi[j]))) return 4300 + j*10 + rc;
            float* pj = (float*)[c->bpsi[j] contents];
            for (int32_t ix = 0; ix < c->Nx; ix++)
                for (int32_t iy = 0; iy < c->Ny; iy++)
                    pj[(ix * c->Ny + iy) * c->Nz + (c->Nz - 1)] = 0.0f;

            double col_j[6] = {0};
            if (c->use_surface_wls && c->NT > 0) {
                int32_t d_smq[1] = { c->NT2 };
                double sc_smq[4] = { s.xG[0], s.xG[1], s.xG[2], (double)j };
                void* b_smq[2] = { (__bridge void*)c->bwet, (__bridge void*)c->bsq };
                if ((rc = k_smq_run(dp, qp, d_smq, b_smq, sc_smq, NULL))) return 4400 + j*10 + rc;

                int32_t d_wls[8] = { c->NT2, c->NT2 * 15, c->NT2 * 240, c->N, c->Nx, c->Ny, c->Nz, c->NF };
                double sc_wls[16] = {
                    c->h, c->radiusFactor,
                    s.xG[0], s.xG[1], s.xG[2],
                    c->pivot[0], c->pivot[1], c->pivot[2],
                    s.q[0], s.q[1], s.q[2], s.q[3],
                    c->wls_demi_off,
                    (double)c->Nx, (double)c->Ny, (double)c->Nz
                };
                void* b_wls[11] = {
                    (__bridge void*)c->bsq, (__bridge void*)c->bpsi[j], (__bridge void*)c->bcut,
                    (__bridge void*)c->beta, (__bridge void*)c->bzeroNF, (__bridge void*)c->bx,
                    (__bridge void*)c->by, (__bridge void*)c->bsig, (__bridge void*)c->bshape_r,
                    (__bridge void*)c->bshape_a, (__bridge void*)c->bwls
                };
                if ((rc = k_wls_run(dp, qp, d_wls, b_wls, sc_wls, NULL))) return 4420 + j*10 + rc;

                int32_t d_smww[1] = { c->NT2 };
                double sc_smww[4] = { c->rho, s.xG[0], s.xG[1], s.xG[2] };
                void* b_smww[2] = { (__bridge void*)c->bwet, (__bridge void*)c->bwls };
                if ((rc = k_smww_run(dp, qp, d_smww, b_smww, sc_smww, col_j))) return 4450 + j*10 + rc;
            } else {
                int32_t d_mw[1] = { c->N };
                double sc_mw[7] = { c->rho, s.xG[0], s.xG[1], s.xG[2], (double)c->Nx, (double)c->Ny, (double)c->Nz };
                void* b_mw[2] = { (__bridge void*)c->bpsi[j], (__bridge void*)c->bcut };
                if ((rc = k_mw_run(dp, qp, d_mw, b_mw, sc_mw, col_j))) return 4400 + j*10 + rc;
            }
            for (int i = 0; i < 6; i++) A_mat[i * 6 + j] = col_j[i];
        }
    }
    double vlm_z_img = 0.0;
    if (c->has_vlm) {
        vlm_z_img = sc_vlm_mean_eta(c);
        int32_t d_am[1] = { c->NB };
        double sc_am[6] = { s.xG[0], s.xG[1], s.xG[2], c->rho, (double)c->vlm_am_image_mode, vlm_z_img };
        void* b_am[2] = { (__bridge void*)c->bvlm_wpanels, (__bridge void*)c->bvlm_am };
        if ((rc = k_vlm_am_run(dp, qp, d_am, b_am, sc_am, NULL))) return 4500 + rc;
        const float* af = (const float*)[c->bvlm_am contents];
        for (int i = 0; i < 36; i++) {
            c->last_foil_A[i] = (double)af[i];
            A_mat[i] += (double)af[i];
        }
    }

    // 6. Free-surface Zakharov RHS (when VLM enabled, inject exact `phi_v + (h+eta)*sig*w_v` into top 4
    //    sub-surface nodes so `k_fs_run` evaluates exact `w_total = w_r + w_v` with `wp.phiS = phiS_total`!)
    if (c->has_vlm) {
        float* ph = (float*)[c->bphi contents];
        const float* fs_vlm = (const float*)[c->bvlm_fs contents];
        const float* e_cur = (const float*)[c->beta contents];
        const float* sig_p = (const float*)[c->bsig contents];
        int32_t nz = c->Nz;
        for (int32_t ij = 0; ij < c->NF; ij++) {
            float pv = fs_vlm[4*ij + 0];
            float wv = fs_vlm[4*ij + 3];
            float dcol = (float)c->h + e_cur[ij];
            int32_t base = ij * nz;
            for (int k = 1; k <= 4 && k < nz; k++) {
                int32_t idx = base + (nz - 1 - k);
                c->phi_top4_save[4*ij + (k - 1)] = ph[idx];
                ph[idx] += pv + dcol * sig_p[nz - 1 - k] * wv;
            }
        }
    }
    int32_t d_fs[7] = { c->N, c->Nx, c->Ny, c->Nz, c->NF, 5*c->Nx, 5*c->Ny };
    double sc_fs[12] = {
        c->wsig[0], c->wsig[1], c->wsig[2], c->wsig[3], c->wsig[4],
        c->h, c->grav, U, c->upwind, (double)c->Nx, (double)c->Ny, (double)c->Nz
    };
    void* b_fs[16] = {
        (__bridge void*)c->bphi, (__bridge void*)c->bcut, (__bridge void*)c->bwp,
        (__bridge void*)c->bnu, (__bridge void*)c->betaT, (__bridge void*)c->bphiT,
        (__bridge void*)c->bx, (__bridge void*)c->by, (__bridge void*)c->bsig,
        (__bridge void*)c->bsx_idx, (__bridge void*)c->bsx_d1, (__bridge void*)c->bsx_d4,
        (__bridge void*)c->bsy_idx, (__bridge void*)c->bsy_d1, (__bridge void*)c->bsy_d4,
        (__bridge void*)c->bfs_out
    };
    rc = k_fs_run(dp, qp, d_fs, b_fs, sc_fs, NULL);
    if (c->has_vlm) {
        float* ph = (float*)[c->bphi contents];
        int32_t nz = c->Nz;
        for (int32_t ij = 0; ij < c->NF; ij++) {
            int32_t base = ij * nz;
            for (int k = 1; k <= 4 && k < nz; k++) {
                ph[base + (nz - 1 - k)] = c->phi_top4_save[4*ij + (k - 1)];
            }
        }
    }
    if (rc) return 5000 + rc;
    const float* fs_out = (const float*)[c->bfs_out contents];
    float* p0_dir = (float*)[c->bpsi0_dir contents];
    for (int32_t i = 0; i < c->NF; i++) {
        k_eta_out[i]  = fs_out[3*i + 0];
        k_phiS_out[i] = fs_out[3*i + 1];
        p0_dir[i]     = fs_out[3*i + 1] - fs_out[3*i + 2] * fs_out[3*i + 0];
    }

    // 7. Acceleration potential `psi_0` RHS (hull only)
    double F0_all[10] = {0};
    if (c->has_hull) {
        int is_moving = (fabs(s.vG[0]) > 1e-12 || fabs(s.vG[1]) > 1e-12 || fabs(s.vG[2]) > 1e-12 ||
                         fabs(s.omega[0]) > 1e-12 || fabs(s.omega[1]) > 1e-12 || fabs(s.omega[2]) > 1e-12);
        if (c->use_surface_wls && is_moving) {
            const float* cd = (const float*)[c->bcut contents];
            int32_t* hidx = (int32_t*)[c->bhull_idx contents];
            int32_t* c2h = (int32_t*)[c->bcell_to_hull contents];
            int32_t nh = 0;
            for (int32_t idx = 0; idx < c->N; idx++) {
                const float* cs = cd + (size_t)idx * 20u;
                float s2 = cs[11]*cs[11] + cs[12]*cs[12] + cs[13]*cs[13];
                if (cs[9] > 0.5f && s2 > 1e-24f && nh < c->maxNH) {
                    hidx[nh] = idx;
                    c2h[idx] = nh;
                    nh++;
                } else {
                    c2h[idx] = -1;
                }
            }
            int32_t nh_run = (nh > 0) ? nh : 1;
            if (nh == 0) hidx[0] = -1;
            int32_t d_cq[2] = { nh_run, c->N };
            double sc_cq[10] = {
                U, s.vG[0], s.vG[1], s.vG[2],
                s.omega[0], s.omega[1], s.omega[2],
                s.xG[0], s.xG[1], s.xG[2]
            };
            void* b_cq[3] = { (__bridge void*)c->bhull_idx, (__bridge void*)c->bcut, (__bridge void*)c->bcq };
            if ((rc = k_cq_run(dp, qp, d_cq, b_cq, sc_cq, NULL))) return 6010 + rc;

            if ((rc = sc_wls_eval_split(c, nh_run, c->bcq, c->bcwls, s.xG, s.q))) return 6020 + rc;

            const float* cwl_p = (const float*)[c->bcwls contents];
            int32_t nh_ok = 0;
            for (int32_t k = 0; k < nh; k++) {
                int32_t okv;
                memcpy(&okv, &cwl_p[k * 14 + 13], sizeof(int32_t));
                if (okv != 0) nh_ok++;
            }
            c->last_nh = nh; c->last_nh_ok = nh_ok;

            int32_t d_wp0[3] = { c->N, nh_run, c->NF };
            double sc_wp0[15] = {
                U, Udot,
                s.vG[0], s.vG[1], s.vG[2],
                s.omega[0], s.omega[1], s.omega[2],
                s.xG[0], s.xG[1], s.xG[2],
                (double)c->Nx, (double)c->Ny, (double)c->Nz, (double)c->use_cross
            };
            void* b_wp0[5] = {
                (__bridge void*)c->bcut, (__bridge void*)c->bcwls, (__bridge void*)c->bcell_to_hull,
                (__bridge void*)c->bpsi0_dir, (__bridge void*)c->brhs
            };
            if ((rc = k_wp0_run(dp, qp, d_wp0, b_wp0, sc_wp0, NULL))) return 6030 + rc;
        } else {
            int32_t d_p0[5] = { c->N, c->Nx, c->Ny, c->Nz, c->NF };
            double sc_p0[16] = {
                c->h, U, Udot,
                s.vG[0], s.vG[1], s.vG[2],
                s.omega[0], s.omega[1], s.omega[2],
                s.xG[0], s.xG[1], s.xG[2],
                (double)c->Nx, (double)c->Ny, (double)c->Nz, (double)c->use_cross
            };
            void* b_p0[9] = {
                (__bridge void*)c->bphi, (__bridge void*)c->bcut, (__bridge void*)c->bfs_out,
                (__bridge void*)(c->has_vlm ? c->bphiS_r : c->bphiS), (__bridge void*)c->beta,
                (__bridge void*)c->bx, (__bridge void*)c->by, (__bridge void*)c->bsig,
                (__bridge void*)c->brhs
            };
            if ((rc = k_p0rhs_run(dp, qp, d_p0, b_p0, sc_p0, NULL))) return 6000 + rc;
        }
        if ((rc = sc_run_pcg(c, c->brhs, c->bpsi0))) return 6100 + rc;
        {
            float* p0 = (float*)[c->bpsi0 contents];
            const float* cd = (const float*)[c->bcut contents];
            for (int32_t ix = 0; ix < c->Nx; ix++) {
                for (int32_t iy = 0; iy < c->Ny; iy++) {
                    int32_t ij = ix * c->Ny + iy;
                    float psi0D = p0_dir[ij];
                    int32_t top_idx = ij * c->Nz + (c->Nz - 1);
                    int32_t sub_idx = ij * c->Nz + (c->Nz - 2);
                    if (cd[(size_t)sub_idx * 20u + 9u] > 0.5f) {
                        p0[top_idx] = 0.75f * psi0D + 0.25f * p0[sub_idx];
                    } else {
                        p0[top_idx] = psi0D;
                    }
                }
            }
        }

        // 8. Acceleration-independent hull forces F0 (with live dry-transom BC when enabled!)
        if (c->use_surface_wls && c->NT > 0) {
            double dry_f = c->transom_dry_frac;
            double sep_f = c->transom_sep_frac;
            if (c->transom_auto) {
                double hyd_st[11] = {0};
                int32_t d_hyd[1] = { c->NT2 };
                double sc_hyd[5] = { s.xG[0], s.xG[1], s.xG[2], c->rho, c->grav };
                void* b_hyd[1] = { (__bridge void*)c->bwet };
                if ((rc = k_hyd_run(dp, qp, d_hyd, b_hyd, sc_hyd, hyd_st))) return 7005 + rc;
                dry_f = doctors_dry_frac_c(U + s.vG[0], hyd_st[10], c->grav);
            }
            c->last_dry_frac = dry_f;

            int32_t d_sq[1] = { c->NT2 };
            double sc_sq[10] = {
                U, s.vG[0], s.vG[1], s.vG[2],
                s.omega[0], s.omega[1], s.omega[2],
                s.xG[0], s.xG[1], s.xG[2]
            };
            void* b_sq[2] = { (__bridge void*)c->bwet, (__bridge void*)c->bsq };
            if ((rc = k_sq_run(dp, qp, d_sq, b_sq, sc_sq, NULL))) return 7010 + rc;

            if ((rc = sc_wls_eval_split(c, c->NT2, c->bsq, c->bwls, s.xG, s.q))) return 7020 + rc;

            // 8a. 2nd-order degree-3 harmonic WLS reconstruction of unsteady `psi0` on `wetTris`
            //     using exact kinematic Neumann BC `d(psi0)/dn = q_0` (HullWave eq. 8.6) and free-surface
            //     Dirichlet `bpsi0_dir`, eliminating O(dx) fluid-offset phase/amplitude bias at the waterline.
            int32_t d_p0q[1] = { c->NT2 };
            double sc_p0q[11] = {
                U, Udot,
                s.vG[0], s.vG[1], s.vG[2],
                s.omega[0], s.omega[1], s.omega[2],
                s.xG[0], s.xG[1], s.xG[2]
            };
            void* b_p0q[3] = { (__bridge void*)c->bwet, (__bridge void*)c->bwls, (__bridge void*)c->bp0q };
            if ((rc = k_sp0q_run(dp, qp, d_p0q, b_p0q, sc_p0q, NULL))) return 7022 + rc;

            int32_t d_wls_p0[8] = { c->NT2, c->NT2 * 15, c->NT2 * 240, c->N, c->Nx, c->Ny, c->Nz, c->NF };
            double sc_wls_p0[16] = {
                c->h, c->radiusFactor,
                s.xG[0], s.xG[1], s.xG[2],
                c->pivot[0], c->pivot[1], c->pivot[2],
                s.q[0], s.q[1], s.q[2], s.q[3],
                c->wls_demi_off,
                (double)c->Nx, (double)c->Ny, (double)c->Nz
            };
            void* b_wls_p0[11] = {
                (__bridge void*)c->bp0q, (__bridge void*)c->bpsi0, (__bridge void*)c->bcut,
                (__bridge void*)c->beta, (__bridge void*)c->bpsi0_dir, (__bridge void*)c->bx,
                (__bridge void*)c->by, (__bridge void*)c->bsig, (__bridge void*)c->bshape_r,
                (__bridge void*)c->bshape_a, (__bridge void*)c->bwls_p0
            };
            if ((rc = k_wls_run(dp, qp, d_wls_p0, b_wls_p0, sc_wls_p0, NULL))) return 7025 + rc;

            int32_t d_sfrc[6] = { c->NT2, c->N, c->Nx, c->Ny, c->Nz, c->NF };
            double sc_sfrc[12] = {
                c->h, c->rho, c->grav, U, dry_f, sep_f,
                s.xG[0], s.xG[1], s.xG[2],
                (double)c->Nx, (double)c->Ny, (double)c->Nz
            };
            void* b_sfrc[10] = {
                (__bridge void*)c->bwet, (__bridge void*)c->bwls, (__bridge void*)c->bwls_p0,
                (__bridge void*)c->bpsi0, (__bridge void*)c->bpsi0_dir, (__bridge void*)c->bcut,
                (__bridge void*)c->beta, (__bridge void*)c->bx, (__bridge void*)c->by, (__bridge void*)c->bsig
            };
            if ((rc = k_sfrcw_run(dp, qp, d_sfrc, b_sfrc, sc_sfrc, F0_all))) return 7030 + rc;

            const float* wt_p = (const float*)[c->bwet contents];
            const float* wl_p = (const float*)[c->bwls contents];
            int32_t nwet = 0, nok = 0;
            for (int32_t k = 0; k < c->NT2; k++) {
                if (wt_p[k * 18 + 15] > 1e-14f) {
                    nwet++;
                    int32_t okv;
                    memcpy(&okv, &wl_p[k * 14 + 13], sizeof(int32_t));
                    if (okv != 0) nok++;
                }
            }
            c->last_n_wet = nwet; c->last_n_ok = nok;
        } else {
            int32_t d_frc[5] = { c->N, c->Nx, c->Ny, c->Nz, c->NF };
            double sc_frc[16] = {
                c->h, c->rho, c->grav, U,
                U + s.vG[0], s.vG[1], s.vG[2],
                s.omega[0], s.omega[1], s.omega[2],
                s.xG[0], s.xG[1], s.xG[2],
                (double)c->Nx, (double)c->Ny, (double)c->Nz
            };
            void* b_frc[8] = {
                (__bridge void*)c->bphi, (__bridge void*)c->bpsi0, (__bridge void*)c->bcut,
                (__bridge void*)(c->has_vlm ? c->bphiS_r : c->bphiS), (__bridge void*)c->beta,
                (__bridge void*)c->bx, (__bridge void*)c->by, (__bridge void*)c->bsig
            };
            if ((rc = k_frc_run(dp, qp, d_frc, b_frc, sc_frc, F0_all))) return 7000 + rc;
        }
    }

    // 8b. VLM foil circulatory + acceleration-split unsteady gammaDot_0 force & moment
    //     (rigid-body acceleration added mass `A_foil @ acc` is carried implicitly on LHS!)
    if (c->has_vlm) {
        const float* gam_cur = (const float*)[c->bvlm_gamma contents];
        float* gdot_out = (float*)[c->bvlm_gammadot contents];
        // Reference state: Stage 1 (save_filled_y0) diffs against previous step; Stages 2-4 diff against Stage 1
        int has_ref = save_filled_y0 ? c->vlm_has_gamma_prev : c->vlm_has_stage0;
        double t_ref = save_filled_y0 ? c->vlm_t_prev : c->vlm_t_stage0;
        const double* vG_ref = save_filled_y0 ? c->vlm_vG_prev : c->vlm_vG_stage0;
        const double* om_ref = save_filled_y0 ? c->vlm_omega_prev : c->vlm_omega_stage0;
        const float* gam_ref = save_filled_y0 ? c->vlm_gamma_prev : c->vlm_gamma_stage0;
        double dt_g = t - t_ref;

        if (c->vlm_enable_gammadot && has_ref && dt_g > 1e-9) {
            double dvG[3] = { s.vG[0] - vG_ref[0], s.vG[1] - vG_ref[1], s.vG[2] - vG_ref[2] };
            double dOm[3] = { s.omega[0] - om_ref[0], s.omega[1] - om_ref[1], s.omega[2] - om_ref[2] };
            double dv_norm = fabs(dvG[0]) + fabs(dvG[1]) + fabs(dvG[2]) + fabs(dOm[0]) + fabs(dOm[1]) + fabs(dOm[2]);
            if (dv_norm > 1e-12) {
                int32_t d_gacc[2] = { c->NB, 1 };
                double sc_gacc[11] = {
                    s.xG[0], s.xG[1], s.xG[2],
                    dvG[0], dvG[1], dvG[2],
                    dOm[0], dOm[1], dOm[2],
                    (double)c->vlm_am_image_mode, vlm_z_img
                };
                void* b_gacc[4] = {
                    (__bridge void*)c->bvlm_wpanels, (__bridge void*)c->bvlm_wake_zero,
                    (__bridge void*)c->bvlm_uext_zero, (__bridge void*)c->bvlm_gamma_acc
                };
                if ((rc = k_vlm_gam_run(dp, qp, d_gacc, b_gacc, sc_gacc, NULL))) return 7450 + rc;
                const float* g_acc = (const float*)[c->bvlm_gamma_acc contents];
                for (int32_t i = 0; i < c->NB; i++) {
                    gdot_out[i] = (float)(((double)gam_cur[i] - (double)gam_ref[i] - (double)g_acc[i]) / dt_g);
                }
            } else {
                for (int32_t i = 0; i < c->NB; i++) {
                    gdot_out[i] = (float)(((double)gam_cur[i] - (double)gam_ref[i]) / dt_g);
                }
            }
        } else {
            memset(gdot_out, 0, (size_t)c->NB * 4u);
        }

        if (save_filled_y0) {
            c->vlm_t_stage0 = t;
            memcpy(c->vlm_vG_stage0, s.vG, 3 * sizeof(double));
            memcpy(c->vlm_omega_stage0, s.omega, 3 * sizeof(double));
            memcpy(c->vlm_gamma_stage0, gam_cur, (size_t)c->NB * 4u);
            memcpy([c->bvlm_gamma_stage0_buf contents], gam_cur, (size_t)c->NB * 4u);
            c->vlm_has_stage0 = 1;
        }

        double f_vlm[12] = {0};
        int32_t d_vfrc[2] = { c->NB, c->NW };
        double sc_vfrc[12] = {
            s.xG[0], s.xG[1], s.xG[2],
            U + s.vG[0], s.vG[1], s.vG[2],
            s.omega[0], s.omega[1], s.omega[2],
            c->rho, 0.0, 0.0
        };
        void* b_vfrc[5] = {
            (__bridge void*)c->bvlm_wpanels, (__bridge void*)c->bvlm_gamma,
            (__bridge void*)c->bvlm_gammadot, (__bridge void*)vlm_wake_use,
            (__bridge void*)c->bvlm_uext
        };
        if ((rc = k_vlm_frc_run(dp, qp, d_vfrc, b_vfrc, sc_vfrc, f_vlm))) return 7500 + rc;
        memcpy(c->last_foil_F, f_vlm, 12 * sizeof(double));
        for (int i = 0; i < 6; i++) F0_all[i] += f_vlm[i];
    }

    // 8c. Optional viscous bare-hull roll damping moment in body frame (rotated to world frame)
    if (c->roll_damp_lin > 0.0 || c->roll_damp_quad > 0.0) {
        double R_d[9];
        quat_to_rot(s.q, R_d);
        // Body-frame roll rate p = (R^T * omega)_x = R[0]*wx + R[3]*wy + R[6]*wz
        double p_body = R_d[0]*s.omega[0] + R_d[3]*s.omega[1] + R_d[6]*s.omega[2];
        double m_visc_x = -(c->roll_damp_lin * p_body + c->roll_damp_quad * fabs(p_body) * p_body);
        F0_all[3] += R_d[0] * m_visc_x;
        F0_all[4] += R_d[3] * m_visc_x;
        F0_all[5] += R_d[6] * m_visc_x;
    }

    // 8d. Optional sectional viscous heave/pitch cross-flow eddy damping (strictly passive,
    // acting purely on vertical heave Fz and pitch moment My with zero surge contamination:
    // w_loc = vG_z - rx * omega_y, P = Fz * vG_z + My * omega_y <= 0).
    if (c->vert_damp_n > 0 && c->vert_damp_st != NULL) {
        double w_v = s.vG[2];
        double q_v = s.omega[1];
        int32_t ns = c->vert_damp_n;
        double fz_v = 0.0, my_v = 0.0;
        for (int32_t k = 0; k < ns; k++) {
            double rx = c->vert_damp_st[3*k + 0];
            double bl = c->vert_damp_st[3*k + 1];
            double bq = c->vert_damp_st[3*k + 2];
            double w_loc = w_v - rx * q_v;
            double f_loc = -(bl * w_loc + bq * fabs(w_loc) * w_loc);
            fz_v += f_loc;
            my_v += -rx * f_loc;
        }
        F0_all[2] += fz_v;
        F0_all[4] += my_v;
    }

    double a_body[6], Q_body[6];
    sc_solve_body_accel(c, &s, Udot, forced_acc, A_mat, F0_all, a_body, Q_body);
    memcpy(c->last_A, A_mat, 36 * sizeof(double));
    memcpy(c->last_F0, F0_all, 6 * sizeof(double));
    memcpy(c->last_accel, a_body, 6 * sizeof(double));
    memcpy(c->last_Q, Q_body, 6 * sizeof(double));

    for (int i = 0; i < 3; i++) {
        k_body_out->xG[i] = s.vG[i];
        k_body_out->vG[i] = a_body[i];
        k_body_out->omega[i] = a_body[i + 3];
    }
    quat_deriv(s.q, s.omega, k_body_out->q);
    return 0;
}

int hw_sc_step(void* ptr, double dt, double t0, double U, double Udot, double s_frame) {
    HwSurfCoupledCtx* c = (HwSurfCoupledCtx*)ptr;
    BodyState y0 = c->state;
    BodyState kb[4], ys;
    int rc;

    if ((rc = sc_eval_stage(c, &y0, t0, U, Udot, s_frame, 1, 0.0, c->k_eta[0], c->k_phiS[0], &kb[0]))) return rc;

    const double w_stage[3] = { 0.5, 0.5, 1.0 };
    const double t_off[3]   = { 0.5*dt, 0.5*dt, dt };
    for (int st = 1; st <= 3; st++) {
        float* e = (float*)[c->beta contents];
        float* p = (float*)[c->bphiS contents];
        double w = w_stage[st - 1] * dt;
        for (int32_t i = 0; i < c->NF; i++) {
            e[i] = c->eta0[i] + (float)(w * (double)c->k_eta[st - 1][i]);
            p[i] = c->phiS0[i] + (float)(w * (double)c->k_phiS[st - 1][i]);
        }
        for (int i = 0; i < 3; i++) {
            ys.xG[i] = y0.xG[i] + w * kb[st - 1].xG[i];
            ys.vG[i] = y0.vG[i] + w * kb[st - 1].vG[i];
            ys.omega[i] = y0.omega[i] + w * kb[st - 1].omega[i];
        }
        for (int i = 0; i < 4; i++) ys.q[i] = y0.q[i] + w * kb[st - 1].q[i];
        quat_normalize(ys.q);
        if ((rc = sc_eval_stage(c, &ys, t0 + t_off[st - 1], U, Udot, s_frame + U * t_off[st - 1], 0, t_off[st - 1],
                                c->k_eta[st], c->k_phiS[st], &kb[st]))) return rc;
    }

    float* e = (float*)[c->beta contents];
    float* p = (float*)[c->bphiS contents];
    double c6 = dt / 6.0;
    for (int32_t i = 0; i < c->NF; i++) {
        e[i] = c->eta0[i] + (float)(c6 * ((double)c->k_eta[0][i] + 2.0*(double)c->k_eta[1][i] + 2.0*(double)c->k_eta[2][i] + (double)c->k_eta[3][i]));
        p[i] = c->phiS0[i] + (float)(c6 * ((double)c->k_phiS[0][i] + 2.0*(double)c->k_phiS[1][i] + 2.0*(double)c->k_phiS[2][i] + (double)c->k_phiS[3][i]));
    }
    for (int i = 0; i < 3; i++) {
        c->state.xG[i] = y0.xG[i] + c6 * (kb[0].xG[i] + 2.0*kb[1].xG[i] + 2.0*kb[2].xG[i] + kb[3].xG[i]);
        c->state.vG[i] = y0.vG[i] + c6 * (kb[0].vG[i] + 2.0*kb[1].vG[i] + 2.0*kb[2].vG[i] + kb[3].vG[i]);
        c->state.omega[i] = y0.omega[i] + c6 * (kb[0].omega[i] + 2.0*kb[1].omega[i] + 2.0*kb[2].omega[i] + kb[3].omega[i]);
    }
    for (int i = 0; i < 4; i++) {
        c->state.q[i] = y0.q[i] + c6 * (kb[0].q[i] + 2.0*kb[1].q[i] + 2.0*kb[2].q[i] + kb[3].q[i]);
    }
    quat_normalize(c->state.q);
    if (c->has_vlm) {
        void* dp = (__bridge void*)g_dev;
        void* qp = (__bridge void*)g_queue;
        int32_t d_xf[1] = { c->NB };
        double sc_xf[10] = {
            c->state.xG[0], c->state.xG[1], c->state.xG[2],
            c->pivot[0], c->pivot[1], c->pivot[2],
            c->state.q[0], c->state.q[1], c->state.q[2], c->state.q[3]
        };
        void* b_xf[2] = { (__bridge void*)c->bvlm_panels, (__bridge void*)c->bvlm_wpanels };
        if ((rc = k_vlm_xf_run(dp, qp, d_xf, b_xf, sc_xf, NULL))) return 8100 + rc;

        int32_t d_wk[3] = { c->NB, c->NW, c->NS };
        double sc_wk[9] = {
            (double)c->vlm_head_row, (double)c->vlm_prev_row, (double)c->vlm_has_prev,
            -U, 0.0, 0.0,
            dt, c->vlm_wake_eps, (double)c->NS
        };
        void* b_wk[5] = {
            (__bridge void*)c->bvlm_wake, (__bridge void*)c->bvlm_wpanels,
            (__bridge void*)c->bvlm_gamma, (__bridge void*)c->bvlm_te_idx,
            (__bridge void*)c->bvlm_wake_tmp
        };
        if ((rc = k_vlm_wk_run(dp, qp, d_wk, b_wk, sc_wk, NULL))) return 8200 + rc;
        id<MTLBuffer> tmp = c->bvlm_wake;
        c->bvlm_wake = c->bvlm_wake_tmp;
        c->bvlm_wake_tmp = tmp;
        c->vlm_prev_row = c->vlm_head_row;
        c->vlm_head_row = (c->vlm_head_row + 1) % c->n_wake_rows;
        c->vlm_has_prev = 1;
        if (c->vlm_has_stage0) {
            c->vlm_t_prev = c->vlm_t_stage0;
            memcpy(c->vlm_vG_prev, c->vlm_vG_stage0, 3 * sizeof(double));
            memcpy(c->vlm_omega_prev, c->vlm_omega_stage0, 3 * sizeof(double));
            memcpy(c->vlm_gamma_prev, c->vlm_gamma_stage0, (size_t)c->NB * 4u);
            c->vlm_has_gamma_prev = 1;
        }
    }
    c->n_steps += 1;
    return 0;
}

void hw_sc_get_vlm_diag(void* ptr, double* foil_A36, double* foil_F12, double* dry_frac_out) {
    HwSurfCoupledCtx* c = (HwSurfCoupledCtx*)ptr;
    if (foil_A36) memcpy(foil_A36, c->last_foil_A, 36 * sizeof(double));
    if (foil_F12) memcpy(foil_F12, c->last_foil_F, 12 * sizeof(double));
    if (dry_frac_out) *dry_frac_out = c->last_dry_frac;
}

void hw_sc_get_fs(void* ptr, float* eta_out, float* phiS_out) {
    HwSurfCoupledCtx* c = (HwSurfCoupledCtx*)ptr;
    if (eta_out) memcpy(eta_out, [c->beta contents], (size_t)c->NF * 4u);
    if (phiS_out) memcpy(phiS_out, [c->bphiS contents], (size_t)c->NF * 4u);
}

void hw_sc_get_state(void* ptr, double* xG, double* q, double* vG, double* omega) {
    HwSurfCoupledCtx* c = (HwSurfCoupledCtx*)ptr;
    memcpy(xG, c->state.xG, 3 * sizeof(double));
    memcpy(q, c->state.q, 4 * sizeof(double));
    memcpy(vG, c->state.vG, 3 * sizeof(double));
    memcpy(omega, c->state.omega, 3 * sizeof(double));
}

void hw_sc_get_diag(void* ptr, double* A36, double* F0_6, double* accel6, int32_t* stats4) {
    HwSurfCoupledCtx* c = (HwSurfCoupledCtx*)ptr;
    if (A36) memcpy(A36, c->last_A, 36 * sizeof(double));
    if (F0_6) memcpy(F0_6, c->last_F0, 6 * sizeof(double));
    if (accel6) memcpy(accel6, c->last_accel, 6 * sizeof(double));
    if (stats4) {
        stats4[0] = c->last_n_wet; stats4[1] = c->last_n_ok;
        stats4[2] = c->last_nh;    stats4[3] = c->last_nh_ok;
    }
}
"""


def build_metal_surface_lib(lam_bin: str, build_dir: str) -> ctypes.CDLL:
    os.makedirs(build_dir, exist_ok=True)
    dylib_path = os.path.join(build_dir, "libhw_surface_metal.dylib")
    src_files = [
        os.path.join(ROOT, "lam_hullwave", "hullwave_common.lay"),
        os.path.join(ROOT, "lam_hullwave", "hullwave.lay"),
        os.path.join(ROOT, "lam_hullwave", "hullwave_rk4.lay"),
        os.path.join(ROOT, "lam_hullwave", "hullwave_coupled.lay"),
        os.path.join(ROOT, "lam_hullwave", "hullwave_steady.lay"),
        os.path.join(ROOT, "lam_hullwave", "hullwave_surface.lay"),
        os.path.join(ROOT, "lam_hullwave", "hullwave_vlm.lay"),
        os.path.abspath(__file__),
    ]
    drv_m = os.path.join(build_dir, "driver_surface.m")
    drv_changed = True
    if os.path.exists(drv_m):
        with open(drv_m, "r", encoding="utf-8") as f_old:
            drv_changed = f_old.read() != DRIVER_SURFACE_M
    newest_src = max(os.path.getmtime(p) for p in src_files)
    if drv_changed or not os.path.exists(dylib_path) or os.path.getmtime(dylib_path) < newest_src:
        t0 = time.perf_counter()
        m1_lay = os.path.join(ROOT, "lam_hullwave", "hullwave.lay")
        m2_lay = os.path.join(ROOT, "lam_hullwave", "hullwave_rk4.lay")
        m3_lay = os.path.join(ROOT, "lam_hullwave", "hullwave_coupled.lay")
        m4_lay = os.path.join(ROOT, "lam_hullwave", "hullwave_steady.lay")
        m6_lay = os.path.join(ROOT, "lam_hullwave", "hullwave_surface.lay")
        m7_lay = os.path.join(ROOT, "lam_hullwave", "hullwave_vlm.lay")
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
            (m3_lay, "hw1_cutcell_modal_rhs_f32", "k_mrhs"),
            (m3_lay, "hw1_cutcell_wave_rhs_f32", "k_wrhs"),
            (m3_lay, "hw_irreg_wave_target_f32", "k_itgt"),
            (m3_lay, "hw1_cutcell_irreg_wave_rhs_f32", "k_iwrhs"),
            (m3_lay, "hw1_cutcell_psi0_rhs_f32", "k_p0rhs"),
            (m3_lay, "hw1_cutcell_modal_wrench_f32", "k_mw"),
            (m6_lay, "hw_surf_clip_f32", "k_clip"),
            (m6_lay, "hw_surf_hydrostatics_f32", "k_hyd"),
            (m6_lay, "hw_surf_wls_queries_f32", "k_sq"),
            (m6_lay, "hw_cutcell_wls_queries_f32", "k_cq"),
            (m6_lay, "hw_wls_eval_f32", "k_wls"),
            (m6_lay, "hw_surf_forces_f32", "k_sfrc"),
            (m6_lay, "hw_surf_psi0_wls_queries_f32", "k_sp0q"),
            (m6_lay, "hw_surf_forces_wls_psi0_f32", "k_sfrcw"),
            (m6_lay, "hw_surf_modal_wrench_f32", "k_smw"),
            (m6_lay, "hw_surf_modal_wls_queries_f32", "k_smq"),
            (m6_lay, "hw_surf_modal_wrench_wls_f32", "k_smww"),
            (m6_lay, "hw_wls_psi0_rhs_f32", "k_wp0"),
            (m7_lay, "hw_vlm_transform_f32", "k_vlm_xf"),
            (m7_lay, "hw_vlm_solve_gamma_f32", "k_vlm_gam"),
            (m7_lay, "hw_vlm_modal_added_mass_f32", "k_vlm_am"),
            (m7_lay, "hw_vlm_forces_f32", "k_vlm_frc"),
            (m7_lay, "hw_vlm_eval_fs_f32", "k_vlm_efs"),
            (m7_lay, "hw_vlm_eval_points_grad_f32", "k_vlm_ep"),
            (m7_lay, "hw_vlm_cutcell_rhs_f32", "k_vlm_crhs"),
            (m7_lay, "hw_vlm_interp_grid_vel_cut_f32", "k_vlm_igv"),
            (m7_lay, "hw_vlm_wake_step_f32", "k_vlm_wk"),
        ]
        objs = []
        for lay_p, entry, tag in specs:
            kdir = os.path.join(build_dir, tag)
            os.makedirs(kdir, exist_ok=True)
            o_path = os.path.join(kdir, f"{tag}.o")
            if not os.path.exists(o_path) or os.path.getmtime(o_path) < os.path.getmtime(lay_p):
                subprocess.run([lam_bin, "compile", "-corpus", lay_p, "-entry", entry, "-out", kdir],
                               check=True, stdout=subprocess.DEVNULL)
                m_path = _make_kernel_unit_m(kdir, entry, tag)
                subprocess.run(
                    _clang_cmd() + ["-O3", "-ffp-contract=off", "-fobjc-arc", "-fPIC", "-c", m_path, "-o", o_path],
                    check=True,
                )
            objs.append(o_path)

        drv_m = os.path.join(build_dir, "driver_surface.m")
        with open(drv_m, "w", encoding="utf-8") as f:
            f.write(DRIVER_SURFACE_M)
        drv_o = os.path.join(build_dir, "driver_surface.o")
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
        print(f"Built unified Metal Surface+WLS library in {time.perf_counter() - t0:.2f}s -> {dylib_path}")

    lib = ctypes.CDLL(dylib_path)
    c_f32p = ctypes.POINTER(ctypes.c_float)
    c_i32p = ctypes.POINTER(ctypes.c_int32)
    c_f64p = ctypes.POINTER(ctypes.c_double)

    lib.hw_surf_init.restype = ctypes.c_int
    lib.hw_surf_unit_clip_hyd.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        c_f32p, c_f32p, c_f32p, c_f32p,
        c_f64p, c_f64p, c_f64p, ctypes.c_double, ctypes.c_double,
        c_f32p, c_f64p,
    ]
    lib.hw_surf_unit_clip_hyd.restype = ctypes.c_int

    lib.hw_surf_unit_wls.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        c_f32p, c_f32p, c_f32p, c_f32p, c_f32p, c_f32p, c_f32p, c_f32p,
        ctypes.c_double, ctypes.c_double, c_f32p, c_f64p,
    ]
    lib.hw_surf_unit_wls.restype = ctypes.c_int

    lib.hw_ss_create.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        c_f32p, c_f32p, c_f32p,
        c_i32p, c_f32p, c_f32p,
        c_i32p, c_f32p, c_f32p,
        c_f64p, c_f32p, c_f32p,
        ctypes.c_int32, c_f32p, ctypes.c_int32, c_i32p, ctypes.c_int32, c_f32p,
        c_f64p, c_f64p,
        ctypes.c_int32, c_f32p,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
    ]
    lib.hw_ss_create.restype = ctypes.c_void_p
    lib.hw_ss_destroy.argtypes = [ctypes.c_void_p]
    lib.hw_ss_set_kelvin.argtypes = [ctypes.c_void_p, c_f32p, c_f32p, c_f32p, c_f32p, c_f32p]
    lib.hw_ss_reset_warm.argtypes = [ctypes.c_void_p]
    lib.hw_ss_set_transom_bc.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_double]
    lib.hw_ss_eval_and_precond.argtypes = [
        ctypes.c_void_p, c_f32p, c_f32p, c_f64p, c_f64p, ctypes.c_double,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        c_f32p, c_f32p, c_f32p, c_f32p,
        c_f64p, c_f64p, c_f64p, c_f64p, c_i32p,
    ]
    lib.hw_ss_eval_and_precond.restype = ctypes.c_int
    lib.hw_ss_get_timing.argtypes = [ctypes.c_void_p, c_f64p]
    lib.hw_ss_get_fields.argtypes = [ctypes.c_void_p, c_f32p, c_f32p]
    lib.hw_ss_set_vlm_foil.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, c_f32p, ctypes.c_int32, c_i32p,
        ctypes.c_double, ctypes.c_double, ctypes.c_int32,
    ]
    lib.hw_ss_get_vlm_diag.argtypes = [ctypes.c_void_p, c_f64p, c_f64p]

    lib.hw_sc_create.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        c_f32p, c_f32p, c_f32p,
        c_i32p, c_f32p, c_f32p,
        c_i32p, c_f32p, c_f32p,
        c_f64p, c_f32p,
        ctypes.c_int32, c_f32p, ctypes.c_int32, c_i32p, ctypes.c_int32, c_f32p,
        c_f64p,
        ctypes.c_int32, c_f32p,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_double, c_f64p, c_f64p, c_i32p, c_f64p, c_f64p,
    ]
    lib.hw_sc_create.restype = ctypes.c_void_p
    lib.hw_sc_destroy.argtypes = [ctypes.c_void_p]
    lib.hw_sc_set_wave.argtypes = [
        ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ]
    lib.hw_sc_set_irreg_wave.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, c_f64p, ctypes.c_double, ctypes.c_double,
    ]
    lib.hw_sc_set_transom_bc.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_int32]
    lib.hw_sc_set_roll_damping.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_double]
    lib.hw_sc_set_vertical_damping.argtypes = [ctypes.c_void_p, ctypes.c_int32, c_f64p]
    lib.hw_sc_set_forced_motion.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_double, ctypes.c_double, ctypes.c_double]
    lib.hw_sc_set_vlm_foil.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, c_f32p, ctypes.c_int32, c_i32p,
        ctypes.c_int32, ctypes.c_double, ctypes.c_int32,
    ]
    lib.hw_sc_set_vlm_options.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32]
    lib.hw_sc_set_state.argtypes = [ctypes.c_void_p, c_f32p, c_f32p, c_f64p, c_f64p, c_f64p, c_f64p]
    lib.hw_sc_superpose_wave.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_double]
    lib.hw_sc_step.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double]
    lib.hw_sc_step.restype = ctypes.c_int
    lib.hw_sc_get_state.argtypes = [ctypes.c_void_p, c_f64p, c_f64p, c_f64p, c_f64p]
    lib.hw_sc_get_diag.argtypes = [ctypes.c_void_p, c_f64p, c_f64p, c_f64p, c_i32p]
    lib.hw_sc_get_vlm_diag.argtypes = [ctypes.c_void_p, c_f64p, c_f64p, c_f64p]
    lib.hw_sc_get_fs.argtypes = [ctypes.c_void_p, c_f32p, c_f32p]

    rc = lib.hw_surf_init()
    if rc != 0:
        raise RuntimeError(f"hw_surf_init failed rc={rc}")
    return lib


# ===========================================================================
# Body-Frame Pre-Refined Surface Triangle Mesh Builders
# ===========================================================================
def pack_surf_tris(v0, v1, v2, nbody, is_deck) -> np.ndarray:
    nt = len(v0)
    buf = np.zeros((nt, 13), dtype=np.float32)
    if nt > 0:
        buf[:, 0:3] = v0
        buf[:, 3:6] = v1
        buf[:, 6:9] = v2
        buf[:, 9:12] = nbody
        buf[:, 12] = np.asarray(is_deck, dtype=np.int32).view(np.float32)
    return np.ascontiguousarray(buf)


def make_sphere_tris(a: float, n_theta: int = 28, n_phi: int = 56) -> np.ndarray:
    """Watertight UV-sphere triangle mesh centered at origin with outward normals."""
    v0s, v1s, v2s, ns, decks = [], [], [], [], []
    thetas = np.linspace(0.0, math.pi, n_theta + 1)
    phis = np.linspace(0.0, 2.0 * math.pi, n_phi + 1)
    def pt(th, ph):
        return np.array([a * math.sin(th) * math.cos(ph),
                         a * math.sin(th) * math.sin(ph),
                         a * math.cos(th)])
    for i in range(n_theta):
        for j in range(n_phi):
            p00 = pt(thetas[i], phis[j])
            p10 = pt(thetas[i + 1], phis[j])
            p11 = pt(thetas[i + 1], phis[j + 1])
            p01 = pt(thetas[i], phis[j + 1])
            for tri in ((p00, p10, p11), (p00, p11, p01)):
                cr = np.cross(tri[1] - tri[0], tri[2] - tri[0])
                norm = np.linalg.norm(cr)
                if norm < 1e-14:
                    continue
                n = cr / norm
                c = (tri[0] + tri[1] + tri[2]) / 3.0
                if np.dot(n, c) < 0:
                    tri = (tri[0], tri[2], tri[1])
                    n = -n
                v0s.append(tri[0]); v1s.append(tri[1]); v2s.append(tri[2])
                ns.append(n); decks.append(0)
    return pack_surf_tris(v0s, v1s, v2s, ns, decks)


def make_wigley_tris(L: float = 2.0, B: float = 0.2, T: float = 0.125, F: float = 0.125,
                     nx: int = 48, nz: int = 16) -> np.ndarray:
    """Watertight Wigley hull mesh (port + starboard + deck) matching HullWave geometry."""
    xs = np.linspace(-0.5 * L, 0.5 * L, nx + 1)
    zs = np.linspace(-T, F, nz + 1)
    def half_b(x, z):
        zc = min(z, 0.0)
        fx = max(0.0, 1.0 - (2.0 * x / L) ** 2)
        fz = max(0.0, 1.0 - (zc / T) ** 2)
        return 0.5 * B * fx * fz
    v0s, v1s, v2s, ns, decks = [], [], [], [], []
    def add_tri(a, b, c, out_hint, is_deck=0):
        cr = np.cross(b - a, c - a)
        norm = np.linalg.norm(cr)
        if norm < 1e-14:
            return
        n = cr / norm
        if np.dot(n, out_hint) < 0:
            b, c = c, b
            n = -n
        v0s.append(a); v1s.append(b); v2s.append(c); ns.append(n); decks.append(is_deck)

    for side in (+1.0, -1.0):
        for i in range(nx):
            for k in range(nz):
                p00 = np.array([xs[i],     side * half_b(xs[i],     zs[k]),     zs[k]])
                p10 = np.array([xs[i + 1], side * half_b(xs[i + 1], zs[k]),     zs[k]])
                p11 = np.array([xs[i + 1], side * half_b(xs[i + 1], zs[k + 1]), zs[k + 1]])
                p01 = np.array([xs[i],     side * half_b(xs[i],     zs[k + 1]), zs[k + 1]])
                hint = np.array([0.0, side, -0.05 if zs[k] < 0 else 0.0])
                if i < nx // 2:
                    add_tri(p00, p10, p11, hint, 0)
                    add_tri(p00, p11, p01, hint, 0)
                else:
                    add_tri(p00, p10, p01, hint, 0)
                    add_tri(p10, p11, p01, hint, 0)
    for i in range(nx):
        p0p = np.array([xs[i],      half_b(xs[i],     F), F])
        p1p = np.array([xs[i + 1],  half_b(xs[i + 1], F), F])
        p1m = np.array([xs[i + 1], -half_b(xs[i + 1], F), F])
        p0m = np.array([xs[i],     -half_b(xs[i],     F), F])
        add_tri(p0p, p1p, p1m, np.array([0.0, 0.0, 1.0]), 1)
        add_tri(p0p, p1m, p0m, np.array([0.0, 0.0, 1.0]), 1)
    return pack_surf_tris(v0s, v1s, v2s, ns, decks)


def make_offset_hull_tris(
    xs: np.ndarray, zs: np.ndarray, hb: np.ndarray,
    x_shift: float = 0.0, stride_x: int = 1, stride_z: int = 1,
    tag_transom: bool = True, transom_x_frac: float = 0.08, transom_nx_thresh: float = -0.50,
) -> np.ndarray:
    """
    Build watertight closed body-frame triangle mesh from a half-breadth table `hb[ix, iz] >= 0`
    (with `x = xs[ix] + x_shift`, `z = zs[iz]`, plus transom & deck closures).
    Tags deck faces with `flags = 1` (bit 0) and stern-facing transom faces (both vertical and
    raked transoms within `transom_x_frac * L` of the stern with `n_x < transom_nx_thresh`)
    with `flags = 2` (bit 1).
    """
    xs_s = xs[::stride_x] + x_shift
    zs_s = zs[::stride_z]
    hb_s = hb[::stride_x, ::stride_z]
    nx, nz = len(xs_s) - 1, len(zs_s) - 1
    x_stern_cut = float(xs_s[0]) + transom_x_frac * float(xs_s[-1] - xs_s[0])
    v0s, v1s, v2s, ns, flags_list = [], [], [], [], []

    def add_tri_oriented(a, b, c, flag=0):
        cr = np.cross(b - a, c - a)
        norm = np.linalg.norm(cr)
        if norm < 1e-13:
            return
        n = cr / norm
        fl = int(flag)
        if tag_transom and (fl & 1) == 0:
            xc_x = (a[0] + b[0] + c[0]) / 3.0
            if xc_x <= x_stern_cut and n[0] < transom_nx_thresh:
                fl |= 2
        v0s.append(a); v1s.append(b); v2s.append(c); ns.append(n); flags_list.append(fl)

    # Exact topological outward winding on structured (x increasing, z increasing) surface:
    # For starboard (side=+1): dx (+x) x dz (+z) = -y (inward), so (p00, p11, p10) & (p00, p01, p11) are ALWAYS outward!
    # For port (side=-1): dx (+x) x dz (+z) = -y (outward), so (p00, p10, p11) & (p00, p11, p01) are ALWAYS outward!
    for side in (+1.0, -1.0):
        for i in range(nx):
            for k in range(nz):
                y00, y10 = hb_s[i, k], hb_s[i + 1, k]
                y11, y01 = hb_s[i + 1, k + 1], hb_s[i, k + 1]
                if max(y00, y10, y11, y01) < 1e-8:
                    continue
                p00 = np.array([xs_s[i],     side * y00, zs_s[k]])
                p10 = np.array([xs_s[i + 1], side * y10, zs_s[k]])
                p11 = np.array([xs_s[i + 1], side * y11, zs_s[k + 1]])
                p01 = np.array([xs_s[i],     side * y01, zs_s[k + 1]])
                if side > 0:
                    add_tri_oriented(p00, p11, p10, 0)
                    add_tri_oriented(p00, p01, p11, 0)
                else:
                    add_tri_oriented(p00, p10, p11, 0)
                    add_tri_oriented(p00, p11, p01, 0)

    # Stern end closure at x = xs_s[0] (outward -x -> transom flag=2) and bow end at x = xs_s[nx] (outward +x)
    for end_i, outward_plus_x in ((0, False), (nx, True)):
        for k in range(nz):
            y0, y1 = hb_s[end_i, k], hb_s[end_i, k + 1]
            if max(y0, y1) < 1e-8:
                continue
            p0p = np.array([xs_s[end_i],  y0, zs_s[k]])
            p0m = np.array([xs_s[end_i], -y0, zs_s[k]])
            p1m = np.array([xs_s[end_i], -y1, zs_s[k + 1]])
            p1p = np.array([xs_s[end_i],  y1, zs_s[k + 1]])
            if outward_plus_x:
                add_tri_oriented(p0p, p1m, p0m, 0)
                add_tri_oriented(p0p, p1p, p1m, 0)
            else:
                tr_fl = 2 if tag_transom else 0
                add_tri_oriented(p0p, p0m, p1m, tr_fl)
                add_tri_oriented(p0p, p1m, p1p, tr_fl)

    # Keel / bottom closure at z = zs_s[0] (outward -z)
    for i in range(nx):
        y0, y1 = hb_s[i, 0], hb_s[i + 1, 0]
        if max(y0, y1) < 1e-8:
            continue
        p0p = np.array([xs_s[i],      y0, zs_s[0]])
        p1p = np.array([xs_s[i + 1],  y1, zs_s[0]])
        p1m = np.array([xs_s[i + 1], -y1, zs_s[0]])
        p0m = np.array([xs_s[i],     -y0, zs_s[0]])
        add_tri_oriented(p0p, p1p, p0m, 0)
        add_tri_oriented(p1p, p1m, p0m, 0)

    # Deck closure at z = zs_s[-1] (outward +z -> deck flag=1)
    for i in range(nx):
        y0, y1 = hb_s[i, -1], hb_s[i + 1, -1]
        if max(y0, y1) < 1e-8:
            continue
        p0p = np.array([xs_s[i],      y0, zs_s[-1]])
        p1p = np.array([xs_s[i + 1],  y1, zs_s[-1]])
        p1m = np.array([xs_s[i + 1], -y1, zs_s[-1]])
        p0m = np.array([xs_s[i],     -y0, zs_s[-1]])
        add_tri_oriented(p0p, p0m, p1p, 1)
        add_tri_oriented(p1p, p0m, p1m, 1)

    return pack_surf_tris(v0s, v1s, v2s, ns, flags_list)


def make_catamaran_tris(tris_demi: np.ndarray, demihull_offset: float) -> np.ndarray:
    """Mirror and shift a single-demihull body-frame triangle mesh (`y = 0` centerplane) to
    `y = +-demihull_offset`, matching `sdfFoldBodyPointFull(..., symAxis=1, symValue=0, demihullOffset)`."""
    off = abs(float(demihull_offset))
    stbd = np.array(tris_demi, dtype=np.float32, copy=True)
    port = np.array(tris_demi, dtype=np.float32, copy=True)
    for col in (1, 4, 7):
        stbd[:, col] += off
        port[:, col] = -(port[:, col] + off)
    v1_copy = port[:, 3:6].copy()
    port[:, 3:6] = port[:, 6:9]
    port[:, 6:9] = v1_copy
    port[:, 10] = -port[:, 10]
    return np.ascontiguousarray(np.vstack([stbd, port]), dtype=np.float32)


def transom_dry_frac_doctors(U: float, transom_depth: float, fr_wet: float = 1.5, fr_dry: float = 2.5) -> float:
    """Smoothstep transom ventilation fraction gamma_dry(Fr_T) in [0, 1] (Doctors 2003 / Robards & Doctors 2003)."""
    if U <= 1e-6:
        return 0.0
    if transom_depth <= 1e-6:
        return 1.0
    fr_t = U / math.sqrt(GRAV * transom_depth)
    t = max(0.0, min(1.0, (fr_t - fr_wet) / (fr_dry - fr_wet)))
    return t * t * (3.0 - 2.0 * t)


def ittc78_form_factor_1pk(
    L: float,
    B_hull: float,
    T: float,
    V_total: float,
    n_hulls: int = 1,
    s_over_L: float | None = None,
) -> float:
    """ITTC-1978 viscous form factor (1 + k) from hull geometry:
    - Monohulls (`n_hulls == 1`): Holtrop & Mennen (1982, ISP 29) `(1 + k_1)` regression.
    - Twin-demihull catamarans (`n_hulls >= 2`): Insel & Molland (1992, Trans. RINA 134 Eq. 11)
      demihull form factor `k_1 = 2.76 * (L / V_1^(1/3))^(-0.40) - 1` scaled by the spacing-aware
      Molland, Wellicome & Couser (1994, Ship Science Report 71 Table 4) viscous tunnel interference
      factor `beta(s/L) = 1 + 0.22 / max(s/L, 0.15)` (`1 + beta * k_1 -> 1 + k_1` as `s/L -> inf`).
    """
    v1 = max(V_total / max(n_hulls, 1), 1e-12)
    if n_hulls >= 2:
        slend = L / (v1 ** (1.0 / 3.0))
        k1 = max(0.06, 2.76 * (slend ** -0.40) - 1.0)
        s_eff = 0.30 if s_over_L is None else max(float(s_over_L), 0.15)
        beta = 1.0 + 0.22 / s_eff
        return 1.0 + beta * k1
    cb = min(0.85, max(0.30, v1 / max(L * B_hull * T, 1e-12)))
    cp = min(0.85, cb / 0.96)
    lr = L * max(0.15, 1.0 - cp)
    return 0.93 + 0.487118 * (
        ((B_hull / L) ** 1.06806)
        * ((T / L) ** 0.46106)
        * ((L / lr) ** 0.121563)
        * (((L ** 3) / v1) ** 0.36486)
        * ((1.0 - cp) ** -0.604247)
    )


# ===========================================================================
# Drop-in Python Wrappers for Steady & Coupled Metal Solvers
# ===========================================================================
class MetalSurfaceSteadySolver:
    """Drop-in replacement for `MetalSteadySolver` with GPU clipped-surface + harmonic WLS forces."""
    def __init__(
        self, lib: ctypes.CDLL,
        x: np.ndarray, y: np.ndarray, sig: np.ndarray, h: float,
        nu: np.ndarray, brick: dict, tris: np.ndarray, U: float,
        xG0: tuple[float, float, float] = (0.0, 0.0, 0.0),
        pivot: tuple[float, float, float] = (0.0, 0.0, 0.0),
        upwind: float = 1.0, rtol: float = 1e-7, radius_factor: float = 2.5,
        max_it: int = 120, use_cross: int = 1, has_hull: bool = True,
        use_surface_forces: bool = True, demihull_offset: float = 0.0,
    ):
        self.lib = lib
        self.x, self.y, self.sig, self.h = x, y, sig, h
        self.Nx, self.Ny, self.Nz = len(x), len(y), len(sig)
        self.NF = self.Nx * self.Ny
        self.U = U
        self.xG0 = np.array(xG0, dtype=np.float64)
        self.last_cut_forces = np.zeros(10, dtype=np.float64)
        self.last_surf_forces = np.zeros(10, dtype=np.float64)
        self.last_hyd = np.zeros(11, dtype=np.float64)
        self.last_wls_stats = np.zeros(3, dtype=np.int32)
        self.freeze_wp_mask = False
        self._has_hull = bool(has_hull)
        self._use_surface_forces = bool(use_surface_forces)

        A, k_inv, Vy, Vyinv, nu_m, sW = build_kelvin_precond_data(x, y, sig, h, nu, U, upwind=upwind)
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
        meta[34] = float(demihull_offset)
        piv64 = np.ascontiguousarray(pivot, dtype=np.float64)
        trisf = np.ascontiguousarray(tris, dtype=np.float32)

        self.ptr = lib.hw_ss_create(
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
            len(trisf), trisf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            float(h), float(GRAV), float(RHO), float(upwind), float(rtol), float(radius_factor),
            int(max_it), int(use_cross), int(1 if has_hull else 0), int(1 if use_surface_forces else 0),
        )
        if not self.ptr:
            raise RuntimeError("hw_ss_create returned NULL")
        Af = np.ascontiguousarray(A, dtype=np.float32)
        Kf = np.ascontiguousarray(k_inv, dtype=np.float32)
        Vf = np.ascontiguousarray(Vy, dtype=np.float32)
        Vif = np.ascontiguousarray(Vyinv, dtype=np.float32)
        nmf = np.ascontiguousarray(nu_m, dtype=np.float32)
        self.lib.hw_ss_set_kelvin(
            self.ptr,
            Af.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            Kf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            Vf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            Vif.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            nmf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )

    def reset_warm(self):
        self.lib.hw_ss_reset_warm(self.ptr)

    def set_transom_bc(self, dry_frac: float, sep_frac: float = 1.0):
        self.lib.hw_ss_set_transom_bc(self.ptr, float(dry_frac), float(sep_frac))

    def set_vlm_foil(
        self, panels_f32: np.ndarray | None, te_idx: np.ndarray | None,
        wake_len: float = 3.0, wake_eps: float = 1e-3, vlm_iters: int = 12,
    ):
        if panels_f32 is None or te_idx is None or len(panels_f32) == 0 or len(te_idx) == 0:
            self.lib.hw_ss_set_vlm_foil(
                self.ptr, 0, None, 0, None, float(wake_len), float(wake_eps), int(vlm_iters),
            )
            return
        if self._has_hull and not self._use_surface_forces:
            import warnings
            warnings.warn(
                "VLM potential-split hull forces include u_v only in surface+WLS mode "
                "(use_surface_forces=True); cut-cell k_frc_run evaluates phi_r only.",
                RuntimeWarning,
                stacklevel=2,
            )
        pf = np.ascontiguousarray(panels_f32, dtype=np.float32)
        ti = np.ascontiguousarray(te_idx, dtype=np.int32)
        self.lib.hw_ss_set_vlm_foil(
            self.ptr,
            len(pf), pf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            len(ti), ti.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            float(wake_len), float(wake_eps), int(vlm_iters),
        )

    def get_vlm_diag(self) -> tuple[np.ndarray, float]:
        ff = np.zeros(12, dtype=np.float64)
        up = np.zeros(1, dtype=np.float64)
        self.lib.hw_ss_get_vlm_diag(
            self.ptr,
            ff.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            up.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return ff, float(up[0])

    def eval_and_precond(self, eta: np.ndarray, phiS: np.ndarray, z_off: float = 0.0, pitch_rad: float = 0.0,
                         do_forces: bool = True, do_precond: bool = True, freeze_wp_mask: bool | None = None):
        ef = np.ascontiguousarray(eta.ravel(), dtype=np.float32)
        pf = np.ascontiguousarray(phiS.ravel(), dtype=np.float32)
        xG = np.array([self.xG0[0], self.xG0[1], self.xG0[2] + z_off], dtype=np.float64)
        q = np.array([math.cos(0.5 * pitch_rad), 0.0, math.sin(0.5 * pitch_rad), 0.0], dtype=np.float64)
        r_eta = np.zeros(self.NF, dtype=np.float32)
        r_phi = np.zeros(self.NF, dtype=np.float32)
        d_eta = np.zeros(self.NF, dtype=np.float32)
        d_phi = np.zeros(self.NF, dtype=np.float32)
        frc = np.zeros(10, dtype=np.float64)
        frz = self.freeze_wp_mask if freeze_wp_mask is None else freeze_wp_mask
        rc = self.lib.hw_ss_eval_and_precond(
            self.ptr,
            ef.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            pf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            xG.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            q.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            float(self.U),
            int(1 if do_forces else 0),
            int(1 if do_precond else 0),
            int(1 if frz else 0),
            r_eta.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            r_phi.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            d_eta.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            d_phi.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            frc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            self.last_cut_forces.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            self.last_surf_forces.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            self.last_hyd.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            self.last_wls_stats.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        if rc != 0:
            raise RuntimeError(f"hw_ss_eval_and_precond failed rc={rc}")
        return (
            r_eta.astype(np.float64), r_phi.astype(np.float64),
            d_eta.astype(np.float64), d_phi.astype(np.float64),
            frc,
        )

    def get_timing(self):
        tm = np.empty(6, dtype=np.float64)
        self.lib.hw_ss_get_timing(self.ptr, tm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
        return tm

    def get_fields(self) -> tuple[np.ndarray, np.ndarray]:
        """Return converged `(eta[Nx, Ny], phi[Nx, Ny, Nz])` with top-plane `phi[:, :, -1] = phiS`."""
        eta = np.empty(self.NF, dtype=np.float32)
        phi = np.empty(self.Nx * self.Ny * self.Nz, dtype=np.float32)
        self.lib.hw_ss_get_fields(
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
            self.lib.hw_ss_destroy(self.ptr)
            self.ptr = None


def solve_steady_active_set_anderson(
    solver: MetalSurfaceSteadySolver,
    free_heave_pitch: bool = False,
    mass: float = 0.0,
    A_wp: float = 0.0,
    I_L: float = 0.0,
    vcg_tow_arm: float = 0.0,
    ext_my_nm: float = 0.0,
    rf_fn=None,
    transom_mode: str = "auto",
    max_outer: int = 3,
    maxiter_inner: int = 25,
    depth: int = 8,
    mixing: float = 0.75,
    tol: float = 2e-5,
    rtol: float = 3e-3,
    verbose: bool = False,
):
    """
    Outer-Inner Active-Set Preconditioned Anderson for flared / overhanging / transom-stern CAD hulls.

    On steep bow flare or stern overhangs (DTMB 5415, KCS), re-classifying `TOP_S` vs `TOP_E/W`
    on every Anderson iteration creates a discontinuous 2-cycle around `rms ~ 1e-3 m`. Freezing
    the waterplane classification (`freeze_wp_mask=True`, reusing `wp.layer` and `wp.nh` via
    `hw_wp_fill_from_mask_f32`) inside each inner Anderson solve makes the operator smooth and
    drives the nonlinear Zakharov + Laplace residual to `1e-5`, while outer passes update the
    waterplane mask to match the converged nonlinear wave elevation `eta*` (and dynamically update
    `transomDryFrac(Fr_T)` from `HwHydrostatics.transomDepth` when `transom_mode == "auto"`).
    """
    NF = solver.NF
    U = solver.U
    nb = 2 if free_heave_pitch else 0
    L_th = math.sqrt(I_L / A_wp) if free_heave_pitch else 1.0
    rho_g = RHO * GRAV
    dz_cap = 0.012
    dth_cap = math.radians(0.8) * L_th

    # Initial calm-water probe to compute transom ventilation fraction & hydrostatic stiffness
    z_0 = np.zeros(NF, dtype=np.float64)
    solver.freeze_wp_mask = False
    solver.eval_and_precond(z_0, z_0, do_forces=True, do_precond=False, freeze_wp_mask=False)
    t_tr0 = float(solver.last_hyd[10])
    if transom_mode == "dry":
        dry_frac, sep_frac = 1.0, 1.0
    elif transom_mode == "wet":
        dry_frac, sep_frac = 0.0, 0.0
    else:
        dry_frac, sep_frac = transom_dry_frac_doctors(U, t_tr0), 1.0
    solver.set_transom_bc(dry_frac, sep_frac)

    sW_flat = solver.sW.ravel()
    weights = np.concatenate([sW_flat, sW_flat, np.full(nb, math.sqrt(A_wp) if free_heave_pitch else 1.0)])
    u = np.zeros(2 * NF + nb, dtype=np.float64)
    C_inv = np.eye(2, dtype=np.float64) if free_heave_pitch else None

    def update_c_inv(eta_ref: np.ndarray, phiS_ref: np.ndarray, z_ref: float = 0.0, th_ref: float = 0.0, freeze_m: bool = True):
        dz, dth = 0.0015, 0.0015
        _, _, _, _, f_zp = solver.eval_and_precond(eta_ref, phiS_ref, z_off=z_ref + dz, pitch_rad=th_ref, do_forces=True, do_precond=False, freeze_wp_mask=freeze_m)
        _, _, _, _, f_zm = solver.eval_and_precond(eta_ref, phiS_ref, z_off=z_ref - dz, pitch_rad=th_ref, do_forces=True, do_precond=False, freeze_wp_mask=freeze_m)
        _, _, _, _, f_tp = solver.eval_and_precond(eta_ref, phiS_ref, z_off=z_ref, pitch_rad=th_ref + dth, do_forces=True, do_precond=False, freeze_wp_mask=freeze_m)
        _, _, _, _, f_tm = solver.eval_and_precond(eta_ref, phiS_ref, z_off=z_ref, pitch_rad=th_ref - dth, do_forces=True, do_precond=False, freeze_wp_mask=freeze_m)
        C = np.array([
            [-(f_zp[2] - f_zm[2]) / (2 * dz), -(f_tp[2] - f_tm[2]) / (2 * dth)],
            [-(f_zp[4] - f_zm[4]) / (2 * dz), -(f_tp[4] - f_tm[4]) / (2 * dth)],
        ], dtype=np.float64)
        Dr = np.array([1.0 / (rho_g * math.sqrt(A_wp)), 1.0 / (rho_g * math.sqrt(I_L))], dtype=np.float64)
        Du = np.array([1.0, L_th], dtype=np.float64)
        J_att = -(Dr[:, None] * C / Du[None, :])
        for i_d in range(2):
            if abs(J_att[i_d, i_d]) < 0.5:
                J_att[i_d, i_d] = math.copysign(0.5, J_att[i_d, i_d]) if J_att[i_d, i_d] != 0.0 else -0.5
        return np.linalg.inv(J_att)

    def eval_u(u_vec, freeze_mask: bool, lock_att: bool = False):
        eta = u_vec[:NF]
        phiS = u_vec[NF:2 * NF] * U
        z_off = float(u_vec[2 * NF]) if (free_heave_pitch and not lock_att) else 0.0
        pitch = float(u_vec[2 * NF + 1] / L_th) if (free_heave_pitch and not lock_att) else 0.0
        re, rp, de, dp, frc = solver.eval_and_precond(
            eta, phiS, z_off=z_off, pitch_rad=pitch,
            do_forces=True, do_precond=True, freeze_wp_mask=freeze_mask,
        )
        if free_heave_pitch:
            if lock_att:
                rb = np.zeros(2, dtype=np.float64)
                db = np.zeros(2, dtype=np.float64)
            else:
                rf_cur = rf_fn(float(solver.last_hyd[7])) if rf_fn is not None else 0.0
                my_tow = -vcg_tow_arm * max(0.0, -float(frc[0]) + rf_cur)
                rb = np.array([
                    (frc[2] - mass * GRAV) / (rho_g * math.sqrt(A_wp)),
                    (frc[4] + my_tow + ext_my_nm) / (rho_g * math.sqrt(I_L)),
                ], dtype=np.float64)
                db = C_inv @ rb
            r = np.concatenate([re, rp, rb])
            f = -np.concatenate([de, dp, db])
        else:
            r = np.concatenate([re, rp])
            f = -np.concatenate([de, dp])
        return r, f, frc

    t0 = time.perf_counter()
    # Settle wave field for 6 fixed-attitude steps before unlocking heave & pitch so high-Fn
    # dry-transom unbalanced calm-water moment never overshoots into a locked false waterplane mask,
    # then linearize C_inv around the speed-U flow state so dynamic lift/moment stiffness is captured.
    dz_top = solver.h * float(solver.sig[-1] - solver.sig[-2])
    eta_warm_cap = min(0.25 * solver.h, 2.5 * dz_top)
    eta_max_cap = 0.40 * solver.h
    deta_cap = max(0.85 * dz_top, 0.08 * solver.h)
    dphi_cap = 0.45 * solver.h
    phi_max_cap = 1.60 * solver.h
    dz_cap = max(0.015, 0.6 * dz_top)
    dth_cap = math.radians(1.0) * L_th
    if free_heave_pitch:
        _, f_w, _ = eval_u(u, freeze_mask=False, lock_att=True)
        for _ in range(6):
            max_de_w = float(np.max(np.abs(0.35 * f_w[:NF])))
            max_dp_w = float(np.max(np.abs(0.35 * f_w[NF:2 * NF])))
            sc_w = min(1.0, (0.45 * dz_top) / max(max_de_w, 1e-30), (0.20 * solver.h) / max(max_dp_w, 1e-30))
            u[:NF] = np.clip(u[:NF] + (0.35 * sc_w) * f_w[:NF], -eta_warm_cap, eta_warm_cap)
            u[NF:2 * NF] = np.clip(u[NF:2 * NF] + (0.35 * sc_w) * f_w[NF:2 * NF], -phi_max_cap, phi_max_cap)
            _, f_w, _ = eval_u(u, freeze_mask=True, lock_att=True)
        C_inv = update_c_inv(u[:NF], u[NF:2 * NF] * U, 0.0, 0.0, freeze_m=True)

    rms0 = None
    live_rms = None
    total_iters = 0
    last_flips = 0
    last_outer = 0
    best_conv = None   # (outer_idx, rms, u) — always prefers latest converged active-set mask
    best_any = (float("inf"), u.copy(), 0)

    for outer in range(max_outer):
        last_outer = outer
        # Live mask classification at current u
        r, f, frc = eval_u(u, freeze_mask=False)
        last_flips = int(solver.last_wls_stats[2])
        if transom_mode == "auto":
            new_dry = transom_dry_frac_doctors(U, float(solver.last_hyd[10]))
            if abs(new_dry - dry_frac) > 1e-4:
                dry_frac = new_dry
                solver.set_transom_bc(dry_frac, sep_frac)
                r, f, frc = eval_u(u, freeze_mask=True)
        rms_outer = float(np.linalg.norm(r)) / math.sqrt(solver.area)
        live_rms = rms_outer
        if rms0 is None:
            rms0 = rms_outer
        if rms_outer < best_any[0]:
            best_any = (rms_outer, u.copy(), outer)
        if verbose:
            print(f"  [outer {outer}] live_rms={rms_outer:.3e} m  wp_flips={last_flips}  dry_frac={dry_frac:.2f}  R={-frc[0]:.3f} N")
        if outer > 0 and last_flips == 0 and (rms_outer <= tol or rms_outer <= rtol * rms0):
            best_conv = (outer, rms_outer, u.copy())
            break

        # Inner Anderson with frozen waterplane active set (smooth operator!)
        best = (rms_outer, u.copy())
        X_hist, F_hist = [], []
        xprev = u.copy()
        fprev = f.copy()
        beta = float(mixing)
        fresh = True
        inner_max = maxiter_inner

        for k in range(1, inner_max + 1):
            total_iters += 1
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
                with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                    G = Fm.T @ Fm
                    reg = 1e-10 * max(float(np.trace(G)) / m, 1e-30)
                    G[np.arange(m), np.arange(m)] += reg
                    try:
                        gamma = np.linalg.solve(G, Fm.T @ fw)
                        if not np.all(np.isfinite(gamma)):
                            raise np.linalg.LinAlgError("non-finite gamma")
                        Xm = np.column_stack(X_hist)
                        Fm_raw = np.column_stack(F_hist)
                        unew = u + beta * f - (Xm + beta * Fm_raw) @ gamma
                        if not np.all(np.isfinite(unew)):
                            raise np.linalg.LinAlgError("non-finite unew")
                    except np.linalg.LinAlgError:
                        unew = u + beta * f
                        X_hist.clear(); F_hist.clear()
                        fresh = True

            du = unew - u
            max_de = float(np.max(np.abs(du[:NF])))
            max_dp = float(np.max(np.abs(du[NF:2 * NF])))
            sc_step = min(1.0, deta_cap / max(max_de, 1e-30), dphi_cap / max(max_dp, 1e-30))
            if free_heave_pitch:
                sc_step = min(
                    sc_step,
                    dz_cap / max(abs(float(du[2 * NF])), 1e-30),
                    dth_cap / max(abs(float(du[2 * NF + 1])), 1e-30),
                )
            if sc_step < 1.0:
                unew = u + sc_step * du
            clipped = False
            if np.any(np.abs(unew[:NF]) > eta_max_cap) or np.any(np.abs(unew[NF:2 * NF]) > phi_max_cap):
                unew[:NF] = np.clip(unew[:NF], -eta_max_cap, eta_max_cap)
                unew[NF:2 * NF] = np.clip(unew[NF:2 * NF], -phi_max_cap, phi_max_cap)
                clipped = True
            if free_heave_pitch:
                z_box = max(0.06, 4.0 * dz_top)
                th_box = math.radians(4.5) * L_th
                if abs(unew[2 * NF]) > z_box or abs(unew[2 * NF + 1]) > th_box:
                    unew[2 * NF] = float(np.clip(unew[2 * NF], -z_box, z_box))
                    unew[2 * NF + 1] = float(np.clip(unew[2 * NF + 1], -th_box, th_box))
                    clipped = True
            if clipped:
                X_hist.clear(); F_hist.clear()
                fresh = True

            xprev = u.copy()
            fprev = f.copy()
            u = unew
            try:
                r, f, frc = eval_u(u, freeze_mask=True)
            except RuntimeError:
                u = best[1].copy()
                beta = max(0.15, beta * 0.5)
                X_hist.clear(); F_hist.clear()
                r, f, frc = eval_u(u, freeze_mask=True)
                fresh = True
                continue
            rms = float(np.linalg.norm(r)) / math.sqrt(solver.area)
            if rms < best[0]:
                best = (rms, u.copy())
            if verbose and (k <= 3 or k % 5 == 0 or rms <= tol or rms <= rtol * rms0):
                print(f"    in {k:2d}: rms={rms:.3e} m  R={-frc[0]:7.3f} N")
            if rms > 8.0 * best[0]:
                u = best[1].copy()
                beta *= 0.5
                X_hist.clear(); F_hist.clear()
                r, f, frc = eval_u(u, freeze_mask=True)
                fresh = True
                continue
            if rms <= tol or rms <= rtol * rms0:
                break
        if best[0] <= tol or best[0] <= rtol * rms0:
            # Always prefer the latest converged active-set mask over earlier stale masks.
            best_conv = (outer, best[0], best[1].copy())
        if best[0] < best_any[0]:
            best_any = (best[0], best[1].copy(), outer)
        u = best[1].copy()

    if best_conv is not None:
        u_b_outer, rms_b, u_b = best_conv
    else:
        rms_b, u_b, u_b_outer = best_any

    # Final evaluation on u_b so solver.last_* arrays and dry_frac are 100% mutually consistent.
    z_out = float(u_b[2 * NF]) if free_heave_pitch else 0.0
    th_out = float(u_b[2 * NF + 1] / L_th) if free_heave_pitch else 0.0
    use_frozen_final = (u_b_outer == last_outer)
    _, _, _, _, frc_b = solver.eval_and_precond(
        u_b[:NF], u_b[NF:2 * NF] * U, z_off=z_out, pitch_rad=th_out,
        do_forces=True, do_precond=False, freeze_wp_mask=use_frozen_final,
    )
    if transom_mode == "auto":
        new_dry = transom_dry_frac_doctors(U, float(solver.last_hyd[10]))
        if abs(new_dry - dry_frac) > 1e-4:
            dry_frac = new_dry
            solver.set_transom_bc(dry_frac, sep_frac)
            _, _, _, _, frc_b = solver.eval_and_precond(
                u_b[:NF], u_b[NF:2 * NF] * U, z_off=z_out, pitch_rad=th_out,
                do_forces=True, do_precond=False, freeze_wp_mask=True,
            )
    return dict(
        converged=(rms_b <= tol or rms_b <= rtol * rms0), iters=total_iters, wall_s=time.perf_counter() - t0,
        rms0=rms0, rms=rms_b, live_rms=live_rms, R=-float(frc_b[0]), forces=frc_b.copy(),
        eta=u_b[:NF].reshape(solver.Nx, solver.Ny),
        z=z_out, pitch=th_out, dry_frac=dry_frac, sep_frac=sep_frac, wp_flips=last_flips,
    )


class MetalSurfaceCoupledSolver:
    """Algorithm 10.1 6-DOF Coupled RK4 solver supporting both cut-cell and surface+WLS modes.

    When `demihull_offset > 0` for a symmetric catamaran, `hw_wls_eval_*` evaluates the
    per-demihull centerplane guard (`crossOwn` and `crossOpp`) in the exact 6-DOF body frame
    `y_body(p) = (R * e_y) . (p - xG) + pivot.y = +-demihull_offset`, remaining exact under
    arbitrary heave, pitch, sway, roll, and yaw motion.
    """
    def __init__(
        self, lib: ctypes.CDLL,
        x: np.ndarray, y: np.ndarray, sig: np.ndarray, h: float,
        nu: np.ndarray, brick: dict, tris: np.ndarray,
        mass: float, Ib: np.ndarray, dof_mode: list[int],
        xG0: tuple[float, float, float],
        pivot: tuple[float, float, float] = (0.0, 0.0, 0.0),
        q0: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
        upwind: float = 1.0, rtol: float = 1e-7, radius_factor: float = 2.5,
        max_it: int = 40, use_cross: int = 1, use_surface_wls: bool = True,
        has_hull: bool = True, demihull_offset: float = 0.0,
    ):
        self.lib = lib
        self.Nx, self.Ny, self.Nz = len(x), len(y), len(sig)
        self.NF = self.Nx * self.Ny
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
        pool = np.ascontiguousarray(brick["pool_f32"], dtype=np.float32)
        slots = np.ascontiguousarray(brick["slots"], dtype=np.int32)
        coarse = np.ascontiguousarray(brick["coarse_f32"], dtype=np.float32)
        meta = np.ascontiguousarray(pack_brick_meta(brick, xG0), dtype=np.float64)
        meta[34] = float(demihull_offset)
        trisf = np.ascontiguousarray(tris, dtype=np.float32) if len(tris) > 0 else np.zeros((0, 13), dtype=np.float32)
        Ib64 = np.ascontiguousarray(Ib, dtype=np.float64).ravel()
        piv64 = np.ascontiguousarray(pivot, dtype=np.float64)
        dof32 = np.ascontiguousarray(dof_mode, dtype=np.int32)
        self.dof_mode = [int(m) for m in dof32]
        xG64 = np.ascontiguousarray(xG0, dtype=np.float64)
        q64 = np.ascontiguousarray(q0, dtype=np.float64)

        self.ptr = lib.hw_sc_create(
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
            len(pool), pool.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            len(slots), slots.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            len(coarse), coarse.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            meta.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            len(trisf), trisf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            float(h), float(GRAV), float(RHO), float(upwind), float(rtol), float(radius_factor),
            int(max_it), int(use_cross), int(1 if has_hull else 0), int(1 if use_surface_wls else 0),
            float(mass),
            Ib64.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            piv64.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            dof32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            xG64.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            q64.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        if not self.ptr:
            raise RuntimeError("hw_sc_create returned NULL")

    def set_wave(self, amp: float, k: float, omega: float, beta: float, phase: float = 0.0, t_wave: float = 0.0, fade_dur: float = 0.0):
        self.lib.hw_sc_set_wave(self.ptr, amp, k, omega, beta, phase, t_wave, fade_dur)

    def set_irreg_wave(self, comps6: np.ndarray, t_wave: float = 0.0, fade_dur: float = 0.0):
        """Set multi-component directional Airy irregular sea.
        `comps6` has shape `(NW, 6)` with columns `[amp, k, omega, cos(beta), sin(beta), phase]`
        in HullWave's `+x = bow` frame (`beta = pi` = head seas, `cos(beta) = -1`)."""
        arr = np.ascontiguousarray(comps6, dtype=np.float64)
        assert arr.ndim == 2 and arr.shape[1] == 6, f"Expected (NW, 6) wave array, got {arr.shape}"
        self.lib.hw_sc_set_irreg_wave(
            self.ptr, len(arr), arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            float(t_wave), float(fade_dur),
        )

    def set_jonswap_sea(self, sea: dict, t_wave: float = 0.0, fade_dur: float = 0.0) -> np.ndarray:
        """Convert an `irregular_sea.synthesize_jonswap` / `synthesize_from_buoy_spectrum` dict
        to HullWave's `+x = bow` `HwWaveComp` table and upload it to Metal GPU.
        Negates `eps` so `cos(kx*(x+Ut) + ky*y - omega*t + phase)` matches `irregular_sea.py`'s
        `cos(kx*x + ky*y - omega_e*t - eps)` midship elevation deterministically."""
        comps = sea["comps"]
        betas = sea["component_beta_deg"]
        rows = []
        for (amp, kx_sk, ky_sk, om0, eps), beta_deg in zip(comps, betas):
            k = math.hypot(float(kx_sk), float(ky_sk))
            beta_rad = math.radians(float(beta_deg))
            rows.append([float(amp), k, float(om0), math.cos(beta_rad), math.sin(beta_rad), -float(eps)])
        arr = np.ascontiguousarray(rows, dtype=np.float64)
        self.set_irreg_wave(arr, t_wave=t_wave, fade_dur=fade_dur)
        return arr

    def set_transom_bc(self, dry_frac: float = 0.0, sep_frac: float = 1.0, auto: bool = False):
        self.lib.hw_sc_set_transom_bc(self.ptr, float(dry_frac), float(sep_frac), int(1 if auto else 0))

    def set_roll_damping(self, b_lin: float = 0.0, b_quad: float = 0.0, ledger=None):
        """Apply external bare-hull viscous roll damping `M_x = -(b_lin * p + b_quad * |p| * p)`
        in the body frame. Wave-making damping (`B_W`) must be excluded because HullWave's 3D
        potential flow already solves wave radiation; pass a `RollForceLedger` to enforce this."""
        if ledger is not None:
            ledger.validate()
        if b_lin < 0.0 or b_quad < 0.0:
            raise ValueError(f"Roll damping coefficients must be non-negative (got b_lin={b_lin}, b_quad={b_quad})")
        self.lib.hw_sc_set_roll_damping(self.ptr, float(b_lin), float(b_quad))

    def set_vertical_damping(self, stations: np.ndarray | None = None, ledger=None):
        """Apply sectional viscous heave/pitch cross-flow eddy damping (`Fz`, `My`, zero surge
        contamination). `stations` is shape `(K, 3)` with columns `[r_x, b_lin_s, b_quad_s]`
        relative to CG. Wave-radiation damping (`B_W`) must be excluded; pass a
        `VerticalForceLedger` to enforce this."""
        if ledger is not None:
            ledger.validate()
        if stations is None or len(stations) == 0:
            self.lib.hw_sc_set_vertical_damping(self.ptr, 0, None)
            return
        arr = np.ascontiguousarray(stations, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 3:
            raise ValueError(f"Vertical damping stations must have shape (K, 3), got {arr.shape}")
        if np.any(arr[:, 1] < 0.0) or np.any(arr[:, 2] < 0.0):
            raise ValueError("Vertical damping coefficients b_lin_s and b_quad_s must be non-negative")
        self.lib.hw_sc_set_vertical_damping(self.ptr, len(arr), arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

    def set_forced_motion(self, dof: int, amp: float, omega: float, ramp_t: float = 0.0):
        """Prescribe harmonic translational oscillation `x_dof(t) = x0 + r(t) * amp * sin(omega * t)`
        with exact C^2 quintic smoothstep ramp over `[0, ramp_t]` (`dof in {0,1,2}`; pass `-1` to disable).
        Requires `dof_mode[dof] == 1` (locked) so the forced DOF does not also solve free dynamics."""
        dof_i = int(dof)
        if dof_i not in (-1, 0, 1, 2):
            raise ValueError(f"Forced motion only supports translational dof in {{-1, 0, 1, 2}} (got {dof_i})")
        if dof_i >= 0 and self.dof_mode[dof_i] != 1:
            raise ValueError(f"Forced motion requires dof_mode[{dof_i}] == 1 (locked), got {self.dof_mode[dof_i]}")
        self.lib.hw_sc_set_forced_motion(self.ptr, dof_i, float(amp), float(omega), float(ramp_t))

    def set_vlm_foil(self, panels_f32: np.ndarray, te_idx: np.ndarray, n_wake_rows: int = 40, wake_eps: float = 1e-3, vlm_iters: int = 2):
        pf = np.ascontiguousarray(panels_f32, dtype=np.float32)
        ti = np.ascontiguousarray(te_idx, dtype=np.int32)
        self.lib.hw_sc_set_vlm_foil(
            self.ptr,
            len(pf), pf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            len(ti), ti.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            int(n_wake_rows), float(wake_eps), int(vlm_iters),
        )

    def set_vlm_options(self, am_image_mode: int = 1, enable_gammadot: int = 1):
        self.lib.hw_sc_set_vlm_options(self.ptr, int(am_image_mode), int(enable_gammadot))

    def get_vlm_diag(self):
        fa = np.zeros(36, dtype=np.float64)
        ff = np.zeros(12, dtype=np.float64)
        df = np.zeros(1, dtype=np.float64)
        self.lib.hw_sc_get_vlm_diag(
            self.ptr,
            fa.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ff.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            df.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return fa.reshape(6, 6), ff, float(df[0])

    def get_fs(self):
        eta = np.zeros(self.NF, dtype=np.float32)
        phiS = np.zeros(self.NF, dtype=np.float32)
        self.lib.hw_sc_get_fs(
            self.ptr,
            eta.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            phiS.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return eta.reshape(self.Nx, self.Ny).astype(np.float64), phiS.reshape(self.Nx, self.Ny).astype(np.float64)

    def superpose_wave(self, t: float = 0.0, s_frame: float = 0.0):
        self.lib.hw_sc_superpose_wave(self.ptr, t, s_frame)

    def step(self, dt: float, t0: float, U: float = 0.0, Udot: float = 0.0, s_frame: float = 0.0):
        rc = self.lib.hw_sc_step(self.ptr, dt, t0, U, Udot, s_frame)
        if rc != 0:
            raise RuntimeError(f"hw_sc_step failed rc={rc}")

    def get_state(self):
        xG = np.zeros(3); q = np.zeros(4); vG = np.zeros(3); om = np.zeros(3)
        self.lib.hw_sc_get_state(
            self.ptr,
            xG.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            q.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            vG.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            om.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return xG, q, vG, om

    def get_diag(self):
        A = np.zeros(36); F0 = np.zeros(6); acc = np.zeros(6); st = np.zeros(4, dtype=np.int32)
        self.lib.hw_sc_get_diag(
            self.ptr,
            A.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            F0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            acc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            st.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        return A.reshape(6, 6), F0, acc, st

    def get_total_fluid_force(self) -> np.ndarray:
        """Return total hydrodynamic fluid wrench `F_fluid = F0 - A @ accel` (6,)."""
        A, F0, acc, _ = self.get_diag()
        return F0 - A @ acc

    def close(self):
        if self.ptr:
            self.lib.hw_sc_destroy(self.ptr)
            self.ptr = None


# ===========================================================================
# Validation Tests 6.1 - 6.6
# ===========================================================================
def test_6_1_clipping_hydrostatics(lib: ctypes.CDLL):
    print("\n=== Test 6.1: GPU Waterline Clipping & Exact 3-pt Gauss Hydrostatics ===")
    x_g = np.linspace(-2.0, 2.0, 41, dtype=np.float32)
    y_g = np.linspace(-1.0, 1.0, 21, dtype=np.float32)
    eta_zero = np.zeros((41, 21), dtype=np.float32)
    q_id = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    piv0 = np.zeros(3, dtype=np.float64)
    hyd = np.zeros(11, dtype=np.float64)

    a = 0.25
    sph_tris = make_sphere_tris(a, n_theta=32, n_phi=64)
    xG_sub = np.array([0.0, 0.0, -0.50], dtype=np.float64)
    rc = lib.hw_surf_unit_clip_hyd(
        len(sph_tris), 41, 21,
        sph_tris.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        eta_zero.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        x_g.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        y_g.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        xG_sub.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        piv0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        q_id.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        RHO, GRAV, None, hyd.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    assert rc == 0
    v_ex = 4.0 / 3.0 * math.pi * a ** 3
    s_ex = 4.0 * math.pi * a ** 2
    fz_ex = RHO * GRAV * v_ex
    err_sub = abs(hyd[6] - v_ex) / v_ex
    v_sub_got = float(hyd[6])
    print(f"  Submerged sphere: V={hyd[6]:.6f} (ex {v_ex:.6f}, err={err_sub*100:.3f}%), Fz={hyd[2]:.3f} N, |Fx,M|={max(abs(hyd[0]),abs(hyd[4])):.2e}")
    assert err_sub < 0.005 and abs(hyd[2] - fz_ex) / fz_ex < 0.005 and max(abs(hyd[0]), abs(hyd[4])) < 1e-4

    # Half-submerged sphere at z = 0
    xG_half = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    rc = lib.hw_surf_unit_clip_hyd(
        len(sph_tris), 41, 21,
        sph_tris.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        eta_zero.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        x_g.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        y_g.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        xG_half.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        piv0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        q_id.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        RHO, GRAV, None, hyd.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    assert rc == 0
    v_half_got = float(hyd[6])
    err_half = abs(hyd[6] - 0.5 * v_ex) / (0.5 * v_ex)
    print(f"  Half sphere:      V={hyd[6]:.6f} (ex {0.5*v_ex:.6f}, err={err_half*100:.3f}%), S={hyd[7]:.6f} (ex {0.5*s_ex:.6f})")
    assert err_half < 0.005

    # Floating Wigley (L=2, B=0.2, T=0.125): calm + wavy + green water
    wig_tris = make_wigley_tris(L=2.0, B=0.2, T=0.125, F=0.125, nx=64, nz=24)
    rc = lib.hw_surf_unit_clip_hyd(
        len(wig_tris), 41, 21,
        wig_tris.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        eta_zero.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        x_g.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        y_g.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        xG_half.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        piv0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        q_id.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        RHO, GRAV, None, hyd.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    assert rc == 0
    v_wig_ex = (4.0 / 9.0) * 2.0 * 0.2 * 0.125
    v_wig_got = float(hyd[6])
    err_wig = abs(hyd[6] - v_wig_ex) / v_wig_ex
    print(f"  Calm Wigley:      V={hyd[6]:.6f} (ex {v_wig_ex:.6f}, err={err_wig*100:.3f}%), Fz={hyd[2]:.3f} N, Fx={hyd[0]:.2e}, My={hyd[4]:.2e}, GW={hyd[8]:.0f}")
    assert err_wig < 0.003 and abs(hyd[0]) < 1e-4 and abs(hyd[4]) < 1e-4 and hyd[8] == 0.0
    s_wig_calm = float(hyd[7])

    # Raised waterplane eta(x, y) = +0.025 (vertical wall above z=0 -> wetted area increases by 0.025 * perimeter)
    eta_up = np.full((41, 21), 0.025, dtype=np.float32)
    rc = lib.hw_surf_unit_clip_hyd(
        len(wig_tris), 41, 21,
        wig_tris.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        eta_up.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        x_g.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        y_g.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        xG_half.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        piv0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        q_id.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        RHO, GRAV, None, hyd.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    assert rc == 0
    xs_wl = np.linspace(-1.0, 1.0, 4001)
    dydx = -0.2 * xs_wl
    perim_ex = float(2.0 * np.trapezoid(np.sqrt(1.0 + dydx * dydx), xs_wl))
    ds_ex = 0.025 * perim_ex
    ds_got = float(hyd[7]) - s_wig_calm
    print(f"  Raised eta=+25mm: dS={ds_got:.6f} (ex {ds_ex:.6f}, err={abs(ds_got-ds_ex)/ds_ex*100:.3f}%), GW={hyd[8]:.0f}")
    assert abs(ds_got - ds_ex) / ds_ex < 0.005 and hyd[8] == 0.0

    # Spatially varying tilted waterplane eta(x, y) = 0.04 * x (exercises non-flat bilinear clipping!)
    eta_tilt = np.broadcast_to((0.04 * x_g)[:, None], (41, 21)).astype(np.float32).copy()
    rc = lib.hw_surf_unit_clip_hyd(
        len(wig_tris), 41, 21,
        wig_tris.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        eta_tilt.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        x_g.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        y_g.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        xG_half.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        piv0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        q_id.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        RHO, GRAV, None, hyd.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    print(f"  Tilted eta=0.04x: S={hyd[7]:.6f} (calm {s_wig_calm:.6f}), Fx={hyd[0]:+.4f} N, My={hyd[4]:+.4f} N*m, GW={hyd[8]:.0f}")
    # Odd eta(x) = 0.04*x on symmetric Wigley leaves total wetted area nearly unchanged while removing
    # aft submerged area (x < 0, z < 0), creating a clear negative pitching moment My < 0.
    assert rc == 0 and hyd[8] == 0.0 and abs(hyd[7] - s_wig_calm) < 5e-3 and hyd[4] < -0.2

    # Heaved Wigley (sink by dz = -0.025 m -> exact extra displaced volume 0.025 * A_wp)
    xG_sink = np.array([0.0, 0.0, -0.025], dtype=np.float64)
    rc = lib.hw_surf_unit_clip_hyd(
        len(wig_tris), 41, 21,
        wig_tris.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        eta_zero.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        x_g.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        y_g.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        xG_sink.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        piv0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        q_id.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        RHO, GRAV, None, hyd.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    assert rc == 0
    v_sink_ex = v_wig_ex + 0.025 * (2.0 / 3.0) * 2.0 * 0.2
    err_sink = abs(hyd[6] - v_sink_ex) / v_sink_ex
    print(f"  Heaved Wigley:    V={hyd[6]:.6f} (ex {v_sink_ex:.6f}, err={err_sink*100:.3f}%), Fz={hyd[2]:.3f} N, GW={hyd[8]:.0f}")
    assert err_sink < 0.003 and hyd[8] == 0.0

    # Green water check (submerged deck)
    xG_gw = np.array([0.0, 0.0, -0.15], dtype=np.float64)
    rc = lib.hw_surf_unit_clip_hyd(
        len(wig_tris), 41, 21,
        wig_tris.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        eta_zero.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        x_g.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        y_g.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        xG_gw.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        piv0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        q_id.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        RHO, GRAV, None, hyd.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    assert rc == 0 and hyd[8] > 0
    print(f"  Green water test: GW sub-tris = {hyd[8]:.0f} (> 0 PASS)")

    # Transom box exact geometry check: L=1.0, B=0.20, T=0.10, F=0.05 (flat stern at x=-0.5 tagged flags=2)
    xs_box = np.array([-0.5, 0.0, 0.5], dtype=np.float64)
    zs_box = np.array([-0.10, 0.0, 0.05], dtype=np.float64)
    hb_box = np.full((3, 3), 0.10, dtype=np.float64)
    box_tris = make_offset_hull_tris(xs_box, zs_box, hb_box, stride_x=1, stride_z=1)
    rc = lib.hw_surf_unit_clip_hyd(
        len(box_tris), 41, 21,
        box_tris.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        eta_zero.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        x_g.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        y_g.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        xG_half.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        piv0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        q_id.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        RHO, GRAV, None, hyd.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    assert rc == 0
    a_tr_ex = 0.20 * 0.10
    t_tr_ex = 0.10
    v_box_ex = 1.0 * 0.20 * 0.10
    print(f"  Transom box:      V={hyd[6]:.6f} (ex {v_box_ex:.6f}), A_tr={hyd[9]:.6f} (ex {a_tr_ex:.6f}), "
          f"T_tr={hyd[10]:.6f} (ex {t_tr_ex:.6f}), Fx_calm={hyd[0]:.2e}")
    assert abs(hyd[6] - v_box_ex) < 1e-6 and abs(hyd[9] - a_tr_ex) < 1e-6 and abs(hyd[10] - t_tr_ex) < 1e-6
    assert abs(hyd[0]) < 1e-5
    print("  -> Test 6.1 PASSED")
    return {
        "sphere_vol_m3": v_sub_got,
        "sphere_vol_exact_m3": v_ex,
        "half_sphere_vol_m3": v_half_got,
        "half_sphere_vol_exact_m3": 0.5 * v_ex,
        "wigley_vol_m3": v_wig_got,
        "wigley_vol_exact_m3": v_wig_ex,
        "transom_box_vol_m3": float(hyd[6]),
        "transom_box_vol_exact_m3": v_box_ex,
    }


def test_6_2_harmonic_wls_exactness(lib: ctypes.CDLL):
    print("\n=== Test 6.2: Degree-3 Harmonic WLS Exactness on Stretched Curved 3D Grid (Metal df64) ===")
    xg = np.concatenate([-np.geomspace(1.2, 0.55, 8)[:-1], np.linspace(-0.5, 0.5, 21), np.geomspace(0.55, 1.2, 8)[1:]])
    yg = np.concatenate([-np.geomspace(0.8, 0.40, 6)[:-1], np.linspace(-0.35, 0.35, 15), np.geomspace(0.40, 0.8, 6)[1:]])
    nz = 21
    nx, ny = len(xg), len(yg)
    h_depth = 1.0
    sig = sigma_nodes_stretched(nz, 1.05)

    XX, YY = np.meshgrid(xg, yg, indexing="ij")
    eta_2d = 0.03 * np.cos(2.5 * XX) * np.cos(1.8 * YY)

    def harm_phi_grad_hess(x, y, z):
        phi = (0.4 + 0.7*x - 0.5*y + 0.3*z
               + 0.6*x*y - 0.4*y*z + 0.5*z*x
               + 0.35*(x*x - y*y) - 0.25*(y*y - z*z)
               + 0.3*x*y*z + 0.15*(x**3 - 3*x*y*y)
               + 0.12*z*(2*z*z - 3*x*x - 3*y*y))
        gx = 0.7 + 0.6*y + 0.5*z + 0.7*x + 0.3*y*z + 0.15*(3*x*x - 3*y*y) - 0.72*x*z
        gy = -0.5 + 0.6*x - 0.4*z - 1.2*y + 0.3*x*z - 0.9*x*y - 0.72*y*z
        gz = 0.3 - 0.4*y + 0.5*x + 0.5*z + 0.3*x*y + 0.12*(6*z*z - 3*x*x - 3*y*y)
        H = np.array([
            [0.7 + 0.9*x - 0.72*z, 0.6 - 0.9*y + 0.3*z, 0.5 + 0.3*y - 0.72*x],
            [0.6 - 0.9*y + 0.3*z, -1.2 - 0.9*x - 0.72*z, -0.4 + 0.3*x - 0.72*y],
            [0.5 + 0.3*y - 0.72*x, -0.4 + 0.3*x - 0.72*y, 0.5 + 1.44*z],
        ])
        return phi, np.array([gx, gy, gz]), H

    a_wls = 0.20
    xc_wls = np.array([0.0, 0.0, -0.35])
    phi_3d = np.zeros((nx, ny, nz), dtype=np.float32)
    phiS_2d = np.zeros((nx, ny), dtype=np.float32)
    cut_data = np.zeros((nx, ny, nz, 20), dtype=np.float32)
    for i in range(nx):
        for j in range(ny):
            eij = eta_2d[i, j]
            phiS_2d[i, j] = harm_phi_grad_hess(xg[i], yg[j], eij)[0]
            for k in range(nz):
                pz = -h_depth + (sig[k] + 1.0) * (eij + h_depth)
                sdf = math.sqrt((xg[i] - xc_wls[0])**2 + (yg[j] - xc_wls[1])**2 + (pz - xc_wls[2])**2) - a_wls
                cut_data[i, j, k, 10] = sdf
                if k < nz - 1 and sdf > 0.0:
                    cut_data[i, j, k, 9] = 1.0
                    phi_3d[i, j, k] = harm_phi_grad_hess(xg[i], yg[j], pz)[0]

    q_tris = make_sphere_tris(a_wls, n_theta=16, n_phi=32)
    nq = len(q_tris)
    queries = np.zeros((nq, 8), dtype=np.float32)
    ex_phi = np.zeros(nq); ex_grad = np.zeros((nq, 3)); ex_hn = np.zeros((nq, 3))
    ex_hd = np.zeros((nq, 3)); ex_ho = np.zeros((nq, 3))
    for q in range(nq):
        c_loc = (q_tris[q, 0:3] + q_tris[q, 3:6] + q_tris[q, 6:9]) / 3.0
        n_q = c_loc / np.linalg.norm(c_loc)
        p_q = xc_wls + a_wls * n_q
        pv, gv, Hv = harm_phi_grad_hess(p_q[0], p_q[1], p_q[2])
        ex_phi[q] = pv; ex_grad[q] = gv; ex_hn[q] = Hv @ n_q
        ex_hd[q] = [Hv[0, 0], Hv[1, 1], Hv[2, 2]]
        ex_ho[q] = [Hv[0, 1], Hv[0, 2], Hv[1, 2]]
        queries[q, 0:3] = p_q; queries[q, 3:6] = n_q
        queries[q, 6] = float(np.dot(gv, n_q)); queries[q, 7] = 1.0

    wls_out = np.zeros((nq, 14), dtype=np.float32)
    ms_out = ctypes.c_double(0.0)
    rc = lib.hw_surf_unit_wls(
        nq, nx, ny, nz,
        queries.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        phi_3d.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        cut_data.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        eta_2d.astype(np.float32).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        phiS_2d.astype(np.float32).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        xg.astype(np.float32).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        yg.astype(np.float32).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        sig.astype(np.float32).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        h_depth, 2.5,
        wls_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.byref(ms_out),
    )
    assert rc == 0
    n_ok = int(np.sum(wls_out[:, 13].view(np.int32) == 1))
    phi_err = float(np.max(np.abs(wls_out[:, 0] - ex_phi)))
    grad_err = float(np.max(np.linalg.norm(wls_out[:, 1:4] - ex_grad, axis=1)))
    hn_err = float(np.max(np.linalg.norm(wls_out[:, 4:7] - ex_hn, axis=1)))
    hd_err = float(np.max(np.linalg.norm(wls_out[:, 7:10] - ex_hd, axis=1)))
    ho_err = float(np.max(np.linalg.norm(wls_out[:, 10:13] - ex_ho, axis=1)))
    print(f"  NQ={nq}, ok={n_ok}/{nq}, Metal df64 time={ms_out.value:.2f} ms")
    print(f"  max err: phi={phi_err:.3e}, grad={grad_err:.3e}, H*n={hn_err:.3e}, Hdiag={hd_err:.3e}, Hoff={ho_err:.3e}")
    assert n_ok == nq and phi_err < 1e-6 and grad_err < 1e-5 and hn_err < 1e-4 and hd_err < 1e-4 and ho_err < 1e-4
    print("  -> Test 6.2 PASSED")
    return {"nq": nq, "n_ok": n_ok, "phi_err": phi_err, "grad_err": grad_err, "hn_err": hn_err}


def test_6_3_sphere_added_mass_and_release(lib: ctypes.CDLL):
    print("\n=== Test 6.3: Submerged Sphere Added Mass A33 & Coupled Release (Cut-Cell vs Surface+WLS) ===")
    from validate_hullwave_m1 import A_RAD
    a = A_RAD
    zc = -1.20
    h = 2.50
    x = stretched_nodes(-2.5, 2.5, 0.035, core=(-0.35, 0.35), ratio=1.12)
    y = stretched_nodes(-2.5, 2.5, 0.035, core=(-0.35, 0.35), ratio=1.12)
    sig = sigma_nodes_stretched(49, 1.04)
    nu = np.zeros((len(x), len(y)), dtype=np.float64)
    brick = bake_sphere_brick()
    sph_tris = make_sphere_tris(a, n_theta=24, n_phi=48)

    V_ex = (4.0 / 3.0) * math.pi * a ** 3
    A33_ex = 0.5 * RHO * V_ex  # infinite-fluid analytic added mass = (2/3)*pi*rho*a^3
    mass = 0.2 * RHO * V_ex    # light rising sphere (M/rho*V = 0.2 -> strong added-mass coupling!)
    Ib = np.eye(3) * (0.4 * mass * a * a)
    a3_ex = (RHO * V_ex - mass) * GRAV / (mass + A33_ex)

    res = {}
    for label, use_sw in (("cutcell", False), ("surface_wls", True)):
        sim = MetalSurfaceCoupledSolver(
            lib, x, y, sig, h, nu, brick, sph_tris,
            mass=mass, Ib=Ib, dof_mode=[1, 1, 0, 1, 1, 1],
            xG0=(0.0, 0.0, zc), use_surface_wls=use_sw,
        )
        for k in range(4):
            sim.step(0.01, k * 0.01)
        A, F0, acc, st = sim.get_diag()
        sim.close()
        err_A33 = abs(A[2, 2] - A33_ex) / A33_ex * 100.0
        err_a3 = abs(acc[2] - a3_ex) / a3_ex * 100.0
        res[label] = (A[2, 2], err_A33, F0[2], acc[2], err_a3, st)
        print(f"  [{label:11s}] A33={A[2,2]:7.3f} kg (ex {A33_ex:7.3f}, err={err_A33:5.2f}%)  "
              f"F0_z={F0[2]:7.3f} N (ex {RHO*GRAV*V_ex:7.3f})  "
              f"a_z={acc[2]:6.3f} m/s^2 (ex {a3_ex:6.3f}, err={err_a3:5.2f}%)  "
              f"wls_surf={st[1]}/{st[0]} wls_hull={st[3]}/{st[2]}")

    assert res["surface_wls"][1] < 5.0, f"Surface A33 error too large: {res['surface_wls'][1]:.2f}%"
    assert res["surface_wls"][4] < 5.0, f"Surface a3 error too large: {res['surface_wls'][4]:.2f}%"
    assert res["surface_wls"][5][1] == res["surface_wls"][5][0] and res["surface_wls"][5][0] > 0
    print("  -> Test 6.3 PASSED")
    return {
        "A33_surface_kg": float(res["surface_wls"][0]),
        "A33_exact_kg": A33_ex,
        "a3_surface_m_s2": float(res["surface_wls"][3]),
        "a3_exact_m_s2": a3_ex,
    }


def test_6_4_wigley_steady_kajitani(lib: ctypes.CDLL, full: bool = False):
    print("\n=== Test 6.4: Kajitani (1983) Wigley Steady Wave Drag (Cut-Cell vs Clipped-Surface + WLS) ===")
    L, B, T = 2.0, 0.2, 0.125
    S0 = wigley_wetted_area(L, B, T)
    V_ex = (4.0 / 9.0) * L * B * T
    A_wp = (2.0 / 3.0) * L * B
    I_L = (1.0 / 30.0) * B * L ** 3

    brick = bake_wigley_brick(L=L, B=B, T=T, fine_spacing=0.005)
    wig_tris = make_wigley_tris(L=L, B=B, T=T, F=0.125, nx=48, nz=16)

    # Kajitani (1983) separated wave-resistance reference Cnorm_ref_e3 (10^3 * Cw)
    kaj_all = [
        (0.250, 1.03),
        (0.267, 1.12),
        (0.289, 1.47),
        (0.316, 1.75),
        (0.354, 1.72),
        (0.408, 2.69),
    ]
    speeds = kaj_all if full else [(0.250, 1.03), (0.316, 1.75), (0.408, 2.69)]

    x, y, sig, h = build_wigley_grid_face_aligned(0.04)
    nu = relaxation_coeff(x, y, nu_max=4.0, xmin=1.2, xmax=1.2, ymin=1.2, ymax=1.2)

    print(f"  Grid: 40 mm face-aligned core ({len(x)}x{len(y)}x{len(sig)}={len(x)*len(y)*len(sig)//1000}k nodes), Wigley tris={len(wig_tris)}")
    print(f"  {'Fn':>5s}  {'Tank':>6s}  {'CC_Cw':>6s}  {'SW_Cw':>6s}  {'CC_h/s':>13s}  {'SW_h/s':>13s}  {'WLS ok':>9s}  {'it':>2s}  {'t_s':>4s}")
    cut_cws, surf_cws, ref_cws = [], [], []
    for fn, cw_ref in speeds:
        U = fn * math.sqrt(GRAV * L)
        sol = MetalSurfaceSteadySolver(
            lib, x, y, sig, h, nu, brick, wig_tris, U=U,
            use_surface_forces=True,
        )
        t0 = time.perf_counter()
        res = solve_steady_anderson(sol, free_heave_pitch=False, maxiter=35, tol=2e-5, rtol=3e-3)
        dt_s = time.perf_counter() - t0
        q_dyn = 0.5 * RHO * U * U * S0
        cw_cut = (-sol.last_cut_forces[0] / q_dyn) * 1e3
        cw_srf = (-sol.last_surf_forces[0] / q_dyn) * 1e3
        cch = (-sol.last_cut_forces[6] / q_dyn) * 1e3
        ccs = (-sol.last_cut_forces[7] / q_dyn) * 1e3
        swh = (-sol.last_surf_forces[6] / q_dyn) * 1e3
        sws = (-sol.last_surf_forces[7] / q_dyn) * 1e3
        n_wet, n_ok = int(sol.last_wls_stats[0]), int(sol.last_wls_stats[1])
        sol.close()
        cut_cws.append(cw_cut); surf_cws.append(cw_srf); ref_cws.append(cw_ref)
        print(f"  {fn:5.3f}  {cw_ref:6.2f}  {cw_cut:6.3f}  {cw_srf:6.3f}  {cch:+6.2f}/{ccs:+6.2f}  {swh:+6.2f}/{sws:+6.2f}  {n_ok:4d}/{n_wet:<4d}  {res['iters']:2d}  {dt_s:4.1f}")
        assert res["converged"], f"Fn={fn} did not converge (rms={res['rms']:.2e})"
        assert n_wet > 0 and n_ok >= 0.98 * n_wet, f"Too many WLS failures at Fn={fn}: {n_ok}/{n_wet}"

    # Free heave + pitch equilibrium at Fn = 0.30 comparing Cut-Cell vs Surface+WLS!
    U30 = 0.30 * math.sqrt(GRAV * L)
    zG0 = -0.02
    print("\n  Free heave + pitch equilibrium (Fn = 0.30, 40 mm):")
    free_res = {}
    for label, use_sf in (("cutcell", False), ("surface_wls", True)):
        sol = MetalSurfaceSteadySolver(
            lib, x, y, sig, h, nu, brick, wig_tris, U=U30,
            xG0=(0.0, 0.0, zG0), pivot=(0.0, 0.0, zG0),
            use_surface_forces=use_sf,
        )
        res = solve_steady_anderson(
            sol, free_heave_pitch=True, mass=RHO * V_ex, A_wp=A_wp, I_L=I_L,
            maxiter=35, tol=2e-5, rtol=3e-3,
        )
        q_dyn = 0.5 * RHO * U30 * U30 * S0
        cw = (-res["forces"][0] / q_dyn) * 1e3
        z_mm = res["z"] * 1e3
        th_deg = math.degrees(res["pitch"])
        n_wet, n_ok = int(sol.last_wls_stats[0]), int(sol.last_wls_stats[1])
        sol.close()
        free_res[label] = (cw, z_mm, th_deg, res["converged"])
        print(f"    [{label:11s}] conv={res['converged']} it={res['iters']:2d}  "
              f"1e3*Cw={cw:.3f}  sinkage={z_mm:+.2f} mm  trim={th_deg:+.3f} deg  (WLS {n_ok}/{n_wet})")
    assert free_res["surface_wls"][3], "Free heave+pitch steady solve did not converge with surface+WLS!"
    assert -15.0 < free_res["surface_wls"][1] < -1.0, f"Unexpected sinkage {free_res['surface_wls'][1]:.2f} mm"
    print("  -> Test 6.4 PASSED")
    return {
        "captive": [
            {"Fn": float(fn), "Cw_surf_e3": float(sw), "Cw_cut_e3": float(cc), "Cw_efd_e3": float(rf)}
            for (fn, _), sw, cc, rf in zip(speeds, surf_cws, cut_cws, ref_cws)
        ],
        "free_fn030": {
            "Cw_surf_e3": float(free_res["surface_wls"][0]),
            "sink_mm": float(free_res["surface_wls"][1]),
            "trim_deg": float(free_res["surface_wls"][2]),
        },
    }


def test_6_5_wigley_iv_seakeeping_raos(lib: ctypes.CDLL, full: bool = False):
    print("\n=== Test 6.5: Wigley IV Head-Wave Seakeeping RAOs (Cut-Cell vs Surface+WLS vs HullWave) ===")
    L, B, T, h = 3.0, 0.6, 0.1875, 0.55
    V_ex = (4.0 / 9.0) * L * B * T
    mass = RHO * V_ex
    k_yy = 0.25 * L
    Ib = np.diag([mass * (0.3 * B) ** 2, mass * k_yy * k_yy, mass * k_yy * k_yy])
    Fn = 0.20
    U = Fn * math.sqrt(GRAV * L)

    # HullWave Wigley IV (L=3m, B=0.6m, T=0.1875m, h=0.55m, Fr=0.20) reference RAOs
    hw_ref = {
        1.00: (0.85, 1.01),
        1.25: (0.68, 1.16),
        1.50: (0.71, 1.04),
    }
    lam_list = [1.00, 1.25, 1.50] if full else [1.25]

    brick = bake_wigley_brick(L=L, B=B, T=T, F=0.25, fine_spacing=0.006)
    wig_tris = make_wigley_tris(L=L, B=B, T=T, F=0.25, nx=48, nz=16)
    rao_cases = []

    for lam_L in lam_list:
        lam = lam_L * L
        k_w = 2.0 * math.pi / lam
        om0 = math.sqrt(GRAV * k_w * math.tanh(k_w * h))
        om_e = om0 + k_w * U
        T_e = 2.0 * math.pi / om_e
        amp = 0.02

        x = stretched_nodes(-7.0, 6.5, 0.065, core=(-2.0, 2.0), ratio=1.10)
        y = stretched_nodes(-3.0, 3.0, 0.065, core=(-0.65, 0.65), ratio=1.10)
        sig = sigma_nodes_stretched(15, 1.06)
        nu = relaxation_coeff(x, y, nu_max=10.0, xmin=4.0, xmax=4.0, ymin=1.8, ymax=1.8)

        dt = min(0.018, T_e / 48.0)
        n_steps = int(round(6.0 * T_e / dt))
        ref_h, ref_p = hw_ref[lam_L]
        print(f"  lambda/L = {lam_L:.2f} (T_e = {T_e:.3f} s, {n_steps} steps, HW ref: z/A={ref_h:.2f}, th/kA={ref_p:.2f}):")

        for label, use_sw in (("cutcell", False), ("surface_wls", True)):
            sim = MetalSurfaceCoupledSolver(
                lib, x, y, sig, h, nu, brick, wig_tris,
                mass=mass, Ib=Ib, dof_mode=[1, 1, 0, 1, 0, 1],
                xG0=(0.0, 0.0, 0.0), use_surface_wls=use_sw,
            )
            sim.set_wave(amp=amp, k=k_w, omega=om0, beta=math.pi, phase=0.0, t_wave=0.0, fade_dur=1.0 * T_e)
            sim.superpose_wave(0.0, 0.0)

            zs, ths, ts = [], [], []
            t_start = time.perf_counter()
            for step in range(n_steps):
                t_now = step * dt
                sim.step(dt, t_now, U=U, Udot=0.0, s_frame=U * t_now)
                xG, q, _, _ = sim.get_state()
                pitch = 2.0 * math.atan2(q[2], q[0])
                ts.append((step + 1) * dt); zs.append(xG[2]); ths.append(pitch)
            elapsed = time.perf_counter() - t_start
            _, _, _, st = sim.get_diag()
            sim.close()

            ts_a = np.array(ts); zs_a = np.array(zs); ths_a = np.array(ths)
            mask = ts_a >= (ts_a[-1] - 2.0 * T_e)
            M = np.column_stack([np.ones(np.sum(mask)), np.cos(om_e * ts_a[mask]), np.sin(om_e * ts_a[mask])])
            cz, *_ = np.linalg.lstsq(M, zs_a[mask], rcond=None)
            ct, *_ = np.linalg.lstsq(M, ths_a[mask], rcond=None)
            rao_h = math.hypot(cz[1], cz[2]) / amp
            rao_p = math.hypot(ct[1], ct[2]) / (k_w * amp)
            print(f"    [{label:11s}] z/A={rao_h:.3f} (HW {ref_h:.2f}), th/kA={rao_p:.3f} (HW {ref_p:.2f}), "
                  f"mean_z={cz[0]*1e3:+.2f}mm, {elapsed:.1f}s ({elapsed/n_steps*1e3:.1f} ms/step, WLS {st[1]}/{st[0]})")
            if use_sw:
                assert 0.35 < rao_h < 1.6 and 0.5 < rao_p < 1.7, f"Unphysical RAO: {rao_h}, {rao_p}"
                rao_cases.append({
                    "lam_over_L": float(lam_L),
                    "heave_rao_surface": float(rao_h),
                    "heave_rao_hw_ref": float(ref_h),
                    "pitch_rao_surface": float(rao_p),
                    "pitch_rao_hw_ref": float(ref_p),
                })
    print("  -> Test 6.5 PASSED")
    return {"cases": rao_cases}


def build_scaled_isotropic_grid(
    L: float,
    delta_over_L: float = 0.02,
    h_over_L: float = 0.40,
    fn: float | None = None,
):
    """Scale the proven face-aligned Wigley grid isotropically by L / 2.0 (preserving dz_top ~ dx_core).
    For `fn <= 0.38` (`h_over_L <= 0.45`), returns the exact 25-node `build_wigley_grid_face_aligned`
    grid (`h = 0.40 * L`, `kh >= 2.77`, `Fn_h <= 0.60`). For higher Froude numbers, deepens the tank to
    `min(1.55, max(h_over_L, 2.8 * fn^2)) * L` using a smooth 25-node (`Nz = 25 = 3*2^3 + 1`) geometric
    `sigma_nodes_stretched(24, r)` profile with exact top spacing `dz_top = delta_over_L * L`."""
    sc = L / 2.0
    x2, y2, sig, h2 = build_wigley_grid_face_aligned(delta_over_L * 2.0)
    fn_eff = 0.35 if fn is None else float(fn)
    if h_over_L <= 0.45 and 2.8 * fn_eff * fn_eff <= 0.41:
        x = x2 * sc
        y = y2 * sc
        h = h2 * sc
        nu = relaxation_coeff(
            x, y,
            nu_max=4.0 / math.sqrt(sc),
            xmin=1.2 * sc, xmax=1.2 * sc, ymin=1.2 * sc, ymax=1.2 * sc,
        )
        return x, y, sig, h, nu

    x = x2 * sc
    y = y2 * sc
    h_eff = min(1.55, max(h_over_L, 2.8 * fn_eff * fn_eff)) * L
    n_sig = len(sig) - 1  # 24 intervals (Nz = 25 = 3*2^3 + 1 for clean 5-level GMG coarsening)
    target_sum = h_eff / (delta_over_L * L)
    r_s = 1.08
    for _ in range(10):
        geom = (r_s ** n_sig - 1.0) / max(r_s - 1.0, 1e-12)
        dgeom = (n_sig * (r_s ** (n_sig - 1)) * (r_s - 1.0) - (r_s ** n_sig - 1.0)) / max((r_s - 1.0) ** 2, 1e-12)
        r_s = max(1.001, r_s - (geom - target_sum) / max(dgeom, 1e-12))
    sig_deep = sigma_nodes_stretched(n_sig, r_s)

    nu = relaxation_coeff(
        x, y,
        nu_max=(4.0 / math.sqrt(sc)) * min(1.85, max(1.0, fn_eff / 0.38)),
        xmin=1.2 * sc, xmax=1.2 * sc, ymin=1.2 * sc, ymax=1.2 * sc,
    )
    return x, y, sig_deep, h_eff, nu


def build_catamaran_grid(
    L: float,
    demihull_offset: float,
    B_demi: float,
    delta_over_L: float = 0.02,
    h_over_L: float = 0.40,
    fn: float | None = None,
):
    """Build a 3D sigma-grid for a symmetric twin-demihull catamaran (`y = +-demihull_offset`):
    - Places all three symmetry fold planes (`y = 0` tunnel centerline and `y = +-demihull_offset`
      demihull centerplanes) strictly at exact cell midpoints (`yc = (j + 0.5) * dy_core` with
      `dy_core = demihull_offset / m_tunnel`), guaranteeing zero grid nodes on any medial/fold axis.
    - Guarantees >= 6 uniform fluid cells across the clear water tunnel gap `2 * demihull_offset - B_demi`
      even at narrow `s/L = 0.2`, extends the uniform core outboard to `demihull_offset + max(2.5*B_demi, 0.35*L)`,
      and widens the tank walls by `demihull_offset` (`y_wall = demihull_offset + 1.20*L`) with `0.60*L` lateral sponges.
    """
    x, _, sig, h_eff, _ = build_scaled_isotropic_grid(L, delta_over_L=delta_over_L, h_over_L=h_over_L, fn=fn)
    y_demi = max(abs(float(demihull_offset)), 0.05 * L)
    gap = max(2.0 * y_demi - float(B_demi), 0.04 * L)
    dy_target = min(delta_over_L * L, max(gap / 6.0, 0.008 * L))
    m_tunnel = max(6, int(round(y_demi / dy_target)))
    dy_core = y_demi / m_tunnel

    y_wall = y_demi + 1.20 * L
    y_core_half = min(y_demi + max(2.5 * float(B_demi), 0.35 * L), y_wall - 0.20 * L)
    n_core_half = max(m_tunnel + 4, int(round(y_core_half / dy_core)))
    yc = (np.arange(-n_core_half, n_core_half, dtype=np.float64) + 0.5) * dy_core
    ratio = 1.07
    left, cur, step = [], float(yc[0]), dy_core * ratio
    while cur - step > -y_wall + 0.5 * step:
        cur -= step
        left.append(cur)
        step *= ratio
    left.append(-y_wall)
    left.reverse()
    right, cur, step = [], float(yc[-1]), dy_core * ratio
    while cur + step < y_wall - 0.5 * step:
        cur += step
        right.append(cur)
        step *= ratio
    right.append(y_wall)
    y = np.concatenate([left, yc, right])

    sc = L / 2.0
    fn_eff = 0.35 if fn is None else float(fn)
    nu_max = (4.0 / math.sqrt(sc)) * (
        1.0 if (h_over_L <= 0.45 and 2.8 * fn_eff * fn_eff <= 0.41) else min(1.85, max(1.0, fn_eff / 0.38))
    )
    nu = relaxation_coeff(
        x, y,
        nu_max=nu_max,
        xmin=0.60 * L, xmax=0.60 * L, ymin=0.60 * L, ymax=0.60 * L,
    )
    return x, y, sig, h_eff, nu


def compute_waterplane_props(xs_hw: np.ndarray, zs: np.ndarray, hb_hw: np.ndarray):
    """Exact calm waterplane area A_wp, LCF, and longitudinal inertia I_L at z = 0."""
    iz = int(np.argmin(np.abs(zs)))
    y_wl = hb_hw[:, iz]
    A_wp = float(2.0 * np.trapezoid(y_wl, xs_hw))
    x_cf = float(2.0 * np.trapezoid(xs_hw * y_wl, xs_hw) / max(A_wp, 1e-12))
    I_L = float(2.0 * np.trapezoid(((xs_hw - x_cf) ** 2) * y_wl, xs_hw))
    return A_wp, x_cf, I_L


def test_6_6_dtmb5415_cad(lib: ctypes.CDLL):
    print("\n=== Test 6.6: DTMB 5415 Real CAD Hull (Lpp=5.719m, Raked Transom + Sonar Dome) ===")
    import bake_cad_bricks as bcb
    from hull_sdf_baker import OffsetHull, bake_two_level_brick

    spec = bcb.HULLS["dtmb5415"]
    cad_path, _ = bcb.fetch_cad("dtmb5415", spec)
    T_raw = bcb.tessellate(cad_path, spec["sew_tol"], spec["deflection"])
    T_body = bcb.to_body_frame(T_raw, spec)
    h_tbl = 0.016
    x_lo, x_hi = float(T_body[..., 0].min()), float(T_body[..., 0].max())
    z_lo, z_hi = float(T_body[..., 2].min()), float(T_body[..., 2].max())
    xs = np.linspace(x_lo, x_hi, max(16, int(round((x_hi - x_lo) / h_tbl))) + 1)
    zs = np.linspace(z_lo, z_hi, max(16, int(round((z_hi - z_lo) / h_tbl))) + 1)
    hb = bcb.sample_half_breadth(T_body, xs, zs)
    hb, n_holes = bcb.fill_holes(hb)
    # Flip X to HullWave convention (bow at +Lpp/2, stern/transom at -Lpp/2, forward speed +U)
    Lpp = spec["ref"]["lpp_m"]
    x_mid = 0.5 * (xs[0] + xs[-1])
    xs_hw = (x_mid - xs)[::-1].copy()
    hb_hw = hb[::-1, :].copy()
    hull = OffsetHull(xs_hw, zs, hb_hw)
    tris = make_offset_hull_tris(xs_hw, zs, hb_hw, x_shift=0.0, stride_x=4, stride_z=2)
    n_tr = int(np.sum(tris[:, 12].view(np.int32) == 2))
    print(f"  DTMB 5415 (HullWave +X bow): x=[{xs_hw[0]:.3f}, {xs_hw[-1]:.3f}] m, z=[{zs[0]:.3f}, {zs[-1]:.3f}] m, "
          f"holes={n_holes}, tris={len(tris)} (transom={n_tr})")

    # 1. Exact GPU Hydrostatics check vs Olivieri et al. (2001) IIHR Report 421: V=0.554 m^3, S=4.861 m^2
    x_h = np.linspace(-4.0, 4.0, 41, dtype=np.float32)
    y_h = np.linspace(-1.0, 1.0, 21, dtype=np.float32)
    eta0 = np.zeros((41, 21), dtype=np.float32)
    xG0 = np.zeros(3, dtype=np.float64); piv0 = np.zeros(3, dtype=np.float64)
    q_id = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    hyd = np.zeros(11, dtype=np.float64)
    rc = lib.hw_surf_unit_clip_hyd(
        len(tris), 41, 21,
        tris.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        eta0.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        x_h.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        y_h.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        xG0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        piv0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        q_id.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        RHO, GRAV, None, hyd.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    assert rc == 0
    V_ref, S_ref = 0.554, 4.861
    v_err_pct = (hyd[6] - V_ref) / V_ref * 100.0
    LCB = float(-hyd[4] / max(hyd[2], 1e-12))
    print(f"  Hydrostatics: V={hyd[6]:.4f} m^3 (IIHR {V_ref:.3f}, err={v_err_pct:+.2f}%), "
          f"S={hyd[7]:.4f} m^2 (IIHR {S_ref:.3f}), A_tr={hyd[9]*1e4:.1f} cm^2, T_tr={hyd[10]*1e3:.1f} mm, Fx_calm={hyd[0]:.2e}")
    assert abs(v_err_pct) < 2.0 and abs(hyd[0]) < 1e-2 and hyd[9] > 5e-3 and hyd[10] > 0.05

    # 2. Bake two-level SDF brick & run active-set Anderson with separated + Doctors dry-transom BC
    t_b0 = time.perf_counter()
    brick = bake_two_level_brick(hull, h=0.025, coarse_factor=4)
    print(f"  Baked DTMB 5415 two-level SDF brick in {time.perf_counter() - t_b0:.1f}s")

    x, y, sig, h_d, nu_sp = build_scaled_isotropic_grid(Lpp, delta_over_L=0.02)
    A_wp, _, I_L = compute_waterplane_props(xs_hw, zs, hb_hw)
    mass = RHO * float(hyd[6])
    print(f"  Isotropic scaled grid: {len(x)}x{len(y)}x{len(sig)} ({len(x)*len(y)*len(sig)//1000}k nodes)")

    # Olivieri et al. (2001) EFD Ct*1e3 (4.23 at Fn=0.28, 6.48 at Fn=0.41) & ITTC-78 (1+k)*Cf*1e3
    nu_water = 1.004e-6
    k1_dt = ittc78_form_factor_1pk(Lpp, 0.768, 0.248, float(hyd[6]), n_hulls=1)
    rows_dt = []
    for fn, ct_efd in ((0.28, 4.23), (0.41, 6.48)):
        U = fn * math.sqrt(GRAV * Lpp)
        Re = U * Lpp / nu_water
        cf_ittc = 0.075 / (math.log10(Re) - 2.0) ** 2 * 1e3
        cr_efd = ct_efd - cf_ittc
        q_dyn = 0.5 * RHO * U * U * S_ref
        x_s, y_s, sig_s, h_s, nu_s = build_scaled_isotropic_grid(Lpp, delta_over_L=0.02, fn=fn)

        sol_w = MetalSurfaceSteadySolver(lib, x_s, y_s, sig_s, h_s, nu_s, brick, tris, U=U, use_surface_forces=True)
        res_w = solve_steady_active_set_anderson(sol_w, free_heave_pitch=False, transom_mode="wet", maxiter_inner=35, mixing=0.5)
        cw_wet = (-sol_w.last_surf_forces[0] / q_dyn) * 1e3
        sol_w.close()

        sol = MetalSurfaceSteadySolver(lib, x_s, y_s, sig_s, h_s, nu_s, brick, tris, U=U, use_surface_forces=True)
        res = solve_steady_active_set_anderson(sol, free_heave_pitch=False, transom_mode="auto", maxiter_inner=35, mixing=0.5)
        cw_cut = (-sol.last_cut_forces[0] / q_dyn) * 1e3
        cw_auto = (-sol.last_surf_forces[0] / q_dyn) * 1e3
        n_wet, n_ok = int(sol.last_wls_stats[0]), int(sol.last_wls_stats[1])
        sol.close()

        sol_f = MetalSurfaceSteadySolver(
            lib, x_s, y_s, sig_s, h_s, nu_s, brick, tris, U=U,
            xG0=(LCB, 0.0, 0.0), pivot=(LCB, 0.0, 0.0), use_surface_forces=True,
        )
        res_f = solve_steady_active_set_anderson(
            sol_f, free_heave_pitch=True, mass=mass, A_wp=A_wp, I_L=I_L,
            transom_mode="auto", maxiter_inner=35, mixing=0.5,
        )
        cw_free = (-sol_f.last_surf_forces[0] / q_dyn) * 1e3
        ct_free = cw_free + k1_dt * cf_ittc
        sol_f.close()

        print(f"  Fn={fn:.2f} (EFD Ct={ct_efd:.2f}, Cr~{cr_efd:.2f}, dry={res['dry_frac']:.2f}): "
              f"CC={cw_cut:+.3f} | SW_wet={cw_wet:+.3f} -> SW_auto={cw_auto:+.3f} (free Cw+tr={cw_free:+.3f}, Ct={ct_free:.2f}, z={res_f['z']*1e2:+.2f}cm, th={math.degrees(res_f['pitch']):+.2f}deg) | "
              f"conv={res['converged']} rms={res['rms0']:.2e}->{res['rms']:.2e} WLS={n_ok}/{n_wet} ({res['wall_s']:.1f}s)")
        assert res["converged"] and res["rms"] < 3e-5, f"DTMB 5415 Fn={fn} active-set failed to converge: {res['rms']:.2e}"
        assert n_wet > 0 and n_ok == n_wet, f"DTMB 5415 WLS failure: {n_ok}/{n_wet}"
        assert 0.5 * cr_efd < cw_auto < 1.35 * cr_efd, f"DTMB 5415 Fn={fn} Cw={cw_auto:.3f} out of physical range vs Cr={cr_efd:.2f}"
        rows_dt.append({"Fn": fn, "Ct_pred_e3": ct_free, "Ct_efd_e3": ct_efd, "Cw_auto_e3": cw_auto})
    print("  -> Test 6.6 PASSED")
    return {"vol_m3": float(hyd[6]), "vol_ref_m3": V_ref, "points": rows_dt}


def test_6_7_npl4b_transom(lib: ctypes.CDLL):
    print("\n=== Test 6.7: Southampton NPL 4b Transom-Stern Hull (Molland 1994, L=1.60m, Built-in Offsets) ===")
    import json
    import bake_reference_bricks as brb
    from hull_sdf_baker import OffsetHull, bake_two_level_brick

    with open(os.path.join(ROOT, "validation", "literature", "literature_validation.json"), encoding="utf-8") as f:
        cr_tbl = {p["Fn"]: p["mono"] for p in json.load(f)["npl_4b_molland_1994"]["cr_e3_table"]}
    with open(os.path.join(ROOT, "validation", "literature", "southampton_npl_r71.json"), encoding="utf-8") as f:
        npl_r71 = {
            round(r["Fn"], 2): r
            for r in json.load(f)["records"]
            if r["model"] == "4b" and r["config"] == "mono"
        }

    hull_ref, info = brb.hull_npl4b()
    L = info["L_m"]
    xs = np.asarray(hull_ref.xs, dtype=np.float64)
    zs = np.asarray(hull_ref.zs, dtype=np.float64)
    hb = np.asarray(hull_ref.hb, dtype=np.float64)
    x_mid = 0.5 * (xs[0] + xs[-1])
    xs_hw = (x_mid - xs)[::-1].copy()
    hb_hw = hb[::-1, :].copy()
    hull = OffsetHull(xs_hw, zs, hb_hw)
    tris = make_offset_hull_tris(xs_hw, zs, hb_hw, stride_x=1, stride_z=1)
    n_tr = int(np.sum(tris[:, 12].view(np.int32) == 2))
    brick = bake_two_level_brick(hull, h=0.005, coarse_factor=2)
    A_wp, _, I_L = compute_waterplane_props(xs_hw, zs, hb_hw)
    x, y, sig, h_d, nu_sp = build_scaled_isotropic_grid(L, delta_over_L=0.02)

    sol0 = MetalSurfaceSteadySolver(lib, x, y, sig, h_d, nu_sp, brick, tris, U=1.0, use_surface_forces=True)
    z0 = np.zeros(sol0.NF)
    sol0.eval_and_precond(z0, z0, do_forces=True, do_precond=False)
    V0, S0, Atr0, Ttr0 = float(sol0.last_hyd[6]), float(sol0.last_hyd[7]), float(sol0.last_hyd[9]), float(sol0.last_hyd[10])
    LCB0 = float(-sol0.last_hyd[4] / max(sol0.last_hyd[2], 1e-12))
    sol0.close()
    v_err_pct = (V0 - info["volume_ref_m3"]) / info["volume_ref_m3"] * 100.0
    B_n = L / 9.0
    T_n = B_n / 2.0
    k1_n = ittc78_form_factor_1pk(L, B_n, T_n, V0, n_hulls=1)
    print(f"  NPL 4b: tris={len(tris)} (transom={n_tr}), V={V0:.5f} m^3 (ref {info['volume_ref_m3']:.5f}, err={v_err_pct:+.2f}%), "
          f"S0={S0:.4f} m^2, A_tr={Atr0*1e4:.2f} cm^2, T_tr={Ttr0*1e3:.1f} mm, 1+k={k1_n:.3f}")
    assert abs(v_err_pct) < 1.0 and Atr0 > 3e-3 and Ttr0 > 0.03

    print(f"  [Part A: Captive wet-stagnation vs auto transom BC]")
    print(f"  {'Fn':>4s} {'Fr_T':>4s} {'dry':>4s} {'EFD_Cr':>6s} | {'CC_Cw':>6s} {'SW_wet':>7s} {'SW_auto':>7s} | {'conv':>5s} {'it':>3s} {'rms':>8s} {'WLS':>9s}")
    cws_auto = []
    for fn in (0.25, 0.30, 0.35, 0.40, 0.45):
        U = fn * math.sqrt(GRAV * L)
        fr_t = U / math.sqrt(GRAV * Ttr0)
        q_dyn = 0.5 * RHO * U * U * S0

        sol_w = MetalSurfaceSteadySolver(lib, x, y, sig, h_d, nu_sp, brick, tris, U=U, use_surface_forces=True)
        solve_steady_active_set_anderson(sol_w, free_heave_pitch=False, transom_mode="wet", maxiter_inner=35)
        cw_wet = (-sol_w.last_surf_forces[0] / q_dyn) * 1e3
        sol_w.close()

        sol = MetalSurfaceSteadySolver(lib, x, y, sig, h_d, nu_sp, brick, tris, U=U, use_surface_forces=True)
        res = solve_steady_active_set_anderson(sol, free_heave_pitch=False, transom_mode="auto", maxiter_inner=35)
        cw_cc = (-sol.last_cut_forces[0] / q_dyn) * 1e3
        cw_auto = (-sol.last_surf_forces[0] / q_dyn) * 1e3
        n_wet, n_ok = int(sol.last_wls_stats[0]), int(sol.last_wls_stats[1])
        sol.close()
        cws_auto.append(cw_auto)

        print(f"  {fn:4.2f} {fr_t:4.2f} {res['dry_frac']:4.2f} {cr_tbl[fn]:6.2f} | {cw_cc:+6.2f} {cw_wet:+7.2f} {cw_auto:+7.2f} | "
              f"{str(res['converged']):>5s} {res['iters']:3d} {res['rms']:8.2e} {n_ok:4d}/{n_wet:<4d}")
        assert res["converged"] and res["rms"] < 3e-5, f"NPL 4b Fn={fn} did not converge: {res['rms']:.2e}"
        assert cw_wet < 0.0 and cw_auto > 0.5, f"Expected transom BC to eliminate thrust at Fn={fn}: wet={cw_wet:.2f}, auto={cw_auto:.2f}"
        assert n_wet > 0 and n_ok >= 0.98 * n_wet
    assert cws_auto[0] < cws_auto[2] < cws_auto[3], f"Expected wave-drag rise Fn=0.25..0.40: {cws_auto[:4]}"

    # Part B: Free 2-DOF wet -> transitional -> dry transom total resistance sweep (Fn = 0.20..0.80)
    print(f"\n  [Part B: Free 2-DOF wet -> transitional -> dry total resistance vs Molland 1994 R71 EFD]")
    free_rows = []
    nu_15c = 1.139e-6
    for fn in (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.80):
        U = fn * math.sqrt(GRAV * L)
        x_s, y_s, sig_s, h_s, nu_s = build_scaled_isotropic_grid(L, delta_over_L=0.02, fn=fn)
        upw = max(1.0, (fn / 0.45) ** 2)
        use_cr = 0 if fn >= 0.65 else 1
        sol = MetalSurfaceSteadySolver(
            lib, x_s, y_s, sig_s, h_s, nu_s, brick, tris, U=U,
            xG0=(LCB0, 0.0, 0.0), pivot=(LCB0, 0.0, 0.0),
            upwind=upw, max_it=200, use_cross=use_cr, use_surface_forces=True,
        )
        res_f = solve_steady_active_set_anderson(
            sol, free_heave_pitch=True, mass=RHO * V0, A_wp=A_wp, I_L=I_L,
            transom_mode="auto", max_outer=4, maxiter_inner=40 if fn >= 0.75 else 35,
            mixing=0.45 if fn >= 0.65 else 0.50,
        )
        q_s = 0.5 * RHO * U * U * S0
        cw_tr = (-sol.last_surf_forces[0] / q_s) * 1e3
        cf_e3 = (0.075 / (math.log10(U * L / nu_15c) - 2.0) ** 2) * 1e3
        ct_pred = cw_tr + k1_n * cf_e3
        if fn in npl_r71:
            ct_efd = float(npl_r71[fn]["CT_e3"])
            tr_efd = float(npl_r71[fn]["trim_deg"])
        else:
            ct_efd = float(cr_tbl[fn] + cf_e3)
            tr_efd = None
        tr_pred = -math.degrees(res_f["pitch"])
        rel_err = (ct_pred - ct_efd) / ct_efd
        sol.close()
        tr_str = f"{tr_efd:+5.2f}" if tr_efd is not None else "  n/a"
        print(f"    Fn={fn:.2f} (dry={res_f['dry_frac']:.2f}, conv={str(res_f['converged']):5s}): "
              f"Cw+tr={cw_tr:5.2f} Ct={ct_pred:5.2f} vs EFD {ct_efd:5.2f} ({rel_err:+.1%}) | trim={tr_pred:+5.2f} (EFD {tr_str})")
        assert res_f["converged"], f"NPL 4b Fn={fn} free 2-DOF did not converge: rms={res_f['rms']:.2e}"
        assert abs(rel_err) < 0.15, f"NPL 4b Fn={fn} Ct error {rel_err:+.1%} exceeded 15%"
        free_rows.append({
            "Fn": fn,
            "dry_frac": float(res_f["dry_frac"]),
            "Cw_tr_e3": float(cw_tr),
            "Ct_pred_e3": float(ct_pred),
            "Ct_efd_e3": float(ct_efd),
            "trim_pred_deg": float(tr_pred),
            "trim_efd_deg": tr_efd,
            "converged": bool(res_f["converged"]),
        })
    print("  -> Test 6.7 PASSED")
    return {"vol_m3": V0, "vol_ref_m3": float(info["volume_ref_m3"]), "free_2dof": free_rows}


def test_6_8_kcs_cad(lib: ctypes.CDLL, full: bool = False):
    print("\n=== Test 6.8: KCS Tokyo 2015 Real CAD Hull (Lpp=7.2786m, Bulbous Bow + Cruiser Stern) ===")
    import json
    import bake_cad_bricks as bcb
    from hull_sdf_baker import OffsetHull, bake_two_level_brick

    with open(os.path.join(ROOT, "validation", "literature", "literature_validation.json"), encoding="utf-8") as f:
        kcs_lit = json.load(f)["cad_hull_benchmarks"]["kcs_tokyo_2015"]
    pts_all = [p for p in kcs_lit["points"] if p["Fn"] >= 0.19]
    pts = pts_all if full else [p for p in pts_all if p["Fn"] in (0.227, 0.260, 0.282)]

    spec = bcb.HULLS["kcs"]
    cad_path, _ = bcb.fetch_cad("kcs", spec)
    T_body = bcb.to_body_frame(bcb.tessellate(cad_path, spec["sew_tol"], spec["deflection"]), spec)
    h_tbl = 0.020
    x_lo, x_hi = float(T_body[..., 0].min()), float(T_body[..., 0].max())
    z_lo, z_hi = float(T_body[..., 2].min()), float(T_body[..., 2].max())
    xs = np.linspace(x_lo, x_hi, max(16, int(round((x_hi - x_lo) / h_tbl))) + 1)
    zs = np.linspace(z_lo, z_hi, max(16, int(round((z_hi - z_lo) / h_tbl))) + 1)
    hb, n_holes = bcb.fill_holes(bcb.sample_half_breadth(T_body, xs, zs))
    Lpp = spec["ref"]["lpp_m"]
    x_mid = 0.5 * (xs[0] + xs[-1])
    xs_hw = (x_mid - xs)[::-1].copy()
    hb_hw = hb[::-1, :].copy()
    hull = OffsetHull(xs_hw, zs, hb_hw)
    # KCS has a cruiser stern with a vertical flat transom (n_x = -1) above calm water; tighten
    # transom_nx_thresh to -0.85 so only the true flat transom is tagged (excluding sloped sternpost faces).
    tris = make_offset_hull_tris(xs_hw, zs, hb_hw, stride_x=4, stride_z=2, tag_transom=True, transom_nx_thresh=-0.85)
    brick = bake_two_level_brick(hull, h=0.030, coarse_factor=4)
    A_wp, _, I_L = compute_waterplane_props(xs_hw, zs, hb_hw)

    # Free heave + pitch sinkage/trim on 0.02*Lpp grid across speeds
    x_c, y_c, sig_c, h_c, nu_c = build_scaled_isotropic_grid(Lpp, delta_over_L=0.02)
    sol0 = MetalSurfaceSteadySolver(lib, x_c, y_c, sig_c, h_c, nu_c, brick, tris, U=1.0, use_surface_forces=True)
    z0 = np.zeros(sol0.NF)
    sol0.eval_and_precond(z0, z0, do_forces=True, do_precond=False)
    V0, S0 = float(sol0.last_hyd[6]), float(sol0.last_hyd[7])
    LCB = float(-sol0.last_hyd[4] / max(sol0.last_hyd[2], 1e-12))
    sol0.close()
    mass = RHO * V0
    V_ref, S_ref = kcs_lit["volume_m3"], kcs_lit["wetted_surface_m2"]
    print(f"  KCS Hydrostatics: V={V0:.4f} m^3 (T2015 {V_ref:.4f}, err={(V0-V_ref)/V_ref*100:+.2f}%), "
          f"S={S0:.4f} m^2 (T2015 {S_ref:.4f}), holes={n_holes}, tris={len(tris)}")
    assert abs(V0 - V_ref) / V_ref < 0.05

    print("  Free heave + pitch sinkage & trim (0.02*Lpp grid, HullWave +pitch = bow-down, T2015 -trim = bow-down):")
    sinkages = []
    for row in pts:
        fn = row["Fn"]
        U = fn * math.sqrt(GRAV * Lpp)
        sol_f = MetalSurfaceSteadySolver(
            lib, x_c, y_c, sig_c, h_c, nu_c, brick, tris, U=U,
            xG0=(LCB, 0.0, 0.0), pivot=(LCB, 0.0, 0.0), use_surface_forces=True,
        )
        res_f = solve_steady_active_set_anderson(
            sol_f, free_heave_pitch=True, mass=mass, A_wp=A_wp, I_L=I_L,
            transom_mode="auto", maxiter_inner=35, mixing=0.5,
        )
        sol_f.close()
        z_cm = res_f["z"] * 1e2
        trim_bow_up = -math.degrees(res_f["pitch"])
        sinkages.append(z_cm)
        print(f"    Fn={fn:.3f}: sinkage={z_cm:+.2f} cm (EFD {row['sinkage_cm']:+.2f} cm), "
              f"trim={trim_bow_up:+.3f} deg (EFD {row['trim_deg']:+.3f} deg) | conv={res_f['converged']} rms={res_f['rms']:.2e}")
        assert res_f["converged"] and z_cm < 0.0 and trim_bow_up < 0.0
    assert sinkages[0] > sinkages[-1], f"Expected deeper squat at higher speed: {sinkages}"

    # Fine-grid (0.01*Lpp, 905k nodes) wave resistance check at design (0.260) and hump (0.282) speeds
    x_f, y_f, sig_f, h_f, nu_f = build_scaled_isotropic_grid(Lpp, delta_over_L=0.01)
    print(f"  Fine-grid wave resistance ({len(x_f)}x{len(y_f)}x{len(sig_f)} = {len(x_f)*len(y_f)*len(sig_f)//1000}k nodes, 0.01*Lpp):")
    nu_water = 1.004e-6
    cws_fine = {}
    for row in [p for p in pts_all if p["Fn"] in (0.260, 0.282)]:
        fn = row["Fn"]
        U = fn * math.sqrt(GRAV * Lpp)
        Re = U * Lpp / nu_water
        cr_efd = row["Ct_efd_e3"] - 0.075 / (math.log10(Re) - 2.0) ** 2 * 1e3
        q_dyn = 0.5 * RHO * U * U * S_ref
        sol = MetalSurfaceSteadySolver(lib, x_f, y_f, sig_f, h_f, nu_f, brick, tris, U=U, use_surface_forces=True)
        res = solve_steady_active_set_anderson(sol, free_heave_pitch=False, transom_mode="auto", maxiter_inner=35, mixing=0.5)
        cw_cc = (-sol.last_cut_forces[0] / q_dyn) * 1e3
        cw_sw = (-sol.last_surf_forces[0] / q_dyn) * 1e3
        n_wet, n_ok = int(sol.last_wls_stats[0]), int(sol.last_wls_stats[1])
        sol.close()
        cws_fine[fn] = cw_sw
        print(f"    Fn={fn:.3f} (EFD Cr~{cr_efd:.2f}): CC={cw_cc:+.3f} | SW={cw_sw:+.3f} | "
              f"conv={res['converged']} rms={res['rms']:.2e} WLS={n_ok}/{n_wet} ({res['wall_s']:.1f}s)")
        assert res["converged"] and n_wet > 0 and n_ok == n_wet and cw_sw > 0.0
    assert cws_fine[0.282] > cws_fine[0.260] + 0.4, f"Expected steep hump rise 0.260->0.282: {cws_fine}"
    print("  -> Test 6.8 PASSED")


def main():
    ap = argparse.ArgumentParser(description="Milestone 6 Surface Quadrature + Harmonic WLS Validation")
    ap.add_argument("--full", action="store_true", help="Run all 6 Kajitani speeds + 3 Wigley IV RAO wavelengths + all KCS speeds")
    ap.add_argument("--cad", action="store_true", help="Run DTMB 5415 & KCS real CAD benchmarks (requires cached IGES + DRAWEXE)")
    ap.add_argument("--tests", default="1,2,3,4,5,7", help="Comma-separated test numbers to run (e.g. 1,4,6,7,8)")
    ap.add_argument("--build-dir", default="/tmp/hw_surface_metal_build")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    lam_bin = find_lam_bin(ROOT)
    lib = build_metal_surface_lib(lam_bin, args.build_dir)
    sel = set(args.tests.split(","))
    out = {}

    if "1" in sel:
        out["test_6_1_hydrostatics"] = test_6_1_clipping_hydrostatics(lib)
    if "2" in sel:
        out["test_6_2_wls"] = test_6_2_harmonic_wls_exactness(lib)
    if "3" in sel:
        out["test_6_3_sphere_added_mass"] = test_6_3_sphere_added_mass_and_release(lib)
    if "4" in sel:
        out["test_6_4_wigley_kajitani"] = test_6_4_wigley_steady_kajitani(lib, full=args.full)
    if "5" in sel:
        out["test_6_5_wigley_iv_raos"] = test_6_5_wigley_iv_seakeeping_raos(lib, full=args.full)
    if args.cad or "6" in sel:
        out["test_6_6_dtmb5415"] = test_6_6_dtmb5415_cad(lib)
    if "7" in sel:
        out["test_6_7_npl4b"] = test_6_7_npl4b_transom(lib)
    if args.cad or "8" in sel:
        test_6_8_kcs_cad(lib, full=args.full)
    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"\nWrote {args.json_out}")
    print("\nALL MILESTONE 6 SURFACE + WLS VALIDATION TESTS PASSED!")


if __name__ == "__main__":
    main()
