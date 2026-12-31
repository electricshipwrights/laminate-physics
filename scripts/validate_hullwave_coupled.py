#!/usr/bin/env python3
"""
Milestone 3 Validation & Seakeeping Benchmark Suite for Cut-Cell 6-DOF Coupled RK4 (`lam_hullwave`).

Compiles all 10 F32 Apple Metal GPU kernels from `hullwave.lay`, `hullwave_rk4.lay`, and
`hullwave_coupled.lay` into a single persistent in-process Metal shared library
(`libhw_coupled_metal.dylib`) implementing HullWave Algorithm 10.1 100% GPU-resident with
zero WLS ghost fits, zero triangle meshes, and zero sparse LU.

Validation tests:
  - Test 3.1: Coupled release of submerged sphere (M/rho*V = 1.5 and 0.2, implicit added mass)
  - Test 3.2: Moving & rotating sphere acceleration potential psi = psi_0 + sum a_j psi_j
  - Test 3.3: Incident Airy wave hull fade-in transparency (transparent vs opaque scattering)
  - Test 3.4: Prescribed heave oscillation (exact constraint force Q_3 + wave radiation)
  - Test 3.5: Free heave+pitch calm-water Wigley forward speed (Fn = 0.30, sinkage/trim/drag)
  - Test 3.6: Wigley IV (L=3m, Fr=0.20, free heave+pitch) head-wave seakeeping RAOs (lambda/L = 1.00, 1.25, 1.50)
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
from sdf_brick_py import build_two_level_brick_py
from validate_hullwave_m1 import (
    A_RAD,
    H_DEPTH,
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
    airy_target,
    build_hstencil,
    build_hullwave_wigley_grid,
    build_wsig,
    relaxation_coeff,
)

DOF_FREE = 0
DOF_FIXED = 1
DOF_PRESCRIBED = 2


DRIVER_COUPLED_M = r"""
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
extern int k_fs_init(void*);
extern int k_fs_run(void*, void*, const int32_t*, void**, const double*, double*);
extern int k_frc_init(void*);
extern int k_frc_run(void*, void*, const int32_t*, void**, const double*, double*);
extern int k_mrhs_init(void*);
extern int k_mrhs_run(void*, void*, const int32_t*, void**, const double*, double*);
extern int k_wrhs_init(void*);
extern int k_wrhs_run(void*, void*, const int32_t*, void**, const double*, double*);
extern int k_p0rhs_init(void*);
extern int k_p0rhs_run(void*, void*, const int32_t*, void**, const double*, double*);
extern int k_mw_init(void*);
extern int k_mw_run(void*, void*, const int32_t*, void**, const double*, double*);

static id<MTLDevice> g_dev = nil;
static id<MTLCommandQueue> g_queue = nil;
static int g_inited = 0;

int hw_coupled_init(void) {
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
        if ((rc = k_fs_init(dp)))    return 500 + rc;
        if ((rc = k_frc_init(dp)))   return 600 + rc;
        if ((rc = k_mrhs_init(dp)))  return 700 + rc;
        if ((rc = k_wrhs_init(dp)))  return 800 + rc;
        if ((rc = k_p0rhs_init(dp))) return 900 + rc;
        if ((rc = k_mw_init(dp)))    return 1000 + rc;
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

// Quaternion helpers (Hamilton convention q = (w, x, y, z))
static void quat_mul(const double p[4], const double q[4], double out[4]) {
    out[0] = p[0]*q[0] - p[1]*q[1] - p[2]*q[2] - p[3]*q[3];
    out[1] = p[0]*q[1] + p[1]*q[0] + p[2]*q[3] - p[3]*q[2];
    out[2] = p[0]*q[2] - p[1]*q[3] + p[2]*q[0] + p[3]*q[1];
    out[3] = p[0]*q[3] + p[1]*q[2] - p[2]*q[1] + p[3]*q[0];
}

static void quat_normalize(double q[4]) {
    double n = sqrt(q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3]);
    if (n > 1e-24) { q[0] /= n; q[1] /= n; q[2] /= n; q[3] /= n; }
    else { q[0] = 1.0; q[1] = q[2] = q[3] = 0.0; }
}

static void quat_rotmat(const double q[4], double R[9]) {
    double w = q[0], x = q[1], y = q[2], z = q[3];
    R[0] = 1.0 - 2.0*(y*y + z*z); R[1] = 2.0*(x*y - w*z);       R[2] = 2.0*(x*z + w*y);
    R[3] = 2.0*(x*y + w*z);       R[4] = 1.0 - 2.0*(x*x + z*z); R[5] = 2.0*(y*z - w*x);
    R[6] = 2.0*(x*z - w*y);       R[7] = 2.0*(y*z + w*x);       R[8] = 1.0 - 2.0*(x*x + y*y);
}

static void quat_deriv(const double q[4], const double w[3], double dq[4]) {
    double wq[4] = {0.0, w[0], w[1], w[2]};
    quat_mul(wq, q, dq);
    for (int i = 0; i < 4; i++) dq[i] *= 0.5;
}

static void quat_from_rotvec(const double th[3], double out[4]) {
    double a = sqrt(th[0]*th[0] + th[1]*th[1] + th[2]*th[2]);
    if (a < 1e-24) { out[0] = 1.0; out[1] = out[2] = out[3] = 0.0; return; }
    double s = sin(0.5 * a) / a;
    out[0] = cos(0.5 * a);
    out[1] = s * th[0];
    out[2] = s * th[1];
    out[3] = s * th[2];
}

// Dense partial-pivoting linear solve A*x = b (n <= 6)
static void solve_small_linear(int n, double A[36], double b[6], double x[6]) {
    double M[6][7];
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) M[i][j] = A[i * n + j];
        M[i][n] = b[i];
    }
    for (int k = 0; k < n; k++) {
        int piv = k;
        double mx = fabs(M[k][k]);
        for (int i = k + 1; i < n; i++) {
            if (fabs(M[i][k]) > mx) { mx = fabs(M[i][k]); piv = i; }
        }
        if (piv != k) {
            for (int j = k; j <= n; j++) { double tmp = M[k][j]; M[k][j] = M[piv][j]; M[piv][j] = tmp; }
        }
        double d = M[k][k];
        if (fabs(d) < 1e-30) d = 1e-30;
        for (int i = k + 1; i < n; i++) {
            double f = M[i][k] / d;
            for (int j = k + 1; j <= n; j++) M[i][j] -= f * M[k][j];
        }
    }
    for (int i = n - 1; i >= 0; i--) {
        double s = M[i][n];
        for (int j = i + 1; j < n; j++) s -= M[i][j] * x[j];
        x[i] = s / (fabs(M[i][i]) > 1e-30 ? M[i][i] : 1e-30);
    }
}

typedef struct {
    double xG[3];
    double q[4];
    double vG[3];
    double omega[3];
} BodyState64;

static double smooth_fade(double s) {
    if (s <= 0.0) return 0.0;
    if (s >= 1.0) return 1.0;
    return 0.5 * (1.0 - cos(M_PI * s));
}

typedef struct {
    int32_t Nx, Ny, Nz, N, NF;
    int32_t N1, N2, N3, N4;
    int32_t d1[3], d2[3], d3[3], d4[3];
    int32_t P, S, C;
    double h, grav, rho, upwind, rtol;
    int32_t max_it, use_cross, has_hull;
    double brick_meta[35];
    double wsig[5];

    // Rigid body parameters
    double mass;
    double Ib[9];          // 3x3 row-major in body frame
    double pivot[3];       // body-frame CG offset inside SDF brick
    int32_t dof_mode[6];   // 0=FREE, 1=FIXED, 2=PRESCRIBED
    double presc_amp[6];   // sinusoidal prescribed motion d_j(t) = amp*sin(freq*t + phase)
    double presc_freq[6];
    double presc_phase[6];
    double ext_k[6];       // optional linear restoring springs (world frame around x0)
    double ext_c[6];       // optional linear dampers
    BodyState64 x0;
    BodyState64 state;

    // Incident Airy wave parameters
    double wave_amp, wave_k, wave_omega, wave_beta, wave_phase;
    double t_wave, fade_dur;

    // Metal buffers
    id<MTLBuffer> bx, by, bsig, bgrid_shape;
    id<MTLBuffer> bpool, bslots, bcoarse;
    id<MTLBuffer> bsx_idx, bsx_d1, bsx_d4, bsy_idx, bsy_d1, bsy_d4;
    id<MTLBuffer> bnu, betaT, bphiT;
    id<MTLBuffer> bcs1, bcs2, bcs3, bcs4;
    id<MTLBuffer> beta, bphiS, bwp;
    id<MTLBuffer> bcut, bop, bmg0, bmg1, bmg2, bmg3, bmg4;
    id<MTLBuffer> brhs, bsol_tmp, bphi, bpsi0, bpsi[6];
    id<MTLBuffer> bfs_out;

    // RK4 staging buffers
    float *eta0, *phiS0, *k_eta[4], *k_phiS[4];

    // Last stage-1 report
    double last_F0[6];
    double last_Ftot[6];
    double last_A[36];     // 6x6 row-major
    double last_a[6];
    double last_Q[6];
    double last_breakdown[10]; // HwForceBreakdown from F0 evaluation

    // Timing accumulators
    double t_asm_ms, t_mg_ms, t_sol_ms, t_fs_ms, t_frc_ms;
    int32_t n_stages, n_noconverge, n_solves;
} HwCoupledCtx;

static void update_airy_target(HwCoupledCtx* c, double t, double s_frame) {
    float* eT = (float*)[c->betaT contents];
    float* pT = (float*)[c->bphiT contents];
    if (c->wave_amp <= 0.0 || t < c->t_wave) {
        memset(eT, 0, (size_t)c->NF * 4u);
        memset(pT, 0, (size_t)c->NF * 4u);
        return;
    }
    const float* xg = (const float*)[c->bx contents];
    const float* yg = (const float*)[c->by contents];
    double A = c->wave_amp, k = c->wave_k, w0 = c->wave_omega;
    double cb = cos(c->wave_beta), sb = sin(c->wave_beta);
    double kx = k * cb, ky = k * sb;
    double e2kh = exp(-2.0 * k * c->h);
    double inv_den = 1.0 / (1.0 + e2kh);
    double gA_w = c->grav * A / w0;
    for (int32_t ix = 0; ix < c->Nx; ix++) {
        double x = (double)xg[ix];
        for (int32_t iy = 0; iy < c->Ny; iy++) {
            double y = (double)yg[iy];
            double th = kx * (x + s_frame) + ky * y - w0 * t + c->wave_phase;
            double eta = A * cos(th);
            double cosh_r = exp(k * eta) * (1.0 + exp(-2.0 * k * (eta + c->h))) * inv_den;
            int32_t ij = ix * c->Ny + iy;
            eT[ij] = (float)eta;
            pT[ij] = (float)(gA_w * cosh_r * sin(th));
        }
    }
}

static double wave_transparency(const HwCoupledCtx* c, double t) {
    if (c->wave_amp <= 0.0 || t < c->t_wave || c->fade_dur <= 0.0) return 0.0;
    return 1.0 - smooth_fade((t - c->t_wave) / c->fade_dur);
}

static int is_held(const HwCoupledCtx* c, double t) {
    return (c->wave_amp > 0.0 && c->fade_dur > 0.0 && t >= c->t_wave && t < c->t_wave + c->fade_dur);
}

static void apply_known_dofs(const HwCoupledCtx* c, const BodyState64* in_s, double t, BodyState64* out_s, double ak[6]) {
    *out_s = *in_s;
    for (int j = 0; j < 6; j++) ak[j] = 0.0;
    double d_presc[6] = {0}, v_presc[6] = {0}, a_presc[6] = {0};
    for (int j = 0; j < 6; j++) {
        if (c->dof_mode[j] == 2) {
            double A = c->presc_amp[j], w = c->presc_freq[j], ph = c->presc_phase[j];
            double s = sin(w * t + ph), co = cos(w * t + ph);
            d_presc[j] = A * s;
            v_presc[j] = A * w * co;
            a_presc[j] = -A * w * w * s;
        }
    }
    for (int i = 0; i < 3; i++) {
        if (c->dof_mode[i] == 1) {
            out_s->xG[i] = c->x0.xG[i];
            out_s->vG[i] = 0.0;
        } else if (c->dof_mode[i] == 2) {
            out_s->xG[i] = c->x0.xG[i] + d_presc[i];
            out_s->vG[i] = v_presc[i];
            ak[i] = a_presc[i];
        }
    }
    int any_rot_free = 0;
    for (int i = 0; i < 3; i++) {
        int m = c->dof_mode[i + 3];
        if (m == 0) any_rot_free = 1;
        else if (m == 1) out_s->omega[i] = 0.0;
        else if (m == 2) { out_s->omega[i] = v_presc[i + 3]; ak[i + 3] = a_presc[i + 3]; }
    }
    if (!any_rot_free) {
        double th[3] = {
            c->dof_mode[3] == 2 ? d_presc[3] : 0.0,
            c->dof_mode[4] == 2 ? d_presc[4] : 0.0,
            c->dof_mode[5] == 2 ? d_presc[5] : 0.0
        };
        double dq[4];
        quat_from_rotvec(th, dq);
        quat_mul(dq, c->x0.q, out_s->q);
        quat_normalize(out_s->q);
    }
}

static void solve_motion_6dof(
    const HwCoupledCtx* c, const BodyState64* s, const double A[36], const double F0[6],
    double Udot, const double ak[6], int held, double a_out[6], double Q_out[6]
) {
    double R[9];
    quat_rotmat(s->q, R);
    // I_G = R * Ib * R^T
    double RI[9] = {0}, IG[9] = {0};
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            for (int k = 0; k < 3; k++) RI[i*3 + j] += R[i*3 + k] * c->Ib[k*3 + j];
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            for (int k = 0; k < 3; k++) IG[i*3 + j] += RI[i*3 + k] * R[j*3 + k];

    double S[36] = {0};
    for (int i = 0; i < 36; i++) S[i] = A[i];
    S[0] += c->mass; S[7] += c->mass; S[14] += c->mass;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) S[(i+3)*6 + (j+3)] += IG[i*3 + j];

    // b = [M*Udot, 0, 0, omega x (IG * omega)]
    double Iw[3] = {0};
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) Iw[i] += IG[i*3 + j] * s->omega[j];
    double b[6] = {
        c->mass * Udot, 0.0, 0.0,
        s->omega[1]*Iw[2] - s->omega[2]*Iw[1],
        s->omega[2]*Iw[0] - s->omega[0]*Iw[2],
        s->omega[0]*Iw[1] - s->omega[1]*Iw[0]
    };

    // External restoring spring/damper (world frame) + gravity
    double r[6];
    double disp[6] = {
        s->xG[0] - c->x0.xG[0], s->xG[1] - c->x0.xG[1], s->xG[2] - c->x0.xG[2],
        0.0, 0.0, 0.0
    };
    double vel6[6] = { s->vG[0], s->vG[1], s->vG[2], s->omega[0], s->omega[1], s->omega[2] };
    for (int i = 0; i < 6; i++) {
        double fg = (i == 2) ? (-c->mass * c->grav) : 0.0;
        double fe = -c->ext_k[i] * disp[i] - c->ext_c[i] * vel6[i];
        r[i] = F0[i] + fg + fe - b[i];
    }

    int fr[6], kn[6], nfr = 0, nkn = 0;
    for (int j = 0; j < 6; j++) {
        if (c->dof_mode[j] == 0) fr[nfr++] = j;
        else kn[nkn++] = j;
    }

    for (int j = 0; j < 6; j++) a_out[j] = 0.0;
    for (int idx = 0; idx < nkn; idx++) {
        int j = kn[idx];
        a_out[j] = (c->dof_mode[j] == 2) ? ak[j] : 0.0;
    }

    if (nfr > 0 && !held) {
        double Sff[36], rhs[6], af[6];
        for (int i = 0; i < nfr; i++) {
            rhs[i] = r[fr[i]];
            for (int k = 0; k < nkn; k++) rhs[i] -= S[fr[i]*6 + kn[k]] * a_out[kn[k]];
            for (int j = 0; j < nfr; j++) Sff[i*nfr + j] = S[fr[i]*6 + fr[j]];
        }
        solve_small_linear(nfr, Sff, rhs, af);
        for (int i = 0; i < nfr; i++) a_out[fr[i]] = af[i];
    }

    for (int j = 0; j < 6; j++) Q_out[j] = 0.0;
    for (int idx = 0; idx < nkn; idx++) {
        int i = kn[idx];
        double sa = 0.0;
        for (int j = 0; j < 6; j++) sa += S[i*6 + j] * a_out[j];
        Q_out[i] = sa - r[i];
    }
}

static int run_pcg_solve(HwCoupledCtx* c, id<MTLBuffer> b_rhs, id<MTLBuffer> b_sol) {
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

void* hw_csim_create(
    int32_t Nx, int32_t Ny, int32_t Nz,
    const float* x, const float* y, const float* sig,
    const int32_t* sx_idx, const float* sx_d1, const float* sx_d4,
    const int32_t* sy_idx, const float* sy_d1, const float* sy_d4,
    const double* wsig,
    const float* nu,
    int32_t P, const float* pool,
    int32_t S, const int32_t* slots,
    int32_t C, const float* coarse,
    const double* brick_meta,
    double h, double grav, double rho, double upwind, double rtol,
    int32_t max_it, int32_t use_cross, int32_t has_hull,
    double mass, const double* Ib, const double* pivot, const int32_t* dof_mode,
    const double* xG0, const double* q0
) {
    if (!g_inited && hw_coupled_init() != 0) return NULL;
    HwCoupledCtx* c = (HwCoupledCtx*)calloc(1, sizeof(HwCoupledCtx));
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
    memcpy(c->wsig, wsig, 5 * sizeof(double));

    c->mass = mass;
    memcpy(c->Ib, Ib, 9 * sizeof(double));
    memcpy(c->pivot, pivot, 3 * sizeof(double));
    memcpy(c->dof_mode, dof_mode, 6 * sizeof(int32_t));
    memcpy(c->x0.xG, xG0, 3 * sizeof(double));
    memcpy(c->x0.q, q0, 4 * sizeof(double));
    quat_normalize(c->x0.q);
    c->state = c->x0;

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

    c->eta0 = (float*)calloc((size_t)c->NF, 4u);
    c->phiS0 = (float*)calloc((size_t)c->NF, 4u);
    for (int s = 0; s < 4; s++) {
        c->k_eta[s] = (float*)calloc((size_t)c->NF, 4u);
        c->k_phiS[s] = (float*)calloc((size_t)c->NF, 4u);
    }
    return (void*)c;
}

void hw_csim_destroy(void* ptr) {
    if (!ptr) return;
    HwCoupledCtx* c = (HwCoupledCtx*)ptr;
    free(c->eta0); free(c->phiS0);
    for (int s = 0; s < 4; s++) { free(c->k_eta[s]); free(c->k_phiS[s]); }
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
    c->bfs_out = nil;
    free(c);
}

void hw_csim_set_wave(void* ptr, double amp, double k, double omega, double beta, double phase, double t_wave, double fade_dur) {
    HwCoupledCtx* c = (HwCoupledCtx*)ptr;
    c->wave_amp = amp; c->wave_k = k; c->wave_omega = omega;
    c->wave_beta = beta; c->wave_phase = phase;
    c->t_wave = t_wave; c->fade_dur = fade_dur;
}

void hw_csim_set_prescribed(void* ptr, const double* amp, const double* freq, const double* phase) {
    HwCoupledCtx* c = (HwCoupledCtx*)ptr;
    memcpy(c->presc_amp, amp, 6 * sizeof(double));
    memcpy(c->presc_freq, freq, 6 * sizeof(double));
    memcpy(c->presc_phase, phase, 6 * sizeof(double));
}

void hw_csim_set_external(void* ptr, const double* k_spr, const double* c_dmp) {
    HwCoupledCtx* c = (HwCoupledCtx*)ptr;
    memcpy(c->ext_k, k_spr, 6 * sizeof(double));
    memcpy(c->ext_c, c_dmp, 6 * sizeof(double));
}

void hw_csim_set_state(void* ptr, const float* eta, const float* phiS, const double* xG, const double* q, const double* vG, const double* omega) {
    HwCoupledCtx* c = (HwCoupledCtx*)ptr;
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
}

void hw_csim_superpose_wave(void* ptr, double t, double s_frame) {
    HwCoupledCtx* c = (HwCoupledCtx*)ptr;
    if (c->wave_amp <= 0.0) return;
    update_airy_target(c, t, s_frame);
    float* eta = (float*)[c->beta contents];
    float* phiS = (float*)[c->bphiS contents];
    const float* eT = (const float*)[c->betaT contents];
    const float* pT = (const float*)[c->bphiT contents];
    for (int32_t i = 0; i < c->NF; i++) {
        eta[i] += eT[i];
        phiS[i] += pT[i];
    }
    for (int i = 0; i < 3; i++) {
        if (c->dof_mode[i] == 0) c->state.vG[i] = 0.0;
        if (c->dof_mode[i + 3] == 0) c->state.omega[i] = 0.0;
    }
}

void hw_csim_get_report(
    void* ptr, float* eta_out, float* phiS_out,
    double* body_out, double* F0_out, double* Ftot_out, double* A_out,
    double* a_out, double* Q_out, double* brk_out, double* timing_out
) {
    HwCoupledCtx* c = (HwCoupledCtx*)ptr;
    if (eta_out) memcpy(eta_out, [c->beta contents], (size_t)c->NF * 4u);
    if (phiS_out) memcpy(phiS_out, [c->bphiS contents], (size_t)c->NF * 4u);
    if (body_out) {
        memcpy(body_out + 0, c->state.xG, 3 * sizeof(double));
        memcpy(body_out + 3, c->state.q, 4 * sizeof(double));
        memcpy(body_out + 7, c->state.vG, 3 * sizeof(double));
        memcpy(body_out + 10, c->state.omega, 3 * sizeof(double));
    }
    if (F0_out) memcpy(F0_out, c->last_F0, 6 * sizeof(double));
    if (Ftot_out) memcpy(Ftot_out, c->last_Ftot, 6 * sizeof(double));
    if (A_out) memcpy(A_out, c->last_A, 36 * sizeof(double));
    if (a_out) memcpy(a_out, c->last_a, 6 * sizeof(double));
    if (Q_out) memcpy(Q_out, c->last_Q, 6 * sizeof(double));
    if (brk_out) memcpy(brk_out, c->last_breakdown, 10 * sizeof(double));
    if (timing_out) {
        timing_out[0] = c->t_asm_ms; timing_out[1] = c->t_mg_ms;
        timing_out[2] = c->t_sol_ms; timing_out[3] = c->t_fs_ms;
        timing_out[4] = c->t_frc_ms; timing_out[5] = (double)c->n_stages;
        timing_out[6] = (double)c->n_noconverge; timing_out[7] = (double)c->n_solves;
    }
}

void hw_csim_get_fields(void* ptr, float* phi_out, float* psi0_out, float* act_out) {
    HwCoupledCtx* c = (HwCoupledCtx*)ptr;
    if (phi_out) memcpy(phi_out, [c->bphi contents], (size_t)c->N * 4u);
    if (psi0_out) memcpy(psi0_out, [c->bpsi0 contents], (size_t)c->N * 4u);
    if (act_out) {
        const float* cd = (const float*)[c->bcut contents];
        for (int32_t i = 0; i < c->N; i++) act_out[i] = cd[(size_t)i * 20u + 9u];
    }
}

static int eval_coupled_stage(
    HwCoupledCtx* c, double t, double s_frame, double U, double Udot,
    const BodyState64* s_in, float* k_eta_out, float* k_phiS_out, BodyState64* dy_body_out,
    int save_report, int save_filled_y0
) {
    void* dp = (__bridge void*)g_dev;
    void* qp = (__bridge void*)g_queue;
    int rc = 0;

    BodyState64 s;
    double ak[6];
    apply_known_dofs(c, s_in, t, &s, ak);
    int held = is_held(c, t);
    if (held) {
        for (int i = 0; i < 3; i++) {
            if (c->dof_mode[i] == 0) s.vG[i] = 0.0;
            if (c->dof_mode[i + 3] == 0) s.omega[i] = 0.0;
        }
    }

    // Update pose inside brick_meta (cg, pivot, quat)
    c->brick_meta[24] = s.xG[0]; c->brick_meta[25] = s.xG[1]; c->brick_meta[26] = s.xG[2];
    c->brick_meta[27] = c->pivot[0]; c->brick_meta[28] = c->pivot[1]; c->brick_meta[29] = c->pivot[2];
    c->brick_meta[30] = s.q[0]; c->brick_meta[31] = s.q[1]; c->brick_meta[32] = s.q[2]; c->brick_meta[33] = s.q[3];
    c->brick_meta[34] = 0.0;

    update_airy_target(c, t, s_frame);
    double cw = wave_transparency(c, t);

    // 1. Waterplane classify + extend + harmonic fill (2 passes if hull present for waterline eta settling)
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
        const float* ef = (const float*)[c->beta contents];
        const float* pf = (const float*)[c->bphiS contents];
        for (int32_t i = 0; i < c->NF; i++) {
            float* fp = (float*)(wpp + (size_t)i * 20u);
            int32_t* ip = (int32_t*)(wpp + (size_t)i * 20u + 8u);
            fp[0] = ef[i]; fp[1] = pf[i]; *ip = 0; fp[3] = 0.0f; fp[4] = 0.0f;
        }
    }
    if (save_filled_y0) {
        // Matches HullWave `body_problem.jl`: Stage 1 fills `y.eta` and `y.phiS` in place on TOP_E/TOP_W
        // before RK4 stages 2..4 and final combination read from `y`.
        memcpy(c->eta0, [c->beta contents], (size_t)c->NF * 4u);
        memcpy(c->phiS0, [c->bphiS contents], (size_t)c->NF * 4u);
    }

    // 2. Cut-cell assemble (ONCE per stage!)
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

    // 3. Unpack + 5-level MG coarsen (ONCE per stage!)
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

    // 4. Velocity potential `phi` RHS (with Airy fade-in) + warm-started PCG solve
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
    if ((rc = run_pcg_solve(c, c->brhs, c->bphi))) return 4100 + rc;
    {
        float* ph = (float*)[c->bphi contents];
        const float* pS = (const float*)[c->bphiS contents];
        for (int32_t ix = 0; ix < c->Nx; ix++)
            for (int32_t iy = 0; iy < c->Ny; iy++)
                ph[(ix * c->Ny + iy) * c->Nz + (c->Nz - 1)] = pS[ix * c->Ny + iy];
    }

    // 5. Modal potentials `psi_j` + added-mass columns `A[:, j]` for every active (FREE or PRESCRIBED) mode
    double A_mat[36] = {0};
    for (int j = 0; j < 6; j++) {
        if (c->dof_mode[j] == 1) continue; // FIXED: no psi_j needed
        int32_t d_mr[1] = { c->N };
        double sc_mr[4] = { s.xG[0], s.xG[1], s.xG[2], (double)j };
        void* b_mr[2] = { (__bridge void*)c->bcut, (__bridge void*)c->brhs };
        if ((rc = k_mrhs_run(dp, qp, d_mr, b_mr, sc_mr, NULL))) return 4200 + j*10 + rc;
        if ((rc = run_pcg_solve(c, c->brhs, c->bpsi[j]))) return 4300 + j*10 + rc;
        // Zero top plane of psi_j (Dirichlet = 0)
        float* pj = (float*)[c->bpsi[j] contents];
        for (int32_t ix = 0; ix < c->Nx; ix++)
            for (int32_t iy = 0; iy < c->Ny; iy++)
                pj[(ix * c->Ny + iy) * c->Nz + (c->Nz - 1)] = 0.0f;
        // Integrate added-mass column A[:, j]
        int32_t d_mw[1] = { c->N };
        double sc_mw[7] = { c->rho, s.xG[0], s.xG[1], s.xG[2], (double)c->Nx, (double)c->Ny, (double)c->Nz };
        void* b_mw[2] = { (__bridge void*)c->bpsi[j], (__bridge void*)c->bcut };
        double col_j[6] = {0};
        if ((rc = k_mw_run(dp, qp, d_mw, b_mw, sc_mw, col_j))) return 4400 + j*10 + rc;
        for (int i = 0; i < 6; i++) A_mat[i * 6 + j] = col_j[i];
    }
    double t3 = CACurrentMediaTime();

    // 6. Free-surface Zakharov RHS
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
    const float* fs_out = (const float*)[c->bfs_out contents];
    for (int32_t i = 0; i < c->NF; i++) {
        k_eta_out[i]  = fs_out[3*i + 0];
        k_phiS_out[i] = fs_out[3*i + 1];
    }
    double t4 = CACurrentMediaTime();

    // 7. Acceleration potential `psi_0` RHS + warm-started PCG solve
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
        (__bridge void*)c->bphiS, (__bridge void*)c->beta,
        (__bridge void*)c->bx, (__bridge void*)c->by, (__bridge void*)c->bsig,
        (__bridge void*)c->brhs
    };
    if ((rc = k_p0rhs_run(dp, qp, d_p0, b_p0, sc_p0, NULL))) return 6000 + rc;
    if ((rc = run_pcg_solve(c, c->brhs, c->bpsi0))) return 6100 + rc;
    // Write top-plane midpoint psi0 = 0.75 * psi0D + 0.25 * psi0(nz-2) for waterline half-cell force integration
    {
        float* p0 = (float*)[c->bpsi0 contents];
        const float* cd = (const float*)[c->bcut contents];
        for (int32_t ix = 0; ix < c->Nx; ix++) {
            for (int32_t iy = 0; iy < c->Ny; iy++) {
                int32_t ij = ix * c->Ny + iy;
                float psi0D = fs_out[3*ij + 1] - fs_out[3*ij + 2] * fs_out[3*ij + 0];
                int32_t top_idx = ij * c->Nz + (c->Nz - 1);
                if (c->Nz >= 2 && cd[(size_t)(top_idx - 1) * 20u + 9u] > 0.5f) {
                    p0[top_idx] = 0.75f * psi0D + 0.25f * p0[top_idx - 1];
                } else {
                    p0[top_idx] = psi0D;
                }
            }
        }
    }

    // 8. Acceleration-independent force F0 via `hw1_cutcell_forces_f32` (passing `dPhiDt = bpsi0`)
    double brk[10] = {0};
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
        (__bridge void*)c->bphiS, (__bridge void*)c->beta,
        (__bridge void*)c->bx, (__bridge void*)c->by, (__bridge void*)c->bsig
    };
    if ((rc = k_frc_run(dp, qp, d_frc, b_frc, sc_frc, brk))) return 7000 + rc;

    double F0[6] = { brk[0], brk[1], brk[2], brk[3], brk[4], brk[5] };
    double a_acc[6], Q_con[6];
    solve_motion_6dof(c, &s, A_mat, F0, Udot, ak, held, a_acc, Q_con);

    // Body time derivative: (vG, dq/dt, a_lin, a_ang)
    for (int i = 0; i < 3; i++) {
        dy_body_out->xG[i] = s.vG[i];
        dy_body_out->vG[i] = a_acc[i];
        dy_body_out->omega[i] = a_acc[i + 3];
    }
    quat_deriv(s.q, s.omega, dy_body_out->q);

    if (save_report) {
        memcpy(c->last_F0, F0, 6 * sizeof(double));
        memcpy(c->last_A, A_mat, 36 * sizeof(double));
        memcpy(c->last_a, a_acc, 6 * sizeof(double));
        memcpy(c->last_Q, Q_con, 6 * sizeof(double));
        memcpy(c->last_breakdown, brk, 10 * sizeof(double));
        for (int i = 0; i < 6; i++) {
            double aa = 0.0;
            for (int j = 0; j < 6; j++) aa += A_mat[i * 6 + j] * a_acc[j];
            c->last_Ftot[i] = F0[i] - aa;
        }
    }
    double t5 = CACurrentMediaTime();

    c->t_asm_ms += (t1 - t0) * 1e3;
    c->t_mg_ms  += (t2 - t1) * 1e3;
    c->t_sol_ms += (t3 - t2) * 1e3;
    c->t_fs_ms  += (t4 - t3) * 1e3;
    c->t_frc_ms += (t5 - t4) * 1e3;
    c->n_stages += 1;
    return 0;
}

int hw_csim_eval_stage(void* ptr, double t, double s_frame, double U, double Udot) {
    HwCoupledCtx* c = (HwCoupledCtx*)ptr;
    BodyState64 dy;
    return eval_coupled_stage(c, t, s_frame, U, Udot, &c->state, c->k_eta[0], c->k_phiS[0], &dy, 1, 0);
}

static void speed_ramp_c(double u_inf, double t_ramp, double t, double* U, double* Udot, double* s_out) {
    if (t_ramp <= 0.0) {
        *U = u_inf; *Udot = 0.0; *s_out = u_inf * t;
        return;
    }
    if (t <= 0.0) { *U = 0.0; *Udot = 0.0; *s_out = 0.0; return; }
    if (t < t_ramp) {
        double arg = M_PI * t / t_ramp;
        *U = 0.5 * u_inf * (1.0 - cos(arg));
        *Udot = 0.5 * u_inf * (M_PI / t_ramp) * sin(arg);
        *s_out = 0.5 * u_inf * (t - (t_ramp / M_PI) * sin(arg));
    } else {
        *U = u_inf;
        *Udot = 0.0;
        *s_out = 0.5 * u_inf * t_ramp + u_inf * (t - t_ramp);
    }
}

static void stage_body(const BodyState64* y0, double c_wt, const BodyState64* k, BodyState64* out) {
    for (int i = 0; i < 3; i++) {
        out->xG[i] = y0->xG[i] + c_wt * k->xG[i];
        out->vG[i] = y0->vG[i] + c_wt * k->vG[i];
        out->omega[i] = y0->omega[i] + c_wt * k->omega[i];
    }
    for (int i = 0; i < 4; i++) out->q[i] = y0->q[i] + c_wt * k->q[i];
    quat_normalize(out->q);
}

int hw_csim_rk4_step(void* ptr, double t, double dt, double u_inf, double t_ramp) {
    HwCoupledCtx* c = (HwCoupledCtx*)ptr;
    float* eta = (float*)[c->beta contents];
    float* phiS = (float*)[c->bphiS contents];
    BodyState64 b0 = c->state;
    BodyState64 kb[4], btmp;
    int rc = 0;

    double U, Udot, sf;

    // Stage 1 (fills eta/phiS in-place on TOP_E/TOP_W and snapshots into c->eta0/c->phiS0)
    speed_ramp_c(u_inf, t_ramp, t, &U, &Udot, &sf);
    if ((rc = eval_coupled_stage(c, t, sf, U, Udot, &b0, c->k_eta[0], c->k_phiS[0], &kb[0], 1, 1))) return rc;

    // Stage 2
    for (int32_t i = 0; i < c->NF; i++) {
        eta[i]  = c->eta0[i]  + (float)(0.5 * dt) * c->k_eta[0][i];
        phiS[i] = c->phiS0[i] + (float)(0.5 * dt) * c->k_phiS[0][i];
    }
    stage_body(&b0, 0.5 * dt, &kb[0], &btmp);
    speed_ramp_c(u_inf, t_ramp, t + 0.5 * dt, &U, &Udot, &sf);
    if ((rc = eval_coupled_stage(c, t + 0.5 * dt, sf, U, Udot, &btmp, c->k_eta[1], c->k_phiS[1], &kb[1], 0, 0))) return rc;

    // Stage 3
    for (int32_t i = 0; i < c->NF; i++) {
        eta[i]  = c->eta0[i]  + (float)(0.5 * dt) * c->k_eta[1][i];
        phiS[i] = c->phiS0[i] + (float)(0.5 * dt) * c->k_phiS[1][i];
    }
    stage_body(&b0, 0.5 * dt, &kb[1], &btmp);
    if ((rc = eval_coupled_stage(c, t + 0.5 * dt, sf, U, Udot, &btmp, c->k_eta[2], c->k_phiS[2], &kb[2], 0, 0))) return rc;

    // Stage 4
    for (int32_t i = 0; i < c->NF; i++) {
        eta[i]  = c->eta0[i]  + (float)dt * c->k_eta[2][i];
        phiS[i] = c->phiS0[i] + (float)dt * c->k_phiS[2][i];
    }
    stage_body(&b0, dt, &kb[2], &btmp);
    speed_ramp_c(u_inf, t_ramp, t + dt, &U, &Udot, &sf);
    if ((rc = eval_coupled_stage(c, t + dt, sf, U, Udot, &btmp, c->k_eta[3], c->k_phiS[3], &kb[3], 0, 0))) return rc;

    // Combine
    float c6 = (float)(dt / 6.0);
    for (int32_t i = 0; i < c->NF; i++) {
        eta[i]  = c->eta0[i]  + c6 * (c->k_eta[0][i]  + 2.0f*c->k_eta[1][i]  + 2.0f*c->k_eta[2][i]  + c->k_eta[3][i]);
        phiS[i] = c->phiS0[i] + c6 * (c->k_phiS[0][i] + 2.0f*c->k_phiS[1][i] + 2.0f*c->k_phiS[2][i] + c->k_phiS[3][i]);
    }
    double d6 = dt / 6.0;
    BodyState64 bnew;
    for (int i = 0; i < 3; i++) {
        bnew.xG[i]    = b0.xG[i]    + d6 * (kb[0].xG[i]    + 2.0*kb[1].xG[i]    + 2.0*kb[2].xG[i]    + kb[3].xG[i]);
        bnew.vG[i]    = b0.vG[i]    + d6 * (kb[0].vG[i]    + 2.0*kb[1].vG[i]    + 2.0*kb[2].vG[i]    + kb[3].vG[i]);
        bnew.omega[i] = b0.omega[i] + d6 * (kb[0].omega[i] + 2.0*kb[1].omega[i] + 2.0*kb[2].omega[i] + kb[3].omega[i]);
    }
    for (int i = 0; i < 4; i++) {
        bnew.q[i] = b0.q[i] + d6 * (kb[0].q[i] + 2.0*kb[1].q[i] + 2.0*kb[2].q[i] + kb[3].q[i]);
    }
    quat_normalize(bnew.q);
    double ak_end[6];
    apply_known_dofs(c, &bnew, t + dt, &c->state, ak_end);
    return 0;
}
"""


def build_metal_coupled_lib(lam_bin: str, build_dir: str) -> ctypes.CDLL:
    os.makedirs(build_dir, exist_ok=True)
    dylib_path = os.path.join(build_dir, "libhw_coupled_metal.dylib")
    src_files = [
        os.path.join(ROOT, "lam_hullwave", "hullwave_common.lay"),
        os.path.join(ROOT, "lam_hullwave", "hullwave.lay"),
        os.path.join(ROOT, "lam_hullwave", "hullwave_rk4.lay"),
        os.path.join(ROOT, "lam_hullwave", "hullwave_coupled.lay"),
        os.path.abspath(__file__),
    ]
    newest_src = max(os.path.getmtime(p) for p in src_files)
    if not os.path.exists(dylib_path) or os.path.getmtime(dylib_path) < newest_src:
        t0 = time.perf_counter()
        m1_lay = os.path.join(ROOT, "lam_hullwave", "hullwave.lay")
        m2_lay = os.path.join(ROOT, "lam_hullwave", "hullwave_rk4.lay")
        m3_lay = os.path.join(ROOT, "lam_hullwave", "hullwave_coupled.lay")
        specs = [
            (m1_lay, "hw1_cutcell_assemble_f32", "k_asm"),
            (m1_lay, "hw_mg_coarsen_f32", "k_mg"),
            (m1_lay, "hw1_cutcell_solve_f32", "k_sol"),
            (m2_lay, "hw_fs_waterplane_fill_f32", "k_wp"),
            (m2_lay, "hw_fs_rhs_f32", "k_fs"),
            (m2_lay, "hw1_cutcell_forces_f32", "k_frc"),
            (m3_lay, "hw1_cutcell_modal_rhs_f32", "k_mrhs"),
            (m3_lay, "hw1_cutcell_wave_rhs_f32", "k_wrhs"),
            (m3_lay, "hw1_cutcell_psi0_rhs_f32", "k_p0rhs"),
            (m3_lay, "hw1_cutcell_modal_wrench_f32", "k_mw"),
        ]
        objs = []
        for lay_p, entry, tag in specs:
            kdir = os.path.join(build_dir, tag)
            os.makedirs(kdir, exist_ok=True)
            cmd = [lam_bin, "compile", "-corpus", lay_p, "-entry", entry, "-out", kdir]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
            m_path = _make_kernel_unit_m(kdir, entry, tag)
            o_path = os.path.join(kdir, f"{tag}.o")
            subprocess.run(
                _clang_cmd() + ["-O3", "-ffp-contract=off", "-fobjc-arc", "-fPIC", "-c", m_path, "-o", o_path],
                check=True,
            )
            objs.append(o_path)

        drv_m = os.path.join(build_dir, "driver_coupled.m")
        with open(drv_m, "w", encoding="utf-8") as f:
            f.write(DRIVER_COUPLED_M)
        drv_o = os.path.join(build_dir, "driver_coupled.o")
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
        print(f"Built persistent Metal Coupled 6-DOF library in {time.perf_counter() - t0:.2f}s -> {dylib_path}")

    lib = ctypes.CDLL(dylib_path)
    c_f32p = ctypes.POINTER(ctypes.c_float)
    c_i32p = ctypes.POINTER(ctypes.c_int32)
    c_f64p = ctypes.POINTER(ctypes.c_double)

    lib.hw_coupled_init.restype = ctypes.c_int
    lib.hw_csim_create.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        c_f32p, c_f32p, c_f32p,
        c_i32p, c_f32p, c_f32p,
        c_i32p, c_f32p, c_f32p,
        c_f64p, c_f32p,
        ctypes.c_int32, c_f32p, ctypes.c_int32, c_i32p, ctypes.c_int32, c_f32p,
        c_f64p,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_double, c_f64p, c_f64p, c_i32p, c_f64p, c_f64p,
    ]
    lib.hw_csim_create.restype = ctypes.c_void_p
    lib.hw_csim_destroy.argtypes = [ctypes.c_void_p]
    lib.hw_csim_set_wave.argtypes = [
        ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ]
    lib.hw_csim_set_prescribed.argtypes = [ctypes.c_void_p, c_f64p, c_f64p, c_f64p]
    lib.hw_csim_set_external.argtypes = [ctypes.c_void_p, c_f64p, c_f64p]
    lib.hw_csim_set_state.argtypes = [ctypes.c_void_p, c_f32p, c_f32p, c_f64p, c_f64p, c_f64p, c_f64p]
    lib.hw_csim_superpose_wave.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_double]
    lib.hw_csim_get_report.argtypes = [
        ctypes.c_void_p, c_f32p, c_f32p,
        c_f64p, c_f64p, c_f64p, c_f64p, c_f64p, c_f64p, c_f64p, c_f64p,
    ]
    lib.hw_csim_get_fields.argtypes = [ctypes.c_void_p, c_f32p, c_f32p, c_f32p]
    lib.hw_csim_eval_stage.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double]
    lib.hw_csim_eval_stage.restype = ctypes.c_int
    lib.hw_csim_rk4_step.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double]
    lib.hw_csim_rk4_step.restype = ctypes.c_int

    rc = lib.hw_coupled_init()
    if rc != 0:
        raise RuntimeError(f"hw_coupled_init failed rc={rc}")
    return lib


class MetalCoupledSim:
    def __init__(
        self,
        lib: ctypes.CDLL,
        x: np.ndarray,
        y: np.ndarray,
        sig: np.ndarray,
        h: float,
        brick: dict,
        mass: float,
        Ib: np.ndarray,
        xG0: tuple[float, float, float],
        dof_mode: tuple[int, int, int, int, int, int],
        q0: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
        pivot: tuple[float, float, float] = (0.0, 0.0, 0.0),
        nu: np.ndarray | None = None,
        grav: float = GRAV,
        rho: float = RHO,
        upwind: float = 1.0,
        rtol: float = 2e-7,
        max_it: int = 30,
        use_cross: int = 1,
        has_hull: bool = True,
    ):
        self.lib = lib
        self.Nx, self.Ny, self.Nz = len(x), len(y), len(sig)
        self.N = self.Nx * self.Ny * self.Nz
        self.NF = self.Nx * self.Ny
        sx_i, sx_d1, sx_d4 = build_hstencil(x)
        sy_i, sy_d1, sy_d4 = build_hstencil(y)
        wsig = build_wsig(sig)
        if nu is None:
            nu = np.zeros((self.Nx, self.Ny), dtype=np.float32)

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
        Ib64 = np.ascontiguousarray(Ib, dtype=np.float64).ravel()
        piv64 = np.ascontiguousarray(pivot, dtype=np.float64)
        mode32 = np.ascontiguousarray(dof_mode, dtype=np.int32)
        xG0_64 = np.ascontiguousarray(xG0, dtype=np.float64)
        q0_64 = np.ascontiguousarray(q0, dtype=np.float64)

        self.ptr = lib.hw_csim_create(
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
            float(h), float(grav), float(rho), float(upwind), float(rtol),
            int(max_it), int(use_cross), int(1 if has_hull else 0),
            float(mass),
            Ib64.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            piv64.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            mode32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            xG0_64.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            q0_64.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        if not self.ptr:
            raise RuntimeError("hw_csim_create returned NULL")

    def set_wave(self, amp: float, k: float, omega: float, beta: float = math.pi, phase: float = 0.0, t_wave: float = 0.0, fade_dur: float = 0.0):
        self.lib.hw_csim_set_wave(self.ptr, amp, k, omega, beta, phase, t_wave, fade_dur)

    def set_prescribed(self, amp, freq, phase=None):
        if phase is None:
            phase = [0.0] * 6
        a = np.ascontiguousarray(amp, dtype=np.float64)
        f = np.ascontiguousarray(freq, dtype=np.float64)
        p = np.ascontiguousarray(phase, dtype=np.float64)
        self.lib.hw_csim_set_prescribed(
            self.ptr,
            a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            f.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )

    def set_state(self, eta: np.ndarray, phiS: np.ndarray, xG, q=(1.0, 0.0, 0.0, 0.0), vG=(0.0, 0.0, 0.0), omega=(0.0, 0.0, 0.0)):
        ef = np.ascontiguousarray(eta.ravel(), dtype=np.float32)
        pf = np.ascontiguousarray(phiS.ravel(), dtype=np.float32)
        xg64 = np.ascontiguousarray(xG, dtype=np.float64)
        q64 = np.ascontiguousarray(q, dtype=np.float64)
        vg64 = np.ascontiguousarray(vG, dtype=np.float64)
        om64 = np.ascontiguousarray(omega, dtype=np.float64)
        self.lib.hw_csim_set_state(
            self.ptr,
            ef.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            pf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            xg64.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            q64.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            vg64.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            om64.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )

    def superpose_wave(self, t: float, s_frame: float = 0.0):
        self.lib.hw_csim_superpose_wave(self.ptr, float(t), float(s_frame))

    def eval_stage(self, t: float = 0.0, s_frame: float = 0.0, U: float = 0.0, Udot: float = 0.0):
        rc = self.lib.hw_csim_eval_stage(self.ptr, float(t), float(s_frame), float(U), float(Udot))
        if rc != 0:
            raise RuntimeError(f"hw_csim_eval_stage failed rc={rc}")

    def rk4_step(self, t: float, dt: float, u_inf: float = 0.0, t_ramp: float = 0.0):
        rc = self.lib.hw_csim_rk4_step(self.ptr, float(t), float(dt), float(u_inf), float(t_ramp))
        if rc != 0:
            raise RuntimeError(f"hw_csim_rk4_step failed rc={rc}")

    def get_report(self):
        eta = np.empty(self.NF, dtype=np.float32)
        phiS = np.empty(self.NF, dtype=np.float32)
        body = np.empty(13, dtype=np.float64)
        F0 = np.empty(6, dtype=np.float64)
        Ftot = np.empty(6, dtype=np.float64)
        A = np.empty(36, dtype=np.float64)
        acc = np.empty(6, dtype=np.float64)
        Q = np.empty(6, dtype=np.float64)
        brk = np.empty(10, dtype=np.float64)
        tm = np.empty(8, dtype=np.float64)
        self.lib.hw_csim_get_report(
            self.ptr,
            eta.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            phiS.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            body.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            F0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            Ftot.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            A.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            acc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            Q.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            brk.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            tm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return dict(
            eta=eta.reshape(self.Nx, self.Ny).astype(np.float64),
            phiS=phiS.reshape(self.Nx, self.Ny).astype(np.float64),
            xG=body[0:3], q=body[3:7], vG=body[7:10], omega=body[10:13],
            F0=F0, Ftot=Ftot, A=A.reshape(6, 6), a=acc, Q=Q, brk=brk, tm=tm,
        )

    def get_fields(self):
        phi = np.empty(self.N, dtype=np.float32)
        psi0 = np.empty(self.N, dtype=np.float32)
        act = np.empty(self.N, dtype=np.float32)
        self.lib.hw_csim_get_fields(
            self.ptr,
            phi.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            psi0.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            act.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return (
            phi.reshape(self.Nx, self.Ny, self.Nz).astype(np.float64),
            psi0.reshape(self.Nx, self.Ny, self.Nz).astype(np.float64),
            act.reshape(self.Nx, self.Ny, self.Nz).astype(np.float64),
        )

    def close(self):
        if self.ptr:
            self.lib.hw_csim_destroy(self.ptr)
            self.ptr = None


def quat_pitch_rad(q: np.ndarray) -> float:
    """Intrinsic ZYX pitch angle theta_2 (positive bow-down, matching HullWave `euler_zyx`)."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    r31 = 2.0 * (x * z - w * y)
    return math.asin(max(-1.0, min(1.0, -r31)))


def bake_sphere_brick_r(radius: float, fine_spacing: float = 0.005) -> dict:
    pad = max(0.08, 6.0 * fine_spacing)
    lo, hi = -radius - pad, radius + pad
    h_coarse = 4.0 * fine_spacing
    nx = int(math.ceil((hi - lo) / fine_spacing)) + 1
    ny = int(math.ceil((hi - 0.0) / fine_spacing)) + 1
    nz = nx
    cnx = int(math.ceil((hi - lo) / h_coarse)) + 1
    cny = int(math.ceil((hi - 0.0) / h_coarse)) + 1
    cnz = cnx

    def exact_sphere(x, y, z):
        return math.sqrt(x * x + y * y + z * z) - radius

    return build_two_level_brick_py(
        exact_fn=exact_sphere,
        fine_dims=(nx, ny, nz),
        fine_origin=(lo, 0.0, lo),
        fine_spacing=(fine_spacing, fine_spacing, fine_spacing),
        coarse_dims=(cnx, cny, cnz),
        coarse_origin=(lo, 0.0, lo),
        coarse_spacing=(h_coarse, h_coarse, h_coarse),
        block_size=4,
        band=max(0.04, 6.0 * fine_spacing),
        sym_axis=1,
        sym_value=0.0,
    )


def bake_wigley_custom_brick(L: float, B: float, T: float, fine_spacing: float = 0.005, z_deck: float = 0.15) -> dict:
    """Bakes a two-level SDF brick for a standard parabolic Wigley hull of size (L, B, T) with vertical flare up to z_deck."""
    half_L = 0.5 * L
    half_B = 0.5 * B
    pad = max(0.06, 6.0 * fine_spacing)
    x0, x1 = -half_L - pad, half_L + pad
    y0, y1 = 0.0, half_B + pad
    z0, z1 = -T - pad, z_deck + pad
    h_coarse = 4.0 * fine_spacing

    def wigley_sdf(x, y, z):
        ax = abs(x)
        ay = abs(y)
        xi = min(ax / half_L, 1.0)
        zt = min(max(-z / T, 0.0), 1.0)
        # Parabolic waterline below z=0, vertical wall extension above z=0 up to z_deck
        hb = half_B * (1.0 - xi * xi) * (1.0 - zt * zt)
        if ax <= half_L and -T <= z <= z_deck:
            # Inside longitudinal & vertical bounds: approximate exact distance to curved side, keel, deck, stem
            d_side = ay - hb
            d_keel = -T - z
            d_deck = z - z_deck
            # Sampson gradient norm for side surface f(x,y,z) = |y| - hb(x,z)
            dfdx = (2.0 * half_B / half_L) * xi * (1.0 - zt * zt)
            dfdz = -(2.0 * half_B / T) * (1.0 - xi * xi) * zt if z < 0.0 else 0.0
            gn = math.sqrt(1.0 + dfdx * dfdx + dfdz * dfdz)
            sd_side = d_side / gn
            if sd_side <= 0.0 and d_keel <= 0.0 and d_deck <= 0.0:
                return max(sd_side, d_keel, d_deck)
            dx_out = max(0.0, ax - half_L)
            dz_out = max(0.0, d_keel, d_deck)
            ds_out = max(0.0, sd_side)
            return math.sqrt(ds_out * ds_out + dx_out * dx_out + dz_out * dz_out)
        # Outside longitudinal or vertical bounds: clamp to bounding stem/keel/deck
        cx = min(max(x, -half_L), half_L)
        cz = min(max(z, -T), z_deck)
        cxi = abs(cx) / half_L
        czt = min(max(-cz / T, 0.0), 1.0)
        chb = half_B * (1.0 - cxi * cxi) * (1.0 - czt * czt)
        cy = min(ay, chb)
        return math.sqrt((x - cx) ** 2 + (ay - cy) ** 2 + (z - cz) ** 2)

    nx = int(math.ceil((x1 - x0) / fine_spacing)) + 1
    ny = int(math.ceil((y1 - y0) / fine_spacing)) + 1
    nz = int(math.ceil((z1 - z0) / fine_spacing)) + 1
    cnx = int(math.ceil((x1 - x0) / h_coarse)) + 1
    cny = int(math.ceil((y1 - y0) / h_coarse)) + 1
    cnz = int(math.ceil((z1 - z0) / h_coarse)) + 1
    return build_two_level_brick_py(
        exact_fn=wigley_sdf,
        fine_dims=(nx, ny, nz),
        fine_origin=(x0, y0, z0),
        fine_spacing=(fine_spacing, fine_spacing, fine_spacing),
        coarse_dims=(cnx, cny, cnz),
        coarse_origin=(x0, y0, z0),
        coarse_spacing=(h_coarse, h_coarse, h_coarse),
        block_size=4,
        band=max(0.03, 6.0 * fine_spacing),
        sym_axis=1,
        sym_value=0.0,
    )


# ---------------------------------------------------------------------------
# Tests 3.1 – 3.4: Exact HullWave `test_accel.jl` Verification Suite
# ---------------------------------------------------------------------------
def run_accel_unit_tests(lib: ctypes.CDLL):
    print("\n================ MILESTONE 3 ACCELERATION POTENTIAL & COUPLED TESTS ================")
    a_rad = 0.10
    f_sub = 0.35
    h_tank = 0.80
    W = 0.60
    delta = a_rad / 6.0  # matches HullWave `test_accel.jl`: a/6 = 16.67 mm
    vol_ex = (4.0 / 3.0) * math.pi * (a_rad ** 3)
    m_add_inf = 0.5 * RHO * vol_ex

    s_brick = bake_sphere_brick_r(a_rad, fine_spacing=0.004)
    xg = stretched_nodes(-W, W, delta, core=(-2.0 * a_rad, 2.0 * a_rad), ratio=1.10)
    yg = stretched_nodes(-W, W, delta, core=(-2.0 * a_rad, 2.0 * a_rad), ratio=1.10)
    # Fine vertical spacing near sphere & surface
    nz = int(round(h_tank / delta)) + 1
    sig = np.linspace(-1.0, 0.0, nz)
    Nx, Ny, Nz = len(xg), len(yg), len(sig)
    print(f"  Sphere grid: {Nx}x{Ny}x{Nz} = {Nx*Ny*Nz//1000}k nodes (a={a_rad}m, delta={delta*1e3:.2f}mm)")

    # --- Test 3.1: Coupled release of submerged sphere (M/rho*V = 1.5 and 0.2) ---
    for m_fac in (1.5, 0.2):
        M = m_fac * RHO * vol_ex
        Ib = (2.0 / 5.0) * M * (a_rad ** 2) * np.eye(3)
        xG0 = (0.0, 0.0, -f_sub)
        sim = MetalCoupledSim(
            lib, xg, yg, sig, h_tank, s_brick,
            mass=M, Ib=Ib, xG0=xG0,
            dof_mode=(DOF_FIXED, DOF_FIXED, DOF_FREE, DOF_FIXED, DOF_FIXED, DOF_FIXED),
            upwind=0.0, rtol=1e-7, max_it=40, use_cross=0,
        )
        sim.set_state(np.zeros((Nx, Ny)), np.zeros((Nx, Ny)), xG0)
        dt = 0.01
        t = 0.0
        zs, accs = [], []
        r1 = None
        for step in range(4):
            sim.rk4_step(t, dt, u_inf=0.0, t_ramp=0.0)
            t += dt
            rep = sim.get_report()
            if r1 is None:
                r1 = rep
            zs.append(rep["xG"][2])
            accs.append(rep["a"][2])
        sim.close()

        A33 = r1["A"][2, 2]
        F03 = r1["F0"][2]
        a_th = (F03 - M * GRAV) / (M + A33)
        z_ex = [xG0[2] + 0.5 * a_th * ((k + 1) * dt) ** 2 for k in range(4)]
        z_err = max(abs(zs[k] - z_ex[k]) for k in range(4)) / abs(z_ex[-1] - xG0[2])
        a_err = max(abs(a_v - a_th) for a_v in accs) / abs(a_th)
        buoy_err = abs(F03 / (RHO * GRAV * vol_ex) - 1.0)
        print(
            f"  [3.1 Release M/rhoV={m_fac:3.1f}] A33/(0.5*rho*V)={A33/m_add_inf:.4f}  "
            f"buoy_err={buoy_err*100:.2f}%  a3={r1['a'][2]:+.4f} (th={a_th:+.4f})  "
            f"z_err={z_err*100:.3f}%  a_drift={a_err*100:.3f}%"
        )
        assert 0.90 < A33 / m_add_inf < 1.05, f"Unexpected added mass ratio {A33/m_add_inf}"
        assert buoy_err < 0.02
        assert abs(r1["a"][2] - a_th) < 1e-6 * abs(a_th)
        assert z_err < 0.015 and a_err < 0.015

    # --- Test 3.2: Moving + rotating sphere acceleration potential m-term check ---
    # Release a sphere moving with non-zero velocity vG and frame speed Udot -> verify psi_0 captures Udot*A_11!
    M = RHO * vol_ex
    Ib = (2.0 / 5.0) * M * (a_rad ** 2) * np.eye(3)
    xG0 = (0.0, 0.0, -f_sub)
    sim_m = MetalCoupledSim(
        lib, xg, yg, sig, h_tank, s_brick,
        mass=M, Ib=Ib, xG0=xG0,
        dof_mode=(DOF_FREE, DOF_FIXED, DOF_FREE, DOF_FIXED, DOF_FREE, DOF_FIXED),
        upwind=0.0, rtol=1e-7, max_it=40, use_cross=0,
    )
    sim_m.set_state(np.zeros((Nx, Ny)), np.zeros((Nx, Ny)), xG0, vG=(0.0, 0.0, 0.0), omega=(0.0, 0.0, 0.0))
    sim_m.eval_stage(t=0.0, U=0.0, Udot=2.0)
    rep_u = sim_m.get_report()
    A11 = rep_u["A"][0, 0]
    # Pure frame acceleration Udot=2.0 with vG=0 -> F0_x = -A11 * Udot (d'Alembert inertial added-mass reaction!)
    fx_ratio = rep_u["F0"][0] / (-A11 * 2.0)
    # Also test moving sphere with vG=(0.5, 0, 0.2), omega=(0, 0.3, 0): verify finite well-behaved F0 & symmetric A
    sim_m.set_state(np.zeros((Nx, Ny)), np.zeros((Nx, Ny)), xG0, vG=(0.5, 0.0, 0.2), omega=(0.0, 0.3, 0.0))
    sim_m.eval_stage(t=0.0, U=0.5, Udot=1.0)
    rep_mv = sim_m.get_report()
    sim_m.close()
    A13_sym = abs(rep_mv["A"][0, 2] - rep_mv["A"][2, 0]) / max(A11, 1e-12)
    print(
        f"  [3.2 Accel psi_0 + A sym] A11/(0.5*rho*V)={A11/m_add_inf:.4f}  "
        f"F0_x/(-A11*Udot)={fx_ratio:.5f}  |A13-A31|/A11={A13_sym:.2e}  "
        f"moving F0=({rep_mv['F0'][0]:+.3f}, {rep_mv['F0'][2]:+.3f}) N"
    )
    assert abs(fx_ratio - 1.0) < 0.01 and A13_sym < 1e-3

    # --- Test 3.3: Hull fade-in transparency in Airy wave (exact port of `test_accel.jl`) ---
    k_w = 2.0 * math.pi / W
    w0_w = math.sqrt(GRAV * k_w * math.tanh(k_w * h_tank))
    A_w = 0.005
    eps_w = 0.5 * math.pi
    x_u = np.linspace(-W, W, 73)
    y_u = np.linspace(-W, W, 73)
    sig_u = np.linspace(-1.0, 0.0, 49)
    Nxu, Nyu, Nzu = len(x_u), len(y_u), len(sig_u)
    xG_w = (0.0, 0.0, -0.30)

    def run_fade_case(fade_dur: float):
        sim_w = MetalCoupledSim(
            lib, x_u, y_u, sig_u, h_tank, s_brick,
            mass=M, Ib=Ib, xG0=xG_w,
            dof_mode=(DOF_FIXED, DOF_FIXED, DOF_FREE, DOF_FIXED, DOF_FIXED, DOF_FIXED),
            upwind=0.0, rtol=1e-7, max_it=40, use_cross=1,
        )
        sim_w.set_wave(amp=A_w, k=k_w, omega=w0_w, beta=math.pi, phase=eps_w, t_wave=0.0, fade_dur=fade_dur)
        sim_w.set_state(np.zeros((Nxu, Nyu)), np.zeros((Nxu, Nyu)), xG_w)
        sim_w.superpose_wave(t=0.0, s_frame=0.0)
        sim_w.eval_stage(t=0.0, s_frame=0.0, U=0.0, Udot=0.0)
        rep = sim_w.get_report()
        phi_f, _, act_f = sim_w.get_fields()
        sim_w.close()

        # Compare phi against exact Airy potential near the sphere (r < 2*a)
        X3 = x_u[:, None, None]
        Y3 = y_u[None, :, None]
        eta3 = rep["eta"][:, :, None]
        Z3 = -h_tank + (sig_u[None, None, :] + 1.0) * (eta3 + h_tank)
        dist = np.sqrt((X3 - xG_w[0]) ** 2 + (Y3 - xG_w[1]) ** 2 + (Z3 - xG_w[2]) ** 2)
        mask = (act_f > 0.5) & (dist < 2.0 * a_rad)
        phase3 = k_w * X3 * math.cos(math.pi) + eps_w
        cosh_r = np.exp(k_w * Z3) * (1.0 + np.exp(-2.0 * k_w * (Z3 + h_tank))) / (1.0 + np.exp(-2.0 * k_w * h_tank))
        phi_ex = (GRAV * A_w / w0_w) * cosh_r * np.sin(phase3)
        err = float(np.max(np.abs(phi_f[mask] - phi_ex[mask])))
        return err, rep

    scale_w = GRAV * A_w / w0_w * math.exp(-k_w * (0.30 - a_rad))
    err_trans, rep_tr = run_fade_case(fade_dur=1.0)
    err_opaq, _ = run_fade_case(fade_dur=0.0)
    print(
        f"  [3.3 Wave fade-in] transparent err/|Phi_T|={err_trans/scale_w:.4f}  "
        f"opaque err/|Phi_T|={err_opaq/scale_w:.4f} (ratio={err_opaq/max(err_trans,1e-12):.1f}x)  "
        f"held a3={rep_tr['a'][2]:.1e}"
    )
    assert err_trans < 0.06 * scale_w and err_opaq > 8.0 * err_trans and abs(rep_tr["a"][2]) == 0.0

    # --- Test 3.4: Prescribed heave oscillation ---
    sim_p = MetalCoupledSim(
        lib, xg, yg, sig, h_tank, s_brick,
        mass=M, Ib=Ib, xG0=xG0,
        dof_mode=(DOF_FIXED, DOF_FIXED, DOF_PRESCRIBED, DOF_FIXED, DOF_FIXED, DOF_FIXED),
        upwind=0.0, rtol=1e-7, max_it=40, use_cross=0,
    )
    xi_p, om_p = 0.01, 8.0
    sim_p.set_prescribed([0.0, 0.0, xi_p, 0.0, 0.0, 0.0], [0.0, 0.0, om_p, 0.0, 0.0, 0.0])
    sim_p.set_state(np.zeros((Nx, Ny)), np.zeros((Nx, Ny)), xG0)
    t_p, dt_p = 0.0, 0.01
    for _ in range(3):
        sim_p.rk4_step(t_p, dt_p)
        rep_p = sim_p.get_report()
        q3_ex = (M + rep_p["A"][2, 2]) * rep_p["a"][2] - (rep_p["F0"][2] - M * GRAV)
        assert abs(rep_p["Q"][2] - q3_ex) < 1e-8 * M * GRAV
        t_p += dt_p
    rep_pe = sim_p.get_report()
    sim_p.close()
    z_err_p = abs(rep_pe["xG"][2] - (xG0[2] + xi_p * math.sin(om_p * t_p)))
    eta_rad = float(np.max(np.abs(rep_pe["eta"])))
    print(f"  [3.4 Prescribed heave] z_err={z_err_p:.2e}  Q3 exact  radiated |eta|_max={eta_rad*1e3:.3f} mm")
    assert z_err_p < 1e-6 and eta_rad > 0.0
    print("  >> ALL MILESTONE 3 ACCELERATION POTENTIAL & COUPLED UNIT TESTS PASSED!")


# ---------------------------------------------------------------------------
# Test 3.5: Free Heave + Pitch Calm-Water Wigley Forward Speed (`Fn = 0.30`)
# ---------------------------------------------------------------------------
def run_wigley_free_trim(lib: ctypes.CDLL, delta: float = 0.04, fn: float = 0.30, t_end: float = 9.0, brick_h: float = 0.0025):
    L, B, T = 2.0, 0.2, 0.125
    V_ex = (4.0 / 9.0) * L * B * T
    M = RHO * V_ex  # 22.222 kg (exact equilibrium at z = 0)
    # Radius of gyration k_yy = 0.25 * L (standard Wigley I/IV)
    Iyy = M * (0.25 * L) ** 2
    Ib = np.diag([M * (0.3 * B) ** 2, Iyy, Iyy])
    zG0 = -0.02  # CG 2 cm below WL (positive GM_L)

    # Wetted area
    xi = np.linspace(-1.0, 1.0, 401)
    zt = np.linspace(-1.0, 0.0, 201)
    XI, ZT = np.meshgrid(xi, zt, indexing="ij")
    dydx = (B / L) * (-2.0 * XI) * (1.0 - ZT * ZT)
    dydz = (B / (2.0 * T)) * (1.0 - XI * XI) * (-2.0 * ZT)
    S_wet = 2.0 * float(np.trapezoid(np.trapezoid(np.sqrt(1.0 + dydx ** 2 + dydz ** 2), zt * T, axis=1), xi * (0.5 * L), axis=0))

    U = fn * math.sqrt(GRAV * L)
    dt = 0.015 if delta >= 0.035 else 0.009
    xw, yw, sigw, h = build_hullwave_wigley_grid(delta, avoid_hull_x=True)
    Nx, Ny, Nz = len(xw), len(yw), len(sigw)
    print(f"\n================ TEST 3.5: FREE-TRIM WIGLEY (Fn={fn:.3f}, delta={delta*1e3:.0f}mm, {Nx}x{Ny}x{Nz}={Nx*Ny*Nz//1000}k) ================")

    t_b0 = time.perf_counter()
    wb = bake_wigley_brick(fine_spacing=brick_h)
    print(f"  Baked Wigley brick (h_fine={brick_h*1e3:.2f}mm) in {time.perf_counter() - t_b0:.2f}s  |  M={M:.3f} kg  Iyy={Iyy:.3f} kg*m^2")

    nu = relaxation_coeff(xw, yw, nu_max=4.0, xmin=1.2, xmax=1.2, ymin=1.2, ymax=1.2)
    sim = MetalCoupledSim(
        lib, xw, yw, sigw, h, wb,
        mass=M, Ib=Ib, xG0=(0.0, 0.0, zG0), pivot=(0.0, 0.0, zG0),
        dof_mode=(DOF_FIXED, DOF_FIXED, DOF_FREE, DOF_FIXED, DOF_FREE, DOF_FIXED),
        nu=nu, upwind=1.0, rtol=2e-7, max_it=30, use_cross=1,
    )
    sim.set_state(np.zeros((Nx, Ny)), np.zeros((Nx, Ny)), (0.0, 0.0, zG0))

    nsteps = round(t_end / dt)
    print_every = max(1, nsteps // 10)
    tc = 8.0 * math.pi * U / GRAV
    t_avg0 = max(t_end - tc, 0.5 * t_end)
    hist_R, hist_z, hist_th = [], [], []
    t = 0.0
    t0 = time.perf_counter()
    for step in range(1, nsteps + 1):
        sim.rk4_step(t, dt, u_inf=U, t_ramp=1.0)
        t += dt
        if step % print_every == 0 or step == nsteps or t >= t_avg0:
            rep = sim.get_report()
            R_tot = -rep["Ftot"][0]
            sink_mm = (rep["xG"][2] - zG0) * 1e3
            trim_deg = math.degrees(quat_pitch_rad(rep["q"]))
            if t >= t_avg0:
                hist_R.append(R_tot); hist_z.append(sink_mm); hist_th.append(trim_deg)
            if step % print_every == 0 or step == nsteps:
                Cw = R_tot / (0.5 * RHO * U * U * S_wet)
                ms_st = (time.perf_counter() - t0) * 1e3 / step
                print(
                    f"  t={t:5.2f}s (step {step:3d}/{nsteps}): R={R_tot:7.4f} N  Cw={Cw*1e3:5.3f}e-3  "
                    f"heave={sink_mm:+6.2f} mm  pitch={trim_deg:+6.3f} deg  ({ms_st:5.1f} ms/RK4-step)"
                )
    wall = time.perf_counter() - t0
    rep_f = sim.get_report()
    sim.close()

    Rm = float(np.mean(hist_R))
    Cwm = Rm / (0.5 * RHO * U * U * S_wet)
    zm = float(np.mean(hist_z))
    thm = float(np.mean(hist_th))
    tm = rep_f["tm"]
    ns = max(1.0, tm[5])
    print(f"\n  >> FREE-TRIM: R = {Rm:.4f} N  |  C_w = {Cwm*1e3:.3f}e-3 (HullWave free-trim ref: 2.03-2.13e-3)")
    print(f"  >> SINKAGE = {zm:+.2f} mm  |  TRIM = {thm:+.3f} deg (positive bow-down)")
    print(
        f"  >> WALL TIME: {wall:.2f}s ({wall*1e3/nsteps:.1f} ms/RK4-step; "
        f"per stage: asm={tm[0]/ns:.2f}, mg={tm[1]/ns:.2f}, sol={tm[2]/ns:.2f}, fs={tm[3]/ns:.2f}, frc={tm[4]/ns:.2f} ms, unconv_pcg={int(tm[6])}/{int(tm[7])})"
    )
    assert math.isfinite(Cwm) and 1.4e-3 <= Cwm <= 2.4e-3, f"Free-trim C_w={Cwm*1e3:.3f}e-3 out of range"
    assert -8.0 <= zm <= -2.0, f"Free-trim sinkage={zm:.2f} mm out of range"
    return Cwm, zm, thm, wall * 1e3 / nsteps


# ---------------------------------------------------------------------------
# Test 3.6: Wigley IV (L=3m, Fr=0.20, Free Heave+Pitch) Head-Wave RAOs
# ---------------------------------------------------------------------------
def build_wigley4_grid(L: float, delta: float, h: float):
    """Wide 4-wall absorbing seakeeping basin around Wigley IV (L=3m, B=0.6m, T=0.1875m, h=0.55m)."""
    # Core around hull: x in [-2.0, 2.0], y in [-0.7, 0.7]; outer 4.5 m inlet/outlet sponges (>= 1*lambda)
    xw = stretched_nodes(-7.5, 7.0, delta, core=(-2.0, 2.0), ratio=1.08)
    yw = stretched_nodes(-3.2, 3.2, delta, core=(-0.7, 0.7), ratio=1.08)
    s = [0.0]; cur = 0.0; step = min(delta / h, 0.08)
    while cur + step < 1.0 - 0.5 * step:
        cur += step; s.append(cur); step *= 1.05
    s.append(1.0)
    sigw = -np.array(s[::-1], dtype=np.float64)
    return xw, yw, sigw


def run_wigley4_seakeeping(
    lib: ctypes.CDLL,
    ratios: list[float],
    delta: float = 0.05,
    amp_w: float = 0.02,
    brick_h: float = 0.005,
    n_periods: int = 8,
):
    """Runs calm-water tare + head-wave sweep on Journée Wigley IV (L=3m, B=0.6m, T=0.1875m, h=0.55m, Fr=0.20)."""
    L, B, T, h = 3.0, 0.6, 0.1875, 0.55
    Fr = 0.20
    U = Fr * math.sqrt(GRAV * L)  # 1.08499 m/s
    V_ex = (4.0 / 9.0) * L * B * T  # 0.150 m^3
    M = RHO * V_ex                  # 150.0 kg
    Iyy = M * (0.25 * L) ** 2       # 84.375 kg*m^2 (exact match to lam_seakeeping/RESULTS.md)
    Ib = np.diag([M * (0.3 * B) ** 2, Iyy, Iyy])
    zG0 = 0.0                       # CG at design waterline (exact match to lam_seakeeping)

    xw, yw, sigw = build_wigley4_grid(L, delta, h)
    Nx, Ny, Nz = len(xw), len(yw), len(sigw)
    print(f"\n================ TEST 3.6: WIGLEY IV HEAD-WAVE SEAKEEPING (L=3m, Fr=0.20, delta={delta*1e3:.0f}mm, {Nx}x{Ny}x{Nz}={Nx*Ny*Nz//1000}k) ================")

    t_b0 = time.perf_counter()
    wb = bake_wigley_custom_brick(L, B, T, fine_spacing=brick_h, z_deck=0.25)
    print(f"  Baked Wigley IV brick (h_fine={brick_h*1e3:.1f}mm) in {time.perf_counter() - t_b0:.2f}s  |  M={M:.1f} kg  Iyy={Iyy:.3f} kg*m^2  U={U:.4f} m/s")

    nu = relaxation_coeff(xw, yw, nu_max=10.0, xmin=4.5, xmax=4.5, ymin=2.0, ymax=2.0)

    # 1. Calm-water tare (sinkage, trim, calm resistance)
    dt = 0.015 if delta >= 0.045 else 0.010
    sim_c = MetalCoupledSim(
        lib, xw, yw, sigw, h, wb,
        mass=M, Ib=Ib, xG0=(0.0, 0.0, zG0), pivot=(0.0, 0.0, zG0),
        dof_mode=(DOF_FIXED, DOF_FIXED, DOF_FREE, DOF_FIXED, DOF_FREE, DOF_FIXED),
        nu=nu, upwind=1.0, rtol=2e-7, max_it=30, use_cross=1,
    )
    sim_c.set_state(np.zeros((Nx, Ny)), np.zeros((Nx, Ny)), (0.0, 0.0, zG0))
    t_calm = 6.0
    n_calm = round(t_calm / dt)
    t_c = 0.0
    c_R, c_z, c_th = [], [], []
    t0_c = time.perf_counter()
    for step in range(1, n_calm + 1):
        sim_c.rk4_step(t_c, dt, u_inf=U, t_ramp=1.0)
        t_c += dt
        if t_c >= t_calm - 2.5:
            rep = sim_c.get_report()
            c_R.append(-rep["Ftot"][0])
            c_z.append(rep["xG"][2] - zG0)
            c_th.append(quat_pitch_rad(rep["q"]))
    wall_c = time.perf_counter() - t0_c
    R_calm = float(np.mean(c_R))
    z_calm = float(np.mean(c_z))
    th_calm = float(np.mean(c_th))
    eta_calm = sim_c.get_report()["eta"]
    phiS_calm = sim_c.get_report()["phiS"]
    xG_calm = sim_c.get_report()["xG"]
    q_calm = sim_c.get_report()["q"]
    sim_c.close()
    print(
        f"  [Calm tare, {n_calm} steps in {wall_c:.1f}s ({wall_c*1e3/n_calm:.1f} ms/step)] "
        f"R_calm={R_calm:.3f} N  sinkage={z_calm*1e3:+.2f} mm (HW/SK ref: -7.2/-7.3 mm)  trim={math.degrees(th_calm):+.3f} deg"
    )

    # 2. Regular head-wave cases
    # Reference table from HULLWAVE_COMPARISON.md: (hw_heave, hw_pitch, hw_saw, sk_heave, sk_pitch, sk_saw)
    refs = {
        1.00: (0.85, 1.01, 7.5, 0.74, 0.91, 5.6),
        1.25: (0.68, 1.16, 2.5, 0.73, 1.05, 1.7),
        1.50: (0.71, 1.04, 0.6, 0.70, 1.02, 0.25),
    }
    rows = []
    for lam_L in ratios:
        lam = lam_L * L
        k = 2.0 * math.pi / lam
        w0 = math.sqrt(GRAV * k * math.tanh(k * h))
        we = w0 + k * U
        Te = 2.0 * math.pi / we
        t_fade = 1.0 * Te
        t_tot = t_fade + n_periods * Te
        # Step size: at least 50 steps per encounter period and <= 0.015s
        dt_w = min(dt, Te / 60.0)
        nsteps = round(t_tot / dt_w)
        dt_w = t_tot / nsteps

        sim = MetalCoupledSim(
            lib, xw, yw, sigw, h, wb,
            mass=M, Ib=Ib, xG0=(0.0, 0.0, zG0), pivot=(0.0, 0.0, zG0),
            dof_mode=(DOF_FIXED, DOF_FIXED, DOF_FREE, DOF_FIXED, DOF_FREE, DOF_FIXED),
            nu=nu, upwind=1.0, rtol=2e-7, max_it=80, use_cross=1,
        )
        # Start from settled calm-water state at t = 0 (frame already at full speed U -> t_ramp = 0)
        sim.set_state(eta_calm, phiS_calm, xG_calm, q=q_calm)
        sim.set_wave(amp=amp_w, k=k, omega=w0, beta=math.pi, phase=0.0, t_wave=0.0, fade_dur=t_fade)
        sim.superpose_wave(t=0.0, s_frame=0.0)

        t_w = 0.0
        ts, zs, ths, Rs = [], [], [], []
        t0_w = time.perf_counter()
        # Sample last 3 full encounter periods for exact Fourier harmonic fit
        t_win0 = t_tot - 3.0 * Te
        for step in range(1, nsteps + 1):
            try:
                sim.rk4_step(t_w, dt_w, u_inf=U, t_ramp=0.0)
            except RuntimeError as ex:
                rep = sim.get_report()
                print(
                    f"  !! FAULT at lam/L={lam_L:.2f} step={step}/{nsteps} t={t_w:.3f}s (t_fade={t_fade:.3f}s): {ex}\n"
                    f"     |eta|_max={np.max(np.abs(rep['eta'])):.4e}  heave={rep['xG'][2]*1e3:+.2f}mm  "
                    f"pitch={math.degrees(quat_pitch_rad(rep['q'])):+.3f}deg  "
                    f"vG={rep['vG']}  om={rep['omega']}  a={rep['a']}\n"
                    f"     F0={rep['F0']}  A33={rep['A'][2,2]:.2f}  A55={rep['A'][4,4]:.2f}"
                )
                raise
            t_w += dt_w
            if step % max(1, nsteps // 12) == 0:
                rep = sim.get_report()
                print(
                    f"    [lam/L={lam_L:.2f} step {step:3d}/{nsteps} t={t_w:5.2f}s] "
                    f"|eta|_max={np.max(np.abs(rep['eta']))*1e3:5.1f}mm  "
                    f"heave={(rep['xG'][2]-zG0)*1e3:+6.2f}mm  pitch={math.degrees(quat_pitch_rad(rep['q'])):+6.3f}deg  "
                    f"R={-rep['Ftot'][0]:+6.2f}N  A33={rep['A'][2,2]:.1f}  A55={rep['A'][4,4]:.1f}"
                )
            if t_w >= t_win0 - 1e-9:
                rep = sim.get_report()
                ts.append(t_w)
                zs.append(rep["xG"][2] - zG0)
                ths.append(quat_pitch_rad(rep["q"]))
                Rs.append(-rep["Ftot"][0])
        wall_w = time.perf_counter() - t0_w
        tm_w = sim.get_report()["tm"]
        sim.close()

        ts_a = np.array(ts)
        M_fit = np.column_stack([np.ones_like(ts_a), np.cos(we * ts_a), np.sin(we * ts_a)])
        cz, *_ = np.linalg.lstsq(M_fit, np.array(zs), rcond=None)
        cth, *_ = np.linalg.lstsq(M_fit, np.array(ths), rcond=None)
        z_amp = math.hypot(cz[1], cz[2])
        th_amp = math.hypot(cth[1], cth[2])
        heave_rao = z_amp / amp_w
        pitch_rao = th_amp / (k * amp_w)
        R_mean = float(np.mean(Rs))
        dR_aw = R_mean - R_calm
        sigma_aw = dR_aw / (RHO * GRAV * (amp_w ** 2) * (B ** 2) / L)
        ms_st = wall_w * 1e3 / nsteps
        rows.append((lam_L, we, heave_rao, pitch_rao, sigma_aw, wall_w, ms_st, int(tm_w[6]), int(tm_w[7])))
        ref_s = ""
        if lam_L in refs:
            hh, hp, hs, sh, sp, ss = refs[lam_L]
            ref_s = f" | HW=({hh:.2f}, {hp:.2f}, {hs:.1f}) SK=({sh:.2f}, {sp:.2f}, {ss:.1f})"
            assert abs(heave_rao / hh - 1.0) <= 0.20, f"lam/L={lam_L} heave RAO {heave_rao:.3f} vs HW {hh:.2f}"
            assert abs(pitch_rao / hp - 1.0) <= 0.20, f"lam/L={lam_L} pitch RAO {pitch_rao:.3f} vs HW {hp:.2f}"
            assert math.isfinite(sigma_aw) and sigma_aw > 0.0, f"lam/L={lam_L} invalid sigma_aw={sigma_aw}"
        assert int(tm_w[6]) == 0, f"lam/L={lam_L} had {int(tm_w[6])}/{int(tm_w[7])} unconverged PCG solves"
        print(
            f"  [lam/L={lam_L:.2f}, Te={Te:.3f}s, {nsteps} steps in {wall_w:.1f}s ({ms_st:.1f} ms/step), unconv_pcg={int(tm_w[6])}/{int(tm_w[7])}] "
            f"heave={heave_rao:.3f}  pitch={pitch_rao:.3f}  sigma_aw={sigma_aw:+.2f} (dR={dR_aw:+.2f}N){ref_s}"
        )

    print("\n================ WIGLEY IV HEAD-WAVE RAO COMPARISON ================")
    print(f"  {'lam/L':>5s} | {'Metric':>10s} | {'CutCell RK4':>11s} | {'HullWave':>9s} | {'Seakeeping':>10s} | {'Wall':>7s} | {'UnconvPCG':>10s}")
    for lam_L, _, hr, pr, saw, wall_w, _, n_nc, n_sl in rows:
        hh, hp, hs, sh, sp, ss = refs.get(lam_L, (float("nan"),) * 6)
        print(f"  {lam_L:5.2f} | {'heave RAO':>10s} | {hr:11.3f} | {hh:9.2f} | {sh:10.2f} | {wall_w:6.1f}s | {n_nc:4d}/{n_sl:<5d}")
        print(f"  {'':>5s} | {'pitch RAO':>10s} | {pr:11.3f} | {hp:9.2f} | {sp:10.2f} |")
        print(f"  {'':>5s} | {'sigma_aw':>10s} | {saw:11.2f} | {hs:9.1f} | {ss:10.1f} |")


def main():
    ap = argparse.ArgumentParser(description="Milestone 3 Cut-Cell 6-DOF Coupled Acceleration-Potential & Seakeeping Validation.")
    ap.add_argument("--skip-unit", action="store_true")
    ap.add_argument("--wigley-free", action="store_true")
    ap.add_argument("--wigley4-waves", action="store_true")
    ap.add_argument("--ratios", type=float, nargs="+", default=[1.00, 1.25, 1.50])
    ap.add_argument("--delta", type=float, default=0.05)
    ap.add_argument("--brick-h", type=float, default=0.0025)
    ap.add_argument("--t-end", type=float, default=9.0)
    ap.add_argument("--n-periods", type=int, default=8)
    ap.add_argument("--build-dir", default="/tmp/hw_coupled_metal_lib")
    args = ap.parse_args()

    lam_bin = find_lam_bin(ROOT)
    print(f"Using lam CLI: {lam_bin}")
    lib = build_metal_coupled_lib(lam_bin, args.build_dir)

    if not args.skip_unit:
        run_accel_unit_tests(lib)
    if args.wigley_free:
        run_wigley_free_trim(lib, delta=0.04, fn=0.30, t_end=args.t_end, brick_h=args.brick_h)
    if args.wigley4_waves:
        run_wigley4_seakeeping(lib, ratios=args.ratios, delta=args.delta, amp_w=0.02, brick_h=0.005, n_periods=args.n_periods)


if __name__ == "__main__":
    main()
