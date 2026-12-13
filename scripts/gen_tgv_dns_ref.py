#!/usr/bin/env python3
"""
Reproducible 3D Taylor-Green Vortex (Re = 1600) Spectral DNS Reference Generator
(`lam_les/tgv_dns_re1600_ref.json`).

Uses the exact reflection-symmetry ("impermeable-box") cosine/sine basis of
Brachet et al. (1983, J. Fluid Mech. 130, 411-452) on [0, pi]^3 with M^3 midpoint
collocation nodes (default M = 128, identically equivalent to a N_full^3 = 256^3
periodic Fourier pseudo-spectral simulation on [0, 2*pi)^3 with 8x lower memory
and compute), 4th-order Integrating-Factor Runge-Kutta (IF-RK4) time integration,
and Orszag 2/3-rule spherical/cubic dealiasing (or optional 36th-order Hou-Li
filtering).

Compiles an embedded self-contained IEEE-754 float64 C99 spectral solver via
`cc -O3` (using Grand Central Dispatch `dispatch_apply` multithreading on macOS)
and validates round-trip transform accuracy + t*=0 analytical energy/enstrophy
before integrating t* in [0, 16].

Literature benchmark at Re = 1600 (van Rees et al. 2011, J. Comput. Phys. 230,
2794-2805; NASA HiOCFD Case C3.3 512^3 spectral DNS; Dairay et al. 2017):
  - Initial kinetic energy : E_k(0) = 0.125
  - Initial enstrophy      : E(0)   = 0.375  ->  2*nu*E(0) = 0.00046875
  - Peak dissipation rate  : -dE_k/dt* ~= 0.0126 at t* ~= 9.0 - 9.1
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
DEFAULT_OUT = os.path.join(ROOT, "lam_les", "tgv_dns_re1600_ref.json")

C_SOLVER_SRC = r"""
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846264338327950288
#endif

typedef struct {
    int M;           /* Half-box grid size on [0, pi]^3 (equiv. N_full = 2*M on [0, 2*pi)^3) */
    int N2;          /* 2 * M */
    int log2N2;
    int k_limit;     /* Active spectral prefix length (M for Hou-Li, 2*M/3 + 1 for 2/3-rule) */
    int *bitrev;     /* [2*M] bit-reversal permutation */
    double *tw_re;   /* [2*M] precomputed cos(-2*pi*k/(2*M)) */
    double *tw_im;   /* [2*M] precomputed sin(-2*pi*k/(2*M)) */
    double *sh_re;   /* [M] cos(-pi*k/(2*M)) half-cell midpoint shift */
    double *sh_im;   /* [M] sin(-pi*k/(2*M)) half-cell midpoint shift */
    double *filt1d;  /* [M] 1D spectral dealiasing / filter weight */
#ifdef __APPLE__
    FFTSetupD vdsp_setup;
#endif
} SpectralPlan;

static void init_plan(SpectralPlan *p, int M, int use_hou_li) {
    p->M = M;
    int N2 = 2 * M;
    p->N2 = N2;
    int lg = 0;
    while ((1 << lg) < N2) lg++;
    if ((1 << lg) != N2) {
        fprintf(stderr, "Error: 2*M = %d must be a power of two.\n", N2);
        exit(1);
    }
    p->log2N2 = lg;
    p->bitrev = (int *)malloc((size_t)N2 * sizeof(int));
    p->tw_re = (double *)malloc((size_t)N2 * sizeof(double));
    p->tw_im = (double *)malloc((size_t)N2 * sizeof(double));
    p->sh_re = (double *)malloc((size_t)M * sizeof(double));
    p->sh_im = (double *)malloc((size_t)M * sizeof(double));
    p->filt1d = (double *)malloc((size_t)M * sizeof(double));

    for (int i = 0; i < N2; i++) {
        int r = 0;
        for (int b = 0; b < lg; b++) {
            r = (r << 1) | ((i >> b) & 1);
        }
        p->bitrev[i] = r;
        double ang = -2.0 * M_PI * (double)i / (double)N2;
        p->tw_re[i] = cos(ang);
        p->tw_im[i] = sin(ang);
    }
    int k_cut = (2 * M) / 3;
    p->k_limit = use_hou_li ? M : (k_cut + 1);
    for (int k = 0; k < M; k++) {
        double sang = -0.5 * M_PI * (double)k / (double)M;
        p->sh_re[k] = cos(sang);
        p->sh_im[k] = sin(sang);
        if (use_hou_li) {
            double eta = (double)k / (double)M;
            p->filt1d[k] = exp(-36.0 * pow(eta, 36.0));
        } else {
            p->filt1d[k] = (k <= k_cut) ? 1.0 : 0.0;
        }
    }
#ifdef __APPLE__
    p->vdsp_setup = vDSP_create_fftsetupD((vDSP_Length)lg, kFFTRadix2);
#endif
}

static void free_plan(SpectralPlan *p) {
#ifdef __APPLE__
    if (p->vdsp_setup) vDSP_destroy_fftsetupD(p->vdsp_setup);
#endif
    free(p->bitrev);
    free(p->tw_re);
    free(p->tw_im);
    free(p->sh_re);
    free(p->sh_im);
    free(p->filt1d);
}

/* In-place radix-2 forward DFT: X_k = sum_{n=0}^{N2-1} x_n exp(-i 2*pi*k*n / N2) */
static inline void fft_c2c_fwd(const SpectralPlan *p, double *re, double *im) {
#ifdef __APPLE__
    DSPDoubleSplitComplex split = {re, im};
    vDSP_fft_zipD(p->vdsp_setup, &split, 1, (vDSP_Length)p->log2N2, FFT_FORWARD);
#else
    const int N2 = p->N2;
    const int *br = p->bitrev;
    for (int i = 0; i < N2; i++) {
        int j = br[i];
        if (j > i) {
            double tr = re[i]; re[i] = re[j]; re[j] = tr;
            double ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    for (int len = 2; len <= N2; len <<= 1) {
        int half = len >> 1;
        int step = N2 / len;
        for (int base = 0; base < N2; base += len) {
            for (int j = 0; j < half; j++) {
                int tw = j * step;
                double wr = p->tw_re[tw];
                double wi = p->tw_im[tw];
                int u = base + j;
                int v = u + half;
                double vr = re[v] * wr - im[v] * wi;
                double vi = re[v] * wi + im[v] * wr;
                re[v] = re[u] - vr;
                im[v] = im[u] - vi;
                re[u] += vr;
                im[u] += vi;
            }
        }
    }
#endif
}

/*
 * 1D Cosine / Sine transforms on midpoint grid x_j = pi*(j + 0.5)/M (j = 0..M-1):
 *   parity == 0 (Cosine / Even): f_j = sum_{k=0}^{M-1} c_k cos(k * x_j)
 *   parity == 1 (Sine   / Odd ): g_j = sum_{k=1}^{M-1} s_k sin(k * x_j)  (s_0 = 0)
 */
static inline void fwd_1d(const SpectralPlan *p, const double *in, double *out, int parity, double *re, double *im) {
    const int M = p->M;
    const int N2 = p->N2;
    const double invM = 1.0 / (double)M;
    if (parity == 0) {
        for (int j = 0; j < M; j++) {
            double v = in[j];
            re[j] = v;
            im[j] = 0.0;
            re[N2 - 1 - j] = v;
            im[N2 - 1 - j] = 0.0;
        }
        fft_c2c_fwd(p, re, im);
        out[0] = 0.5 * invM * re[0];
        for (int k = 1; k < M; k++) {
            /* Re(Y_k * exp(-i*pi*k/(2M))) / M */
            out[k] = invM * (re[k] * p->sh_re[k] - im[k] * p->sh_im[k]);
        }
    } else {
        for (int j = 0; j < M; j++) {
            double v = in[j];
            re[j] = v;
            im[j] = 0.0;
            re[N2 - 1 - j] = -v;
            im[N2 - 1 - j] = 0.0;
        }
        fft_c2c_fwd(p, re, im);
        out[0] = 0.0;
        for (int k = 1; k < M; k++) {
            /* -Im(Y_k * exp(-i*pi*k/(2M))) / M */
            out[k] = -invM * (re[k] * p->sh_im[k] + im[k] * p->sh_re[k]);
        }
    }
}

static inline void inv_1d(const SpectralPlan *p, const double *in, double *out, int parity, double *re, double *im) {
    const int M = p->M;
    const int N2 = p->N2;
    if (parity == 0) {
        re[0] = in[0];
        im[0] = 0.0;
        for (int k = 1; k < M; k++) {
            double ck = in[k];
            re[k] = ck * p->sh_re[k];
            im[k] = ck * p->sh_im[k];
        }
        for (int k = M; k < N2; k++) {
            re[k] = 0.0;
            im[k] = 0.0;
        }
        fft_c2c_fwd(p, re, im);
        for (int j = 0; j < M; j++) {
            out[j] = re[j];
        }
    } else {
        re[0] = 0.0;
        im[0] = 0.0;
        for (int k = 1; k < M; k++) {
            double sk = in[k];
            re[k] = sk * p->sh_re[k];
            im[k] = sk * p->sh_im[k];
        }
        for (int k = M; k < N2; k++) {
            re[k] = 0.0;
            im[k] = 0.0;
        }
        fft_c2c_fwd(p, re, im);
        for (int j = 0; j < M; j++) {
            out[j] = -im[j];
        }
    }
}

static void parallel_for_M(int M, void *ctx, void (*fn)(void *, int)) {
#ifdef __APPLE__
    dispatch_apply((size_t)M, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t idx) {
        fn(ctx, (int)idx);
    });
#else
    for (int idx = 0; idx < M; idx++) {
        fn(ctx, idx);
    }
#endif
}

typedef struct {
    const SpectralPlan *p;
    double *buf;
    int parity;
    int inverse;
} AxisJob;

static void run_axis_z(void *vctx, int ix) {
    AxisJob *job = (AxisJob *)vctx;
    const SpectralPlan *p = job->p;
    const int M = p->M;
    const int y_lim = p->k_limit;
    double re[512], im[512], line_in[256], line_out[256];
    for (int iy = 0; iy < y_lim; iy++) {
        size_t base = ((size_t)ix * (size_t)M + (size_t)iy) * (size_t)M;
        for (int iz = 0; iz < M; iz++) line_in[iz] = job->buf[base + (size_t)iz];
        if (job->inverse) inv_1d(p, line_in, line_out, job->parity, re, im);
        else              fwd_1d(p, line_in, line_out, job->parity, re, im);
        for (int iz = 0; iz < M; iz++) job->buf[base + (size_t)iz] = line_out[iz];
    }
}

static void run_axis_y(void *vctx, int ix) {
    AxisJob *job = (AxisJob *)vctx;
    const SpectralPlan *p = job->p;
    const int M = p->M;
    double re[512], im[512], line_in[256], line_out[256];
    for (int iz = 0; iz < M; iz++) {
        size_t base_x = (size_t)ix * (size_t)M * (size_t)M + (size_t)iz;
        for (int iy = 0; iy < M; iy++) line_in[iy] = job->buf[base_x + (size_t)iy * (size_t)M];
        if (job->inverse) inv_1d(p, line_in, line_out, job->parity, re, im);
        else              fwd_1d(p, line_in, line_out, job->parity, re, im);
        for (int iy = 0; iy < M; iy++) job->buf[base_x + (size_t)iy * (size_t)M] = line_out[iy];
    }
}

static void run_axis_x(void *vctx, int iy) {
    AxisJob *job = (AxisJob *)vctx;
    const SpectralPlan *p = job->p;
    const int M = p->M;
    const size_t stride_x = (size_t)M * (size_t)M;
    double re[512], im[512], tile[8][256], line_out[256];
    for (int iz0 = 0; iz0 < M; iz0 += 8) {
        int bmax = (iz0 + 8 <= M) ? 8 : (M - iz0);
        for (int ix = 0; ix < M; ix++) {
            size_t row = (size_t)ix * stride_x + (size_t)iy * (size_t)M + (size_t)iz0;
            for (int b = 0; b < bmax; b++) {
                tile[b][ix] = job->buf[row + (size_t)b];
            }
        }
        for (int b = 0; b < bmax; b++) {
            if (job->inverse) inv_1d(p, tile[b], line_out, job->parity, re, im);
            else              fwd_1d(p, tile[b], line_out, job->parity, re, im);
            memcpy(tile[b], line_out, (size_t)M * sizeof(double));
        }
        for (int ix = 0; ix < M; ix++) {
            size_t row = (size_t)ix * stride_x + (size_t)iy * (size_t)M + (size_t)iz0;
            for (int b = 0; b < bmax; b++) {
                job->buf[row + (size_t)b] = tile[b][ix];
            }
        }
    }
}

static void transform_3d(const SpectralPlan *p, const double *src, double *dst, int px, int py, int pz, int inverse) {
    size_t n3 = (size_t)p->M * (size_t)p->M * (size_t)p->M;
    if (src != dst) memcpy(dst, src, n3 * sizeof(double));
    AxisJob jx = {p, dst, px, inverse};
    AxisJob jy = {p, dst, py, inverse};
    AxisJob jz = {p, dst, pz, inverse};
    if (inverse) {
        /* Input is dealiased spectral: planes kx >= k_limit and ky >= k_limit are already 0 */
        parallel_for_M(p->k_limit, &jz, run_axis_z);
        parallel_for_M(p->k_limit, &jy, run_axis_y);
        parallel_for_M(p->M, &jx, run_axis_x);
    } else {
        /* Forward x -> kx, then only retained kx < k_limit planes need y -> ky and z -> kz */
        parallel_for_M(p->M, &jx, run_axis_x);
        if (p->k_limit < p->M) {
            size_t off = (size_t)p->k_limit * (size_t)p->M * (size_t)p->M;
            memset(dst + off, 0, (n3 - off) * sizeof(double));
        }
        parallel_for_M(p->k_limit, &jy, run_axis_y);
        if (p->k_limit < p->M) {
            for (int kx = 0; kx < p->k_limit; kx++) {
                size_t off = ((size_t)kx * (size_t)p->M + (size_t)p->k_limit) * (size_t)p->M;
                memset(dst + off, 0, (size_t)(p->M - p->k_limit) * (size_t)p->M * sizeof(double));
            }
        }
        parallel_for_M(p->k_limit, &jz, run_axis_z);
    }
}

static void apply_filter_and_project(const SpectralPlan *p, double *uhx, double *uhy, double *uhz) {
    const int M = p->M;
    for (int kx = 0; kx < M; kx++) {
        double fx = p->filt1d[kx];
        for (int ky = 0; ky < M; ky++) {
            double fxy = fx * p->filt1d[ky];
            for (int kz = 0; kz < M; kz++) {
                size_t idx = ((size_t)kx * (size_t)M + (size_t)ky) * (size_t)M + (size_t)kz;
                double w = fxy * p->filt1d[kz];
                double vx = (kx == 0) ? 0.0 : uhx[idx] * w;
                double vy = (ky == 0) ? 0.0 : uhy[idx] * w;
                double vz = (kz == 0) ? 0.0 : uhz[idx] * w;
                int k2 = kx * kx + ky * ky + kz * kz;
                if (k2 > 0) {
                    double div = (double)kx * vx + (double)ky * vy + (double)kz * vz;
                    double fac = div / (double)k2;
                    vx -= (double)kx * fac;
                    vy -= (double)ky * fac;
                    vz -= (double)kz * fac;
                } else {
                    vx = vy = vz = 0.0;
                }
                uhx[idx] = vx;
                uhy[idx] = vy;
                uhz[idx] = vz;
            }
        }
    }
}

/*
 * Computes rotational convective RHS N(u_hat) = P(Filter(FFT(u x omega)))
 * Input:  uhx (S,C,C), uhy (C,S,C), uhz (C,C,S) [already filtered & divergence-free]
 * Output: nhx (S,C,C), nhy (C,S,C), nhz (C,C,S)
 */
static void compute_nonlinear_rhs(
    const SpectralPlan *p,
    const double *uhx, const double *uhy, const double *uhz,
    double *nhx, double *nhy, double *nhz,
    double *ux, double *uy, double *uz,
    double *wx, double *wy, double *wz
) {
    const int M = p->M;
    const size_t n3 = (size_t)M * (size_t)M * (size_t)M;

    /* Spectral vorticity:
     *   wx_hat (C,S,S) = kz * uhy - ky * uhz
     *   wy_hat (S,C,S) = kx * uhz - kz * uhx
     *   wz_hat (S,S,C) = ky * uhx - kx * uhy
     */
    for (int kx = 0; kx < M; kx++) {
        for (int ky = 0; ky < M; ky++) {
            for (int kz = 0; kz < M; kz++) {
                size_t idx = ((size_t)kx * (size_t)M + (size_t)ky) * (size_t)M + (size_t)kz;
                double vx = uhx[idx], vy = uhy[idx], vz = uhz[idx];
                wx[idx] = (ky == 0 || kz == 0) ? 0.0 : ((double)kz * vy - (double)ky * vz);
                wy[idx] = (kx == 0 || kz == 0) ? 0.0 : ((double)kx * vz - (double)kz * vx);
                wz[idx] = (kx == 0 || ky == 0) ? 0.0 : ((double)ky * vx - (double)kx * vy);
            }
        }
    }

    /* Inverse transform u and omega to physical midpoint grid [0, pi]^3 */
    transform_3d(p, uhx, ux, 1, 0, 0, 1);
    transform_3d(p, uhy, uy, 0, 1, 0, 1);
    transform_3d(p, uhz, uz, 0, 0, 1, 1);

    transform_3d(p, wx, wx, 0, 1, 1, 1);
    transform_3d(p, wy, wy, 1, 0, 1, 1);
    transform_3d(p, wz, wz, 1, 1, 0, 1);

    /* Lamb cross product F = u x omega in physical space */
    for (size_t i = 0; i < n3; i++) {
        double vx = ux[i], vy = uy[i], vz = uz[i];
        double ox = wx[i], oy = wy[i], oz = wz[i];
        nhx[i] = vy * oz - vz * oy;
        nhy[i] = vz * ox - vx * oz;
        nhz[i] = vx * oy - vy * ox;
    }

    /* Forward transform F back to spectral space & apply dealiasing + Leray projection */
    transform_3d(p, nhx, nhx, 1, 0, 0, 0);
    transform_3d(p, nhy, nhy, 0, 1, 0, 0);
    transform_3d(p, nhz, nhz, 0, 0, 1, 0);

    apply_filter_and_project(p, nhx, nhy, nhz);
}

static void measure_diagnostics(
    const SpectralPlan *p,
    const double *uhx, const double *uhy, const double *uhz,
    double *ux, double *uy, double *uz,
    double *wx, double *wy, double *wz,
    double *out_ek, double *out_enst
) {
    const int M = p->M;
    const size_t n3 = (size_t)M * (size_t)M * (size_t)M;
    for (int kx = 0; kx < M; kx++) {
        for (int ky = 0; ky < M; ky++) {
            for (int kz = 0; kz < M; kz++) {
                size_t idx = ((size_t)kx * (size_t)M + (size_t)ky) * (size_t)M + (size_t)kz;
                double vx = uhx[idx], vy = uhy[idx], vz = uhz[idx];
                wx[idx] = (ky == 0 || kz == 0) ? 0.0 : ((double)kz * vy - (double)ky * vz);
                wy[idx] = (kx == 0 || kz == 0) ? 0.0 : ((double)kx * vz - (double)kz * vx);
                wz[idx] = (kx == 0 || ky == 0) ? 0.0 : ((double)ky * vx - (double)kx * vy);
            }
        }
    }
    transform_3d(p, uhx, ux, 1, 0, 0, 1);
    transform_3d(p, uhy, uy, 0, 1, 0, 1);
    transform_3d(p, uhz, uz, 0, 0, 1, 1);
    transform_3d(p, wx, wx, 0, 1, 1, 1);
    transform_3d(p, wy, wy, 1, 0, 1, 1);
    transform_3d(p, wz, wz, 1, 1, 0, 1);

    double sum_u2 = 0.0;
    double sum_w2 = 0.0;
    for (size_t i = 0; i < n3; i++) {
        sum_u2 += ux[i] * ux[i] + uy[i] * uy[i] + uz[i] * uz[i];
        sum_w2 += wx[i] * wx[i] + wy[i] * wy[i] + wz[i] * wz[i];
    }
    *out_ek = 0.5 * sum_u2 / (double)n3;
    *out_enst = 0.5 * sum_w2 / (double)n3;
}

int main(int argc, char **argv) {
    if (argc < 6) {
        fprintf(stderr, "Usage: %s <M_half> <Re> <dt> <substeps_per_sample> <use_hou_li>\n", argv[0]);
        return 1;
    }
    int M = atoi(argv[1]);
    double Re = atof(argv[2]);
    double dt = atof(argv[3]);
    int substeps = atoi(argv[4]);
    int use_hou_li = atoi(argv[5]);
    if (M > 256) {
        fprintf(stderr, "Error: M=%d exceeds static line buffer limit 256.\n", M);
        return 1;
    }

    double nu = 1.0 / Re;
    SpectralPlan plan;
    init_plan(&plan, M, use_hou_li);
    size_t n3 = (size_t)M * (size_t)M * (size_t)M;

    double *uhx = (double *)calloc(n3, sizeof(double));
    double *uhy = (double *)calloc(n3, sizeof(double));
    double *uhz = (double *)calloc(n3, sizeof(double));

    double *thx = (double *)calloc(n3, sizeof(double));
    double *thy = (double *)calloc(n3, sizeof(double));
    double *thz = (double *)calloc(n3, sizeof(double));

    double *k1x = (double *)calloc(n3, sizeof(double)), *k1y = (double *)calloc(n3, sizeof(double)), *k1z = (double *)calloc(n3, sizeof(double));
    double *k2x = (double *)calloc(n3, sizeof(double)), *k2y = (double *)calloc(n3, sizeof(double)), *k2z = (double *)calloc(n3, sizeof(double));
    double *k3x = (double *)calloc(n3, sizeof(double)), *k3y = (double *)calloc(n3, sizeof(double)), *k3z = (double *)calloc(n3, sizeof(double));
    double *k4x = (double *)calloc(n3, sizeof(double)), *k4y = (double *)calloc(n3, sizeof(double)), *k4z = (double *)calloc(n3, sizeof(double));

    double *ux = (double *)calloc(n3, sizeof(double)), *uy = (double *)calloc(n3, sizeof(double)), *uz = (double *)calloc(n3, sizeof(double));
    double *wx = (double *)calloc(n3, sizeof(double)), *wy = (double *)calloc(n3, sizeof(double)), *wz = (double *)calloc(n3, sizeof(double));
    double *ehalf = (double *)malloc(n3 * sizeof(double));
    double *efull = (double *)malloc(n3 * sizeof(double));

    for (int kx = 0; kx < M; kx++) {
        for (int ky = 0; ky < M; ky++) {
            for (int kz = 0; kz < M; kz++) {
                size_t idx = ((size_t)kx * (size_t)M + (size_t)ky) * (size_t)M + (size_t)kz;
                double alpha = nu * (double)(kx * kx + ky * ky + kz * kz);
                double eh = exp(-0.5 * alpha * dt);
                ehalf[idx] = eh;
                efull[idx] = eh * eh;
            }
        }
    }

    /* Initialize physical TGV field u(x,y,z,0) on midpoint grid and verify round-trip transform */
    for (int ix = 0; ix < M; ix++) {
        double x = M_PI * ((double)ix + 0.5) / (double)M;
        for (int iy = 0; iy < M; iy++) {
            double y = M_PI * ((double)iy + 0.5) / (double)M;
            for (int iz = 0; iz < M; iz++) {
                double z = M_PI * ((double)iz + 0.5) / (double)M;
                size_t idx = ((size_t)ix * (size_t)M + (size_t)iy) * (size_t)M + (size_t)iz;
                ux[idx] = sin(x) * cos(y) * cos(z);
                uy[idx] = -cos(x) * sin(y) * cos(z);
                uz[idx] = 0.0;
            }
        }
    }
    transform_3d(&plan, ux, uhx, 1, 0, 0, 0);
    transform_3d(&plan, uy, uhy, 0, 1, 0, 0);
    transform_3d(&plan, uz, uhz, 0, 0, 1, 0);

    size_t idx111 = ((size_t)1 * (size_t)M + (size_t)1) * (size_t)M + (size_t)1;
    if (fabs(uhx[idx111] - 1.0) > 1e-13 || fabs(uhy[idx111] + 1.0) > 1e-13) {
        fprintf(stderr, "Self-test failed: uhx(1,1,1)=%.16f uhy(1,1,1)=%.16f\n", uhx[idx111], uhy[idx111]);
        return 2;
    }
    apply_filter_and_project(&plan, uhx, uhy, uhz);

    int n_samples = 64; /* t* = 0.00, 0.25, ..., 16.00 */
    double ek0 = 0.0, enst0 = 0.0;
    measure_diagnostics(&plan, uhx, uhy, uhz, ux, uy, uz, wx, wy, wz, &ek0, &enst0);
    if (fabs(ek0 - 0.125) > 1e-13 || fabs(enst0 - 0.375) > 1e-12) {
        fprintf(stderr, "Self-test failed at t*=0: ek=%.15f enst=%.15f\n", ek0, enst0);
        return 3;
    }
    printf("%.8f %.12f %.12f\n", 0.0, ek0, enst0);
    fflush(stdout);

    for (int s = 1; s <= n_samples; s++) {
        for (int step = 0; step < substeps; step++) {
            compute_nonlinear_rhs(&plan, uhx, uhy, uhz, k1x, k1y, k1z, ux, uy, uz, wx, wy, wz);
            for (size_t i = 0; i < n3; i++) {
                double eh = ehalf[i];
                thx[i] = eh * (uhx[i] + 0.5 * dt * k1x[i]);
                thy[i] = eh * (uhy[i] + 0.5 * dt * k1y[i]);
                thz[i] = eh * (uhz[i] + 0.5 * dt * k1z[i]);
            }
            compute_nonlinear_rhs(&plan, thx, thy, thz, k2x, k2y, k2z, ux, uy, uz, wx, wy, wz);
            for (size_t i = 0; i < n3; i++) {
                double eh = ehalf[i];
                thx[i] = eh * uhx[i] + 0.5 * dt * k2x[i];
                thy[i] = eh * uhy[i] + 0.5 * dt * k2y[i];
                thz[i] = eh * uhz[i] + 0.5 * dt * k2z[i];
            }
            compute_nonlinear_rhs(&plan, thx, thy, thz, k3x, k3y, k3z, ux, uy, uz, wx, wy, wz);
            for (size_t i = 0; i < n3; i++) {
                thx[i] = efull[i] * uhx[i] + dt * ehalf[i] * k3x[i];
                thy[i] = efull[i] * uhy[i] + dt * ehalf[i] * k3y[i];
                thz[i] = efull[i] * uhz[i] + dt * ehalf[i] * k3z[i];
            }
            compute_nonlinear_rhs(&plan, thx, thy, thz, k4x, k4y, k4z, ux, uy, uz, wx, wy, wz);
            double dt6 = dt / 6.0;
            for (size_t i = 0; i < n3; i++) {
                double ef = efull[i], eh = ehalf[i];
                uhx[i] = ef * uhx[i] + dt6 * (ef * k1x[i] + 2.0 * eh * (k2x[i] + k3x[i]) + k4x[i]);
                uhy[i] = ef * uhy[i] + dt6 * (ef * k1y[i] + 2.0 * eh * (k2y[i] + k3y[i]) + k4y[i]);
                uhz[i] = ef * uhz[i] + dt6 * (ef * k1z[i] + 2.0 * eh * (k2z[i] + k3z[i]) + k4z[i]);
            }
            apply_filter_and_project(&plan, uhx, uhy, uhz);
        }
        double t_now = (double)(s * substeps) * dt;
        double ek = 0.0, enst = 0.0;
        measure_diagnostics(&plan, uhx, uhy, uhz, ux, uy, uz, wx, wy, wz, &ek, &enst);
        printf("%.8f %.12f %.12f\n", t_now, ek, enst);
        fflush(stdout);
    }

    free_plan(&plan);
    return 0;
}
"""


def main():
    ap = argparse.ArgumentParser(description="Generate reproducible Re=1600 3D TGV spectral DNS reference.")
    ap.add_argument(
        "--half-grid",
        type=int,
        default=128,
        choices=[64, 128, 256],
        help="Symmetry half-box grid M on [0, pi]^3 (equiv. N_full = 2*M on [0, 2*pi)^3; default 128 -> 256^3 DNS).",
    )
    ap.add_argument("--re", type=float, default=1600.0, help="Taylor-Green Reynolds number (default 1600.0)")
    ap.add_argument(
        "--substeps",
        type=int,
        default=16,
        help="IF-RK4 substeps per dt*=0.25 output checkpoint (default 16 -> dt*=0.015625)",
    )
    ap.add_argument(
        "--dealias",
        choices=["two-thirds", "hou-li"],
        default="two-thirds",
        help="Spectral dealiasing rule (default: Orszag two-thirds k <= 2*M/3)",
    )
    ap.add_argument("--out", default=DEFAULT_OUT, help="Output JSON file path")
    args = ap.parse_args()

    M = args.half_grid
    n_full = 2 * M
    dt = 0.25 / args.substeps
    use_hou_li = 1 if args.dealias == "hou-li" else 0
    k_eff = M - 1 if use_hou_li else (2 * M) // 3

    print(
        f"Compiling & running {n_full}^3-equivalent ([0, pi]^3 M={M}^3 reflection-symmetric) "
        f"float64 IF-RK4 spectral DNS (Re={args.re:g}, dt*={dt:g}, dealias={args.dealias}, k_max={k_eff})..."
    )
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="lam_tgv_dns_", dir="/tmp") as tmpdir:
        c_path = os.path.join(tmpdir, "tgv_dns.c")
        bin_path = os.path.join(tmpdir, "tgv_dns")
        with open(c_path, "w", encoding="utf-8") as f:
            f.write(C_SOLVER_SRC)
        cc_cmd = [os.environ.get("CC", "cc")]
        clt_clang = "/Library/Developer/CommandLineTools/usr/bin/clang"
        clt_sdk = "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk"
        if "CC" not in os.environ and os.path.exists(clt_clang):
            cc_cmd = [clt_clang]
            if os.path.exists(clt_sdk):
                cc_cmd += ["-isysroot", clt_sdk]
        extra_flags = ["-framework", "Accelerate", "-Wno-deprecated-declarations"] if sys.platform == "darwin" else ["-lm"]
        subprocess.run(cc_cmd + ["-O3", c_path] + extra_flags + ["-o", bin_path], check=True)
        proc = subprocess.run(
            [bin_path, str(M), f"{args.re:.8f}", f"{dt:.12f}", str(args.substeps), str(use_hou_li)],
            capture_output=True,
            text=True,
            check=True,
        )

    raw_rows = []
    for line in proc.stdout.strip().splitlines():
        parts = line.split()
        if len(parts) == 3:
            raw_rows.append((float(parts[0]), float(parts[1]), float(parts[2])))

    if len(raw_rows) != 65:
        raise RuntimeError(f"Expected 65 DNS checkpoints (t*=0..16 by 0.25), got {len(raw_rows)}")

    # Compute -dEk/dt* via 4th-order interior finite differences (2nd-order at boundaries)
    # and compare directly against exact spectral molecular dissipation 2*nu*enstrophy:
    n_pts = len(raw_rows)
    eks = [r[1] for r in raw_rows]
    ts = [r[0] for r in raw_rows]
    series = []
    peak_eps = -1.0
    peak_eps_enst = -1.0
    peak_t_star = 0.0
    max_closure_gap = 0.0

    for i in range(n_pts):
        t_star, ek, enst = raw_rows[i]
        eps_enst = (2.0 / args.re) * enst
        h = ts[1] - ts[0]
        if i == 0:
            dedt = (-3.0 * eks[0] + 4.0 * eks[1] - eks[2]) / (2.0 * h)
        elif i == n_pts - 1:
            dedt = (3.0 * eks[-1] - 4.0 * eks[-2] + eks[-3]) / (2.0 * h)
        elif i == 1 or i == n_pts - 2:
            dedt = (eks[i + 1] - eks[i - 1]) / (2.0 * h)
        else:
            dedt = (-eks[i + 2] + 8.0 * eks[i + 1] - 8.0 * eks[i - 1] + eks[i - 2]) / (12.0 * h)
        eps_dns = -dedt
        max_closure_gap = max(max_closure_gap, abs(eps_dns - eps_enst))
        if eps_dns > peak_eps:
            peak_eps = eps_dns
            peak_t_star = t_star
        if eps_enst > peak_eps_enst:
            peak_eps_enst = eps_enst
        series.append(
            {
                "t_star": round(t_star, 4),
                "ek": round(ek, 8),
                "eps_enst": round(eps_enst, 8),
                "enst": round(enst, 8),
                "eps_dns": round(eps_dns, 8),
            }
        )

    elapsed = time.time() - t0
    dealias_desc = (
        f"Orszag 2/3-rule dealiasing (k_max={k_eff})"
        if args.dealias == "two-thirds"
        else f"Hou-Li 36th-order spectral filter (k_max={k_eff})"
    )
    payload = {
        "generator": "scripts/gen_tgv_dns_ref.py",
        "method": (
            f"{n_full}^3-equivalent ([0, pi]^3 M={M}^3 Brachet reflection-symmetric) "
            f"float64 Fourier-cosine/sine IF-RK4 Navier-Stokes DNS ({dealias_desc}, Re={args.re:g}, dt*={dt:g})"
        ),
        "equivalent_periodic_grid": n_full,
        "symmetry_half_grid": M,
        "dealiasing": args.dealias,
        "k_max_active": k_eff,
        "dt_star": dt,
        "reynolds_number": args.re,
        "peak_eps": round(peak_eps, 8),
        "peak_eps_enst": round(peak_eps_enst, 8),
        "peak_t_star": round(peak_t_star, 4),
        "max_energy_balance_residual": round(max_closure_gap, 8),
        "literature_512_dns_ref": {
            "source": "van Rees et al. (2011, JCP 230:2794-2805) / NASA HiOCFD Case C3.3 (512^3 spectral DNS)",
            "published_peak_eps": 0.0126,
            "published_peak_t_star": 9.0,
        },
        "series": series,
    }

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    rel_vs_lit = 100.0 * (peak_eps - 0.0126) / 0.0126
    print(
        f"Completed in {elapsed:.2f}s -> {args.out}\n"
        f"  peak -dEk/dt* = {peak_eps:.6f} (2*nu*E = {peak_eps_enst:.6f}, max balance gap = {max_closure_gap:.2e}) "
        f"at t* = {peak_t_star:.2f} ({rel_vs_lit:+.2f}% vs. van Rees 512^3 0.0126)"
    )


if __name__ == "__main__":
    main()
