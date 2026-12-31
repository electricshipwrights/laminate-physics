"""Shared ObjC/Metal driver preamble, C helpers, and Python solver utilities for HullWave Metal harnesses."""
from __future__ import annotations

import ctypes
import math
import os
import subprocess
import time
from typing import Callable, Sequence

import numpy as np

from lam_sim import _clang_cmd, _patch_metal_driver_for_batching, emit_read_val, emit_write_val, parse_metal_abi

HW_METAL_PREAMBLE_M = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define HW_DECL_KERNEL(name) \
    extern int name##_init(void*); \
    extern int name##_run(void*, void*, const int32_t*, void**, const double*, double*)

static id<MTLDevice> g_dev = nil;
static id<MTLCommandQueue> g_queue = nil;
static int g_inited = 0;

static id<MTLBuffer> mk_buf(size_t nbytes) {
    return [g_dev newBufferWithLength:(nbytes > 0 ? nbytes : 4u) options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> mk_buf_copy(const void* data, size_t nbytes) {
    id<MTLBuffer> b = mk_buf(nbytes);
    if (data && nbytes > 0) memcpy([b contents], data, nbytes);
    return b;
}

static id<MTLBuffer> mk_buf_zero(size_t nbytes) {
    id<MTLBuffer> b = mk_buf(nbytes);
    if (nbytes > 0) memset([b contents], 0, nbytes);
    return b;
}

#define HW_INIT_GRID_DIMS(c, Nx_, Ny_, Nz_, P_, S_, C_) do { \
    (c)->Nx = (Nx_); (c)->Ny = (Ny_); (c)->Nz = (Nz_); \
    (c)->N = (Nx_) * (Ny_) * (Nz_); (c)->NF = (Nx_) * (Ny_); \
    (c)->d1[0] = ((Nx_) + 1) / 2; (c)->d1[1] = ((Ny_) + 1) / 2; (c)->d1[2] = ((Nz_) + 1) / 2; \
    (c)->d2[0] = ((c)->d1[0] + 1) / 2; (c)->d2[1] = ((c)->d1[1] + 1) / 2; (c)->d2[2] = ((c)->d1[2] + 1) / 2; \
    (c)->d3[0] = ((c)->d2[0] + 1) / 2; (c)->d3[1] = ((c)->d2[1] + 1) / 2; (c)->d3[2] = ((c)->d2[2] + 1) / 2; \
    (c)->d4[0] = ((c)->d3[0] + 1) / 2; (c)->d4[1] = ((c)->d3[1] + 1) / 2; (c)->d4[2] = ((c)->d3[2] + 1) / 2; \
    (c)->N1 = (c)->d1[0] * (c)->d1[1] * (c)->d1[2]; \
    (c)->N2 = (c)->d2[0] * (c)->d2[1] * (c)->d2[2]; \
    (c)->N3 = (c)->d3[0] * (c)->d3[1] * (c)->d3[2]; \
    (c)->N4 = (c)->d4[0] * (c)->d4[1] * (c)->d4[2]; \
    (c)->P = (P_); (c)->S = (S_); (c)->C = (C_); \
} while (0)

#define HW_ALLOC_COMMON_GRID_BUFS(c, x_, y_, sig_, sx_i_, sx_1_, sx_4_, sy_i_, sy_1_, sy_4_, nu_, pool_, slots_, coarse_) do { \
    (c)->bx = mk_buf_copy((x_), (size_t)(c)->Nx * 4u); \
    (c)->by = mk_buf_copy((y_), (size_t)(c)->Ny * 4u); \
    (c)->bsig = mk_buf_copy((sig_), (size_t)(c)->Nz * 4u); \
    (c)->bgrid_shape = mk_buf_zero((size_t)(c)->N * 4u); \
    (c)->bpool = mk_buf_copy((pool_), (size_t)(c)->P * 4u); \
    (c)->bslots = mk_buf_copy((slots_), (size_t)(c)->S * 4u); \
    (c)->bcoarse = mk_buf_copy((coarse_), (size_t)(c)->C * 4u); \
    (c)->bsx_idx = mk_buf_copy((sx_i_), (size_t)(c)->Nx * 5u * 4u); \
    (c)->bsx_d1  = mk_buf_copy((sx_1_), (size_t)(c)->Nx * 5u * 4u); \
    (c)->bsx_d4  = mk_buf_copy((sx_4_), (size_t)(c)->Nx * 5u * 4u); \
    (c)->bsy_idx = mk_buf_copy((sy_i_), (size_t)(c)->Ny * 5u * 4u); \
    (c)->bsy_d1  = mk_buf_copy((sy_1_), (size_t)(c)->Ny * 5u * 4u); \
    (c)->bsy_d4  = mk_buf_copy((sy_4_), (size_t)(c)->Ny * 5u * 4u); \
    (c)->bnu = mk_buf_copy((nu_), (size_t)(c)->NF * 4u); \
    (c)->betaT = mk_buf_zero((size_t)(c)->NF * 4u); \
    (c)->bphiT = mk_buf_zero((size_t)(c)->NF * 4u); \
    (c)->bcs1 = mk_buf_zero((size_t)(c)->N1 * 4u); \
    (c)->bcs2 = mk_buf_zero((size_t)(c)->N2 * 4u); \
    (c)->bcs3 = mk_buf_zero((size_t)(c)->N3 * 4u); \
    (c)->bcs4 = mk_buf_zero((size_t)(c)->N4 * 4u); \
    (c)->beta = mk_buf_zero((size_t)(c)->NF * 4u); \
    (c)->bphiS = mk_buf_zero((size_t)(c)->NF * 4u); \
    (c)->bwp = mk_buf_zero((size_t)(c)->NF * 20u); \
    (c)->bcut = mk_buf((size_t)(c)->N * 80u); \
    (c)->bop  = mk_buf((size_t)(c)->N * 40u); \
    (c)->bmg0 = mk_buf((size_t)(c)->N * 36u); \
    (c)->bmg1 = mk_buf((size_t)(c)->N1 * 36u); \
    (c)->bmg2 = mk_buf((size_t)(c)->N2 * 36u); \
    (c)->bmg3 = mk_buf((size_t)(c)->N3 * 36u); \
    (c)->bmg4 = mk_buf((size_t)(c)->N4 * 36u); \
    (c)->brhs = mk_buf((size_t)(c)->N * 4u); \
    (c)->bsol_tmp = mk_buf((size_t)(c)->N * 4u); \
    (c)->bphi = mk_buf_zero((size_t)(c)->N * 4u); \
    (c)->bfs_out = mk_buf((size_t)(c)->NF * 12u); \
} while (0)

#define HW_FREE_COMMON_GRID_BUFS(c) do { \
    (c)->bx = nil; (c)->by = nil; (c)->bsig = nil; (c)->bgrid_shape = nil; \
    (c)->bpool = nil; (c)->bslots = nil; (c)->bcoarse = nil; \
    (c)->bsx_idx = nil; (c)->bsx_d1 = nil; (c)->bsx_d4 = nil; \
    (c)->bsy_idx = nil; (c)->bsy_d1 = nil; (c)->bsy_d4 = nil; \
    (c)->bnu = nil; (c)->betaT = nil; (c)->bphiT = nil; \
    (c)->bcs1 = nil; (c)->bcs2 = nil; (c)->bcs3 = nil; (c)->bcs4 = nil; \
    (c)->beta = nil; (c)->bphiS = nil; (c)->bwp = nil; \
    (c)->bcut = nil; (c)->bop = nil; (c)->bmg0 = nil; \
    (c)->bmg1 = nil; (c)->bmg2 = nil; (c)->bmg3 = nil; (c)->bmg4 = nil; \
    (c)->brhs = nil; (c)->bsol_tmp = nil; (c)->bphi = nil; \
    (c)->bfs_out = nil; \
} while (0)

#define HW_RUN_WP_FILL(c, dp, qp, passes_, rc_) do { \
    if ((c)->has_hull) { \
        int32_t d_wp_[6] = { (c)->Nx, (c)->Ny, (c)->NF, (c)->P, (c)->S, (c)->C }; \
        double sc_wp_[37]; \
        sc_wp_[0] = (double)(c)->Nx; sc_wp_[1] = (double)(c)->Ny; \
        memcpy(sc_wp_ + 2, (c)->brick_meta, 35 * sizeof(double)); \
        void* b_wp_[8] = { \
            (__bridge void*)(c)->beta, (__bridge void*)(c)->bphiS, (__bridge void*)(c)->bx, (__bridge void*)(c)->by, \
            (__bridge void*)(c)->bpool, (__bridge void*)(c)->bslots, (__bridge void*)(c)->bcoarse, (__bridge void*)(c)->bwp \
        }; \
        for (int pass_ = 0; pass_ < (passes_); pass_++) { \
            if (((rc_) = k_wp_run((dp), (qp), d_wp_, b_wp_, sc_wp_, NULL))) return 1000 + (rc_); \
            extract_wp_fields([(c)->bwp contents], (float*)[(c)->beta contents], (float*)[(c)->bphiS contents], (c)->NF); \
        } \
    } else { \
        const float* e_src_ = (const float*)[(c)->beta contents]; \
        const float* p_src_ = (const float*)[(c)->bphiS contents]; \
        float* wp_dst_ = (float*)[(c)->bwp contents]; \
        memset(wp_dst_, 0, (size_t)(c)->NF * 20u); \
        for (int32_t i_ = 0; i_ < (c)->NF; i_++) { \
            wp_dst_[5 * i_ + 0] = e_src_[i_]; \
            wp_dst_[5 * i_ + 1] = p_src_[i_]; \
        } \
    } \
} while (0)

#define HW_RUN_ASM(c, dp, qp, rc_) do { \
    int32_t d_asm_[8] = { (c)->N, (c)->Nx, (c)->Ny, (c)->Nz, (c)->NF, (c)->P, (c)->S, (c)->C }; \
    double sc_asm_[39]; \
    sc_asm_[0] = (c)->h; sc_asm_[1] = (double)(c)->Nx; sc_asm_[2] = (double)(c)->Ny; sc_asm_[3] = (double)(c)->Nz; \
    memcpy(sc_asm_ + 4, (c)->brick_meta, 35 * sizeof(double)); \
    void* b_asm_[9] = { \
        (__bridge void*)(c)->bx, (__bridge void*)(c)->by, (__bridge void*)(c)->bsig, (__bridge void*)(c)->beta, \
        (__bridge void*)(c)->bgrid_shape, (__bridge void*)(c)->bpool, (__bridge void*)(c)->bslots, (__bridge void*)(c)->bcoarse, \
        (__bridge void*)(c)->bcut \
    }; \
    if (((rc_) = k_asm_run((dp), (qp), d_asm_, b_asm_, sc_asm_, NULL))) return 2000 + (rc_); \
} while (0)

#define HW_RUN_MG_COARSEN(c, dp, qp, rc_) do { \
    unpack_cutcell_for_solve((const float*)[(c)->bcut contents], (float*)[(c)->bop contents], (float*)[(c)->bmg0 contents], (c)->N); \
    id<MTLBuffer> mg_in_[4] = { (c)->bmg0, (c)->bmg1, (c)->bmg2, (c)->bmg3 }; \
    id<MTLBuffer> mg_out_[4] = { (c)->bmg1, (c)->bmg2, (c)->bmg3, (c)->bmg4 }; \
    id<MTLBuffer> mg_cs_[4] = { (c)->bcs1, (c)->bcs2, (c)->bcs3, (c)->bcs4 }; \
    int32_t mg_nf_[4] = { (c)->N, (c)->N1, (c)->N2, (c)->N3 }; \
    int32_t mg_nc_[4] = { (c)->N1, (c)->N2, (c)->N3, (c)->N4 }; \
    int32_t mg_fd_[4][3] = { \
        {(c)->Nx, (c)->Ny, (c)->Nz}, {(c)->d1[0], (c)->d1[1], (c)->d1[2]}, \
        {(c)->d2[0], (c)->d2[1], (c)->d2[2]}, {(c)->d3[0], (c)->d3[1], (c)->d3[2]} \
    }; \
    for (int lv_ = 0; lv_ < 4; lv_++) { \
        int32_t d_mg_[2] = { mg_nf_[lv_], mg_nc_[lv_] }; \
        double sc_mg_[3] = { (double)mg_fd_[lv_][0], (double)mg_fd_[lv_][1], (double)mg_fd_[lv_][2] }; \
        void* b_mg_[3] = { (__bridge void*)mg_in_[lv_], (__bridge void*)mg_cs_[lv_], (__bridge void*)mg_out_[lv_] }; \
        if (((rc_) = k_mg_run((dp), (qp), d_mg_, b_mg_, sc_mg_, NULL))) return 3000 + lv_ * 10 + (rc_); \
    } \
} while (0)

#ifndef HW_CUSTOM_UNPACK_CUTCELL
// Packs HwCutCellOp[N] (10 floats) and HwMgCell[N] (9 floats) from HwCutCellData[N] (20 floats) on CPU shared mem.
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
#endif

static void extract_wp_fields(const void* wp_raw, float* eta, float* phiS, int32_t NF) {
    // HwWaterplaneNode[F32]: float eta, float phiS, int32 layer, float nh.re, float nh.im (20 bytes)
    const uint8_t* p = (const uint8_t*)wp_raw;
    for (int32_t i = 0; i < NF; i++) {
        const float* fp = (const float*)(p + (size_t)i * 20u);
        eta[i] = fp[0];
        phiS[i] = fp[1];
    }
}
"""

HW_MATH_HELPERS_M = r"""
// Quaternion helpers (Hamilton convention q = (w, x, y, z)) and small dense linear solver.
static void quat_mul(const double p[4], const double q[4], double out[4]) {
    out[0] = p[0]*q[0] - p[1]*q[1] - p[2]*q[2] - p[3]*q[3];
    out[1] = p[0]*q[1] + p[1]*q[0] + p[2]*q[3] - p[3]*q[2];
    out[2] = p[0]*q[2] - p[1]*q[3] + p[2]*q[0] + p[3]*q[1];
    out[3] = p[0]*q[3] + p[1]*q[2] - p[2]*q[1] + p[3]*q[0];
}

static void quat_normalize(double* q) {
    double n = sqrt(q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3]);
    if (n > 1e-24) { q[0] /= n; q[1] /= n; q[2] /= n; q[3] /= n; }
    else { q[0] = 1.0; q[1] = 0.0; q[2] = 0.0; q[3] = 0.0; }
}

static void quat_rotmat(const double* q, double* R) {
    double w = q[0], x = q[1], y = q[2], z = q[3];
    R[0] = 1.0 - 2.0*(y*y + z*z); R[1] = 2.0*(x*y - w*z);       R[2] = 2.0*(x*z + w*y);
    R[3] = 2.0*(x*y + w*z);       R[4] = 1.0 - 2.0*(x*x + z*z); R[5] = 2.0*(y*z - w*x);
    R[6] = 2.0*(x*z - w*y);       R[7] = 2.0*(y*z + w*x);       R[8] = 1.0 - 2.0*(x*x + y*y);
}
#define quat_to_rot quat_rotmat

static void quat_deriv(const double* q, const double* w, double* dq) {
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
static void solve_small_linear(int n, double* A, double* b, double* x) {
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
"""


def pack_hw_grid_and_brick(
    x: np.ndarray,
    y: np.ndarray,
    sig: np.ndarray,
    brick: dict,
    xG0: Sequence[float],
    nu: np.ndarray,
    *,
    build_hstencil: Callable,
    build_wsig: Callable,
    pack_brick_meta: Callable,
    sW: np.ndarray | None = None,
    demihull_offset: float | None = None,
) -> tuple[list[np.ndarray], tuple]:
    """Pack contiguous NumPy arrays and ctypes arguments common to all HullWave Metal solvers."""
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
    if demihull_offset is not None:
        meta[34] = float(demihull_offset)

    f32p = ctypes.POINTER(ctypes.c_float)
    i32p = ctypes.POINTER(ctypes.c_int32)
    f64p = ctypes.POINTER(ctypes.c_double)
    keep = [xf, yf, sf, sx_i32, sx_1f, sx_4f, sy_i32, sy_1f, sy_4f, wsig64, nuf, pool, slots, coarse, meta]
    args = [
        len(x), len(y), len(sig),
        xf.ctypes.data_as(f32p), yf.ctypes.data_as(f32p), sf.ctypes.data_as(f32p),
        sx_i32.ctypes.data_as(i32p), sx_1f.ctypes.data_as(f32p), sx_4f.ctypes.data_as(f32p),
        sy_i32.ctypes.data_as(i32p), sy_1f.ctypes.data_as(f32p), sy_4f.ctypes.data_as(f32p),
        wsig64.ctypes.data_as(f64p), nuf.ctypes.data_as(f32p),
    ]
    if sW is not None:
        sWf = np.ascontiguousarray(sW.ravel(), dtype=np.float32)
        keep.append(sWf)
        args.append(sWf.ctypes.data_as(f32p))
    args.extend([
        len(pool), pool.ctypes.data_as(f32p),
        len(slots), slots.ctypes.data_as(i32p),
        len(coarse), coarse.ctypes.data_as(f32p),
        meta.ctypes.data_as(f64p),
    ])
    return keep, tuple(args)


def set_kelvin_mats_on(fn, ptr, A, k_inv, Vy, Vyinv, nu_m) -> None:
    """Upload precomputed flat-tank Kelvin preconditioner matrices via ctypes."""
    f32p = ctypes.POINTER(ctypes.c_float)
    arrs = [np.ascontiguousarray(a, dtype=np.float32) for a in (A, k_inv, Vy, Vyinv, nu_m)]
    fn(ptr, *(a.ctypes.data_as(f32p) for a in arrs))


def measure_heave_pitch_stiffness(
    eval_forces_fn: Callable[[float, float], np.ndarray],
    A_wp: float,
    I_L: float,
    rho_g: float,
    *,
    dz: float = 0.002,
    dth: float = 0.002,
    min_diag: float = 0.0,
) -> np.ndarray:
    """Finite-difference 2x2 heave-pitch Jacobian inverse in scaled Anderson coordinates."""
    L_th = math.sqrt(I_L / A_wp)
    f_zp = eval_forces_fn(+dz, 0.0)
    f_zm = eval_forces_fn(-dz, 0.0)
    f_tp = eval_forces_fn(0.0, +dth)
    f_tm = eval_forces_fn(0.0, -dth)
    C = np.array([
        [-(f_zp[2] - f_zm[2]) / (2.0 * dz), -(f_tp[2] - f_tm[2]) / (2.0 * dth)],
        [-(f_zp[4] - f_zm[4]) / (2.0 * dz), -(f_tp[4] - f_tm[4]) / (2.0 * dth)],
    ], dtype=np.float64)
    Dr = np.array([1.0 / (rho_g * math.sqrt(A_wp)), 1.0 / (rho_g * math.sqrt(I_L))], dtype=np.float64)
    Du = np.array([1.0, L_th], dtype=np.float64)
    Jb = -(Dr[:, None] * C / Du[None, :])
    if min_diag > 0.0:
        for i in range(2):
            if abs(Jb[i, i]) < min_diag:
                Jb[i, i] = math.copysign(min_diag, Jb[i, i]) if Jb[i, i] != 0.0 else -min_diag
    return np.linalg.inv(Jb)


def anderson_extrapolate(
    X_hist: list[np.ndarray],
    F_hist: list[np.ndarray],
    u: np.ndarray,
    f: np.ndarray,
    weights: np.ndarray,
    beta: float,
    depth: int,
    *,
    trace_reg: bool = False,
) -> np.ndarray | None:
    """Compute weighted Anderson(m) update; returns `None` on non-finite/singular normal solve."""
    if len(X_hist) > depth:
        del X_hist[:-depth]
        del F_hist[:-depth]
    m = len(X_hist)
    Fm = np.column_stack(F_hist) * weights[:, None]
    fw = f * weights
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        G = Fm.T @ Fm
        if trace_reg:
            reg = 1e-10 * max(float(np.trace(G)) / m, 1e-30)
        else:
            reg = 1e-10 * max(float(np.linalg.norm(Fm)) ** 2, 1e-24)
        G[np.arange(m), np.arange(m)] += reg
        try:
            gamma = np.linalg.solve(G, Fm.T @ fw)
            if not np.all(np.isfinite(gamma)):
                return None
        except np.linalg.LinAlgError:
            return None
    unew = u + beta * f
    for i in range(m):
        unew -= gamma[i] * (X_hist[i] + beta * F_hist[i])
    return unew if np.all(np.isfinite(unew)) else None



def _make_kernel_unit_m(out_dir: str, entry: str, unit_tag: str) -> str:
    """
    Wraps a `lam compile`-generated `bench_metal.m` into an isolated Objective-C translation
    unit exporting:
      - `int <unit_tag>_init(void* dev_ptr)`
      - `int <unit_tag>_run(void* dev_ptr, void* queue_ptr, const int32_t* dims, void** bufs, const double* scalars, double* scalar_out)`
    Zero symbol clashes across kernels; PSOs compiled once at init; buffers stay GPU-resident!
    """
    abi, driver_src = parse_metal_abi(out_dir)
    patched = _patch_metal_driver_for_batching(driver_src, abi.fn_name)
    n_psos = max(1, len(abi.pso_names))

    lines = [
        patched,
        f"static id<MTLComputePipelineState> g_{unit_tag}_psos[{n_psos}];",
        f"static id<MTLBuffer> g_{unit_tag}_fault = nil;",
        f"int {unit_tag}_init(void* dev_ptr) {{",
        "    @autoreleasepool {",
        "        id<MTLDevice> dev = (__bridge id<MTLDevice>)dev_ptr;",
        "        NSError* err = nil;",
        f'        NSString* mslSrc = [NSString stringWithContentsOfFile:@"{abi.metal_path}" encoding:NSUTF8StringEncoding error:&err];',
        '        if (!mslSrc) { fprintf(stderr, "msl read error: %s\\n", [[err localizedDescription] UTF8String]); return 1; }',
        "        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];",
        "#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000",
        "        if (@available(macOS 15.0, *)) {",
        "            opts.mathMode = MTLMathModeSafe;",
        "            opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;",
        "        } else {",
        '            #pragma clang diagnostic push',
        '            #pragma clang diagnostic ignored "-Wdeprecated-declarations"',
        "            opts.fastMathEnabled = NO;",
        '            #pragma clang diagnostic pop',
        "        }",
        "#else",
        "        opts.fastMathEnabled = NO;",
        "#endif",
        "        id<MTLLibrary> lib = [dev newLibraryWithSource:mslSrc options:opts error:&err];",
        '        if (!lib) { fprintf(stderr, "Metal lib error (%s): %s\\n", "' + unit_tag + '", [[err localizedDescription] UTF8String]); return 2; }',
    ]
    for i, sn in enumerate(abi.pso_names):
        lines.append(
            f'        g_{unit_tag}_psos[{i}] = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"{sn}"] error:&err];'
        )
        lines.append(f"        if (!g_{unit_tag}_psos[{i}]) return {10 + i};")
    lines.extend([
        f"        g_{unit_tag}_fault = [dev newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];",
        "        return 0;",
        "    }",
        "}",
        "",
        f"int {unit_tag}_run(void* dev_ptr, void* queue_ptr, const int32_t* dims_in, void** bufs_in, const double* scalars_in, double* scalar_out) {{",
        "    @autoreleasepool {",
        "        id<MTLDevice> dev = (__bridge id<MTLDevice>)dev_ptr;",
        "        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)queue_ptr;",
        f"        *(uint32_t*)[g_{unit_tag}_fault contents] = 0u;",
        "        id<MTLCommandBuffer> cb = nil;",
        "        id<MTLComputeCommandEncoder> enc = nil;",
        "        uint32_t _flt = 0u;",
        "        const double* _rp = scalars_in;",
        "        int _bi = 0;",
    ])
    call_args = ["dev", "queue", "&cb", "&enc", f"g_{unit_tag}_fault", f"g_{unit_tag}_psos"]
    for i, d in enumerate(abi.dims):
        lines.append(f"        int32_t {d} = dims_in[{i}];")
        call_args.append(d)
    for i, inp in enumerate(abi.inputs):
        if inp.is_buf:
            lines.append(f"        id<MTLBuffer> _in_{i} = (__bridge id<MTLBuffer>)bufs_in[_bi++];")
            call_args.append(f"_in_{i}")
        else:
            lines.append(f"        {inp.c_type} _in_{i}; memset(&_in_{i}, 0, sizeof(_in_{i}));")
            lines.extend(emit_read_val(inp.c_type, f"_in_{i}", "_rp", abi.structs, "        ", io_c="double"))
            call_args.append(f"_in_{i}")
    for i, outp in enumerate(abi.outputs):
        if outp.is_buf:
            lines.append(f"        id<MTLBuffer> _out_{i} = (__bridge id<MTLBuffer>)bufs_in[_bi++];")
            call_args.append(f"_out_{i}")
        else:
            lines.append(f"        {outp.c_type} _out_{i}; memset(&_out_{i}, 0, sizeof(_out_{i}));")
            call_args.append(f"&_out_{i}")
    call_args.append("&_flt")
    lines.extend([
        f"        {abi.fn_name}_metal_encode({', '.join(call_args)});",
        "        lam_flush_gpu(&cb, &enc);",
        f"        _flt |= *(const uint32_t*)[g_{unit_tag}_fault contents];",
    ])
    if any(not o.is_buf for o in abi.outputs):
        lines.append("        double* _wp = scalar_out;")
        for i, outp in enumerate(abi.outputs):
            if not outp.is_buf:
                lines.extend(emit_write_val(outp.c_type, f"_out_{i}", "_wp", abi.structs, "        ", io_c="double"))
    lines.extend([
        "        return (int)_flt;",
        "    }",
        "}",
    ])
    m_path = os.path.join(out_dir, f"unit_{unit_tag}.m")
    with open(m_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return m_path


def build_hw_metal_dylib(
    lam_bin: str,
    build_dir: str,
    dylib_name: str,
    driver_m_name: str,
    driver_source: str,
    specs: Sequence[tuple[str, str, str]],
    src_files: Sequence[str],
    label: str,
    make_unit_fn: Callable[[str, str, str], str] = _make_kernel_unit_m,
    *,
    rebuild: bool = False,
    check_driver_diff: bool = False,
    incremental_objs: bool = True,
) -> str:
    """Compile Laminate `.lay` Metal kernel units + an ObjC driver into a cached shared library.

    `specs` is a sequence of `(corpus_lay_path, entry_name, unit_tag)`.
    Returns the absolute path to the compiled `.dylib`.
    """
    os.makedirs(build_dir, exist_ok=True)
    dylib_path = os.path.join(build_dir, dylib_name)
    drv_m = os.path.join(build_dir, driver_m_name)
    drv_changed = False
    if check_driver_diff:
        drv_changed = True
        if os.path.exists(drv_m):
            with open(drv_m, "r", encoding="utf-8") as f_old:
                drv_changed = f_old.read() != driver_source
    all_srcs = (*src_files, os.path.abspath(__file__))
    newest_src = max(os.path.getmtime(p) for p in all_srcs)
    need_build = rebuild or drv_changed or (not os.path.exists(dylib_path)) or (os.path.getmtime(dylib_path) < newest_src)
    if need_build:
        t0 = time.perf_counter()
        objs = []
        for lay_p, entry, tag in specs:
            kdir = os.path.join(build_dir, tag)
            os.makedirs(kdir, exist_ok=True)
            o_path = os.path.join(kdir, f"{tag}.o")
            if rebuild or not incremental_objs or not os.path.exists(o_path) or os.path.getmtime(o_path) < os.path.getmtime(lay_p):
                subprocess.run(
                    [lam_bin, "compile", "-corpus", lay_p, "-entry", entry, "-out", kdir],
                    check=True,
                    stdout=subprocess.DEVNULL,
                )
                m_path = make_unit_fn(kdir, entry, tag)
                subprocess.run(
                    _clang_cmd() + ["-O3", "-ffp-contract=off", "-fobjc-arc", "-fPIC", "-c", m_path, "-o", o_path],
                    check=True,
                )
            objs.append(o_path)

        with open(drv_m, "w", encoding="utf-8") as f:
            f.write(driver_source)
        drv_o = os.path.splitext(drv_m)[0] + ".o"
        subprocess.run(
            _clang_cmd() + ["-O3", "-ffp-contract=off", "-fobjc-arc", "-fPIC", "-c", drv_m, "-o", drv_o],
            check=True,
        )
        objs.append(drv_o)
        subprocess.run(
            _clang_cmd()
            + [
                "-dynamiclib", "-O3", "-fobjc-arc", *objs, "-o", dylib_path,
                "-framework", "Foundation", "-framework", "Metal", "-framework", "QuartzCore", "-lm",
            ],
            check=True,
        )
        print(f"Built {label} in {time.perf_counter() - t0:.2f}s -> {dylib_path}")
    else:
        print(f"Loaded cached {label} -> {dylib_path}")
    return dylib_path
