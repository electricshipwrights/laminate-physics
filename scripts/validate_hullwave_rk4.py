#!/usr/bin/env python3
"""
Milestone 2 Validation & Benchmark Suite for Cut-Cell Zakharov RK4 (`lam_hullwave`).

Compiles the 7 F32 Apple Metal GPU kernels from `lam_hullwave/hullwave.lay` and
`lam_hullwave/hullwave_rk4.lay` into a single persistent in-process Metal shared library
(`libhw_rk4_metal.dylib`) so multi-hundred-step RK4 runs keep all buffers GPU-resident
with zero per-stage subprocess or disk I/O overhead.

Validation levels (matching HullWave's test suite & manual ch. 11):
  1. Level 2 (body-free waves, `test_waves.jl`):
     - Linear standing wave (kA = 1e-3, 3 periods): discrete dispersion & energy conservation
     - Steep nonlinear standing wave (kA = 0.1, 2 periods, upwind=0 and upwind=1): energy conservation
     - Upwind 2h saw-tooth damping at U = 1 m/s vs exact rate 4U/(3h)
     - Sponge relaxation zone wave absorption (< 5% remaining energy)
     - Head seas at forward speed (U = 1.3288 m/s, lambda = 1 m, 2 s): amplitude & phase preservation
  2. Force sanity checks:
     - Calm-water Wigley hydrostatics (buoyancy Fz vs exact rho*g*V, surge Fx ~ 0)
     - Submerged sphere d'Alembert paradox in uniform flow (Fx ~ 0)
  3. Level 3a (Captive Wigley forward speed, Fn = 0.30, L = 2 m, B = 0.2 m, T = 0.125 m):
     - Uniform core delta = 40 mm (~214k nodes) and delta = 25 mm (~577k nodes)
     - Steady wave resistance R_w, C_w, waterline wave profile, and Metal RK4 ms/step vs HullWave.
"""
from __future__ import annotations

import argparse
import ctypes
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from lam_cli import find_lam_bin
from lam_sim import _clang_cmd, _patch_metal_driver_for_batching, parse_metal_abi
from sdf_brick_py import build_two_level_brick_py
from validate_hullwave_m1 import (
    A_RAD,
    CENTER,
    H_DEPTH,
    bake_sphere_brick,
    bake_wigley_brick,
    dipole_phi,
    mg_level_dims,
    pack_brick_meta,
    sigma_nodes_stretched,
    stretched_nodes,
)

GRAV = 9.81
RHO = 1000.0


# ---------------------------------------------------------------------------
# Fornberg 1D finite-difference weights (exact port of HullWave `fdweights.jl`)
# ---------------------------------------------------------------------------
def fornberg_weights(z: float, x: np.ndarray, m_max: int) -> np.ndarray:
    """Returns array c of shape (len(x), m_max + 1) where c[:, m] are weights for f^(m)(z)."""
    n = len(x)
    c = np.zeros((n, m_max + 1), dtype=np.float64)
    c1 = 1.0
    c4 = x[0] - z
    c[0, 0] = 1.0
    for i in range(1, n):
        mn = min(i, m_max)
        c2 = 1.0
        c5 = c4
        c4 = x[i] - z
        for j in range(i):
            c3 = x[i] - x[j]
            c2 *= c3
            if j == i - 1:
                for k in range(mn, 0, -1):
                    c[i, k] = c1 * (k * c[i - 1, k - 1] - c5 * c[i - 1, k]) / c2
                c[i, 0] = -c1 * c5 * c[i - 1, 0] / c2
            for k in range(mn, 0, -1):
                c[j, k] = (c4 * c[j, k] - k * c[j, k - 1]) / c3
            c[j, 0] = c4 * c[j, 0] / c3
        c1 = c2
    return c


def build_hstencil(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact port of HullWave `HStencil(x)`: 5-pt mirror-wall d1 and d4 weights."""
    n = len(x)
    idx = np.zeros((n, 5), dtype=np.int32)
    d1 = np.zeros((n, 5), dtype=np.float64)
    d4 = np.zeros((n, 5), dtype=np.float64)
    if n == 1:
        return idx.ravel(), d1.ravel(), d4.ravel()
    l4 = np.array([1.0, -4.0, 6.0, -4.0, 1.0], dtype=np.float64) / 12.0
    for i in range(n):
        pos = np.zeros(5, dtype=np.float64)
        for m, o in enumerate((-2, -1, 0, 1, 2)):
            j = i + o
            if j < 0:
                jm = -j
                if jm >= n:
                    jm = n - 1
                pos[m] = 2.0 * x[0] - x[jm]
                idx[i, m] = jm
            elif j >= n:
                jm = 2 * (n - 1) - j
                if jm < 0:
                    jm = 0
                pos[m] = 2.0 * x[-1] - x[jm]
                idx[i, m] = jm
            else:
                pos[m] = x[j]
                idx[i, m] = j
        w = fornberg_weights(x[i], pos, 4)
        d1[i, :] = w[:, 1]
        h = (x[1] - x[0]) if i == 0 else ((x[-1] - x[-2]) if i == n - 1 else 0.5 * (x[i + 1] - x[i - 1]))
        # Exact non-uniform 4th-derivative weights scaled by h^3/12: reduces identically to
        # [1,-4,6,-4,1]/(12*h) on uniform grids while annihilating degree 0..3 polynomials on stretched grids.
        d4[i, :] = (w[:, 4] * (h ** 3) / 12.0) if n >= 3 else (l4 / h)
    return idx.ravel(), d1.ravel(), d4.ravel()


def build_wsig(sig: np.ndarray) -> np.ndarray:
    """5-pt one-sided 4th-order weights for dphi/dsig at sigma = 0 (sig[-1]..sig[-5])."""
    return fornberg_weights(0.0, sig[-1:-6:-1], 1)[:, 1]


def relaxation_coeff(x: np.ndarray, y: np.ndarray, nu_max: float, xmin=0.0, xmax=0.0, ymin=0.0, ymax=0.0) -> np.ndarray:
    """Exact port of HullWave `relaxation_coefficient`: nu = nu_max * max(rho_x, rho_y)^3."""
    Nx, Ny = len(x), len(y)
    x0, x1, y0, y1 = float(x[0]), float(x[-1]), float(y[0]), float(y[-1])
    nu = np.zeros((Nx, Ny), dtype=np.float64)
    def ramp(d, w):
        return np.clip(1.0 - d / w, 0.0, 1.0) if w > 0.0 else np.zeros_like(d)
    rx = np.maximum(ramp(x - x0, xmin), ramp(x1 - x, xmax))[:, None]
    ry = np.maximum(ramp(y - y0, ymin), ramp(y1 - y, ymax))[None, :] if Ny > 1 else np.zeros((1, Ny))
    rho = np.maximum(rx, ry)
    nu[:, :] = nu_max * (rho ** 3)
    return nu


def speed_ramp(u_inf: float, t_ramp: float, t: float) -> tuple[float, float]:
    if t_ramp <= 0.0 or t >= t_ramp:
        return u_inf, 0.0
    if t <= 0.0:
        return 0.0, 0.0
    return 0.5 * u_inf * (1.0 - math.cos(math.pi * t / t_ramp)), 0.5 * u_inf * (math.pi / t_ramp) * math.sin(math.pi * t / t_ramp)


def airy_target(A: float, k: float, beta: float, h: float, x: np.ndarray, y: np.ndarray, t: float, s: float, g: float = GRAV):
    """Exact port of HullWave `AiryWave` target (eta_T, phi_T) in frame moved by s along +x."""
    omega0 = math.sqrt(g * k * math.tanh(k * h))
    kx = k * math.cos(beta)
    ky = k * math.sin(beta)
    X2, Y2 = np.meshgrid(x, y, indexing="ij")
    phase = kx * (X2 + s) + ky * Y2 - omega0 * t
    etaT = A * np.cos(phase)
    # phi_T = (g * A / omega0) * (cosh(k*(h + etaT)) / cosh(k*h)) * sin(phase)
    # Use stable ratio exp(k*etaT) * (1 + exp(-2*k*(h+etaT))) / (1 + exp(-2*k*h))
    ratio = np.exp(k * etaT) * (1.0 + np.exp(-2.0 * k * (h + etaT))) / (1.0 + np.exp(-2.0 * k * h))
    phiT = (g * A / omega0) * ratio * np.sin(phase)
    return etaT, phiT


def discrete_dispersion_1d(sig: np.ndarray, h: float, k: float, dx: float, wsig: np.ndarray, g: float = GRAV):
    """Exact semi-discrete dispersion omega for our 2nd-order vertical / 2nd-order x FV Laplace + 5-pt w."""
    Nz = len(sig)
    # Effective horizontal eigenvalue k_eff^2 = 4 sin^2(k dx / 2) / dx^2
    ke2 = (2.0 * math.sin(0.5 * k * dx) / dx) ** 2
    # Vertical FV matrix on interior nodes 0..Nz-2 with phi(Nz-1) = 1
    sc = np.concatenate([[sig[0]], 0.5 * (sig[:-1] + sig[1:]), [sig[-1]]])
    ws = np.diff(sc)
    ds = np.diff(sig)
    n = Nz - 1
    A = np.zeros((n, n), dtype=np.float64)
    b = np.zeros(n, dtype=np.float64)
    for iz in range(n):
        A[iz, iz] += ke2 * h * ws[iz]
        if iz > 0:
            c = 1.0 / (h * ds[iz - 1])
            A[iz, iz] += c
            A[iz, iz - 1] -= c
        if iz + 1 < n:
            c = 1.0 / (h * ds[iz])
            A[iz, iz] += c
            A[iz, iz + 1] -= c
        else:
            c = 1.0 / (h * ds[iz])
            A[iz, iz] += c
            b[iz] += c
    phi_col = np.linalg.solve(A, b)
    phi_all = np.append(phi_col, 1.0)
    Kh = float(np.dot(wsig, phi_all[-1:-6:-1])) / h
    omega_h = math.sqrt(g * Kh)
    omega_ex = math.sqrt(g * k * math.tanh(k * h))
    return omega_h, omega_ex, Kh


def bake_dummy_far_brick():
    """Tiny valid two-level brick with phi = +10.0 everywhere (body-free waves, zero sub-quad cost)."""
    def far_phi(x, y, z):
        return 10.0
    return build_two_level_brick_py(
        exact_fn=far_phi,
        fine_dims=(5, 5, 5),
        fine_origin=(-1.0, 0.0, -1.0),
        fine_spacing=(0.5, 0.5, 0.5),
        coarse_dims=(3, 3, 3),
        coarse_origin=(-1.0, 0.0, -1.0),
        coarse_spacing=(1.0, 1.0, 1.0),
        block_size=4,
        band=0.1,
        sym_axis=1,
        sym_value=0.0,
    )


# ---------------------------------------------------------------------------
# Persistent In-Process Metal GPU RK4 Library Builder
# ---------------------------------------------------------------------------
def _make_kernel_unit_m(out_dir: str, entry: str, unit_tag: str) -> str:
    """
    Wraps a `lam compile`-generated `bench_metal.m` into an isolated Objective-C translation
    unit exporting:
      - `int <unit_tag>_init(void* dev_ptr)`
      - `int <unit_tag>_run(void* dev_ptr, void* queue_ptr, const int32_t* dims, void** bufs, const float* scalars, float* scalar_out)`
    Zero symbol clashes across kernels; PSOs compiled once at init; buffers stay GPU-resident!
    """
    abi, driver_src = parse_metal_abi(out_dir)
    patched = _patch_metal_driver_for_batching(driver_src, abi.fn_name)
    n_psos = max(1, len(abi.pso_names))

    # Count scalar inputs & output scalars via ABI leaf counts
    from lam_sim import count_leaves, emit_read_val, emit_write_val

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
    has_scalar_out = any(not o.is_buf for o in abi.outputs)
    if has_scalar_out:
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


DRIVER_M = r"""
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

static id<MTLDevice> g_dev = nil;
static id<MTLCommandQueue> g_queue = nil;
static int g_inited = 0;

int hw_rk4_init(void) {
    if (g_inited) return 0;
    @autoreleasepool {
        g_dev = MTLCreateSystemDefaultDevice();
        if (!g_dev) return 1;
        g_queue = [g_dev newCommandQueue];
        if (!g_queue) return 2;
        void* dp = (__bridge void*)g_dev;
        int rc = 0;
        if ((rc = k_asm_init(dp))) return 100 + rc;
        if ((rc = k_mg_init(dp)))  return 200 + rc;
        if ((rc = k_sol_init(dp))) return 300 + rc;
        if ((rc = k_wp_init(dp)))  return 400 + rc;
        if ((rc = k_rhs_init(dp))) return 500 + rc;
        if ((rc = k_fs_init(dp)))  return 600 + rc;
        if ((rc = k_frc_init(dp))) return 700 + rc;
        g_inited = 1;
        return 0;
    }
}

static id<MTLBuffer> mk_buf(size_t nbytes) {
    return [g_dev newBufferWithLength:(nbytes > 0 ? nbytes : 4u) options:MTLResourceStorageModeShared];
}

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

static void extract_wp_fields(const void* wp_raw, float* eta, float* phiS, int32_t NF) {
    // HwWaterplaneNode[F32]: float eta, float phiS, int32 layer, float nh.re, float nh.im (20 bytes)
    const uint8_t* p = (const uint8_t*)wp_raw;
    for (int32_t i = 0; i < NF; i++) {
        const float* fp = (const float*)(p + (size_t)i * 20u);
        eta[i] = fp[0];
        phiS[i] = fp[1];
    }
}

// Persistent simulation context for multi-step RK4 runs (zero per-step allocations!).
typedef struct {
    int32_t Nx, Ny, Nz, N, NF;
    int32_t N1, N2, N3, N4;
    int32_t d1[3], d2[3], d3[3], d4[3];
    int32_t P, S, C;
    double h, grav, rho, upwind, rtol;
    int32_t max_it, use_cross, has_hull;
    double brick_meta[35]; // 11 dims + 13 geom + 11 pose
    double wsig[5];
    id<MTLBuffer> bx, by, bsig, bgrid_shape;
    id<MTLBuffer> bpool, bslots, bcoarse;
    id<MTLBuffer> bsx_idx, bsx_d1, bsx_d4, bsy_idx, bsy_d1, bsy_d4;
    id<MTLBuffer> bnu, betaT, bphiT;
    id<MTLBuffer> bcs1, bcs2, bcs3, bcs4;
    id<MTLBuffer> beta, bphiS, bwp;
    id<MTLBuffer> bcut, bop, bmg0, bmg1, bmg2, bmg3, bmg4;
    id<MTLBuffer> brhs, bphi, bphi_prev, bdphidt;
    id<MTLBuffer> bfs_out;
    // RK4 staging buffers on host-shared memory
    float *eta0, *phiS0, *k_eta[4], *k_phiS[4];
    double last_forces[10];
    double t_asm_ms, t_mg_ms, t_sol_ms, t_fs_ms, t_frc_ms;
    int32_t n_stages, n_noconverge;
} HwSimCtx;

void* hw_sim_create(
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
    int32_t max_it, int32_t use_cross, int32_t has_hull
) {
    if (!g_inited && hw_rk4_init() != 0) return NULL;
    HwSimCtx* c = (HwSimCtx*)calloc(1, sizeof(HwSimCtx));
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
    c->bphi = mk_buf((size_t)c->N * 4u); memset([c->bphi contents], 0, (size_t)c->N * 4u);
    c->bphi_prev = mk_buf((size_t)c->N * 4u); memset([c->bphi_prev contents], 0, (size_t)c->N * 4u);
    c->bdphidt = mk_buf((size_t)c->N * 4u); memset([c->bdphidt contents], 0, (size_t)c->N * 4u);
    c->bfs_out = mk_buf((size_t)c->NF * 12u);

    c->eta0 = (float*)calloc((size_t)c->NF, 4u);
    c->phiS0 = (float*)calloc((size_t)c->NF, 4u);
    for (int s = 0; s < 4; s++) {
        c->k_eta[s] = (float*)calloc((size_t)c->NF, 4u);
        c->k_phiS[s] = (float*)calloc((size_t)c->NF, 4u);
    }
    return (void*)c;
}

void hw_sim_destroy(void* ptr) {
    if (!ptr) return;
    HwSimCtx* c = (HwSimCtx*)ptr;
    free(c->eta0); free(c->phiS0);
    for (int s = 0; s < 4; s++) { free(c->k_eta[s]); free(c->k_phiS[s]); }
    c->bx = nil; c->by = nil; c->bsig = nil; c->bgrid_shape = nil;
    c->bpool = nil; c->bslots = nil; c->bcoarse = nil;
    c->bsx_idx = nil; c->bsx_d1 = nil; c->bsx_d4 = nil;
    c->bsy_idx = nil; c->bsy_d1 = nil; c->bsy_d4 = nil;
    c->bnu = nil; c->betaT = nil; c->bphiT = nil;
    c->bcs1 = nil; c->bcs2 = nil; c->bcs3 = nil; c->bcs4 = nil;
    c->beta = nil; c->bphiS = nil; c->bwp = nil;
    c->bcut = nil; c->bop = nil;
    c->bmg0 = nil; c->bmg1 = nil; c->bmg2 = nil; c->bmg3 = nil; c->bmg4 = nil;
    c->brhs = nil; c->bphi = nil; c->bphi_prev = nil; c->bdphidt = nil;
    c->bfs_out = nil;
    free(c);
}

void hw_sim_set_state(void* ptr, const float* eta, const float* phiS, const float* phi3d) {
    HwSimCtx* c = (HwSimCtx*)ptr;
    memcpy([c->beta contents], eta, (size_t)c->NF * 4u);
    memcpy([c->bphiS contents], phiS, (size_t)c->NF * 4u);
    if (phi3d) {
        memcpy([c->bphi contents], phi3d, (size_t)c->N * 4u);
        memcpy([c->bphi_prev contents], phi3d, (size_t)c->N * 4u);
    } else {
        memset([c->bphi contents], 0, (size_t)c->N * 4u);
        memset([c->bphi_prev contents], 0, (size_t)c->N * 4u);
    }
}

void hw_sim_set_target(void* ptr, const float* etaT, const float* phiT) {
    HwSimCtx* c = (HwSimCtx*)ptr;
    memcpy([c->betaT contents], etaT, (size_t)c->NF * 4u);
    memcpy([c->bphiT contents], phiT, (size_t)c->NF * 4u);
}

void hw_sim_get_state(void* ptr, float* eta, float* phiS, float* wSurf, float* phi3d, double* forces_out, double* timers_out) {
    HwSimCtx* c = (HwSimCtx*)ptr;
    if (eta) memcpy(eta, [c->beta contents], (size_t)c->NF * 4u);
    if (phiS) memcpy(phiS, [c->bphiS contents], (size_t)c->NF * 4u);
    if (wSurf) {
        const float* fs = (const float*)[c->bfs_out contents];
        for (int32_t i = 0; i < c->NF; i++) wSurf[i] = fs[3 * i + 2];
    }
    if (phi3d) memcpy(phi3d, [c->bphi contents], (size_t)c->N * 4u);
    if (forces_out) memcpy(forces_out, c->last_forces, 10 * sizeof(double));
    if (timers_out) {
        timers_out[0] = c->t_asm_ms;
        timers_out[1] = c->t_mg_ms;
        timers_out[2] = c->t_sol_ms;
        timers_out[3] = c->t_fs_ms;
        timers_out[4] = c->t_frc_ms;
        timers_out[5] = (double)c->n_stages;
        timers_out[6] = (double)c->n_noconverge;
    }
}

// Evaluates one full stage: waterplane fill -> cutcell assemble -> MG coarsen -> RHS -> PCG solve -> FS RHS -> optional forces.
int hw_sim_eval_stage(
    void* ptr,
    double U,
    int32_t compute_forces,
    double dt_bdf,
    float* out_deta,
    float* out_dphiS
) {
    HwSimCtx* c = (HwSimCtx*)ptr;
    void* dp = (__bridge void*)g_dev;
    void* qp = (__bridge void*)g_queue;
    int flt = 0;

    // 1. Waterplane classify + extend E + harmonic fill W (when hull present; else fast copy to wp)
    double t0 = CACurrentMediaTime();
    if (c->has_hull) {
        int32_t wp_dims[6] = { c->Nx, c->Ny, c->NF, c->P, c->S, c->C };
        void* wp_bufs[8] = {
            (__bridge void*)c->beta, (__bridge void*)c->bphiS,
            (__bridge void*)c->bx, (__bridge void*)c->by,
            (__bridge void*)c->bpool, (__bridge void*)c->bslots, (__bridge void*)c->bcoarse,
            (__bridge void*)c->bwp
        };
        double wp_sc[37];
        wp_sc[0] = (double)c->Nx; wp_sc[1] = (double)c->Ny;
        memcpy(wp_sc + 2, c->brick_meta, 35 * sizeof(double));
        flt = k_wp_run(dp, qp, wp_dims, wp_bufs, wp_sc, NULL);
        if (flt & ~0x10) return 1000 + flt;
        extract_wp_fields([c->bwp contents], (float*)[c->beta contents], (float*)[c->bphiS contents], c->NF);
    } else {
        const float* e = (const float*)[c->beta contents];
        const float* p = (const float*)[c->bphiS contents];
        uint8_t* w = (uint8_t*)[c->bwp contents];
        for (int32_t i = 0; i < c->NF; i++) {
            float* fp = (float*)(w + (size_t)i * 20u);
            int32_t* ip = (int32_t*)(w + (size_t)i * 20u + 8u);
            fp[0] = e[i]; fp[1] = p[i]; *ip = 0; fp[3] = 0.0f; fp[4] = 0.0f;
        }
    }

    // 2. Cut-cell assembly on current wavy eta
    int32_t asm_dims[8] = { c->N, c->Nx, c->Ny, c->Nz, c->NF, c->P, c->S, c->C };
    void* asm_bufs[9] = {
        (__bridge void*)c->bx, (__bridge void*)c->by, (__bridge void*)c->bsig,
        (__bridge void*)c->beta, (__bridge void*)c->bgrid_shape,
        (__bridge void*)c->bpool, (__bridge void*)c->bslots, (__bridge void*)c->bcoarse,
        (__bridge void*)c->bcut
    };
    double asm_sc[39];
    asm_sc[0] = c->h;
    asm_sc[1] = (double)c->Nx; asm_sc[2] = (double)c->Ny; asm_sc[3] = (double)c->Nz;
    memcpy(asm_sc + 4, c->brick_meta, 35 * sizeof(double));
    flt = k_asm_run(dp, qp, asm_dims, asm_bufs, asm_sc, NULL);
    if (flt & ~0x10) return 2000 + flt;
    double t1 = CACurrentMediaTime();
    c->t_asm_ms += (t1 - t0) * 1e3;

    // 3. Unpack op + mg0 and build compact MG hierarchy L1..L4 on GPU
    unpack_cutcell_for_solve((const float*)[c->bcut contents], (float*)[c->bop contents], (float*)[c->bmg0 contents], c->N);
    id<MTLBuffer> mg_b[5] = { c->bmg0, c->bmg1, c->bmg2, c->bmg3, c->bmg4 };
    id<MTLBuffer> cs_b[4] = { c->bcs1, c->bcs2, c->bcs3, c->bcs4 };
    int32_t ns[5] = { c->N, c->N1, c->N2, c->N3, c->N4 };
    int32_t ds[5][3] = {
        { c->Nx, c->Ny, c->Nz },
        { c->d1[0], c->d1[1], c->d1[2] },
        { c->d2[0], c->d2[1], c->d2[2] },
        { c->d3[0], c->d3[1], c->d3[2] },
        { c->d4[0], c->d4[1], c->d4[2] },
    };
    for (int lv = 0; lv < 4; lv++) {
        int32_t md[2] = { ns[lv], ns[lv + 1] };
        void* mb[3] = { (__bridge void*)mg_b[lv], (__bridge void*)cs_b[lv], (__bridge void*)mg_b[lv + 1] };
        double ms[3] = { (double)ds[lv][0], (double)ds[lv][1], (double)ds[lv][2] };
        flt = k_mg_run(dp, qp, md, mb, ms, NULL);
        if (flt & ~0x10) return 3000 + flt;
    }
    double t2 = CACurrentMediaTime();
    c->t_mg_ms += (t2 - t1) * 1e3;

    // 4. Cut-cell RHS on GPU
    int32_t rd[2] = { c->N, c->NF };
    void* rb[3] = { (__bridge void*)c->bcut, (__bridge void*)c->bphiS, (__bridge void*)c->brhs };
    double rs[13] = {
        U, 0.0, 0.0,           // uBody
        0.0, 0.0, 0.0,         // omega
        0.0, 0.0, 0.0,         // xG
        (double)c->Nx, (double)c->Ny, (double)c->Nz,
        (double)c->use_cross
    };
    flt = k_rhs_run(dp, qp, rd, rb, rs, NULL);
    if (flt & ~0x10) return 4000 + flt;

    // 5. Cut-cell PCG solve on GPU (warm-started from c->bphi!)
    int32_t sd[5] = { c->N, c->N1, c->N2, c->N3, c->N4 };
    // Output to bphi_tmp? Notice bphi is input x0 and we write to bdphidt (reuse as tmp out) then copy!
    void* sb[8] = {
        (__bridge void*)c->bop,
        (__bridge void*)c->bmg1, (__bridge void*)c->bmg2, (__bridge void*)c->bmg3, (__bridge void*)c->bmg4,
        (__bridge void*)c->brhs, (__bridge void*)c->bphi, (__bridge void*)c->bdphidt
    };
    double ss[6] = { (double)c->Nx, (double)c->Ny, (double)c->Nz, (double)c->use_cross, c->rtol, (double)c->max_it };
    flt = k_sol_run(dp, qp, sd, sb, ss, NULL);
    if (flt & 0x10) c->n_noconverge += 1;
    if (flt & ~0x10) return 5000 + flt;
    // Swap solved phi from bdphidt -> bphi (and compute BDF dPhiDt if requested, including top plane phiS!)
    if (compute_forces && dt_bdf > 0.0) {
        const float* p_new = (const float*)[c->bdphidt contents];
        const float* p_old = (const float*)[c->bphi_prev contents];
        float* p_cur = (float*)[c->bphi contents];
        float* p_dt = (float*)[c->bdphidt contents];
        const float* phiS_cur = (const float*)[c->bphiS contents];
        float inv_dt = (float)(1.0 / dt_bdf);
        int32_t nz = c->Nz;
        for (int32_t i = 0; i < c->N; i++) {
            float pn = ((i % nz) == nz - 1) ? phiS_cur[i / nz] : p_new[i];
            p_cur[i] = pn;
            p_dt[i] = (pn - p_old[i]) * inv_dt;
        }
    } else {
        memcpy([c->bphi contents], [c->bdphidt contents], (size_t)c->N * 4u);
        const float* phiS_cur = (const float*)[c->bphiS contents];
        float* p_cur = (float*)[c->bphi contents];
        int32_t nz = c->Nz;
        for (int32_t ij = 0; ij < c->NF; ij++) p_cur[ij * nz + (nz - 1)] = phiS_cur[ij];
        memset([c->bdphidt contents], 0, (size_t)c->N * 4u);
    }
    double t3 = CACurrentMediaTime();
    c->t_sol_ms += (t3 - t2) * 1e3;

    // 6. Free-surface Zakharov RHS + upwind + 3-layer rate extend
    int32_t fd[7] = { c->N, c->Nx, c->Ny, c->Nz, c->NF, c->Nx * 5, c->Ny * 5 };
    void* fb[16] = {
        (__bridge void*)c->bphi, (__bridge void*)c->bcut, (__bridge void*)c->bwp,
        (__bridge void*)c->bnu, (__bridge void*)c->betaT, (__bridge void*)c->bphiT,
        (__bridge void*)c->bx, (__bridge void*)c->by, (__bridge void*)c->bsig,
        (__bridge void*)c->bsx_idx, (__bridge void*)c->bsx_d1, (__bridge void*)c->bsx_d4,
        (__bridge void*)c->bsy_idx, (__bridge void*)c->bsy_d1, (__bridge void*)c->bsy_d4,
        (__bridge void*)c->bfs_out
    };
    double fsc[12] = {
        c->wsig[0], c->wsig[1], c->wsig[2], c->wsig[3], c->wsig[4],
        c->h, c->grav, U, c->upwind,
        (double)c->Nx, (double)c->Ny, (double)c->Nz
    };
    flt = k_fs_run(dp, qp, fd, fb, fsc, NULL);
    if (flt & ~0x10) return 6000 + flt;
    const float* fs = (const float*)[c->bfs_out contents];
    if (out_deta && out_dphiS) {
        for (int32_t i = 0; i < c->NF; i++) {
            out_deta[i] = fs[3 * i + 0];
            out_dphiS[i] = fs[3 * i + 1];
        }
    }
    double t4 = CACurrentMediaTime();
    c->t_fs_ms += (t4 - t3) * 1e3;

    // 7. Optional Bernoulli cut-cell forces
    if (compute_forces && c->has_hull) {
        int32_t frd[5] = { c->N, c->Nx, c->Ny, c->Nz, c->NF };
        void* frb[8] = {
            (__bridge void*)c->bphi, (__bridge void*)c->bdphidt, (__bridge void*)c->bcut,
            (__bridge void*)c->bphiS, (__bridge void*)c->beta,
            (__bridge void*)c->bx, (__bridge void*)c->by, (__bridge void*)c->bsig
        };
        double frs[16] = {
            c->h, c->rho, c->grav, U,
            U, 0.0, 0.0,       // uBody
            0.0, 0.0, 0.0,     // omega
            0.0, 0.0, 0.0,     // xG
            (double)c->Nx, (double)c->Ny, (double)c->Nz
        };
        flt = k_frc_run(dp, qp, frd, frb, frs, c->last_forces);
        if (flt & ~0x10) return 7000 + flt;
    }
    double t5 = CACurrentMediaTime();
    c->t_frc_ms += (t5 - t4) * 1e3;
    c->n_stages++;
    return 0;
}

// One full classical 4-stage RK4 step with ramped speed U(t) (optional target updated via callback or calm water).
int hw_sim_rk4_step_calm(
    void* ptr,
    double t,
    double dt,
    double u_inf,
    double t_ramp,
    int32_t compute_forces
) {
    HwSimCtx* c = (HwSimCtx*)ptr;
    float* eta = (float*)[c->beta contents];
    float* phiS = (float*)[c->bphiS contents];
    memcpy(c->eta0, eta, (size_t)c->NF * 4u);
    memcpy(c->phiS0, phiS, (size_t)c->NF * 4u);

    double ts[4] = { t, t + 0.5 * dt, t + 0.5 * dt, t + dt };
    double frac[4] = { 0.5, 0.5, 1.0, 0.0 };
    for (int s = 0; s < 4; s++) {
        double tt = ts[s];
        double U = u_inf;
        if (t_ramp > 0.0 && tt < t_ramp) {
            U = (tt <= 0.0) ? 0.0 : 0.5 * u_inf * (1.0 - cos(M_PI * tt / t_ramp));
        }
        int do_frc = (s == 0 && compute_forces) ? 1 : 0;
        int rc = hw_sim_eval_stage(ptr, U, do_frc, (s == 0) ? dt : 0.0, c->k_eta[s], c->k_phiS[s]);
        if (rc != 0) return rc;
        if (s == 0) {
            // Save phi at start of step for next step's BDF dphi/dt
            memcpy([c->bphi_prev contents], [c->bphi contents], (size_t)c->N * 4u);
        }
        if (s < 3) {
            float f = (float)(frac[s] * dt);
            for (int32_t i = 0; i < c->NF; i++) {
                eta[i] = c->eta0[i] + f * c->k_eta[s][i];
                phiS[i] = c->phiS0[i] + f * c->k_phiS[s][i];
            }
        }
    }
    float c6 = (float)(dt / 6.0);
    for (int32_t i = 0; i < c->NF; i++) {
        eta[i] = c->eta0[i] + c6 * (c->k_eta[0][i] + 2.0f * c->k_eta[1][i] + 2.0f * c->k_eta[2][i] + c->k_eta[3][i]);
        phiS[i] = c->phiS0[i] + c6 * (c->k_phiS[0][i] + 2.0f * c->k_phiS[1][i] + 2.0f * c->k_phiS[2][i] + c->k_phiS[3][i]);
    }
    return 0;
}
"""


def build_metal_rk4_lib(lam_bin: str, build_dir: str, rebuild: bool = False) -> ctypes.CDLL:
    os.makedirs(build_dir, exist_ok=True)
    dylib_path = os.path.join(build_dir, "libhw_rk4_metal.dylib")
    common_lay = os.path.join(ROOT, "lam_hullwave", "hullwave_common.lay")
    hw_lay = os.path.join(ROOT, "lam_hullwave", "hullwave.lay")
    rk4_lay = os.path.join(ROOT, "lam_hullwave", "hullwave_rk4.lay")

    need_build = rebuild or not os.path.exists(dylib_path)
    if not need_build:
        dt_lib = os.path.getmtime(dylib_path)
        if max(os.path.getmtime(common_lay), os.path.getmtime(hw_lay), os.path.getmtime(rk4_lay), os.path.getmtime(__file__)) > dt_lib:
            need_build = True

    if need_build:
        specs = [
            ("k_asm", hw_lay, "hw1_cutcell_assemble_f32"),
            ("k_mg",  hw_lay, "hw_mg_coarsen_f32"),
            ("k_sol", hw_lay, "hw1_cutcell_solve_f32"),
            ("k_wp",  rk4_lay, "hw_fs_waterplane_fill_f32"),
            ("k_rhs", rk4_lay, "hw1_cutcell_rhs_f32"),
            ("k_fs",  rk4_lay, "hw_fs_rhs_f32"),
            ("k_frc", rk4_lay, "hw1_cutcell_forces_f32"),
        ]
        obj_paths = []
        t0 = time.perf_counter()
        for tag, corpus, entry in specs:
            kdir = os.path.join(build_dir, tag)
            os.makedirs(kdir, exist_ok=True)
            subprocess.run([lam_bin, "compile", "-corpus", corpus, "-entry", entry, "-out", kdir], check=True, stdout=subprocess.DEVNULL)
            m_path = _make_kernel_unit_m(kdir, entry, tag)
            o_path = os.path.join(kdir, f"{tag}.o")
            subprocess.run(
                _clang_cmd() + ["-O3", "-ffp-contract=off", "-fobjc-arc", "-fPIC", "-c", m_path, "-o", o_path],
                check=True,
            )
            obj_paths.append(o_path)

        drv_m = os.path.join(build_dir, "driver.m")
        with open(drv_m, "w", encoding="utf-8") as f:
            f.write(DRIVER_M)
        drv_o = os.path.join(build_dir, "driver.o")
        subprocess.run(
            _clang_cmd() + ["-O3", "-ffp-contract=off", "-fobjc-arc", "-fPIC", "-c", drv_m, "-o", drv_o],
            check=True,
        )
        subprocess.run(
            _clang_cmd()
            + ["-dynamiclib", "-fobjc-arc", "-framework", "Foundation", "-framework", "Metal", "-framework", "QuartzCore", "-lm", "-o", dylib_path, drv_o]
            + obj_paths,
            check=True,
        )
        print(f"Built persistent Metal RK4 library in {time.perf_counter() - t0:.2f}s -> {dylib_path}")
    else:
        print(f"Loaded cached Metal RK4 library -> {dylib_path}")

    lib = ctypes.CDLL(dylib_path)
    lib.hw_rk4_init.argtypes = []
    lib.hw_rk4_init.restype = ctypes.c_int

    f32p = ctypes.POINTER(ctypes.c_float)
    i32p = ctypes.POINTER(ctypes.c_int32)
    f64p = ctypes.POINTER(ctypes.c_double)

    lib.hw_sim_create.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        f32p, f32p, f32p,
        i32p, f32p, f32p,
        i32p, f32p, f32p,
        f64p, f32p,
        ctypes.c_int32, f32p,
        ctypes.c_int32, i32p,
        ctypes.c_int32, f32p,
        f64p,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
    ]
    lib.hw_sim_create.restype = ctypes.c_void_p
    lib.hw_sim_destroy.argtypes = [ctypes.c_void_p]
    lib.hw_sim_set_state.argtypes = [ctypes.c_void_p, f32p, f32p, f32p]
    lib.hw_sim_set_target.argtypes = [ctypes.c_void_p, f32p, f32p]
    lib.hw_sim_get_state.argtypes = [ctypes.c_void_p, f32p, f32p, f32p, f32p, f64p, f64p]
    lib.hw_sim_eval_stage.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_int32, ctypes.c_double, f32p, f32p]
    lib.hw_sim_eval_stage.restype = ctypes.c_int
    lib.hw_sim_rk4_step_calm.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int32]
    lib.hw_sim_rk4_step_calm.restype = ctypes.c_int

    rc = lib.hw_rk4_init()
    if rc != 0:
        raise RuntimeError(f"hw_rk4_init failed with rc={rc}")
    return lib


class MetalRK4Sim:
    def __init__(
        self, lib: ctypes.CDLL, x: np.ndarray, y: np.ndarray, sig: np.ndarray,
        h: float, brick: dict, cg=(0.0, 0.0, 0.0), nu: np.ndarray | None = None,
        upwind: float = 1.0, rtol: float = 2e-7, max_it: int = 30,
        use_cross: int = 1, has_hull: bool = True,
    ):
        self.lib = lib
        self.x = np.ascontiguousarray(x, dtype=np.float64)
        self.y = np.ascontiguousarray(y, dtype=np.float64)
        self.sig = np.ascontiguousarray(sig, dtype=np.float64)
        self.Nx, self.Ny, self.Nz = len(x), len(y), len(sig)
        self.N = self.Nx * self.Ny * self.Nz
        self.NF = self.Nx * self.Ny
        self.h = float(h)

        sx_idx, sx_d1, sx_d4 = build_hstencil(self.x)
        sy_idx, sy_d1, sy_d4 = build_hstencil(self.y)
        self.wsig = np.ascontiguousarray(build_wsig(self.sig), dtype=np.float64)
        nu_arr = np.zeros((self.Nx, self.Ny), dtype=np.float64) if nu is None else nu

        xf = np.ascontiguousarray(self.x, dtype=np.float32)
        yf = np.ascontiguousarray(self.y, dtype=np.float32)
        sf = np.ascontiguousarray(self.sig, dtype=np.float32)
        sxi = np.ascontiguousarray(sx_idx, dtype=np.int32)
        sxd1 = np.ascontiguousarray(sx_d1, dtype=np.float32)
        sxd4 = np.ascontiguousarray(sx_d4, dtype=np.float32)
        syi = np.ascontiguousarray(sy_idx, dtype=np.int32)
        syd1 = np.ascontiguousarray(sy_d1, dtype=np.float32)
        syd4 = np.ascontiguousarray(sy_d4, dtype=np.float32)
        nuf = np.ascontiguousarray(nu_arr.ravel(), dtype=np.float32)
        pool = np.ascontiguousarray(brick["pool_f32"], dtype=np.float32)
        slots = np.ascontiguousarray(brick["slots"], dtype=np.int32)
        coarse = np.ascontiguousarray(brick["coarse_f32"], dtype=np.float32)
        meta = np.ascontiguousarray(pack_brick_meta(brick, cg), dtype=np.float64)

        self.ctx = lib.hw_sim_create(
            self.Nx, self.Ny, self.Nz,
            xf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            yf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            sf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            sxi.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            sxd1.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            sxd4.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            syi.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            syd1.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            syd4.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.wsig.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            nuf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            len(pool), pool.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            len(slots), slots.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            len(coarse), coarse.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            meta.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            self.h, GRAV, RHO, float(upwind), float(rtol),
            int(max_it), int(use_cross), int(1 if has_hull else 0),
        )
        if not self.ctx:
            raise RuntimeError("hw_sim_create returned NULL")

    def close(self):
        if self.ctx:
            self.lib.hw_sim_destroy(self.ctx)
            self.ctx = None

    def set_state(self, eta: np.ndarray, phiS: np.ndarray, phi3d: np.ndarray | None = None):
        ef = np.ascontiguousarray(eta.ravel(), dtype=np.float32)
        pf = np.ascontiguousarray(phiS.ravel(), dtype=np.float32)
        if phi3d is not None:
            p3 = np.ascontiguousarray(phi3d.ravel(), dtype=np.float32)
            p3_ptr = p3.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        else:
            p3_ptr = ctypes.POINTER(ctypes.c_float)()
        self.lib.hw_sim_set_state(self.ctx, ef.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), pf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), p3_ptr)

    def set_target(self, etaT: np.ndarray, phiT: np.ndarray):
        ef = np.ascontiguousarray(etaT.ravel(), dtype=np.float32)
        pf = np.ascontiguousarray(phiT.ravel(), dtype=np.float32)
        self.lib.hw_sim_set_target(self.ctx, ef.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), pf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))

    def eval_stage(self, U: float = 0.0, compute_forces: bool = False, dt_bdf: float = 0.0):
        de = np.zeros(self.NF, dtype=np.float32)
        dp = np.zeros(self.NF, dtype=np.float32)
        rc = self.lib.hw_sim_eval_stage(
            self.ctx, float(U), int(1 if compute_forces else 0), float(dt_bdf),
            de.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            dp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc != 0:
            raise RuntimeError(f"hw_sim_eval_stage failed rc={rc}")
        return de.reshape(self.Nx, self.Ny), dp.reshape(self.Nx, self.Ny)

    def rk4_step_calm(self, t: float, dt: float, u_inf: float = 0.0, t_ramp: float = 0.0, compute_forces: bool = False):
        rc = self.lib.hw_sim_rk4_step_calm(self.ctx, float(t), float(dt), float(u_inf), float(t_ramp), int(1 if compute_forces else 0))
        if rc != 0:
            raise RuntimeError(f"hw_sim_rk4_step_calm failed rc={rc}")

    def rk4_step_wave(self, t: float, dt: float, U: float, target_fn):
        """RK4 step with time-varying Airy target updated at each stage."""
        eta0, phiS0, _, _, _ = self.get_state()
        ks_e, ks_p = [], []
        ts = [t, t + 0.5 * dt, t + 0.5 * dt, t + dt]
        fracs = [0.5, 0.5, 1.0, 0.0]
        for s in range(4):
            eT, pT = target_fn(ts[s])
            self.set_target(eT, pT)
            de, dp = self.eval_stage(U=U, compute_forces=False)
            ks_e.append(de); ks_p.append(dp)
            if s < 3:
                f = fracs[s] * dt
                self.set_state(eta0 + f * de, phiS0 + f * dp, phi3d=None)
        eta1 = eta0 + (dt / 6.0) * (ks_e[0] + 2.0 * ks_e[1] + 2.0 * ks_e[2] + ks_e[3])
        phiS1 = phiS0 + (dt / 6.0) * (ks_p[0] + 2.0 * ks_p[1] + 2.0 * ks_p[2] + ks_p[3])
        self.set_state(eta1, phiS1, phi3d=None)

    def get_state(self, want_phi3d: bool = False):
        eta = np.zeros(self.NF, dtype=np.float32)
        phiS = np.zeros(self.NF, dtype=np.float32)
        w = np.zeros(self.NF, dtype=np.float32)
        phi3 = np.zeros(self.N, dtype=np.float32) if want_phi3d else None
        frc = np.zeros(10, dtype=np.float64)
        tm = np.zeros(7, dtype=np.float64)
        self.lib.hw_sim_get_state(
            self.ctx,
            eta.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            phiS.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            w.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            phi3.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if want_phi3d else ctypes.POINTER(ctypes.c_float)(),
            frc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            tm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return (
            eta.reshape(self.Nx, self.Ny).astype(np.float64),
            phiS.reshape(self.Nx, self.Ny).astype(np.float64),
            w.reshape(self.Nx, self.Ny).astype(np.float64),
            frc,
            tm,
        )

    def wave_energy(self) -> tuple[float, float, float]:
        self.eval_stage(U=0.0, compute_forces=False)
        eta, phiS, w, _, _ = self.get_state()
        # Surface trapezoidal weights
        def tw(a):
            if len(a) == 1:
                return np.ones(1)
            out = np.empty_like(a)
            out[0] = 0.5 * (a[1] - a[0])
            out[-1] = 0.5 * (a[-1] - a[-2])
            out[1:-1] = 0.5 * (a[2:] - a[:-2])
            return out
        W = tw(self.x)[:, None] * tw(self.y)[None, :]
        # 4th-order eta_x, eta_y, phi_x, phi_y
        sxi, sxd1, _ = build_hstencil(self.x)
        syi, syd1, _ = build_hstencil(self.y)
        sxi = sxi.reshape(self.Nx, 5); sxd1 = sxd1.reshape(self.Nx, 5)
        syi = syi.reshape(self.Ny, 5); syd1 = syd1.reshape(self.Ny, 5)
        etax = np.sum(sxd1[:, :, None] * eta[sxi, :], axis=1)
        phix = np.sum(sxd1[:, :, None] * phiS[sxi, :], axis=1)
        etay = np.sum(syd1[None, :, :] * eta[:, syi], axis=2)
        phiy = np.sum(syd1[None, :, :] * phiS[:, syi], axis=2)
        flux = w * (1.0 + etax * etax + etay * etay) - (etax * phix + etay * phiy)
        Ek = 0.5 * float(np.sum(W * phiS * flux))
        Ep = 0.5 * GRAV * float(np.sum(W * eta * eta))
        return Ek, Ep, Ek + Ep


# ---------------------------------------------------------------------------
# Level 2: Body-Free Free-Surface Wave Tests (exact port of `test_waves.jl`)
# ---------------------------------------------------------------------------
def run_level2_wave_tests(lib: ctypes.CDLL):
    print("\n================ LEVEL 2: BODY-FREE WAVE TESTS (METAL F32, CUT-CELL RK4) ================")
    far_brick = bake_dummy_far_brick()

    def make_sigma_1d(dz0: float, h: float, ratio: float = 1.1):
        # Match HullWave `sigma_nodes(; Δσ0=dz0/h, ratio=1.1)`
        ds0 = dz0 / h
        s = [0.0]
        cur = 0.0
        step = ds0
        while cur + step < 1.0 - 0.5 * step:
            cur += step
            s.append(cur)
            step *= ratio
        s.append(1.0)
        return -np.array(s[::-1], dtype=np.float64)

    def run_standing(N=32, kA=1e-3, periods=3, steps_per_period=40, upwind=1.0):
        lam = 1.0; k = 2.0 * math.pi / lam; h = 0.5
        x = np.linspace(0.0, lam, N + 1)
        dx = lam / N
        y = np.linspace(0.0, 2.0 * dx, 3)  # 3-node strip = exact 2D physics with Neumann side walls
        sig = make_sigma_1d(0.5 * dx, h, ratio=1.1)
        sim = MetalRK4Sim(lib, x, y, sig, h, far_brick, upwind=upwind, use_cross=1, has_hull=False)
        om_h, om_ex, _ = discrete_dispersion_1d(sig, h, k, dx, sim.wsig)
        Tp = 2.0 * math.pi / om_h
        dt = Tp / steps_per_period
        eta0 = np.broadcast_to((kA / k) * np.cos(k * x)[:, None], (len(x), len(y))).copy()
        phi0 = np.zeros_like(eta0)
        sim.set_state(eta0, phi0)
        _, _, E0 = sim.wave_energy()
        ts = [0.0]; etas = [float(eta0[0, 1])]
        t = 0.0
        nsteps = round(periods * steps_per_period)
        for _ in range(nsteps):
            sim.rk4_step_calm(t, dt, u_inf=0.0, t_ramp=0.0, compute_forces=False)
            t += dt
            e_now, _, _, _, _ = sim.get_state()
            ts.append(t); etas.append(float(e_now[0, 1]))
        _, _, E1 = sim.wave_energy()
        sim.close()
        zc = []
        for i in range(len(etas) - 1):
            if (etas[i] >= 0) != (etas[i + 1] >= 0):
                zc.append(ts[i] - etas[i] * (ts[i + 1] - ts[i]) / (etas[i + 1] - etas[i]))
        Tmeas = 2.0 * (zc[-1] - zc[0]) / (len(zc) - 1)
        return Tmeas, Tp, 2.0 * math.pi / om_ex, E0, E1

    # Test 2.1: Linear standing wave
    Tmeas, Th, Tex, E0, E1 = run_standing(kA=1e-3, periods=3, upwind=1.0)
    per_err = abs(Tmeas / Th - 1.0)
    disc_err = abs(Th / Tex - 1.0)
    e_drift = abs(E1 / E0 - 1.0)
    print(f"  [2.1 Linear standing kA=1e-3, 3T] T_err={per_err:.2e} (<5e-4)  disc={disc_err:.2e} (<1e-2)  E_drift={e_drift:.2e} (<1e-4)")
    assert per_err < 5e-4 and disc_err < 1e-2 and e_drift < 1e-4

    # Test 2.2: Steep nonlinear standing wave (centred & upwind)
    for uw in (0.0, 1.0):
        _, _, _, E0s, E1s = run_standing(kA=0.1, periods=2, upwind=uw)
        ed = abs(E1s / E0s - 1.0)
        print(f"  [2.2 Steep standing kA=0.1, 2T, upwind={uw:.0f}] E_drift={ed:.2e} (<1e-3)")
        assert ed < 1e-3

    # Test 2.3: Upwind 2h saw-tooth decay rate at U = 1 m/s
    N = 32; lam = 1.0; h = 0.5; U = 1.0
    x = np.linspace(0.0, lam, N + 1); dx = lam / N
    y = np.linspace(0.0, 2.0 * dx, 3)
    sig = make_sigma_1d(0.5 * dx, h, ratio=1.1)
    dt = 0.25 * dx / U
    for uw in (0.0, 1.0):
        sim = MetalRK4Sim(lib, x, y, sig, h, far_brick, upwind=uw, use_cross=1, has_hull=False)
        eta0 = np.broadcast_to((1e-6 * ((-1.0) ** np.arange(N + 1)))[:, None], (len(x), len(y))).copy()
        sim.set_state(eta0, np.zeros_like(eta0))
        _, _, E0 = sim.wave_energy()
        t = 0.0
        for _ in range(5):
            sim.rk4_step_calm(t, dt, u_inf=U, t_ramp=0.0)
            t += dt
        _, _, E1 = sim.wave_energy()
        sim.close()
        ratio = E1 / E0
        if uw == 0.0:
            print(f"  [2.3 Saw-tooth U=1, upwind=0] E1/E0={ratio:.6f} (expect ~1.0)")
            assert abs(ratio - 1.0) < 1e-4
        else:
            pred = math.exp(-2.0 * (4.0 * U / (3.0 * dx)) * t)
            rel = abs(math.log(ratio) / math.log(pred) - 1.0)
            print(f"  [2.3 Saw-tooth U=1, upwind=1] E1/E0={ratio:.6e}  pred={pred:.6e}  log_rel_err={rel:.2e} (<5e-3)")
            assert rel < 5e-3

    # Test 2.4: Relaxation zone wave damping
    lam = 1.0; k = 2.0 * math.pi; h = 0.5
    x = np.linspace(0.0, 4.0 * lam, 129); dx = x[1] - x[0]
    y = np.linspace(0.0, 2.0 * dx, 3)
    sig = make_sigma_1d(0.5 * dx, h, ratio=1.1)
    om = math.sqrt(GRAV * k * math.tanh(k * h))
    nu = relaxation_coeff(x, y, nu_max=2.0 * om, xmin=1.5 * lam, xmax=1.5 * lam)
    sim = MetalRK4Sim(lib, x, y, sig, h, far_brick, nu=nu, upwind=1.0, use_cross=1, has_hull=False)
    eta0 = np.broadcast_to((1e-3 * np.cos(k * x))[:, None], (len(x), len(y))).copy()
    sim.set_state(eta0, np.zeros_like(eta0))
    _, _, E0 = sim.wave_energy()
    dt = (2.0 * math.pi / om) / 40.0
    t = 0.0
    for _ in range(200):
        sim.rk4_step_calm(t, dt)
        t += dt
    _, _, E1 = sim.wave_energy()
    sim.close()
    print(f"  [2.4 Sponge absorption, 200 steps] E1/E0={E1/E0:.4f} (<0.05)")
    assert E1 / E0 < 0.05

    # Test 2.5: Head seas at forward speed (U = 1.3288 m/s, lambda = 1 m, 2 s)
    lam = 1.0; k = 2.0 * math.pi / lam; U = 1.3288; dx = 0.025; L = 8.0; zone = 1.5; h = 0.5
    x = np.linspace(-0.5 * L, 0.5 * L, round(L / dx) + 1)
    y = np.linspace(0.0, 2.0 * dx, 3)
    sig = make_sigma_1d(0.5 * dx, h, ratio=1.1)
    A_w = 0.01 / k
    om0 = math.sqrt(GRAV * k * math.tanh(k * h))
    om_e = om0 + k * U
    nu = relaxation_coeff(x, y, nu_max=2.0 * om_e, xmin=zone, xmax=zone)
    sim = MetalRK4Sim(lib, x, y, sig, h, far_brick, nu=nu, upwind=1.0, use_cross=1, has_hull=False)
    e0, p0 = airy_target(A_w, k, math.pi, h, x, y, 0.0, 0.0)
    sim.set_state(e0, p0)
    t = 0.0; dt = 0.009
    t0_w = time.perf_counter()
    for _ in range(222):
        sim.rk4_step_wave(t, dt, U, lambda tt: airy_target(A_w, k, math.pi, h, x, y, tt, U * tt))
        t += dt
    wall_s = time.perf_counter() - t0_w
    eta_end, _, _, _, _ = sim.get_state()
    sim.close()
    inner = np.abs(x) < (0.5 * L - zone - 0.25)
    theta = -k * (x[inner] + U * t) - om0 * t
    M = np.column_stack([np.cos(theta), np.sin(theta), np.ones(np.sum(inner))])
    coef, _, _, _ = np.linalg.lstsq(M, eta_end[inner, 1], rcond=None)
    amp = math.hypot(coef[0], coef[1]) / A_w
    lag = math.atan2(coef[1], coef[0])
    res = float(np.max(np.abs(M @ coef - eta_end[inner, 1]))) / A_w
    print(f"  [2.5 Head seas U=1.33, 2s, 222 RK4 steps in {wall_s:.2f}s] amp={amp:.4f}  lag={lag:+.4f} rad  res={res:.4f}")
    assert abs(amp - 1.0) < 0.02 and abs(lag) < 0.02 and res < 0.04
    print("  >> ALL LEVEL 2 BODY-FREE WAVE TESTS PASSED!")


# ---------------------------------------------------------------------------
# Force Sanity Checks (Hydrostatics + Submerged Sphere d'Alembert Paradox)
# ---------------------------------------------------------------------------
def run_force_sanity_checks(lib: ctypes.CDLL):
    print("\n================ FORCE SANITY CHECKS (HYDROSTATICS & D'ALEMBERT) ================")
    # A. Calm-water Wigley hydrostatics (exact V = 4/9 * L * B * T = 0.022222 m^3 -> Fz = 218.0 N)
    w_brick = bake_wigley_brick(fine_spacing=0.005)
    L, B, T = 2.0, 0.2, 0.125
    exact_buoy = RHO * GRAV * (4.0 / 9.0) * L * B * T
    xw = stretched_nodes(-2.0, 2.0, 0.025, core=(-1.2, 1.2), ratio=1.08)
    yw = stretched_nodes(-1.0, 1.0, 0.025, core=(-0.3, 0.3), ratio=1.08)
    sigw = sigma_nodes_stretched(20, ratio=1.05)
    sim = MetalRK4Sim(lib, xw, yw, sigw, 0.8, w_brick, cg=(0.0, 0.0, 0.0), use_cross=0, has_hull=True)
    sim.set_state(np.zeros((len(xw), len(yw))), np.zeros((len(xw), len(yw))))
    sim.eval_stage(U=0.0, compute_forces=True)
    _, _, _, frc, _ = sim.get_state()
    sim.close()
    buoy_err = abs(frc[9] / exact_buoy - 1.0) * 100.0
    print(f"  [Wigley calm hydrostatics, 25mm] Fz_hydro={frc[9]:.3f} N (exact {exact_buoy:.3f} N, err={buoy_err:.2f}%)  Fx_hydro={frc[6]:+.4f} N")
    assert buoy_err < 3.0 and abs(frc[6]) < 0.1

    # B. Submerged sphere in unbounded-like uniform flow (d'Alembert paradox: steady drag ~ 0)
    s_brick = bake_sphere_brick(fine_spacing=0.005)
    xs = np.linspace(-0.8, 0.8, 65)
    ys = np.linspace(-0.8, 0.8, 65)
    sigs = np.linspace(-1.0, 0.0, 41)
    # Center sphere deep at z = -0.5 in h = 1.0 tank, zero free-surface phi (rigid lid approx -> small image)
    sim_s = MetalRK4Sim(lib, xs, ys, sigs, 1.0, s_brick, cg=(0.0, 0.0, -0.5), use_cross=0, has_hull=True)
    sim_s.set_state(np.zeros((len(xs), len(ys))), np.zeros((len(xs), len(ys))))
    sim_s.eval_stage(U=1.0, compute_forces=True)
    _, _, _, frc_s, _ = sim_s.get_state()
    sim_s.close()
    vol_s = (4.0 / 3.0) * math.pi * (A_RAD ** 3)
    q_ref = 0.5 * RHO * (1.0 ** 2) * math.pi * (A_RAD ** 2)  # dynamic pressure * frontal area = 62.8 N
    print(
        f"  [Sphere d'Alembert U=1.0] Fz_hydro={frc_s[9]:.3f} N (exact {RHO*GRAV*vol_s:.3f} N)  "
        f"Fx_hydro={frc_s[6]:+.4f} N  Fx_steady={frc_s[7]:+.4f} N ({abs(frc_s[7])/q_ref*100:.3f}% of q*A)"
    )
    assert abs(frc_s[7]) / q_ref < 0.01


# ---------------------------------------------------------------------------
# Level 3a: Captive Wigley Forward Speed (`Fn = 0.30`, HullWave tank & grid)
# ---------------------------------------------------------------------------
def build_hullwave_wigley_grid(delta: float, avoid_hull_x: bool = True):
    """Matches HullWave `wigley_forward.jl` tank x=(-4.5,2.6), y=(-2.4,2.4), h=0.8, core=(-2.6,1.3)x(-0.9,0.9)."""
    c0, c1 = -2.6, 1.3
    if avoid_hull_x:
        # Place core x nodes at half-cell offsets from x = +-1.0 (matches HullWave `x_avoid=:hull`)
        k_lo = math.floor((c0 - (-1.0 + 0.5 * delta)) / delta)
        k_hi = math.ceil((c1 - (-1.0 + 0.5 * delta)) / delta)
        xc = (-1.0 + 0.5 * delta) + np.arange(k_lo, k_hi + 1) * delta
    else:
        nc = max(2, round((c1 - c0) / delta))
        xc = np.linspace(c0, c1, nc + 1)
    dx = xc[1] - xc[0]
    ratio = 1.06
    left, cur, step = [], float(xc[0]), dx * ratio
    while cur - step > -4.5 + 0.5 * step:
        cur -= step; left.append(cur); step *= ratio
    left.append(-4.5); left.reverse()
    right, cur, step = [], float(xc[-1]), dx * ratio
    while cur + step < 2.6 - 0.5 * step:
        cur += step; right.append(cur); step *= ratio
    right.append(2.6)
    xw = np.concatenate([left, xc, right])

    yw = stretched_nodes(-2.4, 2.4, delta, core=(-0.9, 0.9), ratio=ratio)
    # Match HullWave's vertical sigma grid: top dz ~ delta, ratio 1.05..1.08 down to h = 0.8
    h = 0.8
    s = [0.0]; cur = 0.0; step = delta / h
    while cur + step < 1.0 - 0.5 * step:
        cur += step; s.append(cur); step *= 1.05
    s.append(1.0)
    sigw = -np.array(s[::-1], dtype=np.float64)
    return xw, yw, sigw, h


def run_wigley_forward(
    lib: ctypes.CDLL, delta: float = 0.04, fn: float = 0.30,
    t_end: float = 4.0, t_ramp: float = 1.0, dt: float | None = None,
    use_cross: int = 1, fine_spacing: float = 0.005, w_brick: dict | None = None,
):
    L, B, T = 2.0, 0.2, 0.125
    # Exact static wetted area of standard parabolic Wigley hull (HullWave `C_w` ref):
    # S_w = 2 * int_{-L/2}^{L/2} int_{-T}^0 sqrt(1 + (dy/dx)^2 + (dy/dz)^2) dz dx
    xi = np.linspace(-1.0, 1.0, 401)
    zt = np.linspace(-1.0, 0.0, 201)
    XI, ZT = np.meshgrid(xi, zt, indexing="ij")
    dydx = (B / L) * (-2.0 * XI) * (1.0 - ZT * ZT)
    dydz = (B / (2.0 * T)) * (1.0 - XI * XI) * (-2.0 * ZT)
    S_wet = 2.0 * float(np.trapezoid(np.trapezoid(np.sqrt(1.0 + dydx ** 2 + dydz ** 2), zt * T, axis=1), xi * (0.5 * L), axis=0))

    U = fn * math.sqrt(GRAV * L)
    if dt is None:
        dt = 0.015 if delta >= 0.035 else 0.009
    xw, yw, sigw, h = build_hullwave_wigley_grid(delta, avoid_hull_x=True)
    Nx, Ny, Nz = len(xw), len(yw), len(sigw)
    N = Nx * Ny * Nz
    print(f"\n================ LEVEL 3a: CAPTIVE WIGLEY (Fn={fn:.3f}, U={U:.4f} m/s, delta={delta*1e3:.0f}mm, {Nx}x{Ny}x{Nz}={N//1000}k) ================")
    print(f"  Static wetted area S_wet = {S_wet:.5f} m^2  |  dt = {dt}s  T_end = {t_end}s  ramp = {t_ramp}s  useCross = {use_cross}")

    if w_brick is None:
        t_b0 = time.perf_counter()
        w_brick = bake_wigley_brick(fine_spacing=fine_spacing)
        print(f"  Baked Wigley two-level brick (h_fine={fine_spacing*1e3:.2f}mm) in {time.perf_counter() - t_b0:.2f}s")

    nu = relaxation_coeff(xw, yw, nu_max=4.0, xmin=1.2, xmax=1.2, ymin=1.2, ymax=1.2)
    sim = MetalRK4Sim(lib, xw, yw, sigw, h, w_brick, cg=(0.0, 0.0, 0.0), nu=nu, upwind=1.0, rtol=2e-7, max_it=30, use_cross=use_cross, has_hull=True)
    sim.set_state(np.zeros((Nx, Ny)), np.zeros((Nx, Ny)))

    nsteps = round(t_end / dt)
    print_every = max(1, nsteps // 10)
    tc = 8.0 * math.pi * U / GRAV
    t_avg0 = max(t_end - tc, 0.5 * t_end)
    t = 0.0
    hist_t, hist_R, hist_Rst, hist_Fz = [], [], [], []
    t_run0 = time.perf_counter()
    for step in range(1, nsteps + 1):
        sim.rk4_step_calm(t, dt, u_inf=U, t_ramp=t_ramp, compute_forces=True)
        t += dt
        if step % print_every == 0 or step == nsteps or t >= t_avg0:
            eta, _, _, frc, tm = sim.get_state()
            R_tot = -frc[0]
            R_hyd = -frc[6]
            R_st = -frc[7]
            R_un = -frc[8]
            Fz_tot = frc[2]
            if t >= t_avg0:
                hist_t.append(t); hist_R.append(R_tot); hist_Rst.append(R_st); hist_Fz.append(Fz_tot)
            if step % print_every == 0 or step == nsteps:
                Cw = R_tot / (0.5 * RHO * U * U * S_wet)
                eta_max = float(np.max(np.abs(eta)))
                ms_step = (time.perf_counter() - t_run0) * 1e3 / step
                print(
                    f"  t={t:5.2f}s (step {step:3d}/{nsteps}): R={R_tot:7.4f} N (hyd={R_hyd:+.4f}, st={R_st:+.4f}, un={R_un:+.4f})  "
                    f"Cw={Cw*1e3:5.3f}e-3  Fz={Fz_tot:6.2f} N  |eta|_max={eta_max*1e3:5.1f} mm  ({ms_step:5.1f} ms/RK4-step)"
                )
    wall_tot = time.perf_counter() - t_run0
    eta_f, _, _, _, tm = sim.get_state()
    sim.close()

    R_mean = float(np.mean(hist_R))
    R_std = float(np.std(hist_R))
    Cw_mean = R_mean / (0.5 * RHO * U * U * S_wet)
    Cw_std = R_std / (0.5 * RHO * U * U * S_wet)
    n_st = max(1.0, tm[5])
    n_nc = int(tm[6])
    mid_h = len(hist_R) // 2
    if mid_h >= 2:
        r_prev = float(np.mean(hist_R[:mid_h]))
        r_last = float(np.mean(hist_R[mid_h:]))
        win_drift = abs(r_last - r_prev) / max(abs(r_last), 1e-6)
    else:
        win_drift = float("inf")
    rel_std = R_std / max(abs(R_mean), 1e-6)
    is_settled = (win_drift <= 0.05) and (rel_std <= 0.25)
    status_tag = "SETTLED" if is_settled else f"NOT SETTLED (win_drift={win_drift*100:.1f}%, rel_std={rel_std*100:.1f}%)"
    print(f"\n  >> {status_tag} (last {t_end - t_avg0:.2f}s = 1 tau=1/4 period): R = {R_mean:.4f} ± {R_std:.4f} N  |  C_w = {Cw_mean*1e3:.3f} ± {Cw_std*1e3:.3f} e-3")
    print(
        f"  >> WALL TIME: {wall_tot:.2f}s for {nsteps} RK4 steps = {wall_tot*1e3/nsteps:.1f} ms/step "
        f"(per stage: asm={tm[0]/n_st:.2f}ms, mg={tm[1]/n_st:.2f}ms, sol={tm[2]/n_st:.2f}ms, fs={tm[3]/n_st:.2f}ms, frc={tm[4]/n_st:.2f}ms, unconv_pcg={n_nc}/{int(tm[5])})"
    )
    assert math.isfinite(Cw_mean) and Cw_mean > 0.0, f"Invalid wave drag C_w={Cw_mean}"
    # Print bow/stern wave crest heights along centreline (y ~ 0)
    j0 = int(np.argmin(np.abs(yw)))
    bow_idx = (xw >= 0.7) & (xw <= 1.2)
    mid_idx = (xw >= -0.3) & (xw <= 0.3)
    trn_idx = (xw >= -1.2) & (xw <= -0.7)
    print(
        f"  >> WAVE PROFILE (y={yw[j0]:.3f}m): bow_crest={np.max(eta_f[bow_idx, j0])*1e3:+.1f} mm  "
        f"mid_trough={np.min(eta_f[mid_idx, j0])*1e3:+.1f} mm  stern={np.max(eta_f[trn_idx, j0])*1e3:+.1f} mm"
    )
    return R_mean, Cw_mean, wall_tot * 1e3 / nsteps, is_settled, win_drift, rel_std, n_nc, int(tm[5])


def main():
    ap = argparse.ArgumentParser(description="Milestone 2 Cut-Cell Zakharov RK4 validation & Wigley benchmark.")
    ap.add_argument("--skip-l2", action="store_true")
    ap.add_argument("--skip-forces", action="store_true")
    ap.add_argument("--wigley-40mm", action="store_true")
    ap.add_argument("--wigley-25mm", action="store_true")
    ap.add_argument("--kajitani-sweep", action="store_true")
    ap.add_argument("--fn", type=float, default=0.30)
    ap.add_argument("--t-end", type=float, default=9.0)
    ap.add_argument("--brick-h", type=float, default=0.0025)
    ap.add_argument("--use-cross", type=int, default=1)
    ap.add_argument("--build-dir", default="/tmp/hw_rk4_metal_lib")
    args = ap.parse_args()

    lam_bin = find_lam_bin(ROOT)
    print(f"Using lam CLI: {lam_bin}")
    lib = build_metal_rk4_lib(lam_bin, args.build_dir)

    if not args.skip_l2:
        run_level2_wave_tests(lib)
    if not args.skip_forces:
        run_force_sanity_checks(lib)
    if args.wigley_40mm:
        run_wigley_forward(lib, delta=0.04, fn=args.fn, t_end=args.t_end, use_cross=args.use_cross, fine_spacing=args.brick_h)
    if args.wigley_25mm:
        run_wigley_forward(lib, delta=0.025, fn=args.fn, t_end=args.t_end, use_cross=args.use_cross, fine_spacing=args.brick_h)
    if args.kajitani_sweep:
        # Compare head-to-head against Kajitani (1983) tank & HullWave 40 mm table in HULLWAVE_COMPARISON.md
        t_b0 = time.perf_counter()
        wb = bake_wigley_brick(fine_spacing=args.brick_h)
        print(f"\nBaked shared Wigley brick (h_fine={args.brick_h*1e3:.2f}mm) in {time.perf_counter() - t_b0:.2f}s")
        refs = [
            (0.250, 1.03, 0.91, 0.15),
            (0.267, 1.12, 0.85, 0.25),
            (0.289, 1.47, 1.39, 0.15),
            (0.316, 1.75, 1.94, 0.15),
            (0.354, 1.72, 1.63, 0.15),
            (0.408, 2.69, 2.56, 0.25),
        ]
        rows = []
        for fn_v, tank_cw, hw_cw, rel_lim in refs:
            # 1 tau=1/4 period T_c = 8*pi*U/g -> run to T_end = max(args.t_end, 2.2*T_c)
            U_v = fn_v * math.sqrt(GRAV * 2.0)
            tc = 8.0 * math.pi * U_v / GRAV
            t_run = max(args.t_end, 2.2 * tc)
            Rm, Cwm, ms_st, settled, w_drift, r_std, n_nc, n_st_tot = run_wigley_forward(
                lib, delta=0.04, fn=fn_v, t_end=t_run, use_cross=args.use_cross, fine_spacing=args.brick_h, w_brick=wb
            )
            rows.append((fn_v, tank_cw, hw_cw, Cwm * 1e3, ms_st, rel_lim, settled, w_drift, r_std, n_nc, n_st_tot))
        print("\n================ KAJITANI (1983) CAPTIVE WIGLEY SWEEP (40mm, Cut-Cell RK4) ================")
        print(
            f"  {'Fn':>6s} | {'Tank Cw':>8s} | {'HullWave 40mm':>13s} | {'CutCell RK4':>11s} | "
            f"{'vs Tank':>8s} | {'vs HW':>8s} | {'Drift':>6s} | {'Std':>6s} | {'Status':>11s} | {'Unconv':>7s} | {'ms/step':>7s}"
        )
        for fn_v, tank_cw, hw_cw, our_cw, ms_st, rel_lim, settled, w_drift, r_std, n_nc, n_st_tot in rows:
            st_lbl = "SETTLED" if settled else "oscillating"
            print(
                f"  {fn_v:6.3f} | {tank_cw:8.2f} | {hw_cw:13.2f} | {our_cw:11.2f} | "
                f"{(our_cw/tank_cw-1)*100:+7.1f}% | {(our_cw/hw_cw-1)*100:+7.1f}% | "
                f"{w_drift*100:5.1f}% | {r_std*100:5.1f}% | {st_lbl:>11s} | {n_nc:2d}/{n_st_tot:<4d} | {ms_st:7.1f}"
            )
            assert n_nc == 0, f"Fn={fn_v:.3f} had {n_nc}/{n_st_tot} unconverged PCG solves"
            assert abs(our_cw / tank_cw - 1.0) <= rel_lim, f"Fn={fn_v:.3f} Cw={our_cw:.2f} vs Tank {tank_cw:.2f} exceeded ±{rel_lim*100:.0f}%"


if __name__ == "__main__":
    main()
