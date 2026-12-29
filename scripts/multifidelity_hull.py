#!/usr/bin/env python3
"""
Phase 4 Multi-Fidelity Hydrodynamic Workflow (`lam_hullwave` <-> `lam_seakeeping`).

Provides zero-translation cross-validation and potential-flow-to-VOF warm-starting
for curved boat hulls using the unified Phase 2-3 `stdlib` conventions:
  - One canonical two-level `SDFBrick` (`forward = -x`, `starboard = +y`, `up = +z`)
  - Exact 180-deg yaw frame mapping into `lam_hullwave` (`+x` advance, `q_pitch * q_yaw180`)
  - Exact sigma-grid 3D potential gradient `grad(phi)` -> stretched VOF initial condition
    `(alpha_0, u_0, z_0, pitch_0)` with smooth sponge and free-surface blending
  - Side-by-side comparison of `lam_hullwave` (Kelvin-preconditioned steady Anderson +
    ITTC-57 friction + optional 2-DOF head-wave RK4) vs `lam_seakeeping` Stage-2 Hybrid
    stretched VOF (`sk2_stretched_mom_sst_hybrid_predict` + `sk6_stretched_forces_moments_hybrid`),
    measuring cold-start vs HullWave-warm-started VOF spin-up speedup and cross-fidelity agreement.

Usage (Apple Silicon Metal GPU curved-hull benchmark):
  python3 scripts/multifidelity_hull.py --cases wigley4,npl4b
  python3 scripts/multifidelity_hull.py --cases wigley4 --waves
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import math
import os
import subprocess
import sys
import time
from typing import Any

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from lam_cache import user_work_dir
from lam_cli import find_lam_bin
from lam_sim import _clang_cmd, compile_kernel_modules
from sdf_brick_py import read_two_level_brick_laminate
from stretched_grid import make_dual_focus_axis, make_stretched_axis, make_stretched_grid_3d

GRAV = 9.81
RHO_W = 1000.0
NU_W = 1.004e-6
SK_CORPUS = os.path.join(ROOT, "lam_seakeeping", "seakeeping.lay")
SK_SCELL_FLOATS = 20
SK_TAIL_FLOATS = 3 + 31 + 1 + 32 * 5  # dims(3) + cfg(31) + sea_flag(1) + sea(160) = 195


@dataclasses.dataclass
class HullCaseSpec:
    """Single canonical curved-hull case specification shared by HullWave and VOF."""

    name: str
    brick: dict[str, Any]
    L: float
    B: float
    T: float
    F: float
    mass: float
    I44: float
    I55: float
    A_wp: float
    I_L: float
    S_wet: float
    U: float
    water_depth: float
    z_cg0: float = 0.0
    brick_forward: str = "-x"  # canonical validation/bricks/* convention
    demihull_offset: float = 0.0  # s / 2 for symmetric catamarans (0 for monohulls)
    tris_demi: np.ndarray | None = None  # optional HullWave (+x advance) demihull mesh for surface steady solver
    brick_hw: dict[str, Any] | None = None  # optional +x-forward brick for MetalSurfaceSteadySolver when brick_forward == "-x"
    efd: dict[str, float] = dataclasses.field(default_factory=dict)


def ittc57_cf(re: float) -> float:
    """ITTC-1957 model-ship correlation line skin-friction coefficient."""
    re_safe = max(float(re), 1.0e4)
    return 0.075 / ((math.log10(re_safe) - 2.0) ** 2)


def ittc57_friction_drag(U: float, L: float, S_wet: float, rho: float = RHO_W, nu: float = NU_W) -> tuple[float, float]:
    """Return `(R_f [N], C_F)` from the ITTC-57 correlation line."""
    cf = ittc57_cf(abs(U) * L / nu)
    rf = 0.5 * rho * (U * U) * S_wet * cf
    return rf, cf


def hw_to_sk_pose(z_eq_hw: float, theta_eq_hw: float, yaw180: bool = True) -> tuple[float, float]:
    """
    Convert HullWave steady equilibrium `(z_eq_hw, theta_eq_hw)` into `lam_seakeeping`
    2-DOF pose `(heave_sk [m], pitch_sk [rad])`.

    With `yaw180=True` (canonical `forward = -x` brick rotated 180 deg about `+z` into
    HullWave's `+x` advance frame), right-hand pitch about `+y_hw` pitches the `+x_hw` bow
    down, whereas in `lam_seakeeping` right-hand pitch about `+y_sk` pitches the `-x_sk`
    bow up — so `pitch_sk = -theta_eq_hw` and `heave_sk = +z_eq_hw`.
    """
    return float(z_eq_hw), float(-theta_eq_hw if yaw180 else theta_eq_hw)


def compute_sigma_grad_phi(
    xw: np.ndarray,
    yw: np.ndarray,
    sigw: np.ndarray,
    h_hw: float,
    eta_hw: np.ndarray,
    phi_hw: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute physical Cartesian velocity perturbation `(ux, uy, uz) = grad(phi)` on a
    sigma-transformed grid supporting both HullWave's `sig in [-1, 0]` (`z = eta + sig * H`)
    and normalized `sig in [0, 1]` (`z = -h + sig * H`) conventions via `s01 = (sig - sig[0]) / (sig[-1] - sig[0])`:
        dphi/dz = (1 / H) * dphi/ds01
        dphi/dx = (dphi/dx)|_s01 - (s01 / H) * (deta/dx) * (dphi/ds01)
        dphi/dy = (dphi/dy)|_s01 - (s01 / H) * (deta/dy) * (dphi/ds01)
    """
    xw = np.asarray(xw, dtype=np.float64)
    yw = np.asarray(yw, dtype=np.float64)
    sigw = np.asarray(sigw, dtype=np.float64)
    eta = np.asarray(eta_hw, dtype=np.float64)
    phi = np.asarray(phi_hw, dtype=np.float64)

    sig_span = max(float(sigw[-1] - sigw[0]), 1.0e-12)
    s01 = (sigw - sigw[0]) / sig_span

    edge_x = 2 if len(xw) >= 3 else 1
    edge_y = 2 if len(yw) >= 3 else 1
    edge_z = 2 if len(s01) >= 3 else 1

    dphi_dx_s = np.gradient(phi, xw, axis=0, edge_order=edge_x) if len(xw) > 1 else np.zeros_like(phi)
    dphi_dy_s = np.gradient(phi, yw, axis=1, edge_order=edge_y) if len(yw) > 1 else np.zeros_like(phi)
    dphi_ds01 = np.gradient(phi, s01, axis=2, edge_order=edge_z) if len(s01) > 1 else np.zeros_like(phi)

    deta_dx = np.gradient(eta, xw, axis=0, edge_order=edge_x) if len(xw) > 1 else np.zeros_like(eta)
    deta_dy = np.gradient(eta, yw, axis=1, edge_order=edge_y) if len(yw) > 1 else np.zeros_like(eta)

    H = np.maximum(float(h_hw) + eta, 1.0e-6)
    inv_H = 1.0 / H[:, :, None]
    s01_3 = s01[None, None, :]

    uz = dphi_ds01 * inv_H
    ux = dphi_dx_s - (s01_3 * inv_H) * deta_dx[:, :, None] * dphi_ds01
    uy = dphi_dy_s - (s01_3 * inv_H) * deta_dy[:, :, None] * dphi_ds01
    return ux, uy, uz


def _interp1d_weights(axis: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized 1D linear interpolation indices `(i0, i1)` and fraction `t in [0, 1]`."""
    n = len(axis)
    if n == 1:
        z = np.zeros_like(q, dtype=np.int64)
        return z, z, np.zeros_like(q, dtype=np.float64)
    qc = np.clip(q, axis[0], axis[-1])
    i1 = np.clip(np.searchsorted(axis, qc, side="right"), 1, n - 1)
    i0 = i1 - 1
    denom = np.maximum(axis[i1] - axis[i0], 1.0e-12)
    t = np.clip((qc - axis[i0]) / denom, 0.0, 1.0)
    return i0, i1, t


def _smoothstep01(x: np.ndarray) -> np.ndarray:
    t = np.clip(x, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def project_hullwave_to_vof_ic(
    xw: np.ndarray,
    yw: np.ndarray,
    sigw: np.ndarray,
    h_hw: float,
    eta_hw: np.ndarray,
    phi_hw: np.ndarray,
    U: float,
    pos_sk: np.ndarray,
    dxyz_sk: np.ndarray,
    bc_sk: np.ndarray,
    z_eq_hw: float = 0.0,
    theta_eq_hw: float = 0.0,
    yaw180: bool = True,
    u_pert_cap_ratio: float = 1.25,
    domain_taper_frac: float = 0.08,
) -> dict[str, Any]:
    """
    Project a converged `lam_hullwave` steady potential-flow state `(eta_hw, phi_hw, z_eq, theta_eq)`
    onto a `lam_seakeeping` rectilinear stretched VOF grid `(pos_sk, dxyz_sk, bc_sk)`.

    Returns a dict with:
      - `alpha0`: `(nx, ny, nz)` float32 initial water volume fraction
      - `vel0`:   `(nx, ny, nz, 3)` float32 initial velocity `(u, v, w)` in VOF tank frame (`+U` freestream)
      - `eta_sk`: `(nx, ny)` float64 projected free-surface elevation at `(x_sk, y_sk)`
      - `z_0_sk`: float initial heave offset [m]
      - `pitch_0_sk`: float initial pitch angle [rad]
      - `stats`: summary diagnostics (`eta_min`, `eta_max`, `u_pert_max`)
    """
    xw = np.asarray(xw, dtype=np.float64)
    yw = np.asarray(yw, dtype=np.float64)
    sigw = np.asarray(sigw, dtype=np.float64)
    eta_hw = np.asarray(eta_hw, dtype=np.float64)
    phi_hw = np.asarray(phi_hw, dtype=np.float64)

    pos = np.asarray(pos_sk, dtype=np.float64)
    dxyz = np.asarray(dxyz_sk, dtype=np.float64)
    bc = np.asarray(bc_sk, dtype=np.float64)
    nx, ny, nz, _ = pos.shape

    ux_hw, uy_hw, uz_hw = compute_sigma_grad_phi(xw, yw, sigw, h_hw, eta_hw, phi_hw)

    # Map VOF (x_sk, y_sk) -> HullWave (x_hw, y_hw).
    # For canonical forward=-x bricks rotated 180 deg into HullWave (+x advance):
    #   (x_hw, y_hw) = (-x_sk, -y_sk)
    x_2d = pos[:, :, 0, 0]
    y_2d = pos[:, :, 0, 1]
    xq_2d = -x_2d if yaw180 else x_2d
    yq_2d = -y_2d if yaw180 else y_2d

    # Smooth window inside HullWave's [xw[0], xw[-1]] x [yw[0], yw[-1]] domain so any
    # larger VOF domain blends cleanly to flat calm freestream with zero discontinuity.
    lx = max(float(xw[-1] - xw[0]), 1.0e-6)
    ly = max(float(yw[-1] - yw[0]), 1.0e-6)
    mx = max(domain_taper_frac * lx, 1.0e-6)
    my = max(domain_taper_frac * ly, 1.0e-6)
    wx_dom = _smoothstep01((xq_2d - xw[0]) / mx) * _smoothstep01((xw[-1] - xq_2d) / mx)
    wy_dom = _smoothstep01((yq_2d - yw[0]) / my) * _smoothstep01((yw[-1] - yq_2d) / my)
    w_dom = wx_dom * wy_dom  # (nx, ny)

    # Bilinear interpolation of eta_hw(xq, yq)
    ix0, ix1, tx = _interp1d_weights(xw, xq_2d)
    iy0, iy1, ty = _interp1d_weights(yw, yq_2d)
    w00 = (1.0 - tx) * (1.0 - ty)
    w10 = tx * (1.0 - ty)
    w01 = (1.0 - tx) * ty
    w11 = tx * ty

    eta_raw = (
        w00 * eta_hw[ix0, iy0]
        + w10 * eta_hw[ix1, iy0]
        + w01 * eta_hw[ix0, iy1]
        + w11 * eta_hw[ix1, iy1]
    )

    # Sponge taper from VOF bc mask: 1 inside fluid interior (bc == 0), smoothly -> 0 in sponges.
    w_sp = np.where(bc <= -1.125, 0.0, np.clip(1.0 - np.abs(bc), 0.0, 1.0))
    w_tot = w_sp * w_dom[:, :, None]

    # Representative 2D eta using the horizontal sponge factor from mid-water cells
    iz_mid = min(max(nz // 2, 1), nz - 2) if nz >= 3 else 0
    w_sp_2d = np.where(bc[:, :, iz_mid] <= -1.125, 0.0, np.clip(1.0 - np.abs(bc[:, :, iz_mid]), 0.0, 1.0))
    eta_sk_2d = eta_raw * w_dom * w_sp_2d

    # Exact sigma query for each VOF cell center z_sk (supports both sig in [-1, 0] and [0, 1])
    z_3d = pos[:, :, :, 2]
    dz_3d = np.maximum(dxyz[:, :, :, 2], 1.0e-6)
    eta_3d = eta_raw[:, :, None] * w_tot
    H_raw = np.maximum(float(h_hw) + eta_raw[:, :, None], 1.0e-6)
    s01_q = np.clip((z_3d + float(h_hw)) / H_raw, 0.0, 1.0)
    sig_q = sigw[0] + (sigw[-1] - sigw[0]) * s01_q
    iz0, iz1, tz = _interp1d_weights(sigw, sig_q)

    # Trilinear interpolation of (ux_hw, uy_hw, uz_hw)
    ix0_3 = ix0[:, :, None]
    ix1_3 = ix1[:, :, None]
    iy0_3 = iy0[:, :, None]
    iy1_3 = iy1[:, :, None]
    w00_3 = w00[:, :, None]
    w10_3 = w10[:, :, None]
    w01_3 = w01[:, :, None]
    w11_3 = w11[:, :, None]

    def _trilin(field: np.ndarray) -> np.ndarray:
        f_lo = (
            w00_3 * field[ix0_3, iy0_3, iz0]
            + w10_3 * field[ix1_3, iy0_3, iz0]
            + w01_3 * field[ix0_3, iy1_3, iz0]
            + w11_3 * field[ix1_3, iy1_3, iz0]
        )
        f_hi = (
            w00_3 * field[ix0_3, iy0_3, iz1]
            + w10_3 * field[ix1_3, iy0_3, iz1]
            + w01_3 * field[ix0_3, iy1_3, iz1]
            + w11_3 * field[ix1_3, iy1_3, iz1]
        )
        return (1.0 - tz) * f_lo + tz * f_hi

    ux_i = _trilin(ux_hw)
    uy_i = _trilin(uy_hw)
    uz_i = _trilin(uz_hw)

    # Guard against cut-cell corner spikes inside the solid hull volume
    u_cap = max(float(u_pert_cap_ratio) * max(abs(U), 0.25), 0.5)
    u_mag = np.sqrt(ux_i * ux_i + uy_i * uy_i + uz_i * uz_i)
    scale = np.where(u_mag > u_cap, u_cap / np.maximum(u_mag, 1.0e-12), 1.0)
    ux_i *= scale
    uy_i *= scale
    uz_i *= scale

    # Smoothly damp perturbation velocity across the free surface into air (where air stays at +U)
    w_air = _smoothstep01(0.5 + (eta_3d - z_3d) / (2.0 * dz_3d))
    w_vel = w_tot * w_air

    vel0 = np.zeros((nx, ny, nz, 3), dtype=np.float64)
    if yaw180:
        # v_hw = (-U + ux_hw, uy_hw, uz_hw) -> 180-deg z-rotation -> v_sk = (+U - ux_hw, -uy_hw, +uz_hw)
        vel0[..., 0] = U - w_vel * ux_i
        vel0[..., 1] = -w_vel * uy_i
        vel0[..., 2] = +w_vel * uz_i
    else:
        vel0[..., 0] = U + w_vel * ux_i
        vel0[..., 1] = +w_vel * uy_i
        vel0[..., 2] = +w_vel * uz_i

    # Zero velocity in solid tank walls (bc in (-1.75, -1.125]); keep freestream in atmosphere (bc < -1.75)
    wall_mask = (bc <= -1.125) & (bc >= -1.75)
    vel0[wall_mask] = 0.0
    atm_mask = bc < -1.75
    vel0[atm_mask, 0] = U
    vel0[atm_mask, 1] = 0.0
    vel0[atm_mask, 2] = 0.0

    alpha0 = np.clip(0.5 + (eta_3d - z_3d) / dz_3d, 0.0, 1.0)
    alpha0[bc <= -1.125] = 0.0

    z_0_sk, pitch_0_sk = hw_to_sk_pose(z_eq_hw, theta_eq_hw, yaw180=yaw180)
    u_pert_max = float(np.max(np.sqrt((vel0[..., 0] - U) ** 2 + vel0[..., 1] ** 2 + vel0[..., 2] ** 2) * (bc > -1.125)))
    return {
        "alpha0": alpha0.astype(np.float32),
        "vel0": vel0.astype(np.float32),
        "eta_sk": eta_sk_2d,
        "z_0_sk": z_0_sk,
        "pitch_0_sk": pitch_0_sk,
        "stats": {
            "eta_min_mm": float(np.min(eta_sk_2d)) * 1e3,
            "eta_max_mm": float(np.max(eta_sk_2d)) * 1e3,
            "u_pert_max_m_s": u_pert_max,
        },
    }


def measure_settling_step(series: np.ndarray, rel_tol: float = 0.03, tail_frac: float = 0.25, window: int = 40) -> int:
    """
    Return the earliest step index `k` after which the rolling mean of `series` stays within
    `rel_tol` of the final tail average (or `len(series)` if never settled).
    """
    arr = np.asarray(series, dtype=np.float64)
    n = len(arr)
    if n < max(window, 10):
        return n
    tail_n = max(10, int(round(tail_frac * n)))
    target = float(np.mean(arr[-tail_n:]))
    scale = max(abs(target), 1.0e-6)
    kernel = np.ones(window, dtype=np.float64) / float(window)
    smooth = np.convolve(arr, kernel, mode="valid")
    outside = np.where(np.abs(smooth - target) > rel_tol * scale)[0]
    if len(outside) == 0:
        return window
    last_out = int(outside[-1]) + 1
    return min(n, last_out + window)


# ---------------------------------------------------------------------------
# Self-Contained Stretched Stage-2 Hybrid 2-DOF VOF Metal Runner
# ---------------------------------------------------------------------------

def write_hull_brick_bin(path: str, brick: dict, demi: float = 0.0) -> None:
    """Write two-level SDFBrick binary matching `validate_stretched_grid._compile_stretched_sk0_module`."""
    from validate_interfoam_sdf import pack_two_level_dims_f32, pack_two_level_geom_f32

    pool = np.asarray(brick["pool_f32"], dtype=np.float32)
    # Note: `lam_mod_sk0s_m_load` reads the body payload as f32 (converting slots via lroundf).
    slots = np.asarray(brick["slots"], dtype=np.float32)
    coarse = np.asarray(brick["coarse_f32"], dtype=np.float32)
    bdims = np.asarray(pack_two_level_dims_f32(brick), dtype=np.float32)
    bgeom = np.asarray(pack_two_level_geom_f32(brick), dtype=np.float32)
    with open(path, "wb") as f:
        np.array([len(pool), len(slots), len(coarse)], dtype=np.int32).tofile(f)
        pool.tofile(f)
        slots.tofile(f)
        coarse.tofile(f)
        bdims.tofile(f)
        bgeom.tofile(f)
        np.array([float(demi)], dtype=np.float32).tofile(f)


def compile_stretched_hybrid_2dof_runner(
    lam_bin: str,
    nx: int,
    ny: int,
    nz: int,
    out_dir: str,
    use_hybrid: bool = True,
) -> str:
    """
    Compile a 100% GPU-resident stretched-grid 2-DOF (heave + pitch) Metal FSI binary
    using Phase 3's Stage-2 Hybrid (`sk2_stretched_mom_sst_hybrid_predict` +
    `sk6_stretched_forces_moments_hybrid`) or baseline smooth SST kernels.

    CLI:
      fsi_hybrid_metal in.bin brick.bin n_steps dof_mask mass I44 I55 omega_e
                       fz_tare my_tare z_cg0_ref init_pitch_rad gamma ramp_steps sub_it trace.csv
    """
    from validate_stretched_grid import _compile_stretched_sk0_module

    os.makedirs(out_dir, exist_ok=True)
    bin_path = os.path.join(out_dir, "fsi_hybrid_metal")
    if os.path.exists(bin_path):
        return bin_path

    n_cells = nx * ny * nz
    sk0_info = _compile_stretched_sk0_module(lam_bin, n_cells, os.path.join(out_dir, "sk0s"))
    stages = [
        "sk2_stretched_mom_sst_hybrid_predict" if use_hybrid else "sk2_stretched_mom_sst_predict",
        "sk3_stretched_prgh_rhs_init",
        "sk4_stretched_prgh_mg",
        "sk5_stretched_vof_vel_step",
        "sk6_stretched_forces_moments_hybrid" if use_hybrid else "sk6_stretched_forces_moments",
    ]
    mods = compile_kernel_modules(lam_bin, SK_CORPUS, stages, n_cells, os.path.join(out_dir, "mods"), build_metal=True)
    state_floats = SK_SCELL_FLOATS * n_cells
    in_floats = state_floats + SK_TAIL_FLOATS

    src = f"""#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

extern void lam_mod_sk0s_m_init(id<MTLDevice>);
extern void lam_mod_sk0s_m_load(id<MTLDevice>, const char*);
extern void lam_mod_sk0s_m_encode(id<MTLDevice>, id<MTLCommandQueue>, id<MTLCommandBuffer>*, id<MTLComputeCommandEncoder>*, id<MTLBuffer>, int32_t, id<MTLBuffer>, const float*, id<MTLBuffer>, uint32_t*);
extern void lam_mod_m_init_0(id<MTLDevice>);
extern void lam_mod_m_init_1(id<MTLDevice>);
extern void lam_mod_m_init_2(id<MTLDevice>);
extern void lam_mod_m_init_3(id<MTLDevice>);
extern void lam_mod_m_init_4(id<MTLDevice>);
extern void lam_mod_m_reset_0(void);
extern void lam_mod_m_encode_0(id<MTLDevice>, id<MTLCommandQueue>, id<MTLCommandBuffer>*, id<MTLComputeCommandEncoder>*, id<MTLBuffer>, int32_t, id<MTLBuffer>, const float*, id<MTLBuffer>, uint32_t*);
extern void lam_mod_m_encode_1(id<MTLDevice>, id<MTLCommandQueue>, id<MTLCommandBuffer>*, id<MTLComputeCommandEncoder>*, id<MTLBuffer>, int32_t, id<MTLBuffer>, const float*, id<MTLBuffer>, uint32_t*);
extern void lam_mod_m_encode_2(id<MTLDevice>, id<MTLCommandQueue>, id<MTLCommandBuffer>*, id<MTLComputeCommandEncoder>*, id<MTLBuffer>, int32_t, id<MTLBuffer>, const float*, id<MTLBuffer>, uint32_t*);
extern void lam_mod_m_encode_3(id<MTLDevice>, id<MTLCommandQueue>, id<MTLCommandBuffer>*, id<MTLComputeCommandEncoder>*, id<MTLBuffer>, int32_t, id<MTLBuffer>, const float*, id<MTLBuffer>, uint32_t*);
extern void lam_mod_m_reduce_4(id<MTLDevice>, id<MTLCommandQueue>, id<MTLBuffer>, int32_t, id<MTLBuffer>, const float*, float*, uint32_t*);

static void pitch_to_quat(double pitch, float* q4) {{
    q4[0] = (float)cos(0.5 * pitch);
    q4[1] = 0.0f;
    q4[2] = (float)sin(0.5 * pitch);
    q4[3] = 0.0f;
}}

static double now_ms(void) {{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}}

int main(int argc, char** argv) {{
    @autoreleasepool {{
        if (argc < 16) {{
            fprintf(stderr, "usage: %s in.bin brick.bin n_steps dof_mask mass I44 I55 omega_e fz_tare my_tare z_cg0_ref init_pitch_rad gamma ramp_steps sub_it trace.csv\\n", argv[0]);
            return 1;
        }}
        const char* in_path = argv[1];
        const char* brick_path = argv[2];
        int n_steps = atoi(argv[3]);
        int dof_mask = atoi(argv[4]);
        double mass = atof(argv[5]);
        double I44 = atof(argv[6]);
        double I55 = atof(argv[7]);
        double omega_e = atof(argv[8]);
        double fz_tare = atof(argv[9]);
        double my_tare = atof(argv[10]);
        double z_cg0_ref = atof(argv[11]);
        double init_pitch_rad = atof(argv[12]);
        double gamma = atof(argv[13]);
        int ramp_steps = atoi(argv[14]);
        int sub_it = atoi(argv[15]);
        const char* trace_path = argv[16];
        (void)I44;

        FILE* fi = fopen(in_path, "rb");
        if (!fi) {{ fprintf(stderr, "open %s failed\\n", in_path); return 2; }}
        float* host_in = (float*)malloc((size_t){in_floats}u * sizeof(float));
        if (!host_in || fread(host_in, sizeof(float), (size_t){in_floats}u, fi) != (size_t){in_floats}u) {{
            fprintf(stderr, "short read %s\\n", in_path);
            return 3;
        }}
        fclose(fi);

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {{ fprintf(stderr, "no Metal device\\n"); return 4; }}
        id<MTLCommandQueue> q = [dev newCommandQueue];
        lam_mod_sk0s_m_init(dev);
        lam_mod_sk0s_m_load(dev, brick_path);
        lam_mod_m_init_0(dev);
        lam_mod_m_init_1(dev);
        lam_mod_m_init_2(dev);
        lam_mod_m_init_3(dev);
        lam_mod_m_init_4(dev);
        lam_mod_m_reset_0();

        id<MTLBuffer> bufA = [dev newBufferWithLength:(size_t){state_floats}u * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufB = [dev newBufferWithLength:(size_t){state_floats}u * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> flt = [dev newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
        memcpy([bufA contents], host_in, (size_t){state_floats}u * sizeof(float));
        memset([flt contents], 0, sizeof(uint32_t));

        float tail[{SK_TAIL_FLOATS}];
        memcpy(tail, host_in + {state_floats}u, (size_t){SK_TAIL_FLOATS}u * sizeof(float));
        free(host_in);

        double dt = (double)tail[3];
        double z_cg = (double)tail[23];
        double pitch = init_pitch_rad;
        double vz = 0.0, wy = 0.0;
        double az_f = 0.0, ay_f = 0.0;
        double z_lim = 0.45;
        int clamp_hits = 0;
        uint32_t fault = 0u;

        pitch_to_quat(pitch, tail + 24);
        tail[28] = 0.0f; tail[29] = 0.0f; tail[30] = 0.0f;
        tail[31] = 0.0f; tail[32] = 0.0f; tail[33] = 0.0f;

        // Initial sk0 geometry slice at starting pose
        {{
            id<MTLCommandBuffer> cb = nil;
            id<MTLComputeCommandEncoder> enc = nil;
            lam_mod_sk0s_m_encode(dev, q, &cb, &enc, flt, {n_cells}, bufA, tail, bufB, &fault);
            if (enc) [enc endEncoding];
            if (cb) {{ [cb commit]; [cb waitUntilCompleted]; }}
            id<MTLBuffer> tmp = bufA; bufA = bufB; bufB = tmp;
        }}

        FILE* ft = fopen(trace_path, "w");
        fprintf(ft, "step,t_s,heave_m,pitch_deg,fx_N,fy_N,fz_N,my_Nm,water_vol\\n");

        double t0_ms = now_ms();
        for (int step = 0; step < n_steps; step++) {{
            double t_cur = (double)step * dt;
            double t_next = (double)(step + 1) * dt;
            double ramp = (ramp_steps > 0 && step < ramp_steps) ? ((double)(step + 1) / (double)ramp_steps) : 1.0;

            tail[13] = (float)(omega_e * t_cur);
            tail[23] = (float)z_cg;
            pitch_to_quat(pitch, tail + 24);
            tail[30] = (float)vz;
            tail[32] = (float)wy;

            id<MTLCommandBuffer> cb = nil;
            id<MTLComputeCommandEncoder> enc = nil;
            // Re-slice geometry on moving-body steps (or step 0)
            if (dof_mask != 0 && step > 0) {{
                lam_mod_sk0s_m_encode(dev, q, &cb, &enc, flt, {n_cells}, bufA, tail, bufB, &fault);
                id<MTLBuffer> t0 = bufA; bufA = bufB; bufB = t0;
            }}
            lam_mod_m_encode_0(dev, q, &cb, &enc, flt, {n_cells}, bufA, tail, bufB, &fault);
            id<MTLBuffer> t1 = bufA; bufA = bufB; bufB = t1;
            lam_mod_m_encode_1(dev, q, &cb, &enc, flt, {n_cells}, bufA, tail, bufB, &fault);
            id<MTLBuffer> t2 = bufA; bufA = bufB; bufB = t2;
            lam_mod_m_encode_2(dev, q, &cb, &enc, flt, {n_cells}, bufA, tail, bufB, &fault);
            id<MTLBuffer> t3 = bufA; bufA = bufB; bufB = t3;
            lam_mod_m_encode_3(dev, q, &cb, &enc, flt, {n_cells}, bufA, tail, bufB, &fault);
            id<MTLBuffer> t4 = bufA; bufA = bufB; bufB = t4;
            if (enc) [enc endEncoding];
            if (cb) {{ [cb commit]; [cb waitUntilCompleted]; }}

            float w8[8] = {{0}};
            lam_mod_m_reduce_4(dev, q, flt, {n_cells}, bufA, tail, w8, &fault);

            double fz_net = ((double)w8[4] - fz_tare) * ramp;
            double my_net = ((double)w8[6] - my_tare) * ramp;

            if (dof_mask & 4) {{
                double az_raw = fz_net / mass;
                az_f = (sub_it > 0) ? (gamma * az_raw + (1.0 - gamma) * az_f) : az_raw;
                double vz_new = vz + dt * az_f;
                z_cg += 0.5 * dt * (vz + vz_new);
                vz = vz_new;
                if (z_cg - z_cg0_ref > z_lim) {{ z_cg = z_cg0_ref + z_lim; if (vz > 0) vz = 0; clamp_hits++; }}
                if (z_cg - z_cg0_ref < -z_lim) {{ z_cg = z_cg0_ref - z_lim; if (vz < 0) vz = 0; clamp_hits++; }}
            }}
            if (dof_mask & 16) {{
                double ay_raw = my_net / I55;
                ay_f = (sub_it > 0) ? (gamma * ay_raw + (1.0 - gamma) * ay_f) : ay_raw;
                double wy_new = wy + dt * ay_f;
                pitch += 0.5 * dt * (wy + wy_new);
                wy = wy_new;
                if (pitch > 0.65) {{ pitch = 0.65; if (wy > 0) wy = 0; clamp_hits++; }}
                if (pitch < -0.65) {{ pitch = -0.65; if (wy < 0) wy = 0; clamp_hits++; }}
            }}
            fprintf(ft, "%d,%.6f,%.6f,%.5f,%.5f,%.5f,%.5f,%.5f,%.6f\\n",
                    step + 1, t_next, z_cg - z_cg0_ref, pitch * 57.29577951308232,
                    (double)w8[2], (double)w8[3], (double)w8[4], (double)w8[6], (double)w8[0]);
        }}
        double wall_ms = now_ms() - t0_ms;
        fclose(ft);
        double mcups = ((double){n_cells} * (double)n_steps) / (wall_ms * 1e3);
        printf("steps=%d wall_ms=%.1f ms_per_step=%.2f MCUPS=%.1f clamp_hits=%d fault=0x%x\\n",
               n_steps, wall_ms, wall_ms / (double)(n_steps > 0 ? n_steps : 1), mcups, clamp_hits, fault);
        return fault ? 9 : 0;
    }}
}}
"""
    drv_m = os.path.join(out_dir, "driver_fsi_hybrid.m")
    with open(drv_m, "w", encoding="utf-8") as f:
        f.write(src)
    subprocess.run(
        _clang_cmd()
        + ["-O3", "-fobjc-arc", drv_m, sk0_info["m_obj"], *mods["m_objs"], "-o", bin_path,
           "-framework", "Foundation", "-framework", "Metal", "-lm"],
        check=True,
    )
    return bin_path


def build_stretched_vof_tank_grid(
    nx: int,
    ny: int,
    nz: int,
    fine_x_lo: float,
    fine_x_hi: float,
    dx_core: float,
    fine_y_half: float,
    dy_core: float,
    fine_z_lo: float,
    fine_z_hi: float,
    dz_core: float,
    nx_sp: int = 12,
    ny_sp: int = 8,
    n_lo_x: int | None = None,
    n_hi_z: int | None = None,
    demihull_offset: float = 0.0,
) -> dict[str, Any]:
    """Construct a rectilinear stretched VOF tank grid + 4-wall sponge `bc` mask.

    When `demihull_offset > 0` (symmetric catamaran), clusters fine transverse cells around
    both demihulls `y = +-demihull_offset` via `make_dual_focus_axis` with an even tunnel cell
    count so the symmetry centerplane `y = 0` sits on an exact cell face.
    """
    n_fine_x = max(1, int(round((fine_x_hi - fine_x_lo) / dx_core)))
    rem_x = max(0, nx - n_fine_x)
    n_lo_x_eff = min(n_lo_x if n_lo_x is not None else max(2, (rem_x * 2) // 5), max(0, rem_x - 2)) if rem_x >= 4 else rem_x // 2
    k_lo_z = math.floor(fine_z_lo / dz_core)
    k_hi_z = math.ceil(fine_z_hi / dz_core)
    rem_z = max(0, nz - max(1, k_hi_z - k_lo_z))
    n_hi_z_eff = min(n_hi_z if n_hi_z is not None else max(2, rem_z // 4), max(0, rem_z - 2)) if rem_z >= 4 else rem_z // 2

    cx, wx, fx = make_stretched_axis(nx, fine_x_lo, fine_x_hi, dx_core, n_lo=n_lo_x_eff, max_ratio=1.14)
    y_demi = abs(float(demihull_offset))
    if y_demi > 1.0e-6:
        # Dual-focus transverse axis: symmetric fine windows around y = +-y_demi with even
        # tunnel cells so the symmetry centerplane y = 0 sits on an exact cell face.
        if ny % 2 != 0:
            raise ValueError(f"Dual-focus catamaran grid requires even ny for exact y=0 face-snap, got ny={ny}")
        if ny < 12:
            raise ValueError(f"Dual-focus catamaran grid requires ny >= 12, got ny={ny}")
        max_ratio_y = 1.20
        half_pad = min(max(float(fine_y_half), 1.5 * dy_core), 0.72 * y_demi)
        # Ensure enough clear tunnel gap for at least 2 cells without violating max_ratio_y.
        if 2.0 * (y_demi - half_pad) < 1.85 * dy_core:
            half_pad = max(0.5 * dy_core, y_demi - 0.925 * dy_core)
        n_focus = max(4, int(round((2.0 * half_pad) / dy_core)))
        dx_f = (2.0 * half_pad) / float(n_focus)
        gap = max(2.0 * (y_demi - half_pad), 1.0e-6)
        # Choose even n_mid so mid-tunnel cell width stays close to dx_f (never trips max_ratio_y
        # even at tight s/L <= 0.20).
        n_mid_max_ratio = max(2, int(math.floor(gap / (dx_f / 1.15))))
        if n_mid_max_ratio % 2 != 0:
            n_mid_max_ratio = max(2, n_mid_max_ratio - 1)
        n_mid = max(2, min(n_mid_max_ratio, int(round(gap / (1.05 * dx_f)))))
        if n_mid % 2 != 0:
            n_mid = max(2, n_mid - 1)
        # First prefer outer sponge margin; then guarantee exact cell count `2*n_focus + n_mid + 2*n_out == ny`
        # with `n_out >= 2` (never silently overrunning `ny`).
        min_out_pref = max(ny_sp + 2, 4)
        while 2 * n_focus + n_mid + 2 * min_out_pref > ny and n_focus > 4:
            n_focus -= 1
        while 2 * n_focus + n_mid + 2 * min_out_pref > ny and n_mid > 4:
            n_mid -= 2
        while 2 * n_focus + n_mid + 4 > ny and n_focus > 2:
            n_focus -= 1
        while 2 * n_focus + n_mid + 4 > ny and n_mid > 2:
            n_mid -= 2
        rem_y = ny - (2 * n_focus + n_mid)
        n_out = rem_y // 2
        assert n_out >= 2 and 2 * n_focus + n_mid + 2 * n_out == ny, (
            f"Dual-focus cell allocation mismatch: ny={ny}, n_focus={n_focus}, n_mid={n_mid}, n_out={n_out}"
        )
        cy, wy, fy = make_dual_focus_axis(
            -y_demi - half_pad, -y_demi + half_pad, n_focus,
            +y_demi - half_pad, +y_demi + half_pad, n_focus,
            n_mid=n_mid, n_up=n_out, n_dn=n_out, max_ratio=max_ratio_y,
        )
        assert len(cy) == ny, f"Dual-focus axis produced {len(cy)} cells, expected {ny}"
    else:
        cy, wy, fy = make_stretched_axis(ny, -fine_y_half, fine_y_half, dy_core, max_ratio=1.16, snap_face=0.0)
    cz, wz, fz = make_stretched_axis(nz, fine_z_lo, fine_z_hi, dz_core, n_hi=n_hi_z_eff, max_ratio=1.16, snap_face=0.0)
    pos, dxyz = make_stretched_grid_3d(cx, wx, cy, wy, cz, wz)
    # iz=0 is the solid bed wall cell (`bc = -1.25`), so the wet fluid column starts at face `fz[1]`.
    water_depth = float(-fz[1])
    dx_ref = float(np.cbrt(wx.min() * wy.min() * wz.min()))

    bc = np.zeros((nx, ny, nz), dtype=np.float32)
    # Inlet (+bc) and outlet (-bc) sponges along x
    for ix in range(1, min(nx_sp + 1, nx - 1)):
        s = 1.0 - (ix - 0.5) / float(nx_sp)
        bc[ix, :, :] = np.maximum(bc[ix, :, :], s * s)
    for ix in range(max(1, nx - 1 - nx_sp), nx - 1):
        s = 1.0 - (nx - 2 - ix + 0.5) / float(nx_sp)
        bc[ix, :, :] = np.minimum(bc[ix, :, :], -(s * s))
    # Side-wall absorbing sponges (-bc) along y
    for iy in range(1, min(ny_sp + 1, ny - 1)):
        s = 1.0 - (iy - 0.5) / float(ny_sp)
        val = -(s * s)
        bc[:, iy, :] = np.where(bc[:, iy, :] <= 0.0, np.minimum(bc[:, iy, :], val), bc[:, iy, :])
    for iy in range(max(1, ny - 1 - ny_sp), ny - 1):
        s = 1.0 - (ny - 2 - iy + 0.5) / float(ny_sp)
        val = -(s * s)
        bc[:, iy, :] = np.where(bc[:, iy, :] <= 0.0, np.minimum(bc[:, iy, :], val), bc[:, iy, :])

    # Domain walls & top open atmosphere
    bc[0, :, :] = -1.25
    bc[-1, :, :] = -1.25
    bc[:, 0, :] = -1.25
    bc[:, -1, :] = -1.25
    bc[:, :, 0] = -1.25
    bc[:, :, -1] = -2.0

    return {
        "nx": nx, "ny": ny, "nz": nz,
        "cx": cx, "wx": wx, "fx": fx,
        "cy": cy, "wy": wy, "fy": fy,
        "cz": cz, "wz": wz, "fz": fz,
        "pos": pos, "dxyz": dxyz, "bc": bc,
        "water_depth": water_depth, "dx_ref": dx_ref,
    }


def write_stretched_vof_input_bin(
    path: str,
    tank: dict[str, Any],
    spec: HullCaseSpec,
    dt: float,
    u_inf: float,
    z_cg_init: float,
    alpha0: np.ndarray | None = None,
    vel0: np.ndarray | None = None,
    w_amp: float = 0.0,
    w_kx: float = 0.0,
    w_om0: float = 0.0,
    eps_sdf: float | None = None,
) -> None:
    """Serialize a stretched `SkSCell[N]` + tail input binary for `fsi_hybrid_metal`."""
    nx, ny, nz = tank["nx"], tank["ny"], tank["nz"]
    pos, dxyz, bc = tank["pos"], tank["dxyz"], tank["bc"]
    dx_ref = tank["dx_ref"]
    water_depth = tank["water_depth"]
    eps_val = float(eps_sdf if eps_sdf is not None else 0.85 * dx_ref)

    st = np.zeros((nx, ny, nz, SK_SCELL_FLOATS), dtype=np.float32)
    if alpha0 is None:
        a = np.clip(0.5 - pos[..., 2] / np.maximum(dxyz[..., 2], 1.0e-6), 0.0, 1.0)
        a[bc <= -1.125] = 0.0
        st[..., 0] = a.astype(np.float32)
    else:
        st[..., 0] = np.asarray(alpha0, dtype=np.float32)
    st[..., 2] = bc
    st[..., 3] = 10.0  # overwritten by sk0
    st[..., 5:8] = pos
    if vel0 is None:
        st[..., 8] = np.where((bc > -1.125) | (bc < -1.75), float(u_inf), 0.0)
    else:
        st[..., 8:11] = np.asarray(vel0, dtype=np.float32)
    st[..., 14:17] = 1.0
    st[..., 17:20] = dxyz

    cfg31 = np.array([
        dt, dx_ref, u_inf, 1.0, 0.78, 0.42,
        w_amp, w_kx, 0.0, w_om0, 0.0, water_depth,
        spec.L, spec.B, spec.T, spec.F, 0.0, eps_val,
        0.0, 0.0, z_cg_init,
        1.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ], dtype=np.float32)
    dims3 = np.array([float(nx), float(ny), float(nz)], dtype=np.float32)
    sea161 = np.zeros(1 + 32 * 5, dtype=np.float32)

    with open(path, "wb") as f:
        st.ravel().tofile(f)
        dims3.tofile(f)
        cfg31.tofile(f)
        sea161.tofile(f)


# ---------------------------------------------------------------------------
# Curved-Hull Case Builders & Multi-Fidelity Driver
# ---------------------------------------------------------------------------

def make_wigley4_spec(Fn: float = 0.20) -> HullCaseSpec:
    from validate_seakeeping_journee import (
        AWP_M4, B_M4, F_M4, I44_M4, I55_M4, L_M4, MASS_M4, T_M4, _IL_M4,
        bake_model4_two_level_brick,
    )
    U = Fn * math.sqrt(GRAV * L_M4)
    # Exact wetted surface area of Wigley Model IV (a2 = 0.2): ~1.390 m^2
    S_wet = 1.390
    return HullCaseSpec(
        name=f"wigley4_fn{Fn:.2f}",
        brick=bake_model4_two_level_brick(),
        L=L_M4, B=B_M4, T=T_M4, F=F_M4,
        mass=MASS_M4, I44=I44_M4, I55=I55_M4,
        A_wp=AWP_M4, I_L=_IL_M4, S_wet=S_wet,
        U=U, water_depth=1.80, z_cg0=0.0,
        brick_forward="-x",
        efd={"R_calm_N": 5.30},
    )


def make_npl4b_spec(Fn: float = 0.45) -> HullCaseSpec:
    """Southampton NPL 4b round-bilge transom hull from canonical `validation/bricks/npl4b`."""
    from validate_literature_viscous import _shift_brick_origin, load_lit

    npl = load_lit("southampton_npl_r71.json")
    m4b = npl["models"]["4b"]
    L = float(npl["L_m"])
    B = L / float(m4b["LB"])
    T = B / float(m4b["BT"])
    F = 0.12
    vol = (L / float(m4b["slenderness"])) ** 3
    mass = RHO_W * vol
    S_wet = float(m4b["area_m2"])
    A_wp = 0.72 * L * B
    I_L = 0.045 * (L ** 3) * B
    I44 = mass * (0.35 * B) ** 2
    I55 = mass * (0.25 * L) ** 2
    U = Fn * math.sqrt(GRAV * L)

    bdir = os.path.join(ROOT, "validation", "bricks")
    bk = read_two_level_brick_laminate(os.path.join(bdir, "npl4b"))
    x_mid = bk["fine_origin"][0] + 0.5 * (bk["fine_dims"][0] - 1) * bk["fine_spacing"][0]
    bk_c = _shift_brick_origin(bk, x_mid, 0.0) if abs(x_mid) > 0.15 * L else bk

    efd = {}
    for row in npl.get("records", []):
        if row.get("model") == "4b" and row.get("config") == "mono" and abs(float(row.get("Fn", -1.0)) - Fn) < 0.02:
            ct = float(row.get("CT_e3", 0.0)) * 1e-3
            if ct > 0.0:
                efd["R_calm_N"] = 0.5 * RHO_W * U * U * S_wet * ct
            efd["sinkage_mm"] = -0.01 * float(row.get("sinkage_pct_T", 0.0)) * T * 1e3
            efd["trim_deg"] = float(row.get("trim_deg", 0.0))
            break

    return HullCaseSpec(
        name=f"npl4b_fn{Fn:.2f}",
        brick=bk_c,
        L=L, B=B, T=T, F=F,
        mass=mass, I44=I44, I55=I55,
        A_wp=A_wp, I_L=I_L, S_wet=S_wet,
        U=U, water_depth=0.90, z_cg0=0.0,
        brick_forward="-x",
        efd=efd,
    )


def make_npl4b_catamaran_spec(s_over_L: float = 0.30, Fn: float = 0.45) -> HullCaseSpec:
    """Southampton NPL 4b symmetric catamaran (`s/L`, zero-bake `demihull_offset = s/2`)."""
    import bake_reference_bricks as brb
    from hull_sdf_baker import OffsetHull, bake_two_level_brick
    from validate_hullwave_surface import make_offset_hull_tris
    from validate_literature_viscous import load_lit

    mono = make_npl4b_spec(Fn=Fn)
    y_demi = 0.5 * float(s_over_L) * mono.L
    hull_ref, _ = brb.hull_npl4b()
    xs = np.asarray(hull_ref.xs, dtype=np.float64)
    zs_h = np.asarray(hull_ref.zs, dtype=np.float64)
    hb = np.asarray(hull_ref.hb, dtype=np.float64)
    x_mid = 0.5 * (xs[0] + xs[-1])
    xs_hw = (x_mid - xs)[::-1].copy()
    hb_hw = hb[::-1, :].copy()
    tris_demi = make_offset_hull_tris(xs_hw, zs_h, hb_hw, stride_x=2, stride_z=2)
    brick_hw = bake_two_level_brick(OffsetHull(xs_hw, zs_h, hb_hw), h=0.005, coarse_factor=2)

    npl = load_lit("southampton_npl_r71.json")
    S_cat = 2.0 * mono.S_wet
    mass_cat = 2.0 * mono.mass
    efd = {}
    for row in npl.get("records", []):
        if (
            row.get("model") == "4b"
            and row.get("config") == "cat"
            and abs(float(row.get("S_over_L", -1.0)) - s_over_L) < 0.02
            and abs(float(row.get("Fn", -1.0)) - Fn) < 0.02
        ):
            ct = float(row.get("CT_e3", 0.0)) * 1e-3
            if ct > 0.0:
                efd["R_calm_N"] = 0.5 * RHO_W * mono.U * mono.U * S_cat * ct
            efd["sinkage_mm"] = -0.01 * float(row.get("sinkage_pct_T", 0.0)) * mono.T * 1e3
            efd["trim_deg"] = float(row.get("trim_deg", 0.0))
            break

    return HullCaseSpec(
        name=f"npl4b_cat_s{int(round(s_over_L * 100)):02d}_fn{Fn:.2f}",
        brick=mono.brick,
        L=mono.L, B=mono.B, T=mono.T, F=mono.F,
        mass=mass_cat,
        I44=mass_cat * (1.10 * y_demi) ** 2,
        I55=mass_cat * (0.25 * mono.L) ** 2,
        A_wp=2.0 * mono.A_wp,
        I_L=2.0 * mono.I_L,
        S_wet=S_cat,
        U=mono.U, water_depth=0.90, z_cg0=0.0,
        brick_forward="-x",
        demihull_offset=y_demi,
        tris_demi=tris_demi,
        brick_hw=brick_hw,
        efd=efd,
    )


def run_hullwave_steady_fidelity(
    spec: HullCaseSpec,
    lam_bin: str,
    hw_build_dir: str,
    free_heave_pitch: bool = True,
) -> dict[str, Any]:
    """Run Fidelity 1 (`lam_hullwave` direct steady nonlinear Anderson on Metal GPU).

    For catamarans (`spec.demihull_offset > 0`), uses the zero-bake twin-hull tunnel solver
    (`build_catamaran_grid` + `make_catamaran_tris` + `MetalSurfaceSteadySolver` with exact
    6-DOF body-frame per-demihull WLS centerplane guard).
    """
    yaw180 = spec.brick_forward == "-x"
    if spec.demihull_offset > 1.0e-6:
        from validate_hullwave_surface import (
            MetalSurfaceSteadySolver,
            build_catamaran_grid,
            build_metal_surface_lib,
            ittc78_form_factor_1pk,
            make_catamaran_tris,
            solve_steady_active_set_anderson,
        )
        import ctypes

        lib = build_metal_surface_lib(lam_bin, hw_build_dir)
        L = spec.L
        fn = spec.U / math.sqrt(GRAV * L)
        xw, yw, sigw, h_hw_cat, nu = build_catamaran_grid(
            L, spec.demihull_offset, spec.B, delta_over_L=0.025, fn=fn,
        )
        # Match or cap against the VOF basin water depth so sigma-to-z projection never exceeds tank depth.
        h_hw = float(min(h_hw_cat, spec.water_depth)) if spec.water_depth > 0.0 else float(h_hw_cat)
        tris_cat = (
            make_catamaran_tris(spec.tris_demi, spec.demihull_offset)
            if spec.tris_demi is not None
            else np.zeros((0, 13), dtype=np.float32)
        )
        if spec.brick_hw is not None:
            bk_hw = spec.brick_hw
        elif yaw180:
            raise ValueError(
                f"Catamaran HullCaseSpec '{spec.name}' has brick_forward='-x' without a '+x'-forward `brick_hw` "
                "for MetalSurfaceSteadySolver."
            )
        else:
            bk_hw = spec.brick

        # Compute exact calm-water LCB (`xB_hw`) and displacement mass from clipped surface hydrostatics
        # so free 2-DOF trim starts at exact hydrostatic equilibrium (zero spurious calm pitch offset).
        xB_hw = 0.0
        mass_eff = spec.mass
        V_cat = spec.mass / RHO_W
        if len(tris_cat) > 0:
            xh_a = np.linspace(-1.2 * L, 1.2 * L, 41, dtype=np.float32)
            yh_a = np.linspace(-(spec.demihull_offset + 0.5 * L), spec.demihull_offset + 0.5 * L, 41, dtype=np.float32)
            eh_a = np.zeros((41, 41), dtype=np.float32)
            z3_a = np.zeros(3, dtype=np.float64)
            qid_a = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            hyd0 = np.zeros(11, dtype=np.float64)
            rc_h = lib.hw_surf_unit_clip_hyd(
                len(tris_cat), 41, 41,
                tris_cat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                eh_a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                xh_a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                yh_a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                z3_a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                z3_a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                qid_a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                RHO_W, GRAV, None, hyd0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
            if rc_h == 0 and hyd0[2] > 0.0:
                xB_hw = float(-hyd0[4] / hyd0[2])
                mass_eff = float(hyd0[2] / GRAV)
                V_cat = float(hyd0[6])

        t0 = time.perf_counter()
        solver = MetalSurfaceSteadySolver(
            lib, xw, yw, sigw, h_hw, nu, bk_hw, tris_cat, spec.U,
            xG0=(xB_hw, 0.0, spec.z_cg0), pivot=(xB_hw, 0.0, spec.z_cg0),
            upwind=1.0, rtol=1e-6, max_it=80, use_cross=0,
            use_surface_forces=(len(tris_cat) > 0), demihull_offset=spec.demihull_offset,
        )
        res = solve_steady_active_set_anderson(
            solver,
            free_heave_pitch=free_heave_pitch,
            mass=mass_eff,
            A_wp=spec.A_wp,
            I_L=spec.I_L,
            transom_mode="auto",
            max_outer=3,
            maxiter_inner=25,
            depth=8,
            mixing=0.75,
            tol=2e-5,
            rtol=3e-3,
            verbose=False,
        )
        eta_hw, phi_hw = solver.get_fields()
        wall_s = time.perf_counter() - t0
        solver.close()
        form_factor = ittc78_form_factor_1pk(
            spec.L, spec.B, spec.T, V_cat, n_hulls=2, s_over_L=(2.0 * spec.demihull_offset / spec.L),
        )
    else:
        from validate_hullwave_m1 import sigma_nodes_stretched, stretched_nodes
        from validate_hullwave_rk4 import relaxation_coeff
        from validate_hullwave_steady import MetalSteadySolver, build_metal_steady_lib, solve_steady_anderson

        lib = build_metal_steady_lib(lam_bin, hw_build_dir)
        L = spec.L
        delta = L / 50.0  # ~60 mm on Wigley IV, 32 mm on NPL 4b (~140k nodes, ~2s GPU!)
        xw = stretched_nodes(-2.2 * L, 1.5 * L, delta, core=(-0.65 * L, 0.65 * L), ratio=1.08)
        yw = stretched_nodes(-1.1 * L, 1.1 * L, delta, core=(-0.22 * L, 0.22 * L), ratio=1.08)
        Nz = 18
        h_hw = min(spec.water_depth, 0.85 * L)
        sigw = sigma_nodes_stretched(Nz, ratio=1.08)
        nu = relaxation_coeff(xw, yw, nu_max=8.0, xmin=0.55 * L, xmax=0.45 * L, ymin=0.35 * L, ymax=0.35 * L)

        t0 = time.perf_counter()
        solver = MetalSteadySolver(
            lib, xw, yw, sigw, h_hw, spec.brick, nu, spec.U,
            xG0=(0.0, 0.0, spec.z_cg0), pivot=(0.0, 0.0, spec.z_cg0),
            upwind=1.0, rtol=1e-6, max_it=40, use_cross=1, has_hull=True,
            yaw180=yaw180,
        )
        res = solve_steady_anderson(
            solver,
            free_heave_pitch=free_heave_pitch,
            mass=spec.mass,
            A_wp=spec.A_wp,
            I_L=spec.I_L,
            maxiter=28,
            depth=8,
            mixing=0.80,
            tol=2e-5,
            rtol=3e-3,
            verbose=False,
            tare_static=True,
        )
        eta_hw, phi_hw = solver.get_fields()
        wall_s = time.perf_counter() - t0
        solver.close()
        form_factor = 1.0
        xB_hw = 0.0

    Rw = float(res["R"])
    Rf_base, cf = ittc57_friction_drag(spec.U, spec.L, spec.S_wet)
    Rf = form_factor * Rf_base
    z_eq_hw = float(res["z"])
    theta_eq_hw = float(res["pitch"])
    # Translate heave from HullWave's LCB pivot (`xB_hw`) to amidships (`x = 0`) for the VOF runner:
    # under right-handed +y pitch `theta`, `z(0) = z(xB) - (0 - xB) * sin(theta) = z(xB) + xB * sin(theta)`.
    z_eq_hw_mid = z_eq_hw + xB_hw * math.sin(theta_eq_hw)
    z_eq_sk, pitch_eq_sk = hw_to_sk_pose(z_eq_hw_mid, theta_eq_hw, yaw180=yaw180)
    return {
        "xw": xw, "yw": yw, "sigw": sigw, "h_hw": h_hw,
        "eta_hw": eta_hw, "phi_hw": phi_hw,
        "Rw_N": Rw, "Rf_ITTC57_N": Rf, "R_tot_N": Rw + Rf, "CF": cf,
        "z_eq_hw_m": z_eq_hw_mid, "z_eq_hw_lcb_m": z_eq_hw, "theta_eq_hw_rad": theta_eq_hw,
        "z_eq_sk_m": z_eq_sk, "pitch_eq_sk_deg": math.degrees(pitch_eq_sk),
        "iters": int(res["iters"]), "converged": bool(res["converged"]),
        "wall_s": wall_s,
    }


def run_multifidelity_case(
    spec: HullCaseSpec,
    lam_bin: str,
    work_dir: str,
    vof_steps: int = 800,
) -> dict[str, Any]:
    """
    Execute the complete Phase 4 Multi-Fidelity workflow on a curved boat hull:
      1. Fidelity 1 (`lam_hullwave` steady nonlinear potential flow + ITTC-57)
      2. Fidelity 2a (`lam_seakeeping` Stage-2 Hybrid VOF, **Cold-Start**)
      3. Fidelity 2b (`lam_seakeeping` Stage-2 Hybrid VOF, **HullWave-Warm-Start**)
    """
    print("\n" + "=" * 84)
    print(f"PHASE 4 MULTI-FIDELITY CURVED HULL: {spec.name} (L={spec.L:.2f} m, U={spec.U:.3f} m/s)")
    print("=" * 84)

    # 1. Build stretched VOF basin first so HullWave and VOF share the EXACT same water depth h!
    L = spec.L
    is_cat = spec.demihull_offset > 1.0e-6
    nx, ny, nz = (128, 72 if is_cat else 64, 40)
    dx_c = L / 50.0
    dy_c = max(spec.B / 10.0, 0.55 * dx_c) if is_cat else max(spec.B / 10.0, 0.70 * dx_c)
    dz_c = max(spec.T / 5.0, 0.45 * dx_c)
    tank = build_stretched_vof_tank_grid(
        nx, ny, nz,
        fine_x_lo=-0.65 * L, fine_x_hi=0.95 * L, dx_core=dx_c,
        fine_y_half=(max(0.80 * spec.B, 0.08 * L) if is_cat else max(0.75 * spec.B, 0.20 * L)),
        dy_core=dy_c,
        fine_z_lo=-1.6 * spec.T, fine_z_hi=max(0.8 * spec.F, 0.06 * L), dz_core=dz_c,
        nx_sp=12, ny_sp=8,
        demihull_offset=spec.demihull_offset,
    )
    spec_matched = dataclasses.replace(spec, water_depth=tank["water_depth"])

    hw_dir = os.path.join(work_dir, "hw_surface_lib" if is_cat else "hw_steady_lib")
    hw = run_hullwave_steady_fidelity(spec_matched, lam_bin, hw_dir, free_heave_pitch=True)
    print(
        f"  [Fidelity 1: lam_hullwave] converged={hw['converged']} ({hw['iters']} iters, {hw['wall_s']:.2f}s) | "
        f"Rw={hw['Rw_N']:.3f} N + Rf(ITTC57)={hw['Rf_ITTC57_N']:.3f} N = R_tot={hw['R_tot_N']:.3f} N | "
        f"heave={hw['z_eq_sk_m']*1e3:+.2f} mm, trim={hw['pitch_eq_sk_deg']:+.3f} deg"
    )

    dt = min(0.22 * min(dx_c, dz_c) / max(spec.U, 0.5), 0.005)
    cdir = os.path.join(work_dir, f"vof_{spec.name}_{nx}x{ny}x{nz}")
    os.makedirs(cdir, exist_ok=True)
    brick_bin = os.path.join(cdir, "hull_brick.bin")
    write_hull_brick_bin(brick_bin, spec.brick, spec.demihull_offset)
    hbin = compile_stretched_hybrid_2dof_runner(lam_bin, nx, ny, nz, os.path.join(work_dir, f"runner_{nx}x{ny}x{nz}"), use_hybrid=True)

    # Calm hydrostatic tare (U = 0, upright)
    cal_in = os.path.join(cdir, "cal.bin")
    cal_csv = os.path.join(cdir, "cal.csv")
    write_stretched_vof_input_bin(cal_in, tank, spec, dt, 0.0, spec.z_cg0)
    subprocess.run(
        [hbin, cal_in, brick_bin, "2", "0", str(spec.mass), str(spec.I44), str(spec.I55),
         "0", "0", "0", str(spec.z_cg0), "0", "1.0", "0", "0", cal_csv],
        check=True, capture_output=True, text=True,
    )
    with open(cal_csv) as f:
        cal_r = list(csv.DictReader(f))[-1]
    fz0, my0 = float(cal_r["fz_N"]), float(cal_r["my_Nm"])

    # Project HullWave steady fields onto VOF grid
    t_p0 = time.perf_counter()
    warm = project_hullwave_to_vof_ic(
        hw["xw"], hw["yw"], hw["sigw"], hw["h_hw"], hw["eta_hw"], hw["phi_hw"],
        spec.U, tank["pos"], tank["dxyz"], tank["bc"],
        z_eq_hw=hw["z_eq_hw_m"], theta_eq_hw=hw["theta_eq_hw_rad"],
        yaw180=(spec.brick_forward == "-x"),
    )
    proj_ms = (time.perf_counter() - t_p0) * 1e3
    print(
        f"  [Projection HW -> VOF] {proj_ms:.1f} ms | eta=[{warm['stats']['eta_min_mm']:+.1f}, {warm['stats']['eta_max_mm']:+.1f}] mm | "
        f"max|u_pert|={warm['stats']['u_pert_max_m_s']:.3f} m/s | init pose=(z={warm['z_0_sk']*1e3:+.2f} mm, th={math.degrees(warm['pitch_0_sk']):+.3f} deg)"
    )

    vof_res = {}
    for mode in ("cold_start", "hw_warm_start"):
        in_p = os.path.join(cdir, f"{mode}_in.bin")
        tr_p = os.path.join(cdir, f"{mode}_trace.csv")
        if mode == "cold_start":
            write_stretched_vof_input_bin(in_p, tank, spec, dt, spec.U, spec.z_cg0)
            init_pitch = 0.0
            ramp = 25
        else:
            write_stretched_vof_input_bin(
                in_p, tank, spec, dt, spec.U, spec.z_cg0 + warm["z_0_sk"],
                alpha0=warm["alpha0"], vel0=warm["vel0"],
            )
            init_pitch = warm["pitch_0_sk"]
            ramp = 10

        t_v0 = time.perf_counter()
        rs = subprocess.run(
            [hbin, in_p, brick_bin, str(vof_steps), "20", str(spec.mass), str(spec.I44), str(spec.I55),
             "0", str(fz0), str(my0), str(spec.z_cg0), str(init_pitch), "0.35", str(ramp), "1", tr_p],
            check=True, capture_output=True, text=True,
        )
        wall_s = time.perf_counter() - t_v0
        with open(tr_p) as f:
            tr = list(csv.DictReader(f))
        fxs = np.array([float(r["fx_N"]) for r in tr])
        hs = np.array([float(r["heave_m"]) for r in tr])
        ths = np.array([float(r["pitch_deg"]) for r in tr])
        vols = np.array([float(r["water_vol"]) for r in tr])

        tail = max(50, len(tr) // 4)
        fx_mean = float(np.mean(fxs[-tail:]))
        h_mean_mm = float(np.mean(hs[-tail:])) * 1e3
        th_mean_deg = float(np.mean(ths[-tail:]))
        dvol_pct = 100.0 * (vols[-1] - vols[0]) / max(vols[0], 1.0e-9)
        fx_settle = measure_settling_step(fxs, rel_tol=0.05, tail_frac=0.25, window=30)
        h_peak_mm = float(np.max(np.abs(hs[: max(100, len(tr) // 3)] - np.mean(hs[-tail:])))) * 1e3
        fx_early_rms = float(np.sqrt(np.mean((fxs[20 : max(120, len(tr) // 3)] - fx_mean) ** 2)))

        vof_res[mode] = {
            "R_tot_N": fx_mean,
            "heave_mm": h_mean_mm,
            "trim_deg": th_mean_deg,
            "dVol_pct": dvol_pct,
            "fx_settle_step": fx_settle,
            "early_heave_overshoot_mm": h_peak_mm,
            "early_fx_rms_N": fx_early_rms,
            "wall_s": wall_s,
            "stdout": rs.stdout.strip(),
        }
        print(
            f"  [Fidelity 2: VOF {mode:13s}] R_tot={fx_mean:.3f} N | heave={h_mean_mm:+.2f} mm | "
            f"trim={th_mean_deg:+.3f} deg | settle={fx_settle:3d}/{vof_steps} steps | "
            f"early_fx_rms={fx_early_rms:.3f} N | early_heave_ov={h_peak_mm:.2f} mm | dVol={dvol_pct:+.3f}% | {wall_s:.2f}s"
        )

    cold = vof_res["cold_start"]
    warm_r = vof_res["hw_warm_start"]
    speedup = cold["fx_settle_step"] / max(warm_r["fx_settle_step"], 1)
    print(
        f"  [Cross-Fidelity Summary] HW R_tot={hw['R_tot_N']:.2f} N ({hw['wall_s']:.2f}s) vs "
        f"VOF(warm)={warm_r['R_tot_N']:.2f} N ({warm_r['wall_s']:.2f}s, {warm_r['wall_s']/max(hw['wall_s'],1e-3):.1f}x slower) | "
        f"Warm-start settle={warm_r['fx_settle_step']} vs cold={cold['fx_settle_step']} ({speedup:.2f}x), "
        f"early_fx_rms {cold['early_fx_rms_N']:.2f} -> {warm_r['early_fx_rms_N']:.2f} N, "
        f"early_heave_overshoot {cold['early_heave_overshoot_mm']:.2f} -> {warm_r['early_heave_overshoot_mm']:.2f} mm"
    )
    return {
        "case": spec.name,
        "efd": spec.efd,
        "hullwave": {k: v for k, v in hw.items() if k not in ("xw", "yw", "sigw", "eta_hw", "phi_hw")},
        "projection_ms": proj_ms,
        "projection_stats": warm["stats"],
        "vof_cold": cold,
        "vof_warm": warm_r,
        "settle_speedup": speedup,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 4 Multi-Fidelity HullWave -> Stage-2 Hybrid VOF workflow")
    ap.add_argument("--cases", default="wigley4,npl4b", help="Comma-separated cases: wigley4, npl4b, npl4b_cat")
    ap.add_argument("--vof-steps", type=int, default=800, help="Number of VOF timesteps per mode")
    ap.add_argument("--json-out", default="", help="Optional path to write JSON results")
    args = ap.parse_args()

    lam_bin = find_lam_bin(ROOT)
    work_dir = user_work_dir("phase4_multifidelity")
    os.makedirs(work_dir, exist_ok=True)

    builders = {
        "wigley4": lambda: make_wigley4_spec(Fn=0.20),
        "npl4b": lambda: make_npl4b_spec(Fn=0.45),
        "npl4b_cat": lambda: make_npl4b_catamaran_spec(s_over_L=0.30, Fn=0.45),
    }
    results = []
    for cname in [c.strip() for c in args.cases.split(",") if c.strip()]:
        if cname not in builders:
            raise ValueError(f"Unknown case '{cname}'; choose from {sorted(builders)}")
        results.append(run_multifidelity_case(builders[cname](), lam_bin, work_dir, vof_steps=args.vof_steps))

    out_path = args.json_out or os.path.join(work_dir, "multifidelity_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
