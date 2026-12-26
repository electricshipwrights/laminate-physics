#!/usr/bin/env python3
"""
End-to-End Differentiable Variational B-Spline Hull CAD -> 2-DOF + VLM Foiling Co-Design -> AP214 STEP
======================================================================================================

Chains Laminate's pure-`.lay` variational bicubic B-spline CAD engine (`lam_hydro/hull_cad.lay`),
direct 2x2 safeguarded Newton B-spline two-level `SDFBrick` baking & Envelope-Theorem pullback,
differentiable 3D nonlinear free-surface + 2-DOF free sinkage/trim + two-way potential-split VLM
hydrofoil steady equilibrium (`lam_hullwave/hullwave_grad_foiling.lay`), and zero-dependency
multi-solid ISO 10303-21 AP214 NURBS B-Rep STEP & watertight binary STL export.

9 Joint Co-Design Parameters (at conserved variational B-spline displacement M = 19.989 kg, Fn = 0.32):
  - Variational B-Spline Hull CAD Curve-Network Parameters (`lam_hydro/hull_cad.lay`):
      1. `cad_prism_m`    [m]   : prismatic shoulder vs midship beam redistribution (zero-volume mode)
      2. `cad_lcb_m`      [m]   : fore-aft LCB fullness shift (odd zero-volume mode)
      3. `cad_rocker_m`   [m]   : aft buttock rocker / forefoot draft distribution (odd zero-volume mode)
  - Stern Hull-Vane / Hydrofoil Parameters (`lam_hullwave/hullwave_grad_foiling.lay`):
      4. `foil_x_m`       [m]   : longitudinal stern-wave station (relative to midship, `-X` = stern)
      5. `foil_z_m`       [m]   : submergence depth (`< 0` below calm waterline)
      6. `foil_alpha_rad` [rad] : root angle of attack
      7. `foil_twist_rad` [rad] : spanwise tip washout twist
      8. `foil_chord_m`   [m]   : root chord (`chord_tip = 0.80 * chord_root`)
      9. `foil_tc`        [-]   : NACA 4-digit section thickness ratio (`>= 0.085` structural minimum)

Verification Gates:
  - Gate 1 (Cross-Package 4-Kernel `@grad` + Envelope VJP vs Full-Rebake Central FD):
      Checks `dJ/d(theta)` assembled across `hw_grad_steady_2dof_foiling_drag_f64.vjp` ->
      two-level brick padding transpose -> `hull_vbs_sdf_pullback_f64` -> `hull_vbs_solve_f64.vjp` ->
      `dT/d(theta_hull)` against central finite differences (re-solving CAD B-spline + Newton SDF
      rebake + 2-DOF VLM CFD at every `+/- eps` probe) across all 9 parameters (`max_rel < 1e-3`).
  - Gate 2 (Constant-Displacement Joint L-BFGS Hull-CAD + Stern-Foil Co-Optimization):
      Minimizes total craft resistance `R_total = R_w,hull + D_i,foil + D_0,foil` (`>= 18%` reduction)
      while preserving submerged hull displacement volume within `< 0.5%`.
  - Gate 3 (4-Solid ISO 10303-21 AP214 NURBS STEP & Watertight Binary STL Audit):
      Exports Baseline and `@grad`-Optimized physically connected 4-solid assemblies (`hull_vbs`
      exact zero-refit bicubic NURBS `MANIFOLD_SOLID_BREP` + `stern_hydrofoil` + canted V-struts
      `strut_port` + `strut_starboard` seated inside both `hull_vbs` and `stern_hydrofoil`) and
      passes `audit_step_file` (`0` dangling refs, exact `.T./.F.` edge pairing, `chi = 2` on all
      4 solids, `< 1e-10 mm` B-spline seam deviation), watertight STL topology checks (`0` open /
      non-manifold edges), and SDF/section root-and-tip physical connectivity audits.
  - Gate 4 (Independent High-Resolution Forward Apple Silicon Metal GPU M6 + M7 Cross-Check):
      Cross-checks Baseline vs `@grad`-Optimized variational B-spline hulls (`hull_vbs_watertight_tris_f32`
      + fine direct Newton two-level `SDFBrick`) + 3D tapered/twisted stern hydrofoil in unmodified
      forward M6 `MetalSurfaceSteadySolver` (3-pt Gauss harmonic WLS) + M7 `VlmKernelLib`.

Usage:
  python3 scripts/demo_cad_foiling_codesign_step.py
  python3 scripts/demo_cad_foiling_codesign_step.py --no-metal-check
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import struct
import sys
import tempfile
import time
from collections import defaultdict
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from export_hydrofoil_cad_and_verify import naca4_half_thickness
from export_propeller_cad_and_verify import (
    StepAP214Writer,
    audit_step_file,
    eval_bspline_surface,
    write_binary_stl_and_audit,
)
from gen_lam_hullwave_grad import (
    build_kelvin_for_shift3d,
    pack_hwg_fs_cells,
    pack_hwg_grid_cells,
)
from gen_lam_hullwave_grad_foiling import build_foil_ref_lattice
from lam_cache import user_work_dir
from lam_cli import find_lam_bin
from optimize_foiling_craft_ad import lbfgs_box_minimize
from sdf_brick_py import pad_3d_quadratic_linear
from validate_hull_cad import (
    HullTriF32C,
    VbsAssembleParamsC,
    VbsQuadMetricC,
    VbsSdfBakeParamsC,
    VbsSdfHitC,
    Vec3F64,
    compile_c_so,
    non_empty_spans,
)
from validate_hullwave_grad import _make_face_aligned_wigley_grid
from validate_hullwave_m1 import KernelRunner, pack_brick_meta
from validate_hullwave_rk4 import GRAV, RHO, relaxation_coeff


# ============================================================================
# 1. Sparse Linear Two-Level `SDFBrick` Padding Operator & Exact Transpose
# ============================================================================

def _pad_1d_weights(n: int, p_idx: int, even_low: bool) -> list[tuple[int, float]]:
    """Exact linear combination of interior nodes `[0, n)` producing padded index `p_idx in [0, n+1]`
    in `sdf_brick_py._pad_linear_1d`."""
    if n == 1:
        return [(0, 1.0)]
    if 1 <= p_idx <= n:
        return [(p_idx - 1, 1.0)]
    if p_idx == 0:
        if even_low:
            return [(1, 1.0)]
        return [(0, 2.0), (1, -1.0)]
    if p_idx == n + 1:
        return [(n - 1, 2.0), (n - 2, -1.0)]
    raise ValueError(f"Invalid padded index {p_idx} for n={n}")


def pad_3d_quadratic_linear_vjp(d_padded: np.ndarray, dims: tuple[int, int, int], sym_axis: int = 1) -> np.ndarray:
    """Exact transpose (VJP) of `pad_3d_quadratic_linear(values, sym_axis)`."""
    nx, ny, nz = dims
    px, py, pz = nx + 2, ny + 2, nz + 2
    g = d_padded.reshape((px, py, pz)).copy()

    # Reverse x-pad
    g_yz = np.zeros((nx, py, pz), dtype=np.float64)
    if nx == 1:
        g_yz[0] = np.sum(g, axis=0)
    else:
        g_yz += g[1 : nx + 1]
        if sym_axis == 0:
            g_yz[1] += g[0]
        else:
            g_yz[0] += 2.0 * g[0]
            g_yz[1] -= g[0]
        g_yz[nx - 1] += 2.0 * g[nx + 1]
        g_yz[nx - 2] -= g[nx + 1]

    # Reverse y-pad
    g_z = np.zeros((nx, ny, pz), dtype=np.float64)
    if ny == 1:
        g_z[:, 0, :] = np.sum(g_yz, axis=1)
    else:
        g_z += g_yz[:, 1 : ny + 1, :]
        if sym_axis == 1:
            g_z[:, 1, :] += g_yz[:, 0, :]
        else:
            g_z[:, 0, :] += 2.0 * g_yz[:, 0, :]
            g_z[:, 1, :] -= g_yz[:, 0, :]
        g_z[:, ny - 1, :] += 2.0 * g_yz[:, ny + 1, :]
        g_z[:, ny - 2, :] -= g_yz[:, ny + 1, :]

    # Reverse z-pad
    g_in = np.zeros((nx, ny, nz), dtype=np.float64)
    if nz == 1:
        g_in[:, :, 0] = np.sum(g_z, axis=2)
    else:
        g_in += g_z[:, :, 1 : nz + 1]
        if sym_axis == 2:
            g_in[:, :, 1] += g_z[:, :, 0]
        else:
            g_in[:, :, 0] += 2.0 * g_z[:, :, 0]
            g_in[:, :, 1] -= g_z[:, :, 0]
        g_in[:, :, nz - 1] += 2.0 * g_z[:, :, nz + 1]
        g_in[:, :, nz - 2] -= g_z[:, :, nz + 1]

    return g_in.reshape(-1)


class DirectVbsTwoLevelBrickBaker:
    """
    Bakes format-v2 two-level `SDFBrick` (`pool_f64`, `slots`, `coarse_f64`) directly from a
    variational B-spline hull control net via compiled C99 `hull_vbs_sdf_bake_f64` (zero mesh
    facetization!) and pulls `dJ/dPool, dJ/dCoarse` back to `dJ/dControls` via `hull_vbs_sdf_pullback_f64`.

    The sparse active-block table `slots` is constructed once on the baseline hull with a generous
    band (`band = 0.08 m`) so `+-25 mm` hull deformations stay strictly inside the fine-block band
    and the sparse block topology remains smooth and invariant across L-BFGS and central-FD steps.
    """

    def __init__(
        self,
        cad_engine: "VariationalHullCadEngine",
        ctrl_base_buf,
        L: float = 2.0,
        B: float = 0.20,
        T: float = 0.125,
        F: float = 0.10,
        fine_spacing: float = 0.015,
        band: float = 0.080,
        block_size: int = 8,
    ):
        self.cad = cad_engine
        pad = 0.11
        x0, x1 = -0.5 * L - pad, 0.5 * L + pad
        y0, y1 = 0.0, 0.5 * B + pad
        z0, z1 = -T - pad, F + pad
        nx = int(math.ceil((x1 - x0) / fine_spacing)) + 1
        ny = int(math.ceil((y1 - y0) / fine_spacing)) + 1
        nz = int(math.ceil((z1 - z0) / fine_spacing)) + 1
        ch = fine_spacing * 4.0
        cnx = int(math.ceil((x1 - x0) / ch)) + 1
        cny = int(math.ceil((y1 - y0) / ch)) + 1
        cnz = int(math.ceil((z1 - z0) / ch)) + 1

        self.fine_dims = (nx, ny, nz)
        self.fine_origin = (x0, y0, z0)
        self.fine_spacing = (fine_spacing, fine_spacing, fine_spacing)
        self.coarse_dims = (cnx, cny, cnz)
        self.coarse_origin = (x0, y0, z0)
        self.coarse_spacing = (ch, ch, ch)
        self.block_size = int(block_size)
        self.sym_axis = 1
        self.sym_value = 0.0
        self.band = float(band)

        bs = self.block_size
        bdx = (nx + bs - 1) // bs
        bdy = (ny + bs - 1) // bs
        bdz = (nz + bs - 1) // bs
        self.block_dims = (bdx, bdy, bdz)

        # 1. Coarse interior query points (cnx * cny * cnz)
        cx = x0 + np.arange(cnx, dtype=np.float64) * ch
        cy = y0 + np.arange(cny, dtype=np.float64) * ch
        cz = z0 + np.arange(cnz, dtype=np.float64) * ch
        CX, CY, CZ = np.meshgrid(cx, cy, cz, indexing="ij")
        self.pts_coarse = np.column_stack([CX.ravel(), CY.ravel(), CZ.ravel()]).astype(np.float64)
        self.np_coarse = len(self.pts_coarse)
        self.pts_coarse_c = (Vec3F64 * self.np_coarse)(*[Vec3F64(*p) for p in self.pts_coarse])

        # 2. Determine active fine blocks by evaluating exact B-spline SDF at block centers
        blk_centers = []
        blk_radii = []
        blk_coords = []
        for bx in range(bdx):
            for by in range(bdy):
                for bz in range(bdz):
                    cnt = (min(bs, nx - bx * bs), min(bs, ny - by * bs), min(bs, nz - bz * bs))
                    px_c = x0 + (bx * bs + 0.5 * (cnt[0] - 1)) * fine_spacing
                    py_c = y0 + (by * bs + 0.5 * (cnt[1] - 1)) * fine_spacing
                    pz_c = z0 + (bz * bs + 0.5 * (cnt[2] - 1)) * fine_spacing
                    rad = 0.5 * fine_spacing * math.sqrt(
                        (cnt[0] - 1) ** 2 + (cnt[1] - 1) ** 2 + (cnt[2] - 1) ** 2
                    )
                    blk_centers.append((px_c, py_c, pz_c))
                    blk_radii.append(rad)
                    blk_coords.append((bx, by, bz))

        pts_blk_c = (Vec3F64 * len(blk_centers))(*[Vec3F64(*p) for p in blk_centers])
        phi_blk, _ = self.cad.bake_sdf_points(ctrl_base_buf, pts_blk_c, len(blk_centers))
        reach = self.band + fine_spacing
        self.slots = np.full(bdx * bdy * bdz, -1, dtype=np.int32)
        self.active_blocks: list[tuple[int, int, int]] = []
        for idx_b, (bx, by, bz) in enumerate(blk_coords):
            if abs(float(phi_blk[idx_b])) - blk_radii[idx_b] < reach:
                self.slots[(bx * bdy + by) * bdz + bz] = len(self.active_blocks)
                self.active_blocks.append((bx, by, bz))

        # 3. Build exact sparse linear operator M_pool: `pool_f64[p_out] = sum_k w_k * phi_fine_unique[u_k]`
        eb = bs + 2
        self.pool_len = len(self.active_blocks) * (eb ** 3)
        wx_tbl = [_pad_1d_weights(nx, px, even_low=(self.sym_axis == 0)) for px in range(nx + 2)]
        wy_tbl = [_pad_1d_weights(ny, py, even_low=(self.sym_axis == 1)) for py in range(ny + 2)]
        wz_tbl = [_pad_1d_weights(nz, pz, even_low=(self.sym_axis == 2)) for pz in range(nz + 2)]

        needed_flat: set[int] = set()
        raw_triplets: list[tuple[int, int, float]] = []
        for s, (bx, by, bz) in enumerate(self.active_blocks):
            s_base = s * (eb ** 3)
            for lx in range(eb):
                px = bx * bs + lx
                if px > nx + 1:
                    continue
                wxs = wx_tbl[px]
                for ly in range(eb):
                    py = by * bs + ly
                    if py > ny + 1:
                        continue
                    wys = wy_tbl[py]
                    for lz in range(eb):
                        pz = bz * bs + lz
                        if pz > nz + 1:
                            continue
                        p_out = s_base + (lx * eb + ly) * eb + lz
                        for ix, wx in wxs:
                            for iy, wy in wys:
                                for iz, wz in wz_tbl[pz]:
                                    f_idx = (ix * ny + iy) * nz + iz
                                    needed_flat.add(f_idx)
                                    raw_triplets.append((p_out, f_idx, wx * wy * wz))

        sorted_flat = np.array(sorted(needed_flat), dtype=np.int64)
        flat_to_u = {int(f_idx): u_i for u_i, f_idx in enumerate(sorted_flat)}
        ix_u = sorted_flat // (ny * nz)
        rem_u = sorted_flat - ix_u * (ny * nz)
        iy_u = rem_u // nz
        iz_u = rem_u - iy_u * nz
        self.pts_fine_u = np.column_stack([
            x0 + ix_u * fine_spacing,
            y0 + iy_u * fine_spacing,
            z0 + iz_u * fine_spacing,
        ]).astype(np.float64)
        self.np_fine_u = len(self.pts_fine_u)
        self.pts_fine_u_c = (Vec3F64 * self.np_fine_u)(*[Vec3F64(*p) for p in self.pts_fine_u])

        self.map_p_out = np.array([t[0] for t in raw_triplets], dtype=np.int64)
        self.map_u_idx = np.array([flat_to_u[t[1]] for t in raw_triplets], dtype=np.int64)
        self.map_weight = np.array([t[2] for t in raw_triplets], dtype=np.float64)

    def bake_brick(self, ctrl_buf) -> tuple[dict, object, object]:
        """Bake format-v2 two-level `SDFBrick` directly from `ctrl_buf` + return `(hits_fine, hits_coarse)`."""
        phi_f, hits_f = self.cad.bake_sdf_points(ctrl_buf, self.pts_fine_u_c, self.np_fine_u)
        phi_c, hits_c = self.cad.bake_sdf_points(ctrl_buf, self.pts_coarse_c, self.np_coarse)

        pool_f64 = np.zeros(self.pool_len, dtype=np.float64)
        np.add.at(pool_f64, self.map_p_out, self.map_weight * phi_f[self.map_u_idx])
        coarse_f64 = pad_3d_quadratic_linear(phi_c.reshape(self.coarse_dims), sym_axis=self.sym_axis).reshape(-1)

        brick = {
            "fine_dims": self.fine_dims,
            "fine_origin": self.fine_origin,
            "fine_spacing": self.fine_spacing,
            "block_size": self.block_size,
            "block_dims": self.block_dims,
            "coarse_dims": self.coarse_dims,
            "coarse_origin": self.coarse_origin,
            "coarse_spacing": self.coarse_spacing,
            "sym_axis": self.sym_axis,
            "sym_value": self.sym_value,
            "band": self.band,
            "slots": self.slots,
            "pool_f64": pool_f64,
            "pool_f32": pool_f64.astype(np.float32),
            "coarse_f64": coarse_f64,
            "coarse_f32": coarse_f64.astype(np.float32),
        }
        return brick, hits_f, hits_c

    def pullback_to_controls(self, d_pool: np.ndarray, d_coarse: np.ndarray, hits_f, hits_c) -> np.ndarray:
        """Exact reverse-mode pullback `(d_pool, d_coarse) -> d_controls (N, 3)` via `hull_vbs_sdf_pullback_f64`."""
        d_phi_f = np.zeros(self.np_fine_u, dtype=np.float64)
        np.add.at(d_phi_f, self.map_u_idx, self.map_weight * d_pool[self.map_p_out])
        d_phi_c = pad_3d_quadratic_linear_vjp(d_coarse, self.coarse_dims, sym_axis=self.sym_axis)

        d_ctrl_f = self.cad.pullback_sdf_hits(hits_f, d_phi_f, self.np_fine_u)
        d_ctrl_c = self.cad.pullback_sdf_hits(hits_c, d_phi_c, self.np_coarse)
        return d_ctrl_f + d_ctrl_c


# ============================================================================
# 2. Parametric Variational B-Spline Hull CAD Engine (`lam_hydro/hull_cad.lay`)
# ============================================================================

# 16-point Gauss-Legendre nodes/weights on [-1, 1] for exact displacement-volume normalization
_GL16_X, _GL16_W = np.polynomial.legendre.leggauss(16)


def _hull_target_volume_and_grad(theta_hull: np.ndarray, L: float, B0: float, T0: float) -> tuple[float, np.ndarray]:
    """
    Exact submerged displacement volume `V_raw(theta_hull)` below `z = 0` and its analytic gradient
    for the parametric cruiser curve network:
      `T(xi)    = T0 - th_rocker * xi * (1 - xi^2)`
      `y_wl(xi) = 0.5*B0*(1 - xi^2) + th_prism*(1 - xi^2)^2*(xi^2 - 1/7) + th_lcb*xi*(1 - xi^2)^2`
      `V_raw    = 2 * (L / 2) * int_{-1}^1 (2 / 3) * T(xi) * y_wl(xi) dxi`
    """
    th_p, th_l, th_r = float(theta_hull[0]), float(theta_hull[1]), float(theta_hull[2])
    xi = _GL16_X
    omx2 = 1.0 - xi * xi
    phi_p = (omx2 ** 2) * (xi * xi - 1.0 / 7.0)
    phi_l = xi * (omx2 ** 2)
    phi_r = -xi * omx2

    T_xi = T0 + th_r * phi_r
    y_wl = 0.5 * B0 * omx2 + th_p * phi_p + th_l * phi_l
    scale = (2.0 / 3.0) * L  # 2 (both sides) * (L/2) (dx/dxi) * (2/3) (parabolic draft integral)

    vol = scale * float(np.sum(_GL16_W * T_xi * y_wl))
    dv_dp = scale * float(np.sum(_GL16_W * T_xi * phi_p))
    dv_dl = scale * float(np.sum(_GL16_W * T_xi * phi_l))
    dv_dr = scale * float(np.sum(_GL16_W * phi_r * y_wl))
    return vol, np.array([dv_dp, dv_dl, dv_dr], dtype=np.float64)


class VariationalHullCadEngine:
    """
    Compiled C99 driver for `lam_hydro/hull_cad.lay` providing:
      - Constant-displacement parametric cruiser curve network `targets(theta_hull)` + analytic `dT/dTheta`
      - Frozen physical arc-length metric thin-plate SPD fairing system `(sysX, sysY, sysZ, cProjW)`
      - `@grad hull_vbs_solve_f64` & `.vjp`
      - `hull_vbs_watertight_tris_f32` (for topological SDF sign + STL audit + forward Metal M6 mesh)
      - `hull_vbs_sdf_bake_f64` & `hull_vbs_sdf_pullback_f64`
    """

    def __init__(
        self,
        lam_bin: str,
        work_dir: str,
        L: float = 2.0,
        B0: float = 0.20,
        T0: float = 0.125,
        F0: float = 0.10,
        nu: int = 9,
        nv: int = 6,
    ):
        self.L = float(L)
        self.B0 = float(B0)
        self.T0 = float(T0)
        self.F0 = float(F0)
        self.V0 = (4.0 / 9.0) * self.L * self.B0 * self.T0
        self.nu = int(nu)
        self.nv = int(nv)
        self.N = self.nu * self.nv

        # Clamped uniform cubic B-spline knot vectors on [0, 1]^2
        self.uK = np.concatenate([
            np.zeros(3),
            np.linspace(0.0, 1.0, self.nu - 2),
            np.ones(3),
        ]).astype(np.float64)
        self.vK = np.concatenate([
            np.zeros(3),
            np.linspace(0.0, 1.0, self.nv - 2),
            np.ones(3),
        ]).astype(np.float64)
        self.uS = non_empty_spans(self.uK)
        self.vS = non_empty_spans(self.vK)
        self.NUS, self.NVS = len(self.uS), len(self.vS)
        self.NQ = self.NUS * 4 * self.NVS * 4
        self.dofIdx = np.arange(self.N, dtype=np.int32)
        self.qIdx = np.arange(self.NQ, dtype=np.int32)

        # Build structured curve-network sample coordinates (15 longitudinal stations x 9 girth samples)
        n_st, n_gv = 15, 9
        u_samples = np.linspace(0.0, 1.0, n_st)
        v_samples = np.linspace(0.0, 1.0, n_gv)
        cu_l, cv_l, cw_l = [], [], []
        for iu, uv in enumerate(u_samples):
            is_end = (iu == 0) or (iu == n_st - 1)
            for iv, vv in enumerate(v_samples):
                is_edge = (iv == 0) or (iv == n_gv - 1)
                w = 400.0 if (is_end or is_edge) else 80.0
                cu_l.append(float(uv))
                cv_l.append(float(vv))
                cw_l.append(float(w))
        self.cU = np.array(cu_l, dtype=np.float64)
        self.cV = np.array(cv_l, dtype=np.float64)
        self.cW = np.array(cw_l, dtype=np.float64)
        self.cSide = np.ones(len(self.cU), dtype=np.int32)
        self.NC = len(self.cU)

        # Compile all needed C99 shared libraries from `lam_hydro/hull_cad.lay`
        corpus = os.path.join(ROOT, "lam_hydro", "hull_cad.lay")
        c_dp = ctypes.POINTER(ctypes.c_double)
        c_i32p = ctypes.POINTER(ctypes.c_int32)
        c_u32p = ctypes.POINTER(ctypes.c_uint32)
        self._c_dp, self._c_i32p, self._c_u32p = c_dp, c_i32p, c_u32p

        cad_dir = os.path.join(work_dir, "hull_cad_c")
        os.makedirs(cad_dir, exist_ok=True)
        self.libs = {}
        l_metric = compile_c_so(lam_bin, corpus, "hull_vbs_metric_f64", cad_dir)
        self.libs["metric"] = l_metric.lam_hydro__hull_cad__hull_vbs_metric_f64
        self.libs["metric"].argtypes = [ctypes.c_int32] * 6 + [ctypes.POINTER(Vec3F64), c_dp, c_dp, c_i32p, c_i32p, c_i32p, ctypes.c_int32, ctypes.POINTER(VbsQuadMetricC), c_u32p]

        l_fair = compile_c_so(lam_bin, corpus, "hull_vbs_fairing_mat_f64", cad_dir)
        self.libs["fair"] = l_fair.lam_hydro__hull_cad__hull_vbs_fairing_mat_f64
        self.libs["fair"].argtypes = [ctypes.c_int32] * 6 + [c_i32p, c_dp, c_dp, c_i32p, c_i32p, ctypes.POINTER(VbsQuadMetricC), ctypes.c_int32, ctypes.c_int32, c_dp, c_u32p]

        l_cproj = compile_c_so(lam_bin, corpus, "hull_vbs_constraint_proj_f64", cad_dir)
        self.libs["cproj"] = l_cproj.lam_hydro__hull_cad__hull_vbs_constraint_proj_f64
        self.libs["cproj"].argtypes = [ctypes.c_int32] * 4 + [c_i32p, c_dp, c_dp, c_dp, c_dp, c_dp, c_i32p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, c_dp, c_u32p]

        l_sys = compile_c_so(lam_bin, corpus, "hull_vbs_system_axis_f64", cad_dir)
        self.libs["sys"] = l_sys.lam_hydro__hull_cad__hull_vbs_system_axis_f64
        self.libs["sys"].argtypes = [ctypes.c_int32] * 5 + [c_dp] * 6 + [c_i32p, c_dp, ctypes.c_double, VbsAssembleParamsC, ctypes.c_int32, c_dp, c_u32p]

        l_solve = compile_c_so(lam_bin, corpus, "hull_vbs_solve_f64", cad_dir)
        self.libs["solve"] = l_solve.lam_hydro__hull_cad__hull_vbs_solve_f64
        self.libs["solve"].argtypes = [ctypes.c_int32] * 2 + [c_dp] * 5 + [ctypes.POINTER(Vec3F64)] * 2 + [c_dp] * 6 + [ctypes.POINTER(Vec3F64), c_u32p]

        l_solve_vjp = compile_c_so(lam_bin, corpus, "hull_vbs_solve_f64.vjp", cad_dir)
        self.libs["solve_vjp"] = l_solve_vjp.lam_hydro__hull_cad__hull_vbs_solve_f64__vjp
        self.libs["solve_vjp"].argtypes = (
            [ctypes.c_int32] * 2
            + [c_dp] * 5
            + [ctypes.POINTER(Vec3F64)] * 2
            + [c_dp] * 6
            + [ctypes.POINTER(Vec3F64)]
            + [c_dp] * 5
            + [ctypes.POINTER(Vec3F64)] * 2
            + [c_dp] * 6
            + [c_u32p]
        )

        l_tris = compile_c_so(lam_bin, corpus, "hull_vbs_watertight_tris_f32", cad_dir)
        self.libs["tris"] = l_tris.lam_hydro__hull_cad__hull_vbs_watertight_tris_f32
        self.libs["tris"].argtypes = [ctypes.c_int32] * 6 + [ctypes.POINTER(Vec3F64), c_dp, c_dp, c_dp, c_dp, c_i32p, ctypes.c_int32, ctypes.c_int32, ctypes.c_double, ctypes.c_int32, ctypes.c_int32, ctypes.POINTER(HullTriF32C), c_u32p]

        l_bake = compile_c_so(lam_bin, corpus, "hull_vbs_sdf_bake_f64", cad_dir)
        self.libs["bake"] = l_bake.lam_hydro__hull_cad__hull_vbs_sdf_bake_f64
        self.libs["bake"].argtypes = [ctypes.c_int32] * 7 + [ctypes.POINTER(Vec3F64), c_dp, c_dp, c_dp, c_dp, ctypes.POINTER(HullTriF32C), ctypes.POINTER(Vec3F64), VbsSdfBakeParamsC, ctypes.POINTER(VbsSdfHitC), c_u32p]

        l_pb = compile_c_so(lam_bin, corpus, "hull_vbs_sdf_pullback_f64", cad_dir)
        self.libs["pullback"] = l_pb.lam_hydro__hull_cad__hull_vbs_sdf_pullback_f64
        self.libs["pullback"].argtypes = [ctypes.c_int32] * 4 + [c_i32p, c_dp, c_dp, ctypes.POINTER(VbsSdfHitC), c_dp, ctypes.c_int32, ctypes.c_int32, ctypes.POINTER(Vec3F64), c_u32p]

        # Seed & sign grids for `hull_vbs_sdf_bake_f64`
        self.seedU = np.linspace(0.0, 1.0, 25, dtype=np.float64)
        self.seedV = np.linspace(0.0, 1.0, 15, dtype=np.float64)
        self.signU = np.linspace(0.0, 1.0, 19, dtype=np.float64)
        self.signV = np.linspace(0.0, 1.0, 11, dtype=np.float64)
        sg_u, sg_v = len(self.signU), len(self.signV)
        # Closed bow (u=1 -> capTransom=0) and closed cruiser stern (u=0 -> capBow=0)
        self.nst = 4 * (sg_u - 1) * (sg_v - 1) + (2 * (sg_u - 1) - 2)
        self.sign_tIdx = np.arange(self.nst, dtype=np.int32)
        self.bake_params = VbsSdfBakeParamsC(self.nu, self.nv, 0.0, 0.0, 1, 0, 0)

        # Assemble frozen physical-metric variational SPD operators on baseline theta_hull = [0, 0, 0]
        self._bootstrap_variational_system()

    def eval_targets_and_jac(self, theta_hull: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Evaluate `targets(theta_hull) (NC, 3)` and exact analytic `dT/d(theta_hull) (3, NC, 3)`
        with exact submerged-volume conservation `V(theta_hull) == V0`.
        """
        th_p, th_l, th_r = float(theta_hull[0]), float(theta_hull[1]), float(theta_hull[2])
        vol_raw, dvol_raw = _hull_target_volume_and_grad(theta_hull, self.L, self.B0, self.T0)
        alpha_v = self.V0 / vol_raw
        dalpha_v = -(self.V0 / (vol_raw * vol_raw)) * dvol_raw  # shape (3,)

        u = self.cU
        v = self.cV
        xi = 2.0 * u - 1.0  # -1 at stern (u=0), +1 at bow (u=1)
        x = 0.5 * self.L * xi
        omx2 = np.maximum(0.0, 1.0 - xi * xi)

        phi_p = (omx2 ** 2) * (xi * xi - 1.0 / 7.0)
        phi_l = xi * (omx2 ** 2)
        phi_r = -xi * omx2

        T_u = self.T0 + th_r * phi_r  # local draft
        # Smooth girth coordinate mapping v in [0, 1] -> z in [-T_u, +F0] with dz/dv = 0 at keel (v=0)!
        # Let v_wl = 0.65 be the calm waterline girth parameter (z = 0 at v = v_wl):
        #   z(u, v) = -T_u * cos(0.5*pi * v / v_wl)               for v <= v_wl
        #           = +F0  * sin(0.5*pi * (v - v_wl)/(1 - v_wl))  for v >  v_wl
        # Notice at v = v_wl:
        #   dz/dv_left  = (0.5*pi / v_wl) * T_u
        #   dz/dv_right = (0.5*pi / (1 - v_wl)) * F0
        # Choosing v_wl = T0 / (T0 + F0) = 0.125 / 0.225 = 5/9 makes z(v) C^2-smooth across z=0 on baseline!
        v_wl = self.T0 / (self.T0 + self.F0)
        below = v <= v_wl
        ang_sub = 0.5 * math.pi * np.minimum(v / v_wl, 1.0)
        ang_top = 0.5 * math.pi * np.maximum((v - v_wl) / (1.0 - v_wl), 0.0)
        cos_sub = np.cos(ang_sub)
        sin_sub = np.sin(ang_sub)

        z = np.where(below, -T_u * cos_sub, self.F0 * np.sin(ang_top))
        dz_dthr = np.where(below, -phi_r * cos_sub, 0.0)

        # Vertical half-breadth profile:
        # Below waterline: 1 - (z / T_u)^2 == 1 - cos^2(ang_sub) == sin^2(ang_sub) (independent of T_u at fixed v!)
        # Above waterline: gentle cruiser flare `1 + 0.08 * sin^2(ang_top)`
        fz = np.where(below, sin_sub * sin_sub, 1.0 + 0.08 * (np.sin(ang_top) ** 2))
        # Exact zero at keel (v=0) and stern/bow stems (u=0, u=1)
        y_base = (0.5 * self.B0 * omx2 + th_p * phi_p + th_l * phi_l) * fz
        y = alpha_v * y_base
        # Pin exactcenterplane boundaries to 0.0
        pin_mask = (v <= 1e-14) | (u <= 1e-14) | (u >= 1.0 - 1e-14)
        y = np.where(pin_mask, 0.0, y)

        targets = np.column_stack([x, y, z]).astype(np.float64)
        jac = np.zeros((3, self.NC, 3), dtype=np.float64)

        dy_dp = np.where(pin_mask, 0.0, dalpha_v[0] * y_base + alpha_v * phi_p * fz)
        dy_dl = np.where(pin_mask, 0.0, dalpha_v[1] * y_base + alpha_v * phi_l * fz)
        dy_dr = np.where(pin_mask, 0.0, dalpha_v[2] * y_base)

        jac[0, :, 1] = dy_dp
        jac[1, :, 1] = dy_dl
        jac[2, :, 1] = dy_dr
        jac[2, :, 2] = dz_dthr
        return targets, jac

    def _bootstrap_variational_system(self):
        c_dp, c_i32p = self._c_dp, self._c_i32p
        flt = ctypes.c_uint32(0)

        self.cProjW = np.zeros((self.N, self.NC), dtype=np.float64)
        self.cRaw = np.zeros((self.N, self.NC), dtype=np.float64)
        self.libs["cproj"](
            self.N, len(self.uK), len(self.vK), self.NC,
            self.dofIdx.ctypes.data_as(c_i32p), self.uK.ctypes.data_as(c_dp), self.vK.ctypes.data_as(c_dp),
            self.cU.ctypes.data_as(c_dp), self.cV.ctypes.data_as(c_dp), self.cW.ctypes.data_as(c_dp),
            self.cSide.ctypes.data_as(c_i32p), self.nu, self.nv, 1,
            self.cProjW.ctypes.data_as(c_dp), ctypes.byref(flt),
        )
        assert flt.value == 0
        self.libs["cproj"](
            self.N, len(self.uK), len(self.vK), self.NC,
            self.dofIdx.ctypes.data_as(c_i32p), self.uK.ctypes.data_as(c_dp), self.vK.ctypes.data_as(c_dp),
            self.cU.ctypes.data_as(c_dp), self.cV.ctypes.data_as(c_dp), self.cW.ctypes.data_as(c_dp),
            self.cSide.ctypes.data_as(c_i32p), self.nu, self.nv, 0,
            self.cRaw.ctypes.data_as(c_dp), ctypes.byref(flt),
        )
        assert flt.value == 0

        # Pin y == 0 identically along keel (j == 0), stern post (m == 0), and bow stem (m == nu - 1)
        # so starboard & port NURBS control nets close with bit-exact 0.000000 mm STEP seam!
        self.pinM = [np.zeros(self.N, dtype=np.float64) for _ in range(3)]
        self.pinS = [np.zeros(self.N, dtype=np.float64) for _ in range(3)]
        self.y_pinned_dofs: list[int] = []
        for j in range(self.nv):
            for m in range(self.nu):
                if j == 0 or m == 0 or m == self.nu - 1:
                    dof = j * self.nu + m
                    self.pinM[1][dof] = 1.0
                    self.y_pinned_dofs.append(dof)

        self.fairZero = np.zeros((self.N, self.N), dtype=np.float64)
        self.zeroBase = (Vec3F64 * self.N)(*[Vec3F64(0.0, 0.0, 0.0) for _ in range(self.N)])
        # Round-bilge zero-slope dz/dv = 0 at keel (symEdge=0, symAxis=1, rbAxis=2)
        ap = VbsAssembleParamsC(self.nu, self.nv, 0.05, 0.0, 0.0, 1.0, 0.0, 0.0, 0, 1, 2, 5.0e5)
        chine_lu = np.ones(self.NUS, dtype=np.float64)

        def build_sys_mats(metric_buf, l_ref: float):
            bendM = np.zeros((self.N, self.N), dtype=np.float64)
            strM = np.zeros((self.N, self.N), dtype=np.float64)
            self.libs["fair"](
                self.N, len(self.uK), len(self.vK), self.NUS, self.NVS, self.NQ,
                self.dofIdx.ctypes.data_as(c_i32p), self.uK.ctypes.data_as(c_dp), self.vK.ctypes.data_as(c_dp),
                self.uS.ctypes.data_as(c_i32p), self.vS.ctypes.data_as(c_i32p), metric_buf, self.nu, 0,
                bendM.ctypes.data_as(c_dp), ctypes.byref(flt),
            )
            assert flt.value == 0
            self.libs["fair"](
                self.N, len(self.uK), len(self.vK), self.NUS, self.NVS, self.NQ,
                self.dofIdx.ctypes.data_as(c_i32p), self.uK.ctypes.data_as(c_dp), self.vK.ctypes.data_as(c_dp),
                self.uS.ctypes.data_as(c_i32p), self.vS.ctypes.data_as(c_i32p), metric_buf, self.nu, 1,
                strM.ctypes.data_as(c_dp), ctypes.byref(flt),
            )
            assert flt.value == 0
            mats = [np.zeros((self.N, self.N), dtype=np.float64) for _ in range(3)]
            for ax in range(3):
                self.libs["sys"](
                    self.N, len(self.uK), len(self.vK), self.NUS, self.NC,
                    bendM.ctypes.data_as(c_dp), strM.ctypes.data_as(c_dp),
                    self.cProjW.ctypes.data_as(c_dp), self.cRaw.ctypes.data_as(c_dp),
                    self.uK.ctypes.data_as(c_dp), self.vK.ctypes.data_as(c_dp),
                    self.uS.ctypes.data_as(c_i32p), chine_lu.ctypes.data_as(c_dp), l_ref, ap, ax,
                    mats[ax].ctypes.data_as(c_dp), ctypes.byref(flt),
                )
                assert flt.value == 0
            # Apply Dirichlet pin on stern post (m=0) and bow stem (m=nu-1) in sysY in addition to keel (j=0)
            for dof in self.y_pinned_dofs:
                mats[1][dof, :] = 0.0
                mats[1][:, dof] = 0.0
                mats[1][dof, dof] = 1.0
            return mats

        # Pass 1: uniform metric bootstrap on baseline theta = [0, 0, 0]
        tgt0, _ = self.eval_targets_and_jac(np.zeros(3, dtype=np.float64))
        unif_met = (VbsQuadMetricC * self.NQ)(*[VbsQuadMetricC(1.0, 1.0, 1.0) for _ in range(self.NQ)])
        self.sysMats = build_sys_mats(unif_met, 1.0)
        boot_ctrl, _ = self.solve_controls_from_targets(tgt0)

        # Pass 2: physical arc-length metric frozen on baseline cruiser surface
        phys_met = (VbsQuadMetricC * self.NQ)()
        self.libs["metric"](
            self.N, len(self.uK), len(self.vK), self.NUS, self.NVS, self.NQ,
            boot_ctrl, self.uK.ctypes.data_as(c_dp), self.vK.ctypes.data_as(c_dp),
            self.uS.ctypes.data_as(c_i32p), self.vS.ctypes.data_as(c_i32p),
            self.qIdx.ctypes.data_as(c_i32p), self.nu, phys_met, ctypes.byref(flt),
        )
        assert flt.value == 0
        self.sysMats = build_sys_mats(phys_met, float(phys_met[0].lRef))

    def solve_controls_from_targets(self, targets_np: np.ndarray):
        c_dp = self._c_dp
        flt = ctypes.c_uint32(0)
        tgt_buf = (Vec3F64 * self.NC)(*[Vec3F64(*p) for p in targets_np])
        out_ctrl = (Vec3F64 * self.N)()
        self.libs["solve"](
            self.N, self.NC,
            self.sysMats[0].ctypes.data_as(c_dp), self.sysMats[1].ctypes.data_as(c_dp), self.sysMats[2].ctypes.data_as(c_dp),
            self.fairZero.ctypes.data_as(c_dp), self.cProjW.ctypes.data_as(c_dp),
            tgt_buf, self.zeroBase,
            self.pinM[0].ctypes.data_as(c_dp), self.pinM[1].ctypes.data_as(c_dp), self.pinM[2].ctypes.data_as(c_dp),
            self.pinS[0].ctypes.data_as(c_dp), self.pinS[1].ctypes.data_as(c_dp), self.pinS[2].ctypes.data_as(c_dp),
            out_ctrl, ctypes.byref(flt),
        )
        assert flt.value == 0, f"hull_vbs_solve_f64 faulted 0x{flt.value:x}"
        ctrl_np = np.array([[c.x, c.y, c.z] for c in out_ctrl], dtype=np.float64)
        return out_ctrl, ctrl_np

    def solve_controls_vjp(self, targets_np: np.ndarray, d_ctrl_np: np.ndarray) -> np.ndarray:
        """Exact reverse-mode VJP `dJ/dControls (N, 3) -> dJ/dTargets (NC, 3)` via compiled `hull_vbs_solve_f64.vjp`."""
        c_dp = self._c_dp
        flt = ctypes.c_uint32(0)
        tgt_buf = (Vec3F64 * self.NC)(*[Vec3F64(*p) for p in targets_np])
        d_ctrl_buf = (Vec3F64 * self.N)(*[Vec3F64(*g) for g in d_ctrl_np])
        o_m = [np.zeros((self.N, self.N), dtype=np.float64) for _ in range(4)]
        o_cp = np.zeros((self.N, self.NC), dtype=np.float64)
        o_dTgt = (Vec3F64 * self.NC)()
        o_dBase = (Vec3F64 * self.N)()
        o_v = [np.zeros(self.N, dtype=np.float64) for _ in range(6)]
        self.libs["solve_vjp"](
            self.N, self.NC,
            self.sysMats[0].ctypes.data_as(c_dp), self.sysMats[1].ctypes.data_as(c_dp), self.sysMats[2].ctypes.data_as(c_dp),
            self.fairZero.ctypes.data_as(c_dp), self.cProjW.ctypes.data_as(c_dp),
            tgt_buf, self.zeroBase,
            self.pinM[0].ctypes.data_as(c_dp), self.pinM[1].ctypes.data_as(c_dp), self.pinM[2].ctypes.data_as(c_dp),
            self.pinS[0].ctypes.data_as(c_dp), self.pinS[1].ctypes.data_as(c_dp), self.pinS[2].ctypes.data_as(c_dp),
            d_ctrl_buf,
            o_m[0].ctypes.data_as(c_dp), o_m[1].ctypes.data_as(c_dp), o_m[2].ctypes.data_as(c_dp), o_m[3].ctypes.data_as(c_dp),
            o_cp.ctypes.data_as(c_dp), o_dTgt, o_dBase,
            o_v[0].ctypes.data_as(c_dp), o_v[1].ctypes.data_as(c_dp), o_v[2].ctypes.data_as(c_dp),
            o_v[3].ctypes.data_as(c_dp), o_v[4].ctypes.data_as(c_dp), o_v[5].ctypes.data_as(c_dp),
            ctypes.byref(flt),
        )
        assert flt.value == 0, f"hull_vbs_solve_f64.vjp faulted 0x{flt.value:x}"
        return np.array([[g.x, g.y, g.z] for g in o_dTgt], dtype=np.float64)

    def build_watertight_tris(self, ctrl_buf, nu_mesh: int = 81, nv_mesh: int = 33) -> tuple[object, np.ndarray]:
        """Generate outward-CCW closed full-hull triangle mesh via `hull_vbs_watertight_tris_f32`."""
        c_dp, c_i32p = self._c_dp, self._c_i32p
        flt = ctypes.c_uint32(0)
        u_g = np.linspace(0.0, 1.0, nu_mesh, dtype=np.float64)
        v_g = np.linspace(0.0, 1.0, nv_mesh, dtype=np.float64)
        nt = 4 * (nu_mesh - 1) * (nv_mesh - 1) + (2 * (nu_mesh - 1) - 2)
        t_idx = np.arange(nt, dtype=np.int32)
        out_t = (HullTriF32C * nt)()
        self.libs["tris"](
            self.N, len(self.uK), len(self.vK), nu_mesh, nv_mesh, nt,
            ctrl_buf, self.uK.ctypes.data_as(c_dp), self.vK.ctypes.data_as(c_dp),
            u_g.ctypes.data_as(c_dp), v_g.ctypes.data_as(c_dp), t_idx.ctypes.data_as(c_i32p),
            self.nu, self.nv, 0.0, 0, 0, out_t, ctypes.byref(flt),
        )
        assert flt.value == 0, f"hull_vbs_watertight_tris_f32 faulted 0x{flt.value:x}"
        tris_np = np.array(
            [[[t.a.x, t.a.y, t.a.z], [t.b.x, t.b.y, t.b.z], [t.c.x, t.c.y, t.c.z]] for t in out_t],
            dtype=np.float64,
        )
        return out_t, tris_np

    def submerged_volume_m3(self, ctrl_buf) -> float:
        """Compute calm-water (`z <= 0`) submerged hull volume via fine watertight surface mesh clipping."""
        _, tris = self.build_watertight_tris(ctrl_buf, nu_mesh=97, nv_mesh=41)
        # Clip triangles against z <= 0 and integrate exact divergence `0.5 * int (y*n_y + x*n_x)` -> `int_{z<=0} dV`
        # Using z-projection onto z=0 plane: `V = sum_clipped_tri (-z_mean * n_z_unnorm * 0.5)` where `n_unnorm = (v1-v0) x (v2-v0)`.
        vol = 0.0

        def add_sub_tri(a, b, c):
            nonlocal vol
            cz_n = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            z_avg = (a[2] + b[2] + c[2]) / 3.0
            # Outward bottom normal has cz_n < 0 and z_avg < 0 -> +(-z_avg)*(-cz_n)*0.5 > 0!
            vol += 0.5 * cz_n * z_avg

        for tri in tris:
            pts = [tri[0], tri[1], tri[2]]
            # Skip deck triangles at z > 0 quickly
            zs = [p[2] for p in pts]
            if min(zs) >= 0.0:
                continue
            if max(zs) <= 0.0:
                add_sub_tri(pts[0], pts[1], pts[2])
                continue
            # Sutherland-Hodgman clip polygon against z <= 0
            poly = pts
            out_p = []
            for idx in range(len(poly)):
                cur = poly[idx]
                prv = poly[idx - 1]
                cur_in = cur[2] <= 0.0
                prv_in = prv[2] <= 0.0
                if cur_in != prv_in:
                    t = (0.0 - prv[2]) / (cur[2] - prv[2])
                    out_p.append(prv + t * (cur - prv))
                if cur_in:
                    out_p.append(cur)
            for k in range(1, len(out_p) - 1):
                add_sub_tri(out_p[0], out_p[k], out_p[k + 1])
        return float(vol)

    def bake_sdf_points(self, ctrl_buf, pts_c, n_pts: int):
        """Evaluate direct 2x2 safeguarded Newton B-spline SDF + footpoint hits at `n_pts` points."""
        c_dp, c_i32p = self._c_dp, self._c_i32p
        flt = ctypes.c_uint32(0)
        sign_tris = (HullTriF32C * self.nst)()
        self.libs["tris"](
            self.N, len(self.uK), len(self.vK), len(self.signU), len(self.signV), self.nst,
            ctrl_buf, self.uK.ctypes.data_as(c_dp), self.vK.ctypes.data_as(c_dp),
            self.signU.ctypes.data_as(c_dp), self.signV.ctypes.data_as(c_dp),
            self.sign_tIdx.ctypes.data_as(c_i32p),
            self.nu, self.nv, 0.0, 0, 0, sign_tris, ctypes.byref(flt),
        )
        assert flt.value == 0
        hits = (VbsSdfHitC * n_pts)()
        self.libs["bake"](
            self.N, len(self.uK), len(self.vK), len(self.seedU), len(self.seedV), self.nst, n_pts,
            ctrl_buf, self.uK.ctypes.data_as(c_dp), self.vK.ctypes.data_as(c_dp),
            self.seedU.ctypes.data_as(c_dp), self.seedV.ctypes.data_as(c_dp),
            sign_tris, pts_c, self.bake_params, hits, ctypes.byref(flt),
        )
        assert flt.value == 0, f"hull_vbs_sdf_bake_f64 faulted 0x{flt.value:x}"
        phi = np.fromiter((h.phi for h in hits), dtype=np.float64, count=n_pts)
        return phi, hits

    def pullback_sdf_hits(self, hits, grad_phi: np.ndarray, n_pts: int) -> np.ndarray:
        """Pull `dJ/dPhi` back to `dJ/dControls (N, 3)` via compiled `hull_vbs_sdf_pullback_f64`."""
        c_dp, c_i32p = self._c_dp, self._c_i32p
        flt = ctypes.c_uint32(0)
        gp = np.ascontiguousarray(grad_phi, dtype=np.float64)
        out_pb = (Vec3F64 * self.N)()
        self.libs["pullback"](
            self.N, len(self.uK), len(self.vK), n_pts,
            self.dofIdx.ctypes.data_as(c_i32p), self.uK.ctypes.data_as(c_dp), self.vK.ctypes.data_as(c_dp),
            hits, gp.ctypes.data_as(c_dp), self.nu, self.nv, out_pb, ctypes.byref(flt),
        )
        assert flt.value == 0, f"hull_vbs_sdf_pullback_f64 faulted 0x{flt.value:x}"
        return np.array([[g.x, g.y, g.z] for g in out_pb], dtype=np.float64)


# ============================================================================
# 3. 4-Solid ISO 10303-21 AP214 NURBS STEP & Watertight Binary STL Exporter
# ============================================================================

def _knots_to_mults_dist(knots: np.ndarray, deg: int = 3) -> tuple[list[int], list[float]]:
    """Convert full clamped knot vector `[0,0,0,0, ..., 1,1,1,1]` into STEP `(mults, dist)`."""
    interior = knots[deg : len(knots) - deg]
    dist: list[float] = []
    mults: list[int] = []
    for kv in interior:
        val = float(kv)
        if not dist or abs(val - dist[-1]) > 1e-12:
            dist.append(val)
            mults.append(1)
        else:
            mults[-1] += 1
    mults[0] = deg + 1
    mults[-1] = deg + 1
    return mults, dist


def add_exact_vbs_hull_solid_step(
    w: StepAP214Writer,
    ctrl_np_m: np.ndarray,
    u_knots: np.ndarray,
    v_knots: np.ndarray,
    nu: int,
    nv: int,
    name: str = "hull_vbs",
) -> tuple[int, float]:
    """
    Emit the EXACT solved variational bicubic B-spline hull (`ctrl_np_m` from `hull_vbs_solve_f64`,
    converted to mm with zero re-fitting!) as a closed, orientable 3-face `MANIFOLD_SOLID_BREP`
    (`V = 4, E = 5, F = 3, chi = V - E + F = 2`):
      - `hull_starboard` : exact `(nv x nu)` clamped bicubic `B_SPLINE_SURFACE_WITH_KNOTS`
      - `hull_port`      : exact `(nu x nv)` mirrored clamped bicubic `B_SPLINE_SURFACE_WITH_KNOTS`
      - `hull_deck`      : exact `(nu x 2)` ruled `(deg_u=3, deg_v=1)` `B_SPLINE_SURFACE_WITH_KNOTS`
    """
    # P_jm has shape (nv, nu, 3) in mm; centerplane boundaries j=0, m=0, m=nu-1 have exact y == 0.0
    P_jm = (ctrl_np_m.reshape((nv, nu, 3)) * 1000.0).copy()
    P_jm[0, :, 1] = 0.0
    P_jm[:, 0, 1] = 0.0
    P_jm[:, -1, 1] = 0.0

    P_port_mj = np.transpose(P_jm, (1, 0, 2)).copy()
    P_port_mj[:, :, 1] *= -1.0
    P_port_mj[:, 0, 1] = 0.0
    P_port_mj[0, :, 1] = 0.0
    P_port_mj[-1, :, 1] = 0.0

    umults, udist = _knots_to_mults_dist(u_knots, deg=3)
    vmults, vdist = _knots_to_mults_dist(v_knots, deg=3)

    # Surface 1: Starboard hull skin (u_step = v in [0,1] keel->sheer, v_step = u in [0,1] stern->bow)
    # Outward normal: dS/du_step x dS/dv_step = sV x sU -> strictly outward (+Y, -Z)!
    s_stbd = {
        "ctrl": P_jm,
        "deg_u": 3, "umults": vmults, "udist": vdist, "uknots": v_knots,
        "deg_v": 3, "vmults": umults, "vdist": udist, "vknots": u_knots,
    }
    # Surface 2: Port hull skin (u_step = u in [0,1] stern->bow, v_step = v in [0,1] keel->sheer)
    # Outward normal: (+X) x (0, -dy, +dz) = (0, -dx*dz, -dx*dy) -> strictly outward (-Y, -Z)!
    s_port = {
        "ctrl": P_port_mj,
        "deg_u": 3, "umults": umults, "udist": udist, "uknots": u_knots,
        "deg_v": 3, "vmults": vmults, "vdist": vdist, "vknots": v_knots,
    }
    # Surface 3: Ruled deck cap (u_step = u in [0,1] stern->bow, v_step = 0 (port sheer) -> 1 (stbd sheer))
    # Outward normal: (+dx, 0, 0) x (0, +2Y, 0) = (0, 0, +2*dx*Y) -> strictly outward (+Z)!
    deck_ctrl = np.stack([P_port_mj[:, -1, :], P_jm[-1, :, :]], axis=1)
    lin_knots = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float64)
    s_deck = {
        "ctrl": deck_ctrl,
        "deg_u": 3, "umults": umults, "udist": udist, "uknots": u_knots,
        "deg_v": 1, "vmults": [2, 2], "vdist": [0.0, 1.0], "vknots": lin_knots,
    }

    # Audit exact NURBS seam coincidence across all 5 shared edges
    max_dev = 0.0
    for t in np.linspace(0.0, 1.0, 17):
        max_dev = max(max_dev, float(np.linalg.norm(eval_bspline_surface(s_stbd, t, 0.0) - eval_bspline_surface(s_port, 0.0, t))))
        max_dev = max(max_dev, float(np.linalg.norm(eval_bspline_surface(s_stbd, t, 1.0) - eval_bspline_surface(s_port, 1.0, t))))
        max_dev = max(max_dev, float(np.linalg.norm(eval_bspline_surface(s_stbd, 0.0, t) - eval_bspline_surface(s_port, t, 0.0))))
        max_dev = max(max_dev, float(np.linalg.norm(eval_bspline_surface(s_stbd, 1.0, t) - eval_bspline_surface(s_deck, t, 1.0))))
        max_dev = max(max_dev, float(np.linalg.norm(eval_bspline_surface(s_port, t, 1.0) - eval_bspline_surface(s_deck, t, 0.0))))
    assert max_dev < 1e-11, f"Exact VBS hull NURBS seam gap {max_dev} mm >= 1e-11 mm!"

    # 4 corner vertices on centerplane y = 0
    v_sk = w.vertex(P_jm[0, 0], f"{name}_stern_keel")
    v_bk = w.vertex(P_jm[0, -1], f"{name}_bow_keel")
    v_sd = w.vertex(P_jm[-1, 0], f"{name}_stern_deck")
    v_bd = w.vertex(P_jm[-1, -1], f"{name}_bow_deck")

    # 5 exact boundary B-spline curves extracted zero-copy from `P_jm`
    c_stern = w.bspline_curve(P_jm[:, 0, :], 3, vmults, vdist, f"{name}_c_stern")
    c_bow = w.bspline_curve(P_jm[:, -1, :], 3, vmults, vdist, f"{name}_c_bow")
    c_keel = w.bspline_curve(P_jm[0, :, :], 3, umults, udist, f"{name}_c_keel")
    c_sheer_s = w.bspline_curve(P_jm[-1, :, :], 3, umults, udist, f"{name}_c_sheer_stbd")
    c_sheer_p = w.bspline_curve(P_port_mj[:, -1, :], 3, umults, udist, f"{name}_c_sheer_port")

    e_stern = w.edge_curve(v_sk, v_sd, c_stern, f"{name}_e_stern")
    e_bow = w.edge_curve(v_bk, v_bd, c_bow, f"{name}_e_bow")
    e_keel = w.edge_curve(v_sk, v_bk, c_keel, f"{name}_e_keel")
    e_sheer_s = w.edge_curve(v_sd, v_bd, c_sheer_s, f"{name}_e_sheer_stbd")
    e_sheer_p = w.edge_curve(v_sd, v_bd, c_sheer_p, f"{name}_e_sheer_port")

    id_stbd = w.bspline_surface(s_stbd, f"{name}_surf_starboard")
    id_port = w.bspline_surface(s_port, f"{name}_surf_port")
    id_deck = w.bspline_surface(s_deck, f"{name}_surf_deck")

    f_stbd = w.advanced_face(
        id_stbd,
        [(e_stern, True), (e_sheer_s, True), (e_bow, False), (e_keel, False)],
        True,
        f"{name}_starboard",
    )
    f_port = w.advanced_face(
        id_port,
        [(e_keel, True), (e_bow, True), (e_sheer_p, False), (e_stern, False)],
        True,
        f"{name}_port",
    )
    f_deck = w.advanced_face(
        id_deck,
        [(e_sheer_p, True), (e_sheer_s, False)],
        True,
        f"{name}_deck",
    )

    shell = w.add(f"CLOSED_SHELL('{name}_shell',(#{f_stbd},#{f_port},#{f_deck}))")
    solid = w.add(f"MANIFOLD_SOLID_BREP('{name}',#{shell})")
    return solid, max_dev


def build_stern_foil_grid_mm(
    x_f: float,
    z_f: float,
    alpha_root: float,
    twist_tip: float,
    chord_root: float,
    t_over_c: float,
    half_span: float = 0.15,
    taper: float = 0.80,
    camber: float = 0.020,
    nu: int = 27,
    nv: int = 21,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build `(suction, pressure)` 3D point grids `(nu, nv, 3)` in mm for the full-span stern hydrofoil
    in the shared craft frame (`+X` forward, `-X` aft, `+Z` up):
      - `u: 0 -> 1` from LE (`s=0`, `+X`) to TE (`s=1`, `-X`) -> `dS/du` along `-X`
      - `v: 0 -> 1` from starboard tip (`+half_span`) to port tip (`-half_span`) -> `dS/dv` along `-Y`
      - `dS/du x dS/dv = (-X) x (-Y) = +Z` (strictly OUTWARD on top/suction face!).
    """
    y_q = np.linspace(half_span, -half_span, nv, dtype=np.float64)
    eta = np.abs(y_q) / max(half_span, 1e-12)
    # Smooth C1 spanwise rounded shoulder at centerplane so bicubic STEP spline fit is oscillation-free
    eta_smooth = np.sqrt(eta * eta + 0.02 * 0.02) - 0.02
    eta_smooth /= max(float(eta_smooth[0]), 1e-12)
    c_q = chord_root * (1.0 - (1.0 - taper) * eta_smooth)
    tw_q = alpha_root + twist_tip * eta_smooth

    beta = np.linspace(0.0, math.pi, nu, dtype=np.float64)
    s_u = 0.5 * (1.0 - np.cos(beta))
    s_u[0], s_u[-1] = 0.0, 1.0

    suc = np.zeros((nu, nv, 3), dtype=np.float64)
    prs = np.zeros((nu, nv, 3), dtype=np.float64)
    for j in range(nv):
        c = float(c_q[j])
        ca, sa = math.cos(float(tw_q[j])), math.sin(float(tw_q[j]))
        yt_c = naca4_half_thickness(s_u, t_over_c, te_frac=0.008)
        yc_c = 4.0 * camber * s_u * (1.0 - s_u)
        dyc_ds = 4.0 * camber * (1.0 - 2.0 * s_u)
        th_c = np.arctan(dyc_ds)

        s_suc = s_u - yt_c * np.sin(th_c)
        s_prs = s_u + yt_c * np.sin(th_c)
        z_suc = (yc_c + yt_c * np.cos(th_c)) * c
        z_prs = (yc_c - yt_c * np.cos(th_c)) * c
        xi_suc = (0.25 - s_suc) * c
        xi_prs = (0.25 - s_prs) * c

        # Positive AoA pitches LE (+xi) UP (+Z) in flow moving from +X toward -X:
        #   x = x_f + xi * cos(alpha) + z_local * sin(alpha)
        #   z = z_f + xi * sin(alpha) + z_local * cos(alpha) ? Wait: check orthogonality!
        # Rotate `(xi, z_local)` by `-alpha` around `+Y` (or `+alpha` lifting `+xi` toward `+Z`):
        #   e_chord_fwd = (cos(a), 0, sin(a)), e_up = (-sin(a), 0, cos(a)) -> det = cos^2 + sin^2 = +1!
        for i in range(nu):
            suc[i, j] = 1000.0 * np.array([
                x_f + xi_suc[i] * ca - z_suc[i] * sa,
                y_q[j],
                z_f + xi_suc[i] * sa + z_suc[i] * ca,
            ])
            prs[i, j] = 1000.0 * np.array([
                x_f + xi_prs[i] * ca - z_prs[i] * sa,
                y_q[j],
                z_f + xi_prs[i] * sa + z_prs[i] * ca,
            ])
    return suc, prs


def build_mounting_strut_grid_mm(
    x_f: float,
    z_f: float,
    y_mount: float,
    alpha_root: float,
    twist_tip: float,
    chord_root: float,
    half_span: float = 0.15,
    taper: float = 0.80,
    camber: float = 0.020,
    x_top: float = -0.78,
    y_top_abs: float = 0.012,
    z_top: float = 0.030,
    tc_strut: float = 0.10,
    nu: int = 23,
    nv: int = 13,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build `(suction, pressure)` 3D grids `(nu, nv, 3)` in mm for a canted, tapered NACA 0010
    stern V-strut physically connecting the aft `hull_vbs` interior `(x_top, +-y_top_abs, z_top)`
    down-and-outboard to the local `stern_hydrofoil` quarter-chord camber centerline at `y_mount`:
      - `u: 0 -> 1` from LE (`+X`) to TE (`-X`) -> `dS/du` along `-e_chord`
      - `v: 0 -> 1` from hull root (`tau=0`) down-and-outboard to foil junction (`tau=1`)
      - `e_n(tau) = normalize((-e_chord) x (p_bot - p_top))` is strictly orthogonal to both the
        canted 3D strut axis and the local pitched chord, so `dS/du x dS/dv` points strictly
        OUTWARD (`+e_n`) on `suc` and (`-e_n`) on `prs` for both port and starboard V-struts.
    """
    sgn = 1.0 if y_mount >= 0.0 else -1.0
    y_top = sgn * abs(y_top_abs)

    eta_m = abs(y_mount) / max(half_span, 1e-12)
    eta_0 = math.sqrt(1.0 + 0.02 * 0.02) - 0.02
    eta_sm = (math.sqrt(eta_m * eta_m + 0.02 * 0.02) - 0.02) / max(eta_0, 1e-12)
    c_foil_mount = chord_root * (1.0 - (1.0 - taper) * eta_sm)
    tw_mount = alpha_root + twist_tip * eta_sm
    zc_qc = 0.75 * camber * c_foil_mount  # local foil camber height at s = 0.25 (`4*f*0.25*0.75*c`)

    x_bot = x_f - zc_qc * math.sin(tw_mount)
    y_bot = y_mount
    z_bot = z_f + zc_qc * math.cos(tw_mount)

    tau = np.linspace(0.0, 1.0, nv, dtype=np.float64)  # 0 = aft hull interior root, 1 = foil interior junction
    x_st = (1.0 - tau) * x_top + tau * x_bot
    y_st = (1.0 - tau) * y_top + tau * y_bot
    z_st = (1.0 - tau) * z_top + tau * z_bot
    dp = np.array([x_bot - x_top, y_bot - y_top, z_bot - z_top], dtype=np.float64)

    c_strut_top = max(0.044, 0.70 * chord_root)
    c_strut_bot = 0.48 * c_foil_mount
    c_st = (1.0 - tau) * c_strut_top + tau * c_strut_bot
    tw_st = tau * tw_mount

    beta = np.linspace(0.0, math.pi, nu, dtype=np.float64)
    s_u = 0.5 * (1.0 - np.cos(beta))
    s_u[0], s_u[-1] = 0.0, 1.0
    yt_unit = naca4_half_thickness(s_u, tc_strut, te_frac=0.008)
    xi_unit = 0.25 - s_u

    suc = np.zeros((nu, nv, 3), dtype=np.float64)
    prs = np.zeros((nu, nv, 3), dtype=np.float64)
    for j in range(nv):
        ca_j, sa_j = math.cos(float(tw_st[j])), math.sin(float(tw_st[j]))
        e_u_j = np.array([-ca_j, 0.0, -sa_j], dtype=np.float64)
        n_raw = np.cross(e_u_j, dp)
        e_n_j = n_raw / max(float(np.linalg.norm(n_raw)), 1e-12)
        c_j = float(c_st[j])
        p_ax = np.array([x_st[j], y_st[j], z_st[j]], dtype=np.float64)
        for i in range(nu):
            xi_ij = float(xi_unit[i]) * c_j
            yt_ij = float(yt_unit[i]) * c_j
            p_c = p_ax + np.array([xi_ij * ca_j, 0.0, xi_ij * sa_j], dtype=np.float64)
            suc[i, j] = 1000.0 * (p_c + yt_ij * e_n_j)
            prs[i, j] = 1000.0 * (p_c - yt_ij * e_n_j)
    return suc, prs


def _audit_strut_connectivity(
    cad: VariationalHullCadEngine,
    ctrl_buf,
    strut_grids_mm: list[tuple[str, np.ndarray, np.ndarray]],
    x_f: float,
    z_f: float,
    alpha_r: float,
    twist_t: float,
    chord_r: float,
    tc: float,
    half_span: float,
    taper: float,
    camber: float,
) -> dict:
    """
    Verify every top-cap vertex (`v = 0`) of each canted V-strut is embedded strictly inside the
    closed `hull_vbs` solid (`phi_hull < -5 mm`) AND every bottom-cap vertex (`v = 1`) is embedded
    strictly inside the `stern_hydrofoil` solid (`margin > +0.3 mm`).
    """
    eta_0 = math.sqrt(1.0 + 0.02 * 0.02) - 0.02
    out = {}
    for name, suc_mm, prs_mm in strut_grids_mm:
        top_pts_m = np.concatenate([suc_mm[:, 0, :], prs_mm[:, 0, :]], axis=0) * 1.0e-3
        pts_c = (Vec3F64 * len(top_pts_m))(*[Vec3F64(*p) for p in top_pts_m])
        phi_top_m, _ = cad.bake_sdf_points(ctrl_buf, pts_c, len(top_pts_m))
        max_hull_sdf_mm = float(np.max(phi_top_m) * 1.0e3)
        min_hull_sdf_mm = float(np.min(phi_top_m) * 1.0e3)
        assert max_hull_sdf_mm < -5.0, (
            f"{name} top root cap is not embedded inside hull_vbs: max SDF = {max_hull_sdf_mm:+.2f} mm"
        )

        bot_pts_m = np.concatenate([suc_mm[:, -1, :], prs_mm[:, -1, :]], axis=0) * 1.0e-3
        min_foil_margin_mm = float("inf")
        for xv, yv, zv in bot_pts_m:
            eta_v = abs(float(yv)) / max(half_span, 1e-12)
            eta_sm = (math.sqrt(eta_v * eta_v + 0.02 * 0.02) - 0.02) / max(eta_0, 1e-12)
            c_loc = chord_r * (1.0 - (1.0 - taper) * eta_sm)
            tw_loc = alpha_r + twist_t * eta_sm
            ca_v, sa_v = math.cos(tw_loc), math.sin(tw_loc)
            xi_v = (float(xv) - x_f) * ca_v + (float(zv) - z_f) * sa_v
            zl_v = -(float(xv) - x_f) * sa_v + (float(zv) - z_f) * ca_v
            s_v = 0.25 - xi_v / max(c_loc, 1e-12)
            yc_v = 4.0 * camber * s_v * (1.0 - s_v) * c_loc
            yt_v = float(naca4_half_thickness(np.array([0.0, np.clip(s_v, 0.0, 1.0)]), tc, te_frac=0.008)[1]) * c_loc
            z_margin_mm = 1000.0 * (yt_v - abs(zl_v - yc_v))
            c_margin_mm = 1000.0 * c_loc * min(s_v, 1.0 - s_v)
            s_margin_mm = 1000.0 * (half_span - abs(float(yv)))
            min_foil_margin_mm = min(min_foil_margin_mm, z_margin_mm, c_margin_mm, s_margin_mm)
        assert min_foil_margin_mm > 0.30, (
            f"{name} bottom tip cap protrudes outside stern_hydrofoil: min margin = {min_foil_margin_mm:+.3f} mm"
        )
        out[name] = {
            "hull_root_sdf_range_mm": [min_hull_sdf_mm, max_hull_sdf_mm],
            "foil_tip_min_interior_margin_mm": float(min_foil_margin_mm),
        }
    return out


def _blade_grids_to_watertight_tris_mm(suc: np.ndarray, prs: np.ndarray) -> np.ndarray:
    """Tessellate a closed `(suc, prs)` foil/strut solid into outward-CCW triangles in mm."""
    def add_quad(dst, p00, p10, p11, p01):
        dst.append((p00, p10, p11))
        dst.append((p00, p11, p01))

    tris = []
    nu, nv, _ = suc.shape
    for i in range(nu - 1):
        for j in range(nv - 1):
            add_quad(tris, suc[i, j], suc[i + 1, j], suc[i + 1, j + 1], suc[i, j + 1])
    prs_rev = prs[::-1, :, :]
    for i in range(nu - 1):
        for j in range(nv - 1):
            add_quad(tris, prs_rev[i, j], prs_rev[i + 1, j], prs_rev[i + 1, j + 1], prs_rev[i, j + 1])
    for j in range(nv - 1):
        add_quad(tris, suc[-1, j], prs[-1, j], prs[-1, j + 1], suc[-1, j + 1])
    tris.append((suc[0, -1], suc[1, -1], prs[1, -1]))
    for i in range(1, nu - 1):
        add_quad(tris, suc[i, -1], suc[i + 1, -1], prs[i + 1, -1], prs[i, -1])
    tris.append((suc[0, 0], prs[1, 0], suc[1, 0]))
    for i in range(1, nu - 1):
        add_quad(tris, prs[i, 0], prs[i + 1, 0], suc[i + 1, 0], suc[i, 0])
    return np.asarray(tris, dtype=np.float64)


def _audit_tri_solid_mm(tri_arr: np.ndarray, name: str) -> dict:
    """Verify 0 open edges, 0 non-manifold edges, 0 flipped edges, and positive signed volume."""
    dir_edges: dict[tuple, int] = defaultdict(int)
    undir_edges: dict[tuple, int] = defaultdict(int)
    vol_mm3 = 0.0
    area_mm2 = 0.0
    for tri in tri_arr:
        v0, v1, v2 = tri[0], tri[1], tri[2]
        vol_mm3 += float(np.dot(v0, np.cross(v1, v2))) / 6.0
        area_mm2 += 0.5 * float(np.linalg.norm(np.cross(v1 - v0, v2 - v0)))
        ks = [tuple(np.round(v * 1e5).astype(np.int64)) for v in (v0, v1, v2)]
        if ks[0] == ks[1] or ks[1] == ks[2] or ks[2] == ks[0]:
            continue
        for a, b in ((ks[0], ks[1]), (ks[1], ks[2]), (ks[2], ks[0])):
            dir_edges[(a, b)] += 1
            undir_edges[(a, b) if a < b else (b, a)] += 1
    open_e = sum(1 for c in undir_edges.values() if c == 1)
    nonman_e = sum(1 for c in undir_edges.values() if c > 2)
    flipped_e = sum(1 for (a, b), c in dir_edges.items() if dir_edges.get((b, a), 0) != c)
    assert open_e == 0 and nonman_e == 0 and flipped_e == 0, (
        f"STL solid {name} not watertight: open={open_e}, nonman={nonman_e}, flipped={flipped_e}"
    )
    assert vol_mm3 > 0.0, f"STL solid {name} non-positive volume {vol_mm3} mm^3"
    return {
        "name": name,
        "n_tris": int(len(tri_arr)),
        "open_edges": open_e,
        "non_manifold_edges": nonman_e,
        "flipped_edges": flipped_e,
        "volume_liters": vol_mm3 * 1e-6,
        "surface_area_m2": area_mm2 * 1e-6,
    }


def export_foiling_craft_step_and_stl(
    cad: VariationalHullCadEngine,
    ctrl_buf,
    ctrl_np_m: np.ndarray,
    theta: np.ndarray,
    label: str,
    step_path: str,
    stl_path: str,
    half_span: float = 0.15,
    taper: float = 0.80,
    camber: float = 0.020,
) -> dict:
    """
    Export the complete 4-solid foiling cruiser craft (`hull_vbs`, `stern_hydrofoil`,
    `strut_starboard`, `strut_port`) to ISO 10303-21 AP214 NURBS STEP and watertight binary STL,
    and run full topological + geometric seam audits on both files.
    """
    _, _, _, x_f, z_f, alpha_r, twist_t, chord_r, tc = [float(v) for v in theta]
    foil_suc, foil_prs = build_stern_foil_grid_mm(
        x_f, z_f, alpha_r, twist_t, chord_r, tc,
        half_span=half_span, taper=taper, camber=camber,
    )
    stbd_suc, stbd_prs = build_mounting_strut_grid_mm(
        x_f, z_f, +0.080, alpha_r, twist_t, chord_r,
        half_span=half_span, taper=taper, camber=camber,
    )
    port_suc, port_prs = build_mounting_strut_grid_mm(
        x_f, z_f, -0.080, alpha_r, twist_t, chord_r,
        half_span=half_span, taper=taper, camber=camber,
    )
    strut_connectivity = _audit_strut_connectivity(
        cad, ctrl_buf,
        [("strut_starboard", stbd_suc, stbd_prs), ("strut_port", port_suc, port_prs)],
        x_f=x_f, z_f=z_f, alpha_r=alpha_r, twist_t=twist_t, chord_r=chord_r, tc=tc,
        half_span=half_span, taper=taper, camber=camber,
    )

    # 1. Multi-solid AP214 NURBS B-Rep STEP
    w = StepAP214Writer(
        label,
        description=f"Laminate @grad Co-Designed Variational B-Spline Hull + Stern Hydrofoil Craft ({label}, mm)",
        product_description="Laminate Differentiable CAD-to-CFD Foiling Marine Craft Assembly",
    )
    sid_hull, dev_hull = add_exact_vbs_hull_solid_step(
        w, ctrl_np_m, cad.uK, cad.vK, cad.nu, cad.nv, name="hull_vbs"
    )
    sid_foil, dev_foil = w.add_blade_solid(foil_suc, foil_prs, "stern_hydrofoil")
    sid_st_s, dev_st_s = w.add_blade_solid(stbd_suc, stbd_prs, "strut_starboard")
    sid_st_p, dev_st_p = w.add_blade_solid(port_suc, port_prs, "strut_port")

    solid_ids = [sid_hull, sid_foil, sid_st_s, sid_st_p]
    max_seam_dev = max(dev_hull, dev_foil, dev_st_s, dev_st_p)
    w.finalize_and_write(solid_ids, step_path)
    step_audit = audit_step_file(step_path)
    step_audit["hull_exact_nurbs_seam_dev_mm"] = dev_hull
    step_audit["max_bspline_seam_dev_mm"] = max_seam_dev
    assert step_audit["n_solids"] == 4
    assert max_seam_dev < 1e-10, f"STEP seam deviation {max_seam_dev} mm exceeds 1e-10 mm"

    # 2. Watertight Binary STL (all 4 closed solids audited individually + combined)
    _, hull_tris_m = cad.build_watertight_tris(ctrl_buf, nu_mesh=81, nv_mesh=33)
    hull_tris_mm = hull_tris_m * 1000.0
    foil_tris_mm = _blade_grids_to_watertight_tris_mm(foil_suc, foil_prs)
    st_s_tris_mm = _blade_grids_to_watertight_tris_mm(stbd_suc, stbd_prs)
    st_p_tris_mm = _blade_grids_to_watertight_tris_mm(port_suc, port_prs)

    stl_solids = [
        _audit_tri_solid_mm(hull_tris_mm, "hull_vbs"),
        _audit_tri_solid_mm(foil_tris_mm, "stern_hydrofoil"),
        _audit_tri_solid_mm(st_s_tris_mm, "strut_starboard"),
        _audit_tri_solid_mm(st_p_tris_mm, "strut_port"),
    ]
    merged_mm = np.concatenate([hull_tris_mm, foil_tris_mm, st_s_tris_mm, st_p_tris_mm], axis=0)
    os.makedirs(os.path.dirname(stl_path), exist_ok=True)
    stl_combined_audit = write_binary_stl_and_audit(merged_mm, stl_path, f"Laminate {label} (mm)")
    assert stl_combined_audit["open_edges"] == 0 and stl_combined_audit["non_manifold_edges"] == 0

    return {
        "step_path": os.path.relpath(step_path, ROOT),
        "stl_path": os.path.relpath(stl_path, ROOT),
        "step_audit": step_audit,
        "strut_connectivity": strut_connectivity,
        "stl_bytes": os.path.getsize(stl_path),
        "stl_total_tris": int(len(merged_mm)),
        "stl_solids": stl_solids,
    }


# ============================================================================
# 4. Independent High-Resolution Forward Metal GPU M6 + M7 Verification
# ============================================================================

def _vbs_tris_to_m6_surface_tris(tris_m: np.ndarray) -> np.ndarray:
    """
    Convert outward-CCW full-hull triangles from `hull_vbs_watertight_tris_f32` into packed
    `(NT, 13)` float32 `HwSurfTri` buffer via `pack_surf_tris` (tagging `z = +F` deck triangles
    with `flag = 1` and wetted hull-skin triangles with `flag = 0`).
    """
    from validate_hullwave_surface import pack_surf_tris

    v0s, v1s, v2s, ns, flags = [], [], [], [], []
    for tri in tris_m:
        a, b, c = tri[0], tri[1], tri[2]
        cr = np.cross(b - a, c - a)
        nlen = float(np.linalg.norm(cr))
        if nlen < 1e-13:
            continue
        is_deck = 1 if (min(a[2], b[2], c[2]) >= 0.098 and cr[2] > 0.0) else 0
        v0s.append(a)
        v1s.append(b)
        v2s.append(c)
        ns.append(cr / nlen)
        flags.append(is_deck)
    return pack_surf_tris(v0s, v1s, v2s, ns, flags)


def _make_tapered_twisted_foil_mesh(
    chord_root: float,
    taper: float,
    half_span: float,
    nc: int,
    ns: int,
    x_f: float,
    z_f: float,
    z_off: float,
    pitch_rad: float,
    alpha_root: float,
    twist_tip: float,
    camber: float,
    cosine_span: bool = True,
    core_eps: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    """
    Build exact 3D tapered, twisted, cambered `NP_WPANEL` array + `te_idx` (`int32[ns]`) + `S_ref`
    matching `hwgFoilBodyPoint` (`lam_hullwave/hullwave_grad_foiling.lay`) under 2-DOF body heave
    `z_off` and pitch `pitch_rad`, expressed in M7 VLM downstream coordinates (`+X_vlm = -X_hw`,
    quarter-chord root at `X_vlm = 0`, `+Z` up).
    """
    from validate_hullwave_vlm import NP_WPANEL

    cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
    x_qc_hw = x_f * cp + z_f * sp
    z_qc_world = z_off - x_f * sp + z_f * cp

    if cosine_span:
        th = np.linspace(0.0, math.pi, ns + 1)
        y_edges = half_span * np.cos(th)  # +half_span -> -half_span (CCW normal = +Z)
    else:
        y_edges = np.linspace(half_span, -half_span, ns + 1)

    s_edges = np.linspace(0.0, 1.0, nc + 1)
    ds_c = np.diff(s_edges)
    s_v = np.zeros(nc + 1, dtype=np.float64)
    s_v[:nc] = s_edges[:nc] + 0.25 * ds_c
    s_v[nc] = 1.0 + 0.25 * ds_c[-1]
    s_c = s_edges[:nc] + 0.75 * ds_c

    def span_law(y_val: float) -> tuple[float, float]:
        eta = y_val / max(half_span, 1e-12)
        a_eta = math.sqrt(eta * eta + 1.0e-4) - 1.0e-2
        c_loc = chord_root * (1.0 - (1.0 - taper) * a_eta)
        alpha_eff = (alpha_root + twist_tip * a_eta) - pitch_rad
        return c_loc, alpha_eff

    def surf_pt(s_frac: float, y_val: float) -> np.ndarray:
        c_loc, alpha_eff = span_law(y_val)
        ca, sa = math.cos(alpha_eff), math.sin(alpha_eff)
        xi = (s_frac - 0.25) * c_loc
        zc = 4.0 * camber * s_frac * (1.0 - s_frac) * c_loc
        xr = xi * ca + zc * sa
        zr = -xi * sa + zc * ca
        return np.array([xr, y_val, z_qc_world + zr], dtype=np.float64)

    def surf_normal(s_frac: float, y_val: float) -> np.ndarray:
        eps_s, eps_y = 1.0e-5, 1.0e-5
        ds_vec = (surf_pt(s_frac + eps_s, y_val) - surf_pt(s_frac - eps_s, y_val)) / (2.0 * eps_s)
        dy_vec = (surf_pt(s_frac, y_val + eps_y) - surf_pt(s_frac, y_val - eps_y)) / (2.0 * eps_y)
        n_raw = np.cross(ds_vec, dy_vec)
        return n_raw / max(float(np.linalg.norm(n_raw)), 1.0e-15)

    nb = nc * ns
    wpanels = np.zeros(nb, dtype=NP_WPANEL)
    te_idx = np.zeros(ns, dtype=np.int32)
    s_ref = 0.0
    for ic in range(nc):
        s0_v = float(s_v[ic])
        s1_v = float(s_v[ic + 1])
        sc_l = float(s_c[ic])
        s_a = float(s_edges[ic])
        s_b = float(s_edges[ic + 1])
        for ispan in range(ns):
            y0, y1 = float(y_edges[ispan]), float(y_edges[ispan + 1])
            ym = 0.5 * (y0 + y1)
            p0 = surf_pt(s0_v, y0)
            p1 = surf_pt(s0_v, y1)
            p2 = surf_pt(s1_v, y1)
            p3 = surf_pt(s1_v, y0)
            xc = surf_pt(sc_l, ym)
            n = surf_normal(sc_l, ym)
            pa0 = surf_pt(s_a, y0)
            pa1 = surf_pt(s_a, y1)
            pa2 = surf_pt(s_b, y1)
            pa3 = surf_pt(s_b, y0)
            area = 0.5 * (
                float(np.linalg.norm(np.cross(pa1 - pa0, pa2 - pa0)))
                + float(np.linalg.norm(np.cross(pa2 - pa0, pa3 - pa0)))
            )
            s_ref += area
            idx = ic * ns + ispan
            wpanels[idx]["p0"] = tuple(p0)
            wpanels[idx]["p1"] = tuple(p1)
            wpanels[idx]["p2"] = tuple(p2)
            wpanels[idx]["p3"] = tuple(p3)
            wpanels[idx]["xc"] = tuple(xc)
            wpanels[idx]["n"] = tuple(n)
            wpanels[idx]["area"] = area
            wpanels[idx]["coreEps"] = core_eps
            wpanels[idx]["upIdx"] = (ic - 1) * ns + ispan if ic > 0 else -1
            wpanels[idx]["isTe"] = 1 if ic == nc - 1 else 0
            wpanels[idx]["spanIdx"] = ispan
            if ic == nc - 1:
                te_idx[ispan] = idx
    return wpanels, te_idx, s_ref, x_qc_hw, z_qc_world


def run_forward_metal_vbs_crosscheck(
    lam_bin: str,
    build_dir: str,
    cad: VariationalHullCadEngine,
    theta_base: np.ndarray,
    theta_opt: np.ndarray,
    U: float,
    mass: float,
    awp: float,
    il: float,
    half_span: float = 0.15,
    taper: float = 0.80,
    camber: float = 0.020,
    nu_visc: float = 1.09e-6,
) -> dict:
    """
    Independently cross-check Baseline vs `@grad`-Optimized variational B-spline hulls in
    unmodified forward Apple Silicon Metal GPU M6 `MetalSurfaceSteadySolver` (3-pt Gauss
    harmonic WLS on fine `0.010 m` direct Newton B-spline `SDFBrick` + `hull_vbs_watertight_tris_f32`
    surface mesh) in joint 2-DOF sinkage/trim equilibrium with M7 `VlmKernelLib`
    (`lam_hullwave/hullwave_vlm.lay`, 3D tapered/twisted/cambered stern foil in M6 stern-wave
    orbital inflow + free-surface image BC).
    """
    from validate_hullwave_foiling_efd import foil_profile_cd0
    from validate_hullwave_surface import (
        MetalSurfaceSteadySolver,
        build_metal_surface_lib,
        build_wigley_grid_face_aligned,
    )
    from validate_hullwave_vlm import NP_VEC3, VlmKernelLib, make_long_steady_wake

    print("\n" + "=" * 82)
    print("GATE 4: INDEPENDENT HIGH-RES FORWARD METAL GPU M6 (WLS) + M7 (VLM) CROSS-CHECK")
    print("=" * 82)

    metal_lib = build_metal_surface_lib(lam_bin, build_dir)
    x_m, y_m, sig_m, h_m = build_wigley_grid_face_aligned(0.04)
    nu_m = relaxation_coeff(x_m, y_m, nu_max=4.0, xmin=1.2, xmax=1.2, ymin=1.2, ymax=1.2)

    tgt_b0, _ = cad.eval_targets_and_jac(theta_base[:3])
    ctrl_b0, _ = cad.solve_controls_from_targets(tgt_b0)
    fine_baker = DirectVbsTwoLevelBrickBaker(cad, ctrl_b0, fine_spacing=0.010, band=0.080)

    def eval_forward(label: str, th: np.ndarray, vlm_lib: VlmKernelLib) -> dict:
        tgt, _ = cad.eval_targets_and_jac(th[:3])
        ctrl_buf, _ = cad.solve_controls_from_targets(tgt)
        br, _, _ = fine_baker.bake_brick(ctrl_buf)
        _, tris_full = cad.build_watertight_tris(ctrl_buf, nu_mesh=81, nv_mesh=33)
        tris_skin = _vbs_tris_to_m6_surface_tris(tris_full)

        x_f, z_f, alpha_r, twist_t, chord_r, tc = [float(v) for v in th[3:]]
        sol = MetalSurfaceSteadySolver(
            metal_lib, x_m, y_m, sig_m, h_m, nu_m, br, tris_skin,
            U=U, xG0=(0.0, 0.0, 0.0), pivot=(0.0, 0.0, 0.0), use_surface_forces=True,
        )
        try:
            NF = sol.NF
            L_th = math.sqrt(il / awp)
            rho_g = RHO * GRAV
            z_0 = np.zeros(NF, dtype=np.float64)
            dz, dth = 0.002, 0.002
            _, _, _, _, f_zp = sol.eval_and_precond(z_0, z_0, z_off=+dz, pitch_rad=0.0, do_forces=True, do_precond=False)
            _, _, _, _, f_zm = sol.eval_and_precond(z_0, z_0, z_off=-dz, pitch_rad=0.0, do_forces=True, do_precond=False)
            _, _, _, _, f_tp = sol.eval_and_precond(z_0, z_0, z_off=0.0, pitch_rad=+dth, do_forces=True, do_precond=False)
            _, _, _, _, f_tm = sol.eval_and_precond(z_0, z_0, z_off=0.0, pitch_rad=-dth, do_forces=True, do_precond=False)
            C_mat = np.array([
                [-(f_zp[2] - f_zm[2]) / (2 * dz), -(f_tp[2] - f_tm[2]) / (2 * dth)],
                [-(f_zp[4] - f_zm[4]) / (2 * dz), -(f_tp[4] - f_tm[4]) / (2 * dth)],
            ], dtype=np.float64)
            c_mean = 0.5 * (1.0 + taper) * chord_r
            span = 2.0 * half_span
            q_est = 0.5 * RHO * U * U * (span * c_mean)
            C_mat[0, 1] += q_est * 3.5
            C_mat[1, 1] += q_est * 3.5 * abs(x_f)
            Dr = np.array([1.0 / (rho_g * math.sqrt(awp)), 1.0 / (rho_g * math.sqrt(il))], dtype=np.float64)
            Du = np.array([1.0, L_th], dtype=np.float64)
            C_inv = np.linalg.inv(-(Dr[:, None] * C_mat / Du[None, :]))
            sol.reset_warm()

            weights = np.concatenate([sol.sW.ravel(), sol.sW.ravel(), np.full(2, math.sqrt(awp))])
            u = np.zeros(2 * NF + 2, dtype=np.float64)
            k_wave = GRAV / (U * U)
            last_parts: dict[str, float] = {}

            def eval_step(u_vec: np.ndarray, freeze_mask: bool):
                eta = u_vec[:NF]
                phiS = u_vec[NF : 2 * NF] * U
                z_off = float(u_vec[2 * NF])
                pitch = float(u_vec[2 * NF + 1] / L_th)
                re, rp, de, dp, frc = sol.eval_and_precond(
                    eta, phiS, z_off=z_off, pitch_rad=pitch,
                    do_forces=True, do_precond=True, freeze_wp_mask=freeze_mask,
                )
                rw_h = -float(frc[0])
                wp, te_idx, s_ref, x_qc_hw, z_world = _make_tapered_twisted_foil_mesh(
                    chord_root=chord_r, taper=taper, half_span=half_span, nc=4, ns=14,
                    x_f=x_f, z_f=z_f, z_off=z_off, pitch_rad=pitch,
                    alpha_root=alpha_r, twist_tip=twist_t, camber=camber, cosine_span=True,
                )
                nb = len(wp)
                wake = make_long_steady_wake(wp, te_idx, length=30.0 * c_mean)
                eta_2d = eta.reshape(sol.Nx, sol.Ny)
                u_ext = np.zeros(nb, dtype=NP_VEC3)
                eta_s = []
                for pi in range(nb):
                    xp_hw = x_qc_hw - float(wp[pi]["xc"]["x"])
                    # M6 solves on the symmetric starboard half-domain `y_m >= 0`, so mirror `|y|` on port panels.
                    yp = abs(float(wp[pi]["xc"]["y"]))
                    zp = float(wp[pi]["xc"]["z"])
                    ix_p = int(np.clip(np.searchsorted(x_m, xp_hw) - 1, 1, len(x_m) - 3))
                    iy_p = int(np.clip(np.searchsorted(y_m, yp) - 1, 0, len(y_m) - 2))
                    ty = np.clip((yp - y_m[iy_p]) / max(y_m[iy_p + 1] - y_m[iy_p], 1e-12), 0.0, 1.0)
                    e_xm = (1.0 - ty) * eta_2d[ix_p - 1, iy_p] + ty * eta_2d[ix_p - 1, iy_p + 1]
                    e_x0 = (1.0 - ty) * eta_2d[ix_p, iy_p] + ty * eta_2d[ix_p, iy_p + 1]
                    e_xp = (1.0 - ty) * eta_2d[ix_p + 1, iy_p] + ty * eta_2d[ix_p + 1, iy_p + 1]
                    deta_dx = (e_xp - e_xm) / max(x_m[ix_p + 1] - x_m[ix_p - 1], 1e-9)
                    att = math.exp(k_wave * min(0.0, zp - e_x0))
                    u_ext[pi]["x"] = U * (1.0 - float(np.clip(k_wave * e_x0 * att, -0.20, 0.20)))
                    u_ext[pi]["y"] = 0.0
                    u_ext[pi]["z"] = float(np.clip(-U * deta_dx * att, -0.25 * U, 0.25 * U))
                    eta_s.append(e_x0)
                z_img = float(np.mean(eta_s))
                if z_world > z_img - 0.35 * c_mean:
                    z_img = z_world + 0.35 * c_mean
                z3 = (0.0, 0.0, 0.0)
                gam = np.zeros(nb, dtype=np.float64)
                for _ in range(10):
                    gn = vlm_lib.solve_gamma(wp, wake, u_ext, z3, z3, z3, image_mode=1, z_img=z_img)
                    wake["gamma"] = gn[te_idx]
                    if np.max(np.abs(gn - gam)) < 1e-10:
                        gam = gn
                        break
                    gam = gn
                _, _, f_circ, _ = vlm_lib.forces(wp, gam, np.zeros(nb), wake, u_ext, z3, z3, z3, RHO, image_mode=1, z_img=z_img)
                q_s = 0.5 * RHO * U * U * s_ref
                cl_f = float(f_circ[2]) / max(q_s, 1e-12)
                d0_f = q_s * foil_profile_cd0(U * c_mean / nu_visc, tc, cl_f)
                di_f = float(f_circ[0])
                fz_f = float(f_circ[2])
                my_f = z_world * (-(di_f + d0_f)) - x_qc_hw * fz_f

                rb = np.array([
                    (frc[2] + fz_f - mass * GRAV) / (rho_g * math.sqrt(awp)),
                    (frc[4] + my_f) / (rho_g * math.sqrt(il)),
                ], dtype=np.float64)
                r = np.concatenate([re, rp, rb])
                f = -np.concatenate([de, dp, C_inv @ rb])
                last_parts["rw_h"] = rw_h
                last_parts["di_f"] = di_f
                last_parts["d0_f"] = d0_f
                last_parts["fz_h"] = float(frc[2])
                last_parts["fz_f"] = fz_f
                last_parts["z_mm"] = z_off * 1e3
                last_parts["trim_deg"] = math.degrees(pitch)
                return r, f

            r, f = eval_step(u, freeze_mask=False)
            rms0 = float(np.linalg.norm(r)) / math.sqrt(sol.area)
            best = (rms0, u.copy(), 0)
            X_h, F_h = [], []
            xp, fp = u.copy(), f.copy()
            beta = 0.60
            fresh = True
            n_iters = 0
            for it_a in range(1, 27):
                n_iters = it_a
                if fresh:
                    un = u + beta * f
                    fresh = False
                else:
                    X_h.append(u - xp); F_h.append(f - fp)
                    if len(X_h) > 7:
                        X_h.pop(0); F_h.pop(0)
                    m = len(X_h)
                    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                        Fm = np.column_stack(F_h) * weights[:, None]
                        fw = f * weights
                        Gm = Fm.T @ Fm
                        Gm[np.arange(m), np.arange(m)] += 1e-10 * max(float(np.trace(Gm)) / m, 1e-30)
                        gam_a = np.linalg.solve(Gm, Fm.T @ fw)
                        un = u + beta * f - (np.column_stack(X_h) + beta * np.column_stack(F_h)) @ gam_a
                xp, fp = u.copy(), f.copy()
                u = un
                r, f = eval_step(u, freeze_mask=True)
                rms = float(np.linalg.norm(r)) / math.sqrt(sol.area)
                if rms < best[0]:
                    best = (rms, u.copy(), it_a)
                if rms <= 3e-5 or rms <= 3e-3 * rms0:
                    break
            assert best[0] <= 5e-4 or best[0] <= 2e-2 * rms0, (
                f"Gate 4 forward M6+M7 Anderson failed to converge for {label}: "
                f"rms_final={best[0]:.3e} (rms_init={rms0:.3e}, iters={n_iters})"
            )
            eval_step(best[1], freeze_mask=True)
            rt = last_parts["rw_h"] + last_parts["di_f"] + last_parts["d0_f"]
            print(
                f"  [{label:10s}] R_tot = {rt:6.3f} N "
                f"(Rw_hull={last_parts['rw_h']:6.3f}, Di_foil={last_parts['di_f']:+6.3f}, D0_foil={last_parts['d0_f']:5.3f}) | "
                f"Fz_h={last_parts['fz_h']:6.2f}N, Fz_f={last_parts['fz_f']:+6.2f}N | "
                f"sink={last_parts['z_mm']:+5.2f}mm, trim={last_parts['trim_deg']:+6.3f}deg | "
                f"rms={best[0]:.2e} ({n_iters}it)"
            )
            return {
                "R_total_N": rt,
                **last_parts,
                "anderson_iters": int(n_iters),
                "rms_init": float(rms0),
                "rms_final": float(best[0]),
            }
        finally:
            sol.close()

    with tempfile.TemporaryDirectory(prefix="e2e_cad_foiling_vlm_") as td:
        vlm_lib = VlmKernelLib(lam_bin, td)
        res_base = eval_forward("Baseline", theta_base, vlm_lib)
        res_opt = eval_forward("Optimized", theta_opt, vlm_lib)

    pct_fwd = (res_opt["R_total_N"] - res_base["R_total_N"]) / max(abs(res_base["R_total_N"]), 1e-12) * 100.0
    print(
        f"  -> Independent Forward Metal GPU M6+M7 Confirmation: "
        f"R_tot = {res_base['R_total_N']:.3f} -> {res_opt['R_total_N']:.3f} N ({pct_fwd:+.2f}%)"
    )
    assert res_opt["R_total_N"] < 0.88 * res_base["R_total_N"], (
        f"Expected independent forward Metal M6+M7 drag reduction > 12%, got {pct_fwd:+.2f}%"
    )
    return {"baseline": res_base, "optimized": res_opt, "reduction_pct": -pct_fwd}


# ============================================================================
# 5. Main End-to-End CAD -> `@grad` 2-DOF Foiling Co-Design -> AP214 STEP Driver
# ============================================================================

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--maxiter", type=int, default=14, help="Maximum L-BFGS iterations")
    ap.add_argument(
        "--build-dir",
        default=None,
        help="Per-user Metal C/ObjC build cache directory (default: lam_cache.user_work_dir('hw_e2e_cad_foiling_metal'))",
    )
    ap.add_argument("--no-metal-check", action="store_true", help="Skip forward Metal GPU M6+M7 cross-check")
    ap.add_argument("--only-metal-from-json", default=None, help="Run only Gate 4 Metal GPU check from saved JSON")
    ap.add_argument(
        "--cad-out-dir",
        default=os.path.join(ROOT, "validation", "cad"),
        help="Output directory for exported AP214 STEP and watertight binary STL assemblies",
    )
    ap.add_argument(
        "--json-out",
        default=os.path.join(ROOT, "validation", "results", "e2e_cad_foiling_codesign_step.json"),
    )
    args = ap.parse_args()

    lam_bin = find_lam_bin(ROOT)
    build_dir = args.build_dir or user_work_dir("hw_e2e_cad_foiling_metal")
    foiling_lay = os.path.join(ROOT, "lam_hullwave", "hullwave_grad_foiling.lay")
    grad_2dof_lay = os.path.join(ROOT, "lam_hullwave", "hullwave_grad_2dof.lay")

    if args.only_metal_from_json:
        with open(args.only_metal_from_json, encoding="utf-8") as f:
            saved = json.load(f)
        names = [
            "cad_prism_m", "cad_lcb_m", "cad_rocker_m",
            "foil_x_m", "foil_z_m", "foil_alpha_rad", "foil_twist_rad", "foil_chord_m", "foil_tc",
        ]
        th_base = np.array([saved["theta_baseline"][k] for k in names], dtype=np.float64)
        th_opt = np.array([saved["theta_optimized"][k] for k in names], dtype=np.float64)
        awp_w = 2.0 * 0.10 * (4.0 / 3.0)
        il_w = 2.0 * 0.10 * (2.0 / 3.0 - 2.0 / 5.0)
        with tempfile.TemporaryDirectory(prefix="e2e_cad_metal_only_") as wd_m:
            cad_m = VariationalHullCadEngine(lam_bin, wd_m, L=2.0, B0=0.20, T0=0.125, F0=0.10, nu=9, nv=6)
            metal_summary = run_forward_metal_vbs_crosscheck(
                lam_bin, build_dir, cad_m, th_base, th_opt,
                U=float(saved["U_m_s"]), mass=float(saved["mass_kg"]), awp=awp_w, il=il_w,
            )
        saved["forward_metal_crosscheck"] = metal_summary
        out_p = args.json_out or args.only_metal_from_json
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(saved, f, indent=2)
            f.write("\n")
        print(f"\nUpdated {os.path.relpath(out_p, ROOT)} with Gate 4 forward Metal GPU M6+M7 cross-check!")
        return 0

    print("=" * 82)
    print("END-TO-END DIFFERENTIABLE HULL CAD -> 2-DOF VLM CO-DESIGN -> AP214 NURBS STEP")
    print("=" * 82)

    with tempfile.TemporaryDirectory(prefix="e2e_cad_foiling_") as wd:
        t_init0 = time.perf_counter()
        cad = VariationalHullCadEngine(lam_bin, wd, L=2.0, B0=0.20, T0=0.125, F0=0.10, nu=9, nv=6)
        tgt_0, _ = cad.eval_targets_and_jac(np.zeros(3, dtype=np.float64))
        ctrl_0_buf, ctrl_0_np = cad.solve_controls_from_targets(tgt_0)
        vol_0_m3 = cad.submerged_volume_m3(ctrl_0_buf)

        baker = DirectVbsTwoLevelBrickBaker(cad, ctrl_0_buf, fine_spacing=0.015, band=0.080)
        brick_0, _, _ = baker.bake_brick(ctrl_0_buf)
        P_len = len(brick_0["pool_f64"])
        C_len = len(brick_0["coarse_f64"])
        S_len = len(brick_0["slots"])
        print(
            f"  Variational B-Spline Hull CAD (`hull_cad.lay`): nu={cad.nu}x{cad.nv}={cad.N} controls, "
            f"NC={cad.NC} curve constraints, V_sub={vol_0_m3*1e3:.3f} L (analytic V0={cad.V0*1e3:.3f} L)"
        )
        print(
            f"  Direct Newton Two-Level SDFBrick (`hull_vbs_sdf_bake_f64`): "
            f"active_blocks={len(baker.active_blocks)}/{S_len} ({baker.np_fine_u:,} unique fine pts + "
            f"{baker.np_coarse:,} coarse pts) initialized in {time.perf_counter()-t_init0:.2f}s"
        )

        # Setup 3D stretched free-surface tank + 2x6 = 12-panel stern Hull-Vane VLM lattice
        x_w, y_w, sig_w = _make_face_aligned_wigley_grid(0.0625, 0.050, 9)
        Nx, Ny, Nz = len(x_w), len(y_w), len(sig_w)
        N, NF = Nx * Ny * Nz, Nx * Ny
        h_w = 0.80
        fn = 0.32
        U = fn * math.sqrt(GRAV * 2.0)
        nu_w = relaxation_coeff(x_w, y_w, nu_max=4.0, xmin=1.2, xmax=1.2, ymin=0.6, ymax=0.6)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            wx1, wx4, wy1, wy4, wsig, A, k_inv, Vy, Vyinv, nu_m, sW = build_kelvin_for_shift3d(
                x_w, y_w, sig_w, h_w, nu_w, U, upwind=1.0, grav=GRAV,
            )
        gc_w = pack_hwg_grid_cells(x_w, y_w, sig_w, h_w, eps_scale=0.25)
        fc_w = pack_hwg_fs_cells(x_w, y_w, sW, nu_w, wx1, wx4, wy1, wy4)

        awp_w = 2.0 * 0.10 * (4.0 / 3.0)
        mass_w = RHO * vol_0_m3
        il_w = 2.0 * 0.10 * (2.0 / 3.0 - 2.0 / 5.0)

        foil_ref, foil_topo = build_foil_ref_lattice(nc=2, ns=6, cosine_span=True)
        NB = len(foil_ref)
        half_span = 0.15
        dihedral = 0.0
        camber = 0.020
        taper = 0.80
        nu_visc = 1.09e-6
        nu_visc_cst = 1.09
        wake_len = 5.0
        cg = (0.0, 0.0, 0.0)

        runner = KernelRunner(lam_bin, foiling_lay, os.path.join(wd, "foil_c"), dtype="f64", backend="c")
        runner_bare = KernelRunner(lam_bin, grad_2dof_lay, os.path.join(wd, "bare_c"), dtype="f64", backend="c")

        bare_arrs = [
            gc_w, fc_w, np.zeros((NF, 2), dtype=np.float64), np.array([0.0, 0.0]), x_w,
            np.array(wsig), A.ravel(), k_inv.ravel(), Vy.ravel(), Vyinv.ravel(), nu_m,
            np.array([h_w]), np.array([RHO]), np.array([GRAV]), np.array([U]),
            np.array([1.0]), np.array([0.65]),
            np.array([mass_w]), np.array([awp_w]), np.array([il_w]),
            np.array([Nx, Ny, Nz]), np.array([1e-9]), np.array([20000]),
            np.array([1e-8]), np.array([90]),
            np.array([0.0]), np.array([0.0]),
            brick_0["pool_f64"], brick_0["slots"], brick_0["coarse_f64"], pack_brick_meta(brick_0, cg),
        ]
        bare_dims = dict(
            N=N, NX=Nx, NY=Ny, NF=NF, NX2=Nx * Nx, NY2=Ny * Ny, NXXY=Ny * Nx * Nx,
            P=P_len, S=S_len, C=C_len,
        )
        r_bare_out, _, _, flt_bare = runner_bare.run("hw_grad_steady_2dof_wave_drag_f64", bare_arrs, bare_dims)
        assert flt_bare == 0
        r_bare = float(r_bare_out[0])
        print(f"  Bare un-foiled 2-DOF VBS Cruiser wave drag at Fn={fn:.2f} (U={U:.3f} m/s): R_w,bare = {r_bare:.4f} N")

        steady_dims = dict(
            N=N, NX=Nx, NY=Ny, NF=NF,
            NX2=Nx * Nx, NY2=Ny * Ny, NXXY=Ny * Nx * Nx,
            NB=NB, P=P_len, S=S_len, C=C_len,
        )
        off_fpos = 29 * N + 24 * NF + 2 * NF + 2 + NB + Nx + 6 * NB
        expected_vjp_len = (
            off_fpos + 11 + 2 + 5 + (Nx * Nx) + (Ny * Nx * Nx) + 2 * (Ny * Ny) + Ny + 13 + P_len + C_len + 13 + 11
        )

        def build_cad_and_pack(theta: np.ndarray, pcg_tol: float = 1e-9, conv_tol: float = 1e-8):
            t_b0 = time.perf_counter()
            tgt, jac_t = cad.eval_targets_and_jac(theta[:3])
            ctrl_buf, ctrl_np = cad.solve_controls_from_targets(tgt)
            br, hits_f, hits_c = baker.bake_brick(ctrl_buf)
            cad_bake_ms = (time.perf_counter() - t_b0) * 1e3

            x_f, z_f, alpha_r, twist_t, chord_r, tc = [float(v) for v in theta[3:]]
            f_pos = np.array([x_f, 0.0, z_f], dtype=np.float64)
            f_ang = np.array([alpha_r, twist_t, dihedral], dtype=np.float64)
            f_geom = np.array([chord_r, taper * chord_r, half_span], dtype=np.float64)
            f_sec = np.array([camber, tc], dtype=np.float64)
            arrs = [
                gc_w, fc_w,
                np.zeros((NF, 2), dtype=np.float64), np.array([0.0, 0.0]), np.zeros(NB, dtype=np.float64), x_w,
                foil_ref, foil_topo, f_pos, f_ang, f_geom, f_sec,
                np.array([nu_visc_cst]), np.array([wake_len]),
                np.array(wsig), A.ravel(), k_inv.ravel(), Vy.ravel(), Vyinv.ravel(), nu_m,
                np.array([h_w]), np.array([RHO]), np.array([GRAV]), np.array([U]),
                np.array([1.0]), np.array([0.60]),
                np.array([mass_w]), np.array([awp_w]), np.array([il_w]),
                np.array([Nx, Ny, Nz]), np.array([pcg_tol]), np.array([20000]),
                np.array([conv_tol]), np.array([180]),
                np.array([0.0]), np.array([0.0]),
                br["pool_f64"], br["slots"], br["coarse_f64"], pack_brick_meta(br, cg),
            ]
            return arrs, tgt, jac_t, ctrl_buf, ctrl_np, hits_f, hits_c, cad_bake_ms

        def eval_primal(theta: np.ndarray, pcg_tol: float = 1e-9, conv_tol: float = 1e-8) -> float:
            arrs, *_ = build_cad_and_pack(theta, pcg_tol=pcg_tol, conv_tol=conv_tol)
            out, _, _, flt = runner.run("hw_grad_steady_2dof_foiling_drag_f64", arrs, steady_dims)
            assert flt == 0, f"Primal faulted flt=0x{flt:x} at theta={theta}"
            return float(out[0])

        def eval_diag(theta: np.ndarray, pcg_tol: float = 1e-9, conv_tol: float = 1e-8) -> tuple[np.ndarray, float]:
            arrs, _, _, ctrl_buf, *_ = build_cad_and_pack(theta, pcg_tol=pcg_tol, conv_tol=conv_tol)
            out, _, _, flt = runner.run("hw_foiling_steady_2dof_diag_f64", arrs, steady_dims)
            assert flt == 0, f"Diag faulted flt=0x{flt:x} at theta={theta}"
            # Note: `hw_foiling_steady_2dof_diag_f64` returns `(diag8, bestU, bestAtt, bestG)` -> first 8 floats are diag8!
            return out[:8], cad.submerged_volume_m3(ctrl_buf)

        def eval_val_and_grad(theta: np.ndarray, pcg_tol: float = 1e-10, conv_tol: float = 1e-9):
            arrs, tgt, jac_t, _, _, hits_f, hits_c, cad_ms = build_cad_and_pack(theta, pcg_tol=pcg_tol, conv_tol=conv_tol)
            j_out, p_ms, _, flt_p = runner.run("hw_grad_steady_2dof_foiling_drag_f64", arrs, steady_dims)
            v_out, v_ms, _, flt_v = runner.run("hw_grad_steady_2dof_foiling_drag_f64.vjp", arrs + [np.array([1.0])], steady_dims)
            assert flt_p == 0 and flt_v == 0, f"Faulted primal=0x{flt_p:x} vjp=0x{flt_v:x}"
            assert len(v_out) == expected_vjp_len, f"Unexpected VJP length {len(v_out)} != {expected_vjp_len}"

            # 1. Foil partials directly from `hw_grad_steady_2dof_foiling_drag_f64.vjp`
            d_fpos = v_out[off_fpos : off_fpos + 3]
            d_fang = v_out[off_fpos + 3 : off_fpos + 6]
            d_fgeom = v_out[off_fpos + 6 : off_fpos + 9]
            d_fsec = v_out[off_fpos + 9 : off_fpos + 11]

            # 2. Hull CAD partials via 4-kernel cross-package reverse chain:
            #    `(d_pool, d_coarse) -> M^T -> hull_vbs_sdf_pullback_f64 -> hull_vbs_solve_f64.vjp -> dT/dTheta`
            t_pb0 = time.perf_counter()
            d_coarse = v_out[-(11 + 13 + C_len) : -(11 + 13)]
            d_pool = v_out[-(11 + 13 + C_len + P_len) : -(11 + 13 + C_len)]
            d_ctrl = baker.pullback_to_controls(d_pool, d_coarse, hits_f, hits_c)
            d_tgt = cad.solve_controls_vjp(tgt, d_ctrl)
            g_hull = np.array([float(np.sum(d_tgt * jac_t[k])) for k in range(3)], dtype=np.float64)
            pb_ms = (time.perf_counter() - t_pb0) * 1e3

            g_foil = np.array([
                float(d_fpos[0]),
                float(d_fpos[2]),
                float(d_fang[0]),
                float(d_fang[1]),
                float(d_fgeom[0] + taper * d_fgeom[1]),
                float(d_fsec[1]),
            ], dtype=np.float64)
            return float(j_out[0]), np.concatenate([g_hull, g_foil]), cad_ms, p_ms, v_ms, pb_ms

        names = [
            "cad_prism_m", "cad_lcb_m", "cad_rocker_m",
            "foil_x_m", "foil_z_m", "foil_alpha_rad", "foil_twist_rad", "foil_chord_m", "foil_tc",
        ]
        theta0 = np.array([
            0.000,                  # cad_prism_m [m]
            0.000,                  # cad_lcb_m [m]
            0.000,                  # cad_rocker_m [m]
            -1.08,                  # foil_x_m [m] (aft of stern post x = -1.00 m)
            -0.14,                  # foil_z_m [m]
            math.radians(5.2),      # foil_alpha_rad [rad]
            math.radians(1.2),      # foil_twist_rad [rad]
            0.100,                  # foil_chord_m [m]
            0.155,                  # foil_tc [-]
        ], dtype=np.float64)
        bounds = [
            (-0.025, +0.025),                        # cad_prism_m [m]
            (-0.025, +0.025),                        # cad_lcb_m [m]
            (-0.020, +0.020),                        # cad_rocker_m [m]
            (-1.28, -1.03),                          # foil_x_m [m]
            (-0.22, -0.09),                          # foil_z_m [m]
            (math.radians(-2.5), math.radians(6.0)), # foil_alpha_rad [rad]
            (math.radians(-3.5), math.radians(2.5)), # foil_twist_rad [rad]
            (0.048, 0.105),                          # foil_chord_m [m]
            (0.085, 0.160),                          # foil_tc [-]
        ]

        # ---------------------------------------------------------------------
        # GATE 1: 4-Kernel Cross-Package `@grad` + Envelope VJP vs Full-Rebake Central FD
        # ---------------------------------------------------------------------
        print("\n" + "-" * 82)
        print("GATE 1: 4-KERNEL CROSS-PACKAGE AD + ENVELOPE VJP vs FULL-REBAKE CENTRAL FD (9 PARAMS)")
        print("-" * 82)
        val0, g_ad0, cad0_ms, p0_ms, v0_ms, pb0_ms = eval_val_and_grad(theta0, pcg_tol=1e-11, conv_tol=1e-10)
        print(
            f"  Baseline J = {val0:.6f} N | CAD+NewtonSDF = {cad0_ms:.1f} ms | "
            f"CFD Primal = {p0_ms:.1f} ms | CFD VJP = {v0_ms:.1f} ms | SDF+CAD Pullback = {pb0_ms:.1f} ms"
        )

        eps_fd = 2.0e-5
        max_rel_fd = 0.0
        g_fd_vec = np.zeros(len(names), dtype=np.float64)
        fd_table = []
        for k, nm in enumerate(names):
            tp = theta0.copy(); tp[k] += eps_fd
            tm = theta0.copy(); tm[k] -= eps_fd
            vp = eval_primal(tp, pcg_tol=1e-11, conv_tol=1e-10)
            vm = eval_primal(tm, pcg_tol=1e-11, conv_tol=1e-10)
            g_fd = (vp - vm) / (2.0 * eps_fd)
            g_fd_vec[k] = g_fd
            rel = abs(g_ad0[k] - g_fd) / max(abs(g_fd), abs(g_ad0[k]), 1e-8)
            max_rel_fd = max(max_rel_fd, rel)
            print(f"  dJ/d({nm:15s}): AD = {g_ad0[k]:+13.6e} | FD = {g_fd:+13.6e} | rel_err = {rel:.2e}")
            fd_table.append({"param": nm, "grad_ad": float(g_ad0[k]), "grad_fd": float(g_fd), "rel_err": float(rel)})

        cos_sim = float(np.dot(g_ad0, g_fd_vec) / (np.linalg.norm(g_ad0) * np.linalg.norm(g_fd_vec)))
        print(f"  -> PASS 9-parameter CAD->SDF->CFD VJP parity: max_rel = {max_rel_fd:.2e} (< 1e-3), cos_sim = {cos_sim:.9f}")
        assert max_rel_fd < 1e-3, f"Cross-package CAD->CFD VJP max_rel {max_rel_fd:.2e} exceeds 1e-3 gate!"
        assert cos_sim > 0.999999, f"Gradient cosine similarity {cos_sim:.9f} <= 0.999999!"

        # ---------------------------------------------------------------------
        # GATE 2: Constant-Displacement Joint L-BFGS Hull-CAD + Stern-Foil Co-Design
        # ---------------------------------------------------------------------
        print("\n" + "-" * 82)
        print("GATE 2: CONSTANT-DISPLACEMENT JOINT L-BFGS HULL-CAD + STERN-FOIL CO-OPTIMIZATION")
        print("-" * 82)
        diag0, vol_init = eval_diag(theta0)
        history = []

        scales = np.array([0.018, 0.018, 0.015, 0.15, 0.06, 0.05, 0.05, 0.04, 0.04], dtype=np.float64)
        x0_s = theta0 / scales
        bounds_s = [(lo / s, hi / s) for (lo, hi), s in zip(bounds, scales)]
        t_opt0 = time.perf_counter()

        def obj_scaled(x_s: np.ndarray) -> tuple[float, np.ndarray]:
            th_cur = x_s * scales
            val, grad_th, _, _, _, _ = eval_val_and_grad(th_cur, pcg_tol=1e-9, conv_tol=1e-8)
            return val, grad_th * scales

        def cb_scaled(x_s: np.ndarray):
            th_cur = x_s * scales
            d, v_sub = eval_diag(th_cur)
            it = len(history) + 1
            vol_drift_pct = (v_sub - vol_init) / vol_init * 100.0
            history.append({
                "iter": it,
                "R_total_N": float(d[0]),
                "R_wave_hull_N": float(d[1]),
                "D_circ_foil_N": float(d[2]),
                "D_prof_foil_N": float(d[3]),
                "Fz_hull_N": float(d[4]),
                "Fz_foil_N": float(d[5]),
                "sink_mm": float(d[6] * 1e3),
                "trim_deg": float(math.degrees(d[7])),
                "V_sub_liters": float(v_sub * 1e3),
                "V_drift_pct": float(vol_drift_pct),
                "params": [float(v) for v in th_cur],
            })
            print(
                f"  Iter {it:2d}: R_tot={d[0]:6.4f}N (Rw={d[1]:6.4f}, Di={d[2]:+7.4f}, D0={d[3]:6.4f}) | "
                f"Fz_f={d[5]:+6.2f}N, z={d[6]*1e3:+5.2f}mm, tr={math.degrees(d[7]):+6.3f}d | "
                f"dV={vol_drift_pct:+.2f}% | cad=({th_cur[0]*1e3:+5.1f},{th_cur[1]*1e3:+5.1f},{th_cur[2]*1e3:+5.1f})mm, "
                f"aoa={math.degrees(th_cur[5]):+.2f}d, ch={th_cur[7]:.3f}, tc={th_cur[8]:.3f}"
            )

        print(
            f"  Iter  0: R_tot={diag0[0]:6.4f}N (Rw={diag0[1]:6.4f}, Di={diag0[2]:+7.4f}, D0={diag0[3]:6.4f}) | "
            f"Fz_f={diag0[5]:+6.2f}N, z={diag0[6]*1e3:+5.2f}mm, tr={math.degrees(diag0[7]):+6.3f}d | "
            f"dV=+0.00% | cad=({theta0[0]*1e3:+5.1f},{theta0[1]*1e3:+5.1f},{theta0[2]*1e3:+5.1f})mm, "
            f"aoa={math.degrees(theta0[5]):+.2f}d, ch={theta0[7]:.3f}, tc={theta0[8]:.3f}"
        )

        res = lbfgs_box_minimize(
            obj_scaled, x0_s, bounds=bounds_s, callback=cb_scaled, maxiter=args.maxiter, gtol=1e-6,
        )
        opt_wall_s = time.perf_counter() - t_opt0
        theta_opt = res.x * scales
        diag_opt, vol_opt = eval_diag(theta_opt)

        r0_tot = float(diag0[0])
        r_opt_tot = float(diag_opt[0])
        red_vs_base_pct = (r0_tot - r_opt_tot) / max(abs(r0_tot), 1e-12) * 100.0
        red_vs_bare_pct = (r_bare - r_opt_tot) / max(abs(r_bare), 1e-12) * 100.0
        vol_drift_final_pct = (vol_opt - vol_init) / vol_init * 100.0

        print("\n  End-to-End CAD + 2-DOF VLM Co-Design Summary:")
        print(f"    Bare Un-Foiled VBS Hull    : R_w     = {r_bare:7.4f} N | V_sub = {vol_init*1e3:.3f} L")
        print(f"    Baseline CAD Hull + Foil   : R_total = {r0_tot:7.4f} N (Rw={diag0[1]:.4f}, Di={diag0[2]:+.4f}, D0={diag0[3]:.4f})")
        print(f"    Optimized CAD Hull + Foil  : R_total = {r_opt_tot:7.4f} N (Rw={diag_opt[1]:.4f}, Di={diag_opt[2]:+.4f}, D0={diag_opt[3]:.4f})")
        print(f"    Archimedes Volume Drift    : {vol_init*1e3:.4f} L -> {vol_opt*1e3:.4f} L ({vol_drift_final_pct:+.3f}%)")
        print(
            f"    Total Resistance Reduction : -{red_vs_base_pct:.2f}% vs baseline foil-craft "
            f"(-{red_vs_bare_pct:.2f}% vs bare hull) in {res.nit} L-BFGS iters ({opt_wall_s:.1f}s)"
        )
        assert red_vs_base_pct >= 18.0, f"Expected >= 18% total drag reduction, got {red_vs_base_pct:.2f}%"
        assert abs(vol_drift_final_pct) < 0.50, f"Submerged displacement volume drift {vol_drift_final_pct:+.3f}% >= 0.50%!"

        # ---------------------------------------------------------------------
        # GATE 3: 4-Solid ISO 10303-21 AP214 NURBS STEP & Watertight STL Export
        # ---------------------------------------------------------------------
        print("\n" + "-" * 82)
        print("GATE 3: 4-SOLID ISO 10303-21 AP214 NURBS B-REP STEP & WATERTIGHT STL EXPORT + AUDIT")
        print("-" * 82)
        cad_dir = args.cad_out_dir
        tgt_opt, _ = cad.eval_targets_and_jac(theta_opt[:3])
        ctrl_opt_buf, ctrl_opt_np = cad.solve_controls_from_targets(tgt_opt)

        cad_base_audit = export_foiling_craft_step_and_stl(
            cad, ctrl_0_buf, ctrl_0_np, theta0,
            label="foiling_craft_vbs_baseline",
            step_path=os.path.join(cad_dir, "foiling_craft_vbs_baseline.step"),
            stl_path=os.path.join(cad_dir, "foiling_craft_vbs_baseline.stl"),
            half_span=half_span, taper=taper, camber=camber,
        )
        cad_opt_audit = export_foiling_craft_step_and_stl(
            cad, ctrl_opt_buf, ctrl_opt_np, theta_opt,
            label="foiling_craft_vbs_opt",
            step_path=os.path.join(cad_dir, "foiling_craft_vbs_opt.step"),
            stl_path=os.path.join(cad_dir, "foiling_craft_vbs_opt.stl"),
            half_span=half_span, taper=taper, camber=camber,
        )
        for tag, aud in (("Baseline", cad_base_audit), ("Optimized", cad_opt_audit)):
            sa = aud["step_audit"]
            sc = aud["strut_connectivity"]["strut_starboard"]
            print(
                f"  [{tag:9s}] STEP: {aud['step_path']} ({sa['file_bytes']:,} B, {sa['n_entities']:,} entities, "
                f"{sa['n_solids']} solids chi=2, hull_seam={sa['hull_exact_nurbs_seam_dev_mm']:.2e} mm, "
                f"max_seam={sa['max_bspline_seam_dev_mm']:.2e} mm)"
            )
            print(
                f"              STL : {aud['stl_path']} ({aud['stl_bytes']:,} B, {aud['stl_total_tris']:,} tris, "
                f"0 open/non-manifold edges; V-strut hull_root_SDF<={sc['hull_root_sdf_range_mm'][1]:+.1f} mm, "
                f"foil_tip_margin>={sc['foil_tip_min_interior_margin_mm']:+.2f} mm)"
            )

        # ---------------------------------------------------------------------
        # GATE 4: Independent High-Res Forward Metal GPU M6 + M7 Cross-Check
        # ---------------------------------------------------------------------
        metal_summary = None
        if not args.no_metal_check:
            metal_summary = run_forward_metal_vbs_crosscheck(
                lam_bin, build_dir, cad, theta0, theta_opt,
                U=U, mass=mass_w, awp=awp_w, il=il_w,
                half_span=half_span, taper=taper, camber=camber, nu_visc=nu_visc,
            )

    summary = {
        "Fn": fn,
        "U_m_s": U,
        "mass_kg": mass_w,
        "V_sub_baseline_liters": vol_init * 1e3,
        "V_sub_optimized_liters": vol_opt * 1e3,
        "V_sub_drift_pct": vol_drift_final_pct,
        "R_bare_hull_N": r_bare,
        "R_baseline_N": r0_tot,
        "R_optimized_N": r_opt_tot,
        "reduction_vs_baseline_pct": red_vs_base_pct,
        "reduction_vs_bare_hull_pct": red_vs_bare_pct,
        "fd_max_rel_err": max_rel_fd,
        "fd_cosine_similarity": cos_sim,
        "fd_checks": fd_table,
        "theta_baseline": dict(zip(names, [float(v) for v in theta0])),
        "theta_optimized": dict(zip(names, [float(v) for v in theta_opt])),
        "history": history,
        "cad_exports": {
            "baseline": cad_base_audit,
            "optimized": cad_opt_audit,
        },
        "forward_metal_crosscheck": metal_summary,
    }
    if args.json_out:
        os.makedirs(os.path.dirname(args.json_out), exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
            f.write("\n")
        print(f"\nSaved summary -> {os.path.relpath(args.json_out, ROOT)}")

    print("\nALL END-TO-END CAD -> @GRAD FOILING CO-DESIGN -> AP214 STEP GATES PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
