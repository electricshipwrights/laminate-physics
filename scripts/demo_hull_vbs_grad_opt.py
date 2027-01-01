#!/usr/bin/env python3
"""
Closed-Loop End-to-End Differentiable Variational B-Spline Hull Optimization
(`lam_cad/hull_cad.lay` -> `lam_hullwave/hullwave_grad_2dof.lay`, `@grad` + Envelope Theorem)
==============================================================================================

Connects the variational bicubic B-spline hull CAD engine (`hull_cad.lay`) directly to the
coupled 2-DOF free-sinkage/free-trim nonlinear steady wave-drag solver (`hullwave_grad_2dof.lay`)
via exact reverse-mode `@grad` differentiation — ZERO finite differences through the CFD or
B-spline CAD wave-drag solve in the optimization loop (fast algebraic `S_wet`/`GM_T`/`vol`
sensitivities take < 5 ms outside CFD):

  theta (6 fair hull params)
    -> curve network targets(theta)             [exact analytic Jacobian J_T]
    -> hull_vbs_solve_f64                       [thin-plate fair C^2 B-spline control net P]
    -> hull_vbs_sdf_bake_f64 (.lamp Metal GPU)  [direct 2x2 Newton two-level SDFBrick, zero mesh]
    -> hw_grad_steady_2dof_wave_drag_f64        [2-DOF free sinkage+trim nonlinear wave drag R_w]
    +  ITTC-57 frictional drag R_f(S_wet(P))    [wetted-surface friction & GM_T stability barrier]

Backprop chain:
  dL/dR_w -> hw_grad_steady_2dof.vjp -> (d_pool, d_coarse)
          -> pad_3d_quadratic_linear_adj -> d_phi_nodes
          -> hull_vbs_sdf_pullback_f64 (Envelope Theorem) -> d_P
          -> hull_vbs_solve_f64.vjp -> d_targets -> J_T^T -> dL/dtheta

Verifies the entire 4-stage composite AD chain against central finite differences, runs
projected gradient descent at constant displacement & bounded GM_T, independently confirms the
drag reduction in the PR #99 Metal steady solver (`hullwave_steady.lay`), exports before/after
zero-tessellation ISO 10303-21 AP214 NURBS STEP solids (`chi = 2`, `0.0 mm` seam) & watertight
STL, and renders a 4x SSAA Metal GPU turntable video + 4-panel vector SVG comparison.

Usage:
  python3 scripts/demo_hull_vbs_grad_opt.py
  python3 scripts/demo_hull_vbs_grad_opt.py --no-video
"""
from __future__ import annotations

from collections import defaultdict
import argparse
import ctypes
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from typing import Any

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)

from export_hull_cad_step_and_bridge import (  # noqa: E402
    _emit_watertight_tris_via_lamp,
    _make_grid_uv,
    find_span_py,
    make_surf_dict,
    mirror_surf_y,
    transpose_surf_uv,
)
from export_propeller_cad_and_verify import (  # noqa: E402
    StepAP214Writer,
    audit_step_file,
    eval_bspline_surface,
)
from gen_lam_hullwave_grad import (  # noqa: E402
    build_kelvin_for_shift3d,
    pack_hwg_fs_cells,
    pack_hwg_grid_cells,
)
from lam_cache import user_work_dir  # noqa: E402
from lam_cli import find_lam_bin  # noqa: E402
from lamp_runtime import LampPlugin, compile_lamp_bundle  # noqa: E402
from sdf_brick_py import pad_3d_quadratic_linear  # noqa: E402
from hull_cad_py import non_empty_spans  # noqa: E402
from hullwave_grad_py import (  # noqa: E402
    _make_face_aligned_wigley_grid,
    make_steady_2dof_args,
)
from hullwave_py_helpers import KernelRunner  # noqa: E402
from hullwave_py_helpers import GRAV, RHO, relaxation_coeff  # noqa: E402

HULL_LAY = os.path.join(ROOT, "lam_cad", "hull_cad.lay")
GRAD_2DOF_LAY = os.path.join(ROOT, "lam_hullwave", "hullwave_grad_2dof.lay")
RESULTS_OUT = os.path.join(ROOT, "validation", "results", "demo_hull_vbs_grad_opt.json")
SVG_OUT = os.path.join(ROOT, "docs", "hull_vbs_grad_opt.svg")


# ============================================================================
# 1. Exact Adjoint of Variation-Diminishing C^1 Quadratic B-Spline Padding (`P^T`)
# ============================================================================

def _pad_linear_1d_adj(d_out: np.ndarray, even_low: bool = False) -> np.ndarray:
    """Exact transpose of `sdf_brick_py._pad_linear_1d`."""
    n = int(d_out.shape[0]) - 2
    if n == 1:
        return np.array([float(np.sum(d_out))], dtype=np.float64)
    dv = d_out[1 : n + 1].copy()
    if even_low:
        dv[1] += d_out[0]
    else:
        dv[0] += 2.0 * d_out[0]
        dv[1] -= d_out[0]
    dv[n - 1] += 2.0 * d_out[n + 1]
    dv[n - 2] -= d_out[n + 1]
    return dv


def pad_3d_quadratic_linear_adj(d_padded: np.ndarray, sym_axis: int = 1) -> np.ndarray:
    """Exact transpose `P^T` of `pad_3d_quadratic_linear(values, sym_axis)`."""
    px, py, pz = d_padded.shape
    nx, ny, nz = px - 2, py - 2, pz - 2
    # Reverse order: axis 0 -> axis 1 -> axis 2
    # Axis 0 adjoint: (px, py, pz) -> (nx, py, pz)
    t1 = np.empty((nx, py, pz), dtype=np.float64)
    ev0 = (sym_axis == 0)
    t1[:] = d_padded[1 : nx + 1, :, :]
    if nx > 1:
        if ev0:
            t1[1, :, :] += d_padded[0, :, :]
        else:
            t1[0, :, :] += 2.0 * d_padded[0, :, :]
            t1[1, :, :] -= d_padded[0, :, :]
        t1[nx - 1, :, :] += 2.0 * d_padded[nx + 1, :, :]
        t1[nx - 2, :, :] -= d_padded[nx + 1, :, :]
    else:
        t1[0, :, :] += d_padded[0, :, :] + d_padded[2, :, :]

    # Axis 1 adjoint: (nx, py, pz) -> (nx, ny, pz)
    t2 = np.empty((nx, ny, pz), dtype=np.float64)
    ev1 = (sym_axis == 1)
    t2[:] = t1[:, 1 : ny + 1, :]
    if ny > 1:
        if ev1:
            t2[:, 1, :] += t1[:, 0, :]
        else:
            t2[:, 0, :] += 2.0 * t1[:, 0, :]
            t2[:, 1, :] -= t1[:, 0, :]
        t2[:, ny - 1, :] += 2.0 * t1[:, ny + 1, :]
        t2[:, ny - 2, :] -= t1[:, ny + 1, :]
    else:
        t2[:, 0, :] += t1[:, 0, :] + t1[:, 2, :]

    # Axis 2 adjoint: (nx, ny, pz) -> (nx, ny, nz)
    out = np.empty((nx, ny, nz), dtype=np.float64)
    ev2 = (sym_axis == 2)
    out[:] = t2[:, :, 1 : nz + 1]
    if nz > 1:
        if ev2:
            out[:, :, 1] += t2[:, :, 0]
        else:
            out[:, :, 0] += 2.0 * t2[:, :, 0]
            out[:, :, 1] -= t2[:, :, 0]
        out[:, :, nz - 1] += 2.0 * t2[:, :, nz + 1]
        out[:, :, nz - 2] -= t2[:, :, nz + 1]
    else:
        out[:, :, 0] += t2[:, :, 0] + t2[:, :, 2]
    return out


# ============================================================================
# 2. Fair 6-Parameter Variational B-Spline Hull Family (`L = 2.0 m`, Round Bilge)
# ============================================================================

PARAM_NAMES = [
    "c_mid_beam",    # Midship half-beam scale
    "c_prismatic",   # Shoulder fullness / prismatic wave-cancellation mode (xi^2 - 0.25)
    "c_lcb",         # Longitudinal volume shift (xi)
    "c_bow_hollow",  # Entrance hollowness / S-waterline mode (xi^3)
    "c_draft",       # Midship draft scale
    "c_bilge_full",  # Mid-bilge fullness (U vs V section)
]

PARAM_BOUNDS = np.array([
    [-0.18, +0.22],  # c_mid_beam
    [-0.55, +0.45],  # c_prismatic
    [-0.35, +0.35],  # c_lcb
    [-0.45, +0.45],  # c_bow_hollow
    [-0.22, +0.25],  # c_draft
    [-0.25, +0.25],  # c_bilge_full
], dtype=np.float64)


def make_clamped_uniform_knots(n_spans: int, deg: int = 3) -> np.ndarray:
    interior = np.linspace(0.0, 1.0, n_spans + 1)[1:-1]
    return np.concatenate([np.zeros(deg + 1), interior, np.ones(deg + 1)]).astype(np.float64)


class VariationalHullModel:
    """
    6-parameter fair round-bilge variational bicubic B-spline displacement hull (`L = 2.0 m`,
    `B_0 = 0.24 m`, `T_0 = 0.135 m`, `D_sheer = +0.11 m`, `x in [-1.0, +1.0]`, closed bow & fine
    transom `b_tr = 0.015 m` so the AP214 STEP B-Rep is a clean 4-face manifold solid `chi = 2`).
    """

    def __init__(self, lam_bin: str, lamp_plugin: LampPlugin, work_dir: str):
        self.L = 2.0
        self.B0 = 0.24
        self.T0 = 0.135
        self.Z_SHEER = 0.11
        self.nu = 11  # 8 u-spans + 3
        self.nv = 9   # 6 v-spans + 3
        self.N = self.nu * self.nv
        self.uK = make_clamped_uniform_knots(self.nu - 3, 3)
        self.vK = make_clamped_uniform_knots(self.nv - 3, 3)
        self.uS = non_empty_spans(self.uK)
        self.vS = non_empty_spans(self.vK)
        self.plugin = lamp_plugin

        # Constraint sample network: 5 stations + keel + mid-bilge + sheer
        stations_u = [0.0, 0.25, 0.50, 0.75, 1.0]
        v_list = np.linspace(0.0, 1.0, 11)
        u_list = np.linspace(0.0, 1.0, 17)
        cU, cV, cW = [], [], []
        w_curv = 5.0e6
        for u in stations_u:
            w = w_curv / len(v_list)
            for idx, v in enumerate(v_list):
                cU.append(float(u))
                cV.append(float(v))
                cW.append(2.0 * w if idx in (0, len(v_list) - 1) else w)
        for v_rail, w_tot in ((0.0, w_curv), (0.5, 4.0e5), (1.0, w_curv)):
            w = w_tot / len(u_list)
            for u in u_list:
                cU.append(float(u))
                cV.append(float(v_rail))
                cW.append(w)

        self.cU = np.asarray(cU, dtype=np.float64)
        self.cV = np.asarray(cV, dtype=np.float64)
        self.cW = np.asarray(cW, dtype=np.float64)
        self.cSide = np.ones(len(self.cU), dtype=np.int32)
        self.NC = len(self.cU)

        # Precompile `hull_vbs_solve_f64` + `.vjp` via KernelRunner for exact reverse-mode AD!
        # (`hull_vbs_sdf_pullback_f64` is dispatched directly through `hull_cad.lamp`.)
        self.solve_runner = KernelRunner(lam_bin, HULL_LAY, os.path.join(work_dir, "hull_solve_vjp"), dtype="f64", backend="c")

        # Assemble frozen physical-metric variational matrices once at baseline theta = 0
        self._assemble_frozen_system(np.zeros(6, dtype=np.float64))

        # Fixed brick geometry around the 2.0 m hull (`symAxis = 1`, `symValue = 0.0`)
        self.h_fine = 0.025
        self.h_coarse = 0.050
        self.block_size = 4
        self.band = 0.09
        self.fx0, self.fy0, self.fz0 = -1.10, 0.0, -0.25
        self.fx1, self.fy1, self.fz1 = +1.10, 0.25, +0.20
        self.nx = int(round((self.fx1 - self.fx0) / self.h_fine)) + 1
        self.ny = int(round((self.fy1 - self.fy0) / self.h_fine)) + 1
        self.nz = int(round((self.fz1 - self.fz0) / self.h_fine)) + 1
        self.cnx = int(round((self.fx1 - self.fx0) / self.h_coarse)) + 1
        self.cny = int(round((self.fy1 - self.fy0) / self.h_coarse)) + 1
        self.cnz = int(round((self.fz1 - self.fz0) / self.h_coarse)) + 1
        self.bdx = (self.nx + self.block_size - 1) // self.block_size
        self.bdy = (self.ny + self.block_size - 1) // self.block_size
        self.bdz = (self.nz + self.block_size - 1) // self.block_size

        # Precompute seed & sign UV grids for `hull_vbs_sdf_bake_f64`
        self.seed_u, self.seed_v = _make_grid_uv(self.uK, self.vK, 25, 17, None)
        self.sign_u, self.sign_v = _make_grid_uv(self.uK, self.vK, 17, 13, None)

        # Precompute dense coarse grid coordinates
        cx = self.fx0 + np.arange(self.cnx) * self.h_coarse
        cy = self.fy0 + np.arange(self.cny) * self.h_coarse
        cz = self.fz0 + np.arange(self.cnz) * self.h_coarse
        CX, CY, CZ = np.meshgrid(cx, cy, cz, indexing="ij")
        self.c_pts = np.stack([CX.ravel(), CY.ravel(), CZ.ravel()], axis=-1)

        # Evaluate baseline active fine blocks (generous band so active block set is fixed across opt!)
        ctrl0 = self.solve_controls(np.zeros(6, dtype=np.float64))
        c_hits0, _ = self._eval_sdf_hits(ctrl0, self.c_pts)
        # Mark all blocks within `band + 0.08 m` of baseline hull as active (fixed sparsity => C^1 smooth!)
        B = self.block_size
        half_diag = 0.5 * math.sqrt(3.0) * (B * self.h_fine)
        bc_pts, bc_ijk = [], []
        for bx in range(self.bdx):
            xc = self.fx0 + (bx * B + 0.5 * (B - 1)) * self.h_fine
            for by in range(self.bdy):
                yc = self.fy0 + (by * B + 0.5 * (B - 1)) * self.h_fine
                for bz in range(self.bdz):
                    zc = self.fz0 + (bz * B + 0.5 * (B - 1)) * self.h_fine
                    bc_pts.append((xc, yc, zc))
                    bc_ijk.append((bx, by, bz))
        bc_hits0, _ = self._eval_sdf_hits(ctrl0, np.asarray(bc_pts, dtype=np.float64))
        thresh = self.band + half_diag + 0.08
        self.slots = np.full((self.bdx, self.bdy, self.bdz), -1, dtype=np.int32)
        self.active_blocks: list[tuple[int, int, int]] = []
        self.needed = np.zeros((self.nx, self.ny, self.nz), dtype=bool)
        for idx_b, (bx, by, bz) in enumerate(bc_ijk):
            if abs(float(bc_hits0["phi"][idx_b])) <= thresh:
                self.slots[bx, by, bz] = len(self.active_blocks)
                self.active_blocks.append((bx, by, bz))
                self.needed[
                    max(0, bx * B - 1) : min(self.nx, bx * B + B + 1),
                    max(0, by * B - 1) : min(self.ny, by * B + B + 1),
                    max(0, bz * B - 1) : min(self.nz, bz * B + B + 1),
                ] = True
        self.ni, self.nj, self.nk = np.nonzero(self.needed)
        self.f_pts = np.stack([
            self.fx0 + self.ni * self.h_fine,
            self.fy0 + self.nj * self.h_fine,
            self.fz0 + self.nk * self.h_fine,
        ], axis=-1)

    def targets_and_jac(self, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Evaluate constraint targets `T(theta)` `(NC, 3)` and exact analytic Jacobian `dT/dtheta` `(NC, 3, 6)`.
        Oriented natively in `lam_hullwave` coordinates:
          - `+x` (`u = 1, xi = +1`) is the closed pointed BOW (`y = 0`, raised bow sheer `1.25 * Z_SHEER`)
          - `-x` (`u = 0, xi = -1`) is the STERN fine transom (`b_tr = 0.015 m`)
          - `u` increases from `-1` to `+1` (`+x`), keeping `hull_cad.lay`'s outward normal `(alongV x alongU)` outward!
        """
        c_beam, c_pris, c_lcb, c_hollow, c_draft, c_bilge = [float(x) for x in theta]
        u = self.cU
        v = self.cV
        xi = 2.0 * u - 1.0  # [-1 (stern/transom), +1 (closed bow)]
        w_ends = np.maximum(0.0, 1.0 - xi * xi)
        # Smooth beam envelope: fine transom (`0.015 m`) at `u = 0` (`x = -1`), closed pointed bow (`0.0`) at `u = 1` (`x = +1`)
        u_aft = 1.0 - u
        b_base = 0.5 * self.B0 * (w_ends + 0.125 * (u_aft ** 3) * (1.0 - w_ends))
        # Multiplicative positive exponential modulation so beam is strictly > 0 & C^inf smooth!
        m_beam = w_ends
        m_pris = w_ends * (xi * xi - 0.25)
        m_lcb = w_ends * xi
        m_hollow = w_ends * (xi ** 3)
        eta_b = c_beam * m_beam + c_pris * m_pris + c_lcb * m_lcb + c_hollow * m_hollow
        fac_b = np.exp(eta_b)
        hb = b_base * fac_b

        # Keel depth z_k(u) < 0 and sheer z_s(u) > 0 (raised sheer at bow `u = 1`)
        zk = -self.T0 * (1.0 + c_draft * w_ends) * (1.0 - 0.10 * (xi ** 4))
        zs = self.Z_SHEER * (1.0 + 0.25 * (u ** 2))

        # Section girth mapping with bilge fullness parameter `c_bilge`
        s_v = np.sin(0.5 * math.pi * v)
        c_v = np.cos(0.5 * math.pi * v)
        s_bilge = np.sin(math.pi * v) * w_ends
        y_fac = s_v + 0.18 * c_bilge * s_bilge
        z_fac = (1.0 - c_v) - 0.18 * c_bilge * s_bilge

        x_pt = xi  # [-1.0 (stern), +1.0 (bow)] (L = 2.0 m)
        y_pt = hb * y_fac
        # Pin exact closed bow (`u == 1`) and keel (`v == 0`) to y = 0
        pin0 = (u >= 1.0 - 1e-12) | (v <= 1e-12)
        y_pt = np.where(pin0, 0.0, y_pt)
        z_pt = zk + (zs - zk) * z_fac

        T = np.stack([x_pt, y_pt, z_pt], axis=-1)
        J = np.zeros((self.NC, 3, 6), dtype=np.float64)
        dy_deta = np.where(pin0, 0.0, y_pt)
        J[:, 1, 0] = dy_deta * m_beam
        J[:, 1, 1] = dy_deta * m_pris
        J[:, 1, 2] = dy_deta * m_lcb
        J[:, 1, 3] = dy_deta * m_hollow
        J[:, 2, 4] = (-self.T0 * w_ends * (1.0 - 0.10 * (xi ** 4))) * (1.0 - z_fac)
        J[:, 1, 5] = np.where(pin0, 0.0, hb * 0.18 * s_bilge)
        J[:, 2, 5] = (zs - zk) * (-0.18 * s_bilge)
        return T, J

    def _assemble_frozen_system(self, theta0: np.ndarray) -> None:
        """Assemble frozen physical-metric variational matrices via `hull_cad.lamp`."""
        nu, nv, N = self.nu, self.nv, self.N
        NUK, NVK = len(self.uK), len(self.vK)
        NUS, NVS = len(self.uS), len(self.vS)
        NQ = NUS * 4 * NVS * 4
        dofIdx = np.arange(N, dtype=np.int32)
        qIdx = np.arange(NQ, dtype=np.int32)
        T0, _ = self.targets_and_jac(theta0)

        v3_dt = self.plugin.dtype_for("Vec3_F64", "c")
        t_v3 = np.zeros(self.NC, dtype=v3_dt)
        t_v3["x"], t_v3["y"], t_v3["z"] = T0[:, 0], T0[:, 1], T0[:, 2]
        zero_base = np.zeros(N, dtype=v3_dt)

        ap = self.plugin.pack_struct("VbsAssembleParams", {
            "nu": nu, "nv": nv, "stretchW": 0.05,
            "fadeV": 0.0, "fadeU0": 0.0, "fadeU1": 1.0, "fadeTanW": 0.0, "fadeCurvW": 0.0,
            "symEdge": 0, "symAxis": 1, "rbAxis": 2, "rbWeight": 1.0e7,
        }, "c")

        self.pinM = [np.zeros(N, dtype=np.float64) for _ in range(3)]
        self.pinS = [np.zeros(N, dtype=np.float64) for _ in range(3)]
        for m in range(nu):
            self.pinM[1][m] = 1.0  # keel j = 0 pinned to y = 0

        out_cw, _, flt, _ = self.plugin.call(
            "hull_vbs_constraint_proj_f64",
            {"N": N, "NUK": NUK, "NVK": NVK, "NC": self.NC},
            [dofIdx, self.uK, self.vK, self.cU, self.cV, self.cW, self.cSide],
            [np.array([nu], dtype=np.int32), np.array([nv], dtype=np.int32), np.array([1], dtype=np.int32)],
            out_lengths=[N * self.NC], backend="c",
        )
        assert flt == 0
        self.cProjW = out_cw[0]

        out_cr, _, flt, _ = self.plugin.call(
            "hull_vbs_constraint_proj_f64",
            {"N": N, "NUK": NUK, "NVK": NVK, "NC": self.NC},
            [dofIdx, self.uK, self.vK, self.cU, self.cV, self.cW, self.cSide],
            [np.array([nu], dtype=np.int32), np.array([nv], dtype=np.int32), np.array([0], dtype=np.int32)],
            out_lengths=[N * self.NC], backend="c",
        )
        assert flt == 0
        cRaw = out_cr[0]
        self.fairM = np.zeros(N * N, dtype=np.float64)

        def build_sys(metric_arr, l_ref: float):
            out_b, _, f1, _ = self.plugin.call(
                "hull_vbs_fairing_mat_f64",
                {"N": N, "NUK": NUK, "NVK": NVK, "NUS": NUS, "NVS": NVS, "NQ": NQ},
                [dofIdx, self.uK, self.vK, self.uS, self.vS, metric_arr],
                [np.array([nu], dtype=np.int32), np.array([0], dtype=np.int32)],
                out_lengths=[N * N], backend="c",
            )
            out_s, _, f2, _ = self.plugin.call(
                "hull_vbs_fairing_mat_f64",
                {"N": N, "NUK": NUK, "NVK": NVK, "NUS": NUS, "NVS": NVS, "NQ": NQ},
                [dofIdx, self.uK, self.vK, self.uS, self.vS, metric_arr],
                [np.array([nu], dtype=np.int32), np.array([1], dtype=np.int32)],
                out_lengths=[N * N], backend="c",
            )
            assert f1 == 0 and f2 == 0
            sysM = []
            chine_lu = np.ones(NUS, dtype=np.float64)
            for ax in range(3):
                out_a, _, fa, _ = self.plugin.call(
                    "hull_vbs_system_axis_f64",
                    {"N": N, "NUK": NUK, "NVK": NVK, "NUS": NUS, "NC": self.NC},
                    [out_b[0], out_s[0], self.cProjW, cRaw, self.uK, self.vK, self.uS, chine_lu],
                    [np.array([l_ref], dtype=np.float64), ap, np.array([ax], dtype=np.int32)],
                    out_lengths=[N * N], backend="c",
                )
                assert fa == 0
                sysM.append(out_a[0])
            return sysM

        met_dt = self.plugin.dtype_for("VbsQuadMetric", "c")
        unif_met = np.zeros(NQ, dtype=met_dt)
        unif_met["lu"], unif_met["lv"], unif_met["lRef"] = 1.0, 1.0, 1.0
        sys_unif = build_sys(unif_met, 1.0)
        out_boot, _, fb, _ = self.plugin.call(
            "hull_vbs_solve_f64", {"N": N, "NC": self.NC},
            [sys_unif[0], sys_unif[1], sys_unif[2], self.fairM, self.cProjW, t_v3, zero_base,
             self.pinM[0], self.pinM[1], self.pinM[2], self.pinS[0], self.pinS[1], self.pinS[2]],
            [], out_lengths=[N], backend="c",
        )
        assert fb == 0

        out_pm, _, fpm, _ = self.plugin.call(
            "hull_vbs_metric_f64",
            {"N": N, "NUK": NUK, "NVK": NVK, "NUS": NUS, "NVS": NVS, "NQ": NQ},
            [out_boot[0], self.uK, self.vK, self.uS, self.vS, qIdx],
            [np.array([nu], dtype=np.int32)],
            out_lengths=[NQ], backend="c",
        )
        assert fpm == 0
        self.sysMats = build_sys(out_pm[0], float(out_pm[0][0]["lRef"]))
        self.zero_base_flat = np.zeros((N, 3), dtype=np.float64)

    def solve_controls(self, theta: np.ndarray) -> np.ndarray:
        """Solve fair variational B-spline controls `P(theta)` `(nu, nv, 3)` via `hull_vbs_solve_f64`."""
        T, _ = self.targets_and_jac(theta)
        arrs = [
            self.sysMats[0], self.sysMats[1], self.sysMats[2],
            self.fairM, self.cProjW,
            T.ravel(), self.zero_base_flat.ravel(),
            self.pinM[0], self.pinM[1], self.pinM[2],
            self.pinS[0], self.pinS[1], self.pinS[2],
        ]
        out, _, _, flt = self.solve_runner.run("hull_vbs_solve_f64", arrs, {"N": self.N, "NC": self.NC})
        assert flt == 0, f"hull_vbs_solve_f64 fault={flt:#x}"
        ctrl_vn = out.reshape(self.nv, self.nu, 3)
        return np.ascontiguousarray(np.transpose(ctrl_vn, (1, 0, 2)))

    def vjp_controls_to_theta(self, theta: np.ndarray, d_ctrl_vn: np.ndarray) -> np.ndarray:
        """Backprop `dL/dControls (N, 3)` -> `dL/dTargets` via `hull_vbs_solve_f64.vjp` -> `dL/dTheta (6,)`."""
        T, J_T = self.targets_and_jac(theta)
        arrs = [
            self.sysMats[0], self.sysMats[1], self.sysMats[2],
            self.fairM, self.cProjW,
            T.ravel(), self.zero_base_flat.ravel(),
            self.pinM[0], self.pinM[1], self.pinM[2],
            self.pinS[0], self.pinS[1], self.pinS[2],
            d_ctrl_vn.reshape(-1),
        ]
        v_out, _, _, flt = self.solve_runner.run("hull_vbs_solve_f64.vjp", arrs, {"N": self.N, "NC": self.NC})
        assert flt == 0, f"hull_vbs_solve_f64.vjp fault={flt:#x}"
        # Layout of `hull_vbs_solve_f64.vjp` output matches input order:
        # [sysX(N^2), sysY(N^2), sysZ(N^2), fairMat(N^2), cProjW(N*NC), targets(3*NC), baseControls(3*N), pinM(3*N), pinS(3*N)]
        off_t = 4 * self.N * self.N + self.N * self.NC
        d_targets = v_out[off_t : off_t + 3 * self.NC].reshape(self.NC, 3)
        return np.einsum("ic,ick->k", d_targets, J_T)

    def _eval_sdf_hits(self, ctrl_uv: np.ndarray, pts_xyz: np.ndarray) -> tuple[np.ndarray, float]:
        """Evaluate exact direct B-spline Newton SDF hits via `hull_cad.lamp` (Metal GPU if available)."""
        backend = "metal" if self.plugin.has_metal else "c"
        ctrl_vn = np.transpose(ctrl_uv, (1, 0, 2)).reshape(self.N, 3)
        v3_dt = self.plugin.dtype_for("Vec3_F64", backend)
        ctrl_v3 = np.zeros(self.N, dtype=v3_dt)
        ctrl_v3["x"], ctrl_v3["y"], ctrl_v3["z"] = ctrl_vn[:, 0], ctrl_vn[:, 1], ctrl_vn[:, 2]
        sign_tris = _emit_watertight_tris_via_lamp(
            self.plugin, ctrl_v3, self.uK, self.vK, self.nu, self.nv,
            self.sign_u, self.sign_v, 0.0, 0, 1, backend=backend,
        )
        bake_p = self.plugin.pack_struct("VbsSdfBakeParams", {
            "nu": self.nu, "nv": self.nv, "symY": 0.0, "vChine": -1.0,
            "capDeck": 1, "capTransom": 0, "capBow": 1,
        }, backend)
        npts = len(pts_xyz)
        q_v3 = np.zeros(npts, dtype=v3_dt)
        q_v3["x"], q_v3["y"], q_v3["z"] = pts_xyz[:, 0], pts_xyz[:, 1], pts_xyz[:, 2]
        out_h, _, flt, ms = self.plugin.call(
            "hull_vbs_sdf_bake_f64",
            {"N": self.N, "NUK": len(self.uK), "NVK": len(self.vK), "SU": len(self.seed_u), "SV": len(self.seed_v), "NST": len(sign_tris), "NP": npts},
            [ctrl_v3, self.uK, self.vK, self.seed_u, self.seed_v, sign_tris, q_v3],
            [bake_p], out_lengths=[npts], backend=backend,
        )
        assert flt == 0, f"hull_vbs_sdf_bake_f64 fault={flt:#x}"
        return out_h[0], ms

    def bake_brick_with_hits(self, ctrl_uv: np.ndarray) -> tuple[dict[str, Any], np.ndarray, np.ndarray, float]:
        """Bake two-level `SDFBrick` (for `hullwave_grad_2dof`) keeping exact `VbsSdfHit`s for pullback."""
        c_hits, c_ms = self._eval_sdf_hits(ctrl_uv, self.c_pts)
        f_hits, f_ms = self._eval_sdf_hits(ctrl_uv, self.f_pts)

        c_grid = np.asarray(c_hits["phi"], dtype=np.float64).reshape(self.cnx, self.cny, self.cnz)
        c_padded = pad_3d_quadratic_linear(c_grid, sym_axis=1)

        f_grid = np.zeros((self.nx, self.ny, self.nz), dtype=np.float64)
        f_grid[self.ni, self.nj, self.nk] = np.asarray(f_hits["phi"], dtype=np.float64)
        f_padded = pad_3d_quadratic_linear(f_grid, sym_axis=1)

        B = self.block_size
        E = B + 2
        pool = np.zeros((len(self.active_blocks), E, E, E), dtype=np.float64)
        for slot_i, (bx, by, bz) in enumerate(self.active_blocks):
            xe = min(E, self.nx + 2 - bx * B)
            ye = min(E, self.ny + 2 - by * B)
            ze = min(E, self.nz + 2 - bz * B)
            pool[slot_i, :xe, :ye, :ze] = f_padded[bx * B : bx * B + xe, by * B : by * B + ye, bz * B : bz * B + ze]

        brick = {
            "fine_dims": (self.nx, self.ny, self.nz),
            "fine_origin": (self.fx0, self.fy0, self.fz0),
            "fine_spacing": (self.h_fine, self.h_fine, self.h_fine),
            "block_size": B,
            "block_dims": (self.bdx, self.bdy, self.bdz),
            "coarse_dims": (self.cnx, self.cny, self.cnz),
            "coarse_origin": (self.fx0, self.fy0, self.fz0),
            "coarse_spacing": (self.h_coarse, self.h_coarse, self.h_coarse),
            "sym_axis": 1,
            "sym_value": 0.0,
            "band": self.band,
            "slots": self.slots.ravel().astype(np.int32),
            "pool_f64": pool.ravel().astype(np.float64),
            "coarse_f64": c_padded.ravel().astype(np.float64),
        }
        return brick, f_hits, c_hits, c_ms + f_ms

    def pullback_brick_to_controls(
        self,
        f_hits: np.ndarray,
        c_hits: np.ndarray,
        d_pool: np.ndarray,
        d_coarse: np.ndarray,
    ) -> np.ndarray:
        """Exact adjoint `d(pool, coarse) -> pad^T -> hull_vbs_sdf_pullback_f64 -> d_controls (N, 3)`."""
        B = self.block_size
        E = B + 2
        d_pool_4 = d_pool.reshape(len(self.active_blocks), E, E, E)
        d_f_padded = np.zeros((self.nx + 2, self.ny + 2, self.nz + 2), dtype=np.float64)
        for slot_i, (bx, by, bz) in enumerate(self.active_blocks):
            xe = min(E, self.nx + 2 - bx * B)
            ye = min(E, self.ny + 2 - by * B)
            ze = min(E, self.nz + 2 - bz * B)
            d_f_padded[bx * B : bx * B + xe, by * B : by * B + ye, bz * B : bz * B + ze] += d_pool_4[slot_i, :xe, :ye, :ze]

        d_f_grid = pad_3d_quadratic_linear_adj(d_f_padded, sym_axis=1)
        d_f_vals = np.ascontiguousarray(d_f_grid[self.ni, self.nj, self.nk], dtype=np.float64)

        d_c_padded = d_coarse.reshape(self.cnx + 2, self.cny + 2, self.cnz + 2)
        d_c_vals = np.ascontiguousarray(pad_3d_quadratic_linear_adj(d_c_padded, sym_axis=1).ravel(), dtype=np.float64)

        def call_pb(hits_arr: np.ndarray, grad_phi: np.ndarray) -> np.ndarray:
            npts = len(grad_phi)
            dof_idx = np.arange(self.N, dtype=np.int32)
            out_g, _, flt, _ = self.plugin.call(
                "hull_vbs_sdf_pullback_f64",
                {"N": self.N, "NUK": len(self.uK), "NVK": len(self.vK), "NP": npts},
                [dof_idx, self.uK, self.vK, np.ascontiguousarray(hits_arr), np.ascontiguousarray(grad_phi, dtype=np.float64)],
                [np.array([self.nu], dtype=np.int32), np.array([self.nv], dtype=np.int32)],
                out_lengths=[self.N],
                backend="c",
            )
            assert flt == 0, f"hull_vbs_sdf_pullback_f64 fault={flt:#x}"
            g = out_g[0]
            return np.stack([g["x"], g["y"], g["z"]], axis=-1).astype(np.float64)

        return call_pb(f_hits, d_f_vals) + call_pb(c_hits, d_c_vals)

    def eval_hydrostatics_and_swet(
        self,
        ctrl_uv: np.ndarray,
        z_wl: float = 0.0,
        pitch_rad: float = 0.0,
        target_vol_m3: float | None = None,
    ) -> dict[str, float]:
        """
        Compute exact B-spline wetted surface `S_wet`, displaced volume, `A_wp`, `I_L`, and `GM_T`.
        When `target_vol_m3` is given, solves the exact hydrostatic equilibrium waterline `z_wl_eq`
        such that `vol(z_wl_eq) == target_vol_m3` (100% constant-displacement `S_wet` and `GM_T`!).
        """
        surf = make_surf_dict(ctrl_uv, 3, self.uK, 3, self.vK)
        nu_s, nv_s = 41, 25
        us = np.linspace(0.0, 1.0, nu_s)
        vs = np.linspace(0.0, 1.0, nv_s)
        pts = np.zeros((nu_s, nv_s, 3), dtype=np.float64)
        for i, u in enumerate(us):
            for j, v in enumerate(vs):
                pts[i, j] = eval_bspline_surface(surf, float(u), float(v))

        y_w = pts[:, :, 1]
        x_w = pts[:, :, 0]
        xs = np.mean(x_w, axis=1)

        def eval_at_zwl(zw: float) -> dict[str, float]:
            z_w = pts[:, :, 2] + zw - x_w * pitch_rad
            # Smooth bilinear wetted-surface area (partial cell clipping at z_w == 0)
            s_wet = 0.0
            for i in range(nu_s - 1):
                for j in range(nv_s - 1):
                    z_c = [float(z_w[i, j]), float(z_w[i + 1, j]), float(z_w[i, j + 1]), float(z_w[i + 1, j + 1])]
                    z_lo, z_hi = min(z_c), max(z_c)
                    if z_lo >= 0.0:
                        continue
                    frac = 1.0 if z_hi <= 0.0 else (-z_lo / max(z_hi - z_lo, 1e-12))
                    p00, p10, p01, p11 = pts[i, j], pts[i + 1, j], pts[i, j + 1], pts[i + 1, j + 1]
                    a1 = 0.5 * float(np.linalg.norm(np.cross(p10 - p00, p11 - p00)))
                    a2 = 0.5 * float(np.linalg.norm(np.cross(p11 - p00, p01 - p00)))
                    s_wet += 2.0 * frac * (a1 + a2)

            vol = 0.0
            mz = 0.0
            a_wp = 0.0
            i_l = 0.0
            i_t = 0.0
            for i in range(nu_s - 1):
                dx = float(xs[i + 1] - xs[i])
                xm = 0.5 * float(xs[i] + xs[i + 1])
                ym = 0.5 * (y_w[i] + y_w[i + 1])
                zm = 0.5 * (z_w[i] + z_w[i + 1])
                area_s = 0.0
                mom_z = 0.0
                b_wl = 0.0
                for j in range(nv_s - 1):
                    z0, z1 = float(zm[j]), float(zm[j + 1])
                    y0, y1 = float(ym[j]), float(ym[j + 1])
                    if z0 <= 0.0 and z1 <= 0.0:
                        dz = z1 - z0
                        area_s += 2.0 * 0.5 * (y0 + y1) * dz
                        mom_z += 2.0 * 0.5 * (y0 * z0 + y1 * z1) * dz
                        b_wl = max(b_wl, y1)
                    elif z0 < 0.0 < z1:
                        t = -z0 / (z1 - z0)
                        yc = y0 + t * (y1 - y0)
                        dz = -z0
                        area_s += 2.0 * 0.5 * (y0 + yc) * dz
                        mom_z += 2.0 * 0.5 * (y0 * z0) * dz
                        b_wl = yc
                        break
                vol += area_s * dx
                mz += mom_z * dx
                a_wp += 2.0 * b_wl * dx
                i_l += 2.0 * b_wl * xm * xm * dx
                i_t += (2.0 / 3.0) * (b_wl ** 3) * dx

            z_b = mz / max(vol, 1e-12)
            bm_t = i_t / max(vol, 1e-12)
            # CG fixed in body frame at z_G_body = -0.35 * T0 -> world z_G = z_G_body + zw
            z_g = -0.35 * self.T0 + zw
            gm_t = z_b + bm_t - z_g
            return {
                "vol_m3": vol,
                "mass_kg": RHO * vol,
                "z_wl_eq_m": zw,
                "s_wet_m2": s_wet,
                "a_wp_m2": a_wp,
                "i_l_m4": i_l,
                "z_b_m": z_b,
                "bm_t_m": bm_t,
                "gm_t_m": gm_t,
            }

        if target_vol_m3 is None:
            return eval_at_zwl(z_wl)

        # Safeguarded Newton solve for exact constant-displacement waterline `vol(zw) == target_vol_m3`
        zw = z_wl
        res0 = eval_at_zwl(0.0)
        res = res0 if zw == 0.0 else eval_at_zwl(zw)
        for _ in range(16):
            err = res["vol_m3"] - target_vol_m3
            if abs(err) < 1e-7 * target_vol_m3:
                break
            # d(vol)/d(zw) = -A_wp (raising hull zw > 0 decreases submerged volume!)
            awp = max(res["a_wp_m2"], 0.05)
            zw = float(np.clip(zw + err / awp, -0.12, +0.12))
            res = eval_at_zwl(zw)
        assert abs(res["vol_m3"] - target_vol_m3) < 1e-5 * target_vol_m3, (
            f"Waterline Newton did not converge: vol={res['vol_m3']:.6f} vs target={target_vol_m3:.6f}, zw={zw:.4f}"
        )
        res["vol_z0_m3"] = res0["vol_m3"]
        return res


def export_vbs_hull_step_plusx(
    ctrl_m: np.ndarray,
    u_knots: np.ndarray,
    v_knots: np.ndarray,
    name: str,
    out_path: str,
    sym_y_m: float = 0.0,
) -> dict[str, Any]:
    """
    Export a round-bilge variational B-spline hull oriented in `lam_hullwave` coordinates
    (`u = 0` transom at `x = -L/2`, `u = 1` closed pointed bow at `x = +L/2`) as a watertight,
    outward-oriented 4-face `MANIFOLD_SOLID_BREP` ISO 10303-21 AP214 STEP file in mm (`chi = 2`).
    """
    ctrl_mm = np.asarray(ctrl_m, dtype=np.float64).copy() * 1000.0
    sym_y_mm = float(sym_y_m) * 1000.0
    keel_y_err_mm = float(np.max(np.abs(ctrl_mm[:, 0, 1] - sym_y_mm)))
    ctrl_mm[:, 0, 1] = sym_y_mm
    stem_y_err_mm = float(np.max(np.abs(ctrl_mm[-1, :, 1] - sym_y_mm)))
    assert stem_y_err_mm < 5.0, f"Expected closed bow at u=1, got stem max|y|={stem_y_err_mm:.2f} mm"
    ctrl_mm[-1, :, 1] = sym_y_mm

    tr_x_mean = float(np.mean(ctrl_mm[0, :, 0]))
    tr_x_dev_mm = float(np.max(np.abs(ctrl_mm[0, :, 0] - tr_x_mean)))
    assert tr_x_dev_mm < 0.5, f"Non-planar transom dev={tr_x_dev_mm:.2f} mm"
    ctrl_mm[0, :, 0] = tr_x_mean

    stbd_uv = make_surf_dict(ctrl_mm, 3, u_knots, 3, v_knots)
    pb0 = mirror_surf_y(stbd_uv, sym_y_mm)       # (u: -1->+1, v: keel->sheer): dS/du x dS/dv OUTWARD
    sb0 = transpose_surf_uv(stbd_uv)             # (v: keel->sheer, u: -1->+1): dS/dv x dS/du OUTWARD
    sheer_s = stbd_uv["ctrl"][:, -1, :]
    sheer_p = pb0["ctrl"][:, -1, :]
    s_deck = make_surf_dict(np.stack([sheer_p, sheer_s], axis=1), 3, u_knots, 1, np.array([0.0, 0.0, 1.0, 1.0]))

    u0, u1 = float(u_knots[3]), float(u_knots[-4])
    v0, v1 = float(v_knots[3]), float(v_knots[-4])
    max_seam_dev_mm = 0.0
    for surf_a, fn_a, surf_b, fn_b, t0, t1 in (
        (sb0, lambda t: (v0, t), pb0, lambda t: (t, v0), u0, u1),
        (sb0, lambda t: (t, u1), pb0, lambda t: (u1, t), v0, v1),
        (sb0, lambda t: (v1, t), s_deck, lambda t: (t, 1.0), u0, u1),
        (pb0, lambda t: (t, v1), s_deck, lambda t: (t, 0.0), u0, u1),
    ):
        for t in np.linspace(t0, t1, 17):
            pa = eval_bspline_surface(surf_a, *fn_a(float(t)))
            pb = eval_bspline_surface(surf_b, *fn_b(float(t)))
            max_seam_dev_mm = max(max_seam_dev_mm, float(np.linalg.norm(pa - pb)))
    assert max_seam_dev_mm < 1e-10, f"Hull B-spline seam gap too large: {max_seam_dev_mm} mm"

    w = StepAP214Writer(
        name,
        description=f"Laminate Variational Bicubic B-Spline Hull ({name}, mm, +x bow / -x transom, zero-tessellation NURBS)",
        product_description=f"Variational B-Spline Hull CAD ({name})",
    )
    v_tr_keel = w.vertex(pb0["ctrl"][0, 0], f"{name}_tr_keel")
    v_tr_sheer_s = w.vertex(stbd_uv["ctrl"][0, -1], f"{name}_tr_sheer_s")
    v_tr_sheer_p = w.vertex(pb0["ctrl"][0, -1], f"{name}_tr_sheer_p")
    v_bow_keel = w.vertex(pb0["ctrl"][-1, 0], f"{name}_bow_keel")
    v_bow_sheer = w.vertex(pb0["ctrl"][-1, -1], f"{name}_bow_sheer")

    c_keel = w.bspline_curve(pb0["ctrl"][:, 0, :], 3, pb0["umults"], pb0["udist"], f"{name}_c_keel")
    c_stem = w.bspline_curve(pb0["ctrl"][-1, :, :], 3, pb0["vmults"], pb0["vdist"], f"{name}_c_stem")
    c_sheer_s = w.bspline_curve(stbd_uv["ctrl"][:, -1, :], 3, pb0["umults"], pb0["udist"], f"{name}_c_sheer_s")
    c_sheer_p = w.bspline_curve(pb0["ctrl"][:, -1, :], 3, pb0["umults"], pb0["udist"], f"{name}_c_sheer_p")
    c_tr_s = w.bspline_curve(stbd_uv["ctrl"][0, :, :], 3, pb0["vmults"], pb0["vdist"], f"{name}_c_tr_s")
    c_tr_p = w.bspline_curve(pb0["ctrl"][0, :, :], 3, pb0["vmults"], pb0["vdist"], f"{name}_c_tr_p")
    c_tr_deck = w.bspline_curve(s_deck["ctrl"][0, :, :], 1, s_deck["vmults"], s_deck["vdist"], f"{name}_c_tr_deck")

    e_keel = w.edge_curve(v_tr_keel, v_bow_keel, c_keel, f"{name}_e_keel")
    e_stem = w.edge_curve(v_bow_keel, v_bow_sheer, c_stem, f"{name}_e_stem")
    e_sheer_s = w.edge_curve(v_tr_sheer_s, v_bow_sheer, c_sheer_s, f"{name}_e_sheer_s")
    e_sheer_p = w.edge_curve(v_tr_sheer_p, v_bow_sheer, c_sheer_p, f"{name}_e_sheer_p")
    e_tr_s = w.edge_curve(v_tr_keel, v_tr_sheer_s, c_tr_s, f"{name}_e_tr_s")
    e_tr_p = w.edge_curve(v_tr_keel, v_tr_sheer_p, c_tr_p, f"{name}_e_tr_p")
    e_tr_deck = w.edge_curve(v_tr_sheer_p, v_tr_sheer_s, c_tr_deck, f"{name}_e_tr_deck")

    id_sb0 = w.bspline_surface(sb0, f"{name}_surf_stbd_hull")
    id_pb0 = w.bspline_surface(pb0, f"{name}_surf_port_hull")
    id_deck = w.bspline_surface(s_deck, f"{name}_surf_deck")
    ax_tr = w.axis2((tr_x_mean, sym_y_mm, 0.0), (-1.0, 0.0, 0.0), (0.0, -1.0, 0.0), f"{name}_ax_transom")
    id_tr = w.add(f"PLANE('{name}_surf_transom',#{ax_tr})")

    # Outward CCW loops (verified balanced: every edge traversed once + and once -)
    f_sb0 = w.advanced_face(id_sb0, [(e_tr_s, True), (e_sheer_s, True), (e_stem, False), (e_keel, False)], True, f"{name}_stbd_hull")
    f_pb0 = w.advanced_face(id_pb0, [(e_keel, True), (e_stem, True), (e_sheer_p, False), (e_tr_p, False)], True, f"{name}_port_hull")
    f_deck = w.advanced_face(id_deck, [(e_sheer_p, True), (e_sheer_s, False), (e_tr_deck, False)], True, f"{name}_deck")
    f_tr = w.advanced_face(id_tr, [(e_tr_p, True), (e_tr_deck, True), (e_tr_s, False)], True, f"{name}_transom")

    shell = w.add(f"CLOSED_SHELL('{name}_shell',(#{f_sb0},#{f_pb0},#{f_deck},#{f_tr}))")
    solid = w.add(f"MANIFOLD_SOLID_BREP('{name}',#{shell})")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    w.finalize_and_write([solid], out_path)
    audit = audit_step_file(out_path)
    audit["max_bspline_seam_dev_mm"] = max_seam_dev_mm
    audit["keel_snap_mm"] = keel_y_err_mm
    audit["stem_snap_mm"] = stem_y_err_mm
    audit["transom_plane_snap_mm"] = tr_x_dev_mm
    audit["orientation"] = "+x bow / -x transom"
    return audit


def export_watertight_stl_plusx(
    plugin: LampPlugin,
    ctrl_uv_m: np.ndarray,
    u_knots: np.ndarray,
    v_knots: np.ndarray,
    out_stl_path: str,
    n_u: int = 41,
    n_v: int = 21,
) -> dict[str, Any]:
    """
    Export watertight outward-CCW binary STL for `+x` bow (`u = 1`) / `-x` transom (`u = 0`)
    using `hull_vbs_eval_f64` from `hull_cad.lamp`, splitting the bow-keel corner quad along
    `p10 -- p01` so no diagonal lies on the symmetry plane (`0` open, `0` non-manifold, `0` flipped).
    """
    t0 = time.perf_counter()
    nu, nv, _ = ctrl_uv_m.shape
    N = nu * nv
    uk = np.asarray(u_knots, dtype=np.float64)
    vk = np.asarray(v_knots, dtype=np.float64)
    ctrl_vn = np.transpose(ctrl_uv_m, (1, 0, 2)).reshape(N, 3)
    v3_dt = plugin.dtype_for("Vec3_F64", "c")
    ctrl_v3 = np.zeros(N, dtype=v3_dt)
    ctrl_v3["x"], ctrl_v3["y"], ctrl_v3["z"] = ctrl_vn[:, 0], ctrl_vn[:, 1], ctrl_vn[:, 2]

    us = np.linspace(float(uk[3]), float(uk[-4]), n_u, dtype=np.float64)
    vs = np.linspace(float(vk[3]), float(vk[-4]), n_v, dtype=np.float64)
    UU, VV = np.meshgrid(us, vs, indexing="ij")
    qU = np.ascontiguousarray(UU.ravel(), dtype=np.float64)
    qV = np.ascontiguousarray(VV.ravel(), dtype=np.float64)
    uSp = np.array([find_span_py(uk, nu, float(u)) for u in qU], dtype=np.int32)
    vSp = np.array([find_span_py(vk, nv, float(v)) for v in qV], dtype=np.int32)
    out_ev, _, flt, _ = plugin.call(
        "hull_vbs_eval_f64",
        {"N": N, "NUK": len(uk), "NVK": len(vk), "NQ": len(qU)},
        [ctrl_v3, uk, vk, qU, qV, uSp, vSp],
        [np.array([nu], dtype=np.int32)],
        out_lengths=[len(qU)],
        backend="c",
    )
    assert flt == 0, f"hull_vbs_eval_f64 fault={flt:#x}"
    ev = out_ev[0]
    grid = np.stack([ev["pt"]["x"], ev["pt"]["y"], ev["pt"]["z"]], axis=-1).reshape(n_u, n_v, 3).astype(np.float32)
    grid[:, 0, 1] = 0.0
    grid[-1, :, 1] = 0.0
    grid[:, :, 1] = np.maximum(grid[:, :, 1], 0.0)

    def mir(p: np.ndarray) -> np.ndarray:
        return np.array([p[0], -p[1], p[2]], dtype=np.float32)

    tris: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    # Starboard & port skins (outward-CCW; bow-keel corner quad splits along p10--p01 to avoid y=0 chord)
    for i in range(n_u - 1):
        for j in range(n_v - 1):
            p00, p10, p11, p01 = grid[i, j], grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1]
            m00, m10, m11, m01 = mir(p00), mir(p10), mir(p11), mir(p01)
            if i == n_u - 2 and j == 0:
                tris.append((p00, p01, p10))
                tris.append((p10, p01, p11))
                tris.append((m00, m10, m01))
                tris.append((m10, m11, m01))
            else:
                tris.append((p00, p01, p11))
                tris.append((p00, p11, p10))
                tris.append((m00, m11, m01))
                tris.append((m00, m10, m11))
    # Deck cap (v = n_v - 1, outward +z; closed bow at i = n_u - 1 emits 1 triangle)
    for i in range(n_u - 1):
        p0, p1 = grid[i, -1], grid[i + 1, -1]
        m0, m1 = mir(p0), mir(p1)
        if i == n_u - 2:
            tris.append((p0, m0, p1))
        else:
            tris.append((p0, m0, m1))
            tris.append((p0, m1, p1))
    # Transom cap at i = 0 (outward -x)
    tris.append((grid[0, 0], mir(grid[0, 1]), grid[0, 1]))
    for j in range(1, n_v - 1):
        p0, p1 = grid[0, j], grid[0, j + 1]
        m0, m1 = mir(p0), mir(p1)
        tris.append((p0, m0, m1))
        tris.append((p0, m1, p1))

    tri_arr = np.asarray(tris, dtype=np.float64)
    dir_edges: dict[tuple, int] = defaultdict(int)
    undir_edges: dict[tuple, int] = defaultdict(int)
    vol6 = 0.0
    for tri in tri_arr:
        a, b, c = tri[0], tri[1], tri[2]
        vol6 += float(np.dot(a, np.cross(b, c)))
        qa = tuple(np.round(a * 1e6).astype(np.int64))
        qb = tuple(np.round(b * 1e6).astype(np.int64))
        qc = tuple(np.round(c * 1e6).astype(np.int64))
        for u, v in ((qa, qb), (qb, qc), (qc, qa)):
            if u == v:
                continue
            dir_edges[(u, v)] += 1
            undir_edges[(u, v) if u < v else (v, u)] += 1

    open_edges = sum(1 for c in undir_edges.values() if c == 1)
    non_manifold = sum(1 for c in undir_edges.values() if c > 2)
    flipped = sum(1 for (u, v), c in dir_edges.items() if dir_edges.get((v, u), 0) != c)
    vol_m3 = vol6 / 6.0
    assert open_edges == 0 and non_manifold == 0 and flipped == 0, (
        f"STL not watertight: open={open_edges}, non_manifold={non_manifold}, flipped={flipped}"
    )
    assert vol_m3 > 0.0, f"Negative enclosed STL volume: {vol_m3}"

    os.makedirs(os.path.dirname(os.path.abspath(out_stl_path)), exist_ok=True)
    with open(out_stl_path, "wb") as f:
        hdr = f"Laminate hull_cad.lamp watertight STL ({os.path.basename(out_stl_path)})".encode("ascii")[:80]
        f.write(hdr + b"\x00" * (80 - len(hdr)))
        f.write(struct.pack("<I", len(tri_arr)))
        for tri in tri_arr:
            a, b, c = tri[0], tri[1], tri[2]
            n = np.cross(b - a, c - a)
            nl = float(np.linalg.norm(n))
            n = (n / nl) if nl > 1e-12 else np.array([0.0, 0.0, 1.0])
            f.write(struct.pack(
                "<12fH",
                float(n[0]), float(n[1]), float(n[2]),
                float(a[0]), float(a[1]), float(a[2]),
                float(b[0]), float(b[1]), float(b[2]),
                float(c[0]), float(c[1]), float(c[2]),
                0,
            ))
    return {
        "file_bytes": os.path.getsize(out_stl_path),
        "n_triangles": int(len(tri_arr)),
        "open_edges": open_edges,
        "non_manifold_edges": non_manifold,
        "flipped_edges": flipped,
        "volume_m3": round(vol_m3, 4),
        "gen_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


# ============================================================================
# 3. 4-Panel Vector SVG Comparison (`docs/hull_vbs_grad_opt.svg`)
# ============================================================================

def render_opt_svg(
    model: VariationalHullModel,
    ctrl_base: np.ndarray,
    ctrl_opt: np.ndarray,
    z_wl_base_m: float,
    z_wl_opt_m: float,
    history: list[dict[str, Any]],
    out_svg: str,
) -> None:
    W, H = 1200, 740
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" style="background:#ffffff;font-family:Inter,system-ui,-apple-system,sans-serif">',
        '<text x="600" y="28" text-anchor="middle" font-size="16.5" font-weight="700" fill="#0f172a">Closed-Loop @grad Variational B-Spline Hull Optimization (hull_cad.lay → hullwave_grad_2dof.lay)</text>',
    ]

    def poly(pts):
        return " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)

    # Panel 1 (Top-Left): Convergence of R_total = R_wave + R_fric
    px, py, pw, ph = 24, 48, 564, 318
    parts.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="8" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1.2"/>')
    parts.append(f'<text x="{px+pw*0.5:.1f}" y="{py+24}" text-anchor="middle" font-size="13.5" font-weight="700" fill="#0f172a">Fixed-Displacement 2-DOF Drag Convergence (Fn = 0.30)</text>')
    gx, gy, gw, gh = px + 56, py + 42, pw - 78, ph - 88
    parts.append(f'<rect x="{gx}" y="{gy}" width="{gw}" height="{gh}" fill="#ffffff" stroke="#cbd5e1" stroke-width="1"/>')

    its = [h["iter"] for h in history]
    rt_v = [h["R_total_N"] for h in history]
    rw_v = [h["R_wave_N"] for h in history]
    n_it = max(its[-1], 1)
    y_max = max(rt_v) * 1.12
    y_min = 0.0

    def m1x(i):
        return gx + (i / n_it) * gw

    def m1y(v):
        return gy + gh - (v - y_min) / (y_max - y_min) * gh

    for v in np.linspace(0.0, y_max, 5):
        yy = m1y(float(v))
        parts.append(f'<line x1="{gx}" y1="{yy:.1f}" x2="{gx+gw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="0.9"/>')
        parts.append(f'<text x="{gx-6}" y="{yy+3.5:.1f}" text-anchor="end" font-size="10" fill="#475569">{v:.2f}</text>')
    for it in its:
        xx = m1x(it)
        parts.append(f'<text x="{xx:.1f}" y="{gy+gh+16}" text-anchor="middle" font-size="10" fill="#475569">{it}</text>')
    parts.append(f'<text x="{gx+gw*0.5:.1f}" y="{gy+gh+34}" text-anchor="middle" font-size="11" fill="#334155">Optimization iteration</text>')
    parts.append(f'<text x="{px+16}" y="{gy+gh*0.5:.1f}" text-anchor="middle" font-size="11" fill="#334155" transform="rotate(-90 {px+16} {gy+gh*0.5:.1f})">Drag (N)</text>')
    parts.append(f'<polyline fill="none" stroke="#0284c7" stroke-width="2.6" points="{poly([(m1x(i), m1y(v)) for i, v in zip(its, rt_v)])}"/>')
    parts.append(f'<polyline fill="none" stroke="#ea580c" stroke-width="2.2" stroke-dasharray="5,3" points="{poly([(m1x(i), m1y(v)) for i, v in zip(its, rw_v)])}"/>')
    for i, v in zip(its, rt_v):
        parts.append(f'<circle cx="{m1x(i):.1f}" cy="{m1y(v):.1f}" r="3.6" fill="#0284c7"/>')
    for i, v in zip(its, rw_v):
        parts.append(f'<circle cx="{m1x(i):.1f}" cy="{m1y(v):.1f}" r="3.2" fill="#ea580c"/>')
    parts.append(f'<text x="{gx+14}" y="{gy+18}" font-size="10.8" fill="#0284c7" font-weight="600">— Total drag R_T = R_wave + R_f ({rt_v[0]:.3f} → {rt_v[-1]:.3f} N, {(rt_v[-1]-rt_v[0])/rt_v[0]*100:+.1f}%)</text>')
    parts.append(f'<text x="{gx+14}" y="{gy+35}" font-size="10.8" fill="#ea580c" font-weight="600">-- 2-DOF wave drag R_wave ({rw_v[0]:.3f} → {rw_v[-1]:.3f} N, {(rw_v[-1]-rw_v[0])/rw_v[0]*100:+.1f}%)</text>')

    # Helper to sample B-spline surfaces
    s_base = make_surf_dict(ctrl_base, 3, model.uK, 3, model.vK)
    s_opt = make_surf_dict(ctrl_opt, 3, model.uK, 3, model.vK)
    u_fine = np.linspace(0.0, 1.0, 65)
    v_fine = np.linspace(0.0, 1.0, 49)

    # Panel 2 (Top-Right): Floating Equilibrium Waterline Planform (Half-Beam vs x)
    px, py, pw, ph = 612, 48, 564, 318
    parts.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="8" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1.2"/>')
    parts.append(f'<text x="{px+pw*0.5:.1f}" y="{py+24}" text-anchor="middle" font-size="13.5" font-weight="700" fill="#0f172a">Equilibrium Waterline Planform (Baseline vs @grad Optimized)</text>')
    gx, gy, gw, gh = px + 56, py + 42, pw - 78, ph - 88
    parts.append(f'<rect x="{gx}" y="{gy}" width="{gw}" height="{gh}" fill="#ffffff" stroke="#cbd5e1" stroke-width="1"/>')

    def wl_curve(surf, z_cut: float):
        xs, ys = [], []
        for u in u_fine:
            pts_v = np.array([eval_bspline_surface(surf, float(u), float(v)) for v in v_fine])
            # Interpolate exact equilibrium waterline `z_body == z_cut` (`z_body + z_wl_eq == 0`)
            idx = np.searchsorted(pts_v[:, 2], z_cut)
            if 0 < idx < len(v_fine):
                t = (z_cut - pts_v[idx - 1, 2]) / max(pts_v[idx, 2] - pts_v[idx - 1, 2], 1e-12)
                y_wl = pts_v[idx - 1, 1] + t * (pts_v[idx, 1] - pts_v[idx - 1, 1])
                x_wl = pts_v[idx - 1, 0] + t * (pts_v[idx, 0] - pts_v[idx - 1, 0])
            else:
                x_wl, y_wl = pts_v[-1, 0], pts_v[-1, 1]
            xs.append(float(x_wl))
            ys.append(float(y_wl))
        return xs, ys

    xb, yb = wl_curve(s_base, -z_wl_base_m)
    xo, yo = wl_curve(s_opt, -z_wl_opt_m)
    ymax2 = max(max(yb), max(yo)) * 1.25

    def m2x(x):
        return gx + (x + 1.05) / 2.10 * gw

    def m2y(y):
        return gy + gh * 0.5 - (y / ymax2) * (gh * 0.44)

    parts.append(f'<line x1="{gx}" y1="{m2y(0.0):.1f}" x2="{gx+gw}" y2="{m2y(0.0):.1f}" stroke="#cbd5e1" stroke-dasharray="3,3"/>')
    parts.append(f'<polyline fill="none" stroke="#94a3b8" stroke-width="2.0" stroke-dasharray="5,3" points="{poly([(m2x(x), m2y(y)) for x, y in zip(xb, yb)])}"/>')
    parts.append(f'<polyline fill="none" stroke="#94a3b8" stroke-width="2.0" stroke-dasharray="5,3" points="{poly([(m2x(x), m2y(-y)) for x, y in zip(xb, yb)])}"/>')
    parts.append(f'<polyline fill="none" stroke="#0f766e" stroke-width="2.6" points="{poly([(m2x(x), m2y(y)) for x, y in zip(xo, yo)])}"/>')
    parts.append(f'<polyline fill="none" stroke="#0f766e" stroke-width="2.6" points="{poly([(m2x(x), m2y(-y)) for x, y in zip(xo, yo)])}"/>')
    parts.append(f'<text x="{gx+14}" y="{gy+18}" font-size="10.8" fill="#64748b">-- Baseline B-spline hull (z_wl = {-z_wl_base_m*1e3:+.1f} mm)</text>')
    parts.append(f'<text x="{gx+14}" y="{gy+35}" font-size="10.8" fill="#0f766e" font-weight="600">— @grad optimized B-spline hull (z_wl = {-z_wl_opt_m*1e3:+.1f} mm)</text>')
    parts.append(f'<text x="{gx+gw*0.5:.1f}" y="{gy+gh+24}" text-anchor="middle" font-size="11" fill="#334155">Longitudinal x (m): Stern (−1.0) → Bow (+1.0, motion +x)</text>')

    # Panel 3 (Bottom-Left): Body Plan (Station Sections Before vs After)
    px, py, pw, ph = 24, 386, 564, 330
    parts.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="8" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1.2"/>')
    parts.append(f'<text x="{px+pw*0.5:.1f}" y="{py+24}" text-anchor="middle" font-size="13.5" font-weight="700" fill="#0f172a">Body Plan: Baseline (Port, Left) vs @grad Optimized (Starboard, Right)</text>')
    gx, gy, gw, gh = px + 56, py + 42, pw - 78, ph - 74
    parts.append(f'<rect x="{gx}" y="{gy}" width="{gw}" height="{gh}" fill="#ffffff" stroke="#cbd5e1" stroke-width="1"/>')
    sc_bp = min((gw - 40) / 0.36, (gh - 30) / 0.34)
    bp_cx = gx + gw * 0.5
    bp_z0 = gy + gh * 0.44

    def m3(y, z):
        return bp_cx + y * sc_bp, bp_z0 - z * sc_bp

    parts.append(f'<line x1="{gx}" y1="{bp_z0:.1f}" x2="{gx+gw}" y2="{bp_z0:.1f}" stroke="#cbd5e1" stroke-dasharray="3,3"/>')
    parts.append(f'<line x1="{bp_cx:.1f}" y1="{gy}" x2="{bp_cx:.1f}" y2="{gy+gh}" stroke="#94a3b8" stroke-width="1.2"/>')
    for us in (0.12, 0.25, 0.40, 0.55, 0.70, 0.85):
        pb = np.array([eval_bspline_surface(s_base, us, float(v)) for v in v_fine])
        po = np.array([eval_bspline_surface(s_opt, us, float(v)) for v in v_fine])
        parts.append(f'<polyline fill="none" stroke="#64748b" stroke-width="1.7" points="{poly([m3(-float(p[1]), float(p[2])) for p in pb])}"/>')
        parts.append(f'<polyline fill="none" stroke="#0284c7" stroke-width="2.0" points="{poly([m3(float(p[1]), float(p[2])) for p in po])}"/>')
    parts.append(f'<text x="{gx+14}" y="{gy+18}" font-size="10.8" fill="#64748b">← Baseline sections</text>')
    parts.append(f'<text x="{gx+gw-14}" y="{gy+18}" text-anchor="end" font-size="10.8" fill="#0284c7" font-weight="600">@grad Optimized sections →</text>')

    # Panel 4 (Bottom-Right): Side Profile (Keel & Sheer Before vs After)
    px, py, pw, ph = 612, 386, 564, 330
    parts.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="8" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1.2"/>')
    parts.append(f'<text x="{px+pw*0.5:.1f}" y="{py+24}" text-anchor="middle" font-size="13.5" font-weight="700" fill="#0f172a">Keel &amp; Sheer Profile (C² Variational B-Spline Fairness)</text>')
    gx, gy, gw, gh = px + 56, py + 42, pw - 78, ph - 74
    parts.append(f'<rect x="{gx}" y="{gy}" width="{gw}" height="{gh}" fill="#ffffff" stroke="#cbd5e1" stroke-width="1"/>')

    def m4x(x):
        return gx + (x + 1.05) / 2.10 * gw

    def m4y(z):
        return gy + gh * 0.45 - (z / 0.22) * (gh * 0.42)

    parts.append(f'<line x1="{gx}" y1="{m4y(-z_wl_opt_m):.1f}" x2="{gx+gw}" y2="{m4y(-z_wl_opt_m):.1f}" stroke="#0f766e" stroke-opacity="0.55" stroke-dasharray="4,3"/>')
    parts.append(f'<line x1="{gx}" y1="{m4y(0.0):.1f}" x2="{gx+gw}" y2="{m4y(0.0):.1f}" stroke="#cbd5e1" stroke-dasharray="3,3"/>')
    kb = np.array([eval_bspline_surface(s_base, float(u), 0.0) for u in u_fine])
    ko = np.array([eval_bspline_surface(s_opt, float(u), 0.0) for u in u_fine])
    sb = np.array([eval_bspline_surface(s_base, float(u), 1.0) for u in u_fine])
    so = np.array([eval_bspline_surface(s_opt, float(u), 1.0) for u in u_fine])
    parts.append(f'<polyline fill="none" stroke="#94a3b8" stroke-width="2.0" stroke-dasharray="5,3" points="{poly([(m4x(float(p[0])), m4y(float(p[2]))) for p in kb])}"/>')
    parts.append(f'<polyline fill="none" stroke="#94a3b8" stroke-width="1.8" stroke-dasharray="5,3" points="{poly([(m4x(float(p[0])), m4y(float(p[2]))) for p in sb])}"/>')
    parts.append(f'<polyline fill="none" stroke="#0284c7" stroke-width="2.6" points="{poly([(m4x(float(p[0])), m4y(float(p[2]))) for p in ko])}"/>')
    parts.append(f'<polyline fill="none" stroke="#0f766e" stroke-width="2.2" points="{poly([(m4x(float(p[0])), m4y(float(p[2]))) for p in so])}"/>')
    h0, hf = history[0], history[-1]
    parts.append(f'<text x="{gx+14}" y="{gy+gh-30}" font-size="10.5" fill="#0f172a" font-weight="600">Baseline: R_T = {h0["R_total_N"]:.3f} N (R_w = {h0["R_wave_N"]:.3f} N, R_f = {h0["R_fric_N"]:.3f} N, GM_T = {h0["gm_t_mm"]:.1f} mm)</text>')
    parts.append(f'<text x="{gx+14}" y="{gy+gh-12}" font-size="10.5" fill="#0369a1" font-weight="600">Optimized: R_T = {hf["R_total_N"]:.3f} N (R_w = {hf["R_wave_N"]:.3f} N, R_f = {hf["R_fric_N"]:.3f} N, GM_T = {hf["gm_t_mm"]:.1f} mm)</text>')

    parts.append("</svg>\n")
    svg_txt = "\n".join(parts)
    ET.fromstring(svg_txt)
    os.makedirs(os.path.dirname(os.path.abspath(out_svg)), exist_ok=True)
    with open(out_svg, "w", encoding="utf-8") as f:
        f.write(svg_txt)


# ============================================================================
# 4. Main Closed-Loop Differentiable Hull Optimization Campaign
# ============================================================================

def main() -> None:
    ap = argparse.ArgumentParser(description="End-to-end @grad variational B-spline hull optimization.")
    ap.add_argument("--iters", type=int, default=10, help="Number of optimization iterations (default 10)")
    ap.add_argument("--no-video", action="store_true", help="Skip 4x SSAA Metal GPU turntable video")
    ap.add_argument("--no-pr99", action="store_true", help="Skip independent PR #99 Metal steady cross-check")
    args = ap.parse_args()

    lam_bin = find_lam_bin(ROOT)
    bundle_dir = compile_lamp_bundle([HULL_LAY], "hull_cad")

    with tempfile.TemporaryDirectory(prefix="hull_vbs_grad_opt_") as wd:
        with LampPlugin(bundle_dir, use_metal=True) as plugin:
            print(f"Loaded hull_cad.lamp ({len(plugin.kernels)} kernels, Metal GPU={plugin.has_metal})")
            model = VariationalHullModel(lam_bin, plugin, wd)
            runner_2dof = KernelRunner(lam_bin, GRAD_2DOF_LAY, os.path.join(wd, "grad_2dof"), dtype="f64", backend="c")

            # 20.8k-cell face-aligned wave domain matching Milestone 5 Test 5.5 (`Fn = 0.30`, `L = 2.0 m`)
            x_w, y_w, sig_w = _make_face_aligned_wigley_grid(0.0625, 0.050, 9)
            nwx, nwy, nwz = len(x_w), len(y_w), len(sig_w)
            h_w = 0.80
            u_w = 0.30 * math.sqrt(GRAV * model.L)
            nu_w = relaxation_coeff(x_w, y_w, nu_max=4.0, xmin=1.2, xmax=1.2, ymin=0.6, ymax=0.6)
            wx1w, wx4w, wy1w, wy4w, wsigw, Aw, k_invw, Vyw, Vyinvw, nu_mw, sWw = build_kelvin_for_shift3d(
                x_w, y_w, sig_w, h_w, nu_w, u_w, upwind=1.0, grav=GRAV,
            )
            gc_w = pack_hwg_grid_cells(x_w, y_w, sig_w, h_w, eps_scale=0.25)
            fc_w = pack_hwg_fs_cells(x_w, y_w, sWw, nu_w, wx1w, wx4w, wy1w, wy4w)

            # ITTC-57 flat-plate friction coefficient at model scale Re = U * L / nu
            re_m = u_w * model.L / 1.14e-6
            cf_ittc = 0.075 / ((math.log10(re_m) - 2.0) ** 2)
            q_dyn = 0.5 * RHO * u_w * u_w

            # Baseline hydrostatics lock exact displacement mass_target and stability floor GM_min
            theta0 = np.zeros(6, dtype=np.float64)
            ctrl0 = model.solve_controls(theta0)
            hyd0 = model.eval_hydrostatics_and_swet(ctrl0)
            mass_target = hyd0["mass_kg"]
            awp_0 = hyd0["a_wp_m2"]
            il_0 = hyd0["i_l_m4"]
            gm_min = 0.85 * hyd0["gm_t_m"]
            print(
                f"Baseline fair B-spline hull: L={model.L:.2f} m, V={hyd0['vol_m3']*1e3:.2f} L "
                f"(mass={mass_target:.2f} kg), S_wet={hyd0['s_wet_m2']:.4f} m^2, GM_T={hyd0['gm_t_m']*1e3:.1f} mm, "
                f"Fn=0.30 (U={u_w:.3f} m/s, Cf={cf_ittc*1e3:.3f}e-3)"
            )

            vol_target = mass_target / RHO
            w_gm_pen = 8.0e4    # Stiff stability floor penalty: keeps GM_T >= gm_min across all iterates
            w_vol_pen = 120.0   # Keeps design waterline z_wl_eq centered near z = 0 (no float-up cheat!)

            def eval_aux_penalties(hyd: dict[str, float]) -> tuple[float, float, float]:
                r_fric = q_dyn * cf_ittc * hyd["s_wet_m2"]
                gm_viol = max(0.0, gm_min - hyd["gm_t_m"])
                pen_gm = w_gm_pen * (gm_viol ** 2)
                vol_rel = (hyd["vol_z0_m3"] - vol_target) / vol_target
                pen_vol = w_vol_pen * (vol_rel ** 2)
                return r_fric, pen_gm, pen_vol

            def eval_primal(theta: np.ndarray, pcg_tol: float = 1e-8, conv_tol: float = 1e-7) -> dict[str, Any]:
                ctrl = model.solve_controls(theta)
                brick, f_hits, c_hits, bake_ms = model.bake_brick_with_hits(ctrl)
                hyd = model.eval_hydrostatics_and_swet(ctrl, target_vol_m3=vol_target)
                arrs, dims = make_steady_2dof_args(
                    gc_w, fc_w, x_w, wsigw, Aw, k_invw, Vyw, Vyinvw, nu_mw,
                    h_w, u_w, 1.0, 0.70, mass_target, hyd["a_wp_m2"], hyd["i_l_m4"], (nwx, nwy, nwz),
                    pcg_tol, 20000, conv_tol, 80, 0.0, 0.0, brick, (0.0, 0.0, 0.0),
                )
                out, p_ms, _, flt = runner_2dof.run("hw_grad_steady_2dof_wave_drag_f64", arrs, dims)
                assert flt == 0, f"2DOF wave drag fault={flt:#x}"
                r_wave = float(out[0])
                r_fric, pen_gm, pen_vol = eval_aux_penalties(hyd)
                r_total = r_wave + r_fric
                obj = r_total + pen_gm + pen_vol
                return {
                    "obj": obj, "R_total_N": r_total, "R_wave_N": r_wave, "R_fric_N": r_fric,
                    "pen_gm": pen_gm, "pen_vol": pen_vol,
                    "gm_t_mm": hyd["gm_t_m"] * 1e3, "s_wet_m2": hyd["s_wet_m2"],
                    "vol_L": hyd["vol_m3"] * 1e3, "vol_z0_L": hyd["vol_z0_m3"] * 1e3,
                    "z_wl_eq_mm": hyd["z_wl_eq_m"] * 1e3,
                    "a_wp_m2": hyd["a_wp_m2"], "i_l_m4": hyd["i_l_m4"],
                    "g_wave": None, "g_tot": None,
                    "ctrl": ctrl, "brick": brick, "f_hits": f_hits, "c_hits": c_hits,
                    "arrs": arrs, "dims": dims,
                    "bake_ms": bake_ms, "primal_ms": p_ms, "vjp_ms": 0.0,
                }

            def attach_grad(theta: np.ndarray, st: dict[str, Any]) -> dict[str, Any]:
                t_v0 = time.perf_counter()
                v_out, _, _, fv = runner_2dof.run(
                    "hw_grad_steady_2dof_wave_drag_f64.vjp",
                    st["arrs"] + [np.array([1.0])],
                    st["dims"],
                )
                assert fv == 0, f"2DOF wave VJP fault={fv:#x}"
                P_len = len(st["brick"]["pool_f64"])
                C_len = len(st["brick"]["coarse_f64"])
                d_coarse = v_out[-(11 + 13 + C_len) : -(11 + 13)]
                d_pool = v_out[-(11 + 13 + C_len + P_len) : -(11 + 13 + C_len)]
                d_ctrl_vn = model.pullback_brick_to_controls(st["f_hits"], st["c_hits"], d_pool, d_coarse)
                g_wave = model.vjp_controls_to_theta(theta, d_ctrl_vn)
                vjp_ms = (time.perf_counter() - t_v0) * 1000.0

                # Fast algebraic sensitivity of S_wet + GM_T + vol_z0 penalties (< 5 ms total, zero CFD calls!)
                g_aux = np.zeros(6, dtype=np.float64)
                eps_a = 1e-4
                for k in range(6):
                    tp = theta.copy(); tp[k] += eps_a
                    tm = theta.copy(); tm[k] -= eps_a
                    hp = model.eval_hydrostatics_and_swet(model.solve_controls(tp), target_vol_m3=vol_target)
                    hm = model.eval_hydrostatics_and_swet(model.solve_controls(tm), target_vol_m3=vol_target)
                    fp = sum(eval_aux_penalties(hp))
                    fm = sum(eval_aux_penalties(hm))
                    g_aux[k] = (fp - fm) / (2.0 * eps_a)
                st["g_wave"] = g_wave
                st["g_tot"] = g_wave + g_aux
                st["vjp_ms"] = vjp_ms
                return st

            def eval_wave_and_grad(theta: np.ndarray, need_grad: bool = True, pcg_tol: float = 1e-8, conv_tol: float = 1e-7):
                st = eval_primal(theta, pcg_tol=pcg_tol, conv_tol=conv_tol)
                return attach_grad(theta, st) if need_grad else st

            # --- Stage A: Verify Full 4-Stage Composite `@grad` Chain vs Central FD ---
            print("\n=== Stage A: End-to-End 4-Stage Composite `@grad` Verification vs Central FD ===")
            theta_chk = np.array([0.04, -0.06, 0.03, -0.04, 0.03, 0.05], dtype=np.float64)
            res_chk = eval_wave_and_grad(theta_chk, need_grad=True, pcg_tol=1e-11, conv_tol=1e-10)
            fd_checks = {}
            eps_fd = 2.0e-4
            for k, pname in enumerate(PARAM_NAMES):
                tp = theta_chk.copy(); tp[k] += eps_fd
                tm = theta_chk.copy(); tm[k] -= eps_fd
                rp = eval_wave_and_grad(tp, need_grad=False, pcg_tol=1e-11, conv_tol=1e-10)["R_wave_N"]
                rm = eval_wave_and_grad(tm, need_grad=False, pcg_tol=1e-11, conv_tol=1e-10)["R_wave_N"]
                g_fd = (rp - rm) / (2.0 * eps_fd)
                g_ad = float(res_chk["g_wave"][k])
                rel = abs(g_ad - g_fd) / max(abs(g_fd), 1e-6)
                fd_checks[pname] = {"ad": g_ad, "fd": g_fd, "rel_err": rel}
                print(f"  dR_wave/d({pname:12s}): AD={g_ad:+.6f} vs FD={g_fd:+.6f} (rel_err={rel:.2e})")
                assert rel < 5e-2, f"Composite AD vs FD mismatch on {pname}: rel={rel:.2e}"

            # --- Stage B: Closed-Loop Projected Gradient Optimization ---
            print("\n=== Stage B: Closed-Loop Fixed-Displacement Variational B-Spline Optimization ===")
            theta_cur = theta0.copy()
            cur = eval_wave_and_grad(theta_cur, need_grad=True)
            history: list[dict[str, Any]] = []

            def log_iter(it: int, st: dict[str, Any], th: np.ndarray) -> None:
                rec = {
                    "iter": it,
                    "R_total_N": round(st["R_total_N"], 5),
                    "R_wave_N": round(st["R_wave_N"], 5),
                    "R_fric_N": round(st["R_fric_N"], 5),
                    "gm_t_mm": round(st["gm_t_mm"], 2),
                    "z_wl_eq_mm": round(st["z_wl_eq_mm"], 2),
                    "s_wet_m2": round(st["s_wet_m2"], 4),
                    "grad_norm": round(float(np.linalg.norm(st["g_tot"])), 4),
                    "theta": [round(float(x), 5) for x in th],
                    "bake_ms": round(st["bake_ms"], 1),
                    "primal_ms": round(st["primal_ms"], 1),
                    "vjp_ms": round(st["vjp_ms"], 1),
                }
                history.append(rec)
                print(
                    f"  iter {it:2d}: R_T={st['R_total_N']:.4f} N (R_w={st['R_wave_N']:.4f}, R_f={st['R_fric_N']:.4f}) | "
                    f"GM_T={st['gm_t_mm']:.1f} mm (floor {gm_min*1e3:.1f}) | z_wl={st['z_wl_eq_mm']:+.1f} mm | "
                    f"|g|={rec['grad_norm']:.3f} | bake={st['bake_ms']:.0f}ms, 2DOF={st['primal_ms']:.0f}ms, VJP={st['vjp_ms']:.0f}ms"
                )

            log_iter(0, cur, theta_cur)
            base_state = cur

            # Projected BFGS with Armijo backtracking (glides smoothly along the constant-volume & GM_T manifold!)
            H_inv = 0.08 * np.eye(6, dtype=np.float64)
            I6 = np.eye(6, dtype=np.float64)
            for it in range(1, args.iters + 1):
                g = cur["g_tot"]
                p = -(H_inv @ g)
                # Zero out components pointing outside active box bounds
                at_lo = (theta_cur <= PARAM_BOUNDS[:, 0] + 1e-9) & (p < 0.0)
                at_hi = (theta_cur >= PARAM_BOUNDS[:, 1] - 1e-9) & (p > 0.0)
                p = np.where(at_lo | at_hi, 0.0, p)
                if float(np.dot(g, p)) >= -1e-12:
                    H_inv = 0.08 * I6.copy()
                    p = -0.08 * g
                    p = np.where(at_lo | at_hi, 0.0, p)
                p_inf = float(np.max(np.abs(p)))
                if p_inf > 0.22:
                    p = p * (0.22 / p_inf)
                if p_inf < 1e-5:
                    print(f"  Converged at iter {it - 1} (projected gradient vanished).")
                    break

                alpha = 1.0
                accepted = False
                for _ in range(9):
                    cand = np.clip(theta_cur + alpha * p, PARAM_BOUNDS[:, 0], PARAM_BOUNDS[:, 1])
                    if float(np.linalg.norm(cand - theta_cur)) < 1e-5:
                        break
                    st_try = eval_primal(cand)
                    if st_try["obj"] < cur["obj"] - 1e-5 and st_try["gm_t_mm"] >= gm_min * 1e3 - 0.5:
                        # Reuse accepted primal state — run VJP only (zero duplicate primal solve!)
                        st_full = attach_grad(cand, st_try)
                        s_vec = cand - theta_cur
                        y_vec = st_full["g_tot"] - g
                        sy = float(np.dot(s_vec, y_vec))
                        if sy > 1e-10 * float(np.linalg.norm(s_vec)) * float(np.linalg.norm(y_vec)):
                            rho_b = 1.0 / sy
                            v_mat = I6 - rho_b * np.outer(s_vec, y_vec)
                            H_inv = v_mat @ H_inv @ v_mat.T + rho_b * np.outer(s_vec, s_vec)
                        theta_cur = cand
                        cur = st_full
                        accepted = True
                        break
                    alpha *= 0.5
                if not accepted:
                    # One fallback steepest-descent step if BFGS curvature stalled on a bound
                    p_sd = -0.05 * g
                    p_sd = np.where(at_lo | at_hi, 0.0, p_sd)
                    cand = np.clip(theta_cur + p_sd, PARAM_BOUNDS[:, 0], PARAM_BOUNDS[:, 1])
                    if float(np.linalg.norm(cand - theta_cur)) >= 1e-5:
                        st_try = eval_primal(cand)
                        if st_try["obj"] < cur["obj"] - 1e-5 and st_try["gm_t_mm"] >= gm_min * 1e3 - 0.5:
                            theta_cur = cand
                            cur = attach_grad(cand, st_try)
                            H_inv = 0.08 * I6.copy()
                            accepted = True
                if not accepted:
                    print(f"  Converged at iter {it - 1} (no further feasible descent).")
                    break
                log_iter(it, cur, theta_cur)

            d_rt_pct = (cur["R_total_N"] - base_state["R_total_N"]) / base_state["R_total_N"] * 100.0
            d_rw_pct = (cur["R_wave_N"] - base_state["R_wave_N"]) / base_state["R_wave_N"] * 100.0
            print(
                f"\n  Optimization summary: R_total = {base_state['R_total_N']:.4f} -> {cur['R_total_N']:.4f} N ({d_rt_pct:+.1f}%), "
                f"R_wave = {base_state['R_wave_N']:.4f} -> {cur['R_wave_N']:.4f} N ({d_rw_pct:+.1f}%), "
                f"GM_T = {base_state['gm_t_mm']:.1f} -> {cur['gm_t_mm']:.1f} mm (floor {gm_min*1e3:.1f} mm), "
                f"z_wl_eq = {cur['z_wl_eq_mm']:+.2f} mm"
            )
            assert cur["R_total_N"] < base_state["R_total_N"] - 0.05, "Expected significant total drag reduction"
            assert cur["gm_t_mm"] >= gm_min * 1e3 - 0.5, f"GM_T violated stability floor: {cur['gm_t_mm']:.2f} < {gm_min*1e3:.2f} mm"
            assert all(h["gm_t_mm"] > 0.0 for h in history), "Detected hydrostatically unstable (GM_T <= 0) iterate"

            # --- Stage C: Independent PR #99 Metal GPU Steady Solver Cross-Check ---
            pr99_check = None
            if not args.no_pr99:
                print("\n=== Stage C: Independent PR #99 Metal Steady Solver Cross-Check ===")
                from hullwave_py_helpers import solve_steady_anderson
                from validate_hullwave_surface import (
                    MetalSurfaceSteadySolver,
                    build_metal_surface_lib,
                    make_wigley_tris,
                )
                with tempfile.TemporaryDirectory(prefix="pr99_vbs_opt_") as mdir:
                    lib99 = build_metal_surface_lib(lam_bin, mdir)
                    dummy_tris = make_wigley_tris()
                    pr99_res = {}
                    for label, st in (("baseline", base_state), ("optimized", cur)):
                        br = dict(st["brick"])
                        br["pool_f32"] = br["pool_f64"].astype(np.float32)
                        br["coarse_f32"] = br["coarse_f64"].astype(np.float32)
                        solver = MetalSurfaceSteadySolver(
                            lib99, x_w, y_w, sig_w, h_w, nu_w, br, dummy_tris, u_w,
                            xG0=(0.0, 0.0, 0.0), upwind=1.0, rtol=1e-7, max_it=80,
                            use_cross=1, has_hull=True, use_surface_forces=False,
                        )
                        try:
                            r99 = solve_steady_anderson(
                                solver, free_heave_pitch=True, mass=mass_target,
                                A_wp=st["a_wp_m2"], I_L=st["i_l_m4"],
                                maxiter=40, tol=1e-5, rtol=1e-4,
                            )
                        finally:
                            solver.close()
                        assert r99["converged"], f"PR #99 Metal steady failed to converge on {label}: {r99}"
                        pr99_res[label] = {
                            "converged": bool(r99["converged"]),
                            "iters": int(r99.get("iters", 0)),
                            "rms": float(r99.get("rms", 0.0)),
                            "R_wave_N": round(float(r99["R"]), 5),
                            "R_total_N": round(float(r99["R"]) + st["R_fric_N"], 5),
                            "sinkage_mm": round(float(r99["z"]) * 1e3, 3),
                            "trim_deg": round(math.degrees(float(r99["pitch"])), 4),
                        }
                    pct99_w = (pr99_res["optimized"]["R_wave_N"] - pr99_res["baseline"]["R_wave_N"]) / pr99_res["baseline"]["R_wave_N"] * 100.0
                    pct99_t = (pr99_res["optimized"]["R_total_N"] - pr99_res["baseline"]["R_total_N"]) / pr99_res["baseline"]["R_total_N"] * 100.0
                    pr99_res["delta_R_wave_pct"] = round(pct99_w, 2)
                    pr99_res["delta_R_total_pct"] = round(pct99_t, 2)
                    pr99_check = pr99_res
                    print(
                        f"  PR #99 Metal 2DOF: R_wave = {pr99_res['baseline']['R_wave_N']:.4f} -> {pr99_res['optimized']['R_wave_N']:.4f} N ({pct99_w:+.1f}%), "
                        f"R_total = {pr99_res['baseline']['R_total_N']:.4f} -> {pr99_res['optimized']['R_total_N']:.4f} N ({pct99_t:+.1f}%) | "
                        f"sink={pr99_res['baseline']['sinkage_mm']:+.2f}->{pr99_res['optimized']['sinkage_mm']:+.2f} mm, "
                        f"trim={pr99_res['baseline']['trim_deg']:+.3f}->{pr99_res['optimized']['trim_deg']:+.3f} deg "
                        f"(iters={pr99_res['baseline']['iters']}/{pr99_res['optimized']['iters']}, rms={pr99_res['baseline']['rms']:.1e}/{pr99_res['optimized']['rms']:.1e})"
                    )
                    assert pr99_res["optimized"]["R_wave_N"] < pr99_res["baseline"]["R_wave_N"] - 0.05

            # --- Stage D: Zero-Tessellation AP214 STEP Export, Watertight STL, SVG & 4x SSAA Turntable ---
            print("\n=== Stage D: Zero-Tessellation AP214 NURBS STEP Export, STL, SVG & GPU Video ===")
            cad_dir = os.path.join(ROOT, "validation", "cad")
            os.makedirs(cad_dir, exist_ok=True)
            step_base_path = os.path.join(cad_dir, "hull_vbs_grad_opt_baseline.step")
            step_opt_path = os.path.join(cad_dir, "hull_vbs_grad_opt_final.step")
            stl_opt_path = os.path.join(cad_dir, "hull_vbs_grad_opt_final.stl")

            sa_base = export_vbs_hull_step_plusx(base_state["ctrl"], model.uK, model.vK, "hull_vbs_grad_opt_baseline", step_base_path)
            sa_opt = export_vbs_hull_step_plusx(cur["ctrl"], model.uK, model.vK, "hull_vbs_grad_opt_final", step_opt_path)
            stl_opt = export_watertight_stl_plusx(plugin, cur["ctrl"], model.uK, model.vK, stl_opt_path)
            print(
                f"  STEP baseline: chi={sa_base['solids'][0]['chi']}, seam={sa_base['max_bspline_seam_dev_mm']:.1e} mm ({sa_base['file_bytes']//1024} KB)\n"
                f"  STEP final:    chi={sa_opt['solids'][0]['chi']}, seam={sa_opt['max_bspline_seam_dev_mm']:.1e} mm ({sa_opt['file_bytes']//1024} KB)\n"
                f"  STL final:     open={stl_opt['open_edges']}, non_manifold={stl_opt['non_manifold_edges']}, V={stl_opt['volume_m3']*1e3:.2f} L"
            )

            render_opt_svg(
                model, base_state["ctrl"], cur["ctrl"],
                base_state["z_wl_eq_mm"] * 1e-3, cur["z_wl_eq_mm"] * 1e-3,
                history, SVG_OUT,
            )
            print(f"  Saved 4-panel SVG -> {os.path.relpath(SVG_OUT, ROOT)}")

            video_info = None
            if not args.no_video and plugin.has_metal:
                from export_hull_cad_step_and_bridge import bake_two_level_sdf_brick_via_lamp
                from render_validation_videos import _pack_raymarch_and_encode, compile_mp4_raymarcher

                bwork = user_work_dir("hull_vbs_grad_opt_video")
                bbase = os.path.join(bwork, "hull_opt_final")
                bake_two_level_sdf_brick_via_lamp(
                    plugin, cur["ctrl"], model.uK, model.vK, bbase,
                    v_chine=None, h_fine=0.010, h_coarse=0.040,
                    cap_deck=1, cap_transom=0, cap_bow=1, backend="metal",
                )
                rm_bin = compile_mp4_raymarcher()
                n_frames = 96
                frames_meta = []
                for k in range(n_frames):
                    frac = k / float(n_frames)
                    az = math.radians(-135.0 + 360.0 * frac)
                    dist = 2.25
                    eye = (dist * math.cos(az), dist * math.sin(az), 0.48 + 0.12 * math.sin(2.0 * math.pi * frac))
                    frames_meta.append({
                        "cg": (0.0, 0.0, 0.07), "pivot": (0.0, 0.0, 0.0), "quat": (1.0, 0.0, 0.0, 0.0), "demi": 0.0,
                        "eye": eye, "look": (0.0, 0.0, 0.03), "tan_half_fov": 0.35,
                        "world_travel": 0.0, "ship_L": 2.0, "ref_dir": 1.0, "show_refs": False,
                    })
                wnx, wny = 16, 16
                wave_cfg = {
                    "nx": wnx, "ny": wny, "origin_x": -18.0, "origin_y": -18.0,
                    "dx": 36.0 / (wnx - 1), "dy": 36.0 / (wny - 1),
                    "max_amp": 0.002, "amp_scale": 1.0, "sym_y": False, "active": True,
                }
                out_mp4 = os.path.join(ROOT, "docs", "video_hull_vbs_grad_opt.mp4")
                out_png = os.path.join(ROOT, "docs", "hull_vbs_grad_opt_preview.png")
                _pack_raymarch_and_encode(
                    rm_bin, bbase, out_mp4, out_png, frames_meta, wave_cfg, np.zeros(wnx * wny, dtype=np.float32),
                    dynamic_wave=False, width=640, height=360, fps=24, ssaa=4, bitrate=1800000,
                )
                video_info = {
                    "video": os.path.relpath(out_mp4, ROOT),
                    "preview": os.path.relpath(out_png, ROOT),
                }

            summary = {
                "hull_length_m": model.L,
                "Fn": 0.30,
                "U_m_s": round(u_w, 4),
                "mass_target_kg": round(mass_target, 4),
                "gm_min_mm": round(gm_min * 1e3, 2),
                "param_names": PARAM_NAMES,
                "composite_ad_vs_fd": fd_checks,
                "baseline": history[0],
                "optimized": history[-1],
                "delta_R_total_pct": round(d_rt_pct, 2),
                "delta_R_wave_pct": round(d_rw_pct, 2),
                "history": history,
                "pr99_metal_crosscheck": pr99_check,
                "step_baseline": sa_base,
                "step_optimized": sa_opt,
                "stl_optimized": stl_opt,
                "svg": os.path.relpath(SVG_OUT, ROOT),
                "video": video_info,
            }
            os.makedirs(os.path.dirname(RESULTS_OUT), exist_ok=True)
            with open(RESULTS_OUT, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)
            print(f"Saved optimization summary -> {os.path.relpath(RESULTS_OUT, ROOT)}")


if __name__ == "__main__":
    main()
