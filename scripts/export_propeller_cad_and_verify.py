#!/usr/bin/env python3
"""
3D Propeller CAD Export (ISO 10303-21 AP214 NURBS STEP, Watertight STL, SVA PFF 2.0),
Independent Unsteady M7 VLM Cross-Check, and Live Metal GPU Raymarched Spinning Propeller
=========================================================================================

Exports `@grad`-optimized 5-blade marine propellers (`Opt-B` cruise-optimized VP1304 derivative
and `Opt-A` from-scratch Betz/Lerbs design from `validation/results/demo_propeller_grad_opt.json`)
directly to industry-standard CAD & CFD formats with zero external CAD library dependencies:

  1. ISO 10303-21 AP214 NURBS B-Rep STEP (`validation/cad/prop_grad_opt_{b,a}.step`):
       - Exact clamped cubic B-spline interpolation (`B_SPLINE_SURFACE_WITH_KNOTS`) for every
         blade face (Suction, Pressure, finite-thickness TE strip, Root cap, Tip cap) and
         hub/spinner assembly (2 revolved half-shells + 2 planar end caps).
       - 6 closed, orientable `MANIFOLD_SOLID_BREP` solids (5 blades + hub/spinner) in mm,
         with exact shared `B_SPLINE_CURVE_WITH_KNOTS` edge curves (< 1e-12 mm sewing error),
         Euler characteristic chi = V - E + F = 2 per solid, and built-in STEP self-audit.
  2. Watertight Binary STL (`validation/cad/prop_grad_opt_{b,a}.stl`):
       - Verified watertight (0 open edges, 0 non-manifold edges, positive enclosed volume).
  3. SVA PFF 2.0 Blade Table (`validation/cad/prop_grad_opt_{b,a}.pff`):
       - Standard 12-radius x 43-station format matching `case2_PPTC.PFF`.
  4. Independent Unsteady Rotating M7 VLM Cross-Check (`lam_hullwave/hullwave_vlm.lay`):
       - Parses the exported `.pff` back from disk and runs the unmodified full-5-blade
         unsteady M7 VLM solver across J = 0.6..1.4 against baseline `PPTC VP1304`.
  5. Direct-Mesh `SDFBrick` Bake (`sym_axis = -1`, full 3D asymmetric exact mesh SDF) +
     Live Metal GPU 4x SSAA Raymarched Spinning 3D Propeller Video (`docs/video_propeller_grad_opt_b.mp4`).

Usage:
  python3 scripts/export_propeller_cad_and_verify.py
  python3 scripts/export_propeller_cad_and_verify.py --no-video
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import struct
import sys
import time
from collections import defaultdict
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))


# ============================================================================
# 1. Pure-NumPy Clamped Cubic B-Spline Interpolation (Exact Surface & Curve Fit)
# ============================================================================

def _bspline_basis_row(t: float, p: int, knots: np.ndarray, n_ctrl: int) -> np.ndarray:
    """Evaluate all `n_ctrl` B-spline basis functions of degree `p` at parameter `t` (Cox-de Boor)."""
    N = np.zeros(n_ctrl, dtype=np.float64)
    if t >= knots[-1]:
        N[-1] = 1.0
        return N
    if t <= knots[0]:
        N[0] = 1.0
        return N
    # Degree 0
    for i in range(n_ctrl):
        if knots[i] <= t < knots[i + 1]:
            N[i] = 1.0
            break
    # Elevate degree 1..p
    for d in range(1, p + 1):
        N_next = np.zeros(n_ctrl, dtype=np.float64)
        for i in range(n_ctrl):
            den1 = knots[i + d] - knots[i]
            den2 = knots[i + d + 1] - knots[i + 1]
            v = 0.0
            if den1 > 1e-15 and N[i] != 0.0:
                v += ((t - knots[i]) / den1) * N[i]
            if den2 > 1e-15 and i + 1 < n_ctrl and N[i + 1] != 0.0:
                v += ((knots[i + d + 1] - t) / den2) * N[i + 1]
            N_next[i] = v
        N = N_next
    return N


def make_clamped_knots(params: np.ndarray, degree: int) -> tuple[np.ndarray, list[int], list[float]]:
    """Build clamped knot vector by averaging interior parameters (Piegl & Tiller Eq. 9.8)."""
    n = len(params)
    p = min(degree, n - 1)
    m_int = n - p - 1
    interior = []
    for j in range(1, m_int + 1):
        interior.append(float(np.mean(params[j:j + p])))
    distinct = [float(params[0])] + interior + [float(params[-1])]
    mults = [p + 1] + [1] * len(interior) + [p + 1]
    full = []
    for kv, mu in zip(distinct, mults):
        full.extend([kv] * mu)
    return np.array(full, dtype=np.float64), mults, distinct


def fit_bspline_curve(pts: np.ndarray, degree: int = 3) -> tuple[np.ndarray, int, list[int], list[float], np.ndarray]:
    """Interpolate ordered 3D points `pts` (N, 3) with an exact clamped B-spline curve."""
    pts = np.asarray(pts, dtype=np.float64)
    n = pts.shape[0]
    p = min(degree, n - 1)
    ds = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(ds)])
    tot = float(cum[-1])
    params = (cum / tot) if tot > 1e-12 else np.linspace(0.0, 1.0, n)
    knots, mults, distinct = make_clamped_knots(params, p)
    B = np.vstack([_bspline_basis_row(float(t), p, knots, n) for t in params])
    ctrl = np.linalg.solve(B, pts)
    return ctrl, p, mults, distinct, knots


def fit_bspline_surface(
    grid: np.ndarray,
    deg_u: int = 3,
    deg_v: int = 3,
    u_params: np.ndarray | None = None,
    v_params: np.ndarray | None = None,
) -> dict:
    """
    Exact tensor-product clamped B-spline surface interpolation of 3D point grid `(Nu, Nv, 3)`.
    Returns control net `ctrl` (Nu, Nv, 3), degrees, knot multiplicities, and distinct knots.
    """
    grid = np.asarray(grid, dtype=np.float64)
    Nu, Nv, _ = grid.shape
    pu = min(deg_u, Nu - 1)
    pv = min(deg_v, Nv - 1)
    if u_params is None:
        # Average chord-length parameterization across v rows
        u_acc = np.zeros(Nu, dtype=np.float64)
        for j in range(Nv):
            ds = np.linalg.norm(np.diff(grid[:, j, :], axis=0), axis=1)
            cum = np.concatenate([[0.0], np.cumsum(ds)])
            u_acc += (cum / cum[-1]) if cum[-1] > 1e-12 else np.linspace(0.0, 1.0, Nu)
        u_params = u_acc / Nv
        u_params[0], u_params[-1] = 0.0, 1.0
    if v_params is None:
        v_acc = np.zeros(Nv, dtype=np.float64)
        for i in range(Nu):
            ds = np.linalg.norm(np.diff(grid[i, :, :], axis=0), axis=1)
            cum = np.concatenate([[0.0], np.cumsum(ds)])
            v_acc += (cum / cum[-1]) if cum[-1] > 1e-12 else np.linspace(0.0, 1.0, Nv)
        v_params = v_acc / Nu
        v_params[0], v_params[-1] = 0.0, 1.0

    uknots, umults, udist = make_clamped_knots(u_params, pu)
    vknots, vmults, vdist = make_clamped_knots(v_params, pv)
    Bu = np.vstack([_bspline_basis_row(float(t), pu, uknots, Nu) for t in u_params])
    Bv = np.vstack([_bspline_basis_row(float(t), pv, vknots, Nv) for t in v_params])

    ctrl = np.zeros_like(grid)
    for k in range(3):
        tmp = np.linalg.solve(Bu, grid[:, :, k])
        ctrl[:, :, k] = np.linalg.solve(Bv, tmp.T).T
    return {
        "ctrl": ctrl,
        "deg_u": pu, "umults": umults, "udist": udist, "uknots": uknots,
        "deg_v": pv, "vmults": vmults, "vdist": vdist, "vknots": vknots,
    }


def eval_bspline_surface(surf: dict, u: float, v: float) -> np.ndarray:
    ctrl = surf["ctrl"]
    Nu, Nv, _ = ctrl.shape
    bu = _bspline_basis_row(u, surf["deg_u"], surf["uknots"], Nu)
    bv = _bspline_basis_row(v, surf["deg_v"], surf["vknots"], Nv)
    return np.einsum("i,j,ijk->k", bu, bv, ctrl)


def eval_bspline_curve(ctrl: np.ndarray, deg: int, knots: np.ndarray, t: float) -> np.ndarray:
    b = _bspline_basis_row(t, deg, knots, ctrl.shape[0])
    return b @ ctrl


# ============================================================================
# 2. Smooth 3D Propeller Solid Geometry from `@grad` Radial Design
# ============================================================================

def natural_cubic_spline_eval(x_kn: np.ndarray, y_kn: np.ndarray, x_q: np.ndarray) -> np.ndarray:
    """Exact natural cubic spline interpolation (pure NumPy, linear extrapolation outside range)."""
    x = np.asarray(x_kn, dtype=np.float64)
    y = np.asarray(y_kn, dtype=np.float64)
    n = len(x)
    h = np.diff(x)
    A = np.zeros((n, n), dtype=np.float64)
    rhs = np.zeros(n, dtype=np.float64)
    A[0, 0] = 1.0
    A[-1, -1] = 1.0
    for i in range(1, n - 1):
        A[i, i - 1] = h[i - 1]
        A[i, i] = 2.0 * (h[i - 1] + h[i])
        A[i, i + 1] = h[i]
        rhs[i] = 3.0 * ((y[i + 1] - y[i]) / h[i] - (y[i] - y[i - 1]) / h[i - 1])
    c = np.linalg.solve(A, rhs)
    b = (y[1:] - y[:-1]) / h - h * (2.0 * c[:-1] + c[1:]) / 3.0
    d = (c[1:] - c[:-1]) / (3.0 * h)

    xq = np.asarray(x_q, dtype=np.float64)
    out = np.empty_like(xq)
    for k, xv in enumerate(xq):
        if xv <= x[0]:
            out[k] = y[0] + b[0] * (xv - x[0])
        elif xv >= x[-1]:
            slope_end = b[-1] + 2.0 * c[-2] * h[-1] + 3.0 * d[-1] * h[-1] * h[-1]
            out[k] = y[-1] + slope_end * (xv - x[-1])
        else:
            idx = int(np.searchsorted(x, xv)) - 1
            idx = max(0, min(n - 2, idx))
            dx = xv - x[idx]
            out[k] = y[idx] + dx * (b[idx] + dx * (c[idx] + dx * d[idx]))
    return out


def load_vp1304_reference():
    path = os.path.join(ROOT, "validation", "literature", "pptc_vp1304_propeller.json")
    with open(path, "r", encoding="utf-8") as f:
        ds = json.load(f)
    secs = ds["geometry"]["radial_summary_and_sections_pff"]
    # Extract normalized thickness envelope tau(s) from mid-blade r/R=0.70 section
    sec70 = min(secs, key=lambda s: abs(s["r_over_R"] - 0.70))
    st = np.array(sec70["stations_s_suction_pressure_mm"], dtype=np.float64)
    s_raw = st[:, 0]
    s_norm = np.clip((s_raw - s_raw[0]) / max(s_raw[-1] - s_raw[0], 1e-12), 0.0, 1.0)
    thick_raw = np.maximum(st[:, 1] - st[:, 2], 0.0)
    order = np.argsort(s_norm)
    s_u, idx_u = np.unique(s_norm[order], return_index=True)
    tau_u = thick_raw[order][idx_u] / max(float(np.max(thick_raw)), 1e-9)
    # Ensure exact zero at LE (s=0) and smooth non-flaring CNC trailing-edge taper
    tau_u[0] = 0.0
    tau_u = np.maximum(tau_u, 0.03 * s_u)
    return ds, s_u, tau_u


def wrap_cyl_point_mm(r_mm: float, s: float, p_mm: float, c_mm: float, fmax_mm: float, skew_mm: float, rake_mm: float, y_surf_mm: float, theta_b: float) -> np.ndarray:
    """Wrap blade surface point `(r, s, y_surf)` onto 3D cylinder in mm (matching `prop_vlm_grad.lay`)."""
    beta = math.atan2(p_mm, 2.0 * math.pi * r_mm)
    sinB, cosB = math.sin(beta), math.cos(beta)
    xi = (s - 0.5) * c_mm + skew_mm
    x_cyl = rake_mm + xi * sinB - y_surf_mm * cosB
    s_th = -xi * cosB - y_surf_mm * sinB
    th = theta_b + s_th / r_mm
    return np.array([x_cyl, r_mm * math.sin(th), r_mm * math.cos(th)], dtype=np.float64)


def build_propeller_3d_surfaces(
    design_opt: dict,
    vp_ds: dict,
    s_tau: np.ndarray,
    tau_env: np.ndarray,
    use_vp_skew_rake: bool = True,
    nu_chord: int = 21,
    nv_span: int = 15,
) -> dict:
    """
    Build smooth 3D blade suction & pressure point grids (mm) for all Z blades plus
    the hub + conical spinner profile.

    All dimensions are in millimetres (`D = 250.0 mm`, `R = 125.0 mm`, `r_hub = 37.5 mm`).
    Blade root starts at `r_root = 0.275 * R` (inside the `0.30 * R` hub cylinder) so the
    blades seat solidly into the hub with zero gap.
    """
    D_mm = float(vp_ds["particulars"]["diameter_m"]) * 1000.0
    R_mm = 0.5 * D_mm
    Z = int(vp_ds["particulars"]["num_blades_Z"])
    r_hub_mm = 0.5 * float(vp_ds["particulars"]["hub_diameter_m"]) * 1000.0

    r_kn = np.array(design_opt["r_over_R"], dtype=np.float64)
    pD_kn = np.array(design_opt["pitchD"], dtype=np.float64)
    cC_kn = np.array(design_opt["camberC"], dtype=np.float64)
    chD_kn = np.array(design_opt["chordD"], dtype=np.float64)
    thD_kn = np.array(design_opt["thickD"], dtype=np.float64)

    secs = vp_ds["geometry"]["radial_summary_and_sections_pff"]
    r_vp = np.array([s["r_over_R"] for s in secs], dtype=np.float64)
    c_vp = np.array([s["chord_mm"] for s in secs], dtype=np.float64)
    le_vp = np.array([s["dist_leading_edge_mm"] for s in secs], dtype=np.float64)
    rk_vp = np.array([s["rake_mm"] for s in secs], dtype=np.float64)
    sk_vp = 0.5 * c_vp - le_vp

    # Radial stations: start slightly inside hub (0.275 R) so blades embed cleanly into hub
    eta_v = np.linspace(0.0, 1.0, nv_span)
    r_fracs = 0.275 + (0.996 - 0.275) * np.sin(0.5 * math.pi * eta_v)
    r_mm_arr = r_fracs * R_mm

    # Cosine-clustered chordwise stations s in [0, 1] for crisp leading-edge curvature
    beta_u = np.linspace(0.0, math.pi, nu_chord)
    s_arr = 0.5 * (1.0 - np.cos(beta_u))
    s_arr[0], s_arr[-1] = 0.0, 1.0
    tau_arr = np.interp(s_arr, s_tau, tau_env)
    tau_arr[0] = 0.0
    tau_arr = np.maximum(tau_arr, 0.04 * s_arr)  # Smooth monotone CNC trailing-edge floor (no single-station flare)

    p_mm_arr = np.clip(natural_cubic_spline_eval(r_kn, pD_kn, r_fracs), 0.55, 2.50) * D_mm
    c_mm_arr = np.clip(natural_cubic_spline_eval(r_kn, chD_kn, r_fracs), 0.08, 0.55) * D_mm
    f_c_arr = np.clip(natural_cubic_spline_eval(r_kn, cC_kn, r_fracs), 0.0, 0.06)
    t_mm_arr = np.clip(natural_cubic_spline_eval(r_kn, thD_kn, r_fracs), 0.005, 0.08) * D_mm
    if use_vp_skew_rake:
        sk_mm_arr = np.interp(r_fracs, r_vp, sk_vp)
        rk_mm_arr = np.interp(r_fracs, r_vp, rk_vp)
    else:
        sk_mm_arr = np.zeros_like(r_fracs)
        rk_mm_arr = np.zeros_like(r_fracs)

    # Blade 0 suction (Nu, Nv, 3) and pressure (Nu, Nv, 3) point grids in mm
    suc_b0 = np.zeros((nu_chord, nv_span, 3), dtype=np.float64)
    prs_b0 = np.zeros((nu_chord, nv_span, 3), dtype=np.float64)
    for j in range(nv_span):
        r_m = float(r_mm_arr[j])
        p_m = float(p_mm_arr[j])
        c_m = float(c_mm_arr[j])
        f_m = float(f_c_arr[j]) * c_m
        t_m = float(t_mm_arr[j])
        sk_m = float(sk_mm_arr[j])
        rk_m = float(rk_mm_arr[j])
        for i in range(nu_chord):
            s = float(s_arr[i])
            y_cam = f_m * 4.0 * s * (1.0 - s)
            # Smoothly blend min 0.25 mm half-TE thickness along aft chord (zero TE flare / spline overshoot)
            half_t = max(0.5 * t_m * float(tau_arr[i]), 0.25 * (s * s))
            suc_b0[i, j] = wrap_cyl_point_mm(r_m, s, p_m, c_m, f_m, sk_m, rk_m, y_cam + half_t, 0.0)
            prs_b0[i, j] = wrap_cyl_point_mm(r_m, s, p_m, c_m, f_m, sk_m, rk_m, y_cam - half_t, 0.0)

    # Generate all Z rotated blade copies via exact x-axis rotation
    blades = []
    for b in range(Z):
        th = 2.0 * math.pi * b / Z
        ct, st = math.cos(th), math.sin(th)

        def rot_grid(g):
            out = np.empty_like(g)
            out[:, :, 0] = g[:, :, 0]
            out[:, :, 1] = g[:, :, 1] * ct - g[:, :, 2] * st
            out[:, :, 2] = g[:, :, 1] * st + g[:, :, 2] * ct
            return out

        blades.append({"suction": rot_grid(suc_b0), "pressure": rot_grid(prs_b0), "blade_idx": b})

    # Smooth hub cylinder + aft conical spinner profile `(x_mm, r_mm)`
    # Forward face at x = -52 mm (shaft mounting plane), barrel r = 37.5 mm over blades,
    # smooth ogive/spinner cone tapering aft to x = +62 mm, r_nose = 6.0 mm.
    hub_x = np.array([-52.0, -40.0, -20.0, 0.0, 18.0, 30.0, 42.0, 52.0, 58.0, 62.0], dtype=np.float64)
    hub_r = np.array([r_hub_mm, r_hub_mm, r_hub_mm, r_hub_mm, r_hub_mm, 35.5, 30.0, 22.0, 14.0, 6.0], dtype=np.float64)

    return {
        "D_mm": D_mm, "R_mm": R_mm, "Z": Z, "r_hub_mm": r_hub_mm,
        "r_fracs": r_fracs, "r_mm": r_mm_arr, "s_arr": s_arr, "tau_arr": tau_arr,
        "p_mm": p_mm_arr, "c_mm": c_mm_arr, "f_c": f_c_arr, "t_mm": t_mm_arr,
        "sk_mm": sk_mm_arr, "rk_mm": rk_mm_arr,
        "blades": blades,
        "hub_profile_xr": (hub_x, hub_r),
    }


# ============================================================================
# 3. Pure-Python ISO 10303-21 AP214 NURBS B-Rep STEP Exporter + Auditor
# ============================================================================

class StepAP214Writer:
    """Standards-compliant ISO 10303-21 AP214 (`AUTOMOTIVE_DESIGN`) NURBS B-Rep writer in mm."""

    def __init__(
        self,
        name: str,
        description: str = "Laminate @grad Optimized 5-Blade Marine Propeller (mm)",
        product_description: str = "Laminate @grad Optimized Marine Propeller",
    ):
        self.name = name
        self.description = description
        self.product_description = product_description
        self._next_id = 1
        self._lines: list[str] = []

    def add(self, entity_str: str) -> int:
        eid = self._next_id
        self._next_id += 1
        self._lines.append(f"#{eid}={entity_str};")
        return eid

    def fmt_f(self, v: float) -> str:
        if abs(v) < 1e-14:
            v = 0.0
        s = f"{v:.10G}"
        if "." not in s and "E" not in s and "e" not in s:
            s += "."
        return s

    def point(self, xyz: np.ndarray, label: str = "") -> int:
        return self.add(f"CARTESIAN_POINT('{label}',({self.fmt_f(xyz[0])},{self.fmt_f(xyz[1])},{self.fmt_f(xyz[2])}))")

    def direction(self, d: tuple[float, float, float], label: str = "") -> int:
        return self.add(f"DIRECTION('{label}',({self.fmt_f(d[0])},{self.fmt_f(d[1])},{self.fmt_f(d[2])}))")

    def axis2(self, origin: tuple[float, float, float], z_dir: tuple[float, float, float], x_dir: tuple[float, float, float], label: str = "") -> int:
        p = self.point(np.array(origin), label)
        dz = self.direction(z_dir, "")
        dx = self.direction(x_dir, "")
        return self.add(f"AXIS2_PLACEMENT_3D('{label}',#{p},#{dz},#{dx})")

    def vertex(self, xyz: np.ndarray, label: str = "") -> int:
        p = self.point(xyz, label)
        return self.add(f"VERTEX_POINT('{label}',#{p})")

    def bspline_curve(self, ctrl: np.ndarray, deg: int, mults: list[int], dist: list[float], label: str = "") -> int:
        pids = [self.point(ctrl[i]) for i in range(ctrl.shape[0])]
        pts_s = ",".join(f"#{i}" for i in pids)
        m_s = ",".join(str(m) for m in mults)
        k_s = ",".join(self.fmt_f(k) for k in dist)
        return self.add(
            f"B_SPLINE_CURVE_WITH_KNOTS('{label}',{deg},({pts_s}),.UNSPECIFIED.,.F.,.F.,({m_s}),({k_s}),.UNSPECIFIED.)"
        )

    def bspline_surface(self, surf: dict, label: str = "") -> int:
        ctrl = surf["ctrl"]
        Nu, Nv, _ = ctrl.shape
        rows = []
        for i in range(Nu):
            row_ids = [self.point(ctrl[i, j]) for j in range(Nv)]
            rows.append("(" + ",".join(f"#{pid}" for pid in row_ids) + ")")
        grid_s = ",".join(rows)
        um_s = ",".join(str(m) for m in surf["umults"])
        vm_s = ",".join(str(m) for m in surf["vmults"])
        uk_s = ",".join(self.fmt_f(k) for k in surf["udist"])
        vk_s = ",".join(self.fmt_f(k) for k in surf["vdist"])
        return self.add(
            f"B_SPLINE_SURFACE_WITH_KNOTS('{label}',{surf['deg_u']},{surf['deg_v']},({grid_s}),"
            f".UNSPECIFIED.,.F.,.F.,.F.,({um_s}),({vm_s}),({uk_s}),({vk_s}),.UNSPECIFIED.)"
        )

    def edge_curve(self, v_start: int, v_end: int, curve_id: int, label: str = "") -> int:
        return self.add(f"EDGE_CURVE('{label}',#{v_start},#{v_end},#{curve_id},.T.)")

    def advanced_face(self, surf_id: int, oriented_edges: list[tuple[int, bool]], same_sense: bool = True, label: str = "") -> int:
        oe_ids = [self.add(f"ORIENTED_EDGE('',*,*,#{eid},{'.T.' if orient else '.F.'})") for eid, orient in oriented_edges]
        loop = self.add(f"EDGE_LOOP('',({','.join(f'#{i}' for i in oe_ids)}))")
        bound = self.add(f"FACE_OUTER_BOUND('',#{loop},.T.)")
        return self.add(f"ADVANCED_FACE('{label}',(#{bound}),#{surf_id},{'.T.' if same_sense else '.F.'})")

    def add_blade_solid(self, suc: np.ndarray, prs: np.ndarray, name: str) -> tuple[int, float]:
        """
        Emit one closed, orientable 5-face `MANIFOLD_SOLID_BREP` blade solid (V=6, E=9, F=5, chi=2).
        All 5 faces share identical chordwise `u_params` and spanwise `v_params` so adjacent
        surface boundaries and shared `EDGE_CURVE`s coincide to machine precision (< 1e-12 mm).
        """
        Nu, Nv, _ = suc.shape
        # Compute shared chordwise `u_shared` (LE->TE) and spanwise `v_shared` (root->tip) params
        # averaged across suction & pressure so every incident face uses the exact same knot vector!
        u_acc = np.zeros(Nu, dtype=np.float64)
        for g in (suc, prs):
            for j in range(Nv):
                ds = np.linalg.norm(np.diff(g[:, j, :], axis=0), axis=1)
                cum = np.concatenate([[0.0], np.cumsum(ds)])
                u_acc += cum / max(float(cum[-1]), 1e-12)
        u_shared = u_acc / (2.0 * Nv)
        u_shared[0], u_shared[-1] = 0.0, 1.0
        u_rev = 1.0 - u_shared[::-1]
        u_rev[0], u_rev[-1] = 0.0, 1.0

        v_acc = np.zeros(Nv, dtype=np.float64)
        for g in (suc, prs):
            for i in range(Nu):
                ds = np.linalg.norm(np.diff(g[i, :, :], axis=0), axis=1)
                cum = np.concatenate([[0.0], np.cumsum(ds)])
                v_acc += cum / max(float(cum[-1]), 1e-12)
        v_shared = v_acc / (2.0 * Nu)
        v_shared[0], v_shared[-1] = 0.0, 1.0
        lin2 = np.array([0.0, 1.0], dtype=np.float64)

        # Surface 1: Suction (u: LE->TE, v: root->tip) -> dS/du x dS/dv = outward (+e_n)
        s_suc = fit_bspline_surface(suc, deg_u=3, deg_v=3, u_params=u_shared, v_params=v_shared)
        # Surface 2: Pressure reversed in u (u: TE->LE, v: root->tip) -> dS/du x dS/dv = outward (-e_n)
        s_prs = fit_bspline_surface(prs[::-1, :, :], deg_u=3, deg_v=3, u_params=u_rev, v_params=v_shared)
        # Surface 3: TE strip (linear u: suc_TE -> prs_TE, cubic v: root->tip) -> outward (+t_c)
        te_grid = np.stack([suc[-1, :, :], prs[-1, :, :]], axis=0)
        s_te = fit_bspline_surface(te_grid, deg_u=1, deg_v=3, u_params=lin2, v_params=v_shared)
        # Surface 4: Tip cap (cubic u: LE->TE, linear v: suc->prs) -> dS/du x dS/dv = outward (+r)
        tip_grid = np.stack([suc[:, -1, :], prs[:, -1, :]], axis=1)
        s_tip = fit_bspline_surface(tip_grid, deg_u=3, deg_v=1, u_params=u_shared, v_params=lin2)
        # Surface 5: Root cap (cubic u: LE->TE, linear v: prs->suc) -> dS/du x dS/dv = outward (-r)
        root_grid = np.stack([prs[:, 0, :], suc[:, 0, :]], axis=1)
        s_root = fit_bspline_surface(root_grid, deg_u=3, deg_v=1, u_params=u_shared, v_params=lin2)

        # Verify exact sewing (< 1e-12 mm) across all 9 shared edges between incident surfaces!
        max_dev = 0.0
        for t in np.linspace(0.0, 1.0, 17):
            max_dev = max(max_dev, float(np.linalg.norm(eval_bspline_surface(s_suc, 0.0, t) - eval_bspline_surface(s_prs, 1.0, t))))
            max_dev = max(max_dev, float(np.linalg.norm(eval_bspline_surface(s_suc, 1.0, t) - eval_bspline_surface(s_te, 0.0, t))))
            max_dev = max(max_dev, float(np.linalg.norm(eval_bspline_surface(s_prs, 0.0, t) - eval_bspline_surface(s_te, 1.0, t))))
            max_dev = max(max_dev, float(np.linalg.norm(eval_bspline_surface(s_suc, t, 1.0) - eval_bspline_surface(s_tip, t, 0.0))))
            max_dev = max(max_dev, float(np.linalg.norm(eval_bspline_surface(s_prs, 1.0 - t, 1.0) - eval_bspline_surface(s_tip, t, 1.0))))
            max_dev = max(max_dev, float(np.linalg.norm(eval_bspline_surface(s_suc, t, 0.0) - eval_bspline_surface(s_root, t, 1.0))))
            max_dev = max(max_dev, float(np.linalg.norm(eval_bspline_surface(s_prs, 1.0 - t, 0.0) - eval_bspline_surface(s_root, t, 0.0))))
            max_dev = max(max_dev, float(np.linalg.norm(eval_bspline_surface(s_te, t, 1.0) - eval_bspline_surface(s_tip, 1.0, t))))
            max_dev = max(max_dev, float(np.linalg.norm(eval_bspline_surface(s_te, t, 0.0) - eval_bspline_surface(s_root, 1.0, 1.0 - t))))
        assert max_dev < 1e-10, f"B-spline surface sewing gap too large: {max_dev} mm"

        # 6 corner vertices
        v0 = self.vertex(suc[0, 0], f"{name}_root_le")
        v1 = self.vertex(suc[-1, 0], f"{name}_root_te_s")
        v2 = self.vertex(prs[-1, 0], f"{name}_root_te_p")
        v3 = self.vertex(suc[0, -1], f"{name}_tip_le")
        v4 = self.vertex(suc[-1, -1], f"{name}_tip_te_s")
        v5 = self.vertex(prs[-1, -1], f"{name}_tip_te_p")

        # 9 exact boundary B-spline curves extracted directly from surface control nets
        c_le = self.bspline_curve(s_suc["ctrl"][0, :, :], s_suc["deg_v"], s_suc["vmults"], s_suc["vdist"], f"{name}_c_le")
        c_te_s = self.bspline_curve(s_suc["ctrl"][-1, :, :], s_suc["deg_v"], s_suc["vmults"], s_suc["vdist"], f"{name}_c_te_s")
        c_te_p = self.bspline_curve(s_prs["ctrl"][0, :, :], s_prs["deg_v"], s_prs["vmults"], s_prs["vdist"], f"{name}_c_te_p")
        c_root_s = self.bspline_curve(s_suc["ctrl"][:, 0, :], s_suc["deg_u"], s_suc["umults"], s_suc["udist"], f"{name}_c_root_s")
        c_root_te = self.bspline_curve(s_te["ctrl"][:, 0, :], s_te["deg_u"], s_te["umults"], s_te["udist"], f"{name}_c_root_te")
        c_root_p = self.bspline_curve(s_prs["ctrl"][:, 0, :], s_prs["deg_u"], s_prs["umults"], s_prs["udist"], f"{name}_c_root_p")
        c_tip_s = self.bspline_curve(s_suc["ctrl"][:, -1, :], s_suc["deg_u"], s_suc["umults"], s_suc["udist"], f"{name}_c_tip_s")
        c_tip_te = self.bspline_curve(s_te["ctrl"][:, -1, :], s_te["deg_u"], s_te["umults"], s_te["udist"], f"{name}_c_tip_te")
        c_tip_p = self.bspline_curve(s_prs["ctrl"][:, -1, :], s_prs["deg_u"], s_prs["umults"], s_prs["udist"], f"{name}_c_tip_p")

        e_le = self.edge_curve(v0, v3, c_le, f"{name}_e_le")
        e_te_s = self.edge_curve(v1, v4, c_te_s, f"{name}_e_te_s")
        e_te_p = self.edge_curve(v2, v5, c_te_p, f"{name}_e_te_p")
        e_root_s = self.edge_curve(v0, v1, c_root_s, f"{name}_e_root_s")
        e_root_te = self.edge_curve(v1, v2, c_root_te, f"{name}_e_root_te")
        e_root_p = self.edge_curve(v2, v0, c_root_p, f"{name}_e_root_p")
        e_tip_s = self.edge_curve(v3, v4, c_tip_s, f"{name}_e_tip_s")
        e_tip_te = self.edge_curve(v4, v5, c_tip_te, f"{name}_e_tip_te")
        e_tip_p = self.edge_curve(v5, v3, c_tip_p, f"{name}_e_tip_p")

        # Emit 5 B-spline surfaces & 5 outward-oriented ADVANCED_FACEs
        id_suc = self.bspline_surface(s_suc, f"{name}_surf_suction")
        id_prs = self.bspline_surface(s_prs, f"{name}_surf_pressure")
        id_te = self.bspline_surface(s_te, f"{name}_surf_te")
        id_tip = self.bspline_surface(s_tip, f"{name}_surf_tip")
        id_root = self.bspline_surface(s_root, f"{name}_surf_root")

        f_suc = self.advanced_face(id_suc, [(e_root_s, True), (e_te_s, True), (e_tip_s, False), (e_le, False)], True, f"{name}_suction")
        f_te = self.advanced_face(id_te, [(e_root_te, True), (e_te_p, True), (e_tip_te, False), (e_te_s, False)], True, f"{name}_te")
        f_prs = self.advanced_face(id_prs, [(e_root_p, True), (e_le, True), (e_tip_p, False), (e_te_p, False)], True, f"{name}_pressure")
        f_tip = self.advanced_face(id_tip, [(e_tip_s, True), (e_tip_te, True), (e_tip_p, True)], True, f"{name}_tip")
        f_root = self.advanced_face(id_root, [(e_root_p, False), (e_root_te, False), (e_root_s, False)], True, f"{name}_root")

        shell = self.add(f"CLOSED_SHELL('{name}_shell',(#{f_suc},#{f_te},#{f_prs},#{f_tip},#{f_root}))")
        solid = self.add(f"MANIFOLD_SOLID_BREP('{name}',#{shell})")
        return solid, max_dev

    def add_hub_solid(self, hub_x: np.ndarray, hub_r: np.ndarray, name: str = "hub_spinner") -> int:
        """
        Emit a closed, orientable 4-face `MANIFOLD_SOLID_BREP` hub + aft spinner cone
        (V=4, E=6, F=4, chi=2): two revolved cubic B-spline half-shells + two planar end caps.
        """
        n_ax = len(hub_x)
        n_th = 17
        th_top = np.linspace(0.0, math.pi, n_th)
        th_bot = np.linspace(math.pi, 2.0 * math.pi, n_th)

        # Top half-shell: u along x (fwd->aft), v along theta (0->pi)
        # Check outward normal: dS/du = (+1, 0, 0), dS/dv = (0, r*cos(th), -r*sin(th))
        # (+x) x (0, cos, -sin) = (0, +sin, +cos) = OUTWARD (+r)!
        g_top = np.zeros((n_ax, n_th, 3), dtype=np.float64)
        g_bot = np.zeros((n_ax, n_th, 3), dtype=np.float64)
        for i in range(n_ax):
            for j in range(n_th):
                g_top[i, j] = (hub_x[i], hub_r[i] * math.sin(th_top[j]), hub_r[i] * math.cos(th_top[j]))
                g_bot[i, j] = (hub_x[i], hub_r[i] * math.sin(th_bot[j]), hub_r[i] * math.cos(th_bot[j]))

        u_hub = (hub_x - hub_x[0]) / max(float(hub_x[-1] - hub_x[0]), 1e-12)
        v_hub = np.linspace(0.0, 1.0, n_th)
        s_top = fit_bspline_surface(g_top, deg_u=3, deg_v=3, u_params=u_hub, v_params=v_hub)
        s_bot = fit_bspline_surface(g_bot, deg_u=3, deg_v=3, u_params=u_hub, v_params=v_hub)

        # 4 seam vertices (fwd top/bot, aft top/bot)
        v_f0 = self.vertex(g_top[0, 0], f"{name}_fwd_0")
        v_f1 = self.vertex(g_top[0, -1], f"{name}_fwd_pi")
        v_a0 = self.vertex(g_top[-1, 0], f"{name}_aft_0")
        v_a1 = self.vertex(g_top[-1, -1], f"{name}_aft_pi")

        # 6 exact boundary curves
        c_seam0 = self.bspline_curve(s_top["ctrl"][:, 0, :], s_top["deg_u"], s_top["umults"], s_top["udist"], f"{name}_seam0")
        c_seam1 = self.bspline_curve(s_top["ctrl"][:, -1, :], s_top["deg_u"], s_top["umults"], s_top["udist"], f"{name}_seam1")
        c_fwd_t = self.bspline_curve(s_top["ctrl"][0, :, :], s_top["deg_v"], s_top["vmults"], s_top["vdist"], f"{name}_fwd_t")
        c_fwd_b = self.bspline_curve(s_bot["ctrl"][0, :, :], s_bot["deg_v"], s_bot["vmults"], s_bot["vdist"], f"{name}_fwd_b")
        c_aft_t = self.bspline_curve(s_top["ctrl"][-1, :, :], s_top["deg_v"], s_top["vmults"], s_top["vdist"], f"{name}_aft_t")
        c_aft_b = self.bspline_curve(s_bot["ctrl"][-1, :, :], s_bot["deg_v"], s_bot["vmults"], s_bot["vdist"], f"{name}_aft_b")

        e_s0 = self.edge_curve(v_f0, v_a0, c_seam0, f"{name}_e_s0")
        e_s1 = self.edge_curve(v_f1, v_a1, c_seam1, f"{name}_e_s1")
        e_ft = self.edge_curve(v_f0, v_f1, c_fwd_t, f"{name}_e_ft")
        e_fb = self.edge_curve(v_f1, v_f0, c_fwd_b, f"{name}_e_fb")
        e_at = self.edge_curve(v_a0, v_a1, c_aft_t, f"{name}_e_at")
        e_ab = self.edge_curve(v_a1, v_a0, c_aft_b, f"{name}_e_ab")

        id_top = self.bspline_surface(s_top, f"{name}_top")
        id_bot = self.bspline_surface(s_bot, f"{name}_bot")
        ax_fwd = self.axis2((float(hub_x[0]), 0.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0), f"{name}_pl_fwd")
        ax_aft = self.axis2((float(hub_x[-1]), 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), f"{name}_pl_aft")
        pl_fwd = self.add(f"PLANE('{name}_fwd_plane',#{ax_fwd})")
        pl_aft = self.add(f"PLANE('{name}_aft_plane',#{ax_aft})")

        # Outward CCW loops (check every edge appears once .T. and once .F.):
        # Top half-shell: (e_s0 .T., e_at .T., e_s1 .F., e_ft .F.)
        # Bot half-shell: (e_s1 .T., e_ab .T., e_s0 .F., e_fb .F.)
        # Fwd cap (normal -x): (e_ft .T., e_fb .T.)
        # Aft cap (normal +x): (e_ab .F., e_at .F.)
        f_top = self.advanced_face(id_top, [(e_s0, True), (e_at, True), (e_s1, False), (e_ft, False)], True, f"{name}_f_top")
        f_bot = self.advanced_face(id_bot, [(e_s1, True), (e_ab, True), (e_s0, False), (e_fb, False)], True, f"{name}_f_bot")
        f_fwd = self.advanced_face(pl_fwd, [(e_ft, True), (e_fb, True)], True, f"{name}_f_fwd")
        f_aft = self.advanced_face(pl_aft, [(e_ab, False), (e_at, False)], True, f"{name}_f_aft")

        shell = self.add(f"CLOSED_SHELL('{name}_shell',(#{f_top},#{f_bot},#{f_fwd},#{f_aft}))")
        return self.add(f"MANIFOLD_SOLID_BREP('{name}',#{shell})")

    def finalize_and_write(self, solid_ids: list[int], out_path: str):
        # Standard AP214 Product Definition & Geometric Representation Context (mm, radians)
        app_ctx = self.add("APPLICATION_CONTEXT('core data for automotive mechanical design processes')")
        self.add(f"APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2000,#{app_ctx})")
        prod_ctx = self.add(f"PRODUCT_CONTEXT('',#{app_ctx},'mechanical')")
        prod = self.add(f"PRODUCT('{self.name}','{self.name}','{self.product_description}',(#{prod_ctx}))")
        p_cat = self.add(f"PRODUCT_RELATED_PRODUCT_CATEGORY('part',$,(#{prod}))")
        _ = p_cat
        pdf = self.add(f"PRODUCT_DEFINITION_FORMATION('1.0','',#{prod})")
        pd_ctx = self.add(f"PRODUCT_DEFINITION_CONTEXT('part definition',#{app_ctx},'design')")
        pd = self.add(f"PRODUCT_DEFINITION('design','',#{pdf},#{pd_ctx})")
        pds = self.add(f"PRODUCT_DEFINITION_SHAPE('','',#{pd})")

        u_len = self.add("(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.))")
        u_ang = self.add("(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.))")
        u_sol = self.add("(NAMED_UNIT(*)SI_UNIT($,.STERADIAN.)SOLID_ANGLE_UNIT())")
        unc = self.add(f"UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.0E-06),#{u_len},'distance_accuracy_value','confusion accuracy')")
        gctx = self.add(
            f"(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#{unc}))"
            f"GLOBAL_UNIT_ASSIGNED_CONTEXT((#{u_len},#{u_ang},#{u_sol}))"
            f"REPRESENTATION_CONTEXT('{self.name}','3D'))"
        )
        root_ax = self.axis2((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), "world_origin")
        items = ",".join([f"#{root_ax}"] + [f"#{sid}" for sid in solid_ids])
        rep = self.add(f"ADVANCED_BREP_SHAPE_REPRESENTATION('{self.name}',({items}),#{gctx})")
        self.add(f"SHAPE_DEFINITION_REPRESENTATION(#{pds},#{rep})")

        header = (
            "ISO-10303-21;\n"
            "HEADER;\n"
            f"FILE_DESCRIPTION(('{self.description}'),'2;1');\n"
            f"FILE_NAME('{os.path.basename(out_path)}','2026-12-25T16:45:00',('Laminate Physics'),('electricshipwrights'),'laminate-step-writer 1.0','laminate-physics','');\n"
            "FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));\n"
            "ENDSEC;\n"
            "DATA;\n"
        )
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="ascii") as f:
            f.write(header)
            f.write("\n".join(self._lines))
            f.write("\nENDSEC;\nEND-ISO-10303-21;\n")


def audit_step_file(path: str) -> dict:
    """
    Verify ISO 10303-21 syntax, zero dangling `#id` references, Euler characteristic chi = 2
    for every `MANIFOLD_SOLID_BREP`, and exact opposite `.T./.F.` pairing of every `EDGE_CURVE`.
    """
    txt = open(path, "r", encoding="ascii").read()
    assert txt.startswith("ISO-10303-21;\nHEADER;"), "Missing ISO-10303-21 header"
    assert txt.rstrip().endswith("ENDSEC;\nEND-ISO-10303-21;"), "Missing ISO-10303-21 trailer"
    data_sec = txt.split("DATA;\n", 1)[1].split("\nENDSEC;", 1)[0]

    entities: dict[int, str] = {}
    for ln in data_sec.splitlines():
        m = re.match(r"^#(\d+)=(.+);$", ln.strip())
        assert m, f"Malformed STEP line: {ln[:80]}"
        eid = int(m.group(1))
        assert eid not in entities, f"Duplicate entity #{eid}"
        entities[eid] = m.group(2)

    # Check zero dangling references
    for eid, body in entities.items():
        for ref_s in re.findall(r"#(\d+)", body):
            ref = int(ref_s)
            assert ref in entities, f"Entity #{eid} references undefined #{ref}"

    # Verify every MANIFOLD_SOLID_BREP is closed, manifold, and chi = V - E + F = 2
    solids_info = []
    for eid, body in entities.items():
        if not body.startswith("MANIFOLD_SOLID_BREP("):
            continue
        sh_id = int(re.search(r"#(\d+)", body).group(1))
        sh_body = entities[sh_id]
        assert sh_body.startswith("CLOSED_SHELL("), f"Solid #{eid} does not reference CLOSED_SHELL"
        face_ids = [int(x) for x in re.findall(r"#(\d+)", sh_body)]
        edge_orients: dict[int, list[str]] = defaultdict(list)
        verts: set[int] = set()
        for fid in face_ids:
            fb = entities[fid]
            bnd_id = int(re.search(r"\(#(\d+)\)", fb).group(1))
            loop_id = int(re.search(r"#(\d+)", entities[bnd_id]).group(1))
            oe_ids = [int(x) for x in re.findall(r"#(\d+)", entities[loop_id])]
            for oe_id in oe_ids:
                m_oe = re.search(r"#(\d+),(\.[TF]\.)", entities[oe_id])
                ec_id, ori = int(m_oe.group(1)), m_oe.group(2)
                edge_orients[ec_id].append(ori)
                ec_refs = [int(x) for x in re.findall(r"#(\d+)", entities[ec_id])]
                verts.add(ec_refs[0])
                verts.add(ec_refs[1])
        for ec_id, oris in edge_orients.items():
            assert sorted(oris) == [".F.", ".T."], f"Solid #{eid} edge #{ec_id} non-manifold orients: {oris}"
        V, E, F = len(verts), len(edge_orients), len(face_ids)
        chi = V - E + F
        assert chi == 2, f"Solid #{eid} Euler characteristic {chi} != 2 (V={V}, E={E}, F={F})"
        solids_info.append({"solid_id": eid, "V": V, "E": E, "F": F, "chi": chi})

    return {
        "file_bytes": os.path.getsize(path),
        "n_entities": len(entities),
        "n_solids": len(solids_info),
        "solids": solids_info,
    }


def export_propeller_step(geom: dict, name: str, out_path: str) -> dict:
    w = StepAP214Writer(name)
    solid_ids = []
    max_seam_dev = 0.0
    for b in geom["blades"]:
        sid, dev = w.add_blade_solid(b["suction"], b["pressure"], f"{name}_blade_{b['blade_idx']}")
        solid_ids.append(sid)
        max_seam_dev = max(max_seam_dev, dev)
    hub_x, hub_r = geom["hub_profile_xr"]
    solid_ids.append(w.add_hub_solid(hub_x, hub_r, f"{name}_hub"))
    w.finalize_and_write(solid_ids, out_path)
    audit = audit_step_file(out_path)
    audit["max_bspline_seam_dev_mm"] = max_seam_dev
    return audit


# ============================================================================
# 4. Watertight Binary STL Exporter & Topology Verifier
# ============================================================================

def build_watertight_stl_solids(geom: dict, unit_scale: float = 1.0) -> list[np.ndarray]:
    """
    Build per-solid outward-oriented watertight triangle meshes `[blade_0, ..., blade_{Z-1}, hub]`.
    Keeping the 6 closed solids separate enables exact CSG-union SDF baking (`min` over solids)
    without even-odd ray-parity sign flips in the blade-root / hub overlap zone.
    """
    solids: list[np.ndarray] = []

    def add_quad_ccw(dst, p00, p10, p11, p01):
        dst.append((p00, p10, p11))
        dst.append((p00, p11, p01))

    # 1. Each blade as its own watertight closed mesh matching the exact 5-face B-Rep topology
    for b in geom["blades"]:
        tris = []
        suc = b["suction"] * unit_scale
        prs = b["pressure"] * unit_scale
        Nu, Nv, _ = suc.shape
        for i in range(Nu - 1):
            for j in range(Nv - 1):
                add_quad_ccw(tris, suc[i, j], suc[i + 1, j], suc[i + 1, j + 1], suc[i, j + 1])
        prs_rev = prs[::-1, :, :]
        for i in range(Nu - 1):
            for j in range(Nv - 1):
                add_quad_ccw(tris, prs_rev[i, j], prs_rev[i + 1, j], prs_rev[i + 1, j + 1], prs_rev[i, j + 1])
        for j in range(Nv - 1):
            add_quad_ccw(tris, suc[-1, j], prs[-1, j], prs[-1, j + 1], suc[-1, j + 1])
        tris.append((suc[0, -1], suc[1, -1], prs[1, -1]))
        for i in range(1, Nu - 1):
            add_quad_ccw(tris, suc[i, -1], suc[i + 1, -1], prs[i + 1, -1], prs[i, -1])
        tris.append((suc[0, 0], prs[1, 0], suc[1, 0]))
        for i in range(1, Nu - 1):
            add_quad_ccw(tris, prs[i, 0], prs[i + 1, 0], suc[i + 1, 0], suc[i, 0])
        solids.append(np.asarray(tris, dtype=np.float64))

    # 2. Hub + conical spinner closed watertight mesh
    hub_tris = []
    hub_x, hub_r = geom["hub_profile_xr"]
    hx = hub_x * unit_scale
    hr = hub_r * unit_scale
    n_ax = len(hx)
    n_th = 48
    ths = np.linspace(0.0, 2.0 * math.pi, n_th, endpoint=False)
    ring = np.zeros((n_ax, n_th, 3), dtype=np.float64)
    for i in range(n_ax):
        for j in range(n_th):
            ring[i, j] = (hx[i], hr[i] * math.sin(ths[j]), hr[i] * math.cos(ths[j]))
    for i in range(n_ax - 1):
        for j in range(n_th):
            jn = (j + 1) % n_th
            add_quad_ccw(hub_tris, ring[i, j], ring[i + 1, j], ring[i + 1, jn], ring[i, jn])
    c_fwd = np.array([hx[0], 0.0, 0.0])
    for j in range(n_th):
        jn = (j + 1) % n_th
        hub_tris.append((c_fwd, ring[0, j], ring[0, jn]))
    c_aft = np.array([hx[-1], 0.0, 0.0])
    for j in range(n_th):
        jn = (j + 1) % n_th
        hub_tris.append((c_aft, ring[-1, jn], ring[-1, j]))
    solids.append(np.asarray(hub_tris, dtype=np.float64))
    return solids


def build_watertight_stl_tris(geom: dict, unit_scale: float = 1.0) -> np.ndarray:
    """Combined triangle array `(N_tri, 3, 3)` across all Z blades + hub/spinner."""
    return np.concatenate(build_watertight_stl_solids(geom, unit_scale=unit_scale), axis=0)


def write_binary_stl_and_audit(tris: np.ndarray, out_path: str, header_text: str) -> dict:
    """Write binary STL and audit watertightness (0 open edges, 0 non-manifold, positive volume)."""
    # Quantize vertices to 1e-6 mm for exact edge pairing check
    q = np.round(tris * 1e6).astype(np.int64)
    undirected = defaultdict(int)
    directed = defaultdict(int)
    for k in range(tris.shape[0]):
        a, b, c = tuple(q[k, 0]), tuple(q[k, 1]), tuple(q[k, 2])
        if a == b or b == c or c == a:
            continue
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            undirected[key] += 1
            directed[(u, v)] += 1
    n_open = sum(1 for cnt in undirected.values() if cnt == 1)
    n_nonman = sum(1 for cnt in undirected.values() if cnt > 2)
    n_flipped = sum(1 for (u, v), cnt in directed.items() if cnt != directed.get((v, u), 0))
    # Signed enclosed volume via divergence theorem: sum (a . (b x c)) / 6
    vol_mm3 = float(np.sum(np.einsum("ij,ij->i", tris[:, 0], np.cross(tris[:, 1], tris[:, 2]))) / 6.0)
    assert n_open == 0 and n_nonman == 0 and n_flipped == 0, (
        f"STL not watertight: open={n_open}, non_manifold={n_nonman}, flipped={n_flipped}"
    )
    assert vol_mm3 > 0.0, f"STL negative volume: {vol_mm3}"

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    hdr = header_text.encode("ascii", errors="ignore")[:80].ljust(80, b" ")
    with open(out_path, "wb") as f:
        f.write(hdr)
        f.write(struct.pack("<I", tris.shape[0]))
        for k in range(tris.shape[0]):
            v0, v1, v2 = tris[k]
            n = np.cross(v1 - v0, v2 - v0)
            ln = float(np.linalg.norm(n))
            if ln > 1e-18:
                n = n / ln
            f.write(struct.pack("<12fH", n[0], n[1], n[2], v0[0], v0[1], v0[2], v1[0], v1[1], v1[2], v2[0], v2[1], v2[2], 0))

    return {
        "file_bytes": os.path.getsize(out_path),
        "n_triangles": int(tris.shape[0]),
        "open_edges": n_open,
        "non_manifold_edges": n_nonman,
        "flipped_edges": n_flipped,
        "volume_cm3": round(vol_mm3 * 1e-3, 3),
    }


# ============================================================================
# 5. SVA PFF 2.0 Exporter + Dataset Builder for Independent M7 VLM Cross-Check
# ============================================================================

def export_propeller_pff(design_opt: dict, vp_ds: dict, s_tau: np.ndarray, tau_env: np.ndarray, name: str, out_path: str, use_vp_skew_rake: bool = True) -> dict:
    """
    Write SVA PFF 2.0 12-radius x 43-station blade file matching `case2_PPTC.PFF` and return
    a VP1304-compatible dataset dict parsed directly from the written `.pff` file!
    """
    D_mm = float(vp_ds["particulars"]["diameter_m"]) * 1000.0
    R_mm = 0.5 * D_mm
    Z = int(vp_ds["particulars"]["num_blades_Z"])
    r_hub_mm = 0.5 * float(vp_ds["particulars"]["hub_diameter_m"]) * 1000.0

    secs_vp = vp_ds["geometry"]["radial_summary_and_sections_pff"]
    r_vp = np.array([s["r_over_R"] for s in secs_vp], dtype=np.float64)
    c_vp = np.array([s["chord_mm"] for s in secs_vp], dtype=np.float64)
    le_vp = np.array([s["dist_leading_edge_mm"] for s in secs_vp], dtype=np.float64)
    rk_vp = np.array([s["rake_mm"] for s in secs_vp], dtype=np.float64)
    sk_vp = 0.5 * c_vp - le_vp

    r_kn = np.array(design_opt["r_over_R"], dtype=np.float64)
    pD_kn = np.array(design_opt["pitchD"], dtype=np.float64)
    cC_kn = np.array(design_opt["camberC"], dtype=np.float64)
    chD_kn = np.array(design_opt["chordD"], dtype=np.float64)
    thD_kn = np.array(design_opt["thickD"], dtype=np.float64)

    # Use exact same 43 chordwise normalized stations as VP1304 PFF
    st0 = np.array(secs_vp[5]["stations_s_suction_pressure_mm"], dtype=np.float64)
    s43 = np.clip((st0[:, 0] - st0[0, 0]) / max(st0[-1, 0] - st0[0, 0], 1e-12), 0.0, 1.0)
    tau43 = np.interp(s43, s_tau, tau_env)

    lines = [
        "*** PFF 2.0 ***",
        name,
        "laminate-physics @grad",
        "25-Dec-26",
        "",
        "*/ @grad Optimized Geometry",
        "Laminate VLM AD",
        "",
        "25-Dec-26",
        "*  PropDiameter /  HubDiameter /    Scale     /  ExpArRatio    /  BladeM",
        f"  {D_mm:10.4f}     {2.0*r_hub_mm:8.3f}       1.0000000     {design_opt['aeA0']:10.6f}     0.20000000",
        "* MomentInert /  ShaftPower  /",
        "  0.00000000     0.00000000",
        "* No.Blades  / Material   / No.Radii   / No.CordPart/ Orientation/",
        f"       {Z}            0           {len(r_vp)}           {len(s43)}            1",
    ]
    for r_f in r_vp:
        r_m = float(r_f * R_mm)
        p_m = float(np.clip(natural_cubic_spline_eval(r_kn, pD_kn, np.array([r_f]))[0], 0.55, 2.50) * D_mm)
        c_m = float(np.clip(natural_cubic_spline_eval(r_kn, chD_kn, np.array([r_f]))[0], 0.08, 0.55) * D_mm)
        f_m = float(np.clip(natural_cubic_spline_eval(r_kn, cC_kn, np.array([r_f]))[0], 0.0, 0.06) * c_m)
        t_m = float(np.clip(natural_cubic_spline_eval(r_kn, thD_kn, np.array([r_f]))[0], 0.005, 0.08) * D_mm)
        sk_m = float(np.interp(r_f, r_vp, sk_vp)) if use_vp_skew_rake else 0.0
        rk_m = float(np.interp(r_f, r_vp, rk_vp)) if use_vp_skew_rake else 0.0
        le_m = 0.5 * c_m - sk_m
        lines.append("*   r/R       /      r       /  CordLength  /")
        lines.append(f"  {r_f:11.8f}  {r_m:12.6f}  {c_m:12.6f}")
        lines.append("*   Pitch     /  DistLeaEdge /   MaxCamber  /   MaxThick   /    Rake")
        lines.append(f"  {p_m:12.6f}  {le_m:12.6f}  {f_m:12.6f}  {t_m:12.6f}  {rk_m:12.6f}")
        lines.append("*  Station    /   Dist.SucS  /  Dist.PressS /")
        for s_v, tv in zip(s43, tau43):
            yc = f_m * 4.0 * s_v * (1.0 - s_v)
            ht = 0.5 * t_m * tv
            lines.append(f"  {s_v * c_m:13.6E}  {yc + ht:13.6E}  {yc - ht:13.6E}")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="ascii") as f:
        f.write("\n".join(lines) + "\n")

    # Round-trip parse from disk to verify the exported .pff is readable and self-consistent
    return parse_pff_to_dataset(out_path)


def parse_pff_to_dataset(pff_path: str) -> dict:
    """Parse an SVA PFF 2.0 file into the exact schema consumed by `demo_propeller_vlm_vp1304.py`."""
    lines = [ln.strip() for ln in open(pff_path, "r", encoding="ascii").read().splitlines()]
    i = 0
    while not lines[i].startswith("*  PropDiameter"):
        i += 1
    p_vals = [float(x) for x in lines[i + 1].split()]
    D_m = p_vals[0] * 1e-3
    dh_m = p_vals[1] * 1e-3
    while not lines[i].startswith("* No.Blades"):
        i += 1
    n_vals = [int(float(x)) for x in lines[i + 1].split()]
    Z, n_radii, n_cord = n_vals[0], n_vals[2], n_vals[3]
    i += 2
    sections = []
    for _ in range(n_radii):
        while not lines[i].startswith("*   r/R"):
            i += 1
        r_over_R, r_mm, chord_mm = [float(x) for x in lines[i + 1].split()]
        while not lines[i].startswith("*   Pitch"):
            i += 1
        pitch_mm, le_mm, fmax_mm, tmax_mm, rake_mm = [float(x) for x in lines[i + 1].split()]
        while not lines[i].startswith("*  Station"):
            i += 1
        i += 1
        stations = []
        for _ in range(n_cord):
            stations.append([float(x) for x in lines[i].split()])
            i += 1
        sections.append({
            "r_over_R": r_over_R, "r_mm": r_mm, "chord_mm": chord_mm,
            "pitch_mm": pitch_mm, "dist_leading_edge_mm": le_mm,
            "max_camber_mm": fmax_mm, "max_thickness_mm": tmax_mm, "rake_mm": rake_mm,
            "stations_s_suction_pressure_mm": stations,
        })
    return {
        "particulars": {"diameter_m": D_m, "hub_diameter_m": dh_m, "num_blades_Z": Z},
        "geometry": {"radial_summary_and_sections_pff": sections},
    }


# ============================================================================
# 6. Independent Cross-Check in Unmodified Unsteady 5-Blade M7 VLM
# ============================================================================

def run_independent_m7_vlm_crosscheck(pff_ds: dict, vp_ds: dict, j_list: list[float]) -> list[dict]:
    """
    Cross-check exported `.pff` blade geometry against baseline `PPTC VP1304` using the
    unmodified full-5-blade unsteady rotating M7 VLM kernels (`lam_hullwave/hullwave_vlm.lay`).
    """
    from demo_propeller_vlm_vp1304 import build_vp1304_blade_panels, run_open_water_point
    from validate_hullwave_vlm import VlmKernelLib
    from lam_cli import find_lam_bin
    import tempfile

    lam_bin = find_lam_bin(ROOT)
    rows = []
    with tempfile.TemporaryDirectory(prefix="m7_prop_xcheck_") as td:
        vlm = VlmKernelLib(lam_bin, td)
        pan_vp, te_vp, vm_vp, g_vp = build_vp1304_blade_panels(vp_ds, nc=5, nr=8, core_eps=0.08)
        pan_op, te_op, vm_op, g_op = build_vp1304_blade_panels(pff_ds, nc=5, nr=8, core_eps=0.08)
        for J in j_list:
            rv = run_open_water_point(vlm, pan_vp, te_vp, vm_vp, g_vp, J=J, steps_per_rev=24, n_revs=2)
            ro = run_open_water_point(vlm, pan_op, te_op, vm_op, g_op, J=J, steps_per_rev=24, n_revs=2)
            rows.append({
                "J": J,
                "vp1304_KT": rv["KT_total"], "vp1304_10KQ": rv["10KQ_total"], "vp1304_etaO": rv["etaO_total"],
                "opt_b_KT": ro["KT_total"], "opt_b_10KQ": ro["10KQ_total"], "opt_b_etaO": ro["etaO_total"],
                "delta_etaO": round(ro["etaO_total"] - rv["etaO_total"], 4),
            })
            print(
                f"  [M7 Unsteady VLM] J={J:.1f}  VP1304: KT={rv['KT_total']:.4f} etaO={rv['etaO_total']:.4f}  |  "
                f"Opt-B(.pff): KT={ro['KT_total']:.4f} etaO={ro['etaO_total']:.4f}  "
                f"(d_etaO={ro['etaO_total'] - rv['etaO_total']:+.4f})"
            )
    return rows


# ============================================================================
# 7. Asymmetric 3D Mesh SDFBrick Bake + Metal GPU Raymarched Spinning Video
# ============================================================================

def bake_propeller_sdf_brick(solids_m: list[np.ndarray], out_base: str, h_fine: float = 0.0012, z_body_offset: float = 0.20) -> dict:
    """
    Vectorized direct-mesh asymmetric (`sym_axis = -1`) two-level `SDFBrick` baker.
    Evaluates each closed solid (`hub` + 5 `blades`) separately and takes the exact CSG union
    `phi = min_k phi_k(P)` so embedded blade roots inside the hub never suffer even-odd
    ray-parity sign flips. Uses symmetric 3-axis linear boundary extrapolation on outer faces.
    """
    from hull_sdf_baker import _clustered_min_dist2, _ray_parity_axis
    from sdf_brick_py import pad_3d_quadratic_linear

    solids_prep = []
    lo = np.array([np.inf, np.inf, np.inf], dtype=np.float64)
    hi = np.array([-np.inf, -np.inf, -np.inf], dtype=np.float64)
    n_tris_tot = 0
    for s_raw in solids_m:
        Ts = np.asarray(s_raw, dtype=np.float64).copy()
        Ts[:, :, 2] += z_body_offset
        s_lo = Ts.reshape(-1, 3).min(axis=0)
        s_hi = Ts.reshape(-1, 3).max(axis=0)
        lo = np.minimum(lo, s_lo)
        hi = np.maximum(hi, s_hi)
        n_tris_tot += len(Ts)
        solids_prep.append({
            "T": Ts, "lo": s_lo, "hi": s_hi,
            "tmin": Ts.min(axis=1), "tmax": Ts.max(axis=1),
            "verts": np.unique(Ts.reshape(-1, 3), axis=0),
            "cell": max(float(s_hi[0] - s_lo[0]), float(s_hi[1] - s_lo[1]), float(s_hi[2] - s_lo[2])) / 24.0,
        })

    pad = 0.016
    bx0, by0, bz0 = lo - pad
    bx1, by1, bz1 = hi + pad

    nx = int(math.ceil((bx1 - bx0) / h_fine)) + 1
    ny = int(math.ceil((by1 - by0) / h_fine)) + 1
    nz = int(math.ceil((bz1 - bz0) / h_fine)) + 1
    h_coarse = 4.0 * h_fine
    cnx = int(math.ceil((bx1 - bx0) / h_coarse)) + 1
    cny = int(math.ceil((by1 - by0) / h_coarse)) + 1
    cnz = int(math.ceil((bz1 - bz0) / h_coarse)) + 1
    B = 8
    bdx = (nx + B - 1) // B
    bdy = (ny + B - 1) // B
    bdz = (nz + B - 1) // B
    band = 4.5 * h_fine
    print(f"  Baking asymmetric 3D propeller SDFBrick (CSG union of {len(solids_prep)} solids): fine={nx}x{ny}x{nz} (h={h_fine*1e3:.2f} mm), coarse={cnx}x{cny}x{cnz}, tris={n_tris_tot}")

    def eval_sdf_batch(P: np.ndarray) -> np.ndarray:
        P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        if P.shape[0] == 0:
            return np.zeros(0, dtype=np.float64)
        phi_union = np.full(P.shape[0], np.inf, dtype=np.float64)
        for sp in solids_prep:
            d2 = _clustered_min_dist2(P, sp["T"], sp["tmin"], sp["tmax"], sp["verts"], sp["cell"])
            dist = np.sqrt(np.maximum(d2, 0.0))
            s_lo, s_hi = sp["lo"], sp["hi"]
            in_bb = (
                (P[:, 0] >= s_lo[0]) & (P[:, 0] <= s_hi[0])
                & (P[:, 1] >= s_lo[1]) & (P[:, 1] <= s_hi[1])
                & (P[:, 2] >= s_lo[2]) & (P[:, 2] <= s_hi[2])
            )
            inside = np.zeros(P.shape[0], dtype=bool)
            idx = np.nonzero(in_bb)[0]
            if idx.size > 0:
                inside[idx] = _ray_parity_axis(P[idx], sp["T"], axis=0)
            phi_s = np.where(inside, -dist, dist)
            phi_union = np.minimum(phi_union, phi_s)
        return phi_union

    t0 = time.perf_counter()
    # 1. Coarse grid (vectorized)
    cx = bx0 + np.arange(cnx) * h_coarse
    cy = by0 + np.arange(cny) * h_coarse
    cz = bz0 + np.arange(cnz) * h_coarse
    CX, CY, CZ = np.meshgrid(cx, cy, cz, indexing="ij")
    c_vals = eval_sdf_batch(np.column_stack([CX.ravel(), CY.ravel(), CZ.ravel()])).reshape(cnx, cny, cnz)
    coarse_coeffs = pad_3d_quadratic_linear(c_vals, sym_axis=-1).reshape(-1)

    # 2. Identify active sparse fine blocks near the surface
    reach = band + h_fine
    b_coords = []
    b_rads = []
    b_ijk = []
    for bx in range(bdx):
        cntx = min(B, nx - bx * B)
        for by in range(bdy):
            cnty = min(B, ny - by * B)
            for bz in range(bdz):
                cntz = min(B, nz - bz * B)
                b_coords.append((
                    bx0 + (bx * B + 0.5 * (cntx - 1)) * h_fine,
                    by0 + (by * B + 0.5 * (cnty - 1)) * h_fine,
                    bz0 + (bz * B + 0.5 * (cntz - 1)) * h_fine,
                ))
                b_rads.append(0.5 * math.sqrt(((cntx - 1) ** 2 + (cnty - 1) ** 2 + (cntz - 1) ** 2)) * h_fine)
                b_ijk.append((bx, by, bz))
    b_phi = eval_sdf_batch(np.asarray(b_coords, dtype=np.float64))
    slots = np.full(bdx * bdy * bdz, -1, dtype=np.int32)
    active_blocks = []
    for k, (bx, by, bz) in enumerate(b_ijk):
        if abs(float(b_phi[k])) - b_rads[k] < reach:
            slots[(bx * bdy + by) * bdz + bz] = len(active_blocks)
            active_blocks.append((bx, by, bz))

    # 3. Evaluate exact SDF only on unique interior nodes needed by active blocks (incl. 1-node apron)
    E = B + 2
    needed = np.zeros((nx, ny, nz), dtype=bool)
    for bx, by, bz in active_blocks:
        ix0 = max(0, bx * B - 1)
        ix1 = min(nx, bx * B + B + 1)
        iy0 = max(0, by * B - 1)
        iy1 = min(ny, by * B + B + 1)
        iz0 = max(0, bz * B - 1)
        iz1 = min(nz, bz * B + B + 1)
        needed[ix0:ix1, iy0:iy1, iz0:iz1] = True
    ni, nj, nk = np.nonzero(needed)
    P_fine = np.column_stack([bx0 + ni * h_fine, by0 + nj * h_fine, bz0 + nk * h_fine])
    vals_fine = eval_sdf_batch(P_fine)
    f_vals = np.zeros((nx, ny, nz), dtype=np.float64)
    f_vals[ni, nj, nk] = vals_fine

    # Fill padded (E x E x E) active pool tiles via exact 3-axis symmetric linear boundary extrapolation
    f_padded = pad_3d_quadratic_linear(f_vals, sym_axis=-1)
    pool = np.zeros((len(active_blocks), E, E, E), dtype=np.float64)
    for s, (bx, by, bz) in enumerate(active_blocks):
        x_end = min(E, nx + 2 - bx * B)
        y_end = min(E, ny + 2 - by * B)
        z_end = min(E, nz + 2 - bz * B)
        pool[s, :x_end, :y_end, :z_end] = f_padded[bx * B : bx * B + x_end, by * B : by * B + y_end, bz * B : bz * B + z_end]

    os.makedirs(os.path.dirname(out_base), exist_ok=True)
    meta = {
        "formatVersion": 2,
        "dims": [nx, ny, nz],
        "origin": [float(bx0), float(by0), float(bz0)],
        "spacing": [float(h_fine), float(h_fine), float(h_fine)],
        "blockSize": B,
        "blockDims": [bdx, bdy, bdz],
        "symAxis": -1,
        "symValue": 0.0,
        "band": float(band),
        "coarse": {
            "dims": [cnx, cny, cnz],
            "origin": [float(bx0), float(by0), float(bz0)],
            "spacing": [float(h_coarse), float(h_coarse), float(h_coarse)],
        },
    }
    with open(f"{out_base}.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    slots.astype("<i4").tofile(f"{out_base}.blocks.bin")
    pool.reshape(-1).astype("<f4").tofile(f"{out_base}.pool.bin")
    coarse_coeffs.astype("<f4").tofile(f"{out_base}.coarse.bin")

    elapsed = time.perf_counter() - t0
    print(f"  Baked propeller SDFBrick in {elapsed:.2f} s ({len(active_blocks)}/{bdx*bdy*bdz} active blocks, {len(ni)} fine pts) -> {out_base}.json")
    return {
        "brick_base": os.path.relpath(out_base, ROOT),
        "fine_dims": [nx, ny, nz],
        "coarse_dims": [cnx, cny, cnz],
        "active_blocks": len(active_blocks),
        "total_blocks": bdx * bdy * bdz,
        "h_fine_mm": round(h_fine * 1e3, 2),
        "pool_floats": int(pool.size),
        "bake_s": round(elapsed, 2),
    }


def render_spinning_propeller_video(brick_base: str, out_mp4: str, preview_png: str, z_body_offset: float = 0.20):
    """Render 4-second 24 fps 4x SSAA live Metal GPU raymarched spinning 3D propeller video."""
    from render_validation_videos import compile_mp4_raymarcher, _pack_raymarch_and_encode

    rm_bin = compile_mp4_raymarcher()
    n_frames = 96
    fps = 24
    # Center propeller at z = +0.165 m above calm water plane (z = 0), pivoting on its shaft axis
    # at `pivot = (0, 0, z_body_offset)`, viewed from aft-quarter (+x) to showcase conical spinner & blades!
    cg = (0.0, 0.0, 0.165)
    pivot = (0.0, 0.0, z_body_offset)
    frames_meta = []
    for k in range(n_frames):
        frac = k / float(n_frames)
        # 2 full right-handed shaft revolutions (`omega` along -x) while camera orbits smoothly around aft-quarter
        theta_shaft = -2.0 * math.pi * 2.0 * frac
        q = (math.cos(0.5 * theta_shaft), math.sin(0.5 * theta_shaft), 0.0, 0.0)
        az = math.radians(38.0 + 38.0 * math.sin(2.0 * math.pi * frac))
        dist = 0.46
        eye = (dist * math.cos(az), dist * math.sin(az), 0.245 + 0.030 * math.cos(2.0 * math.pi * frac))
        frames_meta.append({
            "cg": cg, "pivot": pivot, "quat": q, "demi": 0.0,
            "eye": eye, "look": (0.0, 0.0, 0.160), "tan_half_fov": 0.34,
            "world_travel": 0.0, "ship_L": 0.25, "ref_dir": 1.0, "show_refs": False,
        })

    # Gentle ripple-free water surface beneath propeller
    wnx, wny = 16, 16
    wave_cfg = {
        "nx": wnx, "ny": wny, "origin_x": -1.0, "origin_y": -1.0,
        "dx": 2.0 / (wnx - 1), "dy": 2.0 / (wny - 1),
        "max_amp": 0.002, "amp_scale": 1.0, "sym_y": False, "active": True,
    }
    wave_flat = np.zeros(wnx * wny, dtype=np.float32)
    _pack_raymarch_and_encode(
        rm_bin, brick_base, out_mp4, preview_png, frames_meta, wave_cfg, wave_flat,
        dynamic_wave=False, width=640, height=360, fps=fps, ssaa=4, bitrate=1800000,
    )


# ============================================================================
# 8. Main Pipeline
# ============================================================================

def main():
    ap = argparse.ArgumentParser(description="Export @grad propellers to STEP/STL/PFF, verify in M7 VLM, and raymarch.")
    ap.add_argument("--no-m7", action="store_true", help="Skip independent unsteady M7 VLM cross-check")
    ap.add_argument("--no-video", action="store_true", help="Skip SDFBrick bake and Metal GPU raymarched video")
    args = ap.parse_args()

    opt_json_path = os.path.join(ROOT, "validation", "results", "demo_propeller_grad_opt.json")
    with open(opt_json_path, "r", encoding="utf-8") as f:
        opt_data = json.load(f)
    vp_ds, s_tau, tau_env = load_vp1304_reference()

    cad_dir = os.path.join(ROOT, "validation", "cad")
    os.makedirs(cad_dir, exist_ok=True)

    summary = {"exports": {}}
    pff_opt_b_ds = None
    stl_tris_b_m = None

    for key, tag, use_sr in [
        ("benchmark_b_vp1304_cruise_J12", "prop_grad_opt_b", True),
        ("benchmark_a_from_scratch_J10", "prop_grad_opt_a", False),
    ]:
        print(f"\n=== Exporting {tag} (ISO 10303-21 AP214 STEP + Watertight STL + SVA PFF 2.0) ===")
        d_opt = dict(opt_data[key]["optimized"])
        d_opt["r_over_R"] = opt_data["r_over_R"]
        d_opt["thickD"] = opt_data["vp1304_baseline"]["thickD"]

        geom = build_propeller_3d_surfaces(d_opt, vp_ds, s_tau, tau_env, use_vp_skew_rake=use_sr, nu_chord=21, nv_span=15)

        step_path = os.path.join(cad_dir, f"{tag}.step")
        step_audit = export_propeller_step(geom, tag, step_path)
        print(
            f"  STEP: {os.path.relpath(step_path, ROOT)} ({step_audit['file_bytes']/1024:.1f} KB, "
            f"{step_audit['n_entities']} entities, {step_audit['n_solids']} MANIFOLD_SOLID_BREPs, "
            f"chi=2 all solids, max_seam_dev={step_audit['max_bspline_seam_dev_mm']:.2e} mm)"
        )

        stl_path = os.path.join(cad_dir, f"{tag}.stl")
        solids_mm = build_watertight_stl_solids(geom, unit_scale=1.0)
        tris_mm = np.concatenate(solids_mm, axis=0)
        stl_audit = write_binary_stl_and_audit(tris_mm, stl_path, f"Laminate @grad {tag} (mm)")
        print(
            f"  STL : {os.path.relpath(stl_path, ROOT)} ({stl_audit['file_bytes']/1024:.1f} KB, "
            f"{stl_audit['n_triangles']} tris, open={stl_audit['open_edges']}, "
            f"non_manifold={stl_audit['non_manifold_edges']}, vol={stl_audit['volume_cm3']:.2f} cm^3)"
        )

        pff_path = os.path.join(cad_dir, f"{tag}.pff")
        pff_ds = export_propeller_pff(d_opt, vp_ds, s_tau, tau_env, tag, pff_path, use_vp_skew_rake=use_sr)
        print(
            f"  PFF : {os.path.relpath(pff_path, ROOT)} ({os.path.getsize(pff_path)/1024:.1f} KB, "
            f"round-trip parsed {len(pff_ds['geometry']['radial_summary_and_sections_pff'])} radii x 43 stations)"
        )

        summary["exports"][tag] = {"step": step_audit, "stl": stl_audit, "pff_bytes": os.path.getsize(pff_path)}
        if tag == "prop_grad_opt_b":
            pff_opt_b_ds = pff_ds
            stl_solids_b_m = [s * 1e-3 for s in solids_mm]

    if not args.no_m7:
        print("\n=== Independent Cross-Check: Exported `prop_grad_opt_b.pff` in Unmodified Unsteady M7 VLM ===")
        m7_rows = run_independent_m7_vlm_crosscheck(pff_opt_b_ds, vp_ds, j_list=[0.6, 0.8, 1.0, 1.2, 1.4])
        summary["independent_m7_unsteady_vlm_crosscheck"] = m7_rows

    if not args.no_video:
        print("\n=== Direct-Mesh Asymmetric SDFBrick Bake & Metal GPU Spinning Propeller Render ===")
        brick_base = os.path.join(ROOT, "validation", "bricks", "prop_grad_opt_b")
        brick_info = bake_propeller_sdf_brick(stl_solids_b_m, brick_base, h_fine=0.0012, z_body_offset=0.20)
        out_mp4 = os.path.join(ROOT, "docs", "video_propeller_grad_opt_b.mp4")
        preview_png = os.path.join(ROOT, "docs", "propeller_grad_opt_b_cad.png")
        render_spinning_propeller_video(brick_base, out_mp4, preview_png, z_body_offset=0.20)
        summary["sdf_brick"] = brick_info
        summary["video_mp4_bytes"] = os.path.getsize(out_mp4)
        print(f"  Rendered spinning propeller video -> {os.path.relpath(out_mp4, ROOT)} ({os.path.getsize(out_mp4)/1024:.1f} KB)")

    out_json = os.path.join(ROOT, "validation", "results", "propeller_cad_export_and_verify.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved CAD export & verification summary -> {os.path.relpath(out_json, ROOT)}")


if __name__ == "__main__":
    main()
