#!/usr/bin/env python3
"""
3D Multi-Surface Hydrofoil CAD Export (ISO 10303-21 AP214 NURBS STEP & Watertight Binary STL),
Independent Unsteady M7 VLM Cross-Check, and Live Metal GPU Nonlinear Free-Surface Verification
===============================================================================================

Runs the constrained 3-surface T-foil craft `@grad` co-design (`lam_hullwave/hullwave_vlm_grad.lay`,
Main Foil + Aft Stabilizer + Surface-Piercing Vertical Strut at 35.0 kt / 18.0 m/s under seawater
cavitation, pitch trim, static pitch stability `dMy/dAlpha`, and root bending moment constraints),
exports the optimized 3-solid assembly to industry-standard CAD formats with zero external CAD
dependencies, and cross-checks both Baseline and `@grad`-Optimized craft independently in:

  1. ISO 10303-21 AP214 NURBS B-Rep STEP (`validation/cad/hydrofoil_tfoil_grad_opt.step`):
       - Exact clamped cubic B-spline surfaces (`B_SPLINE_SURFACE_WITH_KNOTS`) for all 3 closed
         5-face `MANIFOLD_SOLID_BREP` solids (`main_foil`, `aft_stabilizer`, `vertical_strut`)
         in mm using smooth NACA 4-digit thickness + `@grad` parabolic camber + CNC finite TE.
       - Audited for `< 1e-10 mm` B-spline edge sewing, zero dangling STEP `#id` refs, exact
         opposite `.T./.F.` edge pairing, and Euler characteristic `chi = V - E + F = 2` per solid.
  2. Watertight Binary STL (`validation/cad/hydrofoil_tfoil_grad_opt.stl`):
       - Verified watertight (`0` open edges, `0` non-manifold edges, positive enclosed volume).
  3. Independent Unsteady Shed-Wake M7 VLM Cross-Check (`lam_hullwave/hullwave_vlm.lay`):
       - Marches the unmodified circular-buffer unsteady M7 VLM solver (`NB = 50`, `NS = 20`,
         `NW = 48` shed wake rows, `imageMode = +1`) on both Baseline and `@grad`-Optimized
         craft to independently confirm cruise lift, drag reduction, and pitch trim (explicitly
         reconciling `My_circ + My_visc` against `@grad pitchM`).
  4. Live Metal GPU Nonlinear Free-Surface + M7 VLM Cross-Check (`MetalSurfaceCoupledSolver`,
     optional `--no-metal-fs`):
       - Runs a `1/3`-scale high-`Fn` (`Fn_c = 5.5, Fn_z = 3.1`) near-field 3D nonlinear
         sigma-grid free-surface (`phi = phi_r + phi_v`) + M7 VLM coupled verification on
         submerged `main_foil + aft_stabilizer` live on Apple Silicon Metal GPU (`rho = 1000 kg/m^3`).

Usage:
  python3 scripts/export_hydrofoil_cad_and_verify.py
  python3 scripts/export_hydrofoil_cad_and_verify.py --no-metal-fs
"""
from __future__ import annotations

import argparse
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

from lam_cli import find_lam_bin
from validate_hullwave_m1 import KernelRunner
from validate_hullwave_vlm_grad import run_tfoil_codesign_opt
from gen_lam_hullwave_vlm_grad import surf_pt_3d_np
from export_propeller_cad_and_verify import (
    StepAP214Writer,
    audit_step_file,
    natural_cubic_spline_eval,
)
from validate_hullwave_vlm import (
    NP_PANEL,
    NP_RING,
    NP_VEC3,
    VlmKernelLib,
)


# ============================================================================
# 1. Smooth 3D Lofted Hydrofoil Solids (NACA 4-Digit Thickness + Parabolic Camber)
# ============================================================================

def naca4_half_thickness(s: np.ndarray, tc: float, te_frac: float = 0.004) -> np.ndarray:
    """
    Classic NACA 4-digit half-thickness distribution `y_t(s) / c` with a smooth finite
    CNC-machinable trailing-edge half-thickness `0.5 * te_frac` at `s = 1` and exact `0` at `s = 0`.
    """
    s = np.clip(np.asarray(s, dtype=np.float64), 0.0, 1.0)
    # Standard NACA 4-digit closed-TE polynomial (-0.1036 gives exact 0 at s = 1),
    # blended with linear `0.5 * te_frac * s` to enforce finite CNC TE thickness for B-Rep sewing.
    yt_base = 5.0 * tc * (
        0.2969 * np.sqrt(np.maximum(s, 0.0))
        - 0.1260 * s
        - 0.3516 * (s ** 2)
        + 0.2843 * (s ** 3)
        - 0.1036 * (s ** 4)
    )
    yt = np.maximum(yt_base, 0.0) + 0.5 * te_frac * s
    yt[0] = 0.0
    return yt


def build_foil_surface_grids_mm(
    packed: dict,
    sl: slice,
    nu: int = 29,
    nv: int = 21,
    extend_top_z_m: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build smooth `(suction, pressure)` 3D point grids `(Nu, Nv, 3)` in millimeters for one
    lifting surface slice `sl` from `packed`.

    Parameterization orientation matches `StepAP214Writer.add_blade_solid` outward normals:
      - `u` runs `0 -> 1` from LE (`s=0`) to TE (`s=1`) (`dS/du` along `-x`)
      - `v` runs `0 -> 1` in reversed station order (`+y -> -y` on horizontal wings,
        `+z -> -z` on vertical strut), so `dS/du x dS/dv` points strictly OUTWARD (`+eUp`)
        on the suction face and `-eUp` on the pressure face!
    """
    x_st = np.asarray(packed["x_c4"][sl], dtype=np.float64)
    y_st = np.asarray(packed["y_c4"][sl], dtype=np.float64)
    z_st = np.asarray(packed["z_c4"][sl], dtype=np.float64)
    c_st = np.asarray(packed["chord"][sl], dtype=np.float64)
    tw_st = np.asarray(packed["twist"][sl], dtype=np.float64)
    cam_st = np.asarray(packed["camber"][sl], dtype=np.float64)
    rl_st = np.asarray(packed["roll"][sl], dtype=np.float64)
    th_st = np.asarray(packed["thick"][sl], dtype=np.float64)

    # Optionally extend the vertical strut smoothly above the waterline to the hull mount
    if extend_top_z_m is not None and extend_top_z_m > z_st[-1]:
        x_st = np.append(x_st, x_st[-1])
        y_st = np.append(y_st, y_st[-1])
        z_st = np.append(z_st, extend_top_z_m)
        c_st = np.append(c_st, c_st[-1])
        tw_st = np.append(tw_st, tw_st[-1])
        cam_st = np.append(cam_st, cam_st[-1])
        rl_st = np.append(rl_st, rl_st[-1])
        th_st = np.append(th_st, th_st[-1])

    # Normalized arc-length coordinate along stations (reversed so v=0..1 gives outward normal!)
    ds_st = np.sqrt(np.diff(x_st) ** 2 + np.diff(y_st) ** 2 + np.diff(z_st) ** 2)
    tau_st = np.concatenate([[0.0], np.cumsum(ds_st)])
    tau_st /= max(float(tau_st[-1]), 1e-12)
    tau_q = np.linspace(1.0, 0.0, nv)

    x_q = natural_cubic_spline_eval(tau_st, x_st, tau_q)
    y_q = natural_cubic_spline_eval(tau_st, y_st, tau_q)
    z_q = natural_cubic_spline_eval(tau_st, z_st, tau_q)
    c_q = np.maximum(natural_cubic_spline_eval(tau_st, c_st, tau_q), 0.02)
    tw_q = natural_cubic_spline_eval(tau_st, tw_st, tau_q)
    cam_q = natural_cubic_spline_eval(tau_st, cam_st, tau_q)
    rl_q = natural_cubic_spline_eval(tau_st, rl_st, tau_q)
    th_q = np.maximum(natural_cubic_spline_eval(tau_st, th_st, tau_q), 0.002)

    # Cosine-clustered chord stations for smooth leading-edge B-spline resolution
    beta = np.linspace(0.0, math.pi, nu)
    s_u = 0.5 * (1.0 - np.cos(beta))
    s_u[0], s_u[-1] = 0.0, 1.0

    suc = np.zeros((nu, nv, 3), dtype=np.float64)
    prs = np.zeros((nu, nv, 3), dtype=np.float64)
    for j in range(nv):
        c = float(c_q[j])
        tc = float(th_q[j]) / c
        cam = float(cam_q[j])
        ca, sa = math.cos(float(tw_q[j])), math.sin(float(tw_q[j]))
        cp, sp = math.cos(float(rl_q[j])), math.sin(float(rl_q[j]))

        yt_c = naca4_half_thickness(s_u, tc, te_frac=0.006)
        yc_c = 4.0 * cam * s_u * (1.0 - s_u)
        dyc_ds = 4.0 * cam * (1.0 - 2.0 * s_u)
        th_c = np.arctan(dyc_ds)

        # Standard NACA normal offset from camber line (exact coincidence at LE s=0!)
        s_suc = s_u - yt_c * np.sin(th_c)
        s_prs = s_u + yt_c * np.sin(th_c)
        z_suc = (yc_c + yt_c * np.cos(th_c)) * c
        z_prs = (yc_c - yt_c * np.cos(th_c)) * c
        xi_suc = (0.25 - s_suc) * c
        xi_prs = (0.25 - s_prs) * c

        for i in range(nu):
            xs_off = xi_suc[i] * ca - z_suc[i] * sa
            ns_off = xi_suc[i] * sa + z_suc[i] * ca
            suc[i, j] = 1000.0 * np.array([
                x_q[j] + xs_off,
                y_q[j] - ns_off * sp,
                z_q[j] + ns_off * cp,
            ])

            xp_off = xi_prs[i] * ca - z_prs[i] * sa
            np_off = xi_prs[i] * sa + z_prs[i] * ca
            prs[i, j] = 1000.0 * np.array([
                x_q[j] + xp_off,
                y_q[j] - np_off * sp,
                z_q[j] + np_off * cp,
            ])

    return suc, prs


def export_hydrofoil_step_and_stl(packed: dict, step_path: str, stl_path: str) -> dict:
    """Export the 3-surface hydrofoil assembly to AP214 NURBS STEP and watertight binary STL."""
    sl_m = packed["surf_slices"][0]["st_slice"]
    sl_a = packed["surf_slices"][1]["st_slice"]
    sl_s = packed["surf_slices"][2]["st_slice"]

    solids_def = [
        ("main_foil", build_foil_surface_grids_mm(packed, sl_m, nu=29, nv=21)),
        ("aft_stabilizer", build_foil_surface_grids_mm(packed, sl_a, nu=25, nv=17)),
        ("vertical_strut", build_foil_surface_grids_mm(packed, sl_s, nu=25, nv=15, extend_top_z_m=0.10)),
    ]

    # 1. AP214 NURBS B-Rep STEP
    w = StepAP214Writer(
        "hydrofoil_tfoil_grad_opt",
        description="Laminate @grad Optimized 3-Surface T-Foil Hydrofoil Assembly (mm)",
        product_description="Laminate @grad Optimized 3-Surface Hydrofoil Assembly",
    )
    solid_ids = []
    max_seam_dev = 0.0
    for sname, (suc, prs) in solids_def:
        sid, dev = w.add_blade_solid(suc, prs, sname)
        solid_ids.append(sid)
        max_seam_dev = max(max_seam_dev, dev)
    w.finalize_and_write(solid_ids, step_path)
    step_audit = audit_step_file(step_path)
    step_audit["max_bspline_seam_dev_mm"] = max_seam_dev

    # 2. Watertight Binary STL + topology & signed-volume audit
    def add_quad_ccw(dst, p00, p10, p11, p01):
        dst.append((p00, p10, p11))
        dst.append((p00, p11, p01))

    all_tris = []
    stl_solids_audit = []
    for sname, (suc, prs) in solids_def:
        tris = []
        nu, nv, _ = suc.shape
        for i in range(nu - 1):
            for j in range(nv - 1):
                add_quad_ccw(tris, suc[i, j], suc[i + 1, j], suc[i + 1, j + 1], suc[i, j + 1])
        prs_rev = prs[::-1, :, :]
        for i in range(nu - 1):
            for j in range(nv - 1):
                add_quad_ccw(tris, prs_rev[i, j], prs_rev[i + 1, j], prs_rev[i + 1, j + 1], prs_rev[i, j + 1])
        for j in range(nv - 1):
            add_quad_ccw(tris, suc[-1, j], prs[-1, j], prs[-1, j + 1], suc[-1, j + 1])
        # Tip (j = nv - 1) and root (j = 0) closed fans
        tris.append((suc[0, -1], suc[1, -1], prs[1, -1]))
        for i in range(1, nu - 1):
            add_quad_ccw(tris, suc[i, -1], suc[i + 1, -1], prs[i + 1, -1], prs[i, -1])
        tris.append((suc[0, 0], prs[1, 0], suc[1, 0]))
        for i in range(1, nu - 1):
            add_quad_ccw(tris, prs[i, 0], prs[i + 1, 0], suc[i + 1, 0], suc[i, 0])

        tri_arr = np.asarray(tris, dtype=np.float64)
        # Watertight edge-manifold check (quantize vertices to 1e-6 mm)
        dir_edges: dict[tuple, int] = defaultdict(int)
        undir_edges: dict[tuple, int] = defaultdict(int)
        vol_mm3 = 0.0
        area_mm2 = 0.0
        for tri in tri_arr:
            v0, v1, v2 = tri[0], tri[1], tri[2]
            vol_mm3 += float(np.dot(v0, np.cross(v1, v2))) / 6.0
            area_mm2 += 0.5 * float(np.linalg.norm(np.cross(v1 - v0, v2 - v0)))
            ks = [tuple(np.round(v * 1e6).astype(np.int64)) for v in (v0, v1, v2)]
            for a, b in ((ks[0], ks[1]), (ks[1], ks[2]), (ks[2], ks[0])):
                dir_edges[(a, b)] += 1
                undir_edges[(a, b) if a < b else (b, a)] += 1
        open_e = sum(1 for c in undir_edges.values() if c == 1)
        nonman_e = sum(1 for c in undir_edges.values() if c > 2)
        unmatched_dir = sum(1 for (a, b), c in dir_edges.items() if dir_edges.get((b, a), 0) != c)
        assert open_e == 0 and nonman_e == 0 and unmatched_dir == 0, (
            f"STL solid {sname} not watertight: open={open_e}, nonman={nonman_e}, dir={unmatched_dir}"
        )
        assert vol_mm3 > 0.0, f"STL solid {sname} has non-positive signed volume {vol_mm3} mm^3 (inverted normals!)"
        stl_solids_audit.append({
            "name": sname,
            "n_tris": len(tri_arr),
            "open_edges": open_e,
            "non_manifold_edges": nonman_e,
            "volume_cm3": vol_mm3 * 1e-3,
            "surface_area_m2": area_mm2 * 1e-6,
        })
        all_tris.append(tri_arr)

    merged = np.concatenate(all_tris, axis=0)
    os.makedirs(os.path.dirname(stl_path), exist_ok=True)
    with open(stl_path, "wb") as f:
        hdr = b"Laminate @grad 3-Surface Hydrofoil Assembly (mm)".ljust(80, b" ")
        f.write(hdr)
        f.write(struct.pack("<I", len(merged)))
        for tri in merged:
            v0, v1, v2 = tri[0], tri[1], tri[2]
            n = np.cross(v1 - v0, v2 - v0)
            nl = float(np.linalg.norm(n))
            if nl > 1e-18:
                n = n / nl
            f.write(struct.pack(
                "<12fH",
                float(n[0]), float(n[1]), float(n[2]),
                float(v0[0]), float(v0[1]), float(v0[2]),
                float(v1[0]), float(v1[1]), float(v1[2]),
                float(v2[0]), float(v2[1]), float(v2[2]),
                0,
            ))

    return {
        "step_path": step_path,
        "stl_path": stl_path,
        "step_audit": step_audit,
        "stl_bytes": os.path.getsize(stl_path),
        "stl_total_tris": int(len(merged)),
        "stl_solids": stl_solids_audit,
    }


# ============================================================================
# 2. Independent Unsteady Shed-Wake M7 VLM Cross-Check (`lam_hullwave/hullwave_vlm.lay`)
# ============================================================================

def packed_to_m7_panels_f64(packed: dict, core_eps: float = 1e-3, scale: float = 1.0):
    """Convert a `pack_multifoil_surfaces` dict directly into `NP_PANEL` (`HwVlmPanel[F64]`)
    and `te_idx_map` for unmodified M7 `lam_hullwave/hullwave_vlm.lay`."""
    nb = int(packed["NB"])
    panels = np.zeros(nb, dtype=NP_PANEL)
    x_c4 = packed["x_c4"] * scale
    y_c4 = packed["y_c4"] * scale
    z_c4 = packed["z_c4"] * scale
    chord = packed["chord"] * scale
    twist = packed["twist"]
    camber = packed["camber"]
    roll = packed["roll"]

    for idx in range(nb):
        k0 = int(packed["panel_st0"][idx])
        k1 = k0 + 1
        s0 = float(packed["panel_s0"][idx])
        s1 = float(packed["panel_s1"][idx])
        ds = s1 - s0
        s_le, s_te, s_col = s0 + 0.25 * ds, s1 + 0.25 * ds, s0 + 0.75 * ds
        p0 = surf_pt_3d_np(s_le, x_c4[k0], y_c4[k0], z_c4[k0], chord[k0], twist[k0], camber[k0], roll[k0])
        p1 = surf_pt_3d_np(s_le, x_c4[k1], y_c4[k1], z_c4[k1], chord[k1], twist[k1], camber[k1], roll[k1])
        p2 = surf_pt_3d_np(s_te, x_c4[k1], y_c4[k1], z_c4[k1], chord[k1], twist[k1], camber[k1], roll[k1])
        p3 = surf_pt_3d_np(s_te, x_c4[k0], y_c4[k0], z_c4[k0], chord[k0], twist[k0], camber[k0], roll[k0])
        q0 = surf_pt_3d_np(s0, x_c4[k0], y_c4[k0], z_c4[k0], chord[k0], twist[k0], camber[k0], roll[k0])
        q1 = surf_pt_3d_np(s0, x_c4[k1], y_c4[k1], z_c4[k1], chord[k1], twist[k1], camber[k1], roll[k1])
        q2 = surf_pt_3d_np(s1, x_c4[k1], y_c4[k1], z_c4[k1], chord[k1], twist[k1], camber[k1], roll[k1])
        q3 = surf_pt_3d_np(s1, x_c4[k0], y_c4[k0], z_c4[k0], chord[k0], twist[k0], camber[k0], roll[k0])
        n_raw = np.cross(q1 - q3, q2 - q0)
        n_len = math.sqrt(float(np.dot(n_raw, n_raw)) + 1e-24)
        xc0 = surf_pt_3d_np(s_col, x_c4[k0], y_c4[k0], z_c4[k0], chord[k0], twist[k0], camber[k0], roll[k0])
        xc1 = surf_pt_3d_np(s_col, x_c4[k1], y_c4[k1], z_c4[k1], chord[k1], twist[k1], camber[k1], roll[k1])
        xc = 0.5 * (xc0 + xc1)

        for fld, pt in (("p0", p0), ("p1", p1), ("p2", p2), ("p3", p3), ("xc", xc), ("n", n_raw / n_len)):
            panels[idx][fld]["x"] = pt[0]
            panels[idx][fld]["y"] = pt[1]
            panels[idx][fld]["z"] = pt[2]
        panels[idx]["area"] = 0.5 * n_len
        panels[idx]["coreEps"] = core_eps
        panels[idx]["foilId"] = int(packed["panel_surf"][idx])
        panels[idx]["upIdx"] = int(packed["panel_up"][idx])
        panels[idx]["isTe"] = int(packed["panel_is_te"][idx])
        panels[idx]["spanIdx"] = int(packed["panel_strip"][idx])

    te_idx = np.asarray(packed["te_panel_idx"], dtype=np.int32)
    return panels, te_idx


def cross_check_unsteady_m7_vlm(
    vlm: VlmKernelLib,
    packed: dict,
    u_inf: float,
    rho: float,
    x_ref: float,
    z_ref: float,
    n_wake_rows: int = 48,
    n_steps: int = 52,
) -> dict:
    """
    Independently march unmodified M7 unsteady shed-wake VLM (`lam_hullwave/hullwave_vlm.lay`)
    to steady state under free-surface image (`image_mode = +1`) and return circulatory
    `(lift_N, drag_i_N, side_f_N, pitch_m_circ_Nm, dgamma_final)` plus the matching viscous
    pitching moment `pitch_m_visc_Nm` (ITTC-57 + Hoerner + off-ideal bucket about `(x_ref, z_ref)`)
    so total `My_circ + My_visc` can be reconciled directly against `@grad pitchM`.
    """
    panels, te_idx = packed_to_m7_panels_f64(packed, core_eps=1e-3)
    nb = len(panels)
    n_span = len(te_idx)
    nw = n_wake_rows * n_span
    wake = np.zeros(nw, dtype=NP_RING)
    u_ext = np.zeros(nb, dtype=NP_VEC3)
    xG = (x_ref, 0.0, z_ref)
    pivot = (x_ref, 0.0, z_ref)
    quat = (1.0, 0.0, 0.0, 0.0)
    wpanels = vlm.transform(panels, xG, pivot, quat)

    # Shed wake steps with dx_step = 0.25 m (~1.5 chords/step, 48 rows = 12 m trailing wake)
    dt = 0.25 / u_inf
    u_body = (u_inf, 0.0, 0.0)
    omega = (0.0, 0.0, 0.0)
    u_conv = (-u_inf, 0.0, 0.0)
    gamma_prev = np.zeros(nb, dtype=np.float64)
    gamma = np.zeros(nb, dtype=np.float64)

    for step in range(n_steps):
        gamma = vlm.solve_gamma(wpanels, wake, u_ext, xG, u_body, omega, image_mode=1, z_img=0.0)
        head_row = step % n_wake_rows
        prev_row = (step - 1) % n_wake_rows
        wake = vlm.wake_step(
            wake, wpanels, gamma, te_idx,
            head_row=head_row, prev_row=prev_row, has_prev=(1 if step > 0 else 0),
            u_conv=u_conv, dt=dt, wake_eps=1e-3, n_span=n_span,
        )
        gamma_prev = gamma.copy()

    # Final steady-state forces (gamma_dot = 0 at steady state)
    gamma = vlm.solve_gamma(wpanels, wake, u_ext, xG, u_body, omega, image_mode=1, z_img=0.0)
    gdot = np.zeros(nb, dtype=np.float64)
    f_tot, m_tot, f_circ, _ = vlm.forces(
        wpanels, gamma, gdot, wake, u_ext, xG, u_body, omega, rho, image_mode=1, z_img=0.0,
    )
    # Compute matching viscous pitching moment about (x_ref, z_ref) from converged M7 gamma
    # (exact same ITTC-57 + Hoerner + off-ideal bucket as `hw_vlm_grad_multifoil_f64`)
    q_dyn = 0.5 * rho * u_inf * u_inf
    inv_nu = 1e6 / 1.19
    my_visc = 0.0
    for i in range(nb):
        k0 = int(packed["panel_st0"][i]); k1 = k0 + 1
        c_mid = max(0.5 * float(packed["chord"][k0] + packed["chord"][k1]), 1e-4)
        t_mid = max(0.5 * float(packed["thick"][k0] + packed["thick"][k1]), 0.0)
        cam_mid = 0.5 * float(packed["camber"][k0] + packed["camber"][k1])
        tc = t_mid / c_mid
        re_loc = max(u_inf * c_mid * inv_nu, 5e4)
        cf = 0.075 / ((math.log10(re_loc) - 2.0) ** 2)
        cd0 = 2.0 * cf * (1.0 + 2.0 * tc + 60.0 * (tc ** 4))
        g_te = float(gamma[int(packed["te_panel_idx"][int(packed["panel_strip"][i])])])
        dcl = (-2.0 * g_te) / (u_inf * c_mid) - 4.0 * math.pi * cam_mid
        d_dv = q_dyn * float(panels[i]["area"]) * (cd0 + 0.025 * dcl * dcl)
        rz = float(panels[i]["xc"]["z"]) - z_ref
        my_visc += -rz * d_dv

    return {
        "lift_N": float(f_circ[2]),
        "drag_i_N": float(-f_circ[0]),
        "side_f_N": float(f_circ[1]),
        "pitch_m_circ_Nm": float(m_tot[1]),
        "pitch_m_visc_Nm": float(my_visc),
        "pitch_m_tot_Nm": float(m_tot[1] + my_visc),
        "dgamma_final": float(np.max(np.abs(gamma - gamma_prev))),
    }


# ============================================================================
# 3. Live Metal GPU Nonlinear Free-Surface + M7 VLM Cross-Check (M7+M8)
# ============================================================================

def packed_to_metal_vlm_f32(
    packed: dict,
    scale: float = 1.0 / 3.0,
    core_eps: float = 1e-3,
    exclude_surfs: tuple[int, ...] = (2,),
):
    """Build packed `HwVlmPanel[F32]` (24 floats/panel) for `MetalSurfaceCoupledSolver`.

    Excludes surface-piercing strut panels (`exclude_surfs = (2,)`) by default so all retained
    submerged lifting surfaces (`main_foil + aft_stabilizer`, at `z <= -150 mm`) remain deeply
    submerged (`> 13x |eta|_max`) below the nonlinear free-surface wave trough without any
    surface-piercing solid-angle branch cut (at `beta = 0`, the symmetric vertical strut has
    `gamma == 0` anyway).
    """
    panels_f64, te_idx_all = packed_to_m7_panels_f64(packed, core_eps=core_eps, scale=scale)
    keep_old = [i for i in range(len(panels_f64)) if int(panels_f64[i]["foilId"]) not in exclude_surfs]
    old_to_new = {old: new for new, old in enumerate(keep_old)}
    kept_strips = sorted({int(panels_f64[i]["spanIdx"]) for i in keep_old})
    strip_old_to_new = {old: new for new, old in enumerate(kept_strips)}

    nb = len(keep_old)
    out = np.zeros((nb, 24), dtype=np.float32)
    i4 = out[:, 20:24].view(np.int32)
    for new_i, old_i in enumerate(keep_old):
        p = panels_f64[old_i]
        out[new_i, 0:3] = (p["p0"]["x"], p["p0"]["y"], p["p0"]["z"])
        out[new_i, 3:6] = (p["p1"]["x"], p["p1"]["y"], p["p1"]["z"])
        out[new_i, 6:9] = (p["p2"]["x"], p["p2"]["y"], p["p2"]["z"])
        out[new_i, 9:12] = (p["p3"]["x"], p["p3"]["y"], p["p3"]["z"])
        out[new_i, 12:15] = (p["xc"]["x"], p["xc"]["y"], p["xc"]["z"])
        out[new_i, 15:18] = (p["n"]["x"], p["n"]["y"], p["n"]["z"])
        out[new_i, 18] = p["area"]
        out[new_i, 19] = p["coreEps"]
        old_up = int(p["upIdx"])
        i4[new_i, 0] = int(p["foilId"])
        i4[new_i, 1] = old_to_new[old_up] if old_up in old_to_new else -1
        i4[new_i, 2] = int(p["isTe"])
        i4[new_i, 3] = strip_old_to_new[int(p["spanIdx"])]
    te_idx = np.asarray([old_to_new[int(t)] for t in te_idx_all if int(t) in old_to_new], dtype=np.int32)
    return np.ascontiguousarray(out, dtype=np.float32), te_idx


def cross_check_metal_nonlinear_fs(
    lam_bin: str,
    work_dir: str,
    packed_init: dict,
    packed_opt: dict,
    x_ref: float,
    z_ref: float,
) -> dict:
    """
    Run a `1/3`-scale high-`Fn` (`Fn_c = 5.5, Fn_z = 3.1`) near-field 3D nonlinear sigma-grid
    free-surface (`phi = phi_r + phi_v`) + M7 VLM coupled verification live on Apple Silicon
    Metal GPU (`MetalSurfaceCoupledSolver`, `has_hull = False`, `rho = 1000 kg/m^3` fresh water
    vs `1025 kg/m^3` seawater in `@grad`) on submerged `main_foil + aft_stabilizer`.
    """
    from validate_hullwave_surface import (
        MetalSurfaceCoupledSolver,
        build_metal_surface_lib,
        stretched_nodes,
        relaxation_coeff,
        bake_wigley_brick,
        make_wigley_tris,
    )
    from validate_hullwave_m1 import sigma_nodes_stretched

    lib = build_metal_surface_lib(lam_bin, work_dir)
    brick_dummy = bake_wigley_brick()
    tris_dummy = make_wigley_tris()

    # 1/3-scale submerged tandem foils (`span = 0.60 m`, `z_main = -0.167 m`, `x_aft = -0.733 m`)
    # at `U_m = 4.0 m/s` (`Fn_c = 5.53`, `Fn_z = 3.13` high-Fn near-field nonlinear FS test).
    scale = 1.0 / 3.0
    u_m = 4.0
    x_ref_m = x_ref * scale
    z_ref_m = z_ref * scale
    h_tank = 1.20
    x_grid = stretched_nodes(-2.8, 2.2, 0.060, core=(-1.2, 0.6), ratio=1.12)
    y_grid = stretched_nodes(-1.5, 1.5, 0.055, core=(-0.5, 0.5), ratio=1.12)
    sig = sigma_nodes_stretched(10, 1.12)
    nu = relaxation_coeff(x_grid, y_grid, nu_max=8.0, xmin=1.0, xmax=1.0, ymin=0.5, ymax=0.5)
    dt = 0.015
    n_steps = 55  # 0.825 s (~3.3 m travel = 5.5 main-foil spans)

    results = {}
    for label, pk in (("baseline", packed_init), ("optimized", packed_opt)):
        vlm_p, vlm_te = packed_to_metal_vlm_f32(pk, scale=scale, core_eps=1e-3, exclude_surfs=(2,))
        s = MetalSurfaceCoupledSolver(
            lib, x_grid, y_grid, sig, h_tank, nu, brick_dummy, tris_dummy,
            mass=50.0, Ib=np.eye(3) * 10.0, dof_mode=[1, 1, 1, 1, 1, 1],
            xG0=(x_ref_m, 0.0, z_ref_m), pivot=(x_ref_m, 0.0, z_ref_m),
            use_surface_wls=False, has_hull=False,
        )
        try:
            s.set_vlm_foil(vlm_p, vlm_te, n_wake_rows=40, wake_eps=1e-3, vlm_iters=2)
            t0 = time.perf_counter()
            fzs, fxs, mys, eta_maxs = [], [], [], []
            for step in range(n_steps):
                t_now = step * dt
                s.step(dt, t_now, U=u_m, Udot=0.0, s_frame=u_m * t_now)
                _, ff, _ = s.get_vlm_diag()
                eta_cur, _ = s.get_fs()
                fzs.append(float(ff[2]))
                fxs.append(float(-ff[0]))
                mys.append(float(ff[4]))
                eta_maxs.append(float(np.max(np.abs(eta_cur))))
            el = time.perf_counter() - t0
        finally:
            s.close()
        # Average over final 12 steady steps (`drag_inv_N` = total inviscid drag D_i + D_w)
        results[label] = {
            "lift_N": float(np.mean(fzs[-12:])),
            "drag_inv_N": float(np.mean(fxs[-12:])),
            "pitch_m_circ_Nm": float(np.mean(mys[-12:])),
            "kelvin_eta_max_mm": float(np.mean(eta_maxs[-12:])) * 1000.0,
            "rho_kgm3": 1000.0,
            "fn_c": u_m / math.sqrt(9.80665 * (0.16 * scale)),
            "fn_z": u_m / math.sqrt(9.80665 * (0.50 * scale)),
            "wall_s": el,
        }
    return results


# ============================================================================
# 4. Main End-to-End Pipeline
# ============================================================================

def main():
    ap = argparse.ArgumentParser(description="Export @grad multi-foil hydrofoil to STEP/STL and cross-check in M7/M8.")
    ap.add_argument("--no-metal-fs", action="store_true", help="Skip live Metal GPU nonlinear free-surface cross-check.")
    args = ap.parse_args()

    t_all = time.perf_counter()
    lam_bin = find_lam_bin()
    vlm_grad_lay = os.path.join(ROOT, "lam_hullwave", "hullwave_vlm_grad.lay")
    step_path = os.path.join(ROOT, "validation", "cad", "hydrofoil_tfoil_grad_opt.step")
    stl_path = os.path.join(ROOT, "validation", "cad", "hydrofoil_tfoil_grad_opt.stl")
    json_path = os.path.join(ROOT, "validation", "results", "hullwave_vlm_grad_multifoil_opt.json")

    print("=== Step 1: Constrained 3-Surface T-Foil @grad Co-Design (35.0 kt / 18.0 m/s) ===")
    with tempfile.TemporaryDirectory(prefix="export_hw_vlm_grad_") as td:
        runner = KernelRunner(lam_bin, vlm_grad_lay, td, "f64", "c")
        opt = run_tfoil_codesign_opt(runner, n_iters=200)
        m0 = opt["metrics_init"]
        m1 = opt["metrics_opt"]
        print(
            f"  @grad Baseline : L={m0[0]:.1f}N, Di={m0[1]:.1f}N, Dv={m0[2]:.1f}N, Dtot={m0[1]+m0[2]:.1f}N, "
            f"My={m0[4]:+.1f}N*m, dMy/da={m0[5]:+.0f}, Mroot={m0[6]:.1f}N*m, cav={m0[7]:.3e}"
        )
        print(
            f"  @grad Optimized: L={m1[0]:.1f}N, Di={m1[1]:.1f}N, Dv={m1[2]:.1f}N, Dtot={m1[1]+m1[2]:.1f}N "
            f"({(1-(m1[1]+m1[2])/(m0[1]+m0[2]))*-100:+.1f}%), My={m1[4]:+.1f}N*m, dMy/da={m1[5]:+.0f}, "
            f"Mroot={m1[6]:.1f}N*m ({(1-m1[6]/m0[6])*-100:+.1f}%), cav={m1[7]:.3e} ({opt['elapsed_s']:.2f}s)"
        )

        print("\n=== Step 2: ISO 10303-21 AP214 NURBS STEP & Watertight Binary STL Export ===")
        cad = export_hydrofoil_step_and_stl(opt["packed_opt"], step_path, stl_path)
        sa = cad["step_audit"]
        print(
            f"  STEP: {os.path.relpath(step_path, ROOT)} ({sa['file_bytes']/1024:.1f} KB, "
            f"{sa['n_entities']} entities, {sa['n_solids']} MANIFOLD_SOLID_BREP solids, "
            f"chi={[s['chi'] for s in sa['solids']]}, max_seam_dev={sa['max_bspline_seam_dev_mm']:.2e} mm)"
        )
        print(f"  STL : {os.path.relpath(stl_path, ROOT)} ({cad['stl_bytes']/1024:.1f} KB, {cad['stl_total_tris']} tris, watertight):")
        for ss in cad["stl_solids"]:
            print(
                f"    - {ss['name']:16s}: {ss['n_tris']:4d} tris, open={ss['open_edges']}, nonman={ss['non_manifold_edges']}, "
                f"vol={ss['volume_cm3']:7.1f} cm^3, area={ss['surface_area_m2']:.4f} m^2"
            )

        print("\n=== Step 3: Independent Unsteady Shed-Wake M7 VLM Cross-Check (hullwave_vlm.lay) ===")
        vlm = VlmKernelLib(lam_bin, td)
        m7_base = cross_check_unsteady_m7_vlm(vlm, opt["packed_init"], opt["u_inf"], opt["rho"], opt["x_ref"], opt["z_ref"])
        m7_opt = cross_check_unsteady_m7_vlm(vlm, opt["packed_opt"], opt["u_inf"], opt["rho"], opt["x_ref"], opt["z_ref"])
        l_rel_opt = abs(m7_opt["lift_N"] - float(m1[0])) / float(m1[0])
        di_drop_m7 = (1.0 - m7_opt["drag_i_N"] / m7_base["drag_i_N"]) * 100.0
        print(
            f"  M7 Unsteady Baseline : L={m7_base['lift_N']:.1f}N (vs @grad {m0[0]:.1f}N), "
            f"Di={m7_base['drag_i_N']:.1f}N (vs @grad {m0[1]:.1f}N), "
            f"My_circ={m7_base['pitch_m_circ_Nm']:+.1f} + My_visc={m7_base['pitch_m_visc_Nm']:+.1f} = {m7_base['pitch_m_tot_Nm']:+.1f}N*m (vs @grad {m0[4]:+.1f})"
        )
        print(
            f"  M7 Unsteady Optimized: L={m7_opt['lift_N']:.1f}N (vs @grad {m1[0]:.1f}N, diff={l_rel_opt*100:.2f}%), "
            f"Di={m7_opt['drag_i_N']:.1f}N (vs @grad {m1[1]:.1f}N, M7 Di drop={-di_drop_m7:+.1f}%), "
            f"My_circ={m7_opt['pitch_m_circ_Nm']:+.1f} + My_visc={m7_opt['pitch_m_visc_Nm']:+.1f} = {m7_opt['pitch_m_tot_Nm']:+.1f}N*m (vs @grad {m1[4]:+.1f})"
        )
        assert l_rel_opt < 0.03, f"M7 unsteady VLM lift diverged from @grad: {l_rel_opt:.2%}"
        assert di_drop_m7 > 12.0, f"Expected >12% M7 unsteady induced drag reduction, got {di_drop_m7:.1f}%"
        assert abs(m7_opt["pitch_m_tot_Nm"] - float(m1[4])) < 25.0, (
            f"M7 total pitch moment diverged from @grad: {m7_opt['pitch_m_tot_Nm']} vs {m1[4]}"
        )

    metal_fs = None
    if not args.no_metal_fs:
        print("\n=== Step 4: Live Metal GPU High-Fn Near-Field Nonlinear Free-Surface + M7 VLM Cross-Check (1/3-Scale) ===")
        with tempfile.TemporaryDirectory(prefix="metal_fs_hydrofoil_") as td_gpu:
            metal_fs = cross_check_metal_nonlinear_fs(
                lam_bin, td_gpu, opt["packed_init"], opt["packed_opt"], opt["x_ref"], opt["z_ref"],
            )
        mb, mo = metal_fs["baseline"], metal_fs["optimized"]
        di_drop_gpu = (1.0 - mo["drag_inv_N"] / mb["drag_inv_N"]) * 100.0
        print(
            f"  Metal GPU FS Baseline  ({mb['wall_s']:.1f}s, Fn_c={mb['fn_c']:.2f}, Fn_z={mb['fn_z']:.2f}, rho=1000): "
            f"L={mb['lift_N']:.1f}N, D_inv={mb['drag_inv_N']:.2f}N, My_circ={mb['pitch_m_circ_Nm']:+.1f}N*m, |eta|_max={mb['kelvin_eta_max_mm']:.2f} mm"
        )
        print(
            f"  Metal GPU FS Optimized ({mo['wall_s']:.1f}s, Fn_c={mo['fn_c']:.2f}, Fn_z={mo['fn_z']:.2f}, rho=1000): "
            f"L={mo['lift_N']:.1f}N, D_inv={mo['drag_inv_N']:.2f}N ({-di_drop_gpu:+.1f}%), My_circ={mo['pitch_m_circ_Nm']:+.1f}N*m, |eta|_max={mo['kelvin_eta_max_mm']:.2f} mm"
        )
        assert abs(mo["lift_N"] - mb["lift_N"]) / mb["lift_N"] < 0.05, "Metal FS constant-lift mismatch"
        assert di_drop_gpu > 10.0, f"Expected >10% Metal GPU nonlinear FS drag reduction, got {di_drop_gpu:.1f}%"
        assert abs(mo["pitch_m_circ_Nm"]) < 0.15 * abs(mb["pitch_m_circ_Nm"]), "Metal GPU pitch trim not verified"

    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    summary = {
        "operating_point": {
            "u_inf_ms": opt["u_inf"],
            "rho_kgm3": opt["rho"],
            "nu_cst": opt["nu_cst"],
            "sigma_surf": opt["sigma_surf"],
            "x_ref_m": opt["x_ref"],
            "z_ref_m": opt["z_ref"],
        },
        "grad_opt": {
            "n_iters": opt["n_iters"],
            "elapsed_s": opt["elapsed_s"],
            "baseline": {
                "lift_N": float(m0[0]), "drag_i_N": float(m0[1]), "drag_v_N": float(m0[2]),
                "drag_tot_N": float(m0[1] + m0[2]), "L_over_D": float(m0[0] / (m0[1] + m0[2])),
                "pitch_m_Nm": float(m0[4]), "dMy_dAlpha_Nm_rad": float(m0[5]),
                "m_root_Nm": float(m0[6]), "cav_pen": float(m0[7]), "s_ref_m2": float(m0[8]),
            },
            "optimized": {
                "lift_N": float(m1[0]), "drag_i_N": float(m1[1]), "drag_v_N": float(m1[2]),
                "drag_tot_N": float(m1[1] + m1[2]), "L_over_D": float(m1[0] / (m1[1] + m1[2])),
                "pitch_m_Nm": float(m1[4]), "dMy_dAlpha_Nm_rad": float(m1[5]),
                "m_root_Nm": float(m1[6]), "cav_pen": float(m1[7]), "s_ref_m2": float(m1[8]),
            },
        },
        "cad_export": {
            "step_file": os.path.relpath(step_path, ROOT),
            "stl_file": os.path.relpath(stl_path, ROOT),
            "step_audit": cad["step_audit"],
            "stl_bytes": cad["stl_bytes"],
            "stl_total_tris": cad["stl_total_tris"],
            "stl_solids": cad["stl_solids"],
        },
        "m7_unsteady_vlm_crosscheck": {"baseline": m7_base, "optimized": m7_opt},
        "metal_gpu_nonlinear_fs_crosscheck": metal_fs,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nWrote summary -> {os.path.relpath(json_path, ROOT)}")
    print(f"ALL HYDROFOIL CAD EXPORT & M7/M8 CROSS-CHECK VERIFICATIONS PASSED ({time.perf_counter() - t_all:.1f}s)")


if __name__ == "__main__":
    main()
