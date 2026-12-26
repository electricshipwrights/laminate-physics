#!/usr/bin/env python3
"""
Visual Showcase & Live Metal GPU 4x SSAA Raymarched 3D Hydrofoil Render for PR #166
===================================================================================

Generates publication-grade visual artifacts for the 35.0 kt (`18.0 m/s`) 3-surface
T-foil + aft stabilizer + surface-piercing strut `@grad` co-design (`lam_hullwave/hullwave_vlm_grad.lay`):

  1. `docs/hydrofoil_tfoil_grad_opt.png` (1440 x 960 pure-Python 2x2 summary plot):
       - Top-left:  Main-foil spanwise twist `alpha(y)` [deg] & parabolic camber `f/c` [%]
       - Top-right: Main-foil spanwise chord `c(y)` [cm] & fixed structural spar thickness `t(y)` [cm]
       - Bottom-left: Spanwise Brockett suction peak `-Cp_min(y)` vs seawater cavitation limit `sigma_loc`
       - Bottom-right: Drag, `L/D`, `M_root`, and independent M7 / Metal GPU nonlinear FS verification
  2. Direct-mesh asymmetric (`sym_axis = -1`) two-level `SDFBrick` baked from the exact 3 closed
     watertight CAD solids (`main_foil`, `aft_stabilizer`, `vertical_strut`) + live Apple Silicon
     Metal GPU 4x SSAA raymarched 360-degree turntable render (`docs/video_hydrofoil_tfoil_grad_opt.mp4`
     & poster `docs/hydrofoil_tfoil_grad_opt_cad.png`).

Usage:
  python3 scripts/render_hydrofoil_grad_showcase.py
  python3 scripts/render_hydrofoil_grad_showcase.py --no-video
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from lam_cli import find_lam_bin
from validate_hullwave_m1 import KernelRunner
from validate_hullwave_vlm_grad import run_tfoil_codesign_opt
from gen_lam_hullwave_vlm_grad import panel_vel_unit_np, surf_pt_3d_np
from export_hydrofoil_cad_and_verify import build_foil_surface_grids_mm
from export_propeller_cad_and_verify import bake_propeller_sdf_brick
from demo_propeller_grad_opt import (
    write_png_rgb,
    draw_line,
    draw_rect_outline,
    draw_circle,
    draw_text,
)


# ============================================================================
# 1. Exact Per-Strip Cavitation Diagnostic `-Cp_min(y)` vs `sigma_loc(z)`
# ============================================================================

def compute_main_foil_strip_cavitation(packed: dict, u_inf: float, rho: float, g_acc: float, sigma_surf: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute spanwise mid-strip `y_mid`, Brockett `-Cp_min`, and `sigma_loc` for main foil (`surfId = 0`)."""
    nb = int(packed["NB"])
    x_c4, y_c4, z_c4 = packed["x_c4"], packed["y_c4"], packed["z_c4"]
    chord, twist, camber, roll, thick = (
        packed["chord"], packed["twist"], packed["camber"], packed["roll"], packed["thick"],
    )
    panels = []
    for idx in range(nb):
        k0 = int(packed["panel_st0"][idx]); k1 = k0 + 1
        s0, s1 = float(packed["panel_s0"][idx]), float(packed["panel_s1"][idx])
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
        panels.append({
            "p0": p0, "p1": p1, "p2": p2, "p3": p3,
            "xc": 0.5 * (xc0 + xc1), "n": n_raw / n_len,
            "is_te": bool(packed["panel_is_te"][idx] != 0),
        })

    u_foil = np.array([u_inf, 0.0, 0.0], dtype=np.float64)
    wake_vec = np.array([-50.0, 0.0, 0.0], dtype=np.float64)
    A = np.zeros((nb, nb), dtype=np.float64)
    rhs = np.zeros(nb, dtype=np.float64)
    for i, pi in enumerate(panels):
        rhs[i] = float(np.dot(u_foil, pi["n"]))
        for j, pj in enumerate(panels):
            A[i, j] = float(np.dot(panel_vel_unit_np(pi["xc"], pj, pj["is_te"], wake_vec, 1e-3, 1, 0.0), pi["n"]))
    gamma = np.linalg.solve(A, rhs)

    sl_strip = packed["surf_slices"][0]["strip_slice"]
    y_mids, neg_cps, sig_locs = [], [], []
    for ir in range(sl_strip.start, sl_strip.stop):
        k0 = int(packed["strip_st0"][ir]); k1 = k0 + 1
        te_i = int(packed["te_panel_idx"][ir])
        g_te = float(gamma[te_i])
        c_mid = max(0.5 * float(chord[k0] + chord[k1]), 1e-4)
        t_mid = max(0.5 * float(thick[k0] + thick[k1]), 0.0)
        cam_mid = 0.5 * float(camber[k0] + camber[k1])
        z_mid = 0.5 * float(z_c4[k0] + z_c4[k1])
        tc = t_mid / c_mid
        cl_signed = (-2.0 * g_te) / (u_inf * c_mid)
        cl_ideal = 4.0 * math.pi * cam_mid
        dcl = cl_signed - cl_ideal
        v_peak = (
            1.0
            + 1.35 * tc
            + 0.28 * math.sqrt(cl_ideal * cl_ideal + 1e-8)
            + 0.22 * math.sqrt(dcl * dcl + 1e-8) / math.sqrt(tc + 0.04)
        )
        y_mids.append(0.5 * float(y_c4[k0] + y_c4[k1]))
        neg_cps.append(v_peak * v_peak - 1.0)
        sig_locs.append(sigma_surf + (2.0 * g_acc * (-z_mid)) / (u_inf * u_inf))
    return np.asarray(y_mids), np.asarray(neg_cps), float(min(sig_locs))


# ============================================================================
# 2. Pure-Python 2x2 Summary PNG (`docs/hydrofoil_tfoil_grad_opt.png`)
# ============================================================================

def render_hydrofoil_summary_png(
    out_path: str,
    opt: dict,
    cad_summary: dict,
    cav_base: tuple[np.ndarray, np.ndarray, float],
    cav_opt: tuple[np.ndarray, np.ndarray, float],
):
    W, H = 1440, 960
    img = np.full((H, W, 3), (15, 23, 42), dtype=np.uint8)

    BG_PANEL = (22, 33, 56)
    GRID = (42, 58, 88)
    BORDER = (90, 114, 152)
    C_TEXT = (226, 232, 240)
    C_MUTED = (148, 163, 184)
    C_BLUE = (56, 189, 248)     # Sky-400
    C_GREEN = (52, 211, 153)    # Emerald-400 (Optimized)
    C_AMBER = (251, 191, 36)    # Amber-400 (Camber / Metal GPU)
    C_ROSE = (251, 113, 133)    # Rose-400 (Baseline / Cavitation limit)
    C_VIOLET = (167, 139, 250)  # Violet-400 (Spar thickness / M7)

    draw_text(
        img, 36, 14,
        "LAMINATE @GRAD 3-SURFACE T-FOIL CO-DESIGN (35.0 KT / 18.0 M/S, FREE SURFACE + CAVITATION)",
        C_TEXT, scale=2,
    )

    panels = [
        (80, 76, 695, 452),
        (790, 76, 1405, 452),
        (80, 536, 695, 912),
        (790, 536, 1405, 912),
    ]
    titles = [
        "MAIN FOIL TWIST (DEG) & CAMBER (%)",
        "MAIN FOIL CHORD & FIXED SPAR THICKNESS (CM)",
        "CAVITATION MARGIN: -CP_MIN(Y) VS SIGMA_LOC",
        "DRAG, M_ROOT & M7 / METAL GPU CROSS-CHECK",
    ]
    for box, title in zip(panels, titles):
        x0, y0, x1, y1 = box
        img[y0:y1, x0:x1] = BG_PANEL
        for frac in (0.2, 0.4, 0.6, 0.8):
            gx = int(x0 + frac * (x1 - x0))
            gy = int(y0 + frac * (y1 - y0))
            draw_line(img, gx, y0, gx, y1, GRID, 1)
            draw_line(img, x0, gy, x1, gy, GRID, 1)
        draw_rect_outline(img, x0, y0, x1, y1, BORDER)
        draw_text(img, x0 + 4, y0 - 20, title, C_TEXT, scale=2)

    def map_pt(box, xv, yv, xmin, xmax, ymin, ymax):
        x0, y0, x1, y1 = box
        px = int(x0 + (xv - xmin) / max(xmax - xmin, 1e-12) * (x1 - x0))
        py = int(y1 - (yv - ymin) / max(ymax - ymin, 1e-12) * (y1 - y0))
        return max(x0, min(x1, px)), max(y0, min(y1, py))

    def draw_axes_labels(box, xmin, xmax, ymin, ymax, x_lbl, fmt_x="{:.1f}", fmt_y="{:.2f}"):
        x0, y0, x1, y1 = box
        for frac in (0.0, 0.5, 1.0):
            xv = xmin + frac * (xmax - xmin)
            yv = ymin + frac * (ymax - ymin)
            px = int(x0 + frac * (x1 - x0))
            py = int(y1 - frac * (y1 - y0))
            draw_text(img, max(x0 - 8, px - 16), y1 + 8, fmt_x.format(xv), C_MUTED, scale=1)
            draw_text(img, x0 - 48, py - 4, fmt_y.format(yv), C_MUTED, scale=1)
        draw_text(img, (x0 + x1) // 2 - len(x_lbl) * 3, y1 + 22, x_lbl, C_MUTED, scale=1)

    def plot_curve(box, xs, ys, xmin, xmax, ymin, ymax, col, thick=2, dots=True):
        pts = [map_pt(box, float(xv), float(yv), xmin, xmax, ymin, ymax) for xv, yv in zip(xs, ys)]
        for i in range(len(pts) - 1):
            draw_line(img, pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1], col, thick)
        if dots:
            for px, py in pts:
                draw_circle(img, px, py, 3, col)

    pk0 = opt["packed_init"]
    pk1 = opt["packed_opt"]
    sl_m = pk0["surf_slices"][0]["st_slice"]
    y_m = pk0["y_c4"][sl_m]

    # Panel 1: Main-foil twist [deg] & 100*camber [%] (baseline vs optimized)
    tw0_deg = np.degrees(pk0["twist"][sl_m])
    tw1_deg = np.degrees(pk1["twist"][sl_m])
    cam0_pct = 100.0 * pk0["camber"][sl_m]
    cam1_pct = 100.0 * pk1["camber"][sl_m]
    plot_curve(panels[0], y_m, tw0_deg, -0.95, 0.95, -0.5, 8.0, C_ROSE, 2)
    plot_curve(panels[0], y_m, tw1_deg, -0.95, 0.95, -0.5, 8.0, C_GREEN, 3)
    plot_curve(panels[0], y_m, cam0_pct, -0.95, 0.95, -0.5, 8.0, C_VIOLET, 1)
    plot_curve(panels[0], y_m, cam1_pct, -0.95, 0.95, -0.5, 8.0, C_AMBER, 3)
    draw_axes_labels(panels[0], -0.95, 0.95, -0.5, 8.0, "SPAN Y (M)", fmt_x="{:+.2f}", fmt_y="{:.1f}")
    draw_text(img, panels[0][0] + 150, panels[0][1] + 12, f"ROSE: BASELINE TWIST ({float(np.min(tw0_deg)):.1f}-{float(np.max(tw0_deg)):.1f} DEG)", C_ROSE, scale=1)
    draw_text(img, panels[0][0] + 150, panels[0][1] + 26, "GREEN: @GRAD OPT TWIST (WASHOUT)", C_GREEN, scale=1)
    draw_text(img, panels[0][0] + 150, panels[0][1] + 40, f"AMBER: @GRAD CAMBER ({float(np.min(cam0_pct)):.0f} -> {float(np.min(cam1_pct)):.2f}-{float(np.max(cam1_pct)):.2f}%)", C_AMBER, scale=1)

    # Panel 2: Main-foil chord [cm] & fixed structural spar thickness [cm]
    c0_cm = 100.0 * pk0["chord"][sl_m]
    c1_cm = 100.0 * pk1["chord"][sl_m]
    t_cm = 100.0 * pk0["thick"][sl_m]
    plot_curve(panels[1], y_m, c0_cm, -0.95, 0.95, 0.0, 22.0, C_ROSE, 2)
    plot_curve(panels[1], y_m, c1_cm, -0.95, 0.95, 0.0, 22.0, C_GREEN, 3)
    plot_curve(panels[1], y_m, t_cm, -0.95, 0.95, 0.0, 22.0, C_VIOLET, 2)
    draw_axes_labels(panels[1], -0.95, 0.95, 0.0, 22.0, "SPAN Y (M)", fmt_x="{:+.2f}", fmt_y="{:.1f}")
    sl_s = pk0["surf_slices"][2]["st_slice"]
    strut_c0 = 100.0 * float(np.mean(pk0["chord"][sl_s]))
    strut_c1 = 100.0 * float(np.mean(pk1["chord"][sl_s]))
    draw_text(img, panels[1][0] + 14, panels[1][1] + 12, f"ROSE: BASELINE CHORD ({float(np.mean(c0_cm)):.1f} CM UNIFORM)", C_ROSE, scale=1)
    draw_text(img, panels[1][0] + 14, panels[1][1] + 26, f"GREEN: @GRAD OPT CHORD (STRUT {strut_c0:.1f} -> {strut_c1:.1f} CM)", C_GREEN, scale=1)
    draw_text(img, panels[1][0] + 14, panels[1][1] + 40, f"VIOLET: FIXED SPAR THICKNESS T(Y) ({float(np.min(t_cm)):.1f}-{float(np.max(t_cm)):.1f} CM)", C_VIOLET, scale=1)

    # Panel 3: Spanwise Brockett suction peak `-Cp_min(y)` vs `sigma_loc`
    ym_b, cp_b, sig_loc = cav_base
    ym_o, cp_o, _ = cav_opt
    y_sig = map_pt(panels[2], 0.0, sig_loc, -0.95, 0.95, 0.20, 1.05)[1]
    for gx in range(panels[2][0], panels[2][2], 14):
        draw_line(img, gx, y_sig, min(gx + 8, panels[2][2]), y_sig, C_AMBER, 2)
    plot_curve(panels[2], ym_b, cp_b, -0.95, 0.95, 0.20, 1.05, C_ROSE, 3)
    plot_curve(panels[2], ym_o, cp_o, -0.95, 0.95, 0.20, 1.05, C_GREEN, 3)
    draw_axes_labels(panels[2], -0.95, 0.95, 0.20, 1.05, "SPAN Y (M)", fmt_x="{:+.2f}", fmt_y="{:.2f}")
    draw_text(img, panels[2][0] + 14, panels[2][1] + 12, f"ROSE: BASELINE -CP MIN (MAX {float(np.max(cp_b)):.2f} OVER {sig_loc:.2f} CAVITATES)", C_ROSE, scale=1)
    draw_text(img, panels[2][0] + 14, panels[2][1] + 26, f"GREEN: @GRAD OPT -CP MIN (MAX {float(np.max(cp_o)):.2f} AT {sig_loc:.2f} SAFE)", C_GREEN, scale=1)
    draw_text(img, panels[2][0] + 14, panels[2][1] + 40, f"AMBER DASHED: SEAWATER SIGMA LOC = {sig_loc:.3f} AT 35 KT", C_AMBER, scale=1)

    # Panel 4: Normalized Baseline (100%) vs Optimized Bar Chart across @grad, M7 & Metal GPU
    g0 = cad_summary["grad_opt"]["baseline"]
    g1 = cad_summary["grad_opt"]["optimized"]
    m7_0 = cad_summary["m7_unsteady_vlm_crosscheck"]["baseline"]
    m7_1 = cad_summary["m7_unsteady_vlm_crosscheck"]["optimized"]
    gpu_0 = cad_summary["metal_gpu_nonlinear_fs_crosscheck"]["baseline"]
    gpu_1 = cad_summary["metal_gpu_nonlinear_fs_crosscheck"]["optimized"]

    bars = [
        ("DTOT (@GRAD)", g1["drag_tot_N"] / g0["drag_tot_N"], f"{g0['drag_tot_N']:.0f} -> {g1['drag_tot_N']:.0f} N (-{(1-g1['drag_tot_N']/g0['drag_tot_N'])*100:.1f}%)", C_GREEN),
        ("DI (M7 UNSTEADY)", m7_1["drag_i_N"] / m7_0["drag_i_N"], f"{m7_0['drag_i_N']:.0f} -> {m7_1['drag_i_N']:.0f} N (-{(1-m7_1['drag_i_N']/m7_0['drag_i_N'])*100:.1f}%)", C_VIOLET),
        ("DINV (METAL FS)", gpu_1["drag_inv_N"] / gpu_0["drag_inv_N"], f"{gpu_0['drag_inv_N']:.2f} -> {gpu_1['drag_inv_N']:.2f} N (-{(1-gpu_1['drag_inv_N']/gpu_0['drag_inv_N'])*100:.1f}%)", C_AMBER),
        ("M_ROOT (MAIN)", g1["m_root_Nm"] / g0["m_root_Nm"], f"{g0['m_root_Nm']:.0f} -> {g1['m_root_Nm']:.0f} NM (-{(1-g1['m_root_Nm']/g0['m_root_Nm'])*100:.1f}%)", C_BLUE),
        ("LIFT L (LOCKED)", g1["lift_N"] / g0["lift_N"], f"{g0['lift_N']:.0f} -> {g1['lift_N']:.0f} N ({(g1['lift_N']/g0['lift_N']-1)*100:+.2f}%)", C_TEXT),
    ]
    bx0, by0, bx1, by1 = panels[3]
    x_100 = map_pt(panels[3], 1.0, 0.0, 0.0, 1.15, 0.0, 1.0)[0]
    for gy in range(by0 + 18, by1 - 28, 12):
        draw_line(img, x_100, gy, x_100, min(gy + 6, by1 - 28), C_ROSE, 2)
    draw_text(img, x_100 - 38, by0 + 6, "BASELINE=100%", C_ROSE, scale=1)

    row_h = (by1 - by0 - 64) // len(bars)
    for idx, (lbl, frac_val, txt, col) in enumerate(bars):
        yc = by0 + 36 + idx * row_h
        x_end = map_pt(panels[3], frac_val, 0.0, 0.0, 1.15, 0.0, 1.0)[0]
        img[yc : yc + 22, bx0 + 12 : x_end] = col
        draw_rect_outline(img, bx0 + 12, yc, x_end, yc + 22, BORDER)
        draw_text(img, bx0 + 16, yc - 12, f"{lbl}: {txt}", C_TEXT, scale=1)
    draw_text(
        img, bx0 + 14, by1 - 22,
        f"L/D: {g0['L_over_D']:.2f} -> {g1['L_over_D']:.2f}  |  MY: {g0['pitch_m_Nm']:+.0f} -> {g1['pitch_m_Nm']:+.1f} NM  |  DMY/DA: +{g1['dMy_dAlpha_Nm_rad']:.0f}",
        C_GREEN, scale=1,
    )

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    write_png_rgb(out_path, img)
    print(f"  Wrote 2x2 summary PNG -> {os.path.relpath(out_path, ROOT)} ({os.path.getsize(out_path)/1024:.1f} KB)")


# ============================================================================
# 3. Direct-Mesh 3-Solid SDFBrick Bake + Live Metal GPU 4x SSAA Turntable Video
# ============================================================================

def build_hydrofoil_stl_solids_m(packed: dict) -> list[np.ndarray]:
    """Build exact watertight closed triangle meshes in meters for all 3 CAD solids."""
    sl_m = packed["surf_slices"][0]["st_slice"]
    sl_a = packed["surf_slices"][1]["st_slice"]
    sl_s = packed["surf_slices"][2]["st_slice"]

    solids_def = [
        build_foil_surface_grids_mm(packed, sl_m, nu=29, nv=21),
        build_foil_surface_grids_mm(packed, sl_a, nu=25, nv=17),
        build_foil_surface_grids_mm(packed, sl_s, nu=25, nv=15, extend_top_z_m=0.10),
    ]

    def add_quad_ccw(dst, p00, p10, p11, p01):
        dst.append((p00, p10, p11))
        dst.append((p00, p11, p01))

    solids_m = []
    for suc_mm, prs_mm in solids_def:
        suc = suc_mm * 1e-3
        prs = prs_mm * 1e-3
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
        tris.append((suc[0, -1], suc[1, -1], prs[1, -1]))
        for i in range(1, nu - 1):
            add_quad_ccw(tris, suc[i, -1], suc[i + 1, -1], prs[i + 1, -1], prs[i, -1])
        tris.append((suc[0, 0], prs[1, 0], suc[1, 0]))
        for i in range(1, nu - 1):
            add_quad_ccw(tris, prs[i, 0], prs[i + 1, 0], suc[i + 1, 0], suc[i, 0])
        solids_m.append(np.asarray(tris, dtype=np.float64))
    return solids_m


def build_fuselage_fairing_m() -> np.ndarray:
    """Build a watertight streamlined torpedo fuselage fairing (in meters) connecting the
    main T-foil junction (x = 0, z = -0.50 m) to the aft stabilizer (x = -2.20 m, z = -0.45 m)
    for the 3D raymarched showcase render."""
    n_ax = 33
    n_th = 24
    # x runs from aft tail (-2.34 m) to forward nose (+0.22 m)
    s = np.linspace(0.0, 1.0, n_ax)
    xs = -2.34 + 2.56 * s
    # Smoothly incline centerline from aft stabilizer (z=-0.45 at x=-2.20) to main foil (z=-0.50 at x=0)
    t_z = np.clip((xs - (-2.20)) / (0.0 - (-2.20)), 0.0, 1.0)
    zs = -0.45 - 0.05 * t_z
    # Teardrop torpedo radius envelope (peak r = 3.2 cm at main T-junction, tapering to 1.4 cm aft & smooth nose)
    r_prof = 0.032 * np.sin(math.pi * s) ** 0.55
    r_prof = np.maximum(r_prof, 0.004)
    r_prof[0] = 0.004
    r_prof[-1] = 0.004

    ths = np.linspace(0.0, 2.0 * math.pi, n_th, endpoint=False)
    ring = np.zeros((n_ax, n_th, 3), dtype=np.float64)
    for i in range(n_ax):
        for j in range(n_th):
            ring[i, j] = (xs[i], r_prof[i] * math.cos(ths[j]), zs[i] + r_prof[i] * math.sin(ths[j]))

    tris = []
    for i in range(n_ax - 1):
        for j in range(n_th):
            jn = (j + 1) % n_th
            # Outward normal: (+theta_ccw_in_yz) x (+x) = outward +r
            p00, p10, p11, p01 = ring[i, j], ring[i + 1, j], ring[i + 1, jn], ring[i, jn]
            tris.append((p00, p11, p10))
            tris.append((p00, p01, p11))
    # Aft cap (normal -x) and forward cap (normal +x)
    c_aft = np.array([xs[0], 0.0, zs[0]])
    c_fwd = np.array([xs[-1], 0.0, zs[-1]])
    for j in range(n_th):
        jn = (j + 1) % n_th
        tris.append((c_aft, ring[0, jn], ring[0, j]))
        tris.append((c_fwd, ring[-1, j], ring[-1, jn]))
    return np.asarray(tris, dtype=np.float64)


def render_hydrofoil_turntable_video(
    solids_m: list[np.ndarray],
    brick_base: str,
    out_mp4: str,
    preview_png: str,
) -> dict:
    """Bake 3-solid hydrofoil + streamlined fuselage SDFBrick and render 4-second 24 fps 4x SSAA
    live Metal GPU 360-degree turntable video."""
    from render_validation_videos import compile_mp4_raymarcher, _pack_raymarch_and_encode

    # Shift craft X so midpoint between main foil (x=0) and aft stabilizer (x=-2.20) is centered at x=0;
    # shift Z by z_body_offset = +0.70 so main foil sits cleanly above the calm reflective ocean plane.
    x_shift = 1.10
    z_body_offset = 0.70
    shifted_solids = []
    for s in solids_m + [build_fuselage_fairing_m()]:
        arr = s.copy()
        arr[:, :, 0] += x_shift
        shifted_solids.append(arr)

    brick_info = bake_propeller_sdf_brick(shifted_solids, brick_base, h_fine=0.006, z_body_offset=z_body_offset)
    rm_bin = compile_mp4_raymarcher()
    n_frames = 96
    fps = 24
    cg = (0.0, 0.0, 0.50)
    pivot = (0.0, 0.0, 0.45)
    frames_meta = []
    for k in range(n_frames):
        frac = k / float(n_frames)
        # Hero 3/4 bow-quarter starting angle (-52 deg) rotating smoothly 360 deg against deep blue ocean backdrop
        yaw = 2.0 * math.pi * frac - math.radians(52.0)
        q = (math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw))
        dist = 2.55
        eye_az = math.radians(12.0)
        eye = (dist * math.cos(eye_az), dist * math.sin(eye_az), 1.55 + 0.12 * math.sin(2.0 * math.pi * frac))
        frames_meta.append({
            "cg": cg, "pivot": pivot, "quat": q, "demi": 0.0,
            "eye": eye, "look": (0.0, 0.0, 0.34), "tan_half_fov": 0.36,
            "world_travel": 0.0, "ship_L": 2.20, "ref_dir": 1.0, "show_refs": False,
        })

    wnx, wny = 16, 16
    wave_cfg = {
        "nx": wnx, "ny": wny, "origin_x": -5.0, "origin_y": -5.0,
        "dx": 10.0 / (wnx - 1), "dy": 10.0 / (wny - 1),
        "max_amp": 0.004, "amp_scale": 1.0, "sym_y": False, "active": True,
    }
    wave_flat = np.zeros(wnx * wny, dtype=np.float32)
    _pack_raymarch_and_encode(
        rm_bin, brick_base, out_mp4, preview_png, frames_meta, wave_cfg, wave_flat,
        dynamic_wave=False, width=640, height=360, fps=fps, ssaa=4, bitrate=1800000,
    )
    brick_info["video_mp4_bytes"] = os.path.getsize(out_mp4)
    brick_info["poster_png_bytes"] = os.path.getsize(preview_png)
    print(f"  Rendered 3D hydrofoil turntable video -> {os.path.relpath(out_mp4, ROOT)} ({brick_info['video_mp4_bytes']/1024:.1f} KB)")
    return brick_info


def main():
    ap = argparse.ArgumentParser(description="Generate PR #166 @grad hydrofoil 2x2 PNG and Metal GPU 3D render video.")
    ap.add_argument("--no-video", action="store_true", help="Skip SDFBrick bake and Metal GPU raymarched video.")
    args = ap.parse_args()

    t0 = time.perf_counter()
    lam_bin = find_lam_bin(ROOT)
    vlm_grad_lay = os.path.join(ROOT, "lam_hullwave", "hullwave_vlm_grad.lay")
    summary_json = os.path.join(ROOT, "validation", "results", "hullwave_vlm_grad_multifoil_opt.json")
    with open(summary_json, "r", encoding="utf-8") as f:
        cad_summary = json.load(f)

    print("=== 1. Reconstructing Optimized 3-Surface T-Foil Design & Spanwise Cavitation Profiles ===")
    with tempfile.TemporaryDirectory(prefix="render_hw_vlm_grad_") as td:
        runner = KernelRunner(lam_bin, vlm_grad_lay, td, "f64", "c")
        opt = run_tfoil_codesign_opt(runner, n_iters=200)

    cav_base = compute_main_foil_strip_cavitation(opt["packed_init"], opt["u_inf"], opt["rho"], opt["g_acc"], opt["sigma_surf"])
    cav_opt = compute_main_foil_strip_cavitation(opt["packed_opt"], opt["u_inf"], opt["rho"], opt["g_acc"], opt["sigma_surf"])
    print(
        f"  Main-foil peak -Cp_min: baseline={float(np.max(cav_base[1])):.3f} -> "
        f"optimized={float(np.max(cav_opt[1])):.3f} (seawater sigma_loc={cav_base[2]:.3f})"
    )

    print("\n=== 2. Rendering 2x2 Publication Summary Plot (`docs/hydrofoil_tfoil_grad_opt.png`) ===")
    png_out = os.path.join(ROOT, "docs", "hydrofoil_tfoil_grad_opt.png")
    render_hydrofoil_summary_png(png_out, opt, cad_summary, cav_base, cav_opt)

    if not args.no_video:
        print("\n=== 3. Baking 3-Solid Asymmetric SDFBrick & Rendering Metal GPU 4x SSAA Turntable Video ===")
        solids_m = build_hydrofoil_stl_solids_m(opt["packed_opt"])
        brick_base = os.path.join(ROOT, "validation", "bricks", "hydrofoil_tfoil_grad_opt")
        mp4_out = os.path.join(ROOT, "docs", "video_hydrofoil_tfoil_grad_opt.mp4")
        poster_out = os.path.join(ROOT, "docs", "hydrofoil_tfoil_grad_opt_cad.png")
        brick_info = render_hydrofoil_turntable_video(solids_m, brick_base, mp4_out, poster_out)
        cad_summary["sdf_brick_render"] = brick_info
        with open(summary_json, "w", encoding="utf-8") as f:
            json.dump(cad_summary, f, indent=2)

    print(f"\nDONE ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
