#!/usr/bin/env python3
"""
Demo 2: Blade-Resolved Rotating Marine Propeller Open-Water VLM (`PPTC VP1304`)
=============================================================================

Reconstructs the exact 5-bladed skewed, raked, cambered mean surface of the
SVA Potsdam Propeller Test Case (`VP1304`, D = 0.250 m, Z = 5, P0.7/D = 1.635,
skew = 18.837 deg) directly from the 12-radius x 43-station PFF blade table in
`validation/literature/pptc_vp1304_propeller.json`, and drives the existing
compiled Laminate M7 Vortex-Lattice Method kernels (`lam_hullwave/hullwave_vlm.lay`)
with rigid-body shaft rotation and a 5-bladed helical trailing vortex-ring wake.

Zero kernel edits required: validates `hw_vlm_transform_f64`, `hw_vlm_solve_gamma_f64`,
`hw_vlm_forces_f64`, and `hw_vlm_wake_step_f64` directly against SVA Report 3752
(Barkmann 2011) `n = 15 rps` blades-only EFD and Zenodo 22702638 OpenFOAM v2512 RANS.

Outputs:
  - Printed comparison table (Inviscid VLM, VLM + Hoerner viscous profile drag,
    SVA Report 3752 EFD, OpenFOAM v2512 RANS) across J = 0.60..1.46
  - JSON results: `validation/results/demo_propeller_vlm_vp1304.json`
  - Pure-Python rasterized 2-panel figure (3D helical wake + open-water curves):
    `docs/propeller_vlm_vp1304.png` (optional `--png`)

Usage:
  python3 scripts/demo_propeller_vlm_vp1304.py
  python3 scripts/demo_propeller_vlm_vp1304.py --nc 6 --nr 8 --nrev 3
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
import zlib
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from lam_cli import find_lam_bin
from validate_hullwave_vlm import (
    NP_PANEL,
    NP_RING,
    NP_VEC3,
    VlmKernelLib,
)


def load_vp1304_dataset():
    path = os.path.join(ROOT, "validation", "literature", "pptc_vp1304_propeller.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_vp1304_blade_panels(
    ds: dict,
    nc: int = 6,
    nr: int = 8,
    core_eps: float = 0.08,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """
    Build body-frame 3D VLM panels (`NP_PANEL`) for all Z=5 blades of PPTC VP1304
    directly from the 12-radius x 43-station PFF section coordinates.

    Frame conventions (right-handed):
      - Shaft along x: `-x` = forward (thrust direction), `+x` = aft (inflow direction)
      - Right-handed propeller viewed from aft looking forward rotates CW:
        `omega = (-2*pi*n, 0, 0)` so top blade at `(0, 0, +r)` moves toward `+y` (starboard).
      - Each panel uses standard VLM 1/4-chord vortex ring (`p0->p1` at 25% panel chord,
        `p2->p3` at 25% of next panel, TE shifted 25% past physical TE) and 3/4-chord
        collocation `xc`.
    """
    part = ds["particulars"]
    Z = int(part["num_blades_Z"])
    D = float(part["diameter_m"])
    R = 0.5 * D
    sections = ds["geometry"]["radial_summary_and_sections_pff"]

    # Extract radial arrays (mm -> m) and normalized camber/thickness profiles
    r_tab = np.array([s["r_mm"] * 1e-3 for s in sections], dtype=np.float64)
    c_tab = np.array([s["chord_mm"] * 1e-3 for s in sections], dtype=np.float64)
    p_tab = np.array([s["pitch_mm"] * 1e-3 for s in sections], dtype=np.float64)
    le_tab = np.array([s["dist_leading_edge_mm"] * 1e-3 for s in sections], dtype=np.float64)
    rk_tab = np.array([s["rake_mm"] * 1e-3 for s in sections], dtype=np.float64)
    tmax_tab = np.array([s["max_thickness_mm"] * 1e-3 for s in sections], dtype=np.float64)

    # For each PFF radius, extract (s_norm in [0,1], y_camber_m)
    s_grid = np.linspace(0.0, 1.0, 65)
    camber_grid = np.zeros((len(sections), len(s_grid)), dtype=np.float64)
    for k, sec in enumerate(sections):
        st = np.array(sec["stations_s_suction_pressure_mm"], dtype=np.float64)
        s_raw = st[:, 0]
        s_norm = np.clip((s_raw - s_raw[0]) / max(s_raw[-1] - s_raw[0], 1e-12), 0.0, 1.0)
        y_cam = 0.5 * (st[:, 1] + st[:, 2]) * 1e-3
        # Ensure strictly increasing s for interpolation
        order = np.argsort(s_norm)
        s_u, idx_u = np.unique(s_norm[order], return_index=True)
        camber_grid[k, :] = np.interp(s_grid, s_u, y_cam[order][idx_u])

    # Cosine-clustered radial grid from hub (r/R=0.30) to tip (r/R=0.995, avoiding degenerate zero chord at 1.0)
    r_min = r_tab[0]
    r_max = 0.995 * R
    eta_r = np.linspace(0.0, 1.0, nr + 1)
    # Mild tip clustering
    r_nodes = r_min + (r_max - r_min) * np.sin(0.5 * math.pi * eta_r)
    # Uniform chordwise grid (standard Katz-Plotkin VLM)
    s_nodes = np.linspace(0.0, 1.0, nc + 1)

    def eval_surface(r_val: float, s_val: float, theta_b: float) -> np.ndarray:
        """Map (r, s in [0, 1.25], blade azimuth theta_b) to 3D Cartesian (x, y, z)."""
        c_val = float(np.interp(r_val, r_tab, c_tab))
        p_val = float(np.interp(r_val, r_tab, p_tab))
        le_val = float(np.interp(r_val, r_tab, le_tab))
        rk_val = float(np.interp(r_val, r_tab, rk_tab))
        beta = math.atan2(p_val, 2.0 * math.pi * r_val)

        # Interpolate camber radially & chordwise (linearly extrapolate flat beyond s=1 for TE ring)
        idx = int(np.searchsorted(r_tab, r_val)) - 1
        idx = max(0, min(len(r_tab) - 2, idx))
        w = (r_val - r_tab[idx]) / max(r_tab[idx + 1] - r_tab[idx], 1e-12)
        w = max(0.0, min(1.0, w))
        cam_prof = (1.0 - w) * camber_grid[idx] + w * camber_grid[idx + 1]
        if s_val <= 1.0:
            y_cam = float(np.interp(s_val, s_grid, cam_prof))
        else:
            # Extrapolate tangent at trailing edge
            slope = (cam_prof[-1] - cam_prof[-2]) / (s_grid[-1] - s_grid[-2])
            y_cam = float(cam_prof[-1] + slope * (s_val - 1.0))

        xi = s_val * c_val - le_val
        x_cyl = rk_val + xi * math.sin(beta) - y_cam * math.cos(beta)
        s_th = -xi * math.cos(beta) - y_cam * math.sin(beta)
        th = theta_b + s_th / r_val
        return np.array([x_cyl, r_val * math.sin(th), r_val * math.cos(th)], dtype=np.float64)

    nb = Z * nc * nr
    ns = Z * nr
    panels = np.zeros(nb, dtype=NP_PANEL)
    te_idx_map = np.zeros(ns, dtype=np.int32)
    # Per-panel metadata for Hoerner viscous profile drag calculation
    visc_meta = np.zeros((nb, 4), dtype=np.float64)  # (r_mid, c_mid, t_over_c, dA)

    pid = 0
    for b in range(Z):
        theta_b = 2.0 * math.pi * b / Z
        for ir in range(nr):
            r0 = r_nodes[ir]
            r1 = r_nodes[ir + 1]
            r_mid = 0.5 * (r0 + r1)
            c_mid = float(np.interp(r_mid, r_tab, c_tab))
            t_mid = float(np.interp(r_mid, r_tab, tmax_tab))
            tc_mid = t_mid / max(c_mid, 1e-6)
            span_col = b * nr + ir

            for ic in range(nc):
                ds_c = s_nodes[ic + 1] - s_nodes[ic]
                s_le_v = s_nodes[ic] + 0.25 * ds_c
                s_te_v = s_nodes[ic + 1] + 0.25 * ds_c
                s_col = s_nodes[ic] + 0.75 * ds_c

                # Physical panel corners for area & exact surface normal at 3/4-chord
                g00 = eval_surface(r0, s_nodes[ic], theta_b)
                g10 = eval_surface(r1, s_nodes[ic], theta_b)
                g01 = eval_surface(r0, s_nodes[ic + 1], theta_b)
                g11 = eval_surface(r1, s_nodes[ic + 1], theta_b)
                diag1 = g01 - g10
                diag2 = g11 - g00
                area = 0.5 * float(np.linalg.norm(np.cross(diag1, diag2)))

                # Vortex ring corners: p0=outer LE, p1=inner LE, p2=inner TE, p3=outer TE
                # so (p1-p0) x (p2-p1) points toward +e_n (suction side / forward)
                p0 = eval_surface(r1, s_le_v, theta_b)
                p1 = eval_surface(r0, s_le_v, theta_b)
                p2 = eval_surface(r0, s_te_v, theta_b)
                p3 = eval_surface(r1, s_te_v, theta_b)

                # Collocation point and surface normal at (r_mid, s_col)
                xc = eval_surface(r_mid, s_col, theta_b)
                t_c = eval_surface(r_mid, min(s_col + 0.02, 1.0), theta_b) - eval_surface(r_mid, max(s_col - 0.02, 0.0), theta_b)
                t_r = eval_surface(min(r_mid + 0.002, r_max), s_col, theta_b) - eval_surface(max(r_mid - 0.002, r_min), s_col, theta_b)
                # (-t_r) x t_c points along +e_n (suction side)
                n_vec = np.cross(-t_r, t_c)
                n_norm = float(np.linalg.norm(n_vec))
                n_vec = n_vec / max(n_norm, 1e-12)

                up_idx = (pid - 1) if ic > 0 else -1
                is_te = 1 if ic == (nc - 1) else 0
                if is_te:
                    te_idx_map[span_col] = pid

                panels[pid]["p0"] = tuple(p0)
                panels[pid]["p1"] = tuple(p1)
                panels[pid]["p2"] = tuple(p2)
                panels[pid]["p3"] = tuple(p3)
                panels[pid]["xc"] = tuple(xc)
                panels[pid]["n"] = tuple(n_vec)
                panels[pid]["area"] = area
                panels[pid]["coreEps"] = core_eps
                panels[pid]["foilId"] = b
                panels[pid]["upIdx"] = up_idx
                panels[pid]["isTe"] = is_te
                panels[pid]["spanIdx"] = span_col
                visc_meta[pid] = (r_mid, c_mid, tc_mid, area)
                pid += 1

    geom_info = {"Z": Z, "D": D, "R": R, "nc": nc, "nr": nr, "nb": nb, "ns": ns}
    return panels, te_idx_map, visc_meta, geom_info


def run_open_water_point(
    vlm: VlmKernelLib,
    panels: np.ndarray,
    te_idx_map: np.ndarray,
    visc_meta: np.ndarray,
    geom: dict,
    J: float,
    n_rps: float = 15.0,
    rho: float = 998.99,
    nu: float = 1.124e-6,
    steps_per_rev: int = 36,
    n_revs: int = 2,
    wake_eps: float = 0.05,
    capture_last_state: bool = False,
) -> dict:
    """
    Solve open-water rotating VP1304 at advance ratio J using Laminate M7 VLM kernels
    (`hw_vlm_transform_f64`, `hw_vlm_solve_gamma_f64`, `hw_vlm_forces_f64`, `hw_vlm_wake_step_f64`).

    Zero-lag Kutta wake attachment:
      1. Marches the rotating propeller through `n_revs` revolutions using `hw_vlm_wake_step_f64`
         to grow the C0-connected 5-bladed helical vortex-ring wake.
      2. Converges the bound circulation `gamma` at the final blade pose with the shed helical
         wake's leading edge (`te.p3 -> te.p2`) attached directly to the current blade trailing edge
         (zero angular lag, exact Kutta-condition cancellation of the bound TE vortex segment).
    """
    D = geom["D"]
    nb = geom["nb"]
    ns = geom["ns"]
    V_A = J * n_rps * D
    omega_mag = 2.0 * math.pi * n_rps
    omega = (-omega_mag, 0.0, 0.0)  # Right-handed rotation (CW looking forward along -x)
    dt = 1.0 / (n_rps * steps_per_rev)
    dth = omega_mag * dt
    n_wake_rows = n_revs * steps_per_rev
    nw = n_wake_rows * ns

    u_ext = np.zeros(nb, dtype=NP_VEC3)
    u_ext["x"] = V_A
    u_body = (0.0, 0.0, 0.0)
    xG = (0.0, 0.0, 0.0)
    pivot = (0.0, 0.0, 0.0)

    t0 = time.perf_counter()

    # Phase 1: Unsteady time-marching startup through `n_revs` revolutions via `hw_vlm_wake_step_f64`
    # to build the live 5-bladed helical wake geometry and initial circulation.
    wake = np.zeros(nw, dtype=NP_RING)
    head_row = 0
    prev_row = 0
    has_prev = 0
    gamma = np.zeros(nb, dtype=np.float64)
    wpanels = None
    u_a_est = 0.0
    # Helical pitch speed: blend V_A with momentum slipstream induction (pure V_A at light loading,
    # mildly accelerated slipstream pitch at heavy loading J < 0.8 to prevent wake-blade self-collision).
    for step in range(n_wake_rows):
        theta = -omega_mag * (step * dt)
        quat = (math.cos(0.5 * theta), math.sin(0.5 * theta), 0.0, 0.0)
        wpanels = vlm.transform(panels, xG, pivot, quat)
        gamma = vlm.solve_gamma(wpanels, wake, u_ext, xG, u_body, omega, image_mode=0, z_img=0.0)
        u_conv = (max(V_A + 0.35 * u_a_est, 0.35 * n_rps * D), 0.0, 0.0)
        wake = vlm.wake_step(wake, wpanels, gamma, te_idx_map, head_row, prev_row, has_prev, u_conv, dt, wake_eps, ns)
        prev_row = head_row
        head_row = (head_row + 1) % n_wake_rows
        has_prev = 1
        if step == steps_per_rev // 2 or step == steps_per_rev:
            f_tmp = vlm.forces(wpanels, gamma, np.zeros(nb), wake, u_ext, xG, u_body, omega, rho, 0, 0.0)
            t_tmp = max(0.0, -float(f_tmp[2][0]))
            c_th = 8.0 * t_tmp / (rho * math.pi * D * D * max(V_A * V_A, 1e-4))
            u_a_est = 0.5 * V_A * (math.sqrt(1.0 + c_th) - 1.0) if V_A > 1e-3 else 0.0

    # Phase 2: Zero-lag steady-state Kutta polish at the final blade pose `wpanels`
    # Aligns all `n_wake_rows` helical rings to exact `gamma_TE` with zero phase gap at the trailing edge.
    v_conv_final = max(V_A + 0.35 * u_a_est, 0.35 * n_rps * D)
    te_p2 = np.column_stack([wpanels[te_idx_map]["p2"]["x"], wpanels[te_idx_map]["p2"]["y"], wpanels[te_idx_map]["p2"]["z"]])
    te_p3 = np.column_stack([wpanels[te_idx_map]["p3"]["x"], wpanels[te_idx_map]["p3"]["y"], wpanels[te_idx_map]["p3"]["z"]])
    k_idx = np.arange(n_wake_rows, dtype=np.float64)
    thA = k_idx * dth
    thB = (k_idx + 1.0) * dth
    dxA = k_idx * v_conv_final * dt
    dxB = (k_idx + 1.0) * v_conv_final * dt
    cA, sA = np.cos(thA)[:, None], np.sin(thA)[:, None]
    cB, sB = np.cos(thB)[:, None], np.sin(thB)[:, None]

    # Precompute rotated wake corner arrays (n_wake_rows, ns) -> flattened (nw,)
    wake_steady = np.zeros(nw, dtype=NP_RING)
    wake_steady["p0"]["x"] = (te_p3[None, :, 0] + dxA[:, None]).ravel()
    wake_steady["p0"]["y"] = (te_p3[None, :, 1] * cA - te_p3[None, :, 2] * sA).ravel()
    wake_steady["p0"]["z"] = (te_p3[None, :, 1] * sA + te_p3[None, :, 2] * cA).ravel()
    wake_steady["p1"]["x"] = (te_p2[None, :, 0] + dxA[:, None]).ravel()
    wake_steady["p1"]["y"] = (te_p2[None, :, 1] * cA - te_p2[None, :, 2] * sA).ravel()
    wake_steady["p1"]["z"] = (te_p2[None, :, 1] * sA + te_p2[None, :, 2] * cA).ravel()
    wake_steady["p2"]["x"] = (te_p2[None, :, 0] + dxB[:, None]).ravel()
    wake_steady["p2"]["y"] = (te_p2[None, :, 1] * cB - te_p2[None, :, 2] * sB).ravel()
    wake_steady["p2"]["z"] = (te_p2[None, :, 1] * sB + te_p2[None, :, 2] * cB).ravel()
    wake_steady["p3"]["x"] = (te_p3[None, :, 0] + dxB[:, None]).ravel()
    wake_steady["p3"]["y"] = (te_p3[None, :, 1] * cB - te_p3[None, :, 2] * sB).ravel()
    wake_steady["p3"]["z"] = (te_p3[None, :, 1] * sB + te_p3[None, :, 2] * cB).ravel()
    wake_steady["coreEps"] = wake_eps

    for _ in range(12):
        g_te = gamma[te_idx_map]
        wake_steady["gamma"] = np.broadcast_to(g_te[None, :], (n_wake_rows, ns)).ravel()
        g_new = vlm.solve_gamma(wpanels, wake_steady, u_ext, xG, u_body, omega, image_mode=0, z_img=0.0)
        if np.max(np.abs(g_new - gamma)) < 1e-6:
            gamma = g_new
            break
        gamma = 0.55 * g_new + 0.45 * gamma

    wake_steady["gamma"] = np.broadcast_to(gamma[te_idx_map][None, :], (n_wake_rows, ns)).ravel()
    f_tot, m_tot, f_circ, f_am = vlm.forces(
        wpanels, gamma, np.zeros(nb, dtype=np.float64), wake_steady, u_ext, xG, u_body, omega, rho, 0, 0.0
    )
    elapsed_s = time.perf_counter() - t0

    # Forward thrust = -Fx; opposing torque = +Mx
    T_inv = -float(f_circ[0])
    Q_inv = float(m_tot[0])
    KT_inv_mean = T_inv / (rho * (n_rps ** 2) * (D ** 4))
    KQ10_inv_mean = 10.0 * Q_inv / (rho * (n_rps ** 2) * (D ** 5))

    # Recompute final momentum axial induction for Hoerner viscous profile drag
    c_th_f = max(0.0, 8.0 * max(T_inv, 0.0) / (rho * math.pi * D * D * max(V_A * V_A, 1e-4)))
    u_a_final = 0.5 * V_A * (math.sqrt(1.0 + c_th_f) - 1.0) if V_A > 1e-3 else 0.0

    # Hoerner / ITTC-57 viscous sectional profile drag correction per blade panel
    # C_f = 0.075 / (log10(Re_r) - 2)^2, C_d0 = 2 * C_f * (1 + 2*(t/c) + 60*(t/c)^4)
    dT_visc = 0.0
    dQ_visc = 0.0
    for pid in range(nb):
        r_m, c_m, tc_m, dA = visc_meta[pid]
        vx_loc = V_A + 0.5 * u_a_final
        vt_loc = omega_mag * r_m
        v_rel = math.hypot(vx_loc, vt_loc)
        re_r = max(v_rel * c_m / nu, 5.0e4)
        cf = 0.075 / ((math.log10(re_r) - 2.0) ** 2)
        cd0 = 2.0 * cf * (1.0 + 2.0 * tc_m + 60.0 * (tc_m ** 4))
        df = 0.5 * rho * (v_rel ** 2) * dA * cd0
        # Drag opposes relative velocity -> reduces thrust (-vx/v_rel) and increases torque (+vt/v_rel * r)
        dT_visc -= df * (vx_loc / v_rel)
        dQ_visc += df * (vt_loc / v_rel) * r_m

    dKT_visc = dT_visc / (rho * (n_rps ** 2) * (D ** 4))
    dKQ10_visc = 10.0 * dQ_visc / (rho * (n_rps ** 2) * (D ** 5))
    KT_tot = KT_inv_mean + dKT_visc
    KQ10_tot = KQ10_inv_mean + dKQ10_visc
    eta_inv = (J / (2.0 * math.pi)) * (KT_inv_mean / (KQ10_inv_mean / 10.0)) if KQ10_inv_mean > 0 else 0.0
    eta_tot = (J / (2.0 * math.pi)) * (KT_tot / (KQ10_tot / 10.0)) if KQ10_tot > 0 else 0.0

    res = {
        "J": round(J, 4),
        "V_A_m_s": round(V_A, 4),
        "n_rps": n_rps,
        "KT_inviscid": round(KT_inv_mean, 5),
        "10KQ_inviscid": round(KQ10_inv_mean, 5),
        "etaO_inviscid": round(eta_inv, 4),
        "dKT_viscous": round(dKT_visc, 5),
        "d10KQ_viscous": round(dKQ10_visc, 5),
        "KT_total": round(KT_tot, 5),
        "10KQ_total": round(KQ10_tot, 5),
        "etaO_total": round(eta_tot, 4),
        "u_a_slip_m_s": round(u_a_final, 4),
        "elapsed_s": round(elapsed_s, 3),
    }
    if capture_last_state:
        res["_wpanels"] = wpanels
        res["_wake"] = wake_steady
        res["_gamma"] = gamma
    return res


# ============================================================================
# Pure-Python PNG Writer & Clean 2-Panel Visualization (No matplotlib needed)
# ============================================================================

def write_png_rgb(path: str, rgb: np.ndarray):
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(png)


def draw_line(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, col: tuple[int, int, int], thick: int = 1):
    h, w, _ = img.shape
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    n = max(dx, dy, 1)
    xs = np.linspace(x0, x1, n + 1).astype(np.int32)
    ys = np.linspace(y0, y1, n + 1).astype(np.int32)
    for ox in range(-thick + 1, thick):
        for oy in range(-thick + 1, thick):
            xx = xs + ox
            yy = ys + oy
            m = (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
            img[yy[m], xx[m]] = col


def draw_circle(img: np.ndarray, cx: int, cy: int, r: int, col: tuple[int, int, int]):
    h, w, _ = img.shape
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy <= r * r:
                x, y = cx + dx, cy + dy
                if 0 <= x < w and 0 <= y < h:
                    img[y, x] = col


def render_vlm_summary_png(
    out_png: str,
    wpanels: np.ndarray,
    wake: np.ndarray,
    results: list[dict],
    efd_poly: dict,
    of_runs: list[dict],
):
    """Render a crisp 1280x560 two-panel PNG: Left = 3D rotating VP1304 + helical wake; Right = KT, 10KQ, etaO."""
    W, H = 1280, 560
    img = np.full((H, W, 3), 248, dtype=np.uint8)
    # Left panel dark naval backdrop
    img[24:H - 24, 24:630] = (14, 24, 38)
    # Right panel crisp white chart area
    px0, px1, py0, py1 = 690, W - 40, 46, H - 56
    img[py0:py1, px0:px1] = 255

    # --- Left Panel: Isometric 3D projection of 5 blades + helical wake ---
    # Camera looking from oblique front-starboard-above
    az = math.radians(-38.0)
    el = math.radians(22.0)
    ca, sa = math.cos(az), math.sin(az)
    ce, se = math.cos(el), math.sin(el)

    def proj(pt):
        x, y, z = float(pt[0]) - 0.16, float(pt[1]), float(pt[2])
        xr = x * ca - y * sa
        yr = x * sa + y * ca
        zr = z * ce + yr * se
        u = int(315 + xr * 760)
        v = int(285 - zr * 760)
        return u, v

    # Draw helical wake vortex rings (colored by radial position: blue inner -> cyan/gold tip vortex)
    for wk in wake:
        if abs(float(wk["gamma"])) < 1e-9:
            continue
        p0 = (wk["p0"]["x"], wk["p0"]["y"], wk["p0"]["z"])
        p1 = (wk["p1"]["x"], wk["p1"]["y"], wk["p1"]["z"])
        p2 = (wk["p2"]["x"], wk["p2"]["y"], wk["p2"]["z"])
        p3 = (wk["p3"]["x"], wk["p3"]["y"], wk["p3"]["z"])
        r_tip = math.hypot(p0[1], p0[2]) / 0.125
        fade = max(0.20, 1.0 - max(0.0, p0[0]) / 0.72)
        if r_tip > 0.90:
            col = (int(56 * fade + 20), int(210 * fade + 25), int(255 * fade))
        else:
            col = (int(32 * fade + 16), int(115 * fade + 20), int(185 * fade + 25))
        u0, v0 = proj(p0); u1, v1 = proj(p1); u2, v2 = proj(p2); u3, v3 = proj(p3)
        draw_line(img, u0, v0, u3, v3, col, 1)
        draw_line(img, u1, v1, u2, v2, col, 1)
        draw_line(img, u0, v0, u1, v1, (int(col[0] * 0.7), int(col[1] * 0.7), int(col[2] * 0.7)), 1)

    # Draw 5 propeller blades in bright bronze/gold
    for wp in wpanels:
        pts = [
            proj((wp["p0"]["x"], wp["p0"]["y"], wp["p0"]["z"])),
            proj((wp["p1"]["x"], wp["p1"]["y"], wp["p1"]["z"])),
            proj((wp["p2"]["x"], wp["p2"]["y"], wp["p2"]["z"])),
            proj((wp["p3"]["x"], wp["p3"]["y"], wp["p3"]["z"])),
        ]
        for k in range(4):
            draw_line(img, pts[k][0], pts[k][1], pts[(k + 1) % 4][0], pts[(k + 1) % 4][1], (238, 192, 92), 2)

    # Draw shaft centerline
    s0, s1 = proj((-0.10, 0.0, 0.0)), proj((0.55, 0.0, 0.0))
    draw_line(img, s0[0], s0[1], s1[0], s1[1], (150, 165, 185), 1)

    # --- Right Panel: Open-Water Curves KT, 10KQ, etaO vs J ---
    j_min, j_max = 0.0, 1.7
    y_min, y_max = 0.0, 2.2

    def map_xy(j_val: float, y_val: float):
        x = int(px0 + (j_val - j_min) / (j_max - j_min) * (px1 - px0))
        y = int(py1 - (y_val - y_min) / (y_max - y_min) * (py1 - py0))
        return x, y

    # Light gridlines
    for jg in np.arange(0.2, 1.7, 0.2):
        xg, _ = map_xy(float(jg), 0.0)
        draw_line(img, xg, py0, xg, py1, (232, 236, 242), 1)
    for yg in np.arange(0.2, 2.2, 0.2):
        _, ygp = map_xy(0.0, float(yg))
        draw_line(img, px0, ygp, px1, ygp, (232, 236, 242), 1)
    draw_line(img, px0, py0, px0, py1, (60, 70, 85), 1)
    draw_line(img, px0, py1, px1, py1, (60, 70, 85), 1)

    def eval_p(coeffs, x):
        return sum(c * (x ** i) for i, c in enumerate(coeffs))

    # Plot SVA Report 3752 EFD curves (solid thin dark lines)
    js_dense = np.linspace(0.05, 1.65, 120)
    for key, col in [("KT", (30, 90, 190)), ("10KQ", (195, 55, 45))]:
        pts = [map_xy(float(j), eval_p(efd_poly[key], float(j))) for j in js_dense]
        for a, b in zip(pts[:-1], pts[1:]):
            draw_line(img, a[0], a[1], b[0], b[1], col, 2)
    eta_pts = []
    for j in js_dense:
        kt_e = eval_p(efd_poly["KT"], float(j))
        kq10_e = eval_p(efd_poly["10KQ"], float(j))
        if kt_e > 0 and kq10_e > 0:
            eta_pts.append(map_xy(float(j), (float(j) / (2 * math.pi)) * kt_e / (kq10_e / 10.0)))
    for a, b in zip(eta_pts[:-1], eta_pts[1:]):
        draw_line(img, a[0], a[1], b[0], b[1], (34, 148, 72), 2)

    # Plot OpenFOAM v2512 RANS reference squares (hollow gray)
    for r in of_runs:
        for val in (r["KT"], r["10KQ"], r["etaO"]):
            cx, cy = map_xy(r["J"], val)
            draw_circle(img, cx, cy, 4, (130, 140, 155))

    # Plot Laminate M7 VLM + viscous drag markers (bright filled circles)
    for r in results:
        for val, col in [
            (r["KT_total"], (18, 120, 245)),
            (r["10KQ_total"], (235, 72, 54)),
            (r["etaO_total"], (22, 185, 88)),
        ]:
            cx, cy = map_xy(r["J"], val)
            draw_circle(img, cx, cy, 6, col)
            draw_circle(img, cx, cy, 2, (255, 255, 255))

    write_png_rgb(out_png, img)
    print(f"Saved VLM summary figure: {out_png} ({W}x{H})")


def main():
    ap = argparse.ArgumentParser(description="Blade-resolved rotating VP1304 open-water VLM demo")
    ap.add_argument("--nc", type=int, default=5, help="Chordwise panels per blade (default: 5)")
    ap.add_argument("--nr", type=int, default=8, help="Spanwise panels per blade (default: 8)")
    ap.add_argument("--nrev", type=int, default=2, help="Revolutions of helical wake per J point (default: 2)")
    ap.add_argument("--steps-per-rev", type=int, default=36, help="Steps per revolution (default: 36)")
    ap.add_argument("--j-list", default="0.40,0.60,0.80,1.00,1.20,1.33,1.46,1.60", help="Comma-separated J values")
    ap.add_argument("--out-json", default=os.path.join(ROOT, "validation", "results", "demo_propeller_vlm_vp1304.json"))
    ap.add_argument("--out-png", default=os.path.join(ROOT, "docs", "propeller_vlm_vp1304.png"))
    args = ap.parse_args()

    ds = load_vp1304_dataset()
    efd_n15 = ds["open_water_efd_sva_report_3752"]["n15_rps_11F0395_hub_resistance_corrected_blades_only"]
    efd_poly = efd_n15["polynomials_a0_to_a4"]
    of_runs = ds["rans_cross_code_benchmark_zenodo_22702638"]["runs"]["openfoam_v2512"]

    def eval_efd(J: float):
        kt = sum(c * (J ** i) for i, c in enumerate(efd_poly["KT"]))
        kq10 = sum(c * (J ** i) for i, c in enumerate(efd_poly["10KQ"]))
        eta = (J / (2.0 * math.pi)) * (kt / (kq10 / 10.0)) if kq10 > 0 else 0.0
        return kt, kq10, eta

    panels, te_idx_map, visc_meta, geom = build_vp1304_blade_panels(ds, nc=args.nc, nr=args.nr)
    print(f"Built PPTC VP1304 5-blade VLM mesh: {geom['Z']} blades x ({geom['nc']}x{geom['nr']}) = {geom['nb']} panels, {geom['ns']} TE wake columns")

    lam_bin = find_lam_bin(ROOT)
    j_vals = [float(x) for x in args.j_list.split(",") if x.strip()]

    with tempfile.TemporaryDirectory(prefix="lam_vlm_vp1304_") as work_dir:
        vlm = VlmKernelLib(lam_bin, work_dir)
        results = []
        vis_state = None
        print(f"\n{'J':>6} | {'KT_VLM':>8} {'KT_EFD':>8} {'err%':>7} | {'10KQ_VLM':>8} {'10KQ_EFD':>8} {'err%':>7} | {'eta_VLM':>7} {'eta_EFD':>7} | {'time':>6}")
        print("-" * 96)
        for idx, J in enumerate(j_vals):
            capture = (idx == len(j_vals) // 2)  # Capture mid-range design point (J=1.0 or 1.2) for 3D wake figure
            r = run_open_water_point(
                vlm, panels, te_idx_map, visc_meta, geom, J=J,
                steps_per_rev=args.steps_per_rev, n_revs=args.nrev,
                capture_last_state=capture,
            )
            if capture:
                vis_state = (r.pop("_wpanels"), r.pop("_wake"), r.pop("_gamma"))
            kt_e, kq10_e, eta_e = eval_efd(J)
            kt_err = 100.0 * (r["KT_total"] - kt_e) / max(abs(kt_e), 1e-6)
            kq_err = 100.0 * (r["10KQ_total"] - kq10_e) / max(abs(kq10_e), 1e-6)
            r["KT_efd_blades_only"] = round(kt_e, 5)
            r["10KQ_efd_blades_only"] = round(kq10_e, 5)
            r["etaO_efd_blades_only"] = round(eta_e, 4)
            r["KT_err_pct"] = round(kt_err, 2)
            r["10KQ_err_pct"] = round(kq_err, 2)
            results.append(r)
            print(
                f"{J:6.3f} | {r['KT_total']:8.4f} {kt_e:8.4f} {kt_err:+6.1f}% | "
                f"{r['10KQ_total']:8.4f} {kq10_e:8.4f} {kq_err:+6.1f}% | "
                f"{r['etaO_total']:7.3f} {eta_e:7.3f} | {r['elapsed_s']:5.2f}s"
            )

        out = {
            "demo": "blade_resolved_rotating_vp1304_vlm",
            "solver": "lam_hullwave/hullwave_vlm.lay (M7 VLM, zero kernel edits)",
            "mesh": geom,
            "steps_per_rev": args.steps_per_rev,
            "n_revs": args.nrev,
            "reference": "SVA Report 3752 (Barkmann 2011) n=15 rps blades-only (hub-resistance-corrected)",
            "results": results,
        }
        os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"\nWrote {args.out_json}")

        if vis_state is not None and args.out_png:
            render_vlm_summary_png(args.out_png, vis_state[0], vis_state[1], results, efd_poly, of_runs)


if __name__ == "__main__":
    main()
