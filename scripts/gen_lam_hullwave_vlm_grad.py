#!/usr/bin/env python3
"""
Deterministic fixture generator for `lam_hullwave/problems_vlm_grad.json`
(Differentiable Steady 3D Single- & Multi-Surface VLM Hydrofoil `@grad`).

Generates 6 compact, physically rich F64 golden fixtures covering:
  - `hw_vlm_grad_steady_forces_f64` (3 cases): single-wing foil across all three image modes
    (`imageMode = 0` unbounded, `+1` linearized free surface, `-1` rigid lid / ground effect)
    with non-zero taper, twist, parabolic camber, sweep, and dihedral (37 active coords/case).
  - `hw_vlm_grad_multifoil_f64` (3 cases): coupled 3-surface T-foil + aft stabilizer + vertical
    strut and canted V-foil + stabilizer craft across all three image modes with non-zero pitch,
    leeway, viscous profile drag, static pitch stability `dMy/dAlpha`, and active cavitation
    (92 active coords/case) for exhaustive `lam check -grad` VJP vs central-FD verification.

Uses independent pure-NumPy F64 reference implementations of the smooth horseshoe VLM physics.
"""
from __future__ import annotations

import json
import math
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from gen_lam_hullwave import (
    encode_float_buf,
    encode_int_buf,
    jflt,
    jint,
    rtuple,
)

INV_8PI = 1.0 / (8.0 * math.pi)


# ============================================================================
# Independent Pure-NumPy F64 Smooth Horseshoe VLM Reference Oracle
# ============================================================================

def seg_vel_unit_smooth_np(x, a, b, core_eps: float):
    r1 = x - a
    r2 = x - b
    r0 = b - a
    s1 = float(np.dot(r1, r1))
    s2 = float(np.dot(r2, r2))
    r0_sq = float(np.dot(r0, r0))
    eps2 = (core_eps * core_eps) * r0_sq + 1e-24
    r_reg = 1e-18
    i1 = 1.0 / math.sqrt(s1 + r_reg)
    i2 = 1.0 / math.sqrt(s2 + r_reg)
    cr = np.cross(r1, r2)
    denom = float(np.dot(cr, cr)) + eps2
    dot_term2 = (s1 - s2) * (i1 - i2) + r0_sq * (i1 + i2)
    return cr * ((INV_8PI * dot_term2) / denom)


def panel_vel_raw_np(x, p, is_te: bool, wake_vec, core_eps: float):
    p0, p1, p2, p3 = p["p0"], p["p1"], p["p2"], p["p3"]
    if is_te:
        w2 = p2 + wake_vec
        w3 = p3 + wake_vec
        return (
            seg_vel_unit_smooth_np(x, p0, p1, core_eps)
            + seg_vel_unit_smooth_np(x, p1, p2, core_eps)
            + seg_vel_unit_smooth_np(x, p2, w2, core_eps)
            + seg_vel_unit_smooth_np(x, w2, w3, core_eps)
            + seg_vel_unit_smooth_np(x, w3, p3, core_eps)
            + seg_vel_unit_smooth_np(x, p3, p0, core_eps)
        )
    return (
        seg_vel_unit_smooth_np(x, p0, p1, core_eps)
        + seg_vel_unit_smooth_np(x, p1, p2, core_eps)
        + seg_vel_unit_smooth_np(x, p2, p3, core_eps)
        + seg_vel_unit_smooth_np(x, p3, p0, core_eps)
    )


def panel_vel_unit_np(x, p, is_te: bool, wake_vec, core_eps: float, image_mode: int, z_img: float):
    u_real = panel_vel_raw_np(x, p, is_te, wake_vec, core_eps)
    if image_mode == 0:
        return u_real
    xm = np.array([x[0], x[1], 2.0 * z_img - x[2]], dtype=np.float64)
    um = panel_vel_raw_np(xm, p, is_te, wake_vec, core_eps)
    u_img = np.array([um[0], um[1], -um[2]], dtype=np.float64)
    return (u_real - u_img) if image_mode > 0 else (u_real + u_img)


def surf_pt_np(s: float, y: float, c: float, alpha: float, cam: float, x_c4: float, z_c4: float):
    xi = (0.25 - s) * c
    zc = 4.0 * cam * c * s * (1.0 - s)
    ca, sa = math.cos(alpha), math.sin(alpha)
    return np.array([
        x_c4 + xi * ca - zc * sa,
        y,
        z_c4 + xi * sa + zc * ca,
    ], dtype=np.float64)


def solve_steady_vlm_grad_ref(
    y_stat, chord, twist, camber, sweep, dihedral,
    nc: int, ns: int, u_inf: float, rho: float,
    core_eps: float, wake_len: float, image_mode: int, z_img: float,
    x_ref: float, z_ref: float,
):
    nb = nc * ns
    inv_nc = 1.0 / nc
    panels = []
    for idx in range(nb):
        ic = idx // ns
        isp = idx - ic * ns
        s0, s1 = ic * inv_nc, (ic + 1) * inv_nc
        s_le, s_te, s_col = s0 + 0.25 * inv_nc, s1 + 0.25 * inv_nc, s0 + 0.75 * inv_nc
        p0 = surf_pt_np(s_le, y_stat[isp], chord[isp], twist[isp], camber[isp], sweep[isp], dihedral[isp])
        p1 = surf_pt_np(s_le, y_stat[isp + 1], chord[isp + 1], twist[isp + 1], camber[isp + 1], sweep[isp + 1], dihedral[isp + 1])
        p2 = surf_pt_np(s_te, y_stat[isp + 1], chord[isp + 1], twist[isp + 1], camber[isp + 1], sweep[isp + 1], dihedral[isp + 1])
        p3 = surf_pt_np(s_te, y_stat[isp], chord[isp], twist[isp], camber[isp], sweep[isp], dihedral[isp])
        q0 = surf_pt_np(s0, y_stat[isp], chord[isp], twist[isp], camber[isp], sweep[isp], dihedral[isp])
        q1 = surf_pt_np(s0, y_stat[isp + 1], chord[isp + 1], twist[isp + 1], camber[isp + 1], sweep[isp + 1], dihedral[isp + 1])
        q2 = surf_pt_np(s1, y_stat[isp + 1], chord[isp + 1], twist[isp + 1], camber[isp + 1], sweep[isp + 1], dihedral[isp + 1])
        q3 = surf_pt_np(s1, y_stat[isp], chord[isp], twist[isp], camber[isp], sweep[isp], dihedral[isp])
        n_raw = np.cross(q1 - q3, q2 - q0)
        n_len = math.sqrt(float(np.dot(n_raw, n_raw)) + 1e-24)
        xc0 = surf_pt_np(s_col, y_stat[isp], chord[isp], twist[isp], camber[isp], sweep[isp], dihedral[isp])
        xc1 = surf_pt_np(s_col, y_stat[isp + 1], chord[isp + 1], twist[isp + 1], camber[isp + 1], sweep[isp + 1], dihedral[isp + 1])
        panels.append({
            "p0": p0, "p1": p1, "p2": p2, "p3": p3,
            "xc": 0.5 * (xc0 + xc1),
            "n": n_raw / n_len,
            "area": 0.5 * n_len,
            "ic": ic, "isp": isp, "is_te": (ic + 1 == nc),
        })

    wake_vec = np.array([-wake_len, 0.0, 0.0], dtype=np.float64)
    u_inf_vec = np.array([u_inf, 0.0, 0.0], dtype=np.float64)
    x_ref_vec = np.array([x_ref, 0.0, z_ref], dtype=np.float64)

    A = np.zeros((nb, nb), dtype=np.float64)
    b = np.zeros(nb, dtype=np.float64)
    for i, pi in enumerate(panels):
        b[i] = float(np.dot(u_inf_vec, pi["n"]))
        for j, pj in enumerate(panels):
            u = panel_vel_unit_np(pi["xc"], pj, pj["is_te"], wake_vec, core_eps, image_mode, z_img)
            A[i, j] = float(np.dot(u, pi["n"]))
    gamma = np.linalg.solve(A, b)

    lift = 0.0
    drag_i = 0.0
    m_root = 0.0
    pitch_m = 0.0
    s_ref = 0.0
    for i, p in enumerate(panels):
        gi = float(gamma[i])
        g_up = float(gamma[i - ns]) if p["ic"] > 0 else 0.0
        dg_le = gi - g_up
        m0 = 0.5 * (p["p0"] + p["p1"])
        m1 = 0.5 * (p["p1"] + p["p2"])
        m3 = 0.5 * (p["p3"] + p["p0"])
        u0 = np.zeros(3, dtype=np.float64)
        u1 = np.zeros(3, dtype=np.float64)
        u3 = np.zeros(3, dtype=np.float64)
        for j, pj in enumerate(panels):
            gj = float(gamma[j])
            u0 += panel_vel_unit_np(m0, pj, pj["is_te"], wake_vec, core_eps, image_mode, z_img) * gj
            u1 += panel_vel_unit_np(m1, pj, pj["is_te"], wake_vec, core_eps, image_mode, z_img) * gj
            u3 += panel_vel_unit_smooth_wrap(m3, pj, wake_vec, core_eps, image_mode, z_img) * gj
        l0 = p["p1"] - p["p0"]
        l1 = p["p2"] - p["p1"]
        l3 = p["p0"] - p["p3"]
        f0 = np.cross(u0 - u_inf_vec, l0) * (rho * dg_le)
        f1 = np.cross(u1 - u_inf_vec, l1) * (rho * gi)
        f3 = np.cross(u3 - u_inf_vec, l3) * (rho * gi)
        f_tot = f0 + f1 + f3
        m_tot = np.cross(m0 - x_ref_vec, f0) + np.cross(m1 - x_ref_vec, f1) + np.cross(m3 - x_ref_vec, f3)
        y_c = float(p["xc"][1])
        root_arm = 0.5 * (y_c + math.sqrt(y_c * y_c + 1e-12))
        lift += float(f_tot[2])
        drag_i += float(-f_tot[0])
        m_root += root_arm * float(f_tot[2])
        pitch_m += float(m_tot[1])
        s_ref += float(p["area"])
    return (lift, drag_i, m_root, pitch_m, s_ref)


def panel_vel_unit_smooth_wrap(x, pj, wake_vec, core_eps, image_mode, z_img):
    return panel_vel_unit_np(x, pj, pj["is_te"], wake_vec, core_eps, image_mode, z_img)


# ============================================================================
# Multi-Surface Lifting Topology Builder & Independent Pure-NumPy Oracle
# ============================================================================

def surf_pt_3d_np(
    s: float, x_c4: float, y_c4: float, z_c4: float,
    c: float, alpha: float, cam: float, roll: float,
):
    xi = (0.25 - s) * c
    zc = 4.0 * cam * c * s * (1.0 - s)
    ca, sa = math.cos(alpha), math.sin(alpha)
    cp, sp = math.cos(roll), math.sin(roll)
    x_off = xi * ca - zc * sa
    n_off = xi * sa + zc * ca
    return np.array([
        x_c4 + x_off,
        y_c4 - n_off * sp,
        z_c4 + n_off * cp,
    ], dtype=np.float64)


def pack_multifoil_surfaces(surfaces: list[dict]) -> dict:
    """
    Pack a list of lifting-surface dicts into flat `[NST]`, `[NB]`, `[NSTR]` arrays
    for `hw_vlm_grad_multifoil_f64`.

    Each surface dict must specify:
      - `nc`: int chordwise panels
      - `x_c4`, `y_c4`, `z_c4`, `chord`, `twist`, `camber`, `roll`, `thick`: arrays of len `ns + 1`
      - optional `surf_id`: int (defaults to list index; `0` = main foil for `mRoot`)
    """
    assert len(surfaces) >= 1, "pack_multifoil_surfaces requires at least one lifting surface"
    x_c4_all, y_c4_all, z_c4_all = [], [], []
    chord_all, twist_all, camber_all, roll_all, thick_all = [], [], [], [], []
    panel_st0, panel_strip, panel_surf = [], [], []
    panel_up, panel_is_te = [], []
    panel_e0, panel_e1, panel_e3 = [], [], []
    panel_s0, panel_s1 = [], []
    edge_panel, edge_kind = [], []
    te_panel_idx, strip_st0 = [], []
    surf_slices = []

    st_off = 0
    strip_off = 0
    panel_off = 0
    for s_idx, surf in enumerate(surfaces):
        nc = int(surf["nc"])
        ns1 = len(surf["chord"])
        ns = ns1 - 1
        assert ns >= 1 and nc >= 1
        for key in ("x_c4", "y_c4", "z_c4", "chord", "twist", "camber", "roll", "thick"):
            assert len(surf[key]) == ns1, f"Surface {s_idx} array '{key}' len {len(surf[key])} != {ns1}"
        sid = int(surf.get("surf_id", s_idx))
        x_c4_all.extend(np.asarray(surf["x_c4"], dtype=np.float64).tolist())
        y_c4_all.extend(np.asarray(surf["y_c4"], dtype=np.float64).tolist())
        z_c4_all.extend(np.asarray(surf["z_c4"], dtype=np.float64).tolist())
        chord_all.extend(np.asarray(surf["chord"], dtype=np.float64).tolist())
        twist_all.extend(np.asarray(surf["twist"], dtype=np.float64).tolist())
        camber_all.extend(np.asarray(surf["camber"], dtype=np.float64).tolist())
        roll_all.extend(np.asarray(surf["roll"], dtype=np.float64).tolist())
        thick_all.extend(np.asarray(surf["thick"], dtype=np.float64).tolist())

        inv_nc = 1.0 / nc
        for ic in range(nc):
            s0 = ic * inv_nc
            s1 = (ic + 1) * inv_nc
            is_te = 1 if (ic + 1 == nc) else 0
            for isp in range(ns):
                p_idx = panel_off + ic * ns + isp
                panel_st0.append(st_off + isp)
                panel_strip.append(strip_off + isp)
                panel_surf.append(sid)
                panel_up.append((p_idx - ns) if ic > 0 else -1)
                panel_is_te.append(is_te)
                panel_s0.append(s0)
                panel_s1.append(s1)

                # Unique bound edge indices (m0 = kind 0, m1 = kind 1, m3 = kind 2 only at isp == 0)
                e0_id = len(edge_panel)
                edge_panel.append(p_idx); edge_kind.append(0)
                e1_id = len(edge_panel)
                edge_panel.append(p_idx); edge_kind.append(1)
                if isp == 0:
                    e3_id = len(edge_panel)
                    edge_panel.append(p_idx); edge_kind.append(2)
                else:
                    e3_id = panel_e1[p_idx - 1]
                panel_e0.append(e0_id)
                panel_e1.append(e1_id)
                panel_e3.append(e3_id)
        for isp in range(ns):
            strip_st0.append(st_off + isp)
            te_panel_idx.append(panel_off + (nc - 1) * ns + isp)

        surf_slices.append({
            "surf_id": sid,
            "st_slice": slice(st_off, st_off + ns1),
            "strip_slice": slice(strip_off, strip_off + ns),
            "panel_slice": slice(panel_off, panel_off + nc * ns),
            "nc": nc,
            "ns": ns,
        })
        st_off += ns1
        strip_off += ns
        panel_off += nc * ns

    return {
        "x_c4": np.asarray(x_c4_all, dtype=np.float64),
        "y_c4": np.asarray(y_c4_all, dtype=np.float64),
        "z_c4": np.asarray(z_c4_all, dtype=np.float64),
        "chord": np.asarray(chord_all, dtype=np.float64),
        "twist": np.asarray(twist_all, dtype=np.float64),
        "camber": np.asarray(camber_all, dtype=np.float64),
        "roll": np.asarray(roll_all, dtype=np.float64),
        "thick": np.asarray(thick_all, dtype=np.float64),
        "panel_st0": np.asarray(panel_st0, dtype=np.int32),
        "panel_strip": np.asarray(panel_strip, dtype=np.int32),
        "panel_surf": np.asarray(panel_surf, dtype=np.int32),
        "panel_up": np.asarray(panel_up, dtype=np.int32),
        "panel_is_te": np.asarray(panel_is_te, dtype=np.int32),
        "panel_e0": np.asarray(panel_e0, dtype=np.int32),
        "panel_e1": np.asarray(panel_e1, dtype=np.int32),
        "panel_e3": np.asarray(panel_e3, dtype=np.int32),
        "panel_s0": np.asarray(panel_s0, dtype=np.float64),
        "panel_s1": np.asarray(panel_s1, dtype=np.float64),
        "edge_panel": np.asarray(edge_panel, dtype=np.int32),
        "edge_kind": np.asarray(edge_kind, dtype=np.int32),
        "te_panel_idx": np.asarray(te_panel_idx, dtype=np.int32),
        "strip_st0": np.asarray(strip_st0, dtype=np.int32),
        "NST": st_off,
        "NB": panel_off,
        "NE": len(edge_panel),
        "NSTR": strip_off,
        "surf_slices": surf_slices,
    }


def solve_multifoil_vlm_grad_ref(
    packed: dict,
    u_inf: float, alpha_inf: float, beta_inf: float,
    rho: float, nu_cst: float, g_acc: float, sigma_surf: float,
    core_eps: float, wake_len: float, image_mode: int, z_img: float,
    x_ref: float, z_ref: float,
):
    x_c4 = packed["x_c4"]
    y_c4 = packed["y_c4"]
    z_c4 = packed["z_c4"]
    chord = packed["chord"]
    twist = packed["twist"]
    camber = packed["camber"]
    roll = packed["roll"]
    thick = packed["thick"]
    nb = int(packed["NB"])
    nstr = int(packed["NSTR"])

    panels = []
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
        panels.append({
            "p0": p0, "p1": p1, "p2": p2, "p3": p3,
            "xc": 0.5 * (xc0 + xc1),
            "n": n_raw / n_len,
            "area": 0.5 * n_len,
            "is_te": bool(packed["panel_is_te"][idx] != 0),
        })

    ca, sa = math.cos(alpha_inf), math.sin(alpha_inf)
    cb, sb = math.cos(beta_inf), math.sin(beta_inf)
    u_hat = np.array([ca * cb, sb, -sa * cb], dtype=np.float64)
    du_hat = np.array([-sa * cb, 0.0, -ca * cb], dtype=np.float64)
    l_hat = np.array([sa, 0.0, ca], dtype=np.float64)
    s_hat = np.array([-ca * sb, cb, sa * sb], dtype=np.float64)
    u_foil = u_hat * u_inf
    du_foil = du_hat * u_inf
    wake_vec = np.array([-wake_len, 0.0, 0.0], dtype=np.float64)
    x_ref_vec = np.array([x_ref, 0.0, z_ref], dtype=np.float64)

    A = np.zeros((nb, nb), dtype=np.float64)
    rhs = np.zeros(nb, dtype=np.float64)
    drhs = np.zeros(nb, dtype=np.float64)
    for i, pi in enumerate(panels):
        rhs[i] = float(np.dot(u_foil, pi["n"]))
        drhs[i] = float(np.dot(du_foil, pi["n"]))
        for j, pj in enumerate(panels):
            u = panel_vel_unit_np(pi["xc"], pj, pj["is_te"], wake_vec, core_eps, image_mode, z_img)
            A[i, j] = float(np.dot(u, pi["n"]))
    gamma = np.linalg.solve(A, rhs)
    dgamma = np.linalg.solve(A, drhs)

    u_safe = max(u_inf, 1e-3)
    q_dyn = 0.5 * rho * u_inf * u_inf
    inv_nu = 1e6 / max(nu_cst, 1e-3)

    lift = drag_i = drag_v = side_f = pitch_m = dmy_da = m_root = s_ref = 0.0
    for i, p in enumerate(panels):
        gi = float(gamma[i])
        dgi = float(dgamma[i])
        up_i = int(packed["panel_up"][i])
        g_up = float(gamma[up_i]) if up_i >= 0 else 0.0
        dg_up = float(dgamma[up_i]) if up_i >= 0 else 0.0
        dg_le = gi - g_up
        ddg_le = dgi - dg_up

        m0 = 0.5 * (p["p0"] + p["p1"])
        m1 = 0.5 * (p["p1"] + p["p2"])
        m3 = 0.5 * (p["p3"] + p["p0"])
        u0 = np.zeros(3); du0 = np.zeros(3)
        u1 = np.zeros(3); du1 = np.zeros(3)
        u3 = np.zeros(3); du3 = np.zeros(3)
        for j, pj in enumerate(panels):
            gj = float(gamma[j]); dgj = float(dgamma[j])
            uv0 = panel_vel_unit_np(m0, pj, pj["is_te"], wake_vec, core_eps, image_mode, z_img)
            uv1 = panel_vel_unit_np(m1, pj, pj["is_te"], wake_vec, core_eps, image_mode, z_img)
            uv3 = panel_vel_unit_np(m3, pj, pj["is_te"], wake_vec, core_eps, image_mode, z_img)
            u0 += uv0 * gj; du0 += uv0 * dgj
            u1 += uv1 * gj; du1 += uv1 * dgj
            u3 += uv3 * gj; du3 += uv3 * dgj

        l0 = p["p1"] - p["p0"]
        l1 = p["p2"] - p["p1"]
        l3 = p["p0"] - p["p3"]
        v0 = u0 - u_foil
        v1 = u1 - u_foil
        v3 = u3 - u_foil
        f0 = np.cross(v0, l0) * (rho * dg_le)
        df0 = (np.cross(v0, l0) * ddg_le + np.cross(du0 - du_foil, l0) * dg_le) * rho
        f1 = np.cross(v1, l1) * (rho * gi)
        df1 = (np.cross(v1, l1) * dgi + np.cross(du1 - du_foil, l1) * gi) * rho
        f3 = np.cross(v3, l3) * (rho * gi)
        df3 = (np.cross(v3, l3) * dgi + np.cross(du3 - du_foil, l3) * gi) * rho
        f_circ = f0 + f1 + f3
        m_circ = np.cross(m0 - x_ref_vec, f0) + np.cross(m1 - x_ref_vec, f1) + np.cross(m3 - x_ref_vec, f3)
        dm_circ = np.cross(m0 - x_ref_vec, df0) + np.cross(m1 - x_ref_vec, df1) + np.cross(m3 - x_ref_vec, df3)

        k0 = int(packed["panel_st0"][i])
        k1 = k0 + 1
        c_mid = max(0.5 * (chord[k0] + chord[k1]), 1e-4)
        t_mid = max(0.5 * (thick[k0] + thick[k1]), 0.0)
        cam_mid = 0.5 * (camber[k0] + camber[k1])
        tc = t_mid / c_mid
        re_loc = max(u_safe * c_mid * inv_nu, 5e4)
        denom_cf = math.log10(re_loc) - 2.0
        cf = 0.075 / (denom_cf * denom_cf)
        cd0 = 2.0 * cf * (1.0 + 2.0 * tc + 60.0 * (tc ** 4))

        te_i = int(packed["te_panel_idx"][int(packed["panel_strip"][i])])
        g_te = float(gamma[te_i])
        dg_te = float(dgamma[te_i])
        cl_signed = (-2.0 * g_te) / (u_safe * c_mid)
        dcl_da = (-2.0 * dg_te) / (u_safe * c_mid)
        cl_ideal = 4.0 * math.pi * cam_mid
        dcl = cl_signed - cl_ideal
        cd_tot = cd0 + 0.025 * dcl * dcl
        dcd_da = 0.05 * dcl * dcl_da

        d_dv = q_dyn * p["area"] * cd_tot
        d_dv_da = q_dyn * p["area"] * dcd_da
        f_visc = -d_dv * u_hat
        df_visc = -(d_dv_da * u_hat + d_dv * du_hat)
        r_col = p["xc"] - x_ref_vec
        m_visc = np.cross(r_col, f_visc)
        dm_visc = np.cross(r_col, df_visc)

        d_lift = float(np.dot(f_circ, l_hat))
        lift += d_lift
        drag_i += float(-np.dot(f_circ, u_hat))
        drag_v += d_dv
        side_f += float(np.dot(f_circ, s_hat))
        pitch_m += float(m_circ[1] + m_visc[1])
        dmy_da += float(dm_circ[1] + dm_visc[1])
        y_c = float(p["xc"][1])
        root_arm = 0.5 * (y_c + math.sqrt(y_c * y_c + 1e-12))
        if int(packed["panel_surf"][i]) == 0:
            m_root += root_arm * d_lift
        s_ref += float(p["area"])

    cav_pen = 0.0
    for ir in range(nstr):
        k0 = int(packed["strip_st0"][ir])
        k1 = k0 + 1
        te_i = int(packed["te_panel_idx"][ir])
        g_te = float(gamma[te_i])
        c_mid = max(0.5 * (chord[k0] + chord[k1]), 1e-4)
        t_mid = max(0.5 * (thick[k0] + thick[k1]), 0.0)
        cam_mid = 0.5 * (camber[k0] + camber[k1])
        dy = float(y_c4[k1] - y_c4[k0])
        dz = float(z_c4[k1] - z_c4[k0])
        s_strip = c_mid * math.sqrt(dy * dy + dz * dz + 1e-18)
        z_mid = 0.5 * float(z_c4[k0] + z_c4[k1])
        tc = t_mid / c_mid
        cl_signed = (-2.0 * g_te) / (u_safe * c_mid)
        cl_ideal = 4.0 * math.pi * cam_mid
        dcl = cl_signed - cl_ideal
        v_peak = (
            1.0
            + 1.35 * tc
            + 0.28 * math.sqrt(cl_ideal * cl_ideal + 1e-8)
            + 0.22 * math.sqrt(dcl * dcl + 1e-8) / math.sqrt(tc + 0.04)
        )
        neg_cp_min = v_peak * v_peak - 1.0
        sigma_loc = sigma_surf + (2.0 * g_acc * (-z_mid)) / (u_safe * u_safe)
        exc = max(neg_cp_min - sigma_loc, 0.0)
        cav_pen += exc * exc * s_strip

    return (lift, drag_i, drag_v, side_f, pitch_m, dmy_da, m_root, cav_pen, s_ref)


def make_multifoil_test_case(
    name: str,
    packed: dict,
    u_inf: float, alpha_inf: float, beta_inf: float,
    rho: float, nu_cst: float, g_acc: float, sigma_surf: float,
    core_eps: float, wake_len: float, image_mode: int, z_img: float,
    x_ref: float, z_ref: float,
):
    metrics = solve_multifoil_vlm_grad_ref(
        packed, u_inf, alpha_inf, beta_inf, rho, nu_cst, g_acc, sigma_surf,
        core_eps, wake_len, image_mode, z_img, x_ref, z_ref,
    )
    lift, di, dv, sf, my, dmy, mr, cav, sref = metrics
    print(
        f"  {name:26s} (NST={packed['NST']}, NB={packed['NB']}, NSTR={packed['NSTR']}, img={image_mode:+d}): "
        f"L={lift:+.2f}N, Di={di:+.3f}N, Dv={dv:+.3f}N, Fy={sf:+.2f}N, My={my:+.2f}, dMy/da={dmy:+.1f}, "
        f"Mroot={mr:+.2f}, cav={cav:.4e}, S={sref:.4f}"
    )
    return {
        "in": [
            encode_float_buf(packed["x_c4"].tolist(), False),
            encode_float_buf(packed["y_c4"].tolist(), False),
            encode_float_buf(packed["z_c4"].tolist(), False),
            encode_float_buf(packed["chord"].tolist(), False),
            encode_float_buf(packed["twist"].tolist(), False),
            encode_float_buf(packed["camber"].tolist(), False),
            encode_float_buf(packed["roll"].tolist(), False),
            encode_float_buf(packed["thick"].tolist(), False),
            encode_int_buf(packed["panel_st0"].tolist()),
            encode_int_buf(packed["panel_strip"].tolist()),
            encode_int_buf(packed["panel_surf"].tolist()),
            encode_int_buf(packed["panel_up"].tolist()),
            encode_int_buf(packed["panel_is_te"].tolist()),
            encode_int_buf(packed["panel_e0"].tolist()),
            encode_int_buf(packed["panel_e1"].tolist()),
            encode_int_buf(packed["panel_e3"].tolist()),
            encode_float_buf(packed["panel_s0"].tolist(), False),
            encode_float_buf(packed["panel_s1"].tolist(), False),
            encode_int_buf(packed["edge_panel"].tolist()),
            encode_int_buf(packed["edge_kind"].tolist()),
            encode_int_buf(packed["te_panel_idx"].tolist()),
            encode_int_buf(packed["strip_st0"].tolist()),
            jflt(u_inf, False),
            jflt(alpha_inf, False),
            jflt(beta_inf, False),
            jflt(rho, False),
            jflt(nu_cst, False),
            jflt(g_acc, False),
            jflt(sigma_surf, False),
            jflt(core_eps, False),
            jflt(wake_len, False),
            jint(image_mode),
            jflt(z_img, False),
            jflt(x_ref, False),
            jflt(z_ref, False),
        ],
        "out": rtuple(*[jflt(v, False) for v in metrics]),
    }


def make_test_case(
    name: str,
    y_stat, chord, twist, camber, sweep, dihedral,
    nc: int, ns: int, u_inf: float, rho: float,
    core_eps: float, wake_len: float, image_mode: int, z_img: float,
    x_ref: float, z_ref: float,
):
    nb = nc * ns
    metrics = solve_steady_vlm_grad_ref(
        y_stat, chord, twist, camber, sweep, dihedral,
        nc, ns, u_inf, rho, core_eps, wake_len, image_mode, z_img, x_ref, z_ref,
    )
    lift, drag_i, m_root, pitch_m, s_ref = metrics
    print(
        f"  {name:24s} (NC={nc}, NS={ns}, img={image_mode:+d}): "
        f"L={lift:+.4f} N, Di={drag_i:+.5f} N, Mroot={m_root:+.4f} N*m, My={pitch_m:+.4f} N*m, S={s_ref:.4f} m^2"
    )
    return {
        "in": [
            encode_float_buf(y_stat, False),
            encode_float_buf(chord, False),
            encode_float_buf(twist, False),
            encode_float_buf(camber, False),
            encode_float_buf(sweep, False),
            encode_float_buf(dihedral, False),
            encode_int_buf(list(range(nb))),
            jint(nc),
            jint(ns),
            jflt(u_inf, False),
            jflt(rho, False),
            jflt(core_eps, False),
            jflt(wake_len, False),
            jint(image_mode),
            jflt(z_img, False),
            jflt(x_ref, False),
            jflt(z_ref, False),
        ],
        "out": rtuple(
            jflt(lift, False),
            jflt(drag_i, False),
            jflt(m_root, False),
            jflt(pitch_m, False),
            jflt(s_ref, False),
        ),
    }


def main():
    nc, ns = 2, 4
    y_stat = [-0.60, -0.32, 0.00, 0.32, 0.60]
    chord = [0.16, 0.21, 0.24, 0.21, 0.16]
    twist = [math.radians(3.0), math.radians(4.5), math.radians(5.5), math.radians(4.5), math.radians(3.0)]
    camber = [0.015, 0.025, 0.030, 0.025, 0.015]
    sweep = [-0.08, -0.03, 0.00, -0.03, -0.08]
    dihedral_deep = [-0.30, -0.33, -0.35, -0.33, -0.30]
    dihedral_asym = [-0.32, -0.34, -0.35, -0.31, -0.27]

    print("Generating lam_hullwave/problems_vlm_grad.json ...")
    tests = [
        make_test_case(
            "vlm_grad_unbounded",
            y_stat, chord, twist, camber, sweep, dihedral_deep,
            nc, ns, u_inf=2.5, rho=1000.0, core_eps=1e-3, wake_len=40.0,
            image_mode=0, z_img=0.0, x_ref=0.0, z_ref=-0.35,
        ),
        make_test_case(
            "vlm_grad_free_surface",
            y_stat, chord, twist, camber, sweep, dihedral_deep,
            nc, ns, u_inf=2.5, rho=1000.0, core_eps=1e-3, wake_len=40.0,
            image_mode=1, z_img=0.0, x_ref=0.0, z_ref=-0.35,
        ),
        make_test_case(
            "vlm_grad_rigid_lid_asym",
            y_stat, chord, twist, camber, sweep, dihedral_asym,
            nc, ns, u_inf=2.5, rho=1000.0, core_eps=1e-3, wake_len=40.0,
            image_mode=-1, z_img=0.0, x_ref=0.02, z_ref=-0.34,
        ),
    ]
    # Differentiate every float input: yStat, chord, twist, camber, sweep, dihedral,
    # uInf, rho, coreEps, wakeLen, zImg, xRef, zRef (all 13 float params / 37 coords per case).
    grad_active = [
        True, True, True, True, True, True,
        False, False, False,
        True, True, True, True,
        False,
        True, True, True,
    ]
    # Multi-surface golden fixtures for `hw_vlm_grad_multifoil_f64`
    # Compact 3-surface T-foil + aft stabilizer + vertical strut (NST=10, NB=12, NSTR=7)
    surf_main = {
        "surf_id": 0, "nc": 2,
        "x_c4": [-0.04, 0.00, 0.00, -0.04],
        "y_c4": [-0.65, -0.22, 0.22, 0.65],
        "z_c4": [-0.42, -0.45, -0.45, -0.42],
        "chord": [0.16, 0.22, 0.22, 0.16],
        "twist": [math.radians(3.5), math.radians(5.0), math.radians(5.0), math.radians(3.5)],
        "camber": [0.015, 0.025, 0.025, 0.015],
        "roll": [-0.05, 0.0, 0.0, 0.05],
        "thick": [0.016, 0.024, 0.024, 0.016],
    }
    surf_aft = {
        "surf_id": 1, "nc": 2,
        "x_c4": [-1.82, -1.80, -1.82],
        "y_c4": [-0.30, 0.00, 0.30],
        "z_c4": [-0.38, -0.40, -0.38],
        "chord": [0.10, 0.12, 0.10],
        "twist": [math.radians(1.0), math.radians(1.5), math.radians(1.0)],
        "camber": [0.008, 0.010, 0.008],
        "roll": [0.0, 0.0, 0.0],
        "thick": [0.010, 0.012, 0.010],
    }
    surf_strut = {
        "surf_id": 2, "nc": 1,
        "x_c4": [0.00, 0.02, 0.04],
        "y_c4": [0.00, 0.00, 0.00],
        "z_c4": [-0.45, -0.24, -0.04],
        "chord": [0.18, 0.17, 0.16],
        "twist": [0.0, 0.0, 0.0],
        "camber": [0.0, 0.0, 0.0],
        "roll": [0.5 * math.pi, 0.5 * math.pi, 0.5 * math.pi],
        "thick": [0.020, 0.019, 0.018],
    }
    packed_tfoil = pack_multifoil_surfaces([surf_main, surf_aft, surf_strut])

    # Canted V-foil + aft stabilizer (NST=7, NB=10, NSTR=5) for unbounded & rigid-lid tests
    surf_vmain = {
        "surf_id": 0, "nc": 2,
        "x_c4": [-0.05, 0.00, 0.00, -0.05],
        "y_c4": [-0.60, -0.18, 0.18, 0.60],
        "z_c4": [-0.28, -0.44, -0.44, -0.28],
        "chord": [0.15, 0.21, 0.21, 0.15],
        "twist": [math.radians(4.0), math.radians(5.2), math.radians(5.2), math.radians(4.0)],
        "camber": [0.012, 0.020, 0.020, 0.012],
        "roll": [-0.35, -0.10, 0.10, 0.35],
        "thick": [0.015, 0.022, 0.022, 0.015],
    }
    packed_vfoil = pack_multifoil_surfaces([surf_vmain, surf_aft])

    multi_tests = [
        make_multifoil_test_case(
            "multifoil_tfoil_fs",
            packed_tfoil,
            u_inf=11.0, alpha_inf=math.radians(1.5), beta_inf=math.radians(1.0),
            rho=1025.0, nu_cst=1.19, g_acc=9.80665, sigma_surf=0.85,
            core_eps=1e-3, wake_len=40.0, image_mode=1, z_img=0.0,
            x_ref=-0.25, z_ref=-0.10,
        ),
        make_multifoil_test_case(
            "multifoil_vfoil_unbounded",
            packed_vfoil,
            u_inf=10.0, alpha_inf=math.radians(1.2), beta_inf=math.radians(-0.8),
            rho=1000.0, nu_cst=1.004, g_acc=9.80665, sigma_surf=0.90,
            core_eps=1e-3, wake_len=40.0, image_mode=0, z_img=0.0,
            x_ref=-0.20, z_ref=-0.15,
        ),
        make_multifoil_test_case(
            "multifoil_vfoil_rigid_lid",
            packed_vfoil,
            u_inf=10.5, alpha_inf=math.radians(0.8), beta_inf=math.radians(0.5),
            rho=1025.0, nu_cst=1.19, g_acc=9.80665, sigma_surf=0.80,
            core_eps=1e-3, wake_len=40.0, image_mode=-1, z_img=0.0,
            x_ref=-0.22, z_ref=-0.12,
        ),
    ]
    # Differentiate all 8 station geometry arrays + all 12 scalar float inputs
    # (keep panel/edge topology and panelS0/panelS1 non-diff constants).
    multi_grad_active = [
        True, True, True, True, True, True, True, True,
        False, False, False, False, False, False, False, False, False, False,
        False, False,
        False, False,
        True, True, True, True, True, True, True, True, True,
        False,
        True, True, True,
    ]
    problems = [
        {
            "id": "hw_vlm_grad_steady_forces_f64",
            "tol": 1e-10,
            "max_dispatches": 9,
            "max_w_dyn": 86400.0,
            "grad_active": grad_active,
            "tests": tests,
        },
        {
            "id": "hw_vlm_grad_multifoil_f64",
            "tol": 1e-10,
            "max_dispatches": 15,
            "max_w_dyn": 58100.0,
            "grad_active": multi_grad_active,
            "tests": multi_tests,
        },
    ]

    out_path = os.path.join(ROOT, "lam_hullwave", "problems_vlm_grad.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(problems, f, separators=(",", ":"))
    print(f"Wrote {len(tests)} + {len(multi_tests)} test cases -> {out_path}")


if __name__ == "__main__":
    main()
