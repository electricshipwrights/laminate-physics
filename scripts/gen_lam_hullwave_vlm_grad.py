#!/usr/bin/env python3
"""
Deterministic fixture generator for `lam_hullwave/problems_vlm_grad.json`
(Differentiable Steady 3D VLM Hydrofoil Shape/Twist/Camber/Sweep/Dihedral `@grad`).

Generates 3 compact, physically rich F64 golden fixtures for `hw_vlm_grad_steady_forces_f64`
covering all three image modes (`imageMode = 0` unbounded, `+1` linearized free surface,
`-1` rigid lid / ground effect) with non-zero taper, twist, parabolic camber, sweep, and
dihedral so every single geometry input coordinate has a non-trivial derivative for
exhaustive `lam check -grad` reverse-mode VJP vs central-FD verification.

Uses an independent pure-NumPy F64 reference implementation of the exact smooth horseshoe
VLM physics (`hwvgSegVelUnit`, `hwvgBuildPanels`, `np.linalg.solve`, Kutta-Joukowski).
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
    problems = [{
        "id": "hw_vlm_grad_steady_forces_f64",
        "tol": 1e-10,
        "max_dispatches": 9,
        "max_w_dyn": 86400.0,
        "grad_active": grad_active,
        "tests": tests,
    }]

    out_path = os.path.join(ROOT, "lam_hullwave", "problems_vlm_grad.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(problems, f, separators=(",", ":"))
    print(f"Wrote {len(tests)} test cases -> {out_path}")


if __name__ == "__main__":
    main()
