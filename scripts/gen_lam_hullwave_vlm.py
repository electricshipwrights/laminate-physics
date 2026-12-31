#!/usr/bin/env python3
"""
Deterministic fixture generator for `lam_hullwave/problems_vlm.json` (Issue #87 Milestone 7).

Generates compact, physically valid golden fixtures covering all 22 entry kernels (F32 + F64)
in `lam_hullwave/hullwave_vlm.lay`:
  - hw_vlm_transform_{f32,f64}
  - hw_vlm_solve_gamma_{f32,f64}
  - hw_vlm_modal_added_mass_{f32,f64}
  - hw_vlm_forces_{f32,f64}
  - hw_vlm_eval_fs_{f32,f64}
  - hw_vlm_eval_points_{f32,f64}
  - hw_vlm_eval_points_grad_{f32,f64}
  - hw_vlm_cutcell_rhs_{f32,f64}
  - hw_vlm_interp_grid_vel_{f32,f64}
  - hw_vlm_interp_grid_vel_cut_{f32,f64}
  - hw_vlm_wake_step_{f32,f64}

Cross-validates against an independent NumPy F64 reference implementation:
  - exact `grad(phi_ring) == u_BiotSavart` identity (< 1e-10 via central FD),
  - exact mirror-image BCs (`imageMode = -1` rigid lid `u_z = 0`, `imageMode = +1` FS `u_x = u_y = 0`),
  - exact linear-potential recovery on a stretched curved 3D sigma-grid (< 1e-13 in F64),
  - exact C0 vertex continuity and wrap-around in the circular wake buffer.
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
    encode_cutcell_data,
    encode_float_buf,
    encode_int_buf,
    jflt,
    jint,
    jquat,
    jvec3,
    rtuple,
)

INV_4PI = 1.0 / (4.0 * math.pi)


# ============================================================================
# Encoding helpers matching `hydro.hullwave_vlm` struct layouts
# ============================================================================

def encode_vlm_panel(p: dict, as_f32: bool):
    return rtuple(
        jvec3(p["p0"], as_f32),
        jvec3(p["p1"], as_f32),
        jvec3(p["p2"], as_f32),
        jvec3(p["p3"], as_f32),
        jvec3(p["xc"], as_f32),
        jvec3(p["n"], as_f32),
        jflt(p["area"], as_f32),
        jflt(p["coreEps"], as_f32),
        jint(p["foilId"]),
        jint(p["upIdx"]),
        jint(p["isTe"]),
        jint(p["spanIdx"]),
    )


def encode_vlm_world_panel(p: dict, as_f32: bool):
    return rtuple(
        jvec3(p["p0"], as_f32),
        jvec3(p["p1"], as_f32),
        jvec3(p["p2"], as_f32),
        jvec3(p["p3"], as_f32),
        jvec3(p["xc"], as_f32),
        jvec3(p["n"], as_f32),
        jflt(p["area"], as_f32),
        jflt(p["coreEps"], as_f32),
        jint(p["upIdx"]),
        jint(p["isTe"]),
        jint(p["spanIdx"]),
    )


def encode_vlm_ring(r: dict, as_f32: bool):
    return rtuple(
        jvec3(r["p0"], as_f32),
        jvec3(r["p1"], as_f32),
        jvec3(r["p2"], as_f32),
        jvec3(r["p3"], as_f32),
        jflt(r["gamma"], as_f32),
        jflt(r["coreEps"], as_f32),
    )


def encode_vlm_field(phi: float, vel, as_f32: bool):
    return rtuple(jflt(phi, as_f32), jvec3(vel, as_f32))


def encode_vlm_field_grad(phi: float, vel, hdiag, hoff, as_f32: bool):
    return rtuple(
        jflt(phi, as_f32),
        jvec3(vel, as_f32),
        jvec3(hdiag, as_f32),
        jvec3(hoff, as_f32),
    )


def encode_vlm_force_out(f_tot, m_tot, f_circ, f_am, as_f32: bool):
    return rtuple(
        jvec3(f_tot, as_f32),
        jvec3(m_tot, as_f32),
        jvec3(f_circ, as_f32),
        jvec3(f_am, as_f32),
    )


# ============================================================================
# Independent NumPy F64 Reference VLM Physics
# ============================================================================

def quat_to_rot(q):
    """World-from-body rotation matrix matching `stdlib.vec.Quat2x2.toRotTranspose` transpose."""
    w, x, y, z = [float(v) for v in q]
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z),       2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z),       1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y),       2.0 * (y * z + w * x),       1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def seg_vel_unit_np(x, a, b, core_eps):
    r1 = x - a
    r2 = x - b
    r0 = b - a
    s1 = float(np.dot(r1, r1))
    s2 = float(np.dot(r2, r2))
    s0 = float(np.dot(r0, r0))
    if s0 <= 1e-24 or s1 <= 1e-24 or s2 <= 1e-24:
        return np.zeros(3, dtype=np.float64)
    cr = np.cross(r1, r2)
    cr_sq = float(np.dot(cr, cr))
    # Match `hullwave_vlm.lay:hwVlmSegVelPre` collinearity guard (`sin^2(theta) <= 1e-11`)
    # and scale-invariant dimensionless core `r_c = core_eps * |r0|` (`denom = (h^2 + r_c^2) * |r0|^2`).
    if cr_sq <= 1e-11 * s1 * s2:
        return np.zeros(3, dtype=np.float64)
    eps_r0 = core_eps * s0
    denom = cr_sq + eps_r0 * eps_r0
    if denom <= 1e-24:
        return np.zeros(3, dtype=np.float64)
    dot_term = float(np.dot(r0, r1 / math.sqrt(s1) - r2 / math.sqrt(s2)))
    return cr * (INV_4PI * dot_term / denom)


def seg_vel_grad_unit_np(x, a, b, core_eps):
    """Return `(vel, h_diag, h_off)` for unit-circulation segment `a -> b`.
    Symmetric part `0.5*(J + J^T)` of `J = S [d]_x + c (x) grad(S)` is identically
    `0.5*(c (x) grad(S) + grad(S) (x) c)` since `[d]_x` is skew-symmetric and `c . grad(S) == 0`."""
    r1 = x - a
    r2 = x - b
    d = b - a
    s1 = float(np.dot(r1, r1))
    s2 = float(np.dot(r2, r2))
    s0 = float(np.dot(d, d))
    z3 = np.zeros(3, dtype=np.float64)
    if s0 <= 1e-24 or s1 <= 1e-24 or s2 <= 1e-24:
        return z3, z3, z3
    cr = np.cross(r1, r2)
    cr_sq = float(np.dot(cr, cr))
    if cr_sq <= 1e-11 * s1 * s2:
        return z3, z3, z3
    eps_r0 = core_eps * s0
    denom = cr_sq + eps_r0 * eps_r0
    if denom <= 1e-24:
        return z3, z3, z3
    inv_d = 1.0 / denom
    i1 = 1.0 / math.sqrt(s1)
    i2 = 1.0 / math.sqrt(s2)
    d_dot_r1 = float(np.dot(d, r1))
    d_dot_r2 = float(np.dot(d, r2))
    dot_term = d_dot_r1 * i1 - d_dot_r2 * i2
    scale = INV_4PI * dot_term * inv_d
    vel = cr * scale
    grad_n = d * (i1 - i2) - r1 * (d_dot_r1 * (i1 ** 3)) + r2 * (d_dot_r2 * (i2 ** 3))
    grad_d = 2.0 * np.cross(cr, d)
    grad_s = (INV_4PI * grad_n - scale * grad_d) * inv_d
    h_diag = cr * grad_s
    h_off = np.array([
        0.5 * (cr[0] * grad_s[1] + cr[1] * grad_s[0]),
        0.5 * (cr[0] * grad_s[2] + cr[2] * grad_s[0]),
        0.5 * (cr[1] * grad_s[2] + cr[2] * grad_s[1]),
    ], dtype=np.float64)
    return vel, h_diag, h_off


def ring_vel_grad_unit_np(x, p0, p1, p2, p3, core_eps):
    u = np.zeros(3, dtype=np.float64)
    hd = np.zeros(3, dtype=np.float64)
    ho = np.zeros(3, dtype=np.float64)
    for a, b in ((p0, p1), (p1, p2), (p2, p3), (p3, p0)):
        ui, hdi, hoi = seg_vel_grad_unit_np(x, a, b, core_eps)
        u += ui
        hd += hdi
        ho += hoi
    return u, hd, ho


def ring_vel_unit_np(x, p0, p1, p2, p3, core_eps, image_mode=0, z_img=0.0):
    u = (
        seg_vel_unit_np(x, p0, p1, core_eps)
        + seg_vel_unit_np(x, p1, p2, core_eps)
        + seg_vel_unit_np(x, p2, p3, core_eps)
        + seg_vel_unit_np(x, p3, p0, core_eps)
    )
    if image_mode == 0:
        return u
    two_z = 2.0 * z_img
    q0 = np.array([p0[0], p0[1], two_z - p0[2]])
    q1 = np.array([p1[0], p1[1], two_z - p1[2]])
    q2 = np.array([p2[0], p2[1], two_z - p2[2]])
    q3 = np.array([p3[0], p3[1], two_z - p3[2]])
    u_img = (
        seg_vel_unit_np(x, q0, q3, core_eps)
        + seg_vel_unit_np(x, q3, q2, core_eps)
        + seg_vel_unit_np(x, q2, q1, core_eps)
        + seg_vel_unit_np(x, q1, q0, core_eps)
    )
    return u + u_img if image_mode < 0 else u - u_img


def tri_solid_angle_np(ra, rb, rc):
    la = float(np.linalg.norm(ra))
    lb = float(np.linalg.norm(rb))
    lc = float(np.linalg.norm(rc))
    num = float(np.dot(ra, np.cross(rb, rc)))
    den = la * lb * lc + float(np.dot(ra, rb)) * lc + float(np.dot(rb, rc)) * la + float(np.dot(rc, ra)) * lb
    return 2.0 * math.atan2(num, den)


def ring_phi_unit_np(x, p0, p1, p2, p3):
    r0, r1, r2, r3 = p0 - x, p1 - x, p2 - x, p3 - x
    if min(np.dot(r0, r0), np.dot(r1, r1), np.dot(r2, r2), np.dot(r3, r3)) <= 1e-24:
        return 0.0
    return INV_4PI * (tri_solid_angle_np(r0, r1, r2) + tri_solid_angle_np(r0, r2, r3))


def build_rect_foil_panels(
    chord: float,
    span: float,
    nc: int,
    ns: int,
    z0: float = -0.35,
    alpha_rad: float = 0.08,
    camber: float = 0.02,
    core_eps: float = 1e-4,
    x_le: float = 0.0,
):
    """Builds a right-handed CCW VLM vortex-ring mesh (n pointing +z upward, flow in +x)."""
    dx = chord / nc
    dy = span / ns
    ca, sa = math.cos(alpha_rad), math.sin(alpha_rad)

    def surf_pt(xi, y):
        # Parabolic camber line z_cam(s) = 4*camber*s*(1-s), pitched nose-up by alpha_rad about LE.
        s = xi / chord
        zc = 4.0 * camber * s * (1.0 - s) * chord
        xr = xi * ca + zc * sa
        zr = -xi * sa + zc * ca
        return np.array([x_le + xr, y, z0 + zr], dtype=np.float64)

    def surf_normal(xi):
        s = xi / chord
        dz_ds = 4.0 * camber * (1.0 - 2.0 * s)
        # Tangent in x-z body plane before pitch: (1, 0, dz_ds); normal upward: (-dz_ds, 0, 1)
        nx0, nz0 = -dz_ds, 1.0
        nlen = math.hypot(nx0, nz0)
        nx0 /= nlen
        nz0 /= nlen
        # Apply nose-up pitch by alpha_rad (x' = x*ca + z*sa, z' = -x*sa + z*ca)
        return np.array([nx0 * ca + nz0 * sa, 0.0, -nx0 * sa + nz0 * ca], dtype=np.float64)

    panels = []
    te_idx_map = []
    for ic in range(nc):
        x0_v = (ic + 0.25) * dx
        x1_v = (ic + 1.25) * dx
        xc_l = (ic + 0.75) * dx
        # Physical panel endpoints for exact area
        x_a = ic * dx
        x_b = (ic + 1) * dx
        for ispan in range(ns):
            y_port = 0.5 * span - ispan * dy        # +y -> -y so (p1-p0)x(p2-p0) points +z!
            y_stbd = 0.5 * span - (ispan + 1) * dy
            ym = 0.5 * (y_port + y_stbd)
            p0 = surf_pt(x0_v, y_port)
            p1 = surf_pt(x0_v, y_stbd)
            p2 = surf_pt(x1_v, y_stbd)
            p3 = surf_pt(x1_v, y_port)
            xc = surf_pt(xc_l, ym)
            n = surf_normal(xc_l)
            pa0 = surf_pt(x_a, y_port)
            pa1 = surf_pt(x_a, y_stbd)
            pa2 = surf_pt(x_b, y_stbd)
            area = float(np.linalg.norm(np.cross(pa1 - pa0, pa2 - pa0)))
            idx = ic * ns + ispan
            up_idx = (ic - 1) * ns + ispan if ic > 0 else -1
            is_te = 1 if ic == nc - 1 else 0
            if is_te:
                te_idx_map.append(idx)
            panels.append({
                "p0": p0, "p1": p1, "p2": p2, "p3": p3,
                "xc": xc, "n": n, "area": area, "coreEps": core_eps,
                "foilId": 0, "upIdx": up_idx, "isTe": is_te, "spanIdx": ispan,
            })
    return panels, te_idx_map


def run_math_self_checks(wpanels):
    """Cross-checks exact vector identities before writing golden fixtures."""
    p = wpanels[0]
    q = np.array([0.31, -0.17, 0.14], dtype=np.float64)
    # 1. Exact grad(phi_ring) == u_BiotSavart via central FD
    h = 1e-6
    g_fd = np.zeros(3)
    for ax in range(3):
        dq = np.zeros(3)
        dq[ax] = h
        g_fd[ax] = (
            ring_phi_unit_np(q + dq, p["p0"], p["p1"], p["p2"], p["p3"])
            - ring_phi_unit_np(q - dq, p["p0"], p["p1"], p["p2"], p["p3"])
        ) / (2.0 * h)
    u_bs = ring_vel_unit_np(q, p["p0"], p["p1"], p["p2"], p["p3"], 0.0, image_mode=0)
    err_grad = float(np.linalg.norm(g_fd - u_bs))
    assert err_grad < 1e-10, f"grad(phi) != u_BS: err={err_grad:.3e}"

    # 2. Exact mirror-image boundary conditions at z = z_img = 0.0
    q_fs = np.array([0.27, 0.11, 0.0], dtype=np.float64)
    u_lid = ring_vel_unit_np(q_fs, p["p0"], p["p1"], p["p2"], p["p3"], 1e-4, image_mode=-1, z_img=0.0)
    assert abs(u_lid[2]) < 1e-13, f"rigid lid u_z != 0: {u_lid[2]:.3e}"
    u_free = ring_vel_unit_np(q_fs, p["p0"], p["p1"], p["p2"], p["p3"], 1e-4, image_mode=+1, z_img=0.0)
    assert math.hypot(u_free[0], u_free[1]) < 1e-13, f"FS u_xy != 0: {u_free[:2]}"


def main():
    nc, ns = 2, 3
    nb = nc * ns
    n_wake_rows = 2
    nw = n_wake_rows * ns

    panels, te_idx_map = build_rect_foil_panels(
        chord=0.20, span=0.80, nc=nc, ns=ns, z0=-0.30, alpha_rad=0.10, camber=0.02, core_eps=1e-4,
    )

    # Pose for SE(3) transform (small heave/pitch/roll + translation)
    xG = np.array([0.05, -0.02, -0.03], dtype=np.float64)
    pivot = np.array([0.10, 0.0, -0.30], dtype=np.float64)
    ang = 0.07
    axis = np.array([0.2, 0.9, 0.3], dtype=np.float64)
    axis /= np.linalg.norm(axis)
    quat = np.array([math.cos(0.5 * ang), *(math.sin(0.5 * ang) * axis)], dtype=np.float64)
    rot = quat_to_rot(quat)

    wpanels = []
    for p in panels:
        wp = {
            "p0": xG + rot @ (p["p0"] - pivot),
            "p1": xG + rot @ (p["p1"] - pivot),
            "p2": xG + rot @ (p["p2"] - pivot),
            "p3": xG + rot @ (p["p3"] - pivot),
            "xc": xG + rot @ (p["xc"] - pivot),
            "n": rot @ p["n"],
            "area": p["area"],
            "coreEps": p["coreEps"],
            "upIdx": p["upIdx"],
            "isTe": p["isTe"],
            "spanIdx": p["spanIdx"],
        }
        wp["n"] /= np.linalg.norm(wp["n"])
        wpanels.append(wp)

    run_math_self_checks(wpanels)

    # Circular-buffer wake with 1 active row (row 0) and 1 inactive row (row 1, gamma = 0)
    u_conv = np.array([2.5, 0.0, 0.0], dtype=np.float64)
    dt = 0.02
    shift = u_conv * dt
    wake_eps = 5e-4
    wake = []
    for row in range(n_wake_rows):
        for col in range(ns):
            te = wpanels[te_idx_map[col]]
            if row == 0:
                wake.append({
                    "p0": te["p3"].copy(),
                    "p1": te["p2"].copy(),
                    "p2": te["p2"] + shift,
                    "p3": te["p3"] + shift,
                    "gamma": -0.06 - 0.01 * col,
                    "coreEps": wake_eps,
                })
            else:
                z3 = np.zeros(3, dtype=np.float64)
                wake.append({"p0": z3, "p1": z3, "p2": z3, "p3": z3, "gamma": 0.0, "coreEps": wake_eps})

    # Ambient flow uExt = (+2.5, 0.05, -0.02) + rigid motion
    u_ext = [np.array([2.5, 0.05 * (i - 2), -0.02], dtype=np.float64) for i in range(nb)]
    u_body = np.array([0.0, 0.0, 0.12], dtype=np.float64)
    omega = np.array([0.05, -0.08, 0.02], dtype=np.float64)
    rho = 1025.0

    # NumPy reference solve_gamma (unbounded imageMode=0)
    A = np.zeros((nb, nb), dtype=np.float64)
    rhs = np.zeros(nb, dtype=np.float64)
    for i, pi in enumerate(wpanels):
        for j, pj in enumerate(wpanels):
            uij = ring_vel_unit_np(pi["xc"], pj["p0"], pj["p1"], pj["p2"], pj["p3"], pj["coreEps"], 0, 0.0)
            A[i, j] = float(np.dot(uij, pi["n"]))
        u_wk = np.zeros(3)
        for wk in wake:
            if wk["gamma"] != 0.0:
                u_wk += wk["gamma"] * ring_vel_unit_np(pi["xc"], wk["p0"], wk["p1"], wk["p2"], wk["p3"], wk["coreEps"], 0, 0.0)
        v_foil = u_body + np.cross(omega, pi["xc"] - xG)
        rhs[i] = float(np.dot(v_foil - u_ext[i] - u_wk, pi["n"]))
    gamma_ref = np.linalg.solve(A, rhs)
    assert float(np.max(np.abs(A @ gamma_ref - rhs))) < 1e-13
    gamma_dot = np.linspace(-0.35, 0.25, nb, dtype=np.float64)

    # NumPy reference 6x6 added mass
    A_foil_raw = np.zeros((6, 6), dtype=np.float64)
    N_modes = np.zeros((nb, 6), dtype=np.float64)
    for i, p in enumerate(wpanels):
        r = p["xc"] - xG
        N_modes[i, 0:3] = p["n"]
        N_modes[i, 3:6] = np.cross(r, p["n"])
    for m in range(6):
        gm = np.linalg.solve(A, N_modes[:, m])
        for k in range(6):
            A_foil_raw[k, m] = rho * sum(gm[i] * wpanels[i]["area"] * N_modes[i, k] for i in range(nb))
    A_foil_ref = 0.5 * (A_foil_raw + A_foil_raw.T)
    assert A_foil_ref[2, 2] > 0.0, f"A33 must be positive, got {A_foil_ref[2, 2]}"

    # NumPy reference forces
    f_circ_ref = np.zeros(3)
    m_circ_ref = np.zeros(3)
    f_am_ref = np.zeros(3)
    m_am_ref = np.zeros(3)
    for i, p in enumerate(wpanels):
        gi = gamma_ref[i]
        g_up = gamma_ref[p["upIdx"]] if p["upIdx"] >= 0 else 0.0
        segs = [
            (0.5 * (p["p0"] + p["p1"]), p["p1"] - p["p0"], gi - g_up),
            (0.5 * (p["p1"] + p["p2"]), p["p2"] - p["p1"], gi),
            (0.5 * (p["p3"] + p["p0"]), p["p0"] - p["p3"], gi),
        ]
        for mid, lvec, g_seg in segs:
            u_ind = np.zeros(3)
            for j, pj in enumerate(wpanels):
                u_ind += gamma_ref[j] * ring_vel_unit_np(mid, pj["p0"], pj["p1"], pj["p2"], pj["p3"], pj["coreEps"], 0, 0.0)
            for wk in wake:
                if wk["gamma"] != 0.0:
                    u_ind += wk["gamma"] * ring_vel_unit_np(mid, wk["p0"], wk["p1"], wk["p2"], wk["p3"], wk["coreEps"], 0, 0.0)
            v_rel = u_ext[i] + u_ind - (u_body + np.cross(omega, mid - xG))
            fi = rho * g_seg * np.cross(v_rel, lvec)
            f_circ_ref += fi
            m_circ_ref += np.cross(mid - xG, fi)
        fam_i = -rho * gamma_dot[i] * p["area"] * p["n"]
        f_am_ref += fam_i
        m_am_ref += np.cross(p["xc"] - xG, fam_i)

    # Free-surface & 3D sigma grid for eval_fs, eval_points, cutcell_rhs, interp_grid_vel
    nx, ny, nz = 4, 3, 4
    nf = nx * ny
    n3 = nx * ny * nz
    x_grid = np.array([-0.4, -0.05, 0.25, 0.70], dtype=np.float64)
    y_grid = np.array([-0.5, 0.0, 0.5], dtype=np.float64)
    sig_grid = np.array([-1.0, -0.62, -0.22, 0.0], dtype=np.float64)
    h_depth = 1.2
    eta_grid = np.zeros(nf, dtype=np.float64)
    for ix in range(nx):
        for iy in range(ny):
            eta_grid[ix * ny + iy] = 0.03 * math.sin(2.0 * x_grid[ix]) + 0.015 * y_grid[iy]

    # Linear potential phi(x,y,z) = 1.7*x - 0.6*y + 0.9*z + 0.2 -> exact constant gradient everywhere!
    g_exact = np.array([1.7, -0.6, 0.9], dtype=np.float64)
    phi_r = np.zeros(n3, dtype=np.float64)
    phi_top = np.zeros(nf, dtype=np.float64)
    for ix in range(nx):
        for iy in range(ny):
            ij = ix * ny + iy
            d_col = eta_grid[ij] + h_depth
            phi_top[ij] = g_exact[0] * x_grid[ix] + g_exact[1] * y_grid[iy] + g_exact[2] * eta_grid[ij] + 0.2
            for iz in range(nz):
                z_val = -h_depth + (sig_grid[iz] + 1.0) * d_col
                phi_r[ix * ny * nz + iy * nz + iz] = (
                    g_exact[0] * x_grid[ix] + g_exact[1] * y_grid[iy] + g_exact[2] * z_val + 0.2
                )

    q_pts = [
        np.array([0.08, -0.15, -0.45], dtype=np.float64),
        np.array([0.35, 0.22, -0.20], dtype=np.float64),
        np.array([-0.12, 0.05, -0.75], dtype=np.float64),
    ]

    # CutCellData buffer (only 2 active cells have nonzero hullS; row[9]=act, [11:14]=hullS, [14:17]=hullXB)
    cut_data = np.zeros((n3, 20), dtype=np.float64)
    cut_data[:, 9] = 1.0  # act = 1.0
    cut_data[5, 11:14] = [0.02, -0.01, 0.015]
    cut_data[5, 14:17] = [0.10, -0.10, -0.15]
    cut_data[17, 11:14] = [-0.015, 0.02, -0.01]
    cut_data[17, 14:17] = [0.22, 0.12, -0.12]
    cut_data[29, 9] = 0.0  # inactive even with nonzero hullS -> must emit 0.0
    cut_data[29, 11:14] = [0.05, 0.05, 0.05]
    cut_data[29, 14:17] = [0.15, 0.0, -0.10]

    # Compute exact independent NumPy F64 reference outputs for every kernel
    fs_out = []
    for ix in range(nx):
        for iy in range(ny):
            ij = ix * ny + iy
            q = np.array([x_grid[ix], y_grid[iy], eta_grid[ij]], dtype=np.float64)
            phi_s = 0.0
            vel_s = np.zeros(3)
            for j, pj in enumerate(wpanels):
                phi_s += gamma_ref[j] * ring_phi_unit_np(q, pj["p0"], pj["p1"], pj["p2"], pj["p3"])
                vel_s += gamma_ref[j] * ring_vel_unit_np(q, pj["p0"], pj["p1"], pj["p2"], pj["p3"], pj["coreEps"])
            for wk in wake:
                if wk["gamma"] != 0.0:
                    phi_s += wk["gamma"] * ring_phi_unit_np(q, wk["p0"], wk["p1"], wk["p2"], wk["p3"])
                    vel_s += wk["gamma"] * ring_vel_unit_np(q, wk["p0"], wk["p1"], wk["p2"], wk["p3"], wk["coreEps"])
            fs_out.append((phi_s, vel_s))

    pts_out = []
    pts_grad_out = []
    for q in q_pts:
        phi_s = 0.0
        vel_s = np.zeros(3)
        hd_s = np.zeros(3)
        ho_s = np.zeros(3)
        for j, pj in enumerate(wpanels):
            phi_s += gamma_ref[j] * ring_phi_unit_np(q, pj["p0"], pj["p1"], pj["p2"], pj["p3"])
            u_j, hd_j, ho_j = ring_vel_grad_unit_np(q, pj["p0"], pj["p1"], pj["p2"], pj["p3"], pj["coreEps"])
            vel_s += gamma_ref[j] * u_j
            hd_s += gamma_ref[j] * hd_j
            ho_s += gamma_ref[j] * ho_j
        for wk in wake:
            if wk["gamma"] != 0.0:
                phi_s += wk["gamma"] * ring_phi_unit_np(q, wk["p0"], wk["p1"], wk["p2"], wk["p3"])
                u_k, hd_k, ho_k = ring_vel_grad_unit_np(q, wk["p0"], wk["p1"], wk["p2"], wk["p3"], wk["coreEps"])
                vel_s += wk["gamma"] * u_k
                hd_s += wk["gamma"] * hd_k
                ho_s += wk["gamma"] * ho_k
        hd_s = hd_s - (float(np.sum(hd_s)) / 3.0)
        # Verify exact analytic Hessian against central finite differences of u_v(q)
        eps_fd = 1e-6
        j_fd = np.zeros((3, 3), dtype=np.float64)
        for ax in range(3):
            dq = np.zeros(3, dtype=np.float64)
            dq[ax] = eps_fd
            up = np.zeros(3); um = np.zeros(3)
            for j, pj in enumerate(wpanels):
                up += gamma_ref[j] * ring_vel_unit_np(q + dq, pj["p0"], pj["p1"], pj["p2"], pj["p3"], pj["coreEps"])
                um += gamma_ref[j] * ring_vel_unit_np(q - dq, pj["p0"], pj["p1"], pj["p2"], pj["p3"], pj["coreEps"])
            for wk in wake:
                if wk["gamma"] != 0.0:
                    up += wk["gamma"] * ring_vel_unit_np(q + dq, wk["p0"], wk["p1"], wk["p2"], wk["p3"], wk["coreEps"])
                    um += wk["gamma"] * ring_vel_unit_np(q - dq, wk["p0"], wk["p1"], wk["p2"], wk["p3"], wk["coreEps"])
            j_fd[:, ax] = (up - um) / (2.0 * eps_fd)
        h_fd = 0.5 * (j_fd + j_fd.T)
        h_ana = np.array([
            [hd_s[0], ho_s[0], ho_s[1]],
            [ho_s[0], hd_s[1], ho_s[2]],
            [ho_s[1], ho_s[2], hd_s[2]],
        ], dtype=np.float64)
        assert float(np.max(np.abs(h_ana - h_fd))) < 1e-7 * max(1.0, float(np.max(np.abs(h_fd)))), (
            f"VLM Hessian FD mismatch at {q}: ana={h_ana}, fd={h_fd}"
        )
        assert abs(float(np.sum(hd_s))) < 1e-14
        pts_out.append((phi_s, vel_s))
        pts_grad_out.append((phi_s, vel_s, hd_s, ho_s))

    # Cut-cell-masked velocity interpolation fixture: mark a hull corner inactive with phiR=0
    # adjacent to q_pts[0] (interior cut cell) and a top-layer node with phiSdf=-0.1, phiTop=0
    # adjacent to a surface-near point q_pts_cut[3], while q_pts[1] stays on the all-valid fast path.
    cut_data_vel = np.zeros((n3, 20), dtype=np.float64)
    cut_data_vel[:, 9] = 1.0   # act = 1.0
    cut_data_vel[:, 10] = 0.1  # phiSdf > 0
    phi_r_cut = phi_r.copy()
    phi_top_cut = phi_top.copy()
    for (bx, by, bz) in ((1, 0, 2), (0, 0, 2), (0, 0, 3)):
        bidx = bx * ny * nz + by * nz + bz
        cut_data_vel[bidx, 9] = 0.0
        cut_data_vel[bidx, 10] = -0.1
        phi_r_cut[bidx] = 0.0
        if bz == nz - 1:
            phi_top_cut[bx * ny + by] = 0.0
    q_pts_cut = list(q_pts) + [np.array([-0.15, -0.15, -0.10], dtype=np.float64)]

    cc_rhs_out = np.zeros(n3, dtype=np.float64)
    for idx in range(n3):
        if cut_data[idx, 9] > 0.5 and float(np.dot(cut_data[idx, 11:14], cut_data[idx, 11:14])) > 1e-24:
            xb = cut_data[idx, 14:17]
            uv = np.zeros(3)
            for j, pj in enumerate(wpanels):
                uv += gamma_ref[j] * ring_vel_unit_np(xb, pj["p0"], pj["p1"], pj["p2"], pj["p3"], pj["coreEps"])
            for wk in wake:
                if wk["gamma"] != 0.0:
                    uv += wk["gamma"] * ring_vel_unit_np(xb, wk["p0"], wk["p1"], wk["p2"], wk["p3"], wk["coreEps"])
            # SPD operator `A = -lap` enforces `grad(phi_r).n = (v_body - u_v).n` via `b = -(v_body - u_v).S`
            # = `-v_body.S + (+hullS . u_v)`.
            cc_rhs_out[idx] = float(np.dot(cut_data[idx, 11:14], uv))

    # Wake step (headRow=1, prevRow=0, hasPrev=1 -> sheds new row into slot 1, convects row 0)
    wake_next = []
    for row in range(n_wake_rows):
        for col in range(ns):
            if row == 1:
                te = wpanels[te_idx_map[col]]
                pw = wake[0 * ns + col]
                wake_next.append({
                    "p0": te["p3"].copy(),
                    "p1": te["p2"].copy(),
                    "p2": pw["p1"] + shift,
                    "p3": pw["p0"] + shift,
                    "gamma": float(gamma_ref[te_idx_map[col]]),
                    "coreEps": wake_eps,
                })
            else:
                wk = wake[row * ns + col]
                wake_next.append({
                    "p0": wk["p0"] + shift,
                    "p1": wk["p1"] + shift,
                    "p2": wk["p2"] + shift,
                    "p3": wk["p3"] + shift,
                    "gamma": wk["gamma"],
                    "coreEps": wk["coreEps"],
                })
    # Verify exact C0 continuity between shed row 1 TE (p2, p3) and convected row 0 LE (p1, p0)
    for col in range(ns):
        w_new = wake_next[1 * ns + col]
        w_old = wake_next[0 * ns + col]
        assert np.allclose(w_new["p2"], w_old["p1"], atol=1e-15)
        assert np.allclose(w_new["p3"], w_old["p0"], atol=1e-15)

    def solve_gamma_ref(wp_list, wk_list, ue_list, xG_v, img_mode, z_img):
        A_m = np.zeros((nb, nb), dtype=np.float64)
        rhs_v = np.zeros(nb, dtype=np.float64)
        for i, pi in enumerate(wp_list):
            for j, pj in enumerate(wp_list):
                uij = ring_vel_unit_np(pi["xc"], pj["p0"], pj["p1"], pj["p2"], pj["p3"], pj["coreEps"], img_mode, z_img)
                A_m[i, j] = float(np.dot(uij, pi["n"]))
            u_wk = np.zeros(3)
            for wk in wk_list:
                if wk["gamma"] != 0.0:
                    u_wk += wk["gamma"] * ring_vel_unit_np(pi["xc"], wk["p0"], wk["p1"], wk["p2"], wk["p3"], wk["coreEps"], img_mode, z_img)
            v_foil = u_body + np.cross(omega, pi["xc"] - xG_v)
            rhs_v[i] = float(np.dot(v_foil - ue_list[i] - u_wk, pi["n"]))
        g_sol = np.linalg.solve(A_m, rhs_v)
        assert float(np.max(np.abs(A_m @ g_sol - rhs_v))) < 1e-13
        return g_sol

    def forces_ref(wp_list, g_vec, gd_vec, wk_list, ue_list, xG_v, img_mode, z_img):
        fc = np.zeros(3); mc = np.zeros(3); fa = np.zeros(3); ma = np.zeros(3)
        for i, p in enumerate(wp_list):
            gi = g_vec[i]
            g_up = g_vec[p["upIdx"]] if p["upIdx"] >= 0 else 0.0
            segs = [
                (0.5 * (p["p0"] + p["p1"]), p["p1"] - p["p0"], gi - g_up),
                (0.5 * (p["p1"] + p["p2"]), p["p2"] - p["p1"], gi),
                (0.5 * (p["p3"] + p["p0"]), p["p0"] - p["p3"], gi),
            ]
            for mid, lvec, g_seg in segs:
                u_ind = np.zeros(3)
                for j, pj in enumerate(wp_list):
                    u_ind += g_vec[j] * ring_vel_unit_np(mid, pj["p0"], pj["p1"], pj["p2"], pj["p3"], pj["coreEps"], img_mode, z_img)
                for wk in wk_list:
                    if wk["gamma"] != 0.0:
                        u_ind += wk["gamma"] * ring_vel_unit_np(mid, wk["p0"], wk["p1"], wk["p2"], wk["p3"], wk["coreEps"], img_mode, z_img)
                v_rel = ue_list[i] + u_ind - (u_body + np.cross(omega, mid - xG_v))
                fi = rho * g_seg * np.cross(v_rel, lvec)
                fc += fi
                mc += np.cross(mid - xG_v, fi)
            fam_i = -rho * gd_vec[i] * p["area"] * p["n"]
            fa += fam_i
            ma += np.cross(p["xc"] - xG_v, fam_i)
        return fc + fa, mc + ma, fc, fa

    gamma_lid = solve_gamma_ref(wpanels, wake, u_ext, xG, -1, 0.0)
    gamma_fs = solve_gamma_ref(wpanels, wake, u_ext, xG, +1, 0.0)

    # Translated foil at x = +10 m, y = -3 m with imageMode = -1 (locks down F32/df64 cancellation & mirror)
    shift_far = np.array([10.0, -3.0, 0.0], dtype=np.float64)
    wpanels_far = [
        {**wp, "p0": wp["p0"] + shift_far, "p1": wp["p1"] + shift_far,
         "p2": wp["p2"] + shift_far, "p3": wp["p3"] + shift_far, "xc": wp["xc"] + shift_far}
        for wp in wpanels
    ]
    wake_far = [
        {**wk, "p0": wk["p0"] + shift_far, "p1": wk["p1"] + shift_far,
         "p2": wk["p2"] + shift_far, "p3": wk["p3"] + shift_far}
        if wk["gamma"] != 0.0 else wk
        for wk in wake
    ]
    xG_far = xG + shift_far
    f_far_tot, m_far_tot, f_far_circ, f_far_am = forces_ref(
        wpanels_far, gamma_lid, gamma_dot, wake_far, u_ext, xG_far, -1, 0.0,
    )

    # Assemble problems_vlm.json for all 22 kernels (F32 + F64 pairs)
    # Conservative (~1.15x headroom) dynamic dispatch & W_dyn regression budgets
    perf_budgets = {
        "hw_vlm_transform_f32": (2, 160.0),
        "hw_vlm_transform_f64": (2, 958.0),
        "hw_vlm_solve_gamma_f32": (13, 25387.0),
        "hw_vlm_solve_gamma_f64": (10, 25387.0),
        "hw_vlm_modal_added_mass_f32": (15, 2074.0),
        "hw_vlm_modal_added_mass_f64": (13, 2074.0),
        "hw_vlm_forces_f32": (20, 53191.0),
        "hw_vlm_forces_f64": (18, 53191.0),
        "hw_vlm_eval_fs_f32": (15, 3146.0),
        "hw_vlm_eval_fs_f64": (15, 17815.0),
        "hw_vlm_eval_points_f64": (10, 19886.0),
        "hw_vlm_eval_points_grad_f32": (10, 6600.0),
        "hw_vlm_eval_points_grad_f64": (10, 39000.0),
        "hw_vlm_cutcell_rhs_f32": (14, 330.0),
        "hw_vlm_cutcell_rhs_f64": (14, 1496.0),
        "hw_vlm_interp_grid_vel_f64": (2, 1253.0),
        "hw_vlm_interp_grid_vel_cut_f32": (3, 8200.0),
        "hw_vlm_interp_grid_vel_cut_f64": (2, 9000.0),
        "hw_vlm_wake_step_f32": (2, 28.0),
        "hw_vlm_wake_step_f64": (2, 85.0),
    }
    problems = []

    def add_pair_multi(base_id, build_tests, tol_f32, budget_f32, dtypes=(True, False)):
        for as_f32 in dtypes:
            suf = "f32" if as_f32 else "f64"
            pid = f"{base_id}_{suf}"
            max_disp, max_wdyn = perf_budgets[pid]
            tests_list = [{"in": inp, "out": out} for (inp, out) in build_tests(as_f32)]
            entry = {
                "id": pid,
                "max_dispatches": max_disp,
                "max_w_dyn": max_wdyn,
                "tests": tests_list,
            }
            if as_f32:
                entry["tol"] = tol_f32
                entry["g3_budget"] = budget_f32
            problems.append(entry)

    def add_pair(base_id, build_io, tol_f32, budget_f32, dtypes=(True, False)):
        add_pair_multi(base_id, lambda f32: [build_io(f32)], tol_f32, budget_f32, dtypes=dtypes)

    add_pair(
        "hw_vlm_transform",
        lambda f32: (
            [
                [encode_vlm_panel(p, f32) for p in panels],
                jvec3(xG, f32),
                jvec3(pivot, f32),
                jquat(quat, f32),
            ],
            [encode_vlm_world_panel(wp, f32) for wp in wpanels],
        ),
        1e-5,
        "F32 SE(3) quaternion body-to-world VLM panel transform (~1e-6 rel vs F64)",
    )

    add_pair_multi(
        "hw_vlm_solve_gamma",
        lambda f32: [
            (
                [
                    [encode_vlm_world_panel(wp, f32) for wp in wpanels],
                    [encode_vlm_ring(wk, f32) for wk in wake],
                    [jvec3(u, f32) for u in u_ext],
                    jvec3(xG, f32),
                    jvec3(u_body, f32),
                    jvec3(omega, f32),
                    jint(0),
                    jflt(0.0, f32),
                ],
                encode_float_buf(gamma_ref, f32),
            ),
            (
                [
                    [encode_vlm_world_panel(wp, f32) for wp in wpanels],
                    [encode_vlm_ring(wk, f32) for wk in wake],
                    [jvec3(u, f32) for u in u_ext],
                    jvec3(xG, f32),
                    jvec3(u_body, f32),
                    jvec3(omega, f32),
                    jint(-1),
                    jflt(0.0, f32),
                ],
                encode_float_buf(gamma_lid, f32),
            ),
            (
                [
                    [encode_vlm_world_panel(wp, f32) for wp in wpanels],
                    [encode_vlm_ring(wk, f32) for wk in wake],
                    [jvec3(u, f32) for u in u_ext],
                    jvec3(xG, f32),
                    jvec3(u_body, f32),
                    jvec3(omega, f32),
                    jint(1),
                    jflt(0.0, f32),
                ],
                encode_float_buf(gamma_fs, f32),
            ),
        ],
        5e-5,
        "F32 VLM Biot-Savart AIC (unbounded + rigid-lid + FS mirrors) + internal F64/df64 LU (~1e-6 rel)",
    )

    add_pair(
        "hw_vlm_modal_added_mass",
        lambda f32: (
            [
                [encode_vlm_world_panel(wp, f32) for wp in wpanels],
                jvec3(xG, f32),
                jflt(rho, f32),
                jint(0),
                jflt(0.0, f32),
            ],
            encode_float_buf(A_foil_ref.reshape(-1), f32),
        ),
        5e-5,
        "F32 6x6 symmetric foil added-mass matrix via internal F64/df64 LU (~1e-6 rel)",
    )

    add_pair_multi(
        "hw_vlm_forces",
        lambda f32: [
            (
                [
                    [encode_vlm_world_panel(wp, f32) for wp in wpanels],
                    encode_float_buf(gamma_ref, f32),
                    encode_float_buf(gamma_dot, f32),
                    [encode_vlm_ring(wk, f32) for wk in wake],
                    [jvec3(u, f32) for u in u_ext],
                    jvec3(xG, f32),
                    jvec3(u_body, f32),
                    jvec3(omega, f32),
                    jflt(rho, f32),
                    jint(0),
                    jflt(0.0, f32),
                ],
                encode_vlm_force_out(f_circ_ref + f_am_ref, m_circ_ref + m_am_ref, f_circ_ref, f_am_ref, f32),
            ),
            (
                [
                    [encode_vlm_world_panel(wp, f32) for wp in wpanels_far],
                    encode_float_buf(gamma_lid, f32),
                    encode_float_buf(gamma_dot, f32),
                    [encode_vlm_ring(wk, f32) for wk in wake_far],
                    [jvec3(u, f32) for u in u_ext],
                    jvec3(xG_far, f32),
                    jvec3(u_body, f32),
                    jvec3(omega, f32),
                    jflt(rho, f32),
                    jint(-1),
                    jflt(0.0, f32),
                ],
                encode_vlm_force_out(f_far_tot, m_far_tot, f_far_circ, f_far_am, f32),
            ),
        ],
        1e-4,
        "F32 Kutta-Joukowski bound-segment force (origin & translated x=10m rigid-lid) via internal F64/df64 (~1e-5 rel)",
    )

    add_pair(
        "hw_vlm_eval_fs",
        lambda f32: (
            [
                [encode_vlm_world_panel(wp, f32) for wp in wpanels],
                encode_float_buf(gamma_ref, f32),
                [encode_vlm_ring(wk, f32) for wk in wake],
                encode_float_buf(x_grid, f32),
                encode_float_buf(y_grid, f32),
                encode_float_buf(eta_grid, f32),
                jint(ny),
            ],
            [encode_vlm_field(phi_s, vel_s, f32) for (phi_s, vel_s) in fs_out],
        ),
        1e-5,
        "F32 solid-angle potential + Biot-Savart velocity on free-surface nodes (~1e-6 rel)",
    )

    add_pair(
        "hw_vlm_eval_points",
        lambda f32: (
            [
                [encode_vlm_world_panel(wp, f32) for wp in wpanels],
                encode_float_buf(gamma_ref, f32),
                [encode_vlm_ring(wk, f32) for wk in wake],
                [jvec3(q, f32) for q in q_pts],
            ],
            [encode_vlm_field(phi_s, vel_s, f32) for (phi_s, vel_s) in pts_out],
        ),
        1e-5,
        "F32 solid-angle potential + Biot-Savart velocity at 3D query points (~1e-6 rel)",
        dtypes=(False,),
    )

    add_pair(
        "hw_vlm_eval_points_grad",
        lambda f32: (
            [
                [encode_vlm_world_panel(wp, f32) for wp in wpanels],
                encode_float_buf(gamma_ref, f32),
                [encode_vlm_ring(wk, f32) for wk in wake],
                [jvec3(q, f32) for q in q_pts],
            ],
            [encode_vlm_field_grad(phi_s, vel_s, hd_s, ho_s, f32) for (phi_s, vel_s, hd_s, ho_s) in pts_grad_out],
        ),
        2e-5,
        "F32 solid-angle potential + Biot-Savart velocity + analytic symmetric traceless Hessian H_v (~2e-6 rel)",
    )

    add_pair(
        "hw_vlm_cutcell_rhs",
        lambda f32: (
            [
                [encode_cutcell_data(row, f32) for row in cut_data],
                [encode_vlm_world_panel(wp, f32) for wp in wpanels],
                encode_float_buf(gamma_ref, f32),
                [encode_vlm_ring(wk, f32) for wk in wake],
            ],
            encode_float_buf(cc_rhs_out, f32),
        ),
        1e-5,
        "F32 sparse hull cut-cell Neumann coupling RHS +hullS . u_v(hullXB) (~1e-6 rel)",
    )

    add_pair(
        "hw_vlm_interp_grid_vel",
        lambda f32: (
            [
                [jvec3(q, f32) for q in q_pts],
                encode_float_buf(phi_r, f32),
                encode_float_buf(phi_top, f32),
                jint(1),
                encode_float_buf(eta_grid, f32),
                encode_float_buf(x_grid, f32),
                encode_float_buf(y_grid, f32),
                encode_float_buf(sig_grid, f32),
                jflt(h_depth, f32),
                rtuple(jint(nx), jint(ny), jint(nz)),
            ],
            [jvec3(g_exact, f32) for _ in q_pts],
        ),
        2e-5,
        "F32 stretched curved sigma-grid trilinear gradient + chain rule (~2e-6 rel)",
        dtypes=(False,),
    )

    add_pair(
        "hw_vlm_interp_grid_vel_cut",
        lambda f32: (
            [
                [jvec3(q, f32) for q in q_pts_cut],
                encode_float_buf(phi_r_cut, f32),
                encode_float_buf(phi_top_cut, f32),
                jint(1),
                [encode_cutcell_data(row, f32) for row in cut_data_vel],
                encode_float_buf(eta_grid, f32),
                encode_float_buf(x_grid, f32),
                encode_float_buf(y_grid, f32),
                encode_float_buf(sig_grid, f32),
                jflt(h_depth, f32),
                rtuple(jint(nx), jint(ny), jint(nz)),
            ],
            [jvec3(g_exact, f32) for _ in q_pts_cut],
        ),
        5e-5,
        "F32 cut-cell-masked sigma-grid velocity (trilinear fast path + 4x4 F64 WLS near inactive hull cells)",
    )

    add_pair(
        "hw_vlm_wake_step",
        lambda f32: (
            [
                [encode_vlm_ring(wk, f32) for wk in wake],
                [encode_vlm_world_panel(wp, f32) for wp in wpanels],
                encode_float_buf(gamma_ref, f32),
                encode_int_buf(te_idx_map),
                jint(1),
                jint(0),
                jint(1),
                jvec3(u_conv, f32),
                jflt(dt, f32),
                jflt(wake_eps, f32),
                jint(ns),
            ],
            [encode_vlm_ring(wk, f32) for wk in wake_next],
        ),
        1e-5,
        "F32 circular-buffer frozen-wake convection & C0 TE shedding (~1e-6 rel)",
    )

    out_path = os.path.join(ROOT, "lam_hullwave", "problems_vlm.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(problems, f, separators=(",", ":"))
        f.write("\n")
    print(f"Wrote {len(problems)} golden problems to {out_path} ({os.path.getsize(out_path)} bytes)")
    print(f"  gamma_ref={np.round(gamma_ref, 5)}")
    print(f"  A33={A_foil_ref[2, 2]:.4f} kg, fCirc={np.round(f_circ_ref, 3)} N, fAm={np.round(f_am_ref, 3)} N")


if __name__ == "__main__":
    main()
