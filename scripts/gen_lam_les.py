#!/usr/bin/env python3
"""
64-bit Reference Oracle & Verification Suite Generator for `lam_les/les.lam`:
3D Hybrid Regularized D3Q19 Lattice-Boltzmann + Switchable Vreman (2004) & WALE (1999) Algebraic SGS LES.

Generates `lam_les/problems.json` — 5 progressive verification milestones (`les1`..`les5`, 13 test cases):
  1. `les1_d3q19_moments_eq`  : Macroscopic density, 3D velocity, and 2nd-order Hermite equilibrium.
  2. `les2_vreman_wale_sgs`   : Scale-normalized Vreman (2004) & WALE (1999) SGS closures (including
                                exact zero eddy viscosity in pure laminar shear and zero-gradient safety).
  3. `les3_hrr_d3q19_collide` : Jacob-Malaspinas-Sagaut (2018) Hybrid Regularized Hermite D3Q19 collision
                                blending non-equilibrium moment stress with central-difference strain stress.
  4. `les4_d3q19_les_step`    : Fused 1-dispatch 3D GPU LBM-LES time-stepper (19 D3Q19 streaming loads +
                                6 neighbor velocity loads via zero-copy `shift3d`, solid bounce-back, and
                                far-field sponge BCs).
  5. `les5_flow_diagnostics`  : Total fluid mass, integrated 3D kinetic energy, peak `nu_sgs / nu_0`, and
                                3D hydrodynamic momentum reduction.
"""
import json
import math
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LES_DIR = os.path.join(ROOT, "lam_les")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from lbm_sdf_py import (
    bouzidi_cell_navier_slip_py,
    bouzidi_force_cell_slip_deltap_py,
    build_sdf_geom_from_phi_py,
    make_test_brick_and_craft,
    pack_foil3d,
    pack_pose,
    pack_two_level_dims,
    pack_two_level_geom,
    phi_ax_at_py,
    sample_two_level_craft_geom_py,
    sample_two_level_geom_py,
    sdf_grad_axis_slip_py,
    sdf_normal_from_phi6_py,
    sdf_outward_probe_from_nbr6_py,
    spalding_lbm_wall_state_py,
    spalding_navier_slip_vel_py,
    wall_tan_component_py,
)


def jint(n):
    return {"int": int(n)}


def jpair(a, b):
    return {"pair": [a, b]}


def jtuple(xs):
    return {"tuple": list(xs)}


def j_v3(v):
    return jtuple([float(v[0]), float(v[1]), float(v[2])])


def j_m3(m):
    return jtuple([j_v3(m[0]), j_v3(m[1]), j_v3(m[2])])


def j_cell19(f0, ax6, ed12):
    (fxp, fxm), (fyp, fym), (fzp, fzm) = ax6
    xy4, xz4, yz4 = ed12

    def j_ab4(q):
        return jpair(jpair(float(q[0][0]), float(q[0][1])), jpair(float(q[1][0]), float(q[1][1])))

    j_ax = jtuple([
        jpair(float(fxp), float(fxm)),
        jpair(float(fyp), float(fym)),
        jpair(float(fzp), float(fzm)),
    ])
    j_ed = jtuple([j_ab4(xy4), j_ab4(xz4), j_ab4(yz4)])
    return jpair(float(f0), jpair(j_ax, j_ed))


def j_state_cell(c19, u3, nu_sgs):
    return jpair(j_cell19(*c19), jpair(j_v3(u3), float(nu_sgs)))


def flatten_cell19(c19):
    f0, ax6, ed12 = c19
    out = [f0]
    for p in ax6:
        out.extend(p)
    for q4 in ed12:
        out.extend(q4[0])
        out.extend(q4[1])
    return out


def unflatten_cell19(vals, off=0):
    f0 = vals[off]
    ax6 = [
        [vals[off + 1], vals[off + 2]],
        [vals[off + 3], vals[off + 4]],
        [vals[off + 5], vals[off + 6]],
    ]
    ed12 = [
        [[vals[off + 7], vals[off + 8]], [vals[off + 9], vals[off + 10]]],
        [[vals[off + 11], vals[off + 12]], [vals[off + 13], vals[off + 14]]],
        [[vals[off + 15], vals[off + 16]], [vals[off + 17], vals[off + 18]]],
    ]
    return (f0, ax6, ed12)


# =============================================================================
# 1. Exact 64-bit Hybrid Regularized D3Q19 + Vreman / WALE SGS Reference Physics
# =============================================================================

def eq_pair_py(w_rho, b0, cu):
    ev = w_rho * (b0 + 4.5 * cu * cu)
    od = 3.0 * w_rho * cu
    return [ev + od, ev - od]


def eq_cell19_py(rho, u):
    ux, uy, uz = u
    u2 = ux * ux + uy * uy + uz * uz
    b0 = 1.0 - 1.5 * u2
    f0 = (1.0 / 3.0) * rho * b0
    wr_ax = (1.0 / 18.0) * rho
    wr_ed = (1.0 / 36.0) * rho
    ax6 = [
        eq_pair_py(wr_ax, b0, ux),
        eq_pair_py(wr_ax, b0, uy),
        eq_pair_py(wr_ax, b0, uz),
    ]
    ed12 = [
        [eq_pair_py(wr_ed, b0, ux + uy), eq_pair_py(wr_ed, b0, ux - uy)],
        [eq_pair_py(wr_ed, b0, ux + uz), eq_pair_py(wr_ed, b0, ux - uz)],
        [eq_pair_py(wr_ed, b0, uy + uz), eq_pair_py(wr_ed, b0, uy - uz)],
    ]
    return (f0, ax6, ed12)


def les1_moments_eq_py(c19):
    f0, ax6, ed12 = c19
    sx = [p[0] + p[1] for p in ax6]
    dx = [p[0] - p[1] for p in ax6]

    q_s = []
    q_da = []
    q_db = []
    for (pp, mm), (pm, mp) in ed12:
        sp, dp = pp + mm, pp - mm
        sm, dm = pm + mp, pm - mp
        q_s.append(sp + sm)
        q_da.append(dp + dm)
        q_db.append(dp - dm)

    rho = f0 + sum(sx) + sum(q_s)
    rho_safe = max(rho, 1e-12)
    jx = dx[0] + q_da[0] + q_da[1]
    jy = dx[1] + q_db[0] + q_da[2]
    jz = dx[2] + q_db[1] + q_db[2]
    u = [jx / rho_safe, jy / rho_safe, jz / rho_safe]
    return (rho, u), eq_cell19_py(rho, u)


def les2_vreman_wale_sgs_py(grad_u, sgs_weights):
    """
    grad_u[i][j] = alpha_{i+1, j+1} = d u_j / d x_i (rows = x,y,z derivative; cols = ux,uy,uz component).
    Scale-normalized by a0 = sqrt(sum(alpha_ij^2) + 1e-24) so all tensor invariants are O(1) in float32.
    """
    c_vreman, c_wale = sgs_weights
    a11, a12, a13 = grad_u[0]
    a21, a22, a23 = grad_u[1]
    a31, a32, a33 = grad_u[2]

    aa = (
        a11 * a11 + a12 * a12 + a13 * a13
        + a21 * a21 + a22 * a22 + a23 * a23
        + a31 * a31 + a32 * a32 + a33 * a33
    )
    a0 = math.sqrt(aa + 1e-24)
    inv_a0 = 1.0 / a0

    h11, h12, h13 = a11 * inv_a0, a12 * inv_a0, a13 * inv_a0
    h21, h22, h23 = a21 * inv_a0, a22 * inv_a0, a23 * inv_a0
    h31, h32, h33 = a31 * inv_a0, a32 * inv_a0, a33 * inv_a0

    # 1. Vreman (2004) invariant on normalized columns c_j = (h_{1j}, h_{2j}, h_{3j}):
    b11 = h11 * h11 + h21 * h21 + h31 * h31
    b22 = h12 * h12 + h22 * h22 + h32 * h32
    b33 = h13 * h13 + h23 * h23 + h33 * h33
    b12 = h11 * h12 + h21 * h22 + h31 * h32
    b13 = h11 * h13 + h21 * h23 + h31 * h33
    b23 = h12 * h13 + h22 * h23 + h32 * h33
    b_beta = max(0.0, (b11 * b22 - b12 * b12) + (b11 * b33 - b13 * b13) + (b22 * b33 - b23 * b23))
    nu_vreman_unit = a0 * math.sqrt(b_beta)

    # 2. WALE (Nicoud & Ducros 1999) invariant on g_ij = d u_i / d x_j = h_ji:
    # Symmetric strain norm squared S_ij S_ij (normalized):
    o12 = h12 + h21
    o13 = h13 + h31
    o23 = h23 + h32
    s2 = max(0.0, h11 * h11 + h22 * h22 + h33 * h33 + 0.5 * (o12 * o12 + o13 * o13 + o23 * o23))

    # g^2_{ij} = sum_k g_{ik} g_{kj} = sum_k h_{ki} h_{jk} = dot(col_i(h), row_j(h))
    m11 = h11 * h11 + h21 * h12 + h31 * h13
    m22 = h12 * h21 + h22 * h22 + h32 * h23
    m33 = h13 * h31 + h23 * h32 + h33 * h33
    m12 = h11 * h21 + h21 * h22 + h31 * h23
    m21 = h12 * h11 + h22 * h12 + h32 * h13
    m13 = h11 * h31 + h21 * h32 + h31 * h33
    m31 = h13 * h11 + h23 * h12 + h33 * h13
    m23 = h12 * h31 + h22 * h32 + h32 * h33
    m32 = h13 * h21 + h23 * h22 + h33 * h23

    sd12 = 0.5 * (m12 + m21)
    sd13 = 0.5 * (m13 + m31)
    sd23 = 0.5 * (m23 + m32)
    tr3 = (m11 + m22 + m33) / 3.0
    sd11 = m11 - tr3
    sd22 = m22 - tr3
    sd33 = m33 - tr3

    d4 = max(0.0, sd11 * sd11 + sd22 * sd22 + sd33 * sd33 + 2.0 * (sd12 * sd12 + sd13 * sd13 + sd23 * sd23))
    sqrt_d4 = math.sqrt(d4)
    num_w = d4 * sqrt_d4
    den_w = s2 * s2 * math.sqrt(s2) + d4 * math.sqrt(sqrt_d4) + 1e-12
    nu_wale_unit = a0 * (num_w / den_w)

    nu_sgs = c_vreman * nu_vreman_unit + c_wale * nu_wale_unit
    return (nu_vreman_unit, nu_wale_unit), nu_sgs


def les3_hrr_collide_py(c19, grad_u, col_cfg, nu_wall_floor=0.0, sgs_scale=1.0):
    """
    col_cfg = (nu0, (sigma_hrr, (c_vreman, c_wale)))
    """
    nu0, (sigma_hrr, sgs_weights) = col_cfg
    (rho, _), eq19 = les1_moments_eq_py(c19)
    _, nu_sgs_raw = les2_vreman_wale_sgs_py(grad_u, sgs_weights)
    nu_sgs = max(nu_sgs_raw * sgs_scale, nu_wall_floor)

    _, ax6, ed12 = c19
    _, eq_ax6, eq_ed12 = eq19

    ex = [(ax6[i][0] + ax6[i][1]) - (eq_ax6[i][0] + eq_ax6[i][1]) for i in range(3)]
    ep = []
    em = []
    for k in range(3):
        sp_neq = (ed12[k][0][0] + ed12[k][0][1]) - (eq_ed12[k][0][0] + eq_ed12[k][0][1])
        sm_neq = (ed12[k][1][0] + ed12[k][1][1]) - (eq_ed12[k][1][0] + eq_ed12[k][1][1])
        ep.append(sp_neq)
        em.append(sm_neq)

    es_xy = ep[0] + em[0]
    es_xz = ep[1] + em[1]
    es_yz = ep[2] + em[2]

    pxx_lbm = ex[0] + es_xy + es_xz
    pyy_lbm = ex[1] + es_xy + es_yz
    pzz_lbm = ex[2] + es_xz + es_yz
    pxy_lbm = ep[0] - em[0]
    pxz_lbm = ep[1] - em[1]
    pyz_lbm = ep[2] - em[2]

    nu_tot = nu0 + nu_sgs
    omega = 1.0 / (0.5 + 3.0 * nu_tot)

    # Chapman-Enskog FD stress tensor Pi_ab^FD = -(rho / (3 * omega)) * (d_a u_b + d_b u_a)
    # Using exact identity 1 / (3 * omega) = (0.5 + 3 * nu_tot) / 3 = 1/6 + nu_tot:
    a11, a12, a13 = grad_u[0]
    a21, a22, a23 = grad_u[1]
    a31, a32, a33 = grad_u[2]
    fd_scale = -max(rho, 1e-12) * ((1.0 / 6.0) + nu_tot)
    om_sig = 1.0 - sigma_hrr

    pxx = sigma_hrr * pxx_lbm + om_sig * (fd_scale * (2.0 * a11))
    pyy = sigma_hrr * pyy_lbm + om_sig * (fd_scale * (2.0 * a22))
    pzz = sigma_hrr * pzz_lbm + om_sig * (fd_scale * (2.0 * a33))
    pxy = sigma_hrr * pxy_lbm + om_sig * (fd_scale * (a12 + a21))
    pxz = sigma_hrr * pxz_lbm + om_sig * (fd_scale * (a13 + a31))
    pyz = sigma_hrr * pyz_lbm + om_sig * (fd_scale * (a23 + a32))

    tr_third = (pxx + pyy + pzz) / 3.0
    gam = 1.0 - omega

    f0_col = eq19[0] + gam * (-1.5 * tr_third)

    def add_both(pair_eq, f1_val):
        df = gam * f1_val
        return [pair_eq[0] + df, pair_eq[1] + df]

    col_ax6 = [
        add_both(eq_ax6[0], 0.25 * (pxx - tr_third)),
        add_both(eq_ax6[1], 0.25 * (pyy - tr_third)),
        add_both(eq_ax6[2], 0.25 * (pzz - tr_third)),
    ]
    b_xy = pxx + pyy - tr_third
    b_xz = pxx + pzz - tr_third
    b_yz = pyy + pzz - tr_third
    col_ed12 = [
        [add_both(eq_ed12[0][0], 0.125 * (b_xy + 2.0 * pxy)), add_both(eq_ed12[0][1], 0.125 * (b_xy - 2.0 * pxy))],
        [add_both(eq_ed12[1][0], 0.125 * (b_xz + 2.0 * pxz)), add_both(eq_ed12[1][1], 0.125 * (b_xz - 2.0 * pxz))],
        [add_both(eq_ed12[2][0], 0.125 * (b_yz + 2.0 * pyz)), add_both(eq_ed12[2][1], 0.125 * (b_yz - 2.0 * pyz))],
    ]
    return (omega, nu_sgs), (f0_col, col_ax6, col_ed12)


def shift3d_py(arr, dims, delta):
    nx, ny, nz = dims
    dx, dy, dz = delta
    out = [None] * len(arr)
    for ix in range(nx):
        sx = (ix + dx) % nx
        for iy in range(ny):
            sy = (iy + dy) % ny
            for iz in range(nz):
                sz = (iz + dz) % nz
                out[(ix * ny + iy) * nz + iz] = arr[(sx * ny + sy) * nz + sz]
    return out


def bounce_back_py(c19):
    f0, ax6, ed12 = c19
    b_ax = [[p[1], p[0]] for p in ax6]
    b_ed = [[[q[0][1], q[0][0]], [q[1][1], q[1][0]]] for q in ed12]
    return (f0, b_ax, b_ed)


def blend_cell19_py(c_a, c_b, rate):
    fa = flatten_cell19(c_a)
    fb = flatten_cell19(c_b)
    om = 1.0 - rate
    return unflatten_cell19([om * a + rate * b for a, b in zip(fa, fb)])


def blend_v3_py(ua, ub, rate):
    om = 1.0 - rate
    return [om * a + rate * b for a, b in zip(ua, ub)]


def stencil6_hpf_weight_py(uc, uxm, uxp, uym, uyp, uzm, uzp, grad_u):
    lap = [
        (uxp[j] - uc[j]) + (uxm[j] - uc[j]) + (uyp[j] - uc[j]) + (uym[j] - uc[j]) + (uzp[j] - uc[j]) + (uzm[j] - uc[j])
        for j in range(3)
    ]
    lap_sq = lap[0] * lap[0] + lap[1] * lap[1] + lap[2] * lap[2]
    grad_sq = sum(grad_u[r][c] * grad_u[r][c] for r in range(3) for c in range(3))
    w = lap_sq / (4.0 * grad_sq + 1.0e-12)
    return max(0.0, min(1.0, w))


def les4_step_py(state_grid, bc_grid, dims, nu0, hrr_sgs_cfg, u_inf, sponge_rate):
    c19_grid = [s[0] for s in state_grid]
    u_grid = [s[1] for s in state_grid]

    def stream_pair(d_plus, getter):
        dx, dy, dz = d_plus
        from_minus = shift3d_py(c19_grid, dims, (-dx, -dy, -dz))
        from_plus = shift3d_py(c19_grid, dims, (+dx, +dy, +dz))
        return [[getter(cm)[0], getter(cp)[1]] for cm, cp in zip(from_minus, from_plus)]

    ax_x = stream_pair((1, 0, 0), lambda c: c[1][0])
    ax_y = stream_pair((0, 1, 0), lambda c: c[1][1])
    ax_z = stream_pair((0, 0, 1), lambda c: c[1][2])

    xy_p = stream_pair((1, 1, 0), lambda c: c[2][0][0])
    xy_m = stream_pair((1, -1, 0), lambda c: c[2][0][1])
    xz_p = stream_pair((1, 0, 1), lambda c: c[2][1][0])
    xz_m = stream_pair((1, 0, -1), lambda c: c[2][1][1])
    yz_p = stream_pair((0, 1, 1), lambda c: c[2][2][0])
    yz_m = stream_pair((0, 1, -1), lambda c: c[2][2][1])

    uxm = shift3d_py(u_grid, dims, (-1, 0, 0))
    uxp = shift3d_py(u_grid, dims, (+1, 0, 0))
    uym = shift3d_py(u_grid, dims, (0, -1, 0))
    uyp = shift3d_py(u_grid, dims, (0, +1, 0))
    uzm = shift3d_py(u_grid, dims, (0, 0, -1))
    uzp = shift3d_py(u_grid, dims, (0, 0, +1))

    eq_inf = eq_cell19_py(1.0, u_inf)
    col_cfg = (nu0, hrr_sgs_cfg)
    next_grid = []

    for i in range(len(state_grid)):
        f_str = (
            c19_grid[i][0],
            [ax_x[i], ax_y[i], ax_z[i]],
            [[xy_p[i], xy_m[i]], [xz_p[i], xz_m[i]], [yz_p[i], yz_m[i]]],
        )
        grad_u = [
            [0.5 * (uxp[i][j] - uxm[i][j]) for j in range(3)],
            [0.5 * (uyp[i][j] - uym[i][j]) for j in range(3)],
            [0.5 * (uzp[i][j] - uzm[i][j]) for j in range(3)],
        ]
        hpf_w = stencil6_hpf_weight_py(u_grid[i], uxm[i], uxp[i], uym[i], uyp[i], uzm[i], uzp[i], grad_u)
        (_, u_loc), _ = les1_moments_eq_py(f_str)
        (_, nu_sgs), f_col = les3_hrr_collide_py(f_str, grad_u, col_cfg, sgs_scale=hpf_w)

        bc = bc_grid[i]
        if bc == 1:
            f_next = bounce_back_py(f_str)
            u_next = [0.0, 0.0, 0.0]
            nu_next = 0.0
        elif bc == 2:
            f_next = blend_cell19_py(f_col, eq_inf, sponge_rate)
            u_next = blend_v3_py(u_loc, u_inf, sponge_rate)
            nu_next = 0.0
        else:
            f_next = f_col
            u_next = u_loc
            nu_next = nu_sgs

        next_grid.append((f_next, u_next, nu_next))
    return next_grid


def les5_diagnostics_py(state_grid, bc_grid, nu0):
    mass = 0.0
    ke = 0.0
    max_ratio = 0.0
    mx = my = mz = 0.0
    inv_nu0 = 1.0 / max(nu0, 1e-12)
    for (c19, _, nu_sgs), bc in zip(state_grid, bc_grid):
        if bc == 1:
            continue
        (rho, u), _ = les1_moments_eq_py(c19)
        u2 = u[0] * u[0] + u[1] * u[1] + u[2] * u[2]
        ratio = max(nu_sgs, 0.0) * inv_nu0
        if ratio > max_ratio:
            max_ratio = ratio
        mass += rho
        ke += 0.5 * rho * u2
        mx += rho * u[0]
        my += rho * u[1]
        mz += rho * u[2]
    return (mass, (ke, max_ratio)), [mx, my, mz]


def les3_hrr_collide_wm_py(c19, grad_u, col_cfg, nu_wall_floor):
    nu0, (sigma_hrr, sgs_weights) = col_cfg
    (rho, u), eq19 = les1_moments_eq_py(c19)
    _, nu_sgs_raw = les2_vreman_wale_sgs_py(grad_u, sgs_weights)
    nu_sgs = max(nu_sgs_raw, nu_wall_floor)

    _, ax6, ed12 = c19
    _, eq_ax6, eq_ed12 = eq19
    ex = [(ax6[i][0] + ax6[i][1]) - (eq_ax6[i][0] + eq_ax6[i][1]) for i in range(3)]
    ep = [(ed12[k][0][0] + ed12[k][0][1]) - (eq_ed12[k][0][0] + eq_ed12[k][0][1]) for k in range(3)]
    em = [(ed12[k][1][0] + ed12[k][1][1]) - (eq_ed12[k][1][0] + eq_ed12[k][1][1]) for k in range(3)]
    es_xy, es_xz, es_yz = ep[0] + em[0], ep[1] + em[1], ep[2] + em[2]
    pxx_lbm = ex[0] + es_xy + es_xz
    pyy_lbm = ex[1] + es_xy + es_yz
    pzz_lbm = ex[2] + es_xz + es_yz
    pxy_lbm, pxz_lbm, pyz_lbm = ep[0] - em[0], ep[1] - em[1], ep[2] - em[2]

    nu_tot = nu0 + nu_sgs
    omega = 1.0 / (0.5 + 3.0 * nu_tot)
    a11, a12, a13 = grad_u[0]
    a21, a22, a23 = grad_u[1]
    a31, a32, a33 = grad_u[2]
    fd_scale = -max(rho, 1e-12) * ((1.0 / 6.0) + nu_tot)
    om_sig = 1.0 - sigma_hrr

    pxx = sigma_hrr * pxx_lbm + om_sig * (fd_scale * 2.0 * a11)
    pyy = sigma_hrr * pyy_lbm + om_sig * (fd_scale * 2.0 * a22)
    pzz = sigma_hrr * pzz_lbm + om_sig * (fd_scale * 2.0 * a33)
    pxy = sigma_hrr * pxy_lbm + om_sig * (fd_scale * (a12 + a21))
    pxz = sigma_hrr * pxz_lbm + om_sig * (fd_scale * (a13 + a31))
    pyz = sigma_hrr * pyz_lbm + om_sig * (fd_scale * (a23 + a32))

    tr_third = (pxx + pyy + pzz) / 3.0
    gam = 1.0 - omega
    f0_col = eq19[0] + gam * (-1.5 * tr_third)

    def add_both(pair_eq, f1_val):
        df = gam * f1_val
        return [pair_eq[0] + df, pair_eq[1] + df]

    col_ax6 = [
        add_both(eq_ax6[0], 0.25 * (pxx - tr_third)),
        add_both(eq_ax6[1], 0.25 * (pyy - tr_third)),
        add_both(eq_ax6[2], 0.25 * (pzz - tr_third)),
    ]
    b_xy, b_xz, b_yz = pxx + pyy - tr_third, pxx + pzz - tr_third, pyy + pzz - tr_third
    col_ed12 = [
        [add_both(eq_ed12[0][0], 0.125 * (b_xy + 2.0 * pxy)), add_both(eq_ed12[0][1], 0.125 * (b_xy - 2.0 * pxy))],
        [add_both(eq_ed12[1][0], 0.125 * (b_xz + 2.0 * pxz)), add_both(eq_ed12[1][1], 0.125 * (b_xz - 2.0 * pxz))],
        [add_both(eq_ed12[2][0], 0.125 * (b_yz + 2.0 * pyz)), add_both(eq_ed12[2][1], 0.125 * (b_yz - 2.0 * pyz))],
    ]
    return ((omega, nu_sgs), u), (f0_col, col_ax6, col_ed12)


def les4_sdf_step_py(state_grid, geom_grid, dims, nu0, hrr_sgs_cfg, u_inf, sponge_rate):
    c19_grid = [s[0] for s in state_grid]
    u_grid = [s[1] for s in state_grid]

    def stream_pair(d_plus, getter):
        dx, dy, dz = d_plus
        from_minus = shift3d_py(c19_grid, dims, (-dx, -dy, -dz))
        from_plus = shift3d_py(c19_grid, dims, (+dx, +dy, +dz))
        return [[getter(cm)[0], getter(cp)[1]] for cm, cp in zip(from_minus, from_plus)]

    ax_x = stream_pair((1, 0, 0), lambda c: c[1][0])
    ax_y = stream_pair((0, 1, 0), lambda c: c[1][1])
    ax_z = stream_pair((0, 0, 1), lambda c: c[1][2])

    xy_p = stream_pair((1, 1, 0), lambda c: c[2][0][0])
    xy_m = stream_pair((1, -1, 0), lambda c: c[2][0][1])
    xz_p = stream_pair((1, 0, 1), lambda c: c[2][1][0])
    xz_m = stream_pair((1, 0, -1), lambda c: c[2][1][1])
    yz_p = stream_pair((0, 1, 1), lambda c: c[2][2][0])
    yz_m = stream_pair((0, 1, -1), lambda c: c[2][2][1])

    uxm = shift3d_py(u_grid, dims, (-1, 0, 0))
    uxp = shift3d_py(u_grid, dims, (+1, 0, 0))
    uym = shift3d_py(u_grid, dims, (0, -1, 0))
    uyp = shift3d_py(u_grid, dims, (0, +1, 0))
    uzm = shift3d_py(u_grid, dims, (0, 0, -1))
    uzp = shift3d_py(u_grid, dims, (0, 0, +1))

    eq_inf = eq_cell19_py(1.0, u_inf)
    eq_zero = eq_cell19_py(1.0, [0.0, 0.0, 0.0])
    col_cfg = (nu0, hrr_sgs_cfg)
    next_grid = []

    for i in range(len(state_grid)):
        bc, phi = geom_grid[i]
        if bc == 1:
            next_grid.append((eq_zero, [0.0, 0.0, 0.0], 0.0))
            continue

        f_str = (
            c19_grid[i][0],
            [ax_x[i], ax_y[i], ax_z[i]],
            [[xy_p[i], xy_m[i]], [xz_p[i], xz_m[i]], [yz_p[i], yz_m[i]]],
        )
        if bc >= 3:
            (rho_self, u_self), _ = les1_moments_eq_py(c19_grid[i])
            p_ax = phi_ax_at_py(i, geom_grid, dims)
            n_hat = sdf_normal_from_phi6_py(p_ax)
            nbr6_u = ((uxm[i], uxp[i]), (uym[i], uyp[i]), (uzm[i], uzp[i]))
            u_ref, y_ref = sdf_outward_probe_from_nbr6_py(nbr6_u, u_self, phi, p_ax, n_hat)
            _, u_tan_mag = wall_tan_component_py(u_ref, n_hat)
            u_tau, u_tan1_target, nu_wall_floor, wm_blend = spalding_lbm_wall_state_py(u_tan_mag, y_ref, phi, nu0)
            u_slip = spalding_navier_slip_vel_py(u_self, n_hat, u_tau, u_tan1_target, phi, nu0 + nu_wall_floor, wm_blend)
            f_b, _ = bouzidi_cell_navier_slip_py(i, f_str, c19_grid[i], geom_grid, dims, rho_self, u_slip)
            (pxm, pxp), (pym, pyp), (pzm, pzp) = p_ax
            grad_u = [
                sdf_grad_axis_slip_py(uxm[i], uxp[i], phi, pxm, pxp, u_slip),
                sdf_grad_axis_slip_py(uym[i], uyp[i], phi, pym, pyp, u_slip),
                sdf_grad_axis_slip_py(uzm[i], uzp[i], phi, pzm, pzp, u_slip),
            ]
            ((_, nu_sgs), u_loc), f_col = les3_hrr_collide_wm_py(f_b, grad_u, col_cfg, nu_wall_floor)
        else:
            grad_u = [
                [0.5 * (uxp[i][j] - uxm[i][j]) for j in range(3)],
                [0.5 * (uyp[i][j] - uym[i][j]) for j in range(3)],
                [0.5 * (uzp[i][j] - uzm[i][j]) for j in range(3)],
            ]
            hpf_w = stencil6_hpf_weight_py(u_grid[i], uxm[i], uxp[i], uym[i], uyp[i], uzm[i], uzp[i], grad_u)
            (_, u_loc), _ = les1_moments_eq_py(f_str)
            (_, nu_sgs), f_col = les3_hrr_collide_py(f_str, grad_u, col_cfg, sgs_scale=hpf_w)

        if bc in (2, 4):
            f_next = blend_cell19_py(f_col, eq_inf, sponge_rate)
            u_next = blend_v3_py(u_loc, u_inf, sponge_rate)
            nu_next = 0.0
        else:
            f_next = f_col
            u_next = u_loc
            nu_next = nu_sgs
        next_grid.append((f_next, u_next, nu_next))
    return next_grid


def les5_sdf_diagnostics_py(state_grid, geom_grid, dims, nu0):
    c19_grid = [s[0] for s in state_grid]
    u_grid = [s[1] for s in state_grid]

    def stream_pair(d_plus, getter):
        dx, dy, dz = d_plus
        from_minus = shift3d_py(c19_grid, dims, (-dx, -dy, -dz))
        from_plus = shift3d_py(c19_grid, dims, (+dx, +dy, +dz))
        return [[getter(cm)[0], getter(cp)[1]] for cm, cp in zip(from_minus, from_plus)]

    ax_x = stream_pair((1, 0, 0), lambda c: c[1][0])
    ax_y = stream_pair((0, 1, 0), lambda c: c[1][1])
    ax_z = stream_pair((0, 0, 1), lambda c: c[1][2])
    xy_p = stream_pair((1, 1, 0), lambda c: c[2][0][0])
    xy_m = stream_pair((1, -1, 0), lambda c: c[2][0][1])
    xz_p = stream_pair((1, 0, 1), lambda c: c[2][1][0])
    xz_m = stream_pair((1, 0, -1), lambda c: c[2][1][1])
    yz_p = stream_pair((0, 1, 1), lambda c: c[2][2][0])
    yz_m = stream_pair((0, 1, -1), lambda c: c[2][2][1])

    uxm = shift3d_py(u_grid, dims, (-1, 0, 0))
    uxp = shift3d_py(u_grid, dims, (+1, 0, 0))
    uym = shift3d_py(u_grid, dims, (0, -1, 0))
    uyp = shift3d_py(u_grid, dims, (0, +1, 0))
    uzm = shift3d_py(u_grid, dims, (0, 0, -1))
    uzp = shift3d_py(u_grid, dims, (0, 0, +1))

    mass = ke = max_ratio = 0.0
    mx = my = mz = 0.0
    fx = fy = fz = 0.0
    inv_nu0 = 1.0 / max(nu0, 1e-12)
    for i, ((c19, _, nu_sgs), (bc, phi)) in enumerate(zip(state_grid, geom_grid)):
        if bc == 1:
            continue
        (rho, u), _ = les1_moments_eq_py(c19)
        u2 = u[0] * u[0] + u[1] * u[1] + u[2] * u[2]
        ratio = max(nu_sgs, 0.0) * inv_nu0
        if ratio > max_ratio:
            max_ratio = ratio
        mass += rho
        ke += 0.5 * rho * u2
        mx += rho * u[0]
        my += rho * u[1]
        mz += rho * u[2]
        if bc >= 3:
            f_str = (
                c19[0],
                [ax_x[i], ax_y[i], ax_z[i]],
                [[xy_p[i], xy_m[i]], [xz_p[i], xz_m[i]], [yz_p[i], yz_m[i]]],
            )
            p_ax = phi_ax_at_py(i, geom_grid, dims)
            n_hat = sdf_normal_from_phi6_py(p_ax)
            nbr6_u = ((uxm[i], uxp[i]), (uym[i], uyp[i]), (uzm[i], uzp[i]))
            u_ref, y_ref = sdf_outward_probe_from_nbr6_py(nbr6_u, u, phi, p_ax, n_hat)
            _, u_tan_mag = wall_tan_component_py(u_ref, n_hat)
            u_tau, u_tan1_target, nu_wall_floor, wm_blend = spalding_lbm_wall_state_py(u_tan_mag, y_ref, phi, nu0)
            u_slip = spalding_navier_slip_vel_py(u, n_hat, u_tau, u_tan1_target, phi, nu0 + nu_wall_floor, wm_blend)
            fw = bouzidi_force_cell_slip_deltap_py(i, f_str, c19, geom_grid, dims, rho, u_slip)
            fx += fw[0]
            fy += fw[1]
            fz += fw[2]
    return ((mass, (ke, max_ratio)), [mx, my, mz]), [fx, fy, fz]


# =============================================================================
# 2. Build `lam_les/problems.json` Verification Test Suite
# =============================================================================

def make_perturbed_cell19(rng, rho, u, amp=0.008):
    base = flatten_cell19(eq_cell19_py(rho, u))
    pert = [max(1e-5, v + amp * rng.uniform(-1.0, 1.0) * (0.2 if i > 0 else 1.0)) for i, v in enumerate(base)]
    return unflatten_cell19(pert)


def generate_problems():
    os.makedirs(LES_DIR, exist_ok=True)
    rng = random.Random(202612)

    c_a = make_perturbed_cell19(rng, 1.015, [0.072, -0.018, 0.024])
    c_b = make_perturbed_cell19(rng, 0.988, [-0.035, 0.061, -0.012])

    (rho_a, u_a), eq_a = les1_moments_eq_py(c_a)
    (rho_b, u_b), eq_b = les1_moments_eq_py(c_b)

    # 3x3 velocity-gradient tensors for @les2 and @les3
    grad_turb = [
        [0.014, -0.021, 0.009],
        [0.027, -0.008, -0.016],
        [-0.011, 0.019, -0.006],
    ]
    # Pure planar wall shear: du_x / dy = 0.045, all other partials = 0 -> exact 0 SGS eddy viscosity!
    grad_shear = [
        [0.0, 0.0, 0.0],
        [0.045, 0.0, 0.0],
        [0.0, 0.0, 0.0],
    ]
    grad_zero = [
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
    ]

    sgs_t1 = les2_vreman_wale_sgs_py(grad_turb, (0.07225, 0.0))
    sgs_t2 = les2_vreman_wale_sgs_py(grad_shear, (0.07225, 0.105625))
    sgs_t3 = les2_vreman_wale_sgs_py(grad_turb, (0.0, 0.105625))
    sgs_t4 = les2_vreman_wale_sgs_py(grad_zero, (0.07225, 0.105625))

    assert sgs_t2[1] == 0.0, f"Expected exact zero SGS in pure planar shear, got {sgs_t2}"
    assert sgs_t4[1] == 0.0, f"Expected exact zero SGS in quiescent fluid, got {sgs_t4}"

    # Verify spectral scale-selectivity properties of `stencil6_hpf_weight_py`:
    #   1) Linear shear / uniform velocity -> exact 0.0
    #   2) Smooth resolved 1D wave k*dx = pi/16 -> ~(k*dx)^2 / 4 = 0.00964 (strictly << 1)
    #   3) Grid-cutoff 1D wave k*dx = pi/2 -> exact 1.0 saturation
    #   4) Quiescent zero-velocity safety -> exact 0.0
    z3 = [0.0, 0.0, 0.0]
    w_lin = stencil6_hpf_weight_py([0.0625, 0.0, 0.0], [0.0625, 0.0, 0.0], [0.0625, 0.0, 0.0], [0.046875, 0.0, 0.0], [0.078125, 0.0, 0.0], [0.0625, 0.0, 0.0], [0.0625, 0.0, 0.0], [[0.0, 0.0, 0.0], [0.015625, 0.0, 0.0], [0.0, 0.0, 0.0]])
    assert w_lin == 0.0, f"Expected exact 0 HPF weight on linear shear, got {w_lin}"
    assert stencil6_hpf_weight_py(z3, z3, z3, z3, z3, z3, z3, grad_zero) == 0.0
    k_lo = math.pi / 16.0
    u_lo_c = [0.08 * math.cos(0.3), 0.0, 0.0]
    u_lo_p = [0.08 * math.cos(0.3 + k_lo), 0.0, 0.0]
    u_lo_m = [0.08 * math.cos(0.3 - k_lo), 0.0, 0.0]
    g_lo = [[0.5 * (u_lo_p[0] - u_lo_m[0]), 0.0, 0.0], z3, z3]
    w_lo = stencil6_hpf_weight_py(u_lo_c, u_lo_m, u_lo_p, u_lo_c, u_lo_c, u_lo_c, u_lo_c, g_lo)
    assert 0.005 < w_lo < 0.25, f"Expected small smooth-mode HPF weight, got {w_lo}"
    k_hi = 0.5 * math.pi
    u_hi_c = [0.08 * math.cos(0.3), 0.0, 0.0]
    u_hi_p = [0.08 * math.cos(0.3 + k_hi), 0.0, 0.0]
    u_hi_m = [0.08 * math.cos(0.3 - k_hi), 0.0, 0.0]
    g_hi = [[0.5 * (u_hi_p[0] - u_hi_m[0]), 0.0, 0.0], z3, z3]
    w_hi = stencil6_hpf_weight_py(u_hi_c, u_hi_m, u_hi_p, u_hi_c, u_hi_c, u_hi_c, u_hi_c, g_hi)
    assert w_hi == 1.0, f"Expected grid-cutoff HPF weight saturation to 1.0, got {w_hi}"

    col_cfg_1 = (0.0001, (1.0, (0.07225, 0.0)))
    col_cfg_2 = (0.00015, (0.98, (0.07225, 0.0)))
    col_cfg_3 = (0.00015, (0.98, (0.0, 0.105625)))
    col_out_1 = les3_hrr_collide_py(c_a, grad_turb, col_cfg_1)
    col_out_2 = les3_hrr_collide_py(c_a, grad_turb, col_cfg_2)
    col_out_3 = les3_hrr_collide_py(c_b, grad_turb, col_cfg_3)

    # 3D test lattice A (4 x 3 x 3 = 36 cells): mixed fluid + solid bounce-back + sponge under HRR + Vreman
    dims = (4, 3, 3)
    nu0 = 0.00015
    u_inf = [0.075, 0.0, 0.018]
    sponge_rate = 0.25
    hrr_vreman = (0.98, (0.07225, 0.0))
    hrr_wale = (0.98, (0.0, 0.105625))

    state_a = []
    bc_a = []
    state_b = []
    bc_b = []
    for ix in range(dims[0]):
        for iy in range(dims[1]):
            for iz in range(dims[2]):
                if ix == 0:
                    bc = 2
                elif ix == 2 and iy == 1 and iz == 1:
                    bc = 1
                else:
                    bc = 0
                u_cell = (
                    [0.0, 0.0, 0.0]
                    if bc == 1
                    else [
                        0.07 + 0.012 * math.sin(ix + iy),
                        0.016 * math.cos(iz + ix),
                        0.021 * math.sin(iy - iz),
                    ]
                )
                c19 = make_perturbed_cell19(rng, 1.0 + 0.01 * math.cos(ix + iz), u_cell, amp=0.004)
                state_a.append((c19, u_cell, 0.0003 * (1 if bc == 0 else 0)))
                bc_a.append(bc)

                # Case B: Periodic Taylor-Green-like interior box (all bc = 0) under WALE
                kx = 2.0 * math.pi * ix / dims[0]
                ky = 2.0 * math.pi * iy / dims[1]
                kz = 2.0 * math.pi * iz / dims[2]
                u_tg = [
                    0.08 * math.sin(kx) * math.cos(ky) * math.cos(kz),
                    -0.08 * math.cos(kx) * math.sin(ky) * math.cos(kz),
                    0.015 * math.cos(kx) * math.cos(ky) * math.sin(kz),
                ]
                c19_b = make_perturbed_cell19(rng, 1.0 + 0.005 * math.cos(2.0 * kx), u_tg, amp=0.002)
                state_b.append((c19_b, u_tg, 0.0))
                bc_b.append(0)

    next_a = les4_step_py(state_a, bc_a, dims, nu0, hrr_vreman, u_inf, sponge_rate)
    next_b = les4_step_py(state_b, bc_b, dims, nu0, hrr_wale, [0.0, 0.0, 0.0], 0.0)

    diag_a = les5_diagnostics_py(next_a, bc_a, nu0)
    diag_b = les5_diagnostics_py(next_b, bc_b, nu0)

    def j_col_cfg(cfg):
        n0, (sig, (cv, cw)) = cfg
        return jpair(float(n0), jpair(float(sig), jpair(float(cv), float(cw))))

    def j_static_ctx(bcs, dm, n0, hs_cfg, uinf, sp_rate):
        sig, (cv, cw) = hs_cfg
        return jpair(
            [jint(b) for b in bcs],
            jpair(
                jtuple([jint(d) for d in dm]),
                jpair(
                    float(n0),
                    jpair(
                        jpair(float(sig), jpair(float(cv), float(cw))),
                        jpair(j_v3(uinf), float(sp_rate)),
                    ),
                ),
            ),
        )

    def j_sdf_static_ctx(geom, dm, n0, hs_cfg, uinf, sp_rate):
        sig, (cv, cw) = hs_cfg
        return jpair(
            [jpair(jint(b), float(p)) for b, p in geom],
            jpair(
                jtuple([jint(d) for d in dm]),
                jpair(
                    float(n0),
                    jpair(
                        jpair(float(sig), jpair(float(cv), float(cw))),
                        jpair(j_v3(uinf), float(sp_rate)),
                    ),
                ),
            ),
        )

    # SDF-Brick & Hybrid Craft Curved-Wall Bouzidi test fixtures
    bk, foils4, pose = make_test_brick_and_craft()
    sdf_dims = (6, 4, 4)
    sdf_origin = (-0.42, -0.28, -0.34)
    sdf_dx = 0.14
    sponge_96 = [2 if ix == 0 else 0 for ix in range(sdf_dims[0]) for _ in range(sdf_dims[1]) for _ in range(sdf_dims[2])]
    geom_brick = sample_two_level_geom_py(bk, pose, sdf_dims, sdf_origin, sdf_dx, sponge_96)
    geom_craft = sample_two_level_craft_geom_py(bk, pose, foils4, sdf_dims, sdf_origin, sdf_dx, sponge_96)
    assert any(b == 1 for b, _ in geom_brick) and any(b == 3 for b, _ in geom_brick)
    assert any(b == 1 for b, _ in geom_craft) and any(b == 3 for b, _ in geom_craft)

    # Off-center curved sphere + 1-cell gap SDF on 5x4x4 lattice hitting q < 0.5, q >= 0.5, and gap fallback
    gap_dims = (5, 4, 4)
    phi_gap = []
    sponge_gap = []
    for ix in range(gap_dims[0]):
        for iy in range(gap_dims[1]):
            for iz in range(gap_dims[2]):
                d1 = math.sqrt((ix - 1.85) ** 2 + (iy - 1.35) ** 2 + (iz - 1.65) ** 2) - 0.92
                d2 = math.sqrt((ix - 3.70) ** 2 + (iy - 1.35) ** 2 + (iz - 1.65) ** 2) - 0.55
                phi_gap.append(min(d1, d2))
                sponge_gap.append(2 if ix == 0 else 0)
    geom_gap = build_sdf_geom_from_phi_py(phi_gap, sponge_gap, gap_dims)
    assert any(b == 1 for b, _ in geom_gap) and any(b == 3 for b, _ in geom_gap) and any(b == 0 for b, _ in geom_gap)

    state_gap = []
    for i, (bc, _) in enumerate(geom_gap):
        ix = i // (gap_dims[1] * gap_dims[2])
        iy = (i // gap_dims[2]) % gap_dims[1]
        iz = i % gap_dims[2]
        if bc == 1:
            state_gap.append((eq_cell19_py(1.0, [0.0, 0.0, 0.0]), [0.0, 0.0, 0.0], 0.0))
        else:
            u_c = [0.065 + 0.01 * math.sin(ix + iy), 0.012 * math.cos(iz + ix), 0.018 * math.sin(iy - iz)]
            c19 = make_perturbed_cell19(rng, 1.0 + 0.008 * math.cos(ix + iz), u_c, amp=0.003)
            state_gap.append((c19, u_c, 0.0002))

    state_brick = []
    state_rest = []
    eq_rest = eq_cell19_py(1.0, [0.0, 0.0, 0.0])
    for i, (bc, _) in enumerate(geom_brick):
        ix = i // (sdf_dims[1] * sdf_dims[2])
        iy = (i // sdf_dims[2]) % sdf_dims[1]
        iz = i % sdf_dims[2]
        state_rest.append((eq_rest, [0.0, 0.0, 0.0], 0.0))
        if bc == 1:
            state_brick.append((eq_rest, [0.0, 0.0, 0.0], 0.0))
        else:
            u_c = [0.072 + 0.01 * math.cos(iy + iz), -0.011 * math.sin(ix), 0.015 * math.cos(ix - iz)]
            c19 = make_perturbed_cell19(rng, 1.0 + 0.006 * math.sin(ix + iy), u_c, amp=0.0025)
            state_brick.append((c19, u_c, 0.00025))

    next_gap = les4_sdf_step_py(state_gap, geom_gap, gap_dims, nu0, hrr_vreman, u_inf, sponge_rate)
    next_brick = les4_sdf_step_py(state_brick, geom_brick, sdf_dims, nu0, hrr_wale, u_inf, sponge_rate)
    diag_sdf_rest = les5_sdf_diagnostics_py(state_rest, geom_brick, sdf_dims, nu0)
    diag_sdf_flow = les5_sdf_diagnostics_py(next_gap, geom_gap, gap_dims, nu0)
    assert max(abs(x) for x in diag_sdf_rest[1]) < 1e-12, f"Expected exact zero force at rest, got {diag_sdf_rest[1]}"

    problems = [
        {
            "id": "les1_d3q19_moments_eq",
            "title": "D3Q19 Macroscopic Moments & 2nd-Order Hermite Equilibrium",
            "effect": "cell19 -- ((rho, (ux, (uy, uz))), eq_cell19)",
            "description": "Computes density rho, 3D velocity u, and 2nd-order D3Q19 equilibrium populations.",
            "max_dispatches": 1,
            "max_w_dyn": 155.0,
            "tests": [
                {"in": [j_cell19(*c_a)], "out": jpair(jpair(rho_a, j_v3(u_a)), j_cell19(*eq_a))},
                {"in": [j_cell19(*c_b)], "out": jpair(jpair(rho_b, j_v3(u_b)), j_cell19(*eq_b))},
            ],
        },
        {
            "id": "les2_vreman_wale_sgs",
            "title": "Scale-Normalized Vreman (2004) & WALE (1999) Subgrid-Scale Eddy Viscosity",
            "effect": "grad_u3x3 sgs_weights -- ((nu_vreman_unit, nu_wale_unit), nu_sgs)",
            "description": "Evaluates float32-safe scale-normalized Vreman and WALE tensor invariants from the 3x3 velocity-gradient tensor, vanishing identically in pure laminar planar shear.",
            "max_dispatches": 1,
            "max_w_dyn": 265.0,
            "tests": [
                {
                    "in": [j_m3(grad_turb), jpair(0.07225, 0.0)],
                    "out": jpair(jpair(sgs_t1[0][0], sgs_t1[0][1]), sgs_t1[1]),
                },
                {
                    "in": [j_m3(grad_shear), jpair(0.07225, 0.105625)],
                    "out": jpair(jpair(sgs_t2[0][0], sgs_t2[0][1]), sgs_t2[1]),
                },
                {
                    "in": [j_m3(grad_turb), jpair(0.0, 0.105625)],
                    "out": jpair(jpair(sgs_t3[0][0], sgs_t3[0][1]), sgs_t3[1]),
                },
                {
                    "in": [j_m3(grad_zero), jpair(0.07225, 0.105625)],
                    "out": jpair(jpair(sgs_t4[0][0], sgs_t4[0][1]), sgs_t4[1]),
                },
            ],
        },
        {
            "id": "les3_hrr_d3q19_collide",
            "title": "Hybrid Regularized Hermite D3Q19 Collision With Algebraic SGS Closure",
            "effect": "cell19 grad_u3x3 col_cfg -- ((omega_eff, nu_sgs), collided_cell19)",
            "description": "Blends projected D3Q19 non-equilibrium stress Pi_neq with Chapman-Enskog central-difference strain stress via sigma_hrr and collides with Vreman/WALE effective relaxation rate.",
            "max_dispatches": 1,
            "max_w_dyn": 455.0,
            "tests": [
                {
                    "in": [j_cell19(*c_a), j_m3(grad_turb), j_col_cfg(col_cfg_1)],
                    "out": jpair(jpair(col_out_1[0][0], col_out_1[0][1]), j_cell19(*col_out_1[1])),
                },
                {
                    "in": [j_cell19(*c_a), j_m3(grad_turb), j_col_cfg(col_cfg_2)],
                    "out": jpair(jpair(col_out_2[0][0], col_out_2[0][1]), j_cell19(*col_out_2[1])),
                },
                {
                    "in": [j_cell19(*c_b), j_m3(grad_turb), j_col_cfg(col_cfg_3)],
                    "out": jpair(jpair(col_out_3[0][0], col_out_3[0][1]), j_cell19(*col_out_3[1])),
                },
            ],
        },
        {
            "id": "les4_d3q19_les_step",
            "title": "Fused 3D GPU D3Q19 + Vreman/WALE LES Time-Stepper",
            "effect": "state_grid static_ctx -- next_state_grid",
            "description": "Streams all 19 D3Q19 populations + 6 neighbor velocity vectors via zero-copy shift3d, evaluates 3D central-difference velocity gradients, applies solid bounce-back & sponge BCs, and collides via HRR-LBM + Vreman/WALE SGS.",
            "max_dispatches": 1,
            "max_w_dyn": 520.0,
            "tests": [
                {
                    "in": [
                        [j_state_cell(*s) for s in state_a],
                        j_static_ctx(bc_a, dims, nu0, hrr_vreman, u_inf, sponge_rate),
                    ],
                    "out": [j_state_cell(*s) for s in next_a],
                },
                {
                    "in": [
                        [j_state_cell(*s) for s in state_b],
                        j_static_ctx(bc_b, dims, nu0, hrr_wale, [0.0, 0.0, 0.0], 0.0),
                    ],
                    "out": [j_state_cell(*s) for s in next_b],
                },
            ],
        },
        {
            "id": "les5_flow_diagnostics",
            "title": "3D LES Conservation, Kinetic Energy, Peak SGS Ratio & Momentum Reduction",
            "effect": "state_grid bc_grid nu0 -- ((fluid_mass, (kinetic_energy, max_eddy_ratio)), (mom_x, (mom_y, mom_z)))",
            "description": "Reduces total fluid mass, integrated 3D kinetic energy, peak nu_sgs / nu_0 eddy-viscosity ratio, and 3D hydrodynamic momentum across fluid cells.",
            "max_dispatches": 3,
            "max_w_dyn": 80.0,
            "tests": [
                {
                    "in": [
                        [j_state_cell(*s) for s in next_a],
                        [jint(b) for b in bc_a],
                        nu0,
                    ],
                    "out": jpair(jpair(diag_a[0][0], jpair(diag_a[0][1][0], diag_a[0][1][1])), j_v3(diag_a[1])),
                },
                {
                    "in": [
                        [j_state_cell(*s) for s in next_b],
                        [jint(b) for b in bc_b],
                        nu0,
                    ],
                    "out": jpair(jpair(diag_b[0][0], jpair(diag_b[0][1][0], diag_b[0][1][1])), j_v3(diag_b[1])),
                },
            ],
        },
        {
            "id": "les0_sdf_two_level_geom",
            "title": "Two-Level SDFBrick Rasterization & Wall-Shell Tagging for Curved-Wall LES",
            "effect": "pool slots coarse brick_dims brick_geom pose dims grid_origin dx_phys sponge_mask -- geom_grid",
            "description": "Samples a format-v2 two-level sparse-fine + coarse SDF brick into lattice-unit (bc, phiLat) cells with wall-adjacent shell tagging.",
            "max_dispatches": 3,
            "max_w_dyn": 526.0,
            "tests": [
                {
                    "in": [
                        [float(x) for x in bk["pool_f64"]],
                        [jint(int(s)) for s in bk["slots"]],
                        [float(x) for x in bk["coarse_f64"]],
                        pack_two_level_dims(bk),
                        pack_two_level_geom(bk),
                        pack_pose(*pose),
                        jtuple([jint(d) for d in sdf_dims]),
                        j_v3(sdf_origin),
                        sdf_dx,
                        [jint(s) for s in sponge_96],
                    ],
                    "out": [jpair(jint(b), float(p)) for b, p in geom_brick],
                },
            ],
        },
        {
            "id": "les0_sdf_two_level_craft_geom",
            "title": "Hybrid Two-Level SDFBrick + 4x Analytic H105 Foil Geometry Builder for LES",
            "effect": "pool slots coarse brick_dims brick_geom pose foils dims grid_origin dx_phys sponge_mask -- geom_grid",
            "description": "Composes a two-level SDF brick hull with up to 4 analytic 3D H105 hydrofoils/struts via CSG into lattice-unit (bc, phiLat) cells.",
            "max_dispatches": 3,
            "max_w_dyn": 4400.0,
            "tests": [
                {
                    "in": [
                        [float(x) for x in bk["pool_f64"]],
                        [jint(int(s)) for s in bk["slots"]],
                        [float(x) for x in bk["coarse_f64"]],
                        pack_two_level_dims(bk),
                        pack_two_level_geom(bk),
                        pack_pose(*pose),
                        [pack_foil3d(f) for f in foils4],
                        jtuple([jint(d) for d in sdf_dims]),
                        j_v3(sdf_origin),
                        sdf_dx,
                        [jint(s) for s in sponge_96],
                    ],
                    "out": [jpair(jint(b), float(p)) for b, p in geom_craft],
                },
            ],
        },
        {
            "id": "les4_sdf_d3q19_les_step",
            "title": "Fused 3D GPU Curved-Wall Bouzidi D3Q19 + Vreman/WALE LES Time-Stepper",
            "effect": "state_grid static_ctx -- next_state_grid",
            "description": "Streams D3Q19 populations with sub-cell Bouzidi (2001) interpolated bounce-back and SDF-aware wall velocity gradients on bc >= 3 cells.",
            "max_dispatches": 1,
            "max_w_dyn": 1120.0,
            "tests": [
                {
                    "in": [
                        [j_state_cell(*s) for s in state_gap],
                        j_sdf_static_ctx(geom_gap, gap_dims, nu0, hrr_vreman, u_inf, sponge_rate),
                    ],
                    "out": [j_state_cell(*s) for s in next_gap],
                },
                {
                    "in": [
                        [j_state_cell(*s) for s in state_brick],
                        j_sdf_static_ctx(geom_brick, sdf_dims, nu0, hrr_wale, u_inf, sponge_rate),
                    ],
                    "out": [j_state_cell(*s) for s in next_brick],
                },
            ],
        },
        {
            "id": "les5_sdf_diagnostics",
            "title": "3D SDF-LES Conservation, Kinetic Energy & Bouzidi Momentum-Exchange Force Reduction",
            "effect": "state_grid geom_grid dims nu0 -- (((mass, (ke, max_ratio)), mom), force)",
            "description": "Reduces fluid conservation diagnostics and exact curved-wall Bouzidi momentum-exchange hydrodynamic force (Fx, Fy, Fz).",
            "max_dispatches": 3,
            "max_w_dyn": 450.0,
            "tests": [
                {
                    "in": [
                        [j_state_cell(*s) for s in state_rest],
                        [jpair(jint(b), float(p)) for b, p in geom_brick],
                        jtuple([jint(d) for d in sdf_dims]),
                        nu0,
                    ],
                    "out": jpair(
                        jpair(jpair(diag_sdf_rest[0][0][0], jpair(diag_sdf_rest[0][0][1][0], diag_sdf_rest[0][0][1][1])), j_v3(diag_sdf_rest[0][1])),
                        j_v3(diag_sdf_rest[1]),
                    ),
                },
                {
                    "in": [
                        [j_state_cell(*s) for s in next_gap],
                        [jpair(jint(b), float(p)) for b, p in geom_gap],
                        jtuple([jint(d) for d in gap_dims]),
                        nu0,
                    ],
                    "out": jpair(
                        jpair(jpair(diag_sdf_flow[0][0][0], jpair(diag_sdf_flow[0][0][1][0], diag_sdf_flow[0][0][1][1])), j_v3(diag_sdf_flow[0][1])),
                        j_v3(diag_sdf_flow[1]),
                    ),
                },
            ],
        },
    ]

    out_path = os.path.join(LES_DIR, "problems.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(problems, f, indent=2)
    n_tests = sum(len(p["tests"]) for p in problems)
    print(f"Wrote {out_path} ({len(problems)} 3D D3Q19-LES milestones, {n_tests} test cases)!")


if __name__ == "__main__":
    generate_problems()
