#!/usr/bin/env python3
"""
64-bit Reference Oracle & Deterministic 3D Fixture Generator for `lam_seakeeping/seakeeping.lay`
(generates `lam_seakeeping/problems.json` only; `.lam`/`.lay` sources are hand-written).

3D 6-DOF Two-Phase Free-Surface Seakeeping Solver (2-Pass Volume-Fraction-Aware Zalesak-MULES +
3D CICSAM VOF + Analytic 3D SE(3) Quaternion Wigley/Chine Hull SDF 5x5 Sampled Cut-Cell Face
Openings + 2nd-Order TVD Lax-Wendroff Momentum + Vreman/Spalding Wall Law + Directional Oblique
2nd-Order Stokes Wave-Maker / Absorbing Beach + Exact FVM-Telescoping 6-Wrench Reducer).

Cell Layout (17 floats):
  Cell = (((Complex(alpha, nu_t), bc), Complex(phi, chi)), (pos, (vel, (Vec3(p_rgh, p_prev, rhs), open))))
  Tuple indices:
    0: alpha, 1: nu_t, 2: bc, 3: phi, 4: chi,
    5: x, 6: y, 7: z,
    8: u, 9: v, 10: w,
    11: p_rgh, 12: p_prev, 13: rhs,
    14: open_x, 15: open_y, 16: open_z
"""
import json
import math
import os
import random
import sys
import tempfile
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sdf_brick_py import bake_analytic_hull_brick, sample_brick_phi_py
from gen_lam_interfoam import cut_mg_coarse_shapes_j, cut_mg_solve_periodic_5s_py

RHO_A = 1.2
DRHO = 998.8
RHO_W = 1000.0
MU_A = 1.8e-5
DMU = 9.82e-4
GRAV = 9.81


def jint(n):
    return {"int": int(n)}


def jpair(a, b):
    return {"pair": [a, b]}


def j_dims(dims):
    nx, ny, nz = dims
    return jpair(jint(nx), jpair(jint(ny), jint(nz)))


def euler_zyx_to_quat(roll, pitch, yaw):
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    qw = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    n = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    return (qw / n, qx / n, qy / n, qz / n)


def quat_to_rot_transpose(qw, qx, qy, qz):
    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz
    r1 = (1.0 - 2.0 * (yy + zz), 2.0 * (xy + wz), 2.0 * (xz - wy))
    r2 = (2.0 * (xy - wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz + wx))
    r3 = (2.0 * (xz + wy), 2.0 * (yz - wx), 1.0 - 2.0 * (xx + yy))
    return (r1, r2, r3)


def j_cfg(cfg):
    (
        dt, dx, u_inf, c_alpha, omega_j, beta_hb,
        w_amp, w_kx, w_ky, w_om0, w_phase, w_h,
        L_h, B_h, T_h, F_h, chine, eps_sdf,
        x_cg, y_cg, z_cg, qw, qx, qy, qz,
        vx_cg, vy_cg, vz_cg, wx, wy, wz,
    ) = [float(v) for v in cfg]
    sim6 = jpair(jpair(dt, dx), jpair(jpair(u_inf, c_alpha), jpair(omega_j, beta_hb)))
    wave6 = jpair(
        jpair(jpair(w_amp, jpair(w_kx, w_ky)), jpair(w_om0, w_phase)),
        w_h,
    )
    geom6 = jpair(jpair(jpair(L_h, B_h), jpair(T_h, F_h)), jpair(chine, eps_sdf))
    pose7 = jpair(
        jpair(x_cg, jpair(y_cg, z_cg)),
        jpair(jpair(qw, qx), jpair(qy, qz)),
    )
    vel6 = jpair(
        jpair(vx_cg, jpair(vy_cg, vz_cg)),
        jpair(wx, jpair(wy, wz)),
    )
    hull19 = jpair(geom6, jpair(pose7, vel6))
    return jpair(jpair(sim6, wave6), hull19)


def j_cell(c):
    alpha, nu_t, bc, phi, chi, x, y, z, u, v, w, p_rgh, p_prev, rhs, ox, oy, oz = [float(val) for val in c]
    meta3 = jpair(jpair(alpha, nu_t), bc)
    left = jpair(meta3, jpair(phi, chi))
    pos3 = jpair(x, jpair(y, z))
    vel3 = jpair(u, jpair(v, w))
    p3 = jpair(p_rgh, jpair(p_prev, rhs))
    open3 = jpair(ox, jpair(oy, oz))
    return jpair(left, jpair(pos3, jpair(vel3, jpair(p3, open3))))


def clamp_py(x, lo, hi):
    return min(max(x, lo), hi)


def lerp_py(a, b, t):
    return a + (b - a) * t


def rho_of(a):
    return RHO_A + DRHO * a


def gz_of(z):
    return GRAV * z


def is_atm_of(bc):
    return 1.0 if bc < -1.75 else 0.0


def is_fluid_dom_of(bc):
    return 1.0 if bc > -1.125 else 0.0


def not_wall_of(bc):
    return is_fluid_dom_of(bc) + is_atm_of(bc)


def sp_in_of(bc):
    return clamp_py(bc, 0.0, 1.0)


def sp_out_of(bc):
    return is_fluid_dom_of(bc) * clamp_py(-bc, 0.0, 1.0)


def sk_is_act_phi(phi, bc, dx):
    if is_fluid_dom_of(bc) > 0.5:
        return 1.0 if phi > -0.45 * dx else 0.0
    return not_wall_of(bc)


def sk_is_act(c, dx):
    return sk_is_act_phi(c[3], c[2], dx)


def sk_cell_vol_frac(chi):
    return max(1.0 - chi, 0.10)


def sk_open(c_l, ax):
    return c_l[14 + ax]


def sk_face_open_vof(c_l, c_r, dx, ax):
    a_l = is_fluid_dom_of(c_l[2]) * sk_is_act(c_l, dx)
    a_r = is_fluid_dom_of(c_r[2]) * sk_is_act(c_r, dx)
    return a_l * a_r * sk_open(c_l, ax)


def sk_face_open_p(c_l, c_r, dx, ax):
    a_l = not_wall_of(c_l[2]) * sk_is_act(c_l, dx)
    a_r = not_wall_of(c_r[2]) * sk_is_act(c_r, dx)
    return a_l * a_r * sk_open(c_l, ax)


def sk_face_hull_ap(c_l, c_r, dx, ax):
    op_tank = not_wall_of(c_l[2]) * not_wall_of(c_r[2])
    return op_tank - sk_face_open_p(c_l, c_r, dx, ax)


def sk_smoothstep_chi(phi, eps_sdf):
    sig = clamp_py(0.5 - phi / (2.0 * eps_sdf), 0.0, 1.0)
    return sig * sig * (3.0 - 2.0 * sig)


def shift3d_grid(grid, dims, delta):
    nx, ny, nz = dims
    dx, dy, dz = delta
    out = [None] * len(grid)
    for ix in range(nx):
        sx = (ix + dx) % nx
        for iy in range(ny):
            sy = (iy + dy) % ny
            for iz in range(nz):
                sz = (iz + dz) % nz
                out[(ix * ny + iy) * nz + iz] = grid[(sx * ny + sy) * nz + sz]
    return out


def hull_body_vel_py(x, y, z, cfg):
    x_cg, y_cg, z_cg = cfg[18], cfg[19], cfg[20]
    vx_cg, vy_cg, vz_cg, wx, wy, wz = cfg[25:31]
    dx_r = x - x_cg
    dy_r = y - y_cg
    dz_r = z - z_cg
    return (
        vx_cg + (wy * dz_r - wz * dy_r),
        vy_cg + (wz * dx_r - wx * dz_r),
        vz_cg + (wx * dy_r - wy * dx_r),
    )


def hull_sdf_phi_body_py(xb, yb, zb, cfg):
    L_h, B_h, T_h, F_h, chine = cfg[12:17]
    half_L = 0.5 * L_h
    hx = clamp_py(xb, -half_L, half_L)
    hz = clamp_py(zb, -T_h, F_h)
    dx_box = abs(xb) - half_L
    dz_box = max(-T_h - zb, zb - F_h)
    xi = (2.0 * hx) / L_h
    fx = max(0.0, 1.0 - xi * xi)
    dfx_dx = -(4.0 / L_h) * xi
    s = max(0.0, -hz / T_h)
    omc = 1.0 - chine
    fz = omc * (1.0 - s * s) + chine * (1.0 - s)
    w_sub = clamp_py(0.5 - zb / (0.5 * T_h), 0.0, 1.0)
    dfz_dz = w_sub * ((omc * (2.0 * s) + chine) / T_h)
    half_B = 0.5 * B_h
    yh = half_B * fx * fz
    hy_x = half_B * dfx_dx * fz
    hy_z = half_B * fx * dfz_dz
    d_skin = (abs(yb) - yh) / math.sqrt(1.0 + hy_x * hy_x + hy_z * hy_z)
    out_sq = max(d_skin, 0.0) ** 2 + max(dx_box, 0.0) ** 2 + max(dz_box, 0.0) ** 2
    in_neg = min(max(d_skin, max(dx_box, dz_box)), 0.0)
    return math.sqrt(out_sq) + in_neg


def hull_sdf_phi_py(x, y, z, cfg):
    x_cg, y_cg, z_cg = cfg[18], cfg[19], cfg[20]
    qw, qx, qy, qz = cfg[21:25]
    r1, r2, r3 = quat_to_rot_transpose(qw, qx, qy, qz)
    dx_r, dy_r, dz_r = x - x_cg, y - y_cg, z - z_cg
    xb = r1[0] * dx_r + r1[1] * dy_r + r1[2] * dz_r
    yb = r2[0] * dx_r + r2[1] * dy_r + r2[2] * dz_r
    zb = r3[0] * dx_r + r3[1] * dy_r + r3[2] * dz_r
    return hull_sdf_phi_body_py(xb, yb, zb, cfg)


def sample_hull_open_py(x, y, z, y_next, bc, phi, cfg):
    dx = cfg[1]
    if is_atm_of(bc) > 0.5 or phi >= 1.25 * dx:
        return (1.0, 1.0, 1.0)
    if phi <= -1.25 * dx:
        return (0.0, 0.0, 0.0)
    y_face = 0.5 * (y + y_next) if y_next > y else y + 0.5 * dx
    acc = [0.0, 0.0, 0.0]
    d_in_table = (0.0, -0.2, 0.2, -0.4, 0.4)
    for n in range(75):
        ax = n // 25
        r = n % 25
        u_out = ((r // 5) - 2) * 0.2 * dx
        d_in = d_in_table[r % 5] * dx
        if ax == 0:
            px, py, pz = x + 0.5 * dx, y + d_in, z + u_out
        elif ax == 1:
            px, py, pz = x + u_out, y_face, z + d_in
        else:
            px, py, pz = x + u_out, y + d_in, z + 0.5 * dx
        ph = hull_sdf_phi_py(px, py, pz, cfg)
        acc[ax] += clamp_py(0.5 + ph * (5.0 / dx), 0.0, 1.0)
    return (acc[0] * 0.04, acc[1] * 0.04, acc[2] * 0.04)


SEA_K = 32  # Must match `type SkSea = (F32, Arr[SkWaveComp, 32])` in seakeeping.lay
SEA_OFF = (0.0, [(0.0, 0.0, 0.0, 0.0, 0.0)] * SEA_K)


def j_sea(sea):
    enable, comps = sea
    assert len(comps) == SEA_K
    return jpair(float(enable), [
        jpair(jpair(float(a), jpair(float(kx), float(ky))), jpair(float(om0), float(ph)))
        for (a, kx, ky, om0, ph) in comps
    ])


def wave_eta_finite_depth_py(cp, amp, wk, depth):
    kh = max(wk * depth, 0.0)
    e = math.exp(-2.0 * kh)
    om_e = max(1.0 - e, 1e-4)
    c2 = (1.0 + e) * (1.0 + e * (4.0 + e)) / (2.0 * om_e * om_e * om_e)
    return amp * cp + c2 * wk * (amp * amp) * (2.0 * cp * cp - 1.0)


def wave_ch_pr_py(z_pt, eta, wk, depth):
    zw = min(z_pt - eta, 0.0)
    sz = clamp_py(zw + depth, 0.0, depth)
    ep = math.exp(wk * (sz - depth))
    em = math.exp(-wk * (sz + depth))
    e0 = math.exp(-2.0 * max(wk * depth, 0.0))
    return (ep + em) / (1.0 + e0)


def wave_hyp_vel_py(z_pt, eta, wk, depth):
    zw = min(z_pt - eta, 0.0)
    sz = clamp_py(zw + depth, 0.0, depth)
    ep = math.exp(wk * (sz - depth))
    em = math.exp(-wk * (sz + depth))
    e0 = math.exp(-2.0 * max(wk * depth, 0.05))
    den = max(1.0 - e0, 1e-6)
    return (ep + em) / den, (ep - em) / den


def sea_comp_kin_py(x, y, z, eta, comp, w_h):
    amp, kx, ky, om0, ph = comp
    k = math.sqrt(kx * kx + ky * ky)
    k_safe = max(k, 1e-6)
    psi = kx * x + ky * y - ph
    cp, sp = math.cos(psi), math.sin(psi)
    ch_over_sh, sh_over_sh = wave_hyp_vel_py(z, eta, k, w_h)
    ch_over_ch = wave_ch_pr_py(z, eta, k, w_h)
    u_orb = amp * om0 * ch_over_sh * cp
    vel = (u_orb * (kx / k_safe), u_orb * (ky / k_safe), amp * om0 * sh_over_sh * sp)
    return vel, amp * cp * ch_over_ch


def stokes_wave_py(x, y, z, cfg, sea=SEA_OFF, sp_in=1.0):
    _, dx, u_inf = cfg[0], cfg[1], cfg[2]
    w_amp, w_kx, w_ky, w_om0, w_phase, w_h = cfg[6:12]
    w_k = math.sqrt(w_kx * w_kx + w_ky * w_ky)
    k_safe = max(w_k, 1e-6)
    psi = w_kx * x + w_ky * y - w_phase
    cp = math.cos(psi)
    sp = math.sin(psi)
    eta_p = wave_eta_finite_depth_py(cp, w_amp, w_k, w_h)
    use_sea = sea[0] > 0.5 and sp_in > 0.0
    comps = sea[1]
    eta_s = sum(c[0] * math.cos(c[1] * x + c[2] * y - c[4]) for c in comps) if use_sea else 0.0
    eta = eta_p + eta_s
    a_wave = clamp_py(0.5 + (eta - z) / dx, 0.0, 1.0)
    a_calm = clamp_py(0.5 - z / dx, 0.0, 1.0)
    ch_over_sh, sh_over_sh = wave_hyp_vel_py(z, eta, w_k, w_h)
    ch_over_ch = wave_ch_pr_py(z, eta, w_k, w_h)
    u_orb = w_amp * w_om0 * ch_over_sh * cp
    u_wave = u_inf + u_orb * (w_kx / k_safe)
    v_wave = u_orb * (w_ky / k_safe)
    w_wave = w_amp * w_om0 * sh_over_sh * sp
    prgh_wave = RHO_W * GRAV * eta_p * ch_over_ch * a_wave
    if use_sea:
        p_s = 0.0
        for c in comps:
            dv, dp = sea_comp_kin_py(x, y, z, eta, c, w_h)
            u_wave += dv[0]
            v_wave += dv[1]
            w_wave += dv[2]
            p_s += dp
        prgh_wave += RHO_W * GRAV * p_s * a_wave
    return a_wave, a_calm, (u_wave, v_wave, w_wave), prgh_wave


def apply_vel_bc_py(vel, phi, bc, x, y, z, cz_m_vel, cfg, sea=SEA_OFF):
    if bc < -1.75:
        return cz_m_vel
    if bc <= -1.125:
        return (0.0, 0.0, 0.0)
    dx, u_inf = cfg[1], cfg[2]
    v1 = hull_body_vel_py(x, y, z, cfg) if phi <= -0.45 * dx else vel
    w_in = sp_in_of(bc)
    if w_in > 0.0:
        _, _, vel_wave, _ = stokes_wave_py(x, y, z, cfg, sea, w_in)
        v2 = tuple(lerp_py(v1[k], vel_wave[k], w_in) for k in range(3))
    else:
        v2 = v1
    w_out = sp_out_of(bc)
    if w_out > 0.0:
        vel_calm = (u_inf, 0.0, 0.0)
        return tuple(lerp_py(v2[k], vel_calm[k], w_out) for k in range(3))
    return v2


def sample_hull_chi_py(x, y, z, bc, phi, cfg):
    dx = cfg[1]
    fl_dom = is_fluid_dom_of(bc)
    if is_atm_of(bc) > 0.5 or phi >= 1.25 * dx:
        return 0.0
    if phi <= -1.25 * dx:
        return fl_dom
    inv3 = 1.0 / 3.0
    acc = 0.0
    for ix in range(3):
        ox = (ix - 1) * inv3 * dx
        for iz in range(3):
            oz = (iz - 1) * inv3 * dx
            s0 = clamp_py(0.5 - hull_sdf_phi_py(x + ox, y, z + oz, cfg) * (3.0 / dx), 0.0, 1.0)
            sm = clamp_py(0.5 - hull_sdf_phi_py(x + ox, y - inv3 * dx, z + oz, cfg) * (3.0 / dx), 0.0, 1.0)
            sp = clamp_py(0.5 - hull_sdf_phi_py(x + ox, y + inv3 * dx, z + oz, cfg) * (3.0 / dx), 0.0, 1.0)
            acc += s0 + (sm + sp)
    return (acc / 27.0) * fl_dom


def oracle_sk0_sdf_hull(grid, dims, cfg):
    yp_grid = shift3d_grid(grid, dims, (0, 1, 0))
    out = []
    for c, c_yp in zip(grid, yp_grid):
        alpha, nu_t, bc, _, _, x, y, z, u, v, w, p_rgh, p_prev, rhs, _, _, _ = c
        phi = hull_sdf_phi_py(x, y, z, cfg)
        chi_new = sample_hull_chi_py(x, y, z, bc, phi, cfg)
        ox, oy, oz = sample_hull_open_py(x, y, z, c_yp[6], bc, phi, cfg)
        out.append((alpha, nu_t, bc, phi, chi_new, x, y, z, u, v, w, p_rgh, p_prev, rhs, ox, oy, oz))
    return out


def spalding_yplus_deriv_py(u_plus, kappa=0.41, inv_e=1.0 / 9.8):
    up = max(u_plus, 0.0)
    ku = min(kappa * up, 25.0)
    ku2 = ku * ku
    ku3 = ku * ku2
    ku4 = ku2 * ku2
    if ku < 0.1:
        exc = (ku4 / 24.0) * (1.0 + ku * (0.2 + ku / 30.0))
        dexc = (ku3 / 6.0) * (1.0 + ku * (0.25 + ku * 0.05))
    else:
        eku = math.exp(ku)
        exc = max(0.0, eku - (1.0 + ku + 0.5 * ku2 + ku3 / 6.0))
        dexc = max(0.0, eku - (1.0 + ku + 0.5 * ku2))
    return up + inv_e * exc, 1.0 + (kappa * inv_e) * dexc, exc


def spalding_wall_law_py(u_tan, y_wall, nu_mol, kappa=0.41, inv_e=1.0 / 9.8):
    e_val = 1.0 / inv_e
    inv_k = 1.0 / kappa
    nu_safe = max(nu_mol, 1e-12)
    y_safe = max(y_wall, 1e-12)
    u_pos = max(u_tan, 0.0)
    rey = (u_pos * y_safe) / nu_safe
    if rey <= 0.0:
        u_plus = 0.0
    else:
        u_visc = math.sqrt(rey)
        u_rough = max(1.0, inv_k * math.log(1.0 + e_val * rey * 0.05))
        u_log = max(1.0, inv_k * math.log(1.0 + e_val * (rey / u_rough)))
        u_plus = min(u_visc, u_log)
        for _ in range(6):
            yp, dyp, _ = spalding_yplus_deriv_py(u_plus, kappa, inv_e)
            u_plus = clamp_py(u_plus - (u_plus * yp - rey) / max(yp + u_plus * dyp, 1e-12), 0.0, 60.0)
    y_plus, _, exc = spalding_yplus_deriv_py(u_plus, kappa, inv_e)
    u_tau = (nu_safe * y_plus) / y_safe
    nu_t_wall = (nu_safe * (inv_e * exc) / max(u_plus, 1e-12)) if u_plus > 1e-12 else 0.0
    return u_tau, nu_t_wall


def vreman_ratio_py(du_d):
    # Scale-normalized Lagrange-identity Vreman (2004) ratio matching `stdlib/turbulence.lam`.
    a0 = math.sqrt(sum(du_d[ax][ci] ** 2 for ax in range(3) for ci in range(3)) + 1e-24)
    inv_a0 = 1.0 / a0
    r = [[du_d[0][ci] * inv_a0, du_d[1][ci] * inv_a0, du_d[2][ci] * inv_a0] for ci in range(3)]

    def pdet(a, b):
        cx = a[1] * b[2] - a[2] * b[1]
        cy = a[2] * b[0] - a[0] * b[2]
        cz = a[0] * b[1] - a[1] * b[0]
        return cx * cx + cy * cy + cz * cz

    bb = max(0.0, pdet(r[0], r[1]) + pdet(r[0], r[2]) + pdet(r[1], r[2]))
    return 0.036 * a0 * math.sqrt(bb + 1e-24)


if __name__ == "__main__":
    dims = (6, 4, 5)
    nx, ny, nz = dims
    dx = 0.08
    qa = euler_zyx_to_quat(0.12, 0.08, -0.10)
    qb = euler_zyx_to_quat(-0.14, -0.06, 0.09)
    cfg_a = (
        0.005, dx, 0.65, 1.0, 0.85, 0.45,
        0.035, 1.65, 1.30, 4.54, 0.4, 0.40,
        0.36, 0.18, 0.12, 0.08, 0.15, 0.85 * dx,
        0.01, -0.008, -0.01, *qa,
        0.02, -0.03, -0.04, 0.18, 0.12, -0.09,
    )
    cfg_b = (
        0.004, dx, 0.0, 0.5, 0.80, 0.35,
        0.025, 0.40, 2.55, 5.05, 1.1, 0.40,
        0.36, 0.18, 0.12, 0.08, 0.65, 0.85 * dx,
        -0.005, 0.012, 0.005, *qb,
        -0.01, 0.025, 0.03, -0.15, -0.08, 0.11,
    )

    def make_grid(seed_offset, cfg):
        r = random.Random(100 + seed_offset)
        g = []
        for ix in range(nx):
            x = (ix - 0.5 * (nx - 1)) * dx
            bc_x = 0.65 if ix == 0 else (-0.55 if ix == nx - 1 else 0.0)
            for iy in range(ny):
                y = (iy - 0.5 * (ny - 1)) * dx
                for iz in range(nz):
                    z = -0.20 + (iz + 0.5) * dx
                    bc = -1.25 if iz == 0 else (-2.0 if iz == nz - 1 else bc_x)
                    fl = is_fluid_dom_of(bc)
                    a0 = clamp_py(0.5 - z / dx + 0.12 * r.uniform(-1, 1), 0.0, 1.0) * fl
                    nut0 = (1e-4 + 3e-4 * r.random()) * fl
                    u0 = (cfg[2] + 0.15 * r.uniform(-1, 1)) * fl
                    v0 = 0.10 * r.uniform(-1, 1) * fl
                    w0 = 0.08 * r.uniform(-1, 1) * fl
                    pr0 = 150.0 * r.uniform(-1, 1) * fl
                    pp0 = (pr0 + 12.0 * r.uniform(-1, 1)) * fl
                    rhs0 = 25.0 * r.uniform(-1, 1) * fl
                    g.append((a0, nut0, bc, 10.0 * dx, 0.0, x, y, z, u0, v0, w0, pr0, pp0, rhs0, 1.0, 1.0, 1.0))
        return oracle_sk0_sdf_hull(g, dims, cfg)

    g_a, g_b = make_grid(1, cfg_a), make_grid(2, cfg_b)
    g_a_nochi = [(c[0], c[1], c[2], 10.0 * dx, 0.0, *c[5:14], 1.0, 1.0, 1.0) for c in g_a]
    g_b_nochi = [(c[0], c[1], c[2], 10.0 * dx, 0.0, *c[5:14], 1.0, 1.0, 1.0) for c in g_b]

    def make_sea(seed, w_h):
        r = random.Random(seed)
        comps = []
        for _ in range(SEA_K):
            k = r.uniform(0.8, 9.0)
            th = r.uniform(-math.pi, math.pi)
            om0 = math.sqrt(GRAV * k * math.tanh(k * w_h))
            comps.append((r.uniform(0.0005, 0.004), k * math.cos(th), k * math.sin(th), om0, r.uniform(-6.0, 6.0)))
        return (1.0, comps)

    sea_a = make_sea(777, cfg_a[11])

    def make_closed_grid(seed_offset, cfg):
        r = random.Random(300 + seed_offset)
        g = []
        for ix in range(nx):
            x = (ix - 0.5 * (nx - 1)) * dx
            for iy in range(ny):
                y = (iy - 0.5 * (ny - 1)) * dx
                for iz in range(nz):
                    z = -0.20 + (iz + 0.5) * dx
                    is_wall = (ix == 0 or ix == nx - 1 or iz == 0 or iz == nz - 1)
                    bc = -1.25 if is_wall else 0.0
                    fl = is_fluid_dom_of(bc)
                    a0 = clamp_py(0.5 - z / dx + 0.12 * r.uniform(-1, 1), 0.0, 1.0) * fl
                    nut0 = (1e-4 + 3e-4 * r.random()) * fl
                    u0 = 0.15 * r.uniform(-1, 1) * fl
                    v0 = 0.10 * r.uniform(-1, 1) * fl
                    w0 = 0.08 * r.uniform(-1, 1) * fl
                    pr0 = 80.0 * r.uniform(-1, 1) * fl
                    pp0 = (pr0 + 6.0 * r.uniform(-1, 1)) * fl
                    rhs0 = 15.0 * r.uniform(-1, 1) * fl
                    g.append((a0, nut0, bc, 10.0 * dx, 0.0, x, y, z, u0, v0, w0, pr0, pp0, rhs0, 1.0, 1.0, 1.0))
        return oracle_sk0_sdf_hull(g, dims, cfg)

    def j_vec3(v):
        return jpair(float(v[0]), jpair(float(v[1]), float(v[2])))

    pos_args = [a for a in sys.argv[1:] if not a.startswith("-")]
    sk_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lam_seakeeping")
    problems = []
    if True:
        # =====================================================================
        # Rectilinear Stretched-Grid 6-DOF Seakeeping Milestones (`sk0..sk6_stretched_*`)
        # =====================================================================
        import stretched_oracles as so
        from sdf_brick_py import analytic_wigley_phi_body, build_two_level_brick_py, sample_two_level_brick_py
        from gen_two_level_sdf_fixtures import encode_two_level_dims, encode_two_level_geom

        def j_sk_scell(sc):
            return jpair(j_cell(sc[0]), j_vec3(sc[1]))

        def j_wrench8(w8):
            wv, ke, fx, fy, fz, mx, my, mz = w8
            return jpair(
                jpair(float(wv), float(ke)),
                jpair(
                    jpair(float(fx), jpair(float(fy), float(fz))),
                    jpair(float(mx), jpair(float(my), float(mz))),
                ),
            )

        def _stokes_eta_py(x, y, cfg_cur, sea_cur):
            w_amp, w_kx, w_ky, _, w_phase, w_h = cfg_cur[6:12]
            w_k = math.sqrt(w_kx * w_kx + w_ky * w_ky)
            cp = math.cos(w_kx * x + w_ky * y - w_phase)
            eta_p = wave_eta_finite_depth_py(cp, w_amp, w_k, w_h)
            if sea_cur[0] > 0.5:
                eta_p += sum(c[0] * math.cos(c[1] * x + c[2] * y - c[4]) for c in sea_cur[1])
            return eta_p

        sk_s_helpers = {
            "quat_to_rot_transpose": lambda q: quat_to_rot_transpose(q[0], q[1], q[2], q[3]),
            "sample_two_level_brick_py": sample_two_level_brick_py,
            "smoothstep_chi": sk_smoothstep_chi,
            "is_fluid_dom_of": is_fluid_dom_of,
            "not_wall_of": not_wall_of,
            "sp_in_of": sp_in_of,
            "sp_out_of": sp_out_of,
            "gz_of": gz_of,
            "sk_cell_vol_frac": sk_cell_vol_frac,
            "apply_vel_bc_py": apply_vel_bc_py,
            "hull_body_vel_py": hull_body_vel_py,
            "stokes_wave_py": stokes_wave_py,
            "stokes_eta_py": _stokes_eta_py,
            "spalding_wall_law_py": spalding_wall_law_py,
            "vreman_ratio_py": vreman_ratio_py,
            "cut_mg_solve_periodic_5s_py": cut_mg_solve_periodic_5s_py,
        }

        def _sk_axis_centers(widths, origin):
            cs = []
            acc = origin
            for w in widths:
                cs.append(acc + 0.5 * w)
                acc += w
            return cs

        wx_sk = [0.068, 0.075, 0.082, 0.089, 0.097, 0.106]
        wy_sk = [0.070, 0.080, 0.091, 0.102]
        wz_sk = [0.062, 0.070, 0.079, 0.089, 0.100]
        cx_sk = _sk_axis_centers(wx_sk, -0.5 * sum(wx_sk))
        cy_sk = _sk_axis_centers(wy_sk, -0.5 * sum(wy_sk))
        cz_sk = _sk_axis_centers(wz_sk, -0.20)

        def wrap_sk_stretched(g_base):
            sg = []
            for ix in range(nx):
                for iy in range(ny):
                    for iz in range(nz):
                        idx = (ix * ny + iy) * nz + iz
                        c = g_base[idx]
                        c_s = (*c[:5], cx_sk[ix], cy_sk[iy], cz_sk[iz], *c[8:])
                        sg.append((c_s, (wx_sk[ix], wy_sk[iy], wz_sk[iz])))
            return sg

        # Two-level Wigley hull brick for `sk0_sdf_stretched_two_level_hull`
        def _sk_wigley_fn(x, y, z):
            return analytic_wigley_phi_body(x, y, z, 0.36, 0.18, 0.12, 0.08, 0.15)

        bk_sk = build_two_level_brick_py(
            exact_fn=_sk_wigley_fn,
            fine_dims=(6, 4, 4),
            fine_origin=(-0.30, 0.0, -0.20),
            fine_spacing=(0.12, 0.07, 0.10),
            coarse_dims=(4, 3, 3),
            coarse_origin=(-0.55, 0.0, -0.40),
            coarse_spacing=(0.36, 0.18, 0.28),
            block_size=2,
            band=0.08,
            sym_axis=1,
            sym_value=0.0,
        )
        bk_sk32 = dict(bk_sk)
        bk_sk32["pool_f64"] = bk_sk["pool_f32"].astype(np.float64)
        bk_sk32["coarse_f64"] = bk_sk["coarse_f32"].astype(np.float64)
        bk_sk32["fine_origin"] = tuple(float(np.float32(x)) for x in bk_sk["fine_origin"])
        bk_sk32["fine_spacing"] = tuple(float(np.float32(x)) for x in bk_sk["fine_spacing"])
        bk_sk32["coarse_origin"] = tuple(float(np.float32(x)) for x in bk_sk["coarse_origin"])
        bk_sk32["coarse_spacing"] = tuple(float(np.float32(x)) for x in bk_sk["coarse_spacing"])
        bk_sk32["sym_value"] = float(np.float32(bk_sk["sym_value"]))

        sg_a0 = wrap_sk_stretched(g_a_nochi)
        sg_b0 = wrap_sk_stretched(g_b_nochi)
        sg_a = so.oracle_sk0_sdf_stretched_two_level_hull(sg_a0, bk_sk32, 0.0, cfg_a, sk_s_helpers)
        sg_b = so.oracle_sk0_sdf_stretched_two_level_hull(sg_b0, bk_sk32, 0.06, cfg_b, sk_s_helpers)
        sg_a3 = so.oracle_sk3_stretched_prgh_rhs_init(sg_a, dims, cfg_a, sea_a, sk_s_helpers)
        sg_b3 = so.oracle_sk3_stretched_prgh_rhs_init(sg_b, dims, cfg_b, SEA_OFF, sk_s_helpers)
        sg_c0 = wrap_sk_stretched(make_closed_grid(3, cfg_b))
        sg_c = so.oracle_sk0_sdf_stretched_two_level_hull(sg_c0, bk_sk32, 0.0, cfg_b, sk_s_helpers)
        sg_c3 = so.oracle_sk3_stretched_prgh_rhs_init(sg_c, dims, cfg_b, SEA_OFF, sk_s_helpers)

        def wrap_sk_s_tests(fn, ga_in, gb_in, out_is_grid=True, with_sea=False, with_mg_shapes=False):
            shapes = cut_mg_coarse_shapes_j(dims) if with_mg_shapes else []
            if with_sea:
                oa = fn(ga_in, dims, cfg_a, sea_a, sk_s_helpers)
                ob = fn(gb_in, dims, cfg_b, SEA_OFF, sk_s_helpers)
                ex_a, ex_b = [j_sea(sea_a), *shapes], [j_sea(SEA_OFF), *shapes]
            else:
                oa = fn(ga_in, dims, cfg_a, sk_s_helpers)
                ob = fn(gb_in, dims, cfg_b, sk_s_helpers)
                ex_a, ex_b = [*shapes], [*shapes]
            return [
                {
                    "in": [[j_sk_scell(sc) for sc in ga_in], j_dims(dims), j_cfg(cfg_a), *ex_a],
                    "out": [j_sk_scell(sc) for sc in oa] if out_is_grid else j_wrench8(oa),
                },
                {
                    "in": [[j_sk_scell(sc) for sc in gb_in], j_dims(dims), j_cfg(cfg_b), *ex_b],
                    "out": [j_sk_scell(sc) for sc in ob] if out_is_grid else j_wrench8(ob),
                },
            ]

        out_sk_s_pcg_c = so.oracle_sk4_stretched_prgh_poisson_pcg(sg_c3, dims, cfg_b, SEA_OFF, sk_s_helpers)
        out_sk_s_mg_c = so.oracle_sk4_stretched_prgh_mg(sg_c3, dims, cfg_b, SEA_OFF, sk_s_helpers)

        problems.extend([
            {
                "id": "sk0_sdf_stretched_two_level_hull",
                "max_dispatches": 3,
                "max_w_dyn": 27500.0,
                "tests": [
                    {
                        "in": [
                            [j_sk_scell(sc) for sc in sg_a0],
                            [float(x) for x in bk_sk["pool_f32"]],
                            [jint(int(x)) for x in bk_sk["slots"]],
                            [float(x) for x in bk_sk["coarse_f32"]],
                            encode_two_level_dims(bk_sk),
                            encode_two_level_geom(bk_sk),
                            0.0,
                            j_cfg(cfg_a),
                        ],
                        "out": [j_sk_scell(sc) for sc in sg_a],
                    },
                    {
                        "in": [
                            [j_sk_scell(sc) for sc in sg_b0],
                            [float(x) for x in bk_sk["pool_f32"]],
                            [jint(int(x)) for x in bk_sk["slots"]],
                            [float(x) for x in bk_sk["coarse_f32"]],
                            encode_two_level_dims(bk_sk),
                            encode_two_level_geom(bk_sk),
                            0.06,
                            j_cfg(cfg_b),
                        ],
                        "out": [j_sk_scell(sc) for sc in sg_b],
                    },
                ],
            },
            {
                "id": "sk3_stretched_prgh_rhs_init",
                "tol": 5e-6,
                "g3_budget": "F32 833:1 stretched air-water Rhie-Chow volumetric divergence scaling (~1.5e-6 rel vs 64-bit oracle)",
                "max_dispatches": 2,
                "max_w_dyn": 350.0,
                "tests": wrap_sk_s_tests(so.oracle_sk3_stretched_prgh_rhs_init, sg_a, sg_b, with_sea=True),
            },
            {
                "id": "sk4_stretched_prgh_mg",
                "tol": 5e-5,
                "g3_budget": "F32 833:1 stretched cut-cell 3-V-cycle 5-level MG rounding accumulation vs 64-bit Python oracle",
                "max_dispatches": 185,
                "max_w_dyn": 1020.0,
                "tests": wrap_sk_s_tests(so.oracle_sk4_stretched_prgh_mg, sg_a3, sg_b3, with_sea=True, with_mg_shapes=True) + [
                    {
                        "in": [[j_sk_scell(sc) for sc in sg_c3], j_dims(dims), j_cfg(cfg_b), j_sea(SEA_OFF), *cut_mg_coarse_shapes_j(dims)],
                        "out": [j_sk_scell(sc) for sc in out_sk_s_mg_c],
                    },
                ],
            },
            {
                "id": "sk4_stretched_prgh_poisson_pcg",
                "tol": 2e-4,
                "g3_budget": "F32 833:1 stretched cut-cell MG-PCG iterative solve to 5e-7 relative residual vs 64-bit direct LU oracle",
                "max_dispatches": 540,
                "max_w_dyn": 4450.0,
                "tests": wrap_sk_s_tests(so.oracle_sk4_stretched_prgh_poisson_pcg, sg_a3, sg_b3, with_sea=True) + [
                    {
                        "in": [[j_sk_scell(sc) for sc in sg_c3], j_dims(dims), j_cfg(cfg_b), j_sea(SEA_OFF)],
                        "out": [j_sk_scell(sc) for sc in out_sk_s_pcg_c],
                    },
                ],
            },
            {
                "id": "sk5_stretched_vof_vel_step",
                "tol": 5e-5,
                "g3_budget": "F32 833:1 stretched air-water p_rgh density shift (rho(alpha_new) - rho(alpha_old))*g*z amplifies ~4e-8 F32 alpha rounding to ~4e-5 Pa (~3.6e-5 rel on ~1 Pa cells)",
                "max_dispatches": 45,
                "max_w_dyn": 3070.0,
                "tests": wrap_sk_s_tests(so.oracle_sk5_stretched_vof_vel_step, sg_a3, sg_b3, with_sea=True),
            },
            {
                "id": "sk2_stretched_mom_sst_hybrid_predict",
                "tol": 5e-5,
                "g3_budget": "F32 stretched k-omega SST + fluid-side sharp GCIBM wall probe + QUICK/LUST momentum across hull-wall and free-surface cells",
                "max_dispatches": 2,
                "max_w_dyn": 1950.0,
                "tests": [
                    {
                        "in": [
                            [j_sk_scell(sc) for sc in g_cur],
                            [jpair(float(k), float(w)) for k, w in kw_cur],
                            j_dims(dims),
                            j_cfg(cfg_cur),
                            j_sea(sea_cur),
                        ],
                        "out": jpair(
                            [j_sk_scell(sc) for sc in og],
                            [jpair(float(k), float(w)) for k, w in okw],
                        ),
                    }
                    for (g_cur, cfg_cur, sea_cur), kw_cur in [
                        ((sg_a, cfg_a, sea_a), [(0.0, 0.0)] * len(sg_a)),
                        (
                            (sg_b, cfg_b, SEA_OFF),
                            [(0.008 + 0.003 * ((i * 5) % 4), 40.0 + 12.0 * ((i * 7) % 6)) for i in range(len(sg_b))],
                        ),
                    ]
                    for og, okw in [so.oracle_sk2_stretched_mom_sst_hybrid_predict(g_cur, kw_cur, dims, cfg_cur, sea_cur, sk_s_helpers)]
                ],
            },
            {
                "id": "sk6_stretched_forces_moments_hybrid",
                "max_dispatches": 5,
                "max_w_dyn": 500.0,
                "tests": wrap_sk_s_tests(so.oracle_sk6_stretched_forces_moments_hybrid, sg_a, sg_b, out_is_grid=False),
            },
        ])

        def j_frame_kin(u, v, ax, ay, r, alpha, heading_rad, px, py):
            ch, sh = math.cos(heading_rad), math.sin(heading_rad)
            return jpair(
                jpair(float(u), float(v)),
                jpair(
                    jpair(float(ax), float(ay)),
                    jpair(
                        jpair(float(r), float(alpha)),
                        jpair(jpair(ch, sh), jpair(float(px), float(py))),
                    ),
                ),
            )

        # Build exact calm rotating-ocean 4x4x4 grid (z=0 on face between iz=1 and iz=2)
        fnx, fny, fnz = 4, 4, 4
        f_dims = (fnx, fny, fnz)
        fd = 0.5
        fu0, fv0, fr0 = 2.0, 0.5, -0.35
        fax0, fay0, fal0 = 1.5, -0.25, -0.20
        fxs = [-0.75, -0.25, 0.25, 0.75]
        fys = [-0.75, -0.25, 0.25, 0.75]
        fzs = [-0.75, -0.25, 0.25, 0.75]
        sg_calm_rot = []
        for ix in range(fnx):
            for iy in range(fny):
                for iz in range(fnz):
                    is_lat_wall = ix in (0, fnx - 1) or iy in (0, fny - 1)
                    if iz == fnz - 1:
                        bc = -2.0
                    elif is_lat_wall or iz == 0:
                        bc = -1.25
                    else:
                        bc = 0.5
                    alpha_v = 1.0 if (bc > -1.125 and iz == 1) else 0.0
                    nu_v = 1.0e-5 if bc > -1.125 else 0.0
                    if bc > -1.125 or (bc < -1.75 and not is_lat_wall):
                        vel_v = (fu0 + fr0 * fys[iy], fv0 - fr0 * fxs[ix], 0.0)
                    else:
                        vel_v = (0.0, 0.0, 0.0)
                    sg_calm_rot.append((
                        (alpha_v, nu_v, bc, 10.0, 0.0, fxs[ix], fys[iy], fzs[iz], *vel_v, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0),
                        (fd, fd, fd),
                    ))

        cfg_calm_rot = (
            0.005, fd, fu0, 1.0, 0.78, 0.42,
            0.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            1.0, 0.5, 0.25, 0.25, 0.0, 0.85 * fd,
            0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        )
        fr_calm_rot = (fu0, fv0, fax0, fay0, fr0, fal0)
        fr_calm_rot_j = j_frame_kin(*fr_calm_rot, -math.pi / 6.0, -1.0, 0.2)

        # Non-inertial accelerating + turning + swaying frame over active-wave & mixed-BC grids (`sg_a`, `sg_b`)
        fr_dyn_a = (cfg_a[2], 0.25, 1.4, -0.35, -0.28, -0.18)
        fr_dyn_a_j = j_frame_kin(*fr_dyn_a, -0.45, -2.5, 0.6)
        fr_in_a = (cfg_a[2], 0.0, 0.0, 0.0, 0.0, 0.0)
        fr_in_a_j = j_frame_kin(*fr_in_a, 0.0, 0.0, 0.0)
        fr_dyn_b = (cfg_b[2], 0.35, 1.8, -0.40, -0.35, -0.20)
        fr_dyn_b_j = j_frame_kin(*fr_dyn_b, -0.60, -4.0, 1.1)

        out_sk3_fr_calm = so.oracle_sk3_stretched_prgh_rhs_init(sg_calm_rot, f_dims, cfg_calm_rot, SEA_OFF, sk_s_helpers, frame=fr_calm_rot)
        out_sk3_fr_wave = so.oracle_sk3_stretched_prgh_rhs_init(sg_a, dims, cfg_a, sea_a, sk_s_helpers, frame=fr_dyn_a)
        out_sk5_fr_calm = so.oracle_sk5_stretched_vof_vel_step(sg_calm_rot, f_dims, cfg_calm_rot, SEA_OFF, sk_s_helpers, frame=fr_calm_rot)
        out_sk5_fr_wave = so.oracle_sk5_stretched_vof_vel_step(sg_a3, dims, cfg_a, sea_a, sk_s_helpers, frame=fr_dyn_a)

        kw_a0 = [(0.0, 0.0)] * len(sg_a)
        kw_b0 = [(0.008 + 0.003 * ((i * 5) % 4), 40.0 + 12.0 * ((i * 7) % 6)) for i in range(len(sg_b))]
        out_sk2_fr_in, okw_fr_in = so.oracle_sk2_stretched_mom_sst_hybrid_predict(sg_a, kw_a0, dims, cfg_a, sea_a, sk_s_helpers, frame=fr_in_a)
        out_sk2_fr_dyn, okw_fr_dyn = so.oracle_sk2_stretched_mom_sst_hybrid_predict(sg_b, kw_b0, dims, cfg_b, SEA_OFF, sk_s_helpers, frame=fr_dyn_b)

        problems.extend([
            {
                "id": "sk3_stretched_prgh_rhs_frame_init",
                "tol": 5e-6,
                "g3_budget": "F32 non-inertial frame open-wall (wave-maker & outlet) Rhie-Chow divergence vs 64-bit oracle",
                "max_dispatches": 2,
                "max_w_dyn": 480.0,
                "tests": [
                    {
                        "in": [[j_sk_scell(sc) for sc in sg_calm_rot], j_dims(f_dims), j_cfg(cfg_calm_rot), j_sea(SEA_OFF), fr_calm_rot_j],
                        "out": [j_sk_scell(sc) for sc in out_sk3_fr_calm],
                    },
                    {
                        "in": [[j_sk_scell(sc) for sc in sg_a], j_dims(dims), j_cfg(cfg_a), j_sea(sea_a), fr_dyn_a_j],
                        "out": [j_sk_scell(sc) for sc in out_sk3_fr_wave],
                    },
                ],
            },
            {
                "id": "sk5_stretched_vof_vel_frame_step",
                "tol": 5e-5,
                "g3_budget": "F32 non-inertial frame MULES VOF + open lateral-wall dilatation + wave/ocean sponge vs 64-bit oracle",
                "max_dispatches": 45,
                "max_w_dyn": 3350.0,
                "tests": [
                    {
                        "in": [[j_sk_scell(sc) for sc in sg_calm_rot], j_dims(f_dims), j_cfg(cfg_calm_rot), j_sea(SEA_OFF), fr_calm_rot_j],
                        "out": [j_sk_scell(sc) for sc in out_sk5_fr_calm],
                    },
                    {
                        "in": [[j_sk_scell(sc) for sc in sg_a3], j_dims(dims), j_cfg(cfg_a), j_sea(sea_a), fr_dyn_a_j],
                        "out": [j_sk_scell(sc) for sc in out_sk5_fr_wave],
                    },
                ],
            },
            {
                "id": "sk2_stretched_mom_sst_hybrid_frame_predict",
                "tol": 5e-5,
                "g3_budget": "F32 stretched k-omega SST + objective vorticity + non-inertial FrameKin momentum predictor vs 64-bit oracle",
                "max_dispatches": 2,
                "max_w_dyn": 2150.0,
                "tests": [
                    {
                        "in": [
                            [j_sk_scell(sc) for sc in sg_a],
                            [jpair(float(k), float(w)) for k, w in kw_a0],
                            j_dims(dims),
                            j_cfg(cfg_a),
                            j_sea(sea_a),
                            fr_in_a_j,
                        ],
                        "out": jpair(
                            [j_sk_scell(sc) for sc in out_sk2_fr_in],
                            [jpair(float(k), float(w)) for k, w in okw_fr_in],
                        ),
                    },
                    {
                        "in": [
                            [j_sk_scell(sc) for sc in sg_b],
                            [jpair(float(k), float(w)) for k, w in kw_b0],
                            j_dims(dims),
                            j_cfg(cfg_b),
                            j_sea(SEA_OFF),
                            fr_dyn_b_j,
                        ],
                        "out": jpair(
                            [j_sk_scell(sc) for sc in out_sk2_fr_dyn],
                            [jpair(float(k), float(w)) for k, w in okw_fr_dyn],
                        ),
                    },
                ],
            },
        ])

        default_out = os.path.join(sk_dir, "problems.json")

    out_path = pos_args[0] if pos_args else default_out
    out_dir = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(out_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".problems.", suffix=".json", dir=out_dir)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(problems, f)
        os.replace(tmp_path, out_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise
    print(f"Generated {len(problems)} 6-DOF oracle problems -> {out_path} ({os.path.getsize(out_path):,} bytes)")
