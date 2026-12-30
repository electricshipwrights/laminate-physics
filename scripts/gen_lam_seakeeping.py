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


def mu_of(a):
    return MU_A + DMU * a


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


def hull_sdf_chi_py(x, y, z, cfg):
    return sk_smoothstep_chi(hull_sdf_phi_py(x, y, z, cfg), cfg[17])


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


def sample_fn_open_py(pos, bc, phi, dx, phi_fn):
    if is_atm_of(bc) > 0.5 or phi >= 1.05 * dx:
        return (1.0, 1.0, 1.0)
    if phi <= -1.05 * dx:
        return (0.0, 0.0, 0.0)
    acc = [0.0, 0.0, 0.0]
    for n in range(75):
        ax = n // 25
        r = n % 25
        u = ((r // 5) - 2) * 0.2
        v = ((r % 5) - 2) * 0.2
        off = (0.5, u, v) if ax == 0 else ((u, 0.5, v) if ax == 1 else (u, v, 0.5))
        pt = (pos[0] + off[0] * dx, pos[1] + off[1] * dx, pos[2] + off[2] * dx)
        ph = phi_fn(pt)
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


def compute_sk_gsq_grid(grid, dims, dx):
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nm = [shift3d_grid(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    np_ = [shift3d_grid(grid, dims, d) for d in axes]
    gsq = []
    for i, c in enumerate(grid):
        a_c = c[0]
        s = 0.0
        for ax in range(3):
            cm, cp = nm[ax][i], np_[ax][i]
            am = lerp_py(a_c, cm[0], sk_face_open_vof(cm, c, dx, ax))
            ap = lerp_py(a_c, cp[0], sk_face_open_vof(c, cp, dx, ax))
            da = 0.5 * (ap - am)
            s += da * da
        gsq.append(s)
    return gsq


def sk_cicsam_east_fluxes_py(c_ll, gsq_l, c_l, c_r, gsq_r, c_rr, axis_idx, dt, dx, c_alpha):
    a_l, z_l, p_l = c_l[0], c_l[7], c_l[11]
    a_r, z_r, p_r = c_r[0], c_r[7], c_r[11]
    vel_l = c_l[8 + axis_idx]
    vel_r = c_r[8 + axis_idx]
    a_ll = lerp_py(a_l, c_ll[0], sk_face_open_vof(c_ll, c_l, dx, axis_idx))
    a_rr = lerp_py(a_r, c_rr[0], sk_face_open_vof(c_r, c_rr, dx, axis_idx))
    open_vof = sk_face_open_vof(c_l, c_r, dx, axis_idx)
    rho_l, rho_r = rho_of(a_l), rho_of(a_r)
    beta_f = 2.0 / (rho_l + rho_r)
    gz_f = 0.5 * (gz_of(z_l) + gz_of(z_r))
    dp_bf = (p_r - p_l) - gz_f * (rho_r - rho_l)
    phi_raw = (0.5 * (vel_l + vel_r) - (dt / dx) * beta_f * dp_bf) * open_vof
    phi_lam = clamp_py(((0.5 * dt) / dx) * phi_raw, -0.165, 0.165)
    pos = phi_lam >= 0.0
    donor = a_l if pos else a_r
    accep = a_r if pos else a_l
    uprev = a_ll if pos else a_rr
    f_upw = phi_lam * donor
    c = min(abs(phi_lam), 1.0)
    omc = 1.0 - c
    p_c = c * omc
    d_up = donor - uprev
    d_dn = accep - donor
    da_lr = a_r - a_l
    da_sq = da_lr * da_lr
    g3d_sq = max(da_sq, 0.5 * (gsq_l + gsq_r))
    gamma_f = min(1.0, (1.5 * da_sq) / (g3d_sq + 1e-8))
    s_up = 1.0 if d_up >= 0.0 else -1.0
    s_ph = 1.0 if pos else -1.0
    sigma = s_ph * s_up
    u = s_up * d_up
    d = max(0.0, s_up * d_dn)
    mag_vl = (p_c * u * d) / (u + d + 1e-6)
    c_hi = min(c * d, omc * u)
    c_uq = min(c_hi, p_c * (u + 3.0 * d) * 0.125)
    mag_cic = lerp_py(c_uq, c_hi, gamma_f)
    w_cic = clamp_py(c_alpha, 0.0, 1.0)
    a_anti = sigma * lerp_py(mag_vl, mag_cic, w_cic)
    return f_upw, a_anti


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


def oracle_sk1a_cicsam_limiters(grid, dims, cfg):
    dt, dx, _, c_alpha = cfg[0], cfg[1], cfg[2], cfg[3]
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nbr_m1 = [shift3d_grid(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    nbr_p1 = [shift3d_grid(grid, dims, d) for d in axes]
    nbr_m2 = [shift3d_grid(grid, dims, (-2 * d[0], -2 * d[1], -2 * d[2])) for d in axes]
    nbr_p2 = [shift3d_grid(grid, dims, (2 * d[0], 2 * d[1], 2 * d[2])) for d in axes]
    gsq = compute_sk_gsq_grid(grid, dims, dx)
    gsq_m1 = [shift3d_grid(gsq, dims, (-d[0], -d[1], -d[2])) for d in axes]
    gsq_p1 = [shift3d_grid(gsq, dims, d) for d in axes]
    out = []
    for idx, c in enumerate(grid):
        alpha, nu_t, bc, phi, chi, x, y, z, u, v, w, p_rgh, _, _, ox, oy, oz = c
        div_upw = p_in = p_out = 0.0
        for ax in range(3):
            fe_u, fe_a = sk_cicsam_east_fluxes_py(
                nbr_m1[ax][idx], gsq[idx], c, nbr_p1[ax][idx], gsq_p1[ax][idx], nbr_p2[ax][idx], ax, dt, dx, c_alpha
            )
            fw_u, fw_a = sk_cicsam_east_fluxes_py(
                nbr_m2[ax][idx], gsq_m1[ax][idx], nbr_m1[ax][idx], c, gsq[idx], nbr_p1[ax][idx], ax, dt, dx, c_alpha
            )
            div_upw += (fe_u - fw_u)
            p_in += max(0.0, -fe_a) + max(0.0, fw_a)
            p_out += max(0.0, fe_a) + max(0.0, -fw_a)
        vf = sk_cell_vol_frac(chi)
        a_upw = alpha - div_upw / vf
        r_pos = min(1.0, max(0.0, 1.0 - a_upw) * vf / (p_in + 1e-12))
        r_neg = min(1.0, max(0.0, a_upw) * vf / (p_out + 1e-12))
        out.append((alpha, nu_t, bc, phi, chi, x, y, z, u, v, w, p_rgh, r_pos, r_neg, ox, oy, oz))
    return out


def sk_alpha_substep_py(a_cur, a_nbr_m, a_nbr_p, c, cm, cp, div_tot, div_phi, cfg, sea):
    bc = c[2]
    if bc <= -1.125:
        return 0.0
    dx = cfg[1]
    phi, chi, x, y, z = c[3], c[4], c[5], c[6], c[7]
    vol_frac = sk_cell_vol_frac(chi)
    a_adv = clamp_py(a_cur - (div_tot - a_cur * div_phi) / vol_frac, 0.0, 1.0)
    a_calm = clamp_py(0.5 - z / dx, 0.0, 1.0)
    if phi <= -0.45 * dx:
        ws = wa = 0.0
        for ax in range(3):
            wm = is_fluid_dom_of(cm[ax][2]) * sk_is_act(cm[ax], dx) * clamp_py(1.0 - cm[ax][4], 0.0, 1.0)
            wp = is_fluid_dom_of(cp[ax][2]) * sk_is_act(cp[ax], dx) * clamp_py(1.0 - cp[ax][4], 0.0, 1.0)
            ws += wm + wp
            wa += wm * a_nbr_m[ax] + wp * a_nbr_p[ax]
        a_ext = (wa / max(ws, 1e-5)) if ws > 1e-5 else a_calm
    else:
        a_ext = a_adv
    sp_in = sp_in_of(bc)
    if sp_in > 0.0:
        a_wave, _, _, _ = stokes_wave_py(x, y, z, cfg, sea, sp_in)
        a_sp1 = lerp_py(a_ext, a_wave, sp_in)
    else:
        a_sp1 = a_ext
    sp_out = sp_out_of(bc)
    a_sp2 = lerp_py(a_sp1, a_calm, sp_out) if sp_out > 0.0 else a_sp1
    return clamp_py(a_sp2, 0.0, 1.0)


def oracle_sk1b_cicsam_advance(grid, dims, cfg, sea=SEA_OFF):
    dt, dx, _, c_alpha = cfg[0], cfg[1], cfg[2], cfg[3]
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nbr_m1 = [shift3d_grid(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    nbr_p1 = [shift3d_grid(grid, dims, d) for d in axes]
    nbr_m2 = [shift3d_grid(grid, dims, (-2 * d[0], -2 * d[1], -2 * d[2])) for d in axes]
    nbr_p2 = [shift3d_grid(grid, dims, (2 * d[0], 2 * d[1], 2 * d[2])) for d in axes]
    gsq = compute_sk_gsq_grid(grid, dims, dx)
    gsq_m1 = [shift3d_grid(gsq, dims, (-d[0], -d[1], -d[2])) for d in axes]
    gsq_p1 = [shift3d_grid(gsq, dims, d) for d in axes]
    out = []
    for idx, c in enumerate(grid):
        alpha, nu_t, bc, phi, chi, x, y, z, u, v, w, p_rgh, r_pos, r_neg, ox, oy, oz = c
        div_tot = 0.0
        for ax in range(3):
            cp_c, cm_c = nbr_p1[ax][idx], nbr_m1[ax][idx]
            fe_u, fe_a = sk_cicsam_east_fluxes_py(
                cm_c, gsq[idx], c, cp_c, gsq_p1[ax][idx], nbr_p2[ax][idx], ax, dt, dx, c_alpha
            )
            lam_e = min(r_neg, cp_c[12]) if fe_a >= 0.0 else min(cp_c[13], r_pos)
            fw_u, fw_a = sk_cicsam_east_fluxes_py(
                nbr_m2[ax][idx], gsq_m1[ax][idx], cm_c, c, gsq[idx], cp_c, ax, dt, dx, c_alpha
            )
            lam_w = min(cm_c[13], r_pos) if fw_a >= 0.0 else min(r_neg, cm_c[12])
            div_tot += (fe_u + lam_e * fe_a) - (fw_u + lam_w * fw_a)
        cm = [nbr_m1[ax][idx] for ax in range(3)]
        cp = [nbr_p1[ax][idx] for ax in range(3)]
        a_new = sk_alpha_substep_py(alpha, [m[0] for m in cm], [p[0] for p in cp], c, cm, cp, div_tot, 0.0, cfg, sea)
        out.append((a_new, nu_t, bc, phi, chi, x, y, z, u, v, w, p_rgh, r_pos, r_neg, ox, oy, oz))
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


def sk_spalding_wall_py(c, cm, cp, cfg, nu_mol):
    dx = cfg[1]
    bc = c[2]
    phi = c[3]
    gx = cp[0][3] - cm[0][3]
    gy = cp[1][3] - cm[1][3]
    gz = cp[2][3] - cm[2][3]
    inv_g = 1.0 / math.sqrt(gx * gx + gy * gy + gz * gz + 1e-12)
    n_hat = (gx * inv_g, gy * inv_g, gz * inv_g)
    cx = (1.0 if (cm[0][3] <= 0.0 or sk_open(cm[0], 0) < 0.5) else 0.0) + (1.0 if (cp[0][3] <= 0.0 or sk_open(c, 0) < 0.5) else 0.0)
    cy = (1.0 if (cm[1][3] <= 0.0 or sk_open(cm[1], 1) < 0.5) else 0.0) + (1.0 if (cp[1][3] <= 0.0 or sk_open(c, 1) < 0.5) else 0.0)
    cz = (1.0 if (cm[2][3] <= 0.0 or sk_open(cm[2], 2) < 0.5) else 0.0) + (1.0 if (cp[2][3] <= 0.0 or sk_open(c, 2) < 0.5) else 0.0)
    d_area = (cx * abs(n_hat[0]) + cy * abs(n_hat[1]) + cz * abs(n_hat[2])) * (dx * dx) if phi > 0.0 else 0.0

    if is_fluid_dom_of(bc) > 0.5 and phi > -0.45 * dx and d_area > 0.0:
        w_sum = 0.0
        u_out = [0.0, 0.0, 0.0]
        y_out = 0.0
        for ax in range(3):
            cn = cp[ax] if n_hat[ax] >= 0.0 else cm[ax]
            p_out = cn[3]
            bc_out = cn[2]
            if is_fluid_dom_of(bc_out) > 0.5 and p_out > phi and p_out > 0.25 * dx:
                w = n_hat[ax] * n_hat[ax]
                w_sum += w
                u_out[0] += cn[8] * w
                u_out[1] += cn[9] * w
                u_out[2] += cn[10] * w
                y_out += p_out * w
        if w_sum > 1e-6:
            u_ref = (u_out[0] / w_sum, u_out[1] / w_sum, u_out[2] / w_sum)
            y_ref = y_out / w_sum
        else:
            u_ref = (c[8], c[9], c[10])
            y_ref = max(phi, 0.5 * dx)

        ub = hull_body_vel_py(c[5], c[6], c[7], cfg)
        u_rel = (u_ref[0] - ub[0], u_ref[1] - ub[1], u_ref[2] - ub[2])
        n_len = math.sqrt(n_hat[0] ** 2 + n_hat[1] ** 2 + n_hat[2] ** 2 + 1e-24)
        nh = (n_hat[0] / n_len, n_hat[1] / n_len, n_hat[2] / n_len)
        vn = u_rel[0] * nh[0] + u_rel[1] * nh[1] + u_rel[2] * nh[2]
        u_tan_vec = (u_rel[0] - nh[0] * vn, u_rel[1] - nh[1] * vn, u_rel[2] - nh[2] * vn)
        u_tan_sq = u_tan_vec[0] ** 2 + u_tan_vec[1] ** 2 + u_tan_vec[2] ** 2
        u_tan_mag = math.sqrt(u_tan_sq + 1e-24) if u_tan_sq > 1e-24 else 0.0
        inv_ut = (1.0 / max(u_tan_mag, 1e-12)) if u_tan_mag > 1e-12 else 0.0
        t_hat = (u_tan_vec[0] * inv_ut, u_tan_vec[1] * inv_ut, u_tan_vec[2] * inv_ut)
        u_tau, nu_t_wall = spalding_wall_law_py(u_tan_mag, y_ref, nu_mol)
        return u_tau, nu_t_wall, d_area, n_hat, t_hat
    return 0.0, 0.0, 0.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)


def vreman_ratio_py(du_d):
    # du_d[ax][ci] = d(u_ci)/d(x_ax), matching Mat3(g0, g1, g2) where rows are g0, g1, g2
    # gradU.transpose has rows r0 = (du/dx, du/dy, du/dz), r1 = (dv/dx, ...), r2 = (dw/dx, ...)
    aa = sum(du_d[ax][ci] ** 2 for ax in range(3) for ci in range(3)) + 1e-12
    # B_beta for gradU^T: b_ij = sum_k gradU^T[k,i] * gradU^T[k,j] = sum_ci du_d[i][ci] * du_d[j][ci]
    # Wait: check stdlib/turbulence.lam vremanBInv(gradU.transpose)!
    # In stdlib/turbulence.lam: vremanBInv(g) takes rows (g.r0, g.r1, g.r2):
    # b00 = g.r0.normSq, b11 = g.r1.normSq, b22 = g.r2.normSq, b01 = g.r0.dot(g.r1), ...
    # For g = Mat3(g0, g1, g2).transpose: g.r_ci = (du_d[0][ci], du_d[1][ci], du_d[2][ci])
    r = [[du_d[0][ci], du_d[1][ci], du_d[2][ci]] for ci in range(3)]
    b00 = sum(x * x for x in r[0])
    b11 = sum(x * x for x in r[1])
    b22 = sum(x * x for x in r[2])
    b01 = sum(r[0][k] * r[1][k] for k in range(3))
    b02 = sum(r[0][k] * r[2][k] for k in range(3))
    b12 = sum(r[1][k] * r[2][k] for k in range(3))
    bb = max(0.0, b00 * b11 - b01 * b01 + b00 * b22 - b02 * b02 + b11 * b22 - b12 * b12)
    return math.sqrt(bb / aa + 1e-24) * 0.07225


def tvd_lw_face_scalar_py(q_l, q_r, dup_pos, dup_neg, u_fn, w_f):
    pos = u_fn >= 0.0
    q_d = q_l if pos else q_r
    d_dn = (q_r - q_l) if pos else (q_l - q_r)
    d_up = dup_pos if pos else dup_neg
    s = 1.0 if d_up >= 0.0 else -1.0
    a = s * d_up
    b = max(0.0, s * d_dn)
    return q_d + w_f * s * ((a * b) / (a + b + 1e-8))


def vof_air_stab_nu_py(alpha, vel, dx):
    if alpha < 0.25:
        u_mag = math.sqrt(vel[0] * vel[0] + vel[1] * vel[1] + vel[2] * vel[2] + 1e-12)
        w_spd = clamp_py((u_mag - 3.5) * 0.4, 0.0, 1.0)
        w_air = clamp_py((0.25 - alpha) * 4.0, 0.0, 1.0)
        w_air *= w_air
        return w_air * w_spd * 0.04 * dx * u_mag
    return 0.0


def vof_mom_visc_denom_py(d_diff):
    return 1.0 + max(d_diff - 0.5, 0.0)


def vof_mom_adv_denom_py(vel, dt_over_dx):
    co3d = (abs(vel[0]) + abs(vel[1]) + abs(vel[2])) * dt_over_dx
    return 1.0 + max(0.0, co3d - 0.55)


def vof_adaptive_subcycles_py(max_phi_full):
    if max_phi_full <= 0.33:
        return 2
    return int(math.floor(clamp_py((max_phi_full / 0.16) + 0.99999, 3.0, 16.0)))


def vof_adaptive_plic_pairs_py(max_phi_full):
    if max_phi_full <= 0.33:
        return 1
    return int(math.floor(clamp_py((max_phi_full / 0.32) + 0.99999, 2.0, 8.0)))


def sa_des_step_sk_py(nu_t, nu_mol, du_d, d_alpha_dz, inv_rho_c, trans_pos, trans_diag, fs_damp, d_des2, d_vol2, dt, wall_nu_t, nu_cap):
    w1 = (du_d[1][0] - du_d[0][1]) ** 2
    w2 = (du_d[2][0] - du_d[0][2]) ** 2
    w3 = (du_d[2][1] - du_d[1][2]) ** 2
    om2 = w1 + w2 + w3
    n2_buoy = (9.81 * 998.8 * inv_rho_c) * max(0.0, -d_alpha_dz)
    om2_eff = max(0.0, om2 - n2_buoy / 0.85)
    om_mag = math.sqrt(om2_eff + 1e-12)
    nu_p = max(0.0, nu_t)
    chi = nu_p / max(nu_mol, 1e-12)
    ft2 = 1.2 * math.exp(-0.5 * min(chi * chi, 50.0))
    prod_rate = 0.1355 * (1.0 - ft2) * om_mag * fs_damp
    dest_rate = ((3.2391 / (0.65 * 0.65)) / max(d_des2, 1e-12)) * nu_p
    nu_raw = (nu_p + dt * (max(0.0, prod_rate) * nu_p + max(0.0, trans_pos))) / (
        1.0 + dt * (max(0.0, -prod_rate) + dest_rate + max(0.0, trans_diag))
    )
    s2_v = (
        2.0 * (du_d[0][0] ** 2 + du_d[1][1] ** 2 + du_d[2][2] ** 2)
        + (du_d[1][0] + du_d[0][1]) ** 2
        + (du_d[2][0] + du_d[0][2]) ** 2
        + (du_d[2][1] + du_d[1][2]) ** 2
    )
    f_rot = min(1.0, om2_eff / (s2_v + 1e-12))
    nu_vreman = d_vol2 * vreman_ratio_py(du_d) * f_rot
    sgs_floor = min(max(1e-6, max(nu_vreman, wall_nu_t) * fs_damp), nu_cap)
    return clamp_py(nu_raw, sgs_floor, nu_cap)


def oracle_sk2_mom_sa_predict(grid, dims, cfg, sea=SEA_OFF):
    dt, dx = cfg[0], cfg[1]
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nbr_m1 = [shift3d_grid(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    nbr_p1 = [shift3d_grid(grid, dims, d) for d in axes]
    nbr_m2 = [shift3d_grid(grid, dims, (-2 * d[0], -2 * d[1], -2 * d[2])) for d in axes]
    nbr_p2 = [shift3d_grid(grid, dims, (2 * d[0], 2 * d[1], 2 * d[2])) for d in axes]
    inv_dx, inv_2dx, inv_dx2 = 1.0 / dx, 0.5 / dx, 1.0 / (dx * dx)
    dt_over_dx = dt * inv_dx
    dv = dx * dx * dx
    out = []
    for idx, c in enumerate(grid):
        alpha, nu_t, bc, phi, chi, x, y, z, u, v, w, p_rgh, p_prev, rhs, ox, oy, oz = c
        cm1 = [nbr_m1[ax][idx] for ax in range(3)]
        cp1 = [nbr_p1[ax][idx] for ax in range(3)]
        cm2 = [nbr_m2[ax][idx] for ax in range(3)]
        cp2 = [nbr_p2[ax][idx] for ax in range(3)]
        if bc <= -1.125:
            vel_out = (cm1[2][8], cm1[2][9], cm1[2][10]) if bc < -1.75 else (0.0, 0.0, 0.0)
            out.append((alpha, 0.0, bc, phi, chi, x, y, z, vel_out[0], vel_out[1], vel_out[2], p_rgh, p_prev, rhs, ox, oy, oz))
            continue
        fl_act = 1.0 if phi > -0.45 * dx else 0.0
        pore = clamp_py(1.0 - chi, 0.0, 1.0)
        rho_c = rho_of(alpha)
        vel_c = (u, v, w)
        op_m1 = [sk_face_open_p(cm1[ax], c, dx, ax) for ax in range(3)]
        op_p1 = [sk_face_open_p(c, cp1[ax], dx, ax) for ax in range(3)]
        op_m2 = [sk_face_open_p(cm2[ax], cm1[ax], dx, ax) for ax in range(3)]
        op_p2 = [sk_face_open_p(cp1[ax], cp2[ax], dx, ax) for ax in range(3)]

        grad_a_sq = trans_pos = trans_diag = d_alpha_dz = 0.0
        inv_rho_c = 1.0 / rho_c
        mu_eff_sa = mu_of(alpha) + rho_c * nu_t
        du_d = []
        for ax in range(3):
            a_nbr_m, a_nbr_p = cm1[ax][0], cp1[ax][0]
            a_m = lerp_py(alpha, a_nbr_m, op_m1[ax])
            a_p = lerp_py(alpha, a_nbr_p, op_p1[ax])
            da = (a_p - a_m) * inv_2dx
            grad_a_sq += da * da
            if ax == 2:
                d_alpha_dz = da
            nu_nbr_m, nu_nbr_p = cm1[ax][1], cp1[ax][1]
            mu_eff_m = (mu_of(a_nbr_m) + rho_of(a_nbr_m) * nu_nbr_m) if op_m1[ax] > 0.0 else mu_eff_sa
            mu_eff_p = (mu_of(a_nbr_p) + rho_of(a_nbr_p) * nu_nbr_p) if op_p1[ax] > 0.0 else mu_eff_sa
            hm_p = (2.0 * mu_eff_sa * mu_eff_p) / (mu_eff_sa + mu_eff_p + 1e-12)
            hm_m = (2.0 * mu_eff_m * mu_eff_sa) / (mu_eff_m + mu_eff_sa + 1e-12)
            g_m = op_m1[ax] * 1.5 * hm_m * (inv_dx2 * inv_rho_c)
            g_p = op_p1[ax] * 1.5 * hm_p * (inv_dx2 * inv_rho_c)
            va = vel_c[ax]
            a_upw = a_m if va >= 0.0 else a_p
            w_adv_rho = min(rho_of(a_upw) * inv_rho_c, 1.0)
            a_rate = (op_m1[ax] if va >= 0.0 else op_p1[ax]) * (abs(va) * inv_dx * w_adv_rho)
            nu_upw = nu_nbr_m if va >= 0.0 else nu_nbr_p
            trans_pos += g_m * nu_nbr_m + g_p * nu_nbr_p + a_rate * nu_upw
            trans_diag += g_m + g_p + a_rate
            vm_vec = (cm1[ax][8], cm1[ax][9], cm1[ax][10])
            vp_vec = (cp1[ax][8], cp1[ax][9], cp1[ax][10])
            du_d.append(
                tuple((lerp_py(vel_c[ci], vp_vec[ci], op_p1[ax]) - lerp_py(vel_c[ci], vm_vec[ci], op_m1[ax])) * inv_2dx for ci in range(3))
            )
        fs_damp = 1.0 / (1.0 + 0.5 * (dx * dx) * grad_a_sq)
        nu_mol = mu_of(alpha) / rho_c
        nu_cap = max(0.0, 0.08 * (dx * dx) / dt - nu_mol)
        u_tau, nu_t_wall, d_area, _, t_hat = sk_spalding_wall_py(c, cm1, cp1, cfg, nu_mol)
        nu_new = sa_des_step_sk_py(nu_t, nu_mol, du_d, d_alpha_dz, inv_rho_c, trans_pos, trans_diag, fs_damp, dx * dx, dx * dx, dt, nu_t_wall, nu_cap) * fl_act * pore
        mu_c = mu_of(alpha) + rho_c * (nu_new + vof_air_stab_nu_py(alpha, vel_c, dx))

        adv_tot = [0.0, 0.0, 0.0]
        visc_tot = [0.0, 0.0, 0.0]
        diag_muf = 0.0
        for ax in range(3):
            rho_m, rho_p = rho_of(cm1[ax][0]), rho_of(cp1[ax][0])
            qm2 = (cm2[ax][8], cm2[ax][9], cm2[ax][10])
            qm1 = (cm1[ax][8], cm1[ax][9], cm1[ax][10])
            qp1 = (cp1[ax][8], cp1[ax][9], cp1[ax][10])
            qp2 = (cp2[ax][8], cp2[ax][9], cp2[ax][10])
            ufw = tuple((qm1[ci] * rho_m + vel_c[ci] * rho_c) / (rho_m + rho_c) for ci in range(3))
            ufe = tuple((vel_c[ci] * rho_c + qp1[ci] * rho_p) / (rho_c + rho_p) for ci in range(3))
            cw3 = min(1.0, (abs(ufw[0]) + abs(ufw[1]) + abs(ufw[2])) * dt_over_dx)
            ce3 = min(1.0, (abs(ufe[0]) + abs(ufe[1]) + abs(ufe[2])) * dt_over_dx)
            u_wn = ufw[ax] * op_m1[ax]
            w_wf = (1.0 - cw3) * op_m1[ax]
            u_en = ufe[ax] * op_p1[ax]
            w_ef = (1.0 - ce3) * op_p1[ax]
            mu_m = mu_of(cm1[ax][0]) + rho_m * (cm1[ax][1] + vof_air_stab_nu_py(cm1[ax][0], qm1, dx))
            mu_p = mu_of(cp1[ax][0]) + rho_p * (cp1[ax][1] + vof_air_stab_nu_py(cp1[ax][0], qp1, dx))
            muf_p = ((2.0 * mu_c * mu_p) / (mu_c + mu_p + 1e-12)) * op_p1[ax]
            muf_m = ((2.0 * mu_c * mu_m) / (mu_c + mu_m + 1e-12)) * op_m1[ax]
            diag_muf += muf_p + muf_m
            for ci in range(3):
                qw = tvd_lw_face_scalar_py(qm1[ci], vel_c[ci], (qm1[ci] - qm2[ci]) * op_m2[ax], (vel_c[ci] - qp1[ci]) * op_p1[ax], u_wn, w_wf)
                qe = tvd_lw_face_scalar_py(vel_c[ci], qp1[ci], (vel_c[ci] - qm1[ci]) * op_m1[ax], (qp1[ci] - qp2[ci]) * op_p2[ax], u_en, w_ef)
                adv_tot[ci] += ((qe - vel_c[ci]) * u_en + (vel_c[ci] - qw) * u_wn) * inv_dx
                visc_tot[ci] += ((qp1[ci] - vel_c[ci]) * muf_p - (vel_c[ci] - qm1[ci]) * muf_m) * inv_dx

        denom_visc = vof_mom_visc_denom_py((diag_muf * inv_dx2 / rho_c) * dt)
        denom_adv = vof_mom_adv_denom_py(vel_c, dt_over_dx)
        vel_pred = [
            vel_c[ci] + dt * (visc_tot[ci] * inv_dx / (rho_c * denom_visc) - adv_tot[ci] / denom_adv) + t_hat[ci] * (-(u_tau * u_tau) * d_area * dt / dv)
            for ci in range(3)
        ]
        cz_m_vel = (cm1[2][8], cm1[2][9], cm1[2][10])
        u_out, v_out, w_out = apply_vel_bc_py(vel_pred, phi, bc, x, y, z, cz_m_vel, cfg, sea)
        out.append((alpha, nu_new, bc, phi, chi, x, y, z, u_out, v_out, w_out, p_rgh, p_prev, rhs, ox, oy, oz))
    return out


def _sk_sst_tanh_pos_py(x):
    xc = max(0.0, min(12.0, x))
    em = math.exp(-2.0 * xc)
    return (1.0 - em) / (1.0 + em)


def _sk_sst_freestream_init_py(u_ref, nu_mol):
    u_eff = max(abs(u_ref), 0.25)
    k_inf = max(1.5 * (0.01 * u_eff) ** 2, 1e-6)
    w_inf = max(1.0, min(1e5, k_inf / (0.1 * max(nu_mol, 1e-12))))
    return (k_inf, w_inf)


def _sk_sst_step_cell_py(
    k_in, w_in, y_wall, g_rows, grad_a_sq,
    lap_k, lap_w, adv_k, adv_w, gkw,
    nu_mol, u_tau, nu_tw, has_wall,
    dx, dt, nu_cap, lam2=0.05, fs_damp=0.5,
):
    beta_star, sqrt_bs, a1, kappa = 0.09, 0.3, 0.31, 0.41
    sk1, sk2, sw1, sw2 = 0.85, 1.0, 0.5, 0.856
    b1, b2, g1, g2 = 0.075, 0.0828, 5.0 / 9.0, 0.44
    k_min, w_min, w_max = 1e-8, 1e-3, 1e6
    k_cur = max(k_in, k_min)
    w_cur = max(w_min, min(w_max, w_in))
    r0, r1, r2 = g_rows
    s2 = 2.0 * (r0[0] ** 2 + r1[1] ** 2 + r2[2] ** 2) + (r1[0] + r0[1]) ** 2 + (r2[0] + r0[2]) ** 2 + (r2[1] + r1[2]) ** 2
    om2 = (r1[0] - r0[1]) ** 2 + (r2[0] - r0[2]) ** 2 + (r2[1] - r1[2]) ** 2
    s_mag = math.sqrt(s2 + 1e-12)

    y = max(y_wall, 1e-6)
    y2 = y * y
    np_ = max(nu_mol, 1e-12)
    sk_cur = math.sqrt(max(k_cur, 1e-12))
    cd = max(2.0 * sw2 * gkw / max(w_cur, 1e-6), 1e-10)
    tv = 500.0 * np_ / (y2 * max(w_cur, 1e-6))
    arg1 = min(min(max(sk_cur / (beta_star * max(w_cur, 1e-6) * y), tv), 4.0 * sw2 * max(k_cur, 1e-12) / (cd * y2)), 10.0)
    a1sq = arg1 * arg1
    f1 = _sk_sst_tanh_pos_py(a1sq * a1sq)
    arg2 = min(max(2.0 * sk_cur / (beta_star * max(w_cur, 1e-6) * y), tv), 10.0)
    f2 = _sk_sst_tanh_pos_py(arg2 * arg2)

    sk = sk2 + f1 * (sk1 - sk2)
    sw = sw2 + f1 * (sw1 - sw2)
    beta = b2 + f1 * (b1 - b2)
    gamma = g2 + f1 * (g1 - g2)

    def _ev(k_v, w_v, f2_v):
        kp = max(k_v, 0.0)
        wp = max(w_v, 1e-6)
        if lam2 > 0.0:
            pr = min(s2 / (om2 + 1e-10 * s2 + 1e-12), 1e6)
            wlf = (lam2 * (b2 / (beta_star * g2))) * pr * wp
        else:
            wlf = 0.0
        weff = max(wp, wlf)
        denom = max(max(a1 * weff, s_mag * f2_v), 1e-12)
        return (a1 * kp) / denom, weff

    nut_cur, weff = _ev(k_cur, w_cur, f2)
    nut_cur = min(nut_cur, nu_cap)
    dx2 = dx * dx
    a_int = max(0.0, min(1.0, max(fs_damp, 0.0) * grad_a_sq * dx2)) ** 2
    w_tgt = min(600.0 * np_ / (b1 * max(dx2, 1e-12)), 1e4)
    s_fs_w = a_int * beta * w_tgt * w_tgt
    w_dest_ref = max(w_cur, a_int * w_tgt)

    pk = min(nut_cur * s2, 10.0 * beta_star * k_cur * w_cur)
    pw = gamma * min(s2, 10.0 * beta_star * w_cur * max(weff, s_mag * f2 / a1))
    cd_term = (2.0 * (1.0 - f1) * sw2 * gkw) / w_cur
    cd_pos, cd_neg = max(cd_term, 0.0), max(-cd_term, 0.0)
    nd_k = min(nu_mol + sk * nut_cur, nu_cap)
    nd_w = min(nu_mol + sw * nut_cur, nu_cap)
    k_free = max(k_min, min(100.0, max(k_cur + dt * (pk + nd_k * lap_k - adv_k), k_min) / (1.0 + dt * beta_star * w_cur)))
    w_free = max(w_min, min(w_max, max(w_cur + dt * (pw + cd_pos + nd_w * lap_w - adv_w + s_fs_w), w_min) / (1.0 + dt * (beta * w_dest_ref + cd_neg / w_cur))))
    if has_wall > 0.5:
        ut = max(u_tau, 0.0)
        w_vis = 6.0 * np_ / (b1 * y2)
        w_log = ut / (sqrt_bs * kappa * y)
        w_wall = math.hypot(w_vis, w_log)
        f_log = (w_log / max(w_wall, 1e-12)) ** 2
        k_wall = (ut * ut / sqrt_bs) * f_log
        k_new = max(k_min, min(100.0, k_free * (1.0 - f_log) + k_wall))
        w_new = max(w_min, min(w_max, w_wall))
    else:
        k_new, w_new = k_free, w_free
    arg2_new = min(max(2.0 * math.sqrt(max(k_new, 1e-12)) / (beta_star * max(w_new, 1e-6) * y), 500.0 * np_ / (y2 * max(w_new, 1e-6))), 10.0)
    f2_new = _sk_sst_tanh_pos_py(arg2_new * arg2_new)
    nut_sst, _ = _ev(k_new, w_new, f2_new)
    nut_raw = max(nut_sst, nu_tw) if has_wall > 0.5 else nut_sst
    nut_out = max(0.0, min(nu_cap, nut_raw))
    return (k_new, w_new), nut_out


def oracle_sk2_mom_sst_predict(grid, kw_in, dims, cfg, sea=SEA_OFF):
    dt, dx, u_inf = cfg[0], cfg[1], cfg[2]
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nbr_m1 = [shift3d_grid(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    nbr_p1 = [shift3d_grid(grid, dims, d) for d in axes]
    nbr_m2 = [shift3d_grid(grid, dims, (-2 * d[0], -2 * d[1], -2 * d[2])) for d in axes]
    nbr_p2 = [shift3d_grid(grid, dims, (2 * d[0], 2 * d[1], 2 * d[2])) for d in axes]
    kw_m1 = [shift3d_grid(kw_in, dims, (-d[0], -d[1], -d[2])) for d in axes]
    kw_p1 = [shift3d_grid(kw_in, dims, d) for d in axes]
    inv_dx, inv_2dx, inv_dx2 = 1.0 / dx, 0.5 / dx, 1.0 / (dx * dx)
    dt_over_dx = dt * inv_dx
    dv = dx * dx * dx
    neg_cut = -0.45 * dx

    def _rkw(kv, kinf):
        return kv if (kv[0] > 0.0 and kv[1] > 0.0) else kinf

    out_grid = []
    out_kw = []
    for idx, c in enumerate(grid):
        alpha, _, bc, phi, chi, x, y, z, u, v, w, p_rgh, p_prev, rhs, ox, oy, oz = c
        cm1 = [nbr_m1[ax][idx] for ax in range(3)]
        cp1 = [nbr_p1[ax][idx] for ax in range(3)]
        cm2 = [nbr_m2[ax][idx] for ax in range(3)]
        cp2 = [nbr_p2[ax][idx] for ax in range(3)]
        if bc <= -1.125:
            vel_out = (cm1[2][8], cm1[2][9], cm1[2][10]) if bc < -1.75 else (0.0, 0.0, 0.0)
            out_grid.append((alpha, 0.0, bc, phi, chi, x, y, z, vel_out[0], vel_out[1], vel_out[2], p_rgh, p_prev, rhs, ox, oy, oz))
            out_kw.append((0.0, 0.0))
            continue
        if phi <= neg_cut:
            ub = hull_body_vel_py(x, y, z, cfg)
            cz_m_vel = (cm1[2][8], cm1[2][9], cm1[2][10])
            u_out, v_out, w_out = apply_vel_bc_py(ub, phi, bc, x, y, z, cz_m_vel, cfg, sea)
            out_grid.append((alpha, 0.0, bc, phi, chi, x, y, z, u_out, v_out, w_out, p_rgh, p_prev, rhs, ox, oy, oz))
            out_kw.append((0.0, 0.0))
            continue

        pore = clamp_py(1.0 - chi, 0.0, 1.0)
        rho_c = rho_of(alpha)
        nu_mol = mu_of(alpha) / rho_c
        nu_cap = max(0.0, 0.08 * (dx * dx) / dt - nu_mol)
        vel_c = (u, v, w)
        kw_inf = _sk_sst_freestream_init_py(u_inf, nu_mol)
        k_c, w_c = _rkw(kw_in[idx], kw_inf)

        op_m1 = [sk_face_open_p(cm1[ax], c, dx, ax) for ax in range(3)]
        op_p1 = [sk_face_open_p(c, cp1[ax], dx, ax) for ax in range(3)]
        op_m2 = [sk_face_open_p(cm2[ax], cm1[ax], dx, ax) for ax in range(3)]
        op_p2 = [sk_face_open_p(cp1[ax], cp2[ax], dx, ax) for ax in range(3)]

        grad_a_sq = lap_k = lap_w = adv_k = adv_w = gkw = 0.0
        du_d = []
        for ax in range(3):
            da_m = (cm1[ax][0] - alpha) * op_m1[ax]
            da_p = (cp1[ax][0] - alpha) * op_p1[ax]
            grad_a_sq += ((da_p - da_m) * inv_2dx) ** 2
            km_raw = _rkw(kw_m1[ax][idx], kw_inf)
            kp_raw = _rkw(kw_p1[ax][idx], kw_inf)
            dk_m = (km_raw[0] - k_c) * op_m1[ax]
            dk_p = (kp_raw[0] - k_c) * op_p1[ax]
            dw_m = (km_raw[1] - w_c) * op_m1[ax]
            dw_p = (kp_raw[1] - w_c) * op_p1[ax]
            lap_k += (dk_p + dk_m) * inv_dx2
            lap_w += (dw_p + dw_m) * inv_dx2
            va = vel_c[ax]
            adv_k += va * ((-dk_m) if va >= 0.0 else dk_p) * inv_dx
            adv_w += va * ((-dw_m) if va >= 0.0 else dw_p) * inv_dx
            gkw += ((dk_p - dk_m) * inv_2dx) * ((dw_p - dw_m) * inv_2dx)
            vm_vec = (cm1[ax][8], cm1[ax][9], cm1[ax][10])
            vp_vec = (cp1[ax][8], cp1[ax][9], cp1[ax][10])
            du_d.append(
                tuple(((vp_vec[ci] - vel_c[ci]) * op_p1[ax] - (vm_vec[ci] - vel_c[ci]) * op_m1[ax]) * inv_2dx for ci in range(3))
            )

        u_tau, nu_t_wall, d_area, _, t_hat = sk_spalding_wall_py(c, cm1, cp1, cfg, nu_mol)
        has_wall = 1.0 if d_area > 0.0 else 0.0
        y_wall = max(phi, 0.5 * dx)
        kw_st, nu_sst_raw = _sk_sst_step_cell_py(
            k_c, w_c, y_wall, du_d, grad_a_sq,
            lap_k, lap_w, adv_k, adv_w, gkw,
            nu_mol, u_tau, nu_t_wall, has_wall,
            dx, dt, nu_cap, 0.05, 4.0,
        )
        sp_tot = min(abs(bc), 1.0)
        kw_out = (lerp_py(kw_st[0], kw_inf[0], sp_tot), lerp_py(kw_st[1], kw_inf[1], sp_tot)) if sp_tot > 0.0 else kw_st
        nu_new = nu_sst_raw * pore
        mu_c = mu_of(alpha) + rho_c * (nu_new + vof_air_stab_nu_py(alpha, vel_c, dx))

        adv_tot = [0.0, 0.0, 0.0]
        visc_tot = [0.0, 0.0, 0.0]
        diag_muf = 0.0
        for ax in range(3):
            rho_m, rho_p = rho_of(cm1[ax][0]), rho_of(cp1[ax][0])
            qm2 = (cm2[ax][8], cm2[ax][9], cm2[ax][10])
            qm1 = (cm1[ax][8], cm1[ax][9], cm1[ax][10])
            qp1 = (cp1[ax][8], cp1[ax][9], cp1[ax][10])
            qp2 = (cp2[ax][8], cp2[ax][9], cp2[ax][10])
            ufw = tuple((qm1[ci] * rho_m + vel_c[ci] * rho_c) / (rho_m + rho_c) for ci in range(3))
            ufe = tuple((vel_c[ci] * rho_c + qp1[ci] * rho_p) / (rho_c + rho_p) for ci in range(3))
            cw3 = min(1.0, (abs(ufw[0]) + abs(ufw[1]) + abs(ufw[2])) * dt_over_dx)
            ce3 = min(1.0, (abs(ufe[0]) + abs(ufe[1]) + abs(ufe[2])) * dt_over_dx)
            u_wn = ufw[ax] * op_m1[ax]
            w_wf = (1.0 - cw3) * op_m1[ax]
            u_en = ufe[ax] * op_p1[ax]
            w_ef = (1.0 - ce3) * op_p1[ax]
            mu_m = mu_of(cm1[ax][0]) + rho_m * (cm1[ax][1] + vof_air_stab_nu_py(cm1[ax][0], qm1, dx))
            mu_p = mu_of(cp1[ax][0]) + rho_p * (cp1[ax][1] + vof_air_stab_nu_py(cp1[ax][0], qp1, dx))
            muf_p = ((2.0 * mu_c * mu_p) / (mu_c + mu_p + 1e-12)) * op_p1[ax]
            muf_m = ((2.0 * mu_c * mu_m) / (mu_c + mu_m + 1e-12)) * op_m1[ax]
            diag_muf += muf_p + muf_m
            for ci in range(3):
                qw = tvd_lw_face_scalar_py(qm1[ci], vel_c[ci], (qm1[ci] - qm2[ci]) * op_m2[ax], (vel_c[ci] - qp1[ci]) * op_p1[ax], u_wn, w_wf)
                qe = tvd_lw_face_scalar_py(vel_c[ci], qp1[ci], (vel_c[ci] - qm1[ci]) * op_m1[ax], (qp1[ci] - qp2[ci]) * op_p2[ax], u_en, w_ef)
                adv_tot[ci] += ((qe - vel_c[ci]) * u_en + (vel_c[ci] - qw) * u_wn) * inv_dx
                visc_tot[ci] += ((qp1[ci] - vel_c[ci]) * muf_p - (vel_c[ci] - qm1[ci]) * muf_m) * inv_dx

        denom_visc = vof_mom_visc_denom_py((diag_muf * inv_dx2 / rho_c) * dt)
        denom_adv = vof_mom_adv_denom_py(vel_c, dt_over_dx)
        vel_pred = [
            vel_c[ci] + dt * (visc_tot[ci] * inv_dx / (rho_c * denom_visc) - adv_tot[ci] / denom_adv) + t_hat[ci] * (-(u_tau * u_tau) * d_area * dt / dv)
            for ci in range(3)
        ]
        cz_m_vel = (cm1[2][8], cm1[2][9], cm1[2][10])
        u_out, v_out, w_out = apply_vel_bc_py(vel_pred, phi, bc, x, y, z, cz_m_vel, cfg, sea)
        out_grid.append((alpha, nu_new, bc, phi, chi, x, y, z, u_out, v_out, w_out, p_rgh, p_prev, rhs, ox, oy, oz))
        out_kw.append(kw_out)
    return out_grid, out_kw


def oracle_sk2_mom_sa_visc(grid, dims, cfg, sea=SEA_OFF):
    """Viscous + SA + Spalding hull wall-shear predictor (NO velocity advection), paired with `sk1_plic_advect`."""
    dt, dx = cfg[0], cfg[1]
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nbr_m1 = [shift3d_grid(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    nbr_p1 = [shift3d_grid(grid, dims, d) for d in axes]
    inv_dx, inv_2dx, inv_dx2 = 1.0 / dx, 0.5 / dx, 1.0 / (dx * dx)
    dv = dx * dx * dx
    out = []
    for idx, c in enumerate(grid):
        alpha, nu_t, bc, phi, chi, x, y, z, u, v, w, p_rgh, p_prev, rhs, ox, oy, oz = c
        cm1 = [nbr_m1[ax][idx] for ax in range(3)]
        cp1 = [nbr_p1[ax][idx] for ax in range(3)]
        if bc <= -1.125:
            vel_out = (cm1[2][8], cm1[2][9], cm1[2][10]) if bc < -1.75 else (0.0, 0.0, 0.0)
            out.append((alpha, 0.0, bc, phi, chi, x, y, z, vel_out[0], vel_out[1], vel_out[2], p_rgh, p_prev, rhs, ox, oy, oz))
            continue
        if phi <= -0.45 * dx:
            ub = hull_body_vel_py(x, y, z, cfg)
            u_out, v_out, w_out = apply_vel_bc_py(ub, phi, bc, x, y, z, (cm1[2][8], cm1[2][9], cm1[2][10]), cfg, sea)
            out.append((alpha, 0.0, bc, phi, chi, x, y, z, u_out, v_out, w_out, p_rgh, p_prev, rhs, ox, oy, oz))
            continue
        pore = clamp_py(1.0 - chi, 0.0, 1.0)
        rho_c = rho_of(alpha)
        vel_c = (u, v, w)
        op_m1 = [sk_face_open_p(cm1[ax], c, dx, ax) for ax in range(3)]
        op_p1 = [sk_face_open_p(c, cp1[ax], dx, ax) for ax in range(3)]
        grad_a_sq = trans_pos = trans_diag = d_alpha_dz = 0.0
        inv_rho_c = 1.0 / rho_c
        mu_eff_sa = mu_of(alpha) + rho_c * nu_t
        du_d = []
        for ax in range(3):
            a_nbr_m, a_nbr_p = cm1[ax][0], cp1[ax][0]
            a_m = lerp_py(alpha, a_nbr_m, op_m1[ax])
            a_p = lerp_py(alpha, a_nbr_p, op_p1[ax])
            da = (a_p - a_m) * inv_2dx
            grad_a_sq += da * da
            if ax == 2:
                d_alpha_dz = da
            nu_nbr_m, nu_nbr_p = cm1[ax][1], cp1[ax][1]
            mu_eff_m = (mu_of(a_nbr_m) + rho_of(a_nbr_m) * nu_nbr_m) if op_m1[ax] > 0.0 else mu_eff_sa
            mu_eff_p = (mu_of(a_nbr_p) + rho_of(a_nbr_p) * nu_nbr_p) if op_p1[ax] > 0.0 else mu_eff_sa
            hm_p = (2.0 * mu_eff_sa * mu_eff_p) / (mu_eff_sa + mu_eff_p + 1e-12)
            hm_m = (2.0 * mu_eff_m * mu_eff_sa) / (mu_eff_m + mu_eff_sa + 1e-12)
            g_m = op_m1[ax] * 1.5 * hm_m * (inv_dx2 * inv_rho_c)
            g_p = op_p1[ax] * 1.5 * hm_p * (inv_dx2 * inv_rho_c)
            va = vel_c[ax]
            a_upw = a_m if va >= 0.0 else a_p
            w_adv_rho = min(rho_of(a_upw) * inv_rho_c, 1.0)
            a_rate = (op_m1[ax] if va >= 0.0 else op_p1[ax]) * (abs(va) * inv_dx * w_adv_rho)
            nu_upw = nu_nbr_m if va >= 0.0 else nu_nbr_p
            trans_pos += g_m * nu_nbr_m + g_p * nu_nbr_p + a_rate * nu_upw
            trans_diag += g_m + g_p + a_rate
            vm_vec = (cm1[ax][8], cm1[ax][9], cm1[ax][10])
            vp_vec = (cp1[ax][8], cp1[ax][9], cp1[ax][10])
            du_d.append(tuple((lerp_py(vel_c[ci], vp_vec[ci], op_p1[ax]) - lerp_py(vel_c[ci], vm_vec[ci], op_m1[ax])) * inv_2dx for ci in range(3)))
        fs_damp = 1.0 / (1.0 + 0.5 * (dx * dx) * grad_a_sq)
        nu_mol = mu_of(alpha) / rho_c
        nu_cap = max(0.0, 0.08 * (dx * dx) / dt - nu_mol)
        u_tau, nu_t_wall, d_area, _, t_hat = sk_spalding_wall_py(c, cm1, cp1, cfg, nu_mol)
        nu_new = sa_des_step_sk_py(nu_t, nu_mol, du_d, d_alpha_dz, inv_rho_c, trans_pos, trans_diag, fs_damp, dx * dx, dx * dx, dt, nu_t_wall, nu_cap) * pore
        mu_c = mu_of(alpha) + rho_c * (nu_new + vof_air_stab_nu_py(alpha, vel_c, dx))
        visc_tot = [0.0, 0.0, 0.0]
        diag_muf = 0.0
        for ax in range(3):
            rho_m, rho_p = rho_of(cm1[ax][0]), rho_of(cp1[ax][0])
            qm1 = (cm1[ax][8], cm1[ax][9], cm1[ax][10])
            qp1 = (cp1[ax][8], cp1[ax][9], cp1[ax][10])
            mu_m = mu_of(cm1[ax][0]) + rho_m * (cm1[ax][1] + vof_air_stab_nu_py(cm1[ax][0], qm1, dx))
            mu_p = mu_of(cp1[ax][0]) + rho_p * (cp1[ax][1] + vof_air_stab_nu_py(cp1[ax][0], qp1, dx))
            muf_p = ((2.0 * mu_c * mu_p) / (mu_c + mu_p + 1e-12)) * op_p1[ax]
            muf_m = ((2.0 * mu_c * mu_m) / (mu_c + mu_m + 1e-12)) * op_m1[ax]
            diag_muf += muf_p + muf_m
            for ci in range(3):
                visc_tot[ci] += ((qp1[ci] - vel_c[ci]) * muf_p - (vel_c[ci] - qm1[ci]) * muf_m) * inv_dx
        denom_visc = vof_mom_visc_denom_py((diag_muf * inv_dx2 / rho_c) * dt)
        vel_pred = [
            vel_c[ci] + dt * (visc_tot[ci] * inv_dx / (rho_c * denom_visc)) + (t_hat[ci] * (-(u_tau * u_tau) * d_area * dt / dv) if d_area > 0.0 else 0.0)
            for ci in range(3)
        ]
        cz_m_vel = (cm1[2][8], cm1[2][9], cm1[2][10])
        u_out, v_out, w_out = apply_vel_bc_py(vel_pred, phi, bc, x, y, z, cz_m_vel, cfg, sea)
        out.append((alpha, nu_new, bc, phi, chi, x, y, z, u_out, v_out, w_out, p_rgh, p_prev, rhs, ox, oy, oz))
    return out


def oracle_sk3_prgh_rhs_init(grid, dims, cfg, sea=SEA_OFF):
    dt, dx = cfg[0], cfg[1]
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nbr_m = [shift3d_grid(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    nbr_p = [shift3d_grid(grid, dims, d) for d in axes]
    out = []
    for idx, c in enumerate(grid):
        alpha, nu_t, bc, phi, chi, x, y, z, us, vs, ws, p_rgh, _, _, ox, oy, oz = c
        if bc <= -1.125:
            out.append((alpha, nu_t, bc, phi, chi, x, y, z, us, vs, ws, 0.0, 0.0, 0.0, ox, oy, oz))
            continue
        fl_act = 1.0 if phi > -0.45 * dx else 0.0
        rho_c, gz_c = rho_of(alpha), gz_of(z)
        vel_c = (us, vs, ws)
        ub_c = hull_body_vel_py(x, y, z, cfg)
        div_uf = 0.0
        for ax in range(3):
            cm, cp = nbr_m[ax][idx], nbr_p[ax][idx]
            op_p, op_m = sk_face_open_p(c, cp, dx, ax), sk_face_open_p(cm, c, dx, ax)
            hap_p, hap_m = sk_face_hull_ap(c, cp, dx, ax), sk_face_hull_ap(cm, c, dx, ax)
            rho_p, rho_m = rho_of(cp[0]), rho_of(cm[0])
            bp, bm = (2.0 / (rho_c + rho_p)) * op_p, (2.0 / (rho_c + rho_m)) * op_m
            gzf_p, gzf_m = 0.5 * (gz_c + gz_of(cp[7])), 0.5 * (gz_of(cm[7]) + gz_c)
            ub_p = hull_body_vel_py(cp[5], cp[6], cp[7], cfg)
            ub_m = hull_body_vel_py(cm[5], cm[6], cm[7], cfg)
            uf_east = 0.5 * (vel_c[ax] + cp[8 + ax]) * op_p + dt * bp * gzf_p * (rho_p - rho_c) / dx + hap_p * 0.5 * (ub_c[ax] + ub_p[ax])
            uf_west = 0.5 * (cm[8 + ax] + vel_c[ax]) * op_m + dt * bm * gzf_m * (rho_c - rho_m) / dx + hap_m * 0.5 * (ub_m[ax] + ub_c[ax])
            div_uf += (uf_east - uf_west)
        rhs_new = (dx / dt) * div_uf * fl_act
        sp_in = sp_in_of(bc)
        if sp_in > 0.0:
            _, _, _, prgh_wave = stokes_wave_py(x, y, z, cfg, sea, sp_in)
            p_sp1 = lerp_py(p_rgh, prgh_wave, sp_in)
        else:
            p_sp1 = p_rgh
        sp_out = sp_out_of(bc)
        p_sp2 = p_sp1 * (1.0 - sp_out) if sp_out > 0.0 else p_sp1
        p_clean = p_sp2 * fl_act
        out.append((alpha, nu_t, bc, phi, chi, x, y, z, us, vs, ws, p_clean, p_clean, rhs_new, ox, oy, oz))
    return out


def oracle_sk4_prgh_poisson(grid, dims, cfg, sea=SEA_OFF):
    dx, omega_j, beta_hb = cfg[1], cfg[4], cfg[5]
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nbr_m = [shift3d_grid(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    nbr_p = [shift3d_grid(grid, dims, d) for d in axes]
    out = []
    for idx, c in enumerate(grid):
        alpha, nu_t, bc, phi, chi, x, y, z, us, vs, ws, p_rgh, p_prev, rhs, ox, oy, oz = c
        if bc <= -1.125 or phi <= -0.45 * dx:
            out.append((alpha, nu_t, bc, phi, chi, x, y, z, us, vs, ws, 0.0, p_rgh, rhs, ox, oy, oz))
            continue
        rho_c = rho_of(alpha)
        b_tot = 1e-9
        p_weighted = 0.0
        for ax in range(3):
            cm, cp = nbr_m[ax][idx], nbr_p[ax][idx]
            bp = (2.0 / (rho_c + rho_of(cp[0]))) * sk_face_open_p(c, cp, dx, ax)
            bm = (2.0 / (rho_c + rho_of(cm[0]))) * sk_face_open_p(cm, c, dx, ax)
            b_tot += (bp + bm)
            p_weighted += bp * cp[11] + bm * cm[11]
        p_star = (p_weighted - rhs) / b_tot
        p_jac = lerp_py(p_rgh, p_star, omega_j)
        p_hb = p_jac + beta_hb * (p_jac - p_prev)
        sp_in = sp_in_of(bc)
        if sp_in > 0.0:
            _, _, _, prgh_wave = stokes_wave_py(x, y, z, cfg, sea, sp_in)
            p_sp1 = lerp_py(p_hb, prgh_wave, 0.5 * sp_in)
        else:
            p_sp1 = p_hb
        sp_out = sp_out_of(bc)
        p_next = p_sp1 * (1.0 - 0.5 * sp_out) if sp_out > 0.0 else p_sp1
        out.append((alpha, nu_t, bc, phi, chi, x, y, z, us, vs, ws, p_next, p_rgh, rhs, ox, oy, oz))
    return out


def oracle_sk4_prgh_poisson_pcg(grid, dims, cfg, sea=SEA_OFF):
    nx, ny, nz = dims
    n = nx * ny * nz
    dx = cfg[1]
    omega_eff = max((1.0 + cfg[5]) * cfg[4], 0.1)
    eps_reg = 1e-9
    active = [is_fluid_dom_of(c[2]) * (1.0 if c[3] > -0.45 * dx else 0.0) for c in grid]
    # (dx_i, dy_i, dz_i, ax, is_plus)
    nbr_specs = (
        (-1, 0, 0, 0, False), (1, 0, 0, 0, True),
        (0, -1, 0, 1, False), (0, 1, 0, 1, True),
        (0, 0, -1, 2, False), (0, 0, 1, 2, True),
    )

    diag_extra = [0.0] * n
    rhs_sp = [0.0] * n
    b_face_sum = [0.0] * n
    total_ext = 0.0
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                idx = (ix * ny + iy) * nz + iz
                ac = active[idx]
                if ac < 0.5:
                    continue
                c = grid[idx]
                rho_c = rho_of(c[0])
                b_sum = 0.0
                ext_i = 0.0
                for dx_i, dy_i, dz_i, ax, is_plus in nbr_specs:
                    jdx = (((ix + dx_i) % nx) * ny + ((iy + dy_i) % ny)) * nz + ((iz + dz_i) % nz)
                    cn = grid[jdx]
                    op_f = sk_face_open_p(c, cn, dx, ax) if is_plus else sk_face_open_p(cn, c, dx, ax)
                    bf = (2.0 / (rho_c + rho_of(cn[0]))) * op_f
                    b_sum += bf
                    if active[jdx] < 0.5:
                        ext_i += bf
                b_face_sum[idx] = b_sum
                sp_in = sp_in_of(c[2])
                w_in = 0.5 * sp_in
                w_out = 0.5 * sp_out_of(c[2])
                c_k = (1.0 - w_out) * (1.0 - w_in)
                b_tot = b_sum + eps_reg
                gamma = ((1.0 - c_k) / (c_k * omega_eff)) * b_tot
                _, _, _, prgh_wave = stokes_wave_py(c[5], c[6], c[7], cfg, sea, sp_in)
                diag_extra[idx] = gamma
                rhs_sp[idx] = (w_in / ((1.0 - w_in) * omega_eff)) * b_tot * prgh_wave
                total_ext += ext_i + gamma

    is_closed = total_ext <= 1e-12
    pin_idx = n
    if is_closed:
        max_b = max((b_face_sum[idx] for idx in range(n) if active[idx] > 0.5), default=0.0)
        thresh_b = 0.5 * max_b
        for idx in range(n):
            if active[idx] > 0.5 and b_face_sum[idx] >= thresh_b and b_face_sum[idx] > 0.0:
                pin_idx = idx
                break
    active_eff = [0.0 if (is_closed and idx == pin_idx) else active[idx] for idx in range(n)]
    n_act = max(sum(active), 1.0)
    rhs_raw = [(-grid[idx][13] + rhs_sp[idx]) * active[idx] for idx in range(n)]
    rhs_mean = sum(rhs_raw) / n_act

    A = np.zeros((n, n), dtype=np.float64)
    b = np.zeros(n, dtype=np.float64)
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                idx = (ix * ny + iy) * nz + iz
                ae = active_eff[idx]
                if ae < 0.5:
                    A[idx, idx] = 1.0
                    b[idx] = 0.0
                    continue
                c = grid[idx]
                rho_c = rho_of(c[0])
                b_sum = eps_reg + diag_extra[idx]
                for dx_i, dy_i, dz_i, ax, is_plus in nbr_specs:
                    jdx = (((ix + dx_i) % nx) * ny + ((iy + dy_i) % ny)) * nz + ((iz + dz_i) % nz)
                    cn = grid[jdx]
                    op_f = sk_face_open_p(c, cn, dx, ax) if is_plus else sk_face_open_p(cn, c, dx, ax)
                    bf = (2.0 / (rho_c + rho_of(cn[0]))) * op_f
                    b_sum += bf
                    if active_eff[jdx] > 0.5:
                        A[idx, jdx] -= bf
                A[idx, idx] += b_sum
                b[idx] = (rhs_raw[idx] - (rhs_mean if is_closed else 0.0)) * ae
    p_sol = np.linalg.solve(A, b)
    rel = float(np.linalg.norm(b - A @ p_sol) / max(np.linalg.norm(b), 1.0))
    assert rel < 1e-12, f"sk4_prgh_poisson_pcg oracle residual {rel}"
    out = []
    for idx, c in enumerate(grid):
        alpha, nu_t, bc, phi, chi, x, y, z, us, vs, ws, p_rgh, p_prev, rhs, ox, oy, oz = c
        p_next = float(p_sol[idx]) * active_eff[idx]
        out.append((alpha, nu_t, bc, phi, chi, x, y, z, us, vs, ws, p_next, p_rgh, rhs, ox, oy, oz))
    return out


def oracle_sk4_prgh_mg(grid, dims, cfg, sea=SEA_OFF, check_tol=2e-3):
    dx = cfg[1]
    omega_eff = max((1.0 + cfg[5]) * cfg[4], 0.1)
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nbr_m = [shift3d_grid(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    nbr_p = [shift3d_grid(grid, dims, d) for d in axes]
    active, bx_a, by_a, bz_a, dex_a, b0, p0 = [], [], [], [], [], [], []
    for idx, c in enumerate(grid):
        alpha, _, bc, phi, _, x, y, z, _, _, _, p_rgh, _, rhs, _, _, _ = c
        rho_c = rho_of(alpha)
        f_axes = []
        open_sum = 0.0
        for ax in range(3):
            cm, cp = nbr_m[ax][idx], nbr_p[ax][idx]
            raw_m = sk_face_open_p(cm, c, dx, ax)
            raw_p = sk_face_open_p(c, cp, dx, ax)
            op_m = raw_m if raw_m > 1.0e-6 else 0.0
            op_p = raw_p if raw_p > 1.0e-6 else 0.0
            open_sum += op_m + op_p
            bm = (2.0 / (rho_c + rho_of(cm[0]))) * op_m
            bp = (2.0 / (rho_c + rho_of(cp[0]))) * op_p
            f_axes.append((bm, bp))
        bx, by, bz = f_axes
        b_sum = bx[0] + bx[1] + by[0] + by[1] + bz[0] + bz[1]
        ac = 1.0 if (is_fluid_dom_of(bc) > 0.5 and phi > -0.45 * dx and open_sum > 0.0) else 0.0
        w_in = 0.5 * sp_in_of(bc)
        w_out = 0.5 * sp_out_of(bc)
        c_k = (1.0 - w_out) * (1.0 - w_in)
        gamma = ac * ((1.0 - c_k) / (c_k * omega_eff)) * b_sum
        active.append(ac)
        bx_a.append(bx); by_a.append(by); bz_a.append(bz); dex_a.append(gamma)
        if ac > 0.5:
            sp_in = sp_in_of(bc)
            if sp_in > 0.0:
                _, _, _, prgh_wave = stokes_wave_py(x, y, z, cfg, sea, sp_in)
                rhs_sp = (w_in / ((1.0 - w_in) * omega_eff)) * b_sum * prgh_wave
            else:
                rhs_sp = 0.0
            b0.append(-rhs + rhs_sp)
            p0.append(p_rgh)
        else:
            b0.append(0.0)
            p0.append(0.0)
    p_sol, norm0, norm1 = cut_mg_solve_periodic_5s_py(active, bx_a, by_a, bz_a, dex_a, b0, p0, dims)
    assert norm1 < check_tol * max(norm0, 1e-12), f"sk4_prgh_mg residual {norm0:.3e} -> {norm1:.3e}"
    return [
        (c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9], c[10], p_sol[i] * active[i], c[11], c[13], c[14], c[15], c[16])
        for i, c in enumerate(grid)
    ]


def oracle_sk5_vel_correct(grid, dims, cfg, sea=SEA_OFF):
    dt, dx = cfg[0], cfg[1]
    u_cap = 2.5 * dx / max(dt, 1e-12)
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nbr_m = [shift3d_grid(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    nbr_p = [shift3d_grid(grid, dims, d) for d in axes]
    out = []
    for idx, c in enumerate(grid):
        alpha, nu_t, bc, phi, chi, x, y, z, us, vs, ws, p_rgh, p_prev, rhs, ox, oy, oz = c
        cm = [nbr_m[ax][idx] for ax in range(3)]
        cp = [nbr_p[ax][idx] for ax in range(3)]
        cz_m_vel = (cm[2][8], cm[2][9], cm[2][10])
        if bc <= -1.125:
            vel_out = cz_m_vel if bc < -1.75 else (0.0, 0.0, 0.0)
            out.append((alpha, nu_t, bc, phi, chi, x, y, z, vel_out[0], vel_out[1], vel_out[2], p_rgh, p_prev, rhs, ox, oy, oz))
            continue
        rho_c, gz_c = rho_of(alpha), gz_of(z)
        vel_s = (us, vs, ws)
        vel_corr = []
        for ax in range(3):
            op_p, op_m = sk_face_open_p(c, cp[ax], dx, ax), sk_face_open_p(cm[ax], c, dx, ax)
            bp = (2.0 / (rho_c + rho_of(cp[ax][0]))) * op_p
            bm = (2.0 / (rho_c + rho_of(cm[ax][0]))) * op_m
            gzf_p = 0.5 * (gz_c + gz_of(cp[ax][7]))
            gzf_m = 0.5 * (gz_of(cm[ax][7]) + gz_c)
            dp_p = (cp[ax][11] - p_rgh) - gzf_p * (rho_of(cp[ax][0]) - rho_c)
            dp_m = (p_rgh - cm[ax][11]) - gzf_m * (rho_c - rho_of(cm[ax][0]))
            gp_p = bp * (dp_p / dx)
            gp_m = bm * (dp_m / dx)
            op_sum = op_p + op_m
            delta = (dt * (gp_p + gp_m) / op_sum) if op_sum > 1e-6 else 0.0
            vel_corr.append(clamp_py(vel_s[ax] - delta, -u_cap, u_cap))
        u_out, v_out, w_out = apply_vel_bc_py(vel_corr, phi, bc, x, y, z, cz_m_vel, cfg, sea)
        out.append((alpha, nu_t, bc, phi, chi, x, y, z, u_out, v_out, w_out, p_rgh, p_prev, rhs, ox, oy, oz))
    return out


def oracle_sk5_vof_vel_step(grid, dims, cfg, sea=SEA_OFF):
    dt, dx, _, c_alpha = cfg[0], cfg[1], cfg[2], cfg[3]
    w_cic = clamp_py(c_alpha, 0.0, 1.0)
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nbr_m1 = [shift3d_grid(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    nbr_p1 = [shift3d_grid(grid, dims, d) for d in axes]

    op_axes, phi_full_axes = [], []
    max_phi = 0.0
    for ax in range(3):
        ops, phis = [], []
        for idx, c_l in enumerate(grid):
            c_r = nbr_p1[ax][idx]
            a_l, a_r = c_l[0], c_r[0]
            vel_l, vel_r = c_l[8 + ax], c_r[8 + ax]
            p_l, p_r = c_l[11], c_r[11]
            open_vof = sk_face_open_vof(c_l, c_r, dx, ax)
            rho_l, rho_r = rho_of(a_l), rho_of(a_r)
            beta_f = 2.0 / (rho_l + rho_r)
            gz_f = 0.5 * (gz_of(c_l[7]) + gz_of(c_r[7]))
            dp_bf = (p_r - p_l) - gz_f * (rho_r - rho_l)
            phi_raw = (0.5 * (vel_l + vel_r) - (dt / dx) * beta_f * dp_bf) * open_vof
            phi_full = (dt / dx) * phi_raw
            max_phi = max(max_phi, abs(phi_full))
            ops.append(open_vof)
            phis.append(phi_full)
        op_axes.append(ops)
        phi_full_axes.append(phis)

    n_sub = vof_adaptive_subcycles_py(max_phi)
    inv_n = 1.0 / float(n_sub)
    phi_axes = [[clamp_py(p * inv_n, -0.165, 0.165) for p in phis] for phis in phi_full_axes]

    op_w_axes = [shift3d_grid(op_axes[ax], dims, (-d[0], -d[1], -d[2])) for ax, d in enumerate(axes)]
    op_ee_axes = [shift3d_grid(op_axes[ax], dims, d) for ax, d in enumerate(axes)]
    phi_w_axes = [shift3d_grid(phi_axes[ax], dims, (-d[0], -d[1], -d[2])) for ax, d in enumerate(axes)]
    div_phi_grid = [
        sum(phi_axes[ax][idx] - phi_w_axes[ax][idx] for ax in range(3))
        for idx in range(len(grid))
    ]
    import plic_vof_oracle as pvo
    neg_cut = -0.45 * dx
    body_cut = []
    for idx, c in enumerate(grid):
        bc_c, phi_c, chi_c = c[2], c[3], c[4]
        if bc_c > -1.125 and phi_c > neg_cut:
            is_cut = chi_c > 0.0
            for ax in range(3):
                cm = nbr_m1[ax][idx]
                cp = nbr_p1[ax][idx]
                if (cm[2] > -1.125 and (cm[3] <= neg_cut or cm[14 + ax] < 1.0)) or (
                    cp[2] > -1.125 and (cp[3] <= neg_cut or c[14 + ax] < 1.0)
                ):
                    is_cut = True
            body_cut.append(1.0 if is_cut else 0.0)
        else:
            body_cut.append(0.0)
    vol_fracs = [sk_cell_vol_frac(c[4]) for c in grid]

    a_cur = [c[0] for c in grid]
    for _ in range(n_sub):
        am1 = [shift3d_grid(a_cur, dims, (-d[0], -d[1], -d[2])) for d in axes]
        ap1 = [shift3d_grid(a_cur, dims, d) for d in axes]
        ap2 = [shift3d_grid(a_cur, dims, (2 * d[0], 2 * d[1], 2 * d[2])) for d in axes]

        gsq = []
        div_phi_masked = []
        for idx, ac in enumerate(a_cur):
            s = 0.0
            for ax in range(3):
                am_ref = lerp_py(ac, am1[ax][idx], op_w_axes[ax][idx])
                ap_ref = lerp_py(ac, ap1[ax][idx], op_axes[ax][idx])
                da = 0.5 * (ap_ref - am_ref)
                s += da * da
            gsq.append(s)
            dm = max(
                body_cut[idx],
                pvo.vof_bulk_phase_ramp7(
                    ac,
                    am1[0][idx], ap1[0][idx],
                    am1[1][idx], ap1[1][idx],
                    am1[2][idx], ap1[2][idx],
                    op_w_axes[0][idx], op_axes[0][idx],
                    op_w_axes[1][idx], op_axes[1][idx],
                    op_w_axes[2][idx], op_axes[2][idx],
                ),
            )
            div_phi_masked.append(dm * div_phi_grid[idx])
        gsq_p1 = [shift3d_grid(gsq, dims, d) for d in axes]

        ex_axes = []
        for ax in range(3):
            ef = []
            for idx, a_l in enumerate(a_cur):
                a_ll, a_r, a_rr = am1[ax][idx], ap1[ax][idx], ap2[ax][idx]
                a_ll_ref = lerp_py(a_l, a_ll, op_w_axes[ax][idx])
                a_rr_ref = lerp_py(a_r, a_rr, op_ee_axes[ax][idx])
                phi_lam = phi_axes[ax][idx]
                pos = phi_lam >= 0.0
                don = a_l if pos else a_r
                acc = a_r if pos else a_l
                upr = a_ll_ref if pos else a_rr_ref
                f_upw = phi_lam * don
                c_cfl = min(abs(phi_lam), 1.0)
                omc = 1.0 - c_cfl
                pc = c_cfl * omc
                d_up = don - upr
                d_dn = acc - don
                da_sq = (a_r - a_l) ** 2
                g3d = max(da_sq, 0.5 * (gsq[idx] + gsq_p1[ax][idx]))
                gam = min(1.0, (1.5 * da_sq) / (g3d + 1e-8))
                s_up = 1.0 if d_up >= 0.0 else -1.0
                s_ph = 1.0 if pos else -1.0
                u_v = s_up * d_up
                d_v = max(0.0, s_up * d_dn)
                m_vl = (pc * u_v * d_v) / (u_v + d_v + 1e-6)
                chi_c = min(c_cfl * d_v, omc * u_v)
                cuq = min(chi_c, pc * (u_v + 3.0 * d_v) * 0.125)
                m_cic = lerp_py(cuq, chi_c, gam)
                a_anti = (s_ph * s_up) * lerp_py(m_vl, m_cic, w_cic)
                ef.append((f_upw, a_anti))
            ex_axes.append(ef)

        wx_axes = [shift3d_grid(ex_axes[ax], dims, (-d[0], -d[1], -d[2])) for ax, d in enumerate(axes)]
        r_lims = []
        for idx, ac in enumerate(a_cur):
            div_upw = p_in = p_out = 0.0
            for ax in range(3):
                ue, ae = ex_axes[ax][idx]
                uw, aw = wx_axes[ax][idx]
                div_upw += ue - uw
                p_in += max(-ae, 0.0) + max(aw, 0.0)
                p_out += max(ae, 0.0) + max(-aw, 0.0)
            vf = vol_fracs[idx]
            a_low = ac - (div_upw - ac * div_phi_masked[idx]) / vf
            r_p = min(1.0, max(0.0, 1.0 - a_low) * vf / (p_in + 1e-12))
            r_m = min(1.0, max(0.0, a_low) * vf / (p_out + 1e-12))
            r_lims.append((r_p, r_m))

        r_p1 = [shift3d_grid(r_lims, dims, d) for d in axes]
        ftot_axes = []
        for ax in range(3):
            ft = []
            for idx in range(len(a_cur)):
                ue, ae = ex_axes[ax][idx]
                r_l, r_r = r_lims[idx], r_p1[ax][idx]
                lim = min(r_l[1], r_r[0]) if ae >= 0.0 else min(r_l[0], r_r[1])
                ft.append(ue + ae * lim)
            ftot_axes.append(ft)
        ftot_w = [shift3d_grid(ftot_axes[ax], dims, (-d[0], -d[1], -d[2])) for ax, d in enumerate(axes)]

        a_next = []
        for idx, (ac, c) in enumerate(zip(a_cur, grid)):
            div_tot = sum(ftot_axes[ax][idx] - ftot_w[ax][idx] for ax in range(3)) - ac * div_phi_masked[idx]
            cm = [nbr_m1[ax][idx] for ax in range(3)]
            cp = [nbr_p1[ax][idx] for ax in range(3)]
            a_next.append(sk_alpha_substep_py(
                ac, [am1[ax][idx] for ax in range(3)], [ap1[ax][idx] for ax in range(3)],
                c, cm, cp, div_tot, 0.0, cfg, sea,
            ))
        a_cur = a_next

    vel_cells = oracle_sk5_vel_correct(grid, dims, cfg, sea)
    out = []
    for c_old, c_vel, a_new in zip(grid, vel_cells, a_cur):
        a_old, nu_t, bc, phi, chi, x, y, z, _, _, _, p_old, _, rhs, ox, oy, oz = c_old
        u_n, v_n, w_n = c_vel[8], c_vel[9], c_vel[10]
        active = is_fluid_dom_of(bc) * (1.0 if phi > -0.45 * dx else 0.0)
        p_warm = (p_old + (rho_of(a_new) - rho_of(a_old)) * gz_of(z)) * active
        out.append((a_new, nu_t, bc, phi, chi, x, y, z, u_n, v_n, w_n, p_warm, p_old, rhs, ox, oy, oz))
    return out


def oracle_sk1_plic_advect(grid, dims, cfg, sea=SEA_OFF):
    import plic_vof_oracle as pvo
    dt, dx = cfg[0], cfg[1]
    dt_over_dx = dt / dx
    neg_cut = -0.45 * dx
    u_cap = 2.5 * dx / max(dt, 1e-12)
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nbr_m1 = [shift3d_grid(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    nbr_p1 = [shift3d_grid(grid, dims, d) for d in axes]
    g_pres = []
    for idx, c in enumerate(grid):
        if c[2] <= -1.125 or c[3] <= neg_cut:
            g_pres.append((0.0, 0.0, 0.0))
            continue
        alpha_c = c[0]
        rho_c = rho_of(alpha_c)
        inv_rho_c = 1.0 / rho_c
        gz_c = gz_of(c[7])
        p_rgh = c[11]
        gp_vec = []
        for ax in range(3):
            cm = nbr_m1[ax][idx]
            cp = nbr_p1[ax][idx]
            op_p = sk_face_open_p(c, cp, dx, ax)
            op_m = sk_face_open_p(cm, c, dx, ax)
            if op_p > 0.0:
                a_n = cp[0]
                dp = cp[11] - p_rgh
                if a_n == alpha_c:
                    gp_p = (inv_rho_c * op_p) * dp
                else:
                    rho_n = rho_of(a_n)
                    gz_f = 0.5 * (gz_c + gz_of(cp[7]))
                    gp_p = ((2.0 / (rho_c + rho_n)) * op_p) * (dp - gz_f * (rho_n - rho_c))
            else:
                gp_p = 0.0
            if op_m > 0.0:
                a_n = cm[0]
                dp = p_rgh - cm[11]
                if a_n == alpha_c:
                    gp_m = (inv_rho_c * op_m) * dp
                else:
                    rho_n = rho_of(a_n)
                    gz_f = 0.5 * (gz_c + gz_of(cm[7]))
                    gp_m = ((2.0 / (rho_c + rho_n)) * op_m) * (dp - gz_f * (rho_c - rho_n))
            else:
                gp_m = 0.0
            op_sum = op_p + op_m
            raw = dt_over_dx * (gp_p + gp_m)
            delta = raw * 0.5 if op_sum == 2.0 else (raw / op_sum if op_sum > 1e-6 else 0.0)
            gp_vec.append(delta)
        g_pres.append((gp_vec[0], gp_vec[1], gp_vec[2]))
    g_p1 = [shift3d_grid(g_pres, dims, d) for d in axes]

    op_full_x, op_full_y, op_full_z = [], [], []
    a0, vfs, v0 = [], [], []
    max_phi = 0.0
    for idx, c_l in enumerate(grid):
        gc = g_pres[idx]
        for ax, lst in ((0, op_full_x), (1, op_full_y), (2, op_full_z)):
            c_r = nbr_p1[ax][idx]
            open_vof = sk_face_open_vof(c_l, c_r, dx, ax)
            if open_vof <= 0.0:
                lst.append((0.0, 0.0))
            else:
                gr = g_p1[ax][idx]
                u_star_l = (c_l[8] + gc[0], c_l[9] + gc[1], c_l[10] + gc[2])[ax]
                u_star_r = (c_r[8] + gr[0], c_r[9] + gr[1], c_r[10] + gr[2])[ax]
                a_l, a_r = c_l[0], c_r[0]
                if a_l == a_r:
                    grad_term = (c_r[11] - c_l[11]) / rho_of(a_l)
                else:
                    rho_l, rho_r = rho_of(a_l), rho_of(a_r)
                    gz_f = 0.5 * (gz_of(c_l[7]) + gz_of(c_r[7]))
                    grad_term = (2.0 / (rho_l + rho_r)) * ((c_r[11] - c_l[11]) - gz_f * (rho_r - rho_l))
                phi_raw = (0.5 * (u_star_l + u_star_r) - dt_over_dx * grad_term) * open_vof
                phi_full = dt_over_dx * phi_raw
                max_phi = max(max_phi, abs(phi_full))
                lst.append((open_vof, phi_full))
        a0.append(c_l[0])
        vfs.append(sk_cell_vol_frac(c_l[4]))
        v0.append((c_l[8], c_l[9], c_l[10]))

    n_pairs = vof_adaptive_plic_pairs_py(max_phi)
    inv_n = 0.5 / float(n_pairs)
    op_x = [(o, clamp_py(p * inv_n, -0.165, 0.165)) for o, p in op_full_x]
    op_y = [(o, clamp_py(p * inv_n, -0.165, 0.165)) for o, p in op_full_y]
    op_z = [(o, clamp_py(p * inv_n, -0.165, 0.165)) for o, p in op_full_z]

    a_cur, v_cur = a0, v0
    for _ in range(n_pairs):
        a1_raw, v1_raw = pvo.plic_mom_wy_step_volfrac_xyz(a_cur, v_cur, vfs, op_x, op_y, op_z, dims, u_cap, cancel_dil3=False, f32=True)
        a1_m1 = [shift3d_grid(a1_raw, dims, (-d[0], -d[1], -d[2])) for d in axes]
        a1_p1 = [shift3d_grid(a1_raw, dims, d) for d in axes]
        a1, v1 = [], []
        for idx, (c, ac, vc) in enumerate(zip(grid, a1_raw, v1_raw)):
            bc, phi, x, y, z = c[2], c[3], c[5], c[6], c[7]
            cm = [nbr_m1[ax][idx] for ax in range(3)]
            cp = [nbr_p1[ax][idx] for ax in range(3)]
            a_out = sk_alpha_substep_py(ac, [a1_m1[ax][idx] for ax in range(3)], [a1_p1[ax][idx] for ax in range(3)], c, cm, cp, 0.0, 0.0, cfg, sea)
            if bc <= -1.125:
                v_out = vc if bc < -1.75 else (0.0, 0.0, 0.0)
            elif phi <= neg_cut:
                v_out = hull_body_vel_py(x, y, z, cfg)
            else:
                v_out = vc
            a1.append(a_out)
            v1.append(v_out)

        a2_raw, v2_raw = pvo.plic_mom_wy_step_volfrac_zyx(a1, v1, vfs, op_x, op_y, op_z, dims, u_cap, cancel_dil3=False, f32=True)
        a2_m1 = [shift3d_grid(a2_raw, dims, (-d[0], -d[1], -d[2])) for d in axes]
        a2_p1 = [shift3d_grid(a2_raw, dims, d) for d in axes]
        v2_zm = shift3d_grid(v2_raw, dims, (0, 0, -1))
        a_next, v_next = [], []
        for idx, (c, ac, vc, vzm) in enumerate(zip(grid, a2_raw, v2_raw, v2_zm)):
            bc, phi, x, y, z = c[2], c[3], c[5], c[6], c[7]
            cm = [nbr_m1[ax][idx] for ax in range(3)]
            cp = [nbr_p1[ax][idx] for ax in range(3)]
            a_new = sk_alpha_substep_py(ac, [a2_m1[ax][idx] for ax in range(3)], [a2_p1[ax][idx] for ax in range(3)], c, cm, cp, 0.0, 0.0, cfg, sea)
            if bc <= -1.125:
                v_new = vzm if bc < -1.75 else (0.0, 0.0, 0.0)
            elif phi <= neg_cut:
                v_new = hull_body_vel_py(x, y, z, cfg)
            else:
                v_new = vc
            a_next.append(a_new)
            v_next.append(v_new)
        a_cur, v_cur = a_next, v_next

    out = []
    for c, a_new, v_new in zip(grid, a_cur, v_cur):
        a_old, nu_t, bc, phi, chi, x, y, z, _, _, _, p_old, _, rhs, ox, oy, oz = c
        if bc <= -1.125 or phi <= neg_cut:
            p_warm = 0.0
        elif a_new != a_old:
            p_warm = p_old + (rho_of(a_new) - rho_of(a_old)) * gz_of(z)
        else:
            p_warm = p_old
        out.append((a_new, nu_t, bc, phi, chi, x, y, z, v_new[0], v_new[1], v_new[2], p_warm, p_old, rhs, ox, oy, oz))
    return out


def oracle_sk6_cfl_diag(grid, dims, cfg):
    dt, dx = cfg[0], cfg[1]
    dt_over_dx = dt / dx
    neg_cut = -0.45 * dx
    u_cap = 2.5 * dx / max(dt, 1e-12)
    u_clip_thr = 0.99 * u_cap
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nbr_p = [shift3d_grid(grid, dims, d) for d in axes]
    max_co = max_uw = max_ua = vel_hits = vof_hits = max_phi = 0.0
    for idx, c in enumerate(grid):
        if c[2] <= -1.125 or c[3] <= neg_cut:
            continue
        vx, vy, vz = abs(c[8]), abs(c[9]), abs(c[10])
        um = max(vx, vy, vz)
        max_co = max(max_co, um * dt_over_dx)
        if c[0] >= 0.5:
            max_uw = max(max_uw, um)
        else:
            max_ua = max(max_ua, um)
        vel_hits += (1.0 if vx >= u_clip_thr else 0.0) + (1.0 if vy >= u_clip_thr else 0.0) + (1.0 if vz >= u_clip_thr else 0.0)
        for ax in range(3):
            c_r = nbr_p[ax][idx]
            open_vof = sk_face_open_vof(c, c_r, dx, ax)
            pf = abs(0.5 * (c[8 + ax] + c_r[8 + ax]) * open_vof * dt_over_dx)
            max_phi = max(max_phi, pf)
            if pf > 2.64:
                vof_hits += 1.0
    return jpair(jpair(max_co, max_uw), jpair(jpair(max_ua, vel_hits), jpair(vof_hits, max_phi)))


def oracle_sk6_forces_moments(grid, dims, cfg):
    dx = cfg[1]
    area = dx * dx
    dv = dx * area
    x_cg, y_cg, z_cg = cfg[18], cfg[19], cfg[20]
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nbr_m = [shift3d_grid(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    nbr_p = [shift3d_grid(grid, dims, d) for d in axes]

    a_eff = []
    for idx, c in enumerate(grid):
        alpha, phi = c[0], c[3]
        if phi > -0.45 * dx:
            a_eff.append(alpha)
        else:
            ws = wa = 0.0
            for ax in range(2):
                cm, cp = nbr_m[ax][idx], nbr_p[ax][idx]
                wm = is_fluid_dom_of(cm[2]) * sk_is_act(cm, dx) * clamp_py(1.0 - cm[4], 0.0, 1.0)
                wp = is_fluid_dom_of(cp[2]) * sk_is_act(cp, dx) * clamp_py(1.0 - cp[4], 0.0, 1.0)
                ws += wm + wp
                wa += wm * cm[0] + wp * cp[0]
            a_eff.append((wa / max(ws, 1e-6)) if ws > 1e-6 else alpha)
    a_eff_zp = shift3d_grid(a_eff, dims, (0, 0, 1))

    water_vol = mix_ke = fx_tot = fy_tot = fz_tot = mx_tot = my_tot = mz_tot = 0.0
    for idx, c in enumerate(grid):
        alpha, _, bc, phi, chi, x, y, z, u, v, w, p_rgh, _, _, _, _, _ = c
        if bc <= -1.125:
            continue
        ns_c = not_wall_of(bc)
        fl_act = 1.0 if phi > -0.45 * dx else 0.0
        vol_frac = sk_cell_vol_frac(chi)
        rho_c = rho_of(alpha)
        gz = gz_of(z)

        water_vol += fl_act * vol_frac * alpha * dv
        mix_ke += fl_act * 0.5 * rho_c * vol_frac * (u * u + v * v + w * w) * dv

        cm = [nbr_m[ax][idx] for ax in range(3)]
        cp = [nbr_p[ax][idx] for ax in range(3)]
        op_zp = sk_face_open_p(c, cp[2], dx, 2)
        op_tank_zp = ns_c * not_wall_of(cp[2][2])
        op_block_zp = op_tank_zp - op_zp
        # Tank-wall faces keep the part the craft leaves uncovered, so wall pressure is not counted as craft force.
        wall_m = [1.0 - not_wall_of(n[2]) for n in cm]
        wall_p = [1.0 - not_wall_of(n[2]) for n in cp]
        d_op_x, d_op_y, d_op_z = (
            (sk_face_open_p(cm[ax], c, dx, ax) + wall_m[ax] * sk_open(cm[ax], ax))
            - (sk_face_open_p(c, cp[ax], dx, ax) + wall_p[ax] * sk_open(c, ax))
            for ax in range(3)
        )

        fx_pres = fl_act * area * d_op_x * (p_rgh - rho_c * gz)
        fy_pres = fl_act * area * d_op_y * (p_rgh - rho_c * gz)
        fz_dyn = fl_act * area * d_op_z * p_rgh

        rho_eff_c = rho_of(a_eff[idx])
        rho_eff_zp = rho_of(a_eff_zp[idx])
        gzf_zp = 0.5 * (gz + gz_of(cp[2][7]))
        fz_iface = area * op_block_zp * gzf_zp * (rho_eff_zp - rho_eff_c)
        fz_buoy = rho_eff_c * GRAV * chi * dv
        # No water pushes on craft area resting on the tank floor or lid, but fz_buoy assumes water all around.
        # An inactive cell counts as fully covering the wall, as in fz_dyn.
        cover_zm = wall_m[2] * (1.0 - fl_act * sk_open(cm[2], 2))
        cover_zp = wall_p[2] * (1.0 - fl_act * sk_open(c, 2))
        fz_contact = area * rho_eff_c * (cover_zm * 0.5 * (gz + gz_of(cm[2][7])) - cover_zp * gzf_zp)

        nu_mol = mu_of(alpha) / rho_c
        u_tau, _, d_area, _, t_hat = sk_spalding_wall_py(c, cm, cp, cfg, nu_mol)
        shear_mag = rho_c * (u_tau * u_tau) * d_area
        dfx = fx_pres + t_hat[0] * shear_mag
        dfy = fy_pres + t_hat[1] * shear_mag
        dfz = fz_dyn + fz_iface + fz_buoy + fz_contact + t_hat[2] * shear_mag

        rx, ry, rz = x - x_cg, y - y_cg, z - z_cg
        fx_tot += dfx
        fy_tot += dfy
        fz_tot += dfz
        mx_tot += ry * dfz - rz * dfy
        my_tot += rz * dfx - rx * dfz
        mz_tot += rx * dfy - ry * dfx
    return jpair(
        jpair(water_vol, mix_ke),
        jpair(
            jpair(fx_tot, jpair(fy_tot, fz_tot)),
            jpair(mx_tot, jpair(my_tot, mz_tot)),
        ),
    )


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
    g_a_1a = oracle_sk1a_cicsam_limiters(g_a, dims, cfg_a)
    g_b_1a = oracle_sk1a_cicsam_limiters(g_b, dims, cfg_b)
    g_a_3 = oracle_sk3_prgh_rhs_init(g_a, dims, cfg_a)
    g_b_3 = oracle_sk3_prgh_rhs_init(g_b, dims, cfg_b)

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

    # Verify converged Jacobi (`sk4_prgh_poisson`) matches `sk4_prgh_poisson_pcg` on ALL cells
    g_a_jac = g_a_3
    for _ in range(1500):
        g_a_jac = oracle_sk4_prgh_poisson(g_a_jac, dims, cfg_a, sea_a)
    g_a_pcg = oracle_sk4_prgh_poisson_pcg(g_a_3, dims, cfg_a, sea_a)
    p_sk_max = max(abs(c[11]) for c in g_a_pcg)
    sk_sp_diff = max(abs(a[11] - b[11]) for a, b in zip(g_a_jac, g_a_pcg)) / max(p_sk_max, 1.0)
    assert sk_sp_diff < 1e-8, f"sk4 wave-maker/beach Jacobi-vs-PCG fixed-point mismatch: {sk_sp_diff:.3e}"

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

    g_c_3 = oracle_sk3_prgh_rhs_init(make_closed_grid(3, cfg_b), dims, cfg_b)
    out_pcg_c = oracle_sk4_prgh_poisson_pcg(g_c_3, dims, cfg_b, SEA_OFF)
    out_mg_c = oracle_sk4_prgh_mg(g_c_3, dims, cfg_b, SEA_OFF)

    def wrap_tests(fn, ga_in, gb_in, out_is_grid=True, with_sea=False, with_mg_shapes=False):
        shapes = cut_mg_coarse_shapes_j(dims) if with_mg_shapes else []
        if with_sea:
            oa, ob = fn(ga_in, dims, cfg_a, sea_a), fn(gb_in, dims, cfg_b, SEA_OFF)
            ex_a, ex_b = [j_sea(sea_a), *shapes], [j_sea(SEA_OFF), *shapes]
        else:
            oa, ob = fn(ga_in, dims, cfg_a), fn(gb_in, dims, cfg_b)
            ex_a, ex_b = [*shapes], [*shapes]
        return [
            {
                "in": [[j_cell(c) for c in ga_in], j_dims(dims), j_cfg(cfg_a), *ex_a],
                "out": [j_cell(c) for c in oa] if out_is_grid else oa,
            },
            {
                "in": [[j_cell(c) for c in gb_in], j_dims(dims), j_cfg(cfg_b), *ex_b],
                "out": [j_cell(c) for c in ob] if out_is_grid else ob,
            },
        ]

    def j_vec3(v):
        return jpair(float(v[0]), jpair(float(v[1]), float(v[2])))

    def j_brick_geom(b):
        return jpair(j_vec3(b["origin"]), jpair(j_vec3(b["spacing"]), float(b["sym_value"])))

    def oracle_sk0_sdf_brick_hull(g_in, brick, demi_off, cfg):
        dx_c = cfg[1]
        eps_sdf = cfg[17]
        cg = (cfg[18], cfg[19], cfg[20])
        rot_t = quat_to_rot_transpose(cfg[21], cfg[22], cfg[23], cfg[24])
        coeffs = brick["coeffs_f32"].astype(float).tolist()

        def phi_fn(pt):
            return sample_brick_phi_py(
                coeffs, brick["dims"], brick["sym_axis"], brick["origin"], brick["spacing"],
                brick["sym_value"], cg, rot_t, demi_off, pt,
            )

        out = []
        for c in g_in:
            bc = c[2]
            pos = (c[5], c[6], c[7])
            phi = phi_fn(pos)
            chi_new = sk_smoothstep_chi(phi, eps_sdf) * is_fluid_dom_of(bc)
            ox, oy, oz = sample_fn_open_py(pos, bc, phi, dx_c, phi_fn)
            out.append((c[0], c[1], bc, phi, chi_new, *c[5:14], ox, oy, oz))
        return out

    brick_a = bake_analytic_hull_brick(*cfg_a[12:17], spacing=0.05, padding=0.10)
    brick_b = bake_analytic_hull_brick(*cfg_b[12:17], spacing=0.05, padding=0.10)
    demi_a, demi_b = 0.0, 0.08
    out_brick_a = oracle_sk0_sdf_brick_hull(g_a_nochi, brick_a, demi_a, cfg_a)
    out_brick_b = oracle_sk0_sdf_brick_hull(g_b_nochi, brick_b, demi_b, cfg_b)
    brick_tests = [
        {
            "in": [
                [j_cell(c) for c in g_a_nochi],
                [float(v) for v in brick_a["coeffs_f32"]],
                j_dims(brick_a["dims"]),
                jint(brick_a["sym_axis"]),
                j_brick_geom(brick_a),
                demi_a,
                j_cfg(cfg_a),
            ],
            "out": [j_cell(c) for c in out_brick_a],
        },
        {
            "in": [
                [j_cell(c) for c in g_b_nochi],
                [float(v) for v in brick_b["coeffs_f32"]],
                j_dims(brick_b["dims"]),
                jint(brick_b["sym_axis"]),
                j_brick_geom(brick_b),
                demi_b,
                j_cfg(cfg_b),
            ],
            "out": [j_cell(c) for c in out_brick_b],
        },
    ]

    def j_craft_comp(atlas_off, b, csg_op, local_off=(0.0, 0.0, 0.0), demi_off=0.0, smooth_k=0.0, active=True):
        nx_b, ny_b, nz_b = b["dims"]
        return jpair(
            jint(atlas_off),
            jpair(
                jint(nx_b),
                jpair(
                    jint(ny_b),
                    jpair(
                        jint(nz_b),
                        jpair(
                            jint(b["sym_axis"]),
                            jpair(
                                jint(csg_op),
                                jpair(
                                    j_brick_geom(b),
                                    jpair(
                                        j_vec3(local_off),
                                        jpair(float(demi_off), jpair(float(smooth_k), bool(active))),
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
            ),
        )

    def csg_op_py(op, a, b, k):
        if op == 0:
            return min(a, b)
        if op == 1:
            h = max(k - abs(a - b), 0.0) / k if k > 1e-12 else 0.0
            return min(a, b) - (k / 6.0) * (h ** 3)
        if op == 2:
            return max(a, -b)
        if op == 3:
            nb = -b
            h = max(k - abs(a - nb), 0.0) / k if k > 1e-12 else 0.0
            return max(a, nb) + (k / 6.0) * (h ** 3)
        if op == 4:
            return max(a, b)
        h = max(k - abs(a - b), 0.0) / k if k > 1e-12 else 0.0
        return max(a, b) + (k / 6.0) * (h ** 3)

    def oracle_sk0_sdf_brick_craft(g_in, comp_specs, cfg):
        dx_c = cfg[1]
        eps_sdf = cfg[17]
        cg = (cfg[18], cfg[19], cfg[20])
        rot_t = quat_to_rot_transpose(cfg[21], cfg[22], cfg[23], cfg[24])
        r1, r2, r3 = rot_t

        def phi_fn(pt):
            dx_r, dy_r, dz_r = pt[0] - cg[0], pt[1] - cg[1], pt[2] - cg[2]
            cbx = r1[0] * dx_r + r1[1] * dy_r + r1[2] * dz_r
            cby = r2[0] * dx_r + r2[1] * dy_r + r2[2] * dz_r
            cbz = r3[0] * dx_r + r3[1] * dy_r + r3[2] * dz_r
            phi_acc = 0.0
            for idx_c, sp in enumerate(comp_specs):
                if not sp["active"]:
                    continue
                b = sp["brick"]
                lo = sp["local_off"]
                phi_m = sample_brick_phi_py(
                    sp["coeffs"], b["dims"], b["sym_axis"], b["origin"], b["spacing"],
                    b["sym_value"], lo, ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
                    sp["demi_off"], (cbx, cby, cbz),
                )
                phi_acc = phi_m if idx_c == 0 else csg_op_py(sp["csg_op"], phi_acc, phi_m, sp["smooth_k"])
            return phi_acc

        out = []
        for c in g_in:
            bc = c[2]
            pos = (c[5], c[6], c[7])
            phi = phi_fn(pos)
            chi_new = sk_smoothstep_chi(phi, eps_sdf) * is_fluid_dom_of(bc)
            ox, oy, oz = sample_fn_open_py(pos, bc, phi, dx_c, phi_fn)
            out.append((c[0], c[1], bc, phi, chi_new, *c[5:14], ox, oy, oz))
        return out

    deck_brick = bake_analytic_hull_brick(0.24, 0.22, 0.04, 0.04, 0.5, spacing=0.05, padding=0.08)
    atlas_a = [float(v) for v in brick_a["coeffs_f32"]] + [float(v) for v in deck_brick["coeffs_f32"]]
    atlas_b = [float(v) for v in brick_b["coeffs_f32"]] + [float(v) for v in deck_brick["coeffs_f32"]]
    off_da = len(brick_a["coeffs_f32"])
    off_db = len(brick_b["coeffs_f32"])
    specs_a = [
        {"brick": brick_a, "coeffs": [float(v) for v in brick_a["coeffs_f32"]], "off": 0, "csg_op": 0, "local_off": (0.0, 0.0, 0.0), "demi_off": 0.08, "smooth_k": 0.0, "active": True},
        {"brick": deck_brick, "coeffs": [float(v) for v in deck_brick["coeffs_f32"]], "off": off_da, "csg_op": 1, "local_off": (0.0, 0.0, 0.06), "demi_off": 0.0, "smooth_k": 0.03, "active": True},
        {"brick": deck_brick, "coeffs": [float(v) for v in deck_brick["coeffs_f32"]], "off": off_da, "csg_op": 0, "local_off": (0.0, 0.0, 0.0), "demi_off": 0.0, "smooth_k": 0.0, "active": False},
        {"brick": deck_brick, "coeffs": [float(v) for v in deck_brick["coeffs_f32"]], "off": off_da, "csg_op": 0, "local_off": (0.0, 0.0, 0.0), "demi_off": 0.0, "smooth_k": 0.0, "active": False},
    ]
    specs_b = [
        {"brick": brick_b, "coeffs": [float(v) for v in brick_b["coeffs_f32"]], "off": 0, "csg_op": 0, "local_off": (0.0, 0.0, 0.0), "demi_off": 0.0, "smooth_k": 0.0, "active": True},
        {"brick": deck_brick, "coeffs": [float(v) for v in deck_brick["coeffs_f32"]], "off": off_db, "csg_op": 3, "local_off": (0.04, 0.0, 0.05), "demi_off": 0.0, "smooth_k": 0.025, "active": True},
        {"brick": deck_brick, "coeffs": [float(v) for v in deck_brick["coeffs_f32"]], "off": off_db, "csg_op": 0, "local_off": (0.0, 0.0, 0.0), "demi_off": 0.0, "smooth_k": 0.0, "active": False},
        {"brick": deck_brick, "coeffs": [float(v) for v in deck_brick["coeffs_f32"]], "off": off_db, "csg_op": 0, "local_off": (0.0, 0.0, 0.0), "demi_off": 0.0, "smooth_k": 0.0, "active": False},
    ]
    out_craft_a = oracle_sk0_sdf_brick_craft(g_a_nochi, specs_a, cfg_a)
    out_craft_b = oracle_sk0_sdf_brick_craft(g_b_nochi, specs_b, cfg_b)
    craft_tests = [
        {
            "in": [
                [j_cell(c) for c in g_a_nochi],
                atlas_a,
                [j_craft_comp(s["off"], s["brick"], s["csg_op"], s["local_off"], s["demi_off"], s["smooth_k"], s["active"]) for s in specs_a],
                j_cfg(cfg_a),
            ],
            "out": [j_cell(c) for c in out_craft_a],
        },
        {
            "in": [
                [j_cell(c) for c in g_b_nochi],
                atlas_b,
                [j_craft_comp(s["off"], s["brick"], s["csg_op"], s["local_off"], s["demi_off"], s["smooth_k"], s["active"]) for s in specs_b],
                j_cfg(cfg_b),
            ],
            "out": [j_cell(c) for c in out_craft_b],
        },
    ]

    problems = [
        {
            "id": "sk0_sdf_hull",
            "max_dispatches": 1,
            "max_w_dyn": 16400.0,
            "tests": wrap_tests(oracle_sk0_sdf_hull, g_a_nochi, g_b_nochi),
        },
        {
            "id": "sk0_sdf_brick_hull",
            "max_dispatches": 1,
            "max_w_dyn": 9650.0,
            "tests": brick_tests,
        },
        {
            "id": "sk0_sdf_brick_craft",
            "max_dispatches": 1,
            "max_w_dyn": 18250.0,
            "tests": craft_tests,
        },
        {
            "id": "sk1a_cicsam_limiters",
            "max_dispatches": 4,
            "max_w_dyn": 365.0,
            "tests": wrap_tests(oracle_sk1a_cicsam_limiters, g_a, g_b),
        },
        {
            "id": "sk1b_cicsam_advance",
            "max_dispatches": 4,
            "max_w_dyn": 365.0,
            "tests": wrap_tests(oracle_sk1b_cicsam_advance, g_a_1a, g_b_1a, with_sea=True),
        },
        {
            "id": "sk2_mom_sa_predict",
            "max_dispatches": 1,
            "max_w_dyn": 1150.0,
            "tests": wrap_tests(oracle_sk2_mom_sa_predict, g_a, g_b, with_sea=True),
        },
        {
            "id": "sk2_mom_sst_predict",
            "tol": 5e-5,
            "g3_budget": "F32 k-omega SST stiff omega_vis = 6*nu/(beta1*y^2) & Patankar reciprocal division across hull-wall and free-surface cells (~1e-5 rel vs 64-bit Python oracle)",
            "max_dispatches": 1,
            "max_w_dyn": 1260.0,
            "tests": [
                {
                    "in": [
                        [j_cell(c) for c in g_cur],
                        [jpair(float(k), float(w)) for k, w in kw_cur],
                        j_dims(dims),
                        j_cfg(cfg_cur),
                        j_sea(sea_cur),
                    ],
                    "out": jpair(
                        [j_cell(c) for c in og],
                        [jpair(float(k), float(w)) for k, w in okw],
                    ),
                }
                for (g_cur, cfg_cur, sea_cur), kw_cur in [
                    ((g_a, cfg_a, sea_a), [(0.0, 0.0)] * len(g_a)),
                    (
                        (g_b, cfg_b, SEA_OFF),
                        [(0.008 + 0.003 * ((i * 5) % 4), 40.0 + 12.0 * ((i * 7) % 6)) for i in range(len(g_b))],
                    ),
                ]
                for og, okw in [oracle_sk2_mom_sst_predict(g_cur, kw_cur, dims, cfg_cur, sea_cur)]
            ],
        },
        {
            "id": "sk2_mom_sa_visc",
            "max_dispatches": 1,
            "max_w_dyn": 740.0,
            "tests": wrap_tests(oracle_sk2_mom_sa_visc, g_a, g_b, with_sea=True),
        },
        {
            "id": "sk3_prgh_rhs_init",
            "tol": 5e-6,
            "g3_budget": "F32 833:1 air-water Rhie-Chow divergence scaling (dx/dt)*divUf (~1.5e-6 rel vs 64-bit C99 oracle)",
            "max_dispatches": 1,
            "max_w_dyn": 230.0,
            "tests": wrap_tests(oracle_sk3_prgh_rhs_init, g_a, g_b, with_sea=True),
        },
        {
            "id": "sk4_prgh_poisson",
            "tol": 2e-5,
            "g3_budget": "F32 833:1 air-water cut-cell Jacobi Poisson cancellation: weighted neighbor pressures of ~5e2 cancel to ~1, so one F32 rounding is ~2.4e-5 (~1.6e-5 rel observed vs 64-bit C99 oracle)",
            "max_dispatches": 1,
            "max_w_dyn": 175.0,
            "tests": wrap_tests(oracle_sk4_prgh_poisson, g_a_3, g_b_3, with_sea=True),
        },
        {
            "id": "sk4_prgh_poisson_pcg",
            "tol": 2e-4,
            "g3_budget": "F32 833:1 air-water cut-cell MG-PCG iterative solve to 5e-7 relative residual vs 64-bit direct LU oracle across wave-maker/beach and closed-tank domains (kappa * 5e-7 solution error)",
            "max_dispatches": 540,
            "max_w_dyn": 4450.0,
            "tests": wrap_tests(oracle_sk4_prgh_poisson_pcg, g_a_3, g_b_3, with_sea=True) + [
                {
                    "in": [[j_cell(c) for c in g_c_3], j_dims(dims), j_cfg(cfg_b), j_sea(SEA_OFF)],
                    "out": [j_cell(c) for c in out_pcg_c],
                },
            ],
        },
        {
            "id": "sk4_prgh_mg",
            "tol": 5e-5,
            "g3_budget": "F32 833:1 air-water cut-cell 3-V-cycle 5-level MG (66 sweeps) rounding accumulation vs 64-bit Python oracle (~1e-5 rel)",
            "max_dispatches": 185,
            "max_w_dyn": 1020.0,
            "tests": wrap_tests(oracle_sk4_prgh_mg, g_a_3, g_b_3, with_sea=True, with_mg_shapes=True) + [
                {
                    "in": [[j_cell(c) for c in g_c_3], j_dims(dims), j_cfg(cfg_b), j_sea(SEA_OFF), *cut_mg_coarse_shapes_j(dims)],
                    "out": [j_cell(c) for c in out_mg_c],
                },
            ],
        },
        {
            "id": "sk5_vel_correct",
            "max_dispatches": 1,
            "max_w_dyn": 285.0,
            "tests": wrap_tests(oracle_sk5_vel_correct, g_a_3, g_b_3, with_sea=True),
        },
        {
            "id": "sk5_vof_vel_step",
            "tol": 1e-5,
            "g3_budget": "F32 833:1 air-water p_rgh density shift (rho(alpha_new) - rho(alpha_old)) * g * z amplifies F32 alpha rounding by ~1e3 (~3.6e-6 rel observed vs 64-bit C99 oracle)",
            "max_dispatches": 35,
            "max_w_dyn": 2400.0,
            "tests": wrap_tests(oracle_sk5_vof_vel_step, g_a_3, g_b_3, with_sea=True),
        },
        {
            "id": "sk1_plic_advect",
            "tol": 2e-5,
            "g3_budget": "F32 3D cut-cell MYC-PLIC + Rhie-Chow face flux + 833:1 hydrostatic warm-start p_rgh shift amplifies F32 alpha rounding",
            "max_dispatches": 68,
            "max_w_dyn": 3400.0,
            "tests": wrap_tests(oracle_sk1_plic_advect, g_a_3, g_b_3, with_sea=True),
        },
        {
            "id": "sk6_forces_moments",
            "max_dispatches": 5,
            "max_w_dyn": 295.0,
            "tests": wrap_tests(oracle_sk6_forces_moments, g_a, g_b, out_is_grid=False),
        },
        {
            "id": "sk6_cfl_diag",
            "max_dispatches": 3,
            "max_w_dyn": 120.0,
            "tests": [
                {"in": [[j_cell(c) for c in g_a_3], j_dims(dims), j_cfg(cfg_a)], "out": oracle_sk6_cfl_diag(g_a_3, dims, cfg_a)},
                {"in": [[j_cell(c) for c in g_b_3], j_dims(dims), j_cfg(cfg_b)], "out": oracle_sk6_cfl_diag(g_b_3, dims, cfg_b)},
            ],
        },
    ]

    from gen_two_level_vof_seakeeping_fixtures import (
        build_sk0_two_level_tests,
        build_sk0_two_level_craft_tests,
    )

    pos_args = [a for a in sys.argv[1:] if not a.startswith("-")]
    sk_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lam_seakeeping")
    if True:
        problems.extend([
            build_sk0_two_level_tests(problems),
            build_sk0_two_level_craft_tests(problems),
        ])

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
                "id": "sk2_stretched_mom_sa_predict",
                "max_dispatches": 2,
                "max_w_dyn": 1380.0,
                "tests": wrap_sk_s_tests(so.oracle_sk2_stretched_mom_sa_predict, sg_a, sg_b, with_sea=True),
            },
            {
                "id": "sk2_stretched_mom_sst_predict",
                "tol": 5e-5,
                "g3_budget": "F32 stretched k-omega SST stiff omega_vis & Patankar reciprocal division across hull-wall and free-surface cells",
                "max_dispatches": 2,
                "max_w_dyn": 1620.0,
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
                    for og, okw in [so.oracle_sk2_stretched_mom_sst_predict(g_cur, kw_cur, dims, cfg_cur, sea_cur, sk_s_helpers)]
                ],
            },
            {
                "id": "sk2_stretched_mom_sst_visc",
                "tol": 5e-5,
                "g3_budget": "F32 stretched k-omega SST stiff omega_vis & Patankar reciprocal division across hull-wall and free-surface cells",
                "max_dispatches": 2,
                "max_w_dyn": 1220.0,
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
                    for og, okw in [so.oracle_sk2_stretched_mom_sst_visc(g_cur, kw_cur, dims, cfg_cur, sea_cur, sk_s_helpers)]
                ],
            },
            {
                "id": "sk1_stretched_plic_advect",
                "tol": 5e-5,
                "g3_budget": "F32 3D stretched cut-cell MYC-PLIC + Rhie-Chow volumetric flux + 833:1 hydrostatic warm-start p_rgh shift amplifies F32 alpha rounding",
                "max_dispatches": 95,
                "max_w_dyn": 5600.0,
                "tests": wrap_sk_s_tests(so.oracle_sk1_stretched_plic_advect, sg_a3, sg_b3, with_sea=True),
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
                "id": "sk5_stretched_vel_correct",
                "max_dispatches": 2,
                "max_w_dyn": 365.0,
                "tests": wrap_sk_s_tests(so.oracle_sk5_stretched_vel_correct, sg_a3, sg_b3, with_sea=True),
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
                "id": "sk6_stretched_forces_moments",
                "max_dispatches": 4,
                "max_w_dyn": 295.0,
                "tests": wrap_sk_s_tests(so.oracle_sk6_stretched_forces_moments, sg_a, sg_b, out_is_grid=False),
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

        # =====================================================================
        # Chunked Forward 6-DOF Craft Seakeeping Kernel with Per-Step Trace (Issue #215)
        # =====================================================================
        from gen_sdf_foil_fixtures import pack_foil3d
        from gen_two_level_sdf_fixtures import jint, rtuple
        from gen_two_level_vof_seakeeping_fixtures import (
            _encode_rigid6_cfg,
            _encode_rigid6_state,
            _quat_to_euler_zyx_py,
            _rigid6_step_py,
        )
        from sdf_foil_py import Foil3D, eval_two_level_craft_py

        def _wrap_phase_2pi_py(x):
            inv_2pi = 1.0 / (2.0 * math.pi)
            q = math.floor(x * inv_2pi)
            return x - q * (2.0 * math.pi)

        def _wave_ramp_py(t, t_ramp):
            if t_ramp > 0.0 and t < t_ramp:
                s = clamp_py(t / t_ramp, 0.0, 1.0)
                return 0.5 * (1.0 - math.cos(math.pi * s))
            return 1.0

        def _sea_at_step_py(sea_base, u_inf, t, ramp):
            if sea_base[0] <= 0.5:
                return sea_base
            comps = []
            for a0, kx, ky, om0, eps0 in sea_base[1]:
                om_e = om0 + kx * u_inf
                comps.append((a0 * ramp, kx, ky, om0, _wrap_phase_2pi_py(eps0 + om_e * t)))
            return (sea_base[0], comps)

        def _cfg_at_step_py(cfg_base, rig_cur, t, ramp):
            cfg_l = list(cfg_base)
            u_inf = cfg_l[2]
            om_e = cfg_l[9] + cfg_l[7] * u_inf
            cfg_l[6] = cfg_l[6] * ramp
            cfg_l[10] = _wrap_phase_2pi_py(cfg_l[10] + om_e * t)
            cg, q, vel, omega = rig_cur[0], rig_cur[1], rig_cur[2], rig_cur[3]
            cfg_l[18], cfg_l[19], cfg_l[20] = cg[0], cg[1], cg[2]
            cfg_l[21], cfg_l[22], cfg_l[23], cfg_l[24] = q[0], q[1], q[2], q[3]
            cfg_l[25], cfg_l[26], cfg_l[27] = vel[0], vel[1], vel[2]
            cfg_l[28], cfg_l[29], cfg_l[30] = omega[0], omega[1], omega[2]
            return tuple(cfg_l)

        def _sk0_craft_py(grid_in, b32, foils4, demi32, cfg_cur):
            dx_c = cfg_cur[1]
            cg = (cfg_cur[18], cfg_cur[19], cfg_cur[20])
            q = (cfg_cur[21], cfg_cur[22], cfg_cur[23], cfg_cur[24])
            inv3 = 1.0 / 3.0
            out = []
            for c in grid_in:
                alpha, nu_t, bc, _, _, x, y, z, u, v, w, pr, pp, rhs, _, _, _ = c
                pos = (x, y, z)
                phi_c, _ = eval_two_level_craft_py(b32, cg, (0.0, 0.0, 0.0), q, demi32, foils4, pos, use_obb_skip=True)
                is_fl = is_fluid_dom_of(bc)
                if bc < -1.75 or phi_c >= 1.25 * dx_c:
                    op = (1.0, 1.0, 1.0)
                    chi_c = 0.0
                elif phi_c <= -1.25 * dx_c:
                    op = (0.0, 0.0, 0.0)
                    chi_c = is_fl
                else:
                    acc = [0.0, 0.0, 0.0]
                    for ax in range(3):
                        for iu in range(-2, 3):
                            for iv in range(-2, 3):
                                u_s, v_s = iu * 0.2, iv * 0.2
                                off = (0.5, u_s, v_s) if ax == 0 else ((u_s, 0.5, v_s) if ax == 1 else (u_s, v_s, 0.5))
                                pt = (pos[0] + off[0] * dx_c, pos[1] + off[1] * dx_c, pos[2] + off[2] * dx_c)
                                ph_s, _ = eval_two_level_craft_py(b32, cg, (0.0, 0.0, 0.0), q, demi32, foils4, pt, use_obb_skip=True)
                                acc[ax] += clamp_py(0.5 + ph_s * (5.0 / dx_c), 0.0, 1.0)
                    op = (acc[0] * 0.04, acc[1] * 0.04, acc[2] * 0.04)
                    if is_fl <= 0.5:
                        chi_c = 0.0
                    else:
                        c_sum = 0.0
                        for ix_q in (0, -1, 1):
                            for iz_q in (0, -1, 1):
                                for iy_q in (0, -1, 1):
                                    pt = (pos[0] + ix_q * inv3 * dx_c, pos[1] + iy_q * inv3 * dx_c, pos[2] + iz_q * inv3 * dx_c)
                                    ph_q, _ = eval_two_level_craft_py(b32, cg, (0.0, 0.0, 0.0), q, demi32, foils4, pt, use_obb_skip=True)
                                    c_sum += clamp_py(0.5 - ph_q * (3.0 / dx_c), 0.0, 1.0)
                        chi_c = (c_sum / 27.0) * is_fl
                out.append((alpha, nu_t, bc, phi_c, chi_c, x, y, z, u, v, w, pr, pp, rhs, op[0], op[1], op[2]))
            return out

        def _unpack_w8(w8_j):
            p1 = w8_j["pair"][0]["pair"]
            p2 = w8_j["pair"][1]["pair"]
            f = p2[0]["pair"]
            fyz = f[1]["pair"]
            m = p2[1]["pair"]
            myz = m[1]["pair"]
            return (float(p1[0]), float(p1[1]), (float(f[0]), float(fyz[0]), float(fyz[1])), (float(m[0]), float(myz[0]), float(myz[1])))

        def _probes_and_walls_py(grid_cur, dims_cur, dx_c, w_h, p0_xy, p1_xy):
            nx_c, ny_c, nz_c = dims_cur
            nyz_c = ny_c * nz_c
            s0 = s1 = 0.0
            hit = 0
            for idx, c in enumerate(grid_cur):
                ix = idx // nyz_c
                rem = idx - ix * nyz_c
                iy = rem // nz_c
                iz = rem - iy * nz_c
                if 1 <= iz < nz_c - 1:
                    if ix == p0_xy[0] and iy == p0_xy[1]:
                        s0 += c[0] * dx_c
                    if ix == p1_xy[0] and iy == p1_xy[1]:
                        s1 += c[0] * dx_c
                bc = c[2]
                if -1.75 < bc <= -1.125 and c[3] < dx_c:
                    if (
                        (ix == 0 and nx_c > 1 and grid_cur[idx + nyz_c][2] > -1.125)
                        or (ix == nx_c - 1 and nx_c > 1 and grid_cur[idx - nyz_c][2] > -1.125)
                        or (iy == 0 and ny_c > 1 and grid_cur[idx + nz_c][2] > -1.125)
                        or (iy == ny_c - 1 and ny_c > 1 and grid_cur[idx - nz_c][2] > -1.125)
                        or (iz == 0 and nz_c > 1 and grid_cur[idx + 1][2] > -1.125)
                        or (iz == nz_c - 1 and nz_c > 1 and grid_cur[idx - 1][2] > -1.125)
                    ):
                        hit = 1
            eta0 = (s0 - w_h) if (0 <= p0_xy[0] < nx_c and 0 <= p0_xy[1] < ny_c) else 0.0
            eta1 = (s1 - w_h) if (0 <= p1_xy[0] < nx_c and 0 <= p1_xy[1] < ny_c) else 0.0
            return eta0, eta1, hit

        def oracle_sk_evolve_craft_6dof_trace(
            grid_in, kw_in, b32, foils4, demi32, dims_cur, cfg_base, sea_base,
            rig_in, rigid_cfg, evolve_cfg, t_cur, steps_n, trace_len,
        ):
            t_ramp, t_free, k_munk, use_sst, n_poisson, p0_xy, p1_xy = evolve_cfg
            dt_c = cfg_base[0]
            dx_c = cfg_base[1]
            u_inf = cfg_base[2]
            w_h = cfg_base[11]
            g_cur = list(grid_in)
            kw_cur = list(kw_in)
            rig_cur = rig_in
            t_step = float(t_cur)
            wall_hits = 0
            trace = [0.0] * trace_len

            for s_idx in range(steps_n):
                ramp = _wave_ramp_py(t_step, t_ramp)
                cfg_s = _cfg_at_step_py(cfg_base, rig_cur, t_step, ramp)
                sea_s = _sea_at_step_py(sea_base, u_inf, t_step, ramp)
                g0 = _sk0_craft_py(g_cur, b32, foils4, demi32, cfg_s)
                if use_sst != 0:
                    g2, kw_cur = oracle_sk2_mom_sst_predict(g0, kw_cur, dims_cur, cfg_s, sea_s)
                else:
                    g2 = oracle_sk2_mom_sa_predict(g0, dims_cur, cfg_s, sea_s)
                g3 = oracle_sk3_prgh_rhs_init(g2, dims_cur, cfg_s, sea_s)
                if n_poisson > 0:
                    g4 = g3
                    for _ in range(n_poisson):
                        g4 = oracle_sk4_prgh_poisson(g4, dims_cur, cfg_s, sea_s)
                else:
                    g4 = oracle_sk4_prgh_mg(g3, dims_cur, cfg_s, sea_s, check_tol=0.05)
                g5 = oracle_sk5_vof_vel_step(g4, dims_cur, cfg_s, sea_s)
                w8_j = oracle_sk6_forces_moments(g5, dims_cur, cfg_s)
                wv, ke, f_w, m_w = _unpack_w8(w8_j)
                eta0, eta1, wh = _probes_and_walls_py(g5, dims_cur, dx_c, w_h, p0_xy, p1_xy)
                wall_hits += wh
                t_next = t_step + dt_c
                is_free = (t_free >= 0.0) and ((t_step + 0.5 * dt_c) >= t_free)
                if is_free:
                    mz_eff = m_w[2]
                    if k_munk > 0.0 and rigid_cfg[4] > 0.0:
                        _, _, yaw_c = _quat_to_euler_zyx_py(rig_cur[1])
                        mz_eff -= k_munk * yaw_c
                    rig_next = _rigid6_step_py(rig_cur, f_w, (m_w[0], m_w[1], mz_eff), rigid_cfg, dt_c)
                else:
                    rig_next = rig_cur
                rpy = _quat_to_euler_zyx_py(rig_next[1])
                row = [
                    t_next,
                    rig_next[0][0], rig_next[0][1], rig_next[0][2],
                    rpy[0], rpy[1], rpy[2],
                    rig_next[2][0], rig_next[2][1], rig_next[2][2],
                    rig_next[3][0], rig_next[3][1], rig_next[3][2],
                    rig_next[4][0], rig_next[4][1], rig_next[4][2],
                    rig_next[5][0], rig_next[5][1], rig_next[5][2],
                    f_w[0], f_w[1], f_w[2],
                    m_w[0], m_w[1], m_w[2],
                    wv, ke, eta0, eta1,
                ]
                base = s_idx * 29
                for ci, val in enumerate(row):
                    if base + ci < trace_len:
                        trace[base + ci] = float(val)
                g_cur = g5
                rig_cur = rig_next
                t_step = t_next
            return g_cur, kw_cur, rig_cur, t_step, wall_hits, trace

        def _encode_evolve_cfg(ecfg):
            t_ramp, t_free, k_munk, use_sst, n_poisson, p0_xy, p1_xy = ecfg
            return rtuple(
                float(t_ramp), float(t_free), float(k_munk), jint(use_sst), jint(n_poisson),
                jpair(jint(p0_xy[0]), jint(p0_xy[1])),
                jpair(jint(p1_xy[0]), jint(p1_xy[1])),
            )

        ev_brick = build_two_level_brick_py(
            exact_fn=lambda x, y, z: analytic_wigley_phi_body(x, y, z, 0.36, 0.08, 0.05, 0.04, 0.0),
            fine_dims=(8, 6, 6),
            fine_origin=(-0.22, 0.0, -0.08),
            fine_spacing=(0.44 / 7.0, 0.14 / 5.0, 0.18 / 5.0),
            coarse_dims=(6, 4, 4),
            coarse_origin=(-0.35, 0.0, -0.20),
            coarse_spacing=(0.70 / 5.0, 0.24 / 3.0, 0.40 / 3.0),
            block_size=4,
            band=0.06,
            sym_axis=1,
            sym_value=0.0,
        )
        ev_b32 = dict(ev_brick)
        ev_b32["pool_f64"] = ev_brick["pool_f32"].astype(np.float64)
        ev_b32["coarse_f64"] = ev_brick["coarse_f32"].astype(np.float64)
        ev_b32["fine_origin"] = tuple(float(np.float32(x)) for x in ev_brick["fine_origin"])
        ev_b32["fine_spacing"] = tuple(float(np.float32(x)) for x in ev_brick["fine_spacing"])
        ev_b32["coarse_origin"] = tuple(float(np.float32(x)) for x in ev_brick["coarse_origin"])
        ev_b32["coarse_spacing"] = tuple(float(np.float32(x)) for x in ev_brick["coarse_spacing"])
        ev_b32["sym_value"] = float(np.float32(ev_brick["sym_value"]))

        ev_wing = Foil3D(
            section_kwargs=dict(thickness=0.14, camber=0.025),
            span_min=0.0, span_max=0.10,
            chord_root=0.10, chord_tip=0.08,
            sweep_tip=0.02, dihedral_tip=0.01,
            twist_root=math.radians(2.0), twist_tip=0.0,
            tip_radius=0.002, cap_min=False,
            mount_origin=(-0.04, 0.0, -0.09), mount_quat=(1.0, 0.0, 0.0, 0.0),
            sym_axis=1, sym_value=0.0, demi_off=0.0,
            csg_op=1, smooth_k=0.012, active=True,
        )
        ev_foils4 = [ev_wing, Foil3D(active=False), Foil3D(active=False), Foil3D(active=False)]
        ev_pool_j = [float(x) for x in ev_brick["pool_f32"].tolist()]
        ev_slots_j = [jint(x) for x in ev_brick["slots"].tolist()]
        ev_coarse_j = [float(x) for x in ev_brick["coarse_f32"].tolist()]
        ev_bdims_j = encode_two_level_dims(ev_b32)
        ev_bgeom_j = encode_two_level_geom(ev_b32)
        ev_foils_j = [pack_foil3d(f) for f in ev_foils4]
        ev_dims = (4, 3, 4)
        ev_nx, ev_ny, ev_nz = ev_dims

        def _make_ev_grid(seed_offset, cfg_c):
            r = random.Random(200 + seed_offset)
            g = []
            for ix in range(ev_nx):
                x = (ix - 0.5 * (ev_nx - 1)) * dx
                bc_x = 0.65 if ix == 0 else (-0.55 if ix == ev_nx - 1 else 0.0)
                for iy in range(ev_ny):
                    y = (iy - 0.5 * (ev_ny - 1)) * dx
                    for iz in range(ev_nz):
                        z = -0.16 + (iz + 0.5) * dx
                        bc = -1.25 if iz == 0 else (-2.0 if iz == ev_nz - 1 else bc_x)
                        fl = is_fluid_dom_of(bc)
                        a0 = clamp_py(0.5 - z / dx + 0.12 * r.uniform(-1, 1), 0.0, 1.0) * fl
                        nut0 = (1e-4 + 3e-4 * r.random()) * fl
                        u0 = (cfg_c[2] + 0.15 * r.uniform(-1, 1)) * fl
                        v0 = 0.10 * r.uniform(-1, 1) * fl
                        w0 = 0.08 * r.uniform(-1, 1) * fl
                        pr0 = 150.0 * r.uniform(-1, 1) * fl
                        pp0 = (pr0 + 12.0 * r.uniform(-1, 1)) * fl
                        rhs0 = 25.0 * r.uniform(-1, 1) * fl
                        g.append((a0, nut0, bc, 10.0 * dx, 0.0, x, y, z, u0, v0, w0, pr0, pp0, rhs0, 1.0, 1.0, 1.0))
            return g

        ev_g_a = _make_ev_grid(1, cfg_a)
        ev_g_b = _make_ev_grid(2, cfg_b)
        ev_mg_shapes = cut_mg_coarse_shapes_j(ev_dims)

        ev_rig_a = ((0.01, -0.005, 0.004), qa, (0.04, -0.01, 0.02), (0.03, -0.05, 0.02), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0)
        ev_rcfg_a = (4.5, (0.06, 0.22, 0.24), 9.81, 0.75, 0.85, (0.2, 0.0, 0.1), (0.0, 0.02, 0.0), (0.35, 0.45, 0.14), (0.0, 0.0, 0.0), 63)
        # t_free = 0.015 with t0 = 0.012, dt = 0.004: step 0 held (0.014 < 0.015), step 1 unlocked (0.018 >= 0.015)
        ev_ecfg_a = (0.04, 0.015, 0.5, 0, 2, (1, 1), (2, 1))

        ev_rig_b = ((-0.005, 0.0, -0.006), qb, (0.0, 0.0, -0.03), (0.0, 0.04, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0)
        ev_rcfg_b = (4.5, (0.06, 0.22, 0.24), 9.81, 1.0, 0.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.35, 0.45, 0.14), (0.0, 0.0, 0.0), 20)
        ev_ecfg_b = (0.0, 0.0, 0.0, 1, 0, (1, 2), (2, 0))

        ev_kw_a = [(0.0, 0.0)] * len(ev_g_a)
        ev_kw_b = [(0.008 + 0.002 * ((i * 5) % 4), 45.0 + 10.0 * ((i * 7) % 6)) for i in range(len(ev_g_b))]

        ev_tests = []
        for g_in, kw_in_c, cfg_c, sea_c, rig_c, rcfg_c, ecfg_c, t0_c, n_st in [
            (ev_g_a, ev_kw_a, cfg_a, sea_a, ev_rig_a, ev_rcfg_a, ev_ecfg_a, 0.012, 2),
            (ev_g_b, ev_kw_b, cfg_b, SEA_OFF, ev_rig_b, ev_rcfg_b, ev_ecfg_b, 0.0, 1),
        ]:
            t_len = n_st * 29
            og, okw, orig, ot, owh, otr = oracle_sk_evolve_craft_6dof_trace(
                g_in, kw_in_c, ev_b32, ev_foils4, 0.0, ev_dims, cfg_c, sea_c,
                rig_c, rcfg_c, ecfg_c, t0_c, n_st, t_len,
            )
            ev_tests.append({
                "in": [
                    [j_cell(c) for c in g_in],
                    [jpair(float(k), float(w)) for k, w in kw_in_c],
                    ev_pool_j,
                    ev_slots_j,
                    ev_coarse_j,
                    ev_bdims_j,
                    ev_bgeom_j,
                    ev_foils_j,
                    0.0,
                    j_dims(ev_dims),
                    j_cfg(cfg_c),
                    j_sea(sea_c),
                    _encode_rigid6_state(rig_c),
                    _encode_rigid6_cfg(rcfg_c),
                    _encode_evolve_cfg(ecfg_c),
                    float(t0_c),
                    jint(n_st),
                    *ev_mg_shapes,
                    [0.0] * t_len,
                ],
                "out": rtuple(
                    [j_cell(c) for c in og],
                    [jpair(float(k), float(w)) for k, w in okw],
                    _encode_rigid6_state(orig),
                    float(ot),
                    jint(owh),
                    [float(x) for x in otr],
                ),
            })

        problems.append({
            "id": "sk_evolve_craft_6dof_trace_f32",
            "tol": 5e-4,
            "g3_budget": "F32 2-step coupled 6-DOF two-level craft VOF + SA/SST + Jacobi/5-level MG + semi-implicit rigid6dof + 29-col motion trace vs 64-bit Python oracle (~2e-4 rel on near-zero p_rgh = 1.46 Pa / 1820 Pa peak)",
            "max_dispatches": 190,
            "max_w_dyn": 2500.0,
            "tests": ev_tests,
        })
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
