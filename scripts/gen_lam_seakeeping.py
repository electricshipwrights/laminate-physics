#!/usr/bin/env python3
"""
64-bit Reference Oracle & Deterministic 3D Fixture Generator for `lam_seakeeping/seakeeping.lay`
(generates `lam_seakeeping/problems.json` only; `.lam`/`.lay` sources are hand-written).

3D 6-DOF Two-Phase Free-Surface Seakeeping Solver (2-Pass Zalesak-MULES + 3D CICSAM VOF +
Analytic 3D SE(3) Quaternion Wigley/Chine Hull SDF Smooth Cut-Cell Apertures + Implicit Brinkman 6-DOF FSI +
Directional Oblique 2nd-Order Stokes Wave-Maker / Absorbing Beach + 8-Scalar 6-Wrench Gauss-Green Reducer).

All 17 Fixtures in `lam_seakeeping/problems.json`:
  - 12 base kernels generated directly in this script (`sk0_sdf_hull`, `sk0_sdf_brick_hull`,
    `sk0_sdf_brick_craft`, `sk1a_cicsam_limiters`, `sk1b_cicsam_advance`, `sk2_mom_sa_predict`,
    `sk3_prgh_rhs_init`, `sk4_prgh_poisson`, `sk4_prgh_poisson_pcg`, `sk5_vel_correct`,
    `sk5_vof_vel_step`, `sk6_forces_moments`).
  - 5 two-level sparse-fine/coarse SDF + FSI / 6-DOF kernels (`sk0_sdf_two_level_hull`,
    `sk0_sdf_two_level_craft`, `sk_evolve_two_level_fsi_f64`, `sk_step_two_level_6dof_f64`,
    `sk_evolve_two_level_6dof_f64`) generated via shared builders from
    `scripts/gen_two_level_vof_seakeeping_fixtures.py` so running this script never drops them.

Multi-Script Fixture Generation Workflow (SDF / VOF / Seakeeping):
  - `lam_seakeeping/problems.json`: run `python3 scripts/gen_lam_seakeeping.py` (generates all 15
    problems), or `python3 scripts/gen_two_level_vof_seakeeping_fixtures.py` to refresh only the
    two-level problems in both `lam_seakeeping/problems.json` and `lam_vof/problems.json`.
  - `lam_vof/problems.json`: run `python3 scripts/gen_lam_vof.py` (generates all 3 problems,
    including `vof3_evolve_two_level_f64` via `gen_two_level_vof_seakeeping_fixtures.py`).
  - `lam_sdf_brick/problems.json`: requires Node.js + a built sibling `../network-surface` checkout:
      1. `node --import ../network-surface/scripts/ts-loader.mjs scripts/gen_sdf_brick_fixtures.mjs`
      2. `python3 scripts/gen_two_level_sdf_fixtures.py`

Cell Layout (13 floats):
  Cell = ( ((alpha, nu_t), (chi, bc)), ( (x, (y, z)), ((u, (v, w)), (p_rgh, (p_prev, rhs))) ) )

Irregular Sea (`sea` argument of sk1b..sk5, appended after `cfg`; 161 floats):
  Sea = ( enable, Arr[ ((amp, (kx, ky)), (omega0, phase)), 32 ] )   -- linear Airy components summed in wave-maker cells

Cfg Layout (31 floats):
  Cfg = ( (Sim6, Wave6), Hull19 )
    Sim6   = ( (dt, dx), ( (u_inf, c_alpha), (omega_j, beta_hb) ) )
    Wave6  = ( ( (wave_amp, (wave_kx, wave_ky)), (wave_omega0, wave_phase) ), water_depth_h )
    Hull19 = ( ( ((L_hull, B_hull), (T_draft, F_deck)), (chine_blend, eps_sdf) ),
               ( ((x_cg, (y_cg, z_cg)), ((qw, qx), (qy, qz))),
                 ((vx_cg, (vy_cg, vz_cg)), (wx, (wy, wz))) ) )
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
    alpha, nu_t, chi, bc, x, y, z, u, v, w, p_rgh, p_prev, rhs = [float(val) for val in c]
    meta4 = jpair(jpair(alpha, nu_t), jpair(chi, bc))
    pos3 = jpair(x, jpair(y, z))
    dyn6 = jpair(jpair(u, jpair(v, w)), jpair(p_rgh, jpair(p_prev, rhs)))
    return jpair(meta4, jpair(pos3, dyn6))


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


def face_open_vof(c_l, c_r):
    return is_fluid_dom_of(c_l[3]) * is_fluid_dom_of(c_r[3]) * clamp_py(1.0 - 0.5 * (c_l[2] + c_r[2]), 0.0, 1.0)


def face_open_p(c_l, c_r):
    return not_wall_of(c_l[3]) * not_wall_of(c_r[3]) * clamp_py(1.0 - 0.5 * (c_l[2] + c_r[2]), 0.0, 1.0)


def face_hull_ap(c_l, c_r):
    return not_wall_of(c_l[3]) * not_wall_of(c_r[3]) * (1.0 - clamp_py(1.0 - 0.5 * (c_l[2] + c_r[2]), 0.0, 1.0))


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


def hull_sdf_chi_py(x, y, z, cfg):
    L_h, B_h, T_h, F_h, chine, eps_sdf = cfg[12:18]
    x_cg, y_cg, z_cg = cfg[18], cfg[19], cfg[20]
    qw, qx, qy, qz = cfg[21:25]
    r1, r2, r3 = quat_to_rot_transpose(qw, qx, qy, qz)
    dx_r, dy_r, dz_r = x - x_cg, y - y_cg, z - z_cg
    xb = r1[0] * dx_r + r1[1] * dy_r + r1[2] * dz_r
    yb = r2[0] * dx_r + r2[1] * dy_r + r2[2] * dz_r
    zb = r3[0] * dx_r + r3[1] * dy_r + r3[2] * dz_r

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
    phi = math.sqrt(out_sq) + in_neg
    sig = clamp_py(0.5 - phi / (2.0 * eps_sdf), 0.0, 1.0)
    return sig * sig * (3.0 - 2.0 * sig)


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


def apply_vel_bc_py(vel, chi, bc, x, y, z, cz_m_vel, cfg, sea=SEA_OFF):
    u_inf = cfg[2]
    ub = hull_body_vel_py(x, y, z, cfg)
    _, _, vel_wave, _ = stokes_wave_py(x, y, z, cfg, sea, sp_in_of(bc))
    vel_calm = (u_inf, 0.0, 0.0)
    chi_in = max(0.0, 2.0 * chi - 1.0)
    b_wt = 25.0 * chi_in * chi_in
    w_in = sp_in_of(bc)
    w_out = sp_out_of(bc)
    fl = is_fluid_dom_of(bc)
    atm = is_atm_of(bc)
    res = []
    for k in range(3):
        v1 = (vel[k] + b_wt * ub[k]) / (1.0 + b_wt)
        v2 = lerp_py(v1, vel_wave[k], w_in)
        v3 = lerp_py(v2, vel_calm[k], w_out)
        res.append(v3 * fl + cz_m_vel[k] * atm)
    return res[0], res[1], res[2]


def compute_sk_gsq_grid(grid, dims):
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nm = [shift3d_grid(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    np_ = [shift3d_grid(grid, dims, d) for d in axes]
    gsq = []
    for i, c in enumerate(grid):
        a_c = c[0]
        s = 0.0
        for ax in range(3):
            cm, cp = nm[ax][i], np_[ax][i]
            am = lerp_py(a_c, cm[0], face_open_vof(cm, c))
            ap = lerp_py(a_c, cp[0], face_open_vof(c, cp))
            da = 0.5 * (ap - am)
            s += da * da
        gsq.append(s)
    return gsq


def sk_cicsam_east_fluxes_py(c_ll, gsq_l, c_l, c_r, gsq_r, c_rr, axis_idx, dt, dx, c_alpha):
    a_l, _, _, _, _, _, z_l, u_l, v_l, w_l, p_l, _, _ = c_l
    a_r, _, _, _, _, _, z_r, u_r, v_r, w_r, p_r, _, _ = c_r
    vel_l = (u_l, v_l, w_l)[axis_idx]
    vel_r = (u_r, v_r, w_r)[axis_idx]
    a_ll = lerp_py(a_l, c_ll[0], face_open_vof(c_ll, c_l))
    a_rr = lerp_py(a_r, c_rr[0], face_open_vof(c_r, c_rr))
    open_vof = face_open_vof(c_l, c_r)
    dom_open = is_fluid_dom_of(c_l[3]) * is_fluid_dom_of(c_r[3])
    lam = (0.5 * dt) / dx
    rho_l, rho_r = rho_of(a_l), rho_of(a_r)
    beta_f = 2.0 / (rho_l + rho_r)
    gz_f = 0.5 * (gz_of(z_l) + gz_of(z_r))
    dp_bf = (p_r - p_l) - gz_f * (rho_r - rho_l)
    phi_raw = (0.5 * (vel_l + vel_r) - (2.0 * lam) * beta_f * dp_bf) * dom_open
    phi_unit = clamp_py(lam * phi_raw, -0.165, 0.165) * dom_open
    phi_lam = phi_unit * open_vof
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


def oracle_sk0_sdf_hull(grid, dims, cfg):
    out = []
    for c in grid:
        alpha, nu_t, _, bc, x, y, z, u, v, w, p_rgh, p_prev, rhs = c
        chi_new = hull_sdf_chi_py(x, y, z, cfg) * is_fluid_dom_of(bc)
        out.append((alpha, nu_t, chi_new, bc, x, y, z, u, v, w, p_rgh, p_prev, rhs))
    return out


def oracle_sk1a_cicsam_limiters(grid, dims, cfg):
    dt, dx, _, c_alpha = cfg[0], cfg[1], cfg[2], cfg[3]
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nbr_m1 = [shift3d_grid(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    nbr_p1 = [shift3d_grid(grid, dims, d) for d in axes]
    nbr_m2 = [shift3d_grid(grid, dims, (-2 * d[0], -2 * d[1], -2 * d[2])) for d in axes]
    nbr_p2 = [shift3d_grid(grid, dims, (2 * d[0], 2 * d[1], 2 * d[2])) for d in axes]
    gsq = compute_sk_gsq_grid(grid, dims)
    gsq_m1 = [shift3d_grid(gsq, dims, (-d[0], -d[1], -d[2])) for d in axes]
    gsq_p1 = [shift3d_grid(gsq, dims, d) for d in axes]
    out = []
    for idx, c in enumerate(grid):
        alpha, nu_t, chi, bc, x, y, z, u, v, w, p_rgh, _, _ = c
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
        a_upw = alpha - div_upw
        r_pos = min(1.0, max(0.0, 1.0 - a_upw) / (p_in + 1e-12))
        r_neg = min(1.0, max(0.0, a_upw) / (p_out + 1e-12))
        out.append((alpha, nu_t, chi, bc, x, y, z, u, v, w, p_rgh, r_pos, r_neg))
    return out


def oracle_sk1b_cicsam_advance(grid, dims, cfg, sea=SEA_OFF):
    dt, dx, _, c_alpha = cfg[0], cfg[1], cfg[2], cfg[3]
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nbr_m1 = [shift3d_grid(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    nbr_p1 = [shift3d_grid(grid, dims, d) for d in axes]
    nbr_m2 = [shift3d_grid(grid, dims, (-2 * d[0], -2 * d[1], -2 * d[2])) for d in axes]
    nbr_p2 = [shift3d_grid(grid, dims, (2 * d[0], 2 * d[1], 2 * d[2])) for d in axes]
    gsq = compute_sk_gsq_grid(grid, dims)
    gsq_m1 = [shift3d_grid(gsq, dims, (-d[0], -d[1], -d[2])) for d in axes]
    gsq_p1 = [shift3d_grid(gsq, dims, d) for d in axes]
    out = []
    for idx, c in enumerate(grid):
        alpha, nu_t, chi, bc, x, y, z, u, v, w, p_rgh, r_pos, r_neg = c
        div_tot = 0.0
        for ax in range(3):
            cp, cm = nbr_p1[ax][idx], nbr_m1[ax][idx]
            fe_u, fe_a = sk_cicsam_east_fluxes_py(
                cm, gsq[idx], c, cp, gsq_p1[ax][idx], nbr_p2[ax][idx], ax, dt, dx, c_alpha
            )
            lam_e = min(r_neg, cp[11]) if fe_a >= 0.0 else min(cp[12], r_pos)
            fw_u, fw_a = sk_cicsam_east_fluxes_py(
                nbr_m2[ax][idx], gsq_m1[ax][idx], cm, c, gsq[idx], cp, ax, dt, dx, c_alpha
            )
            lam_w = min(cm[12], r_pos) if fw_a >= 0.0 else min(r_neg, cm[11])
            div_tot += (fe_u + lam_e * fe_a) - (fw_u + lam_w * fw_a)
        vol_frac = max(1.0 - chi, 0.05)
        a_adv = clamp_py(alpha - div_tot / vol_frac, 0.0, 1.0)
        w0 = is_fluid_dom_of(bc) * (1.0 - chi + 1e-4)
        ws = w0 + 1e-6
        wa = w0 * alpha
        for ax in range(3):
            cm, cp = nbr_m1[ax][idx], nbr_p1[ax][idx]
            wm = is_fluid_dom_of(cm[3]) * (1.0 - cm[2] + 1e-4)
            wp = is_fluid_dom_of(cp[3]) * (1.0 - cp[2] + 1e-4)
            ws += wm + wp
            wa += wm * cm[0] + wp * cp[0]
        a_wet_ext = wa / ws
        s_solid = clamp_py((chi - 0.95) * 20.0, 0.0, 1.0)
        w_ext = s_solid * s_solid * (3.0 - 2.0 * s_solid)
        a_ext = lerp_py(a_adv, a_wet_ext, w_ext)
        a_wave, a_calm, _, _ = stokes_wave_py(x, y, z, cfg, sea, sp_in_of(bc))
        a_sp1 = lerp_py(a_ext, a_wave, sp_in_of(bc))
        a_sp2 = lerp_py(a_sp1, a_calm, sp_out_of(bc))
        a_new = clamp_py(a_sp2, 0.0, 1.0) * is_fluid_dom_of(bc)
        out.append((a_new, nu_t, chi, bc, x, y, z, u, v, w, p_rgh, r_pos, r_neg))
    return out


def phi_approx_py(chi, eps_sdf):
    u = clamp_py(1.0 - 2.0 * chi, -1.0, 1.0)
    u2 = u * u
    return max(eps_sdf, 1e-6) * u * (0.6666667 + u2 * (0.1481481 + 0.1851852 * u2))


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
    bc = c[3]
    chi = c[2]
    cx = (1.0 if cm[0][2] >= 0.5 else 0.0) + (1.0 if cp[0][2] >= 0.5 else 0.0)
    cy = (1.0 if cm[1][2] >= 0.5 else 0.0) + (1.0 if cp[1][2] >= 0.5 else 0.0)
    cz = (1.0 if cm[2][2] >= 0.5 else 0.0) + (1.0 if cp[2][2] >= 0.5 else 0.0)
    if is_fluid_dom_of(bc) > 0.5 and chi < 0.5 and (cx + cy + cz) > 0.5:
        dx = cfg[1]
        eps_sdf = cfg[17]
        phi = phi_approx_py(chi, eps_sdf)
        gx = cm[0][2] - cp[0][2]
        gy = cm[1][2] - cp[1][2]
        gz = cm[2][2] - cp[2][2]
        inv_g = 1.0 / math.sqrt(gx * gx + gy * gy + gz * gz + 1e-12)
        n_hat = (gx * inv_g, gy * inv_g, gz * inv_g)
        d_area = (cx * abs(n_hat[0]) + cy * abs(n_hat[1]) + cz * abs(n_hat[2])) * (dx * dx)

        w_sum = 0.0
        u_out = [0.0, 0.0, 0.0]
        y_out = 0.0
        for ax in range(3):
            cn = cp[ax] if n_hat[ax] >= 0.0 else cm[ax]
            ch_out = cn[2]
            bc_out = cn[3]
            p_out = max(phi + dx * abs(n_hat[ax]), eps_sdf) if ch_out <= 0.0 else phi_approx_py(ch_out, eps_sdf)
            if is_fluid_dom_of(bc_out) > 0.5 and p_out > phi and ch_out < 0.25:
                w = n_hat[ax] * n_hat[ax]
                w_sum += w
                u_out[0] += cn[7] * w
                u_out[1] += cn[8] * w
                u_out[2] += cn[9] * w
                y_out += p_out * w
        if w_sum > 1e-6:
            u_ref = (u_out[0] / w_sum, u_out[1] / w_sum, u_out[2] / w_sum)
            y_ref = y_out / w_sum
        else:
            u_ref = (c[7], c[8], c[9])
            y_ref = max(phi, 0.5 * dx)

        ub = hull_body_vel_py(c[4], c[5], c[6], cfg)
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


def oracle_sk2_mom_sa_predict(grid, dims, cfg, sea=SEA_OFF):
    dt, dx = cfg[0], cfg[1]
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nbr_m = [shift3d_grid(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    nbr_p = [shift3d_grid(grid, dims, d) for d in axes]
    inv_dx, inv_2dx, inv_dx2 = 1.0 / dx, 0.5 / dx, 1.0 / (dx * dx)
    dv = dx * dx * dx
    out = []
    for idx, c in enumerate(grid):
        alpha, nu_t, chi, bc, x, y, z, u, v, w, p_rgh, p_prev, rhs = c
        cm = [nbr_m[ax][idx] for ax in range(3)]
        cp = [nbr_p[ax][idx] for ax in range(3)]
        if bc <= -1.125:
            vel_out = (cm[2][7], cm[2][8], cm[2][9]) if bc < -1.75 else (0.0, 0.0, 0.0)
            out.append((alpha, 0.0, chi, bc, x, y, z, vel_out[0], vel_out[1], vel_out[2], p_rgh, p_prev, rhs))
            continue
        c_fluid = 1.0 if chi < 0.5 else 0.0
        fl = (1.0 - chi) * c_fluid
        rho_c = rho_of(alpha)
        vel_c = (u, v, w)
        op_m = [face_open_p(cm[ax], c) * c_fluid * (1.0 if cm[ax][2] < 0.5 else 0.0) for ax in range(3)]
        op_p = [face_open_p(c, cp[ax]) * c_fluid * (1.0 if cp[ax][2] < 0.5 else 0.0) for ax in range(3)]
        grad_a_sq = lap_nu = adv_nu = 0.0
        du_d = []
        for ax in range(3):
            da = (cp[ax][0] - cm[ax][0]) * inv_2dx
            grad_a_sq += da * da
            nm_nu = lerp_py(nu_t, cm[ax][1], op_m[ax])
            np_nu = lerp_py(nu_t, cp[ax][1], op_p[ax])
            lap_nu += (np_nu + nm_nu - 2.0 * nu_t) * inv_dx2
            va = vel_c[ax]
            dnu_upw = (nu_t - nm_nu) if va >= 0.0 else (np_nu - nu_t)
            adv_nu += va * dnu_upw * inv_dx
            vm_vec = (cm[ax][7], cm[ax][8], cm[ax][9])
            vp_vec = (cp[ax][7], cp[ax][8], cp[ax][9])
            du_d.append(
                tuple((lerp_py(vel_c[ci], vp_vec[ci], op_p[ax]) - lerp_py(vel_c[ci], vm_vec[ci], op_m[ax])) * inv_2dx for ci in range(3))
            )
        dudx, dvdx, dwdx = du_d[0]
        dudy, dvdy, dwdy = du_d[1]
        dudz, dvdz, dwdz = du_d[2]
        s2 = 2.0 * (dudx * dudx + dvdy * dvdy + dwdz * dwdz) + (dudy + dvdx) ** 2 + (dudz + dwdx) ** 2 + (dvdz + dwdy) ** 2
        s_mag = math.sqrt(s2 + 1e-12)
        fs_damp = 1.0 / (1.0 + 0.5 * (dx * dx) * grad_a_sq)
        nu_mol = mu_of(alpha) / rho_c
        nu_cap = max(0.0, 0.08 * (dx * dx) / dt - nu_mol)
        u_tau, nu_t_wall, d_area, _, t_hat = sk_spalding_wall_py(c, cm, cp, cfg, nu_mol)
        nu_dest = 0.0625 * (nu_t * nu_t) * inv_dx2
        nu_raw = nu_t + dt * (0.1355 * s_mag * nu_t * fs_damp + 1.5 * (nu_mol + nu_t) * lap_nu - adv_nu - nu_dest)
        sgs_floor = min(max(1e-6, nu_t_wall * fs_damp), nu_cap)
        nu_new = clamp_py(nu_raw, sgs_floor, nu_cap) * fl
        mu_c = mu_of(alpha) + rho_c * nu_new
        mu_m = [(mu_of(cm[ax][0]) + rho_of(cm[ax][0]) * cm[ax][1]) for ax in range(3)]
        mu_p = [(mu_of(cp[ax][0]) + rho_of(cp[ax][0]) * cp[ax][1]) for ax in range(3)]
        vel_pred = []
        for ci in range(3):
            qc = vel_c[ci]
            adv_q = visc_f = 0.0
            for ax in range(3):
                qm = lerp_py(qc, cm[ax][7 + ci], op_m[ax])
                qp = lerp_py(qc, cp[ax][7 + ci], op_p[ax])
                va = vel_c[ax]
                dq_upw = (qc - qm) if va >= 0.0 else (qp - qc)
                adv_q += va * dq_upw * inv_dx
                muf_p = ((2.0 * mu_c * mu_p[ax]) / (mu_c + mu_p[ax] + 1e-12)) * op_p[ax]
                muf_m = ((2.0 * mu_c * mu_m[ax]) / (mu_c + mu_m[ax] + 1e-12)) * op_m[ax]
                fp = muf_p * (cp[ax][7 + ci] - qc) * inv_dx
                fm = muf_m * (qc - cm[ax][7 + ci]) * inv_dx
                visc_f += (fp - fm)
            vel_pred.append(qc + dt * (-adv_q + (visc_f * inv_dx / rho_c)) + t_hat[ci] * (-(u_tau * u_tau) * d_area * dt / dv))
        cz_m_vel = (cm[2][7], cm[2][8], cm[2][9])
        u_out, v_out, w_out = apply_vel_bc_py(vel_pred, chi, bc, x, y, z, cz_m_vel, cfg, sea)
        out.append((alpha, nu_new, chi, bc, x, y, z, u_out, v_out, w_out, p_rgh, p_prev, rhs))
    return out


def oracle_sk3_prgh_rhs_init(grid, dims, cfg, sea=SEA_OFF):
    dt, dx = cfg[0], cfg[1]
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nbr_m = [shift3d_grid(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    nbr_p = [shift3d_grid(grid, dims, d) for d in axes]
    out = []
    for idx, c in enumerate(grid):
        alpha, nu_t, chi, bc, x, y, z, us, vs, ws, p_rgh, _, _ = c
        fl_dom = is_fluid_dom_of(bc)
        rho_c, gz_c = rho_of(alpha), gz_of(z)
        vel_c = (us, vs, ws)
        ub_c = hull_body_vel_py(x, y, z, cfg)
        div_uf = 0.0
        for ax in range(3):
            cm, cp = nbr_m[ax][idx], nbr_p[ax][idx]
            op_p, op_m = face_open_p(c, cp), face_open_p(cm, c)
            hap_p, hap_m = face_hull_ap(c, cp), face_hull_ap(cm, c)
            rho_p, rho_m = rho_of(cp[0]), rho_of(cm[0])
            bp, bm = (2.0 / (rho_c + rho_p)) * op_p, (2.0 / (rho_c + rho_m)) * op_m
            gzf_p, gzf_m = 0.5 * (gz_c + gz_of(cp[6])), 0.5 * (gz_of(cm[6]) + gz_c)
            ub_p = hull_body_vel_py(cp[4], cp[5], cp[6], cfg)
            ub_m = hull_body_vel_py(cm[4], cm[5], cm[6], cfg)
            uf_east = 0.5 * (vel_c[ax] + cp[7 + ax]) * op_p + dt * bp * gzf_p * (rho_p - rho_c) / dx + hap_p * 0.5 * (ub_c[ax] + ub_p[ax])
            uf_west = 0.5 * (cm[7 + ax] + vel_c[ax]) * op_m + dt * bm * gzf_m * (rho_c - rho_m) / dx + hap_m * 0.5 * (ub_m[ax] + ub_c[ax])
            div_uf += (uf_east - uf_west)
        rhs_new = (dx / dt) * div_uf * fl_dom
        _, _, _, prgh_wave = stokes_wave_py(x, y, z, cfg, sea, sp_in_of(bc))
        p_sp1 = lerp_py(p_rgh, prgh_wave, sp_in_of(bc))
        p_sp2 = lerp_py(p_sp1, 0.0, sp_out_of(bc))
        p_clean = p_sp2 * fl_dom * (1.0 - chi)
        out.append((alpha, nu_t, chi, bc, x, y, z, us, vs, ws, p_clean, p_clean, rhs_new))
    return out


def oracle_sk4_prgh_poisson(grid, dims, cfg, sea=SEA_OFF):
    omega_j, beta_hb = cfg[4], cfg[5]
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nbr_m = [shift3d_grid(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    nbr_p = [shift3d_grid(grid, dims, d) for d in axes]
    out = []
    for idx, c in enumerate(grid):
        alpha, nu_t, chi, bc, x, y, z, us, vs, ws, p_rgh, p_prev, rhs = c
        fl_dom = is_fluid_dom_of(bc)
        rho_c = rho_of(alpha)
        b_tot = 1e-9
        p_weighted = 0.0
        for ax in range(3):
            cm, cp = nbr_m[ax][idx], nbr_p[ax][idx]
            bp = (2.0 / (rho_c + rho_of(cp[0]))) * face_open_p(c, cp)
            bm = (2.0 / (rho_c + rho_of(cm[0]))) * face_open_p(cm, c)
            b_tot += (bp + bm)
            p_weighted += bp * cp[10] + bm * cm[10]
        p_star = (p_weighted - rhs) / b_tot
        p_jac = lerp_py(p_rgh, p_star, omega_j)
        p_hb = p_jac + beta_hb * (p_jac - p_prev)
        _, _, _, prgh_wave = stokes_wave_py(x, y, z, cfg, sea, sp_in_of(bc))
        p_sp1 = lerp_py(p_hb, prgh_wave, 0.5 * sp_in_of(bc))
        p_sp2 = lerp_py(p_sp1, 0.0, 0.5 * sp_out_of(bc))
        active = fl_dom * (1.0 if chi < 0.999 else 0.0)
        p_next = p_sp2 * active
        out.append((alpha, nu_t, chi, bc, x, y, z, us, vs, ws, p_next, p_rgh, rhs))
    return out


def oracle_sk4_prgh_poisson_pcg(grid, dims, cfg, sea=SEA_OFF):
    """
    Exact 64-bit direct solve of the SPD cut-cell variable-density `p_rgh` elliptic system solved by
    `sk4_prgh_poisson_pcg`, including exact Jacobi fixed-point wave-maker (`spIn -> prghWave`) and
    beach (`spOut -> 0`) Robin penalties in the operator/RHS and automatic reference-cell pinning
    on pure-Neumann closed tanks.
    """
    nx, ny, nz = dims
    n = nx * ny * nz
    omega_eff = max((1.0 + cfg[5]) * cfg[4], 0.1)
    eps_reg = 1e-9
    active = [is_fluid_dom_of(c[3]) * (1.0 if c[2] < 0.999 else 0.0) for c in grid]
    nbr_offsets = ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1))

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
                for dx_i, dy_i, dz_i in nbr_offsets:
                    jdx = (((ix + dx_i) % nx) * ny + ((iy + dy_i) % ny)) * nz + ((iz + dz_i) % nz)
                    cn = grid[jdx]
                    bf = (2.0 / (rho_c + rho_of(cn[0]))) * face_open_p(c, cn)
                    b_sum += bf
                    if active[jdx] < 0.5:
                        ext_i += bf
                b_face_sum[idx] = b_sum
                sp_in = sp_in_of(c[3])
                w_in = 0.5 * sp_in
                w_out = 0.5 * sp_out_of(c[3])
                c_k = (1.0 - w_out) * (1.0 - w_in)
                b_tot = b_sum + eps_reg
                gamma = ((1.0 - c_k) / (c_k * omega_eff)) * b_tot
                _, _, _, prgh_wave = stokes_wave_py(c[4], c[5], c[6], cfg, sea, sp_in)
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
    rhs_raw = [(-grid[idx][12] + rhs_sp[idx]) * active[idx] for idx in range(n)]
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
                for dx_i, dy_i, dz_i in nbr_offsets:
                    jdx = (((ix + dx_i) % nx) * ny + ((iy + dy_i) % ny)) * nz + ((iz + dz_i) % nz)
                    cn = grid[jdx]
                    # face_open_p is symmetric in its two cell arguments
                    bf = (2.0 / (rho_c + rho_of(cn[0]))) * face_open_p(c, cn)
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
        alpha, nu_t, chi, bc, x, y, z, us, vs, ws, p_rgh, p_prev, rhs = c
        p_next = float(p_sol[idx]) * active_eff[idx]
        out.append((alpha, nu_t, chi, bc, x, y, z, us, vs, ws, p_next, p_rgh, rhs))
    return out


def oracle_sk5_vel_correct(grid, dims, cfg, sea=SEA_OFF):
    dt, dx = cfg[0], cfg[1]
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nbr_m = [shift3d_grid(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    nbr_p = [shift3d_grid(grid, dims, d) for d in axes]
    out = []
    for idx, c in enumerate(grid):
        alpha, nu_t, chi, bc, x, y, z, us, vs, ws, p_rgh, p_prev, rhs = c
        fl_dom = is_fluid_dom_of(bc)
        rho_c, gz_c = rho_of(alpha), gz_of(z)
        vel_s = (us, vs, ws)
        cm = [nbr_m[ax][idx] for ax in range(3)]
        cp = [nbr_p[ax][idx] for ax in range(3)]
        cz_m_vel = (cm[2][7], cm[2][8], cm[2][9])
        vel_corr = []
        for ax in range(3):
            op_p, op_m = face_open_p(c, cp[ax]), face_open_p(cm[ax], c)
            bp = (2.0 / (rho_c + rho_of(cp[ax][0]))) * op_p
            bm = (2.0 / (rho_c + rho_of(cm[ax][0]))) * op_m
            gzf_p = 0.5 * (gz_c + gz_of(cp[ax][6]))
            gzf_m = 0.5 * (gz_of(cm[ax][6]) + gz_c)
            dp_p = (cp[ax][10] - p_rgh) - gzf_p * (rho_of(cp[ax][0]) - rho_c)
            dp_m = (p_rgh - cm[ax][10]) - gzf_m * (rho_c - rho_of(cm[ax][0]))
            gp_p = bp * (dp_p / dx)
            gp_m = bm * (dp_m / dx)
            wt = max(1.0, op_p + op_m)
            u_cap = 0.5 * dx / max(dt, 1e-12)
            vel_corr.append(clamp_py((vel_s[ax] - dt * (gp_p + gp_m) / wt) * fl_dom, -u_cap, u_cap))
        u_out, v_out, w_out = apply_vel_bc_py(vel_corr, chi, bc, x, y, z, cz_m_vel, cfg, sea)
        out.append((alpha, nu_t, chi, bc, x, y, z, u_out, v_out, w_out, p_rgh, p_prev, rhs))
    return out


def oracle_sk5_vof_vel_step(grid, dims, cfg, sea=SEA_OFF):
    """
    64-bit reference oracle for `sk5_vof_vel_step`:
      1. Computes frozen open-face projected Courant numbers (`face_open_vof`, `dtSub = 0.5*dt`)
         ONCE from post-Poisson `(alpha^n, u*, p_rgh^n)`.
      2. Runs 2 subcycles of 2-pass Zalesak-MULES + 3D CICSAM on `alpha` with that frozen flux,
         applying cut-cell wet-extension and wave-maker/beach relaxation each subcycle.
      3. Applies `oracle_sk5_vel_correct` using the ORIGINAL `alpha^n`, and shifts `p_rgh`
         continuously by `(rho(alpha^{n+1}) - rho(alpha^n)) * gz` on active fluid cells.
    """
    dt, dx, _, c_alpha = cfg[0], cfg[1], cfg[2], cfg[3]
    w_cic = clamp_py(c_alpha, 0.0, 1.0)
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nbr_m1 = [shift3d_grid(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    nbr_p1 = [shift3d_grid(grid, dims, d) for d in axes]

    op_axes, phi_axes = [], []
    for ax in range(3):
        ops, phis = [], []
        for idx, cL in enumerate(grid):
            cR = nbr_p1[ax][idx]
            aL, aR = cL[0], cR[0]
            velL, velR = cL[7 + ax], cR[7 + ax]
            pL, pR = cL[10], cR[10]
            open_vof = face_open_vof(cL, cR)
            dom_open = is_fluid_dom_of(cL[3]) * is_fluid_dom_of(cR[3])
            rhoL, rhoR = rho_of(aL), rho_of(aR)
            betaF = 2.0 / (rhoL + rhoR)
            gzF = 0.5 * (gz_of(cL[6]) + gz_of(cR[6]))
            dpBf = (pR - pL) - gzF * (rhoR - rhoL)
            phiRaw = (0.5 * (velL + velR) - (dt / dx) * betaF * dpBf) * dom_open
            phiUnit = clamp_py(((0.5 * dt) / dx) * phiRaw, -0.165, 0.165) * dom_open
            phiLam = phiUnit * open_vof
            ops.append(open_vof)
            phis.append(phiLam)
        op_axes.append(ops)
        phi_axes.append(phis)

    op_w_axes = [shift3d_grid(op_axes[ax], dims, (-d[0], -d[1], -d[2])) for ax, d in enumerate(axes)]
    op_ee_axes = [shift3d_grid(op_axes[ax], dims, d) for ax, d in enumerate(axes)]

    a_cur = [c[0] for c in grid]
    for _ in range(2):
        am1 = [shift3d_grid(a_cur, dims, (-d[0], -d[1], -d[2])) for d in axes]
        ap1 = [shift3d_grid(a_cur, dims, d) for d in axes]
        ap2 = [shift3d_grid(a_cur, dims, (2 * d[0], 2 * d[1], 2 * d[2])) for d in axes]

        gsq = []
        for idx, ac in enumerate(a_cur):
            s = 0.0
            for ax in range(3):
                am_ref = lerp_py(ac, am1[ax][idx], op_w_axes[ax][idx])
                ap_ref = lerp_py(ac, ap1[ax][idx], op_axes[ax][idx])
                da = 0.5 * (ap_ref - am_ref)
                s += da * da
            gsq.append(s)
        gsq_p1 = [shift3d_grid(gsq, dims, d) for d in axes]

        ex_axes = []
        for ax in range(3):
            ef = []
            for idx, aL in enumerate(a_cur):
                aLL, aR, aRR = am1[ax][idx], ap1[ax][idx], ap2[ax][idx]
                aLL_ref = lerp_py(aL, aLL, op_w_axes[ax][idx])
                aRR_ref = lerp_py(aR, aRR, op_ee_axes[ax][idx])
                phiLam = phi_axes[ax][idx]
                pos = phiLam >= 0.0
                don = aL if pos else aR
                acc = aR if pos else aL
                upr = aLL_ref if pos else aRR_ref
                f_upw = phiLam * don
                c_cfl = min(abs(phiLam), 1.0)
                omc = 1.0 - c_cfl
                pc = c_cfl * omc
                d_up = don - upr
                d_dn = acc - don
                da_sq = (aR - aL) ** 2
                g3d = max(da_sq, 0.5 * (gsq[idx] + gsq_p1[ax][idx]))
                gam = min(1.0, (1.5 * da_sq) / (g3d + 1e-8))
                s_up = 1.0 if d_up >= 0.0 else -1.0
                s_ph = 1.0 if pos else -1.0
                uV = s_up * d_up
                dV = max(0.0, s_up * d_dn)
                mVl = (pc * uV * dV) / (uV + dV + 1e-6)
                chiC = min(c_cfl * dV, omc * uV)
                cuq = min(chiC, pc * (uV + 3.0 * dV) * 0.125)
                mCic = lerp_py(cuq, chiC, gam)
                a_anti = (s_ph * s_up) * lerp_py(mVl, mCic, w_cic)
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
            a_low = ac - div_upw
            rP = min(1.0, max(0.0, 1.0 - a_low) / (p_in + 1e-12))
            rM = min(1.0, max(0.0, a_low) / (p_out + 1e-12))
            r_lims.append((rP, rM))

        r_p1 = [shift3d_grid(r_lims, dims, d) for d in axes]
        ftot_axes = []
        for ax in range(3):
            ft = []
            for idx in range(len(a_cur)):
                ue, ae = ex_axes[ax][idx]
                rL, rR = r_lims[idx], r_p1[ax][idx]
                lim = min(rL[1], rR[0]) if ae >= 0.0 else min(rL[0], rR[1])
                ft.append(ue + ae * lim)
            ftot_axes.append(ft)
        ftot_w = [shift3d_grid(ftot_axes[ax], dims, (-d[0], -d[1], -d[2])) for ax, d in enumerate(axes)]

        a_next = []
        for idx, (ac, c) in enumerate(zip(a_cur, grid)):
            div_tot = sum(ftot_axes[ax][idx] - ftot_w[ax][idx] for ax in range(3))
            _, _, chi, bc, x, y, z = c[:7]
            vol_frac = max(1.0 - chi, 0.05)
            a_adv = clamp_py(ac - div_tot / vol_frac, 0.0, 1.0)
            w0 = is_fluid_dom_of(bc) * (1.0 - chi + 1e-4)
            ws = w0 + 1e-6
            wa = w0 * ac
            for ax in range(3):
                cm, cp = nbr_m1[ax][idx], nbr_p1[ax][idx]
                wm = is_fluid_dom_of(cm[3]) * (1.0 - cm[2] + 1e-4)
                wp = is_fluid_dom_of(cp[3]) * (1.0 - cp[2] + 1e-4)
                ws += wm + wp
                wa += wm * am1[ax][idx] + wp * ap1[ax][idx]
            a_wet_ext = wa / ws
            s_solid = clamp_py((chi - 0.95) * 20.0, 0.0, 1.0)
            w_ext = s_solid * s_solid * (3.0 - 2.0 * s_solid)
            a_ext = lerp_py(a_adv, a_wet_ext, w_ext)
            a_wave, a_calm, _, _ = stokes_wave_py(x, y, z, cfg, sea, sp_in_of(bc))
            a_sp1 = lerp_py(a_ext, a_wave, sp_in_of(bc))
            a_sp2 = lerp_py(a_sp1, a_calm, sp_out_of(bc))
            a_next.append(clamp_py(a_sp2, 0.0, 1.0) * is_fluid_dom_of(bc))
        a_cur = a_next

    vel_cells = oracle_sk5_vel_correct(grid, dims, cfg, sea)
    out = []
    for c_old, c_vel, a_new in zip(grid, vel_cells, a_cur):
        a_old, nu_t, chi, bc, x, y, z, _, _, _, p_old, _, rhs = c_old
        u_n, v_n, w_n = c_vel[7], c_vel[8], c_vel[9]
        active = is_fluid_dom_of(bc) * (1.0 if chi < 0.999 else 0.0)
        p_warm = (p_old + (rho_of(a_new) - rho_of(a_old)) * gz_of(z)) * active
        out.append((a_new, nu_t, chi, bc, x, y, z, u_n, v_n, w_n, p_warm, p_old, rhs))
    return out


def oracle_sk6_forces_moments(grid, dims, cfg):
    dx = cfg[1]
    x_cg, y_cg, z_cg = cfg[18], cfg[19], cfg[20]
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nbr_m = [shift3d_grid(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    nbr_p = [shift3d_grid(grid, dims, d) for d in axes]
    dv, half_area = dx * dx * dx, 0.5 * dx * dx
    water_vol = mix_ke = fx_tot = fy_tot = fz_tot = mx_tot = my_tot = mz_tot = 0.0
    for idx, c in enumerate(grid):
        alpha, nu_t, chi, bc, x, y, z, u, v, w, p_rgh, _, _ = c
        if bc <= -1.125:
            continue
        pore = 1.0 - chi
        rho_c = rho_of(alpha)
        water_vol += pore * alpha * dv
        mix_ke += pore * 0.5 * rho_c * (u * u + v * v + w * w) * dv
        cm = [nbr_m[ax][idx] for ax in range(3)]
        cp = [nbr_p[ax][idx] for ax in range(3)]
        ds_x = (is_fluid_dom_of(cp[0][3]) * cp[0][2] - is_fluid_dom_of(cm[0][3]) * cm[0][2]) * half_area
        ds_y = (is_fluid_dom_of(cp[1][3]) * cp[1][2] - is_fluid_dom_of(cm[1][3]) * cm[1][2]) * half_area
        ds_z = (is_fluid_dom_of(cp[2][3]) * cp[2][2] - is_fluid_dom_of(cm[2][3]) * cm[2][2]) * half_area
        if ds_x * ds_x + ds_y * ds_y + ds_z * ds_z > 0.0:
            w_sum = pore + 1e-6
            a_num, p_num = pore * alpha, pore * p_rgh
            for ax in range(3):
                wm = is_fluid_dom_of(cm[ax][3]) * (1.0 - cm[ax][2])
                wp = is_fluid_dom_of(cp[ax][3]) * (1.0 - cp[ax][2])
                w_sum += wm + wp
                a_num += wm * cm[ax][0] + wp * cp[ax][0]
                p_num += wm * cm[ax][10] + wp * cp[ax][10]
            a_wet, p_rgh_wet = a_num / w_sum, p_num / w_sum
            rho_wet = rho_of(a_wet)
            p_tot = p_rgh_wet - rho_wet * GRAV * z
            dfp_x, dfp_y, dfp_z = p_tot * ds_x, p_tot * ds_y, p_tot * ds_z
        else:
            dfp_x = dfp_y = dfp_z = 0.0

        nu_mol = mu_of(alpha) / rho_c
        u_tau, _, d_area, _, t_hat = sk_spalding_wall_py(c, cm, cp, cfg, nu_mol)
        shear_mag = rho_c * (u_tau * u_tau) * d_area
        dfx = dfp_x + t_hat[0] * shear_mag
        dfy = dfp_y + t_hat[1] * shear_mag
        dfz = dfp_z + t_hat[2] * shear_mag
        rx, ry, rz = x - x_cg, y - y_cg, z - z_cg
        dmx = ry * dfz - rz * dfy
        dmy = rz * dfx - rx * dfz
        dmz = rx * dfy - ry * dfx
        fx_tot += dfx
        fy_tot += dfy
        fz_tot += dfz
        mx_tot += dmx
        my_tot += dmy
        mz_tot += dmz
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
                    chi0 = hull_sdf_chi_py(x, y, z, cfg) * fl
                    u0 = (cfg[2] + 0.15 * r.uniform(-1, 1)) * fl
                    v0 = 0.10 * r.uniform(-1, 1) * fl
                    w0 = 0.08 * r.uniform(-1, 1) * fl
                    pr0 = 150.0 * r.uniform(-1, 1) * fl
                    pp0 = (pr0 + 12.0 * r.uniform(-1, 1)) * fl
                    rhs0 = 25.0 * r.uniform(-1, 1) * fl
                    g.append((a0, nut0, chi0, bc, x, y, z, u0, v0, w0, pr0, pp0, rhs0))
        return g

    g_a, g_b = make_grid(1, cfg_a), make_grid(2, cfg_b)
    g_a_nochi = [(c[0], c[1], 0.0, *c[3:]) for c in g_a]
    g_b_nochi = [(c[0], c[1], 0.0, *c[3:]) for c in g_b]
    g_a_1a = oracle_sk1a_cicsam_limiters(g_a, dims, cfg_a)
    g_b_1a = oracle_sk1a_cicsam_limiters(g_b, dims, cfg_b)
    g_a_3 = oracle_sk3_prgh_rhs_init(g_a, dims, cfg_a)
    g_b_3 = oracle_sk3_prgh_rhs_init(g_b, dims, cfg_b)

    # Test A drives a random 32-component directional irregular sea through the wave-maker cells on top of the
    # primary Stokes wave; test B keeps `SEA_OFF` (regular-wave regression of the pre-irregular kernels).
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

    # Sanity check: converged Jacobi (`sk4_prgh_poisson`) MUST match `sk4_prgh_poisson_pcg` on ALL cells
    # (interior, cut-cell hull, Stokes+irregular wave-maker `spIn=0.65`, AND beach sponge `spOut=0.55`)!
    g_a_jac = g_a_3
    for _ in range(1500):
        g_a_jac = oracle_sk4_prgh_poisson(g_a_jac, dims, cfg_a, sea_a)
    g_a_pcg = oracle_sk4_prgh_poisson_pcg(g_a_3, dims, cfg_a, sea_a)
    p_sk_max = max(abs(c[10]) for c in g_a_pcg)
    sk_sp_diff = max(abs(a[10] - b[10]) for a, b in zip(g_a_jac, g_a_pcg)) / max(p_sk_max, 1.0)
    assert sk_sp_diff < 1e-8, f"sk4 wave-maker/beach Jacobi-vs-PCG fixed-point mismatch: {sk_sp_diff:.3e}"

    # Pure-Neumann closed-tank cut-cell grid (all walls -1.25, no atmosphere/sponge) for closed-domain pin test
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
                    chi0 = hull_sdf_chi_py(x, y, z, cfg) * fl
                    u0 = 0.15 * r.uniform(-1, 1) * fl
                    v0 = 0.10 * r.uniform(-1, 1) * fl
                    w0 = 0.08 * r.uniform(-1, 1) * fl
                    pr0 = 80.0 * r.uniform(-1, 1) * fl
                    pp0 = (pr0 + 6.0 * r.uniform(-1, 1)) * fl
                    rhs0 = 15.0 * r.uniform(-1, 1) * fl
                    g.append((a0, nut0, chi0, bc, x, y, z, u0, v0, w0, pr0, pp0, rhs0))
        return g

    g_c_3 = oracle_sk3_prgh_rhs_init(make_closed_grid(3, cfg_b), dims, cfg_b)
    out_pcg_c = oracle_sk4_prgh_poisson_pcg(g_c_3, dims, cfg_b, SEA_OFF)

    def wrap_tests(fn, ga_in, gb_in, out_is_grid=True, with_sea=False):
        if with_sea:
            oa, ob = fn(ga_in, dims, cfg_a, sea_a), fn(gb_in, dims, cfg_b, SEA_OFF)
            ex_a, ex_b = [j_sea(sea_a)], [j_sea(SEA_OFF)]
        else:
            oa, ob = fn(ga_in, dims, cfg_a), fn(gb_in, dims, cfg_b)
            ex_a, ex_b = [], []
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
        eps_sdf = cfg[17]
        cg = (cfg[18], cfg[19], cfg[20])
        rot_t = quat_to_rot_transpose(cfg[21], cfg[22], cfg[23], cfg[24])
        coeffs = brick["coeffs_f32"].astype(float).tolist()
        out = []
        for c in g_in:
            bc = c[3]
            phi = sample_brick_phi_py(
                coeffs, brick["dims"], brick["sym_axis"], brick["origin"], brick["spacing"],
                brick["sym_value"], cg, rot_t, demi_off, (c[4], c[5], c[6]),
            )
            sig = clamp_py(0.5 - phi / (2.0 * eps_sdf), 0.0, 1.0)
            chi_new = (sig * sig * (3.0 - 2.0 * sig)) * is_fluid_dom_of(bc)
            out.append((c[0], c[1], chi_new, *c[3:]))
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
        eps_sdf = cfg[17]
        cg = (cfg[18], cfg[19], cfg[20])
        rot_t = quat_to_rot_transpose(cfg[21], cfg[22], cfg[23], cfg[24])
        r1, r2, r3 = rot_t
        out = []
        for c in g_in:
            bc = c[3]
            dx_r, dy_r, dz_r = c[4] - cg[0], c[5] - cg[1], c[6] - cg[2]
            cbx = r1[0] * dx_r + r1[1] * dy_r + r1[2] * dz_r
            cby = r2[0] * dx_r + r2[1] * dy_r + r2[2] * dz_r
            cbz = r3[0] * dx_r + r3[1] * dy_r + r3[2] * dz_r
            phi_acc = 0.0
            for idx_c, sp in enumerate(comp_specs):
                if not sp["active"]:
                    continue
                b = sp["brick"]
                lo = sp["local_off"]
                # Evaluate directly in body frame via identity rotation + cg=0 on shifted body point
                phi_m = sample_brick_phi_py(
                    sp["coeffs"], b["dims"], b["sym_axis"], b["origin"], b["spacing"],
                    b["sym_value"], lo, ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
                    sp["demi_off"], (cbx, cby, cbz),
                )
                phi_acc = phi_m if idx_c == 0 else csg_op_py(sp["csg_op"], phi_acc, phi_m, sp["smooth_k"])
            sig = clamp_py(0.5 - phi_acc / (2.0 * eps_sdf), 0.0, 1.0)
            chi_new = (sig * sig * (3.0 - 2.0 * sig)) * is_fluid_dom_of(bc)
            out.append((c[0], c[1], chi_new, *c[3:]))
        return out

    # Compact bridgedeck/appendage second brick for multi-brick CSG test (smooth union + smooth subtract)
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
        {"id": "sk0_sdf_hull", "tests": wrap_tests(oracle_sk0_sdf_hull, g_a_nochi, g_b_nochi)},
        {"id": "sk0_sdf_brick_hull", "tests": brick_tests},
        {"id": "sk0_sdf_brick_craft", "tests": craft_tests},
        {"id": "sk1a_cicsam_limiters", "tests": wrap_tests(oracle_sk1a_cicsam_limiters, g_a, g_b)},
        {"id": "sk1b_cicsam_advance", "tests": wrap_tests(oracle_sk1b_cicsam_advance, g_a_1a, g_b_1a, with_sea=True)},
        {"id": "sk2_mom_sa_predict", "tests": wrap_tests(oracle_sk2_mom_sa_predict, g_a, g_b, with_sea=True)},
        {
            "id": "sk3_prgh_rhs_init",
            "tol": 5e-6,
            "g3_budget": "F32 833:1 air-water Rhie-Chow divergence scaling (dx/dt)*divUf (~1.5e-6 rel vs 64-bit C99 oracle)",
            "tests": wrap_tests(oracle_sk3_prgh_rhs_init, g_a, g_b, with_sea=True),
        },
        {
            "id": "sk4_prgh_poisson",
            "tol": 2e-5,
            "g3_budget": "F32 833:1 air-water cut-cell Jacobi Poisson cancellation: weighted neighbor pressures of ~5e2 cancel to ~1, so one F32 rounding is ~2.4e-5 (~1.6e-5 rel observed vs 64-bit C99 oracle)",
            "tests": wrap_tests(oracle_sk4_prgh_poisson, g_a_3, g_b_3, with_sea=True),
        },
        {
            "id": "sk4_prgh_poisson_pcg",
            "tol": 2e-4,
            "g3_budget": "F32 833:1 air-water cut-cell MG-PCG iterative solve to 5e-7 relative residual vs 64-bit direct LU oracle across wave-maker/beach and closed-tank domains (kappa * 5e-7 solution error)",
            "tests": wrap_tests(oracle_sk4_prgh_poisson_pcg, g_a_3, g_b_3, with_sea=True) + [
                {
                    "in": [[j_cell(c) for c in g_c_3], j_dims(dims), j_cfg(cfg_b), j_sea(SEA_OFF)],
                    "out": [j_cell(c) for c in out_pcg_c],
                },
            ],
        },
        {"id": "sk5_vel_correct", "tests": wrap_tests(oracle_sk5_vel_correct, g_a_3, g_b_3, with_sea=True)},
        {
            "id": "sk5_vof_vel_step",
            "tol": 1e-5,
            "g3_budget": "F32 833:1 air-water p_rgh density shift (rho(alpha_new) - rho(alpha_old)) * g * z amplifies F32 alpha rounding by ~1e3 (~3.6e-6 rel observed vs 64-bit C99 oracle)",
            "tests": wrap_tests(oracle_sk5_vof_vel_step, g_a_3, g_b_3, with_sea=True),
        },
        {"id": "sk6_forces_moments", "tests": wrap_tests(oracle_sk6_forces_moments, g_a, g_b, out_is_grid=False)},
    ]

    # Include the 5 two-level SDF, FSI & 6-DOF problems owned by `gen_two_level_vof_seakeeping_fixtures.py`
    # so running `gen_lam_seakeeping.py` directly always produces the complete 17-problem suite.
    from gen_two_level_vof_seakeeping_fixtures import (
        build_sk0_two_level_tests,
        build_sk0_two_level_craft_tests,
        build_sk_evolve_two_level_fsi_test,
        build_sk_6dof_two_level_tests,
    )
    step_6dof_prob, evolve_6dof_prob = build_sk_6dof_two_level_tests(as_f32=False)
    _, evolve_6dof_f32_prob = build_sk_6dof_two_level_tests(as_f32=True)
    problems.extend([
        build_sk0_two_level_tests(problems),
        build_sk0_two_level_craft_tests(problems),
        build_sk_evolve_two_level_fsi_test(as_f32=False),
        build_sk_evolve_two_level_fsi_test(as_f32=True),
        step_6dof_prob,
        evolve_6dof_prob,
        evolve_6dof_f32_prob,
    ])

    default_out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lam_seakeeping", "problems.json")
    out_path = sys.argv[1] if len(sys.argv) > 1 else default_out
    gen_ids = {p["id"] for p in problems}
    if os.path.exists(out_path):
        with open(out_path, "r", encoding="utf-8") as f:
            existing = json.load(f)
        problems.extend(p for p in existing if p["id"] not in gen_ids)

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
