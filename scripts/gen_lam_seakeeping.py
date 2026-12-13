#!/usr/bin/env python3
"""
64-bit Reference Oracle & Test/Fixture Generator for `lam_seakeeping/seakeeping.lam`:
3D Two-Phase Free-Surface Seakeeping Solver (2-Pass Zalesak-MULES + 3D CICSAM VOF +
Analytic 3D Wigley/Chine Hull SDF Smooth Cut-Cell Apertures + Implicit Brinkman FSI +
Dual-Zone Stokes Wave-Maker / Absorbing Beach + Gauss-Green Heave/Pitch Force & Moment Reducer).

8 Entrypoints:
  0.  `@sk0_sdf_hull`         — Analytic 3D rotated/translated Wigley/chine hull SDF -> smooth C1 cut-cell `chi`
  1a. `@sk1a_cicsam_limiters` — Cut-cell aperture-weighted 3D CICSAM/TVD face fluxes & Zalesak (R+, R-) limiters
  1b. `@sk1b_cicsam_advance`  — Symmetric Zalesak VOF update + upstream Stokes wave-maker / downstream beach BCs
  2.  `@sk2_mom_sa_predict`   — Cut-cell 3D momentum + Egorov-damped SA turbulence + implicit Brinkman moving-hull BC
  3.  `@sk3_prgh_rhs_init`    — Moving-hull piston + fluid divergence RHS (`a_f u_fluid + (1-a_f) u_body`)
  4.  `@sk4_prgh_poisson`     — Aperture-weighted 833:1 variable-density Heavy-Ball elliptic Pressure-Poisson sweep
  5.  `@sk5_vel_correct`      — Balanced-force cut-cell velocity projection + Brinkman & Stokes wave-maker BCs
  6.  `@sk6_forces_moments`   — Wet-reconstructed Gauss-Green SDF normal integration -> (vol, ke, Fx, Fz, My, Fz_buoy)

Cell Layout (13 floats):
  Cell = ( ((alpha, nu_t), (chi, bc)), ( (x, (y, z)), ((u, (v, w)), (p_rgh, (p_prev, rhs))) ) )

Cfg Layout (23 floats):
  Cfg = ( (Sim6, Wave5), Hull12 )
    Sim6   = ( (dt, dx), ( (u_inf, c_alpha), (omega_j, beta_hb) ) )
    Wave5  = ( ( (wave_amp, wave_k), (wave_omega0, wave_phase) ), water_depth_h )
    Hull12 = ( ( (L_hull, B_hull), (T_draft, F_deck) ),
               ( (chine_blend, eps_sdf),
                 ( ((x_cg, z_cg), theta), ((vx_cg, vz_cg), q_pitch) ) ) )
"""
import json
import math
import os
import random
import struct

RHO_A = 1.2
DRHO = 998.8       # RHO_W = 1000.0 (833.33:1 water/air density ratio)
RHO_W = 1000.0
MU_A = 1.8e-5
DMU = 9.82e-4      # MU_W = 1.0e-3
GRAV = 9.81
BRINKMAN_LAM = 40.0


def jint(n):
    return {"int": int(n)}


def jpair(a, b):
    return {"pair": [a, b]}


def j_dims(dims):
    nx, ny, nz = dims
    return jpair(jint(nx), jpair(jint(ny), jint(nz)))


def j_cfg(cfg):
    (
        dt, dx, u_inf, c_alpha, omega_j, beta_hb,
        w_amp, w_k, w_om0, w_phase, w_h,
        L_h, B_h, T_h, F_h, chine, eps_sdf,
        x_cg, z_cg, theta, vx_cg, vz_cg, q_pitch,
    ) = [float(v) for v in cfg]
    sim6 = jpair(
        jpair(dt, dx),
        jpair(jpair(u_inf, c_alpha), jpair(omega_j, beta_hb)),
    )
    wave5 = jpair(
        jpair(jpair(w_amp, w_k), jpair(w_om0, w_phase)),
        w_h,
    )
    hull12 = jpair(
        jpair(jpair(L_h, B_h), jpair(T_h, F_h)),
        jpair(
            jpair(chine, eps_sdf),
            jpair(
                jpair(jpair(x_cg, z_cg), theta),
                jpair(jpair(vx_cg, vz_cg), q_pitch),
            ),
        ),
    )
    return jpair(jpair(sim6, wave5), hull12)


def j_cell(c):
    alpha, nu_t, chi, bc, x, y, z, u, v, w, p_rgh, p_prev, rhs = [float(val) for val in c]
    meta4 = jpair(jpair(alpha, nu_t), jpair(chi, bc))
    pos3 = jpair(x, jpair(y, z))
    dyn6 = jpair(jpair(u, jpair(v, w)), jpair(p_rgh, jpair(p_prev, rhs)))
    return jpair(meta4, jpair(pos3, dyn6))


def pack_input_binary(path, cells_flat_13, dims, cfg23):
    """Writes binary float32 input buffer matching Laminate's FlattenValue((StateGrid, Dims, Cfg))."""
    nx, ny, nz = dims
    tail = [float(nx), float(ny), float(nz)] + [float(v) for v in cfg23]
    with open(path, "wb") as f:
        f.write(struct.pack(f"<{len(cells_flat_13)}f", *cells_flat_13))
        f.write(struct.pack(f"<{len(tail)}f", *tail))
    return len(cells_flat_13) + len(tail)


# =============================================================================
# Helper Primitives (Exact 1-to-1 Match With seakeeping.lam)
# =============================================================================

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
    fl = is_fluid_dom_of(c_l[3]) * is_fluid_dom_of(c_r[3])
    ap = clamp_py(1.0 - 0.5 * (c_l[2] + c_r[2]), 0.0, 1.0)
    return fl * ap


def face_open_p(c_l, c_r):
    nw = not_wall_of(c_l[3]) * not_wall_of(c_r[3])
    ap = clamp_py(1.0 - 0.5 * (c_l[2] + c_r[2]), 0.0, 1.0)
    return nw * ap


def face_hull_ap(c_l, c_r):
    nw = not_wall_of(c_l[3]) * not_wall_of(c_r[3])
    ap = clamp_py(1.0 - 0.5 * (c_l[2] + c_r[2]), 0.0, 1.0)
    return nw * (1.0 - ap)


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


def hull_body_vel_py(x, z, cfg):
    x_cg, z_cg, _, vx_cg, vz_cg, q_pitch = cfg[17:23]
    dx_r = x - x_cg
    dz_r = z - z_cg
    return (vx_cg + q_pitch * dz_r, 0.0, vz_cg - q_pitch * dx_r)


def hull_sdf_chi_py(x, y, z, cfg):
    L_h, B_h, T_h, F_h, chine, eps_sdf, x_cg, z_cg, theta = cfg[11:20]
    dx_r = x - x_cg
    dz_r = z - z_cg
    ct = math.cos(theta)
    st = math.sin(theta)
    xb = dx_r * ct - dz_r * st
    yb = y
    zb = dx_r * st + dz_r * ct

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
    phi = math.sqrt(out_sq + 1e-24) - 1e-12 + in_neg
    # Note: let us use exact `sqrt(out_sq)` (in Laminate `sqrt(0.0) == 0.0`!):
    phi = math.sqrt(out_sq) + in_neg

    sig = clamp_py(0.5 - phi / (2.0 * eps_sdf), 0.0, 1.0)
    return sig * sig * (3.0 - 2.0 * sig)


def stokes_wave_py(x, z, cfg):
    """Returns (alpha_wave, alpha_calm, u_wave, w_wave, prgh_wave) at (x, z)."""
    _, dx, u_inf = cfg[0], cfg[1], cfg[2]
    w_amp, w_k, w_om0, w_phase, w_h = cfg[6:11]
    psi = w_k * x - w_phase
    cp = math.cos(psi)
    sp = math.sin(psi)
    c2p = 2.0 * cp * cp - 1.0
    eta = w_amp * cp + 0.5 * w_k * (w_amp * w_amp) * c2p

    a_wave = clamp_py(0.5 + (eta - z) / dx, 0.0, 1.0)
    a_calm = clamp_py(0.5 - z / dx, 0.0, 1.0)

    zw = min(z - eta, 0.0)
    sz = clamp_py(zw + w_h, 0.0, w_h)
    kh_safe = max(w_k * w_h, 0.05)
    ep = math.exp(w_k * (sz - w_h))
    em = math.exp(-w_k * (sz + w_h))
    e0 = math.exp(-2.0 * kh_safe)
    denom_s = max(1.0 - e0, 1e-6)
    denom_c = 1.0 + e0

    ch_over_sh = (ep + em) / denom_s
    sh_over_sh = (ep - em) / denom_s
    ch_over_ch = (ep + em) / denom_c

    u_wave = u_inf + w_amp * w_om0 * ch_over_sh * cp
    w_wave = w_amp * w_om0 * sh_over_sh * sp
    prgh_wave = RHO_W * GRAV * eta * ch_over_ch * a_wave
    return a_wave, a_calm, u_wave, w_wave, prgh_wave


# =============================================================================
# 8 Exact Stage Oracles
# =============================================================================

def oracle_sk0_sdf_hull(grid, dims, cfg):
    out = []
    for c in grid:
        alpha, nu_t, _, bc, x, y, z, u, v, w, p_rgh, p_prev, rhs = c
        chi_new = hull_sdf_chi_py(x, y, z, cfg) * is_fluid_dom_of(bc)
        out.append((alpha, nu_t, chi_new, bc, x, y, z, u, v, w, p_rgh, p_prev, rhs))
    return out


def compute_sk_gsq_grid(grid, dims):
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nm = [shift3d_grid(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    np_ = [shift3d_grid(grid, dims, d) for d in axes]
    gsq = []
    for i, c in enumerate(grid):
        a_c = c[0]
        s = 0.0
        for ax in range(3):
            cm = nm[ax][i]
            cp = np_[ax][i]
            wm = face_open_vof(cm, c)
            wp = face_open_vof(c, cp)
            am = lerp_py(a_c, cm[0], wm)
            ap = lerp_py(a_c, cp[0], wp)
            da = 0.5 * (ap - am)
            s += da * da
        gsq.append(s)
    return gsq


def sk_cicsam_east_fluxes_py(c_ll, gsq_l, c_l, c_r, gsq_r, c_rr, axis_idx, dt, dx, c_alpha):
    a_l, _, _, _, _, _, z_l, u_l, v_l, w_l, p_l, _, _ = c_l
    a_r, _, _, _, _, _, z_r, u_r, v_r, w_r, p_r, _, _ = c_r
    vel_l = (u_l, v_l, w_l)[axis_idx]
    vel_r = (u_r, v_r, w_r)[axis_idx]

    w_ll = face_open_vof(c_ll, c_l)
    w_rr = face_open_vof(c_r, c_rr)
    a_ll = lerp_py(a_l, c_ll[0], w_ll)
    a_rr = lerp_py(a_r, c_rr[0], w_rr)

    open_vof = face_open_vof(c_l, c_r)
    lam = (0.5 * dt) / dx

    rho_l = rho_of(a_l)
    rho_r = rho_of(a_r)
    beta_f = 2.0 / (rho_l + rho_r)
    gz_f = 0.5 * (gz_of(z_l) + gz_of(z_r))
    dp_bf = (p_r - p_l) - gz_f * (rho_r - rho_l)
    phi_raw = (0.5 * (vel_l + vel_r) - (2.0 * lam) * beta_f * dp_bf) * open_vof
    phi_lam = clamp_py(lam * phi_raw, -0.165, 0.165) * open_vof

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
        div_upw = 0.0
        p_in = 0.0
        p_out = 0.0
        for ax in range(3):
            cm1, cp1 = nbr_m1[ax][idx], nbr_p1[ax][idx]
            cm2, cp2 = nbr_m2[ax][idx], nbr_p2[ax][idx]
            ue, ae = sk_cicsam_east_fluxes_py(cm1, gsq[idx], c, cp1, gsq_p1[ax][idx], cp2, ax, dt, dx, c_alpha)
            uw, aw = sk_cicsam_east_fluxes_py(cm2, gsq_m1[ax][idx], cm1, c, gsq[idx], cp1, ax, dt, dx, c_alpha)
            div_upw += (ue - uw)
            p_in += max(-ae, 0.0) + max(aw, 0.0)
            p_out += max(ae, 0.0) + max(-aw, 0.0)

        a_low = alpha - div_upw
        r_plus = min(1.0, max(0.0, 1.0 - a_low) / (p_in + 1e-12))
        r_minus = min(1.0, max(0.0, a_low) / (p_out + 1e-12))
        out.append((alpha, nu_t, chi, bc, x, y, z, u, v, w, p_rgh, r_plus, r_minus))
    return out


def oracle_sk1b_cicsam_advance(grid, dims, cfg):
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
        alpha, nu_t, chi, bc, x, y, z, u, v, w, p_rgh, rp_c, rm_c = c
        div_tot = 0.0
        w0_c = is_fluid_dom_of(bc) * (1.0 - chi + 1e-4)
        a_wet_num = w0_c * alpha
        a_wet_den = w0_c + 1e-6
        for ax in range(3):
            cm1, cp1 = nbr_m1[ax][idx], nbr_p1[ax][idx]
            cm2, cp2 = nbr_m2[ax][idx], nbr_p2[ax][idx]
            ue, ae = sk_cicsam_east_fluxes_py(cm1, gsq[idx], c, cp1, gsq_p1[ax][idx], cp2, ax, dt, dx, c_alpha)
            uw, aw = sk_cicsam_east_fluxes_py(cm2, gsq_m1[ax][idx], cm1, c, gsq[idx], cp1, ax, dt, dx, c_alpha)
            lam_e = min(rm_c, cp1[11]) if ae >= 0.0 else min(cp1[12], rp_c)
            lam_w = min(cm1[12], rp_c) if aw >= 0.0 else min(rm_c, cm1[11])
            div_tot += (ue + lam_e * ae) - (uw + lam_w * aw)
            wm = is_fluid_dom_of(cm1[3]) * (1.0 - cm1[2] + 1e-4)
            wp = is_fluid_dom_of(cp1[3]) * (1.0 - cp1[2] + 1e-4)
            a_wet_num += wm * cm1[0] + wp * cp1[0]
            a_wet_den += wm + wp

        a_adv = clamp_py(alpha - div_tot, 0.0, 1.0)
        # Smooth ghost extension into hull interior so moving cut-cells inherit surrounding pore-fluid phase:
        a_ext = lerp_py(a_adv, a_wet_num / a_wet_den, chi * chi)

        a_wave, a_calm, _, _, _ = stokes_wave_py(x, z, cfg)
        w_in = sp_in_of(bc)
        w_out = sp_out_of(bc)
        a_sp1 = lerp_py(a_ext, a_wave, w_in)
        a_sp2 = lerp_py(a_sp1, a_calm, w_out)
        a_new = clamp_py(a_sp2, 0.0, 1.0) * is_fluid_dom_of(bc)
        out.append((a_new, nu_t, chi, bc, x, y, z, u, v, w, p_rgh, rp_c, rm_c))
    return out


def apply_vel_bc_py(vel_raw, chi, bc, x, z, cz_m_vel, cfg):
    u_inf = cfg[2]
    fl = is_fluid_dom_of(bc)
    atm = is_atm_of(bc)
    w_in = sp_in_of(bc)
    w_out = sp_out_of(bc)
    _, _, u_wave, w_wave, _ = stokes_wave_py(x, z, cfg)
    ub = hull_body_vel_py(x, z, cfg)

    wave_tgt = (u_wave, 0.0, w_wave)
    calm_tgt = (u_inf, 0.0, 0.0)
    b_sub = max(0.0, 2.0 * chi - 1.0)
    b_wt = 25.0 * b_sub * b_sub

    res = []
    for i in range(3):
        # Implicit Brinkman enforcement toward moving hull rigid-body velocity:
        q_brink = (vel_raw[i] + b_wt * ub[i]) / (1.0 + b_wt)
        q_in = lerp_py(q_brink, wave_tgt[i], w_in)
        q_out = lerp_py(q_in, calm_tgt[i], w_out)
        res.append(fl * q_out + atm * cz_m_vel[i])
    return res[0], res[1], res[2]


def oracle_sk2_mom_sa_predict(grid, dims, cfg):
    dt, dx = cfg[0], cfg[1]
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nbr_m = [shift3d_grid(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    nbr_p = [shift3d_grid(grid, dims, d) for d in axes]

    inv_dx = 1.0 / dx
    inv_2dx = 0.5 / dx
    inv_dx2 = 1.0 / (dx * dx)

    out = []
    for idx, c in enumerate(grid):
        alpha, nu_t, chi, bc, x, y, z, u, v, w, p_rgh, p_prev, rhs = c
        fl = is_fluid_dom_of(bc) * (1.0 - chi)
        rho_c = rho_of(alpha)
        vel_c = (u, v, w)

        cm = [nbr_m[ax][idx] for ax in range(3)]
        cp = [nbr_p[ax][idx] for ax in range(3)]
        op_m = [face_open_p(cm[ax], c) for ax in range(3)]
        op_p = [face_open_p(c, cp[ax]) for ax in range(3)]

        grad_a_sq = 0.0
        lap_nu = 0.0
        adv_nu = 0.0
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
            g_vec = tuple(
                (lerp_py(vel_c[ci], vp_vec[ci], op_p[ax]) - lerp_py(vel_c[ci], vm_vec[ci], op_m[ax])) * inv_2dx
                for ci in range(3)
            )
            du_d.append(g_vec)

        dudx, dvdx, dwdx = du_d[0]
        dudy, dvdy, dwdy = du_d[1]
        dudz, dvdz, dwdz = du_d[2]
        s2 = (
            2.0 * (dudx * dudx + dvdy * dvdy + dwdz * dwdz)
            + (dudy + dvdx) ** 2
            + (dudz + dwdx) ** 2
            + (dvdz + dwdy) ** 2
        )
        s_mag = math.sqrt(s2 + 1e-12)
        fs_damp = 1.0 / (1.0 + 0.5 * (dx * dx) * grad_a_sq)

        nu_mol = mu_of(alpha) / rho_c
        nu_dest = 0.0625 * (nu_t * nu_t) * inv_dx2
        nu_raw = nu_t + dt * (
            0.1355 * s_mag * nu_t * fs_damp
            + 1.5 * (nu_mol + nu_t) * lap_nu
            - adv_nu
            - nu_dest
        )
        sgs_floor = max(1e-6, (0.16 * dx) ** 2 * s_mag * fs_damp)
        nu_new = clamp_py(nu_raw, sgs_floor, 0.05 * dx) * fl

        mu_c = mu_of(alpha) + rho_c * nu_new
        mu_m = [(mu_of(cm[ax][0]) + rho_of(cm[ax][0]) * cm[ax][1]) for ax in range(3)]
        mu_p = [(mu_of(cp[ax][0]) + rho_of(cp[ax][0]) * cp[ax][1]) for ax in range(3)]

        vel_pred = []
        for ci in range(3):
            qc = vel_c[ci]
            adv_q = 0.0
            visc_f = 0.0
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
            visc_acc = visc_f * inv_dx / rho_c
            vel_pred.append(qc + dt * (-adv_q + visc_acc))

        cz_m_vel = (cm[2][7], cm[2][8], cm[2][9])
        u_out, v_out, w_out = apply_vel_bc_py(vel_pred, chi, bc, x, z, cz_m_vel, cfg)
        out.append((alpha, nu_new, chi, bc, x, y, z, u_out, v_out, w_out, p_rgh, p_prev, rhs))
    return out


def oracle_sk3_prgh_rhs_init(grid, dims, cfg):
    dt, dx = cfg[0], cfg[1]
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nbr_m = [shift3d_grid(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    nbr_p = [shift3d_grid(grid, dims, d) for d in axes]

    out = []
    for idx, c in enumerate(grid):
        alpha, nu_t, chi, bc, x, y, z, us, vs, ws, p_rgh, _, _ = c
        fl_dom = is_fluid_dom_of(bc)
        rho_c = rho_of(alpha)
        gz_c = gz_of(z)
        vel_c = (us, vs, ws)
        ub_c = hull_body_vel_py(x, z, cfg)

        div_uf = 0.0
        for ax in range(3):
            cm = nbr_m[ax][idx]
            cp = nbr_p[ax][idx]
            op_p = face_open_p(c, cp)
            op_m = face_open_p(cm, c)
            hap_p = face_hull_ap(c, cp)
            hap_m = face_hull_ap(cm, c)

            rho_p = rho_of(cp[0])
            rho_m = rho_of(cm[0])
            bp = (2.0 / (rho_c + rho_p)) * op_p
            bm = (2.0 / (rho_c + rho_m)) * op_m
            gzf_p = 0.5 * (gz_c + gz_of(cp[6]))
            gzf_m = 0.5 * (gz_of(cm[6]) + gz_c)

            ub_p = hull_body_vel_py(cp[4], cp[6], cfg)
            ub_m = hull_body_vel_py(cm[4], cm[6], cfg)
            ubf_e = 0.5 * (ub_c[ax] + ub_p[ax])
            ubf_w = 0.5 * (ub_m[ax] + ub_c[ax])

            uf_fl_e = 0.5 * (vel_c[ax] + cp[7 + ax]) * op_p + dt * bp * gzf_p * (rho_p - rho_c) / dx
            uf_fl_w = 0.5 * (cm[7 + ax] + vel_c[ax]) * op_m + dt * bm * gzf_m * (rho_c - rho_m) / dx

            uf_east = uf_fl_e + hap_p * ubf_e
            uf_west = uf_fl_w + hap_m * ubf_w
            div_uf += (uf_east - uf_west)

        rhs_new = (dx / dt) * div_uf * fl_dom
        _, _, _, _, prgh_wave = stokes_wave_py(x, z, cfg)
        p_sp1 = lerp_py(p_rgh, prgh_wave, sp_in_of(bc))
        p_sp2 = lerp_py(p_sp1, 0.0, sp_out_of(bc))
        p_clean = p_sp2 * fl_dom * (1.0 - chi)
        out.append((alpha, nu_t, chi, bc, x, y, z, us, vs, ws, p_clean, p_clean, rhs_new))
    return out


def oracle_sk4_prgh_poisson(grid, dims, cfg):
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
            cm = nbr_m[ax][idx]
            cp = nbr_p[ax][idx]
            op_p = face_open_p(c, cp)
            op_m = face_open_p(cm, c)
            bp = (2.0 / (rho_c + rho_of(cp[0]))) * op_p
            bm = (2.0 / (rho_c + rho_of(cm[0]))) * op_m
            b_tot += (bp + bm)
            p_weighted += bp * cp[10] + bm * cm[10]

        p_star = (p_weighted - rhs) / b_tot
        p_jac = lerp_py(p_rgh, p_star, omega_j)
        p_hb = p_jac + beta_hb * (p_jac - p_prev)

        _, _, _, _, prgh_wave = stokes_wave_py(x, z, cfg)
        p_sp1 = lerp_py(p_hb, prgh_wave, 0.5 * sp_in_of(bc))
        p_sp2 = lerp_py(p_sp1, 0.0, 0.5 * sp_out_of(bc))
        # Open-pore mask: zero pressure smoothly inside pure solid core (chi > 0.999) while keeping cut-cells active!
        pore_act = 1.0 if chi < 0.999 else 0.0
        p_next = p_sp2 * fl_dom * pore_act
        out.append((alpha, nu_t, chi, bc, x, y, z, us, vs, ws, p_next, p_rgh, rhs))
    return out


def oracle_sk5_vel_correct(grid, dims, cfg):
    dt, dx = cfg[0], cfg[1]
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nbr_m = [shift3d_grid(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    nbr_p = [shift3d_grid(grid, dims, d) for d in axes]

    out = []
    for idx, c in enumerate(grid):
        alpha, nu_t, chi, bc, x, y, z, us, vs, ws, p_rgh, p_prev, rhs = c
        fl_dom = is_fluid_dom_of(bc)
        rho_c = rho_of(alpha)
        gz_c = gz_of(z)
        vel_s = (us, vs, ws)
        cz_m = nbr_m[2][idx]
        cz_m_vel = (cz_m[7], cz_m[8], cz_m[9])

        vel_corr = []
        for ax in range(3):
            cm = nbr_m[ax][idx]
            cp = nbr_p[ax][idx]
            op_p = face_open_p(c, cp)
            op_m = face_open_p(cm, c)
            rho_p = rho_of(cp[0])
            rho_m = rho_of(cm[0])
            bp = (2.0 / (rho_c + rho_p)) * op_p
            bm = (2.0 / (rho_c + rho_m)) * op_m
            gzf_p = 0.5 * (gz_c + gz_of(cp[6]))
            gzf_m = 0.5 * (gz_of(cm[6]) + gz_c)
            gp_p = bp * ((cp[10] - p_rgh) - gzf_p * (rho_p - rho_c)) / dx
            gp_m = bm * ((p_rgh - cm[10]) - gzf_m * (rho_c - rho_m)) / dx
            wt = max(1.0, op_p + op_m)
            vc = clamp_py((vel_s[ax] - dt * (gp_p + gp_m) / wt) * fl_dom, -7.5, 7.5)
            vel_corr.append(vc)

        u_out, v_out, w_out = apply_vel_bc_py(vel_corr, chi, bc, x, z, cz_m_vel, cfg)
        out.append((alpha, nu_t, chi, bc, x, y, z, u_out, v_out, w_out, p_rgh, p_prev, rhs))
    return out


def oracle_sk6_forces_moments(grid, dims, cfg):
    """
    Wet-aperture-reconstructed Gauss-Green SDF cut-cell Force & Pitching-Moment Reducer:
      Returns: ((water_vol, mix_ke), ((fx_total, fz_total), (my_pitch, fz_buoy_only)))
    """
    dx = cfg[1]
    x_cg, z_cg = cfg[17], cfg[18]
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nbr_m = [shift3d_grid(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    nbr_p = [shift3d_grid(grid, dims, d) for d in axes]

    dv = dx * dx * dx
    half_area = 0.5 * dx * dx

    water_vol = 0.0
    mix_ke = 0.0
    fx_tot = 0.0
    fz_tot = 0.0
    my_tot = 0.0
    fz_buoy = 0.0

    for idx, c in enumerate(grid):
        alpha, nu_t, chi, bc, x, y, z, u, v, w, p_rgh, _, _ = c
        fl = is_fluid_dom_of(bc)
        pore = 1.0 - chi
        rho_c = rho_of(alpha)

        water_vol += fl * pore * alpha * dv
        mix_ke += fl * pore * 0.5 * rho_c * (u * u + v * v + w * w) * dv

        # Wet-fluid reconstruction of (alpha, p_rgh, u, w) across cell + 6 neighbors:
        cm = [nbr_m[ax][idx] for ax in range(3)]
        cp = [nbr_p[ax][idx] for ax in range(3)]

        w0 = fl * pore
        w_sum = w0 + 1e-6
        a_num = w0 * alpha
        p_num = w0 * p_rgh
        u_num = w0 * u
        w_vel_num = w0 * w
        for ax in range(3):
            wm = is_fluid_dom_of(cm[ax][3]) * (1.0 - cm[ax][2])
            wp = is_fluid_dom_of(cp[ax][3]) * (1.0 - cp[ax][2])
            w_sum += wm + wp
            a_num += wm * cm[ax][0] + wp * cp[ax][0]
            p_num += wm * cm[ax][10] + wp * cp[ax][10]
            u_num += wm * cm[ax][7] + wp * cp[ax][7]
            w_vel_num += wm * cm[ax][9] + wp * cp[ax][9]

        a_wet = a_num / w_sum
        p_rgh_wet = p_num / w_sum
        u_wet = u_num / w_sum
        w_wet = w_vel_num / w_sum

        rho_wet = rho_of(a_wet)
        mu_wet = mu_of(a_wet) + rho_wet * nu_t
        p_hydro = -rho_wet * GRAV * z
        p_tot = p_rgh_wet + p_hydro

        # Gauss-Green SDF cut-cell area vector dS = 0.5 * (chi_+ - chi_-) * dx^2 (only inside fluid domain):
        # Multiply neighbor chi by is_fluid_dom so tank floor/walls never masquerade as hull surface!
        ds_x = fl * (is_fluid_dom_of(cp[0][3]) * cp[0][2] - is_fluid_dom_of(cm[0][3]) * cm[0][2]) * half_area
        ds_y = fl * (is_fluid_dom_of(cp[1][3]) * cp[1][2] - is_fluid_dom_of(cm[1][3]) * cm[1][2]) * half_area
        ds_z = fl * (is_fluid_dom_of(cp[2][3]) * cp[2][2] - is_fluid_dom_of(cm[2][3]) * cm[2][2]) * half_area
        ds_mag = math.sqrt(ds_x * ds_x + ds_y * ds_y + ds_z * ds_z + 1e-24) - 1e-12
        ds_mag = math.sqrt(ds_x * ds_x + ds_y * ds_y + ds_z * ds_z)

        # Viscous shear force across cut-cell boundary layer (~ mu_wet * (u_wet - u_body) / dx * |dS|):
        ub = hull_body_vel_py(x, z, cfg)
        dfx_visc = mu_wet * ((u_wet - ub[0]) / dx) * ds_mag
        dfz_visc = mu_wet * ((w_wet - ub[2]) / dx) * ds_mag

        dfx = p_tot * ds_x + dfx_visc
        dfz = p_tot * ds_z + dfz_visc
        dmy = (z - z_cg) * dfx - (x - x_cg) * dfz

        fx_tot += dfx
        fz_tot += dfz
        my_tot += dmy
        fz_buoy += p_hydro * ds_z

    return jpair(
        jpair(water_vol, mix_ke),
        jpair(jpair(fx_tot, fz_tot), jpair(my_tot, fz_buoy)),
    )


def build_test_fixtures():
    rng = random.Random(20261213)
    dims = (6, 4, 5)
    nx, ny, nz = dims
    dx = 0.08
    cfg_a = (
        0.005, dx, 0.65, 1.0, 0.85, 0.45,        # Sim6
        0.035, 2.1, 4.54, 0.4, 0.40,             # Wave5
        0.36, 0.18, 0.12, 0.08, 0.15, 0.85 * dx, # Hull dims + chine + eps
        0.01, -0.01, 0.08, 0.0, -0.04, 0.12,     # Hull pose + vel
    )
    cfg_b = (
        0.004, dx, 0.0, 0.5, 0.80, 0.35,         # Zero forward speed moored wave case
        0.025, 2.6, 5.05, 1.1, 0.40,
        0.36, 0.18, 0.12, 0.08, 0.60, 0.85 * dx, # Flared chine blend = 0.60
        0.0, 0.005, -0.06, 0.0, 0.03, -0.08,
    )

    def make_grid(seed_offset, cfg):
        r = random.Random(100 + seed_offset)
        g = []
        for ix in range(nx):
            x = (ix - 0.5 * (nx - 1)) * dx
            if ix == 0:
                bc_x = 0.65      # upstream Stokes wave-maker zone
            elif ix == nx - 1:
                bc_x = -0.55     # downstream absorbing beach
            else:
                bc_x = 0.0
            for iy in range(ny):
                y = (iy - 0.5 * (ny - 1)) * dx
                for iz in range(nz):
                    z = -0.20 + (iz + 0.5) * dx
                    if iz == 0:
                        bc = -1.25  # tank floor
                    elif iz == nz - 1:
                        bc = -2.0   # open atmosphere
                    else:
                        bc = bc_x
                    fl = is_fluid_dom_of(bc)
                    a0 = clamp_py(0.5 - z / dx + 0.12 * r.uniform(-1, 1), 0.0, 1.0) * fl
                    nut0 = (1e-4 + 3e-4 * r.random()) * fl
                    chi0 = hull_sdf_chi_py(x, y, z, cfg) * fl
                    u0 = (cfg[2] + 0.15 * r.uniform(-1, 1)) * fl
                    v0 = 0.08 * r.uniform(-1, 1) * fl
                    w0 = 0.10 * r.uniform(-1, 1) * fl
                    pr0 = 25.0 * r.uniform(-1, 1) * fl * (1.0 - chi0)
                    pp0 = 20.0 * r.uniform(-1, 1) * fl * (1.0 - chi0)
                    rhs0 = 5.0 * r.uniform(-1, 1) * fl
                    g.append((a0, nut0, chi0, bc, x, y, z, u0, v0, w0, pr0, pp0, rhs0))
        return g

    g_a = make_grid(1, cfg_a)
    g_b = make_grid(2, cfg_b)

    # For sk0 test, perturb initial chi to 0.0 to verify sk0 computes exact SDF chi from scratch:
    g_a_nochi = [(c[0], c[1], 0.0, *c[3:]) for c in g_a]
    g_b_nochi = [(c[0], c[1], 0.0, *c[3:]) for c in g_b]

    g_a_1a = oracle_sk1a_cicsam_limiters(g_a, dims, cfg_a)
    g_b_1a = oracle_sk1a_cicsam_limiters(g_b, dims, cfg_b)

    g_a_3 = oracle_sk3_prgh_rhs_init(g_a, dims, cfg_a)
    g_b_3 = oracle_sk3_prgh_rhs_init(g_b, dims, cfg_b)

    def wrap_tests(fn, ga_in, gb_in, out_is_grid=True):
        oa = fn(ga_in, dims, cfg_a)
        ob = fn(gb_in, dims, cfg_b)
        return [
            {
                "in": [[j_cell(c) for c in ga_in], j_dims(dims), j_cfg(cfg_a)],
                "out": [j_cell(c) for c in oa] if out_is_grid else oa,
            },
            {
                "in": [[j_cell(c) for c in gb_in], j_dims(dims), j_cfg(cfg_b)],
                "out": [j_cell(c) for c in ob] if out_is_grid else ob,
            },
        ]

    problems = [
        {"id": "sk0_sdf_hull", "tests": wrap_tests(oracle_sk0_sdf_hull, g_a_nochi, g_b_nochi)},
        {"id": "sk1a_cicsam_limiters", "tests": wrap_tests(oracle_sk1a_cicsam_limiters, g_a, g_b)},
        {"id": "sk1b_cicsam_advance", "tests": wrap_tests(oracle_sk1b_cicsam_advance, g_a_1a, g_b_1a)},
        {"id": "sk2_mom_sa_predict", "tests": wrap_tests(oracle_sk2_mom_sa_predict, g_a, g_b)},
        {"id": "sk3_prgh_rhs_init", "tests": wrap_tests(oracle_sk3_prgh_rhs_init, g_a, g_b)},
        {"id": "sk4_prgh_poisson", "tests": wrap_tests(oracle_sk4_prgh_poisson, g_a_3, g_b_3)},
        {"id": "sk5_vel_correct", "tests": wrap_tests(oracle_sk5_vel_correct, g_a_3, g_b_3)},
        {"id": "sk6_forces_moments", "tests": wrap_tests(oracle_sk6_forces_moments, g_a, g_b, out_is_grid=False)},
    ]
    return problems


if __name__ == "__main__":
    import sys
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lam_seakeeping"
    )
    os.makedirs(out_dir, exist_ok=True)
    probs = build_test_fixtures()
    out_path = os.path.join(out_dir, "problems.json")
    with open(out_path, "w") as f:
        json.dump(probs, f, indent=2)
    print(f"Wrote {len(probs)} milestone problems to {out_path}")
