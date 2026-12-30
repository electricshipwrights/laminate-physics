#!/usr/bin/env python3
"""
Exact 64-bit Python reference oracles for the rectilinear stretched-grid (`dx(i), dy(j), dz(k)`)
kernels in `lam_interfoam` (`if0..if6_sdf_stretched_*`) and `lam_seakeeping` (`sk0..sk6_stretched_*`).

Imported by `scripts/gen_lam_interfoam.py` and `scripts/gen_lam_seakeeping.py` to generate
golden verification fixtures in `lam_interfoam/problems.json` and `lam_seakeeping/problems.json`.
"""
from __future__ import annotations

import math
import numpy as np


# ============================================================================
# Shared Stretched-Grid Metric & VOF Helpers
# ============================================================================

def clamp_py(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


def lerp_py(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def rho_of(a: float) -> float:
    ac = clamp_py(a, 0.0, 1.0)
    return 1.2 + (1000.0 - 1.2) * ac


def mu_of(a: float) -> float:
    ac = clamp_py(a, 0.0, 1.0)
    return 1.8e-5 + (1.0e-3 - 1.8e-5) * ac


def harm_mean_py(a: float, b: float) -> float:
    return (2.0 * a * b) / max(a + b, 1.0e-12)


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


def cut_face_dist(d_l: float, d_r: float) -> float:
    return 0.5 * (d_l + d_r)


def cut_face_interp(q_l: float, q_r: float, d_l: float, d_r: float) -> float:
    return (d_r * q_l + d_l * q_r) / max(d_l + d_r, 1.0e-12)


def cut_cell_vol(dxyz) -> float:
    return dxyz[0] * dxyz[1] * dxyz[2]


def cut_face_area(dxyz, ax: int) -> float:
    if ax == 0:
        return dxyz[1] * dxyz[2]
    if ax == 1:
        return dxyz[0] * dxyz[2]
    return dxyz[0] * dxyz[1]


def cut_face_geom_factor(area_f: float, dist_f: float, dx_ref: float) -> float:
    return area_f / max(dist_f * dx_ref, 1.0e-18)


def cut_wall_normal_width(n_hat, dxyz) -> float:
    return abs(n_hat[0]) * dxyz[0] + abs(n_hat[1]) * dxyz[1] + abs(n_hat[2]) * dxyz[2]


def cut_wall_d_wall(n_hat, dxyz) -> float:
    return max(math.sqrt((n_hat[0] * dxyz[0]) ** 2 + (n_hat[1] * dxyz[1]) ** 2 + (n_hat[2] * dxyz[2]) ** 2), min(dxyz))


def vof_adaptive_subcycles_py(max_co: float) -> int:
    if max_co <= 0.33:
        return 2
    return int(math.floor(clamp_py(max_co / 0.16 + 0.99999, 3.0, 16.0)))


def vof_air_stab_nu_py(alpha: float, vel_c, dx: float) -> float:
    if alpha < 0.25:
        u_mag = math.sqrt(vel_c[0] ** 2 + vel_c[1] ** 2 + vel_c[2] ** 2 + 1.0e-12)
        w_spd = clamp_py((u_mag - 3.5) * 0.4, 0.0, 1.0)
        w_air = clamp_py((0.25 - alpha) * 4.0, 0.0, 1.0) ** 2
        return w_air * w_spd * 0.04 * dx * u_mag
    return 0.0


def _pair_det2_py(a, b) -> float:
    cx = a[1] * b[2] - a[2] * b[1]
    cy = a[2] * b[0] - a[0] * b[2]
    cz = a[0] * b[1] - a[1] * b[0]
    return cx * cx + cy * cy + cz * cz


def vreman_ratio_py(du_d) -> float:
    a0 = math.sqrt(sum(du_d[ax][ci] ** 2 for ax in range(3) for ci in range(3)) + 1.0e-24)
    inv_a0 = 1.0 / a0
    r = [[du_d[0][ci] * inv_a0, du_d[1][ci] * inv_a0, du_d[2][ci] * inv_a0] for ci in range(3)]
    bb = max(0.0, _pair_det2_py(r[0], r[1]) + _pair_det2_py(r[0], r[2]) + _pair_det2_py(r[1], r[2]))
    return 0.036 * a0 * math.sqrt(bb + 1.0e-24)


def vreman_aniso_nu_sgs_py(du_d, d_c, c_vreman: float = 0.036) -> float:
    a0 = math.sqrt(sum(du_d[ax][ci] ** 2 for ax in range(3) for ci in range(3)) + 1.0e-24)
    inv_a0 = 1.0 / a0
    m = [[du_d[ax][ci] * (d_c[ax] * inv_a0) for ci in range(3)] for ax in range(3)]
    bb = max(0.0, _pair_det2_py(m[0], m[1]) + _pair_det2_py(m[0], m[2]) + _pair_det2_py(m[1], m[2]))
    return c_vreman * a0 * math.sqrt(bb + 1.0e-24)


def projected_stretched_face_flux_full_py(a_l, a_r, v_l, v_r, p_l, p_r, gz_l, gz_r, d_l, d_r, area_f, open_vof, dt, dx_ref):
    d_sum = max(d_l + d_r, 1.0e-12)
    dist_f = 0.5 * d_sum
    rho_l = rho_of(a_l)
    rho_r = rho_of(a_r)
    beta_f = 2.0 / (rho_l + rho_r)
    gz_f = (d_r * gz_l + d_l * gz_r) / d_sum
    u_f = (d_r * v_l + d_l * v_r) / d_sum
    dp_bf = (p_r - p_l) - gz_f * (rho_r - rho_l)
    u_proj = (u_f - (dt / dist_f) * beta_f * dp_bf) * open_vof
    dx_ref3 = max(dx_ref ** 3, 1.0e-18)
    return (dt * area_f / dx_ref3) * u_proj


def cicsam_stretched_mules_div_py(alpha, dxyz_list, vol_cell, vol_eff, opq_axes, dims, w_cic, inv_n, body_cut=None):
    import plic_vof_oracle as pvo
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    n = len(alpha)
    a_m1 = [shift3d_grid(alpha, dims, (-d[0], -d[1], -d[2])) for d in axes]
    a_p1 = [shift3d_grid(alpha, dims, d) for d in axes]
    a_p2 = [shift3d_grid(alpha, dims, (2 * d[0], 2 * d[1], 2 * d[2])) for d in axes]
    d_m1 = [shift3d_grid(dxyz_list, dims, (-d[0], -d[1], -d[2])) for d in axes]
    d_p1 = [shift3d_grid(dxyz_list, dims, d) for d in axes]
    v_p1 = [shift3d_grid(vol_cell, dims, d) for d in axes]
    opq_w = [shift3d_grid(opq_axes[ax], dims, (-d[0], -d[1], -d[2])) for ax, d in enumerate(axes)]
    opq_ee = [shift3d_grid(opq_axes[ax], dims, d) for ax, d in enumerate(axes)]

    gsq = []
    for i in range(n):
        ac = alpha[i]
        dc = dxyz_list[i]
        s = 0.0
        for ax in range(3):
            d_span = max(0.5 * (d_m1[ax][i][ax] + d_p1[ax][i][ax]) + dc[ax], 1.0e-12)
            a_p = lerp_py(ac, a_p1[ax][i], opq_axes[ax][i][0])
            a_m = lerp_py(ac, a_m1[ax][i], opq_w[ax][i][0])
            g = (a_p - a_m) / d_span
            s += g * g
        gsq.append(s)
    gsq_p1 = [shift3d_grid(gsq, dims, d) for d in axes]

    ef_axes = []
    q_eff_e = []
    for ax in range(3):
        ef = []
        qe_ax = []
        for i in range(n):
            a_l = alpha[i]
            a_ll = lerp_py(a_l, a_m1[ax][i], opq_w[ax][i][0])
            a_r = a_p1[ax][i]
            a_rr = lerp_py(a_r, a_p2[ax][i], opq_ee[ax][i][0])
            q_sub = opq_axes[ax][i][1] * inv_n
            dist_f = 0.5 * (dxyz_list[i][ax] + d_p1[ax][i][ax])
            pos = q_sub >= 0.0
            don = a_l if pos else a_r
            acc = a_r if pos else a_l
            upr = a_ll if pos else a_rr
            vol_don = max(vol_cell[i] if pos else v_p1[ax][i], 1.0e-12)
            phi_co = clamp_py(q_sub / vol_don, -0.165, 0.165)
            qe_ax.append(phi_co * vol_don)
            f_upw = phi_co * don
            c = min(abs(phi_co), 1.0)
            omc = 1.0 - c
            pc = c * omc
            d_up = don - upr
            d_dn = acc - don
            da_phys_sq = ((a_r - a_l) / max(dist_f, 1.0e-12)) ** 2
            g3d = max(da_phys_sq, 0.5 * (gsq[i] + gsq_p1[ax][i]))
            gam = min(1.0, (1.5 * da_phys_sq) / (g3d + 1.0e-8))
            s_up = 1.0 if d_up >= 0.0 else -1.0
            s_ph = 1.0 if pos else -1.0
            u_v = s_up * d_up
            d_v = max(0.0, s_up * d_dn)
            m_vl = (pc * u_v * d_v) / (u_v + d_v + 1.0e-6)
            chi_c = min(c * d_v, omc * u_v)
            cuq = min(chi_c, pc * (u_v + 3.0 * d_v) * 0.125)
            m_cic = lerp_py(cuq, chi_c, gam)
            a_anti = (s_ph * s_up) * lerp_py(m_vl, m_cic, w_cic)
            ef.append((f_upw * vol_don, a_anti * vol_don))
        ef_axes.append(ef)
        q_eff_e.append(qe_ax)

    wf_axes = [shift3d_grid(ef_axes[ax], dims, (-d[0], -d[1], -d[2])) for ax, d in enumerate(axes)]
    if body_cut is not None:
        dm_dyn = pvo.plic_dynamic_dil_mask(alpha, body_cut, opq_axes[0], opq_axes[1], opq_axes[2], dims)
        q_eff_w = [shift3d_grid(q_eff_e[ax], dims, (-d[0], -d[1], -d[2])) for ax, d in enumerate(axes)]
        div_q = [dm_dyn[i] * sum(q_eff_e[ax][i] - q_eff_w[ax][i] for ax in range(3)) for i in range(n)]
    else:
        div_q = [0.0] * n
    r_lims = []
    for i in range(n):
        div_upw = p_in = p_out = 0.0
        for ax in range(3):
            ue, ae = ef_axes[ax][i]
            uw, aw = wf_axes[ax][i]
            div_upw += ue - uw
            p_in += max(-ae, 0.0) + max(aw, 0.0)
            p_out += max(ae, 0.0) + max(-aw, 0.0)
        vf = max(vol_eff[i], 1.0e-12)
        a_low = alpha[i] - (div_upw - alpha[i] * div_q[i]) / vf
        r_p = min(1.0, max(0.0, (1.0 - a_low) * vf) / (p_in + 1.0e-12))
        r_m = min(1.0, max(0.0, a_low * vf) / (p_out + 1.0e-12))
        r_lims.append((r_p, r_m))

    r_p1 = [shift3d_grid(r_lims, dims, d) for d in axes]
    ft_axes = []
    for ax in range(3):
        ft = []
        for i in range(n):
            ue, ae = ef_axes[ax][i]
            rl, rr = r_lims[i], r_p1[ax][i]
            lim = min(rl[1], rr[0]) if ae >= 0.0 else min(rl[0], rr[1])
            ft.append(ue + ae * lim)
        ft_axes.append(ft)
    ft_w = [shift3d_grid(ft_axes[ax], dims, (-d[0], -d[1], -d[2])) for ax, d in enumerate(axes)]
    return [sum(ft_axes[ax][i] - ft_w[ax][i] for ax in range(3)) - alpha[i] * div_q[i] for i in range(n)]


# ============================================================================
# `lam_interfoam` Stretched-Grid Oracles (`IfSdfSCell = (IfSdfCell, dxyz)`)
# ============================================================================

def _gcibm_axis_grad_stretched_py(phi_c, phi_m, phi_p, dist_m, dist_p, bad_m, bad_p):
    if not bad_m and not bad_p:
        num, den = phi_p - phi_m, dist_m + dist_p
    elif bad_m and not bad_p:
        num, den = phi_p - phi_c, dist_p
    elif not bad_m and bad_p:
        num, den = phi_c - phi_m, dist_m
    else:
        num, den = phi_p - phi_m, dist_m + dist_p
    return num / max(den, 1.0e-12)


def _gcibm_fluid_normal_stretched_py(phi_c, pm, pp, dm, dp, bm, bp):
    gx = _gcibm_axis_grad_stretched_py(phi_c, pm[0], pp[0], dm[0], dp[0], bm[0], bp[0])
    gy = _gcibm_axis_grad_stretched_py(phi_c, pm[1], pp[1], dm[1], dp[1], bm[1], bp[1])
    gz = _gcibm_axis_grad_stretched_py(phi_c, pm[2], pp[2], dm[2], dp[2], bm[2], bp[2])
    inv = 1.0 / math.sqrt(gx * gx + gy * gy + gz * gz + 1.0e-12)
    return [gx * inv, gy * inv, gz * inv]


def _gcibm_ghost_mirror_stretched_py(phi_c, dm, dp, rx, ry, rz, n_hat, d_ip_min_frac):
    sx = rx * (0.5 * (dp[0] + dm[0]) + 0.5 * (dp[0] - dm[0]) * rx)
    sy = ry * (0.5 * (dp[1] + dm[1]) + 0.5 * (dp[1] - dm[1]) * ry)
    sz = rz * (0.5 * (dp[2] + dm[2]) + 0.5 * (dp[2] - dm[2]) * rz)
    step_len = math.sqrt(sx * sx + sy * sy + sz * sz + 1.0e-24)
    d_g = min(phi_c + sx * n_hat[0] + sy * n_hat[1] + sz * n_hat[2], -0.02 * step_len)
    d_ip = max(max(max(-d_g, phi_c), d_ip_min_frac * step_len), 1.0e-12)
    shift = d_ip - d_g
    dx_ip = sx + shift * n_hat[0]
    dy_ip = sy + shift * n_hat[1]
    dz_ip = sz + shift * n_hat[2]
    ox = clamp_py(dx_ip / max(dp[0] if dx_ip >= 0.0 else dm[0], 1.0e-12), -1.0, 1.0)
    oy = clamp_py(dy_ip / max(dp[1] if dy_ip >= 0.0 else dm[1], 1.0e-12), -1.0, 1.0)
    oz = clamp_py(dz_ip / max(dp[2] if dz_ip >= 0.0 else dm[2], 1.0e-12), -1.0, 1.0)
    return [ox, oy, oz], d_g / d_ip, d_ip


def _if_sdf_stretched_gcibm_prep_py(sgrid, dims, idx, sc, scm1, scp1, phi2_m, phi2_p, need_probe, helpers):
    c, d_c = sc[0], sc[1]
    cm1 = [s[0] for s in scm1]
    cp1 = [s[0] for s in scp1]
    sdf_is_fluid = helpers["sdf_is_fluid_py"]
    sdf_is_cut = helpers["sdf_face_is_body_cut_py"]
    interp8 = helpers["if_sdf_interp_fluid8_py"]
    ghost_vel = helpers["gcibm_ghost_vel_py"]

    cut_m = [sdf_is_cut(cm1[ax], cm1[ax][12 + ax]) for ax in range(3)]
    cut_p = [sdf_is_cut(cp1[ax], c[12 + ax]) for ax in range(3)]
    any_cut = any(cut_m) or any(cut_p)
    u_m = [list(cm1[ax][6:9]) for ax in range(3)]
    u_p = [list(cp1[ax][6:9]) for ax in range(3)]
    if (not any_cut) or (not sdf_is_fluid(c)):
        return [0.0, 0.0, 0.0], 0.0, u_m, u_p, ([0.0, 0.0, 0.0], False)

    phi_c = c[4]
    pm = [cm1[ax][4] for ax in range(3)]
    pp = [cp1[ax][4] for ax in range(3)]
    dm = [max(cut_face_dist(scm1[ax][1][ax], d_c[ax]), 1.0e-12) for ax in range(3)]
    dp = [max(cut_face_dist(d_c[ax], scp1[ax][1][ax]), 1.0e-12) for ax in range(3)]
    bm = [cut_m[ax] and (pm[ax] > 0.0 or phi2_m[ax] > 0.0) for ax in range(3)]
    bp = [cut_p[ax] and (pp[ax] > 0.0 or phi2_p[ax] > 0.0) for ax in range(3)]
    n_hat = _gcibm_fluid_normal_stretched_py(phi_c, pm, pp, dm, dp, bm, bp)
    cx = (1.0 if cut_m[0] else 0.0) + (1.0 if cut_p[0] else 0.0)
    cy = (1.0 if cut_m[1] else 0.0) + (1.0 if cut_p[1] else 0.0)
    cz = (1.0 if cut_m[2] else 0.0) + (1.0 if cut_p[2] else 0.0)
    d_area = cx * abs(n_hat[0]) * d_c[1] * d_c[2] + cy * abs(n_hat[1]) * d_c[0] * d_c[2] + cz * abs(n_hat[2]) * d_c[0] * d_c[1]

    plain_grid = [s[0] for s in sgrid]
    nu_mol_c = mu_of(c[0]) / rho_of(c[0])

    def _ghost(rx, ry, rz):
        off, alpha_n, d_ip = _gcibm_ghost_mirror_stretched_py(phi_c, dm, dp, rx, ry, rz, n_hat, 0.25)
        u_ip, _ = interp8(plain_grid, dims, idx, c, cm1, cp1, off)
        if need_probe:
            un = u_ip[0] * n_hat[0] + u_ip[1] * n_hat[1] + u_ip[2] * n_hat[2]
            ut_sq = (u_ip[0] - n_hat[0] * un) ** 2 + (u_ip[1] - n_hat[1] * un) ** 2 + (u_ip[2] - n_hat[2] * un) ** 2
            sf = helpers["spalding_slip_frac_py"](math.sqrt(ut_sq), d_ip, nu_mol_c)
        else:
            sf = 1.0
        return ghost_vel(u_ip, [0.0, 0.0, 0.0], n_hat, alpha_n, sf)

    u_m_eff = [
        _ghost(-1.0, 0.0, 0.0) if cut_m[0] else u_m[0],
        _ghost(0.0, -1.0, 0.0) if cut_m[1] else u_m[1],
        _ghost(0.0, 0.0, -1.0) if cut_m[2] else u_m[2],
    ]
    u_p_eff = [
        _ghost(1.0, 0.0, 0.0) if cut_p[0] else u_p[0],
        _ghost(0.0, 1.0, 0.0) if cut_p[1] else u_p[1],
        _ghost(0.0, 0.0, 1.0) if cut_p[2] else u_p[2],
    ]
    if need_probe and d_area > 0.0:
        d_norm = max(cut_wall_normal_width(n_hat, d_c), min(d_c))
        off_p = [
            clamp_py((n_hat[ax] * d_norm) / (dp[ax] if n_hat[ax] * d_norm >= 0.0 else dm[ax]), -1.0, 1.0)
            for ax in range(3)
        ]
        probe = interp8(plain_grid, dims, idx, c, cm1, cp1, off_p)
    else:
        probe = ([0.0, 0.0, 0.0], False)
    return n_hat, d_area, u_m_eff, u_p_eff, probe


def _if_sdf_stretched_mom_axes_py(sc, u_inf, scm1, scp1, scm2, scp2, u_m_eff, u_p_eff, rho_c, nu_mol, mu_c, dt, w_quick, helpers, zero_wall_slope=False):
    c, d_c = sc[0], sc[1]
    vel_c = list(c[6:9])
    sdf_open_bin = helpers["sdf_face_open_bin_py"]
    sdf_is_cut = helpers["sdf_face_is_body_cut_py"]
    adv_face = helpers["if_sdf_adv_face_py"]
    not_solid = helpers["not_solid_of"]
    spalding_wall = helpers["spalding_axis_wall_stress_py"]

    adv_tot = [0.0, 0.0, 0.0]
    vd_tot = [0.0, 0.0, 0.0]
    wf_tot = [0.0, 0.0, 0.0]
    diag_diff = 0.0

    for ax in range(3):
        cm1, cp1 = scm1[ax][0], scp1[ax][0]
        cm2, cp2 = scm2[ax][0], scp2[ax][0]
        d_m, d_ax, d_p = scm1[ax][1][ax], d_c[ax], scp1[ax][1][ax]
        dist_m = max(cut_face_dist(d_m, d_ax), 1.0e-12)
        dist_p = max(cut_face_dist(d_ax, d_p), 1.0e-12)
        inv_dc = 1.0 / max(d_ax, 1.0e-12)

        op_m1 = sdf_open_bin(cm1, cm1[12 + ax])
        op_p1 = sdf_open_bin(cp1, c[12 + ax])
        cut_m1 = sdf_is_cut(cm1, cm1[12 + ax])
        cut_p1 = sdf_is_cut(cp1, c[12 + ax])
        has_m = (op_m1 > 0.0) or cut_m1
        has_p = (op_p1 > 0.0) or cut_p1

        dq_w = [vel_c[j] - u_m_eff[ax][j] for j in range(3)]
        dq_e = [u_p_eff[ax][j] - vel_c[j] for j in range(3)]

        adv_w = [0.0, 0.0, 0.0]
        visc_w = [0.0, 0.0, 0.0]
        g_m = 0.0
        if op_m1 > 0.0:
            a_m = cm1[0]
            rho_m = rho_of(a_m)
            w_l = d_ax / max(d_m + d_ax, 1.0e-12)
            w_r = 1.0 - w_l
            den_w = max(rho_m * w_l + rho_c * w_r, 1.0e-12)
            uf_w = [(u_m_eff[ax][j] * (rho_m * w_l) + vel_c[j] * (rho_c * w_r)) / den_w for j in range(3)]
            u_wn = uf_w[ax]
            if u_wn != 0.0:
                op_m2 = sdf_open_bin(cm2, cm2[12 + ax])
                dup_pos = [u_m_eff[ax][j] - cm2[6 + j] for j in range(3)] if op_m2 > 0.0 else dq_w
                wall_neg = [0.0, 0.0, 0.0] if zero_wall_slope else [-dq_w[j] for j in range(3)]
                dup_neg = [-dq_e[j] for j in range(3)] if (has_p and ((not zero_wall_slope) or op_p1 > 0.0)) else wall_neg
                qw = [adv_face(u_m_eff[ax][j], vel_c[j], dup_pos[j], dup_neg[j], u_wn, dt / dist_m, w_quick) for j in range(3)]
                adv_w = [(vel_c[j] - qw[j]) * u_wn for j in range(3)]
            mu_m = mu_of(a_m) + rho_m * (cm1[1] + (0.0 if zero_wall_slope else vof_air_stab_nu_py(a_m, u_m_eff[ax], d_m)))
            g_m = harm_mean_py(mu_m, mu_c) / dist_m
            visc_w = [dq_w[j] * g_m for j in range(3)]

        adv_e = [0.0, 0.0, 0.0]
        visc_e = [0.0, 0.0, 0.0]
        g_p = 0.0
        if op_p1 > 0.0:
            a_p = cp1[0]
            rho_p = rho_of(a_p)
            w_l = d_p / max(d_ax + d_p, 1.0e-12)
            w_r = 1.0 - w_l
            den_e = max(rho_c * w_l + rho_p * w_r, 1.0e-12)
            uf_e = [(vel_c[j] * (rho_c * w_l) + u_p_eff[ax][j] * (rho_p * w_r)) / den_e for j in range(3)]
            u_en = uf_e[ax]
            if u_en != 0.0:
                op_p2 = sdf_open_bin(cp2, cp1[12 + ax])
                wall_pos = [0.0, 0.0, 0.0] if zero_wall_slope else dq_e
                dup_pos = dq_w if (has_m and ((not zero_wall_slope) or op_m1 > 0.0)) else wall_pos
                dup_neg = [u_p_eff[ax][j] - cp2[6 + j] for j in range(3)] if op_p2 > 0.0 else [-dq_e[j] for j in range(3)]
                qe = [adv_face(vel_c[j], u_p_eff[ax][j], dup_pos[j], dup_neg[j], u_en, dt / dist_p, w_quick) for j in range(3)]
                adv_e = [(qe[j] - vel_c[j]) * u_en for j in range(3)]
            mu_p = mu_of(a_p) + rho_p * (cp1[1] + (0.0 if zero_wall_slope else vof_air_stab_nu_py(a_p, u_p_eff[ax], d_p)))
            g_p = harm_mean_py(mu_c, mu_p) / dist_p
            visc_e = [dq_e[j] * g_p for j in range(3)]

        wall_f = [0.0, 0.0, 0.0]
        if (not has_p) or (not has_m):
            wm = 0.0 if has_m else (1.0 - not_solid(cm1[3]))
            wp = 0.0 if has_p else (1.0 - not_solid(cp1[3]))
            ws = spalding_wall([vel_c[0] - u_inf, vel_c[1], vel_c[2]], ax, rho_c, nu_mol, d_ax, wp + wm)
            wall_f = [ws[j] * inv_dc for j in range(3)]

        for j in range(3):
            adv_tot[j] += (adv_e[j] + adv_w[j]) * inv_dc
            vd_tot[j] += (visc_e[j] - visc_w[j]) * inv_dc
            wf_tot[j] += wall_f[j]
        diag_diff += (g_m + g_p) * inv_dc
    return adv_tot, vd_tot, wf_tot, diag_diff


def oracle_if0_sdf_stretched_two_level_geom(sgrid, pos_list, bk, pose, dims, eps_scale, helpers):
    cg, piv, quat, demi = pose
    rot_t = helpers["quat_to_rot_transpose"](quat)
    sample_brick = helpers["sample_two_level_brick_py"]
    smoothstep = helpers["sdf_smoothstep_chi_py"]
    is_fluid = helpers["is_fluid_of"]

    # Pass 1: cell-center phi
    phis = [sample_brick(bk, cg, piv, rot_t, demi, p)[0] for p in pos_list]

    # Pass 2: narrow-band anisotropic 5x5 east-face open-area sampling
    rx = [rot_t[0][0], rot_t[1][0], rot_t[2][0]]
    ry = [rot_t[0][1], rot_t[1][1], rot_t[2][1]]
    rz = [rot_t[0][2], rot_t[1][2], rot_t[2][2]]
    open_sums = []
    fc_mins = []
    for (c, d_c), p_w, phi_c in zip(sgrid, pos_list, phis):
        d_max = max(d_c)
        band_out = 1.65 * d_max
        if phi_c >= band_out:
            open_sums.append((25.0, 25.0, 25.0))
            fc_mins.append((phi_c, phi_c, phi_c))
            continue
        if phi_c <= -band_out:
            open_sums.append((0.0, 0.0, 0.0))
            fc_mins.append((phi_c, phi_c, phi_c))
            continue
        dp_w = (p_w[0] - cg[0], p_w[1] - cg[1], p_w[2] - cg[2])
        b_center = [
            piv[r] + rot_t[r][0] * dp_w[0] + rot_t[r][1] * dp_w[1] + rot_t[r][2] * dp_w[2]
            for r in range(3)
        ]
        steps = [
            [rx[r] * d_c[0] for r in range(3)],
            [ry[r] * d_c[1] for r in range(3)],
            [rz[r] * d_c[2] for r in range(3)],
        ]
        t_pairs = [(1, 2), (0, 2), (0, 1)]
        os_vec = [0.0, 0.0, 0.0]
        fc_vec = [0.0, 0.0, 0.0]
        for ax in range(3):
            t1, t2 = t_pairs[ax]
            d_face = max(min(d_c[t1], d_c[t2]), 1.0e-6)
            inv_d5 = 5.0 / d_face
            face_band = 1.15 * d_max
            b_fc = [b_center[r] + 0.5 * steps[ax][r] for r in range(3)]
            p_fc = sample_brick(bk, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)), demi, tuple(b_fc))[0]
            fc_vec[ax] = p_fc
            if p_fc >= face_band:
                os_vec[ax] = 25.0
            elif p_fc <= -face_band:
                os_vec[ax] = 0.0
            else:
                s_acc = 0.0
                for iu in range(5):
                    su = (iu - 2) * 0.2
                    for iv in range(5):
                        sv = (iv - 2) * 0.2
                        b_raw = (
                            b_fc[0] + su * steps[t1][0] + sv * steps[t2][0],
                            b_fc[1] + su * steps[t1][1] + sv * steps[t2][1],
                            b_fc[2] + su * steps[t1][2] + sv * steps[t2][2],
                        )
                        ph = sample_brick(bk, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)), demi, b_raw)[0]
                        s_acc += clamp_py(0.5 + ph * inv_d5, 0.0, 1.0)
                os_vec[ax] = s_acc
        open_sums.append(tuple(os_vec))
        fc_mins.append(tuple(fc_vec))

    # Pass 3: thin-wall sealing + chi
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    pm1 = [shift3d_grid(phis, dims, (-d[0], -d[1], -d[2])) for d in axes]
    pp1 = [shift3d_grid(phis, dims, d) for d in axes]
    pp2 = [shift3d_grid(phis, dims, (2 * d[0], 2 * d[1], 2 * d[2])) for d in axes]

    def _axis_open(raw_op, fc_m, p_ll, p_l, p_r, p_rr, eps_tie):
        thin_between = (p_l > 0.0) and (p_r > 0.0) and (fc_m <= 0.0)
        thin_at_l = (p_l <= 0.0) and (p_ll > 0.0) and (p_r > 0.0) and (p_r <= p_l * 0.0 + p_ll + eps_tie)
        thin_at_r = (p_r <= 0.0) and (p_l > 0.0) and (p_rr > 0.0) and (p_l <= p_rr + eps_tie)
        return 0.0 if (thin_between or thin_at_l or thin_at_r) else raw_op

    out = []
    for i, ((c, d_c), os_v, fc_v, phi_c) in enumerate(zip(sgrid, open_sums, fc_mins, phis)):
        d_min = max(min(d_c), 1.0e-6)
        eps_tie = 1.0e-4 * d_min
        ox = _axis_open(os_v[0] * 0.04, fc_v[0], pm1[0][i], phi_c, pp1[0][i], pp2[0][i], eps_tie)
        oy = _axis_open(os_v[1] * 0.04, fc_v[1], pm1[1][i], phi_c, pp1[1][i], pp2[1][i], eps_tie)
        oz = _axis_open(os_v[2] * 0.04, fc_v[2], pm1[2][i], phi_c, pp1[2][i], pp2[2][i], eps_tie)
        chi = smoothstep(phi_c, eps_scale * d_min) * is_fluid(c[3])
        c_new = (*c[:4], phi_c, chi, *c[6:12], ox, oy, oz)
        out.append((c_new, d_c))
    return out


def oracle_if0_sdf_stretched_two_level_craft_geom(sgrid, pos_list, bk, pose, foils, dims, eps_scale, helpers):
    cg, piv, quat, demi = pose
    eval_craft = helpers["eval_two_level_craft_py"]
    smoothstep = helpers["sdf_smoothstep_chi_py"]
    is_fluid = helpers["is_fluid_of"]

    def phi_world(pt):
        return eval_craft(bk, cg, piv, quat, demi, foils, pt, use_obb_skip=True)[0]

    phis = [phi_world(p) for p in pos_list]
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    d_list = [sc[1] for sc in sgrid]
    dp_axes = [shift3d_grid(d_list, dims, d) for d in axes]
    t_pairs = [(1, 2), (0, 2), (0, 1)]

    open_sums = []
    fc_mins = []
    for i, ((_, d_c), p_w) in enumerate(zip(sgrid, pos_list)):
        os_vec = [0.0, 0.0, 0.0]
        fc_vec = [0.0, 0.0, 0.0]
        for ax in range(3):
            t1, t2 = t_pairs[ax]
            d_n = d_c[ax]
            d_np = dp_axes[ax][i][ax]
            d_face = max(min(d_c[t1], d_c[t2]), 1.0e-6)
            inv_d5 = 5.0 / d_face
            p_fc = list(p_w)
            p_fc[ax] += 0.5 * d_n
            s_acc = 0.0
            for iu in range(5):
                su = (iu - 2) * 0.2
                for iv in range(5):
                    sv = (iv - 2) * 0.2
                    p_s = list(p_fc)
                    p_s[t1] += su * d_c[t1]
                    p_s[t2] += sv * d_c[t2]
                    s_acc += clamp_py(0.5 + phi_world(tuple(p_s)) * inv_d5, 0.0, 1.0)
            os_vec[ax] = s_acc
            fc_m = float("inf")
            for seg_shift in (-d_n / 3.0, -d_n / 6.0, 0.0, d_np / 6.0, d_np / 3.0):
                p_seg = list(p_fc)
                p_seg[ax] += seg_shift
                fc_m = min(fc_m, phi_world(tuple(p_seg)))
            fc_vec[ax] = fc_m
        open_sums.append(tuple(os_vec))
        fc_mins.append(tuple(fc_vec))

    pm1 = [shift3d_grid(phis, dims, (-d[0], -d[1], -d[2])) for d in axes]
    pp1 = [shift3d_grid(phis, dims, d) for d in axes]
    pp2 = [shift3d_grid(phis, dims, (2 * d[0], 2 * d[1], 2 * d[2])) for d in axes]

    def _axis_open(raw_op, fc_m, p_ll, p_l, p_r, p_rr, eps_tie):
        thin_between = (p_l > 0.0) and (p_r > 0.0) and (fc_m <= 0.0)
        thin_at_l = (p_l <= 0.0) and (p_ll > 0.0) and (p_r > 0.0) and (p_r <= p_ll + eps_tie)
        thin_at_r = (p_r <= 0.0) and (p_l > 0.0) and (p_rr > 0.0) and (p_l <= p_rr + eps_tie)
        return 0.0 if (thin_between or thin_at_l or thin_at_r) else raw_op

    out = []
    for i, ((c, d_c), os_v, fc_v, phi_c) in enumerate(zip(sgrid, open_sums, fc_mins, phis)):
        d_min = max(min(d_c), 1.0e-6)
        eps_tie = 1.0e-4 * d_min
        ox = _axis_open(os_v[0] * 0.04, fc_v[0], pm1[0][i], phi_c, pp1[0][i], pp2[0][i], eps_tie)
        oy = _axis_open(os_v[1] * 0.04, fc_v[1], pm1[1][i], phi_c, pp1[1][i], pp2[1][i], eps_tie)
        oz = _axis_open(os_v[2] * 0.04, fc_v[2], pm1[2][i], phi_c, pp1[2][i], pp2[2][i], eps_tie)
        chi = smoothstep(phi_c, eps_scale * d_min) * is_fluid(c[3])
        c_new = (*c[:4], phi_c, chi, *c[6:12], ox, oy, oz)
        out.append((c_new, d_c))
    return out


def oracle_if2_sdf_stretched_mom_sa_predict(sgrid, dims, cfg, helpers):
    dt, _, u_inf, _, _, _ = cfg
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nm1 = [shift3d_grid(sgrid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    np1 = [shift3d_grid(sgrid, dims, d) for d in axes]
    nm2 = [shift3d_grid(sgrid, dims, (-2 * d[0], -2 * d[1], -2 * d[2])) for d in axes]
    np2 = [shift3d_grid(sgrid, dims, (2 * d[0], 2 * d[1], 2 * d[2])) for d in axes]
    sdf_open_bin = helpers["sdf_face_open_bin_py"]
    sdf_is_cut = helpers["sdf_face_is_body_cut_py"]
    spalding_probe = helpers["if_sdf_spalding_from_probe_py"]

    out = []
    for idx, sc in enumerate(sgrid):
        c, d_c = sc
        alpha, nu_t, gz, bc, phi, chi = c[:6]
        scm1 = [nm1[ax][idx] for ax in range(3)]
        scp1 = [np1[ax][idx] for ax in range(3)]
        scm2 = [nm2[ax][idx] for ax in range(3)]
        scp2 = [np2[ax][idx] for ax in range(3)]
        if bc <= -0.5:
            vel_out = scm1[2][0][6:9] if bc < -1.75 else (0.0, 0.0, 0.0)
            out.append(((alpha, 0.0, gz, bc, phi, chi, *vel_out, *c[9:15]), d_c))
            continue
        if phi <= 0.0:
            out.append(((alpha, 0.0, gz, bc, phi, chi, 0.0, 0.0, 0.0, *c[9:15]), d_c))
            continue

        d_min = max(min(d_c), 1.0e-6)
        d_vol2 = (d_c[0] * d_c[1] + d_c[1] * d_c[2] + d_c[2] * d_c[0]) / 3.0
        vel_c = list(c[6:9])
        rho_c = rho_of(alpha)
        mu_mol = mu_of(alpha)
        inv_rho_c = 1.0 / rho_c
        nu_mol = mu_mol * inv_rho_c
        nu_cap = max(0.0, 0.08 * (d_min * d_min) / dt - nu_mol)

        phi2_m = [scm2[ax][0][4] for ax in range(3)]
        phi2_p = [scp2[ax][0][4] for ax in range(3)]
        n_hat, d_area, u_m_eff, u_p_eff, u_ref = _if_sdf_stretched_gcibm_prep_py(
            sgrid, dims, idx, sc, scm1, scp1, phi2_m, phi2_p, True, helpers,
        )

        da_sq = trans_pos = trans_diag = d_alpha_dz = 0.0
        mu_eff_sa = mu_mol + rho_c * nu_t
        g_rows = []
        for ax in range(3):
            cm1, cp1 = scm1[ax][0], scp1[ax][0]
            op_m = sdf_open_bin(cm1, cm1[12 + ax])
            op_p = sdf_open_bin(cp1, c[12 + ax])
            cut_m = sdf_is_cut(cm1, cm1[12 + ax])
            cut_p = sdf_is_cut(cp1, c[12 + ax])
            dist_m = max(cut_face_dist(scm1[ax][1][ax], d_c[ax]), 1.0e-12)
            dist_p = max(cut_face_dist(d_c[ax], scp1[ax][1][ax]), 1.0e-12)
            inv_span = 1.0 / max(dist_m + dist_p, 1.0e-12)
            inv_dc = 1.0 / max(d_c[ax], 1.0e-12)
            a_m = lerp_py(alpha, cm1[0], op_m)
            a_p = lerp_py(alpha, cp1[0], op_p)
            da_d = (a_p - a_m) * inv_span
            da_sq += da_d * da_d
            if ax == 2:
                d_alpha_dz = da_d
            nu_m = lerp_py(nu_t, cm1[1], op_m)
            nu_p = lerp_py(nu_t, cp1[1], op_p)
            mu_eff_m = (mu_of(a_m) + rho_of(a_m) * nu_m) if op_m > 0.0 else mu_eff_sa
            mu_eff_p = (mu_of(a_p) + rho_of(a_p) * nu_p) if op_p > 0.0 else mu_eff_sa
            hm_p = (2.0 * mu_eff_sa * mu_eff_p) / (mu_eff_sa + mu_eff_p + 1.0e-12)
            hm_m = (2.0 * mu_eff_m * mu_eff_sa) / (mu_eff_m + mu_eff_sa + 1.0e-12)
            g_m = op_m * 1.5 * hm_m * (inv_dc * inv_rho_c / dist_m)
            g_p = op_p * 1.5 * hm_p * (inv_dc * inv_rho_c / dist_p)
            va = vel_c[ax]
            a_upw = a_m if va >= 0.0 else a_p
            w_adv_rho = min(rho_of(a_upw) * inv_rho_c, 1.0)
            a_rate = (op_m / dist_m if va >= 0.0 else op_p / dist_p) * (abs(va) * w_adv_rho)
            nu_upw = nu_m if va >= 0.0 else nu_p
            trans_pos += g_m * nu_m + g_p * nu_p + a_rate * nu_upw
            trans_diag += g_m + g_p + a_rate
            v_m = u_m_eff[ax] if (op_m > 0.0 or cut_m) else vel_c
            v_p = u_p_eff[ax] if (op_p > 0.0 or cut_p) else vel_c
            g_rows.append([(v_p[j] - v_m[j]) * inv_span for j in range(3)])

        w1 = (g_rows[1][0] - g_rows[0][1]) ** 2
        w2 = (g_rows[2][0] - g_rows[0][2]) ** 2
        w3 = (g_rows[2][1] - g_rows[1][2]) ** 2
        n2_buoy = (9.81 * 998.8 * inv_rho_c) * max(0.0, -d_alpha_dz)
        om2_eff = max(0.0, (w1 + w2 + w3) - n2_buoy / 0.85)
        om_mag = math.sqrt(om2_eff + 1.0e-12)
        fs_damp = 1.0 / (1.0 + 0.5 * d_vol2 * da_sq)
        co3d = (abs(vel_c[0]) / d_c[0] + abs(vel_c[1]) / d_c[1] + abs(vel_c[2]) / d_c[2]) * dt
        w_quick = (1.0 / (1.0 + 4.0 * d_vol2 * da_sq)) * clamp_py((0.65 - co3d) * 4.0, 0.0, 1.0)

        d_norm = max(cut_wall_normal_width(n_hat, d_c), d_min)
        u_tau, nu_tw, t_hat = spalding_probe(phi, u_ref, n_hat, d_area, d_norm, nu_mol)
        d_des2 = max(d_c) ** 2
        nu_p_c = max(0.0, nu_t)
        chi_sa = nu_p_c / max(nu_mol, 1.0e-12)
        ft2 = 1.2 * math.exp(-0.5 * min(chi_sa * chi_sa, 50.0))
        prod_rate = 0.1355 * (1.0 - ft2) * om_mag * fs_damp
        dest_rate = ((3.2391 / (0.65 * 0.65)) / max(d_des2, 1.0e-12)) * nu_p_c
        nu_raw = (nu_p_c + dt * (max(0.0, prod_rate) * nu_p_c + max(0.0, trans_pos))) / (
            1.0 + dt * (max(0.0, -prod_rate) + dest_rate + max(0.0, trans_diag))
        )
        s2_v = (
            2.0 * (g_rows[0][0] ** 2 + g_rows[1][1] ** 2 + g_rows[2][2] ** 2)
            + (g_rows[1][0] + g_rows[0][1]) ** 2
            + (g_rows[2][0] + g_rows[0][2]) ** 2
            + (g_rows[2][1] + g_rows[1][2]) ** 2
        )
        f_rot = min(1.0, om2_eff / (s2_v + 1.0e-12))
        nu_vreman = d_vol2 * vreman_ratio_py(g_rows) * f_rot
        sgs_floor = min(max(1.0e-6, max(nu_vreman, nu_tw) * fs_damp), nu_cap)
        nu_new = clamp_py(nu_raw, sgs_floor, nu_cap)

        mu_c = mu_mol + rho_c * (nu_new + vof_air_stab_nu_py(alpha, vel_c, d_min))
        adv_tot, vd_tot, wf_tot, diag_diff = _if_sdf_stretched_mom_axes_py(
            sc, u_inf, scm1, scp1, scm2, scp2, u_m_eff, u_p_eff, rho_c, nu_mol, mu_c, dt, w_quick, helpers,
        )
        denom_visc = 1.0 + max(0.0, (diag_diff * inv_rho_c) * dt - 0.5)
        denom_adv = 1.0 + max(0.0, co3d - 0.55)
        q_pred = [vel_c[j] + ((vd_tot[j] / denom_visc - wf_tot[j]) * inv_rho_c - adv_tot[j] / denom_adv) * dt for j in range(3)]
        if d_area > 0.0:
            dv = max(cut_cell_vol(d_c), 1.0e-18)
            sc_w = -(u_tau * u_tau) * d_area * dt / dv
            q_pred = [q_pred[j] + t_hat[j] * sc_w for j in range(3)]
        if bc > 0.0:
            tgt = (u_inf, 0.0, 0.0)
            vel_out = [lerp_py(q_pred[j], tgt[j], bc) for j in range(3)]
        else:
            vel_out = q_pred
        out.append(((alpha, nu_new, gz, bc, phi, chi, *vel_out, *c[9:15]), d_c))
    return out


def oracle_if2_sdf_stretched_mom_les_predict(sgrid, dims, cfg, helpers):
    dt, _, u_inf, _, _, _ = cfg
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nm1 = [shift3d_grid(sgrid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    np1 = [shift3d_grid(sgrid, dims, d) for d in axes]
    nm2 = [shift3d_grid(sgrid, dims, (-2 * d[0], -2 * d[1], -2 * d[2])) for d in axes]
    np2 = [shift3d_grid(sgrid, dims, (2 * d[0], 2 * d[1], 2 * d[2])) for d in axes]
    sdf_open_bin = helpers["sdf_face_open_bin_py"]
    sdf_is_cut = helpers["sdf_face_is_body_cut_py"]
    spalding_probe = helpers["if_sdf_spalding_from_probe_py"]
    vreman_ratio = helpers.get("vreman_ratio_py", vreman_ratio_py)

    out = []
    for idx, sc in enumerate(sgrid):
        c, d_c = sc
        alpha, _, gz, bc, phi, chi = c[:6]
        scm1 = [nm1[ax][idx] for ax in range(3)]
        scp1 = [np1[ax][idx] for ax in range(3)]
        scm2 = [nm2[ax][idx] for ax in range(3)]
        scp2 = [np2[ax][idx] for ax in range(3)]
        if bc <= -0.5:
            vel_out = scm1[2][0][6:9] if bc < -1.75 else (0.0, 0.0, 0.0)
            out.append(((alpha, 0.0, gz, bc, phi, chi, *vel_out, *c[9:15]), d_c))
            continue
        if phi <= 0.0:
            out.append(((alpha, 0.0, gz, bc, phi, chi, 0.0, 0.0, 0.0, *c[9:15]), d_c))
            continue

        d_min = max(min(d_c), 1.0e-6)
        d_vol2 = (d_c[0] * d_c[1] + d_c[1] * d_c[2] + d_c[2] * d_c[0]) / 3.0
        vel_c = list(c[6:9])
        rho_c = rho_of(alpha)
        mu_mol = mu_of(alpha)
        inv_rho_c = 1.0 / rho_c
        nu_mol = mu_mol * inv_rho_c
        nu_cap = max(0.0, 0.08 * (d_min * d_min) / dt - nu_mol)

        phi2_m = [scm2[ax][0][4] for ax in range(3)]
        phi2_p = [scp2[ax][0][4] for ax in range(3)]
        n_hat, d_area, u_m_eff, u_p_eff, u_ref = _if_sdf_stretched_gcibm_prep_py(
            sgrid, dims, idx, sc, scm1, scp1, phi2_m, phi2_p, True, helpers,
        )

        da_sq = 0.0
        g_rows = []
        for ax in range(3):
            cm1, cp1 = scm1[ax][0], scp1[ax][0]
            op_m = sdf_open_bin(cm1, cm1[12 + ax])
            op_p = sdf_open_bin(cp1, c[12 + ax])
            cut_m = sdf_is_cut(cm1, cm1[12 + ax])
            cut_p = sdf_is_cut(cp1, c[12 + ax])
            dist_m = max(cut_face_dist(scm1[ax][1][ax], d_c[ax]), 1.0e-12)
            dist_p = max(cut_face_dist(d_c[ax], scp1[ax][1][ax]), 1.0e-12)
            inv_span = 1.0 / max(dist_m + dist_p, 1.0e-12)
            a_m = lerp_py(alpha, cm1[0], op_m)
            a_p = lerp_py(alpha, cp1[0], op_p)
            da_sq += ((a_p - a_m) * inv_span) ** 2
            v_m = u_m_eff[ax] if (op_m > 0.0 or cut_m) else vel_c
            v_p = u_p_eff[ax] if (op_p > 0.0 or cut_p) else vel_c
            g_rows.append([(v_p[j] - v_m[j]) * inv_span for j in range(3)])

        om2 = (
            (g_rows[1][0] - g_rows[0][1]) ** 2
            + (g_rows[2][0] - g_rows[0][2]) ** 2
            + (g_rows[2][1] - g_rows[1][2]) ** 2
        )
        s2_v = (
            2.0 * (g_rows[0][0] ** 2 + g_rows[1][1] ** 2 + g_rows[2][2] ** 2)
            + (g_rows[1][0] + g_rows[0][1]) ** 2
            + (g_rows[2][0] + g_rows[0][2]) ** 2
            + (g_rows[2][1] + g_rows[1][2]) ** 2
        )
        f_rot = min(1.0, om2 / (s2_v + 1.0e-12))
        nu_vreman = vreman_aniso_nu_sgs_py(g_rows, d_c, 0.036) * f_rot
        f_fs = 1.0 / (1.0 + 4.0 * d_vol2 * da_sq)
        co3d = (abs(vel_c[0]) / d_c[0] + abs(vel_c[1]) / d_c[1] + abs(vel_c[2]) / d_c[2]) * dt
        w_quick = f_fs * clamp_py((0.65 - co3d) * 4.0, 0.0, 1.0)
        d_norm = max(cut_wall_normal_width(n_hat, d_c), d_min)
        u_tau, nu_tw, t_hat = spalding_probe(phi, u_ref, n_hat, d_area, d_norm, nu_mol)
        nu_sgs = min(max(nu_vreman, nu_tw) * f_fs, nu_cap)

        mu_c = mu_mol + rho_c * (nu_sgs + vof_air_stab_nu_py(alpha, vel_c, d_min))
        adv_tot, vd_tot, wf_tot, diag_diff = _if_sdf_stretched_mom_axes_py(
            sc, u_inf, scm1, scp1, scm2, scp2, u_m_eff, u_p_eff, rho_c, nu_mol, mu_c, dt, w_quick, helpers,
        )
        denom_visc = 1.0 + max(0.0, (diag_diff * inv_rho_c) * dt - 0.5)
        denom_adv = 1.0 + max(0.0, co3d - 0.55)
        q_pred = [vel_c[j] + ((vd_tot[j] / denom_visc - wf_tot[j]) * inv_rho_c - adv_tot[j] / denom_adv) * dt for j in range(3)]
        if d_area > 0.0:
            dv = max(cut_cell_vol(d_c), 1.0e-18)
            sc_w = -(u_tau * u_tau) * d_area * dt / dv
            q_pred = [q_pred[j] + t_hat[j] * sc_w for j in range(3)]
        if bc > 0.0:
            tgt = (u_inf, 0.0, 0.0)
            vel_out = [lerp_py(q_pred[j], tgt[j], bc) for j in range(3)]
        else:
            vel_out = q_pred
        out.append(((alpha, nu_sgs, gz, bc, phi, chi, *vel_out, *c[9:15]), d_c))
    return out


def oracle_if3_sdf_stretched_prgh_rhs_init(sgrid, dims, cfg, helpers):
    dt, dx_ref = cfg[0], cfg[1]
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nm1 = [shift3d_grid(sgrid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    np1 = [shift3d_grid(sgrid, dims, d) for d in axes]
    nm2 = [shift3d_grid(sgrid, dims, (-2 * d[0], -2 * d[1], -2 * d[2])) for d in axes]
    np2 = [shift3d_grid(sgrid, dims, (2 * d[0], 2 * d[1], 2 * d[2])) for d in axes]
    sdf_is_fluid = helpers["sdf_is_fluid_py"]
    sdf_open_bin = helpers["sdf_face_open_bin_py"]
    sdf_is_cut = helpers["sdf_face_is_body_cut_py"]

    out = []
    for idx, sc in enumerate(sgrid):
        c, d_c = sc
        bc = c[3]
        if not sdf_is_fluid(c):
            out.append(((*c[:9], 0.0, 0.0, 0.0, *c[12:15]), d_c))
            continue
        scm1 = [nm1[ax][idx] for ax in range(3)]
        scp1 = [np1[ax][idx] for ax in range(3)]
        phi2_m = [nm2[ax][idx][0][4] for ax in range(3)]
        phi2_p = [np2[ax][idx][0][4] for ax in range(3)]
        n_hat, _, u_m_eff, u_p_eff, _ = _if_sdf_stretched_gcibm_prep_py(
            sgrid, dims, idx, sc, scm1, scp1, phi2_m, phi2_p, False, helpers,
        )
        rho_c = rho_of(c[0])
        gz = c[2]
        vel_c = list(c[6:9])
        div_q = 0.0
        for ax in range(3):
            cm, cp = scm1[ax][0], scp1[ax][0]
            d_m, d_ax, d_p = scm1[ax][1][ax], d_c[ax], scp1[ax][1][ax]
            dist_p = max(cut_face_dist(d_ax, d_p), 1.0e-12)
            dist_m = max(cut_face_dist(d_m, d_ax), 1.0e-12)
            op_m = sdf_open_bin(cm, cm[12 + ax])
            op_p = sdf_open_bin(cp, c[12 + ax])
            cut_m = sdf_is_cut(cm, cm[12 + ax])
            cut_p = sdf_is_cut(cp, c[12 + ax])
            if op_p > 0.0:
                rho_p = rho_of(cp[0])
                u_f = cut_face_interp(vel_c[ax], u_p_eff[ax][ax], d_ax, d_p)
                gz_f = cut_face_interp(gz, cp[2], d_ax, d_p)
                uf_e = u_f + (dt / dist_p) * (2.0 / (rho_c + rho_p)) * gz_f * (rho_p - rho_c)
            elif cut_p:
                u_mid = [0.5 * (vel_c[j] + u_p_eff[ax][j]) for j in range(3)]
                un = sum(u_mid[j] * n_hat[j] for j in range(3))
                uf_e = u_mid[ax] - n_hat[ax] * un
            else:
                uf_e = 0.0
            if op_m > 0.0:
                rho_m = rho_of(cm[0])
                u_f = cut_face_interp(u_m_eff[ax][ax], vel_c[ax], d_m, d_ax)
                gz_f = cut_face_interp(cm[2], gz, d_m, d_ax)
                uf_w = u_f + (dt / dist_m) * (2.0 / (rho_c + rho_m)) * gz_f * (rho_c - rho_m)
            elif cut_m:
                u_mid = [0.5 * (vel_c[j] + u_m_eff[ax][j]) for j in range(3)]
                un = sum(u_mid[j] * n_hat[j] for j in range(3))
                uf_w = u_mid[ax] - n_hat[ax] * un
            else:
                uf_w = 0.0
            div_q += cut_face_area(d_c, ax) * (uf_e - uf_w)
        rhs_new = div_q / max(dt * dx_ref, 1.0e-18)
        p_clean = c[9] * (1.0 - bc) if bc > 0.0 else c[9]
        out.append(((*c[:9], p_clean, p_clean, rhs_new, *c[12:15]), d_c))
    return out


def _if4_sdf_stretched_system_py(sgrid, dims, cfg, helpers, eps_reg, cav=None):
    dx_ref = cfg[1]
    omega_eff = max((1.0 + cfg[5]) * cfg[4], 0.1)
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nm1 = [shift3d_grid(sgrid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    np1 = [shift3d_grid(sgrid, dims, d) for d in axes]
    sdf_is_fluid = helpers["sdf_is_fluid_py"]
    sdf_act_p = helpers["sdf_act_p_py"]
    sdf_open_bin = helpers["sdf_face_open_bin_py"]
    sponge_of = helpers["sponge_of"]
    cav_rates = helpers.get("cav_schnerr_sauer_rates_py")
    sdf_vol_frac = helpers.get("sdf_cell_vol_frac_py")

    active, bx_a, by_a, bz_a, dex_a, b0, p0 = [], [], [], [], [], [], []
    for i, (c, d_c) in enumerate(sgrid):
        bc = c[3]
        rho_c = rho_of(c[0])
        act_pc = sdf_act_p(c)
        f_ax = []
        aper_sum = 0.0
        for ax in range(3):
            scm, scp = nm1[ax][i], np1[ax][i]
            cm, cp = scm[0], scp[0]
            area_f = cut_face_area(d_c, ax)
            op_m = act_pc * sdf_open_bin(cm, cm[12 + ax])
            op_p = act_pc * sdf_open_bin(cp, c[12 + ax])
            aper_sum += op_m + op_p
            bm = (2.0 / (rho_c + rho_of(cm[0]))) * op_m * cut_face_geom_factor(area_f, cut_face_dist(scm[1][ax], d_c[ax]), dx_ref) if op_m > 0.0 else 0.0
            bp = (2.0 / (rho_c + rho_of(cp[0]))) * op_p * cut_face_geom_factor(area_f, cut_face_dist(d_c[ax], scp[1][ax]), dx_ref) if op_p > 0.0 else 0.0
            f_ax.append((bm, bp))
        bx, by, bz = f_ax
        b_sum = bx[0] + bx[1] + by[0] + by[1] + bz[0] + bz[1]
        ac = 1.0 if (sdf_is_fluid(c) and aper_sum > 0.0) else 0.0
        w = 0.5 * sponge_of(bc)
        d_ex = ac * (w / ((1.0 - w) * omega_eff)) * (b_sum + eps_reg)
        d_cav, b_cav = 0.0, 0.0
        if cav is not None:
            dp_cav, p_reg, c_v, c_c, n0, a_nuc = cav
            if ac > 0.5 and bc == 0.0 and (c_v > 0.0 or c_c > 0.0):
                dt = max(cfg[0], 1e-12)
                p_rgh_v = rho_of(c[0]) * c[2] - dp_cav
                (k_cav, _), _ = cav_rates(c[0], c[9] - p_rgh_v, 1000.0, 1.2, c_v, c_c, n0, a_nuc, p_reg)
                d_raw = sdf_vol_frac(c[5]) * ((cut_cell_vol(d_c) / max(dx_ref, 1e-12)) / dt) * k_cav
                d_cav = min(d_raw, 500.0 * max(b_sum, 1e-6))
                b_cav = d_cav * p_rgh_v
        active.append(ac)
        bx_a.append(bx); by_a.append(by); bz_a.append(bz); dex_a.append(d_ex + d_cav)
        b0.append((-c[11] + b_cav) * ac if eps_reg == 0.0 else (-c[11] + b_cav))
        p0.append(c[9] * ac)
    return active, bx_a, by_a, bz_a, dex_a, b0, p0


def oracle_if4_sdf_stretched_prgh_mg(sgrid, dims, cfg, helpers):
    active, bx_a, by_a, bz_a, dex_a, b0, p0 = _if4_sdf_stretched_system_py(sgrid, dims, cfg, helpers, 0.0)
    p_sol, _, _ = helpers["cut_mg_solve_periodic_5s_py"](active, bx_a, by_a, bz_a, dex_a, b0, p0, dims)
    return [
        ((*c[:9], p_sol[i] * active[i], c[9], c[11], *c[12:15]), d_c)
        for i, (c, d_c) in enumerate(sgrid)
    ]


def oracle_if4_sdf_stretched_prgh_mg_cav(sgrid, dims, cfg, cav, helpers):
    active, bx_a, by_a, bz_a, dex_a, b0, p0 = _if4_sdf_stretched_system_py(sgrid, dims, cfg, helpers, 0.0, cav=cav)
    p_sol, _, _ = helpers["cut_mg_solve_periodic_5s_py"](active, bx_a, by_a, bz_a, dex_a, b0, p0, dims)
    return [
        ((*c[:9], p_sol[i] * active[i], c[9], c[11], *c[12:15]), d_c)
        for i, (c, d_c) in enumerate(sgrid)
    ]


def _solve_pcg_direct_periodic(active, bx_a, by_a, bz_a, dex_a, b_raw, dims, eps_reg):
    nx, ny, nz = dims
    n = nx * ny * nz
    betas = (bx_a, by_a, bz_a)
    nbrs = [((-1, 0, 0), 0, 0), ((1, 0, 0), 0, 1), ((0, -1, 0), 1, 0), ((0, 1, 0), 1, 1), ((0, 0, -1), 2, 0), ((0, 0, 1), 2, 1)]
    b_sums = [bx_a[i][0] + bx_a[i][1] + by_a[i][0] + by_a[i][1] + bz_a[i][0] + bz_a[i][1] for i in range(n)]
    total_ext = 0.0
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                i = (ix * ny + iy) * nz + iz
                if active[i] < 0.5:
                    continue
                total_ext += dex_a[i]
                for (dx_i, dy_i, dz_i), ax, side in nbrs:
                    j = (((ix + dx_i) % nx) * ny + ((iy + dy_i) % ny)) * nz + ((iz + dz_i) % nz)
                    if active[j] < 0.5:
                        total_ext += betas[ax][i][side]
    is_closed = total_ext <= 1.0e-12
    pin_idx = n
    if is_closed:
        max_b = max((b_sums[i] for i in range(n) if active[i] > 0.5), default=0.0)
        for i in range(n):
            if active[i] > 0.5 and b_sums[i] >= 0.5 * max_b and b_sums[i] > 0.0:
                pin_idx = i
                break
    active_eff = [0.0 if (is_closed and i == pin_idx) else active[i] for i in range(n)]
    n_act = max(sum(active), 1.0)
    rhs_mean = sum(b_raw[i] * active[i] for i in range(n)) / n_act

    A = np.zeros((n, n), dtype=np.float64)
    b = np.zeros(n, dtype=np.float64)
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                i = (ix * ny + iy) * nz + iz
                if active_eff[i] < 0.5:
                    A[i, i] = 1.0
                    continue
                A[i, i] = b_sums[i] + eps_reg + dex_a[i]
                for (dx_i, dy_i, dz_i), ax, side in nbrs:
                    j = (((ix + dx_i) % nx) * ny + ((iy + dy_i) % ny)) * nz + ((iz + dz_i) % nz)
                    if active_eff[j] > 0.5:
                        A[i, j] -= betas[ax][i][side]
                b[i] = (b_raw[i] - (rhs_mean if is_closed else 0.0)) * active_eff[i]
    p_sol = np.linalg.solve(A, b)
    return p_sol, active_eff


def oracle_if4_sdf_stretched_prgh_poisson_pcg(sgrid, dims, cfg, helpers):
    eps_reg = 1.0e-12
    active, bx_a, by_a, bz_a, dex_a, b0, _ = _if4_sdf_stretched_system_py(sgrid, dims, cfg, helpers, eps_reg)
    p_sol, active_eff = _solve_pcg_direct_periodic(active, bx_a, by_a, bz_a, dex_a, b0, dims, eps_reg)
    return [
        ((*c[:9], float(p_sol[i]) * active_eff[i], c[9], c[11], *c[12:15]), d_c)
        for i, (c, d_c) in enumerate(sgrid)
    ]


def oracle_if4_sdf_stretched_prgh_poisson_pcg_cav(sgrid, dims, cfg, cav, helpers):
    eps_reg = 1.0e-12
    active, bx_a, by_a, bz_a, dex_a, b0, _ = _if4_sdf_stretched_system_py(sgrid, dims, cfg, helpers, eps_reg, cav=cav)
    p_sol, active_eff = _solve_pcg_direct_periodic(active, bx_a, by_a, bz_a, dex_a, b0, dims, eps_reg)
    return [
        ((*c[:9], float(p_sol[i]) * active_eff[i], c[9], c[11], *c[12:15]), d_c)
        for i, (c, d_c) in enumerate(sgrid)
    ]


def oracle_if5_sdf_stretched_vel_correct(sgrid, dims, cfg, helpers):
    dt, _, u_inf = cfg[0], cfg[1], cfg[2]
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nm1 = [shift3d_grid(sgrid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    np1 = [shift3d_grid(sgrid, dims, d) for d in axes]
    sdf_is_fluid = helpers["sdf_is_fluid_py"]
    sdf_open_bin = helpers["sdf_face_open_bin_py"]
    sponge_of = helpers["sponge_of"]
    targets = (u_inf, 0.0, 0.0)

    out = []
    for i, (c, d_c) in enumerate(sgrid):
        bc = c[3]
        if not sdf_is_fluid(c):
            v_new = nm1[2][i][0][6:9] if bc < -1.75 else (0.0, 0.0, 0.0)
            out.append(((*c[:6], *v_new, *c[9:15]), d_c))
            continue
        rho_c = rho_of(c[0])
        gz = c[2]
        sp = sponge_of(bc)
        p_rgh = c[9]
        v_new = []
        for ax in range(3):
            scm, scp = nm1[ax][i], np1[ax][i]
            cm, cp = scm[0], scp[0]
            d_m, d_ax, d_p = scm[1][ax], d_c[ax], scp[1][ax]
            dist_p = max(cut_face_dist(d_ax, d_p), 1.0e-12)
            dist_m = max(cut_face_dist(d_m, d_ax), 1.0e-12)
            op_m = sdf_open_bin(cm, cm[12 + ax])
            op_p = sdf_open_bin(cp, c[12 + ax])
            gp_p = ((2.0 / (rho_c + rho_of(cp[0]))) * op_p * ((cp[9] - p_rgh) - cut_face_interp(gz, cp[2], d_ax, d_p) * (rho_of(cp[0]) - rho_c)) / dist_p) if op_p > 0.0 else 0.0
            gp_m = ((2.0 / (rho_c + rho_of(cm[0]))) * op_m * ((p_rgh - cm[9]) - cut_face_interp(cm[2], gz, d_m, d_ax) * (rho_c - rho_of(cm[0]))) / dist_m) if op_m > 0.0 else 0.0
            u_cap = 2.5 * d_ax / max(dt, 1.0e-12)
            vc = clamp_py(c[6 + ax] - 0.5 * dt * (gp_p + gp_m), -u_cap, u_cap)
            v_new.append((1.0 - sp) * vc + sp * targets[ax] if sp > 0.0 else vc)
        out.append(((*c[:6], *v_new, *c[9:15]), d_c))
    return out


def _oracle_if5_sdf_stretched_vof_core(sgrid, dims, cfg, helpers, cav=None):
    dt, dx_ref, _, c_alpha = cfg[0], cfg[1], cfg[2], cfg[3]
    dx_ref3 = max(dx_ref ** 3, 1.0e-18)
    w_cic = clamp_py(c_alpha, 0.0, 1.0)
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nm1 = [shift3d_grid(sgrid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    np1 = [shift3d_grid(sgrid, dims, d) for d in axes]
    sdf_act_vof = helpers["sdf_act_vof_py"]
    sdf_is_fluid = helpers["sdf_is_fluid_py"]

    n = len(sgrid)
    dxyz_list = [sc[1] for sc in sgrid]
    vol_cell = [cut_cell_vol(d) / dx_ref3 for d in dxyz_list]
    opq_axes = [[], [], []]
    for i, (c_l, d_l) in enumerate(sgrid):
        act_l = sdf_act_vof(c_l)
        for ax in range(3):
            c_r, d_r = np1[ax][i]
            op = act_l * sdf_act_vof(c_r) * (1.0 if c_l[12 + ax] > 0.0 else 0.0)
            q = projected_stretched_face_flux_full_py(
                c_l[0], c_r[0], c_l[6 + ax], c_r[6 + ax], c_l[9], c_r[9], c_l[2], c_r[2],
                d_l[ax], d_r[ax], cut_face_area(d_l, ax), op, dt, dx_ref,
            ) if op > 0.0 else 0.0
            opq_axes[ax].append((op, q))

    v_p1 = [shift3d_grid(vol_cell, dims, d) for d in axes]
    max_co = 0.0
    for i in range(n):
        for ax in range(3):
            max_co = max(max_co, abs(opq_axes[ax][i][1]) / max(min(vol_cell[i], v_p1[ax][i]), 1.0e-12))
    n_sub = vof_adaptive_subcycles_py(max_co)
    inv_n = 1.0 / float(n_sub)

    import plic_vof_oracle as pvo
    sdf_is_cut = helpers["sdf_face_is_body_cut_py"]
    use_cav = (cav is not None) and (cav[2] > 0.0 or cav[3] > 0.0)
    if use_cav:
        body_cut = [1.0] * n
    else:
        cells_only = [c for c, _ in sgrid]
        nm1_c = [[sc[0] for sc in nm1[ax]] for ax in range(3)]
        np1_c = [[sc[0] for sc in np1[ax]] for ax in range(3)]
        body_cut = pvo.sdf_body_cut_mask_grid(cells_only, nm1_c, np1_c, sdf_is_fluid, sdf_is_cut)
    a_cur = [sc[0][0] for sc in sgrid]
    for _ in range(n_sub):
        div_v = cicsam_stretched_mules_div_py(a_cur, dxyz_list, vol_cell, vol_cell, opq_axes, dims, w_cic, inv_n, body_cut=body_cut)
        a_next = []
        for i, (c, _) in enumerate(sgrid):
            bc = c[3]
            if bc <= -0.5:
                a_next.append(0.0 if bc < -1.75 else a_cur[i])
            elif c[4] <= 0.0:
                a_next.append(a_cur[i])
            else:
                a_raw = clamp_py(a_cur[i] - div_v[i] / max(vol_cell[i], 1.0e-12), 0.0, 1.0)
                a_next.append(lerp_py(a_raw, 1.0 if c[2] < 0.0 else 0.0, bc) if bc > 0.0 else a_raw)
        a_cur = a_next

    if cav is not None:
        dp_cav, p_reg, c_v, c_c, n0, a_nuc = cav
        if c_v > 0.0 or c_c > 0.0:
            cav_rates = helpers["cav_schnerr_sauer_rates_py"]
            cav_upd = helpers["cav_alpha_implicit_update_py"]
            a_cav = []
            for i, (c, _) in enumerate(sgrid):
                if c[3] != 0.0 or c[4] <= 0.0:
                    a_cav.append(a_cur[i])
                else:
                    p_rgh_v = rho_of(c[0]) * c[2] - dp_cav
                    _, (lam_v, lam_c) = cav_rates(a_cur[i], c[9] - p_rgh_v, 1000.0, 1.2, c_v, c_c, n0, a_nuc, p_reg)
                    a_cav.append(cav_upd(a_cur[i], lam_v, lam_c, dt))
            a_cur = a_cav

    a_xm = shift3d_grid(a_cur, dims, (-1, 0, 0))
    a_xp = shift3d_grid(a_cur, dims, (1, 0, 0))
    a_ym = shift3d_grid(a_cur, dims, (0, -1, 0))
    a_yp = shift3d_grid(a_cur, dims, (0, 1, 0))
    vel_cells = oracle_if5_sdf_stretched_vel_correct(sgrid, dims, cfg, helpers)
    out = []
    for i, ((c, d_c), (cv, _)) in enumerate(zip(sgrid, vel_cells)):
        if c[3] <= -0.5 or c[4] > 0.0:
            a_new = a_cur[i]
        else:
            wxm = sdf_act_vof(nm1[0][i][0])
            wxp = sdf_act_vof(np1[0][i][0])
            wym = sdf_act_vof(nm1[1][i][0])
            wyp = sdf_act_vof(np1[1][i][0])
            w_xy = wxm + wxp + wym + wyp
            a_new = (wxm * a_xm[i] + wxp * a_xp[i] + wym * a_ym[i] + wyp * a_yp[i]) / w_xy if w_xy > 0.5 else a_cur[i]
        p_old = c[9]
        if not sdf_is_fluid(c):
            out.append(((a_new, c[1], c[2], c[3], c[4], c[5], *cv[6:9], 0.0, p_old, c[11], *c[12:15]), d_c))
        else:
            p_warm = p_old + (rho_of(a_new) - rho_of(c[0])) * c[2]
            out.append(((a_new, c[1], c[2], c[3], c[4], c[5], *cv[6:9], p_warm, p_old, c[11], *c[12:15]), d_c))
    return out


def oracle_if5_sdf_stretched_vof_vel_step(sgrid, dims, cfg, helpers):
    return _oracle_if5_sdf_stretched_vof_core(sgrid, dims, cfg, helpers, cav=None)


def oracle_if5_sdf_stretched_cav_vof_vel_step(sgrid, dims, cfg, cav, helpers):
    return _oracle_if5_sdf_stretched_vof_core(sgrid, dims, cfg, helpers, cav=cav)


def _cross3_py(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _if_sdf_stretched_open_pgrad_axis_py(p_c, rho_c, gz_c, cm, op_m, d_m, cp, op_p, d_p, d_c):
    has_m = op_m > 0.0
    has_p = op_p > 0.0
    dist_m = max(cut_face_dist(d_m, d_c), 1.0e-12)
    dist_p = max(cut_face_dist(d_c, d_p), 1.0e-12)
    dp_p = 0.0
    if has_p:
        rho_p = rho_of(cp[0])
        gz_f = cut_face_interp(gz_c, cp[2], d_c, d_p)
        dp_p = (2.0 / (rho_c + rho_p)) * ((cp[9] - p_c) - gz_f * (rho_p - rho_c)) / dist_p
    dp_m = 0.0
    if has_m:
        rho_m = rho_of(cm[0])
        gz_f = cut_face_interp(cm[2], gz_c, d_m, d_c)
        dp_m = (2.0 / (rho_c + rho_m)) * ((p_c - cm[9]) - gz_f * (rho_c - rho_m)) / dist_m
    if has_m and has_p:
        return (dp_m * dist_p + dp_p * dist_m) / (dist_m + dist_p)
    if has_p:
        return dp_p
    if has_m:
        return dp_m
    return 0.0


def _if_sdf_stretched_spalding_apg_probe_py(sc, scm1, scp1, phi_c, probe, n_hat, d_area, d_norm, rho_c, nu_mol, apg_scale, helpers):
    if apg_scale <= 0.0:
        return helpers["if_sdf_spalding_from_probe_py"](phi_c, probe, n_hat, d_area, d_norm, nu_mol)
    if d_area <= 0.0:
        return 0.0, 0.0, [0.0, 0.0, 0.0]
    u_ref, has_nb = probe
    y_ref = (phi_c + d_norm) if has_nb else max(phi_c, 1.0e-4 * d_norm)
    vn = u_ref[0] * n_hat[0] + u_ref[1] * n_hat[1] + u_ref[2] * n_hat[2]
    u_tan_vec = [u_ref[j] - vn * n_hat[j] for j in range(3)]
    u_tan_mag = math.sqrt(u_tan_vec[0] ** 2 + u_tan_vec[1] ** 2 + u_tan_vec[2] ** 2)
    if u_tan_mag <= 1.0e-6:
        return 0.0, 0.0, [0.0, 0.0, 0.0]
    t_hat = [v / u_tan_mag for v in u_tan_vec]
    c, d_c = sc
    p_c = c[9]
    gz_c = c[2]
    sdf_open_bin = helpers["sdf_face_open_bin_py"]
    gp = [
        _if_sdf_stretched_open_pgrad_axis_py(
            p_c, rho_c, gz_c,
            scm1[ax][0], sdf_open_bin(scm1[ax][0], scm1[ax][0][12 + ax]), scm1[ax][1][ax],
            scp1[ax][0], sdf_open_bin(scp1[ax][0], c[12 + ax]), scp1[ax][1][ax],
            d_c[ax],
        )
        for ax in range(3)
    ]
    alpha_p = apg_scale * (gp[0] * t_hat[0] + gp[1] * t_hat[1] + gp[2] * t_hat[2])
    import apg_wall_oracle as awo
    (u_tau, nu_tw), _ = awo.spalding_apg_wall_law_py(u_tan_mag, y_ref, nu_mol, alpha_p, tol=1.0e-6)
    return u_tau, nu_tw, t_hat


def _if6_sdf_stretched_wrench_core(sgrid, pos_list, dims, cfg, x_ref, helpers, gt_in=None, tu_inf=0.0, shear_only=False, apg_scale=0.0):
    _ = cfg
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nm1 = [shift3d_grid(sgrid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    np1 = [shift3d_grid(sgrid, dims, d) for d in axes]
    nm2 = [shift3d_grid(sgrid, dims, (-2 * d[0], -2 * d[1], -2 * d[2])) for d in axes]
    np2 = [shift3d_grid(sgrid, dims, (2 * d[0], 2 * d[1], 2 * d[2])) for d in axes]
    sdf_is_fluid = helpers["sdf_is_fluid_py"]
    sdf_act_p = helpers["sdf_act_p_py"]
    sdf_act_vof = helpers["sdf_act_vof_py"]
    not_solid = helpers["not_solid_of"]
    spalding_probe = helpers["if_sdf_spalding_from_probe_py"]

    def _med_ax_grad(pc, pm, pp, dm, dp):
        gm = (pc - pm) / max(dm, 1.0e-12)
        gp = (pp - pc) / max(dp, 1.0e-12)
        gc = (pp - pm) / max(dm + dp, 1.0e-12)
        if gm * gp < -0.05:
            return gp if abs(gp) >= abs(gm) else gm
        return gc

    n_buf = []
    for i, (c, d_c) in enumerate(sgrid):
        phi_c = c[4]
        scm1 = [nm1[ax][i] for ax in range(3)]
        scp1 = [np1[ax][i] for ax in range(3)]
        cm = [scm1[ax][0] for ax in range(3)]
        cp = [scp1[ax][0] for ax in range(3)]
        gx = _med_ax_grad(phi_c, cm[0][4], cp[0][4], cut_face_dist(scm1[0][1][0], d_c[0]), cut_face_dist(d_c[0], scp1[0][1][0]))
        gy = _med_ax_grad(phi_c, cm[1][4], cp[1][4], cut_face_dist(scm1[1][1][1], d_c[1]), cut_face_dist(d_c[1], scp1[1][1][1]))
        gz_n = _med_ax_grad(phi_c, cm[2][4], cp[2][4], cut_face_dist(scm1[2][1][2], d_c[2]), cut_face_dist(d_c[2], scp1[2][1][2]))
        invm = 1.0 / math.sqrt(gx * gx + gy * gy + gz_n * gz_n + 1.0e-12)
        has_cut = (
            c[12] < 1.0 or c[13] < 1.0 or c[14] < 1.0 or
            cm[0][12] < 1.0 or cm[1][13] < 1.0 or cm[2][14] < 1.0 or
            any(nb[3] > -0.5 and sdf_act_p(nb) <= 0.0 for nb in (*cm, *cp))
        )
        near_body = 1.0 if (phi_c <= 0.0 or (sdf_is_fluid(c) and has_cut)) else 0.0
        n_buf.append(((gx * invm, gy * invm, gz_n * invm), near_body))
    n_m = [shift3d_grid(n_buf, dims, (-d[0], -d[1], -d[2])) for d in axes]
    n_p = [shift3d_grid(n_buf, dims, d) for d in axes]

    pw_buf = []
    for i, (c, d_c) in enumerate(sgrid):
        p_c, phi_c = c[9], c[4]
        n_c, near_c = n_buf[i]
        if not sdf_is_fluid(c) or near_c < 0.5:
            pw_buf.append((p_c, 0.0))
            continue
        scm1 = [nm1[ax][i] for ax in range(3)]
        scp1 = [np1[ax][i] for ax in range(3)]
        cm = [scm1[ax][0] for ax in range(3)]
        cp = [scp1[ax][0] for ax in range(3)]
        dp_loc = max((abs(nb[9] - p_c) if sdf_act_p(nb) > 0.0 else 0.0) for nb in (*cm, *cp))
        if dp_loc <= 1.0e-6:
            pw_buf.append((p_c, 0.0))
            continue
        da_sq = sum((cp[ax][0] - cm[ax][0]) ** 2 for ax in range(3))
        fs_clean = clamp_py(1.0 - 4.0 * da_sq, 0.0, 1.0)
        vel = c[6:9]
        vn = sum(vel[j] * n_c[j] for j in range(3))
        u_imp = max(-vn, 0.0)
        ut = [vel[j] - n_c[j] * vn for j in range(3)]
        ut2 = sum(u_j * u_j for u_j in ut)
        dn = []
        for ax in range(3):
            (nm_a, near_m), (np_a, near_p) = n_m[ax][i], n_p[ax][i]
            dm_a = max(cut_face_dist(scm1[ax][1][ax], d_c[ax]), 1.0e-12)
            dp_a = max(cut_face_dist(d_c[ax], scp1[ax][1][ax]), 1.0e-12)
            ok_m = (near_m > 0.5) and (sum(n_c[j] * nm_a[j] for j in range(3)) > 0.45) and (cm[ax][3] > -0.5) and (cm[ax][4] < 1.6 * d_c[ax])
            ok_p = (near_p > 0.5) and (sum(n_c[j] * np_a[j] for j in range(3)) > 0.45) and (cp[ax][3] > -0.5) and (cp[ax][4] < 1.6 * d_c[ax])
            if ok_m and ok_p:
                dn.append([(np_a[j] - nm_a[j]) / (dm_a + dp_a) for j in range(3)])
            elif ok_p:
                dn.append([(np_a[j] - n_c[j]) / dp_a for j in range(3)])
            elif ok_m:
                dn.append([(n_c[j] - nm_a[j]) / dm_a for j in range(3)])
            else:
                dn.append([0.0, 0.0, 0.0])
        ut_grad_n = [dn[0][j] * ut[0] + dn[1][j] * ut[1] + dn[2][j] * ut[2] for j in range(3)]
        cent = max(sum(ut[j] * ut_grad_n[j] for j in range(3)), 0.0)
        kap_c = (cent / ut2) if ut2 > 1.0e-8 else 0.0
        kap_iso = max(dn[0][0] + dn[1][1] + dn[2][2], 0.0)
        d_wall = cut_wall_d_wall(n_c, d_c)
        kap_trans = max(kap_iso - kap_c, 0.0)
        w_res = clamp_py((0.45 - kap_trans * d_wall) * 5.0, 0.0, 1.0)
        phi_eff = min(max(phi_c, 0.0), 0.80 * d_wall)
        w_stag = clamp_py(kap_iso * phi_eff * 6.0, 0.0, 1.0)
        k_phi = min(kap_c * phi_eff, 0.36)
        suct_fac = k_phi / (1.0 - k_phi)
        rho_c = rho_of(c[0])
        dp_bern = fs_clean * w_res * rho_c * (0.5 * w_stag * (u_imp * u_imp) - ut2 * suct_fac)
        pw_buf.append((p_c + dp_bern, w_res))

    pw_m = [shift3d_grid(pw_buf, dims, (-d[0], -d[1], -d[2])) for d in axes]
    pw_p = [shift3d_grid(pw_buf, dims, d) for d in axes]

    ap_buf = []
    for i, (c, _) in enumerate(sgrid):
        if c[4] > 0.0:
            ap_buf.append((c[0], c[9], pw_buf[i][0]))
        else:
            n_c = n_buf[i][0]
            nbrs_m = [nm1[ax][i][0] for ax in range(3)]
            nbrs_p = [np1[ax][i][0] for ax in range(3)]
            wm = [sdf_act_vof(nbrs_m[ax]) for ax in range(3)]
            wp = [sdf_act_vof(nbrs_p[ax]) for ax in range(3)]
            is_sheet = any(wm[ax] > 0.0 and wp[ax] > 0.0 for ax in range(3))
            gm0 = [wm[ax] * nbrs_m[ax][12 + ax] for ax in range(3)]
            gp0 = [wp[ax] * c[12 + ax] for ax in range(3)]
            g_xy = gm0[0] + gp0[0] + gm0[1] + gp0[1]
            w_xy = wm[0] + wp[0] + wm[1] + wp[1]
            if g_xy > 1.0e-6:
                a_eff = (gm0[0] * nbrs_m[0][0] + gp0[0] * nbrs_p[0][0] + gm0[1] * nbrs_m[1][0] + gp0[1] * nbrs_p[1][0]) / g_xy
            elif w_xy > 1.0e-6:
                a_eff = (wm[0] * nbrs_m[0][0] + wp[0] * nbrs_p[0][0] + wm[1] * nbrs_m[1][0] + wp[1] * nbrs_p[1][0]) / w_xy
            else:
                a_eff = c[0]
            gm = [gm0[ax] * (max(-n_c[ax], 0.0) ** 4) for ax in range(3)]
            gp = [gp0[ax] * (max(n_c[ax], 0.0) ** 4) for ax in range(3)]
            g_sum = sum(gm) + sum(gp)
            g_sum0 = g_xy + gm0[2] + gp0[2]
            sm = [0.0 if (wp[ax] > 0.0 and nbrs_m[ax][4] < nbrs_p[ax][4]) else wm[ax] for ax in range(3)]
            sp = [0.0 if (wm[ax] > 0.0 and nbrs_p[ax][4] <= nbrs_m[ax][4]) else wp[ax] for ax in range(3)]
            s_sum = sum(sm) + sum(sp)
            if g_sum0 > 1.0e-6:
                p_ext_base = sum(gm0[ax] * nbrs_m[ax][9] + gp0[ax] * nbrs_p[ax][9] for ax in range(3)) / g_sum0
            elif s_sum > 1.0e-6:
                p_ext_base = sum(sm[ax] * nbrs_m[ax][9] + sp[ax] * nbrs_p[ax][9] for ax in range(3)) / s_sum
            else:
                p_ext_base = 0.0
            if g_sum0 > 1.0e-6:
                p_iso = sum(gm0[ax] * pw_m[ax][i][0] + gp0[ax] * pw_p[ax][i][0] for ax in range(3)) / g_sum0
                if g_sum > 1.0e-6 and not is_sheet:
                    w_res_nb = sum(gm0[ax] * pw_m[ax][i][1] + gp0[ax] * pw_p[ax][i][1] for ax in range(3)) / g_sum0
                    p_norm = sum(gm[ax] * pw_m[ax][i][0] + gp[ax] * pw_p[ax][i][0] for ax in range(3)) / g_sum
                    p_ext_curv = p_iso + w_res_nb * (p_norm - p_iso)
                else:
                    p_ext_curv = p_iso
            elif s_sum > 1.0e-6:
                p_ext_curv = sum(sm[ax] * pw_m[ax][i][0] + sp[ax] * pw_p[ax][i][0] for ax in range(3)) / s_sum
            else:
                p_ext_curv = 0.0
            ap_buf.append((a_eff, p_ext_base, p_ext_curv))
    ap_zp = shift3d_grid(ap_buf, dims, (0, 0, 1))

    water_vol = mix_ke = px_mom = pz_mom = 0.0
    fx_tot = fy_tot = fz_tot = 0.0
    mx_tot = my_tot = mz_tot = 0.0
    for i, sc in enumerate(sgrid):
        c, d_c = sc
        bc = c[3]
        if -1.75 <= bc <= -0.5:
            continue
        pos = pos_list[i] if pos_list is not None else (0.0, 0.0, 0.0)
        r_arm = (pos[0] - x_ref[0], pos[1] - x_ref[1], pos[2] - x_ref[2])
        area_x = d_c[1] * d_c[2]
        area_y = d_c[0] * d_c[2]
        area_z = d_c[0] * d_c[1]
        dv = cut_cell_vol(d_c)
        gz = c[2]
        scm1 = [nm1[ax][i] for ax in range(3)]
        scp1 = [np1[ax][i] for ax in range(3)]
        xm, xp = scm1[0][0], scp1[0][0]
        ym, yp = scm1[1][0], scp1[1][0]
        zm, zp = scm1[2][0], scp1[2][0]
        a_eff_c, p_base_c, p_curv_c = ap_buf[i]
        a_eff_zp = ap_zp[i][0]
        gzf_zp = cut_face_interp(gz, zp[2], d_c[2], scp1[2][1][2])
        gzf_zm = cut_face_interp(zm[2], gz, scm1[2][1][2], d_c[2])
        if bc < -1.75:
            op_tank_zp = not_solid(zp[3])
            op_zp = op_tank_zp * c[14]
            op_block_zp = op_tank_zp - op_zp
            if op_block_zp != 0.0 and not shear_only:
                fz_if = area_z * op_block_zp * gzf_zp * (rho_of(a_eff_zp) - rho_of(a_eff_c))
                fz_tot += fz_if
                dm = _cross3_py(r_arm, (0.0, 0.0, fz_if))
                mx_tot += dm[0]
                my_tot += dm[1]
                mz_tot += dm[2]
            continue

        phi, chi = c[4], c[5]
        d_min = max(min(d_c), 1.0e-6)
        ns_xm, ns_xp = not_solid(xm[3]), not_solid(xp[3])
        ns_ym, ns_yp = not_solid(ym[3]), not_solid(yp[3])
        ns_zm, ns_zp = not_solid(zm[3]), not_solid(zp[3])
        op_xm, op_xp = ns_xm * xm[12], ns_xp * c[12]
        op_ym, op_yp = ns_ym * ym[13], ns_yp * c[13]
        op_zm, op_zp = ns_zm * zm[14], ns_zp * c[14]
        w_xm, w_xp = 1.0 - ns_xm, 1.0 - ns_xp
        w_ym, w_yp = 1.0 - ns_ym, 1.0 - ns_yp
        w_zm, w_zp = 1.0 - ns_zm, 1.0 - ns_zp
        wall_wet = 1.0 if phi > -0.49 * d_min else 0.0
        op_block_zp = ns_zp - op_zp
        dop_x = (op_xm + w_xm * wall_wet * xm[12]) - (op_xp + w_xp * wall_wet * c[12])
        dop_y = (op_ym + w_ym * wall_wet * ym[13]) - (op_yp + w_yp * wall_wet * c[13])
        dop_z = (op_zm + w_zm * wall_wet * zm[14]) - (op_zp + w_zp * wall_wet * c[14])
        rho_eff_c = rho_of(a_eff_c)
        fx_pres = area_x * dop_x * (p_curv_c - rho_eff_c * gz) if dop_x != 0.0 else 0.0
        fx_pres_base = area_x * dop_x * (p_base_c - rho_eff_c * gz) if dop_x != 0.0 else 0.0
        fy_pres = area_y * dop_y * (p_base_c - rho_eff_c * gz) if dop_y != 0.0 else 0.0
        fz_dyn = area_z * dop_z * p_base_c if dop_z != 0.0 else 0.0
        fz_iface = area_z * op_block_zp * gzf_zp * (rho_of(a_eff_zp) - rho_eff_c) if op_block_zp != 0.0 else 0.0
        dz_span = max(cut_face_dist(scm1[2][1][2], d_c[2]) + cut_face_dist(d_c[2], scp1[2][1][2]), 1.0e-12)
        fz_buoy = rho_eff_c * ((zp[2] - zm[2]) / dz_span) * chi * dv if chi > 0.0 else 0.0
        fz_contact = area_z * rho_eff_c * (w_zm * (1.0 - wall_wet * zm[14]) * gzf_zm - w_zp * (1.0 - wall_wet * c[14]) * gzf_zp) if (w_zm > 0.0 or w_zp > 0.0) else 0.0
        fz_pres = fz_dyn + fz_iface + fz_buoy + fz_contact

        if not shear_only:
            fx_tot += fx_pres
            fy_tot += fy_pres
            fz_tot += fz_pres
            if fx_pres_base != 0.0 or fy_pres != 0.0 or fz_pres != 0.0:
                dm_p = _cross3_py(r_arm, (fx_pres_base, fy_pres, fz_pres))
                mx_tot += dm_p[0]
                my_tot += dm_p[1]
                mz_tot += dm_p[2]

        if phi > 0.0:
            alpha = c[0]
            vel = c[6:9]
            rho_c = rho_of(alpha)
            rho_dv = rho_c * dv
            water_vol += alpha * dv
            mix_ke += 0.5 * rho_dv * (vel[0] ** 2 + vel[1] ** 2 + vel[2] ** 2)
            px_mom += rho_dv * vel[0]
            pz_mom += rho_dv * vel[2]

            phi2_m = [nm2[ax][i][0][4] for ax in range(3)]
            phi2_p = [np2[ax][i][0][4] for ax in range(3)]
            n_hat, d_area, _, _, u_ref = _if_sdf_stretched_gcibm_prep_py(
                sgrid, dims, i, sc, scm1, scp1, phi2_m, phi2_p, True, helpers,
            )
            if d_area > 0.0:
                nu_mol = mu_of(alpha) / rho_c
                d_norm = max(cut_wall_normal_width(n_hat, d_c), d_min)
                if apg_scale > 0.0:
                    u_tau, _, t_hat = _if_sdf_stretched_spalding_apg_probe_py(
                        sc, scm1, scp1, phi, u_ref, n_hat, d_area, d_norm, rho_c, nu_mol, apg_scale, helpers
                    )
                elif tu_inf > 0.0 and gt_in is not None:
                    import trans_oracle as to
                    d_wall = max(math.sqrt((n_hat[0] * d_c[0]) ** 2 + (n_hat[1] * d_c[1]) ** 2 + (n_hat[2] * d_c[2]) ** 2), d_min)
                    d_m = [scm1[ax][1][ax] for ax in range(3)]
                    d_p = [scp1[ax][1][ax] for ax in range(3)]
                    dist_m = [cut_face_dist(d_m[ax], d_c[ax]) for ax in range(3)]
                    dist_p = [cut_face_dist(d_c[ax], d_p[ax]) for ax in range(3)]
                    u_tau, _, t_hat = to.if_sdf_trans_wall_utau_py(
                        c, [scm1[ax][0] for ax in range(3)], [scp1[ax][0] for ax in range(3)],
                        d_m, d_p, dist_m, dist_p, d_c, d_wall, phi, u_ref, n_hat, d_area, d_norm, rho_c, nu_mol, gt_in[i], tu_inf, spalding_probe,
                    )
                else:
                    u_tau, _, t_hat = spalding_probe(phi, u_ref, n_hat, d_area, d_norm, nu_mol)
                tau_area = rho_c * (u_tau * u_tau) * d_area
                df_s = (t_hat[0] * tau_area, t_hat[1] * tau_area, t_hat[2] * tau_area)
                fx_tot += df_s[0]
                fy_tot += df_s[1]
                fz_tot += df_s[2]
                step_surf = min(phi, d_norm)
                r_surf = (
                    r_arm[0] - n_hat[0] * step_surf,
                    r_arm[1] - n_hat[1] * step_surf,
                    r_arm[2] - n_hat[2] * step_surf,
                )
                dm_s = _cross3_py(r_surf, df_s)
                mx_tot += dm_s[0]
                my_tot += dm_s[1]
                mz_tot += dm_s[2]
    return water_vol, mix_ke, px_mom, pz_mom, (fx_tot, fy_tot, fz_tot), (mx_tot, my_tot, mz_tot)


def oracle_if6_sdf_stretched_two_phase_forces(sgrid, dims, cfg, helpers):
    wv, ke, px, pz, f_vec, _ = _if6_sdf_stretched_wrench_core(sgrid, None, dims, cfg, (0.0, 0.0, 0.0), helpers)
    return ((wv, ke), ((px, pz), (f_vec[0], f_vec[2])))


def oracle_if6_sdf_stretched_forces_moments(sgrid, pos_list, dims, cfg, x_ref, helpers):
    wv, ke, _, _, f_vec, m_vec = _if6_sdf_stretched_wrench_core(sgrid, pos_list, dims, cfg, x_ref, helpers)
    return ((wv, ke), (f_vec, m_vec))


def oracle_if6_sdf_stretched_forces_moments_apg(sgrid, pos_list, dims, cfg, x_ref, apg_scale, helpers):
    wv, ke, _, _, f_vec, m_vec = _if6_sdf_stretched_wrench_core(sgrid, pos_list, dims, cfg, x_ref, helpers, apg_scale=apg_scale)
    return ((wv, ke), (f_vec, m_vec))


def oracle_if6_sdf_stretched_two_phase_forces_trans(sgrid, gt_in, dims, cfg, trans_cfg, helpers):
    tu_inf, sh_flag = trans_cfg
    wv, ke, px, pz, f_vec, _ = _if6_sdf_stretched_wrench_core(sgrid, None, dims, cfg, (0.0, 0.0, 0.0), helpers, gt_in=gt_in, tu_inf=tu_inf, shear_only=(sh_flag > 0.5))
    return ((wv, ke), ((px, pz), (f_vec[0], f_vec[2])))


def oracle_if6_sdf_stretched_forces_moments_trans(sgrid, gt_in, pos_list, dims, cfg, x_ref, trans_cfg, helpers):
    tu_inf, sh_flag = trans_cfg
    wv, ke, _, _, f_vec, m_vec = _if6_sdf_stretched_wrench_core(sgrid, pos_list, dims, cfg, x_ref, helpers, gt_in=gt_in, tu_inf=tu_inf, shear_only=(sh_flag > 0.5))
    return ((wv, ke), (f_vec, m_vec))


# ============================================================================
# `lam_seakeeping` Stretched-Grid Oracles (`SkSCell = (SkCell, dxyz)`)
# ============================================================================

def _sk_s_act_vof(sc) -> float:
    c, d_c = sc
    return 1.0 if (c[2] > -1.125 and c[3] > -0.45 * min(d_c)) else 0.0


def _sk_s_act_p(sc) -> float:
    c, d_c = sc
    bc = c[2]
    return 1.0 if ((bc > -1.125 and c[3] > -0.45 * min(d_c)) or bc < -1.75) else 0.0


def _sk_stretched_wall_normal_area(sc, scm1, scp1):
    c, d_c = sc
    phi = c[3]
    if phi <= 0.0:
        return [0.0, 0.0, 0.0], 0.0
    bm = [scm1[ax][0][3] <= 0.0 or scm1[ax][0][14 + ax] < 0.5 for ax in range(3)]
    bp = [scp1[ax][0][3] <= 0.0 or c[14 + ax] < 0.5 for ax in range(3)]
    if not (any(bm) or any(bp)):
        return [0.0, 0.0, 0.0], 0.0
    g = [
        (scp1[ax][0][3] - scm1[ax][0][3]) / max(cut_face_dist(scm1[ax][1][ax], d_c[ax]) + cut_face_dist(d_c[ax], scp1[ax][1][ax]), 1.0e-12)
        for ax in range(3)
    ]
    inv = 1.0 / math.sqrt(g[0] ** 2 + g[1] ** 2 + g[2] ** 2 + 1.0e-12)
    n_hat = [g[j] * inv for j in range(3)]
    cx = (1.0 if bm[0] else 0.0) + (1.0 if bp[0] else 0.0)
    cy = (1.0 if bm[1] else 0.0) + (1.0 if bp[1] else 0.0)
    cz = (1.0 if bm[2] else 0.0) + (1.0 if bp[2] else 0.0)
    d_area = cx * abs(n_hat[0]) * d_c[1] * d_c[2] + cy * abs(n_hat[1]) * d_c[0] * d_c[2] + cz * abs(n_hat[2]) * d_c[0] * d_c[1]
    return n_hat, d_area


def _sk_stretched_spalding_wall(sc, scm1, scp1, cfg, nu_mol, helpers):
    n_hat, d_area = _sk_stretched_wall_normal_area(sc, scm1, scp1)
    if d_area <= 0.0:
        return 0.0, 0.0, 0.0, n_hat, [0.0, 0.0, 0.0]
    c, d_c = sc
    d_min = min(d_c)
    phi = c[3]
    vel_c = c[8:11]
    w_sum = 0.0
    u_out = [0.0, 0.0, 0.0]
    y_out = 0.0
    for ax in range(3):
        nbr = scp1[ax][0] if n_hat[ax] >= 0.0 else scm1[ax][0]
        p_out = nbr[3]
        if nbr[2] > -1.125 and p_out > phi and p_out > 0.25 * d_min:
            w = n_hat[ax] * n_hat[ax]
            w_sum += w
            for j in range(3):
                u_out[j] += w * nbr[8 + j]
            y_out += w * p_out
    if w_sum > 1.0e-6:
        u_ref = [u_out[j] / w_sum for j in range(3)]
        y_ref = y_out / w_sum
    else:
        u_ref = list(vel_c)
        y_ref = max(phi, 0.5 * d_min)
    ub = helpers["hull_body_vel_py"](c[5], c[6], c[7], cfg)
    u_rel = [u_ref[j] - ub[j] for j in range(3)]
    un = sum(u_rel[j] * n_hat[j] for j in range(3))
    u_tan = [u_rel[j] - un * n_hat[j] for j in range(3)]
    ut2 = sum(v * v for v in u_tan)
    if ut2 > 1.0e-24:
        ut2s = ut2 + 1.0e-24
        inv_ut = 1.0 / math.sqrt(ut2s)
        u_mag = ut2s * inv_ut
        t_hat = [u_tan[j] * inv_ut for j in range(3)]
        u_tau, nu_tw = helpers["spalding_wall_law_py"](u_mag, y_ref, nu_mol)
        return u_tau, nu_tw, d_area, n_hat, t_hat
    return 0.0, 0.0, d_area, n_hat, [0.0, 0.0, 0.0]


def oracle_sk0_sdf_stretched_two_level_hull(sgrid, bk, demi_off, cfg, helpers):
    cg = (cfg[18], cfg[19], cfg[20])
    quat = (cfg[21], cfg[22], cfg[23], cfg[24])
    rot_t = helpers["quat_to_rot_transpose"](quat)
    sample_brick = helpers["sample_two_level_brick_py"]
    is_fluid_dom = helpers["is_fluid_dom_of"]
    rx = [rot_t[0][0], rot_t[1][0], rot_t[2][0]]
    ry = [rot_t[0][1], rot_t[1][1], rot_t[2][1]]
    rz = [rot_t[0][2], rot_t[1][2], rot_t[2][2]]
    t_pairs = [(1, 2), (0, 2), (0, 1)]
    ident = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))

    out = []
    for c, d_c in sgrid:
        pos = (c[5], c[6], c[7])
        phi = sample_brick(bk, cg, (0.0, 0.0, 0.0), rot_t, demi_off, pos)[0]
        fl_dom = is_fluid_dom(c[2])
        d_min = max(min(d_c), 1.0e-6)
        d_max = max(d_c)
        inv_d3 = 3.0 / d_min
        band_out = 1.65 * d_max
        if phi >= band_out:
            op = (1.0, 1.0, 1.0)
            chi_new = 0.0
        elif phi <= -band_out:
            op = (0.0, 0.0, 0.0)
            chi_new = fl_dom
        else:
            dp_w = (pos[0] - cg[0], pos[1] - cg[1], pos[2] - cg[2])
            b_center = [rot_t[r][0] * dp_w[0] + rot_t[r][1] * dp_w[1] + rot_t[r][2] * dp_w[2] for r in range(3)]
            steps = [
                [rx[r] * d_c[0] for r in range(3)],
                [ry[r] * d_c[1] for r in range(3)],
                [rz[r] * d_c[2] for r in range(3)],
            ]
            op_v = [0.0, 0.0, 0.0]
            for ax in range(3):
                t1, t2 = t_pairs[ax]
                d_face = max(min(d_c[t1], d_c[t2]), 1.0e-6)
                inv_d5 = 5.0 / d_face
                face_band = 1.15 * d_max
                b_fc = [b_center[r] + 0.5 * steps[ax][r] for r in range(3)]
                p_fc = sample_brick(bk, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), ident, demi_off, tuple(b_fc))[0]
                if p_fc >= face_band:
                    op_v[ax] = 1.0
                elif p_fc <= -face_band:
                    op_v[ax] = 0.0
                else:
                    s_acc = 0.0
                    for iu in range(5):
                        su = (iu - 2) * 0.2
                        for iv in range(5):
                            sv = (iv - 2) * 0.2
                            b_raw = (
                                b_fc[0] + su * steps[t1][0] + sv * steps[t2][0],
                                b_fc[1] + su * steps[t1][1] + sv * steps[t2][1],
                                b_fc[2] + su * steps[t1][2] + sv * steps[t2][2],
                            )
                            ph = sample_brick(bk, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), ident, demi_off, b_raw)[0]
                            s_acc += clamp_py(0.5 + ph * inv_d5, 0.0, 1.0)
                    fc_min = p_fc
                    phi_r = -1.0
                    if phi > 0.0 and fc_min <= 1.45 * 0.33333334 * d_c[ax]:
                        b_r = (
                            b_fc[0] + 0.5 * steps[ax][0],
                            b_fc[1] + 0.5 * steps[ax][1],
                            b_fc[2] + 0.5 * steps[ax][2],
                        )
                        phi_r = sample_brick(bk, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), ident, demi_off, b_r)[0]
                        if phi_r > 0.0 and fc_min > 0.0:
                            for seg_off in (-0.33333334, -0.16666667, 0.16666667, 0.33333334):
                                if fc_min <= 0.0 or fc_min > 1.45 * abs(seg_off) * d_c[ax]:
                                    continue
                                b_seg = (
                                    b_fc[0] + seg_off * steps[ax][0],
                                    b_fc[1] + seg_off * steps[ax][1],
                                    b_fc[2] + seg_off * steps[ax][2],
                                )
                                ps = sample_brick(bk, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), ident, demi_off, b_seg)[0]
                                if ps < fc_min:
                                    fc_min = ps
                    op_v[ax] = 0.0 if (phi > 0.0 and phi_r > 0.0 and fc_min <= 0.0) else (s_acc * 0.04)
            op = tuple(op_v)
            if fl_dom <= 0.5:
                chi_new = 0.0
            else:
                inv3 = 1.0 / 3.0
                c_sum = 0.0
                for ix in (0, -1, 1):
                    for iz in (0, -1, 1):
                        for iy in (0, -1, 1):
                            b_raw = (
                                b_center[0] + ix * inv3 * steps[0][0] + iy * inv3 * steps[1][0] + iz * inv3 * steps[2][0],
                                b_center[1] + ix * inv3 * steps[0][1] + iy * inv3 * steps[1][1] + iz * inv3 * steps[2][1],
                                b_center[2] + ix * inv3 * steps[0][2] + iy * inv3 * steps[1][2] + iz * inv3 * steps[2][2],
                            )
                            ph = sample_brick(bk, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), ident, demi_off, b_raw)[0]
                            c_sum += clamp_py(0.5 - ph * inv_d3, 0.0, 1.0)
                chi_new = (c_sum / 27.0) * fl_dom
        c_new = (c[0], c[1], c[2], phi, chi_new, *c[5:14], *op)
        out.append((c_new, d_c))
    return out


def oracle_sk2_stretched_mom_sa_predict(sgrid, dims, cfg, sea, helpers):
    dt = cfg[0]
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nm1 = [shift3d_grid(sgrid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    np1 = [shift3d_grid(sgrid, dims, d) for d in axes]
    nm2 = [shift3d_grid(sgrid, dims, (-2 * d[0], -2 * d[1], -2 * d[2])) for d in axes]
    np2 = [shift3d_grid(sgrid, dims, (2 * d[0], 2 * d[1], 2 * d[2])) for d in axes]
    apply_vel_sponge = helpers["apply_vel_bc_py"]
    hull_body_vel = helpers["hull_body_vel_py"]
    vreman_ratio = helpers["vreman_ratio_py"]

    def _tvd_lw_face(q_l, q_r, dq_pos, dq_neg, u_fn, w_f):
        out_f = []
        for j in range(3):
            pos = u_fn >= 0.0
            q_don = q_l[j] if pos else q_r[j]
            d_up = dq_pos[j] if pos else dq_neg[j]
            d_dn = (q_r[j] - q_l[j]) if pos else (q_l[j] - q_r[j])
            s_up = 1.0 if d_up >= 0.0 else -1.0
            u_v = s_up * d_up
            d_v = max(0.0, s_up * d_dn)
            lim = (2.0 * u_v * d_v) / (u_v + d_v + 1.0e-8)
            out_f.append(q_don + 0.5 * w_f * s_up * lim)
        return out_f

    out = []
    for idx, sc in enumerate(sgrid):
        c, d_c = sc
        alpha, nu_t, bc, phi, chi = c[:5]
        pos = (c[5], c[6], c[7])
        scm1 = [nm1[ax][idx] for ax in range(3)]
        scp1 = [np1[ax][idx] for ax in range(3)]
        scm2 = [nm2[ax][idx] for ax in range(3)]
        scp2 = [np2[ax][idx] for ax in range(3)]
        if bc <= -1.125:
            vel_out = scm1[2][0][8:11] if bc < -1.75 else (0.0, 0.0, 0.0)
            out.append(((alpha, 0.0, bc, phi, chi, *pos, *vel_out, *c[11:17]), d_c))
            continue
        d_min = max(min(d_c), 1.0e-6)
        neg_cut = -0.45 * d_min
        if phi <= neg_cut:
            vel_out = apply_vel_sponge(hull_body_vel(*pos, cfg), phi, bc, *pos, scm1[2][0][8:11], cfg, sea)
            out.append(((alpha, 0.0, bc, phi, chi, *pos, *vel_out, *c[11:17]), d_c))
            continue

        d_vol2 = (d_c[0] * d_c[1] + d_c[1] * d_c[2] + d_c[2] * d_c[0]) / 3.0
        dv = max(cut_cell_vol(d_c), 1.0e-18)
        vel_c = list(c[8:11])
        pore = clamp_py(1.0 - chi, 0.0, 1.0)
        rho_c = rho_of(alpha)
        inv_rho_c = 1.0 / rho_c
        mu_mol = mu_of(alpha)
        nu_mol = mu_mol * inv_rho_c

        am = [_sk_s_act_p(scm1[ax]) for ax in range(3)]
        ap = [_sk_s_act_p(scp1[ax]) for ax in range(3)]
        op_m = [am[ax] * scm1[ax][0][14 + ax] for ax in range(3)]
        op_p = [ap[ax] * c[14 + ax] for ax in range(3)]

        da_sq = trans_pos = trans_diag = d_alpha_dz = 0.0
        mu_eff_sa = mu_mol + rho_c * nu_t
        g_rows = []
        for ax in range(3):
            cm1, cp1 = scm1[ax][0], scp1[ax][0]
            dist_m = max(cut_face_dist(scm1[ax][1][ax], d_c[ax]), 1.0e-12)
            dist_p = max(cut_face_dist(d_c[ax], scp1[ax][1][ax]), 1.0e-12)
            inv_span = 1.0 / max(dist_m + dist_p, 1.0e-12)
            inv_dc = 1.0 / max(d_c[ax], 1.0e-12)
            a_nbr_m, a_nbr_p = cm1[0], cp1[0]
            a_m = lerp_py(alpha, a_nbr_m, op_m[ax])
            a_p = lerp_py(alpha, a_nbr_p, op_p[ax])
            da_d = (a_p - a_m) * inv_span
            da_sq += da_d * da_d
            if ax == 2:
                d_alpha_dz = da_d
            nu_nbr_m, nu_nbr_p = cm1[1], cp1[1]
            mu_eff_m = (mu_of(a_nbr_m) + rho_of(a_nbr_m) * nu_nbr_m) if op_m[ax] > 0.0 else mu_eff_sa
            mu_eff_p = (mu_of(a_nbr_p) + rho_of(a_nbr_p) * nu_nbr_p) if op_p[ax] > 0.0 else mu_eff_sa
            hm_p = (2.0 * mu_eff_sa * mu_eff_p) / (mu_eff_sa + mu_eff_p + 1.0e-12)
            hm_m = (2.0 * mu_eff_m * mu_eff_sa) / (mu_eff_m + mu_eff_sa + 1.0e-12)
            g_m = op_m[ax] * 1.5 * hm_m * (inv_dc * inv_rho_c / dist_m)
            g_p = op_p[ax] * 1.5 * hm_p * (inv_dc * inv_rho_c / dist_p)
            va = vel_c[ax]
            a_upw = a_m if va >= 0.0 else a_p
            w_adv_rho = min(rho_of(a_upw) * inv_rho_c, 1.0)
            a_rate = (op_m[ax] / dist_m if va >= 0.0 else op_p[ax] / dist_p) * (abs(va) * w_adv_rho)
            nu_upw = nu_nbr_m if va >= 0.0 else nu_nbr_p
            trans_pos += g_m * nu_nbr_m + g_p * nu_nbr_p + a_rate * nu_upw
            trans_diag += g_m + g_p + a_rate
            g_rows.append([((cp1[8 + j] - vel_c[j]) * op_p[ax] - (cm1[8 + j] - vel_c[j]) * op_m[ax]) * inv_span for j in range(3)])

        w1 = (g_rows[1][0] - g_rows[0][1]) ** 2
        w2 = (g_rows[2][0] - g_rows[0][2]) ** 2
        w3 = (g_rows[2][1] - g_rows[1][2]) ** 2
        n2_buoy = (9.81 * 998.8 * inv_rho_c) * max(0.0, -d_alpha_dz)
        om2_eff = max(0.0, (w1 + w2 + w3) - n2_buoy / 0.85)
        om_mag = math.sqrt(om2_eff + 1.0e-12)
        s2_v = (
            2.0 * (g_rows[0][0] ** 2 + g_rows[1][1] ** 2 + g_rows[2][2] ** 2)
            + (g_rows[1][0] + g_rows[0][1]) ** 2
            + (g_rows[2][0] + g_rows[0][2]) ** 2
            + (g_rows[2][1] + g_rows[1][2]) ** 2
        )
        f_rot = min(1.0, om2_eff / (s2_v + 1.0e-12))
        nu_vreman = d_vol2 * vreman_ratio(g_rows) * f_rot
        fs_damp = 1.0 / (1.0 + 0.5 * d_vol2 * da_sq)
        nu_cap = max(0.0, 0.08 * (d_min * d_min) / dt - nu_mol)
        u_tau, nu_tw, d_area, _, t_hat = _sk_stretched_spalding_wall(sc, scm1, scp1, cfg, nu_mol, helpers)
        d_des2 = max(d_c) ** 2
        nu_p_c = max(0.0, nu_t)
        chi_sa = nu_p_c / max(nu_mol, 1.0e-12)
        ft2 = 1.2 * math.exp(-0.5 * min(chi_sa * chi_sa, 50.0))
        prod_rate = 0.1355 * (1.0 - ft2) * om_mag * fs_damp
        dest_rate = ((3.2391 / (0.65 * 0.65)) / max(d_des2, 1.0e-12)) * nu_p_c
        nu_raw = (nu_p_c + dt * (max(0.0, prod_rate) * nu_p_c + max(0.0, trans_pos))) / (
            1.0 + dt * (max(0.0, -prod_rate) + dest_rate + max(0.0, trans_diag))
        )
        sgs_floor = min(max(1.0e-6, max(nu_vreman, nu_tw) * fs_damp), nu_cap)
        nu_new = clamp_py(nu_raw, sgs_floor, nu_cap) * pore

        mu_c = mu_mol + rho_c * (nu_new + vof_air_stab_nu_py(alpha, vel_c, d_min))
        adv_tot = [0.0, 0.0, 0.0]
        vf_tot = [0.0, 0.0, 0.0]
        dv_tot = 0.0
        for ax in range(3):
            cm1, cp1 = scm1[ax][0], scp1[ax][0]
            cm2, cp2 = scm2[ax][0], scp2[ax][0]
            op_m2 = _sk_s_act_p(scm2[ax]) * am[ax] * cm2[14 + ax]
            op_p2 = ap[ax] * _sk_s_act_p(scp2[ax]) * cp1[14 + ax]
            inv_dc = 1.0 / max(d_c[ax], 1.0e-12)
            for is_east, nbr, q2, q_opp, op_f, op2, op_opp, d_n in [
                (False, cm1, cm2[8:11], cp1[8:11], op_m[ax], op_m2, op_p[ax], scm1[ax][1][ax]),
                (True, cp1, cp2[8:11], cm1[8:11], op_p[ax], op_p2, op_m[ax], scp1[ax][1][ax]),
            ]:
                if op_f <= 0.0:
                    continue
                q_n = nbr[8:11]
                a_n = nbr[0]
                d_sum = max(d_c[ax] + d_n, 1.0e-12)
                dist_f = 0.5 * d_sum
                w_c, w_n = d_n / d_sum, d_c[ax] / d_sum
                if a_n == alpha:
                    rho_n = rho_c
                    uf = [vel_c[j] * w_c + q_n[j] * w_n for j in range(3)]
                else:
                    rho_n = rho_of(a_n)
                    den = max(rho_c * w_c + rho_n * w_n, 1.0e-12)
                    uf = [(vel_c[j] * (rho_c * w_c) + q_n[j] * (rho_n * w_n)) / den for j in range(3)]
                c3 = min((abs(uf[0]) + abs(uf[1]) + abs(uf[2])) * (dt / dist_f), 1.0)
                u_fn = uf[ax] * op_f
                w_f = (1.0 - c3) * op_f
                if is_east:
                    qf = _tvd_lw_face(vel_c, q_n, [(vel_c[j] - q_opp[j]) * op_opp for j in range(3)], [(q_n[j] - q2[j]) * op2 for j in range(3)], u_fn, w_f)
                else:
                    qf = _tvd_lw_face(q_n, vel_c, [(q_n[j] - q2[j]) * op2 for j in range(3)], [(vel_c[j] - q_opp[j]) * op_opp for j in range(3)], u_fn, w_f)
                mu_n = mu_of(a_n) + rho_n * (nbr[1] + vof_air_stab_nu_py(a_n, q_n, d_n))
                g_f = harm_mean_py(mu_c, mu_n) * op_f / dist_f
                for j in range(3):
                    adv_tot[j] += (((qf[j] - vel_c[j]) * u_fn) if is_east else ((vel_c[j] - qf[j]) * u_fn)) * inv_dc
                    vf_tot[j] += ((q_n[j] - vel_c[j]) * g_f) * inv_dc
                dv_tot += g_f * inv_dc
        denom_visc = 1.0 + max(0.0, (dv_tot * inv_rho_c) * dt - 0.5)
        co3d = (abs(vel_c[0]) / d_c[0] + abs(vel_c[1]) / d_c[1] + abs(vel_c[2]) / d_c[2]) * dt
        denom_adv = 1.0 + max(0.0, co3d - 0.55)
        vel_pred = [vel_c[j] + (vf_tot[j] * (inv_rho_c / denom_visc) - adv_tot[j] / denom_adv) * dt for j in range(3)]
        if d_area > 0.0:
            sc_w = -(u_tau * u_tau) * d_area * dt / dv
            vel_pred = [vel_pred[j] + t_hat[j] * sc_w for j in range(3)]
        vel_out = apply_vel_sponge(vel_pred, phi, bc, *pos, scm1[2][0][8:11], cfg, sea)
        out.append(((alpha, nu_new, bc, phi, chi, *pos, *vel_out, *c[11:17]), d_c))
    return out


def oracle_sk3_stretched_prgh_rhs_init(sgrid, dims, cfg, sea, helpers):
    dt, dx_ref = cfg[0], cfg[1]
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nm1 = [shift3d_grid(sgrid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    np1 = [shift3d_grid(sgrid, dims, d) for d in axes]
    not_wall = helpers["not_wall_of"]
    hull_body_vel = helpers["hull_body_vel_py"]
    stokes_wave = helpers["stokes_wave_py"]
    gz_of = helpers["gz_of"]

    out = []
    for i, (c, d_c) in enumerate(sgrid):
        bc, phi = c[2], c[3]
        neg_cut = -0.45 * min(d_c)
        if bc <= -1.125 or phi <= neg_cut:
            out.append(((*c[:11], 0.0, 0.0, 0.0, *c[14:17]), d_c))
            continue
        alpha_c = c[0]
        rho_c = rho_of(alpha_c)
        gz_c = gz_of(c[7])
        div_q = 0.0
        for ax in range(3):
            scm, scp = nm1[ax][i], np1[ax][i]
            cm, cp = scm[0], scp[0]
            d_m, d_ax, d_p = scm[1][ax], d_c[ax], scp[1][ax]
            nw_p, nw_m = not_wall(cp[2]), not_wall(cm[2])
            op_p = _sk_s_act_p(scp) * c[14 + ax]
            op_m = _sk_s_act_p(scm) * cm[14 + ax]
            hap_p, hap_m = nw_p - op_p, nw_m - op_m

            def _flx(nbr, op, d_n, is_east):
                if op <= 0.0:
                    return 0.0
                d_sum = max(d_ax + d_n, 1.0e-12)
                dist_f = 0.5 * d_sum
                a_n = nbr[0]
                buoy = 0.0
                if a_n != alpha_c:
                    rho_n = rho_of(a_n)
                    d_rho = (rho_n - rho_c) if is_east else (rho_c - rho_n)
                    gz_f = (d_n * gz_c + d_ax * gz_of(nbr[7])) / d_sum
                    buoy = (dt / dist_f) * ((2.0 / (rho_c + rho_n)) * op) * gz_f * d_rho
                u_f = (d_n * c[8 + ax] + d_ax * nbr[8 + ax]) / d_sum
                return u_f * op + buoy

            uf_p = _flx(cp, op_p, d_p, True)
            uf_m = _flx(cm, op_m, d_m, False)
            hull_diff = 0.0
            if hap_p > 0.0 or hap_m > 0.0:
                ubc = hull_body_vel(c[5], c[6], c[7], cfg)[ax]
                hp = hap_p * cut_face_interp(ubc, hull_body_vel(cp[5], cp[6], cp[7], cfg)[ax], d_ax, d_p) if hap_p > 0.0 else 0.0
                hm = hap_m * cut_face_interp(hull_body_vel(cm[5], cm[6], cm[7], cfg)[ax], ubc, d_m, d_ax) if hap_m > 0.0 else 0.0
                hull_diff = hp - hm
            div_q += cut_face_area(d_c, ax) * ((uf_p - uf_m) + hull_diff)
        rhs_new = div_q / max(dt * dx_ref, 1.0e-18)
        p_rgh = c[11]
        if bc > 0.0:
            sp_in = min(bc, 1.0)
            _, _, _, p_w = stokes_wave(c[5], c[6], c[7], cfg, sea, sp_in)
            p_clean = lerp_py(p_rgh, p_w, sp_in)
        elif bc < 0.0:
            p_clean = p_rgh * (1.0 - min(-bc, 1.0))
        else:
            p_clean = p_rgh
        out.append(((*c[:11], p_clean, p_clean, rhs_new, *c[14:17]), d_c))
    return out


def _sk4_stretched_system_py(sgrid, dims, cfg, sea, helpers, eps_reg):
    dx_ref = cfg[1]
    omega_eff = max((1.0 + cfg[5]) * cfg[4], 0.1)
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nm1 = [shift3d_grid(sgrid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    np1 = [shift3d_grid(sgrid, dims, d) for d in axes]
    sp_in_of = helpers["sp_in_of"]
    sp_out_of = helpers["sp_out_of"]
    stokes_wave = helpers["stokes_wave_py"]

    active, bx_a, by_a, bz_a, dex_a, b0, p0 = [], [], [], [], [], [], []
    for i, sc in enumerate(sgrid):
        c, d_c = sc
        bc = c[2]
        alpha_c = c[0]
        rho_c = rho_of(alpha_c)
        inv_rho_c = 1.0 / rho_c
        act_p = _sk_s_act_p(sc)
        f_ax = []
        for ax in range(3):
            scm, scp = nm1[ax][i], np1[ax][i]
            cm, cp = scm[0], scp[0]
            area_f = cut_face_area(d_c, ax)
            op_m = act_p * _sk_s_act_p(scm) * cm[14 + ax]
            op_p = act_p * _sk_s_act_p(scp) * c[14 + ax]
            bm = ((inv_rho_c if cm[0] == alpha_c else 2.0 / (rho_c + rho_of(cm[0]))) * op_m * cut_face_geom_factor(area_f, cut_face_dist(scm[1][ax], d_c[ax]), dx_ref)) if op_m > 0.0 else 0.0
            bp = ((inv_rho_c if cp[0] == alpha_c else 2.0 / (rho_c + rho_of(cp[0]))) * op_p * cut_face_geom_factor(area_f, cut_face_dist(d_c[ax], scp[1][ax]), dx_ref)) if op_p > 0.0 else 0.0
            f_ax.append((bm, bp))
        bx, by, bz = f_ax
        b_sum = bx[0] + bx[1] + by[0] + by[1] + bz[0] + bz[1]
        ac = 1.0 if (bc > -1.125 and c[3] > -0.45 * min(d_c) and b_sum > 0.0) else 0.0
        w_in = 0.5 * sp_in_of(bc)
        w_out = 0.5 * sp_out_of(bc)
        w = w_in + w_out
        d_ex = ac * (w / ((1.0 - w) * omega_eff)) * (b_sum + eps_reg)
        if ac > 0.5 and w_in > 0.0:
            _, _, _, p_w = stokes_wave(c[5], c[6], c[7], cfg, sea, min(bc, 1.0))
            r_wav = d_ex * p_w
        else:
            r_wav = 0.0
        active.append(ac)
        bx_a.append(bx); by_a.append(by); bz_a.append(bz); dex_a.append(d_ex)
        b0.append((-c[13] + r_wav) * ac)
        p0.append(c[11] * ac)
    return active, bx_a, by_a, bz_a, dex_a, b0, p0


def oracle_sk4_stretched_prgh_mg(sgrid, dims, cfg, sea, helpers):
    active, bx_a, by_a, bz_a, dex_a, b0, p0 = _sk4_stretched_system_py(sgrid, dims, cfg, sea, helpers, 0.0)
    p_sol, _, _ = helpers["cut_mg_solve_periodic_5s_py"](active, bx_a, by_a, bz_a, dex_a, b0, p0, dims)
    return [
        ((*c[:11], p_sol[i] * active[i], c[11], c[13], *c[14:17]), d_c)
        for i, (c, d_c) in enumerate(sgrid)
    ]


def oracle_sk4_stretched_prgh_poisson_pcg(sgrid, dims, cfg, sea, helpers):
    eps_reg = 1.0e-12
    active, bx_a, by_a, bz_a, dex_a, b0, _ = _sk4_stretched_system_py(sgrid, dims, cfg, sea, helpers, eps_reg)
    p_sol, active_eff = _solve_pcg_direct_periodic(active, bx_a, by_a, bz_a, dex_a, b0, dims, eps_reg)
    return [
        ((*c[:11], float(p_sol[i]) * active_eff[i], c[11], c[13], *c[14:17]), d_c)
        for i, (c, d_c) in enumerate(sgrid)
    ]


def oracle_sk5_stretched_vel_correct(sgrid, dims, cfg, sea, helpers):
    dt = cfg[0]
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nm1 = [shift3d_grid(sgrid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    np1 = [shift3d_grid(sgrid, dims, d) for d in axes]
    apply_vel_sponge = helpers["apply_vel_bc_py"]
    hull_body_vel = helpers["hull_body_vel_py"]
    gz_of = helpers["gz_of"]

    out = []
    for i, (c, d_c) in enumerate(sgrid):
        bc, phi = c[2], c[3]
        pos = (c[5], c[6], c[7])
        zm_vel = nm1[2][i][0][8:11]
        if bc <= -1.125:
            vel_out = zm_vel if bc < -1.75 else (0.0, 0.0, 0.0)
            out.append(((*c[:8], *vel_out, *c[11:17]), d_c))
            continue
        if phi <= -0.45 * min(d_c):
            vel_out = apply_vel_sponge(hull_body_vel(*pos, cfg), phi, bc, *pos, zm_vel, cfg, sea)
            out.append(((*c[:8], *vel_out, *c[11:17]), d_c))
            continue
        alpha_c = c[0]
        rho_c = rho_of(alpha_c)
        inv_rho_c = 1.0 / rho_c
        gz_c = gz_of(c[7])
        p_rgh = c[11]
        v_corr = []
        for ax in range(3):
            scm, scp = nm1[ax][i], np1[ax][i]
            cm, cp = scm[0], scp[0]
            d_m, d_ax, d_p = scm[1][ax], d_c[ax], scp[1][ax]
            op_p = _sk_s_act_p(scp) * c[14 + ax]
            op_m = _sk_s_act_p(scm) * cm[14 + ax]

            def _grad(nbr, op, d_n, is_east):
                if op <= 0.0:
                    return 0.0
                d_sum = max(d_ax + d_n, 1.0e-12)
                dist_f = 0.5 * d_sum
                dp = (nbr[11] - p_rgh) if is_east else (p_rgh - nbr[11])
                if nbr[0] == alpha_c:
                    return (inv_rho_c * op) * dp / dist_f
                rho_n = rho_of(nbr[0])
                d_rho = (rho_n - rho_c) if is_east else (rho_c - rho_n)
                gz_f = (d_n * gz_c + d_ax * gz_of(nbr[7])) / d_sum
                return ((2.0 / (rho_c + rho_n)) * op) * (dp - gz_f * d_rho) / dist_f

            gp_p = _grad(cp, op_p, d_p, True)
            gp_m = _grad(cm, op_m, d_m, False)
            op_sum = op_p + op_m
            raw = dt * (gp_p + gp_m)
            delta = (0.5 * raw) if op_sum == 2.0 else (raw / op_sum if op_sum > 1e-6 else 0.0)
            u_cap = 2.5 * d_ax / max(dt, 1.0e-12)
            v_corr.append(clamp_py(c[8 + ax] - delta, -u_cap, u_cap))
        vel_out = apply_vel_sponge(v_corr, phi, bc, *pos, zm_vel, cfg, sea)
        out.append(((*c[:8], *vel_out, *c[11:17]), d_c))
    return out


def oracle_sk5_stretched_vof_vel_step(sgrid, dims, cfg, sea, helpers):
    dt, dx_ref, _, c_alpha = cfg[0], cfg[1], cfg[2], cfg[3]
    dx_ref3 = max(dx_ref ** 3, 1.0e-18)
    w_cic = clamp_py(c_alpha, 0.0, 1.0)
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nm1 = [shift3d_grid(sgrid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    np1 = [shift3d_grid(sgrid, dims, d) for d in axes]
    gz_of = helpers["gz_of"]
    sk_vol_frac = helpers["sk_cell_vol_frac"]
    stokes_eta = helpers["stokes_eta_py"]

    n = len(sgrid)
    dxyz_list = [sc[1] for sc in sgrid]
    vol_cell = [cut_cell_vol(d) / dx_ref3 for d in dxyz_list]
    vol_eff = [sk_vol_frac(sc[0][4]) * vol_cell[i] for i, sc in enumerate(sgrid)]
    opq_axes = [[], [], []]
    for i, sc_l in enumerate(sgrid):
        c_l, d_l = sc_l
        act_l = _sk_s_act_vof(sc_l)
        for ax in range(3):
            sc_r = np1[ax][i]
            c_r, d_r = sc_r
            op = act_l * _sk_s_act_vof(sc_r) * c_l[14 + ax]
            q = projected_stretched_face_flux_full_py(
                c_l[0], c_r[0], c_l[8 + ax], c_r[8 + ax], c_l[11], c_r[11], gz_of(c_l[7]), gz_of(c_r[7]),
                d_l[ax], d_r[ax], cut_face_area(d_l, ax), op, dt, dx_ref,
            ) if op > 0.0 else 0.0
            opq_axes[ax].append((op, q))

    v_p1 = [shift3d_grid(vol_cell, dims, d) for d in axes]
    max_co = 0.0
    for i in range(n):
        for ax in range(3):
            max_co = max(max_co, abs(opq_axes[ax][i][1]) / max(min(vol_cell[i], v_p1[ax][i]), 1.0e-12))
    n_sub = vof_adaptive_subcycles_py(max_co)
    inv_n = 1.0 / float(n_sub)

    body_cut = []
    for i, (c, d_c) in enumerate(sgrid):
        neg_cut = -0.45 * min(d_c)
        if c[2] > -1.125 and c[3] > neg_cut:
            is_cut = c[4] > 0.0
            for ax in range(3):
                cm, dm = nm1[ax][i]
                cp, dp = np1[ax][i]
                if (cm[2] > -1.125 and (cm[3] <= -0.45 * min(dm) or cm[14 + ax] < 1.0)) or (
                    cp[2] > -1.125 and (cp[3] <= -0.45 * min(dp) or c[14 + ax] < 1.0)
                ):
                    is_cut = True
            body_cut.append(1.0 if is_cut else 0.0)
        else:
            body_cut.append(0.0)

    a_cur = [sc[0][0] for sc in sgrid]
    for _ in range(n_sub):
        div_v = cicsam_stretched_mules_div_py(a_cur, dxyz_list, vol_cell, vol_eff, opq_axes, dims, w_cic, inv_n, body_cut=body_cut)
        a_xm = shift3d_grid(a_cur, dims, (-1, 0, 0))
        a_xp = shift3d_grid(a_cur, dims, (1, 0, 0))
        a_ym = shift3d_grid(a_cur, dims, (0, -1, 0))
        a_yp = shift3d_grid(a_cur, dims, (0, 1, 0))
        a_next = []
        for i, (c, d_c) in enumerate(sgrid):
            bc = c[2]
            if bc <= -1.125:
                a_next.append(0.0)
                continue
            neg_cut = -0.45 * min(d_c)
            dz_c = max(d_c[2], 1.0e-6)
            if c[3] <= neg_cut:
                w_xy = num_xy = 0.0
                for a_n, sc_n in [(a_xm[i], nm1[0][i]), (a_xp[i], np1[0][i]), (a_ym[i], nm1[1][i]), (a_yp[i], np1[1][i])]:
                    w = _sk_s_act_vof(sc_n) * clamp_py(1.0 - sc_n[0][4], 0.0, 1.0)
                    w_xy += w
                    num_xy += w * a_n
                a_ext = num_xy / w_xy if w_xy > 1.0e-5 else clamp_py(0.5 - c[7] / dz_c, 0.0, 1.0)
            else:
                a_ext = clamp_py(a_cur[i] - div_v[i] / max(vol_eff[i], 1.0e-12), 0.0, 1.0)
            if bc > 0.0:
                sp_in = min(bc, 1.0)
                eta = stokes_eta(c[5], c[6], cfg, sea)
                a_sp = lerp_py(a_ext, clamp_py(0.5 + (eta - c[7]) / dz_c, 0.0, 1.0), sp_in)
            elif bc < 0.0:
                sp_out = min(-bc, 1.0)
                a_sp = lerp_py(a_ext, clamp_py(0.5 - c[7] / dz_c, 0.0, 1.0), sp_out)
            else:
                a_sp = a_ext
            a_next.append(clamp_py(a_sp, 0.0, 1.0))
        a_cur = a_next

    vel_cells = oracle_sk5_stretched_vel_correct(sgrid, dims, cfg, sea, helpers)
    out = []
    for i, ((c, d_c), (cv, _)) in enumerate(zip(sgrid, vel_cells)):
        a_new = a_cur[i]
        p_old = c[11]
        if c[2] <= -1.125 or c[3] <= -0.45 * min(d_c):
            p_warm = 0.0
        elif a_new != c[0]:
            p_warm = p_old + (rho_of(a_new) - rho_of(c[0])) * gz_of(c[7])
        else:
            p_warm = p_old
        out.append(((a_new, c[1], c[2], c[3], c[4], c[5], c[6], c[7], *cv[8:11], p_warm, p_old, c[13], *c[14:17]), d_c))
    return out


def oracle_sk6_stretched_forces_moments(sgrid, dims, cfg, helpers):
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nm1 = [shift3d_grid(sgrid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    np1 = [shift3d_grid(sgrid, dims, d) for d in axes]
    not_wall = helpers["not_wall_of"]
    gz_of = helpers["gz_of"]
    sk_vol_frac = helpers["sk_cell_vol_frac"]
    cg = (cfg[18], cfg[19], cfg[20])

    a_eff = []
    for i, (c, d_c) in enumerate(sgrid):
        if c[3] > -0.45 * min(d_c):
            a_eff.append(c[0])
        else:
            w_xy = num_xy = 0.0
            for sc_n in (nm1[0][i], np1[0][i], nm1[1][i], np1[1][i]):
                w = _sk_s_act_vof(sc_n) * clamp_py(1.0 - sc_n[0][4], 0.0, 1.0)
                w_xy += w
                num_xy += w * sc_n[0][0]
            a_eff.append(num_xy / w_xy if w_xy > 1.0e-6 else c[0])
    a_eff_zp = shift3d_grid(a_eff, dims, (0, 0, 1))

    water_vol = mix_ke = 0.0
    f_tot = [0.0, 0.0, 0.0]
    m_tot = [0.0, 0.0, 0.0]
    for i, sc in enumerate(sgrid):
        c, d_c = sc
        bc = c[2]
        if bc <= -1.125:
            continue
        neg_cut = -0.45 * min(d_c)
        area_x, area_y, area_z = d_c[1] * d_c[2], d_c[0] * d_c[2], d_c[0] * d_c[1]
        dv = cut_cell_vol(d_c)
        phi, chi = c[3], c[4]
        pos = (c[5], c[6], c[7])
        scm1 = [nm1[ax][i] for ax in range(3)]
        scp1 = [np1[ax][i] for ax in range(3)]
        gz_c = gz_of(pos[2])
        gzf_zp = cut_face_interp(gz_c, gz_of(scp1[2][0][7]), d_c[2], scp1[2][1][2])
        gzf_zm = cut_face_interp(gz_of(scm1[2][0][7]), gz_c, scm1[2][1][2], d_c[2])
        ae_c, ae_zp = a_eff[i], a_eff_zp[i]

        if phi <= neg_cut:
            rho_ec = rho_of(ae_c)
            nw_zp = not_wall(scp1[2][0][2])
            fz_if = area_z * nw_zp * gzf_zp * (rho_of(ae_zp) - rho_ec) if (nw_zp > 0.0 and ae_zp != ae_c) else 0.0
            fz_b = rho_ec * 9.81 * chi * dv if chi > 0.0 else 0.0
            w_zm, w_zp = 1.0 - not_wall(scm1[2][0][2]), 1.0 - nw_zp
            fz_ct = area_z * rho_ec * (w_zm * gzf_zm - w_zp * gzf_zp) if (w_zm > 0.0 or w_zp > 0.0) else 0.0
            df = [0.0, 0.0, fz_if + fz_b + fz_ct]
        else:
            alpha = c[0]
            vel = c[8:11]
            p_rgh = c[11]
            vf = sk_vol_frac(chi)
            rho_c = rho_of(alpha)
            water_vol += vf * alpha * dv
            mix_ke += 0.5 * rho_c * vf * (vel[0] ** 2 + vel[1] ** 2 + vel[2] ** 2) * dv

            op_m = [_sk_s_act_p(scm1[ax]) * scm1[ax][0][14 + ax] for ax in range(3)]
            op_p = [_sk_s_act_p(scp1[ax]) * c[14 + ax] for ax in range(3)]
            nw_m = [1.0 if op_m[ax] > 0.0 else not_wall(scm1[ax][0][2]) for ax in range(3)]
            nw_p = [1.0 if op_p[ax] > 0.0 else not_wall(scp1[ax][0][2]) for ax in range(3)]
            w_m = [1.0 - nw_m[ax] for ax in range(3)]
            w_p = [1.0 - nw_p[ax] for ax in range(3)]
            dop = [(op_m[ax] + w_m[ax] * scm1[ax][0][14 + ax]) - (op_p[ax] + w_p[ax] * c[14 + ax]) for ax in range(3)]
            p_tot = p_rgh - rho_c * gz_c
            fx_p = area_x * dop[0] * p_tot if dop[0] != 0.0 else 0.0
            fy_p = area_y * dop[1] * p_tot if dop[1] != 0.0 else 0.0
            fz_d = area_z * dop[2] * p_rgh
            op_blk_zp = nw_p[2] - op_p[2]
            fz_if = area_z * op_blk_zp * gzf_zp * (rho_of(ae_zp) - rho_of(ae_c)) if (op_blk_zp != 0.0 and ae_zp != ae_c) else 0.0
            fz_b = rho_of(ae_c) * 9.81 * chi * dv if chi > 0.0 else 0.0
            fz_ct = area_z * rho_of(ae_c) * (w_m[2] * (1.0 - scm1[2][0][16]) * gzf_zm - w_p[2] * (1.0 - c[16]) * gzf_zp) if (w_m[2] > 0.0 or w_p[2] > 0.0) else 0.0
            df_sh = [0.0, 0.0, 0.0]
            if phi > 0.0:
                u_tau, _, d_area, _, t_hat = _sk_stretched_spalding_wall(sc, scm1, scp1, cfg, mu_of(alpha) / rho_c, helpers)
                if d_area > 0.0:
                    sc_sh = rho_c * (u_tau * u_tau) * d_area
                    df_sh = [t_hat[j] * sc_sh for j in range(3)]
            df = [fx_p + df_sh[0], fy_p + df_sh[1], fz_d + fz_if + fz_b + fz_ct + df_sh[2]]

        rx, ry, rz = pos[0] - cg[0], pos[1] - cg[1], pos[2] - cg[2]
        dm = [ry * df[2] - rz * df[1], rz * df[0] - rx * df[2], rx * df[1] - ry * df[0]]
        for j in range(3):
            f_tot[j] += df[j]
            m_tot[j] += dm[j]
    return (water_vol, mix_ke, f_tot[0], f_tot[1], f_tot[2], m_tot[0], m_tot[1], m_tot[2])


# ============================================================================
# Stretched `k-omega SST` & Consistent `MYC-PLIC` Oracles (`#209`)
# ============================================================================

def _sst_tanh_pos_py(x: float) -> float:
    xc = clamp_py(x, 0.0, 12.0)
    em = math.exp(-2.0 * xc)
    return (1.0 - em) / (1.0 + em)


def _sst_freestream_init_py(u_ref: float, nu_mol: float):
    u_eff = max(abs(u_ref), 0.25)
    k_inf = max(1.5 * (0.01 * u_eff) ** 2, 1.0e-6)
    w_inf = clamp_py(k_inf / (0.1 * max(nu_mol, 1.0e-12)), 1.0, 1.0e5)
    return (k_inf, w_inf)


def _sst_step_cell_py(
    k_in, w_in, y_wall, g_rows, grad_a_sq,
    lap_k, lap_w, adv_k, adv_w, gkw,
    nu_mol, u_tau, nu_tw, has_wall,
    d_fs, dt, nu_cap, lam2=0.05, fs_damp=4.0, gamma_eff=1.0,
):
    beta_star, sqrt_bs, a1, kappa = 0.09, 0.3, 0.31, 0.41
    sk1, sk2, sw1, sw2 = 0.85, 1.0, 0.5, 0.856
    b1, b2, g1, g2 = 0.075, 0.0828, 5.0 / 9.0, 0.44
    k_min, w_min, w_max = 1.0e-8, 1.0e-3, 1.0e6
    k_cur = max(k_in, k_min)
    w_cur = clamp_py(w_in, w_min, w_max)
    r0, r1, r2 = g_rows
    s2 = 2.0 * (r0[0] ** 2 + r1[1] ** 2 + r2[2] ** 2) + (r1[0] + r0[1]) ** 2 + (r2[0] + r0[2]) ** 2 + (r2[1] + r1[2]) ** 2
    om2 = (r1[0] - r0[1]) ** 2 + (r2[0] - r0[2]) ** 2 + (r2[1] - r1[2]) ** 2
    s_mag = math.sqrt(s2 + 1.0e-12)

    y = max(y_wall, 1.0e-6)
    y2 = y * y
    np_ = max(nu_mol, 1.0e-12)
    sk_cur = math.sqrt(max(k_cur, 1.0e-12))
    cd = max(2.0 * sw2 * gkw / max(w_cur, 1.0e-6), 1.0e-10)
    tv = 500.0 * np_ / (y2 * max(w_cur, 1.0e-6))
    arg1 = min(min(max(sk_cur / (beta_star * max(w_cur, 1.0e-6) * y), tv), 4.0 * sw2 * max(k_cur, 1.0e-12) / (cd * y2)), 10.0)
    a1sq = arg1 * arg1
    f1 = _sst_tanh_pos_py(a1sq * a1sq)
    arg2 = min(max(2.0 * sk_cur / (beta_star * max(w_cur, 1.0e-6) * y), tv), 10.0)
    f2 = _sst_tanh_pos_py(arg2 * arg2)

    sk = sk2 + f1 * (sk1 - sk2)
    sw = sw2 + f1 * (sw1 - sw2)
    beta = b2 + f1 * (b1 - b2)
    gamma = g2 + f1 * (g1 - g2)

    def _ev(k_v, w_v, f2_v):
        kp = max(k_v, 0.0)
        wp = max(w_v, 1.0e-6)
        if lam2 > 0.0:
            pr = min(s2 / (om2 + 1.0e-10 * s2 + 1.0e-12), 1.0e6)
            wlf = (lam2 * (b2 / (beta_star * g2))) * pr * wp
        else:
            wlf = 0.0
        weff = max(wp, wlf)
        denom = max(max(a1 * weff, s_mag * f2_v), 1.0e-12)
        return (a1 * kp) / denom, weff

    nut_cur, weff = _ev(k_cur, w_cur, f2)
    nut_cur = min(nut_cur, nu_cap)
    dfs2 = d_fs * d_fs
    a_int = clamp_py(max(fs_damp, 0.0) * grad_a_sq * dfs2, 0.0, 1.0) ** 2
    w_tgt = min(600.0 * np_ / (b1 * max(dfs2, 1.0e-12)), 1.0e4)
    s_fs_w = a_int * beta * w_tgt * w_tgt
    w_dest_ref = max(w_cur, a_int * w_tgt)

    g_eff = clamp_py(gamma_eff, 0.0, 1.0)
    use_trans = g_eff < 1.0
    pk_raw = min(nut_cur * s2, 10.0 * beta_star * k_cur * w_cur)
    pk = (g_eff * pk_raw) if use_trans else pk_raw
    pw = gamma * min(s2, 10.0 * beta_star * w_cur * max(weff, s_mag * f2 / a1))
    cd_term = (2.0 * (1.0 - f1) * sw2 * gkw) / w_cur
    cd_pos, cd_neg = max(cd_term, 0.0), max(-cd_term, 0.0)
    nd_k = min(nu_mol + sk * nut_cur, nu_cap)
    nd_w = min(nu_mol + sw * nut_cur, nu_cap)
    k_free = clamp_py(max(k_cur + dt * (pk + nd_k * lap_k - adv_k), k_min) / (1.0 + dt * beta_star * w_cur), k_min, 100.0)
    w_free = clamp_py(max(w_cur + dt * (pw + cd_pos + nd_w * lap_w - adv_w + s_fs_w), w_min) / (1.0 + dt * (beta * w_dest_ref + cd_neg / w_cur)), w_min, w_max)
    if has_wall > 0.5:
        ut = max(u_tau, 0.0)
        w_vis = 6.0 * np_ / (b1 * y2)
        w_log = ut / (sqrt_bs * kappa * y)
        w_wall = math.hypot(w_vis, w_log)
        f_log = (w_log / max(w_wall, 1.0e-12)) ** 2
        k_wall = (ut * ut / sqrt_bs) * f_log
        k_wall_eff = (g_eff * k_wall) if use_trans else k_wall
        k_new = clamp_py(k_free * (1.0 - f_log) + k_wall_eff, k_min, 100.0)
        w_new = clamp_py(w_wall, w_min, w_max)
    else:
        k_new, w_new = k_free, w_free
    arg2_new = min(max(2.0 * math.sqrt(max(k_new, 1.0e-12)) / (beta_star * max(w_new, 1.0e-6) * y), 500.0 * np_ / (y2 * max(w_new, 1.0e-6))), 10.0)
    f2_new = _sst_tanh_pos_py(arg2_new * arg2_new)
    nut_sst, _ = _ev(k_new, w_new, f2_new)
    nut_raw = max(nut_sst, nu_tw) if has_wall > 0.5 else nut_sst
    return (k_new, w_new), clamp_py(nut_raw, 0.0, nu_cap)


def _rkw_py(kv, kinf):
    return kv if (kv[0] > 0.0 and kv[1] > 0.0) else kinf


def _if_sdf_stretched_sst_core_py(sgrid, kw_in, dims, cfg, helpers, include_adv: bool, gt_in=None, tu_inf: float = 0.0, use_cav: bool = False, apg_scale: float = 0.0):
    dt, _, u_inf, _, _, _ = cfg
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nm1 = [shift3d_grid(sgrid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    np1 = [shift3d_grid(sgrid, dims, d) for d in axes]
    nm2 = [shift3d_grid(sgrid, dims, (-2 * d[0], -2 * d[1], -2 * d[2])) for d in axes]
    np2 = [shift3d_grid(sgrid, dims, (2 * d[0], 2 * d[1], 2 * d[2])) for d in axes]
    kw_m1 = [shift3d_grid(kw_in, dims, (-d[0], -d[1], -d[2])) for d in axes]
    kw_p1 = [shift3d_grid(kw_in, dims, d) for d in axes]
    if gt_in is not None:
        gt_m1 = [shift3d_grid(gt_in, dims, (-d[0], -d[1], -d[2])) for d in axes]
        gt_p1 = [shift3d_grid(gt_in, dims, d) for d in axes]
    else:
        gt_m1 = gt_p1 = None
    gt_def = (1.0, 0.0) if tu_inf <= 0.0 else (0.0, 0.0)
    out_gt = []
    sdf_open_bin = helpers["sdf_face_open_bin_py"]
    sdf_is_cut = helpers["sdf_face_is_body_cut_py"]
    spalding_probe = helpers["if_sdf_spalding_from_probe_py"]
    not_solid = helpers["not_solid_of"]
    spalding_wall = helpers["spalding_axis_wall_stress_py"]

    out_grid, out_kw = [], []
    for idx, sc in enumerate(sgrid):
        c, d_c = sc
        alpha, _, gz, bc, phi, chi = c[:6]
        scm1 = [nm1[ax][idx] for ax in range(3)]
        scp1 = [np1[ax][idx] for ax in range(3)]
        scm2 = [nm2[ax][idx] for ax in range(3)]
        scp2 = [np2[ax][idx] for ax in range(3)]
        if bc <= -0.5:
            vel_out = scm1[2][0][6:9] if bc < -1.75 else (0.0, 0.0, 0.0)
            out_grid.append(((alpha, 0.0, gz, bc, phi, chi, *vel_out, *c[9:15]), d_c))
            out_kw.append((0.0, 0.0))
            out_gt.append(gt_def)
            continue
        if phi <= 0.0:
            out_grid.append(((alpha, 0.0, gz, bc, phi, chi, 0.0, 0.0, 0.0, *c[9:15]), d_c))
            out_kw.append((0.0, 0.0))
            out_gt.append(gt_def)
            continue

        d_min = max(min(d_c), 1.0e-6)
        d_min2 = d_min * d_min
        vel_c = list(c[6:9])
        rho_c = rho_of(alpha)
        mu_mol = mu_of(alpha)
        inv_rho_c = 1.0 / rho_c
        nu_mol = mu_mol * inv_rho_c
        nu_cap = max(0.0, 0.08 * d_min2 / dt - nu_mol)
        kw_inf = _sst_freestream_init_py(u_inf, nu_mol)
        k_c, w_c = _rkw_py(kw_in[idx], kw_inf)

        phi2_m = [scm2[ax][0][4] for ax in range(3)]
        phi2_p = [scp2[ax][0][4] for ax in range(3)]
        n_hat, d_area, u_m_eff, u_p_eff, u_ref = _if_sdf_stretched_gcibm_prep_py(
            sgrid, dims, idx, sc, scm1, scp1, phi2_m, phi2_p, True, helpers,
        )

        da_axes = []
        lap_k = lap_w = adv_k = adv_w = gkw = 0.0
        g_rows = []
        for ax in range(3):
            cm1, cp1 = scm1[ax][0], scp1[ax][0]
            op_m = sdf_open_bin(cm1, cm1[12 + ax])
            op_p = sdf_open_bin(cp1, c[12 + ax])
            cut_m = sdf_is_cut(cm1, cm1[12 + ax])
            cut_p = sdf_is_cut(cp1, c[12 + ax])
            dist_m = max(cut_face_dist(scm1[ax][1][ax], d_c[ax]), 1.0e-12)
            dist_p = max(cut_face_dist(d_c[ax], scp1[ax][1][ax]), 1.0e-12)
            inv_span = 1.0 / max(dist_m + dist_p, 1.0e-12)
            inv_dc = 1.0 / max(d_c[ax], 1.0e-12)
            a_m = lerp_py(alpha, cm1[0], op_m)
            a_p = lerp_py(alpha, cp1[0], op_p)
            da_axes.append(((a_p - a_m) * inv_span) ** 2)

            kw_m = _rkw_py(kw_m1[ax][idx], kw_inf)
            kw_p = _rkw_py(kw_p1[ax][idx], kw_inf)
            k_m = lerp_py(k_c, kw_m[0], op_m)
            k_p = lerp_py(k_c, kw_p[0], op_p)
            w_ml = lerp_py(w_c, kw_m[1], op_m)
            w_pl = lerp_py(w_c, kw_p[1], op_p)
            lap_k += ((k_p - k_c) / dist_p - (k_c - k_m) / dist_m) * inv_dc
            lap_w += ((w_pl - w_c) / dist_p - (w_c - w_ml) / dist_m) * inv_dc
            va = vel_c[ax]
            adv_k += ((k_c - k_m) / dist_m if va >= 0.0 else (k_p - k_c) / dist_p) * va
            adv_w += ((w_c - w_ml) / dist_m if va >= 0.0 else (w_pl - w_c) / dist_p) * va
            gkw += ((k_p - k_m) * inv_span) * ((w_pl - w_ml) * inv_span)
            v_m = u_m_eff[ax] if (op_m > 0.0 or cut_m) else vel_c
            v_p = u_p_eff[ax] if (op_p > 0.0 or cut_p) else vel_c
            g_rows.append([(v_p[j] - v_m[j]) * inv_span for j in range(3)])

        grad_a_sq = sum(da_axes)
        d_fs2 = max((da_axes[0] * d_c[0] ** 2 + da_axes[1] * d_c[1] ** 2 + da_axes[2] * d_c[2] ** 2) / grad_a_sq, d_min2) if grad_a_sq > 1.0e-12 else d_min2
        d_fs = math.sqrt(d_fs2)
        d_norm = max(cut_wall_normal_width(n_hat, d_c), d_min)
        d_wall = max(math.sqrt((n_hat[0] * d_c[0]) ** 2 + (n_hat[1] * d_c[1]) ** 2 + (n_hat[2] * d_c[2]) ** 2), d_min)
        if apg_scale > 0.0:
            u_tau, nu_tw, t_hat = _if_sdf_stretched_spalding_apg_probe_py(
                sc, scm1, scp1, phi, u_ref, n_hat, d_area, d_norm, rho_c, nu_mol, apg_scale, helpers
            )
            gamma_sst = 1.0
        elif gt_in is not None:
            import trans_oracle as to
            d_m = [scm1[ax][1][ax] for ax in range(3)]
            d_p = [scp1[ax][1][ax] for ax in range(3)]
            dist_m = [cut_face_dist(d_m[ax], d_c[ax]) for ax in range(3)]
            dist_p = [cut_face_dist(d_c[ax], d_p[ax]) for ax in range(3)]
            if tu_inf > 0.0 and d_area > 0.0 and alpha >= 0.5:
                gt_up_wall, r_up_wall = to.if_sdf_trans_upwind_octant_py(
                    sgrid, gt_in, dims, idx, c,
                    [scm1[ax][0] for ax in range(3)], [scp1[ax][0] for ax in range(3)],
                    [gt_m1[ax][idx] for ax in range(3)], [gt_p1[ax][idx] for ax in range(3)],
                    u_ref, n_hat, dist_m, dist_p,
                )
            else:
                gt_up_wall, r_up_wall = (0.0, 0.0), 0.0
            gt_out, gamma_sst, u_tau, nu_tw, t_hat = to.if_sdf_trans_step_py(
                c, [scm1[ax][0] for ax in range(3)], [scp1[ax][0] for ax in range(3)],
                gt_in[idx], [gt_m1[ax][idx] for ax in range(3)], [gt_p1[ax][idx] for ax in range(3)],
                gt_up_wall, r_up_wall,
                d_m, d_p, dist_m, dist_p, d_c, d_min, d_wall, phi, bc, u_ref, n_hat, d_area, d_norm, rho_c, nu_mol, dt, tu_inf, spalding_probe,
            )
            out_gt.append(gt_out)
        else:
            u_tau, nu_tw, t_hat = spalding_probe(phi, u_ref, n_hat, d_area, d_norm, nu_mol)
            gamma_sst = 1.0
        has_wall = 1.0 if d_area > 0.0 else 0.0
        y_wall = max(phi, 0.5 * d_wall)
        _, has_nb_sp = u_ref
        y_ref_sst = max((phi + d_norm) if has_nb_sp else max(phi, 1.0e-4 * d_norm), 1.0e-6)
        u_tau_sst = max(u_tau, nu_tw / (0.41 * y_ref_sst)) if apg_scale > 0.0 else u_tau
        kw_st, nu_raw = _sst_step_cell_py(
            k_c, w_c, y_wall, g_rows, grad_a_sq,
            lap_k, lap_w, adv_k, adv_w, gkw,
            nu_mol, u_tau_sst, nu_tw, has_wall,
            d_fs, dt, nu_cap, 0.05, 4.0, gamma_eff=gamma_sst,
        )
        f_reb = helpers["cav_reboud_factor_py"](alpha, 1000.0, 1.2) if use_cav else 1.0
        nu_new = nu_raw * f_reb
        kw_out = (lerp_py(kw_st[0], kw_inf[0], bc), lerp_py(kw_st[1], kw_inf[1], bc)) if bc > 0.0 else kw_st
        mu_c = mu_mol + rho_c * (nu_new + (0.0 if use_cav else vof_air_stab_nu_py(alpha, vel_c, d_min)))

        if include_adv:
            co3d = (abs(vel_c[0]) / d_c[0] + abs(vel_c[1]) / d_c[1] + abs(vel_c[2]) / d_c[2]) * dt
            w_quick = (1.0 / (1.0 + 4.0 * d_fs2 * grad_a_sq)) * (clamp_py(alpha, 0.0, 1.0) * f_reb if use_cav else 1.0) * clamp_py((0.65 - co3d) * 4.0, 0.0, 1.0)
            adv_tot, vd_tot, wf_tot, diag_diff = _if_sdf_stretched_mom_axes_py(
                sc, u_inf, scm1, scp1, scm2, scp2, u_m_eff, u_p_eff, rho_c, nu_mol, mu_c, dt, w_quick, helpers,
                zero_wall_slope=use_cav,
            )
            denom_visc = 1.0 + max(0.0, (diag_diff * inv_rho_c) * dt - 0.5)
            denom_adv = 1.0 + max(0.0, co3d - 0.55)
            q_pred = [vel_c[j] + ((vd_tot[j] / denom_visc - wf_tot[j]) * inv_rho_c - adv_tot[j] / denom_adv) * dt for j in range(3)]
        else:
            vd_tot = [0.0, 0.0, 0.0]
            wf_tot = [0.0, 0.0, 0.0]
            diag_diff = 0.0
            for ax in range(3):
                cm1, cp1 = scm1[ax][0], scp1[ax][0]
                d_m, d_ax, d_p = scm1[ax][1][ax], d_c[ax], scp1[ax][1][ax]
                dist_m = max(cut_face_dist(d_m, d_ax), 1.0e-12)
                dist_p = max(cut_face_dist(d_ax, d_p), 1.0e-12)
                inv_dc = 1.0 / max(d_ax, 1.0e-12)
                op_m1 = sdf_open_bin(cm1, cm1[12 + ax])
                op_p1 = sdf_open_bin(cp1, c[12 + ax])
                cut_m1 = sdf_is_cut(cm1, cm1[12 + ax])
                cut_p1 = sdf_is_cut(cp1, c[12 + ax])
                has_m = (op_m1 > 0.0) or cut_m1
                has_p = (op_p1 > 0.0) or cut_p1
                visc_w = [0.0, 0.0, 0.0]
                g_m = 0.0
                if op_m1 > 0.0:
                    a_m = cm1[0]
                    rho_m = rho_of(a_m)
                    mu_m = mu_of(a_m) + rho_m * (cm1[1] + vof_air_stab_nu_py(a_m, u_m_eff[ax], d_m))
                    g_m = harm_mean_py(mu_m, mu_c) / dist_m
                    visc_w = [(vel_c[j] - u_m_eff[ax][j]) * g_m for j in range(3)]
                visc_e = [0.0, 0.0, 0.0]
                g_p = 0.0
                if op_p1 > 0.0:
                    a_p = cp1[0]
                    rho_p = rho_of(a_p)
                    mu_p = mu_of(a_p) + rho_p * (cp1[1] + vof_air_stab_nu_py(a_p, u_p_eff[ax], d_p))
                    g_p = harm_mean_py(mu_c, mu_p) / dist_p
                    visc_e = [(u_p_eff[ax][j] - vel_c[j]) * g_p for j in range(3)]
                wall_f = [0.0, 0.0, 0.0]
                if (not has_p) or (not has_m):
                    wm = 0.0 if has_m else (1.0 - not_solid(cm1[3]))
                    wp = 0.0 if has_p else (1.0 - not_solid(cp1[3]))
                    ws = spalding_wall([vel_c[0] - u_inf, vel_c[1], vel_c[2]], ax, rho_c, nu_mol, d_ax, wp + wm)
                    wall_f = [ws[j] * inv_dc for j in range(3)]
                for j in range(3):
                    vd_tot[j] += (visc_e[j] - visc_w[j]) * inv_dc
                    wf_tot[j] += wall_f[j]
                diag_diff += (g_m + g_p) * inv_dc
            denom_visc = 1.0 + max(0.0, (diag_diff * inv_rho_c) * dt - 0.5)
            q_pred = [vel_c[j] + (vd_tot[j] / denom_visc - wf_tot[j]) * inv_rho_c * dt for j in range(3)]

        if d_area > 0.0:
            dv = max(cut_cell_vol(d_c), 1.0e-18)
            sc_w = -(u_tau * u_tau) * d_area * dt / dv
            q_pred = [q_pred[j] + t_hat[j] * sc_w for j in range(3)]
        if bc > 0.0:
            tgt = (u_inf, 0.0, 0.0)
            vel_out = [lerp_py(q_pred[j], tgt[j], bc) for j in range(3)]
        else:
            vel_out = q_pred
        out_grid.append(((alpha, nu_new, gz, bc, phi, chi, *vel_out, *c[9:15]), d_c))
        out_kw.append(kw_out)
    if gt_in is not None:
        return out_grid, out_kw, out_gt
    return out_grid, out_kw


def oracle_if2_sdf_stretched_mom_sst_predict(sgrid, kw_in, dims, cfg, helpers):
    return _if_sdf_stretched_sst_core_py(sgrid, kw_in, dims, cfg, helpers, include_adv=True, use_cav=False)


def oracle_if2_sdf_stretched_mom_sst_cav_predict(sgrid, kw_in, dims, cfg, cav, helpers):
    use_cav = (cav[2] > 0.0) or (cav[3] > 0.0)
    return _if_sdf_stretched_sst_core_py(sgrid, kw_in, dims, cfg, helpers, include_adv=True, use_cav=use_cav)


def oracle_if2_sdf_stretched_mom_sst_trans_predict(sgrid, kw_in, gt_in, dims, cfg, tu_inf, helpers):
    return _if_sdf_stretched_sst_core_py(sgrid, kw_in, dims, cfg, helpers, include_adv=True, gt_in=gt_in, tu_inf=tu_inf)


def oracle_if2_sdf_stretched_mom_sst_apg_predict(sgrid, kw_in, dims, cfg, apg_scale, helpers):
    return _if_sdf_stretched_sst_core_py(sgrid, kw_in, dims, cfg, helpers, include_adv=True, apg_scale=apg_scale)


def oracle_if2_sdf_stretched_mom_sst_visc(sgrid, kw_in, dims, cfg, helpers):
    return _if_sdf_stretched_sst_core_py(sgrid, kw_in, dims, cfg, helpers, include_adv=False)


def oracle_if1_sdf_stretched_plic_advect(sgrid, dims, cfg, helpers):
    import plic_vof_oracle as pvo
    dt, dx_ref = cfg[0], cfg[1]
    dx_ref3 = max(dx_ref ** 3, 1.0e-18)
    u_cap_scale = 2.5 / max(dt, 1.0e-12)
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nm1 = [shift3d_grid(sgrid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    np1 = [shift3d_grid(sgrid, dims, d) for d in axes]
    sdf_is_fluid = helpers["sdf_is_fluid_py"]
    sdf_open_bin = helpers["sdf_face_open_bin_py"]
    sdf_act_vof = helpers["sdf_act_vof_py"]

    g_pres = []
    for i, (c, d_c) in enumerate(sgrid):
        if not sdf_is_fluid(c):
            g_pres.append((0.0, 0.0, 0.0))
            continue
        rho_c = rho_of(c[0])
        gz = c[2]
        p_rgh = c[9]
        gp = []
        for ax in range(3):
            scm, scp = nm1[ax][i], np1[ax][i]
            cm, cp = scm[0], scp[0]
            d_m, d_ax, d_p = scm[1][ax], d_c[ax], scp[1][ax]
            dist_p = max(cut_face_dist(d_ax, d_p), 1.0e-12)
            dist_m = max(cut_face_dist(d_m, d_ax), 1.0e-12)
            op_m = sdf_open_bin(cm, cm[12 + ax])
            op_p = sdf_open_bin(cp, c[12 + ax])
            gp_p = ((2.0 / (rho_c + rho_of(cp[0]))) * op_p * ((cp[9] - p_rgh) - cut_face_interp(gz, cp[2], d_ax, d_p) * (rho_of(cp[0]) - rho_c)) / dist_p) if op_p > 0.0 else 0.0
            gp_m = ((2.0 / (rho_c + rho_of(cm[0]))) * op_m * ((p_rgh - cm[9]) - cut_face_interp(cm[2], gz, d_m, d_ax) * (rho_c - rho_of(cm[0]))) / dist_m) if op_m > 0.0 else 0.0
            gp.append(0.5 * dt * (gp_p + gp_m))
        g_pres.append((gp[0], gp[1], gp[2]))
    g_p1 = [shift3d_grid(g_pres, dims, d) for d in axes]

    n = len(sgrid)
    dxyz_list = [sc[1] for sc in sgrid]
    vol_cell = [cut_cell_vol(d) / dx_ref3 for d in dxyz_list]
    ones_vf = [1.0] * n
    a0 = [sc[0][0] for sc in sgrid]
    v0 = [(sc[0][6], sc[0][7], sc[0][8]) for sc in sgrid]
    opq_full = [[], [], []]
    for i, (c_l, d_l) in enumerate(sgrid):
        act_l = sdf_act_vof(c_l)
        gc = g_pres[i]
        v_star_l = (c_l[6] + gc[0], c_l[7] + gc[1], c_l[8] + gc[2])
        for ax in range(3):
            c_r, d_r = np1[ax][i]
            gr = g_p1[ax][i]
            v_star_r_ax = c_r[6 + ax] + gr[ax]
            op = act_l * sdf_act_vof(c_r) * (1.0 if c_l[12 + ax] > 0.0 else 0.0)
            q = projected_stretched_face_flux_full_py(
                c_l[0], c_r[0], v_star_l[ax], v_star_r_ax, c_l[9], c_r[9], c_l[2], c_r[2],
                d_l[ax], d_r[ax], cut_face_area(d_l, ax), op, dt, dx_ref,
            ) if op > 0.0 else 0.0
            opq_full[ax].append((op, q))

    v_p1 = [shift3d_grid(vol_cell, dims, d) for d in axes]
    max_co = 0.0
    for i in range(n):
        for ax in range(3):
            max_co = max(max_co, abs(opq_full[ax][i][1]) / max(min(vol_cell[i], v_p1[ax][i]), 1.0e-12))
    n_pairs = pvo.vof_adaptive_plic_pairs(max_co)
    inv_n = 0.5 / float(n_pairs)
    qx_s, qy_s, qz_s = pvo.vof_scale_stretched_opq_sub3(opq_full[0], opq_full[1], opq_full[2], vol_cell, dims, inv_n)

    sdf_is_cut = helpers["sdf_face_is_body_cut_py"]
    cells_only = [c for c, _ in sgrid]
    nm1_c = [[sc[0] for sc in nm1[ax]] for ax in range(3)]
    np1_c = [[sc[0] for sc in np1[ax]] for ax in range(3)]
    body_cut = pvo.sdf_body_cut_mask_grid(cells_only, nm1_c, np1_c, sdf_is_fluid, sdf_is_cut)
    a_cur, v_cur = a0, v0
    for _ in range(n_pairs):
        a1_raw, v1_raw = pvo.plic_stretched_mom_wy_step_volfrac_xyz(
            a_cur, v_cur, dxyz_list, vol_cell, ones_vf, qx_s, qy_s, qz_s, dims, u_cap_scale, cancel_dil3=True, f32=True, body_cut=body_cut,
        )
        a1, v1 = [], []
        for (c, _), a, v in zip(sgrid, a1_raw, v1_raw):
            bc, phi = c[3], c[4]
            if bc <= -0.5:
                a_o = 0.0 if bc < -1.75 else c[0]
                v_o = v if bc < -1.75 else (0.0, 0.0, 0.0)
            elif phi <= 0.0:
                a_o = c[0]
                v_o = (0.0, 0.0, 0.0)
            else:
                a_o = lerp_py(a, 1.0 if c[2] < 0.0 else 0.0, bc) if bc > 0.0 else a
                v_o = v
            a1.append(a_o)
            v1.append(v_o)

        a2_raw, v2_raw = pvo.plic_stretched_mom_wy_step_volfrac_zyx(
            a1, v1, dxyz_list, vol_cell, ones_vf, qx_s, qy_s, qz_s, dims, u_cap_scale, cancel_dil3=True, f32=True, body_cut=body_cut,
        )
        v2_zm = shift3d_grid(v2_raw, dims, (0, 0, -1))
        a_next, v_next = [], []
        for (c, _), a, v, vzm in zip(sgrid, a2_raw, v2_raw, v2_zm):
            bc, phi = c[3], c[4]
            if bc <= -0.5:
                a_o = 0.0 if bc < -1.75 else c[0]
                v_o = vzm if bc < -1.75 else (0.0, 0.0, 0.0)
            elif phi <= 0.0:
                a_o = c[0]
                v_o = (0.0, 0.0, 0.0)
            else:
                a_o = lerp_py(a, 1.0 if c[2] < 0.0 else 0.0, bc) if bc > 0.0 else a
                v_o = v
            a_next.append(a_o)
            v_next.append(v_o)
        a_cur, v_cur = a_next, v_next

    a_xm = shift3d_grid(a_cur, dims, (-1, 0, 0))
    a_xp = shift3d_grid(a_cur, dims, (1, 0, 0))
    a_ym = shift3d_grid(a_cur, dims, (0, -1, 0))
    a_yp = shift3d_grid(a_cur, dims, (0, 1, 0))
    out = []
    for i, ((c, d_c), v_new) in enumerate(zip(sgrid, v_cur)):
        if c[3] <= -0.5 or c[4] > 0.0:
            a_new = a_cur[i]
        else:
            wxm = sdf_act_vof(nm1[0][i][0])
            wxp = sdf_act_vof(np1[0][i][0])
            wym = sdf_act_vof(nm1[1][i][0])
            wyp = sdf_act_vof(np1[1][i][0])
            w_xy = wxm + wxp + wym + wyp
            a_new = (wxm * a_xm[i] + wxp * a_xp[i] + wym * a_ym[i] + wyp * a_yp[i]) / w_xy if w_xy > 0.5 else a_cur[i]
        p_old = c[9]
        if not sdf_is_fluid(c):
            out.append(((a_new, c[1], c[2], c[3], c[4], c[5], *v_new, 0.0, p_old, c[11], *c[12:15]), d_c))
        else:
            p_warm = p_old + (rho_of(a_new) - rho_of(c[0])) * c[2]
            out.append(((a_new, c[1], c[2], c[3], c[4], c[5], *v_new, p_warm, p_old, c[11], *c[12:15]), d_c))
    return out


def oracle_if5_sdf_stretched_plic_vof_vel_step(sgrid, dims, cfg, helpers):
    import plic_vof_oracle as pvo
    dt, dx_ref = cfg[0], cfg[1]
    dx_ref3 = max(dx_ref ** 3, 1.0e-18)
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nm1 = [shift3d_grid(sgrid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    np1 = [shift3d_grid(sgrid, dims, d) for d in axes]
    sdf_act_vof = helpers["sdf_act_vof_py"]
    sdf_is_fluid = helpers["sdf_is_fluid_py"]

    n = len(sgrid)
    dxyz_list = [sc[1] for sc in sgrid]
    vol_cell = [cut_cell_vol(d) / dx_ref3 for d in dxyz_list]
    ones_vf = [1.0] * n
    opq_full = [[], [], []]
    for i, (c_l, d_l) in enumerate(sgrid):
        act_l = sdf_act_vof(c_l)
        for ax in range(3):
            c_r, d_r = np1[ax][i]
            op = act_l * sdf_act_vof(c_r) * (1.0 if c_l[12 + ax] > 0.0 else 0.0)
            q = projected_stretched_face_flux_full_py(
                c_l[0], c_r[0], c_l[6 + ax], c_r[6 + ax], c_l[9], c_r[9], c_l[2], c_r[2],
                d_l[ax], d_r[ax], cut_face_area(d_l, ax), op, dt, dx_ref,
            ) if op > 0.0 else 0.0
            opq_full[ax].append((op, q))

    v_p1 = [shift3d_grid(vol_cell, dims, d) for d in axes]
    max_co = 0.0
    for i in range(n):
        for ax in range(3):
            max_co = max(max_co, abs(opq_full[ax][i][1]) / max(min(vol_cell[i], v_p1[ax][i]), 1.0e-12))
    n_pairs = pvo.vof_adaptive_plic_pairs(max_co)
    inv_n = 0.5 / float(n_pairs)
    qx_s, qy_s, qz_s = pvo.vof_scale_stretched_opq_sub3(opq_full[0], opq_full[1], opq_full[2], vol_cell, dims, inv_n)

    sdf_is_cut = helpers["sdf_face_is_body_cut_py"]
    cells_only = [c for c, _ in sgrid]
    nm1_c = [[sc[0] for sc in nm1[ax]] for ax in range(3)]
    np1_c = [[sc[0] for sc in np1[ax]] for ax in range(3)]
    body_cut = pvo.sdf_body_cut_mask_grid(cells_only, nm1_c, np1_c, sdf_is_fluid, sdf_is_cut)
    a_cur = [sc[0][0] for sc in sgrid]
    for _ in range(n_pairs):
        a1_raw = pvo.plic_stretched_wy_step_volfrac_xyz(a_cur, dxyz_list, vol_cell, ones_vf, qx_s, qy_s, qz_s, dims, cancel_dil3=True, f32=True, body_cut=body_cut)
        a1 = []
        for (c, _), a in zip(sgrid, a1_raw):
            bc = c[3]
            if bc <= -0.5:
                a1.append(0.0 if bc < -1.75 else c[0])
            elif c[4] <= 0.0:
                a1.append(c[0])
            else:
                a1.append(lerp_py(a, 1.0 if c[2] < 0.0 else 0.0, bc) if bc > 0.0 else a)
        a2_raw = pvo.plic_stretched_wy_step_volfrac_zyx(a1, dxyz_list, vol_cell, ones_vf, qx_s, qy_s, qz_s, dims, cancel_dil3=True, f32=True, body_cut=body_cut)
        a_next = []
        for (c, _), a in zip(sgrid, a2_raw):
            bc = c[3]
            if bc <= -0.5:
                a_next.append(0.0 if bc < -1.75 else c[0])
            elif c[4] <= 0.0:
                a_next.append(c[0])
            else:
                a_next.append(lerp_py(a, 1.0 if c[2] < 0.0 else 0.0, bc) if bc > 0.0 else a)
        a_cur = a_next

    a_xm = shift3d_grid(a_cur, dims, (-1, 0, 0))
    a_xp = shift3d_grid(a_cur, dims, (1, 0, 0))
    a_ym = shift3d_grid(a_cur, dims, (0, -1, 0))
    a_yp = shift3d_grid(a_cur, dims, (0, 1, 0))
    vel_cells = oracle_if5_sdf_stretched_vel_correct(sgrid, dims, cfg, helpers)
    out = []
    for i, ((c, d_c), (cv, _)) in enumerate(zip(sgrid, vel_cells)):
        if c[3] <= -0.5 or c[4] > 0.0:
            a_new = a_cur[i]
        else:
            wxm = sdf_act_vof(nm1[0][i][0])
            wxp = sdf_act_vof(np1[0][i][0])
            wym = sdf_act_vof(nm1[1][i][0])
            wyp = sdf_act_vof(np1[1][i][0])
            w_xy = wxm + wxp + wym + wyp
            a_new = (wxm * a_xm[i] + wxp * a_xp[i] + wym * a_ym[i] + wyp * a_yp[i]) / w_xy if w_xy > 0.5 else a_cur[i]
        p_old = c[9]
        if not sdf_is_fluid(c):
            out.append(((a_new, c[1], c[2], c[3], c[4], c[5], *cv[6:9], 0.0, p_old, c[11], *c[12:15]), d_c))
        else:
            p_warm = p_old + (rho_of(a_new) - rho_of(c[0])) * c[2]
            out.append(((a_new, c[1], c[2], c[3], c[4], c[5], *cv[6:9], p_warm, p_old, c[11], *c[12:15]), d_c))
    return out


def _sk2_stretched_sst_core_py(sgrid, kw_in, dims, cfg, sea, helpers, include_adv: bool):
    dt, _, u_inf = cfg[0], cfg[1], cfg[2]
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nm1 = [shift3d_grid(sgrid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    np1 = [shift3d_grid(sgrid, dims, d) for d in axes]
    nm2 = [shift3d_grid(sgrid, dims, (-2 * d[0], -2 * d[1], -2 * d[2])) for d in axes]
    np2 = [shift3d_grid(sgrid, dims, (2 * d[0], 2 * d[1], 2 * d[2])) for d in axes]
    kw_m1 = [shift3d_grid(kw_in, dims, (-d[0], -d[1], -d[2])) for d in axes]
    kw_p1 = [shift3d_grid(kw_in, dims, d) for d in axes]
    apply_vel_sponge = helpers["apply_vel_bc_py"]
    hull_body_vel = helpers["hull_body_vel_py"]

    def _tvd_lw_face(q_l, q_r, dq_pos, dq_neg, u_fn, w_f):
        out_f = []
        for j in range(3):
            pos = u_fn >= 0.0
            q_don = q_l[j] if pos else q_r[j]
            d_up = dq_pos[j] if pos else dq_neg[j]
            d_dn = (q_r[j] - q_l[j]) if pos else (q_l[j] - q_r[j])
            s_up = 1.0 if d_up >= 0.0 else -1.0
            u_v = s_up * d_up
            d_v = max(0.0, s_up * d_dn)
            lim = (2.0 * u_v * d_v) / (u_v + d_v + 1.0e-8)
            out_f.append(q_don + 0.5 * w_f * s_up * lim)
        return out_f

    out_grid, out_kw = [], []
    for idx, sc in enumerate(sgrid):
        c, d_c = sc
        alpha, _, bc, phi, chi = c[:5]
        pos = (c[5], c[6], c[7])
        scm1 = [nm1[ax][idx] for ax in range(3)]
        scp1 = [np1[ax][idx] for ax in range(3)]
        scm2 = [nm2[ax][idx] for ax in range(3)]
        scp2 = [np2[ax][idx] for ax in range(3)]
        if bc <= -1.125:
            vel_out = scm1[2][0][8:11] if bc < -1.75 else (0.0, 0.0, 0.0)
            out_grid.append(((alpha, 0.0, bc, phi, chi, *pos, *vel_out, *c[11:17]), d_c))
            out_kw.append((0.0, 0.0))
            continue
        d_min = max(min(d_c), 1.0e-6)
        neg_cut = -0.45 * d_min
        if phi <= neg_cut:
            vel_out = apply_vel_sponge(hull_body_vel(*pos, cfg), phi, bc, *pos, scm1[2][0][8:11], cfg, sea)
            out_grid.append(((alpha, 0.0, bc, phi, chi, *pos, *vel_out, *c[11:17]), d_c))
            out_kw.append((0.0, 0.0))
            continue

        d_min2 = d_min * d_min
        dv = max(cut_cell_vol(d_c), 1.0e-18)
        vel_c = list(c[8:11])
        pore = clamp_py(1.0 - chi, 0.0, 1.0)
        rho_c = rho_of(alpha)
        inv_rho_c = 1.0 / rho_c
        mu_mol = mu_of(alpha)
        nu_mol = mu_mol * inv_rho_c
        nu_cap = max(0.0, 0.08 * d_min2 / dt - nu_mol)
        kw_inf = _sst_freestream_init_py(u_inf, nu_mol)
        k_c, w_c = _rkw_py(kw_in[idx], kw_inf)

        am = [_sk_s_act_p(scm1[ax]) for ax in range(3)]
        ap = [_sk_s_act_p(scp1[ax]) for ax in range(3)]
        op_m = [am[ax] * scm1[ax][0][14 + ax] for ax in range(3)]
        op_p = [ap[ax] * c[14 + ax] for ax in range(3)]

        da_axes = []
        lap_k = lap_w = adv_k = adv_w = gkw = 0.0
        g_rows = []
        for ax in range(3):
            cm1, cp1 = scm1[ax][0], scp1[ax][0]
            dist_m = max(cut_face_dist(scm1[ax][1][ax], d_c[ax]), 1.0e-12)
            dist_p = max(cut_face_dist(d_c[ax], scp1[ax][1][ax]), 1.0e-12)
            inv_span = 1.0 / max(dist_m + dist_p, 1.0e-12)
            inv_dc = 1.0 / max(d_c[ax], 1.0e-12)
            da_m = (cm1[0] - alpha) * op_m[ax]
            da_p = (cp1[0] - alpha) * op_p[ax]
            da_axes.append(((da_p - da_m) * inv_span) ** 2)
            kw_m = _rkw_py(kw_m1[ax][idx], kw_inf)
            kw_p = _rkw_py(kw_p1[ax][idx], kw_inf)
            dk_m = (kw_m[0] - k_c) * op_m[ax]
            dk_p = (kw_p[0] - k_c) * op_p[ax]
            dw_m = (kw_m[1] - w_c) * op_m[ax]
            dw_p = (kw_p[1] - w_c) * op_p[ax]
            lap_k += (dk_p / dist_p + dk_m / dist_m) * inv_dc
            lap_w += (dw_p / dist_p + dw_m / dist_m) * inv_dc
            va = vel_c[ax]
            adv_k += va * (-dk_m / dist_m if va >= 0.0 else dk_p / dist_p)
            adv_w += va * (-dw_m / dist_m if va >= 0.0 else dw_p / dist_p)
            gkw += ((dk_p - dk_m) * inv_span) * ((dw_p - dw_m) * inv_span)
            g_rows.append([((cp1[8 + j] - vel_c[j]) * op_p[ax] - (cm1[8 + j] - vel_c[j]) * op_m[ax]) * inv_span for j in range(3)])

        grad_a_sq = sum(da_axes)
        d_fs2 = max((da_axes[0] * d_c[0] ** 2 + da_axes[1] * d_c[1] ** 2 + da_axes[2] * d_c[2] ** 2) / grad_a_sq, d_min2) if grad_a_sq > 1.0e-12 else d_min2
        d_fs = math.sqrt(d_fs2)
        u_tau, nu_tw, d_area, n_hat, t_hat = _sk_stretched_spalding_wall(sc, scm1, scp1, cfg, nu_mol, helpers)
        has_wall = 1.0 if d_area > 0.0 else 0.0
        d_wall = max(math.sqrt((n_hat[0] * d_c[0]) ** 2 + (n_hat[1] * d_c[1]) ** 2 + (n_hat[2] * d_c[2]) ** 2), d_min)
        y_wall = max(phi, 0.5 * d_wall)
        kw_st, nu_sst_raw = _sst_step_cell_py(
            k_c, w_c, y_wall, g_rows, grad_a_sq,
            lap_k, lap_w, adv_k, adv_w, gkw,
            nu_mol, u_tau, nu_tw, has_wall,
            d_fs, dt, nu_cap, 0.05, 4.0,
        )
        sp_tot = min(abs(bc), 1.0)
        kw_out = (lerp_py(kw_st[0], kw_inf[0], sp_tot), lerp_py(kw_st[1], kw_inf[1], sp_tot)) if sp_tot > 0.0 else kw_st
        nu_new = nu_sst_raw * pore
        mu_c = mu_mol + rho_c * (nu_new + vof_air_stab_nu_py(alpha, vel_c, d_min))

        vf_tot = [0.0, 0.0, 0.0]
        dv_tot = 0.0
        adv_tot = [0.0, 0.0, 0.0]
        for ax in range(3):
            cm1, cp1 = scm1[ax][0], scp1[ax][0]
            cm2, cp2 = scm2[ax][0], scp2[ax][0]
            op_m2 = _sk_s_act_p(scm2[ax]) * am[ax] * cm2[14 + ax]
            op_p2 = ap[ax] * _sk_s_act_p(scp2[ax]) * cp1[14 + ax]
            inv_dc = 1.0 / max(d_c[ax], 1.0e-12)
            for is_east, nbr, q2, q_opp, op_f, op2, op_opp, d_n in [
                (False, cm1, cm2[8:11], cp1[8:11], op_m[ax], op_m2, op_p[ax], scm1[ax][1][ax]),
                (True, cp1, cp2[8:11], cm1[8:11], op_p[ax], op_p2, op_m[ax], scp1[ax][1][ax]),
            ]:
                if op_f <= 0.0:
                    continue
                q_n = nbr[8:11]
                a_n = nbr[0]
                d_sum = max(d_c[ax] + d_n, 1.0e-12)
                dist_f = 0.5 * d_sum
                rho_n = rho_c if a_n == alpha else rho_of(a_n)
                mu_n = mu_of(a_n) + rho_n * (nbr[1] + vof_air_stab_nu_py(a_n, q_n, d_n))
                g_f = harm_mean_py(mu_c, mu_n) * op_f / dist_f
                for j in range(3):
                    vf_tot[j] += ((q_n[j] - vel_c[j]) * g_f) * inv_dc
                dv_tot += g_f * inv_dc
                if include_adv:
                    w_c, w_n = d_n / d_sum, d_c[ax] / d_sum
                    if a_n == alpha:
                        uf = [vel_c[j] * w_c + q_n[j] * w_n for j in range(3)]
                    else:
                        den = max(rho_c * w_c + rho_n * w_n, 1.0e-12)
                        uf = [(vel_c[j] * (rho_c * w_c) + q_n[j] * (rho_n * w_n)) / den for j in range(3)]
                    c3 = min((abs(uf[0]) + abs(uf[1]) + abs(uf[2])) * (dt / dist_f), 1.0)
                    u_fn = uf[ax] * op_f
                    w_f = (1.0 - c3) * op_f
                    if is_east:
                        qf = _tvd_lw_face(vel_c, q_n, [(vel_c[j] - q_opp[j]) * op_opp for j in range(3)], [(q_n[j] - q2[j]) * op2 for j in range(3)], u_fn, w_f)
                    else:
                        qf = _tvd_lw_face(q_n, vel_c, [(q_n[j] - q2[j]) * op2 for j in range(3)], [(vel_c[j] - q_opp[j]) * op_opp for j in range(3)], u_fn, w_f)
                    for j in range(3):
                        adv_tot[j] += (((qf[j] - vel_c[j]) * u_fn) if is_east else ((vel_c[j] - qf[j]) * u_fn)) * inv_dc

        denom_visc = 1.0 + max(0.0, (dv_tot * inv_rho_c) * dt - 0.5)
        if include_adv:
            co3d = (abs(vel_c[0]) / d_c[0] + abs(vel_c[1]) / d_c[1] + abs(vel_c[2]) / d_c[2]) * dt
            denom_adv = 1.0 + max(0.0, co3d - 0.55)
            vel_pred = [vel_c[j] + (vf_tot[j] * (inv_rho_c / denom_visc) - adv_tot[j] / denom_adv) * dt for j in range(3)]
        else:
            vel_pred = [vel_c[j] + vf_tot[j] * (inv_rho_c * dt / denom_visc) for j in range(3)]
        if d_area > 0.0:
            sc_w = -(u_tau * u_tau) * d_area * dt / dv
            vel_pred = [vel_pred[j] + t_hat[j] * sc_w for j in range(3)]
        vel_out = apply_vel_sponge(vel_pred, phi, bc, *pos, scm1[2][0][8:11], cfg, sea)
        out_grid.append(((alpha, nu_new, bc, phi, chi, *pos, *vel_out, *c[11:17]), d_c))
        out_kw.append(kw_out)
    return out_grid, out_kw


def oracle_sk2_stretched_mom_sst_predict(sgrid, kw_in, dims, cfg, sea, helpers):
    return _sk2_stretched_sst_core_py(sgrid, kw_in, dims, cfg, sea, helpers, include_adv=True)


def oracle_sk2_stretched_mom_sst_visc(sgrid, kw_in, dims, cfg, sea, helpers):
    return _sk2_stretched_sst_core_py(sgrid, kw_in, dims, cfg, sea, helpers, include_adv=False)


def oracle_sk1_stretched_plic_advect(sgrid, dims, cfg, sea, helpers):
    import plic_vof_oracle as pvo
    dt, dx_ref = cfg[0], cfg[1]
    dx_ref3 = max(dx_ref ** 3, 1.0e-18)
    u_cap_scale = 2.5 / max(dt, 1.0e-12)
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nm1 = [shift3d_grid(sgrid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    np1 = [shift3d_grid(sgrid, dims, d) for d in axes]
    gz_of = helpers["gz_of"]
    sk_vol_frac = helpers["sk_cell_vol_frac"]
    hull_body_vel = helpers["hull_body_vel_py"]
    stokes_eta = helpers["stokes_eta_py"]

    g_pres = []
    for i, (c, d_c) in enumerate(sgrid):
        neg_cut = -0.45 * min(d_c)
        if c[2] <= -1.125 or c[3] <= neg_cut:
            g_pres.append((0.0, 0.0, 0.0))
            continue
        alpha_c = c[0]
        rho_c = rho_of(alpha_c)
        inv_rho_c = 1.0 / rho_c
        gz_c = gz_of(c[7])
        p_rgh = c[11]
        gp = []
        for ax in range(3):
            scm, scp = nm1[ax][i], np1[ax][i]
            cm, cp = scm[0], scp[0]
            d_m, d_ax, d_p = scm[1][ax], d_c[ax], scp[1][ax]
            op_p = _sk_s_act_p(scp) * c[14 + ax]
            op_m = _sk_s_act_p(scm) * cm[14 + ax]

            def _grad(nbr, op, d_n, is_east):
                if op <= 0.0:
                    return 0.0
                d_sum = max(d_ax + d_n, 1.0e-12)
                dist_f = 0.5 * d_sum
                dp = (nbr[11] - p_rgh) if is_east else (p_rgh - nbr[11])
                if nbr[0] == alpha_c:
                    return (inv_rho_c * op) * dp / dist_f
                rho_n = rho_of(nbr[0])
                d_rho = (rho_n - rho_c) if is_east else (rho_c - rho_n)
                gz_f = (d_n * gz_c + d_ax * gz_of(nbr[7])) / d_sum
                return ((2.0 / (rho_c + rho_n)) * op) * (dp - gz_f * d_rho) / dist_f

            gp_p = _grad(cp, op_p, d_p, True)
            gp_m = _grad(cm, op_m, d_m, False)
            op_sum = op_p + op_m
            raw = dt * (gp_p + gp_m)
            delta = (0.5 * raw) if op_sum == 2.0 else (raw / op_sum if op_sum > 1e-6 else 0.0)
            gp.append(delta)
        g_pres.append((gp[0], gp[1], gp[2]))
    g_p1 = [shift3d_grid(g_pres, dims, d) for d in axes]

    n = len(sgrid)
    dxyz_list = [sc[1] for sc in sgrid]
    vol_cell = [cut_cell_vol(d) / dx_ref3 for d in dxyz_list]
    vol_fracs = [sk_vol_frac(sc[0][4]) for sc in sgrid]
    a0 = [sc[0][0] for sc in sgrid]
    v0 = [(sc[0][8], sc[0][9], sc[0][10]) for sc in sgrid]
    opq_full = [[], [], []]
    for i, sc_l in enumerate(sgrid):
        c_l, d_l = sc_l
        act_l = _sk_s_act_vof(sc_l)
        gc = g_pres[i]
        v_star_l = (c_l[8] + gc[0], c_l[9] + gc[1], c_l[10] + gc[2])
        for ax in range(3):
            sc_r = np1[ax][i]
            c_r, d_r = sc_r
            gr = g_p1[ax][i]
            v_star_r_ax = c_r[8 + ax] + gr[ax]
            op = act_l * _sk_s_act_vof(sc_r) * c_l[14 + ax]
            q = projected_stretched_face_flux_full_py(
                c_l[0], c_r[0], v_star_l[ax], v_star_r_ax, c_l[11], c_r[11], gz_of(c_l[7]), gz_of(c_r[7]),
                d_l[ax], d_r[ax], cut_face_area(d_l, ax), op, dt, dx_ref,
            ) if op > 0.0 else 0.0
            opq_full[ax].append((op, q))

    v_p1 = [shift3d_grid(vol_cell, dims, d) for d in axes]
    max_co = 0.0
    for i in range(n):
        for ax in range(3):
            max_co = max(max_co, abs(opq_full[ax][i][1]) / max(min(vol_cell[i], v_p1[ax][i]), 1.0e-12))
    n_pairs = pvo.vof_adaptive_plic_pairs(max_co)
    inv_n = 0.5 / float(n_pairs)
    qx_s, qy_s, qz_s = pvo.vof_scale_stretched_opq_sub3(opq_full[0], opq_full[1], opq_full[2], vol_cell, dims, inv_n)

    def _alpha_sub(a_raw):
        a_xm = shift3d_grid(a_raw, dims, (-1, 0, 0))
        a_xp = shift3d_grid(a_raw, dims, (1, 0, 0))
        a_ym = shift3d_grid(a_raw, dims, (0, -1, 0))
        a_yp = shift3d_grid(a_raw, dims, (0, 1, 0))
        res = []
        for i, (c, d_c) in enumerate(sgrid):
            bc = c[2]
            if bc <= -1.125:
                res.append(0.0)
                continue
            neg_cut = -0.45 * min(d_c)
            dz_c = max(d_c[2], 1.0e-6)
            if c[3] <= neg_cut:
                w_xy = num_xy = 0.0
                for a_n, sc_n in [(a_xm[i], nm1[0][i]), (a_xp[i], np1[0][i]), (a_ym[i], nm1[1][i]), (a_yp[i], np1[1][i])]:
                    w = _sk_s_act_vof(sc_n) * clamp_py(1.0 - sc_n[0][4], 0.0, 1.0)
                    w_xy += w
                    num_xy += w * a_n
                a_ext = num_xy / w_xy if w_xy > 1.0e-5 else clamp_py(0.5 - c[7] / dz_c, 0.0, 1.0)
            else:
                a_ext = clamp_py(a_raw[i], 0.0, 1.0)
            if bc > 0.0:
                sp_in = min(bc, 1.0)
                eta = stokes_eta(c[5], c[6], cfg, sea)
                a_sp = lerp_py(a_ext, clamp_py(0.5 + (eta - c[7]) / dz_c, 0.0, 1.0), sp_in)
            elif bc < 0.0:
                sp_out = min(-bc, 1.0)
                a_sp = lerp_py(a_ext, clamp_py(0.5 - c[7] / dz_c, 0.0, 1.0), sp_out)
            else:
                a_sp = a_ext
            res.append(clamp_py(a_sp, 0.0, 1.0))
        return res

    a_cur, v_cur = a0, v0
    for _ in range(n_pairs):
        a1_raw, v1_raw = pvo.plic_stretched_mom_wy_step_volfrac_xyz(
            a_cur, v_cur, dxyz_list, vol_cell, vol_fracs, qx_s, qy_s, qz_s, dims, u_cap_scale, cancel_dil3=False, f32=True,
        )
        a1 = _alpha_sub(a1_raw)
        v1 = []
        for (c, d_c), v in zip(sgrid, v1_raw):
            bc, phi = c[2], c[3]
            if bc <= -1.125:
                v1.append(v if bc < -1.75 else (0.0, 0.0, 0.0))
            elif phi <= -0.45 * min(d_c):
                v1.append(hull_body_vel(c[5], c[6], c[7], cfg))
            else:
                v1.append(v)

        a2_raw, v2_raw = pvo.plic_stretched_mom_wy_step_volfrac_zyx(
            a1, v1, dxyz_list, vol_cell, vol_fracs, qx_s, qy_s, qz_s, dims, u_cap_scale, cancel_dil3=False, f32=True,
        )
        a_next = _alpha_sub(a2_raw)
        v2_zm = shift3d_grid(v2_raw, dims, (0, 0, -1))
        v_next = []
        for (c, d_c), v, vzm in zip(sgrid, v2_raw, v2_zm):
            bc, phi = c[2], c[3]
            if bc <= -1.125:
                v_next.append(vzm if bc < -1.75 else (0.0, 0.0, 0.0))
            elif phi <= -0.45 * min(d_c):
                v_next.append(hull_body_vel(c[5], c[6], c[7], cfg))
            else:
                v_next.append(v)
        a_cur, v_cur = a_next, v_next

    out = []
    for (c, d_c), a_new, v_new in zip(sgrid, a_cur, v_cur):
        p_old = c[11]
        if c[2] <= -1.125 or c[3] <= -0.45 * min(d_c):
            p_warm = 0.0
        elif a_new != c[0]:
            p_warm = p_old + (rho_of(a_new) - rho_of(c[0])) * gz_of(c[7])
        else:
            p_warm = p_old
        out.append(((a_new, c[1], c[2], c[3], c[4], c[5], c[6], c[7], *v_new, p_warm, p_old, c[13], *c[14:17]), d_c))
    return out


# ============================================================================
# Stage-2 Hybrid Stretched Sharp Wall-Shear + QUICK/LUST Seakeeping Oracles
# ============================================================================

def _skh_is_fluid(c) -> bool:
    return c[2] > -1.125 and c[3] > 0.0


def _skh_is_p_active(c) -> bool:
    return _skh_is_fluid(c) or c[2] < -1.75


def _skh_face_is_body_cut(nb, op_geom: float) -> bool:
    return nb[2] > -1.125 and (nb[3] <= 0.0 or op_geom < 0.5)


def _skh_wall_probe_grid_py(sgrid, dims):
    nx, ny, nz = dims
    yz = ny * nz
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nm1 = [shift3d_grid(sgrid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    np1 = [shift3d_grid(sgrid, dims, d) for d in axes]
    phis = [sc[0][3] for sc in sgrid]
    pm2 = [shift3d_grid(phis, dims, (-2 * d[0], -2 * d[1], -2 * d[2])) for d in axes]
    pp2 = [shift3d_grid(phis, dims, (2 * d[0], 2 * d[1], 2 * d[2])) for d in axes]

    out = []
    for idx, (c, d_c) in enumerate(sgrid):
        if not _skh_is_fluid(c):
            out.append(([0.0, 0.0, 0.0], 0.0, [0.0, 0.0, 0.0], False))
            continue
        scm1 = [nm1[ax][idx] for ax in range(3)]
        scp1 = [np1[ax][idx] for ax in range(3)]
        cm1 = [s[0] for s in scm1]
        cp1 = [s[0] for s in scp1]
        cut_m = [_skh_face_is_body_cut(cm1[ax], cm1[ax][14 + ax]) for ax in range(3)]
        cut_p = [_skh_face_is_body_cut(cp1[ax], c[14 + ax]) for ax in range(3)]
        if not (any(cut_m) or any(cut_p)):
            out.append(([0.0, 0.0, 0.0], 0.0, [0.0, 0.0, 0.0], False))
            continue

        phi_c = c[3]
        pm = [cm1[ax][3] for ax in range(3)]
        pp = [cp1[ax][3] for ax in range(3)]
        dm = [max(cut_face_dist(scm1[ax][1][ax], d_c[ax]), 1.0e-12) for ax in range(3)]
        dp = [max(cut_face_dist(d_c[ax], scp1[ax][1][ax]), 1.0e-12) for ax in range(3)]
        bm = [cut_m[ax] and (pm[ax] > 0.0 or pm2[ax][idx] > 0.0) for ax in range(3)]
        bp = [cut_p[ax] and (pp[ax] > 0.0 or pp2[ax][idx] > 0.0) for ax in range(3)]
        n_hat = _gcibm_fluid_normal_stretched_py(phi_c, pm, pp, dm, dp, bm, bp)
        cx = (1.0 if cut_m[0] else 0.0) + (1.0 if cut_p[0] else 0.0)
        cy = (1.0 if cut_m[1] else 0.0) + (1.0 if cut_p[1] else 0.0)
        cz = (1.0 if cut_m[2] else 0.0) + (1.0 if cut_p[2] else 0.0)
        d_area = cx * abs(n_hat[0]) * d_c[1] * d_c[2] + cy * abs(n_hat[1]) * d_c[0] * d_c[2] + cz * abs(n_hat[2]) * d_c[0] * d_c[1]

        off = n_hat
        ix = idx // yz
        rem = idx % yz
        iy = rem // nz
        iz = rem % nz
        sx_pos = off[0] >= 0.0
        sy_pos = off[1] >= 0.0
        sz_pos = off[2] >= 0.0
        ix1 = (ix + 1 if ix + 1 < nx else 0) if sx_pos else (ix - 1 if ix > 0 else nx - 1)
        iy1 = (iy + 1 if iy + 1 < ny else 0) if sy_pos else (iy - 1 if iy > 0 else ny - 1)
        iz1 = (iz + 1 if iz + 1 < nz else 0) if sz_pos else (iz - 1 if iz > 0 else nz - 1)
        need_xy = (off[0] != 0.0) and (off[1] != 0.0)
        need_xz = (off[0] != 0.0) and (off[2] != 0.0)
        need_yz = (off[1] != 0.0) and (off[2] != 0.0)
        need_xyz = need_xy and (off[2] != 0.0)

        c110 = sgrid[(ix1 * ny + iy1) * nz + iz][0] if need_xy else c
        c101 = sgrid[(ix1 * ny + iy) * nz + iz1][0] if need_xz else c
        c011 = sgrid[(ix * ny + iy1) * nz + iz1][0] if need_yz else c
        c111 = sgrid[(ix1 * ny + iy1) * nz + iz1][0] if need_xyz else c

        c100 = cp1[0] if sx_pos else cm1[0]
        c010 = cp1[1] if sy_pos else cm1[1]
        c001 = cp1[2] if sz_pos else cm1[2]
        ok100 = (_skh_is_p_active(cp1[0]) and c[14] > 0.0) if sx_pos else (_skh_is_p_active(cm1[0]) and cm1[0][14] > 0.0)
        ok010 = (_skh_is_p_active(cp1[1]) and c[15] > 0.0) if sy_pos else (_skh_is_p_active(cm1[1]) and cm1[1][15] > 0.0)
        ok001 = (_skh_is_p_active(cp1[2]) and c[16] > 0.0) if sz_pos else (_skh_is_p_active(cm1[2]) and cm1[2][16] > 0.0)

        op100_110 = (c100[15] > 0.0) if sy_pos else (c110[15] > 0.0)
        op010_110 = (c010[14] > 0.0) if sx_pos else (c110[14] > 0.0)
        ok110 = need_xy and _skh_is_p_active(c110) and ((ok100 and op100_110) or (ok010 and op010_110))

        op100_101 = (c100[16] > 0.0) if sz_pos else (c101[16] > 0.0)
        op001_101 = (c001[14] > 0.0) if sx_pos else (c101[14] > 0.0)
        ok101 = need_xz and _skh_is_p_active(c101) and ((ok100 and op100_101) or (ok001 and op001_101))

        op010_011 = (c010[16] > 0.0) if sz_pos else (c011[16] > 0.0)
        op001_011 = (c001[15] > 0.0) if sy_pos else (c011[15] > 0.0)
        ok011 = need_yz and _skh_is_p_active(c011) and ((ok010 and op010_011) or (ok001 and op001_011))

        op110_111 = (c110[16] > 0.0) if sz_pos else (c111[16] > 0.0)
        op101_111 = (c101[15] > 0.0) if sy_pos else (c111[15] > 0.0)
        op011_111 = (c011[14] > 0.0) if sx_pos else (c111[14] > 0.0)
        ok111 = need_xyz and _skh_is_p_active(c111) and ((ok110 and op110_111) or (ok101 and op101_111) or (ok011 and op011_111))

        ax_w = min(abs(off[0]), 1.0)
        ay_w = min(abs(off[1]), 1.0)
        az_w = min(abs(off[2]), 1.0)
        mx, my, mz = 1.0 - ax_w, 1.0 - ay_w, 1.0 - az_w
        ws = [
            mx * my * mz,
            ax_w * my * mz if ok100 else 0.0,
            mx * ay_w * mz if ok010 else 0.0,
            mx * my * az_w if ok001 else 0.0,
            ax_w * ay_w * mz if ok110 else 0.0,
            ax_w * my * az_w if ok101 else 0.0,
            mx * ay_w * az_w if ok011 else 0.0,
            ax_w * ay_w * az_w if ok111 else 0.0,
        ]
        us = [c[8:11], c100[8:11], c010[8:11], c001[8:11], c110[8:11], c101[8:11], c011[8:11], c111[8:11]]
        inv_w = 1.0 / max(sum(ws), 1.0e-12)
        u_ref = [sum(w * u[j] for w, u in zip(ws, us)) * inv_w for j in range(3)]
        has_nb = (ok100 and off[0] != 0.0) or (ok010 and off[1] != 0.0) or (ok001 and off[2] != 0.0) or ok110 or ok101 or ok011 or ok111
        out.append((n_hat, d_area, u_ref, has_nb))
    return out


def _skh_spalding_from_probe_py(phi_c, pos_c, u_ref, has_nb, n_hat, d_area, d_norm, nu_mol, cfg, helpers):
    if d_area <= 0.0:
        return 0.0, 0.0, [0.0, 0.0, 0.0]
    y_ref = (phi_c + d_norm) if has_nb else max(phi_c, 1.0e-4 * d_norm)
    ub = helpers["hull_body_vel_py"](pos_c[0] - n_hat[0] * phi_c, pos_c[1] - n_hat[1] * phi_c, pos_c[2] - n_hat[2] * phi_c, cfg)
    u_rel = [u_ref[j] - ub[j] for j in range(3)]
    un = sum(u_rel[j] * n_hat[j] for j in range(3))
    u_tan = [u_rel[j] - un * n_hat[j] for j in range(3)]
    ut2 = sum(v * v for v in u_tan)
    if ut2 > 1.0e-24:
        ut2s = ut2 + 1.0e-24
        inv_ut = 1.0 / math.sqrt(ut2s)
        u_mag = ut2s * inv_ut
        t_hat = [u_tan[j] * inv_ut for j in range(3)]
        u_tau, nu_tw = helpers["spalding_wall_law_py"](u_mag, y_ref, nu_mol)
        return u_tau, nu_tw, t_hat
    return 0.0, 0.0, [0.0, 0.0, 0.0]


def _vof_quick_tvd_face_vec3_py(q_l, q_r, dq, dup_pos, dup_neg, u_fn, w_f, w_quick):
    pos = u_fn >= 0.0
    out = []
    for j in range(3):
        ql, qr, dqj = q_l[j], q_r[j], dq[j]
        qd = ql if pos else qr
        ddn = dqj if pos else -dqj
        dup = dup_pos[j] if pos else dup_neg[j]
        s = 1.0 if dup >= 0.0 else -1.0
        a = s * dup
        b = max(s * ddn, 0.0)
        q_tvd = qd + w_f * s * min(a, b, 0.25 * (a + b))
        q_quick_raw = qd + w_f * (0.375 * ddn + 0.125 * dup)
        q_lo = min(ql, qr) - 0.25 * abs(dqj)
        q_hi = max(ql, qr) + 0.25 * abs(dqj)
        q_quick = clamp_py(q_quick_raw, q_lo, q_hi)
        out.append(lerp_py(q_tvd, q_quick, w_quick))
    return out


def oracle_sk2_stretched_mom_sst_hybrid_predict(sgrid, kw_in, dims, cfg, sea, helpers):
    dt = cfg[0]
    u_inf = cfg[2]
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nm1 = [shift3d_grid(sgrid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    np1 = [shift3d_grid(sgrid, dims, d) for d in axes]
    nm2 = [shift3d_grid(sgrid, dims, (-2 * d[0], -2 * d[1], -2 * d[2])) for d in axes]
    np2 = [shift3d_grid(sgrid, dims, (2 * d[0], 2 * d[1], 2 * d[2])) for d in axes]
    kw_m1 = [shift3d_grid(kw_in, dims, (-d[0], -d[1], -d[2])) for d in axes]
    kw_p1 = [shift3d_grid(kw_in, dims, d) for d in axes]
    wall_probe = _skh_wall_probe_grid_py(sgrid, dims)
    apply_vel_sponge = helpers["apply_vel_bc_py"]
    hull_body_vel = helpers["hull_body_vel_py"]

    def _rkw_py(kw, kw_inf):
        return kw_inf if (kw[0] <= 0.0 or kw[1] <= 0.0) else kw

    out_grid, out_kw = [], []
    for idx, sc in enumerate(sgrid):
        c, d_c = sc
        alpha, bc, phi, chi = c[0], c[2], c[3], c[4]
        pos = (c[5], c[6], c[7])
        scm1 = [nm1[ax][idx] for ax in range(3)]
        scp1 = [np1[ax][idx] for ax in range(3)]
        scm2 = [nm2[ax][idx] for ax in range(3)]
        scp2 = [np2[ax][idx] for ax in range(3)]
        if bc <= -1.125:
            vel_out = scm1[2][0][8:11] if bc < -1.75 else (0.0, 0.0, 0.0)
            out_grid.append(((alpha, 0.0, bc, phi, chi, *pos, *vel_out, *c[11:17]), d_c))
            out_kw.append((0.0, 0.0))
            continue
        d_min = max(min(d_c), 1.0e-6)
        neg_cut = -0.45 * d_min
        if phi <= neg_cut:
            vel_out = apply_vel_sponge(hull_body_vel(*pos, cfg), phi, bc, *pos, scm1[2][0][8:11], cfg, sea)
            out_grid.append(((alpha, 0.0, bc, phi, chi, *pos, *vel_out, *c[11:17]), d_c))
            out_kw.append((0.0, 0.0))
            continue

        d_min2 = d_min * d_min
        dv = max(cut_cell_vol(d_c), 1.0e-18)
        vel_c = list(c[8:11])
        pore = clamp_py(1.0 - chi, 0.0, 1.0)
        rho_c = rho_of(alpha)
        inv_rho_c = 1.0 / rho_c
        mu_mol = mu_of(alpha)
        nu_mol = mu_mol * inv_rho_c
        nu_cap = max(0.0, 0.08 * d_min2 / dt - nu_mol)
        kw_inf = _sst_freestream_init_py(u_inf, nu_mol)
        k_c, w_c = _rkw_py(kw_in[idx], kw_inf)

        am = [_sk_s_act_p(scm1[ax]) for ax in range(3)]
        ap = [_sk_s_act_p(scp1[ax]) for ax in range(3)]
        op_m = [am[ax] * scm1[ax][0][14 + ax] for ax in range(3)]
        op_p = [ap[ax] * c[14 + ax] for ax in range(3)]

        da_axes = []
        lap_k = lap_w = adv_k = adv_w = gkw = 0.0
        g_rows = []
        for ax in range(3):
            cm1, cp1 = scm1[ax][0], scp1[ax][0]
            dist_m = max(cut_face_dist(scm1[ax][1][ax], d_c[ax]), 1.0e-12)
            dist_p = max(cut_face_dist(d_c[ax], scp1[ax][1][ax]), 1.0e-12)
            inv_span = 1.0 / max(dist_m + dist_p, 1.0e-12)
            inv_dc = 1.0 / max(d_c[ax], 1.0e-12)
            da_m = (cm1[0] - alpha) * op_m[ax]
            da_p = (cp1[0] - alpha) * op_p[ax]
            da_axes.append(((da_p - da_m) * inv_span) ** 2)
            kw_m = _rkw_py(kw_m1[ax][idx], kw_inf)
            kw_p = _rkw_py(kw_p1[ax][idx], kw_inf)
            dk_m = (kw_m[0] - k_c) * op_m[ax]
            dk_p = (kw_p[0] - k_c) * op_p[ax]
            dw_m = (kw_m[1] - w_c) * op_m[ax]
            dw_p = (kw_p[1] - w_c) * op_p[ax]
            lap_k += (dk_p / dist_p + dk_m / dist_m) * inv_dc
            lap_w += (dw_p / dist_p + dw_m / dist_m) * inv_dc
            va = vel_c[ax]
            adv_k += va * (-dk_m / dist_m if va >= 0.0 else dk_p / dist_p)
            adv_w += va * (-dw_m / dist_m if va >= 0.0 else dw_p / dist_p)
            gkw += ((dk_p - dk_m) * inv_span) * ((dw_p - dw_m) * inv_span)
            g_rows.append([((cp1[8 + j] - vel_c[j]) * op_p[ax] - (cm1[8 + j] - vel_c[j]) * op_m[ax]) * inv_span for j in range(3)])

        grad_a_sq = sum(da_axes)
        d_fs2 = max((da_axes[0] * d_c[0] ** 2 + da_axes[1] * d_c[1] ** 2 + da_axes[2] * d_c[2] ** 2) / grad_a_sq, d_min2) if grad_a_sq > 1.0e-12 else d_min2
        d_fs = math.sqrt(d_fs2)
        co3d = (abs(vel_c[0]) / d_c[0] + abs(vel_c[1]) / d_c[1] + abs(vel_c[2]) / d_c[2]) * dt
        w_quick = (1.0 / (1.0 + grad_a_sq * (4.0 * d_fs2))) * clamp_py((0.65 - co3d) * 4.0, 0.0, 1.0)

        n_hat, d_area, u_ref, has_nb = wall_probe[idx]
        d_norm = max(cut_wall_normal_width(n_hat, d_c), d_min)
        u_tau, nu_tw, t_hat = _skh_spalding_from_probe_py(phi, pos, u_ref, has_nb, n_hat, d_area, d_norm, nu_mol, cfg, helpers)
        has_wall = 1.0 if d_area > 0.0 else 0.0
        d_wall = max(math.sqrt((n_hat[0] * d_c[0]) ** 2 + (n_hat[1] * d_c[1]) ** 2 + (n_hat[2] * d_c[2]) ** 2), d_min)
        y_wall = max(phi, 0.5 * d_wall)
        kw_st, nu_sst_raw = _sst_step_cell_py(
            k_c, w_c, y_wall, g_rows, grad_a_sq,
            lap_k, lap_w, adv_k, adv_w, gkw,
            nu_mol, u_tau, nu_tw, has_wall,
            d_fs, dt, nu_cap, 0.05, 4.0,
        )
        sp_tot = min(abs(bc), 1.0)
        kw_out = (lerp_py(kw_st[0], kw_inf[0], sp_tot), lerp_py(kw_st[1], kw_inf[1], sp_tot)) if sp_tot > 0.0 else kw_st
        nu_new = nu_sst_raw * pore
        mu_c = mu_mol + rho_c * (nu_new + vof_air_stab_nu_py(alpha, vel_c, d_min))

        vf_tot = [0.0, 0.0, 0.0]
        dv_tot = 0.0
        adv_tot = [0.0, 0.0, 0.0]
        for ax in range(3):
            cm1, cp1 = scm1[ax][0], scp1[ax][0]
            cm2, cp2 = scm2[ax][0], scp2[ax][0]
            op_m2 = _sk_s_act_p(scm2[ax]) * am[ax] * cm2[14 + ax]
            op_p2 = ap[ax] * _sk_s_act_p(scp2[ax]) * cp1[14 + ax]
            inv_dc = 1.0 / max(d_c[ax], 1.0e-12)
            for is_east, nbr, q2, q_opp, op_f, op2, op_opp, d_n in [
                (False, cm1, cm2[8:11], cp1[8:11], op_m[ax], op_m2, op_p[ax], scm1[ax][1][ax]),
                (True, cp1, cp2[8:11], cm1[8:11], op_p[ax], op_p2, op_m[ax], scp1[ax][1][ax]),
            ]:
                if op_f <= 0.0:
                    continue
                q_n = nbr[8:11]
                a_n = nbr[0]
                d_sum = max(d_c[ax] + d_n, 1.0e-12)
                dist_f = 0.5 * d_sum
                rho_n = rho_c if a_n == alpha else rho_of(a_n)
                mu_n = mu_of(a_n) + rho_n * (nbr[1] + vof_air_stab_nu_py(a_n, q_n, d_n))
                g_f = harm_mean_py(mu_c, mu_n) * op_f / dist_f
                for j in range(3):
                    vf_tot[j] += ((q_n[j] - vel_c[j]) * g_f) * inv_dc
                dv_tot += g_f * inv_dc
                w_c, w_n = d_n / d_sum, d_c[ax] / d_sum
                if a_n == alpha:
                    uf = [vel_c[j] * w_c + q_n[j] * w_n for j in range(3)]
                else:
                    den = max(rho_c * w_c + rho_n * w_n, 1.0e-12)
                    uf = [(vel_c[j] * (rho_c * w_c) + q_n[j] * (rho_n * w_n)) / den for j in range(3)]
                u_fn = uf[ax] * op_f
                co_f = abs(u_fn) * (dt / dist_f)
                c1 = min(0.5 * co_f + max(co_f - 0.65, 0.0) * 1.45, 1.0)
                w_f = (1.0 - c1) * op_f
                dq = [(q_n[j] - vel_c[j]) if is_east else (vel_c[j] - q_n[j]) for j in range(3)]
                if is_east:
                    qf = _vof_quick_tvd_face_vec3_py(vel_c, q_n, dq, [(vel_c[j] - q_opp[j]) * op_opp for j in range(3)], [(q_n[j] - q2[j]) * op2 for j in range(3)], u_fn, w_f, w_quick)
                else:
                    qf = _vof_quick_tvd_face_vec3_py(q_n, vel_c, dq, [(q_n[j] - q2[j]) * op2 for j in range(3)], [(vel_c[j] - q_opp[j]) * op_opp for j in range(3)], u_fn, w_f, w_quick)
                for j in range(3):
                    adv_tot[j] += (((qf[j] - vel_c[j]) * u_fn) if is_east else ((vel_c[j] - qf[j]) * u_fn)) * inv_dc

        denom_visc = 1.0 + max(0.0, (dv_tot * inv_rho_c) * dt - 0.5)
        denom_adv = 1.0 + max(0.0, co3d - 0.55)
        vel_pred = [vel_c[j] + (vf_tot[j] * (inv_rho_c / denom_visc) - adv_tot[j] / denom_adv) * dt for j in range(3)]
        if d_area > 0.0:
            sc_w = -(u_tau * u_tau) * d_area * dt / dv
            vel_pred = [vel_pred[j] + t_hat[j] * sc_w for j in range(3)]
        vel_out = apply_vel_sponge(vel_pred, phi, bc, *pos, scm1[2][0][8:11], cfg, sea)
        out_grid.append(((alpha, nu_new, bc, phi, chi, *pos, *vel_out, *c[11:17]), d_c))
        out_kw.append(kw_out)
    return out_grid, out_kw


def oracle_sk6_stretched_forces_moments_hybrid(sgrid, dims, cfg, helpers):
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nm1 = [shift3d_grid(sgrid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    np1 = [shift3d_grid(sgrid, dims, d) for d in axes]
    wall_probe = _skh_wall_probe_grid_py(sgrid, dims)
    not_wall = helpers["not_wall_of"]
    gz_of = helpers["gz_of"]
    sk_vol_frac = helpers["sk_cell_vol_frac"]
    cg = (cfg[18], cfg[19], cfg[20])

    a_eff = []
    for i, (c, d_c) in enumerate(sgrid):
        if c[3] > -0.45 * min(d_c):
            a_eff.append(c[0])
        else:
            w_xy = num_xy = 0.0
            for sc_n in (nm1[0][i], np1[0][i], nm1[1][i], np1[1][i]):
                w = _sk_s_act_vof(sc_n) * clamp_py(1.0 - sc_n[0][4], 0.0, 1.0)
                w_xy += w
                num_xy += w * sc_n[0][0]
            a_eff.append(num_xy / w_xy if w_xy > 1.0e-6 else c[0])
    a_eff_zp = shift3d_grid(a_eff, dims, (0, 0, 1))

    water_vol = mix_ke = 0.0
    f_tot = [0.0, 0.0, 0.0]
    m_tot = [0.0, 0.0, 0.0]
    for i, sc in enumerate(sgrid):
        c, d_c = sc
        bc = c[2]
        if bc <= -1.125:
            continue
        neg_cut = -0.45 * min(d_c)
        area_x, area_y, area_z = d_c[1] * d_c[2], d_c[0] * d_c[2], d_c[0] * d_c[1]
        dv = cut_cell_vol(d_c)
        phi, chi = c[3], c[4]
        pos = (c[5], c[6], c[7])
        scm1 = [nm1[ax][i] for ax in range(3)]
        scp1 = [np1[ax][i] for ax in range(3)]
        gz_c = gz_of(pos[2])
        gzf_zp = cut_face_interp(gz_c, gz_of(scp1[2][0][7]), d_c[2], scp1[2][1][2])
        gzf_zm = cut_face_interp(gz_of(scm1[2][0][7]), gz_c, scm1[2][1][2], d_c[2])
        ae_c, ae_zp = a_eff[i], a_eff_zp[i]

        if phi <= neg_cut:
            rho_ec = rho_of(ae_c)
            nw_zp = not_wall(scp1[2][0][2])
            fz_if = area_z * nw_zp * gzf_zp * (rho_of(ae_zp) - rho_ec) if (nw_zp > 0.0 and ae_zp != ae_c) else 0.0
            fz_b = rho_ec * 9.81 * chi * dv if chi > 0.0 else 0.0
            w_zm, w_zp = 1.0 - not_wall(scm1[2][0][2]), 1.0 - nw_zp
            fz_ct = area_z * rho_ec * (w_zm * gzf_zm - w_zp * gzf_zp) if (w_zm > 0.0 or w_zp > 0.0) else 0.0
            df = [0.0, 0.0, fz_if + fz_b + fz_ct]
        else:
            alpha = c[0]
            vel = c[8:11]
            p_rgh = c[11]
            d_min = max(min(d_c), 1.0e-6)
            vf = sk_vol_frac(chi)
            rho_c = rho_of(alpha)
            water_vol += vf * alpha * dv
            mix_ke += 0.5 * rho_c * vf * (vel[0] ** 2 + vel[1] ** 2 + vel[2] ** 2) * dv

            op_m = [_sk_s_act_p(scm1[ax]) * scm1[ax][0][14 + ax] for ax in range(3)]
            op_p = [_sk_s_act_p(scp1[ax]) * c[14 + ax] for ax in range(3)]
            nw_m = [1.0 if op_m[ax] > 0.0 else not_wall(scm1[ax][0][2]) for ax in range(3)]
            nw_p = [1.0 if op_p[ax] > 0.0 else not_wall(scp1[ax][0][2]) for ax in range(3)]
            w_m = [1.0 - nw_m[ax] for ax in range(3)]
            w_p = [1.0 - nw_p[ax] for ax in range(3)]
            dop = [(op_m[ax] + w_m[ax] * scm1[ax][0][14 + ax]) - (op_p[ax] + w_p[ax] * c[14 + ax]) for ax in range(3)]
            p_tot = p_rgh - rho_c * gz_c
            fx_p = area_x * dop[0] * p_tot if dop[0] != 0.0 else 0.0
            fy_p = area_y * dop[1] * p_tot if dop[1] != 0.0 else 0.0
            fz_d = area_z * dop[2] * p_rgh
            op_blk_zp = nw_p[2] - op_p[2]
            fz_if = area_z * op_blk_zp * gzf_zp * (rho_of(ae_zp) - rho_of(ae_c)) if (op_blk_zp != 0.0 and ae_zp != ae_c) else 0.0
            fz_b = rho_of(ae_c) * 9.81 * chi * dv if chi > 0.0 else 0.0
            fz_ct = area_z * rho_of(ae_c) * (w_m[2] * (1.0 - scm1[2][0][16]) * gzf_zm - w_p[2] * (1.0 - c[16]) * gzf_zp) if (w_m[2] > 0.0 or w_p[2] > 0.0) else 0.0
            df_sh = [0.0, 0.0, 0.0]
            n_hat, d_area, u_ref, has_nb = wall_probe[i]
            if phi > 0.0 and d_area > 0.0:
                d_norm = max(cut_wall_normal_width(n_hat, d_c), d_min)
                u_tau, _, t_hat = _skh_spalding_from_probe_py(phi, pos, u_ref, has_nb, n_hat, d_area, d_norm, mu_of(alpha) / rho_c, cfg, helpers)
                sc_sh = rho_c * (u_tau * u_tau) * d_area
                df_sh = [t_hat[j] * sc_sh for j in range(3)]
            df = [fx_p + df_sh[0], fy_p + df_sh[1], fz_d + fz_if + fz_b + fz_ct + df_sh[2]]

        rx, ry, rz = pos[0] - cg[0], pos[1] - cg[1], pos[2] - cg[2]
        dm = [ry * df[2] - rz * df[1], rz * df[0] - rx * df[2], rx * df[1] - ry * df[0]]
        for j in range(3):
            f_tot[j] += df[j]
            m_tot[j] += dm[j]
    return (water_vol, mix_ke, f_tot[0], f_tot[1], f_tot[2], m_tot[0], m_tot[1], m_tot[2])
