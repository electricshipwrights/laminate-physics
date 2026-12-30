"""Independent 64-bit Python reference oracle for the Issue #255 wall-modeled
intermittency (gamma - theta^2) transition extension in `stdlib/turbulence.lam`
and `lam_interfoam/interfoam.lam`.
"""
from __future__ import annotations

import math


def clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _is_fluid(c) -> bool:
    return (c[3] > -0.5) and (c[4] > 0.0)


def _is_p_active(c) -> bool:
    return ((c[3] > -0.5) or (c[3] < -1.75)) and (c[4] > 0.0)


def _face_open_bin(nb, op_val: float) -> float:
    return 1.0 if (_is_p_active(nb) and op_val > 0.0) else 0.0


def _rho_of(alpha: float) -> float:
    a = clamp(alpha, 0.0, 1.0)
    return 1.2 + a * (1000.0 - 1.2)


def _cut_face_interp(q_l: float, q_r: float, d_l: float, d_r: float) -> float:
    return (d_r * q_l + d_l * q_r) / max(d_l + d_r, 1.0e-12)


def thwaites_shear_l_py(lam_theta: float) -> float:
    lam = clamp(lam_theta, -0.090, 0.100)
    if lam >= 0.0:
        return max(0.0, 0.220 + 1.570 * lam - 1.800 * lam * lam)
    return max(0.0, 0.220 + 1.402 * lam + (0.018 * lam) / (lam + 0.107))


def thwaites_lam_utau_sq_py(u_tan: float, theta_sq: float, d_ue_ds: float, nu_mol: float, ut_turb_sq: float) -> tuple[float, float]:
    nu_safe = max(nu_mol, 1.0e-12)
    th_sq = max(theta_sq, 0.0)
    lam_raw = (th_sq * d_ue_ds) / nu_safe
    if u_tan <= 1.0e-6 or th_sq <= 1.0e-16:
        return ut_turb_sq, lam_raw
    l_val = thwaites_shear_l_py(lam_raw)
    ut_lam_sq_raw = (nu_safe * u_tan * l_val) / math.sqrt(th_sq)
    return max(0.0, min(ut_lam_sq_raw, ut_turb_sq)), lam_raw


def trans_re_theta_t_py(tu_pct: float, lam_theta: float) -> float:
    tu = clamp(tu_pct, 0.027, 100.0)
    lam = clamp(lam_theta, -0.10, 0.10)
    if tu <= 1.3:
        re0 = 1173.51 - 589.428 * tu + 0.2196 / (tu * tu)
    else:
        d_tu = max(tu - 0.5658, 1.0e-4)
        re0 = 331.50 / math.exp(math.log(max(d_tu, 1.0e-30)) * 0.671)
    if lam <= 0.0:
        tu_ratio = max(tu / 1.5, 1.0e-6)
        damp = math.exp(-min(math.exp(math.log(tu_ratio) * 1.5), 30.0))
        f_lam = 1.0 + (12.986 * lam + 123.66 * lam * lam + 405.689 * lam * lam * lam) * damp
    else:
        damp = math.exp(-min(tu / 0.5, 30.0))
        f_lam = 1.0 + 0.275 * (1.0 - math.exp(-35.0 * lam)) * damp
    return max(re0 * f_lam, 20.0)


def trans_gamma_rate_py(u_tan: float, theta_sq: float, lam_raw: float, re_theta_t: float, nu_mol: float) -> float:
    nu_safe = max(nu_mol, 1.0e-12)
    th = math.sqrt(max(theta_sq, 0.0))
    if u_tan <= 1.0e-6 or th <= 1.0e-8:
        return 0.0
    re_theta = (u_tan * th) / nu_safe
    re_t = max(re_theta_t, 20.0)
    sqrt_ret = math.sqrt(re_t)
    excess = max(0.0, re_theta / re_t - 1.0)
    xi_loc = min(0.273 * sqrt_ret * excess, 12.0)
    re_lam = 16.6 * re_t * sqrt_ret
    s_nat = (0.824 * u_tan * u_tan * xi_loc) / max(nu_safe * re_lam, 1.0e-12)

    sep_w = clamp((-0.090 - lam_raw) / 0.030, 0.0, 1.0)
    if sep_w > 0.0:
        s_long = clamp((150.0 - re_theta) / 50.0, 0.0, 1.0)
        s_long_sm = s_long * s_long * (3.0 - 2.0 * s_long)
        c_sep = 300.0 + 700.0 * s_long_sm
        re_sep = c_sep * math.exp(math.log(max(re_theta, 10.0)) * 0.7)
        s_sep = (sep_w * u_tan * u_tan) / max(nu_safe * re_sep, 1.0e-12)
    else:
        s_sep = 0.0
    return s_nat + s_sep


def trans_blend_wall_state_py(ut_turb: float, nut_turb: float, ut_lam_sq: float, gamma_eff: float) -> tuple[float, float]:
    g = clamp(gamma_eff, 0.0, 1.0)
    if g >= 1.0:
        return ut_turb, nut_turb
    ut_eff_sq = max(0.0, (1.0 - g) * max(ut_lam_sq, 0.0) + g * ut_turb * ut_turb)
    return math.sqrt(ut_eff_sq), g * nut_turb


def wall_grad_p_py(c, cm1, cp1, d_m, d_p, dist_m, dist_p, d_c, rho_c: float) -> tuple[float, float, float]:
    p_c = c[9]
    gz_c = c[2]
    res = []
    for ax in range(3):
        op_m = _face_open_bin(cm1[ax], cm1[ax][12 + ax])
        op_p = _face_open_bin(cp1[ax], c[12 + ax])
        fm = op_m > 0.0
        fp = op_p > 0.0
        rho_m = _rho_of(cm1[ax][0])
        rho_p = _rho_of(cp1[ax][0])
        gzf_m = _cut_face_interp(cm1[ax][2], gz_c, d_m[ax], d_c[ax])
        gzf_p = _cut_face_interp(gz_c, cp1[ax][2], d_c[ax], d_p[ax])
        dp_m = (p_c - cm1[ax][9]) - gzf_m * (rho_c - rho_m)
        dp_p = (cp1[ax][9] - p_c) - gzf_p * (rho_p - rho_c)
        dm = max(dist_m[ax], 1.0e-12)
        dp = max(dist_p[ax], 1.0e-12)
        if fm and fp:
            res.append((dp_m + dp_p) / (dm + dp))
        elif fp:
            res.append(dp_p / dp)
        elif fm:
            res.append(dp_m / dm)
        else:
            res.append(0.0)
    return (res[0], res[1], res[2])


def wall_tan_unit_py(u_ref, n_hat):
    u_vec = u_ref[0] if (len(u_ref) == 2 and isinstance(u_ref[0], (tuple, list))) else u_ref
    vn = u_vec[0] * n_hat[0] + u_vec[1] * n_hat[1] + u_vec[2] * n_hat[2]
    ut = (u_vec[0] - n_hat[0] * vn, u_vec[1] - n_hat[1] * vn, u_vec[2] - n_hat[2] * vn)
    u2 = ut[0] * ut[0] + ut[1] * ut[1] + ut[2] * ut[2]
    umag = math.sqrt(u2 + 1.0e-24) if u2 > 1.0e-24 else 0.0
    return ut, umag


def if_sdf_trans_upwind_off_py(u_ref, n_hat, dist_m, dist_p):
    ut, umag = wall_tan_unit_py(u_ref, n_hat)
    if umag <= 1.0e-6:
        return (0.0, 0.0, 0.0), 0.0
    inv_u = 1.0 / umag
    t = (ut[0] * inv_u, ut[1] * inv_u, ut[2] * inv_u)
    d_up = [max(dist_m[ax] if t[ax] >= 0.0 else dist_p[ax], 1.0e-12) for ax in range(3)]
    inv_ds = max(abs(t[0]) / d_up[0], abs(t[1]) / d_up[1], abs(t[2]) / d_up[2])
    if inv_ds <= 1.0e-12:
        return (0.0, 0.0, 0.0), 0.0
    ds = 1.0 / inv_ds
    off = tuple(clamp(-ds * t[ax] / d_up[ax], -1.0, 1.0) for ax in range(3))
    return off, umag * inv_ds


def if_sdf_trans_upwind_octant_py(cells, gt_in, dims, idx, c, cm1, cp1, gt_m1, gt_p1, u_ref, n_hat, dist_m, dist_p):
    off, r_up = if_sdf_trans_upwind_off_py(u_ref, n_hat, dist_m, dist_p)
    if r_up <= 0.0:
        return (0.0, 0.0), 0.0
    nx, ny, nz = dims
    yz = ny * nz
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

    def _cell(i_lin):
        entry = cells[i_lin]
        return entry[0] if (len(entry) == 2 and isinstance(entry[0], (tuple, list))) else entry

    idx110 = (ix1 * ny + iy1) * nz + iz
    idx101 = (ix1 * ny + iy) * nz + iz1
    idx011 = (ix * ny + iy1) * nz + iz1
    idx111 = (ix1 * ny + iy1) * nz + iz1

    c100 = cp1[0] if sx_pos else cm1[0]
    c010 = cp1[1] if sy_pos else cm1[1]
    c001 = cp1[2] if sz_pos else cm1[2]
    gt100 = gt_p1[0] if sx_pos else gt_m1[0]
    gt010 = gt_p1[1] if sy_pos else gt_m1[1]
    gt001 = gt_p1[2] if sz_pos else gt_m1[2]

    c110 = _cell(idx110) if need_xy else c
    c101 = _cell(idx101) if need_xz else c
    c011 = _cell(idx011) if need_yz else c
    c111 = _cell(idx111) if need_xyz else c
    gt110 = gt_in[idx110] if need_xy else (0.0, 0.0)
    gt101 = gt_in[idx101] if need_xz else (0.0, 0.0)
    gt011 = gt_in[idx011] if need_yz else (0.0, 0.0)
    gt111 = gt_in[idx111] if need_xyz else (0.0, 0.0)

    ok100 = (_is_fluid(cp1[0]) and c[12] > 0.0) if sx_pos else (_is_fluid(cm1[0]) and cm1[0][12] > 0.0)
    ok010 = (_is_fluid(cp1[1]) and c[13] > 0.0) if sy_pos else (_is_fluid(cm1[1]) and cm1[1][13] > 0.0)
    ok001 = (_is_fluid(cp1[2]) and c[14] > 0.0) if sz_pos else (_is_fluid(cm1[2]) and cm1[2][14] > 0.0)

    op100_110 = (c100[13] > 0.0) if sy_pos else (c110[13] > 0.0)
    op010_110 = (c010[12] > 0.0) if sx_pos else (c110[12] > 0.0)
    ok110 = need_xy and _is_fluid(c110) and ((ok100 and op100_110) or (ok010 and op010_110))

    op100_101 = (c100[14] > 0.0) if sz_pos else (c101[14] > 0.0)
    op001_101 = (c001[12] > 0.0) if sx_pos else (c101[12] > 0.0)
    ok101 = need_xz and _is_fluid(c101) and ((ok100 and op100_101) or (ok001 and op001_101))

    op010_011 = (c010[14] > 0.0) if sz_pos else (c011[14] > 0.0)
    op001_011 = (c001[13] > 0.0) if sy_pos else (c011[13] > 0.0)
    ok011 = need_yz and _is_fluid(c011) and ((ok010 and op010_011) or (ok001 and op001_011))

    op110_111 = (c110[14] > 0.0) if sz_pos else (c111[14] > 0.0)
    op101_111 = (c101[13] > 0.0) if sy_pos else (c111[13] > 0.0)
    op011_111 = (c011[12] > 0.0) if sx_pos else (c111[12] > 0.0)
    ok111 = need_xyz and _is_fluid(c111) and ((ok110 and op110_111) or (ok101 and op101_111) or (ok011 and op011_111))

    ax = min(abs(off[0]), 1.0)
    ay = min(abs(off[1]), 1.0)
    az = min(abs(off[2]), 1.0)
    mx, my, mz = 1.0 - ax, 1.0 - ay, 1.0 - az
    ws = [
        (ax * my * mz if ok100 else 0.0, gt100),
        (mx * ay * mz if ok010 else 0.0, gt010),
        (mx * my * az if ok001 else 0.0, gt001),
        (ax * ay * mz if ok110 else 0.0, gt110),
        (ax * my * az if ok101 else 0.0, gt101),
        (mx * ay * az if ok011 else 0.0, gt011),
        (ax * ay * az if ok111 else 0.0, gt111),
    ]
    w_sum = sum(w for w, _ in ws)
    if w_sum > 1.0e-12:
        inv_w = 1.0 / w_sum
        g_up = sum(w * clamp(g[0], 0.0, 1.0) for w, g in ws) * inv_w
        th_up = sum(w * clamp(g[1], 0.0, 1.0e-2) for w, g in ws) * inv_w
        return (g_up, th_up), r_up
    return (0.0, 0.0), r_up


def if_sdf_trans_wall_utau_py(
    c, cm1, cp1, d_m, d_p, dist_m, dist_p, d_c, d_wall, phi, u_ref, n_hat, d_area, d_norm, rho_c, nu_mol, gt_val, tu_inf, spalding_probe_fn
):
    ut_turb, nut_turb, t_hat = spalding_probe_fn(phi, u_ref, n_hat, d_area, d_norm, nu_mol)
    if tu_inf <= 0.0 or d_area <= 0.0 or c[0] < 0.5:
        return ut_turb, nut_turb, t_hat
    _, u_tan_mag = wall_tan_unit_py(u_ref, n_hat)
    gp = wall_grad_p_py(c, cm1, cp1, d_m, d_p, dist_m, dist_p, d_c, rho_c)
    d_cap = 2.0 * u_tan_mag / max(d_wall, 1.0e-6)
    d_ue_ds = clamp(-(t_hat[0] * gp[0] + t_hat[1] * gp[1] + t_hat[2] * gp[2]) / (rho_c * max(u_tan_mag, 0.05)), -d_cap, d_cap)
    ut_lam_sq, _ = thwaites_lam_utau_sq_py(u_tan_mag, gt_val[1], d_ue_ds, nu_mol, ut_turb * ut_turb)
    ut_eff, nut_eff = trans_blend_wall_state_py(ut_turb, nut_turb, ut_lam_sq, gt_val[0])
    return ut_eff, nut_eff, t_hat


def if_sdf_trans_step_py(
    c, cm1, cp1, gt_c, gt_m1, gt_p1, gt_up_wall, r_up_wall,
    d_m, d_p, dist_m, dist_p, d_c, d_min, d_wall, phi, bc, u_ref, n_hat, d_area, d_norm, rho_c, nu_mol, dt, tu_inf, spalding_probe_fn
):
    ut_turb, nut_turb, t_hat = spalding_probe_fn(phi, u_ref, n_hat, d_area, d_norm, nu_mol)
    if tu_inf <= 0.0:
        return (1.0, 0.0), 1.0, ut_turb, nut_turb, t_hat

    op_m = [_face_open_bin(cm1[ax], cm1[ax][12 + ax]) for ax in range(3)]
    op_p = [_face_open_bin(cp1[ax], c[12 + ax]) for ax in range(3)]
    g_old = clamp(gt_c[0], 0.0, 1.0)
    th_old = clamp(gt_c[1], 0.0, 1.0e-2)
    sp_keep = max(1.0 - bc, 0.0)

    if d_area > 0.0:
        if c[0] < 0.5:
            return (1.0, 0.0), 1.0, ut_turb, nut_turb, t_hat
        _, u_tan_mag = wall_tan_unit_py(u_ref, n_hat)
        gp = wall_grad_p_py(c, cm1, cp1, d_m, d_p, dist_m, dist_p, d_c, rho_c)
        d_cap = 2.0 * u_tan_mag / max(d_wall, 1.0e-6)
        d_ue_ds = clamp(-(t_hat[0] * gp[0] + t_hat[1] * gp[1] + t_hat[2] * gp[2]) / (rho_c * max(u_tan_mag, 0.05)), -d_cap, d_cap)

        r_up = max(r_up_wall, 0.0)
        th_adv = r_up * clamp(gt_up_wall[1], 0.0, 1.0e-2)
        g_adv = r_up * clamp(gt_up_wall[0], 0.0, 1.0)

        th_num = th_old + dt * (th_adv + 0.45 * nu_mol + 6.0 * th_old * max(0.0, -d_ue_ds))
        th_den = max(1.0 + dt * (r_up + 6.0 * max(0.0, d_ue_ds)), 1.0)
        th_step = clamp(th_num / th_den, 0.0, 1.0e-2)

        lam_raw = (th_step * d_ue_ds) / max(nu_mol, 1.0e-12)
        re_t = trans_re_theta_t_py(tu_inf, lam_raw)
        s_gam = trans_gamma_rate_py(u_tan_mag, th_step, lam_raw, re_t, nu_mol)
        g_num = g_old + dt * (g_adv + s_gam)
        g_den = max(1.0 + dt * (r_up + s_gam), 1.0)
        g_step = clamp(g_num / g_den, 0.0, 1.0)

        gt_out = (g_step * sp_keep, th_step * sp_keep) if bc > 0.0 else (g_step, th_step)
        ut_lam_sq, _ = thwaites_lam_utau_sq_py(u_tan_mag, gt_out[1], d_ue_ds, nu_mol, ut_turb * ut_turb)
        ut_eff, nut_eff = trans_blend_wall_state_py(ut_turb, nut_turb, ut_lam_sq, gt_out[0])
        return gt_out, gt_out[0], ut_eff, nut_eff, t_hat

    gtm = [gt_m1[ax] if op_m[ax] > 0.0 else (0.0, 0.0) for ax in range(3)]
    gtp = [gt_p1[ax] if op_p[ax] > 0.0 else (0.0, 0.0) for ax in range(3)]

    g_phi = [(cp1[ax][4] - cm1[ax][4]) / max(dist_m[ax] + dist_p[ax], 1.0e-12) for ax in range(3)]
    inv_gp = 1.0 / math.sqrt(g_phi[0] ** 2 + g_phi[1] ** 2 + g_phi[2] ** 2 + 1.0e-12)
    nh = [g_phi[ax] * inv_gp for ax in range(3)]
    d_wall_halo = max(math.sqrt((nh[0] * d_c[0]) ** 2 + (nh[1] * d_c[1]) ** 2 + (nh[2] * d_c[2]) ** 2), d_min)

    if phi <= 2.5 * d_wall_halo:
        big = 1.0e9
        cands = [
            (cm1[0][4] if (op_m[0] > 0.0 and cm1[0][4] < phi) else big, gtm[0]),
            (cp1[0][4] if (op_p[0] > 0.0 and cp1[0][4] < phi) else big, gtp[0]),
            (cm1[1][4] if (op_m[1] > 0.0 and cm1[1][4] < phi) else big, gtm[1]),
            (cp1[1][4] if (op_p[1] > 0.0 and cp1[1][4] < phi) else big, gtp[1]),
            (cm1[2][4] if (op_m[2] > 0.0 and cm1[2][4] < phi) else big, gtm[2]),
            (cp1[2][4] if (op_p[2] > 0.0 and cp1[2][4] < phi) else big, gtp[2]),
        ]
        b0 = cands[0] if cands[0][0] <= cands[1][0] else cands[1]
        b1 = cands[2] if cands[2][0] <= cands[3][0] else cands[3]
        b2 = cands[4] if cands[4][0] <= cands[5][0] else cands[5]
        b01 = b0 if b0[0] <= b1[0] else b1
        best_p, best_g = b01 if b01[0] <= b2[0] else b2
        gt_step = (clamp(best_g[0], 0.0, 1.0), clamp(best_g[1], 0.0, 1.0e-2)) if best_p < 0.5 * big else (g_old, th_old)
        gt_out = (gt_step[0] * sp_keep, gt_step[1] * sp_keep) if bc > 0.0 else gt_step
        return gt_out, gt_out[0], ut_turb, nut_turb, t_hat

    vel_c = (c[6], c[7], c[8])
    r_sum = th_adv = g_adv = 0.0
    for ax in range(3):
        va = vel_c[ax]
        op_up = op_m[ax] if va >= 0.0 else op_p[ax]
        ra = (abs(va) / max(dist_m[ax] if va >= 0.0 else dist_p[ax], 1.0e-12)) if op_up > 0.0 else 0.0
        up = gtm[ax] if va >= 0.0 else gtp[ax]
        r_sum += ra
        th_adv += ra * clamp(up[1], 0.0, 1.0e-2)
        g_adv += ra * clamp(up[0], 0.0, 1.0)
    inv_den = 1.0 / max(1.0 + dt * r_sum, 1.0)
    g_step = clamp((g_old + dt * g_adv) * inv_den, 0.0, 1.0)
    th_step = clamp((th_old + dt * th_adv) * inv_den, 0.0, 1.0e-2)
    gt_out = (g_step * sp_keep, th_step * sp_keep) if bc > 0.0 else (g_step, th_step)
    return gt_out, 1.0, ut_turb, nut_turb, t_hat
