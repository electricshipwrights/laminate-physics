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


def wall_grad_p_py(c, cm1, cp1, dist_m, dist_p) -> tuple[float, float, float]:
    p_c = c[9]
    res = []
    for ax in range(3):
        fm = _is_fluid(cm1[ax])
        fp = _is_fluid(cp1[ax])
        dm = max(dist_m[ax], 1.0e-12)
        dp = max(dist_p[ax], 1.0e-12)
        if fm and fp:
            res.append((cp1[ax][9] - cm1[ax][9]) / (dm + dp))
        elif fp:
            res.append((cp1[ax][9] - p_c) / dp)
        elif fm:
            res.append((p_c - cm1[ax][9]) / dm)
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


def if_sdf_trans_wall_utau_py(
    c, cm1, cp1, dist_m, dist_p, d_wall, phi, u_ref, n_hat, d_area, d_norm, rho_c, nu_mol, gt_val, tu_inf, spalding_probe_fn
):
    ut_turb, nut_turb, t_hat = spalding_probe_fn(phi, u_ref, n_hat, d_area, d_norm, nu_mol)
    if tu_inf <= 0.0 or d_area <= 0.0:
        return ut_turb, nut_turb, t_hat
    _, u_tan_mag = wall_tan_unit_py(u_ref, n_hat)
    gp = wall_grad_p_py(c, cm1, cp1, dist_m, dist_p)
    d_cap = 2.0 * u_tan_mag / max(d_wall, 1.0e-6)
    d_ue_ds = clamp(-(t_hat[0] * gp[0] + t_hat[1] * gp[1] + t_hat[2] * gp[2]) / (rho_c * max(u_tan_mag, 0.05)), -d_cap, d_cap)
    ut_lam_sq, _ = thwaites_lam_utau_sq_py(u_tan_mag, gt_val[1], d_ue_ds, nu_mol, ut_turb * ut_turb)
    ut_eff, nut_eff = trans_blend_wall_state_py(ut_turb, nut_turb, ut_lam_sq, gt_val[0])
    return ut_eff, nut_eff, t_hat


def if_sdf_trans_step_py(
    c, cm1, cp1, gt_c, gt_m1, gt_p1,
    dist_m, dist_p, d_min, d_wall, phi, bc, u_ref, n_hat, d_area, d_norm, rho_c, nu_mol, dt, tu_inf, spalding_probe_fn
):
    ut_turb, nut_turb, t_hat = spalding_probe_fn(phi, u_ref, n_hat, d_area, d_norm, nu_mol)
    if tu_inf <= 0.0:
        return (1.0, 0.0), 1.0, ut_turb, nut_turb, t_hat

    g_old = clamp(gt_c[0], 0.0, 1.0)
    th_old = clamp(gt_c[1], 0.0, 1.0e-2)
    gtm = [gt_m1[ax] if _is_fluid(cm1[ax]) else (0.0, 0.0) for ax in range(3)]
    gtp = [gt_p1[ax] if _is_fluid(cp1[ax]) else (0.0, 0.0) for ax in range(3)]

    if d_area > 0.0:
        u_tan_vec, u_tan_mag = wall_tan_unit_py(u_ref, n_hat)
        gp = wall_grad_p_py(c, cm1, cp1, dist_m, dist_p)
        d_cap = 2.0 * u_tan_mag / max(d_wall, 1.0e-6)
        d_ue_ds = clamp(-(t_hat[0] * gp[0] + t_hat[1] * gp[1] + t_hat[2] * gp[2]) / (rho_c * max(u_tan_mag, 0.05)), -d_cap, d_cap)

        r_sum = th_adv = g_adv = 0.0
        for ax in range(3):
            va = u_tan_vec[ax]
            ra = abs(va) / max(dist_m[ax] if va >= 0.0 else dist_p[ax], 1.0e-12)
            up = gtm[ax] if va >= 0.0 else gtp[ax]
            r_sum += ra
            th_adv += ra * clamp(up[1], 0.0, 1.0e-2)
            g_adv += ra * clamp(up[0], 0.0, 1.0)

        th_num = th_old + dt * (th_adv + 0.45 * nu_mol + 6.0 * th_old * max(0.0, -d_ue_ds))
        th_den = max(1.0 + dt * (r_sum + 6.0 * max(0.0, d_ue_ds)), 1.0)
        th_step = clamp(th_num / th_den, 0.0, 1.0e-2)

        lam_raw = (th_step * d_ue_ds) / max(nu_mol, 1.0e-12)
        re_t = trans_re_theta_t_py(tu_inf, lam_raw)
        s_gam = trans_gamma_rate_py(u_tan_mag, th_step, lam_raw, re_t, nu_mol)
        g_num = g_old + dt * (g_adv + s_gam)
        g_den = max(1.0 + dt * (r_sum + s_gam), 1.0)
        g_step = clamp(g_num / g_den, 0.0, 1.0)

        gt_out = (g_step * (1.0 - bc), th_step * (1.0 - bc)) if bc > 0.0 else (g_step, th_step)
        ut_lam_sq, _ = thwaites_lam_utau_sq_py(u_tan_mag, gt_out[1], d_ue_ds, nu_mol, ut_turb * ut_turb)
        ut_eff, nut_eff = trans_blend_wall_state_py(ut_turb, nut_turb, ut_lam_sq, gt_out[0])
        return gt_out, gt_out[0], ut_eff, nut_eff, t_hat

    if phi <= 2.5 * d_min:
        big = 1.0e9
        best_p = big
        best_g = (g_old, th_old)
        cands = [
            (cm1[0][4] if (_is_fluid(cm1[0]) and cm1[0][4] < phi) else big, gtm[0]),
            (cp1[0][4] if (_is_fluid(cp1[0]) and cp1[0][4] < phi) else big, gtp[0]),
            (cm1[1][4] if (_is_fluid(cm1[1]) and cm1[1][4] < phi) else big, gtm[1]),
            (cp1[1][4] if (_is_fluid(cp1[1]) and cp1[1][4] < phi) else big, gtp[1]),
            (cm1[2][4] if (_is_fluid(cm1[2]) and cm1[2][4] < phi) else big, gtm[2]),
            (cp1[2][4] if (_is_fluid(cp1[2]) and cp1[2][4] < phi) else big, gtp[2]),
        ]
        # Exact pairwise tie-breaking matching Laminate select(pM <= pP, ...)
        b0 = cands[0] if cands[0][0] <= cands[1][0] else cands[1]
        b1 = cands[2] if cands[2][0] <= cands[3][0] else cands[3]
        b2 = cands[4] if cands[4][0] <= cands[5][0] else cands[5]
        b01 = b0 if b0[0] <= b1[0] else b1
        best_p, best_g = b01 if b01[0] <= b2[0] else b2
        gt_step = (clamp(best_g[0], 0.0, 1.0), clamp(best_g[1], 0.0, 1.0e-2)) if best_p < 0.5 * big else (g_old, th_old)
        gt_out = (gt_step[0] * (1.0 - bc), gt_step[1] * (1.0 - bc)) if bc > 0.0 else gt_step
        return gt_out, gt_out[0], ut_turb, nut_turb, t_hat

    vel_c = (c[6], c[7], c[8])
    r_sum = th_adv = g_adv = 0.0
    for ax in range(3):
        va = vel_c[ax]
        ra = abs(va) / max(dist_m[ax] if va >= 0.0 else dist_p[ax], 1.0e-12)
        up = gtm[ax] if va >= 0.0 else gtp[ax]
        r_sum += ra
        th_adv += ra * clamp(up[1], 0.0, 1.0e-2)
        g_adv += ra * clamp(up[0], 0.0, 1.0)
    inv_den = 1.0 / max(1.0 + dt * r_sum, 1.0)
    g_step = clamp((g_old + dt * g_adv) * inv_den, 0.0, 1.0)
    th_step = clamp((th_old + dt * th_adv) * inv_den, 0.0, 1.0e-2)
    gt_out = (g_step * (1.0 - bc), th_step * (1.0 - bc)) if bc > 0.0 else (g_step, th_step)
    return gt_out, 1.0, ut_turb, nut_turb, t_hat
