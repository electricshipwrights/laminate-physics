"""Independent 64-bit Python reference oracle for Balanced-Force CSF Surface Tension
and 3D 9-cell Height-Function Curvature in `stdlib/vof.lam`, `stdlib/vof.lay`, and
`lam_interfoam/interfoam.lam`.
"""
from __future__ import annotations

import math


def clamp_py(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def lerp_py(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def rho_of(a: float) -> float:
    return a * 998.8 + 1.2


def is_fluid_of(bc: float) -> float:
    return 1.0 if bc > -0.5 else 0.0


def not_solid_of(bc: float) -> float:
    return 1.0 if (bc > -0.5 or bc < -1.75) else 0.0


def sponge_of(bc: float) -> float:
    return bc if bc > 0.0 else 0.0


def shift3d(arr, dims, delta):
    nx, ny, nz = dims
    dx, dy, dz = delta
    out = [None] * (nx * ny * nz)
    for ix in range(nx):
        sx = (ix + dx) % nx
        for iy in range(ny):
            sy = (iy + dy) % ny
            for iz in range(nz):
                sz = (iz + dz) % nz
                out[(ix * ny + iy) * nz + iz] = arr[(sx * ny + sy) * nz + sz]
    return out


def csf_face_curv_py(k_l: float, m_l: float, k_r: float, m_r: float) -> float:
    has_l = m_l > 0.5
    has_r = m_r > 0.5
    if has_l and has_r:
        return 0.5 * (k_l + k_r)
    if has_l:
        return k_l
    if has_r:
        return k_r
    return 0.0


def csf_hf_curv_3x3_py(h_mm, h_m0, h_mp, h_0m, h_00, h_0p, h_pm, h_p0, h_pp, dx: float) -> float:
    hu = 0.5 * (h_p0 - h_m0)
    hv = 0.5 * (h_0p - h_0m)
    huu = h_p0 - 2.0 * h_00 + h_m0
    hvv = h_0p - 2.0 * h_00 + h_0m
    huv = 0.25 * (h_pp - h_pm - h_mp + h_mm)
    g2 = 1.0 + hu * hu + hv * hv
    inv_g = 1.0 / math.sqrt(g2)
    inv_g3 = inv_g * (inv_g * inv_g)
    num = huu * (1.0 + hv * hv) + hvv * (1.0 + hu * hu) - 2.0 * hu * hv * huv
    inv_dx = 1.0 / max(dx, 1.0e-12)
    k_max = 2.0 * inv_dx
    return clamp_py(-(num * inv_g3) * inv_dx, -k_max, k_max)


def _smooth_1d(f, fm, dims, delta):
    neg1 = (-delta[0], -delta[1], -delta[2])
    f_m = shift3d(f, dims, neg1)
    f_p = shift3d(f, dims, delta)
    m_m = shift3d(fm, dims, neg1)
    m_p = shift3d(fm, dims, delta)
    return [
        0.25 * (am if mm > 0.5 else fc) + 0.5 * fc + 0.25 * (ap if mp > 0.5 else fc)
        for fc, am, ap, mm, mp in zip(f, f_m, f_p, m_m, m_p)
    ]


def _smooth_3d(f, fm, dims):
    fx = _smooth_1d(f, fm, dims, (1, 0, 0))
    fy = _smooth_1d(fx, fm, dims, (0, 1, 0))
    return _smooth_1d(fy, fm, dims, (0, 0, 1))


def _col_sum9_axis(alpha, s3, dims, delta):
    ax_len = dims[0] if delta[0] != 0 else (dims[1] if delta[1] != 0 else dims[2])
    has_9 = ax_len >= 9
    m3 = (-3 * delta[0], -3 * delta[1], -3 * delta[2])
    p3 = (3 * delta[0], 3 * delta[1], 3 * delta[2])
    m4 = (-4 * delta[0], -4 * delta[1], -4 * delta[2])
    p4 = (4 * delta[0], 4 * delta[1], 4 * delta[2])
    s_m3 = shift3d(s3, dims, m3)
    s_p3 = shift3d(s3, dims, p3)
    a_m4 = shift3d(alpha, dims, m4)
    a_p4 = shift3d(alpha, dims, p4)
    eps = 1.0e-4
    one_m_eps = 1.0 - eps
    out = []
    for sc, sm3, sp3, am4, ap4 in zip(s3, s_m3, s_p3, a_m4, a_p4):
        h9 = sm3[0] + sc[0] + sp3[0]
        m9 = sm3[1] + sc[1] + sp3[1]
        if has_9 and m9 >= 8.5 and am4 >= one_m_eps and ap4 <= eps:
            d = 1.0
        elif has_9 and m9 >= 8.5 and am4 <= eps and ap4 >= one_m_eps:
            d = -1.0
        else:
            d = 0.0
        out.append((h9, d))
    return out


def _hf_curv_axis(h9, dims, d1, d2, dx: float):
    mm = shift3d(h9, dims, (-d1[0] - d2[0], -d1[1] - d2[1], -d1[2] - d2[2]))
    m0 = shift3d(h9, dims, (-d1[0], -d1[1], -d1[2]))
    mp = shift3d(h9, dims, (-d1[0] + d2[0], -d1[1] + d2[1], -d1[2] + d2[2]))
    zm = shift3d(h9, dims, (-d2[0], -d2[1], -d2[2]))
    zp = shift3d(h9, dims, (d2[0], d2[1], d2[2]))
    pm = shift3d(h9, dims, (d1[0] - d2[0], d1[1] - d2[1], d1[2] - d2[2]))
    p0 = shift3d(h9, dims, (d1[0], d1[1], d1[2]))
    pp = shift3d(h9, dims, (d1[0] + d2[0], d1[1] + d2[1], d1[2] + d2[2]))
    out = []
    for h00, hmm, hm0, hmp, h0m, h0p, hpm, hp0, hpp in zip(h9, mm, m0, mp, zm, zp, pm, p0, pp):
        dsum = hmm[1] + hm0[1] + hmp[1] + h0m[1] + h00[1] + h0p[1] + hpm[1] + hp0[1] + hpp[1]
        if abs(dsum) >= 8.5:
            out.append((csf_hf_curv_3x3_py(hmm[0], hm0[0], hmp[0], h0m[0], h00[0], h0p[0], hpm[0], hp0[0], hpp[0], dx), 1.0))
        else:
            out.append((0.0, 0.0))
    return out


def _select_best_hf_curv(n_hat, hf_x, hf_y, hf_z, if_tag):
    hf_best = []
    for nc, kx, ky, kz, tag in zip(n_hat, hf_x, hf_y, hf_z, if_tag):
        if tag <= 0.5:
            hf_best.append((0.0, 0.0))
        else:
            wx = abs(nc[0]) + 1.0e-6 if kx[1] > 0.5 else -1.0
            wy = abs(nc[1]) + 1.0e-6 if ky[1] > 0.5 else -1.0
            wz = abs(nc[2]) + 1.0e-6 if kz[1] > 0.5 else -1.0
            if wx > 0.0 and wx >= wy and wx >= wz:
                hf_best.append((kx[0], 1.0))
            elif wy > 0.0 and wy >= wz:
                hf_best.append((ky[0], 1.0))
            elif wz > 0.0:
                hf_best.append((kz[0], 1.0))
            else:
                hf_best.append((0.0, 0.0))
    return hf_best


def oracle_if0_csf_curvature(grid, dims, dx: float):
    alpha = [c[0] for c in grid]
    fm = [is_fluid_of(c[3]) for c in grid]
    eps_if = 1.0e-4
    one_m_if = 1.0 - eps_if

    axm, axp = shift3d(alpha, dims, (-1, 0, 0)), shift3d(alpha, dims, (1, 0, 0))
    aym, ayp = shift3d(alpha, dims, (0, -1, 0)), shift3d(alpha, dims, (0, 1, 0))
    azm, azp = shift3d(alpha, dims, (0, 0, -1)), shift3d(alpha, dims, (0, 0, 1))
    mxm, mxp = shift3d(fm, dims, (-1, 0, 0)), shift3d(fm, dims, (1, 0, 0))
    mym, myp = shift3d(fm, dims, (0, -1, 0)), shift3d(fm, dims, (0, 1, 0))
    mzm, mzp = shift3d(fm, dims, (0, 0, -1)), shift3d(fm, dims, (0, 0, 1))

    s3x, s3y, s3z, if_tag = [], [], [], []
    for i in range(len(alpha)):
        ac = alpha[i]
        mc = fm[i]
        fxm = axm[i] if mxm[i] > 0.5 else ac
        fxp = axp[i] if mxp[i] > 0.5 else ac
        fym = aym[i] if mym[i] > 0.5 else ac
        fyp = ayp[i] if myp[i] > 0.5 else ac
        fzm = azm[i] if mzm[i] > 0.5 else ac
        fzp = azp[i] if mzp[i] > 0.5 else ac
        min_nb = min(ac, fxm, fxp, fym, fyp, fzm, fzp)
        max_nb = max(ac, fxm, fxp, fym, fyp, fzm, fzp)
        is_frac = ac > eps_if and ac < one_m_if
        is_sharp = (ac >= one_m_if and min_nb <= eps_if) or (ac <= eps_if and max_nb >= one_m_if)
        if_tag.append(1.0 if (mc > 0.5 and (is_frac or is_sharp)) else 0.0)
        s3x.append((axm[i] + ac + axp[i], mxm[i] + mc + mxp[i]))
        s3y.append((aym[i] + ac + ayp[i], mym[i] + mc + myp[i]))
        s3z.append((azm[i] + ac + azp[i], mzm[i] + mc + mzp[i]))

    h9x = _col_sum9_axis(alpha, s3x, dims, (1, 0, 0))
    h9y = _col_sum9_axis(alpha, s3y, dims, (0, 1, 0))
    h9z = _col_sum9_axis(alpha, s3z, dims, (0, 0, 1))
    hf_x = _hf_curv_axis(h9x, dims, (0, 1, 0), (0, 0, 1), dx)
    hf_y = _hf_curv_axis(h9y, dims, (1, 0, 0), (0, 0, 1), dx)
    hf_z = _hf_curv_axis(h9z, dims, (1, 0, 0), (0, 1, 0), dx)

    a_sm1 = _smooth_3d(alpha, fm, dims)
    a_sm2 = _smooth_3d(a_sm1, fm, dims)
    sxm, sxp = shift3d(a_sm2, dims, (-1, 0, 0)), shift3d(a_sm2, dims, (1, 0, 0))
    sym, syp = shift3d(a_sm2, dims, (0, -1, 0)), shift3d(a_sm2, dims, (0, 1, 0))
    szm, szp = shift3d(a_sm2, dims, (0, 0, -1)), shift3d(a_sm2, dims, (0, 0, 1))

    n_hat = []
    for i in range(len(alpha)):
        ac = a_sm2[i]
        sxm_w = 1.0 if mxm[i] > 0.5 else 0.0
        sxp_w = 1.0 if mxp[i] > 0.5 else 0.0
        sym_w = 1.0 if mym[i] > 0.5 else 0.0
        syp_w = 1.0 if myp[i] > 0.5 else 0.0
        szm_w = 1.0 if mzm[i] > 0.5 else 0.0
        szp_w = 1.0 if mzp[i] > 0.5 else 0.0
        gx = ((sxp[i] if mxp[i] > 0.5 else ac) - (sxm[i] if mxm[i] > 0.5 else ac)) / max(sxm_w + sxp_w, 1.0)
        gy = ((syp[i] if myp[i] > 0.5 else ac) - (sym[i] if mym[i] > 0.5 else ac)) / max(sym_w + syp_w, 1.0)
        gz = ((szp[i] if mzp[i] > 0.5 else ac) - (szm[i] if mzm[i] > 0.5 else ac)) / max(szm_w + szp_w, 1.0)
        gsq = gx * gx + gy * gy + gz * gz
        if gsq > 1.0e-12:
            inv_g = 1.0 / math.sqrt(gsq)
            n_hat.append((gx * inv_g, gy * inv_g, gz * inv_g))
        else:
            n_hat.append((0.0, 0.0, 0.0))

    hf_best = _select_best_hf_curv(n_hat, hf_x, hf_y, hf_z, if_tag)

    nxm, nxp = shift3d(n_hat, dims, (-1, 0, 0)), shift3d(n_hat, dims, (1, 0, 0))
    nym, nyp = shift3d(n_hat, dims, (0, -1, 0)), shift3d(n_hat, dims, (0, 1, 0))
    nzm, nzp = shift3d(n_hat, dims, (0, 0, -1)), shift3d(n_hat, dims, (0, 0, 1))
    hxm, hxp = shift3d(hf_best, dims, (-1, 0, 0)), shift3d(hf_best, dims, (1, 0, 0))
    hym, hyp = shift3d(hf_best, dims, (0, -1, 0)), shift3d(hf_best, dims, (0, 1, 0))
    hzm, hzp = shift3d(hf_best, dims, (0, 0, -1)), shift3d(hf_best, dims, (0, 0, 1))

    inv_dx = 1.0 / max(dx, 1.0e-12)
    k_max = 2.0 * inv_dx
    out = []
    for i in range(len(alpha)):
        if if_tag[i] <= 0.5:
            out.append((0.0, 0.0))
        elif hf_best[i][1] > 0.5:
            out.append((hf_best[i][0], 1.0))
        else:
            nb = (hxm[i], hxp[i], hym[i], hyp[i], hzm[i], hzp[i])
            nb_cnt = sum(x[1] for x in nb)
            if nb_cnt > 0.5:
                nb_sum = sum(x[0] * x[1] for x in nb)
                out.append((nb_sum / nb_cnt, 1.0))
            else:
                nc = n_hat[i]
                sx = (1.0 if mxp[i] > 0.5 else 0.0) + (1.0 if mxm[i] > 0.5 else 0.0)
                sy = (1.0 if myp[i] > 0.5 else 0.0) + (1.0 if mym[i] > 0.5 else 0.0)
                sz = (1.0 if mzp[i] > 0.5 else 0.0) + (1.0 if mzm[i] > 0.5 else 0.0)
                gx_n = ((nxp[i][0] if mxp[i] > 0.5 else nc[0]) - (nxm[i][0] if mxm[i] > 0.5 else nc[0])) / max(sx, 1.0)
                gy_n = ((nyp[i][1] if myp[i] > 0.5 else nc[1]) - (nym[i][1] if mym[i] > 0.5 else nc[1])) / max(sy, 1.0)
                gz_n = ((nzp[i][2] if mzp[i] > 0.5 else nc[2]) - (nzm[i][2] if mzm[i] > 0.5 else nc[2])) / max(sz, 1.0)
                div_n = (gx_n + gy_n + gz_n) * inv_dx
                out.append((clamp_py(-div_n, -k_max, k_max), 1.0))
    return out


def oracle_if3_prgh_rhs_csf(grid, curv, dims, cfg, sigma: float):
    dt, dx = cfg[0], cfg[1]
    dt_over_dx = dt / dx
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nbr_m = [shift3d(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    nbr_p = [shift3d(grid, dims, d) for d in axes]
    kn_m = [shift3d(curv, dims, (-d[0], -d[1], -d[2])) for d in axes]
    kn_p = [shift3d(curv, dims, d) for d in axes]
    out = []
    for i, c in enumerate(grid):
        bc = c[3]
        if bc <= -0.5:
            out.append((c[0], c[1], c[2], bc, c[4], c[5], c[6], 0.0, 0.0, 0.0))
            continue
        a_c = c[0]
        rho_c = rho_of(a_c)
        gz = c[2]
        k_c = curv[i]
        div_uf = 0.0
        for ax in range(3):
            vc = c[4 + ax]
            cm, cp = nbr_m[ax][i], nbr_p[ax][i]
            km, kp = kn_m[ax][i], kn_p[ax][i]
            if cp[3] > -0.5 or cp[3] < -1.75:
                rho_p = rho_of(cp[0])
                inv_rp = 2.0 / (rho_c + rho_p)
                base_p = 0.5 * (vc + cp[4 + ax]) + dt_over_dx * inv_rp * (0.5 * (gz + cp[2])) * (rho_p - rho_c)
                if sigma > 0.0:
                    uf_e = base_p + dt_over_dx * inv_rp * sigma * csf_face_curv_py(k_c[0], k_c[1], kp[0], kp[1]) * (cp[0] - a_c)
                else:
                    uf_e = base_p
            else:
                uf_e = 0.0
            if cm[3] > -0.5 or cm[3] < -1.75:
                rho_m = rho_of(cm[0])
                inv_rm = 2.0 / (rho_c + rho_m)
                base_m = 0.5 * (cm[4 + ax] + vc) + dt_over_dx * inv_rm * (0.5 * (cm[2] + gz)) * (rho_c - rho_m)
                if sigma > 0.0:
                    uf_w = base_m + dt_over_dx * inv_rm * sigma * csf_face_curv_py(km[0], km[1], k_c[0], k_c[1]) * (a_c - cm[0])
                else:
                    uf_w = base_m
            else:
                uf_w = 0.0
            div_uf += uf_e - uf_w
        rhs_new = (dx / dt) * div_uf
        p_clean = c[7] * (1.0 - bc) if bc > 0.0 else c[7]
        out.append((c[0], c[1], c[2], bc, c[4], c[5], c[6], p_clean, p_clean, rhs_new))
    return out


def oracle_if5_vel_correct_csf(grid, curv, dims, cfg, sigma: float):
    dt, dx, u_inf = cfg[0], cfg[1], cfg[2]
    dt_inv_dx = dt / dx
    u_cap = 2.5 * dx / max(dt, 1e-12)
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nbr_m = [shift3d(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    nbr_p = [shift3d(grid, dims, d) for d in axes]
    kn_m = [shift3d(curv, dims, (-d[0], -d[1], -d[2])) for d in axes]
    kn_p = [shift3d(curv, dims, d) for d in axes]
    targets = (u_inf, 0.0, 0.0)
    out = []
    for i, c in enumerate(grid):
        bc = c[3]
        if bc <= -0.5:
            if bc < -1.75:
                czm = nbr_m[2][i]
                out.append((c[0], c[1], c[2], bc, czm[4], czm[5], czm[6], c[7], c[8], c[9]))
            else:
                out.append((c[0], c[1], c[2], bc, 0.0, 0.0, 0.0, c[7], c[8], c[9]))
            continue
        a_c = c[0]
        rho_c = rho_of(a_c)
        gz = c[2]
        sp = sponge_of(bc)
        p_rgh = c[7]
        k_c = curv[i]
        v_new = []
        for ax in range(3):
            cm, cp = nbr_m[ax][i], nbr_p[ax][i]
            km, kp = kn_m[ax][i], kn_p[ax][i]
            op_p = not_solid_of(cp[3])
            op_m = not_solid_of(cm[3])
            if op_p > 0.5:
                rho_p = rho_of(cp[0])
                csf_p = sigma * csf_face_curv_py(k_c[0], k_c[1], kp[0], kp[1]) * (cp[0] - a_c) if sigma > 0.0 else 0.0
                gp_p = (2.0 / (rho_c + rho_p)) * ((cp[7] - p_rgh) - 0.5 * (gz + cp[2]) * (rho_p - rho_c) - csf_p)
            else:
                gp_p = 0.0
            if op_m > 0.5:
                rho_m = rho_of(cm[0])
                csf_m = sigma * csf_face_curv_py(km[0], km[1], k_c[0], k_c[1]) * (a_c - cm[0]) if sigma > 0.0 else 0.0
                gp_m = (2.0 / (rho_c + rho_m)) * ((p_rgh - cm[7]) - 0.5 * (cm[2] + gz) * (rho_c - rho_m) - csf_m)
            else:
                gp_m = 0.0
            dt_step = 0.5 * dt_inv_dx if (op_p + op_m > 1.5) else dt_inv_dx
            vc = clamp_py(c[4 + ax] - dt_step * (gp_p + gp_m), -u_cap, u_cap)
            v_new.append((1.0 - sp) * vc + sp * targets[ax] if sp > 0.0 else vc)
        out.append((c[0], c[1], c[2], bc, v_new[0], v_new[1], v_new[2], c[7], c[8], c[9]))
    return out


def oracle_if5_vof_vel_step_csf(grid, curv, dims, cfg, sigma: float, vof_adaptive_subcycles_py):
    dt, dx, _, c_alpha, _, _ = cfg
    w_cic = clamp_py(c_alpha, 0.0, 1.0)
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nbr_p1 = [shift3d(grid, dims, d) for d in axes]
    kn_p1 = [shift3d(curv, dims, d) for d in axes]

    op_axes, phi_full_axes = [], []
    max_phi = 0.0
    for ax in range(3):
        ops, phis = [], []
        for i, cL in enumerate(grid):
            cR = nbr_p1[ax][i]
            kL, kR = curv[i], kn_p1[ax][i]
            if cL[3] <= -0.5 or cR[3] <= -0.5:
                ops.append(0.0); phis.append(0.0)
            else:
                aL, aR = cL[0], cR[0]
                rhoL, rhoR = rho_of(aL), rho_of(aR)
                betaF = 2.0 / (rhoL + rhoR)
                gzF = 0.5 * (cL[2] + cR[2])
                csf_dp = sigma * csf_face_curv_py(kL[0], kL[1], kR[0], kR[1]) * (aR - aL) if sigma > 0.0 else 0.0
                dpBf = (cR[7] - cL[7]) - gzF * (rhoR - rhoL) - csf_dp
                phiRaw = 0.5 * (cL[4 + ax] + cR[4 + ax]) - (dt / dx) * betaF * dpBf
                phiFull = (dt / dx) * phiRaw
                max_phi = max(max_phi, abs(phiFull))
                ops.append(1.0); phis.append(phiFull)
        op_axes.append(ops); phi_full_axes.append(phis)

    n_sub = vof_adaptive_subcycles_py(max_phi)
    inv_n = 1.0 / float(n_sub)
    phi_axes = [[clamp_py(p * inv_n, -0.165, 0.165) for p in phis] for phis in phi_full_axes]
    op_w_axes = [shift3d(op_axes[ax], dims, (-d[0], -d[1], -d[2])) for ax, d in enumerate(axes)]
    op_ee_axes = [shift3d(op_axes[ax], dims, d) for ax, d in enumerate(axes)]

    a_cur = [c[0] for c in grid]
    for _ in range(n_sub):
        am1 = [shift3d(a_cur, dims, (-d[0], -d[1], -d[2])) for d in axes]
        ap1 = [shift3d(a_cur, dims, d) for d in axes]
        ap2 = [shift3d(a_cur, dims, (2 * d[0], 2 * d[1], 2 * d[2])) for d in axes]
        gsq = []
        for idx, ac in enumerate(a_cur):
            s = 0.0
            for ax in range(3):
                da = 0.5 * (lerp_py(ac, ap1[ax][idx], op_axes[ax][idx]) - lerp_py(ac, am1[ax][idx], op_w_axes[ax][idx]))
                s += da * da
            gsq.append(s)
        gsq_p1 = [shift3d(gsq, dims, d) for d in axes]

        ex_axes = []
        for ax in range(3):
            ef = []
            for idx, aL in enumerate(a_cur):
                aR = ap1[ax][idx]
                aLL_ref = lerp_py(aL, am1[ax][idx], op_w_axes[ax][idx])
                aRR_ref = lerp_py(aR, ap2[ax][idx], op_ee_axes[ax][idx])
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
                ef.append((f_upw, (s_ph * s_up) * lerp_py(mVl, mCic, w_cic)))
            ex_axes.append(ef)

        wx_axes = [shift3d(ex_axes[ax], dims, (-d[0], -d[1], -d[2])) for ax, d in enumerate(axes)]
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
            r_lims.append((min(1.0, max(0.0, 1.0 - a_low) / (p_in + 1e-12)), min(1.0, max(0.0, a_low) / (p_out + 1e-12))))

        r_p1 = [shift3d(r_lims, dims, d) for d in axes]
        ftot_axes = []
        for ax in range(3):
            ft = []
            for idx in range(len(a_cur)):
                ue, ae = ex_axes[ax][idx]
                rL, rR = r_lims[idx], r_p1[ax][idx]
                lim = min(rL[1], rR[0]) if ae >= 0.0 else min(rL[0], rR[1])
                ft.append(ue + ae * lim)
            ftot_axes.append(ft)
        ftot_w = [shift3d(ftot_axes[ax], dims, (-d[0], -d[1], -d[2])) for ax, d in enumerate(axes)]

        a_next = []
        for idx, (ac, c) in enumerate(zip(a_cur, grid)):
            div_tot = sum(ftot_axes[ax][idx] - ftot_w[ax][idx] for ax in range(3))
            gz, bc = c[2], c[3]
            a_adv = clamp_py(ac - div_tot, 0.0, 1.0)
            sp = sponge_of(bc)
            a_inf = 1.0 if gz < 0.0 else 0.0
            a_next.append(clamp_py(lerp_py(a_adv, a_inf, sp), 0.0, 1.0) * is_fluid_of(bc))
        a_cur = a_next

    vel_cells = oracle_if5_vel_correct_csf(grid, curv, dims, cfg, sigma)
    out = []
    for c_old, c_vel, kc, a_new in zip(grid, vel_cells, curv, a_cur):
        a_old, nu_t, gz, bc, _, _, _, p_old, _, rhs = c_old
        _, _, _, _, u_n, v_n, w_n, _, _, _ = c_vel
        if bc <= -0.5:
            out.append((a_new, nu_t, gz, bc, u_n, v_n, w_n, 0.0, p_old, rhs))
        else:
            csf_shift = sigma * kc[0] * (a_new - a_old) if (sigma > 0.0 and kc[1] > 0.5) else 0.0
            p_warm = p_old + (rho_of(a_new) - rho_of(a_old)) * gz + csf_shift
            out.append((a_new, nu_t, gz, bc, u_n, v_n, w_n, p_warm, p_old, rhs))
    return out


def oracle_if1_plic_advect_csf(grid, curv, dims, cfg, sigma: float, vof_adaptive_plic_pairs_py):
    import plic_vof_oracle as pvo
    dt, dx = cfg[0], cfg[1]
    dt_inv_dx = dt / dx
    u_cap = 2.5 * dx / max(dt, 1e-12)
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nbr_m1 = [shift3d(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    nbr_p1 = [shift3d(grid, dims, d) for d in axes]
    kn_m1 = [shift3d(curv, dims, (-d[0], -d[1], -d[2])) for d in axes]
    kn_p1 = [shift3d(curv, dims, d) for d in axes]

    g_pres = []
    for i, c in enumerate(grid):
        if c[3] <= -0.5:
            g_pres.append((0.0, 0.0, 0.0))
            continue
        a_c, rho_c, gz, p_c, k_c = c[0], rho_of(c[0]), c[2], c[7], curv[i]
        gp_vec = []
        for ax in range(3):
            cm, cp = nbr_m1[ax][i], nbr_p1[ax][i]
            km, kp = kn_m1[ax][i], kn_p1[ax][i]
            op_p, op_m = not_solid_of(cp[3]), not_solid_of(cm[3])
            if op_p > 0.5:
                rho_p = rho_of(cp[0])
                csf_p = sigma * csf_face_curv_py(k_c[0], k_c[1], kp[0], kp[1]) * (cp[0] - a_c) if sigma > 0.0 else 0.0
                gp_p = (2.0 / (rho_c + rho_p)) * ((cp[7] - p_c) - 0.5 * (gz + cp[2]) * (rho_p - rho_c) - csf_p)
            else:
                gp_p = 0.0
            if op_m > 0.5:
                rho_m = rho_of(cm[0])
                csf_m = sigma * csf_face_curv_py(km[0], km[1], k_c[0], k_c[1]) * (a_c - cm[0]) if sigma > 0.0 else 0.0
                gp_m = (2.0 / (rho_c + rho_m)) * ((p_c - cm[7]) - 0.5 * (cm[2] + gz) * (rho_c - rho_m) - csf_m)
            else:
                gp_m = 0.0
            dt_step = 0.5 * dt_inv_dx if (op_p + op_m > 1.5) else dt_inv_dx
            gp_vec.append(dt_step * (gp_p + gp_m))
        g_pres.append(tuple(gp_vec))

    g_p1 = [shift3d(g_pres, dims, d) for d in axes]
    op_axes, phi_full_axes = [], []
    max_phi = 0.0
    for ax in range(3):
        ops, phis = [], []
        for i, cL in enumerate(grid):
            cR = nbr_p1[ax][i]
            kL, kR = curv[i], kn_p1[ax][i]
            if cL[3] <= -0.5 or cR[3] <= -0.5:
                ops.append(0.0); phis.append(0.0)
            else:
                aL, aR = cL[0], cR[0]
                rhoL, rhoR = rho_of(aL), rho_of(aR)
                betaF = 2.0 / (rhoL + rhoR)
                gzF = 0.5 * (cL[2] + cR[2])
                csf_dp = sigma * csf_face_curv_py(kL[0], kL[1], kR[0], kR[1]) * (aR - aL) if sigma > 0.0 else 0.0
                uStarL = cL[4 + ax] + g_pres[i][ax]
                uStarR = cR[4 + ax] + g_p1[ax][i][ax]
                dpBf = (cR[7] - cL[7]) - gzF * (rhoR - rhoL) - csf_dp
                phiRaw = 0.5 * (uStarL + uStarR) - (dt / dx) * betaF * dpBf
                phiFull = (dt / dx) * phiRaw
                max_phi = max(max_phi, abs(phiFull))
                ops.append(1.0); phis.append(phiFull)
        op_axes.append(ops); phi_full_axes.append(phis)

    n_pairs = vof_adaptive_plic_pairs_py(max_phi)
    inv_n = 0.5 / float(n_pairs)
    op_phi_axes = [
        [(o, clamp_py(p * inv_n, -0.165, 0.165)) for o, p in zip(op_axes[ax], phi_full_axes[ax])]
        for ax in range(3)
    ]

    op_x, op_y, op_z = op_phi_axes[0], op_phi_axes[1], op_phi_axes[2]
    ones = [1.0] * len(grid)
    a_cur = [c[0] for c in grid]
    v_cur = [(c[4], c[5], c[6]) for c in grid]
    for _ in range(n_pairs):
        a1_raw, v1_raw = pvo.plic_mom_wy_step_volfrac_xyz(
            a_cur, v_cur, ones, op_x, op_y, op_z, dims, u_cap, cancel_dil3=True, f32=True, gate_open=False
        )
        a1, v1 = [], []
        for c, a, v in zip(grid, a1_raw, v1_raw):
            gz, bc = c[2], c[3]
            a_adv = clamp_py(a, 0.0, 1.0)
            sp = sponge_of(bc)
            a_out = clamp_py(lerp_py(a_adv, 1.0 if gz < 0.0 else 0.0, sp), 0.0, 1.0) * is_fluid_of(bc)
            v_out = (v if bc < -1.75 else (0.0, 0.0, 0.0)) if bc <= -0.5 else v
            a1.append(a_out); v1.append(v_out)
        a2_raw, v2_raw = pvo.plic_mom_wy_step_volfrac_zyx(
            a1, v1, ones, op_x, op_y, op_z, dims, u_cap, cancel_dil3=True, f32=True, gate_open=False
        )
        v2_zm = shift3d(v2_raw, dims, (0, 0, -1))
        a_cur, v_cur = [], []
        for c, a, v, vzm in zip(grid, a2_raw, v2_raw, v2_zm):
            gz, bc = c[2], c[3]
            a_adv = clamp_py(a, 0.0, 1.0)
            sp = sponge_of(bc)
            a_out = clamp_py(lerp_py(a_adv, 1.0 if gz < 0.0 else 0.0, sp), 0.0, 1.0) * is_fluid_of(bc)
            v_out = (vzm if bc < -1.75 else (0.0, 0.0, 0.0)) if bc <= -0.5 else v
            a_cur.append(a_out); v_cur.append(v_out)

    out = []
    for c, kc, a_new, v_new in zip(grid, curv, a_cur, v_cur):
        a_old, nu_t, gz, bc, _, _, _, p_old, _, rhs = c
        if bc <= -0.5:
            out.append((a_new, nu_t, gz, bc, v_new[0], v_new[1], v_new[2], 0.0, p_old, rhs))
        else:
            csf_shift = sigma * kc[0] * (a_new - a_old) if (sigma > 0.0 and kc[1] > 0.5) else 0.0
            p_warm = p_old + (rho_of(a_new) - rho_of(a_old)) * gz + csf_shift
            out.append((a_new, nu_t, gz, bc, v_new[0], v_new[1], v_new[2], p_warm, p_old, rhs))
    return out
