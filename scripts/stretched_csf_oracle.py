"""Independent 64-bit Python reference oracle for Rectilinear Stretched-Grid
Balanced-Force CSF Surface Tension and 2nd-Order Non-Uniform 3D Height-Function
Curvature in `stdlib/vof.lam`, `stdlib/vof.lay`, `lam_interfoam/interfoam.lam`,
and `lam_interfoam/interfoam.lay`.
"""
from __future__ import annotations

import math
import stretched_oracles as so


def clamp_py(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def lerp_py(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def rho_of(a: float) -> float:
    return a * 998.8 + 1.2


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


def csf_stretched_face_curv_py(
    k_l: float, m_l: float, k_r: float, m_r: float, d_l: float, d_r: float,
) -> float:
    has_l = m_l > 0.5
    has_r = m_r > 0.5
    k_lin = (d_r * k_l + d_l * k_r) / max(d_l + d_r, 1.0e-12)
    if has_l and has_r:
        return k_lin
    if has_l:
        return k_l
    if has_r:
        return k_r
    return 0.0


def csf_stretched_hf_curv_3x3_py(
    h_mm: float, h_m0: float, h_mp: float,
    h_0m: float, h_00: float, h_0p: float,
    h_pm: float, h_p0: float, h_pp: float,
    hu_l: float, hu_r: float, hv_l: float, hv_r: float, d_min: float,
) -> float:
    h_l = max(hu_l, 1.0e-12)
    h_r = max(hu_r, 1.0e-12)
    h_u = h_l + h_r
    inv_u = 1.0 / (h_l * h_r * h_u)
    h_l2 = h_l * h_l
    h_r2 = h_r * h_r

    k_l = max(hv_l, 1.0e-12)
    k_r = max(hv_r, 1.0e-12)
    h_v = k_l + k_r
    inv_v = 1.0 / (k_l * k_r * h_v)
    k_l2 = k_l * k_l
    k_r2 = k_r * k_r

    hu = (h_l2 * (h_p0 - h_00) + h_r2 * (h_00 - h_m0)) * inv_u
    hv = (k_l2 * (h_0p - h_00) + k_r2 * (h_00 - h_0m)) * inv_v
    huu = 2.0 * ((h_p0 - h_00) / h_r - (h_00 - h_m0) / h_l) / h_u
    hvv = 2.0 * ((h_0p - h_00) / k_r - (h_00 - h_0m) / k_l) / h_v

    hu_p = (h_l2 * (h_pp - h_0p) + h_r2 * (h_0p - h_mp)) * inv_u
    hu_m = (h_l2 * (h_pm - h_0m) + h_r2 * (h_0m - h_mm)) * inv_u
    huv = (k_l2 * (hu_p - hu) + k_r2 * (hu - hu_m)) * inv_v

    g2 = 1.0 + hu * hu + hv * hv
    inv_g = 1.0 / math.sqrt(g2)
    inv_g3 = inv_g * (inv_g * inv_g)
    num = huu * (1.0 + hv * hv) + hvv * (1.0 + hu * hu) - 2.0 * hu * hv * huv
    k_max = 2.0 / max(d_min, 1.0e-12)
    return clamp_py(-(num * inv_g3), -k_max, k_max)


def projected_stretched_face_flux_full_csf_py(
    a_l: float, a_r: float, vel_l: float, vel_r: float, p_l: float, p_r: float,
    gz_l: float, gz_r: float, k_l: float, m_l: float, k_r: float, m_r: float,
    d_l: float, d_r: float, area_f: float, open_vof: float, dt_proj: float,
    dx_ref: float, sigma: float,
) -> float:
    d_sum = max(d_l + d_r, 1.0e-12)
    dist_f = 0.5 * d_sum
    rho_l = rho_of(a_l)
    rho_r = rho_of(a_r)
    beta_f = 2.0 / (rho_l + rho_r)
    gz_f = (d_r * gz_l + d_l * gz_r) / d_sum
    u_f = (d_r * vel_l + d_l * vel_r) / d_sum
    csf_dp = sigma * csf_stretched_face_curv_py(k_l, m_l, k_r, m_r, d_l, d_r) * (a_r - a_l) if sigma > 0.0 else 0.0
    dp_bf = (p_r - p_l) - gz_f * (rho_r - rho_l) - csf_dp
    u_proj = (u_f - (dt_proj / dist_f) * beta_f * dp_bf) * open_vof
    dx_ref3 = max(dx_ref ** 3, 1.0e-18)
    return (dt_proj * area_f / dx_ref3) * u_proj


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


def _col_sum9_stretched_axis(alpha, s3, dims, delta):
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


def _hf_curv_stretched_axis(h9, dxyz, dims, d1, d2, ax_u: int, ax_v: int):
    mm = shift3d(h9, dims, (-d1[0] - d2[0], -d1[1] - d2[1], -d1[2] - d2[2]))
    m0 = shift3d(h9, dims, (-d1[0], -d1[1], -d1[2]))
    mp = shift3d(h9, dims, (-d1[0] + d2[0], -d1[1] + d2[1], -d1[2] + d2[2]))
    zm = shift3d(h9, dims, (-d2[0], -d2[1], -d2[2]))
    zp = shift3d(h9, dims, (d2[0], d2[1], d2[2]))
    pm = shift3d(h9, dims, (d1[0] - d2[0], d1[1] - d2[1], d1[2] - d2[2]))
    p0 = shift3d(h9, dims, (d1[0], d1[1], d1[2]))
    pp = shift3d(h9, dims, (d1[0] + d2[0], d1[1] + d2[1], d1[2] + d2[2]))

    d_um = shift3d(dxyz, dims, (-d1[0], -d1[1], -d1[2]))
    d_up = shift3d(dxyz, dims, (d1[0], d1[1], d1[2]))
    d_vm = shift3d(dxyz, dims, (-d2[0], -d2[1], -d2[2]))
    d_vp = shift3d(dxyz, dims, (d2[0], d2[1], d2[2]))

    out = []
    for c00, cmm, cm0, cmp_, c0m, c0p, cpm, cp0, cpp, dc, dum, dup, dvm, dvp in zip(
        h9, mm, m0, mp, zm, zp, pm, p0, pp, dxyz, d_um, d_up, d_vm, d_vp,
    ):
        d0 = c00[1]
        ok = (
            abs(d0) > 0.5
            and cmm[1] * d0 > 0.5 and cm0[1] * d0 > 0.5 and cmp_[1] * d0 > 0.5
            and c0m[1] * d0 > 0.5 and c0p[1] * d0 > 0.5
            and cpm[1] * d0 > 0.5 and cp0[1] * d0 > 0.5 and cpp[1] * d0 > 0.5
        )
        if ok:
            hu_l = 0.5 * (dum[ax_u] + dc[ax_u])
            hu_r = 0.5 * (dc[ax_u] + dup[ax_u])
            hv_l = 0.5 * (dvm[ax_v] + dc[ax_v])
            hv_r = 0.5 * (dc[ax_v] + dvp[ax_v])
            d_min = min(dc[0], dc[1], dc[2])
            k = csf_stretched_hf_curv_3x3_py(
                cmm[0], cm0[0], cmp_[0], c0m[0], c00[0], c0p[0], cpm[0], cp0[0], cpp[0],
                hu_l, hu_r, hv_l, hv_r, d_min,
            )
            out.append((k, 1.0))
        else:
            out.append((0.0, 0.0))
    return out


def oracle_csf_stretched_curvature_3d(alpha, dxyz, fluid_mask, dims, eps_grad: float = 1.0e-12):
    eps_if = 1.0e-4
    one_m_if = 1.0 - eps_if

    axm, axp = shift3d(alpha, dims, (-1, 0, 0)), shift3d(alpha, dims, (1, 0, 0))
    aym, ayp = shift3d(alpha, dims, (0, -1, 0)), shift3d(alpha, dims, (0, 1, 0))
    azm, azp = shift3d(alpha, dims, (0, 0, -1)), shift3d(alpha, dims, (0, 0, 1))
    mxm, mxp = shift3d(fluid_mask, dims, (-1, 0, 0)), shift3d(fluid_mask, dims, (1, 0, 0))
    mym, myp = shift3d(fluid_mask, dims, (0, -1, 0)), shift3d(fluid_mask, dims, (0, 1, 0))
    mzm, mzp = shift3d(fluid_mask, dims, (0, 0, -1)), shift3d(fluid_mask, dims, (0, 0, 1))
    dxm, dxp = shift3d(dxyz, dims, (-1, 0, 0)), shift3d(dxyz, dims, (1, 0, 0))
    dym, dyp = shift3d(dxyz, dims, (0, -1, 0)), shift3d(dxyz, dims, (0, 1, 0))
    dzm, dzp = shift3d(dxyz, dims, (0, 0, -1)), shift3d(dxyz, dims, (0, 0, 1))

    s3x, s3y, s3z, if_tag, a_sm1x = [], [], [], [], []
    for i in range(len(alpha)):
        ac = alpha[i]
        mc = fluid_mask[i]
        dc = dxyz[i]
        s3x.append((axm[i] * dxm[i][0] + ac * dc[0] + axp[i] * dxp[i][0], mxm[i] + mc + mxp[i]))
        s3y.append((aym[i] * dym[i][1] + ac * dc[1] + ayp[i] * dyp[i][1], mym[i] + mc + myp[i]))
        s3z.append((azm[i] * dzm[i][2] + ac * dc[2] + azp[i] * dzp[i][2], mzm[i] + mc + mzp[i]))
        fxm = axm[i] if mxm[i] > 0.5 else ac
        fxp = axp[i] if mxp[i] > 0.5 else ac
        fym = aym[i] if mym[i] > 0.5 else ac
        fyp = ayp[i] if myp[i] > 0.5 else ac
        fzm = azm[i] if mzm[i] > 0.5 else ac
        fzp = azp[i] if mzp[i] > 0.5 else ac
        d_max = max(abs(fxm - ac), abs(fxp - ac), abs(fym - ac), abs(fyp - ac), abs(fzm - ac), abs(fzp - ac))
        is_if = (mc > 0.5) and ((ac > eps_if and ac < one_m_if) or d_max > 1.0e-2)
        if_tag.append(1.0 if is_if else 0.0)
        a_sm1x.append(0.25 * fxm + 0.5 * ac + 0.25 * fxp)

    h9x = _col_sum9_stretched_axis(alpha, s3x, dims, (1, 0, 0))
    h9y = _col_sum9_stretched_axis(alpha, s3y, dims, (0, 1, 0))
    h9z = _col_sum9_stretched_axis(alpha, s3z, dims, (0, 0, 1))

    a_sm1y = _smooth_1d(a_sm1x, fluid_mask, dims, (0, 1, 0))
    a_sm1 = _smooth_1d(a_sm1y, fluid_mask, dims, (0, 0, 1))
    a_sm2 = _smooth_3d(a_sm1, fluid_mask, dims)
    sxm, sxp = shift3d(a_sm2, dims, (-1, 0, 0)), shift3d(a_sm2, dims, (1, 0, 0))
    sym, syp = shift3d(a_sm2, dims, (0, -1, 0)), shift3d(a_sm2, dims, (0, 1, 0))
    szm, szp = shift3d(a_sm2, dims, (0, 0, -1)), shift3d(a_sm2, dims, (0, 0, 1))

    n_hat = []
    for i in range(len(alpha)):
        ac = a_sm2[i]
        dc = dxyz[i]
        h_xm, h_xp = mxm[i] > 0.5, mxp[i] > 0.5
        h_ym, h_yp = mym[i] > 0.5, myp[i] > 0.5
        h_zm, h_zp = mzm[i] > 0.5, mzp[i] > 0.5
        span_x = max((0.5 * (dxm[i][0] + dc[0]) if h_xm else 0.0) + (0.5 * (dc[0] + dxp[i][0]) if h_xp else 0.0), 1.0e-12)
        span_y = max((0.5 * (dym[i][1] + dc[1]) if h_ym else 0.0) + (0.5 * (dc[1] + dyp[i][1]) if h_yp else 0.0), 1.0e-12)
        span_z = max((0.5 * (dzm[i][2] + dc[2]) if h_zm else 0.0) + (0.5 * (dc[2] + dzp[i][2]) if h_zp else 0.0), 1.0e-12)
        gx = ((sxp[i] if h_xp else ac) - (sxm[i] if h_xm else ac)) / span_x
        gy = ((syp[i] if h_yp else ac) - (sym[i] if h_ym else ac)) / span_y
        gz = ((szp[i] if h_zp else ac) - (szm[i] if h_zm else ac)) / span_z
        gsq = gx * gx + gy * gy + gz * gz
        if gsq > eps_grad:
            inv_g = 1.0 / math.sqrt(gsq)
            n_hat.append((gx * inv_g, gy * inv_g, gz * inv_g))
        else:
            n_hat.append((0.0, 0.0, 0.0))

    hf_x = _hf_curv_stretched_axis(h9x, dxyz, dims, (0, 1, 0), (0, 0, 1), 1, 2)
    hf_y = _hf_curv_stretched_axis(h9y, dxyz, dims, (1, 0, 0), (0, 0, 1), 0, 2)
    hf_z = _hf_curv_stretched_axis(h9z, dxyz, dims, (1, 0, 0), (0, 1, 0), 0, 1)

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

    nxm, nxp = shift3d(n_hat, dims, (-1, 0, 0)), shift3d(n_hat, dims, (1, 0, 0))
    nym, nyp = shift3d(n_hat, dims, (0, -1, 0)), shift3d(n_hat, dims, (0, 1, 0))
    nzm, nzp = shift3d(n_hat, dims, (0, 0, -1)), shift3d(n_hat, dims, (0, 0, 1))
    hxm, hxp = shift3d(hf_best, dims, (-1, 0, 0)), shift3d(hf_best, dims, (1, 0, 0))
    hym, hyp = shift3d(hf_best, dims, (0, -1, 0)), shift3d(hf_best, dims, (0, 1, 0))
    hzm, hzp = shift3d(hf_best, dims, (0, 0, -1)), shift3d(hf_best, dims, (0, 0, 1))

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
                dc = dxyz[i]
                h_xm, h_xp = mxm[i] > 0.5, mxp[i] > 0.5
                h_ym, h_yp = mym[i] > 0.5, myp[i] > 0.5
                h_zm, h_zp = mzm[i] > 0.5, mzp[i] > 0.5
                span_x = max((0.5 * (dxm[i][0] + dc[0]) if h_xm else 0.0) + (0.5 * (dc[0] + dxp[i][0]) if h_xp else 0.0), 1.0e-12)
                span_y = max((0.5 * (dym[i][1] + dc[1]) if h_ym else 0.0) + (0.5 * (dc[1] + dyp[i][1]) if h_yp else 0.0), 1.0e-12)
                span_z = max((0.5 * (dzm[i][2] + dc[2]) if h_zm else 0.0) + (0.5 * (dc[2] + dzp[i][2]) if h_zp else 0.0), 1.0e-12)
                div_n = (
                    ((nxp[i][0] if h_xp else nc[0]) - (nxm[i][0] if h_xm else nc[0])) / span_x
                    + ((nyp[i][1] if h_yp else nc[1]) - (nym[i][1] if h_ym else nc[1])) / span_y
                    + ((nzp[i][2] if h_zp else nc[2]) - (nzm[i][2] if h_zm else nc[2])) / span_z
                )
                d_min = max(min(dc[0], dc[1], dc[2]), 1.0e-12)
                k_max = 2.0 / d_min
                out.append((clamp_py(-div_n, -k_max, k_max), 1.0))
    return out


def oracle_if0_sdf_stretched_csf_curvature(sgrid, dims, helpers):
    sdf_act_p = helpers["sdf_act_p_py"]
    alpha = [sc[0][0] for sc in sgrid]
    dxyz = [sc[1] for sc in sgrid]
    fm = [sdf_act_p(sc[0]) for sc in sgrid]
    return oracle_csf_stretched_curvature_3d(alpha, dxyz, fm, dims, eps_grad=1.0e-12)


def oracle_if3_sdf_stretched_prgh_rhs_csf_init(sgrid, curv, dims, cfg, sigma: float, helpers):
    dt, dx_ref = cfg[0], cfg[1]
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nm1 = [shift3d(sgrid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    np1 = [shift3d(sgrid, dims, d) for d in axes]
    nm2 = [shift3d(sgrid, dims, (-2 * d[0], -2 * d[1], -2 * d[2])) for d in axes]
    np2 = [shift3d(sgrid, dims, (2 * d[0], 2 * d[1], 2 * d[2])) for d in axes]
    km1 = [shift3d(curv, dims, (-d[0], -d[1], -d[2])) for d in axes]
    kp1 = [shift3d(curv, dims, d) for d in axes]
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
        n_hat, _, u_m_eff, u_p_eff, _ = so._if_sdf_stretched_gcibm_prep_py(
            sgrid, dims, idx, sc, scm1, scp1, phi2_m, phi2_p, False, helpers,
        )
        a_c = c[0]
        rho_c = rho_of(a_c)
        gz = c[2]
        vel_c = list(c[6:9])
        k_c = curv[idx]
        div_q = 0.0
        for ax in range(3):
            cm, cp = scm1[ax][0], scp1[ax][0]
            km, kp = km1[ax][idx], kp1[ax][idx]
            d_m, d_ax, d_p = scm1[ax][1][ax], d_c[ax], scp1[ax][1][ax]
            dist_p = max(so.cut_face_dist(d_ax, d_p), 1.0e-12)
            dist_m = max(so.cut_face_dist(d_m, d_ax), 1.0e-12)
            op_m = sdf_open_bin(cm, cm[12 + ax])
            op_p = sdf_open_bin(cp, c[12 + ax])
            cut_m = sdf_is_cut(cm, cm[12 + ax])
            cut_p = sdf_is_cut(cp, c[12 + ax])
            if op_p > 0.0:
                a_p = cp[0]
                rho_p = rho_of(a_p)
                u_f = so.cut_face_interp(vel_c[ax], u_p_eff[ax][ax], d_ax, d_p)
                gz_f = so.cut_face_interp(gz, cp[2], d_ax, d_p)
                csf_p = sigma * csf_stretched_face_curv_py(k_c[0], k_c[1], kp[0], kp[1], d_ax, d_p) * (a_p - a_c) if sigma > 0.0 else 0.0
                uf_e = u_f + (dt / dist_p) * (2.0 / (rho_c + rho_p)) * (gz_f * (rho_p - rho_c) + csf_p)
            elif cut_p:
                u_mid = [0.5 * (vel_c[j] + u_p_eff[ax][j]) for j in range(3)]
                un = sum(u_mid[j] * n_hat[j] for j in range(3))
                uf_e = u_mid[ax] - n_hat[ax] * un
            else:
                uf_e = 0.0
            if op_m > 0.0:
                a_m = cm[0]
                rho_m = rho_of(a_m)
                u_f = so.cut_face_interp(u_m_eff[ax][ax], vel_c[ax], d_m, d_ax)
                gz_f = so.cut_face_interp(cm[2], gz, d_m, d_ax)
                csf_m = sigma * csf_stretched_face_curv_py(km[0], km[1], k_c[0], k_c[1], d_m, d_ax) * (a_c - a_m) if sigma > 0.0 else 0.0
                uf_w = u_f + (dt / dist_m) * (2.0 / (rho_c + rho_m)) * (gz_f * (rho_c - rho_m) + csf_m)
            elif cut_m:
                u_mid = [0.5 * (vel_c[j] + u_m_eff[ax][j]) for j in range(3)]
                un = sum(u_mid[j] * n_hat[j] for j in range(3))
                uf_w = u_mid[ax] - n_hat[ax] * un
            else:
                uf_w = 0.0
            div_q += so.cut_face_area(d_c, ax) * (uf_e - uf_w)
        rhs_new = div_q / max(dt * dx_ref, 1.0e-18)
        p_clean = c[9] * (1.0 - bc) if bc > 0.0 else c[9]
        out.append(((*c[:9], p_clean, p_clean, rhs_new, *c[12:15]), d_c))
    return out


def oracle_if5_sdf_stretched_vel_csf_correct(sgrid, curv, dims, cfg, sigma: float, helpers):
    dt, _, u_inf = cfg[0], cfg[1], cfg[2]
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nm1 = [shift3d(sgrid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    np1 = [shift3d(sgrid, dims, d) for d in axes]
    km1 = [shift3d(curv, dims, (-d[0], -d[1], -d[2])) for d in axes]
    kp1 = [shift3d(curv, dims, d) for d in axes]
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
        a_c = c[0]
        rho_c = rho_of(a_c)
        gz = c[2]
        sp = sponge_of(bc)
        p_rgh = c[9]
        k_c = curv[i]
        v_new = []
        for ax in range(3):
            scm, scp = nm1[ax][i], np1[ax][i]
            cm, cp = scm[0], scp[0]
            km, kp = km1[ax][i], kp1[ax][i]
            d_m, d_ax, d_p = scm[1][ax], d_c[ax], scp[1][ax]
            dist_p = max(so.cut_face_dist(d_ax, d_p), 1.0e-12)
            dist_m = max(so.cut_face_dist(d_m, d_ax), 1.0e-12)
            op_m = sdf_open_bin(cm, cm[12 + ax])
            op_p = sdf_open_bin(cp, c[12 + ax])
            if op_p > 0.0:
                a_p = cp[0]
                csf_p = sigma * csf_stretched_face_curv_py(k_c[0], k_c[1], kp[0], kp[1], d_ax, d_p) * (a_p - a_c) if sigma > 0.0 else 0.0
                gp_p = (2.0 / (rho_c + rho_of(a_p))) * op_p * ((cp[9] - p_rgh) - so.cut_face_interp(gz, cp[2], d_ax, d_p) * (rho_of(a_p) - rho_c) - csf_p) / dist_p
            else:
                gp_p = 0.0
            if op_m > 0.0:
                a_m = cm[0]
                csf_m = sigma * csf_stretched_face_curv_py(km[0], km[1], k_c[0], k_c[1], d_m, d_ax) * (a_c - a_m) if sigma > 0.0 else 0.0
                gp_m = (2.0 / (rho_c + rho_of(a_m))) * op_m * ((p_rgh - cm[9]) - so.cut_face_interp(cm[2], gz, d_m, d_ax) * (rho_c - rho_of(a_m)) - csf_m) / dist_m
            else:
                gp_m = 0.0
            u_cap = 2.5 * d_ax / max(dt, 1.0e-12)
            vc = clamp_py(c[6 + ax] - 0.5 * dt * (gp_p + gp_m), -u_cap, u_cap)
            v_new.append((1.0 - sp) * vc + sp * targets[ax] if sp > 0.0 else vc)
        out.append(((*c[:6], *v_new, *c[9:15]), d_c))
    return out


def oracle_if5_sdf_stretched_vof_vel_csf_step(sgrid, curv, dims, cfg, sigma: float, helpers):
    import plic_vof_oracle as pvo
    dt, dx_ref, _, c_alpha = cfg[0], cfg[1], cfg[2], cfg[3]
    dx_ref3 = max(dx_ref ** 3, 1.0e-18)
    w_cic = clamp_py(c_alpha, 0.0, 1.0)
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nm1 = [shift3d(sgrid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    np1 = [shift3d(sgrid, dims, d) for d in axes]
    kp1 = [shift3d(curv, dims, d) for d in axes]
    sdf_act_vof = helpers["sdf_act_vof_py"]
    sdf_is_fluid = helpers["sdf_is_fluid_py"]

    n = len(sgrid)
    dxyz_list = [sc[1] for sc in sgrid]
    vol_cell = [so.cut_cell_vol(d) / dx_ref3 for d in dxyz_list]
    opq_axes = [[], [], []]
    for i, (c_l, d_l) in enumerate(sgrid):
        act_l = sdf_act_vof(c_l)
        k_l = curv[i]
        for ax in range(3):
            c_r, d_r = np1[ax][i]
            k_r = kp1[ax][i]
            op = act_l * sdf_act_vof(c_r) * (1.0 if c_l[12 + ax] > 0.0 else 0.0)
            q = projected_stretched_face_flux_full_csf_py(
                c_l[0], c_r[0], c_l[6 + ax], c_r[6 + ax], c_l[9], c_r[9], c_l[2], c_r[2],
                k_l[0], k_l[1], k_r[0], k_r[1],
                d_l[ax], d_r[ax], so.cut_face_area(d_l, ax), op, dt, dx_ref, sigma,
            ) if op > 0.0 else 0.0
            opq_axes[ax].append((op, q))

    v_p1 = [shift3d(vol_cell, dims, d) for d in axes]
    max_co = 0.0
    for i in range(n):
        for ax in range(3):
            max_co = max(max_co, abs(opq_axes[ax][i][1]) / max(min(vol_cell[i], v_p1[ax][i]), 1.0e-12))
    n_sub = so.vof_adaptive_subcycles_py(max_co)
    inv_n = 1.0 / float(n_sub)

    sdf_is_cut = helpers["sdf_face_is_body_cut_py"]
    cells_only = [c for c, _ in sgrid]
    nm1_c = [[sc[0] for sc in nm1[ax]] for ax in range(3)]
    np1_c = [[sc[0] for sc in np1[ax]] for ax in range(3)]
    body_cut = pvo.sdf_body_cut_mask_grid(cells_only, nm1_c, np1_c, sdf_is_fluid, sdf_is_cut)
    a_cur = [sc[0][0] for sc in sgrid]
    for _ in range(n_sub):
        div_v = so.cicsam_stretched_mules_div_py(a_cur, dxyz_list, vol_cell, vol_cell, opq_axes, dims, w_cic, inv_n, body_cut=body_cut)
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

    a_xm = shift3d(a_cur, dims, (-1, 0, 0))
    a_xp = shift3d(a_cur, dims, (1, 0, 0))
    a_ym = shift3d(a_cur, dims, (0, -1, 0))
    a_yp = shift3d(a_cur, dims, (0, 1, 0))
    vel_cells = oracle_if5_sdf_stretched_vel_csf_correct(sgrid, curv, dims, cfg, sigma, helpers)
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
        k_c = curv[i]
        if not sdf_is_fluid(c):
            out.append(((a_new, c[1], c[2], c[3], c[4], c[5], *cv[6:9], 0.0, p_old, c[11], *c[12:15]), d_c))
        else:
            csf_shift = sigma * k_c[0] * (a_new - c[0]) if (sigma > 0.0 and k_c[1] > 0.5) else 0.0
            p_warm = p_old + (rho_of(a_new) - rho_of(c[0])) * c[2] + csf_shift
            out.append(((a_new, c[1], c[2], c[3], c[4], c[5], *cv[6:9], p_warm, p_old, c[11], *c[12:15]), d_c))
    return out


def oracle_if5_sdf_stretched_plic_vof_vel_csf_step(sgrid, curv, dims, cfg, sigma: float, helpers):
    import plic_vof_oracle as pvo
    dt, dx_ref = cfg[0], cfg[1]
    dx_ref3 = max(dx_ref ** 3, 1.0e-18)
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nm1 = [shift3d(sgrid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    np1 = [shift3d(sgrid, dims, d) for d in axes]
    kp1 = [shift3d(curv, dims, d) for d in axes]
    sdf_act_vof = helpers["sdf_act_vof_py"]
    sdf_is_fluid = helpers["sdf_is_fluid_py"]

    n = len(sgrid)
    dxyz_list = [sc[1] for sc in sgrid]
    vol_cell = [so.cut_cell_vol(d) / dx_ref3 for d in dxyz_list]
    ones_vf = [1.0] * n
    opq_full = [[], [], []]
    for i, (c_l, d_l) in enumerate(sgrid):
        act_l = sdf_act_vof(c_l)
        k_l = curv[i]
        for ax in range(3):
            c_r, d_r = np1[ax][i]
            k_r = kp1[ax][i]
            op = act_l * sdf_act_vof(c_r) * (1.0 if c_l[12 + ax] > 0.0 else 0.0)
            q = projected_stretched_face_flux_full_csf_py(
                c_l[0], c_r[0], c_l[6 + ax], c_r[6 + ax], c_l[9], c_r[9], c_l[2], c_r[2],
                k_l[0], k_l[1], k_r[0], k_r[1],
                d_l[ax], d_r[ax], so.cut_face_area(d_l, ax), op, dt, dx_ref, sigma,
            ) if op > 0.0 else 0.0
            opq_full[ax].append((op, q))

    v_p1 = [shift3d(vol_cell, dims, d) for d in axes]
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

    a_xm = shift3d(a_cur, dims, (-1, 0, 0))
    a_xp = shift3d(a_cur, dims, (1, 0, 0))
    a_ym = shift3d(a_cur, dims, (0, -1, 0))
    a_yp = shift3d(a_cur, dims, (0, 1, 0))
    vel_cells = oracle_if5_sdf_stretched_vel_csf_correct(sgrid, curv, dims, cfg, sigma, helpers)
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
        k_c = curv[i]
        if not sdf_is_fluid(c):
            out.append(((a_new, c[1], c[2], c[3], c[4], c[5], *cv[6:9], 0.0, p_old, c[11], *c[12:15]), d_c))
        else:
            csf_shift = sigma * k_c[0] * (a_new - c[0]) if (sigma > 0.0 and k_c[1] > 0.5) else 0.0
            p_warm = p_old + (rho_of(a_new) - rho_of(c[0])) * c[2] + csf_shift
            out.append(((a_new, c[1], c[2], c[3], c[4], c[5], *cv[6:9], p_warm, p_old, c[11], *c[12:15]), d_c))
    return out
