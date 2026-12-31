#!/usr/bin/env python3
"""Shared 64-bit Python reference oracle for 3D Geometric VOF (MYC-PLIC + Weymouth-Yue +
Consistent Mass-Momentum PLIC) in `stdlib/vof.{lam,lay}`, `lam_vof`, `lam_interfoam`, and `lam_seakeeping`.
"""
import math


def clamp(x, lo, hi):
    return min(max(x, lo), hi)


def clamp01(x):
    return min(max(x, 0.0), 1.0)


def lerp(a, b, t):
    return a + (b - a) * t


def rho_of(a):
    return 1.2 + 998.8 * clamp01(a)


def plic_sort3_l1(nx, ny, nz):
    ax, ay, az = abs(nx), abs(ny), abs(nz)
    lo0, hi0 = min(ax, ay), max(ax, ay)
    m3 = max(hi0, az)
    mid0 = min(hi0, az)
    m1, m2 = min(lo0, mid0), max(lo0, mid0)
    s = m1 + m2 + m3
    if s <= 0.0:
        return (0.0, 0.0, 1.0)
    inv = 1.0 / s
    return (m1 * inv, m2 * inv, m3 * inv)


def plic_cube_vol_half(ap, m1, m2, m3, f32=False):
    if ap <= 0.0:
        return 0.0
    m12 = m1 + m2
    eps = 1.0e-6 if f32 else 1.0e-12
    if m12 <= eps:
        return min(ap / m3, 0.5)
    if ap <= m1:
        return (ap * ap * (ap / m1)) / (6.0 * m2 * m3)
    if ap <= m2:
        return (ap * ap - m1 * ap + (1.0 / 3.0) * m1 * m1) / (2.0 * m2 * m3)
    m_lim = min(m12, m3)
    if ap <= m_lim:
        t = ap - m2
        return (3.0 * ap * ap - 3.0 * ap * m1 + m1 * m1 - t * t * (t / m1)) / (6.0 * m2 * m3)
    if m12 <= m3:
        return (2.0 * ap - m12) / (2.0 * m3)
    t = ap - m2
    u = ap - m3
    return (3.0 * ap * ap - 3.0 * ap * m1 + m1 * m1 - t * t * (t / m1) - u * u * (u / m1)) / (6.0 * m2 * m3)


def plic_cube_area_half(ap, m1, m2, m3, f32=False):
    if ap <= 0.0:
        return 0.0
    m12 = m1 + m2
    eps = 1.0e-6 if f32 else 1.0e-12
    if m12 <= eps:
        return 1.0 / m3
    if ap <= m1:
        return (ap * (ap / m1)) / (2.0 * m2 * m3)
    if ap <= m2:
        return (2.0 * ap - m1) / (2.0 * m2 * m3)
    m_lim = min(m12, m3)
    if ap <= m_lim:
        t = ap - m2
        return (2.0 * ap - m1 - t * (t / m1)) / (2.0 * m2 * m3)
    if m12 <= m3:
        return 1.0 / m3
    t = ap - m2
    u = ap - m3
    return (2.0 * ap - m1 - t * (t / m1) - u * (u / m1)) / (2.0 * m2 * m3)


def plic_cube_vol(ap, m1, m2, m3, f32=False):
    if ap <= 0.0:
        return 0.0
    if ap >= 1.0:
        return 1.0
    if ap <= 0.5:
        return clamp(plic_cube_vol_half(ap, m1, m2, m3, f32=f32), 0.0, 0.5)
    return clamp(1.0 - plic_cube_vol_half(1.0 - ap, m1, m2, m3, f32=f32), 0.5, 1.0)


def plic_plane_alpha(v, m1, m2, m3, f32=False):
    if v <= 0.0:
        return 0.0
    if v >= 1.0:
        return 1.0
    vh = v if v <= 0.5 else (1.0 - v)
    m12 = m1 + m2
    eps = 1.0e-6 if f32 else 1.0e-12
    if m12 <= eps:
        ah = vh * m3
    else:
        v1 = (m1 * m1) / (6.0 * m2 * m3)
        v2 = (m2 * m2 - m1 * m2 + (1.0 / 3.0) * m1 * m1) / (2.0 * m2 * m3)
        if vh <= v1:
            x = 6.0 * m1 * m2 * m3 * vh
            ah = (x ** (1.0 / 3.0)) if x > (1.0e-20 if f32 else 1.0e-28) else 0.0
        elif vh <= v2:
            disc = max(0.0, 8.0 * m2 * m3 * vh - (1.0 / 3.0) * m1 * m1)
            ah = 0.5 * (m1 + math.sqrt(disc))
        else:
            m_lim = min(m12, m3)
            v3 = plic_cube_vol_half(m_lim, m1, m2, m3, f32=f32)
            if vh > v3 and m12 <= m3:
                ah = m3 * vh + 0.5 * m12
            else:
                in_r3 = vh <= v3
                lo = m2 if in_r3 else m_lim
                hi = m_lim if in_r3 else 0.5
                vlo = v2 if in_r3 else v3
                vhi = v3 if in_r3 else 0.5
                dv_br = max(vhi - vlo, eps)
                ah = clamp(lo + ((vh - vlo) / dv_br) * (hi - lo), lo, hi)
                for _ in range(4):
                    fv = plic_cube_vol_half(ah, m1, m2, m3, f32=f32) - vh
                    dv = max(plic_cube_area_half(ah, m1, m2, m3, f32=f32), eps)
                    ah = clamp(ah - fv / dv, lo, hi)
    return ah if v <= 0.5 else (1.0 - ah)


def plic_slab_frac(ap, nd_signed, nd_abs, nb, nc, c_eff, high_end, f32=False):
    in_high_u = (nd_signed >= 0.0) if high_end else (nd_signed < 0.0)
    ap_s = (ap - (1.0 - c_eff) * nd_abs) if in_high_u else ap
    md_s = c_eff * nd_abs
    sum_s = md_s + nb + nc
    if sum_s <= 0.0:
        return 1.0 if ap_s >= 0.0 else 0.0
    m1, m2, m3 = plic_sort3_l1(md_s, nb, nc)
    return plic_cube_vol(ap_s / sum_s, m1, m2, m3, f32=f32)


def plic_cap_out_fluxes(f_pos, f_neg, max_out):
    f_tot = f_pos + f_neg
    if f_tot > max_out and f_tot > 0.0:
        sc = max_out / f_tot
        return (f_pos * sc, f_neg * sc)
    return (f_pos, f_neg)


def plic_cell_out_fluxes(a, n_vec, ax, c_pos, c_neg, vol_frac=1.0, f32=False):
    if a <= 0.0 or (c_pos <= 0.0 and c_neg <= 0.0):
        return (0.0, 0.0)
    if a >= 1.0:
        return plic_cap_out_fluxes(c_pos, c_neg, vol_frac)
    nx, ny, nz = n_vec
    s = abs(nx) + abs(ny) + abs(nz)
    inv_s = (1.0 / s) if s > 0.0 else 0.0
    ax_n, ay_n, az_n = abs(nx) * inv_s, abs(ny) * inv_s, abs(nz) * inv_s
    m1, m2, m3 = plic_sort3_l1(nx, ny, nz)
    ap = plic_plane_alpha(a, m1, m2, m3, f32=f32)
    nd_signed = nx if ax == 0 else (ny if ax == 1 else nz)
    nd_abs = ax_n if ax == 0 else (ay_n if ax == 1 else az_n)
    nb = ay_n if ax == 0 else ax_n
    nc = ay_n if ax == 2 else az_n
    inv_vf = 1.0 / vol_frac
    f_pos = c_pos * plic_slab_frac(ap, nd_signed, nd_abs, nb, nc, min(c_pos * inv_vf, 1.0), True, f32=f32) if c_pos > 0.0 else 0.0
    f_neg = c_neg * plic_slab_frac(ap, nd_signed, nd_abs, nb, nc, min(c_neg * inv_vf, 1.0), False, f32=f32) if c_neg > 0.0 else 0.0
    return plic_cap_out_fluxes(f_pos, f_neg, vol_frac * a)


def plic_myc_normal_from_diffs(a_xm, a_xp, a_ym, a_yp, a_zm, a_zp,
                               dhz_dx, dhz_dy, dhy_dx, dhy_dz, dhx_dy, dhx_dz,
                               corner_diffs, f32=False):
    sx = 1.0 if a_xm >= a_xp else -1.0
    sy = 1.0 if a_ym >= a_yp else -1.0
    sz = 1.0 if a_zm >= a_zp else -1.0

    mx_z, my_z = -0.5 * dhz_dx, -0.5 * dhz_dy
    inv_z = 1.0 / math.sqrt(mx_z * mx_z + my_z * my_z + 1.0)

    mx_y, mz_y = -0.5 * dhy_dx, -0.5 * dhy_dz
    inv_y = 1.0 / math.sqrt(mx_y * mx_y + mz_y * mz_y + 1.0)

    my_x, mz_x = -0.5 * dhx_dy, -0.5 * dhx_dz
    inv_x = 1.0 / math.sqrt(my_x * my_x + mz_x * mz_x + 1.0)

    if inv_x >= inv_y and inv_x >= inv_z:
        nc = (sx * inv_x, my_x * inv_x, mz_x * inv_x)
        c_dom = inv_x
    elif inv_y >= inv_z:
        nc = (mx_y * inv_y, sy * inv_y, mz_y * inv_y)
        c_dom = inv_y
    else:
        nc = (mx_z * inv_z, my_z * inv_z, sz * inv_z)
        c_dom = inv_z

    cdx, cdy, cdz = corner_diffs
    yx = -(2.0 * (dhz_dx + dhy_dx) + cdx)
    yy = -(2.0 * (dhz_dy + dhx_dy) + cdy)
    yz = -(2.0 * (dhy_dz + dhx_dz) + cdz)
    y_norm_sq = yx * yx + yy * yy + yz * yz
    eps_sq = 1.0e-12 if f32 else 1.0e-24
    if y_norm_sq <= eps_sq:
        return nc
    y_inv = 1.0 / math.sqrt(y_norm_sq)
    ny = (yx * y_inv, yy * y_inv, yz * y_inv)
    y_dom = max(abs(ny[0]), abs(ny[1]), abs(ny[2]))
    return ny if y_dom < c_dom else nc


def plic_van_leer_scalar(q_ll, q_l, q_r, q_rr, op_w, op_ee, phi, f32=False):
    pos = phi >= 0.0
    don = q_l if pos else q_r
    acc = q_r if pos else q_l
    d_up = ((q_l - q_ll) * op_w) if pos else ((q_r - q_rr) * op_ee)
    d_dn = acc - don
    s_up = 1.0 if d_up >= 0.0 else -1.0
    u = s_up * d_up
    d = max(0.0, s_up * d_dn)
    eps = 1.0e-6 if f32 else 1.0e-12
    lim = (2.0 * u * d) / (u + d + eps)
    c = min(abs(phi), 1.0)
    return don + 0.5 * (1.0 - c) * s_up * lim


def plic_van_leer_face_vec3(v_ll, v_l, v_r, v_rr, op_w, op_ee, phi, f32=False):
    return (
        plic_van_leer_scalar(v_ll[0], v_l[0], v_r[0], v_rr[0], op_w, op_ee, phi, f32=f32),
        plic_van_leer_scalar(v_ll[1], v_l[1], v_r[1], v_rr[1], op_w, op_ee, phi, f32=f32),
        plic_van_leer_scalar(v_ll[2], v_l[2], v_r[2], v_rr[2], op_w, op_ee, phi, f32=f32),
    )


def _idx(ix, iy, iz, dims):
    nx, ny, nz = dims
    return ((ix % nx) * ny + (iy % ny)) * nz + (iz % nz)


def _shift3d(arr, dims, delta):
    nx, ny, nz = dims
    dx, dy, dz = delta
    out = [None] * (nx * ny * nz)
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                out[(ix * ny + iy) * nz + iz] = arr[_idx(ix + dx, iy + dy, iz + dz, dims)]
    return out


def _corner_diffs_periodic(alpha, dims):
    c_mmm = _shift3d(alpha, dims, (-1, -1, -1))
    c_mmp = _shift3d(alpha, dims, (-1, -1, 1))
    c_mpm = _shift3d(alpha, dims, (-1, 1, -1))
    c_mpp = _shift3d(alpha, dims, (-1, 1, 1))
    c_pmm = _shift3d(alpha, dims, (1, -1, -1))
    c_pmp = _shift3d(alpha, dims, (1, -1, 1))
    c_ppm = _shift3d(alpha, dims, (1, 1, -1))
    c_ppp = _shift3d(alpha, dims, (1, 1, 1))
    return [
        (
            (c_pmm[i] + c_pmp[i] + c_ppm[i] + c_ppp[i]) - (c_mmm[i] + c_mmp[i] + c_mpm[i] + c_mpp[i]),
            (c_mpm[i] + c_mpp[i] + c_ppm[i] + c_ppp[i]) - (c_mmm[i] + c_mmp[i] + c_pmm[i] + c_pmp[i]),
            (c_mmp[i] + c_mpp[i] + c_pmp[i] + c_ppp[i]) - (c_mmm[i] + c_mpm[i] + c_pmm[i] + c_ppm[i]),
        )
        for i in range(len(alpha))
    ]


def _corner_diffs_open(alpha, op_x, op_y, op_z, ox_w, oy_w, oz_w, dims):
    c_mmm = _shift3d(alpha, dims, (-1, -1, -1))
    c_mmp = _shift3d(alpha, dims, (-1, -1, 1))
    c_mpm = _shift3d(alpha, dims, (-1, 1, -1))
    c_mpp = _shift3d(alpha, dims, (-1, 1, 1))
    c_pmm = _shift3d(alpha, dims, (1, -1, -1))
    c_pmp = _shift3d(alpha, dims, (1, -1, 1))
    c_ppm = _shift3d(alpha, dims, (1, 1, -1))
    c_ppp = _shift3d(alpha, dims, (1, 1, 1))
    out = []
    for i, ac in enumerate(alpha):
        xm, xp = ox_w[i][0], op_x[i][0]
        ym, yp = oy_w[i][0], op_y[i][0]
        zm, zp = oz_w[i][0], op_z[i][0]
        mmm = lerp(ac, c_mmm[i], xm * ym * zm)
        mmp = lerp(ac, c_mmp[i], xm * ym * zp)
        mpm = lerp(ac, c_mpm[i], xm * yp * zm)
        mpp = lerp(ac, c_mpp[i], xm * yp * zp)
        pmm = lerp(ac, c_pmm[i], xp * ym * zm)
        pmp = lerp(ac, c_pmp[i], xp * ym * zp)
        ppm = lerp(ac, c_ppm[i], xp * yp * zm)
        ppp = lerp(ac, c_ppp[i], xp * yp * zp)
        out.append((
            (pmm + pmp + ppm + ppp) - (mmm + mmp + mpm + mpp),
            (mpm + mpp + ppm + ppp) - (mmm + mmp + pmm + pmp),
            (mmp + mpp + pmp + ppp) - (mmm + mpm + pmm + ppm),
        ))
    return out


def plic_axis_sweep_periodic(alpha, cc, phi_e, dims, ax, f32=True):
    delta = (1, 0, 0) if ax == 0 else ((0, 1, 0) if ax == 1 else (0, 0, 1))
    neg1 = (-delta[0], -delta[1], -delta[2])
    n = len(alpha)
    a_xm = _shift3d(alpha, dims, (-1, 0, 0))
    a_xp = _shift3d(alpha, dims, (1, 0, 0))
    a_ym = _shift3d(alpha, dims, (0, -1, 0))
    a_yp = _shift3d(alpha, dims, (0, 1, 0))
    a_zm = _shift3d(alpha, dims, (0, 0, -1))
    a_zp = _shift3d(alpha, dims, (0, 0, 1))
    h3 = [(a_xm[i] + alpha[i] + a_xp[i], a_ym[i] + alpha[i] + a_yp[i], a_zm[i] + alpha[i] + a_zp[i]) for i in range(n)]
    h_xm = _shift3d(h3, dims, (-1, 0, 0))
    h_xp = _shift3d(h3, dims, (1, 0, 0))
    h_ym = _shift3d(h3, dims, (0, -1, 0))
    h_yp = _shift3d(h3, dims, (0, 1, 0))
    h_zm = _shift3d(h3, dims, (0, 0, -1))
    h_zp = _shift3d(h3, dims, (0, 0, 1))
    c_diffs = _corner_diffs_periodic(alpha, dims)
    phi_w = _shift3d(phi_e, dims, neg1)
    f_out = []
    for i in range(n):
        ac = alpha[i]
        c_pos = max(0.0, phi_e[i])
        c_neg = max(0.0, -phi_w[i])
        if ac <= 0.0 or (c_pos <= 0.0 and c_neg <= 0.0):
            f_out.append((0.0, 0.0))
        elif ac >= 1.0:
            f_out.append((c_pos, c_neg))
        else:
            nv = plic_myc_normal_from_diffs(
                a_xm[i], a_xp[i], a_ym[i], a_yp[i], a_zm[i], a_zp[i],
                h_xp[i][2] - h_xm[i][2], h_yp[i][2] - h_ym[i][2],
                h_xp[i][1] - h_xm[i][1], h_zp[i][1] - h_zm[i][1],
                h_yp[i][0] - h_ym[i][0], h_zp[i][0] - h_zm[i][0],
                c_diffs[i],
                f32=f32,
            )
            f_out.append(plic_cell_out_fluxes(ac, nv, ax, c_pos, c_neg, 1.0, f32=f32))
    f_out_p = _shift3d(f_out, dims, delta)
    f_out_m = _shift3d(f_out, dims, neg1)
    out = []
    for i in range(n):
        pe, pw = phi_e[i], phi_w[i]
        fe = f_out[i][0] if pe >= 0.0 else -f_out_p[i][1]
        fw = f_out_m[i][0] if pw >= 0.0 else -f_out[i][1]
        out.append(clamp01(alpha[i] - (fe - fw) + cc[i] * (pe - pw)))
    return out


def _myc_heights_open(alpha, op_x, op_y, op_z, dims):
    n = len(alpha)
    a_xm = _shift3d(alpha, dims, (-1, 0, 0))
    a_xp = _shift3d(alpha, dims, (1, 0, 0))
    a_ym = _shift3d(alpha, dims, (0, -1, 0))
    a_yp = _shift3d(alpha, dims, (0, 1, 0))
    a_zm = _shift3d(alpha, dims, (0, 0, -1))
    a_zp = _shift3d(alpha, dims, (0, 0, 1))
    ox_w = _shift3d(op_x, dims, (-1, 0, 0))
    oy_w = _shift3d(op_y, dims, (0, -1, 0))
    oz_w = _shift3d(op_z, dims, (0, 0, -1))
    h3 = []
    for i in range(n):
        ac = alpha[i]
        hx = lerp(ac, a_xm[i], ox_w[i][0]) + ac + lerp(ac, a_xp[i], op_x[i][0])
        hy = lerp(ac, a_ym[i], oy_w[i][0]) + ac + lerp(ac, a_yp[i], op_y[i][0])
        hz = lerp(ac, a_zm[i], oz_w[i][0]) + ac + lerp(ac, a_zp[i], op_z[i][0])
        h3.append((hx, hy, hz))
    return h3, (a_xm, a_xp, a_ym, a_yp, a_zm, a_zp), (ox_w, oy_w, oz_w)


def _cell_out_fluxes_open(alpha, vol_fracs, op_x, op_y, op_z, dims, ax, f32=True):
    n = len(alpha)
    h3, (a_xm, a_xp, a_ym, a_yp, a_zm, a_zp), (ox_w, oy_w, oz_w) = _myc_heights_open(alpha, op_x, op_y, op_z, dims)
    h_xm = _shift3d(h3, dims, (-1, 0, 0))
    h_xp = _shift3d(h3, dims, (1, 0, 0))
    h_ym = _shift3d(h3, dims, (0, -1, 0))
    h_yp = _shift3d(h3, dims, (0, 1, 0))
    h_zm = _shift3d(h3, dims, (0, 0, -1))
    h_zp = _shift3d(h3, dims, (0, 0, 1))
    c_diffs = _corner_diffs_open(alpha, op_x, op_y, op_z, ox_w, oy_w, oz_w, dims)
    f_out = []
    for i in range(n):
        ac = alpha[i]
        pe = op_x[i][1] if ax == 0 else (op_y[i][1] if ax == 1 else op_z[i][1])
        pw = ox_w[i][1] if ax == 0 else (oy_w[i][1] if ax == 1 else oz_w[i][1])
        c_pos = max(0.0, pe)
        c_neg = max(0.0, -pw)
        if ac <= 0.0 or (c_pos <= 0.0 and c_neg <= 0.0):
            f_out.append((0.0, 0.0))
        elif ac >= 1.0:
            f_out.append(plic_cap_out_fluxes(c_pos, c_neg, vol_fracs[i]))
        else:
            ex_r, wx_r = op_x[i][0], ox_w[i][0]
            ey_r, wy_r = op_y[i][0], oy_w[i][0]
            ez_r, wz_r = op_z[i][0], oz_w[i][0]
            hc = h3[i]
            sc_x = (2.0 / (wx_r + ex_r)) if (wx_r + ex_r) > 1.0e-6 else 0.0
            sc_y = (2.0 / (wy_r + ey_r)) if (wy_r + ey_r) > 1.0e-6 else 0.0
            sc_z = (2.0 / (wz_r + ez_r)) if (wz_r + ez_r) > 1.0e-6 else 0.0
            cd_i = c_diffs[i]
            cd_sc = (cd_i[0] * sc_x, cd_i[1] * sc_y, cd_i[2] * sc_z)
            nv = plic_myc_normal_from_diffs(
                lerp(ac, a_xm[i], wx_r), lerp(ac, a_xp[i], ex_r),
                lerp(ac, a_ym[i], wy_r), lerp(ac, a_yp[i], ey_r),
                lerp(ac, a_zm[i], wz_r), lerp(ac, a_zp[i], ez_r),
                (lerp(hc[2], h_xp[i][2], ex_r) - lerp(hc[2], h_xm[i][2], wx_r)) * sc_x,
                (lerp(hc[2], h_yp[i][2], ey_r) - lerp(hc[2], h_ym[i][2], wy_r)) * sc_y,
                (lerp(hc[1], h_xp[i][1], ex_r) - lerp(hc[1], h_xm[i][1], wx_r)) * sc_x,
                (lerp(hc[1], h_zp[i][1], ez_r) - lerp(hc[1], h_zm[i][1], wz_r)) * sc_z,
                (lerp(hc[0], h_yp[i][0], ey_r) - lerp(hc[0], h_ym[i][0], wy_r)) * sc_y,
                (lerp(hc[0], h_zp[i][0], ez_r) - lerp(hc[0], h_zm[i][0], wz_r)) * sc_z,
                cd_sc,
                f32=f32,
            )
            f_out.append(plic_cell_out_fluxes(ac, nv, ax, c_pos, c_neg, vol_fracs[i], f32=f32))
    return f_out, (ox_w, oy_w, oz_w)


def vof_bulk_phase_ramp7(ac, axm, axp, aym, ayp, azm, azp, wx, ex, wy, ey, wz, ez):
    """Continuous Lipschitz 7-point bulk single-phase ramp matching `stdlib.vof.vofBulkPhaseRamp7`."""
    nxm = lerp(ac, axm, wx)
    nxp = lerp(ac, axp, ex)
    nym = lerp(ac, aym, wy)
    nyp = lerp(ac, ayp, ey)
    nzm = lerp(ac, azm, wz)
    nzp = lerp(ac, azp, ez)
    a_min = min(ac, nxm, nxp, nym, nyp, nzm, nzp)
    a_max = max(ac, nxm, nxp, nym, nyp, nzm, nzp)
    inv_span = 1.0 / 0.0099
    w_liq = clamp01((a_min - 0.99) * inv_span)
    w_gas = clamp01((0.01 - a_max) * inv_span)
    return max(w_liq, w_gas)


def sdf_body_cut_mask_grid(cells, nbr_m, nbr_p, sdf_is_fluid, sdf_face_is_body_cut):
    """Shared static immersed-body cut-cell indicator `sdfBodyCutMask` / `sdfStretchedBodyCutMask`."""
    out = []
    for i, c in enumerate(cells):
        if not sdf_is_fluid(c):
            out.append(0.0)
        elif any(
            sdf_face_is_body_cut(nbr_m[ax][i], nbr_m[ax][i][12 + ax])
            or sdf_face_is_body_cut(nbr_p[ax][i], c[12 + ax])
            for ax in range(3)
        ):
            out.append(1.0)
        else:
            out.append(0.0)
    return out


def plic_dynamic_dil_mask(alpha, body_cut, op_x, op_y, op_z, dims):
    """Shared dynamic `max(bodyCut, vofBulkPhaseRamp7(alpha))` per 3D sweep / substep."""
    a_xm = _shift3d(alpha, dims, (-1, 0, 0))
    a_xp = _shift3d(alpha, dims, (1, 0, 0))
    a_ym = _shift3d(alpha, dims, (0, -1, 0))
    a_yp = _shift3d(alpha, dims, (0, 1, 0))
    a_zm = _shift3d(alpha, dims, (0, 0, -1))
    a_zp = _shift3d(alpha, dims, (0, 0, 1))
    ox_w = _shift3d(op_x, dims, (-1, 0, 0))
    oy_w = _shift3d(op_y, dims, (0, -1, 0))
    oz_w = _shift3d(op_z, dims, (0, 0, -1))
    return [
        max(
            body_cut[i],
            vof_bulk_phase_ramp7(
                alpha[i],
                a_xm[i], a_xp[i], a_ym[i], a_yp[i], a_zm[i], a_zp[i],
                ox_w[i][0], op_x[i][0], oy_w[i][0], op_y[i][0], oz_w[i][0], op_z[i][0],
            ),
        )
        for i in range(len(alpha))
    ]


def plic_axis_sweep_volfrac(alpha, cc, vol_fracs, op_x, op_y, op_z, dims, ax, cancel_dil=False, f32=True, dil_mask=None, gate_open=True):
    delta = (1, 0, 0) if ax == 0 else ((0, 1, 0) if ax == 1 else (0, 0, 1))
    neg1 = (-delta[0], -delta[1], -delta[2])
    n = len(alpha)
    f_out, (ox_w, oy_w, oz_w) = _cell_out_fluxes_open(alpha, vol_fracs, op_x, op_y, op_z, dims, ax, f32=f32)
    op_ax = op_x if ax == 0 else (op_y if ax == 1 else op_z)
    op_ax_w = ox_w if ax == 0 else (oy_w if ax == 1 else oz_w)
    f_out_p = _shift3d(f_out, dims, delta)
    f_out_m = _shift3d(f_out, dims, neg1)
    out = []
    for i in range(n):
        pe, pw = op_ax[i][1], op_ax_w[i][1]
        fe = f_out[i][0] if pe >= 0.0 else -f_out_p[i][1]
        fw = f_out_m[i][0] if pw >= 0.0 else -f_out[i][1]
        if dil_mask is not None and cancel_dil:
            o1e, o1w = (op_z[i][1], oz_w[i][1]) if ax == 0 else (op_x[i][1], ox_w[i][1])
            o2e, o2w = (op_z[i][1], oz_w[i][1]) if ax == 1 else (op_y[i][1], oy_w[i][1])
            other_div = (o1e - o1w) + (o2e - o2w)
            dil_term = lerp(other_div, -(pe - pw), dil_mask[i])
            d_alpha = ((fe - fw) + cc[i] * dil_term) / vol_fracs[i]
        elif cancel_dil:
            op1_e, op1_w = (op_z[i], oz_w[i]) if ax == 0 else (op_x[i], ox_w[i])
            op2_e, op2_w = (op_z[i], oz_w[i]) if ax == 1 else (op_y[i], oy_w[i])
            all_open = (not gate_open) or ((op_ax[i][0] * op_ax_w[i][0] * op1_e[0] * op1_w[0] * op2_e[0] * op2_w[0]) > 0.999)
            other_div = (op1_e[1] - op1_w[1]) + (op2_e[1] - op2_w[1])
            dil_term = other_div if all_open else -(pe - pw)
            d_alpha = ((fe - fw) + cc[i] * dil_term) / vol_fracs[i]
        else:
            d_alpha = ((fe - fw) - cc[i] * (pe - pw)) / vol_fracs[i]
        out.append(clamp01(alpha[i] - d_alpha))
    return out


def plic_wy_step_volfrac_xyz(alpha, vol_fracs, op_x, op_y, op_z, dims, cancel_dil3=True, f32=True, body_cut=None, gate_open=True):
    cc = [1.0 if a >= 0.5 else 0.0 for a in alpha]
    dm = plic_dynamic_dil_mask(alpha, body_cut, op_x, op_y, op_z, dims) if body_cut is not None else None
    ax = plic_axis_sweep_volfrac(alpha, cc, vol_fracs, op_x, op_y, op_z, dims, 0, False, f32=f32)
    ay = plic_axis_sweep_volfrac(ax, cc, vol_fracs, op_x, op_y, op_z, dims, 1, False, f32=f32)
    return plic_axis_sweep_volfrac(ay, cc, vol_fracs, op_x, op_y, op_z, dims, 2, cancel_dil3, f32=f32, dil_mask=dm, gate_open=gate_open)


def plic_wy_step_volfrac_zyx(alpha, vol_fracs, op_x, op_y, op_z, dims, cancel_dil3=True, f32=True, body_cut=None, gate_open=True):
    cc = [1.0 if a >= 0.5 else 0.0 for a in alpha]
    dm = plic_dynamic_dil_mask(alpha, body_cut, op_x, op_y, op_z, dims) if body_cut is not None else None
    az = plic_axis_sweep_volfrac(alpha, cc, vol_fracs, op_x, op_y, op_z, dims, 2, False, f32=f32)
    ay = plic_axis_sweep_volfrac(az, cc, vol_fracs, op_x, op_y, op_z, dims, 1, False, f32=f32)
    return plic_axis_sweep_volfrac(ay, cc, vol_fracs, op_x, op_y, op_z, dims, 0, cancel_dil3, f32=f32, dil_mask=dm, gate_open=gate_open)


def plic_mom_axis_sweep_volfrac(alpha, vel, vel0, cc, vol_fracs, op_x, op_y, op_z, dims, ax, u_cap, cancel_dil=False, f32=True, gate_open=True):
    delta = (1, 0, 0) if ax == 0 else ((0, 1, 0) if ax == 1 else (0, 0, 1))
    neg1 = (-delta[0], -delta[1], -delta[2])
    pos2 = (2 * delta[0], 2 * delta[1], 2 * delta[2])
    n = len(alpha)
    f_out, (ox_w, oy_w, oz_w) = _cell_out_fluxes_open(alpha, vol_fracs, op_x, op_y, op_z, dims, ax, f32=f32)
    op_ax = op_x if ax == 0 else (op_y if ax == 1 else op_z)
    op_ax_w = ox_w if ax == 0 else (oy_w if ax == 1 else oz_w)
    op_ax_e = _shift3d(op_ax, dims, delta)
    f_out_p = _shift3d(f_out, dims, delta)
    a_m1 = _shift3d(alpha, dims, neg1)
    a_p1 = _shift3d(alpha, dims, delta)
    a_p2 = _shift3d(alpha, dims, pos2)
    vf_p1 = _shift3d(vol_fracs, dims, delta)
    v_m1 = _shift3d(vel, dims, neg1)
    v_p1 = _shift3d(vel, dims, delta)
    v_p2 = _shift3d(vel, dims, pos2)
    m_east = []
    u_east = []
    for i in range(n):
        pe = op_ax[i][1]
        pos = pe >= 0.0
        fe = f_out[i][0] if pos else -f_out_p[i][1]
        me = 1.2 * pe + 998.8 * fe
        a_up = a_m1[i] if pos else a_p2[i]
        a_don = alpha[i] if pos else a_p1[i]
        a_acc = a_p1[i] if pos else alpha[i]
        vf_don = vol_fracs[i] if pos else vf_p1[i]
        r_up, r_don, r_acc = rho_of(a_up), rho_of(a_don), rho_of(a_acc)
        r_min = min(r_up, r_don, r_acc)
        r_max = max(r_up, r_don, r_acc)
        smooth_rho = (r_min >= 0.5 * r_max) and (a_don <= 0.0 or a_don >= 0.35) and (abs(pe) <= 0.25 * vf_don)
        if pe != 0.0:
            if smooth_rho:
                ue = plic_van_leer_face_vec3(v_m1[i], vel[i], v_p1[i], v_p2[i], op_ax_w[i][0], op_ax_e[i][0], pe, f32=f32)
            else:
                ue = vel[i] if pos else v_p1[i]
        else:
            ue = vel[i]
        m_east.append((fe, me))
        u_east.append(ue)
    m_west = _shift3d(m_east, dims, neg1)
    u_west = _shift3d(u_east, dims, neg1)
    a_out = []
    v_out = []
    for i in range(n):
        inv_vf = 1.0 / vol_fracs[i]
        fe, me = m_east[i]
        fw, mw = m_west[i]
        dphi_ax = op_ax[i][1] - op_ax_w[i][1]
        if cancel_dil:
            op1_e, op1_w = (op_z[i], oz_w[i]) if ax == 0 else (op_x[i], ox_w[i])
            op2_e, op2_w = (op_z[i], oz_w[i]) if ax == 1 else (op_y[i], oy_w[i])
            all_open = (not gate_open) or ((op_ax[i][0] * op_ax_w[i][0] * op1_e[0] * op1_w[0] * op2_e[0] * op2_w[0]) > 0.999)
            dphi_dil = -((op1_e[1] - op1_w[1]) + (op2_e[1] - op2_w[1])) if all_open else dphi_ax
            d_alpha = ((fe - fw) - cc[i] * dphi_dil) * inv_vf
            m_dil = 1.2 * dphi_ax + 998.8 * cc[i] * dphi_dil
        else:
            d_alpha = ((fe - fw) - cc[i] * dphi_ax) * inv_vf
            m_dil = (1.2 + 998.8 * cc[i]) * dphi_ax
        a_next = clamp01(alpha[i] - d_alpha)
        rho_next = rho_of(a_next)
        vc = vel[i]
        v0 = vel0[i]
        ue, uw = u_east[i], u_west[i]
        scale = inv_vf / rho_next
        vn = (
            clamp(vc[0] - ((ue[0] - vc[0]) * me - (uw[0] - vc[0]) * mw + (vc[0] - v0[0]) * m_dil) * scale, -u_cap, u_cap),
            clamp(vc[1] - ((ue[1] - vc[1]) * me - (uw[1] - vc[1]) * mw + (vc[1] - v0[1]) * m_dil) * scale, -u_cap, u_cap),
            clamp(vc[2] - ((ue[2] - vc[2]) * me - (uw[2] - vc[2]) * mw + (vc[2] - v0[2]) * m_dil) * scale, -u_cap, u_cap),
        )
        a_out.append(a_next)
        v_out.append(vn)
    return a_out, v_out


def plic_mom_wy_step_volfrac_xyz(alpha, vel, vol_fracs, op_x, op_y, op_z, dims, u_cap, cancel_dil3=True, f32=True, gate_open=True):
    cc = [1.0 if a >= 0.5 else 0.0 for a in alpha]
    ax, vx = plic_mom_axis_sweep_volfrac(alpha, vel, vel, cc, vol_fracs, op_x, op_y, op_z, dims, 0, u_cap, False, f32=f32)
    ay, vy = plic_mom_axis_sweep_volfrac(ax, vx, vel, cc, vol_fracs, op_x, op_y, op_z, dims, 1, u_cap, False, f32=f32)
    return plic_mom_axis_sweep_volfrac(ay, vy, vel, cc, vol_fracs, op_x, op_y, op_z, dims, 2, u_cap, cancel_dil3, f32=f32, gate_open=gate_open)


def plic_mom_wy_step_volfrac_zyx(alpha, vel, vol_fracs, op_x, op_y, op_z, dims, u_cap, cancel_dil3=True, f32=True, gate_open=True):
    cc = [1.0 if a >= 0.5 else 0.0 for a in alpha]
    az, vz = plic_mom_axis_sweep_volfrac(alpha, vel, vel, cc, vol_fracs, op_x, op_y, op_z, dims, 2, u_cap, False, f32=f32)
    ay, vy = plic_mom_axis_sweep_volfrac(az, vz, vel, cc, vol_fracs, op_x, op_y, op_z, dims, 1, u_cap, False, f32=f32)
    return plic_mom_axis_sweep_volfrac(ay, vy, vel, cc, vol_fracs, op_x, op_y, op_z, dims, 0, u_cap, cancel_dil3, f32=f32, gate_open=gate_open)


def vof_adaptive_plic_pairs(max_co):
    if max_co <= 0.33:
        return 1
    return int(math.floor(clamp((max_co / 0.32) + 0.99999, 2.0, 8.0)))


def vof_scale_stretched_opq_sub3(opq_x, opq_y, opq_z, vol_cell, dims, inv_n):
    v_xp = _shift3d(vol_cell, dims, (1, 0, 0))
    v_yp = _shift3d(vol_cell, dims, (0, 1, 0))
    v_zp = _shift3d(vol_cell, dims, (0, 0, 1))
    sx, sy, sz = [], [], []
    for i, vc in enumerate(vol_cell):
        cx = 0.165 * min(vc, v_xp[i])
        cy = 0.165 * min(vc, v_yp[i])
        cz = 0.165 * min(vc, v_zp[i])
        sx.append((opq_x[i][0], clamp(opq_x[i][1] * inv_n, -cx, cx)))
        sy.append((opq_y[i][0], clamp(opq_y[i][1] * inv_n, -cy, cy)))
        sz.append((opq_z[i][0], clamp(opq_z[i][1] * inv_n, -cz, cz)))
    return sx, sy, sz


def plic_myc_normal_stretched_from_diffs(
    a_xm, a_xp, a_ym, a_yp, a_zm, a_zp,
    dhpz_dx, dhpz_dy, dhpy_dx, dhpy_dz, dhpx_dy, dhpx_dz,
    dhnz_dx, dhnz_dy, dhny_dx, dhny_dz, dhnx_dy, dhnx_dz,
    corner_diffs, d_c, span_x, span_y, span_z, f32=False,
):
    sx = 1.0 if a_xm >= a_xp else -1.0
    sy = 1.0 if a_ym >= a_yp else -1.0
    sz = 1.0 if a_zm >= a_zp else -1.0
    eps_sp = 1.0e-6 if f32 else 1.0e-12
    inv_sx = 1.0 / max(span_x, eps_sp)
    inv_sy = 1.0 / max(span_y, eps_sp)
    inv_sz = 1.0 / max(span_z, eps_sp)

    mx_z, my_z = -dhpz_dx * inv_sx, -dhpz_dy * inv_sy
    inv_z = 1.0 / math.sqrt(mx_z * mx_z + my_z * my_z + 1.0)

    mx_y, mz_y = -dhpy_dx * inv_sx, -dhpy_dz * inv_sz
    inv_y = 1.0 / math.sqrt(mx_y * mx_y + mz_y * mz_y + 1.0)

    my_x, mz_x = -dhpx_dy * inv_sy, -dhpx_dz * inv_sz
    inv_x = 1.0 / math.sqrt(my_x * my_x + mz_x * mz_x + 1.0)

    if inv_x >= inv_y and inv_x >= inv_z:
        nc = (sx * inv_x, my_x * inv_x, mz_x * inv_x)
        c_dom = inv_x
    elif inv_y >= inv_z:
        nc = (mx_y * inv_y, sy * inv_y, mz_y * inv_y)
        c_dom = inv_y
    else:
        nc = (mx_z * inv_z, my_z * inv_z, sz * inv_z)
        c_dom = inv_z

    cdx, cdy, cdz = corner_diffs
    yx = -(2.0 * (dhnz_dx + dhny_dx) + cdx) * inv_sx
    yy = -(2.0 * (dhnz_dy + dhnx_dy) + cdy) * inv_sy
    yz = -(2.0 * (dhny_dz + dhnx_dz) + cdz) * inv_sz
    y_norm_sq = yx * yx + yy * yy + yz * yz
    eps_sq = 1.0e-12 if f32 else 1.0e-24
    if y_norm_sq <= eps_sq:
        n_phys = nc
    else:
        y_inv = 1.0 / math.sqrt(y_norm_sq)
        ny = (yx * y_inv, yy * y_inv, yz * y_inv)
        y_dom = max(abs(ny[0]), abs(ny[1]), abs(ny[2]))
        n_phys = ny if y_dom < c_dom else nc
    return (n_phys[0] * d_c[0], n_phys[1] * d_c[1], n_phys[2] * d_c[2])


def _myc_heights_stretched_open(alpha, dxyz, op_x, op_y, op_z, dims):
    n = len(alpha)
    a_xm = _shift3d(alpha, dims, (-1, 0, 0))
    a_xp = _shift3d(alpha, dims, (1, 0, 0))
    a_ym = _shift3d(alpha, dims, (0, -1, 0))
    a_yp = _shift3d(alpha, dims, (0, 1, 0))
    a_zm = _shift3d(alpha, dims, (0, 0, -1))
    a_zp = _shift3d(alpha, dims, (0, 0, 1))
    d_xm = _shift3d(dxyz, dims, (-1, 0, 0))
    d_xp = _shift3d(dxyz, dims, (1, 0, 0))
    d_ym = _shift3d(dxyz, dims, (0, -1, 0))
    d_yp = _shift3d(dxyz, dims, (0, 1, 0))
    d_zm = _shift3d(dxyz, dims, (0, 0, -1))
    d_zp = _shift3d(dxyz, dims, (0, 0, 1))
    ox_w = _shift3d(op_x, dims, (-1, 0, 0))
    oy_w = _shift3d(op_y, dims, (0, -1, 0))
    oz_w = _shift3d(op_z, dims, (0, 0, -1))
    h_phys, h_norm = [], []
    for i in range(n):
        ac = alpha[i]
        dc = dxyz[i]
        axm, axp = lerp(ac, a_xm[i], ox_w[i][0]), lerp(ac, a_xp[i], op_x[i][0])
        aym, ayp = lerp(ac, a_ym[i], oy_w[i][0]), lerp(ac, a_yp[i], op_y[i][0])
        azm, azp = lerp(ac, a_zm[i], oz_w[i][0]), lerp(ac, a_zp[i], op_z[i][0])
        h_phys.append((
            d_xm[i][0] * axm + dc[0] * ac + d_xp[i][0] * axp,
            d_ym[i][1] * aym + dc[1] * ac + d_yp[i][1] * ayp,
            d_zm[i][2] * azm + dc[2] * ac + d_zp[i][2] * azp,
        ))
        h_norm.append((axm + ac + axp, aym + ac + ayp, azm + ac + azp))
    return (
        h_phys,
        h_norm,
        (a_xm, a_xp, a_ym, a_yp, a_zm, a_zp),
        (d_xm, d_xp, d_ym, d_yp, d_zm, d_zp),
        (ox_w, oy_w, oz_w),
    )


def _cell_out_fluxes_stretched_open(alpha, dxyz, vol_cell, vol_fracs, op_x, op_y, op_z, dims, ax, f32=True):
    n = len(alpha)
    eps_v = 1.0e-12 if f32 else 1.0e-18
    h_phys, h_norm, (a_xm, a_xp, a_ym, a_yp, a_zm, a_zp), (d_xm, d_xp, d_ym, d_yp, d_zm, d_zp), (ox_w, oy_w, oz_w) = (
        _myc_heights_stretched_open(alpha, dxyz, op_x, op_y, op_z, dims)
    )
    hp_xm = _shift3d(h_phys, dims, (-1, 0, 0))
    hp_xp = _shift3d(h_phys, dims, (1, 0, 0))
    hp_ym = _shift3d(h_phys, dims, (0, -1, 0))
    hp_yp = _shift3d(h_phys, dims, (0, 1, 0))
    hp_zm = _shift3d(h_phys, dims, (0, 0, -1))
    hp_zp = _shift3d(h_phys, dims, (0, 0, 1))
    hn_xm = _shift3d(h_norm, dims, (-1, 0, 0))
    hn_xp = _shift3d(h_norm, dims, (1, 0, 0))
    hn_ym = _shift3d(h_norm, dims, (0, -1, 0))
    hn_yp = _shift3d(h_norm, dims, (0, 1, 0))
    hn_zm = _shift3d(h_norm, dims, (0, 0, -1))
    hn_zp = _shift3d(h_norm, dims, (0, 0, 1))
    c_diffs = _corner_diffs_open(alpha, op_x, op_y, op_z, ox_w, oy_w, oz_w, dims)

    f_out = []
    for i in range(n):
        ac = alpha[i]
        vc = vol_cell[i]
        vf = vol_fracs[i]
        qe = op_x[i][1] if ax == 0 else (op_y[i][1] if ax == 1 else op_z[i][1])
        qw = ox_w[i][1] if ax == 0 else (oy_w[i][1] if ax == 1 else oz_w[i][1])
        inv_vc = 1.0 / max(vc, eps_v)
        c_pos = max(0.0, qe) * inv_vc
        c_neg = max(0.0, -qw) * inv_vc
        if ac <= 0.0 or (c_pos <= 0.0 and c_neg <= 0.0):
            f_out.append((0.0, 0.0))
        elif ac >= 1.0:
            fc = plic_cap_out_fluxes(c_pos, c_neg, vf)
            f_out.append((fc[0] * vc, fc[1] * vc))
        else:
            dc = dxyz[i]
            ex_r, wx_r = op_x[i][0], ox_w[i][0]
            ey_r, wy_r = op_y[i][0], oy_w[i][0]
            ez_r, wz_r = op_z[i][0], oz_w[i][0]
            span_x = wx_r * 0.5 * (d_xm[i][0] + dc[0]) + ex_r * 0.5 * (dc[0] + d_xp[i][0])
            span_y = wy_r * 0.5 * (d_ym[i][1] + dc[1]) + ey_r * 0.5 * (dc[1] + d_yp[i][1])
            span_z = wz_r * 0.5 * (d_zm[i][2] + dc[2]) + ez_r * 0.5 * (dc[2] + d_zp[i][2])
            hpc, hnc = h_phys[i], h_norm[i]
            nv = plic_myc_normal_stretched_from_diffs(
                lerp(ac, a_xm[i], wx_r), lerp(ac, a_xp[i], ex_r),
                lerp(ac, a_ym[i], wy_r), lerp(ac, a_yp[i], ey_r),
                lerp(ac, a_zm[i], wz_r), lerp(ac, a_zp[i], ez_r),
                lerp(hpc[2], hp_xp[i][2], ex_r) - lerp(hpc[2], hp_xm[i][2], wx_r),
                lerp(hpc[2], hp_yp[i][2], ey_r) - lerp(hpc[2], hp_ym[i][2], wy_r),
                lerp(hpc[1], hp_xp[i][1], ex_r) - lerp(hpc[1], hp_xm[i][1], wx_r),
                lerp(hpc[1], hp_zp[i][1], ez_r) - lerp(hpc[1], hp_zm[i][1], wz_r),
                lerp(hpc[0], hp_yp[i][0], ey_r) - lerp(hpc[0], hp_ym[i][0], wy_r),
                lerp(hpc[0], hp_zp[i][0], ez_r) - lerp(hpc[0], hp_zm[i][0], wz_r),
                lerp(hnc[2], hn_xp[i][2], ex_r) - lerp(hnc[2], hn_xm[i][2], wx_r),
                lerp(hnc[2], hn_yp[i][2], ey_r) - lerp(hnc[2], hn_ym[i][2], wy_r),
                lerp(hnc[1], hn_xp[i][1], ex_r) - lerp(hnc[1], hn_xm[i][1], wx_r),
                lerp(hnc[1], hn_zp[i][1], ez_r) - lerp(hnc[1], hn_zm[i][1], wz_r),
                lerp(hnc[0], hn_yp[i][0], ey_r) - lerp(hnc[0], hn_ym[i][0], wy_r),
                lerp(hnc[0], hn_zp[i][0], ez_r) - lerp(hnc[0], hn_zm[i][0], wz_r),
                c_diffs[i], dc, span_x, span_y, span_z, f32=f32,
            )
            ff = plic_cell_out_fluxes(ac, nv, ax, c_pos, c_neg, vf, f32=f32)
            f_out.append((ff[0] * vc, ff[1] * vc))
    return f_out, (ox_w, oy_w, oz_w)


def plic_stretched_axis_sweep_volfrac(alpha, cc, dxyz, vol_cell, vol_fracs, op_x, op_y, op_z, dims, ax, cancel_dil=False, f32=True, dil_mask=None):
    delta = (1, 0, 0) if ax == 0 else ((0, 1, 0) if ax == 1 else (0, 0, 1))
    neg1 = (-delta[0], -delta[1], -delta[2])
    eps_v = 1.0e-12 if f32 else 1.0e-18
    n = len(alpha)
    f_out, (ox_w, oy_w, oz_w) = _cell_out_fluxes_stretched_open(alpha, dxyz, vol_cell, vol_fracs, op_x, op_y, op_z, dims, ax, f32=f32)
    op_ax = op_x if ax == 0 else (op_y if ax == 1 else op_z)
    op_ax_w = ox_w if ax == 0 else (oy_w if ax == 1 else oz_w)
    f_out_p = _shift3d(f_out, dims, delta)
    f_out_m = _shift3d(f_out, dims, neg1)
    out = []
    for i in range(n):
        qe, qw = op_ax[i][1], op_ax_w[i][1]
        fe = f_out[i][0] if qe >= 0.0 else -f_out_p[i][1]
        fw = f_out_m[i][0] if qw >= 0.0 else -f_out[i][1]
        ve = max(vol_fracs[i] * vol_cell[i], eps_v)
        if dil_mask is not None and cancel_dil:
            o1e, o1w = (op_z[i][1], oz_w[i][1]) if ax == 0 else (op_x[i][1], ox_w[i][1])
            o2e, o2w = (op_z[i][1], oz_w[i][1]) if ax == 1 else (op_y[i][1], oy_w[i][1])
            other_div = (o1e - o1w) + (o2e - o2w)
            dil_term = lerp(other_div, -(qe - qw), dil_mask[i])
            d_alpha = ((fe - fw) + cc[i] * dil_term) / ve
        elif cancel_dil:
            op1_e, op1_w = (op_z[i], oz_w[i]) if ax == 0 else (op_x[i], ox_w[i])
            op2_e, op2_w = (op_z[i], oz_w[i]) if ax == 1 else (op_y[i], oy_w[i])
            all_open = (op_ax[i][0] * op_ax_w[i][0] * op1_e[0] * op1_w[0] * op2_e[0] * op2_w[0]) > 0.999
            other_div = (op1_e[1] - op1_w[1]) + (op2_e[1] - op2_w[1])
            dil_term = other_div if all_open else -(qe - qw)
            d_alpha = ((fe - fw) + cc[i] * dil_term) / ve
        else:
            d_alpha = ((fe - fw) - cc[i] * (qe - qw)) / ve
        out.append(clamp01(alpha[i] - d_alpha))
    return out


def plic_stretched_wy_step_volfrac_xyz(alpha, dxyz, vol_cell, vol_fracs, op_x, op_y, op_z, dims, cancel_dil3=True, f32=True, body_cut=None):
    cc = [1.0 if a >= 0.5 else 0.0 for a in alpha]
    dm = plic_dynamic_dil_mask(alpha, body_cut, op_x, op_y, op_z, dims) if body_cut is not None else None
    ax = plic_stretched_axis_sweep_volfrac(alpha, cc, dxyz, vol_cell, vol_fracs, op_x, op_y, op_z, dims, 0, False, f32=f32)
    ay = plic_stretched_axis_sweep_volfrac(ax, cc, dxyz, vol_cell, vol_fracs, op_x, op_y, op_z, dims, 1, False, f32=f32)
    return plic_stretched_axis_sweep_volfrac(ay, cc, dxyz, vol_cell, vol_fracs, op_x, op_y, op_z, dims, 2, cancel_dil3, f32=f32, dil_mask=dm)


def plic_stretched_wy_step_volfrac_zyx(alpha, dxyz, vol_cell, vol_fracs, op_x, op_y, op_z, dims, cancel_dil3=True, f32=True, body_cut=None):
    cc = [1.0 if a >= 0.5 else 0.0 for a in alpha]
    dm = plic_dynamic_dil_mask(alpha, body_cut, op_x, op_y, op_z, dims) if body_cut is not None else None
    az = plic_stretched_axis_sweep_volfrac(alpha, cc, dxyz, vol_cell, vol_fracs, op_x, op_y, op_z, dims, 2, False, f32=f32)
    ay = plic_stretched_axis_sweep_volfrac(az, cc, dxyz, vol_cell, vol_fracs, op_x, op_y, op_z, dims, 1, False, f32=f32)
    return plic_stretched_axis_sweep_volfrac(ay, cc, dxyz, vol_cell, vol_fracs, op_x, op_y, op_z, dims, 0, cancel_dil3, f32=f32, dil_mask=dm)


def plic_stretched_mom_axis_sweep_volfrac(alpha, vel, vel0, cc, dxyz, vol_cell, vol_fracs, op_x, op_y, op_z, dims, ax, u_cap_scale, cancel_dil=False, f32=True, dil_mask=None):
    delta = (1, 0, 0) if ax == 0 else ((0, 1, 0) if ax == 1 else (0, 0, 1))
    neg1 = (-delta[0], -delta[1], -delta[2])
    pos2 = (2 * delta[0], 2 * delta[1], 2 * delta[2])
    eps_v = 1.0e-12 if f32 else 1.0e-18
    n = len(alpha)
    f_out, (ox_w, oy_w, oz_w) = _cell_out_fluxes_stretched_open(alpha, dxyz, vol_cell, vol_fracs, op_x, op_y, op_z, dims, ax, f32=f32)
    op_ax = op_x if ax == 0 else (op_y if ax == 1 else op_z)
    op_ax_w = ox_w if ax == 0 else (oy_w if ax == 1 else oz_w)
    op_ax_e = _shift3d(op_ax, dims, delta)
    f_out_p = _shift3d(f_out, dims, delta)
    a_m1 = _shift3d(alpha, dims, neg1)
    a_p1 = _shift3d(alpha, dims, delta)
    a_p2 = _shift3d(alpha, dims, pos2)
    vc_p1 = _shift3d(vol_cell, dims, delta)
    vf_p1 = _shift3d(vol_fracs, dims, delta)
    v_m1 = _shift3d(vel, dims, neg1)
    v_p1 = _shift3d(vel, dims, delta)
    v_p2 = _shift3d(vel, dims, pos2)
    m_east, u_east = [], []
    for i in range(n):
        qe = op_ax[i][1]
        pos = qe >= 0.0
        fe = f_out[i][0] if pos else -f_out_p[i][1]
        me = 1.2 * qe + 998.8 * fe
        a_up = a_m1[i] if pos else a_p2[i]
        a_don = alpha[i] if pos else a_p1[i]
        a_acc = a_p1[i] if pos else alpha[i]
        vc_don = max(vol_cell[i] if pos else vc_p1[i], eps_v)
        vf_don = vol_fracs[i] if pos else vf_p1[i]
        phi_don = qe / vc_don
        r_up, r_don, r_acc = rho_of(a_up), rho_of(a_don), rho_of(a_acc)
        r_min = min(r_up, r_don, r_acc)
        r_max = max(r_up, r_don, r_acc)
        w_phase = 1.0 if a_don >= 0.35 else clamp01(1.0 - a_don * 1.0e6)
        smooth_rho = (r_min >= 0.5 * r_max) and (w_phase > 0.0) and (abs(phi_don) <= 0.25 * vf_don)
        if qe != 0.0:
            u_upw = vel[i] if pos else v_p1[i]
            if smooth_rho:
                u_vl = plic_van_leer_face_vec3(v_m1[i], vel[i], v_p1[i], v_p2[i], op_ax_w[i][0], op_ax_e[i][0], phi_don, f32=f32)
                ue = u_vl if w_phase >= 1.0 else tuple(lerp(u_upw[j], u_vl[j], w_phase) for j in range(3))
            else:
                ue = u_upw
        else:
            ue = vel[i]
        m_east.append((fe, me))
        u_east.append(ue)
    m_west = _shift3d(m_east, dims, neg1)
    u_west = _shift3d(u_east, dims, neg1)
    a_out, v_out = [], []
    for i in range(n):
        inv_ve = 1.0 / max(vol_fracs[i] * vol_cell[i], eps_v)
        fe, me = m_east[i]
        fw, mw = m_west[i]
        dq_ax = op_ax[i][1] - op_ax_w[i][1]
        if dil_mask is not None and cancel_dil:
            o1e, o1w = (op_z[i][1], oz_w[i][1]) if ax == 0 else (op_x[i][1], ox_w[i][1])
            o2e, o2w = (op_z[i][1], oz_w[i][1]) if ax == 1 else (op_y[i][1], oy_w[i][1])
            other_div = (o1e - o1w) + (o2e - o2w)
            dq_dil = lerp(-other_div, dq_ax, dil_mask[i])
            d_alpha = ((fe - fw) - cc[i] * dq_dil) * inv_ve
            m_dil = 1.2 * dq_ax + 998.8 * cc[i] * dq_dil
        elif cancel_dil:
            op1_e, op1_w = (op_z[i], oz_w[i]) if ax == 0 else (op_x[i], ox_w[i])
            op2_e, op2_w = (op_z[i], oz_w[i]) if ax == 1 else (op_y[i], oy_w[i])
            all_open = (op_ax[i][0] * op_ax_w[i][0] * op1_e[0] * op1_w[0] * op2_e[0] * op2_w[0]) > 0.999
            dq_dil = -((op1_e[1] - op1_w[1]) + (op2_e[1] - op2_w[1])) if all_open else dq_ax
            d_alpha = ((fe - fw) - cc[i] * dq_dil) * inv_ve
            m_dil = 1.2 * dq_ax + 998.8 * cc[i] * dq_dil
        else:
            d_alpha = ((fe - fw) - cc[i] * dq_ax) * inv_ve
            m_dil = (1.2 + 998.8 * cc[i]) * dq_ax
        a_next = clamp01(alpha[i] - d_alpha)
        rho_next = rho_of(a_next)
        vc_v = vel[i]
        v0 = vel0[i]
        ue, uw = u_east[i], u_west[i]
        scale = inv_ve / rho_next
        dc = dxyz[i]
        cap_x, cap_y, cap_z = u_cap_scale * dc[0], u_cap_scale * dc[1], u_cap_scale * dc[2]
        vn = (
            clamp(vc_v[0] - ((ue[0] - vc_v[0]) * me - (uw[0] - vc_v[0]) * mw + (vc_v[0] - v0[0]) * m_dil) * scale, -cap_x, cap_x),
            clamp(vc_v[1] - ((ue[1] - vc_v[1]) * me - (uw[1] - vc_v[1]) * mw + (vc_v[1] - v0[1]) * m_dil) * scale, -cap_y, cap_y),
            clamp(vc_v[2] - ((ue[2] - vc_v[2]) * me - (uw[2] - vc_v[2]) * mw + (vc_v[2] - v0[2]) * m_dil) * scale, -cap_z, cap_z),
        )
        a_out.append(a_next)
        v_out.append(vn)
    return a_out, v_out


def plic_stretched_mom_wy_step_volfrac_xyz(alpha, vel, dxyz, vol_cell, vol_fracs, op_x, op_y, op_z, dims, u_cap_scale, cancel_dil3=True, f32=True, body_cut=None):
    cc = [1.0 if a >= 0.5 else 0.0 for a in alpha]
    dm = plic_dynamic_dil_mask(alpha, body_cut, op_x, op_y, op_z, dims) if body_cut is not None else None
    ax, vx = plic_stretched_mom_axis_sweep_volfrac(alpha, vel, vel, cc, dxyz, vol_cell, vol_fracs, op_x, op_y, op_z, dims, 0, u_cap_scale, False, f32=f32)
    ay, vy = plic_stretched_mom_axis_sweep_volfrac(ax, vx, vel, cc, dxyz, vol_cell, vol_fracs, op_x, op_y, op_z, dims, 1, u_cap_scale, False, f32=f32)
    return plic_stretched_mom_axis_sweep_volfrac(ay, vy, vel, cc, dxyz, vol_cell, vol_fracs, op_x, op_y, op_z, dims, 2, u_cap_scale, cancel_dil3, f32=f32, dil_mask=dm)


def plic_stretched_mom_wy_step_volfrac_zyx(alpha, vel, dxyz, vol_cell, vol_fracs, op_x, op_y, op_z, dims, u_cap_scale, cancel_dil3=True, f32=True, body_cut=None):
    cc = [1.0 if a >= 0.5 else 0.0 for a in alpha]
    dm = plic_dynamic_dil_mask(alpha, body_cut, op_x, op_y, op_z, dims) if body_cut is not None else None
    az, vz = plic_stretched_mom_axis_sweep_volfrac(alpha, vel, vel, cc, dxyz, vol_cell, vol_fracs, op_x, op_y, op_z, dims, 2, u_cap_scale, False, f32=f32)
    ay, vy = plic_stretched_mom_axis_sweep_volfrac(az, vz, vel, cc, dxyz, vol_cell, vol_fracs, op_x, op_y, op_z, dims, 1, u_cap_scale, False, f32=f32)
    return plic_stretched_mom_axis_sweep_volfrac(ay, vy, vel, cc, dxyz, vol_cell, vol_fracs, op_x, op_y, op_z, dims, 0, u_cap_scale, cancel_dil3, f32=f32, dil_mask=dm)
