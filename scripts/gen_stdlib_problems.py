#!/usr/bin/env python3
"""Generates deterministic 64-bit reference test fixtures (`stdlib/problems.json`) for `stdlib/tests.lay`."""
import cmath
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import gen_lam_seakeeping as gsk
import gen_lam_interfoam as gif
import roll_damping as rd


def _hollow_transfer(kx, hollow_len):
    beta = 0.5 * kx * hollow_len
    if abs(beta) < 0.20:
        b2 = beta * beta
        amp = 1.0 - b2 * (0.1 - b2 * ((1.0 / 280.0) - b2 * (1.0 / 15120.0)))
    else:
        amp = 3.0 * (math.sin(beta) - beta * math.cos(beta)) / (beta * beta * beta)
    return [amp, -beta]


def jint(n):
    return {"int": int(n)}


def jpair(a, b):
    return {"pair": [a, b]}


def j_v3(v):
    return jpair(float(v[0]), jpair(float(v[1]), float(v[2])))


def j_m3(m):
    return jpair(j_v3(m[0]), jpair(j_v3(m[1]), j_v3(m[2])))


def smooth5_py(t):
    c = min(max(t, 0.0), 1.0)
    return c * c * c * (c * (c * 6.0 - 15.0) + 10.0)


def softplus_u_py(u):
    if u < -20.0:
        return 0.0
    if u > 20.0:
        return u
    return math.log(1.0 + math.exp(u))


def softplus_min_py(x, floor, tau):
    return floor + tau * softplus_u_py((x - floor) / tau)


def seg_phase_exact(pa, pb, kx, ky, kappa, sign):
    w_a = complex(pa[2] * kappa, -(pa[0] * kx + sign * pa[1] * ky))
    w_b = complex(pb[2] * kappa, -(pb[0] * kx + sign * pb[1] * ky))
    d = w_b - w_a
    if abs(d) < 1e-3:
        w_mid = 0.5 * (w_a + w_b)
        d2 = d * d
        d4 = d2 * d2
        d6 = d4 * d2
        val = cmath.exp(w_mid) * (1.0 + d2 / 24.0 + d4 / 1920.0 + d6 / 322560.0)
    else:
        val = (cmath.exp(w_b) - cmath.exp(w_a)) / d
    return (val.real, val.imag)


def wave_eta_finite_depth_exact(cos_psi, amp, wk, depth):
    kh = max(wk * depth, 0.0)
    if kh > 25.0:
        c2 = 0.5
    else:
        sh = math.sinh(kh)
        c2 = (math.cosh(kh) * (2.0 + math.cosh(2.0 * kh))) / (4.0 * sh * sh * sh)
    return amp * cos_psi + c2 * wk * (amp * amp) * (2.0 * cos_psi * cos_psi - 1.0)


def wave_ch_pr_exact(z_pt, eta, wk, depth):
    z_eff = min(z_pt - eta, 0.0)
    sz = min(max(z_eff + depth, 0.0), depth)
    kh = max(wk * depth, 0.0)
    if kh > 50.0:
        return math.exp(wk * (sz - depth))
    return math.cosh(wk * sz) / math.cosh(kh)


def wave_hyp_vel_py(z_pt, eta, wk, depth):
    z_eff = min(z_pt - eta, 0.0)
    sz = min(max(z_eff + depth, 0.0), depth)
    ep = math.exp(wk * (sz - depth))
    em = math.exp(-wk * (sz + depth))
    e0 = math.exp(-2.0 * max(wk * depth, 0.05))
    den = max(1.0 - e0, 1e-6)
    return ((ep + em) / den, (ep - em) / den)


def wave_alpha_smooth_py(z_rel, eta, width):
    u = min(max((2.0 * (z_rel - eta)) / max(width, 1e-6), -30.0), 30.0)
    return 1.0 / (1.0 + math.exp(u))


def wave_vert_profile_smooth_py(z_rel, eta, k, depth):
    d = z_rel - eta
    tau = 1.0e-3 * max(depth, 1.0e-2)
    zw = 0.5 * (d - math.sqrt(d * d + tau * tau))
    s_lo = softplus_min_py(zw + depth, 0.0, tau)
    sz = depth - softplus_min_py(depth - s_lo, 0.0, tau)
    kh_safe = softplus_min_py(k * depth, 0.05, 0.01)
    ep = math.exp(k * (sz - depth))
    em = math.exp(-k * (sz + depth))
    e0 = math.exp(-2.0 * kh_safe)
    return (ep, em), (max(1.0 - e0, 1e-6), 1.0 + e0)


def vreman_b_inv_py(m):
    def pdet(a, b):
        cx = a[1] * b[2] - a[2] * b[1]
        cy = a[2] * b[0] - a[0] * b[2]
        cz = a[0] * b[1] - a[1] * b[0]
        return cx * cx + cy * cy + cz * cz

    return max(0.0, pdet(m[0], m[1]) + pdet(m[0], m[2]) + pdet(m[1], m[2]))


def vreman_ratio_py(grad_u):
    a0 = math.sqrt(sum(x * x for row in grad_u for x in row) + 1e-24)
    inv_a0 = 1.0 / a0
    ht = [[grad_u[r][c] * inv_a0 for r in range(3)] for c in range(3)]
    return 0.036 * a0 * math.sqrt(vreman_b_inv_py(ht) + 1e-24)


def vreman_aniso_nu_sgs_py(grad_u, d_c, c_vreman=0.036):
    a0 = math.sqrt(sum(x * x for row in grad_u for x in row) + 1e-24)
    inv_a0 = 1.0 / a0
    m = [[grad_u[r][c] * (d_c[r] * inv_a0) for c in range(3)] for r in range(3)]
    return c_vreman * a0 * math.sqrt(vreman_b_inv_py(m) + 1e-24)


def vreman_wale_sgs_py(grad_u, sgs_weights):
    """
    Scale-normalized Vreman (2004) & WALE (1999) algebraic SGS reference for `stdlib/turbulence.lam`:
    grad_u[i][j] = alpha_{i+1, j+1} = d u_j / d x_i (rows = x,y,z derivative; cols = ux,uy,uz component).
    """
    c_vreman, c_wale = sgs_weights
    a11, a12, a13 = grad_u[0]
    a21, a22, a23 = grad_u[1]
    a31, a32, a33 = grad_u[2]

    aa = (
        a11 * a11 + a12 * a12 + a13 * a13
        + a21 * a21 + a22 * a22 + a23 * a23
        + a31 * a31 + a32 * a32 + a33 * a33
    )
    a0 = math.sqrt(aa + 1e-24)
    inv_a0 = 1.0 / a0

    h = [[a * inv_a0 for a in row] for row in grad_u]
    ht = [[h[r][c] for r in range(3)] for c in range(3)]
    b_beta = vreman_b_inv_py(ht)
    nu_vreman_unit = a0 * math.sqrt(b_beta + 1e-24)

    sym_h = [[h[i][j] + ht[i][j] for j in range(3)] for i in range(3)]
    s2 = max(0.0, sum(x * x for row in sym_h for x in row) * 0.25)

    g2 = [[sum(h[i][k] * h[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    sym_g2 = [[0.5 * (g2[i][j] + g2[j][i]) for j in range(3)] for i in range(3)]
    tr3 = (sym_g2[0][0] + sym_g2[1][1] + sym_g2[2][2]) / 3.0
    sd = [[sym_g2[i][j] - (tr3 if i == j else 0.0) for j in range(3)] for i in range(3)]

    d4 = max(0.0, sum(x * x for row in sd for x in row))
    sqrt_d4 = math.sqrt(d4 + 1e-24)
    num_w = d4 * sqrt_d4
    den_w = s2 * s2 * math.sqrt(s2 + 1e-24) + d4 * math.sqrt(sqrt_d4) + 1e-12
    nu_wale_unit = a0 * (num_w / den_w)

    nu_sgs = c_vreman * nu_vreman_unit + c_wale * nu_wale_unit
    return (nu_vreman_unit, nu_wale_unit), nu_sgs


def spalding_f_df_py(u_plus, kappa=0.41, inv_e=1.0 / 9.8):
    up = max(0.0, u_plus)
    ku = min(kappa * up, 25.0)
    if ku < 0.1:
        exc = (ku ** 4 / 24.0) * (1.0 + ku * (0.2 + ku / 30.0))
        dexc = (ku ** 3 / 6.0) * (1.0 + ku * (0.25 + ku * 0.05))
    else:
        eku = math.exp(ku)
        exc = max(0.0, eku - (1.0 + ku + 0.5 * ku * ku + (ku ** 3) / 6.0))
        dexc = max(0.0, eku - (1.0 + ku + 0.5 * ku * ku))
    return up + inv_e * exc, 1.0 + kappa * inv_e * dexc, exc


def spalding_wall_law_py(vel, normal, y_wall, nu_mol, y_plus_probe, kappa=0.41, inv_e=1.0 / 9.8):
    e_val = 1.0 / inv_e
    inv_k = 1.0 / kappa
    n_len = math.sqrt(sum(c * c for c in normal) + 1e-24)
    nh = [c / n_len for c in normal]
    vn = sum(v * n for v, n in zip(vel, nh))
    ut_vec = [v - vn * n for v, n in zip(vel, nh)]
    ut_sq = sum(c * c for c in ut_vec)
    u_tan = math.sqrt(ut_sq + 1e-24) if ut_sq > 1e-24 else 0.0

    y_safe = max(y_wall, 1e-12)
    nu_safe = max(nu_mol, 1e-12)
    rey = (u_tan * y_safe) / nu_safe
    if rey <= 0.0:
        u_plus = 0.0
    else:
        u_visc = math.sqrt(rey)
        u_rough = max(1.0, inv_k * math.log(1.0 + e_val * rey * 0.05))
        u_log = max(1.0, inv_k * math.log(1.0 + e_val * (rey / u_rough)))
        u_plus = min(u_visc, u_log)
        for _ in range(6):
            yp, dyp, _ = spalding_f_df_py(u_plus, kappa, inv_e)
            u_plus = max(0.0, min(60.0, u_plus - (u_plus * yp - rey) / max(yp + u_plus * dyp, 1e-12)))
    y_plus, _, exc = spalding_f_df_py(u_plus, kappa, inv_e)
    u_tau = (nu_safe * y_plus) / y_safe
    nu_t_wall = nu_safe * (inv_e * exc) / max(u_plus, 1e-12) if u_plus > 1e-12 else 0.0

    # Inverse u+(y+) at y_plus_probe
    if y_plus_probe <= 0.0:
        u_inv = 0.0
    else:
        u_inv = min(y_plus_probe, max(1.0, inv_k * math.log(1.0 + e_val * y_plus_probe)))
        for _ in range(6):
            yp_i, dyp_i, _ = spalding_f_df_py(u_inv, kappa, inv_e)
            u_inv = max(0.0, min(60.0, u_inv - (yp_i - y_plus_probe) / max(dyp_i, 1e-12)))
    return ((u_tau, nu_t_wall), (y_plus, u_plus)), u_inv


def cicsam_face_flux_py(a_ll, a_l, a_r, a_rr, gsq_l, gsq_r, phi_lam, w_cic):
    pos = phi_lam >= 0.0
    don = a_l if pos else a_r
    acc = a_r if pos else a_l
    upr = a_ll if pos else a_rr
    f_upw = phi_lam * don
    c = min(abs(phi_lam), 1.0)
    omc = 1.0 - c
    pc = c * omc
    dup = don - upr
    ddn = acc - don
    dasq = (a_r - a_l) ** 2
    g3d = max(dasq, 0.5 * (gsq_l + gsq_r))
    gam = min(1.0, 1.5 * dasq / (g3d + 1e-8))
    sup = 1.0 if dup >= 0.0 else -1.0
    sph = 1.0 if pos else -1.0
    u_v = sup * dup
    d_v = max(0.0, sup * ddn)
    mvl = (pc * u_v * d_v) / (u_v + d_v + 1e-6)
    chi_c = min(c * d_v, omc * u_v)
    cuq = min(chi_c, pc * (u_v + 3.0 * d_v) * 0.125)
    mcic = cuq + (chi_c - cuq) * gam
    a_anti = (sph * sup) * (mvl + (mcic - mvl) * w_cic)
    return (f_upw, a_anti)


def cicsam_rhie_chow_flux_py(
    a_ll, a_l, a_r, a_rr, gsq_l, gsq_r, vel_l, vel_r, p_l, p_r, gz_l, gz_r, open_vof, dt, dx, c_alpha
):
    lam = (0.5 * dt) / dx
    rho_l = gif.rho_of(a_l)
    rho_r = gif.rho_of(a_r)
    beta_f = 2.0 / (rho_l + rho_r)
    gz_f = 0.5 * (gz_l + gz_r)
    dp_bf = (p_r - p_l) - gz_f * (rho_r - rho_l)
    phi_raw = (0.5 * (vel_l + vel_r) - (2.0 * lam) * beta_f * dp_bf) * open_vof
    phi_lam = min(max(lam * phi_raw, -0.165), 0.165)
    w_cic = min(max(c_alpha, 0.0), 1.0)
    return cicsam_face_flux_py(a_ll, a_l, a_r, a_rr, gsq_l, gsq_r, phi_lam, w_cic)


def zalesak_ew_stat_py(east, west):
    div_upw = east[0] - west[0]
    p_in = max(-east[1], 0.0) + max(west[1], 0.0)
    p_out = max(east[1], 0.0) + max(-west[1], 0.0)
    return (div_upw, (p_in, p_out))


def zalesak_r_lims_py(alpha, div_upw, p_in, p_out):
    a_low = alpha - div_upw
    rp = min(1.0, max(0.0, 1.0 - a_low) / (p_in + 1e-12))
    rm = min(1.0, max(0.0, a_low) / (p_out + 1e-12))
    return (rp, rm)


def zalesak_flux_py(flux_pair, r_l, r_r):
    f_upw, a_anti = flux_pair
    lim = min(r_l[1], r_r[0]) if a_anti >= 0.0 else min(r_l[0], r_r[1])
    return f_upw + a_anti * lim


def tvd_lw_face_py(q_l, q_r, dq_pos, dq_neg, phi):
    pos = phi >= 0.0
    q_don = q_l if pos else q_r
    d_up = dq_pos if pos else dq_neg
    d_dn = (q_r - q_l) if pos else (q_l - q_r)
    s_up = 1.0 if d_up >= 0.0 else -1.0
    u = s_up * d_up
    d = max(0.0, s_up * d_dn)
    limiter = (2.0 * u * d) / (u + d + 1e-8)
    q_face = q_don + 0.5 * (1.0 - abs(phi)) * s_up * limiter
    return phi * q_face


# D3Q19 discrete velocities (matching stdlib/lbm.lam ordering)
# Flat list of 19: f0, ax(+x,-x,+y,-y,+z,-z), ed(xy++ (+,+),(-,-), xy+- (+,-),(-,+), xz++, xz+-, yz++, yz+-)
D3Q19_C = [
    (0, 0, 0),
    (1, 0, 0), (-1, 0, 0),
    (0, 1, 0), (0, -1, 0),
    (0, 0, 1), (0, 0, -1),
    (1, 1, 0), (-1, -1, 0), (1, -1, 0), (-1, 1, 0),
    (1, 0, 1), (-1, 0, -1), (1, 0, -1), (-1, 0, 1),
    (0, 1, 1), (0, -1, -1), (0, 1, -1), (0, -1, 1),
]
D3Q19_W = [1.0 / 3.0] + [1.0 / 18.0] * 6 + [1.0 / 36.0] * 12
D3Q19_OPP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17]


def d3q19_eq_py(rho, u):
    u2 = u[0] * u[0] + u[1] * u[1] + u[2] * u[2]
    base = 1.0 - 1.5 * u2
    f = []
    for c, w in zip(D3Q19_C, D3Q19_W):
        cu = c[0] * u[0] + c[1] * u[1] + c[2] * u[2]
        f.append(rho * w * (base + 3.0 * cu + 4.5 * cu * cu))
    return f


def d3q19_moments_py(f):
    rho = sum(f)
    inv_rho = 1.0 / max(rho, 1e-12)
    ux = sum(fi * c[0] for fi, c in zip(f, D3Q19_C)) * inv_rho
    uy = sum(fi * c[1] for fi, c in zip(f, D3Q19_C)) * inv_rho
    uz = sum(fi * c[2] for fi, c in zip(f, D3Q19_C)) * inv_rho
    return rho, (ux, uy, uz)


def d3q19_neq_stress_py(f, feq):
    df = [a - b for a, b in zip(f, feq)]
    pxx = sum(d * c[0] * c[0] for d, c in zip(df, D3Q19_C))
    pyy = sum(d * c[1] * c[1] for d, c in zip(df, D3Q19_C))
    pzz = sum(d * c[2] * c[2] for d, c in zip(df, D3Q19_C))
    pxy = sum(d * c[0] * c[1] for d, c in zip(df, D3Q19_C))
    pxz = sum(d * c[0] * c[2] for d, c in zip(df, D3Q19_C))
    pyz = sum(d * c[1] * c[2] for d, c in zip(df, D3Q19_C))
    return (pxx, pyy, pzz), (pxy, pxz, pyz)


def d3q19_reconstruct_py(feq, pi_diag, pi_off, omega):
    scale = 1.0 - omega
    pxx, pyy, pzz = pi_diag
    pxy, pxz, pyz = pi_off
    tr = (pxx + pyy + pzz) / 3.0
    out = []
    for feq_i, c, w in zip(feq, D3Q19_C, D3Q19_W):
        cx, cy, cz = c
        qxx = cx * cx - 1.0 / 3.0
        qyy = cy * cy - 1.0 / 3.0
        qzz = cz * cz - 1.0 / 3.0
        f1 = 4.5 * w * (
            qxx * pxx + qyy * pyy + qzz * pzz
            + 2.0 * (cx * cy * pxy + cx * cz * pxz + cy * cz * pyz)
        )
        out.append(feq_i + scale * f1)
    return out


def d3q19_bounce_back_py(f):
    return [f[D3Q19_OPP[i]] for i in range(19)]


def cubic_root(c, lo, hi):
    # Exact bisection/Newton for x^3 - 2*x - c = 0
    x = 0.5 * (lo + hi)
    for _ in range(50):
        f = x * x * x - 2.0 * x - c
        df = 3.0 * x * x - 2.0
        x -= f / df
    return x


def main():
    # 1. std1_math_transcend: expanded across 4 quadrants + smooth axes & multiple lnPos decades
    std1_cases = [
        # (x_ln, (y_at, x_at), (a_sp, b_sp, tau_sp), (t_sm, (h_a, h_b)))
        (2.718281828, (-0.75, -1.25), (0.052, 0.048, 0.002), (0.35, (1.5e-3, 4.5e-3))),  # Q3 (original)
        (1.0, (0.75, 1.25), (0.10, 0.05, 0.01), (0.50, (2.0e-3, 2.0e-3))),               # Q1
        (10.0, (0.75, -1.25), (0.02, 0.05, 0.01), (0.15, (1.0e-3, 9.0e-3))),             # Q2
        (0.25, (-0.75, 1.25), (0.12, 0.08, 0.01), (0.85, (3.0e-3, 6.0e-3))),             # Q4
        (1e-3, (0.0, 1.0), (0.05, 0.05, 0.005), (0.25, (1.0, 4.0))),                     # +x axis
        (1e3, (1.0, 0.0), (0.08, 0.04, 0.005), (0.75, (0.5, 1.5))),                      # +y axis
        (1e4, (-1.0, 0.0), (0.01, 0.05, 0.005), (0.60, (0.2, 0.8))),                     # -y axis
    ]
    std1_tests = []
    for x_ln, (y_at, x_at), (a_sp, b_sp, tau_sp), (t_sm, (h_a, h_b)) in std1_cases:
        in1 = jpair(
            jpair(x_ln, jpair(y_at, x_at)),
            jpair(jpair(a_sp, jpair(b_sp, tau_sp)), jpair(t_sm, jpair(h_a, h_b))),
        )
        out1 = jpair(
            jpair(math.log(x_ln), math.atan2(y_at, x_at)),
            jpair(
                softplus_min_py(a_sp, b_sp, tau_sp),
                jpair(smooth5_py(t_sm), (2.0 * h_a * h_b) / (h_a + h_b + 1e-12)),
            ),
        )
        std1_tests.append({"in": [in1], "out": out1})

    # 2. std2_vec_quat: 2 vectors
    std2_cases = [
        ((1.25, -0.5), (-0.4, 0.8), (1.5, -2.0, 0.75), (-0.5, 1.25, 2.0), (2.0, -1.0, 0.5), (0.25, -0.15, 0.4)),
        ((-0.3, 1.1), (0.6, -0.7), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (-1.5, 0.25, 3.0), (-0.4, 0.3, -0.2)),
    ]
    std2_tests = []
    for z1, z2, va, vb, vp, (roll, pitch, yaw) in std2_cases:
        zc_mul = (z1[0] * z2[0] - z1[1] * z2[1], z1[0] * z2[1] + z1[1] * z2[0])
        zc_exp = (math.exp(z1[0]) * math.cos(z1[1]), math.exp(z1[0]) * math.sin(z1[1]))
        vcross = (
            va[1] * vb[2] - va[2] * vb[1],
            va[2] * vb[0] - va[0] * vb[2],
            va[0] * vb[1] - va[1] * vb[0],
        )
        vdot = sum(a * b for a, b in zip(va, vb))
        qw, qx, qy, qz = gsk.euler_zyx_to_quat(roll, pitch, yaw)
        rt = gsk.quat_to_rot_transpose(qw, qx, qy, qz)
        rt_t = [[rt[r][c] for r in range(3)] for c in range(3)]
        rt_vp = [sum(rt[r][c] * vp[c] for c in range(3)) for r in range(3)]
        in2 = jpair(
            jpair(jpair(*z1), jpair(*z2)),
            jpair(
                jpair(jpair(j_v3(va), j_v3(vb)), j_v3(vp)),
                jpair(jpair(qw, qx), jpair(qy, qz)),
            ),
        )
        out2 = jpair(
            jpair(jpair(*zc_mul), jpair(*zc_exp)),
            jpair(
                jpair(j_v3(vcross), vdot),
                jpair(j_m3(rt_t), j_v3(rt_vp)),
            ),
        )
        std2_tests.append({"in": [in2], "out": out2})

    # 3. std3_stencil_nbr6: 3x3x3 periodic 7-point Laplacian
    nx, ny, nz = 3, 3, 3
    grid = []
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                grid.append(float(ix * 1.5 - iy * 0.75 + iz * iz * 0.5))
    lap = []
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                def g_per(x, y, z):
                    return grid[((x % nx) * ny + (y % ny)) * nz + (z % nz)]
                c = g_per(ix, iy, iz)
                s6 = (
                    g_per(ix - 1, iy, iz) + g_per(ix + 1, iy, iz)
                    + g_per(ix, iy - 1, iz) + g_per(ix, iy + 1, iz)
                    + g_per(ix, iy, iz - 1) + g_per(ix, iy, iz + 1)
                )
                lap.append(s6 - 6.0 * c)

    # 4. std4_pegasus_root: multiple bracketed cubic roots x^3 - 2*x - c = 0
    std4_cases = [
        (1.0, 3.0, 5.0),   # Wallis root 2.0945514815423265
        (1.0, 2.0, 0.0),   # sqrt(2) = 1.4142135623730951
        (2.0, 4.0, 20.0),  # ~2.94885...
    ]
    std4_tests = []
    for a0, b0, c in std4_cases:
        fa0 = a0 ** 3 - 2.0 * a0 - c
        fb0 = b0 ** 3 - 2.0 * b0 - c
        in4 = jpair(jpair(a0, fa0), jpair(jpair(b0, fb0), c))
        out4 = cubic_root(c, a0, b0)
        std4_tests.append({"in": [in4], "out": out4})

    # 5. std5_waves_stokes: original (kh=2.64) + shallow (kh=0.001), intermediate (kh=1.0), deep (kh=10.0)
    std5_cases = [
        # (sig, nu, h_len, cos_psi, amp, wk, z_pt, depth)
        (0.6, 0.25, 0.8, 0.6, 0.08, 2.2, -0.12, 1.2),     # original kh = 2.64
        (0.1, 0.50, 0.1, 0.8, 0.02, 0.001, -0.25, 1.0),   # shallow kh = 0.001 (tests waveChPr fix!)
        (0.4, 0.36, 1.5, -0.5, 0.05, 1.0, -0.35, 1.0),    # intermediate kh = 1.0 (large beta hollowTransfer)
        (1.2, 0.81, 0.2, 0.3, 0.04, 10.0, -0.25, 1.0),    # deep kh = 10.0
    ]
    std5_tests = []
    for sig, nu, h_len, cos_psi, amp, wk, z_pt, depth in std5_cases:
        kap = nu + sig * sig
        kx = math.sqrt(nu) * math.sqrt(kap)
        ky = sig * math.sqrt(kap)
        lam_w = math.sqrt(kap) / math.sqrt(nu)
        h_tr = _hollow_transfer(kx, h_len)
        eta = amp * cos_psi + 0.5 * wk * (amp * amp) * (2.0 * cos_psi * cos_psi - 1.0)
        ch_pr = wave_ch_pr_exact(z_pt, eta, wk, depth)
        hyp_vel = wave_hyp_vel_py(z_pt, eta, wk, depth)
        in5 = jpair(
            jpair(sig, jpair(nu, h_len)),
            jpair(
                jpair(cos_psi, jpair(amp, wk)),
                jpair(jpair(z_pt, eta), jpair(wk, depth)),
            ),
        )
        out5 = jpair(
            jpair(jpair(jpair(kx, ky), jpair(lam_w, kap)), jpair(h_tr[0], h_tr[1])),
            jpair(eta, jpair(ch_pr, jpair(hyp_vel[0], hyp_vel[1]))),
        )
        std5_tests.append({"in": [in5], "out": out5})

    # 7. std7_turbulence_sgs (@grad): pure shear, 3D strain, uniform flow (0), 2D strain, 2D solid-body rotation
    nu_tilde, nu_0 = 4.0e-3, 1.0e-3
    chi = nu_tilde / nu_0
    fv1 = (chi ** 3) / (chi ** 3 + 357.911)
    nu_t = nu_tilde * fv1
    g_rows = ((0.3, -0.2, 0.1), (0.4, -0.1, 0.25), (-0.15, 0.35, -0.2))
    s2 = (
        2.0 * (g_rows[0][0] ** 2 + g_rows[1][1] ** 2 + g_rows[2][2] ** 2)
        + (g_rows[1][0] + g_rows[0][1]) ** 2
        + (g_rows[2][0] + g_rows[0][2]) ** 2
        + (g_rows[2][1] + g_rows[1][2]) ** 2
    )
    pure_shear = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (2.5, 0.0, 0.0))
    uniform_flow = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    flow_2d = ((0.3, -0.2, 0.0), (0.4, -0.3, 0.0), (0.0, 0.0, 0.0))
    rot_2d = ((0.0, -1.5, 0.0), (1.5, 0.0, 0.0), (0.0, 0.0, 0.0))

    std7_cases = [
        (pure_shear, (0.07225, 0.0)),
        (g_rows, (0.07225, 0.106)),
        (uniform_flow, (0.07225, 0.106)),
        (flow_2d, (0.07225, 0.106)),
        (rot_2d, (0.07225, 0.106)),
    ]
    std7_tests = []
    for grad_m, cw in std7_cases:
        sgs_res = vreman_wale_sgs_py(grad_m, cw)
        in7 = jpair(
            jpair(nu_tilde, nu_0),
            jpair(j_m3(g_rows), jpair(j_m3(grad_m), jpair(cw[0], cw[1]))),
        )
        out7 = jpair(nu_t, jpair(s2, jpair(jpair(sgs_res[0][0], sgs_res[0][1]), sgs_res[1])))
        std7_tests.append({"in": [in7], "out": out7})

    # 8. std8_vof_lbm (@grad): positive CICSAM, negative CICSAM, Van Leer blend
    std8_cases = [
        (0.65, (0.95, 0.72, 0.22, 0.02), (0.18, 0.20, 0.12, 1.0), (-0.04, 0.35, 0.50), (1.04, (0.08, -0.03, 0.05))),
        (0.30, (0.05, 0.25, 0.78, 0.96), (0.22, 0.19, -0.09, 1.0), (0.03, 0.45, 0.40), (0.98, (-0.06, 0.04, -0.02))),
        (0.50, (0.85, 0.60, 0.30, 0.10), (0.12, 0.15, 0.08, 0.0), (-0.02, 0.30, 0.60), (1.02, (0.05, 0.07, -0.04))),
    ]
    std8_tests = []
    for alpha, (a_ll, a_l, a_r, a_rr), (gsq_l, gsq_r, phi_lam, w_cic), (div_upw, p_in, p_out), (rho_lbm, u_lbm) in std8_cases:
        mu_v = gif.mu_of(alpha)
        rho_v = gif.rho_of(alpha)
        f_upw, a_anti = cicsam_face_flux_py(a_ll, a_l, a_r, a_rr, gsq_l, gsq_r, phi_lam, w_cic)
        rp, rm = zalesak_r_lims_py(alpha, div_upw, p_in, p_out)
        in8 = jpair(
            jpair(
                alpha,
                jpair(
                    jpair(
                        jpair(a_ll, jpair(a_l, jpair(a_r, a_rr))),
                        jpair(jpair(gsq_l, gsq_r), jpair(phi_lam, w_cic)),
                    ),
                    jpair(alpha, jpair(div_upw, jpair(p_in, p_out))),
                ),
            ),
            jpair(rho_lbm, j_v3(u_lbm)),
        )
        out8 = jpair(
            jpair(
                jpair(mu_v, rho_v),
                jpair(jpair(f_upw, a_anti), jpair(rp, rm)),
            ),
            jpair(rho_lbm, j_v3(u_lbm)),
        )
        std8_tests.append({"in": [in8], "out": out8})

    # 9. std9_math_edges: extreme lnPos decades [1e-25, 1e30] + all atan2Of quadrants/axes/branch-cut/origin
    std9_cases = [
        (1e-25, (0.0, 0.0)),          # clamped lnPos at 1e-20, origin atan2 = 0
        (1e-20, (0.0, -1.0)),         # lower range edge, -x branch cut (+pi)
        (1e-16, (1e-30, -1e-30)),     # 1e-16 decade, sub-threshold atan2 = 0
        (1e-12, (0.0, 1.0)),          # 1e-12 decade, +x axis
        (1e-6, (1.0, 0.0)),           # 1e-6 decade, +y axis
        (1.0, (-1.0, 0.0)),           # unit lnPos, -y axis
        (1e6, (1.0, 1.0)),            # 1e6 decade, Q1
        (1e12, (1.0, -1.0)),          # 1e12 decade, Q2
        (1e16, (-1.0, -1.0)),         # 1e16 decade, Q3
        (1e20, (-1.0, 1.0)),          # 1e20 decade, Q4
        (1e30, (1e20, -1e20)),        # 1e30 decade, large-magnitude Q2
    ]
    std9_tests = []
    for x_ln, (y_at, x_at) in std9_cases:
        ln_ref = math.log(max(x_ln, 1e-20))
        if max(abs(x_at), abs(y_at)) <= 1e-28:
            at_ref = 0.0
        else:
            at_ref = math.atan2(y_at, x_at)
        std9_tests.append({"in": [jpair(x_ln, jpair(y_at, x_at))], "out": jpair(ln_ref, at_ref)})

    # 10. std10_pegasus_bracket: bracketed (both signs, endpoint root) + unbracketed midpoint fallback
    std10_cases = [
        # (a, fa, b, fb, x_new, f_new)
        (1.0, -6.0, 3.0, 16.0, 1.5454545454545454, -4.39970 + 0.0),  # bracketed, opposite sign update
        (1.0, -6.0, 3.0, 16.0, 2.5, 5.625),                          # bracketed, same-sign Pegasus damping
        (3.0, 16.0, 1.0, -6.0, 1.8, -2.768),                         # reversed bracket, same-sign damping
        (2.0, 0.0, 3.0, 16.0, 2.0, 0.0),                             # exact endpoint root (bracketed = True)
        (2.5, 5.625, 4.0, 51.0, 3.25, 22.828125),                    # unbracketed (+, +) -> midpoint fallback
        (0.0, -5.0, 1.5, -4.625, 0.75, -6.078125),                   # unbracketed (-, -) -> midpoint fallback
    ]
    std10_tests = []
    for a, fa, b, fb, x_new, f_new in std10_cases:
        is_br = (fa * fb) <= 0.0
        if fa * fb > 0.0:
            w = 0.5
        else:
            denom = 1.0 if (fa - fb) == 0.0 else (fa - fb)
            w = fa / denom
        cand = a + (b - a) * w
        same_sign = (fb * f_new) > 0.0
        denom_d = 1.0 if (fb + f_new) == 0.0 else (fb + f_new)
        damp = fb / denom_d
        next_a = a if same_sign else b
        next_fa = (fa * damp) if same_sign else fb
        in10 = jpair(jpair(a, fa), jpair(jpair(b, fb), jpair(x_new, f_new)))
        out10 = jpair(jpair(is_br, is_br), jpair(cand, jpair(jpair(next_a, next_fa), jpair(x_new, f_new))))
        std10_tests.append({"in": [in10], "out": out10})

    # 11. std11_waves_ext (@grad): segPhasePair across mag2=1e-4 threshold + tiny/zero d,
    #     waveEtaFiniteDepth (shallow/interm/deep), waveChPr (kh=0.001/1.0/10.0), waveAlphaSmooth, waveVertProfileSmooth
    std11_cases = [
        # (pa, pb, wave_k=(kx,ky,kap), cos_psi, amp, wk_eta, z_pt, eta_in, wk_pr, depth)
        # 1) Exact branch (|d| ~ 0.6), intermediate finite-depth kh = 1.0
        ((0.1, 0.2, -0.3), (0.6, 0.5, -0.4), (0.8, 0.4, 0.9), 0.7, 0.06, 1.0, -0.35, 0.02, 1.0, 1.0),
        # 2) Just above threshold (mag2 ~ 1.25e-4), shallow kh_eta = 0.5, very shallow kh_pr = 0.001
        ((0.2, 0.1, -0.25), (0.21, 0.105, -0.255), (0.8, 0.6, 0.7), 0.85, 0.015, 0.5, -0.25, 0.0, 0.001, 1.0),
        # 3) Just below threshold (mag2 ~ 7.7e-5 -> exercises d^2/24 + d^4/1920 Taylor!), deep kh = 10.0
        ((0.2, 0.1, -0.25), (0.208, 0.104, -0.254), (0.8, 0.6, 0.7), -0.4, 0.03, 10.0, -0.20, 0.01, 10.0, 1.0),
        # 4) Right at threshold (mag2 ~ 9.99e-5 so central FD crosses mag2 = 1e-4!), kh = 1.5
        ((0.0, 0.0, -0.2), (0.009995, 0.0, -0.2), (1.0, 0.5, 0.8), 0.5, 0.05, 1.5, -0.40, -0.02, 1.5, 1.0),
        # 5) Tiny d (|d| ~ 1e-5) and shallow kh_eta = 0.8, kh_pr = 0.01
        ((0.3, -0.2, -0.15), (0.30001, -0.200005, -0.150003), (0.9, 0.4, 1.1), 0.9, 0.02, 0.8, -0.30, 0.0, 0.01, 1.0),
        # 6) Identical endpoints (d = 0) -> proves zero NaN gradient at pa == pb!
        ((0.25, -0.15, -0.3), (0.25, -0.15, -0.3), (0.8, 0.5, 1.0), 0.6, 0.04, 2.0, -0.25, 0.01, 2.0, 1.0),
    ]
    std11_tests = []
    for pa, pb, wk_v, cos_psi, amp, wk_eta, z_pt, eta_in, wk_pr, depth in std11_cases:
        sp = seg_phase_exact(pa, pb, wk_v[0], wk_v[1], wk_v[2], 1.0)
        sm = seg_phase_exact(pa, pb, wk_v[0], wk_v[1], wk_v[2], -1.0)
        eta_fd = wave_eta_finite_depth_exact(cos_psi, amp, wk_eta, depth)
        ch_pr = wave_ch_pr_exact(z_pt, eta_in, wk_pr, depth)
        a_sm = wave_alpha_smooth_py(z_pt, eta_in, 0.25)
        epm, den = wave_vert_profile_smooth_py(z_pt, eta_in, wk_pr, depth)
        vp_pair = ((epm[0] + epm[1]) / den[0], (epm[0] + epm[1]) / den[1])
        in11 = jpair(
            jpair(jpair(j_v3(pa), j_v3(pb)), j_v3(wk_v)),
            jpair(
                jpair(cos_psi, jpair(amp, wk_eta)),
                jpair(jpair(z_pt, eta_in), jpair(wk_pr, depth)),
            ),
        )
        out11 = jpair(
            jpair(jpair(*sp), jpair(*sm)),
            jpair(jpair(eta_fd, ch_pr), jpair(a_sm, jpair(*vp_pair))),
        )
        std11_tests.append({"in": [in11], "out": out11})

    # 12. std12_turbulence_vreman_ratio (@grad): uniform, pure shear, 2D flow, 3D strain
    std12_cases = [
        (uniform_flow, 0.0, 0.16),
        (pure_shear, 0.25, 0.16),
        (flow_2d, 1.5, 0.04),
        (g_rows, 3.2, 0.10),
    ]
    std12_tests = []
    for gm, ga_sq, coeff in std12_cases:
        vr = vreman_ratio_py(gm)
        eg = 1.0 / (1.0 + ga_sq * coeff)
        std12_tests.append({"in": [jpair(j_m3(gm), jpair(ga_sq, coeff))], "out": jpair(vr, eg)})

    # 13. std13_vof_flux_helpers (@grad): cicsamRhieChowFlux, zalesakEwStat, zalesakFlux, tvdLwFace
    std13_cases = [
        # positive flow
        (
            (0.95, 0.72, 0.22, 0.02, 0.18, 0.20, 0.65, 0.55, 120.0, 115.0, -0.5, -0.5, 1.0, 0.005, 0.05, 0.75),
            ((0.08, 0.03), (0.05, -0.02), (0.85, 0.70), (0.90, 0.60)),
            (0.80, 0.35, -0.25, -0.15, 0.12),
        ),
        # negative flow
        (
            (0.04, 0.24, 0.76, 0.94, 0.20, 0.16, -0.50, -0.60, 110.0, 118.0, -0.8, -0.8, 1.0, 0.005, 0.05, 0.5),
            ((-0.06, -0.025), (-0.04, 0.015), (0.75, 0.88), (0.65, 0.92)),
            (0.30, 0.75, 0.20, 0.30, -0.10),
        ),
    ]
    std13_tests = []
    for rc_t, (east, west, r_l, r_r), (q_l, q_r, dq_p, dq_n, phi) in std13_cases:
        a_ll, a_l, a_r, a_rr, gsq_l, gsq_r, vel_l, vel_r, p_l, p_r, gz_l, gz_r, open_vof, dt, dx, c_alpha = rc_t
        rc_f = cicsam_rhie_chow_flux_py(*rc_t)
        ew_div, ew_pio = zalesak_ew_stat_py(east, west)
        zf = zalesak_flux_py(east, r_l, r_r)
        tvd_f = tvd_lw_face_py(q_l, q_r, dq_p, dq_n, phi)
        in13 = jpair(
            jpair(
                jpair(jpair(a_ll, a_l), jpair(a_r, a_rr)),
                jpair(
                    jpair(jpair(gsq_l, gsq_r), jpair(vel_l, vel_r)),
                    jpair(jpair(jpair(p_l, p_r), jpair(gz_l, gz_r)), jpair(jpair(open_vof, dt), jpair(dx, c_alpha))),
                ),
            ),
            jpair(
                jpair(jpair(jpair(*east), jpair(*west)), jpair(jpair(*r_l), jpair(*r_r))),
                jpair(jpair(q_l, q_r), jpair(jpair(dq_p, dq_n), phi)),
            ),
        )
        out13 = jpair(
            jpair(*rc_f),
            jpair(jpair(jpair(ew_div, jpair(*ew_pio)), zf), tvd_f),
        )
        std13_tests.append({"in": [in13], "out": out13})

    # 14. std14_vof_mules_grid (@grad): 3x3x3 mulesEastStencil4 + mulesLimitersFromEast + mulesDivFromEast
    def idx3(x, y, z):
        return ((x % nx) * ny + (y % ny)) * nz + (z % nz)

    alphas_g = []
    vel_g = []
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                a_val = 0.50 + 0.14 * math.sin(1.1 * ix + 0.4) + 0.11 * math.cos(0.9 * iy + 0.3) - 0.13 * (iz - 1) * 0.6
                alphas_g.append(a_val)
                vel_g.append((
                    0.35 + 0.06 * ix - 0.04 * iy,
                    -0.28 + 0.05 * iy + 0.03 * iz,
                    0.22 - 0.04 * iz + 0.02 * ix,
                ))
    gsq_g = [0.0] * (nx * ny * nz)
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                gx = 0.5 * (alphas_g[idx3(ix + 1, iy, iz)] - alphas_g[idx3(ix - 1, iy, iz)])
                gy = 0.5 * (alphas_g[idx3(ix, iy + 1, iz)] - alphas_g[idx3(ix, iy - 1, iz)])
                gz = 0.5 * (alphas_g[idx3(ix, iy, iz + 1)] - alphas_g[idx3(ix, iy, iz - 1)])
                gsq_g[idx3(ix, iy, iz)] = gx * gx + gy * gy + gz * gz

    ex_g, ey_g, ez_g = [], [], []
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                i_c = idx3(ix, iy, iz)
                for axis, d, arr in [(0, (1, 0, 0), ex_g), (1, (0, 1, 0), ey_g), (2, (0, 0, 1), ez_g)]:
                    i_ll = idx3(ix - d[0], iy - d[1], iz - d[2])
                    i_r = idx3(ix + d[0], iy + d[1], iz + d[2])
                    i_rr = idx3(ix + 2 * d[0], iy + 2 * d[1], iz + 2 * d[2])
                    phi_lam = 0.1 * 0.5 * (vel_g[i_c][axis] + vel_g[i_r][axis])
                    arr.append(cicsam_face_flux_py(
                        alphas_g[i_ll], alphas_g[i_c], alphas_g[i_r], alphas_g[i_rr],
                        gsq_g[i_c], gsq_g[i_r], phi_lam, 1.0,
                    ))

    r_lims_g = []
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                i_c = idx3(ix, iy, iz)
                sx = zalesak_ew_stat_py(ex_g[i_c], ex_g[idx3(ix - 1, iy, iz)])
                sy = zalesak_ew_stat_py(ey_g[i_c], ey_g[idx3(ix, iy - 1, iz)])
                sz = zalesak_ew_stat_py(ez_g[i_c], ez_g[idx3(ix, iy, iz - 1)])
                div_u = sx[0] + sy[0] + sz[0]
                p_in = sx[1][0] + sy[1][0] + sz[1][0]
                p_out = sx[1][1] + sy[1][1] + sz[1][1]
                r_lims_g.append(zalesak_r_lims_py(alphas_g[i_c], div_u, p_in, p_out))

    fx_tot = [zalesak_flux_py(ex_g[idx3(ix, iy, iz)], r_lims_g[idx3(ix, iy, iz)], r_lims_g[idx3(ix + 1, iy, iz)])
              for ix in range(nx) for iy in range(ny) for iz in range(nz)]
    fy_tot = [zalesak_flux_py(ey_g[idx3(ix, iy, iz)], r_lims_g[idx3(ix, iy, iz)], r_lims_g[idx3(ix, iy + 1, iz)])
              for ix in range(nx) for iy in range(ny) for iz in range(nz)]
    fz_tot = [zalesak_flux_py(ez_g[idx3(ix, iy, iz)], r_lims_g[idx3(ix, iy, iz)], r_lims_g[idx3(ix, iy, iz + 1)])
              for ix in range(nx) for iy in range(ny) for iz in range(nz)]
    div_g = []
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                i_c = idx3(ix, iy, iz)
                dx_d = fx_tot[i_c] - fx_tot[idx3(ix - 1, iy, iz)]
                dy_d = fy_tot[i_c] - fy_tot[idx3(ix, iy - 1, iz)]
                dz_d = fz_tot[i_c] - fz_tot[idx3(ix, iy, iz - 1)]
                div_g.append(dx_d + dy_d + dz_d)

    dims_j = jpair(jint(nx), jpair(jint(ny), jint(nz)))

    # 15. std15_lbm_collide (@grad): neqStressLbm, reconstructCol19, omegaOf, bounceBack, lerpC19
    std15_cases = [
        (1.03, (0.06, -0.04, 0.03), (0.002, -0.0015, -0.0005), (0.001, -0.0008, 0.0006), 0.02, 0.35),
        (0.97, (-0.05, 0.02, -0.07), (-0.001, 0.0025, -0.0015), (-0.0005, 0.0012, -0.0009), 0.05, 0.50),
    ]
    std15_tests = []
    for rho, u, pi_d, pi_o, nu, t_b in std15_cases:
        feq = d3q19_eq_py(rho, u)
        f_neq = d3q19_reconstruct_py(feq, pi_d, pi_o, 0.0)
        d_out, o_out = d3q19_neq_stress_py(f_neq, feq)
        omega = 1.0 / (3.0 * nu + 0.5)
        f_col = d3q19_reconstruct_py(feq, d_out, o_out, omega)
        f_bb = d3q19_bounce_back_py(f_col)
        f_bl = [a + (b - a) * t_b for a, b in zip(f_col, f_bb)]
        m_col = d3q19_moments_py(f_col)
        m_bb = d3q19_moments_py(f_bb)
        m_bl = d3q19_moments_py(f_bl)
        in15 = jpair(jpair(rho, j_v3(u)), jpair(jpair(j_v3(pi_d), j_v3(pi_o)), jpair(nu, t_b)))
        out15 = jpair(
            jpair(j_v3(d_out), j_v3(o_out)),
            jpair(
                jpair(m_col[0], j_v3(m_col[1])),
                jpair(jpair(m_bb[0], j_v3(m_bb[1])), jpair(m_bl[0], j_v3(m_bl[1]))),
            ),
        )
        std15_tests.append({"in": [in15], "out": out15})

    # 16. std16_lbm_stream3d (@grad): 3x3x3 D3Q19 pull-streaming via streamC19Grid
    init_mom = []
    f_init_grid = []
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                r_c = 1.0 + 0.02 * ix - 0.015 * iy + 0.01 * iz
                u_c = (0.04 + 0.01 * ix, -0.03 + 0.01 * iy, 0.02 - 0.008 * iz)
                init_mom.append((r_c, u_c))
                f_init_grid.append(d3q19_eq_py(r_c, u_c))
    streamed_mom = []
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                f_cell = []
                for q, c in enumerate(D3Q19_C):
                    src = idx3(ix - c[0], iy - c[1], iz - c[2])
                    f_cell.append(f_init_grid[src][q])
                streamed_mom.append(d3q19_moments_py(f_cell))

    # 17. std17_stencil_zero_halo (@grad): Halo.Zero pullNbr6Zero + pullNbrPairZero on 3x3x3 grid
    def g_zero(arr, x, y, z):
        if 0 <= x < nx and 0 <= y < ny and 0 <= z < nz:
            return arr[(x * ny + y) * nz + z]
        return 0.0

    zero_halo_out = []
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                c = g_zero(grid, ix, iy, iz)
                xm = g_zero(grid, ix - 1, iy, iz)
                xp = g_zero(grid, ix + 1, iy, iz)
                ym = g_zero(grid, ix, iy - 1, iz)
                yp = g_zero(grid, ix, iy + 1, iz)
                zm = g_zero(grid, ix, iy, iz - 1)
                zp = g_zero(grid, ix, iy, iz + 1)
                zero_halo_out.append(jpair((xm + xp + ym + yp + zm + zp) - 6.0 * c, 0.5 * (xp - xm)))

    # 18. std18_cutcell_ops (@grad): 3x3x3 cut-cell operators from stdlib/cutcell.lay
    # Mix of BcFluid=0, BcWall=1 (bottom corner), BcAtmosphere=2 (top z=2), BcOpenOutlet=3 (x=2, z<2)
    bc_tag_g = []
    chi_g = []
    alpha_cc = []
    vel_cc = []
    p_cc = []
    z_rel_cc = []
    sponge_w_cc = []
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                if iz == 2:
                    tag = 2  # BcAtmosphere
                elif ix == 0 and iy == 0 and iz == 0:
                    tag = 1  # BcWall
                elif ix == 2 and iz < 2:
                    tag = 3  # BcOpenOutlet
                else:
                    tag = 0  # BcFluid
                bc_tag_g.append(tag)
                chi_g.append(0.15 + 0.08 * ((ix + iy) % 3) if tag == 0 else (0.0 if tag != 1 else 0.35))
                alpha_cc.append(0.85 - 0.30 * iz + 0.04 * ix - 0.03 * iy)
                vel_cc.append((0.40 + 0.05 * ix, -0.15 + 0.06 * iy, 0.12 - 0.04 * iz))
                p_cc.append(0.50 + 0.12 * ix - 0.08 * iy - 0.15 * iz)
                z_rel_cc.append(-0.25 + 0.25 * iz)
                sponge_w_cc.append(0.4 if ix == 0 else (-0.5 if ix == 2 else 0.0))

    fm_cc = [1.0 if t in (0, 3, 4) else 0.0 for t in bc_tag_g]
    nw_cc = [0.0 if t == 1 else 1.0 for t in bc_tag_g]
    p_free_cc = [1.0 if t == 0 else 0.0 for t in bc_tag_g]
    rho_cc = [gif.rho_of(a) for a in alpha_cc]

    def g_z(arr, x, y, z):
        if 0 <= x < nx and 0 <= y < ny and 0 <= z < nz:
            return arr[(x * ny + y) * nz + z]
        return 0.0

    def cut_pos_s(v):
        return 0.5 * (v + math.sqrt(v * v + 1e-12))

    def cut_neg_s(v):
        return 0.5 * (v - math.sqrt(v * v + 1e-12))

    inv_dx, inv_dx2, dt_cc, grav_z = 4.0, 16.0, 0.02, 9.81
    sigma_reg, d_pin = 1e-6, 1.0
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    cut_out = []
    # Precompute beta for cutPoissonApply/Diag
    vm_cc = [p_cc[i] * p_free_cc[i] for i in range(nx * ny * nz)]
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                i = (ix * ny + iy) * nz + iz
                fm_i, nw_i, pf_i, chi_i, a_i, r_i, z_i = (
                    fm_cc[i], nw_cc[i], p_free_cc[i], chi_g[i], alpha_cc[i], rho_cc[i], z_rel_cc[i]
                )
                u_i = vel_cc[i]
                lap_a = 0.0
                adv_a = 0.0
                div_us = 0.0
                av_sum = 0.0
                diag_sum = 0.0
                gs_x = 0.0
                for ax_idx, (dx_i, dy_i, dz_i) in enumerate(axes):
                    fm_m = g_z(fm_cc, ix - dx_i, iy - dy_i, iz - dz_i)
                    fm_p = g_z(fm_cc, ix + dx_i, iy + dy_i, iz + dz_i)
                    nw_m = g_z(nw_cc, ix - dx_i, iy - dy_i, iz - dz_i)
                    nw_p = g_z(nw_cc, ix + dx_i, iy + dy_i, iz + dz_i)
                    chi_m = g_z(chi_g, ix - dx_i, iy - dy_i, iz - dz_i)
                    chi_p = g_z(chi_g, ix + dx_i, iy + dy_i, iz + dz_i)
                    a_m = g_z(alpha_cc, ix - dx_i, iy - dy_i, iz - dz_i)
                    a_p = g_z(alpha_cc, ix + dx_i, iy + dy_i, iz + dz_i)
                    u_m = g_z([v[ax_idx] for v in vel_cc], ix - dx_i, iy - dy_i, iz - dz_i)
                    u_p = g_z([v[ax_idx] for v in vel_cc], ix + dx_i, iy + dy_i, iz + dz_i)
                    r_m = g_z(rho_cc, ix - dx_i, iy - dy_i, iz - dz_i)
                    r_p = g_z(rho_cc, ix + dx_i, iy + dy_i, iz + dz_i)
                    z_m = g_z(z_rel_cc, ix - dx_i, iy - dy_i, iz - dz_i)
                    z_p = g_z(z_rel_cc, ix + dx_i, iy + dy_i, iz + dz_i)
                    vm_m = g_z(vm_cc, ix - dx_i, iy - dy_i, iz - dz_i)
                    vm_p = g_z(vm_cc, ix + dx_i, iy + dy_i, iz + dz_i)

                    ap_m = fm_i * fm_m * (1.0 - 0.5 * (chi_i + chi_m))
                    ap_p = fm_i * fm_p * (1.0 - 0.5 * (chi_i + chi_p))
                    app_m = nw_i * nw_m * (1.0 - 0.5 * (chi_i + chi_m))
                    app_p = nw_i * nw_p * (1.0 - 0.5 * (chi_i + chi_p))
                    if ax_idx == 0:
                        gs_x = 2.0 / max(nw_i * (nw_m + nw_p), 1.0)
                    uf_m = 0.5 * (u_i[ax_idx] + u_m)
                    uf_p = 0.5 * (u_i[ax_idx] + u_p)
                    lap_a += inv_dx2 * (ap_p * (a_p - a_i) - ap_m * (a_i - a_m))
                    adv_a += inv_dx * (ap_m * cut_pos_s(uf_m) * (a_i - a_m) + ap_p * cut_neg_s(uf_p) * (a_p - a_i))

                    rm_eff = fm_m * r_m + (1.0 - fm_m) * r_i
                    rp_eff = fm_p * r_p + (1.0 - fm_p) * r_i
                    bm = app_m * 2.0 / (r_i + rm_eff)
                    bp = app_p * 2.0 / (r_i + rp_eff)
                    gz_m = 0.5 * grav_z * (z_i + z_m)
                    gz_p = 0.5 * grav_z * (z_i + z_p)
                    buoy_m = gz_m * fm_m * (r_i - r_m)
                    buoy_p = gz_p * fm_p * (r_p - r_i)

                    fl_p = app_p * (u_i[ax_idx] + 0.5 * fm_p * (u_p - u_i[ax_idx])) + (dt_cc * inv_dx) * bp * buoy_p
                    fl_m = app_m * (u_i[ax_idx] + 0.5 * fm_m * (u_m - u_i[ax_idx])) + (dt_cc * inv_dx) * bm * buoy_m
                    div_us += inv_dx * (fl_p - fl_m)
                    av_sum += inv_dx2 * (bm * (vm_cc[i] - vm_m) + bp * (vm_cc[i] - vm_p))
                    diag_sum += inv_dx2 * (bm + bp)

                rhs_i = pf_i * (-(1.0 / dt_cc) * div_us)
                av_i = pf_i * (av_sum + sigma_reg * vm_cc[i]) + (1.0 - pf_i) * (d_pin * p_cc[i])
                diag_i = pf_i * (diag_sum + sigma_reg) + (1.0 - pf_i) * d_pin
                sp_net = smooth5_py(sponge_w_cc[i]) - smooth5_py(-sponge_w_cc[i])
                cut_out.append(jpair(jpair(lap_a, adv_a), jpair(jpair(rhs_i, av_i), jpair(diag_i + gs_x, sp_net))))

    # 19. std19_rigid6dof (@grad): 6-DOF symplectic Newton-Euler rigid-body dynamics
    def _q_norm(q):
        n = math.sqrt(sum(c * c for c in q) + 1.0e-24)
        return tuple(c / n for c in q)

    def _q_mul(a, b):
        aw, ax, ay, az = a
        bw, bx, by, bz = b
        return (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        )

    def _q_rot_t(q):
        qw, qx, qy, qz = q
        return (
            (1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy + qw * qz), 2.0 * (qx * qz - qw * qy)),
            (2.0 * (qx * qy - qw * qz), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz + qw * qx)),
            (2.0 * (qx * qz + qw * qy), 2.0 * (qy * qz - qw * qx), 1.0 - 2.0 * (qx * qx + qy * qy)),
        )

    def _q_euler_zyx(q):
        qw, qx, qy, qz = q
        roll = math.atan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
        sinp = max(-0.999999, min(0.999999, 2.0 * (qw * qy - qz * qx)))
        pitch = math.atan2(sinp, math.sqrt(1.0 - sinp * sinp))
        yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        return (roll, pitch, yaw)

    def _rigid6_step_std(st, force_w, moment_w, cfg, dt_s):
        cg, quat, vel, omega, acc_eff, alpha_b_eff, limit_hits = st
        mass, ib, gravity, gamma, omega_moor, f_tare, m_tare, pos_lim, cg_ref, dof_mask = cfg
        act_t = [1.0 if ((dof_mask >> a) & 1) else 0.0 for a in range(3)]
        act_r = [1.0 if ((dof_mask >> (3 + a)) & 1) else 0.0 for a in range(3)]
        any_t = 1.0 if sum(act_t) > 0.5 else 0.0
        inv_m = any_t / (mass if any_t > 0.5 else 1.0)
        om = max(omega_moor, 0.0)
        om_rot = om if act_r[2] > 0.5 else 0.0
        k_xy = 1.25 * mass * om * om
        c_xy = 2.0 * 0.42 * 1.25 * mass * om
        k_psi = 1.25 * ib[2] * om_rot * om_rot
        c_psi = 2.0 * 0.42 * 1.25 * ib[2] * om_rot
        _, _, yaw_cur = _q_euler_zyx(quat)
        f_net = (
            force_w[0] - f_tare[0] - k_xy * (cg[0] - cg_ref[0]) - c_xy * vel[0],
            force_w[1] - f_tare[1] - k_xy * (cg[1] - cg_ref[1]) - c_xy * vel[1],
            force_w[2] - mass * gravity - f_tare[2],
        )
        m_world = (
            moment_w[0] - m_tare[0],
            moment_w[1] - m_tare[1],
            moment_w[2] - m_tare[2] - k_psi * yaw_cur - c_psi * omega[2],
        )
        cg_n, vel_n, acc_n = [], [], []
        hits_n = int(limit_hits)
        for a in range(3):
            act = act_t[a]
            a_new = act * ((1.0 - gamma) * acc_eff[a] + gamma * (f_net[a] * inv_m))
            v_raw = act * (vel[a] + dt_s * a_new)
            p_raw = cg[a] + act * (dt_s * v_raw)
            d_raw = p_raw - cg_ref[a]
            lim = pos_lim[a]
            d_clamped = max(-lim, min(lim, d_raw))
            p_new = (cg_ref[a] + d_clamped) if act > 0.5 else cg[a]
            over_hi = act > 0.5 and d_raw > lim
            over_lo = act > 0.5 and d_raw < -lim
            if over_hi or over_lo:
                hits_n += 1
            v_new = 0.0 if ((over_hi and v_raw > 0.0) or (over_lo and v_raw < 0.0)) else v_raw
            cg_n.append(p_new)
            vel_n.append(v_new)
            acc_n.append(a_new)
        rot_t = _q_rot_t(quat)
        wb_raw = [sum(rot_t[a][j] * omega[j] for j in range(3)) for a in range(3)]
        mb = [sum(rot_t[a][j] * m_world[j] for j in range(3)) for a in range(3)]
        wb = [act_r[a] * wb_raw[a] for a in range(3)]
        gyro = [
            (ib[2] - ib[1]) * wb[1] * wb[2],
            (ib[0] - ib[2]) * wb[2] * wb[0],
            (ib[1] - ib[0]) * wb[0] * wb[1],
        ]
        wb_new, ab_n = [], []
        for a in range(3):
            inv_i = act_r[a] / (ib[a] if act_r[a] > 0.5 else 1.0)
            a_new = act_r[a] * ((1.0 - gamma) * alpha_b_eff[a] + gamma * ((mb[a] - gyro[a]) * inv_i))
            wb_new.append(act_r[a] * (wb[a] + dt_s * a_new))
            ab_n.append(a_new)
        dth = [wb_new[a] * dt_s for a in range(3)]
        th2 = sum(x * x for x in dth)
        if th2 > 1.0e-16:
            th = math.sqrt(th2)
            c, s = math.cos(0.5 * th), math.sin(0.5 * th) / th
        else:
            c, s = 1.0 - 0.125 * th2, 0.5 - th2 / 48.0
        q_n = _q_norm(_q_mul(quat, (c, s * dth[0], s * dth[1], s * dth[2])))
        rot_tn = _q_rot_t(q_n)
        omega_n = tuple(sum(rot_tn[j][i] * wb_new[j] for j in range(3)) for i in range(3))
        return (tuple(cg_n), q_n, tuple(vel_n), omega_n, tuple(acc_n), tuple(ab_n), hits_n)

    def _run_std19(st0, cfg, fw, mw, kpos, krot, dt_s, n_steps):
        st = st0
        cg_ref = cfg[8]
        for _ in range(n_steps):
            disp = tuple(st[0][i] - cg_ref[i] for i in range(3))
            rpy = _q_euler_zyx(st[1])
            ftot = tuple(fw[i] - kpos[i] * disp[i] for i in range(3))
            mtot = tuple(mw[i] - krot[i] * rpy[i] for i in range(3))
            st = _rigid6_step_std(st, ftot, mtot, cfg, dt_s)
        return st

    def _j_r6_state(st):
        cg, q, vel, omega, acc, ab, hits = st
        jq = jpair(jpair(q[0], q[1]), jpair(q[2], q[3]))
        return jpair(j_v3(cg), jpair(jq, jpair(j_v3(vel), jpair(j_v3(omega), jpair(j_v3(acc), jpair(j_v3(ab), jint(hits)))))))

    def _j_r6_cfg(cfg):
        mass, ib, grav, gamma, om, ft, mt, pl, cgr, mask = cfg
        return jpair(
            mass,
            jpair(
                j_v3(ib),
                jpair(
                    grav,
                    jpair(
                        gamma,
                        jpair(
                            om,
                            jpair(j_v3(ft), jpair(j_v3(mt), jpair(j_v3(pl), jpair(j_v3(cgr), jint(mask))))),
                        ),
                    ),
                ),
            ),
        )

    # Verify symplectic zero-damping conservation over 750 steps (6 s, T=1.5 s, dt=0.008, gammaRelax=1.0)
    om_osc = 2.0 * math.pi / 1.5
    st_osc = ((0.0, 0.0, 0.05), _q_norm((math.cos(0.08), math.sin(0.08), 0.0, 0.0)), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0)
    cfg_osc = (10.0, (2.0, 4.0, 5.0), 0.0, 1.0, 0.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (0.0, 0.0, 0.0), 12)
    kpos_osc = (0.0, 0.0, 10.0 * om_osc * om_osc)
    krot_osc = (2.0 * om_osc * om_osc, 0.0, 0.0)
    st_osc_6s = _run_std19(st_osc, cfg_osc, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), kpos_osc, krot_osc, 0.008, 750)
    e0_z = 0.5 * kpos_osc[2] * 0.05 ** 2
    e1_z = 0.5 * kpos_osc[2] * st_osc_6s[0][2] ** 2 + 0.5 * 10.0 * st_osc_6s[2][2] ** 2
    assert abs(e1_z - e0_z) / e0_z < 0.02, f"Symplectic heave oscillator energy drift too large: {e1_z} vs {e0_z}"
    assert st_osc_6s[6] == 0

    std19_cases = [
        # Case 1: Full 6-DOF asymmetric body with gravity, mooring, offset cgRef & springs (smooth for @grad)
        (
            ((0.12, -0.05, 0.03), _q_norm((0.996, 0.05, -0.04, 0.06)), (0.08, -0.04, 0.02), (0.12, -0.09, 0.07), (0.01, -0.02, 0.03), (-0.01, 0.02, -0.015), 0),
            (15.0, (2.2, 4.5, 5.1), 9.81, 1.0, 0.85, (0.5, -0.2, 1.0), (0.05, -0.08, 0.03), (0.80, 0.80, 0.80), (0.10, -0.04, 0.01), 63),
            (12.0, -5.0, 145.0),
            (1.5, -2.1, 0.8),
            (4.0, 3.0, 25.0),
            (2.5, 4.0, 1.2),
            0.01,
            4,
        ),
        # Case 2: Undamped heave + roll harmonic oscillator (symplectic Euler, gammaRelax = 1.0, 12 steps)
        (st_osc, cfg_osc, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), kpos_osc, krot_osc, 0.008, 12),
        # Case 3: Runaway heave hitting posLim.z -> non-silent limitHits > 0
        (
            ((0.0, 0.0, -0.015), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, -0.40), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0),
            (10.0, (2.0, 4.0, 5.0), 9.81, 1.0, 0.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.50, 0.50, 0.02), (0.0, 0.0, 0.0), 4),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            0.02,
            4,
        ),
        # Case 4: Locked axes with zero mass & zero unused inertia -> fault-free (dofMask = 8, pure roll)
        (
            ((2.15, -1.50, 0.12), _q_norm((0.995, 0.10, 0.0, 0.0)), (0.0, 0.0, 0.0), (0.05, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0),
            (0.0, (2.5, 0.0, 0.0), 9.81, 1.0, 0.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.10, 0.10, 0.10), (0.0, 0.0, 0.0), 8),
            (100.0, -50.0, 300.0),
            (-4.2, 12.0, -8.0),
            (0.0, 0.0, 0.0),
            (18.0, 0.0, 0.0),
            0.01,
            3,
        ),
        # Case 5: Yaw-locked heave+roll+pitch (dofMask = 28) with nonzero omegaMoor and huge I_zz -> zero yaw-mooring leakage into roll/pitch
        (
            ((0.0, 0.0, 0.02), _q_norm((0.975, 0.14, -0.09, 0.15)), (0.0, 0.0, 0.05), (0.20, -0.15, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0),
            (12.0, (1.5, 4.0, 50.0), 9.81, 1.0, 1.5, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (0.0, 0.0, 0.0), 28),
            (0.0, 0.0, 117.72),
            (0.8, -1.2, 0.0),
            (0.0, 0.0, 20.0),
            (4.0, 6.0, 0.0),
            0.01,
            4,
        ),
    ]
    # Assert zero yaw-mooring leakage when yaw bit (32) is locked in Case 5:
    st5_moor = _run_std19(*std19_cases[4])
    cfg5_nomoor = std19_cases[4][1][:4] + (0.0,) + std19_cases[4][1][5:]
    st5_nomoor = _run_std19(std19_cases[4][0], cfg5_nomoor, *std19_cases[4][2:])
    assert st5_moor == st5_nomoor, f"Yaw mooring leaked into locked-yaw roll/pitch: {st5_moor} vs {st5_nomoor}"
    std19_tests = []
    for idx19, (st0_i, cfg_i, fw_i, mw_i, kp_i, kr_i, dt_i, n_i) in enumerate(std19_cases):
        st_out = _run_std19(st0_i, cfg_i, fw_i, mw_i, kp_i, kr_i, dt_i, n_i)
        if idx19 == 2:
            assert st_out[6] >= 3, f"Expected limitHits >= 3 on runaway case, got {st_out[6]}"
        if idx19 == 3:
            assert st_out[0] == (2.15, -1.50, 0.12), f"Locked CG drifted: {st_out[0]}"
            assert st_out[6] == 0
        std19_tests.append({
            "in": [_j_r6_state(st0_i), _j_r6_cfg(cfg_i), j_v3(fw_i), j_v3(mw_i), j_v3(kp_i), j_v3(kr_i), dt_i, jint(n_i)],
            "out": _j_r6_state(st_out),
        })

    # 9. std9_spalding_wall_law: Spalding (1961) law-of-the-wall across viscous sublayer, buffer, and log-law regimes
    #    (scaled with nu_mol >= 1e-4 so G4 central-FD step h = 1e-7 has (h/nu_mol)^2 <= 1e-6 truncation error)
    wall_cases = [
        # (vel, wall_normal, y_wall, nu_mol, y_plus_probe)
        ((0.02, 0.005, 0.01), (0.0, 0.0, 1.0), 0.05, 1.0e-3, 1.2),                  # viscous sublayer (y+ ~ 1.0)
        ((0.18, -0.04, 0.03), (0.1, -0.2, 0.97467943448), 0.12, 1.0e-4, 15.0),      # buffer layer (y+ ~ 15)
        ((1.85, 0.25, -0.15), (-0.15, 0.05, 0.9874208829), 0.8, 1.0e-4, 250.0),     # log-law (y+ ~ 700)
        ((0.82, -0.08, 0.06), (0.0, 0.0, 1.0), 15.0, 1.87e-4, 120.0),               # high-Re log-law (Re_y ~ 6.6e4)
    ]
    std20_tests = []
    for vel, nrm, yw, nm, ypp in wall_cases:
        ((ut, nut), (yp, up)), uinv = spalding_wall_law_py(vel, nrm, yw, nm, ypp)
        # Verify exact momentum-balance identity (nu + nu_t) * (u_tan / y) == u_tau^2
        n_len = math.sqrt(sum(c * c for c in nrm))
        nh = [c / n_len for c in nrm]
        vn = sum(v * n for v, n in zip(vel, nh))
        u_tan = math.sqrt(sum((v - vn * n) ** 2 for v, n in zip(vel, nh)))
        lhs = (nm + nut) * (u_tan / yw)
        rhs = ut * ut
        assert abs(lhs - rhs) / max(rhs, 1e-30) < 1e-13, f"Wall stress mismatch: {lhs} vs {rhs}"
        std20_tests.append({
            "in": [jpair(jpair(j_v3(vel), j_v3(nrm)), jpair(yw, jpair(nm, ypp)))],
            "out": jpair(jpair(jpair(ut, nut), jpair(yp, up)), uinv),
        })

    # 21. std21_cutcell_mg_sized: right-sized 5-level sync-free Exact-Galerkin MG (odd open + closed pure-Neumann)
    def _mg_build_l0_periodic_s(active_a, bx_a, by_a, bz_a, dex_extra, d3):
        nx, ny, nz = d3
        nyz = ny * nz
        n = nx * nyz
        cX, cY, cZ, diag = [], [], [], []
        for idx in range(n):
            ac = active_a[idx]
            if ac > 0.5:
                cx = idx // nyz
                rem = idx - cx * nyz
                cy = rem // nz
                cz = rem - cy * nz
                axm = active_a[(((cx - 1) % nx) * ny + cy) * nz + cz]
                axp = active_a[(((cx + 1) % nx) * ny + cy) * nz + cz]
                aym = active_a[(cx * ny + ((cy - 1) % ny)) * nz + cz]
                ayp = active_a[(cx * ny + ((cy + 1) % ny)) * nz + cz]
                azm = active_a[(cx * ny + cy) * nz + ((cz - 1) % nz)]
                azp = active_a[(cx * ny + cy) * nz + ((cz + 1) % nz)]
                bx, by, bz = bx_a[idx], by_a[idx], bz_a[idx]
                dEx = dex_extra[idx]
                aSgn = 1.0 if ((cx + cy + cz) % 2 == 0) else -1.0
                cxC = (bx[0] * axm, bx[1] * axp)
                cyC = (by[0] * aym, by[1] * ayp)
                czC = (bz[0] * azm, bz[1] * azp)
                dexAct = (
                    bx[0] * (1.0 - axm) + bx[1] * (1.0 - axp)
                    + by[0] * (1.0 - aym) + by[1] * (1.0 - ayp)
                    + bz[0] * (1.0 - azm) + bz[1] * (1.0 - azp) + dEx
                )
                dTot = bx[0] + bx[1] + by[0] + by[1] + bz[0] + bz[1] + dEx
                invD = (1.0 / dTot) if dTot > 1e-12 else 0.0
                cX.append(cxC); cY.append(cyC); cZ.append(czC); diag.append((invD, dexAct, aSgn))
            else:
                cX.append((0.0, 0.0)); cY.append((0.0, 0.0)); cZ.append((0.0, 0.0)); diag.append((0.0, 0.0, 0.0))
        return (d3, (cX, cY, cZ, diag))

    def _mg_coarsen_sized(lvl):
        (nx, ny, nz), (cX, cY, cZ, diag) = lvl
        nyz = ny * nz
        nx2, ny2, nz2 = (nx + 1) // 2, (ny + 1) // 2, (nz + 1) // 2
        nyz2 = ny2 * nz2
        nc2 = nx2 * nyz2
        cX2, cY2, cZ2, diag2 = [], [], [], []
        for idx in range(nc2):
            cx = idx // nyz2
            rem = idx - cx * nyz2
            cy = rem // nz2
            cz = rem - cy * nz2
            x0, y0, z0 = 2 * cx, 2 * cy, 2 * cz
            hx, hy, hz = (x0 + 1 < nx), (y0 + 1 < ny), (z0 + 1 < nz)
            i000 = (x0 * ny + y0) * nz + z0
            i001 = i000 + 1
            i010 = (x0 * ny + y0 + 1) * nz + z0
            i011 = i010 + 1
            i100 = ((x0 + 1) * ny + y0) * nz + z0
            i101 = i100 + 1
            i110 = ((x0 + 1) * ny + y0 + 1) * nz + z0
            i111 = i110 + 1
            zV = (0.0, 0.0, 0.0)
            d000 = diag[i000]
            d001 = diag[i001] if hz else zV
            d010 = diag[i010] if hy else zV
            d011 = diag[i011] if (hy and hz) else zV
            d100 = diag[i100] if hx else zV
            d101 = diag[i101] if (hx and hz) else zV
            d110 = diag[i110] if (hx and hy) else zV
            d111 = diag[i111] if (hx and hy and hz) else zV
            a = [d[2] != 0.0 for d in (d000, d001, d010, d011, d100, d101, d110, d111)]
            if any(a):
                if nx2 > 1:
                    mx = (cX[i000][0] if a[0] else 0.0) + (cX[i001][0] if a[1] else 0.0) + (cX[i010][0] if a[2] else 0.0) + (cX[i011][0] if a[3] else 0.0)
                    p00i = i100 if hx else i000
                    p10i = i110 if hx else i010
                    px = (cX[p00i][1] if (a[4] if hx else a[0]) else 0.0) + (cX[p00i + 1][1] if (a[5] if hx else a[1]) else 0.0) + (cX[p10i][1] if (a[6] if hx else a[2]) else 0.0) + (cX[p10i + 1][1] if (a[7] if hx else a[3]) else 0.0)
                    bx = (mx, px)
                else:
                    bx = (0.0, 0.0)
                if ny2 > 1:
                    my = (cY[i000][0] if a[0] else 0.0) + (cY[i001][0] if a[1] else 0.0) + (cY[i100][0] if a[4] else 0.0) + (cY[i101][0] if a[5] else 0.0)
                    p00i = i010 if hy else i000
                    p10i = i110 if hy else i100
                    py = (cY[p00i][1] if (a[2] if hy else a[0]) else 0.0) + (cY[p00i + 1][1] if (a[3] if hy else a[1]) else 0.0) + (cY[p10i][1] if (a[6] if hy else a[4]) else 0.0) + (cY[p10i + 1][1] if (a[7] if hy else a[5]) else 0.0)
                    by = (my, py)
                else:
                    by = (0.0, 0.0)
                if nz2 > 1:
                    mz = (cZ[i000][0] if a[0] else 0.0) + (cZ[i010][0] if a[2] else 0.0) + (cZ[i100][0] if a[4] else 0.0) + (cZ[i110][0] if a[6] else 0.0)
                    dzH = 1 if hz else 0
                    pz = (cZ[i000 + dzH][1] if (a[1] if hz else a[0]) else 0.0) + (cZ[i010 + dzH][1] if (a[3] if hz else a[2]) else 0.0) + (cZ[i100 + dzH][1] if (a[5] if hz else a[4]) else 0.0) + (cZ[i110 + dzH][1] if (a[7] if hz else a[6]) else 0.0)
                    bz = (mz, pz)
                else:
                    bz = (0.0, 0.0)
                dexC = d000[1] + d001[1] + d010[1] + d011[1] + d100[1] + d101[1] + d110[1] + d111[1]
                diagC = bx[0] + bx[1] + by[0] + by[1] + bz[0] + bz[1] + dexC
                invDC = (1.0 / diagC) if diagC > 1e-12 else 0.0
                aSgnC = 1.0 if ((cx + cy + cz) % 2 == 0) else -1.0
                cX2.append(bx); cY2.append(by); cZ2.append(bz); diag2.append((invDC, dexC, aSgnC))
            else:
                cX2.append((0.0, 0.0)); cY2.append((0.0, 0.0)); cZ2.append((0.0, 0.0)); diag2.append((0.0, 0.0, 0.0))
        return ((nx2, ny2, nz2), (cX2, cY2, cZ2, diag2))

    def _mg_rb_half(lvl, z, r, parity, omega=1.0):
        (nx, ny, nz), (cX, cY, cZ, diag) = lvl
        out = [0.0] * (nx * ny * nz)
        for cx in range(nx):
            for cy in range(ny):
                for cz in range(nz):
                    idx = (cx * ny + cy) * nz + cz
                    di = diag[idx]
                    aSgn = di[2]
                    is_t = (aSgn > 0.5) if (parity == 0) else (aSgn < -0.5)
                    if is_t:
                        xm = z[(((cx - 1) % nx) * ny + cy) * nz + cz]
                        xp = z[(((cx + 1) % nx) * ny + cy) * nz + cz]
                        ym = z[(cx * ny + ((cy - 1) % ny)) * nz + cz]
                        yp = z[(cx * ny + ((cy + 1) % ny)) * nz + cz]
                        zm = z[(cx * ny + cy) * nz + ((cz - 1) % nz)]
                        zp = z[(cx * ny + cy) * nz + ((cz + 1) % nz)]
                        bx, by, bz = cX[idx], cY[idx], cZ[idx]
                        off = bx[0] * xm + bx[1] * xp + by[0] * ym + by[1] * yp + bz[0] * zm + bz[1] * zp
                        zGs = (r[idx] + off) * di[0]
                        out[idx] = (z[idx] + omega * (zGs - z[idx])) if di[0] > 0.0 else 0.0
                    elif aSgn != 0.0:
                        out[idx] = z[idx]
                    else:
                        out[idx] = 0.0
        return out

    def _mg_init_rb(lvl, r):
        (nx, ny, nz), _ = lvl
        z0 = [0.0] * (nx * ny * nz)
        zr = _mg_rb_half(lvl, z0, r, 0, 1.0)
        return _mg_rb_half(lvl, zr, r, 1, 1.0)

    def _mg_res_restrict(lvl, r, z):
        (nx, ny, nz), (cX, cY, cZ, diag) = lvl
        res_f = [0.0] * (nx * ny * nz)
        for cx in range(nx):
            for cy in range(ny):
                for cz in range(nz):
                    idx = (cx * ny + cy) * nz + cz
                    di = diag[idx]
                    if di[2] != 0.0:
                        zc = z[idx]
                        bx, by, bz = cX[idx], cY[idx], cZ[idx]
                        xm = z[(((cx - 1) % nx) * ny + cy) * nz + cz]
                        xp = z[(((cx + 1) % nx) * ny + cy) * nz + cz]
                        ym = z[(cx * ny + ((cy - 1) % ny)) * nz + cz]
                        yp = z[(cx * ny + ((cy + 1) % ny)) * nz + cz]
                        zm = z[(cx * ny + cy) * nz + ((cz - 1) % nz)]
                        zp = z[(cx * ny + cy) * nz + ((cz + 1) % nz)]
                        az = di[1] * zc + bx[0] * (zc - xm) + bx[1] * (zc - xp) + by[0] * (zc - ym) + by[1] * (zc - yp) + bz[0] * (zc - zm) + bz[1] * (zc - zp)
                        res_f[idx] = r[idx] - az
        nx2, ny2, nz2 = (nx + 1) // 2, (ny + 1) // 2, (nz + 1) // 2
        rc = [0.0] * (nx2 * ny2 * nz2)
        for cx in range(nx2):
            for cy in range(ny2):
                for cz in range(nz2):
                    s = 0.0
                    for dx_i in (0, 1):
                        if 2 * cx + dx_i < nx:
                            for dy_i in (0, 1):
                                if 2 * cy + dy_i < ny:
                                    for dz_i in (0, 1):
                                        if 2 * cz + dz_i < nz:
                                            s += res_f[((2 * cx + dx_i) * ny + (2 * cy + dy_i)) * nz + (2 * cz + dz_i)]
                    rc[(cx * ny2 + cy) * nz2 + cz] = s
        return rc, res_f

    def _mg_prolong_black(lvl, z, ec, r):
        (nx, ny, nz), (_, _, _, diag) = lvl
        ny2, nz2 = (ny + 1) // 2, (nz + 1) // 2
        zp = [0.0] * (nx * ny * nz)
        for cx in range(nx):
            for cy in range(ny):
                for cz in range(nz):
                    idx = (cx * ny + cy) * nz + cz
                    if diag[idx][2] != 0.0:
                        zp[idx] = z[idx] + ec[((cx // 2) * ny2 + (cy // 2)) * nz2 + (cz // 2)]
        return _mg_rb_half(lvl, zp, r, 1, 1.0)

    def _mg_solve_5s(active_a, bx_a, by_a, bz_a, dex_extra, b0, p0, d3):
        l0 = _mg_build_l0_periodic_s(active_a, bx_a, by_a, bz_a, dex_extra, d3)
        l1 = _mg_coarsen_sized(l0)
        l2 = _mg_coarsen_sized(l1)
        l3 = _mg_coarsen_sized(l2)
        l4 = _mg_coarsen_sized(l3)

        def coarse14(r1):
            if l1[0][0] * l1[0][1] * l1[0][2] <= 1:
                return _mg_init_rb(l1, r1)
            z1a = _mg_init_rb(l1, r1)
            r2, _ = _mg_res_restrict(l1, r1, z1a)
            if l2[0][0] * l2[0][1] * l2[0][2] <= 1:
                e2 = _mg_init_rb(l2, r2)
            else:
                z2a = _mg_init_rb(l2, r2)
                r3, _ = _mg_res_restrict(l2, r2, z2a)
                if l3[0][0] * l3[0][1] * l3[0][2] <= 1:
                    e3 = _mg_init_rb(l3, r3)
                else:
                    z3a = _mg_init_rb(l3, r3)
                    r4, _ = _mg_res_restrict(l3, r3, z3a)
                    if l4[0][0] * l4[0][1] * l4[0][2] <= 1:
                        e4 = _mg_init_rb(l4, r4)
                    else:
                        e4 = _mg_init_rb(l4, r4)
                        for _ in range(5):
                            e4 = _mg_rb_half(l4, _mg_rb_half(l4, e4, r4, 0, 1.45), r4, 1, 1.45)
                        for _ in range(5):
                            e4 = _mg_rb_half(l4, _mg_rb_half(l4, e4, r4, 1, 1.45), r4, 0, 1.45)
                    e3 = _mg_rb_half(l3, _mg_prolong_black(l3, z3a, e4, r3), r3, 0, 1.0)
                e2 = _mg_rb_half(l2, _mg_prolong_black(l2, z2a, e3, r2), r2, 0, 1.0)
            e1b = _mg_rb_half(l1, _mg_prolong_black(l1, z1a, e2, r1), r1, 0, 1.0)
            return _mg_rb_half(l1, _mg_rb_half(l1, e1b, r1, 1, 1.0), r1, 0, 1.0)

        p = list(p0)
        _, res0 = _mg_res_restrict(l0, b0, p)
        for _ in range(3):
            p0a = _mg_rb_half(l0, _mg_rb_half(l0, p, b0, 0, 1.0), b0, 1, 1.0)
            r1, _ = _mg_res_restrict(l0, b0, p0a)
            e1 = coarse14(r1)
            p0b = _mg_rb_half(l0, _mg_prolong_black(l0, p0a, e1, b0), b0, 0, 1.0)
            p = _mg_rb_half(l0, _mg_rb_half(l0, p0b, b0, 1, 1.0), b0, 0, 1.0)
        _, res_end = _mg_res_restrict(l0, b0, p)
        norm0 = math.sqrt(sum(v * v for v in res0))
        norm1 = math.sqrt(sum(v * v for v in res_end))
        assert norm1 < 2e-3 * max(norm0, 1e-12), f"Expected >500x residual reduction in 3 V-cycles: {norm0} -> {norm1}"
        return p, [l1[0], l2[0], l3[0], l4[0]]

    def _build_mg21_case(d3, closed_neumann):
        nx, ny, nz = d3
        n = nx * ny * nz
        # Build 833:1 two-phase density + cut-cell obstacle + optional sponge/atmosphere
        alphas = [1.0 if (idx % nz) < (nz // 2) else 0.0 for idx in range(n)]
        active_a = []
        for ix in range(nx):
            for iy in range(ny):
                for iz in range(nz):
                    is_obs = (ix == nx // 2 and iy == ny // 2 and iz == 0)
                    is_atm = (not closed_neumann) and (iz == nz - 1)
                    active_a.append(0.0 if (is_obs or is_atm) else 1.0)
        # Symmetric positive face mobilities
        ap_x = [0.35 + 0.65 * (((i * 7 + 3) % 11) / 10.0) for i in range(n)]
        ap_y = [0.40 + 0.60 * (((i * 5 + 1) % 9) / 8.0) for i in range(n)]
        ap_z = [0.45 + 0.55 * (((i * 3 + 2) % 7) / 6.0) for i in range(n)]
        bx_a, by_a, bz_a, dex_a, b0_a, p0_a = [], [], [], [], [], []
        for ix in range(nx):
            for iy in range(ny):
                for iz in range(nz):
                    idx = (ix * ny + iy) * nz + iz
                    rc = gif.rho_of(alphas[idx])
                    ixm = (((ix - 1) % nx) * ny + iy) * nz + iz
                    ixp = (((ix + 1) % nx) * ny + iy) * nz + iz
                    iym = (ix * ny + ((iy - 1) % ny)) * nz + iz
                    iyp = (ix * ny + ((iy + 1) % ny)) * nz + iz
                    izm = (ix * ny + iy) * nz + ((iz - 1) % nz)
                    izp = (ix * ny + iy) * nz + ((iz + 1) % nz)
                    bx_a.append((2.0 / (rc + gif.rho_of(alphas[ixm])) * ap_x[ixm], 2.0 / (rc + gif.rho_of(alphas[ixp])) * ap_x[idx]))
                    by_a.append((2.0 / (rc + gif.rho_of(alphas[iym])) * ap_y[iym], 2.0 / (rc + gif.rho_of(alphas[iyp])) * ap_y[idx]))
                    bz_a.append((2.0 / (rc + gif.rho_of(alphas[izm])) * ap_z[izm], 2.0 / (rc + gif.rho_of(alphas[izp])) * ap_z[idx]))
                    dex_a.append(0.0 if closed_neumann else (0.02 if ix == 0 else 0.0))
                    b0_a.append(active_a[idx] * math.sin(0.7 * idx + 0.3))
                    p0_a.append(active_a[idx] * 0.1 * math.cos(0.5 * idx))
        if closed_neumann:
            n_act = sum(active_a)
            m_b = sum(b0_a) / n_act
            b0_a = [(b0_a[i] - m_b) * active_a[i] for i in range(n)]
        p_out, cdims = _mg_solve_5s(active_a, bx_a, by_a, bz_a, dex_a, b0_a, p0_a, d3)
        shapes = [[jint(0)] * (cd[0] * cd[1] * cd[2]) for cd in cdims]
        return {
            "in": [
                active_a,
                [jpair(*c) for c in bx_a],
                [jpair(*c) for c in by_a],
                [jpair(*c) for c in bz_a],
                dex_a,
                b0_a,
                p0_a,
                jpair(jint(nx), jpair(jint(ny), jint(nz))),
                *shapes,
            ],
            "out": p_out,
        }

    std21_tests = [
        _build_mg21_case((5, 3, 4), closed_neumann=False),  # Odd dims + 833:1 density + cut-cell + sponge/atm
        _build_mg21_case((4, 4, 4), closed_neumann=True),   # Closed pure-Neumann 1x1x1 nullspace safety
    ]

    # 22. std22_kw_sst (@grad): Menter (2003) k-omega SST + Larsen-Fuhrman (2018) wave limiter + Egorov FS damping
    def _sst_tanh_pos_py(x):
        xc = max(0.0, min(12.0, x))
        em = math.exp(-2.0 * xc)
        return (1.0 - em) / (1.0 + em)

    def _eval_std22_py(kw_in, y_wall, nu_mol, grad_u, grad_a_sq, gkw, lap_k, lap_w, adv_k, adv_w, u_tau, nu_tw, has_wall, dx, dt, nu_cap, lam2, fs_damp):
        beta_star, sqrt_bs, a1, kappa = 0.09, 0.3, 0.31, 0.41
        sk1, sk2, sw1, sw2 = 0.85, 1.0, 0.5, 0.856
        b1, b2, g1, g2 = 0.075, 0.0828, 5.0 / 9.0, 0.44

        def _f12(k, w):
            y = max(y_wall, 1e-6)
            y2 = y * y
            kp = max(k, 1e-12)
            wp = max(w, 1e-6)
            np_ = max(nu_mol, 1e-12)
            sk = math.sqrt(kp)
            cd = max(2.0 * sw2 * gkw / wp, 1e-10)
            tv = 500.0 * np_ / (y2 * wp)
            arg1 = min(min(max(sk / (beta_star * wp * y), tv), 4.0 * sw2 * kp / (cd * y2)), 10.0)
            a1sq = arg1 * arg1
            f1 = _sst_tanh_pos_py(a1sq * a1sq)
            arg2 = min(max(2.0 * sk / (beta_star * wp * y), tv), 10.0)
            f2 = _sst_tanh_pos_py(arg2 * arg2)
            return f1, f2

        def _ev(k, w, s2, om2, f2):
            kp = max(k, 0.0)
            wp = max(w, 1e-6)
            sm = math.sqrt(s2 + 1e-12)
            if lam2 > 0.0:
                pr = min(s2 / (om2 + 1e-10 * s2 + 1e-12), 1e6)
                wlf = (lam2 * (b2 / (beta_star * g2))) * pr * wp
            else:
                wlf = 0.0
            weff = max(wp, wlf)
            denom = max(max(a1 * weff, sm * f2), 1e-12)
            return (a1 * kp) / denom, weff

        r0, r1, r2 = grad_u
        s2 = 2.0 * (r0[0] ** 2 + r1[1] ** 2 + r2[2] ** 2) + (r1[0] + r0[1]) ** 2 + (r2[0] + r0[2]) ** 2 + (r2[1] + r1[2]) ** 2
        om2 = (r1[0] - r0[1]) ** 2 + (r2[0] - r0[2]) ** 2 + (r2[1] - r1[2]) ** 2
        sm = math.sqrt(s2 + 1e-12)

        f1_in, f2_in = _f12(kw_in[0], kw_in[1])
        k_min, w_min, w_max = 1e-8, 1e-3, 1e6
        k_cur = max(kw_in[0], k_min)
        w_cur = max(w_min, min(w_max, kw_in[1]))
        f1, f2 = _f12(k_cur, w_cur)
        sk = sk2 + f1 * (sk1 - sk2)
        sw = sw2 + f1 * (sw1 - sw2)
        beta = b2 + f1 * (b1 - b2)
        gamma = g2 + f1 * (g1 - g2)
        nut_cur, weff = _ev(k_cur, w_cur, s2, om2, f2)
        nut_cur = min(nut_cur, nu_cap)

        dx2 = dx * dx
        a_int = max(0.0, min(1.0, max(fs_damp, 0.0) * grad_a_sq * dx2)) ** 2
        w_tgt = min(600.0 * max(nu_mol, 1e-12) / (b1 * max(dx2, 1e-12)), 1e4)
        s_fs_w = a_int * beta * w_tgt * w_tgt
        w_dest_ref = max(w_cur, a_int * w_tgt)

        pk = min(nut_cur * s2, 10.0 * beta_star * k_cur * w_cur)
        pw = gamma * min(s2, 10.0 * beta_star * w_cur * max(weff, sm * f2 / a1))
        cd_term = (2.0 * (1.0 - f1) * sw2 * gkw) / w_cur
        cd_pos, cd_neg = max(cd_term, 0.0), max(-cd_term, 0.0)
        nd_k = min(nu_mol + sk * nut_cur, nu_cap)
        nd_w = min(nu_mol + sw * nut_cur, nu_cap)
        k_free = max(k_min, min(100.0, max(k_cur + dt * (pk + nd_k * lap_k - adv_k), k_min) / (1.0 + dt * beta_star * w_cur)))
        w_free = max(w_min, min(w_max, max(w_cur + dt * (pw + cd_pos + nd_w * lap_w - adv_w + s_fs_w), w_min) / (1.0 + dt * (beta * w_dest_ref + cd_neg / w_cur))))
        y = max(y_wall, 1e-6)
        np_ = max(nu_mol, 1e-12)
        if has_wall > 0.5:
            ut = max(u_tau, 0.0)
            w_vis = 6.0 * np_ / (b1 * y * y)
            w_log = ut / (sqrt_bs * kappa * y)
            w_wall = math.hypot(w_vis, w_log)
            f_log = (w_log / max(w_wall, 1e-12)) ** 2
            k_wall = (ut * ut / sqrt_bs) * f_log
            k_new = max(k_min, min(100.0, k_free * (1.0 - f_log) + k_wall))
            w_new = max(w_min, min(w_max, w_wall))
        else:
            k_new, w_new = k_free, w_free
        arg2_new = min(max(2.0 * math.sqrt(max(k_new, 1e-12)) / (beta_star * max(w_new, 1e-6) * y), 500.0 * np_ / (y * y * max(w_new, 1e-6))), 10.0)
        f2_new = _sst_tanh_pos_py(arg2_new * arg2_new)
        nut_sst, _ = _ev(k_new, w_new, s2, om2, f2_new)
        nut_raw = max(nut_sst, nu_tw) if has_wall > 0.5 else nut_sst
        nut_out = max(0.0, min(nu_cap, nut_raw))
        return (f1_in, f2_in), ((k_new, w_new), nut_out)

    std22_cases = [
        # 1. Inner boundary-layer simple shear (F1 -> 1, shear p0/pOmega = 1 => Larsen-Fuhrman inactive)
        ((0.025, 180.0), 0.008, 1e-6, ((0.0, 45.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)), 0.0, 1.5, 0.02, -10.0, 0.001, 0.5, 0.0, 0.0, 0.0, 0.02, 0.002, 0.015, 0.05, 0.5),
        # 2. Outer wake / free shear (F1 -> 0, negative cross-diffusion stays positive)
        ((0.04, 25.0), 0.50, 1e-6, ((1.5, 8.0, -0.5), (0.5, -1.0, 1.2), (0.3, -0.4, -0.5)), 0.0, -3.0, -0.05, -2.0, 0.002, -0.1, 0.0, 0.0, 0.0, 0.04, 0.004, 0.03, 0.05, 0.5),
        # 3. Irrotational gravity wave at free surface (pOmega = 0, s2 > 0 => Larsen-Fuhrman + Egorov kill nuT!)
        ((0.01, 50.0), 0.40, 1e-6, ((2.0, 0.0, 1.5), (0.0, 0.0, 0.0), (1.5, 0.0, -2.0)), 80.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.05, 0.005, 0.04, 0.05, 4.0),
        # 4. Wall-adjacent cell with automatic wall-function blending (omega_wall = sqrt(omega_vis^2 + omega_log^2))
        ((0.005, 100.0), 0.005, 1e-6, ((0.0, 60.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.12, 3.5e-4, 1.0, 0.01, 0.001, 0.008, 0.05, 0.5),
    ]
    std22_tests = []
    for idx22, c22 in enumerate(std22_cases):
        (kw_in, y_w, nu_m, gu, ga2, gkw, lk, lw, ak, aw, ut, ntw, hw, dx_i, dt_i, ncap, l2, fsd) = c22
        f12_o, (kw_o, nut_o) = _eval_std22_py(*c22)
        if idx22 == 0:
            assert f12_o[0] > 0.90, f"Expected inner BL F1 > 0.90, got {f12_o}"
        if idx22 == 2:
            assert nut_o < 1e-7, f"Expected Larsen-Fuhrman + Egorov to suppress wave nuT < 1e-7, got {nut_o}"
        if idx22 == 3:
            assert kw_o[0] > 0.04 and kw_o[1] > 150.0, f"Unexpected auto-wall k/omega: {kw_o}"
        in_j = jpair(
            jpair(jpair(*kw_in), jpair(y_w, nu_m)),
            jpair(
                jpair(j_m3(gu), jpair(ga2, gkw)),
                jpair(
                    jpair(jpair(lk, lw), jpair(ak, aw)),
                    jpair(jpair(ut, ntw), jpair(jpair(hw, dx_i), jpair(dt_i, jpair(ncap, jpair(l2, fsd))))),
                ),
            ),
        )
        out_j = jpair(jpair(*f12_o), jpair(jpair(*kw_o), nut_o))
        std22_tests.append({"in": [in_j], "out": out_j})

    # 23. std23_plic_vof: 3D MYC-PLIC + dilatation-cancelled Weymouth-Yue + consistent mass-momentum transport
    import plic_vof_oracle as pvo

    def _build_plic23_case(d3, uniform_vel, add_div):
        nx, ny, nz = d3
        n = nx * ny * nz
        # Build discrete solenoidal face Courant flux from periodic edge streamfunctions
        ez = [[[0.08 * math.sin(0.9 * ix + 1.3 * iy + 0.5 * iz) for iz in range(nz)] for iy in range(ny)] for ix in range(nx)]
        ey = [[[0.07 * math.cos(0.7 * ix - 1.1 * iy + 1.4 * iz) for iz in range(nz)] for iy in range(ny)] for ix in range(nx)]
        alphas, vels, vfs, op_x, op_y, op_z = [], [], [], [], [], []
        for ix in range(nx):
            ixp = (ix + 1) % nx
            for iy in range(ny):
                iyp = (iy + 1) % ny
                for iz in range(nz):
                    izp = (iz + 1) % nz
                    r = math.sqrt((ix - 1.5) ** 2 + (iy - 1.4) ** 2 + (iz - 1.6) ** 2)
                    a = pvo.clamp01(1.15 - 0.52 * r)
                    vf = 0.65 if (ix == 0 and iy == 0 and iz == 0) else 1.0
                    px = (ez[ixp][iyp][iz] - ez[ixp][iy][iz]) - (ey[ixp][iy][izp] - ey[ixp][iy][iz])
                    py = -(ez[ixp][iyp][iz] - ez[ix][iyp][iz])
                    pz = +(ey[ixp][iy][izp] - ey[ix][iy][izp])
                    if add_div:
                        # Non-solenoidal perturbation + closed solid face on ix == nx - 1
                        px = 0.0 if ix == nx - 1 else px + 0.015 * math.sin(ix + iy + iz)
                        ox = 0.0 if ix == nx - 1 else 1.0
                    else:
                        ox = 1.0
                    oy, oz = 1.0, 1.0
                    if uniform_vel:
                        v = (1.5, -0.7, 0.4)
                    else:
                        v = (
                            1.2 + 0.4 * math.sin(0.8 * ix + 0.5 * iz),
                            -0.6 + 0.3 * math.cos(0.9 * iy - 0.4 * ix),
                            0.3 + 0.5 * math.sin(0.7 * iz + 0.6 * iy),
                        )
                    alphas.append(a)
                    vels.append(v)
                    vfs.append(vf)
                    op_x.append((ox, px))
                    op_y.append((oy, py))
                    op_z.append((oz, pz))
        u_cap = 10.0
        a_out, v_out = pvo.plic_mom_wy_step_volfrac_xyz(
            alphas, vels, vfs, op_x, op_y, op_z, d3, u_cap, cancel_dil3=True, f32=False,
        )
        if uniform_vel:
            max_dv = max(
                abs(v_out[i][k] - vels[i][k])
                for i in range(n) for k in range(3)
            )
            assert max_dv < 1e-13, f"Freestream velocity not preserved: {max_dv}"
        m0 = sum(vfs[i] * alphas[i] for i in range(n))
        m1 = sum(vfs[i] * a_out[i] for i in range(n))
        if not add_div:
            assert abs(m1 - m0) < 1e-13, f"PLIC solenoidal mass drift: {m0} -> {m1}"
            p0 = [sum(vfs[i] * pvo.rho_of(alphas[i]) * vels[i][c] for i in range(n)) for c in range(3)]
            p1 = [sum(vfs[i] * pvo.rho_of(a_out[i]) * v_out[i][c] for i in range(n)) for c in range(3)]
            mom_rel = max(abs(p1[c] - p0[c]) / max(abs(p0[c]), 1.0) for c in range(3))
            assert mom_rel < 1e-13, f"PLIC 3D relative momentum drift: {mom_rel}"
        return {
            "in": [
                alphas,
                [j_v3(v) for v in vels],
                vfs,
                [jpair(*c) for c in op_x],
                [jpair(*c) for c in op_y],
                [jpair(*c) for c in op_z],
                jpair(jint(nx), jpair(jint(ny), jint(nz))),
                u_cap,
            ],
            "out": jpair(a_out, [j_v3(v) for v in v_out]),
        }

    # Verify 1D emptying-cell discrete maximum principle (zero 833:1 velocity overshoot)
    _, _v_emp = pvo.plic_mom_wy_step_volfrac_xyz(
        [0.0, 0.05, 1.0, 1.0],
        [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.2, 0.0, 0.0), (1.4, 0.0, 0.0)],
        [1.0] * 4, [(1.0, 0.1)] * 4, [(1.0, 0.0)] * 4, [(1.0, 0.0)] * 4,
        (4, 1, 1), 100.0, cancel_dil3=True, f32=False,
    )
    assert all(0.0 <= v[0] <= 1.4 + 1e-12 for v in _v_emp), f"Emptying-cell overshoot: {_v_emp}"

    std23_tests = [
        _build_plic23_case((4, 4, 4), uniform_vel=True, add_div=False),
        _build_plic23_case((4, 4, 4), uniform_vel=False, add_div=False),
        _build_plic23_case((4, 4, 4), uniform_vel=False, add_div=True),
    ]

    # 24. std24_roll_damping: Kato friction + Ikeda (1977) sectional eddy + Kawahara (2009) whole-hull roll damping
    #     (keep nu >= 1e-4 so G4 central-FD step h = 1e-7 has negligible truncation error, and avoid
    #     sigma == 1.0 or exact psi1/psi2 tie discontinuities)
    roll_cases = [
        # (rho, nu, omega, p_roll, lpp, beam, draft, s_wet, cb, cm, og, sigma, dx)
        (1000.0, 1.0e-3, 4.5, 0.35, 3.0, 0.40, 0.12, 1.45, 0.65, 0.96, -0.024, 0.94, 0.05),   # full bilge (2-pt sep)
        (1025.0, 5.0e-4, 1.2, -0.22, 100.0, 18.0, 5.0, 2400.0, 0.72, 0.97, -0.8, 0.96, 2.0),  # cargo ship midship
        (998.2, 1.0e-3, 4.58, 0.18, 2.788, 0.374, 0.12, 1.28, 0.55, 0.92, -0.028, 0.82, 0.04), # fine frigate midship
        (1000.0, 1.0e-3, 3.8, -0.40, 3.0, 0.32, 0.14, 1.15, 0.60, 0.93, 0.015, 0.52, 0.05),   # V-shaped end section (1-pt sep)
    ]
    std24_tests = []
    for rho, nu, omega, p_r, lpp, bm, dr, sw, cb, cm, og, sig, dx in roll_cases:
        rf = rd.kato_roll_radius(bm, dr, cb, og)
        bf = rd.kato_friction_coeff(rho, sw, rf, nu, omega)
        cr_sec = rd.ikeda_section_cr(bm, dr, sig, og)
        be2_sec = 0.5 * rho * (dr ** 4) * cr_sec * dx
        cr_kaw = rd.kawahara_eddy_cr(bm / dr, cb, cm, og / dr)
        be2_kaw = rd.kawahara_eddy_quad_coeff(rho, lpp, dr, bm / dr, cb, cm, og / dr)
        m_sec = rd.bare_hull_visc_roll_torque(p_r, bf, be2_sec)
        m_kaw = rd.bare_hull_visc_roll_torque(p_r, bf, be2_kaw)
        inp = jpair(
            jpair(jpair(rho, nu), jpair(omega, p_r)),
            jpair(jpair(jpair(lpp, bm), jpair(dr, sw)), jpair(jpair(jpair(cb, cm), jpair(og, sig)), dx)),
        )
        out = jpair(
            jpair(jpair(rf, bf), jpair(cr_sec, be2_sec)),
            jpair(jpair(cr_kaw, be2_kaw), jpair(m_sec, m_kaw)),
        )
        std24_tests.append({"in": [inp], "out": out})

    # 25. std25_roll_damping_bk_speed: Ikeda bilge-keel (B_BKN0, B_BKH0, B_BKL) & forward-speed (B_F(U), B_E(U), B_L(U))
    #     Covers all 3 kappa(cm) bands (<0.92, 0.92..0.97, >0.97) and both s0 > 0.25*pi*R and s0 < 0.25*pi*R branches,
    #     staying away from branch thresholds for clean central-FD @grad verification.
    bk_speed_cases = [
        # (rho, u_fwd, omega, phi_ref, lpp, beam, draft, cm, og, sigma, b_bk, l_bk, b_f0, b_e20)
        (1025.0, 6.0, 0.55, 0.174532925, 120.0, 20.0, 5.0, 0.98, -1.0, 0.98, 0.50, 24.0, 8.0e4, 1.5e7),  # Kawahara Fig1a full cargo (s0 > arc, cm>0.97)
        (1000.0, 0.75, 3.95, 0.174532925, 3.048, 0.409, 0.132, 0.82, -0.051, 0.82, 0.013, 0.914, 0.04, 0.08),  # DTMB 5512 Fr=0.138 (s0 < arc, cm<0.92)
        (1000.0, 1.50, 3.95, 0.261799388, 3.048, 0.409, 0.132, 0.95, -0.030, 0.95, 0.015, 0.914, 0.04, 0.08),  # mid cm band (0.92<cm<0.97)
        (1025.0, 0.05, 1.10, 0.087266463, 180.0, 32.0, 10.5, 0.985, 1.2, 0.96, 0.45, 50.0, 2.0e5, 8.0e7),  # near-zero speed tanker (s0 < arc)
    ]
    std25_tests = []
    for rho, u_f, om, phr, lpp, bm, dr, cm, og, sig, b_bk, l_bk, bf0, be20 in bk_speed_cases:
        f_fr = rd.kato_friction_speed_factor(u_f, om, lpp)
        f_ed = rd.ikeda_eddy_speed_factor(u_f, om, lpp)
        b_l = rd.ikeda_hull_lift_coeff(rho, u_f, lpp, bm, dr, cm, og)
        l_arm = rd.ikeda_bilge_keel_arm(bm, dr, sig, og)
        f_vel = rd.ikeda_bilge_keel_vel_factor(sig)
        bn_l, bn_q = rd.ikeda_bilge_keel_normal_coeffs(rho, l_arm, f_vel, b_bk, om)
        bh_l, bh_q = rd.ikeda_bilge_keel_hull_coeffs(rho, bm, dr, sig, og, b_bk, om, phr)
        bk_l = (bn_l + bh_l) * l_bk
        bk_q = (bn_q + bh_q) * l_bk
        bk_lift = rd.ikeda_bilge_keel_lift_coeff(rho, u_f, l_arm, b_bk)
        bl_tot, bq_tot = rd.total_visc_roll_coeffs(bf0, be20, b_l, bk_l, bk_q, bk_lift, u_f, om, lpp)
        inp = jpair(
            jpair(jpair(rho, u_f), jpair(om, phr)),
            jpair(jpair(jpair(lpp, bm), jpair(dr, cm)), jpair(jpair(jpair(og, sig), jpair(b_bk, l_bk)), jpair(bf0, be20))),
        )
        out = jpair(
            jpair(jpair(f_fr, f_ed), jpair(b_l, bk_lift)),
            jpair(jpair(bk_l, bk_q), jpair(bl_tot, bq_tot)),
        )
        std25_tests.append({"in": [inp], "out": out})

    # 26. std26_cav_schnerr_sauer (@grad): Schnerr-Sauer (2001) bubble radius, vaporization/condensation rates,
    #     implicit [0,1]-bounded update, and Reboud (1998) density-ratio eddy-viscosity damping.
    def _cav_bubble_radius(alpha_l, n0, a_nuc):
        a_l = max(0.0, min(1.0, alpha_l))
        a_v = max(1.0 - a_l, max(a_nuc, 1e-7))
        vol_ratio = (3.0 * a_v) / (4.0 * 3.141592653589793 * max(a_l, 1e-4))
        r_num = vol_ratio ** (1.0 / 3.0) if vol_ratio > 1e-28 else 0.0
        r_den = max(max(n0, 1.0) ** (1.0 / 3.0), 1.0)
        return max(r_num / r_den, 1e-7)

    def _cav_rates(alpha_l, p_rel, rho_l, rho_v, c_v, c_c, n0, a_nuc, p_reg):
        if c_v <= 0.0 and c_c <= 0.0:
            return (0.0, 0.0), (0.0, 0.0)
        a_l = max(0.0, min(1.0, alpha_l))
        a_v = 1.0 - a_l
        a_fl = max(a_nuc, 1e-7)
        a_ve = max(a_v, a_fl)
        a_le = max(a_l, a_fl)
        rho = max(a_l * rho_l + a_v * rho_v, rho_v)
        r_b = _cav_bubble_radius(a_l, n0, a_fl)
        three_rb = 3.0 / r_b
        p_fl = max(p_reg, 1.0)
        two_third = (2.0 / 3.0) / max(rho_l, 1.0)
        rho_diff = max(rho_l - rho_v, 0.0) / rho
        rho_prod = (rho_l * rho_v) / rho
        if p_rel < 0.0 and c_v > 0.0:
            dp = -p_rel
            v_bub = math.sqrt(two_third * dp)
            lam_v = c_v * three_rb * a_ve * v_bub
            k_cav = c_v * rho_diff * three_rb * a_le * a_ve * math.sqrt(two_third / max(dp, p_fl))
            m_dot = rho_prod * lam_v * a_l
            return (k_cav, m_dot), (lam_v, 0.0)
        if p_rel > 0.0 and c_c > 0.0:
            dp = p_rel
            v_bub = math.sqrt(two_third * dp)
            lam_c = c_c * three_rb * a_le * v_bub
            k_cav = c_c * rho_diff * three_rb * a_le * a_v * math.sqrt(two_third / max(dp, p_fl))
            m_dot = -rho_prod * lam_c * a_v
            return (k_cav, m_dot), (0.0, lam_c)
        return (0.0, 0.0), (0.0, 0.0)

    def _cav_alpha_imp(a_adv, lam_v, lam_c, dt_s):
        a = max(0.0, min(1.0, a_adv))
        dtp = max(dt_s, 0.0)
        lv = max(lam_v, 0.0)
        lc = max(lam_c, 0.0)
        return max(0.0, min(1.0, (a + dtp * lc) / (1.0 + dtp * (lc + lv))))

    def _cav_reboud(alpha_l, rho_l, rho_v):
        a = max(0.0, min(1.0, alpha_l))
        a10 = a ** 10
        rho = max(a * rho_l + (1.0 - a) * rho_v, rho_v)
        f_rho = rho_v + a10 * max(rho_l - rho_v, 0.0)
        return max(0.0, min(1.0, f_rho / rho))

    # Keep inputs strictly inside smooth branches for clean central-FD @grad verification.
    cav_cases = [
        # (alpha_l, p_rel, rho_l, rho_v, c_v, c_c, n0, a_nuc, p_reg, dt, a_adv)
        (0.92, -3500.0, 1000.0, 1.2, 1.0, 1.0, 1.0e11, 5.0e-4, 100.0, 1.0e-4, 0.90),  # active vaporization
        (0.35, -800.0, 1000.0, 1.2, 1.2, 0.8, 1.0e12, 5.0e-4, 100.0, 2.0e-4, 0.40),   # mid-cavity vaporization
        (0.45, +4200.0, 1000.0, 1.2, 1.0, 1.0, 1.0e11, 5.0e-4, 100.0, 1.5e-4, 0.42),  # active condensation
        (0.08, +1500.0, 998.0, 1.2, 0.8, 0.5, 5.0e10, 5.0e-4, 100.0, 5.0e-4, 0.10),   # near-pure vapor collapse
    ]
    std26_tests = []
    for al, pr, rl, rv, cv, cc, n0, anuc, preg, dt_s, a_adv in cav_cases:
        rb = _cav_bubble_radius(al, n0, anuc)
        km, lams = _cav_rates(al, pr, rl, rv, cv, cc, n0, anuc, preg)
        a_nx = _cav_alpha_imp(a_adv, lams[0], lams[1], dt_s)
        f_reb = _cav_reboud(al, rl, rv)
        # Verify exact algebraic consistency kCav * (-pRel) == mDot * (1/rhoV - 1/rhoL) when |pRel| >= pReg
        div_exact = km[1] * (1.0 / rv - 1.0 / rl)
        assert abs(km[0] * (-pr) - div_exact) <= 1e-10 * max(1.0, abs(div_exact))
        inp = jpair(
            jpair(jpair(al, pr), jpair(rl, rv)),
            jpair(jpair(jpair(cv, cc), jpair(n0, anuc)), jpair(jpair(preg, dt_s), a_adv)),
        )
        out = jpair(jpair(rb, f_reb), jpair(jpair(jpair(*km), jpair(*lams)), a_nx))
        std26_tests.append({"in": [inp], "out": out})

    # Verify boundary invariants in Python: Reboud endpoints, disabled cavitation, huge-dt [0,1] clamp
    assert abs(_cav_reboud(1.0, 1000.0, 1.2) - 1.0) < 1e-14
    assert abs(_cav_reboud(0.0, 1000.0, 1.2) - 1.0) < 1e-14
    assert _cav_reboud(0.5, 1000.0, 1.2) < 0.01
    assert _cav_rates(0.5, -5000.0, 1000.0, 1.2, 0.0, 0.0, 1e11, 5e-4, 100.0) == ((0.0, 0.0), (0.0, 0.0))
    assert 0.0 <= _cav_alpha_imp(0.95, 1e9, 0.0, 1e3) <= 1.0
    assert 0.0 <= _cav_alpha_imp(0.05, 0.0, 1e9, 1e3) <= 1.0

    # 27. std27_cav_mules_nonsol: 3D non-solenoidal advective MULES + Schnerr-Sauer implicit phase change
    def _build_cav27_case(d3, const_alpha=None, c_v=1.0, c_c=1.0, dt_s=2.0e-4):
        nx, ny, nz = d3
        n = nx * ny * nz

        def idx3(x, y, z):
            return ((x % nx) * ny + (y % ny)) * nz + (z % nz)

        alphas, vfs, op_x, op_y, op_z, prels = [], [], [], [], [], []
        for ix in range(nx):
            for iy in range(ny):
                for iz in range(nz):
                    r = math.sqrt((ix - 1.5) ** 2 + (iy - 1.5) ** 2 + (iz - 1.5) ** 2)
                    a = const_alpha if const_alpha is not None else max(0.0, min(1.0, 0.15 + 0.45 * r))
                    vf = 0.65 if (ix == 0 and iy == 0 and iz == 0) else 1.0
                    # Intentionally non-solenoidal fluxes (strong divergence/convergence)
                    px = 0.04 * math.sin(1.1 * ix + 0.5 * iy) + 0.02 * (ix - 1.5)
                    py = 0.03 * math.cos(0.9 * iy - 0.6 * iz)
                    pz = -0.025 * math.sin(0.8 * iz + 0.4 * ix)
                    ox = 0.0 if ix == nx - 1 else 1.0
                    px = 0.0 if ix == nx - 1 else px
                    pr = -2500.0 if (ix == 1 and iy == 1) else (+1800.0 if ix == 2 else 0.0)
                    alphas.append(a)
                    vfs.append(vf)
                    op_x.append((ox, px))
                    op_y.append((1.0, py))
                    op_z.append((1.0, pz))
                    prels.append(pr)

        # Exact reference for cicsamMulesAdvDivFrozenVolFrac
        gsq = [0.0] * n
        div_phi = [0.0] * n
        for ix in range(nx):
            for iy in range(ny):
                for iz in range(nz):
                    c = idx3(ix, iy, iz)
                    ac = alphas[c]
                    axm = alphas[idx3(ix - 1, iy, iz)]
                    axp = alphas[idx3(ix + 1, iy, iz)]
                    aym = alphas[idx3(ix, iy - 1, iz)]
                    ayp = alphas[idx3(ix, iy + 1, iz)]
                    azm = alphas[idx3(ix, iy, iz - 1)]
                    azp = alphas[idx3(ix, iy, iz + 1)]
                    oxw = op_x[idx3(ix - 1, iy, iz)]
                    oxe = op_x[c]
                    oyw = op_y[idx3(ix, iy - 1, iz)]
                    oye = op_y[c]
                    ozw = op_z[idx3(ix, iy, iz - 1)]
                    oze = op_z[c]
                    gx = 0.5 * ((ac + oxe[0] * (axp - ac)) - (ac + oxw[0] * (axm - ac)))
                    gy = 0.5 * ((ac + oye[0] * (ayp - ac)) - (ac + oyw[0] * (aym - ac)))
                    gz = 0.5 * ((ac + oze[0] * (azp - ac)) - (ac + ozw[0] * (azm - ac)))
                    gsq[c] = gx * gx + gy * gy + gz * gz
                    div_phi[c] = (oxe[1] - oxw[1]) + (oye[1] - oyw[1]) + (oze[1] - ozw[1])

        w_cic = 1.0
        ex_b, ey_b, ez_b = [None] * n, [None] * n, [None] * n
        for ix in range(nx):
            for iy in range(ny):
                for iz in range(nz):
                    c = idx3(ix, iy, iz)
                    for delta, op_arr, out_arr in [
                        ((1, 0, 0), op_x, ex_b),
                        ((0, 1, 0), op_y, ey_b),
                        ((0, 0, 1), op_z, ez_b),
                    ]:
                        dx_i, dy_i, dz_i = delta
                        c_ll = idx3(ix - dx_i, iy - dy_i, iz - dz_i)
                        c_r = idx3(ix + dx_i, iy + dy_i, iz + dz_i)
                        c_rr = idx3(ix + 2 * dx_i, iy + 2 * dy_i, iz + 2 * dz_i)
                        a_l, a_r = alphas[c], alphas[c_r]
                        a_ll = a_l + op_arr[c_ll][0] * (alphas[c_ll] - a_l)
                        a_rr = a_r + op_arr[c_r][0] * (alphas[c_rr] - a_r)
                        out_arr[c] = cicsam_face_flux_py(a_ll, a_l, a_r, a_rr, gsq[c], gsq[c_r], op_arr[c][1], w_cic)

        r_lims = [None] * n
        for ix in range(nx):
            for iy in range(ny):
                for iz in range(nz):
                    c = idx3(ix, iy, iz)
                    stx = zalesak_ew_stat_py(ex_b[c], ex_b[idx3(ix - 1, iy, iz)])
                    sty = zalesak_ew_stat_py(ey_b[c], ey_b[idx3(ix, iy - 1, iz)])
                    stz = zalesak_ew_stat_py(ez_b[c], ez_b[idx3(ix, iy, iz - 1)])
                    inv_vf = 1.0 / vfs[c]
                    div_upw = (stx[0] + sty[0] + stz[0] - alphas[c] * div_phi[c]) * inv_vf
                    p_in = (stx[1][0] + sty[1][0] + stz[1][0]) * inv_vf
                    p_out = (stx[1][1] + sty[1][1] + stz[1][1]) * inv_vf
                    r_lims[c] = zalesak_r_lims_py(alphas[c], div_upw, p_in, p_out)

        fx_tot, fy_tot, fz_tot = [0.0] * n, [0.0] * n, [0.0] * n
        for ix in range(nx):
            for iy in range(ny):
                for iz in range(nz):
                    c = idx3(ix, iy, iz)
                    fx_tot[c] = zalesak_flux_py(ex_b[c], r_lims[c], r_lims[idx3(ix + 1, iy, iz)])
                    fy_tot[c] = zalesak_flux_py(ey_b[c], r_lims[c], r_lims[idx3(ix, iy + 1, iz)])
                    fz_tot[c] = zalesak_flux_py(ez_b[c], r_lims[c], r_lims[idx3(ix, iy, iz + 1)])

        a_out, km_out = [], []
        n0, a_nuc, p_reg = 1.0e11, 5.0e-4, 100.0
        for ix in range(nx):
            for iy in range(ny):
                for iz in range(nz):
                    c = idx3(ix, iy, iz)
                    df = (
                        (fx_tot[c] - fx_tot[idx3(ix - 1, iy, iz)])
                        + (fy_tot[c] - fy_tot[idx3(ix, iy - 1, iz)])
                        + (fz_tot[c] - fz_tot[idx3(ix, iy, iz - 1)])
                    )
                    da = df - alphas[c] * div_phi[c]
                    a_adv = max(0.0, min(1.0, alphas[c] - da / vfs[c]))
                    if const_alpha is not None:
                        assert abs(a_adv - const_alpha) < 1e-13, f"Non-solenoidal constant alpha drifted: {a_adv} vs {const_alpha}"
                    km, lams = _cav_rates(a_adv, prels[c], 1000.0, 1.2, c_v, c_c, n0, a_nuc, p_reg)
                    a_new = _cav_alpha_imp(a_adv, lams[0], lams[1], dt_s)
                    assert 0.0 <= a_new <= 1.0
                    a_out.append(a_new)
                    km_out.append(km)

        cav_par = jpair(jpair(c_v, c_c), jpair(jpair(n0, a_nuc), jpair(p_reg, jpair(dt_s, w_cic))))
        return {
            "in": [
                alphas,
                vfs,
                [jpair(*c) for c in op_x],
                [jpair(*c) for c in op_y],
                [jpair(*c) for c in op_z],
                prels,
                jpair(jint(nx), jpair(jint(ny), jint(nz))),
                cav_par,
            ],
            "out": jpair(a_out, [jpair(*km) for km in km_out]),
        }

    std27_tests = [
        _build_cav27_case((4, 4, 4), const_alpha=None, c_v=1.0, c_c=1.0, dt_s=2.0e-4),
        _build_cav27_case((4, 4, 4), const_alpha=0.73, c_v=0.0, c_c=0.0, dt_s=2.0e-4),
    ]
    # ------------------------------------------------------------------
    # std28_gcibm: Sharp 2nd-order fluid-side virtual GCIBM primitives
    # ------------------------------------------------------------------
    def _gcibm_axis_grad(pc, pm, pp, bad_m, bad_p):
        if (not bad_m) and (not bad_p):
            return 0.5 * (pp - pm)
        if bad_m and (not bad_p):
            return pp - pc
        if (not bad_m) and bad_p:
            return pc - pm
        return 0.5 * (pp - pm)

    def _gcibm_axis_slope_v3(uc, um, up, open_m, open_p, off):
        if off >= 0.0:
            if open_p:
                return tuple(up[i] - uc[i] for i in range(3))
            return (0.0, 0.0, 0.0)
        if open_m:
            return tuple(uc[i] - um[i] for i in range(3))
        return (0.0, 0.0, 0.0)

    def _gcibm_axis_slope_s(qc, qm, qp, open_m, open_p, off):
        if off >= 0.0:
            if open_p:
                return qp - qc
            return 0.0
        if open_m:
            return qc - qm
        return 0.0

    def _eval_std23(phi7, vel7, p7, step_dir, u_body, params, flags):
        pc, pxm, pxp, pym, pyp, pzm, pzp = phi7
        uc, uxm, uxp, uym, uyp, uzm, uzp = vel7
        prc, prxm, prxp, prym, pryp, przm, przp = p7
        dx, d_ip_min, slip_frac, rho_c, a_body_n = params
        oxm, oxp, oym, oyp, ozm, ozp = flags
        gx = _gcibm_axis_grad(pc, pxm, pxp, not oxm, not oxp)
        gy = _gcibm_axis_grad(pc, pym, pyp, not oym, not oyp)
        gz = _gcibm_axis_grad(pc, pzm, pzp, not ozm, not ozp)
        inv_m = 1.0 / math.sqrt(gx * gx + gy * gy + gz * gz + 1.0e-12)
        nhat = (gx * inv_m, gy * inv_m, gz * inv_m)
        dc = pc / dx
        dg = min(dc + step_dir[0] * nhat[0] + step_dir[1] * nhat[1] + step_dir[2] * nhat[2], -0.02)
        dip = max(-dg, max(dc, d_ip_min))
        sh = dip - dg
        off = (
            max(-1.0, min(1.0, step_dir[0] + sh * nhat[0])),
            max(-1.0, min(1.0, step_dir[1] + sh * nhat[1])),
            max(-1.0, min(1.0, step_dir[2] + sh * nhat[2])),
        )
        alpha_n = dg / dip
        sx = _gcibm_axis_slope_v3(uc, uxm, uxp, oxm, oxp, off[0])
        sy = _gcibm_axis_slope_v3(uc, uym, uyp, oym, oyp, off[1])
        sz = _gcibm_axis_slope_v3(uc, uzm, uzp, ozm, ozp, off[2])
        u_ip = tuple(uc[i] + sx[i] * off[0] + sy[i] * off[1] + sz[i] * off[2] for i in range(3))
        psx = _gcibm_axis_slope_s(prc, prxm, prxp, oxm, oxp, off[0])
        psy = _gcibm_axis_slope_s(prc, prym, pryp, oym, oyp, off[1])
        psz = _gcibm_axis_slope_s(prc, przm, przp, ozm, ozp, off[2])
        p_ip = prc + psx * off[0] + psy * off[1] + psz * off[2]
        u_rel = tuple(u_ip[i] - u_body[i] for i in range(3))
        un = sum(u_rel[i] * nhat[i] for i in range(3))
        ut = tuple(u_rel[i] - nhat[i] * un for i in range(3))
        alpha_t = alpha_n + (1.0 - alpha_n) * slip_frac
        u_g = tuple(u_body[i] + nhat[i] * (alpha_n * un) + ut[i] * alpha_t for i in range(3))
        p_g = p_ip - rho_c * a_body_n * (dip - dg) * dx
        return nhat, off, u_g, p_g

    std23_cases = [
        # 1. Wafer-thin horizontal foil upper surface (bottom z-face cut, free-slip wall-modeled, static)
        (
            (0.0024, 0.0030, 0.0019, 0.0024, 0.0024, 0.0032, 0.0104),
            ((5.6, 0.1, -0.35), (5.8, 0.1, -0.30), (5.4, 0.1, -0.40), (5.6, 0.08, -0.35), (5.6, 0.12, -0.35), (0.0, 0.0, 0.0), (6.0, 0.1, -0.15)),
            (-920.0, -860.0, -980.0, -920.0, -920.0, 0.0, -640.0),
            (0.0, 0.0, -1.0),
            (0.0, 0.0, 0.0),
            (0.008, 0.25, 1.0, 1000.0, 0.0),
            (True, True, True, True, False, True),
        ),
        # 2. Tilted curved leading-edge shoulder (both +x and -z cut, partial slip, moving accelerating body)
        (
            (0.0042, 0.0110, -0.0025, 0.0040, 0.0044, -0.0030, 0.0108),
            ((4.2, -0.2, 0.85), (4.6, -0.15, 0.65), (0.0, 0.0, 0.0), (4.1, -0.25, 0.82), (4.3, -0.15, 0.88), (0.0, 0.0, 0.0), (4.9, -0.2, 0.55)),
            (1450.0, 980.0, 0.0, 1420.0, 1480.0, 0.0, 820.0),
            (1.0, 0.0, 0.0),
            (0.25, -0.05, 0.12),
            (0.010, 0.25, 0.35, 1025.0, -1.8),
            (True, False, True, True, False, True),
        ),
        # 3. Exact no-slip curved hull wall (-y face cut, d_G shallow so d_Ip hits dIpMin = 0.25)
        (
            (0.0085, 0.0082, 0.0088, -0.0010, 0.0184, 0.0086, 0.0084),
            ((2.8, 0.18, -0.05), (2.7, 0.16, -0.04), (2.9, 0.20, -0.06), (0.0, 0.0, 0.0), (3.4, 0.35, -0.08), (2.8, 0.17, -0.03), (2.8, 0.19, -0.07)),
            (310.0, 295.0, 325.0, 0.0, 260.0, 315.0, 305.0),
            (0.0, -1.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.010, 0.25, 0.0, 1000.0, 0.5),
            (True, True, False, True, True, True),
        ),
    ]
    std28_tests = []
    for phi7, vel7, p7, sdir, ub, prm, flg in std23_cases:
        nh, of, ug, pg = _eval_std23(phi7, vel7, p7, sdir, ub, prm, flg)
        assert max(abs(x) for x in of) <= 1.0 + 1e-12, f"Mirror offset escaped 3x3x3 stencil: {of}"
        phi7_j = jpair(phi7[0], jpair(jpair(phi7[1], phi7[2]), jpair(jpair(phi7[3], phi7[4]), jpair(phi7[5], phi7[6]))))
        vel7_j = jpair(j_v3(vel7[0]), jpair(jpair(j_v3(vel7[1]), j_v3(vel7[2])), jpair(jpair(j_v3(vel7[3]), j_v3(vel7[4])), jpair(j_v3(vel7[5]), j_v3(vel7[6])))))
        p7_j = jpair(p7[0], jpair(jpair(p7[1], p7[2]), jpair(jpair(p7[3], p7[4]), jpair(p7[5], p7[6]))))
        prm_j = jpair(jpair(prm[0], prm[1]), jpair(jpair(prm[2], prm[3]), prm[4]))
        flg_j = jpair(jpair(flg[0], flg[1]), jpair(jpair(flg[2], flg[3]), jpair(flg[4], flg[5])))
        std28_tests.append({
            "in": [phi7_j, vel7_j, p7_j, j_v3(sdir), j_v3(ub), prm_j, flg_j],
            "out": jpair(j_v3(nh), jpair(j_v3(of), jpair(j_v3(ug), pg))),
        })

    def _eval_std24(u8, q8, ok7, off):
        ax = min(abs(off[0]), 1.0)
        ay = min(abs(off[1]), 1.0)
        az = min(abs(off[2]), 1.0)
        mx, my, mz = 1.0 - ax, 1.0 - ay, 1.0 - az
        w = [
            mx * my * mz,
            ax * my * mz if ok7[0] else 0.0,
            mx * ay * mz if ok7[1] else 0.0,
            mx * my * az if ok7[2] else 0.0,
            ax * ay * mz if ok7[3] else 0.0,
            ax * my * az if ok7[4] else 0.0,
            mx * ay * az if ok7[5] else 0.0,
            ax * ay * az if ok7[6] else 0.0,
        ]
        inv_w = 1.0 / max(sum(w), 1.0e-12)
        u_out = tuple(sum(u8[k][j] * w[k] for k in range(8)) * inv_w for j in range(3))
        q_out = sum(q8[k] * w[k] for k in range(8)) * inv_w
        return u_out, q_out

    std24_cases = [
        # 1. Full 8-corner fluid octant (exact trilinear)
        (
            ((4.0, 0.1, -0.2), (4.4, 0.15, -0.1), (4.1, 0.2, -0.25), (4.5, 0.1, 0.05),
             (4.5, 0.25, -0.15), (4.9, 0.15, 0.15), (4.6, 0.2, 0.0), (5.0, 0.25, 0.10)),
            (100.0, 120.0, 105.0, 80.0, 125.0, 95.0, 85.0, 100.0),
            (True, True, True, True, True, True, True),
            (0.35, -0.25, 0.60),
        ),
        # 2. Thin-foil masked corner (only x and z + xz open, y-plane masked out)
        (
            ((5.2, -0.1, 0.4), (5.6, -0.05, 0.25), (0.0, 0.0, 0.0), (5.8, -0.1, 0.10),
             (0.0, 0.0, 0.0), (6.1, -0.05, -0.05), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
            (-450.0, -320.0, 0.0, -280.0, 0.0, -190.0, 0.0, 0.0),
            (True, False, True, False, True, False, False),
            (-0.45, 0.30, 0.70),
        ),
    ]
    std29_tests = []
    for u8, q8, ok7, off in std24_cases:
        uo, qo = _eval_std24(u8, q8, ok7, off)
        u8_j = jpair(jpair(j_v3(u8[0]), j_v3(u8[1])), jpair(jpair(j_v3(u8[2]), j_v3(u8[3])), jpair(jpair(j_v3(u8[4]), j_v3(u8[5])), jpair(j_v3(u8[6]), j_v3(u8[7])))))
        q8_j = jpair(jpair(q8[0], q8[1]), jpair(jpair(q8[2], q8[3]), jpair(jpair(q8[4], q8[5]), jpair(q8[6], q8[7]))))
        ok7_j = jpair(jpair(ok7[0], ok7[1]), jpair(jpair(ok7[2], ok7[3]), jpair(jpair(ok7[4], ok7[5]), ok7[6])))
        std29_tests.append({
            "in": [u8_j, q8_j, ok7_j, j_v3(off)],
            "out": jpair(j_v3(uo), qo),
        })

    # --- std30_stretched_cutcell: stretched FV Laplacian + hydrostatic balance + conservative volumetric VOF ---
    def clamp(x, lo, hi):
        return max(lo, min(hi, x))

    def _eval_std30(alpha_g, vel_g, p_g, gz_g, dxyz_g, dims_3, pars_3):
        nx3, ny3, nz3 = dims_3
        dt3, dx_ref, w_cic = pars_3
        dx_ref3 = dx_ref ** 3
        n3 = nx3 * ny3 * nz3
        def idx3(i, j, k):
            return ((i % nx3) * ny3 + (j % ny3)) * nz3 + (k % nz3)
        def rho_of(a):
            return a * 998.8 + 1.2
        def inv_rho_avg(r1, r2):
            return 2.0 / (r1 + r2)
        def cicsam_stretched_face(aLL, aL, aR, aRR, gl, gr, qv, vl, vr, dist_f, wc):
            pos = qv >= 0.0
            don = aL if pos else aR
            acc = aR if pos else aL
            upr = aLL if pos else aRR
            vd = max(vl if pos else vr, 1e-12)
            phi_co = clamp(qv / vd, -0.165, 0.165)
            f_upw = phi_co * don
            c = min(abs(phi_co), 1.0)
            omc = 1.0 - c
            pc = c * omc
            d_up = don - upr
            d_dn = acc - don
            da_phys_sq = ((aR - aL) / max(dist_f, 1e-12)) ** 2
            g3d = max(da_phys_sq, 0.5 * (gl + gr))
            gam = min(1.5 * da_phys_sq / (g3d + 1e-8), 1.0)
            s_up = 1.0 if d_up >= 0.0 else -1.0
            s_ph = 1.0 if pos else -1.0
            u_v = s_up * d_up
            d_v = max(s_up * d_dn, 0.0)
            m_vl = (pc * u_v * d_v) / (u_v + d_v + 1e-6)
            chi_c = min(c * d_v, omc * u_v)
            cuq = min(chi_c, pc * (u_v + 3.0 * d_v) * 0.125)
            m_cic = cuq + gam * (chi_c - cuq)
            a_anti = (s_ph * s_up) * (m_vl + wc * (m_cic - m_vl))
            return (f_upw * vd, a_anti * vd)

        lap_p = [0.0] * n3
        vol_c = [0.0] * n3
        qx_f = [0.0] * n3
        qy_f = [0.0] * n3
        qz_f = [0.0] * n3
        for i in range(nx3):
            for j in range(ny3):
                for k in range(nz3):
                    id_c = idx3(i, j, k)
                    dx_c, dy_c, dz_c = dxyz_g[id_c]
                    vol_c[id_c] = (dx_c * dy_c * dz_c) / dx_ref3
                    pc_v = p_g[id_c]
                    # Halo.Zero apertures for cutStretchedLapFromApView
                    ax_m = 1.0 if i > 0 else 0.0
                    ax_p = 1.0 if i + 1 < nx3 else 0.0
                    ay_m = 1.0 if j > 0 else 0.0
                    ay_p = 1.0 if j + 1 < ny3 else 0.0
                    az_m = 1.0 if k > 0 else 0.0
                    az_p = 1.0 if k + 1 < nz3 else 0.0
                    pxm = p_g[idx3(i - 1, j, k)] if i > 0 else 0.0
                    pxp = p_g[idx3(i + 1, j, k)] if i + 1 < nx3 else 0.0
                    pym = p_g[idx3(i, j - 1, k)] if j > 0 else 0.0
                    pyp = p_g[idx3(i, j + 1, k)] if j + 1 < ny3 else 0.0
                    pzm = p_g[idx3(i, j, k - 1)] if k > 0 else 0.0
                    pzp = p_g[idx3(i, j, k + 1)] if k + 1 < nz3 else 0.0
                    dxm = dxyz_g[idx3(i - 1, j, k)][0]
                    dxp = dxyz_g[idx3(i + 1, j, k)][0]
                    dym = dxyz_g[idx3(i, j - 1, k)][1]
                    dyp = dxyz_g[idx3(i, j + 1, k)][1]
                    dzm = dxyz_g[idx3(i, j, k - 1)][2]
                    dzp = dxyz_g[idx3(i, j, k + 1)][2]
                    lx = (ax_p * (pxp - pc_v) / (0.5 * (dx_c + dxp)) - ax_m * (pc_v - pxm) / (0.5 * (dxm + dx_c))) / dx_c
                    ly = (ay_p * (pyp - pc_v) / (0.5 * (dy_c + dyp)) - ay_m * (pc_v - pym) / (0.5 * (dym + dy_c))) / dy_c
                    lz = (az_p * (pzp - pc_v) / (0.5 * (dz_c + dzp)) - az_m * (pc_v - pzm) / (0.5 * (dzm + dz_c))) / dz_c
                    lap_p[id_c] = lx + ly + lz

                    def proj_q(id_r, ax_i, area_f, op_vof):
                        dL = dxyz_g[id_c][ax_i]
                        dR = dxyz_g[id_r][ax_i]
                        dsum = max(dL + dR, 1e-12)
                        dist_f = 0.5 * dsum
                        rL, rR = rho_of(alpha_g[id_c]), rho_of(alpha_g[id_r])
                        gz_f = (dR * gz_g[id_c] + dL * gz_g[id_r]) / dsum
                        u_f = (dR * vel_g[id_c][ax_i] + dL * vel_g[id_r][ax_i]) / dsum
                        dp_bf = (p_g[id_r] - p_g[id_c]) - gz_f * (rR - rL)
                        u_proj = (u_f - (dt3 / dist_f) * inv_rho_avg(rL, rR) * dp_bf) * op_vof
                        return (dt3 * area_f / max(dx_ref3, 1e-18)) * u_proj

                    qx_f[id_c] = proj_q(idx3(i + 1, j, k), 0, dy_c * dz_c, ax_p)
                    qy_f[id_c] = proj_q(idx3(i, j + 1, k), 1, dx_c * dz_c, ay_p)
                    qz_f[id_c] = proj_q(idx3(i, j, k + 1), 2, dx_c * dy_c, az_p)

        max_co = 0.0
        for i in range(nx3):
            for j in range(ny3):
                for k in range(nz3):
                    id_c = idx3(i, j, k)
                    vc = vol_c[id_c]
                    max_co = max(
                        max_co,
                        abs(qx_f[id_c]) / max(min(vc, vol_c[idx3(i + 1, j, k)]), 1e-12),
                        abs(qy_f[id_c]) / max(min(vc, vol_c[idx3(i, j + 1, k)]), 1e-12),
                        abs(qz_f[id_c]) / max(min(vc, vol_c[idx3(i, j, k + 1)]), 1e-12),
                    )
        n_sub = 2 if max_co <= 0.33 else int(math.floor(clamp((max_co / 0.16) + 0.99999, 3.0, 16.0)))
        inv_n = 1.0 / float(n_sub)
        a_cur = list(alpha_g)
        for _ in range(n_sub):
            gsq = [0.0] * n3
            for i in range(nx3):
                for j in range(ny3):
                    for k in range(nz3):
                        id_c = idx3(i, j, k)
                        dx_c, dy_c, dz_c = dxyz_g[id_c]
                        dX = max(0.5 * (dxyz_g[idx3(i - 1, j, k)][0] + dxyz_g[idx3(i + 1, j, k)][0]) + dx_c, 1e-12)
                        dY = max(0.5 * (dxyz_g[idx3(i, j - 1, k)][1] + dxyz_g[idx3(i, j + 1, k)][1]) + dy_c, 1e-12)
                        dZ = max(0.5 * (dxyz_g[idx3(i, j, k - 1)][2] + dxyz_g[idx3(i, j, k + 1)][2]) + dz_c, 1e-12)
                        ac_v = a_cur[id_c]
                        ax_m_o = 1.0 if i > 0 else 0.0
                        ax_p_o = 1.0 if i + 1 < nx3 else 0.0
                        ay_m_o = 1.0 if j > 0 else 0.0
                        ay_p_o = 1.0 if j + 1 < ny3 else 0.0
                        az_m_o = 1.0 if k > 0 else 0.0
                        az_p_o = 1.0 if k + 1 < nz3 else 0.0
                        ax_p_r = ac_v + ax_p_o * (a_cur[idx3(i + 1, j, k)] - ac_v)
                        ax_m_r = ac_v + ax_m_o * (a_cur[idx3(i - 1, j, k)] - ac_v)
                        ay_p_r = ac_v + ay_p_o * (a_cur[idx3(i, j + 1, k)] - ac_v)
                        ay_m_r = ac_v + ay_m_o * (a_cur[idx3(i, j - 1, k)] - ac_v)
                        az_p_r = ac_v + az_p_o * (a_cur[idx3(i, j, k + 1)] - ac_v)
                        az_m_r = ac_v + az_m_o * (a_cur[idx3(i, j, k - 1)] - ac_v)
                        gx = ((ax_p_r - ax_m_r) / dX) ** 2
                        gy = ((ay_p_r - ay_m_r) / dY) ** 2
                        gz_v = ((az_p_r - az_m_r) / dZ) ** 2
                        gsq[id_c] = gx + gy + gz_v
            ex = [None] * n3
            ey = [None] * n3
            ez = [None] * n3
            for i in range(nx3):
                for j in range(ny3):
                    for k in range(nz3):
                        id_c = idx3(i, j, k)
                        aL = a_cur[id_c]
                        # X east
                        aR_x = a_cur[idx3(i + 1, j, k)]
                        aLL_x = aL + (1.0 if i > 0 else 0.0) * (a_cur[idx3(i - 1, j, k)] - aL)
                        aRR_x = aR_x + (1.0 if i + 2 < nx3 else 0.0) * (a_cur[idx3(i + 2, j, k)] - aR_x)
                        ex[id_c] = cicsam_stretched_face(
                            aLL_x, aL, aR_x, aRR_x,
                            gsq[id_c], gsq[idx3(i + 1, j, k)], qx_f[id_c] * inv_n, vol_c[id_c], vol_c[idx3(i + 1, j, k)],
                            0.5 * (dxyz_g[id_c][0] + dxyz_g[idx3(i + 1, j, k)][0]), w_cic,
                        )
                        # Y east
                        aR_y = a_cur[idx3(i, j + 1, k)]
                        aLL_y = aL + (1.0 if j > 0 else 0.0) * (a_cur[idx3(i, j - 1, k)] - aL)
                        aRR_y = aR_y + (1.0 if j + 2 < ny3 else 0.0) * (a_cur[idx3(i, j + 2, k)] - aR_y)
                        ey[id_c] = cicsam_stretched_face(
                            aLL_y, aL, aR_y, aRR_y,
                            gsq[id_c], gsq[idx3(i, j + 1, k)], qy_f[id_c] * inv_n, vol_c[id_c], vol_c[idx3(i, j + 1, k)],
                            0.5 * (dxyz_g[id_c][1] + dxyz_g[idx3(i, j + 1, k)][1]), w_cic,
                        )
                        # Z east
                        aR_z = a_cur[idx3(i, j, k + 1)]
                        aLL_z = aL + (1.0 if k > 0 else 0.0) * (a_cur[idx3(i, j, k - 1)] - aL)
                        aRR_z = aR_z + (1.0 if k + 2 < nz3 else 0.0) * (a_cur[idx3(i, j, k + 2)] - aR_z)
                        ez[id_c] = cicsam_stretched_face(
                            aLL_z, aL, aR_z, aRR_z,
                            gsq[id_c], gsq[idx3(i, j, k + 1)], qz_f[id_c] * inv_n, vol_c[id_c], vol_c[idx3(i, j, k + 1)],
                            0.5 * (dxyz_g[id_c][2] + dxyz_g[idx3(i, j, k + 1)][2]), w_cic,
                        )
            r_lims = [None] * n3
            for i in range(nx3):
                for j in range(ny3):
                    for k in range(nz3):
                        id_c = idx3(i, j, k)
                        eX, wX = ex[id_c], ex[idx3(i - 1, j, k)]
                        eY, wY = ey[id_c], ey[idx3(i, j - 1, k)]
                        eZ, wZ = ez[id_c], ez[idx3(i, j, k - 1)]
                        inv_vf = 1.0 / vol_c[id_c]
                        div_u = ((eX[0] - wX[0]) + (eY[0] - wY[0]) + (eZ[0] - wZ[0])) * inv_vf
                        p_in = (max(-eX[1], 0.0) + max(wX[1], 0.0) + max(-eY[1], 0.0) + max(wY[1], 0.0) + max(-eZ[1], 0.0) + max(wZ[1], 0.0)) * inv_vf
                        p_out = (max(eX[1], 0.0) + max(-wX[1], 0.0) + max(eY[1], 0.0) + max(-wY[1], 0.0) + max(eZ[1], 0.0) + max(-wZ[1], 0.0)) * inv_vf
                        a_lo = a_cur[id_c] - div_u
                        r_lims[id_c] = (min(max(1.0 - a_lo, 0.0) / (p_in + 1e-12), 1.0), min(max(a_lo, 0.0) / (p_out + 1e-12), 1.0))
            def zflux(fp, rl, rr):
                lim = min(rl[1], rr[0]) if fp[1] >= 0.0 else min(rl[0], rr[1])
                return fp[0] + fp[1] * lim
            fx_t = [zflux(ex[idx3(i, j, k)], r_lims[idx3(i, j, k)], r_lims[idx3(i + 1, j, k)]) for i in range(nx3) for j in range(ny3) for k in range(nz3)]
            fy_t = [zflux(ey[idx3(i, j, k)], r_lims[idx3(i, j, k)], r_lims[idx3(i, j + 1, k)]) for i in range(nx3) for j in range(ny3) for k in range(nz3)]
            fz_t = [zflux(ez[idx3(i, j, k)], r_lims[idx3(i, j, k)], r_lims[idx3(i, j, k + 1)]) for i in range(nx3) for j in range(ny3) for k in range(nz3)]
            a_next = [0.0] * n3
            for i in range(nx3):
                for j in range(ny3):
                    for k in range(nz3):
                        id_c = idx3(i, j, k)
                        div_v = (fx_t[id_c] - fx_t[idx3(i - 1, j, k)]) + (fy_t[id_c] - fy_t[idx3(i, j - 1, k)]) + (fz_t[id_c] - fz_t[idx3(i, j, k - 1)])
                        a_next[id_c] = clamp(a_cur[id_c] - div_v / vol_c[id_c], 0.0, 1.0)
            a_cur = a_next
        return lap_p, a_cur

    dx_s = [0.04, 0.06, 0.09, 0.12]
    dy_s = [0.05, 0.07, 0.08, 0.10]
    dz_s = [0.02, 0.03, 0.05, 0.08]
    xs_c, ys_c, zs_c = [], [], []
    acc = 0.0
    for w in dx_s:
        xs_c.append(acc + 0.5 * w)
        acc += w
    acc = 0.0
    for w in dy_s:
        ys_c.append(acc + 0.5 * w)
        acc += w
    acc = -0.05  # z_f between k=1 and k=2 sits at z = 0.0!
    for w in dz_s:
        zs_c.append(acc + 0.5 * w)
        acc += w
    dxyz_s = [(dx_s[i], dy_s[j], dz_s[k]) for i in range(4) for j in range(4) for k in range(4)]
    gz_s = [9.81 * zs_c[k] for i in range(4) for j in range(4) for k in range(4)]
    # Test 1: Exact hydrostatic equilibrium on stretched z-grid (p_rgh = 0, u = 0 -> aNew == alpha identically!)
    alpha_hyd = [1.0 if k < 2 else 0.0 for i in range(4) for j in range(4) for k in range(4)]
    vel_zero = [(0.0, 0.0, 0.0)] * 64
    p_lin = [2.5 * xs_c[i] - 1.3 * ys_c[j] + 0.7 * zs_c[k] for i in range(4) for j in range(4) for k in range(4)]
    p_zero = [0.0] * 64
    lap0, a0_out = _eval_std30(alpha_hyd, vel_zero, p_zero, gz_s, dxyz_s, (4, 4, 4), (0.005, 0.05, 1.0))
    assert max(abs(a0_out[m] - alpha_hyd[m]) for m in range(64)) < 1e-14, "Stretched hydrostatic equilibrium failed!"
    # Test 2: Linear p_g (exact 0 interior Laplacian!) + high-speed advecting VOF droplet (exact mass conservation!)
    alpha_drop = [1.0 if (i in (1, 2) and j in (1, 2) and k < 2) else 0.0 for i in range(4) for j in range(4) for k in range(4)]
    vel_adv = [(3.2, -1.5, 0.4)] * 64
    lap1, a1_out = _eval_std30(alpha_drop, vel_adv, p_lin, gz_s, dxyz_s, (4, 4, 4), (0.006, 0.05, 1.0))
    # Verify exact 0 interior Laplacian on linear field p_lin
    for i in (1, 2):
        for j in (1, 2):
            for k in (1, 2):
                assert abs(lap1[(i * 4 + j) * 4 + k]) < 1e-12, "Stretched FV Laplacian non-zero on linear field!"
    # Verify exact machine-precision volumetric mass conservation on stretched grid
    vol_s = [d[0] * d[1] * d[2] for d in dxyz_s]
    m_before = sum(vol_s[m] * alpha_drop[m] for m in range(64))
    m_after = sum(vol_s[m] * a1_out[m] for m in range(64))
    assert abs(m_after - m_before) < 1e-14, f"Stretched VOF mass drift {abs(m_after - m_before)}"
    dims4_j = jpair(jint(4), jpair(jint(4), jint(4)))
    std30_tests = [
        {
            "in": [alpha_hyd, [j_v3(v) for v in vel_zero], p_zero, gz_s, [j_v3(d) for d in dxyz_s], dims4_j, j_v3((0.005, 0.05, 1.0))],
            "out": jpair(lap0, a0_out),
        },
        {
            "in": [alpha_drop, [j_v3(v) for v in vel_adv], p_lin, gz_s, [j_v3(d) for d in dxyz_s], dims4_j, j_v3((0.006, 0.05, 1.0))],
            "out": jpair(lap1, a1_out),
        },
    ]

    # --- std31_gcibm_stretched (`@grad` anisotropic GCIBM & stretched metrics) ---
    def _eval_std31(phi7, dists, dxyz, step_dir, pars, flags):
        phiC, phiXm, phiXp, phiYm, phiYp, phiZm, phiZp = phi7
        dXm, dXp, dYm, dYp, dZm, dZp = dists
        openXm, openXp, openYm, openYp, openZm, openZp = flags
        def axis_grad(pc, pm, pp, dm, dp, bm, bp):
            gc = (pp - pm) / max(dm + dp, 1e-12)
            if (not bm) and (not bp):
                return gc
            if bm and (not bp):
                return (pp - pc) / max(dp, 1e-12)
            if (not bm) and bp:
                return (pc - pm) / max(dm, 1e-12)
            return gc
        gx = axis_grad(phiC, phiXm, phiXp, dXm, dXp, not openXm, not openXp)
        gy = axis_grad(phiC, phiYm, phiYp, dYm, dYp, not openYm, not openYp)
        gz = axis_grad(phiC, phiZm, phiZp, dZm, dZp, not openZm, not openZp)
        inv_m = 1.0 / math.sqrt(gx * gx + gy * gy + gz * gz + 1e-12)
        nh = (gx * inv_m, gy * inv_m, gz * inv_m)
        rx, ry, rz = step_dir
        sx = dXp if rx > 0.0 else (-dXm if rx < 0.0 else 0.0)
        sy = dYp if ry > 0.0 else (-dYm if ry < 0.0 else 0.0)
        sz = dZp if rz > 0.0 else (-dZm if rz < 0.0 else 0.0)
        slen = max(abs(sx) + abs(sy) + abs(sz), 1e-12)
        dG = min(phiC + sx * nh[0] + sy * nh[1] + sz * nh[2], -0.02 * slen)
        dIp = max(-dG, phiC, pars[0] * slen)
        sh = dIp - dG
        dx_ip = sx + sh * nh[0]
        dy_ip = sy + sh * nh[1]
        dz_ip = sz + sh * nh[2]
        off = (
            clamp(dx_ip / max(dXp if dx_ip >= 0.0 else dXm, 1e-12), -1.0, 1.0),
            clamp(dy_ip / max(dYp if dy_ip >= 0.0 else dYm, 1e-12), -1.0, 1.0),
            clamp(dz_ip / max(dZp if dz_ip >= 0.0 else dZm, 1e-12), -1.0, 1.0),
        )
        g_fac = (dxyz[1] * dxyz[2]) / max(0.5 * (dxyz[0] + pars[1]) * pars[2], 1e-18)
        w_norm = abs(nh[0]) * dxyz[0] + abs(nh[1]) * dxyz[1] + abs(nh[2]) * dxyz[2]
        f_interp = (dZp * phiZm + dZm * phiZp) / max(dZm + dZp, 1e-12)
        return nh, off, (dG / dIp, g_fac + f_interp, w_norm)

    std31_cases = [
        (
            (0.012, -0.028, 0.056, 0.005, 0.021, -0.008, 0.036),
            (0.04, 0.05, 0.025, 0.03, 0.015, 0.02),
            (0.045, 0.028, 0.018),
            (-1.0, 0.0, 0.0),
            (0.55, 0.055, 0.04),
            (False, True, True, True, True, True),
        ),
        (
            (0.008, 0.025, -0.010, -0.018, 0.032, 0.004, 0.014),
            (0.06, 0.05, 0.02, 0.025, 0.012, 0.015),
            (0.055, 0.022, 0.013),
            (0.0, -1.0, 0.0),
            (0.55, 0.045, 0.03),
            (True, False, False, True, True, True),
        ),
    ]
    std31_tests = []
    for phi7, dists, dxyz_v, sdir, pars_v, flags_v in std31_cases:
        nh, off, vec3_o = _eval_std31(phi7, dists, dxyz_v, sdir, pars_v, flags_v)
        phi7_j = jpair(phi7[0], jpair(jpair(phi7[1], phi7[2]), jpair(jpair(phi7[3], phi7[4]), jpair(phi7[5], phi7[6]))))
        dists_j = jpair(jpair(dists[0], dists[1]), jpair(jpair(dists[2], dists[3]), jpair(dists[4], dists[5])))
        flags_j = jpair(jpair(flags_v[0], flags_v[1]), jpair(jpair(flags_v[2], flags_v[3]), jpair(flags_v[4], flags_v[5])))
        std31_tests.append({
            "in": [phi7_j, dists_j, j_v3(dxyz_v), j_v3(sdir), j_v3(pars_v), flags_j],
            "out": jpair(j_v3(nh), jpair(j_v3(off), j_v3(vec3_o))),
        })

    # --- std32_stretched_plic_vof: stretched-grid 3D MYC-PLIC + consistent mass-momentum transport ---
    def _build_plic32_case(wx_32, wy_32, wz_32, dx_ref_32, uniform_vel, add_div):
        nx32, ny32, nz32 = len(wx_32), len(wy_32), len(wz_32)
        d3 = (nx32, ny32, nz32)
        n32 = nx32 * ny32 * nz32
        dx_ref3 = dx_ref_32 ** 3
        ez = [[[0.06 * math.sin(0.9 * ix + 1.3 * iy + 0.5 * iz) for iz in range(nz32)] for iy in range(ny32)] for ix in range(nx32)]
        ey = [[[0.05 * math.cos(0.7 * ix - 1.1 * iy + 1.4 * iz) for iz in range(nz32)] for iy in range(ny32)] for ix in range(nx32)]
        alphas, vels, dxyz_l, vfs, op_x, op_y, op_z = [], [], [], [], [], [], []
        for ix in range(nx32):
            ixp = (ix + 1) % nx32
            for iy in range(ny32):
                iyp = (iy + 1) % ny32
                for iz in range(nz32):
                    izp = (iz + 1) % nz32
                    r = math.sqrt((ix - 1.5) ** 2 + (iy - 1.4) ** 2 + (iz - 1.6) ** 2)
                    a = pvo.clamp01(1.15 - 0.52 * r)
                    vf = 0.65 if (ix == 0 and iy == 0 and iz == 0) else 1.0
                    # Discrete curl in dimensionless V / dxRef^3 units (identically solenoidal on any stretched grid!)
                    qx = (ez[ixp][iyp][iz] - ez[ixp][iy][iz]) - (ey[ixp][iy][izp] - ey[ixp][iy][iz])
                    qy = -(ez[ixp][iyp][iz] - ez[ix][iyp][iz])
                    qz = +(ey[ixp][iy][izp] - ey[ix][iy][izp])
                    if add_div:
                        qx = 0.0 if ix == nx32 - 1 else qx + 0.012 * math.sin(ix + iy + iz)
                        ox = 0.0 if ix == nx32 - 1 else 1.0
                    else:
                        ox = 1.0
                    oy, oz = 1.0, 1.0
                    if uniform_vel:
                        v = (1.5, -0.7, 0.4)
                    else:
                        v = (
                            1.2 + 0.4 * math.sin(0.8 * ix + 0.5 * iz),
                            -0.6 + 0.3 * math.cos(0.9 * iy - 0.4 * ix),
                            0.3 + 0.5 * math.sin(0.7 * iz + 0.6 * iy),
                        )
                    alphas.append(a)
                    vels.append(v)
                    dxyz_l.append((wx_32[ix], wy_32[iy], wz_32[iz]))
                    vfs.append(vf)
                    op_x.append((ox, qx))
                    op_y.append((oy, qy))
                    op_z.append((oz, qz))

        vol_cell = [(d[0] * d[1] * d[2]) / dx_ref3 for d in dxyz_l]
        axes32 = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
        vp1 = [pvo._shift3d(vol_cell, d3, da) for da in axes32]
        max_co = 0.0
        for i in range(n32):
            max_co = max(
                max_co,
                abs(op_x[i][1]) / max(min(vol_cell[i], vp1[0][i]), 1.0e-12),
                abs(op_y[i][1]) / max(min(vol_cell[i], vp1[1][i]), 1.0e-12),
                abs(op_z[i][1]) / max(min(vol_cell[i], vp1[2][i]), 1.0e-12),
            )
        n_pairs = pvo.vof_adaptive_plic_pairs(max_co)
        inv_n = 0.5 / float(n_pairs)
        qx_s, qy_s, qz_s = pvo.vof_scale_stretched_opq_sub3(op_x, op_y, op_z, vol_cell, d3, inv_n)
        u_cap_scale = 200.0
        a_cur, v_cur = alphas, vels
        for _ in range(n_pairs):
            a1, v1 = pvo.plic_stretched_mom_wy_step_volfrac_xyz(
                a_cur, v_cur, dxyz_l, vol_cell, vfs, qx_s, qy_s, qz_s, d3, u_cap_scale, cancel_dil3=True, f32=False,
            )
            a_cur, v_cur = pvo.plic_stretched_mom_wy_step_volfrac_zyx(
                a1, v1, dxyz_l, vol_cell, vfs, qx_s, qy_s, qz_s, d3, u_cap_scale, cancel_dil3=True, f32=False,
            )
        if uniform_vel:
            max_dv = max(abs(v_cur[i][k] - vels[i][k]) for i in range(n32) for k in range(3))
            assert max_dv < 1.0e-13, f"Stretched PLIC freestream velocity drift: {max_dv}"
        if not add_div and max_co <= 0.33:
            m0 = sum(vfs[i] * vol_cell[i] * alphas[i] for i in range(n32))
            m1 = sum(vfs[i] * vol_cell[i] * a_cur[i] for i in range(n32))
            assert abs(m1 - m0) < 1.0e-13, f"Stretched PLIC mass drift: {m0} -> {m1}"
            p0 = [sum(vfs[i] * vol_cell[i] * pvo.rho_of(alphas[i]) * vels[i][c] for i in range(n32)) for c in range(3)]
            p1 = [sum(vfs[i] * vol_cell[i] * pvo.rho_of(a_cur[i]) * v_cur[i][c] for i in range(n32)) for c in range(3)]
            mom_rel = max(abs(p1[c] - p0[c]) / max(abs(p0[c]), 1.0) for c in range(3))
            assert mom_rel < 1.0e-13, f"Stretched PLIC momentum drift: {mom_rel}"
        if all(abs(d[k] - dx_ref_32) < 1.0e-15 for d in dxyz_l for k in range(3)):
            # Verify exact equivalence with non-stretched PLIC in the uniform limit!
            au0, vu0 = alphas, vels
            for _ in range(n_pairs):
                au1, vu1 = pvo.plic_mom_wy_step_volfrac_xyz(au0, vu0, vfs, qx_s, qy_s, qz_s, d3, u_cap_scale * dx_ref_32, cancel_dil3=True, f32=False)
                au0, vu0 = pvo.plic_mom_wy_step_volfrac_zyx(au1, vu1, vfs, qx_s, qy_s, qz_s, d3, u_cap_scale * dx_ref_32, cancel_dil3=True, f32=False)
            assert max(abs(a_cur[i] - au0[i]) for i in range(n32)) < 1.0e-14, "Stretched PLIC uniform-limit alpha mismatch!"
            assert max(abs(v_cur[i][k] - vu0[i][k]) for i in range(n32) for k in range(3)) < 1.0e-14, "Stretched PLIC uniform-limit vel mismatch!"
        return {
            "in": [
                alphas,
                [j_v3(v) for v in vels],
                [j_v3(d) for d in dxyz_l],
                vfs,
                [jpair(*c) for c in op_x],
                [jpair(*c) for c in op_y],
                [jpair(*c) for c in op_z],
                jpair(jint(nx32), jpair(jint(ny32), jint(nz32))),
                j_v3((dx_ref_32, u_cap_scale, 0.0)),
            ],
            "out": jpair(a_cur, [j_v3(v) for v in v_cur]),
        }

    # Verify submerged pure-liquid invariance (zero spurious cavitation) on cut-cells with D_open != 0
    _a_sub = pvo.plic_stretched_wy_step_volfrac_xyz(
        [1.0] * 8,
        [(1.0, 1.0, 1.0)] * 8,
        [1.0] * 8,
        [1.0] * 8,
        [(0.0, 0.0), (1.0, 0.12), (1.0, 0.05), (1.0, -0.08)] * 2,
        [(1.0, 0.04)] * 8,
        [(1.0, -0.03)] * 8,
        (2, 2, 2),
        cancel_dil3=True,
        f32=False,
    )
    assert all(abs(a - 1.0) < 1.0e-15 for a in _a_sub), f"Submerged cut-cell PLIC cavitated: {_a_sub}"

    std32_tests = [
        _build_plic32_case([0.05] * 4, [0.05] * 4, [0.05] * 4, 0.05, uniform_vel=False, add_div=False),
        _build_plic32_case([0.04, 0.05, 0.06, 0.07], [0.045, 0.055, 0.065, 0.075], [0.035, 0.045, 0.055, 0.065], 0.05, uniform_vel=True, add_div=False),
        _build_plic32_case([0.04, 0.05, 0.06, 0.07], [0.045, 0.055, 0.065, 0.075], [0.035, 0.045, 0.055, 0.065], 0.05, uniform_vel=False, add_div=True),
    ]

    # --- std33_hydro_shared (@grad) ---
    def _eval_std33(pt, x_g, u_body, omega, quat, wave_p, wave_ang, sdf_p, fan5):
        (amp, k), ((w_om, depth), (grav, z_pt)) = wave_p
        psi, cos_b, sin_b = wave_ang
        phi, (grad, fine_sp) = sdf_p
        (p_c, c00), ((c10, c11), (c01, eps)) = fan5
        r = (pt[0] - x_g[0], pt[1] - x_g[1], pt[2] - x_g[2])
        v_pt = (
            u_body[0] + (omega[1] * r[2] - omega[2] * r[1]),
            u_body[1] + (omega[2] * r[0] - omega[0] * r[2]),
            u_body[2] + (omega[0] * r[1] - omega[1] * r[0]),
        )
        rt = _q_rot_t(quat)
        r_pt = tuple(sum(rt[j][i] * r[j] for j in range(3)) for i in range(3))
        amp_phi = grav * amp / max(w_om, 1.0e-12)
        c_inv_den = (amp_phi * k) / (1.0 + math.exp(-2.0 * k * depth))
        fs = (amp * math.cos(psi), amp_phi * math.sin(psi))
        c_ekz = c_inv_den * math.exp(k * z_pt)
        e2kzh = math.exp(-2.0 * k * (z_pt + depth))
        uh = c_ekz * (1.0 + e2kzh) * math.cos(psi)
        uz = c_ekz * (1.0 - e2kzh) * math.sin(psi)
        v_orb = (uh * cos_b, uh * sin_b, uz)
        g2 = grad[0] ** 2 + grad[1] ** 2 + grad[2] ** 2
        if phi <= 0.0 and g2 < 0.25:
            side = 1.0 if pt[1] >= x_g[1] else -1.0
            pt_side = (pt[0], pt[1] + side * 1.5 * fine_sp[1], pt[2])
        else:
            pt_side = pt
        step = phi / max(g2, 0.25)
        pt_proj = (pt_side[0] - step * grad[0], pt_side[1] - step * grad[1], pt_side[2] - step * grad[2])
        if g2 > 1.0e-24:
            inv_m = 1.0 / math.sqrt(g2)
            n_hat = (grad[0] * inv_m, grad[1] * inv_m, grad[2] * inv_m)
        else:
            n_hat = (0.0, 0.0, 1.0)

        def _sm_inv(v, inv2e):
            t = min(1.0, max(0.0, v * inv2e + 0.5))
            return t * t * (3.0 - 2.0 * t)

        def _tri4(a, b, c, inv2e):
            return 0.25 * (
                _sm_inv((a + b + c) / 3.0, inv2e)
                + _sm_inv((2.0 / 3.0) * a + (1.0 / 6.0) * (b + c), inv2e)
                + _sm_inv((2.0 / 3.0) * b + (1.0 / 6.0) * (a + c), inv2e)
                + _sm_inv((2.0 / 3.0) * c + (1.0 / 6.0) * (a + b), inv2e)
            )

        p_min = min(p_c, c00, c10, c11, c01)
        p_max = max(p_c, c00, c10, c11, c01)
        if p_min >= eps:
            op_fan = 1.0
        elif p_max <= -eps:
            op_fan = 0.0
        else:
            inv2e = 0.5 / eps
            op_fan = 0.25 * (
                _tri4(p_c, c00, c10, inv2e)
                + _tri4(p_c, c10, c11, inv2e)
                + _tri4(p_c, c11, c01, inv2e)
                + _tri4(p_c, c01, c00, inv2e)
            )
        return (v_pt, r_pt, fs, v_orb, pt_proj, n_hat, op_fan)

    std33_cases = [
        # Smooth interior cut-face + regular normal (away from thin-hull branch)
        (
            (0.45, 0.18, -0.09),
            (0.10, 0.02, -0.03),
            (1.25, -0.15, 0.08),
            (0.14, -0.22, 0.09),
            _q_norm((0.985, 0.08, -0.11, 0.09)),
            ((0.04, 2.1), ((4.5, 1.8), (9.81, -0.12))),
            (0.73, -0.8660254037844386, 0.5),
            (0.015, ((0.22, 0.91, -0.35), (0.01, 0.01, 0.01))),
            ((0.004, -0.012), ((0.018, 0.021), (-0.006, 0.03))),
        ),
        # Interior thin-bow point triggering sideways centreplane guard (phi < 0, |grad| < 0.5)
        (
            (-0.32, 0.012, -0.14),
            (0.0, 0.0, -0.05),
            (0.85, 0.04, -0.06),
            (-0.08, 0.15, -0.05),
            _q_norm((0.992, -0.05, 0.09, -0.06)),
            ((0.03, 1.6), ((3.9, 2.4), (9.81, -0.25))),
            (1.42, -1.0, 0.0),
            (-0.008, ((0.18, 0.21, -0.14), (0.012, 0.008, 0.01))),
            ((-0.005, 0.011), ((-0.014, 0.008), (0.002, 0.025))),
        ),
    ]
    std33_tests = []
    for c33 in std33_cases:
        pt, x_g, u_body, omega, quat, wave_p, wave_ang, sdf_p, fan5 = c33
        v_pt, r_pt, fs, v_orb, pt_proj, n_hat, op_fan = _eval_std33(*c33)
        jq = jpair(jpair(quat[0], quat[1]), jpair(quat[2], quat[3]))
        jwp = jpair(jpair(wave_p[0][0], wave_p[0][1]), jpair(jpair(wave_p[1][0][0], wave_p[1][0][1]), jpair(wave_p[1][1][0], wave_p[1][1][1])))
        jsp = jpair(sdf_p[0], jpair(j_v3(sdf_p[1][0]), j_v3(sdf_p[1][1])))
        jfan = jpair(jpair(fan5[0][0], fan5[0][1]), jpair(jpair(fan5[1][0][0], fan5[1][0][1]), jpair(fan5[1][1][0], fan5[1][1][1])))
        std33_tests.append({
            "in": [j_v3(pt), j_v3(x_g), j_v3(u_body), j_v3(omega), jq, jwp, j_v3(wave_ang), jsp, jfan],
            "out": jpair(
                jpair(j_v3(v_pt), j_v3(r_pt)),
                jpair(jpair(jpair(fs[0], fs[1]), j_v3(v_orb)), jpair(jpair(j_v3(pt_proj), j_v3(n_hat)), op_fan)),
            ),
        })

    # --- std34_sdf_thin_helpers (primal) ---
    std34_cases = [
        # (uCoord, nAxis, hint, minPt, maxPt, bPt, segJ, ((phi, fcM), (dN, rawOpen)))
        (4.28, 16, 4, (-1.0, 0.0, -0.5), (1.0, 0.5, 0.2), (0.2, 0.1, -0.1), 0, ((0.02, -0.002), (0.05, 0.65))),
        (5.12, 16, 4, (-1.0, 0.0, -0.5), (1.0, 0.5, 0.2), (1.2, 0.1, -0.1), 1, ((0.02, 0.008), (0.05, 0.72))),
        (2.85, 16, 4, (-1.0, 0.0, -0.5), (1.0, 0.5, 0.2), (0.0, 0.5, 0.2), 2, ((0.02, 0.030), (0.05, 0.80))),
        (11.40, 16, 3, (-1.0, 0.0, -0.5), (1.0, 0.5, 0.2), (-1.1, 0.0, 0.0), 3, ((-0.01, -0.005), (0.05, 0.40))),
    ]
    std34_tests = []
    for u_c, n_ax, hint, min_p, max_p, b_p, seg_j, ((phi_s, fc_m), (d_n, raw_op)) in std34_cases:
        max_idx = n_ax - 1
        u_cl = min(max(u_c, 0.0), float(max_idx))
        i_node = min(max_idx, int(math.floor(u_cl + 0.5)))
        s = u_cl - i_node
        w = (0.5 * (0.5 - s) ** 2, 0.75 - s * s, 0.5 * (0.5 + s) ** 2)
        inside = (
            min_p[0] <= b_p[0] <= max_p[0]
            and min_p[1] <= b_p[1] <= max_p[1]
            and min_p[2] <= b_p[2] <= max_p[2]
        )
        s_off = (-0.33333334, -0.16666667, 0.16666667, 0.33333334)[seg_j]
        s_dist = 0.33333334 if seg_j in (0, 3) else 0.16666667
        skip = not (phi_s > 0.0 and fc_m > 0.0 and fc_m <= 1.45 * s_dist * d_n)
        op_s = 0.0 if (phi_s > 0.0 and fc_m <= 0.0) else raw_op
        std34_tests.append({
            "in": [
                u_c,
                jint(n_ax),
                jint(hint),
                j_v3(min_p),
                j_v3(max_p),
                j_v3(b_p),
                jint(seg_j),
                jpair(jpair(phi_s, fc_m), jpair(d_n, raw_op)),
            ],
            "out": jpair(
                jpair(jint(i_node + 1), j_v3(w)),
                jpair(jpair(inside, skip), jpair(s_off, jpair(s_dist, op_s))),
            ),
        })

    # --- std35_stokes2_wheeler (@grad) ---
    def _eval_std35(wave_p, wave_ang):
        (amp, k), ((w_om, depth), (grav, z_pt)) = wave_p
        psi, cos_b, sin_b = wave_ang
        c1, s1 = math.cos(psi), math.sin(psi)
        c2, s2 = 2.0 * c1 * c1 - 1.0, 2.0 * s1 * c1
        kh = max(k * depth, 0.0)
        e = math.exp(-2.0 * kh)
        om_e = max(1.0 - e, 0.35)
        om_e2 = om_e * om_e
        c_eta2 = (1.0 + e) * (1.0 + e * (4.0 + e)) / (2.0 * om_e * om_e2)
        c_phi2 = 3.0 * e * (1.0 + e * e) / (om_e2 * om_e2)
        a2 = amp * amp
        amp_phi1 = grav * amp / max(w_om, 1.0e-12)
        eta = amp * c1 + c_eta2 * k * a2 * c2
        phi_s = amp_phi1 * s1 + w_om * a2 * (0.5 + c_phi2) * s2
        h_pos = max(depth, 1.0e-6)
        denom = max(h_pos + eta, 0.1 * h_pos)
        zp = min(max((z_pt - eta) * h_pos / denom, -h_pos), 0.0)
        ekz = math.exp(k * zp)
        e2kzh = math.exp(-2.0 * k * max(zp + depth, 0.0))
        c1_scale = (amp_phi1 * k) / (1.0 + e)
        uh1 = c1_scale * ekz * (1.0 + e2kzh) * c1
        uz1 = c1_scale * ekz * (1.0 - e2kzh) * s1
        c2_scale = 6.0 * k * w_om * a2 * e / (om_e2 * om_e2)
        uh2 = c2_scale * (ekz * ekz) * (1.0 + e2kzh * e2kzh) * c2
        uz2 = c2_scale * (ekz * ekz) * (1.0 - e2kzh * e2kzh) * s2
        uh, uz = uh1 + uh2, uz1 + uz2
        return zp, (eta, phi_s), (uh * cos_b, uh * sin_b, uz)

    std35_cases = [
        # Deep-water oblique wave, sub-surface point
        (((0.08, 1.8), ((math.sqrt(9.81 * 1.8 * math.tanh(1.8 * 6.0)), 6.0), (9.81, -0.35))), (0.55, math.cos(0.4), math.sin(0.4))),
        # Intermediate-depth steep wave (`kh = 1.2`), point inside crest (`z = +0.02 < eta`)
        (((0.09, 1.2), ((math.sqrt(9.81 * 1.2 * math.tanh(1.2)), 1.0), (9.81, 0.02))), (0.20, -1.0, 0.0)),
        # Intermediate-depth trough (`z = -0.55`)
        (((0.06, 1.5), ((math.sqrt(9.81 * 1.5 * math.tanh(1.5 * 0.9)), 0.9), (9.81, -0.55))), (2.35, 0.6, -0.8)),
    ]
    std35_tests = []
    for wave_p, wave_ang in std35_cases:
        zp, fs, v_orb = _eval_std35(wave_p, wave_ang)
        jwp = jpair(jpair(wave_p[0][0], wave_p[0][1]), jpair(jpair(wave_p[1][0][0], wave_p[1][0][1]), jpair(wave_p[1][1][0], wave_p[1][1][1])))
        std35_tests.append({
            "in": [jwp, j_v3(wave_ang)],
            "out": jpair(zp, jpair(jpair(fs[0], fs[1]), j_v3(v_orb))),
        })

    # --- std36_apg_wall_law (@grad) ---
    import apg_wall_oracle as awo

    # Scaled with nu_mol >= 1e-4 (preserving the exact dimensionless y+ and p+ = nu*alphaP/uTau^3
    # regimes) so G4 central-FD step h = 1e-7 has (h/nu_mol)^2 <= 1e-6 truncation error.
    # Covers exact ZPG (`alphaP == 0.0` — smooth C-infinity @grad right through zero!),
    # moderate APG, strong FPG, viscous-sublayer Couette-Poiseuille, and strict Stratford separation.
    std36_cases = [
        # Exact ZPG (`alphaP == 0.0`, smooth non-zero @grad d(uTau)/d(alphaP) < 0!)
        (1.8, 0.20, 1.0e-4, 0.0),
        # Moderate APG in log layer (reduces uTau vs ZPG)
        (1.8, 0.20, 1.0e-4, 0.025),
        # Favorable PG in log layer (increases uTau vs ZPG)
        (1.8, 0.20, 1.0e-4, -0.020),
        # Viscous-sublayer Couette-Poiseuille APG (y+ ~ 2.5)
        (0.08, 0.004, 2.0e-4, 0.50),
        # Strictly separated Stratford branch (`uTan < uSep`: uTau == 0, smooth bounded nuT > 0)
        (0.40, 0.20, 1.0e-4, 0.50),
    ]
    std36_tests = []
    for u_t, y_w, nu_m, ap in std36_cases:
        (ut, nut), (yp, up) = awo.spalding_apg_wall_law_py(u_t, y_w, nu_m, ap, tol=1.0e-11)
        std36_tests.append({
            "in": [jpair(jpair(u_t, y_w), jpair(nu_m, ap))],
            "out": jpair(jpair(ut, nut), jpair(yp, up)),
        })

    # --- std37_stretched_csf_hf (@grad): non-uniform 3x3 HF curvature + stretched CSF face flux ---
    import stretched_csf_oracle as scsf

    def _paraboloid_3x3(hu_l, hu_r, hv_l, hv_r, a_uu, b_uv, c_vv, d_u, e_v):
        us = (-hu_l, 0.0, hu_r)
        vs = (-hv_l, 0.0, hv_r)
        rows = []
        for u in us:
            rows.append(tuple(0.5 * a_uu * u * u + b_uv * u * v + 0.5 * c_vv * v * v + d_u * u + e_v * v for v in vs))
        return tuple(rows)

    std37_cases = [
        # 1) Anisotropic stretched tilted paraboloid (huL!=huR, hvL!=hvR, nonzero H_uv), active sigma > 0, both masked
        (
            _paraboloid_3x3(0.018, 0.026, 0.012, 0.019, -3.5, 1.4, -2.2, 0.35, -0.25),
            ((0.018, 0.026), ((0.012, 0.019), 0.012)),
            ((0.82, 0.18), ((0.45, 0.38), (125.0, 108.0))),
            ((-1.2, -1.0), ((4.2, 1.0), (3.6, 1.0))),
            ((0.016, 0.024), ((0.0004, 1.0), (0.002, 0.0728))),
        ),
        # 2) Concave-up bubble cap (kappa < 0), one-sided left interface mask, active sigma
        (
            _paraboloid_3x3(0.025, 0.015, 0.022, 0.014, 4.0, -0.9, 3.0, -0.18, 0.22),
            ((0.025, 0.015), ((0.022, 0.014), 0.014)),
            ((0.15, 0.90), ((-0.30, -0.22), (80.0, 95.0))),
            ((-0.8, -0.6), ((-5.4, 1.0), (0.0, 0.0))),
            ((0.020, 0.012), ((0.0003, 0.85), (0.0015, 0.0728))),
        ),
        # 3) Uniform-limit sphere cap, one-sided right interface mask, disabled sigma < 0 (smooth interior of sigma <= 0 guard)
        (
            _paraboloid_3x3(0.020, 0.020, 0.020, 0.020, -2.5, 0.0, -2.5, 0.0, 0.0),
            ((0.020, 0.020), ((0.020, 0.020), 0.020)),
            ((0.65, 0.35), ((0.20, 0.25), (102.0, 99.0))),
            ((-0.5, -0.5), ((0.0, 0.0), (2.5, 1.0))),
            ((0.020, 0.020), ((0.0004, 1.0), (0.002, -0.02))),
        ),
    ]
    std37_tests = []
    for idx35, (h_rows, sp_uv, f_a, f_b, f_c) in enumerate(std37_cases):
        (r_m, r_0, r_p) = h_rows
        ((hu_l, hu_r), ((hv_l, hv_r), d_min)) = sp_uv
        ((a_l, a_r), ((vel_l, vel_r), (p_l, p_r))) = f_a
        ((gz_l, gz_r), ((k_l, m_l), (k_r, m_r))) = f_b
        ((d_l, d_r), ((area_f, open_vof), (dt_proj, sigma))) = f_c
        k_hf = scsf.csf_stretched_hf_curv_3x3_py(
            r_m[0], r_m[1], r_m[2],
            r_0[0], r_0[1], r_0[2],
            r_p[0], r_p[1], r_p[2],
            hu_l, hu_r, hv_l, hv_r, d_min,
        )
        # Verify exact analytical quadratic curvature identity on Case 1
        if idx35 == 0:
            a_uu, b_uv, c_vv, d_u, e_v = -3.5, 1.4, -2.2, 0.35, -0.25
            k_exact = -((a_uu * (1.0 + e_v * e_v) + c_vv * (1.0 + d_u * d_u) - 2.0 * d_u * e_v * b_uv) / ((1.0 + d_u * d_u + e_v * e_v) ** 1.5))
            assert abs(k_hf - k_exact) < 1.0e-13, f"Exact stretched HF paraboloid mismatch: {k_hf} vs {k_exact}"
        k_face = scsf.csf_stretched_face_curv_py(k_l, m_l, k_r, m_r, d_l, d_r)
        q_csf = scsf.projected_stretched_face_flux_full_csf_py(
            a_l, a_r, vel_l, vel_r, p_l, p_r, gz_l, gz_r,
            k_l, m_l, k_r, m_r,
            d_l, d_r, area_f, open_vof, dt_proj, d_min, sigma,
        )
        std37_tests.append({
            "in": [
                jpair(j_v3(r_m), jpair(j_v3(r_0), j_v3(r_p))),
                jpair(jpair(hu_l, hu_r), jpair(jpair(hv_l, hv_r), d_min)),
                jpair(jpair(a_l, a_r), jpair(jpair(vel_l, vel_r), jpair(p_l, p_r))),
                jpair(jpair(gz_l, gz_r), jpair(jpair(k_l, m_l), jpair(k_r, m_r))),
                jpair(jpair(d_l, d_r), jpair(jpair(area_f, open_vof), jpair(dt_proj, sigma))),
            ],
            "out": jpair(k_hf, jpair(k_face, q_csf)),
        })


    # 38. std38_sa_des_step: Spalart-Allmaras (1994) vorticity + DES-97 + Devolder (2017) buoyancy + M-matrix transport
    def _eval_std38_py(gu, nu_t, nu_mol, da_dz, inv_rho, trans_pos, trans_diag, fs_damp, ddes2, dvol2, dt, wall_nut, nu_cap):
        w1 = (gu[1][0] - gu[0][1]) ** 2
        w2 = (gu[2][0] - gu[0][2]) ** 2
        w3 = (gu[2][1] - gu[1][2]) ** 2
        om2 = w1 + w2 + w3
        n2_buoy = (9.81 * 998.8 * inv_rho) * max(0.0, -da_dz)
        om2_eff = max(0.0, om2 - n2_buoy / 0.85)
        om_mag = math.sqrt(om2_eff + 1e-12)
        nu_p = max(0.0, nu_t)
        chi = nu_p / max(nu_mol, 1e-12)
        ft2 = 1.2 * math.exp(-0.5 * min(chi * chi, 50.0))
        prod_rate = 0.1355 * (1.0 - ft2) * om_mag * fs_damp
        dest_rate = ((3.2391 / (0.65 * 0.65)) / max(ddes2, 1e-12)) * nu_p
        nu_raw = (nu_p + dt * (max(0.0, prod_rate) * nu_p + max(0.0, trans_pos))) / (
            1.0 + dt * (max(0.0, -prod_rate) + dest_rate + max(0.0, trans_diag))
        )
        s2_v = (
            2.0 * (gu[0][0] ** 2 + gu[1][1] ** 2 + gu[2][2] ** 2)
            + (gu[1][0] + gu[0][1]) ** 2
            + (gu[2][0] + gu[0][2]) ** 2
            + (gu[2][1] + gu[1][2]) ** 2
        )
        f_rot = min(1.0, om2_eff / (s2_v + 1e-12))
        nu_vr = dvol2 * vreman_ratio_py(gu) * f_rot
        sgs_fl = min(max(1e-6, max(nu_vr, wall_nut) * fs_damp), nu_cap)
        nu_new = min(max(nu_raw, sgs_fl), nu_cap)
        return om_mag, nu_new

    std38_cases = [
        # 1. Single-phase turbulent shear + anisotropic stretched cell (dDes2 = 1.6e-3 > dVol2 = 4e-4) + M-matrix transport
        (((0.0, 25.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)), 2e-4, 1e-6, 0.5, 1e-3, 1.5e-2, 50.0, 1.0, 1.6e-3, 4e-4, 1e-3, 0.0, 0.03),
        # 2. Pure irrotational gravity wave (symmetric gradU => vortOmega2 == 0, strain > 0 => zero production & zero Vreman floor!)
        (((2.5, 0.0, 1.8), (0.0, 0.0, 0.0), (1.8, 0.0, -2.5)), 2e-5, 1e-6, 0.5, 1e-3, 1.0e-4, 5.0, 1.0, 4e-4, 4e-4, 1e-3, 0.0, 0.03),
        # 3. Stably stratified air-water free surface (dAlphaDz < 0, Ri_g >> 0.85 => Devolder buoyancy kills om_mag!)
        (((0.0, 0.0, 4.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)), 2e-5, 2e-6, -20.0, 2e-3, 1.0e-4, 5.0, 0.88, 4e-4, 4e-4, 1e-3, 0.0, 0.03),
        # 4. Overturning breaking wave crest (dAlphaDz > 0 => zero buoyancy suppression, full shear production)
        (((0.5, 1.0, 12.0), (-0.5, 0.2, 1.5), (1.0, -0.8, -0.7)), 1e-4, 2e-6, +15.0, 2e-3, 5.0e-4, 5.0, 0.80, 4e-4, 4e-4, 1e-3, 0.0, 0.03),
        # 5. Low-Re_t rank-1 laminar air shear (chi = 0.4 < 0.604 => ft2 > 1 relaminarization sink active, nuVreman = 0, wallNuT = 0)
        (((0.0, 15.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)), 6e-6, 1.5e-5, 0.5, 1.0 / 1.2, 3.0e-5, 5.0, 1.0, 4e-4, 4e-4, 5e-3, 0.0, 0.03),
        # 6. Wall-adjacent boundary layer cell where Spalding wallNuT dominates both nuRaw and nuVreman
        (((0.2, 6.0, -0.4), (0.1, -0.1, 0.5), (0.3, -0.2, -0.1)), 6e-6, 1.5e-5, 0.5, 1.0 / 1.2, 3.0e-5, 5.0, 0.90, 4e-4, 4e-4, 1e-3, 5.0e-5, 0.03),
    ]
    std38_tests = []
    for idx35, c35 in enumerate(std38_cases):
        gu, nu_t, nu_mol, da_dz, inv_rho, t_pos, t_diag, fs_damp, ddes2, dvol2, dt, wall_nut, nu_cap = c35
        om_o, nu_o = _eval_std38_py(*c35)
        if idx35 == 1:
            assert om_o < 2e-6 and nu_o < nu_t, f"Irrotational wave must decay, got om={om_o}, nu={nu_o}"
        if idx35 == 2:
            assert om_o < 2e-6, f"Stably stratified interface must suppress vorticity, got {om_o}"
        if idx35 == 3:
            assert om_o > 10.0, f"Overturning crest must keep full vorticity, got {om_o}"
        if idx35 == 4:
            assert 1e-6 < nu_o < nu_t, f"Laminar air ft2>1 sink must actively decay nu_t, got nu_o={nu_o} vs nu_t={nu_t}"
        if idx35 == 5:
            assert abs(nu_o - wall_nut * fs_damp) < 1e-12, f"Wall floor must dominate Case 6, got {nu_o} vs {wall_nut * fs_damp}"
        std38_tests.append({
            "in": [
                j_m3(gu),
                jpair(jpair(nu_t, nu_mol), jpair(da_dz, inv_rho)),
                jpair(jpair(t_pos, t_diag), jpair(fs_damp, dvol2)),
                jpair(jpair(dt, wall_nut), jpair(nu_cap, ddes2)),
            ],
            "out": jpair(om_o, nu_o),
        })

    # 39. std39_vreman_aniso (@grad): Lagrange-identity scale-normalized Vreman (2004) Eq. (6)
    std39_cases = [
        ([[0.0, 2.5, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], (0.04, 0.02, 0.01), 0.036),  # pure shear -> ~0
        ([[1.2, -0.4, 0.3], [0.5, -0.8, 0.2], [-0.2, 0.6, -0.4]], (0.05, 0.05, 0.05), 0.036),  # uniform exact match
        ([[1.2, -0.4, 0.3], [0.5, -0.8, 0.2], [-0.2, 0.6, -0.4]], (0.06, 0.025, 0.008), 0.036),  # stretched AR=7.5
        ([[1e4, -5e3, 2e3], [3e3, -8e3, 1e3], [-1e3, 4e3, -2e3]], (0.02, 0.01, 0.005), 0.025),  # large |gradU| scale-norm
    ]
    std39_tests = []
    for gu39, dc39, cv39 in std39_cases:
        vr39 = vreman_ratio_py(gu39)
        va39 = vreman_aniso_nu_sgs_py(gu39, dc39, cv39)
        std39_tests.append({
            "in": [j_m3(gu39), j_v3(dc39), cv39],
            "out": jpair(vr39, va39),
        })
    assert abs(
        vreman_aniso_nu_sgs_py(std39_cases[1][0], (0.05, 0.05, 0.05), 0.036)
        - 0.05 * 0.05 * vreman_ratio_py(std39_cases[1][0])
    ) < 1e-14

    # --- std40_vertical_eddy_damping (@grad) ---
    std40_cases = [
        # (rho, beam, draft, sigma, u_fwd, c_speed, r_x, dx, w_body, q_body)
        (1000.0, 1.019, 0.342, 0.96, 2.205, 1.0, 1.20, 0.18, 0.15, -0.04),     # KCS full bilge section
        (1000.0, 0.300, 0.1875, 0.667, 1.085, 1.0, -0.80, 0.075, -0.08, 0.05), # Wigley slender parabolic
        (1025.0, 20.0, 5.0, 0.985, 6.0, 1.0, -18.0, 2.5, 0.40, 0.03),          # full-scale container ship
        (1000.0, 0.731, 0.342, 0.78, 2.205, 0.75, 2.20, 0.18, -0.12, -0.02),   # shoulder transition
    ]
    std40_tests = []
    for rho_v, bm_v, dr_v, sig_v, u_v, cs_v, rx_v, dx_v, wb_v, qb_v in std40_cases:
        cd_v = rd.heave_section_eddy_cd(bm_v, dr_v, sig_v)
        bl_p, bq_p = rd.heave_section_visc_coeffs(rho_v, bm_v, dr_v, sig_v, u_v, c_speed=cs_v)
        fz_v, my_v = rd.heave_pitch_section_force_moment(wb_v, qb_v, rx_v, bl_p * dx_v, bq_p * dx_v)
        inp40 = jpair(
            jpair(jpair(rho_v, bm_v), jpair(dr_v, sig_v)),
            jpair(jpair(u_v, cs_v), jpair(jpair(rx_v, dx_v), jpair(wb_v, qb_v))),
        )
        out40 = jpair(jpair(cd_v, jpair(bl_p, bq_p)), jpair(fz_v, my_v))
        std40_tests.append({"in": [inp40], "out": out40})

    # 41. std41_spalding_slip_frac (@grad): exact Spalding-consistent tangential ghost slip fraction
    def spalding_slip_frac_py(u_tan: float, y_wall: float, nu_mol: float, kappa: float = 0.41, e_const: float = 9.8) -> float:
        if u_tan <= 0.0:
            return 0.0
        rey = u_tan * y_wall / nu_mol
        # Solve u+ * y+(u+) = rey via Newton in F64
        u = math.sqrt(rey) if rey < 20.0 else max(1.0, math.log(1.0 + e_const * rey) / kappa)
        for _ in range(30):
            ku = kappa * u
            exc = math.exp(ku) - 1.0 - ku - 0.5 * ku * ku - (ku ** 3) / 6.0
            dexc = kappa * (math.exp(ku) - 1.0 - ku - 0.5 * ku * ku)
            yp = u + exc / e_const
            dyp = 1.0 + dexc / e_const
            g = u * yp - rey
            dg = yp + u * dyp
            du = g / dg
            u = max(0.0, u - du)
            if abs(du) <= 1e-14 * max(1.0, u):
                break
        ku = kappa * u
        yp = u + (math.exp(ku) - 1.0 - ku - 0.5 * ku * ku - (ku ** 3) / 6.0) / e_const
        dyp = 1.0 + kappa * (math.exp(ku) - 1.0 - ku - 0.5 * ku * ku) / e_const
        return max(0.0, min(1.0, 1.0 - yp / (u * dyp)))

    std41_cases = [
        (0.03, 0.05, 1.0e-3),  # viscous sublayer (Re_y = 1.5, y+ ~ 1.2 -> slipFrac ~ 0)
        (0.50, 0.25, 1.0e-3),  # buffer layer (Re_y = 125, y+ ~ 13)
        (3.00, 2.00, 1.0e-3),  # log layer (Re_y = 6000, y+ ~ 310)
        (15.0, 10.0, 1.0e-3),  # high-Re hull log layer (Re_y = 1.5e5, y+ ~ 5700)
    ]
    std41_tests = []
    for u_t41, y_w41, nu_41 in std41_cases:
        sf41 = spalding_slip_frac_py(u_t41, y_w41, nu_41)
        std41_tests.append({"in": [u_t41, y_w41, nu_41], "out": sf41})
    assert std41_tests[0]["out"] < 1e-3, f"sublayer must recover no-slip, got {std41_tests[0]['out']}"
    assert 0.85 < std41_tests[3]["out"] < 0.96, f"high-Re log layer slipFrac out of range: {std41_tests[3]['out']}"


    problems = [
        {"id": "std1_math_transcend", "max_dispatches": 1, "max_w_dyn": 385.0, "tests": std1_tests},
        {"id": "std2_vec_quat", "max_dispatches": 1, "max_w_dyn": 560.0, "tests": std2_tests},
        {"id": "std3_stencil_nbr6", "max_dispatches": 2, "max_w_dyn": 50.0, "tests": [{"in": [grid, dims_j], "out": lap}]},
        {"id": "std4_pegasus_root", "max_dispatches": 1, "max_w_dyn": 2190.0, "tests": std4_tests},
        {"id": "std5_waves_stokes", "max_dispatches": 1, "max_w_dyn": 565.0, "tests": std5_tests},
        {"id": "std7_turbulence_sgs", "max_dispatches": 1, "max_w_dyn": 1825.0, "tests": std7_tests},
        {"id": "std8_vof_lbm", "max_dispatches": 1, "max_w_dyn": 1440.0, "tests": std8_tests},
        {"id": "std9_math_edges", "max_dispatches": 1, "max_w_dyn": 115.0, "tests": std9_tests},
        {"id": "std10_pegasus_bracket", "max_dispatches": 1, "max_w_dyn": 160.0, "tests": std10_tests},
        {"id": "std11_waves_ext", "max_dispatches": 1, "max_w_dyn": 1735.0, "tests": std11_tests},
        {"id": "std12_turbulence_vreman_ratio", "max_dispatches": 1, "max_w_dyn": 650.0, "tests": std12_tests},
        {"id": "std13_vof_flux_helpers", "max_dispatches": 1, "max_w_dyn": 900.0, "tests": std13_tests},
        {
            "id": "std14_vof_mules_grid",
            "max_dispatches": 7,
            "max_w_dyn": 1720.0,
            "tests": [
                {
                    "in": [alphas_g, [j_v3(v) for v in vel_g], dims_j],
                    "out": jpair([jpair(*r) for r in r_lims_g], div_g),
                }
            ],
        },
        {"id": "std15_lbm_collide", "max_dispatches": 1, "max_w_dyn": 2860.0, "tests": std15_tests},
        {
            "id": "std16_lbm_stream3d",
            "max_dispatches": 3,
            "max_w_dyn": 925.0,
            "tests": [
                {
                    "in": [[jpair(r, j_v3(u)) for r, u in init_mom], dims_j],
                    "out": [jpair(r, j_v3(u)) for r, u in streamed_mom],
                }
            ],
        },
        {"id": "std17_stencil_zero_halo", "max_dispatches": 2, "max_w_dyn": 65.0, "tests": [{"in": [grid, dims_j], "out": zero_halo_out}]},
        {
            "id": "std18_cutcell_ops",
            "max_dispatches": 9,
            "max_w_dyn": 2810.0,
            "tests": [
                {
                    "in": [
                        [jint(t) for t in bc_tag_g],
                        chi_g,
                        alpha_cc,
                        [j_v3(v) for v in vel_cc],
                        p_cc,
                        z_rel_cc,
                        sponge_w_cc,
                        dims_j,
                    ],
                    "out": cut_out,
                }
            ],
        },
        {"id": "std19_rigid6dof", "max_dispatches": 1, "max_w_dyn": 20620.0, "tests": std19_tests},
        {"id": "std20_spalding_wall_law", "max_dispatches": 1, "max_w_dyn": 2645.0, "tests": std20_tests},
        {"id": "std21_cutcell_mg_sized", "max_dispatches": 177, "max_w_dyn": 2840.0, "tests": std21_tests},
        {"id": "std22_kw_sst", "max_dispatches": 1, "max_w_dyn": 2470.0, "tests": std22_tests},
        {"id": "std23_plic_vof", "max_dispatches": 13, "max_w_dyn": 9350.0, "tests": std23_tests},
        {"id": "std24_roll_damping", "max_dispatches": 1, "max_w_dyn": 4775.0, "tests": std24_tests},
        {"id": "std25_roll_damping_bk_speed", "max_dispatches": 1, "max_w_dyn": 2650.0, "tests": std25_tests},
        {"id": "std26_cav_schnerr_sauer", "max_dispatches": 1, "max_w_dyn": 1825.0, "tests": std26_tests},
        {"id": "std27_cav_mules_nonsol", "max_dispatches": 6, "max_w_dyn": 2450.0, "tests": std27_tests},
        {"id": "std28_gcibm", "max_dispatches": 1, "max_w_dyn": 840.0, "tests": std28_tests},
        {"id": "std29_gcibm_trilin", "max_dispatches": 1, "max_w_dyn": 680.0, "tests": std29_tests},
        {"id": "std30_stretched_cutcell", "max_dispatches": 28, "max_w_dyn": 8000.0, "tests": std30_tests},
        {"id": "std31_gcibm_stretched", "max_dispatches": 1, "max_w_dyn": 1200.0, "tests": std31_tests},
        {"id": "std32_stretched_plic_vof", "max_dispatches": 32, "max_w_dyn": 23500.0, "tests": std32_tests},
        {"id": "std33_hydro_shared", "max_dispatches": 1, "max_w_dyn": 2500.0, "tests": std33_tests},
        {"id": "std34_sdf_thin_helpers", "max_dispatches": 1, "max_w_dyn": 300.0, "tests": std34_tests},
        {"id": "std35_stokes2_wheeler", "max_dispatches": 1, "max_w_dyn": 950.0, "tests": std35_tests},
        {"id": "std36_apg_wall_law", "max_dispatches": 1, "max_w_dyn": 18000.0, "tests": std36_tests},
        {"id": "std37_stretched_csf_hf", "max_dispatches": 1, "max_w_dyn": 1300.0, "tests": std37_tests},
        {"id": "std38_sa_des_step", "max_dispatches": 1, "max_w_dyn": 1100.0, "tests": std38_tests},
        {"id": "std39_vreman_aniso", "max_dispatches": 1, "max_w_dyn": 1050.0, "tests": std39_tests},
        {"id": "std40_vertical_eddy_damping", "max_dispatches": 1, "max_w_dyn": 950.0, "tests": std40_tests},
        {"id": "std41_spalding_slip_frac", "max_dispatches": 1, "max_w_dyn": 1550.0, "tests": std41_tests},
    ]

    total_vecs = sum(len(p["tests"]) for p in problems)
    out_path = os.path.join(ROOT, "stdlib", "problems.json")
    with open(out_path, "w") as f:
        json.dump(problems, f, indent=2)
    print(f"Wrote {out_path} ({len(problems)} stdlib verification kernels, {total_vecs} test vectors).")


if __name__ == "__main__":
    main()
