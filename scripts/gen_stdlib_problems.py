#!/usr/bin/env python3
"""Generates deterministic 64-bit reference test fixtures (`stdlib/problems.json`) for `stdlib/tests.lam`."""
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import gen_lam_kochin as gk
import gen_lam_seakeeping as gsk
import gen_lam_interfoam as gif
import gen_froude_problems as gfr


def jint(n):
    return {"int": int(n)}


def jpair(a, b):
    return {"pair": [a, b]}


def j_v3(v):
    return jpair(float(v[0]), jpair(float(v[1]), float(v[2])))


def j_m3(m):
    return jpair(j_v3(m[0]), jpair(j_v3(m[1]), j_v3(m[2])))


def softplus_min_py(a, b, tau):
    u = (a - b) / tau
    if u < -20.0:
        sp = 0.0
    elif u > 20.0:
        sp = u
    else:
        sp = math.log(1.0 + math.exp(u))
    return a - tau * sp


def smooth5_py(t):
    c = min(max(t, 0.0), 1.0)
    return c * c * c * (c * (c * 6.0 - 15.0) + 10.0)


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

    h11, h12, h13 = a11 * inv_a0, a12 * inv_a0, a13 * inv_a0
    h21, h22, h23 = a21 * inv_a0, a22 * inv_a0, a23 * inv_a0
    h31, h32, h33 = a31 * inv_a0, a32 * inv_a0, a33 * inv_a0

    b11 = h11 * h11 + h21 * h21 + h31 * h31
    b22 = h12 * h12 + h22 * h22 + h32 * h32
    b33 = h13 * h13 + h23 * h23 + h33 * h33
    b12 = h11 * h12 + h21 * h22 + h31 * h32
    b13 = h11 * h13 + h21 * h23 + h31 * h33
    b23 = h12 * h13 + h22 * h23 + h32 * h33
    b_beta = max(0.0, (b11 * b22 - b12 * b12) + (b11 * b33 - b13 * b13) + (b22 * b33 - b23 * b23))
    nu_vreman_unit = a0 * math.sqrt(b_beta)

    o12 = h12 + h21
    o13 = h13 + h31
    o23 = h23 + h32
    s2 = max(0.0, h11 * h11 + h22 * h22 + h33 * h33 + 0.5 * (o12 * o12 + o13 * o13 + o23 * o23))

    m11 = h11 * h11 + h21 * h12 + h31 * h13
    m22 = h12 * h21 + h22 * h22 + h32 * h23
    m33 = h13 * h31 + h23 * h32 + h33 * h33
    m12 = h11 * h21 + h21 * h22 + h31 * h23
    m21 = h12 * h11 + h22 * h12 + h32 * h13
    m13 = h11 * h31 + h21 * h32 + h31 * h33
    m31 = h13 * h11 + h23 * h12 + h33 * h13
    m23 = h12 * h31 + h22 * h32 + h32 * h33
    m32 = h13 * h21 + h23 * h22 + h33 * h23

    sd12 = 0.5 * (m12 + m21)
    sd13 = 0.5 * (m13 + m31)
    sd23 = 0.5 * (m23 + m32)
    tr3 = (m11 + m22 + m33) / 3.0
    sd11 = m11 - tr3
    sd22 = m22 - tr3
    sd33 = m33 - tr3

    d4 = max(0.0, sd11 * sd11 + sd22 * sd22 + sd33 * sd33 + 2.0 * (sd12 * sd12 + sd13 * sd13 + sd23 * sd23))
    sqrt_d4 = math.sqrt(d4)
    num_w = d4 * sqrt_d4
    den_w = s2 * s2 * math.sqrt(s2) + d4 * math.sqrt(sqrt_d4) + 1e-12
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


def main():
    # 1. std1_math_transcend: ((x_ln, (y_at, x_at)), ((a_sp, b_sp, tau_sp), (t_sm, (h_a, h_b))))
    x_ln, y_at, x_at = 2.718281828, -0.75, -1.25
    a_sp, b_sp, tau_sp = 0.052, 0.048, 0.002
    t_sm, h_a, h_b = 0.35, 1.5e-3, 4.5e-3
    in1 = jpair(
        jpair(x_ln, jpair(y_at, x_at)),
        jpair(jpair(a_sp, jpair(b_sp, tau_sp)), jpair(t_sm, jpair(h_a, h_b))),
    )
    out1 = jpair(
        jpair(math.log(x_ln), math.atan2(y_at, x_at)),
        jpair(
            gfr.softplus_min(a_sp, b_sp, tau_sp),
            jpair(smooth5_py(t_sm), (2.0 * h_a * h_b) / (h_a + h_b + 1e-12)),
        ),
    )

    # 2. std2_vec_quat: ((z1, z2), (((v_a, v_b), v_p), quat4))
    z1, z2 = (1.25, -0.5), (-0.4, 0.8)
    zc_mul = (z1[0] * z2[0] - z1[1] * z2[1], z1[0] * z2[1] + z1[1] * z2[0])
    zc_exp = (math.exp(z1[0]) * math.cos(z1[1]), math.exp(z1[0]) * math.sin(z1[1]))
    va, vb, vp = (1.5, -2.0, 0.75), (-0.5, 1.25, 2.0), (2.0, -1.0, 0.5)
    vcross = (
        va[1] * vb[2] - va[2] * vb[1],
        va[2] * vb[0] - va[0] * vb[2],
        va[0] * vb[1] - va[1] * vb[0],
    )
    vdot = sum(a * b for a, b in zip(va, vb))
    qw, qx, qy, qz = gsk.euler_zyx_to_quat(0.25, -0.15, 0.4)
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
                def g(x, y, z):
                    return grid[((x % nx) * ny + (y % ny)) * nz + (z % nz)]
                c = g(ix, iy, iz)
                s6 = (
                    g(ix - 1, iy, iz) + g(ix + 1, iy, iz)
                    + g(ix, iy - 1, iz) + g(ix, iy + 1, iz)
                    + g(ix, iy, iz - 1) + g(ix, iy, iz + 1)
                )
                lap.append(s6 - 6.0 * c)

    # 4. std4_pegasus_root: x^3 - 2*x - 5 = 0 on [1.0, 3.0] -> Wallis root 2.0945514815423265
    in4 = jpair(jpair(1.0, -6.0), jpair(jpair(3.0, 16.0), 5.0))
    out4 = 2.0945514815423265

    # 5. std5_waves_stokes: ((nu, (sig, h_len)), ((cos_psi, (amp, wk)), ((z, eta), (wk, depth))))
    nu, sig, h_len = 0.25, 0.6, 0.8
    kap = nu + sig * sig
    kx = math.sqrt(nu) * math.sqrt(kap)
    ky = sig * math.sqrt(kap)
    lam_w = math.sqrt(kap) / math.sqrt(nu)
    h_tr = gk.hollow_transfer(kx, h_len)

    cos_psi, amp, wk, z_pt, depth = 0.6, 0.08, 2.2, -0.12, 1.2
    eta = amp * cos_psi + 0.5 * wk * (amp * amp) * (2.0 * cos_psi * cos_psi - 1.0)
    z_eff = min(z_pt - eta, 0.0)
    sz = min(max(z_eff + depth, 0.0), depth)
    ep = math.exp(wk * (sz - depth))
    em = math.exp(-wk * (sz + depth))
    e0 = math.exp(-2.0 * max(wk * depth, 0.05))
    ch_pr = (ep + em) / (1.0 + e0)
    den_sh = max(1.0 - e0, 1e-6)
    hyp_vel = ((ep + em) / den_sh, (ep - em) / den_sh)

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

    # 6. std6_panels_bem
    quad = [[-0.5, -0.4, -0.3], [0.5, -0.4, -0.3], [0.5, 0.4, -0.2], [-0.5, 0.4, -0.2]]
    q9 = gk.quad_gauss9_one(quad, gk.GL9, 0.0)
    pgeom_quad = quad
    centroid = [0.0, 0.0, -0.25]
    normal = [0.0, -0.12403473458920847, 0.9922778767136677]
    area = 0.806225774829855
    char_len = math.sqrt(area)
    pt_eval = [0.15, -0.1, -0.85]
    sd = gfr.quad_source_doublet(pt_eval, pgeom_quad, centroid, normal, area, char_len, False)
    fr2 = 0.36
    fw = (1.0 - fr2) / (1.0 + fr2)

    in6 = jpair(
        jpair(
            jpair(j_v3(quad[0]), jpair(j_v3(quad[1]), jpair(j_v3(quad[2]), j_v3(quad[3])))),
            jpair([j_v3(g) for g in gk.GL9], 0.0),
        ),
        jpair(
            jpair(
                j_v3(pt_eval),
                jpair(
                    jpair(
                        jpair(j_v3(quad[0]), jpair(j_v3(quad[1]), jpair(j_v3(quad[2]), j_v3(quad[3])))),
                        jpair(j_v3(centroid), jpair(j_v3(normal), jpair(area, char_len))),
                    ),
                    True,
                ),
            ),
            fr2,
        ),
    )
    out6 = jpair(
        [jpair(g[0], jpair(g[1], jpair(g[2], g[3]))) for g in q9],
        jpair(jpair(sd[0], sd[1]), fw),
    )

    # 7. std7_turbulence_sgs: SA eddy visc, strain_s2, and Vreman/WALE SGS (pure shear vs 3D strain)
    nu_tilde, nu_0 = 4.0e-5, 1.0e-5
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
    sgs_shear = vreman_wale_sgs_py(pure_shear, (0.07225, 0.0))
    sgs_3d = vreman_wale_sgs_py(g_rows, (0.07225, 0.106))

    def make_in7(grad_m, cw):
        return jpair(
            jpair(nu_tilde, nu_0),
            jpair(j_m3(g_rows), jpair(j_m3(grad_m), jpair(cw[0], cw[1]))),
        )

    def make_out7(sgs_res):
        return jpair(nu_t, jpair(s2, jpair(jpair(sgs_res[0][0], sgs_res[0][1]), sgs_res[1])))

    # 8. std8_vof_lbm: EOS, CICSAM flux, Zalesak R+/R-, and D3Q19 eq -> moments round-trip
    alpha = 0.65
    mu_v = gif.mu_of(alpha)
    rho_v = gif.rho_of(alpha)
    a_ll, a_l, a_r, a_rr = 0.95, 0.72, 0.22, 0.02
    gsq_l, gsq_r, phi_lam, w_cic = 0.18, 0.20, 0.12, 1.0
    # Exact match with cicsam_face_flux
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

    div_upw, p_in, p_out = -0.04, 0.35, 0.50
    a_low = alpha - div_upw
    rp = min(1.0, max(0.0, 1.0 - a_low) / (p_in + 1e-12))
    rm = min(1.0, max(0.0, a_low) / (p_out + 1e-12))

    rho_lbm, u_lbm = 1.04, (0.08, -0.03, 0.05)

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

    # 9. std9_spalding_wall_law: Spalding (1961) law-of-the-wall across viscous sublayer, buffer, and log-law regimes
    #    (scaled with nu_mol >= 1e-4 so G4 central-FD step h = 1e-7 has (h/nu_mol)^2 <= 1e-6 truncation error)
    wall_cases = [
        # (vel, wall_normal, y_wall, nu_mol, y_plus_probe)
        ((0.02, 0.005, 0.01), (0.0, 0.0, 1.0), 0.05, 1.0e-3, 1.2),                  # viscous sublayer (y+ ~ 1.0)
        ((0.18, -0.04, 0.03), (0.1, -0.2, 0.97467943448), 0.12, 1.0e-4, 15.0),      # buffer layer (y+ ~ 15)
        ((1.85, 0.25, -0.15), (-0.15, 0.05, 0.9874208829), 0.8, 1.0e-4, 250.0),     # log-law (y+ ~ 700)
        ((0.82, -0.08, 0.06), (0.0, 0.0, 1.0), 15.0, 1.87e-4, 120.0),               # high-Re log-law (Re_y ~ 6.6e4)
    ]
    std9_tests = []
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
        std9_tests.append({
            "in": [jpair(jpair(j_v3(vel), j_v3(nrm)), jpair(yw, jpair(nm, ypp)))],
            "out": jpair(jpair(jpair(ut, nut), jpair(yp, up)), uinv),
        })

    problems = [
        {"id": "std1_math_transcend", "tests": [{"in": [in1], "out": out1}]},
        {"id": "std2_vec_quat", "tests": [{"in": [in2], "out": out2}]},
        {"id": "std3_stencil_nbr6", "tests": [{"in": [grid, jpair(jint(nx), jpair(jint(ny), jint(nz)))], "out": lap}]},
        {"id": "std4_pegasus_root", "tests": [{"in": [in4], "out": out4}]},
        {"id": "std5_waves_stokes", "tests": [{"in": [in5], "out": out5}]},
        {"id": "std6_panels_bem", "tests": [{"in": [in6], "out": out6}]},
        {
            "id": "std7_turbulence_sgs",
            "tests": [
                {"in": [make_in7(pure_shear, (0.07225, 0.0))], "out": make_out7(sgs_shear)},
                {"in": [make_in7(g_rows, (0.07225, 0.106))], "out": make_out7(sgs_3d)},
            ],
        },
        {"id": "std8_vof_lbm", "tests": [{"in": [in8], "out": out8}]},
        {"id": "std9_spalding_wall_law", "tests": std9_tests},
    ]

    out_path = os.path.join(ROOT, "stdlib", "problems.json")
    with open(out_path, "w") as f:
        json.dump(problems, f, indent=2)
    print(f"Wrote {out_path} ({len(problems)} stdlib verification problems).")


if __name__ == "__main__":
    main()
