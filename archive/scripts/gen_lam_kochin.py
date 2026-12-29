#!/usr/bin/env python3
"""
Exact reference oracle & fixture generator for Chine's 3D Kochin Wave-Resistance & Kelvin Free-Surface
Wake Subsystem (`Chine/Sources/ChineKernels/Kochin.swift` + `MetalPanelKernels.swift:kochinPanelKernel`).

Generates:
1. `lam_kochin/problems.json`: 5 progressive milestones (k1..k5) for Laminate agent authoring & compression.
2. Full-scale realistic 3D hydrofoil-assisted boat mesh benchmark datasets (256 curved 3D body panels,
   32 lifting-foil wake segments, 1,024 wave-number modes, and 4,096 Kelvin free-surface field points)
   for head-to-head benchmarking between Chine (Swift Release + MLX Metal GPU + GCD) and Laminate (C99 + Metal).
"""
import cmath
import json
import math
import os
import random
import struct

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PI = 3.141592653589793
DEPTH_CUTOFF = -45.0


def gl_3x3_grid():
    s = math.sqrt(3.0 / 5.0)
    g1d = [-s, 0.0, s]
    w1d = [5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0]
    grid = []
    for i in range(3):
        for j in range(3):
            grid.append([g1d[i], g1d[j], w1d[i] * w1d[j]])
    return grid


GL9 = gl_3x3_grid()


def v3_add(a, b):
    return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]


def v3_sub(a, b):
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]


def v3_scale(s, a):
    return [s * a[0], s * a[1], s * a[2]]


def v3_cross(a, b):
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]


def v3_norm_sq(a):
    return a[0] * a[0] + a[1] * a[1] + a[2] * a[2]


def quad_gauss9_one(quad, gl_grid, surface_z):
    p0, p1, p2, p3 = quad
    pts = []
    raw_w = []
    sum_w = 0.0
    for xi, eta, w2d in gl_grid:
        n0 = 0.25 * (1.0 - xi) * (1.0 - eta)
        n1 = 0.25 * (1.0 + xi) * (1.0 - eta)
        n2 = 0.25 * (1.0 + xi) * (1.0 + eta)
        n3 = 0.25 * (1.0 - xi) * (1.0 + eta)
        pt = [
            n0 * p0[c] + n1 * p1[c] + n2 * p2[c] + n3 * p3[c]
            for c in range(3)
        ]
        qz_clamped = min(pt[2] - surface_z, 0.0)
        pts.append([pt[0], pt[1], qz_clamped])

        dxi = [
            0.25 * ((1.0 - eta) * (p1[c] - p0[c]) + (1.0 + eta) * (p2[c] - p3[c]))
            for c in range(3)
        ]
        deta = [
            0.25 * ((1.0 - xi) * (p3[c] - p0[c]) + (1.0 + xi) * (p2[c] - p1[c]))
            for c in range(3)
        ]
        jac = math.sqrt(v3_norm_sq(v3_cross(dxi, deta)) + 1e-30)
        rw = jac * w2d
        raw_w.append(rw)
        sum_w += rw
    inv_sum = 1.0 / max(sum_w, 1e-20)
    return [[pts[g][0], pts[g][1], pts[g][2], raw_w[g] * inv_sum] for g in range(9)]


def hollow_transfer(kx, hollow_len):
    beta = 0.5 * kx * hollow_len
    if abs(beta) < 0.20:
        b2 = beta * beta
        amp = 1.0 - b2 * (0.1 - b2 * ((1.0 / 280.0) - b2 * (1.0 / 15120.0)))
    else:
        amp = 3.0 * (math.sin(beta) - beta * math.cos(beta)) / (beta * beta * beta)
    return [amp, -beta]


def segment_phase_transform(pa, pb, kx, ky, kappa, sign):
    xa, ya, za = pa
    xb, yb, zb = pb
    re_a = za * kappa
    re_b = zb * kappa
    d_re = re_b - re_a
    im_a = -(xa * kx + sign * ya * ky)
    im_b = -(xb * kx + sign * yb * ky)
    d_im = im_b - im_a
    mag2 = d_re * d_re + d_im * d_im
    # Same series as `segPhaseTaylor` in stdlib/waves.lam: e^mid * (1 + d^2/24 + d^4/1920)
    if mag2 < 1e-4:
        d2 = complex(d_re, d_im) ** 2
        z = cmath.exp(complex(0.5 * (re_a + re_b), 0.5 * (im_a + im_b))) * (1.0 + d2 / 24.0 + d2 * d2 / 1920.0)
        return [z.real, z.imag]
    exp_a = math.exp(re_a)
    exp_b = math.exp(re_b)
    num_re = exp_b * math.cos(im_b) - exp_a * math.cos(im_a)
    num_im = exp_b * math.sin(im_b) - exp_a * math.sin(im_a)
    return [
        (num_re * d_re + num_im * d_im) / mag2,
        (num_im * d_re - num_re * d_im) / mag2,
    ]


def kochin_mode(body_panels, wake_segs, params, sig):
    nu, tr_weight, hollow_len = params
    kappa = nu + sig * sig
    sqrt_nu = math.sqrt(nu)
    sqrt_kap = math.sqrt(kappa)
    lam = sqrt_kap / sqrt_nu
    s_tan = sig / sqrt_nu
    kx = sqrt_nu * sqrt_kap
    ky = sig * sqrt_kap
    h_amp, h_phase = hollow_transfer(kx, hollow_len)

    acc_p_re, acc_p_im = 0.0, 0.0
    acc_m_re, acc_m_im = 0.0, 0.0

    for coeffs, quad9 in body_panels:
        a_sig, a_mu_nx, a_mu_ny, a_mu_nz, tr_mask = coeffs
        is_tr = tr_mask > 0.5
        tr_scale = (tr_weight * h_amp) if is_tr else 1.0
        phase_shift = h_phase if is_tr else 0.0

        c_re = a_sig * tr_scale - a_mu_nz * kappa
        c_im_x = a_mu_nx * kx
        c_im_y = a_mu_ny * ky

        ip_re = ip_im = im_re = im_im = 0.0
        for qx, qy, qz, qw in quad9:
            arg_z = qz * kappa
            if arg_z <= DEPTH_CUTOFF:
                continue
            wq = qw * math.exp(arg_z)
            px = qx * kx - phase_shift
            py = qy * ky
            ph_p = -px - py
            ph_m = -px + py
            ip_re += wq * math.cos(ph_p)
            ip_im += wq * math.sin(ph_p)
            im_re += wq * math.cos(ph_m)
            im_im += wq * math.sin(ph_m)

        cp_im = c_im_x + c_im_y
        cm_im = c_im_x - c_im_y
        acc_p_re += c_re * ip_re - cp_im * ip_im
        acc_p_im += c_re * ip_im + cp_im * ip_re
        acc_m_re += c_re * im_re - cm_im * im_im
        acc_m_im += c_re * im_im + cm_im * im_re

    z_cut = DEPTH_CUTOFF / max(kappa, 1e-18)
    for pa, pb, g_ny_nz in wake_segs:
        if max(pa[2], pb[2]) <= z_cut:
            continue
        gw_ny, gw_nz = g_ny_nz
        term_z = lam * gw_nz
        term_yp = s_tan * gw_ny
        ep_re, ep_im = segment_phase_transform(pa, pb, kx, ky, kappa, 1.0)
        em_re, em_im = segment_phase_transform(pa, pb, kx, ky, kappa, -1.0)
        term_ym = -term_yp
        acc_p_re += term_yp * ep_re - term_z * ep_im
        acc_p_im += term_yp * ep_im + term_z * ep_re
        acc_m_re += term_ym * em_re - term_z * em_im
        acc_m_im += term_ym * em_im + term_z * em_re

    return [[acc_p_re, acc_p_im], [acc_m_re, acc_m_im]]


def kochin_spectrum(body_panels, wake_segs, params, sigma_nodes):
    return [kochin_mode(body_panels, wake_segs, params, s) for s in sigma_nodes]


def wave_resistance(body_panels, wake_segs, wave_params, sigma_weights):
    (vel, rho, grav), (tr_w, hollow_len, y_sym) = wave_params
    nu = grav / (vel * vel)
    sqrt_nu = math.sqrt(nu)
    sigmas = [sw[0] for sw in sigma_weights]
    spec = kochin_spectrum(body_panels, wake_segs, [nu, tr_w, hollow_len], sigmas)
    integral = 0.0
    for m, (sig, w) in enumerate(sigma_weights):
        (bp_re, bp_im), (bm_re, bm_im) = spec[m]
        kappa = nu + sig * sig
        lam = math.sqrt(kappa / nu)
        if y_sym:
            bt_re = bp_re + bm_re
            bt_im = bp_im + bm_im
            integrand = bt_re * bt_re + bt_im * bt_im
        else:
            integrand = 0.5 * (bp_re * bp_re + bp_im * bp_im + bm_re * bm_re + bm_im * bm_im)
        integral += integrand * lam * w
    v2 = vel * vel
    return rho * (grav * grav) / (PI * (v2 * v2) * sqrt_nu) * integral


def kelvin_wake_field(spectrum, sigma_weights, wake_params, xy_points):
    (vel, grav), (k_cap, x_src_mean, y_sym) = wake_params
    nu = grav / (vel * vel)
    sqrt_nu = math.sqrt(nu)
    pref = grav / (PI * vel * vel * vel * sqrt_nu)

    modes = []
    for m, (sig, raw_w) in enumerate(sigma_weights):
        kap = nu + sig * sig
        lam = math.sqrt(kap / nu)
        kx = math.sqrt(nu * kap)
        ky = sig * math.sqrt(kap)
        ratio = kap / k_cap
        r2 = ratio * ratio
        w_eff = raw_w * math.exp(-r2 * r2)
        (bp_re, bp_im), (bm_re, bm_im) = spectrum[m]
        if y_sym:
            s_re = bp_re + bm_re
            s_im = bp_im + bm_im
            bp_re, bp_im, bm_re, bm_im = s_re, s_im, s_re, s_im
        modes.append((kx, ky, lam * w_eff, bp_re, bp_im, bm_re, bm_im))

    out = []
    for x, y in xy_points:
        u_arg = max(-40.0, min(40.0, -4.0 * (x - x_src_mean)))
        env = 1.0 / (1.0 + math.exp(u_arg))
        acc = 0.0
        for kx, ky, lw, bp_re, bp_im, bm_re, bm_im in modes:
            px = x * kx
            py = y * ky
            pp = px + py
            pm = px - py
            tp = bp_re * math.cos(pp) - bp_im * math.sin(pp)
            tm = bm_re * math.cos(pm) - bm_im * math.sin(pm)
            acc += (tp + tm) * lw
        out.append(env * pref * acc)
    return out


# =============================================================================
# JSON Helpers & Synthetic Realistic 3D Hydrofoil-Craft Mesh Generator
# =============================================================================

def jpair(a, b):
    return {"pair": [a, b]}


def jtuple(items):
    return {"tuple": list(items)}


def jquad(q):
    return jtuple([jtuple(pt) for pt in q])


def jgl_grid(grid):
    return [jtuple(g) for g in grid]


def jquad9(q9):
    return [jtuple(g) for g in q9]


def jbody_panel(coeffs, q9):
    return jpair(jtuple(coeffs), jquad9(q9))


def jwake_seg(pa, pb, g_ny_nz):
    return jtuple([jtuple(pa), jtuple(pb), jpair(g_ny_nz[0], g_ny_nz[1])])


def jspec_item(item):
    return jpair(jpair(item[0][0], item[0][1]), jpair(item[1][0], item[1][1]))


def make_hydrofoil_craft_fixture(n_u_hull=16, n_v_hull=10, n_foil_span=12, n_foil_chord=8, surface_z=0.0):
    """
    Builds a realistic 3D hydrofoil-assisted boat mesh:
    - Starboard demihull (n_u_hull * n_v_hull = 160 curved panels, with stern row marked transom)
    - Submerged cambered main + aft hydrofoils (n_foil_span * n_foil_chord = 96 panels -> 256 total body panels!)
    - 32 trailing-edge horseshoe wake segments (main + aft hydrofoil trailing edges)
    """
    rng = random.Random(42)
    L = 8.0
    B_half = 0.95
    draft = 0.42

    def hull_pt(iu, iv):
        u = iu / n_u_hull  # 0 (transom x=0) .. 1 (bow x=L)
        v = iv / n_v_hull  # 0 (keel) .. 1 (waterline)
        x = u * L
        taper = math.sin(0.5 * PI * (1.0 - 0.82 * u * u))
        y = B_half * taper * (v ** 0.72)
        z_keel = -draft * (1.0 - 0.55 * (u ** 3))
        z = z_keel * (1.0 - v * v)
        return [x, y, z]

    quads = []
    coeffs_list = []

    # 160 hull panels
    for iu in range(n_u_hull):
        for iv in range(n_v_hull):
            p0 = hull_pt(iu, iv)
            p1 = hull_pt(iu + 1, iv)
            p2 = hull_pt(iu + 1, iv + 1)
            p3 = hull_pt(iu, iv + 1)
            q = [p0, p1, p2, p3]
            d1 = v3_sub(p2, p0)
            d2 = v3_sub(p3, p1)
            cr = v3_cross(d1, d2)
            area = 0.5 * math.sqrt(v3_norm_sq(cr))
            n_unit = v3_scale(1.0 / max(2.0 * area, 1e-12), cr)
            u_mid = (iu + 0.5) / n_u_hull
            sigma = -0.35 * n_unit[0] * (1.0 - 0.3 * u_mid) + 0.02 * rng.uniform(-1, 1)
            mu = 0.0  # open hull patch doubletMask = 0, matching Kochin.swift:204
            tr_mask = 1.0 if iu == 0 else 0.0
            quads.append(q)
            coeffs_list.append([
                area * sigma,
                area * mu * n_unit[0],
                area * mu * n_unit[1],
                area * mu * n_unit[2],
                tr_mask,
            ])

    # 96 submerged hydrofoil panels (closed lifting wing: doubletMask = 1!)
    for ic in range(n_foil_chord):
        for ispan in range(n_foil_span):
            foil_x0 = 2.6 if ic < 4 else 6.1
            c_loc = (ic % 4) / 4.0
            c_next = ((ic % 4) + 1) / 4.0
            chord = 0.32
            y0 = 0.05 + 0.75 * (ispan / n_foil_span)
            y1 = 0.05 + 0.75 * ((ispan + 1) / n_foil_span)
            z_depth = -0.68
            cam0 = 0.028 * math.sin(PI * c_loc)
            cam1 = 0.028 * math.sin(PI * c_next)
            p0 = [foil_x0 + c_loc * chord, y0, z_depth + cam0 - 0.04 * y0]
            p1 = [foil_x0 + c_next * chord, y0, z_depth + cam1 - 0.04 * y0]
            p2 = [foil_x0 + c_next * chord, y1, z_depth + cam1 - 0.04 * y1]
            p3 = [foil_x0 + c_loc * chord, y1, z_depth + cam0 - 0.04 * y1]
            q = [p0, p1, p2, p3]
            cr = v3_cross(v3_sub(p2, p0), v3_sub(p3, p1))
            area = 0.5 * math.sqrt(v3_norm_sq(cr))
            n_unit = v3_scale(1.0 / max(2.0 * area, 1e-12), cr)
            sigma = 0.08 * (0.5 - c_loc)
            mu = 0.42 * (1.0 - 0.4 * (y0 / 0.85) ** 2) * (0.3 + 0.7 * c_loc)
            quads.append(q)
            coeffs_list.append([
                area * sigma,
                area * mu * n_unit[0],
                area * mu * n_unit[1],
                area * mu * n_unit[2],
                0.0,
            ])

    assert len(quads) == 256
    quad9_list = [quad_gauss9_one(q, GL9, surface_z) for q in quads]
    body_panels = list(zip(coeffs_list, quad9_list))

    # 32 trailing-edge lifting-foil wake segments (16 main foil + 16 aft foil)
    wakes = []
    for f_idx, x_te in enumerate([2.92, 6.42]):
        for k in range(16):
            ya = 0.05 + 0.75 * (k / 16.0)
            yb = 0.05 + 0.75 * ((k + 1) / 16.0)
            za = -0.68 - 0.04 * ya
            zb = -0.68 - 0.04 * yb
            ds = math.hypot(yb - ya, zb - za)
            ny = -(zb - za) / ds
            nz = (yb - ya) / ds
            circ = (0.55 if f_idx == 0 else 0.32) * math.sqrt(max(1.0 - ((k + 0.5) / 16.0) ** 2, 0.02))
            gw_ds = circ * ds
            wakes.append(([x_te, ya, za], [x_te, yb, zb], [gw_ds * ny, gw_ds * nz]))

    return quads, coeffs_list, body_panels, wakes


def main():
    out_dir = os.path.join(ROOT, "archive", "lam_kochin")
    os.makedirs(out_dir, exist_ok=True)

    quads_full, coeffs_full, body_full, wakes_full = make_hydrofoil_craft_fixture()

    # Small subset (6 panels, 4 wakes, 8 sigma modes, 12 wake field points) for fast milestone unit tests
    sub_idx = [0, 5, 42, 110, 165, 220]
    quads_sub = [quads_full[i] for i in sub_idx]
    body_sub = [body_full[i] for i in sub_idx]
    wakes_sub = [wakes_full[0], wakes_full[5], wakes_full[17], wakes_full[25]]

    sig_w_sub = [
        [0.08, 0.09],
        [0.25, 0.18],
        [0.55, 0.32],
        [0.95, 0.45],
        [1.50, 0.60],
        [2.30, 0.85],
        [3.40, 1.20],
        [5.00, 1.80],
    ]
    sigs_sub = [sw[0] for sw in sig_w_sub]

    vel = 7.5
    rho = 1025.0
    grav = 9.80665
    nu = grav / (vel * vel)
    tr_w = 0.85
    hollow_len = 0.65

    spec_sub_1 = kochin_spectrum(body_sub, wakes_sub, [nu, tr_w, hollow_len], sigs_sub)
    spec_sub_2 = kochin_spectrum(body_sub, wakes_sub, [grav / (5.2 * 5.2), 1.0, 0.0], sigs_sub)

    xy_sub = [
        [-4.0, 0.3], [-2.5, 0.8], [-1.0, 1.4], [0.5, 0.2],
        [2.0, 0.6], [3.5, 1.1], [5.0, 1.8], [6.5, 0.4],
        [8.0, 0.9], [10.0, 1.5], [12.0, 2.5], [15.0, 3.2],
    ]

    problems = [
        {
            "id": "k1_quad_gauss9",
            "title": "3D Curved Quad 3x3 Gauss-Legendre Surface Quadrature",
            "effect": "quads gl_grid surface_z -- prepared_quads",
            "description": (
                "Given an array of 3D quadrilateral panels `quads` (each a 4-tuple `(p0, (p1, (p2, p3)))` of 3-tuples `(x, (y, z))`), "
                "the 9-point 2D Gauss-Legendre reference grid `gl_grid = [ (xi, (eta, w2d)), ... ]`, and `surface_z`: "
                "map over `quads` (1 GPU thread per panel!) and `gl_grid` to compute bilinear shape points "
                "`q = n0*p0 + n1*p1 + n2*p2 + n3*p3` with `qz = min(q.z - surface_z, 0.0)` (`n0 = 0.25*(1-xi)*(1-eta)`, "
                "`n1 = 0.25*(1+xi)*(1-eta)`, `n2 = 0.25*(1+xi)*(1+eta)`, `n3 = 0.25*(1-xi)*(1+eta)`), surface tangents "
                "`dXi = 0.25*((1-eta)*(p1-p0) + (1+eta)*(p2-p3))` and `dEta = 0.25*((1-xi)*(p3-p0) + (1+xi)*(p2-p1))`, "
                "raw weight `rw = w2d * sqrt(|dXi x dEta|^2 + 1e-30)`, and normalized weights `qw = rw / max(sum(rw), 1e-20)`. "
                "Return `[ [ (qx, (qy, (qz, qw))), ... ], ... ]`."
            ),
            "max_dispatches": 2,
            "max_w_dyn": 3325,
            "tests": [
                {
                    "in": [[jquad(q) for q in quads_sub], jgl_grid(GL9), 0.0],
                    "out": [jquad9(quad_gauss9_one(q, GL9, 0.0)) for q in quads_sub],
                },
                {
                    "in": [[jquad(q) for q in quads_sub[:3]], jgl_grid(GL9), -0.15],
                    "out": [jquad9(quad_gauss9_one(q, GL9, -0.15)) for q in quads_sub[:3]],
                },
            ],
        },
        {
            "id": "k2_hollow_and_segment",
            "title": "Transom Hollow Transfer & 3D Wake-Segment Complex Phase Transform",
            "effect": "pa pb wave_k hollow_len -- ((h_amp, h_phase), ((ep_re, ep_im), (em_re, em_im)))",
            "description": (
                "Given 3D wake endpoints `pa = (xa, (ya, za))`, `pb = (xb, (yb, zb))`, wave vector `wave_k = (kx, (ky, kappa))`, "
                "and `hollow_len`:\n"
                "1. Transom hollow transfer: `beta = 0.5 * kx * hollow_len`. If `|beta| < 0.20`, "
                "`h_amp = 1.0 - b2*(0.1 - b2*((1.0/280.0) - b2*(1.0/15120.0)))` (`b2 = beta^2`), else "
                "`3.0*(sin(beta) - beta*cos(beta)) / beta^3`; `h_phase = -beta`.\n"
                "2. Complex segment Fourier-Laplace transform for `sign = +1.0` (`ep`) and `sign = -1.0` (`em`): "
                "`reA = za*kappa`, `reB = zb*kappa`, `dRe = reB - reA`, `imA = -(xa*kx + sign*ya*ky)`, "
                "`imB = -(xb*kx + sign*yb*ky)`, `dIm = imB - imA`, `mag2 = dRe^2 + dIm^2`. "
                "If `mag2 < 1e-4`, return `exp(0.5*(reA+reB)) * (cos(0.5*(imA+imB)), sin(0.5*(imA+imB))) * (1 + d^2/24 + d^4/1920)` "
                "(complex product, `d = (dRe, dIm)`); "
                "else with `num = exp(reB)*(cos(imB), sin(imB)) - exp(reA)*(cos(imA), sin(imA))`, return "
                "`((numRe*dRe + numIm*dIm)/mag2, (numIm*dRe - numRe*dIm)/mag2)`."
            ),
            "max_dispatches": 1,
            "max_w_dyn": 840,
            "tests": [
                {
                    "in": [jtuple([2.9, 0.1, -0.6]), jtuple([2.9, 0.25, -0.62]), jtuple([0.18, 0.12, 0.22]), 0.4],
                    "out": jpair(
                        jpair(*hollow_transfer(0.18, 0.4)),
                        jpair(
                            jpair(*segment_phase_transform([2.9, 0.1, -0.6], [2.9, 0.25, -0.62], 0.18, 0.12, 0.22, 1.0)),
                            jpair(*segment_phase_transform([2.9, 0.1, -0.6], [2.9, 0.25, -0.62], 0.18, 0.12, 0.22, -1.0)),
                        ),
                    ),
                },
                {
                    "in": [jtuple([6.4, 0.4, -0.7]), jtuple([6.4, 0.4001, -0.70005]), jtuple([1.6, 2.1, 3.8]), 0.85],
                    "out": jpair(
                        jpair(*hollow_transfer(1.6, 0.85)),
                        jpair(
                            jpair(*segment_phase_transform([6.4, 0.4, -0.7], [6.4, 0.4001, -0.70005], 1.6, 2.1, 3.8, 1.0)),
                            jpair(*segment_phase_transform([6.4, 0.4, -0.7], [6.4, 0.4001, -0.70005], 1.6, 2.1, 3.8, -1.0)),
                        ),
                    ),
                },
                {
                    "in": [jtuple([1.2, 0.05, -0.3]), jtuple([1.5, 0.45, -0.55]), jtuple([0.85, 0.65, 1.1]), 0.0],
                    "out": jpair(
                        jpair(*hollow_transfer(0.85, 0.0)),
                        jpair(
                            jpair(*segment_phase_transform([1.2, 0.05, -0.3], [1.5, 0.45, -0.55], 0.85, 0.65, 1.1, 1.0)),
                            jpair(*segment_phase_transform([1.2, 0.05, -0.3], [1.5, 0.45, -0.55], 0.85, 0.65, 1.1, -1.0)),
                        ),
                    ),
                },
            ],
        },
        {
            "id": "k3_kochin_spectrum",
            "title": "Parallel 3D Body-Panel + Lifting-Wake Kochin Wave Spectrum (Metal GPU Kernel)",
            "effect": "body_panels wake_segs params sigma_nodes -- [ ((bp_re, bp_im), (bm_re, bm_im)), ... ]",
            "description": (
                "Given `body_panels = [ ((a_sig, (a_mu_nx, (a_mu_ny, (a_mu_nz, tr_mask)))), quad9), ... ]`, "
                "`wake_segs = [ (pa, (pb, (gw_ny, gw_nz))), ... ]`, `params = (nu, (tr_weight, hollow_len))`, "
                "and `sigma_nodes = [ sig_0, ... ]`: map across `sigma_nodes` at top level (1 GPU thread per wave mode!). "
                "For each `sig`: `kappa = nu + sig^2`, `lam = sqrt(kappa/nu)`, `s_tan = sig/sqrt(nu)`, `kx = sqrt(nu*kappa)`, "
                "`ky = sig*sqrt(kappa)`, `(h_amp, h_phase) = hollow_transfer(kx, hollow_len)`.\n"
                "- Sum body panels: `is_tr = tr_mask > 0.5`, `tr_scale = is_tr ? (tr_weight*h_amp) : 1.0`, "
                "`phase_shift = is_tr ? h_phase : 0.0`, `c_re = a_sig*tr_scale - a_mu_nz*kappa`, `c_im_x = a_mu_nx*kx`, "
                "`c_im_y = a_mu_ny*ky`. Over `quad9`: if `qz*kappa > -45.0`, `wq = qw*exp(qz*kappa)`, `px = qx*kx - phase_shift`, "
                "`py = qy*ky`, accumulate `ip += wq*(cos(-px-py), sin(-px-py))` and `im += wq*(cos(-px+py), sin(-px+py))`; "
                "then `cp_im = c_im_x + c_im_y`, `cm_im = c_im_x - c_im_y`, add `(c_re*ip_re - cp_im*ip_im, c_re*ip_im + cp_im*ip_re)` "
                "to `bp` and `(c_re*im_re - cm_im*im_im, c_re*im_im + cm_im*im_re)` to `bm`.\n"
                "- Sum wake segments: if `max(za, zb)*kappa > -45.0`, with `term_z = lam*gw_nz`, `term_yp = s_tan*gw_ny`, "
                "`term_ym = -term_yp`, and `(ep, em)` from segment phase transform, add "
                "`(term_yp*ep_re - term_z*ep_im, term_yp*ep_im + term_z*ep_re)` to `bp` and "
                "`(term_ym*em_re - term_z*em_im, term_ym*em_im + term_z*em_re)` to `bm`."
            ),
            "max_dispatches": 8,
            "max_w_dyn": 13055,
            "tests": [
                {
                    "in": [
                        [jbody_panel(c, q9) for c, q9 in body_sub],
                        [jwake_seg(*w) for w in wakes_sub],
                        jtuple([nu, tr_w, hollow_len]),
                        sigs_sub,
                    ],
                    "out": [jspec_item(it) for it in spec_sub_1],
                },
                {
                    "in": [
                        [jbody_panel(c, q9) for c, q9 in body_sub],
                        [jwake_seg(*w) for w in wakes_sub],
                        jtuple([grav / (5.2 * 5.2), 1.0, 0.0]),
                        sigs_sub,
                    ],
                    "out": [jspec_item(it) for it in spec_sub_2],
                },
            ],
        },
        {
            "id": "k4_wave_resistance",
            "title": "Havelock Wave-Making Resistance Integral",
            "effect": "body_panels wake_segs wave_params sigma_weights -- r_wave",
            "description": (
                "Given `body_panels`, `wake_segs`, `wave_params = ((vel, (rho, grav)), (tr_weight, (hollow_len, y_sym)))`, "
                "and `sigma_weights = [ (sig_m, weight_m), ... ]`: compute `nu = grav / vel^2`, evaluate the Kochin spectrum "
                "at `[sig_m]`, and reduce `integrand * sqrt((nu + sig^2)/nu) * weight_m`, where for `y_sym == true`, "
                "`integrand = (bp_re + bm_re)^2 + (bp_im + bm_im)^2`, and for `y_sym == false`, "
                "`integrand = 0.5 * (bp_re^2 + bp_im^2 + bm_re^2 + bm_im^2)`. "
                "Multiply total integral by `rho * grav^2 / (3.14159265 * vel^4 * sqrt(nu))`."
            ),
            "max_dispatches": 10,
            "max_w_dyn": 12705,
            "tests": [
                {
                    "in": [
                        [jbody_panel(c, q9) for c, q9 in body_sub],
                        [jwake_seg(*w) for w in wakes_sub],
                        jpair(jtuple([vel, rho, grav]), jtuple([tr_w, hollow_len, True])),
                        [jpair(s, w) for s, w in sig_w_sub],
                    ],
                    "out": wave_resistance(body_sub, wakes_sub, ([vel, rho, grav], [tr_w, hollow_len, True]), sig_w_sub),
                },
                {
                    "in": [
                        [jbody_panel(c, q9) for c, q9 in body_sub],
                        [jwake_seg(*w) for w in wakes_sub],
                        jpair(jtuple([5.8, rho, grav]), jtuple([1.0, 0.35, False])),
                        [jpair(s, w) for s, w in sig_w_sub],
                    ],
                    "out": wave_resistance(body_sub, wakes_sub, ([5.8, rho, grav], [1.0, 0.35, False]), sig_w_sub),
                },
            ],
        },
        {
            "id": "k5_kelvin_wake",
            "title": "Parallel 2D Kelvin Ship-Wake Free-Surface Elevation (Metal GPU Kernel)",
            "effect": "spectrum sigma_weights wake_params xy_points -- [ zeta_0, ... ]",
            "description": (
                "Given `spectrum = [ ((bp_re, bp_im), (bm_re, bm_im)), ... ]`, `sigma_weights = [ (sig_m, raw_w_m), ... ]`, "
                "`wake_params = ((vel, grav), (k_cap, (x_src_mean, y_sym)))`, and `xy_points = [ (x_i, y_i), ... ]`: "
                "map across `xy_points` at top level (1 GPU thread per field point!). "
                "With `nu = grav / vel^2`, `pref = grav / (3.141592653589793 * vel^3 * sqrt(nu))`, and causal envelope "
                "`env = 0.5*(1 + tanh((x - x_src_mean)/0.5)) = 1.0 / (1.0 + exp(clamp(-4.0*(x - x_src_mean), -40.0, 40.0)))`, "
                "for each mode `m`: `kap = nu + sig^2`, `lam = sqrt(kap/nu)`, `kx = sqrt(nu*kap)`, `ky = sig*sqrt(kap)`, "
                "`r2 = (kap/k_cap)^2`, `w_eff = raw_w * exp(-r2^2)`. If `y_sym`, replace both `bp` and `bm` with `bp + bm`. "
                "With `pp = x*kx + y*ky` and `pm = x*kx - y*ky`, accumulate "
                "`((bp_re*cos(pp) - bp_im*sin(pp)) + (bm_re*cos(pm) - bm_im*sin(pm))) * lam * w_eff`, "
                "and multiply by `env * pref`."
            ),
            "max_dispatches": 5,
            "max_w_dyn": 1680,
            "tests": [
                {
                    "in": [
                        [jspec_item(it) for it in spec_sub_1],
                        [jpair(s, w) for s, w in sig_w_sub],
                        jpair(jpair(vel, grav), jtuple([12.0, 4.1, True])),
                        [jpair(x, y) for x, y in xy_sub],
                    ],
                    "out": kelvin_wake_field(spec_sub_1, sig_w_sub, ([vel, grav], [12.0, 4.1, True]), xy_sub),
                },
                {
                    "in": [
                        [jspec_item(it) for it in spec_sub_2],
                        [jpair(s, w) for s, w in sig_w_sub],
                        jpair(jpair(5.2, grav), jtuple([15.0, 3.8, False])),
                        [jpair(x, y) for x, y in xy_sub],
                    ],
                    "out": kelvin_wake_field(spec_sub_2, sig_w_sub, ([5.2, grav], [15.0, 3.8, False]), xy_sub),
                },
            ],
        },
    ]

    probs_path = os.path.join(out_dir, "problems.json")
    with open(probs_path, "w") as f:
        json.dump(problems, f, indent=2)

    # =========================================================================
    # Full-Scale Benchmark Datasets (256 panels, 32 wakes, 1024 modes, 4096 pts)
    # =========================================================================
    n_modes = 1024
    sig_w_1024 = []
    for m in range(n_modes):
        # Smoothly stretched wave-number nodes from 0.01 to 18.0
        t = (m + 0.5) / n_modes
        sig = 0.01 + 18.0 * (t ** 1.8)
        ds = 18.0 * 1.8 * (t ** 0.8) / n_modes
        sig_w_1024.append([sig, ds])
    sigs_1024 = [sw[0] for sw in sig_w_1024]

    print("Computing 64-bit reference full-scale 1,024-mode Kochin spectrum (256 panels x 9 GL + 32 wakes)...")
    spec_1024 = kochin_spectrum(body_full, wakes_full, [nu, tr_w, hollow_len], sigs_1024)

    xy_4096 = []
    for ix in range(64):
        x = -4.0 + 28.0 * (ix / 63.0)
        for iy in range(64):
            y = 0.0 + 10.0 * (iy / 63.0)
            xy_4096.append([x, y])

    print("Computing 64-bit reference 4,096-point Kelvin free-surface wake elevation...")
    zeta_4096 = kelvin_wake_field(spec_1024, sig_w_1024, ([vel, grav], [12.0, 4.0, True]), xy_4096)

    bench_k3 = [
        {
            "id": "k3_kochin_spectrum",
            "title": "1024-Mode Full-Craft Kochin Spectrum Benchmark",
            "effect": "body_panels wake_segs params sigma_nodes -- spectrum",
            "description": "256 body panels (2304 GL nodes) + 32 wakes across 1024 wave modes",
            "tests": [
                {
                    "in": [
                        [jbody_panel(c, q9) for c, q9 in body_full],
                        [jwake_seg(*w) for w in wakes_full],
                        jtuple([nu, tr_w, hollow_len]),
                        sigs_1024,
                    ],
                    "out": [jspec_item(it) for it in spec_1024],
                }
            ],
        }
    ]
    with open(os.path.join(out_dir, "bench_k3_1024.json"), "w") as f:
        json.dump(bench_k3, f)

    bench_k5 = [
        {
            "id": "k5_kelvin_wake",
            "title": "4096-Point Kelvin Ship Wake Benchmark",
            "effect": "spectrum sigma_weights wake_params xy_points -- zeta",
            "description": "1024-mode Kelvin free-surface elevation across 64x64 = 4096 points",
            "tests": [
                {
                    "in": [
                        [jspec_item(it) for it in spec_1024],
                        [jpair(s, w) for s, w in sig_w_1024],
                        jpair(jpair(vel, grav), jtuple([12.0, 4.0, True])),
                        [jpair(x, y) for x, y in xy_4096],
                    ],
                    "out": zeta_4096,
                }
            ],
        }
    ]
    with open(os.path.join(out_dir, "bench_k5_4096.json"), "w") as f:
        json.dump(bench_k5, f)

    # Also save shared mesh + Python-oracle reference samples for external Chine comparison.
    # Note: `ref_zeta_sample` uses the corrected 2x-amplitude / cosine-phase Kelvin wake formula (P0-5),
    # whereas upstream Chine `computeFreeSurfaceElevation` originally carried the pre-fix 0.5x / 90-deg form.
    with open(os.path.join(out_dir, "chine_fixture.json"), "w") as f:
        json.dump({
            "velocity": vel,
            "density": rho,
            "gravity": grav,
            "transom_weight": tr_w,
            "hollow_length": hollow_len,
            "k_cap": 12.0,
            "x_src_mean": 4.0,
            "y_symmetric": True,
            "quads": quads_full,
            "coeffs": coeffs_full,
            "wakes": wakes_full,
            "sigma_weights": sig_w_1024,
            "xy_points": xy_4096,
            "ref_spectrum_sample": spec_1024[:5],
            "ref_zeta_sample": zeta_4096[:5],
            "ref_zeta_note": (
                "Generated by scripts/gen_lam_kochin.py using the corrected 2x amplitude and cosine phase "
                "formula (P0-5, validated against k4 wave-cut energy flux); upstream Chine "
                "computeFreeSurfaceElevation had the pre-fix 0.5x / 90-deg formula."
            ),
        }, f)

    print(f"Generated 5 Kochin milestones in {probs_path} and full-scale Chine comparison fixtures!")


if __name__ == "__main__":
    main()
