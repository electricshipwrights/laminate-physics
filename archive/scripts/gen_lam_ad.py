#!/usr/bin/env python3
"""
Generates and verifies fixture & benchmark JSON files for `lam_ad/kochin_ad.lay`
(the hand-written Laminate v2 source is not modified by this script):
  - `lam_ad/problems.json`: all 6 kernels (`ad0_prep_panels`, `ad1_mode_adjoints`,
    `ad2_mesh_vertex_grad`, `kochinMeshRw`, `kochinCoeffsRw`, `kochinCoeffsRwF32`),
    validated against `lam check -all -backend c` before atomically replacing the file.
  - `lam_ad/bench_ad0_256.json`, `bench_ad1_1024.json`, `bench_ad2_256.json`,
    and `chine_ad_fixture.json` (unless `--skip-fixtures` is passed).
"""
import cmath
import json
import math
import os
import sys as _sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_sys.path.insert(0, os.path.join(ROOT, "scripts"))
from lam_cli import find_lam_bin
import random
import subprocess
import tempfile

AD_DIR = os.path.join(ROOT, "archive", "lam_ad")
PI = 3.141592653589793
DEPTH_CUTOFF = -45.0


# =============================================================================
# 1. Exact 64-bit Reference Primal + Central Finite-Difference Oracle
# =============================================================================

def gl_3x3_grid():
    s = math.sqrt(3.0 / 5.0)
    g1d = [-s, 0.0, s]
    w1d = [5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0]
    return [[g1d[i], g1d[j], w1d[i] * w1d[j]] for i in range(3) for j in range(3)]


GL9 = gl_3x3_grid()


def v3_sub(a, b):
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]


def v3_cross(a, b):
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]


def v3_norm_sq(a):
    return a[0] * a[0] + a[1] * a[1] + a[2] * a[2]


def panel_prep_py(quad, p_meta, gl_grid, surface_z):
    """
    Exact 3D curved quad -> ((a_sig, (a_mu_nx, (a_mu_ny, (a_mu_nz, tr_mask)))), quad9)
    where p_meta = ((s_nx, s_c), (mu_eff, tr_mask)):
      cr   = (p2 - p0) x (p3 - p1)
      area = 0.5 * sqrt(|cr|^2 + 1e-24)
      nx   = cr_x / (2 * area)  =>  area * (s_nx * nx + s_c) = 0.5 * s_nx * cr_x + area * s_c
      area * mu_eff * n_unit    = 0.5 * mu_eff * cr
    """
    p0, p1, p2, p3 = quad
    (s_nx, s_c), (mu_eff, tr_mask) = p_meta
    cr = v3_cross(v3_sub(p2, p0), v3_sub(p3, p1))
    area = 0.5 * math.sqrt(v3_norm_sq(cr) + 1e-24)
    a_sig = 0.5 * s_nx * cr[0] + area * s_c
    half_mu = 0.5 * mu_eff
    coeffs = [a_sig, half_mu * cr[0], half_mu * cr[1], half_mu * cr[2], tr_mask]

    pts = []
    raw_w = []
    sum_w = 0.0
    for xi, eta, w2d in gl_grid:
        n0 = 0.25 * (1.0 - xi) * (1.0 - eta)
        n1 = 0.25 * (1.0 + xi) * (1.0 - eta)
        n2 = 0.25 * (1.0 + xi) * (1.0 + eta)
        n3 = 0.25 * (1.0 - xi) * (1.0 + eta)
        pt = [n0 * p0[c] + n1 * p1[c] + n2 * p2[c] + n3 * p3[c] for c in range(3)]
        qz = min(pt[2] - surface_z, 0.0)
        pts.append([pt[0], pt[1], qz])
        dxi = [0.25 * ((1.0 - eta) * (p1[c] - p0[c]) + (1.0 + eta) * (p2[c] - p3[c])) for c in range(3)]
        deta = [0.25 * ((1.0 - xi) * (p3[c] - p0[c]) + (1.0 + xi) * (p2[c] - p1[c])) for c in range(3)]
        jac = math.sqrt(v3_norm_sq(v3_cross(dxi, deta)) + 1e-30)
        rw = jac * w2d
        raw_w.append(rw)
        sum_w += rw
    inv_sum = 1.0 / max(sum_w, 1e-20)
    quad9 = [[pts[g][0], pts[g][1], pts[g][2], raw_w[g] * inv_sum] for g in range(9)]
    return coeffs, quad9


def hollow_transfer_py(kx, hollow_len):
    beta = 0.5 * kx * hollow_len
    if abs(beta) < 0.20:
        b2 = beta * beta
        amp = 1.0 - b2 * (0.1 - b2 * ((1.0 / 280.0) - b2 * (1.0 / 15120.0)))
    else:
        amp = 3.0 * (math.sin(beta) - beta * math.cos(beta)) / (beta * beta * beta)
    return [amp, -beta]


def segment_phase_py(pa, pb, kx, ky, kappa, sign):
    xa, ya, za = pa
    xb, yb, zb = pb
    re_a, re_b = za * kappa, zb * kappa
    d_re = re_b - re_a
    im_a = -(xa * kx + sign * ya * ky)
    im_b = -(xb * kx + sign * yb * ky)
    d_im = im_b - im_a
    mag2 = d_re * d_re + d_im * d_im
    if mag2 < 1e-4:
        # Same series as `segPhaseTaylor` in stdlib/waves.lam: e^mid * (1 + d^2/24 + d^4/1920)
        d2 = complex(d_re, d_im) ** 2
        z = cmath.exp(complex(0.5 * (re_a + re_b), 0.5 * (im_a + im_b))) * (1.0 + d2 / 24.0 + d2 * d2 / 1920.0)
        return [z.real, z.imag]
    ea, eb = math.exp(re_a), math.exp(re_b)
    nr = eb * math.cos(im_b) - ea * math.cos(im_a)
    ni = eb * math.sin(im_b) - ea * math.sin(im_a)
    return [(nr * d_re + ni * d_im) / mag2, (ni * d_re - nr * d_im) / mag2]


def mode_ctx_py(nu, tr_weight, hollow_len, sig):
    kappa = nu + sig * sig
    sqrt_nu = math.sqrt(nu)
    sqrt_kap = math.sqrt(kappa)
    kx = sqrt_nu * sqrt_kap
    ky = sig * sqrt_kap
    h_amp, h_phase = hollow_transfer_py(kx, hollow_len)
    return [[kx, ky, kappa], [tr_weight * h_amp, h_phase]], sqrt_kap / sqrt_nu, sig / sqrt_nu


def panel_mode_py(body_panel, mode_ctx):
    coeffs, quad9 = body_panel
    (kx, ky, kappa), (tr_w_hamp, h_phase) = mode_ctx
    a_sig, a_mu_nx, a_mu_ny, a_mu_nz, tr_mask = coeffs
    is_tr = tr_mask > 0.5
    tr_scale = tr_w_hamp if is_tr else 1.0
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
        pp, pm = -px - py, -px + py
        ip_re += wq * math.cos(pp)
        ip_im += wq * math.sin(pp)
        im_re += wq * math.cos(pm)
        im_im += wq * math.sin(pm)
    cp_im = c_im_x + c_im_y
    cm_im = c_im_x - c_im_y
    return [
        [c_re * ip_re - cp_im * ip_im, c_re * ip_im + cp_im * ip_re],
        [c_re * im_re - cm_im * im_im, c_re * im_im + cm_im * im_re],
    ]


def total_rwave_from_mesh(quads, p_metas, wakes, wave_params, sig_weights, surface_z=0.0):
    (vel, rho, grav), (tr_w, hollow_len, y_sym) = wave_params
    nu = grav / (vel * vel)
    sqrt_nu = math.sqrt(nu)
    pref = rho * (grav * grav) / (PI * (vel ** 4) * sqrt_nu)
    panels = [panel_prep_py(q, m, GL9, surface_z) for q, m in zip(quads, p_metas)]
    total = 0.0
    for sig, w in sig_weights:
        m_ctx, lam, s_tan = mode_ctx_py(nu, tr_w, hollow_len, sig)
        (kx, ky, kappa), _ = m_ctx
        bp_re = bp_im = bm_re = bm_im = 0.0
        for bp in panels:
            (dpr, dpi), (dmr, dmi) = panel_mode_py(bp, m_ctx)
            bp_re += dpr
            bp_im += dpi
            bm_re += dmr
            bm_im += dmi
        z_cut = DEPTH_CUTOFF / max(kappa, 1e-18)
        for pa, pb, (gw_ny, gw_nz) in wakes:
            if max(pa[2], pb[2]) <= z_cut:
                continue
            tz = lam * gw_nz
            typ = s_tan * gw_ny
            epr, epi = segment_phase_py(pa, pb, kx, ky, kappa, 1.0)
            emr, emi = segment_phase_py(pa, pb, kx, ky, kappa, -1.0)
            bp_re += typ * epr - tz * epi
            bp_im += typ * epi + tz * epr
            bm_re += -typ * emr - tz * emi
            bm_im += -typ * emi + tz * emr
        if y_sym:
            sr, si = bp_re + bm_re, bp_im + bm_im
            integrand = sr * sr + si * si
        else:
            integrand = 0.5 * (bp_re * bp_re + bp_im * bp_im + bm_re * bm_re + bm_im * bm_im)
        total += pref * lam * w * integrand
    return total


def fd_mesh_grad(quads, p_metas, wakes, wave_params, sig_weights, eps=1e-6):
    grads = []
    for p in range(len(quads)):
        q_grad = []
        for corner in range(4):
            c_grad = []
            for axis in range(3):
                qp = [[list(pt) for pt in q] for q in quads]
                qm = [[list(pt) for pt in q] for q in quads]
                qp[p][corner][axis] += eps
                qm[p][corner][axis] -= eps
                rp = total_rwave_from_mesh(qp, p_metas, wakes, wave_params, sig_weights)
                rm = total_rwave_from_mesh(qm, p_metas, wakes, wave_params, sig_weights)
                c_grad.append((rp - rm) / (2.0 * eps))
            q_grad.append(c_grad)
        grads.append(q_grad)
    return grads


# =============================================================================
# 2. JSON Encoders & Full-Scale Hydrofoil-Craft Fixture Builder
# =============================================================================


def jpair(a, b):
    return {"pair": [a, b]}


def jtuple(xs):
    return {"tuple": list(xs)}


def jquad(q):
    return jtuple([jtuple(pt) for pt in q])


def make_ad_craft_fixture():
    """
    Matches `make_hydrofoil_craft_fixture()` (256 curved 3D panels + 32 wakes + 1,024 wave modes),
    recording exact `(s_nx, s_c, mu_eff, tr_mask)` so panel source/doublet strengths respond
    differentiably to 3D vertex movements!
    """
    rng = random.Random(42)
    n_u_hull, n_v_hull = 16, 10
    n_foil_span, n_foil_chord = 12, 8
    L, B_half, draft = 8.0, 0.95, 0.42

    def hull_pt(iu, iv):
        u = iu / n_u_hull
        v = iv / n_v_hull
        x = u * L
        taper = math.sin(0.5 * PI * (1.0 - 0.82 * u * u))
        y = B_half * taper * (v ** 0.72)
        z_keel = -draft * (1.0 - 0.55 * (u ** 3))
        z = z_keel * (1.0 - v * v)
        return [x, y, z]

    quads = []
    p_metas = []

    for iu in range(n_u_hull):
        for iv in range(n_v_hull):
            q = [hull_pt(iu, iv), hull_pt(iu + 1, iv), hull_pt(iu + 1, iv + 1), hull_pt(iu, iv + 1)]
            u_mid = (iu + 0.5) / n_u_hull
            s_nx = -0.35 * (1.0 - 0.3 * u_mid)
            s_c = 0.02 * rng.uniform(-1, 1)
            tr_mask = 1.0 if iu == 0 else 0.0
            quads.append(q)
            p_metas.append([[s_nx, s_c], [0.0, tr_mask]])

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
            q = [
                [foil_x0 + c_loc * chord, y0, z_depth + cam0 - 0.04 * y0],
                [foil_x0 + c_next * chord, y0, z_depth + cam1 - 0.04 * y0],
                [foil_x0 + c_next * chord, y1, z_depth + cam1 - 0.04 * y1],
                [foil_x0 + c_loc * chord, y1, z_depth + cam0 - 0.04 * y1],
            ]
            s_c = 0.08 * (0.5 - c_loc)
            mu = 0.42 * (1.0 - 0.4 * (y0 / 0.85) ** 2) * (0.3 + 0.7 * c_loc)
            quads.append(q)
            p_metas.append([[0.0, s_c], [mu, 0.0]])

    wakes = []
    for f_idx, x_te in enumerate([2.92, 6.42]):
        for k in range(16):
            ya = 0.05 + 0.75 * (k / 16.0)
            yb = 0.05 + 0.75 * ((k + 1) / 16.0)
            za, zb = -0.68 - 0.04 * ya, -0.68 - 0.04 * yb
            ds = math.hypot(yb - ya, zb - za)
            ny, nz = -(zb - za) / ds, (yb - ya) / ds
            circ = (0.55 if f_idx == 0 else 0.32) * math.sqrt(max(1.0 - ((k + 0.5) / 16.0) ** 2, 0.02))
            gw_ds = circ * ds
            wakes.append(([x_te, ya, za], [x_te, yb, zb], [gw_ds * ny, gw_ds * nz]))

    return quads, p_metas, wakes


def main():
    os.makedirs(AD_DIR, exist_ok=True)
    corpus_path = os.path.join(AD_DIR, "kochin_ad.lay")

    # Build small verification test suite (6 panels, 4 wakes, 8 modes) with exact 64-bit central FD oracle!
    quads_full, metas_full, wakes_full = make_ad_craft_fixture()
    sub_idx = [0, 5, 42, 110, 165, 220]
    quads_sub = [quads_full[i] for i in sub_idx]
    metas_sub = [metas_full[i] for i in sub_idx]
    wakes_sub = [wakes_full[0], wakes_full[5], wakes_full[17], wakes_full[25]]
    sig_w_sub = [
        [0.08, 0.09], [0.25, 0.18], [0.55, 0.32], [0.95, 0.45],
        [1.50, 0.60], [2.30, 0.85], [3.40, 1.20], [5.00, 1.80],
    ]
    vel, rho, grav, tr_w, hollow_len = 7.5, 1025.0, 9.80665, 0.85, 0.65

    def j_qmeta(q, m):
        return jpair(jquad(q), jpair(jpair(m[0][0], m[0][1]), jpair(m[1][0], m[1][1])))

    def j_gl_ctx(gl, sz):
        return jpair([jtuple(g) for g in gl], sz)

    def j_wake(pa, pb, gnyz):
        return jtuple([jtuple(pa), jtuple(pb), jpair(gnyz[0], gnyz[1])])

    # Compute exact reference Pass 1 output & Pass 2 FD gradients for both symmetric and asymmetric tests!
    def ref_pass1_and_pass2(qs, ms, ws, wparams, sws):
        (v, r, g), (tw, hl, ysym) = wparams
        nu = g / (v * v)
        snu = math.sqrt(nu)
        pref = r * (g * g) / (PI * (v ** 4) * snu)
        panels = [panel_prep_py(q, m, GL9, 0.0) for q, m in zip(qs, ms)]
        p1_out = []
        for sig, w in sws:
            m_ctx, lam, stan = mode_ctx_py(nu, tw, hl, sig)
            (kx, ky, kap), (twh, hph) = m_ctx
            bpr = bpi = bmr = bmi = 0.0
            for bp in panels:
                (dpr, dpi), (dmr, dmi) = panel_mode_py(bp, m_ctx)
                bpr += dpr; bpi += dpi; bmr += dmr; bmi += dmi
            zcut = DEPTH_CUTOFF / max(kap, 1e-18)
            for pa, pb, (gny, gnz) in ws:
                if max(pa[2], pb[2]) <= zcut:
                    continue
                tz, typ = lam * gnz, stan * gny
                epr, epi = segment_phase_py(pa, pb, kx, ky, kap, 1.0)
                emr, emi = segment_phase_py(pa, pb, kx, ky, kap, -1.0)
                bpr += typ * epr - tz * epi
                bpi += typ * epi + tz * epr
                bmr += -typ * emr - tz * emi
                bmi += -typ * emi + tz * emr
            plw = pref * lam * w
            if ysym:
                sr, si = bpr + bmr, bpi + bmi
                rw_m = plw * (sr * sr + si * si)
                dbp = [2.0 * plw * sr, 2.0 * plw * si]
                dbm = [2.0 * plw * sr, 2.0 * plw * si]
            else:
                rw_m = 0.5 * plw * (bpr * bpr + bpi * bpi + bmr * bmr + bmi * bmi)
                dbp = [plw * bpr, plw * bpi]
                dbm = [plw * bmr, plw * bmi]
            p1_out.append(
                jpair(
                    rw_m,
                    jpair(
                        jpair(jtuple([kx, ky, kap]), jpair(twh, hph)),
                        jpair(jpair(dbp[0], dbp[1]), jpair(dbm[0], dbm[1])),
                    ),
                )
            )
        fd_g = fd_mesh_grad(qs, ms, ws, wparams, sws)
        return p1_out, [jquad(g_q) for g_q in fd_g]

    def j_bpanel(coeffs, q9):
        return jpair(jtuple(coeffs), [jtuple(g) for g in q9])

    bpanels_sub = [panel_prep_py(q, m, GL9, 0.0) for q, m in zip(quads_sub, metas_sub)]
    wp1 = ([vel, rho, grav], [tr_w, hollow_len, True])
    wp2 = ([5.8, rho, grav], [1.0, 0.35, False])
    wp3_f32 = ([2.2, rho, grav], [0.72, 0.45, False])
    p1_t1, p2_t1 = ref_pass1_and_pass2(quads_sub, metas_sub, wakes_sub, wp1, sig_w_sub)
    p1_t2, p2_t2 = ref_pass1_and_pass2(quads_sub, metas_sub, wakes_sub, wp2, sig_w_sub)
    rw_wp1 = total_rwave_from_mesh(quads_sub, metas_sub, wakes_sub, wp1, sig_w_sub)
    rw_wp2 = total_rwave_from_mesh(quads_sub, metas_sub, wakes_sub, wp2, sig_w_sub)
    rw_wp3_f32 = total_rwave_from_mesh(quads_sub, metas_sub, wakes_sub, wp3_f32, sig_w_sub)

    quads_sub_j = [jquad(q) for q in quads_sub]
    coeffs_sub_j = [jtuple(c) for c, _ in bpanels_sub]
    gl_ctx_j = j_gl_ctx(GL9, 0.0)
    wakes_sub_j = [j_wake(*w) for w in wakes_sub]
    sig_w_sub_j = [jpair(s, w) for s, w in sig_w_sub]
    wp1_j = jpair(jtuple([vel, rho, grav]), jtuple([tr_w, hollow_len, True]))
    wp2_j = jpair(jtuple([5.8, rho, grav]), jtuple([1.0, 0.35, False]))
    wp3_f32_j = jpair(jtuple([2.2, rho, grav]), jtuple([0.72, 0.45, False]))

    problems = [
        {
            "id": "ad0_prep_panels",
            "title": "Parallel 3D Curved-Panel Quadrature & Source/Doublet Preparation",
            "effect": "quads_with_meta gl_ctx -- body_panels",
            "description": "Prepares 9-pt Gauss-Legendre surface quadrature and normal-projected source/doublet moments.",
            "max_dispatches": 2,
            "max_w_dyn": 3565,
            "tests": [
                {
                    "in": [
                        [j_qmeta(q, m) for q, m in zip(quads_sub, metas_sub)],
                        gl_ctx_j,
                    ],
                    "out": [j_bpanel(c, q9) for c, q9 in bpanels_sub],
                }
            ],
        },
        {
            "id": "ad1_mode_adjoints",
            "title": "Forward 1,024-Mode Kochin Wave Drag + Mode-Level Reverse Adjoints",
            "effect": "body_panels wake_segs wave_params sigma_weights -- mode_adjoints",
            "description": "Evaluates per-mode wave drag contribution and dR_W / d(B+, B-) via auto-generated havelock_mode_vjp.",
            "max_dispatches": 8,
            "max_w_dyn": 12820,
            "tests": [
                {
                    "in": [
                        [j_bpanel(c, q9) for c, q9 in bpanels_sub],
                        wakes_sub_j,
                        wp1_j,
                        sig_w_sub_j,
                    ],
                    "out": p1_t1,
                },
                {
                    "in": [
                        [j_bpanel(c, q9) for c, q9 in bpanels_sub],
                        wakes_sub_j,
                        wp2_j,
                        sig_w_sub_j,
                    ],
                    "out": p1_t2,
                },
            ],
        },
        {
            "id": "ad2_mesh_vertex_grad",
            "title": "Parallel 3D Curved-Panel Vertex Adjoint Gradient (3,072 Partial Derivatives)",
            "effect": "quads_with_meta gl_ctx mode_adjoints -- d_quads",
            "description": "Streams panel_mode_vjp across all wave modes and propagates through panel_prep_vjp to 3D quad vertices.",
            "max_dispatches": 5,
            "max_w_dyn": 30345,
            "tests": [
                {
                    "in": [
                        [j_qmeta(q, m) for q, m in zip(quads_sub, metas_sub)],
                        gl_ctx_j,
                        p1_t1,
                    ],
                    "out": p2_t1,
                },
                {
                    "in": [
                        [j_qmeta(q, m) for q, m in zip(quads_sub, metas_sub)],
                        gl_ctx_j,
                        p1_t2,
                    ],
                    "out": p2_t2,
                },
            ],
        },
        {
            "id": "kochinMeshRw",
            "title": "End-to-End 3D Mesh -> Havelock Wave Drag (@grad Zero-Atomic GPU Adjoint)",
            "max_dispatches": 10,
            "max_w_dyn": 13375,
            "tests": [
                {
                    "in": [
                        [j_qmeta(q, m) for q, m in zip(quads_sub, metas_sub)],
                        gl_ctx_j,
                        wakes_sub_j,
                        wp1_j,
                        sig_w_sub_j,
                    ],
                    "out": rw_wp1,
                },
                {
                    "in": [
                        [j_qmeta(q, m) for q, m in zip(quads_sub, metas_sub)],
                        gl_ctx_j,
                        wakes_sub_j,
                        wp2_j,
                        sig_w_sub_j,
                    ],
                    "out": rw_wp2,
                },
            ],
        },
        {
            "id": "kochinCoeffsRw",
            "title": "End-to-End @grad Curved-Quad + Explicit PanelCoeffs5 Wave Resistance",
            "effect": "quads coeffs gl_ctx wake_segs wave_params sigma_weights -- rw",
            "description": "Evaluates 3x3 Gauss-Legendre curved-quad wave drag from explicit PanelCoeffs5 and curved quad vertices with exact @grad reverse adjoint.",
            "max_dispatches": 10,
            "max_w_dyn": 12800,
            "tests": [
                {
                    "in": [
                        quads_sub_j,
                        coeffs_sub_j,
                        gl_ctx_j,
                        wakes_sub_j,
                        wp1_j,
                        sig_w_sub_j,
                    ],
                    "out": rw_wp1,
                }
            ],
        },
        {
            "id": "kochinCoeffsRwF32",
            "title": "Curved-Quad + PanelCoeffs5 Wave Resistance & Reverse-Mode AD (Native F32 Metal)",
            "effect": "quads coeffs gl_ctx wake_segs wave_params sigma_weights -- rw",
            "description": "Evaluates 3x3 Gauss-Legendre curved-quad wave drag from explicit PanelCoeffs5 and curved quad vertices with exact @grad reverse adjoint.",
            "tests": [
                {
                    "in": [
                        quads_sub_j,
                        coeffs_sub_j,
                        gl_ctx_j,
                        wakes_sub_j,
                        wp1_j,
                        sig_w_sub_j,
                    ],
                    "out": rw_wp1,
                },
                {
                    "in": [
                        quads_sub_j,
                        coeffs_sub_j,
                        gl_ctx_j,
                        wakes_sub_j,
                        wp3_f32_j,
                        sig_w_sub_j,
                    ],
                    "out": rw_wp3_f32,
                },
            ],
            "tol": 2e-05,
            "g3_budget": "Native F32 curved-quad Kochin wave resistance & VJP vs 64-bit reference oracle (verified by scripts/verify_stage1_g7.py)",
            "max_dispatches": 10,
            "max_w_dyn": 2345,
        },
    ]

    probs_path = os.path.join(AD_DIR, "problems.json")
    gen_ids = {p["id"] for p in problems}
    if os.path.exists(probs_path):
        with open(probs_path, "r", encoding="utf-8") as f:
            existing = json.load(f)
        extra = [p for p in existing if p["id"] not in gen_ids]
        problems.extend(extra)

    lam_bin = find_lam_bin(ROOT)
    fd, tmp_path = tempfile.mkstemp(prefix=".problems.", suffix=".json", dir=AD_DIR)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(problems, f, indent=2)
            f.write("\n")

        print("Verifying auto-differentiated corpus on C99 (-O3) before committing problems.json...")
        chk = subprocess.run(
            [lam_bin, "check", "-corpus", corpus_path, "-problems", tmp_path, "-all", "-backend", "c"],
            cwd=ROOT, capture_output=True, text=True,
        )
        print(chk.stdout.strip())
        if chk.returncode != 0:
            raise RuntimeError(f"AD check failed (existing problems.json left untouched):\n{chk.stdout}\n{chk.stderr}")
        os.replace(tmp_path, probs_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise

    if "--skip-fixtures" in os.sys.argv:
        return

    # =========================================================================
    # 4. Full-Scale 256-Panel x 1,024-Mode Benchmark & Chine Dual3 Parity Fixtures
    # =========================================================================
    n_modes = 1024
    sig_w_1024 = []
    for m in range(n_modes):
        t = (m + 0.5) / n_modes
        sig = 0.01 + 18.0 * (t ** 1.8)
        ds = 18.0 * 1.8 * (t ** 0.8) / n_modes
        sig_w_1024.append([sig, ds])

    wp_full = ([vel, rho, grav], [tr_w, hollow_len, True])
    print("\nComputing 64-bit reference full-scale 1,024-mode forward + mode adjoints (256 panels + 32 wakes)...")
    # Compute Pass 1 reference without running 3,072 full FD passes in Python; run FD on 16 stratified 3D vertices!
    (v, r, g), (tw, hl, ysym) = wp_full
    nu_f = g / (v * v)
    snu_f = math.sqrt(nu_f)
    pref_f = r * (g * g) / (PI * (v ** 4) * snu_f)
    panels_full = [panel_prep_py(q, m, GL9, 0.0) for q, m in zip(quads_full, metas_full)]
    p1_1024 = []
    rw_total_64 = 0.0
    for sig, w in sig_w_1024:
        m_ctx, lam, stan = mode_ctx_py(nu_f, tw, hl, sig)
        (kx, ky, kap), (twh, hph) = m_ctx
        bpr = bpi = bmr = bmi = 0.0
        for bp in panels_full:
            (dpr, dpi), (dmr, dmi) = panel_mode_py(bp, m_ctx)
            bpr += dpr; bpi += dpi; bmr += dmr; bmi += dmi
        zcut = DEPTH_CUTOFF / max(kap, 1e-18)
        for pa, pb, (gny, gnz) in wakes_full:
            if max(pa[2], pb[2]) <= zcut:
                continue
            tz, typ = lam * gnz, stan * gny
            epr, epi = segment_phase_py(pa, pb, kx, ky, kap, 1.0)
            emr, emi = segment_phase_py(pa, pb, kx, ky, kap, -1.0)
            bpr += typ * epr - tz * epi
            bpi += typ * epi + tz * epr
            bmr += -typ * emr - tz * emi
            bmi += -typ * emi + tz * emr
        plw = pref_f * lam * w
        sr, si = bpr + bmr, bpi + bmi
        rw_m = plw * (sr * sr + si * si)
        rw_total_64 += rw_m
        db = [2.0 * plw * sr, 2.0 * plw * si]
        p1_1024.append(
            jpair(
                rw_m,
                jpair(
                    jpair(jtuple([kx, ky, kap]), jpair(twh, hph)),
                    jpair(jpair(db[0], db[1]), jpair(db[0], db[1])),
                ),
            )
        )
    print(f"Full-scale 64-bit reference R_W = {rw_total_64:.6f} N")

    fx_out_path = os.path.join(AD_DIR, "chine_ad_fixture.json")
    if os.path.exists(fx_out_path):
        with open(fx_out_path, "r") as f:
            fd_samples = json.load(f)["fd_samples"]
        print(f"Reused cached 64-bit central FD oracle ({len(fd_samples)} samples) from {fx_out_path}")
    else:
        sample_coords = [
            (0, 0, 0), (0, 1, 1), (0, 2, 2),      # Transom stern panel
            (35, 1, 1), (85, 2, 1), (142, 3, 2),  # Midship & bow curved hull panels
            (165, 0, 2), (190, 2, 0), (235, 1, 2) # Main & aft cambered hydrofoil panels
        ]
        eps_fd = 1e-6
        fd_samples = []
        print("Computing 64-bit central finite-difference oracle on 9 stratified 3D hull/hydrofoil vertex DOFs...")
        for p_idx, c_idx, ax_idx in sample_coords:
            qp = [[list(pt) for pt in q] for q in quads_full]
            qm = [[list(pt) for pt in q] for q in quads_full]
            qp[p_idx][c_idx][ax_idx] += eps_fd
            qm[p_idx][c_idx][ax_idx] -= eps_fd
            rp = total_rwave_from_mesh(qp, metas_full, wakes_full, wp_full, sig_w_1024)
            rm = total_rwave_from_mesh(qm, metas_full, wakes_full, wp_full, sig_w_1024)
            g_fd = (rp - rm) / (2.0 * eps_fd)
            fd_samples.append({"panel": p_idx, "corner": c_idx, "axis": ax_idx, "grad_fd64": g_fd})
            print(f"  dR_W / d(panel={p_idx:3d}, corner={c_idx}, axis={ax_idx}) = {g_fd:+.8f} N/m")

    bench_ad0 = [
        {
            "id": "ad0_prep_panels",
            "title": "256-Panel 3D Curved Quadrature & Moments Preparation",
            "effect": "quads_with_meta gl_ctx -- body_panels",
            "description": "256 GPU threads preparing curved 3x3 Gauss-Legendre nodes and area-normal moments",
            "tests": [
                {
                    "in": [
                        [j_qmeta(q, m) for q, m in zip(quads_full, metas_full)],
                        j_gl_ctx(GL9, 0.0),
                    ],
                    "out": [j_bpanel(c, q9) for c, q9 in panels_full],
                }
            ],
        }
    ]
    with open(os.path.join(AD_DIR, "bench_ad0_256.json"), "w") as f:
        json.dump(bench_ad0, f)

    bench_ad1 = [
        {
            "id": "ad1_mode_adjoints",
            "title": "1024-Mode Forward Kochin Wave Drag + Mode Adjoints",
            "effect": "body_panels wake_segs wave_params sigma_weights -- mode_adjoints",
            "description": "256 curved 3D panels + 32 wakes across 1,024 wave modes",
            "tests": [
                {
                    "in": [
                        [j_bpanel(c, q9) for c, q9 in panels_full],
                        [j_wake(*w) for w in wakes_full],
                        jpair(jtuple([vel, rho, grav]), jtuple([tr_w, hollow_len, True])),
                        [jpair(s, w) for s, w in sig_w_1024],
                    ],
                    "out": p1_1024,
                }
            ],
        }
    ]
    with open(os.path.join(AD_DIR, "bench_ad1_1024.json"), "w") as f:
        json.dump(bench_ad1, f)

    # Dummy zero output array of 256 quads so `./lam compile` specializes the exact 256 x 1,024 shapes
    zero_quad_j = jquad([[0.0, 0.0, 0.0]] * 4)
    bench_ad2 = [
        {
            "id": "ad2_mesh_vertex_grad",
            "title": "256-Panel x 1024-Mode Reverse-Mode 3D Vertex Adjoint Gradient (3,072 Partials)",
            "effect": "quads_with_meta gl_ctx mode_adjoints -- d_quads",
            "description": "256 GPU threads streaming 1,024 wave modes -> 3,072 exact 3D vertex derivatives",
            "tests": [
                {
                    "in": [
                        [j_qmeta(q, m) for q, m in zip(quads_full, metas_full)],
                        j_gl_ctx(GL9, 0.0),
                        p1_1024,
                    ],
                    "out": [zero_quad_j for _ in range(len(quads_full))],
                }
            ],
        }
    ]
    with open(os.path.join(AD_DIR, "bench_ad2_256.json"), "w") as f:
        json.dump(bench_ad2, f)

    chine_ad_fx = {
        "velocity": vel,
        "density": rho,
        "gravity": grav,
        "transom_weight": tr_w,
        "hollow_length": hollow_len,
        "y_symmetric": True,
        "quads": quads_full,
        "p_metas": metas_full,
        "wakes": wakes_full,
        "sigma_weights": sig_w_1024,
        "ref_r_wave": rw_total_64,
        "fd_samples": fd_samples,
    }
    with open(os.path.join(AD_DIR, "chine_ad_fixture.json"), "w") as f:
        json.dump(chine_ad_fx, f, indent=2)
    print("Wrote lam_ad/bench_ad1_1024.json, lam_ad/bench_ad2_256.json, and lam_ad/chine_ad_fixture.json!")


if __name__ == "__main__":
    main()
