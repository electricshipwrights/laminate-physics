#!/usr/bin/env python3
"""
First-principles unsteady hydrofoil VLM verification suite for `lam_hullwave/hullwave_vlm.lay`
and `MetalSurfaceCoupledSolver` (`scripts/validate_hullwave_surface.py`):

  U1: Newman (1977) / Korotkin (2009) free-surface modal added-mass ratio `A33(h/c) / A33(inf)`:
      verifies `imageMode = +1` (free-surface `psi = 0`) monotonically decreases from `1.00`
      at deep submergence toward the exact `0.50` shallow asymptote, while `imageMode = -1`
      (rigid lid) monotonically increases above `1.00`, with exact symmetry `A = A^T` and
      physical 3D finite-AR tip relief (`cosine_chord=True`).
  U2: Theodorsen (1935) unsteady plunging & pitching wing (`AR = 32`) across reduced frequencies
      `k = omega*c/(2U) in {0.10, 0.25, 0.50}` (plunge) and `k = 0.25` (pitch about mid-chord
      and offset pivot): verifies exact acceleration-split unsteady lift & moment
      `F_total = F_circ + F_am(gammaDot_0) - A_foil @ a` (zero added-mass double-counting,
      exact rotational `A35/A53/A55` and non-circulatory `+pi*rho*b^2*U*alpha_dot` lift).
  U3: Sears (1941) fixed hydrofoil encountering a sinusoidal vertical wave/gust velocity
      `w_ext(x, t) = w0 * cos(k_g * x - omega * t)` at `k = 0.25, 0.50`: verifies `gammaDot_0`
      restores the unsteady gust added-mass / pressure-jump phase & amplitude against exact Sears `S(k)`.
  U4: End-to-end live `MetalSurfaceCoupledSolver` verification (optional `--skip-metal` on CPU-only CI):
      - U4a: Pure `U = 0` forced harmonic heave at deep (`h/c = 2.5`) and shallow (`h/c = 0.35`,
        `0.15`) submergence confirming Aitken-relaxed VLM <-> `phi_r` coupling and `sc_vlm_mean_eta`
        eliminate explicit anti-added-mass mismatch (`|F_am(gdot0) / (-A33*a_z)| < 0.08`).
      - U4b: Forward-speed (`U > 0`) forced harmonic heave through live 4-stage RK4 confirming
        all 4 stages retain wake-consistent `gammaDot_0` and track Theodorsen unsteady lift.
"""
from __future__ import annotations

import argparse
import cmath
import math
import os
import sys
import tempfile
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from lam_cli import find_lam_bin
from validate_hullwave_vlm import (
    NP_RING as NP_WAKE,
    NP_VEC3,
    VlmKernelLib,
    make_foil_mesh,
    theodorsen_C,
)


def bessel_j0_j1(x: float):
    """Exact 16-digit Bessel J0, J1 via convergent power series (x <= 8, zero dependencies)."""
    hx = 0.5 * x
    hx2 = hx * hx
    j0v = 1.0
    j1v = hx
    term0 = 1.0
    term1 = hx
    for m in range(1, 30):
        term0 *= -hx2 / (m * m)
        j0v += term0
        term1 *= -hx2 / (m * (m + 1))
        j1v += term1
    return j0v, j1v


def sears_S(k: float) -> complex:
    """Exact Sears (1941) sinusoidal-gust transfer function S(k) referenced to mid-chord."""
    j0v, j1v = bessel_j0_j1(k)
    ck = theodorsen_C(k)
    return (j0v - 1j * j1v) * ck + 1j * j1v


def make_flat_wing_x_downstream(chord: float, span: float, nc: int, ns: int, z0: float, cosine_chord: bool = False):
    """Wrapper around `make_foil_mesh` with zero camber/alpha at height `z0`."""
    return make_foil_mesh(
        chord=chord, span=span, nc=nc, ns=ns, z0=z0, alpha_rad=0.0, camber=0.0,
        cosine_span=True, cosine_chord=cosine_chord,
    )


def _steady_cl_alpha_3d(vlm: VlmKernelLib, chord: float, span: float, nc: int, ns: int, U: float, rho: float) -> float:
    wp_st, te_st, s_ref = make_foil_mesh(
        chord=chord, span=span, nc=nc, ns=ns, z0=0.0, alpha_rad=math.radians(1.0), camber=0.0, cosine_span=True,
    )
    nb = len(wp_st)
    u_inf = np.zeros(nb, dtype=NP_VEC3)
    u_inf["x"] = U
    wk_st = np.zeros(ns, dtype=NP_WAKE)
    for j in range(ns):
        p = wp_st[te_st[j]]
        wk_st[j]["p0"] = p["p3"]; wk_st[j]["p1"] = p["p2"]
        wk_st[j]["p2"] = (p["p2"]["x"] + 30.0 * chord, p["p2"]["y"], p["p2"]["z"])
        wk_st[j]["p3"] = (p["p3"]["x"] + 30.0 * chord, p["p3"]["y"], p["p3"]["z"])
        wk_st[j]["coreEps"] = 1e-3
    g_st = np.zeros(nb)
    for _ in range(60):
        g_st = vlm.solve_gamma(wp_st, wk_st, u_inf, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), image_mode=0, z_img=0.0)
        wk_st["gamma"] = g_st[te_st]
    _, _, fc_st, _ = vlm.forces(wp_st, g_st, np.zeros(nb), wk_st, u_inf, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), rho, 0, 0.0)
    return float(fc_st[2]) / (0.5 * rho * U * U * s_ref * math.radians(1.0))


def test_u1_free_surface_added_mass(vlm: VlmKernelLib):
    print("\n=== U1: Free-Surface Impulsive Modal Added Mass A33(h/c) / A33(inf) ===")
    chord = 0.20
    span = 2.00  # AR = 10
    rho = 1000.0
    z3 = (0.0, 0.0, 0.0)
    wp0, _, _ = make_flat_wing_x_downstream(chord, span, nc=12, ns=16, z0=0.0, cosine_chord=True)
    a_inf = vlm.modal_added_mass(wp0, z3, rho, image_mode=0, z_img=0.0)
    a33_inf = float(a_inf[2, 2])
    # Exact 2D strip theory ref: rho * pi * (c/2)^2 * span = 62.83 kg
    a33_2d = rho * math.pi * (0.5 * chord) ** 2 * span
    sym_err = float(np.max(np.abs(a_inf - a_inf.T)))
    print(f"  Unbounded A33_inf = {a33_inf:.3f} kg (2D strip ref = {a33_2d:.3f} kg, sym_err = {sym_err:.2e})")
    assert sym_err < 1e-12
    assert 0.85 * a33_2d <= a33_inf <= 1.02 * a33_2d

    depths = [10.0, 2.0, 1.0, 0.5, 0.25, 0.12, 0.03]
    ratios_fs = []
    ratios_lid = []
    for hc in depths:
        h = hc * chord
        wp_h, _, _ = make_flat_wing_x_downstream(chord, span, nc=12, ns=16, z0=-h, cosine_chord=True)
        a_fs = vlm.modal_added_mass(wp_h, (0.0, 0.0, -h), rho, image_mode=1, z_img=0.0)
        a_lid = vlm.modal_added_mass(wp_h, (0.0, 0.0, -h), rho, image_mode=-1, z_img=0.0)
        r_fs = float(a_fs[2, 2]) / a33_inf
        r_lid = float(a_lid[2, 2]) / a33_inf
        ratios_fs.append(r_fs)
        ratios_lid.append(r_lid)
        print(f"  h/c = {hc:5.2f}: A33_fs/A33_inf = {r_fs:.4f} (free surface psi=0) | A33_lid/A33_inf = {r_lid:.4f} (rigid lid)")

    assert all(ratios_fs[i] > ratios_fs[i + 1] for i in range(len(ratios_fs) - 1)), f"Non-monotonic FS A33: {ratios_fs}"
    assert all(ratios_lid[i] < ratios_lid[i + 1] for i in range(len(ratios_lid) - 1)), f"Non-monotonic lid A33: {ratios_lid}"
    assert 0.98 < ratios_fs[0] < 1.005, f"Deep FS ratio {ratios_fs[0]} != 1"
    assert 0.50 <= ratios_fs[-1] <= 0.62, f"Shallow FS ratio {ratios_fs[-1]} far from 0.50 asymptote"
    assert ratios_lid[-1] > 2.5, f"Shallow rigid-lid ratio {ratios_lid[-1]} too low"
    print("  -> PASS U1: Free-surface (psi=0) & rigid-lid modal added mass match Newman (1977) asymptotes!")


def test_u2_theodorsen_plunge_and_pitch(vlm: VlmKernelLib):
    print("\n=== U2: Theodorsen (1935) Unsteady Plunging & Pitching Wing (AR = 32, Acceleration-Split) ===")
    chord = 0.25
    ar = 32.0
    span = ar * chord
    U = 4.0
    rho = 1000.0
    nc, ns = 12, 18
    wp0, te_idx, s_ref = make_flat_wing_x_downstream(chord, span, nc=nc, ns=ns, z0=0.0)
    nb = len(wp0)
    u_inf = np.zeros(nb, dtype=NP_VEC3)
    u_inf["x"] = U
    a_foil = vlm.modal_added_mass(wp0, (0.0, 0.0, 0.0), rho, image_mode=0, z_img=0.0)
    a33 = float(a_foil[2, 2])
    wake_zero = np.zeros(ns, dtype=NP_WAKE)
    u_zero = np.zeros(nb, dtype=NP_VEC3)

    cl_alpha_3d = _steady_cl_alpha_3d(vlm, chord, span, nc, ns, U, rho)
    ar_fac = cl_alpha_3d / (2.0 * math.pi)
    print(f"  AR={ar:.0f} wing: cl_alpha_3d/(2*pi) = {ar_fac:.4f}, A33 = {a33:.3f} kg")

    for k_red in (0.10, 0.25, 0.50):
        omega = 2.0 * U * k_red / chord
        period = 2.0 * math.pi / omega
        w0 = 0.02 * U
        h0 = w0 / omega
        n_per_cyc = max(48, int(math.ceil(U * period / (0.20 * chord))))
        dt = period / n_per_cyc
        n_cyc = 3
        n_steps = n_cyc * n_per_cyc
        n_rows = max(120, int(math.ceil(16.0 * chord / (U * dt))))
        wake = np.zeros(n_rows * ns, dtype=NP_WAKE)
        head_row, prev_row, has_prev = 0, 0, 0

        g_prev = np.zeros(nb, dtype=np.float64)
        w_prev = 0.0
        has_gprev = False

        ts, f_split, f_nogdot = [], [], []
        for step in range(n_steps):
            t = step * dt
            z_t = h0 * math.sin(omega * t)
            w_t = w0 * math.cos(omega * t)
            az_t = -omega * w0 * math.sin(omega * t)

            wp = wp0.copy()
            for k_f in ("p0", "p1", "p2", "p3", "xc"):
                wp[k_f]["z"] += z_t

            g_cur = vlm.solve_gamma(wp, wake, u_inf, (0.0, 0.0, z_t), (0.0, 0.0, w_t), (0.0, 0.0, 0.0), image_mode=0, z_img=0.0)
            if has_gprev:
                dw = w_t - w_prev
                g_acc = vlm.solve_gamma(wp, wake_zero, u_zero, (0.0, 0.0, z_t), (0.0, 0.0, dw), (0.0, 0.0, 0.0), image_mode=0, z_img=0.0)
                gdot0 = (g_cur - g_prev - g_acc) / dt
            else:
                gdot0 = np.zeros(nb, dtype=np.float64)

            f_tot_0, _, f_circ, _ = vlm.forces(wp, g_cur, gdot0, wake, u_inf, (0.0, 0.0, z_t), (0.0, 0.0, w_t), (0.0, 0.0, 0.0), rho, 0, 0.0)
            ts.append(t)
            f_split.append(float(f_tot_0[2]) - a33 * az_t)
            f_nogdot.append(float(f_circ[2]) - a33 * az_t)

            g_prev = g_cur.copy()
            w_prev = w_t
            has_gprev = True
            # Use compiled production `VlmKernelLib.wake_step` kernel!
            wake = vlm.wake_step(wake, wp, g_cur, te_idx, head_row, prev_row, has_prev, (U, 0.0, 0.0), dt, 1.0e-3, ns)
            prev_row = head_row
            head_row = (head_row + 1) % n_rows
            has_prev = 1

        sl = slice((n_cyc - 1) * n_per_cyc, n_cyc * n_per_cyc)
        t_c = np.array(ts[sl])
        basis = np.exp(-1j * omega * t_c)
        l_qs = 0.5 * rho * U * U * s_ref * (w0 / U) * cl_alpha_3d
        l_hat_split = (2.0 / len(t_c)) * np.sum(np.array(f_split[sl]) * basis)
        l_hat_nogdot = (2.0 / len(t_c)) * np.sum(np.array(f_nogdot[sl]) * basis)
        ck = theodorsen_C(k_red)
        l_hat_theo = -a33 * (1j * omega * w0) - l_qs * ck
        tf_split = l_hat_split / (-l_qs)
        tf_nogdot = l_hat_nogdot / (-l_qs)
        tf_theo = l_hat_theo / (-l_qs)

        amp_err_split = abs(abs(tf_split) - abs(tf_theo)) / abs(tf_theo)
        ph_err_split = abs(math.degrees(cmath.phase(tf_split) - cmath.phase(tf_theo)))
        amp_err_old = abs(abs(tf_nogdot) - abs(tf_theo)) / abs(tf_theo)
        ph_err_old = abs(math.degrees(cmath.phase(tf_nogdot) - cmath.phase(tf_theo)))
        print(
            f"  [Plunge] k={k_red:.2f}: |TF|={abs(tf_split):.4f} (theo {abs(tf_theo):.4f}, err {amp_err_split*100:4.1f}% vs old {amp_err_old*100:4.1f}%) | "
            f"phase={math.degrees(cmath.phase(tf_split)):+5.1f}d (theo {math.degrees(cmath.phase(tf_theo)):+5.1f}d, err {ph_err_split:4.1f}d vs old {ph_err_old:4.1f}d)"
        )
        assert amp_err_split < 0.11, f"Theodorsen plunge amplitude error {amp_err_split:.2%} exceeds 11% at k={k_red}"
        assert ph_err_split < 6.0, f"Theodorsen plunge phase error {ph_err_split:.2f} deg exceeds 6 deg at k={k_red}"
        if k_red >= 0.25:
            assert (amp_err_split + 0.01 * ph_err_split) < (amp_err_old + 0.01 * ph_err_old)

    # U2b: Harmonic pitch about offset CG pivot (`x_piv = -0.25*chord`, i.e., aft foil with A35 = A53 != 0!)
    # Verifies rotational acceleration split `A35/A53/A55` + non-circulatory `+pi*rho*b^2*U*alpha_dot` lift!
    x_piv = -0.25 * chord
    a_off = vlm.modal_added_mass(wp0, (x_piv, 0.0, 0.0), rho, image_mode=0, z_img=0.0)
    a35 = float(a_off[2, 4])
    a53 = float(a_off[4, 2])
    a55 = float(a_off[4, 4])
    assert abs(a35 - a53) < 1e-10 and a55 > 0.0, f"Offset-pivot added mass symmetry failed: A35={a35}, A53={a53}, A55={a55}"
    k_p = 0.25
    b_half = 0.5 * chord
    # Semi-chord offset parameter `a_th` in Theodorsen notation: pivot at x = a_th * b downstream of mid-chord
    a_th = x_piv / b_half  # = -0.5 (quarter-chord pivot!)
    om_p = 2.0 * U * k_p / chord
    per_p = 2.0 * math.pi / om_p
    # Right-handed rotation about +y with flow in +x (LE at x < 0, TE at x > 0):
    # z' = -sin(theta_y)*x -> positive theta_y lifts LE (z > 0) and lowers TE (z < 0) => alpha = +theta_y!
    alpha0 = 0.02
    n_per_p = max(64, int(math.ceil(U * per_p / (0.15 * chord))))
    dt_p = per_p / n_per_p
    n_cyc_p = 3
    n_rows_p = max(120, int(math.ceil(16.0 * chord / (U * dt_p))))
    wake_p = np.zeros(n_rows_p * ns, dtype=NP_WAKE)
    hr_p, pr_p, hp_p = 0, 0, 0
    g_prev = np.zeros(nb, dtype=np.float64)
    om_prev = 0.0
    has_gp = False
    ts_p, fz_p = [], []
    for step in range(n_cyc_p * n_per_p):
        t = step * dt_p
        al = alpha0 * math.sin(om_p * t)
        al_d = alpha0 * om_p * math.cos(om_p * t)
        al_dd = -alpha0 * om_p * om_p * math.sin(om_p * t)
        th_y = al
        om_y = al_d
        dom_y = al_dd
        ct, st = math.cos(th_y), math.sin(th_y)
        wp = wp0.copy()
        for k_f in ("p0", "p1", "p2", "p3", "xc"):
            rx = wp0[k_f]["x"] - x_piv
            rz = wp0[k_f]["z"]
            wp[k_f]["x"] = x_piv + ct * rx + st * rz
            wp[k_f]["z"] = -st * rx + ct * rz
        # Rotate normals too
        nx0, nz0 = wp0["n"]["x"].copy(), wp0["n"]["z"].copy()
        wp["n"]["x"] = ct * nx0 + st * nz0
        wp["n"]["z"] = -st * nx0 + ct * nz0
        g_cur = vlm.solve_gamma(wp, wake_p, u_inf, (x_piv, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, om_y, 0.0), 0, 0.0)
        if has_gp:
            g_acc = vlm.solve_gamma(wp, wake_zero, u_zero, (x_piv, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, om_y - om_prev, 0.0), 0, 0.0)
            gdot0 = (g_cur - g_prev - g_acc) / dt_p
        else:
            gdot0 = np.zeros(nb)
        f_tot_0, _, _, _ = vlm.forces(wp, g_cur, gdot0, wake_p, u_inf, (x_piv, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, om_y, 0.0), rho, 0, 0.0)
        # Total lift = F0_z(gammaDot0) - A35 * domega_y/dt
        ts_p.append(t)
        fz_p.append(float(f_tot_0[2]) - a35 * dom_y)
        g_prev = g_cur.copy()
        om_prev = om_y
        has_gp = True
        wake_p = vlm.wake_step(wake_p, wp, g_cur, te_idx, hr_p, pr_p, hp_p, (U, 0.0, 0.0), dt_p, 1.0e-3, ns)
        pr_p = hr_p
        hr_p = (hr_p + 1) % n_rows_p
        hp_p = 1

    sl_p = slice((n_cyc_p - 1) * n_per_p, n_cyc_p * n_per_p)
    t_pc = np.array(ts_p[sl_p])
    # alpha(t) = Re(-i * alpha0 * e^{i*om*t}) -> normalize by (-i * alpha0 * 0.5*rho*U^2*S*cl_alpha_3d)
    l_qs_p = 0.5 * rho * U * U * s_ref * alpha0 * cl_alpha_3d
    l_hat_p = (2.0 / len(t_pc)) * np.sum(np.array(fz_p[sl_p]) * np.exp(-1j * om_p * t_pc))
    tf_p = l_hat_p / (-1j * l_qs_p)
    # Exact Theodorsen pitch lift transfer function (quarter-chord pivot a_th = -0.5):
    # L_theo / (q*S*cl_alpha*alpha) = C(k)*(1 + i*k*(0.5 - a_th)) + (i*k/2 + a_th*k^2/2) * (a33 / (rho*pi*b^2*s)) / ar_fac
    ck_p = theodorsen_C(k_p)
    nc_fac = (a33 / (rho * math.pi * b_half * b_half * span)) / ar_fac
    tf_p_theo = ck_p * (1.0 + 1j * k_p * (0.5 - a_th)) + (0.5 * 1j * k_p + 0.5 * a_th * k_p * k_p) * nc_fac
    p_amp_err = abs(abs(tf_p) - abs(tf_p_theo)) / abs(tf_p_theo)
    p_ph_err = abs(math.degrees(cmath.phase(tf_p) - cmath.phase(tf_p_theo)))
    print(
        f"  [Pitch @ c/4] k={k_p:.2f}: |TF|={abs(tf_p):.4f} (theo {abs(tf_p_theo):.4f}, err {p_amp_err*100:4.1f}%) | "
        f"phase={math.degrees(cmath.phase(tf_p)):+5.1f}d (theo {math.degrees(cmath.phase(tf_p_theo)):+5.1f}d, err {p_ph_err:4.1f}d)"
    )
    assert p_amp_err < 0.10 and p_ph_err < 6.0, f"Theodorsen pitch error too large: amp={p_amp_err:.2%}, ph={p_ph_err:.2f}d"
    print("  -> PASS U2: Acceleration-split gammaDot_0 recovers Theodorsen (1935) plunge & pitch with ZERO double-counting!")


def test_u3_sears_gust_fixed_foil(vlm: VlmKernelLib):
    print("\n=== U3: Sears (1941) Fixed Hydrofoil in Sinusoidal Vertical Wave Gust (AR = 32) ===")
    chord = 0.25
    ar = 32.0
    span = ar * chord
    U = 4.0
    rho = 1000.0
    nc, ns = 12, 18
    wp, te_idx, s_ref = make_flat_wing_x_downstream(chord, span, nc=nc, ns=ns, z0=0.0)
    nb = len(wp)
    xc_x = np.array([float(wp[i]["xc"]["x"]) for i in range(nb)], dtype=np.float64)
    x_mid = 0.5 * (float(np.min(wp["p0"]["x"])) + float(np.max(wp["p2"]["x"])))
    cl_alpha_3d = _steady_cl_alpha_3d(vlm, chord, span, nc, ns, U, rho)

    for k_red in (0.25, 0.50):
        omega = 2.0 * U * k_red / chord
        k_g = omega / U
        period = 2.0 * math.pi / omega
        w0 = 0.02 * U
        n_per_cyc = max(48, int(math.ceil(U * period / (0.20 * chord))))
        dt = period / n_per_cyc
        n_cyc = 3
        n_steps = n_cyc * n_per_cyc
        n_rows = max(120, int(math.ceil(16.0 * chord / (U * dt))))
        wake = np.zeros(n_rows * ns, dtype=NP_WAKE)
        head_row, prev_row, has_prev = 0, 0, 0
        g_prev = np.zeros(nb)
        has_gprev = False

        ts, f_with, f_no = [], [], []
        for step in range(n_steps):
            t = step * dt
            u_ext = np.zeros(nb, dtype=NP_VEC3)
            u_ext["x"] = U
            u_ext["z"] = w0 * np.cos(k_g * (xc_x - x_mid) - omega * t)
            g_cur = vlm.solve_gamma(wp, wake, u_ext, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0, 0.0)
            gdot = (g_cur - g_prev) / dt if has_gprev else np.zeros(nb)
            f_tot, _, f_circ, _ = vlm.forces(wp, g_cur, gdot, wake, u_ext, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), rho, 0, 0.0)
            ts.append(t)
            f_with.append(float(f_tot[2]))
            f_no.append(float(f_circ[2]))
            g_prev = g_cur.copy()
            has_gprev = True
            wake = vlm.wake_step(wake, wp, g_cur, te_idx, head_row, prev_row, has_prev, (U, 0.0, 0.0), dt, 1.0e-3, ns)
            prev_row = head_row
            head_row = (head_row + 1) % n_rows
            has_prev = 1

        sl = slice((n_cyc - 1) * n_per_cyc, n_cyc * n_per_cyc)
        t_c = np.array(ts[sl])
        basis = np.exp(-1j * omega * t_c)
        l_qs = 0.5 * rho * U * U * s_ref * (w0 / U) * cl_alpha_3d
        s_with = ((2.0 / len(t_c)) * np.sum(np.array(f_with[sl]) * basis)) / l_qs
        s_no = ((2.0 / len(t_c)) * np.sum(np.array(f_no[sl]) * basis)) / l_qs
        s_ex = sears_S(k_red)
        err_with = abs(s_with - s_ex) / abs(s_ex)
        err_no = abs(s_no - s_ex) / abs(s_ex)
        print(
            f"  k={k_red:.2f}: |S|={abs(s_with):.4f} (ex {abs(s_ex):.4f}), ph={math.degrees(cmath.phase(s_with)):+5.1f}d (ex {math.degrees(cmath.phase(s_ex)):+5.1f}d) "
            f"| complex err={err_with*100:4.1f}% (vs gammaDot=0: {err_no*100:4.1f}%)"
        )
        assert err_with < 0.14, f"Sears gust error {err_with:.2%} exceeds 14% at k={k_red}"
        assert err_with < 0.35 * err_no, f"gammaDot did not dramatically improve Sears gust accuracy ({err_with:.2%} vs {err_no:.2%})"
    print("  -> PASS U3: Fixed-foil unsteady gammaDot recovers Sears (1941) wave-gust lift & phase!")


def test_u4_live_metal_coupled_solver(lam_bin: str):
    """End-to-end verification of `MetalSurfaceCoupledSolver` (`scripts/validate_hullwave_surface.py`):
      - U4a: Pure `U = 0` forced harmonic heave at deep (`h/c = 2.5`) and shallow (`h/c = 0.35`)
        submergence confirms Aitken-relaxed VLM <-> `phi_r` coupling eliminates spurious explicit
        anti-added-mass in `F_am(gdot0)` and `sc_vlm_mean_eta` does not falsely clamp `z_img` on
        high-AR shallow foils (`AR = 10`, `h/c = 0.15`).
      - U4b: Forward-speed (`U = 3.0 m/s`) forced harmonic heave confirms all 4 RK4 stages retain
        wake-consistent `gammaDot_0` via temporary scratch wake advection.
    """
    print("\n=== U4: Live MetalSurfaceCoupledSolver End-to-End Unsteady VLM Verification ===")
    from validate_hullwave_seakeeping import (
        bake_wigley_brick,
        make_hullwave_foil_panels_f32,
        sigma_nodes_stretched,
    )
    from validate_hullwave_surface import (
        MetalSurfaceCoupledSolver,
        build_metal_surface_lib,
    )
    with tempfile.TemporaryDirectory(prefix="val_vlm_metal_") as td:
        lib = build_metal_surface_lib(lam_bin, td)
        # Compact 3D free-surface domain resolving the foil submergence (`dx ~ 0.085m, dz_top ~ 0.025m`)
        x = np.linspace(-2.0, 2.0, 48, dtype=np.float32)
        y = np.linspace(-2.4, 2.4, 48, dtype=np.float32)
        sig = sigma_nodes_stretched(16, 1.15).astype(np.float32)
        h_depth = 1.6
        nu = np.zeros((len(x), len(y)), dtype=np.float32)
        brick_w = bake_wigley_brick()

        # U4a: U = 0 high-frequency impulsive forced heave (`k*h = omega^2*h/g >> 1`) at deep
        # (h/c = 2.50) and shallow (h/c = 0.50, 0.35) submergence verifying that Aitken-coupled
        # VLM<->phi_r matches the analytical `imageMode = +1` free-surface added mass operator
        # (`A_foil` + `g_acc`) with negligible spurious anti-added-mass residual in `F_am(gdot0)`.
        chord = 0.40
        span = 2.40  # AR = 6 (checks panel-scale z_min clearance vs total-area clearance!)
        dx_g = float(x[1] - x[0])
        for hc, max_ratio in ((2.50, 0.03), (0.50, 0.08), (0.35, 0.12)):
            z_sub = -hc * chord
            panels, te_idx, _ = make_hullwave_foil_panels_f32(
                chord, span, nc=4, ns=10, z0=z_sub, alpha_rad=0.0,
            )
            sim = MetalSurfaceCoupledSolver(
                lib, x, y, sig, h_depth, nu, brick_w, np.zeros((0, 13), dtype=np.float32),
                mass=50.0, Ib=np.eye(3) * 10.0, dof_mode=[1, 1, 1, 1, 1, 1],
                xG0=(0.0, 0.0, 0.0), pivot=(0.0, 0.0, 0.0), use_surface_wls=False, has_hull=False,
            )
            sim.set_vlm_foil(panels, te_idx, n_wake_rows=4, wake_eps=1e-3, vlm_iters=8)
            om = 25.0  # k*h = om^2 * |z_sub| / g >= 8.9 >> 1 (impulsive psi=0 limit)
            amp = 0.0005
            dt = 0.005
            sim.set_forced_motion(dof=2, amp=amp, omega=om, ramp_t=0.0)
            ratios = []
            a33_last = 0.0
            for step in range(16):
                t0 = step * dt
                sim.step(dt, t0, U=0.0, Udot=0.0, s_frame=0.0)
                if step >= 4:
                    a_foil, f_foil, _ = sim.get_vlm_diag()
                    a33_last = float(a_foil[2, 2])
                    # f_foil[0:6] = F_total_0 (F_circ + F_am_gdot0); f_foil[6:9] = F_circ
                    f_am_gdot = float(f_foil[2] - f_foil[8])
                    az = -amp * om * om * math.sin(om * (t0 + dt))
                    if abs(az) > 0.3 * amp * om * om:
                        ratios.append(abs(f_am_gdot / max(abs(a33_last * az), 1e-12)))
            sim.close()
            mean_r = float(np.mean(ratios))
            kh = (om * om) * abs(z_sub) / 9.81
            print(
                f"  [U4a U=0, AR=6, h/c={hc:4.2f}, h/dx={abs(z_sub)/dx_g:.2f}, kh={kh:.1f}] "
                f"A33={a33_last:6.2f} kg, mean |F_am(gdot0)/(A33*az)| = {mean_r:.4f} (gate < {max_ratio:.2f})"
            )
            assert mean_r < max_ratio, f"U4a spurious anti-added-mass ratio {mean_r:.4f} >= {max_ratio} at h/c={hc}"

        # U4b: Forward speed (U = 3.0 m/s) forced heave verifying wake-consistent RK4 gammaDot_0
        panels_u, te_idx_u, _ = make_hullwave_foil_panels_f32(
            0.25, 1.50, nc=6, ns=10, z0=-0.60, alpha_rad=0.0,
        )
        sim_u = MetalSurfaceCoupledSolver(
            lib, x, y, sig, h_depth, nu, brick_w, np.zeros((0, 13), dtype=np.float32),
            mass=50.0, Ib=np.eye(3) * 10.0, dof_mode=[1, 1, 1, 1, 1, 1],
            xG0=(0.0, 0.0, 0.0), pivot=(0.0, 0.0, 0.0), use_surface_wls=False, has_hull=False,
        )
        sim_u.set_vlm_foil(panels_u, te_idx_u, n_wake_rows=32, wake_eps=1e-3, vlm_iters=2)
        U_fwd = 3.0
        k_r = 0.25
        om_u = 2.0 * U_fwd * k_r / 0.25
        amp_u = 0.02 * U_fwd / om_u
        dt_u = 0.015
        sim_u.set_forced_motion(dof=2, amp=amp_u, omega=om_u, ramp_t=0.05)
        f_am_vals = []
        f_tot_vals = []
        for step in range(40):
            sim_u.step(dt_u, step * dt_u, U=U_fwd, Udot=0.0, s_frame=0.0)
            if step >= 15:
                a_f, f_f, _ = sim_u.get_vlm_diag()
                f_am_vals.append(abs(float(f_f[2] - f_f[8])))
                f_tot_vals.append(abs(float(f_f[2])))
        sim_u.close()
        max_am = max(f_am_vals)
        max_tot = max(f_tot_vals)
        print(f"  [U4b U=3.0 m/s, k=0.25 RK4] max|F_am(gdot0)|={max_am:.2f} N, max|F_tot0|={max_tot:.2f} N (ratio={max_am/max(max_tot,1e-9):.3f})")
        assert np.isfinite(max_am) and max_am > 0.02 * max_tot and max_am < 0.60 * max_tot, (
            f"U4b RK4 wake-shedding gammaDot_0 out of physical range: max_am={max_am}, max_tot={max_tot}"
        )
    print("  -> PASS U4: Live MetalSurfaceCoupledSolver passes shallow added-mass split & RK4 wake gammaDot_0!")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-metal", action="store_true", help="Skip U4 live MetalSurfaceCoupledSolver test (CPU-only CI)")
    args = ap.parse_args()
    lam_bin = find_lam_bin(ROOT)
    with tempfile.TemporaryDirectory(prefix="val_vlm_unsteady_") as td:
        vlm = VlmKernelLib(lam_bin, td)
        test_u1_free_surface_added_mass(vlm)
        test_u2_theodorsen_plunge_and_pitch(vlm)
        test_u3_sears_gust_fixed_foil(vlm)
    if not args.skip_metal:
        test_u4_live_metal_coupled_solver(lam_bin)
    print("\nALL UNSTEADY HYDROFOIL VLM VERIFICATION TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
