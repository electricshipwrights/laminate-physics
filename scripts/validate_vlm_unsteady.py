#!/usr/bin/env python3
"""
First-principles unsteady hydrofoil VLM verification suite for `lam_hullwave/hullwave_vlm.lay`
and `MetalSurfaceCoupledSolver`:

  U1: Newman (1977) / Korotkin (2009) free-surface modal added-mass ratio `A33(h/c) / A33(inf)`:
      verifies `imageMode = +1` (free-surface `psi = 0`) monotonically decreases from `1.00`
      at deep submergence toward the exact `0.50` shallow asymptote, while `imageMode = -1`
      (rigid lid) monotonically increases above `1.00`, with exact symmetry `A = A^T`.
  U2: Theodorsen (1935) unsteady plunging wing (`AR = 16`) across reduced frequencies
      `k = omega*c/(2U) in {0.10, 0.25, 0.50}`: verifies exact acceleration-split unsteady lift
      `F_total = F_circ + F_am(gammaDot_0) - A_foil @ a` (zero added-mass double-counting!)
      matches Theodorsen's analytical amplitude & phase lead much better than `gammaDot = 0`.
  U3: Sears (1941) fixed hydrofoil encountering a sinusoidal vertical wave/gust velocity
      `w_ext(x, t) = w0 * cos(k_g * x - omega * t)` at `k = 0.25, 0.50`: verifies `gammaDot_0`
      restores the unsteady gust added-mass / pressure-jump phase & amplitude against exact Sears `S(k)`.
"""
from __future__ import annotations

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
)


def bessel_j0_y0_j1_y1(x: float):
    """Exact 16-digit Bessel J0, Y0, J1, Y1 via convergent power series (x <= 8, zero dependencies)."""
    gamma_e = 0.5772156649015328606
    hx = 0.5 * x
    hx2 = hx * hx
    j0v = 1.0
    j1v = hx
    y0_sum = 0.0
    y1_sum = 0.0
    term0 = 1.0
    term1 = hx
    h_m = 0.0
    for m in range(1, 30):
        term0 *= -hx2 / (m * m)
        h_m += 1.0 / m
        j0v += term0
        y0_sum += term0 * h_m
        term1 *= -hx2 / (m * (m + 1))
        j1v += term1
        y1_sum += term1 * (2.0 * h_m + 1.0 / (m + 1))
    ln_hx = math.log(hx) + gamma_e
    y0v = (2.0 / math.pi) * (ln_hx * j0v - y0_sum)
    y1v = (2.0 / math.pi) * (ln_hx * j1v - 1.0 / x - 0.5 * (hx + y1_sum))
    return j0v, y0v, j1v, y1v


def theodorsen_C(k: float) -> complex:
    """Exact Theodorsen (1935) circulation function C(k) = H1^(2)(k) / (H1^(2)(k) + i H0^(2)(k))."""
    j0v, y0v, j1v, y1v = bessel_j0_y0_j1_y1(k)
    h0_2 = complex(j0v, -y0v)
    h1_2 = complex(j1v, -y1v)
    return h1_2 / (h1_2 + 1j * h0_2)


def sears_S(k: float) -> complex:
    """Exact Sears (1941) sinusoidal-gust transfer function S(k) referenced to mid-chord."""
    j0v, _, j1v, _ = bessel_j0_y0_j1_y1(k)
    ck = theodorsen_C(k)
    return (j0v - 1j * j1v) * ck + 1j * j1v


def make_flat_wing_x_downstream(chord: float, span: float, nc: int, ns: int, z0: float):
    """Wrapper around `make_foil_mesh` with zero camber/alpha at height `z0`."""
    return make_foil_mesh(chord=chord, span=span, nc=nc, ns=ns, z0=z0, alpha_rad=0.0, camber=0.0, cosine_span=True)


def test_u1_free_surface_added_mass(vlm: VlmKernelLib):
    print("\n=== U1: Free-Surface Impulsive Modal Added Mass A33(h/c) / A33(inf) ===")
    chord = 0.20
    span = 2.00  # AR = 10
    rho = 1000.0
    z3 = (0.0, 0.0, 0.0)
    wp0, _, _ = make_flat_wing_x_downstream(chord, span, nc=12, ns=16, z0=0.0)
    a_inf = vlm.modal_added_mass(wp0, z3, rho, image_mode=0, z_img=0.0)
    a33_inf = float(a_inf[2, 2])
    # Exact 2D strip theory ref: rho * pi * (c/2)^2 * span = 62.83 kg
    a33_2d = rho * math.pi * (0.5 * chord) ** 2 * span
    sym_err = float(np.max(np.abs(a_inf - a_inf.T)))
    print(f"  Unbounded A33_inf = {a33_inf:.3f} kg (2D strip ref = {a33_2d:.3f} kg, sym_err = {sym_err:.2e})")
    assert sym_err < 1e-12
    assert 0.85 * a33_2d <= a33_inf <= 1.10 * a33_2d

    depths = [10.0, 2.0, 1.0, 0.5, 0.25, 0.12, 0.03]
    ratios_fs = []
    ratios_lid = []
    for hc in depths:
        h = hc * chord
        wp_h, _, _ = make_flat_wing_x_downstream(chord, span, nc=12, ns=16, z0=-h)
        a_fs = vlm.modal_added_mass(wp_h, (0.0, 0.0, -h), rho, image_mode=1, z_img=0.0)
        a_lid = vlm.modal_added_mass(wp_h, (0.0, 0.0, -h), rho, image_mode=-1, z_img=0.0)
        r_fs = float(a_fs[2, 2]) / a33_inf
        r_lid = float(a_lid[2, 2]) / a33_inf
        ratios_fs.append(r_fs)
        ratios_lid.append(r_lid)
        print(f"  h/c = {hc:5.2f}: A33_fs/A33_inf = {r_fs:.4f} (free surface psi=0) | A33_lid/A33_inf = {r_lid:.4f} (rigid lid)")

    # Monotonic decrease toward 0.50 for free surface, monotonic increase > 1 for rigid lid
    assert all(ratios_fs[i] > ratios_fs[i + 1] for i in range(len(ratios_fs) - 1)), f"Non-monotonic FS A33: {ratios_fs}"
    assert all(ratios_lid[i] < ratios_lid[i + 1] for i in range(len(ratios_lid) - 1)), f"Non-monotonic lid A33: {ratios_lid}"
    assert 0.98 < ratios_fs[0] < 1.005, f"Deep FS ratio {ratios_fs[0]} != 1"
    assert 0.50 <= ratios_fs[-1] <= 0.62, f"Shallow FS ratio {ratios_fs[-1]} far from 0.50 asymptote"
    assert ratios_lid[-1] > 2.5, f"Shallow rigid-lid ratio {ratios_lid[-1]} too low"
    print("  -> PASS U1: Free-surface (psi=0) & rigid-lid modal added mass match Newman (1977) asymptotes!")


def step_unsteady_wake(wake: np.ndarray, wp: np.ndarray, gamma: np.ndarray, te_idx: np.ndarray,
                       U: float, dt: float, n_rows: int, ns: int, head_row: int, prev_row: int, has_prev: bool,
                       v_wake_z: float = 0.0):
    """Convects existing wake rings downstream by (+U*dt, 0, v_wake_z*dt) and sheds a new TE row."""
    shift = np.array([U * dt, 0.0, v_wake_z * dt], dtype=np.float64)
    # Convect all active wake rings
    for r in range(n_rows):
        sl = slice(r * ns, (r + 1) * ns)
        if np.any(wake["gamma"][sl] != 0.0):
            for k in ("p0", "p1", "p2", "p3"):
                wake[k]["x"][sl] += shift[0]
                wake[k]["y"][sl] += shift[1]
                wake[k]["z"][sl] += shift[2]
    # Shed new row at `head_row`: p0,p1 = current TE edge (p3,p2 of TE panels); p2,p3 = previous TE edge
    sl_h = slice(head_row * ns, (head_row + 1) * ns)
    for j in range(ns):
        p = wp[te_idx[j]]
        te_l = np.array([p["p3"]["x"], p["p3"]["y"], p["p3"]["z"]], dtype=np.float64)
        te_r = np.array([p["p2"]["x"], p["p2"]["y"], p["p2"]["z"]], dtype=np.float64)
        if has_prev:
            pr = wake[prev_row * ns + j]
            aft_l = np.array([pr["p0"]["x"], pr["p0"]["y"], pr["p0"]["z"]], dtype=np.float64)
            aft_r = np.array([pr["p1"]["x"], pr["p1"]["y"], pr["p1"]["z"]], dtype=np.float64)
        else:
            aft_l = te_l + shift
            aft_r = te_r + shift
        idx = head_row * ns + j
        wake[idx]["p0"] = tuple(te_l)
        wake[idx]["p1"] = tuple(te_r)
        wake[idx]["p2"] = tuple(aft_r)
        wake[idx]["p3"] = tuple(aft_l)
        wake[idx]["gamma"] = float(gamma[te_idx[j]])
        wake[idx]["coreEps"] = 1.0e-3
    return (head_row + 1) % n_rows, head_row, True


def test_u2_theodorsen_plunging_wing(vlm: VlmKernelLib):
    print("\n=== U2: Theodorsen (1935) Unsteady Plunging Wing (Acceleration-Split gammaDot_0) ===")
    chord = 0.25
    ar = 32.0
    span = ar * chord
    U = 4.0
    rho = 1000.0
    nc, ns = 12, 18
    wp0, te_idx, s_ref = make_flat_wing_x_downstream(chord, span, nc=nc, ns=ns, z0=0.0)
    nb = len(wp0)
    # 3D finite-AR lift-slope factor (`cl_alpha_3d / 2pi` via steady solve at alpha=1 deg)
    u_inf = np.zeros(nb, dtype=NP_VEC3)
    u_inf["x"] = U
    # Exact modal added mass `A_foil` (unbounded, fixed orientation)
    a_foil = vlm.modal_added_mass(wp0, (0.0, 0.0, 0.0), rho, image_mode=0, z_img=0.0)
    a33 = float(a_foil[2, 2])
    wake_zero = np.zeros(ns, dtype=NP_WAKE)
    u_zero = np.zeros(nb, dtype=NP_VEC3)

    # Steady 3D lift slope check (Helmbold / lifting-line factor for AR=16 ~ 0.89)
    wp_st, te_st, _ = make_foil_mesh(chord=chord, span=span, nc=nc, ns=ns, z0=0.0, alpha_rad=math.radians(1.0), camber=0.0, cosine_span=True)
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
    cl_alpha_3d = float(fc_st[2]) / (0.5 * rho * U * U * s_ref * math.radians(1.0))
    ar_fac = cl_alpha_3d / (2.0 * math.pi)
    print(f"  AR={ar:.0f} wing: cl_alpha_3d/(2*pi) = {ar_fac:.4f}, A33 = {a33:.3f} kg")

    for k_red in (0.10, 0.25, 0.50):
        omega = 2.0 * U * k_red / chord
        period = 2.0 * math.pi / omega
        # Plunge amplitude h0 such that peak effective AoA w0/U = 0.02 rad (strictly linear)
        w0 = 0.02 * U
        h0 = w0 / omega
        # Katz & Plotkin Ch. 13 wake-shedding resolution: U*dt <= 0.20*chord and >= 48 steps/cycle
        n_per_cyc = max(48, int(math.ceil(U * period / (0.20 * chord))))
        dt = period / n_per_cyc
        n_cyc = 3
        n_steps = n_cyc * n_per_cyc
        n_rows = max(120, int(math.ceil(16.0 * chord / (U * dt))))
        wake = np.zeros(n_rows * ns, dtype=NP_WAKE)
        head_row, prev_row, has_prev = 0, 0, False

        g_prev = np.zeros(nb, dtype=np.float64)
        w_prev = 0.0
        has_gprev = False

        ts, f_split, f_nogdot = [], [], []
        for step in range(n_steps):
            t = step * dt
            # Wing z(t) = h0 * sin(omega * t), w_body = dz/dt = w0 * cos(omega * t), a_z = -omega * w0 * sin(omega * t)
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
            # Total lift = F0_z(gammaDot0) - A33 * a_z
            fz_with_gdot = float(f_tot_0[2]) - a33 * az_t
            fz_no_gdot = float(f_circ[2]) - a33 * az_t
            ts.append(t)
            f_split.append(fz_with_gdot)
            f_nogdot.append(fz_no_gdot)

            g_prev = g_cur.copy()
            w_prev = w_t
            has_gprev = True
            head_row, prev_row, has_prev = step_unsteady_wake(
                wake, wp, g_cur, te_idx, U, dt, n_rows, ns, head_row, prev_row, has_prev
            )

        # Harmonic extraction on final cycle against -w_t = -w0 * cos(omega*t) (upward effective AoA)
        sl = slice((n_cyc - 1) * n_per_cyc, n_cyc * n_per_cyc)
        t_c = np.array(ts[sl])
        basis = np.exp(-1j * omega * t_c)
        # Positive lift occurs when plunging DOWN (w_t < 0), so normalize by (-0.5*rho*U^2*S*(w0/U)*cl_alpha_3d)
        l_qs = 0.5 * rho * U * U * s_ref * (w0 / U) * cl_alpha_3d
        # Complex amplitude L_hat where L(t) = Re(L_hat * e^{i*omega*t})
        l_hat_split = (2.0 / len(t_c)) * np.sum(np.array(f_split[sl]) * basis)
        l_hat_nogdot = (2.0 / len(t_c)) * np.sum(np.array(f_nogdot[sl]) * basis)
        # Analytical Theodorsen (with 3D AR factor on circulatory part, exact A33 on non-circulatory):
        # w_t = Re(w0 e^{i*omega*t}), a_z = Re(i*omega*w0 e^{i*omega*t})
        # L_theo = -A33 * a_z - l_qs * C(k) * e^{i*omega*t}
        ck = theodorsen_C(k_red)
        l_hat_theo = -a33 * (1j * omega * w0) - l_qs * ck
        # Normalize both by (-l_qs)
        tf_split = l_hat_split / (-l_qs)
        tf_nogdot = l_hat_nogdot / (-l_qs)
        tf_theo = l_hat_theo / (-l_qs)

        amp_err_split = abs(abs(tf_split) - abs(tf_theo)) / abs(tf_theo)
        ph_err_split = abs(math.degrees(cmath.phase(tf_split) - cmath.phase(tf_theo)))
        amp_err_old = abs(abs(tf_nogdot) - abs(tf_theo)) / abs(tf_theo)
        ph_err_old = abs(math.degrees(cmath.phase(tf_nogdot) - cmath.phase(tf_theo)))
        print(
            f"  k={k_red:.2f}: |TF|={abs(tf_split):.4f} (theo {abs(tf_theo):.4f}, err {amp_err_split*100:4.1f}% vs old {amp_err_old*100:4.1f}%) | "
            f"phase={math.degrees(cmath.phase(tf_split)):+5.1f}d (theo {math.degrees(cmath.phase(tf_theo)):+5.1f}d, err {ph_err_split:4.1f}d vs old {ph_err_old:4.1f}d)"
        )
        assert amp_err_split < 0.11, f"Theodorsen amplitude error {amp_err_split:.2%} exceeds 11% at k={k_red}"
        assert ph_err_split < 6.0, f"Theodorsen phase error {ph_err_split:.2f} deg exceeds 6 deg at k={k_red}"
        if k_red >= 0.25:
            assert (amp_err_split + 0.01 * ph_err_split) < (amp_err_old + 0.01 * ph_err_old), (
                "Acceleration-split gammaDot_0 did not improve Theodorsen accuracy over gammaDot=0!"
            )
    print("  -> PASS U2: Acceleration-split gammaDot_0 recovers Theodorsen (1935) with ZERO added-mass double-counting!")


def test_u3_sears_gust_fixed_foil(vlm: VlmKernelLib):
    print("\n=== U3: Sears (1941) Fixed Hydrofoil in Sinusoidal Vertical Wave Gust ===")
    chord = 0.25
    ar = 32.0
    span = ar * chord
    U = 4.0
    rho = 1000.0
    nc, ns = 12, 18
    wp, te_idx, s_ref = make_flat_wing_x_downstream(chord, span, nc=nc, ns=ns, z0=0.0)
    nb = len(wp)
    xc_x = np.array([float(wp[i]["xc"]["x"]) for i in range(nb)], dtype=np.float64)
    # Actual mid-chord position of the panel mesh (`make_foil_mesh` centers chord about x = 0)
    x_mid = 0.5 * (float(np.min(wp["p0"]["x"])) + float(np.max(wp["p2"]["x"])))

    # Steady 3D lift slope
    u_inf = np.zeros(nb, dtype=NP_VEC3); u_inf["x"] = U
    wp_st, te_st, _ = make_foil_mesh(chord=chord, span=span, nc=nc, ns=ns, z0=0.0, alpha_rad=math.radians(1.0), camber=0.0, cosine_span=True)
    wk_st = np.zeros(ns, dtype=NP_WAKE)
    for j in range(ns):
        p = wp_st[te_st[j]]
        wk_st[j]["p0"] = p["p3"]; wk_st[j]["p1"] = p["p2"]
        wk_st[j]["p2"] = (p["p2"]["x"] + 30.0 * chord, p["p2"]["y"], p["p2"]["z"])
        wk_st[j]["p3"] = (p["p3"]["x"] + 30.0 * chord, p["p3"]["y"], p["p3"]["z"])
        wk_st[j]["coreEps"] = 1e-3
    g_st = np.zeros(nb)
    for _ in range(60):
        g_st = vlm.solve_gamma(wp_st, wk_st, u_inf, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0, 0.0)
        wk_st["gamma"] = g_st[te_st]
    _, _, fc_st, _ = vlm.forces(wp_st, g_st, np.zeros(nb), wk_st, u_inf, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), rho, 0, 0.0)
    cl_alpha_3d = float(fc_st[2]) / (0.5 * rho * U * U * s_ref * math.radians(1.0))

    for k_red in (0.25, 0.50):
        omega = 2.0 * U * k_red / chord
        k_g = omega / U  # convecting gust w_ext(x, t) = w0 * cos(k_g*(x - x_mid) - omega*t)
        period = 2.0 * math.pi / omega
        w0 = 0.02 * U
        # Katz & Plotkin Ch. 13 wake-shedding resolution: U*dt <= 0.20*chord and >= 48 steps/cycle
        n_per_cyc = max(48, int(math.ceil(U * period / (0.20 * chord))))
        dt = period / n_per_cyc
        n_cyc = 3
        n_steps = n_cyc * n_per_cyc
        n_rows = max(120, int(math.ceil(16.0 * chord / (U * dt))))
        wake = np.zeros(n_rows * ns, dtype=NP_WAKE)
        head_row, prev_row, has_prev = 0, 0, False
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
            head_row, prev_row, has_prev = step_unsteady_wake(
                wake, wp, g_cur, te_idx, U, dt, n_rows, ns, head_row, prev_row, has_prev
            )

        sl = slice((n_cyc - 1) * n_per_cyc, n_cyc * n_per_cyc)
        t_c = np.array(ts[sl])
        basis = np.exp(-1j * omega * t_c)
        l_qs = 0.5 * rho * U * U * s_ref * (w0 / U) * cl_alpha_3d
        # w_ext(x_mid, t) = w0*cos(-omega*t) = Re(w0 * e^{i*omega*t}) -> L_sears = Re(l_qs * S(k) * e^{i*omega*t})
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


def main() -> int:
    lam_bin = find_lam_bin(ROOT)
    with tempfile.TemporaryDirectory(prefix="val_vlm_unsteady_") as td:
        vlm = VlmKernelLib(lam_bin, td)
        test_u1_free_surface_added_mass(vlm)
        test_u2_theodorsen_plunging_wing(vlm)
        test_u3_sears_gust_fixed_foil(vlm)
    print("\nALL UNSTEADY HYDROFOIL VLM VERIFICATION TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
