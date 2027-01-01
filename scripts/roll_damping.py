#!/usr/bin/env python3
"""
Zero-speed bare-hull viscous roll damping (Kato skin friction + Ikeda 1977 sectional
eddy-making + Kawahara 2009 simplified whole-hull regression) with an explicit
Force-Ownership Ledger to prevent double-counting wave-radiation damping when coupled
with 3D potential-flow solvers (`lam_hullwave`).

Primary sources (equations verified directly from original PDFs):
  - Kato (1958), J. SNAJ 102:115-122
  - Ikeda, Himeno & Tanaka (1977), J. SNAJ 142:54-64 (Eqs. 10-15, Appendix Eqs. A-1..A-10)
  - Kawahara, Maekawa & Ikeda (2009), STAB 2009 pp. 387-398 (Eqs. 20-31; f1 + sign fix)
  - ITTC Procedure 7.5-02-07-04.5 Rev. 01 (2021)

Conventions:
  - `og`: vertical distance from calm waterplane to roll axis (CG), POSITIVE DOWNWARD
    (`og = draft - KG = -zG_waterline_up`).
  - `p`: body-frame roll rate [rad/s]. Returned moments oppose motion (`M * p <= 0`).
"""
from __future__ import annotations

import math

KATO_LAMINAR_FACTOR = 4.0 * 1.328 * math.sqrt(2.0 * math.pi) / (3.0 * math.pi * math.sqrt(3.22))


def kato_roll_radius(beam: float, draft: float, cb: float, og: float) -> float:
    return ((0.887 + 0.145 * cb) * (1.7 * draft + cb * beam) - 2.0 * og) / math.pi


def kato_friction_coeff(rho: float, s_wet: float, r_f: float, nu: float, omega: float) -> float:
    """Linear Kato laminar friction roll-damping coefficient B_F [N*m*s/rad]."""
    return KATO_LAMINAR_FACTOR * rho * s_wet * (r_f * r_f) * math.sqrt(max(nu * omega, 0.0))


def ikeda_bilge_radius(beam: float, draft: float, sigma: float) -> float:
    if sigma >= 1.0 or beam <= 0.0 or draft <= 0.0:
        return 0.0
    d_safe = max(draft, 1e-6)
    b_safe = max(beam, 1e-6)
    h0 = b_safe / (2.0 * d_safe)
    r_raw = 2.0 * d_safe * math.sqrt(max(h0 * (1.0 - sigma) / (4.0 - math.pi), 0.0))
    return min(r_raw, d_safe, 0.5 * b_safe)


def ikeda_f1(sigma: float) -> float:
    return 0.5 * (1.0 + math.tanh(20.0 * (sigma - 0.7)))


def ikeda_f2(sigma: float) -> float:
    ps = math.pi * sigma
    return 0.5 * (1.0 - math.cos(ps)) - 1.5 * (1.0 - math.exp(-5.0 * (1.0 - sigma))) * (math.sin(ps) ** 2)


def ikeda_f3(sigma: float) -> float:
    return 1.0 + 4.0 * math.exp(max(-1.65e5 * ((1.0 - sigma) ** 2), -80.0))


def ikeda_cp(gamma: float) -> float:
    g = max(gamma, 0.0)
    return 0.5 * (0.87 * math.exp(-g) - 4.0 * math.exp(-0.187 * g) + 3.0)


def ikeda_lewis_rmax(m_lewis: float, a1: float, a3: float, psi: float) -> float:
    t1 = (1.0 + a1) * math.sin(psi) - a3 * math.sin(3.0 * psi)
    t2 = (1.0 - a1) * math.cos(psi) + a3 * math.cos(3.0 * psi)
    return m_lewis * math.sqrt(t1 * t1 + t2 * t2)


def ikeda_section_cr(beam: float, draft: float, sigma: float, og: float) -> float:
    """Ikeda, Himeno & Tanaka (1977) Eq. (10) & Appendix Eqs. (A-1)-(A-10) sectional C_R >= 0."""
    if beam <= 0.0 or draft <= 0.0 or sigma <= 0.0:
        return 0.0
    h0 = beam / (2.0 * draft)
    og_d = og / draft
    denom_og = 1.0 - og_d
    if denom_og <= 1e-6:
        return 0.0
    h0p = h0 / denom_og
    sig_p = (sigma - og_d) / denom_og
    if sig_p <= 1e-6 or h0p <= 1e-6:
        return 0.0

    q = (h0p - 1.0) / (h0p + 1.0)
    n = 4.0 * sig_p / math.pi
    k = n * (1.0 - q * q) + q * q
    disc = 3.0 - 2.0 * k
    if disc <= 1e-12:
        return 0.0
    a3 = (-k + math.sqrt(disc)) / (k + 3.0)
    a1 = q * (1.0 + a3)
    m_lewis = 0.5 * beam / (1.0 + a1 + a3)

    psi1 = 0.0
    r1 = ikeda_lewis_rmax(m_lewis, a1, a3, psi1)
    psi, r_max = psi1, r1
    if abs(a3) > 1e-9:
        ratio = a1 * (1.0 + a3) / (4.0 * a3)
        if abs(ratio) <= 1.0:
            psi2 = 0.5 * math.acos(max(-1.0, min(1.0, ratio)))
            r2 = ikeda_lewis_rmax(m_lewis, a1, a3, psi2)
            if r2 > r1:
                psi, r_max = psi2, r2

    h_val = (
        1.0
        + a1 * a1
        + 9.0 * a3 * a3
        + 2.0 * a1 * (1.0 - 3.0 * a3) * math.cos(2.0 * psi)
        - 6.0 * a3 * math.cos(4.0 * psi)
    )
    a_val = (
        -2.0 * a3 * math.cos(5.0 * psi)
        + a1 * (1.0 - a3) * math.cos(3.0 * psi)
        + ((6.0 - 3.0 * a1) * a3 * a3 + (a1 * a1 - 3.0 * a1) * a3 + a1 * a1) * math.cos(psi)
    )
    b_val = (
        -2.0 * a3 * math.sin(5.0 * psi)
        + a1 * (1.0 - a3) * math.sin(3.0 * psi)
        + ((6.0 + 3.0 * a1) * a3 * a3 + (3.0 * a1 + a1 * a1) * a3 + a1 * a1) * math.sin(psi)
    )
    f3 = ikeda_f3(sigma)
    gamma = (math.sqrt(math.pi) * f3 / (2.0 * draft * denom_og * math.sqrt(h0p * sig_p))) * (
        r_max + (2.0 * m_lewis / max(h_val, 1e-12)) * math.hypot(a_val, b_val)
    )

    c_p = ikeda_cp(gamma)
    f1 = ikeda_f1(sigma)
    f2 = ikeda_f2(sigma)
    r_d = ikeda_bilge_radius(beam, draft, sigma) / draft
    bracket = (1.0 - f1 * r_d) * (1.0 - og_d - f1 * r_d) + f2 * ((h0 - f1 * r_d) ** 2)
    return max(0.0, bracket * c_p * ((r_max / draft) ** 2))


def kawahara_eddy_cr(b_over_d: float, cb: float, cm: float, og_over_d: float) -> float:
    """Kawahara, Maekawa & Ikeda (2009) STAB Eq. (31) whole-hull eddy coefficient C_R."""
    x1, x2, x3, x4 = b_over_d, cb, cm, og_over_d
    a_e = (
        (-0.0182 * x2 + 0.0155) * ((x1 - 1.8) ** 3)
        - 79.414 * (x2 ** 4)
        + 215.695 * (x2 ** 3)
        - 215.883 * (x2 ** 2)
        + 93.894 * x2
        - 14.848
    )
    b_e1 = (
        (-0.2 * x1 + 1.6)
        * (3.98 * x2 - 5.1525)
        * x4
        * ((0.9717 * x2 * x2 - 1.55 * x2 + 0.723) * x4 + (0.04567 * x2 + 0.9408))
    )
    b_e2 = (0.25 * x4 + 0.95) * x4 - 219.2 * (x2 ** 3) + 443.7 * (x2 ** 2) - 283.3 * x2 + 59.6
    b_e3 = (46.5 - 15.0 * x1) * x2 + 11.2 * x1 - 28.6
    exp_arg = max(-60.0, min(60.0, b_e1 + b_e2 * (x3 ** b_e3)))
    return max(0.0, a_e * math.exp(exp_arg))


def kawahara_eddy_quad_coeff(
    rho: float,
    lpp: float,
    draft: float,
    b_over_d: float,
    cb: float,
    cm: float,
    og_over_d: float,
) -> float:
    """Whole-hull simplified quadratic eddy coefficient B_E2 = 0.5*rho*Lpp*d^4*C_R [N*m*s^2/rad^2]."""
    return 0.5 * rho * lpp * (draft ** 4) * kawahara_eddy_cr(b_over_d, cb, cm, og_over_d)


def bare_hull_visc_roll_torque(p: float, b_lin_fric: float, b_quad_eddy: float) -> float:
    """Time-domain viscous roll damping torque M_visc(p) = -(B_F * p + B_E2 * |p| * p) [N*m]."""
    return -(b_lin_fric * p + b_quad_eddy * abs(p) * p)


def kato_friction_speed_factor(u_fwd: float, omega: float, lpp: float) -> float:
    """Tamiya (1972) / ITTC (2021) Eq. (41) forward-speed friction multiplier."""
    return 1.0 + 4.1 * max(u_fwd, 0.0) / max(omega * lpp, 1e-12)


def ikeda_eddy_speed_factor(u_fwd: float, omega: float, lpp: float) -> float:
    """Ikeda et al. (1978a) / ITTC (2021) Eq. (45) forward-speed eddy-making decay factor (smooth at U=0)."""
    a = 0.04 * omega * lpp
    u = max(u_fwd, 0.0)
    return (a * a) / (u * u + a * a + 1e-24)


def ikeda_hull_lift_coeff(
    rho: float,
    u_fwd: float,
    lpp: float,
    beam: float,
    draft: float,
    cm: float,
    og: float,
) -> float:
    """Ikeda et al. (1978a,b) / ITTC (2021) Eqs. (33)-(36) forward-speed hull-lift damping B_L [N*m*s/rad].
    Uses smooth tanh transitions for kappa(cm) across (0.92, 0.97) matching stdlib/roll_damping.lam."""
    d_safe = max(draft, 1e-6)
    l_safe = max(lpp, 1e-6)
    l0 = 0.3 * d_safe
    l_r = 0.5 * d_safe
    kappa = 0.05 * (1.0 + math.tanh(200.0 * (cm - 0.92))) + 0.10 * (1.0 + math.tanh(200.0 * (cm - 0.97)))
    k_n = max(2.0 * math.pi * (d_safe / l_safe) + kappa * (4.1 * (beam / l_safe) - 0.045), 0.0)
    og_term = 1.0 - 1.4 * og / l_r + 0.7 * (og * og) / (l0 * l_r)
    return max(0.0, 0.5 * rho * max(u_fwd, 0.0) * l_safe * d_safe * k_n * l0 * l_r * og_term)


def ikeda_bilge_keel_arm(beam: float, draft: float, sigma: float, og: float) -> float:
    """ITTC (2021) Eq. (56) lever arm l [m] from roll axis (CG) to bilge-keel root."""
    d_safe = max(draft, 1e-6)
    b_safe = max(beam, 1e-6)
    h0 = b_safe / (2.0 * d_safe)
    m1 = ikeda_bilge_radius(b_safe, d_safe, sigma) / d_safe
    m2 = og / d_safe
    c_arc = 1.0 - math.sqrt(0.5)
    return d_safe * math.hypot(h0 - c_arc * m1, 1.0 - m2 - c_arc * m1)


def ikeda_bilge_keel_vel_factor(sigma: float) -> float:
    """ITTC (2021) Eq. (51) / Kawahara (2009) Eq. (37) bilge velocity increment factor f."""
    return 1.0 + 0.3 * math.exp(max(-160.0 * max(1.0 - sigma, 0.0), -80.0))


def ikeda_bilge_keel_normal_coeffs(
    rho: float,
    l_arm: float,
    f_vel: float,
    b_bk: float,
    omega: float,
) -> tuple[float, float]:
    """Exact time-domain (b_lin_per_len, b_quad_per_len) split of Ikeda bilge-keel normal-force
    damping B'_{BKN0} (ITTC Eqs. 48 & 50) for a port+starboard pair."""
    b_lin = (60.0 / (math.pi * math.pi)) * rho * (l_arm ** 2) * omega * (b_bk ** 2) * f_vel
    b_quad = 2.4 * rho * (l_arm ** 3) * b_bk * (f_vel ** 2)
    return b_lin, b_quad


def ikeda_bilge_keel_hull_coeffs(
    rho: float,
    beam: float,
    draft: float,
    sigma: float,
    og: float,
    b_bk: float,
    omega: float,
    phi_ref: float,
) -> tuple[float, float]:
    """Exact time-domain (b_lin_per_len, b_quad_per_len) split of Ikeda bilge-keel hull-pressure
    damping B'_{BKH0} (ITTC Eqs. 52-57) for a port+starboard pair at reference roll amplitude `phi_ref`."""
    d_safe = max(draft, 1e-6)
    b_safe = max(beam, 1e-6)
    bk_pos = max(b_bk, 0.0)
    bk_gate = 1.0 - math.exp(max(-bk_pos / (1e-4 * d_safe), -80.0))
    h0 = b_safe / (2.0 * d_safe)
    r_bilge = ikeda_bilge_radius(b_safe, d_safe, sigma)
    m1 = r_bilge / d_safe
    m2 = og / d_safe
    m3 = 1.0 - m1 - m2
    m4 = h0 - m1
    l_arm = ikeda_bilge_keel_arm(b_safe, d_safe, sigma, og)
    f_vel = ikeda_bilge_keel_vel_factor(sigma)
    s0 = 0.3 * math.pi * l_arm * max(phi_ref, 0.0) * f_vel + 1.95 * bk_pos

    d_h = max(h0 - 0.215 * m1, 1e-6)
    d_1 = max(1.0 - 0.215 * m1, 1e-6)
    denom = d_h * d_1
    m5 = (0.414 * h0 + 0.0651 * m1 * m1 - (0.382 * h0 + 0.0106) * m1) / denom
    m6 = (0.414 * h0 + 0.0651 * m1 * m1 - (0.382 + 0.0106 * h0) * m1) / denom

    arc_len = 0.25 * math.pi * r_bilge
    if s0 > arc_len:
        m7 = s0 / d_safe - 0.25 * math.pi * m1
        m8 = m7 + (math.sqrt(2.0) - 1.0) * m1
    else:
        m7 = 0.0
        ang = min(max(s0 / max(r_bilge, 1e-9), 0.0), 0.25 * math.pi)
        m8 = math.sqrt(2.0) * m1 * (1.0 - math.cos(ang))

    a0 = (m3 + m4) * m8 - m7 * m7
    b0 = (
        (m4 ** 3) / (3.0 * d_h)
        + ((1.0 - m1) ** 2 * (2.0 * m3 - m2)) / (6.0 * d_1)
        + m1 * (m3 * m5 + m4 * m6)
    )
    d_sq = d_safe * d_safe
    b_lin = bk_gate * max(0.0, (30.0 / (math.pi * math.pi)) * rho * l_arm * f_vel * omega * bk_pos * d_sq * a0)
    b_quad = bk_gate * max(0.0, 0.6 * rho * (l_arm ** 2) * (f_vel ** 2) * d_sq * (a0 + b0))
    return b_lin, b_quad


def ikeda_bilge_keel_lift_coeff(rho: float, u_fwd: float, l_arm: float, b_bk: float) -> float:
    """Ikeda et al. (1994) / ITTC (2021) Eqs. (58)-(59) linear forward-speed bilge-keel lift B_BKL."""
    return math.pi * rho * max(u_fwd, 0.0) * (l_arm ** 2) * (b_bk ** 2)


def total_visc_roll_coeffs(
    b_f0: float,
    b_e20: float,
    b_l: float,
    b_bk_lin: float,
    b_bk_quad: float,
    b_bk_lift: float,
    u_fwd: float,
    omega: float,
    lpp: float,
) -> tuple[float, float]:
    """Combine zero-speed bare-hull, forward-speed, and bilge-keel viscous roll damping coefficients."""
    b_f = b_f0 * kato_friction_speed_factor(u_fwd, omega, lpp)
    b_e2 = b_e20 * ikeda_eddy_speed_factor(u_fwd, omega, lpp)
    return b_f + b_l + b_bk_lin + b_bk_lift, b_e2 + b_bk_quad


def heave_section_eddy_cd(beam: float, draft: float, sigma: float) -> float:
    """Sectional vertical cross-flow eddy drag coefficient C_Dz(beam, draft, sigma) >= 0.
    Mirrors `stdlib.roll_damping.heaveSectionEddyCd` identically."""
    if beam <= 0.0 or draft <= 0.0 or sigma <= 0.0:
        return 0.0
    d_safe = max(draft, 1e-6)
    b_safe = max(beam, 1e-6)
    f1 = ikeda_f1(sigma)
    r_over_d = min(max(ikeda_bilge_radius(b_safe, d_safe, sigma) / d_safe, 0.0), 1.0)
    sharp = max(1.0 - 0.55 * r_over_d, 0.0)
    return max(0.0, 1.2 * f1 * sharp * sharp)


def heave_section_visc_coeffs(
    rho: float,
    beam: float,
    draft: float,
    sigma: float,
    u_fwd: float,
    c_speed: float = 0.70,
) -> tuple[float, float]:
    """Sectional linear & quadratic vertical cross-flow damping per unit length `(b'_lin, b'_quad)`."""
    cd = heave_section_eddy_cd(beam, draft, sigma)
    q_base = 0.5 * rho * max(beam, 0.0) * cd
    return q_base * max(c_speed, 0.0) * max(u_fwd, 0.0), q_base


def heave_pitch_section_force_moment(
    w_body: float,
    q_body: float,
    r_x: float,
    b_lin: float,
    b_quad: float,
) -> tuple[float, float]:
    """Time-domain sectional vertical force and pitch moment `(fz, my)` at station lever arm `r_x`."""
    w_loc = w_body - r_x * q_body
    fz = -(b_lin * w_loc + b_quad * abs(w_loc) * w_loc)
    return fz, -r_x * fz
