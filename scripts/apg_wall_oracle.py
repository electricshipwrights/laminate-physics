"""Shared 64-bit Python reference oracle for the van Driest (1956) / Townsend (1961) /
Mellor (1966) / Stratford (1959) mixing-length quadratic APG wall-law closure in
`stdlib/turbulence.lam` (`spaldingApgVelAndDeriv`, `spaldingApgWallLawWith`, `spaldingApgWallLaw`).
"""
from __future__ import annotations

import math

GL6_X = (
    0.033765242898423986,
    0.16939530676686774,
    0.38069040695840155,
    0.6193095930415985,
    0.8306046932331323,
    0.966234757101576,
)
GL6_W = (
    0.08566224618958517,
    0.1803807865240693,
    0.23395696728634552,
    0.23395696728634552,
    0.1803807865240693,
    0.08566224618958517,
)
VD_APLUS = 26.0
SPALDING_KAPPA = 0.41
SPALDING_INVE = 1.0 / 9.8


def spalding_apg_lref_py(u_pos: float, y_safe: float, nu_safe: float, alpha_p: float) -> float:
    nu_ap = nu_safe * abs(alpha_p)
    u_p = math.exp(math.log(nu_ap) / 3.0) if nu_ap > 1.0e-18 else 0.0
    u_vis = math.sqrt(max((u_pos * nu_safe) / y_safe, 0.0))
    u_log = 0.05 * u_pos
    u_ref = max(u_vis, u_log, u_p, 1.0e-12)
    y_star_ref = (y_safe * u_ref) / nu_safe
    return math.log(1.0 + y_star_ref * 0.125) if y_star_ref > 1.0e-6 else 0.0


def spalding_apg_vel_deriv_py(
    u_tau: float,
    y_safe: float,
    nu_safe: float,
    alpha_p: float,
    l_ref: float,
    kappa: float = SPALDING_KAPPA,
) -> tuple[float, float]:
    ut2 = u_tau * u_tau
    use_log = l_ref > 1.0e-4
    inv_elm1 = 1.0 / max(math.exp(l_ref) - 1.0, 1.0e-12) if use_log else 1.0
    inv_ap_nu = 1.0 / max(VD_APLUS * nu_safe, 1.0e-24)
    nu2 = nu_safe * nu_safe
    sqrt05 = math.sqrt(0.05)

    u_sum = 0.0
    du_sum = 0.0
    for t, w in zip(GL6_X, GL6_W):
        if use_log:
            e_lt = math.exp(l_ref * t)
            eta = y_safe * (e_lt - 1.0) * inv_elm1
            deta = y_safe * (l_ref * e_lt) * inv_elm1
        else:
            eta = y_safe * t
            deta = y_safe
        tau = ut2 + alpha_p * eta
        tau_min = 0.05 * ut2
        in_pos = tau >= tau_min
        tau_pos = tau if in_pos else tau_min
        s = math.sqrt(max(tau_pos, 0.0))
        if in_pos:
            ds_dut = (u_tau / s) if s > 1.0e-12 else 0.0
            dtp_dut = 2.0 * u_tau
        else:
            ds_dut = sqrt05
            dtp_dut = 0.10 * u_tau
        arg = min((eta * s) * inv_ap_nu, 40.0)
        em = math.exp(-arg)
        ell = kappa * eta * (1.0 - em)
        dell_dut = kappa * eta * em * (eta * inv_ap_nu) * ds_dut
        q = math.sqrt(nu2 + 4.0 * ell * ell * tau_pos)
        denom = nu_safe + q
        f = (2.0 * tau) / denom
        dq_dut = (4.0 * ell * dell_dut * tau_pos + 2.0 * ell * ell * dtp_dut) / max(q, 1.0e-24)
        df_dut = (4.0 * u_tau * denom - 2.0 * tau * dq_dut) / (denom * denom)
        u_sum += w * deta * f
        du_sum += w * deta * df_dut
    return u_sum, du_sum


def spalding_apg_nut_at_y_py(
    u_tau: float,
    y_safe: float,
    nu_safe: float,
    alpha_p: float,
    kappa: float = SPALDING_KAPPA,
) -> float:
    ut2 = u_tau * u_tau
    tau_pos = max(ut2 + alpha_p * y_safe, 0.05 * ut2)
    s = math.sqrt(max(tau_pos, 0.0))
    arg = min((y_safe * s) / max(VD_APLUS * nu_safe, 1.0e-24), 40.0)
    ell = kappa * y_safe * (1.0 - math.exp(-arg))
    q = math.sqrt(nu_safe * nu_safe + 4.0 * ell * ell * tau_pos)
    return max(0.5 * (q - nu_safe), 0.0)


def spalding_apg_wall_law_with_py(
    u_tan: float,
    y_wall: float,
    nu_mol: float,
    alpha_p: float,
    kappa: float = SPALDING_KAPPA,
    inv_e: float = SPALDING_INVE,
    tol: float = 1.0e-6,
) -> tuple[tuple[float, float], tuple[float, float]]:
    _ = inv_e
    u_pos = max(u_tan, 0.0)
    if u_pos <= 0.0:
        return (0.0, 0.0), (0.0, 0.0)
    y_safe = max(y_wall, 1.0e-12)
    nu_safe = max(nu_mol, 1.0e-12)
    l_ref = spalding_apg_lref_py(u_pos, y_safe, nu_safe, alpha_p)

    if alpha_p > 0.0:
        u_sep, _ = spalding_apg_vel_deriv_py(0.0, y_safe, nu_safe, alpha_p, l_ref, kappa)
        if u_pos <= u_sep:
            nu_t_sep = spalding_apg_nut_at_y_py(0.0, y_safe, nu_safe, alpha_p, kappa)
            return (0.0, nu_t_sep), (0.0, 0.0)

    u_vis = math.sqrt(max((u_pos * nu_safe) / y_safe, 0.0))
    u_fpg = math.sqrt(max(-alpha_p, 0.0) * y_safe)
    hi = max(u_vis, 0.25 * u_pos) + u_fpg
    for _ in range(4):
        u_hi, _ = spalding_apg_vel_deriv_py(hi, y_safe, nu_safe, alpha_p, l_ref, kappa)
        if u_hi >= u_pos:
            break
        hi = 2.0 * hi
    lo = 0.0
    u_log = 0.05 * u_pos
    ut = min(max(min(u_vis, u_log) + 0.7071067811865476 * u_fpg, 0.05 * hi), 0.95 * hi)
    done = False
    for _ in range(12):
        if done:
            break
        uv, duv = spalding_apg_vel_deriv_py(ut, y_safe, nu_safe, alpha_p, l_ref, kappa)
        res = uv - u_pos
        if abs(res) <= tol * max(u_pos, 1.0e-12):
            done = True
            break
        lo_n = ut if res < 0.0 else lo
        hi_n = ut if res > 0.0 else hi
        mid = 0.5 * (lo_n + hi_n)
        if duv > 1.0e-12:
            cand = ut - res / duv
            ut_new = cand if (cand >= lo_n and cand <= hi_n) else mid
        else:
            ut_new = mid
        now_done = abs(ut_new - ut) <= tol * max(ut_new, 1.0e-12)
        ut, lo, hi, done = ut_new, lo_n, hi_n, now_done

    u_tau = max(ut, 0.0)
    nu_t_wall = spalding_apg_nut_at_y_py(u_tau, y_safe, nu_safe, alpha_p, kappa)
    y_plus = (y_safe * u_tau) / nu_safe
    u_plus = (u_pos / u_tau) if u_tau > 1.0e-12 else 0.0
    return (u_tau, nu_t_wall), (y_plus, u_plus)


def spalding_apg_wall_law_py(
    u_tan: float, y_wall: float, nu_mol: float, alpha_p: float, tol: float = 1.0e-6
) -> tuple[tuple[float, float], tuple[float, float]]:
    return spalding_apg_wall_law_with_py(u_tan, y_wall, nu_mol, alpha_p, SPALDING_KAPPA, SPALDING_INVE, tol=tol)
