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

from dataclasses import dataclass
import math
import numpy as np

KATO_LAMINAR_FACTOR = 4.0 * 1.328 * math.sqrt(2.0 * math.pi) / (3.0 * math.pi * math.sqrt(3.22))


@dataclass(frozen=True)
class RollForceLedger:
    """Explicit force-ownership ledger ensuring wave-radiation and viscous roll damping
    never have duplicate or missing owners."""
    wave_radiation_owner: str = "potential_flow"  # "potential_flow" | "vof" | "empirical"
    viscous_roll_owner: str = "ikeda_kato"        # "none" | "ikeda_kato" | "kawahara_kato" | "vof"
    include_ikeda_wave_term: bool = False

    def validate(self) -> None:
        if self.wave_radiation_owner in ("potential_flow", "vof") and self.include_ikeda_wave_term:
            raise ValueError(
                "ForceLedger violation: Ikeda wave-making term (B_W) cannot be enabled when "
                f"{self.wave_radiation_owner!r} already owns wave-radiation damping."
            )
        if self.wave_radiation_owner == "vof" and self.viscous_roll_owner in ("ikeda_kato", "kawahara_kato"):
            raise ValueError(
                "ForceLedger violation: empirical Ikeda/Kato viscous roll damping cannot be layered "
                "on top of a viscous VOF solver (`lam_seakeeping`)."
            )


def kato_roll_radius(beam: float, draft: float, cb: float, og: float) -> float:
    return ((0.887 + 0.145 * cb) * (1.7 * draft + cb * beam) - 2.0 * og) / math.pi


def kato_wetted_area_approx(lpp: float, draft: float, cb: float, beam: float) -> float:
    return lpp * (1.75 * draft + cb * beam)


def kato_friction_coeff(rho: float, s_wet: float, r_f: float, nu: float, omega: float) -> float:
    """Linear Kato laminar friction roll-damping coefficient B_F [N*m*s/rad]."""
    return KATO_LAMINAR_FACTOR * rho * s_wet * (r_f * r_f) * math.sqrt(max(nu * omega, 0.0))


def ikeda_bilge_radius(beam: float, draft: float, sigma: float) -> float:
    if sigma >= 1.0:
        return 0.0
    h0 = beam / (2.0 * draft)
    r_raw = 2.0 * draft * math.sqrt(max(h0 * (1.0 - sigma) / (4.0 - math.pi), 0.0))
    return min(r_raw, draft, 0.5 * beam)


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


def ikeda_hull_eddy_quad_coeff(
    rho: float,
    sections: list[tuple[float, float, float, float]],
    og: float,
) -> float:
    """Integrate sectional eddy quadratic damping coefficient B_E2 = 0.5*rho * sum(d_s^4 * C_R * dx) [N*m*s^2/rad^2].
    Each section tuple is `(beam_s, draft_s, sigma_s, dx_s)`."""
    total = 0.0
    for b_s, d_s, sig_s, dx_s in sections:
        cr = ikeda_section_cr(b_s, d_s, sig_s, og)
        total += 0.5 * rho * (d_s ** 4) * cr * dx_s
    return total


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


def extract_sections_from_wigley(
    L: float,
    B: float,
    T: float,
    n_stations: int = 81,
    a2: float = 0.0,
) -> list[tuple[float, float, float, float]]:
    """Extract midpoint cross-sections `(beam_s, draft_s, sigma_s, dx_s)` for a Wigley hull.
    For parabolic sections `y(z) = y_wl(x) * (1 - (z/T)^2)`, area coefficient `sigma = 2/3` everywhere."""
    dx = L / n_stations
    sections = []
    for i in range(n_stations):
        xi = -1.0 + 2.0 * (i + 0.5) / n_stations
        wl_fac = max(0.0, (1.0 - xi * xi) * (1.0 + a2 * xi * xi))
        b_s = B * wl_fac
        if b_s > 1e-6:
            sections.append((b_s, T, 2.0 / 3.0, dx))
    return sections


def extract_sections_from_tris(
    tris: np.ndarray,
    n_stations: int = 81,
    z_wl: float = 0.0,
) -> list[tuple[float, float, float, float]]:
    """Extract midpoint immersed cross-sections `(beam_s, draft_s, sigma_s, dx_s)` directly from
    a 3D triangulated hull (`(N, 3, 3)` or `(N, 13)` packed HullWave array in z-up waterline frame)."""
    pts = tris[:, :9].reshape(-1, 3, 3) if tris.ndim == 2 else tris
    xs = pts[:, :, 0]
    ys = pts[:, :, 1]
    zs = pts[:, :, 2]
    wet_mask = zs.min(axis=1) < z_wl
    if not np.any(wet_mask):
        return []
    x_min = float(xs[wet_mask].min())
    x_max = float(xs[wet_mask].max())
    dx = (x_max - x_min) / n_stations
    sections = []
    for i in range(n_stations):
        xm = x_min + (i + 0.5) * dx
        # Collect (y, z) intersection segments of plane x = xm with all triangles below z_wl
        in_x = (xs.min(axis=1) <= xm) & (xs.max(axis=1) >= xm) & wet_mask
        if not np.any(in_x):
            continue
        sub = pts[in_x]
        segs = []
        for tri in sub:
            hits = []
            for e0, e1 in ((0, 1), (1, 2), (2, 0)):
                x0, x1 = tri[e0, 0], tri[e1, 0]
                if (x0 - xm) * (x1 - xm) <= 0.0 and abs(x1 - x0) > 1e-12:
                    t = (xm - x0) / (x1 - x0)
                    y = tri[e0, 1] + t * (tri[e1, 1] - tri[e0, 1])
                    z = tri[e0, 2] + t * (tri[e1, 2] - tri[e0, 2])
                    hits.append((abs(y), z))
            if len(hits) < 2:
                continue
            # Take the two farthest intersection points of the plane with this triangle
            p0, p1 = hits[0], hits[-1]
            y0, z0 = p0
            y1, z1 = p1
            if z0 > z_wl and z1 > z_wl:
                continue
            # Clip segment against z <= z_wl
            if z0 > z_wl:
                s = (z_wl - z1) / max(z0 - z1, 1e-12)
                y0, z0 = y1 + s * (y0 - y1), z_wl
            elif z1 > z_wl:
                s = (z_wl - z0) / max(z1 - z0, 1e-12)
                y1, z1 = y0 + s * (y1 - y0), z_wl
            segs.append((y0, z0, y1, z1))
        if not segs:
            continue
        z_bot = min(min(s[1], s[3]) for s in segs)
        d_s = z_wl - z_bot
        if d_s <= 1e-6:
            continue
        # Evaluate exact half-breadth envelope y(z) at 64 vertical midpoint levels across [z_bot, z_wl]
        n_z = 64
        dz = d_s / n_z
        z_mid = z_bot + (np.arange(n_z) + 0.5) * dz
        y_env = np.zeros(n_z, dtype=np.float64)
        for (y0, z0, y1, z1) in segs:
            zlo, zhi = (z0, z1) if z0 <= z1 else (z1, z0)
            if zhi - zlo <= 1e-12:
                k = int(min(max(math.floor((z0 - z_bot) / dz), 0), n_z - 1))
                y_env[k] = max(y_env[k], y0, y1)
            else:
                m = (z_mid >= zlo - 1e-9) & (z_mid <= zhi + 1e-9)
                if np.any(m):
                    t = (z_mid[m] - z0) / (z1 - z0)
                    y_vals = y0 + t * (y1 - y0)
                    y_env[m] = np.maximum(y_env[m], y_vals)
        nz = np.nonzero(y_env > 0.0)[0]
        if len(nz) < 1:
            continue
        if len(nz) < n_z:
            y_env = np.interp(np.arange(n_z), nz, y_env[nz])
        b_s = 2.0 * float(y_env.max())
        area_s = 2.0 * float(np.sum(y_env) * dz)
        sig_s = min(max(area_s / max(b_s * d_s, 1e-12), 0.05), 0.999)
        sections.append((b_s, d_s, sig_s, dx))
    return sections


def kawahara_methodical_hull_sections(
    L: float,
    b_over_d: float,
    cb: float,
    cm: float,
    cw: float | None = None,
    pmb: float | None = None,
    n_stations: int = 81,
) -> tuple[float, float, list[tuple[float, float, float, float]]]:
    """Construct Kawahara et al. (2009) methodical hull sections with parallel middle body `pmb`
    and fullness-matched sectional area (`Cb = Cp * Cm`) and waterplane (`Cw`) curves for
    self-consistency cross-checking between sectional Ikeda (1977) and Kawahara Eq. (31)."""
    cp = cb / cm
    d = L / (6.0 * b_over_d)
    B = b_over_d * d
    if pmb is None:
        pmb = min(0.6, max(0.0, 2.0 * (cb - 0.525)))
    if cw is None:
        cw = min(0.95, cb + 0.14)

    # Integral of y1(u) over [0,1] = pmb + (1 - pmb) * p_s / (p_s + 1) = cp
    f_end = min(0.95, max((cp - pmb) / max(1.0 - pmb, 1e-3), 0.1))
    p_s = f_end / max(1.0 - f_end, 1e-3)
    f_w = min(0.95, max((cw - pmb) / max(1.0 - pmb, 1e-3), 0.1))
    p_w = f_w / max(1.0 - f_w, 1e-3)
    dx = L / n_stations
    sections = []
    for i in range(n_stations):
        # Symmetric fore/aft coordinate s in [0, 1] from end (0) to midship (1)
        u = (i + 0.5) / n_stations
        s = 2.0 * min(u, 1.0 - u)
        if s >= 1.0 - pmb:
            y1, y2 = 1.0, 1.0
        else:
            t = s / max(1.0 - pmb, 1e-6)
            y1 = 1.0 - ((1.0 - t) ** p_s)
            y2 = 1.0 - ((1.0 - t) ** p_w)
        b_s = B * y2
        area_s = (cm * B * d) * y1
        if b_s > 1e-6:
            sig_s = min(max(area_s / (b_s * d), 0.1), 0.999)
            sections.append((b_s, d, sig_s, dx))
    return B, d, sections
