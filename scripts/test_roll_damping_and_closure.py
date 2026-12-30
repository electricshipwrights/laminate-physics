#!/usr/bin/env python3
"""
Focused verification suite for:
  1. Kato (1958) + Ikeda (1977) + Kawahara (2009) bare-hull viscous roll damping & Force-Ownership Ledger
  2. Equal-energy CDF-median JONSWAP discretization & peak-resolution diagnostics
  3. Pre-bake watertight mesh manifoldness & submerged open-edge diagnostics
  4. Analytic Mathieu principal-tongue parametric-roll stability map (7/7 Floquet match)
  5. Small-amplitude (A -> 0) nonlinear-to-linear hydrostatic closure, O(h^2) tangent convergence,
     and closed calm-water heel-cycle zero-work energy conservation
  6. Newly archived/structured upstream validation datasets & SHA-256 remote manifest integrity
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import roll_damping as rd  # noqa: E402
import irregular_sea as isea  # noqa: E402
from bake_cad_bricks import check_mesh_manifold, to_body_frame  # noqa: E402
import fetch_remote_sources as frs  # noqa: E402
import gen_hull_roll_opt as ghro  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers: closed box mesh & exact triangle-clipped calm-water hydrostatics
# ---------------------------------------------------------------------------

def _make_box_tris(lx: float, ly: float, z_bot: float, z_top: float) -> np.ndarray:
    """Outward-oriented watertight 12-triangle rectangular box centered at x=0, y=0."""
    hx, hy = 0.5 * lx, 0.5 * ly
    v = np.array([
        [-hx, -hy, z_bot],  # 0
        [+hx, -hy, z_bot],  # 1
        [+hx, +hy, z_bot],  # 2
        [-hx, +hy, z_bot],  # 3
        [-hx, -hy, z_top],  # 4
        [+hx, -hy, z_top],  # 5
        [+hx, +hy, z_top],  # 6
        [-hx, +hy, z_top],  # 7
    ], dtype=np.float64)
    faces = [
        (0, 2, 1), (0, 3, 2),  # bottom (-z)
        (4, 5, 6), (4, 6, 7),  # top (+z)
        (0, 1, 5), (0, 5, 4),  # port (-y)
        (3, 7, 6), (3, 6, 2),  # stbd (+y)
        (0, 4, 7), (0, 7, 3),  # aft (-x)
        (1, 2, 6), (1, 6, 5),  # fwd (+x)
    ]
    return np.array([[v[a], v[b], v[c]] for a, b, c in faces], dtype=np.float64)


def _rot_xyz(phi: float, theta: float) -> np.ndarray:
    cp, sp = math.cos(phi), math.sin(phi)
    ct, st = math.cos(theta), math.sin(theta)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]])
    ry = np.array([[ct, 0.0, st], [0.0, 1.0, 0.0], [-st, 0.0, ct]])
    return ry @ rx


def _clip_tri_below_z0(tri: np.ndarray) -> list[np.ndarray]:
    """Exact Sutherland-Hodgman clip of a 3D triangle against z <= 0."""
    poly = [tri[0], tri[1], tri[2]]
    out = []
    for i in range(3):
        a = poly[i]
        b = poly[(i + 1) % 3]
        ia = a[2] <= 0.0
        ib = b[2] <= 0.0
        if ia:
            out.append(a)
        if ia != ib:
            t = a[2] / (a[2] - b[2])
            out.append(a + t * (b - a))
    if len(out) < 3:
        return []
    tris = []
    for k in range(1, len(out) - 1):
        tris.append(np.array([out[0], out[k], out[k + 1]], dtype=np.float64))
    return tris


def _hydrostatic_wrench(
    tris_body: np.ndarray,
    z_heave: float,
    phi: float,
    theta: float,
    x_g_body: np.ndarray,
    mass: float,
    rho: float = 1025.0,
    g: float = 9.81,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact surface-integral hydrostatic force & moment about CG for a closed mesh clipped at z = 0.
    Uses 3-point degree-2 triangle quadrature (exact for linear pressure p = -rho*g*z and its moments)."""
    R = _rot_xyz(phi, theta)
    x_g_world = np.array([0.0, 0.0, z_heave]) + R @ x_g_body
    # Place body origin at (0, 0, z_heave) rotated about body origin (0,0,0), then shift so CG is at x_g_world
    # Wait: rotate rigidly about CG so pure heel/pitch keeps CG fixed at (x_g_body[0], x_g_body[1], x_g_body[2] + z_heave)
    pivot_world = np.array([x_g_body[0], x_g_body[1], x_g_body[2] + z_heave], dtype=np.float64)
    T_world = (tris_body - x_g_body[None, None, :]) @ R.T + pivot_world[None, None, :]

    # 3-point edge-midpoint quadrature (exact for quadratic polynomials on triangles, hence exact for r x p n dA)
    qp_bary = ((0.5, 0.5, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5))
    F = np.zeros(3, dtype=np.float64)
    M = np.zeros(3, dtype=np.float64)
    vol = 0.0
    for tri in T_world:
        for sub in _clip_tri_below_z0(tri):
            v0, v1, v2 = sub[0], sub[1], sub[2]
            cross = np.cross(v1 - v0, v2 - v0)
            # Outward normal * dA = 0.5 * cross; force dF = -p * n dA = (rho*g*z) * (0.5*cross) since p = -rho*g*z >= 0
            n_dA = 0.5 * cross
            # Exact submerged volume via divergence of (0, 0, z): int_S z n_z dA = int_V 1 dV (top cap at z=0 contributes 0!)
            z_mean = (v0[2] + v1[2] + v2[2]) / 3.0
            vol += z_mean * n_dA[2]
            for w0, w1, w2 in qp_bary:
                p_q = w0 * v0 + w1 * v1 + w2 * v2
                dF = (rho * g * p_q[2]) * (n_dA / 3.0)
                F += dF
                M += np.cross(p_q - pivot_world, dF)
    F[2] -= mass * g
    return vol, F, M


# ---------------------------------------------------------------------------
# Unit & Physics Verification Tests
# ---------------------------------------------------------------------------

class TestRollDampingAndClosure(unittest.TestCase):
    def test_kato_ikeda_kawahara_invariants(self):
        # 1. Verified Kawahara (2009) Eq. 26 `+` sign fix in f1
        self.assertGreater(rd.ikeda_f1(0.95), 0.9999)
        self.assertLess(rd.ikeda_f1(0.40), 0.005)
        self.assertAlmostEqual(rd.ikeda_f1(0.70), 0.5, places=12)

        # 2. Kato skin-friction scaling & positivity
        r_f = rd.kato_roll_radius(0.5, 0.25, 0.65, -0.02)
        s_wet = rd.kato_wetted_area_approx(3.0, 0.25, 0.65, 0.5)
        b_f1 = rd.kato_friction_coeff(1000.0, s_wet, r_f, 1.0e-6, 4.0)
        b_f4 = rd.kato_friction_coeff(1000.0, s_wet, r_f, 1.0e-6, 16.0)
        self.assertGreater(b_f1, 0.0)
        self.assertAlmostEqual(b_f4 / b_f1, 2.0, places=12)

        # 3. Passivity across full hull-section parameter sweep
        for bd in (1.2, 2.0, 3.0, 4.5, 6.0):
            for sig in (0.15, 0.50, 0.70, 0.85, 0.98, 1.00):
                for og_d in (-0.4, -0.1, 0.0, 0.2, 0.45):
                    cr = rd.ikeda_section_cr(bd * 0.2, 0.2, sig, og_d * 0.2)
                    self.assertGreaterEqual(cr, 0.0)
                    self.assertTrue(math.isfinite(cr))
        for p in (-1.2, -0.1, 0.0, 0.1, 1.2):
            tau = rd.bare_hull_visc_roll_torque(p, 1.5, 0.8)
            self.assertLessEqual(tau * p, 0.0)

        # 4. Cross-check sectional Ikeda (1977) vs Kawahara (2009) Eq. 31 on methodical cargo hulls
        for cb, bd, og_d in ((0.65, 3.5, 0.0), (0.75, 3.5, 0.0)):
            L, cm = 120.0, 0.98
            B, d, secs = rd.kawahara_methodical_hull_sections(L, bd, cb, cm, n_stations=161)
            bq_sec = rd.ikeda_hull_eddy_quad_coeff(1025.0, secs, og_d * d)
            bq_kaw = rd.kawahara_eddy_quad_coeff(1025.0, L, d, bd, cb, cm, og_d)
            rel_diff = abs(bq_sec - bq_kaw) / max(bq_kaw, 1e-12)
            self.assertLess(
                rel_diff, 0.12,
                f"Cb={cb}: Sectional Ikeda ({bq_sec:.3e}) vs Kawahara ({bq_kaw:.3e}) rel_diff={rel_diff:.3f}",
            )

        # 5. Force-Ownership Ledger guards against double-counting wave damping or VOF viscosity
        rd.RollForceLedger("potential_flow", "ikeda_kato", include_ikeda_wave_term=False).validate()
        with self.assertRaises(ValueError):
            rd.RollForceLedger("potential_flow", "ikeda_kato", include_ikeda_wave_term=True).validate()
        with self.assertRaises(ValueError):
            rd.RollForceLedger("vof", "ikeda_kato", include_ikeda_wave_term=False).validate()

        # 6. Section extraction convergence (Wigley 81 vs 161 stations) & exact box-mesh extraction
        s81 = rd.extract_sections_from_wigley(3.0, 0.3, 0.1875, n_stations=81)
        s161 = rd.extract_sections_from_wigley(3.0, 0.3, 0.1875, n_stations=161)
        b81 = rd.ikeda_hull_eddy_quad_coeff(1000.0, s81, 0.0)
        b161 = rd.ikeda_hull_eddy_quad_coeff(1000.0, s161, 0.0)
        self.assertLess(abs(b81 - b161) / b161, 0.015)

        box_tris = _make_box_tris(4.0, 1.0, -0.25, 0.35)
        box_secs = rd.extract_sections_from_tris(box_tris, n_stations=20, z_wl=0.0)
        self.assertEqual(len(box_secs), 20)
        for b_s, d_s, sig_s, dx_s in box_secs:
            self.assertAlmostEqual(b_s, 1.0, places=5)
            self.assertAlmostEqual(d_s, 0.25, places=5)
            self.assertGreater(sig_s, 0.99)
            self.assertAlmostEqual(dx_s, 0.2, places=6)

        # 7. Vertex-on-plane x = xm regression in extract_sections_from_tris (hits[0] == hits[-1] duplicate vertex)
        # Split box at x = 0.0 so a vertex sits exactly on the midpoint station of a 1-station slice
        tri_on_plane = np.array([
            [[-1.0, 0.5, -0.5], [0.0, 0.5, 0.0], [1.0, 0.5, -0.5]],
            [[-1.0, 0.5, 0.0], [0.0, 0.5, -0.5], [1.0, 0.5, 0.0]],
        ], dtype=np.float64)
        secs_vop = rd.extract_sections_from_tris(tri_on_plane, n_stations=1, z_wl=0.0)
        self.assertEqual(len(secs_vop), 1)
        self.assertAlmostEqual(secs_vop[0][0], 1.0, places=5)
        self.assertAlmostEqual(secs_vop[0][1], 0.5, places=5)

        # 8. Zero/degenerate input guards (must return finite 0.0, never NaN)
        for bad_b, bad_d, bad_s in ((0.0, 1.0, 0.8), (1.0, 0.0, 0.8), (1.0, 1.0, 0.0)):
            val = rd.ikeda_section_cr(bad_b, bad_d, bad_s, 0.0)
            self.assertEqual(val, 0.0)
            self.assertTrue(math.isfinite(val))

    def test_ikeda_bilge_keel_and_forward_speed_damping(self):
        """Verify Ikeda bilge-keel (B_BKN0, B_BKH0, B_BKL) and forward-speed (B_F(U), B_E(U), B_L(U)) formulas."""
        # 1. Kawahara (2009) Fig 1(a) benchmark: L/B=6, B/d=4, Cb=0.65, Cm=0.98, OG/d=-0.2, b_bk/B=0.025, l_bk/L=0.2
        L, B, d, cb, cm, og = 120.0, 20.0, 5.0, 0.65, 0.98, -1.0
        b_bk, l_bk = 0.025 * B, 0.20 * L
        omega = 1.0 / math.sqrt(B / (2.0 * 9.81))  # omega_hat = 1.0
        phi_a = math.radians(10.0)
        rho = 1000.0
        l_arm = rd.ikeda_bilge_keel_arm(B, d, cm, og)
        f_vel = rd.ikeda_bilge_keel_vel_factor(cm)
        bn_l, bn_q = rd.ikeda_bilge_keel_normal_coeffs(rho, l_arm, f_vel, b_bk, omega)
        bh_l, bh_q = rd.ikeda_bilge_keel_hull_coeffs(rho, B, d, cm, og, b_bk, omega, phi_a)
        b_bk_eq = ((bn_l + bh_l) + (8.0 / (3.0 * math.pi)) * omega * phi_a * (bn_q + bh_q)) * l_bk

        # Verify exact Fourier equivalence with ITTC Eq. (50) direct B_BKN0 formula
        cd_ittc = 22.5 * b_bk / (math.pi * l_arm * phi_a * f_vel) + 2.4
        b_n_ittc = (8.0 / (3.0 * math.pi)) * rho * (l_arm ** 3) * omega * phi_a * b_bk * (f_vel ** 2) * cd_ittc
        b_n_split = bn_l + (8.0 / (3.0 * math.pi)) * omega * phi_a * bn_q
        self.assertAlmostEqual(b_n_split, b_n_ittc, delta=1e-9 * b_n_ittc)

        # Cross-check non-dimensional B_hat_BK against Kawahara (2009) Fig 1(a) (~0.0087..0.0105 at omega_hat=1.0)
        nabla = L * B * d * cb
        b_hat_bk = b_bk_eq / (rho * nabla * B * B) * math.sqrt(B / (2.0 * 9.81))
        self.assertGreater(b_hat_bk, 0.0080)
        self.assertLess(b_hat_bk, 0.0110)

        # 1b. Square-box symmetry check on Ikeda B_0 (ITTC Eq. 55): H0=1, m1=0 (sigma=1), m2=0 (OG=0)
        # Flat-bottom term m4^3/(3*dH) = 1/3 must equal side-wall term (1-m1)^2*(2*m3-m2)/(6*d1) = 1/3
        # -> b0 = 2/3, and at tiny phi_ref=0, b_bk=0.01*d: a0 = (2)*1.95*0.01 - (1.95*0.01)^2
        _, bq_sq = rd.ikeda_bilge_keel_hull_coeffs(1000.0, 2.0, 1.0, 1.0, 0.0, 0.01, 1.0, 0.0)
        s0_sq = 1.95 * 0.01
        a0_sq = 2.0 * s0_sq - s0_sq * s0_sq
        b0_sq = (1.0 ** 3) / 3.0 + (1.0 * 2.0) / 6.0  # exact 2/3
        l_sq = math.sqrt(2.0)
        f_sq = 1.3
        bq_sq_exact = 0.6 * 1000.0 * (l_sq ** 2) * (f_sq ** 2) * 1.0 * (a0_sq + b0_sq)
        self.assertAlmostEqual(bq_sq, bq_sq_exact, delta=1e-9 * bq_sq_exact)

        # 1c. Smooth vanishing at b_bk = 0 (no non-zero hull-pressure residue when no bilge keel exists)
        bl_zero, bq_zero = rd.ikeda_bilge_keel_hull_coeffs(rho, B, d, cm, og, 0.0, omega, phi_a)
        self.assertEqual(bl_zero, 0.0)
        self.assertEqual(bq_zero, 0.0)

        # 1d. Smooth continuity of ikeda_hull_lift_coeff across cm = 0.92 and 0.97
        bl_lo = rd.ikeda_hull_lift_coeff(rho, 2.0, L, B, d, 0.9199, og)
        bl_hi = rd.ikeda_hull_lift_coeff(rho, 2.0, L, B, d, 0.9201, og)
        self.assertLess(abs(bl_hi - bl_lo) / max(bl_lo, 1e-9), 0.02)

        # 2. Zero-speed limit: U = 0 -> friction factor == 1, eddy factor == 1, B_L == 0, B_BKL == 0
        self.assertAlmostEqual(rd.kato_friction_speed_factor(0.0, omega, L), 1.0, places=12)
        self.assertAlmostEqual(rd.ikeda_eddy_speed_factor(0.0, omega, L), 1.0, places=12)
        self.assertEqual(rd.ikeda_hull_lift_coeff(rho, 0.0, L, B, d, cm, og), 0.0)
        self.assertEqual(rd.ikeda_bilge_keel_lift_coeff(rho, 0.0, l_arm, b_bk), 0.0)

        # 3. Forward-speed monotonicity: B_F and B_L and B_BKL strictly increase with U, while B_E strictly decreases
        b_l_1 = rd.ikeda_hull_lift_coeff(rho, 1.0, L, B, d, cm, og)
        b_l_4 = rd.ikeda_hull_lift_coeff(rho, 4.0, L, B, d, cm, og)
        self.assertAlmostEqual(b_l_4 / b_l_1, 4.0, places=12)
        self.assertGreater(rd.kato_friction_speed_factor(4.0, omega, L), rd.kato_friction_speed_factor(1.0, omega, L))
        self.assertLess(rd.ikeda_eddy_speed_factor(4.0, omega, L), rd.ikeda_eddy_speed_factor(1.0, omega, L))
        self.assertGreater(rd.ikeda_bilge_keel_lift_coeff(rho, 4.0, l_arm, b_bk), rd.ikeda_bilge_keel_lift_coeff(rho, 1.0, l_arm, b_bk))

        # 4. High-level compute_hull_roll_damping enforces RollForceLedger and produces consistent totals
        b_lin0, b_quad0, brk0 = rd.compute_hull_roll_damping(
            rho=1000.0, nu=1.004e-6, omega=3.95, lpp=3.048, beam=0.409, draft=0.132,
            cb=0.506, cm=0.82, og=-0.051, s_wet=1.459, u_fwd=0.0, b_bk=0.0, l_bk=0.0,
        )
        b_lin_bk, b_quad_bk, brk_bk = rd.compute_hull_roll_damping(
            rho=1000.0, nu=1.004e-6, omega=3.95, lpp=3.048, beam=0.409, draft=0.132,
            cb=0.506, cm=0.82, og=-0.051, s_wet=1.459, u_fwd=0.75, b_bk=0.010, l_bk=0.914,
        )
        self.assertEqual(brk0["B_L"], 0.0)
        self.assertEqual(brk0["B_BK_lin"], 0.0)
        self.assertGreater(brk_bk["B_L"], 0.0)
        self.assertGreater(brk_bk["B_BK_lin"], 0.0)
        self.assertGreater(brk_bk["B_BK_lift"], 0.0)
        self.assertGreater(b_lin_bk, b_lin0)
        self.assertGreater(b_quad_bk, b_quad0)
        with self.assertRaises(ValueError):
            rd.compute_hull_roll_damping(
                rho=1000.0, nu=1.004e-6, omega=3.95, lpp=3.048, beam=0.409, draft=0.132,
                cb=0.506, cm=0.82, og=-0.051,
                ledger=rd.RollForceLedger("potential_flow", "ikeda_kato", include_ikeda_wave_term=True),
            )

    def test_mathieu_principal_tongue_7_of_7(self):
        """Analytic Mathieu parametric-roll stability map across 7 encounter-to-natural frequency ratios."""
        w0 = 2.0 * math.pi / 1.5
        zeta = 0.02
        h_mod = 0.25
        ratios = [1.75, 1.85, 1.95, 2.00, 2.05, 2.15, 2.25]
        expected_unstable = [False, False, True, True, True, False, False]

        def rk4_step(y: np.ndarray, t: float, dt: float, we: float) -> np.ndarray:
            def rhs(yy, tt):
                return np.array([yy[1], -2.0 * zeta * w0 * yy[1] - (w0 * w0) * (1.0 + h_mod * math.cos(we * tt)) * yy[0]])
            k1 = rhs(y, t)
            k2 = rhs(y + 0.5 * dt * k1, t + 0.5 * dt)
            k3 = rhs(y + 0.5 * dt * k2, t + 0.5 * dt)
            k4 = rhs(y + dt * k3, t + dt)
            return y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        matches = 0
        for ratio, exp_instab in zip(ratios, expected_unstable):
            we = ratio * w0
            te = 2.0 * math.pi / we
            # Exact Floquet monodromy matrix over one forcing period Te
            n_sub = 200
            dt = te / n_sub
            M = np.zeros((2, 2))
            for col in range(2):
                y = np.zeros(2)
                y[col] = 1.0
                for k in range(n_sub):
                    y = rk4_step(y, k * dt, dt, we)
                M[:, col] = y
            rho_floquet = float(np.max(np.abs(np.linalg.eigvals(M))))
            floquet_unstable = rho_floquet > 1.0

            # Direct 40-period time-domain integration from small initial heel
            y = np.array([1e-3, 0.0])
            peak_early = 0.0
            peak_late = 0.0
            n_per = 40
            for p_idx in range(n_per):
                p_max = 0.0
                for k in range(n_sub):
                    y = rk4_step(y, (p_idx * n_sub + k) * dt, dt, we)
                    p_max = max(p_max, abs(y[0]))
                if p_idx == 2:
                    peak_early = p_max
                if p_idx == n_per - 1:
                    peak_late = p_max
            td_unstable = peak_late > 2.0 * peak_early

            self.assertEqual(floquet_unstable, exp_instab, f"ratio={ratio} rho={rho_floquet:.4f}")
            self.assertEqual(td_unstable, floquet_unstable, f"ratio={ratio} early={peak_early:.3e} late={peak_late:.3e}")
            matches += 1
        self.assertEqual(matches, 7)

    def test_hydrostatic_small_amp_closure_tangent_o_h2_and_zero_work_cycle(self):
        """Verify A -> 0 linear closure, O(h^2) central-difference tangent contraction, and closed heel zero work."""
        L, B, T, H = 4.0, 1.0, 0.25, 0.60
        rho, g = 1025.0, 9.81
        vol_exact = L * B * T
        mass = rho * vol_exact
        # KB = -T/2 = -0.125; BM_T = (L*B^3/12)/V = B^2/(12*T) = 1/3; pick zG = -0.05 -> GM_T = KB + BM_T - zG
        z_g = -0.05
        x_g = np.array([0.0, 0.0, z_g], dtype=np.float64)
        tris = _make_box_tris(L, B, -T, H - T)

        c33_exact = rho * g * (L * B)
        gm_t_exact = (-0.5 * T) + (B * B) / (12.0 * T) - z_g
        gm_l_exact = (-0.5 * T) + (L * L) / (12.0 * T) - z_g
        c44_exact = rho * g * vol_exact * gm_t_exact
        c55_exact = rho * g * vol_exact * gm_l_exact

        # 1. Equilibrium at zero pose
        vol0, F0, M0 = _hydrostatic_wrench(tris, 0.0, 0.0, 0.0, x_g, mass, rho, g)
        self.assertAlmostEqual(vol0, vol_exact, places=12)
        self.assertLess(abs(F0[2]), 1e-10)
        self.assertLess(np.linalg.norm(M0), 1e-10)

        # 2. Small-amplitude A -> 0 nonlinear-to-linear closure & O(h^2) tangent contraction
        errs_c44 = []
        errs_c55 = []
        for h_ang in (0.04, 0.02, 0.01):
            _, _, mp = _hydrostatic_wrench(tris, 0.0, +h_ang, 0.0, x_g, mass, rho, g)
            _, _, mm = _hydrostatic_wrench(tris, 0.0, -h_ang, 0.0, x_g, mass, rho, g)
            c44_fd = -(mp[0] - mm[0]) / (2.0 * h_ang)
            errs_c44.append(abs(c44_fd - c44_exact) / c44_exact)

            _, _, tp = _hydrostatic_wrench(tris, 0.0, 0.0, +h_ang, x_g, mass, rho, g)
            _, _, tm = _hydrostatic_wrench(tris, 0.0, 0.0, -h_ang, x_g, mass, rho, g)
            c55_fd = -(tp[1] - tm[1]) / (2.0 * h_ang)
            errs_c55.append(abs(c55_fd - c55_exact) / c55_exact)

        # Wall-sided box has exact linear C33 -> machine precision for any small heave
        _, fp, _ = _hydrostatic_wrench(tris, +1e-3, 0.0, 0.0, x_g, mass, rho, g)
        _, fm, _ = _hydrostatic_wrench(tris, -1e-3, 0.0, 0.0, x_g, mass, rho, g)
        c33_fd = -(fp[2] - fm[2]) / 2e-3
        self.assertLess(abs(c33_fd - c33_exact) / c33_exact, 1e-12)

        # O(h^2) contraction ratio ~ 0.25 on halving h_ang
        self.assertLess(errs_c44[1] / errs_c44[0], 0.27)
        self.assertLess(errs_c44[2] / errs_c44[1], 0.27)
        self.assertLess(errs_c55[1] / errs_c55[0], 0.27)
        self.assertLess(errs_c55[2] / errs_c55[1], 0.27)

        # Linear closure at phi = 1e-4 rad
        _, _, m_tiny = _hydrostatic_wrench(tris, 0.0, 1e-4, 0.0, x_g, mass, rho, g)
        self.assertLess(abs((-m_tiny[0] / 1e-4) - c44_exact) / c44_exact, 1e-7)

        # 3. Non-trivial 2D closed heave+heel cycle: (0,0) -> (0,+15deg) -> (+0.03m,+15deg) -> (+0.03m,0) -> (0,0)
        # Unlike a 1D retraced heel path, this 2D rectangle encloses non-zero area in (z, phi) space,
        # genuinely testing path-independence / conservativeness (curl(Fz, Mx) == 0) of clipped hydrostatics.
        phi_max = math.radians(15.0)
        z_max = 0.03
        n_seg = 60
        net_work_2d = 0.0
        # Leg 1: z=0, phi: 0 -> phi_max
        ps = np.linspace(0.0, phi_max, n_seg + 1)
        mxs = np.array([_hydrostatic_wrench(tris, 0.0, float(p), 0.0, x_g, mass, rho, g)[2][0] for p in ps])
        net_work_2d += float(np.sum(0.5 * (mxs[:-1] + mxs[1:]) * np.diff(ps)))
        # Leg 2: phi=phi_max, z: 0 -> z_max
        zs = np.linspace(0.0, z_max, n_seg + 1)
        fzs = np.array([_hydrostatic_wrench(tris, float(z), phi_max, 0.0, x_g, mass, rho, g)[1][2] for z in zs])
        net_work_2d += float(np.sum(0.5 * (fzs[:-1] + fzs[1:]) * np.diff(zs)))
        # Leg 3: z=z_max, phi: phi_max -> 0
        ps_rev = np.linspace(phi_max, 0.0, n_seg + 1)
        mxs_hi = np.array([_hydrostatic_wrench(tris, z_max, float(p), 0.0, x_g, mass, rho, g)[2][0] for p in ps_rev])
        net_work_2d += float(np.sum(0.5 * (mxs_hi[:-1] + mxs_hi[1:]) * np.diff(ps_rev)))
        # Leg 4: phi=0, z: z_max -> 0
        zs_rev = np.linspace(z_max, 0.0, n_seg + 1)
        fzs_0 = np.array([_hydrostatic_wrench(tris, float(z), 0.0, 0.0, x_g, mass, rho, g)[1][2] for z in zs_rev])
        net_work_2d += float(np.sum(0.5 * (fzs_0[:-1] + fzs_0[1:]) * np.diff(zs_rev)))
        self.assertLess(abs(net_work_2d), 1e-4, f"2D closed (z, phi) cycle work should vanish, got {net_work_2d:.3e} J")

    def test_jonswap_equal_energy_cdf_discretization(self):
        hs, tp, gamma = 2.5, 9.0, 3.3
        sea_eq = isea.synthesize_jonswap(
            hs=hs, tp=tp, gamma=gamma, beta_deg=180.0, h=50.0, u_inf=0.0,
            k_comp=32, seed=42, discretization="equal_energy",
        )
        # Exact total variance preservation Hs_discrete == Hs
        self.assertAlmostEqual(sea_eq["hs_discrete"], hs, places=12)
        amps = np.array([c[0] for c in sea_eq["comps"]])
        oms = np.array([c[3] for c in sea_eq["comps"]])
        self.assertTrue(np.allclose(amps, hs / math.sqrt(8.0 * 32), rtol=1e-12, atol=1e-15))
        # Strictly increasing, non-uniform (concentrated near wp)
        d_oms = np.diff(oms)
        self.assertTrue(np.all(d_oms > 0.0))
        self.assertLess(float(np.min(d_oms)), 0.5 * float(np.max(d_oms)))
        # Peak half-power width resolution guard: local spacing at peak < 0.25 * FWHM
        self.assertIsNotNone(sea_eq["peak_dw_over_fwhm"])
        self.assertLess(sea_eq["peak_dw_over_fwhm"], 0.25)

        # Default jittered mode stays backward-compatible
        sea_jit = isea.synthesize_jonswap(
            hs=hs, tp=tp, gamma=gamma, beta_deg=180.0, h=50.0, u_inf=0.0,
            k_comp=32, seed=42,
        )
        self.assertEqual(sea_jit["discretization"], "jittered")
        self.assertEqual(len(sea_jit["comps"]), 32)

        # ACE Southern Ocean & TU Delft S175 extreme-wave presets (equal_energy default + Froude scaling)
        sea_ace = isea.synthesize_ace_preset(0.90, h=2.0, u_inf=0.5, froude_scale=46.6, k_comp=24)
        self.assertEqual(sea_ace["discretization"], "equal_energy")
        self.assertAlmostEqual(sea_ace["hs_discrete"], sea_ace["hs"], places=12)
        self.assertAlmostEqual(sea_ace["preset_record"]["hs_quantile"], 0.90, places=3)

        sea_s175 = isea.synthesize_s175_preset("H0024", h=2.5, k_comp=24)
        self.assertEqual(sea_s175["discretization"], "equal_energy")
        self.assertAlmostEqual(sea_s175["hs_discrete"], 0.024, places=12)
        self.assertAlmostEqual(sea_s175["tp"], 0.80, places=6)
        self.assertAlmostEqual(sea_s175["spectral_steepness_s_op"], 0.042, places=6)

        # hs == 0.0 calm sea in equal_energy mode must not crash
        sea_calm = isea.synthesize_jonswap(hs=0.0, tp=6.0, gamma=3.3, beta_deg=180.0, h=50.0, u_inf=0.0, k_comp=16, discretization="equal_energy")
        self.assertEqual(sea_calm["hs_discrete"], 0.0)
        self.assertEqual(len(sea_calm["comps"]), 16)
        self.assertTrue(all(c[0] == 0.0 for c in sea_calm["comps"]))

        # Empirical buoy synthesis must honor discretization="equal_energy"
        f_hz = np.linspace(0.05, 0.45, 81)
        s_f = isea.jonswap(2.0 * math.pi * f_hz, 2.0, 9.0, 3.3) * (2.0 * math.pi)
        sea_emp_eq = isea.synthesize_from_buoy_spectrum(
            {"freq_hz": f_hz, "S_f": s_f, "dir_deg": None, "spread_deg": None, "r1": None},
            h=50.0, u_inf=0.0, mode="empirical", k_comp=16, discretization="equal_energy",
        )
        self.assertEqual(sea_emp_eq["discretization"], "equal_energy")
        emp_amps = np.array([c[0] for c in sea_emp_eq["comps"]])
        self.assertTrue(np.allclose(emp_amps, emp_amps[0], rtol=1e-12))

    def test_prebake_watertight_mesh_manifold_check(self):
        box = _make_box_tris(1.0, 1.0, -0.5, 0.5)
        r_ok = check_mesh_manifold(box, z_wl=0.0)
        self.assertTrue(r_ok["is_watertight_manifold"])
        self.assertEqual(r_ok["open_edges"], 0)
        self.assertEqual(r_ok["submerged_open_edges"], 0)
        self.assertEqual(r_ok["inconsistent_winding_edges"], 0)
        self.assertAlmostEqual(r_ok["signed_volume_m3"], 1.0, places=12)

        # Remove bottom face (first 2 triangles at z = -0.5): 4 submerged open edges of total length 4.0 m
        box_open = box[2:]
        r_open = check_mesh_manifold(box_open, z_wl=0.0)
        self.assertFalse(r_open["is_watertight_manifold"])
        self.assertEqual(r_open["open_edges"], 4)
        self.assertEqual(r_open["submerged_open_edges"], 4)
        self.assertAlmostEqual(r_open["submerged_open_length_m"], 4.0, places=12)

        # Flip orientation of 1 triangle: 3 inconsistent-winding edges
        box_flip = box.copy()
        box_flip[0, [1, 2]] = box_flip[0, [2, 1]]
        r_flip = check_mesh_manifold(box_flip, z_wl=0.0)
        self.assertFalse(r_flip["is_watertight_manifold"])
        self.assertEqual(r_flip["inconsistent_winding_edges"], 3)

        # to_body_frame() odd reflection (bow_at_plus_x=True) must preserve outward winding (+vol)
        box_reflected = to_body_frame(box, {"scale": 1.0, "bow_at_plus_x": True, "x_fp": 0.0, "z_wl": 0.0, "z_down": False})
        r_ref = check_mesh_manifold(box_reflected, z_wl=0.0)
        self.assertTrue(r_ref["is_watertight_manifold"])
        self.assertAlmostEqual(r_ref["signed_volume_m3"], 1.0, places=12)
        box_double_ref = to_body_frame(box, {"scale": 1.0, "bow_at_plus_x": True, "x_fp": 0.0, "z_wl": 0.0, "z_down": True})
        self.assertTrue(check_mesh_manifold(box_double_ref, z_wl=0.0)["is_watertight_manifold"])

        # Waterline-crossing crack (z0 = -0.15, z1 = +0.50 -> midpoint z = +0.175 > 0) must still flag submerged_open_edges
        tall_box = _make_box_tris(1.0, 1.0, -0.15, 0.50)
        # Remove one side face (2 tris at x = +0.5 -> vertical open edges span z=-0.15..+0.50)
        side_mask = np.all(np.isclose(tall_box[:, :, 0], 0.5), axis=1)
        r_wl_crack = check_mesh_manifold(tall_box[~side_mask], z_wl=0.0)
        self.assertGreater(r_wl_crack["submerged_open_edges"], 0)

        # Degenerate zero-area collinear triangle must not corrupt edge topology
        degen = np.array([[[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [1.0, 0.0, 0.0]]], dtype=np.float64)
        r_deg = check_mesh_manifold(np.concatenate([box, degen], axis=0), z_wl=0.0)
        self.assertTrue(r_deg["is_watertight_manifold"])
        self.assertEqual(r_deg["degenerate_triangles"], 1)

        # Vertices straddling a half-integer bin within weld_tol must weld cleanly (no false crack)
        box_jitter = box.copy()
        box_jitter[0, 0] += np.array([0.8e-6, 0.0, 0.0])  # < weld_tol = 2e-6
        r_weld = check_mesh_manifold(box_jitter, z_wl=0.0, weld_tol=2e-6)
        self.assertTrue(r_weld["is_watertight_manifold"])

    def test_fetch_remote_sources_hardening_and_hull_roll_opt_scale_invariance(self):
        # 1. Path traversal & URL scheme guards in fetch_remote_sources.py
        with self.assertRaises(ValueError):
            frs.safe_resolve_under("/tmp/root", "../escape.bin")
        with self.assertRaises(ValueError):
            frs.safe_resolve_under("/tmp/root", "/etc/passwd")
        with self.assertRaises(ValueError):
            frs.validate_https_url("http://example.com/a.zip")
        with self.assertRaises(ValueError):
            frs.validate_https_url("file:///etc/passwd")
        self.assertEqual(frs.validate_https_url("https://zenodo.org/records/1"), "https://zenodo.org/records/1")

        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "sample.bin")
            payload = b"laminate-physics-test-bytes"
            with open(p, "wb") as fh:
                fh.write(payload)
            digest_upper = hashlib.sha256(payload).hexdigest().upper()
            ok, _ = frs.verify_entry(p, {"size": len(payload), "sha256": digest_upper})
            self.assertTrue(ok)
            ok_sz_bad, _ = frs.verify_entry(p, {"size": len(payload) + 1})
            self.assertFalse(ok_sz_bad)

        # 2. Scale invariance & x-target sensitivity in gen_hull_roll_opt.eval_hull_vbs_roll_hydro_py
        prob = ghro.build_variational_hull_problem()
        phys1 = (((1000.0, 1.0e-3), (0.0, 0.85)), ((0.0, 0.05), ((0.035, 1.20), (math.radians(10.0), 0.36))))
        ((v1, s1), ((bmt1, _), ((_, _), (z1, _)))) = ghro.eval_hull_vbs_roll_hydro_py(prob, prob["targets"], phys1)
        # Scale geometry by lam = 10x (ship scale: L = 40 m, T ~ 4.8 m)
        lam = 10.0
        prob10 = dict(prob)
        prob10["base_controls"] = prob["base_controls"] * lam
        t10 = prob["targets"] * lam
        phys10 = (((1000.0, 1.0e-3 * (lam ** 1.5)), (0.0, 0.85 * math.sqrt(lam))),
                  ((0.0, 0.05 * lam), ((0.035 * lam, 1.20 * lam), (math.radians(10.0), 0.36))))
        ((v10, s10), ((bmt10, _), ((_, _), (z10, _)))) = ghro.eval_hull_vbs_roll_hydro_py(prob10, t10, phys10)
        self.assertAlmostEqual(v10 / v1, lam ** 3, delta=1e-4 * (lam ** 3))
        self.assertAlmostEqual(s10 / s1, lam ** 2, delta=1e-4 * (lam ** 2))
        self.assertAlmostEqual(bmt10 / bmt1, lam, delta=1e-4 * lam)
        self.assertAlmostEqual(z10, z1, delta=1e-4)
        # Exact BM_T on baseline hull should be ~0.27-0.29 m (NOT -21% Gaussian-smeared 0.219 m)
        self.assertGreater(bmt1, 0.26)
        # Stretching targets.x must strictly change displaced volume (dxS derived from controls.x)
        tx = prob["targets"].copy()
        tx[2, 0] += 0.25
        ((vx, _), _) = ghro.eval_hull_vbs_roll_hydro_py(prob, tx, phys1)
        self.assertGreater(vx, v1)

    def test_new_validation_datasets_and_remote_manifest(self):
        # 1. Verify all repo-archived entries in validation/remote_sources.json match SHA-256
        manifest_path = os.path.join(ROOT, "validation", "remote_sources.json")
        with open(manifest_path, encoding="utf-8") as fh:
            manifest = json.load(fh)
        repo_entries = {k: v for k, v in manifest["datasets"].items() if v.get("archive_in_repo")}
        self.assertGreaterEqual(len(repo_entries), 3)
        for name, entry in repo_entries.items():
            repo_dir = os.path.join(ROOT, entry["repo_dir"])
            for fspec in entry["files"]:
                abspath = os.path.join(repo_dir, fspec["name"])
                ok, msg = frs.verify_entry(abspath, fspec)
                self.assertTrue(ok, f"Repo archive verification failed for {name}/{fspec['name']}: {msg}")

        lit_dir = os.path.join(ROOT, "validation", "literature")

        # 2. Hulme (1982) hemisphere
        with open(os.path.join(lit_dir, "hulme_1982_hemisphere.json"), encoding="utf-8") as fh:
            hulme = json.load(fh)
        asym = hulme["normalizations"]["asymptotic_limits"]
        self.assertAlmostEqual(asym["heave_a33_k0R_inf"], 0.5000, places=4)
        self.assertAlmostEqual(asym["surge_a11_k0R_inf"], 0.2732, places=4)
        self.assertGreaterEqual(len(hulme["heave_table1"]), 26)
        self.assertGreaterEqual(len(hulme["surge_table2"]), 28)

        # 3. DSYHS RAW added resistance
        with open(os.path.join(lit_dir, "dsyhs_raw_added_resistance.json"), encoding="utf-8") as fh:
            dsyhs = json.load(fh)
        self.assertEqual(dsyhs["block_count"], 88)
        s01_fn35 = dsyhs["baked_brick_reference_curves"]["Sysser01"]["curves_Raw_over_rho_g_Lwl_za2"]["Fn_0.35"]
        s01_vals = [pair[1] for pair in s01_fn35["beta_180deg"]]
        self.assertGreater(max(s01_vals), 0.25)

        # 4. DTMB 5415 / 5512 enriched roll decay (139 IIHR runs + Begovic Tables 1 & 4)
        with open(os.path.join(lit_dir, "dtmb5415_roll_decay_pmm.json"), encoding="utf-8") as fh:
            dtmb = json.load(fh)
        iihr = dtmb["dtmb5512_iihr_advancing_full_archive"]
        self.assertEqual(iihr["n_raw_runs"], 139)
        self.assertGreaterEqual(len(iihr["bk_minus_bh_10deg_by_Fr"]), 5)
        for row in iihr["bk_minus_bh_10deg_by_Fr"]:
            self.assertGreater(row["delta_BK_minus_BH_log_dec"], 0.0)
        self.assertAlmostEqual(
            dtmb["dtmb5415_strathclyde_roll_decay_bare_zero_speed"]["T_phi_measured_table4_s"], 1.3699, places=4
        )

        # 5. ACE Southern Ocean sea state & S175 modern extreme waves
        with open(os.path.join(lit_dir, "ace_full_scale_sea_state.json"), encoding="utf-8") as fh:
            ace = json.load(fh)
        self.assertGreater(ace["summary_statistics"]["n_valid_5min_records"], 17000)
        self.assertEqual(len(ace["curated_sea_states"]), 12)

        with open(os.path.join(lit_dir, "s175_modern_extreme_waves.json"), encoding="utf-8") as fh:
            s175 = json.load(fh)
        self.assertEqual(len(s175["logbook_sheets"]), 5)

    def test_vertical_eddy_damping_and_ledger(self):
        # 1. VerticalForceLedger rejects double-counting wave radiation or layering on VOF
        rd.VerticalForceLedger("potential_flow", "cross_flow_eddy", include_wave_term=False).validate()
        with self.assertRaises(ValueError):
            rd.VerticalForceLedger("potential_flow", "cross_flow_eddy", include_wave_term=True).validate()
        with self.assertRaises(ValueError):
            rd.VerticalForceLedger("vof", "cross_flow_eddy", include_wave_term=False).validate()

        # 2. Geometry selectivity: slender parabolic Wigley << full flat-bottom container midbody
        cd_wigley = rd.heave_section_eddy_cd(0.30, 0.1875, 2.0 / 3.0)
        cd_kcs_mid = rd.heave_section_eddy_cd(1.019, 0.342, 0.985)
        self.assertGreater(cd_wigley, 0.0)
        self.assertLess(cd_wigley, 0.12)
        self.assertGreater(cd_kcs_mid, 0.70)
        self.assertEqual(rd.heave_section_eddy_cd(0.0, 0.3, 0.9), 0.0)

        # 3. Exact passivity (fz*w + my*q <= 0) and odd symmetry across all (w, q, r_x)
        bl, bq = rd.heave_section_visc_coeffs(1000.0, 1.019, 0.342, 0.95, u_fwd=2.205, c_speed=1.0)
        self.assertGreater(bl, 0.0)
        self.assertGreater(bq, 0.0)
        for rx in (-2.5, 0.0, 1.75):
            for wb in (-0.4, 0.0, 0.3):
                for qb in (-0.25, 0.0, 0.18):
                    fz, my = rd.heave_pitch_section_force_moment(wb, qb, rx, bl * 0.2, bq * 0.2)
                    self.assertLessEqual(fz * wb + my * qb, 1e-15)
                    fz_n, my_n = rd.heave_pitch_section_force_moment(-wb, -qb, rx, bl * 0.2, bq * 0.2)
                    self.assertAlmostEqual(fz_n, -fz, places=12)
                    self.assertAlmostEqual(my_n, -my, places=12)

        # 4. Box mesh section extraction, PSD 2x2 damping matrix, and exact |r_x|^3 B55_quad scaling
        box = _make_box_tris(lx=4.0, ly=1.0, z_bot=-0.5, z_top=0.5)
        secs = rd.extract_station_sections_from_tris(box, n_stations=16, z_wl=0.0)
        self.assertEqual(len(secs), 16)
        for _, bm, dr, sig, dx in secs:
            self.assertAlmostEqual(bm, 1.0, delta=1e-4)
            self.assertAlmostEqual(dr, 0.5, delta=1e-4)
            self.assertGreater(sig, 0.99)
            self.assertAlmostEqual(dx, 0.25, delta=1e-9)
        stations, bd = rd.hull_vertical_damping_stations(1000.0, secs, x_cg=0.25, u_fwd=2.0)
        self.assertEqual(stations.shape, (16, 3))
        self.assertGreater(bd["B33_lin"], 0.0)
        self.assertGreater(bd["B55_lin"], 0.0)
        self.assertGreaterEqual(bd["B33_lin"] * bd["B55_lin"] - bd["B35_lin"] ** 2, 0.0)
        # Pure pitch moment M_y = -(B55_lin * q + B55_quad * |q| * q) must match station sum identically
        q_test = 0.35
        my_sum = sum(
            rd.heave_pitch_section_force_moment(0.0, q_test, float(r), float(b_l), float(b_q))[1]
            for r, b_l, b_q in stations
        )
        my_expected = -(bd["B55_lin"] * q_test + bd["B55_quad"] * abs(q_test) * q_test)
        self.assertAlmostEqual(my_sum, my_expected, places=10)

        # 5. Centerplane-spanning flat-bottom plate & fully submerged bulb (no endpoint clamping above bulb)
        # Flat bottom plate with vertices spanning y in [-0.5, +0.5] symmetrically (no side walls):
        flat_plate = np.array([
            [[-1.0, -0.5, -0.4], [1.0, -0.5, -0.4], [1.0, 0.5, -0.4]],
            [[-1.0, -0.5, -0.4], [1.0, 0.5, -0.4], [-1.0, 0.5, -0.4]],
        ], dtype=np.float64)
        secs_plate = rd.extract_station_sections_from_tris(flat_plate, n_stations=4, z_wl=0.0)
        self.assertEqual(len(secs_plate), 4)
        for _, bm, dr, _, _ in secs_plate:
            self.assertAlmostEqual(bm, 1.0, delta=1e-6)
            self.assertAlmostEqual(dr, 0.4, delta=1e-6)

        bulb = _make_box_tris(lx=2.0, ly=0.6, z_bot=-0.5, z_top=-0.25)
        secs_bulb = rd.extract_station_sections_from_tris(bulb, n_stations=4, z_wl=0.0)
        self.assertEqual(len(secs_bulb), 4)
        for _, bm, dr, sig, _ in secs_bulb:
            self.assertAlmostEqual(bm, 0.6, delta=1e-4)
            self.assertAlmostEqual(dr, 0.5, delta=1e-4)
            # Bulb occupies only [-0.5, -0.25] out of [-0.5, 0.0], so sigma ~ 0.50 (not 1.0!)
            self.assertAlmostEqual(sig, 0.5, delta=0.04)


if __name__ == "__main__":
    unittest.main()
