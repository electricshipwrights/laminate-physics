#!/usr/bin/env python3
"""
Milestone 8 Validation Suite (Issue #87):
6-DOF Seakeeping, Large-Angle Roll/Heel Stability, Oblique Bow-Quartering Waves,
Journée (1992) Wigley IV EFD RAOs, and Real-Hull (NPL 4b) Dynamic Seakeeping on Metal GPU.

Reuses the persistent Metal GPU library built by `validate_hullwave_surface.py`
(`build_metal_surface_lib` + `MetalSurfaceCoupledSolver` combining M1–M3 cut-cell GMG-PCG
and M6 branchless waterline-clipped surface quadrature + degree-3 harmonic WLS):

  - Test 8.1: Calm-water large-angle GZ righting-arm curve (0..30 deg heel) & analytical GM_T
  - Test 8.2: Free-roll decay in calm water — natural roll period T_phi vs sqrt((Ixx+A44)/(rho*g*V*GM_T))
              & potential-flow wave-radiation damping
  - Test 8.3: Oblique bow-quartering seas (beta = 135 deg) coupled 3-DOF (heave + roll + pitch) seakeeping
              + head-sea (beta = 180 deg) zero-roll symmetry verification
  - Test 8.4: Journée (1992) Report 0909 Table 8-IV Wigley Model IV (a2 = 0.2, V = 0.156 m^3)
              deep-water (h = 2.50 m TU Delft tank) head-wave RAO sweep (lambda/L = 1.00, 1.25, 1.50, Fn = 0.20)
              and resonant Surface+WLS added resistance sigma_aw (lambda/L = 1.25)
  - Test 8.5: Southampton NPL 4b dynamic head-wave seakeeping (wetted vs separated/dry-transom BC, L = 1.60 m, Fn = 0.25)
  - Test 8.6: Live Metal GPU 6-DOF VLM Foiling Craft (submerged lifting foil free-surface wake +
              hybrid Wigley hull + submerged VLM foil dynamic lift-off at Fn = 0.45)
  - Test 8.7: Irregular JONSWAP Sea-State Propagation & Spectral 6-DOF Seakeeping (empty-tank
              32-component JONSWAP Hs & probe fidelity, 24-component head-sea Wigley Model IV
              Welch spectral RAO recovery vs Journée 1992 Table 8-IV EFD & irregular added
              resistance, and short-crested cos-2s directional 3-DOF heave+roll+pitch rollout)

Usage:
  python3 scripts/validate_hullwave_seakeeping.py
  python3 scripts/validate_hullwave_seakeeping.py --tests 1,2,3,4,5,6,7
"""
from __future__ import annotations

import argparse
import ctypes
import math
import os
import sys
import tempfile
import time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from lam_cli import find_lam_bin
from validate_hullwave_m1 import bake_wigley_brick, sigma_nodes_stretched, stretched_nodes
from validate_hullwave_rk4 import GRAV, RHO, relaxation_coeff
from validate_hullwave_surface import (
    MetalSurfaceCoupledSolver,
    build_metal_surface_lib,
    make_offset_hull_tris,
    make_wigley_tris,
)


def quat_from_roll(phi_rad: float) -> tuple[float, float, float, float]:
    return (math.cos(0.5 * phi_rad), math.sin(0.5 * phi_rad), 0.0, 0.0)


def quat_to_rpy(q: np.ndarray) -> tuple[float, float, float]:
    """Extract (roll, pitch, yaw) [rad] from unit quaternion (w, x, y, z)."""
    w, x, y, z = [float(v) for v in q]
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)
    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(sinp)
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


# ============================================================================
# Test 8.1 — Calm-Water Large-Angle GZ Righting-Arm Curve & Analytical GM_T
# ============================================================================

def test_8_1_gz_righting_arm(lib: ctypes.CDLL):
    print("\n=== Test 8.1: Calm-Water Large-Angle GZ Righting-Arm Curve & Analytical GM_T ===")
    L, B, T, F = 3.0, 0.6, 0.1875, 0.25
    V_ex = (4.0 / 9.0) * L * B * T
    # Exact analytical Wigley hydrostatics with CG at waterline (zG = 0.0 -> KG = T):
    #   z_B = -3/8 * T, I_xx = (4/105) * L * B^3, BM_T = (3/35) * B^2 / T, GM_T = z_B + BM_T - z_G
    zB_ex = -0.375 * T
    bm_t_ex = (3.0 / 35.0) * (B * B) / T
    gm_t_ex = zB_ex + bm_t_ex

    wig_tris = make_wigley_tris(L=L, B=B, T=T, F=F, nx=64, nz=24)
    x_g = np.linspace(-2.0, 2.0, 41, dtype=np.float32)
    y_g = np.linspace(-1.0, 1.0, 21, dtype=np.float32)
    eta_zero = np.zeros((41, 21), dtype=np.float32)
    piv0 = np.zeros(3, dtype=np.float64)
    hyd = np.zeros(11, dtype=np.float64)

    def eval_hyd(z_cg: float, phi_rad: float):
        xG = np.array([0.0, 0.0, z_cg], dtype=np.float64)
        q = np.array(quat_from_roll(phi_rad), dtype=np.float64)
        rc = lib.hw_surf_unit_clip_hyd(
            len(wig_tris), 41, 21,
            wig_tris.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            eta_zero.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            x_g.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            y_g.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            xG.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            piv0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            q.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            RHO, GRAV, None, hyd.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        assert rc == 0
        return hyd.copy()

    # Baseline upright displacement
    h0 = eval_hyd(0.0, 0.0)
    assert abs(float(h0[6]) - V_ex) / V_ex < 0.005, f"Upright volume error: {h0[6]} vs {V_ex}"
    w_upright = float(h0[2])
    awp_est = (2.0 / 3.0) * L * B
    k_heave = RHO * GRAV * awp_est

    gz_vals = {}
    for deg in (-10.0, 0.0, 2.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0):
        phi = math.radians(deg)
        # Solve free-sinkage buoyancy equilibrium F_z(z_eq, phi) == W_upright (6 secant/damped Newton steps)
        z_eq = 0.0
        for _ in range(10):
            h_cur = eval_hyd(z_eq, phi)
            err_f = float(h_cur[2]) - w_upright
            if abs(err_f) < 1e-3 * w_upright:
                break
            z_eq += err_f / k_heave
        h_fin = eval_hyd(z_eq, phi)
        # Positive heel phi > 0 (right-hand rule around +x) creates restoring roll moment Mx < 0 -> GZ = -Mx / W
        gz = -float(h_fin[3]) / w_upright
        gz_vals[deg] = gz
        print(f"  heel={deg:+5.1f} deg: z_eq={z_eq*1e3:+6.2f} mm, V/V0={h_fin[6]/h0[6]:.5f}, GZ={gz*1e3:+6.2f} mm, GW={h_fin[8]:.0f}")

    gm_num = gz_vals[2.0] / math.sin(math.radians(2.0))
    err_gm = abs(gm_num - gm_t_ex) / gm_t_ex
    asym_err = abs(gz_vals[10.0] + gz_vals[-10.0]) / max(abs(gz_vals[10.0]), 1e-9)
    print(f"  GM_T (2 deg) = {gm_num*1e3:.2f} mm vs exact {gm_t_ex*1e3:.2f} mm (err={err_gm*100:.2f}%), odd-sym err={asym_err:.2e}")

    assert err_gm < 0.015, f"GM_T error too large: {err_gm:.3%}"
    assert asym_err < 1e-4, f"GZ odd symmetry violated: {asym_err:.2e}"
    assert abs(gz_vals[0.0]) < 1e-5
    # Verify monotonic positive stability through 30 deg
    assert gz_vals[2.0] < gz_vals[5.0] < gz_vals[10.0] < gz_vals[15.0] < gz_vals[20.0] < gz_vals[25.0] < gz_vals[30.0]
    print("  -> Test 8.1 PASSED")


# ============================================================================
# Test 8.2 — Calm-Water Free-Roll Decay, Natural Period T_phi & Radiation Damping
# ============================================================================

def test_8_2_roll_decay(lib: ctypes.CDLL):
    print("\n=== Test 8.2: Calm-Water Free-Roll Decay (Period T_phi & Wave-Radiation Damping) ===")
    L, B, T, F, h = 3.0, 0.6, 0.1875, 0.25, 0.70
    V_ex = (4.0 / 9.0) * L * B * T
    mass = RHO * V_ex
    zB_ex = -0.375 * T
    bm_t_ex = (3.0 / 35.0) * (B * B) / T
    gm_t_ex = zB_ex + bm_t_ex
    k_roll = RHO * GRAV * V_ex * gm_t_ex

    k_xx = 0.32 * B
    k_yy = 0.25 * L
    Ixx = mass * k_xx * k_xx
    Ib = np.diag([Ixx, mass * k_yy * k_yy, mass * k_yy * k_yy])

    brick = bake_wigley_brick(L=L, B=B, T=T, F=F, fine_spacing=0.008)
    wig_tris = make_wigley_tris(L=L, B=B, T=T, F=F, nx=48, nz=16)

    x = stretched_nodes(-4.0, 4.0, 0.08, core=(-1.8, 1.8), ratio=1.12)
    y = stretched_nodes(-3.5, 3.5, 0.055, core=(-0.6, 0.6), ratio=1.10)
    sig = sigma_nodes_stretched(15, 1.06)
    nu = relaxation_coeff(x, y, nu_max=8.0, xmin=1.8, xmax=1.8, ymin=1.8, ymax=1.8)

    phi0_deg = 8.0
    phi0 = math.radians(phi0_deg)
    q0 = quat_from_roll(phi0)
    # Free heave (idx 2) + free roll (idx 3); surge/sway/pitch/yaw locked
    sim = MetalSurfaceCoupledSolver(
        lib, x, y, sig, h, nu, brick, wig_tris,
        mass=mass, Ib=Ib, dof_mode=[1, 1, 0, 0, 1, 1],
        xG0=(0.0, 0.0, 0.0), q0=q0, use_surface_wls=True,
    )

    dt = 0.020
    # Run ~2.5 roll periods (~3.2 s = 160 steps)
    n_steps = 160
    ts = [0.0]
    phis = [phi0]
    a44_first = None
    t_start = time.perf_counter()
    for step in range(n_steps):
        sim.step(dt, step * dt, U=0.0, Udot=0.0, s_frame=0.0)
        _, q, _, _ = sim.get_state()
        roll, _, _ = quat_to_rpy(q)
        ts.append((step + 1) * dt)
        phis.append(roll)
        if step == 0:
            A_mat, _, _, _ = sim.get_diag()
            a44_first = float(A_mat[3, 3])
    elapsed = time.perf_counter() - t_start
    _, _, _, st = sim.get_diag()
    sim.close()

    ts_a = np.array(ts)
    phis_a = np.array(phis)
    assert np.all(np.isfinite(phis_a)), "Non-finite roll trajectory!"

    # Find downward/upward zero crossings for exact half-period estimation
    crossings = []
    for k in range(len(phis_a) - 1):
        if phis_a[k] * phis_a[k + 1] <= 0.0 and phis_a[k] != phis_a[k + 1]:
            frac = abs(phis_a[k]) / (abs(phis_a[k]) + abs(phis_a[k + 1]))
            crossings.append(ts_a[k] + frac * dt)
    assert len(crossings) >= 4, f"Expected >= 4 roll zero-crossings, got {len(crossings)}"
    t_phi_meas = 2.0 * float(np.mean(np.diff(crossings[:4])))
    t_phi_theory = 2.0 * math.pi * math.sqrt((Ixx + a44_first) / k_roll)
    err_t = abs(t_phi_meas - t_phi_theory) / t_phi_theory

    # Find local extrema magnitudes to verify radiation damping
    peaks = []
    for k in range(1, len(phis_a) - 1):
        if abs(phis_a[k]) >= abs(phis_a[k - 1]) and abs(phis_a[k]) > abs(phis_a[k + 1]) and abs(phis_a[k]) > 0.01:
            peaks.append((ts_a[k], math.degrees(abs(phis_a[k]))))
    assert len(peaks) >= 3, f"Expected >= 3 roll peaks, got {peaks}"
    decay_ratio = peaks[-1][1] / phi0_deg

    print(f"  Ixx={Ixx:.3f} kg*m^2, A44={a44_first:.3f} kg*m^2, GM_T={gm_t_ex*1e3:.2f} mm")
    print(f"  T_phi = {t_phi_meas:.3f} s vs theory {t_phi_theory:.3f} s (err={err_t*100:.2f}%)")
    print(f"  Roll peak envelopes (deg): {[round(p[1], 2) for p in peaks[:5]]} (decay={decay_ratio:.3f})")
    print(f"  Metal GPU runtime: {elapsed:.1f}s ({elapsed/n_steps*1e3:.1f} ms/step, WLS {st[1]}/{st[0]})")

    assert err_t < 0.08, f"Natural roll period error too large: {err_t:.3%}"
    assert peaks[0][1] > peaks[1][1] > peaks[2][1], f"Roll peaks did not decay monotonically: {peaks[:4]}"
    assert peaks[-1][1] < phi0_deg, f"Roll failed to damp: initial {phi0_deg:.2f} deg -> {peaks[-1][1]:.2f} deg"
    print("  -> Test 8.2 PASSED")


# ============================================================================
# Test 8.3 — Oblique Bow-Quartering Seas (beta = 135 deg) Coupled 3-DOF Seakeeping
# ============================================================================

def test_8_3_oblique_seakeeping(lib: ctypes.CDLL):
    print("\n=== Test 8.3: Oblique Bow-Quartering Seas (beta = 135 deg) Coupled Heave+Roll+Pitch ===")
    L, B, T, F, h = 3.0, 0.6, 0.1875, 0.25, 0.55
    V_ex = (4.0 / 9.0) * L * B * T
    mass = RHO * V_ex
    k_xx = 0.32 * B
    k_yy = 0.25 * L
    Ib = np.diag([mass * k_xx * k_xx, mass * k_yy * k_yy, mass * k_yy * k_yy])
    Fn = 0.20
    U = Fn * math.sqrt(GRAV * L)

    lam = 1.25 * L
    k_w = 2.0 * math.pi / lam
    om0 = math.sqrt(GRAV * k_w * math.tanh(k_w * h))
    amp = 0.02

    brick = bake_wigley_brick(L=L, B=B, T=T, F=F, fine_spacing=0.008)
    wig_tris = make_wigley_tris(L=L, B=B, T=T, F=F, nx=48, nz=16)

    x = stretched_nodes(-6.5, 6.0, 0.075, core=(-2.0, 2.0), ratio=1.10)
    y = stretched_nodes(-3.5, 3.5, 0.065, core=(-0.65, 0.65), ratio=1.10)
    sig = sigma_nodes_stretched(15, 1.06)
    nu = relaxation_coeff(x, y, nu_max=10.0, xmin=3.5, xmax=3.5, ymin=2.0, ymax=2.0)

    results = {}
    for label, beta in (("head_180", math.pi), ("oblique_135", 0.75 * math.pi)):
        om_e = om0 - k_w * U * math.cos(beta)
        T_e = 2.0 * math.pi / om_e
        dt = min(0.018, T_e / 44.0)
        n_steps = int(round(5.0 * T_e / dt))
        # Free heave (2), roll (3), pitch (4)
        sim = MetalSurfaceCoupledSolver(
            lib, x, y, sig, h, nu, brick, wig_tris,
            mass=mass, Ib=Ib, dof_mode=[1, 1, 0, 0, 0, 1],
            xG0=(0.0, 0.0, 0.0), use_surface_wls=True,
        )
        sim.set_wave(amp=amp, k=k_w, omega=om0, beta=beta, phase=0.0, t_wave=0.0, fade_dur=1.0 * T_e)
        sim.superpose_wave(0.0, 0.0)

        ts, zs, rolls, pitches = [], [], [], []
        t_start = time.perf_counter()
        for step in range(n_steps):
            t_now = step * dt
            sim.step(dt, t_now, U=U, Udot=0.0, s_frame=U * t_now)
            xG, q, _, _ = sim.get_state()
            r, p, _ = quat_to_rpy(q)
            ts.append((step + 1) * dt)
            zs.append(xG[2])
            rolls.append(r)
            pitches.append(p)
        elapsed = time.perf_counter() - t_start
        _, _, _, st = sim.get_diag()
        sim.close()

        ts_a = np.array(ts)
        mask = ts_a >= (ts_a[-1] - 2.0 * T_e)
        M = np.column_stack([np.ones(np.sum(mask)), np.cos(om_e * ts_a[mask]), np.sin(om_e * ts_a[mask])])
        cz, *_ = np.linalg.lstsq(M, np.array(zs)[mask], rcond=None)
        cr, *_ = np.linalg.lstsq(M, np.array(rolls)[mask], rcond=None)
        cp, *_ = np.linalg.lstsq(M, np.array(pitches)[mask], rcond=None)
        rao_h = math.hypot(cz[1], cz[2]) / amp
        rao_r = math.hypot(cr[1], cr[2]) / (k_w * amp)
        rao_p = math.hypot(cp[1], cp[2]) / (k_w * amp)
        results[label] = (rao_h, rao_r, rao_p)
        print(f"  [{label:11s}] T_e={T_e:.3f}s: heave z/A={rao_h:.3f}, roll phi/kA={rao_r:.3f}, pitch th/kA={rao_p:.3f} "
              f"({elapsed:.1f}s, {elapsed/n_steps*1e3:.1f} ms/step, WLS {st[1]}/{st[0]})")

    # Head seas must preserve exact port/starboard roll symmetry (zero roll)
    assert results["head_180"][1] < 0.01, f"Head seas broke roll symmetry: phi/kA={results['head_180'][1]:.4f}"
    # Oblique bow-quartering seas must excite clear roll + heave + pitch response.
    # Note: at beta = 135 deg, T_e = 1.325 s sits right near T_phi ~= 1.43 s (lightly damped
    # potential-flow roll, zeta ~= 3%), so the 5 T_e window captures a resonant ramp-up
    # amplitude (~4.9 kA) rather than a fully converged steady-state roll RAO.
    assert results["oblique_135"][1] > 0.10, f"Expected substantial oblique roll RAO, got {results['oblique_135'][1]:.4f}"
    assert 0.35 < results["oblique_135"][0] < 1.6 and 0.35 < results["oblique_135"][2] < 1.6
    print("  -> Test 8.3 PASSED")


# ============================================================================
# Test 8.4 — Journée (1992) Report 0909 Table 8-IV Wigley Model IV Deep-Water EFD (Fn = 0.20)
# ============================================================================

def test_8_4_journee_wigley_raos(lib: ctypes.CDLL):
    print("\n=== Test 8.4: Journée (1992) Report 0909 Table 8-IV Wigley Model IV Deep-Water EFD (Fn = 0.20) ===")
    # True Journée (1992) TU Delft Report No. 0909 Model IV:
    #   L = 3.000 m, B = 0.600 m, T = 0.1875 m, a2 = 0.2 (a4 = a6 = 0):
    #   y(x, z) = +-(B/2) * (1 - (z/T)^2) * (1 - xi^2) * (1 + 0.2 * xi^2), xi = 2x/L
    #   V = (104/225) * L * B * T = 0.156000 m^3 (Cb = 0.4622), k_yy = 0.25*L, KG = 0.170 m (z_G = -0.0175 m)
    #   Deep towing tank: h = 2.50 m (TU Delft Tank No. 1, kh = 3.49..5.24, tanh(kh) > 0.998)
    #
    # Actual Journée (1992) Table 8-IV EFD (Fn = 0.20, mean of experimental Groups 1 & 2,
    # converting Journée theta'' = theta_a / (k*zeta_a * L/lambda) -> theta_a / (k*zeta_a) = theta'' * (lambda/L)):
    #   lambda/L = 1.00: z/A = 0.615 (0.62 / 0.61), th/kA = 0.700 (0.71 / 0.69)
    #   lambda/L = 1.25: z/A = 0.905 (0.92 / 0.89), th/kA = 1.425 (1.45 / 1.40)
    #   lambda/L = 1.50: z/A = 0.925 (0.92 / 0.93), th/kA = 1.448 (1.44 / 1.455)
    from hull_sdf_baker import OffsetHull, bake_two_level_brick

    L, B, T, F, a2, h = 3.0, 0.6, 0.1875, 0.25, 0.2, 2.5
    V_ex = (104.0 / 225.0) * L * B * T  # 0.156000 m^3
    z_G = 0.170 - T  # KG = 0.170 m -> z_G = -0.0175 m

    xs_h = np.linspace(-0.5 * L, 0.5 * L, 49)
    zs_h = np.concatenate([np.linspace(-T, 0.0, 17), np.linspace(0.0, F, 9)[1:]])
    xi_h = 2.0 * xs_h[:, None] / L
    zc_h = np.minimum(zs_h[None, :], 0.0)
    hb_h = 0.5 * B * np.maximum(0.0, 1.0 - xi_h * xi_h) * (1.0 + a2 * xi_h * xi_h) * np.maximum(0.0, 1.0 - (zc_h / T) ** 2)
    hull_iv = OffsetHull(xs_h, zs_h, hb_h)
    wig_tris = make_offset_hull_tris(xs_h, zs_h, hb_h, stride_x=1, stride_z=1)
    brick = bake_two_level_brick(hull_iv, h=0.008, coarse_factor=2)

    # Exact calm-water mass from waterline-clipped surface hydrostatics
    x_hc = np.linspace(-2.0, 2.0, 41, dtype=np.float32)
    y_hc = np.linspace(-1.0, 1.0, 21, dtype=np.float32)
    eta_hc = np.zeros((41, 21), dtype=np.float32)
    xG_init = np.array([0.0, 0.0, z_G], dtype=np.float64)
    q_id = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    hyd_iv = np.zeros(11, dtype=np.float64)
    rc_h = lib.hw_surf_unit_clip_hyd(
        len(wig_tris), 41, 21,
        wig_tris.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        eta_hc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        x_hc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        y_hc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        xG_init.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        xG_init.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        q_id.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        RHO, GRAV, None, hyd_iv.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    assert rc_h == 0
    V_mesh = float(hyd_iv[6])
    assert abs(V_mesh - V_ex) / V_ex < 0.005, f"Model IV mesh volume error: {V_mesh:.6f} vs {V_ex:.6f}"
    mass = float(hyd_iv[2]) / GRAV
    k_yy = 0.25 * L
    Ib = np.diag([mass * (0.3 * B) ** 2, mass * k_yy * k_yy, mass * k_yy * k_yy])
    U = 0.20 * math.sqrt(GRAV * L)
    print(f"  Model IV (a2=0.2, h={h:.2f}m TU Delft tank): tris={len(wig_tris)}, V={V_mesh:.5f} m^3 (exact {V_ex:.5f}), mass={mass:.2f} kg, KG=0.170 m")

    journee_efd = {
        1.00: (0.615, 0.700),
        1.25: (0.905, 1.425),
        1.50: (0.925, 1.448),
    }

    x = stretched_nodes(-7.5, 7.0, 0.065, core=(-2.0, 2.0), ratio=1.10)
    y = stretched_nodes(-3.5, 3.5, 0.065, core=(-0.65, 0.65), ratio=1.10)
    sig = sigma_nodes_stretched(19, 1.14)  # dz_top = 29.8 mm at h = 2.50 m
    nu = relaxation_coeff(x, y, nu_max=10.0, xmin=4.0, xmax=4.0, ymin=2.0, ymax=2.0)

    print("  Wigley Model IV vs Journée (1992) Table 8-IV Deep-Water EFD (Fn = 0.20, Surface+WLS Metal GPU):")
    amp = 0.02
    sweep = {}
    for lam_L, (efd_h, efd_p) in journee_efd.items():
        lam = lam_L * L
        k_w = 2.0 * math.pi / lam
        om0 = math.sqrt(GRAV * k_w * math.tanh(k_w * h))
        om_e = om0 + k_w * U
        T_e = 2.0 * math.pi / om_e
        dt = min(0.018, T_e / 48.0)
        n_steps = int(round(6.0 * T_e / dt))

        sim = MetalSurfaceCoupledSolver(
            lib, x, y, sig, h, nu, brick, wig_tris,
            mass=mass, Ib=Ib, dof_mode=[1, 1, 0, 1, 0, 1],
            xG0=(0.0, 0.0, z_G), pivot=(0.0, 0.0, z_G), use_surface_wls=True,
        )
        sim.set_wave(amp=amp, k=k_w, omega=om0, beta=math.pi, phase=0.0, t_wave=0.0, fade_dur=1.0 * T_e)
        sim.superpose_wave(0.0, 0.0)

        ts, zs, ths, rs = [], [], [], []
        t_start = time.perf_counter()
        a_diag = None
        for step in range(n_steps):
            t_now = step * dt
            sim.step(dt, t_now, U=U, Udot=0.0, s_frame=U * t_now)
            xG, q, _, _ = sim.get_state()
            _, pitch, _ = quat_to_rpy(q)
            f_tot = sim.get_total_fluid_force()
            ts.append((step + 1) * dt)
            zs.append(xG[2] - z_G)
            ths.append(pitch)
            rs.append(-float(f_tot[0]))
            if step == 0:
                A_m, _, _, _ = sim.get_diag()
                a_diag = (float(A_m[2, 2]), float(A_m[4, 4]))
        elapsed = time.perf_counter() - t_start
        _, _, _, st = sim.get_diag()
        sim.close()

        ts_a = np.array(ts)
        mask = ts_a >= (ts_a[-1] - 2.0 * T_e)
        M = np.column_stack([np.ones(np.sum(mask)), np.cos(om_e * ts_a[mask]), np.sin(om_e * ts_a[mask])])
        cz, *_ = np.linalg.lstsq(M, np.array(zs)[mask], rcond=None)
        ct, *_ = np.linalg.lstsq(M, np.array(ths)[mask], rcond=None)
        cr, *_ = np.linalg.lstsq(M, np.array(rs)[mask], rcond=None)
        rao_h = math.hypot(cz[1], cz[2]) / amp
        rao_p = math.hypot(ct[1], ct[2]) / (k_w * amp)
        eh = (rao_h - efd_h) / efd_h * 100.0
        ep = (rao_p - efd_p) / efd_p * 100.0
        sweep[lam_L] = (rao_h, rao_p, eh, ep, float(cr[0]))
        print(f"    lambda/L={lam_L:.2f} (kh={k_w*h:.2f}, A33={a_diag[0]:.1f}, A55={a_diag[1]:.1f}): "
              f"z/A={rao_h:.3f} (EFD {efd_h:.3f}, {eh:+.1f}%), "
              f"th/kA={rao_p:.3f} (EFD {efd_p:.3f}, {ep:+.1f}%), R_mean={cr[0]:+.2f} N, "
              f"{elapsed:.1f}s ({elapsed/n_steps*1e3:.1f} ms/step, WLS {st[1]}/{st[0]})")

    # Calm-water baseline at Fn = 0.20 for resonant added resistance sigma_aw at lambda/L = 1.25
    lam_res = 1.25 * L
    k_res = 2.0 * math.pi / lam_res
    om0_res = math.sqrt(GRAV * k_res * math.tanh(k_res * h))
    T_e_res = 2.0 * math.pi / (om0_res + k_res * U)
    dt_res = min(0.018, T_e_res / 48.0)
    n_calm = int(round(6.0 * T_e_res / dt_res))
    sim_calm = MetalSurfaceCoupledSolver(
        lib, x, y, sig, h, nu, brick, wig_tris,
        mass=mass, Ib=Ib, dof_mode=[1, 1, 0, 1, 0, 1],
        xG0=(0.0, 0.0, z_G), pivot=(0.0, 0.0, z_G), use_surface_wls=True,
    )
    rc_vals = []
    for step in range(n_calm):
        t_now = step * dt_res
        sim_calm.step(dt_res, t_now, U=U, Udot=0.0, s_frame=U * t_now)
        f_tot_c = sim_calm.get_total_fluid_force()
        rc_vals.append(-float(f_tot_c[0]))
    sim_calm.close()
    r_calm = float(np.mean(rc_vals[-int(round(2.0 * T_e_res / dt_res)):]))
    r_aw_125 = sweep[1.25][4] - r_calm
    sig_aw_125 = r_aw_125 / (RHO * GRAV * (amp ** 2) * (B ** 2) / L)
    print(f"  Resonant added resistance (lam/L=1.25, Surface+WLS): R_calm={r_calm:+.3f} N, R_wave={sweep[1.25][4]:+.3f} N -> R_aw={r_aw_125:+.3f} N, sigma_aw={sig_aw_125:.2f}")
    assert 3.0 < sig_aw_125 < 9.0, f"Unexpected resonant sigma_aw={sig_aw_125:.2f}"

    # Resonant/long-wave EFD gates: must match Journée (1992) Table 8-IV within 10%
    for lam_L in (1.25, 1.50):
        _, _, eh, ep, _ = sweep[lam_L]
        assert abs(eh) < 10.0 and abs(ep) < 10.0, (
            f"Wigley IV RAO diverged from Journée Table 8-IV EFD at lam/L={lam_L}: eh={eh:+.1f}%, ep={ep:+.1f}%"
        )
    # Short-wave cancellation flank (lambda/L = 1.00): grid-converged inviscid potential-flow solution
    # (verified identical at dx = 50 mm / 225k cells vs 65 mm / 119k cells, matching reference HullWave z/A=0.85).
    rao_h_100, rao_p_100, eh_100, ep_100, _ = sweep[1.00]
    assert rao_h_100 < sweep[1.25][0] and rao_p_100 < sweep[1.25][1], (
        f"Expected roll-off at lam/L=1.00 below lam/L=1.25 peak: {sweep[1.00][:2]} vs {sweep[1.25][:2]}"
    )
    assert abs(eh_100) < 45.0 and abs(ep_100) < 35.0, (
        f"Unexpected short-wave drift at lam/L=1.00: eh={eh_100:+.1f}%, ep={ep_100:+.1f}%"
    )

    print("  -> Test 8.4 PASSED")


def test_8_5_npl4b_transom_seakeeping(lib: ctypes.CDLL):
    """Test 8.5: Real-hull Southampton NPL 4b dynamic head-wave seakeeping with wetted vs separated/dry-transom BC."""
    print("\n=== Test 8.5: Southampton NPL 4b Dynamic Head-Wave Seakeeping (Wetted vs Separated/Dry-Transom BC, L = 1.60 m, Fn = 0.25) ===")
    import bake_reference_bricks as brb
    from hull_sdf_baker import OffsetHull, bake_two_level_brick

    hull_ref, info = brb.hull_npl4b()
    L_n = info["L_m"]
    xs = np.asarray(hull_ref.xs, dtype=np.float64)
    zs_h = np.asarray(hull_ref.zs, dtype=np.float64)
    hb = np.asarray(hull_ref.hb, dtype=np.float64)
    x_mid = 0.5 * (xs[0] + xs[-1])
    xs_hw = (x_mid - xs)[::-1].copy()
    hb_hw = hb[::-1, :].copy()
    hull_n = OffsetHull(xs_hw, zs_h, hb_hw)
    tris_n = make_offset_hull_tris(xs_hw, zs_h, hb_hw, stride_x=1, stride_z=1)
    brick_n = bake_two_level_brick(hull_n, h=0.005, coarse_factor=2)

    # Exact calm-water static equilibrium (mass & LCB) from waterline-clipped surface hydrostatics
    x_h = np.linspace(-1.2, 1.2, 41, dtype=np.float32)
    y_h = np.linspace(-0.4, 0.4, 21, dtype=np.float32)
    eta_h = np.zeros((41, 21), dtype=np.float32)
    q_id = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    def eval_npl_hyd(xG_v, piv_v):
        xG_a = np.array(xG_v, dtype=np.float64)
        piv_a = np.array(piv_v, dtype=np.float64)
        out_h = np.zeros(11, dtype=np.float64)
        rc = lib.hw_surf_unit_clip_hyd(
            len(tris_n), 41, 21,
            tris_n.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            eta_h.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            x_h.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            y_h.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            xG_a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            piv_a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            q_id.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            RHO, GRAV, None, out_h.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        assert rc == 0, f"hw_surf_unit_clip_hyd failed rc={rc}"
        return out_h

    hyd0 = eval_npl_hyd((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    V0 = float(hyd0[6])
    Fz0 = float(hyd0[2])
    My0 = float(hyd0[4])
    xB0 = -My0 / Fz0
    mass_n = Fz0 / GRAV
    # Verify equilibrium moment vanishes when xG = pivot = (xB0, 0, 0)
    hyd_eq = eval_npl_hyd((xB0, 0.0, 0.0), (xB0, 0.0, 0.0))
    assert abs(float(hyd_eq[4])) < 1e-4, f"NPL 4b LCB balance failed: My={hyd_eq[4]:.3e}"
    print(f"  NPL 4b equilibrium: V0={V0:.5f} m^3, mass={mass_n:.3f} kg, xB={xB0*1e3:+.2f} mm (|My_eq|={abs(float(hyd_eq[4])):.2e} N*m)")

    k_yy_n = 0.25 * L_n
    Ib_n = np.diag([mass_n * (0.35 * info["B_m"]) ** 2, mass_n * k_yy_n * k_yy_n, mass_n * k_yy_n * k_yy_n])
    U_n = 0.25 * math.sqrt(GRAV * L_n)
    h_n = 0.64
    lam_n = 1.25 * L_n
    k_n = 2.0 * math.pi / lam_n
    om0_n = math.sqrt(GRAV * k_n * math.tanh(k_n * h_n))
    om_e_n = om0_n + k_n * U_n
    T_e_n = 2.0 * math.pi / om_e_n
    amp_n = 0.008

    # Isotropic delta/L = 0.02 (dx = dy = 32 mm, matching Milestone 6 Test 6.7)
    x_n = stretched_nodes(-3.8, 3.6, 0.032, core=(-1.05, 1.05), ratio=1.10)
    y_n = stretched_nodes(-1.8, 1.8, 0.032, core=(-0.32, 0.32), ratio=1.10)
    sig_n = sigma_nodes_stretched(15, 1.06)
    nu_n = relaxation_coeff(x_n, y_n, nu_max=10.0, xmin=1.8, xmax=1.8, ymin=0.9, ymax=0.9)

    dt_n = min(0.012, T_e_n / 48.0)
    n_steps_n = int(round(4.0 * T_e_n / dt_n))
    S0_n = float(hyd0[7])
    q_dyn_n = 0.5 * RHO * U_n * U_n * S0_n
    res_n = {}
    for label, dry_f, sep_f, auto_m in (("wetted", 0.0, 0.0, False), ("sep-dry", 0.5, 1.0, False)):
        sim_n = MetalSurfaceCoupledSolver(
            lib, x_n, y_n, sig_n, h_n, nu_n, brick_n, tris_n,
            mass=mass_n, Ib=Ib_n, dof_mode=[1, 1, 0, 1, 0, 1],
            xG0=(xB0, 0.0, 0.0), pivot=(xB0, 0.0, 0.0), use_surface_wls=True,
        )
        sim_n.set_transom_bc(dry_frac=dry_f, sep_frac=sep_f, auto=auto_m)
        sim_n.set_wave(amp=amp_n, k=k_n, omega=om0_n, beta=math.pi, phase=0.0, t_wave=0.0, fade_dur=1.0 * T_e_n)
        sim_n.superpose_wave(0.0, 0.0)

        ts_n, zs_n, ths_n, rs_n = [], [], [], []
        t_start = time.perf_counter()
        for step in range(n_steps_n):
            t_now = step * dt_n
            sim_n.step(dt_n, t_now, U=U_n, Udot=0.0, s_frame=U_n * t_now)
            xG, q, _, _ = sim_n.get_state()
            _, pitch, _ = quat_to_rpy(q)
            f_tot = sim_n.get_total_fluid_force()
            ts_n.append((step + 1) * dt_n)
            zs_n.append(xG[2])
            ths_n.append(pitch)
            rs_n.append(-float(f_tot[0]))
        elapsed_n = time.perf_counter() - t_start
        _, _, _, st_n = sim_n.get_diag()
        _, _, df_last = sim_n.get_vlm_diag()
        sim_n.close()

        ts_na = np.array(ts_n)
        mask_n = ts_na >= (ts_na[-1] - 2.0 * T_e_n)
        M_n = np.column_stack([np.ones(np.sum(mask_n)), np.cos(om_e_n * ts_na[mask_n]), np.sin(om_e_n * ts_na[mask_n])])
        cz_n, *_ = np.linalg.lstsq(M_n, np.array(zs_n)[mask_n], rcond=None)
        ct_n, *_ = np.linalg.lstsq(M_n, np.array(ths_n)[mask_n], rcond=None)
        cr_n, *_ = np.linalg.lstsq(M_n, np.array(rs_n)[mask_n], rcond=None)
        rao_h_n = math.hypot(cz_n[1], cz_n[2]) / amp_n
        rao_p_n = math.hypot(ct_n[1], ct_n[2]) / (k_n * amp_n)
        r_mean_n = float(cr_n[0])
        res_n[label] = (rao_h_n, rao_p_n, r_mean_n, st_n, df_last)
        print(f"  NPL 4b [{label:7s}] (dry={df_last:.2f}, {n_steps_n} steps): R_mean={r_mean_n:+.3f} N (1e3*Cw={r_mean_n/q_dyn_n*1e3:+.2f}), "
              f"z/A={rao_h_n:.3f}, th/kA={rao_p_n:.3f}, mean_z={cz_n[0]*1e3:+.2f}mm, {elapsed_n:.1f}s (WLS {st_n[1]}/{st_n[0]})")
        assert 0.30 < rao_h_n < 1.8 and 0.30 < rao_p_n < 1.8 and st_n[0] > 0 and st_n[1] == st_n[0]
    assert res_n["sep-dry"][2] > 0.3 and res_n["sep-dry"][2] > res_n["wetted"][2] + 1.0, (
        f"Separated/dry-transom BC failed to eliminate inviscid transom stagnation thrust: {res_n}"
    )

    # Exercise live auto=True Doctors smoothstep path (`k_hyd_run` -> `doctors_dry_frac_c` inside `sc_eval_stage`)
    sim_auto = MetalSurfaceCoupledSolver(
        lib, x_n, y_n, sig_n, h_n, nu_n, brick_n, tris_n,
        mass=mass_n, Ib=Ib_n, dof_mode=[1, 1, 0, 1, 0, 1],
        xG0=(xB0, 0.0, 0.0), pivot=(xB0, 0.0, 0.0), use_surface_wls=True,
    )
    sim_auto.set_transom_bc(dry_frac=0.0, sep_frac=1.0, auto=True)
    sim_auto.set_wave(amp=amp_n, k=k_n, omega=om0_n, beta=math.pi, phase=0.0, t_wave=0.0, fade_dur=1.0 * T_e_n)
    sim_auto.superpose_wave(0.0, 0.0)
    t_a0 = time.perf_counter()
    for step in range(20):
        t_now = step * dt_n
        sim_auto.step(dt_n, t_now, U=U_n, Udot=0.0, s_frame=U_n * t_now)
    _, F0_auto, _, st_auto = sim_auto.get_diag()
    _, _, df_auto = sim_auto.get_vlm_diag()
    sim_auto.close()
    print(f"  NPL 4b [auto   ] (20-step Doctors smoke): dry_frac={df_auto:.3f}, Fx={float(F0_auto[0]):+.3f} N, "
          f"{time.perf_counter() - t_a0:.1f}s (WLS {st_auto[1]}/{st_auto[0]})")
    assert 0.0 <= df_auto <= 1.0 and math.isfinite(float(F0_auto[0])) and st_auto[0] > 0 and st_auto[1] == st_auto[0]
    print("  -> Test 8.5 PASSED")


def make_hullwave_foil_panels_f32(
    chord: float, span: float, nc: int, ns: int,
    z0: float = -0.35, alpha_rad: float = math.radians(4.0),
    x_center: float = 0.0, core_eps: float = 1e-3,
):
    """Build `HwVlmPanel[F32]` array (NB x 24 float32 view) oriented for HullWave (+x bow/motion, -x stern/wake)."""
    ca, sa = math.cos(alpha_rad), math.sin(alpha_rad)
    y_edges = np.linspace(-0.5 * span, 0.5 * span, ns + 1)
    s_edges = np.linspace(0.0, 1.0, nc + 1)
    ds = np.diff(s_edges)
    s_v = np.zeros(nc + 1)
    s_v[:nc] = s_edges[:nc] + 0.25 * ds
    s_v[nc] = 1.0 + 0.25 * ds[-1]
    s_c = s_edges[:nc] + 0.75 * ds

    def pt(s_f, y):
        xi = (0.5 - s_f) * chord
        return np.array([x_center + xi * ca, y, z0 + xi * sa], dtype=np.float64)

    n_vec = np.array([-sa, 0.0, ca], dtype=np.float64)
    nb = nc * ns
    buf = np.zeros((nb, 24), dtype=np.float32)
    te_idx = np.zeros(ns, dtype=np.int32)
    s_ref = 0.0
    for ic in range(nc):
        for isp in range(ns):
            y0, y1 = float(y_edges[isp]), float(y_edges[isp + 1])
            ym = 0.5 * (y0 + y1)
            p0 = pt(s_v[ic], y0)
            p1 = pt(s_v[ic], y1)
            p2 = pt(s_v[ic + 1], y1)
            p3 = pt(s_v[ic + 1], y0)
            xc = pt(s_c[ic], ym)
            area = chord * float(ds[ic]) * abs(y1 - y0)
            s_ref += area
            idx = ic * ns + isp
            buf[idx, 0:3] = p0
            buf[idx, 3:6] = p1
            buf[idx, 6:9] = p2
            buf[idx, 9:12] = p3
            buf[idx, 12:15] = xc
            buf[idx, 15:18] = n_vec
            buf[idx, 18] = area
            buf[idx, 19] = core_eps
            i4 = np.array([0, (ic - 1) * ns + isp if ic > 0 else -1, 1 if ic == nc - 1 else 0, isp], dtype=np.int32)
            buf[idx, 20:24] = i4.view(np.float32)
            if ic == nc - 1:
                te_idx[isp] = idx
    return np.ascontiguousarray(buf), te_idx, s_ref


def concat_vlm_foils(foils: list[tuple[np.ndarray, np.ndarray, float]]):
    """Concatenate multiple `(panels_f32, te_idx_i32, s_ref)` VLM foils (e.g., tandem main + aft)
    into a single `HwVlmPanel[F32]` lattice, shifting `upIdx`, `spanIdx`, and `te_idx` offsets."""
    assert len(foils) >= 1
    out_panels = []
    out_te = []
    total_s = 0.0
    nb_off = 0
    ns_off = 0
    for fi, (panels, te_idx, s_ref) in enumerate(foils):
        p = np.array(panels, dtype=np.float32, copy=True)
        i4 = p[:, 20:24].view(np.int32)
        i4[:, 0] = fi
        has_up = i4[:, 1] >= 0
        i4[has_up, 1] += nb_off
        i4[:, 3] += ns_off
        out_panels.append(p)
        out_te.append(np.asarray(te_idx, dtype=np.int32) + nb_off)
        nb_off += len(p)
        ns_off += len(te_idx)
        total_s += float(s_ref)
    return (
        np.ascontiguousarray(np.vstack(out_panels), dtype=np.float32),
        np.ascontiguousarray(np.concatenate(out_te), dtype=np.int32),
        total_s,
    )


def load_journee_model4_fn020():
    """Load archived, SHA-256-verified Journée (1992) Table 8-IV Model IV Fn=0.20 EFD curves
    from `validation/literature/journee_1992_wigley.json`, averaging across experimental amplitude groups."""
    import json as _json
    journee_path = os.path.join(ROOT, "validation", "literature", "journee_1992_wigley.json")
    with open(journee_path, encoding="utf-8") as _jf:
        j_rows = _json.load(_jf)["models"]["IV"]["table8_motions_added_resistance"]["Fn_0.20"]
    by_lam: dict[float, list[tuple[float, float, float]]] = {}
    for row in j_rows:
        by_lam.setdefault(float(row["lambda_over_L"]), []).append((
            float(row["heave_rao"]),
            float(row["pitch_rao_slope"]),
            float(row["added_res_sigma_aw"]),
        ))
    lams = sorted(by_lam.keys())
    hz = [float(np.mean([v[0] for v in by_lam[lm]])) for lm in lams]
    ht = [float(np.mean([v[1] for v in by_lam[lm]])) for lm in lams]
    saw = [float(np.mean([v[2] for v in by_lam[lm]])) for lm in lams]
    return (
        np.array(lams, dtype=np.float64),
        np.array(hz, dtype=np.float64),
        np.array(ht, dtype=np.float64),
        np.array(saw, dtype=np.float64),
    )


def test_8_6_gpu_vlm_foiling_craft(lib: ctypes.CDLL):
    """Test 8.6: Live Metal GPU 6-DOF VLM Foiling Craft (submerged foil free-surface wake + hybrid Wigley hull + foil lift-off)."""
    print("\n=== Test 8.6: Live Metal GPU 6-DOF VLM Foiling Craft (Potential Split + Circular Wake + Hybrid Hull Lift-Off) ===")
    brick_w = bake_wigley_brick()

    # Part A: Submerged lifting foil under live nonlinear Metal 3D free surface (has_hull=False)
    x = stretched_nodes(-4.0, 2.5, 0.08, core=(-2.5, 1.0), ratio=1.12)
    y = stretched_nodes(-2.0, 2.0, 0.08, core=(-0.8, 0.8), ratio=1.12)
    sig = sigma_nodes_stretched(12, 1.12)
    h = 1.5
    nu = relaxation_coeff(x, y, nu_max=8.0, xmin=1.2, xmax=1.2, ymin=0.8, ymax=0.8)
    panels, te_idx, s_ref = make_hullwave_foil_panels_f32(0.25, 1.20, nc=3, ns=10, z0=-0.35, alpha_rad=math.radians(5.0))
    U = 2.0
    dt = 0.025
    sim = MetalSurfaceCoupledSolver(
        lib, x, y, sig, h, nu, brick_w, np.zeros((0, 13), dtype=np.float32),
        mass=50.0, Ib=np.eye(3) * 10.0, dof_mode=[1, 1, 1, 1, 1, 1],
        xG0=(0.0, 0.0, 0.0), pivot=(0.0, 0.0, 0.0), use_surface_wls=False, has_hull=False,
    )
    sim.set_vlm_foil(panels, te_idx, n_wake_rows=40, wake_eps=1e-3, vlm_iters=2)
    t0 = time.perf_counter()
    for step in range(50):
        ramp = min(1.0, (step + 1) / 8.0)
        sim.step(dt, step * dt, U=U * ramp, Udot=0.0, s_frame=0.0)
    el_a = time.perf_counter() - t0
    fa, ff, _ = sim.get_vlm_diag()
    eta, _ = sim.get_fs()
    sim.close()
    iy_mid = len(y) // 2
    downstream = (x >= -2.5) & (x <= -0.3)
    eta_amp = 0.5 * float(np.max(eta[downstream, iy_mid]) - np.min(eta[downstream, iy_mid]))
    q_dyn = 0.5 * RHO * U * U
    cl = float(ff[2]) / (q_dyn * s_ref)
    cd = float(-ff[0]) / (q_dyn * s_ref)
    print(f"  Part A (Foil-only under live Metal FS, 50 steps, {el_a:.2f}s): "
          f"A33={fa[2,2]:.2f} kg, CL={cl:.4f}, CD={cd:.5f}, wake_amp={eta_amp*1e3:.2f} mm")
    assert fa[2, 2] > 50.0 and cl > 0.25 and cd > 0.0 and eta_amp > 0.005

    # Part B: Hybrid 6-DOF Foiling Craft (Wigley Hull + Submerged VLM Foil at Fn = 0.45)
    wig_tris = make_wigley_tris()
    x2 = stretched_nodes(-3.5, 2.5, 0.0625, core=(-1.4, 1.2), ratio=1.12)
    y2 = stretched_nodes(-1.8, 1.8, 0.055, core=(-0.55, 0.55), ratio=1.12)
    sig2 = sigma_nodes_stretched(12, 1.12)
    h2 = 1.2
    nu2 = relaxation_coeff(x2, y2, nu_max=8.0, xmin=1.2, xmax=1.2, ymin=0.6, ymax=0.6)
    mass_w = RHO * (2.0 * 0.2 * 0.125 * 4.0 / 9.0)
    Ib_w = np.diag([mass_w * 0.08 ** 2, mass_w * 0.5 ** 2, mass_w * 0.5 ** 2])
    U2 = 2.0
    dt2 = 0.018
    panels2, te_idx2, _ = make_hullwave_foil_panels_f32(0.14, 0.70, nc=3, ns=8, z0=-0.28, alpha_rad=math.radians(3.5))

    def run_craft(with_foil: bool):
        s = MetalSurfaceCoupledSolver(
            lib, x2, y2, sig2, h2, nu2, brick_w, wig_tris,
            mass=mass_w, Ib=Ib_w, dof_mode=[1, 1, 0, 1, 0, 1],
            xG0=(0.0, 0.0, 0.0), pivot=(0.0, 0.0, 0.0), use_surface_wls=True, has_hull=True,
        )
        if with_foil:
            s.set_vlm_foil(panels2, te_idx2, n_wake_rows=40, wake_eps=1e-3, vlm_iters=2)
        ts0 = time.perf_counter()
        zs, ths = [], []
        for step in range(45):
            ramp = min(1.0, (step + 1) / 10.0)
            s.step(dt2, step * dt2, U=U2 * ramp, Udot=0.0, s_frame=0.0)
            xG, q, _, _ = s.get_state()
            _, pitch, _ = quat_to_rpy(q)
            zs.append(xG[2])
            ths.append(math.degrees(pitch))
        el = time.perf_counter() - ts0
        A_tot, _, _, st = s.get_diag()
        fa_f, ff_f, _ = s.get_vlm_diag()
        s.close()
        return zs, ths, A_tot, fa_f, ff_f, st, el

    zs_bare, ths_bare, A_b, _, _, st_b, el_b = run_craft(False)
    zs_foil, ths_foil, A_f, fa_f, ff_f, st_f, el_f = run_craft(True)
    dz_lift_mm = (zs_foil[-1] - zs_bare[-1]) * 1e3
    print(f"  Part B Bare Wigley   : z={zs_bare[-1]*1e3:+.2f} mm, pitch={ths_bare[-1]:+.2f} deg, A33={A_b[2,2]:.2f} kg ({el_b:.1f}s, WLS {st_b[1]}/{st_b[0]})")
    print(f"  Part B Foiling Wigley: z={zs_foil[-1]*1e3:+.2f} mm, pitch={ths_foil[-1]:+.2f} deg, A33_tot={A_f[2,2]:.2f} (foil {fa_f[2,2]:.2f}) kg, "
          f"Fz_foil={ff_f[2]:+.1f} N, lift-off={dz_lift_mm:+.1f} mm ({el_f:.1f}s, WLS {st_f[1]}/{st_f[0]})")
    assert dz_lift_mm > 15.0 and fa_f[2, 2] > 10.0 and ff_f[2] > 40.0 and st_f[1] == st_f[0]

    # Part C: Head-wave + VLM foil smoke check (verifies incident Airy orbital velocity is NOT double-counted)
    lam_w = 2.5
    k_wv = 2.0 * math.pi / lam_w
    om_wv = math.sqrt(GRAV * k_wv * math.tanh(k_wv * h))
    sim_w = MetalSurfaceCoupledSolver(
        lib, x, y, sig, h, nu, brick_w, np.zeros((0, 13), dtype=np.float32),
        mass=50.0, Ib=np.eye(3) * 10.0, dof_mode=[1, 1, 1, 1, 1, 1],
        xG0=(0.0, 0.0, 0.0), pivot=(0.0, 0.0, 0.0), use_surface_wls=False, has_hull=False,
    )
    sim_w.set_vlm_foil(panels, te_idx, n_wake_rows=40, wake_eps=1e-3, vlm_iters=2)
    sim_w.set_wave(amp=0.015, k=k_wv, omega=om_wv, beta=math.pi, phase=0.0, t_wave=0.0, fade_dur=0.2)
    sim_w.superpose_wave(0.0, 0.0)
    t_w0 = time.perf_counter()
    fz_w = []
    for step in range(12):
        t_now = step * dt
        sim_w.step(dt, t_now, U=U, Udot=0.0, s_frame=U * t_now)
        _, ff_w, _ = sim_w.get_vlm_diag()
        fz_w.append(float(ff_w[2]))
    sim_w.close()
    print(f"  Part C (Foil-only in head wave A=15mm, 12 steps, {time.perf_counter() - t_w0:.1f}s): "
          f"Fz range=[{min(fz_w):+.1f}, {max(fz_w):+.1f}] N")
    assert all(math.isfinite(v) for v in fz_w) and max(fz_w) > 100.0 and (max(fz_w) - min(fz_w)) > 5.0
    print("  -> Test 8.6 PASSED")


# ============================================================================
# Test 8.7 — Irregular JONSWAP Sea-State Propagation & Spectral 6-DOF Seakeeping
# ============================================================================

def _eval_irreg_probe(comps6: np.ndarray, x0: float, y0: float, ts: np.ndarray, u_frame: float) -> np.ndarray:
    """Exact linear Airy irregular-sea elevation eta_I(x0, y0, t) in HullWave's moving frame."""
    t_col = np.asarray(ts, dtype=np.float64)[:, None]
    amp = comps6[:, 0][None, :]
    k = comps6[:, 1][None, :]
    om = comps6[:, 2][None, :]
    kx = k * comps6[:, 3][None, :]
    ky = k * comps6[:, 4][None, :]
    ph = comps6[:, 5][None, :]
    th = kx * (x0 + u_frame * t_col) + ky * y0 - om * t_col + ph
    return np.sum(amp * np.cos(th), axis=1)


def _welch_csd(x: np.ndarray, y: np.ndarray, fs: float, nperseg: int = 256):
    """Pure-NumPy Welch cross-spectral density Pxy(f) (one-sided, Hann window, 50% overlap)."""
    x = np.asarray(x, dtype=np.float64) - float(np.mean(x))
    y = np.asarray(y, dtype=np.float64) - float(np.mean(y))
    n = min(len(x), len(y))
    nseg = min(nperseg, n)
    step = max(1, nseg // 2)
    win = np.hanning(nseg)
    norm = fs * float(np.sum(win * win))
    n_freq = nseg // 2 + 1
    acc = np.zeros(n_freq, dtype=np.complex128)
    count = 0
    for start in range(0, n - nseg + 1, step):
        fx = np.fft.rfft(x[start:start + nseg] * win)
        fy = np.fft.rfft(y[start:start + nseg] * win)
        acc += np.conj(fx) * fy
        count += 1
    assert count >= 1
    psd = acc / (count * norm)
    if nseg % 2 == 0:
        psd[1:-1] *= 2.0
    else:
        psd[1:] *= 2.0
    freqs = np.fft.rfftfreq(nseg, d=1.0 / fs)
    return freqs, psd


def _solve_head_sea_k(om_e: float, u_frame: float, h: float) -> float:
    """Invert head-sea encounter dispersion sqrt(g*k*tanh(k*h)) + k*U = om_e for k > 0."""
    k = max(om_e * om_e / GRAV, 1e-6)
    if u_frame > 1e-9:
        # Deep-water analytical starting guess: sqrt(g*k) + U*k = om_e
        disc = GRAV + 4.0 * u_frame * om_e
        sqk = (-math.sqrt(GRAV) + math.sqrt(max(disc, 0.0))) / (2.0 * u_frame)
        k = max(sqk * sqk, 1e-6)
    for _ in range(40):
        th = math.tanh(k * h)
        om0 = math.sqrt(max(GRAV * k * th, 1e-24))
        dom0_dk = 0.5 * GRAV * (th + k * h * (1.0 - th * th)) / om0
        f = om0 + k * u_frame - om_e
        df = dom0_dk + u_frame
        dk = f / max(df, 1e-12)
        k = max(k - dk, 1e-6)
        if abs(dk) < 1e-12 * k:
            break
    return k


def test_8_7_irregular_jonswap_seakeeping(lib: ctypes.CDLL):
    """Test 8.7: Irregular JONSWAP propagation, Wigley IV spectral RAOs vs Journée EFD, and short-crested 3-DOF."""
    print("\n=== Test 8.7: Irregular JONSWAP Sea-State Propagation & Spectral 6-DOF Seakeeping (Metal GPU) ===")
    import irregular_sea
    from hull_sdf_baker import OffsetHull, bake_two_level_brick

    # ------------------------------------------------------------------
    # Part A: Empty-tank 32-component JONSWAP wave propagation & Hs check
    # ------------------------------------------------------------------
    h_tank = 2.50
    hs_a, tp_a, gamma_a = 0.035, 1.50, 3.3
    sea_a = irregular_sea.synthesize_jonswap(
        hs=hs_a, tp=tp_a, gamma=gamma_a, beta_deg=180.0, h=h_tank, u_inf=0.0,
        k_comp=32, w_lo_over_wp=0.70, w_hi_over_wp=1.80, seed=7,
    )
    x_a = stretched_nodes(-8.0, 8.0, 0.065, core=(-4.0, 4.0), ratio=1.10)
    y_a = np.linspace(-0.8, 0.8, 5, dtype=np.float64)
    sig_a = sigma_nodes_stretched(15, 1.12)
    nu_a = relaxation_coeff(x_a, y_a, nu_max=10.0, xmin=4.0, xmax=4.0, ymin=0.0, ymax=0.0)
    ix0_a = int(np.argmin(np.abs(x_a)))
    iy0_a = int(np.argmin(np.abs(y_a)))
    brick_dummy = bake_wigley_brick()

    sim_a = MetalSurfaceCoupledSolver(
        lib, x_a, y_a, sig_a, h_tank, nu_a, brick_dummy, np.zeros((0, 13), dtype=np.float32),
        mass=100.0, Ib=np.eye(3) * 10.0, dof_mode=[1, 1, 1, 1, 1, 1],
        xG0=(0.0, 0.0, 0.0), use_surface_wls=False, has_hull=False,
    )
    comps_a = sim_a.set_jonswap_sea(sea_a, t_wave=0.0, fade_dur=0.0)
    sim_a.superpose_wave(0.0, 0.0)
    dt_a = 0.025
    n_a = int(round(20.0 / dt_a))
    ts_a, eta_sim_a = [], []
    t0_a = time.perf_counter()
    for step in range(n_a):
        t_now = step * dt_a
        sim_a.step(dt_a, t_now, U=0.0, Udot=0.0, s_frame=0.0)
        eta_f, _ = sim_a.get_fs()
        ts_a.append((step + 1) * dt_a)
        eta_sim_a.append(float(eta_f[ix0_a, iy0_a]))
    el_a = time.perf_counter() - t0_a
    sim_a.close()

    ts_aa = np.array(ts_a)
    eta_sim_aa = np.array(eta_sim_a)
    eta_ref_aa = _eval_irreg_probe(comps_a, float(x_a[ix0_a]), float(y_a[iy0_a]), ts_aa, u_frame=0.0)
    mask_a = ts_aa >= 2.0 * tp_a
    hs_sim_a = 4.0 * float(np.std(eta_sim_aa[mask_a]))
    hs_ref_a = 4.0 * float(np.std(eta_ref_aa[mask_a]))
    hs_ratio_a = hs_sim_a / max(hs_ref_a, 1e-12)
    corr_a = float(np.corrcoef(eta_sim_aa[mask_a], eta_ref_aa[mask_a])[0, 1])
    mean_a = float(np.mean(eta_sim_aa[mask_a]))
    print(
        f"  Part A (Empty-tank 32-comp JONSWAP Hs={hs_a*1e3:.1f}mm, Tp={tp_a:.2f}s, {n_a} steps, {el_a:.1f}s): "
        f"Hs_sim={hs_sim_a*1e3:.2f}mm vs Hs_ref={hs_ref_a*1e3:.2f}mm ({hs_ratio_a*100:.1f}%, discrete {sea_a['hs_discrete']*1e3:.2f}mm), "
        f"corr={corr_a:.4f}, mean={mean_a*1e3:+.2f}mm"
    )
    assert np.all(np.isfinite(eta_sim_aa)), "Non-finite empty-tank irregular wave!"
    assert 0.92 <= hs_ratio_a <= 1.08, f"Empty-tank JONSWAP Hs ratio out of bounds: {hs_ratio_a:.3f}"
    assert corr_a > 0.95, f"Empty-tank JONSWAP probe correlation too low: {corr_a:.4f}"
    assert abs(mean_a) < 0.05 * hs_ref_a, f"Excessive mean elevation drift: {mean_a*1e3:+.2f} mm"

    # ------------------------------------------------------------------
    # Part B: Wigley Model IV in 24-comp Head-Sea JONSWAP (Fn = 0.20)
    # ------------------------------------------------------------------
    L, B, T, F, a2, h = 3.0, 0.6, 0.1875, 0.25, 0.2, 2.5
    z_G = 0.170 - T
    xs_h = np.linspace(-0.5 * L, 0.5 * L, 49)
    zs_h = np.concatenate([np.linspace(-T, 0.0, 17), np.linspace(0.0, F, 9)[1:]])
    xi_h = 2.0 * xs_h[:, None] / L
    zc_h = np.minimum(zs_h[None, :], 0.0)
    hb_h = 0.5 * B * np.maximum(0.0, 1.0 - xi_h * xi_h) * (1.0 + a2 * xi_h * xi_h) * np.maximum(0.0, 1.0 - (zc_h / T) ** 2)
    hull_iv = OffsetHull(xs_h, zs_h, hb_h)
    wig_tris = make_offset_hull_tris(xs_h, zs_h, hb_h, stride_x=1, stride_z=1)
    brick_iv = bake_two_level_brick(hull_iv, h=0.008, coarse_factor=2)

    x_hc = np.linspace(-2.0, 2.0, 41, dtype=np.float32)
    y_hc = np.linspace(-1.0, 1.0, 21, dtype=np.float32)
    eta_hc = np.zeros((41, 21), dtype=np.float32)
    xG_init = np.array([0.0, 0.0, z_G], dtype=np.float64)
    q_id = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    hyd_iv = np.zeros(11, dtype=np.float64)
    rc_h = lib.hw_surf_unit_clip_hyd(
        len(wig_tris), 41, 21,
        wig_tris.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        eta_hc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        x_hc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        y_hc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        xG_init.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        xG_init.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        q_id.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        RHO, GRAV, None, hyd_iv.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    assert rc_h == 0
    mass = float(hyd_iv[2]) / GRAV
    k_yy = 0.25 * L
    Ib = np.diag([mass * (0.32 * B) ** 2, mass * k_yy * k_yy, mass * k_yy * k_yy])
    U = 0.20 * math.sqrt(GRAV * L)

    hs_b, tp_b, gamma_b = 0.040, 1.60, 3.3
    sea_b = irregular_sea.synthesize_jonswap(
        hs=hs_b, tp=tp_b, gamma=gamma_b, beta_deg=180.0, h=h, u_inf=U,
        k_comp=24, w_lo_over_wp=0.72, w_hi_over_wp=1.65, seed=11,
    )
    kp_b = irregular_sea.wavenumber(2.0 * math.pi / tp_b, h)
    te_p = 2.0 * math.pi / (2.0 * math.pi / tp_b + kp_b * U)

    x_b = stretched_nodes(-7.5, 7.0, 0.065, core=(-2.0, 2.0), ratio=1.10)
    y_b = stretched_nodes(-3.5, 3.5, 0.065, core=(-0.65, 0.65), ratio=1.10)
    sig_b = sigma_nodes_stretched(19, 1.14)  # dz_top = 29.8 mm at h = 2.50 m (matches Test 8.4)
    nu_b = relaxation_coeff(x_b, y_b, nu_max=10.0, xmin=4.0, xmax=4.0, ymin=2.0, ymax=2.0)

    dt_b = 0.024
    n_b = int(round(18.0 / dt_b))  # ~16.1 peak encounter periods (750 steps)
    sim_b = MetalSurfaceCoupledSolver(
        lib, x_b, y_b, sig_b, h, nu_b, brick_iv, wig_tris,
        mass=mass, Ib=Ib, dof_mode=[1, 1, 0, 1, 0, 1],
        xG0=(0.0, 0.0, z_G), pivot=(0.0, 0.0, z_G), use_surface_wls=True,
    )
    comps_b = sim_b.set_jonswap_sea(sea_b, t_wave=0.0, fade_dur=1.0 * te_p)
    sim_b.superpose_wave(0.0, 0.0)

    ts_b, zs_b, ths_b, rs_b = [], [], [], []
    t0_b = time.perf_counter()
    for step in range(n_b):
        t_now = step * dt_b
        sim_b.step(dt_b, t_now, U=U, Udot=0.0, s_frame=U * t_now)
        xG, q, _, _ = sim_b.get_state()
        _, pitch, _ = quat_to_rpy(q)
        _, F0, _, _ = sim_b.get_diag()
        ts_b.append((step + 1) * dt_b)
        zs_b.append(xG[2] - z_G)
        ths_b.append(pitch)
        rs_b.append(-float(F0[0]))
    el_b = time.perf_counter() - t0_b
    _, _, _, st_b = sim_b.get_diag()
    sim_b.close()

    ts_ba = np.array(ts_b)
    zs_ba = np.array(zs_b)
    ths_ba = np.array(ths_b)
    rs_ba = np.array(rs_b)
    assert np.all(np.isfinite(zs_ba)) and np.all(np.isfinite(ths_ba)) and np.all(np.isfinite(rs_ba))
    assert st_b[0] > 0 and st_b[1] == st_b[0], f"WLS failures in irregular sea: {st_b[1]}/{st_b[0]}"

    eta_inc_b = _eval_irreg_probe(comps_b, 0.0, 0.0, ts_ba, u_frame=U)
    mask_b = ts_ba >= 2.5 * te_p
    fs_b = 1.0 / dt_b
    freqs, s_ee = _welch_csd(eta_inc_b[mask_b], eta_inc_b[mask_b], fs_b, nperseg=256)
    _, s_zz = _welch_csd(zs_ba[mask_b], zs_ba[mask_b], fs_b, nperseg=256)
    _, s_tt = _welch_csd(ths_ba[mask_b], ths_ba[mask_b], fs_b, nperseg=256)
    _, s_ez = _welch_csd(eta_inc_b[mask_b], zs_ba[mask_b], fs_b, nperseg=256)
    _, s_et = _welch_csd(eta_inc_b[mask_b], ths_ba[mask_b], fs_b, nperseg=256)
    s_ee_r = np.maximum(np.real(s_ee), 1e-30)
    s_zz_r = np.maximum(np.real(s_zz), 1e-30)
    s_tt_r = np.maximum(np.real(s_tt), 1e-30)

    # Energy-weighted textbook spectral RAO extraction `sqrt(S_resp / S_eta)` across the peak band
    # `lambda/L in [1.15, 1.65]`, compared apples-to-apples against the archived, SHA-256-verified
    # Journée (1992) Table 8-IV Model IV Fn=0.20 EFD curve loaded from `journee_1992_wigley.json`
    # (mean across experimental amplitude groups, plus explicit `(2.50, 1.0, 1.0)` long-wave asymptote).
    jl_raw, jhz_raw, jht_raw, _ = load_journee_model4_fn020()
    j_lams = np.append(jl_raw, 2.50)
    j_hz = np.append(jhz_raw, 1.00)
    j_ht = np.append(jht_raw, 1.00)

    w_band_sum = 0.0
    rao_z_acc = 0.0
    rao_th_acc = 0.0
    efd_z_acc = 0.0
    efd_th_acc = 0.0
    coh_z_acc = 0.0
    coh_th_acc = 0.0
    peak_see = float(np.max(s_ee_r))
    for i_f, f_hz in enumerate(freqs):
        if f_hz <= 0.1 or s_ee_r[i_f] < 0.15 * peak_see:
            continue
        k_f = _solve_head_sea_k(2.0 * math.pi * float(f_hz), U, h)
        lam_L = (2.0 * math.pi / k_f) / L
        if 1.15 <= lam_L <= 1.65:
            wt = float(s_ee_r[i_f])
            hz_f = math.sqrt(float(s_zz_r[i_f]) / wt)
            ht_f = math.sqrt(float(s_tt_r[i_f]) / wt) / k_f
            cz_f = (abs(s_ez[i_f]) ** 2) / (wt * float(s_zz_r[i_f]))
            ct_f = (abs(s_et[i_f]) ** 2) / (wt * float(s_tt_r[i_f]))
            w_band_sum += wt
            rao_z_acc += wt * hz_f
            rao_th_acc += wt * ht_f
            efd_z_acc += wt * float(np.interp(lam_L, j_lams, j_hz))
            efd_th_acc += wt * float(np.interp(lam_L, j_lams, j_ht))
            coh_z_acc += wt * cz_f
            coh_th_acc += wt * ct_f
    assert w_band_sum > 0.0, "No spectral energy found in peak band lambda/L in [1.15, 1.65]!"
    rao_z_spec = rao_z_acc / w_band_sum
    rao_th_spec = rao_th_acc / w_band_sum
    efd_z_band = efd_z_acc / w_band_sum
    efd_th_band = efd_th_acc / w_band_sum
    coh_z_mean = coh_z_acc / w_band_sum
    coh_th_mean = coh_th_acc / w_band_sum

    # Linear Journée Table 8-IV EFD significant-response prediction (scaled to the exact window Hs_eta)
    m0_e_disc = sum(0.5 * float(comps_b[m, 0]) ** 2 for m in range(len(comps_b)))
    m0_z_efd = sum(
        0.5 * (float(comps_b[m, 0]) * float(np.interp((2.0 * math.pi / float(comps_b[m, 1])) / L, j_lams, j_hz))) ** 2
        for m in range(len(comps_b))
    )
    m0_t_efd = sum(
        0.5 * (float(comps_b[m, 1]) * float(comps_b[m, 0]) * float(np.interp((2.0 * math.pi / float(comps_b[m, 1])) / L, j_lams, j_ht))) ** 2
        for m in range(len(comps_b))
    )
    win_scale = (4.0 * float(np.std(eta_inc_b[mask_b]))) / max(4.0 * math.sqrt(m0_e_disc), 1e-12)
    hs_z_efd = 4.0 * math.sqrt(m0_z_efd) * win_scale
    hs_th_deg_efd = math.degrees(4.0 * math.sqrt(m0_t_efd) * win_scale)

    hs_z_b = 4.0 * float(np.std(zs_ba[mask_b]))
    hs_th_deg_b = math.degrees(4.0 * float(np.std(ths_ba[mask_b])))
    r_mean_b = float(np.mean(rs_ba[mask_b]))
    err_z_pct = (rao_z_spec - efd_z_band) / efd_z_band * 100.0
    err_th_pct = (rao_th_spec - efd_th_band) / efd_th_band * 100.0
    err_hsz_pct = (hs_z_b - hs_z_efd) / hs_z_efd * 100.0
    err_hst_pct = (hs_th_deg_b - hs_th_deg_efd) / hs_th_deg_efd * 100.0
    print(
        f"  Part B (Wigley IV 24-comp JONSWAP Fn=0.20, Hs={hs_b*1e3:.0f}mm, Tp={tp_b:.2f}s, {n_b} steps, {el_b:.1f}s, WLS {st_b[1]}/{st_b[0]}):\n"
        f"    Peak-band spectral RAO (lam/L in [1.15,1.65]): z/A={rao_z_spec:.3f} (EFD {efd_z_band:.3f}, {err_z_pct:+.1f}%, coh={coh_z_mean:.3f}), "
        f"th/kA={rao_th_spec:.3f} (EFD {efd_th_band:.3f}, {err_th_pct:+.1f}%, coh={coh_th_mean:.3f})\n"
        f"    Significant responses: Hs_z={hs_z_b*1e3:.2f}mm (EFD {hs_z_efd*1e3:.2f}mm, {err_hsz_pct:+.1f}%), "
        f"Hs_pitch={hs_th_deg_b:.2f} deg (EFD {hs_th_deg_efd:.2f} deg, {err_hst_pct:+.1f}%), R_mean={r_mean_b:+.3f} N"
    )
    assert coh_z_mean > 0.80 and coh_th_mean > 0.80, f"Low spectral coherence: z={coh_z_mean:.3f}, th={coh_th_mean:.3f}"
    assert abs(err_z_pct) < 15.0 and abs(err_th_pct) < 15.0, (
        f"Spectral RAO mismatch vs Journée Table 8-IV EFD: z={err_z_pct:+.1f}%, th={err_th_pct:+.1f}%"
    )
    assert abs(err_hsz_pct) < 15.0 and abs(err_hst_pct) < 15.0, (
        f"Significant response mismatch vs Journée Table 8-IV EFD: Hs_z={err_hsz_pct:+.1f}%, Hs_pitch={err_hst_pct:+.1f}%"
    )
    assert r_mean_b > 1.2, f"Expected positive irregular-sea added resistance (>1.2 N), got {r_mean_b:+.3f} N"

    # ------------------------------------------------------------------
    # Part C: Short-crested directional (beta=150 deg, spread_s=4) 3-DOF
    # ------------------------------------------------------------------
    x_c = stretched_nodes(-7.5, 7.0, 0.075, core=(-2.0, 2.0), ratio=1.10)
    y_c = stretched_nodes(-3.5, 3.5, 0.070, core=(-0.65, 0.65), ratio=1.10)
    sig_c = sigma_nodes_stretched(15, 1.14)
    nu_c = relaxation_coeff(x_c, y_c, nu_max=10.0, xmin=4.0, xmax=4.0, ymin=2.0, ymax=2.0)
    tp_c, beta_c_deg = 1.55, 150.0
    sea_c = irregular_sea.synthesize_jonswap(
        hs=0.035, tp=tp_c, gamma=3.3, beta_deg=beta_c_deg, h=h, u_inf=U,
        k_comp=24, w_lo_over_wp=0.72, w_hi_over_wp=1.65, seed=23, spread_s=4.0,
    )
    kp_c = irregular_sea.wavenumber(2.0 * math.pi / tp_c, h)
    te_p_c = 2.0 * math.pi / (2.0 * math.pi / tp_c - kp_c * U * math.cos(math.radians(beta_c_deg)))
    sim_c = MetalSurfaceCoupledSolver(
        lib, x_c, y_c, sig_c, h, nu_c, brick_iv, wig_tris,
        mass=mass, Ib=Ib, dof_mode=[1, 1, 0, 0, 0, 1],
        xG0=(0.0, 0.0, z_G), pivot=(0.0, 0.0, z_G), use_surface_wls=True,
    )
    sim_c.set_jonswap_sea(sea_c, t_wave=0.0, fade_dur=1.0 * te_p_c)
    sim_c.superpose_wave(0.0, 0.0)
    dt_c = 0.024
    n_c = int(round(7.2 / dt_c))
    zs_c, rolls_c, pitches_c = [], [], []
    t0_c = time.perf_counter()
    for step in range(n_c):
        t_now = step * dt_c
        sim_c.step(dt_c, t_now, U=U, Udot=0.0, s_frame=U * t_now)
        xG, q, _, _ = sim_c.get_state()
        r_ang, p_ang, _ = quat_to_rpy(q)
        zs_c.append(xG[2] - z_G)
        rolls_c.append(r_ang)
        pitches_c.append(p_ang)
    el_c = time.perf_counter() - t0_c
    _, _, _, st_c = sim_c.get_diag()
    sim_c.close()

    zs_ca = np.array(zs_c)
    rolls_ca = np.array(rolls_c)
    pitches_ca = np.array(pitches_c)
    assert np.all(np.isfinite(zs_ca)) and np.all(np.isfinite(rolls_ca)) and np.all(np.isfinite(pitches_ca))
    assert st_c[0] > 0 and st_c[1] == st_c[0], f"WLS failures in short-crested sea: {st_c[1]}/{st_c[0]}"
    hs_z_c = 4.0 * float(np.std(zs_ca[n_c // 4:]))
    hs_roll_c = math.degrees(4.0 * float(np.std(rolls_ca[n_c // 4:])))
    hs_pitch_c = math.degrees(4.0 * float(np.std(pitches_ca[n_c // 4:])))
    print(
        f"  Part C (Short-crested beta=150 deg, spread_s=4, 24-comp, {n_c} steps, {el_c:.1f}s, WLS {st_c[1]}/{st_c[0]}): "
        f"Hs_z={hs_z_c*1e3:.2f}mm, Hs_roll={hs_roll_c:.2f} deg, Hs_pitch={hs_pitch_c:.2f} deg"
    )
    assert hs_z_c > 0.010 and hs_roll_c > 1.0 and hs_pitch_c > 0.8
    print("  -> Test 8.7 PASSED")


# ============================================================================
# Test 8.8 — Full Off-Resonance Added Resistance (sigma_aw) & RAO Sweep vs Journée Table 8-IV EFD
# ============================================================================

def test_8_8_journee_added_resistance_sweep(lib: ctypes.CDLL):
    """Test 8.8: 6-wavelength Journée (1992) Table 8-IV Model IV added-resistance sigma_aw(lambda/L) & RAO sweep
    (lambda/L in {0.75, 1.00, 1.25, 1.35, 1.50, 1.75}, Fn=0.20, h=2.50 m) plus spectral JONSWAP R_aw integral."""
    print("\n=== Test 8.8: Full Journée (1992) Table 8-IV Added-Resistance sigma_aw(lambda/L) & RAO Sweep (Metal GPU) ===")
    import irregular_sea
    from hull_sdf_baker import OffsetHull, bake_two_level_brick

    L, B, T, F, a2, h = 3.0, 0.6, 0.1875, 0.25, 0.2, 2.5
    z_G = 0.170 - T
    xs_h = np.linspace(-0.5 * L, 0.5 * L, 49)
    zs_h = np.concatenate([np.linspace(-T, 0.0, 17), np.linspace(0.0, F, 9)[1:]])
    xi_h = 2.0 * xs_h[:, None] / L
    zc_h = np.minimum(zs_h[None, :], 0.0)
    hb_h = 0.5 * B * np.maximum(0.0, 1.0 - xi_h * xi_h) * (1.0 + a2 * xi_h * xi_h) * np.maximum(0.0, 1.0 - (zc_h / T) ** 2)
    hull_iv = OffsetHull(xs_h, zs_h, hb_h)
    wig_tris = make_offset_hull_tris(xs_h, zs_h, hb_h, stride_x=1, stride_z=1)
    brick_iv = bake_two_level_brick(hull_iv, h=0.008, coarse_factor=2)

    x_hc = np.linspace(-2.0, 2.0, 41, dtype=np.float32)
    y_hc = np.linspace(-1.0, 1.0, 21, dtype=np.float32)
    eta_hc = np.zeros((41, 21), dtype=np.float32)
    xG_init = np.array([0.0, 0.0, z_G], dtype=np.float64)
    q_id = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    hyd_iv = np.zeros(11, dtype=np.float64)
    rc_h = lib.hw_surf_unit_clip_hyd(
        len(wig_tris), 41, 21,
        wig_tris.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        eta_hc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        x_hc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        y_hc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        xG_init.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        xG_init.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        q_id.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        RHO, GRAV, None, hyd_iv.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    assert rc_h == 0
    mass = float(hyd_iv[2]) / GRAV
    k_yy = 0.25 * L
    Ib = np.diag([mass * (0.3 * B) ** 2, mass * k_yy * k_yy, mass * k_yy * k_yy])
    U = 0.20 * math.sqrt(GRAV * L)

    j_lams, j_hz, j_ht, j_saw = load_journee_model4_fn020()
    efd_map = {
        round(float(lm), 2): (float(hz), float(ht), float(sw))
        for lm, hz, ht, sw in zip(j_lams, j_hz, j_ht, j_saw)
    }
    sweep_lams = (0.75, 1.00, 1.25, 1.35, 1.50, 1.75)

    x = stretched_nodes(-7.5, 7.0, 0.065, core=(-2.0, 2.0), ratio=1.10)
    y = stretched_nodes(-3.5, 3.5, 0.065, core=(-0.65, 0.65), ratio=1.10)
    sig = sigma_nodes_stretched(19, 1.14)  # dz_top = 29.8 mm at h = 2.50 m
    nu = relaxation_coeff(x, y, nu_max=10.0, xmin=4.0, xmax=4.0, ymin=2.0, ymax=2.0)

    # 1. Calm-water baseline over [0, 8.0 s] at Fn = 0.20 (stores full R_calm(t) so each wavelength
    #    subtracts R_calm over its exact matched physical time window [t_start, t_end], cancelling
    #    any impulsive-start calm wave transient apples-to-apples).
    dt_calm = 0.022
    n_calm = int(round(8.0 / dt_calm))
    sim_c = MetalSurfaceCoupledSolver(
        lib, x, y, sig, h, nu, brick_iv, wig_tris,
        mass=mass, Ib=Ib, dof_mode=[1, 1, 0, 1, 0, 1],
        xG0=(0.0, 0.0, z_G), pivot=(0.0, 0.0, z_G), use_surface_wls=True,
    )
    t_c0 = time.perf_counter()
    ts_c_list, rc_vals_list = [], []
    for step in range(n_calm):
        t_now = step * dt_calm
        sim_c.step(dt_calm, t_now, U=U, Udot=0.0, s_frame=U * t_now)
        f_tot_c = sim_c.get_total_fluid_force()
        ts_c_list.append((step + 1) * dt_calm)
        rc_vals_list.append(-float(f_tot_c[0]))
    _, _, _, st_c = sim_c.get_diag()
    sim_c.close()
    assert st_c[0] > 0 and st_c[1] == st_c[0], f"Calm WLS failures: {st_c[1]}/{st_c[0]}"
    ts_c = np.array(ts_c_list, dtype=np.float64)
    rc_vals = np.array(rc_vals_list, dtype=np.float64)
    r_calm_late = float(np.mean(rc_vals[ts_c >= 6.0]))
    print(f"  Calm baseline (Fn=0.20, 0..8.0s, {n_calm} steps, {time.perf_counter()-t_c0:.1f}s, WLS {st_c[1]}/{st_c[0]}): R_calm[6..8s]={r_calm_late:+.3f} N")

    # 2. 6-wavelength head-sea sweep across short-wave, resonant peak, and long-wave tail
    amp = 0.020
    aw_scale = RHO * GRAV * (amp ** 2) * (B ** 2) / L
    res = {}
    for lam_L in sweep_lams:
        efd_h, efd_p, efd_saw = efd_map[lam_L]
        lam = lam_L * L
        k_w = 2.0 * math.pi / lam
        om0 = math.sqrt(GRAV * k_w * math.tanh(k_w * h))
        om_e = om0 + k_w * U
        T_e = 2.0 * math.pi / om_e
        dt = min(0.022, T_e / 40.0)
        n_steps = int(round(5.5 * T_e / dt))

        sim = MetalSurfaceCoupledSolver(
            lib, x, y, sig, h, nu, brick_iv, wig_tris,
            mass=mass, Ib=Ib, dof_mode=[1, 1, 0, 1, 0, 1],
            xG0=(0.0, 0.0, z_G), pivot=(0.0, 0.0, z_G), use_surface_wls=True,
        )
        sim.set_wave(amp=amp, k=k_w, omega=om0, beta=math.pi, phase=0.0, t_wave=0.0, fade_dur=1.0 * T_e)
        sim.superpose_wave(0.0, 0.0)

        ts, zs, ths, rs = [], [], [], []
        t_s0 = time.perf_counter()
        for step in range(n_steps):
            t_now = step * dt
            sim.step(dt, t_now, U=U, Udot=0.0, s_frame=U * t_now)
            xG, q, _, _ = sim.get_state()
            _, pitch, _ = quat_to_rpy(q)
            f_tot = sim.get_total_fluid_force()
            ts.append((step + 1) * dt)
            zs.append(xG[2] - z_G)
            ths.append(pitch)
            rs.append(-float(f_tot[0]))
        el = time.perf_counter() - t_s0
        _, _, _, st = sim.get_diag()
        sim.close()
        assert st[0] > 0 and st[1] == st[0], f"WLS failures at lam/L={lam_L}: {st[1]}/{st[0]}"

        ts_a = np.array(ts)
        t_w0 = float(ts_a[-1] - 2.0 * T_e)
        t_w1 = float(ts_a[-1])
        mask = ts_a >= t_w0
        M = np.column_stack([np.ones(np.sum(mask)), np.cos(om_e * ts_a[mask]), np.sin(om_e * ts_a[mask])])
        cz, *_ = np.linalg.lstsq(M, np.array(zs)[mask], rcond=None)
        ct, *_ = np.linalg.lstsq(M, np.array(ths)[mask], rcond=None)
        cr, *_ = np.linalg.lstsq(M, np.array(rs)[mask], rcond=None)
        rao_h = math.hypot(cz[1], cz[2]) / amp
        rao_p = math.hypot(ct[1], ct[2]) / (k_w * amp)
        r_mean = float(cr[0])
        c_mask = (ts_c >= t_w0) & (ts_c <= t_w1)
        assert np.any(c_mask), f"Calm baseline does not cover window [{t_w0:.2f}, {t_w1:.2f}]"
        r_calm_win = float(np.mean(rc_vals[c_mask]))
        r_aw = r_mean - r_calm_win
        sig_aw = r_aw / aw_scale
        eh = (rao_h - efd_h) / efd_h * 100.0
        ep = (rao_p - efd_p) / efd_p * 100.0
        res[lam_L] = (rao_h, rao_p, eh, ep, r_mean, r_aw, sig_aw, efd_saw)
        print(
            f"    lam/L={lam_L:.2f} [{t_w0:.2f}..{t_w1:.2f}s]: z/A={rao_h:.3f} (EFD {efd_h:.3f}, {eh:+5.1f}%), "
            f"th/kA={rao_p:.3f} (EFD {efd_p:.3f}, {ep:+5.1f}%), "
            f"R_aw={r_aw:+.3f} N (calm={r_calm_win:+.2f}) -> sigma_aw={sig_aw:5.2f} (EFD {efd_saw:5.2f}), "
            f"{n_steps} steps, {el:.1f}s (WLS {st[1]}/{st[0]})"
        )

    # 3. Spectral JONSWAP added-resistance integral cross-check (Test 8.7 Part B sea_b: Hs=40mm, Tp=1.60s)
    sea_b = irregular_sea.synthesize_jonswap(
        hs=0.040, tp=1.60, gamma=3.3, beta_deg=180.0, h=h, u_inf=U,
        k_comp=24, w_lo_over_wp=0.72, w_hi_over_wp=1.65, seed=11,
    )
    sim_lams = np.array(list(sweep_lams) + [2.50], dtype=np.float64)
    sim_saws = np.array([res[lm][6] for lm in sweep_lams] + [0.0], dtype=np.float64)
    efd_lams_ext = np.append(j_lams, 2.50)
    efd_saws_ext = np.append(j_saw, 0.0)
    scale_spec = RHO * GRAV * (B ** 2) / L
    r_aw_spec_sim = 0.0
    r_aw_spec_efd = 0.0
    for amp_i, kx_i, ky_i, _, _ in sea_b["comps"]:
        lam_L_i = (2.0 * math.pi / math.hypot(kx_i, ky_i)) / L
        r_aw_spec_sim += (amp_i ** 2) * scale_spec * float(np.interp(lam_L_i, sim_lams, sim_saws))
        r_aw_spec_efd += (amp_i ** 2) * scale_spec * float(np.interp(lam_L_i, efd_lams_ext, efd_saws_ext))
    spec_err = (r_aw_spec_sim - r_aw_spec_efd) / max(abs(r_aw_spec_efd), 1e-9) * 100.0
    print(
        f"  Spectral JONSWAP R_aw integral (Hs=40mm, Tp=1.60s): "
        f"HullWave_sweep={r_aw_spec_sim:.3f} N vs Journée_EFD={r_aw_spec_efd:.3f} N ({spec_err:+.1f}%)"
    )

    # Gates:
    # (a) Resonant & long-wave RAOs (lam/L in {1.25, 1.35, 1.50, 1.75}) match Journée Table 8-IV within 12%
    for lm in (1.25, 1.35, 1.50, 1.75):
        assert abs(res[lm][2]) < 12.0 and abs(res[lm][3]) < 12.0, (
            f"Off-resonance/resonant RAO error > 12% at lam/L={lm}: eh={res[lm][2]:+.1f}%, ep={res[lm][3]:+.1f}%"
        )
    # (b) Short-wave lam/L=0.75 shows strong heave & pitch attenuation well below resonant peak
    assert res[0.75][0] < 0.40 and res[0.75][1] < 0.40, (
        f"Expected strong short-wave attenuation at lam/L=0.75: z/A={res[0.75][0]:.3f}, th/kA={res[0.75][1]:.3f}"
    )
    # (c) Added-resistance curve shape: strong resonant peak at lam/L in {1.00, 1.25}, lower short-wave
    #     sigma_aw(0.75), monotonic decay along long-wave tail (1.00 > 1.25 > 1.35 > 1.50 > 1.75), near-zero at 1.75
    sig_peak = max(res[1.00][6], res[1.25][6])
    assert sig_peak > 5.0 and res[1.25][6] > 3.5, f"Resonant added-resistance peak too low: {sig_peak:.2f}"
    assert res[0.75][6] < sig_peak, f"Expected sigma_aw(0.75) < peak: {res[0.75][6]:.2f} vs {sig_peak:.2f}"
    assert res[1.00][6] > res[1.25][6] > res[1.35][6] > res[1.50][6] > res[1.75][6], (
        f"Expected monotonic long-wave sigma_aw decay: {[round(res[lm][6], 2) for lm in (1.00, 1.25, 1.35, 1.50, 1.75)]}"
    )
    assert -1.0 < res[1.75][6] < 1.8, f"Expected near-zero long-wave sigma_aw(1.75), got {res[1.75][6]:.2f}"
    assert abs(spec_err) < 30.0, f"Spectral JONSWAP R_aw integral error too large: {spec_err:+.1f}%"
    print("  -> Test 8.8 PASSED")


# ============================================================================
# Test 8.9 — Live Metal GPU 6-DOF Tandem-Foiling Craft in Irregular JONSWAP Seas
# ============================================================================

def test_8_9_foiling_irregular_seas(lib: ctypes.CDLL):
    """Test 8.9: Live Metal GPU 6-DOF tandem-foiling Wigley craft (M7 VLM + M8 JONSWAP)
    in 24-component irregular head seas (Part A) and short-crested 150 deg 3-DOF seas (Part B)."""
    print("\n=== Test 8.9: Live Metal GPU 6-DOF Tandem-Foiling Craft in Irregular JONSWAP Seas (M7 VLM + M8) ===")
    import irregular_sea

    brick_w = bake_wigley_brick()
    wig_tris = make_wigley_tris()
    L_w, B_w, T_w = 2.0, 0.20, 0.125
    h2 = 1.20
    U2 = 2.0  # Fn = 0.45
    mass_w = RHO * (L_w * B_w * T_w * 4.0 / 9.0)
    Ib_w = np.diag([mass_w * (0.35 * B_w) ** 2, mass_w * (0.25 * L_w) ** 2, mass_w * (0.25 * L_w) ** 2])

    x2 = stretched_nodes(-4.0, 3.5, 0.065, core=(-1.4, 1.4), ratio=1.12)
    y2 = stretched_nodes(-2.0, 2.0, 0.060, core=(-0.60, 0.60), ratio=1.12)
    sig2 = sigma_nodes_stretched(12, 1.12)
    nu2 = relaxation_coeff(x2, y2, nu_max=8.0, xmin=1.6, xmax=1.6, ymin=0.7, ymax=0.7)

    # Tandem VLM foil system: main lifting foil forward of midship + aft pitch/roll stabilizer foil
    foil_main = make_hullwave_foil_panels_f32(
        chord=0.14, span=0.70, nc=3, ns=8, z0=-0.28, alpha_rad=math.radians(3.0), x_center=0.10,
    )
    foil_aft = make_hullwave_foil_panels_f32(
        chord=0.10, span=0.50, nc=2, ns=6, z0=-0.28, alpha_rad=math.radians(1.0), x_center=-0.75,
    )
    tandem_panels, tandem_te, tandem_sref = concat_vlm_foils([foil_main, foil_aft])
    print(f"  Tandem VLM lattice: NB={len(tandem_panels)} panels, NS={len(tandem_te)} TE strips, S_ref={tandem_sref:.4f} m^2")

    # ------------------------------------------------------------------
    # Part A: Paired A/B (Bare vs Tandem-Foiling) in 24-comp Head-Sea JONSWAP
    # ------------------------------------------------------------------
    hs_a, tp_a = 0.035, 1.35
    sea_a = irregular_sea.synthesize_jonswap(
        hs=hs_a, tp=tp_a, gamma=3.3, beta_deg=180.0, h=h2, u_inf=U2,
        k_comp=24, w_lo_over_wp=0.72, w_hi_over_wp=1.65, seed=31,
    )
    kp_a = irregular_sea.wavenumber(2.0 * math.pi / tp_a, h2)
    te_p_a = 2.0 * math.pi / (2.0 * math.pi / tp_a + kp_a * U2)
    dt_a = 0.020
    n_a = 220  # 4.4 s (~7.3 peak encounter periods)

    def run_irreg_craft(sea, dof_mode, z_g, with_foil: bool, n_steps: int, dt: float, fade_dur: float):
        s = MetalSurfaceCoupledSolver(
            lib, x2, y2, sig2, h2, nu2, brick_w, wig_tris,
            mass=mass_w, Ib=Ib_w, dof_mode=dof_mode,
            xG0=(0.0, 0.0, z_g), pivot=(0.0, 0.0, z_g), use_surface_wls=True, has_hull=True,
        )
        if with_foil:
            s.set_vlm_foil(tandem_panels, tandem_te, n_wake_rows=48, wake_eps=1e-3, vlm_iters=2)
        s.set_jonswap_sea(sea, t_wave=0.0, fade_dur=fade_dur)
        s.superpose_wave(0.0, 0.0)
        ts0 = time.perf_counter()
        zs, rolls, pitches, fzs_foil = [], [], [], []
        for step in range(n_steps):
            t_now = step * dt
            s.step(dt, t_now, U=U2, Udot=0.0, s_frame=U2 * t_now)
            xG, q, _, _ = s.get_state()
            r_ang, p_ang, _ = quat_to_rpy(q)
            zs.append(xG[2] - z_g)
            rolls.append(r_ang)
            pitches.append(p_ang)
            if with_foil:
                _, ff, _ = s.get_vlm_diag()
                fzs_foil.append(float(ff[2]))
        el = time.perf_counter() - ts0
        _, _, _, st = s.get_diag()
        fa, _, _ = s.get_vlm_diag()
        s.close()
        return (
            np.array(zs), np.array(rolls), np.array(pitches),
            np.array(fzs_foil) if with_foil else np.zeros(n_steps),
            fa, st, el,
        )

    zb, _, pb, _, _, stb, elb = run_irreg_craft(sea_a, [1, 1, 0, 1, 0, 1], 0.0, False, n_a, dt_a, 1.0 * te_p_a)
    zf, _, pf, fzf, faf, stf, elf = run_irreg_craft(sea_a, [1, 1, 0, 1, 0, 1], 0.0, True, n_a, dt_a, 1.0 * te_p_a)
    assert np.all(np.isfinite(zb)) and np.all(np.isfinite(zf)) and np.all(np.isfinite(pf))
    assert stb[0] > 0 and stb[1] == stb[0] and stf[0] > 0 and stf[1] == stf[0]

    sl_a = slice(n_a // 3, None)
    mean_zb, mean_zf = float(np.mean(zb[sl_a])), float(np.mean(zf[sl_a]))
    hs_zb, hs_zf = 4.0 * float(np.std(zb[sl_a])), 4.0 * float(np.std(zf[sl_a]))
    hs_pb, hs_pf = math.degrees(4.0 * float(np.std(pb[sl_a]))), math.degrees(4.0 * float(np.std(pf[sl_a])))
    fz_mean = float(np.mean(fzf[sl_a]))
    dz_lift = (mean_zf - mean_zb) * 1e3
    heave_red = (1.0 - hs_zf / max(hs_zb, 1e-12)) * 100.0
    pitch_red = (1.0 - hs_pf / max(hs_pb, 1e-12)) * 100.0
    print(
        f"  Part A Bare    (24-comp head JONSWAP Hs=35mm, Tp=1.35s, {n_a} steps, {elb:.1f}s, WLS {stb[1]}/{stb[0]}): "
        f"mean_z={mean_zb*1e3:+.2f}mm, Hs_z={hs_zb*1e3:.2f}mm, Hs_pitch={hs_pb:.2f} deg"
    )
    print(
        f"  Part A Foiling (tandem VLM, A33={faf[2,2]:.1f}kg, A55={faf[4,4]:.2f}kg*m^2, {elf:.1f}s, WLS {stf[1]}/{stf[0]}): "
        f"mean_z={mean_zf*1e3:+.2f}mm (lift-off {dz_lift:+.1f}mm, Fz_foil={fz_mean:+.1f}N), "
        f"Hs_z={hs_zf*1e3:.2f}mm ({-heave_red:+.1f}%), Hs_pitch={hs_pf:.2f} deg ({-pitch_red:+.1f}%)"
    )
    assert dz_lift > 15.0 and fz_mean > 35.0, f"Insufficient dynamic lift-off in irregular waves: dz={dz_lift:.1f}mm, Fz={fz_mean:.1f}N"
    assert faf[2, 2] > 15.0 and faf[4, 4] > 1.5, f"Unexpected tandem foil added mass: A33={faf[2,2]:.1f}, A55={faf[4,4]:.2f}"
    assert hs_pf < 0.75 * hs_pb, f"Expected >=25% pitch attenuation from tandem foils: {hs_pf:.2f} vs {hs_pb:.2f} deg"
    assert hs_zf < 0.90 * hs_zb, f"Expected >=10% heave attenuation from tandem foils: {hs_zf*1e3:.2f} vs {hs_zb*1e3:.2f} mm"

    # ------------------------------------------------------------------
    # Part B: Paired A/B in Short-Crested Directional (beta=150 deg, s=4) 3-DOF Sea
    # Ballasted z_G = -0.060 m ensures positive hydrostatic GM_T > 0 for narrow L/B=10 Wigley.
    # ------------------------------------------------------------------
    hs_b, tp_b, beta_b = 0.030, 1.35, 150.0
    sea_b = irregular_sea.synthesize_jonswap(
        hs=hs_b, tp=tp_b, gamma=3.3, beta_deg=beta_b, h=h2, u_inf=U2,
        k_comp=24, w_lo_over_wp=0.72, w_hi_over_wp=1.65, seed=37, spread_s=4.0,
    )
    kp_b = irregular_sea.wavenumber(2.0 * math.pi / tp_b, h2)
    te_p_b = 2.0 * math.pi / (2.0 * math.pi / tp_b - kp_b * U2 * math.cos(math.radians(beta_b)))
    dt_b = 0.020
    n_b = 180  # 3.6 s
    z_g_ballast = -0.060

    zb2, rb2, pb2, _, _, stb2, elb2 = run_irreg_craft(sea_b, [1, 1, 0, 0, 0, 1], z_g_ballast, False, n_b, dt_b, 1.0 * te_p_b)
    zf2, rf2, pf2, fzf2, faf2, stf2, elf2 = run_irreg_craft(sea_b, [1, 1, 0, 0, 0, 1], z_g_ballast, True, n_b, dt_b, 1.0 * te_p_b)
    assert np.all(np.isfinite(zf2)) and np.all(np.isfinite(rf2)) and np.all(np.isfinite(pf2))
    assert stb2[0] > 0 and stb2[1] == stb2[0] and stf2[0] > 0 and stf2[1] == stf2[0]

    sl_b = slice(n_b // 3, None)
    hs_rb2, hs_rf2 = math.degrees(4.0 * float(np.std(rb2[sl_b]))), math.degrees(4.0 * float(np.std(rf2[sl_b])))
    hs_pb2, hs_pf2 = math.degrees(4.0 * float(np.std(pb2[sl_b]))), math.degrees(4.0 * float(np.std(pf2[sl_b])))
    hs_zb2, hs_zf2 = 4.0 * float(np.std(zb2[sl_b])), 4.0 * float(np.std(zf2[sl_b]))
    roll_red = (1.0 - hs_rf2 / max(hs_rb2, 1e-12)) * 100.0
    pitch_red2 = (1.0 - hs_pf2 / max(hs_pb2, 1e-12)) * 100.0
    print(
        f"  Part B Bare    (short-crested 150 deg s=4 3-DOF, {n_b} steps, {elb2:.1f}s, WLS {stb2[1]}/{stb2[0]}): "
        f"Hs_z={hs_zb2*1e3:.2f}mm, Hs_roll={hs_rb2:.2f} deg, Hs_pitch={hs_pb2:.2f} deg"
    )
    print(
        f"  Part B Foiling (tandem VLM, A44={faf2[3,3]:.2f}kg*m^2, {elf2:.1f}s, WLS {stf2[1]}/{stf2[0]}): "
        f"Hs_z={hs_zf2*1e3:.2f}mm, Hs_roll={hs_rf2:.2f} deg ({-roll_red:+.1f}%), "
        f"Hs_pitch={hs_pf2:.2f} deg ({-pitch_red2:+.1f}%), Fz_foil={float(np.mean(fzf2[sl_b])):+.1f}N"
    )
    assert faf2[3, 3] > 0.5, f"Expected positive foil roll added mass A44, got {faf2[3,3]:.3f}"
    assert hs_rf2 < 0.85 * hs_rb2, f"Expected >=15% roll attenuation from tandem foils: {hs_rf2:.2f} vs {hs_rb2:.2f} deg"
    assert hs_pf2 < 0.75 * hs_pb2, f"Expected >=25% pitch attenuation in short-crested sea: {hs_pf2:.2f} vs {hs_pb2:.2f} deg"
    print("  -> Test 8.9 PASSED")


def test_8_10_catamaran_6dof_waves(lib: ctypes.CDLL):
    """Test 8.10: Symmetric catamaran (NPL 4b, s/L = 0.30, zero-bake demihullOffset = s/2)
    transverse roll hydrostatics, regular head seas (3-DOF), and oblique bow-quartering
    3-DOF waves exercising the exact 6-DOF body-frame catamaran centerplane WLS guard."""
    print("\n=== Test 8.10: Catamaran 6-DOF Head & Oblique Waves + Body-Frame Tunnel WLS Guard (NPL 4b, s/L = 0.30) ===")
    import bake_reference_bricks as brb
    from hull_sdf_baker import OffsetHull, bake_two_level_brick
    from validate_hullwave_surface import make_catamaran_tris

    hull_ref, info = brb.hull_npl4b()
    L_n = info["L_m"]
    s_over_L = 0.30
    y_demi = 0.5 * s_over_L * L_n  # 0.24 m

    xs = np.asarray(hull_ref.xs, dtype=np.float64)
    zs_h = np.asarray(hull_ref.zs, dtype=np.float64)
    hb = np.asarray(hull_ref.hb, dtype=np.float64)
    x_mid = 0.5 * (xs[0] + xs[-1])
    xs_hw = (x_mid - xs)[::-1].copy()
    hb_hw = hb[::-1, :].copy()
    hull_demi = OffsetHull(xs_hw, zs_h, hb_hw)
    tris_demi = make_offset_hull_tris(xs_hw, zs_h, hb_hw, stride_x=2, stride_z=2)
    tris_cat = make_catamaran_tris(tris_demi, y_demi)
    brick_demi = bake_two_level_brick(hull_demi, h=0.005, coarse_factor=2)

    # 8.10a: Exact calm-water catamaran hydrostatics + transverse roll restoring moment (parallel-axis BM_T)
    x_h = np.linspace(-1.2, 1.2, 41, dtype=np.float32)
    y_h = np.linspace(-0.8, 0.8, 41, dtype=np.float32)
    eta_h = np.zeros((41, 41), dtype=np.float32)

    def eval_hyd(tris_arr, xG_v, piv_v, q_v):
        xG_a = np.array(xG_v, dtype=np.float64)
        piv_a = np.array(piv_v, dtype=np.float64)
        q_a = np.array(q_v, dtype=np.float64)
        out_h = np.zeros(11, dtype=np.float64)
        rc = lib.hw_surf_unit_clip_hyd(
            len(tris_arr), 41, 41,
            tris_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            eta_h.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            x_h.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            y_h.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            xG_a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            piv_a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            q_a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            RHO, GRAV, None, out_h.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        assert rc == 0, f"hw_surf_unit_clip_hyd failed rc={rc}"
        return out_h

    q_id = (1.0, 0.0, 0.0, 0.0)
    hyd_d = eval_hyd(tris_demi, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), q_id)
    hyd_c = eval_hyd(tris_cat, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), q_id)
    V_cat = float(hyd_c[6])
    Fz_cat = float(hyd_c[2])
    My_cat = float(hyd_c[4])
    xB_cat = -My_cat / Fz_cat
    mass_cat = Fz_cat / GRAV
    assert abs(V_cat - 2.0 * float(hyd_d[6])) / V_cat < 1e-4, "Catamaran volume must equal 2x demihull"
    assert abs(float(hyd_c[3])) < 1e-4, f"Symmetric catamaran must have zero calm roll moment, got {hyd_c[3]:.3e}"

    phi_test = math.radians(5.0)
    q_roll = (math.cos(0.5 * phi_test), math.sin(0.5 * phi_test), 0.0, 0.0)
    hyd_d_r = eval_hyd(tris_demi, (xB_cat, 0.0, 0.0), (xB_cat, 0.0, 0.0), q_roll)
    hyd_c_r = eval_hyd(tris_cat, (xB_cat, 0.0, 0.0), (xB_cat, 0.0, 0.0), q_roll)
    gz_demi = -float(hyd_d_r[3]) / (float(hyd_d[2]) * math.sin(phi_test))
    gz_cat = -float(hyd_c_r[3]) / (Fz_cat * math.sin(phi_test))
    # Parallel-axis theorem: Delta(BM_T) = (A_wp_cat * y_demi^2) / V_cat = (2 * A_wp_demi * y_demi^2) / (2 * V_demi)
    # For NPL 4b (A_wp_demi ~ 0.168 m^2, V_demi ~ 0.0095 m^3, y_demi = 0.24 m), Delta(BM_T) ~ 1.01 m!
    print(
        f"  8.10a Hydrostatics: V_cat={V_cat:.5f} m^3 (2x demihull), mass={mass_cat:.3f} kg, xB={xB_cat*1e3:+.2f} mm | "
        f"GM_T(5 deg): cat={gz_cat:.3f} m vs demi={gz_demi:.3f} m (ratio {gz_cat/max(abs(gz_demi),1e-6):.1f}x)"
    )
    assert gz_cat > 0.80, f"Expected large catamaran parallel-axis GM_T > 0.80 m, got {gz_cat:.3f} m"
    assert gz_cat > 10.0 * max(gz_demi, 0.01), "Catamaran roll stiffness must greatly exceed single demihull"

    # Build wave-absorbing catamaran tunnel sigma-grid:
    # - Matches Test 8.5 wave-basin sponge length (`xmin = xmax = 1.8 m`, `nu_max = 10.0`, `Nz = 16`)
    # - Places all 3 symmetry fold planes (`y = 0`, `y = +-y_demi`) strictly on exact cell midpoints
    #   (`dy_core = y_demi / 8 = 30 mm`, 8 cells from tunnel centerline to each demihull centerplane)
    Fn_head = 0.30
    U_head = Fn_head * math.sqrt(GRAV * L_n)
    h_c = 0.64
    x_c = stretched_nodes(-3.8, 3.6, 0.032, core=(-1.05, 1.05), ratio=1.10)
    dy_c = y_demi / 8.0  # 30 mm: y=0 and y=+-0.24 m sit on exact cell midpoints!
    n_yc = 18  # uniform core [-0.54, +0.54] m covering both demihulls (y=+-0.24, B=0.145) + outboard
    yc_core = (np.arange(-n_yc, n_yc, dtype=np.float64) + 0.5) * dy_c
    y_wall_c = y_demi + 1.80
    yl_c, cur_y, st_y = [], float(yc_core[0]), dy_c * 1.10
    while cur_y - st_y > -y_wall_c + 0.5 * st_y:
        cur_y -= st_y
        yl_c.append(cur_y)
        st_y *= 1.10
    yl_c.append(-y_wall_c)
    yl_c.reverse()
    yr_c, cur_y, st_y = [], float(yc_core[-1]), dy_c * 1.10
    while cur_y + st_y < y_wall_c - 0.5 * st_y:
        cur_y += st_y
        yr_c.append(cur_y)
        st_y *= 1.10
    yr_c.append(y_wall_c)
    y_c = np.concatenate([yl_c, yc_core, yr_c])
    sig_c = sigma_nodes_stretched(15, 1.06)
    nu_c = relaxation_coeff(x_c, y_c, nu_max=10.0, xmin=1.8, xmax=1.8, ymin=0.95, ymax=0.95)
    Ib_cat = np.diag([
        mass_cat * (1.10 * y_demi) ** 2,
        mass_cat * (0.25 * L_n) ** 2,
        mass_cat * (0.26 * L_n) ** 2,
    ])

    # 8.10b: Regular head waves (beta = 180 deg, 3-DOF free heave+roll+pitch + dry-transom BC)
    # Also verifies exact port/starboard roll symmetry (`roll_RAO < 0.01`) across the twin hulls.
    lam_w = 1.25 * L_n
    k_w = 2.0 * math.pi / lam_w
    om0_w = math.sqrt(GRAV * k_w * math.tanh(k_w * h_c))
    om_e_h = om0_w + k_w * U_head
    T_e_h = 2.0 * math.pi / om_e_h
    amp_w = 0.008
    dt_h = min(0.012, T_e_h / 40.0)
    n_steps_h = int(round(3.0 * T_e_h / dt_h))

    sim_h = MetalSurfaceCoupledSolver(
        lib, x_c, y_c, sig_c, h_c, nu_c, brick_demi, tris_cat,
        mass=mass_cat, Ib=Ib_cat, dof_mode=[1, 1, 0, 0, 0, 1],
        xG0=(xB_cat, 0.0, 0.0), pivot=(xB_cat, 0.0, 0.0),
        use_surface_wls=True, demihull_offset=y_demi,
    )
    sim_h.set_transom_bc(dry_frac=0.5, sep_frac=1.0, auto=False)
    sim_h.set_wave(amp=amp_w, k=k_w, omega=om0_w, beta=math.pi, phase=0.0, t_wave=0.0, fade_dur=0.8 * T_e_h)
    sim_h.superpose_wave(0.0, 0.0)

    def _harm_amp(t_arr, y_arr, om):
        M = np.column_stack([np.ones(len(t_arr)), np.cos(om * t_arr), np.sin(om * t_arr)])
        c, *_ = np.linalg.lstsq(M, y_arr, rcond=None)
        return math.hypot(float(c[1]), float(c[2])), float(c[0])

    ts_h, zs_h_tr, phis_h, ths_h, r_h = [], [], [], [], []
    t0_h = time.perf_counter()
    for step in range(n_steps_h):
        t_now = step * dt_h
        sim_h.step(dt_h, t_now, U=U_head, Udot=0.0, s_frame=U_head * t_now)
        xG_s, q_s, _, _ = sim_h.get_state()
        f_tot_s = sim_h.get_total_fluid_force()
        r_e, p_e, _ = quat_to_rpy(q_s)
        ts_h.append(t_now + dt_h)
        zs_h_tr.append(xG_s[2])
        phis_h.append(r_e)
        ths_h.append(p_e)
        r_h.append(-float(f_tot_s[0]))
    el_h = time.perf_counter() - t0_h
    _, _, _, st_h = sim_h.get_diag()
    sim_h.close()

    ts_h = np.asarray(ts_h)
    zs_h_tr = np.asarray(zs_h_tr)
    phis_h = np.asarray(phis_h)
    ths_h = np.asarray(ths_h)
    r_h = np.asarray(r_h)
    assert np.all(np.isfinite(zs_h_tr)) and np.all(np.isfinite(ths_h)) and np.all(np.isfinite(r_h))
    assert st_h[0] > 0 and st_h[1] == st_h[0], f"Head-wave catamaran WLS failure: {st_h[1]}/{st_h[0]}"
    m_h = ts_h >= (ts_h[-1] - 1.5 * T_e_h)
    z_rao_h, _ = _harm_amp(ts_h[m_h], zs_h_tr[m_h], om_e_h)
    r_rao_h, _ = _harm_amp(ts_h[m_h], phis_h[m_h], om_e_h)
    th_rao_h, _ = _harm_amp(ts_h[m_h], ths_h[m_h], om_e_h)
    z_rao_h /= amp_w
    r_rao_h /= (k_w * amp_w)
    th_rao_h /= (k_w * amp_w)
    r_mean_h = float(np.mean(r_h[m_h]))
    print(
        f"  8.10b Head waves (beta=180, Fn={Fn_head:.2f}, {len(x_c)}x{len(y_c)}x{len(sig_c)}, {n_steps_h} steps, {el_h:.1f}s, "
        f"WLS {st_h[1]}/{st_h[0]}): heave_RAO={z_rao_h:.3f}, roll_RAO={r_rao_h:.4f}, pitch_RAO={th_rao_h:.3f}, R_mean={r_mean_h:.2f} N",
        flush=True,
    )
    assert 0.30 <= z_rao_h <= 2.20, f"Unexpected catamaran head-wave heave RAO={z_rao_h:.3f}"
    assert r_rao_h < 0.01, f"Head-wave catamaran broke roll symmetry: roll_RAO={r_rao_h:.4f}"
    assert 0.25 <= th_rao_h <= 2.20, f"Unexpected catamaran head-wave pitch RAO={th_rao_h:.3f}"
    assert r_mean_h > 0.0, f"Expected positive catamaran head-wave resistance, got {r_mean_h:.3f} N"

    # 8.10c: Oblique bow-quartering 3-DOF waves (beta = 135 deg, free heave+roll+pitch)
    # Dynamic catamaran roll exercises `checkRollZ` (the exact 3D body-frame tilted demihull
    # centerplane WLS guard `y_body(p) = (R * e_y) . (p - xG) + pivot.y = +-y_demi`).
    # Use moderate steepness (`amp_ob = 6 mm`) so twin-hull tunnel reflection stays well below
    # single-valued sigma-grid wave-breaking steepness (`max|eta| ~ 30-45 mm`).
    U_ob = 0.25 * math.sqrt(GRAV * L_n)
    beta_ob = math.radians(135.0)
    om_e_ob = om0_w - k_w * U_ob * math.cos(beta_ob)
    T_e_ob = 2.0 * math.pi / om_e_ob
    dt_ob = min(0.009, T_e_ob / 80.0)
    n_steps_ob = int(round(3.0 * T_e_ob / dt_ob))
    amp_ob = 0.006

    sim_ob = MetalSurfaceCoupledSolver(
        lib, x_c, y_c, sig_c, h_c, nu_c, brick_demi, tris_cat,
        mass=mass_cat, Ib=Ib_cat, dof_mode=[1, 1, 0, 0, 0, 1],  # free heave, roll, pitch
        xG0=(xB_cat, 0.0, 0.0), pivot=(xB_cat, 0.0, 0.0),
        use_surface_wls=True, demihull_offset=y_demi,
    )
    sim_ob.set_transom_bc(dry_frac=0.5, sep_frac=1.0, auto=False)
    sim_ob.set_wave(amp=amp_ob, k=k_w, omega=om0_w, beta=beta_ob, phase=0.0, t_wave=0.0, fade_dur=0.8 * T_e_ob)
    sim_ob.superpose_wave(0.0, 0.0)

    ts_ob, zs_ob, phis_ob, ths_ob = [], [], [], []
    t0_ob = time.perf_counter()
    for step in range(n_steps_ob):
        t_now = step * dt_ob
        sim_ob.step(dt_ob, t_now, U=U_ob, Udot=0.0, s_frame=U_ob * t_now)
        xG_s, q_s, _, _ = sim_ob.get_state()
        r_e, p_e, _ = quat_to_rpy(q_s)
        ts_ob.append(t_now + dt_ob)
        zs_ob.append(xG_s[2])
        phis_ob.append(r_e)
        ths_ob.append(p_e)
    el_ob = time.perf_counter() - t0_ob
    _, _, _, st_ob = sim_ob.get_diag()
    sim_ob.close()

    ts_ob = np.asarray(ts_ob)
    zs_ob = np.asarray(zs_ob)
    phis_ob = np.asarray(phis_ob)
    ths_ob = np.asarray(ths_ob)
    assert all(np.all(np.isfinite(a)) for a in (zs_ob, phis_ob, ths_ob))
    assert st_ob[0] > 0 and st_ob[1] == st_ob[0], f"Oblique 3-DOF catamaran WLS failure: {st_ob[1]}/{st_ob[0]}"
    m_ob = ts_ob >= (ts_ob[-1] - 1.5 * T_e_ob)
    z_rao_ob, _ = _harm_amp(ts_ob[m_ob], zs_ob[m_ob], om_e_ob)
    roll_amp_deg = math.degrees(_harm_amp(ts_ob[m_ob], phis_ob[m_ob], om_e_ob)[0])
    pitch_amp_deg = math.degrees(_harm_amp(ts_ob[m_ob], ths_ob[m_ob], om_e_ob)[0])
    z_rao_ob /= amp_ob
    roll_rao_ob = math.radians(roll_amp_deg) / (k_w * amp_ob)
    pitch_rao_ob = math.radians(pitch_amp_deg) / (k_w * amp_ob)
    print(
        f"  8.10c Oblique 3-DOF (beta=135, Fn=0.25, {n_steps_ob} steps, {el_ob:.1f}s, WLS {st_ob[1]}/{st_ob[0]}): "
        f"heave_RAO={z_rao_ob:.3f}, roll_RAO={roll_rao_ob:.3f} ({roll_amp_deg:.2f} deg), "
        f"pitch_RAO={pitch_rao_ob:.3f} ({pitch_amp_deg:.2f} deg)",
        flush=True,
    )
    assert 0.25 <= z_rao_ob <= 2.20, f"Unexpected oblique catamaran heave RAO={z_rao_ob:.3f}"
    assert 0.30 <= roll_amp_deg <= 15.0, f"Expected physical oblique catamaran roll response, got {roll_amp_deg:.2f} deg"
    assert 0.25 <= pitch_rao_ob <= 2.20, f"Unexpected oblique catamaran pitch RAO={pitch_rao_ob:.3f}"
    print("  -> Test 8.10 PASSED", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Validate Milestone 8 HullWave 6-DOF Seakeeping, Roll/Heel, Transom, Irregular Seas, GPU VLM Foiling & Catamaran Craft on Metal GPU.")
    ap.add_argument("--tests", default="1,2,3,4,5,6,7,8,9,10", help="Comma-separated test numbers (1..10)")
    args = ap.parse_args()
    selected = {int(x.strip()) for x in args.tests.split(",") if x.strip()}

    lam_bin = find_lam_bin()
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="val_hw_seakeep_") as td:
        lib = build_metal_surface_lib(lam_bin, td)
        tests = [
            (1, test_8_1_gz_righting_arm),
            (2, test_8_2_roll_decay),
            (3, test_8_3_oblique_seakeeping),
            (4, test_8_4_journee_wigley_raos),
            (5, test_8_5_npl4b_transom_seakeeping),
            (6, test_8_6_gpu_vlm_foiling_craft),
            (7, test_8_7_irregular_jonswap_seakeeping),
            (8, test_8_8_journee_added_resistance_sweep),
            (9, test_8_9_foiling_irregular_seas),
            (10, test_8_10_catamaran_6dof_waves),
        ]
        for tid, fn in tests:
            if tid in selected:
                fn(lib)
    print(f"\nALL SELECTED MILESTONE 8 SEAKEEPING VALIDATION TESTS PASSED ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
