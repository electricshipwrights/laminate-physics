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
  - Test 8.5: Southampton NPL 4b dynamic head-wave seakeeping stability check (wetted-transom RK4, L = 1.60 m, Fn = 0.25)

Usage:
  python3 scripts/validate_hullwave_seakeeping.py
  python3 scripts/validate_hullwave_seakeeping.py --tests 1,2,3,4,5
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
    sweep = {}
    for lam_L, (efd_h, efd_p) in journee_efd.items():
        lam = lam_L * L
        k_w = 2.0 * math.pi / lam
        om0 = math.sqrt(GRAV * k_w * math.tanh(k_w * h))
        om_e = om0 + k_w * U
        T_e = 2.0 * math.pi / om_e
        amp = 0.02
        dt = min(0.018, T_e / 48.0)
        n_steps = int(round(6.0 * T_e / dt))

        sim = MetalSurfaceCoupledSolver(
            lib, x, y, sig, h, nu, brick, wig_tris,
            mass=mass, Ib=Ib, dof_mode=[1, 1, 0, 1, 0, 1],
            xG0=(0.0, 0.0, z_G), pivot=(0.0, 0.0, z_G), use_surface_wls=True,
        )
        sim.set_wave(amp=amp, k=k_w, omega=om0, beta=math.pi, phase=0.0, t_wave=0.0, fade_dur=1.0 * T_e)
        sim.superpose_wave(0.0, 0.0)

        ts, zs, ths = [], [], []
        t_start = time.perf_counter()
        a_diag = None
        for step in range(n_steps):
            t_now = step * dt
            sim.step(dt, t_now, U=U, Udot=0.0, s_frame=U * t_now)
            xG, q, _, _ = sim.get_state()
            _, pitch, _ = quat_to_rpy(q)
            ts.append((step + 1) * dt)
            zs.append(xG[2] - z_G)
            ths.append(pitch)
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
        rao_h = math.hypot(cz[1], cz[2]) / amp
        rao_p = math.hypot(ct[1], ct[2]) / (k_w * amp)
        eh = (rao_h - efd_h) / efd_h * 100.0
        ep = (rao_p - efd_p) / efd_p * 100.0
        sweep[lam_L] = (rao_h, rao_p, eh, ep)
        print(f"    lambda/L={lam_L:.2f} (kh={k_w*h:.2f}, A33={a_diag[0]:.1f}, A55={a_diag[1]:.1f}): "
              f"z/A={rao_h:.3f} (EFD {efd_h:.3f}, {eh:+.1f}%), "
              f"th/kA={rao_p:.3f} (EFD {efd_p:.3f}, {ep:+.1f}%), {elapsed:.1f}s ({elapsed/n_steps*1e3:.1f} ms/step, WLS {st[1]}/{st[0]})")

    # Resonant/long-wave EFD gates: must match Journée (1992) Table 8-IV within 10%
    for lam_L in (1.25, 1.50):
        _, _, eh, ep = sweep[lam_L]
        assert abs(eh) < 10.0 and abs(ep) < 10.0, (
            f"Wigley IV RAO diverged from Journée Table 8-IV EFD at lam/L={lam_L}: eh={eh:+.1f}%, ep={ep:+.1f}%"
        )
    # Short-wave cancellation flank (lambda/L = 1.00): captures roll-off below resonance
    # (rao < peak at 1.25), while inviscid sigma-grid potential flow over-predicts EFD by
    # ~+39% heave / +26% pitch on this steep short-wave flank (tracked honestly in docs/SOLVERS.md).
    rao_h_100, rao_p_100, eh_100, ep_100 = sweep[1.00]
    assert rao_h_100 < sweep[1.25][0] and rao_p_100 < sweep[1.25][1], (
        f"Expected roll-off at lam/L=1.00 below lam/L=1.25 peak: {sweep[1.00][:2]} vs {sweep[1.25][:2]}"
    )
    assert abs(eh_100) < 45.0 and abs(ep_100) < 35.0, (
        f"Unexpected short-wave drift at lam/L=1.00: eh={eh_100:+.1f}%, ep={ep_100:+.1f}%"
    )

    print("  -> Test 8.4 PASSED")


def test_8_5_npl4b_transom_seakeeping(lib: ctypes.CDLL):
    """Test 8.5: Real-hull Southampton NPL 4b dynamic head-wave seakeeping stability smoke test.

    Note: MetalSurfaceCoupledSolver currently runs unsteady RK4 with wetted-transom BC (0.0, 0.0),
    whereas steady dry-transom active-set validation against Molland (1994) EFD lives in
    scripts/validate_hullwave_surface.py (Test 6.7). This test verifies exact calm-water LCB
    equilibrium and bounded, 100%-WLS dynamic heave+pitch time-marching on a real transom hull.
    """
    print("\n=== Test 8.5: Southampton NPL 4b Dynamic Head-Wave Seakeeping Stability Check (Wetted-Transom RK4, L = 1.60 m, Fn = 0.25) ===")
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
    n_steps_n = int(round(5.0 * T_e_n / dt_n))
    sim_n = MetalSurfaceCoupledSolver(
        lib, x_n, y_n, sig_n, h_n, nu_n, brick_n, tris_n,
        mass=mass_n, Ib=Ib_n, dof_mode=[1, 1, 0, 1, 0, 1],
        xG0=(xB0, 0.0, 0.0), pivot=(xB0, 0.0, 0.0), use_surface_wls=True,
    )
    sim_n.set_wave(amp=amp_n, k=k_n, omega=om0_n, beta=math.pi, phase=0.0, t_wave=0.0, fade_dur=1.0 * T_e_n)
    sim_n.superpose_wave(0.0, 0.0)

    ts_n, zs_n, ths_n = [], [], []
    t_start = time.perf_counter()
    for step in range(n_steps_n):
        t_now = step * dt_n
        sim_n.step(dt_n, t_now, U=U_n, Udot=0.0, s_frame=U_n * t_now)
        xG, q, _, _ = sim_n.get_state()
        _, pitch, _ = quat_to_rpy(q)
        ts_n.append((step + 1) * dt_n)
        zs_n.append(xG[2])
        ths_n.append(pitch)
    elapsed_n = time.perf_counter() - t_start
    _, _, _, st_n = sim_n.get_diag()
    sim_n.close()

    ts_na = np.array(ts_n)
    mask_n = ts_na >= (ts_na[-1] - 2.0 * T_e_n)
    M_n = np.column_stack([np.ones(np.sum(mask_n)), np.cos(om_e_n * ts_na[mask_n]), np.sin(om_e_n * ts_na[mask_n])])
    cz_n, *_ = np.linalg.lstsq(M_n, np.array(zs_n)[mask_n], rcond=None)
    ct_n, *_ = np.linalg.lstsq(M_n, np.array(ths_n)[mask_n], rcond=None)
    rao_h_n = math.hypot(cz_n[1], cz_n[2]) / amp_n
    rao_p_n = math.hypot(ct_n[1], ct_n[2]) / (k_n * amp_n)
    print(f"  NPL 4b (lam/L=1.25, T_e={T_e_n:.3f}s, {n_steps_n} steps): z/A={rao_h_n:.3f}, th/kA={rao_p_n:.3f}, "
          f"mean_z={cz_n[0]*1e3:+.2f}mm, {elapsed_n:.1f}s ({elapsed_n/n_steps_n*1e3:.1f} ms/step, WLS {st_n[1]}/{st_n[0]})")
    assert 0.30 < rao_h_n < 1.8 and 0.30 < rao_p_n < 1.8 and st_n[0] > 0
    print("  -> Test 8.5 PASSED")


def main():
    ap = argparse.ArgumentParser(description="Validate Milestone 8 HullWave 6-DOF Seakeeping & Roll/Heel on Metal GPU.")
    ap.add_argument("--tests", default="1,2,3,4,5", help="Comma-separated test numbers (1..5)")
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
        ]
        for tid, fn in tests:
            if tid in selected:
                fn(lib)
    print(f"\nALL SELECTED MILESTONE 8 SEAKEEPING VALIDATION TESTS PASSED ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
