#!/usr/bin/env python3
"""
Differentiable Steady 3D Single- & Multi-Surface VLM Hydrofoil Validation & Co-Design Suite
(`lam_hullwave/hullwave_vlm_grad.lay`).

Validates `hw_vlm_grad_steady_forces_f64` (Tests 1-4) and `hw_vlm_grad_multifoil_f64` (Tests 5-7)
alongside their reverse-mode `.vjp` C99 runners:
  - Test 1: Single-wing primal parity vs NumPy oracle, Helmbold `CL`, and Prandtl `CDi` (`AR = 8`).
  - Test 2: Exhaustive 64-bit central-FD vs `.vjp` parity across 54 single-wing coords (all 3 image modes).
  - Test 3: Prandtl minimum induced drag `@grad` spanwise twist optimization (`e -> 1.065`).
  - Test 4: Joint 45-DOF `(chord, twist, camber)` free-surface hydro-structural optimization (`M_root -13.9%`).
  - Test 5: Multi-foil primal parity vs single-wing & NumPy oracle, main-to-aft downwash cross-induction,
            and exact analytical static pitch stability `dMy/dAlpha` vs central FD (at zero & non-zero leeway).
  - Test 6: Exhaustive 80-coord 3-surface central-FD vs `.vjp` parity across all 3 image modes.
  - Test 7: Constrained 35.0 kt (`18.0 m/s`) 3-surface T-foil + aft stabilizer + surface-piercing strut
            `@grad` co-design minimizing total drag `D_i + D_v` at constant lift, zero pitch trim,
            static pitch stability, root bending moment cap, and seawater cavitation suppression.
"""
from __future__ import annotations

import math
import os
import sys
import tempfile
import time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from lam_cli import find_lam_bin
from validate_hullwave_m1 import KernelRunner
from gen_lam_hullwave_vlm_grad import (
    pack_multifoil_surfaces,
    solve_multifoil_vlm_grad_ref,
    solve_steady_vlm_grad_ref,
)


def make_vlm_grad_args(
    y_stat, chord, twist, camber, sweep, dihedral,
    nc: int, ns: int, u_inf: float, rho: float,
    core_eps: float, wake_len: float, image_mode: int, z_img: float,
    x_ref: float, z_ref: float,
):
    nb = nc * ns
    ns1 = ns + 1
    arrs = [
        np.asarray(y_stat, dtype=np.float64),
        np.asarray(chord, dtype=np.float64),
        np.asarray(twist, dtype=np.float64),
        np.asarray(camber, dtype=np.float64),
        np.asarray(sweep, dtype=np.float64),
        np.asarray(dihedral, dtype=np.float64),
        np.arange(nb, dtype=np.int32),
        np.array([nc], dtype=np.int32),
        np.array([ns], dtype=np.int32),
        np.array([u_inf], dtype=np.float64),
        np.array([rho], dtype=np.float64),
        np.array([core_eps], dtype=np.float64),
        np.array([wake_len], dtype=np.float64),
        np.array([image_mode], dtype=np.int32),
        np.array([z_img], dtype=np.float64),
        np.array([x_ref], dtype=np.float64),
        np.array([z_ref], dtype=np.float64),
    ]
    dims = {"NS1": ns1, "NB": nb}
    return arrs, dims


def unpack_vjp_grads(v_out: np.ndarray, ns1: int):
    """Unpack the 6 `[NS1]` geometry gradients `(g_y, g_c, g_tw, g_cam, g_sw, g_dh)` and
    trailing 7 scalar float gradients `(g_uInf, g_rho, g_coreEps, g_wakeLen, g_zImg, g_xRef, g_zRef)`."""
    n_geom = 6 * ns1
    assert len(v_out) >= n_geom + 7, f"Unexpected VJP output length {len(v_out)} for NS1={ns1}"
    g_y = v_out[0 * ns1 : 1 * ns1].copy()
    g_c = v_out[1 * ns1 : 2 * ns1].copy()
    g_tw = v_out[2 * ns1 : 3 * ns1].copy()
    g_cam = v_out[3 * ns1 : 4 * ns1].copy()
    g_sw = v_out[4 * ns1 : 5 * ns1].copy()
    g_dh = v_out[5 * ns1 : 6 * ns1].copy()
    g_scalars = v_out[-7:].copy()
    return (g_y, g_c, g_tw, g_cam, g_sw, g_dh), g_scalars


def eval_primal_and_vjp(
    runner: KernelRunner,
    y_stat, chord, twist, camber, sweep, dihedral,
    nc: int, ns: int, u_inf: float, rho: float,
    core_eps: float, wake_len: float, image_mode: int, z_img: float,
    x_ref: float, z_ref: float,
    cotangent=None,
):
    arrs, dims = make_vlm_grad_args(
        y_stat, chord, twist, camber, sweep, dihedral,
        nc, ns, u_inf, rho, core_eps, wake_len, image_mode, z_img, x_ref, z_ref,
    )
    out_p, ms_p, _, fp = runner.run("hw_vlm_grad_steady_forces_f64", arrs, dims)
    assert fp == 0, f"Primal kernel faulted: 0x{fp:x}"
    metrics = np.asarray(out_p, dtype=np.float64)
    if cotangent is None:
        return metrics, None, ms_p, 0.0
    cot = np.asarray(cotangent, dtype=np.float64)
    out_v, ms_v, _, fv = runner.run("hw_vlm_grad_steady_forces_f64.vjp", arrs + [cot], dims)
    assert fv == 0, f"VJP kernel faulted: 0x{fv:x}"
    return metrics, unpack_vjp_grads(np.asarray(out_v, dtype=np.float64), ns + 1), ms_p, ms_v


# ============================================================================
# Test 1 — Primal Parity vs Independent Reference & Analytical Lifting-Line Theory
# ============================================================================

def test_1_primal_parity(runner: KernelRunner):
    print("\n=== Test 1: Primal Parity vs Reference Oracle & Lifting-Line Theory ===")
    u_inf, rho = 3.0, 1000.0
    q_dyn = 0.5 * rho * u_inf * u_inf

    # 1a. Uniform-spaced elliptic planform (AR = 8, alpha = 5 deg, matching Test 7.2) -> CDi within 5% of Prandtl
    nc, ns = 6, 24
    span = 2.0
    c_root = 4.0 * span / (math.pi * 8.0)
    y_stat = np.linspace(-0.5 * span, 0.5 * span, ns + 1)
    eta = 2.0 * y_stat / span
    chord = c_root * np.sqrt(np.maximum(1.0 - eta * eta, 0.04 ** 2))
    alpha_ell = math.radians(5.0)
    twist = np.full(ns + 1, alpha_ell)
    camber = np.zeros(ns + 1)
    sweep = np.zeros(ns + 1)
    dihedral = np.full(ns + 1, -0.35)

    m_ell, _, ms_ell, _ = eval_primal_and_vjp(
        runner, y_stat, chord, twist, camber, sweep, dihedral,
        nc, ns, u_inf, rho, 1e-4, 40.0, 0, 0.0, 0.0, -0.35,
    )
    L, Di, m_root, my, s_ref = m_ell
    ar = (span * span) / s_ref
    cl = L / (q_dyn * s_ref)
    cdi = Di / (q_dyn * s_ref)
    cdi_exact = (cl * cl) / (math.pi * ar)
    err_cdi = abs(cdi - cdi_exact) / cdi_exact
    e_oswald = cdi_exact / cdi
    cl_helm = (2.0 * math.pi * ar * alpha_ell) / (2.0 + math.sqrt(ar * ar + 4.0))
    err_cl = abs(cl - cl_helm) / cl_helm
    print(
        f"  Elliptic AR={ar:.2f} (NC={nc}, NS={ns}, {ms_ell:.1f}ms): "
        f"CL={cl:.4f} (Helmbold {cl_helm:.4f}, err={err_cl*100:.2f}%), "
        f"CDi={cdi:.5f} (Prandtl {cdi_exact:.5f}, err={err_cdi*100:.2f}%, Oswald e={e_oswald:.4f})"
    )
    assert err_cl < 0.03, f"Elliptic CL diverged from Helmbold: {err_cl:.3%}"
    assert err_cdi < 0.05, f"Elliptic CDi diverged from Prandtl: {err_cdi:.3%} (e={e_oswald:.4f})"

    # 1b. Bit-level parity vs independent NumPy oracle on cambered/swept/dihedral foil across all 3 image modes
    nc2, ns2 = 3, 6
    y2 = np.linspace(-0.75, 0.75, ns2 + 1)
    c2 = 0.22 - 0.08 * np.abs(y2) / 0.75
    tw2 = np.radians(4.0 - 1.5 * (y2 / 0.75) ** 2)
    cam2 = 0.025 * (1.0 - 0.4 * np.abs(y2) / 0.75)
    sw2 = -0.10 * np.abs(y2)
    dh2 = -0.32 + 0.06 * np.abs(y2) / 0.75
    lifts = {}
    for im in (0, 1, -1):
        m_c, _, ms_c, _ = eval_primal_and_vjp(
            runner, y2, c2, tw2, cam2, sw2, dh2,
            nc2, ns2, u_inf, rho, 1e-3, 50.0, im, 0.0, 0.0, -0.32,
        )
        m_ref = np.array(solve_steady_vlm_grad_ref(
            y2, c2, tw2, cam2, sw2, dh2,
            nc2, ns2, u_inf, rho, 1e-3, 50.0, im, 0.0, 0.0, -0.32,
        ))
        rel = float(np.max(np.abs(m_c - m_ref) / np.maximum(np.abs(m_ref), 1.0)))
        lifts[im] = float(m_c[0])
        print(f"  3D Foil parity (img={im:+d}, {ms_c:.1f}ms): L={m_c[0]:.3f}N, Di={m_c[1]:.4f}N, max_rel_vs_oracle={rel:.2e}")
        assert rel < 1e-11, f"Oracle parity mismatch for img={im}: rel={rel:.2e}"
    # Physics check: rigid lid (-1, ground effect) increases lift; free surface (+1, Froude->inf) reduces lift
    assert lifts[-1] > lifts[0] > lifts[1], f"Expected L(rigid_lid) > L(unbounded) > L(free_surface): {lifts}"
    print("  -> Test 1 PASSED")


# ============================================================================
# Test 2 — Exhaustive 64-Bit Central FD vs `.vjp` Reverse-Mode Gradient Parity
# ============================================================================

def test_2_exhaustive_fd_parity(runner: KernelRunner):
    print("\n=== Test 2: Exhaustive 64-Bit Central FD vs .vjp Parity (All 3 Image Modes, 3x8 Foil) ===")
    nc, ns = 3, 8
    ns1 = ns + 1
    y_stat = np.linspace(-0.80, 0.80, ns1)
    chord = 0.24 - 0.09 * np.abs(y_stat) / 0.80
    twist = np.radians(4.5 - 1.8 * (y_stat / 0.80) ** 2 + 0.3 * (y_stat / 0.80))
    camber = 0.025 * (1.0 - 0.35 * np.abs(y_stat) / 0.80)
    sweep = -0.12 * np.abs(y_stat) + 0.02 * y_stat
    dihedral = -0.34 + 0.07 * np.abs(y_stat) / 0.80 + 0.015 * y_stat
    cot = np.array([0.01, 1.0, 0.05, 0.02, 10.0], dtype=np.float64)
    eps = 1e-6

    geom_names = ["yStat", "chord", "twist", "camber", "sweep", "dihedral"]
    for im in (0, 1, -1):
        geom = [y_stat.copy(), chord.copy(), twist.copy(), camber.copy(), sweep.copy(), dihedral.copy()]
        m0, (g_geom, g_sc), ms_p, ms_v = eval_primal_and_vjp(
            runner, *geom, nc, ns, 2.8, 1000.0, 1e-3, 45.0, im, 0.0, 0.02, -0.34, cotangent=cot,
        )
        max_rel = 0.0
        worst = ""
        for gi, gname in enumerate(geom_names):
            for k in range(ns1):
                gp = [a.copy() for a in geom]
                gm = [a.copy() for a in geom]
                gp[gi][k] += eps
                gm[gi][k] -= eps
                mp, _, _, _ = eval_primal_and_vjp(
                    runner, *gp, nc, ns, 2.8, 1000.0, 1e-3, 45.0, im, 0.0, 0.02, -0.34,
                )
                mm, _, _, _ = eval_primal_and_vjp(
                    runner, *gm, nc, ns, 2.8, 1000.0, 1e-3, 45.0, im, 0.0, 0.02, -0.34,
                )
                fd = float(np.dot(cot, mp - mm)) / (2.0 * eps)
                ad = float(g_geom[gi][k])
                rel = abs(ad - fd) / max(abs(fd), 1.0)
                if rel > max_rel:
                    max_rel = rel
                    worst = f"{gname}[{k}] (ad={ad:+.4e}, fd={fd:+.4e})"
        ratio = ms_v / max(ms_p, 1e-3)
        print(
            f"  img={im:+d} (54 geom coords, primal={ms_p:.1f}ms, vjp={ms_v:.1f}ms, ratio={ratio:.2f}x): "
            f"max_rel={max_rel:.2e} at {worst}"
        )
        assert max_rel < 1e-5, f"FD mismatch for img={im}: max_rel={max_rel:.2e} at {worst}"
    print("  -> Test 2 PASSED")


# ============================================================================
# Test 3 — Prandtl Minimum Induced Drag Theorem (`@grad` Spanwise Twist Optimization)
# ============================================================================

def test_3_prandtl_twist_optimization(runner: KernelRunner):
    print("\n=== Test 3: Prandtl Minimum Induced Drag (@grad Spanwise Twist Optimization) ===")
    nc, ns = 3, 14
    ns1 = ns + 1
    span, c_rect = 1.60, 0.20  # AR = 8.0 rectangular wing
    u_inf, rho = 3.0, 1000.0
    q_dyn = 0.5 * rho * u_inf * u_inf
    y_stat = np.linspace(-0.5 * span, 0.5 * span, ns1)
    eta = 2.0 * y_stat / span
    chord = np.full(ns1, c_rect)
    camber = np.zeros(ns1)
    sweep = np.zeros(ns1)
    dihedral = np.full(ns1, -0.40)

    # Start from a strongly non-elliptic inverse-washout twist (heavy tip loading -> poor Oswald e ~ 0.77)
    twist = np.radians(2.0 + 4.5 * (eta ** 2))
    tw_init_root, tw_init_tip = float(twist[ns // 2]), float(twist[0])
    m_init, _, _, _ = eval_primal_and_vjp(
        runner, y_stat, chord, twist, camber, sweep, dihedral,
        nc, ns, u_inf, rho, 1e-3, 60.0, 0, 0.0, 0.0, -0.40,
    )
    l_target = float(m_init[0])
    s_ref = float(m_init[4])
    ar = (span * span) / s_ref
    di_init = float(m_init[1])
    cl_init = l_target / (q_dyn * s_ref)
    e_init = (cl_init * cl_init) / (math.pi * ar * (di_init / (q_dyn * s_ref)))

    # Smooth augmented objective J = Di + w_L * ((L - L_target) / L_target)^2
    w_l = 500.0 * di_init
    # Adam optimizer driven purely by exact `@grad` `.vjp` reverse-mode gradients
    m_adam = np.zeros(ns1)
    v_adam = np.zeros(ns1)
    lr = 0.010
    beta1, beta2 = 0.85, 0.99
    t0 = time.perf_counter()
    for it in range(1, 161):
        m_cur, _, _, _ = eval_primal_and_vjp(
            runner, y_stat, chord, twist, camber, sweep, dihedral,
            nc, ns, u_inf, rho, 1e-3, 60.0, 0, 0.0, 0.0, -0.40,
        )
        l_err = (float(m_cur[0]) - l_target) / l_target
        cot = np.array([2.0 * w_l * l_err / l_target, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        _, (g_geom, _), _, _ = eval_primal_and_vjp(
            runner, y_stat, chord, twist, camber, sweep, dihedral,
            nc, ns, u_inf, rho, 1e-3, 60.0, 0, 0.0, 0.0, -0.40, cotangent=cot,
        )
        g_tw = g_geom[2]
        # Enforce spanwise port-starboard symmetry cleanly
        g_tw = 0.5 * (g_tw + g_tw[::-1])
        m_adam = beta1 * m_adam + (1.0 - beta1) * g_tw
        v_adam = beta2 * v_adam + (1.0 - beta2) * (g_tw * g_tw)
        m_hat = m_adam / (1.0 - beta1 ** it)
        v_hat = v_adam / (1.0 - beta2 ** it)
        twist -= lr * m_hat / (np.sqrt(v_hat) + 1e-12)

    el = time.perf_counter() - t0
    m_opt, _, _, _ = eval_primal_and_vjp(
        runner, y_stat, chord, twist, camber, sweep, dihedral,
        nc, ns, u_inf, rho, 1e-3, 60.0, 0, 0.0, 0.0, -0.40,
    )
    l_opt, di_opt = float(m_opt[0]), float(m_opt[1])
    cl_opt = l_opt / (q_dyn * s_ref)
    e_opt = (cl_opt * cl_opt) / (math.pi * ar * (di_opt / (q_dyn * s_ref)))
    di_drop = (1.0 - di_opt / di_init) * 100.0
    print(
        f"  Initial (inverse washout): L={l_target:.1f}N, Di={di_init:.3f}N, Oswald e={e_init:.4f}, "
        f"root/tip twist={math.degrees(tw_init_root):.2f}/{math.degrees(tw_init_tip):.2f} deg"
    )
    print(
        f"  Optimized (160 @grad steps, {el:.2f}s): L={l_opt:.1f}N ({(l_opt-l_target)/l_target*100:+.2f}%), "
        f"Di={di_opt:.3f}N ({-di_drop:+.1f}%), Oswald e={e_init:.4f} -> {e_opt:.4f}, "
        f"root/tip twist={math.degrees(twist[ns//2]):.2f}/{math.degrees(twist[0]):.2f} deg"
    )
    assert abs(l_opt - l_target) / l_target < 0.005, f"Target lift drift: {l_opt} vs {l_target}"
    assert di_drop > 20.0, f"Expected >20% induced drag reduction from Prandtl twist opt, got {di_drop:.1f}%"
    assert e_opt > 0.985, f"Expected Oswald efficiency > 0.985 after @grad twist opt, got {e_opt:.4f}"
    # Washout check: optimal rectangular wing flips from -4.5 deg inverse washout to positive root-to-tip washout
    assert twist[ns // 2] > twist[0] + math.radians(0.4), (
        f"Expected positive root-to-tip washout: root={math.degrees(twist[ns//2]):.2f} vs tip={math.degrees(twist[0]):.2f}"
    )
    print("  -> Test 3 PASSED")


# ============================================================================
# Test 4 — Joint 45-DOF (Chord + Twist + Camber) Free-Surface Hydro-Structural Optimization
# ============================================================================

def test_4_joint_hydro_structural_opt(runner: KernelRunner):
    print("\n=== Test 4: Joint 45-DOF (Chord+Twist+Camber) Free-Surface Hydro-Structural Optimization ===")
    nc, ns = 3, 14
    ns1 = ns + 1
    span = 1.60
    u_inf, rho = 3.0, 1000.0
    y_stat = np.linspace(-0.5 * span, 0.5 * span, ns1)
    chord = np.full(ns1, 0.20)
    twist = np.full(ns1, math.radians(4.0))
    camber = np.full(ns1, 0.015)
    sweep = np.zeros(ns1)
    dihedral = np.full(ns1, -0.30)  # submerged 0.30 m below linearized free surface (imageMode = +1)

    m_init, _, _, _ = eval_primal_and_vjp(
        runner, y_stat, chord, twist, camber, sweep, dihedral,
        nc, ns, u_inf, rho, 1e-3, 60.0, 1, 0.0, 0.0, -0.30,
    )
    l_target = float(m_init[0])
    di_init = float(m_init[1])
    mr_init = float(m_init[2])
    s_target = float(m_init[4])
    mr_target = 0.85 * mr_init  # 15% structural root bending moment reduction target

    # Joint multi-objective loss:
    #   J = Di + w_L*((L - L*)/L*)^2 + w_M*((Mroot - 0.85*M0)/M0)^2 + w_S*((S - S*)/S*)^2
    #       + smooth 2nd-difference spanwise regularization on chord, twist, camber
    w_l = 500.0 * di_init
    w_m = 60.0 * di_init
    w_s = 120.0 * di_init

    def loss_and_grad(c_v, tw_v, cam_v):
        m_v, _, _, _ = eval_primal_and_vjp(
            runner, y_stat, c_v, tw_v, cam_v, sweep, dihedral,
            nc, ns, u_inf, rho, 1e-3, 60.0, 1, 0.0, 0.0, -0.30,
        )
        el_l = (float(m_v[0]) - l_target) / l_target
        el_m = (float(m_v[2]) - mr_target) / mr_init
        el_s = (float(m_v[4]) - s_target) / s_target
        cot = np.array([
            2.0 * w_l * el_l / l_target,
            1.0,
            2.0 * w_m * el_m / mr_init,
            0.0,
            2.0 * w_s * el_s / s_target,
        ], dtype=np.float64)
        _, (gg, _), _, _ = eval_primal_and_vjp(
            runner, y_stat, c_v, tw_v, cam_v, sweep, dihedral,
            nc, ns, u_inf, rho, 1e-3, 60.0, 1, 0.0, 0.0, -0.30, cotangent=cot,
        )
        gc, gtw, gcam = gg[1], gg[2], gg[3]
        # Smooth curvature regularization (keeps chord/twist/camber manufacturable)
        reg = 0.0
        for arr, g_arr, w_reg in ((c_v, gc, 0.25), (tw_v, gtw, 0.15), (cam_v, gcam, 2.0)):
            d2 = arr[:-2] - 2.0 * arr[1:-1] + arr[2:]
            reg += w_reg * float(np.sum(d2 * d2))
            g_arr[:-2] += 2.0 * w_reg * d2
            g_arr[1:-1] -= 4.0 * w_reg * d2
            g_arr[2:] += 2.0 * w_reg * d2
        # Symmetrize gradients across port/starboard
        gc = 0.5 * (gc + gc[::-1])
        gtw = 0.5 * (gtw + gtw[::-1])
        gcam = 0.5 * (gcam + gcam[::-1])
        loss = float(m_v[1]) + w_l * el_l * el_l + w_m * el_m * el_m + w_s * el_s * el_s + reg
        return loss, m_v, gc, gtw, gcam

    l0_val, _, _, _, _ = loss_and_grad(chord, twist, camber)
    m_c, v_c = np.zeros(ns1), np.zeros(ns1)
    m_t, v_t = np.zeros(ns1), np.zeros(ns1)
    m_m, v_m = np.zeros(ns1), np.zeros(ns1)
    beta1, beta2 = 0.85, 0.99
    t0 = time.perf_counter()
    for it in range(1, 101):
        _, _, gc, gtw, gcam = loss_and_grad(chord, twist, camber)
        for arr, g, ma, va, lr, lo, hi in (
            (chord, gc, m_c, v_c, 0.004, 0.08, 0.34),
            (twist, gtw, m_t, v_t, 0.004, math.radians(-4.0), math.radians(10.0)),
            (camber, gcam, m_m, v_m, 0.0015, -0.01, 0.06),
        ):
            ma[:] = beta1 * ma + (1.0 - beta1) * g
            va[:] = beta2 * va + (1.0 - beta2) * (g * g)
            m_hat = ma / (1.0 - beta1 ** it)
            v_hat = va / (1.0 - beta2 ** it)
            arr[:] = np.clip(arr - lr * m_hat / (np.sqrt(v_hat) + 1e-12), lo, hi)
    el = time.perf_counter() - t0
    lf_val, m_opt, _, _, _ = loss_and_grad(chord, twist, camber)
    l_opt, di_opt, mr_opt, _, s_opt = [float(x) for x in m_opt]
    mr_red = (1.0 - mr_opt / mr_init) * 100.0
    taper = float(chord[0] / chord[ns // 2])
    print(
        f"  Initial (rect foil, z=-0.30m FS): L={l_target:.1f}N, Di={di_init:.3f}N, Mroot={mr_init:.2f}N*m, S={s_target:.4f}m^2, J={l0_val:.2f}"
    )
    print(
        f"  Optimized (100 @grad steps, 45 DOF, {el:.2f}s): L={l_opt:.1f}N ({(l_opt-l_target)/l_target*100:+.2f}%), "
        f"Di={di_opt:.3f}N ({(di_opt-di_init)/di_init*100:+.1f}%), Mroot={mr_opt:.2f}N*m ({-mr_red:+.1f}%), "
        f"S={s_opt:.4f}m^2 ({(s_opt-s_target)/s_target*100:+.2f}%), taper={taper:.2f}, J={l0_val:.2f} -> {lf_val:.2f}"
    )
    assert abs(l_opt - l_target) / l_target < 0.01, f"Lift constraint violated: {l_opt} vs {l_target}"
    assert abs(s_opt - s_target) / s_target < 0.015, f"Area constraint violated: {s_opt} vs {s_target}"
    assert mr_red > 12.0, f"Expected >12% root bending moment reduction, got {mr_red:.1f}%"
    assert lf_val < 0.50 * l0_val, f"Expected strong objective reduction: {lf_val:.2f} vs {l0_val:.2f}"
    # Physically, reducing root bending moment at fixed lift & area shifts chord/camber inboard (taper < 0.85)
    assert taper < 0.85, f"Expected inboard chord shift (taper < 0.85), got {taper:.2f}"
    print("  -> Test 4 PASSED")


# ============================================================================
# Multi-Surface (`hw_vlm_grad_multifoil_f64`) Runner Helpers
# ============================================================================

def make_multifoil_args(
    packed: dict,
    u_inf: float, alpha_inf: float, beta_inf: float,
    rho: float, nu_cst: float, g_acc: float, sigma_surf: float,
    core_eps: float, wake_len: float, image_mode: int, z_img: float,
    x_ref: float, z_ref: float,
):
    arrs = [
        packed["x_c4"],
        packed["y_c4"],
        packed["z_c4"],
        packed["chord"],
        packed["twist"],
        packed["camber"],
        packed["roll"],
        packed["thick"],
        packed["panel_st0"],
        packed["panel_strip"],
        packed["panel_surf"],
        packed["panel_up"],
        packed["panel_is_te"],
        packed["panel_e0"],
        packed["panel_e1"],
        packed["panel_e3"],
        packed["panel_s0"],
        packed["panel_s1"],
        packed["edge_panel"],
        packed["edge_kind"],
        packed["te_panel_idx"],
        packed["strip_st0"],
        np.array([u_inf], dtype=np.float64),
        np.array([alpha_inf], dtype=np.float64),
        np.array([beta_inf], dtype=np.float64),
        np.array([rho], dtype=np.float64),
        np.array([nu_cst], dtype=np.float64),
        np.array([g_acc], dtype=np.float64),
        np.array([sigma_surf], dtype=np.float64),
        np.array([core_eps], dtype=np.float64),
        np.array([wake_len], dtype=np.float64),
        np.array([image_mode], dtype=np.int32),
        np.array([z_img], dtype=np.float64),
        np.array([x_ref], dtype=np.float64),
        np.array([z_ref], dtype=np.float64),
    ]
    dims = {"NST": packed["NST"], "NB": packed["NB"], "NE": packed["NE"], "NSTR": packed["NSTR"]}
    return arrs, dims


def unpack_multifoil_vjp(v_out: np.ndarray, nst: int):
    """Unpack the 8 `[NST]` station geometry gradients `(gx, gy, gz, gc, gtw, gcam, groll, gth)`
    and trailing 12 scalar float gradients."""
    n_geom = 8 * nst
    assert len(v_out) >= n_geom + 12, f"Unexpected multi-foil VJP output length {len(v_out)} for NST={nst}"
    grads = tuple(v_out[k * nst : (k + 1) * nst].copy() for k in range(8))
    g_scalars = v_out[-12:].copy()
    return grads, g_scalars


def eval_multifoil_and_vjp(
    runner: KernelRunner,
    packed: dict,
    u_inf: float, alpha_inf: float, beta_inf: float,
    rho: float, nu_cst: float, g_acc: float, sigma_surf: float,
    core_eps: float, wake_len: float, image_mode: int, z_img: float,
    x_ref: float, z_ref: float,
    cotangent=None,
    run_vjp_only: bool = False,
):
    arrs, dims = make_multifoil_args(
        packed, u_inf, alpha_inf, beta_inf, rho, nu_cst, g_acc, sigma_surf,
        core_eps, wake_len, image_mode, z_img, x_ref, z_ref,
    )
    metrics = None
    ms_p = 0.0
    if not run_vjp_only:
        out_p, ms_p, _, fp = runner.run("hw_vlm_grad_multifoil_f64", arrs, dims)
        assert fp == 0, f"Multi-foil primal kernel faulted: 0x{fp:x}"
        metrics = np.asarray(out_p, dtype=np.float64)
    if cotangent is None:
        return metrics, None, ms_p, 0.0
    cot = np.asarray(cotangent, dtype=np.float64)
    out_v, ms_v, _, fv = runner.run("hw_vlm_grad_multifoil_f64.vjp", arrs + [cot], dims)
    assert fv == 0, f"Multi-foil VJP kernel faulted: 0x{fv:x}"
    return metrics, unpack_multifoil_vjp(np.asarray(out_v, dtype=np.float64), packed["NST"]), ms_p, ms_v


# ============================================================================
# Test 5 — Multi-Foil Primal Parity, Cross-Induction Downwash & Pitch Stability
# ============================================================================

def test_5_multifoil_primal_and_physics(runner: KernelRunner):
    print("\n=== Test 5: Multi-Foil Primal Parity, Cross-Induction Downwash & Pitch Stability ===")
    # 5a. Exact 1-surface parity vs `hw_vlm_grad_steady_forces_f64`
    nc, ns = 3, 6
    y1 = np.linspace(-0.75, 0.75, ns + 1)
    c1 = 0.22 - 0.07 * np.abs(y1) / 0.75
    tw1 = np.radians(4.2 - 1.2 * (y1 / 0.75) ** 2)
    cam1 = 0.022 * (1.0 - 0.3 * np.abs(y1) / 0.75)
    sw1 = -0.09 * np.abs(y1)
    dh1 = -0.35 + 0.05 * np.abs(y1) / 0.75
    m_single, _, _, _ = eval_primal_and_vjp(
        runner, y1, c1, tw1, cam1, sw1, dh1, nc, ns, 3.0, 1000.0, 1e-3, 50.0, 1, 0.0, 0.0, -0.35,
    )
    packed_1 = pack_multifoil_surfaces([{
        "surf_id": 0, "nc": nc,
        "x_c4": sw1, "y_c4": y1, "z_c4": dh1,
        "chord": c1, "twist": tw1, "camber": cam1,
        "roll": np.zeros(ns + 1), "thick": np.zeros(ns + 1),
    }])
    m_multi1, _, _, _ = eval_multifoil_and_vjp(
        runner, packed_1, 3.0, 0.0, 0.0, 1000.0, 1.004, 9.80665, 10.0, 1e-3, 50.0, 1, 0.0, 0.0, -0.35,
    )
    # Compare (lift, dragI, mRoot, sRef) — exact inviscid parity
    rel_1 = max(
        abs(m_multi1[0] - m_single[0]) / max(abs(m_single[0]), 1.0),
        abs(m_multi1[1] - m_single[1]) / max(abs(m_single[1]), 1.0),
        abs(m_multi1[6] - m_single[2]) / max(abs(m_single[2]), 1.0),
        abs(m_multi1[8] - m_single[4]) / max(abs(m_single[4]), 1.0),
    )
    print(f"  1-surface parity vs hw_vlm_grad_steady_forces_f64: max_rel={rel_1:.2e}")
    assert rel_1 < 1e-12, f"Single-wing parity mismatch: {rel_1:.2e}"

    # 5b. 3-surface T-foil + aft stabilizer + vertical strut parity across all 3 image modes
    surf_main = {
        "surf_id": 0, "nc": 2,
        "x_c4": [-0.04, 0.00, 0.00, -0.04],
        "y_c4": [-0.80, -0.25, 0.25, 0.80],
        "z_c4": [-0.45, -0.48, -0.48, -0.45],
        "chord": [0.16, 0.22, 0.22, 0.16],
        "twist": [math.radians(3.5), math.radians(4.8), math.radians(4.8), math.radians(3.5)],
        "camber": [0.015, 0.024, 0.024, 0.015],
        "roll": [-0.04, 0.0, 0.0, 0.04],
        "thick": [0.016, 0.024, 0.024, 0.016],
    }
    surf_aft = {
        "surf_id": 1, "nc": 2,
        "x_c4": [-2.02, -2.00, -2.02],
        "y_c4": [-0.38, 0.00, 0.38],
        "z_c4": [-0.42, -0.44, -0.42],
        "chord": [0.10, 0.13, 0.10],
        "twist": [math.radians(1.0), math.radians(1.5), math.radians(1.0)],
        "camber": [0.008, 0.010, 0.008],
        "roll": [0.0, 0.0, 0.0],
        "thick": [0.010, 0.013, 0.010],
    }
    surf_strut = {
        "surf_id": 2, "nc": 2,
        "x_c4": [0.00, 0.02, 0.04],
        "y_c4": [0.00, 0.00, 0.00],
        "z_c4": [-0.48, -0.26, -0.04],
        "chord": [0.20, 0.19, 0.18],
        "twist": [0.0, 0.0, 0.0],
        "camber": [0.0, 0.0, 0.0],
        "roll": [0.5 * math.pi, 0.5 * math.pi, 0.5 * math.pi],
        "thick": [0.022, 0.021, 0.020],
    }
    packed_3 = pack_multifoil_surfaces([surf_main, surf_aft, surf_strut])
    for im in (0, 1, -1):
        m_c, _, ms_c, _ = eval_multifoil_and_vjp(
            runner, packed_3, 10.5, math.radians(1.2), math.radians(0.8),
            1025.0, 1.19, 9.80665, 1.20, 1e-3, 50.0, im, 0.0, -0.35, -0.10,
        )
        m_ref = np.array(solve_multifoil_vlm_grad_ref(
            packed_3, 10.5, math.radians(1.2), math.radians(0.8),
            1025.0, 1.19, 9.80665, 1.20, 1e-3, 50.0, im, 0.0, -0.35, -0.10,
        ))
        rel = float(np.max(np.abs(m_c - m_ref) / np.maximum(np.abs(m_ref), 1.0)))
        print(f"  3-surface T-foil+strut parity (img={im:+d}, {ms_c:.1f}ms): L={m_c[0]:.1f}N, Di={m_c[1]:.1f}N, Dv={m_c[2]:.1f}N, dMy/da={m_c[5]:+.1f}, max_rel={rel:.2e}")
        assert rel < 1e-11, f"3-surface oracle mismatch for img={im}: {rel:.2e}"

    # 5c. Physical downwash cross-induction: main+aft lift MUST be strictly less than L(main) + L(aft)
    p_main = pack_multifoil_surfaces([surf_main])
    p_aft = pack_multifoil_surfaces([surf_aft])
    p_both = pack_multifoil_surfaces([surf_main, surf_aft])
    l_main = float(eval_multifoil_and_vjp(runner, p_main, 10.5, 0.0, 0.0, 1025.0, 1.19, 9.80665, 1.8, 1e-3, 50.0, 1, 0.0, -0.35, -0.10)[0][0])
    l_aft = float(eval_multifoil_and_vjp(runner, p_aft, 10.5, 0.0, 0.0, 1025.0, 1.19, 9.80665, 1.8, 1e-3, 50.0, 1, 0.0, -0.35, -0.10)[0][0])
    l_both = float(eval_multifoil_and_vjp(runner, p_both, 10.5, 0.0, 0.0, 1025.0, 1.19, 9.80665, 1.8, 1e-3, 50.0, 1, 0.0, -0.35, -0.10)[0][0])
    downwash_loss = (l_main + l_aft) - l_both
    print(f"  Downwash cross-induction: L(main)={l_main:.1f}N + L(aft)={l_aft:.1f}N = {l_main+l_aft:.1f}N vs coupled {l_both:.1f}N (aft downwash loss={downwash_loss:.1f}N)")
    assert downwash_loss > 0.15 * l_aft, f"Expected substantial main-to-aft downwash loss, got {downwash_loss:.1f}N"

    # 5d. Verify analytical static pitch stability derivative `dMyDAlpha` against central FD of `pitchM` wrt `alphaInf`
    #     at both zero and non-zero leeway `betaInf` (exercising `cos(betaInf)` in `duHat`).
    eps_a = 1e-5
    a0 = math.radians(1.0)
    for b_deg in (0.0, 1.5):
        b0 = math.radians(b_deg)
        m0 = eval_multifoil_and_vjp(runner, packed_3, 10.5, a0, b0, 1025.0, 1.19, 9.80665, 1.8, 1e-3, 50.0, 1, 0.0, -0.25, -0.10)[0]
        mp = eval_multifoil_and_vjp(runner, packed_3, 10.5, a0 + eps_a, b0, 1025.0, 1.19, 9.80665, 1.8, 1e-3, 50.0, 1, 0.0, -0.25, -0.10)[0]
        mm = eval_multifoil_and_vjp(runner, packed_3, 10.5, a0 - eps_a, b0, 1025.0, 1.19, 9.80665, 1.8, 1e-3, 50.0, 1, 0.0, -0.25, -0.10)[0]
        dmy_fd = float(mp[4] - mm[4]) / (2.0 * eps_a)
        dmy_an = float(m0[5])
        rel_stab = abs(dmy_an - dmy_fd) / max(abs(dmy_fd), 1.0)
        print(f"  Static pitch stability dMy/dAlpha (beta={b_deg:.1f} deg): analytical={dmy_an:+.1f} vs FD={dmy_fd:+.1f} N*m/rad (rel_diff={rel_stab:.2e})")
        assert rel_stab < 1e-7, f"dMyDAlpha diverged from FD at beta={b_deg} deg: {dmy_an} vs {dmy_fd} ({rel_stab:.2e})"
    print("  -> Test 5 PASSED")


# ============================================================================
# Test 6 — Exhaustive Central FD vs `.vjp` Parity for `hw_vlm_grad_multifoil_f64`
# ============================================================================

def test_6_multifoil_fd_parity(runner: KernelRunner):
    print("\n=== Test 6: Exhaustive Central FD vs .vjp Parity for 3-Surface Multi-Foil (All 3 Image Modes) ===")
    surf_main = {
        "surf_id": 0, "nc": 2,
        "x_c4": [-0.04, 0.00, 0.00, -0.04],
        "y_c4": [-0.70, -0.22, 0.22, 0.70],
        "z_c4": [-0.42, -0.46, -0.46, -0.42],
        "chord": [0.16, 0.22, 0.22, 0.16],
        "twist": [math.radians(3.5), math.radians(5.0), math.radians(5.0), math.radians(3.5)],
        "camber": [0.015, 0.025, 0.025, 0.015],
        "roll": [-0.06, 0.0, 0.0, 0.06],
        "thick": [0.016, 0.024, 0.024, 0.016],
    }
    surf_aft = {
        "surf_id": 1, "nc": 2,
        "x_c4": [-1.85, -1.80, -1.85],
        "y_c4": [-0.32, 0.00, 0.32],
        "z_c4": [-0.38, -0.40, -0.38],
        "chord": [0.10, 0.13, 0.10],
        "twist": [math.radians(1.0), math.radians(1.5), math.radians(1.0)],
        "camber": [0.008, 0.012, 0.008],
        "roll": [0.0, 0.0, 0.0],
        "thick": [0.010, 0.013, 0.010],
    }
    surf_strut = {
        "surf_id": 2, "nc": 1,
        "x_c4": [0.00, 0.02, 0.04],
        "y_c4": [0.00, 0.00, 0.00],
        "z_c4": [-0.46, -0.25, -0.04],
        "chord": [0.18, 0.17, 0.16],
        "twist": [0.0, 0.0, 0.0],
        "camber": [0.0, 0.0, 0.0],
        "roll": [0.5 * math.pi, 0.5 * math.pi, 0.5 * math.pi],
        "thick": [0.020, 0.019, 0.018],
    }
    base_packed = pack_multifoil_surfaces([surf_main, surf_aft, surf_strut])
    geom_keys = ["x_c4", "y_c4", "z_c4", "chord", "twist", "camber", "roll", "thick"]
    cot = np.array([1e-3, 1.0, 1.0, 0.02, 5e-3, 1e-4, 2e-3, 200.0, 5.0], dtype=np.float64)
    eps = 1e-6

    for im in (0, 1, -1):
        m0, (g_geom, g_sc), ms_p, ms_v = eval_multifoil_and_vjp(
            runner, base_packed, 11.0, math.radians(1.2), math.radians(0.8),
            1025.0, 1.19, 9.80665, 0.85, 1e-3, 45.0, im, 0.0, -0.25, -0.10, cotangent=cot,
        )
        max_rel = 0.0
        worst = ""
        nst = base_packed["NST"]
        for gi, gkey in enumerate(geom_keys):
            for k in range(nst):
                pp = dict(base_packed); pm = dict(base_packed)
                arr_p = base_packed[gkey].copy(); arr_p[k] += eps; pp[gkey] = arr_p
                arr_m = base_packed[gkey].copy(); arr_m[k] -= eps; pm[gkey] = arr_m
                mp = eval_multifoil_and_vjp(runner, pp, 11.0, math.radians(1.2), math.radians(0.8), 1025.0, 1.19, 9.80665, 0.85, 1e-3, 45.0, im, 0.0, -0.25, -0.10)[0]
                mm = eval_multifoil_and_vjp(runner, pm, 11.0, math.radians(1.2), math.radians(0.8), 1025.0, 1.19, 9.80665, 0.85, 1e-3, 45.0, im, 0.0, -0.25, -0.10)[0]
                fd = float(np.dot(cot, mp - mm)) / (2.0 * eps)
                ad = float(g_geom[gi][k])
                rel = abs(ad - fd) / max(abs(fd), 1.0)
                if rel > max_rel:
                    max_rel = rel
                    worst = f"{gkey}[{k}] (ad={ad:+.4e}, fd={fd:+.4e})"
        print(
            f"  img={im:+d} ({8*nst} geom coords, primal={ms_p:.1f}ms, vjp={ms_v:.1f}ms, cav={m0[7]:.3e}): "
            f"max_rel={max_rel:.2e} at {worst}"
        )
        assert max_rel < 1e-5, f"Multi-foil FD mismatch for img={im}: max_rel={max_rel:.2e} at {worst}"
    print("  -> Test 6 PASSED")


# ============================================================================
# Test 7 — Constrained 3-Surface T-Foil + Stabilizer + Strut `@grad` Co-Design
# ============================================================================

def build_tfoil_craft_baseline():
    """
    Baseline high-speed racing electric hydrofoil craft cruising at `U = 18.0 m/s` (~35.0 kt)
    under a linearized free surface (`imageMode = +1`) using the exact physical seawater
    surface cavitation number `sigma_surf = (p_atm - p_vap) / q = 0.596`:
      - Main foil (`surfId = 0`): `NC = 3, NS = 10`, span `1.80 m`, depth `z = -0.50 m`
      - Aft T-foil stabilizer (`surfId = 1`): `NC = 2, NS = 6`, span `0.80 m`, `x = -2.20 m, z = -0.45 m`
      - Surface-piercing vertical strut (`surfId = 2`): `NC = 2, NS = 4`, `z = -0.50..-0.02 m`
    Intentionally untuned: uniform rectangular chord, inverse-washout tip loading, zero camber
    (causing real physical 35 kt suction-peak cavitation `-Cp_min > sigma_loc`!),
    non-zero pitch trim `My != 0`, and oversized strut chord.
    """
    ns_m = 10
    y_m = np.linspace(-0.90, 0.90, ns_m + 1)
    eta_m = y_m / 0.90
    # Fixed physical spar thickness envelope [m] (structural spar integrity preserved during opt!)
    t_m = 0.020 * (1.0 - 0.55 * np.abs(eta_m))
    surf_main = {
        "surf_id": 0, "nc": 3,
        "x_c4": -0.05 * np.abs(y_m),
        "y_c4": y_m,
        "z_c4": np.full(ns_m + 1, -0.50),
        "chord": np.full(ns_m + 1, 0.16),
        "twist": np.radians(2.8 + 4.5 * (eta_m ** 2)),  # poor tip-loaded inverse washout
        "camber": np.zeros(ns_m + 1),                    # uncambered -> strong 35 kt cavitation!
        "roll": np.zeros(ns_m + 1),
        "thick": t_m,
    }

    ns_a = 6
    y_a = np.linspace(-0.40, 0.40, ns_a + 1)
    eta_a = y_a / 0.40
    t_a = 0.011 * (1.0 - 0.45 * np.abs(eta_a))
    surf_aft = {
        "surf_id": 1, "nc": 2,
        "x_c4": np.full(ns_a + 1, -2.20),
        "y_c4": y_a,
        "z_c4": np.full(ns_a + 1, -0.45),
        "chord": np.full(ns_a + 1, 0.12),
        "twist": np.full(ns_a + 1, math.radians(-1.5)),  # untrimmed negative incidence
        "camber": np.zeros(ns_a + 1),
        "roll": np.zeros(ns_a + 1),
        "thick": t_a,
    }

    ns_s = 4
    # Offset strut root 5 mm above main-foil vortex plane z=-0.50 m so panel vortex lines never coincide at beta != 0
    z_s = np.linspace(-0.495, -0.02, ns_s + 1)
    surf_strut = {
        "surf_id": 2, "nc": 2,
        "x_c4": np.zeros(ns_s + 1),
        "y_c4": np.zeros(ns_s + 1),
        "z_c4": z_s,
        "chord": np.full(ns_s + 1, 0.26),  # oversized strut chord
        "twist": np.zeros(ns_s + 1),
        "camber": np.zeros(ns_s + 1),
        "roll": np.full(ns_s + 1, 0.5 * math.pi),
        "thick": np.full(ns_s + 1, 0.018),  # fixed structural mast thickness (18 mm)
    }
    return [surf_main, surf_aft, surf_strut]


def run_tfoil_codesign_opt(runner: KernelRunner, n_iters: int = 200):
    """Run constrained `@grad` co-design of the 3-surface T-foil craft and return full design dict."""
    u_inf = 18.0
    rho = 1025.0
    nu_cst = 1.19
    g_acc = 9.80665
    # Exact physical seawater surface cavitation number at 18.0 m/s (35.0 kt):
    #   sigma_surf = (p_atm - p_vap) / (0.5 * rho * U^2) = (101325 - 2338) / (0.5 * 1025 * 18.0^2) = 0.5961
    sigma_surf = (101325.0 - 2338.0) / (0.5 * rho * u_inf * u_inf)
    x_ref, z_ref = -0.28, -0.10  # CG 0.28 m aft of main foil c/4, 0.10 m below waterline

    surfaces = build_tfoil_craft_baseline()
    packed = pack_multifoil_surfaces(surfaces)
    sl_m = packed["surf_slices"][0]["st_slice"]
    sl_a = packed["surf_slices"][1]["st_slice"]
    sl_s = packed["surf_slices"][2]["st_slice"]

    m_init, _, _, _ = eval_multifoil_and_vjp(
        runner, packed, u_inf, 0.0, 0.0, rho, nu_cst, g_acc, sigma_surf,
        1e-3, 50.0, 1, 0.0, x_ref, z_ref,
    )
    # Match exact baseline lift so drag reduction is a strict constant-lift apples-to-apples comparison!
    l_target = float(m_init[0])
    dmy_min = 30000.0  # minimum static pitch stability dMy/dAlpha [N*m/rad]
    dtot_init = float(m_init[1] + m_init[2])
    mr_init = float(m_init[6])
    mr_cap = 0.85 * mr_init  # >= 15% structural root bending moment reduction target

    # Smooth augmented objective:
    #   J = (Di + Dv)
    #       + w_L  * ((L - L*)/L*)^2
    #       + w_My * (My / (L* * 0.5))^2
    #       + w_St * max(0, (dMy_min - dMy/da) / dMy_min)^2
    #       + w_Mr * max(0, (Mroot - Mroot_cap) / Mroot_init)^2
    #       + w_Cv * cavPen
    #       + spanwise smoothness regularization
    w_l = 1200.0 * dtot_init
    w_my = 400.0 * dtot_init
    w_st = 400.0 * dtot_init
    w_mr = 220.0 * dtot_init
    w_cv = 2.0e6

    chord = packed["chord"].copy()
    twist = packed["twist"].copy()
    camber = packed["camber"].copy()
    baseline_state = {
        "chord": chord.copy(), "twist": twist.copy(), "camber": camber.copy(),
        "metrics": m_init.copy(),
    }

    def eval_obj_and_grad(c_v, tw_v, cam_v):
        pk = dict(packed)
        pk["chord"] = c_v; pk["twist"] = tw_v; pk["camber"] = cam_v
        mv = eval_multifoil_and_vjp(
            runner, pk, u_inf, 0.0, 0.0, rho, nu_cst, g_acc, sigma_surf,
            1e-3, 50.0, 1, 0.0, x_ref, z_ref,
        )[0]
        lift, di, dv, _, my, dmy, mr, cav, _ = [float(x) for x in mv]
        el_l = (lift - l_target) / l_target
        el_my = my / (0.5 * l_target)
        el_st = max(0.0, (dmy_min - dmy) / dmy_min)
        el_mr = max(0.0, (mr - mr_cap) / mr_init)
        cot = np.array([
            2.0 * w_l * el_l / l_target,
            1.0,
            1.0,
            0.0,
            2.0 * w_my * el_my / (0.5 * l_target),
            -2.0 * w_st * el_st / dmy_min,
            2.0 * w_mr * el_mr / mr_init,
            w_cv,
            0.0,
        ], dtype=np.float64)
        _, (gg, _), _, _ = eval_multifoil_and_vjp(
            runner, pk, u_inf, 0.0, 0.0, rho, nu_cst, g_acc, sigma_surf,
            1e-3, 50.0, 1, 0.0, x_ref, z_ref, cotangent=cot, run_vjp_only=True,
        )
        gc, gtw, gcam = gg[3].copy(), gg[4].copy(), gg[5].copy()

        # Curvature smoothness regularization on main & aft wings + strut chord
        reg = 0.0
        for sl, w_c, w_t, w_m in ((sl_m, 20.0, 10.0, 300.0), (sl_a, 12.0, 8.0, 180.0)):
            for arr, g_arr, w_r in ((c_v, gc, w_c), (tw_v, gtw, w_t), (cam_v, gcam, w_m)):
                sub = arr[sl]
                d2 = sub[:-2] - 2.0 * sub[1:-1] + sub[2:]
                reg += w_r * float(np.sum(d2 * d2))
                g_sub = g_arr[sl]
                g_sub[:-2] += 2.0 * w_r * d2
                g_sub[1:-1] -= 4.0 * w_r * d2
                g_sub[2:] += 2.0 * w_r * d2
            # Enforce exact port-starboard symmetry on main & aft wings
            gc[sl] = 0.5 * (gc[sl] + gc[sl][::-1])
            gtw[sl] = 0.5 * (gtw[sl] + gtw[sl][::-1])
            gcam[sl] = 0.5 * (gcam[sl] + gcam[sl][::-1])

        # Strut: optimize chord (smooth along depth) while keeping twist=0, camber=0 symmetric
        sub_s = c_v[sl_s]
        d2s = sub_s[:-2] - 2.0 * sub_s[1:-1] + sub_s[2:]
        reg += 12.0 * float(np.sum(d2s * d2s))
        g_s = gc[sl_s]
        g_s[:-2] += 24.0 * d2s
        g_s[1:-1] -= 48.0 * d2s
        g_s[2:] += 24.0 * d2s
        gtw[sl_s] = 0.0
        gcam[sl_s] = 0.0

        loss = (di + dv) + w_l * el_l**2 + w_my * el_my**2 + w_st * el_st**2 + w_mr * el_mr**2 + w_cv * cav + reg
        return loss, mv, gc, gtw, gcam

    nst = packed["NST"]
    m_c, v_c = np.zeros(nst), np.zeros(nst)
    m_t, v_t = np.zeros(nst), np.zeros(nst)
    m_m, v_m = np.zeros(nst), np.zeros(nst)
    beta1, beta2 = 0.85, 0.99
    best_loss = float("inf")
    best_state = (chord.copy(), twist.copy(), camber.copy(), m_init.copy())
    t0 = time.perf_counter()
    for it in range(1, n_iters + 1):
        loss_it, mv_it, gc, gtw, gcam = eval_obj_and_grad(chord, twist, camber)
        if loss_it < best_loss:
            best_loss = loss_it
            best_state = (chord.copy(), twist.copy(), camber.copy(), mv_it.copy())
        lr_scale = 1.0 if it <= 110 else 0.40
        for arr, g, ma, va, lr in (
            (chord, gc, m_c, v_c, 0.0030 * lr_scale),
            (twist, gtw, m_t, v_t, 0.0040 * lr_scale),
            (camber, gcam, m_m, v_m, 0.0018 * lr_scale),
        ):
            ma[:] = beta1 * ma + (1.0 - beta1) * g
            va[:] = beta2 * va + (1.0 - beta2) * (g * g)
            m_hat = ma / (1.0 - beta1 ** it)
            v_hat = va / (1.0 - beta2 ** it)
            arr[:] -= lr * m_hat / (np.sqrt(v_hat) + 1e-12)
        # Physical manufacturing & structural thickness-ratio bounds (keep t/c <= 0.16)
        chord[sl_m] = np.clip(chord[sl_m], np.maximum(0.08, packed["thick"][sl_m] / 0.16), 0.26)
        chord[sl_a] = np.clip(chord[sl_a], np.maximum(0.06, packed["thick"][sl_a] / 0.16), 0.18)
        chord[sl_s] = np.clip(chord[sl_s], np.maximum(0.13, packed["thick"][sl_s] / 0.14), 0.28)
        twist[sl_m] = np.clip(twist[sl_m], math.radians(-3.0), math.radians(8.0))
        twist[sl_a] = np.clip(twist[sl_a], math.radians(-5.0), math.radians(6.0))
        camber[sl_m] = np.clip(camber[sl_m], 0.0, 0.05)
        camber[sl_a] = np.clip(camber[sl_a], -0.03, 0.04)

    # Check final iterate against best tracked iterate so steep penalty walls never cause late overshoot
    loss_fin, mv_fin, _, _, _ = eval_obj_and_grad(chord, twist, camber)
    if loss_fin < best_loss:
        best_state = (chord.copy(), twist.copy(), camber.copy(), mv_fin.copy())
    elapsed = time.perf_counter() - t0
    opt_packed = dict(packed)
    opt_packed["chord"], opt_packed["twist"], opt_packed["camber"], m_opt = best_state
    return {
        "u_inf": u_inf, "rho": rho, "nu_cst": nu_cst, "g_acc": g_acc,
        "sigma_surf": sigma_surf, "x_ref": x_ref, "z_ref": z_ref,
        "l_target": l_target, "dmy_min": dmy_min, "mr_cap": mr_cap,
        "elapsed_s": elapsed, "n_iters": n_iters,
        "packed_init": packed, "packed_opt": opt_packed,
        "metrics_init": m_init, "metrics_opt": m_opt,
        "baseline_state": baseline_state,
    }


def test_7_tfoil_craft_codesign(runner: KernelRunner):
    print("\n=== Test 7: Constrained 3-Surface T-Foil + Stabilizer + Strut @grad Co-Design ===")
    res = run_tfoil_codesign_opt(runner, n_iters=180)
    m0 = res["metrics_init"]
    m1 = res["metrics_opt"]
    dt0 = float(m0[1] + m0[2])
    dt1 = float(m1[1] + m1[2])
    ld0 = float(m0[0]) / dt0
    ld1 = float(m1[0]) / dt1
    drag_drop = (1.0 - dt1 / dt0) * 100.0
    mr_drop = (1.0 - float(m1[6]) / float(m0[6])) * 100.0
    pk = res["packed_opt"]
    sl_m = pk["surf_slices"][0]["st_slice"]
    sl_a = pk["surf_slices"][1]["st_slice"]
    sl_s = pk["surf_slices"][2]["st_slice"]
    taper_m = float(pk["chord"][sl_m][0] / pk["chord"][sl_m][5])
    print(
        f"  Baseline  : L={m0[0]:.1f}N, Di={m0[1]:.1f}N, Dv={m0[2]:.1f}N, Dtot={dt0:.1f}N (L/D={ld0:.2f}), "
        f"My={m0[4]:+.1f}N*m, dMy/da={m0[5]:+.0f}, Mroot={m0[6]:.1f}N*m, cav={m0[7]:.4e}"
    )
    print(
        f"  Optimized ({res['n_iters']} @grad steps, {res['elapsed_s']:.2f}s): "
        f"L={m1[0]:.1f}N ({(m1[0]-res['l_target'])/res['l_target']*100:+.2f}%), "
        f"Di={m1[1]:.1f}N, Dv={m1[2]:.1f}N, Dtot={dt1:.1f}N ({-drag_drop:+.1f}%, L/D={ld1:.2f}), "
        f"My={m1[4]:+.1f}N*m, dMy/da={m1[5]:+.0f}, Mroot={m1[6]:.1f}N*m ({-mr_drop:+.1f}%), cav={m1[7]:.4e}"
    )
    print(
        f"  Geometry  : main taper={taper_m:.2f}, main root/tip cam={pk['camber'][sl_m][5]*100:.2f}/{pk['camber'][sl_m][0]*100:.2f}%, "
        f"aft mean twist={math.degrees(float(np.mean(pk['twist'][sl_a]))):+.2f} deg, "
        f"strut mean chord={float(np.mean(pk['chord'][sl_s]))*100:.1f} cm"
    )
    assert float(m0[7]) > 1e-4, f"Baseline should have active cavitation violation, got {m0[7]}"
    assert abs(float(m1[0]) - res["l_target"]) / res["l_target"] < 0.01, f"Lift constraint missed: {m1[0]}"
    assert abs(float(m1[4])) < 20.0, f"Pitch trim constraint missed: My={m1[4]:.1f} N*m"
    assert float(m1[5]) > 0.95 * res["dmy_min"], f"Static pitch stability missed: dMy/da={m1[5]:.1f}"
    assert float(m1[7]) < 1e-5, f"Cavitation constraint missed: cavPen={m1[7]:.3e}"
    assert mr_drop > 10.0, f"Root bending moment reduction too small: {mr_drop:.1f}%"
    assert drag_drop > 15.0, f"Expected >15% total drag reduction, got {drag_drop:.1f}%"
    assert ld1 > ld0 + 3.0, f"Expected strong L/D improvement: {ld0:.2f} -> {ld1:.2f}"
    print("  -> Test 7 PASSED")


def main():
    lam_bin = find_lam_bin()
    vlm_grad_lay = os.path.join(ROOT, "lam_hullwave", "hullwave_vlm_grad.lay")
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="val_hw_vlm_grad_") as td:
        runner = KernelRunner(lam_bin, vlm_grad_lay, td, "f64", "c")
        test_1_primal_parity(runner)
        test_2_exhaustive_fd_parity(runner)
        test_3_prandtl_twist_optimization(runner)
        test_4_joint_hydro_structural_opt(runner)
        test_5_multifoil_primal_and_physics(runner)
        test_6_multifoil_fd_parity(runner)
        test_7_tfoil_craft_codesign(runner)
    print(f"\nALL HULLWAVE VLM @GRAD VALIDATION & OPTIMIZATION TESTS PASSED ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
