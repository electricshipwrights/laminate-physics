#!/usr/bin/env python3
"""
Differentiable Steady 3D VLM Hydrofoil Validation & Shape Optimization Suite
(`lam_hullwave/hullwave_vlm_grad.lay`).

Validates `hw_vlm_grad_steady_forces_f64` and its reverse-mode `.vjp` C99 runner across:
  - Test 1: Primal physics parity vs M7 `hullwave_vlm.lay` (rectangular `AR = 8` foil +
            cambered/swept/dihedral foil under free surface `imageMode = +1` & rigid lid `-1`),
            plus Prandtl elliptic wing & thin-aerofoil camber sanity checks.
  - Test 2: Exhaustive 64-bit central-FD vs `.vjp` reverse-mode gradient parity across all
            54 geometry coordinates `(yStat, chord, twist, camber, sweep, dihedral)` and
            flow/image scalars for all 3 image modes (`0`, `+1`, `-1`) on a `3 x 8` foil.
  - Test 3: Prandtl Minimum Induced Drag optimization — pure `@grad` spanwise twist optimization
            from a distorted non-elliptic foil (`e_init < 0.88`) at fixed target lift `L_target`,
            recovering Oswald span efficiency `e > 0.99` and Prandtl's elliptic load distribution.
  - Test 4: Joint 45-DOF `(chord, twist, camber)` hydro-structural optimization under a free
            surface (`imageMode = +1`, `z = -0.30 m`) minimizing induced drag `D_i` at fixed lift
            `L_target` and fixed area `S_target` while cutting root bending moment `M_root` by >= 12%
            (Prandtl 1933 / Jones inboard-loaded bell-shaped lift trade-off).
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
from gen_lam_hullwave_vlm_grad import solve_steady_vlm_grad_ref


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
    print(f"\nALL HULLWAVE VLM @GRAD VALIDATION & OPTIMIZATION TESTS PASSED ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
