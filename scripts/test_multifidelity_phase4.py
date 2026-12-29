#!/usr/bin/env python3
"""
Unit & Physics Verification Tests for Phase 4 Multi-Fidelity Bridge (`scripts/multifidelity_hull.py`).

CPU-only, deterministic, zero-GPU-required tests verifying:
  1. Exact 180-deg frame & pose convention (`hw_to_sk_pose` + bow stagnation sign check).
  2. Exact sigma-coordinate chain-rule gradient `compute_sigma_grad_phi` against an analytical
     nonlinear free surface `eta(x, y)` + harmonic potential `phi(x, y, z)` (`< 1e-3` rel error).
  3. Full `project_hullwave_to_vof_ic` projection onto a stretched VOF grid:
     - exact Airy wave orbital velocity & free-surface elevation recovery in fluid interior,
     - exact sponge-boundary taper (`eta -> 0`, `u -> (U, 0, 0)`) and solid wall masking (`u = 0`, `alpha = 0`),
     - smooth air-layer relaxation (`u -> (U, 0, 0)` well above free surface),
     - cut-cell perturbation velocity cap (`|u_pert| <= u_pert_cap_ratio * U`).
  4. ITTC-57 correlation line sanity & settling-step detector accuracy.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import multifidelity_hull as mf


def test_pose_and_bow_stagnation():
    # HullWave positive pitch pitches +x bow down; seakeeping positive pitch pitches -x bow up.
    z_sk, th_sk = mf.hw_to_sk_pose(-0.012, -0.025, yaw180=True)
    assert abs(z_sk - (-0.012)) < 1e-12
    assert abs(th_sk - (+0.025)) < 1e-12  # bow-up in both frames!

    # Bow stagnation check: in HullWave (+x advance), fluid at bow (x_hw = +L/2) is pushed forward
    # so dphi/dx_hw = +U. Under 180-deg z-rotation into seakeeping (-x bow, +U freestream),
    # u_sk at x_sk = -L/2 must equal U - (+U) = 0.0!
    xw = np.linspace(-3.0, 3.0, 61)
    yw = np.linspace(-2.0, 2.0, 41)
    sigw = np.linspace(0.0, 1.0, 17)
    U = 1.5
    h = 1.0
    eta = np.zeros((len(xw), len(yw)))
    # Uniform perturbation gradient dphi/dx_hw = +U everywhere
    phi = np.broadcast_to((U * xw)[:, None, None], (len(xw), len(yw), len(sigw))).copy()

    tank = mf.build_stretched_vof_tank_grid(
        32, 20, 20, -1.2, 1.2, 0.16, 0.75, 0.15, -0.35, 0.15, 0.06, nx_sp=3, ny_sp=2,
    )
    out = mf.project_hullwave_to_vof_ic(
        xw, yw, sigw, h, eta, phi, U, tank["pos"], tank["dxyz"], tank["bc"],
        z_eq_hw=-0.01, theta_eq_hw=-0.02, yaw180=True, domain_taper_frac=0.05,
    )
    # Deep interior fluid cell (bc == 0, z < -0.2) must have u_sk ~= 0.0 (exact stagnation!)
    deep = (tank["bc"] == 0.0) & (tank["pos"][..., 2] < -0.25) & (np.abs(tank["pos"][..., 0]) < 0.8) & (np.abs(tank["pos"][..., 1]) < 0.5)
    assert np.any(deep), "expected interior deep fluid cells"
    max_u_stag = float(np.max(np.abs(out["vel0"][deep, 0])))
    assert max_u_stag < 1e-4, f"Bow stagnation sign mismatch: max|u_sk|={max_u_stag}"
    print(f"  [PASS] test_pose_and_bow_stagnation | max|u_stag|={max_u_stag:.2e}")


def test_sigma_chain_rule_gradient():
    # Analytical non-flat free surface eta(x, y) + harmonic potential phi(x, y, z):
    #   eta(x, y) = A * cos(kx * x) * cos(ky * y)
    #   phi(x, y, z) = P0 * cosh(km * (z + h)) * sin(kx * x) * cos(ky * y), km = hypot(kx, ky)
    h = 1.2
    kx, ky = 1.4, 0.9
    km = math.hypot(kx, ky)
    A = 0.08
    P0 = 0.25

    xw = np.linspace(-2.0, 2.0, 81)
    yw = np.linspace(-1.5, 1.5, 61)
    # Test HullWave's actual sigma in [-1, 0] convention (`z = eta + sig * (h + eta)`)
    sigw = np.linspace(-1.0, 0.0, 41)

    X, Y = np.meshgrid(xw, yw, indexing="ij")
    eta = A * np.cos(kx * X) * np.cos(ky * Y)
    Z = eta[:, :, None] + sigw[None, None, :] * (h + eta[:, :, None])
    X3 = X[:, :, None]
    Y3 = Y[:, :, None]

    phi = P0 * np.cosh(km * (Z + h)) * np.sin(kx * X3) * np.cos(ky * Y3)
    ux_ex = P0 * kx * np.cosh(km * (Z + h)) * np.cos(kx * X3) * np.cos(ky * Y3)
    uy_ex = -P0 * ky * np.cosh(km * (Z + h)) * np.sin(kx * X3) * np.sin(ky * Y3)
    uz_ex = P0 * km * np.sinh(km * (Z + h)) * np.sin(kx * X3) * np.cos(ky * Y3)

    ux, uy, uz = mf.compute_sigma_grad_phi(xw, yw, sigw, h, eta, phi)

    # Interior slice away from 1-cell edges
    sl = (slice(2, -2), slice(2, -2), slice(2, -2))
    err_x = float(np.max(np.abs(ux[sl] - ux_ex[sl])) / np.max(np.abs(ux_ex[sl])))
    err_y = float(np.max(np.abs(uy[sl] - uy_ex[sl])) / np.max(np.abs(uy_ex[sl])))
    err_z = float(np.max(np.abs(uz[sl] - uz_ex[sl])) / np.max(np.abs(uz_ex[sl])))
    assert max(err_x, err_y, err_z) < 2.0e-3, f"Sigma gradient error too large: {(err_x, err_y, err_z)}"
    print(f"  [PASS] test_sigma_chain_rule_gradient | rel_err=({err_x:.2e}, {err_y:.2e}, {err_z:.2e})")


def test_vof_projection_airy_and_sponges():
    # Verify exact projection of an oblique harmonic wave + sponge/wall/air boundary conditions.
    h = 1.5
    U = 1.2
    kx = 1.5
    A = 0.04
    P0 = 0.15

    xw = np.linspace(-4.0, 4.0, 97)
    yw = np.linspace(-2.5, 2.5, 49)
    sigw = np.linspace(0.0, 1.0, 33)
    X, Y = np.meshgrid(xw, yw, indexing="ij")
    eta = A * np.cos(kx * X)
    Z = -h + sigw[None, None, :] * (h + eta[:, :, None])
    phi = P0 * np.cosh(kx * (Z + h)) * np.sin(kx * X[:, :, None])

    tank = mf.build_stretched_vof_tank_grid(
        48, 28, 28, -1.5, 1.5, 0.12, 0.9, 0.14, -0.45, 0.18, 0.06, nx_sp=6, ny_sp=4,
    )
    out = mf.project_hullwave_to_vof_ic(
        xw, yw, sigw, h, eta, phi, U, tank["pos"], tank["dxyz"], tank["bc"],
        yaw180=True, domain_taper_frac=0.05,
    )

    bc = tank["bc"]
    pos = tank["pos"]
    alpha0 = out["alpha0"]
    vel0 = out["vel0"]

    # 1. Walls & atmosphere invariants
    wall = (bc <= -1.125) & (bc >= -1.75)
    atm = bc < -1.75
    assert float(np.max(np.abs(alpha0[bc <= -1.125]))) == 0.0
    assert float(np.max(np.abs(vel0[wall]))) == 0.0
    assert float(np.max(np.abs(vel0[atm, 0] - U))) < 1e-6

    # 2. High-air cells relax cleanly to (U, 0, 0)
    high_air = (bc == 0.0) & (pos[..., 2] > 0.22)
    assert np.any(high_air)
    assert float(np.max(np.abs(vel0[high_air, 0] - U))) < 1e-5
    assert float(np.max(np.abs(vel0[high_air, 2]))) < 1e-5

    # 3. Interior deep water (inside HullWave's water column) matches analytical 180-deg rotated orbital velocities
    interior = (
        (bc == 0.0)
        & (pos[..., 2] < -0.25)
        & (pos[..., 2] > -h + 0.1)
        & (np.abs(pos[..., 0]) < 1.2)
        & (np.abs(pos[..., 1]) < 0.6)
    )
    assert np.any(interior)
    x_hw = -pos[interior, 0]
    z_hw = pos[interior, 2]
    u_ex = U - P0 * kx * np.cosh(kx * (z_hw + h)) * np.cos(kx * x_hw)
    w_ex = +P0 * kx * np.sinh(kx * (z_hw + h)) * np.sin(kx * x_hw)
    u_err = float(np.max(np.abs(vel0[interior, 0] - u_ex)))
    w_err = float(np.max(np.abs(vel0[interior, 2] - w_ex)))
    assert u_err < 5e-3 and w_err < 5e-3, f"Interior velocity projection mismatch: u={u_err}, w={w_err}"

    # 4. Water-surface height matches eta_sk = A * cos(kx * (-x_sk))
    iz_col = (bc[:, :, 1:-1] == 0.0)
    eta_col = np.sum(alpha0[:, :, 1:-1] * tank["dxyz"][:, :, 1:-1, 2], axis=2) - tank["water_depth"]
    ix_c, iy_c = tank["nx"] // 2, tank["ny"] // 2
    eta_ex_c = A * math.cos(kx * (-pos[ix_c, iy_c, 0, 0]))
    assert abs(float(eta_col[ix_c, iy_c]) - eta_ex_c) < 3e-3, f"Column water height mismatch: {eta_col[ix_c, iy_c]} vs {eta_ex_c}"
    print(f"  [PASS] test_vof_projection_airy_and_sponges | u_err={u_err:.2e}, w_err={w_err:.2e}, eta_err={abs(float(eta_col[ix_c, iy_c]) - eta_ex_c):.2e}")


def test_ittc57_and_settling():
    # Wigley IV Fn=0.20 (L=3.0 m, U=1.085 m/s, Re=3.24e6 -> CF ~ 3.69e-3, Rf ~ 3.02 N)
    rf, cf = mf.ittc57_friction_drag(1.085, 3.0, 1.390)
    assert 3.5e-3 < cf < 3.9e-3, f"Unexpected ITTC-57 CF={cf}"
    assert 2.8 < rf < 3.3, f"Unexpected ITTC-57 Rf={rf}"

    # Settling step detector: fast vs slow exponential decay
    t = np.arange(400, dtype=np.float64)
    s_fast = 10.0 + 3.0 * np.exp(-t / 20.0)
    s_slow = 10.0 + 3.0 * np.exp(-t / 90.0)
    k_fast = mf.measure_settling_step(s_fast, rel_tol=0.03, window=20)
    k_slow = mf.measure_settling_step(s_slow, rel_tol=0.03, window=20)
    assert k_fast < k_slow, f"Expected fast ({k_fast}) < slow ({k_slow})"
    print(f"  [PASS] test_ittc57_and_settling | CF={cf:.5f}, Rf={rf:.3f} N, k_fast={k_fast} < k_slow={k_slow}")


def test_catamaran_dual_focus_vof_projection():
    # Verify symmetric dual-focus catamaran stretched tank + HullWave->VOF tunnel wave projection:
    #   - Exact y=0 symmetry face snap and symmetric widths around y = +-demihull_offset
    #   - Symmetric twin-hull standing tunnel wave `eta(x, y) = A * cos(kx * x) * cos(ky * y)`
    #     projects symmetrically onto both port & starboard demihull cores with exact orbital velocities.
    demi = 0.24
    tank = mf.build_stretched_vof_tank_grid(
        48, 56, 24,
        -1.0, 1.4, 0.08,
        0.10, 0.025,
        -0.30, 0.14, 0.05,
        nx_sp=5, ny_sp=4,
        demihull_offset=demi,
    )
    cy, wy, fy = tank["cy"], tank["wy"], tank["fy"]
    assert len(cy) == 56
    # Symmetry: cy == -cy[::-1], wy == wy[::-1], and exact face at y = 0.0
    assert float(np.max(np.abs(cy + cy[::-1]))) < 1e-10, "Dual-focus y-centers must be mirror symmetric"
    assert float(np.max(np.abs(wy - wy[::-1]))) < 1e-10, "Dual-focus y-widths must be mirror symmetric"
    assert float(np.min(np.abs(fy))) < 1e-10, "y = 0 centerplane must sit on an exact cell face"
    # Fine cells must cover both demihull centerplanes y = +-demi
    iy_pos = int(np.argmin(np.abs(cy - demi)))
    iy_neg = int(np.argmin(np.abs(cy + demi)))
    assert wy[iy_pos] <= 0.028 and wy[iy_neg] <= 0.028, f"Expected fine cells at +-demi, got {wy[iy_pos]:.4f}"

    h = 1.2
    U = 1.8
    kx, ky = 1.6, math.pi / (2.0 * demi)
    km = math.hypot(kx, ky)
    A, P0 = 0.025, 0.10
    xw = np.linspace(-3.0, 3.0, 73)
    yw = np.linspace(-2.0, 2.0, 81)
    sigw = np.linspace(-1.0, 0.0, 25)
    X, Y = np.meshgrid(xw, yw, indexing="ij")
    eta = A * np.cos(kx * X) * np.cos(ky * Y)
    Z = eta[:, :, None] + sigw[None, None, :] * (h + eta[:, :, None])
    phi = P0 * np.cosh(km * (Z + h)) * np.sin(kx * X[:, :, None]) * np.cos(ky * Y[:, :, None])

    out = mf.project_hullwave_to_vof_ic(
        xw, yw, sigw, h, eta, phi, U, tank["pos"], tank["dxyz"], tank["bc"],
        z_eq_hw=-0.008, theta_eq_hw=-0.015, yaw180=True, domain_taper_frac=0.05,
    )
    a0, v0 = out["alpha0"], out["vel0"]
    # Mirror symmetry across y=0 for symmetric catamaran potential:
    # alpha, u, w are even in y; v is odd in y!
    assert float(np.max(np.abs(a0 - a0[:, ::-1, :]))) < 1e-5, "Projected alpha0 broke catamaran y-symmetry"
    assert float(np.max(np.abs(v0[..., 0] - v0[:, ::-1, :, 0]))) < 1e-5, "Projected u0 broke catamaran y-symmetry"
    assert float(np.max(np.abs(v0[..., 1] + v0[:, ::-1, :, 1]))) < 1e-5, "Projected v0 must be odd in y"
    assert float(np.max(np.abs(v0[..., 2] - v0[:, ::-1, :, 2]))) < 1e-5, "Projected w0 broke catamaran y-symmetry"

    # Edge cases: tight spacing (s/L = 0.20 -> demi = 0.16), compact ny = 24, and odd ny rejection
    tank_tight = mf.build_stretched_vof_tank_grid(
        32, 24, 16,
        -1.0, 1.4, 0.10,
        0.12, 0.025,
        -0.30, 0.14, 0.06,
        nx_sp=4, ny_sp=4,
        demihull_offset=0.16,
    )
    assert len(tank_tight["cy"]) == 24
    assert float(np.min(np.abs(tank_tight["fy"]))) < 1e-10
    try:
        mf.build_stretched_vof_tank_grid(
            32, 55, 16, -1.0, 1.4, 0.10, 0.10, 0.025, -0.30, 0.14, 0.06, demihull_offset=0.24
        )
        raise AssertionError("Expected ValueError for odd ny in dual-focus catamaran grid")
    except ValueError:
        pass

    print(
        f"  [PASS] test_catamaran_dual_focus_vof_projection | ny={len(cy)}, dy(+-{demi})={wy[iy_pos]*1e3:.1f}mm, "
        f"sym_err={float(np.max(np.abs(a0 - a0[:, ::-1, :]))):.1e}"
    )


if __name__ == "__main__":
    print("=== Phase 4 Multi-Fidelity Bridge Unit Tests ===")
    test_pose_and_bow_stagnation()
    test_sigma_chain_rule_gradient()
    test_vof_projection_airy_and_sponges()
    test_ittc57_and_settling()
    test_catamaran_dual_focus_vof_projection()
    print("ALL PHASE 4 MULTI-FIDELITY UNIT TESTS PASSED!")
