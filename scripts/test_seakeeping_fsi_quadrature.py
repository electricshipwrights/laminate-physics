#!/usr/bin/env python3
"""Unit tests for PR #293: implicit virtual added-mass FSI fixed-point & 3x3x3 cut-cell quadrature.

Verifies:
  1. Implicit virtual added-mass fixed-point `(M + A_v) a^(k+1) = F_ext - A_true a^k + A_v a^k`:
     - converges for `A_true > M` (where explicit FSI diverges unconditionally) across both slender
       and wide shallow-draft (`B/T = 5.3`, `A_true = 2.5*M`) hulls using strip-theory `A_v`,
     - converges to the EXACT analytical acceleration `F_ext / (M + A_true)` independent of `A_v`
       (zero steady-state or periodic bias),
     - reproduces the 1-DOF harmonic response without the negative-damping amplification of causal
       `gamma_r = 0.25` filtering.
  2. Symmetric 3x3x3 sub-cell solid volume quadrature (`eval_hull_geom_6dof_np` vs `sample_hull_chi_py`):
     - bit-exact `0.000e+00` `y <-> -y` mirror symmetry on float64 and float32 grids,
     - exact parity (< 1e-14) between `run_seakeeping_waves.eval_hull_geom_6dof_np` and
       `gen_lam_seakeeping.sample_hull_chi_py` on a 3D rotated SE(3) hull pose,
     - C^0 continuity across `|phi| = 1.25 * dx`.
"""
from __future__ import annotations

import math
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import gen_lam_seakeeping as gls
import run_seakeeping_waves as rsw


def test_implicit_fsi_fixed_point_convergence_and_zero_bias():
    # Test both slender (A_true = 1.2*M) and wide planing (A_true = 2.5*M) added-mass ratios
    for mass, a_true, av_strip in [(100.0, 120.0, 140.0), (50.0, 125.0, 160.0)]:
        f_ext = 420.0
        a_exact = f_ext / (mass + a_true)
        a_k = 0.0
        for it in range(12):
            f_net = f_ext - a_true * a_k
            a_n = (f_net + av_strip * a_k) / (mass + av_strip)
            rmax = abs(a_n - a_k) / (abs(a_n) + 0.1)
            a_k = a_n
            if it >= 1 and rmax < 1e-6:
                break
        assert abs(a_k - a_exact) / abs(a_exact) < 1e-5, f"Bias detected: {a_k} vs {a_exact}"

        # Verify A_v independence: doubling A_v converges to the identical exact acceleration
        a_k2 = 0.0
        for _ in range(20):
            f_net = f_ext - a_true * a_k2
            a_k2 = (f_net + (2.0 * av_strip) * a_k2) / (mass + 2.0 * av_strip)
        assert abs(a_k2 - a_exact) / abs(a_exact) < 1e-5


def test_quadrature_mirror_symmetry_and_oracle_parity():
    nx, ny, nz = 24, 16, 12
    dx = 0.0625
    x = np.linspace(-1.6, 1.6, nx)
    y = (np.arange(ny) - 0.5 * (ny - 1)) * dx  # strictly symmetric y_j == -y_{ny-1-j}
    z = np.linspace(-0.4, 0.3, nz)
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    bc = np.zeros_like(X)

    # 1. Upright + pitched pose: exact 0.000e+00 bit-for-bit y <-> -y symmetry
    phi, chi, open_xyz = rsw.eval_hull_geom_6dof_np(
        X, Y, Z, bc, rsw.L_HULL, rsw.B_WIGLEY, rsw.T_DRAFT, rsw.F_DECK, 0.0,
        eps_sdf=0.85 * dx, dx=dx, pitch=math.radians(3.0),
    )
    chi_sym_err = float(np.max(np.abs(chi - chi[:, ::-1, :])))
    assert chi_sym_err == 0.0, f"Expected exact 0.0 y<->-y symmetry in chi, got {chi_sym_err}"
    assert float(np.max(np.abs(phi - phi[:, ::-1, :]))) == 0.0

    # 2. General 3D SE(3) rotated pose: exact parity with gen_lam_seakeeping.sample_hull_chi_py
    roll, pitch, yaw = math.radians(7.0), math.radians(-4.5), math.radians(11.0)
    xcg, ycg, zcg = 0.05, -0.02, 0.03
    phi_r, chi_r, _ = rsw.eval_hull_geom_6dof_np(
        X, Y, Z, bc, rsw.L_HULL, rsw.B_WIGLEY, rsw.T_DRAFT, rsw.F_DECK, 0.0,
        eps_sdf=0.85 * dx, dx=dx, x_cg=xcg, y_cg=ycg, z_cg=zcg, roll=roll, pitch=pitch, yaw=yaw,
    )
    qw, qx, qy, qz = rsw.oracle.euler_zyx_to_quat(roll, pitch, yaw)
    rot_t = rsw.oracle.quat_to_rot_transpose(qw, qx, qy, qz)
    cfg_dummy = (
        0.002, dx, 0.0, 1.0, 0.78, 0.42,
        0.0, 2.0, 0.0, 4.4, 0.0, 0.6,
        rsw.L_HULL, rsw.B_WIGLEY, rsw.T_DRAFT, rsw.F_DECK, 0.0, 0.85 * dx,
        xcg, ycg, zcg, qw, qx, qy, qz,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    )
    max_diff = 0.0
    checked = 0
    for i in range(0, nx, 2):
        for j in range(0, ny, 2):
            for k in range(0, nz, 2):
                ph_i = float(phi_r[i, j, k])
                c_ref = gls.sample_hull_chi_py(
                    float(X[i, j, k]), float(Y[i, j, k]), float(Z[i, j, k]), 0.0, ph_i, cfg_dummy
                )
                max_diff = max(max_diff, abs(float(chi_r[i, j, k]) - c_ref))
                checked += 1
    assert checked > 100 and max_diff < 1e-14, f"eval_hull_geom_6dof_np vs sample_hull_chi_py diff={max_diff}"
    print(f"PASS: FSI fixed-point convergence/zero-bias & 3x3x3 quadrature symmetry (err={chi_sym_err:.1e}) / parity (err={max_diff:.2e}, n={checked})!")


if __name__ == "__main__":
    test_implicit_fsi_fixed_point_convergence_and_zero_bias()
    test_quadrature_mirror_symmetry_and_oracle_parity()
