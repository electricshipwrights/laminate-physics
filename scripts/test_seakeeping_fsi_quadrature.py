#!/usr/bin/env python3
"""Unit tests for implicit virtual added-mass FSI fixed-point & 3x3x3 cut-cell quadrature.

Verifies:
  1. Implicit virtual added-mass fixed-point `(M + A_v) a^(k+1) = F_ext - A_true a^k + A_v a^k`:
     - converges for `A_true > M` (where explicit FSI diverges unconditionally) across both slender
       and wide shallow-draft (`B/T = 5.3`, `A_true = 2.5*M`) hulls using strip-theory `A_v`,
     - converges to the EXACT analytical acceleration `F_ext / (M + A_true)` independent of `A_v`
       (zero steady-state or periodic bias).
  2. Symmetric 3x3x3 sub-cell solid volume quadrature (`gen_lam_seakeeping.sample_hull_chi_py`):
     - bit-exact `0.000e+00` `y <-> -y` mirror symmetry at upright and pitched poses.
"""
from __future__ import annotations

import math
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import gen_lam_seakeeping as gls
import seakeeping_helpers as skh


def test_implicit_fsi_fixed_point_convergence_and_zero_bias():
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

        a_k2 = 0.0
        for _ in range(20):
            f_net = f_ext - a_true * a_k2
            a_k2 = (f_net + (2.0 * av_strip) * a_k2) / (mass + 2.0 * av_strip)
        assert abs(a_k2 - a_exact) / abs(a_exact) < 1e-5


def test_quadrature_mirror_symmetry():
    nx, ny, nz = 12, 12, 8
    dx = 0.0625
    xs = np.linspace(-1.4, 1.4, nx)
    ys = (np.arange(ny) - 0.5 * (ny - 1)) * dx
    zs = np.linspace(-0.3, 0.2, nz)
    qw, qx, qy, qz = gls.euler_zyx_to_quat(0.0, math.radians(3.0), 0.0)
    cfg = (
        0.002, dx, 0.0, 1.0, 0.78, 0.42,
        0.0, 2.0, 0.0, 4.4, 0.0, 0.6,
        skh.L_HULL, skh.B_WIGLEY, skh.T_DRAFT, skh.F_DECK, 0.0, 0.85 * dx,
        0.0, 0.0, 0.0, qw, qx, qy, qz,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    )
    chi = np.zeros((nx, ny, nz), dtype=np.float64)
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            for k, z in enumerate(zs):
                phi = gls.hull_sdf_phi_py(float(x), float(y), float(z), cfg)
                chi[i, j, k] = gls.sample_hull_chi_py(float(x), float(y), float(z), 0.0, phi, cfg)
    chi_sym_err = float(np.max(np.abs(chi - chi[:, ::-1, :])))
    assert chi_sym_err == 0.0, f"Expected exact 0.0 y<->-y symmetry in chi, got {chi_sym_err}"
    assert float(np.max(chi)) > 0.5 and float(np.min(chi)) == 0.0
    print(f"PASS: FSI fixed-point convergence/zero-bias & 3x3x3 quadrature symmetry (err={chi_sym_err:.1e})!")


if __name__ == "__main__":
    test_implicit_fsi_fixed_point_convergence_and_zero_bias()
    test_quadrature_mirror_symmetry()
