#!/usr/bin/env python3
"""Unit tests for `scripts/vv_convergence.py` (3-grid Richardson/GCI & mixed 1st/2nd order extrapolation)."""
from __future__ import annotations

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vv_convergence as vc  # noqa: E402


def test_exact_second_order_uniform_ratio() -> None:
    u_exact = 2.5
    alpha = 1.6
    hs = (0.025, 0.05, 0.10)  # r = 2.0
    us = tuple(u_exact + alpha * (h ** 2) for h in hs)
    res = vc.analyze_3grid(hs, us, formal_order=2.0)
    assert res.classification == "monotone_convergent"
    assert math.isclose(res.p_observed, 2.0, rel_tol=1e-9), res.p_observed
    assert math.isclose(res.u_ext_richardson, u_exact, rel_tol=1e-12), res.u_ext_richardson
    assert math.isclose(res.u_ext_mixed, u_exact, rel_tol=1e-12), res.u_ext_mixed
    assert res.in_asymptotic_range is True
    assert math.isclose(res.asymptotic_ratio, 1.0, rel_tol=1e-9), res.asymptotic_ratio
    assert res.fs_used == 1.25
    # Exact fine-grid error is alpha * h1^2 = 0.001; GCI_21 = 1.25 * 0.001 = 0.00125
    assert math.isclose(res.gci_21_abs, 1.25 * alpha * (hs[0] ** 2), rel_tol=1e-9)
    assert res.e4_bias_abs == res.gci_21_abs
    # Input order invariance (passing coarsest -> finest must give identical result)
    res_rev = vc.analyze_3grid(hs[::-1], us[::-1], formal_order=2.0)
    assert res_rev == res
    print("  [PASS] exact 2nd-order uniform ratio: p~=2.000, exact Richardson, asymptotic ratio 1.000")


def test_non_constant_refinement_ratio() -> None:
    # r21 = 1.5, r32 = 2.0 (non-constant refinement ratio, Celik et al. 2008)
    u_exact = 10.0
    alpha = -3.0
    p_true = 1.75
    hs = (0.04, 0.06, 0.12)
    us = tuple(u_exact + alpha * (h ** p_true) for h in hs)
    res = vc.analyze_3grid(hs, us, formal_order=2.0)
    assert res.classification == "monotone_convergent"
    assert math.isclose(res.p_observed, p_true, rel_tol=1e-6), res.p_observed
    assert math.isclose(res.u_ext_richardson, u_exact, rel_tol=1e-7), res.u_ext_richardson
    assert res.in_asymptotic_range is True
    print("  [PASS] non-constant refinement ratio (r21=1.5, r32=2.0): exact observed order p~=1.750")


def test_mixed_1st_and_2nd_order_roy_eq10() -> None:
    # Oberkampf & Trucano Fig. 5 / Roy et al. Eq. 10: u(h) = u_exact + g1*h + g2*h^2
    # Coarse grid dominated by 2nd-order term, fine grid dominated by 1st-order term!
    u_exact = 1.25
    g1 = 0.05
    g2 = 1.0
    hs = (0.01, 0.02, 0.04)  # r = 2
    us = tuple(u_exact + g1 * h + g2 * (h ** 2) for h in hs)
    res = vc.analyze_3grid(hs, us, formal_order=2.0, mixed_order=True)
    assert math.isclose(res.u_ext_mixed, u_exact, rel_tol=1e-12), res.u_ext_mixed
    assert math.isclose(res.g1_mixed, g1, rel_tol=1e-10), res.g1_mixed
    assert math.isclose(res.g2_mixed, g2, rel_tol=1e-10), res.g2_mixed
    # At h1 = 0.01, |g1*h1| = 5e-4, |g2*h1^2| = 1e-4 -> 1st-order fraction = 5/6 = 0.8333
    assert math.isclose(res.mixed_first_order_frac, 5.0 / 6.0, rel_tol=1e-9)
    # True fine-grid error is 6e-4; deterministic E4 bias bound must bound it safely
    true_err = abs(us[0] - u_exact)
    assert res.e4_bias_abs >= true_err, (res.e4_bias_abs, true_err)
    print("  [PASS] Roy et al. Eq. 10 mixed 1st+2nd order: exact u_ext, g1, g2, and safe E4 bound")


def test_oscillatory_and_exact_and_2grid() -> None:
    # Oscillatory convergence must trigger conservative F_s = 3.0 and non-asymptotic flag
    res_osc = vc.analyze_3grid((0.025, 0.05, 0.10), (1.00, 1.04, 0.96), formal_order=2.0)
    assert res_osc.classification == "oscillatory"
    assert res_osc.in_asymptotic_range is False
    assert res_osc.fs_used == 3.0
    assert res_osc.e4_bias_abs >= 0.06
    assert res_osc.to_json()["classification"] == "oscillatory"

    # Exact zero-error case
    res_ex = vc.analyze_3grid((0.025, 0.05, 0.10), (3.0, 3.0, 3.0))
    assert res_ex.classification == "exact" and res_ex.e4_bias_abs == 0.0

    # 2-grid fallback and sensitivity bound
    r2 = vc.richardson_2grid(0.05, 0.10, 1.01, 1.04, formal_order=2.0)
    assert math.isclose(r2["u_ext"], 1.00, rel_tol=1e-12)
    assert math.isclose(r2["gci_abs"], 3.0 * 0.03 / 3.0, rel_tol=1e-12)
    sb = vc.sensitivity_bound(1.002, 1.000)
    assert math.isclose(sb["diff_rel"], 0.002, rel_tol=1e-12)
    print("  [PASS] oscillatory fallback (Fs=3.0), exact zero-change, 2-grid GCI, and sensitivity bound")


def main() -> int:
    test_exact_second_order_uniform_ratio()
    test_non_constant_refinement_ratio()
    test_mixed_1st_and_2nd_order_roy_eq10()
    test_oscillatory_and_exact_and_2grid()
    print("ALL vv_convergence TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
