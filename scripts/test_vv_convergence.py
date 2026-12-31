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

    # r21 > r32: exact 1st-order u(h) = 1 + h on (0.05, 0.10, 0.12) -> |eps21| = 0.05 > |eps32| = 0.02,
    # yet still strictly monotone_convergent because |eps32|/|eps21| = 0.4 > ln(1.2)/ln(2.0) = 0.263!
    res_gt = vc.analyze_3grid((0.05, 0.10, 0.12), (1.05, 1.10, 1.12), formal_order=1.0)
    assert res_gt.classification == "monotone_convergent", res_gt.classification
    assert math.isclose(res_gt.p_observed, 1.0, rel_tol=1e-6), res_gt.p_observed
    assert res_gt.in_asymptotic_range is True and res_gt.fs_used == 1.25
    print("  [PASS] non-constant refinement ratios (r21 < r32 and r21 > r32): exact observed order & classification")


def test_asymptotic_range_and_superconvergent_clamping() -> None:
    # 1. Sub-convergent p_obs = 1.0 on formal_order = 2.0 must NOT pass the asymptotic-range check and must upgrade to Fs = 3.0!
    hs = (0.025, 0.05, 0.10)
    us_sub = tuple(2.0 + 1.0 * h for h in hs)
    res_sub = vc.analyze_3grid(hs, us_sub, formal_order=2.0)
    assert res_sub.classification == "monotone_convergent"
    assert math.isclose(res_sub.p_observed, 1.0, rel_tol=1e-9)
    assert res_sub.asymptotic_ratio < 0.75, res_sub.asymptotic_ratio
    assert res_sub.in_asymptotic_range is False
    assert res_sub.fs_used == 3.0

    # 2. Super-convergent p_obs = 2.41 on formal_order = 2.0 must cap p_used <= 2.0 and upgrade to Fs = 3.0 when outside asymp_tol!
    us_sup = (0.041743, 0.041386, 0.039486)
    res_sup = vc.analyze_3grid((0.015, 0.03, 0.06), us_sup, formal_order=2.0, scale=0.041888)
    assert res_sup.p_observed > 2.3 and res_sup.p_used == 2.0
    assert res_sup.asymptotic_ratio > 1.25 and res_sup.in_asymptotic_range is False
    assert res_sup.fs_used == 3.0
    # True error is 0.041888 - 0.041743 = 0.000145 (0.346%); capped GCI must bound it!
    assert res_sup.e4_bias_abs > (0.041888 - 0.041743)
    print("  [PASS] non-tautological asymptotic range (Fs=3.0 upgrade) and super-convergent p_used <= formal_order cap")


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

    # Opposite-sign mixed 1st+2nd order on non-constant refinement ratio (oscillatory transition!)
    hs_nc = (0.01, 0.02, 0.05)
    us_nc = tuple(1.0 + 0.2 * h - 5.0 * (h ** 2) for h in hs_nc)
    res_nc = vc.analyze_3grid(hs_nc, us_nc, formal_order=2.0, mixed_order=True)
    assert math.isclose(res_nc.u_ext_mixed, 1.0, rel_tol=1e-12), res_nc.u_ext_mixed
    assert res_nc.e4_bias_abs >= abs(us_nc[0] - 1.0)
    print("  [PASS] Roy et al. Eq. 10 mixed 1st+2nd order (uniform & non-constant oscillatory): exact u_ext and safe E4")


def test_oscillatory_and_exact_and_2grid() -> None:
    # Oscillatory convergence (uniform & non-constant r) must trigger conservative F_s = 3.0 and non-asymptotic flag
    for hs_o, us_o in (((0.025, 0.05, 0.10), (1.00, 1.04, 0.96)), ((0.02, 0.03, 0.06), (1.00, 1.03, 0.95))):
        res_osc = vc.analyze_3grid(hs_o, us_o, formal_order=2.0)
        assert res_osc.classification == "oscillatory"
        assert res_osc.in_asymptotic_range is False
        assert res_osc.fs_used == 3.0
        assert res_osc.e4_bias_abs >= 1.5 * max(abs(us_o[1] - us_o[0]), abs(us_o[2] - us_o[1]))
        assert res_osc.to_json()["classification"] == "oscillatory"

    # Chance agreement (eps21 == 0 while eps32 != 0): must NOT report exact or zero E4!
    res_chance = vc.analyze_3grid((0.025, 0.05, 0.10), (1.00, 1.00, 1.05), formal_order=2.0)
    assert res_chance.classification == "oscillatory" and res_chance.fs_used == 3.0 and res_chance.e4_bias_abs >= 0.075

    # Exact zero-error case
    res_ex = vc.analyze_3grid((0.025, 0.05, 0.10), (3.0, 3.0, 3.0))
    assert res_ex.classification == "exact" and res_ex.e4_bias_abs == 0.0

    # Input validation (NaN / non-positive formal_order)
    for bad_call in (
        lambda: vc.analyze_3grid((0.025, 0.05, 0.10), (1.0, float("nan"), 1.2)),
        lambda: vc.analyze_3grid((0.025, 0.05, 0.10), (1.0, 1.1, 1.2), formal_order=0.0),
        lambda: vc.richardson_2grid(0.05, 0.10, float("inf"), 1.0),
        lambda: vc.sensitivity_bound(float("nan"), 1.0),
    ):
        try:
            bad_call()
            raise AssertionError("expected ValueError on invalid input")
        except ValueError:
            pass

    # 2-grid fallback and sensitivity bound
    r2 = vc.richardson_2grid(0.05, 0.10, 1.01, 1.04, formal_order=2.0)
    assert math.isclose(r2["u_ext"], 1.00, rel_tol=1e-12)
    assert math.isclose(r2["gci_abs"], 3.0 * 0.03 / 3.0, rel_tol=1e-12)
    sb = vc.sensitivity_bound(1.002, 1.000)
    assert math.isclose(sb["diff_rel"], 0.002, rel_tol=1e-12)
    print("  [PASS] oscillatory (uniform/non-constant), chance-agreement, exact, input guards, 2-grid GCI, sensitivity")


def main() -> int:
    test_exact_second_order_uniform_ratio()
    test_non_constant_refinement_ratio()
    test_asymptotic_range_and_superconvergent_clamping()
    test_mixed_1st_and_2nd_order_roy_eq10()
    test_oscillatory_and_exact_and_2grid()
    print("ALL vv_convergence TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
