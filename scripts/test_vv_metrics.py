#!/usr/bin/env python3
"""Unit tests for `scripts/vv_metrics.py` (Oberkampf & Trucano Eq. 16/18/22 & spectral metrics)."""
from __future__ import annotations

import json
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import vv_metrics as vvm  # noqa: E402


class TestStudentTQuantiles(unittest.TestCase):
    def test_exact_closed_forms_and_tabulated_values(self) -> None:
        # Exact Cauchy (df=1): tan(pi * (0.975 - 0.5)) = 12.706204736...
        self.assertAlmostEqual(vvm.student_t_ppf(0.975, 1), math.tan(math.pi * 0.475), places=10)
        # Exact df=2: 4.3026527299...
        self.assertAlmostEqual(vvm.student_t_ppf(0.975, 2), 4.3026527299, places=9)
        # Tabulated two-sided 95% (p=0.975) quantiles
        self.assertAlmostEqual(vvm.student_t_ppf(0.975, 3), 3.182446305, places=6)
        self.assertAlmostEqual(vvm.student_t_ppf(0.975, 5), 2.570581836, places=6)
        self.assertAlmostEqual(vvm.student_t_ppf(0.975, 10), 2.228138852, places=6)
        self.assertAlmostEqual(vvm.student_t_ppf(0.975, 30), 2.042272456, places=6)
        # Normal limit (df=inf / None)
        self.assertAlmostEqual(vvm.student_t_ppf(0.975, None), 1.959963985, places=6)
        self.assertAlmostEqual(vvm.student_t_ppf(0.975, math.inf), 1.959963985, places=6)
        # Symmetry
        self.assertAlmostEqual(vvm.student_t_ppf(0.025, 7), -vvm.student_t_ppf(0.975, 7), places=10)
        self.assertEqual(vvm.student_t_ppf(0.5, 5), 0.0)


class TestContinuousValidationMetrics(unittest.TestCase):
    def test_eq16_exact_bounds_monotonicity_and_non_cancellation(self) -> None:
        ref = [10.0, 20.0, 30.0]
        # Exact match -> V = 1.0
        self.assertAlmostEqual(vvm.metric_discrete(ref, ref), 1.0, places=12)

        # Strict monotonicity as discrepancy grows
        v_small = vvm.metric_discrete([10.5, 21.0, 31.5], ref)   # 5% err
        v_med = vvm.metric_discrete([12.0, 24.0, 36.0], ref)     # 20% err
        v_large = vvm.metric_discrete([20.0, 40.0, 60.0], ref)   # 100% err
        self.assertGreater(1.0, v_small)
        self.assertGreater(v_small, v_med)
        self.assertGreater(v_med, v_large)
        self.assertGreater(v_large, 0.0)
        self.assertAlmostEqual(v_med, 1.0 - math.tanh(0.20), places=12)

        # Non-cancellation: +20% and -20% errors MUST NOT cancel!
        v_opp = vvm.metric_discrete([12.0, 16.0], [10.0, 20.0])
        self.assertAlmostEqual(v_opp, 1.0 - math.tanh(0.20), places=12)
        self.assertLess(v_opp, 0.85)

    def test_zero_crossing_guarded_normalization(self) -> None:
        # Reference crosses zero (e.g., trim angle in deg or side force at beta=0)
        y_ref = [-2.0, 0.0, 2.0]
        y_sim = [-2.0, 0.1, 2.0]
        v = vvm.metric_discrete(y_sim, y_ref, scale_mode="pointwise_guarded")
        # Guard scale at zero crossing = 0.1 * 2.0 = 0.2 -> |0.1|/0.2 = 0.5
        expected = 1.0 - math.tanh(0.5) / 3.0
        self.assertAlmostEqual(v, expected, places=12)
        self.assertGreater(v, 0.0)
        self.assertLess(v, 1.0)

    def test_eq18_curve_integration_nonuniform_and_non_canceling(self) -> None:
        x = [0.1, 0.25, 0.6, 1.1]
        y_ref = [1.0, 2.0, 4.0, 2.0]
        # Constant +15% error everywhere -> exact integral = 1 - tanh(0.15) regardless of spacing
        y_sim_const = [1.15 * v for v in y_ref]
        self.assertAlmostEqual(vvm.metric_curve(x, y_sim_const, y_ref), 1.0 - math.tanh(0.15), places=12)

        # Alternating +15% / -15% error gives identical V (non-canceling)
        y_sim_alt = [1.15 * v if i % 2 == 0 else 0.85 * v for i, v in enumerate(y_ref)]
        self.assertAlmostEqual(vvm.metric_curve(x, y_sim_alt, y_ref), 1.0 - math.tanh(0.15), places=12)

        with self.assertRaises(ValueError):
            vvm.metric_curve([0.5, 0.5, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0])

    def test_eq22_student_t_sample_size_monotonicity_and_limit(self) -> None:
        y_sim = [10.5, 21.0]
        y_ref = [10.0, 20.0]
        std_exp = [0.5, 1.0]  # 5% 1-sigma experimental scatter
        v_eq16 = vvm.metric_discrete(y_sim, y_ref)

        ns = [2, 3, 5, 10, 30, 200, 5000]
        vs = [vvm.metric_student_t(y_sim, y_ref, std_exp=std_exp, n_replicates=n) for n in ns]
        for v_lo, v_hi in zip(vs, vs[1:]):
            self.assertLess(v_lo, v_hi)
        # Small N=2 is strongly penalized vs large N (matches exact closed-form df=1 Student-t)
        expected_n2 = 1.0 - math.tanh(0.05 + math.tan(math.pi * 0.475) * 0.05 / math.sqrt(2.0))
        self.assertAlmostEqual(vs[0], expected_n2, places=10)
        self.assertLess(vs[0], 0.6 * v_eq16)
        # Converges smoothly to Eq. (16) as N -> inf
        self.assertAlmostEqual(vs[-1], v_eq16, delta=0.002)
        self.assertAlmostEqual(
            vvm.metric_student_t(y_sim, y_ref, std_exp=std_exp, n_replicates=math.inf),
            v_eq16,
            places=12,
        )

        # Larger experimental scatter reduces V at fixed N
        v_tight = vvm.metric_student_t(y_sim, y_ref, std_exp=[0.1, 0.2], n_replicates=5)
        v_noisy = vvm.metric_student_t(y_sim, y_ref, std_exp=[1.0, 2.0], n_replicates=5)
        self.assertGreater(v_tight, v_noisy)

        # Correlated experimental bias further reduces V
        v_with_bias = vvm.metric_student_t(y_sim, y_ref, std_exp=std_exp, n_replicates=5, bias_exp=[0.5, 1.0])
        self.assertLess(v_with_bias, vs[2])

    def test_nondeterministic_ensemble_metric(self) -> None:
        samples = [9.8, 9.9, 10.0, 10.1, 10.2, 10.05, 9.95, 10.15]
        res = vvm.metric_nondeterministic(samples, y_ref=10.0)
        self.assertEqual(res["n_samples"], len(samples))
        self.assertGreater(res["v_mean"], 0.98)
        self.assertLessEqual(res["v_q025"], res["v_mean"])
        self.assertGreaterEqual(res["v_q975"], res["v_mean"])


class TestFrequencyDomainSeakeepingMetrics(unittest.TestCase):
    def test_phase_shift_invariance_vs_time_domain(self) -> None:
        # Two-component periodic wave/heave signal
        n = 128
        dt = 0.05
        t = [i * dt for i in range(n)]
        f1 = 5.0 / (n * dt)   # exact bin 5
        f2 = 11.0 / (n * dt)  # exact bin 11
        ref = [1.0 * math.cos(2.0 * math.pi * f1 * ti) + 0.35 * math.cos(2.0 * math.pi * f2 * ti) for ti in t]
        # Shift by 90 degrees (pi/2) — huge time-domain error, identical frequency-domain amplitudes & energy!
        sim_shifted = [
            1.0 * math.cos(2.0 * math.pi * f1 * ti + 0.5 * math.pi)
            + 0.35 * math.cos(2.0 * math.pi * f2 * ti + 0.8)
            for ti in t
        ]

        v_time = vvm.metric_discrete(sim_shifted, ref, scale_mode="rms")
        spec = vvm.spectral_validation_metric(sim_shifted, ref, dt)
        self.assertLess(v_time, 0.55)
        self.assertAlmostEqual(spec["v_spectral"], 1.0, places=9)
        self.assertAlmostEqual(spec["v_amp"], 1.0, places=9)
        self.assertAlmostEqual(spec["v_energy"], 1.0, places=9)
        self.assertAlmostEqual(spec["v_freq"], 1.0, places=9)

        # Amplitude error (20% underprediction) IS penalized cleanly
        sim_amp_err = [0.8 * v for v in sim_shifted]
        spec_err = vvm.spectral_validation_metric(sim_amp_err, ref, dt)
        self.assertLess(spec_err["v_spectral"], 0.92)
        self.assertLess(spec_err["v_energy"], 0.70)

    def test_rao_curve_metric_on_journee_wigley_iv(self) -> None:
        lams = [0.75, 1.0, 1.25, 1.5, 1.75, 2.0]
        efd = [0.165, 0.615, 0.905, 0.925, 0.945, 0.96]
        sim = [0.157, 0.64, 0.89, 0.94, 0.95, 0.97]
        res = vvm.rao_curve_validation_metric(lams, sim, efd, e1_rel=0.03905, n_replicates=5)
        self.assertGreater(res["v_eq18"], 0.95)
        self.assertLess(res["v_eq22"], res["v_eq18"])

    def test_scorecard_check_and_suite_helpers(self) -> None:
        c_rel = {"kind": "rel", "error": -0.10, "vv": "empirical_validation", "e1_uncert": 0.02}
        c_abs = {"kind": "abs", "error": 0.5, "reference": 2.0, "vv": "empirical_validation"}
        c_bnd = {"kind": "bound", "measured": 0.01, "vv": "code_verification", "e4_gci": 0.03}
        v_rel = vvm.check_validation_metric(c_rel)
        v_abs = vvm.check_validation_metric(c_abs)
        self.assertAlmostEqual(v_rel, 1.0 - math.tanh(0.10), places=12)
        self.assertAlmostEqual(v_abs, 1.0 - math.tanh(0.25), places=12)
        self.assertIsNone(vvm.check_validation_metric(c_bnd))

        summ = vvm.suite_validation_summary([c_rel, c_abs, c_bnd])
        self.assertEqual(summ["n_v"], 2)
        self.assertEqual(summ["n_emp_v"], 2)
        self.assertAlmostEqual(summ["v_mean"], 0.5 * (v_rel + v_abs), places=4)
        self.assertAlmostEqual(summ["e1_max_rel"], 0.02, places=6)


if __name__ == "__main__":
    unittest.main()
