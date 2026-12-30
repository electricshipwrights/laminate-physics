#!/usr/bin/env python3
"""Unit tests for `scripts/vv_uq_ensemble.py` (LHS, `@grad` sensitivity ranking, $E_1$ schema)."""
from __future__ import annotations

import glob
import json
import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import vv_uq_ensemble as uq  # noqa: E402


class TestNormPpfAndParams(unittest.TestCase):
    def test_norm_ppf_symmetry_and_quantiles(self) -> None:
        self.assertAlmostEqual(uq.norm_ppf(0.5), 0.0, places=12)
        self.assertAlmostEqual(uq.norm_ppf(0.975), 1.9599639845, places=6)
        self.assertAlmostEqual(uq.norm_ppf(0.025), -1.9599639845, places=6)
        self.assertAlmostEqual(uq.norm_ppf(0.841344746), 1.0, places=6)
        self.assertAlmostEqual(uq.norm_ppf(0.001), -uq.norm_ppf(0.999), places=9)
        with self.assertRaises(ValueError):
            uq.norm_ppf(0.0)
        with self.assertRaises(ValueError):
            uq.norm_ppf(1.0)

    def test_input_param_validation(self) -> None:
        with self.assertRaises(ValueError):
            uq.InputParam("x", "beta", 1.0, 2.0)
        with self.assertRaises(ValueError):
            uq.InputParam("x", "normal", 1.0, -0.1)
        with self.assertRaises(ValueError):
            uq.InputParam("x", "uniform", 2.0, 1.0)
        with self.assertRaises(ValueError):
            uq.InputParam("x", "lognormal", -1.0, 0.1)

        p_u = uq.InputParam("u", "uniform", 2.0, 8.0)
        self.assertAlmostEqual(p_u.nominal, 5.0)
        self.assertAlmostEqual(p_u.std, 6.0 / math.sqrt(12.0))

        p_ln = uq.InputParam("ln", "lognormal", 10.0, 0.2)
        self.assertAlmostEqual(p_ln.nominal, 10.0)
        self.assertAlmostEqual(p_ln.std, 2.0)


class TestLatinHypercube(unittest.TestCase):
    def test_stratification_and_reproducibility(self) -> None:
        params = [
            uq.InputParam("u", "uniform", 0.0, 1.0),
            uq.InputParam("n", "normal", 10.0, 2.0),
            uq.InputParam("ln", "lognormal", 5.0, 0.15),
        ]
        n = 64
        X1 = uq.latin_hypercube_sample(params, n, seed=1234)
        X2 = uq.latin_hypercube_sample(params, n, seed=1234)
        np.testing.assert_array_equal(X1, X2)
        self.assertEqual(X1.shape, (n, 3))

        # Exact one-sample-per-stratum property on uniform(0, 1) column
        bins = np.floor(X1[:, 0] * n).astype(int)
        self.assertEqual(sorted(bins.tolist()), list(range(n)))

        # Sample mean and std closely match analytical moments
        self.assertAlmostEqual(float(np.mean(X1[:, 1])), 10.0, delta=0.15)
        self.assertAlmostEqual(float(np.std(X1[:, 1], ddof=1)), 2.0, delta=0.15)
        self.assertAlmostEqual(float(np.mean(X1[:, 2])), 5.0, delta=0.15)
        self.assertTrue(np.all(X1[:, 2] > 0.0))


class TestSensitivityAndValidationMetric(unittest.TestCase):
    def test_first_order_ranking_and_spearman(self) -> None:
        # y = 3*x1 - 0.5*x2 + 0.1*x3^2 with sigmas (1.0, 2.0, 0.5)
        # V1 = (3*1)^2 = 9, V2 = (-0.5*2)^2 = 1, V3 = (0.2*1*0.5)^2 = 0.01
        params = [
            uq.InputParam("x1", "normal", 0.0, 1.0),
            uq.InputParam("x2", "normal", 0.0, 2.0),
            uq.InputParam("x3", "normal", 1.0, 0.5),
        ]
        X = uq.latin_hypercube_sample(params, 256, seed=7)
        y = 3.0 * X[:, 0] - 0.5 * X[:, 1] + 0.1 * (X[:, 2] ** 2)
        grads = {"x1": 3.0, "x2": -0.5, "x3": 0.2}
        ranking = uq.rank_sensitivities_first_order(grads, params, X, y)

        self.assertEqual([r["param"] for r in ranking], ["x1", "x2", "x3"])
        self.assertAlmostEqual(sum(r["var_share"] for r in ranking), 1.0, places=4)
        self.assertAlmostEqual(ranking[0]["var_share"], 9.0 / 10.01, places=4)
        self.assertGreater(ranking[0]["spearman_rho"], 0.85)
        self.assertLess(ranking[1]["spearman_rho"], -0.15)

        ens = uq.summarize_ensemble(y)
        self.assertAlmostEqual(ens["std"], math.sqrt(10.01), delta=0.25)

    def test_validation_metric_quadrature(self) -> None:
        ens = uq.summarize_ensemble(np.linspace(9.6, 10.4, 101))
        vm = uq.validation_metric(ens, efd_value=10.2, e1_abs=0.3, e4_abs=0.4, nominal=10.0)
        expected_u_val = math.hypot(ens["ci95_half"], math.hypot(0.3, 0.4))
        self.assertAlmostEqual(vm["u_val_95"], expected_u_val, places=12)
        self.assertAlmostEqual(vm["err_abs"], -0.2, places=12)
        self.assertTrue(vm["within_u_val"])
        self.assertAlmostEqual(vm["e1_rel"], 0.3 / 10.2, places=12)


class TestE1SchemaValidator(unittest.TestCase):
    def test_valid_and_invalid_e1_blocks(self) -> None:
        good = {
            "experimental_uncertainty": {
                "schema": 1,
                "confidence_level": 0.95,
                "quantities": {
                    "CT": {
                        "random_rel": 0.006,
                        "bias_rel": 0.008,
                        "combined_rel": 0.010,
                        "n_replicates": 5,
                        "source_note": "ITTC 7.5-02-02-02",
                    }
                },
                "source_note": "Benchmark facility uncertainty report.",
            }
        }
        self.assertEqual(uq.validate_e1_block(good, "good.json"), [])

        bad_rss = {
            "experimental_uncertainty": {
                "schema": 1,
                "confidence_level": 0.95,
                "quantities": {
                    "CT": {
                        "random_rel": 0.006,
                        "bias_rel": 0.008,
                        "combined_rel": 0.050,  # inconsistent with hypot(0.006, 0.008) = 0.01
                        "n_replicates": 5,
                        "source_note": "bad rss",
                    }
                },
                "source_note": "bad",
            }
        }
        probs = uq.validate_e1_block(bad_rss, "bad.json")
        self.assertTrue(any("inconsistent with hypot" in p for p in probs))

        # Tight 1e-6 floor catches zero combined_abs even for small absolute uncertainties (~1e-3).
        bad_small = {
            "experimental_uncertainty": {
                "schema": 1,
                "confidence_level": 0.95,
                "quantities": {
                    "CD": {
                        "random_abs": 0.0007,
                        "bias_abs": 0.0006,
                        "combined_abs": 0.0,
                        "n_replicates": True,  # bool must be rejected
                        "source_note": "small abs check",
                    }
                },
                "source_note": "small",
            }
        }
        small_probs = "\n".join(uq.validate_e1_block(bad_small, "small.json"))
        self.assertIn("inconsistent with hypot", small_probs)
        self.assertIn("n_replicates", small_probs)

        # NaN/inf rejected in InputParam
        with self.assertRaises(ValueError):
            uq.InputParam("x", "normal", float("nan"), 1.0)
        with self.assertRaises(ValueError):
            uq.InputParam("x", "normal", 1.0, float("inf"))

    def test_repo_literature_e1_coverage_and_validity(self) -> None:
        lit_dir = os.path.join(uq.ROOT, "validation", "literature")
        if not os.path.isdir(lit_dir):
            self.skipTest("validation/literature not staged in this test environment")
        lit_files = sorted(glob.glob(os.path.join(lit_dir, "*.json")))
        populated = 0
        all_problems: list[str] = []
        for path in lit_files:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            if "experimental_uncertainty" in data:
                populated += 1
                all_problems.extend(uq.validate_e1_block(data, os.path.basename(path)))
        self.assertEqual(all_problems, [], f"Invalid experimental_uncertainty blocks: {all_problems}")
        self.assertGreaterEqual(populated, 8, f"Expected >= 8 EFD datasets with experimental_uncertainty, found {populated}")


if __name__ == "__main__":
    unittest.main()
