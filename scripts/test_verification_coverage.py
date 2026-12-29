#!/usr/bin/env python3
"""Unit tests for `bazel/check_verification_coverage.py` and `validation/verification/specs.json` (Issue #237)."""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "bazel"))
import check_verification_coverage as cvc  # noqa: E402


class VerificationCoverageTests(unittest.TestCase):
    def test_live_repo_passes_audit(self):
        report, failures = cvc.audit_verification_coverage(ROOT)
        self.assertEqual(failures, [], f"Live repo verification coverage failures: {failures}")
        s = report["summary"]
        self.assertGreaterEqual(s["total_corpora"], 30)
        self.assertGreaterEqual(s["active_kernels"], 250)
        self.assertEqual(s["active_grad_ci_covered"], s["active_grad_kernels"])
        self.assertGreaterEqual(s["active_pipelines"], 15)
        self.assertGreaterEqual(s["strong_sense_specs"], 13)

    def test_template_matching(self):
        idx = cvc._index_text(
            'entry = f"hw_fs_waterplane_fill_{dtype}"\n'
            'k = f"if4_sdf_{prefix}prgh_mg"\n'
            'exact = "k1_quad_gauss9"\n'
        )
        self.assertTrue(cvc._kernel_referenced("hw_fs_waterplane_fill_f32", idx))
        self.assertTrue(cvc._kernel_referenced("hw_fs_waterplane_fill_f64", idx))
        self.assertTrue(cvc._kernel_referenced("if4_sdf_stretched_prgh_mg", idx))
        self.assertTrue(cvc._kernel_referenced("k1_quad_gauss9", idx))
        self.assertFalse(cvc._kernel_referenced("unrelated_kernel_f64", idx))

    def test_detects_missing_kernel_coverage_and_invalid_spec(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Build minimal synthetic repo copy of required directories for negative testing.
            os.makedirs(os.path.join(tmp, "stdlib"))
            os.makedirs(os.path.join(tmp, "lam_demo"))
            os.makedirs(os.path.join(tmp, "scripts"))
            os.makedirs(os.path.join(tmp, "validation", "verification"))
            os.makedirs(os.path.join(tmp, ".github", "workflows"))

            with open(os.path.join(tmp, "lam_demo", "demo.lay"), "w", encoding="utf-8") as f:
                f.write(
                    "kernel def demo_uncovered_k[N](x: F64) -> F64 { x }\n"
                    "@grad kernel def demo_untested_grad[N](x: F64) -> F64 { x }\n"
                )
            with open(os.path.join(tmp, "lam_demo", "BUILD.bazel"), "w", encoding="utf-8") as f:
                f.write('lam_corpus(name = "demo", lay = "demo.lay", problems = "problems.json", has_grad = True)\n')
            with open(os.path.join(tmp, "lam_demo", "problems.json"), "w", encoding="utf-8") as f:
                f.write("[]\n")
            with open(os.path.join(tmp, ".github", "workflows", "ci.yml"), "w", encoding="utf-8") as f:
                f.write("jobs: {}\n")
            shutil.copy2(
                os.path.join(ROOT, "scripts", "scorecard_suites.py"),
                os.path.join(tmp, "scripts", "scorecard_suites.py"),
            )
            with open(os.path.join(tmp, "validation", "verification", "specs.json"), "w", encoding="utf-8") as f:
                json.dump({
                    "schema": 1,
                    "spec_version": "1.0.0",
                    "benchmarks": [
                        {
                            "id": "BAD1",
                            "title": "Bad spec",
                            "vv_category": "empirical_validation",
                            "test_role": "algorithm_verification",
                            "kernels": ["nonexistent_kernel"],
                            "runner": "scripts/does_not_exist.py",
                            "scorecard_suite": "no_such_suite",
                            "reference_type": "exact_analytic",
                            "reference_citation": "citation",
                            "frozen_inputs": {"x": 1},
                            "norm_and_comparison_rule": "L2",
                            "acceptance_criteria": [{"metric": "err", "op": "~=", "target": "bad"}],
                            "parity_gates": [{"kind": "c99", "op": "==", "target": 0}],
                        }
                    ],
                }, f)

            _, failures = cvc.audit_verification_coverage(tmp)
            joined = "\n".join(failures)
            self.assertIn("demo_uncovered_k", joined)
            self.assertIn("demo_untested_grad", joined)
            self.assertIn("invalid vv_category", joined)
            self.assertIn("unknown kernel `nonexistent_kernel`", joined)
            self.assertIn("missing runner `scripts/does_not_exist.py`", joined)
            self.assertIn("unregistered scorecard_suite `no_such_suite`", joined)
            self.assertIn("invalid op `~=`", joined)
            self.assertIn("non-numeric target", joined)

    def test_strong_sense_specs_cover_all_canonical_benchmarks(self):
        with open(os.path.join(ROOT, "validation", "verification", "specs.json"), encoding="utf-8") as f:
            specs = json.load(f)
        ids = {b["id"] for b in specs["benchmarks"]}
        for required in ("A1", "A2", "A3", "A4", "H1", "H2", "K1", "AD1", "vof_swirl", "les_tgv", "hulme_1982", "mms_a2", "soln_verif_a3"):
            self.assertIn(required, ids)


if __name__ == "__main__":
    unittest.main()
