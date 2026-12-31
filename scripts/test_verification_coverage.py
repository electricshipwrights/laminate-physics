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
        self.assertGreaterEqual(s["total_corpora"], 25)
        self.assertGreaterEqual(s["active_kernels"], 100)
        self.assertEqual(s["active_grad_ci_covered"] + s["known_grad_ci_gaps"], s["active_grad_kernels"])
        self.assertGreaterEqual(s["active_pipelines"], 10)
        self.assertGreaterEqual(s["strong_sense_specs"], 7)
        self.assertEqual(s["known_coverage_gaps"], 0)
        # Ensure visualization-only render_two_level_sdf does not get false-positive parity credit.
        by_k = {row["kernel"]: row for row in report["kernels"]}
        self.assertFalse(by_k["render_two_level_sdf"]["parity"])
        self.assertTrue(by_k["render_two_level_sdf"]["regression_tests"])
        # Ensure local-only hullwave_grad_td @grad kernels are not falsely credited as CI @grad covered.
        self.assertFalse(by_k["hw_grad_td_evolve_f64"]["grad_ci"])
        self.assertFalse(by_k["hw_grad_td_evolve_f32"]["grad_ci"])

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

    def test_detects_missing_coverage_duplicates_baselines_mismatch_and_invalid_spec(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "stdlib"))
            os.makedirs(os.path.join(tmp, "lam_demo"))
            os.makedirs(os.path.join(tmp, "scripts"))
            os.makedirs(os.path.join(tmp, "validation", "verification"))
            os.makedirs(os.path.join(tmp, ".github", "workflows"))

            orig_gaps = cvc.KNOWN_COVERAGE_GAPS
            try:
                cvc.KNOWN_COVERAGE_GAPS = {"demo_gap_k": "Synthetic gap for monotonic-shrink check"}
                with open(os.path.join(tmp, "lam_demo", "demo.lay"), "w", encoding="utf-8") as f:
                    f.write(
                        "kernel def demo_uncovered_k[N](x: F64) -> F64 { x }\n"
                        "@grad kernel def demo_untested_grad[N](x: F64) -> F64 { x }\n"
                        "kernel def demo_gap_k[N](x: F64) -> F64 { x }\n"
                        "kernel def dup_k[N](x: F64) -> F64 { x }\n"
                        "kernel def dup_k[N](x: F64) -> F64 { x }\n"
                    )
                with open(os.path.join(tmp, "lam_demo", "BUILD.bazel"), "w", encoding="utf-8") as f:
                    f.write('lam_corpus(name = "demo", lay = "demo.lay", problems = "problems.json", has_grad = True)\n')
                # Give `demo_gap_k` a problems.json entry to verify monotonic shrink of KNOWN_COVERAGE_GAPS!
                with open(os.path.join(tmp, "lam_demo", "problems.json"), "w", encoding="utf-8") as f:
                    json.dump([{"id": "demo_gap_k", "tests": []}, {"id": "dup_k", "tests": []}], f)
                with open(os.path.join(tmp, ".github", "workflows", "ci.yml"), "w", encoding="utf-8") as f:
                    f.write("jobs: {}\n")
                shutil.copy2(
                    os.path.join(ROOT, "scripts", "scorecard_suites.py"),
                    os.path.join(tmp, "scripts", "scorecard_suites.py"),
                )
                with open(os.path.join(tmp, "validation", "baselines.json"), "w", encoding="utf-8") as f:
                    json.dump({"gates": {"G2_backend_parity_rel": 1e-6}}, f)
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
                                "acceptance_criteria": [
                                    {"metric": "err", "op": "~=", "target": "bad"},
                                    {"metric": "drift", "op": "<=", "target": 1e-11, "baselines_key": "gates.G2_backend_parity_rel"},
                                ],
                                "parity_gates": [{"kind": "c99", "op": "==", "target": 0}],
                            }
                        ],
                    }, f)

                _, failures = cvc.audit_verification_coverage(tmp)
            finally:
                cvc.KNOWN_COVERAGE_GAPS = orig_gaps
            joined = "\n".join(failures)
            self.assertIn("demo_uncovered_k", joined)
            self.assertIn("demo_untested_grad", joined)
            self.assertIn("duplicate kernel name `dup_k`", joined)
            self.assertIn("`demo_gap_k` is listed in KNOWN_COVERAGE_GAPS but now has automated test coverage", joined)
            self.assertIn("SUPERSEDED_KERNELS lists", joined)
            self.assertIn("invalid vv_category", joined)
            self.assertIn("unknown kernel `nonexistent_kernel`", joined)
            self.assertIn("missing runner `scripts/does_not_exist.py`", joined)
            self.assertIn("unregistered scorecard_suite `no_such_suite`", joined)
            self.assertIn("invalid op `~=`", joined)
            self.assertIn("non-numeric target", joined)
            self.assertIn("!= baselines.json `gates.G2_backend_parity_rel`", joined)

    def test_pipeline_detects_superseded_and_uncovered_kernels(self):
        orig_pipelines = cvc.ACTIVE_PIPELINES
        try:
            cvc.ACTIVE_PIPELINES = (
                cvc.PipelineCombo(
                    "bad_pipeline",
                    "lam_interfoam",
                    "Deliberately broken pipeline for test",
                    ("if4_sdf_prgh_poisson", "if2_sdf_mom_sst_predict"),
                    ("scripts/run_validation.py",),
                    (),
                ),
            )
            _, failures = cvc.audit_verification_coverage(ROOT)
            joined = "\n".join(failures)
            self.assertIn("active pipeline `bad_pipeline` references superseded kernel `if4_sdf_prgh_poisson`", joined)
            self.assertIn("pipeline `bad_pipeline` kernel `if2_sdf_mom_sst_predict` is not exercised", joined)
        finally:
            cvc.ACTIVE_PIPELINES = orig_pipelines

    def test_strong_sense_specs_cover_all_canonical_benchmarks(self):
        with open(os.path.join(ROOT, "validation", "verification", "specs.json"), encoding="utf-8") as f:
            specs = json.load(f)
        ids = {b["id"] for b in specs["benchmarks"]}
        for required in ("H1", "H2", "vof_swirl", "les_tgv", "hulme_1982", "mms_a2", "soln_verif_a3"):
            self.assertIn(required, ids)


if __name__ == "__main__":
    unittest.main()
