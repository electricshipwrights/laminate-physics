use std::collections::BTreeMap;
use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

use lam_devtools::resolve_repo_root;
use lam_devtools::verification_coverage::{
    ACTIVE_PIPELINES, PipelineCombo, audit_verification_coverage,
    audit_verification_coverage_with_all_options, audit_verification_coverage_with_options,
    index_text, kernel_referenced,
};
use serde_json::{Value, json};

#[test]
fn live_repo_passes_verification_coverage_audit() {
    let root = resolve_repo_root(None).expect("resolve repo root");
    let (report, failures) = audit_verification_coverage(&root);
    assert!(
        failures.is_empty(),
        "Live repo verification coverage failures:\n{}",
        failures.join("\n")
    );
    let s = &report["summary"];
    assert!(s["total_corpora"].as_u64().unwrap() >= 25);
    assert!(s["active_kernels"].as_u64().unwrap() >= 100);
    assert_eq!(
        s["active_grad_ci_covered"].as_u64().unwrap() + s["known_grad_ci_gaps"].as_u64().unwrap(),
        s["active_grad_kernels"].as_u64().unwrap()
    );
    assert!(s["ci_grad_matrix_targets"].as_u64().unwrap() >= 13);
    assert!(s["active_pipelines"].as_u64().unwrap() >= 10);
    assert!(s["strong_sense_specs"].as_u64().unwrap() >= 7);
    assert_eq!(s["known_coverage_gaps"], json!(0));

    let by_k: BTreeMap<&str, &Value> = report["kernels"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| (row["kernel"].as_str().unwrap(), row))
        .collect();
    assert_eq!(by_k["render_two_level_sdf"]["parity"], json!(false));
    assert_eq!(by_k["render_two_level_sdf"]["regression_tests"], json!(true));
    assert_eq!(by_k["hw_grad_td_evolve_f64"]["grad_ci"], json!(false));
    assert_eq!(by_k["hw_grad_td_evolve_f32"]["grad_ci"], json!(false));
}

#[test]
fn template_matching_handles_dtype_and_stretched_prefix_stems() {
    let idx = index_text(
        "entry = f\"hw_fs_waterplane_fill_{dtype}\"\n\
         k = f\"if4_sdf_{prefix}prgh_mg\"\n\
         exact = \"k1_quad_gauss9\"\n",
    );
    assert!(kernel_referenced("hw_fs_waterplane_fill_f32", &idx));
    assert!(kernel_referenced("hw_fs_waterplane_fill_f64", &idx));
    assert!(kernel_referenced("if4_sdf_stretched_prgh_mg", &idx));
    assert!(kernel_referenced("k1_quad_gauss9", &idx));
    assert!(!kernel_referenced("unrelated_kernel_f64", &idx));
}

#[test]
fn detects_missing_coverage_duplicates_baselines_mismatch_and_invalid_spec() {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let tmp = std::env::temp_dir().join(format!("lam_vcov_test_{}_{}", std::process::id(), stamp));
    fs::create_dir_all(tmp.join("stdlib")).unwrap();
    fs::create_dir_all(tmp.join("lam_demo")).unwrap();
    fs::create_dir_all(tmp.join("scripts")).unwrap();
    fs::create_dir_all(tmp.join("validation/verification")).unwrap();
    fs::create_dir_all(tmp.join(".github/workflows")).unwrap();

    fs::write(
        tmp.join("lam_demo/demo.lay"),
        "kernel def demo_uncovered_k[N](x: F64) -> F64 { x }\n\
         @grad kernel def demo_untested_grad[N](x: F64) -> F64 { x }\n\
         kernel def demo_gap_k[N](x: F64) -> F64 { x }\n\
         kernel def dup_k[N](x: F64) -> F64 { x }\n\
         kernel def dup_k[N](x: F64) -> F64 { x }\n",
    )
    .unwrap();
    fs::write(
        tmp.join("lam_demo/BUILD.bazel"),
        r#"lam_corpus(name = "demo", lay = "demo.lay", problems = "problems.json", has_grad = True)"#,
    )
    .unwrap();
    fs::write(
        tmp.join("lam_demo/problems.json"),
        json!([{"id": "demo_gap_k", "tests": []}, {"id": "dup_k", "tests": []}]).to_string(),
    )
    .unwrap();
    fs::write(tmp.join(".github/workflows/ci.yml"), "jobs: {}\n").unwrap();
    fs::write(
        tmp.join("validation/baselines.json"),
        json!({"gates": {"G2_backend_parity_rel": 1e-6}}).to_string(),
    )
    .unwrap();
    fs::write(
        tmp.join("validation/verification/specs.json"),
        json!({
            "schema": 1,
            "spec_version": "1.0.0",
            "benchmarks": [{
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
                    {"metric": "drift", "op": "<=", "target": 1e-11, "baselines_key": "gates.G2_backend_parity_rel"}
                ],
                "parity_gates": [{"kind": "c99", "op": "==", "target": 0}]
            }]
        })
        .to_string(),
    )
    .unwrap();

    let (_, failures) = audit_verification_coverage_with_all_options(
        &tmp,
        ACTIVE_PIPELINES,
        &[("demo_gap_k", "Synthetic gap for monotonic-shrink check")],
        &[("demo_stale_superseded", "Synthetic stale superseded check")],
    );
    let joined = failures.join("\n");
    for expected in [
        "demo_uncovered_k",
        "demo_untested_grad",
        "duplicate kernel name `dup_k`",
        "`demo_gap_k` is listed in KNOWN_COVERAGE_GAPS but now has automated test coverage",
        "SUPERSEDED_KERNELS lists",
        "invalid vv_category",
        "unknown kernel `nonexistent_kernel`",
        "missing runner `scripts/does_not_exist.py`",
        "unregistered scorecard_suite `no_such_suite`",
        "invalid op `~=`",
        "non-numeric target",
        "!= baselines.json `gates.G2_backend_parity_rel`",
    ] {
        assert!(
            joined.contains(expected),
            "expected failure containing `{expected}`, got:\n{joined}"
        );
    }
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn pipeline_detects_superseded_and_uncovered_kernels() {
    let root = resolve_repo_root(None).expect("resolve repo root");
    let bad = [PipelineCombo {
        id: "bad_pipeline",
        solver: "lam_interfoam",
        description: "Deliberately broken pipeline for test",
        required_kernels: &[
            "sk4_stretched_prgh_mg",
            "if2_sdf_stretched_mom_sst_predict",
        ],
        verification_scripts: &["crates/lam-validate/src/m1.rs"],
        regression_tests: &[],
    }];
    let (_, failures) = audit_verification_coverage_with_all_options(
        &root,
        &bad,
        &[],
        &[("sk4_stretched_prgh_mg", "Synthetic superseded kernel for pipeline test")],
    );
    let joined = failures.join("\n");
    assert!(
        joined.contains("active pipeline `bad_pipeline` references superseded kernel `sk4_stretched_prgh_mg`"),
        "got:\n{joined}"
    );
    assert!(
        joined.contains("pipeline `bad_pipeline` kernel `if2_sdf_stretched_mom_sst_predict` is not exercised"),
        "got:\n{joined}"
    );
}

#[test]
fn strong_sense_specs_cover_all_canonical_benchmarks() {
    let root = resolve_repo_root(None).expect("resolve repo root");
    let raw = fs::read_to_string(root.join("validation/verification/specs.json")).unwrap();
    let specs: Value = serde_json::from_str(&raw).unwrap();
    let ids: Vec<&str> = specs["benchmarks"]
        .as_array()
        .unwrap()
        .iter()
        .map(|b| b["id"].as_str().unwrap())
        .collect();
    for req in ["H1", "H2", "vof_swirl", "les_tgv", "hulme_1982", "mms_a2", "soln_verif_a3"] {
        assert!(ids.contains(&req), "missing canonical spec `{req}`");
    }
}

#[test]
fn ci_grad_matrix_detects_missing_and_extra_targets() {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let tmp = std::env::temp_dir().join(format!("lam_vcov_grad_{}_{}", std::process::id(), stamp));
    fs::create_dir_all(tmp.join("stdlib")).unwrap();
    fs::create_dir_all(tmp.join("lam_demo")).unwrap();
    fs::create_dir_all(tmp.join("validation/verification")).unwrap();
    fs::create_dir_all(tmp.join(".github/workflows")).unwrap();

    fs::write(
        tmp.join("lam_demo/demo.lay"),
        "@grad kernel def demo_g[N](x: F64) -> F64 { x }\n",
    )
    .unwrap();
    fs::write(
        tmp.join("lam_demo/local.lay"),
        "@grad kernel def local_g[N](x: F64) -> F64 { x }\n",
    )
    .unwrap();
    fs::write(
        tmp.join("lam_demo/BUILD.bazel"),
        "lam_corpus(name = \"demo\", lay = \"demo.lay\", problems = \"problems.json\", has_grad = True)\n\
         lam_corpus(name = \"local\", lay = \"local.lay\", problems = \"problems.json\", has_grad = True, extra_tags = [\"local_only\"])\n",
    )
    .unwrap();
    fs::write(
        tmp.join("lam_demo/problems.json"),
        json!([{"id": "demo_g", "tests": []}, {"id": "local_g", "tests": []}]).to_string(),
    )
    .unwrap();
    fs::write(
        tmp.join(".github/workflows/ci.yml"),
        "jobs:\n  grad:\n    strategy:\n      matrix:\n        include:\n          - target: //lam_ghost:ghost_grad_tst\n",
    )
    .unwrap();
    fs::write(
        tmp.join("validation/verification/specs.json"),
        json!({"schema": 1, "spec_version": "1.0.0", "benchmarks": []}).to_string(),
    )
    .unwrap();

    let (report, failures) = audit_verification_coverage_with_options(&tmp, &[], &[]);
    assert_eq!(report["summary"]["ci_grad_matrix_targets"], json!(1));
    let joined = failures.join("\n");
    assert!(
        joined.contains("ci.yml @grad matrix is missing non-local_only lam_grad_test target `//lam_demo:demo_grad_test`"),
        "expected missing target failure, got:\n{joined}"
    );
    assert!(
        !joined.contains("ci.yml @grad matrix is missing non-local_only lam_grad_test target `//lam_demo:local_grad_test`"),
        "extra_tags=['local_only'] corpus should not be required in CI @grad matrix:\n{joined}"
    );
    assert!(
        joined.contains("ci.yml @grad matrix lists `//lam_ghost:ghost_grad_tst`"),
        "expected typo extra target failure, got:\n{joined}"
    );
    let _ = fs::remove_dir_all(&tmp);
}
