use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

use lam_devtools::build_sync::check_build_sync;
use lam_devtools::grad_primal_guard::{check_repo_grad_primal_safety, find_grad_primal_violations};
use lam_devtools::resolve_repo_root;

#[test]
fn live_repo_build_graph_is_in_sync() {
    let root = resolve_repo_root(None).expect("resolve repo root");
    let summary = check_build_sync(&root);
    assert!(
        summary.failures.is_empty(),
        "Bazel build-graph sync check failed:\n{}",
        summary.failures.join("\n")
    );
    assert!(summary.checked_modules >= 50);
    assert!(summary.checked_corpora >= 25);
}

#[test]
fn grad_primal_guard_synthetic_and_live_repo() {
    // 1. Synthetic self-test verifying direct, transitive, and non-kernel @grad violations
    //    are caught while forward-only kernels and comments produce zero false positives.
    let mut synth = BTreeMap::new();
    synth.insert(
        "stdlib/fake_foil.lam".to_string(),
        r#"
            package stdlib.fake_foil
            def h105Sdf2PrimalWithFoot(c, q) = q
            def h105Sdf2WithFoot(c, q) = q
            def helperSafe(c, q) = h105Sdf2WithFoot(c, q)
            def helperLeaky(c, q) = h105Sdf2PrimalWithFoot(c, q)
        "#
        .to_string(),
    );
    synth.insert(
        "stdlib/fake_foil.lay".to_string(),
        r#"
            package stdlib.fake_foil
            def sampleFoilChiViewPrimal(q) = helperLeaky(0.0, q)
            @grad
            def bad_stage_def(q) = sampleFoilChiViewPrimal(q)
        "#
        .to_string(),
    );
    synth.insert(
        "lam_fake/test.lay".to_string(),
        r#"
            package test.fake
            import stdlib.fake_foil.*

            @grad
            kernel def bad_direct(q: F64): F64 = {
              h105Sdf2PrimalWithFoot(0.0, q)
            }

            @grad
            kernel def bad_transitive(q: F64): F64 = {
              helperLeaky(0.0, q)
            }

            kernel def ok_forward_only(q: F64): F64 = {
              sampleFoilChiViewPrimal(q)
            }

            @grad
            kernel def ok_comment_and_safe(q: F64): F64 = {
              // DO NOT call h105Sdf2PrimalWithFoot or sampleFoilChiViewPrimal here!
              /* sampleTwoLevelCraftChiViewPrimal */
              helperSafe(0.0, q)
            }

            @grad
            kernel def ok_custom_vjp(q: F64): F64 = {
              h105Sdf2PrimalWithFoot(0.0, q)
            }

            grad ok_custom_vjp {
              def fwd(q: F64): (F64, F64) = (h105Sdf2PrimalWithFoot(0.0, q), q)
              def bwd(t: F64, d: F64): F64 = helperSafe(0.0, d)
            }

            @grad
            kernel def ok_calls_custom_vjp(q: F64): F64 = ok_custom_vjp(q)

            @grad
            kernel def bad_custom_bwd(q: F64): F64 = h105Sdf2PrimalWithFoot(0.0, q)

            grad bad_custom_bwd {
              def fwd(q: F64): (F64, F64) = (h105Sdf2PrimalWithFoot(0.0, q), q)
              def bwd(t: F64, d: F64): F64 = helperLeaky(0.0, d)
            }
        "#
        .to_string(),
    );
    let synth_audit = find_grad_primal_violations(&synth);
    let caught: BTreeSet<String> = synth_audit
        .violations
        .iter()
        .map(|v| v.grad_def.name.clone())
        .collect();
    let expected: BTreeSet<String> = [
        "bad_direct",
        "bad_transitive",
        "bad_stage_def",
        "bad_custom_bwd::bwd",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    assert_eq!(
        caught, expected,
        "synthetic @grad -> *Primal* guard mismatch"
    );

    // 2. Live repo scan across all stdlib/ and lam_*/ .lam & .lay files
    let root = resolve_repo_root(None).expect("resolve repo root");
    let audit = check_repo_grad_primal_safety(&root).expect("scan repo");
    assert!(
        audit.files_scanned >= 50 && audit.grad_defs >= 10 && audit.primal_defs >= 1,
        "unexpectedly small repo scan: files={}, defs={}, grad={}, primal={}",
        audit.files_scanned,
        audit.total_defs,
        audit.grad_defs,
        audit.primal_defs
    );
    assert!(
        audit.violations.is_empty(),
        "@grad -> *Primal* violations detected:\n{}",
        audit
            .violations
            .iter()
            .map(|v| format!(
                "  {}:{} -> {}",
                v.grad_def.file,
                v.grad_def.line,
                v.chain.join(" -> ")
            ))
            .collect::<Vec<_>>()
            .join("\n")
    );
}

#[test]
fn build_sync_detects_missing_dep_and_has_grad_mismatch() {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let tmp = std::env::temp_dir().join(format!("lam_build_sync_test_{}_{}", std::process::id(), stamp));
    fs::create_dir_all(tmp.join("lam_demo")).unwrap();
    fs::create_dir_all(tmp.join("scripts")).unwrap();
    fs::write(tmp.join("laminate.toml"), "").unwrap();

    fs::write(
        tmp.join("lam_demo/demo.lay"),
        "import stdlib.math.*\n@grad kernel def k1[N](x: F64) -> F64 { x }\n",
    )
    .unwrap();
    fs::write(
        tmp.join("lam_demo/BUILD.bazel"),
        r#"lam_corpus(name = "demo", lay = "demo.lay", problems = "problems.json", deps = [])"#,
    )
    .unwrap();
    fs::write(tmp.join("scripts/BUILD.bazel"), "").unwrap();
    fs::write(tmp.join("scripts/test_unregistered.py"), "").unwrap();

    let summary = check_build_sync(&tmp);
    let joined = summary.failures.join("\n");
    assert!(joined.contains("//stdlib:math"), "missing dep not caught: {joined}");
    assert!(joined.contains("has_grad=false"), "has_grad mismatch not caught: {joined}");
    assert!(
        joined.contains("test_unregistered.py"),
        "unregistered test_*.py not caught: {joined}"
    );
    let _ = fs::remove_dir_all(&tmp);
}
