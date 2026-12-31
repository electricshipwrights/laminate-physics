use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

use lam_devtools::build_sync::check_build_sync;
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
