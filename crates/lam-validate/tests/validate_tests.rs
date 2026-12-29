use lam_rt::{Backend, Runtime};
use lam_validate::{ValidateOptions, list_suites, max_or_nan, resolve_repo_root, run_suite};

fn run_metal_benches() -> bool {
    if std::env::var("LAMX_REQUIRE_METAL").as_deref() != Ok("1") {
        return false;
    }
    Runtime::new(Backend::Metal)
        .expect("LAMX_REQUIRE_METAL=1 but Backend::Metal failed to initialize");
    true
}

#[test]
fn max_or_nan_propagates_nan() {
    assert!(max_or_nan(0.0, f64::NAN).is_nan());
    assert!(max_or_nan(f64::NAN, 0.0).is_nan());
    assert_eq!(max_or_nan(1.5, 2.5), 2.5);
}

#[test]
fn validate_hydro_m1_and_self_propulsion_and_strip() {
    let root = resolve_repo_root(None).expect("resolve repo root");
    assert!(list_suites().len() >= 4);
    let has_metal = run_metal_benches();

    for suite_id in ["hydro_m1", "self_propulsion", "strip"] {
        let bench_gpu = has_metal && matches!(suite_id, "strip" | "self_propulsion");
        let out = run_suite(
            suite_id,
            &ValidateOptions {
                repo_root: root.clone(),
                backend: Backend::Cpu,
                bench_gpu,
                json_out: None,
            },
        )
        .unwrap_or_else(|e| panic!("suite {suite_id} errored: {e}"));
        assert!(
            out.passed,
            "suite {suite_id} failed checks: {:#?}",
            out.checks
        );
        if suite_id == "strip" {
            assert!(out.json_result["journee_wigley_iv_fn020"]["points"].is_array());
            assert!(out.json_result["s175_fn0275"]["points"].is_array());
            if bench_gpu {
                assert!(out.json_result["gpu_polar_bench"]["max_gpu_vs_c99_diff"].as_f64().unwrap() < 1.0e-9);
            }
        }
        if suite_id == "self_propulsion" {
            assert!(out.json_result["jbc_case_1_5a"]["n_rps"].as_f64().is_some());
            assert!(out.json_result["actuator_disk_conservation"]["thrust_rel_err"].as_f64().unwrap() < 1.0e-12);
            if bench_gpu {
                assert!(out.json_result["gpu_disk_bench"]["max_gpu_vs_c99_diff"].as_f64().unwrap() < 1.0e-12);
            }
        }
    }
}

#[test]
fn validate_hullwave_vlm_grad_all_7_tests() {
    let root = resolve_repo_root(None).expect("resolve repo root");
    let out = run_suite(
        "hullwave_vlm_grad",
        &ValidateOptions {
            repo_root: root,
            backend: Backend::Cpu,
            bench_gpu: false,
            json_out: None,
        },
    )
    .expect("hullwave_vlm_grad run");
    assert_eq!(out.checks.len(), 7);
    assert!(out.passed, "hullwave_vlm_grad failed: {:#?}", out.checks);
}
