use lam_rt::{Backend, Runtime};
use lam_validate::{
    ValidateOptions, list_suites, max_or_nan, resolve_repo_root, resolve_repo_root_from, run_suite,
};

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

#[test]
fn resolve_repo_root_priority_symlink_and_invalid_data_dir() {
    let base = std::env::temp_dir().join(format!(
        "lam_validate_root_test_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&base);

    let make_valid_root = |p: &std::path::Path| {
        std::fs::create_dir_all(p.join("validation")).unwrap();
        std::fs::write(p.join("validation/baselines.json"), "{}\n").unwrap();
    };

    let explicit_dir = base.join("explicit");
    let data_dir = base.join("data_dir");
    let bad_data_dir = base.join("bad_data_dir");
    let real_prefix = base.join("real_prefix");
    let real_bin_dir = real_prefix.join("bin");
    let real_share = real_prefix.join("share/lamx");
    let real_exe = real_bin_dir.join("lamx");
    let empty_cwd = base.join("empty_cwd");

    make_valid_root(&explicit_dir);
    make_valid_root(&data_dir);
    make_valid_root(&real_share);
    std::fs::create_dir_all(&bad_data_dir).unwrap();
    std::fs::create_dir_all(&real_bin_dir).unwrap();
    std::fs::create_dir_all(&empty_cwd).unwrap();
    std::fs::write(&real_exe, b"bin").unwrap();

    // 1. Explicit --repo-root beats invalid LAMX_DATA_DIR
    let got = resolve_repo_root_from(
        Some(&explicit_dir),
        Some(&bad_data_dir),
        None,
        Some(&empty_cwd),
        Some(&real_exe),
        None,
    )
    .unwrap();
    assert_eq!(got, explicit_dir);

    // 2. Invalid LAMX_DATA_DIR errors immediately instead of silently falling through
    let err = resolve_repo_root_from(
        None,
        Some(&bad_data_dir),
        None,
        Some(&empty_cwd),
        Some(&real_exe),
        None,
    )
    .unwrap_err();
    assert!(
        err.contains("LAMX_DATA_DIR"),
        "expected LAMX_DATA_DIR error, got: {err}"
    );

    // 3. Valid LAMX_DATA_DIR beats exe-relative share/lamx
    let got = resolve_repo_root_from(
        None,
        Some(&data_dir),
        None,
        Some(&empty_cwd),
        Some(&real_exe),
        None,
    )
    .unwrap();
    assert_eq!(got, data_dir);

    // 4. Exe-relative ../share/lamx works directly and through a symlinked binary
    let got = resolve_repo_root_from(None, None, None, Some(&empty_cwd), Some(&real_exe), None)
        .unwrap();
    assert_eq!(got, real_share);

    #[cfg(unix)]
    {
        let link_dir = base.join("usr_local_bin");
        std::fs::create_dir_all(&link_dir).unwrap();
        let link_exe = link_dir.join("lamx");
        std::os::unix::fs::symlink(&real_exe, &link_exe).unwrap();
        let got_link =
            resolve_repo_root_from(None, None, None, Some(&empty_cwd), Some(&link_exe), None)
                .unwrap();
        assert_eq!(
            std::fs::canonicalize(got_link).unwrap(),
            std::fs::canonicalize(&real_share).unwrap()
        );
    }

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn validate_hull_cad_prop_cad_and_hullwave_grad() {
    let root = resolve_repo_root(None).expect("resolve repo root");
    assert!(list_suites().len() >= 7);
    let has_metal = run_metal_benches();

    for suite_id in ["hull_cad", "prop_cad", "hullwave_grad"] {
        let bench_gpu = has_metal && matches!(suite_id, "hull_cad" | "prop_cad");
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
    }
}

#[test]
fn validate_m1_hullwave_vlm_and_seakeeping_fsi() {
    let root = resolve_repo_root(None).expect("resolve repo root");
    assert!(list_suites().len() >= 10);
    let has_metal = run_metal_benches();

    for suite_id in ["m1", "hullwave_vlm", "seakeeping_fsi"] {
        let bench_gpu = has_metal && suite_id == "m1";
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
    }
}
