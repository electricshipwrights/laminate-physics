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
fn validate_m1_and_hullwave_vlm() {
    let root = resolve_repo_root(None).expect("resolve repo root");
    assert!(list_suites().len() >= 11);
    let has_metal = run_metal_benches();

    for suite_id in ["m1", "hullwave_vlm"] {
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

#[test]
fn vv_convergence_math_matches_roache_and_roy() {
    use lam_validate::vv_convergence::analyze_3grid;
    // Exact 2nd-order sequence: u(h) = 1.0 + 2.0 * h^2 at h = 0.025, 0.05, 0.10
    let c = analyze_3grid(
        [0.10, 0.05, 0.025],
        [1.02, 1.005, 1.00125],
        2.0,
        None,
        false,
        0.25,
    )
    .expect("analyze_3grid");
    assert_eq!(c.classification, "monotone_convergent");
    assert!((c.p_observed.unwrap() - 2.0).abs() < 1.0e-10);
    assert!(c.in_asymptotic_range);
    assert!((c.u_ext_richardson - 1.0).abs() < 1.0e-12);
    assert_eq!(c.fs_used, 1.25);

    // Mixed 1st + 2nd order sequence: u(h) = 3.0 + 0.5*h - 4.0*h^2
    let u = |h: f64| 3.0 + 0.5 * h - 4.0 * h * h;
    let cm = analyze_3grid([0.025, 0.05, 0.10], [u(0.025), u(0.05), u(0.10)], 2.0, None, true, 0.25)
        .expect("analyze_3grid mixed");
    assert!((cm.u_ext_mixed - 3.0).abs() < 1.0e-10);
    assert!((cm.g1_mixed - 0.5).abs() < 1.0e-10);
    assert!((cm.g2_mixed - (-4.0)).abs() < 1.0e-10);

    // Non-uniform refinement ratio (r21 != r32): Celik generalized bisection
    // u(h) = 2.5 + 1.5 * h^1.5 at h = 0.02, 0.05 (r21=2.5), 0.10 (r32=2.0)
    let up = |h: f64| 2.5 + 1.5 * h.powf(1.5);
    let cu = analyze_3grid(
        [0.10, 0.05, 0.02],
        [up(0.10), up(0.05), up(0.02)],
        1.5,
        None,
        false,
        0.25,
    )
    .expect("analyze_3grid non-uniform");
    assert_eq!(cu.classification, "monotone_convergent");
    assert!((cu.p_observed.unwrap() - 1.5).abs() < 1.0e-6);
    assert!((cu.u_ext_richardson - 2.5).abs() < 1.0e-6);

    // Oscillatory convergence: eps21 and eps32 have opposite signs -> Fs = 3.0
    let co = analyze_3grid([0.10, 0.05, 0.025], [1.04, 0.99, 1.0025], 2.0, None, false, 0.25)
        .expect("analyze_3grid oscillatory");
    assert_eq!(co.classification, "oscillatory");
    assert_eq!(co.fs_used, 3.0);

    // Divergent sequence: |eps21| > |eps32| with same sign -> Fs = 3.0
    let cd = analyze_3grid([0.10, 0.05, 0.025], [1.0, 1.01, 1.05], 2.0, None, false, 0.25)
        .expect("analyze_3grid divergent");
    assert_eq!(cd.classification, "monotone_divergent");
    assert_eq!(cd.fs_used, 3.0);

    // Non-finite inputs must return Err (never silently pass)
    assert!(analyze_3grid([0.10, 0.05, 0.025], [1.0, f64::NAN, 1.01], 2.0, None, false, 0.25).is_err());
    assert!(analyze_3grid([0.10, f64::INFINITY, 0.025], [1.0, 1.01, 1.02], 2.0, None, false, 0.25).is_err());
}

#[test]
fn validate_solution_verification_and_mms_consistency() {
    let root = resolve_repo_root(None).expect("resolve repo root");
    assert!(list_suites().len() >= 11);

    for suite_id in ["solution_verification", "mms_consistency"] {
        let out = run_suite(
            suite_id,
            &ValidateOptions {
                repo_root: root.clone(),
                backend: Backend::Cpu,
                bench_gpu: false,
                json_out: None,
            },
        )
        .unwrap_or_else(|e| panic!("suite {suite_id} errored: {e}"));
        assert!(
            out.passed,
            "suite {suite_id} failed checks: {:#?}",
            out.checks
        );
        if suite_id == "solution_verification" {
            for k in ["hullwave", "les", "interfoam", "seakeeping"] {
                assert!(
                    out.json_result["solvers"][k]["passed"].as_bool() == Some(true),
                    "expected solvers.{k}.passed == true"
                );
            }
        }
        if suite_id == "mms_consistency" {
            for k in [
                "interfoam_proj",
                "interfoam_mom",
                "hullwave_laplace",
                "hullwave_fs_wls",
                "consistency",
            ] {
                assert!(
                    out.json_result["suites"][k].is_object(),
                    "expected suites.{k} object"
                );
            }
            assert_eq!(out.json_result["all_pass"].as_bool(), Some(true));
        }
    }
}

#[test]
fn validate_uq_ensemble_cpu_and_optional_metal() {
    let root = resolve_repo_root(None).expect("resolve repo root");
    let has_metal = run_metal_benches();
    let out = run_suite(
        "uq_ensemble",
        &ValidateOptions {
            repo_root: root,
            backend: Backend::Cpu,
            bench_gpu: has_metal,
            json_out: None,
        },
    )
    .expect("uq_ensemble run");
    assert!(out.passed, "uq_ensemble failed checks: {:#?}", out.checks);
    for bm in ["jbc_self_prop", "journee_strip"] {
        let blk = &out.json_result["benchmarks"][bm];
        assert!(blk.is_object(), "missing benchmark {bm}");
        assert!(
            blk["grad_vs_fd_max_rel_err"].as_f64().unwrap() < 1e-4,
            "{bm} grad parity too large: {:?}",
            blk["grad_vs_fd_max_rel_err"]
        );
        if has_metal {
            assert!(
                blk["gpu_vs_c99_max_diff"].as_f64().unwrap() < 1e-8,
                "{bm} Metal parity too large: {:?}",
                blk["gpu_vs_c99_max_diff"]
            );
        }
    }
}

#[test]
fn validate_stokes2_hullwave_grad_td_and_vof_swirl_smoke() {
    let root = resolve_repo_root(None).expect("resolve repo root");
    let has_metal = run_metal_benches();

    for suite_id in ["stokes2", "hullwave_grad_td"] {
        let out = run_suite(
            suite_id,
            &ValidateOptions {
                repo_root: root.clone(),
                backend: Backend::Cpu,
                bench_gpu: false,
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

    // Fast 3-resolution (16^3 -> 24^3 -> 32^3) LeVeque 3D MYC-PLIC convergence + optional Metal parity
    let (_backend, checks, res) = lam_validate::vof_swirl::run_resolutions(
        &ValidateOptions {
            repo_root: root,
            backend: if has_metal { Backend::Metal } else { Backend::Cpu },
            bench_gpu: has_metal,
            json_out: None,
        },
        &[16, 24, 32],
    )
    .expect("vof_swirl smoke run");
    assert!(
        checks.iter().all(|c| c.status == "pass"),
        "vof_swirl smoke failed checks: {checks:#?}"
    );
    let p_fit = res["convergence"]["plic_myc_wy"]["order_fit"]
        .as_f64()
        .expect("order_fit");
    assert!(p_fit >= 1.2, "expected super-linear VOF convergence order, got {p_fit}");
}

#[test]
fn validate_vlm_unsteady_and_les_tgv_smoke() {
    let root = resolve_repo_root(None).expect("resolve repo root");
    let has_metal = run_metal_benches();

    let out = run_suite(
        "vlm_unsteady",
        &ValidateOptions {
            repo_root: root.clone(),
            backend: Backend::Cpu,
            bench_gpu: has_metal,
            json_out: None,
        },
    )
    .expect("vlm_unsteady run");
    assert!(out.passed, "vlm_unsteady failed checks: {:#?}", out.checks);

    let (_backend, checks, _res) = lam_validate::les_tgv::run_smoke(&ValidateOptions {
        repo_root: root.clone(),
        backend: if has_metal { Backend::Metal } else { Backend::Cpu },
        bench_gpu: has_metal,
        json_out: None,
    })
    .expect("les_tgv smoke run");
    assert!(
        checks.iter().all(|c| c.status == "pass"),
        "les_tgv smoke failed checks: {checks:#?}"
    );

    let (_backend, lbm_checks, _res) = lam_validate::lbm_sdf::run_smoke(&ValidateOptions {
        repo_root: root.clone(),
        backend: if has_metal { Backend::Metal } else { Backend::Cpu },
        bench_gpu: has_metal,
        json_out: None,
    })
    .expect("lbm_sdf smoke run");
    assert!(
        lbm_checks.iter().all(|c| c.status == "pass"),
        "lbm_sdf smoke failed checks: {lbm_checks:#?}"
    );

    let (_backend, tandem_checks, _res) = lam_validate::les_tandem::run_smoke(&ValidateOptions {
        repo_root: root.clone(),
        backend: if has_metal { Backend::Metal } else { Backend::Cpu },
        bench_gpu: has_metal,
        json_out: None,
    })
    .expect("les_tandem smoke run");
    assert!(
        tandem_checks.iter().all(|c| c.status == "pass"),
        "les_tandem smoke failed checks: {tandem_checks:#?}"
    );

    let (_backend, hulme_checks, _res) = lam_validate::roll_hulme::run_smoke(&ValidateOptions {
        repo_root: root.clone(),
        backend: if has_metal { Backend::Metal } else { Backend::Cpu },
        bench_gpu: has_metal,
        json_out: None,
    })
    .expect("roll_hulme smoke run");
    assert!(
        hulme_checks.iter().all(|c| c.status == "pass"),
        "roll_hulme smoke failed checks: {hulme_checks:#?}"
    );

    let (_backend, cad_checks, _res) = lam_validate::cad_seakeeping::run_smoke(&ValidateOptions {
        repo_root: root.clone(),
        backend: if has_metal { Backend::Metal } else { Backend::Cpu },
        bench_gpu: has_metal,
        json_out: None,
    })
    .expect("hullwave_cad_seakeeping smoke run");
    assert!(
        cad_checks.iter().all(|c| c.status == "pass"),
        "hullwave_cad_seakeeping smoke failed checks: {cad_checks:#?}"
    );

    let (_backend, lit_checks, _res) = lam_validate::lit_potential::run_smoke(&ValidateOptions {
        repo_root: root.clone(),
        backend: if has_metal { Backend::Metal } else { Backend::Cpu },
        bench_gpu: has_metal,
        json_out: None,
    })
    .expect("lit_potential smoke run");
    assert!(
        lit_checks.iter().all(|c| c.status == "pass"),
        "lit_potential smoke failed checks: {lit_checks:#?}"
    );

    let (_backend, sdf_grid_checks, _res) = lam_validate::sdf_grid::run_smoke(&ValidateOptions {
        repo_root: root.clone(),
        backend: if has_metal { Backend::Metal } else { Backend::Cpu },
        bench_gpu: has_metal,
        json_out: None,
    })
    .expect("sdf_grid smoke run");
    assert!(
        sdf_grid_checks.iter().all(|c| c.status == "pass"),
        "sdf_grid smoke failed checks: {sdf_grid_checks:#?}"
    );

    let (_backend, local_checks, _res) = lam_validate::local_fields::run_smoke(&ValidateOptions {
        repo_root: root.clone(),
        backend: if has_metal { Backend::Metal } else { Backend::Cpu },
        bench_gpu: has_metal,
        json_out: None,
    })
    .expect("local_fields smoke run");
    assert!(
        local_checks.iter().all(|c| c.status == "pass"),
        "local_fields smoke failed checks: {local_checks:#?}"
    );

    let (_backend, u1_checks, _res) = lam_validate::u1_foil::run_smoke(&ValidateOptions {
        repo_root: root.clone(),
        backend: if has_metal { Backend::Metal } else { Backend::Cpu },
        bench_gpu: has_metal,
        json_out: None,
    })
    .expect("u1_foil smoke run");
    assert!(
        u1_checks.iter().all(|c| c.status == "pass"),
        "u1_foil smoke failed checks: {u1_checks:#?}"
    );

    let (_backend, pass2_checks, _res) = lam_validate::lit_pass2::run_smoke(&ValidateOptions {
        repo_root: root.clone(),
        backend: if has_metal { Backend::Metal } else { Backend::Cpu },
        bench_gpu: has_metal,
        json_out: None,
    })
    .expect("lit_pass2 smoke run");
    assert!(
        pass2_checks.iter().all(|c| c.status == "pass"),
        "lit_pass2 smoke failed checks: {pass2_checks:#?}"
    );

    let (_backend, sg_checks, _res) = lam_validate::stretched_grid::run_smoke(&ValidateOptions {
        repo_root: root.clone(),
        backend: if has_metal { Backend::Metal } else { Backend::Cpu },
        bench_gpu: has_metal,
        json_out: None,
    })
    .expect("stretched_grid smoke run");
    assert!(
        sg_checks.iter().all(|c| c.status == "pass"),
        "stretched_grid smoke failed checks: {sg_checks:#?}"
    );

    let (_backend, lv_checks, _res) = lam_validate::lit_viscous::run_smoke(&ValidateOptions {
        repo_root: root.clone(),
        backend: if has_metal { Backend::Metal } else { Backend::Cpu },
        bench_gpu: has_metal,
        json_out: None,
    })
    .expect("lit_viscous smoke run");
    assert!(
        lv_checks.iter().all(|c| c.status == "pass"),
        "lit_viscous smoke failed checks: {lv_checks:#?}"
    );

    let (_backend, hwc_checks, _res) = lam_validate::hullwave_coupled::run_smoke(&ValidateOptions {
        repo_root: root.clone(),
        backend: if has_metal { Backend::Metal } else { Backend::Cpu },
        bench_gpu: has_metal,
        json_out: None,
    })
    .expect("hullwave_coupled smoke run");
    assert!(
        hwc_checks.iter().all(|c| c.status == "pass"),
        "hullwave_coupled smoke failed checks: {hwc_checks:#?}"
    );

    let (_backend, hb_checks, _res) = lam_validate::hummingbird::run_smoke(&ValidateOptions {
        repo_root: root.clone(),
        backend: if has_metal { Backend::Metal } else { Backend::Cpu },
        bench_gpu: has_metal,
        json_out: None,
    })
    .expect("hummingbird smoke run");
    assert!(
        hb_checks.iter().all(|c| c.status == "pass"),
        "hummingbird smoke failed checks: {hb_checks:#?}"
    );

    let (_backend, hwsk_checks, _res) =
        lam_validate::hullwave_seakeeping::run_smoke(&ValidateOptions {
            repo_root: root.clone(),
            backend: if has_metal { Backend::Metal } else { Backend::Cpu },
            bench_gpu: has_metal,
            json_out: None,
        })
        .expect("hullwave_seakeeping smoke run");
    assert!(
        hwsk_checks.iter().all(|c| c.status == "pass"),
        "hullwave_seakeeping smoke failed checks: {hwsk_checks:#?}"
    );

    let (_backend, hwfe_checks, hwfe_res) =
        lam_validate::hullwave_foiling_efd::run_smoke(&ValidateOptions {
            repo_root: root.clone(),
            backend: if has_metal { Backend::Metal } else { Backend::Cpu },
            bench_gpu: has_metal,
            json_out: None,
        })
        .expect("hullwave_foiling_efd smoke run");
    assert!(
        hwfe_checks.iter().all(|c| c.status == "pass"),
        "hullwave_foiling_efd smoke failed checks: {hwfe_checks:#?}"
    );
    assert_eq!(
        hwfe_res["wadlin_1955"]["depths"].as_array().map(|a| a.len()),
        Some(4)
    );

    let (_backend, hwm1_checks, _res) = lam_validate::hullwave_m1::run_smoke(&ValidateOptions {
        repo_root: root.clone(),
        backend: if has_metal { Backend::Metal } else { Backend::Cpu },
        bench_gpu: has_metal,
        json_out: None,
    })
    .expect("hullwave_m1 smoke run");
    assert!(
        hwm1_checks.iter().all(|c| c.status == "pass"),
        "hullwave_m1 smoke failed checks: {hwm1_checks:#?}"
    );

    let (_backend, hwrk4_checks, _res) = lam_validate::hullwave_rk4::run_smoke(&ValidateOptions {
        repo_root: root.clone(),
        backend: if has_metal { Backend::Metal } else { Backend::Cpu },
        bench_gpu: has_metal,
        json_out: None,
    })
    .expect("hullwave_rk4 smoke run");
    assert!(
        hwrk4_checks.iter().all(|c| c.status == "pass"),
        "hullwave_rk4 smoke failed checks: {hwrk4_checks:#?}"
    );

    let (_backend, hwst_checks, _res) = lam_validate::hullwave_steady::run_smoke(&ValidateOptions {
        repo_root: root.clone(),
        backend: if has_metal { Backend::Metal } else { Backend::Cpu },
        bench_gpu: has_metal,
        json_out: None,
    })
    .expect("hullwave_steady smoke run");
    assert!(
        hwst_checks.iter().all(|c| c.status == "pass"),
        "hullwave_steady smoke failed checks: {hwst_checks:#?}"
    );

    let (_backend, hwsurf_checks, hwsurf_res) =
        lam_validate::hullwave_surface::run_smoke(&ValidateOptions {
            repo_root: root,
            backend: if has_metal { Backend::Metal } else { Backend::Cpu },
            bench_gpu: has_metal,
            json_out: None,
        })
        .expect("hullwave_surface smoke run");
    assert!(
        hwsurf_checks.iter().all(|c| c.status == "pass"),
        "hullwave_surface smoke failed checks: {hwsurf_checks:#?}"
    );
    assert_eq!(hwsurf_res["test_6_2_wls"]["n_ok"].as_u64(), hwsurf_res["test_6_2_wls"]["nq"].as_u64());
}
