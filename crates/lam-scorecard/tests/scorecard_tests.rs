//! Pure-Rust scorecard test suite (1-to-1 port of `scripts/test_scorecard.py` plus live parity).

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use lam_scorecard::engine::{
    BASELINES, CALIBRATION_MANIFEST, Config, MAX_TAIL_LINES, RUNS_DIR, SCHEMA, SCORECARD_JSON,
    SCORECARD_HTML, SCORECARD_MD, baseline_sections, build_scorecard, closure_comparison,
    cmd_check, cmd_render, render_html,
    cmd_score, failure_tail, format_diff, format_list, json_eq_py, lamx_stale_sources,
    parse_status_lines, registry_problems, render, run_suite, score_suite_with_custom, scrub,
    source_files, sources_digest, stale_suites, summarize,
};
use lam_scorecard::extractors::{ClosureOpts, per_closure};
use lam_scorecard::jval::JVal;
use lam_scorecard::resolve_repo_root;
use lam_scorecard::suites::{
    APP_MONOHULL, APP_PYRAMIDS, Check, Ctx, EXCLUDED, MEAS_L1_GLOBAL, MEAS_L3_SURFACE_WAVE,
    MEAS_L5_FLOW_FIELD, MEAS_LEVELS, REF_ANALYTIC, REF_CROSS, REF_EFD, ROLE_ALGORITHM, ROLE_KINDS,
    ROLE_REGRESSION, ROLE_VALIDATION, SPLIT_BLIND, SPLIT_CALIBRATION, SUITES, Suite,
    VAL_TIER_BENCHMARK, VAL_TIER_SUBSYSTEM, VAL_TIER_SYSTEM, VAL_TIER_UNIT, VAL_TIERS, VV_CODE,
    VV_KINDS, VV_SOLUTION, VV_VALIDATION, check_abs, check_bound, check_info, check_missing,
    check_rel, find_suite,
};
use serde_json::{Value, json};

fn temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let p = std::env::temp_dir().join(format!(
        "lam_scorecard_{tag}_{}_{}",
        std::process::id(),
        nanos
    ));
    fs::create_dir_all(&p).unwrap();
    p
}

#[test]
fn check_scoring_rel_abs_bound_ties_missing_vv_e4() {
    assert_eq!(check_rel("a", "a", 110.0, 100.0, Some(0.15)).status(), "met");
    assert_eq!(check_rel("a", "a", 120.0, 100.0, Some(0.15)).status(), "miss");
    assert_eq!(
        check_rel("a", "a", 115.0, 100.0, Some(0.15)).status(),
        "met",
        "a value on the target counts as met"
    );
    assert_eq!(
        check_rel("a", "a", 120.0, 100.0, None).status(),
        "info",
        "no target means reported only"
    );
    let low = check_rel("a", "a", -37.0, -66.0, Some(0.15));
    assert_eq!(low.status(), "miss");
    assert!(low.error.unwrap() < 0.0);
    assert!(check_rel("a", "a", -70.0, -66.0, Some(0.15)).error.unwrap() > 0.0);
    assert_eq!(check_rel("a", "a", f64::NAN, 1.0, Some(0.15)).status(), "miss");
    assert_eq!(check_missing("a", "a", Some(1.0), Some(0.15)).status(), "miss");
    assert_eq!(check_abs("a", "a", 2.2, 2.0, Some(0.25)).status(), "met");
    assert_eq!(check_abs("a", "a", 2.2, 2.0, Some(0.1)).status(), "miss");
    assert_eq!(check_bound("a", "a", Some(0.9), ">=", 1.0).status(), "miss");
    assert_eq!(check_bound("a", "a", Some(1.2), ">=", 1.0).status(), "met");
    assert_eq!(check_bound("a", "a", Some(0.04), "<=", 0.05).status(), "met");

    let j = check_rel("x.y", "label", 1.23456789, 1.0, Some(0.1))
        .with_variant("SST")
        .with_units("N")
        .with_e4_gci(Some(0.0123456))
        .with_e4_shift(Some(0.0025))
        .to_json();
    assert_eq!(j["measured"], json!(1.23457));
    assert_eq!(j["status"], json!("miss"));
    assert_eq!(j["variant"], json!("SST"));
    assert_eq!(j["op"], json!("<="));
    assert_eq!(j["e4_gci"], json!(0.0123456));
    assert_eq!(j["e4_shift_spread"], json!(0.0025));
    assert_eq!(j["vv"], json!(VV_VALIDATION));
    assert_eq!(
        check_rel("c", "c", 1.0, 1.0, Some(0.1))
            .with_ref(REF_CROSS)
            .to_json()["vv"],
        json!(VV_CODE)
    );
    assert_eq!(
        check_bound("s", "s", Some(2.0), ">=", 1.0)
            .with_ref(REF_ANALYTIC)
            .with_vv(VV_SOLUTION)
            .to_json()["vv"],
        json!(VV_SOLUTION)
    );
    let info_j = check_info("i", "i", 1.0, None).to_json();
    assert!(info_j.get("target").is_none());
    assert!(info_j.get("e4_gci").is_none());
}

#[test]
fn registry_is_complete_and_live_scorecard_in_sync() {
    let root = resolve_repo_root(None).expect("resolve repo root");
    let cfg = Config::default_for(root);
    let problems = registry_problems(&cfg);
    assert!(problems.is_empty(), "registry problems:\n{}", problems.join("\n"));

    for suite in SUITES {
        assert!(matches!(suite.tier, "fast" | "full"), "{}", suite.id);
        assert!(VV_KINDS.contains(&suite.vv), "{}", suite.id);
        assert!(ROLE_KINDS.contains(&suite.test_role()), "{}", suite.id);
        assert!(
            !(!suite.json_flag.is_empty() && !suite.result_path.is_empty()),
            "{}: give json_flag or result_path, not both",
            suite.id
        );
        if suite.tier == "fast" && suite.script.is_some() {
            assert!(
                suite.no_metal_args.is_some(),
                "{}: a fast suite must run without Metal",
                suite.id
            );
        }
        if suite.vv == VV_VALIDATION {
            assert!(VAL_TIERS.contains(&suite.val_tier), "{}", suite.id);
            assert!(
                matches!(suite.val_split, SPLIT_BLIND | SPLIT_CALIBRATION),
                "{}",
                suite.id
            );
            assert!(MEAS_LEVELS.contains(&suite.measurement_level), "{}", suite.id);
            assert!(
                !suite.applications.is_empty()
                    && suite.applications.iter().all(|a| APP_PYRAMIDS.contains(a)),
                "{}",
                suite.id
            );
        }
    }

    assert_eq!(find_suite("hummingbird").unwrap().vv, VV_CODE);
    assert_eq!(find_suite("sdf_grid").unwrap().vv, VV_SOLUTION);
    assert_eq!(find_suite("lit_viscous").unwrap().vv, VV_VALIDATION);
    assert_eq!(find_suite("lit_viscous").unwrap().val_tier, VAL_TIER_BENCHMARK);
    assert_eq!(find_suite("self_propulsion").unwrap().val_tier, VAL_TIER_SUBSYSTEM);
    assert_eq!(find_suite("roll_hulme").unwrap().val_split, SPLIT_CALIBRATION);
    assert_eq!(find_suite("u1_foil").unwrap().val_split, SPLIT_CALIBRATION);
    assert_eq!(find_suite("self_propulsion").unwrap().val_split, SPLIT_BLIND);
    assert_eq!(find_suite("hullwave_foiling_efd").unwrap().val_split, SPLIT_BLIND);
    assert_eq!(find_suite("local_fields").unwrap().measurement_level, MEAS_L3_SURFACE_WAVE);
    assert_eq!(find_suite("sdf_grid").unwrap().test_role(), ROLE_REGRESSION);
    assert_eq!(find_suite("mms_consistency").unwrap().test_role(), ROLE_ALGORITHM);
    assert_eq!(find_suite("lit_viscous").unwrap().test_role(), ROLE_VALIDATION);

    let reg_list = format_list(&cfg, "", ROLE_REGRESSION);
    assert!(reg_list.contains("sdf_grid") && !reg_list.contains("lit_viscous"));
    for &(script, why) in EXCLUDED {
        assert!(!why.trim().is_empty(), "{script} excluded without reason");
    }

    // Live scorecard parity & partition invariants.
    let live = build_scorecard(&cfg).expect("build live scorecard");
    let recorded = cfg.load_json(SCORECARD_JSON).expect("load recorded scorecard.json");
    if !json_eq_py(&recorded, &live) {
        let rs = recorded["suites"].as_array().unwrap();
        let ls = live["suites"].as_array().unwrap();
        for (a, b) in rs.iter().zip(ls.iter()) {
            if !json_eq_py(a, b) {
                panic!(
                    "suite `{}` differed:\nrecorded={}\nlive={}",
                    a["id"],
                    serde_json::to_string_pretty(a).unwrap(),
                    serde_json::to_string_pretty(b).unwrap()
                );
            }
        }
        panic!("live scorecard.json summary differs from recorded");
    }
    let rendered = render(&recorded).expect("render SCORECARD.md");
    let on_disk_md = fs::read_to_string(cfg.abs(SCORECARD_MD)).expect("read SCORECARD.md");
    assert_eq!(rendered, on_disk_md, "rendered SCORECARD.md differs from disk");
    let rendered_html = render_html(&recorded).expect("render docs/scorecard.html");
    let on_disk_html = fs::read_to_string(cfg.abs(SCORECARD_HTML)).expect("read docs/scorecard.html");
    assert_eq!(rendered_html, on_disk_html, "rendered docs/scorecard.html differs from disk");

    // Verify per-suite rows in docs/scorecard.html use empirical-only v_emp_mean (n_emp_v)
    // for mixed empirical+verification suites (matching SCORECARD.md).
    let suites = recorded["suites"].as_array().unwrap();
    let mut checked_mixed = 0usize;
    for s in suites {
        if s["vv"].as_str() != Some(VV_VALIDATION) {
            continue;
        }
        let vm = &s["validation_metrics"];
        let Some(ve) = vm.get("v_emp_mean").and_then(|v| v.as_f64()) else { continue };
        let Some(ne) = vm.get("n_emp_v").and_then(|v| v.as_u64()) else { continue };
        let n_all = vm.get("n_v").and_then(|v| v.as_u64()).unwrap_or(0);
        if ne > 0 && n_all != ne {
            let sid = s["id"].as_str().unwrap();
            let needle = format!(">{ve:.3} <span class=\"vn\">({ne})</span></td>");
            assert!(
                rendered_html.contains(&needle),
                "expected docs/scorecard.html to report empirical-only {ve:.3} ({ne}) for mixed suite `{sid}`"
            );
            checked_mixed += 1;
        }
    }
    assert!(checked_mixed > 0, "expected at least one mixed empirical+verification suite");

    let val = &live["summary"]["validation"];
    let by_sp = &val["by_split"];
    assert_eq!(
        by_sp[SPLIT_BLIND]["total"].as_u64().unwrap()
            + by_sp[SPLIT_CALIBRATION]["total"].as_u64().unwrap(),
        val["total"]["total"].as_u64().unwrap()
    );
    assert_eq!(
        by_sp[SPLIT_BLIND]["met"].as_u64().unwrap()
            + by_sp[SPLIT_CALIBRATION]["met"].as_u64().unwrap(),
        val["total"]["met"].as_u64().unwrap()
    );
    let by_ml = &val["by_measurement_level"];
    assert_eq!(
        MEAS_LEVELS
            .iter()
            .map(|&m| by_ml[m]["total"].as_u64().unwrap())
            .sum::<u64>(),
        val["total"]["total"].as_u64().unwrap()
    );
    assert_eq!(
        MEAS_LEVELS
            .iter()
            .map(|&m| by_ml[m]["met"].as_u64().unwrap())
            .sum::<u64>(),
        val["total"]["met"].as_u64().unwrap()
    );
    for (solver, cell) in val["by_solver"].as_object().unwrap() {
        let scells = val["by_solver_split"].get(solver).and_then(|v| v.as_object());
        let tot_s: u64 = [SPLIT_BLIND, SPLIT_CALIBRATION]
            .iter()
            .map(|&sp| {
                scells
                    .and_then(|m| m.get(sp))
                    .and_then(|c| c["total"].as_u64())
                    .unwrap_or(0)
            })
            .sum();
        assert_eq!(tot_s, cell["total"].as_u64().unwrap());
        let mcells = val["by_solver_measurement_level"]
            .get(solver)
            .and_then(|v| v.as_object());
        let tot_m: u64 = MEAS_LEVELS
            .iter()
            .map(|&ml| {
                mcells
                    .and_then(|m| m.get(ml))
                    .and_then(|c| c["total"].as_u64())
                    .unwrap_or(0)
            })
            .sum();
        assert_eq!(tot_m, cell["total"].as_u64().unwrap());
    }
}

#[test]
fn log_scraping_scrub_and_failure_tail() {
    let log = [
        "  [PASS] buoyancy within 1%",
        "\x1b[32m[ MET ]\x1b[0m   drag   within  15%",
        "  [FAIL] pitch RAO 19.7% > 15%",
        "[GAP] roadmap gate not met",
        "[MISS] target",
        "[SKIP] no bricks",
        "nothing [here]",
        "  -> Test 6.1 PASSED",
        "  >> TEST 4.1 PASSED (exact discrete FV Jacobian inverse on GPU)!",
        "  PASS Test 7.4 (max error = 2.47%)",
        "  -> Test 8.2 FAILED",
        "  -> PASS Wadlin (1955) EFD gate: max_rel_err = 3.95% (<= 8%)",
        "  >> ALL LEVEL 2 BODY-FREE WAVE TESTS PASSED!",
        "ALL MILESTONE 6 SURFACE + WLS VALIDATION TESTS PASSED!",
        "  PASS 2 SUITE 1: 3D WINGS & MARINE RUDDERS",
        "  Green water test: GW sub-tris = 126 (> 0 PASS)",
    ]
    .join("\n");
    let lines = parse_status_lines(&log);
    let statuses: Vec<&str> = lines.iter().map(|v| v["status"].as_str().unwrap()).collect();
    assert_eq!(
        statuses,
        vec!["pass", "met", "fail", "gap", "miss", "skip", "pass", "pass", "pass", "fail", "pass"]
    );
    assert_eq!(lines[1]["text"], json!("drag within 15%"));
    let texts: Vec<&str> = lines[6..].iter().map(|v| v["text"].as_str().unwrap()).collect();
    assert_eq!(
        texts,
        vec![
            "Test 6.1",
            "TEST 4.1 (exact discrete FV Jacobian inverse on GPU)",
            "Test 7.4 (max error = 2.47%)",
            "Test 8.2",
            "Wadlin (1955) EFD gate: max_rel_err = 3.95% (<= 8%)",
        ]
    );

    let raw = json!({
        "a": 1.5,
        "stdout": "steps=3",
        "trace_csv": "/var/folders/x/trace.csv",
        "rows": [{"p": "/Users/someone/x", "v": 2}],
        "rel": "lam_vof/x.json"
    });
    assert_eq!(
        scrub(&raw),
        json!({"a": 1.5, "rows": [{"v": 2}], "rel": "lam_vof/x.json"})
    );

    let fake_repo = PathBuf::from("/opt/repo_root");
    let fail_log = [
        "lam: compiling",
        "  C99 header:   /var/folders/xx/T/cache/kernel.h",
        "  wrote /Users/someone/scratch/out.bin",
        "Traceback (most recent call last):",
        "  File \"/opt/repo_root/scripts/x.py\", line 3, in <module>",
        "",
        "gate FAILED:",
        "  drift 1.19% > 0.50%",
    ]
    .join("\n");
    assert_eq!(
        failure_tail(&fake_repo, &fail_log),
        vec![
            "Traceback (most recent call last):",
            "  File \"scripts/x.py\", line 3, in <module>",
            "gate FAILED:",
            "  drift 1.19% > 0.50%",
        ]
    );
    let long_log: String = (0..100).map(|i| format!("line {i}\n")).collect();
    assert_eq!(failure_tail(&fake_repo, &long_log).len(), MAX_TAIL_LINES);
}

#[test]
fn failed_closure_is_miss_and_like_for_like_comparison() {
    let row = JVal::parse(
        r#"{"R_efd_N": 100.0, "R_SA_N": 120.0, "R_SST_N": 104.0, "error_SST_PLIC": "pipeline exited 1: fault=0x4"}"#,
    )
    .unwrap();
    let mut checks = Vec::new();
    per_closure(&mut checks, "hull.rt", "Hull resistance", &row, "R_{tag}_N", 100.0, 0.15, &ClosureOpts::default()).unwrap();
    assert_eq!(checks.len(), 3);
    assert_eq!(checks[0].id, "hull.rt.sa");
    assert_eq!(checks[0].status(), "miss");
    assert_eq!(checks[1].id, "hull.rt.sst");
    assert_eq!(checks[1].status(), "met");
    assert_eq!(checks[2].id, "hull.rt.sst_plic");
    assert_eq!(checks[2].status(), "miss");
    assert!(checks[2].measured.is_none());
    assert!(checks[2].label.contains("fault=0x4"));
    assert_eq!(checks[2].variant, "SST + PLIC");

    let other = JVal::parse(
        r#"{"R_efd_N": 50.0, "R_SA_N": 51.0, "R_SST_N": 60.0, "R_SST_PLIC_N": 45.0}"#,
    )
    .unwrap();
    let mut both_c = Vec::new();
    per_closure(&mut both_c, "hull.a.rt", "Hull a", &row, "R_{tag}_N", 100.0, 0.15, &ClosureOpts::default()).unwrap();
    per_closure(&mut both_c, "hull.b.rt", "Hull b", &other, "R_{tag}_N", 50.0, 0.15, &ClosureOpts::default()).unwrap();
    let both: Vec<Value> = both_c.iter().map(Check::to_json).collect();

    let cmp = closure_comparison(&[json!({"id": "hulls", "checks": both})]);
    assert_eq!(cmp.len(), 1);
    assert_eq!(cmp[0].variants, vec!["SA", "SST", "SST + PLIC"]);
    assert_eq!(cmp[0].cases, 2);
    assert_eq!(cmp[0].compared, 1);
    assert_eq!(cmp[0].vv, VV_VALIDATION);
    let sp = &cmp[0].by_variant["SST + PLIC"];
    assert_eq!(sp.met, 1);
    assert_eq!(sp.failed, 1);
    assert!((sp.median_abs_error.unwrap() - 0.1).abs() < 1e-12);
    assert_eq!(cmp[0].by_variant["SA"].met, 1);
    assert!((cmp[0].by_variant["SA"].median_abs_error.unwrap() - 0.02).abs() < 1e-12);

    let wave_row = JVal::parse(r#"{"R_SA_N": 99.0, "R_SST_N": 100.0}"#).unwrap();
    let mut code_c = Vec::new();
    per_closure(
        &mut code_c,
        "wave.hs",
        "Wave Hs",
        &wave_row,
        "R_{tag}_N",
        100.0,
        0.05,
        &ClosureOpts { ref_kind: Some(REF_ANALYTIC), ..Default::default() },
    )
    .unwrap();
    let mut mixed = both;
    mixed.extend(code_c.iter().map(Check::to_json));
    let mixed_rows = closure_comparison(&[json!({"id": "mixed", "checks": mixed})]);
    assert_eq!(mixed_rows.len(), 2);
}

#[test]
fn render_orders_gaps_splits_vv_and_formats_e1_e4_uq() {
    let mk_suite = |sid: &str, checks: Vec<Check>, vv: &str, val_tier: &str, val_split: &str, meas: &str| {
        let mut s = json!({
            "id": sid,
            "title": "T",
            "solver": "interfoam",
            "vv": vv,
            "script": "scripts/x.py",
            "run": {"status": "ok", "command": "python3 scripts/x.py", "wall_s": 12.0},
            "status_lines": {"pass": 1, "fail": 0, "failing": []},
            "checks": checks.iter().map(Check::to_json).collect::<Vec<_>>(),
        });
        if vv == VV_VALIDATION {
            s["val_tier"] = json!(val_tier);
            s["val_split"] = json!(val_split);
            s["measurement_level"] = json!(meas);
        }
        s
    };

    let suites = vec![
        mk_suite(
            "one",
            vec![
                check_rel("small", "small miss", 117.0, 100.0, Some(0.15))
                    .with_val_tier(VAL_TIER_UNIT)
                    .with_val_split(SPLIT_CALIBRATION)
                    .with_meas(MEAS_L3_SURFACE_WAVE),
                check_rel("ok", "fine", 101.0, 100.0, Some(0.15)),
            ],
            VV_VALIDATION,
            VAL_TIER_BENCHMARK,
            SPLIT_BLIND,
            MEAS_L1_GLOBAL,
        ),
        mk_suite(
            "two",
            vec![
                check_rel("big", "big miss", 190.0, 100.0, Some(0.15))
                    .with_val_tier(VAL_TIER_SUBSYSTEM)
                    .with_val_split(SPLIT_BLIND)
                    .with_meas(MEAS_L5_FLOW_FIELD),
                check_bound("b", "order", Some(0.5), ">=", 1.0)
                    .with_ref(REF_ANALYTIC)
                    .with_vv(VV_SOLUTION),
                check_rel("cc", "cross ok", 102.0, 100.0, Some(0.15)).with_ref(REF_CROSS),
                check_info("i", "note", 3.0, None),
            ],
            VV_SOLUTION,
            "",
            "",
            "",
        ),
    ];
    let card = json!({"schema": SCHEMA, "summary": summarize(&suites), "suites": suites});
    assert_eq!(card["summary"]["targets"][REF_EFD], json!({"met": 1, "total": 3}));
    assert_eq!(card["summary"]["targets"][REF_ANALYTIC], json!({"met": 0, "total": 1}));
    assert_eq!(card["summary"]["targets"][REF_CROSS], json!({"met": 1, "total": 1}));
    assert_eq!(card["summary"]["targets_by_vv"][VV_VALIDATION], json!({"met": 1, "total": 3}));
    assert_eq!(card["summary"]["targets_by_vv"][VV_CODE], json!({"met": 1, "total": 1}));
    assert_eq!(card["summary"]["targets_by_vv"][VV_SOLUTION], json!({"met": 0, "total": 1}));
    assert_eq!(
        card["summary"]["validation"]["by_tier"],
        json!({
            VAL_TIER_UNIT: {"met": 0, "total": 1},
            VAL_TIER_BENCHMARK: {"met": 1, "total": 1},
            VAL_TIER_SUBSYSTEM: {"met": 0, "total": 1},
            VAL_TIER_SYSTEM: {"met": 0, "total": 0},
        })
    );
    let md = render(&card).unwrap();
    assert!(md.contains("### Verification (Code & Solution Verification"));
    assert!(md.contains("### Empirical Validation (Physical Experiments"));
    assert!(md.contains("| 4. Complete system | none | 0 / 0 |"));
    let gaps = &md[md.find("## Missed targets").unwrap()..md.find("## Results by suite").unwrap()];
    assert!(gaps.find("big miss").unwrap() < gaps.find("order").unwrap());
    assert!(gaps.find("order").unwrap() < gaps.find("small miss").unwrap());
    assert!(!gaps.contains("fine") && !gaps.contains("note") && !gaps.contains("cross ok"));
    assert!(md.contains("+17.0%") && md.contains("±15%") && md.contains("≥ 1"));

    let near = mk_suite(
        "near",
        vec![
            check_rel("n", "near | pipe", 115.02, 100.0, Some(0.15))
                .with_e4_gci(Some(0.012))
                .with_e4_shift(Some(0.003)),
            check_rel("v.sa", "variant e4", 102.0, 100.0, Some(0.15))
                .with_variant("SA")
                .with_e4_gci(Some(0.005)),
        ],
        VV_VALIDATION,
        VAL_TIER_BENCHMARK,
        SPLIT_BLIND,
        MEAS_L1_GLOBAL,
    );
    let near_md = render(&json!({"schema": SCHEMA, "summary": summarize(&[near.clone()]), "suites": [near]})).unwrap();
    assert!(near_md.contains("+15.02%") && near_md.contains(r"near \| pipe"));
    assert!(near_md.contains("| E4 bound |") && near_md.contains("GCI ±1.2%; shift ±0.3%"));
    assert!(near_md.contains("GCI ±0.5%"));

    // Stale schema rejected clearly.
    let stale_err = render(&json!({"schema": SCHEMA - 1, "summary": {}, "suites": []})).unwrap_err();
    assert!(stale_err.contains("score"));
}

#[test]
fn diff_keeps_suites_apart_and_tracks_continuous_v() {
    let mk_card = |two_measured: f64| {
        json!({
            "suites": [
                {"id": "one", "run": {"status": "ok"}, "checks": [check_rel("shared", "drag", 101.0, 100.0, Some(0.15)).to_json()]},
                {"id": "two", "run": {"status": "ok"}, "checks": [check_rel("shared", "drag", two_measured, 100.0, Some(0.15)).to_json()]},
            ]
        })
    };
    let text = format_diff(&mk_card(102.0), &mk_card(130.0), 0.01, 0.005, false).unwrap();
    assert!(text.contains("checks: 2 -> 2"));
    assert!(text.contains(" met -> miss two/shared"));
    assert!(text.contains("moved two/shared: +2.0% -> +30.0%"));
    assert!(text.contains("moved V two/shared:") && text.contains("suite two V:"));
    assert!(!text.contains("one/shared"));

    let text2 = format_diff(&mk_card(102.0), &mk_card(112.0), 0.01, 0.005, false).unwrap();
    assert!(!text2.contains("met -> miss"));
    assert!(text2.contains("moved V two/shared:") && text2.contains("suite two V:"));
}

#[test]
fn end_to_end_temp_tree_rust_and_python_runners() {
    let tmp = temp_dir("e2e");
    for d in ["scripts", "validation", "lam_hydro", "stdlib", "crates/lam-validate/src"] {
        fs::create_dir_all(tmp.join(d)).unwrap();
    }
    fs::write(
        tmp.join("scripts/validate_fake.py"),
        "import json, sys\n\
         import fake_helper\n\
         print('  [PASS] first gate')\n\
         print('  [FAIL] second gate')\n\
         out = sys.argv[sys.argv.index('--json-out') + 1]\n\
         json.dump({'drag_N': fake_helper.DRAG, 'efd_N': 100.0, 'stdout': 'noise', 'trace': '/tmp/t.csv'}, open(out, 'w'))\n\
         sys.exit(int(sys.argv[1]))\n",
    )
    .unwrap();
    fs::write(
        tmp.join("scripts/fake_helper.py"),
        "DRAG = 112.0\nREF = 'fake_ref.json'\nGATE = 'future_phase_gates'\n",
    )
    .unwrap();
    fs::write(tmp.join("lam_hydro/fake_ref.json"), "{\"ref\": 100.0}\n").unwrap();
    fs::write(tmp.join("lam_hydro/hydro.lay"), "// solver source\n").unwrap();
    fs::write(tmp.join("lam_hydro/results.json"), "{}\n").unwrap();
    fs::write(
        tmp.join("laminate.toml"),
        format!("laminate @ \"{}\"\n", "0".repeat(40)),
    )
    .unwrap();
    fs::write(
        tmp.join(BASELINES),
        json!({"future_phase_gates": {}, "scorecard_targets": {"resistance_rel": 0.15}}).to_string(),
    )
    .unwrap();

    let fake_suite = Suite {
        id: "fake",
        title: "Stand-in runner",
        solver: "hydro",
        script: Some("validate_fake.py"),
        args: &["0"],
        no_metal_args: Some(&["0"]),
        json_flag: "--json-out",
        result_path: "",
        bricks: &[],
        tier: "fast",
        timeout_s: 60,
        extract: None,
        vv: VV_VALIDATION,
        val_tier: VAL_TIER_BENCHMARK,
        val_split: SPLIT_BLIND,
        measurement_level: MEAS_L1_GLOBAL,
        applications: &[APP_MONOHULL],
        role: "",
        extra_sources: &[],
        rust_suite: Some("fake_rust"),
    };
    let cfg = Config {
        root: tmp.clone(),
        suites: vec![fake_suite],
        excluded: Vec::new(),
    };
    assert!(registry_problems(&cfg).is_empty());
    let files = source_files(&tmp, &fake_suite, "python");
    assert_eq!(
        files,
        vec![
            "lam_hydro/fake_ref.json",
            "lam_hydro/hydro.lay",
            "laminate.toml",
            "scripts/fake_helper.py",
            "scripts/validate_fake.py",
        ]
    );
    assert_eq!(baseline_sections(&cfg, &fake_suite), vec!["future_phase_gates"]);

    let meta = run_suite(&cfg, &fake_suite, "unused", false, &json!({}), "python", None).unwrap();
    assert_eq!(meta["status"], json!("ok"));
    assert_eq!(meta["exit_code"], json!(0));
    assert_eq!(
        meta["sources_digest"],
        json!(sources_digest(&cfg, &fake_suite, "python").unwrap())
    );
    cfg.dump_json(&format!("{RUNS_DIR}/fake.json"), &meta).unwrap();
    let raw = cfg.load_json(&fake_suite.raw_path()).unwrap();
    assert_eq!(raw, json!({"drag_N": 112.0, "efd_N": 100.0}));
    assert_eq!(cmd_score(&cfg), 0);
    assert_eq!(cmd_render(&cfg), 0);
    assert_eq!(cmd_check(&cfg), 0);
    assert!(stale_suites(&cfg).unwrap().is_empty());

    // Source edit marks suite stale.
    fs::write(tmp.join("scripts/fake_helper.py"), "DRAG = 140.0\n").unwrap();
    let st = stale_suites(&cfg).unwrap();
    assert_eq!(st.len(), 1);
    assert_eq!(st[0].0, "fake");

    // Result tampered behind scorecard's back is rejected by check.
    cfg.dump_json(&fake_suite.raw_path(), &json!({"drag_N": 100.0, "efd_N": 100.0}))
        .unwrap();
    assert_eq!(cmd_check(&cfg), 1);

    // Custom extractor checks validation errors (missing/unknown/stray tags).
    cfg.dump_json(
        &format!("{RUNS_DIR}/fake.json"),
        &json!({"status": "ok", "exit_code": 0, "status_lines": []}),
    )
    .unwrap();
    let code_suite = Suite { vv: VV_CODE, val_tier: "", val_split: "", measurement_level: "", ..fake_suite };
    let ctx = cfg.make_ctx().unwrap();
    let err_entry = score_suite_with_custom(
        &cfg,
        &code_suite,
        &ctx,
        Some(&|_r, _c| {
            Ok(vec![
                check_rel("emp.missing", "Missing tags", 100.0, 100.0, Some(0.1)),
                check_rel("emp.bad", "Bad tags", 100.0, 100.0, Some(0.1))
                    .with_val_tier("bogus")
                    .with_val_split("bogus")
                    .with_meas("bogus"),
                check_rel("code.stray", "Stray tags", 100.0, 100.0, Some(0.1))
                    .with_ref(REF_ANALYTIC)
                    .with_val_tier(VAL_TIER_UNIT)
                    .with_val_split(SPLIT_BLIND)
                    .with_meas(MEAS_L1_GLOBAL),
            ])
        }),
    );
    let ex_err = err_entry["extract_error"].as_str().unwrap();
    assert!(ex_err.contains("missing val_tier") && ex_err.contains("unknown val_tier") && ex_err.contains("val_tier set on non-empirical"));
    assert!(ex_err.contains("missing val_split") && ex_err.contains("unknown val_split") && ex_err.contains("val_split set on non-empirical"));
    assert!(ex_err.contains("missing measurement_level") && ex_err.contains("unknown measurement_level") && ex_err.contains("measurement_level set on non-empirical"));

    // Calibration manifest & E1 cross-conversion checks.
    let lit_dir = tmp.join("validation/literature");
    fs::create_dir_all(&lit_dir).unwrap();
    fs::write(lit_dir.join("ds_a.json"), "{}\n").unwrap();
    fs::write(lit_dir.join("ds_b.json"), "{}\n").unwrap();
    assert!(registry_problems(&cfg).iter().any(|p| p.contains("CALIBRATION_MANIFEST.json is missing")));
    fs::write(
        tmp.join(CALIBRATION_MANIFEST),
        json!({
            "datasets": [
                {"file": "ds_a.json", "split": "blind_validation", "solvers": ["hydro"], "rationale": "ok"},
                {"file": "ds_a.json", "split": "calibration_dev", "solvers": ["hydro"], "rationale": "dup"},
                {"split": "bogus", "solvers": [], "rationale": ""},
                {"file": "ghost.json", "split": "bogus", "solvers": ["hydro"], "rationale": "extra"},
            ],
            "model_parameter_ledger": [
                {"id": "m1", "files": ["does/not/exist.lam"], "informed_by_datasets": ["ds_a.json", "unknown.json"]},
            ]
        })
        .to_string(),
    )
    .unwrap();
    let probs = registry_problems(&cfg).join("\n");
    assert!(probs.contains("duplicate dataset entry `ds_a.json`"));
    assert!(probs.contains("missing non-empty string `file`"));
    assert!(probs.contains("invalid split 'bogus'"));
    assert!(probs.contains("validation/literature/ds_b.json is missing"));
    assert!(probs.contains("nonexistent dataset validation/literature/ghost.json"));
    assert!(probs.contains("missing file `does/not/exist.lam`"));
    assert!(probs.contains("unknown dataset `unknown.json`"));
    assert!(probs.contains("classified as `blind_validation`"));

    fs::write(
        lit_dir.join("ds_a.json"),
        json!({
            "experimental_uncertainty": {
                "schema": 1,
                "confidence_level": 0.95,
                "quantities": {
                    "abs_only": {"random_abs": 0.03, "bias_abs": 0.04, "combined_abs": 0.05, "source_note": "ok"},
                    "rel_only": {"random_rel": 0.03, "bias_rel": 0.04, "combined_rel": 0.05, "source_note": "ok"},
                },
                "source_note": "ok",
            }
        })
        .to_string(),
    )
    .unwrap();
    let ctx2 = Ctx::new(json!({}), json!({}), json!({}), tmp.clone());
    assert!((ctx2.e1_val("ds_a.json", "abs_only", "rel", Some(2.0)).unwrap() - 0.025).abs() < 1e-12);
    assert!((ctx2.e1_val("ds_a.json", "rel_only", "abs", Some(-4.0)).unwrap() - 0.20).abs() < 1e-12);

    // Rust runner integration & staleness detection.
    fs::write(tmp.join("crates/lam-validate/src/fake_rust.rs"), "// v1\n").unwrap();
    let fake_lamx = tmp.join("fake_lamx");
    fs::write(
        &fake_lamx,
        "#!/bin/sh\n\
         echo '  [PASS] rust fake gate'\n\
         echo 'Summary: fake_rust OK (1/1 checks, 0.01s)'\n\
         while [ $# -gt 0 ]; do\n\
           if [ \"$1\" = \"--json-out\" ]; then\n\
             mkdir -p \"$(dirname \"$2\")\"\n\
             printf '{\"drag_N\": 105.0, \"efd_N\": 100.0}\\n' > \"$2\"\n\
           fi\n\
           shift\n\
         done\n",
    )
    .unwrap();
    let _ = Command::new("chmod").args(["+x", fake_lamx.to_str().unwrap()]).status();
    std::thread::sleep(std::time::Duration::from_millis(20));
    let _ = Command::new("touch").arg(&fake_lamx).status();
    assert!(lamx_stale_sources(&tmp, &fake_lamx, &fake_suite).is_empty());
    let rmeta = run_suite(&cfg, &fake_suite, "unused", true, &json!({}), "rust", Some(&fake_lamx)).unwrap();
    assert_eq!(rmeta["status"], json!("ok"));
    assert_eq!(rmeta["runner"], json!("rust"));
    assert_eq!(rmeta["lam_bin_pinned"], json!(false));
    assert_eq!(rmeta["status_lines"], json!([{"status": "pass", "text": "rust fake gate"}]));

    // Rust-only suite (script: None) must still enforce lamx staleness even under default --runner python.
    let mut rust_only_suite = fake_suite;
    rust_only_suite.script = None;
    std::thread::sleep(std::time::Duration::from_millis(20));
    fs::write(tmp.join("crates/lam-validate/src/fake_rust.rs"), "// v2 newer than lamx\n").unwrap();
    let stale_err = run_suite(
        &cfg,
        &rust_only_suite,
        "unused",
        true,
        &json!({}),
        "python",
        Some(&fake_lamx),
    )
    .unwrap_err();
    assert!(
        stale_err.contains("older than modified source(s)"),
        "expected staleness error for Rust-only suite under --runner python, got: {stale_err}"
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn sha256_fmt_py_jval_and_helpers_unit_checks() {
    use lam_scorecard::engine::{lam_pin, parse_status_lines, parse_utc_iso};
    use lam_scorecard::fmt_py::{fmt_g, fmt_signed_g, round6, to_json_py_sorted};
    use lam_scorecard::jval::JVal;
    use lam_scorecard::sha256::Sha256;

    // FIPS 180-4 SHA-256 test vectors.
    let hash_hex = |s: &[u8]| {
        let mut h = Sha256::new();
        h.update(s);
        h.finalize_hex()
    };
    assert_eq!(
        hash_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        hash_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        hash_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );

    // fmt_py: -0.0, special values, non-ASCII & surrogate-pair JSON escaping.
    assert_eq!(fmt_g(-0.0, 6), "-0");
    assert_eq!(fmt_g(0.0, 6), "0");
    assert_eq!(fmt_g(f64::NAN, 6), "nan");
    assert_eq!(fmt_g(f64::INFINITY, 6), "inf");
    assert_eq!(fmt_g(f64::NEG_INFINITY, 6), "-inf");
    assert_eq!(fmt_signed_g(1.25, 4), "+1.25");
    assert_eq!(fmt_signed_g(-1.25, 4), "-1.25");
    assert_eq!(round6(1.23456789e-3), 0.00123457);
    assert_eq!(
        to_json_py_sorted(&json!({"b": "±1.5%", "a": "😀"})),
        r#"{"a": "\ud83d\ude00", "b": "\u00b11.5%"}"#
    );

    // JVal: insertion order preservation + duplicate-key last-wins overwrite.
    let parsed = JVal::parse(r#"{"z": 1, "a": 2, "z": 9}"#).unwrap();
    let obj = parsed.as_object().unwrap();
    assert_eq!(obj.len(), 2);
    assert_eq!(obj[0].0, "z");
    assert_eq!(obj[0].1.as_f64(), Some(9.0));
    assert_eq!(obj[1].0, "a");
    assert_eq!(obj[1].1.as_f64(), Some(2.0));

    // match_arrow_status leftmost match: FAILED before PASSED must classify as fail.
    let lines = parse_status_lines("  -> Test 1 FAILED (previously PASSED)\n");
    assert_eq!(lines.len(), 1);
    assert_eq!(lines[0]["status"], json!("fail"));

    // parse_utc_iso rejects out-of-range dates without underflow.
    assert!(parse_utc_iso("2026-01-00T00:00:00Z").is_none());
    assert!(parse_utc_iso("2026-00-01T00:00:00Z").is_none());
    assert!(parse_utc_iso("2026-13-01T00:00:00Z").is_none());
    assert!(parse_utc_iso("2026-01-01T25:00:00Z").is_none());
    assert!(parse_utc_iso("2026-01-01T00:00:00Z").is_some());

    // lam_pin ignores `@` in earlier comments and `laminate-physics`.
    let tmp = temp_dir("lam_pin");
    fs::write(
        tmp.join("laminate.toml"),
        "# laminate-physics contact: dev@example.com\n\
         # Pinned compiler: github.com/electricshipwrights/laminate @ 0123456789abcdef0123456789abcdef01234567\n\
         name = \"laminate-physics\"\n",
    )
    .unwrap();
    assert_eq!(
        lam_pin(&tmp),
        "0123456789abcdef0123456789abcdef01234567"
    );
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn cli_flags_and_build_working_directory_paths() {
    let root = resolve_repo_root(None).expect("resolve repo root");
    let scorecard_bin = std::env::var("SCORECARD_BIN").expect("SCORECARD_BIN");
    let targets_bin = std::env::var("CHECK_VALIDATION_TARGETS_BIN").expect("CHECK_VALIDATION_TARGETS_BIN");

    // 1. `--flag=value` syntax on `list` and `diff` with relative path via BUILD_WORKING_DIRECTORY.
    let out_list = Command::new(&scorecard_bin)
        .args([
            &format!("--repo={}", root.display()),
            "list",
            "--vv=solution_verification",
        ])
        .output()
        .expect("run scorecard list");
    assert!(out_list.status.success(), "stderr: {}", String::from_utf8_lossy(&out_list.stderr));
    assert!(String::from_utf8_lossy(&out_list.stdout).contains("solution_verification"));

    let out_diff = Command::new(&scorecard_bin)
        .env("BUILD_WORKING_DIRECTORY", &root)
        .args(["diff", "validation/scorecard.json", "--min-move=0.05", "--min-v-move=0.005"])
        .output()
        .expect("run scorecard diff");
    assert!(
        out_diff.status.success(),
        "diff with BUILD_WORKING_DIRECTORY failed: {}",
        String::from_utf8_lossy(&out_diff.stderr)
    );

    // Reject NaN/negative --min-move.
    let bad_move = Command::new(&scorecard_bin)
        .env("BUILD_WORKING_DIRECTORY", &root)
        .args(["diff", "validation/scorecard.json", "--min-move=NaN"])
        .output()
        .expect("run scorecard diff NaN");
    assert_eq!(bad_move.status.code(), Some(2));

    // 2. `--only=...` must not fail flag parsing (unknown suite exits 2 with "unknown suite(s)", not "unknown option").
    let out_only = Command::new(&scorecard_bin)
        .args([&format!("--repo={}", root.display()), "run", "--only=no_such_suite"])
        .output()
        .expect("run scorecard --only=");
    assert_eq!(out_only.status.code(), Some(2));
    let err_only = String::from_utf8_lossy(&out_only.stderr);
    assert!(
        err_only.contains("unknown suite(s)"),
        "expected `--only=` to parse as suite filter, got: {err_only}"
    );

    // 3. `check_validation_targets --root <dir>` and `--help`.
    let out_help = Command::new(&targets_bin)
        .arg("--help")
        .output()
        .expect("run check_validation_targets --help");
    assert!(out_help.status.success());

    let out_root = Command::new(&targets_bin)
        .env("BUILD_WORKING_DIRECTORY", &root)
        .args(["--root", "."])
        .output()
        .expect("run check_validation_targets --root .");
    // Exit 0 or 1 (targets missed) is valid; exit 2 means failed to read/parse directory.
    assert_ne!(
        out_root.status.code(),
        Some(2),
        "stderr: {}",
        String::from_utf8_lossy(&out_root.stderr)
    );
}
