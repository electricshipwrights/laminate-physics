//! Native Rust validation suite for all 13 reference offset-table SDF bricks and explicit
//! quality-gate enforcement (replaces `//scripts:bake_reference_bricks_test` and the brick gate
//! checks in `scripts/test_p2_7_cache_and_wake.py`).

use std::path::PathBuf;

use lam_sdf::reference_bricks::{
    BrickCheckGates, COARSE_FACTOR, GATE_IN_BAND_P50_OVER_H, REFERENCE_HULL_NAMES,
    bake_offset_hull_two_level, build_reference_hull, check_brick, write_reference_brick_bundle,
};

struct TempDirGuard(PathBuf);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn literature_dir() -> PathBuf {
    if let Some(p) = std::env::var_os("LAM_LIT_DIR") {
        return PathBuf::from(p);
    }
    let cwd = std::env::current_dir().expect("cwd");
    let direct = cwd.join("validation").join("literature");
    if direct.is_dir() {
        return direct;
    }
    if let Some(sr) = std::env::var_os("TEST_SRCDIR") {
        let cand = PathBuf::from(sr).join("_main").join("validation").join("literature");
        if cand.is_dir() {
            return cand;
        }
    }
    panic!("unable to locate validation/literature directory from {}", cwd.display());
}

fn make_tmp_dir(tag: &str) -> TempDirGuard {
    let base = std::env::var_os("TEST_TMPDIR")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let dir = base.join(format!("{tag}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("mkdir tmp");
    TempDirGuard(dir)
}

#[test]
fn bake_and_verify_all_13_reference_bricks_at_spacing_scale_2() {
    let lit = literature_dir();
    let tmp = make_tmp_dir("ref_bricks_all13");

    for &name in &REFERENCE_HULL_NAMES {
        let def = build_reference_hull(name, &lit)
            .unwrap_or_else(|e| panic!("[{name}] build_reference_hull failed: {e}"));
        let h = def.default_h * 2.0;
        let baked = bake_offset_hull_two_level(&def.hull, h, COARSE_FACTOR, 8)
            .unwrap_or_else(|e| panic!("[{name}] bake failed: {e}"));
        let base = tmp.0.join(name);
        write_reference_brick_bundle(&baked, &base, def.info_json.clone())
            .unwrap_or_else(|e| panic!("[{name}] write bundle failed: {e}"));

        let rep = check_brick(
            &def.hull,
            def.volume_ref_m3,
            &base,
            20_000,
            0,
            BrickCheckGates::default(),
        )
        .unwrap_or_else(|e| panic!("[{name}] check_brick failed: {e}"));

        assert!(
            rep.ok,
            "[{name}] reference brick failed quality gates: {:?} (p50={:.4}, p99={:.4}, max={:.4}, out_far={:.4}, vol_rel={:+.4})",
            rep.failures,
            rep.in_band_abs_err_p50_over_h,
            rep.in_band_abs_err_p99_over_h,
            rep.in_band_abs_err_max_over_h,
            rep.outside_beyond_band_rel_err_max,
            rep.volume_brick_vs_table_rel,
        );
    }
}

#[test]
fn check_brick_enforces_tightened_band_and_volume_gates() {
    let lit = literature_dir();
    let tmp = make_tmp_dir("ref_bricks_gates");

    let def = build_reference_hull("wigley_catamaran", &lit).expect("wigley_catamaran");
    let h = def.default_h * 2.0;
    let baked = bake_offset_hull_two_level(&def.hull, h, COARSE_FACTOR, 8).expect("bake");
    let base = tmp.0.join("wigley_catamaran");
    write_reference_brick_bundle(&baked, &base, def.info_json.clone()).expect("write");

    assert_eq!(GATE_IN_BAND_P50_OVER_H, 0.02);
    let ok = check_brick(&def.hull, def.volume_ref_m3, &base, 4_000, 0, BrickCheckGates::default())
        .expect("default check");
    assert!(ok.ok, "expected default gates to pass, got {:?}", ok.failures);
    assert!(ok.failures.is_empty());
    assert_eq!(ok.gates.max_band_p50_over_h, 0.02);

    // Tightening in-band max gate must fail cleanly with explicit failure reason
    let fail_band = check_brick(
        &def.hull,
        def.volume_ref_m3,
        &base,
        4_000,
        0,
        BrickCheckGates {
            max_band_max_over_h: 0.01,
            ..BrickCheckGates::default()
        },
    )
    .expect("tight band check");
    assert!(!fail_band.ok);
    assert!(
        fail_band.failures.iter().any(|f| f.contains("in_band_abs_err_max_over_h")),
        "expected in_band_abs_err_max_over_h failure, got {:?}",
        fail_band.failures
    );

    // Tightening volume gate must fail cleanly with explicit failure reason
    let fail_vol = check_brick(
        &def.hull,
        def.volume_ref_m3,
        &base,
        4_000,
        0,
        BrickCheckGates {
            max_vol_rel: 1.0e-6,
            ..BrickCheckGates::default()
        },
    )
    .expect("tight vol check");
    assert!(!fail_vol.ok);
    assert!(
        fail_vol.failures.iter().any(|f| f.contains("volume_brick_vs_table_rel")),
        "expected volume_brick_vs_table_rel failure, got {:?}",
        fail_vol.failures
    );

    // Corrupted non-finite pool sample must fail closed (never silently pass NaN comparisons)
    let pool_path = tmp.0.join("wigley_catamaran.pool.bin");
    let mut pool_bytes = std::fs::read(&pool_path).expect("read pool.bin");
    let nan_bits = f32::NAN.to_le_bytes();
    for chunk in pool_bytes.chunks_exact_mut(4).take(4096) {
        chunk.copy_from_slice(&nan_bits);
    }
    std::fs::write(&pool_path, &pool_bytes).expect("write corrupted pool.bin");
    let fail_nan = check_brick(&def.hull, def.volume_ref_m3, &base, 4_000, 0, BrickCheckGates::default())
        .expect("nan brick check");
    assert!(!fail_nan.ok, "brick with NaN pool entries must fail quality gates");
    assert!(
        fail_nan.failures.iter().any(|f| f.contains("non_finite_samples")),
        "expected non_finite_samples failure, got {:?}",
        fail_nan.failures
    );
}
