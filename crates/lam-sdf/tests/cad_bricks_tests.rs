//! Hermetic validation tests for the pure-Rust CAD SDF brick baker (`//crates/lam-sdf:bake_cad_bricks`).
//!
//! Exercises all 4 ingestion/solid code paths against checked-in `validation/sources/` archives:
//! - `dtc`: `.stl.gz` -> pure-Rust GZIP + STL -> ray-sampled `OffsetHull` + CAD vertex fidelity
//! - `dsyhs_sysser01`: nested `.zip` -> pure-Rust ZIP + IGES (`lam-cad`) -> `OffsetHull` + fidelity
//! - `usna_n15`: watertight `.stl` -> manifold audit + 3D BVH / ray-parity `ClosedMeshHull`
//! - `onrt_5613`: `.zip` -> pure-Rust IGES -> Barnes-Hut Generalized Winding Number `ClosedMeshHull`

use std::path::PathBuf;

use lam_sdf::cad_bricks::{bake_and_check_cad_hull, cad_hull_spec};
use lam_sdf::reference_bricks::COARSE_FACTOR;

struct TempDirGuard(PathBuf);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn sources_dir() -> PathBuf {
    if let Some(p) = std::env::var_os("LAM_SOURCES_DIR") {
        return PathBuf::from(p);
    }
    let cwd = std::env::current_dir().expect("cwd");
    let direct = cwd.join("validation").join("sources");
    if direct.is_dir() {
        return direct;
    }
    if let Some(sr) = std::env::var_os("TEST_SRCDIR") {
        let cand = PathBuf::from(sr).join("_main").join("validation").join("sources");
        if cand.is_dir() {
            return cand;
        }
    }
    panic!("unable to locate validation/sources directory from {}", cwd.display());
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
fn bake_and_verify_cad_brick_pipeline_across_all_4_modes() {
    let src = sources_dir();
    let tmp = make_tmp_dir("cad_bricks_4modes");

    for (name, scale) in [
        ("dtc", 3.0_f64),
        ("dsyhs_sysser01", 3.0_f64),
        ("usna_n15", 3.0_f64),
        ("onrt_5613", 3.0_f64),
    ] {
        let spec = cad_hull_spec(name).unwrap_or_else(|| panic!("unknown CAD hull {name}"));
        let res = bake_and_check_cad_hull(
            &spec,
            &src,
            &tmp.0,
            None,
            scale,
            COARSE_FACTOR,
            false,
            false,
            8_000,
        )
        .unwrap_or_else(|e| panic!("[{name}] bake_and_check_cad_hull failed: {e}"));

        let chk = res.check.as_ref().expect("check report");
        assert!(
            res.ok,
            "[{name}] CAD brick failed quality gates: {:?} (p50={:.4}, p99={:.4}, max={:.4}, out_far={:.4}, vol_rel={:+.4}, fid={:?})",
            chk.failures,
            chk.in_band_abs_err_p50_over_h,
            chk.in_band_abs_err_p99_over_h,
            chk.in_band_abs_err_max_over_h,
            chk.outside_beyond_band_rel_err_max,
            chk.volume_brick_vs_table_rel,
            res.fidelity,
        );
    }
}
