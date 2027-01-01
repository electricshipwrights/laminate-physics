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

fn box_tris(lo: [f64; 3], hi: [f64; 3], flip_winding: bool) -> Vec<[f64; 9]> {
    let [x0, y0, z0] = lo;
    let [x1, y1, z1] = hi;
    let v = [
        [x0, y0, z0],
        [x1, y0, z0],
        [x1, y1, z0],
        [x0, y1, z0],
        [x0, y0, z1],
        [x1, y0, z1],
        [x1, y1, z1],
        [x0, y1, z1],
    ];
    let faces = [
        (0, 2, 1),
        (0, 3, 2),
        (4, 5, 6),
        (4, 6, 7),
        (0, 1, 5),
        (0, 5, 4),
        (2, 3, 7),
        (2, 7, 6),
        (0, 4, 7),
        (0, 7, 3),
        (1, 2, 6),
        (1, 6, 5),
    ];
    faces
        .into_iter()
        .map(|(a, b, c)| {
            let (p0, p1, p2) = if flip_winding {
                (v[a], v[c], v[b])
            } else {
                (v[a], v[b], v[c])
            };
            [p0[0], p0[1], p0[2], p1[0], p1[1], p1[2], p2[0], p2[1], p2[2]]
        })
        .collect()
}

#[test]
fn closed_mesh_hull_bvh_gwn_half_breadth_and_stl_unit_checks() {
    use lam_artifacts::MeshArtifact;
    use lam_sdf::cad_bricks::{ClosedMeshHull, fill_holes, sample_half_breadth};
    use lam_sdf::reference_bricks::SdfHullSolid;

    // 1. Watertight box and inward-oriented non-watertight (GWN) box
    let tris = box_tris([-1.0, -0.5, -0.4], [1.0, 0.5, 0.4], false);
    let wt = ClosedMeshHull::new(&tris, true).expect("watertight box");
    assert!(wt.inside([0.0, 0.0, 0.0]));
    assert!(!wt.inside([0.0, 0.6, 0.0]));
    assert!((wt.signed_distance([0.0, 0.0, 0.0]) + 0.4).abs() < 1e-12);
    assert!((wt.signed_distance([0.0, 0.8, 0.0]) - 0.3).abs() < 1e-12);
    assert!((wt.volume_below(0.0) - (2.0 * 1.0 * 0.4)).abs() < 0.02);

    let flipped = box_tris([-1.0, -0.5, -0.4], [1.0, 0.5, 0.4], true);
    let gwn = ClosedMeshHull::new(&flipped, false).expect("gwn flipped box");
    assert!(gwn.inside([0.0, 0.0, 0.0]));
    assert!(!gwn.inside([0.0, 0.6, 0.0]));
    assert!((gwn.signed_distance([0.0, 0.0, 0.0]) + 0.4).abs() < 1e-12);

    // 2. sample_half_breadth + fill_holes
    let xs = [-1.0, -0.5, 0.0, 0.5, 1.0];
    let zs = [-0.4, -0.2, 0.0, 0.2, 0.4];
    let mut hb = sample_half_breadth(&tris, &xs, &zs, 1e-9);
    assert!((hb[2 * zs.len() + 2] - 0.5).abs() < 1e-12);
    hb[2 * zs.len() + 2] = 0.0;
    let filled = fill_holes(&mut hb, xs.len(), zs.len(), 10);
    assert_eq!(filled, 1);
    assert!((hb[2 * zs.len() + 2] - 0.5).abs() < 1e-12);

    // 3. read_stl_bytes_f64: ASCII (case-insensitive + non-UTF-8 header), empty binary rejection
    let mut ascii = b"solid \xFFhull\nfacet normal 0 0 1\nouter loop\nVERTEX 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\nendsolid\n".to_vec();
    let parsed = MeshArtifact::read_stl_bytes_f64(&ascii, "ascii.stl").expect("ascii stl");
    assert_eq!(parsed.len(), 1);
    ascii.clear();
    ascii.resize(84, 0); // 0-triangle binary STL must fail
    assert!(MeshArtifact::read_stl_bytes_f64(&ascii, "empty.stl").is_err());
}
