//! Native pure-Rust CAD-archive to two-level `SDFBrick` baker (`ClosedMeshHull`, 11 benchmark
//! vessel specs, offline `validation/sources/` SHA-256 verification, pure-Rust ZIP/GZIP/IGES/STL
//! ingestion, ray-sampled half-breadth tables, manifold auditing, and CAD fidelity checks).
//!
//! Replaces `scripts/bake_cad_bricks.py` and `scripts/hull_sdf_baker.py:ClosedMeshHull` with zero
//! external dependencies (no Python, no OpenCASCADE `DRAWEXE`).

use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use lam_artifacts::{MeshArtifact, MeshManifoldAudit};
use lam_cad::{CadImporter, TessellationOptions, Tessellator, inflate::Inflate};
use lam_scorecard::sha256::sha256_bytes;
use serde_json::{Map, Value, json};

use crate::reference_bricks::{
    BakedOffsetBrick, BrickCheckGates, BrickCheckReport, OffsetHull, SdfHullSolid,
    bake_hull_two_level, check_brick_hull, percentile_sorted, point_tri_dist2,
    write_reference_brick_bundle,
};

/// Canonical order of all 11 CAD / direct-mesh validation benchmark hulls.
pub const CAD_HULL_NAMES: [&str; 11] = [
    "kcs",
    "jbc",
    "dtmb5415",
    "kvlcc2",
    "dtc",
    "dsyhs_sysser01",
    "dsyhs_sysser16",
    "dsyhs_sysser19",
    "dsyhs_sysser20",
    "usna_n15",
    "onrt_5613",
];

#[derive(Clone, Copy, Debug)]
pub enum ArchiveMember {
    /// Archive file is already the CAD file (`.stl` or `.stl.gz`).
    Direct,
    /// Single-level ZIP member path.
    Zip(&'static str),
    /// Two-level nested ZIP `(outer_zip_member, inner_member)`.
    NestedZip(&'static str, &'static str),
}

#[derive(Clone, Copy, Debug)]
pub struct CadHullSpec {
    pub name: &'static str,
    pub url: &'static str,
    pub sha256: &'static str,
    pub cache_dir: &'static str,
    pub archive_name: &'static str,
    pub member: ArchiveMember,
    pub source: &'static str,
    pub scale: f64,
    pub bow_at_plus_x: bool,
    pub z_down: bool,
    pub x_fp: f64,
    pub z_wl: f64,
    pub z_base: Option<f64>,
    pub deflection: f64,
    pub default_h: f64,
    pub direct_mesh: bool,
    pub watertight: bool,
    pub lpp_or_lwl_key: &'static str,
    pub l_m: f64,
    pub bwl_m: f64,
    pub draft_m: f64,
    pub volume_ref_m3: f64,
    pub cb: Option<f64>,
    pub ref_source: &'static str,
}

impl CadHullSpec {
    pub fn ref_json(&self) -> Map<String, Value> {
        let mut m = Map::new();
        m.insert(self.lpp_or_lwl_key.into(), json!(self.l_m));
        m.insert("bwl_m".into(), json!(self.bwl_m));
        m.insert("draft_m".into(), json!(self.draft_m));
        m.insert("volume_ref_m3".into(), json!(self.volume_ref_m3));
        if let Some(cb) = self.cb {
            m.insert("cb".into(), json!(cb));
        }
        m.insert("ref_source".into(), json!(self.ref_source));
        m
    }
}

const DSYHS_IGS_URL: &str =
    "https://data.4tu.nl/ndownloader/items/555b6bdc-0352-4287-bc1c-a47eb62ec901/versions/1";
const DSYHS_IGS_SHA256: &str =
    "98b9c9cab3874105ba52f27a5851fe0a9bc9aba15d926bcdd4750e42f80bf629";

/// Looks up one of the 11 pinned CAD validation benchmark hull specifications.
pub fn cad_hull_spec(name: &str) -> Option<CadHullSpec> {
    match name {
        "kcs" => Some(CadHullSpec {
            name: "kcs",
            url: "https://t2015.nmri.go.jp/file/Geometry_IGES_files/kcs/KCS_hull_SVA.zip",
            sha256: "b9e334853857b819bbddfd549f4599dde7cba57a9540893b873aaae56dc99a20",
            cache_dir: "kcs",
            archive_name: "KCS_hull_SVA.zip",
            member: ArchiveMember::Zip("KCS_hull_SVA/KCS_hull_SVA.igs"),
            source: "KCS hull, SVA IGES (T2015 geometry page; same as G2010 and SIMMAN 2014), full scale in mm",
            scale: 7.2786 / 230_000.0,
            bow_at_plus_x: true,
            z_down: false,
            x_fp: 230_000.0,
            z_wl: 10_800.0,
            z_base: Some(0.0),
            deflection: 3.0,
            default_h: 0.010,
            direct_mesh: false,
            watertight: false,
            lpp_or_lwl_key: "lpp_m",
            l_m: 7.2786,
            bwl_m: 1.0190,
            draft_m: 0.3418,
            volume_ref_m3: 1.6490,
            cb: Some(0.6505),
            ref_source: "T2015 KCS Model 1 particulars (scale 31.599)",
        }),
        "jbc" => Some(CadHullSpec {
            name: "jbc",
            url: "https://t2015.nmri.go.jp/file/Geometry_IGES_files/jbc/JBC_IGES.zip",
            sha256: "e19800ee954f4960ef0ccb5bd764b45774b3200cb5c783fdaf17f6b1661f3f9c",
            cache_dir: "jbc",
            archive_name: "JBC_IGES.zip",
            member: ArchiveMember::Zip("jbc.igs"),
            source: "JBC hull without ESD, NMRI IGES (T2015 geometry page), model scale in mm, origin amidships",
            scale: 1.0e-3,
            bow_at_plus_x: true,
            z_down: false,
            x_fp: 3500.0,
            z_wl: 412.5,
            z_base: Some(0.0),
            deflection: 0.1,
            default_h: 0.010,
            direct_mesh: false,
            watertight: false,
            lpp_or_lwl_key: "lpp_m",
            l_m: 7.0,
            bwl_m: 1.125,
            draft_m: 0.4125,
            volume_ref_m3: 178_369.9 / (40.0 * 40.0 * 40.0),
            cb: Some(0.8580),
            ref_source: "T2015 JBC full-scale particulars (Lpp 280 m) at scale 40",
        }),
        "dtmb5415" => Some(CadHullSpec {
            name: "dtmb5415",
            url: "http://www.simman2008.dk/Technical%20data/ships/Frigate%205415/ship%20data/Geometry/hull%20(FORCE%202004,%20IIHR%202005,%20INSEAN%202005)/5415%20hull%20(FORCE%202004,%20IIHR%202005,%20INSEAN%202005).zip",
            sha256: "daae8a4bca5e586721f2ee71285d390625ec299782d5ee45a4fb22a4e789f50c",
            cache_dir: "dtmb5415",
            archive_name: "5415_hull_(FORCE_2004,_IIHR_2005,_INSEAN_2005).zip",
            member: ArchiveMember::Zip("5415.igs"),
            source: "DTMB 5415 bare hull IGES (SIMMAN 2008: FORCE 2004, IIHR 2005, INSEAN 2005), mm, x = 0 at FP",
            scale: 1.0e-3,
            bow_at_plus_x: false,
            z_down: false,
            x_fp: 0.0,
            z_wl: 248.0,
            z_base: None,
            deflection: 0.1,
            default_h: 0.008,
            direct_mesh: false,
            watertight: false,
            lpp_or_lwl_key: "lpp_m",
            l_m: 5.719,
            bwl_m: 0.768,
            draft_m: 0.248,
            volume_ref_m3: 0.554,
            cb: None,
            ref_source: "SIMMAN 2008 5415 particulars, INSEAN model (scale 24.830)",
        }),
        "kvlcc2" => Some(CadHullSpec {
            name: "kvlcc2",
            url: "http://www.simman2008.dk/KVLCC/KVLCC2/KVLCC2-Hull.zip",
            sha256: "dc032647f00a68d354ede2f4b1ee3d68cd048bc3d34d221c2a8c9aac3a6dd548",
            cache_dir: "kvlcc2",
            archive_name: "KVLCC2-Hull.zip",
            member: ArchiveMember::Zip("kvlcc2.igs"),
            source: "KVLCC2 bare hull IGES (SIMMAN 2008 / G2010 / T2015), full scale in m with bow at x=-320 and +z down",
            scale: 1.0 / 58.0,
            bow_at_plus_x: false,
            z_down: true,
            x_fp: -320.0,
            z_wl: 20.8,
            z_base: Some(0.0),
            deflection: 0.25,
            default_h: 0.010,
            direct_mesh: false,
            watertight: false,
            lpp_or_lwl_key: "lpp_m",
            l_m: 320.0 / 58.0,
            bwl_m: 58.0 / 58.0,
            draft_m: 20.8 / 58.0,
            volume_ref_m3: 312_622.0 / (58.0 * 58.0 * 58.0),
            cb: Some(0.8098),
            ref_source: "SIMMAN 2008 / G2010 KVLCC2 MOERI model particulars (scale 58.0)",
        }),
        "dtc" => Some(CadHullSpec {
            name: "dtc",
            url: "https://develop.openfoam.com/Development/openfoam/-/raw/master/tutorials/multiphase/interFoam/RAS/DTCHull/constant/triSurface/DTC-scaled.stl.gz",
            sha256: "61a60ffca0aae2ffb7703cdaf1bab4de7dfeb719ccc3ea8ae9eadd1932c097a0",
            cache_dir: "dtc",
            archive_name: "DTC-scaled.stl.gz",
            member: ArchiveMember::Direct,
            source: "Duisburg Test Case (DTC) bare hull STL (OpenFOAM tutorial, SVA Potsdam 1:59.407 model scale, m)",
            scale: 1.0,
            bow_at_plus_x: true,
            z_down: false,
            x_fp: 5.976,
            z_wl: 0.244,
            z_base: Some(0.0),
            deflection: 0.0,
            default_h: 0.010,
            direct_mesh: false,
            watertight: false,
            lpp_or_lwl_key: "lpp_m",
            l_m: 5.976,
            bwl_m: 0.859,
            draft_m: 0.244,
            volume_ref_m3: 0.827,
            cb: Some(0.661),
            ref_source: "el Moctar et al. (2012) DTC SVA Potsdam model (scale 59.407)",
        }),
        "dsyhs_sysser01" => Some(CadHullSpec {
            name: "dsyhs_sysser01",
            url: DSYHS_IGS_URL,
            sha256: DSYHS_IGS_SHA256,
            cache_dir: "dsyhs",
            archive_name: "dsyhs_geometries_igs.zip",
            member: ArchiveMember::NestedZip("geometriesIGSmodelscale.zip", "IGS/SYSSER01_surface.igs"),
            source: "DSYHS Sysser 01 bare canoe body IGES (4TU.ResearchData DOI 10.4121/21501330.v1, CC0), model scale mm",
            scale: 1.0e-3,
            bow_at_plus_x: true,
            z_down: false,
            x_fp: 1600.0,
            z_wl: 127.04,
            z_base: Some(0.0),
            deflection: 0.2,
            default_h: 0.005,
            direct_mesh: false,
            watertight: false,
            lpp_or_lwl_key: "lwl_m",
            l_m: 1.600,
            bwl_m: 0.5072,
            draft_m: 0.12704,
            volume_ref_m3: 0.037614,
            cb: Some(0.3648),
            ref_source: "DSYHS_hydrostatics_modelscale.xlsx (4TU DOI 10.4121/21501375.v1)",
        }),
        "dsyhs_sysser16" => Some(CadHullSpec {
            name: "dsyhs_sysser16",
            url: DSYHS_IGS_URL,
            sha256: DSYHS_IGS_SHA256,
            cache_dir: "dsyhs",
            archive_name: "dsyhs_geometries_igs.zip",
            member: ArchiveMember::NestedZip("geometriesIGSmodelscale.zip", "IGS/SYSSER16_surface.igs"),
            source: "DSYHS Sysser 16 bare canoe body IGES (4TU.ResearchData DOI 10.4121/21501330.v1, CC0), model scale mm",
            scale: 1.0e-3,
            bow_at_plus_x: true,
            z_down: false,
            x_fp: 1600.0,
            z_wl: 180.48,
            z_base: Some(0.0),
            deflection: 0.2,
            default_h: 0.005,
            direct_mesh: false,
            watertight: false,
            lpp_or_lwl_key: "lwl_m",
            l_m: 1.600,
            bwl_m: 0.5072,
            draft_m: 0.18048,
            volume_ref_m3: 0.050090,
            cb: Some(0.3420),
            ref_source: "DSYHS_hydrostatics_modelscale.xlsx (4TU DOI 10.4121/21501375.v1)",
        }),
        "dsyhs_sysser19" => Some(CadHullSpec {
            name: "dsyhs_sysser19",
            url: DSYHS_IGS_URL,
            sha256: DSYHS_IGS_SHA256,
            cache_dir: "dsyhs",
            archive_name: "dsyhs_geometries_igs.zip",
            member: ArchiveMember::NestedZip("geometriesIGSmodelscale.zip", "IGS/SYSSER19_surface.igs"),
            source: "DSYHS Sysser 19 bare canoe body IGES (4TU.ResearchData DOI 10.4121/21501330.v1, CC0), model scale mm",
            scale: 1.0e-3,
            bow_at_plus_x: true,
            z_down: false,
            x_fp: 1600.0,
            z_wl: 135.20,
            z_base: Some(0.0),
            deflection: 0.2,
            default_h: 0.005,
            direct_mesh: false,
            watertight: false,
            lpp_or_lwl_key: "lwl_m",
            l_m: 1.600,
            bwl_m: 0.5072,
            draft_m: 0.13520,
            volume_ref_m3: 0.037573,
            cb: Some(0.3425),
            ref_source: "DSYHS_hydrostatics_modelscale.xlsx (4TU DOI 10.4121/21501375.v1)",
        }),
        "dsyhs_sysser20" => Some(CadHullSpec {
            name: "dsyhs_sysser20",
            url: DSYHS_IGS_URL,
            sha256: DSYHS_IGS_SHA256,
            cache_dir: "dsyhs",
            archive_name: "dsyhs_geometries_igs.zip",
            member: ArchiveMember::NestedZip("geometriesIGSmodelscale.zip", "IGS/SYSSER20_surface.igs"),
            source: "DSYHS Sysser 20 bare canoe body IGES (4TU.ResearchData DOI 10.4121/21501330.v1, CC0), model scale mm",
            scale: 1.0e-3,
            bow_at_plus_x: true,
            z_down: false,
            x_fp: 1600.0,
            z_wl: 135.20,
            z_base: Some(0.0),
            deflection: 0.2,
            default_h: 0.005,
            direct_mesh: false,
            watertight: false,
            lpp_or_lwl_key: "lwl_m",
            l_m: 1.600,
            bwl_m: 0.5072,
            draft_m: 0.13520,
            volume_ref_m3: 0.037556,
            cb: Some(0.3423),
            ref_source: "DSYHS_hydrostatics_modelscale.xlsx (4TU DOI 10.4121/21501375.v1)",
        }),
        "usna_n15" => Some(CadHullSpec {
            name: "usna_n15",
            url: "https://zenodo.org/records/23017862/files/N15%20model.stl/content",
            sha256: "93313e08d5a83af886154bde43eda35638344f18651526613699980fd66e7ce6",
            cache_dir: "usna_n15",
            archive_name: "N15_model.stl",
            member: ArchiveMember::Direct,
            source: "USNA N15 double-stepped planing hull watertight STL (Zenodo 23017862, CC-BY-4.0, Franciosa et al. 2026)",
            scale: 1.0,
            bow_at_plus_x: false,
            z_down: false,
            x_fp: -1.075_760_36,
            z_wl: 0.084_757,
            z_base: None,
            deflection: 0.0,
            default_h: 0.005,
            direct_mesh: true,
            watertight: true,
            lpp_or_lwl_key: "lpp_m",
            l_m: 1.559_76,
            bwl_m: 0.337_33,
            draft_m: 0.084_757,
            volume_ref_m3: 0.014_70,
            cb: None,
            ref_source: "Franciosa et al. (2026) USNA N15 model (14.7 kg static displacement)",
        }),
        "onrt_5613" => Some(CadHullSpec {
            name: "onrt_5613",
            url: "https://t2015.nmri.go.jp/file/Geometry_IGES_files/onrt/onrt_wo_gap.zip",
            sha256: "bd747eff8f531ba4c698c4ad87fa52e7a8fa631594e49eb3eccbd2ec5c695685",
            cache_dir: "onrt",
            archive_name: "onrt_wo_gap.zip",
            member: ArchiveMember::Zip("onrt_wo_gap/onr5613-full_appendage_deckhous_mergedR.igs"),
            source: "ONR Tumblehome (ONRT 5613) full-appendage IGES (Tokyo 2015 geometry page, IIHR 1:48.935 model scale)",
            scale: 3.147 / 1000.0,
            bow_at_plus_x: false,
            z_down: false,
            x_fp: 0.0,
            z_wl: 0.0,
            z_base: None,
            deflection: 0.15,
            default_h: 0.005,
            direct_mesh: true,
            watertight: false,
            lpp_or_lwl_key: "lwl_m",
            l_m: 3.147,
            bwl_m: 0.384,
            draft_m: 0.112,
            volume_ref_m3: 0.0726,
            cb: None,
            ref_source: "Tokyo 2015 ONRT Model 5613 IIHR particulars (Delta = 72.6 kg)",
        }),
        _ => None,
    }
}

// ============================================================================
// Exact 3D BVH + 2D-binned Ray-Parity ClosedMeshHull
// ============================================================================

#[derive(Clone, Copy)]
struct BvhNode {
    lo: [f64; 3],
    hi: [f64; 3],
    /// Area-weighted centroid and summed outward area vector (`0.5 * cross(b-a, c-a)`) for
    /// fast Barnes-Hut dipole Generalized Winding Number (Barill et al. 2018).
    centroid: [f64; 3],
    area_vec: [f64; 3],
    radius: f64,
    /// If `count > 0`, leaf range `first..first+count` in `tri_order`; else internal node with
    /// left child `first` and right child `first + 1`.
    first: u32,
    count: u32,
}

/// Exact signed solid angle subtended by oriented triangle `(a, b, c)` at point `p`
/// (Van Oosterom & Strackee 1983), in `[-2pi, 2pi]`.
#[inline]
fn tri_solid_angle(p: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    let ra = [a[0] - p[0], a[1] - p[1], a[2] - p[2]];
    let rb = [b[0] - p[0], b[1] - p[1], b[2] - p[2]];
    let rc = [c[0] - p[0], c[1] - p[1], c[2] - p[2]];
    let la = (ra[0] * ra[0] + ra[1] * ra[1] + ra[2] * ra[2]).sqrt();
    let lb = (rb[0] * rb[0] + rb[1] * rb[1] + rb[2] * rb[2]).sqrt();
    let lc = (rc[0] * rc[0] + rc[1] * rc[1] + rc[2] * rc[2]).sqrt();
    if la == 0.0 || lb == 0.0 || lc == 0.0 {
        return 0.0;
    }
    let num = ra[0] * (rb[1] * rc[2] - rb[2] * rc[1])
        + ra[1] * (rb[2] * rc[0] - rb[0] * rc[2])
        + ra[2] * (rb[0] * rc[1] - rb[1] * rc[0]);
    let ab = ra[0] * rb[0] + ra[1] * rb[1] + ra[2] * rb[2];
    let bc = rb[0] * rc[0] + rb[1] * rc[1] + rb[2] * rc[2];
    let ca = rc[0] * ra[0] + rc[1] * ra[1] + rc[2] * ra[2];
    let den = la * lb * lc + ab * lc + bc * la + ca * lb;
    2.0 * num.atan2(den)
}

#[inline]
fn aabb_point_dist2(p: [f64; 3], lo: [f64; 3], hi: [f64; 3]) -> f64 {
    let dx = (lo[0] - p[0]).max(0.0).max(p[0] - hi[0]);
    let dy = (lo[1] - p[1]).max(0.0).max(p[1] - hi[1]);
    let dz = (lo[2] - p[2]).max(0.0).max(p[2] - hi[2]);
    dx * dx + dy * dy + dz * dz
}

struct TriBvh {
    nodes: Vec<BvhNode>,
    tri_order: Vec<usize>,
}

impl TriBvh {
    fn build(tris: &[([f64; 3], [f64; 3], [f64; 3])]) -> Self {
        let n = tris.len();
        let mut tri_lo = Vec::with_capacity(n);
        let mut tri_hi = Vec::with_capacity(n);
        let mut centroids = Vec::with_capacity(n);
        let mut area_vecs = Vec::with_capacity(n);
        for &(a, b, c) in tris {
            let lo = [
                a[0].min(b[0]).min(c[0]),
                a[1].min(b[1]).min(c[1]),
                a[2].min(b[2]).min(c[2]),
            ];
            let hi = [
                a[0].max(b[0]).max(c[0]),
                a[1].max(b[1]).max(c[1]),
                a[2].max(b[2]).max(c[2]),
            ];
            let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let av = [
                0.5 * (e1[1] * e2[2] - e1[2] * e2[1]),
                0.5 * (e1[2] * e2[0] - e1[0] * e2[2]),
                0.5 * (e1[0] * e2[1] - e1[1] * e2[0]),
            ];
            tri_lo.push(lo);
            tri_hi.push(hi);
            area_vecs.push(av);
            centroids.push([
                (a[0] + b[0] + c[0]) * (1.0 / 3.0),
                (a[1] + b[1] + c[1]) * (1.0 / 3.0),
                (a[2] + b[2] + c[2]) * (1.0 / 3.0),
            ]);
        }
        let mut tri_order: Vec<usize> = (0..n).collect();
        let mut nodes = Vec::with_capacity(n.saturating_mul(2).max(1));
        nodes.push(BvhNode {
            lo: [0.0; 3],
            hi: [0.0; 3],
            centroid: [0.0; 3],
            area_vec: [0.0; 3],
            radius: 0.0,
            first: 0,
            count: n as u32,
        });

        #[allow(clippy::too_many_arguments)]
        fn build_node(
            node_idx: usize,
            start: usize,
            count: usize,
            tri_lo: &[[f64; 3]],
            tri_hi: &[[f64; 3]],
            centroids: &[[f64; 3]],
            area_vecs: &[[f64; 3]],
            tri_order: &mut [usize],
            nodes: &mut Vec<BvhNode>,
        ) {
            let mut lo = [f64::INFINITY; 3];
            let mut hi = [f64::NEG_INFINITY; 3];
            let mut av_sum = [0.0; 3];
            let mut c_sum = [0.0; 3];
            let mut a_sum = 0.0;
            for &ti in &tri_order[start..start + count] {
                for k in 0..3 {
                    lo[k] = lo[k].min(tri_lo[ti][k]);
                    hi[k] = hi[k].max(tri_hi[ti][k]);
                    av_sum[k] += area_vecs[ti][k];
                }
                let a = (area_vecs[ti][0] * area_vecs[ti][0]
                    + area_vecs[ti][1] * area_vecs[ti][1]
                    + area_vecs[ti][2] * area_vecs[ti][2])
                    .sqrt();
                a_sum += a;
                for k in 0..3 {
                    c_sum[k] += a * centroids[ti][k];
                }
            }
            let centroid = if a_sum > 0.0 {
                [c_sum[0] / a_sum, c_sum[1] / a_sum, c_sum[2] / a_sum]
            } else {
                [
                    0.5 * (lo[0] + hi[0]),
                    0.5 * (lo[1] + hi[1]),
                    0.5 * (lo[2] + hi[2]),
                ]
            };
            let rx = (centroid[0] - lo[0]).abs().max((hi[0] - centroid[0]).abs());
            let ry = (centroid[1] - lo[1]).abs().max((hi[1] - centroid[1]).abs());
            let rz = (centroid[2] - lo[2]).abs().max((hi[2] - centroid[2]).abs());
            nodes[node_idx].lo = lo;
            nodes[node_idx].hi = hi;
            nodes[node_idx].centroid = centroid;
            nodes[node_idx].area_vec = av_sum;
            nodes[node_idx].radius = (rx * rx + ry * ry + rz * rz).sqrt();
            if count <= 8 {
                nodes[node_idx].first = start as u32;
                nodes[node_idx].count = count as u32;
                return;
            }
            let ext = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
            let axis = if ext[0] >= ext[1] && ext[0] >= ext[2] {
                0
            } else if ext[1] >= ext[2] {
                1
            } else {
                2
            };
            let mid = count / 2;
            tri_order[start..start + count]
                .select_nth_unstable_by(mid, |&a, &b| centroids[a][axis].total_cmp(&centroids[b][axis]));
            let left_idx = nodes.len();
            nodes.push(BvhNode {
                lo: [0.0; 3],
                hi: [0.0; 3],
                centroid: [0.0; 3],
                area_vec: [0.0; 3],
                radius: 0.0,
                first: 0,
                count: 0,
            });
            nodes.push(BvhNode {
                lo: [0.0; 3],
                hi: [0.0; 3],
                centroid: [0.0; 3],
                area_vec: [0.0; 3],
                radius: 0.0,
                first: 0,
                count: 0,
            });
            nodes[node_idx].first = left_idx as u32;
            nodes[node_idx].count = 0;
            build_node(
                left_idx,
                start,
                mid,
                tri_lo,
                tri_hi,
                centroids,
                area_vecs,
                tri_order,
                nodes,
            );
            build_node(
                left_idx + 1,
                start + mid,
                count - mid,
                tri_lo,
                tri_hi,
                centroids,
                area_vecs,
                tri_order,
                nodes,
            );
        }

        if n > 0 {
            build_node(
                0,
                0,
                n,
                &tri_lo,
                &tri_hi,
                &centroids,
                &area_vecs,
                &mut tri_order,
                &mut nodes,
            );
        }
        Self { nodes, tri_order }
    }

    /// Fast Barnes-Hut dipole Generalized Winding Number `w(p) = (1 / 4pi) sum solid_angle(p, tri)`
    /// (Barill et al. 2018). Immune to small NURBS patch trim gaps and overlapping appendage faces.
    #[inline]
    fn winding_number(&self, p: [f64; 3], tris: &[([f64; 3], [f64; 3], [f64; 3])], beta: f64) -> f64 {
        if self.nodes.is_empty() || tris.is_empty() {
            return 0.0;
        }
        let beta2 = beta * beta;
        let mut omega = 0.0_f64;
        let mut stack = Vec::with_capacity(64);
        stack.push(0usize);
        while let Some(ni) = stack.pop() {
            let node = self.nodes[ni];
            let dx = node.centroid[0] - p[0];
            let dy = node.centroid[1] - p[1];
            let dz = node.centroid[2] - p[2];
            let d2 = dx * dx + dy * dy + dz * dz;
            if node.count == 0 && node.radius > 0.0 && d2 > beta2 * node.radius * node.radius {
                let d3 = d2 * d2.sqrt();
                if d3 > 0.0 && d3.is_finite() {
                    let term = (node.area_vec[0] * dx + node.area_vec[1] * dy + node.area_vec[2] * dz) / d3;
                    if term.is_finite() {
                        omega += term;
                        continue;
                    }
                }
            }
            if node.count > 0 {
                let start = node.first as usize;
                let end = start + node.count as usize;
                for &ti in &self.tri_order[start..end] {
                    let (a, b, c) = tris[ti];
                    omega += tri_solid_angle(p, a, b, c);
                }
            } else {
                let li = node.first as usize;
                stack.push(li + 1);
                stack.push(li);
            }
        }
        omega * (1.0 / (4.0 * std::f64::consts::PI))
    }

    #[inline]
    fn min_dist2(&self, p: [f64; 3], tris: &[([f64; 3], [f64; 3], [f64; 3])]) -> f64 {
        if self.nodes.is_empty() || tris.is_empty() {
            return f64::INFINITY;
        }
        let mut best_d2 = f64::INFINITY;
        let mut stack = Vec::with_capacity(64);
        stack.push((0usize, aabb_point_dist2(p, self.nodes[0].lo, self.nodes[0].hi)));

        while let Some((ni, lb)) = stack.pop() {
            if lb >= best_d2 {
                continue;
            }
            let node = self.nodes[ni];
            if node.count > 0 {
                let start = node.first as usize;
                let end = start + node.count as usize;
                for &ti in &self.tri_order[start..end] {
                    let (a, b, c) = tris[ti];
                    let d2 = point_tri_dist2(p, a, b, c);
                    if d2 < best_d2 {
                        best_d2 = d2;
                    }
                }
            } else {
                let li = node.first as usize;
                let ri = li + 1;
                let dl = aabb_point_dist2(p, self.nodes[li].lo, self.nodes[li].hi);
                let dr = aabb_point_dist2(p, self.nodes[ri].lo, self.nodes[ri].hi);
                if dl <= dr {
                    if dr < best_d2 {
                        stack.push((ri, dr));
                    }
                    if dl < best_d2 {
                        stack.push((li, dl));
                    }
                } else {
                    if dl < best_d2 {
                        stack.push((li, dl));
                    }
                    if dr < best_d2 {
                        stack.push((ri, dr));
                    }
                }
            }
        }
        best_d2
    }
}

#[derive(Clone, Copy)]
struct RayTri2D {
    a1: f64,
    a2: f64,
    aa: f64,
    e1_1: f64,
    e1_2: f64,
    e2_1: f64,
    e2_2: f64,
    inv_det: f64,
    da1: f64,
    da2: f64,
    ta_max: f64,
}

struct RayParityGrid {
    axis: usize,
    ax1: usize,
    ax2: usize,
    lo1: f64,
    lo2: f64,
    inv_w1: f64,
    inv_w2: f64,
    nbins: usize,
    tris: Vec<RayTri2D>,
    bins: Vec<Vec<u32>>,
}

impl RayParityGrid {
    fn build(full_tris: &[([f64; 3], [f64; 3], [f64; 3])], axis: usize, nbins: usize) -> Self {
        let (ax1, ax2) = match axis {
            0 => (1, 2),
            1 => (0, 2),
            _ => (0, 1),
        };
        let mut lo1 = f64::INFINITY;
        let mut hi1 = f64::NEG_INFINITY;
        let mut lo2 = f64::INFINITY;
        let mut hi2 = f64::NEG_INFINITY;
        for &(a, b, c) in full_tris {
            for v in [a, b, c] {
                lo1 = lo1.min(v[ax1]);
                hi1 = hi1.max(v[ax1]);
                lo2 = lo2.min(v[ax2]);
                hi2 = hi2.max(v[ax2]);
            }
        }
        let span1 = (hi1 - lo1).max(1.0e-12);
        let span2 = (hi2 - lo2).max(1.0e-12);
        let inv_w1 = (nbins as f64) / span1;
        let inv_w2 = (nbins as f64) / span2;

        let mut tris = Vec::new();
        let mut bins = vec![Vec::new(); nbins * nbins];
        for &(a, b, c) in full_tris {
            let a1 = a[ax1];
            let a2 = a[ax2];
            let aa = a[axis];
            let e1_1 = b[ax1] - a1;
            let e1_2 = b[ax2] - a2;
            let e2_1 = c[ax1] - a1;
            let e2_2 = c[ax2] - a2;
            let det = e1_1 * e2_2 - e1_2 * e2_1;
            if det.abs() <= 1.0e-15 {
                continue;
            }
            let ti = tris.len() as u32;
            tris.push(RayTri2D {
                a1,
                a2,
                aa,
                e1_1,
                e1_2,
                e2_1,
                e2_2,
                inv_det: 1.0 / det,
                da1: b[axis] - aa,
                da2: c[axis] - aa,
                ta_max: aa.max(b[axis]).max(c[axis]),
            });
            let tmin1 = a1.min(b[ax1]).min(c[ax1]);
            let tmax1 = a1.max(b[ax1]).max(c[ax1]);
            let tmin2 = a2.min(b[ax2]).min(c[ax2]);
            let tmax2 = a2.max(b[ax2]).max(c[ax2]);
            let i0 = (((tmin1 - lo1) * inv_w1).floor() as isize).clamp(0, (nbins - 1) as isize) as usize;
            let i1 = (((tmax1 - lo1) * inv_w1).floor() as isize).clamp(0, (nbins - 1) as isize) as usize;
            let j0 = (((tmin2 - lo2) * inv_w2).floor() as isize).clamp(0, (nbins - 1) as isize) as usize;
            let j1 = (((tmax2 - lo2) * inv_w2).floor() as isize).clamp(0, (nbins - 1) as isize) as usize;
            for i in i0..=i1 {
                for j in j0..=j1 {
                    bins[i * nbins + j].push(ti);
                }
            }
        }
        Self {
            axis,
            ax1,
            ax2,
            lo1,
            lo2,
            inv_w1,
            inv_w2,
            nbins,
            tris,
            bins,
        }
    }

    #[inline]
    fn parity(&self, p: [f64; 3]) -> bool {
        let q1 = p[self.ax1] + 1.13e-7;
        let q2 = p[self.ax2] + 1.79e-7;
        let qa = p[self.axis];
        let bi = ((q1 - self.lo1) * self.inv_w1).floor() as isize;
        let bj = ((q2 - self.lo2) * self.inv_w2).floor() as isize;
        if bi < 0 || bi >= self.nbins as isize || bj < 0 || bj >= self.nbins as isize {
            return false;
        }
        let mut crossings = 0u32;
        for &ti in &self.bins[(bi as usize) * self.nbins + (bj as usize)] {
            let t = self.tris[ti as usize];
            if t.ta_max < qa {
                continue;
            }
            let r1 = q1 - t.a1;
            let r2 = q2 - t.a2;
            let u = (r1 * t.e2_2 - r2 * t.e2_1) * t.inv_det;
            if u < 0.0 || u > 1.0 {
                continue;
            }
            let v = (t.e1_1 * r2 - t.e1_2 * r1) * t.inv_det;
            if v < 0.0 || u + v > 1.0 {
                continue;
            }
            if t.aa + u * t.da1 + v * t.da2 > qa {
                crossings += 1;
            }
        }
        (crossings & 1) == 1
    }
}

/// Symmetric 3D solid defined directly by a closed or sewn triangle mesh (`usna_n15`, `onrt_5613`).
///
/// Exact point-to-triangle distance via 3D BVH over starboard-touching triangles; inside/outside
/// sign via 2D-binned Möller–Trumbore ray parity for watertight meshes, or Barnes–Hut Generalized
/// Winding Number (`w(p) > 0.5`, Barill et al. 2018) over the full oriented mesh for non-watertight
/// sewn/overlapping CAD meshes.
pub struct ClosedMeshHull {
    pub watertight: bool,
    pub full_tris_count: usize,
    pub tris: Vec<([f64; 3], [f64; 3], [f64; 3])>,
    full_tris: Vec<([f64; 3], [f64; 3], [f64; 3])>,
    bvh: TriBvh,
    full_bvh: Option<TriBvh>,
    winding_sign: f64,
    ray_y: Option<RayParityGrid>,
    bbox: ([f64; 3], [f64; 3]),
}

impl ClosedMeshHull {
    pub fn new(raw_tris: &[[f64; 9]], watertight: bool) -> Result<Self, String> {
        let mut full_tris = Vec::with_capacity(raw_tris.len());
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        let mut signed_vol6 = 0.0_f64;
        for t in raw_tris {
            if !t.iter().all(|v| v.is_finite()) {
                return Err("non-finite vertex coordinate in ClosedMeshHull".to_string());
            }
            let a = [t[0], t[1], t[2]];
            let b = [t[3], t[4], t[5]];
            let c = [t[6], t[7], t[8]];
            let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let cr = [
                e1[1] * e2[2] - e1[2] * e2[1],
                e1[2] * e2[0] - e1[0] * e2[2],
                e1[0] * e2[1] - e1[1] * e2[0],
            ];
            let area2 = (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt();
            if area2 > 1.0e-18 {
                for v in [a, b, c] {
                    for k in 0..3 {
                        lo[k] = lo[k].min(v[k]);
                        hi[k] = hi[k].max(v[k]);
                    }
                }
                signed_vol6 += a[0] * (b[1] * c[2] - b[2] * c[1])
                    + a[1] * (b[2] * c[0] - b[0] * c[2])
                    + a[2] * (b[0] * c[1] - b[1] * c[0]);
                full_tris.push((a, b, c));
            }
        }
        if full_tris.is_empty() {
            return Err("ClosedMeshHull has zero non-degenerate triangles".to_string());
        }
        let tris: Vec<_> = full_tris
            .iter()
            .copied()
            .filter(|&(a, b, c)| a[1].max(b[1]).max(c[1]) >= -1.0e-6)
            .collect();
        if tris.is_empty() {
            return Err("ClosedMeshHull has zero starboard-touching triangles".to_string());
        }
        let bvh = TriBvh::build(&tris);
        let (ray_y, full_bvh) = if watertight {
            (Some(RayParityGrid::build(&full_tris, 1, 64)), None)
        } else {
            (None, Some(TriBvh::build(&full_tris)))
        };
        let winding_sign = if signed_vol6 < 0.0 { -1.0 } else { 1.0 };
        let full_tris_count = full_tris.len();
        let bbox = ([lo[0], 0.0, lo[2]], [hi[0], lo[1].abs().max(hi[1].abs()), hi[2]]);
        Ok(Self {
            watertight,
            full_tris_count,
            tris,
            full_tris,
            bvh,
            full_bvh,
            winding_sign,
            ray_y,
            bbox,
        })
    }

    #[inline]
    pub fn inside(&self, p: [f64; 3]) -> bool {
        let (lo, hi) = self.bbox;
        let q = [p[0], p[1].abs(), p[2]];
        if !(q[0] >= lo[0]
            && q[0] <= hi[0]
            && q[1] <= hi[1]
            && q[2] >= lo[2]
            && q[2] <= hi[2])
        {
            return false;
        }
        if let Some(ref ry) = self.ray_y {
            ry.parity(q)
        } else if let Some(ref fbvh) = self.full_bvh {
            (self.winding_sign * fbvh.winding_number(q, &self.full_tris, 2.2)) > 0.5
        } else {
            false
        }
    }
}

impl SdfHullSolid for ClosedMeshHull {
    fn bbox(&self) -> ([f64; 3], [f64; 3]) {
        self.bbox
    }

    fn triangles(&self) -> &[([f64; 3], [f64; 3], [f64; 3])] {
        &self.tris
    }

    fn signed_distance(&self, p: [f64; 3]) -> f64 {
        let q = [p[0], p[1].abs(), p[2]];
        let d = self.bvh.min_dist2(q, &self.tris).sqrt();
        if self.inside(q) { -d } else { d }
    }

    fn volume_below(&self, z_cut: f64) -> f64 {
        let (lo, hi) = self.bbox;
        let z_hi = hi[2].min(z_cut);
        if z_hi <= lo[2] {
            return 0.0;
        }
        let (nx, ny, nz) = (140usize, 48usize, 48usize);
        let dx = (hi[0] - lo[0]) / (nx as f64);
        let dy = (hi[1] - lo[1]) / (ny as f64);
        let dz = (z_hi - lo[2]) / (nz as f64);
        let mut inside_cnt = 0usize;
        for ix in 0..nx {
            let x = lo[0] + ((ix as f64) + 0.5) * dx;
            for iy in 0..ny {
                let y = lo[1] + ((iy as f64) + 0.5) * dy;
                for iz in 0..nz {
                    let z = lo[2] + ((iz as f64) + 0.5) * dz;
                    if self.inside([x, y, z]) {
                        inside_cnt += 1;
                    }
                }
            }
        }
        2.0 * (inside_cnt as f64) * dx * dy * dz
    }
}

// ============================================================================
// Archive resolution, SHA-256 verification, pure-Rust IGES/STL tessellation
// ============================================================================

pub struct ResolvedCadBytes {
    pub file_name: String,
    pub bytes: Vec<u8>,
    pub archive_sha256: Option<String>,
}

fn default_cad_cache_dir() -> PathBuf {
    if let Some(p) = env::var_os("LAMINATE_CAD_CACHE") {
        return PathBuf::from(p);
    }
    let home = env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(env::temp_dir);
    home.join(".cache").join("laminate-physics").join("cad")
}

/// Resolves the CAD file bytes from `cad_override`, checked-in `sources_dir` (`validation/sources/`),
/// or `$LAMINATE_CAD_CACHE` (downloading via `curl` only when missing locally), verifying the
/// pinned archive SHA-256 and extracting any `.zip` / nested `.zip` / `.gz` archive in pure Rust.
pub fn resolve_cad_bytes(
    spec: &CadHullSpec,
    sources_dir: &Path,
    cad_override: Option<&Path>,
) -> Result<ResolvedCadBytes, String> {
    if let Some(path) = cad_override {
        let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let fname = path
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| spec.archive_name.to_string());
        return Ok(ResolvedCadBytes {
            file_name: fname,
            bytes,
            archive_sha256: None,
        });
    }

    // Prefer repository-archived source in validation/sources/ (offline-reproducible)
    let mut archive_path = None;
    for sub in [spec.name, spec.cache_dir] {
        let cand = sources_dir.join(sub).join(spec.archive_name);
        if cand.is_file() {
            archive_path = Some(cand);
            break;
        }
    }
    let archive_path = match archive_path {
        Some(p) => p,
        None => {
            let cache_sub = default_cad_cache_dir().join(spec.cache_dir);
            fs::create_dir_all(&cache_sub)
                .map_err(|e| format!("mkdir {}: {e}", cache_sub.display()))?;
            let dst = cache_sub.join(spec.archive_name);
            if !dst.is_file() {
                let tmp = cache_sub.join(format!("{}.{}.part", spec.archive_name, std::process::id()));
                eprintln!("[{}] downloading {}", spec.name, spec.url);
                let status = Command::new("curl")
                    .args(["-fsSL", "--max-time", "120", "-o"])
                    .arg(&tmp)
                    .arg(spec.url)
                    .status()
                    .map_err(|e| format!("failed to spawn curl to download {}: {e}", spec.url))?;
                if !status.success() {
                    let _ = fs::remove_file(&tmp);
                    return Err(format!("curl download failed for {} (status {status})", spec.url));
                }
                fs::rename(&tmp, &dst)
                    .map_err(|e| format!("rename {} -> {}: {e}", tmp.display(), dst.display()))?;
            }
            dst
        }
    };

    let archive_bytes =
        fs::read(&archive_path).map_err(|e| format!("read {}: {e}", archive_path.display()))?;
    let digest = sha256_bytes(&archive_bytes);
    if !spec.sha256.is_empty() && digest != spec.sha256 {
        return Err(format!(
            "{}: SHA-256 {digest} != pinned {}; check upstream archive before updating pin",
            archive_path.display(),
            spec.sha256
        ));
    }

    let (file_name, bytes) = match spec.member {
        ArchiveMember::Direct => (spec.archive_name.to_string(), archive_bytes),
        ArchiveMember::Zip(member) => {
            let extracted = Inflate::zip_extract_member(&archive_bytes, member)
                .map_err(|e| format!("extract `{member}` from {}: {e}", archive_path.display()))?;
            let base = Path::new(member)
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| member.to_string());
            (base, extracted)
        }
        ArchiveMember::NestedZip(outer, inner) => {
            let outer_bytes = Inflate::zip_extract_member(&archive_bytes, outer)
                .map_err(|e| format!("extract `{outer}` from {}: {e}", archive_path.display()))?;
            let extracted = Inflate::zip_extract_member(&outer_bytes, inner)
                .map_err(|e| format!("extract `{inner}` from `{outer}`: {e}"))?;
            let base = Path::new(inner)
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| inner.to_string());
            (base, extracted)
        }
    };

    Ok(ResolvedCadBytes {
        file_name,
        bytes,
        archive_sha256: Some(digest),
    })
}

/// Tessellates STL / STL.GZ / IGES bytes into `f64` triangles in the CAD file's native units.
pub fn tessellate_cad_bytes(
    resolved: &ResolvedCadBytes,
    spec: &CadHullSpec,
) -> Result<Vec<[f64; 9]>, String> {
    let low = resolved.file_name.to_ascii_lowercase();
    if low.ends_with(".stl.gz") {
        let stl_bytes = Inflate::gzip(&resolved.bytes)
            .map_err(|e| format!("gunzip {}: {e}", resolved.file_name))?;
        return MeshArtifact::read_stl_bytes_f64(&stl_bytes, &resolved.file_name);
    }
    if low.ends_with(".stl") {
        return MeshArtifact::read_stl_bytes_f64(&resolved.bytes, &resolved.file_name);
    }
    let model = CadImporter::read_bytes(&resolved.bytes, None, Some(&resolved.file_name))
        .map_err(|e| format!("CAD import {}: {e}", resolved.file_name))?;
    // Match OpenCASCADE's default `igesread` convention (`xstep.cascade.unit = MM`): IGES models
    // declared in metres (e.g. KCS, DTMB 5415, ONRT 5613) are converted to millimetres before
    // applying the hull spec's `scale`, `x_fp`, `z_wl`, and `deflection` (which are in mm).
    let to_mm = if model.unit_scale > 0.0 {
        model.unit_scale * 1000.0
    } else {
        1.0
    };
    let mut opts = TessellationOptions::new();
    opts.to_metres = false;
    opts.tolerance = if spec.deflection > 0.0 {
        spec.deflection / to_mm
    } else {
        0.0
    };
    opts.heal = spec.direct_mesh;
    opts.parallel = true;
    let tess = Tessellator::tessellate(&model, &opts);
    if tess.triangles.is_empty() {
        return Err(format!("CAD tessellation of {} produced zero triangles", resolved.file_name));
    }
    Ok(tess
        .triangles
        .iter()
        .map(|t| {
            [
                t.a.x * to_mm,
                t.a.y * to_mm,
                t.a.z * to_mm,
                t.b.x * to_mm,
                t.b.y * to_mm,
                t.b.z * to_mm,
                t.c.x * to_mm,
                t.c.y * to_mm,
                t.c.z * to_mm,
            ]
        })
        .collect())
}

// ============================================================================
// Half-breadth ray sampling, hole filling, and CAD fidelity metric
// ============================================================================

fn linspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    if n <= 1 {
        return vec![a];
    }
    let step = (b - a) / ((n - 1) as f64);
    (0..n).map(|i| a + (i as f64) * step).collect()
}

/// Outermost `|y|` of body-frame triangles `tris` along `+y` rays at `(xs[i], zs[j])`.
pub fn sample_half_breadth(tris: &[[f64; 9]], xs: &[f64], zs: &[f64], rel_eps: f64) -> Vec<f64> {
    let nx = xs.len();
    let nz = zs.len();
    let mut hb = vec![0.0_f64; nx * nz];
    for t in tris {
        let ax = t[0];
        let ay = t[1].abs();
        let az = t[2];
        let bx = t[3];
        let by = t[4].abs();
        let bz = t[5];
        let cx = t[6];
        let cy = t[7].abs();
        let cz = t[8];
        let x_min = ax.min(bx).min(cx);
        let x_max = ax.max(bx).max(cx);
        let z_min = az.min(bz).min(cz);
        let z_max = az.max(bz).max(cz);
        let i0 = xs.partition_point(|&v| v < x_min);
        let i1 = xs.partition_point(|&v| v <= x_max);
        let j0 = zs.partition_point(|&v| v < z_min);
        let j1 = zs.partition_point(|&v| v <= z_max);
        if i0 >= i1 || j0 >= j1 {
            continue;
        }
        let d = (bx - ax) * (cz - az) - (cx - ax) * (bz - az);
        if !d.is_finite() || d.abs() <= 1.0e-30 {
            continue;
        }
        let inv_d = 1.0 / d;
        if !inv_d.is_finite() {
            continue;
        }
        for (i, &px) in xs.iter().enumerate().take(i1).skip(i0) {
            let row = i * nz;
            for (j, &pz) in zs.iter().enumerate().take(j1).skip(j0) {
                let u = ((px - ax) * (cz - az) - (cx - ax) * (pz - az)) * inv_d;
                if u < -rel_eps {
                    continue;
                }
                let v = ((bx - ax) * (pz - az) - (px - ax) * (bz - az)) * inv_d;
                if v < -rel_eps || u + v > 1.0 + rel_eps {
                    continue;
                }
                let y = ay + u * (by - ay) + v * (cy - ay);
                if y > hb[row + j] {
                    hb[row + j] = y;
                }
            }
        }
    }
    hb
}

/// Replaces zero nodes surrounded by nonzero neighbours on both sides in `x` or `z`.
pub fn fill_holes(hb: &mut [f64], nx: usize, nz: usize, max_iter: usize) -> usize {
    let mut total = 0usize;
    let mut next = hb.to_vec();
    for _ in 0..max_iter {
        let mut filled = 0usize;
        next.copy_from_slice(hb);
        for i in 0..nx {
            for j in 0..nz {
                let idx = i * nz + j;
                if hb[idx] != 0.0 {
                    continue;
                }
                let lx = if i > 0 { hb[(i - 1) * nz + j] } else { 0.0 };
                let rx = if i + 1 < nx { hb[(i + 1) * nz + j] } else { 0.0 };
                let dz = if j > 0 { hb[i * nz + (j - 1)] } else { 0.0 };
                let uz = if j + 1 < nz { hb[i * nz + (j + 1)] } else { 0.0 };
                let hx = lx > 0.0 && rx > 0.0;
                let hz = dz > 0.0 && uz > 0.0;
                if hx || hz {
                    next[idx] = if hx && hz {
                        0.25 * (lx + rx + dz + uz)
                    } else if hx {
                        0.5 * (lx + rx)
                    } else {
                        0.5 * (dz + uz)
                    };
                    filled += 1;
                }
            }
        }
        if filled == 0 {
            break;
        }
        hb.copy_from_slice(&next);
        total += filled;
    }
    total
}

/// Builds an [`OffsetHull`] by ray-sampling body-frame CAD triangles at spacing `0.5 * h`.
pub fn build_offset_hull_from_mesh(
    body_tris: &[[f64; 9]],
    spec: &CadHullSpec,
    h: f64,
    table_spacing_over_h: f64,
) -> Result<(OffsetHull, usize, Vec<[f64; 9]>), String> {
    if !h.is_finite() || h <= 0.0 {
        return Err(format!("fine spacing h must be finite and > 0 (got {h})"));
    }
    if !table_spacing_over_h.is_finite() || table_spacing_over_h <= 0.0 {
        return Err(format!(
            "table_spacing_over_h must be finite and > 0 (got {table_spacing_over_h})"
        ));
    }
    if body_tris.is_empty() {
        return Err("empty body-frame triangle mesh".to_string());
    }
    let z_base = match spec.z_base {
        None => body_tris
            .iter()
            .flat_map(|t| [t[2], t[5], t[8]])
            .fold(f64::INFINITY, f64::min),
        Some(zb) => spec.scale * (zb - spec.z_wl),
    };
    let kept: Vec<[f64; 9]> = body_tris
        .iter()
        .copied()
        .filter(|t| t[2].max(t[5]).max(t[8]) >= z_base)
        .collect();
    if kept.is_empty() {
        return Err(format!("no triangles remain above z_base={z_base}"));
    }
    let mut x0 = f64::INFINITY;
    let mut x1 = f64::NEG_INFINITY;
    let mut z1 = f64::NEG_INFINITY;
    for t in &kept {
        for k in [0usize, 3, 6] {
            x0 = x0.min(t[k]);
            x1 = x1.max(t[k]);
            z1 = z1.max(t[k + 2]);
        }
    }
    if !(x1 > x0) || !(z_base < 0.0 && z1 > 0.0) {
        return Err(format!(
            "invalid body-frame hull extents: x=[{x0}, {x1}], z=[{z_base}, {z1}]"
        ));
    }
    let d = table_spacing_over_h * h;
    let xs = linspace(x0, x1, (((x1 - x0) / d).ceil() as usize + 1).max(2));
    let nb = (((-z_base) / d).ceil() as usize + 1).max(2);
    let na = ((z1 / d).ceil() as usize + 1).max(2);
    let zb = linspace(z_base, 0.0, nb);
    let za = linspace(0.0, z1, na);
    let mut zs = zb;
    zs.extend_from_slice(&za[1..]);

    let eps_base = 1.0e-6 * (x1 - x0);
    let eps_x0 = eps_base.min(0.25 * (xs[1] - xs[0]));
    let eps_x1 = eps_base.min(0.25 * (xs[xs.len() - 1] - xs[xs.len() - 2]));
    let eps_z0 = eps_base.min(0.25 * (zs[1] - zs[0]));
    let eps_z1 = eps_base.min(0.25 * (zs[zs.len() - 1] - zs[zs.len() - 2]));
    let mut xq = xs.clone();
    let mut zq = zs.clone();
    xq[0] += eps_x0;
    *xq.last_mut().unwrap() -= eps_x1;
    zq[0] += eps_z0;
    *zq.last_mut().unwrap() -= eps_z1;

    let mut hb = sample_half_breadth(&kept, &xq, &zq, 1.0e-9);
    let holes = fill_holes(&mut hb, xs.len(), zs.len(), 10);
    let hull = OffsetHull::new(xs, zs, hb)?;
    Ok((hull, holes, kept))
}

#[derive(Clone, Copy, Debug)]
pub struct CadFidelityReport {
    pub cad_vertices: usize,
    pub cad_dist_p50_over_h: f64,
    pub cad_dist_p99_over_h: f64,
    pub cad_dist_max_over_h: f64,
    pub cad_frac_beyond_half_h: f64,
}

/// Measures distance from unique CAD mesh vertices (folded to `y >= 0`, `z >= z_min`) to the
/// sampled [`OffsetHull`] surface, in units of `h`.
pub fn cad_fidelity(hull: &OffsetHull, tris: &[[f64; 9]], h: f64, z_min: f64) -> CadFidelityReport {
    let mut seen = BTreeSet::new();
    let mut verts = Vec::new();
    for t in tris {
        for k in [0usize, 3, 6] {
            let p = [t[k], t[k + 1], t[k + 2]];
            let key = (
                (if p[0] == 0.0 { 0.0 } else { p[0] }).to_bits(),
                (if p[1] == 0.0 { 0.0 } else { p[1] }).to_bits(),
                (if p[2] == 0.0 { 0.0 } else { p[2] }).to_bits(),
            );
            if seen.insert(key) && p[2] >= z_min {
                verts.push([p[0], p[1].abs(), p[2]]);
            }
        }
    }
    if verts.is_empty() {
        return CadFidelityReport {
            cad_vertices: 0,
            cad_dist_p50_over_h: f64::INFINITY,
            cad_dist_p99_over_h: f64::INFINITY,
            cad_dist_max_over_h: f64::INFINITY,
            cad_frac_beyond_half_h: 1.0,
        };
    }
    let mut dists: Vec<f64> = verts
        .iter()
        .map(|&v| hull.signed_distance(v).abs() / h)
        .collect();
    dists.sort_by(|a, b| a.total_cmp(b));
    let beyond = dists.iter().filter(|&&d| !(d <= 0.5)).count();
    CadFidelityReport {
        cad_vertices: dists.len(),
        cad_dist_p50_over_h: percentile_sorted(&dists, 50.0),
        cad_dist_p99_over_h: percentile_sorted(&dists, 99.0),
        cad_dist_max_over_h: *dists.last().unwrap(),
        cad_frac_beyond_half_h: (beyond as f64) / (dists.len() as f64),
    }
}

// ============================================================================
// High-level CAD hull bake + check pipeline
// ============================================================================

pub enum CadHullSolid {
    Offset {
        hull: OffsetHull,
        holes: usize,
        kept_tris: Vec<[f64; 9]>,
    },
    DirectMesh {
        hull: ClosedMeshHull,
        topology: MeshManifoldAudit,
    },
}

pub struct CadBrickRunResult {
    pub spec: CadHullSpec,
    pub h: f64,
    pub baked: Option<BakedOffsetBrick>,
    pub check: Option<BrickCheckReport>,
    pub fidelity: Option<CadFidelityReport>,
    pub ok: bool,
    pub holes_filled: usize,
    pub table_dims: Option<(usize, usize)>,
    pub cad_triangles: usize,
    pub hull_triangles: usize,
    pub topology: Option<MeshManifoldAudit>,
}

/// Full resolve -> tessellate -> transform -> build solid -> bake -> verify pipeline for one CAD hull.
#[allow(clippy::too_many_arguments)]
pub fn bake_and_check_cad_hull(
    spec: &CadHullSpec,
    sources_dir: &Path,
    out_dir: &Path,
    cad_override: Option<&Path>,
    spacing_scale: f64,
    coarse_factor: usize,
    check_only: bool,
    no_check: bool,
    n_check_pts: usize,
) -> Result<CadBrickRunResult, String> {
    if !check_only {
        fs::create_dir_all(out_dir).map_err(|e| format!("mkdir {}: {e}", out_dir.display()))?;
    }
    let base = out_dir.join(spec.name);
    let h = if check_only {
        let json_path = PathBuf::from(format!("{}.json", base.display()));
        let txt = fs::read_to_string(&json_path)
            .map_err(|e| format!("read {}: {e}", json_path.display()))?;
        let v: Value = serde_json::from_str(&txt)
            .map_err(|e| format!("parse {}: {e}", json_path.display()))?;
        v["spacing"][0]
            .as_f64()
            .ok_or_else(|| format!("missing spacing[0] in {}", json_path.display()))?
    } else {
        spec.default_h * spacing_scale
    };
    if !h.is_finite() || h <= 0.0 {
        return Err(format!("invalid spacing h={h} for {}", spec.name));
    }

    let resolved = resolve_cad_bytes(spec, sources_dir, cad_override)?;
    let raw_tris = tessellate_cad_bytes(&resolved, spec)?;
    let body_tris = MeshArtifact::to_body_frame_f64(
        &raw_tris,
        spec.scale,
        spec.bow_at_plus_x,
        spec.x_fp,
        spec.z_wl,
        spec.z_down,
    );

    let mut info = spec.ref_json();
    info.insert("name".into(), json!(spec.name));
    info.insert("source".into(), json!(spec.source));
    info.insert("url".into(), json!(spec.url));
    info.insert("archive_sha256".into(), json!(resolved.archive_sha256));

    let solid = if spec.direct_mesh {
        let topo = MeshArtifact::audit_manifold_f64(&body_tris, 0.0, 0.005, 2.0e-6)?;
        if spec.watertight && !topo.is_watertight_manifold {
            return Err(format!(
                "[{}] watertight=true mesh failed manifold check: open_edges={} (submerged={}, len={:.4} m), \
                 inconsistent_winding={}, nonmanifold={}, signed_vol={:.5} m^3",
                spec.name,
                topo.open_edges,
                topo.submerged_open_edges,
                topo.submerged_open_length_m,
                topo.inconsistent_winding_edges,
                topo.nonmanifold_edges,
                topo.signed_volume_m3,
            ));
        }
        let hull = ClosedMeshHull::new(&body_tris, spec.watertight)?;
        info.insert("triangles".into(), json!(hull.tris.len()));
        info.insert("direct_mesh".into(), json!(true));
        info.insert("watertight".into(), json!(hull.watertight));
        info.insert(
            "mesh_topology".into(),
            serde_json::to_value(&topo).map_err(|e| e.to_string())?,
        );
        CadHullSolid::DirectMesh {
            hull,
            topology: topo,
        }
    } else {
        let (hull, holes, kept) = build_offset_hull_from_mesh(&body_tris, spec, h, 0.5)?;
        info.insert("triangles".into(), json!(hull.tris.len()));
        info.insert("table_stations".into(), json!(hull.xs.len()));
        info.insert("table_levels".into(), json!(hull.zs.len()));
        info.insert("table_holes_filled".into(), json!(holes));
        CadHullSolid::Offset {
            hull,
            holes,
            kept_tris: kept,
        }
    };

    let (baked, check, fidelity, holes_filled, table_dims, cad_triangles, hull_triangles, topology) =
        match &solid {
            CadHullSolid::DirectMesh { hull, topology } => {
                let baked = if !check_only {
                    let b = bake_hull_two_level(hull, h, coarse_factor, 8)?;
                    write_reference_brick_bundle(&b, &base, Value::Object(info))?;
                    Some(b)
                } else {
                    None
                };
                let check = if !no_check {
                    let gates = if !spec.watertight {
                        // Appended non-watertight IGES hulls (e.g. ONRT 5613 with skeg, bilge
                        // keels, twin shafts/struts/rudders) have tight 3D concave medial-axis
                        // pockets where unprefiltered quadratic B-splines shift by ~0.38h
                        // (~11.5% at phi = band = 3.2h).
                        BrickCheckGates {
                            max_band_max_over_h: 0.65,
                            max_outside_far_rel: 0.15,
                            ..BrickCheckGates::default()
                        }
                    } else {
                        BrickCheckGates::default()
                    };
                    Some(check_brick_hull(
                        hull,
                        Some(spec.volume_ref_m3),
                        &base,
                        n_check_pts,
                        0,
                        gates,
                    )?)
                } else {
                    None
                };
                (
                    baked,
                    check,
                    None,
                    0,
                    None,
                    body_tris.len(),
                    hull.tris.len(),
                    Some(topology.clone()),
                )
            }
            CadHullSolid::Offset {
                hull,
                holes,
                kept_tris,
            } => {
                let baked = if !check_only {
                    let b = bake_hull_two_level(hull, h, coarse_factor, 8)?;
                    write_reference_brick_bundle(&b, &base, Value::Object(info))?;
                    Some(b)
                } else {
                    None
                };
                let (check, fid) = if !no_check {
                    let rep = check_brick_hull(
                        hull,
                        Some(spec.volume_ref_m3),
                        &base,
                        n_check_pts,
                        0,
                        BrickCheckGates::default(),
                    )?;
                    let f = cad_fidelity(hull, kept_tris, h, hull.zs[0]);
                    (Some(rep), Some(f))
                } else {
                    (None, None)
                };
                (
                    baked,
                    check,
                    fid,
                    *holes,
                    Some((hull.xs.len(), hull.zs.len())),
                    kept_tris.len(),
                    hull.tris.len(),
                    None,
                )
            }
        };

    let ok = match (&check, &fidelity) {
        (Some(rep), Some(fid)) => rep.ok && fid.cad_dist_p99_over_h <= 0.5,
        (Some(rep), None) => rep.ok,
        (None, _) => true,
    };

    Ok(CadBrickRunResult {
        spec: *spec,
        h,
        baked,
        check,
        fidelity,
        ok,
        holes_filled,
        table_dims,
        cad_triangles,
        hull_triangles,
        topology,
    })
}
