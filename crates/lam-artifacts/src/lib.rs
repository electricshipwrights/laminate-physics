//! Canonical on-disk data artifacts shared across `laminate-physics` solvers, CLI commands, and viewers.

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub mod field;
pub mod png;

pub use field::{VolumeFieldArtifact, VolumeFieldMeta, WaveFieldArtifact, WaveFieldMeta};
pub use png::{encode_rgb_apng, encode_rgb_png, write_rgb_apng, write_rgb_png};

// ============================================================================
// 1. Hull Station Polygons (`.stations.json`)
// ============================================================================

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct HullStation {
    /// Longitudinal station coordinate `x` [m] (must be non-decreasing across stations).
    pub x: f64,
    /// Closed transverse polygon vertices `[y, z]` [m] (starboard `y > 0`, `z` up; normalized to CCW).
    pub vertices: Vec<[f64; 2]>,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct StationsSpec {
    pub name: String,
    #[serde(default = "default_units_m")]
    pub units: String,
    pub stations: Vec<HullStation>,
}

fn default_units_m() -> String {
    "m".to_string()
}

impl StationsSpec {
    /// Generates a box-barge station specification centered on `z = 0` (`keel = -depth/2`, `deck = +depth/2`).
    pub fn box_barge(length: f64, beam: f64, depth: f64, n_stations: usize) -> Self {
        let ns = n_stations.max(2);
        let hb = 0.5 * beam;
        let hd = 0.5 * depth;
        // Counter-clockwise in (y, z): bottom-left -> bottom-right -> top-right -> top-left
        let verts = vec![[-hb, -hd], [hb, -hd], [hb, hd], [-hb, hd]];
        let stations = (0..ns)
            .map(|i| {
                let x = length * (i as f64) / ((ns - 1) as f64);
                HullStation {
                    x,
                    vertices: verts.clone(),
                }
            })
            .collect();
        Self {
            name: format!("box_barge_{length}x{beam}x{depth}"),
            units: "m".to_string(),
            stations,
        }
    }

    /// Generates an analytic parabolic Wigley hull (`x in [-L/2, +L/2]`, keel at `z = -draft`, deck at `z = +freeboard`).
    pub fn wigley(
        length: f64,
        beam: f64,
        draft: f64,
        freeboard: f64,
        n_stations: usize,
    ) -> Self {
        let ns = n_stations.max(5);
        let hb = 0.5 * beam;
        let stations = (0..ns)
            .map(|i| {
                let u = (i as f64) / ((ns - 1) as f64);
                let x = (u - 0.5) * length;
                let xi = 2.0 * u - 1.0;
                let fx = (1.0 - xi * xi).max(0.0);
                // 7-vertex exact port/starboard symmetric CCW section:
                // keel -> mid-draft starboard -> waterline starboard -> deck starboard -> deck port -> waterline port -> mid-draft port
                let z0 = -draft;
                let z1 = -0.5 * draft;
                let z2 = 0.0;
                let z3 = freeboard;
                let y_at = |z: f64| -> f64 {
                    if z >= 0.0 {
                        hb * fx
                    } else {
                        let s = (-z / draft).clamp(0.0, 1.0);
                        hb * fx * (1.0 - s * s)
                    }
                };
                let y1 = y_at(z1);
                let y2 = y_at(z2).max(1e-6);
                let verts = vec![
                    [0.0, z0],
                    [y1, z1],
                    [y2, z2],
                    [y2, z3],
                    [-y2, z3],
                    [-y2, z2],
                    [-y1, z1],
                ];
                HullStation { x, vertices: verts }
            })
            .collect();
        Self {
            name: format!("wigley_{length}x{beam}x{draft}"),
            units: "m".to_string(),
            stations,
        }
    }

    /// Signed Shoelace area of a 2D polygon in `(y, z)` (`> 0` for counter-clockwise).
    pub fn signed_area_yz(verts: &[[f64; 2]]) -> f64 {
        if verts.len() < 3 {
            return 0.0;
        }
        let mut s = 0.0;
        for i in 0..verts.len() {
            let a = verts[i];
            let b = verts[(i + 1) % verts.len()];
            s += a[0] * b[1] - b[0] * a[1];
        }
        0.5 * s
    }

    /// Validates station ordering & vertex count (`<= 8`), automatically flipping clockwise sections to CCW.
    /// Returns the count of stations whose winding was reversed to CCW.
    pub fn validate_and_normalize_ccw(&mut self) -> Result<usize, String> {
        if self.stations.len() < 2 {
            return Err("StationsSpec requires at least 2 longitudinal stations".to_string());
        }
        let mut flipped = 0usize;
        let mut prev_x: Option<f64> = None;
        for (idx, st) in self.stations.iter_mut().enumerate() {
            if let Some(px) = prev_x
                && st.x < px - 1e-12
            {
                return Err(format!(
                    "stations must be in non-decreasing x order (station {idx} has x={} < {px})",
                    st.x
                ));
            }
            prev_x = Some(st.x);
            if st.vertices.is_empty() || st.vertices.len() > 8 {
                return Err(format!(
                    "station {idx} (x={}) has {} vertices; expected 1..=8",
                    st.x,
                    st.vertices.len()
                ));
            }
            let area = Self::signed_area_yz(&st.vertices);
            if area < -1e-12 {
                st.vertices.reverse();
                flipped += 1;
            }
        }
        Ok(flipped)
    }

    /// Returns `(z_min, z_max)` across all station vertices.
    pub fn z_bounds(&self) -> (f64, f64) {
        let mut z_min = f64::INFINITY;
        let mut z_max = f64::NEG_INFINITY;
        for st in &self.stations {
            for v in &st.vertices {
                z_min = z_min.min(v[1]);
                z_max = z_max.max(v[1]);
            }
        }
        (z_min, z_max)
    }

    /// Packs arbitrary-count stations into `(x, [[y, z]; 8])` by repeating the final vertex of each polygon.
    pub fn pack_stations_8v(&self) -> Result<Vec<(f64, [[f64; 2]; 8])>, String> {
        let mut copy = self.clone();
        copy.validate_and_normalize_ccw()?;
        Ok(copy
            .stations
            .iter()
            .map(|st| {
                let last = *st.vertices.last().unwrap();
                let mut arr = [last; 8];
                for (i, &v) in st.vertices.iter().enumerate() {
                    arr[i] = v;
                }
                (st.x, arr)
            })
            .collect())
    }

    /// Packs up to 9 stations (or resamples linearly if `> 9` stations) into fixed `[(x, [[y, z]; 8]); 9]` for `g3`/`g5`/`g6`.
    pub fn pack_fixed_9_stations(&self) -> Result<[(f64, [[f64; 2]; 8]); 9], String> {
        let packed = self.pack_stations_8v()?;
        if packed.len() <= 9 {
            let last = *packed.last().unwrap();
            let mut out = [last; 9];
            for (i, &s) in packed.iter().enumerate() {
                out[i] = s;
            }
            return Ok(out);
        }
        // Linearly resample in x to 9 stations when S > 9
        let x0 = packed.first().unwrap().0;
        let x1 = packed.last().unwrap().0;
        let mut out = [packed[0]; 9];
        for (k, slot) in out.iter_mut().enumerate() {
            let xq = x0 + (x1 - x0) * (k as f64) / 8.0;
            let mut seg = 0usize;
            while seg + 2 < packed.len() && packed[seg + 1].0 < xq {
                seg += 1;
            }
            let (xa, va) = packed[seg];
            let (xb, vb) = packed[seg + 1];
            let t = if (xb - xa).abs() > 1e-12 {
                ((xq - xa) / (xb - xa)).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let mut verts = [[0.0; 2]; 8];
            for vi in 0..8 {
                verts[vi] = [
                    va[vi][0] + t * (vb[vi][0] - va[vi][0]),
                    va[vi][1] + t * (vb[vi][1] - va[vi][1]),
                ];
            }
            *slot = (xq, verts);
        }
        Ok(out)
    }

    pub fn load_json(path: &Path) -> Result<Self, String> {
        let text = fs::read_to_string(path)
            .map_err(|e| format!("failed reading {}: {e}", path.display()))?;
        let mut spec: Self = serde_json::from_str(&text)
            .map_err(|e| format!("invalid StationsSpec JSON {}: {e}", path.display()))?;
        spec.validate_and_normalize_ccw()?;
        Ok(spec)
    }

    pub fn save_json(&self, path: &Path) -> Result<(), String> {
        if let Some(p) = path.parent()
            && !p.as_os_str().is_empty()
        {
            fs::create_dir_all(p).map_err(|e| format!("mkdir {}: {e}", p.display()))?;
        }
        let text = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        fs::write(path, format!("{text}\n"))
            .map_err(|e| format!("failed writing {}: {e}", path.display()))
    }
}

// ============================================================================
// 2. Variational Bicubic B-Spline Hull CAD Spec (`.vbs.json`)
// ============================================================================

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct VbsConstraintPt {
    pub u: f64,
    pub v: f64,
    #[serde(default = "default_weight")]
    pub weight: f64,
    #[serde(default = "default_side")]
    pub side: i32,
    pub target: [f64; 3],
}

fn default_weight() -> f64 {
    1.0e5
}
fn default_side() -> i32 {
    1
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct VbsChineSpec {
    pub v: f64,
    /// `"hard"` (full-length C^0 triple knot) or `"fading"` (smooth bow -> sharp aft).
    pub mode: String,
    #[serde(default)]
    pub fade_u0: f64,
    #[serde(default = "default_one")]
    pub fade_u1: f64,
    #[serde(default = "default_fade_tan_w")]
    pub tangent_weight: f64,
    #[serde(default)]
    pub curvature_weight: f64,
}

fn default_one() -> f64 {
    1.0
}
fn default_fade_tan_w() -> f64 {
    500.0
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct VbsSymmetrySpec {
    /// `0` = keel `v = 0` row, `1` = `v = 1` row.
    pub edge: i32,
    /// `1` = `y` centerplane.
    pub axis: i32,
    #[serde(default)]
    pub value: f64,
    /// Optional round-bilge zero-slope axis (`2` for `dz/dv = 0` at keel, `-1` to disable).
    #[serde(default = "default_neg_one")]
    pub round_bilge_axis: i32,
    #[serde(default = "default_rb_weight")]
    pub round_bilge_weight: f64,
}

fn default_neg_one() -> i32 {
    -1
}
fn default_rb_weight() -> f64 {
    1.0e7
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct VbsHullSpec {
    pub id: String,
    pub nu: usize,
    pub nv: usize,
    pub u_knots: Vec<f64>,
    pub v_knots: Vec<f64>,
    #[serde(default = "default_stretch_w")]
    pub stretch_weight: f64,
    pub chine: Option<VbsChineSpec>,
    pub symmetry: Option<VbsSymmetrySpec>,
    #[serde(default = "default_true")]
    pub cap_deck: bool,
    #[serde(default = "default_true")]
    pub cap_transom: bool,
    #[serde(default)]
    pub cap_bow: bool,
    pub constraints: Vec<VbsConstraintPt>,
}

fn default_stretch_w() -> f64 {
    0.05
}
fn default_true() -> bool {
    true
}

impl VbsHullSpec {
    pub fn clamped_uniform_knots(n_ctrl: usize) -> Vec<f64> {
        assert!(n_ctrl >= 4);
        let n_spans = n_ctrl - 3;
        let mut k = Vec::with_capacity(n_ctrl + 4);
        k.extend_from_slice(&[0.0; 4]);
        for i in 1..n_spans {
            k.push((i as f64) / (n_spans as f64));
        }
        k.extend_from_slice(&[1.0; 4]);
        k
    }

    /// Analytic 4x4 flat-sided wedge hull matching `lam_cad/hull_cad.guide.md`.
    pub fn wedge(length: f64, half_beam: f64, draft: f64) -> Self {
        let knots = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        let mut constraints = Vec::with_capacity(16);
        for j in 0..4 {
            let v = (j as f64) / 3.0;
            for m in 0..4 {
                let u = (m as f64) / 3.0;
                constraints.push(VbsConstraintPt {
                    u,
                    v,
                    weight: 1.0e6,
                    side: 1,
                    target: [u * length, v * half_beam, -draft * (1.0 - v)],
                });
            }
        }
        Self {
            id: "wedge".to_string(),
            nu: 4,
            nv: 4,
            u_knots: knots.clone(),
            v_knots: knots,
            stretch_weight: 0.05,
            chine: None,
            symmetry: Some(VbsSymmetrySpec {
                edge: 0,
                axis: 1,
                value: 0.0,
                round_bilge_axis: -1,
                round_bilge_weight: 0.0,
            }),
            cap_deck: true,
            cap_transom: true,
            cap_bow: true,
            constraints,
        }
    }

    /// Fair round-bilge Wigley hull (`x in [-L/2, +L/2]`, `y >= 0`, keel `z = -T`, sheer `z = +F`).
    pub fn wigley(length: f64, beam: f64, draft: f64, freeboard: f64) -> Self {
        let nu = 9usize;
        let nv = 6usize;
        let u_knots = Self::clamped_uniform_knots(nu);
        let v_knots = Self::clamped_uniform_knots(nv);
        let hb = 0.5 * beam;
        let mut constraints = Vec::new();
        let n_u_samp = 13usize;
        let n_v_samp = 7usize;
        for iu in 0..n_u_samp {
            let u = (iu as f64) / ((n_u_samp - 1) as f64);
            let x = (u - 0.5) * length;
            let xi = 2.0 * u - 1.0;
            let fx = (1.0 - xi * xi).max(0.0);
            for iv in 0..n_v_samp {
                let v = (iv as f64) / ((n_v_samp - 1) as f64);
                let z = -draft + v * (draft + freeboard);
                let fz = if z < 0.0 {
                    let s = (-z / draft).clamp(0.0, 1.0);
                    1.0 - s * s
                } else {
                    1.0
                };
                let y = if iu == 0 || iu + 1 == n_u_samp || iv == 0 {
                    0.0
                } else {
                    hb * fx * fz
                };
                let w = if iv == 0 || iv + 1 == n_v_samp || iu == 0 || iu + 1 == n_u_samp {
                    5.0e5
                } else {
                    5.0e4
                };
                constraints.push(VbsConstraintPt {
                    u,
                    v,
                    weight: w,
                    side: 1,
                    target: [x, y, z],
                });
            }
        }
        Self {
            id: "wigley".to_string(),
            nu,
            nv,
            u_knots,
            v_knots,
            stretch_weight: 0.05,
            chine: None,
            symmetry: Some(VbsSymmetrySpec {
                edge: 0,
                axis: 1,
                value: 0.0,
                round_bilge_axis: 2,
                round_bilge_weight: 1.0e6,
            }),
            cap_deck: true,
            cap_transom: false,
            cap_bow: false,
            constraints,
        }
    }

    /// Hard-chine warped planing monohull with an interior triple `v`-knot at `v = 0.5`.
    pub fn warped_planing(
        length: f64,
        beam: f64,
        draft_keel: f64,
        freeboard: f64,
        deadrise_aft_deg: f64,
    ) -> Self {
        let nu = 8usize;
        let nv = 7usize; // two 4-control-point spans joined at triple interior knot v = 0.5 (7 + 4 = 11 knots)
        let u_knots = Self::clamped_uniform_knots(nu);
        let v_knots = vec![0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0];
        let hb = 0.5 * beam;
        let tan_beta_aft = deadrise_aft_deg.to_radians().tan();
        let mut constraints = Vec::new();
        let n_u = 11usize;
        for iu in 0..n_u {
            let u = (iu as f64) / ((n_u - 1) as f64);
            let x = (u - 0.5) * length;
            // Taper beam smoothly toward bow (u = 0 -> pointed stem, u = 1 -> wide transom)
            let b_frac = if u == 0.0 {
                0.0
            } else {
                (1.0 - (1.0 - u).powi(3)).sqrt()
            };
            let y_chine = hb * 0.88 * b_frac;
            let y_sheer = hb * b_frac;
            let tan_beta = tan_beta_aft * (1.0 + 0.65 * (1.0 - u));
            let z_keel = -draft_keel * (1.0 - 0.25 * (1.0 - u).powi(2));
            let z_chine = (z_keel + y_chine * tan_beta).min(0.05 * freeboard);
            let z_sheer = freeboard * (1.0 + 0.20 * (1.0 - u));

            // Bottom panel v in [0, 0.5] (side = -1 at chine)
            for &s in &[0.0, 0.25, 0.5] {
                let t = s / 0.5;
                constraints.push(VbsConstraintPt {
                    u,
                    v: s,
                    weight: if s == 0.0 || s == 0.5 || iu == 0 || iu + 1 == n_u {
                        5.0e5
                    } else {
                        8.0e4
                    },
                    side: -1,
                    target: [x, t * y_chine, z_keel + t * (z_chine - z_keel)],
                });
            }
            // Topsides panel v in [0.5, 1.0] (side = +1 at chine)
            for &s in &[0.5, 0.75, 1.0] {
                let t = (s - 0.5) / 0.5;
                constraints.push(VbsConstraintPt {
                    u,
                    v: s,
                    weight: if s == 0.5 || s == 1.0 || iu == 0 || iu + 1 == n_u {
                        5.0e5
                    } else {
                        8.0e4
                    },
                    side: 1,
                    target: [x, y_chine + t * (y_sheer - y_chine), z_chine + t * (z_sheer - z_chine)],
                });
            }
        }
        Self {
            id: "warped-planing".to_string(),
            nu,
            nv,
            u_knots,
            v_knots,
            stretch_weight: 0.05,
            chine: Some(VbsChineSpec {
                v: 0.5,
                mode: "hard".to_string(),
                fade_u0: 0.0,
                fade_u1: 1.0,
                tangent_weight: 0.0,
                curvature_weight: 0.0,
            }),
            symmetry: Some(VbsSymmetrySpec {
                edge: 0,
                axis: 1,
                value: 0.0,
                round_bilge_axis: -1,
                round_bilge_weight: 0.0,
            }),
            cap_deck: true,
            cap_transom: true,
            cap_bow: false,
            constraints,
        }
    }

    pub fn load_json(path: &Path) -> Result<Self, String> {
        let text = fs::read_to_string(path)
            .map_err(|e| format!("failed reading {}: {e}", path.display()))?;
        serde_json::from_str(&text)
            .map_err(|e| format!("invalid VbsHullSpec JSON {}: {e}", path.display()))
    }

    pub fn save_json(&self, path: &Path) -> Result<(), String> {
        if let Some(p) = path.parent()
            && !p.as_os_str().is_empty()
        {
            fs::create_dir_all(p).map_err(|e| format!("mkdir {}: {e}", p.display()))?;
        }
        let text = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        fs::write(path, format!("{text}\n"))
            .map_err(|e| format!("failed writing {}: {e}", path.display()))
    }
}

// ============================================================================
// 3. Triangle Mesh & Watertight STL Artifact (`.stl`)
// ============================================================================

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct MeshAudit {
    pub triangle_count: usize,
    pub bbox_min: [f64; 3],
    pub bbox_max: [f64; 3],
    pub surface_area: f64,
    pub enclosed_volume: f64,
    pub open_edges: usize,
    pub non_manifold_edges: usize,
    pub is_watertight: bool,
}

/// Detailed pre-bake watertight manifold & submerged-crack diagnostic (port of
/// `scripts/bake_cad_bricks.py:check_mesh_manifold`).
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct MeshManifoldAudit {
    pub triangles: usize,
    pub degenerate_triangles: usize,
    pub unique_edges: usize,
    pub open_edges: usize,
    pub nonmanifold_edges: usize,
    pub inconsistent_winding_edges: usize,
    pub submerged_open_edges: usize,
    pub submerged_open_length_m: f64,
    pub signed_volume_m3: f64,
    pub is_watertight_manifold: bool,
}

#[derive(Clone, Debug)]
pub struct MeshArtifact {
    pub name: String,
    /// Packed outward-CCW triangles: `[ax, ay, az, bx, by, bz, cx, cy, cz]` per triangle.
    pub tris: Vec<[f32; 9]>,
}

impl MeshArtifact {
    pub fn box_tris_f64(x0: f64, x1: f64, y0: f64, y1: f64, z0: f64, z1: f64) -> Vec<[f64; 9]> {
        let p000 = [x0, y0, z0];
        let p100 = [x1, y0, z0];
        let p110 = [x1, y1, z0];
        let p010 = [x0, y1, z0];
        let p001 = [x0, y0, z1];
        let p101 = [x1, y0, z1];
        let p111 = [x1, y1, z1];
        let p011 = [x0, y1, z1];
        let tri = |a: [f64; 3], b: [f64; 3], c: [f64; 3]| {
            [a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]]
        };
        vec![
            // Bottom (-z)
            tri(p000, p010, p110),
            tri(p000, p110, p100),
            // Top (+z)
            tri(p001, p101, p111),
            tri(p001, p111, p011),
            // Back (-x)
            tri(p000, p001, p011),
            tri(p000, p011, p010),
            // Front (+x)
            tri(p100, p110, p111),
            tri(p100, p111, p101),
            // Starboard (-y)
            tri(p000, p100, p101),
            tri(p000, p101, p001),
            // Port (+y)
            tri(p010, p011, p111),
            tri(p010, p111, p110),
        ]
    }

    pub fn from_tris_f64(name: impl Into<String>, tris_f64: &[[f64; 9]]) -> Self {
        let tris = tris_f64
            .iter()
            .map(|t| [
                t[0] as f32, t[1] as f32, t[2] as f32,
                t[3] as f32, t[4] as f32, t[5] as f32,
                t[6] as f32, t[7] as f32, t[8] as f32,
            ])
            .collect();
        Self {
            name: name.into(),
            tris,
        }
    }

    pub fn unit_box(lx: f64, ly: f64, lz: f64) -> Self {
        let (hx, hy, hz) = (0.5 * lx, 0.5 * ly, 0.5 * lz);
        Self::from_tris_f64(
            format!("box_{lx}x{ly}x{lz}"),
            &Self::box_tris_f64(-hx, hx, -hy, hy, -hz, hz),
        )
    }

    /// Outward-CCW watertight box barge on `x in [0, length], y in [-beam/2, beam/2], z in [-depth/2, depth/2]`.
    pub fn box_barge(length: f64, beam: f64, depth: f64) -> Self {
        Self::from_tris_f64(
            format!("box_barge_{length}x{beam}x{depth}"),
            &Self::box_tris_f64(0.0, length, -0.5 * beam, 0.5 * beam, -0.5 * depth, 0.5 * depth),
        )
    }

    /// Outward-CCW watertight parabolic Wigley hull (`x in [-L/2, +L/2]`, keel `-draft`, deck `+freeboard`).
    pub fn wigley_tris_f64(
        length: f64,
        beam: f64,
        draft: f64,
        freeboard: f64,
        n_u: usize,
        n_v: usize,
    ) -> Vec<[f64; 9]> {
        let nu = n_u.max(8);
        let nv_sub = n_v.max(4);
        let nv_tot = nv_sub + 1; // nv_sub points from keel (-draft) to WL (0.0), plus deck (+freeboard)
        let hb = 0.5 * beam;
        let tri = |a: [f64; 3], b: [f64; 3], c: [f64; 3]| {
            [a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]]
        };

        // Grid of starboard (y >= 0) surface points: grid[i][j] for i in 0..nu, j in 0..=nv_tot
        let mut grid = vec![vec![[0.0_f64; 3]; nv_tot + 1]; nu];
        for i in 0..nu {
            let u = (i as f64) / ((nu - 1) as f64);
            let x = (u - 0.5) * length;
            let xi = 2.0 * u - 1.0;
            let fx = (1.0 - xi * xi).max(0.0);
            for j in 0..=nv_sub {
                let s = (j as f64) / (nv_sub as f64); // 0 at keel, 1 at WL
                let z = -draft * (1.0 - s);
                let z_norm = 1.0 - s;
                let y = hb * fx * (1.0 - z_norm * z_norm);
                grid[i][j] = [x, y, z];
            }
            grid[i][nv_tot] = [x, hb * fx, freeboard];
        }

        let mir = |p: [f64; 3]| [p[0], -p[1], p[2]];
        let mut tris = Vec::with_capacity(4 * (nu - 1) * nv_tot + 2 * (nu - 1));
        for i in 0..(nu - 1) {
            for j in 0..nv_tot {
                let p00 = grid[i][j];
                let p10 = grid[i + 1][j];
                let p11 = grid[i + 1][j + 1];
                let p01 = grid[i][j + 1];
                // Port (+y) & mirrored starboard (-y) skin with fore-aft symmetric quad diagonals
                // so a symmetric Wigley hull has bit-exact CB_x == 0 and CB_y == 0.
                let m00 = mir(p00);
                let m10 = mir(p10);
                let m11 = mir(p11);
                let m01 = mir(p01);
                if 2 * i < nu - 1 {
                    tris.push(tri(p00, p01, p11));
                    tris.push(tri(p00, p11, p10));
                    tris.push(tri(m00, m11, m01));
                    tris.push(tri(m00, m10, m11));
                } else {
                    tris.push(tri(p00, p01, p10));
                    tris.push(tri(p01, p11, p10));
                    tris.push(tri(m00, m10, m01));
                    tris.push(tri(m01, m10, m11));
                }
            }
            // Deck cap (+z outward)
            let p0 = grid[i][nv_tot];
            let p1 = grid[i + 1][nv_tot];
            let m0 = mir(p0);
            let m1 = mir(p1);
            if i > 0 {
                tris.push(tri(p0, m0, m1));
            }
            if i + 2 < nu {
                tris.push(tri(p0, m1, p1));
            }
        }
        tris
    }

    pub fn wigley(
        length: f64,
        beam: f64,
        draft: f64,
        freeboard: f64,
        n_u: usize,
        n_v: usize,
    ) -> Self {
        Self::from_tris_f64(
            format!("wigley_{length}x{beam}x{draft}"),
            &Self::wigley_tris_f64(length, beam, draft, freeboard, n_u, n_v),
        )
    }

    pub fn audit(&self) -> MeshAudit {
        let mut bmin = [f64::INFINITY; 3];
        let mut bmax = [f64::NEG_INFINITY; 3];
        let mut area = 0.0f64;
        let mut vol6 = 0.0f64;

        for t in &self.tris {
            let a = [t[0] as f64, t[1] as f64, t[2] as f64];
            let b = [t[3] as f64, t[4] as f64, t[5] as f64];
            let c = [t[6] as f64, t[7] as f64, t[8] as f64];
            for p in [a, b, c] {
                for k in 0..3 {
                    bmin[k] = bmin[k].min(p[k]);
                    bmax[k] = bmax[k].max(p[k]);
                }
            }
            let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let cr = [
                ab[1] * ac[2] - ab[2] * ac[1],
                ab[2] * ac[0] - ab[0] * ac[2],
                ab[0] * ac[1] - ab[1] * ac[0],
            ];
            let nrm = (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt();
            area += 0.5 * nrm;
            let bc = [
                b[1] * c[2] - b[2] * c[1],
                b[2] * c[0] - b[0] * c[2],
                b[0] * c[1] - b[1] * c[0],
            ];
            vol6 += a[0] * bc[0] + a[1] * bc[1] + a[2] * bc[2];
        }
        if self.tris.is_empty() {
            bmin = [0.0; 3];
            bmax = [0.0; 3];
        }

        // Quantized directed half-edge pairing check (ignoring zero-area degenerate padding triangles)
        let diag = ((bmax[0] - bmin[0]).powi(2)
            + (bmax[1] - bmin[1]).powi(2)
            + (bmax[2] - bmin[2]).powi(2))
        .sqrt()
        .max(1e-9);
        let scale = 1.0e7 / diag;
        let qpt = |x: f32, y: f32, z: f32| -> (i64, i64, i64) {
            (
                (((x as f64) - bmin[0]) * scale).round() as i64,
                (((y as f64) - bmin[1]) * scale).round() as i64,
                (((z as f64) - bmin[2]) * scale).round() as i64,
            )
        };

        let mut undirected: HashMap<((i64, i64, i64), (i64, i64, i64)), (usize, usize)> =
            HashMap::new();
        for t in &self.tris {
            let p0 = qpt(t[0], t[1], t[2]);
            let p1 = qpt(t[3], t[4], t[5]);
            let p2 = qpt(t[6], t[7], t[8]);
            if p0 == p1 || p1 == p2 || p2 == p0 {
                continue;
            }
            for (u, v) in [(p0, p1), (p1, p2), (p2, p0)] {
                let (key, fwd) = if u < v { ((u, v), true) } else { ((v, u), false) };
                let entry = undirected.entry(key).or_insert((0, 0));
                if fwd {
                    entry.0 += 1;
                } else {
                    entry.1 += 1;
                }
            }
        }

        let mut open_edges = 0usize;
        let mut non_manifold_edges = 0usize;
        for &(fwd_cnt, rev_cnt) in undirected.values() {
            let tot = fwd_cnt + rev_cnt;
            if tot == 1 {
                open_edges += 1;
            } else if fwd_cnt != 1 || rev_cnt != 1 {
                non_manifold_edges += 1;
            }
        }

        MeshAudit {
            triangle_count: self.tris.len(),
            bbox_min: bmin,
            bbox_max: bmax,
            surface_area: area,
            enclosed_volume: vol6 / 6.0,
            open_edges,
            non_manifold_edges,
            is_watertight: !undirected.is_empty() && open_edges == 0 && non_manifold_edges == 0,
        }
    }

    /// Transform a raw `f64` triangle list into body frame (`scale`, `bow_at_plus_x`, `x_fp`,
    /// `z_wl`, `z_down`), preserving outward right-handed triangle winding under odd reflections.
    pub fn to_body_frame_f64(
        tris: &[[f64; 9]],
        scale: f64,
        bow_at_plus_x: bool,
        x_fp: f64,
        z_wl: f64,
        z_down: bool,
    ) -> Vec<[f64; 9]> {
        let sx = if bow_at_plus_x { -scale } else { scale };
        let sz = if z_down { -1.0 } else { 1.0 };
        let flip = (sx * sz) < 0.0;
        let xform = |x: f64, y: f64, z: f64| [sx * (x - x_fp), scale * y, scale * (sz * z - z_wl)];
        tris.iter()
            .map(|t| {
                let p0 = xform(t[0], t[1], t[2]);
                let p1 = xform(t[3], t[4], t[5]);
                let p2 = xform(t[6], t[7], t[8]);
                if flip {
                    [p0[0], p0[1], p0[2], p2[0], p2[1], p2[2], p1[0], p1[1], p1[2]]
                } else {
                    [p0[0], p0[1], p0[2], p1[0], p1[1], p1[2], p2[0], p2[1], p2[2]]
                }
            })
            .collect()
    }

    /// Pre-bake topological manifoldness & submerged-open-edge check over `f64` triangles
    /// (welding vertices within Euclidean distance `<= weld_tol`, dropping geometric zero-area
    /// collinear triangles (`area2 <= 1e-16`), and classifying open / non-manifold /
    /// inconsistent-winding / submerged edges).
    ///
    /// Note: `degenerate_triangles` counts geometric zero-area triangles (`area2 <= 1e-16`),
    /// matching `scripts/bake_cad_bricks.py:check_mesh_manifold`; triangles that collapse only
    /// after vertex welding (`a == b || b == c || c == a`) are skipped during half-edge assembly.
    pub fn audit_manifold_f64(
        tris: &[[f64; 9]],
        z_wl: f64,
        submerged_tol: f64,
        weld_tol: f64,
    ) -> Result<MeshManifoldAudit, String> {
        if tris.is_empty() {
            return Err("expected non-empty triangle list".to_string());
        }
        if !z_wl.is_finite() || !submerged_tol.is_finite() {
            return Err(format!("non-finite waterline/tolerance: z_wl={z_wl}, submerged_tol={submerged_tol}"));
        }
        if !weld_tol.is_finite() || weld_tol < 0.0 {
            return Err(format!("weld_tol must be finite and >= 0 (got {weld_tol})"));
        }
        let n_tri = tris.len();
        let n_pts = n_tri * 3;
        let mut pts = Vec::with_capacity(n_pts);
        for (ti, t) in tris.iter().enumerate() {
            if !t.iter().all(|v| v.is_finite()) {
                return Err(format!("non-finite vertex coordinate in triangle {ti}"));
            }
            pts.push([t[0], t[1], t[2]]);
            pts.push([t[3], t[4], t[5]]);
            pts.push([t[6], t[7], t[8]]);
        }

        // Exact Euclidean vertex welding via 27-cell spatial grid hash + union-find
        let mut parent: Vec<usize> = (0..n_pts).collect();
        fn find_root(parent: &mut [usize], mut x: usize) -> usize {
            while parent[x] != x {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            x
        }
        let canon_bits = |x: f64| -> i64 { (if x == 0.0 { 0.0_f64 } else { x }).to_bits() as i64 };
        let mut grid: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::new();
        // Pad cell width slightly above weld_tol so pairs at Euclidean distance <= weld_tol
        // can never straddle two cell boundaries due to floating-point rounding.
        let cell_w = weld_tol * (1.0 + 1.0e-9);
        let tol2 = weld_tol * weld_tol;
        for (idx, p) in pts.iter().enumerate() {
            let cell = if weld_tol > 0.0 {
                let mut c = [0i64; 3];
                for k in 0..3 {
                    let q = (p[k] / cell_w).floor();
                    if !q.is_finite() || q.abs() > 4.0e18 {
                        return Err(format!(
                            "vertex coordinate {} exceeds spatial-hash range for weld_tol={weld_tol}",
                            p[k]
                        ));
                    }
                    c[k] = q as i64;
                }
                (c[0], c[1], c[2])
            } else {
                (canon_bits(p[0]), canon_bits(p[1]), canon_bits(p[2]))
            };
            if weld_tol > 0.0 {
                for di in -1..=1 {
                    for dj in -1..=1 {
                        for dk in -1..=1 {
                            if let Some(bucket) = grid.get(&(cell.0 + di, cell.1 + dj, cell.2 + dk)) {
                                for &other in bucket {
                                    let q = pts[other];
                                    let d2 = (p[0] - q[0]).powi(2)
                                        + (p[1] - q[1]).powi(2)
                                        + (p[2] - q[2]).powi(2);
                                    if d2 <= tol2 {
                                        let ra = find_root(&mut parent, idx);
                                        let rb = find_root(&mut parent, other);
                                        if ra != rb {
                                            parent[ra.max(rb)] = ra.min(rb);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            } else if let Some(bucket) = grid.get(&cell) {
                for &other in bucket {
                    if pts[other] == *p {
                        let ra = find_root(&mut parent, idx);
                        let rb = find_root(&mut parent, other);
                        if ra != rb {
                            parent[ra.max(rb)] = ra.min(rb);
                        }
                    }
                }
            }
            grid.entry(cell).or_default().push(idx);
        }
        let mut vid = vec![0usize; n_pts];
        for i in 0..n_pts {
            vid[i] = find_root(&mut parent, i);
        }

        let mut degenerate_triangles = 0usize;
        let mut vol6 = 0.0_f64;
        let mut edge_dirs: HashMap<(usize, usize), Vec<i32>> = HashMap::new();
        let mut edge_pts: HashMap<(usize, usize), ([f64; 3], [f64; 3])> = HashMap::new();

        for (ti, t) in tris.iter().enumerate() {
            let v0 = [t[0], t[1], t[2]];
            let v1 = [t[3], t[4], t[5]];
            let v2 = [t[6], t[7], t[8]];
            let e1 = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]];
            let e2 = [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]];
            let cr = [
                e1[1] * e2[2] - e1[2] * e2[1],
                e1[2] * e2[0] - e1[0] * e2[2],
                e1[0] * e2[1] - e1[1] * e2[0],
            ];
            let area2 = (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt();
            let v1xv2 = [
                v1[1] * v2[2] - v1[2] * v2[1],
                v1[2] * v2[0] - v1[0] * v2[2],
                v1[0] * v2[1] - v1[1] * v2[0],
            ];
            vol6 += v0[0] * v1xv2[0] + v0[1] * v1xv2[1] + v0[2] * v1xv2[2];
            if !(area2 > 1.0e-16) {
                degenerate_triangles += 1;
                continue;
            }
            let a = vid[3 * ti];
            let b = vid[3 * ti + 1];
            let c = vid[3 * ti + 2];
            if a == b || b == c || c == a {
                continue;
            }
            let tv = [v0, v1, v2];
            for (u, v, pi, pj) in [(a, b, 0, 1), (b, c, 1, 2), (c, a, 2, 0)] {
                let (key, sgn) = if u < v { ((u, v), 1) } else { ((v, u), -1) };
                edge_dirs.entry(key).or_default().push(sgn);
                edge_pts.entry(key).or_insert((tv[pi], tv[pj]));
            }
        }

        let signed_volume_m3 = vol6 / 6.0;
        let z_cut = z_wl - submerged_tol;
        let mut open_edges = 0usize;
        let mut nonmanifold_edges = 0usize;
        let mut inconsistent_winding_edges = 0usize;
        let mut submerged_open_edges = 0usize;
        let mut submerged_open_length_m = 0.0_f64;

        for (key, dirs) in &edge_dirs {
            match dirs.len() {
                1 => {
                    open_edges += 1;
                    let (p0, p1) = edge_pts[key];
                    if p0[2].min(p1[2]) < z_cut {
                        submerged_open_edges += 1;
                        submerged_open_length_m += ((p1[0] - p0[0]).powi(2)
                            + (p1[1] - p0[1]).powi(2)
                            + (p1[2] - p0[2]).powi(2))
                        .sqrt();
                    }
                }
                2 => {
                    if dirs[0] + dirs[1] != 0 {
                        inconsistent_winding_edges += 1;
                    }
                }
                _ => {
                    nonmanifold_edges += 1;
                }
            }
        }

        let is_watertight_manifold = !edge_dirs.is_empty()
            && open_edges == 0
            && nonmanifold_edges == 0
            && inconsistent_winding_edges == 0
            && signed_volume_m3 > 0.0;

        Ok(MeshManifoldAudit {
            triangles: n_tri,
            degenerate_triangles,
            unique_edges: edge_dirs.len(),
            open_edges,
            nonmanifold_edges,
            inconsistent_winding_edges,
            submerged_open_edges,
            submerged_open_length_m,
            signed_volume_m3,
            is_watertight_manifold,
        })
    }

    pub fn write_binary_stl(&self, path: &Path) -> Result<(), String> {
        if let Some(p) = path.parent()
            && !p.as_os_str().is_empty()
        {
            fs::create_dir_all(p).map_err(|e| format!("mkdir {}: {e}", p.display()))?;
        }
        let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
        let mut w = BufWriter::new(f);
        let mut hdr = [0u8; 80];
        let title = format!("laminate-physics {}", self.name);
        let bytes = title.as_bytes();
        let n = bytes.len().min(79);
        hdr[..n].copy_from_slice(&bytes[..n]);
        w.write_all(&hdr).map_err(|e| e.to_string())?;
        let count = u32::try_from(self.tris.len()).map_err(|_| "mesh exceeds u32::MAX triangles")?;
        w.write_all(&count.to_le_bytes()).map_err(|e| e.to_string())?;
        for t in &self.tris {
            let ab = [t[3] - t[0], t[4] - t[1], t[5] - t[2]];
            let ac = [t[6] - t[0], t[7] - t[1], t[8] - t[2]];
            let cr = [
                ab[1] * ac[2] - ab[2] * ac[1],
                ab[2] * ac[0] - ab[0] * ac[2],
                ab[0] * ac[1] - ab[1] * ac[0],
            ];
            let len = (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt();
            let nrm = if len > 1e-20 {
                [cr[0] / len, cr[1] / len, cr[2] / len]
            } else {
                [0.0, 0.0, 0.0]
            };
            for v in nrm {
                w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
            }
            for &v in t {
                w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
            }
            w.write_all(&0u16.to_le_bytes()).map_err(|e| e.to_string())?;
        }
        w.flush().map_err(|e| e.to_string())
    }

    /// Parses binary or ASCII STL bytes directly into `f64` triangles `[x0,y0,z0, x1,y1,z1, x2,y2,z2]`.
    pub fn read_stl_bytes_f64(data: &[u8], label: &str) -> Result<Vec<[f64; 9]>, String> {
        if data.len() >= 84 {
            let tri_cnt = u32::from_le_bytes(data[80..84].try_into().unwrap()) as usize;
            if 84usize.saturating_add(tri_cnt.saturating_mul(50)) == data.len() {
                let mut tris = Vec::with_capacity(tri_cnt);
                for i in 0..tri_cnt {
                    let base = 84 + i * 50 + 12; // skip 12B facet normal
                    let mut tri = [0.0f64; 9];
                    for (k, slot) in tri.iter_mut().enumerate() {
                        let off = base + k * 4;
                        let v = f32::from_le_bytes(data[off..off + 4].try_into().unwrap()) as f64;
                        if !v.is_finite() {
                            return Err(format!("{label}: non-finite float in binary STL triangle {i}"));
                        }
                        *slot = v;
                    }
                    tris.push(tri);
                }
                return Ok(tris);
            }
        }

        // Fallback: ASCII STL parser
        let text = std::str::from_utf8(data)
            .map_err(|_| format!("{label}: unrecognized binary/ASCII STL"))?;
        let mut verts: Vec<f64> = Vec::new();
        for (line_no, line) in text.lines().enumerate() {
            let trimmed = line.trim();
            if let Some(rest) = trimmed.strip_prefix("vertex")
                && rest.starts_with(char::is_whitespace)
            {
                let toks: Vec<&str> = rest.split_whitespace().collect();
                if toks.len() != 3 {
                    return Err(format!(
                        "{label}:{}: expected 3 floats after `vertex`, got {}",
                        line_no + 1,
                        toks.len()
                    ));
                }
                for tok in toks {
                    let v: f64 = tok.parse().map_err(|e| {
                        format!("{label}:{}: invalid vertex float `{tok}`: {e}", line_no + 1)
                    })?;
                    if !v.is_finite() {
                        return Err(format!(
                            "{label}:{}: non-finite vertex coordinate `{tok}`",
                            line_no + 1
                        ));
                    }
                    verts.push(v);
                }
            }
        }
        if verts.is_empty() || verts.len() % 9 != 0 {
            return Err(format!("{label}: no valid triangles found in STL"));
        }
        Ok(verts
            .chunks_exact(9)
            .map(|c| c.try_into().unwrap())
            .collect())
    }

    pub fn read_stl(path: &Path) -> Result<Self, String> {
        let mut data = Vec::new();
        File::open(path)
            .and_then(|mut f| f.read_to_end(&mut data))
            .map_err(|e| format!("failed reading {}: {e}", path.display()))?;
        let stem = path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "mesh".to_string());

        if data.len() >= 84 {
            let tri_cnt = u32::from_le_bytes(data[80..84].try_into().unwrap()) as usize;
            if 84usize.saturating_add(tri_cnt.saturating_mul(50)) == data.len() {
                let mut tris = Vec::with_capacity(tri_cnt);
                for i in 0..tri_cnt {
                    let base = 84 + i * 50 + 12; // skip 12B facet normal
                    let mut tri = [0.0f32; 9];
                    for (k, slot) in tri.iter_mut().enumerate() {
                        let off = base + k * 4;
                        *slot = f32::from_le_bytes(data[off..off + 4].try_into().unwrap());
                    }
                    tris.push(tri);
                }
                return Ok(Self { name: stem, tris });
            }
        }

        // Fallback: ASCII STL parser
        let text = String::from_utf8(data)
            .map_err(|_| format!("{}: unrecognized binary/ASCII STL", path.display()))?;
        let mut verts: Vec<f32> = Vec::new();
        for (line_no, line) in text.lines().enumerate() {
            let trimmed = line.trim();
            if let Some(rest) = trimmed.strip_prefix("vertex")
                && rest.starts_with(char::is_whitespace)
            {
                let toks: Vec<&str> = rest.split_whitespace().collect();
                if toks.len() != 3 {
                    return Err(format!(
                        "{}:{}: expected 3 floats after `vertex`, got {}",
                        path.display(),
                        line_no + 1,
                        toks.len()
                    ));
                }
                for tok in toks {
                    let v: f32 = tok.parse().map_err(|e| {
                        format!(
                            "{}:{}: invalid vertex float `{tok}`: {e}",
                            path.display(),
                            line_no + 1
                        )
                    })?;
                    if !v.is_finite() {
                        return Err(format!(
                            "{}:{}: non-finite vertex coordinate `{tok}`",
                            path.display(),
                            line_no + 1
                        ));
                    }
                    verts.push(v);
                }
            }
        }
        if verts.is_empty() || verts.len() % 9 != 0 {
            return Err(format!("{}: no valid triangles found in STL", path.display()));
        }
        let tris = verts
            .chunks_exact(9)
            .map(|c| c.try_into().unwrap())
            .collect();
        Ok(Self { name: stem, tris })
    }
}

// ============================================================================
// 4. Format-v2 Two-Level `SDFBrick` (`<base>.{json,blocks.bin,pool.bin,coarse.bin}`)
// ============================================================================

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct SdfCoarseMeta {
    pub dims: [usize; 3],
    pub origin: [f64; 3],
    pub spacing: [f64; 3],
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct SdfBrickMeta {
    pub format_version: u32,
    pub dims: [usize; 3],
    pub origin: [f64; 3],
    pub spacing: [f64; 3],
    pub block_size: usize,
    pub block_dims: [usize; 3],
    #[serde(alias = "activeBlockCount")]
    pub active_blocks: usize,
    pub sym_axis: i32,
    pub sym_value: f64,
    #[serde(default)]
    pub band: f64,
    pub coarse: SdfCoarseMeta,
}

#[derive(Clone, Debug)]
pub struct SdfBrickArtifact {
    pub meta: SdfBrickMeta,
    pub slots: Vec<i32>,
    pub pool: Vec<f32>,
    pub coarse: Vec<f32>,
}

impl SdfBrickArtifact {
    /// Normalizes `<base>` path (strips trailing `.json` if passed `foo.json` or `foo.sdf.json`).
    pub fn resolve_base_path(path: &Path) -> PathBuf {
        let s = path.to_string_lossy();
        if let Some(stripped) = s.strip_suffix(".json") {
            PathBuf::from(stripped)
        } else {
            path.to_path_buf()
        }
    }

    pub fn write_laminate(&self, base_or_json: &Path) -> Result<PathBuf, String> {
        let base = Self::resolve_base_path(base_or_json);
        if let Some(p) = base.parent()
            && !p.as_os_str().is_empty()
        {
            fs::create_dir_all(p).map_err(|e| format!("mkdir {}: {e}", p.display()))?;
        }
        let s = base.to_string_lossy();
        let json_path = PathBuf::from(format!("{s}.json"));
        let blocks_path = PathBuf::from(format!("{s}.blocks.bin"));
        let pool_path = PathBuf::from(format!("{s}.pool.bin"));
        let coarse_path = PathBuf::from(format!("{s}.coarse.bin"));

        let meta_txt = serde_json::to_string_pretty(&self.meta).map_err(|e| e.to_string())?;
        fs::write(&json_path, format!("{meta_txt}\n"))
            .map_err(|e| format!("write {}: {e}", json_path.display()))?;

        write_i32_le(&blocks_path, &self.slots)?;
        write_f32_le(&pool_path, &self.pool)?;
        write_f32_le(&coarse_path, &self.coarse)?;
        Ok(json_path)
    }

    pub fn read_laminate(base_or_json: &Path) -> Result<Self, String> {
        let base = Self::resolve_base_path(base_or_json);
        let s = base.to_string_lossy();
        let json_path = PathBuf::from(format!("{s}.json"));
        let text = fs::read_to_string(&json_path)
            .map_err(|e| format!("read {}: {e}", json_path.display()))?;
        let meta: SdfBrickMeta = serde_json::from_str(&text)
            .map_err(|e| format!("invalid SDFBrick JSON {}: {e}", json_path.display()))?;
        if meta.format_version != 2 {
            return Err(format!(
                "{}: unsupported SDFBrick formatVersion {} (expected 2)",
                json_path.display(),
                meta.format_version
            ));
        }
        let slots = read_i32_le(&PathBuf::from(format!("{s}.blocks.bin")))?;
        let pool = read_f32_le(&PathBuf::from(format!("{s}.pool.bin")))?;
        let coarse = read_f32_le(&PathBuf::from(format!("{s}.coarse.bin")))?;
        let brick = Self {
            meta,
            slots,
            pool,
            coarse,
        };
        brick.validate().map_err(|e| format!("{}: {e}", json_path.display()))?;
        Ok(brick)
    }

    /// Validates structural invariants so `sample_phi` and GPU kernels never divide by zero or index OOB.
    pub fn validate(&self) -> Result<(), String> {
        let m = &self.meta;
        if m.format_version != 2 {
            return Err(format!("unsupported formatVersion {} (expected 2)", m.format_version));
        }
        if m.block_size == 0 {
            return Err("blockSize must be >= 1".to_string());
        }
        for k in 0..3 {
            if m.dims[k] < 2 {
                return Err(format!("fine dims[{k}] = {} must be >= 2", m.dims[k]));
            }
            if !m.spacing[k].is_finite() || m.spacing[k] <= 0.0 {
                return Err(format!("fine spacing[{k}] = {} must be finite and > 0", m.spacing[k]));
            }
            if !m.origin[k].is_finite() {
                return Err(format!("fine origin[{k}] must be finite"));
            }
            let expect_bd = m.dims[k].div_ceil(m.block_size);
            if m.block_dims[k] != expect_bd {
                return Err(format!(
                    "blockDims[{k}] = {} does not match ceil(dims[{k}]/blockSize) = {expect_bd}",
                    m.block_dims[k]
                ));
            }
            if m.coarse.dims[k] < 2 {
                return Err(format!("coarse dims[{k}] = {} must be >= 2", m.coarse.dims[k]));
            }
            if !m.coarse.spacing[k].is_finite() || m.coarse.spacing[k] <= 0.0 {
                return Err(format!(
                    "coarse spacing[{k}] = {} must be finite and > 0",
                    m.coarse.spacing[k]
                ));
            }
            if !m.coarse.origin[k].is_finite() {
                return Err(format!("coarse origin[{k}] must be finite"));
            }
        }
        if !m.sym_value.is_finite() {
            return Err("symValue must be finite".to_string());
        }
        let expect_slots = m.block_dims[0]
            .checked_mul(m.block_dims[1])
            .and_then(|v| v.checked_mul(m.block_dims[2]))
            .ok_or_else(|| "blockDims overflow".to_string())?;
        if self.slots.len() != expect_slots {
            return Err(format!(
                "blocks.bin length {} != blockDims product {expect_slots}",
                self.slots.len()
            ));
        }
        let e = m.block_size + 2;
        let block_elems = e
            .checked_mul(e)
            .and_then(|v| v.checked_mul(e))
            .ok_or_else(|| "blockSize overflow".to_string())?;
        let expect_pool = m
            .active_blocks
            .checked_mul(block_elems)
            .ok_or_else(|| "activeBlocks * (blockSize+2)^3 overflow".to_string())?;
        if self.pool.len() < expect_pool {
            return Err(format!(
                "pool.bin length {} < activeBlocks * (blockSize+2)^3 ({expect_pool})",
                self.pool.len()
            ));
        }
        let max_pool_slots = self.pool.len() / block_elems;
        for (i, &sl) in self.slots.iter().enumerate() {
            if sl >= 0 && (sl as usize) >= max_pool_slots {
                return Err(format!(
                    "slots[{i}] = {sl} exceeds pool slot capacity {max_pool_slots}"
                ));
            }
        }
        let expect_coarse = (m.coarse.dims[0] + 2)
            .checked_mul(m.coarse.dims[1] + 2)
            .and_then(|v| v.checked_mul(m.coarse.dims[2] + 2))
            .ok_or_else(|| "coarse dims overflow".to_string())?;
        if self.coarse.len() != expect_coarse {
            return Err(format!(
                "coarse.bin length {} != padded coarse dims product {expect_coarse}",
                self.coarse.len()
            ));
        }
        Ok(())
    }

    /// Exact quadratic B-spline two-level `phi(x, y, z)` evaluation matching `stdlib/sdf_brick.lay`.
    pub fn sample_phi(&self, mut pos: [f64; 3]) -> f64 {
        let m = &self.meta;
        if (0..=2).contains(&m.sym_axis) {
            let ax = m.sym_axis as usize;
            let d = pos[ax] - m.sym_value;
            if d < 0.0 {
                pos[ax] = m.sym_value - d;
            }
        }

        let [nx, ny, nz] = m.dims;
        let [ox, oy, oz] = m.origin;
        let [hx, hy, hz] = m.spacing;
        let b = m.block_size;
        let [_bdx, bdy, bdz] = m.block_dims;

        let ux = (pos[0] - ox) / hx;
        let uy = (pos[1] - oy) / hy;
        let uz = (pos[2] - oz) / hz;
        let ex_tol = (nx.saturating_sub(1) as f64) * 1e-6 + 1e-6;
        let ey_tol = (ny.saturating_sub(1) as f64) * 1e-6 + 1e-6;
        let ez_tol = (nz.saturating_sub(1) as f64) * 1e-6 + 1e-6;
        let in_fine = ux >= -ex_tol
            && ux <= (nx - 1) as f64 + ex_tol
            && uy >= -ey_tol
            && uy <= (ny - 1) as f64 + ey_tol
            && uz >= -ez_tol
            && uz <= (nz - 1) as f64 + ez_tol;

        let quad_basis = |u: f64, n_axis: usize| -> (usize, [f64; 3]) {
            let uc = u.clamp(0.0, (n_axis - 1) as f64);
            let i_node = ((uc + 0.5).floor() as isize).clamp(0, (n_axis - 1) as isize) as usize;
            let s = uc - (i_node as f64);
            let a = 0.5 - s;
            let b_w = 0.5 + s;
            (i_node + 1, [0.5 * a * a, 0.75 - s * s, 0.5 * b_w * b_w])
        };

        if b > 0 && in_fine && !self.slots.is_empty() && !self.pool.is_empty() {
            let (ix, wx) = quad_basis(ux, nx);
            let (iy, wy) = quad_basis(uy, ny);
            let (iz, wz) = quad_basis(uz, nz);
            let (blx, bly, blz) = ((ix - 1) / b, (iy - 1) / b, (iz - 1) / b);
            let slot = self.slots[(blx * bdy + bly) * bdz + blz];
            if slot >= 0 {
                let e = b + 2;
                let e2 = e * e;
                let (lx, ly, lz) = ((ix - 1) - blx * b, (iy - 1) - bly * b, (iz - 1) - blz * b);
                let base = (slot as usize) * e * e2 + (lx * e + ly) * e + lz;
                let mut phi_in = 0.0;
                for (da, &wxa) in wx.iter().enumerate() {
                    for (db, &wyb) in wy.iter().enumerate() {
                        let off = base + da * e2 + db * e;
                        let fz = wz[0] * (self.pool[off] as f64)
                            + wz[1] * (self.pool[off + 1] as f64)
                            + wz[2] * (self.pool[off + 2] as f64);
                        phi_in += wxa * wyb * fz;
                    }
                }
                return phi_in + box_exterior_dist(pos, m.origin, m.spacing, m.dims);
            }
        }

        let [cnx, cny, cnz] = m.coarse.dims;
        let [cox, coy, coz] = m.coarse.origin;
        let [chx, chy, chz] = m.coarse.spacing;
        let (ix, wx) = quad_basis((pos[0] - cox) / chx, cnx);
        let (iy, wy) = quad_basis((pos[1] - coy) / chy, cny);
        let (iz, wz) = quad_basis((pos[2] - coz) / chz, cnz);
        let cpy = cny + 2;
        let cpz = cnz + 2;
        let sx = cpy * cpz;
        let sy = cpz;
        let base = (ix - 1) * sx + (iy - 1) * sy + (iz - 1);
        let mut phi_in = 0.0;
        for (da, &wxa) in wx.iter().enumerate() {
            for (db, &wyb) in wy.iter().enumerate() {
                let off = base + da * sx + db * sy;
                let fz = wz[0] * (self.coarse[off] as f64)
                    + wz[1] * (self.coarse[off + 1] as f64)
                    + wz[2] * (self.coarse[off + 2] as f64);
                phi_in += wxa * wyb * fz;
            }
        }
        phi_in + box_exterior_dist(pos, m.coarse.origin, m.coarse.spacing, m.coarse.dims)
    }
}

fn box_exterior_dist(pos: [f64; 3], origin: [f64; 3], spacing: [f64; 3], dims: [usize; 3]) -> f64 {
    let mut e2 = 0.0;
    for k in 0..3 {
        let lo = origin[k];
        let hi = lo + ((dims[k] - 1) as f64) * spacing[k];
        let e = if pos[k] < lo {
            pos[k] - lo
        } else if pos[k] > hi {
            pos[k] - hi
        } else {
            0.0
        };
        e2 += e * e;
    }
    e2.sqrt()
}

fn write_i32_le(path: &Path, vals: &[i32]) -> Result<(), String> {
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    for &v in vals {
        w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())
}

fn write_f32_le(path: &Path, vals: &[f32]) -> Result<(), String> {
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    for &v in vals {
        w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())
}

fn read_i32_le(path: &Path) -> Result<Vec<i32>, String> {
    let data = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if data.len() % 4 != 0 {
        return Err(format!("{}: byte length {} not divisible by 4", path.display(), data.len()));
    }
    Ok(data
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

fn read_f32_le(path: &Path) -> Result<Vec<f32>, String> {
    let data = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if data.len() % 4 != 0 {
        return Err(format!("{}: byte length {} not divisible by 4", path.display(), data.len()));
    }
    Ok(data
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

// ============================================================================
// 5. Typed Tabular / Polar / Optimization History Artifact (`.table.json` / `.csv`)
// ============================================================================

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct TableArtifact {
    pub title: String,
    pub columns: Vec<String>,
    #[serde(default)]
    pub units: Vec<String>,
    pub rows: Vec<Vec<f64>>,
    #[serde(default)]
    pub summary: BTreeMap<String, f64>,
}

impl TableArtifact {
    pub fn column_values(&self, name_or_idx: &str) -> Option<(String, Vec<f64>)> {
        let idx = self
            .columns
            .iter()
            .position(|c| c == name_or_idx)
            .or_else(|| name_or_idx.parse::<usize>().ok().filter(|&i| i < self.columns.len()))?;
        let vals = self.rows.iter().filter_map(|r| r.get(idx).copied()).collect();
        Some((self.columns[idx].clone(), vals))
    }

    pub fn load_json(path: &Path) -> Result<Self, String> {
        let text = fs::read_to_string(path)
            .map_err(|e| format!("read {}: {e}", path.display()))?;
        serde_json::from_str(&text)
            .map_err(|e| format!("invalid TableArtifact JSON {}: {e}", path.display()))
    }

    pub fn save_json(&self, path: &Path) -> Result<(), String> {
        if let Some(p) = path.parent()
            && !p.as_os_str().is_empty()
        {
            fs::create_dir_all(p).map_err(|e| format!("mkdir {}: {e}", p.display()))?;
        }
        let text = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        fs::write(path, format!("{text}\n"))
            .map_err(|e| format!("write {}: {e}", path.display()))
    }

    pub fn save_csv(&self, path: &Path) -> Result<(), String> {
        if let Some(p) = path.parent()
            && !p.as_os_str().is_empty()
        {
            fs::create_dir_all(p).map_err(|e| format!("mkdir {}: {e}", p.display()))?;
        }
        let mut out = String::new();
        out.push_str(&self.columns.join(","));
        out.push('\n');
        for r in &self.rows {
            let line: Vec<String> = r.iter().map(|v| format!("{v}")).collect();
            out.push_str(&line.join(","));
            out.push('\n');
        }
        fs::write(path, out).map_err(|e| format!("write {}: {e}", path.display()))
    }
}
