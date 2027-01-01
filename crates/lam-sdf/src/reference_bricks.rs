//! Exact offset-table two-level `SDFBrick` baker, quality-gate verifier, and 13 reference
//! validation vessel builders (native Rust port of `scripts/bake_reference_bricks.py` and
//! `scripts/hull_sdf_baker.py:OffsetHull`).

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use lam_artifacts::{SdfBrickArtifact, SdfBrickMeta, SdfCoarseMeta};
use serde_json::{Map, Value, json};

pub const WIGLEY_FREEBOARD_OVER_T: f64 = 1.0;
pub const COARSE_FACTOR: usize = 2;

pub const GATE_IN_BAND_P50_OVER_H: f64 = 0.02;
pub const GATE_IN_BAND_P99_OVER_H: f64 = 0.30;
pub const GATE_IN_BAND_MAX_OVER_H: f64 = 0.50;
pub const GATE_OUTSIDE_FAR_REL_MAX: f64 = 0.10;
pub const GATE_VOLUME_REL_MAX: f64 = 0.02;

/// Canonical order of all 13 reference offset/analytical validation hulls.
pub const REFERENCE_HULL_NAMES: [&str; 13] = [
    "athena_5365",
    "series64_5s",
    "npl4b",
    "wigley_kajitani",
    "wigley_thin_michell",
    "wigley_catamaran",
    "hummingbird",
    "series60_cb060",
    "s175",
    "fridsma_a",
    "glasgow_swath3",
    "glasgow_swath1",
    "dtmb_series62_4667",
];

/// Default fine node spacing `h` [m] for each reference validation hull.
pub fn default_hull_spacing(name: &str) -> Option<f64> {
    match name {
        "athena_5365" => Some(0.010),
        "series64_5s" => Some(0.004),
        "npl4b" => Some(0.005),
        "wigley_kajitani" => Some(0.008),
        "wigley_thin_michell" => Some(0.010),
        "wigley_catamaran" => Some(0.005),
        "hummingbird" => Some(0.008),
        "series60_cb060" => Some(0.008),
        "s175" => Some(0.008),
        "fridsma_a" => Some(0.004),
        "glasgow_swath3" => Some(0.004),
        "glasgow_swath1" => Some(0.004),
        "dtmb_series62_4667" => Some(0.004),
        _ => None,
    }
}

/// Exact point-to-triangle squared Euclidean distance (Ericson, *Real-Time Collision Detection*, §5.1.5).
#[inline]
pub(crate) fn point_tri_dist2(p: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let ap = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
    let d1 = ab[0] * ap[0] + ab[1] * ap[1] + ab[2] * ap[2];
    let d2 = ac[0] * ap[0] + ac[1] * ap[1] + ac[2] * ap[2];
    if d1 <= 0.0 && d2 <= 0.0 {
        return ap[0] * ap[0] + ap[1] * ap[1] + ap[2] * ap[2];
    }

    let bp = [p[0] - b[0], p[1] - b[1], p[2] - b[2]];
    let d3 = ab[0] * bp[0] + ab[1] * bp[1] + ab[2] * bp[2];
    let d4 = ac[0] * bp[0] + ac[1] * bp[1] + ac[2] * bp[2];
    if d3 >= 0.0 && d4 <= d3 {
        return bp[0] * bp[0] + bp[1] * bp[1] + bp[2] * bp[2];
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let denom = d1 - d3;
        let v = if denom != 0.0 { d1 / denom } else { 0.0 };
        let q = [a[0] + v * ab[0] - p[0], a[1] + v * ab[1] - p[1], a[2] + v * ab[2] - p[2]];
        return q[0] * q[0] + q[1] * q[1] + q[2] * q[2];
    }

    let cp = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
    let d5 = ab[0] * cp[0] + ab[1] * cp[1] + ab[2] * cp[2];
    let d6 = ac[0] * cp[0] + ac[1] * cp[1] + ac[2] * cp[2];
    if d6 >= 0.0 && d5 <= d6 {
        return cp[0] * cp[0] + cp[1] * cp[1] + cp[2] * cp[2];
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let denom = d2 - d6;
        let w = if denom != 0.0 { d2 / denom } else { 0.0 };
        let q = [a[0] + w * ac[0] - p[0], a[1] + w * ac[1] - p[1], a[2] + w * ac[2] - p[2]];
        return q[0] * q[0] + q[1] * q[1] + q[2] * q[2];
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let denom = (d4 - d3) + (d5 - d6);
        let w = if denom != 0.0 { (d4 - d3) / denom } else { 0.0 };
        let q = [
            b[0] + w * (c[0] - b[0]) - p[0],
            b[1] + w * (c[1] - b[1]) - p[1],
            b[2] + w * (c[2] - b[2]) - p[2],
        ];
        return q[0] * q[0] + q[1] * q[1] + q[2] * q[2];
    }

    let denom_sum = va + vb + vc;
    let denom = if denom_sum != 0.0 { 1.0 / denom_sum } else { 0.0 };
    let v = vb * denom;
    let w = vc * denom;
    let q = [
        a[0] + ab[0] * v + ac[0] * w - p[0],
        a[1] + ab[1] * v + ac[1] * w - p[1],
        a[2] + ab[2] * v + ac[2] * w - p[2],
    ];
    q[0] * q[0] + q[1] * q[1] + q[2] * q[2]
}

/// Symmetric hull solid defined by a piecewise-linear half-breadth offset table `hb[i * nz + j]`
/// at strictly ascending stations `xs[i]` and waterlines `zs[j]`.
#[derive(Clone, Debug)]
pub struct OffsetHull {
    pub xs: Vec<f64>,
    pub zs: Vec<f64>,
    pub hb: Vec<f64>,
    pub tris: Vec<([f64; 3], [f64; 3], [f64; 3])>,
    tri_aabb: Vec<([f64; 3], [f64; 3])>,
    gx_n: usize,
    gz_n: usize,
    dx_bin: f64,
    dz_bin: f64,
    bins: Vec<Vec<usize>>,
    y_max: f64,
}

impl OffsetHull {
    pub fn new(xs: Vec<f64>, zs: Vec<f64>, hb_raw: Vec<f64>) -> Result<Self, String> {
        let nx = xs.len();
        let nz = zs.len();
        if nx < 2 || nz < 2 {
            return Err("OffsetHull requires at least 2 stations and 2 levels".to_string());
        }
        if hb_raw.len() != nx * nz {
            return Err(format!("hb length {} != {} * {}", hb_raw.len(), nx, nz));
        }
        if xs.iter().any(|v| !v.is_finite())
            || zs.iter().any(|v| !v.is_finite())
            || hb_raw.iter().any(|v| !v.is_finite())
        {
            return Err("OffsetHull contains non-finite coordinates or half-breadths".to_string());
        }
        if xs.windows(2).any(|w| !(w[1] > w[0])) || zs.windows(2).any(|w| !(w[1] > w[0])) {
            return Err("OffsetHull stations and levels must be strictly increasing".to_string());
        }
        let hb: Vec<f64> = hb_raw.into_iter().map(|v| v.max(0.0)).collect();
        let y_max = hb.iter().copied().fold(0.0_f64, f64::max);

        let h_at = |i: usize, j: usize| hb[i * nz + j];
        let mut tris = Vec::new();
        let mut push_tri = |a: [f64; 3], b: [f64; 3], c: [f64; 3]| {
            let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let cr = [
                e1[1] * e2[2] - e1[2] * e2[1],
                e1[2] * e2[0] - e1[0] * e2[2],
                e1[0] * e2[1] - e1[1] * e2[0],
            ];
            let area2 = (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt();
            if area2 > 1.0e-18 {
                tris.push((a, b, c));
            }
        };

        // Surface y = h(x, z): two triangles per cell split on diagonal (i,j)-(i+1,j+1)
        for i in 0..(nx - 1) {
            for j in 0..(nz - 1) {
                let (h00, h10, h11, h01) = (h_at(i, j), h_at(i + 1, j), h_at(i + 1, j + 1), h_at(i, j + 1));
                let p00 = [xs[i], h00, zs[j]];
                let p10 = [xs[i + 1], h10, zs[j]];
                let p11 = [xs[i + 1], h11, zs[j + 1]];
                let p01 = [xs[i], h01, zs[j + 1]];
                if h00 > 0.0 || h10 > 0.0 || h11 > 0.0 {
                    push_tri(p00, p10, p11);
                }
                if h00 > 0.0 || h11 > 0.0 || h01 > 0.0 {
                    push_tri(p00, p11, p01);
                }
            }
        }
        // Deck (j = nz - 1) and bottom (j = 0) caps
        for j in [nz - 1, 0] {
            for i in 0..(nx - 1) {
                let (y0, y1) = (h_at(i, j), h_at(i + 1, j));
                if y0 > 0.0 || y1 > 0.0 {
                    let a0 = [xs[i], 0.0, zs[j]];
                    let a1 = [xs[i + 1], 0.0, zs[j]];
                    let b0 = [xs[i], y0, zs[j]];
                    let b1 = [xs[i + 1], y1, zs[j]];
                    push_tri(a0, b0, b1);
                    push_tri(a0, b1, a1);
                }
            }
        }
        // Bow (i = 0) and stern (i = nx - 1) caps
        for i in [0, nx - 1] {
            for j in 0..(nz - 1) {
                let (y0, y1) = (h_at(i, j), h_at(i, j + 1));
                if y0 > 0.0 || y1 > 0.0 {
                    let a0 = [xs[i], 0.0, zs[j]];
                    let a1 = [xs[i], 0.0, zs[j + 1]];
                    let b0 = [xs[i], y0, zs[j]];
                    let b1 = [xs[i], y1, zs[j + 1]];
                    push_tri(a0, b0, b1);
                    push_tri(a0, b1, a1);
                }
            }
        }
        if tris.is_empty() {
            return Err("OffsetHull has zero non-degenerate boundary triangles".to_string());
        }

        // Spatial 2D (x, z) bin grid for exact expanding-ring nearest-triangle queries
        let (gx_n, gz_n) = (48usize, 24usize);
        let x_lo = xs[0];
        let x_hi = xs[nx - 1];
        let z_lo = zs[0];
        let z_hi = zs[nz - 1];
        let dx_bin = (x_hi - x_lo).max(1.0e-9) / (gx_n as f64);
        let dz_bin = (z_hi - z_lo).max(1.0e-9) / (gz_n as f64);
        let mut bins = vec![Vec::new(); gx_n * gz_n];
        let mut tri_aabb = Vec::with_capacity(tris.len());
        for (ti, &(a, b, c)) in tris.iter().enumerate() {
            let lo = [a[0].min(b[0]).min(c[0]), a[1].min(b[1]).min(c[1]), a[2].min(b[2]).min(c[2])];
            let hi = [a[0].max(b[0]).max(c[0]), a[1].max(b[1]).max(c[1]), a[2].max(b[2]).max(c[2])];
            tri_aabb.push((lo, hi));
            let bx0 = (((lo[0] - x_lo) / dx_bin).floor() as isize).clamp(0, (gx_n - 1) as isize) as usize;
            let bx1 = (((hi[0] - x_lo) / dx_bin).floor() as isize).clamp(0, (gx_n - 1) as isize) as usize;
            let bz0 = (((lo[2] - z_lo) / dz_bin).floor() as isize).clamp(0, (gz_n - 1) as isize) as usize;
            let bz1 = (((hi[2] - z_lo) / dz_bin).floor() as isize).clamp(0, (gz_n - 1) as isize) as usize;
            for bx in bx0..=bx1 {
                for bz in bz0..=bz1 {
                    bins[bx * gz_n + bz].push(ti);
                }
            }
        }

        Ok(Self {
            xs,
            zs,
            hb,
            tris,
            tri_aabb,
            gx_n,
            gz_n,
            dx_bin,
            dz_bin,
            bins,
            y_max,
        })
    }

    pub fn bbox(&self) -> ([f64; 3], [f64; 3]) {
        (
            [self.xs[0], 0.0, self.zs[0]],
            [*self.xs.last().unwrap(), self.y_max, *self.zs.last().unwrap()],
        )
    }

    /// Piecewise-linear `h(x, z)` on the table triangulation; `0.0` outside the table.
    #[inline]
    pub fn half_breadth(&self, x: f64, z: f64) -> f64 {
        let nx = self.xs.len();
        let nz = self.zs.len();
        if !(x >= self.xs[0] && x <= self.xs[nx - 1] && z >= self.zs[0] && z <= self.zs[nz - 1]) {
            return 0.0;
        }
        let i = self.xs.partition_point(|&v| v <= x).saturating_sub(1).min(nx - 2);
        let j = self.zs.partition_point(|&v| v <= z).saturating_sub(1).min(nz - 2);
        let u = (x - self.xs[i]) / (self.xs[i + 1] - self.xs[i]);
        let v = (z - self.zs[j]) / (self.zs[j + 1] - self.zs[j]);
        let h00 = self.hb[i * nz + j];
        let h10 = self.hb[(i + 1) * nz + j];
        let h11 = self.hb[(i + 1) * nz + (j + 1)];
        let h01 = self.hb[i * nz + (j + 1)];
        if u >= v {
            h00 + u * (h10 - h00) + v * (h11 - h10)
        } else {
            h00 + v * (h01 - h00) + u * (h11 - h01)
        }
    }

    #[inline]
    pub fn inside(&self, p: [f64; 3]) -> bool {
        p[1].abs() < self.half_breadth(p[0], p[2])
    }

    /// Exact full-hull (both sides) displaced volume below `z = z_cut` on the table triangulation.
    pub fn volume_below(&self, z_cut: f64) -> f64 {
        let nx = self.xs.len();
        let nz = self.zs.len();
        let tri_int = |a: [f64; 3], b: [f64; 3], c: [f64; 3]| -> f64 {
            let e1x = b[0] - a[0];
            let e1z = b[1] - a[1];
            let e2x = c[0] - a[0];
            let e2z = c[1] - a[1];
            let area = 0.5 * (e1x * e2z - e1z * e2x).abs();
            area * (a[2] + b[2] + c[2]) / 3.0
        };

        let mut total = 0.0;
        let mut add_clipped = |t: [[f64; 3]; 3]| {
            let zmin = t[0][1].min(t[1][1]).min(t[2][1]);
            let zmax = t[0][1].max(t[1][1]).max(t[2][1]);
            if zmax <= z_cut {
                total += tri_int(t[0], t[1], t[2]);
            } else if zmin < z_cut {
                let mut poly = Vec::with_capacity(4);
                for k in 0..3 {
                    let a = t[k];
                    let b = t[(k + 1) % 3];
                    if a[1] <= z_cut {
                        poly.push(a);
                    }
                    if (a[1] <= z_cut) != (b[1] <= z_cut) {
                        let s = (z_cut - a[1]) / (b[1] - a[1]);
                        poly.push([
                            a[0] + s * (b[0] - a[0]),
                            a[1] + s * (b[1] - a[1]),
                            a[2] + s * (b[2] - a[2]),
                        ]);
                    }
                }
                for k in 1..(poly.len().saturating_sub(1)) {
                    total += tri_int(poly[0], poly[k], poly[k + 1]);
                }
            }
        };

        for i in 0..(nx - 1) {
            for j in 0..(nz - 1) {
                let q00 = [self.xs[i], self.zs[j], self.hb[i * nz + j]];
                let q10 = [self.xs[i + 1], self.zs[j], self.hb[(i + 1) * nz + j]];
                let q11 = [self.xs[i + 1], self.zs[j + 1], self.hb[(i + 1) * nz + (j + 1)]];
                let q01 = [self.xs[i], self.zs[j + 1], self.hb[i * nz + (j + 1)]];
                add_clipped([q00, q10, q11]);
                add_clipped([q00, q11, q01]);
            }
        }
        2.0 * total
    }

    /// Exact signed distance (`< 0` inside) at `p`, folding `y` to `|y|`.
    pub fn signed_distance(&self, p_raw: [f64; 3]) -> f64 {
        let p = [p_raw[0], p_raw[1].abs(), p_raw[2]];
        let x_lo = self.xs[0];
        let z_lo = self.zs[0];
        let bx_c = (((p[0] - x_lo) / self.dx_bin).floor() as isize).clamp(0, (self.gx_n - 1) as isize);
        let bz_c = (((p[2] - z_lo) / self.dz_bin).floor() as isize).clamp(0, (self.gz_n - 1) as isize);

        let mut best_d2 = f64::INFINITY;
        let max_r = self.gx_n.max(self.gz_n) as isize;
        for r in 0..=max_r {
            if r > 0 {
                let dx_min = if r > 1 { ((r - 1) as f64) * self.dx_bin } else { 0.0 };
                let dz_min = if r > 1 { ((r - 1) as f64) * self.dz_bin } else { 0.0 };
                let lb = dx_min.min(dz_min);
                if lb * lb >= best_d2 {
                    break;
                }
            }
            let bx_lo = (bx_c - r).max(0) as usize;
            let bx_hi = (bx_c + r).min((self.gx_n - 1) as isize) as usize;
            let bz_lo = (bz_c - r).max(0) as usize;
            let bz_hi = (bz_c + r).min((self.gz_n - 1) as isize) as usize;
            for bx in bx_lo..=bx_hi {
                let cx0 = x_lo + (bx as f64) * self.dx_bin;
                let cx1 = cx0 + self.dx_bin;
                let dcx = if p[0] < cx0 { cx0 - p[0] } else if p[0] > cx1 { p[0] - cx1 } else { 0.0 };
                if dcx * dcx >= best_d2 {
                    continue;
                }
                for bz in bz_lo..=bz_hi {
                    if r > 0 && (bx as isize - bx_c).abs() < r && (bz as isize - bz_c).abs() < r {
                        continue;
                    }
                    let cz0 = z_lo + (bz as f64) * self.dz_bin;
                    let cz1 = cz0 + self.dz_bin;
                    let dcz = if p[2] < cz0 { cz0 - p[2] } else if p[2] > cz1 { p[2] - cz1 } else { 0.0 };
                    if dcx * dcx + dcz * dcz >= best_d2 {
                        continue;
                    }
                    for &ti in &self.bins[bx * self.gz_n + bz] {
                        let (lo, hi) = self.tri_aabb[ti];
                        let dx = (lo[0] - p[0]).max(0.0).max(p[0] - hi[0]);
                        let dy = (lo[1] - p[1]).max(0.0).max(p[1] - hi[1]);
                        let dz = (lo[2] - p[2]).max(0.0).max(p[2] - hi[2]);
                        if dx * dx + dy * dy + dz * dz >= best_d2 {
                            continue;
                        }
                        let (a, b, c) = self.tris[ti];
                        let d2 = point_tri_dist2(p, a, b, c);
                        if d2 < best_d2 {
                            best_d2 = d2;
                        }
                    }
                }
            }
        }
        let d = best_d2.sqrt();
        if self.inside(p) { -d } else { d }
    }
}

fn pad_linear_1d(vals: &[f64], even_low: bool) -> Vec<f64> {
    let n = vals.len();
    if n == 1 {
        return vec![vals[0]; 3];
    }
    let mut out = vec![0.0; n + 2];
    out[1..=n].copy_from_slice(vals);
    out[0] = if even_low { vals[1] } else { 2.0 * vals[0] - vals[1] };
    out[n + 1] = 2.0 * vals[n - 1] - vals[n - 2];
    out
}

fn pad_3d_quadratic_linear(vals: &[f64], dims: [usize; 3], sym_axis: i32) -> Vec<f64> {
    let [nx, ny, nz] = dims;
    let (px, py, pz) = (nx + 2, ny + 2, nz + 2);
    let mut bz = vec![0.0; nx * ny * pz];
    for ix in 0..nx {
        for iy in 0..ny {
            let row = &vals[(ix * ny + iy) * nz..(ix * ny + iy + 1) * nz];
            let p = pad_linear_1d(row, sym_axis == 2);
            bz[(ix * ny + iy) * pz..(ix * ny + iy + 1) * pz].copy_from_slice(&p);
        }
    }
    let mut byz = vec![0.0; nx * py * pz];
    let mut col_y = vec![0.0; ny];
    for ix in 0..nx {
        for iz in 0..pz {
            for iy in 0..ny {
                col_y[iy] = bz[(ix * ny + iy) * pz + iz];
            }
            let p = pad_linear_1d(&col_y, sym_axis == 1);
            for (iy, &v) in p.iter().enumerate() {
                byz[(ix * py + iy) * pz + iz] = v;
            }
        }
    }
    let mut out = vec![0.0; px * py * pz];
    let mut col_x = vec![0.0; nx];
    for iy in 0..py {
        for iz in 0..pz {
            for ix in 0..nx {
                col_x[ix] = byz[(ix * py + iy) * pz + iz];
            }
            let p = pad_linear_1d(&col_x, sym_axis == 0);
            for (ix, &v) in p.iter().enumerate() {
                out[(ix * py + iy) * pz + iz] = v;
            }
        }
    }
    out
}

/// Common interface for symmetric (`y >= 0` starboard-folded) exact hull SDF solids
/// baked into format-v2 two-level `SDFBrick` files and verified by [`check_brick_hull`].
pub trait SdfHullSolid: Sync {
    fn bbox(&self) -> ([f64; 3], [f64; 3]);
    fn triangles(&self) -> &[([f64; 3], [f64; 3], [f64; 3])];
    fn signed_distance(&self, p: [f64; 3]) -> f64;
    fn volume_below(&self, z_cut: f64) -> f64;
}

impl SdfHullSolid for OffsetHull {
    fn bbox(&self) -> ([f64; 3], [f64; 3]) {
        OffsetHull::bbox(self)
    }
    fn triangles(&self) -> &[([f64; 3], [f64; 3], [f64; 3])] {
        &self.tris
    }
    fn signed_distance(&self, p: [f64; 3]) -> f64 {
        OffsetHull::signed_distance(self, p)
    }
    fn volume_below(&self, z_cut: f64) -> f64 {
        OffsetHull::volume_below(self, z_cut)
    }
}

/// Baked format-v2 two-level `SDFBrickArtifact` together with `eps_sdf` and elapsed bake time.
pub struct BakedOffsetBrick {
    pub brick: SdfBrickArtifact,
    pub eps_sdf: f64,
    pub bake_ms: f64,
}

/// Bakes a symmetric (`sym_axis = 1, sym_value = 0`) format-v2 two-level brick for an [`OffsetHull`].
pub fn bake_offset_hull_two_level(
    hull: &OffsetHull,
    h: f64,
    coarse_factor: usize,
    block_size: usize,
) -> Result<BakedOffsetBrick, String> {
    bake_hull_two_level(hull, h, coarse_factor, block_size)
}

/// Bakes a symmetric (`sym_axis = 1, sym_value = 0`) format-v2 two-level brick for any
/// [`SdfHullSolid`] (`eps = 0.85*2h`, `band = eps + 1.5h`, `pad = max(3h, 2.5*eps)`,
/// coarse spacing `coarse_factor * h` padded by `2 * H`).
pub fn bake_hull_two_level<H: SdfHullSolid>(
    hull: &H,
    h: f64,
    coarse_factor: usize,
    block_size: usize,
) -> Result<BakedOffsetBrick, String> {
    if !h.is_finite() || h <= 0.0 {
        return Err(format!("fine spacing h must be positive and finite (got {h})"));
    }
    if coarse_factor == 0 || block_size < 2 {
        return Err(format!("invalid coarse_factor={coarse_factor}, block_size={block_size}"));
    }
    let t0 = Instant::now();
    let eps = 0.85 * 2.0 * h;
    let band = eps + 1.5 * h;
    let pad = (3.0 * h).max(2.5 * eps);
    let ([sx0, _, sz0], [sx1, sy1, sz1]) = hull.bbox();

    let origin = [sx0 - pad, 0.0, sz0 - pad];
    let hi = [sx1 + pad, sy1 + pad, sz1 + pad];
    let nx = (((hi[0] - origin[0]) / h).ceil() as usize + 1).max(3);
    let ny = (((hi[1] - origin[1]) / h).ceil() as usize + 1).max(3);
    let nz = (((hi[2] - origin[2]) / h).ceil() as usize + 1).max(3);
    if nx.max(ny).max(nz) > 65536 {
        return Err(format!("fine dims [{nx}, {ny}, {nz}] exceed 65536 node cap"));
    }
    let fine_max = [
        origin[0] + ((nx - 1) as f64) * h,
        origin[1] + ((ny - 1) as f64) * h,
        origin[2] + ((nz - 1) as f64) * h,
    ];

    let h_c = (coarse_factor as f64) * h;
    let cpad = 2.0 * h_c;
    let c_lo = [origin[0] - cpad, 0.0, origin[2] - cpad];
    let c_hi = [fine_max[0] + cpad, fine_max[1] + cpad, fine_max[2] + cpad];
    let cnx = (((c_hi[0] - c_lo[0]) / h_c).ceil() as usize + 1).max(3);
    let cny = (((c_hi[1] - c_lo[1]) / h_c).ceil() as usize + 1).max(3);
    let cnz = (((c_hi[2] - c_lo[2]) / h_c).ceil() as usize + 1).max(3);

    // 1. Coarse level (parallel across x-slices)
    let n_threads = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1)
        .min(16);
    let mut c_vals = vec![0.0; cnx * cny * cnz];
    let c_slab = cny * cnz;
    let c_chunk_x = cnx.div_ceil(n_threads).max(1);
    std::thread::scope(|s| {
        for (ti, slab) in c_vals.chunks_mut(c_chunk_x * c_slab).enumerate() {
            let ix_start = ti * c_chunk_x;
            s.spawn(move || {
                for (local_ix, x_plane) in slab.chunks_mut(c_slab).enumerate() {
                    let x = c_lo[0] + ((ix_start + local_ix) as f64) * h_c;
                    for iy in 0..cny {
                        let y = c_lo[1] + (iy as f64) * h_c;
                        let row = iy * cnz;
                        for iz in 0..cnz {
                            let z = c_lo[2] + (iz as f64) * h_c;
                            x_plane[row + iz] = hull.signed_distance([x, y, z]);
                        }
                    }
                }
            });
        }
    });
    let coarse_f32: Vec<f32> = pad_3d_quadratic_linear(&c_vals, [cnx, cny, cnz], 1)
        .into_iter()
        .map(|v| v as f32)
        .collect();

    // 2. Active fine blocks: |phi(center)| - half_diag < band + h
    let b = block_size;
    let bdx = nx.div_ceil(b);
    let bdy = ny.div_ceil(b);
    let bdz = nz.div_ceil(b);
    let mut slots = vec![-1i32; bdx * bdy * bdz];
    let mut active_blocks = Vec::new();
    for bx in 0..bdx {
        for by in 0..bdy {
            for bz in 0..bdz {
                let cx = b.min(nx - bx * b);
                let cy = b.min(ny - by * b);
                let cz = b.min(nz - bz * b);
                let p_c = [
                    origin[0] + ((bx * b) as f64 + 0.5 * ((cx - 1) as f64)) * h,
                    origin[1] + ((by * b) as f64 + 0.5 * ((cy - 1) as f64)) * h,
                    origin[2] + ((bz * b) as f64 + 0.5 * ((cz - 1) as f64)) * h,
                ];
                let dx = ((cx - 1) as f64) * h;
                let dy = ((cy - 1) as f64) * h;
                let dz = ((cz - 1) as f64) * h;
                let rad = 0.5 * (dx * dx + dy * dy + dz * dz).sqrt();
                if hull.signed_distance(p_c).abs() - rad < band + h {
                    slots[(bx * bdy + by) * bdz + bz] = active_blocks.len() as i32;
                    active_blocks.push((bx, by, bz));
                }
            }
        }
    }

    // 3. Evaluate only fine nodes needed by active blocks (including 1-ring ghosts), parallel across x-slices
    let mut need = vec![false; nx * ny * nz];
    for &(bx, by, bz) in &active_blocks {
        let ix0 = (bx * b).saturating_sub(1);
        let ix1 = (bx * b + b + 1).min(nx);
        let iy0 = (by * b).saturating_sub(1);
        let iy1 = (by * b + b + 1).min(ny);
        let iz0 = (bz * b).saturating_sub(1);
        let iz1 = (bz * b + b + 1).min(nz);
        for ix in ix0..ix1 {
            for iy in iy0..iy1 {
                let row = (ix * ny + iy) * nz;
                for iz in iz0..iz1 {
                    need[row + iz] = true;
                }
            }
        }
    }
    let mut f_vals = vec![f64::NAN; nx * ny * nz];
    let f_slab = ny * nz;
    let f_chunk_x = nx.div_ceil(n_threads).max(1);
    let need_ref = &need;
    std::thread::scope(|s| {
        for (ti, slab) in f_vals.chunks_mut(f_chunk_x * f_slab).enumerate() {
            let ix_start = ti * f_chunk_x;
            s.spawn(move || {
                for (local_ix, x_plane) in slab.chunks_mut(f_slab).enumerate() {
                    let ix = ix_start + local_ix;
                    let x = origin[0] + (ix as f64) * h;
                    let need_plane = &need_ref[ix * f_slab..(ix + 1) * f_slab];
                    for iy in 0..ny {
                        let y = origin[1] + (iy as f64) * h;
                        let row = iy * nz;
                        for iz in 0..nz {
                            if need_plane[row + iz] {
                                let z = origin[2] + (iz as f64) * h;
                                x_plane[row + iz] = hull.signed_distance([x, y, z]);
                            }
                        }
                    }
                }
            });
        }
    });
    let f_padded = pad_3d_quadratic_linear(&f_vals, [nx, ny, nz], 1);
    let e = b + 2;
    let py = ny + 2;
    let pz = nz + 2;
    let mut pool = vec![0.0_f32; active_blocks.len() * e * e * e];
    for (s, &(bx, by, bz)) in active_blocks.iter().enumerate() {
        let x0 = bx * b;
        let y0 = by * b;
        let z0 = bz * b;
        let x1 = (x0 + e).min(nx + 2);
        let y1 = (y0 + e).min(ny + 2);
        let z1 = (z0 + e).min(nz + 2);
        let s_base = s * e * e * e;
        for gx in x0..x1 {
            for gy in y0..y1 {
                for gz in z0..z1 {
                    let val = f_padded[(gx * py + gy) * pz + gz];
                    if val.is_nan() {
                        return Err("stored block read an unevaluated fine node".to_string());
                    }
                    pool[s_base + ((gx - x0) * e + (gy - y0)) * e + (gz - z0)] = val as f32;
                }
            }
        }
    }

    let brick = SdfBrickArtifact {
        meta: SdfBrickMeta {
            format_version: 2,
            dims: [nx, ny, nz],
            origin,
            spacing: [h, h, h],
            block_size: b,
            block_dims: [bdx, bdy, bdz],
            active_blocks: active_blocks.len(),
            sym_axis: 1,
            sym_value: 0.0,
            band,
            coarse: SdfCoarseMeta {
                dims: [cnx, cny, cnz],
                origin: c_lo,
                spacing: [h_c, h_c, h_c],
            },
        },
        slots,
        pool,
        coarse: coarse_f32,
    };
    brick.validate()?;
    Ok(BakedOffsetBrick {
        brick,
        eps_sdf: eps,
        bake_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

/// Writes a format-v2 two-level brick bundle with full Chine/reference metadata JSON.
pub fn write_reference_brick_bundle(
    baked: &BakedOffsetBrick,
    base_path: &Path,
    reference_meta: Value,
) -> Result<PathBuf, String> {
    let json_path = baked.brick.write_laminate(base_path)?;
    let m = &baked.brick.meta;
    let [nx, ny, nz] = m.dims;
    let [cnx, cny, cnz] = m.coarse.dims;
    let mut doc = Map::new();
    doc.insert("formatVersion".into(), json!(2));
    doc.insert("dims".into(), json!([nx, ny, nz]));
    doc.insert("paddedDims".into(), json!([nx + 2, ny + 2, nz + 2]));
    doc.insert("origin".into(), json!(m.origin));
    doc.insert("spacing".into(), json!(m.spacing));
    doc.insert("symAxis".into(), json!(m.sym_axis));
    doc.insert("symValue".into(), json!(m.sym_value));
    doc.insert("prefiltered".into(), json!(false));
    doc.insert("nCoeffs".into(), json!((nx + 2) * (ny + 2) * (nz + 2)));
    doc.insert("bakeMs".into(), json!((baked.bake_ms * 10.0).round() / 10.0));
    doc.insert("band".into(), json!(m.band));
    doc.insert("denseFine".into(), json!(false));
    doc.insert("blockSize".into(), json!(m.block_size));
    doc.insert("blockEdge".into(), json!(m.block_size + 2));
    doc.insert("blockDims".into(), json!(m.block_dims));
    doc.insert("activeBlockCount".into(), json!(m.active_blocks));
    doc.insert(
        "coarse".into(),
        json!({
            "dims": [cnx, cny, cnz],
            "paddedDims": [cnx + 2, cny + 2, cnz + 2],
            "origin": m.coarse.origin,
            "spacing": m.coarse.spacing,
            "nCoeffs": (cnx + 2) * (cny + 2) * (cnz + 2),
        }),
    );
    doc.insert(
        "frame".into(),
        json!({"forward": "-x", "starboard": "+y", "up": "+z", "units": "m"}),
    );
    doc.insert("reference".into(), reference_meta);
    doc.insert("epsSdf".into(), json!(baked.eps_sdf));
    let txt = serde_json::to_string_pretty(&Value::Object(doc)).map_err(|e| e.to_string())?;
    fs::write(&json_path, format!("{txt}\n"))
        .map_err(|e| format!("write {}: {e}", json_path.display()))?;
    Ok(json_path)
}

/// Configurable quality-gate thresholds for [`check_brick`].
#[derive(Clone, Copy, Debug)]
pub struct BrickCheckGates {
    pub max_band_p50_over_h: f64,
    pub max_band_p99_over_h: f64,
    pub max_band_max_over_h: f64,
    pub max_outside_far_rel: f64,
    pub max_vol_rel: f64,
}

impl Default for BrickCheckGates {
    fn default() -> Self {
        Self {
            max_band_p50_over_h: GATE_IN_BAND_P50_OVER_H,
            max_band_p99_over_h: GATE_IN_BAND_P99_OVER_H,
            max_band_max_over_h: GATE_IN_BAND_MAX_OVER_H,
            max_outside_far_rel: GATE_OUTSIDE_FAR_REL_MAX,
            max_vol_rel: GATE_VOLUME_REL_MAX,
        }
    }
}

#[derive(Clone, Debug)]
pub struct BrickCheckReport {
    pub ok: bool,
    pub failures: Vec<String>,
    pub in_band_points: usize,
    pub in_band_not_in_stored_block: usize,
    pub sign_wrong_beyond_h: usize,
    pub in_band_abs_err_p50_over_h: f64,
    pub in_band_abs_err_p99_over_h: f64,
    pub in_band_abs_err_max_over_h: f64,
    pub outside_beyond_band_rel_err_max: f64,
    pub inside_beyond_band_rel_err_max: f64,
    pub volume_brick_m3: f64,
    pub volume_table_m3: f64,
    pub volume_brick_vs_table_rel: f64,
    pub volume_table_vs_ref_rel: Option<f64>,
    pub gates: BrickCheckGates,
}

struct SplitMix64(u64);
impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn uniform01(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.uniform01()
    }
}

fn fine_slot_for_point(brick: &SdfBrickArtifact, p: [f64; 3]) -> i32 {
    let m = &brick.meta;
    let [nx, ny, nz] = m.dims;
    let ux = (p[0] - m.origin[0]) / m.spacing[0];
    let uy = (p[1] - m.origin[1]) / m.spacing[1];
    let uz = (p[2] - m.origin[2]) / m.spacing[2];
    if ux < 0.0 || ux > (nx - 1) as f64 || uy < 0.0 || uy > (ny - 1) as f64 || uz < 0.0 || uz > (nz - 1) as f64 {
        return -1;
    }
    let ix = ((ux + 0.5).floor() as isize).clamp(0, (nx - 1) as isize) as usize;
    let iy = ((uy + 0.5).floor() as isize).clamp(0, (ny - 1) as isize) as usize;
    let iz = ((uz + 0.5).floor() as isize).clamp(0, (nz - 1) as isize) as usize;
    let b = m.block_size;
    let [_, bdy, bdz] = m.block_dims;
    brick.slots[((ix / b) * bdy + (iy / b)) * bdz + (iz / b)]
}

pub(crate) fn percentile_sorted(sorted: &[f64], p_pct: f64) -> f64 {
    if sorted.is_empty() {
        return f64::INFINITY;
    }
    let idx = (p_pct / 100.0) * ((sorted.len() - 1) as f64);
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    let frac = idx - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Verifies a baked format-v2 two-level brick on disk against its exact [`OffsetHull`] oracle.
pub fn check_brick(
    hull: &OffsetHull,
    volume_ref_m3: Option<f64>,
    base_path: &Path,
    n_pts: usize,
    seed: u64,
    gates: BrickCheckGates,
) -> Result<BrickCheckReport, String> {
    check_brick_hull(hull, volume_ref_m3, base_path, n_pts, seed, gates)
}

/// Verifies a baked format-v2 two-level brick on disk against any [`SdfHullSolid`] oracle.
pub fn check_brick_hull<H: SdfHullSolid>(
    hull: &H,
    volume_ref_m3: Option<f64>,
    base_path: &Path,
    n_pts: usize,
    seed: u64,
    gates: BrickCheckGates,
) -> Result<BrickCheckReport, String> {
    let br = SdfBrickArtifact::read_laminate(base_path)?;
    let m = &br.meta;
    let h = m.spacing[0];
    let band = m.band;
    let lo = m.origin;
    let hi = [
        lo[0] + ((m.dims[0] - 1) as f64) * m.spacing[0],
        lo[1] + ((m.dims[1] - 1) as f64) * m.spacing[1],
        lo[2] + ((m.dims[2] - 1) as f64) * m.spacing[2],
    ];
    let c_lo = m.coarse.origin;
    let c_hi = [
        c_lo[0] + ((m.coarse.dims[0] - 1) as f64) * m.coarse.spacing[0],
        c_lo[1] + ((m.coarse.dims[1] - 1) as f64) * m.coarse.spacing[1],
        c_lo[2] + ((m.coarse.dims[2] - 1) as f64) * m.coarse.spacing[2],
    ];

    // Cumulative triangle area CDF for area-weighted near-surface sampling
    let tris = hull.triangles();
    if tris.is_empty() {
        return Err("hull has zero triangles".to_string());
    }
    let mut cdf = Vec::with_capacity(tris.len());
    let mut area_sum = 0.0;
    for &(a, b, c) in tris {
        let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let cr = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        area_sum += 0.5 * (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt();
        cdf.push(area_sum);
    }

    let mut rng = SplitMix64::new(seed);
    let mut pts = Vec::with_capacity(3 * n_pts);
    let spread = 2.0 * band;
    for _ in 0..n_pts {
        let target = rng.uniform01() * area_sum;
        let ti = cdf.partition_point(|&v| v < target).min(tris.len() - 1);
        let (a, b, c) = tris[ti];
        let s = rng.uniform01().sqrt();
        let r2 = rng.uniform01();
        let w0 = 1.0 - s;
        let w1 = s * (1.0 - r2);
        let w2 = s * r2;
        let px = w0 * a[0] + w1 * b[0] + w2 * c[0] + rng.uniform(-spread, spread);
        let py = (w0 * a[1] + w1 * b[1] + w2 * c[1] + rng.uniform(-spread, spread)).abs();
        let pz = w0 * a[2] + w1 * b[2] + w2 * c[2] + rng.uniform(-spread, spread);
        pts.push([px, py, pz]);
    }
    for _ in 0..n_pts {
        pts.push([
            rng.uniform(lo[0], hi[0]),
            rng.uniform(lo[1], hi[1]).abs(),
            rng.uniform(lo[2], hi[2]),
        ]);
    }
    for _ in 0..n_pts {
        pts.push([
            rng.uniform(c_lo[0], c_hi[0]),
            rng.uniform(c_lo[1], c_hi[1]).abs(),
            rng.uniform(c_lo[2], c_hi[2]),
        ]);
    }

    let n_threads = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1)
        .min(16);
    let pt_chunk = pts.len().div_ceil(n_threads).max(1);
    let br_ref = &br;
    let partials = std::thread::scope(|s| {
        let mut handles = Vec::new();
        for chunk in pts.chunks(pt_chunk) {
            handles.push(s.spawn(move || {
                let mut in_band_pts = 0usize;
                let mut miss = 0usize;
                let mut sign_wrong = 0usize;
                let mut non_fin = 0usize;
                let mut errs = Vec::new();
                let mut out_max = 0.0_f64;
                let mut in_max = 0.0_f64;
                for &p in chunk {
                    let phi_x = hull.signed_distance(p);
                    let phi_b = br_ref.sample_phi(p);
                    if !phi_x.is_finite() || !phi_b.is_finite() {
                        non_fin += 1;
                    }
                    let a = phi_x.abs();
                    let err = if phi_x.is_finite() && phi_b.is_finite() {
                        (phi_b - phi_x).abs()
                    } else {
                        f64::INFINITY
                    };
                    if a < band {
                        in_band_pts += 1;
                        if fine_slot_for_point(br_ref, p) < 0 {
                            miss += 1;
                        }
                        errs.push(err);
                    }
                    if a > h && (!phi_b.is_finite() || (phi_b > 0.0) != (phi_x > 0.0) || (phi_b == 0.0)) {
                        sign_wrong += 1;
                    }
                    if phi_x > band {
                        let rel = err / phi_x;
                        if !rel.is_finite() || rel > out_max {
                            out_max = rel;
                        }
                    } else if phi_x < -band {
                        let rel = err / (-phi_x);
                        if !rel.is_finite() || rel > in_max {
                            in_max = rel;
                        }
                    }
                }
                (in_band_pts, miss, sign_wrong, non_fin, errs, out_max, in_max)
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("check_brick worker panicked"))
            .collect::<Vec<_>>()
    });

    let mut in_band_points = 0usize;
    let mut in_band_not_in_stored_block = 0usize;
    let mut sign_wrong_beyond_h = 0usize;
    let mut non_finite_samples = 0usize;
    let mut err_band = Vec::new();
    let mut out_rel_max = 0.0_f64;
    let mut in_rel_max = 0.0_f64;
    for (ib, miss, sw, nf, mut errs, om, im) in partials {
        in_band_points += ib;
        in_band_not_in_stored_block += miss;
        sign_wrong_beyond_h += sw;
        non_finite_samples += nf;
        err_band.append(&mut errs);
        if !om.is_finite() || om > out_rel_max {
            out_rel_max = om;
        }
        if !im.is_finite() || im > in_rel_max {
            in_rel_max = im;
        }
    }

    err_band.sort_by(|a, b| a.total_cmp(b));
    let p50 = percentile_sorted(&err_band, 50.0) / h;
    let p99 = percentile_sorted(&err_band, 99.0) / h;
    let max_e = err_band.last().copied().unwrap_or(f64::INFINITY) / h;

    // Displacement below z = 0 on h/2 midpoint grid
    let ([x0, _, z0], [x1, y1, _]) = hull.bbox();
    let make_axis = |a: f64, b: f64| -> (Vec<f64>, f64) {
        let nc = (((b - a) / (0.5 * h)).round() as usize).max(1);
        let gc = (b - a) / (nc as f64);
        let mids: Vec<f64> = (0..nc).map(|i| a + ((i as f64) + 0.5) * gc).collect();
        (mids, gc)
    };
    let (xm, dx) = make_axis(x0, x1);
    let (ym, dy) = make_axis(0.0, y1 + h);
    let (zm, dz) = make_axis(z0, 0.0);
    let cell = dx * dy * dz;
    let mut inside_cnt = 0usize;
    for &x in &xm {
        for &y in &ym {
            for &z in &zm {
                let phi = br.sample_phi([x, y, z]);
                if !phi.is_finite() {
                    non_finite_samples += 1;
                } else if phi < 0.0 {
                    inside_cnt += 1;
                }
            }
        }
    }
    let vol_brick = 2.0 * (inside_cnt as f64) * cell;
    let vol_table = hull.volume_below(0.0);
    let vol_brick_vs_table_rel = if vol_table > 0.0 && vol_table.is_finite() {
        vol_brick / vol_table - 1.0
    } else {
        f64::INFINITY
    };
    let vol_table_vs_ref_rel = volume_ref_m3.map(|vr| vol_table / vr - 1.0);

    let mut failures = Vec::new();
    if non_finite_samples != 0 {
        failures.push(format!("non_finite_samples={non_finite_samples} > 0"));
    }
    if in_band_points == 0 {
        failures.push("in_band_points == 0".to_string());
    }
    if in_band_not_in_stored_block != 0 {
        failures.push(format!("in_band_not_in_stored_block={in_band_not_in_stored_block} > 0"));
    }
    if !(p50 <= gates.max_band_p50_over_h) {
        failures.push(format!("in_band_abs_err_p50_over_h={p50:.4} > {}", gates.max_band_p50_over_h));
    }
    if !(p99 <= gates.max_band_p99_over_h) {
        failures.push(format!("in_band_abs_err_p99_over_h={p99:.4} > {}", gates.max_band_p99_over_h));
    }
    if !(max_e <= gates.max_band_max_over_h) {
        failures.push(format!("in_band_abs_err_max_over_h={max_e:.4} > {}", gates.max_band_max_over_h));
    }
    if sign_wrong_beyond_h != 0 {
        failures.push(format!("sign_wrong_beyond_h={sign_wrong_beyond_h} > 0"));
    }
    if !(out_rel_max <= gates.max_outside_far_rel) {
        failures.push(format!(
            "outside_beyond_band_rel_err_max={out_rel_max:.4} > {}",
            gates.max_outside_far_rel
        ));
    }
    if !(vol_brick_vs_table_rel.abs() <= gates.max_vol_rel) {
        failures.push(format!(
            "|volume_brick_vs_table_rel|={:.4} > {}",
            vol_brick_vs_table_rel.abs(),
            gates.max_vol_rel
        ));
    }

    Ok(BrickCheckReport {
        ok: failures.is_empty(),
        failures,
        in_band_points,
        in_band_not_in_stored_block,
        sign_wrong_beyond_h,
        in_band_abs_err_p50_over_h: p50,
        in_band_abs_err_p99_over_h: p99,
        in_band_abs_err_max_over_h: max_e,
        outside_beyond_band_rel_err_max: out_rel_max,
        inside_beyond_band_rel_err_max: in_rel_max,
        volume_brick_m3: vol_brick,
        volume_table_m3: vol_table,
        volume_brick_vs_table_rel: vol_brick_vs_table_rel,
        volume_table_vs_ref_rel: vol_table_vs_ref_rel,
        gates,
    })
}

// ============================================================================
// 13 Reference Validation Hull Builders
// ============================================================================

pub struct ReferenceHullDef {
    pub name: &'static str,
    pub hull: OffsetHull,
    pub default_h: f64,
    pub volume_ref_m3: Option<f64>,
    pub info_json: Value,
}

fn load_lit_json(lit_dir: &Path, filename: &str) -> Result<Value, String> {
    let p = lit_dir.join(filename);
    let txt = fs::read_to_string(&p).map_err(|e| format!("read {}: {e}", p.display()))?;
    serde_json::from_str(&txt).map_err(|e| format!("parse {}: {e}", p.display()))
}

fn f64_vec(v: &Value, key: &str) -> Result<Vec<f64>, String> {
    let arr = v
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| format!("missing array `{key}`"))?;
    arr.iter()
        .map(|x| x.as_f64().ok_or_else(|| format!("non-float in `{key}`")))
        .collect()
}

fn f64_mat_flat(v: &Value, key: &str, nx: usize, nz: usize) -> Result<Vec<f64>, String> {
    let rows = v
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| format!("missing 2D array `{key}`"))?;
    if rows.len() != nx {
        return Err(format!("`{key}` row count {} != {nx}", rows.len()));
    }
    let mut out = Vec::with_capacity(nx * nz);
    for (i, r) in rows.iter().enumerate() {
        let cols = r
            .as_array()
            .ok_or_else(|| format!("`{key}` row {i} not an array"))?;
        if cols.len() != nz {
            return Err(format!("`{key}` row {i} len {} != {nz}", cols.len()));
        }
        for c in cols {
            out.push(c.as_f64().ok_or_else(|| format!("non-float in `{key}`"))?);
        }
    }
    Ok(out)
}

fn linspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    if n <= 1 {
        return vec![a];
    }
    (0..n)
        .map(|i| a + (b - a) * (i as f64) / ((n - 1) as f64))
        .collect()
}

fn interp1(x: f64, xs: &[f64], ys: &[f64]) -> f64 {
    if x <= xs[0] {
        return ys[0];
    }
    let n = xs.len();
    if x >= xs[n - 1] {
        return ys[n - 1];
    }
    let i = xs.partition_point(|&v| v <= x).saturating_sub(1).min(n - 2);
    let dx = xs[i + 1] - xs[i];
    if dx.abs() <= 1.0e-15 {
        return ys[i];
    }
    ys[i] + (x - xs[i]) / dx * (ys[i + 1] - ys[i])
}

fn build_wigley(
    name: &'static str,
    l: f64,
    b: f64,
    t: f64,
    citation: &str,
    extra_note: &str,
) -> Result<ReferenceHullDef, String> {
    let f = WIGLEY_FREEBOARD_OVER_T * t;
    let xs = linspace(-0.5 * l, 0.5 * l, 161);
    let mut zs = linspace(-t, 0.0, 41);
    let z_above = linspace(0.0, f, 11);
    zs.extend_from_slice(&z_above[1..]);
    let mut hb = Vec::with_capacity(xs.len() * zs.len());
    for &x in &xs {
        let fx = 1.0 - (2.0 * x / l).powi(2);
        for &z in &zs {
            let fz = if z < 0.0 { 1.0 - (z / t).powi(2) } else { 1.0 };
            hb.push(0.5 * b * fx * fz);
        }
    }
    let v_ref = (4.0 / 9.0) * l * b * t;
    let note = format!(
        "wall-sided above the waterline to z = {} T (assumed){extra_note}",
        WIGLEY_FREEBOARD_OVER_T
    );
    Ok(ReferenceHullDef {
        name,
        hull: OffsetHull::new(xs, zs, hb)?,
        default_h: default_hull_spacing(name).unwrap(),
        volume_ref_m3: Some(v_ref),
        info_json: json!({
            "name": name,
            "citation": citation,
            "L_m": l,
            "B_m": b,
            "T_m": t,
            "freeboard_m": f,
            "volume_ref_m3": v_ref,
            "volume_ref_source": "analytic Wigley volume (4/9) L B T",
            "origin": "amidships, centreplane, design waterline",
            "note": note,
        }),
    })
}

fn build_glasgow_swath(lit_dir: &Path, name: &'static str, model_key: &str) -> Result<ReferenceHullDef, String> {
    let d = load_lit_json(lit_dir, "glasgow_swath_chun1988.json")?;
    let m = &d["models"][model_key];
    let lb = m["Lb_m"].as_f64().ok_or("missing Lb_m")?;
    let r = 0.5 * m["D_ib_m"].as_f64().ok_or("missing D_ib_m")?;
    let t = m["baseline_T_m"].as_f64().ok_or("missing baseline_T_m")?;
    let l_be = m["l_be_m"].as_f64().ok_or("missing l_be_m")?;
    let l_br = m["l_br_m"].as_f64().ok_or("missing l_br_m")?;
    let z_cl = -(t - r);
    let z_top = z_cl + m.get("strut_top_above_hull_cl_m").and_then(Value::as_f64).unwrap_or(0.3644);
    let struts = m
        .get("struts")
        .or_else(|| m.get("struts_baseline_Lb1p51"))
        .and_then(Value::as_array)
        .ok_or("missing struts")?;

    let xs = linspace(0.0, lb, 303);
    let mut zs = linspace(-t, -t + 2.0 * r, 45);
    let zs_st = linspace(-t + 2.0 * r, z_top, 45);
    zs.extend_from_slice(&zs_st[1..]);
    let mut hb = Vec::with_capacity(xs.len() * zs.len());

    for &x in &xs {
        let rx = if x < l_be {
            let u = 1.0 - x / l_be;
            r * (1.0 - u * u).max(0.0).sqrt()
        } else if x <= lb - l_br {
            r
        } else {
            let u = ((lb - x) / l_br).max(0.0);
            r * (1.0 - (1.0 - u).powi(2))
        };
        let mut ys = 0.0_f64;
        for st in struts {
            let x_le = st["x_le_m"].as_f64().ok_or("missing x_le_m")?;
            let x_te = st["x_te_m"].as_f64().ok_or("missing x_te_m")?;
            if x_le <= x && x <= x_te {
                let half_t = 0.5 * st["t_m_m"].as_f64().ok_or("missing t_m_m")?;
                let l_se = st["l_se_m"].as_f64().ok_or("missing l_se_m")?;
                let l_sr = st["l_sr_m"].as_f64().ok_or("missing l_sr_m")?;
                let xi = x - x_le;
                let zeta = x_te - x;
                if xi < l_se {
                    ys = ys.max(half_t * (1.0 - (1.0 - xi / l_se).powi(2)));
                } else if zeta < l_sr {
                    ys = ys.max(half_t * (1.0 - (1.0 - zeta / l_sr).powi(2)));
                } else {
                    ys = ys.max(half_t);
                }
            }
        }
        for &z in &zs {
            let dz = z - z_cl;
            let yh = if dz.abs() < rx { (rx * rx - dz * dz).max(0.0).sqrt() } else { 0.0 };
            let yst = if z >= z_cl { ys } else { 0.0 };
            hb.push(yh.max(yst));
        }
    }
    let vol_ref = m["baseline_Vol_demi_m3"].as_f64().ok_or("missing baseline_Vol_demi_m3")?;
    Ok(ReferenceHullDef {
        name,
        hull: OffsetHull::new(xs, zs, hb)?,
        default_h: default_hull_spacing(name).unwrap(),
        volume_ref_m3: Some(vol_ref),
        info_json: json!({
            "name": name,
            "citation": d["citation"],
            "L_m": lb,
            "B_m": 2.0 * r,
            "T_m": t,
            "spacing_m": 0.575,
            "volume_ref_m3": vol_ref,
            "volume_ref_source": format!("Chun (1988) Glasgow {model_key} demihull displacement at T = 2.0*Dib = 0.1784 m"),
            "origin": "lower-hull nose (x = 0, bow), demihull centreplane, design waterline z = 0; twin-hull spacing via demihullOffset = b",
        }),
    })
}

/// Builds one of the 13 reference validation hulls from `lit_dir` (`validation/literature/`).
pub fn build_reference_hull(name: &str, lit_dir: &Path) -> Result<ReferenceHullDef, String> {
    let mut def = build_reference_hull_inner(name, lit_dir)?;
    if let Some(obj) = def.info_json.as_object_mut() {
        obj.insert("triangles".into(), json!(def.hull.tris.len()));
    }
    Ok(def)
}

fn build_reference_hull_inner(name: &str, lit_dir: &Path) -> Result<ReferenceHullDef, String> {
    match name {
        "athena_5365" => {
            let d = load_lit_json(lit_dir, "athena_5365.json")?;
            let xs = f64_vec(&d, "stations_m")?;
            let zs = f64_vec(&d, "levels_m")?;
            let hb = f64_mat_flat(&d, "half_breadths_m", xs.len(), zs.len())?;
            Ok(ReferenceHullDef {
                name: "athena_5365",
                hull: OffsetHull::new(xs, zs, hb)?,
                default_h: default_hull_spacing("athena_5365").unwrap(),
                volume_ref_m3: None,
                info_json: json!({
                    "name": "athena_5365",
                    "citation": d["citation"],
                    "L_m": d["Lpp_m"],
                    "B_m": d["Bmax_m"],
                    "T_m": d["H_m"],
                    "origin": "FP (x = 0, bow), centreplane, design waterline; transom at x = Lpp",
                }),
            })
        }
        "series64_5s" => {
            let d = load_lit_json(lit_dir, "series64_5s.json")?;
            let xs = f64_vec(&d, "stations_m")?;
            let zs = f64_vec(&d, "levels_m")?;
            let hb = f64_mat_flat(&d, "half_breadths_m", xs.len(), zs.len())?;
            let cb = d["Cb"].as_f64().ok_or("missing Cb")?;
            let l = d["L_m"].as_f64().ok_or("missing L_m")?;
            let b = d["B_m"].as_f64().ok_or("missing B_m")?;
            let t = d["T_m"].as_f64().ok_or("missing T_m")?;
            let vol_ref = cb * l * b * t;
            Ok(ReferenceHullDef {
                name: "series64_5s",
                hull: OffsetHull::new(xs, zs, hb)?,
                default_h: default_hull_spacing("series64_5s").unwrap(),
                volume_ref_m3: Some(vol_ref),
                info_json: json!({
                    "name": "series64_5s",
                    "citation": d["citation"],
                    "L_m": l,
                    "B_m": b,
                    "T_m": t,
                    "volume_ref_m3": vol_ref,
                    "volume_ref_source": format!("Cb L B T with published Cb = {cb}"),
                    "origin": "FP (x = 0, bow), centreplane, design waterline",
                }),
            })
        }
        "npl4b" => {
            let d = load_lit_json(lit_dir, "southampton_npl_r71.json")?;
            let l = d["L_m"].as_f64().ok_or("missing L_m")?;
            let lb = d["models"]["4b"]["LB"].as_f64().ok_or("missing LB")?;
            let bt = d["models"]["4b"]["BT"].as_f64().ok_or("missing BT")?;
            let b = l / lb;
            let t = b / bt;
            let xs: Vec<f64> = f64_vec(&d, "x_over_L")?.into_iter().map(|s| -0.5 * l + s * l).collect();
            let zs: Vec<f64> = f64_vec(&d, "z_over_T")?.into_iter().map(|s| -t + s * t).collect();
            let hb: Vec<f64> = f64_mat_flat(&d, "half_breadth_over_half_beam", xs.len(), zs.len())?
                .into_iter()
                .map(|v| 0.5 * b * v)
                .collect();
            let cb = d["Cb"].as_f64().ok_or("missing Cb")?;
            let vol_ref = cb * l * b * t;
            Ok(ReferenceHullDef {
                name: "npl4b",
                hull: OffsetHull::new(xs, zs, hb)?,
                default_h: default_hull_spacing("npl4b").unwrap(),
                volume_ref_m3: Some(vol_ref),
                info_json: json!({
                    "name": "npl4b",
                    "citation": d["citation"],
                    "L_m": l,
                    "B_m": b,
                    "T_m": t,
                    "volume_ref_m3": vol_ref,
                    "volume_ref_source": format!("Cb L B T with published Cb = {cb}"),
                    "origin": "amidships, centreplane, design waterline",
                }),
            })
        }
        "wigley_kajitani" => build_wigley(
            "wigley_kajitani",
            2.5,
            0.25,
            0.15625,
            "Kajitani et al. (1983), 17th ITTC cooperative experiment, Wigley parabolic model",
            "",
        ),
        "wigley_thin_michell" => build_wigley(
            "wigley_thin_michell",
            10.0,
            0.20,
            0.625,
            "Michell (1898); Wigley parabolic hull B/L = 0.02",
            "",
        ),
        "wigley_catamaran" => build_wigley(
            "wigley_catamaran",
            1.8,
            0.18,
            0.1125,
            "Insel & Molland (1992), Trans. RINA 134, Wigley catamaran model C2 (one demihull)",
            "; catamaran spacing via the pose's demihullOffset = S/2",
        ),
        "hummingbird" => {
            let d = load_lit_json(lit_dir, "hummingbird_openfoam.json")?;
            let xs = f64_vec(&d, "stations_m")?;
            let zs = f64_vec(&d, "levels_m")?;
            let hb = f64_mat_flat(&d, "half_breadths_m", xs.len(), zs.len())?;
            let vol_ref = d["particulars"]["volume_demihull_m3"].as_f64().ok_or("missing volume_demihull_m3")?;
            Ok(ReferenceHullDef {
                name: "hummingbird",
                hull: OffsetHull::new(xs, zs, hb)?,
                default_h: default_hull_spacing("hummingbird").unwrap(),
                volume_ref_m3: Some(vol_ref),
                info_json: json!({
                    "name": "hummingbird",
                    "citation": d["citation"],
                    "L_m": d["L_m"],
                    "B_m": d["B_demihull_wl_m"],
                    "T_m": d["T_m"],
                    "spacing_m": d["spacing_m"],
                    "volume_ref_m3": vol_ref,
                    "volume_ref_source": "STEP CAD demihull displacement (0.5072 m^3 full boat = 519.9 kg at rho=1025)",
                    "origin": "stem (x = 0, bow), demihull centreplane, design waterline; catamaran spacing via demihullOffset = S/2 = 1.105568 m",
                }),
            })
        }
        "series60_cb060" => {
            let d = load_lit_json(lit_dir, "series60_cb060.json")?;
            let xs = f64_vec(&d, "stations_m")?;
            let zs = f64_vec(&d, "levels_m")?;
            let hb = f64_mat_flat(&d, "half_breadths_m", xs.len(), zs.len())?;
            let p = &d["particulars_cb060_iihr_scale"];
            let l = p["Lpp_m"].as_f64().ok_or("missing Lpp_m")?;
            let b = p["B_m"].as_f64().ok_or("missing B_m")?;
            let t = p["T_m"].as_f64().ok_or("missing T_m")?;
            let cb = p["Cb_published"].as_f64().ok_or("missing Cb_published")?;
            let vol_ref = cb * l * b * t;
            Ok(ReferenceHullDef {
                name: "series60_cb060",
                hull: OffsetHull::new(xs, zs, hb)?,
                default_h: default_hull_spacing("series60_cb060").unwrap(),
                volume_ref_m3: Some(vol_ref),
                info_json: json!({
                    "name": "series60_cb060",
                    "citation": d["citation"],
                    "L_m": l,
                    "B_m": b,
                    "T_m": t,
                    "volume_ref_m3": vol_ref,
                    "volume_ref_source": "Todd (1963) DTMB Report 1712 Series 60 Cb=0.60 parent at IIHR 3.048 m scale",
                    "origin": "FP (x = 0, bow), centreplane, design waterline",
                }),
            })
        }
        "s175" => {
            let d = load_lit_json(lit_dir, "s175_container_ship.json")?;
            let scale = 1.0 / 50.0;
            let xs: Vec<f64> = f64_vec(&d, "stations_m")?.into_iter().map(|v| v * scale).collect();
            let zs: Vec<f64> = f64_vec(&d, "levels_m")?.into_iter().map(|v| v * scale).collect();
            let hb: Vec<f64> = f64_mat_flat(&d, "half_breadths_m", xs.len(), zs.len())?
                .into_iter()
                .map(|v| v * scale)
                .collect();
            let p = &d["particulars"];
            let lpp_m = p["Lpp_m"].as_f64().ok_or("missing Lpp_m")?;
            let b_m = p["B_m"].as_f64().ok_or("missing B_m")?;
            let t_m = p["T_m"].as_f64().ok_or("missing T_m")?;
            let vol_ref = p["volume_capytaine_m3"].as_f64().ok_or("missing volume_capytaine_m3")? * scale.powi(3);
            Ok(ReferenceHullDef {
                name: "s175",
                hull: OffsetHull::new(xs, zs, hb)?,
                default_h: default_hull_spacing("s175").unwrap(),
                volume_ref_m3: Some(vol_ref),
                info_json: json!({
                    "name": "s175",
                    "citation": d["citation"],
                    "L_m": lpp_m * scale,
                    "B_m": b_m * scale,
                    "T_m": t_m * scale,
                    "volume_ref_m3": vol_ref,
                    "volume_ref_source": "ITTC S-175 ShipX MGF displacement scaled 1:50 (Lpp = 3.50 m)",
                    "origin": "FP (x = 0, bow), centreplane, design waterline",
                }),
            })
        }
        "fridsma_a" => {
            let d = load_lit_json(lit_dir, "fridsma_planing_series.json")?;
            let pa = &d["parent_model_A_offsets_Lb5_beta20"];
            let z_wl = 0.052109;
            let xs = f64_vec(pa, "stations_m")?;
            let zs: Vec<f64> = f64_vec(pa, "levels_m")?.into_iter().map(|z| z - z_wl).collect();
            let hb = f64_mat_flat(pa, "half_breadths_m", xs.len(), zs.len())?;
            let vol_ref = 0.00726258;
            Ok(ReferenceHullDef {
                name: "fridsma_a",
                hull: OffsetHull::new(xs, zs, hb)?,
                default_h: default_hull_spacing("fridsma_a").unwrap(),
                volume_ref_m3: Some(vol_ref),
                info_json: json!({
                    "name": "fridsma_a",
                    "citation": d["citation"],
                    "L_m": pa["L_m"],
                    "B_m": pa["B_m"],
                    "T_m": z_wl,
                    "volume_ref_m3": vol_ref,
                    "volume_ref_source": "Fridsma (1969) Table 1 Config A (C_Delta = 0.608, b = 9 in -> Delta = 16.01 lb = 7.26 kg freshwater)",
                    "origin": "bow stem (x = 0), centreplane, static zero-trim waterline (keel at z = -0.052109 m)",
                }),
            })
        }
        "glasgow_swath3" => build_glasgow_swath(lit_dir, "glasgow_swath3", "SWATH3"),
        "glasgow_swath1" => build_glasgow_swath(lit_dir, "glasgow_swath1", "SWATH1"),
        "dtmb_series62_4667" => {
            let d = load_lit_json(lit_dir, "dtmb_series62_4667.json")?;
            let off = &d["scaled_4667_1_offsets_m"];
            let p = &d["model_4667_1_particulars"]["scaled_newcastle_model"];
            let lp = p["Lp_m"].as_f64().ok_or("missing Lp_m")?;
            let vol_target = p["volume_m3"].as_f64().ok_or("missing volume_m3")?;
            let st_x: Vec<f64> = f64_vec(off, "station_numbers")?
                .into_iter()
                .map(|s| s * (lp / 10.0))
                .collect();
            let z_keel = f64_vec(&off["heights_above_baseline"], "keel")?;
            let z_chine = f64_vec(&off["heights_above_baseline"], "chine")?;
            let z_sheer = f64_vec(&off["heights_above_baseline"], "sheer")?;
            let y_chine = f64_vec(&off["half_breadths"], "chine")?;
            let y_sheer = f64_vec(&off["half_breadths"], "sheer")?;
            let wl_defs = [
                ("WL2", 0.02),
                ("WL4", 0.04),
                ("WL6", 0.06),
                ("WL8", 0.08),
                ("WL10", 0.10),
                ("WL12", 0.12),
            ];
            let n_st = st_x.len();
            if z_keel.len() != n_st
                || z_chine.len() != n_st
                || z_sheer.len() != n_st
                || y_chine.len() != n_st
                || y_sheer.len() != n_st
            {
                return Err(format!(
                    "dtmb_series62_4667 offset arrays length mismatch against {n_st} stations"
                ));
            }
            let z_max = z_sheer.iter().copied().fold(0.0_f64, f64::max);
            let zs_raw = linspace(0.0, z_max, 91);
            let n_z = zs_raw.len();
            let mut hb_st = vec![0.0; n_st * n_z];
            for i in 0..n_st {
                let mut pairs = vec![(z_keel[i], 0.0)];
                if z_chine[i] > z_keel[i] + 1.0e-6 || y_chine[i] > 1.0e-6 {
                    pairs.push((z_chine[i], y_chine[i]));
                }
                for (wname, wz) in wl_defs {
                    if let Some(wy) = off["half_breadths"][wname]
                        .as_array()
                        .and_then(|a| a.get(i))
                        .and_then(Value::as_f64)
                        && wz > z_keel[i] + 1.0e-4
                        && wz < z_sheer[i] - 1.0e-4
                    {
                        pairs.push((wz, wy));
                    }
                }
                pairs.push((z_sheer[i], y_sheer[i]));
                pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
                let pz: Vec<f64> = pairs.iter().map(|p| p.0).collect();
                let py: Vec<f64> = pairs.iter().map(|p| p.1).collect();
                for (iz, &z) in zs_raw.iter().enumerate() {
                    if z >= z_keel[i] && z <= z_sheer[i] {
                        hb_st[i * n_z + iz] = interp1(z, &pz, &py);
                    }
                }
            }
            let xs = linspace(0.0, lp, 103);
            let mut hb = vec![0.0; xs.len() * n_z];
            let mut col = vec![0.0; n_st];
            for iz in 0..n_z {
                for i in 0..n_st {
                    col[i] = hb_st[i * n_z + iz];
                }
                for (ix, &x) in xs.iter().enumerate() {
                    hb[ix * n_z + iz] = interp1(x, &st_x, &col);
                }
            }
            let tmp_hull = OffsetHull::new(xs.clone(), zs_raw.clone(), hb.clone())?;
            let (mut lo_z, mut hi_z) = (0.01, 0.08);
            for _ in 0..24 {
                let mid = 0.5 * (lo_z + hi_z);
                if tmp_hull.volume_below(mid) < vol_target {
                    lo_z = mid;
                } else {
                    hi_z = mid;
                }
            }
            let z_wl = 0.5 * (lo_z + hi_z);
            let zs_shifted: Vec<f64> = zs_raw.into_iter().map(|z| z - z_wl).collect();
            Ok(ReferenceHullDef {
                name: "dtmb_series62_4667",
                hull: OffsetHull::new(xs, zs_shifted, hb)?,
                default_h: default_hull_spacing("dtmb_series62_4667").unwrap(),
                volume_ref_m3: Some(vol_target),
                info_json: json!({
                    "name": "dtmb_series62_4667",
                    "citation": d["citation"],
                    "L_m": lp,
                    "B_m": p["Bpx_m"],
                    "T_m": z_wl,
                    "volume_ref_m3": vol_target,
                    "volume_ref_source": "DTMB Series 62 Model 4667-1 scaled Newcastle tank displacement (6.0 kg = 0.006 m^3)",
                    "origin": format!("Station 0 bow (x = 0), centreplane, static zero-trim waterline (keel at z = -{z_wl:.5} m)"),
                }),
            })
        }
        other => Err(format!(
            "unknown reference hull `{other}`; choose from {}",
            REFERENCE_HULL_NAMES.join(", ")
        )),
    }
}
