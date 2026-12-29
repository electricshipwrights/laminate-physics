//! Canonical 2D free-surface wave-elevation (`WaveFieldArtifact`) and 3D rectilinear CFD volume
//! (`VolumeFieldArtifact`) artifacts, VTK XML RectilinearGrid (`.vtr`) writer for ParaView, and
//! pure-Rust 3D Surface Nets isosurface mesh extraction (`alpha = 0.5`, `phi = 0`, vorticity, etc.).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::MeshArtifact;

// ============================================================================
// 1. 2D Free-Surface Wave Elevation Field (`WaveFieldArtifact`)
// ============================================================================

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct WaveFieldMeta {
    pub format: String,
    pub name: String,
    pub nx: usize,
    pub ny: usize,
    pub origin: [f64; 2],
    pub spacing: [f64; 2],
    pub sym_y: bool,
    pub max_abs_eta: f32,
    pub min_eta: f32,
    pub max_eta: f32,
    pub eta_file: String,
}

/// 2D free-surface heightfield `eta(x, y)` in metres (`ix * ny + iy` row-major, matching
/// `lam_sdf_brick/sdf_raymarch.lay::render_two_level_sdf`).
#[derive(Clone, Debug)]
pub struct WaveFieldArtifact {
    pub name: String,
    pub nx: usize,
    pub ny: usize,
    pub origin: [f64; 2],
    pub spacing: [f64; 2],
    pub sym_y: bool,
    pub eta: Vec<f32>,
}

impl WaveFieldArtifact {
    pub fn validate(&self) -> Result<(), String> {
        if self.nx == 0 || self.ny == 0 {
            return Err(format!("WaveFieldArtifact dims must be > 0 (got {}x{})", self.nx, self.ny));
        }
        if !self.origin[0].is_finite() || !self.origin[1].is_finite() {
            return Err(format!("WaveFieldArtifact origin must be finite (got {:?})", self.origin));
        }
        if !self.spacing[0].is_finite()
            || self.spacing[0] <= 0.0
            || !self.spacing[1].is_finite()
            || self.spacing[1] <= 0.0
        {
            return Err(format!(
                "WaveFieldArtifact spacing must be finite and > 0 (got {:?})",
                self.spacing
            ));
        }
        let expected = self
            .nx
            .checked_mul(self.ny)
            .ok_or_else(|| format!("WaveFieldArtifact dims overflow ({}x{})", self.nx, self.ny))?;
        if self.eta.len() != expected {
            return Err(format!(
                "WaveFieldArtifact eta length {} != {}*{}",
                self.eta.len(),
                self.nx,
                self.ny
            ));
        }
        Ok(())
    }

    pub fn min_max(&self) -> (f32, f32, f32) {
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        let mut max_abs = 0.0_f32;
        for &v in &self.eta {
            if v.is_finite() {
                lo = lo.min(v);
                hi = hi.max(v);
                max_abs = max_abs.max(v.abs());
            }
        }
        if !lo.is_finite() {
            (0.0, 0.0, 0.0)
        } else {
            (lo, hi, max_abs)
        }
    }

    pub fn max_abs_eta(&self) -> f32 {
        self.min_max().2
    }

    pub fn resolve_base_path(path: &Path) -> PathBuf {
        let s = path.to_string_lossy();
        for suffix in [".wave.json", ".wave.bin", ".json"] {
            if let Some(stem) = s.strip_suffix(suffix) {
                return PathBuf::from(stem);
            }
        }
        path.to_path_buf()
    }

    /// Writes `<stem>.wave.json` + `<stem>.wave.bin` (raw little-endian `f32`).
    pub fn write_laminate(&self, base_or_json: &Path) -> Result<PathBuf, String> {
        self.validate()?;
        let base = Self::resolve_base_path(base_or_json);
        if let Some(parent) = base.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        }
        let stem_name = base
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| format!("invalid wave path {}", base.display()))?;
        let bin_name = format!("{stem_name}.wave.bin");
        let bin_path = base.with_file_name(&bin_name);
        let json_path = base.with_file_name(format!("{stem_name}.wave.json"));

        let mut bytes = Vec::with_capacity(self.eta.len() * 4);
        for &v in &self.eta {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        fs::write(&bin_path, bytes).map_err(|e| format!("write {}: {e}", bin_path.display()))?;

        let (min_eta, max_eta, max_abs_eta) = self.min_max();
        let meta = WaveFieldMeta {
            format: "laminate_wave_field_v1".to_string(),
            name: self.name.clone(),
            nx: self.nx,
            ny: self.ny,
            origin: self.origin,
            spacing: self.spacing,
            sym_y: self.sym_y,
            max_abs_eta,
            min_eta,
            max_eta,
            eta_file: bin_name,
        };
        let txt = serde_json::to_string_pretty(&meta).map_err(|e| e.to_string())?;
        fs::write(&json_path, format!("{txt}\n"))
            .map_err(|e| format!("write {}: {e}", json_path.display()))?;
        Ok(json_path)
    }

    pub fn read_laminate(path: &Path) -> Result<Self, String> {
        let base = Self::resolve_base_path(path);
        let stem_name = base
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| format!("invalid wave path {}", base.display()))?;
        let json_path = if path.is_file() && path.to_string_lossy().ends_with(".json") {
            path.to_path_buf()
        } else {
            base.with_file_name(format!("{stem_name}.wave.json"))
        };
        let txt = fs::read_to_string(&json_path)
            .map_err(|e| format!("read {}: {e}", json_path.display()))?;
        let meta: WaveFieldMeta = serde_json::from_str(&txt)
            .map_err(|e| format!("parse {}: {e}", json_path.display()))?;
        if meta.format != "laminate_wave_field_v1" {
            return Err(format!(
                "unsupported wave field format `{}` (expected `laminate_wave_field_v1`)",
                meta.format
            ));
        }
        let eta_file = validate_single_filename(&meta.eta_file, "eta_file")?;
        let dir = json_path.parent().unwrap_or_else(|| Path::new("."));
        let bin_path = dir.join(eta_file);
        let bytes = fs::read(&bin_path)
            .map_err(|e| format!("read {}: {e}", bin_path.display()))?;
        let expected = meta
            .nx
            .checked_mul(meta.ny)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| format!("wave field size overflow ({}x{})", meta.nx, meta.ny))?;
        if bytes.len() != expected {
            return Err(format!(
                "{} has {} bytes, expected {expected}",
                bin_path.display(),
                bytes.len()
            ));
        }
        let eta: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let art = Self {
            name: meta.name,
            nx: meta.nx,
            ny: meta.ny,
            origin: meta.origin,
            spacing: meta.spacing,
            sym_y: meta.sym_y,
            eta,
        };
        art.validate()?;
        Ok(art)
    }
}

// ============================================================================
// 2. 3D Rectilinear CFD Volume Field (`VolumeFieldArtifact`)
// ============================================================================

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct VolumeFieldMeta {
    pub format: String,
    pub name: String,
    pub dims: [usize; 3],
    pub xs: Vec<f64>,
    pub ys: Vec<f64>,
    pub zs: Vec<f64>,
    pub scalar_names: Vec<String>,
    pub vector_names: Vec<String>,
    pub data_file: String,
}

/// 3D rectilinear (uniform or stretched) CFD volume snapshot indexed as `ix * ny * nz + iy * nz + iz`.
#[derive(Clone, Debug)]
pub struct VolumeFieldArtifact {
    pub name: String,
    pub xs: Vec<f64>,
    pub ys: Vec<f64>,
    pub zs: Vec<f64>,
    pub scalars: BTreeMap<String, Vec<f32>>,
    pub vectors: BTreeMap<String, Vec<[f32; 3]>>,
}

impl VolumeFieldArtifact {
    pub fn uniform(
        name: impl Into<String>,
        dims: [usize; 3],
        origin: [f64; 3],
        spacing: [f64; 3],
    ) -> Self {
        let xs = (0..dims[0])
            .map(|i| origin[0] + (i as f64) * spacing[0])
            .collect();
        let ys = (0..dims[1])
            .map(|j| origin[1] + (j as f64) * spacing[1])
            .collect();
        let zs = (0..dims[2])
            .map(|k| origin[2] + (k as f64) * spacing[2])
            .collect();
        Self {
            name: name.into(),
            xs,
            ys,
            zs,
            scalars: BTreeMap::new(),
            vectors: BTreeMap::new(),
        }
    }

    pub fn dims(&self) -> [usize; 3] {
        [self.xs.len(), self.ys.len(), self.zs.len()]
    }

    pub fn n_cells(&self) -> usize {
        self.xs.len() * self.ys.len() * self.zs.len()
    }

    #[inline]
    pub fn idx(&self, ix: usize, iy: usize, iz: usize) -> usize {
        (ix * self.ys.len() + iy) * self.zs.len() + iz
    }

    pub fn validate(&self) -> Result<(), String> {
        let [nx, ny, nz] = self.dims();
        if nx < 1 || ny < 1 || nz < 1 {
            return Err(format!(
                "VolumeFieldArtifact dims must be >= 1 along each axis (got {nx}x{ny}x{nz})"
            ));
        }
        for (axis_name, coords) in [("xs", &self.xs), ("ys", &self.ys), ("zs", &self.zs)] {
            for (i, &c) in coords.iter().enumerate() {
                if !c.is_finite() {
                    return Err(format!("VolumeFieldArtifact `{axis_name}[{i}]` is non-finite"));
                }
                if i > 0 && c <= coords[i - 1] {
                    return Err(format!(
                        "VolumeFieldArtifact `{axis_name}` must be strictly increasing ({} <= {} at index {i})",
                        c,
                        coords[i - 1]
                    ));
                }
            }
        }
        let n = nx
            .checked_mul(ny)
            .and_then(|v| v.checked_mul(nz))
            .ok_or_else(|| format!("VolumeFieldArtifact dims overflow ({nx}x{ny}x{nz})"))?;
        for (k, v) in &self.scalars {
            if v.len() != n {
                return Err(format!("scalar field `{k}` len {} != {n}", v.len()));
            }
        }
        for (k, v) in &self.vectors {
            if v.len() != n {
                return Err(format!("vector field `{k}` len {} != {n}", v.len()));
            }
        }
        Ok(())
    }

    /// Computes derived `"u_mag"` and `"vorticity_mag"` scalars from `"velocity"` on the exact
    /// uniform or stretched `(xs, ys, zs)` grid (supports 1-cell 2D axes cleanly).
    pub fn compute_derived_velocity_fields(&mut self) {
        let Some(vel) = self.vectors.get("velocity") else {
            return;
        };
        let [nx, ny, nz] = self.dims();
        let n = nx * ny * nz;
        if vel.len() != n || nx == 0 || ny == 0 || nz == 0 {
            return;
        }
        let mut u_mag = Vec::with_capacity(n);
        for v in vel {
            u_mag.push((v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt());
        }
        let mut vort = vec![0.0_f32; n];
        for ix in 0..nx {
            let i0 = ix.saturating_sub(1);
            let i1 = (ix + 1).min(nx - 1);
            let inv_dx = if i1 > i0 {
                1.0 / (self.xs[i1] - self.xs[i0]).abs().max(1.0e-12) as f32
            } else {
                0.0
            };
            for iy in 0..ny {
                let j0 = iy.saturating_sub(1);
                let j1 = (iy + 1).min(ny - 1);
                let inv_dy = if j1 > j0 {
                    1.0 / (self.ys[j1] - self.ys[j0]).abs().max(1.0e-12) as f32
                } else {
                    0.0
                };
                for iz in 0..nz {
                    let k0 = iz.saturating_sub(1);
                    let k1 = (iz + 1).min(nz - 1);
                    let inv_dz = if k1 > k0 {
                        1.0 / (self.zs[k1] - self.zs[k0]).abs().max(1.0e-12) as f32
                    } else {
                        0.0
                    };

                    let vx0 = vel[(i0 * ny + iy) * nz + iz];
                    let vx1 = vel[(i1 * ny + iy) * nz + iz];
                    let vy0 = vel[(ix * ny + j0) * nz + iz];
                    let vy1 = vel[(ix * ny + j1) * nz + iz];
                    let vz0 = vel[(ix * ny + iy) * nz + k0];
                    let vz1 = vel[(ix * ny + iy) * nz + k1];

                    let dw_dy = (vy1[2] - vy0[2]) * inv_dy;
                    let dv_dz = (vz1[1] - vz0[1]) * inv_dz;
                    let du_dz = (vz1[0] - vz0[0]) * inv_dz;
                    let dw_dx = (vx1[2] - vx0[2]) * inv_dx;
                    let dv_dx = (vx1[1] - vx0[1]) * inv_dx;
                    let du_dy = (vy1[0] - vy0[0]) * inv_dy;

                    let ox = dw_dy - dv_dz;
                    let oy = du_dz - dw_dx;
                    let oz = dv_dx - du_dy;
                    vort[(ix * ny + iy) * nz + iz] = (ox * ox + oy * oy + oz * oz).sqrt();
                }
            }
        }
        self.scalars.entry("u_mag".to_string()).or_insert(u_mag);
        self.scalars
            .entry("vorticity_mag".to_string())
            .or_insert(vort);
    }

    /// Integrates VOF `"alpha"` vertically along `z` to produce a 2D free-surface elevation field
    /// `eta(x, y)` relative to `z_ref`, ready for `lamx render sdf --wave`, `lamx render wave`,
    /// or `lamx view sdf --wave`.
    pub fn extract_wave_field(&self, z_ref: f64, sym_y: bool) -> Result<WaveFieldArtifact, String> {
        self.validate()?;
        let alpha = self
            .scalars
            .get("alpha")
            .ok_or_else(|| "VolumeFieldArtifact has no `alpha` VOF scalar field".to_string())?;
        let [nx, ny, nz] = self.dims();
        if nz < 2 {
            return Err(format!(
                "extract_wave_field requires nz >= 2 (got {nx}x{ny}x{nz})"
            ));
        }

        // Compute cell heights `dz_k` from cell centers `zs`
        let mut dzs = vec![0.0_f64; nz];
        for k in 0..nz {
            dzs[k] = if k == 0 {
                (self.zs[1] - self.zs[0]).abs()
            } else if k + 1 == nz {
                (self.zs[nz - 1] - self.zs[nz - 2]).abs()
            } else {
                0.5 * (self.zs[k + 1] - self.zs[k - 1]).abs()
            };
        }

        // If `iz == 0` is a solid ghost floor layer (`alpha == 0` everywhere), integrate interior `1..nz-1`.
        let bottom_ghost = nz >= 4
            && (0..nx).all(|ix| (0..ny).all(|iy| alpha[self.idx(ix, iy, 0)] <= 1.0e-5));
        let k_start = if bottom_ghost { 1 } else { 0 };
        let k_end = if bottom_ghost { nz - 1 } else { nz };
        let z_floor = if bottom_ghost {
            0.5 * (self.zs[0] + self.zs[1])
        } else {
            self.zs[0] - 0.5 * dzs[0]
        };

        let bc = self.scalars.get("bc");
        let phi = self.scalars.get("phi");

        // Trim 1-cell solid ghost walls along x/y outer boundaries (e.g. `iy = 0, ny - 1` with `bc = -1.25`).
        let is_wall_cell = |ix: usize, iy: usize, iz: usize| -> bool {
            let idx = self.idx(ix, iy, iz);
            let dry = alpha[idx] <= 1.0e-5;
            let wall_bc = bc.is_some_and(|b| {
                let v = b[idx];
                v <= -0.95 && v > -1.75
            });
            dry && wall_bc
        };
        let mut ix_lo = 0usize;
        let mut ix_hi = nx;
        if nx >= 4 && (0..ny).all(|iy| (k_start..k_end).all(|iz| is_wall_cell(0, iy, iz))) {
            ix_lo = 1;
        }
        if ix_hi - ix_lo >= 3
            && (0..ny).all(|iy| (k_start..k_end).all(|iz| is_wall_cell(nx - 1, iy, iz)))
        {
            ix_hi = nx - 1;
        }
        let mut iy_lo = 0usize;
        let mut iy_hi = ny;
        if ny >= 4 && (ix_lo..ix_hi).all(|ix| (k_start..k_end).all(|iz| is_wall_cell(ix, 0, iz))) {
            iy_lo = 1;
        }
        if iy_hi - iy_lo >= 3
            && (ix_lo..ix_hi).all(|ix| (k_start..k_end).all(|iz| is_wall_cell(ix, ny - 1, iz)))
        {
            iy_hi = ny - 1;
        }

        let onx = ix_hi - ix_lo;
        let ony = iy_hi - iy_lo;
        let mut eta = vec![0.0_f32; onx * ony];
        let mut valid = vec![true; onx * ony];

        for ox in 0..onx {
            let ix = ix_lo + ox;
            for oy in 0..ony {
                let iy = iy_lo + oy;
                let mut h_col = 0.0_f64;
                let mut obstructed = false;
                let mut all_wall = true;
                for iz in k_start..k_end {
                    let idx = self.idx(ix, iy, iz);
                    if !is_wall_cell(ix, iy, iz) {
                        all_wall = false;
                    }
                    if let Some(p) = phi
                        && p[idx] < 0.0
                        && self.zs[iz] <= z_ref + 0.5 * dzs[iz]
                    {
                        obstructed = true;
                    }
                    let a = (alpha[idx] as f64).clamp(0.0, 1.0);
                    h_col += a * dzs[iz];
                }
                let out_i = ox * ony + oy;
                if obstructed || all_wall {
                    valid[out_i] = false;
                    eta[out_i] = 0.0;
                } else {
                    eta[out_i] = (z_floor + h_col - z_ref) as f32;
                }
            }
        }

        // Smoothly fill obstructed (hull/obstacle) columns from surrounding open-water columns
        // using synchronized Jacobi passes (`known_next` swapped after each sweep so `0.0`
        // placeholders never leak into neighbors) so wide hulls fill cleanly to the centerline.
        if valid.iter().any(|&v| !v) && valid.iter().any(|&v| v) {
            let mut next = eta.clone();
            let mut known = valid.clone();
            let mut known_next = known.clone();
            let n_iters = onx.max(ony) + 16;
            for _ in 0..n_iters {
                let mut any_newly_known = false;
                let mut max_delta = 0.0_f32;
                for ox in 0..onx {
                    for oy in 0..ony {
                        let i = ox * ony + oy;
                        if valid[i] {
                            continue;
                        }
                        let mut sum = 0.0_f32;
                        let mut cnt = 0.0_f32;
                        for (dx, dy) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                            let nx_i = ox as isize + dx;
                            let ny_i = oy as isize + dy;
                            if nx_i >= 0 && nx_i < onx as isize && ny_i >= 0 && ny_i < ony as isize
                            {
                                let j = (nx_i as usize) * ony + (ny_i as usize);
                                if known[j] {
                                    sum += eta[j];
                                    cnt += 1.0;
                                }
                            }
                        }
                        if cnt > 0.0 {
                            let val = sum / cnt;
                            if !known[i] {
                                known_next[i] = true;
                                any_newly_known = true;
                            } else {
                                max_delta = max_delta.max((val - eta[i]).abs());
                            }
                            next[i] = val;
                        }
                    }
                }
                eta.copy_from_slice(&next);
                known.copy_from_slice(&known_next);
                if !any_newly_known && max_delta < 1.0e-5 {
                    break;
                }
            }
        }

        let x_slice = &self.xs[ix_lo..ix_hi];
        let y_slice = &self.ys[iy_lo..iy_hi];
        let dx_avg = if onx > 1 {
            (x_slice[onx - 1] - x_slice[0]) / ((onx - 1) as f64)
        } else {
            1.0
        };
        let dy_avg = if ony > 1 {
            (y_slice[ony - 1] - y_slice[0]) / ((ony - 1) as f64)
        } else {
            1.0
        };

        // If the source grid is stretched (non-uniform `xs` or `ys`), bilinearly resample `eta`
        // onto a uniform `(onx, ony)` grid so uniform-grid consumers (`sdf_raymarch`, `render wave`)
        // preserve exact world-space alignment with the hull.
        let is_non_uniform = |coords: &[f64], h: f64| -> bool {
            coords.windows(2).any(|w| ((w[1] - w[0]) - h).abs() > 1.0e-5 * h.abs().max(1.0))
        };
        let eta_out = if (onx > 2 && is_non_uniform(x_slice, dx_avg))
            || (ony > 2 && is_non_uniform(y_slice, dy_avg))
        {
            let mut resampled = vec![0.0_f32; onx * ony];
            for ux in 0..onx {
                let xq = x_slice[0] + (ux as f64) * dx_avg;
                let (x0, x1, tx) = locate_1d_axis(x_slice, xq);
                for uy in 0..ony {
                    let yq = y_slice[0] + (uy as f64) * dy_avg;
                    let (y0, y1, ty) = locate_1d_axis(y_slice, yq);
                    let c00 = eta[x0 * ony + y0];
                    let c10 = eta[x1 * ony + y0];
                    let c01 = eta[x0 * ony + y1];
                    let c11 = eta[x1 * ony + y1];
                    let a = c00 + (c10 - c00) * tx;
                    let b = c01 + (c11 - c01) * tx;
                    resampled[ux * ony + uy] = a + (b - a) * ty;
                }
            }
            resampled
        } else {
            eta
        };

        Ok(WaveFieldArtifact {
            name: format!("{}_wave", self.name),
            nx: onx,
            ny: ony,
            origin: [x_slice[0], y_slice[0]],
            spacing: [dx_avg, dy_avg],
            sym_y,
            eta: eta_out,
        })
    }

    /// Writes a standards-compliant VTK XML RectilinearGrid (`.vtr`) file readable directly by
    /// ParaView and PyVista (inline little-endian base64 binary `Float32` arrays, `x`-fastest order).
    pub fn write_vtr(&self, path: &Path) -> Result<(), String> {
        self.validate()?;
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        }
        let [nx, ny, nz] = self.dims();
        let mut xml = String::with_capacity(4096);
        xml.push_str("<?xml version=\"1.0\"?>\n");
        xml.push_str("<VTKFile type=\"RectilinearGrid\" version=\"0.1\" byte_order=\"LittleEndian\" header_type=\"UInt32\">\n");
        xml.push_str(&format!(
            "  <RectilinearGrid WholeExtent=\"0 {} 0 {} 0 {}\">\n",
            nx - 1,
            ny - 1,
            nz - 1
        ));
        xml.push_str(&format!(
            "    <Piece Extent=\"0 {} 0 {} 0 {}\">\n",
            nx - 1,
            ny - 1,
            nz - 1
        ));

        // PointData (reordered from ix*ny*nz + iy*nz + iz to VTK's x-fastest iz*ny*nx + iy*nx + ix)
        let default_scalar = self
            .scalars
            .keys()
            .next()
            .map(String::as_str)
            .unwrap_or("");
        let default_vec = self
            .vectors
            .keys()
            .next()
            .map(String::as_str)
            .unwrap_or("");
        xml.push_str("      <PointData");
        if !default_scalar.is_empty() {
            xml.push_str(&format!(" Scalars=\"{}\"", xml_escape(default_scalar)));
        }
        if !default_vec.is_empty() {
            xml.push_str(&format!(" Vectors=\"{}\"", xml_escape(default_vec)));
        }
        xml.push_str(">\n");

        let mut tmp = Vec::with_capacity(nx * ny * nz);
        for (name, data) in &self.scalars {
            tmp.clear();
            for iz in 0..nz {
                for iy in 0..ny {
                    for ix in 0..nx {
                        tmp.push(data[self.idx(ix, iy, iz)]);
                    }
                }
            }
            let b64 = encode_vtk_f32_binary(&tmp)?;
            xml.push_str(&format!(
                "        <DataArray type=\"Float32\" Name=\"{}\" NumberOfComponents=\"1\" format=\"binary\">\n          {b64}\n        </DataArray>\n",
                xml_escape(name)
            ));
        }

        let mut vtmp = Vec::with_capacity(nx * ny * nz * 3);
        for (name, data) in &self.vectors {
            vtmp.clear();
            for iz in 0..nz {
                for iy in 0..ny {
                    for ix in 0..nx {
                        let v = data[self.idx(ix, iy, iz)];
                        vtmp.extend_from_slice(&v);
                    }
                }
            }
            let b64 = encode_vtk_f32_binary(&vtmp)?;
            xml.push_str(&format!(
                "        <DataArray type=\"Float32\" Name=\"{}\" NumberOfComponents=\"3\" format=\"binary\">\n          {b64}\n        </DataArray>\n",
                xml_escape(name)
            ));
        }
        xml.push_str("      </PointData>\n");

        // Coordinates
        xml.push_str("      <Coordinates>\n");
        for (axis_name, coords) in [("x", &self.xs), ("y", &self.ys), ("z", &self.zs)] {
            let f32s: Vec<f32> = coords.iter().map(|&v| v as f32).collect();
            let b64 = encode_vtk_f32_binary(&f32s)?;
            xml.push_str(&format!(
                "        <DataArray type=\"Float32\" Name=\"{axis_name}\" format=\"binary\">\n          {b64}\n        </DataArray>\n"
            ));
        }
        xml.push_str("      </Coordinates>\n");
        xml.push_str("    </Piece>\n");
        xml.push_str("  </RectilinearGrid>\n");
        xml.push_str("</VTKFile>\n");

        fs::write(path, xml).map_err(|e| format!("write {}: {e}", path.display()))
    }

    /// Pure-Rust 3D Surface Nets isosurface mesh extractor on uniform or stretched rectilinear grids.
    ///
    /// Normals point from `val >= iso` toward `val < iso` (upward for VOF `alpha = 0.5`; use
    /// [`Self::extract_isosurface_mesh_oriented`] with `invert = true` for outward SDF `phi = 0.0`
    /// where solid interior is `< 0`).
    pub fn extract_isosurface_mesh(
        &self,
        field_name: &str,
        iso: f32,
        mesh_name: impl Into<String>,
    ) -> Result<MeshArtifact, String> {
        self.extract_isosurface_mesh_oriented(field_name, iso, false, mesh_name)
    }

    /// Surface Nets isosurface extractor with explicit normal orientation (`invert = true` flips
    /// triangle winding so normals point from `val < iso` toward `val >= iso`, e.g. SDF `phi = 0`).
    pub fn extract_isosurface_mesh_oriented(
        &self,
        field_name: &str,
        iso: f32,
        invert: bool,
        mesh_name: impl Into<String>,
    ) -> Result<MeshArtifact, String> {
        self.validate()?;
        let data = self.scalars.get(field_name).ok_or_else(|| {
            let avail: Vec<&str> = self.scalars.keys().map(String::as_str).collect();
            format!("scalar field `{field_name}` not found (available: {})", avail.join(", "))
        })?;
        let [nx, ny, nz] = self.dims();
        if nx < 2 || ny < 2 || nz < 2 {
            return Err(format!(
                "Surface Nets isosurface requires dims >= 2 along each axis (got {nx}x{ny}x{nz})"
            ));
        }
        let (cx, cy, cz) = (nx - 1, ny - 1, nz - 1);

        // 1. Place one dual vertex inside every active cube whose 8 corners straddle `iso`.
        const EDGES: [(usize, usize); 12] = [
            (0, 1), (2, 3), (4, 5), (6, 7),
            (0, 2), (1, 3), (4, 6), (5, 7),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ];
        const CORNERS: [(usize, usize, usize); 8] = [
            (0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0),
            (0, 0, 1), (1, 0, 1), (0, 1, 1), (1, 1, 1),
        ];

        let mut cell_vid = vec![u32::MAX; cx * cy * cz];
        let mut verts: Vec<[f32; 3]> = Vec::new();
        let cidx = |ix: usize, iy: usize, iz: usize| (ix * cy + iy) * cz + iz;

        for ix in 0..cx {
            let x0 = self.xs[ix] as f32;
            let x1 = self.xs[ix + 1] as f32;
            for iy in 0..cy {
                let y0 = self.ys[iy] as f32;
                let y1 = self.ys[iy + 1] as f32;
                for iz in 0..cz {
                    let z0 = self.zs[iz] as f32;
                    let z1 = self.zs[iz + 1] as f32;
                    let mut vals = [0.0_f32; 8];
                    let mut mask = 0u8;
                    for (ci, &(dx, dy, dz)) in CORNERS.iter().enumerate() {
                        let v = data[self.idx(ix + dx, iy + dy, iz + dz)] - iso;
                        vals[ci] = v;
                        if v >= 0.0 {
                            mask |= 1u8 << ci;
                        }
                    }
                    if mask == 0 || mask == 0xFF {
                        continue;
                    }
                    let cpos = [
                        [x0, y0, z0], [x1, y0, z0], [x0, y1, z0], [x1, y1, z0],
                        [x0, y0, z1], [x1, y0, z1], [x0, y1, z1], [x1, y1, z1],
                    ];
                    let mut sum = [0.0_f32; 3];
                    let mut cnt = 0.0_f32;
                    for &(a, b) in &EDGES {
                        let va = vals[a];
                        let vb = vals[b];
                        if (va >= 0.0) != (vb >= 0.0) {
                            let denom = va - vb;
                            let t = if denom.abs() > 1.0e-12 {
                                (va / denom).clamp(0.0, 1.0)
                            } else {
                                0.5
                            };
                            sum[0] += cpos[a][0] + t * (cpos[b][0] - cpos[a][0]);
                            sum[1] += cpos[a][1] + t * (cpos[b][1] - cpos[a][1]);
                            sum[2] += cpos[a][2] + t * (cpos[b][2] - cpos[a][2]);
                            cnt += 1.0;
                        }
                    }
                    if cnt > 0.0 {
                        let vid = verts.len() as u32;
                        verts.push([sum[0] / cnt, sum[1] / cnt, sum[2] / cnt]);
                        cell_vid[cidx(ix, iy, iz)] = vid;
                    }
                }
            }
        }

        // 2. Emit 2 triangles per interior grid edge that crosses `iso`, oriented outward
        //    (from `val >= iso` toward `val < iso`).
        let mut tris: Vec<[f32; 9]> = Vec::new();
        let mut push_quad = |q: [u32; 4], flip: bool| {
            if q.iter().any(|&v| v == u32::MAX) {
                return;
            }
            let eff_flip = flip ^ invert;
            let [a, b, c, d] = if eff_flip {
                [verts[q[0] as usize], verts[q[3] as usize], verts[q[2] as usize], verts[q[1] as usize]]
            } else {
                [verts[q[0] as usize], verts[q[1] as usize], verts[q[2] as usize], verts[q[3] as usize]]
            };
            tris.push([a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]]);
            tris.push([a[0], a[1], a[2], c[0], c[1], c[2], d[0], d[1], d[2]]);
        };

        // X-directed interior edges: (ix..ix+1, iy, iz) for iy in 1..cy, iz in 1..cz
        for ix in 0..cx {
            for iy in 1..cy {
                for iz in 1..cz {
                    let v0 = data[self.idx(ix, iy, iz)] >= iso;
                    let v1 = data[self.idx(ix + 1, iy, iz)] >= iso;
                    if v0 != v1 {
                        let q = [
                            cell_vid[cidx(ix, iy - 1, iz - 1)],
                            cell_vid[cidx(ix, iy, iz - 1)],
                            cell_vid[cidx(ix, iy, iz)],
                            cell_vid[cidx(ix, iy - 1, iz)],
                        ];
                        push_quad(q, v1);
                    }
                }
            }
        }
        // Y-directed interior edges: (ix, iy..iy+1, iz) for ix in 1..cx, iz in 1..cz
        for ix in 1..cx {
            for iy in 0..cy {
                for iz in 1..cz {
                    let v0 = data[self.idx(ix, iy, iz)] >= iso;
                    let v1 = data[self.idx(ix, iy + 1, iz)] >= iso;
                    if v0 != v1 {
                        let q = [
                            cell_vid[cidx(ix - 1, iy, iz - 1)],
                            cell_vid[cidx(ix - 1, iy, iz)],
                            cell_vid[cidx(ix, iy, iz)],
                            cell_vid[cidx(ix, iy, iz - 1)],
                        ];
                        push_quad(q, v1);
                    }
                }
            }
        }
        // Z-directed interior edges: (ix, iy, iz..iz+1) for ix in 1..cx, iy in 1..cy
        for ix in 1..cx {
            for iy in 1..cy {
                for iz in 0..cz {
                    let v0 = data[self.idx(ix, iy, iz)] >= iso;
                    let v1 = data[self.idx(ix, iy, iz + 1)] >= iso;
                    if v0 != v1 {
                        let q = [
                            cell_vid[cidx(ix - 1, iy - 1, iz)],
                            cell_vid[cidx(ix, iy - 1, iz)],
                            cell_vid[cidx(ix, iy, iz)],
                            cell_vid[cidx(ix - 1, iy, iz)],
                        ];
                        push_quad(q, v1);
                    }
                }
            }
        }

        Ok(MeshArtifact {
            name: mesh_name.into(),
            tris,
        })
    }

    pub fn resolve_base_path(path: &Path) -> PathBuf {
        let s = path.to_string_lossy();
        for suffix in [".field.json", ".field.bin", ".json"] {
            if let Some(stem) = s.strip_suffix(suffix) {
                return PathBuf::from(stem);
            }
        }
        path.to_path_buf()
    }

    /// Saves `<stem>.field.json` + `<stem>.field.bin` for fast disk round-trips into `lamx render`.
    pub fn write_laminate(&self, base_or_json: &Path) -> Result<PathBuf, String> {
        self.validate()?;
        let base = Self::resolve_base_path(base_or_json);
        if let Some(parent) = base.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        }
        let stem_name = base
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| format!("invalid field path {}", base.display()))?;
        let bin_name = format!("{stem_name}.field.bin");
        let bin_path = base.with_file_name(&bin_name);
        let json_path = base.with_file_name(format!("{stem_name}.field.json"));

        let n = self.n_cells();
        let total_f32 = self.scalars.len() * n + self.vectors.len() * n * 3;
        let mut bytes = Vec::with_capacity(total_f32 * 4);
        let mut scalar_names = Vec::with_capacity(self.scalars.len());
        for (name, data) in &self.scalars {
            scalar_names.push(name.clone());
            for &v in data {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        let mut vector_names = Vec::with_capacity(self.vectors.len());
        for (name, data) in &self.vectors {
            vector_names.push(name.clone());
            for v in data {
                bytes.extend_from_slice(&v[0].to_le_bytes());
                bytes.extend_from_slice(&v[1].to_le_bytes());
                bytes.extend_from_slice(&v[2].to_le_bytes());
            }
        }
        fs::write(&bin_path, bytes).map_err(|e| format!("write {}: {e}", bin_path.display()))?;

        let meta = VolumeFieldMeta {
            format: "laminate_volume_field_v1".to_string(),
            name: self.name.clone(),
            dims: self.dims(),
            xs: self.xs.clone(),
            ys: self.ys.clone(),
            zs: self.zs.clone(),
            scalar_names,
            vector_names,
            data_file: bin_name,
        };
        let txt = serde_json::to_string_pretty(&meta).map_err(|e| e.to_string())?;
        fs::write(&json_path, format!("{txt}\n"))
            .map_err(|e| format!("write {}: {e}", json_path.display()))?;
        Ok(json_path)
    }

    pub fn read_laminate(path: &Path) -> Result<Self, String> {
        let base = Self::resolve_base_path(path);
        let stem_name = base
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| format!("invalid field path {}", base.display()))?;
        let json_path = if path.is_file() && path.to_string_lossy().ends_with(".json") {
            path.to_path_buf()
        } else {
            base.with_file_name(format!("{stem_name}.field.json"))
        };
        let txt = fs::read_to_string(&json_path)
            .map_err(|e| format!("read {}: {e}", json_path.display()))?;
        let meta: VolumeFieldMeta = serde_json::from_str(&txt)
            .map_err(|e| format!("parse {}: {e}", json_path.display()))?;
        if meta.format != "laminate_volume_field_v1" {
            return Err(format!(
                "unsupported volume field format `{}` (expected `laminate_volume_field_v1`)",
                meta.format
            ));
        }
        if meta.dims != [meta.xs.len(), meta.ys.len(), meta.zs.len()] {
            return Err(format!(
                "volume field dims {:?} mismatch coordinate lengths ({}, {}, {})",
                meta.dims,
                meta.xs.len(),
                meta.ys.len(),
                meta.zs.len()
            ));
        }
        let data_file = validate_single_filename(&meta.data_file, "data_file")?;
        let dir = json_path.parent().unwrap_or_else(|| Path::new("."));
        let bin_path = dir.join(data_file);
        let bytes = fs::read(&bin_path)
            .map_err(|e| format!("read {}: {e}", bin_path.display()))?;
        let n = meta.dims[0]
            .checked_mul(meta.dims[1])
            .and_then(|v| v.checked_mul(meta.dims[2]))
            .ok_or_else(|| format!("volume field dims overflow {:?}", meta.dims))?;
        let expected = meta
            .scalar_names
            .len()
            .checked_mul(n)
            .and_then(|s_cnt| {
                meta.vector_names
                    .len()
                    .checked_mul(n)
                    .and_then(|v_cnt| v_cnt.checked_mul(3))
                    .and_then(|v_floats| s_cnt.checked_add(v_floats))
            })
            .and_then(|floats| floats.checked_mul(4))
            .ok_or_else(|| "volume field binary byte count overflow".to_string())?;
        if bytes.len() != expected {
            return Err(format!(
                "{} has {} bytes, expected {expected}",
                bin_path.display(),
                bytes.len()
            ));
        }

        let mut off = 0usize;
        let mut scalars = BTreeMap::new();
        for name in meta.scalar_names {
            let mut vals = Vec::with_capacity(n);
            for _ in 0..n {
                vals.push(f32::from_le_bytes([
                    bytes[off],
                    bytes[off + 1],
                    bytes[off + 2],
                    bytes[off + 3],
                ]));
                off += 4;
            }
            scalars.insert(name, vals);
        }
        let mut vectors = BTreeMap::new();
        for name in meta.vector_names {
            let mut vals = Vec::with_capacity(n);
            for _ in 0..n {
                let x = f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
                let y = f32::from_le_bytes([bytes[off + 4], bytes[off + 5], bytes[off + 6], bytes[off + 7]]);
                let z = f32::from_le_bytes([bytes[off + 8], bytes[off + 9], bytes[off + 10], bytes[off + 11]]);
                off += 12;
                vals.push([x, y, z]);
            }
            vectors.insert(name, vals);
        }

        let art = Self {
            name: meta.name,
            xs: meta.xs,
            ys: meta.ys,
            zs: meta.zs,
            scalars,
            vectors,
        };
        art.validate()?;
        Ok(art)
    }
}

fn validate_single_filename<'a>(name: &'a str, field: &str) -> Result<&'a str, String> {
    if name.is_empty() || name.contains('/') || name.contains('\\') {
        return Err(format!("invalid `{field}` filename `{name}`"));
    }
    let mut comps = Path::new(name).components();
    match (comps.next(), comps.next()) {
        (Some(std::path::Component::Normal(_)), None) => Ok(name),
        _ => Err(format!("invalid `{field}` filename `{name}` (must be a single normal filename)")),
    }
}

fn locate_1d_axis(coords: &[f64], x: f64) -> (usize, usize, f32) {
    let n = coords.len();
    if n <= 1 || x <= coords[0] {
        return (0, 0, 0.0);
    }
    if x >= coords[n - 1] {
        return (n - 1, n - 1, 0.0);
    }
    let hi = coords.partition_point(|&c| c < x).clamp(1, n - 1);
    let lo = hi - 1;
    let span = (coords[hi] - coords[lo]).max(1.0e-12);
    let t = ((x - coords[lo]) / span).clamp(0.0, 1.0) as f32;
    (lo, hi, t)
}

fn xml_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

fn encode_base64(data: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((n >> 6) & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(n & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

/// Encodes `f32` slice in VTK XML `format="binary"` (little-endian `u32` byte-count header + `f32` payload, base64).
fn encode_vtk_f32_binary(vals: &[f32]) -> Result<String, String> {
    let payload_bytes = vals
        .len()
        .checked_mul(4)
        .ok_or_else(|| "VTK binary array byte length overflow".to_string())?;
    let header_len = u32::try_from(payload_bytes)
        .map_err(|_| format!("VTK binary array exceeds u32 UInt32 header ({payload_bytes} bytes)"))?;
    let mut buf = Vec::with_capacity(4 + payload_bytes);
    buf.extend_from_slice(&header_len.to_le_bytes());
    for &v in vals {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    Ok(encode_base64(&buf))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn volume_field_wave_surface_nets_and_vtr_roundtrip() {
        let mut vf = VolumeFieldArtifact::uniform("test_tank", [10, 8, 10], [0.0, -0.4, -0.5], [0.1, 0.1, 0.1]);
        let [nx, ny, nz] = vf.dims();
        let mut alpha = vec![0.0_f32; nx * ny * nz];
        let mut vel = vec![[0.0_f32; 3]; nx * ny * nz];
        for ix in 0..nx {
            let x = vf.xs[ix];
            let eta_exact = 0.04 * (std::f64::consts::TAU * x / 0.9).sin();
            for iy in 0..ny {
                for iz in 0..nz {
                    let z = vf.zs[iz];
                    let a = if iz == 0 {
                        0.0
                    } else {
                        ((eta_exact - z) / 0.1 + 0.5).clamp(0.0, 1.0)
                    };
                    let i = vf.idx(ix, iy, iz);
                    alpha[i] = a as f32;
                    vel[i] = [1.5, 0.0, (0.2 * x) as f32];
                }
            }
        }
        vf.scalars.insert("alpha".to_string(), alpha);
        vf.vectors.insert("velocity".to_string(), vel);
        vf.compute_derived_velocity_fields();
        assert!(vf.scalars.contains_key("u_mag"));
        assert!(vf.scalars.contains_key("vorticity_mag"));

        let wave = vf.extract_wave_field(0.0, false).unwrap();
        assert_eq!(wave.nx, nx);
        assert_eq!(wave.ny, ny);
        assert!(wave.max_abs_eta() > 0.03);

        let mesh = vf.extract_isosurface_mesh("alpha", 0.5, "water_iso").unwrap();
        assert!(mesh.tris.len() > 20, "expected free-surface tris, got {}", mesh.tris.len());

        let tmp = std::env::temp_dir().join(format!("lam_field_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let vtr_path = tmp.join("tank.vtr");
        vf.write_vtr(&vtr_path).unwrap();
        let vtr_txt = fs::read_to_string(&vtr_path).unwrap();
        assert!(vtr_txt.contains("<RectilinearGrid"));
        assert!(vtr_txt.contains("Name=\"alpha\""));
        assert!(vtr_txt.contains("Name=\"velocity\""));

        let f_json = vf.write_laminate(&tmp.join("snap")).unwrap();
        let loaded = VolumeFieldArtifact::read_laminate(&f_json).unwrap();
        assert_eq!(loaded.dims(), vf.dims());
        assert_eq!(loaded.scalars["alpha"], vf.scalars["alpha"]);

        let w_json = wave.write_laminate(&tmp.join("wave")).unwrap();
        let w_loaded = WaveFieldArtifact::read_laminate(&w_json).unwrap();
        assert_eq!(w_loaded.eta, wave.eta);

        // Path traversal guard in read_laminate
        let bad_json = tmp.join("bad.wave.json");
        fs::write(
            &bad_json,
            r#"{"format":"laminate_wave_field_v1","name":"x","nx":2,"ny":2,"origin":[0,0],"spacing":[1,1],"sym_y":false,"max_abs_eta":0,"min_eta":0,"max_eta":0,"eta_file":"../secret.bin"}"#,
        )
        .unwrap();
        assert!(WaveFieldArtifact::read_laminate(&bad_json).is_err());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn stretched_wave_resampling_inpainting_and_2d_slice_support() {
        // 1. Stretched grid linear slope `eta(x) = 0.05 * x` with wide obstructed hull patch
        let xs: Vec<f64> = vec![-2.0, -1.2, -0.6, -0.3, 0.0, 0.3, 0.6, 1.2, 2.0];
        let ys: Vec<f64> = vec![-1.0, -0.4, -0.2, 0.0, 0.2, 0.4, 1.0];
        let zs: Vec<f64> = vec![-0.4, -0.2, 0.0, 0.2, 0.4];
        let (nx, ny, nz) = (xs.len(), ys.len(), zs.len());
        let mut alpha = vec![0.0_f32; nx * ny * nz];
        let mut phi = vec![1.0_f32; nx * ny * nz];
        for ix in 0..nx {
            let eta_true = 0.05 * xs[ix];
            for iy in 0..ny {
                let in_hull = xs[ix].abs() <= 0.35 && ys[iy].abs() <= 0.25;
                for iz in 0..nz {
                    let i = (ix * ny + iy) * nz + iz;
                    if in_hull && zs[iz] <= 0.05 {
                        phi[i] = -0.1;
                        alpha[i] = 0.0;
                    } else {
                        alpha[i] = ((eta_true - zs[iz]) / 0.2 + 0.5).clamp(0.0, 1.0) as f32;
                    }
                }
            }
        }
        let mut scalars = BTreeMap::new();
        scalars.insert("alpha".to_string(), alpha);
        scalars.insert("phi".to_string(), phi);
        let vf = VolumeFieldArtifact {
            name: "stretched".to_string(),
            xs,
            ys,
            zs,
            scalars,
            vectors: BTreeMap::new(),
        };
        let wf = vf.extract_wave_field(0.0, false).unwrap();
        // Uniform resampling puts ix = 1 at x = -1.5 -> eta ~ -0.075 (not warped to xs[1] = -1.2!)
        let x1 = wf.origin[0] + wf.spacing[0];
        assert!((wf.eta[wf.ny] as f64 - 0.05 * x1).abs() < 0.015);
        // Obstructed center column (x = 0) stays smooth near 0.0 without leaking false trenches
        let c = wf.eta[(wf.nx / 2) * wf.ny + (wf.ny / 2)];
        assert!(c.abs() < 0.02, "inpainted center eta={c}");

        // 2. 2D `ny == 1` field (`FallingBlock` 4x1x6) validates, computes derived fields & writes VTR
        let mut vf2d = VolumeFieldArtifact::uniform("falling_2d", [4, 1, 6], [0.0, 0.0, 0.0], [0.05, 0.05, 0.05]);
        vf2d.scalars.insert("alpha".to_string(), vec![0.5_f32; 24]);
        vf2d.vectors.insert("velocity".to_string(), vec![[1.0, 0.0, -2.0]; 24]);
        vf2d.validate().unwrap();
        vf2d.compute_derived_velocity_fields();
        assert!(vf2d.scalars.contains_key("u_mag"));
        assert!(vf2d.scalars.contains_key("vorticity_mag"));
        assert!(vf2d.extract_isosurface_mesh("alpha", 0.5, "iso").is_err());
    }
}
