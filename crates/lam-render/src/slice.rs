//! 2D orthogonal CFD slice & top-down free-surface wave elevation PNG renderers.
//!
//! Works directly on uniform and stretched [`VolumeFieldArtifact`]s and [`WaveFieldArtifact`]s
//! with zero external imaging or plotting crates.

use std::fmt;
use std::path::Path;
use std::str::FromStr;

use lam_artifacts::{VolumeFieldArtifact, WaveFieldArtifact, write_rgb_png};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
pub enum SliceAxis {
    /// Constant-`x` transverse cross-section (`y` horizontal, `z` vertical).
    X,
    /// Constant-`y` longitudinal centerline / side elevation (`x` horizontal, `z` vertical).
    #[default]
    Y,
    /// Constant-`z` horizontal waterline plan view (`x` horizontal, `y` vertical).
    Z,
}

impl fmt::Display for SliceAxis {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::X => f.write_str("x"),
            Self::Y => f.write_str("y"),
            Self::Z => f.write_str("z"),
        }
    }
}

impl FromStr for SliceAxis {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "x" => Ok(Self::X),
            "y" => Ok(Self::Y),
            "z" => Ok(Self::Z),
            other => Err(format!("unknown slice axis `{other}` (expected x|y|z)")),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
pub enum ColorMap {
    /// Automatically picks `Water` for `alpha`, `RdBu` for `p_rgh`/`phi`/`eta`, `Turbo` for
    /// `vorticity_mag`, and `Viridis` for everything else.
    #[default]
    Auto,
    /// Perceptually uniform purple -> teal -> yellow (velocity magnitude, eddy viscosity).
    Viridis,
    /// Diverging blue -> white -> red centered at zero (pressure `p_rgh`, wave `eta`, SDF `phi`).
    RdBu,
    /// Crisp maritime air (`#edf3f8`) -> deep ocean water (`#0b4f8a`) for VOF `alpha`.
    Water,
    /// High-contrast blue -> cyan -> green -> yellow -> red (vorticity, cavitation).
    Turbo,
}

impl fmt::Display for ColorMap {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            Self::Auto => "auto",
            Self::Viridis => "viridis",
            Self::RdBu => "rdbu",
            Self::Water => "water",
            Self::Turbo => "turbo",
        };
        f.write_str(s)
    }
}

impl FromStr for ColorMap {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "viridis" => Ok(Self::Viridis),
            "rdbu" | "rd-bu" | "diverging" => Ok(Self::RdBu),
            "water" | "vof" => Ok(Self::Water),
            "turbo" => Ok(Self::Turbo),
            other => Err(format!(
                "unknown colormap `{other}` (expected auto|viridis|rdbu|water|turbo)"
            )),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct SliceRenderOptions {
    /// Scalar field name inside the `VolumeFieldArtifact` (e.g. `alpha`, `u_mag`, `vorticity_mag`, `p_rgh`).
    #[serde(default = "default_field")]
    pub field: String,
    #[serde(default)]
    pub axis: SliceAxis,
    /// Physical slice coordinate [m] along `axis` (defaults to the midpoint of the domain).
    pub coord: Option<f64>,
    #[serde(default = "default_slice_width")]
    pub width: u32,
    /// Optional explicit output height in pixels (defaults to true physical aspect ratio).
    pub height: Option<u32>,
    #[serde(default)]
    pub cmap: ColorMap,
    pub vmin: Option<f32>,
    pub vmax: Option<f32>,
    /// Overlay crisp `alpha = 0.5` free-surface contour when `alpha` scalar is present.
    #[serde(default = "default_true")]
    pub show_free_surface: bool,
    /// Mask solid hull/wall cells (`phi < 0` or `bc in (-1.75, -0.5)`) in dark slate.
    #[serde(default = "default_true")]
    pub show_solid: bool,
    #[serde(default = "default_true")]
    pub colorbar: bool,
}

fn default_field() -> String {
    "alpha".to_string()
}
fn default_slice_width() -> u32 {
    960
}
fn default_true() -> bool {
    true
}

impl Default for SliceRenderOptions {
    fn default() -> Self {
        Self {
            field: default_field(),
            axis: SliceAxis::Y,
            coord: None,
            width: default_slice_width(),
            height: None,
            cmap: ColorMap::Auto,
            vmin: None,
            vmax: None,
            show_free_surface: true,
            show_solid: true,
            colorbar: true,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct SliceRenderSummary {
    pub field: String,
    pub axis: SliceAxis,
    pub coord: f64,
    pub width: u32,
    pub height: u32,
    pub min_val: f32,
    pub max_val: f32,
    pub cmap: ColorMap,
    pub output_path: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct WaveRenderOptions {
    #[serde(default = "default_slice_width")]
    pub width: u32,
    pub height: Option<u32>,
    #[serde(default = "default_rdbu")]
    pub cmap: ColorMap,
    /// Symmetric color scale limit `+-vmax` [m] (defaults to `max_abs_eta`).
    pub vmax: Option<f32>,
    #[serde(default = "default_true")]
    pub colorbar: bool,
    /// If `wave.sym_y` is true, mirror across `y = 0` to display both port and starboard wakes.
    #[serde(default = "default_true")]
    pub mirror_y: bool,
}

fn default_rdbu() -> ColorMap {
    ColorMap::RdBu
}

impl Default for WaveRenderOptions {
    fn default() -> Self {
        Self {
            width: default_slice_width(),
            height: None,
            cmap: ColorMap::RdBu,
            vmax: None,
            colorbar: true,
            mirror_y: true,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct WaveRenderSummary {
    pub nx: usize,
    pub ny: usize,
    pub width: u32,
    pub height: u32,
    pub min_eta_m: f32,
    pub max_eta_m: f32,
    pub max_abs_eta_m: f32,
    pub output_path: String,
}

/// Renders an orthogonal 2D slice of a 3D [`VolumeFieldArtifact`] into an in-memory 8-bit sRGB
/// buffer `(width, height, rgb, summary)` without touching disk.
pub fn render_volume_slice_rgb(
    vf: &VolumeFieldArtifact,
    opts: &SliceRenderOptions,
) -> Result<(u32, u32, Vec<u8>, SliceRenderSummary), String> {
    vf.validate()?;
    if opts.height == Some(0) {
        return Err("slice render `height` must be > 0".to_string());
    }
    if let Some(c) = opts.coord
        && !c.is_finite()
    {
        return Err(format!("slice `coord` must be finite (got {c})"));
    }
    if let Some(v) = opts.vmin
        && !v.is_finite()
    {
        return Err(format!("slice `vmin` must be finite (got {v})"));
    }
    if let Some(v) = opts.vmax
        && !v.is_finite()
    {
        return Err(format!("slice `vmax` must be finite (got {v})"));
    }
    let data = vf.scalars.get(&opts.field).ok_or_else(|| {
        let avail: Vec<&str> = vf.scalars.keys().map(String::as_str).collect();
        format!(
            "scalar field `{}` not found in `{}` (available: {})",
            opts.field,
            vf.name,
            avail.join(", ")
        )
    })?;
    let alpha_data = vf.scalars.get("alpha");
    let phi_data = vf.scalars.get("phi");
    let bc_data = vf.scalars.get("bc");

    let (u_coords, v_coords, s_coords) = match opts.axis {
        SliceAxis::X => (&vf.ys, &vf.zs, &vf.xs),
        SliceAxis::Y => (&vf.xs, &vf.zs, &vf.ys),
        SliceAxis::Z => (&vf.xs, &vf.ys, &vf.zs),
    };
    let s_lo = s_coords[0];
    let s_hi = *s_coords.last().unwrap();
    let coord = opts.coord.unwrap_or(0.5 * (s_lo + s_hi)).clamp(s_lo, s_hi);
    let (s0, s1, st) = locate_1d(s_coords, coord);

    let u_lo = u_coords[0];
    let u_hi = *u_coords.last().unwrap();
    let v_lo = v_coords[0];
    let v_hi = *v_coords.last().unwrap();
    let u_span = (u_hi - u_lo).abs().max(1.0e-6);
    let v_span = (v_hi - v_lo).abs().max(1.0e-6);

    let cbar_w: u32 = if opts.colorbar { 36 } else { 0 };
    let pad: u32 = 8;
    let total_w = opts.width.max(128);
    let plot_w = total_w.saturating_sub(cbar_w + 2 * pad).max(64);
    let plot_h = opts.height.unwrap_or_else(|| {
        let raw = ((plot_w as f64) * (v_span / u_span)).round() as u32;
        raw.clamp(160, 1440)
    });
    let total_h = plot_h + 2 * pad;

    let sample_scalar = |arr: &[f32], u: f64, v: f64| -> f32 {
        let (u0, u1, ut) = locate_1d(u_coords, u);
        let (v0, v1, vt) = locate_1d(v_coords, v);
        let at = |iu: usize, iv: usize, is: usize| -> f32 {
            let (ix, iy, iz) = match opts.axis {
                SliceAxis::X => (is, iu, iv),
                SliceAxis::Y => (iu, is, iv),
                SliceAxis::Z => (iu, iv, is),
            };
            arr[vf.idx(ix, iy, iz)]
        };
        let bilerp_s = |is: usize| -> f32 {
            let c00 = at(u0, v0, is);
            let c10 = at(u1, v0, is);
            let c01 = at(u0, v1, is);
            let c11 = at(u1, v1, is);
            let a = c00 + (c10 - c00) * ut;
            let b = c01 + (c11 - c01) * ut;
            a + (b - a) * vt
        };
        let f0 = bilerp_s(s0);
        let f1 = bilerp_s(s1);
        f0 + (f1 - f0) * st
    };

    let sample_nearest = |arr: &[f32], u: f64, v: f64| -> f32 {
        let (u0, u1, ut) = locate_1d(u_coords, u);
        let (v0, v1, vt) = locate_1d(v_coords, v);
        let iu = if ut >= 0.5 { u1 } else { u0 };
        let iv = if vt >= 0.5 { v1 } else { v0 };
        let is = if st >= 0.5 { s1 } else { s0 };
        let (ix, iy, iz) = match opts.axis {
            SliceAxis::X => (is, iu, iv),
            SliceAxis::Y => (iu, is, iv),
            SliceAxis::Z => (iu, iv, is),
        };
        arr[vf.idx(ix, iy, iz)]
    };

    let n_plot = (plot_w as usize) * (plot_h as usize);
    let mut grid_val = vec![0.0_f32; n_plot];
    let mut grid_alpha = if opts.show_free_surface && alpha_data.is_some() {
        vec![0.0_f32; n_plot]
    } else {
        Vec::new()
    };
    let mut grid_solid = vec![false; n_plot];

    let mut min_val = f32::INFINITY;
    let mut max_val = f32::NEG_INFINITY;
    for py in 0..plot_h as usize {
        // Vertical coordinate increases upward (py = 0 is top -> v_hi).
        let fv = 1.0 - (py as f64 + 0.5) / (plot_h as f64);
        let v = v_lo + fv * (v_hi - v_lo);
        for px in 0..plot_w as usize {
            let fu = (px as f64 + 0.5) / (plot_w as f64);
            let u = u_lo + fu * (u_hi - u_lo);
            let idx = py * (plot_w as usize) + px;

            let mut is_solid = false;
            if opts.show_solid {
                if let Some(phi) = phi_data {
                    if sample_scalar(phi, u, v) < 0.0 {
                        is_solid = true;
                    }
                } else if let Some(bc) = bc_data {
                    // Block-mask solver (e.g. MARIN dam break): nearest-cell wall/box check (`bc in (-1.75, -0.5)`).
                    let b = sample_nearest(bc, u, v);
                    if b < -0.5 && b > -1.75 {
                        is_solid = true;
                    }
                }
            }
            grid_solid[idx] = is_solid;

            let val = sample_scalar(data, u, v);
            grid_val[idx] = val;
            if !is_solid && val.is_finite() {
                min_val = min_val.min(val);
                max_val = max_val.max(val);
            }
            if let Some(a_arr) = alpha_data
                && !grid_alpha.is_empty()
            {
                grid_alpha[idx] = sample_scalar(a_arr, u, v);
            }
        }
    }
    if !min_val.is_finite() {
        min_val = 0.0;
        max_val = 1.0;
    }

    let cmap = resolve_cmap(opts.cmap, &opts.field);
    let (vmin, vmax) = match (opts.vmin, opts.vmax) {
        (Some(lo), Some(hi)) => (lo, hi),
        (lo_opt, hi_opt) => match cmap {
            ColorMap::Water => (lo_opt.unwrap_or(0.0), hi_opt.unwrap_or(1.0)),
            ColorMap::RdBu => {
                let lim = min_val.abs().max(max_val.abs()).max(1.0e-6);
                (lo_opt.unwrap_or(-lim), hi_opt.unwrap_or(lim))
            }
            _ => (
                lo_opt.unwrap_or(min_val),
                hi_opt.unwrap_or_else(|| {
                    if (max_val - min_val).abs() < 1.0e-9 {
                        min_val + 1.0
                    } else {
                        max_val
                    }
                }),
            ),
        },
    };
    let inv_span = 1.0 / (vmax - vmin).abs().max(1.0e-12);

    // Background canvas (#0f172a dark slate frame)
    let mut rgb = vec![15u8; (total_w as usize) * (total_h as usize) * 3];
    for p in rgb.chunks_exact_mut(3) {
        p[0] = 15;
        p[1] = 23;
        p[2] = 42;
    }

    let set_px = |buf: &mut [u8], x: u32, y: u32, col: [u8; 3]| {
        if x < total_w && y < total_h {
            let off = ((y as usize) * (total_w as usize) + (x as usize)) * 3;
            buf[off] = col[0];
            buf[off + 1] = col[1];
            buf[off + 2] = col[2];
        }
    };

    for py in 0..plot_h as usize {
        for px in 0..plot_w as usize {
            let idx = py * (plot_w as usize) + px;
            let col = if grid_solid[idx] {
                // Dark solid body with subtle edge highlight
                let is_edge = (px > 0 && !grid_solid[idx - 1])
                    || (px + 1 < plot_w as usize && !grid_solid[idx + 1])
                    || (py > 0 && !grid_solid[idx - plot_w as usize])
                    || (py + 1 < plot_h as usize && !grid_solid[idx + plot_w as usize]);
                if is_edge { [203, 213, 225] } else { [30, 41, 59] }
            } else {
                let t = ((grid_val[idx] - vmin) * inv_span).clamp(0.0, 1.0);
                let mut c = eval_colormap(cmap, t);
                // Crisp alpha = 0.5 free-surface contour overlay
                if !grid_alpha.is_empty() {
                    let a0 = grid_alpha[idx] >= 0.5;
                    let crosses = (px + 1 < plot_w as usize
                        && !grid_solid[idx + 1]
                        && (grid_alpha[idx + 1] >= 0.5) != a0)
                        || (py + 1 < plot_h as usize
                            && !grid_solid[idx + plot_w as usize]
                            && (grid_alpha[idx + plot_w as usize] >= 0.5) != a0);
                    if crosses {
                        c = [248, 250, 252];
                    }
                }
                c
            };
            set_px(&mut rgb, pad + px as u32, pad + py as u32, col);
        }
    }

    if opts.colorbar {
        draw_colorbar(&mut rgb, total_w, total_h, pad + plot_w + 10, pad, 16, plot_h, cmap);
    }

    let summary = SliceRenderSummary {
        field: opts.field.clone(),
        axis: opts.axis,
        coord,
        width: total_w,
        height: total_h,
        min_val,
        max_val,
        cmap,
        output_path: String::new(),
    };
    Ok((total_w, total_h, rgb, summary))
}

/// Renders an orthogonal 2D slice of a 3D [`VolumeFieldArtifact`] directly to an RGB PNG file.
pub fn render_volume_slice_png(
    vf: &VolumeFieldArtifact,
    opts: &SliceRenderOptions,
    out_png: &Path,
) -> Result<SliceRenderSummary, String> {
    let (w, h, rgb, mut summary) = render_volume_slice_rgb(vf, opts)?;
    write_rgb_png(out_png, w, h, &rgb)?;
    summary.output_path = out_png.display().to_string();
    Ok(summary)
}

/// Renders a top-down 2D heatmap of a [`WaveFieldArtifact`] (`eta(x, y)` in meters) into an
/// in-memory row-major 8-bit sRGB buffer `(width, height, rgb, summary)`.
pub fn render_wave_field_rgb(
    wave: &WaveFieldArtifact,
    opts: &WaveRenderOptions,
) -> Result<(u32, u32, Vec<u8>, WaveRenderSummary), String> {
    wave.validate()?;
    if opts.height == Some(0) {
        return Err("wave render `height` must be > 0".to_string());
    }
    if let Some(v) = opts.vmax
        && (!v.is_finite() || v <= 0.0)
    {
        return Err(format!("wave render `vmax` must be finite and > 0 (got {v})"));
    }
    let (min_eta, max_eta, max_abs_eta) = wave.min_max();

    let x_lo = wave.origin[0];
    let x_hi = wave.origin[0] + (wave.nx.saturating_sub(1) as f64) * wave.spacing[0];
    let mirror = opts.mirror_y && wave.sym_y;
    let y0 = wave.origin[1];
    let y_extent = (wave.ny.saturating_sub(1) as f64) * wave.spacing[1];
    let y_lo = if mirror { y0 - y_extent } else { y0 };
    let y_hi = y0 + y_extent;

    let x_span = (x_hi - x_lo).abs().max(1.0e-6);
    let y_span = (y_hi - y_lo).abs().max(1.0e-6);

    let cbar_w: u32 = if opts.colorbar { 36 } else { 0 };
    let pad: u32 = 8;
    let total_w = opts.width.max(128);
    let plot_w = total_w.saturating_sub(cbar_w + 2 * pad).max(64);
    let plot_h = opts.height.unwrap_or_else(|| {
        let raw = ((plot_w as f64) * (y_span / x_span)).round() as u32;
        raw.clamp(160, 1440)
    });
    let total_h = plot_h + 2 * pad;

    let cmap = resolve_cmap(opts.cmap, "eta");
    let lim = opts.vmax.unwrap_or_else(|| max_abs_eta.max(1.0e-6));
    let (vmin, vmax) = if cmap == ColorMap::RdBu {
        (-lim, lim)
    } else if let Some(hi) = opts.vmax {
        (min_eta.min(hi - 1.0e-6), hi)
    } else {
        (min_eta, max_eta.max(min_eta + 1.0e-6))
    };
    let inv_span = 1.0 / (vmax - vmin).abs().max(1.0e-12);

    let mut rgb = vec![15u8; (total_w as usize) * (total_h as usize) * 3];
    for p in rgb.chunks_exact_mut(3) {
        p[0] = 15;
        p[1] = 23;
        p[2] = 42;
    }

    let sample_eta = |x: f64, y: f64| -> f32 {
        let y_q = if mirror { y0 + (y - y0).abs() } else { y };
        let fx = ((x - wave.origin[0]) / wave.spacing[0].max(1.0e-12))
            .clamp(0.0, (wave.nx.saturating_sub(1)) as f64);
        let fy = ((y_q - wave.origin[1]) / wave.spacing[1].max(1.0e-12))
            .clamp(0.0, (wave.ny.saturating_sub(1)) as f64);
        let ix0 = (fx.floor() as usize).min(wave.nx.saturating_sub(1));
        let iy0 = (fy.floor() as usize).min(wave.ny.saturating_sub(1));
        let ix1 = (ix0 + 1).min(wave.nx.saturating_sub(1));
        let iy1 = (iy0 + 1).min(wave.ny.saturating_sub(1));
        let tx = (fx - ix0 as f64) as f32;
        let ty = (fy - iy0 as f64) as f32;
        let c00 = wave.eta[ix0 * wave.ny + iy0];
        let c10 = wave.eta[ix1 * wave.ny + iy0];
        let c01 = wave.eta[ix0 * wave.ny + iy1];
        let c11 = wave.eta[ix1 * wave.ny + iy1];
        let a = c00 + (c10 - c00) * tx;
        let b = c01 + (c11 - c01) * tx;
        a + (b - a) * ty
    };

    for py in 0..plot_h as usize {
        let fy = 1.0 - (py as f64 + 0.5) / (plot_h as f64);
        let y = y_lo + fy * (y_hi - y_lo);
        for px in 0..plot_w as usize {
            let fx = (px as f64 + 0.5) / (plot_w as f64);
            let x = x_lo + fx * (x_hi - x_lo);
            let val = sample_eta(x, y);
            let t = ((val - vmin) * inv_span).clamp(0.0, 1.0);
            let col = eval_colormap(cmap, t);
            let off = (((pad + py as u32) as usize) * (total_w as usize) + (pad + px as u32) as usize)
                * 3;
            rgb[off] = col[0];
            rgb[off + 1] = col[1];
            rgb[off + 2] = col[2];
        }
    }

    if opts.colorbar {
        draw_colorbar(&mut rgb, total_w, total_h, pad + plot_w + 10, pad, 16, plot_h, cmap);
    }

    let summary = WaveRenderSummary {
        nx: wave.nx,
        ny: wave.ny,
        width: total_w,
        height: total_h,
        min_eta_m: min_eta,
        max_eta_m: max_eta,
        max_abs_eta_m: max_abs_eta,
        output_path: String::new(),
    };
    Ok((total_w, total_h, rgb, summary))
}

/// Renders a top-down 2D heatmap PNG of a [`WaveFieldArtifact`] (`eta(x, y)` in meters).
pub fn render_wave_field_png(
    wave: &WaveFieldArtifact,
    opts: &WaveRenderOptions,
    out_png: &Path,
) -> Result<WaveRenderSummary, String> {
    let (total_w, total_h, rgb, mut summary) = render_wave_field_rgb(wave, opts)?;
    write_rgb_png(out_png, total_w, total_h, &rgb)?;
    summary.output_path = out_png.display().to_string();
    Ok(summary)
}

fn draw_colorbar(
    rgb: &mut [u8],
    img_w: u32,
    img_h: u32,
    x0: u32,
    y0: u32,
    bar_w: u32,
    bar_h: u32,
    cmap: ColorMap,
) {
    for dy in 0..bar_h {
        let t = 1.0 - (dy as f32) / (bar_h.saturating_sub(1).max(1) as f32);
        let col = eval_colormap(cmap, t);
        let y = y0 + dy;
        if y >= img_h {
            continue;
        }
        for dx in 0..bar_w {
            let x = x0 + dx;
            if x >= img_w {
                continue;
            }
            let off = ((y as usize) * (img_w as usize) + (x as usize)) * 3;
            rgb[off] = col[0];
            rgb[off + 1] = col[1];
            rgb[off + 2] = col[2];
        }
    }
}

fn locate_1d(coords: &[f64], x: f64) -> (usize, usize, f32) {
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

fn resolve_cmap(cmap: ColorMap, field: &str) -> ColorMap {
    if cmap != ColorMap::Auto {
        return cmap;
    }
    match field {
        "alpha" | "alpha_v" => ColorMap::Water,
        "p_rgh" | "phi" | "eta" => ColorMap::RdBu,
        "vorticity_mag" => ColorMap::Turbo,
        _ => ColorMap::Viridis,
    }
}

fn eval_colormap(cmap: ColorMap, t: f32) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    let stops: &[[f32; 3]] = match cmap {
        ColorMap::Water => &[
            [237.0, 243.0, 248.0],
            [186.0, 220.0, 242.0],
            [74.0, 152.0, 208.0],
            [17.0, 99.0, 166.0],
            [9.0, 62.0, 114.0],
        ],
        ColorMap::RdBu => &[
            [18.0, 58.0, 138.0],
            [68.0, 138.0, 206.0],
            [246.0, 248.0, 250.0],
            [228.0, 108.0, 74.0],
            [158.0, 18.0, 38.0],
        ],
        ColorMap::Turbo => &[
            [48.0, 18.0, 59.0],
            [62.0, 110.0, 222.0],
            [40.0, 198.0, 166.0],
            [186.0, 224.0, 52.0],
            [250.0, 138.0, 32.0],
            [178.0, 24.0, 18.0],
        ],
        ColorMap::Viridis | ColorMap::Auto => &[
            [68.0, 1.0, 84.0],
            [59.0, 82.0, 139.0],
            [33.0, 145.0, 140.0],
            [94.0, 201.0, 98.0],
            [253.0, 231.0, 37.0],
        ],
    };
    let scaled = t * ((stops.len() - 1) as f32);
    let i0 = (scaled.floor() as usize).min(stops.len() - 2);
    let f = scaled - (i0 as f32);
    let a = stops[i0];
    let b = stops[i0 + 1];
    [
        (a[0] + (b[0] - a[0]) * f + 0.5).clamp(0.0, 255.0) as u8,
        (a[1] + (b[1] - a[1]) * f + 0.5).clamp(0.0, 255.0) as u8,
        (a[2] + (b[2] - a[2]) * f + 0.5).clamp(0.0, 255.0) as u8,
    ]
}
