//! Headless 3D two-level `SDFBrick` + `WaveFieldArtifact` raymarcher wrapping
//! `lam_sdf_brick/sdf_raymarch.lay` (`render_two_level_sdf`) on Metal GPU and C99 CPU.

use std::fmt;
use std::path::Path;
use std::str::FromStr;

use lam_artifacts::{SdfBrickArtifact, SdfBrickMeta, WaveFieldArtifact, write_rgb_png};
use lam_gen_sdf_raymarch as rm;
use lam_rt::{Buffer, LamBool, Runtime};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
pub enum SdfRenderMode {
    /// Ivory/navy hull with red waterline, studio or ocean-sun lighting (`mode = 0`).
    #[default]
    Shaded,
    /// Discretized cut-cell voxel view at `dx_cutcell` (`mode = 1`).
    CutCell,
    /// Half-space cutaway plane revealing signed-distance contour rings (`mode = 2`).
    Cutaway,
    /// Glossy zebra fairness reflection stripes (`mode = 3`).
    Zebra,
    /// Two-level sparse-fine vs coarse brick coverage diagnostics (`mode = 4`).
    Diag,
    /// `@grad` shape-sensitivity adjoint heatmap (`mode = 5`).
    Adjoint,
}

impl SdfRenderMode {
    pub fn as_i32(self) -> i32 {
        match self {
            Self::Shaded => 0,
            Self::CutCell => 1,
            Self::Cutaway => 2,
            Self::Zebra => 3,
            Self::Diag => 4,
            Self::Adjoint => 5,
        }
    }
}

impl fmt::Display for SdfRenderMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            Self::Shaded => "shaded",
            Self::CutCell => "cutcell",
            Self::Cutaway => "cutaway",
            Self::Zebra => "zebra",
            Self::Diag => "diag",
            Self::Adjoint => "adjoint",
        };
        f.write_str(s)
    }
}

impl FromStr for SdfRenderMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "0" | "shaded" => Ok(Self::Shaded),
            "1" | "cutcell" | "cut-cell" => Ok(Self::CutCell),
            "2" | "cutaway" => Ok(Self::Cutaway),
            "3" | "zebra" => Ok(Self::Zebra),
            "4" | "diag" | "brick-diag" => Ok(Self::Diag),
            "5" | "adjoint" | "grad" => Ok(Self::Adjoint),
            other => Err(format!(
                "unknown render mode `{other}` (expected shaded|cutcell|cutaway|zebra|diag|adjoint)"
            )),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct SdfRenderOptions {
    #[serde(default = "default_width")]
    pub width: u32,
    #[serde(default = "default_height")]
    pub height: u32,
    #[serde(default)]
    pub mode: SdfRenderMode,
    /// Camera orbit azimuth in degrees (`0 = +x bow`, `-130 = 3/4 bow-port`, `180 = stern`).
    #[serde(default = "default_azimuth")]
    pub azimuth_deg: f64,
    /// Camera elevation above the horizon in degrees.
    #[serde(default = "default_elevation")]
    pub elevation_deg: f64,
    /// Camera distance as a multiple of the hull bounding-box scale.
    #[serde(default = "default_distance_scale")]
    pub distance_scale: f64,
    #[serde(default = "default_tan_half_fov")]
    pub tan_half_fov: f64,
    #[serde(default)]
    pub cg: [f64; 3],
    #[serde(default)]
    pub pivot: [f64; 3],
    #[serde(default = "default_quat")]
    pub quat: [f64; 4],
    #[serde(default)]
    pub demihull_offset: f64,
    #[serde(default = "default_true")]
    pub show_water: bool,
    #[serde(default)]
    pub show_lines: bool,
    pub line_spacing: Option<f64>,
    #[serde(default)]
    pub show_floor: bool,
    pub dx_cutcell: Option<f64>,
    #[serde(default = "default_slice_normal")]
    pub slice_normal: [f64; 3],
    pub slice_offset: Option<f64>,
    /// Visual amplification multiplier for dynamic wave elevation `eta(x, y)` (default `1.0`).
    #[serde(default = "default_one")]
    pub wave_amp_scale: f64,
    /// Optional fixed reference `maxAmp` floor [m] to prevent wave foam/SSS shading pumping across video frames.
    #[serde(default)]
    pub wave_max_amp_ref: Option<f64>,
    #[serde(default = "default_one")]
    pub adj_scale: f64,
    /// Supersampling factor (`1` = fast single-pass, `2` = 2x2 anti-aliased).
    #[serde(default = "default_ssaa")]
    pub ssaa: u32,
    /// When true, anchor camera `eye`/`lookAt`/`sceneScale` to the rest pose (`cg=0, quat=I`)
    /// so animated heave/pitch/roll motion is visibly apparent against the waves.
    #[serde(default)]
    pub lock_camera_to_rest_pose: bool,
}

fn default_width() -> u32 {
    800
}
fn default_height() -> u32 {
    480
}
fn default_azimuth() -> f64 {
    -130.0
}
fn default_elevation() -> f64 {
    22.0
}
fn default_distance_scale() -> f64 {
    1.85
}
fn default_tan_half_fov() -> f64 {
    0.42
}
fn default_quat() -> [f64; 4] {
    [1.0, 0.0, 0.0, 0.0]
}
fn default_true() -> bool {
    true
}
fn default_slice_normal() -> [f64; 3] {
    [0.0, 1.0, 0.0]
}
fn default_one() -> f64 {
    1.0
}
fn default_ssaa() -> u32 {
    1
}

impl Default for SdfRenderOptions {
    fn default() -> Self {
        Self {
            width: default_width(),
            height: default_height(),
            mode: SdfRenderMode::Shaded,
            azimuth_deg: default_azimuth(),
            elevation_deg: default_elevation(),
            distance_scale: default_distance_scale(),
            tan_half_fov: default_tan_half_fov(),
            cg: [0.0; 3],
            pivot: [0.0; 3],
            quat: default_quat(),
            demihull_offset: 0.0,
            show_water: true,
            show_lines: false,
            line_spacing: None,
            show_floor: false,
            dx_cutcell: None,
            slice_normal: default_slice_normal(),
            slice_offset: None,
            wave_amp_scale: 1.0,
            wave_max_amp_ref: None,
            adj_scale: 1.0,
            ssaa: 1,
            lock_camera_to_rest_pose: false,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct SdfRenderSummary {
    pub backend: String,
    pub device_name: String,
    pub width: u32,
    pub height: u32,
    pub mode: SdfRenderMode,
    pub has_wave: bool,
    pub ssaa: u32,
    pub output_path: String,
}

/// Stateful GPU/CPU raymarching session that uploads an [`SdfBrickArtifact`] (and optional
/// adjoint buffers) once and caches the active [`WaveFieldArtifact`] GPU buffer across frames,
/// avoiding redundant host-to-device uploads during interactive camera orbiting or live streaming.
pub struct SdfRenderSession {
    meta: SdfBrickMeta,
    has_fine_pool: bool,
    pool_buf: Buffer<f32>,
    slots_buf: Buffer<i32>,
    coarse_buf: Buffer<f32>,
    d_pool_buf: Buffer<f32>,
    d_coarse_buf: Buffer<f32>,
    wave_buf: Buffer<f32>,
    wave_state: Option<CachedWaveState>,
}

struct CachedWaveState {
    nx: i32,
    ny: i32,
    origin: [f32; 2],
    spacing: [f32; 2],
    max_abs_eta: f32,
    sym_y: bool,
}

impl SdfRenderSession {
    /// Uploads a validated two-level `SDFBrick` (and optional adjoint sensitivity buffers) onto
    /// the renderer's active device (Metal GPU or C99 CPU).
    pub fn new(
        renderer: &SdfRaymarchRenderer,
        brick: &SdfBrickArtifact,
        adjoint: Option<(&[f32], &[f32])>,
    ) -> Result<Self, String> {
        brick.validate()?;
        let rt = renderer.runtime();
        let has_fine_pool = !brick.pool.is_empty();
        let pool_slice = if has_fine_pool {
            brick.pool.as_slice()
        } else {
            &[0.0f32; 1][..]
        };
        let slots_slice = if brick.slots.is_empty() {
            &[-1i32; 1][..]
        } else {
            brick.slots.as_slice()
        };
        let pool_buf = rt.buffer_from_slice(pool_slice).map_err(|e| e.to_string())?;
        let slots_buf = rt.buffer_from_slice(slots_slice).map_err(|e| e.to_string())?;
        let coarse_buf = rt.buffer_from_slice(&brick.coarse).map_err(|e| e.to_string())?;

        let (d_pool_slice, d_coarse_slice) = match adjoint {
            Some((dp, dc)) if !dc.is_empty() => {
                if dc.len() != coarse_buf.len() {
                    return Err(format!(
                        "adjoint d_coarse length {} does not match brick coarse length {}",
                        dc.len(),
                        coarse_buf.len()
                    ));
                }
                if has_fine_pool {
                    if dp.len() != pool_buf.len() {
                        return Err(format!(
                            "adjoint d_pool length {} does not match brick pool length {}",
                            dp.len(),
                            pool_buf.len()
                        ));
                    }
                    (dp, dc)
                } else if dp.is_empty() || dp.len() == 1 {
                    (if dp.is_empty() { &[0.0f32; 1][..] } else { dp }, dc)
                } else {
                    return Err(format!(
                        "adjoint d_pool length {} is invalid for coarse-only brick",
                        dp.len()
                    ));
                }
            }
            _ => (&[0.0f32; 1][..], &[0.0f32; 1][..]),
        };
        let d_pool_buf = rt.buffer_from_slice(d_pool_slice).map_err(|e| e.to_string())?;
        let d_coarse_buf = rt.buffer_from_slice(d_coarse_slice).map_err(|e| e.to_string())?;
        let wave_buf = rt.alloc_zeroed::<f32>(1).map_err(|e| e.to_string())?;

        Ok(Self {
            meta: brick.meta.clone(),
            has_fine_pool,
            pool_buf,
            slots_buf,
            coarse_buf,
            d_pool_buf,
            d_coarse_buf,
            wave_buf,
            wave_state: None,
        })
    }

    pub fn brick_meta(&self) -> &SdfBrickMeta {
        &self.meta
    }

    pub fn has_wave(&self) -> bool {
        self.wave_state.is_some()
    }

    /// Returns `true` iff `(d_pool_len, d_coarse_len)` matches this session's brick buffer sizes.
    pub fn adjoint_matches(&self, d_pool_len: usize, d_coarse_len: usize) -> bool {
        if d_coarse_len != self.coarse_buf.len() {
            return false;
        }
        if self.has_fine_pool {
            d_pool_len == self.pool_buf.len()
        } else {
            d_pool_len == 0 || d_pool_len == 1
        }
    }

    /// Updates (or clears) the `@grad` adjoint sensitivity buffers (`d_pool`, `d_coarse`) on the
    /// cached device session without re-uploading the SDF brick. Validates exact buffer lengths
    /// against this brick so mismatched buffers cannot silently corrupt raymarch gradients.
    pub fn set_adjoint(
        &mut self,
        renderer: &SdfRaymarchRenderer,
        adjoint: Option<(&[f32], &[f32])>,
    ) -> Result<(), String> {
        let rt = renderer.runtime();
        let (dp, dc) = match adjoint {
            Some((p, c)) if !c.is_empty() => {
                if !self.adjoint_matches(p.len(), c.len()) {
                    return Err(format!(
                        "adjoint buffer lengths (d_pool={}, d_coarse={}) do not match brick (pool={}, coarse={}, has_fine_pool={})",
                        p.len(),
                        c.len(),
                        self.pool_buf.len(),
                        self.coarse_buf.len(),
                        self.has_fine_pool
                    ));
                }
                let p_eff = if self.has_fine_pool {
                    p
                } else if p.is_empty() {
                    &[0.0f32; 1][..]
                } else {
                    p
                };
                (p_eff, c)
            }
            _ => (&[0.0f32; 1][..], &[0.0f32; 1][..]),
        };
        self.d_pool_buf = rt.buffer_from_slice(dp).map_err(|e| e.to_string())?;
        self.d_coarse_buf = rt.buffer_from_slice(dc).map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Uploads (or clears) the dynamic wave elevation field `eta(x, y)` on the device.
    pub fn set_wave(
        &mut self,
        renderer: &SdfRaymarchRenderer,
        wave: Option<&WaveFieldArtifact>,
    ) -> Result<(), String> {
        let rt = renderer.runtime();
        match wave {
            Some(w) => {
                w.validate()?;
                self.wave_buf = rt.buffer_from_slice(&w.eta).map_err(|e| e.to_string())?;
                self.wave_state = Some(CachedWaveState {
                    nx: w.nx as i32,
                    ny: w.ny as i32,
                    origin: [w.origin[0] as f32, w.origin[1] as f32],
                    spacing: [w.spacing[0] as f32, w.spacing[1] as f32],
                    max_abs_eta: w.max_abs_eta(),
                    sym_y: w.sym_y,
                });
            }
            None => {
                if self.wave_state.is_some() {
                    self.wave_buf = rt.alloc_zeroed::<f32>(1).map_err(|e| e.to_string())?;
                    self.wave_state = None;
                }
            }
        }
        Ok(())
    }

    /// Renders the cached SDF brick + active wave field into tightly packed row-major 8-bit sRGB bytes.
    pub fn render_rgb(
        &self,
        renderer: &SdfRaymarchRenderer,
        opts: &SdfRenderOptions,
    ) -> Result<Vec<u8>, String> {
        if opts.width == 0 || opts.height == 0 {
            return Err(format!(
                "render dimensions must be > 0 (got {}x{})",
                opts.width, opts.height
            ));
        }

        let m = &self.meta;
        let wcfg = match &self.wave_state {
            Some(ws) => {
                let ref_amp = opts
                    .wave_max_amp_ref
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .unwrap_or(0.0) as f32;
                rm::WaveFieldCfg {
                    nx: ws.nx,
                    ny: ws.ny,
                    originX: ws.origin[0],
                    originY: ws.origin[1],
                    dx: ws.spacing[0],
                    dy: ws.spacing[1],
                    maxAmp: ws.max_abs_eta.max(ref_amp).max(1.0e-5),
                    ampScale: opts.wave_amp_scale as f32,
                    symY: LamBool::from(ws.sym_y),
                    active: LamBool::from(true),
                }
            }
            None => rm::WaveFieldCfg {
                nx: 1,
                ny: 1,
                originX: 0.0,
                originY: 0.0,
                dx: 1.0,
                dy: 1.0,
                maxAmp: 0.0,
                ampScale: 1.0,
                symY: LamBool::from(false),
                active: LamBool::from(false),
            },
        };

        let qn = (opts.quat[0] * opts.quat[0]
            + opts.quat[1] * opts.quat[1]
            + opts.quat[2] * opts.quat[2]
            + opts.quat[3] * opts.quat[3])
            .sqrt();
        let q = if qn > 1.0e-12 {
            [
                opts.quat[0] / qn,
                opts.quat[1] / qn,
                opts.quat[2] / qn,
                opts.quat[3] / qn,
            ]
        } else {
            [1.0, 0.0, 0.0, 0.0]
        };

        let mut local_min = m.origin;
        let mut local_max = [
            m.origin[0] + (m.dims[0].saturating_sub(1) as f64) * m.spacing[0],
            m.origin[1] + (m.dims[1].saturating_sub(1) as f64) * m.spacing[1],
            m.origin[2] + (m.dims[2].saturating_sub(1) as f64) * m.spacing[2],
        ];
        if (0..=2).contains(&m.sym_axis) {
            let ax = m.sym_axis as usize;
            let half = (local_max[ax] - m.sym_value).abs();
            local_min[ax] = m.sym_value - half;
            local_max[ax] = m.sym_value + half;
        }
        if opts.demihull_offset.abs() > 1.0e-9 {
            let off = opts.demihull_offset.abs();
            local_min[1] -= off;
            local_max[1] += off;
        }

        // Transform all 8 local brick corners by `cg + R(q) * (corner - pivot)` so pitched/rolled
        // poses are never clipped by the world raymarch AABB.
        let mut bmin = [f64::INFINITY; 3];
        let mut bmax = [f64::NEG_INFINITY; 3];
        for sx in 0..2 {
            let cx = if sx == 0 { local_min[0] } else { local_max[0] };
            for sy in 0..2 {
                let cy = if sy == 0 { local_min[1] } else { local_max[1] };
                for sz in 0..2 {
                    let cz = if sz == 0 { local_min[2] } else { local_max[2] };
                    let rel = [cx - opts.pivot[0], cy - opts.pivot[1], cz - opts.pivot[2]];
                    let rot = quat_rotate_vec(q, rel);
                    for ax in 0..3 {
                        let w = opts.cg[ax] + rot[ax];
                        bmin[ax] = bmin[ax].min(w);
                        bmax[ax] = bmax[ax].max(w);
                    }
                }
            }
        }

        let (cam_min, cam_max) = if opts.lock_camera_to_rest_pose {
            (local_min, local_max)
        } else {
            (bmin, bmax)
        };
        let center = [
            0.5 * (cam_min[0] + cam_max[0]),
            0.5 * (cam_min[1] + cam_max[1]),
            0.5 * (cam_min[2] + cam_max[2]),
        ];
        let hull_scale = (cam_max[0] - cam_min[0])
            .max(cam_max[1] - cam_min[1])
            .max(cam_max[2] - cam_min[2])
            .max(1.0e-3);
        let h_ref = m.spacing[0].min(m.spacing[1]).min(m.spacing[2]).max(1.0e-5);
        let fine_band = if m.band > 0.0 { m.band } else { 3.5 * h_ref };

        let az = opts.azimuth_deg.to_radians();
        let el = opts.elevation_deg.to_radians();
        let dist = opts.distance_scale.max(0.35) * hull_scale;
        let eye = [
            center[0] + dist * el.cos() * az.cos(),
            center[1] + dist * el.cos() * az.sin(),
            center[2] + dist * el.sin(),
        ];

        let bdims = rm::SdfTwoLevelDims {
            nx: m.dims[0] as i32,
            ny: m.dims[1] as i32,
            nz: m.dims[2] as i32,
            blockSize: m.block_size as i32,
            bdx: m.block_dims[0] as i32,
            bdy: m.block_dims[1] as i32,
            bdz: m.block_dims[2] as i32,
            cnx: m.coarse.dims[0] as i32,
            cny: m.coarse.dims[1] as i32,
            cnz: m.coarse.dims[2] as i32,
            symAxis: m.sym_axis,
        };
        let bgeom = rm::SdfTwoLevelGeom_lay_F32 {
            fineOrigin: rm::Vec3 {
                x: m.origin[0] as f32,
                y: m.origin[1] as f32,
                z: m.origin[2] as f32,
            },
            fineSpacing: rm::Vec3 {
                x: m.spacing[0] as f32,
                y: m.spacing[1] as f32,
                z: m.spacing[2] as f32,
            },
            coarseOrigin: rm::Vec3 {
                x: m.coarse.origin[0] as f32,
                y: m.coarse.origin[1] as f32,
                z: m.coarse.origin[2] as f32,
            },
            coarseSpacing: rm::Vec3 {
                x: m.coarse.spacing[0] as f32,
                y: m.coarse.spacing[1] as f32,
                z: m.coarse.spacing[2] as f32,
            },
            symValue: m.sym_value as f32,
        };
        let pose = rm::SdfPose_lay_F32 {
            cg: rm::Vec3 {
                x: opts.cg[0] as f32,
                y: opts.cg[1] as f32,
                z: opts.cg[2] as f32,
            },
            pivot: rm::Vec3 {
                x: opts.pivot[0] as f32,
                y: opts.pivot[1] as f32,
                z: opts.pivot[2] as f32,
            },
            quat: rm::Quat2x2 {
                wx: rm::Complex {
                    re: q[0] as f32,
                    im: q[1] as f32,
                },
                yz: rm::Complex {
                    re: q[2] as f32,
                    im: q[3] as f32,
                },
            },
            demihullOffset: opts.demihull_offset as f32,
        };

        let n_pix = (opts.width as usize)
            .checked_mul(opts.height as usize)
            .ok_or_else(|| {
                format!(
                    "render dimensions overflow ({}x{})",
                    opts.width, opts.height
                )
            })?;
        let kdims = rm::RenderTwoLevelSdfDims {
            P: self.pool_buf.len(),
            S: self.slots_buf.len(),
            C: self.coarse_buf.len(),
            DP: self.d_pool_buf.len(),
            DC: self.d_coarse_buf.len(),
            W: self.wave_buf.len(),
            N: n_pix,
        };

        let ssaa = opts.ssaa.clamp(1, 2);
        let jitters: &[(f32, f32)] = if ssaa == 2 {
            &[(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)]
        } else {
            &[(0.5, 0.5)]
        };
        let use_linear = jitters.len() > 1;

        let mut accum = vec![[0.0_f32; 3]; n_pix];
        for &(jx, jy) in jitters {
            let rcfg = rm::SdfRenderCfg {
                width: opts.width as i32,
                height: opts.height as i32,
                mode: opts.mode.as_i32(),
                eye: rm::Vec3 {
                    x: eye[0] as f32,
                    y: eye[1] as f32,
                    z: eye[2] as f32,
                },
                lookAt: rm::Vec3 {
                    x: center[0] as f32,
                    y: center[1] as f32,
                    z: center[2] as f32,
                },
                upHint: rm::Vec3 {
                    x: 0.0,
                    y: 0.0,
                    z: 1.0,
                },
                tanHalfFov: opts.tan_half_fov as f32,
                boxMin: rm::Vec3 {
                    x: bmin[0] as f32,
                    y: bmin[1] as f32,
                    z: bmin[2] as f32,
                },
                boxMax: rm::Vec3 {
                    x: bmax[0] as f32,
                    y: bmax[1] as f32,
                    z: bmax[2] as f32,
                },
                dx: opts.dx_cutcell.unwrap_or(h_ref) as f32,
                epsSdf: (1.7 * h_ref) as f32,
                sliceNormal: rm::Vec3 {
                    x: opts.slice_normal[0] as f32,
                    y: opts.slice_normal[1] as f32,
                    z: opts.slice_normal[2] as f32,
                },
                sliceOffset: opts.slice_offset.unwrap_or(center[1]) as f32,
                sceneScale: hull_scale as f32,
                fineBand: fine_band as f32,
                jitterX: jx,
                jitterY: jy,
                showWater: LamBool::from(opts.show_water),
                showLines: LamBool::from(opts.show_lines),
                lineSpacing: opts
                    .line_spacing
                    .unwrap_or_else(|| (0.2 * hull_scale).max(0.05)) as f32,
                showFloor: LamBool::from(opts.show_floor),
                floorZ: cam_min[2] as f32,
                adjScale: opts.adj_scale as f32,
                outputLinear: LamBool::from(use_linear),
            };

            let out = renderer
                .kernels
                .render_two_level_sdf(
                    kdims,
                    &self.pool_buf,
                    &self.slots_buf,
                    &self.coarse_buf,
                    &self.d_pool_buf,
                    &self.d_coarse_buf,
                    &self.wave_buf,
                    bdims,
                    bgeom,
                    pose,
                    wcfg,
                    rcfg,
                )
                .map_err(|e| e.to_string())?;
            let pixels = out.to_vec();
            for (dst, src) in accum.iter_mut().zip(pixels.iter()) {
                dst[0] += src.x;
                dst[1] += src.y;
                dst[2] += src.z;
            }
        }

        let inv_n = 1.0 / (jitters.len() as f32);
        let mut rgb = Vec::with_capacity(n_pix * 3);
        for c in accum {
            for ch in 0..3 {
                let v = c[ch] * inv_n;
                let srgb = if use_linear {
                    linear_to_display_1(v)
                } else {
                    v.clamp(0.0, 1.0)
                };
                rgb.push((srgb * 255.0 + 0.5).clamp(0.0, 255.0) as u8);
            }
        }
        Ok(rgb)
    }
}

/// GPU/CPU raymarcher backed by `lam_sdf_brick/sdf_raymarch.lay`.
pub struct SdfRaymarchRenderer {
    kernels: rm::SdfRaymarchKernels,
}

impl SdfRaymarchRenderer {
    pub fn new(rt: &Runtime) -> Result<Self, String> {
        let kernels = rm::SdfRaymarchKernels::new(rt).map_err(|e| e.to_string())?;
        Ok(Self { kernels })
    }

    pub fn runtime(&self) -> &Runtime {
        self.kernels.runtime()
    }

    /// Creates a cached [`SdfRenderSession`] keeping the brick (and optional adjoint buffers)
    /// resident on the active device across repeated renders.
    pub fn create_session(
        &self,
        brick: &SdfBrickArtifact,
        adjoint: Option<(&[f32], &[f32])>,
    ) -> Result<SdfRenderSession, String> {
        SdfRenderSession::new(self, brick, adjoint)
    }

    /// Renders a two-level `SDFBrick` (with optional dynamic `WaveFieldArtifact` and optional
    /// `@grad` adjoint sensitivity buffers) into tightly packed row-major 8-bit sRGB bytes.
    pub fn render_rgb(
        &self,
        brick: &SdfBrickArtifact,
        wave: Option<&WaveFieldArtifact>,
        adjoint: Option<(&[f32], &[f32])>,
        opts: &SdfRenderOptions,
    ) -> Result<Vec<u8>, String> {
        let mut session = SdfRenderSession::new(self, brick, adjoint)?;
        session.set_wave(self, wave)?;
        session.render_rgb(self, opts)
    }

    /// Renders a two-level `SDFBrick` (and optional wave field) directly to an RGB PNG file.
    pub fn render_to_png(
        &self,
        brick: &SdfBrickArtifact,
        wave: Option<&WaveFieldArtifact>,
        adjoint: Option<(&[f32], &[f32])>,
        opts: &SdfRenderOptions,
        out_png: &Path,
    ) -> Result<SdfRenderSummary, String> {
        let rgb = self.render_rgb(brick, wave, adjoint, opts)?;
        write_rgb_png(out_png, opts.width, opts.height, &rgb)?;
        let rt = self.runtime();
        Ok(SdfRenderSummary {
            backend: rt.backend().to_string(),
            device_name: rt.device_name().to_string(),
            width: opts.width,
            height: opts.height,
            mode: opts.mode,
            has_wave: wave.is_some(),
            ssaa: opts.ssaa.clamp(1, 2),
            output_path: out_png.display().to_string(),
        })
    }
}

/// Exact match to `linearToDisplay` in `lam_sdf_brick/sdf_raymarch.lam`:
/// Narkowicz ACES Filmic tone mapping (`e = 1.12`) + IEC 61966-2-1 sRGB transfer.
#[inline]
fn linear_to_display_1(c: f32) -> f32 {
    let x = c.max(0.0) * 1.12;
    let tm = ((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)).clamp(0.0, 1.0);
    if tm <= 0.003_130_8 {
        (12.92 * tm).clamp(0.0, 1.0)
    } else {
        (1.055 * tm.powf(1.0 / 2.4) - 0.055).clamp(0.0, 1.0)
    }
}

#[inline]
fn quat_rotate_vec(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let [w, x, y, z] = q;
    let tx = 2.0 * (y * v[2] - z * v[1]);
    let ty = 2.0 * (z * v[0] - x * v[2]);
    let tz = 2.0 * (x * v[1] - y * v[0]);
    [
        v[0] + w * tx + (y * tz - z * ty),
        v[1] + w * ty + (z * tx - x * tz),
        v[2] + w * tz + (x * ty - y * tx),
    ]
}
