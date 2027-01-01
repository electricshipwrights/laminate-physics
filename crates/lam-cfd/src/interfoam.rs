//! Two-phase VOF free-surface & viscous sharp-GCIBM Navier-Stokes (`lam_interfoam/interfoam.lay`),
//! including rectilinear stretched grids and 3D water-tunnel hydrofoil polars.

use std::collections::BTreeMap;
use std::ffi::CStr;

use lam_artifacts::{
    SdfBrickArtifact, SdfBrickMeta, SdfCoarseMeta, TableArtifact, VolumeFieldArtifact,
    WaveFieldArtifact,
};
use lam_rt::{Buffer, LoadedBundle, Runtime};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

unsafe extern "C" {
    fn lam_rust_bundle_interfoam() -> *const lam_rt::ffi::LamRustBundleDesc;
}

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn objc_autoreleasePoolPush() -> *mut std::ffi::c_void;
    fn objc_autoreleasePoolPop(pool: *mut std::ffi::c_void);
}

struct AutoreleasePool {
    #[cfg(target_os = "macos")]
    ptr: *mut std::ffi::c_void,
}

impl AutoreleasePool {
    #[inline]
    fn new() -> Self {
        #[cfg(target_os = "macos")]
        {
            Self {
                ptr: unsafe { objc_autoreleasePoolPush() },
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            Self {}
        }
    }
}

impl Drop for AutoreleasePool {
    #[inline]
    fn drop(&mut self) {
        #[cfg(target_os = "macos")]
        unsafe {
            objc_autoreleasePoolPop(self.ptr);
        }
    }
}

use crate::foil_sdf::{
    SdfFoil3DSpec, SdfPoseSpec, amc_fairing_disk_dcd, amc_zarruk_efd_polar, define_upload_brick,
    far_away_hull_brick, pack_interfoam_foils,
};
use crate::interfoam_gen as ifg;

pub const GRAV: f64 = 9.81;

pub type IfSdfSCell = ifg::Tuple2;
pub type IfSdfCell = ifg::Tuple2_2;
pub type IfDims = ifg::Tuple2_7;
pub type IfCfg = ifg::Tuple2_9;
pub type IfDiag6 = ifg::Tuple2_9;
pub type IfWrench8 = ifg::Tuple2_10;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
pub enum InterfoamTurbulence {
    /// Menter (2003) two-equation `k-omega SST` with Larsen-Fuhrman (2018) wave limiter
    /// and Egorov (2004) free-surface damping (default preferred model per `AGENTS.md`).
    #[default]
    Sst,
    /// Second-order Favre TVD-LW Vreman subgrid-scale LES.
    Les,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
pub enum InterfoamPressureSolver {
    /// Sync-free 5-level Exact-Galerkin Multigrid (`if4_*_prgh_mg`, default).
    #[default]
    Mg5,
    /// 8-level FV-scaled MG-preconditioned Conjugate Gradient (`if4_*_prgh_poisson_pcg`, `tol = 5e-7`).
    MgPcg8,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
pub enum InterfoamVofScheme {
    /// Geometric MYC-PLIC + Strang-symmetric Weymouth-Yue (`if5_sdf_stretched_plic_vof_vel_step`, default).
    #[default]
    MycPlic,
    /// Single-phase velocity projection (`if5_sdf_stretched_vel_correct`, freezes `alpha`).
    SinglePhaseFrozen,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, JsonSchema)]
pub struct InterfoamForceDiag {
    pub water_vol_m3: f64,
    pub kinetic_energy_j: f64,
    pub px_kg_mps: f64,
    pub pz_kg_mps: f64,
    pub fx_n: f64,
    pub fz_n: f64,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, JsonSchema)]
pub struct InterfoamWrenchDiag {
    pub water_vol_m3: f64,
    pub kinetic_energy_j: f64,
    pub fx_n: f64,
    pub fy_n: f64,
    pub fz_n: f64,
    pub mx_nm: f64,
    pub my_nm: f64,
    pub mz_nm: f64,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, JsonSchema)]
pub struct InterfoamCflDiag {
    pub max_courant: f64,
    pub max_u_water_mps: f64,
    pub max_u_air_mps: f64,
    pub vel_clip_hits: usize,
    pub vof_clip_hits: usize,
    pub max_face_courant: f64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
pub enum DambreakPreset {
    /// MARIN SPHERIC Test 2 3D dam-break tank (`3.22 m x 1.00 m x 1.00 m`) with box obstacle (`bc = -1.25`).
    #[default]
    Marin,
    /// 2D free-falling water block (`4 x 1 x 6`, `dx = 0.05 m`, `dt = 0.002 s`) from `interfoam.guide.md`.
    FallingBlock,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct DambreakConfig {
    #[serde(default)]
    pub preset: DambreakPreset,
    #[serde(default = "default_db_dx")]
    pub dx: f64,
    /// Optional explicit timestep [s] (defaults to `0.075 * dx` for `Marin`, `0.002` for `FallingBlock`).
    pub dt: Option<f64>,
    #[serde(default = "default_db_steps")]
    pub steps: usize,
    #[serde(default = "default_diag_stride")]
    pub diag_every: usize,
}

fn default_db_dx() -> f64 {
    0.05
}
fn default_db_steps() -> usize {
    20
}
fn default_diag_stride() -> usize {
    5
}

impl Default for DambreakConfig {
    fn default() -> Self {
        Self {
            preset: DambreakPreset::Marin,
            dx: default_db_dx(),
            dt: None,
            steps: default_db_steps(),
            diag_every: default_diag_stride(),
        }
    }
}

#[derive(Clone, Debug)]
pub enum InterfoamBodyKind {
    Brick(SdfBrickArtifact),
    Craft {
        brick: Option<SdfBrickArtifact>,
        foils: Vec<SdfFoil3DSpec>,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct SdfTowingTankConfig {
    pub dims: [usize; 3],
    pub grid_origin: [f64; 3],
    pub dx: f64,
    pub dt: f64,
    /// Calm-water free-surface elevation `z_ref` [m] (`gz = 9.81 * (z - z_ref)`).
    #[serde(default)]
    pub z_ref: f64,
    #[serde(default = "default_tow_speed")]
    pub u_inf: f64,
    #[serde(default)]
    pub pose: SdfPoseSpec,
    #[serde(default)]
    pub stretched: bool,
    #[serde(default)]
    pub turbulence: InterfoamTurbulence,
    #[serde(default)]
    pub pressure_solver: InterfoamPressureSolver,
    #[serde(default)]
    pub vof_scheme: InterfoamVofScheme,
    #[serde(default = "default_tow_steps")]
    pub steps: usize,
    #[serde(default = "default_diag_stride")]
    pub diag_every: usize,
}

fn default_tow_speed() -> f64 {
    1.25
}
fn default_tow_steps() -> usize {
    20
}

impl SdfTowingTankConfig {
    pub fn auto_for_brick(
        brick: &SdfBrickArtifact,
        dx: f64,
        u_inf: f64,
        stretched: bool,
        steps: usize,
    ) -> Self {
        let [fnx, fny, fnz] = brick.meta.dims;
        let lx = ((fnx.saturating_sub(1)) as f64 * brick.meta.spacing[0]).max(0.5);
        let ly_half = ((fny.saturating_sub(1)) as f64 * brick.meta.spacing[1]).max(0.15);
        let ly = if brick.meta.sym_axis == 1 {
            2.0 * ly_half
        } else {
            ly_half
        };
        let lz = ((fnz.saturating_sub(1)) as f64 * brick.meta.spacing[2]).max(0.2);
        let nx = ((2.8 * lx / dx).ceil() as usize).clamp(24, 160);
        let ny = ((2.4 * ly / dx).ceil() as usize).clamp(12, 96);
        let nz = ((2.8 * lz / dx).ceil() as usize).clamp(16, 96);
        let cx = brick.meta.origin[0] + 0.5 * lx;
        // Snap z_ref = 0 onto an exact cell face roughly 2/3 up the tank height.
        let water_cells = ((0.65 * (nz as f64)).round() as usize).clamp(4, nz.saturating_sub(4));
        let oz = -(water_cells as f64) * dx;
        let dt = (0.25 * dx / u_inf.abs().max(1.0)).min(0.01);
        Self {
            dims: [nx, ny, nz],
            grid_origin: [cx - 1.1 * lx, -0.5 * (ny as f64) * dx, oz],
            dx,
            dt,
            z_ref: 0.0,
            u_inf,
            pose: SdfPoseSpec::default(),
            stretched,
            turbulence: InterfoamTurbulence::Sst,
            pressure_solver: InterfoamPressureSolver::Mg5,
            vof_scheme: InterfoamVofScheme::MycPlic,
            steps,
            diag_every: (steps / 4).max(1),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct InterfoamRolloutSummary {
    pub backend: String,
    pub device_name: String,
    pub dims: [usize; 3],
    pub stretched: bool,
    pub steps: usize,
    pub dt_s: f64,
    pub dx_ref_m: f64,
    pub initial_water_vol_m3: f64,
    pub final_water_vol_m3: f64,
    pub vol_drift_pct: f64,
    pub hydrostatic_fz_n: f64,
    pub final_fx_n: f64,
    pub final_fz_n: f64,
    pub dynamic_lift_n: f64,
    pub final_ke_j: f64,
    pub final_px_kg_mps: f64,
    pub final_pz_kg_mps: f64,
    pub max_courant: f64,
    pub vel_clip_hits: usize,
    pub vof_clip_hits: usize,
}

/// Configuration for 3D submerged water-tunnel viscous hydrofoil polars
/// (e.g. AMC 300 mm tapered NACA 0009 vs Zarruk et al. 2014).
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct HydrofoilPolarConfig {
    /// Built-in foil preset (`amc-naca0009`, `helmbold-ar4`, `helmbold-ar6`) or custom `foil`.
    #[serde(default = "default_amc_preset")]
    pub preset: String,
    pub custom_foil: Option<SdfFoil3DSpec>,
    #[serde(default = "default_amc_re")]
    pub reynolds: f64,
    #[serde(default = "default_amc_alphas")]
    pub alphas_deg: Vec<f64>,
    #[serde(default = "default_true")]
    pub stretched: bool,
    #[serde(default)]
    pub turbulence: InterfoamTurbulence,
    /// Target fine-core cells across mean chord along thickness `z` (`c_mean / dz_fine`).
    /// Production AMC `s90` uses `90.0`; CLI fast preview defaults to `24.0`.
    #[serde(default = "default_c_over_dz")]
    pub cells_per_chord: f64,
    /// Convective root-chord transits (`n_steps = round(transits * c_root / (U * dt))`) when `steps_override` is `None`.
    #[serde(default = "default_transits")]
    pub transits: f64,
    /// Optional explicit step count per angle of attack (overrides `transits`).
    pub steps_override: Option<usize>,
    /// Average each angle across 3 mirror-paired sub-cell vertical offsets `(0, -1/3, +1/3) * dz`.
    #[serde(default)]
    pub three_z_offsets: bool,
}

fn default_amc_preset() -> String {
    "amc-naca0009".to_string()
}
fn default_amc_re() -> f64 {
    1.0e6
}
fn default_amc_alphas() -> Vec<f64> {
    vec![0.0, 2.0, 4.0, 6.0]
}
fn default_c_over_dz() -> f64 {
    24.0
}
fn default_transits() -> f64 {
    5.0
}
fn default_true() -> bool {
    true
}

impl Default for HydrofoilPolarConfig {
    fn default() -> Self {
        Self {
            preset: default_amc_preset(),
            custom_foil: None,
            reynolds: default_amc_re(),
            alphas_deg: default_amc_alphas(),
            stretched: true,
            turbulence: InterfoamTurbulence::Sst,
            cells_per_chord: default_c_over_dz(),
            transits: default_transits(),
            steps_override: None,
            three_z_offsets: false,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct HydrofoilPolarPoint {
    pub alpha_deg: f64,
    pub cl: f64,
    pub cd: f64,
    pub cd_pressure: f64,
    pub cd_viscous: f64,
    pub cd_plus_disk: f64,
    pub cm: f64,
    pub l_over_d: f64,
    pub cl_efd: Option<f64>,
    pub cd_efd: Option<f64>,
    pub cm_efd: Option<f64>,
    pub cl_rel_err: Option<f64>,
    pub cd_rel_err: Option<f64>,
    pub cm_rel_err: Option<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct HydrofoilPolarSummary {
    pub backend: String,
    pub device_name: String,
    pub preset: String,
    pub reynolds: f64,
    pub u_inf_mps: f64,
    pub c_mean_m: f64,
    pub planform_area_m2: f64,
    pub dims: [usize; 3],
    pub stretched: bool,
    pub steps_per_alpha: usize,
    pub disk_dcd: f64,
    pub points: Vec<HydrofoilPolarPoint>,
}

/// Per-frame snapshot emitted by [`InterfoamSolver::run_dambreak_with_frames`] and
/// [`InterfoamSolver::run_sdf_towing_tank_with_frames`] for live APNG/MP4/storyboard
/// rendering or `.field.json` / `.wave.json` snapshot export.
#[derive(Clone, Debug)]
pub struct InterfoamFrameSnapshot {
    pub step: usize,
    pub t_s: f64,
    pub z_ref: f64,
    pub field: VolumeFieldArtifact,
    pub wave: Option<WaveFieldArtifact>,
}

// -----------------------------------------------------------------------------
// Rectilinear Stretched-Grid Utilities (`scripts/stretched_grid.py`)
// -----------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct StretchedGrid3D {
    pub cx: Vec<f64>,
    pub wx: Vec<f64>,
    pub cy: Vec<f64>,
    pub wy: Vec<f64>,
    pub cz: Vec<f64>,
    pub wz: Vec<f64>,
}

impl StretchedGrid3D {
    pub fn uniform(dims: [usize; 3], origin: [f64; 3], dx: f64) -> Self {
        let [nx, ny, nz] = dims;
        Self {
            cx: (0..nx).map(|i| origin[0] + ((i as f64) + 0.5) * dx).collect(),
            wx: vec![dx; nx],
            cy: (0..ny).map(|j| origin[1] + ((j as f64) + 0.5) * dx).collect(),
            wy: vec![dx; ny],
            cz: (0..nz).map(|k| origin[2] + ((k as f64) + 0.5) * dx).collect(),
            wz: vec![dx; nz],
        }
    }

    pub fn dims(&self) -> [usize; 3] {
        [self.cx.len(), self.cy.len(), self.cz.len()]
    }

    pub fn min_width(&self) -> f64 {
        let mx = self.wx.iter().copied().fold(f64::INFINITY, f64::min);
        let my = self.wy.iter().copied().fold(f64::INFINITY, f64::min);
        let mz = self.wz.iter().copied().fold(f64::INFINITY, f64::min);
        mx.min(my).min(mz)
    }

    pub fn cell_centers_vec3(&self, z_shift: f64) -> Vec<ifg::Vec3> {
        let [nx, ny, nz] = self.dims();
        let mut out = Vec::with_capacity(nx * ny * nz);
        for ix in 0..nx {
            let x = self.cx[ix] as f32;
            for iy in 0..ny {
                let y = self.cy[iy] as f32;
                for iz in 0..nz {
                    out.push(ifg::Vec3 {
                        x,
                        y,
                        z: (self.cz[iz] + z_shift) as f32,
                    });
                }
            }
        }
        out
    }
}

fn geom_series_sum(h0: f64, r: f64, n: usize) -> f64 {
    if n == 0 {
        return 0.0;
    }
    if (r - 1.0).abs() < 1.0e-12 {
        return h0 * (n as f64);
    }
    h0 * r * (r.powi(n as i32) - 1.0) / (r - 1.0)
}

fn solve_stretch_ratio(h0: f64, n: usize, target_len: f64, max_ratio: f64) -> f64 {
    if n == 0 || target_len <= h0 * (n as f64) {
        return 1.0;
    }
    if target_len >= geom_series_sum(h0, max_ratio, n) {
        return max_ratio;
    }
    let mut lo = 1.0;
    let mut hi = max_ratio;
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if geom_series_sum(h0, mid, n) < target_len {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Constructs a 1D rectilinear stretched axis `(centers, widths)` covering `[fine_lo, fine_hi]`
/// with uniform `h_fine` cells and geometric stretching (`<= max_ratio`) toward `[lo_target, hi_target]`.
pub fn make_stretched_axis(
    n_total: usize,
    fine_lo: f64,
    fine_hi: f64,
    h_fine: f64,
    lo_target: f64,
    hi_target: f64,
    n_lo_opt: Option<usize>,
    max_ratio: f64,
    snap_face: Option<f64>,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    if h_fine <= 0.0 {
        return Err("h_fine must be positive".to_string());
    }
    let (fine_lo_adj, fine_hi_adj, n_fine) = if let Some(sf) = snap_face {
        let k_lo = ((fine_lo - sf) / h_fine).floor() as isize;
        let k_hi = ((fine_hi - sf) / h_fine).ceil() as isize;
        let nf = (k_hi - k_lo).max(1) as usize;
        (sf + (k_lo as f64) * h_fine, sf + (k_hi as f64) * h_fine, nf)
    } else {
        let nf = (((fine_hi - fine_lo) / h_fine).round() as usize).max(1);
        let mid = 0.5 * (fine_lo + fine_hi);
        let half = 0.5 * (nf as f64) * h_fine;
        (mid - half, mid + half, nf)
    };
    let tot = n_total.max(n_fine + 2);
    let rem = tot - n_fine;
    let lo_need = (fine_lo_adj - lo_target).max(0.0);
    let hi_need = (hi_target - fine_hi_adj).max(0.0);
    let n_lo = match n_lo_opt {
        Some(nl) => nl.min(rem),
        None => {
            if lo_need + hi_need <= 1.0e-12 {
                rem / 2
            } else {
                (((rem as f64) * lo_need / (lo_need + hi_need)).round() as usize).min(rem)
            }
        }
    };
    let n_hi = rem - n_lo;
    let r_lo = solve_stretch_ratio(h0_floor(h_fine), n_lo, lo_need, max_ratio);
    let r_hi = solve_stretch_ratio(h0_floor(h_fine), n_hi, hi_need, max_ratio);

    let mut widths = Vec::with_capacity(tot);
    let mut lo_sum = 0.0;
    for k in 0..n_lo {
        let w = h_fine * r_lo.powi((n_lo - k) as i32);
        lo_sum += w;
        widths.push(w);
    }
    widths.extend(std::iter::repeat_n(h_fine, n_fine));
    for k in 0..n_hi {
        widths.push(h_fine * r_hi.powi((k + 1) as i32));
    }
    let mut face = fine_lo_adj - lo_sum;
    let mut centers = Vec::with_capacity(tot);
    for &w in &widths {
        centers.push(face + 0.5 * w);
        face += w;
    }
    Ok((centers, widths))
}

/// 1-to-1 Rust port of `scripts/stretched_grid.py:make_stretched_axis`, supporting optional
/// outer targets (`None` stretches at `max_ratio` across remaining margin cells) and optional
/// `n_lo` / `n_hi` margin counts, returning `(centers[n_total], widths[n_total], faces[n_total + 1])`.
#[allow(clippy::too_many_arguments)]
pub fn make_stretched_axis_free(
    n_total: usize,
    fine_lo: f64,
    fine_hi: f64,
    h_fine: f64,
    lo_target: Option<f64>,
    hi_target: Option<f64>,
    n_lo_opt: Option<usize>,
    n_hi_opt: Option<usize>,
    max_ratio: f64,
    snap_face: Option<f64>,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>), String> {
    if !h_fine.is_finite() || h_fine <= 0.0 {
        return Err(format!("h_fine must be finite and positive, got {h_fine}"));
    }
    if !fine_lo.is_finite() || !fine_hi.is_finite() || fine_hi < fine_lo {
        return Err(format!("invalid fine interval [{fine_lo}, {fine_hi}]"));
    }
    if !max_ratio.is_finite() || max_ratio < 1.0 {
        return Err(format!("max_ratio must be finite and >= 1.0, got {max_ratio}"));
    }
    if let Some(v) = lo_target
        && !v.is_finite()
    {
        return Err("lo_target must be finite".to_string());
    }
    if let Some(v) = hi_target
        && !v.is_finite()
    {
        return Err("hi_target must be finite".to_string());
    }
    if let Some(v) = snap_face
        && !v.is_finite()
    {
        return Err("snap_face must be finite".to_string());
    }
    if n_total == 0 {
        return Err("n_total must be >= 1".to_string());
    }
    let span_cells = (fine_hi - fine_lo) / h_fine;
    if !span_cells.is_finite() || span_cells > 1_000_000.0 {
        return Err(format!(
            "fine zone cell count out of range (span={span_cells})"
        ));
    }
    let (fine_lo_adj, fine_hi_adj, n_fine) = if let Some(sf) = snap_face {
        let lo_q = ((fine_lo - sf) / h_fine).floor();
        let hi_q = ((fine_hi - sf) / h_fine).ceil();
        if !lo_q.is_finite()
            || !hi_q.is_finite()
            || lo_q < -1_000_000_000.0
            || hi_q > 1_000_000_000.0
        {
            return Err(format!(
                "snap_face index out of range: lo={lo_q}, hi={hi_q}"
            ));
        }
        let k_lo = lo_q as i64;
        let k_hi = hi_q as i64;
        let diff = k_hi
            .checked_sub(k_lo)
            .ok_or_else(|| "snap_face index difference overflow".to_string())?;
        let nf = usize::try_from(diff.max(1))
            .map_err(|_| "snap_face cell count overflow".to_string())?;
        (sf + (k_lo as f64) * h_fine, sf + (k_hi as f64) * h_fine, nf)
    } else {
        let nf = (span_cells.round() as usize).max(1);
        let mid = 0.5 * (fine_lo + fine_hi);
        let half = 0.5 * (nf as f64) * h_fine;
        (mid - half, mid + half, nf)
    };
    if n_fine > n_total {
        return Err(format!(
            "fine zone needs {n_fine} cells > n_total={n_total}"
        ));
    }
    let rem = n_total - n_fine;
    let (n_lo, n_hi) = match (n_lo_opt, n_hi_opt) {
        (Some(nl), Some(nh)) => {
            let sum = nl
                .checked_add(n_fine)
                .and_then(|v| v.checked_add(nh))
                .ok_or_else(|| "n_lo + n_fine + n_hi overflow".to_string())?;
            if sum != n_total {
                return Err(format!(
                    "n_lo({nl}) + n_fine({n_fine}) + n_hi({nh}) != n_total({n_total})"
                ));
            }
            (nl, nh)
        }
        (Some(nl), None) => {
            if nl > rem {
                return Err(format!("n_lo({nl}) exceeds remaining margin cells ({rem})"));
            }
            (nl, rem - nl)
        }
        (None, Some(nh)) => {
            if nh > rem {
                return Err(format!("n_hi({nh}) exceeds remaining margin cells ({rem})"));
            }
            (rem - nh, nh)
        }
        (None, None) => {
            let lo_need = lo_target.map_or(1.0, |t| (fine_lo_adj - t).max(0.0));
            let hi_need = hi_target.map_or(1.0, |t| (t - fine_hi_adj).max(0.0));
            if lo_need + hi_need <= 1.0e-12 {
                (rem / 2, rem - rem / 2)
            } else {
                let nl = (((rem as f64) * lo_need / (lo_need + hi_need)).round() as usize).min(rem);
                (nl, rem - nl)
            }
        }
    };
    let r_lo = match lo_target {
        None => max_ratio,
        Some(t) => solve_stretch_ratio(h_fine, n_lo, (fine_lo_adj - t).max(0.0), max_ratio),
    };
    let r_hi = match hi_target {
        None => max_ratio,
        Some(t) => solve_stretch_ratio(h_fine, n_hi, (t - fine_hi_adj).max(0.0), max_ratio),
    };
    let mut widths = Vec::with_capacity(n_total);
    let mut lo_sum = 0.0;
    for k in 0..n_lo {
        let exp = i32::try_from(n_lo - k).map_err(|_| "n_lo exponent overflow".to_string())?;
        let w = h_fine * r_lo.powi(exp);
        if !w.is_finite() || w <= 0.0 {
            return Err(format!("non-finite/non-positive stretched width {w} at lo cell {k}"));
        }
        lo_sum += w;
        widths.push(w);
    }
    widths.extend(std::iter::repeat_n(h_fine, n_fine));
    for k in 0..n_hi {
        let exp = i32::try_from(k + 1).map_err(|_| "n_hi exponent overflow".to_string())?;
        let w = h_fine * r_hi.powi(exp);
        if !w.is_finite() || w <= 0.0 {
            return Err(format!("non-finite/non-positive stretched width {w} at hi cell {k}"));
        }
        widths.push(w);
    }
    let mut faces = Vec::with_capacity(n_total + 1);
    let mut cur = fine_lo_adj - lo_sum;
    if !cur.is_finite() {
        return Err("stretched axis starting face overflowed to non-finite".to_string());
    }
    faces.push(cur);
    let mut centers = Vec::with_capacity(n_total);
    for &w in &widths {
        let c = cur + 0.5 * w;
        cur += w;
        if !c.is_finite() || !cur.is_finite() {
            return Err("stretched axis coordinates overflowed to non-finite".to_string());
        }
        centers.push(c);
        faces.push(cur);
    }
    for pair in widths.windows(2) {
        let ratio = (pair[1] / pair[0]).max(pair[0] / pair[1]);
        if !ratio.is_finite() || ratio > max_ratio + 1.0e-6 {
            return Err(format!(
                "adjacent stretch ratio {ratio:.6} exceeds max_ratio {max_ratio}"
            ));
        }
    }
    Ok((centers, widths, faces))
}

/// 1-to-1 Rust port of `scripts/stretched_grid.py:make_foil_chord_axis`: dual-refined LE & TE
/// chord axis with smooth mid-chord bridge, upstream/downstream geometric ramps, and optional
/// alignment to `align_mult` (e.g. `16` for 5-level Exact-Galerkin MG).
#[allow(clippy::too_many_arguments)]
pub fn make_foil_chord_axis(
    x_le_lo: f64,
    x_le_hi: f64,
    dx_le: f64,
    x_te_lo: f64,
    x_te_hi: f64,
    dx_te: f64,
    lo_target: f64,
    hi_target: f64,
    dx_mid_max: Option<f64>,
    r_mid: f64,
    max_ratio: f64,
    align_mult: usize,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>), String> {
    for (name, val) in [
        ("x_le_lo", x_le_lo),
        ("x_le_hi", x_le_hi),
        ("dx_le", dx_le),
        ("x_te_lo", x_te_lo),
        ("x_te_hi", x_te_hi),
        ("dx_te", dx_te),
        ("lo_target", lo_target),
        ("hi_target", hi_target),
        ("r_mid", r_mid),
        ("max_ratio", max_ratio),
    ] {
        if !val.is_finite() {
            return Err(format!("make_foil_chord_axis: {name} must be finite"));
        }
    }
    if dx_le <= 0.0 || dx_te <= 0.0 {
        return Err("make_foil_chord_axis: dx_le and dx_te must be positive".to_string());
    }
    if !(x_le_hi > x_le_lo && x_te_lo > x_le_hi && x_te_hi > x_te_lo) {
        return Err("make_foil_chord_axis: require x_le_lo < x_le_hi < x_te_lo < x_te_hi".to_string());
    }
    if !(r_mid >= 1.0 && r_mid <= max_ratio && max_ratio > 1.0) {
        return Err(format!(
            "make_foil_chord_axis: expected 1.0 <= r_mid ({r_mid}) <= max_ratio ({max_ratio}) and max_ratio > 1.0"
        ));
    }
    let cap = match dx_mid_max {
        Some(v) if v.is_finite() && v > 0.0 => v,
        Some(v) => return Err(format!("make_foil_chord_axis: invalid dx_mid_max {v}")),
        None => f64::INFINITY,
    };
    const MAX_SEG_CELLS: usize = 100_000;
    const MAX_TOTAL_CELLS: usize = 250_000;
    if align_mult > MAX_SEG_CELLS {
        return Err(format!(
            "make_foil_chord_axis: align_mult ({align_mult}) exceeds safety cap ({MAX_SEG_CELLS})"
        ));
    }
    let checked_count = |raw: f64, lo: usize, label: &str| -> Result<usize, String> {
        if !raw.is_finite() || raw < 0.0 || raw > (MAX_SEG_CELLS as f64) {
            return Err(format!(
                "make_foil_chord_axis: {label} cell count ({raw}) exceeds safety cap"
            ));
        }
        Ok((raw as usize).max(lo))
    };
    let n_le = checked_count(((x_le_hi - x_le_lo) / dx_le).round(), 2, "LE")?;
    let n_te = checked_count(((x_te_hi - x_te_lo) / dx_te).round(), 2, "TE")?;
    let h_le = (x_le_hi - x_le_lo) / (n_le as f64);
    let h_te = (x_te_hi - x_te_lo) / (n_te as f64);
    let l_mid = x_te_lo - x_le_hi;

    let mut left_w = Vec::new();
    let mut right_w = Vec::new();
    let mut cur_l = h_le;
    let mut cur_r = h_te;
    let mut cur_sum = 0.0_f64;
    while cur_sum + (cur_l.min(cur_r) * r_mid).min(cap) <= l_mid {
        if cur_l <= cur_r {
            cur_l = (cur_l * r_mid).min(cap);
            left_w.push(cur_l);
            cur_sum += cur_l;
        } else {
            cur_r = (cur_r * r_mid).min(cap);
            right_w.push(cur_r);
            cur_sum += cur_r;
        }
        if left_w.len() + right_w.len() > MAX_SEG_CELLS {
            return Err("make_foil_chord_axis: mid-chord cell count exceeded safety cap".to_string());
        }
    }
    let w_mid: Vec<f64> = if left_w.is_empty() && right_w.is_empty() {
        let n_m = checked_count((l_mid / h_le.max(h_te)).ceil(), 1, "mid-chord")?;
        vec![l_mid / (n_m as f64); n_m]
    } else {
        let mut raw_mid = left_w.clone();
        raw_mid.extend(right_w.iter().rev().copied());
        loop {
            let s: f64 = raw_mid.iter().sum();
            let scale = l_mid / s;
            let r_end_l = (raw_mid[0] * scale / h_le).max(h_le / (raw_mid[0] * scale));
            let last_v = *raw_mid.last().unwrap();
            let r_end_r = (last_v * scale / h_te).max(h_te / (last_v * scale));
            if r_end_l.max(r_end_r) <= max_ratio + 1.0e-6 {
                break;
            }
            let peak = cur_l.max(cur_r).min(cap);
            let next_scale = l_mid / (s + peak);
            if (h_le / (raw_mid[0] * next_scale)).max(h_te / (last_v * next_scale))
                > max_ratio + 1.0e-6
            {
                let small_peak = h_le.min(h_te).max(l_mid - s);
                raw_mid.insert(left_w.len(), small_peak);
                break;
            }
            raw_mid.insert(left_w.len(), peak);
            if raw_mid.len() > MAX_SEG_CELLS {
                return Err("make_foil_chord_axis: bridge insertion exceeded safety cap".to_string());
            }
        }
        let s: f64 = raw_mid.iter().sum();
        let sc = l_mid / s;
        raw_mid.into_iter().map(|v| v * sc).collect()
    };

    let mut w_up_list = Vec::new();
    let mut cur = h_le;
    let mut up_sum = 0.0_f64;
    while x_le_lo - up_sum > lo_target {
        cur *= max_ratio;
        if !cur.is_finite() {
            return Err("make_foil_chord_axis: upstream ramp overflowed".to_string());
        }
        w_up_list.push(cur);
        up_sum += cur;
        if !up_sum.is_finite() || w_up_list.len() > MAX_SEG_CELLS {
            return Err("make_foil_chord_axis: upstream ramp exceeded safety cap".to_string());
        }
    }
    w_up_list.reverse();

    let mut w_dn_list = Vec::new();
    cur = h_te;
    let mut dn_sum = 0.0_f64;
    while x_te_hi + dn_sum < hi_target {
        cur *= max_ratio;
        if !cur.is_finite() {
            return Err("make_foil_chord_axis: downstream ramp overflowed".to_string());
        }
        w_dn_list.push(cur);
        dn_sum += cur;
        if !dn_sum.is_finite() || w_dn_list.len() > MAX_SEG_CELLS {
            return Err("make_foil_chord_axis: downstream ramp exceeded safety cap".to_string());
        }
    }

    let n_cur = w_up_list
        .len()
        .checked_add(n_le)
        .and_then(|v| v.checked_add(w_mid.len()))
        .and_then(|v| v.checked_add(n_te))
        .and_then(|v| v.checked_add(w_dn_list.len()))
        .ok_or_else(|| "make_foil_chord_axis: cell count overflow".to_string())?;
    let n_wake_pad = if align_mult > 1 {
        (align_mult - (n_cur % align_mult)) % align_mult
    } else {
        0
    };
    let n_total = n_cur
        .checked_add(n_wake_pad)
        .ok_or_else(|| "make_foil_chord_axis: total cell count overflow".to_string())?;
    if n_total > MAX_TOTAL_CELLS {
        return Err(format!(
            "make_foil_chord_axis: total cell count ({n_total}) exceeds safety cap ({MAX_TOTAL_CELLS})"
        ));
    }

    let mut widths = Vec::with_capacity(n_total);
    widths.extend_from_slice(&w_up_list);
    widths.extend(std::iter::repeat_n(h_le, n_le));
    widths.extend_from_slice(&w_mid);
    widths.extend(std::iter::repeat_n(h_te, n_te));
    widths.extend(std::iter::repeat_n(h_te, n_wake_pad));
    widths.extend_from_slice(&w_dn_list);

    let mut faces = Vec::with_capacity(widths.len() + 1);
    let mut x_cur = x_le_lo - up_sum;
    if !x_cur.is_finite() {
        return Err("make_foil_chord_axis: starting face coordinate is non-finite".to_string());
    }
    faces.push(x_cur);
    let mut centers = Vec::with_capacity(widths.len());
    for &w in &widths {
        if !w.is_finite() || w <= 0.0 {
            return Err(format!("make_foil_chord_axis: invalid width {w}"));
        }
        let c = x_cur + 0.5 * w;
        x_cur += w;
        if !c.is_finite() || !x_cur.is_finite() {
            return Err("make_foil_chord_axis: accumulated face/center coordinate is non-finite".to_string());
        }
        centers.push(c);
        faces.push(x_cur);
    }
    for pair in widths.windows(2) {
        let ratio = (pair[1] / pair[0]).max(pair[0] / pair[1]);
        if !ratio.is_finite() || ratio > max_ratio + 1.0e-3 {
            return Err(format!(
                "make_foil_chord_axis infeasible: max stretch ratio {ratio:.4} > {max_ratio}"
            ));
        }
    }
    Ok((centers, widths, faces))
}

/// Exact Groves et al. (1989) Table 1 axisymmetric bare-hull radius `r(x)` [m] for DARPA SUBOFF AFF-1
/// (`0 <= x <= 4.3561 m`).
pub fn suboff_radius_m(x_m: f64) -> f64 {
    const FT: f64 = 0.3048;
    const RMAX: f64 = 5.0 / 6.0;
    let x = x_m / FT;
    if !(0.0..=14.2916666667).contains(&x) {
        return 0.0;
    }
    let r_ft = if x <= 10.0 / 3.0 {
        let t = 0.3 * x - 1.0;
        let t3 = t * t * t;
        let t4 = t3 * t;
        let val = 1.126395101 * x * t4 + 0.442874707 * x * x * t3 + 1.0 - t4 * (1.2 * x + 1.0);
        RMAX * val.max(0.0).powf(1.0 / 2.1)
    } else if x <= 10.6458333333 {
        RMAX
    } else if x <= 13.9791666667 {
        let xi = (13.9791666667 - x) / (10.0 / 3.0);
        let r_h = 0.1175_f64;
        let k0 = 10.0_f64;
        let k1 = 44.6244_f64;
        let rh2 = r_h * r_h;
        let xi2 = xi * xi;
        let xi3 = xi2 * xi;
        let xi4 = xi3 * xi;
        let xi5 = xi4 * xi;
        let xi6 = xi5 * xi;
        let val = rh2
            + r_h * k0 * xi2
            + (20.0 - 20.0 * rh2 - 4.0 * r_h * k0 - (1.0 / 3.0) * k1) * xi3
            + (-45.0 + 45.0 * rh2 + 6.0 * r_h * k0 + k1) * xi4
            + (36.0 - 36.0 * rh2 - 4.0 * r_h * k0 - k1) * xi5
            + (-10.0 + 10.0 * rh2 + r_h * k0 + (1.0 / 3.0) * k1) * xi6;
        RMAX * val.max(0.0).sqrt()
    } else {
        let s = (x - 13.9791666667) / 0.3125;
        RMAX * 0.1175 * (1.0 - s * s).max(0.0).sqrt()
    };
    r_ft * FT
}

/// Pure-Rust analytical two-level `SDFBrickArtifact` baker for DARPA SUBOFF AFF-1
/// (`x in [0, 4.3561 m]`, axis `y = z = 0`, `sym_axis = 1`), matching the Groves et al. (1989)
/// Table 1 axisymmetric profile used by `lam-validate` (`lit_viscous`, `stretched_grid`, `local_fields`).
pub fn bake_suboff_brick(h_fine: f64) -> Result<SdfBrickArtifact, String> {
    if !h_fine.is_finite() || h_fine <= 0.0 {
        return Err(format!("bake_suboff_brick: h_fine must be finite and positive, got {h_fine}"));
    }
    const L: f64 = 4.3561;
    const RMAX: f64 = 0.2540;
    const N_PROF: usize = 801;
    let xs_prof: Vec<f64> = (0..N_PROF)
        .map(|i| L * (i as f64) / ((N_PROF - 1) as f64))
        .collect();
    let rs_prof: Vec<f64> = xs_prof.iter().map(|&x| suboff_radius_m(x)).collect();
    let mut segs = Vec::with_capacity(N_PROF - 1);
    for i in 0..(N_PROF - 1) {
        let ax = xs_prof[i];
        let ar = rs_prof[i];
        let dx = xs_prof[i + 1] - ax;
        let dr = rs_prof[i + 1] - ar;
        let len2 = (dx * dx + dr * dr).max(1.0e-24);
        segs.push((ax, ar, dx, dr, len2));
    }
    let dx_step = L / ((N_PROF - 1) as f64);

    let signed_dist = |x: f64, y: f64, z: f64| -> f64 {
        let pr = y.hypot(z);
        let r_interp = if !(0.0..=L).contains(&x) {
            0.0
        } else {
            let f = (x / dx_step).clamp(0.0, (N_PROF - 1) as f64);
            let i0 = (f.floor() as usize).min(N_PROF - 2);
            let t = f - (i0 as f64);
            rs_prof[i0] + t * (rs_prof[i0 + 1] - rs_prof[i0])
        };
        let inside = (0.0..=L).contains(&x) && pr < r_interp;
        // Exact distance to 2D axisymmetric profile segments in `(x, r)` half-plane
        let mut d2_min = f64::INFINITY;
        for &(ax, ar, dx, dr, len2) in &segs {
            let t = (((x - ax) * dx + (pr - ar) * dr) / len2).clamp(0.0, 1.0);
            let ex = x - (ax + t * dx);
            let er = pr - (ar + t * dr);
            let d2 = ex * ex + er * er;
            if d2 < d2_min {
                d2_min = d2;
            }
        }
        let d = d2_min.sqrt();
        if inside { -d } else { d }
    };

    let checked_dim = |extent: f64, h: f64, label: &str| -> Result<usize, String> {
        let raw = (extent / h).ceil();
        if !raw.is_finite() || raw < 0.0 || raw > 2047.0 {
            return Err(format!("suboff {label} dim exceeds safety cap"));
        }
        Ok(((raw as usize) + 1).max(4))
    };

    let pad_f = 4.25 * h_fine;
    let f_ox = -pad_f;
    let f_oy = 0.0_f64;
    let f_oz = -RMAX - pad_f;
    let nx = checked_dim((L + pad_f) - f_ox, h_fine, "fine x")?;
    let ny = checked_dim((RMAX + pad_f) - f_oy, h_fine, "fine y")?;
    let nz = checked_dim((RMAX + pad_f) - f_oz, h_fine, "fine z")?;
    let total_fine = nx
        .checked_mul(ny)
        .and_then(|v| v.checked_mul(nz))
        .ok_or_else(|| "suboff fine dims overflow".to_string())?;
    if total_fine > 64_000_000 {
        return Err(format!("suboff fine grid ({total_fine} nodes) exceeds 64M cap"));
    }

    let bs = 8usize;
    let be = bs + 2;
    let blk_len = be * be * be;
    let bdx = nx.div_ceil(bs);
    let bdy = ny.div_ceil(bs);
    let bdz = nz.div_ceil(bs);
    let band = 3.2 * h_fine;
    let act_band = band + h_fine;

    let mut fine_vals = vec![0.0_f32; total_fine];
    for ix in 0..nx {
        let x = f_ox + (ix as f64) * h_fine;
        for iy in 0..ny {
            let y = f_oy + (iy as f64) * h_fine;
            let row = (ix * ny + iy) * nz;
            for iz in 0..nz {
                let z = f_oz + (iz as f64) * h_fine;
                fine_vals[row + iz] = signed_dist(x, y, z) as f32;
            }
        }
    }

    let mut slots = vec![-1i32; bdx * bdy * bdz];
    let mut pool: Vec<f32> = Vec::new();
    let mut active_blocks = 0usize;
    let mut blk = vec![0.0_f32; blk_len];
    for bx in 0..bdx {
        let ix_end = ((bx + 1) * bs).min(nx);
        for by in 0..bdy {
            let iy_end = ((by + 1) * bs).min(ny);
            for bz in 0..bdz {
                let iz_end = ((bz + 1) * bs).min(nz);
                let mut hit = false;
                'scan: for ix in (bx * bs)..ix_end {
                    for iy in (by * bs)..iy_end {
                        let row = (ix * ny + iy) * nz;
                        for iz in (bz * bs)..iz_end {
                            if (fine_vals[row + iz].abs() as f64) <= act_band {
                                hit = true;
                                break 'scan;
                            }
                        }
                    }
                }
                if !hit {
                    continue;
                }
                for lx in 0..be {
                    let gx = (bx * bs + lx) as isize - 1;
                    let x = f_ox + (gx as f64) * h_fine;
                    for ly in 0..be {
                        let gy = (by * bs + ly) as isize - 1;
                        let y = f_oy + (gy as f64) * h_fine;
                        for lz in 0..be {
                            let gz = (bz * bs + lz) as isize - 1;
                            let val = if gx >= 0
                                && (gx as usize) < nx
                                && gy >= 0
                                && (gy as usize) < ny
                                && gz >= 0
                                && (gz as usize) < nz
                            {
                                fine_vals[((gx as usize) * ny + (gy as usize)) * nz + (gz as usize)]
                            } else {
                                let z = f_oz + (gz as f64) * h_fine;
                                signed_dist(x, y, z) as f32
                            };
                            blk[(lx * be + ly) * be + lz] = val;
                        }
                    }
                }
                slots[(bx * bdy + by) * bdz + bz] = active_blocks as i32;
                pool.extend_from_slice(&blk);
                active_blocks += 1;
            }
        }
    }
    if pool.is_empty() {
        pool.resize(blk_len, 1.0);
    }

    let h_c = 2.0 * h_fine;
    let pad_c = 2.0 * h_c;
    let c_ox = f_ox - pad_c;
    let c_oy = 0.0_f64;
    let c_oz = f_oz - pad_c;
    let f_x_end = f_ox + ((nx - 1) as f64) * h_fine;
    let f_y_end = f_oy + ((ny - 1) as f64) * h_fine;
    let f_z_end = f_oz + ((nz - 1) as f64) * h_fine;
    let cnx = checked_dim((f_x_end + pad_c) - c_ox, h_c, "coarse x")?;
    let cny = checked_dim((f_y_end + pad_c) - c_oy, h_c, "coarse y")?;
    let cnz = checked_dim((f_z_end + pad_c) - c_oz, h_c, "coarse z")?;
    let (pcx, pcy, pcz) = (cnx + 2, cny + 2, cnz + 2);
    let total_coarse = pcx
        .checked_mul(pcy)
        .and_then(|v| v.checked_mul(pcz))
        .ok_or_else(|| "suboff coarse dims overflow".to_string())?;
    if total_coarse > 64_000_000 {
        return Err(format!("suboff coarse grid ({total_coarse} nodes) exceeds 64M cap"));
    }
    let mut coarse = vec![0.0_f32; total_coarse];
    for ix in 0..pcx {
        let x = c_ox + ((ix as isize) - 1) as f64 * h_c;
        for iy in 0..pcy {
            let y = c_oy + ((iy as isize) - 1) as f64 * h_c;
            for iz in 0..pcz {
                let z = c_oz + ((iz as isize) - 1) as f64 * h_c;
                coarse[(ix * pcy + iy) * pcz + iz] = signed_dist(x, y, z) as f32;
            }
        }
    }

    let out = SdfBrickArtifact {
        meta: SdfBrickMeta {
            format_version: 2,
            dims: [nx, ny, nz],
            origin: [f_ox, f_oy, f_oz],
            spacing: [h_fine, h_fine, h_fine],
            sym_axis: 1,
            sym_value: 0.0,
            block_size: bs,
            block_dims: [bdx, bdy, bdz],
            active_blocks,
            band,
            coarse: SdfCoarseMeta {
                dims: [cnx, cny, cnz],
                origin: [c_ox, c_oy, c_oz],
                spacing: [h_c, h_c, h_c],
            },
        },
        pool,
        slots,
        coarse,
    };
    out.validate()?;
    Ok(out)
}

/// Closed-TE NACA 4-digit contour `(px, pz)` in chord units `[0, 1]`, cosine-clustered at LE & TE.
pub fn naca4_contour(m: f64, p: f64, t: f64, n_side: usize) -> (Vec<f64>, Vec<f64>) {
    let n = n_side.max(8);
    let mut xu = Vec::with_capacity(n);
    let mut zu = Vec::with_capacity(n);
    let mut xl = Vec::with_capacity(n);
    let mut zl = Vec::with_capacity(n);
    for i in 0..n {
        let beta = std::f64::consts::PI * (i as f64) / ((n - 1) as f64);
        let xc = 0.5 * (1.0 - beta.cos());
        let yt = if i == 0 || i == n - 1 {
            0.0
        } else {
            5.0 * t
                * (0.2969 * xc.max(0.0).sqrt()
                    - 0.1260 * xc
                    - 0.3516 * xc * xc
                    + 0.2843 * xc * xc * xc
                    - 0.1036 * xc * xc * xc * xc)
        };
        let (yc, dyc) = if m > 0.0 && p > 0.0 && i > 0 && i < n - 1 {
            if xc < p {
                ((m / (p * p)) * (2.0 * p * xc - xc * xc), (2.0 * m / (p * p)) * (p - xc))
            } else {
                let q = 1.0 - p;
                (
                    (m / (q * q)) * ((1.0 - 2.0 * p) + 2.0 * p * xc - xc * xc),
                    (2.0 * m / (q * q)) * (p - xc),
                )
            }
        } else {
            (0.0, 0.0)
        };
        let th = dyc.atan();
        let (st, ct) = th.sin_cos();
        xu.push(xc - yt * st);
        zu.push(yc + yt * ct);
        xl.push(xc + yt * st);
        zl.push(yc - yt * ct);
    }
    let mut px = Vec::with_capacity(2 * n);
    let mut pz = Vec::with_capacity(2 * n);
    for i in (0..n).rev() {
        px.push(xu[i]);
        pz.push(zu[i]);
    }
    for i in 1..n {
        px.push(xl[i]);
        pz.push(zl[i]);
    }
    px.push(xu[n - 1]);
    pz.push(zu[n - 1]);
    (px, pz)
}

/// Precomputed NACA 4-digit 2D contour for fast exact narrow-band signed-distance evaluation.
pub struct Naca4Sdf2D {
    segs: Vec<(f64, f64, f64, f64, f64, f64, f64)>, // (ax, az, bx, bz, ex, ez, inv_e2)
    chord: f64,
    ca: f64,
    sa: f64,
    x_qc: f64,
    z_qc: f64,
}

impl Naca4Sdf2D {
    pub fn new(m: f64, p: f64, t: f64, chord: f64, alpha_deg: f64, x_qc: f64, z_qc: f64) -> Self {
        assert!(
            chord.is_finite() && chord > 0.0,
            "Naca4Sdf2D::new requires finite chord > 0 (got {chord})"
        );
        assert!(
            t.is_finite() && t > 0.0 && m.is_finite() && m >= 0.0 && p.is_finite(),
            "Naca4Sdf2D::new requires finite t > 0, m >= 0, p (got m={m}, p={p}, t={t})"
        );
        if m > 0.0 {
            assert!(
                p > 0.0 && p < 1.0,
                "Naca4Sdf2D::new requires 0 < p < 1 when camber m > 0 (got p={p})"
            );
        }
        assert!(
            alpha_deg.is_finite() && x_qc.is_finite() && z_qc.is_finite(),
            "Naca4Sdf2D::new requires finite alpha_deg, x_qc, z_qc"
        );
        let (px, pz) = naca4_contour(m, p, t, 160);
        let mut segs = Vec::with_capacity(px.len().saturating_sub(1));
        for i in 0..px.len().saturating_sub(1) {
            let ax = px[i];
            let az = pz[i];
            let bx = px[i + 1];
            let bz = pz[i + 1];
            let ex = bx - ax;
            let ez = bz - az;
            let e2 = (ex * ex + ez * ez).max(1.0e-24);
            segs.push((ax, az, bx, bz, ex, ez, 1.0 / e2));
        }
        let (sa, ca) = alpha_deg.to_radians().sin_cos();
        Self {
            segs,
            chord,
            ca,
            sa,
            x_qc,
            z_qc,
        }
    }

    #[inline]
    pub fn eval(&self, x: f64, z: f64) -> f64 {
        if !x.is_finite() || !z.is_finite() {
            return f64::NAN;
        }
        let xw = x - self.x_qc;
        let zw = z - self.z_qc;
        let xb = (xw * self.ca - zw * self.sa) / self.chord + 0.25;
        let zb = (xw * self.sa + zw * self.ca) / self.chord;
        if !xb.is_finite() || !zb.is_finite() {
            return f64::NAN;
        }
        if !(-0.15..=1.15).contains(&xb) || zb.abs() > 0.25 {
            let dx_box = (-xb).max(xb - 1.0).max(0.0);
            let dz_box = (zb.abs() - 0.15).max(0.0);
            return dx_box.hypot(dz_box) * self.chord;
        }
        let mut d2_min = f64::INFINITY;
        let mut inside = false;
        for &(ax, az, bx, bz, ex, ez, inv_e2) in &self.segs {
            let wx = xb - ax;
            let wz = zb - az;
            let proj = ((wx * ex + wz * ez) * inv_e2).clamp(0.0, 1.0);
            let dx = wx - proj * ex;
            let dz = wz - proj * ez;
            let d2 = dx * dx + dz * dz;
            if d2 < d2_min {
                d2_min = d2;
            }
            if (az > zb) != (bz > zb) {
                let denom = if (bz - az).abs() > 1.0e-15 { bz - az } else { 1.0e-15 };
                if xb < (bx - ax) * (zb - az) / denom + ax {
                    inside = !inside;
                }
            }
        }
        let d = d2_min.sqrt() * self.chord;
        if inside { -d } else { d }
    }
}

/// Exact 2D stretched `(phi2, ox2, oy2, oz2)` (row-major `nx * nz`) for a span-extruded NACA
/// 4-digit section, matching `validate_viscous_hydrofoil.py:_sdf_stretched_geom_2d` (anisotropic
/// 5x5 east-face quadrature + 5-point segment thin-foil sealing).
#[allow(clippy::too_many_arguments)]
pub fn build_naca4_stretched_geom_2d(
    xs: &[f64],
    wx: &[f64],
    zs: &[f64],
    wz: &[f64],
    dy: f64,
    m: f64,
    p: f64,
    t: f64,
    chord: f64,
    alpha_deg: f64,
    x_qc: f64,
    z_qc: f64,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>), String> {
    let nx = xs.len();
    let nz = zs.len();
    if nx < 2 || nz < 2 || wx.len() != nx || wz.len() != nz {
        return Err(format!(
            "build_naca4_stretched_geom_2d: expected nx>=2, nz>=2 and matching widths (got xs={}, wx={}, zs={}, wz={})",
            xs.len(),
            wx.len(),
            zs.len(),
            wz.len()
        ));
    }
    if !dy.is_finite()
        || dy <= 0.0
        || !chord.is_finite()
        || chord <= 0.0
        || !t.is_finite()
        || t <= 0.0
        || !m.is_finite()
        || m < 0.0
        || !p.is_finite()
        || (m > 0.0 && !(p > 0.0 && p < 1.0))
        || !alpha_deg.is_finite()
        || !x_qc.is_finite()
        || !z_qc.is_finite()
    {
        return Err("build_naca4_stretched_geom_2d: invalid non-finite or out-of-range parameters".to_string());
    }
    let n2 = nx
        .checked_mul(nz)
        .ok_or_else(|| "build_naca4_stretched_geom_2d: nx*nz overflow".to_string())?;
    if n2 > 64_000_000 {
        return Err(format!(
            "build_naca4_stretched_geom_2d: 2D grid ({n2} cells) exceeds 64M cap"
        ));
    }
    if xs.iter().any(|v| !v.is_finite()) || zs.iter().any(|v| !v.is_finite()) {
        return Err("build_naca4_stretched_geom_2d: xs/zs must all be finite".to_string());
    }
    if wx.iter().any(|&v| !v.is_finite() || v <= 0.0)
        || wz.iter().any(|&v| !v.is_finite() || v <= 0.0)
    {
        return Err("build_naca4_stretched_geom_2d: wx/wz must all be finite and > 0".to_string());
    }
    let sdf = Naca4Sdf2D::new(m, p, t, chord, alpha_deg, x_qc, z_qc);
    let idx = |i: usize, k: usize| i * nz + k;
    let mut phi2 = vec![0.0_f64; nx * nz];
    for i in 0..nx {
        for k in 0..nz {
            phi2[idx(i, k)] = sdf.eval(xs[i], zs[k]);
        }
    }
    const SU: [f64; 5] = [-0.4, -0.2, 0.0, 0.2, 0.4];
    let mut area_x = vec![0.0_f64; nx * nz];
    let mut fc_x = vec![f64::INFINITY; nx * nz];
    let mut area_y = vec![0.0_f64; nx * nz];
    let mut area_z = vec![0.0_f64; nx * nz];
    let mut fc_z = vec![f64::INFINITY; nx * nz];

    for i in 0..nx {
        let ip = (i + 1) % nx;
        let xfc = xs[i] + 0.5 * wx[i];
        let seg_dxs = [-wx[i] / 3.0, -wx[i] / 6.0, 0.0, wx[ip] / 6.0, wx[ip] / 3.0];
        for k in 0..nz {
            let kp = (k + 1) % nz;
            let zfc = zs[k] + 0.5 * wz[k];
            let id = idx(i, k);

            let df_x = dy.min(wz[k]).max(1.0e-6);
            let mut ax = 0.0_f64;
            for &sv in &SU {
                let v = sdf.eval(xfc, zs[k] + sv * wz[k]);
                ax += 5.0 * (0.5 + v * (5.0 / df_x)).clamp(0.0, 1.0);
            }
            area_x[id] = ax;
            let mut fcx = f64::INFINITY;
            for &sdx in &seg_dxs {
                fcx = fcx.min(sdf.eval(xfc + sdx, zs[k]));
            }
            fc_x[id] = fcx;

            let df_y = wx[i].min(wz[k]).max(1.0e-6);
            let mut ay = 0.0_f64;
            for &su in &SU {
                for &sv in &SU {
                    let v = sdf.eval(xs[i] + su * wx[i], zs[k] + sv * wz[k]);
                    ay += (0.5 + v * (5.0 / df_y)).clamp(0.0, 1.0);
                }
            }
            area_y[id] = ay;

            let df_z = wx[i].min(dy).max(1.0e-6);
            let mut az = 0.0_f64;
            for &su in &SU {
                let v = sdf.eval(xs[i] + su * wx[i], zfc);
                az += 5.0 * (0.5 + v * (5.0 / df_z)).clamp(0.0, 1.0);
            }
            area_z[id] = az;
            let seg_dzs = [-wz[k] / 3.0, -wz[k] / 6.0, 0.0, wz[kp] / 6.0, wz[kp] / 3.0];
            let mut fcz = f64::INFINITY;
            for &sdz in &seg_dzs {
                fcz = fcz.min(sdf.eval(xs[i], zfc + sdz));
            }
            fc_z[id] = fcz;
        }
    }

    let mut ox2 = vec![0.0_f64; nx * nz];
    let mut oy2 = vec![0.0_f64; nx * nz];
    let mut oz2 = vec![0.0_f64; nx * nz];
    for i in 0..nx {
        let im = (i + nx - 1) % nx;
        let ip = (i + 1) % nx;
        let ip2 = (i + 2) % nx;
        for k in 0..nz {
            let km = (k + nz - 1) % nz;
            let kp = (k + 1) % nz;
            let kp2 = (k + 2) % nz;
            let id = idx(i, k);
            let dmin = wx[i].min(wz[k]).min(dy);
            let eps_tie = 1.0e-4 * dmin;
            let pl = phi2[id];

            // +x face seal
            let pll_x = phi2[idx(im, k)];
            let pr_x = phi2[idx(ip, k)];
            let prr_x = phi2[idx(ip2, k)];
            let seal_x = thin_sheet_face_sealed(pll_x, pl, pr_x, prr_x, fc_x[id], eps_tie);
            ox2[id] = if seal_x { 0.0 } else { area_x[id] / 25.0 };

            // +y face (periodic extrusion)
            oy2[id] = area_y[id] / 25.0;

            // +z face seal
            let pll_z = phi2[idx(i, km)];
            let pr_z = phi2[idx(i, kp)];
            let prr_z = phi2[idx(i, kp2)];
            let seal_z = thin_sheet_face_sealed(pll_z, pl, pr_z, prr_z, fc_z[id], eps_tie);
            oz2[id] = if seal_z { 0.0 } else { area_z[id] / 25.0 };
        }
    }
    Ok((phi2, ox2, oy2, oz2))
}

fn h0_floor(h: f64) -> f64 {
    h.max(1.0e-9)
}

fn build_margin_widths(
    need: f64,
    n_req: usize,
    h_fine: f64,
    max_ratio: f64,
    reverse: bool,
) -> Vec<f64> {
    if need <= 1.0e-12 {
        return Vec::new();
    }
    let mut n_eff = if n_req > 0 {
        n_req
    } else if max_ratio <= 1.0 + 1.0e-12 || need <= h_fine {
        (need / h_fine).ceil().max(1.0) as usize
    } else {
        let mut n = 1usize;
        while geom_series_sum(h_fine, max_ratio, n) < need - 1.0e-12 {
            n += 1;
        }
        n
    };

    let mut out = if need < (n_eff as f64) * h_fine - 1.0e-12 || max_ratio <= 1.0 + 1.0e-12 {
        let n_u = if need < (n_eff as f64) * h_fine - 1.0e-12 {
            ((need / h_fine).round() as usize).clamp(1, n_eff)
        } else {
            (need / h_fine).round().max(1.0) as usize
        };
        vec![need / (n_u as f64); n_u]
    } else {
        while geom_series_sum(h_fine, max_ratio, n_eff) < need - 1.0e-12 {
            n_eff += 1;
        }
        let r = solve_stretch_ratio(h_fine, n_eff, need, max_ratio);
        let mut w = Vec::with_capacity(n_eff);
        let mut sum = 0.0;
        for k in 0..n_eff {
            let dk = h_fine * r.powi((k + 1) as i32);
            sum += dk;
            w.push(dk);
        }
        if sum > 0.0 {
            let scale = need / sum;
            for v in &mut w {
                *v *= scale;
            }
        }
        w
    };
    if reverse {
        out.reverse();
    }
    out
}

/// Constructs a wall-bounded 1D stretched axis `(centers, widths)` whose interior fluid cells
/// `1..len-1` span `[lo, hi]` with 1 solid-wall ghost cell at index `0` and `len - 1`.
pub fn make_wall_bounded_stretched_axis(
    lo: f64,
    hi: f64,
    fine_lo: f64,
    fine_hi: f64,
    h_fine: f64,
    n_lo: usize,
    n_hi: usize,
    max_ratio: f64,
    snap_face: Option<f64>,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    if !lo.is_finite() || !hi.is_finite() || lo >= hi {
        return Err(format!(
            "wall-bounded stretched axis requires finite lo < hi (got [{lo}, {hi}])"
        ));
    }
    if !fine_lo.is_finite() || !fine_hi.is_finite() {
        return Err("fine_lo and fine_hi must be finite".to_string());
    }
    if !h_fine.is_finite() || h_fine <= 0.0 {
        return Err(format!("h_fine must be finite and positive (got {h_fine})"));
    }
    if !max_ratio.is_finite() || max_ratio < 1.0 {
        return Err(format!(
            "max_ratio must be finite and >= 1.0 (got {max_ratio})"
        ));
    }
    if let Some(sf) = snap_face
        && !sf.is_finite()
    {
        return Err(format!("snap_face must be finite (got {sf})"));
    }

    let fl = fine_lo.clamp(lo, hi);
    let fh = fine_hi.clamp(fl, hi);
    let (fine_lo_adj, fine_hi_adj, w_fine_vec) = if let Some(sf) = snap_face {
        let mut k_lo = ((fl - sf) / h_fine + 1.0e-9).floor() as isize;
        let mut k_hi = ((fh - sf) / h_fine - 1.0e-9).ceil() as isize;
        if k_hi <= k_lo {
            k_hi = k_lo + 1;
        }
        while sf + (k_lo as f64) * h_fine < lo - 1.0e-12 && k_lo < k_hi {
            k_lo += 1;
        }
        while sf + (k_hi as f64) * h_fine > hi + 1.0e-12 && k_hi > k_lo {
            k_hi -= 1;
        }
        if k_hi <= k_lo {
            if sf > lo + 1.0e-12 && sf < hi - 1.0e-12 {
                (lo, hi, vec![sf - lo, hi - sf])
            } else {
                (lo, hi, vec![hi - lo])
            }
        } else {
            let nf = (k_hi - k_lo) as usize;
            (
                sf + (k_lo as f64) * h_fine,
                sf + (k_hi as f64) * h_fine,
                vec![h_fine; nf],
            )
        }
    } else if h_fine >= hi - lo {
        (lo, hi, vec![hi - lo])
    } else {
        let max_nf = (((hi - lo) / h_fine).floor() as usize).max(1);
        let nf = ((((fh - fl) / h_fine).round() as usize).max(1)).min(max_nf);
        let half = 0.5 * (nf as f64) * h_fine;
        let mid = 0.5 * (fl + fh);
        let mut a = mid - half;
        let mut b = mid + half;
        if a < lo {
            b += lo - a;
            a = lo;
        }
        if b > hi {
            a -= b - hi;
            b = hi;
        }
        a = a.max(lo);
        b = b.min(hi);
        (a, b, vec![h_fine; nf])
    };

    let need_lo = (fine_lo_adj - lo).max(0.0);
    let need_hi = (hi - fine_hi_adj).max(0.0);
    let w_lo = build_margin_widths(need_lo, n_lo, h_fine, max_ratio, true);
    let w_hi = build_margin_widths(need_hi, n_hi, h_fine, max_ratio, false);

    let mut w_fl = Vec::with_capacity(w_lo.len() + w_fine_vec.len() + w_hi.len());
    w_fl.extend_from_slice(&w_lo);
    w_fl.extend_from_slice(&w_fine_vec);
    w_fl.extend_from_slice(&w_hi);

    let mut widths = Vec::with_capacity(w_fl.len() + 2);
    widths.push(w_fl[0]);
    widths.extend_from_slice(&w_fl);
    widths.push(*w_fl.last().unwrap());

    let mut face = lo - widths[0];
    let mut centers = Vec::with_capacity(widths.len());
    for &w in &widths {
        centers.push(face + 0.5 * w);
        face += w;
    }
    Ok((centers, widths))
}

// -----------------------------------------------------------------------------
// InterfoamSolver
// -----------------------------------------------------------------------------

/// Pre-allocated scratch buffers for zero-allocation stretched InterFoam time stepping
/// (5-level Exact-Galerkin MG coarse masks + ping-pong grid and optional SST `k-omega` buffers).
pub struct MgScratch {
    dims: [usize; 3],
    s1: Buffer<i32>,
    s2: Buffer<i32>,
    s3: Buffer<i32>,
    s4: Buffer<i32>,
    grid_scratch: Buffer<IfSdfSCell>,
    kw_scratch: Option<Buffer<ifg::Complex>>,
}

impl MgScratch {
    pub fn alloc(rt: &Runtime, dims: [usize; 3]) -> Result<Self, String> {
        Self::alloc_with_sst(rt, dims, true)
    }

    pub fn alloc_with_sst(
        rt: &Runtime,
        dims: [usize; 3],
        with_sst: bool,
    ) -> Result<Self, String> {
        let n_cells = dims[0]
            .checked_mul(dims[1])
            .and_then(|v| v.checked_mul(dims[2]))
            .ok_or_else(|| format!("MgScratch dims overflow: {dims:?}"))?;
        if n_cells == 0 {
            return Err(format!("MgScratch requires non-empty dims, got {dims:?}"));
        }
        let d1 = [dims[0].div_ceil(2), dims[1].div_ceil(2), dims[2].div_ceil(2)];
        let d2 = [d1[0].div_ceil(2), d1[1].div_ceil(2), d1[2].div_ceil(2)];
        let d3 = [d2[0].div_ceil(2), d2[1].div_ceil(2), d2[2].div_ceil(2)];
        let d4 = [d3[0].div_ceil(2), d3[1].div_ceil(2), d3[2].div_ceil(2)];
        let kw_scratch = if with_sst {
            Some(rt.alloc_zeroed(n_cells).map_err(|e| e.to_string())?)
        } else {
            None
        };
        Ok(Self {
            dims,
            s1: rt.alloc_zeroed((d1[0] * d1[1] * d1[2]).max(1)).map_err(|e| e.to_string())?,
            s2: rt.alloc_zeroed((d2[0] * d2[1] * d2[2]).max(1)).map_err(|e| e.to_string())?,
            s3: rt.alloc_zeroed((d3[0] * d3[1] * d3[2]).max(1)).map_err(|e| e.to_string())?,
            s4: rt.alloc_zeroed((d4[0] * d4[1] * d4[2]).max(1)).map_err(|e| e.to_string())?,
            grid_scratch: rt.alloc_zeroed(n_cells).map_err(|e| e.to_string())?,
            kw_scratch,
        })
    }

    pub fn dims(&self) -> [usize; 3] {
        self.dims
    }
}

fn resolve_if_kernel_index(
    desc: *const lam_rt::ffi::LamRustBundleDesc,
    qual_name: &str,
) -> Result<u32, String> {
    let manifest_c = unsafe {
        let d = desc.as_ref().ok_or("null LamRustBundleDesc for interfoam")?;
        if d.manifest_json.is_null() {
            return Err("null manifest_json in interfoam bundle".to_string());
        }
        CStr::from_ptr(d.manifest_json)
    };
    let manifest_str = manifest_c.to_str().map_err(|e| e.to_string())?;
    let val: serde_json::Value = serde_json::from_str(manifest_str).map_err(|e| e.to_string())?;
    val["kernels"][qual_name]["index"]
        .as_u64()
        .and_then(|v| u32::try_from(v).ok())
        .ok_or_else(|| format!("missing kernel index for `{qual_name}` in interfoam manifest"))
}

pub struct InterfoamSolver {
    kernels: ifg::InterfoamKernels,
    bundle: LoadedBundle,
    k_if2_les: u32,
    k_if2_sst: u32,
    k_if3_rhs: u32,
    k_if4_mg: u32,
    k_if4_pcg: u32,
    k_if5_plic: u32,
    k_if5_vel: u32,
}

impl InterfoamSolver {
    pub fn new(rt: &Runtime) -> Result<Self, String> {
        let kernels = ifg::InterfoamKernels::new(rt).map_err(|e| e.to_string())?;
        let desc = unsafe { lam_rust_bundle_interfoam() };
        let bundle = unsafe { rt.load_static_bundle(desc) }.map_err(|e| e.to_string())?;
        let k_if2_les =
            resolve_if_kernel_index(desc, "cfd.interfoam.if2_sdf_stretched_mom_les_predict")?;
        let k_if2_sst =
            resolve_if_kernel_index(desc, "cfd.interfoam.if2_sdf_stretched_mom_sst_predict")?;
        let k_if3_rhs =
            resolve_if_kernel_index(desc, "cfd.interfoam.if3_sdf_stretched_prgh_rhs_init")?;
        let k_if4_mg =
            resolve_if_kernel_index(desc, "cfd.interfoam.if4_sdf_stretched_prgh_mg")?;
        let k_if4_pcg =
            resolve_if_kernel_index(desc, "cfd.interfoam.if4_sdf_stretched_prgh_poisson_pcg")?;
        let k_if5_plic =
            resolve_if_kernel_index(desc, "cfd.interfoam.if5_sdf_stretched_plic_vof_vel_step")?;
        let k_if5_vel =
            resolve_if_kernel_index(desc, "cfd.interfoam.if5_sdf_stretched_vel_correct")?;
        Ok(Self {
            kernels,
            bundle,
            k_if2_les,
            k_if2_sst,
            k_if3_rhs,
            k_if4_mg,
            k_if4_pcg,
            k_if5_plic,
            k_if5_vel,
        })
    }

    pub fn runtime(&self) -> &Runtime {
        self.kernels.runtime()
    }

    pub fn kernels(&self) -> &ifg::InterfoamKernels {
        &self.kernels
    }

    /// Runs an axis-aligned two-phase VOF dam-break / falling-block simulation on a uniform
    /// stretched `IfSdfSCell` grid (`if2_sdf_stretched_mom_les_predict -> if3_sdf_stretched_prgh_rhs_init
    /// -> if4_sdf_stretched_prgh_mg -> if5_sdf_stretched_plic_vof_vel_step`, preceded by
    /// `if4_sdf_stretched_prgh_poisson_pcg` initial pressure equilibration).
    pub fn run_dambreak(
        &self,
        cfg: &DambreakConfig,
    ) -> Result<(InterfoamRolloutSummary, TableArtifact), String> {
        let mut noop = |_snap: InterfoamFrameSnapshot| Ok(());
        let (summary, table, _) = self.run_dambreak_impl(cfg, false, 0, &mut noop)?;
        Ok((summary, table))
    }

    /// Runs `run_dambreak` and also captures the final 3D [`VolumeFieldArtifact`] (`alpha`, `p_rgh`,
    /// `nu_t`, `bc`, `velocity`, `u_mag`, `vorticity_mag`).
    pub fn run_dambreak_with_field(
        &self,
        cfg: &DambreakConfig,
    ) -> Result<(InterfoamRolloutSummary, TableArtifact, VolumeFieldArtifact), String> {
        let mut noop = |_snap: InterfoamFrameSnapshot| Ok(());
        let (summary, table, field) = self.run_dambreak_impl(cfg, true, 0, &mut noop)?;
        Ok((summary, table, field.expect("field requested")))
    }

    /// Runs `run_dambreak`, invoking `on_frame` every `frame_every` steps (and on the final step)
    /// with the full 3D [`VolumeFieldArtifact`] and extracted free-surface [`WaveFieldArtifact`].
    pub fn run_dambreak_with_frames<F>(
        &self,
        cfg: &DambreakConfig,
        frame_every: usize,
        mut on_frame: F,
    ) -> Result<(InterfoamRolloutSummary, TableArtifact, VolumeFieldArtifact), String>
    where
        F: FnMut(InterfoamFrameSnapshot) -> Result<(), String>,
    {
        let stride = frame_every.max(1);
        let (summary, table, field) = self.run_dambreak_impl(cfg, true, stride, &mut on_frame)?;
        Ok((summary, table, field.expect("field requested")))
    }

    fn run_dambreak_impl<F>(
        &self,
        cfg: &DambreakConfig,
        capture_field: bool,
        frame_every: usize,
        on_frame: &mut F,
    ) -> Result<(InterfoamRolloutSummary, TableArtifact, Option<VolumeFieldArtifact>), String>
    where
        F: FnMut(InterfoamFrameSnapshot) -> Result<(), String>,
    {
        if !cfg.dx.is_finite() || cfg.dx <= 0.0 {
            return Err(format!("dambreak `dx` must be finite and positive (got {})", cfg.dx));
        }
        if let Some(d) = cfg.dt
            && (!d.is_finite() || d <= 0.0)
        {
            return Err(format!("dambreak `dt` must be finite and positive (got {d})"));
        }
        let rt = self.runtime();
        let (dims, dx, dt, init_cells) = match cfg.preset {
            DambreakPreset::FallingBlock => {
                let dx = cfg.dx;
                let dt = cfg.dt.unwrap_or(0.002);
                let dims = [4usize, 1usize, 6usize];
                let dxyz = ifg::Vec3 {
                    x: dx as f32,
                    y: dx as f32,
                    z: dx as f32,
                };
                let mut cells = Vec::with_capacity(24);
                for ix in 0..4 {
                    for _iy in 0..1 {
                        for iz in 0..6 {
                            let bc = if iz == 0 { -1.0 } else { 0.0 };
                            let alpha = if (1..=2).contains(&ix) && (3..=4).contains(&iz) {
                                1.0
                            } else {
                                0.0
                            };
                            let gz = GRAV * ((iz as f64) + 0.5) * dx;
                            cells.push(IfSdfSCell {
                                _1: make_sdf_cell(
                                    alpha,
                                    0.0,
                                    gz,
                                    bc,
                                    10.0,
                                    0.0,
                                    [0.0; 3],
                                    0.0,
                                    [1.0; 3],
                                ),
                                _2: dxyz,
                            });
                        }
                    }
                }
                (dims, dx, dt, cells)
            }
            DambreakPreset::Marin => {
                let dx = cfg.dx.max(0.01);
                let dt = cfg.dt.unwrap_or(0.06 * dx);
                let nx = ((3.22 / dx).round() as usize).max(16) + 2;
                let ny = ((1.00 / dx).round() as usize).max(4) + 2;
                let nz = ((1.00 / dx).round() as usize).max(8) + 2;
                let dims = [nx, ny, nz];
                let dxyz = ifg::Vec3 {
                    x: dx as f32,
                    y: dx as f32,
                    z: dx as f32,
                };
                let is_box_at = |ix: usize, iy: usize, iz: usize| -> bool {
                    if ix == 0 || ix >= nx - 1 || iy == 0 || iy >= ny - 1 || iz == 0 || iz >= nz - 1
                    {
                        return false;
                    }
                    let x = ((ix as f64) - 0.5) * dx;
                    let y = ((iy as f64) - 0.5) * dx;
                    let z = ((iz as f64) - 0.5) * dx;
                    (2.3955..=2.5565).contains(&x) && (y - 0.50).abs() <= 0.2015 && z <= 0.161
                };
                // Compute voxel-snapped box faces `[x_lo, x_hi] x [y_lo, y_hi] x (-inf, z_hi]` so
                // `phi = 0` coincides exactly with the closed box faces (`phi = +0.5*dx` in adjacent
                // fluid cells, `phi <= -0.5*dx` in box cells) for exact GCIBM mirroring & Spalding y_ref.
                let (mut ix_min, mut ix_max) = (usize::MAX, 0usize);
                let (mut iy_min, mut iy_max) = (usize::MAX, 0usize);
                let mut iz_max = 0usize;
                for ix in 1..nx.saturating_sub(1) {
                    for iy in 1..ny.saturating_sub(1) {
                        for iz in 1..nz.saturating_sub(1) {
                            if is_box_at(ix, iy, iz) {
                                ix_min = ix_min.min(ix);
                                ix_max = ix_max.max(ix);
                                iy_min = iy_min.min(iy);
                                iy_max = iy_max.max(iy);
                                iz_max = iz_max.max(iz);
                            }
                        }
                    }
                }
                let has_box = ix_min <= ix_max && iy_min <= iy_max && iz_max >= 1;
                let (box_x_lo, box_x_hi) = if has_box {
                    (((ix_min as f64) - 1.0) * dx, (ix_max as f64) * dx)
                } else {
                    (0.0, 0.0)
                };
                let (box_y_lo, box_y_hi) = if has_box {
                    (((iy_min as f64) - 1.0) * dx, (iy_max as f64) * dx)
                } else {
                    (0.0, 0.0)
                };
                let box_z_hi = (iz_max as f64) * dx;
                let box_sdf = |x: f64, y: f64, z: f64| -> f64 {
                    if !has_box {
                        return 10.0;
                    }
                    let qx = (box_x_lo - x).max(x - box_x_hi);
                    let qy = (box_y_lo - y).max(y - box_y_hi);
                    let qz = z - box_z_hi;
                    if qx > 0.0 || qy > 0.0 || qz > 0.0 {
                        (qx.max(0.0).powi(2) + qy.max(0.0).powi(2) + qz.max(0.0).powi(2)).sqrt()
                    } else {
                        qx.max(qy).max(qz)
                    }
                };
                let mut cells = Vec::with_capacity(nx * ny * nz);
                for ix in 0..nx {
                    let x = ((ix as f64) - 0.5) * dx;
                    for iy in 0..ny {
                        let y = ((iy as f64) - 0.5) * dx;
                        for iz in 0..nz {
                            let z = ((iz as f64) - 0.5) * dx;
                            let is_tank_wall =
                                ix == 0 || ix == nx - 1 || iy == 0 || iy == ny - 1 || iz == 0;
                            let is_atm = !is_tank_wall && iz == nz - 1;
                            let is_box = is_box_at(ix, iy, iz);
                            let bc = if is_tank_wall {
                                -1.0
                            } else if is_atm {
                                -2.0
                            } else {
                                0.0
                            };
                            let phi = box_sdf(x, y, z);
                            let (chi, open) = if is_box {
                                (1.0, [0.0, 0.0, 0.0])
                            } else {
                                let ox = if is_box_at(ix + 1, iy, iz) { 0.0 } else { 1.0 };
                                let oy = if is_box_at(ix, iy + 1, iz) { 0.0 } else { 1.0 };
                                let oz = if is_box_at(ix, iy, iz + 1) { 0.0 } else { 1.0 };
                                (0.0, [ox, oy, oz])
                            };
                            let alpha = if bc == 0.0 && !is_box && x <= 1.228 && z <= 0.55 {
                                1.0
                            } else {
                                0.0
                            };
                            let gz = GRAV * z;
                            cells.push(IfSdfSCell {
                                _1: make_sdf_cell(
                                    alpha,
                                    0.0,
                                    gz,
                                    bc,
                                    phi,
                                    chi,
                                    [0.0; 3],
                                    0.0,
                                    open,
                                ),
                                _2: dxyz,
                            });
                        }
                    }
                }
                (dims, dx, dt, cells)
            }
        };

        let dims_raw = pack_dims(dims);
        let if_cfg = pack_if_cfg(dt, dx, 0.0, 1.0, 0.78, 0.58);
        let mut mg = MgScratch::alloc_with_sst(rt, dims, false)?;

        let mut grid = rt.buffer_from_slice(&init_cells).map_err(|e| e.to_string())?;
        // Equilibrate starting non-hydrostatic pressure via 8-level MG-PCG.
        grid = self
            .kernels
            .if3_sdf_stretched_prgh_rhs_init(&grid, dims_raw, if_cfg)
            .map_err(|e| e.to_string())?;
        grid = self
            .kernels
            .if4_sdf_stretched_prgh_poisson_pcg(&grid, dims_raw, if_cfg)
            .map_err(|e| e.to_string())?;

        let f0 = self.read_stretched_forces(&grid, dims_raw, if_cfg)?;
        let mut rows: Vec<Vec<f64>> = Vec::new();
        let mut push_row = |step: usize, fd: InterfoamForceDiag, cd: InterfoamCflDiag| {
            rows.push(vec![
                step as f64,
                (step as f64) * dt,
                fd.water_vol_m3,
                fd.kinetic_energy_j,
                fd.px_kg_mps,
                fd.pz_kg_mps,
                fd.fx_n,
                fd.fz_n,
                cd.max_courant,
            ]);
        };
        let c0 = compute_stretched_cfl(&grid, dt);
        push_row(0, f0, c0);

        let stride = cfg.diag_every.max(1);
        let mut f_last = f0;
        let mut max_co = c0.max_courant;
        let mut vel_clips = c0.vel_clip_hits;
        let mut vof_clips = c0.vof_clip_hits;

        let [nx, ny, nz] = dims;
        let x_off = match cfg.preset {
            DambreakPreset::Marin => -0.5 * dx,
            DambreakPreset::FallingBlock => 0.5 * dx,
        };
        let xs_axis: Vec<f64> = (0..nx).map(|i| x_off + (i as f64) * dx).collect();
        let ys_axis: Vec<f64> = (0..ny).map(|j| x_off + (j as f64) * dx).collect();
        let zs_axis: Vec<f64> = (0..nz).map(|k| x_off + (k as f64) * dx).collect();
        let extract_field = |g: &Buffer<IfSdfSCell>| -> VolumeFieldArtifact {
            let cells = g.to_vec();
            let mut vf = unpack_sdf_volume_field(
                "interfoam_dambreak",
                xs_axis.clone(),
                ys_axis.clone(),
                zs_axis.clone(),
                cells.iter().map(|sc| &sc._1),
            );
            vf.compute_derived_velocity_fields();
            vf
        };

        let mut last_captured_field: Option<VolumeFieldArtifact> = None;
        let mut emit_frame = |step: usize, g: &Buffer<IfSdfSCell>| -> Result<(), String> {
            let vf = extract_field(g);
            let wf = vf.extract_wave_field(0.0, false).ok();
            if capture_field && step == cfg.steps {
                last_captured_field = Some(vf.clone());
            }
            on_frame(InterfoamFrameSnapshot {
                step,
                t_s: (step as f64) * dt,
                z_ref: 0.0,
                field: vf,
                wave: wf,
            })
        };
        if frame_every > 0 && cfg.steps == 0 {
            emit_frame(0, &grid)?;
        }

        for step in 1..=cfg.steps {
            self.step_stretched_sdf(
                &mut grid,
                None,
                dims_raw,
                if_cfg,
                &mut mg,
                InterfoamTurbulence::Les,
                InterfoamPressureSolver::Mg5,
                InterfoamVofScheme::MycPlic,
            )?;

            if step % stride == 0 || step == cfg.steps {
                f_last = self.read_stretched_forces(&grid, dims_raw, if_cfg)?;
                let cd = compute_stretched_cfl(&grid, dt);
                max_co = max_co.max(cd.max_courant);
                vel_clips += cd.vel_clip_hits;
                vof_clips += cd.vof_clip_hits;
                push_row(step, f_last, cd);
            }
            if frame_every > 0 && (step % frame_every == 0 || step == cfg.steps) {
                emit_frame(step, &grid)?;
            }
        }

        let summary = build_rollout_summary(
            rt, dims, false, cfg.steps, dt, dx, f0, f_last, f0.fz_n, max_co, vel_clips, vof_clips,
        );
        let mut tbl_sum = BTreeMap::new();
        tbl_sum.insert("vol_drift_pct".into(), summary.vol_drift_pct);
        tbl_sum.insert("final_fx_n".into(), summary.final_fx_n);
        tbl_sum.insert("final_pz_kg_mps".into(), summary.final_pz_kg_mps);
        let table = TableArtifact {
            title: "interfoam_dambreak".to_string(),
            columns: vec![
                "step".into(),
                "t_s".into(),
                "water_vol_m3".into(),
                "ke_j".into(),
                "px_kg_mps".into(),
                "pz_kg_mps".into(),
                "fx_n".into(),
                "fz_n".into(),
                "max_co".into(),
            ],
            units: vec![
                "-".into(),
                "s".into(),
                "m^3".into(),
                "J".into(),
                "kg*m/s".into(),
                "kg*m/s".into(),
                "N".into(),
                "N".into(),
                "-".into(),
            ],
            rows,
            summary: tbl_sum,
        };
        let field = if capture_field {
            Some(match last_captured_field {
                Some(vf) => vf,
                None => extract_field(&grid),
            })
        } else {
            None
        };
        Ok((summary, table, field))
    }

    /// Runs a sharp-GCIBM SDF two-phase towing-tank simulation (`if0_sdf_{stretched_,}two_level_*` +
    /// `k-omega SST` / LES + 5-level MG / MG-PCG + MYC-PLIC).
    pub fn run_sdf_towing_tank(
        &self,
        body: &InterfoamBodyKind,
        cfg: &SdfTowingTankConfig,
    ) -> Result<(InterfoamRolloutSummary, TableArtifact), String> {
        let mut noop = |_snap: InterfoamFrameSnapshot| Ok(());
        let (summary, table, _) = self.run_sdf_towing_tank_impl(body, cfg, false, 0, &mut noop)?;
        Ok((summary, table))
    }

    /// Runs `run_sdf_towing_tank` and also captures the final 3D [`VolumeFieldArtifact`] on the
    /// exact uniform or stretched rectilinear grid.
    pub fn run_sdf_towing_tank_with_field(
        &self,
        body: &InterfoamBodyKind,
        cfg: &SdfTowingTankConfig,
    ) -> Result<(InterfoamRolloutSummary, TableArtifact, VolumeFieldArtifact), String> {
        let mut noop = |_snap: InterfoamFrameSnapshot| Ok(());
        let (summary, table, field) = self.run_sdf_towing_tank_impl(body, cfg, true, 0, &mut noop)?;
        Ok((summary, table, field.expect("field requested")))
    }

    /// Runs `run_sdf_towing_tank` (uniform or stretched), invoking `on_frame` every `frame_every`
    /// steps (and on the final step) with the 3D [`VolumeFieldArtifact`] and free-surface
    /// [`WaveFieldArtifact`] (when free-surface VOF is active).
    pub fn run_sdf_towing_tank_with_frames<F>(
        &self,
        body: &InterfoamBodyKind,
        cfg: &SdfTowingTankConfig,
        frame_every: usize,
        mut on_frame: F,
    ) -> Result<(InterfoamRolloutSummary, TableArtifact, VolumeFieldArtifact), String>
    where
        F: FnMut(InterfoamFrameSnapshot) -> Result<(), String>,
    {
        let stride = frame_every.max(1);
        let (summary, table, field) =
            self.run_sdf_towing_tank_impl(body, cfg, true, stride, &mut on_frame)?;
        Ok((summary, table, field.expect("field requested")))
    }

    fn run_sdf_towing_tank_impl<F>(
        &self,
        body: &InterfoamBodyKind,
        cfg: &SdfTowingTankConfig,
        capture_field: bool,
        frame_every: usize,
        on_frame: &mut F,
    ) -> Result<(InterfoamRolloutSummary, TableArtifact, Option<VolumeFieldArtifact>), String>
    where
        F: FnMut(InterfoamFrameSnapshot) -> Result<(), String>,
    {
        if !cfg.dx.is_finite() || cfg.dx <= 0.0 {
            return Err(format!("towing-tank `dx` must be finite and positive (got {})", cfg.dx));
        }
        if !cfg.dt.is_finite() || cfg.dt <= 0.0 {
            return Err(format!("towing-tank `dt` must be finite and positive (got {})", cfg.dt));
        }
        if !cfg.u_inf.is_finite() || !cfg.z_ref.is_finite() {
            return Err("towing-tank `u_inf` and `z_ref` must be finite".to_string());
        }
        if cfg.dims[0] < 2 || cfg.dims[1] < 1 || cfg.dims[2] < 2 {
            return Err(format!("invalid towing-tank dims {:?}", cfg.dims));
        }
        let rt = self.runtime();
        let [nx0, ny0, nz0] = cfg.dims;
        let sgrid = if cfg.stretched {
            let lx = (nx0 as f64) * cfg.dx;
            let ly = (ny0 as f64) * cfg.dx;
            let lz = (nz0 as f64) * cfg.dx;
            let [x0, y0, z0] = cfg.grid_origin;
            let (cx, wx) = make_stretched_axis(
                nx0,
                x0 + 0.25 * lx,
                x0 + 0.70 * lx,
                cfg.dx,
                x0 - 0.35 * lx,
                x0 + 1.55 * lx,
                None,
                1.14,
                None,
            )?;
            let (cy, wy) = if y0 >= -1.5 * cfg.dx {
                // Ceiling-mounted `y = 0` water-tunnel tank (e.g. `amc-naca0009` with `grid_origin[1] = -dx`,
                // `cap_min = false`): keep interior fluid strictly in `y > 0` with 1 ghost wall cell at `iy = 0`.
                let y_lo = (y0 + cfg.dx).max(0.0);
                let y_hi = (y_lo + 1.35 * ly).max(y_lo + 4.0 * cfg.dx);
                let fine_hi = (y_lo + 0.70 * ly).clamp(y_lo + cfg.dx, y_hi);
                let n_hi = (ny0.saturating_sub(2) / 3).max(2);
                make_wall_bounded_stretched_axis(
                    y_lo,
                    y_hi,
                    y_lo,
                    fine_hi,
                    cfg.dx,
                    0,
                    n_hi,
                    1.14,
                    Some(y_lo),
                )?
            } else {
                make_stretched_axis(
                    ny0,
                    y0 + 0.30 * ly,
                    y0 + 0.70 * ly,
                    cfg.dx,
                    y0 - 0.35 * ly,
                    y0 + 1.35 * ly,
                    None,
                    1.14,
                    Some(0.0),
                )?
            };
            let (cz, wz) = make_stretched_axis(
                nz0,
                cfg.z_ref - 0.30 * lz,
                cfg.z_ref + 0.15 * lz,
                cfg.dx,
                z0 - 0.25 * lz,
                z0 + 1.25 * lz,
                None,
                1.12,
                Some(cfg.z_ref),
            )?;
            StretchedGrid3D { cx, wx, cy, wy, cz, wz }
        } else {
            StretchedGrid3D::uniform(cfg.dims, cfg.grid_origin, cfg.dx)
        };

        let dims = sgrid.dims();
        let [nx, ny, nz] = dims;
        let n_cells = nx * ny * nz;
        let dims_raw = pack_dims(dims);
        let dx_ref = sgrid.min_width();
        let closed_submerged = matches!(cfg.vof_scheme, InterfoamVofScheme::SinglePhaseFrozen);
        let if_cfg = pack_if_cfg(cfg.dt, dx_ref, cfg.u_inf, 1.0, 0.78, 0.58);
        let mut mg = MgScratch::alloc_with_sst(
            rt,
            dims,
            matches!(cfg.turbulence, InterfoamTurbulence::Sst),
        )?;

        let (xs_axis, ys_axis, zs_axis) = (sgrid.cx.clone(), sgrid.cy.clone(), sgrid.cz.clone());

        let sp_in = (nx / 10).clamp(2, 10);
        let sp_out = (nx / 7).clamp(3, 14);
        let cell_at = |ix: usize, iy: usize, iz: usize| -> IfSdfCell {
            let sp = sponge_weight_x(ix, nx, sp_in, sp_out);
            let y_wall = ny >= 3 && (iy == 0 || iy == ny - 1);
            let z = zs_axis[iz];
            let dz = sgrid.wz[iz];
            let gz = GRAV * (z - cfg.z_ref);
            let bc = if iz == 0 || y_wall {
                -1.0
            } else if iz == nz - 1 && !closed_submerged {
                -2.0
            } else if iz == nz - 1 {
                -1.0
            } else {
                sp
            };
            let is_fl = bc > -0.5;
            let is_atm = bc < -1.75;
            let alpha = if !is_fl {
                0.0
            } else if closed_submerged {
                1.0
            } else {
                ((cfg.z_ref - z) / dz.max(1.0e-6) + 0.5).clamp(0.0, 1.0)
            };
            let u0 = if is_fl || is_atm { cfg.u_inf } else { 0.0 };
            let nu_t = if is_fl { 1.0e-5 } else { 0.0 };
            make_sdf_cell(alpha, nu_t, gz, bc, 10.0, 0.0, [u0, 0.0, 0.0], 0.0, [1.0, 1.0, 1.0])
        };

        let init_cells = build_stretched_cells(dims, &sgrid, cell_at);
        let mut grid = self.bake_stretched_sdf_geom(&init_cells, &sgrid, 0.0, body, &cfg.pose)?;
        grid = zero_solid_vel(rt, &grid)?;

        // Measure exact calm-water hydrostatic buoyancy at rest (`u = 0`).
        let rest_grid = zero_all_vel(rt, &grid)?;
        let f_rest = self.read_stretched_forces(&rest_grid, dims_raw, if_cfg)?;
        let f0 = self.read_stretched_forces(&grid, dims_raw, if_cfg)?;
        let c0 = compute_stretched_cfl(&grid, cfg.dt);
        let mut kw: Option<Buffer<ifg::Complex>> = if matches!(cfg.turbulence, InterfoamTurbulence::Sst)
        {
            Some(rt.alloc_zeroed(n_cells).map_err(|e| e.to_string())?)
        } else {
            None
        };

        let mut cols = Vec::new();
        push_towing_row(&mut cols, 0, cfg.dt, f0, c0, f_rest.fz_n);

        let stride = cfg.diag_every.max(1);
        let mut f_last = f0;
        let mut max_co = c0.max_courant;
        let mut vel_clips = c0.vel_clip_hits;
        let mut vof_clips = c0.vof_clip_hits;
        let label = if cfg.stretched {
            "interfoam_sdf_stretched_towing_tank"
        } else {
            "interfoam_sdf_towing_tank"
        };
        let extract_field = |g: &Buffer<IfSdfSCell>| -> VolumeFieldArtifact {
            let cells = g.to_vec();
            let mut vf = unpack_sdf_volume_field(
                label,
                xs_axis.clone(),
                ys_axis.clone(),
                zs_axis.clone(),
                cells.iter().map(|sc| &sc._1),
            );
            vf.compute_derived_velocity_fields();
            vf
        };

        let mut last_captured_field: Option<VolumeFieldArtifact> = None;
        let mut emit_frame = |step: usize, g: &Buffer<IfSdfSCell>| -> Result<(), String> {
            let vf = extract_field(g);
            let wf = if closed_submerged {
                None
            } else {
                vf.extract_wave_field(cfg.z_ref, false).ok()
            };
            if capture_field && step == cfg.steps {
                last_captured_field = Some(vf.clone());
            }
            on_frame(InterfoamFrameSnapshot {
                step,
                t_s: (step as f64) * cfg.dt,
                z_ref: cfg.z_ref,
                field: vf,
                wave: wf,
            })
        };

        if frame_every > 0 && cfg.steps == 0 {
            emit_frame(0, &grid)?;
        }

        for step in 1..=cfg.steps {
            self.step_stretched_sdf(
                &mut grid,
                kw.as_mut(),
                dims_raw,
                if_cfg,
                &mut mg,
                cfg.turbulence,
                cfg.pressure_solver,
                cfg.vof_scheme,
            )?;
            if step % stride == 0 || step == cfg.steps {
                f_last = self.read_stretched_forces(&grid, dims_raw, if_cfg)?;
                let cd = compute_stretched_cfl(&grid, cfg.dt);
                max_co = max_co.max(cd.max_courant);
                vel_clips += cd.vel_clip_hits;
                vof_clips += cd.vof_clip_hits;
                push_towing_row(&mut cols, step, cfg.dt, f_last, cd, f_rest.fz_n);
            }
            if frame_every > 0 && (step % frame_every == 0 || step == cfg.steps) {
                emit_frame(step, &grid)?;
            }
        }

        let summary = build_rollout_summary(
            rt,
            dims,
            cfg.stretched,
            cfg.steps,
            cfg.dt,
            dx_ref,
            f0,
            f_last,
            f_rest.fz_n,
            max_co,
            vel_clips,
            vof_clips,
        );
        let table = make_towing_table(label, cols, &summary);
        let field = if capture_field {
            Some(match last_captured_field {
                Some(vf) => vf,
                None => extract_field(&grid),
            })
        } else {
            None
        };
        Ok((summary, table, field))
    }

    /// Sweeps a 3D submerged water-tunnel viscous hydrofoil angle-of-attack polar
    /// (`CL`, `CD = CD_p + CD_v`, `CD + disk`, `CM` about mid-root-chord `y` axis),
    /// matching `scripts/validate_viscous_hydrofoil.py` (`amc0009` vs Zarruk et al. 2014).
    pub fn run_hydrofoil_polar(
        &self,
        cfg: &HydrofoilPolarConfig,
    ) -> Result<(HydrofoilPolarSummary, TableArtifact), String> {
        if !cfg.reynolds.is_finite() || cfg.reynolds <= 0.0 {
            return Err(format!("`reynolds` must be finite and positive (got {})", cfg.reynolds));
        }
        if !cfg.cells_per_chord.is_finite() || cfg.cells_per_chord <= 0.0 {
            return Err(format!(
                "`cells_per_chord` must be finite and positive (got {})",
                cfg.cells_per_chord
            ));
        }
        if !cfg.transits.is_finite() || cfg.transits <= 0.0 {
            return Err(format!("`transits` must be finite and positive (got {})", cfg.transits));
        }
        if cfg.alphas_deg.is_empty() || cfg.alphas_deg.iter().any(|a| !a.is_finite()) {
            return Err("`alphas_deg` must be non-empty with finite values".to_string());
        }
        let rt = self.runtime();
        let is_amc = cfg.custom_foil.is_none()
            && (cfg.preset.eq_ignore_ascii_case("amc-naca0009")
                || cfg.preset.eq_ignore_ascii_case("amc0009"));

        let foil_for_alpha = |alpha_deg: f64| -> Result<SdfFoil3DSpec, String> {
            if let Some(mut f) = cfg.custom_foil {
                let c_root = f.chord_root;
                let a = alpha_deg.to_radians();
                f.mount_origin = [-0.5 * c_root * a.cos(), f.mount_origin[1], 0.5 * c_root * a.sin()];
                f.mount_quat = [(0.5 * a).cos(), 0.0, (0.5 * a).sin(), 0.0];
                return Ok(f);
            }
            match cfg.preset.to_ascii_lowercase().as_str() {
                "amc-naca0009" | "amc0009" => Ok(SdfFoil3DSpec::amc_naca0009(alpha_deg)),
                "helmbold-ar4" => Ok(SdfFoil3DSpec::helmbold_naca0012(4.0, 0.12, alpha_deg)),
                "helmbold-ar6" => Ok(SdfFoil3DSpec::helmbold_naca0012(6.0, 0.12, alpha_deg)),
                other => Err(format!(
                    "unknown hydrofoil preset '{other}'; valid: amc-naca0009, helmbold-ar4, helmbold-ar6"
                )),
            }
        };

        let ref_foil = foil_for_alpha(0.0)?;
        let c_root = ref_foil.chord_root.max(0.02);
        let c_mean = ref_foil.mean_chord().max(0.02);
        let area = ref_foil.planform_area().max(1.0e-6);
        let rho = 1000.0;
        let nu = 1.0e-6; // `muOf(1) / rhoOf(1)` in `stdlib/vof.lam`
        let u_inf = (cfg.reynolds.max(1.0e4) * nu / c_mean).max(0.1);
        let q_s = 0.5 * rho * u_inf * u_inf * area;
        let disk_dcd = if is_amc {
            amc_fairing_disk_dcd(cfg.reynolds)
        } else {
            0.0
        };
        let efd_slice = if is_amc {
            Some(amc_zarruk_efd_polar(cfg.reynolds))
        } else {
            None
        };

        let z_offsets: &[f64] = if cfg.three_z_offsets {
            &[0.0, -1.0 / 3.0, 1.0 / 3.0]
        } else {
            &[0.0]
        };

        let c_cells = cfg.cells_per_chord.clamp(8.0, 160.0);
        let dz_fine = c_mean / c_cells;
        // Real AMC 0.6 m x 0.6 m tunnel cross-section (`y in [0, 0.6]`, `z in [-0.3, +0.3]`).
        let y_hi = (2.0 * ref_foil.span()).max(0.60);
        let z_half = (3.3 * c_mean).max(0.30);

        let mut points = Vec::with_capacity(cfg.alphas_deg.len());
        let (final_dims, dt, sp_in, sp_out, sgrid) = if cfg.stretched {
            let dx_fine = 1.6 * dz_fine;
            let dy_fine = (ref_foil.span() / (0.75 * c_cells).max(6.0)).max(dz_fine);
            let n_x_fine = ((1.25 * c_root) / dx_fine).ceil() as usize;
            let n_x_lo = 12usize;
            let n_x_tot = (n_x_fine + n_x_lo + 16).max(32);
            let (cx, wx) = make_stretched_axis(
                n_x_tot,
                -0.58 * c_root,
                0.65 * c_root,
                dx_fine,
                -2.8 * c_root,
                4.0 * c_root,
                Some(n_x_lo),
                1.15,
                None,
            )?;
            let (cy, wy) = make_wall_bounded_stretched_axis(
                0.0,
                y_hi,
                0.0,
                ref_foil.span() + 3.0 * dy_fine,
                dy_fine,
                0,
                10,
                1.15,
                Some(0.0),
            )?;
            let (cz0, wz) = make_wall_bounded_stretched_axis(
                -z_half,
                z_half,
                -0.25 * c_root,
                0.25 * c_root,
                dz_fine,
                10,
                10,
                1.15,
                Some(0.0),
            )?;
            let sgrid = StretchedGrid3D { cx, wx, cy, wy, cz: cz0, wz };
            let dims = sgrid.dims();
            (dims, 0.35 * dx_fine / u_inf, 8.min(dims[0] / 4).max(2), 10.min(dims[0] / 4).max(2), sgrid)
        } else {
            let dx = dz_fine;
            let nx = (((4.5 * c_root / dx).round() as usize).max(20)).div_ceil(4) * 4;
            let ny = (((ref_foil.span() + 4.0 * dx) / dx).ceil() as usize).max(10) + 2;
            // Full tunnel height (`>= 4.0 * c_root`, matching stretched `2 * z_half = 0.60 m` for AMC),
            // rounded up to a multiple of 16 so all 5 Exact-Galerkin MG levels preserve `z -> -z` symmetry.
            let tunnel_h = (2.0 * z_half).max(4.0 * c_root);
            let nz = (((tunnel_h / dx).round() as usize).max(14) + 2).div_ceil(16) * 16;
            let dims = [nx, ny, nz];
            let origin = [-1.8 * c_root, -dx, -0.5 * (nz as f64) * dx];
            let sgrid = StretchedGrid3D::uniform(dims, origin, dx);
            (dims, 0.35 * dx / u_inf, (nx / 8).clamp(2, 10), (nx / 6).clamp(3, 14), sgrid)
        };
        let [nx, ny, nz] = final_dims;
        let n_cells = nx * ny * nz;
        let n_steps_used = cfg.steps_override.unwrap_or_else(|| {
            ((cfg.transits.max(0.5) * c_root) / (u_inf * dt)).round() as usize
        }).max(1);
        let dims_raw = pack_dims(final_dims);
        let if_cfg = pack_if_cfg(dt, dz_fine, u_inf, 0.0, 0.78, 0.58);
        let mut mg = MgScratch::alloc_with_sst(
            rt,
            final_dims,
            matches!(cfg.turbulence, InterfoamTurbulence::Sst),
        )?;

        let polar_cell_at = |ix: usize, iy: usize, iz: usize| -> IfSdfCell {
            let sp = sponge_weight_x(ix, nx, sp_in, sp_out);
            let bc = if iy == 0 || iy == ny - 1 || iz == 0 || iz == nz - 1 {
                -1.0
            } else {
                sp
            };
            let fl = if bc > -0.5 { 1.0 } else { 0.0 };
            make_sdf_cell(fl, 1.0e-5 * fl, -1.0e-3, bc, 10.0, 0.0, [u_inf * fl, 0.0, 0.0], 0.0, [1.0, 1.0, 1.0])
        };
        let base_cells = build_stretched_cells([nx, ny, nz], &sgrid, polar_cell_at);

        for &alpha in &cfg.alphas_deg {
            let foil = foil_for_alpha(alpha)?;
            let body = InterfoamBodyKind::Craft {
                brick: None,
                foils: vec![foil],
            };
            let mut cl_sum = 0.0;
            let mut cd_sum = 0.0;
            let mut cdv_sum = 0.0;
            let mut cm_sum = 0.0;

            for &z_off in z_offsets {
                let z_shift = z_off * dz_fine;
                let mut grid = self.bake_stretched_sdf_geom(
                    &base_cells,
                    &sgrid,
                    z_shift,
                    &body,
                    &SdfPoseSpec::default(),
                )?;
                grid = zero_solid_vel(rt, &grid)?;
                let mut kw: Option<Buffer<ifg::Complex>> =
                    if matches!(cfg.turbulence, InterfoamTurbulence::Sst) {
                        Some(rt.alloc_zeroed(n_cells).map_err(|e| e.to_string())?)
                    } else {
                        None
                    };
                self.step_stretched_sdf_n(
                    &mut grid,
                    kw.as_mut(),
                    dims_raw,
                    if_cfg,
                    &mut mg,
                    cfg.turbulence,
                    InterfoamPressureSolver::Mg5,
                    InterfoamVofScheme::SinglePhaseFrozen,
                    n_steps_used,
                )?;
                let fd = self.read_stretched_forces(&grid, dims_raw, if_cfg)?;
                let cz_shifted: Vec<f64> = sgrid.cz.iter().map(|&z| z + z_shift).collect();
                let (my, fx_v, _fz_v) = self.eval_stretched_pressure_moment_y(
                    &grid,
                    final_dims,
                    dims_raw,
                    if_cfg,
                    &sgrid.cx,
                    &cz_shifted,
                )?;
                cl_sum += fd.fz_n / q_s;
                cd_sum += fd.fx_n / q_s;
                cdv_sum += fx_v / q_s;
                cm_sum += my / (q_s * c_mean);
            }

            let inv_n = 1.0 / (z_offsets.len() as f64);
            points.push(build_polar_point(
                alpha,
                cl_sum * inv_n,
                cd_sum * inv_n,
                cdv_sum * inv_n,
                cm_sum * inv_n,
                disk_dcd,
                efd_slice,
            ));
        }

        let include_efd = is_amc
            && !points.is_empty()
            && points.iter().all(|p| {
                p.cl_efd.is_some_and(f64::is_finite)
                    && p.cd_efd.is_some_and(f64::is_finite)
                    && p.cm_efd.is_some_and(f64::is_finite)
            });
        let mut col_order = vec![
            "alpha_deg".to_string(),
            "cl".to_string(),
            "cd".to_string(),
            "cd_pressure".to_string(),
            "cd_viscous".to_string(),
            "cd_plus_disk".to_string(),
            "cm".to_string(),
            "l_over_d".to_string(),
        ];
        if include_efd {
            col_order.extend([
                "cl_efd".to_string(),
                "cd_efd".to_string(),
                "cm_efd".to_string(),
            ]);
        }
        let mut rows = Vec::with_capacity(points.len());
        for p in &points {
            let mut row = vec![
                p.alpha_deg,
                p.cl,
                p.cd,
                p.cd_pressure,
                p.cd_viscous,
                p.cd_plus_disk,
                p.cm,
                p.l_over_d,
            ];
            if include_efd {
                row.push(p.cl_efd.unwrap());
                row.push(p.cd_efd.unwrap());
                row.push(p.cm_efd.unwrap());
            }
            rows.push(row);
        }
        let mut tbl_sum = BTreeMap::new();
        tbl_sum.insert("reynolds".into(), cfg.reynolds);
        tbl_sum.insert("disk_dcd".into(), disk_dcd);
        let units = vec!["-".to_string(); col_order.len()];
        let table = TableArtifact {
            title: "interfoam_hydrofoil_polar".to_string(),
            columns: col_order,
            units,
            rows,
            summary: tbl_sum,
        };
        let summary = HydrofoilPolarSummary {
            backend: rt.backend().to_string(),
            device_name: rt.device_name().to_string(),
            preset: cfg.preset.clone(),
            reynolds: cfg.reynolds,
            u_inf_mps: u_inf,
            c_mean_m: c_mean,
            planform_area_m2: area,
            dims: final_dims,
            stretched: cfg.stretched,
            steps_per_alpha: n_steps_used,
            disk_dcd,
            points,
        };
        Ok((summary, table))
    }

    pub fn bake_stretched_sdf_geom(
        &self,
        base_cells: &[IfSdfSCell],
        sgrid: &StretchedGrid3D,
        z_shift: f64,
        body: &InterfoamBodyKind,
        pose: &SdfPoseSpec,
    ) -> Result<Buffer<IfSdfSCell>, String> {
        let rt = self.runtime();
        let grid_in = rt.buffer_from_slice(base_cells).map_err(|e| e.to_string())?;
        let pos_vec = sgrid.cell_centers_vec3(z_shift);
        let pos_buf = rt.buffer_from_slice(&pos_vec).map_err(|e| e.to_string())?;
        let dims_raw = pack_dims(sgrid.dims());
        let (pool, slots, coarse, bdims, bgeom, foils_opt) = upload_if_body(rt, body)?;
        match foils_opt {
            Some(foils) if !foils.is_empty() => self
                .kernels
                .if0_sdf_stretched_two_level_craft_geom(
                    &grid_in,
                    &pos_buf,
                    &pool,
                    &slots,
                    &coarse,
                    bdims,
                    bgeom,
                    pose.to_interfoam(),
                    pack_interfoam_foils(foils),
                    dims_raw,
                    0.65,
                )
                .map_err(|e| e.to_string()),
            _ => self
                .kernels
                .if0_sdf_stretched_two_level_geom(
                    &grid_in,
                    &pos_buf,
                    &pool,
                    &slots,
                    &coarse,
                    bdims,
                    bgeom,
                    pose.to_interfoam(),
                    dims_raw,
                    0.65,
                )
                .map_err(|e| e.to_string()),
        }
    }

    /// Executes one full stretched-grid InterFoam PIMPLE step (`if2 -> if3 -> if4 -> if5`)
    /// ping-ponging `grid` against `mg.grid_scratch` (and `kw` against `mg.kw_scratch` for SST)
    /// with zero per-step GPU buffer allocations.
    ///
    /// All buffers (`grid`, `kw`, `mg`) must have been allocated on `self.runtime()` for the exact
    /// 3D dimensions in `dims_raw`.
    #[allow(clippy::too_many_arguments)]
    pub fn step_stretched_sdf(
        &self,
        grid: &mut Buffer<IfSdfSCell>,
        kw: Option<&mut Buffer<ifg::Complex>>,
        dims_raw: IfDims,
        if_cfg: IfCfg,
        mg: &mut MgScratch,
        turbulence: InterfoamTurbulence,
        pressure_solver: InterfoamPressureSolver,
        vof_scheme: InterfoamVofScheme,
    ) -> Result<(), String> {
        self.step_stretched_sdf_n(
            grid,
            kw,
            dims_raw,
            if_cfg,
            mg,
            turbulence,
            pressure_solver,
            vof_scheme,
            1,
        )
    }

    /// Executes `steps` stretched-grid InterFoam PIMPLE steps (`if2 -> if3 -> if4 -> if5`) with
    /// zero per-step GPU buffer allocations and per-step macOS autorelease pool draining.
    ///
    /// All buffers (`grid`, `kw`, `mg`) must have been allocated on `self.runtime()` for the exact
    /// 3D dimensions in `dims_raw`.
    #[allow(clippy::too_many_arguments)]
    pub fn step_stretched_sdf_n(
        &self,
        grid: &mut Buffer<IfSdfSCell>,
        mut kw: Option<&mut Buffer<ifg::Complex>>,
        dims_raw: IfDims,
        if_cfg: IfCfg,
        mg: &mut MgScratch,
        turbulence: InterfoamTurbulence,
        pressure_solver: InterfoamPressureSolver,
        vof_scheme: InterfoamVofScheme,
        steps: usize,
    ) -> Result<(), String> {
        let n = grid.len();
        if n == 0 {
            return Err("step_stretched_sdf_n: grid buffer must be non-empty".to_string());
        }
        if dims_raw._1 <= 0 || dims_raw._2._1 <= 0 || dims_raw._2._2 <= 0 {
            return Err(format!(
                "step_stretched_sdf_n: invalid non-positive dims ({}, {}, {})",
                dims_raw._1, dims_raw._2._1, dims_raw._2._2
            ));
        }
        let nx = dims_raw._1 as usize;
        let ny = dims_raw._2._1 as usize;
        let nz = dims_raw._2._2 as usize;
        let expected_n = nx
            .checked_mul(ny)
            .and_then(|v| v.checked_mul(nz))
            .ok_or_else(|| "step_stretched_sdf_n: dims overflow".to_string())?;
        if expected_n != n {
            return Err(format!(
                "step_stretched_sdf_n: dims {nx}x{ny}x{nz}={expected_n} != grid len {n}"
            ));
        }
        if mg.dims != [nx, ny, nz] {
            return Err(format!(
                "step_stretched_sdf_n: MgScratch dims {:?} != grid dims [{nx}, {ny}, {nz}]",
                mg.dims
            ));
        }
        if mg.grid_scratch.len() != n {
            return Err(format!(
                "step_stretched_sdf_n: grid_scratch len {} != grid len {n}",
                mg.grid_scratch.len()
            ));
        }
        let d1 = [nx.div_ceil(2), ny.div_ceil(2), nz.div_ceil(2)];
        let d2 = [d1[0].div_ceil(2), d1[1].div_ceil(2), d1[2].div_ceil(2)];
        let d3 = [d2[0].div_ceil(2), d2[1].div_ceil(2), d2[2].div_ceil(2)];
        let d4 = [d3[0].div_ceil(2), d3[1].div_ceil(2), d3[2].div_ceil(2)];
        let exp_s = [
            (d1[0] * d1[1] * d1[2]).max(1),
            (d2[0] * d2[1] * d2[2]).max(1),
            (d3[0] * d3[1] * d3[2]).max(1),
            (d4[0] * d4[1] * d4[2]).max(1),
        ];
        if mg.s1.len() != exp_s[0]
            || mg.s2.len() != exp_s[1]
            || mg.s3.len() != exp_s[2]
            || mg.s4.len() != exp_s[3]
        {
            return Err(format!(
                "step_stretched_sdf_n: MG coarse buffer lengths [{}, {}, {}, {}] != expected {exp_s:?}",
                mg.s1.len(),
                mg.s2.len(),
                mg.s3.len(),
                mg.s4.len()
            ));
        }
        let dim_n = i32::try_from(n).map_err(|_| format!("step_stretched_sdf_n: N={n} overflow"))?;
        let dims_1 = [dim_n];
        let dims_mg = [
            dim_n,
            i32::try_from(mg.s1.len()).map_err(|_| "s1 len overflow")?,
            i32::try_from(mg.s2.len()).map_err(|_| "s2 len overflow")?,
            i32::try_from(mg.s3.len()).map_err(|_| "s3 len overflow")?,
            i32::try_from(mg.s4.len()).map_err(|_| "s4 len overflow")?,
        ];
        if matches!(turbulence, InterfoamTurbulence::Sst) {
            let kw_buf = kw
                .as_deref()
                .ok_or_else(|| "SST turbulence requires a k-omega buffer".to_string())?;
            if kw_buf.len() != n {
                return Err(format!(
                    "step_stretched_sdf_n: kw len {} != grid len {n}",
                    kw_buf.len()
                ));
            }
            let kw_scr = mg.kw_scratch.as_ref().ok_or_else(|| {
                "SST turbulence requires MgScratch allocated with with_sst=true".to_string()
            })?;
            if kw_scr.len() != n {
                return Err(format!(
                    "step_stretched_sdf_n: kw_scratch len {} != grid len {n}",
                    kw_scr.len()
                ));
            }
        }
        let sc_args: [*const u8; 2] = [
            (&dims_raw as *const IfDims as *const u8),
            (&if_cfg as *const IfCfg as *const u8),
        ];

        for _ in 0..steps {
            let _pool = AutoreleasePool::new();
            // Stage 2: momentum predictor (grid -> grid_scratch)
            match turbulence {
                InterfoamTurbulence::Sst => {
                    let kw_buf = kw.as_deref_mut().expect("validated above");
                    let kw_scr = mg.kw_scratch.as_mut().expect("validated above");
                    unsafe {
                        self.bundle
                            .call_primal(
                                self.k_if2_sst,
                                &dims_1,
                                &[grid.raw(), kw_buf.raw()],
                                &sc_args,
                                &mut [mg.grid_scratch.raw_mut(), kw_scr.raw_mut()],
                                &[],
                            )
                            .map_err(|e| e.to_string())?;
                    }
                    std::mem::swap(grid, &mut mg.grid_scratch);
                    std::mem::swap(kw_buf, kw_scr);
                }
                InterfoamTurbulence::Les => {
                    unsafe {
                        self.bundle
                            .call_primal(
                                self.k_if2_les,
                                &dims_1,
                                &[grid.raw()],
                                &sc_args,
                                &mut [mg.grid_scratch.raw_mut()],
                                &[],
                            )
                            .map_err(|e| e.to_string())?;
                    }
                    std::mem::swap(grid, &mut mg.grid_scratch);
                }
            }
            // Stage 3: p_rgh Poisson RHS
            unsafe {
                self.bundle
                    .call_primal(
                        self.k_if3_rhs,
                        &dims_1,
                        &[grid.raw()],
                        &sc_args,
                        &mut [mg.grid_scratch.raw_mut()],
                        &[],
                    )
                    .map_err(|e| e.to_string())?;
            }
            std::mem::swap(grid, &mut mg.grid_scratch);
            // Stage 4: pressure Poisson solve (5-level MG or 8-level MG-PCG)
            match pressure_solver {
                InterfoamPressureSolver::Mg5 => {
                    unsafe {
                        self.bundle
                            .call_primal(
                                self.k_if4_mg,
                                &dims_mg,
                                &[
                                    grid.raw(),
                                    mg.s1.raw(),
                                    mg.s2.raw(),
                                    mg.s3.raw(),
                                    mg.s4.raw(),
                                ],
                                &sc_args,
                                &mut [mg.grid_scratch.raw_mut()],
                                &[],
                            )
                            .map_err(|e| e.to_string())?;
                    }
                }
                InterfoamPressureSolver::MgPcg8 => {
                    unsafe {
                        self.bundle
                            .call_primal(
                                self.k_if4_pcg,
                                &dims_1,
                                &[grid.raw()],
                                &sc_args,
                                &mut [mg.grid_scratch.raw_mut()],
                                &[],
                            )
                            .map_err(|e| e.to_string())?;
                    }
                }
            }
            std::mem::swap(grid, &mut mg.grid_scratch);
            // Stage 5: MYC-PLIC VOF advection + velocity correction (or single-phase vel correct)
            let k_if5 = match vof_scheme {
                InterfoamVofScheme::MycPlic => self.k_if5_plic,
                InterfoamVofScheme::SinglePhaseFrozen => self.k_if5_vel,
            };
            unsafe {
                self.bundle
                    .call_primal(
                        k_if5,
                        &dims_1,
                        &[grid.raw()],
                        &sc_args,
                        &mut [mg.grid_scratch.raw_mut()],
                        &[],
                    )
                    .map_err(|e| e.to_string())?;
            }
            std::mem::swap(grid, &mut mg.grid_scratch);
        }
        Ok(())
    }

    /// Executes `steps` frozen-VOF initial pressure-projection sweeps (`if3 -> if4_mg -> if5_vel`)
    /// with zero per-step GPU allocations (matching `sched_init` in KCS / stretched hull runners).
    ///
    /// Precondition: `grid` and `mg` must be allocated on `self.runtime()`.
    pub fn project_frozen_vof_n(
        &self,
        grid: &mut Buffer<IfSdfSCell>,
        dims_raw: IfDims,
        if_cfg: IfCfg,
        mg: &mut MgScratch,
        steps: usize,
    ) -> Result<(), String> {
        let n = grid.len();
        if n == 0 {
            return Err("project_frozen_vof_n: grid buffer must be non-empty".to_string());
        }
        if dims_raw._1 <= 0 || dims_raw._2._1 <= 0 || dims_raw._2._2 <= 0 {
            return Err(format!(
                "project_frozen_vof_n: invalid dims ({}, {}, {})",
                dims_raw._1, dims_raw._2._1, dims_raw._2._2
            ));
        }
        let nx = dims_raw._1 as usize;
        let ny = dims_raw._2._1 as usize;
        let nz = dims_raw._2._2 as usize;
        let expected_n = nx
            .checked_mul(ny)
            .and_then(|v| v.checked_mul(nz))
            .ok_or_else(|| "project_frozen_vof_n: dims overflow".to_string())?;
        if expected_n != n || mg.dims != [nx, ny, nz] || mg.grid_scratch.len() != n {
            return Err(format!(
                "project_frozen_vof_n: dims [{nx},{ny},{nz}] mismatch grid/MgScratch"
            ));
        }
        let d1 = [nx.div_ceil(2), ny.div_ceil(2), nz.div_ceil(2)];
        let d2 = [d1[0].div_ceil(2), d1[1].div_ceil(2), d1[2].div_ceil(2)];
        let d3 = [d2[0].div_ceil(2), d2[1].div_ceil(2), d2[2].div_ceil(2)];
        let d4 = [d3[0].div_ceil(2), d3[1].div_ceil(2), d3[2].div_ceil(2)];
        let req_s1 = (d1[0] * d1[1] * d1[2]).max(1);
        let req_s2 = (d2[0] * d2[1] * d2[2]).max(1);
        let req_s3 = (d3[0] * d3[1] * d3[2]).max(1);
        let req_s4 = (d4[0] * d4[1] * d4[2]).max(1);
        if mg.s1.len() != req_s1
            || mg.s2.len() != req_s2
            || mg.s3.len() != req_s3
            || mg.s4.len() != req_s4
        {
            return Err(format!(
                "project_frozen_vof_n: MgScratch coarse buffers [{},{},{},{}] != expected [{req_s1},{req_s2},{req_s3},{req_s4}]",
                mg.s1.len(),
                mg.s2.len(),
                mg.s3.len(),
                mg.s4.len()
            ));
        }
        let dim_n = i32::try_from(n).map_err(|_| "project_frozen_vof_n: N overflow")?;
        let dims_1 = [dim_n];
        let dims_mg = [
            dim_n,
            i32::try_from(mg.s1.len()).map_err(|_| "s1 len overflow")?,
            i32::try_from(mg.s2.len()).map_err(|_| "s2 len overflow")?,
            i32::try_from(mg.s3.len()).map_err(|_| "s3 len overflow")?,
            i32::try_from(mg.s4.len()).map_err(|_| "s4 len overflow")?,
        ];
        let sc_args: [*const u8; 2] = [
            (&dims_raw as *const IfDims as *const u8),
            (&if_cfg as *const IfCfg as *const u8),
        ];
        for _ in 0..steps {
            let _pool = AutoreleasePool::new();
            unsafe {
                self.bundle
                    .call_primal(
                        self.k_if3_rhs,
                        &dims_1,
                        &[grid.raw()],
                        &sc_args,
                        &mut [mg.grid_scratch.raw_mut()],
                        &[],
                    )
                    .map_err(|e| e.to_string())?;
            }
            std::mem::swap(grid, &mut mg.grid_scratch);
            unsafe {
                self.bundle
                    .call_primal(
                        self.k_if4_mg,
                        &dims_mg,
                        &[
                            grid.raw(),
                            mg.s1.raw(),
                            mg.s2.raw(),
                            mg.s3.raw(),
                            mg.s4.raw(),
                        ],
                        &sc_args,
                        &mut [mg.grid_scratch.raw_mut()],
                        &[],
                    )
                    .map_err(|e| e.to_string())?;
            }
            std::mem::swap(grid, &mut mg.grid_scratch);
            unsafe {
                self.bundle
                    .call_primal(
                        self.k_if5_vel,
                        &dims_1,
                        &[grid.raw()],
                        &sc_args,
                        &mut [mg.grid_scratch.raw_mut()],
                        &[],
                    )
                    .map_err(|e| e.to_string())?;
            }
            std::mem::swap(grid, &mut mg.grid_scratch);
        }
        Ok(())
    }

    /// Computes nose-up pressure pitching moment `M_y` [N*m] about `x = z = 0` plus wall-shear-only
    /// `(fx_visc, fz_visc)` [N] on a stretched `IfSdfSCell` grid using native `if6_sdf_stretched_forces_moments`.
    pub fn eval_stretched_pressure_moment_y(
        &self,
        grid: &Buffer<IfSdfSCell>,
        dims: [usize; 3],
        dims_raw: IfDims,
        if_cfg: IfCfg,
        cx: &[f64],
        cz: &[f64],
    ) -> Result<(f64, f64, f64), String> {
        let rt = self.runtime();
        let [nx, ny, nz] = dims;
        let mut pos_vec = Vec::with_capacity(nx * ny * nz);
        for &x in cx.iter().take(nx) {
            let xf = x as f32;
            for _ in 0..ny {
                for &z in cz.iter().take(nz) {
                    pos_vec.push(ifg::Vec3 { x: xf, y: 0.0, z: z as f32 });
                }
            }
        }
        let pos_buf = rt.buffer_from_slice(&pos_vec).map_err(|e| e.to_string())?;
        let x_ref = ifg::Vec3 { x: 0.0, y: 0.0, z: 0.0 };
        eval_pressure_moment_diff(
            rt,
            grid,
            |c| c._1._2._2._1.x = 0.0,
            |g| {
                self.kernels
                    .if6_sdf_stretched_forces_moments(g, &pos_buf, dims_raw, if_cfg, x_ref)
                    .map_err(|e| e.to_string())
            },
        )
    }

    /// Reads the full 6-component force/moment wrench `(fx, fy, fz, mx, my, mz)` about `x_ref`
    /// (including surface wall shear) on a stretched `IfSdfSCell` grid via native
    /// `if6_sdf_stretched_forces_moments`.
    ///
    /// Precondition: `grid` must be allocated on `self.runtime()`.
    pub fn read_stretched_wrench(
        &self,
        grid: &Buffer<IfSdfSCell>,
        sgrid: &StretchedGrid3D,
        z_shift: f64,
        dims: IfDims,
        cfg: IfCfg,
        x_ref: [f64; 3],
    ) -> Result<InterfoamWrenchDiag, String> {
        let n = grid.len();
        if n == 0 {
            return Err("read_stretched_wrench: grid buffer must be non-empty".to_string());
        }
        if dims._1 <= 0 || dims._2._1 <= 0 || dims._2._2 <= 0 {
            return Err(format!(
                "read_stretched_wrench: invalid dims ({}, {}, {})",
                dims._1, dims._2._1, dims._2._2
            ));
        }
        let nx = dims._1 as usize;
        let ny = dims._2._1 as usize;
        let nz = dims._2._2 as usize;
        let expected_n = nx
            .checked_mul(ny)
            .and_then(|v| v.checked_mul(nz))
            .ok_or_else(|| "read_stretched_wrench: dims overflow".to_string())?;
        if expected_n != n {
            return Err(format!(
                "read_stretched_wrench: dims [{nx},{ny},{nz}] ({expected_n}) != grid len {n}"
            ));
        }
        if sgrid.dims() != [nx, ny, nz] {
            return Err(format!(
                "read_stretched_wrench: sgrid dims {:?} != dims [{nx},{ny},{nz}]",
                sgrid.dims()
            ));
        }
        if !z_shift.is_finite() || !x_ref.iter().all(|v| v.is_finite()) {
            return Err("read_stretched_wrench: z_shift and x_ref must be finite".to_string());
        }
        let pos_vec = sgrid.cell_centers_vec3(z_shift);
        if pos_vec.len() != n {
            return Err(format!(
                "read_stretched_wrench: sgrid cell centers {} != grid len {n}",
                pos_vec.len()
            ));
        }
        let pos_buf = self
            .runtime()
            .buffer_from_slice(&pos_vec)
            .map_err(|e| e.to_string())?;
        let xr = ifg::Vec3 {
            x: x_ref[0] as f32,
            y: x_ref[1] as f32,
            z: x_ref[2] as f32,
        };
        let w = self
            .kernels
            .if6_sdf_stretched_forces_moments(grid, &pos_buf, dims, cfg, xr)
            .map_err(|e| e.to_string())?;
        Ok(InterfoamWrenchDiag {
            water_vol_m3: w._1.re as f64,
            kinetic_energy_j: w._1.im as f64,
            fx_n: w._2._1.x as f64,
            fy_n: w._2._1.y as f64,
            fz_n: w._2._1.z as f64,
            mx_nm: w._2._2.x as f64,
            my_nm: w._2._2.y as f64,
            mz_nm: w._2._2.z as f64,
        })
    }

    pub fn read_stretched_forces(
        &self,
        grid: &Buffer<IfSdfSCell>,
        dims: IfDims,
        cfg: IfCfg,
    ) -> Result<InterfoamForceDiag, String> {
        let d = self
            .kernels
            .if6_sdf_stretched_two_phase_forces(grid, dims, cfg)
            .map_err(|e| e.to_string())?;
        Ok(unpack_force_diag(d))
    }
}

fn map_stretched_cells(
    rt: &Runtime,
    grid: &Buffer<IfSdfSCell>,
    mut f: impl FnMut(&mut IfSdfCell),
) -> Result<Buffer<IfSdfSCell>, String> {
    let mut cells = grid.to_vec();
    for sc in &mut cells {
        f(&mut sc._1);
    }
    rt.buffer_from_slice(&cells).map_err(|e| e.to_string())
}

pub fn zero_solid_vel(
    rt: &Runtime,
    grid: &Buffer<IfSdfSCell>,
) -> Result<Buffer<IfSdfSCell>, String> {
    map_stretched_cells(rt, grid, |c| {
        if c._1._2.re <= 0.0 {
            c._1._1._1.im = 0.0;
            c._2._1 = ifg::Vec3 { x: 0.0, y: 0.0, z: 0.0 };
        }
    })
}

pub fn zero_all_vel(
    rt: &Runtime,
    grid: &Buffer<IfSdfSCell>,
) -> Result<Buffer<IfSdfSCell>, String> {
    map_stretched_cells(rt, grid, |c| {
        c._2._1 = ifg::Vec3 { x: 0.0, y: 0.0, z: 0.0 };
    })
}

#[allow(clippy::type_complexity)]
fn upload_if_body<'a>(
    rt: &Runtime,
    body: &'a InterfoamBodyKind,
) -> Result<
    (
        Buffer<f32>,
        Buffer<i32>,
        Buffer<f32>,
        ifg::SdfTwoLevelDims,
        ifg::SdfTwoLevelGeom_lay_F32,
        Option<&'a [SdfFoil3DSpec]>,
    ),
    String,
> {
    match body {
        InterfoamBodyKind::Brick(brick) => {
            let (pool, slots, coarse, bdims, bgeom) = upload_if_brick(rt, brick)?;
            Ok((pool, slots, coarse, bdims, bgeom, None))
        }
        InterfoamBodyKind::Craft { brick, foils } => {
            let fallback;
            let bk = match brick {
                Some(b) => b,
                None => {
                    fallback = far_away_hull_brick();
                    &fallback
                }
            };
            let (pool, slots, coarse, bdims, bgeom) = upload_if_brick(rt, bk)?;
            Ok((pool, slots, coarse, bdims, bgeom, Some(foils.as_slice())))
        }
    }
}

fn eval_pressure_moment_diff<T: Copy + lam_rt::PodValue>(
    rt: &Runtime,
    grid: &Buffer<T>,
    zero_p: impl Fn(&mut T),
    eval: impl Fn(&Buffer<T>) -> Result<IfWrench8, String>,
) -> Result<(f64, f64, f64), String> {
    let w_tot = eval(grid)?;
    // p_rgh = 0 -> pure Spalding wall-shear wrench `(fx_v, fz_v, my_v)`.
    let mut work = grid.to_vec();
    for c in &mut work {
        zero_p(c);
    }
    let g0 = rt.buffer_from_slice(&work).map_err(|e| e.to_string())?;
    let w_visc = eval(&g0)?;
    let my_p = (w_tot._2._2.y - w_visc._2._2.y) as f64;
    Ok((my_p, w_visc._2._1.x as f64, w_visc._2._1.z as f64))
}

#[allow(clippy::too_many_arguments)]
fn build_rollout_summary(
    rt: &Runtime,
    dims: [usize; 3],
    stretched: bool,
    steps: usize,
    dt_s: f64,
    dx_ref_m: f64,
    f0: InterfoamForceDiag,
    f_last: InterfoamForceDiag,
    hydrostatic_fz_n: f64,
    max_courant: f64,
    vel_clip_hits: usize,
    vof_clip_hits: usize,
) -> InterfoamRolloutSummary {
    InterfoamRolloutSummary {
        backend: rt.backend().to_string(),
        device_name: rt.device_name().to_string(),
        dims,
        stretched,
        steps,
        dt_s,
        dx_ref_m,
        initial_water_vol_m3: f0.water_vol_m3,
        final_water_vol_m3: f_last.water_vol_m3,
        vol_drift_pct: 100.0 * (f_last.water_vol_m3 - f0.water_vol_m3).abs()
            / f0.water_vol_m3.max(1.0e-12),
        hydrostatic_fz_n,
        final_fx_n: f_last.fx_n,
        final_fz_n: f_last.fz_n,
        dynamic_lift_n: f_last.fz_n - hydrostatic_fz_n,
        final_ke_j: f_last.kinetic_energy_j,
        final_px_kg_mps: f_last.px_kg_mps,
        final_pz_kg_mps: f_last.pz_kg_mps,
        max_courant,
        vel_clip_hits,
        vof_clip_hits,
    }
}

pub fn build_stretched_cells(
    dims: [usize; 3],
    sg: &StretchedGrid3D,
    cell_at: impl Fn(usize, usize, usize) -> IfSdfCell,
) -> Vec<IfSdfSCell> {
    let [nx, ny, nz] = dims;
    let mut out = Vec::with_capacity(nx * ny * nz);
    for ix in 0..nx {
        for iy in 0..ny {
            for iz in 0..nz {
                out.push(IfSdfSCell {
                    _1: cell_at(ix, iy, iz),
                    _2: ifg::Vec3 {
                        x: sg.wx[ix] as f32,
                        y: sg.wy[iy] as f32,
                        z: sg.wz[iz] as f32,
                    },
                });
            }
        }
    }
    out
}

fn sponge_weight_x(ix: usize, nx: usize, sp_in: usize, sp_out: usize) -> f64 {
    if ix < sp_in {
        (((sp_in - ix) as f64) / (sp_in as f64)).powi(2) * 0.65
    } else if ix >= nx.saturating_sub(sp_out) {
        (((ix - (nx - sp_out) + 1) as f64) / (sp_out as f64)).powi(2) * 0.65
    } else {
        0.0
    }
}

// -----------------------------------------------------------------------------
// Internal Packing & Stretched Foil Rasterization Helpers
// -----------------------------------------------------------------------------

fn unpack_sdf_volume_field<'a>(
    name: &str,
    xs: Vec<f64>,
    ys: Vec<f64>,
    zs: Vec<f64>,
    cells: impl ExactSizeIterator<Item = &'a IfSdfCell>,
) -> VolumeFieldArtifact {
    let n = cells.len();
    let mut alpha = Vec::with_capacity(n);
    let mut nu_t = Vec::with_capacity(n);
    let mut bc = Vec::with_capacity(n);
    let mut phi = Vec::with_capacity(n);
    let mut chi = Vec::with_capacity(n);
    let mut p_rgh = Vec::with_capacity(n);
    let mut velocity = Vec::with_capacity(n);
    for c in cells {
        let a = c._1._1._1.re;
        let bc_v = c._1._1._2.im;
        let phi_v = c._1._2.re;
        alpha.push(a);
        nu_t.push(c._1._1._1.im);
        bc.push(bc_v);
        phi.push(phi_v);
        chi.push(c._1._2.im);
        p_rgh.push(c._2._2._1.x);
        velocity.push([c._2._1.x, c._2._1.y, c._2._1.z]);
    }
    let mut scalars = BTreeMap::new();
    scalars.insert("alpha".to_string(), alpha);
    scalars.insert("p_rgh".to_string(), p_rgh);
    scalars.insert("nu_t".to_string(), nu_t);
    scalars.insert("phi".to_string(), phi);
    scalars.insert("chi".to_string(), chi);
    scalars.insert("bc".to_string(), bc);
    let mut vectors = BTreeMap::new();
    vectors.insert("velocity".to_string(), velocity);
    VolumeFieldArtifact {
        name: name.to_string(),
        xs,
        ys,
        zs,
        scalars,
        vectors,
    }
}

#[allow(clippy::too_many_arguments)]
/// Thin-sheet impermeability face-sealing predicate shared by 2D/3D InterFoam SDF
/// cut-cell builders (`gen_lam_interfoam.sdf_face_openings`).
///
/// Seals the face between `L` and `R` when:
/// 1. Both centers are fluid (`phi_l > 0 && phi_r > 0`) but the sub-cell segment crosses solid (`fc_min <= 0`), or
/// 2. A 1-cell-thin solid layer sits at `L` or `R` and the nearer fluid neighbor must be sealed (with `eps_tie` tie-breaker).
#[inline]
pub fn thin_sheet_face_sealed(
    phi_ll: f64,
    phi_l: f64,
    phi_r: f64,
    phi_rr: f64,
    fc_min: f64,
    eps_tie: f64,
) -> bool {
    let thin_between = phi_l > 0.0 && phi_r > 0.0 && fc_min <= 0.0;
    let thin_at_l = phi_l <= 0.0 && phi_ll > 0.0 && phi_r > 0.0 && phi_r <= phi_ll + eps_tie;
    let thin_at_r = phi_r <= 0.0 && phi_l > 0.0 && phi_rr > 0.0 && phi_l <= phi_rr + eps_tie;
    thin_between || thin_at_l || thin_at_r
}

/// 5x5 sub-cell linear-ramp + thin-sheet-seal face openings on a uniform 3D grid
/// (`dims = [nx, ny, nz]`, spacing `dx`), matching `gen_lam_interfoam.sdf_face_openings`.
pub fn sdf_face_openings<F: Fn(usize, usize, usize, [f64; 3]) -> f64>(
    phi_at: &F,
    dims: [usize; 3],
    dx: f64,
) -> Vec<[f64; 3]> {
    let [nx, ny, nz] = dims;
    let idx = |i: usize, j: usize, k: usize| (i * ny + j) * nz + k;
    let wrap = |i: usize, j: usize, k: usize, di: isize, dj: isize, dk: isize| {
        let ni = (i as isize + di).rem_euclid(nx as isize) as usize;
        let nj = (j as isize + dj).rem_euclid(ny as isize) as usize;
        let nk = (k as isize + dk).rem_euclid(nz as isize) as usize;
        idx(ni, nj, nk)
    };
    let mut phi = vec![0.0_f64; nx * ny * nz];
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                phi[idx(i, j, k)] = phi_at(i, j, k, [0.0, 0.0, 0.0]);
            }
        }
    }
    let steps = [-0.4_f64, -0.2, 0.0, 0.2, 0.4];
    let seg_ts = [1.0 / 6.0, 2.0 / 6.0, 0.5, 4.0 / 6.0, 5.0 / 6.0];
    let eps_tie = 1.0e-4 * dx;
    let mut out = vec![[0.0_f64; 3]; nx * ny * nz];

    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                let id = idx(i, j, k);
                let phi_l = phi[id];
                let mut ops = [0.0_f64; 3];
                for ax in 0..3 {
                    let a1 = (ax + 1) % 3;
                    let a2 = (ax + 2) % 3;
                    let mut area = 0.0_f64;
                    for &u in &steps {
                        for &v in &steps {
                            let mut off = [0.0_f64; 3];
                            off[ax] = 0.5;
                            off[a1] = u;
                            off[a2] = v;
                            area += (0.5 + phi_at(i, j, k, off) * 5.0 / dx).clamp(0.0, 1.0);
                        }
                    }
                    let mut fc_min = f64::INFINITY;
                    for &t in &seg_ts {
                        let mut off = [0.0_f64; 3];
                        off[ax] = t;
                        let v = phi_at(i, j, k, off);
                        if v < fc_min || v.is_nan() {
                            fc_min = v;
                        }
                    }
                    let nbr_phi = |delta: isize| -> f64 {
                        let mut d = [0isize; 3];
                        d[ax] = delta;
                        phi[wrap(i, j, k, d[0], d[1], d[2])]
                    };
                    let sealed = thin_sheet_face_sealed(
                        nbr_phi(-1),
                        phi_l,
                        nbr_phi(1),
                        nbr_phi(2),
                        fc_min,
                        eps_tie,
                    );
                    ops[ax] = if sealed { 0.0 } else { area / 25.0 };
                }
                out[id] = ops;
            }
        }
    }
    out
}

pub fn make_sdf_cell(
    alpha: f64,
    nu_t: f64,
    gz: f64,
    bc: f64,
    phi: f64,
    chi: f64,
    u: [f64; 3],
    p_rgh: f64,
    open: [f64; 3],
) -> IfSdfCell {
    IfSdfCell {
        _1: ifg::Tuple2_3 {
            _1: ifg::Tuple2_4 {
                _1: ifg::Complex { re: alpha as f32, im: nu_t as f32 },
                _2: ifg::Complex { re: gz as f32, im: bc as f32 },
            },
            _2: ifg::Complex { re: phi as f32, im: chi as f32 },
        },
        _2: ifg::Tuple2_5 {
            _1: ifg::Vec3 { x: u[0] as f32, y: u[1] as f32, z: u[2] as f32 },
            _2: ifg::Tuple2_6 {
                _1: ifg::Vec3 { x: p_rgh as f32, y: p_rgh as f32, z: 0.0 },
                _2: ifg::Vec3 {
                    x: open[0] as f32,
                    y: open[1] as f32,
                    z: open[2] as f32,
                },
            },
        },
    }
}

pub fn pack_dims(dims: [usize; 3]) -> IfDims {
    IfDims {
        _1: dims[0] as i32,
        _2: ifg::Tuple2_8 {
            _1: dims[1] as i32,
            _2: dims[2] as i32,
        },
    }
}

pub fn pack_if_cfg(
    dt: f64,
    dx: f64,
    u_inf: f64,
    c_alpha: f64,
    omega_j: f64,
    beta_hb: f64,
) -> IfCfg {
    IfCfg {
        _1: ifg::Complex { re: dt as f32, im: dx as f32 },
        _2: ifg::Tuple2_4 {
            _1: ifg::Complex { re: u_inf as f32, im: c_alpha as f32 },
            _2: ifg::Complex { re: omega_j as f32, im: beta_hb as f32 },
        },
    }
}

fn unpack_force_diag(d: IfDiag6) -> InterfoamForceDiag {
    InterfoamForceDiag {
        water_vol_m3: d._1.re as f64,
        kinetic_energy_j: d._1.im as f64,
        px_kg_mps: d._2._1.re as f64,
        pz_kg_mps: d._2._1.im as f64,
        fx_n: d._2._2.re as f64,
        fz_n: d._2._2.im as f64,
    }
}

fn compute_stretched_cfl(grid: &Buffer<IfSdfSCell>, dt: f64) -> InterfoamCflDiag {
    let cells = grid.to_vec();
    let mut max_co = 0.0f64;
    let mut max_face_co = 0.0f64;
    let mut max_u_w = 0.0f64;
    let mut max_u_a = 0.0f64;
    let mut vel_clips = 0usize;
    let mut vof_clips = 0usize;
    for sc in &cells {
        let alpha = sc._1._1._1._1.re as f64;
        let bc = sc._1._1._1._2.im as f64;
        let chi = sc._1._1._2.im as f64;
        if bc <= -0.5 || chi >= 0.999 {
            continue;
        }
        let u = sc._1._2._1;
        let ux = u.x as f64;
        let uy = u.y as f64;
        let uz = u.z as f64;
        let u_mag = (ux * ux + uy * uy + uz * uz).sqrt();
        let dx = (sc._2.x as f64).max(1.0e-9);
        let dy = (sc._2.y as f64).max(1.0e-9);
        let dz = (sc._2.z as f64).max(1.0e-9);
        let dt_safe = dt.max(1.0e-12);
        // Stretched kernel clamps each velocity component to `+-2.5 * d_axis / dt` (`interfoam.guide.md:47`).
        if !ux.is_finite()
            || !uy.is_finite()
            || !uz.is_finite()
            || ux.abs() >= 2.5 * dx / dt_safe - 1.0e-6
            || uy.abs() >= 2.5 * dy / dt_safe - 1.0e-6
            || uz.abs() >= 2.5 * dz / dt_safe - 1.0e-6
        {
            vel_clips += 1;
        }
        if !alpha.is_finite() || alpha < -1.0e-4 || alpha > 1.0 + 1.0e-4 {
            vof_clips += 1;
        }
        let co = (ux.abs() / dx + uy.abs() / dy + uz.abs() / dz) * dt;
        let face_co = (ux.abs() / dx).max(uy.abs() / dy).max(uz.abs() / dz) * dt;
        if co.is_finite() {
            max_co = max_co.max(co);
        }
        if face_co.is_finite() {
            max_face_co = max_face_co.max(face_co);
        }
        if alpha >= 0.5 {
            max_u_w = max_u_w.max(u_mag);
        } else {
            max_u_a = max_u_a.max(u_mag);
        }
    }
    InterfoamCflDiag {
        max_courant: max_co,
        max_u_water_mps: max_u_w,
        max_u_air_mps: max_u_a,
        vel_clip_hits: vel_clips,
        vof_clip_hits: vof_clips,
        max_face_courant: max_face_co,
    }
}

fn build_polar_point(
    alpha_deg: f64,
    cl: f64,
    cd: f64,
    cd_viscous: f64,
    cm: f64,
    disk_dcd: f64,
    efd_slice: Option<&[crate::foil_sdf::AmcEfdPoint]>,
) -> HydrofoilPolarPoint {
    let cd_pressure = cd - cd_viscous;
    let cd_plus_disk = cd + disk_dcd;
    let l_over_d = cl / cd.abs().max(1.0e-9);
    let efd_match = efd_slice.and_then(|pts| {
        pts.iter()
            .find(|p| (p.alpha_deg - alpha_deg).abs() < 1.0e-4)
    });
    let (cl_efd, cd_efd, cm_efd, cl_rel_err, cd_rel_err, cm_rel_err) = match efd_match {
        Some(m) => {
            let cl_err = if m.cl.abs() > 0.02 {
                Some((cl - m.cl).abs() / m.cl.abs())
            } else {
                Some((cl - m.cl).abs())
            };
            let cd_err = m.cd.map(|cde| (cd_plus_disk - cde).abs() / cde.max(1.0e-9));
            let cm_err = if m.cm.abs() > 0.01 {
                Some((cm - m.cm).abs() / m.cm.abs())
            } else {
                Some((cm - m.cm).abs())
            };
            (Some(m.cl), m.cd, Some(m.cm), cl_err, cd_err, cm_err)
        }
        None => (None, None, None, None, None, None),
    };
    HydrofoilPolarPoint {
        alpha_deg,
        cl,
        cd,
        cd_pressure,
        cd_viscous,
        cd_plus_disk,
        cm,
        l_over_d,
        cl_efd,
        cd_efd,
        cm_efd,
        cl_rel_err,
        cd_rel_err,
        cm_rel_err,
    }
}

fn push_towing_row(
    rows: &mut Vec<Vec<f64>>,
    step: usize,
    dt: f64,
    fd: InterfoamForceDiag,
    cd: InterfoamCflDiag,
    fz_rest: f64,
) {
    rows.push(vec![
        step as f64,
        (step as f64) * dt,
        fd.water_vol_m3,
        fd.kinetic_energy_j,
        fd.fx_n,
        fd.fz_n,
        fd.fz_n - fz_rest,
        cd.max_courant,
    ]);
}

fn make_towing_table(
    title: &str,
    rows: Vec<Vec<f64>>,
    summary: &InterfoamRolloutSummary,
) -> TableArtifact {
    let mut tbl_sum = BTreeMap::new();
    tbl_sum.insert("hydrostatic_fz_n".into(), summary.hydrostatic_fz_n);
    tbl_sum.insert("final_fx_n".into(), summary.final_fx_n);
    tbl_sum.insert("dynamic_lift_n".into(), summary.dynamic_lift_n);
    tbl_sum.insert("vol_drift_pct".into(), summary.vol_drift_pct);
    TableArtifact {
        title: title.to_string(),
        columns: vec![
            "step".into(),
            "t_s".into(),
            "water_vol_m3".into(),
            "ke_j".into(),
            "fx_n".into(),
            "fz_n".into(),
            "fz_dyn_n".into(),
            "max_co".into(),
        ],
        units: vec![
            "-".into(),
            "s".into(),
            "m^3".into(),
            "J".into(),
            "N".into(),
            "N".into(),
            "N".into(),
            "-".into(),
        ],
        rows,
        summary: tbl_sum,
    }
}

define_upload_brick!(upload_if_brick, ifg);
