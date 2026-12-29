//! Two-phase VOF free-surface & viscous sharp-GCIBM Navier-Stokes (`lam_interfoam/interfoam.lay`),
//! including rectilinear stretched grids, Schnerr-Sauer cavitation, and 3D water-tunnel hydrofoil polars.

use std::collections::BTreeMap;

use lam_artifacts::{SdfBrickArtifact, TableArtifact, VolumeFieldArtifact, WaveFieldArtifact};
use lam_rt::{Buffer, Runtime};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::foil_sdf::{
    SdfFoil3DSpec, SdfPoseSpec, amc_fairing_disk_dcd, amc_zarruk_efd_polar, far_away_hull_brick,
    fold_point, pack_interfoam_foils,
};
use crate::interfoam_gen as ifg;

pub const GRAV: f64 = 9.81;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
pub enum InterfoamTurbulence {
    /// Menter (2003) two-equation `k-omega SST` with Larsen-Fuhrman (2018) wave limiter
    /// and Egorov (2004) free-surface damping (default preferred model per `AGENTS.md`).
    Sst,
    /// Second-order Favre TVD-LW Vreman subgrid-scale LES.
    Les,
    /// Attached-flow single-equation SA baseline (fast, zero `kw` aux buffer).
    Sa,
}

impl Default for InterfoamTurbulence {
    fn default() -> Self {
        Self::Sst
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
pub enum InterfoamPressureSolver {
    /// Sync-free 5-level Exact-Galerkin Multigrid (`if4_*_prgh_mg`, default).
    Mg5,
    /// 8-level FV-scaled MG-preconditioned Conjugate Gradient (`if4_*_prgh_poisson_pcg`, `tol = 5e-7`).
    MgPcg8,
}

impl Default for InterfoamPressureSolver {
    fn default() -> Self {
        Self::Mg5
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
pub enum InterfoamVofScheme {
    /// Geometric MYC-PLIC + Strang-symmetric Weymouth-Yue (`if5_sdf_{stretched_,}plic_vof_vel_step`, default).
    MycPlic,
    /// CFL-adaptive sub-cycled CICSAM-MULES + velocity projection (`if5_sdf_{stretched_,}vof_vel_step`).
    CoupledMules,
    /// Single-phase velocity projection (`if5_sdf_{stretched_,}vel_correct`, freezes `alpha`).
    SinglePhaseFrozen,
}

impl Default for InterfoamVofScheme {
    fn default() -> Self {
        Self::MycPlic
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, JsonSchema)]
pub struct CavitationConfig {
    /// Cavitation number `sigma = (p_inf - p_v) / (0.5 * rho_w * U^2)`.
    #[serde(default = "default_cav_sigma")]
    pub sigma: f64,
    #[serde(default = "default_one")]
    pub c_v: f64,
    #[serde(default = "default_one")]
    pub c_c: f64,
    #[serde(default = "default_cav_n0")]
    pub n0: f64,
    #[serde(default = "default_cav_anuc")]
    pub alpha_nuc: f64,
}

fn default_cav_sigma() -> f64 {
    1.2
}
fn default_one() -> f64 {
    1.0
}
fn default_cav_n0() -> f64 {
    1.0e11
}
fn default_cav_anuc() -> f64 {
    5.0e-4
}

impl CavitationConfig {
    pub fn to_raw(&self, u_inf: f64) -> ifg::Tuple2_6 {
        let q_dyn = (0.5 * 1000.0 * u_inf * u_inf).max(100.0);
        let dp_cav = q_dyn * self.sigma;
        let p_reg = 0.01 * q_dyn;
        ifg::Tuple2_6 {
            _1: ifg::Complex {
                re: dp_cav as f32,
                im: p_reg as f32,
            },
            _2: ifg::Tuple2_2 {
                _1: ifg::Complex {
                    re: self.c_v as f32,
                    im: self.c_c as f32,
                },
                _2: ifg::Complex {
                    re: self.n0 as f32,
                    im: self.alpha_nuc as f32,
                },
            },
        }
    }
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
pub struct InterfoamCflDiag {
    pub max_courant: f64,
    pub max_u_water_mps: f64,
    pub max_u_air_mps: f64,
    pub vel_clip_hits: usize,
    pub vof_clip_hits: usize,
    pub max_face_courant: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
pub enum DambreakPreset {
    /// MARIN SPHERIC Test 2 3D dam-break tank (`3.22 m x 1.00 m x 1.00 m`) with box obstacle (`bc = -1.25`).
    Marin,
    /// 2D free-falling water block (`4 x 1 x 6`, `dx = 0.05 m`, `dt = 0.002 s`) from `interfoam.guide.md`.
    FallingBlock,
}

impl Default for DambreakPreset {
    fn default() -> Self {
        Self::Marin
    }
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
    pub cavitation: Option<CavitationConfig>,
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
            cavitation: None,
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

struct MgScratch {
    s1: Buffer<i32>,
    s2: Buffer<i32>,
    s3: Buffer<i32>,
    s4: Buffer<i32>,
}

impl MgScratch {
    fn alloc(rt: &Runtime, dims: [usize; 3]) -> Result<Self, String> {
        let d1 = [dims[0].div_ceil(2), dims[1].div_ceil(2), dims[2].div_ceil(2)];
        let d2 = [d1[0].div_ceil(2), d1[1].div_ceil(2), d1[2].div_ceil(2)];
        let d3 = [d2[0].div_ceil(2), d2[1].div_ceil(2), d2[2].div_ceil(2)];
        let d4 = [d3[0].div_ceil(2), d3[1].div_ceil(2), d3[2].div_ceil(2)];
        Ok(Self {
            s1: rt.alloc_zeroed((d1[0] * d1[1] * d1[2]).max(1)).map_err(|e| e.to_string())?,
            s2: rt.alloc_zeroed((d2[0] * d2[1] * d2[2]).max(1)).map_err(|e| e.to_string())?,
            s3: rt.alloc_zeroed((d3[0] * d3[1] * d3[2]).max(1)).map_err(|e| e.to_string())?,
            s4: rt.alloc_zeroed((d4[0] * d4[1] * d4[2]).max(1)).map_err(|e| e.to_string())?,
        })
    }
}

pub struct InterfoamSolver {
    kernels: ifg::InterfoamKernels,
}

impl InterfoamSolver {
    pub fn new(rt: &Runtime) -> Result<Self, String> {
        let kernels = ifg::InterfoamKernels::new(rt).map_err(|e| e.to_string())?;
        Ok(Self { kernels })
    }

    pub fn runtime(&self) -> &Runtime {
        self.kernels.runtime()
    }

    pub fn kernels(&self) -> &ifg::InterfoamKernels {
        &self.kernels
    }

    /// Runs an axis-aligned block-mask two-phase VOF simulation (`if1_plic_advect -> if2_mom_les_visc
    /// -> if3_prgh_rhs_init -> if4_prgh_mg -> if5_vel_correct`, preceded by `if4_prgh_poisson_pcg`
    /// initial pressure equilibration).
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
                            cells.push(make_block_cell(alpha, 0.0, gz, bc, [0.0; 3], 0.0));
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
                            let is_box = !is_tank_wall
                                && !is_atm
                                && (2.3955..=2.5565).contains(&x)
                                && (y - 0.50).abs() <= 0.2015
                                && z <= 0.161;
                            let bc = if is_tank_wall {
                                -1.0
                            } else if is_atm {
                                -2.0
                            } else if is_box {
                                -1.25
                            } else {
                                0.0
                            };
                            let alpha = if bc == 0.0 && x <= 1.228 && z <= 0.55 {
                                1.0
                            } else {
                                0.0
                            };
                            let gz = GRAV * z;
                            cells.push(make_block_cell(alpha, 0.0, gz, bc, [0.0; 3], 0.0));
                        }
                    }
                }
                (dims, dx, dt, cells)
            }
        };

        let dims_raw = pack_dims(dims);
        let if_cfg = pack_if_cfg(dt, dx, 0.0, 1.0, 0.78, 0.58);
        let mg = MgScratch::alloc(rt, dims)?;

        let mut grid = rt.buffer_from_slice(&init_cells).map_err(|e| e.to_string())?;
        // Equilibrate starting non-hydrostatic pressure via 8-level MG-PCG.
        grid = self
            .kernels
            .if3_prgh_rhs_init(&grid, dims_raw, if_cfg)
            .map_err(|e| e.to_string())?;
        grid = self
            .kernels
            .if4_prgh_poisson_pcg(&grid, dims_raw, if_cfg)
            .map_err(|e| e.to_string())?;

        let f0 = self.read_block_forces(&grid, dims_raw, if_cfg)?;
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
        let c0 = self.read_block_cfl(&grid, dims_raw, if_cfg)?;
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
        let extract_field = |g: &Buffer<ifg::Tuple2>| -> VolumeFieldArtifact {
            let mut vf = unpack_block_volume_field(
                "interfoam_dambreak",
                xs_axis.clone(),
                ys_axis.clone(),
                zs_axis.clone(),
                &g.to_vec(),
            );
            vf.compute_derived_velocity_fields();
            vf
        };

        let mut last_captured_field: Option<VolumeFieldArtifact> = None;
        if frame_every > 0 && cfg.steps == 0 {
            let vf = extract_field(&grid);
            let wf = vf.extract_wave_field(0.0, false).ok();
            if capture_field {
                last_captured_field = Some(vf.clone());
            }
            on_frame(InterfoamFrameSnapshot {
                step: 0,
                t_s: 0.0,
                z_ref: 0.0,
                field: vf,
                wave: wf,
            })?;
        }

        for step in 1..=cfg.steps {
            grid = self
                .kernels
                .if1_plic_advect(&grid, dims_raw, if_cfg)
                .map_err(|e| e.to_string())?;
            grid = self
                .kernels
                .if2_mom_les_visc(&grid, dims_raw, if_cfg)
                .map_err(|e| e.to_string())?;
            grid = self
                .kernels
                .if3_prgh_rhs_init(&grid, dims_raw, if_cfg)
                .map_err(|e| e.to_string())?;
            grid = self
                .kernels
                .if4_prgh_mg(&grid, dims_raw, if_cfg, &mg.s1, &mg.s2, &mg.s3, &mg.s4)
                .map_err(|e| e.to_string())?;
            grid = self
                .kernels
                .if5_vel_correct(&grid, dims_raw, if_cfg)
                .map_err(|e| e.to_string())?;

            if step % stride == 0 || step == cfg.steps {
                f_last = self.read_block_forces(&grid, dims_raw, if_cfg)?;
                let cd = self.read_block_cfl(&grid, dims_raw, if_cfg)?;
                max_co = max_co.max(cd.max_courant);
                vel_clips += cd.vel_clip_hits;
                vof_clips += cd.vof_clip_hits;
                push_row(step, f_last, cd);
            }
            if frame_every > 0 && (step % frame_every == 0 || step == cfg.steps) {
                let vf = extract_field(&grid);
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
                })?;
            }
        }

        let summary = InterfoamRolloutSummary {
            backend: rt.backend().to_string(),
            device_name: rt.device_name().to_string(),
            dims,
            stretched: false,
            steps: cfg.steps,
            dt_s: dt,
            dx_ref_m: dx,
            initial_water_vol_m3: f0.water_vol_m3,
            final_water_vol_m3: f_last.water_vol_m3,
            vol_drift_pct: 100.0 * (f_last.water_vol_m3 - f0.water_vol_m3).abs()
                / f0.water_vol_m3.max(1.0e-12),
            hydrostatic_fz_n: f0.fz_n,
            final_fx_n: f_last.fx_n,
            final_fz_n: f_last.fz_n,
            dynamic_lift_n: f_last.fz_n - f0.fz_n,
            final_ke_j: f_last.kinetic_energy_j,
            final_px_kg_mps: f_last.px_kg_mps,
            final_pz_kg_mps: f_last.pz_kg_mps,
            max_courant: max_co,
            vel_clip_hits: vel_clips,
            vof_clip_hits: vof_clips,
        };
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
    /// `k-omega SST` / LES + 5-level MG / MG-PCG + MYC-PLIC / MULES / Schnerr-Sauer cavitation).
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
        if cfg.stretched && cfg.cavitation.is_some() {
            return Err(
                "stretched grid is not supported with Schnerr-Sauer cavitation (set stretched = false)"
                    .to_string(),
            );
        }
        if cfg.stretched {
            return self.run_sdf_towing_tank_stretched_impl(
                body,
                cfg,
                capture_field,
                frame_every,
                on_frame,
            );
        }
        let rt = self.runtime();
        let [nx, ny, nz] = cfg.dims;
        let n_cells = nx * ny * nz;
        let dims_raw = pack_dims(cfg.dims);
        let closed_submerged =
            matches!(cfg.vof_scheme, InterfoamVofScheme::SinglePhaseFrozen) || cfg.cavitation.is_some();
        let c_alpha = if matches!(cfg.vof_scheme, InterfoamVofScheme::CoupledMules) {
            0.65
        } else {
            1.0
        };
        let if_cfg = pack_if_cfg(cfg.dt, cfg.dx, cfg.u_inf, c_alpha, 0.78, 0.58);
        let mg = MgScratch::alloc(rt, cfg.dims)?;

        let sp_in = (nx / 10).clamp(2, 10);
        let sp_out = (nx / 7).clamp(3, 14);
        let mut init_cells = Vec::with_capacity(n_cells);
        for ix in 0..nx {
            let sp = if ix < sp_in {
                (((sp_in - ix) as f64) / (sp_in as f64)).powi(2) * 0.65
            } else if ix >= nx.saturating_sub(sp_out) {
                (((ix - (nx - sp_out) + 1) as f64) / (sp_out as f64)).powi(2) * 0.65
            } else {
                0.0
            };
            for iy in 0..ny {
                let y_wall = ny >= 3 && (iy == 0 || iy == ny - 1);
                for iz in 0..nz {
                    let z = cfg.grid_origin[2] + ((iz as f64) + 0.5) * cfg.dx;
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
                        ((cfg.z_ref - z) / cfg.dx + 0.5).clamp(0.0, 1.0)
                    };
                    let u0 = if is_fl || is_atm { cfg.u_inf } else { 0.0 };
                    let nu_t = if is_fl { 1.0e-5 } else { 0.0 };
                    init_cells.push(make_sdf_cell(
                        alpha,
                        nu_t,
                        gz,
                        bc,
                        10.0,
                        0.0,
                        [u0, 0.0, 0.0],
                        0.0,
                        [1.0, 1.0, 1.0],
                    ));
                }
            }
        }

        let base_grid = rt.buffer_from_slice(&init_cells).map_err(|e| e.to_string())?;
        let mut grid = self.bake_uniform_sdf_geom(&base_grid, body, cfg.dims, cfg.grid_origin, cfg.dx, &cfg.pose)?;
        grid = zero_solid_vel_uniform(rt, &grid)?;

        // Measure exact calm-water hydrostatic buoyancy at rest (`u = 0`).
        let rest_grid = zero_all_vel_uniform(rt, &grid)?;
        let f_rest = self.read_sdf_forces(&rest_grid, dims_raw, if_cfg)?;

        let f0 = self.read_sdf_forces(&grid, dims_raw, if_cfg)?;
        let c0 = self.read_sdf_cfl(&grid, dims_raw, if_cfg)?;
        let mut kw: Buffer<ifg::Complex> = rt.alloc_zeroed(n_cells).map_err(|e| e.to_string())?;

        let mut cols = alloc_towing_cols();
        push_towing_row(&mut cols, 0, cfg.dt, f0, c0, f_rest.fz_n);

        let stride = cfg.diag_every.max(1);
        let mut f_last = f0;
        let mut max_co = c0.max_courant;
        let mut vel_clips = c0.vel_clip_hits;
        let mut vof_clips = c0.vof_clip_hits;

        let xs_axis: Vec<f64> = (0..nx)
            .map(|i| cfg.grid_origin[0] + ((i as f64) + 0.5) * cfg.dx)
            .collect();
        let ys_axis: Vec<f64> = (0..ny)
            .map(|j| cfg.grid_origin[1] + ((j as f64) + 0.5) * cfg.dx)
            .collect();
        let zs_axis: Vec<f64> = (0..nz)
            .map(|k| cfg.grid_origin[2] + ((k as f64) + 0.5) * cfg.dx)
            .collect();
        let extract_field = |g: &Buffer<ifg::Tuple2_7>| -> VolumeFieldArtifact {
            let mut vf = unpack_sdf_volume_field(
                "interfoam_sdf_towing_tank",
                xs_axis.clone(),
                ys_axis.clone(),
                zs_axis.clone(),
                &g.to_vec(),
                cfg.cavitation.is_some(),
            );
            vf.compute_derived_velocity_fields();
            vf
        };

        let mut last_captured_field: Option<VolumeFieldArtifact> = None;
        if frame_every > 0 && cfg.steps == 0 {
            let vf = extract_field(&grid);
            let wf = if closed_submerged {
                None
            } else {
                vf.extract_wave_field(cfg.z_ref, false).ok()
            };
            if capture_field {
                last_captured_field = Some(vf.clone());
            }
            on_frame(InterfoamFrameSnapshot {
                step: 0,
                t_s: 0.0,
                z_ref: cfg.z_ref,
                field: vf,
                wave: wf,
            })?;
        }

        for step in 1..=cfg.steps {
            self.step_uniform_sdf(
                &mut grid,
                &mut kw,
                dims_raw,
                if_cfg,
                &mg,
                cfg.turbulence,
                cfg.pressure_solver,
                cfg.vof_scheme,
                cfg.cavitation.as_ref().map(|c| c.to_raw(cfg.u_inf)),
            )?;
            if step % stride == 0 || step == cfg.steps {
                f_last = self.read_sdf_forces(&grid, dims_raw, if_cfg)?;
                let cd = self.read_sdf_cfl(&grid, dims_raw, if_cfg)?;
                max_co = max_co.max(cd.max_courant);
                vel_clips += cd.vel_clip_hits;
                vof_clips += cd.vof_clip_hits;
                push_towing_row(&mut cols, step, cfg.dt, f_last, cd, f_rest.fz_n);
            }
            if frame_every > 0 && (step % frame_every == 0 || step == cfg.steps) {
                let vf = extract_field(&grid);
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
                })?;
            }
        }

        let summary = InterfoamRolloutSummary {
            backend: rt.backend().to_string(),
            device_name: rt.device_name().to_string(),
            dims: cfg.dims,
            stretched: false,
            steps: cfg.steps,
            dt_s: cfg.dt,
            dx_ref_m: cfg.dx,
            initial_water_vol_m3: f0.water_vol_m3,
            final_water_vol_m3: f_last.water_vol_m3,
            vol_drift_pct: 100.0 * (f_last.water_vol_m3 - f0.water_vol_m3).abs()
                / f0.water_vol_m3.max(1.0e-12),
            hydrostatic_fz_n: f_rest.fz_n,
            final_fx_n: f_last.fx_n,
            final_fz_n: f_last.fz_n,
            dynamic_lift_n: f_last.fz_n - f_rest.fz_n,
            final_ke_j: f_last.kinetic_energy_j,
            final_px_kg_mps: f_last.px_kg_mps,
            final_pz_kg_mps: f_last.pz_kg_mps,
            max_courant: max_co,
            vel_clip_hits: vel_clips,
            vof_clip_hits: vof_clips,
        };
        let table = make_towing_table("interfoam_sdf_towing_tank", cols, &summary);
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

    fn run_sdf_towing_tank_stretched_impl<F>(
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
        let rt = self.runtime();
        let [nx, ny, nz] = cfg.dims;
        let lx = (nx as f64) * cfg.dx;
        let ly = (ny as f64) * cfg.dx;
        let lz = (nz as f64) * cfg.dx;
        let x0 = cfg.grid_origin[0];
        let y0 = cfg.grid_origin[1];
        let z0 = cfg.grid_origin[2];

        // Stretch outer margins beyond the fine near-body box (`r > 1.0`) for larger far-field
        // sponge / clearance budgets at the same `[nx, ny, nz]` cell count.
        let (cx, wx) = make_stretched_axis(
            nx,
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
            let n_hi = (ny.saturating_sub(2) / 3).max(2);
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
                ny,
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
            nz,
            cfg.z_ref - 0.30 * lz,
            cfg.z_ref + 0.15 * lz,
            cfg.dx,
            z0 - 0.25 * lz,
            z0 + 1.25 * lz,
            None,
            1.12,
            Some(cfg.z_ref),
        )?;
        let sgrid_geom = StretchedGrid3D { cx, wx, cy, wy, cz, wz };
        let dims = sgrid_geom.dims();
        let n_cells = dims[0] * dims[1] * dims[2];
        let dims_raw = pack_dims(dims);
        let dx_ref = sgrid_geom.min_width();
        let c_alpha = if matches!(cfg.vof_scheme, InterfoamVofScheme::CoupledMules) {
            0.65
        } else {
            1.0
        };
        let if_cfg = pack_if_cfg(cfg.dt, dx_ref, cfg.u_inf, c_alpha, 0.78, 0.58);
        let mg = MgScratch::alloc(rt, dims)?;

        let sp_in = (dims[0] / 10).clamp(2, 10);
        let sp_out = (dims[0] / 7).clamp(3, 14);
        let mut init_cells = Vec::with_capacity(n_cells);
        for ix in 0..dims[0] {
            let sp = if ix < sp_in {
                (((sp_in - ix) as f64) / (sp_in as f64)).powi(2) * 0.65
            } else if ix >= dims[0].saturating_sub(sp_out) {
                (((ix - (dims[0] - sp_out) + 1) as f64) / (sp_out as f64)).powi(2) * 0.65
            } else {
                0.0
            };
            for iy in 0..dims[1] {
                let y_wall = dims[1] >= 3 && (iy == 0 || iy == dims[1] - 1);
                for iz in 0..dims[2] {
                    let z = sgrid_geom.cz[iz];
                    let dz = sgrid_geom.wz[iz];
                    let gz = GRAV * (z - cfg.z_ref);
                    let bc = if iz == 0 || y_wall {
                        -1.0
                    } else if iz == dims[2] - 1
                        && !matches!(cfg.vof_scheme, InterfoamVofScheme::SinglePhaseFrozen)
                    {
                        -2.0
                    } else if iz == dims[2] - 1 {
                        -1.0
                    } else {
                        sp
                    };
                    let is_fl = bc > -0.5;
                    let is_atm = bc < -1.75;
                    let alpha = if !is_fl {
                        0.0
                    } else if matches!(cfg.vof_scheme, InterfoamVofScheme::SinglePhaseFrozen) {
                        1.0
                    } else {
                        ((cfg.z_ref - z) / dz.max(1.0e-6) + 0.5).clamp(0.0, 1.0)
                    };
                    let u0 = if is_fl || is_atm { cfg.u_inf } else { 0.0 };
                    let nu_t = if is_fl { 1.0e-5 } else { 0.0 };
                    init_cells.push(ifg::Tuple2_11 {
                        _1: make_sdf_cell(
                            alpha,
                            nu_t,
                            gz,
                            bc,
                            10.0,
                            0.0,
                            [u0, 0.0, 0.0],
                            0.0,
                            [1.0, 1.0, 1.0],
                        ),
                        _2: ifg::Vec3 {
                            x: sgrid_geom.wx[ix] as f32,
                            y: sgrid_geom.wy[iy] as f32,
                            z: dz as f32,
                        },
                    });
                }
            }
        }

        let mut grid = self.bake_stretched_sdf_geom(&init_cells, &sgrid_geom, 0.0, body, &cfg.pose)?;
        grid = zero_solid_vel_stretched(rt, &grid)?;
        let rest_grid = zero_all_vel_stretched(rt, &grid)?;
        let f_rest = self.read_stretched_forces(&rest_grid, dims_raw, if_cfg)?;
        let f0 = self.read_stretched_forces(&grid, dims_raw, if_cfg)?;
        let c0 = compute_stretched_cfl(&grid, cfg.dt);
        let mut kw: Buffer<ifg::Complex> = rt.alloc_zeroed(n_cells).map_err(|e| e.to_string())?;

        let mut cols = alloc_towing_cols();
        push_towing_row(&mut cols, 0, cfg.dt, f0, c0, f_rest.fz_n);

        let stride = cfg.diag_every.max(1);
        let mut f_last = f0;
        let mut max_co = c0.max_courant;
        let mut vel_clips = c0.vel_clip_hits;
        let mut vof_clips = c0.vof_clip_hits;
        let closed_submerged = matches!(cfg.vof_scheme, InterfoamVofScheme::SinglePhaseFrozen);
        let extract_field = |g: &Buffer<ifg::Tuple2_11>| -> VolumeFieldArtifact {
            let cells: Vec<ifg::Tuple2_7> = g.to_vec().into_iter().map(|sc| sc._1).collect();
            let mut vf = unpack_sdf_volume_field(
                "interfoam_sdf_stretched_towing_tank",
                sgrid_geom.cx.clone(),
                sgrid_geom.cy.clone(),
                sgrid_geom.cz.clone(),
                &cells,
                false,
            );
            vf.compute_derived_velocity_fields();
            vf
        };

        let mut last_captured_field: Option<VolumeFieldArtifact> = None;
        if frame_every > 0 && cfg.steps == 0 {
            let vf = extract_field(&grid);
            let wf = if closed_submerged {
                None
            } else {
                vf.extract_wave_field(cfg.z_ref, false).ok()
            };
            if capture_field {
                last_captured_field = Some(vf.clone());
            }
            on_frame(InterfoamFrameSnapshot {
                step: 0,
                t_s: 0.0,
                z_ref: cfg.z_ref,
                field: vf,
                wave: wf,
            })?;
        }

        for step in 1..=cfg.steps {
            self.step_stretched_sdf(
                &mut grid,
                &mut kw,
                dims_raw,
                if_cfg,
                &mg,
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
                let vf = extract_field(&grid);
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
                })?;
            }
        }

        let summary = InterfoamRolloutSummary {
            backend: rt.backend().to_string(),
            device_name: rt.device_name().to_string(),
            dims,
            stretched: true,
            steps: cfg.steps,
            dt_s: cfg.dt,
            dx_ref_m: dx_ref,
            initial_water_vol_m3: f0.water_vol_m3,
            final_water_vol_m3: f_last.water_vol_m3,
            vol_drift_pct: 100.0 * (f_last.water_vol_m3 - f0.water_vol_m3).abs()
                / f0.water_vol_m3.max(1.0e-12),
            hydrostatic_fz_n: f_rest.fz_n,
            final_fx_n: f_last.fx_n,
            final_fz_n: f_last.fz_n,
            dynamic_lift_n: f_last.fz_n - f_rest.fz_n,
            final_ke_j: f_last.kinetic_energy_j,
            final_px_kg_mps: f_last.px_kg_mps,
            final_pz_kg_mps: f_last.pz_kg_mps,
            max_courant: max_co,
            vel_clip_hits: vel_clips,
            vof_clip_hits: vof_clips,
        };
        let table = make_towing_table("interfoam_sdf_stretched_towing_tank", cols, &summary);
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
        let final_dims: [usize; 3];
        let n_steps_used: usize;

        if cfg.stretched {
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
            let sgrid = StretchedGrid3D {
                cx,
                wx,
                cy,
                wy,
                cz: cz0,
                wz,
            };
            final_dims = sgrid.dims();
            let [nx, ny, nz] = final_dims;
            let n_cells = nx * ny * nz;
            let dt = 0.35 * dx_fine / u_inf;
            let n_steps = cfg.steps_override.unwrap_or_else(|| {
                ((cfg.transits.max(0.5) * c_root) / (u_inf * dt)).round() as usize
            }).max(1);
            n_steps_used = n_steps;

            let dims_raw = pack_dims(final_dims);
            let if_cfg = pack_if_cfg(dt, dz_fine, u_inf, 0.0, 0.78, 0.58);
            let mg = MgScratch::alloc(rt, final_dims)?;

            let sp_in = 8.min(nx / 4).max(2);
            let sp_out = 10.min(nx / 4).max(2);
            let mut base_cells = Vec::with_capacity(n_cells);
            for ix in 0..nx {
                let sp = if ix < sp_in {
                    (((sp_in - ix) as f64) / (sp_in as f64)).powi(2) * 0.65
                } else if ix >= nx - sp_out {
                    (((ix - (nx - sp_out) + 1) as f64) / (sp_out as f64)).powi(2) * 0.65
                } else {
                    0.0
                };
                for iy in 0..ny {
                    for iz in 0..nz {
                        let bc = if iy == 0 || iy == ny - 1 || iz == 0 || iz == nz - 1 {
                            -1.0
                        } else {
                            sp
                        };
                        let fl = if bc > -0.5 { 1.0 } else { 0.0 };
                        base_cells.push(ifg::Tuple2_11 {
                            _1: make_sdf_cell(
                                fl,
                                1.0e-5 * fl,
                                -1.0e-3,
                                bc,
                                10.0,
                                0.0,
                                [u_inf * fl, 0.0, 0.0],
                                0.0,
                                [1.0, 1.0, 1.0],
                            ),
                            _2: ifg::Vec3 {
                                x: sgrid.wx[ix] as f32,
                                y: sgrid.wy[iy] as f32,
                                z: sgrid.wz[iz] as f32,
                            },
                        });
                    }
                }
            }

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
                    grid = zero_solid_vel_stretched(rt, &grid)?;
                    let mut kw: Buffer<ifg::Complex> =
                        rt.alloc_zeroed(n_cells).map_err(|e| e.to_string())?;
                    for _ in 0..n_steps {
                        self.step_stretched_sdf(
                            &mut grid,
                            &mut kw,
                            dims_raw,
                            if_cfg,
                            &mg,
                            cfg.turbulence,
                            InterfoamPressureSolver::Mg5,
                            InterfoamVofScheme::SinglePhaseFrozen,
                        )?;
                    }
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
        } else {
            let dx = dz_fine;
            let nx = (((4.5 * c_root / dx).round() as usize).max(20)).div_ceil(4) * 4;
            let ny = (((ref_foil.span() + 4.0 * dx) / dx).ceil() as usize).max(10) + 2;
            // Full tunnel height (`>= 4.0 * c_root`, matching stretched `2 * z_half = 0.60 m` for AMC),
            // rounded up to a multiple of 16 so all 5 Exact-Galerkin MG levels preserve `z -> -z` symmetry.
            let tunnel_h = (2.0 * z_half).max(4.0 * c_root);
            let nz = (((tunnel_h / dx).round() as usize).max(14) + 2).div_ceil(16) * 16;
            final_dims = [nx, ny, nz];
            let n_cells = nx * ny * nz;
            let dt = 0.35 * dx / u_inf;
            let n_steps = cfg.steps_override.unwrap_or_else(|| {
                ((cfg.transits.max(0.5) * c_root) / (u_inf * dt)).round() as usize
            }).max(1);
            n_steps_used = n_steps;

            let dims_raw = pack_dims(final_dims);
            let if_cfg = pack_if_cfg(dt, dx, u_inf, 0.0, 0.78, 0.58);
            let mg = MgScratch::alloc(rt, final_dims)?;

            let sp_in = (nx / 8).clamp(2, 10);
            let sp_out = (nx / 6).clamp(3, 14);
            let mut base_cells = Vec::with_capacity(n_cells);
            for ix in 0..nx {
                let sp = if ix < sp_in {
                    (((sp_in - ix) as f64) / (sp_in as f64)).powi(2) * 0.65
                } else if ix >= nx - sp_out {
                    (((ix - (nx - sp_out) + 1) as f64) / (sp_out as f64)).powi(2) * 0.65
                } else {
                    0.0
                };
                for iy in 0..ny {
                    for iz in 0..nz {
                        let bc = if iy == 0 || iy == ny - 1 || iz == 0 || iz == nz - 1 {
                            -1.0
                        } else {
                            sp
                        };
                        let fl = if bc > -0.5 { 1.0 } else { 0.0 };
                        base_cells.push(make_sdf_cell(
                            fl,
                            1.0e-5 * fl,
                            -1.0e-3,
                            bc,
                            10.0,
                            0.0,
                            [u_inf * fl, 0.0, 0.0],
                            0.0,
                            [1.0, 1.0, 1.0],
                        ));
                    }
                }
            }
            let base_grid = rt.buffer_from_slice(&base_cells).map_err(|e| e.to_string())?;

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
                    // Place `z = 0` symmetrically on the midplane (`z_off = 0` -> exact `z -> -z` grid symmetry).
                    let origin = [
                        -1.8 * c_root,
                        -dx,
                        -0.5 * (nz as f64) * dx + z_off * dx,
                    ];
                    let mut grid = self.bake_uniform_sdf_geom(
                        &base_grid,
                        &body,
                        final_dims,
                        origin,
                        dx,
                        &SdfPoseSpec::default(),
                    )?;
                    grid = zero_solid_vel_uniform(rt, &grid)?;
                    let mut kw: Buffer<ifg::Complex> =
                        rt.alloc_zeroed(n_cells).map_err(|e| e.to_string())?;
                    for _ in 0..n_steps {
                        self.step_uniform_sdf(
                            &mut grid,
                            &mut kw,
                            dims_raw,
                            if_cfg,
                            &mg,
                            cfg.turbulence,
                            InterfoamPressureSolver::Mg5,
                            InterfoamVofScheme::SinglePhaseFrozen,
                            None,
                        )?;
                    }
                    let fd = self.read_sdf_forces(&grid, dims_raw, if_cfg)?;
                    let (my, fx_v, _fz_v) = self.eval_uniform_pressure_moment_y(
                        &grid,
                        final_dims,
                        dims_raw,
                        if_cfg,
                        origin,
                        dx,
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

    pub fn bake_uniform_sdf_geom(
        &self,
        grid: &Buffer<ifg::Tuple2_7>,
        body: &InterfoamBodyKind,
        dims: [usize; 3],
        grid_origin: [f64; 3],
        dx_phys: f64,
        pose: &SdfPoseSpec,
    ) -> Result<Buffer<ifg::Tuple2_7>, String> {
        let rt = self.runtime();
        let dims_raw = pack_dims(dims);
        let origin = ifg::Vec3 {
            x: grid_origin[0] as f32,
            y: grid_origin[1] as f32,
            z: grid_origin[2] as f32,
        };
        let eps_sdf = (0.65 * dx_phys) as f32;
        match body {
            InterfoamBodyKind::Brick(brick) => {
                let (pool, slots, coarse, bdims, bgeom) = upload_if_brick(rt, brick)?;
                self.kernels
                    .if0_sdf_two_level_geom(
                        grid,
                        &pool,
                        &slots,
                        &coarse,
                        bdims,
                        bgeom,
                        pose.to_interfoam(),
                        dims_raw,
                        origin,
                        dx_phys as f32,
                        eps_sdf,
                    )
                    .map_err(|e| e.to_string())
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
                let foils_arr = pack_interfoam_foils(foils);
                self.kernels
                    .if0_sdf_two_level_craft_geom(
                        grid,
                        &pool,
                        &slots,
                        &coarse,
                        bdims,
                        bgeom,
                        pose.to_interfoam(),
                        foils_arr,
                        dims_raw,
                        origin,
                        dx_phys as f32,
                        eps_sdf,
                    )
                    .map_err(|e| e.to_string())
            }
        }
    }

    fn bake_stretched_sdf_geom(
        &self,
        base_cells: &[ifg::Tuple2_11],
        sgrid: &StretchedGrid3D,
        z_shift: f64,
        body: &InterfoamBodyKind,
        pose: &SdfPoseSpec,
    ) -> Result<Buffer<ifg::Tuple2_11>, String> {
        let rt = self.runtime();
        let dims = sgrid.dims();
        match body {
            InterfoamBodyKind::Brick(brick) => {
                let grid_in = rt.buffer_from_slice(base_cells).map_err(|e| e.to_string())?;
                let pos_vec = sgrid.cell_centers_vec3(z_shift);
                let pos_buf = rt.buffer_from_slice(&pos_vec).map_err(|e| e.to_string())?;
                let (pool, slots, coarse, bdims, bgeom) = upload_if_brick(rt, brick)?;
                self.kernels
                    .if0_sdf_stretched_two_level_geom(
                        &grid_in,
                        &pos_buf,
                        &pool,
                        &slots,
                        &coarse,
                        bdims,
                        bgeom,
                        pose.to_interfoam(),
                        pack_dims(dims),
                        0.65,
                    )
                    .map_err(|e| e.to_string())
            }
            InterfoamBodyKind::Craft { brick, foils } => {
                let mut cells = if let Some(bk) = brick {
                    let grid_in = rt.buffer_from_slice(base_cells).map_err(|e| e.to_string())?;
                    let pos_vec = sgrid.cell_centers_vec3(z_shift);
                    let pos_buf = rt.buffer_from_slice(&pos_vec).map_err(|e| e.to_string())?;
                    let (pool, slots, coarse, bdims, bgeom) = upload_if_brick(rt, bk)?;
                    let baked = self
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
                            pack_dims(dims),
                            0.65,
                        )
                        .map_err(|e| e.to_string())?;
                    baked.to_vec()
                } else {
                    base_cells.to_vec()
                };
                if !foils.is_empty() {
                    rasterize_foils_onto_stretched_cells(
                        &mut cells,
                        sgrid,
                        z_shift,
                        brick.as_ref(),
                        foils,
                        pose,
                        0.65,
                    );
                }
                rt.buffer_from_slice(&cells).map_err(|e| e.to_string())
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn step_uniform_sdf(
        &self,
        grid: &mut Buffer<ifg::Tuple2_7>,
        kw: &mut Buffer<ifg::Complex>,
        dims_raw: ifg::Tuple2_4,
        if_cfg: ifg::Tuple2_6,
        mg: &MgScratch,
        turbulence: InterfoamTurbulence,
        pressure_solver: InterfoamPressureSolver,
        vof_scheme: InterfoamVofScheme,
        cav: Option<ifg::Tuple2_6>,
    ) -> Result<(), String> {
        if let Some(cav_cfg) = cav {
            match turbulence {
                InterfoamTurbulence::Sst | InterfoamTurbulence::Sa => {
                    let (g_next, kw_next) = self
                        .kernels
                        .if2_sdf_mom_sst_cav_predict(grid, kw, dims_raw, if_cfg, cav_cfg)
                        .map_err(|e| e.to_string())?;
                    *grid = g_next;
                    *kw = kw_next;
                }
                InterfoamTurbulence::Les => {
                    *grid = self
                        .kernels
                        .if2_sdf_mom_les_cav_predict(grid, dims_raw, if_cfg, cav_cfg)
                        .map_err(|e| e.to_string())?;
                }
            }
            *grid = self
                .kernels
                .if3_sdf_prgh_rhs_init(grid, dims_raw, if_cfg)
                .map_err(|e| e.to_string())?;
            *grid = match pressure_solver {
                InterfoamPressureSolver::Mg5 => self
                    .kernels
                    .if4_sdf_prgh_mg_cav(grid, dims_raw, if_cfg, cav_cfg, &mg.s1, &mg.s2, &mg.s3, &mg.s4)
                    .map_err(|e| e.to_string())?,
                InterfoamPressureSolver::MgPcg8 => self
                    .kernels
                    .if4_sdf_prgh_poisson_pcg_cav(grid, dims_raw, if_cfg, cav_cfg)
                    .map_err(|e| e.to_string())?,
            };
            *grid = self
                .kernels
                .if5_sdf_cav_vof_vel_step(grid, dims_raw, if_cfg, cav_cfg)
                .map_err(|e| e.to_string())?;
            return Ok(());
        }

        match turbulence {
            InterfoamTurbulence::Sst => {
                let (g_next, kw_next) = self
                    .kernels
                    .if2_sdf_mom_sst_predict(grid, kw, dims_raw, if_cfg)
                    .map_err(|e| e.to_string())?;
                *grid = g_next;
                *kw = kw_next;
            }
            InterfoamTurbulence::Les => {
                *grid = self
                    .kernels
                    .if2_sdf_mom_les_predict(grid, dims_raw, if_cfg)
                    .map_err(|e| e.to_string())?;
            }
            InterfoamTurbulence::Sa => {
                *grid = self
                    .kernels
                    .if2_sdf_mom_sa_predict(grid, dims_raw, if_cfg)
                    .map_err(|e| e.to_string())?;
            }
        }
        *grid = self
            .kernels
            .if3_sdf_prgh_rhs_init(grid, dims_raw, if_cfg)
            .map_err(|e| e.to_string())?;
        *grid = match pressure_solver {
            InterfoamPressureSolver::Mg5 => self
                .kernels
                .if4_sdf_prgh_mg(grid, dims_raw, if_cfg, &mg.s1, &mg.s2, &mg.s3, &mg.s4)
                .map_err(|e| e.to_string())?,
            InterfoamPressureSolver::MgPcg8 => self
                .kernels
                .if4_sdf_prgh_poisson_pcg(grid, dims_raw, if_cfg)
                .map_err(|e| e.to_string())?,
        };
        *grid = match vof_scheme {
            InterfoamVofScheme::MycPlic => self
                .kernels
                .if5_sdf_plic_vof_vel_step(grid, dims_raw, if_cfg)
                .map_err(|e| e.to_string())?,
            InterfoamVofScheme::CoupledMules => self
                .kernels
                .if5_sdf_vof_vel_step(grid, dims_raw, if_cfg)
                .map_err(|e| e.to_string())?,
            InterfoamVofScheme::SinglePhaseFrozen => self
                .kernels
                .if5_sdf_vel_correct(grid, dims_raw, if_cfg)
                .map_err(|e| e.to_string())?,
        };
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn step_stretched_sdf(
        &self,
        grid: &mut Buffer<ifg::Tuple2_11>,
        kw: &mut Buffer<ifg::Complex>,
        dims_raw: ifg::Tuple2_4,
        if_cfg: ifg::Tuple2_6,
        mg: &MgScratch,
        turbulence: InterfoamTurbulence,
        pressure_solver: InterfoamPressureSolver,
        vof_scheme: InterfoamVofScheme,
    ) -> Result<(), String> {
        match turbulence {
            InterfoamTurbulence::Sst => {
                let (g_next, kw_next) = self
                    .kernels
                    .if2_sdf_stretched_mom_sst_predict(grid, kw, dims_raw, if_cfg)
                    .map_err(|e| e.to_string())?;
                *grid = g_next;
                *kw = kw_next;
            }
            InterfoamTurbulence::Les => {
                *grid = self
                    .kernels
                    .if2_sdf_stretched_mom_les_predict(grid, dims_raw, if_cfg)
                    .map_err(|e| e.to_string())?;
            }
            InterfoamTurbulence::Sa => {
                *grid = self
                    .kernels
                    .if2_sdf_stretched_mom_sa_predict(grid, dims_raw, if_cfg)
                    .map_err(|e| e.to_string())?;
            }
        }
        *grid = self
            .kernels
            .if3_sdf_stretched_prgh_rhs_init(grid, dims_raw, if_cfg)
            .map_err(|e| e.to_string())?;
        *grid = match pressure_solver {
            InterfoamPressureSolver::Mg5 => self
                .kernels
                .if4_sdf_stretched_prgh_mg(grid, dims_raw, if_cfg, &mg.s1, &mg.s2, &mg.s3, &mg.s4)
                .map_err(|e| e.to_string())?,
            InterfoamPressureSolver::MgPcg8 => self
                .kernels
                .if4_sdf_stretched_prgh_poisson_pcg(grid, dims_raw, if_cfg)
                .map_err(|e| e.to_string())?,
        };
        *grid = match vof_scheme {
            InterfoamVofScheme::MycPlic => self
                .kernels
                .if5_sdf_stretched_plic_vof_vel_step(grid, dims_raw, if_cfg)
                .map_err(|e| e.to_string())?,
            InterfoamVofScheme::CoupledMules => self
                .kernels
                .if5_sdf_stretched_vof_vel_step(grid, dims_raw, if_cfg)
                .map_err(|e| e.to_string())?,
            InterfoamVofScheme::SinglePhaseFrozen => self
                .kernels
                .if5_sdf_stretched_vel_correct(grid, dims_raw, if_cfg)
                .map_err(|e| e.to_string())?,
        };
        Ok(())
    }

    /// Computes nose-up pressure pitching moment `M_y` [N*m] about `x = z = 0` plus wall-shear-only
    /// `(fx_visc, fz_visc)` [N] on a uniform `IfSdfCell` grid using native `if6_sdf_forces_moments`.
    pub fn eval_uniform_pressure_moment_y(
        &self,
        grid: &Buffer<ifg::Tuple2_7>,
        _dims: [usize; 3],
        dims_raw: ifg::Tuple2_4,
        if_cfg: ifg::Tuple2_6,
        origin: [f64; 3],
        _dx: f64,
    ) -> Result<(f64, f64, f64), String> {
        let rt = self.runtime();
        let grid_origin = ifg::Vec3 {
            x: origin[0] as f32,
            y: origin[1] as f32,
            z: origin[2] as f32,
        };
        let x_ref = ifg::Vec3 {
            x: 0.0,
            y: 0.0,
            z: 0.0,
        };
        let w_tot = self
            .kernels
            .if6_sdf_forces_moments(grid, dims_raw, if_cfg, grid_origin, x_ref)
            .map_err(|e| e.to_string())?;

        // p_rgh = 0 -> pure Spalding wall-shear wrench `(fx_v, fz_v, my_v)`.
        let mut work = grid.to_vec();
        for c in &mut work {
            c._2._2._1.x = 0.0;
        }
        let g0 = rt.buffer_from_slice(&work).map_err(|e| e.to_string())?;
        let w_visc = self
            .kernels
            .if6_sdf_forces_moments(&g0, dims_raw, if_cfg, grid_origin, x_ref)
            .map_err(|e| e.to_string())?;

        let my_p = (w_tot._2._2.y - w_visc._2._2.y) as f64;
        Ok((my_p, w_visc._2._1.x as f64, w_visc._2._1.z as f64))
    }

    /// Computes nose-up pressure pitching moment `M_y` [N*m] about `x = z = 0` plus wall-shear-only
    /// `(fx_visc, fz_visc)` [N] on a stretched `IfSdfSCell` grid using native `if6_sdf_stretched_forces_moments`.
    pub fn eval_stretched_pressure_moment_y(
        &self,
        grid: &Buffer<ifg::Tuple2_11>,
        dims: [usize; 3],
        dims_raw: ifg::Tuple2_4,
        if_cfg: ifg::Tuple2_6,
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
                    pos_vec.push(ifg::Vec3 {
                        x: xf,
                        y: 0.0,
                        z: z as f32,
                    });
                }
            }
        }
        let pos_buf = rt.buffer_from_slice(&pos_vec).map_err(|e| e.to_string())?;
        let x_ref = ifg::Vec3 {
            x: 0.0,
            y: 0.0,
            z: 0.0,
        };
        let w_tot = self
            .kernels
            .if6_sdf_stretched_forces_moments(grid, &pos_buf, dims_raw, if_cfg, x_ref)
            .map_err(|e| e.to_string())?;

        let mut work = grid.to_vec();
        for c in &mut work {
            c._1._2._2._1.x = 0.0;
        }
        let g0 = rt.buffer_from_slice(&work).map_err(|e| e.to_string())?;
        let w_visc = self
            .kernels
            .if6_sdf_stretched_forces_moments(&g0, &pos_buf, dims_raw, if_cfg, x_ref)
            .map_err(|e| e.to_string())?;

        let my_p = (w_tot._2._2.y - w_visc._2._2.y) as f64;
        Ok((my_p, w_visc._2._1.x as f64, w_visc._2._1.z as f64))
    }

    pub fn read_block_forces(
        &self,
        grid: &Buffer<ifg::Tuple2>,
        dims: ifg::Tuple2_4,
        cfg: ifg::Tuple2_6,
    ) -> Result<InterfoamForceDiag, String> {
        let d = self
            .kernels
            .if6_two_phase_forces(grid, dims, cfg)
            .map_err(|e| e.to_string())?;
        Ok(unpack_force_diag(d))
    }

    pub fn read_block_cfl(
        &self,
        grid: &Buffer<ifg::Tuple2>,
        dims: ifg::Tuple2_4,
        cfg: ifg::Tuple2_6,
    ) -> Result<InterfoamCflDiag, String> {
        let d = self
            .kernels
            .if6_cfl_diag(grid, dims, cfg)
            .map_err(|e| e.to_string())?;
        Ok(unpack_cfl_diag(d))
    }

    pub fn read_sdf_forces(
        &self,
        grid: &Buffer<ifg::Tuple2_7>,
        dims: ifg::Tuple2_4,
        cfg: ifg::Tuple2_6,
    ) -> Result<InterfoamForceDiag, String> {
        let d = self
            .kernels
            .if6_sdf_two_phase_forces(grid, dims, cfg)
            .map_err(|e| e.to_string())?;
        Ok(unpack_force_diag(d))
    }

    pub fn read_sdf_cfl(
        &self,
        grid: &Buffer<ifg::Tuple2_7>,
        dims: ifg::Tuple2_4,
        cfg: ifg::Tuple2_6,
    ) -> Result<InterfoamCflDiag, String> {
        let d = self
            .kernels
            .if6_sdf_cfl_diag(grid, dims, cfg)
            .map_err(|e| e.to_string())?;
        Ok(unpack_cfl_diag(d))
    }

    pub fn read_stretched_forces(
        &self,
        grid: &Buffer<ifg::Tuple2_11>,
        dims: ifg::Tuple2_4,
        cfg: ifg::Tuple2_6,
    ) -> Result<InterfoamForceDiag, String> {
        let d = self
            .kernels
            .if6_sdf_stretched_two_phase_forces(grid, dims, cfg)
            .map_err(|e| e.to_string())?;
        Ok(unpack_force_diag(d))
    }
}

// -----------------------------------------------------------------------------
// Internal Packing & Stretched Foil Rasterization Helpers
// -----------------------------------------------------------------------------

fn unpack_block_volume_field(
    name: &str,
    xs: Vec<f64>,
    ys: Vec<f64>,
    zs: Vec<f64>,
    cells: &[ifg::Tuple2],
) -> VolumeFieldArtifact {
    let n = cells.len();
    let mut alpha = Vec::with_capacity(n);
    let mut nu_t = Vec::with_capacity(n);
    let mut bc = Vec::with_capacity(n);
    let mut p_rgh = Vec::with_capacity(n);
    let mut velocity = Vec::with_capacity(n);
    for c in cells {
        alpha.push(c._1._1.re);
        nu_t.push(c._1._1.im);
        bc.push(c._1._2.im);
        p_rgh.push(c._2._2.x);
        velocity.push([c._2._1.x, c._2._1.y, c._2._1.z]);
    }
    let mut scalars = BTreeMap::new();
    scalars.insert("alpha".to_string(), alpha);
    scalars.insert("p_rgh".to_string(), p_rgh);
    scalars.insert("nu_t".to_string(), nu_t);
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

fn unpack_sdf_volume_field(
    name: &str,
    xs: Vec<f64>,
    ys: Vec<f64>,
    zs: Vec<f64>,
    cells: &[ifg::Tuple2_7],
    with_cavitation: bool,
) -> VolumeFieldArtifact {
    let n = cells.len();
    let mut alpha = Vec::with_capacity(n);
    let mut nu_t = Vec::with_capacity(n);
    let mut bc = Vec::with_capacity(n);
    let mut phi = Vec::with_capacity(n);
    let mut chi = Vec::with_capacity(n);
    let mut p_rgh = Vec::with_capacity(n);
    let mut velocity = Vec::with_capacity(n);
    let mut alpha_v = if with_cavitation {
        Vec::with_capacity(n)
    } else {
        Vec::new()
    };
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
        if with_cavitation {
            let av = if bc_v > -0.5 && phi_v > 0.0 {
                (1.0 - a).clamp(0.0, 1.0)
            } else {
                0.0
            };
            alpha_v.push(av);
        }
    }
    let mut scalars = BTreeMap::new();
    scalars.insert("alpha".to_string(), alpha);
    scalars.insert("p_rgh".to_string(), p_rgh);
    scalars.insert("nu_t".to_string(), nu_t);
    scalars.insert("phi".to_string(), phi);
    scalars.insert("chi".to_string(), chi);
    scalars.insert("bc".to_string(), bc);
    if with_cavitation {
        scalars.insert("alpha_v".to_string(), alpha_v);
    }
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

pub fn make_block_cell(
    alpha: f64,
    nu_t: f64,
    gz: f64,
    bc: f64,
    u: [f64; 3],
    p_rgh: f64,
) -> ifg::Tuple2 {
    ifg::Tuple2 {
        _1: ifg::Tuple2_2 {
            _1: ifg::Complex { re: alpha as f32, im: nu_t as f32 },
            _2: ifg::Complex { re: gz as f32, im: bc as f32 },
        },
        _2: ifg::Tuple2_3 {
            _1: ifg::Vec3 { x: u[0] as f32, y: u[1] as f32, z: u[2] as f32 },
            _2: ifg::Vec3 { x: p_rgh as f32, y: p_rgh as f32, z: 0.0 },
        },
    }
}

#[allow(clippy::too_many_arguments)]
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
) -> ifg::Tuple2_7 {
    ifg::Tuple2_7 {
        _1: ifg::Tuple2_8 {
            _1: ifg::Tuple2_2 {
                _1: ifg::Complex { re: alpha as f32, im: nu_t as f32 },
                _2: ifg::Complex { re: gz as f32, im: bc as f32 },
            },
            _2: ifg::Complex { re: phi as f32, im: chi as f32 },
        },
        _2: ifg::Tuple2_9 {
            _1: ifg::Vec3 { x: u[0] as f32, y: u[1] as f32, z: u[2] as f32 },
            _2: ifg::Tuple2_3 {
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

pub fn pack_dims(dims: [usize; 3]) -> ifg::Tuple2_4 {
    ifg::Tuple2_4 {
        _1: dims[0] as i32,
        _2: ifg::Tuple2_5 {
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
) -> ifg::Tuple2_6 {
    ifg::Tuple2_6 {
        _1: ifg::Complex { re: dt as f32, im: dx as f32 },
        _2: ifg::Tuple2_2 {
            _1: ifg::Complex { re: u_inf as f32, im: c_alpha as f32 },
            _2: ifg::Complex { re: omega_j as f32, im: beta_hb as f32 },
        },
    }
}

fn unpack_force_diag(d: ifg::Tuple2_6) -> InterfoamForceDiag {
    InterfoamForceDiag {
        water_vol_m3: d._1.re as f64,
        kinetic_energy_j: d._1.im as f64,
        px_kg_mps: d._2._1.re as f64,
        pz_kg_mps: d._2._1.im as f64,
        fx_n: d._2._2.re as f64,
        fz_n: d._2._2.im as f64,
    }
}

fn unpack_cfl_diag(d: ifg::Tuple2_6) -> InterfoamCflDiag {
    InterfoamCflDiag {
        max_courant: d._1.re as f64,
        max_u_water_mps: d._1.im as f64,
        max_u_air_mps: d._2._1.re as f64,
        vel_clip_hits: d._2._1.im.max(0.0).round() as usize,
        vof_clip_hits: d._2._2.re.max(0.0).round() as usize,
        max_face_courant: d._2._2.im as f64,
    }
}

fn zero_solid_vel_uniform(
    rt: &Runtime,
    grid: &Buffer<ifg::Tuple2_7>,
) -> Result<Buffer<ifg::Tuple2_7>, String> {
    let mut cells = grid.to_vec();
    for c in &mut cells {
        if c._1._2.re <= 0.0 {
            c._1._1._1.im = 0.0;
            c._2._1 = ifg::Vec3 { x: 0.0, y: 0.0, z: 0.0 };
        }
    }
    rt.buffer_from_slice(&cells).map_err(|e| e.to_string())
}

fn zero_all_vel_uniform(
    rt: &Runtime,
    grid: &Buffer<ifg::Tuple2_7>,
) -> Result<Buffer<ifg::Tuple2_7>, String> {
    let mut cells = grid.to_vec();
    for c in &mut cells {
        c._2._1 = ifg::Vec3 { x: 0.0, y: 0.0, z: 0.0 };
    }
    rt.buffer_from_slice(&cells).map_err(|e| e.to_string())
}

fn zero_solid_vel_stretched(
    rt: &Runtime,
    grid: &Buffer<ifg::Tuple2_11>,
) -> Result<Buffer<ifg::Tuple2_11>, String> {
    let mut cells = grid.to_vec();
    for sc in &mut cells {
        if sc._1._1._2.re <= 0.0 {
            sc._1._1._1._1.im = 0.0;
            sc._1._2._1 = ifg::Vec3 { x: 0.0, y: 0.0, z: 0.0 };
        }
    }
    rt.buffer_from_slice(&cells).map_err(|e| e.to_string())
}

fn zero_all_vel_stretched(
    rt: &Runtime,
    grid: &Buffer<ifg::Tuple2_11>,
) -> Result<Buffer<ifg::Tuple2_11>, String> {
    let mut cells = grid.to_vec();
    for sc in &mut cells {
        sc._1._2._1 = ifg::Vec3 { x: 0.0, y: 0.0, z: 0.0 };
    }
    rt.buffer_from_slice(&cells).map_err(|e| e.to_string())
}

fn compute_stretched_cfl(grid: &Buffer<ifg::Tuple2_11>, dt: f64) -> InterfoamCflDiag {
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

fn eval_csg_op(op: i32, acc: f64, d: f64, k: f64) -> f64 {
    let smax = |a: f64, b: f64, sm_k: f64| -> f64 {
        if sm_k > 1.0e-12 {
            let h = (sm_k - (a - b).abs()).max(0.0) / sm_k;
            a.max(b) + (sm_k / 6.0) * h * h * h
        } else {
            a.max(b)
        }
    };
    match op {
        0 => acc.min(d),
        1 => {
            if k > 1.0e-12 {
                let h = (k - (acc - d).abs()).max(0.0) / k;
                acc.min(d) - (k / 6.0) * h * h * h
            } else {
                acc.min(d)
            }
        }
        2 => acc.max(-d),
        3 => smax(acc, -d, k),
        4 => acc.max(d),
        _ => smax(acc, d, k),
    }
}

fn can_skip_csg_phi(op: i32, acc: f64, aabb_dist: f64, k: f64) -> bool {
    if aabb_dist <= 0.0 {
        return false;
    }
    match op {
        0 => aabb_dist > acc,
        1 => aabb_dist > acc + k,
        2 => aabb_dist > -acc,
        3 => aabb_dist > -acc + k,
        _ => false,
    }
}

/// Evaluates OBB-culled analytic 3D `SdfFoil3DSpec` signed distance, smoothstep `chi`,
/// and anisotropic 5x5 east-face open fractions + 5-point segment thin-foil seals on a
/// rectilinear stretched grid (`IfSdfSCell`), transforming world coordinates through `pose`
/// and composing with any optional hull `brick` via full CSG ops `0..=5`.
fn rasterize_foils_onto_stretched_cells(
    cells: &mut [ifg::Tuple2_11],
    sgrid: &StretchedGrid3D,
    z_shift: f64,
    brick: Option<&SdfBrickArtifact>,
    foils: &[SdfFoil3DSpec],
    pose: &SdfPoseSpec,
    eps_scale: f64,
) {
    let [nx, ny, nz] = sgrid.dims();
    let n_cells = nx * ny * nz;
    let eval_brick_body = |p_body: [f64; 3]| -> f64 {
        match brick {
            Some(bk) => {
                let folded = fold_point(
                    p_body,
                    bk.meta.sym_axis,
                    bk.meta.sym_value,
                    pose.demihull_offset,
                );
                bk.sample_phi(folded)
            }
            None => 10.0,
        }
    };
    let eval_foils_body = |p_body: [f64; 3], cur_acc: f64| -> f64 {
        let mut acc = cur_acc;
        for f in foils {
            if !f.active {
                continue;
            }
            let lb = f.box_lower_bound_phi(p_body);
            if can_skip_csg_phi(f.csg_op, acc, lb, f.smooth_k) {
                continue;
            }
            let d = f.eval_world_phi(p_body);
            acc = eval_csg_op(f.csg_op, acc, d, f.smooth_k);
        }
        acc
    };
    let eval_world = |p_world: [f64; 3]| -> f64 {
        let p_body = pose.world_to_body(p_world);
        let base_phi = eval_brick_body(p_body);
        eval_foils_body(p_body, base_phi)
    };

    let mut phi = vec![10.0f32; n_cells];
    for ix in 0..nx {
        let x = sgrid.cx[ix];
        for iy in 0..ny {
            let y = sgrid.cy[iy];
            for iz in 0..nz {
                let z = sgrid.cz[iz] + z_shift;
                let idx = (ix * ny + iy) * nz + iz;
                let cur = cells[idx]._1._1._2.re as f64;
                let p_body = pose.world_to_body([x, y, z]);
                phi[idx] = eval_foils_body(p_body, cur) as f32;
            }
        }
    }

    let su = [-0.4, -0.2, 0.0, 0.2, 0.4];
    for ix in 0..nx {
        let x = sgrid.cx[ix];
        let wx = sgrid.wx[ix];
        let ix_m1 = (ix + nx - 1) % nx;
        let ix_p1 = (ix + 1) % nx;
        let ix_p2 = (ix + 2) % nx;
        let wx_p = sgrid.wx[ix_p1];
        for iy in 0..ny {
            let y = sgrid.cy[iy];
            let wy = sgrid.wy[iy];
            let iy_m1 = (iy + ny - 1) % ny;
            let iy_p1 = (iy + 1) % ny;
            let iy_p2 = (iy + 2) % ny;
            let wy_p = sgrid.wy[iy_p1];
            for iz in 0..nz {
                let z = sgrid.cz[iz] + z_shift;
                let wz = sgrid.wz[iz];
                let iz_m1 = (iz + nz - 1) % nz;
                let iz_p1 = (iz + 1) % nz;
                let iz_p2 = (iz + 2) % nz;
                let wz_p = sgrid.wz[iz_p1];

                let idx = (ix * ny + iy) * nz + iz;
                let p_c = phi[idx] as f64;
                let d_min = wx.min(wy).min(wz);
                let d_max = wx.max(wy).max(wz);
                let bc = cells[idx]._1._1._1._2.im as f64;
                let is_fl = if bc > -0.5 { 1.0 } else { 0.0 };
                let sig = (0.5 - p_c / (2.0 * eps_scale * d_min.max(1.0e-9))).clamp(0.0, 1.0);
                let chi = sig * sig * (3.0 - 2.0 * sig) * is_fl;

                // Far inside fluid (`p_c > 1.8 * d_max`): all faces are 100% open.
                if p_c > 1.8 * d_max {
                    cells[idx]._1._1._2 = ifg::Complex {
                        re: p_c as f32,
                        im: chi as f32,
                    };
                    cells[idx]._1._2._2._2 = ifg::Vec3 {
                        x: 1.0,
                        y: 1.0,
                        z: 1.0,
                    };
                    continue;
                }

                let eps_tie = 1.0e-4 * d_min;
                // +x face
                let x_fc = x + 0.5 * wx;
                let df_x = wy.min(wz).max(1.0e-6);
                let mut area_x = 0.0;
                for &u in &su {
                    for &v in &su {
                        let pf = eval_world([x_fc, y + u * wy, z + v * wz]);
                        area_x += (0.5 + pf * (5.0 / df_x)).clamp(0.0, 1.0);
                    }
                }
                let mut fc_x = f64::INFINITY;
                for dx_seg in [-wx / 3.0, -wx / 6.0, 0.0, wx_p / 6.0, wx_p / 3.0] {
                    fc_x = fc_x.min(eval_world([x_fc + dx_seg, y, z]));
                }
                let ox = seal_thin_axis(
                    area_x * 0.04,
                    fc_x,
                    phi[(ix_m1 * ny + iy) * nz + iz] as f64,
                    p_c,
                    phi[(ix_p1 * ny + iy) * nz + iz] as f64,
                    phi[(ix_p2 * ny + iy) * nz + iz] as f64,
                    eps_tie,
                );

                // +y face
                let y_fc = y + 0.5 * wy;
                let df_y = wx.min(wz).max(1.0e-6);
                let mut area_y = 0.0;
                for &u in &su {
                    for &v in &su {
                        let pf = eval_world([x + u * wx, y_fc, z + v * wz]);
                        area_y += (0.5 + pf * (5.0 / df_y)).clamp(0.0, 1.0);
                    }
                }
                let mut fc_y = f64::INFINITY;
                for dy_seg in [-wy / 3.0, -wy / 6.0, 0.0, wy_p / 6.0, wy_p / 3.0] {
                    fc_y = fc_y.min(eval_world([x, y_fc + dy_seg, z]));
                }
                let oy = seal_thin_axis(
                    area_y * 0.04,
                    fc_y,
                    phi[(ix * ny + iy_m1) * nz + iz] as f64,
                    p_c,
                    phi[(ix * ny + iy_p1) * nz + iz] as f64,
                    phi[(ix * ny + iy_p2) * nz + iz] as f64,
                    eps_tie,
                );

                // +z face
                let z_fc = z + 0.5 * wz;
                let df_z = wx.min(wy).max(1.0e-6);
                let mut area_z = 0.0;
                for &u in &su {
                    for &v in &su {
                        let pf = eval_world([x + u * wx, y + v * wy, z_fc]);
                        area_z += (0.5 + pf * (5.0 / df_z)).clamp(0.0, 1.0);
                    }
                }
                let mut fc_z = f64::INFINITY;
                for dz_seg in [-wz / 3.0, -wz / 6.0, 0.0, wz_p / 6.0, wz_p / 3.0] {
                    fc_z = fc_z.min(eval_world([x, y, z_fc + dz_seg]));
                }
                let oz = seal_thin_axis(
                    area_z * 0.04,
                    fc_z,
                    phi[(ix * ny + iy) * nz + iz_m1] as f64,
                    p_c,
                    phi[(ix * ny + iy) * nz + iz_p1] as f64,
                    phi[(ix * ny + iy) * nz + iz_p2] as f64,
                    eps_tie,
                );

                cells[idx]._1._1._2 = ifg::Complex {
                    re: p_c as f32,
                    im: chi as f32,
                };
                cells[idx]._1._2._2._2 = ifg::Vec3 {
                    x: ox as f32,
                    y: oy as f32,
                    z: oz as f32,
                };
            }
        }
    }
}

fn seal_thin_axis(
    raw_op: f64,
    fc_min: f64,
    p_ll: f64,
    p_l: f64,
    p_r: f64,
    p_rr: f64,
    eps_tie: f64,
) -> f64 {
    let thin_between = p_l > 0.0 && p_r > 0.0 && fc_min <= 0.0;
    let thin_at_l = p_l <= 0.0 && p_ll > 0.0 && p_r > 0.0 && p_r <= p_ll + eps_tie;
    let thin_at_r = p_r <= 0.0 && p_l > 0.0 && p_rr > 0.0 && p_l <= p_rr + eps_tie;
    if thin_between || thin_at_l || thin_at_r {
        0.0
    } else {
        raw_op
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

fn towing_col_names() -> Vec<String> {
    vec![
        "step".into(),
        "t_s".into(),
        "water_vol_m3".into(),
        "ke_j".into(),
        "fx_n".into(),
        "fz_n".into(),
        "fz_dyn_n".into(),
        "max_co".into(),
    ]
}

fn alloc_towing_cols() -> Vec<Vec<f64>> {
    Vec::new()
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
        columns: towing_col_names(),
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

fn upload_if_brick(
    rt: &Runtime,
    brick: &SdfBrickArtifact,
) -> Result<
    (
        Buffer<f32>,
        Buffer<i32>,
        Buffer<f32>,
        ifg::SdfTwoLevelDims,
        ifg::SdfTwoLevelGeom_lay_F32,
    ),
    String,
> {
    let pool_slice = if brick.pool.is_empty() {
        &[0.0f32; 8][..]
    } else {
        brick.pool.as_slice()
    };
    let slots_slice = if brick.slots.is_empty() {
        &[-1i32; 1][..]
    } else {
        brick.slots.as_slice()
    };
    let pool = rt.buffer_from_slice(pool_slice).map_err(|e| e.to_string())?;
    let slots = rt
        .buffer_from_slice(slots_slice)
        .map_err(|e| e.to_string())?;
    let coarse = rt
        .buffer_from_slice(&brick.coarse)
        .map_err(|e| e.to_string())?;
    let m = &brick.meta;
    let bdims = ifg::SdfTwoLevelDims {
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
    let bgeom = ifg::SdfTwoLevelGeom_lay_F32 {
        fineOrigin: ifg::Vec3 {
            x: m.origin[0] as f32,
            y: m.origin[1] as f32,
            z: m.origin[2] as f32,
        },
        fineSpacing: ifg::Vec3 {
            x: m.spacing[0] as f32,
            y: m.spacing[1] as f32,
            z: m.spacing[2] as f32,
        },
        coarseOrigin: ifg::Vec3 {
            x: m.coarse.origin[0] as f32,
            y: m.coarse.origin[1] as f32,
            z: m.coarse.origin[2] as f32,
        },
        coarseSpacing: ifg::Vec3 {
            x: m.coarse.spacing[0] as f32,
            y: m.coarse.spacing[1] as f32,
            z: m.coarse.spacing[2] as f32,
        },
        symValue: m.sym_value as f32,
    };
    Ok((pool, slots, coarse, bdims, bgeom))
}
