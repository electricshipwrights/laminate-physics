//! Forward GPU/CPU 6-DOF Coupled RK4 Seakeeping Solver with 5-level Geometric Multigrid
//! (`hullwave.lay`, `hullwave_rk4.lay`, `hullwave_coupled.lay`), optional M6 waterline-clipped
//! degree-3 harmonic WLS surface quadrature & Doctors (2003) dry-transom BC (`hullwave_surface.lay`),
//! and optional M7 2-way potential-split VLM submerged lifting hydrofoils with circular-buffer
//! trailing vortex-ring wakes (`hullwave_vlm.lay`).
//!
//! Runs natively on Apple Silicon Metal (`f32`) or C99 CPU (`f32`) via `lam_rt::Runtime`,
//! replacing the inline Objective-C++ `hw_sc_*` engine from `scripts/validate_hullwave_surface.py`.

use std::f64::consts::PI;

use lam_artifacts::{MeshArtifact, SdfBrickArtifact, TableArtifact};
use lam_rt::{Buffer, Runtime};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::forward_common::{
    AutoreleasePool, ForwardGridGpu, ForwardSurfaceGpu, cpl_dims_tup, cpl_v3, cutcell_hw_to_cpl,
    cutcell_hw_to_rk4, cutcell_hw_to_surf, cutcell_hw_to_vlm, default_gmg_max_it,
    default_gmg_rtol, default_radius_factor, default_true, euler_zyx_to_quat, eval_wls_split,
    hw_sdf_pose, quat_deriv, quat_normalize, quat_to_euler_zyx_deg_unyawed, quat_to_rot,
    quat_yaw_unyawed, rk4_dims_tup, rk4_sdf_pose, rk4_v3, solve_small_linear, surf_dims_tup,
    surf_quat, surf_v3, unyaw_quat, vlm_eval_forces_f32, vlm_quat, vlm_transform_f32, vlm_v3,
};
use crate::grid::{
    HullBrickMetrics, TankGridSpec, build_wsig, radial_sponge, relaxation_coeff,
    smoothstep_relaxation_coeff,
};
use crate::hullwave_coupled_gen as cpl;
use crate::hullwave_gen as hw;
use crate::hullwave_rk4_gen as rk4;
use crate::hullwave_surface_gen as surf;
use crate::hullwave_vlm_gen as vlm;
use crate::roll_damping::{
    VerticalForceLedger, extract_station_sections_from_tris, hull_vertical_damping_stations,
};
use crate::seakeeping_td::{TdRigidSpec, TdSeakeepingResult, TdWaveSpec};
use crate::steady_forward::{TransomMode, transom_dry_frac_doctors};

/// Body-frame submerged lifting hydrofoil VLM lattice with circular-buffer trailing vortex wake.
#[derive(Clone, Debug)]
pub struct CoupledVlmFoilSpec {
    pub panels: Vec<vlm::HwVlmPanel_lay_F32>,
    pub te_idx_map: Vec<i32>,
    pub n_span: usize,
    pub n_wake_rows: usize,
    pub wake_eps: f64,
    pub vlm_iters: usize,
}

impl CoupledVlmFoilSpec {
    /// Builds a body-frame rectangular submerged hydrofoil in HullWave's `+x = bow` frame
    /// (`LE` at `x_center + 0.5*chord`, `TE` at `x_center - 0.5*chord`, positive `alpha_deg` = nose-up).
    #[allow(clippy::too_many_arguments)]
    pub fn rectangular_wing(
        span: f64,
        chord: f64,
        x_center: f64,
        z_sub: f64,
        alpha_deg: f64,
        n_chord: usize,
        n_span: usize,
        n_wake_rows: usize,
    ) -> Self {
        let nc = n_chord.max(1);
        let ns = n_span.max(2);
        let nw_rows = n_wake_rows.max(4);
        let valid_dims = span.is_finite()
            && span > 0.0
            && chord.is_finite()
            && chord > 0.0
            && x_center.is_finite()
            && z_sub.is_finite()
            && alpha_deg.is_finite();
        let eff_span = if valid_dims { span } else { 0.0 };
        let eff_chord = if valid_dims { chord } else { 0.0 };
        let alpha = if valid_dims { alpha_deg.to_radians() } else { 0.0 };
        let (sa, ca) = alpha.sin_cos();

        let y_edges: Vec<f64> = (0..=ns)
            .map(|i| -0.5 * eff_span + eff_span * (i as f64) / (ns as f64))
            .collect();
        let s_edges: Vec<f64> = (0..=nc).map(|i| (i as f64) / (nc as f64)).collect();
        let mut s_v = vec![0.0; nc + 1];
        let mut s_c = vec![0.0; nc];
        for ic in 0..nc {
            let ds = s_edges[ic + 1] - s_edges[ic];
            s_v[ic] = s_edges[ic] + 0.25 * ds;
            s_c[ic] = s_edges[ic] + 0.75 * ds;
        }
        s_v[nc] = 1.0 + 0.25 * (s_edges[nc] - s_edges[nc - 1]);

        let surf_pt = |s_frac: f64, y: f64| -> vlm::Vec3 {
            // HullWave +x = bow: s=0 (LE) at +0.5*chord, s=1 (TE) at -0.5*chord
            let xi = (0.5 - s_frac) * eff_chord;
            let xr = xi * ca;
            let zr = xi * sa;
            vlm::Vec3 {
                x: (x_center + xr) as f32,
                y: y as f32,
                z: (z_sub + zr) as f32,
            }
        };
        // Upward normal for nose-up pitch alpha about +y (tilts slightly aft in -x)
        let n_up = vlm::Vec3 {
            x: (-sa) as f32,
            y: 0.0,
            z: ca as f32,
        };
        let core_eps = if valid_dims {
            (0.04 * (eff_chord / nc as f64).min(eff_span / ns as f64)).max(1.0e-4) as f32
        } else {
            0.0
        };

        let nb = nc * ns;
        let mut panels = Vec::with_capacity(nb);
        let mut te_idx_map = vec![0i32; ns];
        for ic in 0..nc {
            let (s0, s1, sc) = (s_v[ic], s_v[ic + 1], s_c[ic]);
            let ds_c = (s_edges[ic + 1] - s_edges[ic]) * eff_chord;
            for ispan in 0..ns {
                let (y0, y1) = (y_edges[ispan], y_edges[ispan + 1]);
                let ym = 0.5 * (y0 + y1);
                let dy = (y1 - y0).abs();
                let area = if valid_dims { (ds_c * dy) as f32 } else { 0.0 };
                let idx = ic * ns + ispan;
                panels.push(vlm::HwVlmPanel_lay_F32 {
                    p0: surf_pt(s0, y0),
                    p1: surf_pt(s0, y1),
                    p2: surf_pt(s1, y1),
                    p3: surf_pt(s1, y0),
                    xc: surf_pt(sc, ym),
                    n: n_up,
                    area,
                    coreEps: core_eps,
                    foilId: 0,
                    upIdx: if ic > 0 {
                        ((ic - 1) * ns + ispan) as i32
                    } else {
                        -1
                    },
                    isTe: if ic + 1 == nc { 1 } else { 0 },
                    spanIdx: ispan as i32,
                });
                if ic + 1 == nc {
                    te_idx_map[ispan] = idx as i32;
                }
            }
        }
        Self {
            panels,
            te_idx_map,
            n_span: ns,
            n_wake_rows: nw_rows,
            wake_eps: if valid_dims {
                (core_eps as f64).max(1.0e-3)
            } else {
                0.0
            },
            vlm_iters: 2,
        }
    }

    /// Concatenates multiple body-frame VLM foils (e.g. tandem main + aft stabilizer) into a
    /// single lattice, shifting `foilId`, `upIdx`, `spanIdx`, and `te_idx_map` offsets.
    pub fn concat(foils: &[Self]) -> Result<Self, String> {
        if foils.is_empty() {
            return Err("CoupledVlmFoilSpec::concat requires at least one foil".to_string());
        }
        let mut out_panels = Vec::new();
        let mut out_te = Vec::new();
        let mut nb_off = 0usize;
        let mut ns_off = 0usize;
        let mut foil_id_off = 0i32;
        let mut max_wake_rows = 0usize;
        let mut max_vlm_iters = 0usize;
        let mut max_wake_eps = 0.0_f64;
        for f in foils {
            f.validate()?;
            let nb_off_i32 = i32::try_from(nb_off).map_err(|_| "panel offset overflow")?;
            let ns_off_i32 = i32::try_from(ns_off).map_err(|_| "span offset overflow")?;
            let mut local_max_fid = 0i32;
            for p in &f.panels {
                if p.foilId < 0 {
                    return Err(format!(
                        "CoupledVlmFoilSpec::concat requires non-negative foilId (got {})",
                        p.foilId
                    ));
                }
                local_max_fid = local_max_fid.max(p.foilId);
                let mut q = *p;
                q.foilId = foil_id_off
                    .checked_add(p.foilId)
                    .ok_or_else(|| "foilId overflow".to_string())?;
                if q.upIdx >= 0 {
                    q.upIdx = q
                        .upIdx
                        .checked_add(nb_off_i32)
                        .ok_or_else(|| "upIdx overflow".to_string())?;
                }
                q.spanIdx = q
                    .spanIdx
                    .checked_add(ns_off_i32)
                    .ok_or_else(|| "spanIdx overflow".to_string())?;
                out_panels.push(q);
            }
            for &ti in &f.te_idx_map {
                out_te.push(
                    ti.checked_add(nb_off_i32)
                        .ok_or_else(|| "te_idx_map overflow".to_string())?,
                );
            }
            nb_off = nb_off
                .checked_add(f.panels.len())
                .ok_or_else(|| "total panel count overflow".to_string())?;
            ns_off = ns_off
                .checked_add(f.n_span)
                .ok_or_else(|| "total span count overflow".to_string())?;
            foil_id_off = foil_id_off
                .checked_add(local_max_fid)
                .and_then(|v| v.checked_add(1))
                .ok_or_else(|| "foilId offset overflow".to_string())?;
            max_wake_rows = max_wake_rows.max(f.n_wake_rows);
            max_vlm_iters = max_vlm_iters.max(f.vlm_iters);
            max_wake_eps = max_wake_eps.max(f.wake_eps);
        }
        let out = Self {
            panels: out_panels,
            te_idx_map: out_te,
            n_span: ns_off,
            n_wake_rows: max_wake_rows,
            wake_eps: max_wake_eps,
            vlm_iters: max_vlm_iters,
        };
        out.validate()?;
        Ok(out)
    }

    /// Validates all panel geometry, topology indices, and wake parameters before GPU/CPU dispatch.
    pub fn validate(&self) -> Result<(), String> {
        if self.panels.is_empty() {
            return Err("CoupledVlmFoilSpec.panels must be non-empty".to_string());
        }
        if self.n_span == 0 {
            return Err("CoupledVlmFoilSpec.n_span must be >= 1".to_string());
        }
        if self.n_wake_rows < 2 {
            return Err(format!(
                "CoupledVlmFoilSpec.n_wake_rows must be >= 2 (got {})",
                self.n_wake_rows
            ));
        }
        if self.te_idx_map.len() != self.n_span {
            return Err(format!(
                "CoupledVlmFoilSpec.te_idx_map length ({}) must equal n_span ({})",
                self.te_idx_map.len(),
                self.n_span
            ));
        }
        if !self.wake_eps.is_finite() || self.wake_eps <= 0.0 {
            return Err(format!(
                "CoupledVlmFoilSpec.wake_eps must be positive and finite (got {})",
                self.wake_eps
            ));
        }
        if self.vlm_iters == 0 {
            return Err("CoupledVlmFoilSpec.vlm_iters must be >= 1".to_string());
        }
        let nb = self.panels.len();
        self.n_wake_rows
            .checked_mul(self.n_span)
            .ok_or_else(|| "CoupledVlmFoilSpec wake ring count overflow".to_string())?;
        for (i, &ti) in self.te_idx_map.iter().enumerate() {
            if ti < 0 || (ti as usize) >= nb {
                return Err(format!(
                    "CoupledVlmFoilSpec.te_idx_map[{i}]={ti} out of bounds [0, {nb})"
                ));
            }
        }
        let v3_ok = |v: vlm::Vec3| v.x.is_finite() && v.y.is_finite() && v.z.is_finite();
        for (i, p) in self.panels.iter().enumerate() {
            if !(v3_ok(p.p0) && v3_ok(p.p1) && v3_ok(p.p2) && v3_ok(p.p3) && v3_ok(p.xc) && v3_ok(p.n))
            {
                return Err(format!("CoupledVlmFoilSpec.panels[{i}] contains non-finite coordinates"));
            }
            if !p.area.is_finite() || p.area <= 0.0 {
                return Err(format!(
                    "CoupledVlmFoilSpec.panels[{i}].area must be positive and finite (got {})",
                    p.area
                ));
            }
            if !p.coreEps.is_finite() || p.coreEps <= 0.0 {
                return Err(format!(
                    "CoupledVlmFoilSpec.panels[{i}].coreEps must be positive and finite (got {})",
                    p.coreEps
                ));
            }
            if p.upIdx != -1 && (p.upIdx < 0 || (p.upIdx as usize) >= nb) {
                return Err(format!(
                    "CoupledVlmFoilSpec.panels[{i}].upIdx={} out of bounds [-1, {nb})",
                    p.upIdx
                ));
            }
            if p.spanIdx < 0 || (p.spanIdx as usize) >= self.n_span {
                return Err(format!(
                    "CoupledVlmFoilSpec.panels[{i}].spanIdx={} out of bounds [0, {})",
                    p.spanIdx, self.n_span
                ));
            }
        }
        Ok(())
    }
}

/// Optional prescribed harmonic translational motion along a constrained DOF (`0=x, 1=y, 2=z`)
/// with a `C^2` quintic smoothstep startup ramp.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, JsonSchema)]
pub struct CoupledForcedMotion {
    /// Translational DOF index (`0` = surge, `1` = sway, `2` = heave; must be constrained in `dof_mask`).
    pub dof: usize,
    /// Harmonic oscillation amplitude [m].
    pub amp: f64,
    /// Angular frequency [rad/s].
    pub omega: f64,
    /// Smoothstep startup ramp duration [s] (`0` = impulsive).
    #[serde(default)]
    pub ramp_t: f64,
}

/// Configuration for the forward Metal/CPU 6-DOF Coupled RK4 + M6 WLS + M7 VLM solver.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct CoupledSeakeepingConfig {
    /// Forward vessel speed [m/s].
    #[serde(default)]
    pub speed: f64,
    /// Water density [kg/m^3].
    #[serde(default = "default_rho")]
    pub rho: f64,
    /// Gravitational acceleration [m/s^2].
    #[serde(default = "default_grav")]
    pub grav: f64,
    /// Free-surface 4th-order upwind stabilization coefficient (`>= 0`).
    #[serde(default = "default_upwind")]
    pub upwind: f64,
    /// Optional hull wave-transparency fade-in duration [s] (`0` = disabled).
    #[serde(default)]
    pub t_fade: f64,
    /// RK4 time step [s].
    #[serde(default = "default_dt")]
    pub dt: f64,
    /// Number of RK4 steps.
    #[serde(default = "default_steps")]
    pub steps: usize,
    /// First step included in force/motion RMS averaging window.
    #[serde(default)]
    pub avg_start_step: usize,
    /// Superpose linear Airy incident wave onto initial free surface at `t = 0`.
    #[serde(default = "default_true")]
    pub superpose_waves: bool,
    /// Stern-transom ventilation BC (`auto`, `wet`, or `dry`; active when a hull mesh is supplied).
    #[serde(default)]
    pub transom_mode: TransomMode,
    /// Optional explicit `[dry_frac, sep_frac]` override in `[0, 1]` bypassing `transom_mode`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transom_bc_override: Option<[f64; 2]>,
    /// Inner 5-level GMG-PCG relative tolerance (clamped to `>= 2e-6` in `f32`).
    #[serde(default = "default_gmg_rtol")]
    pub rtol: f64,
    /// Inner 5-level GMG-PCG maximum iterations per solve.
    #[serde(default = "default_gmg_max_it")]
    pub max_pcg_it: i32,
    /// Enable 15-point sigma-grid cross terms (falls back to 7-point on `NOCONVERGE`).
    #[serde(default = "default_true")]
    pub use_cross: bool,
    /// Degree-3 harmonic WLS stencil radius factor.
    #[serde(default = "default_radius_factor")]
    pub radius_factor: f64,
    /// Use M6 waterline-clipped harmonic WLS surface forces when a `MeshArtifact` is provided.
    #[serde(default = "default_true")]
    pub use_surface_wls: bool,
    /// Optional linear viscous bare-hull roll damping `B_44,lin` [N*m*s/rad].
    #[serde(default)]
    pub roll_damp_lin: f64,
    /// Optional quadratic viscous bare-hull roll damping `B_44,quad` [N*m*s^2/rad^2].
    #[serde(default)]
    pub roll_damp_quad: f64,
    /// Rotate brick/mesh 180 deg about `+z` so canonical `forward = -x` hulls advance along `+x`.
    #[serde(default)]
    pub yaw180: bool,
    /// Include the hull SDF brick in cut-cell assembly & force integration (`false` for foil-only runs).
    #[serde(default = "default_true")]
    pub has_hull: bool,
    /// Optional prescribed harmonic translational motion along a constrained DOF.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub forced_motion: Option<CoupledForcedMotion>,
    /// Optional smoothstep radial sponge `[r_in, r_out]` [m] overriding rectangular boundary sponges.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub radial_sponge: Option<[f64; 2]>,
    /// Use smoothstep `s^2*(3 - 2*s)` instead of cubic `s^3` for rectangular boundary sponges.
    #[serde(default)]
    pub smoothstep_sponge: bool,
    /// Optional cosine speed startup ramp duration [s] (`0` = impulsive steady speed).
    #[serde(default)]
    pub speed_ramp_t: f64,
    /// Minimum aft-normal component `|n_x|` (within `0.08 * L` of stern) to classify a face as transom (default `0.50`; `0.85` for cruiser-stern hulls like KCS).
    #[serde(default = "default_transom_nx_thresh")]
    pub transom_nx_thresh: f64,
    /// Enable opt-in sectional vertical/pitch cross-flow eddy damping (Faltinsen 1990 / Ikeda
    /// bilge-radius geometry, `B_W` excluded via `VerticalForceLedger`; default `false`,
    /// matching `CALIBRATION_MANIFEST.json`).
    #[serde(default)]
    pub vertical_eddy_damping: bool,
    /// Forward-speed linear cross-flow coefficient `c_speed` when `vertical_eddy_damping` is
    /// enabled (default `0.7`, matching `CALIBRATION_MANIFEST.json`).
    #[serde(default = "default_vertical_eddy_c_speed")]
    pub vertical_eddy_c_speed: f64,
    /// Prevent sub-grid free-surface air-pocket unzipping beneath flat downward-facing hull
    /// overhangs (e.g., cruiser sterns) during explicit RK4 waterplane classification (default
    /// `true`; automatically disabled on hulls with a submerged flat transom).
    #[serde(default = "default_true")]
    pub overhang_cavity_guard: bool,
}

fn default_transom_nx_thresh() -> f64 {
    0.50
}

fn default_vertical_eddy_c_speed() -> f64 {
    0.7
}

fn default_rho() -> f64 {
    1000.0
}
fn default_grav() -> f64 {
    9.81
}
fn default_upwind() -> f64 {
    0.5
}
fn default_dt() -> f64 {
    0.02
}
fn default_steps() -> usize {
    20
}

impl Default for CoupledSeakeepingConfig {
    fn default() -> Self {
        Self {
            speed: 0.0,
            rho: default_rho(),
            grav: default_grav(),
            upwind: default_upwind(),
            t_fade: 0.0,
            dt: default_dt(),
            steps: default_steps(),
            avg_start_step: 0,
            superpose_waves: true,
            transom_mode: TransomMode::Auto,
            transom_bc_override: None,
            rtol: default_gmg_rtol(),
            max_pcg_it: default_gmg_max_it(),
            use_cross: true,
            radius_factor: default_radius_factor(),
            use_surface_wls: true,
            roll_damp_lin: 0.0,
            roll_damp_quad: 0.0,
            yaw180: false,
            has_hull: true,
            forced_motion: None,
            radial_sponge: None,
            smoothstep_sponge: false,
            speed_ramp_t: 0.0,
            transom_nx_thresh: default_transom_nx_thresh(),
            vertical_eddy_damping: false,
            vertical_eddy_c_speed: default_vertical_eddy_c_speed(),
            overhang_cavity_guard: true,
        }
    }
}

/// Calm-water hydrostatic force, moment, displaced volume, and wetted area evaluated on a
/// waterline-clipped surface triangle mesh (`hw_surf_clip_f32` + `hw_surf_hydrostatics_f32`).
#[derive(Clone, Copy, Debug)]
pub struct CalmMeshHydrostatics {
    pub force: [f64; 3],
    pub moment: [f64; 3],
    pub volume_m3: f64,
    pub wetted_area_m2: f64,
    pub lcb_m: f64,
}

/// Per-step diagnostic snapshot emitted to observers after each RK4 step.
#[derive(Clone, Copy, Debug)]
pub struct CoupledStepSnapshot {
    pub step: usize,
    pub t_end: f64,
    pub added_mass: [f64; 36],
    pub f0_hydro: [f64; 6],
    pub f_hydro: [f64; 6],
    pub foil_added_mass: [f64; 36],
    pub foil_force_total: [f64; 6],
    pub foil_force_circ: [f64; 3],
}

/// Per-step 6-DOF pose and free-surface snapshot passed to [`HullwaveCoupledSolver::rollout_with_frame_observer`].
#[derive(Clone, Copy, Debug)]
pub struct CoupledStepFrame<'a> {
    pub step: usize,
    pub t_end: f64,
    pub cg0: [f64; 3],
    pub x_g: [f64; 3],
    pub quat: [f64; 4],
    pub f_hydro: [f64; 6],
    pub eta: &'a [f32],
    pub x_nodes: &'a [f64],
    pub y_nodes: &'a [f64],
}

/// Solver diagnostics from a forward coupled 6-DOF RK4 seakeeping rollout.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct CoupledSeakeepingDiagnostics {
    pub solver: String,
    pub used_surface_wls: bool,
    pub has_vlm: bool,
    pub n_solves: usize,
    pub pcg_fallbacks: usize,
    pub last_n_wet: usize,
    pub last_n_ok: usize,
    pub last_dry_frac: f64,
    pub last_added_mass_diag: [f64; 6],
    pub last_foil_force_n: Option<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_foil_circ_force_n: Option<[f64; 3]>,
}

/// Complete output of a forward coupled 6-DOF seakeeping rollout: canonical [`TdSeakeepingResult`] + diagnostics.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct CoupledSeakeepingReport {
    #[serde(flatten)]
    pub result: TdSeakeepingResult,
    pub diagnostics: CoupledSeakeepingDiagnostics,
}

/// Forward GPU/CPU 6-DOF Coupled RK4 + 5-level GMG + M6 WLS + M7 VLM HullWave solver bundle.
pub struct HullwaveCoupledSolver {
    hw_k: hw::HullwaveKernels,
    rk4_k: rk4::HullwaveRk4Kernels,
    cpl_k: cpl::HullwaveCoupledKernels,
    surf_k: surf::HullwaveSurfaceKernels,
    vlm_k: vlm::HullwaveVlmKernels,
}

impl HullwaveCoupledSolver {
    pub fn new(rt: &Runtime) -> Result<Self, String> {
        let hw_k = hw::HullwaveKernels::new(rt).map_err(|e| e.to_string())?;
        let rk4_k = rk4::HullwaveRk4Kernels::new(rt).map_err(|e| e.to_string())?;
        let cpl_k = cpl::HullwaveCoupledKernels::new(rt).map_err(|e| e.to_string())?;
        let surf_k = surf::HullwaveSurfaceKernels::new(rt).map_err(|e| e.to_string())?;
        let vlm_k = vlm::HullwaveVlmKernels::new(rt).map_err(|e| e.to_string())?;
        Ok(Self {
            hw_k,
            rk4_k,
            cpl_k,
            surf_k,
            vlm_k,
        })
    }

    pub fn runtime(&self) -> &Runtime {
        self.hw_k.runtime()
    }

    /// Evaluates exact calm-water (`eta = 0`) waterline-clipped mesh hydrostatics using the
    /// compiled `hw_surf_clip_f32` and `hw_surf_hydrostatics_f32` kernels.
    #[allow(clippy::too_many_arguments)]
    pub fn calm_water_mesh_hydrostatics(
        &self,
        mesh: &MeshArtifact,
        yaw180: bool,
        cg: [f64; 3],
        pivot: [f64; 3],
        quat: [f64; 4],
        rho: f64,
        grav: f64,
    ) -> Result<CalmMeshHydrostatics, String> {
        let _pool = AutoreleasePool::new();
        let rt = self.runtime();
        let tris = crate::steady_forward::pack_surf_tris_from_mesh(mesh, yaw180);
        if tris.is_empty() {
            return Err("calm_water_mesh_hydrostatics requires a non-empty mesh".to_string());
        }
        let nt = tris.len();
        let nt2 = 2 * nt;
        let rot = quat_to_rot(quat);
        let (mut wx_min, mut wx_max) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut wy_min, mut wy_max) = (f64::INFINITY, f64::NEG_INFINITY);
        for t in &tris {
            for v in [t.v0, t.v1, t.v2] {
                let d = [
                    (v.x as f64) - pivot[0],
                    (v.y as f64) - pivot[1],
                    (v.z as f64) - pivot[2],
                ];
                let wx = cg[0] + rot[0] * d[0] + rot[1] * d[1] + rot[2] * d[2];
                let wy = cg[1] + rot[3] * d[0] + rot[4] * d[1] + rot[5] * d[2];
                wx_min = wx_min.min(wx);
                wx_max = wx_max.max(wx);
                wy_min = wy_min.min(wy);
                wy_max = wy_max.max(wy);
            }
        }
        let x_pad = 0.25 * (wx_max - wx_min).abs().max(0.5);
        let y_pad = 0.25 * (wy_max - wy_min).abs().max(0.5);
        let (x0, x1) = (wx_min - x_pad, wx_max + x_pad);
        let (y0, y1) = (wy_min - y_pad, wy_max + y_pad);
        let (nx, ny) = (41usize, 21usize);
        let xs: Vec<f32> = (0..nx)
            .map(|i| (x0 + (x1 - x0) * (i as f64) / ((nx - 1) as f64)) as f32)
            .collect();
        let ys: Vec<f32> = (0..ny)
            .map(|i| (y0 + (y1 - y0) * (i as f64) / ((ny - 1) as f64)) as f32)
            .collect();
        let btris = rt.buffer_from_slice(&tris).map_err(|e| e.to_string())?;
        let beta = rt.alloc_zeroed::<f32>(nx * ny).map_err(|e| e.to_string())?;
        let bx = rt.buffer_from_slice(&xs).map_err(|e| e.to_string())?;
        let by = rt.buffer_from_slice(&ys).map_err(|e| e.to_string())?;
        let bshape = rt.alloc_zeroed::<i32>(nt2).map_err(|e| e.to_string())?;
        let bwet = self
            .surf_k
            .hw_surf_clip_f32(
                &btris,
                &beta,
                &bx,
                &by,
                &bshape,
                surf_v3(cg),
                surf_v3(pivot),
                surf_quat(quat),
                surf::Tuple2 {
                    _1: nx as i32,
                    _2: ny as i32,
                },
            )
            .map_err(|e| e.to_string())?;
        let hyd = self
            .surf_k
            .hw_surf_hydrostatics_f32(&bwet, surf_v3(cg), rho as f32, grav as f32)
            .map_err(|e| e.to_string())?;
        let fz = hyd.force.z as f64;
        let my = hyd.moment.y as f64;
        Ok(CalmMeshHydrostatics {
            force: [hyd.force.x as f64, hyd.force.y as f64, fz],
            moment: [hyd.moment.x as f64, my, hyd.moment.z as f64],
            volume_m3: hyd.volume as f64,
            wetted_area_m2: hyd.wettedArea as f64,
            lcb_m: cg[0] - my / fz.abs().max(1.0e-12),
        })
    }

    /// Runs a forward 4-stage RK4 coupled 6-DOF seakeeping rollout on Apple Metal GPU or C99 CPU,
    /// returning the canonical [`CoupledSeakeepingReport`] and per-step [`TableArtifact`].
    ///
    /// Note: When `foil` is supplied, full 2-way VLM-to-hull Bernoulli surface coupling requires a
    /// surface `mesh` (with `use_surface_wls = true`); without a mesh, the VLM wake/surface split
    /// and foil circulatory + added-mass loads remain active while hull pressures use cut-cell `phi_r`.
    #[allow(clippy::too_many_arguments)]
    pub fn rollout(
        &self,
        tank: &TankGridSpec,
        brick: &SdfBrickArtifact,
        mesh: Option<&MeshArtifact>,
        foil: Option<&CoupledVlmFoilSpec>,
        rigid: &TdRigidSpec,
        waves: &[TdWaveSpec],
        cfg: &CoupledSeakeepingConfig,
    ) -> Result<(CoupledSeakeepingReport, TableArtifact), String> {
        self.rollout_with_observer(tank, brick, mesh, foil, rigid, waves, cfg, |_| {})
    }

    /// Runs a forward 4-stage RK4 coupled 6-DOF rollout, invoking `on_step` after each RK4 step
    /// with full added-mass, acceleration-independent force, and VLM diagnostic snapshots.
    #[allow(clippy::too_many_arguments)]
    pub fn rollout_with_observer<F>(
        &self,
        tank: &TankGridSpec,
        brick: &SdfBrickArtifact,
        mesh: Option<&MeshArtifact>,
        foil: Option<&CoupledVlmFoilSpec>,
        rigid: &TdRigidSpec,
        waves: &[TdWaveSpec],
        cfg: &CoupledSeakeepingConfig,
        on_step: F,
    ) -> Result<(CoupledSeakeepingReport, TableArtifact), String>
    where
        F: FnMut(CoupledStepSnapshot),
    {
        self.rollout_with_frame_observer(tank, brick, mesh, foil, rigid, waves, cfg, on_step, |_| {})
    }

    /// Runs a forward 4-stage RK4 coupled 6-DOF rollout, invoking both `on_step` (force/added-mass
    /// diagnostics) and `on_frame` (borrowed 6-DOF state + free-surface elevation `eta`) after each step.
    #[allow(clippy::too_many_arguments)]
    pub fn rollout_with_frame_observer<F, G>(
        &self,
        tank: &TankGridSpec,
        brick: &SdfBrickArtifact,
        mesh: Option<&MeshArtifact>,
        foil: Option<&CoupledVlmFoilSpec>,
        rigid: &TdRigidSpec,
        waves: &[TdWaveSpec],
        cfg: &CoupledSeakeepingConfig,
        mut on_step: F,
        mut on_frame: G,
    ) -> Result<(CoupledSeakeepingReport, TableArtifact), String>
    where
        F: FnMut(CoupledStepSnapshot),
        G: FnMut(CoupledStepFrame<'_>),
    {
        let _pool = AutoreleasePool::new();
        tank.validate()?;
        if !cfg.dt.is_finite() || cfg.dt <= 0.0 {
            return Err(format!("dt must be positive and finite, got {}", cfg.dt));
        }
        if cfg.steps == 0 {
            return Err("steps must be >= 1".to_string());
        }
        if !cfg.speed.is_finite() {
            return Err(format!("speed must be finite, got {}", cfg.speed));
        }
        if !cfg.rho.is_finite() || cfg.rho <= 0.0 {
            return Err(format!("rho must be positive and finite, got {}", cfg.rho));
        }
        if !cfg.grav.is_finite() || cfg.grav <= 0.0 {
            return Err(format!("grav must be positive and finite, got {}", cfg.grav));
        }
        if !cfg.upwind.is_finite() || cfg.upwind < 0.0 {
            return Err(format!("upwind must be non-negative and finite, got {}", cfg.upwind));
        }
        if !cfg.t_fade.is_finite() || cfg.t_fade < 0.0 {
            return Err(format!("t_fade must be non-negative and finite, got {}", cfg.t_fade));
        }
        if !cfg.speed_ramp_t.is_finite() || cfg.speed_ramp_t < 0.0 {
            return Err(format!(
                "speed_ramp_t must be non-negative and finite, got {}",
                cfg.speed_ramp_t
            ));
        }
        if !cfg.transom_nx_thresh.is_finite()
            || cfg.transom_nx_thresh <= 0.0
            || cfg.transom_nx_thresh > 1.0
        {
            return Err(format!(
                "transom_nx_thresh must be in (0, 1], got {}",
                cfg.transom_nx_thresh
            ));
        }
        if !cfg.vertical_eddy_c_speed.is_finite() || cfg.vertical_eddy_c_speed < 0.0 {
            return Err(format!(
                "vertical_eddy_c_speed must be non-negative and finite, got {}",
                cfg.vertical_eddy_c_speed
            ));
        }
        if let Some([dry_f, sep_f]) = cfg.transom_bc_override
            && (!(0.0..=1.0).contains(&dry_f) || !(0.0..=1.0).contains(&sep_f))
        {
            return Err(format!(
                "transom_bc_override entries must be finite in [0, 1], got [{dry_f}, {sep_f}]"
            ));
        }
        if !cfg.rtol.is_finite() || cfg.rtol <= 0.0 {
            return Err(format!("rtol must be positive and finite, got {}", cfg.rtol));
        }
        if cfg.max_pcg_it <= 0 {
            return Err(format!("max_pcg_it must be >= 1, got {}", cfg.max_pcg_it));
        }
        if !cfg.radius_factor.is_finite() || cfg.radius_factor <= 0.0 {
            return Err(format!(
                "radius_factor must be positive and finite, got {}",
                cfg.radius_factor
            ));
        }
        if !cfg.roll_damp_lin.is_finite() || cfg.roll_damp_lin < 0.0 {
            return Err(format!(
                "roll_damp_lin must be non-negative and finite, got {}",
                cfg.roll_damp_lin
            ));
        }
        if !cfg.roll_damp_quad.is_finite() || cfg.roll_damp_quad < 0.0 {
            return Err(format!(
                "roll_damp_quad must be non-negative and finite, got {}",
                cfg.roll_damp_quad
            ));
        }
        if let Some([r_in, r_out]) = cfg.radial_sponge
            && (!r_in.is_finite() || !r_out.is_finite() || r_in < 0.0 || r_out <= r_in)
        {
            return Err(format!(
                "radial_sponge must satisfy 0 <= r_in < r_out (got [{r_in}, {r_out}])"
            ));
        }
        if !rigid.mass_kg.is_finite() || rigid.mass_kg < 0.0 {
            return Err(format!("rigid.mass_kg must be non-negative and finite, got {}", rigid.mass_kg));
        }
        if !rigid.omega_moor.is_finite() || rigid.omega_moor < 0.0 {
            return Err(format!("rigid.omega_moor must be non-negative and finite, got {}", rigid.omega_moor));
        }
        let check_arr3 = |name: &str, a: [f64; 3], nonneg: bool| -> Result<(), String> {
            for (i, &v) in a.iter().enumerate() {
                if !v.is_finite() || (nonneg && v < 0.0) {
                    return Err(format!("rigid.{name}[{i}] is invalid: {v}"));
                }
            }
            Ok(())
        };
        check_arr3("cg0", rigid.cg0, false)?;
        check_arr3("pivot", rigid.pivot, false)?;
        check_arr3("rpy0_rad", rigid.rpy0_rad, false)?;
        check_arr3("vel0", rigid.vel0, false)?;
        check_arr3("omega0", rigid.omega0, false)?;
        check_arr3("inertia_b", rigid.inertia_b, true)?;
        check_arr3("f_tare", rigid.f_tare, false)?;
        check_arr3("m_tare", rigid.m_tare, false)?;
        check_arr3("pos_lim", rigid.pos_lim, true)?;
        if !rigid.demihull_offset.is_finite() || rigid.demihull_offset < 0.0 {
            return Err(format!(
                "demihull_offset must be finite and >= 0, got {}",
                rigid.demihull_offset
            ));
        }
        if rigid.demihull_offset > 1.0e-9 && brick.meta.sym_axis != 1 {
            return Err(format!(
                "catamaran demihull_offset={} requires a port-starboard symmetric SDF brick (sym_axis == 1, got {})",
                rigid.demihull_offset, brick.meta.sym_axis
            ));
        }
        for (idx, w) in waves.iter().enumerate() {
            if !w.amp_m.is_finite() || w.amp_m < 0.0 {
                return Err(format!(
                    "wave[{idx}].amp_m must be non-negative and finite, got {}",
                    w.amp_m
                ));
            }
            if !w.heading_deg.is_finite() || !w.phase_rad.is_finite() {
                return Err(format!("wave[{idx}] heading_deg/phase_rad must be finite"));
            }
            if w.amp_m > 0.0 && (!w.wavelength_m.is_finite() || w.wavelength_m <= 0.0) {
                return Err(format!(
                    "wave[{idx}].wavelength_m must be positive and finite, got {}",
                    w.wavelength_m
                ));
            }
        }
        if let Some(fspec) = foil {
            fspec.validate()?;
        }
        if let Some(fm) = cfg.forced_motion {
            if fm.dof >= 3 {
                return Err(format!("forced_motion.dof must be in 0..3, got {}", fm.dof));
            }
            if !fm.amp.is_finite() || !fm.omega.is_finite() || fm.omega < 0.0 || !fm.ramp_t.is_finite() || fm.ramp_t < 0.0 {
                return Err(format!("forced_motion has invalid parameters: {fm:?}"));
            }
        }

        let mut ws = CoupledWorkspace::new(self, tank, brick, mesh, foil, rigid, waves, cfg)?;

        // Auto-resolve mass from calm-water buoyancy when rigid.mass_kg <= 0
        if ws.mass <= 0.0 {
            if !ws.has_hull {
                return Err("has_hull=false requires an explicit positive rigid.mass_kg".to_string());
            }
            let fz0 = ws.probe_calm_buoyancy()?;
            if fz0 <= 1.0e-9 {
                return Err(format!(
                    "auto-resolved calm-water buoyancy Fz={fz0:.3} N is non-positive; pass mass_kg explicitly"
                ));
            }
            ws.mass = fz0 / ws.grav;
            ws.finalize_inertia(brick);
        }

        // Superpose linear Airy incident wave onto initial free surface at t = 0
        if cfg.superpose_waves && !ws.waves.is_empty() {
            ws.superpose_wave(0.0, 0.0)?;
        }

        let steps = cfg.steps;
        let dt = cfg.dt;
        let u_spd = cfg.speed;
        let avg_start = cfg.avg_start_step.min(steps.saturating_sub(1));

        let mut rows = Vec::with_capacity(steps);
        let mut sum_f = [0.0f64; 3];
        let mut sum_m = [0.0f64; 3];
        let mut sum_mot_sq = [0.0f64; 3];
        let mut sum_acc_sq = [0.0f64; 3];
        let mut avg_count = 0usize;
        let mut limit_hits = 0i32;

        let cg0 = ws.state.x_g;

        for step in 0..steps {
            let t0 = (step as f64) * dt;
            ws.step_rk4(dt, t0, u_spd, cfg.speed_ramp_t)?;

            // Enforce position limits if configured
            for ax in 0..3 {
                let lim = rigid.pos_lim[ax];
                if lim > 0.0 {
                    let dz = ws.state.x_g[ax] - cg0[ax];
                    if dz.abs() > lim {
                        ws.state.x_g[ax] = cg0[ax] + dz.clamp(-lim, lim);
                        ws.state.v_g[ax] = 0.0;
                        limit_hits += 1;
                    }
                }
            }

            let t1 = ((step + 1) as f64) * dt;
            on_step(CoupledStepSnapshot {
                step,
                t_end: t1,
                added_mass: ws.last_a,
                f0_hydro: ws.last_f0_hydro,
                f_hydro: ws.last_f_hydro,
                foil_added_mass: ws.last_foil_a,
                foil_force_total: ws.last_foil_f,
                foil_force_circ: ws.last_foil_circ_f,
            });
            on_frame(CoupledStepFrame {
                step,
                t_end: t1,
                cg0,
                x_g: ws.state.x_g,
                quat: ws.state.q,
                f_hydro: ws.last_f_hydro,
                eta: &ws.eta,
                x_nodes: &tank.x,
                y_nodes: &tank.y,
            });
            let rpy_deg = quat_to_euler_zyx_deg_unyawed(ws.state.q, cfg.yaw180);
            let f = [ws.last_f_hydro[0], ws.last_f_hydro[1], ws.last_f_hydro[2]];
            let m = [ws.last_f_hydro[3], ws.last_f_hydro[4], ws.last_f_hydro[5]];
            let a = [ws.last_accel[0], ws.last_accel[1], ws.last_accel[2]];

            rows.push(vec![
                t1,
                ws.state.x_g[0],
                ws.state.x_g[1],
                ws.state.x_g[2],
                rpy_deg[0],
                rpy_deg[1],
                rpy_deg[2],
                f[0],
                f[1],
                f[2],
                m[0],
                m[1],
                m[2],
            ]);

            if step >= avg_start {
                avg_count += 1;
                for i in 0..3 {
                    sum_f[i] += f[i];
                    sum_m[i] += m[i];
                    sum_acc_sq[i] += a[i] * a[i];
                }
                let dz = ws.state.x_g[2] - cg0[2];
                let roll_r = rpy_deg[0].to_radians();
                let pitch_r = rpy_deg[1].to_radians();
                sum_mot_sq[0] += dz * dz;
                sum_mot_sq[1] += roll_r * roll_r;
                sum_mot_sq[2] += pitch_r * pitch_r;
            }
        }

        let inv_n = 1.0 / (avg_count.max(1) as f64);
        let mean_force_n = [sum_f[0] * inv_n, sum_f[1] * inv_n, sum_f[2] * inv_n];
        let mean_moment_nm = [sum_m[0] * inv_n, sum_m[1] * inv_n, sum_m[2] * inv_n];
        let mean_mot_sq = [
            sum_mot_sq[0] * inv_n,
            sum_mot_sq[1] * inv_n,
            sum_mot_sq[2] * inv_n,
        ];
        let mean_acc_sq = [
            sum_acc_sq[0] * inv_n,
            sum_acc_sq[1] * inv_n,
            sum_acc_sq[2] * inv_n,
        ];
        let final_rpy_deg = quat_to_euler_zyx_deg_unyawed(ws.state.q, cfg.yaw180);

        let res = TdSeakeepingResult {
            backend: self.runtime().backend().to_string(),
            precision: "f32".to_string(),
            grid_dims: [ws.nx, ws.ny, ws.nz],
            steps,
            dt,
            dof_mask: rigid.dof_mask,
            mass_kg: ws.mass,
            final_cg: ws.state.x_g,
            final_rpy_deg,
            final_vel: ws.state.v_g,
            final_omega: ws.state.omega,
            mean_force_n,
            mean_moment_nm,
            mean_mot_sq,
            mean_acc_sq,
            rms_heave_m: mean_mot_sq[0].sqrt(),
            rms_roll_deg: mean_mot_sq[1].sqrt().to_degrees(),
            rms_pitch_deg: mean_mot_sq[2].sqrt().to_degrees(),
            rms_az_mps2: mean_acc_sq[2].sqrt(),
            mean_surge_resistance_n: -mean_force_n[0],
            limit_hits,
        };

        let used_surf = ws.use_surface_wls && ws.surf.nt > 0;
        let solver_tag = match (used_surf, ws.has_vlm) {
            (true, true) => "hullwave_forward_rk4_wls_vlm",
            (true, false) => "hullwave_forward_rk4_wls",
            (false, true) => "hullwave_forward_rk4_cutcell_vlm",
            (false, false) => "hullwave_forward_rk4_cutcell",
        };
        let mut am_diag = [0.0f64; 6];
        for i in 0..6 {
            am_diag[i] = ws.last_a[i * 6 + i];
        }
        let diag = CoupledSeakeepingDiagnostics {
            solver: solver_tag.to_string(),
            used_surface_wls: used_surf,
            has_vlm: ws.has_vlm,
            n_solves: ws.n_solves,
            pcg_fallbacks: ws.pcg_fallbacks,
            last_n_wet: ws.last_n_wet,
            last_n_ok: ws.last_n_ok,
            last_dry_frac: ws.last_dry_frac,
            last_added_mass_diag: am_diag,
            last_foil_force_n: if ws.has_vlm {
                Some([ws.last_foil_f[0], ws.last_foil_f[1], ws.last_foil_f[2]])
            } else {
                None
            },
            last_foil_circ_force_n: if ws.has_vlm {
                Some(ws.last_foil_circ_f)
            } else {
                None
            },
        };

        let table = crate::seakeeping_td::build_td_seakeeping_table(
            "HullWave Forward 6-DOF Coupled RK4 Seakeeping Timeseries",
            cfg.speed,
            &res,
            rows,
            true,
        );

        Ok((
            CoupledSeakeepingReport {
                result: res,
                diagnostics: diag,
            },
            table,
        ))
    }
}

// ============================================================================
// Internal Coupled 6-DOF + GMG + M6 WLS + M7 VLM RK4 Workspace
// ============================================================================

#[derive(Clone, Copy, Debug)]
struct BodyState {
    x_g: [f64; 3],
    q: [f64; 4],
    v_g: [f64; 3],
    omega: [f64; 3],
}

#[derive(Clone, Copy, Debug)]
struct WaveComp {
    amp: f64,
    k: f64,
    omega: f64,
    cos_b: f64,
    sin_b: f64,
    phase: f64,
    beta_rad: f64,
}

#[derive(Clone, Copy, Debug)]
struct VerticalEddyStation {
    r_x_body: f64,
    r_y_body: f64,
    b_quad: f64,
}

struct CoupledWorkspace<'a> {
    solver: &'a HullwaveCoupledSolver,
    nx: usize,
    ny: usize,
    nz: usize,
    n: usize,
    nf: usize,
    max_nh: usize,
    h_depth: f64,
    grav: f64,
    rho: f64,
    upwind: f64,
    rtol: f64,
    radius_factor: f64,
    max_pcg_it: i32,
    use_cross: bool,
    use_surface_wls: bool,
    has_hull: bool,
    forced_motion: Option<CoupledForcedMotion>,
    demihull_offset: f64,

    mass: f64,
    i_body: [f64; 9],
    pivot: [f64; 3],
    dof_free: [bool; 6],
    omega_moor: f64,
    f_tare: [f64; 3],
    m_tare: [f64; 3],
    roll_damp_lin: f64,
    roll_damp_quad: f64,
    vertical_eddy_c_speed: f64,
    vertical_eddy_stations: Vec<VerticalEddyStation>,
    overhang_cavity_guard: bool,
    transom_mode: TransomMode,
    transom_bc_override: Option<[f64; 2]>,
    fade_dur: f64,
    superpose_waves: bool,
    yaw180: bool,
    yaw0_rad: f64,

    x0: BodyState,
    state: BodyState,

    waves: Vec<WaveComp>,
    bwaves: Option<Buffer<cpl::HwWaveComp_lay_F32>>,

    // Shared tank, brick & surface GPU workspaces
    g: ForwardGridGpu,
    surf: ForwardSurfaceGpu,
    bzero_nf_i32: Buffer<i32>,

    // Optional VLM foil state
    has_vlm: bool,
    vlm_nb: usize,
    vlm_ns: usize,
    vlm_n_wake_rows: usize,
    vlm_head_row: i32,
    vlm_prev_row: i32,
    vlm_has_prev: i32,
    vlm_iters: usize,
    vlm_wake_eps: f64,
    vlm_phi_valid: bool,
    bvlm_panels: Option<Buffer<vlm::HwVlmPanel_lay_F32>>,
    bvlm_te_idx: Option<Buffer<i32>>,
    bvlm_wake_zero: Option<Buffer<vlm::HwVlmRing_lay_F32>>,
    bvlm_uext_zero: Option<Buffer<vlm::Vec3>>,
    vlm_wake: Vec<vlm::HwVlmRing_lay_F32>,
    vlm_gamma_cur: Vec<f32>,
    vlm_has_gamma_prev: bool,
    vlm_t_prev: f64,
    vlm_vg_prev: [f64; 3],
    vlm_omega_prev: [f64; 3],
    vlm_gamma_prev: Vec<f32>,
    vlm_has_stage0: bool,
    vlm_t_stage0: f64,
    vlm_vg_stage0: [f64; 3],
    vlm_omega_stage0: [f64; 3],
    vlm_gamma_stage0: Vec<f32>,
    phi_s_r_warm: Vec<f32>,

    // Mutable free-surface & potential warm-start buffers
    eta: Vec<f32>,
    phi_s: Vec<f32>,
    eta0: Vec<f32>,
    phi_s0: Vec<f32>,
    phi_warm: Vec<f32>,
    psi0_warm: Vec<f32>,
    psi_warm: [Vec<f32>; 6],

    // Diagnostics
    last_a: [f64; 36],
    last_f0_hydro: [f64; 6],
    last_f_hydro: [f64; 6],
    last_accel: [f64; 6],
    last_foil_a: [f64; 36],
    last_foil_f: [f64; 6],
    last_foil_circ_f: [f64; 3],
    last_n_wet: usize,
    last_n_ok: usize,
    last_dry_frac: f64,
    n_solves: usize,
    pcg_fallbacks: usize,
}

impl<'a> CoupledWorkspace<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        solver: &'a HullwaveCoupledSolver,
        tank: &TankGridSpec,
        brick: &SdfBrickArtifact,
        mesh: Option<&MeshArtifact>,
        foil: Option<&CoupledVlmFoilSpec>,
        rigid: &TdRigidSpec,
        waves_in: &[TdWaveSpec],
        cfg: &CoupledSeakeepingConfig,
    ) -> Result<Self, String> {
        let rt = solver.runtime();
        let (nx, ny, nz) = tank.dims();
        let n = nx * ny * nz;
        let nf = nx * ny;

        let wsig_f64 = build_wsig(&tank.sig)?;
        let nu = if let Some([r_in, r_out]) = cfg.radial_sponge {
            radial_sponge(&tank.x, &tank.y, r_in, r_out, tank.nu_max)
        } else if cfg.smoothstep_sponge {
            smoothstep_relaxation_coeff(
                &tank.x,
                &tank.y,
                tank.nu_max,
                tank.sponge_xmin,
                tank.sponge_xmax,
                tank.sponge_ymin,
                tank.sponge_ymax,
            )
        } else {
            relaxation_coeff(
                &tank.x,
                &tank.y,
                tank.nu_max,
                tank.sponge_xmin,
                tank.sponge_xmax,
                tank.sponge_ymin,
                tank.sponge_ymax,
            )
        };
        let g = ForwardGridGpu::new(rt, tank, brick, &nu, wsig_f64)?;
        let bzero_nf_i32 = rt.alloc_zeroed::<i32>(nf).map_err(|e| e.to_string())?;
        let surf = ForwardSurfaceGpu::new_with_thresh(
            rt,
            mesh,
            &brick.meta,
            cfg.yaw180,
            rigid.demihull_offset,
            rigid.cg0[2] - rigid.pivot[2],
            cfg.transom_nx_thresh,
        )?;

        let vertical_eddy_stations = if cfg.vertical_eddy_damping && cfg.has_hull {
            if let Some(m_art) = mesh {
                let tris_f64: Vec<[f64; 9]> = m_art
                    .tris
                    .iter()
                    .map(|t| {
                        [
                            t[0] as f64,
                            t[1] as f64,
                            t[2] as f64,
                            t[3] as f64,
                            t[4] as f64,
                            t[5] as f64,
                            t[6] as f64,
                            t[7] as f64,
                            t[8] as f64,
                        ]
                    })
                    .collect();
                let z_wl_body = rigid.pivot[2] - rigid.cg0[2];
                let sections = extract_station_sections_from_tris(&tris_f64, 40, z_wl_body);
                let (rows, _) = hull_vertical_damping_stations(
                    cfg.rho,
                    &sections,
                    rigid.pivot[0],
                    1.0,
                    cfg.vertical_eddy_c_speed,
                    &VerticalForceLedger::default(),
                )?;
                let mirror_demihull = if rigid.demihull_offset.abs() > 1.0e-9 {
                    let y_max = m_art
                        .tris
                        .iter()
                        .flat_map(|t| [t[1].abs(), t[4].abs(), t[7].abs()])
                        .fold(0.0f32, f32::max) as f64;
                    y_max <= 1.01 * rigid.demihull_offset.abs()
                } else {
                    false
                };
                let mut stations = Vec::with_capacity(if mirror_demihull {
                    rows.len() * 2
                } else {
                    rows.len()
                });
                for r in &rows {
                    if r[2] <= 0.0 {
                        continue;
                    }
                    if mirror_demihull {
                        let dy = rigid.demihull_offset.abs();
                        stations.push(VerticalEddyStation {
                            r_x_body: r[0],
                            r_y_body: dy,
                            b_quad: r[2],
                        });
                        stations.push(VerticalEddyStation {
                            r_x_body: r[0],
                            r_y_body: -dy,
                            b_quad: r[2],
                        });
                    } else {
                        stations.push(VerticalEddyStation {
                            r_x_body: r[0],
                            r_y_body: 0.0,
                            b_quad: r[2],
                        });
                    }
                }
                stations
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };

        // Incident wave components (filter non-zero amplitudes)
        let waves: Vec<WaveComp> = waves_in
            .iter()
            .filter(|w| w.amp_m > 0.0)
            .map(|w| {
                let k = 2.0 * PI / w.wavelength_m.max(1.0e-3);
                let omega = (cfg.grav * k * (k * tank.h_depth).tanh())
                    .sqrt()
                    .max(1.0e-6);
                let beta_rad = w.heading_deg.to_radians();
                WaveComp {
                    amp: w.amp_m,
                    k,
                    omega,
                    cos_b: beta_rad.cos(),
                    sin_b: beta_rad.sin(),
                    phase: w.phase_rad,
                    beta_rad,
                }
            })
            .collect();
        let bwaves = if waves.len() > 1 {
            let comps: Vec<cpl::HwWaveComp_lay_F32> = waves
                .iter()
                .map(|w| cpl::HwWaveComp_lay_F32 {
                    amp: w.amp as f32,
                    k: w.k as f32,
                    omega: w.omega as f32,
                    cosB: w.cos_b as f32,
                    sinB: w.sin_b as f32,
                    phase: w.phase as f32,
                })
                .collect();
            Some(rt.buffer_from_slice(&comps).map_err(|e| e.to_string())?)
        } else {
            None
        };

        // Optional M7 VLM submerged lifting foil setup
        let (
            has_vlm,
            vlm_nb,
            vlm_ns,
            vlm_n_wake_rows,
            vlm_iters,
            vlm_wake_eps,
            bvlm_panels,
            bvlm_te_idx,
            bvlm_wake_zero,
            bvlm_uext_zero,
            vlm_wake,
        ) = if let Some(fspec) = foil {
            let nb = fspec.panels.len();
            let ns = fspec.n_span;
            let nr = fspec.n_wake_rows;
            let nw = nr * ns;
            let z3 = vlm::Vec3 {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            };
            let empty_ring = vlm::HwVlmRing_lay_F32 {
                p0: z3,
                p1: z3,
                p2: z3,
                p3: z3,
                gamma: 0.0,
                coreEps: fspec.wake_eps as f32,
            };
            (
                true,
                nb,
                ns,
                nr,
                fspec.vlm_iters,
                fspec.wake_eps,
                Some(
                    rt.buffer_from_slice(&fspec.panels)
                        .map_err(|e| e.to_string())?,
                ),
                Some(
                    rt.buffer_from_slice(&fspec.te_idx_map)
                        .map_err(|e| e.to_string())?,
                ),
                Some(
                    rt.buffer_from_slice(&[empty_ring])
                        .map_err(|e| e.to_string())?,
                ),
                Some(
                    rt.buffer_from_slice(&vec![z3; nb])
                        .map_err(|e| e.to_string())?,
                ),
                vec![empty_ring; nw],
            )
        } else {
            (false, 0, 0, 0, 0, 1.0e-3, None, None, None, None, Vec::new())
        };

        let mut q0 = euler_zyx_to_quat(rigid.rpy0_rad);
        if cfg.yaw180 {
            // Compose q * q_yaw180 where q_yaw180 = (0, 0, 0, 1) -> (-z, y, -x, w)
            q0 = [-q0[3], q0[2], -q0[1], q0[0]];
        }
        quat_normalize(&mut q0);
        let yaw0_rad = quat_yaw_unyawed(q0, cfg.yaw180);

        let mut dof_free = [false; 6];
        for i in 0..6 {
            dof_free[i] = (rigid.dof_mask & (1 << i)) != 0;
        }
        let mut v0 = rigid.vel0;
        let mut w0 = rigid.omega0;
        for i in 0..3 {
            if !dof_free[i] {
                v0[i] = 0.0;
            }
            if !dof_free[3 + i] {
                w0[i] = 0.0;
            }
        }
        let init_state = BodyState {
            x_g: rigid.cg0,
            q: q0,
            v_g: v0,
            omega: w0,
        };

        let mut ws = Self {
            solver,
            nx,
            ny,
            nz,
            n,
            nf,
            max_nh: n,
            h_depth: tank.h_depth,
            grav: cfg.grav,
            rho: cfg.rho,
            upwind: cfg.upwind,
            rtol: cfg.rtol,
            radius_factor: cfg.radius_factor,
            max_pcg_it: cfg.max_pcg_it,
            use_cross: cfg.use_cross,
            use_surface_wls: cfg.use_surface_wls,
            has_hull: cfg.has_hull,
            forced_motion: cfg.forced_motion,
            demihull_offset: rigid.demihull_offset,
            mass: rigid.mass_kg,
            i_body: [
                rigid.inertia_b[0],
                0.0,
                0.0,
                0.0,
                rigid.inertia_b[1],
                0.0,
                0.0,
                0.0,
                rigid.inertia_b[2],
            ],
            pivot: rigid.pivot,
            dof_free,
            omega_moor: rigid.omega_moor,
            f_tare: rigid.f_tare,
            m_tare: rigid.m_tare,
            roll_damp_lin: cfg.roll_damp_lin,
            roll_damp_quad: cfg.roll_damp_quad,
            vertical_eddy_c_speed: cfg.vertical_eddy_c_speed,
            vertical_eddy_stations,
            overhang_cavity_guard: cfg.overhang_cavity_guard,
            transom_mode: cfg.transom_mode,
            transom_bc_override: cfg.transom_bc_override,
            fade_dur: cfg.t_fade,
            superpose_waves: cfg.superpose_waves,
            yaw180: cfg.yaw180,
            yaw0_rad,
            x0: init_state,
            state: init_state,
            waves,
            bwaves,
            g,
            surf,
            bzero_nf_i32,
            has_vlm,
            vlm_nb,
            vlm_ns,
            vlm_n_wake_rows,
            vlm_head_row: 0,
            vlm_prev_row: 0,
            vlm_has_prev: 0,
            vlm_iters,
            vlm_wake_eps,
            vlm_phi_valid: false,
            bvlm_panels,
            bvlm_te_idx,
            bvlm_wake_zero,
            bvlm_uext_zero,
            vlm_wake,
            vlm_gamma_cur: vec![0.0f32; vlm_nb],
            vlm_has_gamma_prev: false,
            vlm_t_prev: 0.0,
            vlm_vg_prev: [0.0; 3],
            vlm_omega_prev: [0.0; 3],
            vlm_gamma_prev: vec![0.0f32; vlm_nb],
            vlm_has_stage0: false,
            vlm_t_stage0: 0.0,
            vlm_vg_stage0: [0.0; 3],
            vlm_omega_stage0: [0.0; 3],
            vlm_gamma_stage0: vec![0.0f32; vlm_nb],
            phi_s_r_warm: vec![0.0f32; nf],
            eta: vec![0.0f32; nf],
            phi_s: vec![0.0f32; nf],
            eta0: vec![0.0f32; nf],
            phi_s0: vec![0.0f32; nf],
            phi_warm: vec![0.0f32; n],
            psi0_warm: vec![0.0f32; n],
            psi_warm: std::array::from_fn(|_| vec![0.0f32; n]),
            last_a: [0.0; 36],
            last_f0_hydro: [0.0; 6],
            last_f_hydro: [0.0; 6],
            last_accel: [0.0; 6],
            last_foil_a: [0.0; 36],
            last_foil_f: [0.0; 6],
            last_foil_circ_f: [0.0; 3],
            last_n_wet: 0,
            last_n_ok: 0,
            last_dry_frac: 0.0,
            n_solves: 0,
            pcg_fallbacks: 0,
        };
        if ws.mass > 0.0 {
            ws.finalize_inertia(brick);
        }
        Ok(ws)
    }

    fn finalize_inertia(&mut self, brick: &SdfBrickArtifact) {
        let hm = HullBrickMetrics::from_brick(brick);
        let l = hm.length.max(0.2);
        let b = hm.beam.max(0.08);
        let t = (hm.z_max - hm.z_min).max(0.05);
        let off2 = self.demihull_offset * self.demihull_offset;
        if self.i_body[0] <= 0.0 {
            self.i_body[0] = (self.mass * ((0.35 * b).powi(2) + off2)).max(1.0e-4);
        }
        if self.i_body[4] <= 0.0 {
            self.i_body[4] = (self.mass * (0.25 * l).powi(2)).max(1.0e-4);
        }
        if self.i_body[8] <= 0.0 {
            self.i_body[8] =
                (self.mass * ((0.25 * l).powi(2) + (0.20 * t).powi(2) + off2)).max(1.0e-4);
        }
    }

    fn probe_calm_buoyancy(&mut self) -> Result<f64, String> {
        let rt = self.solver.runtime();
        let s = self.state;
        let beta = rt.buffer_from_slice(&self.eta).map_err(|e| e.to_string())?;
        if self.use_surface_wls && self.surf.nt > 0 {
            let xg_s = surf_v3(s.x_g);
            let bwet = self
                .surf
                .clip_f32(&self.solver.surf_k, &self.g, &beta, s.x_g, self.pivot, s.q)?;
            let hyd = self
                .solver
                .surf_k
                .hw_surf_hydrostatics_f32(&bwet, xg_s, self.rho as f32, self.grav as f32)
                .map_err(|e| e.to_string())?;
            return Ok(hyd.force.z as f64);
        }
        let cut_hw_vec = self
            .g
            .assemble_cutcell_f32(&self.solver.hw_k, &beta, self.h_depth, self.hw_pose(&s))?;
        let cut_rk4 = cutcell_hw_to_rk4(&cut_hw_vec);
        let bcut_rk4 = rt.buffer_from_slice(&cut_rk4).map_err(|e| e.to_string())?;
        let z3 = rk4::Vec3 {
            x: 0.0,
            y: 0.0,
            z: 0.0,
        };
        let fb = self
            .solver
            .rk4_k
            .hw1_cutcell_forces_f32(
                &self.g.bzero_n,
                &self.g.bzero_n,
                &bcut_rk4,
                &self.g.bzero_nf,
                &beta,
                &self.g.bx,
                &self.g.by,
                &self.g.bsig,
                self.h_depth as f32,
                self.rho as f32,
                self.grav as f32,
                0.0,
                z3,
                z3,
                rk4_v3(s.x_g),
                rk4_dims_tup(self.nx, self.ny, self.nz),
            )
            .map_err(|e| e.to_string())?;
        Ok(fb.force.z as f64)
    }

    fn hw_pose(&self, s: &BodyState) -> hw::SdfPose_lay_F32 {
        let xg = if self.has_hull {
            s.x_g
        } else {
            [s.x_g[0], s.x_g[1], 1.0e6]
        };
        hw_sdf_pose(xg, self.pivot, s.q, self.demihull_offset)
    }

    fn rk4_pose(&self, s: &BodyState) -> rk4::SdfPose_lay_F32 {
        let xg = if self.has_hull {
            s.x_g
        } else {
            [s.x_g[0], s.x_g[1], 1.0e6]
        };
        rk4_sdf_pose(xg, self.pivot, s.q, self.demihull_offset)
    }

    /// Area-weighted bilinear free-surface elevation above a submerged VLM foil with a local
    /// panel-scale corner clearance guard so mirror images remain non-singular even on shallow
    /// high-AR foils.
    fn vlm_mean_eta(&self, wp_vec: &[vlm::HwVlmWorldPanel_lay_F32]) -> f64 {
        let mut eta_wsum = 0.0_f64;
        let mut eta_usum = 0.0_f64;
        let mut area_sum = 0.0_f64;
        let mut max_panel_area = 0.0_f64;
        let mut max_z = -1.0e30_f64;
        for p in wp_vec {
            let px = p.xc.x as f64;
            let py = p.xc.y as f64;
            for zc in [p.xc.z, p.p0.z, p.p1.z, p.p2.z, p.p3.z] {
                let zv = zc as f64;
                if zv > max_z {
                    max_z = zv;
                }
            }
            let ak = (p.area as f64).abs();
            if ak > max_panel_area {
                max_panel_area = ak;
            }
            area_sum += ak;
            let e_loc = if self.nx >= 2 && self.ny >= 2 {
                let mut lo_x = 0usize;
                let mut hi_x = self.nx - 2;
                while lo_x < hi_x {
                    let mid = (lo_x + hi_x + 1) >> 1;
                    if (self.g.x_f32[mid] as f64) <= px {
                        lo_x = mid;
                    } else {
                        hi_x = mid - 1;
                    }
                }
                let mut lo_y = 0usize;
                let mut hi_y = self.ny - 2;
                while lo_y < hi_y {
                    let mid = (lo_y + hi_y + 1) >> 1;
                    if (self.g.y_f32[mid] as f64) <= py {
                        lo_y = mid;
                    } else {
                        hi_y = mid - 1;
                    }
                }
                let ix = lo_x;
                let iy = lo_y;
                let dx = (self.g.x_f32[ix + 1] - self.g.x_f32[ix]) as f64;
                let dy = (self.g.y_f32[iy + 1] - self.g.y_f32[iy]) as f64;
                let tx = if dx > 1.0e-12 {
                    ((px - self.g.x_f32[ix] as f64) / dx).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let ty = if dy > 1.0e-12 {
                    ((py - self.g.y_f32[iy] as f64) / dy).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let e00 = self.eta[ix * self.ny + iy] as f64;
                let e10 = self.eta[(ix + 1) * self.ny + iy] as f64;
                let e01 = self.eta[ix * self.ny + (iy + 1)] as f64;
                let e11 = self.eta[(ix + 1) * self.ny + (iy + 1)] as f64;
                (1.0 - tx) * (1.0 - ty) * e00
                    + tx * (1.0 - ty) * e10
                    + (1.0 - tx) * ty * e01
                    + tx * ty * e11
            } else if self.nx >= 1 && self.ny >= 1 {
                self.eta[0] as f64
            } else {
                0.0
            };
            eta_wsum += ak * e_loc;
            eta_usum += e_loc;
        }
        let mean_eta = if area_sum > 1.0e-12 {
            eta_wsum / area_sum
        } else if !wp_vec.is_empty() {
            eta_usum / (wp_vec.len() as f64)
        } else {
            0.0
        };
        let h_panel = max_panel_area.max(1.0e-10).sqrt();
        let z_min = max_z + 0.05 * h_panel;
        if mean_eta > z_min { mean_eta } else { z_min }
    }

    fn wave_transparency(&self, t: f64) -> f64 {
        if !self.superpose_waves || self.waves.is_empty() || self.fade_dur <= 0.0 {
            return 0.0;
        }
        if t <= 0.0 {
            return 1.0;
        }
        if t >= self.fade_dur {
            return 0.0;
        }
        0.5 * (1.0 + (PI * t / self.fade_dur).cos())
    }

    fn eval_airy_target(&self, t: f64, s_frame: f64) -> Result<(Vec<f32>, Vec<f32>), String> {
        if self.waves.is_empty() {
            return Ok((vec![0.0f32; self.nf], vec![0.0f32; self.nf]));
        }
        if let Some(bw) = &self.bwaves {
            let out_c = self
                .solver
                .cpl_k
                .hw_irreg_wave_target_f32(
                    &self.g.bx,
                    &self.g.by,
                    &self.bzero_nf_i32,
                    bw,
                    t as f32,
                    s_frame as f32,
                    self.grav as f32,
                    cpl::Tuple2_2 {
                        _1: self.nx as i32,
                        _2: self.ny as i32,
                    },
                )
                .map_err(|e| e.to_string())?
                .to_vec();
            let e_t: Vec<f32> = out_c.iter().map(|c| c.re).collect();
            let p_t: Vec<f32> = out_c.iter().map(|c| c.im).collect();
            return Ok((e_t, p_t));
        }
        let w = self.waves[0];
        let amp_phi = self.grav * w.amp / w.omega;
        let mut e_t = vec![0.0f32; self.nf];
        let mut p_t = vec![0.0f32; self.nf];
        for ix in 0..self.nx {
            let xv = (self.g.x_f32[ix] as f64) + s_frame;
            for iy in 0..self.ny {
                let yv = self.g.y_f32[iy] as f64;
                let th = w.k * xv * w.cos_b + w.k * yv * w.sin_b - w.omega * t + w.phase;
                let ij = ix * self.ny + iy;
                e_t[ij] = (w.amp * th.cos()) as f32;
                p_t[ij] = (amp_phi * th.sin()) as f32;
            }
        }
        Ok((e_t, p_t))
    }

    fn superpose_wave(&mut self, t: f64, s_frame: f64) -> Result<(), String> {
        let (e_t, p_t) = self.eval_airy_target(t, s_frame)?;
        for i in 0..self.nf {
            self.eta[i] += e_t[i];
            self.phi_s[i] += p_t[i];
        }
        Ok(())
    }

    fn add_airy_vel_at_pts(&self, t: f64, s_frame: f64, pts: &[vlm::Vec3], vel_io: &mut [vlm::Vec3]) {
        for w in &self.waves {
            if w.amp <= 0.0 || w.omega <= 1.0e-12 {
                continue;
            }
            let e2kh = (-2.0 * w.k * self.h_depth).exp();
            let c_inv = (self.grav * w.amp * w.k / w.omega) / (1.0 + e2kh);
            let kx = w.k * w.cos_b;
            let ky = w.k * w.sin_b;
            let ph_base = kx * s_frame - w.omega * t + w.phase;
            for (pt, vel) in pts.iter().zip(vel_io.iter_mut()) {
                let px = pt.x as f64;
                let py = pt.y as f64;
                let pz = (pt.z as f64).min(0.0);
                let th = kx * px + ky * py + ph_base;
                let ekz = (w.k * pz).exp();
                let e2kzh = (-2.0 * w.k * (pz + self.h_depth)).exp();
                let cekz = c_inv * ekz;
                let uh = cekz * (1.0 + e2kzh) * th.cos();
                let uz = cekz * (1.0 - e2kzh) * th.sin();
                vel.x += (uh * w.cos_b) as f32;
                vel.y += (uh * w.sin_b) as f32;
                vel.z += uz as f32;
            }
        }
    }

    /// Adds `cw * (u_orb(q.pos) . q.norm)` to active WLS Neumann boundary conditions during
    /// wave-transparency fade-in (`t < t_fade`), matching `hwCutCellWaveRhsCore` (`vTot = v0 + cw * u_orb`).
    fn add_airy_vel_wls_queries(
        &self,
        t: f64,
        s_frame: f64,
        cw: f64,
        queries: &mut [surf::HwWlsQuery_lay_F32],
    ) {
        if cw <= 1.0e-9 || self.waves.is_empty() {
            return;
        }
        for w in &self.waves {
            if w.amp <= 0.0 || w.omega <= 1.0e-12 {
                continue;
            }
            let e2kh = (-2.0 * w.k * self.h_depth).exp();
            let c_inv = (self.grav * w.amp * w.k / w.omega) / (1.0 + e2kh);
            let kx = w.k * w.cos_b;
            let ky = w.k * w.sin_b;
            let ph_base = kx * s_frame - w.omega * t + w.phase;
            for q in queries.iter_mut() {
                if q.active <= 0.5 {
                    continue;
                }
                let px = q.pos.x as f64;
                let py = q.pos.y as f64;
                // Clamp elevation to `z <= 0` (matching linear Airy domain of validity,
                // avoiding unphysical `exp(k*z)` overshoot above the mean waterline `z = 0`).
                let pz = (q.pos.z as f64).max(-self.h_depth).min(0.0);
                let th = kx * px + ky * py + ph_base;
                let ekz = (w.k * pz).exp();
                let e2kzh = (-2.0 * w.k * (pz + self.h_depth)).exp();
                let cekz = c_inv * ekz;
                let uh = cekz * (1.0 + e2kzh) * th.cos();
                let uz = cekz * (1.0 - e2kzh) * th.sin();
                let un = uh * w.cos_b * (q.norm.x as f64)
                    + uh * w.sin_b * (q.norm.y as f64)
                    + uz * (q.norm.z as f64);
                q.gn += (cw * un) as f32;
            }
        }
    }

    fn run_pcg<F>(
        &mut self,
        bop: &Buffer<hw::HwCutCellOp_lay_F32>,
        mgs: &[Buffer<hw::HwMgCell_lay_F32>],
        brhs: &Buffer<f32>,
        warm: &[f32],
        build_fallback_rhs: F,
    ) -> Result<Vec<f32>, String>
    where
        F: FnOnce(&Self) -> Result<Buffer<f32>, String>,
    {
        let mut n_solves = self.n_solves;
        let mut fallbacks = self.pcg_fallbacks;
        let sol = self.g.run_pcg_with_fallback(
            self.solver.runtime(),
            &self.solver.hw_k,
            bop,
            mgs,
            brhs,
            warm,
            self.use_cross,
            self.rtol,
            self.max_pcg_it,
            &mut n_solves,
            &mut fallbacks,
            || build_fallback_rhs(self),
        );
        self.n_solves = n_solves;
        self.pcg_fallbacks = fallbacks;
        sol
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_wls_split(
        &self,
        queries: &[surf::HwWlsQuery_lay_F32],
        bphi: &Buffer<f32>,
        bcut_surf: &Buffer<surf::HwCutCellData_lay_F32>,
        beta: &Buffer<f32>,
        bphi_s_for_wls: &Buffer<f32>,
        bshape_r: &Buffer<i32>,
        bshape_a: &Buffer<i32>,
        s: &BodyState,
        bwpanels: Option<&Buffer<vlm::HwVlmWorldPanel_lay_F32>>,
        bgamma: Option<&Buffer<f32>>,
        bwake: Option<&Buffer<vlm::HwVlmRing_lay_F32>>,
    ) -> Result<Vec<surf::HwWlsResult_lay_F32>, String> {
        let vlm_opt = if self.has_vlm {
            bwpanels.zip(bgamma).zip(bwake).map(|((a, b), c)| (a, b, c))
        } else {
            None
        };
        eval_wls_split(
            self.solver.runtime(),
            &self.solver.surf_k,
            &self.solver.vlm_k,
            &self.g,
            queries,
            bphi,
            bcut_surf,
            beta,
            bphi_s_for_wls,
            bshape_r,
            bshape_a,
            self.h_depth,
            self.radius_factor,
            s.x_g,
            self.pivot,
            s.q,
            self.demihull_offset,
            vlm_opt,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build_wave_rhs_with_cross(
        &self,
        bcut_cpl: &Buffer<cpl::HwCutCellData_lay_F32>,
        bphi_top: &Buffer<f32>,
        u_body_arr: [f64; 3],
        omega: [f64; 3],
        x_g: [f64; 3],
        cw: f64,
        t: f64,
        s_frame: f64,
        use_cross_i: i32,
    ) -> Result<Buffer<f32>, String> {
        let dims_cpl = cpl_dims_tup(self.nx, self.ny, self.nz);
        let ub = cpl_v3(u_body_arr);
        let om = cpl_v3(omega);
        let xg = cpl_v3(x_g);
        if let Some(bw) = &self.bwaves {
            self.solver
                .cpl_k
                .hw1_cutcell_irreg_wave_rhs_f32(
                    bcut_cpl,
                    bphi_top,
                    bw,
                    ub,
                    om,
                    xg,
                    cw as f32,
                    t as f32,
                    s_frame as f32,
                    self.h_depth as f32,
                    self.grav as f32,
                    dims_cpl,
                    use_cross_i,
                )
                .map_err(|e| e.to_string())
        } else {
            let (wa, wk, wom, wbeta, wph) = if let Some(w0) = self.waves.first() {
                (w0.amp, w0.k, w0.omega, w0.beta_rad, w0.phase)
            } else {
                (0.0, 1.0, 1.0, PI, 0.0)
            };
            self.solver
                .cpl_k
                .hw1_cutcell_wave_rhs_f32(
                    bcut_cpl,
                    bphi_top,
                    ub,
                    om,
                    xg,
                    wa as f32,
                    wk as f32,
                    wom as f32,
                    wbeta as f32,
                    wph as f32,
                    cw as f32,
                    t as f32,
                    s_frame as f32,
                    self.h_depth as f32,
                    self.grav as f32,
                    dims_cpl,
                    use_cross_i,
                )
                .map_err(|e| e.to_string())
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_stage(
        &mut self,
        st_in: &BodyState,
        t: f64,
        u_spd: f64,
        u_dot: f64,
        s_frame: f64,
        save_filled_y0: bool,
        vlm_stage_dt: f64,
        vlm_stage_disp: f64,
    ) -> Result<(Vec<f32>, Vec<f32>, BodyState), String> {
        let _pool = AutoreleasePool::new();
        let rt = self.solver.runtime();
        let mut s = *st_in;
        let mut forced_acc = 0.0_f64;
        let active_forced_dof = self
            .forced_motion
            .filter(|fm| fm.dof < 3 && !self.dof_free[fm.dof]);
        if let Some(fm) = active_forced_dof {
            let fd = fm.dof;
            let (r, dr, d2r) = if fm.ramp_t > 1.0e-12 && t < fm.ramp_t {
                let u = t / fm.ramp_t;
                let u2 = u * u;
                let om = 1.0 - u;
                (
                    u2 * u * (10.0 - 15.0 * u + 6.0 * u2),
                    (30.0 * u2 * om * om) / fm.ramp_t,
                    (60.0 * u * om * (1.0 - 2.0 * u)) / (fm.ramp_t * fm.ramp_t),
                )
            } else {
                (1.0, 0.0, 0.0)
            };
            let (sw, cw_t) = (fm.omega * t).sin_cos();
            s.x_g[fd] = self.x0.x_g[fd] + r * fm.amp * sw;
            s.v_g[fd] = dr * fm.amp * sw + r * fm.amp * fm.omega * cw_t;
            forced_acc = d2r * fm.amp * sw + 2.0 * dr * fm.amp * fm.omega * cw_t
                - r * fm.amp * fm.omega * fm.omega * sw;
        }
        quat_normalize(&mut s.q);

        let (eta_t, phi_t) = self.eval_airy_target(t, s_frame)?;
        let beta_t = rt.buffer_from_slice(&eta_t).map_err(|e| e.to_string())?;
        let bphi_t = rt.buffer_from_slice(&phi_t).map_err(|e| e.to_string())?;
        let cw = self.wave_transparency(t);

        // 1. Waterplane fill (2 passes, matching `sc_eval_stage`).
        //    Guard against sub-grid overhang air-pocket unzipping beneath downward-facing
        //    hull overhangs (`guard_overhang`) during explicit RK4 time-stepping.
        let rk4_pose = self.rk4_pose(&s);
        let guard_overhang = self.overhang_cavity_guard
            && !self.surf.has_transom
            && !matches!(self.transom_mode, TransomMode::Dry);
        let mut bwp_rk4 = None;
        for _ in 0..2 {
            let be = rt.buffer_from_slice(&self.eta).map_err(|e| e.to_string())?;
            let bp = rt.buffer_from_slice(&self.phi_s).map_err(|e| e.to_string())?;
            let bwp = self.g.waterplane_fill_f32(
                &self.solver.rk4_k,
                &be,
                &bp,
                rk4_pose,
                guard_overhang,
            )?;
            let wp_vec = bwp.to_vec();
            for i in 0..self.nf {
                self.eta[i] = wp_vec[i].eta;
                self.phi_s[i] = wp_vec[i].phiS;
            }
            bwp_rk4 = Some(bwp);
        }
        let bwp_rk4 = bwp_rk4.unwrap();
        if save_filled_y0 {
            self.eta0.copy_from_slice(&self.eta);
            self.phi_s0.copy_from_slice(&self.phi_s);
        }

        let beta = rt.buffer_from_slice(&self.eta).map_err(|e| e.to_string())?;
        let bphi_s = rt.buffer_from_slice(&self.phi_s).map_err(|e| e.to_string())?;

        // 2. Assemble 15-pt cut-cell operator + build 5-level GMG hierarchy
        let (cut_hw_vec, bop, mgs) = self.g.assemble_cutcell_and_gmg(
            rt,
            &self.solver.hw_k,
            &beta,
            self.h_depth,
            self.hw_pose(&s),
        )?;

        let cut_rk4_vec = cutcell_hw_to_rk4(&cut_hw_vec);
        let cut_cpl_vec = cutcell_hw_to_cpl(&cut_hw_vec);
        let cut_surf_vec = cutcell_hw_to_surf(&cut_hw_vec);
        let bcut_rk4 = rt.buffer_from_slice(&cut_rk4_vec).map_err(|e| e.to_string())?;
        let bcut_cpl = rt.buffer_from_slice(&cut_cpl_vec).map_err(|e| e.to_string())?;
        let bcut_surf = rt.buffer_from_slice(&cut_surf_vec).map_err(|e| e.to_string())?;

        // 3. Clip surface triangles once per stage if M6 surface WLS enabled and evaluate live
        //    Doctors (2003) stern-transom ventilation state.
        let bwet_opt = if self.has_hull && self.use_surface_wls && self.surf.nt > 0 {
            Some(
                self.surf
                    .clip_f32(&self.solver.surf_k, &self.g, &beta, s.x_g, self.pivot, s.q)?,
            )
        } else {
            None
        };

        let (dry_f, sep_f) = if let Some(bwet) = &bwet_opt {
            if let Some([df, sf]) = self.transom_bc_override {
                (df, sf)
            } else {
                match self.transom_mode {
                    TransomMode::Dry => (1.0, 1.0),
                    TransomMode::Wet => (0.0, 0.0),
                    TransomMode::Auto => {
                        if self.surf.has_transom {
                            let hyd = self
                                .solver
                                .surf_k
                                .hw_surf_hydrostatics_f32(
                                    bwet,
                                    surf_v3(s.x_g),
                                    self.rho as f32,
                                    self.grav as f32,
                                )
                                .map_err(|e| e.to_string())?;
                            let depth = hyd.transomDepth as f64;
                            if depth > 1.0e-6 {
                                (
                                    transom_dry_frac_doctors(
                                        (u_spd + s.v_g[0]).max(0.0),
                                        depth,
                                        self.grav,
                                    ),
                                    1.0,
                                )
                            } else {
                                (0.0, 0.0)
                            }
                        } else {
                            (0.0, 0.0)
                        }
                    }
                }
            }
        } else {
            (0.0, 0.0)
        };
        if bwet_opt.is_some() {
            self.last_dry_frac = dry_f;
        }

        let dims_cpl = cpl_dims_tup(self.nx, self.ny, self.nz);
        let dims_rk4 = rk4_dims_tup(self.nx, self.ny, self.nz);
        let dims_surf = surf_dims_tup(self.nx, self.ny, self.nz);
        let use_cross_i = if self.use_cross { 1 } else { 0 };
        let u_body_arr = [u_spd + s.v_g[0], s.v_g[1], s.v_g[2]];

        // 4. Velocity potential `phi` solve (with optional 2-way potential-split VLM coupling)
        let mut phi_s_r = self.phi_s.clone();
        let mut vlm_fs_vec: Vec<vlm::HwVlmField_lay_F32> = Vec::new();
        let mut bwpanels_vlm: Option<Buffer<vlm::HwVlmWorldPanel_lay_F32>> = None;
        let mut wp_vlm_host: Vec<vlm::HwVlmWorldPanel_lay_F32> = Vec::new();
        let mut bgamma_vlm: Option<Buffer<f32>> = None;
        let mut bwake_vlm: Option<Buffer<vlm::HwVlmRing_lay_F32>> = None;
        let mut buext_vlm: Option<Buffer<vlm::Vec3>> = None;

        if self.has_vlm {
            let bpanels = self.bvlm_panels.as_ref().unwrap();
            let bte = self.bvlm_te_idx.as_ref().unwrap();
            let bwp = vlm_transform_f32(
                &self.solver.vlm_k,
                bpanels,
                s.x_g,
                self.pivot,
                s.q,
                self.yaw180,
            )?;
            wp_vlm_host = bwp.to_vec();
            let pts: Vec<vlm::Vec3> = wp_vlm_host.iter().map(|p| p.xc).collect();
            let bpts = rt.buffer_from_slice(&pts).map_err(|e| e.to_string())?;
            let bwk_base = rt.buffer_from_slice(&self.vlm_wake).map_err(|e| e.to_string())?;
            // For RK4 stages 2-4 (`vlm_stage_dt > 0` and non-degenerate displacement), advance a
            // temporary scratch wake using the exact integrated displacement `vlm_stage_disp` so
            // moving TE stays attached without collapsing rings during `U ≈ 0` speed ramps.
            let bwk = if vlm_stage_dt > 0.0 && vlm_stage_disp.abs() >= 5.0e-4 && self.vlm_has_stage0 {
                let u_stage_eff = vlm_stage_disp / vlm_stage_dt;
                let bgam_s0 = rt
                    .buffer_from_slice(&self.vlm_gamma_stage0)
                    .map_err(|e| e.to_string())?;
                self.solver
                    .vlm_k
                    .hw_vlm_wake_step_f32(
                        &bwk_base,
                        &bwp,
                        &bgam_s0,
                        bte,
                        self.vlm_head_row,
                        self.vlm_prev_row,
                        self.vlm_has_prev,
                        vlm::Vec3 {
                            x: (-u_stage_eff) as f32,
                            y: 0.0,
                            z: 0.0,
                        },
                        vlm_stage_dt as f32,
                        self.vlm_wake_eps as f32,
                        self.vlm_ns as i32,
                    )
                    .map_err(|e| e.to_string())?
            } else {
                bwk_base
            };

            let cut_vlm_vec = cutcell_hw_to_vlm(&cut_hw_vec);
            let bcut_vlm = rt.buffer_from_slice(&cut_vlm_vec).map_err(|e| e.to_string())?;

            let mut buext = if self.vlm_phi_valid {
                let bphi_prev = rt.buffer_from_slice(&self.phi_warm).map_err(|e| e.to_string())?;
                let bps_prev = rt.buffer_from_slice(&self.phi_s_r_warm).map_err(|e| e.to_string())?;
                self.g.vlm_interp_grid_vel_cut_f32(
                    &self.solver.vlm_k,
                    &bpts,
                    &bphi_prev,
                    &bps_prev,
                    &bcut_vlm,
                    &beta,
                    self.h_depth,
                )?
            } else {
                let mut uext = vec![
                    vlm::Vec3 {
                        x: 0.0,
                        y: 0.0,
                        z: 0.0
                    };
                    self.vlm_nb
                ];
                self.add_airy_vel_at_pts(t, s_frame, &pts, &mut uext);
                rt.buffer_from_slice(&uext).map_err(|e| e.to_string())?
            };

            // Aitken-relaxed VLM <-> 3D sigma-grid `phi_r` fixed-point coupling: converges the
            // free-surface reflection operator even at shallow submergence (`rho_img -> 1`) so
            // `gam_cur` matches the `imageMode = +1` added-mass operator in `g_acc` / `A_foil`.
            let n_it = self.vlm_iters.max(8);
            let mut omega_ait = 0.5_f64;
            let mut gam_it_prev = vec![0.0_f32; self.vlm_nb];
            let mut gam_r_prev = vec![0.0_f32; self.vlm_nb];
            let mut bgam_final = None;
            for it in 0..n_it {
                let mut gam_vec = self
                    .solver
                    .vlm_k
                    .hw_vlm_solve_gamma_f32(
                        &bwp,
                        &bwk,
                        &buext,
                        vlm_v3(s.x_g),
                        vlm_v3(u_body_arr),
                        vlm_v3(s.omega),
                        0,
                        0.0,
                    )
                    .map_err(|e| e.to_string())?
                    .to_vec();

                let mut converged = false;
                if it > 0 {
                    let mut r_norm2 = 0.0_f64;
                    let mut g_norm2 = 0.0_f64;
                    let mut dr_norm2 = 0.0_f64;
                    let mut rp_dot_dr = 0.0_f64;
                    for i in 0..self.vlm_nb {
                        let g_raw = gam_vec[i] as f64;
                        let g_old = gam_it_prev[i] as f64;
                        let r_k = g_raw - g_old;
                        r_norm2 += r_k * r_k;
                        g_norm2 += g_raw * g_raw;
                        if it >= 2 {
                            let r_p = gam_r_prev[i] as f64;
                            let dr = r_k - r_p;
                            dr_norm2 += dr * dr;
                            rp_dot_dr += r_p * dr;
                        }
                    }
                    let rel_r = r_norm2.sqrt() / g_norm2.sqrt().max(1.0e-12);
                    if rel_r < 1.0e-4 {
                        converged = true;
                    } else {
                        if it >= 2 && dr_norm2 > 1.0e-24 {
                            omega_ait = (-omega_ait * rp_dot_dr / dr_norm2).clamp(0.25, 1.0);
                        } else {
                            omega_ait = 0.5;
                        }
                        for i in 0..self.vlm_nb {
                            let g_old = gam_it_prev[i] as f64;
                            let r_k = (gam_vec[i] as f64) - g_old;
                            gam_r_prev[i] = r_k as f32;
                            let g_mix = (g_old + omega_ait * r_k) as f32;
                            gam_vec[i] = g_mix;
                            gam_it_prev[i] = g_mix;
                        }
                    }
                } else {
                    gam_it_prev.copy_from_slice(&gam_vec);
                }

                let bgam = rt.buffer_from_slice(&gam_vec).map_err(|e| e.to_string())?;
                bgam_final = Some(bgam);
                if converged {
                    break;
                }
                let bgam_ref = bgam_final.as_ref().unwrap();

                vlm_fs_vec = self
                    .solver
                    .vlm_k
                    .hw_vlm_eval_fs_f32(&bwp, bgam_ref, &bwk, &self.g.bx, &self.g.by, &beta, self.ny as i32)
                    .map_err(|e| e.to_string())?
                    .to_vec();

                for ij in 0..self.nf {
                    phi_s_r[ij] = self.phi_s[ij] - vlm_fs_vec[ij].phi;
                }
                let bps_r = rt.buffer_from_slice(&phi_s_r).map_err(|e| e.to_string())?;
                let mut rhs_vec = self
                    .build_wave_rhs_with_cross(
                        &bcut_cpl,
                        &bps_r,
                        u_body_arr,
                        s.omega,
                        s.x_g,
                        cw,
                        t,
                        s_frame,
                        use_cross_i,
                    )?
                    .to_vec();

                let crhs_vec = if self.has_hull {
                    let v = self
                        .solver
                        .vlm_k
                        .hw_vlm_cutcell_rhs_f32(&bcut_vlm, &bwp, bgam_ref, &bwk)
                        .map_err(|e| e.to_string())?
                        .to_vec();
                    for i in 0..self.n {
                        rhs_vec[i] += v[i];
                    }
                    Some(v)
                } else {
                    None
                };
                let brhs = rt.buffer_from_slice(&rhs_vec).map_err(|e| e.to_string())?;
                let warm_phi = self.phi_warm.clone();
                let mut phi_sol = self.run_pcg(&bop, &mgs, &brhs, &warm_phi, |ws| {
                    let mut fb_vec = ws
                        .build_wave_rhs_with_cross(
                            &bcut_cpl, &bps_r, u_body_arr, s.omega, s.x_g, cw, t, s_frame, 0,
                        )?
                        .to_vec();
                    if let Some(cv) = &crhs_vec {
                        for i in 0..ws.n {
                            fb_vec[i] += cv[i];
                        }
                    }
                    ws.solver
                        .runtime()
                        .buffer_from_slice(&fb_vec)
                        .map_err(|e| e.to_string())
                })?;
                let nz_m1 = self.nz - 1;
                for ix in 0..self.nx {
                    for iy in 0..self.ny {
                        let ij = ix * self.ny + iy;
                        phi_sol[ij * self.nz + nz_m1] = phi_s_r[ij];
                    }
                }
                self.phi_warm = phi_sol;
                self.phi_s_r_warm.copy_from_slice(&phi_s_r);
                self.vlm_phi_valid = true;

                // Refresh external grid velocity u_r after the phi_r solve.
                let bphi_cur = rt.buffer_from_slice(&self.phi_warm).map_err(|e| e.to_string())?;
                buext = self.g.vlm_interp_grid_vel_cut_f32(
                    &self.solver.vlm_k,
                    &bpts,
                    &bphi_cur,
                    &bps_r,
                    &bcut_vlm,
                    &beta,
                    self.h_depth,
                )?;
            }
            let bgam = bgam_final.unwrap();
            self.vlm_gamma_cur = bgam.to_vec();
            bwpanels_vlm = Some(bwp);
            bgamma_vlm = Some(bgam);
            bwake_vlm = Some(bwk);
            buext_vlm = Some(buext);
        } else {
            let brhs = self.build_wave_rhs_with_cross(
                &bcut_cpl,
                &bphi_s,
                u_body_arr,
                s.omega,
                s.x_g,
                cw,
                t,
                s_frame,
                use_cross_i,
            )?;
            let warm_phi = self.phi_warm.clone();
            let mut phi_sol = self.run_pcg(&bop, &mgs, &brhs, &warm_phi, |ws| {
                ws.build_wave_rhs_with_cross(
                    &bcut_cpl, &bphi_s, u_body_arr, s.omega, s.x_g, cw, t, s_frame, 0,
                )
            })?;
            let nz_m1 = self.nz - 1;
            for ix in 0..self.nx {
                for iy in 0..self.ny {
                    let ij = ix * self.ny + iy;
                    phi_sol[ij * self.nz + nz_m1] = self.phi_s[ij];
                }
            }
            self.phi_warm = phi_sol;
        }

        let bphi_s_r = rt.buffer_from_slice(&phi_s_r).map_err(|e| e.to_string())?;

        // 5. Modal potentials `psi_j` + implicit added-mass matrix A[:, j] (hull + optional VLM foil).
        //    Evaluated fresh on every RK4 stage to preserve 4th-order mass-matrix consistency,
        //    head-wave port/starboard roll symmetry, and exact Stage-4 `f_hydro = f0 - A * a`.
        let mut a_mat = [0.0f64; 36];
        let forced_dof_idx = active_forced_dof.map(|fm| fm.dof);
        if self.has_hull {
            for j in 0..6 {
                if !self.dof_free[j] && forced_dof_idx != Some(j) {
                    continue;
                }
                let brhs_m = self
                    .solver
                    .cpl_k
                    .hw1_cutcell_modal_rhs_f32(&bcut_cpl, cpl_v3(s.x_g), j as i32)
                    .map_err(|e| e.to_string())?;
                let warm_j = self.psi_warm[j].clone();
                let mut psi_j = self.run_pcg(&bop, &mgs, &brhs_m, &warm_j, |ws| {
                    ws.solver
                        .cpl_k
                        .hw1_cutcell_modal_rhs_f32(&bcut_cpl, cpl_v3(s.x_g), j as i32)
                        .map_err(|e| e.to_string())
                })?;
                let nz_m1 = self.nz - 1;
                for ix in 0..self.nx {
                    for iy in 0..self.ny {
                        let ij = ix * self.ny + iy;
                        psi_j[ij * self.nz + nz_m1] = 0.0;
                    }
                }
                self.psi_warm[j] = psi_j;
                let bpsi_j = rt
                    .buffer_from_slice(&self.psi_warm[j])
                    .map_err(|e| e.to_string())?;

                let col_j: [f64; 6] = if let Some(bwet) = &bwet_opt {
                    let bsq_m = self
                        .solver
                        .surf_k
                        .hw_surf_modal_wls_queries_f32(bwet, surf_v3(s.x_g), j as i32)
                        .map_err(|e| e.to_string())?;
                    let wls_m_vec = self.eval_wls_split(
                        &bsq_m.to_vec(),
                        &bpsi_j,
                        &bcut_surf,
                        &beta,
                        &self.g.bzero_nf,
                        self.surf.bshape_r.as_ref().unwrap(),
                        self.surf.bshape_a.as_ref().unwrap(),
                        &s,
                        None,
                        None,
                        None,
                    )?;
                    let bwls_m = rt
                        .buffer_from_slice(&wls_m_vec)
                        .map_err(|e| e.to_string())?;
                    let wr = self
                        .solver
                        .surf_k
                        .hw_surf_modal_wrench_wls_f32(
                            bwet,
                            &bwls_m,
                            self.rho as f32,
                            surf_v3(s.x_g),
                        )
                        .map_err(|e| e.to_string())?;
                    [
                        wr.force.x as f64,
                        wr.force.y as f64,
                        wr.force.z as f64,
                        wr.moment.x as f64,
                        wr.moment.y as f64,
                        wr.moment.z as f64,
                    ]
                } else {
                    let wr = self
                        .solver
                        .cpl_k
                        .hw1_cutcell_modal_wrench_f32(
                            &bpsi_j,
                            &bcut_cpl,
                            self.rho as f32,
                            cpl_v3(s.x_g),
                            dims_cpl,
                        )
                        .map_err(|e| e.to_string())?;
                    [
                        wr.force.x as f64,
                        wr.force.y as f64,
                        wr.force.z as f64,
                        wr.moment.x as f64,
                        wr.moment.y as f64,
                        wr.moment.z as f64,
                    ]
                };
                for i in 0..6 {
                    a_mat[i * 6 + j] = col_j[i];
                }
            }
        }
        let mut vlm_z_img = 0.0_f64;
        if self.has_vlm {
            if let Some(bwp) = &bwpanels_vlm {
                vlm_z_img = self.vlm_mean_eta(&wp_vlm_host);
                // High-frequency free-surface condition psi_j = 0 on z = eta requires anti-image
                // (imageMode = +1, zImg = vlm_z_img), avoiding 15-40% added-mass overestimate near FS.
                let am_vlm = self
                    .solver
                    .vlm_k
                    .hw_vlm_modal_added_mass_f32(bwp, vlm_v3(s.x_g), self.rho as f32, 1, vlm_z_img as f32)
                    .map_err(|e| e.to_string())?
                    .to_vec();
                for i in 0..6 {
                    for j in 0..6 {
                        let v = am_vlm[i * 6 + j] as f64;
                        self.last_foil_a[i * 6 + j] = v;
                        if self.dof_free[j] || forced_dof_idx == Some(j) {
                            a_mat[i * 6 + j] += v;
                        }
                    }
                }
            }
        }

        // 6. Zakharov free-surface RHS (with exact VLM top-4 sub-surface injection when VLM enabled)
        let bfs_out = self.g.eval_fs_rhs_f32(
            rt,
            &self.solver.rk4_k,
            &self.phi_warm,
            None,
            &self.eta,
            None,
            if self.has_vlm { Some(&vlm_fs_vec) } else { None },
            &bcut_rk4,
            &bwp_rk4,
            &beta_t,
            &bphi_t,
            self.h_depth,
            self.grav,
            u_spd,
            self.upwind,
        )?;
        let fs_vec = bfs_out.to_vec();
        let mut k_eta = vec![0.0f32; self.nf];
        let mut k_phi_s = vec![0.0f32; self.nf];
        let mut psi0_dir = vec![0.0f32; self.nf];
        for i in 0..self.nf {
            k_eta[i] = fs_vec[i].x;
            k_phi_s[i] = fs_vec[i].y;
            psi0_dir[i] = fs_vec[i].y - fs_vec[i].z * fs_vec[i].x;
        }
        let bpsi0_dir = rt.buffer_from_slice(&psi0_dir).map_err(|e| e.to_string())?;
        let bphi_reg = rt.buffer_from_slice(&self.phi_warm).map_err(|e| e.to_string())?;

        // 7 & 8. Acceleration potential `psi_0` + acceleration-independent hull forces F_0 (hull only)
        let mut f0 = if self.has_hull {
        let is_moving = s.v_g.iter().any(|v| v.abs() > 1.0e-12)
            || s.omega.iter().any(|w| w.abs() > 1.0e-12);
        let mut psi0_wls_state: Option<(Buffer<surf::HwWlsResult_lay_F32>, Buffer<i32>)> = None;
        let mut psi0_cut_fs: Option<Buffer<cpl::Vec3>> = None;
        let brhs_p0 = if self.use_surface_wls && is_moving {
            let mut hull_idx = Vec::new();
            let mut cell_to_hull = vec![-1i32; self.n];
            for (idx, cs) in cut_hw_vec.iter().enumerate() {
                let s2 = cs.hullS.x * cs.hullS.x + cs.hullS.y * cs.hullS.y + cs.hullS.z * cs.hullS.z;
                if cs.act > 0.5 && s2 > 1.0e-24 && hull_idx.len() < self.max_nh {
                    cell_to_hull[idx] = hull_idx.len() as i32;
                    hull_idx.push(idx as i32);
                }
            }
            if hull_idx.is_empty() {
                hull_idx.push(-1);
            }
            let bhull_idx = rt.buffer_from_slice(&hull_idx).map_err(|e| e.to_string())?;
            let bc2h = rt.buffer_from_slice(&cell_to_hull).map_err(|e| e.to_string())?;
            let bcq = self
                .solver
                .surf_k
                .hw_cutcell_wls_queries_f32(
                    &bhull_idx,
                    &bcut_surf,
                    u_spd as f32,
                    surf_v3(s.v_g),
                    surf_v3(s.omega),
                    surf_v3(s.x_g),
                )
                .map_err(|e| e.to_string())?;
            let bsr = rt.alloc_zeroed::<i32>(1).map_err(|e| e.to_string())?;
            let bsa = rt.alloc_zeroed::<i32>(1).map_err(|e| e.to_string())?;
            let mut cq_vec = bcq.to_vec();
            self.add_airy_vel_wls_queries(t, s_frame, cw, &mut cq_vec);
            let cwls_vec = self.eval_wls_split(
                &cq_vec,
                &bphi_reg,
                &bcut_surf,
                &beta,
                &bphi_s_r,
                &bsr,
                &bsa,
                &s,
                bwpanels_vlm.as_ref(),
                bgamma_vlm.as_ref(),
                bwake_vlm.as_ref(),
            )?;
            let bcwls = rt.buffer_from_slice(&cwls_vec).map_err(|e| e.to_string())?;
            let brhs = self
                .solver
                .surf_k
                .hw_wls_psi0_rhs_f32(
                    &bcut_surf,
                    &bcwls,
                    &bc2h,
                    &bpsi0_dir,
                    u_spd as f32,
                    u_dot as f32,
                    surf_v3(s.v_g),
                    surf_v3(s.omega),
                    surf_v3(s.x_g),
                    dims_surf,
                    use_cross_i,
                )
                .map_err(|e| e.to_string())?;
            psi0_wls_state = Some((bcwls, bc2h));
            brhs
        } else {
            let fs_cpl: Vec<cpl::Vec3> = fs_vec
                .iter()
                .map(|v| cpl::Vec3 {
                    x: v.x,
                    y: v.y,
                    z: v.z,
                })
                .collect();
            let bfs_cpl = rt.buffer_from_slice(&fs_cpl).map_err(|e| e.to_string())?;
            let brhs = self
                .solver
                .cpl_k
                .hw1_cutcell_psi0_rhs_f32(
                    &bphi_reg,
                    &bcut_cpl,
                    &bfs_cpl,
                    &bphi_s_r,
                    &beta,
                    &self.g.bx,
                    &self.g.by,
                    &self.g.bsig,
                    self.h_depth as f32,
                    u_spd as f32,
                    u_dot as f32,
                    cpl_v3(s.v_g),
                    cpl_v3(s.omega),
                    cpl_v3(s.x_g),
                    dims_cpl,
                    use_cross_i,
                )
                .map_err(|e| e.to_string())?;
            psi0_cut_fs = Some(bfs_cpl);
            brhs
        };
        let warm_p0 = self.psi0_warm.clone();
        let mut psi0_sol = self.run_pcg(&bop, &mgs, &brhs_p0, &warm_p0, |ws| {
            if let Some((bcwls, bc2h)) = &psi0_wls_state {
                ws.solver
                    .surf_k
                    .hw_wls_psi0_rhs_f32(
                        &bcut_surf,
                        bcwls,
                        bc2h,
                        &bpsi0_dir,
                        u_spd as f32,
                        u_dot as f32,
                        surf_v3(s.v_g),
                        surf_v3(s.omega),
                        surf_v3(s.x_g),
                        dims_surf,
                        0,
                    )
                    .map_err(|e| e.to_string())
            } else {
                let bfs_cpl = psi0_cut_fs.as_ref().unwrap();
                ws.solver
                    .cpl_k
                    .hw1_cutcell_psi0_rhs_f32(
                        &bphi_reg,
                        &bcut_cpl,
                        bfs_cpl,
                        &bphi_s_r,
                        &beta,
                        &ws.g.bx,
                        &ws.g.by,
                        &ws.g.bsig,
                        ws.h_depth as f32,
                        u_spd as f32,
                        u_dot as f32,
                        cpl_v3(s.v_g),
                        cpl_v3(s.omega),
                        cpl_v3(s.x_g),
                        dims_cpl,
                        0,
                    )
                    .map_err(|e| e.to_string())
            }
        })?;
        let nz_m1 = self.nz - 1;
        for ix in 0..self.nx {
            for iy in 0..self.ny {
                let ij = ix * self.ny + iy;
                let top_idx = ij * self.nz + nz_m1;
                let sub_idx = ij * self.nz + (nz_m1 - 1);
                if cut_hw_vec[sub_idx].act > 0.5 {
                    psi0_sol[top_idx] = 0.75 * psi0_dir[ij] + 0.25 * psi0_sol[sub_idx];
                } else {
                    psi0_sol[top_idx] = psi0_dir[ij];
                }
            }
        }
        self.psi0_warm = psi0_sol;
        let bpsi0 = rt.buffer_from_slice(&self.psi0_warm).map_err(|e| e.to_string())?;

        // 8. Acceleration-independent hull forces F_0 (M6 WLS + live Doctors transom BC, or cut-cell)
        if let Some(bwet) = &bwet_opt {
            let bsq = self
                .solver
                .surf_k
                .hw_surf_wls_queries_f32(
                    bwet,
                    u_spd as f32,
                    surf_v3(s.v_g),
                    surf_v3(s.omega),
                    surf_v3(s.x_g),
                )
                .map_err(|e| e.to_string())?;
            let mut sq_vec = bsq.to_vec();
            self.add_airy_vel_wls_queries(t, s_frame, cw, &mut sq_vec);
            let wls_vec = self.eval_wls_split(
                &sq_vec,
                &bphi_reg,
                &bcut_surf,
                &beta,
                &bphi_s_r,
                self.surf.bshape_r.as_ref().unwrap(),
                self.surf.bshape_a.as_ref().unwrap(),
                &s,
                bwpanels_vlm.as_ref(),
                bgamma_vlm.as_ref(),
                bwake_vlm.as_ref(),
            )?;
            let bwls = rt.buffer_from_slice(&wls_vec).map_err(|e| e.to_string())?;
            // 2nd-order harmonic WLS reconstruction of psi0 (matching PR #299 validate_hullwave_surface.py)
            let bp0q = self
                .solver
                .surf_k
                .hw_surf_psi0_wls_queries_f32(
                    bwet,
                    &bwls,
                    u_spd as f32,
                    u_dot as f32,
                    surf_v3(s.v_g),
                    surf_v3(s.omega),
                    surf_v3(s.x_g),
                )
                .map_err(|e| e.to_string())?;
            let wls_p0_vec = self.eval_wls_split(
                &bp0q.to_vec(),
                &bpsi0,
                &bcut_surf,
                &beta,
                &bpsi0_dir,
                self.surf.bshape_r.as_ref().unwrap(),
                self.surf.bshape_a.as_ref().unwrap(),
                &s,
                None,
                None,
                None,
            )?;
            let bwls_p0 = rt
                .buffer_from_slice(&wls_p0_vec)
                .map_err(|e| e.to_string())?;
            let sfb = self
                .solver
                .surf_k
                .hw_surf_forces_wls_psi0_f32(
                    bwet,
                    &bwls,
                    &bwls_p0,
                    &bpsi0,
                    &bpsi0_dir,
                    &bcut_surf,
                    &beta,
                    &self.g.bx,
                    &self.g.by,
                    &self.g.bsig,
                    self.h_depth as f32,
                    self.rho as f32,
                    self.grav as f32,
                    u_spd as f32,
                    dry_f as f32,
                    sep_f as f32,
                    surf_v3(s.x_g),
                    dims_surf,
                )
                .map_err(|e| e.to_string())?;
            let (nwet, nok) = self.surf.count_wet_ok(bwet, &wls_vec);
            self.last_n_wet = nwet;
            self.last_n_ok = nok;
            [
                sfb.force.x as f64,
                sfb.force.y as f64,
                sfb.force.z as f64,
                sfb.moment.x as f64,
                sfb.moment.y as f64,
                sfb.moment.z as f64,
            ]
        } else {
            let fb = self
                .solver
                .rk4_k
                .hw1_cutcell_forces_f32(
                    &bphi_reg,
                    &bpsi0,
                    &bcut_rk4,
                    &bphi_s_r,
                    &beta,
                    &self.g.bx,
                    &self.g.by,
                    &self.g.bsig,
                    self.h_depth as f32,
                    self.rho as f32,
                    self.grav as f32,
                    u_spd as f32,
                    rk4_v3(u_body_arr),
                    rk4_v3(s.omega),
                    rk4_v3(s.x_g),
                    dims_rk4,
                )
                .map_err(|e| e.to_string())?;
            [
                fb.force.x as f64,
                fb.force.y as f64,
                fb.force.z as f64,
                fb.moment.x as f64,
                fb.moment.y as f64,
                fb.moment.z as f64,
            ]
        }
        } else {
            [0.0; 6]
        };

        // 8b. VLM foil circulatory + acceleration-split unsteady `gammaDot_0` force & moment
        //     (rigid-body acceleration added mass `A_foil @ acc` is carried implicitly on LHS!)
        if self.has_vlm {
            if let (Some(bwp), Some(bg), Some(bwk), Some(bue), Some(bwk_zero), Some(buext_zero)) = (
                &bwpanels_vlm,
                &bgamma_vlm,
                &bwake_vlm,
                &buext_vlm,
                &self.bvlm_wake_zero,
                &self.bvlm_uext_zero,
            ) {
                let (has_ref, t_ref, vg_ref, om_ref, gam_ref) = if save_filled_y0 {
                    (
                        self.vlm_has_gamma_prev,
                        self.vlm_t_prev,
                        self.vlm_vg_prev,
                        self.vlm_omega_prev,
                        &self.vlm_gamma_prev,
                    )
                } else {
                    (
                        self.vlm_has_stage0,
                        self.vlm_t_stage0,
                        self.vlm_vg_stage0,
                        self.vlm_omega_stage0,
                        &self.vlm_gamma_stage0,
                    )
                };
                let dt_g = t - t_ref;
                let gdot_vec: Vec<f32> = if has_ref && dt_g > 1.0e-9 {
                    let dv_g = [
                        s.v_g[0] - vg_ref[0],
                        s.v_g[1] - vg_ref[1],
                        s.v_g[2] - vg_ref[2],
                    ];
                    let d_om = [
                        s.omega[0] - om_ref[0],
                        s.omega[1] - om_ref[1],
                        s.omega[2] - om_ref[2],
                    ];
                    let dv_norm = dv_g[0].abs()
                        + dv_g[1].abs()
                        + dv_g[2].abs()
                        + d_om[0].abs()
                        + d_om[1].abs()
                        + d_om[2].abs();
                    if dv_norm > 1.0e-12 {
                        let g_acc = self
                            .solver
                            .vlm_k
                            .hw_vlm_solve_gamma_f32(
                                bwp,
                                bwk_zero,
                                buext_zero,
                                vlm_v3(s.x_g),
                                vlm_v3(dv_g),
                                vlm_v3(d_om),
                                1,
                                vlm_z_img as f32,
                            )
                            .map_err(|e| e.to_string())?
                            .to_vec();
                        (0..self.vlm_nb)
                            .map(|i| {
                                (((self.vlm_gamma_cur[i] as f64)
                                    - (gam_ref[i] as f64)
                                    - (g_acc[i] as f64))
                                    / dt_g) as f32
                            })
                            .collect()
                    } else {
                        (0..self.vlm_nb)
                            .map(|i| {
                                (((self.vlm_gamma_cur[i] as f64) - (gam_ref[i] as f64)) / dt_g)
                                    as f32
                            })
                            .collect()
                    }
                } else {
                    vec![0.0f32; self.vlm_nb]
                };

                if save_filled_y0 {
                    self.vlm_t_stage0 = t;
                    self.vlm_vg_stage0 = s.v_g;
                    self.vlm_omega_stage0 = s.omega;
                    self.vlm_gamma_stage0.copy_from_slice(&self.vlm_gamma_cur);
                    self.vlm_has_stage0 = true;
                }

                let bgdot = rt.buffer_from_slice(&gdot_vec).map_err(|e| e.to_string())?;
                let fv = vlm_eval_forces_f32(
                    &self.solver.vlm_k,
                    bwp,
                    bg,
                    &bgdot,
                    bwk,
                    bue,
                    s.x_g,
                    u_body_arr,
                    s.omega,
                    self.rho,
                )?;
                self.last_foil_f = [
                    fv.force.x as f64,
                    fv.force.y as f64,
                    fv.force.z as f64,
                    fv.moment.x as f64,
                    fv.moment.y as f64,
                    fv.moment.z as f64,
                ];
                self.last_foil_circ_f = [
                    fv.circForce.x as f64,
                    fv.circForce.y as f64,
                    fv.circForce.z as f64,
                ];
                for i in 0..6 {
                    f0[i] += self.last_foil_f[i];
                }
            }
        }

        // 8c. Optional viscous bare-hull roll damping & sectional vertical cross-flow eddy damping
        if self.roll_damp_lin > 0.0 || self.roll_damp_quad > 0.0 {
            let r_d = quat_to_rot(s.q);
            let p_body = r_d[0] * s.omega[0] + r_d[3] * s.omega[1] + r_d[6] * s.omega[2];
            let m_visc_x = -(self.roll_damp_lin * p_body + self.roll_damp_quad * p_body.abs() * p_body);
            f0[3] += r_d[0] * m_visc_x;
            f0[4] += r_d[3] * m_visc_x;
            f0[5] += r_d[6] * m_visc_x;
        }
        if !self.vertical_eddy_stations.is_empty() {
            let r_d = quat_to_rot(s.q);
            let u_fwd = (u_spd + s.v_g[0]).max(0.0);
            for st in &self.vertical_eddy_stations {
                let rx_w = r_d[0] * st.r_x_body + r_d[1] * st.r_y_body;
                let ry_w = r_d[3] * st.r_x_body + r_d[4] * st.r_y_body;
                // Strictly passive sectional vertical cross-flow eddy damping (`w_loc = w_body + p*r_y - q*r_x`,
                // matching `roll_damping::heave_pitch_section_force_moment` & `CALIBRATION_MANIFEST.json`):
                // never injects external wave-orbital work into the potential-flow surge energy balance.
                let w_hull = s.v_g[2] + (s.omega[0] * ry_w - s.omega[1] * rx_w);
                let b_lin = st.b_quad * self.vertical_eddy_c_speed * u_fwd;
                let fz_s = -(b_lin * w_hull + st.b_quad * w_hull.abs() * w_hull);
                f0[2] += fz_s;
                f0[3] += ry_w * fz_s;
                f0[4] -= rx_w * fz_s;
            }
        }

        // 8d. Subtract tare and apply soft mooring (surge, sway, yaw) on RHS only (matching hullwave_grad_td.lay)
        let f_hydro_0 = f0;
        let mut f_rhs = f_hydro_0;
        for i in 0..3 {
            f_rhs[i] -= self.f_tare[i];
            f_rhs[3 + i] -= self.m_tare[i];
        }
        if self.omega_moor > 0.0 {
            let m_om = 1.25 * self.mass * self.omega_moor;
            let k_xy = m_om * self.omega_moor;
            let c_xy = 0.84 * m_om;
            for i in 0..2 {
                if self.dof_free[i] {
                    f_rhs[i] -= k_xy * (s.x_g[i] - self.x0.x_g[i]) + c_xy * s.v_g[i];
                }
            }
            if self.dof_free[5] {
                let iz_om = 1.25 * self.i_body[8] * self.omega_moor;
                let yaw_cur = quat_yaw_unyawed(s.q, self.yaw180);
                let yaw_err = (yaw_cur - self.yaw0_rad + PI).rem_euclid(2.0 * PI) - PI;
                f_rhs[5] -= iz_om * self.omega_moor * yaw_err + 0.84 * iz_om * s.omega[2];
            }
        }

        // 9. Exact coupled 6-DOF Newton–Euler solve: (M + A) * a = F_rhs - [m*Udot, 0, m*g, gyro]
        let a_body = self.solve_body_accel(&s, u_dot, forced_dof_idx, forced_acc, &a_mat, &f_rhs);
        let mut f_hydro = f_hydro_0;
        for i in 0..6 {
            let mut am_a = 0.0;
            for j in 0..6 {
                am_a += a_mat[i * 6 + j] * a_body[j];
            }
            f_hydro[i] -= am_a;
        }
        self.last_a = a_mat;
        self.last_f0_hydro = f_hydro_0;
        self.last_f_hydro = f_hydro;
        self.last_accel = a_body;

        let k_body = BodyState {
            x_g: s.v_g,
            q: quat_deriv(s.q, s.omega),
            v_g: [a_body[0], a_body[1], a_body[2]],
            omega: [a_body[3], a_body[4], a_body[5]],
        };
        Ok((k_eta, k_phi_s, k_body))
    }

    fn solve_body_accel(
        &self,
        s: &BodyState,
        u_dot: f64,
        forced_dof: Option<usize>,
        forced_acc: f64,
        a_mat: &[f64; 36],
        f0: &[f64; 6],
    ) -> [f64; 6] {
        let r = quat_to_rot(s.q);
        let mut tmp = [0.0f64; 9];
        let mut i_w = [0.0f64; 9];
        for i in 0..3 {
            for j in 0..3 {
                let mut acc = 0.0;
                for k in 0..3 {
                    acc += r[i * 3 + k] * self.i_body[k * 3 + j];
                }
                tmp[i * 3 + j] = acc;
            }
        }
        for i in 0..3 {
            for j in 0..3 {
                let mut acc = 0.0;
                for k in 0..3 {
                    acc += tmp[i * 3 + k] * r[j * 3 + k];
                }
                i_w[i * 3 + j] = acc;
            }
        }
        let io = [
            i_w[0] * s.omega[0] + i_w[1] * s.omega[1] + i_w[2] * s.omega[2],
            i_w[3] * s.omega[0] + i_w[4] * s.omega[1] + i_w[5] * s.omega[2],
            i_w[6] * s.omega[0] + i_w[7] * s.omega[1] + i_w[8] * s.omega[2],
        ];
        let gyro = [
            s.omega[1] * io[2] - s.omega[2] * io[1],
            s.omega[2] * io[0] - s.omega[0] * io[2],
            s.omega[0] * io[1] - s.omega[1] * io[0],
        ];

        let mut s_mat = *a_mat;
        s_mat[0] += self.mass;
        s_mat[7] += self.mass;
        s_mat[14] += self.mass;
        for i in 0..3 {
            for j in 0..3 {
                s_mat[(3 + i) * 6 + (3 + j)] += i_w[i * 3 + j];
            }
        }
        let rhs = [
            f0[0] - self.mass * u_dot,
            f0[1],
            f0[2] - self.mass * self.grav,
            f0[3] - gyro[0],
            f0[4] - gyro[1],
            f0[5] - gyro[2],
        ];

        let free_idx: Vec<usize> = (0..6).filter(|&i| self.dof_free[i]).collect();
        let mut a_out = [0.0f64; 6];
        if let Some(fd) = forced_dof {
            a_out[fd] = forced_acc;
        }
        let nf = free_idx.len();
        if nf > 0 {
            let mut sff = vec![0.0f64; nf * nf];
            let mut rf = vec![0.0f64; nf];
            for (ii, &fi) in free_idx.iter().enumerate() {
                rf[ii] = rhs[fi]
                    - forced_dof.map_or(0.0, |fd| s_mat[fi * 6 + fd] * forced_acc);
                for (jj, &fj) in free_idx.iter().enumerate() {
                    sff[ii * nf + jj] = s_mat[fi * 6 + fj];
                }
            }
            let af = solve_small_linear(nf, &sff, &rf);
            for (ii, &fi) in free_idx.iter().enumerate() {
                a_out[fi] = af[ii];
            }
        }
        a_out
    }

    /// Exact `(U(t), dU/dt(t), s_frame(t))` kinematics for an optional cosine startup ramp
    /// `U(t) = 0.5 * u_target * (1 - cos(pi * t / ramp_t))` on `[0, ramp_t]`.
    fn speed_ramp_kinematics(u_target: f64, ramp_t: f64, t: f64) -> (f64, f64, f64) {
        if ramp_t > 0.0 {
            if t <= 0.0 {
                (0.0, 0.0, 0.0)
            } else if t < ramp_t {
                let arg = PI * t / ramp_t;
                (
                    u_target * 0.5 * (1.0 - arg.cos()),
                    u_target * 0.5 * (PI / ramp_t) * arg.sin(),
                    u_target * (0.5 * t - 0.5 * (ramp_t / PI) * arg.sin()),
                )
            } else {
                (u_target, 0.0, u_target * (t - 0.5 * ramp_t))
            }
        } else {
            (u_target, 0.0, u_target * t)
        }
    }

    fn step_rk4(
        &mut self,
        dt: f64,
        t0: f64,
        u_target: f64,
        speed_ramp_t: f64,
    ) -> Result<(), String> {
        let _pool = AutoreleasePool::new();
        let y0 = self.state;
        let (u0, udot0, s0) = Self::speed_ramp_kinematics(u_target, speed_ramp_t, t0);
        let (k_e0, k_p0, kb0) = self.eval_stage(&y0, t0, u0, udot0, s0, true, 0.0, 0.0)?;

        let w_stage = [0.5, 0.5, 1.0];
        let t_off = [0.5 * dt, 0.5 * dt, dt];
        let mut k_eta = [k_e0, Vec::new(), Vec::new(), Vec::new()];
        let mut k_phi = [k_p0, Vec::new(), Vec::new(), Vec::new()];
        let mut kb = [kb0, kb0, kb0, kb0];

        for st in 1..=3 {
            let w = w_stage[st - 1] * dt;
            for i in 0..self.nf {
                self.eta[i] = self.eta0[i] + (w * (k_eta[st - 1][i] as f64)) as f32;
                self.phi_s[i] = self.phi_s0[i] + (w * (k_phi[st - 1][i] as f64)) as f32;
            }
            let mut ys = y0;
            for i in 0..3 {
                ys.x_g[i] += w * kb[st - 1].x_g[i];
                ys.v_g[i] += w * kb[st - 1].v_g[i];
                ys.omega[i] += w * kb[st - 1].omega[i];
            }
            for i in 0..4 {
                ys.q[i] += w * kb[st - 1].q[i];
            }
            quat_normalize(&mut ys.q);
            let dt_s = t_off[st - 1];
            let t_stage = t0 + dt_s;
            let (u_s, udot_s, s_s) = Self::speed_ramp_kinematics(u_target, speed_ramp_t, t_stage);
            let (ke, kp, kbi) = self.eval_stage(
                &ys,
                t_stage,
                u_s,
                udot_s,
                s_s,
                false,
                dt_s,
                s_s - s0,
            )?;
            k_eta[st] = ke;
            k_phi[st] = kp;
            kb[st] = kbi;
        }

        let c6 = dt / 6.0;
        for i in 0..self.nf {
            self.eta[i] = self.eta0[i]
                + (c6
                    * ((k_eta[0][i] as f64)
                        + 2.0 * (k_eta[1][i] as f64)
                        + 2.0 * (k_eta[2][i] as f64)
                        + (k_eta[3][i] as f64))) as f32;
            self.phi_s[i] = self.phi_s0[i]
                + (c6
                    * ((k_phi[0][i] as f64)
                        + 2.0 * (k_phi[1][i] as f64)
                        + 2.0 * (k_phi[2][i] as f64)
                        + (k_phi[3][i] as f64))) as f32;
        }
        for i in 0..3 {
            self.state.x_g[i] = y0.x_g[i]
                + c6 * (kb[0].x_g[i] + 2.0 * kb[1].x_g[i] + 2.0 * kb[2].x_g[i] + kb[3].x_g[i]);
            self.state.v_g[i] = y0.v_g[i]
                + c6 * (kb[0].v_g[i] + 2.0 * kb[1].v_g[i] + 2.0 * kb[2].v_g[i] + kb[3].v_g[i]);
            self.state.omega[i] = y0.omega[i]
                + c6 * (kb[0].omega[i] + 2.0 * kb[1].omega[i] + 2.0 * kb[2].omega[i] + kb[3].omega[i]);
        }
        for i in 0..4 {
            self.state.q[i] =
                y0.q[i] + c6 * (kb[0].q[i] + 2.0 * kb[1].q[i] + 2.0 * kb[2].q[i] + kb[3].q[i]);
        }
        quat_normalize(&mut self.state.q);

        if self.eta.iter().any(|v| !v.is_finite())
            || self.phi_s.iter().any(|v| !v.is_finite())
            || self.state.x_g.iter().any(|v| !v.is_finite())
            || self.state.v_g.iter().any(|v| !v.is_finite())
            || self.state.omega.iter().any(|v| !v.is_finite())
            || self.state.q.iter().any(|v| !v.is_finite())
        {
            return Err(format!(
                "coupled RK4 diverged to non-finite state at t={:.4} s (reduce dt or check mesh/grid)",
                t0 + dt
            ));
        }

        // Advance M7 circular-buffer VLM wake one full RK4 step using exact integrated displacement
        // `(s_end - s0)`, skipping degenerate near-zero shifts during `U ≈ 0` speed-ramp startup.
        if self.has_vlm {
            let (_, _, s_end) = Self::speed_ramp_kinematics(u_target, speed_ramp_t, t0 + dt);
            let wake_disp = s_end - s0;
            if wake_disp.abs() >= 5.0e-4 {
                let rt = self.solver.runtime();
                let bpanels = self.bvlm_panels.as_ref().unwrap();
                let bte = self.bvlm_te_idx.as_ref().unwrap();
                let q_vlm = unyaw_quat(self.state.q, self.yaw180);
                let vlm_pivot = if self.yaw180 {
                    [-self.pivot[0], -self.pivot[1], self.pivot[2]]
                } else {
                    self.pivot
                };
                let bwp = self
                    .solver
                    .vlm_k
                    .hw_vlm_transform_f32(
                        bpanels,
                        vlm_v3(self.state.x_g),
                        vlm_v3(vlm_pivot),
                        vlm_quat(q_vlm),
                    )
                    .map_err(|e| e.to_string())?;
                let bwk = rt.buffer_from_slice(&self.vlm_wake).map_err(|e| e.to_string())?;
                let bgam = rt
                    .buffer_from_slice(&self.vlm_gamma_cur)
                    .map_err(|e| e.to_string())?;
                let u_wake_eff = wake_disp / dt;
                let new_wk = self
                    .solver
                    .vlm_k
                    .hw_vlm_wake_step_f32(
                        &bwk,
                        &bwp,
                        &bgam,
                        bte,
                        self.vlm_head_row,
                        self.vlm_prev_row,
                        self.vlm_has_prev,
                        vlm::Vec3 {
                            x: (-u_wake_eff) as f32,
                            y: 0.0,
                            z: 0.0,
                        },
                        dt as f32,
                        self.vlm_wake_eps as f32,
                        self.vlm_ns as i32,
                    )
                    .map_err(|e| e.to_string())?;
                self.vlm_wake = new_wk.to_vec();
                self.vlm_prev_row = self.vlm_head_row;
                self.vlm_head_row = (self.vlm_head_row + 1) % (self.vlm_n_wake_rows as i32);
                self.vlm_has_prev = 1;
            }
            if self.vlm_has_stage0 {
                self.vlm_t_prev = self.vlm_t_stage0;
                self.vlm_vg_prev = self.vlm_vg_stage0;
                self.vlm_omega_prev = self.vlm_omega_stage0;
                self.vlm_gamma_prev.copy_from_slice(&self.vlm_gamma_stage0);
                self.vlm_has_gamma_prev = true;
            }
        }
        Ok(())
    }
}
