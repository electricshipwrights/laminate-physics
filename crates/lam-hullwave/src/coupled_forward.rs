//! Forward GPU/CPU 6-DOF Coupled RK4 Seakeeping Solver with 5-level Geometric Multigrid
//! (`hullwave.lay`, `hullwave_rk4.lay`, `hullwave_coupled.lay`), optional M6 waterline-clipped
//! degree-3 harmonic WLS surface quadrature & Doctors (2003) dry-transom BC (`hullwave_surface.lay`),
//! and optional M7 2-way potential-split VLM submerged lifting hydrofoils with circular-buffer
//! trailing vortex-ring wakes (`hullwave_vlm.lay`).
//!
//! Runs natively on Apple Silicon Metal (`f32`) or C99 CPU (`f32`) via `lam_rt::Runtime`,
//! replacing the inline Objective-C++ `hw_sc_*` engine from `scripts/validate_hullwave_surface.py`.

use std::collections::BTreeMap;
use std::f64::consts::PI;

use lam_artifacts::{MeshArtifact, SdfBrickArtifact, TableArtifact};
use lam_rt::{Buffer, FaultBits, LamError, Runtime};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::grid::{
    HullBrickMetrics, TankGridSpec, build_hstencil, build_wsig, relaxation_coeff,
};
use crate::hullwave_coupled_gen as cpl;
use crate::hullwave_gen as hw;
use crate::hullwave_rk4_gen as rk4;
use crate::hullwave_surface_gen as surf;
use crate::hullwave_vlm_gen as vlm;
use crate::seakeeping_td::{TdRigidSpec, TdSeakeepingResult, TdWaveSpec};
use crate::steady_forward::{
    TransomMode, make_catamaran_surf_tris, pack_surf_tris_from_mesh, transom_dry_frac_doctors,
};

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
        }
        Ok(())
    }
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
fn default_gmg_rtol() -> f64 {
    1.0e-6
}
fn default_gmg_max_it() -> i32 {
    120
}
fn default_true() -> bool {
    true
}
fn default_radius_factor() -> f64 {
    2.5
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
            rtol: default_gmg_rtol(),
            max_pcg_it: default_gmg_max_it(),
            use_cross: true,
            radius_factor: default_radius_factor(),
            use_surface_wls: true,
            roll_damp_lin: 0.0,
            roll_damp_quad: 0.0,
            yaw180: false,
        }
    }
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

        let mut ws = CoupledWorkspace::new(self, tank, brick, mesh, foil, rigid, waves, cfg)?;

        // Auto-resolve mass from calm-water buoyancy when rigid.mass_kg <= 0
        if ws.mass <= 0.0 {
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
            let s_frame = u_spd * t0;
            ws.step_rk4(dt, t0, u_spd, 0.0, s_frame)?;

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

        let used_surf = ws.use_surface_wls && ws.nt > 0;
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
        };

        let mut summary = BTreeMap::new();
        summary.insert("speed_mps".into(), cfg.speed);
        summary.insert("dof_mask".into(), rigid.dof_mask as f64);
        summary.insert("mass_kg".into(), res.mass_kg);
        summary.insert("mean_surge_resistance_n".into(), res.mean_surge_resistance_n);
        summary.insert("rms_heave_m".into(), res.rms_heave_m);
        summary.insert("rms_roll_deg".into(), res.rms_roll_deg);
        summary.insert("rms_pitch_deg".into(), res.rms_pitch_deg);
        summary.insert("rms_az_mps2".into(), res.rms_az_mps2);

        let table = TableArtifact {
            title: "HullWave Forward 6-DOF Coupled RK4 Seakeeping Timeseries".to_string(),
            columns: vec![
                "t_s".into(),
                "x_m".into(),
                "y_m".into(),
                "z_m".into(),
                "roll_deg".into(),
                "pitch_deg".into(),
                "yaw_deg".into(),
                "fx_n".into(),
                "fy_n".into(),
                "fz_n".into(),
                "mx_nm".into(),
                "my_nm".into(),
                "mz_nm".into(),
            ],
            units: vec![
                "s".into(),
                "m".into(),
                "m".into(),
                "m".into(),
                "deg".into(),
                "deg".into(),
                "deg".into(),
                "N".into(),
                "N".into(),
                "N".into(),
                "N*m".into(),
                "N*m".into(),
                "N*m".into(),
            ],
            rows,
            summary,
        };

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

struct CoupledWorkspace<'a> {
    solver: &'a HullwaveCoupledSolver,
    nx: usize,
    ny: usize,
    nz: usize,
    n: usize,
    nf: usize,
    mg_dims: [[usize; 3]; 5],
    nt: usize,
    nt2: usize,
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
    demihull_offset: f64,
    wsig: [f32; 5],
    sig_f32: Vec<f32>,
    x_f32: Vec<f32>,
    y_f32: Vec<f32>,

    mass: f64,
    i_body: [f64; 9],
    pivot: [f64; 3],
    dof_free: [bool; 6],
    omega_moor: f64,
    f_tare: [f64; 3],
    m_tare: [f64; 3],
    roll_damp_lin: f64,
    roll_damp_quad: f64,
    transom_mode: TransomMode,
    has_transom: bool,
    fade_dur: f64,
    superpose_waves: bool,
    yaw180: bool,
    yaw0_rad: f64,

    x0: BodyState,
    state: BodyState,

    waves: Vec<WaveComp>,
    bwaves: Option<Buffer<cpl::HwWaveComp_lay_F32>>,

    // Brick metadata
    hw_bdims: hw::SdfTwoLevelDims,
    hw_bgeom: hw::SdfTwoLevelGeom_lay_F32,
    rk4_bdims: rk4::SdfTwoLevelDims,
    rk4_bgeom: rk4::SdfTwoLevelGeom_lay_F32,

    // Static buffers
    bx: Buffer<f32>,
    by: Buffer<f32>,
    bsig: Buffer<f32>,
    bgrid_shape: Buffer<i32>,
    bpool: Buffer<f32>,
    bslots: Buffer<i32>,
    bcoarse: Buffer<f32>,
    bsx_idx: Buffer<i32>,
    bsx_d1: Buffer<f32>,
    bsx_d4: Buffer<f32>,
    bsy_idx: Buffer<i32>,
    bsy_d1: Buffer<f32>,
    bsy_d4: Buffer<f32>,
    bnu: Buffer<f32>,
    bcs: [Buffer<i32>; 4],
    bzero_n: Buffer<f32>,
    bzero_nf: Buffer<f32>,
    bzero_nf_i32: Buffer<i32>,

    // Optional surface WLS static buffers
    btris: Option<Buffer<surf::HwSurfTri_lay_F32>>,
    bshape_nt2: Option<Buffer<i32>>,
    bshape_r_surf: Option<Buffer<i32>>,
    bshape_a_surf: Option<Buffer<i32>>,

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
    bvlm_zero_gdot: Option<Buffer<f32>>,
    vlm_wake: Vec<vlm::HwVlmRing_lay_F32>,
    vlm_gamma_cur: Vec<f32>,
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
    last_f_hydro: [f64; 6],
    last_accel: [f64; 6],
    last_foil_f: [f64; 6],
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
        let mg_dims = mg_level_dims(nx, ny, nz);

        let wsig_f64 = build_wsig(&tank.sig)?;
        let wsig = [
            wsig_f64[0] as f32,
            wsig_f64[1] as f32,
            wsig_f64[2] as f32,
            wsig_f64[3] as f32,
            wsig_f64[4] as f32,
        ];
        let nu = relaxation_coeff(
            &tank.x,
            &tank.y,
            tank.nu_max,
            tank.sponge_xmin,
            tank.sponge_xmax,
            tank.sponge_ymin,
            tank.sponge_ymax,
        );
        let (sx_idx_u, sx_d1_d, sx_d4_d) = build_hstencil(&tank.x);
        let (sy_idx_u, sy_d1_d, sy_d4_d) = build_hstencil(&tank.y);

        let flatten_idx = |v: &[[usize; 5]]| -> Vec<i32> {
            v.iter().flat_map(|r| r.iter().map(|&i| i as i32)).collect()
        };
        let flatten_f32 = |v: &[[f64; 5]]| -> Vec<f32> {
            v.iter().flat_map(|r| r.iter().map(|&x| x as f32)).collect()
        };
        let x_f32: Vec<f32> = tank.x.iter().map(|&v| v as f32).collect();
        let y_f32: Vec<f32> = tank.y.iter().map(|&v| v as f32).collect();
        let sig_f32: Vec<f32> = tank.sig.iter().map(|&v| v as f32).collect();
        let nu_f32: Vec<f32> = nu.iter().map(|&v| v as f32).collect();

        let bx = rt.buffer_from_slice(&x_f32).map_err(|e| e.to_string())?;
        let by = rt.buffer_from_slice(&y_f32).map_err(|e| e.to_string())?;
        let bsig = rt.buffer_from_slice(&sig_f32).map_err(|e| e.to_string())?;
        let bgrid_shape = rt.alloc_zeroed::<i32>(n).map_err(|e| e.to_string())?;

        let pool_fallback;
        let pool_slice: &[f32] = if brick.pool.is_empty() {
            let e = brick.meta.block_size.max(4) + 2;
            pool_fallback = vec![0.0f32; e * e * e];
            &pool_fallback
        } else {
            &brick.pool
        };
        let bpool = rt.buffer_from_slice(pool_slice).map_err(|e| e.to_string())?;
        let bslots = rt.buffer_from_slice(&brick.slots).map_err(|e| e.to_string())?;
        let bcoarse = rt.buffer_from_slice(&brick.coarse).map_err(|e| e.to_string())?;

        let bsx_idx = rt.buffer_from_slice(&flatten_idx(&sx_idx_u)).map_err(|e| e.to_string())?;
        let bsx_d1 = rt.buffer_from_slice(&flatten_f32(&sx_d1_d)).map_err(|e| e.to_string())?;
        let bsx_d4 = rt.buffer_from_slice(&flatten_f32(&sx_d4_d)).map_err(|e| e.to_string())?;
        let bsy_idx = rt.buffer_from_slice(&flatten_idx(&sy_idx_u)).map_err(|e| e.to_string())?;
        let bsy_d1 = rt.buffer_from_slice(&flatten_f32(&sy_d1_d)).map_err(|e| e.to_string())?;
        let bsy_d4 = rt.buffer_from_slice(&flatten_f32(&sy_d4_d)).map_err(|e| e.to_string())?;
        let bnu = rt.buffer_from_slice(&nu_f32).map_err(|e| e.to_string())?;

        let bcs = [
            rt.alloc_zeroed::<i32>(mg_dims[1][0] * mg_dims[1][1] * mg_dims[1][2])
                .map_err(|e| e.to_string())?,
            rt.alloc_zeroed::<i32>(mg_dims[2][0] * mg_dims[2][1] * mg_dims[2][2])
                .map_err(|e| e.to_string())?,
            rt.alloc_zeroed::<i32>(mg_dims[3][0] * mg_dims[3][1] * mg_dims[3][2])
                .map_err(|e| e.to_string())?,
            rt.alloc_zeroed::<i32>(mg_dims[4][0] * mg_dims[4][1] * mg_dims[4][2])
                .map_err(|e| e.to_string())?,
        ];
        let bzero_n = rt.alloc_zeroed::<f32>(n).map_err(|e| e.to_string())?;
        let bzero_nf = rt.alloc_zeroed::<f32>(nf).map_err(|e| e.to_string())?;
        let bzero_nf_i32 = rt.alloc_zeroed::<i32>(nf).map_err(|e| e.to_string())?;

        let m = &brick.meta;
        let hw_bdims = hw::SdfTwoLevelDims {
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
        let hw_bgeom = hw::SdfTwoLevelGeom_lay_F32 {
            fineOrigin: hw::Vec3 {
                x: m.origin[0] as f32,
                y: m.origin[1] as f32,
                z: m.origin[2] as f32,
            },
            fineSpacing: hw::Vec3 {
                x: m.spacing[0] as f32,
                y: m.spacing[1] as f32,
                z: m.spacing[2] as f32,
            },
            coarseOrigin: hw::Vec3 {
                x: m.coarse.origin[0] as f32,
                y: m.coarse.origin[1] as f32,
                z: m.coarse.origin[2] as f32,
            },
            coarseSpacing: hw::Vec3 {
                x: m.coarse.spacing[0] as f32,
                y: m.coarse.spacing[1] as f32,
                z: m.coarse.spacing[2] as f32,
            },
            symValue: m.sym_value as f32,
        };
        let rk4_bdims = rk4::SdfTwoLevelDims {
            nx: hw_bdims.nx,
            ny: hw_bdims.ny,
            nz: hw_bdims.nz,
            blockSize: hw_bdims.blockSize,
            bdx: hw_bdims.bdx,
            bdy: hw_bdims.bdy,
            bdz: hw_bdims.bdz,
            cnx: hw_bdims.cnx,
            cny: hw_bdims.cny,
            cnz: hw_bdims.cnz,
            symAxis: hw_bdims.symAxis,
        };
        let rk4_bgeom = rk4::SdfTwoLevelGeom_lay_F32 {
            fineOrigin: rk4::Vec3 {
                x: hw_bgeom.fineOrigin.x,
                y: hw_bgeom.fineOrigin.y,
                z: hw_bgeom.fineOrigin.z,
            },
            fineSpacing: rk4::Vec3 {
                x: hw_bgeom.fineSpacing.x,
                y: hw_bgeom.fineSpacing.y,
                z: hw_bgeom.fineSpacing.z,
            },
            coarseOrigin: rk4::Vec3 {
                x: hw_bgeom.coarseOrigin.x,
                y: hw_bgeom.coarseOrigin.y,
                z: hw_bgeom.coarseOrigin.z,
            },
            coarseSpacing: rk4::Vec3 {
                x: hw_bgeom.coarseSpacing.x,
                y: hw_bgeom.coarseSpacing.y,
                z: hw_bgeom.coarseSpacing.z,
            },
            symValue: hw_bgeom.symValue,
        };

        // Optional surface mesh triangles
        let mut surf_tris = mesh
            .map(|m_art| pack_surf_tris_from_mesh(m_art, cfg.yaw180))
            .unwrap_or_default();
        if !surf_tris.is_empty() && rigid.demihull_offset > 1.0e-9 {
            let y_max = surf_tris
                .iter()
                .flat_map(|t| [t.v0.y.abs(), t.v1.y.abs(), t.v2.y.abs()])
                .fold(0.0f32, f32::max) as f64;
            if y_max <= 1.01 * rigid.demihull_offset {
                surf_tris = make_catamaran_surf_tris(&surf_tris, rigid.demihull_offset);
            }
        }
        let nt = surf_tris.len();
        let has_transom = if nt > 0 {
            let mut x_lo_all = f64::INFINITY;
            let mut x_hi_all = f64::NEG_INFINITY;
            let mut tr_v_area = 0.0f64;
            let aft_sign = if cfg.yaw180 { 1.0 } else { -1.0 };
            let z_shift = rigid.cg0[2] - rigid.pivot[2];
            for t in &surf_tris {
                for v in [t.v0, t.v1, t.v2] {
                    x_lo_all = x_lo_all.min(v.x as f64);
                    x_hi_all = x_hi_all.max(v.x as f64);
                }
                if (t.flags & 2) != 0 && (t.nBody.x as f64) * aft_sign > 0.50 {
                    let z_min_t = (t.v0.z as f64).min(t.v1.z as f64).min(t.v2.z as f64) + z_shift;
                    if z_min_t < -1.0e-4 {
                        let ax = (t.v1.x - t.v0.x) as f64;
                        let ay = (t.v1.y - t.v0.y) as f64;
                        let az = (t.v1.z - t.v0.z) as f64;
                        let bx = (t.v2.x - t.v0.x) as f64;
                        let by = (t.v2.y - t.v0.y) as f64;
                        let bz = (t.v2.z - t.v0.z) as f64;
                        let cx = ay * bz - az * by;
                        let cy = az * bx - ax * bz;
                        let cz = ax * by - ay * bx;
                        tr_v_area += 0.5 * (cx * cx + cy * cy + cz * cz).sqrt();
                    }
                }
            }
            let l_all = (x_hi_all - x_lo_all).max(1.0e-3);
            tr_v_area > 2.5e-4 * l_all * l_all
        } else {
            false
        };
        let nt2 = nt
            .checked_mul(2)
            .ok_or_else(|| format!("surface mesh too large for WLS buffers (nt={nt})"))?;
        let n_r_surf = nt2
            .checked_mul(15)
            .ok_or_else(|| format!("surface mesh too large for WLS row buffer (nt={nt})"))?;
        let n_a_surf = nt2
            .checked_mul(240)
            .ok_or_else(|| format!("surface mesh too large for WLS stencil buffer (nt={nt})"))?;
        let (btris, bshape_nt2, bshape_r_surf, bshape_a_surf) = if nt > 0 {
            (
                Some(rt.buffer_from_slice(&surf_tris).map_err(|e| e.to_string())?),
                Some(rt.alloc_zeroed::<i32>(nt2).map_err(|e| e.to_string())?),
                Some(rt.alloc_zeroed::<i32>(n_r_surf).map_err(|e| e.to_string())?),
                Some(rt.alloc_zeroed::<i32>(n_a_surf).map_err(|e| e.to_string())?),
            )
        } else {
            (None, None, None, None)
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
            bvlm_zero_gdot,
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
                Some(rt.alloc_zeroed::<f32>(nb).map_err(|e| e.to_string())?),
                vec![empty_ring; nw],
            )
        } else {
            (false, 0, 0, 0, 0, 1.0e-3, None, None, None, Vec::new())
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
            mg_dims,
            nt,
            nt2,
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
            demihull_offset: rigid.demihull_offset,
            wsig,
            sig_f32,
            x_f32,
            y_f32,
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
            transom_mode: cfg.transom_mode,
            has_transom,
            fade_dur: cfg.t_fade,
            superpose_waves: cfg.superpose_waves,
            yaw180: cfg.yaw180,
            yaw0_rad,
            x0: init_state,
            state: init_state,
            waves,
            bwaves,
            hw_bdims,
            hw_bgeom,
            rk4_bdims,
            rk4_bgeom,
            bx,
            by,
            bsig,
            bgrid_shape,
            bpool,
            bslots,
            bcoarse,
            bsx_idx,
            bsx_d1,
            bsx_d4,
            bsy_idx,
            bsy_d1,
            bsy_d4,
            bnu,
            bcs,
            bzero_n,
            bzero_nf,
            bzero_nf_i32,
            btris,
            bshape_nt2,
            bshape_r_surf,
            bshape_a_surf,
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
            bvlm_zero_gdot,
            vlm_wake,
            vlm_gamma_cur: vec![0.0f32; vlm_nb],
            phi_s_r_warm: vec![0.0f32; nf],
            eta: vec![0.0f32; nf],
            phi_s: vec![0.0f32; nf],
            eta0: vec![0.0f32; nf],
            phi_s0: vec![0.0f32; nf],
            phi_warm: vec![0.0f32; n],
            psi0_warm: vec![0.0f32; n],
            psi_warm: std::array::from_fn(|_| vec![0.0f32; n]),
            last_a: [0.0; 36],
            last_f_hydro: [0.0; 6],
            last_accel: [0.0; 6],
            last_foil_f: [0.0; 6],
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
        if self.use_surface_wls && self.nt > 0 {
            let btris = self.btris.as_ref().unwrap();
            let bshape_nt2 = self.bshape_nt2.as_ref().unwrap();
            let xg_s = surf_v3(s.x_g);
            let bwet = self
                .solver
                .surf_k
                .hw_surf_clip_f32(
                    btris,
                    &beta,
                    &self.bx,
                    &self.by,
                    bshape_nt2,
                    xg_s,
                    surf_v3(self.pivot),
                    surf_quat(s.q),
                    surf::Tuple2 {
                        _1: self.nx as i32,
                        _2: self.ny as i32,
                    },
                )
                .map_err(|e| e.to_string())?;
            let hyd = self
                .solver
                .surf_k
                .hw_surf_hydrostatics_f32(&bwet, xg_s, self.rho as f32, self.grav as f32)
                .map_err(|e| e.to_string())?;
            return Ok(hyd.force.z as f64);
        }
        let bcut_hw = self
            .solver
            .hw_k
            .hw1_cutcell_assemble_f32(
                &self.bx,
                &self.by,
                &self.bsig,
                &beta,
                &self.bgrid_shape,
                self.h_depth as f32,
                hw_dims_tup(self.nx, self.ny, self.nz),
                &self.bpool,
                &self.bslots,
                &self.bcoarse,
                self.hw_bdims,
                self.hw_bgeom,
                self.hw_pose(&s),
            )
            .map_err(|e| e.to_string())?;
        let cut_rk4 = cutcell_hw_to_rk4(&bcut_hw.to_vec());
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
                &self.bzero_n,
                &self.bzero_n,
                &bcut_rk4,
                &self.bzero_nf,
                &beta,
                &self.bx,
                &self.by,
                &self.bsig,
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
        hw::SdfPose_lay_F32 {
            cg: hw::Vec3 {
                x: s.x_g[0] as f32,
                y: s.x_g[1] as f32,
                z: s.x_g[2] as f32,
            },
            pivot: hw::Vec3 {
                x: self.pivot[0] as f32,
                y: self.pivot[1] as f32,
                z: self.pivot[2] as f32,
            },
            quat: hw::Quat2x2 {
                wx: hw::Complex {
                    re: s.q[0] as f32,
                    im: s.q[1] as f32,
                },
                yz: hw::Complex {
                    re: s.q[2] as f32,
                    im: s.q[3] as f32,
                },
            },
            demihullOffset: self.demihull_offset as f32,
        }
    }

    fn rk4_pose(&self, s: &BodyState) -> rk4::SdfPose_lay_F32 {
        rk4::SdfPose_lay_F32 {
            cg: rk4_v3(s.x_g),
            pivot: rk4_v3(self.pivot),
            quat: rk4::Quat2x2 {
                wx: rk4::Complex {
                    re: s.q[0] as f32,
                    im: s.q[1] as f32,
                },
                yz: rk4::Complex {
                    re: s.q[2] as f32,
                    im: s.q[3] as f32,
                },
            },
            demihullOffset: self.demihull_offset as f32,
        }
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
                    &self.bx,
                    &self.by,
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
            let xv = (self.x_f32[ix] as f64) + s_frame;
            for iy in 0..self.ny {
                let yv = self.y_f32[iy] as f64;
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
        let rt = self.solver.runtime();
        let rtol_f32 = self.rtol.max(2.0e-6);
        let use_cross_i = if self.use_cross { 1 } else { 0 };
        let bx0 = rt.buffer_from_slice(warm).map_err(|e| e.to_string())?;
        self.n_solves += 1;
        let res = self.solver.hw_k.hw1_cutcell_solve_f32(
            bop,
            &mgs[0],
            &mgs[1],
            &mgs[2],
            &mgs[3],
            brhs,
            &bx0,
            hw_dims_tup(self.nx, self.ny, self.nz),
            use_cross_i,
            rtol_f32,
            self.max_pcg_it,
        );
        let bsol = match res {
            Ok(b) => b,
            Err(LamError::KernelFault { bits, .. }) if bits.0 == FaultBits::NOCONVERGE => {
                self.pcg_fallbacks += 1;
                let brhs_fb = if self.use_cross {
                    Some(build_fallback_rhs(self)?)
                } else {
                    None
                };
                let rhs_ref = brhs_fb.as_ref().unwrap_or(brhs);
                let fallback_tols = [rtol_f32, rtol_f32.max(2.0e-5), rtol_f32.max(1.0e-4)];
                let mut solved = None;
                let mut last_err = String::new();
                for &ftol in &fallback_tols {
                    self.n_solves += 1;
                    match self.solver.hw_k.hw1_cutcell_solve_f32(
                        bop,
                        &mgs[0],
                        &mgs[1],
                        &mgs[2],
                        &mgs[3],
                        rhs_ref,
                        &self.bzero_n,
                        hw_dims_tup(self.nx, self.ny, self.nz),
                        0,
                        ftol,
                        self.max_pcg_it * 3,
                    ) {
                        Ok(b) => {
                            solved = Some(b);
                            break;
                        }
                        Err(LamError::KernelFault { bits, .. })
                            if bits.0 == FaultBits::NOCONVERGE =>
                        {
                            last_err = format!("hw1_cutcell_solve_f32 NOCONVERGE at rtol={ftol:e}");
                            continue;
                        }
                        Err(e) => {
                            return Err(format!(
                                "hw1_cutcell_solve_f32 failed on 7-pt fallback: {e}"
                            ));
                        }
                    }
                }
                solved.ok_or(last_err)?
            }
            Err(e) => return Err(format!("hw1_cutcell_solve_f32 failed: {e}")),
        };
        let sol = bsol.to_vec();
        if sol.iter().any(|v| !v.is_finite()) {
            return Err("non-finite potential returned by hw1_cutcell_solve_f32".to_string());
        }
        Ok(sol)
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
        let rt = self.solver.runtime();
        let mut q_mod = queries.to_vec();
        let mut active_map: Vec<usize> = Vec::new();
        let mut vlm_fields: Vec<vlm::HwVlmFieldGrad_lay_F32> = Vec::new();

        if self.has_vlm {
            if let (Some(bwp), Some(bg), Some(bwk)) = (bwpanels, bgamma, bwake) {
                let mut pts = Vec::new();
                for (k, q) in q_mod.iter().enumerate() {
                    if q.active > 0.5 {
                        active_map.push(k);
                        pts.push(vlm::Vec3 {
                            x: q.pos.x,
                            y: q.pos.y,
                            z: q.pos.z,
                        });
                    }
                }
                if !pts.is_empty() {
                    let bpts = rt.buffer_from_slice(&pts).map_err(|e| e.to_string())?;
                    vlm_fields = self
                        .solver
                        .vlm_k
                        .hw_vlm_eval_points_grad_f32(bwp, bg, bwk, &bpts)
                        .map_err(|e| e.to_string())?
                        .to_vec();
                    for (m, &k) in active_map.iter().enumerate() {
                        let fv = vlm_fields[m].vel;
                        let nrm = q_mod[k].norm;
                        q_mod[k].gn -= fv.x * nrm.x + fv.y * nrm.y + fv.z * nrm.z;
                    }
                }
            }
        }

        let bq = rt.buffer_from_slice(&q_mod).map_err(|e| e.to_string())?;
        let mut res = self
            .solver
            .surf_k
            .hw_wls_eval_f32(
                &bq,
                bphi,
                bcut_surf,
                beta,
                bphi_s_for_wls,
                &self.bx,
                &self.by,
                &self.bsig,
                bshape_r,
                bshape_a,
                self.h_depth as f32,
                self.radius_factor as f32,
                surf_v3(s.x_g),
                surf_v3(self.pivot),
                surf_quat(s.q),
                self.demihull_offset.abs() as f32,
                surf_dims_tup(self.nx, self.ny, self.nz),
            )
            .map_err(|e| e.to_string())?
            .to_vec();

        if self.has_vlm && !active_map.is_empty() {
            for (m, &k) in active_map.iter().enumerate() {
                let fg = &vlm_fields[m];
                let nrm = q_mod[k].norm;
                res[k].phiVal += fg.phi;
                res[k].gradPhi.x += fg.vel.x;
                res[k].gradPhi.y += fg.vel.y;
                res[k].gradPhi.z += fg.vel.z;
                res[k].hessDiag.x += fg.hessDiag.x;
                res[k].hessDiag.y += fg.hessDiag.y;
                res[k].hessDiag.z += fg.hessDiag.z;
                res[k].hessOff.x += fg.hessOff.x;
                res[k].hessOff.y += fg.hessOff.y;
                res[k].hessOff.z += fg.hessOff.z;
                res[k].hessN.x += fg.hessDiag.x * nrm.x + fg.hessOff.x * nrm.y + fg.hessOff.y * nrm.z;
                res[k].hessN.y += fg.hessOff.x * nrm.x + fg.hessDiag.y * nrm.y + fg.hessOff.z * nrm.z;
                res[k].hessN.z += fg.hessOff.y * nrm.x + fg.hessOff.z * nrm.y + fg.hessDiag.z * nrm.z;
            }
        }
        Ok(res)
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
    ) -> Result<(Vec<f32>, Vec<f32>, BodyState), String> {
        let rt = self.solver.runtime();
        let mut s = *st_in;
        quat_normalize(&mut s.q);

        let (eta_t, phi_t) = self.eval_airy_target(t, s_frame)?;
        let beta_t = rt.buffer_from_slice(&eta_t).map_err(|e| e.to_string())?;
        let bphi_t = rt.buffer_from_slice(&phi_t).map_err(|e| e.to_string())?;
        let cw = self.wave_transparency(t);

        // 1. Waterplane fill (2 passes, matching `sc_eval_stage`)
        let rk4_pose = self.rk4_pose(&s);
        let mut bwp_rk4 = None;
        for _ in 0..2 {
            let be = rt.buffer_from_slice(&self.eta).map_err(|e| e.to_string())?;
            let bp = rt.buffer_from_slice(&self.phi_s).map_err(|e| e.to_string())?;
            let bwp = self
                .solver
                .rk4_k
                .hw_fs_waterplane_fill_f32(
                    &be,
                    &bp,
                    &self.bx,
                    &self.by,
                    rk4::Tuple2 {
                        _1: self.nx as i32,
                        _2: self.ny as i32,
                    },
                    &self.bpool,
                    &self.bslots,
                    &self.bcoarse,
                    self.rk4_bdims,
                    self.rk4_bgeom,
                    rk4_pose,
                )
                .map_err(|e| e.to_string())?;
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
        let bcut_hw = self
            .solver
            .hw_k
            .hw1_cutcell_assemble_f32(
                &self.bx,
                &self.by,
                &self.bsig,
                &beta,
                &self.bgrid_shape,
                self.h_depth as f32,
                hw_dims_tup(self.nx, self.ny, self.nz),
                &self.bpool,
                &self.bslots,
                &self.bcoarse,
                self.hw_bdims,
                self.hw_bgeom,
                self.hw_pose(&s),
            )
            .map_err(|e| e.to_string())?;
        let cut_hw_vec = bcut_hw.to_vec();
        let (op_vec, mg0_vec) = unpack_cutcell_for_solve(&cut_hw_vec);
        let bop = rt.buffer_from_slice(&op_vec).map_err(|e| e.to_string())?;
        let bmg0 = rt.buffer_from_slice(&mg0_vec).map_err(|e| e.to_string())?;
        let mut mgs: Vec<Buffer<hw::HwMgCell_lay_F32>> = Vec::with_capacity(4);
        for lv in 0..4 {
            let [fx, fy, fz] = self.mg_dims[lv];
            let fine_ref = if lv == 0 { &bmg0 } else { &mgs[lv - 1] };
            let next = self
                .solver
                .hw_k
                .hw_mg_coarsen_f32(fine_ref, &self.bcs[lv], hw_dims_tup(fx, fy, fz))
                .map_err(|e| e.to_string())?;
            mgs.push(next);
        }

        let cut_rk4_vec = cutcell_hw_to_rk4(&cut_hw_vec);
        let cut_cpl_vec = cutcell_hw_to_cpl(&cut_hw_vec);
        let cut_surf_vec = cutcell_hw_to_surf(&cut_hw_vec);
        let bcut_rk4 = rt.buffer_from_slice(&cut_rk4_vec).map_err(|e| e.to_string())?;
        let bcut_cpl = rt.buffer_from_slice(&cut_cpl_vec).map_err(|e| e.to_string())?;
        let bcut_surf = rt.buffer_from_slice(&cut_surf_vec).map_err(|e| e.to_string())?;

        // 3. Clip surface triangles once per stage if M6 surface WLS enabled
        let bwet_opt = if self.use_surface_wls && self.nt > 0 {
            let btris = self.btris.as_ref().unwrap();
            let bshape_nt2 = self.bshape_nt2.as_ref().unwrap();
            Some(
                self.solver
                    .surf_k
                    .hw_surf_clip_f32(
                        btris,
                        &beta,
                        &self.bx,
                        &self.by,
                        bshape_nt2,
                        surf_v3(s.x_g),
                        surf_v3(self.pivot),
                        surf_quat(s.q),
                        surf::Tuple2 {
                            _1: self.nx as i32,
                            _2: self.ny as i32,
                        },
                    )
                    .map_err(|e| e.to_string())?,
            )
        } else {
            None
        };

        let dims_cpl = cpl_dims_tup(self.nx, self.ny, self.nz);
        let dims_rk4 = rk4_dims_tup(self.nx, self.ny, self.nz);
        let dims_surf = surf_dims_tup(self.nx, self.ny, self.nz);
        let dims_vlm = vlm_dims_tup(self.nx, self.ny, self.nz);
        let use_cross_i = if self.use_cross { 1 } else { 0 };
        let u_body_arr = [u_spd + s.v_g[0], s.v_g[1], s.v_g[2]];

        // 4. Velocity potential `phi` solve (with optional 2-way potential-split VLM coupling)
        let mut phi_s_r = self.phi_s.clone();
        let mut vlm_fs_vec: Vec<vlm::HwVlmField_lay_F32> = Vec::new();
        let mut bwpanels_vlm: Option<Buffer<vlm::HwVlmWorldPanel_lay_F32>> = None;
        let mut bgamma_vlm: Option<Buffer<f32>> = None;
        let mut bwake_vlm: Option<Buffer<vlm::HwVlmRing_lay_F32>> = None;
        let mut buext_vlm: Option<Buffer<vlm::Vec3>> = None;

        if self.has_vlm {
            let bpanels = self.bvlm_panels.as_ref().unwrap();
            let q_vlm = unyaw_quat(s.q, self.yaw180);
            let vlm_pivot = if self.yaw180 {
                [-self.pivot[0], -self.pivot[1], self.pivot[2]]
            } else {
                self.pivot
            };
            let bwp = self
                .solver
                .vlm_k
                .hw_vlm_transform_f32(bpanels, vlm_v3(s.x_g), vlm_v3(vlm_pivot), vlm_quat(q_vlm))
                .map_err(|e| e.to_string())?;
            let wp_vec = bwp.to_vec();
            let pts: Vec<vlm::Vec3> = wp_vec.iter().map(|p| p.xc).collect();
            let bpts = rt.buffer_from_slice(&pts).map_err(|e| e.to_string())?;
            let bwk = rt.buffer_from_slice(&self.vlm_wake).map_err(|e| e.to_string())?;

            let cut_vlm_vec = cutcell_hw_to_vlm(&cut_hw_vec);
            let bcut_vlm = rt.buffer_from_slice(&cut_vlm_vec).map_err(|e| e.to_string())?;

            let mut buext = if self.vlm_phi_valid {
                let bphi_prev = rt.buffer_from_slice(&self.phi_warm).map_err(|e| e.to_string())?;
                let bps_prev = rt.buffer_from_slice(&self.phi_s_r_warm).map_err(|e| e.to_string())?;
                self.solver
                    .vlm_k
                    .hw_vlm_interp_grid_vel_cut_f32(
                        &bpts,
                        &bphi_prev,
                        &bps_prev,
                        1,
                        &bcut_vlm,
                        &beta,
                        &self.bx,
                        &self.by,
                        &self.bsig,
                        self.h_depth as f32,
                        dims_vlm,
                    )
                    .map_err(|e| e.to_string())?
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

            let mut bgam_final = None;
            for _it in 0..self.vlm_iters {
                let bgam = self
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
                    .map_err(|e| e.to_string())?;

                vlm_fs_vec = self
                    .solver
                    .vlm_k
                    .hw_vlm_eval_fs_f32(&bwp, &bgam, &bwk, &self.bx, &self.by, &beta, self.ny as i32)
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

                let crhs_vec = self
                    .solver
                    .vlm_k
                    .hw_vlm_cutcell_rhs_f32(&bcut_vlm, &bwp, &bgam, &bwk)
                    .map_err(|e| e.to_string())?
                    .to_vec();
                for i in 0..self.n {
                    rhs_vec[i] += crhs_vec[i];
                }
                let brhs = rt.buffer_from_slice(&rhs_vec).map_err(|e| e.to_string())?;
                let warm_phi = self.phi_warm.clone();
                let mut phi_sol = self.run_pcg(&bop, &mgs, &brhs, &warm_phi, |ws| {
                    let mut fb_vec = ws
                        .build_wave_rhs_with_cross(
                            &bcut_cpl, &bps_r, u_body_arr, s.omega, s.x_g, cw, t, s_frame, 0,
                        )?
                        .to_vec();
                    for i in 0..ws.n {
                        fb_vec[i] += crhs_vec[i];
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

                // Always refresh external grid velocity u_r after the phi_r solve so
                // hw_vlm_forces_f32 uses converged u_r rather than stale (it - 1) velocity.
                let bphi_cur = rt.buffer_from_slice(&self.phi_warm).map_err(|e| e.to_string())?;
                buext = self
                    .solver
                    .vlm_k
                    .hw_vlm_interp_grid_vel_cut_f32(
                        &bpts,
                        &bphi_cur,
                        &bps_r,
                        1,
                        &bcut_vlm,
                        &beta,
                        &self.bx,
                        &self.by,
                        &self.bsig,
                        self.h_depth as f32,
                        dims_vlm,
                    )
                    .map_err(|e| e.to_string())?;
                bgam_final = Some(bgam);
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

        // 5. Modal potentials `psi_j` + implicit added-mass matrix A[:, j] (hull + optional VLM foil)
        let mut a_mat = [0.0f64; 36];
        for j in 0..6 {
            if !self.dof_free[j] {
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
            let bpsi_j = rt.buffer_from_slice(&self.psi_warm[j]).map_err(|e| e.to_string())?;

            let col_j: [f64; 6] = if let Some(bwet) = &bwet_opt {
                let bsq_m = self
                    .solver
                    .surf_k
                    .hw_surf_modal_wls_queries_f32(bwet, surf_v3(s.x_g), j as i32)
                    .map_err(|e| e.to_string())?;
                let bwls_m = self
                    .solver
                    .surf_k
                    .hw_wls_eval_f32(
                        &bsq_m,
                        &bpsi_j,
                        &bcut_surf,
                        &beta,
                        &self.bzero_nf,
                        &self.bx,
                        &self.by,
                        &self.bsig,
                        self.bshape_r_surf.as_ref().unwrap(),
                        self.bshape_a_surf.as_ref().unwrap(),
                        self.h_depth as f32,
                        self.radius_factor as f32,
                        surf_v3(s.x_g),
                        surf_v3(self.pivot),
                        surf_quat(s.q),
                        self.demihull_offset.abs() as f32,
                        dims_surf,
                    )
                    .map_err(|e| e.to_string())?;
                let wr = self
                    .solver
                    .surf_k
                    .hw_surf_modal_wrench_wls_f32(bwet, &bwls_m, self.rho as f32, surf_v3(s.x_g))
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
        if self.has_vlm {
            if let Some(bwp) = &bwpanels_vlm {
                // High-frequency free-surface condition psi_j = 0 on z = 0 requires anti-image
                // (imageMode = +1, zImg = 0.0), avoiding 15-40% added-mass overestimate near FS.
                let am_vlm = self
                    .solver
                    .vlm_k
                    .hw_vlm_modal_added_mass_f32(bwp, vlm_v3(s.x_g), self.rho as f32, 1, 0.0)
                    .map_err(|e| e.to_string())?
                    .to_vec();
                for i in 0..6 {
                    for j in 0..6 {
                        if self.dof_free[j] {
                            a_mat[i * 6 + j] += am_vlm[i * 6 + j] as f64;
                        }
                    }
                }
            }
        }

        // 6. Zakharov free-surface RHS (with exact VLM top-4 sub-surface injection when VLM enabled)
        let bphi_for_fs = if self.has_vlm {
            let mut ph_tmp = self.phi_warm.clone();
            let nz = self.nz;
            for ij in 0..self.nf {
                let pv = vlm_fs_vec[ij].phi;
                let wv = vlm_fs_vec[ij].vel.z;
                let dcol = (self.h_depth as f32) + self.eta[ij];
                let base = ij * nz;
                for k in 1..=4.min(nz - 1) {
                    let iz = nz - 1 - k;
                    ph_tmp[base + iz] += pv + dcol * self.sig_f32[iz] * wv;
                }
            }
            rt.buffer_from_slice(&ph_tmp).map_err(|e| e.to_string())?
        } else {
            rt.buffer_from_slice(&self.phi_warm).map_err(|e| e.to_string())?
        };
        let bfs_out = self
            .solver
            .rk4_k
            .hw_fs_rhs_f32(
                &bphi_for_fs,
                &bcut_rk4,
                &bwp_rk4,
                &self.bnu,
                &beta_t,
                &bphi_t,
                &self.bx,
                &self.by,
                &self.bsig,
                &self.bsx_idx,
                &self.bsx_d1,
                &self.bsx_d4,
                &self.bsy_idx,
                &self.bsy_d1,
                &self.bsy_d4,
                self.wsig[0],
                self.wsig[1],
                self.wsig[2],
                self.wsig[3],
                self.wsig[4],
                self.h_depth as f32,
                self.grav as f32,
                u_spd as f32,
                self.upwind as f32,
                dims_rk4,
            )
            .map_err(|e| e.to_string())?;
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

        // 7. Acceleration potential `psi_0` RHS + 5-level GMG-PCG solve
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
            let nh = hull_idx.len();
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
            let bsr = rt.alloc_zeroed::<i32>(nh * 15).map_err(|e| e.to_string())?;
            let bsa = rt.alloc_zeroed::<i32>(nh * 240).map_err(|e| e.to_string())?;
            let cwls_vec = self.eval_wls_split(
                &bcq.to_vec(),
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
                    &self.bx,
                    &self.by,
                    &self.bsig,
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
                        &ws.bx,
                        &ws.by,
                        &ws.bsig,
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
        let mut f0 = if let Some(bwet) = &bwet_opt {
            let (dry_f, sep_f) = match self.transom_mode {
                TransomMode::Dry => (1.0, 1.0),
                TransomMode::Wet => (0.0, 0.0),
                TransomMode::Auto => {
                    if self.has_transom {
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
                        if hyd.transomDepth > 1.0e-6 {
                            (
                                transom_dry_frac_doctors(
                                    u_spd + s.v_g[0],
                                    hyd.transomDepth as f64,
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
            };
            self.last_dry_frac = dry_f;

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
            let wls_vec = self.eval_wls_split(
                &bsq.to_vec(),
                &bphi_reg,
                &bcut_surf,
                &beta,
                &bphi_s_r,
                self.bshape_r_surf.as_ref().unwrap(),
                self.bshape_a_surf.as_ref().unwrap(),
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
            let bwls_p0 = self
                .solver
                .surf_k
                .hw_wls_eval_f32(
                    &bp0q,
                    &bpsi0,
                    &bcut_surf,
                    &beta,
                    &bpsi0_dir,
                    &self.bx,
                    &self.by,
                    &self.bsig,
                    self.bshape_r_surf.as_ref().unwrap(),
                    self.bshape_a_surf.as_ref().unwrap(),
                    self.h_depth as f32,
                    self.radius_factor as f32,
                    surf_v3(s.x_g),
                    surf_v3(self.pivot),
                    surf_quat(s.q),
                    self.demihull_offset.abs() as f32,
                    dims_surf,
                )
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
                    &self.bx,
                    &self.by,
                    &self.bsig,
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
            let wet_vec = bwet.to_vec();
            let mut nwet = 0usize;
            let mut nok = 0usize;
            for k in 0..self.nt2 {
                if wet_vec[k].area > 1.0e-14 {
                    nwet += 1;
                    if wls_vec[k].ok != 0 {
                        nok += 1;
                    }
                }
            }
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
                    &self.bx,
                    &self.by,
                    &self.bsig,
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
        };

        // 8b. VLM foil circulatory force + moment (unsteady added mass A_foil is carried implicitly on LHS)
        if self.has_vlm {
            if let (Some(bwp), Some(bg), Some(bwk), Some(bue), Some(bgdot_zero)) = (
                &bwpanels_vlm,
                &bgamma_vlm,
                &bwake_vlm,
                &buext_vlm,
                &self.bvlm_zero_gdot,
            ) {
                let fv = self
                    .solver
                    .vlm_k
                    .hw_vlm_forces_f32(
                        bwp,
                        bg,
                        bgdot_zero,
                        bwk,
                        bue,
                        vlm_v3(s.x_g),
                        vlm_v3(u_body_arr),
                        vlm_v3(s.omega),
                        self.rho as f32,
                        0,
                        0.0,
                    )
                    .map_err(|e| e.to_string())?;
                self.last_foil_f = [
                    fv.force.x as f64,
                    fv.force.y as f64,
                    fv.force.z as f64,
                    fv.moment.x as f64,
                    fv.moment.y as f64,
                    fv.moment.z as f64,
                ];
                for i in 0..6 {
                    f0[i] += self.last_foil_f[i];
                }
            }
        }

        // 8c. Optional viscous bare-hull roll damping (hydrodynamic moment)
        if self.roll_damp_lin > 0.0 || self.roll_damp_quad > 0.0 {
            let r_d = quat_to_rot(s.q);
            let p_body = r_d[0] * s.omega[0] + r_d[3] * s.omega[1] + r_d[6] * s.omega[2];
            let m_visc_x = -(self.roll_damp_lin * p_body + self.roll_damp_quad * p_body.abs() * p_body);
            f0[3] += r_d[0] * m_visc_x;
            f0[4] += r_d[3] * m_visc_x;
            f0[5] += r_d[6] * m_visc_x;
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
        let a_body = self.solve_body_accel(&s, u_dot, &a_mat, &f_rhs);
        let mut f_hydro = f_hydro_0;
        for i in 0..6 {
            let mut am_a = 0.0;
            for j in 0..6 {
                am_a += a_mat[i * 6 + j] * a_body[j];
            }
            f_hydro[i] -= am_a;
        }
        self.last_a = a_mat;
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

    fn solve_body_accel(&self, s: &BodyState, u_dot: f64, a_mat: &[f64; 36], f0: &[f64; 6]) -> [f64; 6] {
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
        let nf = free_idx.len();
        if nf > 0 {
            let mut sff = vec![0.0f64; nf * nf];
            let mut rf = vec![0.0f64; nf];
            for (ii, &fi) in free_idx.iter().enumerate() {
                rf[ii] = rhs[fi];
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

    fn step_rk4(
        &mut self,
        dt: f64,
        t0: f64,
        u_spd: f64,
        u_dot: f64,
        s_frame: f64,
    ) -> Result<(), String> {
        let y0 = self.state;
        let (k_e0, k_p0, kb0) = self.eval_stage(&y0, t0, u_spd, u_dot, s_frame, true)?;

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
            let (ke, kp, kbi) = self.eval_stage(
                &ys,
                t0 + t_off[st - 1],
                u_spd,
                u_dot,
                s_frame + u_spd * t_off[st - 1],
                false,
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

        // Advance M7 circular-buffer VLM wake one full RK4 step
        if self.has_vlm {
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
                        x: (-u_spd) as f32,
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
        Ok(())
    }
}

// ============================================================================
// Math & Struct Conversion Helpers
// ============================================================================

fn quat_normalize(q: &mut [f64; 4]) {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if n > 1.0e-15 {
        for v in q.iter_mut() {
            *v /= n;
        }
    } else {
        *q = [1.0, 0.0, 0.0, 0.0];
    }
}

fn quat_to_rot(q: [f64; 4]) -> [f64; 9] {
    let (w, x, y, z) = (q[0], q[1], q[2], q[3]);
    [
        1.0 - 2.0 * (y * y + z * z),
        2.0 * (x * y - w * z),
        2.0 * (x * z + w * y),
        2.0 * (x * y + w * z),
        1.0 - 2.0 * (x * x + z * z),
        2.0 * (y * z - w * x),
        2.0 * (x * z - w * y),
        2.0 * (y * z + w * x),
        1.0 - 2.0 * (x * x + y * y),
    ]
}

fn quat_deriv(q: [f64; 4], om: [f64; 3]) -> [f64; 4] {
    let (w, x, y, z) = (q[0], q[1], q[2], q[3]);
    let (ox, oy, oz) = (om[0], om[1], om[2]);
    [
        0.5 * (-ox * x - oy * y - oz * z),
        0.5 * (ox * w + oy * z - oz * y),
        0.5 * (-ox * z + oy * w + oz * x),
        0.5 * (ox * y - oy * x + oz * w),
    ]
}

fn euler_zyx_to_quat(rpy: [f64; 3]) -> [f64; 4] {
    let (sr, cr) = (0.5 * rpy[0]).sin_cos();
    let (sp, cp) = (0.5 * rpy[1]).sin_cos();
    let (sy, cy) = (0.5 * rpy[2]).sin_cos();
    [
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ]
}

fn unyaw_quat(q_in: [f64; 4], yaw180: bool) -> [f64; 4] {
    if yaw180 {
        // Right-multiply by q_yaw180^{-1} = (0, 0, 0, -1) -> (z, -y, x, -w)
        [q_in[3], -q_in[2], q_in[1], -q_in[0]]
    } else {
        q_in
    }
}

fn quat_yaw_unyawed(q_in: [f64; 4], yaw180: bool) -> f64 {
    let q = unyaw_quat(q_in, yaw180);
    let (qw, qx, qy, qz) = (q[0], q[1], q[2], q[3]);
    let siny_cosp = 2.0 * (qw * qz + qx * qy);
    let cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz);
    siny_cosp.atan2(cosy_cosp)
}

fn quat_to_euler_zyx_deg_unyawed(q_in: [f64; 4], yaw180: bool) -> [f64; 3] {
    let q = unyaw_quat(q_in, yaw180);
    let (qw, qx, qy, qz) = (q[0], q[1], q[2], q[3]);
    let sinr_cosp = 2.0 * (qw * qx + qy * qz);
    let cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy);
    let sinp = (2.0 * (qw * qy - qz * qx)).clamp(-1.0, 1.0);
    let siny_cosp = 2.0 * (qw * qz + qx * qy);
    let cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz);
    [
        sinr_cosp.atan2(cosr_cosp).to_degrees(),
        sinp.asin().to_degrees(),
        siny_cosp.atan2(cosy_cosp).to_degrees(),
    ]
}

fn solve_small_linear(n: usize, a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut m = vec![vec![0.0f64; n + 1]; n];
    for i in 0..n {
        for j in 0..n {
            m[i][j] = a[i * n + j];
        }
        m[i][n] = b[i];
    }
    for k in 0..n {
        let mut piv = k;
        let mut mx = m[k][k].abs();
        for i in (k + 1)..n {
            if m[i][k].abs() > mx {
                mx = m[i][k].abs();
                piv = i;
            }
        }
        if piv != k {
            m.swap(k, piv);
        }
        let d = if m[k][k].abs() < 1.0e-18 {
            1.0e-18
        } else {
            m[k][k]
        };
        for i in (k + 1)..n {
            let f = m[i][k] / d;
            for j in k..=n {
                m[i][j] -= f * m[k][j];
            }
        }
    }
    let mut x = vec![0.0f64; n];
    for i in (0..n).rev() {
        let mut s = m[i][n];
        for j in (i + 1)..n {
            s -= m[i][j] * x[j];
        }
        let d = if m[i][i].abs() > 1.0e-18 {
            m[i][i]
        } else {
            1.0e-18
        };
        x[i] = s / d;
    }
    x
}

fn mg_level_dims(nx: usize, ny: usize, nz: usize) -> [[usize; 3]; 5] {
    let mut d = [[nx, ny, nz]; 5];
    for k in 1..5 {
        let [px, py, pz] = d[k - 1];
        d[k] = [px.div_ceil(2), py.div_ceil(2), pz.div_ceil(2)];
    }
    d
}

fn hw_dims_tup(nx: usize, ny: usize, nz: usize) -> hw::Tuple2 {
    hw::Tuple2 {
        _1: nx as i32,
        _2: hw::Tuple2_2 {
            _1: ny as i32,
            _2: nz as i32,
        },
    }
}

fn rk4_dims_tup(nx: usize, ny: usize, nz: usize) -> rk4::Tuple2_2 {
    rk4::Tuple2_2 {
        _1: nx as i32,
        _2: rk4::Tuple2 {
            _1: ny as i32,
            _2: nz as i32,
        },
    }
}

fn cpl_dims_tup(nx: usize, ny: usize, nz: usize) -> cpl::Tuple2 {
    cpl::Tuple2 {
        _1: nx as i32,
        _2: cpl::Tuple2_2 {
            _1: ny as i32,
            _2: nz as i32,
        },
    }
}

fn surf_dims_tup(nx: usize, ny: usize, nz: usize) -> surf::Tuple2_2 {
    surf::Tuple2_2 {
        _1: nx as i32,
        _2: surf::Tuple2 {
            _1: ny as i32,
            _2: nz as i32,
        },
    }
}

fn vlm_dims_tup(nx: usize, ny: usize, nz: usize) -> vlm::Tuple2 {
    vlm::Tuple2 {
        _1: nx as i32,
        _2: vlm::Tuple2_2 {
            _1: ny as i32,
            _2: nz as i32,
        },
    }
}

fn rk4_v3(v: [f64; 3]) -> rk4::Vec3 {
    rk4::Vec3 {
        x: v[0] as f32,
        y: v[1] as f32,
        z: v[2] as f32,
    }
}

fn cpl_v3(v: [f64; 3]) -> cpl::Vec3 {
    cpl::Vec3 {
        x: v[0] as f32,
        y: v[1] as f32,
        z: v[2] as f32,
    }
}

fn surf_v3(v: [f64; 3]) -> surf::Vec3 {
    surf::Vec3 {
        x: v[0] as f32,
        y: v[1] as f32,
        z: v[2] as f32,
    }
}

fn vlm_v3(v: [f64; 3]) -> vlm::Vec3 {
    vlm::Vec3 {
        x: v[0] as f32,
        y: v[1] as f32,
        z: v[2] as f32,
    }
}

fn surf_quat(q: [f64; 4]) -> surf::Quat2x2 {
    surf::Quat2x2 {
        wx: surf::Complex {
            re: q[0] as f32,
            im: q[1] as f32,
        },
        yz: surf::Complex {
            re: q[2] as f32,
            im: q[3] as f32,
        },
    }
}

fn vlm_quat(q: [f64; 4]) -> vlm::Quat2x2 {
    vlm::Quat2x2 {
        wx: vlm::Complex {
            re: q[0] as f32,
            im: q[1] as f32,
        },
        yz: vlm::Complex {
            re: q[2] as f32,
            im: q[3] as f32,
        },
    }
}

fn unpack_cutcell_for_solve(
    cd: &[hw::HwCutCellData_lay_F32],
) -> (Vec<hw::HwCutCellOp_lay_F32>, Vec<hw::HwMgCell_lay_F32>) {
    let mut op = Vec::with_capacity(cd.len());
    let mut mg0 = Vec::with_capacity(cd.len());
    for c in cd {
        op.push(hw::HwCutCellOp_lay_F32 {
            cx: c.cx,
            cy: c.cy,
            cz: c.cz,
            cXs: c.cXs,
            cYs: c.cYs,
            dex: c.dex,
            act: c.act,
        });
        let d = c.cx.re + c.cx.im + c.cy.re + c.cy.im + c.cz.re + c.cz.im + c.dex;
        let inv_d = if c.act > 0.5 && d > 1.0e-14 {
            1.0 / d
        } else {
            0.0
        };
        mg0.push(hw::HwMgCell_lay_F32 {
            cx: c.cx,
            cy: c.cy,
            cz: c.cz,
            invDiag: inv_d,
            dex: c.dex,
            act: c.act,
        });
    }
    (op, mg0)
}

fn cutcell_hw_to_rk4(src: &[hw::HwCutCellData_lay_F32]) -> Vec<rk4::HwCutCellData_lay_F32> {
    src.iter()
        .map(|c| rk4::HwCutCellData_lay_F32 {
            cx: rk4::Complex { re: c.cx.re, im: c.cx.im },
            cy: rk4::Complex { re: c.cy.re, im: c.cy.im },
            cz: rk4::Complex { re: c.cz.re, im: c.cz.im },
            cXs: c.cXs,
            cYs: c.cYs,
            dex: c.dex,
            act: c.act,
            phiSdf: c.phiSdf,
            hullS: rk4::Vec3 { x: c.hullS.x, y: c.hullS.y, z: c.hullS.z },
            hullXB: rk4::Vec3 { x: c.hullXB.x, y: c.hullXB.y, z: c.hullXB.z },
            hullNB: rk4::Vec3 { x: c.hullNB.x, y: c.hullNB.y, z: c.hullNB.z },
        })
        .collect()
}

fn cutcell_hw_to_cpl(src: &[hw::HwCutCellData_lay_F32]) -> Vec<cpl::HwCutCellData_lay_F32> {
    src.iter()
        .map(|c| cpl::HwCutCellData_lay_F32 {
            cx: cpl::Complex { re: c.cx.re, im: c.cx.im },
            cy: cpl::Complex { re: c.cy.re, im: c.cy.im },
            cz: cpl::Complex { re: c.cz.re, im: c.cz.im },
            cXs: c.cXs,
            cYs: c.cYs,
            dex: c.dex,
            act: c.act,
            phiSdf: c.phiSdf,
            hullS: cpl::Vec3 { x: c.hullS.x, y: c.hullS.y, z: c.hullS.z },
            hullXB: cpl::Vec3 { x: c.hullXB.x, y: c.hullXB.y, z: c.hullXB.z },
            hullNB: cpl::Vec3 { x: c.hullNB.x, y: c.hullNB.y, z: c.hullNB.z },
        })
        .collect()
}

fn cutcell_hw_to_surf(src: &[hw::HwCutCellData_lay_F32]) -> Vec<surf::HwCutCellData_lay_F32> {
    src.iter()
        .map(|c| surf::HwCutCellData_lay_F32 {
            cx: surf::Complex { re: c.cx.re, im: c.cx.im },
            cy: surf::Complex { re: c.cy.re, im: c.cy.im },
            cz: surf::Complex { re: c.cz.re, im: c.cz.im },
            cXs: c.cXs,
            cYs: c.cYs,
            dex: c.dex,
            act: c.act,
            phiSdf: c.phiSdf,
            hullS: surf::Vec3 { x: c.hullS.x, y: c.hullS.y, z: c.hullS.z },
            hullXB: surf::Vec3 { x: c.hullXB.x, y: c.hullXB.y, z: c.hullXB.z },
            hullNB: surf::Vec3 { x: c.hullNB.x, y: c.hullNB.y, z: c.hullNB.z },
        })
        .collect()
}

fn cutcell_hw_to_vlm(src: &[hw::HwCutCellData_lay_F32]) -> Vec<vlm::HwCutCellData_lay_F32> {
    src.iter()
        .map(|c| vlm::HwCutCellData_lay_F32 {
            cx: vlm::Complex { re: c.cx.re, im: c.cx.im },
            cy: vlm::Complex { re: c.cy.re, im: c.cy.im },
            cz: vlm::Complex { re: c.cz.re, im: c.cz.im },
            cXs: c.cXs,
            cYs: c.cYs,
            dex: c.dex,
            act: c.act,
            phiSdf: c.phiSdf,
            hullS: vlm::Vec3 { x: c.hullS.x, y: c.hullS.y, z: c.hullS.z },
            hullXB: vlm::Vec3 { x: c.hullXB.x, y: c.hullXB.y, z: c.hullXB.z },
            hullNB: vlm::Vec3 { x: c.hullNB.x, y: c.hullNB.y, z: c.hullNB.z },
        })
        .collect()
}
