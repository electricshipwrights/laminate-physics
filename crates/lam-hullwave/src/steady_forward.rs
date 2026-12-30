//! Forward GPU/CPU 3D nonlinear steady potential-flow hull solver using 5-level Geometric Multigrid
//! (`lam_hullwave/hullwave.lay`), Zakharov free-surface residuals & exact Kelvin DtN preconditioning
//! (`hullwave_rk4.lay`, `hullwave_steady.lay`), and optional M6 waterline-clipped degree-3 harmonic
//! WLS surface quadrature + Doctors (2003) wet-to-dry transom ventilation (`hullwave_surface.lay`).
//!
//! Runs natively on Apple Silicon Metal (`f32`) or C99 CPU (`f32`) via `lam_rt::Runtime`, using the
//! outer/inner active-set preconditioned Anderson algorithm from `scripts/validate_hullwave_surface.py`.

use std::collections::BTreeMap;

use lam_artifacts::{MeshArtifact, SdfBrickArtifact, TableArtifact};
use lam_rt::{Buffer, FaultBits, LamError, Runtime};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::grid::{
    HullBrickMetrics, KelvinTables, TankGridSpec, build_hstencil, invert_dense,
};
use crate::hullwave_gen as hw;
use crate::hullwave_rk4_gen as rk4;
use crate::hullwave_steady_gen as st;
use crate::hullwave_surface_gen as surf;
use crate::wave_drag::{
    HullPoseSpec, SteadyWaveConfig, SteadyWaveField, SteadyWaveResult, WavePolarSummary,
    ittc57_friction_drag,
};

/// Stern-transom ventilation boundary condition mode (Doctors 2003 / Robards & Doctors 2003).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum TransomMode {
    /// Automatic Doctors (2003) smoothstep ventilation `gamma_dry(Fr_T)` from wetted transom depth.
    #[default]
    Auto,
    /// Force fully wetted transom (`dry_frac = 0.0`, `sep_frac = 0.0`).
    Wet,
    /// Force fully dry/ventilated transom (`dry_frac = 1.0`, `sep_frac = 1.0`).
    Dry,
}

impl std::str::FromStr for TransomMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "wet" => Ok(Self::Wet),
            "dry" => Ok(Self::Dry),
            other => Err(format!(
                "invalid transom mode `{other}` (expected `auto`, `wet`, or `dry`)"
            )),
        }
    }
}

/// Configuration for the forward Metal/CPU 5-level GMG + M6 WLS steady HullWave solver.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct ForwardSteadyConfig {
    /// Shared steady wave resistance & 2-DOF settings (`speed`, `free_2dof`, `mass_kg`, `pose`, etc.).
    #[serde(flatten)]
    pub steady: SteadyWaveConfig,
    /// Stern-transom ventilation mode (`auto`, `wet`, or `dry`).
    #[serde(default)]
    pub transom_mode: TransomMode,
    /// Inner 5-level GMG-PCG relative tolerance (clamped to `>= 2e-6` in `f32`).
    #[serde(default = "default_gmg_rtol")]
    pub rtol: f64,
    /// Inner 5-level GMG-PCG maximum iterations per solve (tripled on cross-term fallback).
    #[serde(default = "default_gmg_max_it")]
    pub max_pcg_it: i32,
    /// Enable 15-point sigma-grid cross terms (falls back to 7-point on ill-conditioned steps).
    #[serde(default = "default_true")]
    pub use_cross: bool,
    /// Degree-3 harmonic WLS stencil radius factor (in local grid spacing units).
    #[serde(default = "default_radius_factor")]
    pub radius_factor: f64,
    /// Outer active-set waterplane-mask update passes.
    #[serde(default = "default_max_outer")]
    pub max_outer: usize,
    /// Maximum inner Anderson iterations per active-set pass.
    #[serde(default = "default_max_inner")]
    pub max_inner: usize,
    /// Anderson acceleration history depth.
    #[serde(default = "default_anderson_depth")]
    pub anderson_depth: usize,
    /// Initial Anderson relaxation mixing factor `beta`.
    #[serde(default = "default_mixing")]
    pub mixing: f64,
    /// Absolute free-surface + attitude RMS convergence threshold [m].
    #[serde(default = "default_abs_tol")]
    pub tol: f64,
    /// Relative RMS convergence threshold (`rms <= rel_tol * rms0`).
    #[serde(default = "default_rel_tol")]
    pub rel_tol: f64,
    /// Use M6 waterline-clipped harmonic WLS surface forces when a `MeshArtifact` is provided.
    #[serde(default = "default_true")]
    pub use_surface_forces: bool,
    /// Optional ITTC-78 viscous form factor `1 + k` applied to ITTC-57 friction drag (default `1.0`).
    #[serde(default = "default_form_factor")]
    pub form_factor_1pk: f64,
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
fn default_max_outer() -> usize {
    3
}
fn default_max_inner() -> usize {
    25
}
fn default_anderson_depth() -> usize {
    8
}
fn default_mixing() -> f64 {
    0.75
}
fn default_abs_tol() -> f64 {
    2.0e-5
}
fn default_rel_tol() -> f64 {
    3.0e-3
}
fn default_form_factor() -> f64 {
    1.0
}

impl Default for ForwardSteadyConfig {
    fn default() -> Self {
        Self {
            steady: SteadyWaveConfig::default(),
            transom_mode: TransomMode::Auto,
            rtol: default_gmg_rtol(),
            max_pcg_it: default_gmg_max_it(),
            use_cross: true,
            radius_factor: default_radius_factor(),
            max_outer: default_max_outer(),
            max_inner: default_max_inner(),
            anderson_depth: default_anderson_depth(),
            mixing: default_mixing(),
            tol: default_abs_tol(),
            rel_tol: default_rel_tol(),
            use_surface_forces: true,
            form_factor_1pk: default_form_factor(),
        }
    }
}

/// Multi-speed polar configuration for [`HullwaveForwardSolver`].
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct ForwardPolarConfig {
    pub speeds: Vec<f64>,
    #[serde(flatten)]
    pub base: ForwardSteadyConfig,
}

/// Convergence, WLS surface quadrature, and transom ventilation diagnostics from a forward steady solve.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct ForwardSteadyDiagnostics {
    pub solver: String,
    pub converged: bool,
    pub total_iters: usize,
    pub outer_passes: usize,
    pub rms0_m: f64,
    pub rms_m: f64,
    pub live_rms_m: f64,
    pub wp_flips: usize,
    pub used_surface_wls: bool,
    pub n_wet_tris: usize,
    pub n_wls_ok: usize,
    pub has_transom: bool,
    pub transom_dry_frac: f64,
    pub transom_sep_frac: f64,
    pub transom_depth_m: f64,
    pub surface_volume_m3: Option<f64>,
    pub surface_wetted_area_m2: Option<f64>,
    pub cutcell_wave_drag_n: f64,
    pub surface_wave_drag_n: Option<f64>,
    pub pcg_fallbacks: usize,
}

/// Complete output of a forward steady HullWave solve: canonical [`SteadyWaveResult`] + diagnostics.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct ForwardSteadyReport {
    #[serde(flatten)]
    pub result: SteadyWaveResult,
    pub diagnostics: ForwardSteadyDiagnostics,
}

/// Doctors (2003) / Robards & Doctors (2003) smoothstep transom ventilation fraction `gamma_dry(Fr_T) in [0, 1]`.
pub fn transom_dry_frac_doctors(u: f64, transom_depth: f64, grav: f64) -> f64 {
    const FR_WET: f64 = 1.5;
    const FR_DRY: f64 = 2.5;
    if u.abs() <= 1.0e-6 {
        return 0.0;
    }
    if transom_depth <= 1.0e-6 {
        return 1.0;
    }
    let fr_t = u.abs() / (grav * transom_depth).sqrt();
    let t = ((fr_t - FR_WET) / (FR_DRY - FR_WET)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Converts a closed outward-CCW [`MeshArtifact`] into packed body-frame [`surf::HwSurfTri_lay_F32`]
/// triangles with automatic deck (`flags & 1`) and stern-transom (`flags & 2`) tagging.
///
/// When `yaw180` is `false`, HullWave's native `+x = bow` frame is assumed (transom at `x_min` with
/// `n_x < -0.85`). When `yaw180` is `true`, canonical `-x = bow` bricks/meshes are assumed (transom
/// at `x_max` with `n_x > +0.85`, which rotates to `-x` under `q_yaw180`).
pub fn pack_surf_tris_from_mesh(mesh: &MeshArtifact, yaw180: bool) -> Vec<surf::HwSurfTri_lay_F32> {
    if mesh.tris.is_empty() {
        return Vec::new();
    }
    let mut x_lo = f64::INFINITY;
    let mut x_hi = f64::NEG_INFINITY;
    let mut z_lo = f64::INFINITY;
    let mut z_hi = f64::NEG_INFINITY;
    for t in &mesh.tris {
        for v in 0..3 {
            let vx = t[3 * v] as f64;
            let vz = t[3 * v + 2] as f64;
            x_lo = x_lo.min(vx);
            x_hi = x_hi.max(vx);
            z_lo = z_lo.min(vz);
            z_hi = z_hi.max(vz);
        }
    }
    let l_all = (x_hi - x_lo).max(1.0e-3);
    let h_all = (z_hi - z_lo).max(1.0e-3);
    // Match `make_offset_hull_tris` (0.08*L and |n_x| > 0.50 -> 60 deg) so raked transoms
    // (e.g. DTMB 5415) receive `flags & 2`, and curved-sheer decks above mid-depth receive `flags & 1`.
    let x_tol = 0.08 * l_all;
    let z_deck_min = if z_lo < 0.0 && z_hi > 0.0 {
        0.0
    } else {
        z_lo + 0.5 * h_all
    };
    let aft_sign = if yaw180 { 1.0 } else { -1.0 };

    let mut out = Vec::with_capacity(mesh.tris.len());
    for t in &mesh.tris {
        let v0 = [t[0] as f64, t[1] as f64, t[2] as f64];
        let v1 = [t[3] as f64, t[4] as f64, t[5] as f64];
        let v2 = [t[6] as f64, t[7] as f64, t[8] as f64];
        let ax = v1[0] - v0[0];
        let ay = v1[1] - v0[1];
        let az = v1[2] - v0[2];
        let bx = v2[0] - v0[0];
        let by = v2[1] - v0[1];
        let bz = v2[2] - v0[2];
        let cx = ay * bz - az * by;
        let cy = az * bx - ax * bz;
        let cz = ax * by - ay * bx;
        let norm = (cx * cx + cy * cy + cz * cz).sqrt();
        if norm < 1.0e-14 {
            continue;
        }
        let nx = cx / norm;
        let ny = cy / norm;
        let nz = cz / norm;

        let xc = (v0[0] + v1[0] + v2[0]) / 3.0;
        let zc = (v0[2] + v1[2] + v2[2]) / 3.0;
        let mut flags = 0i32;
        if nz > 0.85 && zc >= z_deck_min {
            flags |= 1; // deck
        }
        let near_aft = if yaw180 {
            xc >= x_hi - x_tol
        } else {
            xc <= x_lo + x_tol
        };
        if nx * aft_sign > 0.50 && near_aft {
            flags |= 2; // transom
        }
        out.push(surf::HwSurfTri_lay_F32 {
            v0: surf::Vec3 {
                x: v0[0] as f32,
                y: v0[1] as f32,
                z: v0[2] as f32,
            },
            v1: surf::Vec3 {
                x: v1[0] as f32,
                y: v1[1] as f32,
                z: v1[2] as f32,
            },
            v2: surf::Vec3 {
                x: v2[0] as f32,
                y: v2[1] as f32,
                z: v2[2] as f32,
            },
            nBody: surf::Vec3 {
                x: nx as f32,
                y: ny as f32,
                z: nz as f32,
            },
            flags,
        });
    }
    out
}

/// Mirrors and shifts a single-demihull body-frame triangle list (`y = 0` centerplane) to
/// `y = +-demihull_offset` for catamaran M6 WLS surface quadrature.
pub fn make_catamaran_surf_tris(
    tris_demi: &[surf::HwSurfTri_lay_F32],
    demihull_offset: f64,
) -> Vec<surf::HwSurfTri_lay_F32> {
    let off = demihull_offset.abs() as f32;
    let mut out = Vec::with_capacity(tris_demi.len() * 2);
    for t in tris_demi {
        let mut stbd = *t;
        stbd.v0.y += off;
        stbd.v1.y += off;
        stbd.v2.y += off;
        out.push(stbd);
    }
    for t in tris_demi {
        let mut port = *t;
        let v1_orig = port.v1;
        let v2_orig = port.v2;
        port.v0.y = -(port.v0.y + off);
        port.v1 = surf::Vec3 {
            x: v2_orig.x,
            y: -(v2_orig.y + off),
            z: v2_orig.z,
        };
        port.v2 = surf::Vec3 {
            x: v1_orig.x,
            y: -(v1_orig.y + off),
            z: v1_orig.z,
        };
        port.nBody.y = -port.nBody.y;
        out.push(port);
    }
    out
}

/// Forward GPU/CPU 5-level GMG + M6 clipped-surface WLS steady HullWave solver bundle.
pub struct HullwaveForwardSolver {
    hw_k: hw::HullwaveKernels,
    rk4_k: rk4::HullwaveRk4Kernels,
    st_k: st::HullwaveSteadyKernels,
    surf_k: surf::HullwaveSurfaceKernels,
}

impl HullwaveForwardSolver {
    pub fn new(rt: &Runtime) -> Result<Self, String> {
        let hw_k = hw::HullwaveKernels::new(rt).map_err(|e| e.to_string())?;
        let rk4_k = rk4::HullwaveRk4Kernels::new(rt).map_err(|e| e.to_string())?;
        let st_k = st::HullwaveSteadyKernels::new(rt).map_err(|e| e.to_string())?;
        let surf_k = surf::HullwaveSurfaceKernels::new(rt).map_err(|e| e.to_string())?;
        Ok(Self {
            hw_k,
            rk4_k,
            st_k,
            surf_k,
        })
    }

    pub fn runtime(&self) -> &Runtime {
        self.hw_k.runtime()
    }

    /// Evaluates calm-water buoyancy `Fz(U = 0)` [N] (and optional M6 surface wetted area [m^2]).
    pub fn calm_water_buoyancy(
        &self,
        tank: &TankGridSpec,
        brick: &SdfBrickArtifact,
        mesh: Option<&MeshArtifact>,
        rho: f64,
        grav: f64,
        pose: HullPoseSpec,
    ) -> Result<(f64, Option<f64>), String> {
        let cfg = ForwardSteadyConfig {
            steady: SteadyWaveConfig {
                speed: 0.0,
                rho,
                grav,
                pose,
                ..SteadyWaveConfig::default()
            },
            ..ForwardSteadyConfig::default()
        };
        validate_forward_cfg(&cfg, brick)?;
        let mut ws = ForwardSteadyWorkspace::new(self, tank, brick, mesh, &cfg, 0.0)?;
        let nf = ws.nf;
        let z0 = vec![0.0f64; nf];
        let eval = ws.eval_and_precond(&z0, &z0, 0.0, 0.0, true, false, false)?;
        let sw = if ws.nt > 0 {
            Some(ws.last_hyd.wettedArea as f64)
        } else {
            None
        };
        Ok((eval.force[2], sw))
    }

    /// Solves nonlinear 0-DOF or 2-DOF steady wave resistance using 5-level GMG + outer/inner
    /// active-set Anderson + optional M6 clipped-surface WLS & dry-transom BC, returning both
    /// report diagnostics and the converged 3D [`SteadyWaveField`].
    pub fn eval_steady_with_fields(
        &self,
        tank: &TankGridSpec,
        brick: &SdfBrickArtifact,
        mesh: Option<&MeshArtifact>,
        cfg: &ForwardSteadyConfig,
    ) -> Result<(ForwardSteadyReport, SteadyWaveField), String> {
        tank.validate()?;
        validate_forward_cfg(cfg, brick)?;

        let hm = HullBrickMetrics::from_brick(brick);
        let cat_mult = if cfg.steady.pose.demihull_offset > 1.0e-9 {
            2.0
        } else {
            1.0
        };
        let l_wl = cfg.steady.waterline_length_m.unwrap_or(hm.length).max(1.0e-3);
        let a_wp = cfg
            .steady
            .a_wp
            .unwrap_or(hm.a_wp * cat_mult)
            .max(1.0e-4);
        let i_l = cfg
            .steady
            .i_l
            .unwrap_or(hm.i_l * cat_mult)
            .max(1.0e-6);

        let mut ws = ForwardSteadyWorkspace::new(self, tank, brick, mesh, cfg, cfg.steady.speed)?;
        let nf = ws.nf;
        let u_spd = cfg.steady.speed;
        let grav = cfg.steady.grav;
        let rho = cfg.steady.rho;
        let rho_g = rho * grav;
        let free_2dof = cfg.steady.free_2dof;
        let nb = if free_2dof { 2 } else { 0 };
        let l_th = if free_2dof { (i_l / a_wp).sqrt() } else { 1.0 };

        // Initial flat-water probe to obtain calm-water hydrostatic buoyancy (U = 0) & transom depth
        let z_0 = vec![0.0f64; nf];
        let probe0 = ws.eval_and_precond(&z_0, &z_0, 0.0, 0.0, true, false, false)?;
        let mass_kg = match cfg.steady.mass_kg {
            Some(m) => {
                if !m.is_finite() || m <= 0.0 {
                    return Err(format!("mass_kg must be positive and finite, got {m}"));
                }
                m
            }
            None => {
                // Always resolve rest displacement from pure hydrostatic buoyancy (`Fz_hydro`, U = 0),
                // never from the speed-U double-body total force (which includes Bernoulli squat suction).
                let fz0 = if ws.use_surface_forces && ws.nt > 0 {
                    ws.last_hyd.force.z as f64
                } else {
                    ws.last_cut_fz_hydro
                };
                if fz0 <= 1.0e-9 {
                    return Err(format!(
                        "auto-resolved calm-water buoyancy Fz={fz0:.3} N is non-positive; verify hull waterline or pass mass_kg"
                    ));
                }
                fz0 / grav
            }
        };

        let t_tr0 = ws.last_hyd.transomDepth as f64;
        let (mut dry_frac, sep_frac) = if ws.has_transom {
            match cfg.transom_mode {
                TransomMode::Dry => (1.0, 1.0),
                TransomMode::Wet => (0.0, 0.0),
                TransomMode::Auto => (transom_dry_frac_doctors(u_spd, t_tr0, grav), 1.0),
            }
        } else {
            (0.0, 0.0)
        };
        ws.set_transom_bc(dry_frac, sep_frac);

        // Zero-speed shortcut: no wave field solve needed
        if u_spd.abs() <= 1.0e-9 && !free_2dof {
            let rx = -probe0.force[0];
            let fz = probe0.force[2];
            let my = probe0.moment[1];
            let (eta_out, phi_s_out, phi_3d_out) = ws.extract_fields();
            let res = SteadyWaveResult {
                backend: self.runtime().backend().to_string(),
                speed_mps: u_spd,
                froude_number: 0.0,
                wave_drag_n: rx,
                friction_drag_n: 0.0,
                total_drag_n: rx,
                eff_power_w: 0.0,
                fz_n: fz,
                my_nm: my,
                sinkage_m: 0.0,
                trim_rad: cfg.steady.pose.trim_rad,
                trim_deg: cfg.steady.pose.trim_rad.to_degrees(),
                mass_kg,
            };
            let diag = ws.build_diagnostics(
                true, 0, 0, 0.0, 0.0, 0.0, 0, dry_frac, sep_frac,
            );
            let field = SteadyWaveField {
                x: tank.x.clone(),
                y: tank.y.clone(),
                sig: tank.sig.clone(),
                h_depth: tank.h_depth,
                eta: eta_out,
                phi_s: phi_s_out,
                phi_3d: phi_3d_out,
                speed_mps: u_spd,
                sinkage_m: 0.0,
                trim_rad: cfg.steady.pose.trim_rad,
                yaw180: cfg.steady.pose.yaw180,
            };
            return Ok((
                ForwardSteadyReport {
                    result: res,
                    diagnostics: diag,
                },
                field,
            ));
        }

        let mut weights = Vec::with_capacity(2 * nf + nb);
        weights.extend_from_slice(&ws.s_w_f64);
        weights.extend_from_slice(&ws.s_w_f64);
        if free_2dof {
            let bw = a_wp.sqrt();
            weights.push(bw);
            weights.push(bw);
        }

        let n_u = 2 * nf + nb;
        let mut u = vec![0.0f64; n_u];
        let mut c_inv = [[1.0f64, 0.0], [0.0, 1.0]];

        let dz_top = tank.h_depth * (tank.sig[tank.sig.len() - 1] - tank.sig[tank.sig.len() - 2]);
        let eta_warm_cap = (0.25 * tank.h_depth).min(2.5 * dz_top);
        let eta_max_cap = 0.40 * tank.h_depth;
        let deta_cap = (0.85 * dz_top).max(0.08 * tank.h_depth);
        let dphi_cap = 0.45 * tank.h_depth;
        let phi_max_cap = 1.60 * tank.h_depth;
        let dz_cap = (0.6 * dz_top).max(0.015);
        let dth_cap = 1.0f64.to_radians() * l_th;

        let eval_u = |ws: &mut ForwardSteadyWorkspace,
                      u_vec: &[f64],
                      c_inv_mat: &[[f64; 2]; 2],
                      freeze_mask: bool,
                      lock_att: bool|
         -> Result<(Vec<f64>, Vec<f64>, EvalOutputs), String> {
            let eta = &u_vec[..nf];
            let phi_s: Vec<f64> = u_vec[nf..2 * nf].iter().map(|&v| v * u_spd).collect();
            let z_off = if free_2dof && !lock_att {
                u_vec[2 * nf]
            } else {
                0.0
            };
            let pitch = if free_2dof && !lock_att {
                u_vec[2 * nf + 1] / l_th
            } else {
                0.0
            };
            let ev = ws.eval_and_precond(eta, &phi_s, z_off, pitch, true, true, freeze_mask)?;
            let mut r = Vec::with_capacity(n_u);
            let mut f = Vec::with_capacity(n_u);
            r.extend_from_slice(&ev.r_eta);
            r.extend_from_slice(&ev.r_phi);
            f.extend(ev.d_eta.iter().map(|&v| -v));
            f.extend(ev.d_phi.iter().map(|&v| -v));
            if free_2dof {
                if lock_att {
                    r.push(0.0);
                    r.push(0.0);
                    f.push(0.0);
                    f.push(0.0);
                } else {
                    let rb0 = (ev.force[2] - mass_kg * grav) / (rho_g * a_wp.sqrt());
                    let rb1 = ev.moment[1] / (rho_g * i_l.sqrt());
                    let db0 = c_inv_mat[0][0] * rb0 + c_inv_mat[0][1] * rb1;
                    let db1 = c_inv_mat[1][0] * rb0 + c_inv_mat[1][1] * rb1;
                    r.push(rb0);
                    r.push(rb1);
                    f.push(-db0);
                    f.push(-db1);
                }
            }
            Ok((r, f, ev))
        };

        // 6-step fixed-attitude wave warm-up before unlocking heave & pitch, then speed-U 2x2 C_inv
        if free_2dof {
            let (_, mut f_w, _) = eval_u(&mut ws, &u, &c_inv, false, true)?;
            for _ in 0..6 {
                let max_de_w = f_w[..nf]
                    .iter()
                    .map(|v| (0.35 * v).abs())
                    .fold(0.0f64, f64::max);
                let max_dp_w = f_w[nf..2 * nf]
                    .iter()
                    .map(|v| (0.35 * v).abs())
                    .fold(0.0f64, f64::max);
                let sc_w = 1.0f64
                    .min((0.45 * dz_top) / max_de_w.max(1.0e-30))
                    .min((0.20 * tank.h_depth) / max_dp_w.max(1.0e-30));
                for i in 0..nf {
                    u[i] = (u[i] + 0.35 * sc_w * f_w[i]).clamp(-eta_warm_cap, eta_warm_cap);
                    u[nf + i] =
                        (u[nf + i] + 0.35 * sc_w * f_w[nf + i]).clamp(-phi_max_cap, phi_max_cap);
                }
                let (_, f_next, _) = eval_u(&mut ws, &u, &c_inv, true, true)?;
                f_w = f_next;
            }
            let phi_s_ref: Vec<f64> = u[nf..2 * nf].iter().map(|&v| v * u_spd).collect();
            c_inv = compute_attitude_c_inv(
                &mut ws,
                &u[..nf],
                &phi_s_ref,
                0.0,
                0.0,
                dz_top,
                rho_g,
                a_wp,
                i_l,
                l_th,
                true,
            )?;
        }

        let area_sqrt = ws.area.sqrt();
        let mut rms0: Option<f64> = None;
        let mut live_rms = f64::INFINITY;
        let mut total_iters = 0usize;
        let mut last_flips = 0usize;
        let mut last_outer = 0usize;
        let mut best_conv: Option<(usize, f64, Vec<f64>)> = None;
        let mut best_any: (f64, Vec<f64>, usize) = (f64::INFINITY, u.clone(), 0);

        let max_outer = cfg.max_outer.max(1);
        let max_inner = cfg.max_inner.max(1);
        let depth = cfg.anderson_depth.max(1);

        for outer in 0..max_outer {
            last_outer = outer;
            let (mut r, mut f, _) = eval_u(&mut ws, &u, &c_inv, false, false)?;
            last_flips = ws.last_wp_flips;
            if ws.has_transom && cfg.transom_mode == TransomMode::Auto {
                let new_dry =
                    transom_dry_frac_doctors(u_spd, ws.last_hyd.transomDepth as f64, grav);
                if (new_dry - dry_frac).abs() > 1.0e-4 {
                    dry_frac = new_dry;
                    ws.set_transom_bc(dry_frac, sep_frac);
                    let (r2, f2, _) = eval_u(&mut ws, &u, &c_inv, true, false)?;
                    r = r2;
                    f = f2;
                }
            }
            let rms_outer = l2_norm(&r) / area_sqrt;
            if !rms_outer.is_finite() {
                return Err(format!(
                    "non-finite outer steady residual at pass {outer} (rms={rms_outer})"
                ));
            }
            live_rms = rms_outer;
            let rms0_val = *rms0.get_or_insert(rms_outer);
            if rms_outer < best_any.0 {
                best_any = (rms_outer, u.clone(), outer);
            }
            if outer > 0
                && last_flips == 0
                && (rms_outer <= cfg.tol || rms_outer <= cfg.rel_tol * rms0_val)
            {
                best_conv = Some((outer, rms_outer, u.clone()));
                break;
            }
            // Refresh attitude Jacobian C_inv after live waterplane mask & transom dry_frac
            // update (and after convergence check), then re-precondition the 2-DOF update f.
            if free_2dof && outer > 0 {
                let phi_s_cur: Vec<f64> = u[nf..2 * nf].iter().map(|&v| v * u_spd).collect();
                let z_cur = u[2 * nf];
                let th_cur = u[2 * nf + 1] / l_th;
                c_inv = compute_attitude_c_inv(
                    &mut ws,
                    &u[..nf],
                    &phi_s_cur,
                    z_cur,
                    th_cur,
                    dz_top,
                    rho_g,
                    a_wp,
                    i_l,
                    l_th,
                    true,
                )?;
                let rb0 = r[2 * nf];
                let rb1 = r[2 * nf + 1];
                f[2 * nf] = -(c_inv[0][0] * rb0 + c_inv[0][1] * rb1);
                f[2 * nf + 1] = -(c_inv[1][0] * rb0 + c_inv[1][1] * rb1);
            }

            // Inner Anderson with frozen waterplane active set
            let mut best = (rms_outer, u.clone());
            let mut x_hist: Vec<Vec<f64>> = Vec::with_capacity(depth + 1);
            let mut f_hist: Vec<Vec<f64>> = Vec::with_capacity(depth + 1);
            let mut xprev = u.clone();
            let mut fprev = f.clone();
            let mut beta = cfg.mixing;
            let mut fresh = true;

            for _k in 1..=max_inner {
                total_iters += 1;
                let mut unew = vec![0.0f64; n_u];
                if fresh {
                    for i in 0..n_u {
                        unew[i] = u[i] + beta * f[i];
                    }
                    fresh = false;
                } else {
                    x_hist.push((0..n_u).map(|i| u[i] - xprev[i]).collect());
                    f_hist.push((0..n_u).map(|i| f[i] - fprev[i]).collect());
                    if x_hist.len() > depth {
                        x_hist.remove(0);
                        f_hist.remove(0);
                    }
                    match anderson_step(&u, &f, &x_hist, &f_hist, &weights, beta) {
                        Some(cand) => unew = cand,
                        None => {
                            for i in 0..n_u {
                                unew[i] = u[i] + beta * f[i];
                            }
                            x_hist.clear();
                            f_hist.clear();
                            fresh = true;
                        }
                    }
                }

                // Step-size caps & domain safety box
                let mut max_de = 0.0f64;
                let mut max_dp = 0.0f64;
                for i in 0..nf {
                    max_de = max_de.max((unew[i] - u[i]).abs());
                    max_dp = max_dp.max((unew[nf + i] - u[nf + i]).abs());
                }
                let mut sc_step = 1.0f64
                    .min(deta_cap / max_de.max(1.0e-30))
                    .min(dphi_cap / max_dp.max(1.0e-30));
                if free_2dof {
                    sc_step = sc_step
                        .min(dz_cap / (unew[2 * nf] - u[2 * nf]).abs().max(1.0e-30))
                        .min(dth_cap / (unew[2 * nf + 1] - u[2 * nf + 1]).abs().max(1.0e-30));
                }
                if sc_step < 1.0 {
                    for i in 0..n_u {
                        unew[i] = u[i] + sc_step * (unew[i] - u[i]);
                    }
                }

                let mut clipped = false;
                for i in 0..nf {
                    if unew[i].abs() > eta_max_cap {
                        unew[i] = unew[i].clamp(-eta_max_cap, eta_max_cap);
                        clipped = true;
                    }
                    if unew[nf + i].abs() > phi_max_cap {
                        unew[nf + i] = unew[nf + i].clamp(-phi_max_cap, phi_max_cap);
                        clipped = true;
                    }
                }
                if free_2dof {
                    let z_box = (4.0 * dz_top).max(0.06);
                    let th_box = 4.5f64.to_radians() * l_th;
                    if unew[2 * nf].abs() > z_box {
                        unew[2 * nf] = unew[2 * nf].clamp(-z_box, z_box);
                        clipped = true;
                    }
                    if unew[2 * nf + 1].abs() > th_box {
                        unew[2 * nf + 1] = unew[2 * nf + 1].clamp(-th_box, th_box);
                        clipped = true;
                    }
                }
                if clipped {
                    x_hist.clear();
                    f_hist.clear();
                    fresh = true;
                }

                xprev = u;
                fprev = f;
                u = unew;

                let eval_res = eval_u(&mut ws, &u, &c_inv, true, false);
                let (r_next, f_next) = match eval_res {
                    Ok((rn, fn_, _)) => (rn, fn_),
                    Err(_) => {
                        u = best.1.clone();
                        beta = (beta * 0.5).max(0.15);
                        x_hist.clear();
                        f_hist.clear();
                        ws.reset_warm();
                        let (rb, fb, _) = eval_u(&mut ws, &u, &c_inv, true, false)?;
                        f = fb;
                        fresh = true;
                        let _ = rb;
                        continue;
                    }
                };
                f = f_next;
                let rms = l2_norm(&r_next) / area_sqrt;
                if rms.is_finite() && rms < best.0 {
                    best = (rms, u.clone());
                }
                if !rms.is_finite() || rms > 8.0 * best.0 {
                    u = best.1.clone();
                    beta = (beta * 0.5).max(0.15);
                    x_hist.clear();
                    f_hist.clear();
                    ws.reset_warm();
                    let (_, fb, _) = eval_u(&mut ws, &u, &c_inv, true, false)?;
                    f = fb;
                    fresh = true;
                    continue;
                }
                if rms <= cfg.tol || rms <= cfg.rel_tol * rms0_val {
                    break;
                }
            }

            if best.0 <= cfg.tol || best.0 <= cfg.rel_tol * rms0_val {
                best_conv = Some((outer, best.0, best.1.clone()));
            }
            if best.0 < best_any.0 {
                best_any = (best.0, best.1.clone(), outer);
            }
            u = best.1;
        }

        let rms0_val = rms0.unwrap_or(0.0);
        let (u_b_outer, rms_b, u_b) = match best_conv {
            Some((o, r, v)) => (o, r, v),
            None => (best_any.2, best_any.0, best_any.1),
        };

        let z_out = if free_2dof { u_b[2 * nf] } else { 0.0 };
        let th_delta = if free_2dof { u_b[2 * nf + 1] / l_th } else { 0.0 };
        let use_frozen_final = u_b_outer == last_outer;
        let phi_s_b: Vec<f64> = u_b[nf..2 * nf].iter().map(|&v| v * u_spd).collect();
        let mut final_eval = ws.eval_and_precond(
            &u_b[..nf],
            &phi_s_b,
            z_out,
            th_delta,
            true,
            false,
            use_frozen_final,
        )?;
        if ws.has_transom && cfg.transom_mode == TransomMode::Auto {
            let new_dry =
                transom_dry_frac_doctors(u_spd, ws.last_hyd.transomDepth as f64, grav);
            if (new_dry - dry_frac).abs() > 1.0e-4 {
                dry_frac = new_dry;
                ws.set_transom_bc(dry_frac, sep_frac);
                final_eval = ws.eval_and_precond(
                    &u_b[..nf],
                    &phi_s_b,
                    z_out,
                    th_delta,
                    true,
                    false,
                    true,
                )?;
            }
        }

        let wave_drag_n = -final_eval.force[0];
        let fz_n = final_eval.force[2];
        let my_nm = final_eval.moment[1];
        let r_fric = match cfg.steady.wetted_area_m2 {
            Some(sw) if sw > 0.0 => {
                cfg.form_factor_1pk
                    * ittc57_friction_drag(u_spd, l_wl, sw, rho, cfg.steady.nu_m2_s)
            }
            _ => 0.0,
        };
        let total_drag_n = wave_drag_n + r_fric;
        let fn_num = u_spd.abs() / (grav * l_wl).sqrt();
        let trim_rad = cfg.steady.pose.trim_rad + th_delta;
        let converged = rms_b <= cfg.tol || rms_b <= cfg.rel_tol * rms0_val;

        let res = SteadyWaveResult {
            backend: self.runtime().backend().to_string(),
            speed_mps: u_spd,
            froude_number: fn_num,
            wave_drag_n,
            friction_drag_n: r_fric,
            total_drag_n,
            eff_power_w: total_drag_n * u_spd.abs(),
            fz_n,
            my_nm,
            sinkage_m: z_out,
            trim_rad,
            trim_deg: trim_rad.to_degrees(),
            mass_kg,
        };
        let diag = ws.build_diagnostics(
            converged,
            total_iters,
            last_outer + 1,
            rms0_val,
            rms_b,
            live_rms,
            last_flips,
            dry_frac,
            sep_frac,
        );
        let (eta_out, phi_s_out, phi_3d_out) = ws.extract_fields();
        let field = SteadyWaveField {
            x: tank.x.clone(),
            y: tank.y.clone(),
            sig: tank.sig.clone(),
            h_depth: tank.h_depth,
            eta: eta_out,
            phi_s: phi_s_out,
            phi_3d: phi_3d_out,
            speed_mps: u_spd,
            sinkage_m: z_out,
            trim_rad,
            yaw180: cfg.steady.pose.yaw180,
        };

        Ok((
            ForwardSteadyReport {
                result: res,
                diagnostics: diag,
            },
            field,
        ))
    }

    /// Convenience wrapper over [`Self::eval_steady_with_fields`] discarding the 3D field.
    pub fn eval_steady(
        &self,
        tank: &TankGridSpec,
        brick: &SdfBrickArtifact,
        mesh: Option<&MeshArtifact>,
        cfg: &ForwardSteadyConfig,
    ) -> Result<ForwardSteadyReport, String> {
        let (rep, _) = self.eval_steady_with_fields(tank, brick, mesh, cfg)?;
        Ok(rep)
    }

    /// Sweeps steady wave resistance (and optional ITTC-57 friction + 2-DOF sinkage/trim) across
    /// multiple speeds, returning the canonical [`WavePolarSummary`] and [`TableArtifact`].
    pub fn sweep_speed_polar(
        &self,
        tank: &TankGridSpec,
        brick: &SdfBrickArtifact,
        mesh: Option<&MeshArtifact>,
        cfg: &ForwardPolarConfig,
    ) -> Result<(WavePolarSummary, TableArtifact), String> {
        if cfg.speeds.is_empty() {
            return Err("ForwardPolarConfig.speeds must contain at least one speed".to_string());
        }
        let mut step_cfg = cfg.base.clone();
        if step_cfg.steady.free_2dof && step_cfg.steady.mass_kg.is_none() {
            let buoy_mesh = if step_cfg.use_surface_forces {
                mesh
            } else {
                None
            };
            let (fz0, _) = self.calm_water_buoyancy(
                tank,
                brick,
                buoy_mesh,
                step_cfg.steady.rho,
                step_cfg.steady.grav,
                step_cfg.steady.pose,
            )?;
            if fz0 <= 1.0e-9 {
                return Err(format!(
                    "auto-resolved calm-water buoyancy Fz={fz0:.3} N is non-positive; verify hull waterline or pass mass_kg"
                ));
            }
            step_cfg.steady.mass_kg = Some(fz0 / step_cfg.steady.grav);
        }

        let mut rows = Vec::with_capacity(cfg.speeds.len());
        let mut peak_rw = 0.0f64;
        let mut max_rt = 0.0f64;
        let mut max_pe = 0.0f64;
        let mut resolved_mass = step_cfg.steady.mass_kg.unwrap_or(0.0);

        for &u in &cfg.speeds {
            step_cfg.steady.speed = u;
            let rep = self.eval_steady(tank, brick, mesh, &step_cfg)?;
            let r = &rep.result;
            resolved_mass = r.mass_kg;
            peak_rw = peak_rw.max(r.wave_drag_n);
            max_rt = max_rt.max(r.total_drag_n);
            max_pe = max_pe.max(r.eff_power_w);
            rows.push(vec![
                r.speed_mps,
                r.froude_number,
                r.wave_drag_n,
                r.friction_drag_n,
                r.total_drag_n,
                r.eff_power_w,
                r.sinkage_m * 1000.0,
                r.trim_deg,
            ]);
        }

        let mut summary_map = BTreeMap::new();
        summary_map.insert("resolved_mass_kg".to_string(), resolved_mass);
        summary_map.insert("peak_wave_drag_n".to_string(), peak_rw);
        summary_map.insert("max_total_drag_n".to_string(), max_rt);
        summary_map.insert("max_eff_power_w".to_string(), max_pe);

        let summary = WavePolarSummary {
            backend: self.runtime().backend().to_string(),
            n_speeds: cfg.speeds.len(),
            resolved_mass_kg: resolved_mass,
            peak_wave_drag_n: peak_rw,
            max_total_drag_n: max_rt,
            max_eff_power_w: max_pe,
        };
        let table = TableArtifact {
            title: "Steady Hull Resistance Polar (Forward GMG/WLS)".to_string(),
            columns: vec![
                "u_mps".to_string(),
                "froude_number".to_string(),
                "r_wave_n".to_string(),
                "r_fric_n".to_string(),
                "r_total_n".to_string(),
                "p_eff_w".to_string(),
                "sinkage_mm".to_string(),
                "trim_deg".to_string(),
            ],
            units: vec![
                "m/s".to_string(),
                "-".to_string(),
                "N".to_string(),
                "N".to_string(),
                "N".to_string(),
                "W".to_string(),
                "mm".to_string(),
                "deg".to_string(),
            ],
            rows,
            summary: summary_map,
        };
        Ok((summary, table))
    }
}

fn validate_forward_cfg(
    cfg: &ForwardSteadyConfig,
    brick: &SdfBrickArtifact,
) -> Result<(), String> {
    if !cfg.steady.speed.is_finite() || cfg.steady.speed < 0.0 {
        return Err(format!(
            "speed must be finite and >= 0, got {}",
            cfg.steady.speed
        ));
    }
    if cfg.steady.free_2dof && cfg.steady.speed <= 1.0e-6 {
        return Err(format!(
            "forward steady free_2dof requires positive forward speed > 1e-6 m/s (got {}); use `lamx hydro eq` for zero-speed hydrostatic 2-DOF equilibrium",
            cfg.steady.speed
        ));
    }
    if cfg.steady.speed > 0.0 && cfg.steady.speed <= 1.0e-6 {
        return Err(format!(
            "non-zero speed must be > 1e-6 m/s (got {})",
            cfg.steady.speed
        ));
    }
    if !cfg.steady.rho.is_finite() || cfg.steady.rho <= 0.0 {
        return Err(format!("rho must be positive, got {}", cfg.steady.rho));
    }
    if !cfg.steady.grav.is_finite() || cfg.steady.grav <= 0.0 {
        return Err(format!("grav must be positive, got {}", cfg.steady.grav));
    }
    if !cfg.steady.nu_m2_s.is_finite() || cfg.steady.nu_m2_s <= 0.0 {
        return Err(format!(
            "nu_m2_s must be positive, got {}",
            cfg.steady.nu_m2_s
        ));
    }
    if !cfg.steady.pose.demihull_offset.is_finite() || cfg.steady.pose.demihull_offset < 0.0 {
        return Err(format!(
            "demihull_offset must be finite and >= 0, got {}",
            cfg.steady.pose.demihull_offset
        ));
    }
    if cfg.steady.pose.demihull_offset > 1.0e-9 && brick.meta.sym_axis != 1 {
        return Err(format!(
            "demihull_offset > 0 requires a y-symmetric half-hull SDFBrick (sym_axis == 1, got {})",
            brick.meta.sym_axis
        ));
    }
    if !cfg.rtol.is_finite() || cfg.rtol <= 0.0 {
        return Err(format!("rtol must be positive, got {}", cfg.rtol));
    }
    if cfg.max_pcg_it <= 0 {
        return Err(format!(
            "max_pcg_it must be positive, got {}",
            cfg.max_pcg_it
        ));
    }
    if !cfg.radius_factor.is_finite() || cfg.radius_factor <= 0.0 {
        return Err(format!(
            "radius_factor must be positive, got {}",
            cfg.radius_factor
        ));
    }
    if !cfg.tol.is_finite() || cfg.tol < 0.0 {
        return Err(format!("tol must be finite and >= 0, got {}", cfg.tol));
    }
    if !cfg.rel_tol.is_finite() || cfg.rel_tol < 0.0 {
        return Err(format!(
            "rel_tol must be finite and >= 0, got {}",
            cfg.rel_tol
        ));
    }
    if !cfg.mixing.is_finite() || cfg.mixing <= 0.0 || cfg.mixing > 1.5 {
        return Err(format!(
            "mixing must be in (0, 1.5], got {}",
            cfg.mixing
        ));
    }
    if !cfg.form_factor_1pk.is_finite() || cfg.form_factor_1pk <= 0.0 {
        return Err(format!(
            "form_factor_1pk must be positive, got {}",
            cfg.form_factor_1pk
        ));
    }
    Ok(())
}

// ============================================================================
// Internal GPU/CPU Workspace (`HwSurfSteadyCtx` Rust port)
// ============================================================================

struct EvalOutputs {
    r_eta: Vec<f64>,
    r_phi: Vec<f64>,
    d_eta: Vec<f64>,
    d_phi: Vec<f64>,
    force: [f64; 3],
    moment: [f64; 3],
}

struct ForwardSteadyWorkspace<'a> {
    solver: &'a HullwaveForwardSolver,
    nx: usize,
    ny: usize,
    nz: usize,
    nf: usize,
    mg_dims: [[usize; 3]; 5],
    nt: usize,
    nt2: usize,
    h_depth: f64,
    grav: f64,
    rho: f64,
    u_frame: f64,
    upwind: f64,
    rtol: f64,
    radius_factor: f64,
    max_pcg_it: i32,
    use_cross: bool,
    use_surface_forces: bool,
    base_pose: HullPoseSpec,
    wsig: [f32; 5],
    s_w_f64: Vec<f64>,
    area: f64,

    // Brick metadata in both `hw` and `rk4` generated struct types
    hw_bdims: hw::SdfTwoLevelDims,
    hw_bgeom: hw::SdfTwoLevelGeom_lay_F32,
    rk4_bdims: rk4::SdfTwoLevelDims,
    rk4_bgeom: rk4::SdfTwoLevelGeom_lay_F32,

    // Static uploaded buffers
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
    beta_t: Buffer<f32>,
    bphi_t: Buffer<f32>,
    bs_w: Buffer<f32>,
    bcs: [Buffer<i32>; 4],
    bzero_n: Buffer<f32>,
    bzero_nf: Buffer<f32>,
    bzero_c: Buffer<st::Complex>,
    ba_mat: Buffer<f32>,
    bk_inv: Buffer<f32>,
    bvy: Buffer<f32>,
    bvy_inv: Buffer<f32>,
    bnu_m: Buffer<f32>,

    // Optional surface quadrature static buffers (`nt > 0`)
    btris: Option<Buffer<surf::HwSurfTri_lay_F32>>,
    bshape_nt2: Option<Buffer<i32>>,
    bshape_r: Option<Buffer<i32>>,
    bshape_a: Option<Buffer<i32>>,

    // Mutable solver state across Anderson evaluations
    phi_warm: Vec<f32>,
    last_eta_filled: Vec<f32>,
    last_phi_s_filled: Vec<f32>,
    last_wp_rk4: Vec<rk4::HwWaterplaneNode_lay_F32>,
    prev_wp_is_surface: Vec<bool>,
    has_wp_mask: bool,
    last_wp_flips: usize,

    // Transom metadata & ventilation state
    has_transom: bool,
    transom_dry_frac: f64,
    transom_sep_frac: f64,
    transom_x_bound: f64,
    transom_z_min: f64,

    // Last diagnostics
    last_cut_force: [f64; 3],
    last_cut_fz_hydro: f64,
    last_surf_force: [f64; 3],
    last_hyd: surf::HwHydrostatics_lay_F32,
    last_n_wet: usize,
    last_n_ok: usize,
    pcg_fallbacks: usize,
}

impl<'a> ForwardSteadyWorkspace<'a> {
    fn new(
        solver: &'a HullwaveForwardSolver,
        tank: &TankGridSpec,
        brick: &SdfBrickArtifact,
        mesh: Option<&MeshArtifact>,
        cfg: &ForwardSteadyConfig,
        u_frame: f64,
    ) -> Result<Self, String> {
        let rt = solver.runtime();
        let (nx, ny, nz) = tank.dims();
        let n = nx * ny * nz;
        let nf = nx * ny;
        let mg_dims = mg_level_dims(nx, ny, nz);

        let kelvin = KelvinTables::build(tank, u_frame, cfg.steady.upwind, cfg.steady.grav)?;
        let (sx_idx_u, sx_d1_d, sx_d4_d) = build_hstencil(&tank.x);
        let (sy_idx_u, sy_d1_d, sy_d4_d) = build_hstencil(&tank.y);

        let flatten_idx = |v: &[[usize; 5]]| -> Vec<i32> {
            let mut out = Vec::with_capacity(v.len() * 5);
            for row in v {
                for &idx in row {
                    out.push(idx as i32);
                }
            }
            out
        };
        let flatten_f32 = |v: &[[f64; 5]]| -> Vec<f32> {
            let mut out = Vec::with_capacity(v.len() * 5);
            for row in v {
                for &val in row {
                    out.push(val as f32);
                }
            }
            out
        };
        let to_f32 = |v: &[f64]| -> Vec<f32> { v.iter().map(|&x| x as f32).collect() };

        let bx = rt.buffer_from_slice(&to_f32(&tank.x)).map_err(|e| e.to_string())?;
        let by = rt.buffer_from_slice(&to_f32(&tank.y)).map_err(|e| e.to_string())?;
        let bsig = rt.buffer_from_slice(&to_f32(&tank.sig)).map_err(|e| e.to_string())?;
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

        let bnu = rt.buffer_from_slice(&to_f32(&kelvin.nu)).map_err(|e| e.to_string())?;
        let beta_t = rt.alloc_zeroed::<f32>(nf).map_err(|e| e.to_string())?;
        let bphi_t = rt.alloc_zeroed::<f32>(nf).map_err(|e| e.to_string())?;
        let bs_w = rt.buffer_from_slice(&to_f32(&kelvin.s_w)).map_err(|e| e.to_string())?;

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
        let bzero_c = rt
            .buffer_from_slice(&vec![st::Complex { re: 0.0, im: 0.0 }; nf])
            .map_err(|e| e.to_string())?;

        let ba_mat = rt.buffer_from_slice(&to_f32(&kelvin.a_mat)).map_err(|e| e.to_string())?;
        let bk_inv = rt.buffer_from_slice(&to_f32(&kelvin.k_inv)).map_err(|e| e.to_string())?;
        let bvy = rt.buffer_from_slice(&to_f32(&kelvin.vy)).map_err(|e| e.to_string())?;
        let bvy_inv = rt.buffer_from_slice(&to_f32(&kelvin.vy_inv)).map_err(|e| e.to_string())?;
        let bnu_m = rt.buffer_from_slice(&to_f32(&kelvin.nu_m)).map_err(|e| e.to_string())?;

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

        // Optional M6 surface triangles + transom geometry detection
        let mut surf_tris = mesh
            .map(|m_art| pack_surf_tris_from_mesh(m_art, cfg.steady.pose.yaw180))
            .unwrap_or_default();
        if !surf_tris.is_empty() && cfg.steady.pose.demihull_offset > 1.0e-9 {
            // Mirror a single centered demihull to `y = +-demihull_offset` (even at tight s/B_demi >= 1.0).
            let y_max = surf_tris
                .iter()
                .flat_map(|t| [t.v0.y.abs(), t.v1.y.abs(), t.v2.y.abs()])
                .fold(0.0f32, f32::max) as f64;
            if y_max <= 1.01 * cfg.steady.pose.demihull_offset {
                surf_tris = make_catamaran_surf_tris(&surf_tris, cfg.steady.pose.demihull_offset);
            }
        }
        let nt = surf_tris.len();
        let nt2 = nt
            .checked_mul(2)
            .ok_or_else(|| format!("surface triangle count overflow: nt={nt}"))?;
        let (btris, bshape_nt2, bshape_r, bshape_a, has_transom, transom_x_bound, transom_z_min) =
            if nt > 0 {
                let mut x_lo_all = f64::INFINITY;
                let mut x_hi_all = f64::NEG_INFINITY;
                let mut tx_extreme = if cfg.steady.pose.yaw180 {
                    f64::NEG_INFINITY
                } else {
                    f64::INFINITY
                };
                let mut tz_min = f64::INFINITY;
                let mut tr_v_area = 0.0f64;
                let aft_sign = if cfg.steady.pose.yaw180 { 1.0 } else { -1.0 };
                let z_shift = cfg.steady.pose.cg[2] - cfg.steady.pose.pivot[2];

                for t in &surf_tris {
                    for v in [t.v0, t.v1, t.v2] {
                        let vx = v.x as f64;
                        x_lo_all = x_lo_all.min(vx);
                        x_hi_all = x_hi_all.max(vx);
                    }
                    if (t.flags & 2) != 0 && (t.nBody.x as f64) * aft_sign > 0.50 {
                        let z_min_t = (t.v0.z as f64).min(t.v1.z as f64).min(t.v2.z as f64)
                            + z_shift;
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
                            for v in [t.v0, t.v1, t.v2] {
                                let vx = v.x as f64;
                                let vz = v.z as f64;
                                if cfg.steady.pose.yaw180 {
                                    tx_extreme = tx_extreme.max(vx);
                                } else {
                                    tx_extreme = tx_extreme.min(vx);
                                }
                                tz_min = tz_min.min(vz);
                            }
                        }
                    }
                }
                let l_all = (x_hi_all - x_lo_all).max(1.0e-3);
                let has_tr = tr_v_area > 2.5e-4 * l_all * l_all;
                let tx_bound = if cfg.steady.pose.yaw180 {
                    tx_extreme - 2.5 * m.spacing[0]
                } else {
                    tx_extreme + 2.5 * m.spacing[0]
                };
                let tz_bound = tz_min - 2.0 * m.spacing[2];
                let r_len = nt2
                    .checked_mul(15)
                    .ok_or_else(|| format!("WLS row buffer overflow for nt2={nt2}"))?;
                let a_len = nt2
                    .checked_mul(240)
                    .ok_or_else(|| format!("WLS aug buffer overflow for nt2={nt2}"))?;
                (
                    Some(rt.buffer_from_slice(&surf_tris).map_err(|e| e.to_string())?),
                    Some(rt.alloc_zeroed::<i32>(nt2).map_err(|e| e.to_string())?),
                    Some(rt.alloc_zeroed::<i32>(r_len).map_err(|e| e.to_string())?),
                    Some(rt.alloc_zeroed::<i32>(a_len).map_err(|e| e.to_string())?),
                    has_tr,
                    tx_bound,
                    tz_bound,
                )
            } else {
                (None, None, None, None, false, 0.0, 0.0)
            };

        let area: f64 = kelvin.s_w.iter().map(|&w| w * w).sum();
        let wsig = [
            kelvin.wsig[0] as f32,
            kelvin.wsig[1] as f32,
            kelvin.wsig[2] as f32,
            kelvin.wsig[3] as f32,
            kelvin.wsig[4] as f32,
        ];

        Ok(Self {
            solver,
            nx,
            ny,
            nz,
            nf,
            mg_dims,
            nt,
            nt2,
            h_depth: tank.h_depth,
            grav: cfg.steady.grav,
            rho: cfg.steady.rho,
            u_frame,
            upwind: cfg.steady.upwind,
            rtol: cfg.rtol,
            radius_factor: cfg.radius_factor,
            max_pcg_it: cfg.max_pcg_it,
            use_cross: cfg.use_cross,
            use_surface_forces: cfg.use_surface_forces,
            base_pose: cfg.steady.pose,
            wsig,
            s_w_f64: kelvin.s_w,
            area: area.max(1.0e-12),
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
            beta_t,
            bphi_t,
            bs_w,
            bcs,
            bzero_n,
            bzero_nf,
            bzero_c,
            ba_mat,
            bk_inv,
            bvy,
            bvy_inv,
            bnu_m,
            btris,
            bshape_nt2,
            bshape_r,
            bshape_a,
            phi_warm: vec![0.0f32; n],
            last_eta_filled: vec![0.0f32; nf],
            last_phi_s_filled: vec![0.0f32; nf],
            last_wp_rk4: vec![
                rk4::HwWaterplaneNode_lay_F32 {
                    eta: 0.0,
                    phiS: 0.0,
                    layer: 0,
                    nh: rk4::Complex { re: 0.0, im: 0.0 },
                };
                nf
            ],
            prev_wp_is_surface: vec![false; nf],
            has_wp_mask: false,
            last_wp_flips: 0,
            has_transom,
            transom_dry_frac: 0.0,
            transom_sep_frac: 0.0,
            transom_x_bound,
            transom_z_min,
            last_cut_force: [0.0; 3],
            last_cut_fz_hydro: 0.0,
            last_surf_force: [0.0; 3],
            last_hyd: surf::HwHydrostatics_lay_F32 {
                force: surf::Vec3 {
                    x: 0.0,
                    y: 0.0,
                    z: 0.0,
                },
                moment: surf::Vec3 {
                    x: 0.0,
                    y: 0.0,
                    z: 0.0,
                },
                volume: 0.0,
                wettedArea: 0.0,
                greenWater: 0.0,
                transomArea: 0.0,
                transomDepth: 0.0,
            },
            last_n_wet: 0,
            last_n_ok: 0,
            pcg_fallbacks: 0,
        })
    }

    fn set_transom_bc(&mut self, dry_frac: f64, sep_frac: f64) {
        self.transom_dry_frac = dry_frac;
        self.transom_sep_frac = sep_frac;
    }

    fn reset_warm(&mut self) {
        self.phi_warm.fill(0.0);
    }

    fn extract_fields(&self) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let eta: Vec<f64> = self.last_eta_filled.iter().map(|&v| v as f64).collect();
        let phi_s: Vec<f64> = self.last_phi_s_filled.iter().map(|&v| v as f64).collect();
        let mut phi_3d: Vec<f64> = self.phi_warm.iter().map(|&v| v as f64).collect();
        let nz_m1 = self.nz - 1;
        for ix in 0..self.nx {
            for iy in 0..self.ny {
                let ij = ix * self.ny + iy;
                phi_3d[ij * self.nz + nz_m1] = phi_s[ij];
            }
        }
        (eta, phi_s, phi_3d)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_diagnostics(
        &self,
        converged: bool,
        total_iters: usize,
        outer_passes: usize,
        rms0_m: f64,
        rms_m: f64,
        live_rms_m: f64,
        wp_flips: usize,
        dry_frac: f64,
        sep_frac: f64,
    ) -> ForwardSteadyDiagnostics {
        let used_surf = self.use_surface_forces && self.nt > 0;
        ForwardSteadyDiagnostics {
            solver: if used_surf {
                "hullwave_forward_gmg_wls".to_string()
            } else {
                "hullwave_forward_gmg_cutcell".to_string()
            },
            converged,
            total_iters,
            outer_passes,
            rms0_m,
            rms_m,
            live_rms_m,
            wp_flips,
            used_surface_wls: used_surf,
            n_wet_tris: self.last_n_wet,
            n_wls_ok: self.last_n_ok,
            has_transom: self.has_transom,
            transom_dry_frac: dry_frac,
            transom_sep_frac: sep_frac,
            transom_depth_m: if self.nt > 0 {
                self.last_hyd.transomDepth as f64
            } else {
                0.0
            },
            surface_volume_m3: if self.nt > 0 {
                Some(self.last_hyd.volume as f64)
            } else {
                None
            },
            surface_wetted_area_m2: if self.nt > 0 {
                Some(self.last_hyd.wettedArea as f64)
            } else {
                None
            },
            cutcell_wave_drag_n: -self.last_cut_force[0],
            surface_wave_drag_n: if self.nt > 0 {
                Some(-self.last_surf_force[0])
            } else {
                None
            },
            pcg_fallbacks: self.pcg_fallbacks,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_and_precond(
        &mut self,
        eta_in: &[f64],
        phi_s_in: &[f64],
        z_off: f64,
        pitch_delta_rad: f64,
        do_forces: bool,
        do_precond: bool,
        freeze_wp_mask: bool,
    ) -> Result<EvalOutputs, String> {
        let rt = self.solver.runtime();
        let mut pose = self.base_pose;
        pose.cg[2] += z_off;
        pose.trim_rad += pitch_delta_rad;
        let (qw, qx, qy, qz) = pose.unit_quat();
        let x_g = pose.cg;
        let piv = pose.pivot;

        let eta_raw_f32: Vec<f32> = eta_in.iter().map(|&v| v as f32).collect();
        let phi_s_raw_f32: Vec<f32> = phi_s_in.iter().map(|&v| v as f32).collect();
        let beta_raw = rt.buffer_from_slice(&eta_raw_f32).map_err(|e| e.to_string())?;
        let bphi_s_raw = rt
            .buffer_from_slice(&phi_s_raw_f32)
            .map_err(|e| e.to_string())?;

        // 1. Waterplane classification / frozen active-set harmonic extension
        let (eta_filled, phi_s_filled, wp_rk4, wp_st) = if freeze_wp_mask && self.has_wp_mask {
            let raw_c: Vec<st::Complex> = (0..self.nf)
                .map(|i| st::Complex {
                    re: eta_raw_f32[i],
                    im: phi_s_raw_f32[i],
                })
                .collect();
            let bd_raw = rt.buffer_from_slice(&raw_c).map_err(|e| e.to_string())?;
            let wp_st_prev = wp_rk4_to_steady(&self.last_wp_rk4);
            let bwp_st = rt.buffer_from_slice(&wp_st_prev).map_err(|e| e.to_string())?;
            let bd_out = self
                .solver
                .st_k
                .hw_wp_fill_from_mask_f32(
                    &bd_raw,
                    &self.bzero_c,
                    &bwp_st,
                    &self.bs_w,
                    &self.bx,
                    &self.by,
                    1.0f32,
                    st::Tuple2 {
                        _1: self.nx as i32,
                        _2: self.ny as i32,
                    },
                )
                .map_err(|e| e.to_string())?;
            let out_c = bd_out.to_vec();
            let mut ef = vec![0.0f32; self.nf];
            let mut pf = vec![0.0f32; self.nf];
            let mut wp_r = self.last_wp_rk4.clone();
            for i in 0..self.nf {
                ef[i] = out_c[i].re;
                pf[i] = out_c[i].im;
                wp_r[i].eta = out_c[i].re;
                wp_r[i].phiS = out_c[i].im;
            }
            self.last_wp_flips = 0;
            let wp_s = wp_rk4_to_steady(&wp_r);
            (ef, pf, wp_r, wp_s)
        } else {
            let rk4_pose = rk4::SdfPose_lay_F32 {
                cg: rk4::Vec3 {
                    x: x_g[0] as f32,
                    y: x_g[1] as f32,
                    z: x_g[2] as f32,
                },
                pivot: rk4::Vec3 {
                    x: piv[0] as f32,
                    y: piv[1] as f32,
                    z: piv[2] as f32,
                },
                quat: rk4::Quat2x2 {
                    wx: rk4::Complex {
                        re: qw as f32,
                        im: qx as f32,
                    },
                    yz: rk4::Complex {
                        re: qy as f32,
                        im: qz as f32,
                    },
                },
                demihullOffset: pose.demihull_offset as f32,
            };
            let bwp = self
                .solver
                .rk4_k
                .hw_fs_waterplane_fill_f32(
                    &beta_raw,
                    &bphi_s_raw,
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
            let wp_r = bwp.to_vec();
            let mut ef = vec![0.0f32; self.nf];
            let mut pf = vec![0.0f32; self.nf];
            let mut flips = 0usize;
            for i in 0..self.nf {
                ef[i] = wp_r[i].eta;
                pf[i] = wp_r[i].phiS;
                let is_s = wp_r[i].layer == 0;
                if self.has_wp_mask && is_s != self.prev_wp_is_surface[i] {
                    flips += 1;
                }
                self.prev_wp_is_surface[i] = is_s;
            }
            self.last_wp_flips = flips;
            self.has_wp_mask = true;
            let wp_s = wp_rk4_to_steady(&wp_r);
            (ef, pf, wp_r, wp_s)
        };

        self.last_eta_filled = eta_filled.clone();
        self.last_phi_s_filled = phi_s_filled.clone();
        self.last_wp_rk4 = wp_rk4.clone();

        let beta = rt.buffer_from_slice(&eta_filled).map_err(|e| e.to_string())?;
        let bphi_s = rt.buffer_from_slice(&phi_s_filled).map_err(|e| e.to_string())?;
        let bwp_rk4 = rt.buffer_from_slice(&wp_rk4).map_err(|e| e.to_string())?;
        let bwp_st = rt.buffer_from_slice(&wp_st).map_err(|e| e.to_string())?;

        // 2. Assemble 15-point GCL cut-cell sigma-Laplace operator
        let hw_pose = hw::SdfPose_lay_F32 {
            cg: hw::Vec3 {
                x: x_g[0] as f32,
                y: x_g[1] as f32,
                z: x_g[2] as f32,
            },
            pivot: hw::Vec3 {
                x: piv[0] as f32,
                y: piv[1] as f32,
                z: piv[2] as f32,
            },
            quat: hw::Quat2x2 {
                wx: hw::Complex {
                    re: qw as f32,
                    im: qx as f32,
                },
                yz: hw::Complex {
                    re: qy as f32,
                    im: qz as f32,
                },
            },
            demihullOffset: pose.demihull_offset as f32,
        };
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
                hw_pose,
            )
            .map_err(|e| e.to_string())?;

        let mut cut_hw_vec = bcut_hw.to_vec();

        // 3. Unpack cut-cell operator + build 5-level symmetric GMG hierarchy (L0 -> L1..L4)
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

        // 4. Detach ventilated stern-transom cut-cell Neumann source (Doctors 2003)
        if self.has_transom && self.transom_dry_frac > 1.0e-6 {
            let r_tr = (1.0 - self.transom_dry_frac).max(0.0) as f32;
            let rt00 = 1.0 - 2.0 * (qy * qy + qz * qz);
            let rt01 = 2.0 * (qx * qy + qw * qz);
            let rt02 = 2.0 * (qx * qz - qw * qy);
            let rt20 = 2.0 * (qx * qz + qw * qy);
            let rt21 = 2.0 * (qy * qz - qw * qx);
            let rt22 = 1.0 - 2.0 * (qx * qx + qy * qy);
            let aft_sign = if self.base_pose.yaw180 { 1.0 } else { -1.0 };

            for cs in &mut cut_hw_vec {
                if cs.act > 0.5 {
                    let nbx = rt00 * (cs.hullNB.x as f64)
                        + rt01 * (cs.hullNB.y as f64)
                        + rt02 * (cs.hullNB.z as f64);
                    if nbx * aft_sign > 0.85 {
                        let dxw = (cs.hullXB.x as f64) - x_g[0];
                        let dyw = (cs.hullXB.y as f64) - x_g[1];
                        let dzw = (cs.hullXB.z as f64) - x_g[2];
                        let xb_x = piv[0] + rt00 * dxw + rt01 * dyw + rt02 * dzw;
                        let xb_z = piv[2] + rt20 * dxw + rt21 * dyw + rt22 * dzw;
                        let in_transom_x = if self.base_pose.yaw180 {
                            xb_x >= self.transom_x_bound
                        } else {
                            xb_x <= self.transom_x_bound
                        };
                        if in_transom_x && xb_z >= self.transom_z_min {
                            cs.hullS.x *= r_tr;
                            cs.hullS.y *= r_tr;
                            cs.hullS.z *= r_tr;
                        }
                    }
                }
            }
        }

        let cut_rk4_vec = cutcell_hw_to_rk4(&cut_hw_vec);
        let bcut_rk4 = rt.buffer_from_slice(&cut_rk4_vec).map_err(|e| e.to_string())?;

        // 5. Build RHS & solve 3D Laplace via 5-level GMG-PCG (with 7-point fallback)
        let u_body = rk4::Vec3 {
            x: self.u_frame as f32,
            y: 0.0,
            z: 0.0,
        };
        let omega_zero = rk4::Vec3 {
            x: 0.0,
            y: 0.0,
            z: 0.0,
        };
        let xg_rk4 = rk4::Vec3 {
            x: x_g[0] as f32,
            y: x_g[1] as f32,
            z: x_g[2] as f32,
        };
        let dims_rk4 = rk4_dims_tup(self.nx, self.ny, self.nz);
        let use_cross_i = if self.use_cross { 1 } else { 0 };
        let brhs = self
            .solver
            .rk4_k
            .hw1_cutcell_rhs_f32(&bcut_rk4, &bphi_s, u_body, omega_zero, xg_rk4, dims_rk4, use_cross_i)
            .map_err(|e| e.to_string())?;

        let rtol_f32 = self.rtol.max(2.0e-6);
        let bphi_init = rt.buffer_from_slice(&self.phi_warm).map_err(|e| e.to_string())?;
        let sol_res = self.solver.hw_k.hw1_cutcell_solve_f32(
            &bop,
            &mgs[0],
            &mgs[1],
            &mgs[2],
            &mgs[3],
            &brhs,
            &bphi_init,
            hw_dims_tup(self.nx, self.ny, self.nz),
            use_cross_i,
            rtol_f32,
            self.max_pcg_it,
        );

        let bsol = match sol_res {
            Ok(b) => b,
            Err(LamError::KernelFault { .. }) => {
                self.pcg_fallbacks += 1;
                let brhs_fb = self
                    .solver
                    .rk4_k
                    .hw1_cutcell_rhs_f32(&bcut_rk4, &bphi_s, u_body, omega_zero, xg_rk4, dims_rk4, 0)
                    .map_err(|e| e.to_string())?;
                let fallback_tols = [rtol_f32, rtol_f32.max(2.0e-5), rtol_f32.max(1.0e-4)];
                let mut solved = None;
                let mut last_err = String::new();
                for &ftol in &fallback_tols {
                    match self.solver.hw_k.hw1_cutcell_solve_f32(
                        &bop,
                        &mgs[0],
                        &mgs[1],
                        &mgs[2],
                        &mgs[3],
                        &brhs_fb,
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

        let mut sol_vec = bsol.to_vec();
        if sol_vec.iter().any(|v| !v.is_finite()) {
            return Err("non-finite potential returned by hw1_cutcell_solve_f32".to_string());
        }
        // Enforce top-plane Dirichlet phi[:, :, nz-1] = phi_s
        let nz_m1 = self.nz - 1;
        for ix in 0..self.nx {
            for iy in 0..self.ny {
                let ij = ix * self.ny + iy;
                sol_vec[ij * self.nz + nz_m1] = phi_s_filled[ij];
            }
        }
        self.phi_warm = sol_vec;
        let bphi = rt.buffer_from_slice(&self.phi_warm).map_err(|e| e.to_string())?;

        // 6. Zakharov free-surface RHS + area-weighted steady residual
        let bfs_out = self
            .solver
            .rk4_k
            .hw_fs_rhs_f32(
                &bphi,
                &bcut_rk4,
                &bwp_rk4,
                &self.bnu,
                &self.beta_t,
                &self.bphi_t,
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
                self.u_frame as f32,
                self.upwind as f32,
                dims_rk4,
            )
            .map_err(|e| e.to_string())?;

        let fs_st_vec: Vec<st::Vec3> = bfs_out
            .to_vec()
            .into_iter()
            .map(|v| st::Vec3 {
                x: v.x,
                y: v.y,
                z: v.z,
            })
            .collect();
        let bfs_st = rt.buffer_from_slice(&fs_st_vec).map_err(|e| e.to_string())?;
        let bres_c = self
            .solver
            .st_k
            .hw_steady_residual_f32(
                &beta_raw,
                &bphi_s_raw,
                &bwp_st,
                &bfs_st,
                &self.bs_w,
                self.u_frame as f32,
                self.grav as f32,
            )
            .map_err(|e| e.to_string())?;

        let res_vec = bres_c.to_vec();
        let r_eta: Vec<f64> = res_vec.iter().map(|c| c.re as f64).collect();
        let r_phi: Vec<f64> = res_vec.iter().map(|c| c.im as f64).collect();

        // 7. Forces (cut-cell baseline + optional M6 clipped-surface degree-3 harmonic WLS)
        let mut force_out = [0.0f64; 3];
        let mut moment_out = [0.0f64; 3];
        if do_forces {
            let cut_fb = self
                .solver
                .rk4_k
                .hw1_cutcell_forces_f32(
                    &bphi,
                    &self.bzero_n,
                    &bcut_rk4,
                    &bphi_s,
                    &beta,
                    &self.bx,
                    &self.by,
                    &self.bsig,
                    self.h_depth as f32,
                    self.rho as f32,
                    self.grav as f32,
                    self.u_frame as f32,
                    u_body,
                    omega_zero,
                    xg_rk4,
                    dims_rk4,
                )
                .map_err(|e| e.to_string())?;
            self.last_cut_force = [
                cut_fb.force.x as f64,
                cut_fb.force.y as f64,
                cut_fb.force.z as f64,
            ];
            self.last_cut_fz_hydro = cut_fb.fzHydro as f64;
            let cut_moment = [
                cut_fb.moment.x as f64,
                cut_fb.moment.y as f64,
                cut_fb.moment.z as f64,
            ];

            let mut surf_moment = [0.0f64; 3];
            if self.nt > 0 {
                let btris = self.btris.as_ref().unwrap();
                let bshape_nt2 = self.bshape_nt2.as_ref().unwrap();
                let bshape_r = self.bshape_r.as_ref().unwrap();
                let bshape_a = self.bshape_a.as_ref().unwrap();

                let xg_s = surf::Vec3 {
                    x: x_g[0] as f32,
                    y: x_g[1] as f32,
                    z: x_g[2] as f32,
                };
                let piv_s = surf::Vec3 {
                    x: piv[0] as f32,
                    y: piv[1] as f32,
                    z: piv[2] as f32,
                };
                let q_s = surf::Quat2x2 {
                    wx: surf::Complex {
                        re: qw as f32,
                        im: qx as f32,
                    },
                    yz: surf::Complex {
                        re: qy as f32,
                        im: qz as f32,
                    },
                };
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
                        piv_s,
                        q_s,
                        surf::Tuple2 {
                            _1: self.nx as i32,
                            _2: self.ny as i32,
                        },
                    )
                    .map_err(|e| e.to_string())?;

                self.last_hyd = self
                    .solver
                    .surf_k
                    .hw_surf_hydrostatics_f32(&bwet, xg_s, self.rho as f32, self.grav as f32)
                    .map_err(|e| e.to_string())?;

                let bsq = self
                    .solver
                    .surf_k
                    .hw_surf_wls_queries_f32(
                        &bwet,
                        self.u_frame as f32,
                        surf::Vec3 {
                            x: 0.0,
                            y: 0.0,
                            z: 0.0,
                        },
                        surf::Vec3 {
                            x: 0.0,
                            y: 0.0,
                            z: 0.0,
                        },
                        xg_s,
                    )
                    .map_err(|e| e.to_string())?;

                let cut_surf_vec = cutcell_hw_to_surf(&cut_hw_vec);
                let bcut_surf = rt
                    .buffer_from_slice(&cut_surf_vec)
                    .map_err(|e| e.to_string())?;
                let dims_surf = surf_dims_tup(self.nx, self.ny, self.nz);

                let bwls = self
                    .solver
                    .surf_k
                    .hw_wls_eval_f32(
                        &bsq,
                        &bphi,
                        &bcut_surf,
                        &beta,
                        &bphi_s,
                        &self.bx,
                        &self.by,
                        &self.bsig,
                        bshape_r,
                        bshape_a,
                        self.h_depth as f32,
                        self.radius_factor as f32,
                        xg_s,
                        piv_s,
                        q_s,
                        pose.demihull_offset.abs() as f32,
                        dims_surf,
                    )
                    .map_err(|e| e.to_string())?;

                let sfb = self
                    .solver
                    .surf_k
                    .hw_surf_forces_f32(
                        &bwet,
                        &bwls,
                        &self.bzero_n,
                        &self.bzero_nf,
                        0,
                        &bcut_surf,
                        &beta,
                        &self.bx,
                        &self.by,
                        &self.bsig,
                        self.h_depth as f32,
                        self.rho as f32,
                        self.grav as f32,
                        self.u_frame as f32,
                        self.transom_dry_frac as f32,
                        self.transom_sep_frac as f32,
                        xg_s,
                        dims_surf,
                    )
                    .map_err(|e| e.to_string())?;

                self.last_surf_force = [
                    sfb.force.x as f64,
                    sfb.force.y as f64,
                    sfb.force.z as f64,
                ];
                surf_moment = [
                    sfb.moment.x as f64,
                    sfb.moment.y as f64,
                    sfb.moment.z as f64,
                ];

                let wet_vec = bwet.to_vec();
                let wls_vec = bwls.to_vec();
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
            }

            if self.use_surface_forces && self.nt > 0 {
                force_out = self.last_surf_force;
                moment_out = surf_moment;
            } else {
                force_out = self.last_cut_force;
                moment_out = cut_moment;
            }
        }

        // 8. Exact FV Kelvin DtN preconditioner + waterplane mask fill
        let (d_eta, d_phi) = if do_precond {
            let dims2_st = st::Tuple2 {
                _1: self.nx as i32,
                _2: self.ny as i32,
            };
            let bd_raw = self
                .solver
                .st_k
                .hw_kelvin_precond_apply_f32(
                    &bres_c,
                    &bwp_st,
                    &self.bs_w,
                    &self.bx,
                    &self.ba_mat,
                    &self.bk_inv,
                    &self.bvy,
                    &self.bvy_inv,
                    &self.bnu_m,
                    self.u_frame as f32,
                    self.grav as f32,
                    dims2_st,
                )
                .map_err(|e| e.to_string())?;
            let bd_out = self
                .solver
                .st_k
                .hw_wp_fill_from_mask_f32(
                    &bd_raw,
                    &bres_c,
                    &bwp_st,
                    &self.bs_w,
                    &self.bx,
                    &self.by,
                    self.u_frame as f32,
                    dims2_st,
                )
                .map_err(|e| e.to_string())?;
            let d_vec = bd_out.to_vec();
            (
                d_vec.iter().map(|c| c.re as f64).collect(),
                d_vec.iter().map(|c| c.im as f64).collect(),
            )
        } else {
            (Vec::new(), Vec::new())
        };

        Ok(EvalOutputs {
            r_eta,
            r_phi,
            d_eta,
            d_phi,
            force: force_out,
            moment: moment_out,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_attitude_c_inv(
    ws: &mut ForwardSteadyWorkspace<'_>,
    eta_ref: &[f64],
    phi_s_ref: &[f64],
    z_ref: f64,
    th_ref: f64,
    dz_top: f64,
    rho_g: f64,
    a_wp: f64,
    i_l: f64,
    l_th: f64,
    freeze_mask: bool,
) -> Result<[[f64; 2]; 2], String> {
    let dz = 0.0015f64.max(0.01 * dz_top);
    let dth = 0.0015;
    let f_zp = ws.eval_and_precond(eta_ref, phi_s_ref, z_ref + dz, th_ref, true, false, freeze_mask)?;
    let f_zm = ws.eval_and_precond(eta_ref, phi_s_ref, z_ref - dz, th_ref, true, false, freeze_mask)?;
    let f_tp = ws.eval_and_precond(eta_ref, phi_s_ref, z_ref, th_ref + dth, true, false, freeze_mask)?;
    let f_tm = ws.eval_and_precond(eta_ref, phi_s_ref, z_ref, th_ref - dth, true, false, freeze_mask)?;

    let c00 = -(f_zp.force[2] - f_zm.force[2]) / (2.0 * dz);
    let c01 = -(f_tp.force[2] - f_tm.force[2]) / (2.0 * dth);
    let c10 = -(f_zp.moment[1] - f_zm.moment[1]) / (2.0 * dz);
    let c11 = -(f_tp.moment[1] - f_tm.moment[1]) / (2.0 * dth);

    let dr0 = 1.0 / (rho_g * a_wp.sqrt());
    let dr1 = 1.0 / (rho_g * i_l.sqrt());
    let mut j00 = -(dr0 * c00);
    let j01 = -(dr0 * c01 / l_th);
    let j10 = -(dr1 * c10);
    let mut j11 = -(dr1 * c11 / l_th);

    if j00.abs() < 0.5 {
        j00 = if j00 != 0.0 { 0.5f64.copysign(j00) } else { -0.5 };
    }
    if j11.abs() < 0.5 {
        j11 = if j11 != 0.0 { 0.5f64.copysign(j11) } else { -0.5 };
    }

    let det = j00 * j11 - j01 * j10;
    if !det.is_finite() || det.abs() < 1.0e-12 {
        return Ok([[1.0 / j00, 0.0], [0.0, 1.0 / j11]]);
    }
    let inv_det = 1.0 / det;
    Ok([
        [j11 * inv_det, -j01 * inv_det],
        [-j10 * inv_det, j00 * inv_det],
    ])
}

fn anderson_step(
    u: &[f64],
    f: &[f64],
    x_hist: &[Vec<f64>],
    f_hist: &[Vec<f64>],
    weights: &[f64],
    beta: f64,
) -> Option<Vec<f64>> {
    let m = x_hist.len();
    let n = u.len();
    if m == 0 {
        return None;
    }
    let mut g = vec![0.0f64; m * m];
    let mut rhs = vec![0.0f64; m];
    for a in 0..m {
        let fa = &f_hist[a];
        let mut r_a = 0.0;
        for i in 0..n {
            let w2 = weights[i] * weights[i];
            r_a += w2 * fa[i] * f[i];
        }
        rhs[a] = r_a;
        for b in a..m {
            let fb = &f_hist[b];
            let mut dot = 0.0;
            for i in 0..n {
                let w2 = weights[i] * weights[i];
                dot += w2 * fa[i] * fb[i];
            }
            g[a * m + b] = dot;
            g[b * m + a] = dot;
        }
    }
    let trace: f64 = (0..m).map(|i| g[i * m + i]).sum();
    let scale = trace / (m as f64);
    if !scale.is_finite() || scale <= 1.0e-30 {
        return None;
    }
    let inv_scale = 1.0 / scale;
    for v in &mut g {
        *v *= inv_scale;
    }
    for v in &mut rhs {
        *v *= inv_scale;
    }
    for i in 0..m {
        g[i * m + i] += 1.0e-10;
    }
    let g_inv = invert_dense(&g, m).ok()?;
    let mut gamma = vec![0.0f64; m];
    for a in 0..m {
        let mut acc = 0.0;
        for b in 0..m {
            acc += g_inv[a * m + b] * rhs[b];
        }
        if !acc.is_finite() {
            return None;
        }
        gamma[a] = acc;
    }
    let mut unew = vec![0.0f64; n];
    for i in 0..n {
        let mut corr = 0.0;
        for a in 0..m {
            corr += (x_hist[a][i] + beta * f_hist[a][i]) * gamma[a];
        }
        let val = u[i] + beta * f[i] - corr;
        if !val.is_finite() {
            return None;
        }
        unew[i] = val;
    }
    Some(unew)
}

fn l2_norm(v: &[f64]) -> f64 {
    v.iter().map(|&x| x * x).sum::<f64>().sqrt()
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

fn surf_dims_tup(nx: usize, ny: usize, nz: usize) -> surf::Tuple2_2 {
    surf::Tuple2_2 {
        _1: nx as i32,
        _2: surf::Tuple2 {
            _1: ny as i32,
            _2: nz as i32,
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

fn wp_rk4_to_steady(src: &[rk4::HwWaterplaneNode_lay_F32]) -> Vec<st::HwWaterplaneNode_lay_F32> {
    src.iter()
        .map(|w| st::HwWaterplaneNode_lay_F32 {
            eta: w.eta,
            phiS: w.phiS,
            layer: w.layer,
            nh: st::Complex {
                re: w.nh.re,
                im: w.nh.im,
            },
        })
        .collect()
}

fn cutcell_hw_to_rk4(src: &[hw::HwCutCellData_lay_F32]) -> Vec<rk4::HwCutCellData_lay_F32> {
    src.iter()
        .map(|c| rk4::HwCutCellData_lay_F32 {
            cx: rk4::Complex {
                re: c.cx.re,
                im: c.cx.im,
            },
            cy: rk4::Complex {
                re: c.cy.re,
                im: c.cy.im,
            },
            cz: rk4::Complex {
                re: c.cz.re,
                im: c.cz.im,
            },
            cXs: c.cXs,
            cYs: c.cYs,
            dex: c.dex,
            act: c.act,
            phiSdf: c.phiSdf,
            hullS: rk4::Vec3 {
                x: c.hullS.x,
                y: c.hullS.y,
                z: c.hullS.z,
            },
            hullXB: rk4::Vec3 {
                x: c.hullXB.x,
                y: c.hullXB.y,
                z: c.hullXB.z,
            },
            hullNB: rk4::Vec3 {
                x: c.hullNB.x,
                y: c.hullNB.y,
                z: c.hullNB.z,
            },
        })
        .collect()
}

fn cutcell_hw_to_surf(src: &[hw::HwCutCellData_lay_F32]) -> Vec<surf::HwCutCellData_lay_F32> {
    src.iter()
        .map(|c| surf::HwCutCellData_lay_F32 {
            cx: surf::Complex {
                re: c.cx.re,
                im: c.cx.im,
            },
            cy: surf::Complex {
                re: c.cy.re,
                im: c.cy.im,
            },
            cz: surf::Complex {
                re: c.cz.re,
                im: c.cz.im,
            },
            cXs: c.cXs,
            cYs: c.cYs,
            dex: c.dex,
            act: c.act,
            phiSdf: c.phiSdf,
            hullS: surf::Vec3 {
                x: c.hullS.x,
                y: c.hullS.y,
                z: c.hullS.z,
            },
            hullXB: surf::Vec3 {
                x: c.hullXB.x,
                y: c.hullXB.y,
                z: c.hullXB.z,
            },
            hullNB: surf::Vec3 {
                x: c.hullNB.x,
                y: c.hullNB.y,
                z: c.hullNB.z,
            },
        })
        .collect()
}
