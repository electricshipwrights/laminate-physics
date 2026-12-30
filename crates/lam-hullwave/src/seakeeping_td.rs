//! Differentiable time-domain 6-DOF cut-cell potential-flow seakeeping solver
//! (`lam_hullwave/hullwave_grad_td.lay`).
//!
//! Wraps `hw_grad_td_step_{f64,f32}` (host-streamable RK2 time-series) and
//! `@grad hw_grad_td_evolve_{f64,f32}` (Revolve-checkpointed multi-step 6-DOF wave-tank
//! rollout with implicit added mass `A`, acceleration potential `psi_0`, irregular Airy waves,
//! and exact reverse-mode VJP extraction wrt two-level `SDFBrick` geometry).

use std::collections::BTreeMap;

use lam_artifacts::{SdfBrickArtifact, TableArtifact};
use lam_rt::{Buffer, Runtime};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::grid::{
    TankGridSpec, pack_fs_cells_td_f32, pack_fs_cells_td_f64, pack_grid_cells_td_f32,
    pack_grid_cells_td_f64,
};
use crate::hullwave_grad_td_gen as td;

/// Finite-depth directional Airy incident-wave component.
/// Heading follows HullWave's `+x = bow` convention (`180 deg` = head seas propagating in `-x`).
#[derive(Clone, Copy, Debug, Serialize, Deserialize, JsonSchema)]
pub struct TdWaveSpec {
    #[serde(default)]
    pub amp_m: f64,
    #[serde(default = "default_wavelength")]
    pub wavelength_m: f64,
    /// Wave propagation heading [deg] (`180.0` = head seas, `90.0` = beam seas from starboard).
    #[serde(default = "default_heading_deg")]
    pub heading_deg: f64,
    #[serde(default)]
    pub phase_rad: f64,
}

fn default_wavelength() -> f64 {
    3.75
}
fn default_heading_deg() -> f64 {
    180.0
}

impl Default for TdWaveSpec {
    fn default() -> Self {
        Self {
            amp_m: 0.0,
            wavelength_m: default_wavelength(),
            heading_deg: default_heading_deg(),
            phase_rad: 0.0,
        }
    }
}

impl TdWaveSpec {
    fn to_comp_f64(&self, h_depth: f64, grav: f64) -> td::HwTdWaveComp_lay_F64 {
        let k = 2.0 * std::f64::consts::PI / self.wavelength_m.max(1.0e-3);
        let omega = (grav * k * (k * h_depth).tanh()).sqrt().max(1.0e-6);
        let beta = self.heading_deg.to_radians();
        td::HwTdWaveComp_lay_F64 {
            amp: self.amp_m,
            k,
            omega,
            cosB: beta.cos(),
            sinB: beta.sin(),
            phase: self.phase_rad,
        }
    }

    fn to_comp_f32(&self, h_depth: f64, grav: f64) -> td::HwTdWaveComp_lay_F32 {
        let c = self.to_comp_f64(h_depth, grav);
        td::HwTdWaveComp_lay_F32 {
            amp: c.amp as f32,
            k: c.k as f32,
            omega: c.omega as f32,
            cosB: c.cosB as f32,
            sinB: c.sinB as f32,
            phase: c.phase as f32,
        }
    }
}

/// 6-DOF rigid-body initial state and inertia/mooring parameters for time-domain seakeeping.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, JsonSchema)]
pub struct TdRigidSpec {
    #[serde(default)]
    pub cg0: [f64; 3],
    #[serde(default)]
    pub pivot: [f64; 3],
    /// Initial ZYX Euler angles `(roll, pitch, yaw)` [rad].
    #[serde(default)]
    pub rpy0_rad: [f64; 3],
    #[serde(default)]
    pub vel0: [f64; 3],
    #[serde(default)]
    pub omega0: [f64; 3],
    /// Vessel mass [kg] (if `<= 0`, auto-resolved from calm-water buoyancy `Fz(U=0) / g`).
    #[serde(default)]
    pub mass_kg: f64,
    /// Principal body-frame moments of inertia `(Ixx, Iyy, Izz)` [kg*m^2]
    /// (zero entries auto-estimated from mass and brick bounds).
    #[serde(default)]
    pub inertia_b: [f64; 3],
    /// Soft towing-carriage mooring natural frequency [rad/s] (`0` = unmoored).
    #[serde(default)]
    pub omega_moor: f64,
    #[serde(default)]
    pub f_tare: [f64; 3],
    #[serde(default)]
    pub m_tare: [f64; 3],
    #[serde(default = "default_pos_lim")]
    pub pos_lim: [f64; 3],
    /// Active DOF bitmask: `1=surge, 2=sway, 4=heave, 8=roll, 16=pitch, 32=yaw` (`20` = heave+pitch, `63` = all 6-DOF).
    #[serde(default = "default_dof_mask")]
    pub dof_mask: i32,
    #[serde(default)]
    pub demihull_offset: f64,
}

fn default_pos_lim() -> [f64; 3] {
    [2.0, 2.0, 1.0]
}
fn default_dof_mask() -> i32 {
    20 // heave + pitch
}

impl Default for TdRigidSpec {
    fn default() -> Self {
        Self {
            cg0: [0.0, 0.0, 0.0],
            pivot: [0.0, 0.0, 0.0],
            rpy0_rad: [0.0, 0.0, 0.0],
            vel0: [0.0, 0.0, 0.0],
            omega0: [0.0, 0.0, 0.0],
            mass_kg: 0.0,
            inertia_b: [0.0, 0.0, 0.0],
            omega_moor: 0.0,
            f_tare: [0.0, 0.0, 0.0],
            m_tare: [0.0, 0.0, 0.0],
            pos_lim: default_pos_lim(),
            dof_mask: default_dof_mask(),
            demihull_offset: 0.0,
        }
    }
}

/// Time-domain seakeeping physics and integrator settings.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, JsonSchema)]
pub struct TdSeakeepingConfig {
    #[serde(default)]
    pub speed: f64,
    #[serde(default = "default_rho")]
    pub rho: f64,
    #[serde(default = "default_grav")]
    pub grav: f64,
    #[serde(default = "default_upwind")]
    pub upwind: f64,
    /// Optional hull wave-transparency fade-in duration [s] when `superpose_waves == true`.
    #[serde(default)]
    pub t_fade: f64,
    #[serde(default = "default_dt")]
    pub dt: f64,
    #[serde(default = "default_steps")]
    pub steps: usize,
    #[serde(default)]
    pub avg_start_step: usize,
    #[serde(default = "default_pcg_tol")]
    pub pcg_tol: f64,
    #[serde(default = "default_pcg_max_it")]
    pub pcg_max_it: i32,
    #[serde(default)]
    pub use_f32: bool,
    /// Superpose linear Airy incident wave onto initial free surface `u0` at `t = 0`.
    #[serde(default = "default_true")]
    pub superpose_waves: bool,
}

fn default_rho() -> f64 {
    1000.0
}
fn default_grav() -> f64 {
    9.81
}
fn default_upwind() -> f64 {
    0.8
}
fn default_dt() -> f64 {
    0.02
}
fn default_steps() -> usize {
    20
}
fn default_pcg_tol() -> f64 {
    1.0e-8
}
fn default_pcg_max_it() -> i32 {
    60
}
fn default_true() -> bool {
    true
}

impl Default for TdSeakeepingConfig {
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
            pcg_tol: default_pcg_tol(),
            pcg_max_it: default_pcg_max_it(),
            use_f32: false,
            superpose_waves: true,
        }
    }
}

/// Linear objective weights `(cotangent)` for `@grad` reverse-mode VJP of [`TdSeakeepingResult`].
/// Default weights differentiate mean added resistance `-meanForce.x` plus heave/pitch motion RMS.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, JsonSchema)]
pub struct TdObjectiveWeights {
    #[serde(default = "default_neg_one")]
    pub w_mean_fx: f64,
    #[serde(default)]
    pub w_mean_fy: f64,
    #[serde(default)]
    pub w_mean_fz: f64,
    #[serde(default)]
    pub w_mean_heave_sq: f64,
    #[serde(default)]
    pub w_mean_roll_sq: f64,
    #[serde(default)]
    pub w_mean_pitch_sq: f64,
    #[serde(default)]
    pub w_mean_az_sq: f64,
}

fn default_neg_one() -> f64 {
    -1.0
}

impl Default for TdObjectiveWeights {
    fn default() -> Self {
        Self {
            w_mean_fx: -1.0,
            w_mean_fy: 0.0,
            w_mean_fz: 0.0,
            w_mean_heave_sq: 1000.0,
            w_mean_roll_sq: 0.0,
            w_mean_pitch_sq: 100.0,
            w_mean_az_sq: 10.0,
        }
    }
}

/// Summary result of a time-domain 6-DOF HullWave seakeeping rollout.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct TdSeakeepingResult {
    pub backend: String,
    pub precision: String,
    pub grid_dims: [usize; 3],
    pub steps: usize,
    pub dt: f64,
    pub dof_mask: i32,
    pub mass_kg: f64,
    pub final_cg: [f64; 3],
    pub final_rpy_deg: [f64; 3],
    pub final_vel: [f64; 3],
    pub final_omega: [f64; 3],
    pub mean_force_n: [f64; 3],
    pub mean_moment_nm: [f64; 3],
    pub mean_mot_sq: [f64; 3],
    pub mean_acc_sq: [f64; 3],
    pub rms_heave_m: f64,
    pub rms_roll_deg: f64,
    pub rms_pitch_deg: f64,
    pub rms_az_mps2: f64,
    pub mean_surge_resistance_n: f64,
    pub limit_hits: i32,
}

/// Summary result plus exact `@grad` reverse-mode gradients wrt two-level `SDFBrick` (`pool`, `coarse`).
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct TdSeakeepingGradResult {
    pub eval: TdSeakeepingResult,
    pub objective: f64,
    pub d_pool_l2: f64,
    pub d_coarse_l2: f64,
    #[serde(skip_serializing)]
    pub d_pool: Vec<f64>,
    #[serde(skip_serializing)]
    pub d_coarse: Vec<f64>,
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

fn quat_to_euler_zyx_deg(q: [f64; 4]) -> [f64; 3] {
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

fn pack_wsig_f64(w: [f64; 5]) -> td::Tuple2 {
    td::Tuple2::new(
        w[0],
        td::Tuple2_2::new(w[1], td::Tuple2_3::new(w[2], td::Tuple2_4::new(w[3], w[4]))),
    )
}

fn pack_wsig_f32(w: [f32; 5]) -> td::Tuple2_7 {
    td::Tuple2_7::new(
        w[0],
        td::Tuple2_8::new(
            w[1],
            td::Tuple2_9::new(w[2], td::Tuple2_10::new(w[3], w[4])),
        ),
    )
}

fn pack_dims3(nx: usize, ny: usize, nz: usize) -> td::Tuple2_5 {
    td::Tuple2_5::new(nx as i32, td::Tuple2_6::new(ny as i32, nz as i32))
}

fn brick_dims_td(brick: &SdfBrickArtifact) -> td::SdfTwoLevelDims {
    let m = &brick.meta;
    td::SdfTwoLevelDims {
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
    }
}

fn brick_geom_td_f64(brick: &SdfBrickArtifact) -> td::SdfTwoLevelGeom_lay_F64 {
    let m = &brick.meta;
    td::SdfTwoLevelGeom_lay_F64 {
        fineOrigin: td::Vec3_F64 {
            x: m.origin[0],
            y: m.origin[1],
            z: m.origin[2],
        },
        fineSpacing: td::Vec3_F64 {
            x: m.spacing[0],
            y: m.spacing[1],
            z: m.spacing[2],
        },
        coarseOrigin: td::Vec3_F64 {
            x: m.coarse.origin[0],
            y: m.coarse.origin[1],
            z: m.coarse.origin[2],
        },
        coarseSpacing: td::Vec3_F64 {
            x: m.coarse.spacing[0],
            y: m.coarse.spacing[1],
            z: m.coarse.spacing[2],
        },
        symValue: m.sym_value,
    }
}

fn brick_geom_td_f32(brick: &SdfBrickArtifact) -> td::SdfTwoLevelGeom_lay_F32 {
    let m = &brick.meta;
    td::SdfTwoLevelGeom_lay_F32 {
        fineOrigin: td::Vec3 {
            x: m.origin[0] as f32,
            y: m.origin[1] as f32,
            z: m.origin[2] as f32,
        },
        fineSpacing: td::Vec3 {
            x: m.spacing[0] as f32,
            y: m.spacing[1] as f32,
            z: m.spacing[2] as f32,
        },
        coarseOrigin: td::Vec3 {
            x: m.coarse.origin[0] as f32,
            y: m.coarse.origin[1] as f32,
            z: m.coarse.origin[2] as f32,
        },
        coarseSpacing: td::Vec3 {
            x: m.coarse.spacing[0] as f32,
            y: m.coarse.spacing[1] as f32,
            z: m.coarse.spacing[2] as f32,
        },
        symValue: m.sym_value as f32,
    }
}

fn resolve_inertia(brick: &SdfBrickArtifact, mass: f64, ib: [f64; 3]) -> [f64; 3] {
    let m = &brick.meta;
    let lx = ((m.dims[0].saturating_sub(1)) as f64 * m.spacing[0]).max(0.4);
    let ly_raw = ((m.dims[1].saturating_sub(1)) as f64 * m.spacing[1]).max(0.1);
    let ly = if m.sym_axis == 1 { 2.0 * ly_raw } else { ly_raw };
    let ixx = if ib[0] > 0.0 { ib[0] } else { mass * (0.30 * ly).powi(2) };
    let iyy = if ib[1] > 0.0 { ib[1] } else { mass * (0.25 * lx).powi(2) };
    let izz = if ib[2] > 0.0 { ib[2] } else { iyy };
    [ixx.max(1.0e-3), iyy.max(1.0e-3), izz.max(1.0e-3)]
}

fn build_initial_u0_f64(
    tank: &TankGridSpec,
    waves: &[td::HwTdWaveComp_lay_F64],
    grav: f64,
    superpose: bool,
) -> Vec<td::Complex_F64> {
    let (nx, ny, _) = tank.dims();
    let mut out = vec![td::Complex_F64 { re: 0.0, im: 0.0 }; nx * ny];
    if !superpose {
        return out;
    }
    for ix in 0..nx {
        let x = tank.x[ix];
        for iy in 0..ny {
            let y = tank.y[iy];
            let mut eta = 0.0;
            let mut phi_s = 0.0;
            for w in waves {
                if w.amp.abs() > 0.0 {
                    let psi = w.k * (w.cosB * x + w.sinB * y) + w.phase;
                    eta += w.amp * psi.cos();
                    phi_s += (grav * w.amp / w.omega.max(1.0e-12)) * psi.sin();
                }
            }
            out[ix * ny + iy] = td::Complex_F64 { re: eta, im: phi_s };
        }
    }
    out
}

/// Differentiable time-domain 6-DOF cut-cell potential-flow seakeeping solver (`hullwave_grad_td`).
pub struct HullwaveTdSolver {
    kernels: td::HullwaveGradTdKernels,
}

impl HullwaveTdSolver {
    pub fn new(rt: &Runtime) -> Result<Self, String> {
        let kernels = td::HullwaveGradTdKernels::new(rt).map_err(|e| e.to_string())?;
        Ok(Self { kernels })
    }

    pub fn runtime(&self) -> &Runtime {
        self.kernels.runtime()
    }

    fn resolve_mass_and_inertia(
        &self,
        tank: &TankGridSpec,
        brick: &SdfBrickArtifact,
        rigid: &TdRigidSpec,
        cfg: &TdSeakeepingConfig,
    ) -> Result<(f64, [f64; 3]), String> {
        let mass = if rigid.mass_kg > 0.0 {
            rigid.mass_kg
        } else {
            // Single calm-water fixed-pose step at U=0 gives exact cut-cell buoyancy `Fz0`.
            // Dispatch native F32 when `cfg.use_f32` is requested so Metal `--f32` never invokes an F64 kernel.
            let rt = self.runtime();
            let (nx, ny, nz) = tank.dims();
            let nf = nx * ny;
            let q0 = euler_zyx_to_quat(rigid.rpy0_rad);
            let fz0 = if cfg.use_f32 {
                let grid_buf = rt
                    .buffer_from_slice(&pack_grid_cells_td_f32(tank))
                    .map_err(|e| e.to_string())?;
                let (fs_cells, wsig) = pack_fs_cells_td_f32(tank)?;
                let fs_buf = rt.buffer_from_slice(&fs_cells).map_err(|e| e.to_string())?;
                let u0 = rt
                    .buffer_from_slice(&vec![td::Complex { re: 0.0, im: 0.0 }; nf])
                    .map_err(|e| e.to_string())?;
                let rig0 = td::Rigid6State_lay_F32 {
                    cg: td::Vec3 {
                        x: rigid.cg0[0] as f32,
                        y: rigid.cg0[1] as f32,
                        z: rigid.cg0[2] as f32,
                    },
                    quat: td::Quat2x2 {
                        wx: td::Complex {
                            re: q0[0] as f32,
                            im: q0[1] as f32,
                        },
                        yz: td::Complex {
                            re: q0[2] as f32,
                            im: q0[3] as f32,
                        },
                    },
                    vel: td::Vec3::default(),
                    omega: td::Vec3::default(),
                    accEff: td::Vec3::default(),
                    alphaBEff: td::Vec3::default(),
                    limitHits: 0,
                };
                let phys0 = td::HwTdPhysCfg_lay_F32 {
                    h: tank.h_depth as f32,
                    rho: cfg.rho as f32,
                    grav: cfg.grav as f32,
                    uFrame: 0.0,
                    upwind: cfg.upwind as f32,
                    waveScale: 0.0,
                    tFade: 0.0,
                    pcgMaxIt: cfg.pcg_max_it,
                };
                let w0 = rt
                    .buffer_from_slice(&[TdWaveSpec::default().to_comp_f32(tank.h_depth, cfg.grav)])
                    .map_err(|e| e.to_string())?;
                let rcfg0 = td::Rigid6Cfg_lay_F32 {
                    mass: 1.0,
                    inertiaB: td::Vec3 {
                        x: 1.0,
                        y: 1.0,
                        z: 1.0,
                    },
                    gravity: cfg.grav as f32,
                    gammaRelax: 1.0,
                    omegaMoor: 0.0,
                    fTare: td::Vec3::default(),
                    mTare: td::Vec3::default(),
                    posLim: td::Vec3 {
                        x: 1.0,
                        y: 1.0,
                        z: 1.0,
                    },
                    cgRef: rig0.cg,
                    dofMask: 0,
                };
                let (pool, slots, coarse) = self.upload_brick_f32(brick)?;
                let (_, _, _, force, _) = self
                    .kernels
                    .hw_grad_td_step_f32(
                        &grid_buf,
                        &fs_buf,
                        &u0,
                        rig0,
                        0.0,
                        pack_wsig_f32(wsig),
                        pack_dims3(nx, ny, nz),
                        cfg.dt as f32,
                        phys0,
                        cfg.pcg_tol.max(1.0e-6),
                        &w0,
                        rcfg0,
                        &pool,
                        &slots,
                        &coarse,
                        brick_dims_td(brick),
                        brick_geom_td_f32(brick),
                        td::Vec3 {
                            x: rigid.pivot[0] as f32,
                            y: rigid.pivot[1] as f32,
                            z: rigid.pivot[2] as f32,
                        },
                        rigid.demihull_offset as f32,
                    )
                    .map_err(|e| e.to_string())?;
                force.z as f64
            } else {
                let grid_buf = rt
                    .buffer_from_slice(&pack_grid_cells_td_f64(tank))
                    .map_err(|e| e.to_string())?;
                let (fs_cells, wsig) = pack_fs_cells_td_f64(tank)?;
                let fs_buf = rt.buffer_from_slice(&fs_cells).map_err(|e| e.to_string())?;
                let u0 = rt
                    .buffer_from_slice(&vec![td::Complex_F64 { re: 0.0, im: 0.0 }; nf])
                    .map_err(|e| e.to_string())?;
                let rig0 = td::Rigid6State_lay_F64 {
                    cg: td::Vec3_F64 {
                        x: rigid.cg0[0],
                        y: rigid.cg0[1],
                        z: rigid.cg0[2],
                    },
                    quat: td::Quat2x2_F64 {
                        wx: td::Complex_F64 { re: q0[0], im: q0[1] },
                        yz: td::Complex_F64 { re: q0[2], im: q0[3] },
                    },
                    vel: td::Vec3_F64::default(),
                    omega: td::Vec3_F64::default(),
                    accEff: td::Vec3_F64::default(),
                    alphaBEff: td::Vec3_F64::default(),
                    limitHits: 0,
                };
                let phys0 = td::HwTdPhysCfg_lay_F64 {
                    h: tank.h_depth,
                    rho: cfg.rho,
                    grav: cfg.grav,
                    uFrame: 0.0,
                    upwind: cfg.upwind,
                    waveScale: 0.0,
                    tFade: 0.0,
                    pcgMaxIt: cfg.pcg_max_it,
                };
                let w0 = rt
                    .buffer_from_slice(&[TdWaveSpec::default().to_comp_f64(tank.h_depth, cfg.grav)])
                    .map_err(|e| e.to_string())?;
                let rcfg0 = td::Rigid6Cfg_lay_F64 {
                    mass: 1.0,
                    inertiaB: td::Vec3_F64 { x: 1.0, y: 1.0, z: 1.0 },
                    gravity: cfg.grav,
                    gammaRelax: 1.0,
                    omegaMoor: 0.0,
                    fTare: td::Vec3_F64::default(),
                    mTare: td::Vec3_F64::default(),
                    posLim: td::Vec3_F64 { x: 1.0, y: 1.0, z: 1.0 },
                    cgRef: rig0.cg,
                    dofMask: 0,
                };
                let (pool, slots, coarse) = self.upload_brick_f64(brick)?;
                let (_, _, _, force, _) = self
                    .kernels
                    .hw_grad_td_step_f64(
                        &grid_buf,
                        &fs_buf,
                        &u0,
                        rig0,
                        0.0,
                        pack_wsig_f64(wsig),
                        pack_dims3(nx, ny, nz),
                        cfg.dt,
                        phys0,
                        cfg.pcg_tol.min(1.0e-8),
                        &w0,
                        rcfg0,
                        &pool,
                        &slots,
                        &coarse,
                        brick_dims_td(brick),
                        brick_geom_td_f64(brick),
                        td::Vec3_F64 {
                            x: rigid.pivot[0],
                            y: rigid.pivot[1],
                            z: rigid.pivot[2],
                        },
                        rigid.demihull_offset,
                    )
                    .map_err(|e| e.to_string())?;
                force.z
            };
            let m_est = fz0 / cfg.grav.max(1.0e-6);
            if !m_est.is_finite() || m_est <= 1.0e-6 {
                return Err(format!(
                    "auto-resolved hull buoyancy mass is non-positive ({m_est:.4} kg); set mass_kg or check cg0.z"
                ));
            }
            m_est
        };
        let ib = resolve_inertia(brick, mass, rigid.inertia_b);
        Ok((mass, ib))
    }

    fn upload_brick_f64(
        &self,
        brick: &SdfBrickArtifact,
    ) -> Result<(Buffer<f64>, Buffer<i32>, Buffer<f64>), String> {
        let rt = self.runtime();
        let pool_f64: Vec<f64> = if brick.pool.is_empty() {
            let e = brick.meta.block_size.max(4) + 2;
            vec![0.0; e * e * e]
        } else {
            brick.pool.iter().map(|&v| v as f64).collect()
        };
        let coarse_f64: Vec<f64> = brick.coarse.iter().map(|&v| v as f64).collect();
        let pool = rt.buffer_from_slice(&pool_f64).map_err(|e| e.to_string())?;
        let slots = rt
            .buffer_from_slice(&brick.slots)
            .map_err(|e| e.to_string())?;
        let coarse = rt
            .buffer_from_slice(&coarse_f64)
            .map_err(|e| e.to_string())?;
        Ok((pool, slots, coarse))
    }

    fn upload_brick_f32(
        &self,
        brick: &SdfBrickArtifact,
    ) -> Result<(Buffer<f32>, Buffer<i32>, Buffer<f32>), String> {
        let rt = self.runtime();
        let pool_f32: Vec<f32> = if brick.pool.is_empty() {
            let e = brick.meta.block_size.max(4) + 2;
            vec![0.0; e * e * e]
        } else {
            brick.pool.clone()
        };
        let pool = rt.buffer_from_slice(&pool_f32).map_err(|e| e.to_string())?;
        let slots = rt
            .buffer_from_slice(&brick.slots)
            .map_err(|e| e.to_string())?;
        let coarse = rt
            .buffer_from_slice(&brick.coarse)
            .map_err(|e| e.to_string())?;
        Ok((pool, slots, coarse))
    }

    fn build_result(
        &self,
        precision: &str,
        tank: &TankGridSpec,
        cfg: &TdSeakeepingConfig,
        dof_mask: i32,
        mass_kg: f64,
        cg: [f64; 3],
        rpy_rad: [f64; 3],
        vel: [f64; 3],
        omega: [f64; 3],
        mean_force_n: [f64; 3],
        mean_moment_nm: [f64; 3],
        mean_mot_sq: [f64; 3],
        mean_acc_sq: [f64; 3],
        limit_hits: i32,
    ) -> TdSeakeepingResult {
        let (nx, ny, nz) = tank.dims();
        TdSeakeepingResult {
            backend: self.runtime().backend().to_string(),
            precision: precision.to_string(),
            grid_dims: [nx, ny, nz],
            steps: cfg.steps,
            dt: cfg.dt,
            dof_mask,
            mass_kg,
            final_cg: cg,
            final_rpy_deg: [
                rpy_rad[0].to_degrees(),
                rpy_rad[1].to_degrees(),
                rpy_rad[2].to_degrees(),
            ],
            final_vel: vel,
            final_omega: omega,
            mean_force_n,
            mean_moment_nm,
            mean_mot_sq,
            mean_acc_sq,
            rms_heave_m: mean_mot_sq[0].max(0.0).sqrt(),
            rms_roll_deg: mean_mot_sq[1].max(0.0).sqrt().to_degrees(),
            rms_pitch_deg: mean_mot_sq[2].max(0.0).sqrt().to_degrees(),
            rms_az_mps2: mean_acc_sq[2].max(0.0).sqrt(),
            mean_surge_resistance_n: -mean_force_n[0],
            limit_hits,
        }
    }

    /// Runs an in-kernel `Solver.evolve` 6-DOF time-domain seakeeping rollout (`f64` or native `f32`).
    pub fn eval_evolve(
        &self,
        tank: &TankGridSpec,
        brick: &SdfBrickArtifact,
        rigid: &TdRigidSpec,
        waves: &[TdWaveSpec],
        cfg: &TdSeakeepingConfig,
    ) -> Result<TdSeakeepingResult, String> {
        let (mass, ib) = self.resolve_mass_and_inertia(tank, brick, rigid, cfg)?;
        let (nx, ny, nz) = tank.dims();
        let rt = self.runtime();
        let wave_list: Vec<TdWaveSpec> = if waves.is_empty() {
            vec![TdWaveSpec::default()]
        } else {
            waves.to_vec()
        };
        let has_waves = wave_list.iter().any(|w| w.amp_m.abs() > 0.0);
        let wave_scale = if has_waves { 1.0 } else { 0.0 };
        let q0 = euler_zyx_to_quat(rigid.rpy0_rad);

        if cfg.use_f32 {
            let grid_buf = rt
                .buffer_from_slice(&pack_grid_cells_td_f32(tank))
                .map_err(|e| e.to_string())?;
            let (fs_cells, wsig) = pack_fs_cells_td_f32(tank)?;
            let fs_buf = rt.buffer_from_slice(&fs_cells).map_err(|e| e.to_string())?;
            let comps64: Vec<_> = wave_list
                .iter()
                .map(|w| w.to_comp_f64(tank.h_depth, cfg.grav))
                .collect();
            let comps32: Vec<_> = wave_list
                .iter()
                .map(|w| w.to_comp_f32(tank.h_depth, cfg.grav))
                .collect();
            let u0_64 = build_initial_u0_f64(tank, &comps64, cfg.grav, cfg.superpose_waves && has_waves);
            let u0_32: Vec<_> = u0_64
                .into_iter()
                .map(|c| td::Complex {
                    re: c.re as f32,
                    im: c.im as f32,
                })
                .collect();
            let u0_buf = rt.buffer_from_slice(&u0_32).map_err(|e| e.to_string())?;
            let waves_buf = rt.buffer_from_slice(&comps32).map_err(|e| e.to_string())?;
            let (pool, slots, coarse) = self.upload_brick_f32(brick)?;
            let rig0 = td::Rigid6State_lay_F32 {
                cg: td::Vec3 {
                    x: rigid.cg0[0] as f32,
                    y: rigid.cg0[1] as f32,
                    z: rigid.cg0[2] as f32,
                },
                quat: td::Quat2x2 {
                    wx: td::Complex { re: q0[0] as f32, im: q0[1] as f32 },
                    yz: td::Complex { re: q0[2] as f32, im: q0[3] as f32 },
                },
                vel: td::Vec3 {
                    x: rigid.vel0[0] as f32,
                    y: rigid.vel0[1] as f32,
                    z: rigid.vel0[2] as f32,
                },
                omega: td::Vec3 {
                    x: rigid.omega0[0] as f32,
                    y: rigid.omega0[1] as f32,
                    z: rigid.omega0[2] as f32,
                },
                accEff: td::Vec3::default(),
                alphaBEff: td::Vec3::default(),
                limitHits: 0,
            };
            let phys = td::HwTdPhysCfg_lay_F32 {
                h: tank.h_depth as f32,
                rho: cfg.rho as f32,
                grav: cfg.grav as f32,
                uFrame: cfg.speed as f32,
                upwind: cfg.upwind as f32,
                waveScale: wave_scale as f32,
                tFade: cfg.t_fade as f32,
                pcgMaxIt: cfg.pcg_max_it,
            };
            let rcfg = td::Rigid6Cfg_lay_F32 {
                mass: mass as f32,
                inertiaB: td::Vec3 {
                    x: ib[0] as f32,
                    y: ib[1] as f32,
                    z: ib[2] as f32,
                },
                gravity: cfg.grav as f32,
                gammaRelax: 1.0,
                omegaMoor: rigid.omega_moor as f32,
                fTare: td::Vec3 {
                    x: rigid.f_tare[0] as f32,
                    y: rigid.f_tare[1] as f32,
                    z: rigid.f_tare[2] as f32,
                },
                mTare: td::Vec3 {
                    x: rigid.m_tare[0] as f32,
                    y: rigid.m_tare[1] as f32,
                    z: rigid.m_tare[2] as f32,
                },
                posLim: td::Vec3 {
                    x: rigid.pos_lim[0] as f32,
                    y: rigid.pos_lim[1] as f32,
                    z: rigid.pos_lim[2] as f32,
                },
                cgRef: rig0.cg,
                dofMask: rigid.dof_mask,
            };
            let out = self
                .kernels
                .hw_grad_td_evolve_f32(
                    &grid_buf,
                    &fs_buf,
                    &u0_buf,
                    rig0,
                    0.0,
                    pack_wsig_f32(wsig),
                    pack_dims3(nx, ny, nz),
                    cfg.dt as f32,
                    cfg.steps as i32,
                    cfg.avg_start_step as i32,
                    phys,
                    cfg.pcg_tol.max(1.0e-6),
                    &waves_buf,
                    rcfg,
                    &pool,
                    &slots,
                    &coarse,
                    brick_dims_td(brick),
                    brick_geom_td_f32(brick),
                    td::Vec3 {
                        x: rigid.pivot[0] as f32,
                        y: rigid.pivot[1] as f32,
                        z: rigid.pivot[2] as f32,
                    },
                    rigid.demihull_offset as f32,
                )
                .map_err(|e| e.to_string())?;
            Ok(self.build_result(
                "f32",
                tank,
                cfg,
                rigid.dof_mask,
                mass,
                [out.cg.x as f64, out.cg.y as f64, out.cg.z as f64],
                [out.rpy.x as f64, out.rpy.y as f64, out.rpy.z as f64],
                [out.vel.x as f64, out.vel.y as f64, out.vel.z as f64],
                [out.omega.x as f64, out.omega.y as f64, out.omega.z as f64],
                [
                    out.meanForce.x as f64,
                    out.meanForce.y as f64,
                    out.meanForce.z as f64,
                ],
                [
                    out.meanMoment.x as f64,
                    out.meanMoment.y as f64,
                    out.meanMoment.z as f64,
                ],
                [
                    out.meanMotSq.x as f64,
                    out.meanMotSq.y as f64,
                    out.meanMotSq.z as f64,
                ],
                [
                    out.meanAccSq.x as f64,
                    out.meanAccSq.y as f64,
                    out.meanAccSq.z as f64,
                ],
                out.limitHits,
            ))
        } else {
            let grid_buf = rt
                .buffer_from_slice(&pack_grid_cells_td_f64(tank))
                .map_err(|e| e.to_string())?;
            let (fs_cells, wsig) = pack_fs_cells_td_f64(tank)?;
            let fs_buf = rt.buffer_from_slice(&fs_cells).map_err(|e| e.to_string())?;
            let comps64: Vec<_> = wave_list
                .iter()
                .map(|w| w.to_comp_f64(tank.h_depth, cfg.grav))
                .collect();
            let u0 = build_initial_u0_f64(tank, &comps64, cfg.grav, cfg.superpose_waves && has_waves);
            let u0_buf = rt.buffer_from_slice(&u0).map_err(|e| e.to_string())?;
            let waves_buf = rt.buffer_from_slice(&comps64).map_err(|e| e.to_string())?;
            let (pool, slots, coarse) = self.upload_brick_f64(brick)?;
            let rig0 = td::Rigid6State_lay_F64 {
                cg: td::Vec3_F64 {
                    x: rigid.cg0[0],
                    y: rigid.cg0[1],
                    z: rigid.cg0[2],
                },
                quat: td::Quat2x2_F64 {
                    wx: td::Complex_F64 { re: q0[0], im: q0[1] },
                    yz: td::Complex_F64 { re: q0[2], im: q0[3] },
                },
                vel: td::Vec3_F64 {
                    x: rigid.vel0[0],
                    y: rigid.vel0[1],
                    z: rigid.vel0[2],
                },
                omega: td::Vec3_F64 {
                    x: rigid.omega0[0],
                    y: rigid.omega0[1],
                    z: rigid.omega0[2],
                },
                accEff: td::Vec3_F64::default(),
                alphaBEff: td::Vec3_F64::default(),
                limitHits: 0,
            };
            let phys = td::HwTdPhysCfg_lay_F64 {
                h: tank.h_depth,
                rho: cfg.rho,
                grav: cfg.grav,
                uFrame: cfg.speed,
                upwind: cfg.upwind,
                waveScale: wave_scale,
                tFade: cfg.t_fade,
                pcgMaxIt: cfg.pcg_max_it,
            };
            let rcfg = td::Rigid6Cfg_lay_F64 {
                mass,
                inertiaB: td::Vec3_F64 {
                    x: ib[0],
                    y: ib[1],
                    z: ib[2],
                },
                gravity: cfg.grav,
                gammaRelax: 1.0,
                omegaMoor: rigid.omega_moor,
                fTare: td::Vec3_F64 {
                    x: rigid.f_tare[0],
                    y: rigid.f_tare[1],
                    z: rigid.f_tare[2],
                },
                mTare: td::Vec3_F64 {
                    x: rigid.m_tare[0],
                    y: rigid.m_tare[1],
                    z: rigid.m_tare[2],
                },
                posLim: td::Vec3_F64 {
                    x: rigid.pos_lim[0],
                    y: rigid.pos_lim[1],
                    z: rigid.pos_lim[2],
                },
                cgRef: rig0.cg,
                dofMask: rigid.dof_mask,
            };
            let out = self
                .kernels
                .hw_grad_td_evolve_f64(
                    &grid_buf,
                    &fs_buf,
                    &u0_buf,
                    rig0,
                    0.0,
                    pack_wsig_f64(wsig),
                    pack_dims3(nx, ny, nz),
                    cfg.dt,
                    cfg.steps as i32,
                    cfg.avg_start_step as i32,
                    phys,
                    cfg.pcg_tol,
                    &waves_buf,
                    rcfg,
                    &pool,
                    &slots,
                    &coarse,
                    brick_dims_td(brick),
                    brick_geom_td_f64(brick),
                    td::Vec3_F64 {
                        x: rigid.pivot[0],
                        y: rigid.pivot[1],
                        z: rigid.pivot[2],
                    },
                    rigid.demihull_offset,
                )
                .map_err(|e| e.to_string())?;
            Ok(self.build_result(
                "f64",
                tank,
                cfg,
                rigid.dof_mask,
                mass,
                [out.cg.x, out.cg.y, out.cg.z],
                [out.rpy.x, out.rpy.y, out.rpy.z],
                [out.vel.x, out.vel.y, out.vel.z],
                [out.omega.x, out.omega.y, out.omega.z],
                [out.meanForce.x, out.meanForce.y, out.meanForce.z],
                [out.meanMoment.x, out.meanMoment.y, out.meanMoment.z],
                [out.meanMotSq.x, out.meanMotSq.y, out.meanMotSq.z],
                [out.meanAccSq.x, out.meanAccSq.y, out.meanAccSq.z],
                out.limitHits,
            ))
        }
    }

    /// Evaluates the Revolve `@grad` reverse-mode VJP wrt the two-level `SDFBrick` (`pool`, `coarse`).
    ///
    /// Note: when `rigid.mass_kg <= 0.0`, the initial calm-water cut-cell buoyancy mass (and
    /// auto-resolved inertia) is computed once before differentiation and held constant during
    /// the VJP (`∂J/∂SDF |_{M, I_b const}`). Pass an explicit `rigid.mass_kg > 0.0` (and
    /// `rigid.inertia_b`) when comparing against finite differences that perturb the SDF.
    pub fn eval_evolve_grad(
        &self,
        tank: &TankGridSpec,
        brick: &SdfBrickArtifact,
        rigid: &TdRigidSpec,
        waves: &[TdWaveSpec],
        cfg: &TdSeakeepingConfig,
        weights: &TdObjectiveWeights,
    ) -> Result<TdSeakeepingGradResult, String> {
        let (mass, ib) = self.resolve_mass_and_inertia(tank, brick, rigid, cfg)?;
        let (nx, ny, nz) = tank.dims();
        let rt = self.runtime();
        let wave_list: Vec<TdWaveSpec> = if waves.is_empty() {
            vec![TdWaveSpec::default()]
        } else {
            waves.to_vec()
        };
        let has_waves = wave_list.iter().any(|w| w.amp_m.abs() > 0.0);
        let wave_scale = if has_waves { 1.0 } else { 0.0 };
        let q0 = euler_zyx_to_quat(rigid.rpy0_rad);

        if cfg.use_f32 {
            let grid_buf = rt
                .buffer_from_slice(&pack_grid_cells_td_f32(tank))
                .map_err(|e| e.to_string())?;
            let (fs_cells, wsig) = pack_fs_cells_td_f32(tank)?;
            let fs_buf = rt.buffer_from_slice(&fs_cells).map_err(|e| e.to_string())?;
            let comps64: Vec<_> = wave_list
                .iter()
                .map(|w| w.to_comp_f64(tank.h_depth, cfg.grav))
                .collect();
            let comps32: Vec<_> = wave_list
                .iter()
                .map(|w| w.to_comp_f32(tank.h_depth, cfg.grav))
                .collect();
            let u0_64 = build_initial_u0_f64(tank, &comps64, cfg.grav, cfg.superpose_waves && has_waves);
            let u0_32: Vec<_> = u0_64
                .into_iter()
                .map(|c| td::Complex {
                    re: c.re as f32,
                    im: c.im as f32,
                })
                .collect();
            let u0_buf = rt.buffer_from_slice(&u0_32).map_err(|e| e.to_string())?;
            let waves_buf = rt.buffer_from_slice(&comps32).map_err(|e| e.to_string())?;
            let (pool, slots, coarse) = self.upload_brick_f32(brick)?;
            let rig0 = td::Rigid6State_lay_F32 {
                cg: td::Vec3 {
                    x: rigid.cg0[0] as f32,
                    y: rigid.cg0[1] as f32,
                    z: rigid.cg0[2] as f32,
                },
                quat: td::Quat2x2 {
                    wx: td::Complex { re: q0[0] as f32, im: q0[1] as f32 },
                    yz: td::Complex { re: q0[2] as f32, im: q0[3] as f32 },
                },
                vel: td::Vec3 {
                    x: rigid.vel0[0] as f32,
                    y: rigid.vel0[1] as f32,
                    z: rigid.vel0[2] as f32,
                },
                omega: td::Vec3 {
                    x: rigid.omega0[0] as f32,
                    y: rigid.omega0[1] as f32,
                    z: rigid.omega0[2] as f32,
                },
                accEff: td::Vec3::default(),
                alphaBEff: td::Vec3::default(),
                limitHits: 0,
            };
            let phys = td::HwTdPhysCfg_lay_F32 {
                h: tank.h_depth as f32,
                rho: cfg.rho as f32,
                grav: cfg.grav as f32,
                uFrame: cfg.speed as f32,
                upwind: cfg.upwind as f32,
                waveScale: wave_scale as f32,
                tFade: cfg.t_fade as f32,
                pcgMaxIt: cfg.pcg_max_it,
            };
            let rcfg = td::Rigid6Cfg_lay_F32 {
                mass: mass as f32,
                inertiaB: td::Vec3 {
                    x: ib[0] as f32,
                    y: ib[1] as f32,
                    z: ib[2] as f32,
                },
                gravity: cfg.grav as f32,
                gammaRelax: 1.0,
                omegaMoor: rigid.omega_moor as f32,
                fTare: td::Vec3 {
                    x: rigid.f_tare[0] as f32,
                    y: rigid.f_tare[1] as f32,
                    z: rigid.f_tare[2] as f32,
                },
                mTare: td::Vec3 {
                    x: rigid.m_tare[0] as f32,
                    y: rigid.m_tare[1] as f32,
                    z: rigid.m_tare[2] as f32,
                },
                posLim: td::Vec3 {
                    x: rigid.pos_lim[0] as f32,
                    y: rigid.pos_lim[1] as f32,
                    z: rigid.pos_lim[2] as f32,
                },
                cgRef: rig0.cg,
                dofMask: rigid.dof_mask,
            };
            let d_out = td::HwTdEvolveOutF32__Cot {
                meanForce: td::Vec3 {
                    x: weights.w_mean_fx as f32,
                    y: weights.w_mean_fy as f32,
                    z: weights.w_mean_fz as f32,
                },
                meanMotSq: td::Vec3 {
                    x: weights.w_mean_heave_sq as f32,
                    y: weights.w_mean_roll_sq as f32,
                    z: weights.w_mean_pitch_sq as f32,
                },
                meanAccSq: td::Vec3 {
                    x: 0.0,
                    y: 0.0,
                    z: weights.w_mean_az_sq as f32,
                },
                ..td::HwTdEvolveOutF32__Cot::default()
            };
            let (out, grad) = self
                .kernels
                .hw_grad_td_evolve_f32_vjp(
                    &grid_buf,
                    &fs_buf,
                    &u0_buf,
                    rig0,
                    0.0,
                    pack_wsig_f32(wsig),
                    pack_dims3(nx, ny, nz),
                    cfg.dt as f32,
                    cfg.steps as i32,
                    cfg.avg_start_step as i32,
                    phys,
                    cfg.pcg_tol.max(1.0e-6),
                    &waves_buf,
                    rcfg,
                    &pool,
                    &slots,
                    &coarse,
                    brick_dims_td(brick),
                    brick_geom_td_f32(brick),
                    td::Vec3 {
                        x: rigid.pivot[0] as f32,
                        y: rigid.pivot[1] as f32,
                        z: rigid.pivot[2] as f32,
                    },
                    rigid.demihull_offset as f32,
                    d_out,
                )
                .map_err(|e| e.to_string())?;
            // Generated bindings map `pool` cotangent -> `grad.d_pcg_tol` and `coarse` cotangent -> `grad.d_waves`.
            let d_pool: Vec<f64> = grad.d_pcg_tol.to_vec().into_iter().map(|v| v as f64).collect();
            let d_coarse: Vec<f64> = grad.d_waves.to_vec().into_iter().map(|v| v as f64).collect();
            let d_pool_l2 = d_pool.iter().map(|v| v * v).sum::<f64>().sqrt();
            let d_coarse_l2 = d_coarse.iter().map(|v| v * v).sum::<f64>().sqrt();
            let eval = self.build_result(
                "f32",
                tank,
                cfg,
                rigid.dof_mask,
                mass,
                [out.cg.x as f64, out.cg.y as f64, out.cg.z as f64],
                [out.rpy.x as f64, out.rpy.y as f64, out.rpy.z as f64],
                [out.vel.x as f64, out.vel.y as f64, out.vel.z as f64],
                [out.omega.x as f64, out.omega.y as f64, out.omega.z as f64],
                [
                    out.meanForce.x as f64,
                    out.meanForce.y as f64,
                    out.meanForce.z as f64,
                ],
                [
                    out.meanMoment.x as f64,
                    out.meanMoment.y as f64,
                    out.meanMoment.z as f64,
                ],
                [
                    out.meanMotSq.x as f64,
                    out.meanMotSq.y as f64,
                    out.meanMotSq.z as f64,
                ],
                [
                    out.meanAccSq.x as f64,
                    out.meanAccSq.y as f64,
                    out.meanAccSq.z as f64,
                ],
                out.limitHits,
            );
            let objective = weights.w_mean_fx * eval.mean_force_n[0]
                + weights.w_mean_fy * eval.mean_force_n[1]
                + weights.w_mean_fz * eval.mean_force_n[2]
                + weights.w_mean_heave_sq * eval.mean_mot_sq[0]
                + weights.w_mean_roll_sq * eval.mean_mot_sq[1]
                + weights.w_mean_pitch_sq * eval.mean_mot_sq[2]
                + weights.w_mean_az_sq * eval.mean_acc_sq[2];
            Ok(TdSeakeepingGradResult {
                eval,
                objective,
                d_pool_l2,
                d_coarse_l2,
                d_pool,
                d_coarse,
            })
        } else {
            let grid_buf = rt
                .buffer_from_slice(&pack_grid_cells_td_f64(tank))
                .map_err(|e| e.to_string())?;
            let (fs_cells, wsig) = pack_fs_cells_td_f64(tank)?;
            let fs_buf = rt.buffer_from_slice(&fs_cells).map_err(|e| e.to_string())?;
            let comps64: Vec<_> = wave_list
                .iter()
                .map(|w| w.to_comp_f64(tank.h_depth, cfg.grav))
                .collect();
            let u0 = build_initial_u0_f64(tank, &comps64, cfg.grav, cfg.superpose_waves && has_waves);
            let u0_buf = rt.buffer_from_slice(&u0).map_err(|e| e.to_string())?;
            let waves_buf = rt.buffer_from_slice(&comps64).map_err(|e| e.to_string())?;
            let (pool, slots, coarse) = self.upload_brick_f64(brick)?;
            let rig0 = td::Rigid6State_lay_F64 {
                cg: td::Vec3_F64 {
                    x: rigid.cg0[0],
                    y: rigid.cg0[1],
                    z: rigid.cg0[2],
                },
                quat: td::Quat2x2_F64 {
                    wx: td::Complex_F64 { re: q0[0], im: q0[1] },
                    yz: td::Complex_F64 { re: q0[2], im: q0[3] },
                },
                vel: td::Vec3_F64 {
                    x: rigid.vel0[0],
                    y: rigid.vel0[1],
                    z: rigid.vel0[2],
                },
                omega: td::Vec3_F64 {
                    x: rigid.omega0[0],
                    y: rigid.omega0[1],
                    z: rigid.omega0[2],
                },
                accEff: td::Vec3_F64::default(),
                alphaBEff: td::Vec3_F64::default(),
                limitHits: 0,
            };
            let phys = td::HwTdPhysCfg_lay_F64 {
                h: tank.h_depth,
                rho: cfg.rho,
                grav: cfg.grav,
                uFrame: cfg.speed,
                upwind: cfg.upwind,
                waveScale: wave_scale,
                tFade: cfg.t_fade,
                pcgMaxIt: cfg.pcg_max_it,
            };
            let rcfg = td::Rigid6Cfg_lay_F64 {
                mass,
                inertiaB: td::Vec3_F64 {
                    x: ib[0],
                    y: ib[1],
                    z: ib[2],
                },
                gravity: cfg.grav,
                gammaRelax: 1.0,
                omegaMoor: rigid.omega_moor,
                fTare: td::Vec3_F64 {
                    x: rigid.f_tare[0],
                    y: rigid.f_tare[1],
                    z: rigid.f_tare[2],
                },
                mTare: td::Vec3_F64 {
                    x: rigid.m_tare[0],
                    y: rigid.m_tare[1],
                    z: rigid.m_tare[2],
                },
                posLim: td::Vec3_F64 {
                    x: rigid.pos_lim[0],
                    y: rigid.pos_lim[1],
                    z: rigid.pos_lim[2],
                },
                cgRef: rig0.cg,
                dofMask: rigid.dof_mask,
            };
            let d_out = td::HwTdEvolveOut__Cot {
                meanForce: td::Vec3_F64 {
                    x: weights.w_mean_fx,
                    y: weights.w_mean_fy,
                    z: weights.w_mean_fz,
                },
                meanMotSq: td::Vec3_F64 {
                    x: weights.w_mean_heave_sq,
                    y: weights.w_mean_roll_sq,
                    z: weights.w_mean_pitch_sq,
                },
                meanAccSq: td::Vec3_F64 {
                    x: 0.0,
                    y: 0.0,
                    z: weights.w_mean_az_sq,
                },
                ..td::HwTdEvolveOut__Cot::default()
            };
            let (out, grad) = self
                .kernels
                .hw_grad_td_evolve_f64_vjp(
                    &grid_buf,
                    &fs_buf,
                    &u0_buf,
                    rig0,
                    0.0,
                    pack_wsig_f64(wsig),
                    pack_dims3(nx, ny, nz),
                    cfg.dt,
                    cfg.steps as i32,
                    cfg.avg_start_step as i32,
                    phys,
                    cfg.pcg_tol,
                    &waves_buf,
                    rcfg,
                    &pool,
                    &slots,
                    &coarse,
                    brick_dims_td(brick),
                    brick_geom_td_f64(brick),
                    td::Vec3_F64 {
                        x: rigid.pivot[0],
                        y: rigid.pivot[1],
                        z: rigid.pivot[2],
                    },
                    rigid.demihull_offset,
                    d_out,
                )
                .map_err(|e| e.to_string())?;
            let d_pool = grad.d_pcg_tol.to_vec();
            let d_coarse = grad.d_waves.to_vec();
            let d_pool_l2 = d_pool.iter().map(|v| v * v).sum::<f64>().sqrt();
            let d_coarse_l2 = d_coarse.iter().map(|v| v * v).sum::<f64>().sqrt();
            let eval = self.build_result(
                "f64",
                tank,
                cfg,
                rigid.dof_mask,
                mass,
                [out.cg.x, out.cg.y, out.cg.z],
                [out.rpy.x, out.rpy.y, out.rpy.z],
                [out.vel.x, out.vel.y, out.vel.z],
                [out.omega.x, out.omega.y, out.omega.z],
                [out.meanForce.x, out.meanForce.y, out.meanForce.z],
                [out.meanMoment.x, out.meanMoment.y, out.meanMoment.z],
                [out.meanMotSq.x, out.meanMotSq.y, out.meanMotSq.z],
                [out.meanAccSq.x, out.meanAccSq.y, out.meanAccSq.z],
                out.limitHits,
            );
            let objective = weights.w_mean_fx * eval.mean_force_n[0]
                + weights.w_mean_fy * eval.mean_force_n[1]
                + weights.w_mean_fz * eval.mean_force_n[2]
                + weights.w_mean_heave_sq * eval.mean_mot_sq[0]
                + weights.w_mean_roll_sq * eval.mean_mot_sq[1]
                + weights.w_mean_pitch_sq * eval.mean_mot_sq[2]
                + weights.w_mean_az_sq * eval.mean_acc_sq[2];
            Ok(TdSeakeepingGradResult {
                eval,
                objective,
                d_pool_l2,
                d_coarse_l2,
                d_pool,
                d_coarse,
            })
        }
    }

    /// Streams step-by-step coupled 6-DOF time history via `hw_grad_td_step_{f64,f32}` (selected
    /// by `cfg.use_f32`), returning both the summary result and a [`TableArtifact`] suitable for
    /// plotting or JSON/CSV export.
    pub fn rollout_timeseries(
        &self,
        tank: &TankGridSpec,
        brick: &SdfBrickArtifact,
        rigid: &TdRigidSpec,
        waves: &[TdWaveSpec],
        cfg: &TdSeakeepingConfig,
    ) -> Result<(TdSeakeepingResult, TableArtifact), String> {
        let (mass, ib) = self.resolve_mass_and_inertia(tank, brick, rigid, cfg)?;
        let (nx, ny, nz) = tank.dims();
        let rt = self.runtime();
        let wave_list: Vec<TdWaveSpec> = if waves.is_empty() {
            vec![TdWaveSpec::default()]
        } else {
            waves.to_vec()
        };
        let has_waves = wave_list.iter().any(|w| w.amp_m.abs() > 0.0);
        let wave_scale = if has_waves { 1.0 } else { 0.0 };
        let q0 = euler_zyx_to_quat(rigid.rpy0_rad);

        let mut sum_f = [0.0; 3];
        let mut sum_m = [0.0; 3];
        let mut sum_mot_sq = [0.0; 3];
        let mut sum_acc_sq = [0.0; 3];
        let mut rows = Vec::with_capacity(cfg.steps);
        let bdims = brick_dims_td(brick);
        let dims_t = pack_dims3(nx, ny, nz);

        let (precision, final_cg, rpy_end_deg, final_vel, final_omega, limit_hits) = if cfg.use_f32
        {
            let grid_buf = rt
                .buffer_from_slice(&pack_grid_cells_td_f32(tank))
                .map_err(|e| e.to_string())?;
            let (fs_cells, wsig) = pack_fs_cells_td_f32(tank)?;
            let fs_buf = rt.buffer_from_slice(&fs_cells).map_err(|e| e.to_string())?;
            let comps64: Vec<_> = wave_list
                .iter()
                .map(|w| w.to_comp_f64(tank.h_depth, cfg.grav))
                .collect();
            let comps32: Vec<_> = wave_list
                .iter()
                .map(|w| w.to_comp_f32(tank.h_depth, cfg.grav))
                .collect();
            let u0_64 =
                build_initial_u0_f64(tank, &comps64, cfg.grav, cfg.superpose_waves && has_waves);
            let u0_32: Vec<_> = u0_64
                .into_iter()
                .map(|c| td::Complex {
                    re: c.re as f32,
                    im: c.im as f32,
                })
                .collect();
            let mut u_buf = rt.buffer_from_slice(&u0_32).map_err(|e| e.to_string())?;
            let waves_buf = rt.buffer_from_slice(&comps32).map_err(|e| e.to_string())?;
            let (pool, slots, coarse) = self.upload_brick_f32(brick)?;

            let mut rig = td::Rigid6State_lay_F32 {
                cg: td::Vec3 {
                    x: rigid.cg0[0] as f32,
                    y: rigid.cg0[1] as f32,
                    z: rigid.cg0[2] as f32,
                },
                quat: td::Quat2x2 {
                    wx: td::Complex {
                        re: q0[0] as f32,
                        im: q0[1] as f32,
                    },
                    yz: td::Complex {
                        re: q0[2] as f32,
                        im: q0[3] as f32,
                    },
                },
                vel: td::Vec3 {
                    x: rigid.vel0[0] as f32,
                    y: rigid.vel0[1] as f32,
                    z: rigid.vel0[2] as f32,
                },
                omega: td::Vec3 {
                    x: rigid.omega0[0] as f32,
                    y: rigid.omega0[1] as f32,
                    z: rigid.omega0[2] as f32,
                },
                accEff: td::Vec3::default(),
                alphaBEff: td::Vec3::default(),
                limitHits: 0,
            };
            let phys = td::HwTdPhysCfg_lay_F32 {
                h: tank.h_depth as f32,
                rho: cfg.rho as f32,
                grav: cfg.grav as f32,
                uFrame: cfg.speed as f32,
                upwind: cfg.upwind as f32,
                waveScale: wave_scale as f32,
                tFade: cfg.t_fade as f32,
                pcgMaxIt: cfg.pcg_max_it,
            };
            let rcfg = td::Rigid6Cfg_lay_F32 {
                mass: mass as f32,
                inertiaB: td::Vec3 {
                    x: ib[0] as f32,
                    y: ib[1] as f32,
                    z: ib[2] as f32,
                },
                gravity: cfg.grav as f32,
                gammaRelax: 1.0,
                omegaMoor: rigid.omega_moor as f32,
                fTare: td::Vec3 {
                    x: rigid.f_tare[0] as f32,
                    y: rigid.f_tare[1] as f32,
                    z: rigid.f_tare[2] as f32,
                },
                mTare: td::Vec3 {
                    x: rigid.m_tare[0] as f32,
                    y: rigid.m_tare[1] as f32,
                    z: rigid.m_tare[2] as f32,
                },
                posLim: td::Vec3 {
                    x: rigid.pos_lim[0] as f32,
                    y: rigid.pos_lim[1] as f32,
                    z: rigid.pos_lim[2] as f32,
                },
                cgRef: rig.cg,
                dofMask: rigid.dof_mask,
            };

            let mut t_cur = 0.0_f32;
            let bgeom = brick_geom_td_f32(brick);
            let pivot = td::Vec3 {
                x: rigid.pivot[0] as f32,
                y: rigid.pivot[1] as f32,
                z: rigid.pivot[2] as f32,
            };
            let wsig_t = pack_wsig_f32(wsig);
            let pcg_tol = cfg.pcg_tol.max(1.0e-6);

            for step in 0..cfg.steps {
                let (u_next, rig_next, t_next, f_step, m_step) = self
                    .kernels
                    .hw_grad_td_step_f32(
                        &grid_buf,
                        &fs_buf,
                        &u_buf,
                        rig,
                        t_cur,
                        wsig_t,
                        dims_t,
                        cfg.dt as f32,
                        phys,
                        pcg_tol,
                        &waves_buf,
                        rcfg,
                        &pool,
                        &slots,
                        &coarse,
                        bdims,
                        bgeom,
                        pivot,
                        rigid.demihull_offset as f32,
                    )
                    .map_err(|e| e.to_string())?;
                u_buf = u_next;
                rig = rig_next;
                t_cur = t_next;
                let rpy_deg = quat_to_euler_zyx_deg([
                    rig.quat.wx.re as f64,
                    rig.quat.wx.im as f64,
                    rig.quat.yz.re as f64,
                    rig.quat.yz.im as f64,
                ]);
                if step >= cfg.avg_start_step {
                    sum_f[0] += f_step.x as f64;
                    sum_f[1] += f_step.y as f64;
                    sum_f[2] += f_step.z as f64;
                    sum_m[0] += m_step.x as f64;
                    sum_m[1] += m_step.y as f64;
                    sum_m[2] += m_step.z as f64;
                    let dh = (rig.cg.z as f64) - rigid.cg0[2];
                    sum_mot_sq[0] += dh * dh;
                    sum_mot_sq[1] += rpy_deg[0].to_radians().powi(2);
                    sum_mot_sq[2] += rpy_deg[1].to_radians().powi(2);
                    let ax = rig.accEff.x as f64;
                    let ay = rig.accEff.y as f64;
                    let az = rig.accEff.z as f64;
                    sum_acc_sq[0] += ax * ax;
                    sum_acc_sq[1] += ay * ay;
                    sum_acc_sq[2] += az * az;
                }
                rows.push(vec![
                    t_cur as f64,
                    rig.cg.x as f64,
                    rig.cg.y as f64,
                    rig.cg.z as f64,
                    rpy_deg[0],
                    rpy_deg[1],
                    rpy_deg[2],
                    f_step.x as f64,
                    f_step.y as f64,
                    f_step.z as f64,
                    m_step.x as f64,
                    m_step.y as f64,
                    m_step.z as f64,
                ]);
            }
            let rpy_end = quat_to_euler_zyx_deg([
                rig.quat.wx.re as f64,
                rig.quat.wx.im as f64,
                rig.quat.yz.re as f64,
                rig.quat.yz.im as f64,
            ]);
            (
                "f32",
                [rig.cg.x as f64, rig.cg.y as f64, rig.cg.z as f64],
                rpy_end,
                [rig.vel.x as f64, rig.vel.y as f64, rig.vel.z as f64],
                [rig.omega.x as f64, rig.omega.y as f64, rig.omega.z as f64],
                rig.limitHits,
            )
        } else {
            let grid_buf = rt
                .buffer_from_slice(&pack_grid_cells_td_f64(tank))
                .map_err(|e| e.to_string())?;
            let (fs_cells, wsig) = pack_fs_cells_td_f64(tank)?;
            let fs_buf = rt.buffer_from_slice(&fs_cells).map_err(|e| e.to_string())?;
            let comps64: Vec<_> = wave_list
                .iter()
                .map(|w| w.to_comp_f64(tank.h_depth, cfg.grav))
                .collect();
            let mut u_buf = rt
                .buffer_from_slice(&build_initial_u0_f64(
                    tank,
                    &comps64,
                    cfg.grav,
                    cfg.superpose_waves && has_waves,
                ))
                .map_err(|e| e.to_string())?;
            let waves_buf = rt.buffer_from_slice(&comps64).map_err(|e| e.to_string())?;
            let (pool, slots, coarse) = self.upload_brick_f64(brick)?;

            let mut rig = td::Rigid6State_lay_F64 {
                cg: td::Vec3_F64 {
                    x: rigid.cg0[0],
                    y: rigid.cg0[1],
                    z: rigid.cg0[2],
                },
                quat: td::Quat2x2_F64 {
                    wx: td::Complex_F64 { re: q0[0], im: q0[1] },
                    yz: td::Complex_F64 { re: q0[2], im: q0[3] },
                },
                vel: td::Vec3_F64 {
                    x: rigid.vel0[0],
                    y: rigid.vel0[1],
                    z: rigid.vel0[2],
                },
                omega: td::Vec3_F64 {
                    x: rigid.omega0[0],
                    y: rigid.omega0[1],
                    z: rigid.omega0[2],
                },
                accEff: td::Vec3_F64::default(),
                alphaBEff: td::Vec3_F64::default(),
                limitHits: 0,
            };
            let phys = td::HwTdPhysCfg_lay_F64 {
                h: tank.h_depth,
                rho: cfg.rho,
                grav: cfg.grav,
                uFrame: cfg.speed,
                upwind: cfg.upwind,
                waveScale: wave_scale,
                tFade: cfg.t_fade,
                pcgMaxIt: cfg.pcg_max_it,
            };
            let rcfg = td::Rigid6Cfg_lay_F64 {
                mass,
                inertiaB: td::Vec3_F64 {
                    x: ib[0],
                    y: ib[1],
                    z: ib[2],
                },
                gravity: cfg.grav,
                gammaRelax: 1.0,
                omegaMoor: rigid.omega_moor,
                fTare: td::Vec3_F64 {
                    x: rigid.f_tare[0],
                    y: rigid.f_tare[1],
                    z: rigid.f_tare[2],
                },
                mTare: td::Vec3_F64 {
                    x: rigid.m_tare[0],
                    y: rigid.m_tare[1],
                    z: rigid.m_tare[2],
                },
                posLim: td::Vec3_F64 {
                    x: rigid.pos_lim[0],
                    y: rigid.pos_lim[1],
                    z: rigid.pos_lim[2],
                },
                cgRef: rig.cg,
                dofMask: rigid.dof_mask,
            };

            let mut t_cur = 0.0;
            let bgeom = brick_geom_td_f64(brick);
            let pivot = td::Vec3_F64 {
                x: rigid.pivot[0],
                y: rigid.pivot[1],
                z: rigid.pivot[2],
            };
            let wsig_t = pack_wsig_f64(wsig);

            for step in 0..cfg.steps {
                let (u_next, rig_next, t_next, f_step, m_step) = self
                    .kernels
                    .hw_grad_td_step_f64(
                        &grid_buf,
                        &fs_buf,
                        &u_buf,
                        rig,
                        t_cur,
                        wsig_t,
                        dims_t,
                        cfg.dt,
                        phys,
                        cfg.pcg_tol,
                        &waves_buf,
                        rcfg,
                        &pool,
                        &slots,
                        &coarse,
                        bdims,
                        bgeom,
                        pivot,
                        rigid.demihull_offset,
                    )
                    .map_err(|e| e.to_string())?;
                u_buf = u_next;
                rig = rig_next;
                t_cur = t_next;
                let rpy_deg = quat_to_euler_zyx_deg([
                    rig.quat.wx.re,
                    rig.quat.wx.im,
                    rig.quat.yz.re,
                    rig.quat.yz.im,
                ]);
                if step >= cfg.avg_start_step {
                    sum_f[0] += f_step.x;
                    sum_f[1] += f_step.y;
                    sum_f[2] += f_step.z;
                    sum_m[0] += m_step.x;
                    sum_m[1] += m_step.y;
                    sum_m[2] += m_step.z;
                    let dh = rig.cg.z - rigid.cg0[2];
                    sum_mot_sq[0] += dh * dh;
                    sum_mot_sq[1] += rpy_deg[0].to_radians().powi(2);
                    sum_mot_sq[2] += rpy_deg[1].to_radians().powi(2);
                    sum_acc_sq[0] += rig.accEff.x * rig.accEff.x;
                    sum_acc_sq[1] += rig.accEff.y * rig.accEff.y;
                    sum_acc_sq[2] += rig.accEff.z * rig.accEff.z;
                }
                rows.push(vec![
                    t_cur,
                    rig.cg.x,
                    rig.cg.y,
                    rig.cg.z,
                    rpy_deg[0],
                    rpy_deg[1],
                    rpy_deg[2],
                    f_step.x,
                    f_step.y,
                    f_step.z,
                    m_step.x,
                    m_step.y,
                    m_step.z,
                ]);
            }
            let rpy_end = quat_to_euler_zyx_deg([
                rig.quat.wx.re,
                rig.quat.wx.im,
                rig.quat.yz.re,
                rig.quat.yz.im,
            ]);
            (
                "f64",
                [rig.cg.x, rig.cg.y, rig.cg.z],
                rpy_end,
                [rig.vel.x, rig.vel.y, rig.vel.z],
                [rig.omega.x, rig.omega.y, rig.omega.z],
                rig.limitHits,
            )
        };

        let inv_avg = 1.0 / (cfg.steps.saturating_sub(cfg.avg_start_step).max(1) as f64);
        let res = self.build_result(
            precision,
            tank,
            cfg,
            rigid.dof_mask,
            mass,
            final_cg,
            [
                rpy_end_deg[0].to_radians(),
                rpy_end_deg[1].to_radians(),
                rpy_end_deg[2].to_radians(),
            ],
            final_vel,
            final_omega,
            [sum_f[0] * inv_avg, sum_f[1] * inv_avg, sum_f[2] * inv_avg],
            [sum_m[0] * inv_avg, sum_m[1] * inv_avg, sum_m[2] * inv_avg],
            [
                sum_mot_sq[0] * inv_avg,
                sum_mot_sq[1] * inv_avg,
                sum_mot_sq[2] * inv_avg,
            ],
            [
                sum_acc_sq[0] * inv_avg,
                sum_acc_sq[1] * inv_avg,
                sum_acc_sq[2] * inv_avg,
            ],
            limit_hits,
        );
        let mut summary = BTreeMap::new();
        summary.insert("mass_kg".into(), mass);
        summary.insert("speed_mps".into(), cfg.speed);
        summary.insert("dof_mask".into(), rigid.dof_mask as f64);
        summary.insert("rms_heave_m".into(), res.rms_heave_m);
        summary.insert("rms_roll_deg".into(), res.rms_roll_deg);
        summary.insert("rms_pitch_deg".into(), res.rms_pitch_deg);
        summary.insert("mean_surge_resistance_n".into(), res.mean_surge_resistance_n);
        let table = TableArtifact {
            title: "HullWave Time-Domain 6-DOF Seakeeping Timeseries".to_string(),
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
        Ok((res, table))
    }
}
