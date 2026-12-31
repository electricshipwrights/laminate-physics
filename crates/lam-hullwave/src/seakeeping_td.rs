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

macro_rules! impl_td_precision {
    (
        $prec_str:literal,
        $scalar:ty,
        $vec3:ident,
        $cplx:ident,
        $quat:ident,
        $grid_cell:ty,
        $fs_cell:ty,
        $wave_comp:ty,
        $rig_ty:ident,
        $phys_ty:ident,
        $rcfg_ty:ident,
        $wsig_ty:ty,
        $bgeom_ty:ty,
        $cot_ty:ident,
        $prep_ty:ident,
        $pack_grid:ident,
        $pack_fs:ident,
        $pack_wsig:ident,
        $brick_geom:ident,
        $to_comp:ident,
        $step_fn:ident,
        $evolve_fn:ident,
        $vjp_fn:ident,
        $probe_fn:ident,
        $evolve_wrap:ident,
        $grad_wrap:ident,
        $rollout_wrap:ident,
        $tol_adjust:expr
    ) => {
        struct $prep_ty {
            grid_buf: Buffer<$grid_cell>,
            fs_buf: Buffer<$fs_cell>,
            u0_buf: Buffer<td::$cplx>,
            waves_buf: Buffer<$wave_comp>,
            pool: Buffer<$scalar>,
            slots: Buffer<i32>,
            coarse: Buffer<$scalar>,
            rig0: td::$rig_ty,
            phys: td::$phys_ty,
            rcfg: td::$rcfg_ty,
            wsig: $wsig_ty,
            dims: td::Tuple2_5,
            bdims: td::SdfTwoLevelDims,
            bgeom: $bgeom_ty,
            pivot: td::$vec3,
            pcg_tol: f64,
        }

        impl $prep_ty {
            #[inline]
            fn v3(a: [f64; 3]) -> td::$vec3 {
                td::$vec3 {
                    x: a[0] as $scalar,
                    y: a[1] as $scalar,
                    z: a[2] as $scalar,
                }
            }

            fn build(
                rt: &Runtime,
                tank: &TankGridSpec,
                brick: &SdfBrickArtifact,
                rigid: &TdRigidSpec,
                waves: &[TdWaveSpec],
                cfg: &TdSeakeepingConfig,
                mass: f64,
                ib: [f64; 3],
                buoyancy_probe: bool,
            ) -> Result<Self, String> {
                let (nx, ny, nz) = tank.dims();
                let q0 = euler_zyx_to_quat(rigid.rpy0_rad);
                let grid_buf = rt
                    .buffer_from_slice(&$pack_grid(tank))
                    .map_err(|e| e.to_string())?;
                let (fs_cells, wsig) = $pack_fs(tank)?;
                let fs_buf = rt.buffer_from_slice(&fs_cells).map_err(|e| e.to_string())?;

                let wave_list: Vec<TdWaveSpec> = if buoyancy_probe || waves.is_empty() {
                    vec![TdWaveSpec::default()]
                } else {
                    waves.to_vec()
                };
                let has_waves = !buoyancy_probe && wave_list.iter().any(|w| w.amp_m.abs() > 0.0);
                let wave_scale: $scalar = if has_waves { 1.0 } else { 0.0 };
                let comps64: Vec<_> = wave_list
                    .iter()
                    .map(|w| w.to_comp_f64(tank.h_depth, cfg.grav))
                    .collect();
                let comps: Vec<$wave_comp> = wave_list
                    .iter()
                    .map(|w| w.$to_comp(tank.h_depth, cfg.grav))
                    .collect();
                let u0: Vec<td::$cplx> = build_initial_u0_f64(
                    tank,
                    &comps64,
                    cfg.grav,
                    !buoyancy_probe && cfg.superpose_waves && has_waves,
                )
                .into_iter()
                .map(|c| td::$cplx {
                    re: c.re as $scalar,
                    im: c.im as $scalar,
                })
                .collect();
                let u0_buf = rt.buffer_from_slice(&u0).map_err(|e| e.to_string())?;
                let waves_buf = rt.buffer_from_slice(&comps).map_err(|e| e.to_string())?;

                let pool_vec: Vec<$scalar> = if brick.pool.is_empty() {
                    let e = brick.meta.block_size.max(4) + 2;
                    vec![0.0 as $scalar; e * e * e]
                } else {
                    brick.pool.iter().map(|&v| v as $scalar).collect()
                };
                let coarse_vec: Vec<$scalar> =
                    brick.coarse.iter().map(|&v| v as $scalar).collect();
                let pool = rt.buffer_from_slice(&pool_vec).map_err(|e| e.to_string())?;
                let slots = rt
                    .buffer_from_slice(&brick.slots)
                    .map_err(|e| e.to_string())?;
                let coarse = rt
                    .buffer_from_slice(&coarse_vec)
                    .map_err(|e| e.to_string())?;

                let cg = Self::v3(rigid.cg0);
                let rig0 = td::$rig_ty {
                    cg,
                    quat: td::$quat {
                        wx: td::$cplx {
                            re: q0[0] as $scalar,
                            im: q0[1] as $scalar,
                        },
                        yz: td::$cplx {
                            re: q0[2] as $scalar,
                            im: q0[3] as $scalar,
                        },
                    },
                    vel: if buoyancy_probe {
                        td::$vec3::default()
                    } else {
                        Self::v3(rigid.vel0)
                    },
                    omega: if buoyancy_probe {
                        td::$vec3::default()
                    } else {
                        Self::v3(rigid.omega0)
                    },
                    accEff: td::$vec3::default(),
                    alphaBEff: td::$vec3::default(),
                    limitHits: 0,
                };
                let phys = td::$phys_ty {
                    h: tank.h_depth as $scalar,
                    rho: cfg.rho as $scalar,
                    grav: cfg.grav as $scalar,
                    uFrame: if buoyancy_probe { 0.0 } else { cfg.speed as $scalar },
                    upwind: cfg.upwind as $scalar,
                    waveScale: wave_scale,
                    tFade: if buoyancy_probe { 0.0 } else { cfg.t_fade as $scalar },
                    pcgMaxIt: cfg.pcg_max_it,
                };
                let rcfg = td::$rcfg_ty {
                    mass: if buoyancy_probe { 1.0 } else { mass as $scalar },
                    inertiaB: if buoyancy_probe {
                        Self::v3([1.0, 1.0, 1.0])
                    } else {
                        Self::v3(ib)
                    },
                    gravity: cfg.grav as $scalar,
                    gammaRelax: 1.0,
                    omegaMoor: if buoyancy_probe { 0.0 } else { rigid.omega_moor as $scalar },
                    fTare: if buoyancy_probe {
                        td::$vec3::default()
                    } else {
                        Self::v3(rigid.f_tare)
                    },
                    mTare: if buoyancy_probe {
                        td::$vec3::default()
                    } else {
                        Self::v3(rigid.m_tare)
                    },
                    posLim: if buoyancy_probe {
                        Self::v3([1.0, 1.0, 1.0])
                    } else {
                        Self::v3(rigid.pos_lim)
                    },
                    cgRef: cg,
                    dofMask: if buoyancy_probe { 0 } else { rigid.dof_mask },
                };
                let tol_fn: fn(f64, bool) -> f64 = $tol_adjust;
                Ok(Self {
                    grid_buf,
                    fs_buf,
                    u0_buf,
                    waves_buf,
                    pool,
                    slots,
                    coarse,
                    rig0,
                    phys,
                    rcfg,
                    wsig: $pack_wsig(wsig),
                    dims: pack_dims3(nx, ny, nz),
                    bdims: brick_dims_td(brick),
                    bgeom: $brick_geom(brick),
                    pivot: Self::v3(rigid.pivot),
                    pcg_tol: tol_fn(cfg.pcg_tol, buoyancy_probe),
                })
            }
        }

        impl HullwaveTdSolver {
            fn $probe_fn(
                &self,
                tank: &TankGridSpec,
                brick: &SdfBrickArtifact,
                rigid: &TdRigidSpec,
                cfg: &TdSeakeepingConfig,
            ) -> Result<f64, String> {
                let p = $prep_ty::build(
                    self.runtime(),
                    tank,
                    brick,
                    rigid,
                    &[],
                    cfg,
                    1.0,
                    [1.0, 1.0, 1.0],
                    true,
                )?;
                let (_, _, _, force, _) = self
                    .kernels
                    .$step_fn(
                        &p.grid_buf,
                        &p.fs_buf,
                        &p.u0_buf,
                        p.rig0,
                        0.0,
                        p.wsig,
                        p.dims,
                        cfg.dt as $scalar,
                        p.phys,
                        p.pcg_tol,
                        &p.waves_buf,
                        p.rcfg,
                        &p.pool,
                        &p.slots,
                        &p.coarse,
                        p.bdims,
                        p.bgeom,
                        p.pivot,
                        rigid.demihull_offset as $scalar,
                    )
                    .map_err(|e| e.to_string())?;
                Ok(force.z as f64)
            }

            fn $evolve_wrap(
                &self,
                tank: &TankGridSpec,
                brick: &SdfBrickArtifact,
                rigid: &TdRigidSpec,
                waves: &[TdWaveSpec],
                cfg: &TdSeakeepingConfig,
                mass: f64,
                ib: [f64; 3],
            ) -> Result<TdSeakeepingResult, String> {
                let p = $prep_ty::build(
                    self.runtime(),
                    tank,
                    brick,
                    rigid,
                    waves,
                    cfg,
                    mass,
                    ib,
                    false,
                )?;
                let out = self
                    .kernels
                    .$evolve_fn(
                        &p.grid_buf,
                        &p.fs_buf,
                        &p.u0_buf,
                        p.rig0,
                        0.0,
                        p.wsig,
                        p.dims,
                        cfg.dt as $scalar,
                        cfg.steps as i32,
                        cfg.avg_start_step as i32,
                        p.phys,
                        p.pcg_tol,
                        &p.waves_buf,
                        p.rcfg,
                        &p.pool,
                        &p.slots,
                        &p.coarse,
                        p.bdims,
                        p.bgeom,
                        p.pivot,
                        rigid.demihull_offset as $scalar,
                    )
                    .map_err(|e| e.to_string())?;
                Ok(self.build_result(
                    $prec_str,
                    tank,
                    cfg,
                    rigid.dof_mask,
                    mass,
                    [out.cg.x as f64, out.cg.y as f64, out.cg.z as f64],
                    [out.rpy.x as f64, out.rpy.y as f64, out.rpy.z as f64],
                    [out.vel.x as f64, out.vel.y as f64, out.vel.z as f64],
                    [out.omega.x as f64, out.omega.y as f64, out.omega.z as f64],
                    [out.meanForce.x as f64, out.meanForce.y as f64, out.meanForce.z as f64],
                    [out.meanMoment.x as f64, out.meanMoment.y as f64, out.meanMoment.z as f64],
                    [out.meanMotSq.x as f64, out.meanMotSq.y as f64, out.meanMotSq.z as f64],
                    [out.meanAccSq.x as f64, out.meanAccSq.y as f64, out.meanAccSq.z as f64],
                    out.limitHits,
                ))
            }

            fn $grad_wrap(
                &self,
                tank: &TankGridSpec,
                brick: &SdfBrickArtifact,
                rigid: &TdRigidSpec,
                waves: &[TdWaveSpec],
                cfg: &TdSeakeepingConfig,
                weights: &TdObjectiveWeights,
                mass: f64,
                ib: [f64; 3],
            ) -> Result<TdSeakeepingGradResult, String> {
                let p = $prep_ty::build(
                    self.runtime(),
                    tank,
                    brick,
                    rigid,
                    waves,
                    cfg,
                    mass,
                    ib,
                    false,
                )?;
                let d_out = td::$cot_ty {
                    meanForce: $prep_ty::v3([weights.w_mean_fx, weights.w_mean_fy, weights.w_mean_fz]),
                    meanMotSq: $prep_ty::v3([
                        weights.w_mean_heave_sq,
                        weights.w_mean_roll_sq,
                        weights.w_mean_pitch_sq,
                    ]),
                    meanAccSq: $prep_ty::v3([0.0, 0.0, weights.w_mean_az_sq]),
                    ..td::$cot_ty::default()
                };
                let (out, grad) = self
                    .kernels
                    .$vjp_fn(
                        &p.grid_buf,
                        &p.fs_buf,
                        &p.u0_buf,
                        p.rig0,
                        0.0,
                        p.wsig,
                        p.dims,
                        cfg.dt as $scalar,
                        cfg.steps as i32,
                        cfg.avg_start_step as i32,
                        p.phys,
                        p.pcg_tol,
                        &p.waves_buf,
                        p.rcfg,
                        &p.pool,
                        &p.slots,
                        &p.coarse,
                        p.bdims,
                        p.bgeom,
                        p.pivot,
                        rigid.demihull_offset as $scalar,
                        d_out,
                    )
                    .map_err(|e| e.to_string())?;
                // Generated bindings map `pool` cotangent -> `grad.d_pcg_tol` and `coarse` cotangent -> `grad.d_waves`.
                let d_pool: Vec<f64> = grad.d_pcg_tol.to_vec().into_iter().map(|v| v as f64).collect();
                let d_coarse: Vec<f64> = grad.d_waves.to_vec().into_iter().map(|v| v as f64).collect();
                let d_pool_l2 = d_pool.iter().map(|v| v * v).sum::<f64>().sqrt();
                let d_coarse_l2 = d_coarse.iter().map(|v| v * v).sum::<f64>().sqrt();
                let eval = self.build_result(
                    $prec_str,
                    tank,
                    cfg,
                    rigid.dof_mask,
                    mass,
                    [out.cg.x as f64, out.cg.y as f64, out.cg.z as f64],
                    [out.rpy.x as f64, out.rpy.y as f64, out.rpy.z as f64],
                    [out.vel.x as f64, out.vel.y as f64, out.vel.z as f64],
                    [out.omega.x as f64, out.omega.y as f64, out.omega.z as f64],
                    [out.meanForce.x as f64, out.meanForce.y as f64, out.meanForce.z as f64],
                    [out.meanMoment.x as f64, out.meanMoment.y as f64, out.meanMoment.z as f64],
                    [out.meanMotSq.x as f64, out.meanMotSq.y as f64, out.meanMotSq.z as f64],
                    [out.meanAccSq.x as f64, out.meanAccSq.y as f64, out.meanAccSq.z as f64],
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

            fn $rollout_wrap(
                &self,
                tank: &TankGridSpec,
                brick: &SdfBrickArtifact,
                rigid: &TdRigidSpec,
                waves: &[TdWaveSpec],
                cfg: &TdSeakeepingConfig,
                mass: f64,
                ib: [f64; 3],
                sum_f: &mut [f64; 3],
                sum_m: &mut [f64; 3],
                sum_mot_sq: &mut [f64; 3],
                sum_acc_sq: &mut [f64; 3],
                rows: &mut Vec<Vec<f64>>,
            ) -> Result<(&'static str, [f64; 3], [f64; 3], [f64; 3], [f64; 3], i32), String> {
                let p = $prep_ty::build(
                    self.runtime(),
                    tank,
                    brick,
                    rigid,
                    waves,
                    cfg,
                    mass,
                    ib,
                    false,
                )?;
                let mut u_buf = p.u0_buf;
                let mut rig = p.rig0;
                let mut t_cur: $scalar = 0.0;
                for step in 0..cfg.steps {
                    let (u_next, rig_next, t_next, f_step, m_step) = self
                        .kernels
                        .$step_fn(
                            &p.grid_buf,
                            &p.fs_buf,
                            &u_buf,
                            rig,
                            t_cur,
                            p.wsig,
                            p.dims,
                            cfg.dt as $scalar,
                            p.phys,
                            p.pcg_tol,
                            &p.waves_buf,
                            p.rcfg,
                            &p.pool,
                            &p.slots,
                            &p.coarse,
                            p.bdims,
                            p.bgeom,
                            p.pivot,
                            rigid.demihull_offset as $scalar,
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
                Ok((
                    $prec_str,
                    [rig.cg.x as f64, rig.cg.y as f64, rig.cg.z as f64],
                    rpy_end,
                    [rig.vel.x as f64, rig.vel.y as f64, rig.vel.z as f64],
                    [rig.omega.x as f64, rig.omega.y as f64, rig.omega.z as f64],
                    rig.limitHits,
                ))
            }
        }
    };
}

impl_td_precision!(
    "f32",
    f32,
    Vec3,
    Complex,
    Quat2x2,
    td::HwgGridCell_lay_F32,
    td::HwgFsCell_lay_F32,
    td::HwTdWaveComp_lay_F32,
    Rigid6State_lay_F32,
    HwTdPhysCfg_lay_F32,
    Rigid6Cfg_lay_F32,
    td::Tuple2_7,
    td::SdfTwoLevelGeom_lay_F32,
    HwTdEvolveOutF32__Cot,
    TdPreparedF32,
    pack_grid_cells_td_f32,
    pack_fs_cells_td_f32,
    pack_wsig_f32,
    brick_geom_td_f32,
    to_comp_f32,
    hw_grad_td_step_f32,
    hw_grad_td_evolve_f32,
    hw_grad_td_evolve_f32_vjp,
    probe_buoyancy_fz_f32,
    eval_evolve_f32,
    eval_evolve_grad_f32,
    rollout_f32,
    |tol, _| tol.max(1.0e-6)
);

impl_td_precision!(
    "f64",
    f64,
    Vec3_F64,
    Complex_F64,
    Quat2x2_F64,
    td::HwgGridCell_lay_F64,
    td::HwgFsCell_lay_F64,
    td::HwTdWaveComp_lay_F64,
    Rigid6State_lay_F64,
    HwTdPhysCfg_lay_F64,
    Rigid6Cfg_lay_F64,
    td::Tuple2,
    td::SdfTwoLevelGeom_lay_F64,
    HwTdEvolveOut__Cot,
    TdPreparedF64,
    pack_grid_cells_td_f64,
    pack_fs_cells_td_f64,
    pack_wsig_f64,
    brick_geom_td_f64,
    to_comp_f64,
    hw_grad_td_step_f64,
    hw_grad_td_evolve_f64,
    hw_grad_td_evolve_f64_vjp,
    probe_buoyancy_fz_f64,
    eval_evolve_f64,
    eval_evolve_grad_f64,
    rollout_f64,
    |tol, probe| if probe { tol.min(1.0e-8) } else { tol }
);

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
            let fz0 = if cfg.use_f32 {
                self.probe_buoyancy_fz_f32(tank, brick, rigid, cfg)?
            } else {
                self.probe_buoyancy_fz_f64(tank, brick, rigid, cfg)?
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
        if cfg.use_f32 {
            self.eval_evolve_f32(tank, brick, rigid, waves, cfg, mass, ib)
        } else {
            self.eval_evolve_f64(tank, brick, rigid, waves, cfg, mass, ib)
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
        if cfg.use_f32 {
            self.eval_evolve_grad_f32(tank, brick, rigid, waves, cfg, weights, mass, ib)
        } else {
            self.eval_evolve_grad_f64(tank, brick, rigid, waves, cfg, weights, mass, ib)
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
        let mut sum_f = [0.0; 3];
        let mut sum_m = [0.0; 3];
        let mut sum_mot_sq = [0.0; 3];
        let mut sum_acc_sq = [0.0; 3];
        let mut rows = Vec::with_capacity(cfg.steps);
        let (precision, final_cg, rpy_end_deg, final_vel, final_omega, limit_hits) = if cfg.use_f32
        {
            self.rollout_f32(
                tank,
                brick,
                rigid,
                waves,
                cfg,
                mass,
                ib,
                &mut sum_f,
                &mut sum_m,
                &mut sum_mot_sq,
                &mut sum_acc_sq,
                &mut rows,
            )?
        } else {
            self.rollout_f64(
                tank,
                brick,
                rigid,
                waves,
                cfg,
                mass,
                ib,
                &mut sum_f,
                &mut sum_m,
                &mut sum_mot_sq,
                &mut sum_acc_sq,
                &mut rows,
            )?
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
