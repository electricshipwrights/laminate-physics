//! Differentiable 3D two-phase VOF + Brinkman cut-cell FSI & 6-DOF rigid-body seakeeping solver
//! (`lam_seakeeping/seakeeping_fsi_grad.lay`).
//!
//! Wraps `sk_evolve_two_level_fsi_{f64,f32}`, `sk_evolve_two_level_6dof_{f64,f32}`, and
//! host-streamable `sk_step_two_level_6dof_f64` with automatic wave-tank / stream-channel mesh
//! initialization, format-v2 `SDFBrick` `f32`/`f64` conversion, and exact `@grad` VJP extraction.

use std::collections::BTreeMap;

use lam_artifacts::{SdfBrickArtifact, TableArtifact};
use lam_rt::{Buffer, Runtime};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::seakeeping_fsi_grad_gen as fg;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FsiDomainKind {
    /// Closed free-surface wave basin (`bcTag = 2` atmosphere top, `bcTag = 1` walls/bed, optional wave-maker & beach).
    #[default]
    ClosedWaveTank,
    /// Open stream channel (`bcTag = 4` Dirichlet inlet at `ix = 0`, `bcTag = 3` open outlet at `ix = nx - 1`).
    StreamChannel,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct FsiTankSpec {
    pub dims: [usize; 3],
    pub dx: f64,
    pub origin: [f64; 3],
    #[serde(default)]
    pub domain: FsiDomainKind,
    /// Number of wave-maker relaxation cells near `ix = 1` (`0` = none).
    #[serde(default)]
    pub wave_maker_cells: usize,
    /// Number of calm absorbing beach cells near `ix = nx - 2` (`0` = none).
    #[serde(default)]
    pub beach_cells: usize,
    /// Use sharp cell-wise free-surface step instead of smooth `1 / (1 + exp(2*(z - z_ref)/dx))`.
    #[serde(default)]
    pub sharp_alpha0: bool,
    /// Fill entire domain with single-phase water (`alpha0 = 1.0`) when `grav_z == 0.0`.
    #[serde(default)]
    pub submerged_all_water: bool,
}

impl FsiTankSpec {
    /// Automatically sizes a uniform cubic-cell FSI tank around a format-v2 `SDFBrick`.
    pub fn auto_for_brick(
        brick: &SdfBrickArtifact,
        cells_across_beam: usize,
        domain: FsiDomainKind,
    ) -> Self {
        let m = &brick.meta;
        let lx = ((m.dims[0].saturating_sub(1)) as f64) * m.spacing[0];
        let ly_raw = ((m.dims[1].saturating_sub(1)) as f64) * m.spacing[1];
        let ly = if m.sym_axis == 1 { 2.0 * ly_raw } else { ly_raw };
        let lz = ((m.dims[2].saturating_sub(1)) as f64) * m.spacing[2];

        let dx = (ly.max(0.2) / (cells_across_beam.max(4) as f64)).max(0.02);
        let nx = (((2.4 * lx.max(0.4)) / dx).ceil() as usize).clamp(16, 96);
        let ny = (((2.4 * ly.max(0.3)) / dx).ceil() as usize).clamp(10, 48);
        let nz = (((2.6 * lz.max(0.3)) / dx).ceil() as usize).clamp(10, 48);

        let x_mid = m.origin[0] + 0.5 * lx;
        let origin = [
            x_mid - 0.42 * (nx as f64) * dx,
            -0.5 * ((ny as f64) - 1.0) * dx,
            -0.55 * ((nz as f64) - 1.0) * dx,
        ];
        let (wm, bc) = match domain {
            FsiDomainKind::ClosedWaveTank => (nx / 6, nx / 6),
            FsiDomainKind::StreamChannel => (0, 0),
        };
        Self {
            dims: [nx, ny, nz],
            dx,
            origin,
            domain,
            wave_maker_cells: wm,
            beach_cells: bc,
            sharp_alpha0: false,
            submerged_all_water: false,
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, JsonSchema)]
pub struct FsiPhysSpec {
    #[serde(default = "default_rho_water")]
    pub rho_water: f64,
    #[serde(default = "default_rho_air")]
    pub rho_air: f64,
    #[serde(default = "default_nu")]
    pub nu: f64,
    #[serde(default = "default_nu_alpha")]
    pub nu_alpha: f64,
    #[serde(default = "default_gamma_brink")]
    pub gamma_brink: f64,
    #[serde(default)]
    pub u_inf: f64,
    #[serde(default = "default_grav_z")]
    pub grav_z: f64,
    #[serde(default)]
    pub z_ref: f64,
    #[serde(default)]
    pub c_alpha_smooth: f64,
    #[serde(default = "default_pcg_max_it")]
    pub pcg_max_it: i32,
}

fn default_rho_water() -> f64 {
    1000.0
}
fn default_rho_air() -> f64 {
    1.2
}
fn default_nu() -> f64 {
    1.0e-3
}
fn default_nu_alpha() -> f64 {
    1.0e-3
}
fn default_gamma_brink() -> f64 {
    450.0
}
fn default_grav_z() -> f64 {
    9.81
}
fn default_pcg_max_it() -> i32 {
    140
}

impl Default for FsiPhysSpec {
    fn default() -> Self {
        Self {
            rho_water: default_rho_water(),
            rho_air: default_rho_air(),
            nu: default_nu(),
            nu_alpha: default_nu_alpha(),
            gamma_brink: default_gamma_brink(),
            u_inf: 0.0,
            grav_z: default_grav_z(),
            z_ref: 0.0,
            c_alpha_smooth: 0.0,
            pcg_max_it: default_pcg_max_it(),
        }
    }
}

impl FsiPhysSpec {
    fn to_f64(self) -> fg::SkCutPhysCfg {
        fg::SkCutPhysCfg {
            rhoWater: self.rho_water,
            rhoAir: self.rho_air,
            nu: self.nu,
            nuAlpha: self.nu_alpha,
            gammaBrink: self.gamma_brink,
            uInf: self.u_inf,
            gravZ: self.grav_z,
            zRef: self.z_ref,
            cAlphaSmooth: self.c_alpha_smooth,
            pcgMaxIt: self.pcg_max_it,
        }
    }

    fn to_f32(self) -> fg::SkCutPhysCfgF32 {
        fg::SkCutPhysCfgF32 {
            rhoWater: self.rho_water as f32,
            rhoAir: self.rho_air as f32,
            nu: self.nu as f32,
            nuAlpha: self.nu_alpha as f32,
            gammaBrink: self.gamma_brink as f32,
            uInf: self.u_inf as f32,
            gravZ: self.grav_z as f32,
            zRef: self.z_ref as f32,
            cAlphaSmooth: self.c_alpha_smooth as f32,
            pcgMaxIt: self.pcg_max_it,
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, JsonSchema)]
pub struct FsiWaveSpec {
    #[serde(default)]
    pub amp_m: f64,
    #[serde(default = "default_wave_len")]
    pub wavelength_m: f64,
    /// Propagation direction [deg] (`0` = `+x` along stream, `180` = `-x`).
    #[serde(default)]
    pub direction_deg: f64,
    #[serde(default)]
    pub phase0_rad: f64,
    #[serde(default = "default_wave_depth")]
    pub depth_m: f64,
}

fn default_wave_len() -> f64 {
    2.0
}
fn default_wave_depth() -> f64 {
    1.0
}

impl Default for FsiWaveSpec {
    fn default() -> Self {
        Self {
            amp_m: 0.0,
            wavelength_m: default_wave_len(),
            direction_deg: 0.0,
            phase0_rad: 0.0,
            depth_m: default_wave_depth(),
        }
    }
}

impl FsiWaveSpec {
    fn to_f64(self, u_inf: f64, grav_z: f64) -> fg::Tuple2_3 {
        let depth = self.depth_m.max(0.05);
        if self.amp_m.abs() <= 1.0e-12 || self.wavelength_m <= 1.0e-6 {
            return fg::Tuple2_3 {
                _1: fg::Tuple2_4 {
                    _1: 0.0,
                    _2: fg::Complex_F64 { re: 0.0, im: 0.0 },
                },
                _2: fg::Tuple2_5 {
                    _1: fg::Complex_F64 { re: 0.0, im: 0.0 },
                    _2: fg::Complex_F64 {
                        re: self.phase0_rad,
                        im: depth,
                    },
                },
            };
        }
        let k = 2.0 * std::f64::consts::PI / self.wavelength_m;
        let dir = self.direction_deg.to_radians();
        let kx = k * dir.cos();
        let ky = k * dir.sin();
        let g = if grav_z > 0.0 { grav_z } else { 9.81 };
        let om0 = (g * k * (k * depth).tanh()).sqrt();
        let ome = om0 + kx * u_inf;
        fg::Tuple2_3 {
            _1: fg::Tuple2_4 {
                _1: self.amp_m,
                _2: fg::Complex_F64 { re: kx, im: ky },
            },
            _2: fg::Tuple2_5 {
                _1: fg::Complex_F64 { re: om0, im: ome },
                _2: fg::Complex_F64 {
                    re: self.phase0_rad,
                    im: depth,
                },
            },
        }
    }

    fn to_f32(self, u_inf: f64, grav_z: f64) -> fg::Tuple2_9 {
        let w = self.to_f64(u_inf, grav_z);
        fg::Tuple2_9 {
            _1: fg::Tuple2_10 {
                _1: w._1._1 as f32,
                _2: fg::Complex {
                    re: w._1._2.re as f32,
                    im: w._1._2.im as f32,
                },
            },
            _2: fg::Tuple2_11 {
                _1: fg::Complex {
                    re: w._2._1.re as f32,
                    im: w._2._1.im as f32,
                },
                _2: fg::Complex {
                    re: w._2._2.re as f32,
                    im: w._2._2.im as f32,
                },
            },
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, JsonSchema)]
pub struct FsiRigidSpec {
    pub cg0: [f64; 3],
    #[serde(default)]
    pub rpy0_deg: [f64; 3],
    #[serde(default)]
    pub pivot: [f64; 3],
    #[serde(default)]
    pub demihull_offset: f64,
    pub mass_kg: f64,
    pub inertia_b: [f64; 3],
    /// Bitmask of free DOFs (`0` = held fixed, `4` = heave, `20` = heave+pitch, `28` = heave+roll+pitch, `63` = all 6).
    #[serde(default)]
    pub dof_mask: i32,
    #[serde(default)]
    pub omega_moor: f64,
    #[serde(default = "default_pos_lim")]
    pub pos_lim: [f64; 3],
}

fn default_pos_lim() -> [f64; 3] {
    [0.5, 0.5, 0.5]
}

impl Default for FsiRigidSpec {
    fn default() -> Self {
        Self {
            cg0: [0.0, 0.0, 0.0],
            rpy0_deg: [0.0, 0.0, 0.0],
            pivot: [0.0, 0.0, 0.0],
            demihull_offset: 0.0,
            mass_kg: 32.0,
            inertia_b: [1.0, 1.0, 1.0],
            dof_mask: 0,
            omega_moor: 0.0,
            pos_lim: default_pos_lim(),
        }
    }
}

fn euler_zyx_to_quat(rpy_deg: [f64; 3]) -> (f64, f64, f64, f64) {
    let (sr, cr) = (0.5 * rpy_deg[0].to_radians()).sin_cos();
    let (sp, cp) = (0.5 * rpy_deg[1].to_radians()).sin_cos();
    let (sy, cy) = (0.5 * rpy_deg[2].to_radians()).sin_cos();
    let w = cr * cp * cy + sr * sp * sy;
    let x = sr * cp * cy - cr * sp * sy;
    let y = cr * sp * cy + sr * cp * sy;
    let z = cr * cp * sy - sr * sp * cy;
    (w, x, y, z)
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct FsiDragResult {
    pub backend: String,
    pub precision: String,
    pub n_cells: usize,
    pub steps: i32,
    pub drag_fx_n: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct FsiDragGradResult {
    pub primal: FsiDragResult,
    pub d_rho_water: f64,
    pub d_u_inf: f64,
    pub d_cg: [f64; 3],
    pub d_pivot: [f64; 3],
    pub d_pool: Vec<f64>,
    pub d_coarse: Vec<f64>,
    pub d_coarse_l2: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct Fsi6DofResult {
    pub backend: String,
    pub n_cells: usize,
    pub steps: i32,
    pub final_cg: [f64; 3],
    pub final_rpy_deg: [f64; 3],
    pub final_vel: [f64; 3],
    pub final_omega: [f64; 3],
    pub mean_force_n: [f64; 3],
    pub mean_moment_nm: [f64; 3],
    pub mean_mot_sq: [f64; 3],
    pub limit_hits: i32,
    pub wall_hits: i32,
}

impl Fsi6DofResult {
    fn from_gen(backend: String, n_cells: usize, steps: i32, o: fg::SkCut6DofOut) -> Self {
        Self {
            backend,
            n_cells,
            steps,
            final_cg: [o.cg.x, o.cg.y, o.cg.z],
            final_rpy_deg: [
                o.rpy.x.to_degrees(),
                o.rpy.y.to_degrees(),
                o.rpy.z.to_degrees(),
            ],
            final_vel: [o.vel.x, o.vel.y, o.vel.z],
            final_omega: [o.omega.x, o.omega.y, o.omega.z],
            mean_force_n: [o.meanForce.x, o.meanForce.y, o.meanForce.z],
            mean_moment_nm: [o.meanMoment.x, o.meanMoment.y, o.meanMoment.z],
            mean_mot_sq: [o.meanMotSq.x, o.meanMotSq.y, o.meanMotSq.z],
            limit_hits: o.limitHits,
            wall_hits: o.wallHits,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct Fsi6DofGradResult {
    pub primal: Fsi6DofResult,
    pub d_cg0: [f64; 3],
    pub d_mass: f64,
    pub d_coarse_l2: f64,
    pub d_coarse: Vec<f64>,
}

struct BuiltTankArrays {
    pts: Vec<[f64; 3]>,
    bc_tag: Vec<i32>,
    sponge_w: Vec<f64>,
    alpha0: Vec<f64>,
    vel0: Vec<[f64; 3]>,
}

fn build_tank_arrays(tank: &FsiTankSpec, phys: &FsiPhysSpec) -> BuiltTankArrays {
    let [nx, ny, nz] = tank.dims;
    let n = nx * ny * nz;
    let dx = tank.dx;
    let mut pts = Vec::with_capacity(n);
    let mut bc_tag = Vec::with_capacity(n);
    let mut sponge_w = Vec::with_capacity(n);
    let mut alpha0 = Vec::with_capacity(n);
    let mut vel0 = Vec::with_capacity(n);

    for ix in 0..nx {
        let x = tank.origin[0] + (ix as f64) * dx;
        for iy in 0..ny {
            let y = tank.origin[1] + (iy as f64) * dx;
            for iz in 0..nz {
                let z = tank.origin[2] + (iz as f64) * dx;
                pts.push([x, y, z]);

                let tag = match tank.domain {
                    FsiDomainKind::ClosedWaveTank => {
                        if iz == nz - 1 {
                            2
                        } else if ix == 0
                            || ix == nx - 1
                            || iy == 0
                            || iy == ny - 1
                            || iz == 0
                        {
                            1
                        } else {
                            0
                        }
                    }
                    FsiDomainKind::StreamChannel => {
                        if ix == 0 {
                            4
                        } else if ix == nx - 1 {
                            3
                        } else if !tank.submerged_all_water && phys.grav_z > 0.0 && iz == nz - 1 {
                            2
                        } else if !tank.submerged_all_water && phys.grav_z > 0.0 && iz == 0 {
                            1
                        } else {
                            0
                        }
                    }
                };
                bc_tag.push(tag);

                let sw = if tag == 0 {
                    if tank.wave_maker_cells > 0 && ix >= 1 && ix <= tank.wave_maker_cells {
                        1.0 - ((ix - 1) as f64) / (tank.wave_maker_cells as f64)
                    } else if tank.beach_cells > 0
                        && ix + 1 < nx
                        && ix >= nx.saturating_sub(1 + tank.beach_cells)
                    {
                        let d_end = (nx - 2 - ix) as f64;
                        -(1.0 - d_end / (tank.beach_cells as f64))
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };
                sponge_w.push(sw);

                let a0 = if tank.submerged_all_water || phys.grav_z == 0.0 {
                    if tag == 1 || tag == 2 { 0.0 } else { 1.0 }
                } else if tag == 1 || tag == 2 {
                    0.0
                } else if tank.sharp_alpha0 {
                    if z <= phys.z_ref { 1.0 } else { 0.0 }
                } else {
                    let arg = (2.0 * (z - phys.z_ref) / dx).clamp(-40.0, 40.0);
                    1.0 / (1.0 + arg.exp())
                };
                alpha0.push(a0);
                vel0.push([0.0, 0.0, 0.0]);
            }
        }
    }

    BuiltTankArrays {
        pts,
        bc_tag,
        sponge_w,
        alpha0,
        vel0,
    }
}

fn brick_meta_to_dims_f64(
    brick: &SdfBrickArtifact,
) -> (fg::SdfTwoLevelDims, fg::SdfTwoLevelGeom_lay_F64) {
    let m = &brick.meta;
    let dims = fg::SdfTwoLevelDims {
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
    let geom = fg::SdfTwoLevelGeom_lay_F64 {
        fineOrigin: fg::Vec3_F64 {
            x: m.origin[0],
            y: m.origin[1],
            z: m.origin[2],
        },
        fineSpacing: fg::Vec3_F64 {
            x: m.spacing[0],
            y: m.spacing[1],
            z: m.spacing[2],
        },
        coarseOrigin: fg::Vec3_F64 {
            x: m.coarse.origin[0],
            y: m.coarse.origin[1],
            z: m.coarse.origin[2],
        },
        coarseSpacing: fg::Vec3_F64 {
            x: m.coarse.spacing[0],
            y: m.coarse.spacing[1],
            z: m.coarse.spacing[2],
        },
        symValue: m.sym_value,
    };
    (dims, geom)
}

fn brick_meta_to_dims_f32(
    brick: &SdfBrickArtifact,
) -> (fg::SdfTwoLevelDims, fg::SdfTwoLevelGeom_lay_F32) {
    let m = &brick.meta;
    let dims = fg::SdfTwoLevelDims {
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
    let geom = fg::SdfTwoLevelGeom_lay_F32 {
        fineOrigin: fg::Vec3 {
            x: m.origin[0] as f32,
            y: m.origin[1] as f32,
            z: m.origin[2] as f32,
        },
        fineSpacing: fg::Vec3 {
            x: m.spacing[0] as f32,
            y: m.spacing[1] as f32,
            z: m.spacing[2] as f32,
        },
        coarseOrigin: fg::Vec3 {
            x: m.coarse.origin[0] as f32,
            y: m.coarse.origin[1] as f32,
            z: m.coarse.origin[2] as f32,
        },
        coarseSpacing: fg::Vec3 {
            x: m.coarse.spacing[0] as f32,
            y: m.coarse.spacing[1] as f32,
            z: m.coarse.spacing[2] as f32,
        },
        symValue: m.sym_value as f32,
    };
    (dims, geom)
}

/// Differentiable two-phase cut-cell FSI & 6-DOF solver (`lam_seakeeping/seakeeping_fsi_grad.lay`).
pub struct SeakeepingFsiSolver {
    kernels: fg::SeakeepingFsiGradKernels,
}

impl SeakeepingFsiSolver {
    pub fn new(rt: &Runtime) -> Result<Self, String> {
        let kernels = fg::SeakeepingFsiGradKernels::new(rt).map_err(|e| e.to_string())?;
        Ok(Self { kernels })
    }

    pub fn runtime(&self) -> &Runtime {
        self.kernels.runtime()
    }

    pub fn raw_kernels(&self) -> &fg::SeakeepingFsiGradKernels {
        &self.kernels
    }

    fn validate_domain_wave(tank: &FsiTankSpec, wave: &FsiWaveSpec) -> Result<(), String> {
        if tank.domain == FsiDomainKind::StreamChannel && wave.amp_m.abs() > 0.0 {
            return Err(
                "StreamChannel domain does not support wave_amp > 0 (wave-maker/beach sponges are disabled and open outlet is unstable with waves); use ClosedWaveTank"
                    .to_string(),
            );
        }
        Ok(())
    }

    /// Evaluates static-pose two-phase / submerged FSI drag `F_x` (`sk_evolve_two_level_fsi_f64` or `_f32`).
    #[allow(clippy::too_many_arguments)]
    pub fn eval_fsi_drag(
        &self,
        tank: &FsiTankSpec,
        brick: &SdfBrickArtifact,
        rigid: &FsiRigidSpec,
        phys: &FsiPhysSpec,
        wave: &FsiWaveSpec,
        dt: f64,
        steps: i32,
        eps_sdf: Option<f64>,
        use_f32: bool,
    ) -> Result<FsiDragResult, String> {
        Self::validate_domain_wave(tank, wave)?;
        let rt = self.runtime();
        let arrays = build_tank_arrays(tank, phys);
        let [nx, ny, nz] = tank.dims;
        let n_cells = arrays.pts.len();
        let dims_tup = fg::Tuple2 {
            _1: nx as i32,
            _2: fg::Tuple2_2 {
                _1: ny as i32,
                _2: nz as i32,
            },
        };
        let eps = eps_sdf.unwrap_or(0.95 * tank.dx);
        let (qw, qx, qy, qz) = euler_zyx_to_quat(rigid.rpy0_deg);

        if use_f32 {
            let pts: Vec<fg::Vec3> = arrays
                .pts
                .iter()
                .map(|p| fg::Vec3 {
                    x: p[0] as f32,
                    y: p[1] as f32,
                    z: p[2] as f32,
                })
                .collect();
            let sw: Vec<f32> = arrays.sponge_w.iter().map(|&v| v as f32).collect();
            let a0: Vec<f32> = arrays.alpha0.iter().map(|&v| v as f32).collect();
            let v0: Vec<fg::Vec3> = arrays
                .vel0
                .iter()
                .map(|v| fg::Vec3 {
                    x: v[0] as f32,
                    y: v[1] as f32,
                    z: v[2] as f32,
                })
                .collect();
            let pts_b = rt.buffer_from_slice(&pts).map_err(|e| e.to_string())?;
            let bc_b = rt
                .buffer_from_slice(&arrays.bc_tag)
                .map_err(|e| e.to_string())?;
            let sw_b = rt.buffer_from_slice(&sw).map_err(|e| e.to_string())?;
            let a0_b = rt.buffer_from_slice(&a0).map_err(|e| e.to_string())?;
            let v0_b = rt.buffer_from_slice(&v0).map_err(|e| e.to_string())?;
            let p0_b = rt.alloc_zeroed::<f32>(n_cells).map_err(|e| e.to_string())?;
            let sea_b = rt
                .alloc_zeroed::<fg::Tuple2_12>(1)
                .map_err(|e| e.to_string())?;
            let pool_vec = if brick.pool.is_empty() {
                vec![0.0f32]
            } else {
                brick.pool.clone()
            };
            let pool_b = rt.buffer_from_slice(&pool_vec).map_err(|e| e.to_string())?;
            let slots_b = rt
                .buffer_from_slice(&brick.slots)
                .map_err(|e| e.to_string())?;
            let coarse_b = rt
                .buffer_from_slice(&brick.coarse)
                .map_err(|e| e.to_string())?;
            let (bdims, bgeom) = brick_meta_to_dims_f32(brick);
            let pose = fg::SdfPose_lay_F32 {
                cg: fg::Vec3 {
                    x: rigid.cg0[0] as f32,
                    y: rigid.cg0[1] as f32,
                    z: rigid.cg0[2] as f32,
                },
                pivot: fg::Vec3 {
                    x: rigid.pivot[0] as f32,
                    y: rigid.pivot[1] as f32,
                    z: rigid.pivot[2] as f32,
                },
                quat: fg::Quat2x2 {
                    wx: fg::Complex {
                        re: qw as f32,
                        im: qx as f32,
                    },
                    yz: fg::Complex {
                        re: qy as f32,
                        im: qz as f32,
                    },
                },
                demihullOffset: rigid.demihull_offset as f32,
            };
            let foils = [fg::SdfFoil3D_lay_F32::default(); 4];
            let fx = self
                .kernels
                .sk_evolve_two_level_fsi_f32(
                    &pts_b,
                    &bc_b,
                    &sw_b,
                    &a0_b,
                    &v0_b,
                    &p0_b,
                    dims_tup,
                    tank.dx as f32,
                    dt as f32,
                    steps,
                    phys.to_f32(),
                    wave.to_f32(phys.u_inf, phys.grav_z),
                    &sea_b,
                    0,
                    &pool_b,
                    &slots_b,
                    &coarse_b,
                    bdims,
                    bgeom,
                    pose,
                    foils,
                    eps as f32,
                )
                .map_err(|e| e.to_string())?;
            Ok(FsiDragResult {
                backend: rt.backend().to_string(),
                precision: "f32".to_string(),
                n_cells,
                steps,
                drag_fx_n: fx as f64,
            })
        } else {
            let pts: Vec<fg::Vec3_F64> = arrays
                .pts
                .iter()
                .map(|p| fg::Vec3_F64 {
                    x: p[0],
                    y: p[1],
                    z: p[2],
                })
                .collect();
            let v0: Vec<fg::Vec3_F64> = arrays
                .vel0
                .iter()
                .map(|v| fg::Vec3_F64 {
                    x: v[0],
                    y: v[1],
                    z: v[2],
                })
                .collect();
            let pts_b = rt.buffer_from_slice(&pts).map_err(|e| e.to_string())?;
            let bc_b = rt
                .buffer_from_slice(&arrays.bc_tag)
                .map_err(|e| e.to_string())?;
            let sw_b = rt
                .buffer_from_slice(&arrays.sponge_w)
                .map_err(|e| e.to_string())?;
            let a0_b = rt
                .buffer_from_slice(&arrays.alpha0)
                .map_err(|e| e.to_string())?;
            let v0_b = rt.buffer_from_slice(&v0).map_err(|e| e.to_string())?;
            let p0_b = rt.alloc_zeroed::<f64>(n_cells).map_err(|e| e.to_string())?;
            let sea_b = rt
                .alloc_zeroed::<fg::Tuple2_6>(1)
                .map_err(|e| e.to_string())?;
            let pool_f64: Vec<f64> = if brick.pool.is_empty() {
                vec![0.0]
            } else {
                brick.pool.iter().map(|&v| v as f64).collect()
            };
            let coarse_f64: Vec<f64> = brick.coarse.iter().map(|&v| v as f64).collect();
            let pool_b = rt.buffer_from_slice(&pool_f64).map_err(|e| e.to_string())?;
            let slots_b = rt
                .buffer_from_slice(&brick.slots)
                .map_err(|e| e.to_string())?;
            let coarse_b = rt
                .buffer_from_slice(&coarse_f64)
                .map_err(|e| e.to_string())?;
            let (bdims, bgeom) = brick_meta_to_dims_f64(brick);
            let pose = fg::SdfPose_lay_F64 {
                cg: fg::Vec3_F64 {
                    x: rigid.cg0[0],
                    y: rigid.cg0[1],
                    z: rigid.cg0[2],
                },
                pivot: fg::Vec3_F64 {
                    x: rigid.pivot[0],
                    y: rigid.pivot[1],
                    z: rigid.pivot[2],
                },
                quat: fg::Quat2x2_F64 {
                    wx: fg::Complex_F64 { re: qw, im: qx },
                    yz: fg::Complex_F64 { re: qy, im: qz },
                },
                demihullOffset: rigid.demihull_offset,
            };
            let foils = [fg::SdfFoil3D_lay_F64::default(); 4];
            let fx = self
                .kernels
                .sk_evolve_two_level_fsi_f64(
                    &pts_b,
                    &bc_b,
                    &sw_b,
                    &a0_b,
                    &v0_b,
                    &p0_b,
                    dims_tup,
                    tank.dx,
                    dt,
                    steps,
                    phys.to_f64(),
                    wave.to_f64(phys.u_inf, phys.grav_z),
                    &sea_b,
                    0,
                    &pool_b,
                    &slots_b,
                    &coarse_b,
                    bdims,
                    bgeom,
                    pose,
                    foils,
                    eps,
                )
                .map_err(|e| e.to_string())?;
            Ok(FsiDragResult {
                backend: rt.backend().to_string(),
                precision: "f64".to_string(),
                n_cells,
                steps,
                drag_fx_n: fx,
            })
        }
    }

    /// Evaluates static-pose two-phase FSI drag `F_x` AND its reverse-mode `@grad` VJP wrt fluid
    /// parameters, hull pose, and `SDFBrick` `pool`/`coarse` shape coefficients.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_fsi_drag_vjp(
        &self,
        tank: &FsiTankSpec,
        brick: &SdfBrickArtifact,
        rigid: &FsiRigidSpec,
        phys: &FsiPhysSpec,
        wave: &FsiWaveSpec,
        dt: f64,
        steps: i32,
        eps_sdf: Option<f64>,
    ) -> Result<FsiDragGradResult, String> {
        Self::validate_domain_wave(tank, wave)?;
        let rt = self.runtime();
        let arrays = build_tank_arrays(tank, phys);
        let [nx, ny, nz] = tank.dims;
        let n_cells = arrays.pts.len();
        let dims_tup = fg::Tuple2 {
            _1: nx as i32,
            _2: fg::Tuple2_2 {
                _1: ny as i32,
                _2: nz as i32,
            },
        };
        let eps = eps_sdf.unwrap_or(0.95 * tank.dx);
        let (qw, qx, qy, qz) = euler_zyx_to_quat(rigid.rpy0_deg);

        let pts: Vec<fg::Vec3_F64> = arrays
            .pts
            .iter()
            .map(|p| fg::Vec3_F64 {
                x: p[0],
                y: p[1],
                z: p[2],
            })
            .collect();
        let v0: Vec<fg::Vec3_F64> = arrays
            .vel0
            .iter()
            .map(|v| fg::Vec3_F64 {
                x: v[0],
                y: v[1],
                z: v[2],
            })
            .collect();
        let pts_b = rt.buffer_from_slice(&pts).map_err(|e| e.to_string())?;
        let bc_b = rt
            .buffer_from_slice(&arrays.bc_tag)
            .map_err(|e| e.to_string())?;
        let sw_b = rt
            .buffer_from_slice(&arrays.sponge_w)
            .map_err(|e| e.to_string())?;
        let a0_b = rt
            .buffer_from_slice(&arrays.alpha0)
            .map_err(|e| e.to_string())?;
        let v0_b = rt.buffer_from_slice(&v0).map_err(|e| e.to_string())?;
        let p0_b = rt.alloc_zeroed::<f64>(n_cells).map_err(|e| e.to_string())?;
        let sea_b = rt
            .alloc_zeroed::<fg::Tuple2_6>(1)
            .map_err(|e| e.to_string())?;
        let pool_f64: Vec<f64> = if brick.pool.is_empty() {
            vec![0.0]
        } else {
            brick.pool.iter().map(|&v| v as f64).collect()
        };
        let coarse_f64: Vec<f64> = brick.coarse.iter().map(|&v| v as f64).collect();
        let pool_b = rt.buffer_from_slice(&pool_f64).map_err(|e| e.to_string())?;
        let slots_b = rt
            .buffer_from_slice(&brick.slots)
            .map_err(|e| e.to_string())?;
        let coarse_b = rt
            .buffer_from_slice(&coarse_f64)
            .map_err(|e| e.to_string())?;
        let (bdims, bgeom) = brick_meta_to_dims_f64(brick);
        let pose = fg::SdfPose_lay_F64 {
            cg: fg::Vec3_F64 {
                x: rigid.cg0[0],
                y: rigid.cg0[1],
                z: rigid.cg0[2],
            },
            pivot: fg::Vec3_F64 {
                x: rigid.pivot[0],
                y: rigid.pivot[1],
                z: rigid.pivot[2],
            },
            quat: fg::Quat2x2_F64 {
                wx: fg::Complex_F64 { re: qw, im: qx },
                yz: fg::Complex_F64 { re: qy, im: qz },
            },
            demihullOffset: rigid.demihull_offset,
        };
        let foils = [fg::SdfFoil3D_lay_F64::default(); 4];
        let (fx, grad) = self
            .kernels
            .sk_evolve_two_level_fsi_f64_vjp(
                &pts_b,
                &bc_b,
                &sw_b,
                &a0_b,
                &v0_b,
                &p0_b,
                dims_tup,
                tank.dx,
                dt,
                steps,
                phys.to_f64(),
                wave.to_f64(phys.u_inf, phys.grav_z),
                &sea_b,
                0,
                &pool_b,
                &slots_b,
                &coarse_b,
                bdims,
                bgeom,
                pose,
                foils,
                eps,
                1.0,
            )
            .map_err(|e| e.to_string())?;

        // Field index mapping in `SkEvolveTwoLevelFsiF64Grad` (shifted past non-diff `bcTag`, `dims`, `steps`, `seaEnable`, `slots`, `brickDims`):
        let d_phys = grad.d_dx;
        let d_pose = grad.d_sea_enable;
        let d_pool = grad.d_phys.to_vec();
        let d_coarse = grad.d_wave.to_vec();
        let d_coarse_l2 = d_coarse.iter().map(|v| v * v).sum::<f64>().sqrt();

        Ok(FsiDragGradResult {
            primal: FsiDragResult {
                backend: rt.backend().to_string(),
                precision: "f64".to_string(),
                n_cells,
                steps,
                drag_fx_n: fx,
            },
            d_rho_water: d_phys.rhoWater,
            d_u_inf: d_phys.uInf,
            d_cg: [d_pose.cg.x, d_pose.cg.y, d_pose.cg.z],
            d_pivot: [d_pose.pivot.x, d_pose.pivot.y, d_pose.pivot.z],
            d_pool,
            d_coarse,
            d_coarse_l2,
        })
    }

    /// Evaluates coupled 6-DOF rigid-body + two-phase cut-cell FSI rollout (`sk_evolve_two_level_6dof_f64`).
    #[allow(clippy::too_many_arguments)]
    pub fn eval_6dof(
        &self,
        tank: &FsiTankSpec,
        brick: &SdfBrickArtifact,
        rigid: &FsiRigidSpec,
        phys: &FsiPhysSpec,
        wave: &FsiWaveSpec,
        dt: f64,
        steps: i32,
        eps_sdf: Option<f64>,
    ) -> Result<Fsi6DofResult, String> {
        Self::validate_domain_wave(tank, wave)?;
        let rt = self.runtime();
        let (
            pts_b,
            bc_b,
            sw_b,
            a0_b,
            v0_b,
            p0_b,
            sea_b,
            pool_b,
            slots_b,
            coarse_b,
            rigid0,
            rigid_cfg,
            dims_tup,
            bdims,
            bgeom,
            pivot,
            eps,
        ) = self.prepare_6dof_buffers(tank, brick, rigid, phys, eps_sdf)?;
        let foils = [fg::SdfFoil3D_lay_F64::default(); 4];

        let out = self
            .kernels
            .sk_evolve_two_level_6dof_f64(
                &pts_b,
                &bc_b,
                &sw_b,
                &a0_b,
                &v0_b,
                &p0_b,
                rigid0,
                dims_tup,
                tank.dx,
                dt,
                steps,
                phys.to_f64(),
                wave.to_f64(phys.u_inf, phys.grav_z),
                &sea_b,
                0,
                rigid_cfg,
                &pool_b,
                &slots_b,
                &coarse_b,
                bdims,
                bgeom,
                pivot,
                rigid.demihull_offset,
                foils,
                eps,
            )
            .map_err(|e| e.to_string())?;
        Ok(Fsi6DofResult::from_gen(
            rt.backend().to_string(),
            pts_b.len(),
            steps,
            out,
        ))
    }

    /// Evaluates coupled 6-DOF FSI rollout AND its `@grad` VJP seeded by `d_out` (`SkCut6DofOut__Cot`).
    #[allow(clippy::too_many_arguments)]
    pub fn eval_6dof_vjp(
        &self,
        tank: &FsiTankSpec,
        brick: &SdfBrickArtifact,
        rigid: &FsiRigidSpec,
        phys: &FsiPhysSpec,
        wave: &FsiWaveSpec,
        dt: f64,
        steps: i32,
        eps_sdf: Option<f64>,
        d_out: fg::SkCut6DofOut__Cot,
    ) -> Result<Fsi6DofGradResult, String> {
        Self::validate_domain_wave(tank, wave)?;
        let rt = self.runtime();
        let (
            pts_b,
            bc_b,
            sw_b,
            a0_b,
            v0_b,
            p0_b,
            sea_b,
            pool_b,
            slots_b,
            coarse_b,
            rigid0,
            rigid_cfg,
            dims_tup,
            bdims,
            bgeom,
            pivot,
            eps,
        ) = self.prepare_6dof_buffers(tank, brick, rigid, phys, eps_sdf)?;
        let foils = [fg::SdfFoil3D_lay_F64::default(); 4];

        let (out, grad) = self
            .kernels
            .sk_evolve_two_level_6dof_f64_vjp(
                &pts_b,
                &bc_b,
                &sw_b,
                &a0_b,
                &v0_b,
                &p0_b,
                rigid0,
                dims_tup,
                tank.dx,
                dt,
                steps,
                phys.to_f64(),
                wave.to_f64(phys.u_inf, phys.grav_z),
                &sea_b,
                0,
                rigid_cfg,
                &pool_b,
                &slots_b,
                &coarse_b,
                bdims,
                bgeom,
                pivot,
                rigid.demihull_offset,
                foils,
                eps,
                d_out,
            )
            .map_err(|e| e.to_string())?;

        let d_r0 = grad.d_p0;
        let d_rcfg = grad.d_phys;
        let d_coarse = grad.d_sea_comps.to_vec();
        let d_coarse_l2 = d_coarse.iter().map(|v| v * v).sum::<f64>().sqrt();

        Ok(Fsi6DofGradResult {
            primal: Fsi6DofResult::from_gen(rt.backend().to_string(), pts_b.len(), steps, out),
            d_cg0: [d_r0.cg.x, d_r0.cg.y, d_r0.cg.z],
            d_mass: d_rcfg.mass,
            d_coarse_l2,
            d_coarse,
        })
    }

    /// Streams step-by-step coupled 6-DOF FSI time history via `sk_step_two_level_6dof_f64`,
    /// returning both the end-of-run summary (matching `eval_6dof` to 8+ digits) and a `TableArtifact`.
    #[allow(clippy::too_many_arguments)]
    pub fn rollout_6dof_timeseries(
        &self,
        tank: &FsiTankSpec,
        brick: &SdfBrickArtifact,
        rigid: &FsiRigidSpec,
        phys: &FsiPhysSpec,
        wave: &FsiWaveSpec,
        dt: f64,
        steps: usize,
        eps_sdf: Option<f64>,
    ) -> Result<(Fsi6DofResult, TableArtifact), String> {
        let rt = self.runtime();
        let (
            pts_b,
            bc_b,
            sw_b,
            a0_b,
            v0_b,
            p0_b,
            sea_b,
            pool_b,
            slots_b,
            coarse_b,
            mut st_rig,
            rigid_cfg,
            dims_tup,
            bdims,
            bgeom,
            pivot,
            eps,
        ) = self.prepare_6dof_buffers(tank, brick, rigid, phys, eps_sdf)?;
        Self::validate_domain_wave(tank, wave)?;
        let foils = [fg::SdfFoil3D_lay_F64::default(); 4];
        let z0 = st_rig.cg.z;

        let mut st_alpha = rt
            .buffer_from_slice(a0_b.as_slice())
            .map_err(|e| e.to_string())?;
        let mut st_vel = rt
            .buffer_from_slice(v0_b.as_slice())
            .map_err(|e| e.to_string())?;
        let mut st_p = p0_b;

        let mut t_cur = 0.0;
        let mut sum_f = [0.0; 3];
        let mut sum_m = [0.0; 3];
        let mut sum_mot_sq = [0.0; 3];
        let mut wall_hits = 0i32;
        let mut rows = Vec::with_capacity(steps);

        let phys_g = phys.to_f64();
        let wave_g = wave.to_f64(phys.u_inf, phys.grav_z);

        for _ in 0..steps {
            let (a_next, v_next, p_next, tup) = self
                .kernels
                .sk_step_two_level_6dof_f64(
                    &pts_b,
                    &bc_b,
                    &sw_b,
                    &a0_b,
                    &st_alpha,
                    &st_vel,
                    &st_p,
                    st_rig,
                    t_cur,
                    dims_tup,
                    tank.dx,
                    dt,
                    phys_g,
                    wave_g,
                    &sea_b,
                    0,
                    rigid_cfg,
                    &pool_b,
                    &slots_b,
                    &coarse_b,
                    bdims,
                    bgeom,
                    pivot,
                    rigid.demihull_offset,
                    foils,
                    eps,
                )
                .map_err(|e| e.to_string())?;
            st_alpha = a_next;
            st_vel = v_next;
            st_p = p_next;
            st_rig = tup._1;
            t_cur = tup._2._1;
            let fw = tup._2._2._1;
            let mw = tup._2._2._2._1;
            let touch = tup._2._2._2._2;

            let rpy = quat_to_euler_zyx(st_rig.quat);
            let dz = st_rig.cg.z - z0;
            sum_f[0] += fw.x;
            sum_f[1] += fw.y;
            sum_f[2] += fw.z;
            sum_m[0] += mw.x;
            sum_m[1] += mw.y;
            sum_m[2] += mw.z;
            sum_mot_sq[0] += dz * dz;
            sum_mot_sq[1] += rpy[0] * rpy[0];
            sum_mot_sq[2] += rpy[1] * rpy[1];
            wall_hits += touch;

            rows.push(vec![
                t_cur,
                dz,
                rpy[0].to_degrees(),
                rpy[1].to_degrees(),
                fw.x,
                fw.z,
                mw.y,
                touch as f64,
            ]);
        }

        let inv = 1.0 / (steps.max(1) as f64);
        let rpy_end = quat_to_euler_zyx(st_rig.quat);
        let res = Fsi6DofResult {
            backend: rt.backend().to_string(),
            n_cells: pts_b.len(),
            steps: steps as i32,
            final_cg: [st_rig.cg.x, st_rig.cg.y, st_rig.cg.z],
            final_rpy_deg: [
                rpy_end[0].to_degrees(),
                rpy_end[1].to_degrees(),
                rpy_end[2].to_degrees(),
            ],
            final_vel: [st_rig.vel.x, st_rig.vel.y, st_rig.vel.z],
            final_omega: [st_rig.omega.x, st_rig.omega.y, st_rig.omega.z],
            mean_force_n: [sum_f[0] * inv, sum_f[1] * inv, sum_f[2] * inv],
            mean_moment_nm: [sum_m[0] * inv, sum_m[1] * inv, sum_m[2] * inv],
            mean_mot_sq: [
                sum_mot_sq[0] * inv,
                sum_mot_sq[1] * inv,
                sum_mot_sq[2] * inv,
            ],
            limit_hits: st_rig.limitHits,
            wall_hits,
        };

        let mut summary = BTreeMap::new();
        summary.insert("mean_fx_n".to_string(), res.mean_force_n[0]);
        summary.insert("mean_fz_n".to_string(), res.mean_force_n[2]);
        summary.insert("heave_rms_m".to_string(), res.mean_mot_sq[0].sqrt());
        summary.insert(
            "pitch_rms_deg".to_string(),
            res.mean_mot_sq[2].sqrt().to_degrees(),
        );

        let table = TableArtifact {
            title: "6-DOF Cut-Cell Two-Phase FSI Rollout".to_string(),
            columns: vec![
                "t_s".to_string(),
                "heave_m".to_string(),
                "roll_deg".to_string(),
                "pitch_deg".to_string(),
                "fx_n".to_string(),
                "fz_n".to_string(),
                "my_nm".to_string(),
                "wall_touch".to_string(),
            ],
            units: vec![
                "s".to_string(),
                "m".to_string(),
                "deg".to_string(),
                "deg".to_string(),
                "N".to_string(),
                "N".to_string(),
                "N*m".to_string(),
                "-".to_string(),
            ],
            rows,
            summary,
        };
        Ok((res, table))
    }

    #[allow(clippy::type_complexity)]
    fn prepare_6dof_buffers(
        &self,
        tank: &FsiTankSpec,
        brick: &SdfBrickArtifact,
        rigid: &FsiRigidSpec,
        phys: &FsiPhysSpec,
        eps_sdf: Option<f64>,
    ) -> Result<
        (
            Buffer<fg::Vec3_F64>,
            Buffer<i32>,
            Buffer<f64>,
            Buffer<f64>,
            Buffer<fg::Vec3_F64>,
            Buffer<f64>,
            Buffer<fg::Tuple2_6>,
            Buffer<f64>,
            Buffer<i32>,
            Buffer<f64>,
            fg::Rigid6State_lay_F64,
            fg::Rigid6Cfg_lay_F64,
            fg::Tuple2,
            fg::SdfTwoLevelDims,
            fg::SdfTwoLevelGeom_lay_F64,
            fg::Vec3_F64,
            f64,
        ),
        String,
    > {
        let rt = self.runtime();
        let arrays = build_tank_arrays(tank, phys);
        let [nx, ny, nz] = tank.dims;
        let n_cells = arrays.pts.len();
        let dims_tup = fg::Tuple2 {
            _1: nx as i32,
            _2: fg::Tuple2_2 {
                _1: ny as i32,
                _2: nz as i32,
            },
        };
        let eps = eps_sdf.unwrap_or(0.95 * tank.dx);
        let (qw, qx, qy, qz) = euler_zyx_to_quat(rigid.rpy0_deg);

        let pts: Vec<fg::Vec3_F64> = arrays
            .pts
            .iter()
            .map(|p| fg::Vec3_F64 {
                x: p[0],
                y: p[1],
                z: p[2],
            })
            .collect();
        let v0: Vec<fg::Vec3_F64> = arrays
            .vel0
            .iter()
            .map(|v| fg::Vec3_F64 {
                x: v[0],
                y: v[1],
                z: v[2],
            })
            .collect();
        let pts_b = rt.buffer_from_slice(&pts).map_err(|e| e.to_string())?;
        let bc_b = rt
            .buffer_from_slice(&arrays.bc_tag)
            .map_err(|e| e.to_string())?;
        let sw_b = rt
            .buffer_from_slice(&arrays.sponge_w)
            .map_err(|e| e.to_string())?;
        let a0_b = rt
            .buffer_from_slice(&arrays.alpha0)
            .map_err(|e| e.to_string())?;
        let v0_b = rt.buffer_from_slice(&v0).map_err(|e| e.to_string())?;
        let p0_b = rt.alloc_zeroed::<f64>(n_cells).map_err(|e| e.to_string())?;
        let sea_b = rt
            .alloc_zeroed::<fg::Tuple2_6>(1)
            .map_err(|e| e.to_string())?;
        let pool_f64: Vec<f64> = if brick.pool.is_empty() {
            vec![0.0]
        } else {
            brick.pool.iter().map(|&v| v as f64).collect()
        };
        let coarse_f64: Vec<f64> = brick.coarse.iter().map(|&v| v as f64).collect();
        let pool_b = rt.buffer_from_slice(&pool_f64).map_err(|e| e.to_string())?;
        let slots_b = rt
            .buffer_from_slice(&brick.slots)
            .map_err(|e| e.to_string())?;
        let coarse_b = rt
            .buffer_from_slice(&coarse_f64)
            .map_err(|e| e.to_string())?;
        let (bdims, bgeom) = brick_meta_to_dims_f64(brick);

        let rigid0 = fg::Rigid6State_lay_F64 {
            cg: fg::Vec3_F64 {
                x: rigid.cg0[0],
                y: rigid.cg0[1],
                z: rigid.cg0[2],
            },
            quat: fg::Quat2x2_F64 {
                wx: fg::Complex_F64 { re: qw, im: qx },
                yz: fg::Complex_F64 { re: qy, im: qz },
            },
            vel: fg::Vec3_F64::default(),
            omega: fg::Vec3_F64::default(),
            accEff: fg::Vec3_F64::default(),
            alphaBEff: fg::Vec3_F64::default(),
            limitHits: 0,
        };
        let rigid_cfg = fg::Rigid6Cfg_lay_F64 {
            mass: rigid.mass_kg,
            inertiaB: fg::Vec3_F64 {
                x: rigid.inertia_b[0],
                y: rigid.inertia_b[1],
                z: rigid.inertia_b[2],
            },
            gravity: phys.grav_z.max(0.0),
            gammaRelax: 1.0,
            omegaMoor: rigid.omega_moor,
            fTare: fg::Vec3_F64::default(),
            mTare: fg::Vec3_F64::default(),
            posLim: fg::Vec3_F64 {
                x: rigid.pos_lim[0],
                y: rigid.pos_lim[1],
                z: rigid.pos_lim[2],
            },
            cgRef: fg::Vec3_F64 {
                x: rigid.cg0[0],
                y: rigid.cg0[1],
                z: rigid.cg0[2],
            },
            dofMask: rigid.dof_mask,
        };
        let pivot = fg::Vec3_F64 {
            x: rigid.pivot[0],
            y: rigid.pivot[1],
            z: rigid.pivot[2],
        };

        Ok((
            pts_b, bc_b, sw_b, a0_b, v0_b, p0_b, sea_b, pool_b, slots_b, coarse_b, rigid0,
            rigid_cfg, dims_tup, bdims, bgeom, pivot, eps,
        ))
    }
}

fn quat_to_euler_zyx(q: fg::Quat2x2_F64) -> [f64; 3] {
    let (qw, qx, qy, qz) = (q.wx.re, q.wx.im, q.yz.re, q.yz.im);
    let yy = qy * qy;
    let sinr_cosp = 2.0 * (qw * qx + qy * qz);
    let cosr_cosp = 1.0 - 2.0 * (qx * qx + yy);
    let sinp = (2.0 * (qw * qy - qz * qx)).clamp(-0.999999, 0.999999);
    let siny_cosp = 2.0 * (qw * qz + qx * qy);
    let cosy_cosp = 1.0 - 2.0 * (yy + qz * qz);
    [
        sinr_cosp.atan2(cosr_cosp),
        sinp.atan2((1.0 - sinp * sinp).sqrt()),
        siny_cosp.atan2(cosy_cosp),
    ]
}
