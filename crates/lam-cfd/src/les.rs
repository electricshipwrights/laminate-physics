//! Single-phase 3D D3Q19 Lattice-Boltzmann LES (`lam_les/les.lay`).

use std::collections::BTreeMap;
use std::f64::consts::PI;

use lam_artifacts::{SdfBrickArtifact, TableArtifact, VolumeFieldArtifact};
use lam_rt::{Buffer, Runtime};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::foil_sdf::{SdfFoil3DSpec, SdfPoseSpec, far_away_hull_brick, pack_les_foils};
use crate::les_gen as lg;

#[derive(Clone, Copy, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
pub enum LesSgsModel {
    None,
    Vreman,
    Wale,
    Mixed { c_vreman: f64, c_wale: f64 },
}

impl Default for LesSgsModel {
    fn default() -> Self {
        Self::Vreman
    }
}

impl LesSgsModel {
    pub fn weights(self) -> (f32, f32) {
        match self {
            Self::None => (0.0, 0.0),
            Self::Vreman => (0.036, 0.0),
            Self::Wale => (0.0, 0.105625),
            Self::Mixed { c_vreman, c_wale } => (c_vreman as f32, c_wale as f32),
        }
    }
}

/// D3Q19 population distribution (`19` scalars) in `lam_les` lattice order:
/// `0: rest`, `1,2: +x,-x`, `3,4: +y,-y`, `5,6: +z,-z`,
/// `7,8: (+x+y),(-x-y)`, `9,10: (+x-y),(-x+y)`,
/// `11,12: (+x+z),(-x-z)`, `13,14: (+x-z),(-x+z)`,
/// `15,16: (+y+z),(-y-z)`, `17,18: (+y-z),(-y+z)`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct D3Q19Populations {
    pub f: [f64; 19],
}

const D3Q19_C: [[f64; 3]; 19] = [
    [0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0],
    [-1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, -1.0, 0.0],
    [0.0, 0.0, 1.0],
    [0.0, 0.0, -1.0],
    [1.0, 1.0, 0.0],
    [-1.0, -1.0, 0.0],
    [1.0, -1.0, 0.0],
    [-1.0, 1.0, 0.0],
    [1.0, 0.0, 1.0],
    [-1.0, 0.0, -1.0],
    [1.0, 0.0, -1.0],
    [-1.0, 0.0, 1.0],
    [0.0, 1.0, 1.0],
    [0.0, -1.0, -1.0],
    [0.0, 1.0, -1.0],
    [0.0, -1.0, 1.0],
];

const D3Q19_W: [f64; 19] = [
    1.0 / 3.0,
    1.0 / 18.0,
    1.0 / 18.0,
    1.0 / 18.0,
    1.0 / 18.0,
    1.0 / 18.0,
    1.0 / 18.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
];

impl D3Q19Populations {
    /// Second-order low-Mach D3Q19 equilibrium populations at `(rho, u)`.
    pub fn equilibrium(rho: f64, u: [f64; 3]) -> Self {
        let u2 = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
        let mut f = [0.0; 19];
        for i in 0..19 {
            let cu = D3Q19_C[i][0] * u[0] + D3Q19_C[i][1] * u[1] + D3Q19_C[i][2] * u[2];
            f[i] = D3Q19_W[i] * rho * (1.0 - 1.5 * u2 + 3.0 * cu + 4.5 * cu * cu);
        }
        Self { f }
    }

    pub fn to_raw(&self) -> lg::Tuple2 {
        lg::Tuple2 {
            _1: self.f[0] as f32,
            _2: lg::Tuple2_2 {
                _1: lg::LbmAxis3 {
                    x: lg::Complex { re: self.f[1] as f32, im: self.f[2] as f32 },
                    y: lg::Complex { re: self.f[3] as f32, im: self.f[4] as f32 },
                    z: lg::Complex { re: self.f[5] as f32, im: self.f[6] as f32 },
                },
                _2: lg::LbmAxis3_2 {
                    x: lg::ComplexPair {
                        p: lg::Complex { re: self.f[7] as f32, im: self.f[8] as f32 },
                        m: lg::Complex { re: self.f[9] as f32, im: self.f[10] as f32 },
                    },
                    y: lg::ComplexPair {
                        p: lg::Complex { re: self.f[11] as f32, im: self.f[12] as f32 },
                        m: lg::Complex { re: self.f[13] as f32, im: self.f[14] as f32 },
                    },
                    z: lg::ComplexPair {
                        p: lg::Complex { re: self.f[15] as f32, im: self.f[16] as f32 },
                        m: lg::Complex { re: self.f[17] as f32, im: self.f[18] as f32 },
                    },
                },
            },
        }
    }

    pub fn from_raw(c: lg::Tuple2) -> Self {
        Self {
            f: [
                c._1 as f64,
                c._2._1.x.re as f64,
                c._2._1.x.im as f64,
                c._2._1.y.re as f64,
                c._2._1.y.im as f64,
                c._2._1.z.re as f64,
                c._2._1.z.im as f64,
                c._2._2.x.p.re as f64,
                c._2._2.x.p.im as f64,
                c._2._2.x.m.re as f64,
                c._2._2.x.m.im as f64,
                c._2._2.y.p.re as f64,
                c._2._2.y.p.im as f64,
                c._2._2.y.m.re as f64,
                c._2._2.y.m.im as f64,
                c._2._2.z.p.re as f64,
                c._2._2.z.p.im as f64,
                c._2._2.z.m.re as f64,
                c._2._2.z.m.im as f64,
            ],
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, JsonSchema)]
pub struct LesMomentsResult {
    pub rho: f64,
    pub u: [f64; 3],
    pub feq: D3Q19Populations,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, JsonSchema)]
pub struct LesSgsResult {
    pub vreman_unit: f64,
    pub wale_unit: f64,
    pub nu_sgs: f64,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, JsonSchema)]
pub struct LesCollideResult {
    pub omega: f64,
    pub nu_sgs: f64,
    pub post: D3Q19Populations,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, JsonSchema)]
pub struct LesFlowDiag {
    pub mass: f64,
    pub kinetic_energy: f64,
    pub max_nu_sgs_over_nu0: f64,
    pub momentum: [f64; 3],
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, JsonSchema)]
pub struct LesSdfDiag {
    pub flow: LesFlowDiag,
    /// Lattice momentum per step transferred from the fluid to the SDF body.
    pub force: [f64; 3],
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct TaylorGreenConfig {
    /// Cubic periodic box edge length `N` (`dims = [N, N, N]`).
    #[serde(default = "default_tgv_n")]
    pub nx: usize,
    #[serde(default = "default_tgv_u0")]
    pub u0: f64,
    #[serde(default = "default_tgv_re")]
    pub reynolds: f64,
    #[serde(default)]
    pub sgs: LesSgsModel,
    #[serde(default = "default_sigma_hrr")]
    pub sigma_hrr: f64,
    #[serde(default = "default_tgv_steps")]
    pub steps: usize,
    #[serde(default = "default_diag_stride")]
    pub diag_every: usize,
}

fn default_tgv_n() -> usize {
    32
}
fn default_tgv_u0() -> f64 {
    0.08
}
fn default_tgv_re() -> f64 {
    1600.0
}
fn default_sigma_hrr() -> f64 {
    0.98
}
fn default_tgv_steps() -> usize {
    40
}
fn default_diag_stride() -> usize {
    5
}

impl Default for TaylorGreenConfig {
    fn default() -> Self {
        Self {
            nx: default_tgv_n(),
            u0: default_tgv_u0(),
            reynolds: default_tgv_re(),
            sgs: LesSgsModel::Vreman,
            sigma_hrr: default_sigma_hrr(),
            steps: default_tgv_steps(),
            diag_every: default_diag_stride(),
        }
    }
}

#[derive(Clone, Debug)]
pub enum LesBodyKind {
    Brick(SdfBrickArtifact),
    Craft {
        brick: Option<SdfBrickArtifact>,
        foils: Vec<SdfFoil3DSpec>,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct LesSdfWakeConfig {
    pub dims: [usize; 3],
    pub grid_origin: [f64; 3],
    pub dx_phys: f64,
    #[serde(default = "default_u_lat")]
    pub u_lat: f64,
    /// Reference length [m] for `Re = u_lat * (L_ref / dx_phys) / nu0`.
    #[serde(default = "default_l_ref")]
    pub l_ref_m: f64,
    #[serde(default = "default_wake_re")]
    pub reynolds: f64,
    #[serde(default = "default_area_ref")]
    pub ref_area_m2: f64,
    #[serde(default)]
    pub pose: SdfPoseSpec,
    #[serde(default)]
    pub sgs: LesSgsModel,
    #[serde(default = "default_sigma_hrr")]
    pub sigma_hrr: f64,
    #[serde(default = "default_sponge_in")]
    pub sponge_in_cells: usize,
    #[serde(default = "default_sponge_out")]
    pub sponge_out_cells: usize,
    #[serde(default = "default_sponge_rate")]
    pub sponge_rate: f64,
    #[serde(default = "default_wake_steps")]
    pub steps: usize,
    #[serde(default = "default_diag_stride")]
    pub diag_every: usize,
}

fn default_u_lat() -> f64 {
    0.075
}
fn default_l_ref() -> f64 {
    0.12
}
fn default_wake_re() -> f64 {
    50_000.0
}
fn default_area_ref() -> f64 {
    0.027
}
fn default_sponge_in() -> usize {
    4
}
fn default_sponge_out() -> usize {
    8
}
fn default_sponge_rate() -> f64 {
    0.20
}
fn default_wake_steps() -> usize {
    30
}

impl LesSdfWakeConfig {
    /// Compact submerged tunnel box around an `SdfFoil3DSpec` (e.g. `amc_naca0009`).
    pub fn auto_for_foil(foil: &SdfFoil3DSpec, cells_per_chord: usize, reynolds: f64, steps: usize) -> Self {
        let c_mean = foil.mean_chord().max(0.02);
        let c_ref = foil.chord_root.max(c_mean);
        let dx = c_mean / (cells_per_chord.max(6) as f64);
        let nx = ((4.5 * c_ref / dx).ceil() as usize).clamp(24, 160);
        let nz = ((2.4 * c_ref / dx).ceil() as usize).clamp(16, 128);

        // Compute world mid-root-chord `mount_origin + R(mount_quat) * [0.5 * c_root, 0, 0]`.
        let [qw, qx, qy, qz] = foil.mount_quat;
        let qn = (qw * qw + qx * qx + qy * qy + qz * qz).sqrt();
        let (w, x, y, z) = if qn > 1.0e-12 {
            (qw / qn, qx / qn, qy / qn, qz / qn)
        } else {
            (1.0, 0.0, 0.0, 0.0)
        };
        let r00 = 1.0 - 2.0 * (y * y + z * z);
        let r20 = 2.0 * (x * z - w * y);
        let mid_x = foil.mount_origin[0] + 0.5 * foil.chord_root * r00;
        let mid_z = foil.mount_origin[2] + 0.5 * foil.chord_root * r20;

        let (ny, y0) = if foil.sym_axis == 1 {
            let y_half = (foil.mount_origin[1] + foil.span_max - foil.sym_value)
                .abs()
                .max(foil.span());
            let ny = (((2.0 * y_half + 4.0 * dx) / dx).ceil() as usize).clamp(12, 128);
            (ny, foil.sym_value - 0.5 * (ny as f64) * dx)
        } else if !foil.cap_min {
            // Uncapped root (`y < y_root` is solid): start domain at `y_root` so solid never
            // extrudes across `-y` into periodic LBM wrap.
            let ny = (((foil.span() + 4.0 * dx) / dx).ceil() as usize).clamp(12, 128);
            (ny, foil.mount_origin[1] + foil.span_min)
        } else {
            let ny = (((foil.span() + 4.0 * dx) / dx).ceil() as usize).clamp(12, 128);
            (ny, foil.mount_origin[1] + foil.span_min - 2.0 * dx)
        };
        let origin = [mid_x - 1.8 * c_ref, y0, mid_z - 1.2 * c_ref];
        Self {
            dims: [nx, ny, nz],
            grid_origin: origin,
            dx_phys: dx,
            u_lat: 0.075,
            l_ref_m: c_mean,
            reynolds,
            ref_area_m2: foil.planform_area().max(1.0e-6),
            pose: SdfPoseSpec::default(),
            sgs: LesSgsModel::Vreman,
            sigma_hrr: 0.98,
            sponge_in_cells: 4,
            sponge_out_cells: 6,
            sponge_rate: 0.22,
            steps,
            diag_every: (steps / 5).max(1),
        }
    }

    /// Compact submerged wake box around a baked `SdfBrickArtifact`.
    pub fn auto_for_brick(brick: &SdfBrickArtifact, dx: f64, reynolds: f64, steps: usize) -> Self {
        let [fnx, fny, fnz] = brick.meta.dims;
        let lx = ((fnx.saturating_sub(1)) as f64 * brick.meta.spacing[0]).max(0.4);
        let ly_half = ((fny.saturating_sub(1)) as f64 * brick.meta.spacing[1]).max(0.15);
        let ly = if brick.meta.sym_axis == 1 { 2.0 * ly_half } else { ly_half };
        let lz = ((fnz.saturating_sub(1)) as f64 * brick.meta.spacing[2]).max(0.15);
        let nx = ((2.6 * lx / dx).ceil() as usize).clamp(24, 160);
        let ny = ((2.2 * ly / dx).ceil() as usize).clamp(12, 96);
        let nz = ((2.2 * lz / dx).ceil() as usize).clamp(12, 96);
        let cx = brick.meta.origin[0] + 0.5 * lx;
        let cz = brick.meta.origin[2] + 0.5 * lz;
        Self {
            dims: [nx, ny, nz],
            grid_origin: [
                cx - 1.1 * lx,
                -0.5 * (ny as f64) * dx,
                cz - 0.5 * (nz as f64) * dx,
            ],
            dx_phys: dx,
            u_lat: 0.075,
            l_ref_m: lx,
            reynolds,
            ref_area_m2: (ly * lz).max(1.0e-4),
            pose: SdfPoseSpec::default(),
            sgs: LesSgsModel::Vreman,
            sigma_hrr: 0.98,
            sponge_in_cells: 4,
            sponge_out_cells: 6,
            sponge_rate: 0.22,
            steps,
            diag_every: (steps / 5).max(1),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct LesRolloutSummary {
    pub backend: String,
    pub device_name: String,
    pub dims: [usize; 3],
    pub steps: usize,
    pub nu0_lattice: f64,
    pub omega_bgk: f64,
    pub initial_mass: f64,
    pub final_mass: f64,
    pub mass_drift_rel: f64,
    pub initial_ke: f64,
    pub final_ke: f64,
    pub max_nu_sgs_over_nu0: f64,
    pub final_force_lattice: [f64; 3],
    pub cd_final: Option<f64>,
    pub cl_final: Option<f64>,
}

pub struct LesSolver {
    kernels: lg::LesKernels,
}

impl LesSolver {
    pub fn new(rt: &Runtime) -> Result<Self, String> {
        let kernels = lg::LesKernels::new(rt).map_err(|e| e.to_string())?;
        Ok(Self { kernels })
    }

    pub fn runtime(&self) -> &Runtime {
        self.kernels.runtime()
    }

    pub fn kernels(&self) -> &lg::LesKernels {
        &self.kernels
    }

    /// Single-cell macroscopic density, velocity, and equilibrium populations (`les1_d3q19_moments_eq`).
    pub fn eval_moments_eq(&self, pop: &D3Q19Populations) -> Result<LesMomentsResult, String> {
        let out = self
            .kernels
            .les1_d3q19_moments_eq(pop.to_raw())
            .map_err(|e| e.to_string())?;
        Ok(LesMomentsResult {
            rho: out._1._1 as f64,
            u: [
                out._1._2.x as f64,
                out._1._2.y as f64,
                out._1._2.z as f64,
            ],
            feq: D3Q19Populations::from_raw(out._2),
        })
    }

    /// Single-cell Vreman + WALE subgrid eddy viscosity (`les2_vreman_wale_sgs`).
    /// `grad_u[i][j]` is `d(u_j) / d(x_i)` (`r0 = du/dx`, `r1 = du/dy`, `r2 = du/dz`).
    pub fn eval_sgs_viscosity(
        &self,
        grad_u: [[f64; 3]; 3],
        sgs: LesSgsModel,
    ) -> Result<LesSgsResult, String> {
        let (cv, cw) = sgs.weights();
        let out = self
            .kernels
            .les2_vreman_wale_sgs(
                pack_mat3(grad_u),
                lg::Complex { re: cv, im: cw },
            )
            .map_err(|e| e.to_string())?;
        Ok(LesSgsResult {
            vreman_unit: out._1.re as f64,
            wale_unit: out._1.im as f64,
            nu_sgs: out._2 as f64,
        })
    }

    /// Single-cell HRR D3Q19 collision (`les3_hrr_d3q19_collide`).
    pub fn eval_hrr_collide(
        &self,
        pop: &D3Q19Populations,
        grad_u: [[f64; 3]; 3],
        nu0: f64,
        sigma_hrr: f64,
        sgs: LesSgsModel,
    ) -> Result<LesCollideResult, String> {
        let (cv, cw) = sgs.weights();
        let cfg = lg::Tuple2_6 {
            _1: nu0 as f32,
            _2: lg::Tuple2_7 {
                _1: sigma_hrr as f32,
                _2: lg::Complex { re: cv, im: cw },
            },
        };
        let out = self
            .kernels
            .les3_hrr_d3q19_collide(pop.to_raw(), pack_mat3(grad_u), cfg)
            .map_err(|e| e.to_string())?;
        Ok(LesCollideResult {
            omega: out._1.re as f64,
            nu_sgs: out._1.im as f64,
            post: D3Q19Populations::from_raw(out._2),
        })
    }

    /// Runs a 3D periodic Taylor-Green vortex decay simulation (`les4_d3q19_les_step` + `les5_flow_diagnostics`).
    pub fn run_taylor_green_vortex(
        &self,
        cfg: &TaylorGreenConfig,
    ) -> Result<(LesRolloutSummary, TableArtifact), String> {
        let (summary, table, _) = self.run_taylor_green_vortex_impl(cfg, false)?;
        Ok((summary, table))
    }

    /// Runs `run_taylor_green_vortex` and also captures the final 3D [`VolumeFieldArtifact`]
    /// (`rho`, `nu_sgs`, `velocity`, `u_mag`, `vorticity_mag`).
    pub fn run_taylor_green_vortex_with_field(
        &self,
        cfg: &TaylorGreenConfig,
    ) -> Result<(LesRolloutSummary, TableArtifact, VolumeFieldArtifact), String> {
        let (summary, table, field) = self.run_taylor_green_vortex_impl(cfg, true)?;
        Ok((summary, table, field.expect("field requested")))
    }

    fn run_taylor_green_vortex_impl(
        &self,
        cfg: &TaylorGreenConfig,
        capture_field: bool,
    ) -> Result<(LesRolloutSummary, TableArtifact, Option<VolumeFieldArtifact>), String> {
        let n = cfg.nx.max(8);
        let dims = [n, n, n];
        let n_cells = n * n * n;
        let k0 = 2.0 * PI / (n as f64);
        // Standard Brachet et al. (1983) TGV: L_ref = 1/k0 = N/(2*pi), Re = u0 / (nu0 * k0).
        let nu0 = (cfg.u0 / (cfg.reynolds.max(1.0) * k0)).max(1.0e-6);
        let omega = 1.0 / (3.0 * nu0 + 0.5);

        let mut init_cells = Vec::with_capacity(n_cells);
        let cs2_inv = 3.0;
        for ix in 0..n {
            let x = ((ix as f64) + 0.5) * k0;
            let (sx, cx) = x.sin_cos();
            for iy in 0..n {
                let y = ((iy as f64) + 0.5) * k0;
                let (sy, cy) = y.sin_cos();
                for iz in 0..n {
                    let z = ((iz as f64) + 0.5) * k0;
                    let cz = z.cos();
                    let c2z = (2.0 * z).cos();
                    let ux = cfg.u0 * sx * cy * cz;
                    let uy = -cfg.u0 * cx * sy * cz;
                    let uz = 0.0;
                    let p_tgv = (cfg.u0 * cfg.u0 / 16.0)
                        * ((2.0 * x).cos() + (2.0 * y).cos())
                        * (c2z + 2.0);
                    let rho = 1.0 + cs2_inv * p_tgv;
                    let pop = D3Q19Populations::equilibrium(rho, [ux, uy, uz]);
                    init_cells.push(lg::Tuple2_9 {
                        _1: pop.to_raw(),
                        _2: lg::Tuple2_10 {
                            _1: lg::Vec3 {
                                x: ux as f32,
                                y: uy as f32,
                                z: uz as f32,
                            },
                            _2: 0.0,
                        },
                    });
                }
            }
        }

        let rt = self.runtime();
        let mut state: Buffer<lg::Tuple2_9> =
            rt.buffer_from_slice(&init_cells).map_err(|e| e.to_string())?;
        let bc_fluid: Buffer<i32> = rt.alloc_zeroed(n_cells).map_err(|e| e.to_string())?;
        let ctx = pack_les_ctx(dims, nu0, cfg.sigma_hrr, cfg.sgs, [0.0, 0.0, 0.0], 0.0);

        let d0 = self.read_flow_diag(&state, &bc_fluid, nu0)?;
        let mut rows: Vec<Vec<f64>> = Vec::new();
        let mut push_row = |step: usize, d: LesFlowDiag| {
            let t_conv = (step as f64) * cfg.u0 * k0;
            rows.push(vec![
                step as f64,
                t_conv,
                d.mass,
                d.kinetic_energy,
                d.kinetic_energy / d0.kinetic_energy.max(1.0e-30),
                d.max_nu_sgs_over_nu0,
            ]);
        };
        push_row(0, d0);

        let stride = cfg.diag_every.max(1);
        let mut max_nu_ratio = d0.max_nu_sgs_over_nu0;
        let mut d_last = d0;
        for step in 1..=cfg.steps {
            state = self
                .kernels
                .les4_d3q19_les_step(&state, &bc_fluid, ctx)
                .map_err(|e| e.to_string())?;
            if step % stride == 0 || step == cfg.steps {
                d_last = self.read_flow_diag(&state, &bc_fluid, nu0)?;
                max_nu_ratio = max_nu_ratio.max(d_last.max_nu_sgs_over_nu0);
                push_row(step, d_last);
            }
        }

        let summary = LesRolloutSummary {
            backend: rt.backend().to_string(),
            device_name: rt.device_name().to_string(),
            dims,
            steps: cfg.steps,
            nu0_lattice: nu0,
            omega_bgk: omega,
            initial_mass: d0.mass,
            final_mass: d_last.mass,
            mass_drift_rel: (d_last.mass - d0.mass).abs() / d0.mass.max(1.0e-12),
            initial_ke: d0.kinetic_energy,
            final_ke: d_last.kinetic_energy,
            max_nu_sgs_over_nu0: max_nu_ratio,
            final_force_lattice: [0.0, 0.0, 0.0],
            cd_final: None,
            cl_final: None,
        };
        let mut tbl_sum = BTreeMap::new();
        tbl_sum.insert("initial_ke".into(), summary.initial_ke);
        tbl_sum.insert("final_ke".into(), summary.final_ke);
        tbl_sum.insert("mass_drift_rel".into(), summary.mass_drift_rel);
        let table = TableArtifact {
            title: "les_taylor_green_vortex".to_string(),
            columns: vec![
                "step".into(),
                "t_conv".into(),
                "mass".into(),
                "kinetic_energy".into(),
                "ke_over_ke0".into(),
                "max_nu_sgs_over_nu0".into(),
            ],
            units: vec!["-".into(), "-".into(), "lu".into(), "lu".into(), "-".into(), "-".into()],
            rows,
            summary: tbl_sum,
        };
        let field = if capture_field {
            let xs: Vec<f64> = (0..n).map(|i| ((i as f64) + 0.5) * k0).collect();
            let ys = xs.clone();
            let zs = xs.clone();
            let mut vf = unpack_les_volume_field(
                "les_taylor_green_vortex",
                xs,
                ys,
                zs,
                &state.to_vec(),
                None,
                1.0,
            );
            vf.compute_derived_velocity_fields();
            Some(vf)
        } else {
            None
        };
        Ok((summary, table, field))
    }

    /// Runs a 3D curved-wall SDF wake simulation (`les0_sdf_two_level_{geom,craft_geom}` +
    /// `les4_sdf_d3q19_les_step` + `les5_sdf_diagnostics`).
    pub fn run_sdf_wake(
        &self,
        body: &LesBodyKind,
        cfg: &LesSdfWakeConfig,
    ) -> Result<(LesRolloutSummary, TableArtifact), String> {
        let (summary, table, _) = self.run_sdf_wake_impl(body, cfg, false)?;
        Ok((summary, table))
    }

    /// Runs `run_sdf_wake` and also captures the final 3D [`VolumeFieldArtifact`]
    /// (`rho`, `nu_sgs`, `phi`, `bc`, `velocity`, `u_mag`, `vorticity_mag`).
    pub fn run_sdf_wake_with_field(
        &self,
        body: &LesBodyKind,
        cfg: &LesSdfWakeConfig,
    ) -> Result<(LesRolloutSummary, TableArtifact, VolumeFieldArtifact), String> {
        let (summary, table, field) = self.run_sdf_wake_impl(body, cfg, true)?;
        Ok((summary, table, field.expect("field requested")))
    }

    fn run_sdf_wake_impl(
        &self,
        body: &LesBodyKind,
        cfg: &LesSdfWakeConfig,
        capture_field: bool,
    ) -> Result<(LesRolloutSummary, TableArtifact, Option<VolumeFieldArtifact>), String> {
        let [nx, ny, nz] = cfg.dims;
        let n_cells = nx * ny * nz;
        if n_cells == 0 {
            return Err("LES grid dimensions must be positive".to_string());
        }
        if !cfg.dx_phys.is_finite() || cfg.dx_phys <= 0.0 {
            return Err(format!("LES `dx_phys` must be finite and positive (got {})", cfg.dx_phys));
        }
        if !cfg.u_lat.is_finite() || cfg.u_lat <= 0.0 {
            return Err(format!("LES `u_lat` must be finite and positive (got {})", cfg.u_lat));
        }
        if !cfg.reynolds.is_finite() || cfg.reynolds <= 0.0 {
            return Err(format!("LES `reynolds` must be finite and positive (got {})", cfg.reynolds));
        }
        let l_cells = (cfg.l_ref_m / cfg.dx_phys.max(1.0e-9)).max(1.0);
        let nu0 = (cfg.u_lat.abs() * l_cells / cfg.reynolds.max(1.0)).max(1.0e-6);
        let omega = 1.0 / (3.0 * nu0 + 0.5);

        let rt = self.runtime();
        let all_sponge: Buffer<i32> = rt
            .buffer_from_slice(&vec![2i32; n_cells])
            .map_err(|e| e.to_string())?;
        let mut mask = vec![0i32; n_cells];
        for ix in 0..nx {
            if ix < cfg.sponge_in_cells || ix >= nx.saturating_sub(cfg.sponge_out_cells) {
                for iy in 0..ny {
                    for iz in 0..nz {
                        mask[(ix * ny + iy) * nz + iz] = 2;
                    }
                }
            }
        }
        let run_sponge: Buffer<i32> = rt.buffer_from_slice(&mask).map_err(|e| e.to_string())?;

        let geom_init = self.bake_sdf_geom(body, cfg, &all_sponge)?;
        let geom_run = self.bake_sdf_geom(body, cfg, &run_sponge)?;

        let zero_state: Buffer<lg::Tuple2_9> =
            rt.alloc_zeroed(n_cells).map_err(|e| e.to_string())?;
        let ctx_init = pack_les_ctx(
            cfg.dims,
            nu0,
            cfg.sigma_hrr,
            LesSgsModel::None,
            [cfg.u_lat, 0.0, 0.0],
            1.0,
        );
        let mut state = self
            .kernels
            .les4_sdf_d3q19_les_step(&zero_state, &geom_init, ctx_init)
            .map_err(|e| e.to_string())?;

        let ctx_run = pack_les_ctx(
            cfg.dims,
            nu0,
            cfg.sigma_hrr,
            cfg.sgs,
            [cfg.u_lat, 0.0, 0.0],
            cfg.sponge_rate,
        );
        let dims_raw = pack_dims(cfg.dims);
        let d0 = self.read_sdf_diag(&state, &geom_run, dims_raw, nu0)?;

        let a_cells = (cfg.ref_area_m2 / (cfg.dx_phys * cfg.dx_phys)).max(1.0e-9);
        let q_area = (0.5 * cfg.u_lat * cfg.u_lat * a_cells).max(1.0e-18);

        let mut rows: Vec<Vec<f64>> = Vec::new();
        let mut push_row = |step: usize, d: LesSdfDiag| {
            rows.push(vec![
                step as f64,
                d.flow.mass,
                d.flow.kinetic_energy,
                d.flow.momentum[0],
                d.force[0],
                d.force[2],
                d.force[0] / q_area,
                d.force[2] / q_area,
                d.flow.max_nu_sgs_over_nu0,
            ]);
        };
        push_row(0, d0);

        let stride = cfg.diag_every.max(1);
        let mut d_last = d0;
        let mut max_nu_ratio = d0.flow.max_nu_sgs_over_nu0;
        for step in 1..=cfg.steps {
            state = self
                .kernels
                .les4_sdf_d3q19_les_step(&state, &geom_run, ctx_run)
                .map_err(|e| e.to_string())?;
            if step % stride == 0 || step == cfg.steps {
                d_last = self.read_sdf_diag(&state, &geom_run, dims_raw, nu0)?;
                max_nu_ratio = max_nu_ratio.max(d_last.flow.max_nu_sgs_over_nu0);
                push_row(step, d_last);
            }
        }

        let summary = LesRolloutSummary {
            backend: rt.backend().to_string(),
            device_name: rt.device_name().to_string(),
            dims: cfg.dims,
            steps: cfg.steps,
            nu0_lattice: nu0,
            omega_bgk: omega,
            initial_mass: d0.flow.mass,
            final_mass: d_last.flow.mass,
            mass_drift_rel: (d_last.flow.mass - d0.flow.mass).abs() / d0.flow.mass.max(1.0e-12),
            initial_ke: d0.flow.kinetic_energy,
            final_ke: d_last.flow.kinetic_energy,
            max_nu_sgs_over_nu0: max_nu_ratio,
            final_force_lattice: d_last.force,
            cd_final: Some(d_last.force[0] / q_area),
            cl_final: Some(d_last.force[2] / q_area),
        };
        let mut tbl_sum = BTreeMap::new();
        tbl_sum.insert("cd_final".into(), summary.cd_final.unwrap_or(0.0));
        tbl_sum.insert("cl_final".into(), summary.cl_final.unwrap_or(0.0));
        tbl_sum.insert("mass_drift_rel".into(), summary.mass_drift_rel);
        let table = TableArtifact {
            title: "les_sdf_wake".to_string(),
            columns: vec![
                "step".into(),
                "mass".into(),
                "kinetic_energy".into(),
                "px_lattice".into(),
                "fx_lattice".into(),
                "fz_lattice".into(),
                "cd".into(),
                "cl".into(),
                "max_nu_sgs_over_nu0".into(),
            ],
            units: vec![
                "-".into(),
                "lu".into(),
                "lu".into(),
                "lu".into(),
                "lu".into(),
                "lu".into(),
                "-".into(),
                "-".into(),
                "-".into(),
            ],
            rows,
            summary: tbl_sum,
        };
        let field = if capture_field {
            let xs: Vec<f64> = (0..nx)
                .map(|i| cfg.grid_origin[0] + ((i as f64) + 0.5) * cfg.dx_phys)
                .collect();
            let ys: Vec<f64> = (0..ny)
                .map(|j| cfg.grid_origin[1] + ((j as f64) + 0.5) * cfg.dx_phys)
                .collect();
            let zs: Vec<f64> = (0..nz)
                .map(|k| cfg.grid_origin[2] + ((k as f64) + 0.5) * cfg.dx_phys)
                .collect();
            let geom_host = geom_run.to_vec();
            let mut vf = unpack_les_volume_field(
                "les_sdf_wake",
                xs,
                ys,
                zs,
                &state.to_vec(),
                Some(&geom_host),
                cfg.dx_phys,
            );
            vf.compute_derived_velocity_fields();
            Some(vf)
        } else {
            None
        };
        Ok((summary, table, field))
    }

    pub fn bake_sdf_geom(
        &self,
        body: &LesBodyKind,
        cfg: &LesSdfWakeConfig,
        sponge_mask: &Buffer<i32>,
    ) -> Result<Buffer<lg::Tuple2_17>, String> {
        let rt = self.runtime();
        let dims_raw = pack_dims(cfg.dims);
        let origin = lg::Vec3 {
            x: cfg.grid_origin[0] as f32,
            y: cfg.grid_origin[1] as f32,
            z: cfg.grid_origin[2] as f32,
        };
        match body {
            LesBodyKind::Brick(brick) => {
                let (pool, slots, coarse, bdims, bgeom) = upload_les_brick(rt, brick)?;
                self.kernels
                    .les0_sdf_two_level_geom(
                        &pool,
                        &slots,
                        &coarse,
                        bdims,
                        bgeom,
                        cfg.pose.to_les(),
                        dims_raw,
                        origin,
                        cfg.dx_phys as f32,
                        sponge_mask,
                    )
                    .map_err(|e| e.to_string())
            }
            LesBodyKind::Craft { brick, foils } => {
                let fallback;
                let bk = match brick {
                    Some(b) => b,
                    None => {
                        fallback = far_away_hull_brick();
                        &fallback
                    }
                };
                let (pool, slots, coarse, bdims, bgeom) = upload_les_brick(rt, bk)?;
                let foils_arr = pack_les_foils(foils);
                self.kernels
                    .les0_sdf_two_level_craft_geom(
                        &pool,
                        &slots,
                        &coarse,
                        bdims,
                        bgeom,
                        cfg.pose.to_les(),
                        foils_arr,
                        dims_raw,
                        origin,
                        cfg.dx_phys as f32,
                        sponge_mask,
                    )
                    .map_err(|e| e.to_string())
            }
        }
    }

    pub fn read_flow_diag(
        &self,
        state: &Buffer<lg::Tuple2_9>,
        bc_grid: &Buffer<i32>,
        nu0: f64,
    ) -> Result<LesFlowDiag, String> {
        let out = self
            .kernels
            .les5_flow_diagnostics(state, bc_grid, nu0 as f32)
            .map_err(|e| e.to_string())?;
        Ok(unpack_flow_diag(out))
    }

    pub fn read_sdf_diag(
        &self,
        state: &Buffer<lg::Tuple2_9>,
        geom: &Buffer<lg::Tuple2_17>,
        dims: lg::Tuple2_12,
        nu0: f64,
    ) -> Result<LesSdfDiag, String> {
        let out = self
            .kernels
            .les5_sdf_diagnostics(state, geom, dims, nu0 as f32)
            .map_err(|e| e.to_string())?;
        Ok(LesSdfDiag {
            flow: unpack_flow_diag(out._1),
            force: [out._2.x as f64, out._2.y as f64, out._2.z as f64],
        })
    }
}

fn unpack_les_volume_field(
    name: &str,
    xs: Vec<f64>,
    ys: Vec<f64>,
    zs: Vec<f64>,
    states: &[lg::Tuple2_9],
    geom: Option<&[lg::Tuple2_17]>,
    dx_phys: f64,
) -> VolumeFieldArtifact {
    let n = states.len();
    let mut rho_vec = Vec::with_capacity(n);
    let mut nu_sgs_vec = Vec::with_capacity(n);
    let mut velocity = Vec::with_capacity(n);
    for s in states {
        let pop = D3Q19Populations::from_raw(s._1);
        let mut rho = 0.0_f64;
        let mut ux = 0.0_f64;
        let mut uy = 0.0_f64;
        let mut uz = 0.0_f64;
        for i in 0..19 {
            let fi = pop.f[i];
            rho += fi;
            ux += D3Q19_C[i][0] * fi;
            uy += D3Q19_C[i][1] * fi;
            uz += D3Q19_C[i][2] * fi;
        }
        let inv_rho = if rho.abs() > 1.0e-12 { 1.0 / rho } else { 0.0 };
        rho_vec.push(rho as f32);
        nu_sgs_vec.push(s._2._2);
        velocity.push([
            (ux * inv_rho) as f32,
            (uy * inv_rho) as f32,
            (uz * inv_rho) as f32,
        ]);
    }
    let mut scalars = BTreeMap::new();
    scalars.insert("rho".to_string(), rho_vec);
    scalars.insert("nu_sgs".to_string(), nu_sgs_vec);
    if let Some(g_cells) = geom {
        let mut bc_vec = Vec::with_capacity(n);
        let mut phi_vec = Vec::with_capacity(n);
        for g in g_cells {
            bc_vec.push(g._1 as f32);
            phi_vec.push((g._2 as f64 * dx_phys) as f32);
        }
        scalars.insert("bc".to_string(), bc_vec);
        scalars.insert("phi".to_string(), phi_vec);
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

fn unpack_flow_diag(d: lg::Tuple2_16) -> LesFlowDiag {
    LesFlowDiag {
        mass: d._1._1 as f64,
        kinetic_energy: d._1._2.re as f64,
        max_nu_sgs_over_nu0: d._1._2.im as f64,
        momentum: [d._2.x as f64, d._2.y as f64, d._2.z as f64],
    }
}

fn pack_dims(dims: [usize; 3]) -> lg::Tuple2_12 {
    lg::Tuple2_12 {
        _1: dims[0] as i32,
        _2: lg::Tuple2_13 {
            _1: dims[1] as i32,
            _2: dims[2] as i32,
        },
    }
}

fn pack_mat3(m: [[f64; 3]; 3]) -> lg::Mat3 {
    lg::Mat3 {
        r0: lg::Vec3 { x: m[0][0] as f32, y: m[0][1] as f32, z: m[0][2] as f32 },
        r1: lg::Vec3 { x: m[1][0] as f32, y: m[1][1] as f32, z: m[1][2] as f32 },
        r2: lg::Vec3 { x: m[2][0] as f32, y: m[2][1] as f32, z: m[2][2] as f32 },
    }
}

pub fn pack_les_ctx(
    dims: [usize; 3],
    nu0: f64,
    sigma_hrr: f64,
    sgs: LesSgsModel,
    u_inf: [f64; 3],
    sponge_rate: f64,
) -> lg::Tuple2_11 {
    let (cv, cw) = sgs.weights();
    lg::Tuple2_11 {
        _1: pack_dims(dims),
        _2: lg::Tuple2_14 {
            _1: nu0 as f32,
            _2: lg::Tuple2_15 {
                _1: lg::Tuple2_7 {
                    _1: sigma_hrr as f32,
                    _2: lg::Complex { re: cv, im: cw },
                },
                _2: lg::Tuple2_10 {
                    _1: lg::Vec3 {
                        x: u_inf[0] as f32,
                        y: u_inf[1] as f32,
                        z: u_inf[2] as f32,
                    },
                    _2: sponge_rate as f32,
                },
            },
        },
    }
}

fn upload_les_brick(
    rt: &Runtime,
    brick: &SdfBrickArtifact,
) -> Result<
    (
        Buffer<f32>,
        Buffer<i32>,
        Buffer<f32>,
        lg::SdfTwoLevelDims,
        lg::SdfTwoLevelGeom_lay_F32,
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
    let bdims = lg::SdfTwoLevelDims {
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
    let bgeom = lg::SdfTwoLevelGeom_lay_F32 {
        fineOrigin: lg::Vec3 {
            x: m.origin[0] as f32,
            y: m.origin[1] as f32,
            z: m.origin[2] as f32,
        },
        fineSpacing: lg::Vec3 {
            x: m.spacing[0] as f32,
            y: m.spacing[1] as f32,
            z: m.spacing[2] as f32,
        },
        coarseOrigin: lg::Vec3 {
            x: m.coarse.origin[0] as f32,
            y: m.coarse.origin[1] as f32,
            z: m.coarse.origin[2] as f32,
        },
        coarseSpacing: lg::Vec3 {
            x: m.coarse.spacing[0] as f32,
            y: m.coarse.spacing[1] as f32,
            z: m.coarse.spacing[2] as f32,
        },
        symValue: m.sym_value as f32,
    };
    Ok((pool, slots, coarse, bdims, bgeom))
}
