//! Differentiable 3D cut-cell potential-flow hull wave resistance at fixed attitude (`hullwave_grad`)
//! and coupled 2-DOF free sinkage + trim equilibrium (`hullwave_grad_2dof`).

use std::collections::BTreeMap;

use lam_artifacts::{SdfBrickArtifact, TableArtifact, WaveFieldArtifact};
use lam_opt::{FdCheckReport, LbfgsConfig, LbfgsResult, lbfgs_b_minimize, verify_central_fd};
use lam_rt::{ActiveBackend, Backend, Buffer, Runtime};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::forward_common::pack_wsig5;
use crate::grid::{
    BrickBuffersF64, HullBrickMetrics, KelvinTables, TankGridSpec, pack_grid_cells_0dof,
    pack_grid_cells_2dof,
};
use crate::hullwave_grad_2dof_gen as g2;
use crate::hullwave_grad_gen as g0;

macro_rules! call_steady_grad_2dof {
    ($k2:expr, $method:ident, $sb:expr, $tank:expr, $cfg:expr, $mass:expr, $a_wp:expr, $i_l:expr, $bb:expr $(, $extra:expr)*) => {
        $k2.$method(
            &$sb.grid,
            &$sb.fs,
            &$sb.u0,
            g2::Complex_F64 { re: 0.0, im: 0.0 },
            &$sb.x_shape,
            $sb.wsig,
            &$sb.a_mat,
            &$sb.k_inv,
            &$sb.vy,
            &$sb.vy_inv,
            &$sb.nu_m,
            $tank.h_depth,
            $cfg.rho,
            $cfg.grav,
            $cfg.speed,
            $cfg.upwind,
            $cfg.beta_mix,
            $mass,
            $a_wp,
            $i_l,
            $sb.dims,
            $cfg.pcg_tol,
            $cfg.pcg_max_it,
            $cfg.conv_tol,
            $cfg.conv_max_it,
            0.0,
            0.0,
            &$bb.pool,
            &$bb.slots,
            &$bb.coarse,
            $bb.dims2,
            $bb.geom2,
            $cfg.pose.to_pose2(),
            $($extra,)*
        )
        .map_err(|e| e.to_string())
    };
}

macro_rules! call_steady_grad_2dof_transom {
    ($k2:expr, $method:ident, $sb:expr, $tank:expr, $cfg:expr, $mass:expr, $a_wp:expr, $i_l:expr, $tr:expr, $vs:expr, $bb:expr $(, $extra:expr)*) => {
        $k2.$method(
            &$sb.grid,
            &$sb.fs,
            &$sb.u0,
            g2::Complex_F64 { re: 0.0, im: 0.0 },
            &$sb.x_shape,
            $sb.wsig,
            &$sb.a_mat,
            &$sb.k_inv,
            &$sb.vy,
            &$sb.vy_inv,
            &$sb.nu_m,
            $tank.h_depth,
            $cfg.rho,
            $cfg.grav,
            $cfg.speed,
            $cfg.upwind,
            $cfg.beta_mix,
            $mass,
            $a_wp,
            $i_l,
            $sb.dims,
            $cfg.pcg_tol,
            $cfg.pcg_max_it,
            $cfg.conv_tol,
            $cfg.conv_max_it,
            0.0,
            0.0,
            $tr,
            $vs,
            &$bb.pool,
            &$bb.slots,
            &$bb.coarse,
            $bb.dims2,
            $bb.geom2,
            $cfg.pose.to_pose2(),
            $($extra,)*
        )
        .map_err(|e| e.to_string())
    };
}

macro_rules! call_steady_grad_0dof {
    ($k0:expr, $method:ident, $sb:expr, $tank:expr, $cfg:expr, $bb:expr $(, $extra:expr)*) => {
        $k0.$method(
            &$sb.grid,
            &$sb.fs,
            &$sb.u0,
            &$sb.x_shape,
            $sb.wsig,
            &$sb.a_mat,
            &$sb.k_inv,
            &$sb.vy,
            &$sb.vy_inv,
            &$sb.nu_m,
            $tank.h_depth,
            $cfg.rho,
            $cfg.grav,
            $cfg.speed,
            $cfg.upwind,
            $cfg.beta_mix,
            $sb.dims,
            $cfg.pcg_tol,
            $cfg.pcg_max_it,
            $cfg.conv_tol,
            $cfg.conv_max_it,
            0.0,
            0.0,
            &$bb.pool,
            &$bb.slots,
            &$bb.coarse,
            $bb.dims0,
            $bb.geom0,
            $cfg.pose.to_pose0(),
            $($extra,)*
        )
        .map_err(|e| e.to_string())
    };
}

/// Hull reference attitude in world tank coordinates (`+x` bow, `+y` port, `+z` up).
#[derive(Clone, Copy, Debug, Serialize, Deserialize, JsonSchema)]
pub struct HullPoseSpec {
    #[serde(default)]
    pub cg: [f64; 3],
    #[serde(default)]
    pub pivot: [f64; 3],
    /// Pitch trim angle about `+y` through `cg` [rad] (`> 0` bow-down).
    #[serde(default)]
    pub trim_rad: f64,
    /// Roll heel angle about `+x` through `cg` [rad].
    #[serde(default)]
    pub heel_rad: f64,
    #[serde(default)]
    pub demihull_offset: f64,
    /// Rotate brick 180 deg about `+z` (`q_pose * q_yaw180`) so canonical `forward = -x`
    /// bricks advance along HullWave's `+x` axis.
    #[serde(default)]
    pub yaw180: bool,
}

impl Default for HullPoseSpec {
    fn default() -> Self {
        Self {
            cg: [0.0, 0.0, 0.0],
            pivot: [0.0, 0.0, 0.0],
            trim_rad: 0.0,
            heel_rad: 0.0,
            demihull_offset: 0.0,
            yaw180: false,
        }
    }
}

impl HullPoseSpec {
    pub(crate) fn unit_quat(&self) -> (f64, f64, f64, f64) {
        let (st, ct) = (0.5 * self.trim_rad).sin_cos();
        let (sh, ch) = (0.5 * self.heel_rad).sin_cos();
        // q = q_trim(y) * q_heel(x)
        let w = ct * ch;
        let x = ct * sh;
        let y = st * ch;
        let z = -st * sh;
        if self.yaw180 {
            // Compose q * q_yaw180 where q_yaw180 = (0, 0, 0, 1): (-z, y, -x, w).
            (-z, y, -x, w)
        } else {
            (w, x, y, z)
        }
    }

    pub(crate) fn to_pose0(&self) -> g0::SdfPose_lay_F64 {
        let (w, x, y, z) = self.unit_quat();
        pack_sdf_pose!(g0, self, w, x, y, z)
    }

    pub(crate) fn to_pose2(&self) -> g2::SdfPose_lay_F64 {
        let (w, x, y, z) = self.unit_quat();
        pack_sdf_pose!(g2, self, w, x, y, z)
    }
}

macro_rules! pack_sdf_pose {
    ($m:ident, $self:expr, $w:expr, $x:expr, $y:expr, $z:expr) => {
        $m::SdfPose_lay_F64 {
            cg: $m::Vec3_F64 {
                x: $self.cg[0],
                y: $self.cg[1],
                z: $self.cg[2],
            },
            pivot: $m::Vec3_F64 {
                x: $self.pivot[0],
                y: $self.pivot[1],
                z: $self.pivot[2],
            },
            quat: $m::Quat2x2_F64 {
                wx: $m::Complex_F64 { re: $w, im: $x },
                yz: $m::Complex_F64 { re: $y, im: $z },
            },
            demihullOffset: $self.demihull_offset,
        }
    };
}
use pack_sdf_pose;

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct SteadyWaveConfig {
    /// Forward hull speed `u_frame` [m/s].
    pub speed: f64,
    #[serde(default = "default_rho")]
    pub rho: f64,
    #[serde(default = "default_grav")]
    pub grav: f64,
    #[serde(default = "default_upwind")]
    pub upwind: f64,
    #[serde(default = "default_beta_mix")]
    pub beta_mix: f64,
    #[serde(default = "default_pcg_tol")]
    pub pcg_tol: f64,
    #[serde(default = "default_pcg_max_it")]
    pub pcg_max_it: i32,
    #[serde(default = "default_conv_tol")]
    pub conv_tol: f64,
    #[serde(default = "default_conv_max_it")]
    pub conv_max_it: i32,
    #[serde(default)]
    pub pose: HullPoseSpec,
    /// Solve coupled 2-DOF free sinkage + trim equilibrium (`hullwave_grad_2dof`).
    #[serde(default)]
    pub free_2dof: bool,
    /// Vessel mass [kg] for 2-DOF equilibrium (`None` auto-resolves rest buoyancy `Fz(U=0)/g` on the grid).
    #[serde(default)]
    pub mass_kg: Option<f64>,
    /// Optional waterplane area scale `A_wp` [m^2] for 2-DOF step conditioning.
    #[serde(default)]
    pub a_wp: Option<f64>,
    /// Optional longitudinal waterplane inertia `I_L` [m^4] for 2-DOF step conditioning.
    #[serde(default)]
    pub i_l: Option<f64>,
    /// Optional wetted surface area `S_w` [m^2] for ITTC-57 viscous friction resistance estimate.
    #[serde(default)]
    pub wetted_area_m2: Option<f64>,
    /// Optional waterline length `L_wl` [m] for Froude number & ITTC-57 Reynolds number.
    #[serde(default)]
    pub waterline_length_m: Option<f64>,
    /// Kinematic viscosity [m^2/s] for ITTC-57 friction line (default fresh water `1.004e-6`).
    #[serde(default = "default_nu_m2_s")]
    pub nu_m2_s: f64,
}

fn default_rho() -> f64 {
    1000.0
}
fn default_grav() -> f64 {
    9.81
}
fn default_upwind() -> f64 {
    1.0
}
fn default_beta_mix() -> f64 {
    0.50
}
fn default_pcg_tol() -> f64 {
    1.0e-9
}
fn default_pcg_max_it() -> i32 {
    4000
}
fn default_conv_tol() -> f64 {
    1.0e-8
}
fn default_conv_max_it() -> i32 {
    180
}
fn default_nu_m2_s() -> f64 {
    1.004e-6
}

impl Default for SteadyWaveConfig {
    fn default() -> Self {
        Self {
            speed: 1.5,
            rho: default_rho(),
            grav: default_grav(),
            upwind: default_upwind(),
            beta_mix: default_beta_mix(),
            pcg_tol: default_pcg_tol(),
            pcg_max_it: default_pcg_max_it(),
            conv_tol: default_conv_tol(),
            conv_max_it: default_conv_max_it(),
            pose: HullPoseSpec::default(),
            free_2dof: false,
            mass_kg: None,
            a_wp: None,
            i_l: None,
            wetted_area_m2: None,
            waterline_length_m: None,
            nu_m2_s: default_nu_m2_s(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct LaplaceForceResult {
    pub backend: String,
    pub drag_rx_n: f64,
    pub fz_n: f64,
    pub my_nm: f64,
    pub d_cg: Option<[f64; 3]>,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct SteadyWaveResult {
    pub backend: String,
    pub speed_mps: f64,
    pub froude_number: f64,
    pub wave_drag_n: f64,
    pub friction_drag_n: f64,
    pub total_drag_n: f64,
    pub eff_power_w: f64,
    pub fz_n: f64,
    pub my_nm: f64,
    pub sinkage_m: f64,
    pub trim_rad: f64,
    pub trim_deg: f64,
    pub mass_kg: f64,
}

/// Converged 3D nonlinear potential-flow wave field `(eta, phi_s, phi_3d)` on the HullWave
/// sigma-grid `(x, y, sig)` for wake rendering (`WaveFieldArtifact`) and VOF warm-starting.
#[derive(Clone, Debug)]
pub struct SteadyWaveField {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub sig: Vec<f64>,
    pub h_depth: f64,
    /// Waterplane-filled free-surface elevation `eta[ix * ny + iy]` [m].
    pub eta: Vec<f64>,
    /// Waterplane-filled free-surface potential `phi_s[ix * ny + iy]` [m^2/s].
    pub phi_s: Vec<f64>,
    /// Converged 3D perturbation potential `phi[(ix * ny + iy) * nz + iz]` [m^2/s].
    pub phi_3d: Vec<f64>,
    pub speed_mps: f64,
    pub sinkage_m: f64,
    pub trim_rad: f64,
    pub yaw180: bool,
}

impl SteadyWaveField {
    /// Converts the free-surface elevation `eta(x, y)` into a canonical uniform-grid [`WaveFieldArtifact`]
    /// (bilinearly resampling stretched HullWave `(x, y)` coordinates onto uniform `(nx, ny)` spacing).
    /// When `self.yaw180` is true (HullWave ran with canonical `-x` forward brick rotated 180 deg),
    /// remaps `(x_hw, y_hw) -> (-x_hw, -y_hw)` so the exported wave field matches the original brick frame.
    pub fn to_wave_field_artifact(&self) -> Result<WaveFieldArtifact, String> {
        let nx = self.x.len();
        let ny = self.y.len();
        if nx < 2 || ny < 2 || self.eta.len() != nx * ny {
            return Err(format!(
                "SteadyWaveField invalid dims nx={nx}, ny={ny}, eta_len={}",
                self.eta.len()
            ));
        }
        let (xs, ys, eta_src): (Vec<f64>, Vec<f64>, Vec<f64>) = if self.yaw180 {
            let xs: Vec<f64> = self.x.iter().rev().map(|&v| -v).collect();
            let ys: Vec<f64> = self.y.iter().rev().map(|&v| -v).collect();
            let mut eta = vec![0.0f64; nx * ny];
            for ix in 0..nx {
                for iy in 0..ny {
                    eta[ix * ny + iy] = self.eta[(nx - 1 - ix) * ny + (ny - 1 - iy)];
                }
            }
            (xs, ys, eta)
        } else {
            (self.x.clone(), self.y.clone(), self.eta.clone())
        };

        let dx = (xs[nx - 1] - xs[0]) / ((nx - 1) as f64);
        let dy = (ys[ny - 1] - ys[0]) / ((ny - 1) as f64);
        let interp = |axis: &[f64], q: f64| -> (usize, usize, f64) {
            let n = axis.len();
            let qc = q.clamp(axis[0], axis[n - 1]);
            let i1 = axis.partition_point(|&v| v <= qc).clamp(1, n - 1);
            let i0 = i1 - 1;
            let t = ((qc - axis[i0]) / (axis[i1] - axis[i0]).max(1.0e-12)).clamp(0.0, 1.0);
            (i0, i1, t)
        };
        let mut eta_u = vec![0.0f32; nx * ny];
        for ix in 0..nx {
            let xq = xs[0] + (ix as f64) * dx;
            let (ix0, ix1, tx) = interp(&xs, xq);
            for iy in 0..ny {
                let yq = ys[0] + (iy as f64) * dy;
                let (iy0, iy1, ty) = interp(&ys, yq);
                let v = (1.0 - tx) * (1.0 - ty) * eta_src[ix0 * ny + iy0]
                    + tx * (1.0 - ty) * eta_src[ix1 * ny + iy0]
                    + (1.0 - tx) * ty * eta_src[ix0 * ny + iy1]
                    + tx * ty * eta_src[ix1 * ny + iy1];
                eta_u[ix * ny + iy] = v as f32;
            }
        }
        Ok(WaveFieldArtifact {
            name: "hullwave_steady".to_string(),
            nx,
            ny,
            origin: [xs[0], ys[0]],
            spacing: [dx, dy],
            sym_y: false,
            eta: eta_u,
        })
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct SteadyWaveGradResult {
    pub primal: SteadyWaveResult,
    pub d_cg: [f64; 3],
    pub d_mass: Option<f64>,
    pub d_pool: Vec<f64>,
    pub d_coarse: Vec<f64>,
}

/// Output and reverse-mode `@grad` sensitivities of `hw_grad_steady_2dof_transom_drag_f64`.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct Steady2DofTransomGradResult {
    pub total_drag_n: f64,
    pub sinkage_m: f64,
    pub trim_rad: f64,
    pub d_transom_cfg: [f64; 3],
    pub d_visc_cfg: [f64; 3],
    pub d_cg: [f64; 3],
    pub d_demihull_offset: f64,
    pub d_mass: f64,
    pub d_pool: Vec<f64>,
    pub d_coarse: Vec<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct WavePolarConfig {
    pub speeds: Vec<f64>,
    #[serde(flatten)]
    pub base: SteadyWaveConfig,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct WavePolarSummary {
    pub backend: String,
    pub n_speeds: usize,
    pub resolved_mass_kg: f64,
    pub peak_wave_drag_n: f64,
    pub max_total_drag_n: f64,
    pub max_eff_power_w: f64,
}

/// Solver bundle for `hullwave_grad` and `hullwave_grad_2dof`.
///
/// Automatically routes `@grad` reverse-mode backward passes onto `Backend::Cpu` when the primary
/// runtime uses `Backend::Metal` (avoiding Metal's `faultBits = 17` steady-adjoint cap and
/// `faultBits = 1` sticky div-by-zero flag while executing forward passes on the configured backend).
pub struct HullwaveGradSolver {
    kernels0: g0::HullwaveGradKernels,
    kernels2: g2::HullwaveGrad2dofKernels,
    cpu_fallback: Option<(g0::HullwaveGradKernels, g2::HullwaveGrad2dofKernels)>,
}

impl HullwaveGradSolver {
    pub fn new(rt: &Runtime) -> Result<Self, String> {
        let kernels0 = g0::HullwaveGradKernels::new(rt).map_err(|e| e.to_string())?;
        let kernels2 = g2::HullwaveGrad2dofKernels::new(rt).map_err(|e| e.to_string())?;
        let cpu_fallback = if rt.backend() != ActiveBackend::Cpu {
            let cpu_rt = Runtime::new(Backend::Cpu).map_err(|e| e.to_string())?;
            let k0 = g0::HullwaveGradKernels::new(&cpu_rt).map_err(|e| e.to_string())?;
            let k2 = g2::HullwaveGrad2dofKernels::new(&cpu_rt).map_err(|e| e.to_string())?;
            Some((k0, k2))
        } else {
            None
        };
        Ok(Self {
            kernels0,
            kernels2,
            cpu_fallback,
        })
    }

    pub fn runtime(&self) -> &Runtime {
        self.kernels0.runtime()
    }

    fn ad_kernels(&self) -> (&g0::HullwaveGradKernels, &g2::HullwaveGrad2dofKernels) {
        if let Some((k0, k2)) = &self.cpu_fallback {
            (k0, k2)
        } else {
            (&self.kernels0, &self.kernels2)
        }
    }

    /// Evaluates flat-free-surface Cut-Cell Laplace objective `J = Rx + w_fz * Fz + w_my * My`.
    pub fn eval_laplace_objective(
        &self,
        tank: &TankGridSpec,
        brick: &SdfBrickArtifact,
        u_frame: f64,
        rho: f64,
        grav: f64,
        pose: HullPoseSpec,
        pcg_tol: f64,
        pcg_max_it: i32,
        w_fz: f64,
        w_my: f64,
    ) -> Result<f64, String> {
        tank.validate()?;
        let rt = self.runtime();
        let (nx, ny, nz) = tank.dims();
        let n = nx * ny * nz;
        let cells = pack_grid_cells_0dof(tank);
        let grid_buf = rt.buffer_from_slice(&cells).map_err(|e| e.to_string())?;
        let zero_n = rt.alloc_zeroed::<f64>(n).map_err(|e| e.to_string())?;
        let bb = BrickBuffersF64::from_artifact(rt, brick)?;
        let dims_tuple = g0::Tuple2::new(
            nx as i32,
            g0::Tuple2_2::new(ny as i32, nz as i32),
        );
        self.kernels0
            .hw_grad_laplace_drag_f64(
                &grid_buf,
                &zero_n,
                &zero_n,
                tank.h_depth,
                rho,
                grav,
                u_frame,
                dims_tuple,
                pcg_tol,
                pcg_max_it,
                w_fz,
                w_my,
                &bb.pool,
                &bb.slots,
                &bb.coarse,
                bb.dims0,
                bb.geom0,
                pose.to_pose0(),
            )
            .map_err(|e| e.to_string())
    }

    /// Evaluates flat-free-surface `(Rx, Fz, My)` plus optional `@grad` VJP gradients of `Rx + w_fz*Fz + w_my*My`.
    pub fn eval_laplace_forces_and_grad(
        &self,
        tank: &TankGridSpec,
        brick: &SdfBrickArtifact,
        u_frame: f64,
        rho: f64,
        grav: f64,
        pose: HullPoseSpec,
        pcg_tol: f64,
        pcg_max_it: i32,
        w_fz: f64,
        w_my: f64,
    ) -> Result<(LaplaceForceResult, Vec<f64>, Vec<f64>), String> {
        tank.validate()?;
        let (k0, _) = self.ad_kernels();
        let rt = k0.runtime();
        let (nx, ny, nz) = tank.dims();
        let n = nx * ny * nz;
        let cells = pack_grid_cells_0dof(tank);
        let grid_buf = rt.buffer_from_slice(&cells).map_err(|e| e.to_string())?;
        let zero_n = rt.alloc_zeroed::<f64>(n).map_err(|e| e.to_string())?;
        let bb = BrickBuffersF64::from_artifact(rt, brick)?;
        let dims_tuple = g0::Tuple2::new(
            nx as i32,
            g0::Tuple2_2::new(ny as i32, nz as i32),
        );
        let (j_val, grad) = k0
            .hw_grad_laplace_drag_f64_vjp(
                &grid_buf,
                &zero_n,
                &zero_n,
                tank.h_depth,
                rho,
                grav,
                u_frame,
                dims_tuple,
                pcg_tol,
                pcg_max_it,
                w_fz,
                w_my,
                &bb.pool,
                &bb.slots,
                &bb.coarse,
                bb.dims0,
                bb.geom0,
                pose.to_pose0(),
                1.0,
            )
            .map_err(|e| e.to_string())?;

        // Exact ABI mapping from `HwGradLaplaceDragF64Grad`:
        // `d_pcg_tol` = dJ/d(wFz) = Fz, `d_pcg_max_it` = dJ/d(wMy) = My,
        // `d_w_fz` = dJ/d(pool), `d_w_my` = dJ/d(coarse), `d_slots` = dJ/d(pose)!
        let fz = grad.d_pcg_tol;
        let my = grad.d_pcg_max_it;
        let rx = j_val - w_fz * fz - w_my * my;
        let d_cg = [grad.d_slots.cg.x, grad.d_slots.cg.y, grad.d_slots.cg.z];

        Ok((
            LaplaceForceResult {
                backend: rt.backend().to_string(),
                drag_rx_n: rx,
                fz_n: fz,
                my_nm: my,
                d_cg: Some(d_cg),
            },
            grad.d_w_fz.to_vec(),
            grad.d_w_my.to_vec(),
        ))
    }

    /// Evaluates calm-water rest buoyancy `Fz(U=0)` [N] on `tank`.
    pub fn calm_water_buoyancy(
        &self,
        tank: &TankGridSpec,
        brick: &SdfBrickArtifact,
        rho: f64,
        grav: f64,
        pose: HullPoseSpec,
    ) -> Result<f64, String> {
        self.eval_laplace_objective(tank, brick, 0.0, rho, grav, pose, 1.0e-11, 800, 1.0, 0.0)
    }

    fn resolve_2dof_mass(
        &self,
        tank: &TankGridSpec,
        brick: &SdfBrickArtifact,
        cfg: &SteadyWaveConfig,
    ) -> Result<f64, String> {
        match cfg.mass_kg {
            Some(m) if m.is_finite() && m > 0.0 => Ok(m),
            Some(m) => Err(format!("SteadyWaveConfig.mass_kg must be finite and > 0 (got {m})")),
            None => {
                let fz0 = self.calm_water_buoyancy(tank, brick, cfg.rho, cfg.grav, cfg.pose)?;
                if !fz0.is_finite() || fz0 <= 1.0e-6 {
                    return Err(
                        "hull has zero submerged buoyancy at reference pose; lower pose.cg.z or check brick"
                            .to_string(),
                    );
                }
                Ok(fz0 / cfg.grav)
            }
        }
    }

    fn validate_steady_cfg(cfg: &SteadyWaveConfig) -> Result<(), String> {
        if !cfg.speed.is_finite() || cfg.speed <= 0.0 {
            return Err(format!(
                "SteadyWaveConfig.speed must be finite and > 0 (got {})",
                cfg.speed
            ));
        }
        if !cfg.rho.is_finite() || cfg.rho <= 0.0 {
            return Err(format!(
                "SteadyWaveConfig.rho must be finite and > 0 (got {})",
                cfg.rho
            ));
        }
        if !cfg.grav.is_finite() || cfg.grav <= 0.0 {
            return Err(format!(
                "SteadyWaveConfig.grav must be finite and > 0 (got {})",
                cfg.grav
            ));
        }
        if !cfg.nu_m2_s.is_finite() || cfg.nu_m2_s <= 0.0 {
            return Err(format!(
                "SteadyWaveConfig.nu_m2_s must be finite and > 0 (got {})",
                cfg.nu_m2_s
            ));
        }
        if !cfg.pose.demihull_offset.is_finite() || cfg.pose.demihull_offset < 0.0 {
            return Err(format!(
                "SteadyWaveConfig.pose.demihull_offset must be finite and >= 0 (got {})",
                cfg.pose.demihull_offset
            ));
        }
        Ok(())
    }

    fn validate_steady_for_brick(
        brick: &SdfBrickArtifact,
        cfg: &SteadyWaveConfig,
    ) -> Result<(), String> {
        Self::validate_steady_cfg(cfg)?;
        if cfg.pose.demihull_offset > 1.0e-9 && brick.meta.sym_axis != 1 {
            return Err(format!(
                "catamaran demihull_offset={} requires a port-starboard symmetric SDF brick (sym_axis == 1, got {})",
                cfg.pose.demihull_offset, brick.meta.sym_axis
            ));
        }
        Ok(())
    }

    /// Solves nonlinear steady wave resistance at `cfg.speed` (either fixed attitude or 2-DOF free sinkage+trim).
    pub fn eval_steady(
        &self,
        tank: &TankGridSpec,
        brick: &SdfBrickArtifact,
        cfg: &SteadyWaveConfig,
    ) -> Result<SteadyWaveResult, String> {
        Self::validate_steady_for_brick(brick, cfg)?;
        let kelvin = KelvinTables::build(tank, cfg.speed, cfg.upwind, cfg.grav)?;
        self.eval_steady_with_kelvin(tank, &kelvin, brick, cfg)
    }

    /// Evaluates steady nonlinear cut-cell wave resistance AND returns the converged 3D potential-flow
    /// state `(eta, phi_s, phi_3d, sinkage, trim)` in a single Anderson solve.
    pub fn eval_steady_with_fields(
        &self,
        tank: &TankGridSpec,
        brick: &SdfBrickArtifact,
        cfg: &SteadyWaveConfig,
    ) -> Result<(SteadyWaveResult, SteadyWaveField), String> {
        Self::validate_steady_for_brick(brick, cfg)?;
        let kelvin = KelvinTables::build(tank, cfg.speed, cfg.upwind, cfg.grav)?;
        self.eval_steady_with_kelvin_fields(tank, &kelvin, brick, cfg)
    }

    pub fn eval_steady_with_kelvin(
        &self,
        tank: &TankGridSpec,
        kelvin: &KelvinTables,
        brick: &SdfBrickArtifact,
        cfg: &SteadyWaveConfig,
    ) -> Result<SteadyWaveResult, String> {
        let (res, _field) = self.eval_steady_with_kelvin_fields(tank, kelvin, brick, cfg)?;
        Ok(res)
    }

    pub fn eval_steady_with_kelvin_fields(
        &self,
        tank: &TankGridSpec,
        kelvin: &KelvinTables,
        brick: &SdfBrickArtifact,
        cfg: &SteadyWaveConfig,
    ) -> Result<(SteadyWaveResult, SteadyWaveField), String> {
        Self::validate_steady_for_brick(brick, cfg)?;
        let l_wl = cfg
            .waterline_length_m
            .unwrap_or_else(|| estimate_brick_length(brick));
        let fn_num = cfg.speed.abs() / (cfg.grav * l_wl.max(1.0e-6)).sqrt();
        let r_fric = cfg.wetted_area_m2.map_or(0.0, |s_w| {
            ittc57_friction_drag(cfg.speed, l_wl, s_w, cfg.rho, cfg.nu_m2_s)
        });

        let rt = self.runtime();
        let bb = BrickBuffersF64::from_artifact(rt, brick)?;

        if cfg.free_2dof {
            let mass = self.resolve_2dof_mass(tank, brick, cfg)?;
            let (a_wp, i_l) = resolve_awp_il(brick, cfg);
            let sb = SteadyBufs2::upload(rt, tank, kelvin)?;

            let (u_buf, phi_buf, out_vec) = self
                .kernels2
                .hw_steady_2dof_fields_f64(
                    &sb.grid,
                    &sb.fs,
                    &sb.u0,
                    g2::Complex_F64 { re: 0.0, im: 0.0 },
                    &sb.x_shape,
                    sb.wsig,
                    &sb.a_mat,
                    &sb.k_inv,
                    &sb.vy,
                    &sb.vy_inv,
                    &sb.nu_m,
                    tank.h_depth,
                    cfg.rho,
                    cfg.grav,
                    cfg.speed,
                    cfg.upwind,
                    cfg.beta_mix,
                    mass,
                    a_wp,
                    i_l,
                    sb.dims,
                    cfg.pcg_tol,
                    cfg.pcg_max_it,
                    cfg.conv_tol,
                    cfg.conv_max_it,
                    &bb.pool,
                    &bb.slots,
                    &bb.coarse,
                    bb.dims2,
                    bb.geom2,
                    cfg.pose.to_pose2(),
                )
                .map_err(|e| e.to_string())?;

            let (rx, sinkage, trim_rad) = (out_vec.x, out_vec.y, out_vec.z);
            let u_vec = u_buf.to_vec();
            let res = build_steady_result(
                rt, cfg, fn_num, r_fric, rx, mass * cfg.grav, 0.0, sinkage, trim_rad, mass,
            );
            let field = SteadyWaveField {
                x: tank.x.clone(),
                y: tank.y.clone(),
                sig: tank.sig.clone(),
                h_depth: tank.h_depth,
                eta: u_vec.iter().map(|c| c.re).collect(),
                phi_s: u_vec.iter().map(|c| c.im * cfg.speed).collect(),
                phi_3d: phi_buf.to_vec(),
                speed_mps: cfg.speed,
                sinkage_m: sinkage,
                trim_rad,
                yaw180: cfg.pose.yaw180,
            };
            Ok((res, field))
        } else {
            let sb = SteadyBufs0::upload(rt, tank, kelvin)?;

            let (u_buf, phi_buf, frc) = self
                .kernels0
                .hw_steady_wave_fields_f64(
                    &sb.grid,
                    &sb.fs,
                    &sb.u0,
                    &sb.x_shape,
                    sb.wsig,
                    &sb.a_mat,
                    &sb.k_inv,
                    &sb.vy,
                    &sb.vy_inv,
                    &sb.nu_m,
                    tank.h_depth,
                    cfg.rho,
                    cfg.grav,
                    cfg.speed,
                    cfg.upwind,
                    cfg.beta_mix,
                    sb.dims,
                    cfg.pcg_tol,
                    cfg.pcg_max_it,
                    cfg.conv_tol,
                    cfg.conv_max_it,
                    &bb.pool,
                    &bb.slots,
                    &bb.coarse,
                    bb.dims0,
                    bb.geom0,
                    cfg.pose.to_pose0(),
                )
                .map_err(|e| e.to_string())?;

            let (rx, fz, my) = (frc.x, frc.y, frc.z);
            let u_vec = u_buf.to_vec();
            let res = build_steady_result(
                rt, cfg, fn_num, r_fric, rx, fz, my, 0.0, cfg.pose.trim_rad, fz / cfg.grav,
            );
            let field = SteadyWaveField {
                x: tank.x.clone(),
                y: tank.y.clone(),
                sig: tank.sig.clone(),
                h_depth: tank.h_depth,
                eta: u_vec.iter().map(|c| c.re).collect(),
                phi_s: u_vec.iter().map(|c| c.im * cfg.speed).collect(),
                phi_3d: phi_buf.to_vec(),
                speed_mps: cfg.speed,
                sinkage_m: 0.0,
                trim_rad: cfg.pose.trim_rad,
                yaw180: cfg.pose.yaw180,
            };
            Ok((res, field))
        }
    }

    /// Evaluates full implicit-function-theorem `@grad` reverse-mode gradients of steady wave drag
    /// wrt hull `SDFBrick` (`pool`, `coarse`), `pose.cg`, and (in 2-DOF mode) `mass`.
    pub fn eval_steady_vjp(
        &self,
        tank: &TankGridSpec,
        brick: &SdfBrickArtifact,
        cfg: &SteadyWaveConfig,
    ) -> Result<SteadyWaveGradResult, String> {
        Self::validate_steady_for_brick(brick, cfg)?;
        let kelvin = KelvinTables::build(tank, cfg.speed, cfg.upwind, cfg.grav)?;
        let pool_f64: Vec<f64> = if brick.pool.is_empty() {
            let e = brick.meta.block_size.max(4) + 2;
            vec![0.0; e * e * e]
        } else {
            brick.pool.iter().map(|&v| v as f64).collect()
        };
        let coarse_f64: Vec<f64> = brick.coarse.iter().map(|&v| v as f64).collect();
        self.eval_steady_vjp_f64_buffers(
            tank,
            &kelvin,
            brick,
            &pool_f64,
            &coarse_f64,
            cfg,
            None,
            None,
            None,
        )
    }

    /// Evaluates 2-DOF steady drag with wet-to-dry stern transom ventilation (`transom_cfg = [x_tr, z_tr, c_base]`)
    /// and ITTC-78 viscous friction (`visc_cfg = [1+k, l_wl, nu_1e6]`) via `hw_grad_steady_2dof_transom_drag_f64`.
    pub fn eval_steady_2dof_transom(
        &self,
        tank: &TankGridSpec,
        brick: &SdfBrickArtifact,
        cfg: &SteadyWaveConfig,
        transom_cfg: [f64; 3],
        visc_cfg: [f64; 3],
    ) -> Result<f64, String> {
        Self::validate_steady_for_brick(brick, cfg)?;
        let kelvin = KelvinTables::build(tank, cfg.speed, cfg.upwind, cfg.grav)?;
        let (_, k2) = self.ad_kernels();
        let rt = k2.runtime();
        let bb = BrickBuffersF64::from_artifact(rt, brick)?;
        let mass = self.resolve_2dof_mass(tank, brick, cfg)?;
        let (a_wp, i_l) = resolve_awp_il(brick, cfg);
        let sb = SteadyBufs2::upload(rt, tank, &kelvin)?;
        let tr = g2::Vec3_F64 { x: transom_cfg[0], y: transom_cfg[1], z: transom_cfg[2] };
        let vs = g2::Vec3_F64 { x: visc_cfg[0], y: visc_cfg[1], z: visc_cfg[2] };
        call_steady_grad_2dof_transom!(
            k2, hw_grad_steady_2dof_transom_drag_f64, sb, tank, cfg, mass, a_wp, i_l, tr, vs, bb
        )
    }

    /// Evaluates 2-DOF steady transom + ITTC-78 viscous drag and its full `@grad` reverse-mode
    /// sensitivities wrt `transom_cfg`, `visc_cfg`, `pose.cg`, `pose.demihull_offset`, `mass`,
    /// and `SDFBrick` (`pool`, `coarse`) via `hw_grad_steady_2dof_transom_drag_f64_vjp`.
    pub fn eval_steady_2dof_transom_vjp(
        &self,
        tank: &TankGridSpec,
        brick: &SdfBrickArtifact,
        cfg: &SteadyWaveConfig,
        transom_cfg: [f64; 3],
        visc_cfg: [f64; 3],
    ) -> Result<Steady2DofTransomGradResult, String> {
        Self::validate_steady_for_brick(brick, cfg)?;
        let kelvin = KelvinTables::build(tank, cfg.speed, cfg.upwind, cfg.grav)?;
        let (_, k2) = self.ad_kernels();
        let rt = k2.runtime();
        let bb = BrickBuffersF64::from_artifact(rt, brick)?;
        let mass = self.resolve_2dof_mass(tank, brick, cfg)?;
        let (a_wp, i_l) = resolve_awp_il(brick, cfg);
        let sb = SteadyBufs2::upload(rt, tank, &kelvin)?;
        let tr = g2::Vec3_F64 { x: transom_cfg[0], y: transom_cfg[1], z: transom_cfg[2] };
        let vs = g2::Vec3_F64 { x: visc_cfg[0], y: visc_cfg[1], z: visc_cfg[2] };
        let (total_drag_n, grad) = call_steady_grad_2dof_transom!(
            k2, hw_grad_steady_2dof_transom_drag_f64_vjp, sb, tank, cfg, mass, a_wp, i_l, tr, vs, bb, 1.0
        )?;
        // Note: lam Rust bindgen names Grad fields from primal params skipping non-diff I32 inputs
        // (dims, pcgMaxIt, convMaxIt, slots, brickDims), so:
        //   d_pcg_max_it  -> wZ (= sinkage),    d_conv_tol    -> wTh (= trim),
        //   d_conv_max_it -> d_transom_cfg,     d_w_z         -> d_visc_cfg,
        //   d_w_th        -> d_pool,            d_transom_cfg -> d_coarse,
        //   d_visc_cfg    -> d_brick_geom,      d_pool        -> d_pose.
        Ok(Steady2DofTransomGradResult {
            total_drag_n,
            sinkage_m: grad.d_pcg_max_it,
            trim_rad: grad.d_conv_tol,
            d_transom_cfg: [grad.d_conv_max_it.x, grad.d_conv_max_it.y, grad.d_conv_max_it.z],
            d_visc_cfg: [grad.d_w_z.x, grad.d_w_z.y, grad.d_w_z.z],
            d_cg: [grad.d_pool.cg.x, grad.d_pool.cg.y, grad.d_pool.cg.z],
            d_demihull_offset: grad.d_pool.demihullOffset,
            d_mass: grad.d_mass,
            d_pool: grad.d_w_th.to_vec(),
            d_coarse: grad.d_transom_cfg.to_vec(),
        })
    }

    /// Sweeps a steady resistance polar across `cfg.speeds` and emits a [`TableArtifact`] compatible with `self_prop.solve`.
    pub fn sweep_speed_polar(
        &self,
        tank: &TankGridSpec,
        brick: &SdfBrickArtifact,
        cfg: &WavePolarConfig,
    ) -> Result<(WavePolarSummary, TableArtifact), String> {
        if cfg.speeds.is_empty() {
            return Err("WavePolarConfig.speeds must contain at least one speed".to_string());
        }
        let mut step_cfg = cfg.base.clone();
        if step_cfg.free_2dof && step_cfg.mass_kg.is_none() {
            step_cfg.speed = cfg.speeds[0];
            Self::validate_steady_cfg(&step_cfg)?;
            step_cfg.mass_kg = Some(self.resolve_2dof_mass(tank, brick, &step_cfg)?);
        }

        let mut results = Vec::with_capacity(cfg.speeds.len());
        for &u in &cfg.speeds {
            step_cfg.speed = u;
            results.push(self.eval_steady(tank, brick, &step_cfg)?);
        }

        Ok(build_wave_polar_output(
            self.runtime().backend(),
            "Steady Hull Resistance Polar",
            step_cfg.mass_kg.unwrap_or(0.0),
            &results,
        ))
    }

    /// Evaluates primal steady wave drag `Rw` [N] from explicit `f64` `pool` & `coarse` slices
    /// without launching a reverse-mode VJP tape (used by central-FD checks).
    #[allow(clippy::too_many_arguments)]
    fn eval_steady_primal_f64_buffers(
        &self,
        tank: &TankGridSpec,
        kelvin: &KelvinTables,
        brick: &SdfBrickArtifact,
        pool_f64: &[f64],
        coarse_f64: &[f64],
        cfg: &SteadyWaveConfig,
        mass_opt: Option<f64>,
        hydro_dims: Option<(f64, f64, f64)>,
        transom_visc: Option<([f64; 3], [f64; 3])>,
    ) -> Result<f64, String> {
        let (k0, k2) = self.ad_kernels();
        let rt = k0.runtime();
        let bb = BrickBuffersF64::from_slices(rt, &brick.meta, pool_f64, &brick.slots, coarse_f64)?;
        if cfg.free_2dof {
            let mass = match mass_opt {
                Some(m) => m,
                None => self.resolve_2dof_mass(tank, brick, cfg)?,
            };
            let (a_wp, i_l) = match hydro_dims {
                Some((_, a, i)) => (a, i),
                None => resolve_awp_il(brick, cfg),
            };
            let sb = SteadyBufs2::upload(rt, tank, kelvin)?;
            if let Some((tr_cfg, vs_cfg)) = transom_visc {
                let tr = g2::Vec3_F64 { x: tr_cfg[0], y: tr_cfg[1], z: tr_cfg[2] };
                let vs = g2::Vec3_F64 { x: vs_cfg[0], y: vs_cfg[1], z: vs_cfg[2] };
                call_steady_grad_2dof_transom!(
                    k2, hw_grad_steady_2dof_transom_drag_f64, sb, tank, cfg, mass, a_wp, i_l, tr, vs, bb
                )
            } else {
                call_steady_grad_2dof!(k2, hw_grad_steady_2dof_wave_drag_f64, sb, tank, cfg, mass, a_wp, i_l, bb)
            }
        } else {
            let sb = SteadyBufs0::upload(rt, tank, kelvin)?;
            call_steady_grad_0dof!(k0, hw_grad_steady_wave_drag_f64, sb, tank, cfg, bb)
        }
    }

    /// Evaluates full `@grad` reverse-mode gradients of steady wave drag from explicit `f64`
    /// `pool` & `coarse` slices (avoids `f32` quantization during L-BFGS line searches and FD checks).
    #[allow(clippy::too_many_arguments)]
    fn eval_steady_vjp_f64_buffers(
        &self,
        tank: &TankGridSpec,
        kelvin: &KelvinTables,
        brick: &SdfBrickArtifact,
        pool_f64: &[f64],
        coarse_f64: &[f64],
        cfg: &SteadyWaveConfig,
        mass_opt: Option<f64>,
        hydro_dims: Option<(f64, f64, f64)>,
        transom_visc: Option<([f64; 3], [f64; 3])>,
    ) -> Result<SteadyWaveGradResult, String> {
        let (k0, k2) = self.ad_kernels();
        let rt = k0.runtime();
        let bb = BrickBuffersF64::from_slices(rt, &brick.meta, pool_f64, &brick.slots, coarse_f64)?;
        let (l_wl, a_wp_pre, i_l_pre) = match hydro_dims {
            Some(v) => v,
            None => {
                let hm = HullBrickMetrics::from_brick(brick);
                (
                    cfg.waterline_length_m.unwrap_or(hm.length),
                    cfg.a_wp.unwrap_or(1.25 * hm.a_wp).max(1.0e-4),
                    cfg.i_l.unwrap_or(1.25 * hm.i_l).max(1.0e-6),
                )
            }
        };
        let fn_num = cfg.speed.abs() / (cfg.grav * l_wl.max(1.0e-6)).sqrt();
        let r_fric = cfg.wetted_area_m2.map_or(0.0, |s_w| {
            ittc57_friction_drag(cfg.speed, l_wl, s_w, cfg.rho, cfg.nu_m2_s)
        });

        if cfg.free_2dof {
            let mass = match mass_opt {
                Some(m) => m,
                None => self.resolve_2dof_mass(tank, brick, cfg)?,
            };
            let sb = SteadyBufs2::upload(rt, tank, kelvin)?;
            if let Some((tr_cfg, vs_cfg)) = transom_visc {
                let tr = g2::Vec3_F64 { x: tr_cfg[0], y: tr_cfg[1], z: tr_cfg[2] };
                let vs = g2::Vec3_F64 { x: vs_cfg[0], y: vs_cfg[1], z: vs_cfg[2] };
                let (rtot, grad) = call_steady_grad_2dof_transom!(
                    k2, hw_grad_steady_2dof_transom_drag_f64_vjp, sb, tank, cfg, mass, a_wp_pre, i_l_pre, tr, vs, bb, 1.0
                )?;
                let (sinkage, trim_rad) = (grad.d_pcg_max_it, grad.d_conv_tol);
                // rtot already includes live ITTC-78 viscous friction; report r_fric = 0 in build_steady_result so total_drag_n == rtot
                return Ok(SteadyWaveGradResult {
                    primal: build_steady_result(
                        rt, cfg, fn_num, 0.0, rtot, mass * cfg.grav, 0.0, sinkage, trim_rad, mass,
                    ),
                    d_cg: [grad.d_pool.cg.x, grad.d_pool.cg.y, grad.d_pool.cg.z],
                    d_mass: Some(grad.d_mass),
                    d_pool: grad.d_w_th.to_vec(),
                    d_coarse: grad.d_transom_cfg.to_vec(),
                });
            }
            let (rx, grad) = call_steady_grad_2dof!(
                k2, hw_grad_steady_2dof_wave_drag_f64_vjp, sb, tank, cfg, mass, a_wp_pre, i_l_pre, bb, 1.0
            )?;

            let (sinkage, trim_rad) = (grad.d_pcg_max_it, grad.d_conv_tol);
            Ok(SteadyWaveGradResult {
                primal: build_steady_result(
                    rt, cfg, fn_num, r_fric, rx, mass * cfg.grav, 0.0, sinkage, trim_rad, mass,
                ),
                d_cg: [grad.d_pool.cg.x, grad.d_pool.cg.y, grad.d_pool.cg.z],
                d_mass: Some(grad.d_mass),
                d_pool: grad.d_conv_max_it.to_vec(),
                d_coarse: grad.d_w_z.to_vec(),
            })
        } else {
            let sb = SteadyBufs0::upload(rt, tank, kelvin)?;
            let (rx, grad) = call_steady_grad_0dof!(
                k0, hw_grad_steady_wave_drag_f64_vjp, sb, tank, cfg, bb, 1.0
            )?;

            let (fz, my) = (grad.d_pcg_max_it, grad.d_conv_tol);
            Ok(SteadyWaveGradResult {
                primal: build_steady_result(
                    rt, cfg, fn_num, r_fric, rx, fz, my, 0.0, cfg.pose.trim_rad, fz / cfg.grav,
                ),
                d_cg: [grad.d_pool.cg.x, grad.d_pool.cg.y, grad.d_pool.cg.z],
                d_mass: None,
                d_pool: grad.d_conv_max_it.to_vec(),
                d_coarse: grad.d_w_fz.to_vec(),
            })
        }
    }

    /// Optimizes 3 smooth compactly-supported longitudinal hull SDF morph modes
    /// (`c_prism`, `c_lcb`, `c_rocker`, keeping bow & stern endpoints invariant) via `@grad`
    /// L-BFGS-B (`hullwave_grad{,_2dof}.lay`) to minimize steady wave resistance.
    pub fn optimize_hull_shape(
        &self,
        tank: &TankGridSpec,
        brick: &SdfBrickArtifact,
        opt_cfg: &HullWaveOptConfig,
    ) -> Result<(SdfBrickArtifact, HullWaveOptReport), String> {
        self.optimize_hull_shape_impl::<fn(HullWaveOptProgress) -> Result<(), String>>(
            tank, brick, opt_cfg, None,
        )
    }

    pub fn optimize_hull_shape_with_progress<F>(
        &self,
        tank: &TankGridSpec,
        brick: &SdfBrickArtifact,
        opt_cfg: &HullWaveOptConfig,
        mut on_progress: F,
    ) -> Result<(SdfBrickArtifact, HullWaveOptReport), String>
    where
        F: FnMut(HullWaveOptProgress) -> Result<(), String>,
    {
        self.optimize_hull_shape_impl(tank, brick, opt_cfg, Some(&mut on_progress))
    }

    fn optimize_hull_shape_impl<F>(
        &self,
        tank: &TankGridSpec,
        brick: &SdfBrickArtifact,
        opt_cfg: &HullWaveOptConfig,
        mut on_progress: Option<&mut F>,
    ) -> Result<(SdfBrickArtifact, HullWaveOptReport), String>
    where
        F: FnMut(HullWaveOptProgress) -> Result<(), String>,
    {
        Self::validate_steady_cfg(&opt_cfg.steady)?;
        if !opt_cfg.max_morph_m.is_finite() || opt_cfg.max_morph_m <= 0.0 {
            return Err(format!(
                "HullWaveOptConfig.max_morph_m must be finite and > 0 (got {})",
                opt_cfg.max_morph_m
            ));
        }
        if !opt_cfg.reg_weight.is_finite() || opt_cfg.reg_weight < 0.0 {
            return Err(format!(
                "HullWaveOptConfig.reg_weight must be finite and >= 0 (got {})",
                opt_cfg.reg_weight
            ));
        }

        // Validate and construct per-speed `(SteadyWaveConfig, KelvinTables, normalized_weight)`.
        // Each speed MUST have its own `KelvinTables::build` because the Kelvin free-surface
        // operator `a_mat` and DtN preconditioner `k_inv` depend explicitly on `u_eff` (`k_0 = g/U^2`).
        let speed_points: Vec<(SteadyWaveConfig, KelvinTables, f64)> =
            if !opt_cfg.speeds.is_empty() {
                let n_sp = opt_cfg.speeds.len();
                let raw_w: Vec<f64> = if opt_cfg.speed_weights.is_empty() {
                    vec![1.0; n_sp]
                } else {
                    if opt_cfg.speed_weights.len() != n_sp {
                        return Err(format!(
                            "HullWaveOptConfig.speed_weights length ({}) must match speeds length ({n_sp})",
                            opt_cfg.speed_weights.len()
                        ));
                    }
                    for (i, &w) in opt_cfg.speed_weights.iter().enumerate() {
                        if !w.is_finite() || w < 0.0 {
                            return Err(format!(
                                "HullWaveOptConfig.speed_weights[{i}] must be finite and >= 0 (got {w})"
                            ));
                        }
                    }
                    opt_cfg.speed_weights.clone()
                };
                let w_sum: f64 = raw_w.iter().sum();
                if !w_sum.is_finite() || w_sum <= 0.0 {
                    return Err(format!(
                        "HullWaveOptConfig.speed_weights must have a positive finite sum (got {w_sum})"
                    ));
                }
                let mut pts = Vec::with_capacity(n_sp);
                for (&u, &w) in opt_cfg.speeds.iter().zip(raw_w.iter()) {
                    let mut sc = opt_cfg.steady.clone();
                    sc.speed = u;
                    Self::validate_steady_cfg(&sc)?;
                    let kt = KelvinTables::build(tank, sc.speed, sc.upwind, sc.grav)?;
                    pts.push((sc, kt, w / w_sum));
                }
                pts
            } else {
                let kt = KelvinTables::build(
                    tank,
                    opt_cfg.steady.speed,
                    opt_cfg.steady.upwind,
                    opt_cfg.steady.grav,
                )?;
                vec![(opt_cfg.steady.clone(), kt, 1.0)]
            };
        let rep_speed_mps: f64 = speed_points.iter().map(|(sc, _, w)| sc.speed * w).sum();

        let hm = HullBrickMetrics::from_brick(brick);
        let hydro_dims = Some((
            opt_cfg.steady.waterline_length_m.unwrap_or(hm.length),
            opt_cfg.steady.a_wp.unwrap_or(1.25 * hm.a_wp).max(1.0e-4),
            opt_cfg.steady.i_l.unwrap_or(1.25 * hm.i_l).max(1.0e-6),
        ));
        let mass_opt = if opt_cfg.steady.free_2dof {
            Some(self.resolve_2dof_mass(tank, brick, &opt_cfg.steady)?)
        } else {
            None
        };

        let base_pool: Vec<f64> = if brick.pool.is_empty() {
            let e = brick.meta.block_size.max(4) + 2;
            vec![0.0; e * e * e]
        } else {
            brick.pool.iter().map(|&v| v as f64).collect()
        };
        let base_coarse: Vec<f64> = brick.coarse.iter().map(|&v| v as f64).collect();
        let (pool_basis, coarse_basis) = build_sdf_morph_basis(brick, base_pool.len());

        // Optional differentiable bulbous-bow parameterization (`--bulb`):
        // Adds 3 Kracht-style ellipsoidal bow-bulb parameters `(r_bulb, x_protrude, z_bulb)`
        // fused via exact C1 polynomial smooth-minimum into the baseline hull SDF.
        let bulb_ctx = if opt_cfg.bulb {
            Some(BulbMorphContext::from_brick(brick, opt_cfg.steady.pose.yaw180, base_pool.len()))
        } else {
            None
        };
        let n_vars = if bulb_ctx.is_some() { 6 } else { 3 };

        let build_morphed_with_derivs = |c: &[f64]| -> (Vec<f64>, Vec<f64>, Option<BulbFieldDerivs>) {
            let mut p = base_pool.clone();
            for (dst, b) in p.iter_mut().zip(pool_basis.iter()) {
                *dst += c[0] * b[0] + c[1] * b[1] + c[2] * b[2];
            }
            let mut cr = base_coarse.clone();
            for (dst, b) in cr.iter_mut().zip(coarse_basis.iter()) {
                *dst += c[0] * b[0] + c[1] * b[1] + c[2] * b[2];
            }
            if let Some(ref bctx) = bulb_ctx {
                let derivs = bctx.apply_smin_bulb(&mut p, &mut cr, c[3], c[4], c[5]);
                (p, cr, Some(derivs))
            } else {
                (p, cr, None)
            }
        };

        let eval_reg = |c: &[f64]| -> f64 {
            let mut pen = 0.5 * opt_cfg.reg_weight * (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]);
            if let Some(ref bctx) = bulb_ctx {
                // Gentle bulb regularization around seed so bulb grows only when it cuts wave drag
                let br = 0.25 * opt_cfg.reg_weight;
                let dr = c[3] - bctx.r0;
                let dx = c[4] - bctx.x_protrude0;
                let dz = c[5] - bctx.z0;
                pen += 0.5 * br * (dr * dr + 0.35 * dx * dx + 0.5 * dz * dz);
            }
            pen
        };

        let transom_visc = opt_cfg.transom_cfg.map(|tr| {
            let l_wl = opt_cfg.steady.waterline_length_m.unwrap_or(hm.length);
            let vs = opt_cfg
                .visc_cfg
                .unwrap_or([1.10, l_wl, opt_cfg.steady.nu_m2_s * 1.0e6]);
            (tr, vs)
        });

        let eval_primal_obj = |c: &[f64]| -> Result<f64, String> {
            let (p_buf, c_buf, _) = build_morphed_with_derivs(c);
            let mut weighted_drag = 0.0f64;
            for (sc, kt, w) in &speed_points {
                let rw = self.eval_steady_primal_f64_buffers(
                    tank,
                    kt,
                    brick,
                    &p_buf,
                    &c_buf,
                    sc,
                    mass_opt,
                    hydro_dims,
                    transom_visc,
                )?;
                weighted_drag += w * rw;
            }
            Ok(weighted_drag + eval_reg(c))
        };

        let eval_obj_grad = |c: &[f64]| -> Result<(f64, Vec<f64>, SteadyWaveResult, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>), String> {
            let (p_buf, c_buf, bulb_derivs) = build_morphed_with_derivs(c);
            let mut weighted_drag = 0.0f64;
            let mut weighted_total_drag = 0.0f64;
            let mut weighted_sink = 0.0f64;
            let mut weighted_trim = 0.0f64;
            let mut d_pool_sum = vec![0.0f64; p_buf.len()];
            let mut d_coarse_sum = vec![0.0f64; c_buf.len()];
            let mut rep_primal: Option<SteadyWaveResult> = None;

            for (sc, kt, w) in &speed_points {
                let g = self.eval_steady_vjp_f64_buffers(
                    tank,
                    kt,
                    brick,
                    &p_buf,
                    &c_buf,
                    sc,
                    mass_opt,
                    hydro_dims,
                    transom_visc,
                )?;
                weighted_drag += w * g.primal.wave_drag_n;
                weighted_total_drag += w * g.primal.total_drag_n;
                weighted_sink += w * g.primal.sinkage_m;
                weighted_trim += w * g.primal.trim_deg;
                for (dst, &src) in d_pool_sum.iter_mut().zip(g.d_pool.iter()) {
                    *dst += w * src;
                }
                for (dst, &src) in d_coarse_sum.iter_mut().zip(g.d_coarse.iter()) {
                    *dst += w * src;
                }
                rep_primal = Some(g.primal);
            }
            let mut primal = rep_primal.unwrap();
            if speed_points.len() >= 2 {
                primal.speed_mps = rep_speed_mps;
                primal.wave_drag_n = weighted_drag;
                primal.total_drag_n = weighted_total_drag;
                primal.sinkage_m = weighted_sink;
                primal.trim_deg = weighted_trim;
            }

            let mut grad_c = vec![0.0f64; n_vars];
            if let Some(ref bd) = bulb_derivs {
                for (i, (&dp, b)) in d_pool_sum.iter().zip(pool_basis.iter()).enumerate() {
                    let da = dp * bd.pool_da[i];
                    grad_c[0] += da * b[0];
                    grad_c[1] += da * b[1];
                    grad_c[2] += da * b[2];
                    grad_c[3] += dp * bd.pool_dr[i];
                    grad_c[4] += dp * bd.pool_dx[i];
                    grad_c[5] += dp * bd.pool_dz[i];
                }
                for (i, (&dc, b)) in d_coarse_sum.iter().zip(coarse_basis.iter()).enumerate() {
                    let da = dc * bd.coarse_da[i];
                    grad_c[0] += da * b[0];
                    grad_c[1] += da * b[1];
                    grad_c[2] += da * b[2];
                    grad_c[3] += dc * bd.coarse_dr[i];
                    grad_c[4] += dc * bd.coarse_dx[i];
                    grad_c[5] += dc * bd.coarse_dz[i];
                }
            } else {
                for (dp, b) in d_pool_sum.iter().zip(pool_basis.iter()) {
                    grad_c[0] += dp * b[0];
                    grad_c[1] += dp * b[1];
                    grad_c[2] += dp * b[2];
                }
                for (dc, b) in d_coarse_sum.iter().zip(coarse_basis.iter()) {
                    grad_c[0] += dc * b[0];
                    grad_c[1] += dc * b[1];
                    grad_c[2] += dc * b[2];
                }
            }
            let reg = opt_cfg.reg_weight;
            for m in 0..3 {
                grad_c[m] += reg * c[m];
            }
            if let Some(ref bctx) = bulb_ctx {
                let br = 0.25 * reg;
                grad_c[3] += br * (c[3] - bctx.r0);
                grad_c[4] += br * 0.35 * (c[4] - bctx.x_protrude0);
                grad_c[5] += br * 0.5 * (c[5] - bctx.z0);
            }
            Ok((
                weighted_drag + eval_reg(c),
                grad_c,
                primal,
                p_buf,
                c_buf,
                d_pool_sum,
                d_coarse_sum,
            ))
        };

        let make_brick = |p_buf: &[f64], c_buf: &[f64]| -> SdfBrickArtifact {
            let mut b = brick.clone();
            if !b.pool.is_empty() {
                b.pool = p_buf.iter().map(|&v| v as f32).collect();
            }
            b.coarse = c_buf.iter().map(|&v| v as f32).collect();
            b
        };

        // Evaluate true unmorphed baseline drag (primal-only, avoiding wasted reverse-mode adjoints)
        let baseline_rw_opt: Option<f64> = if bulb_ctx.is_some() {
            let mut w_rw = 0.0f64;
            for (sc, kt, w) in &speed_points {
                let rw = self.eval_steady_primal_f64_buffers(
                    tank,
                    kt,
                    brick,
                    &base_pool,
                    &base_coarse,
                    sc,
                    mass_opt,
                    hydro_dims,
                    transom_visc,
                )?;
                w_rw += w * rw;
            }
            Some(w_rw)
        } else {
            None
        };

        let x0 = if let Some(ref bctx) = bulb_ctx {
            vec![0.0, 0.0, 0.0, bctx.r0, bctx.x_protrude0, bctx.z0]
        } else {
            vec![0.0, 0.0, 0.0]
        };
        let (f0, g0_vec, seed_res, p0, c0, dp0, dc0) = eval_obj_grad(&x0)?;
        let mut init_res = seed_res;
        if let Some(base_rw) = baseline_rw_opt {
            init_res.wave_drag_n = base_rw;
            if transom_visc.is_some() {
                init_res.total_drag_n = base_rw;
            }
        }
        if let Some(cb) = on_progress.as_deref_mut() {
            cb(HullWaveOptProgress {
                eval_idx: 0,
                objective: f0,
                wave_drag_n: init_res.wave_drag_n,
                total_drag_n: init_res.total_drag_n,
                sinkage_m: init_res.sinkage_m,
                trim_deg: init_res.trim_deg,
                mode_coeffs_m: [0.0, 0.0, 0.0],
                brick: make_brick(&p0, &c0),
                d_pool: dp0.iter().map(|&v| v as f32).collect(),
                d_coarse: dc0.iter().map(|&v| v as f32).collect(),
            })?;
        }

        let fd_check = if opt_cfg.check_fd {
            let rpt = verify_central_fd(&x0, &g0_vec, 1.0e-5, |x| eval_primal_obj(x))?;
            Some(rpt)
        } else {
            None
        };

        let mut eval_counter = 0usize;
        let mut bounds = vec![(-opt_cfg.max_morph_m, opt_cfg.max_morph_m); 3];
        if let Some(ref bctx) = bulb_ctx {
            bounds.push(bctx.r_bounds);
            bounds.push(bctx.x_bounds);
            bounds.push(bctx.z_bounds);
        }
        let lbfgs_res = lbfgs_b_minimize(&x0, &bounds, &opt_cfg.lbfgs, |x| {
            match eval_obj_grad(x) {
                Ok((f, g, res, pb, cb, dp, dc)) if f.is_finite() && g.iter().all(|v| v.is_finite()) => {
                    eval_counter += 1;
                    if let Some(progress_cb) = on_progress.as_deref_mut() {
                        progress_cb(HullWaveOptProgress {
                            eval_idx: eval_counter,
                            objective: f,
                            wave_drag_n: res.wave_drag_n,
                            total_drag_n: res.total_drag_n,
                            sinkage_m: res.sinkage_m,
                            trim_deg: res.trim_deg,
                            mode_coeffs_m: [x[0], x[1], x[2]],
                            brick: make_brick(&pb, &cb),
                            d_pool: dp.iter().map(|&v| v as f32).collect(),
                            d_coarse: dc.iter().map(|&v| v as f32).collect(),
                        })?;
                    }
                    Ok((f, g))
                }
                Ok(_) => Ok((f64::INFINITY, vec![0.0; n_vars])),
                Err(msg) if msg.contains("NOCONVERGE") => Ok((f64::INFINITY, vec![0.0; n_vars])),
                Err(e) => Err(e),
            }
        })?;

        let (_, _, opt_res, opt_pool_f64, opt_coarse_f64, opt_dp, opt_dc) =
            eval_obj_grad(&lbfgs_res.x)?;
        let opt_brick = make_brick(&opt_pool_f64, &opt_coarse_f64);
        if let Some(cb) = on_progress.as_deref_mut() {
            cb(HullWaveOptProgress {
                eval_idx: eval_counter + 1,
                objective: opt_res.wave_drag_n + eval_reg(&lbfgs_res.x),
                wave_drag_n: opt_res.wave_drag_n,
                total_drag_n: opt_res.total_drag_n,
                sinkage_m: opt_res.sinkage_m,
                trim_deg: opt_res.trim_deg,
                mode_coeffs_m: [lbfgs_res.x[0], lbfgs_res.x[1], lbfgs_res.x[2]],
                brick: opt_brick.clone(),
                d_pool: opt_dp.iter().map(|&v| v as f32).collect(),
                d_coarse: opt_dc.iter().map(|&v| v as f32).collect(),
            })?;
        }

        let red_pct = if init_res.wave_drag_n.abs() > 1.0e-9 {
            100.0 * (init_res.wave_drag_n - opt_res.wave_drag_n) / init_res.wave_drag_n.abs()
        } else {
            0.0
        };
        let mode_coeffs = [lbfgs_res.x[0], lbfgs_res.x[1], lbfgs_res.x[2]];
        let bulb_params = bulb_ctx.as_ref().map(|bctx| BulbOptParams {
            x_stem_wl_m: bctx.x_stem_wl,
            bow_dir: bctx.bow_dir,
            x_center_m: bctx.x_stem_wl + bctx.bow_dir * lbfgs_res.x[4],
            z_center_m: lbfgs_res.x[5],
            r_bulb_m: lbfgs_res.x[3],
            x_protrude_m: lbfgs_res.x[4],
            k_blend_m: bctx.k_blend,
            semi_axes_m: [
                1.90 * lbfgs_res.x[3],
                0.85 * lbfgs_res.x[3],
                0.95 * lbfgs_res.x[3],
            ],
        });
        let report = HullWaveOptReport {
            backend: opt_res.backend.clone(),
            speed_mps: opt_res.speed_mps,
            free_2dof: opt_cfg.steady.free_2dof,
            initial_wave_drag_n: init_res.wave_drag_n,
            optimized_wave_drag_n: opt_res.wave_drag_n,
            wave_drag_reduction_pct: red_pct,
            initial_total_drag_n: init_res.total_drag_n,
            optimized_total_drag_n: opt_res.total_drag_n,
            initial_sinkage_m: init_res.sinkage_m,
            optimized_sinkage_m: opt_res.sinkage_m,
            initial_trim_deg: init_res.trim_deg,
            optimized_trim_deg: opt_res.trim_deg,
            mode_coeffs_m: mode_coeffs,
            bulb_params,
            lbfgs: lbfgs_res,
            fd_check,
        };
        Ok((opt_brick, report))
    }
}

/// Live iteration snapshot passed to [`HullwaveGradSolver::optimize_hull_shape_with_progress`].
#[derive(Clone, Debug)]
pub struct HullWaveOptProgress {
    pub eval_idx: usize,
    pub objective: f64,
    pub wave_drag_n: f64,
    pub total_drag_n: f64,
    pub sinkage_m: f64,
    pub trim_deg: f64,
    pub mode_coeffs_m: [f64; 3],
    pub brick: SdfBrickArtifact,
    pub d_pool: Vec<f32>,
    pub d_coarse: Vec<f32>,
}

/// Configuration for `@grad` L-BFGS-B hull `SDFBrick` shape optimization (`lamx hullwave opt`).
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct HullWaveOptConfig {
    #[serde(default)]
    pub steady: SteadyWaveConfig,
    /// Symmetric box bound `[-max_morph_m, +max_morph_m]` [m] on each smooth SDF shape mode.
    #[serde(default = "default_max_morph")]
    pub max_morph_m: f64,
    /// L2 regularization weight `0.5 * reg_weight * ||c||^2` keeping shape deformations fair.
    #[serde(default = "default_reg_weight")]
    pub reg_weight: f64,
    /// Verify `@grad` mode derivatives against central finite differences at iteration 0.
    #[serde(default)]
    pub check_fd: bool,
    /// Enable 3 additional differentiable Kracht bulbous-bow SDF parameters (`r_bulb`, `x_protrude`, `z_bulb`)
    /// fused via exact C1 polynomial smooth-minimum into the submerged forefoot.
    #[serde(default)]
    pub bulb: bool,
    /// Optional wet-to-dry stern transom ventilation `[x_tr, eps_x, c_base]` for `free_2dof`
    /// (`hw_grad_steady_2dof_transom_drag_f64`, requires `+x`-forward brick so transom faces `-x`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transom_cfg: Option<[f64; 3]>,
    /// Optional ITTC-78 viscous friction config `[1+k, l_wl, nu_1e6]` paired with `transom_cfg`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub visc_cfg: Option<[f64; 3]>,
    /// Optional multi-speed operating points [m/s] for weighted multi-speed `@grad` optimization.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub speeds: Vec<f64>,
    /// Optional weights matching `speeds` (normalized to sum to 1; uniform if omitted).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub speed_weights: Vec<f64>,
    #[serde(default = "default_hw_lbfgs")]
    pub lbfgs: LbfgsConfig,
}

fn default_max_morph() -> f64 {
    0.04
}
fn default_reg_weight() -> f64 {
    10.0
}
fn default_hw_lbfgs() -> LbfgsConfig {
    LbfgsConfig {
        max_iters: 12,
        ..LbfgsConfig::default()
    }
}

impl Default for HullWaveOptConfig {
    fn default() -> Self {
        Self {
            steady: SteadyWaveConfig::default(),
            max_morph_m: default_max_morph(),
            reg_weight: default_reg_weight(),
            check_fd: false,
            bulb: false,
            transom_cfg: None,
            visc_cfg: None,
            speeds: Vec::new(),
            speed_weights: Vec::new(),
            lbfgs: default_hw_lbfgs(),
        }
    }
}

/// Optimized Kracht-style ellipsoidal bulbous-bow SDF parameters (`--bulb`).
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct BulbOptParams {
    pub x_stem_wl_m: f64,
    pub bow_dir: f64,
    pub x_center_m: f64,
    pub z_center_m: f64,
    pub r_bulb_m: f64,
    pub x_protrude_m: f64,
    pub k_blend_m: f64,
    pub semi_axes_m: [f64; 3],
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct HullWaveOptReport {
    pub backend: String,
    pub speed_mps: f64,
    pub free_2dof: bool,
    pub initial_wave_drag_n: f64,
    pub optimized_wave_drag_n: f64,
    pub wave_drag_reduction_pct: f64,
    pub initial_total_drag_n: f64,
    pub optimized_total_drag_n: f64,
    pub initial_sinkage_m: f64,
    pub optimized_sinkage_m: f64,
    pub initial_trim_deg: f64,
    pub optimized_trim_deg: f64,
    pub mode_coeffs_m: [f64; 3],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bulb_params: Option<BulbOptParams>,
    pub lbfgs: LbfgsResult,
    pub fd_check: Option<FdCheckReport>,
}

/// Evaluates 3 compactly supported C1 zero-integral longitudinal SDF morph modes on normalized
/// `xi in [-1, 1]` (zero at bow/stern `|xi| >= 1`, exact zero integral against `w(xi) = (1 - xi^2)^2`
/// to preserve nominal displacement):
/// - mode 0 (`c_prism`): `w(xi) * (xi^2 - 1/7)` (quadratic longitudinal fullness redistribution)
/// - mode 1 (`c_lcb`): `w(xi) * xi` (antisymmetric fore-aft LCB shift)
/// - mode 2 (`c_quartic`): `w(xi) * (xi^4 - 1/21)` (4th-order shoulder/ends longitudinal fullness)
fn eval_longitudinal_modes(x: f64, x_mid: f64, half_len: f64) -> [f64; 3] {
    let xi = (x - x_mid) / half_len.max(1.0e-6);
    if xi.abs() >= 1.0 {
        return [0.0; 3];
    }
    let w = (1.0 - xi * xi).powi(2);
    [
        w * (xi * xi - 1.0 / 7.0),
        w * xi,
        w * (xi.powi(4) - 1.0 / 21.0),
    ]
}

fn build_sdf_morph_basis(
    brick: &SdfBrickArtifact,
    pool_len: usize,
) -> (Vec<[f64; 3]>, Vec<[f64; 3]>) {
    let hm = HullBrickMetrics::from_brick(brick);
    let x_mid = 0.5 * (hm.x_min + hm.x_max);
    let half_len = 0.5 * hm.length.max(0.2);

    let m = &brick.meta;
    let mut pool_basis = vec![[0.0; 3]; pool_len];
    if m.block_size > 0 && !brick.pool.is_empty() {
        let bs = m.block_size;
        let eb = bs + 2;
        let blk_len = eb * eb * eb;
        let [nbx, nby, nbz] = m.block_dims;
        for bx in 0..nbx {
            for by in 0..nby {
                for bz in 0..nbz {
                    let s_idx = (bx * nby + by) * nbz + bz;
                    let slot = brick.slots.get(s_idx).copied().unwrap_or(-1);
                    if slot < 0 {
                        continue;
                    }
                    let base = (slot as usize) * blk_len;
                    for lx in 0..eb {
                        let x = m.origin[0] + ((bx * bs + lx) as f64 - 1.0) * m.spacing[0];
                        let modes = eval_longitudinal_modes(x, x_mid, half_len);
                        for ly in 0..eb {
                            for lz in 0..eb {
                                let off = base + (lx * eb + ly) * eb + lz;
                                if off < pool_len {
                                    pool_basis[off] = modes;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let [cnx, cny, cnz] = m.coarse.dims;
    let (px, py, pz) = (cnx + 2, cny + 2, cnz + 2);
    let mut coarse_basis = vec![[0.0; 3]; brick.coarse.len()];
    for ix in 0..px {
        let x = m.coarse.origin[0] + ((ix as f64) - 1.0) * m.coarse.spacing[0];
        let modes = eval_longitudinal_modes(x, x_mid, half_len);
        for iy in 0..py {
            for iz in 0..pz {
                let off = (ix * py + iy) * pz + iz;
                if off < coarse_basis.len() {
                    coarse_basis[off] = modes;
                }
            }
        }
    }
    (pool_basis, coarse_basis)
}

struct BulbFieldDerivs {
    pool_da: Vec<f64>,
    pool_dr: Vec<f64>,
    pool_dx: Vec<f64>,
    pool_dz: Vec<f64>,
    coarse_da: Vec<f64>,
    coarse_dr: Vec<f64>,
    coarse_dx: Vec<f64>,
    coarse_dz: Vec<f64>,
}

struct BulbMorphContext {
    x_stem_wl: f64,
    bow_dir: f64,
    k_blend: f64,
    r0: f64,
    x_protrude0: f64,
    z0: f64,
    r_bounds: (f64, f64),
    x_bounds: (f64, f64),
    z_bounds: (f64, f64),
    pool_pts: Vec<[f64; 3]>,
    coarse_pts: Vec<[f64; 3]>,
}

impl BulbMorphContext {
    fn from_brick(brick: &SdfBrickArtifact, yaw180: bool, pool_len: usize) -> Self {
        let hm = HullBrickMetrics::from_brick(brick);
        let bow_dir = if yaw180 { -1.0 } else { 1.0 };
        let m = &brick.meta;
        let [cnx, cny, cnz] = m.coarse.dims;
        let (px, py, pz) = (cnx + 2, cny + 2, cnz + 2);

        // Scan submerged coarse nodes to locate the true keel depth and submerged waterline stem
        let mut z_keel = f64::INFINITY;
        let mut coarse_pts = vec![[0.0; 3]; brick.coarse.len()];
        for ix in 0..px {
            let x = m.coarse.origin[0] + (ix as f64 - 1.0) * m.coarse.spacing[0];
            for iy in 0..py {
                let y = m.coarse.origin[1] + (iy as f64 - 1.0) * m.coarse.spacing[1];
                for iz in 0..pz {
                    let z = m.coarse.origin[2] + (iz as f64 - 1.0) * m.coarse.spacing[2];
                    let off = (ix * py + iy) * pz + iz;
                    if off < coarse_pts.len() {
                        coarse_pts[off] = [x, y, z];
                        if brick.coarse[off] <= 0.0 && z < z_keel {
                            z_keel = z;
                        }
                    }
                }
            }
        }
        let draft = if z_keel.is_finite() && z_keel < -0.05 {
            -z_keel
        } else {
            (0.08 * hm.length).max(0.2)
        };
        let mut x_stem_wl = if yaw180 { f64::INFINITY } else { f64::NEG_INFINITY };
        for (off, &[x, _, z]) in coarse_pts.iter().enumerate() {
            if brick.coarse[off] <= 0.0 && z >= -0.88 * draft && z <= -0.04 * draft {
                if yaw180 {
                    if x < x_stem_wl { x_stem_wl = x; }
                } else if x > x_stem_wl {
                    x_stem_wl = x;
                }
            }
        }
        if !x_stem_wl.is_finite() {
            x_stem_wl = if yaw180 { hm.x_min } else { hm.x_max };
        }

        let mut pool_pts = vec![[0.0; 3]; pool_len];
        if m.block_size > 0 && !brick.pool.is_empty() {
            let bs = m.block_size;
            let eb = bs + 2;
            let blk_len = eb * eb * eb;
            let [nbx, nby, nbz] = m.block_dims;
            for bx in 0..nbx {
                for by in 0..nby {
                    for bz in 0..nbz {
                        let s_idx = (bx * nby + by) * nbz + bz;
                        let slot = brick.slots.get(s_idx).copied().unwrap_or(-1);
                        if slot < 0 { continue; }
                        let base = (slot as usize) * blk_len;
                        for lx in 0..eb {
                            let x = m.origin[0] + ((bx * bs + lx) as f64 - 1.0) * m.spacing[0];
                            for ly in 0..eb {
                                let y = m.origin[1] + ((by * bs + ly) as f64 - 1.0) * m.spacing[1];
                                for lz in 0..eb {
                                    let z = m.origin[2] + ((bz * bs + lz) as f64 - 1.0) * m.spacing[2];
                                    let off = base + (lx * eb + ly) * eb + lz;
                                    if off < pool_len {
                                        pool_pts[off] = [x, y, z];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        Self {
            x_stem_wl,
            bow_dir,
            k_blend: 0.35 * draft,
            r0: 0.30 * draft,
            x_protrude0: 0.28 * draft,
            z0: -0.58 * draft,
            r_bounds: (0.14 * draft, 0.52 * draft),
            x_bounds: (-0.15 * draft, 0.95 * draft),
            z_bounds: (-0.78 * draft, -0.34 * draft),
            pool_pts,
            coarse_pts,
        }
    }

    #[inline]
    fn eval_ellipsoid_and_derivs(
        &self,
        p: [f64; 3],
        r_bulb: f64,
        x_protrude: f64,
        z_bulb: f64,
    ) -> (f64, f64, f64, f64) {
        let r = r_bulb.max(1.0e-3);
        let ax = 1.90 * r;
        let ay = 0.85 * r;
        let az = 0.95 * r;
        let xc = self.x_stem_wl + self.bow_dir * x_protrude;
        let dx = p[0] - xc;
        let dy = p[1];
        let dz = p[2] - z_bulb;

        let qx = dx / ax;
        let qy = dy / ay;
        let qz = dz / az;
        let eps2 = 1.0e-8;
        let q2 = qx * qx + qy * qy + qz * qz;
        let k0 = (q2 + eps2).sqrt();

        let rx = qx / ax;
        let ry = qy / ay;
        let rz = qz / az;
        let r2 = rx * rx + ry * ry + rz * rz;
        let k1 = (r2 + eps2).sqrt();

        let phi = k0 * (k0 - 1.0) / k1;
        let dphi_dk0 = (2.0 * k0 - 1.0) / k1;
        let dphi_dk1 = -phi / k1;

        // Exact analytical derivatives wrt (r_bulb, x_protrude, z_bulb)
        let dk0_dr = -q2 / (k0 * r);
        let dk1_dr = -2.0 * r2 / (k1 * r);
        let dphi_dr = dphi_dk0 * dk0_dr + dphi_dk1 * dk1_dr;

        let dk0_dx = -self.bow_dir * rx / k0;
        let dk1_dx = -self.bow_dir * (rx / (ax * ax)) / k1;
        let dphi_dx = dphi_dk0 * dk0_dx + dphi_dk1 * dk1_dx;

        let dk0_dz = -rz / k0;
        let dk1_dz = -(rz / (az * az)) / k1;
        let dphi_dz = dphi_dk0 * dk0_dz + dphi_dk1 * dk1_dz;

        (phi, dphi_dr, dphi_dx, dphi_dz)
    }

    fn apply_smin_bulb(
        &self,
        pool: &mut [f64],
        coarse: &mut [f64],
        r_bulb: f64,
        x_protrude: f64,
        z_bulb: f64,
    ) -> BulbFieldDerivs {
        let k = self.k_blend.max(1.0e-4);
        let mut pool_da = vec![1.0; pool.len()];
        let mut pool_dr = vec![0.0; pool.len()];
        let mut pool_dx = vec![0.0; pool.len()];
        let mut pool_dz = vec![0.0; pool.len()];
        for (i, dst) in pool.iter_mut().enumerate() {
            let a = *dst;
            let (b, br, bx, bz) = self.eval_ellipsoid_and_derivs(self.pool_pts[i], r_bulb, x_protrude, z_bulb);
            let t = (0.5 + 0.5 * (a - b) / k).clamp(0.0, 1.0);
            *dst = (1.0 - t) * a + t * b - k * t * (1.0 - t);
            pool_da[i] = 1.0 - t;
            pool_dr[i] = t * br;
            pool_dx[i] = t * bx;
            pool_dz[i] = t * bz;
        }
        let mut coarse_da = vec![1.0; coarse.len()];
        let mut coarse_dr = vec![0.0; coarse.len()];
        let mut coarse_dx = vec![0.0; coarse.len()];
        let mut coarse_dz = vec![0.0; coarse.len()];
        for (i, dst) in coarse.iter_mut().enumerate() {
            let a = *dst;
            let (b, br, bx, bz) = self.eval_ellipsoid_and_derivs(self.coarse_pts[i], r_bulb, x_protrude, z_bulb);
            let t = (0.5 + 0.5 * (a - b) / k).clamp(0.0, 1.0);
            *dst = (1.0 - t) * a + t * b - k * t * (1.0 - t);
            coarse_da[i] = 1.0 - t;
            coarse_dr[i] = t * br;
            coarse_dx[i] = t * bx;
            coarse_dz[i] = t * bz;
        }
        BulbFieldDerivs {
            pool_da,
            pool_dr,
            pool_dx,
            pool_dz,
            coarse_da,
            coarse_dr,
            coarse_dx,
            coarse_dz,
        }
    }
}

macro_rules! define_steady_bufs {
    (
        $name:ident, $m:ident,
        pack_grid = $pack_grid:ident,
        pack_fs = $pack_fs:ident,
        wsig_ty = $wsig_ty:ident,
        dims_ty = $dims_ty:ident,
        dims_inner = $dims_inner:ident,
        pack_wsig = $pack_wsig:ident
    ) => {
        struct $name {
            grid: Buffer<$m::HwgGridCell_lay_F64>,
            fs: Buffer<$m::HwgFsCell_lay_F64>,
            u0: Buffer<$m::Complex_F64>,
            x_shape: Buffer<f64>,
            a_mat: Buffer<f64>,
            k_inv: Buffer<f64>,
            vy: Buffer<f64>,
            vy_inv: Buffer<f64>,
            nu_m: Buffer<f64>,
            wsig: $m::$wsig_ty,
            dims: $m::$dims_ty,
        }

        impl $name {
            fn upload(rt: &Runtime, tank: &TankGridSpec, kelvin: &KelvinTables) -> Result<Self, String> {
                let (nx, ny, nz) = tank.dims();
                let grid_cells = $pack_grid(tank);
                let fs_cells = kelvin.$pack_fs(tank);
                Ok(Self {
                    grid: rt.buffer_from_slice(&grid_cells).map_err(|e| e.to_string())?,
                    fs: rt.buffer_from_slice(&fs_cells).map_err(|e| e.to_string())?,
                    u0: rt.alloc_zeroed::<$m::Complex_F64>(nx * ny).map_err(|e| e.to_string())?,
                    x_shape: rt.buffer_from_slice(&tank.x).map_err(|e| e.to_string())?,
                    a_mat: rt.buffer_from_slice(&kelvin.a_mat).map_err(|e| e.to_string())?,
                    k_inv: rt.buffer_from_slice(&kelvin.k_inv).map_err(|e| e.to_string())?,
                    vy: rt.buffer_from_slice(&kelvin.vy).map_err(|e| e.to_string())?,
                    vy_inv: rt.buffer_from_slice(&kelvin.vy_inv).map_err(|e| e.to_string())?,
                    nu_m: rt.buffer_from_slice(&kelvin.nu_m).map_err(|e| e.to_string())?,
                    wsig: $pack_wsig(&kelvin.wsig),
                    dims: $m::$dims_ty::new(nx as i32, $m::$dims_inner::new(ny as i32, nz as i32)),
                })
            }
        }
    };
}

define_steady_bufs!(
    SteadyBufs0, g0,
    pack_grid = pack_grid_cells_0dof,
    pack_fs = pack_fs_cells_0dof,
    wsig_ty = Tuple2_10,
    dims_ty = Tuple2,
    dims_inner = Tuple2_2,
    pack_wsig = pack_wsig0
);

define_steady_bufs!(
    SteadyBufs2, g2,
    pack_grid = pack_grid_cells_2dof,
    pack_fs = pack_fs_cells_2dof,
    wsig_ty = Tuple2,
    dims_ty = Tuple2_5,
    dims_inner = Tuple2_6,
    pack_wsig = pack_wsig2
);

#[allow(clippy::too_many_arguments)]
fn build_steady_result(
    rt: &Runtime,
    cfg: &SteadyWaveConfig,
    froude_number: f64,
    r_fric: f64,
    rx: f64,
    fz_n: f64,
    my_nm: f64,
    sinkage_m: f64,
    trim_rad: f64,
    mass_kg: f64,
) -> SteadyWaveResult {
    let r_tot = rx + r_fric;
    SteadyWaveResult {
        backend: rt.backend().to_string(),
        speed_mps: cfg.speed,
        froude_number,
        wave_drag_n: rx,
        friction_drag_n: r_fric,
        total_drag_n: r_tot,
        eff_power_w: r_tot * cfg.speed.abs(),
        fz_n,
        my_nm,
        sinkage_m,
        trim_rad,
        trim_deg: trim_rad.to_degrees(),
        mass_kg,
    }
}

fn resolve_awp_il(brick: &SdfBrickArtifact, cfg: &SteadyWaveConfig) -> (f64, f64) {
    let cat_mult = if cfg.pose.demihull_offset > 1.0e-9 {
        2.0
    } else {
        1.0
    };
    let (awp_est, il_est) = estimate_awp_il(brick);
    (
        cfg.a_wp.unwrap_or(awp_est * cat_mult).max(1.0e-4),
        cfg.i_l.unwrap_or(il_est * cat_mult).max(1.0e-6),
    )
}

fn pack_wsig0(w: &[f64; 5]) -> g0::Tuple2_10 {
    pack_wsig5!(g0, Tuple2_10, Tuple2_11, Tuple2_12, Tuple2_13, w)
}

fn pack_wsig2(w: &[f64; 5]) -> g2::Tuple2 {
    pack_wsig5!(g2, Tuple2, Tuple2_2, Tuple2_3, Tuple2_4, w)
}

fn estimate_brick_length(brick: &SdfBrickArtifact) -> f64 {
    HullBrickMetrics::from_brick(brick).length
}

fn estimate_awp_il(brick: &SdfBrickArtifact) -> (f64, f64) {
    let hm = HullBrickMetrics::from_brick(brick);
    // Slightly conservative stiffness scale (~1.25x exact A_wp, I_L) prevents attitude overshoot on coarse grids
    (1.25 * hm.a_wp, 1.25 * hm.i_l)
}

/// ITTC-1957 model-ship correlation line skin-friction drag `R_f = 0.5 * rho * U^2 * S_w * C_f`.
pub fn ittc57_friction_drag(u: f64, l_wl: f64, s_w: f64, rho: f64, nu_m2_s: f64) -> f64 {
    let u_abs = u.abs();
    if u_abs <= 1.0e-6 || s_w <= 0.0 || l_wl <= 0.0 {
        return 0.0;
    }
    let re = (u_abs * l_wl / nu_m2_s.max(1.0e-9)).max(1.0e4);
    let denom = re.log10() - 2.0;
    let cf = 0.075 / (denom * denom);
    0.5 * rho * u_abs * u_abs * s_w * cf
}

pub(crate) fn build_wave_polar_output(
    backend: impl ToString,
    title: &str,
    default_mass: f64,
    results: &[SteadyWaveResult],
) -> (WavePolarSummary, TableArtifact) {
    let mut rows = Vec::with_capacity(results.len());
    let mut peak_rw = 0.0f64;
    let mut max_rt = 0.0f64;
    let mut max_pe = 0.0f64;
    let mut resolved_mass = default_mass;

    for r in results {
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
        backend: backend.to_string(),
        n_speeds: results.len(),
        resolved_mass_kg: resolved_mass,
        peak_wave_drag_n: peak_rw,
        max_total_drag_n: max_rt,
        max_eff_power_w: max_pe,
    };
    let table = TableArtifact {
        title: title.to_string(),
        columns: [
            "u_mps",
            "froude_number",
            "r_wave_n",
            "r_fric_n",
            "r_total_n",
            "p_eff_w",
            "sinkage_mm",
            "trim_deg",
        ]
        .into_iter()
        .map(String::from)
        .collect(),
        units: ["m/s", "-", "N", "N", "N", "W", "mm", "deg"]
            .into_iter()
            .map(String::from)
            .collect(),
        rows,
        summary: summary_map,
    };
    (summary, table)
}
