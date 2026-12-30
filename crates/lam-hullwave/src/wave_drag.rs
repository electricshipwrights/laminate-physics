//! Differentiable 3D cut-cell potential-flow hull wave resistance at fixed attitude (`hullwave_grad`)
//! and coupled 2-DOF free sinkage + trim equilibrium (`hullwave_grad_2dof`).

use std::collections::BTreeMap;

use lam_artifacts::{SdfBrickArtifact, TableArtifact, WaveFieldArtifact};
use lam_opt::{FdCheckReport, LbfgsConfig, LbfgsResult, lbfgs_b_minimize, verify_central_fd};
use lam_rt::{ActiveBackend, Backend, Runtime};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::grid::{
    BrickBuffersF64, HullBrickMetrics, KelvinTables, TankGridSpec, pack_grid_cells_0dof,
    pack_grid_cells_2dof,
};
use crate::hullwave_grad_2dof_gen as g2;
use crate::hullwave_grad_gen as g0;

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
        g0::SdfPose_lay_F64 {
            cg: g0::Vec3_F64 {
                x: self.cg[0],
                y: self.cg[1],
                z: self.cg[2],
            },
            pivot: g0::Vec3_F64 {
                x: self.pivot[0],
                y: self.pivot[1],
                z: self.pivot[2],
            },
            quat: g0::Quat2x2_F64 {
                wx: g0::Complex_F64 { re: w, im: x },
                yz: g0::Complex_F64 { re: y, im: z },
            },
            demihullOffset: self.demihull_offset,
        }
    }

    pub(crate) fn to_pose2(&self) -> g2::SdfPose_lay_F64 {
        let (w, x, y, z) = self.unit_quat();
        g2::SdfPose_lay_F64 {
            cg: g2::Vec3_F64 {
                x: self.cg[0],
                y: self.cg[1],
                z: self.cg[2],
            },
            pivot: g2::Vec3_F64 {
                x: self.pivot[0],
                y: self.pivot[1],
                z: self.pivot[2],
            },
            quat: g2::Quat2x2_F64 {
                wx: g2::Complex_F64 { re: w, im: x },
                yz: g2::Complex_F64 { re: y, im: z },
            },
            demihullOffset: self.demihull_offset,
        }
    }
}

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
        let (nx, ny, nz) = tank.dims();
        let nf = nx * ny;
        let bb = BrickBuffersF64::from_artifact(rt, brick)?;

        if cfg.free_2dof {
            let mass = self.resolve_2dof_mass(tank, brick, cfg)?;
            let cat_mult = if cfg.pose.demihull_offset > 1.0e-9 {
                2.0
            } else {
                1.0
            };
            let (awp_est, il_est) = estimate_awp_il(brick);
            let a_wp = cfg.a_wp.unwrap_or(awp_est * cat_mult).max(1.0e-4);
            let i_l = cfg.i_l.unwrap_or(il_est * cat_mult).max(1.0e-6);

            let grid_cells = pack_grid_cells_2dof(tank);
            let fs_cells = kelvin.pack_fs_cells_2dof(tank);
            let grid_buf = rt.buffer_from_slice(&grid_cells).map_err(|e| e.to_string())?;
            let fs_buf = rt.buffer_from_slice(&fs_cells).map_err(|e| e.to_string())?;
            let u0 = rt
                .alloc_zeroed::<g2::Complex_F64>(nf)
                .map_err(|e| e.to_string())?;
            let x_shape = rt.buffer_from_slice(&tank.x).map_err(|e| e.to_string())?;
            let a_mat = rt.buffer_from_slice(&kelvin.a_mat).map_err(|e| e.to_string())?;
            let k_inv = rt.buffer_from_slice(&kelvin.k_inv).map_err(|e| e.to_string())?;
            let vy = rt.buffer_from_slice(&kelvin.vy).map_err(|e| e.to_string())?;
            let vy_inv = rt.buffer_from_slice(&kelvin.vy_inv).map_err(|e| e.to_string())?;
            let nu_m = rt.buffer_from_slice(&kelvin.nu_m).map_err(|e| e.to_string())?;

            let wsig = pack_wsig2(&kelvin.wsig);
            let dims2 = g2::Tuple2_5::new(
                nx as i32,
                g2::Tuple2_6::new(ny as i32, nz as i32),
            );
            let att0 = g2::Complex_F64 { re: 0.0, im: 0.0 };

            let (u_buf, phi_buf, out_vec) = self
                .kernels2
                .hw_steady_2dof_fields_f64(
                    &grid_buf,
                    &fs_buf,
                    &u0,
                    att0,
                    &x_shape,
                    wsig,
                    &a_mat,
                    &k_inv,
                    &vy,
                    &vy_inv,
                    &nu_m,
                    tank.h_depth,
                    cfg.rho,
                    cfg.grav,
                    cfg.speed,
                    cfg.upwind,
                    cfg.beta_mix,
                    mass,
                    a_wp,
                    i_l,
                    dims2,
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

            let rx = out_vec.x;
            let sinkage = out_vec.y;
            let trim_rad = out_vec.z;
            let u_vec = u_buf.to_vec();
            let eta: Vec<f64> = u_vec.iter().map(|c| c.re).collect();
            let phi_s: Vec<f64> = u_vec.iter().map(|c| c.im * cfg.speed).collect();
            let phi_3d = phi_buf.to_vec();
            let r_tot = rx + r_fric;
            let res = SteadyWaveResult {
                backend: rt.backend().to_string(),
                speed_mps: cfg.speed,
                froude_number: fn_num,
                wave_drag_n: rx,
                friction_drag_n: r_fric,
                total_drag_n: r_tot,
                eff_power_w: r_tot * cfg.speed.abs(),
                fz_n: mass * cfg.grav,
                my_nm: 0.0,
                sinkage_m: sinkage,
                trim_rad,
                trim_deg: trim_rad.to_degrees(),
                mass_kg: mass,
            };
            let field = SteadyWaveField {
                x: tank.x.clone(),
                y: tank.y.clone(),
                sig: tank.sig.clone(),
                h_depth: tank.h_depth,
                eta,
                phi_s,
                phi_3d,
                speed_mps: cfg.speed,
                sinkage_m: sinkage,
                trim_rad,
                yaw180: cfg.pose.yaw180,
            };
            Ok((res, field))
        } else {
            let grid_cells = pack_grid_cells_0dof(tank);
            let fs_cells = kelvin.pack_fs_cells_0dof(tank);
            let grid_buf = rt.buffer_from_slice(&grid_cells).map_err(|e| e.to_string())?;
            let fs_buf = rt.buffer_from_slice(&fs_cells).map_err(|e| e.to_string())?;
            let u0 = rt
                .alloc_zeroed::<g0::Complex_F64>(nf)
                .map_err(|e| e.to_string())?;
            let x_shape = rt.buffer_from_slice(&tank.x).map_err(|e| e.to_string())?;
            let a_mat = rt.buffer_from_slice(&kelvin.a_mat).map_err(|e| e.to_string())?;
            let k_inv = rt.buffer_from_slice(&kelvin.k_inv).map_err(|e| e.to_string())?;
            let vy = rt.buffer_from_slice(&kelvin.vy).map_err(|e| e.to_string())?;
            let vy_inv = rt.buffer_from_slice(&kelvin.vy_inv).map_err(|e| e.to_string())?;
            let nu_m = rt.buffer_from_slice(&kelvin.nu_m).map_err(|e| e.to_string())?;

            let wsig = pack_wsig0(&kelvin.wsig);
            let dims0 = g0::Tuple2::new(
                nx as i32,
                g0::Tuple2_2::new(ny as i32, nz as i32),
            );

            let (u_buf, phi_buf, frc) = self
                .kernels0
                .hw_steady_wave_fields_f64(
                    &grid_buf,
                    &fs_buf,
                    &u0,
                    &x_shape,
                    wsig,
                    &a_mat,
                    &k_inv,
                    &vy,
                    &vy_inv,
                    &nu_m,
                    tank.h_depth,
                    cfg.rho,
                    cfg.grav,
                    cfg.speed,
                    cfg.upwind,
                    cfg.beta_mix,
                    dims0,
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

            let rx = frc.x;
            let fz = frc.y;
            let my = frc.z;
            let u_vec = u_buf.to_vec();
            let eta: Vec<f64> = u_vec.iter().map(|c| c.re).collect();
            let phi_s: Vec<f64> = u_vec.iter().map(|c| c.im * cfg.speed).collect();
            let phi_3d = phi_buf.to_vec();
            let r_tot = rx + r_fric;
            let res = SteadyWaveResult {
                backend: rt.backend().to_string(),
                speed_mps: cfg.speed,
                froude_number: fn_num,
                wave_drag_n: rx,
                friction_drag_n: r_fric,
                total_drag_n: r_tot,
                eff_power_w: r_tot * cfg.speed.abs(),
                fz_n: fz,
                my_nm: my,
                sinkage_m: 0.0,
                trim_rad: cfg.pose.trim_rad,
                trim_deg: cfg.pose.trim_rad.to_degrees(),
                mass_kg: fz / cfg.grav,
            };
            let field = SteadyWaveField {
                x: tank.x.clone(),
                y: tank.y.clone(),
                sig: tank.sig.clone(),
                h_depth: tank.h_depth,
                eta,
                phi_s,
                phi_3d,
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
        )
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

        let mut rows = Vec::with_capacity(cfg.speeds.len());
        let mut peak_rw = 0.0f64;
        let mut max_rt = 0.0f64;
        let mut max_pe = 0.0f64;
        let mut resolved_mass = step_cfg.mass_kg.unwrap_or(0.0);

        for &u in &cfg.speeds {
            step_cfg.speed = u;
            let res = self.eval_steady(tank, brick, &step_cfg)?;
            resolved_mass = res.mass_kg;
            peak_rw = peak_rw.max(res.wave_drag_n);
            max_rt = max_rt.max(res.total_drag_n);
            max_pe = max_pe.max(res.eff_power_w);
            rows.push(vec![
                res.speed_mps,
                res.froude_number,
                res.wave_drag_n,
                res.friction_drag_n,
                res.total_drag_n,
                res.eff_power_w,
                res.sinkage_m * 1000.0,
                res.trim_deg,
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
            title: "Steady Hull Resistance Polar".to_string(),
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
    ) -> Result<f64, String> {
        let (k0, k2) = self.ad_kernels();
        let rt = k0.runtime();
        let (nx, ny, nz) = tank.dims();
        let nf = nx * ny;
        let bb = BrickBuffersF64::from_slices(rt, &brick.meta, pool_f64, &brick.slots, coarse_f64)?;
        if cfg.free_2dof {
            let mass = match mass_opt {
                Some(m) => m,
                None => self.resolve_2dof_mass(tank, brick, cfg)?,
            };
            let (_, a_wp, i_l) = match hydro_dims {
                Some(v) => v,
                None => {
                    let cat_mult = if cfg.pose.demihull_offset > 1.0e-9 {
                        2.0
                    } else {
                        1.0
                    };
                    let (awp_est, il_est) = estimate_awp_il(brick);
                    (
                        0.0,
                        cfg.a_wp.unwrap_or(awp_est * cat_mult).max(1.0e-4),
                        cfg.i_l.unwrap_or(il_est * cat_mult).max(1.0e-6),
                    )
                }
            };
            let grid_cells = pack_grid_cells_2dof(tank);
            let fs_cells = kelvin.pack_fs_cells_2dof(tank);
            let grid_buf = rt.buffer_from_slice(&grid_cells).map_err(|e| e.to_string())?;
            let fs_buf = rt.buffer_from_slice(&fs_cells).map_err(|e| e.to_string())?;
            let u0 = rt
                .alloc_zeroed::<g2::Complex_F64>(nf)
                .map_err(|e| e.to_string())?;
            let x_shape = rt.buffer_from_slice(&tank.x).map_err(|e| e.to_string())?;
            let a_mat = rt.buffer_from_slice(&kelvin.a_mat).map_err(|e| e.to_string())?;
            let k_inv = rt.buffer_from_slice(&kelvin.k_inv).map_err(|e| e.to_string())?;
            let vy = rt.buffer_from_slice(&kelvin.vy).map_err(|e| e.to_string())?;
            let vy_inv = rt.buffer_from_slice(&kelvin.vy_inv).map_err(|e| e.to_string())?;
            let nu_m = rt.buffer_from_slice(&kelvin.nu_m).map_err(|e| e.to_string())?;
            let wsig = pack_wsig2(&kelvin.wsig);
            let dims2 = g2::Tuple2_5::new(
                nx as i32,
                g2::Tuple2_6::new(ny as i32, nz as i32),
            );
            k2.hw_grad_steady_2dof_wave_drag_f64(
                &grid_buf,
                &fs_buf,
                &u0,
                g2::Complex_F64 { re: 0.0, im: 0.0 },
                &x_shape,
                wsig,
                &a_mat,
                &k_inv,
                &vy,
                &vy_inv,
                &nu_m,
                tank.h_depth,
                cfg.rho,
                cfg.grav,
                cfg.speed,
                cfg.upwind,
                cfg.beta_mix,
                mass,
                a_wp,
                i_l,
                dims2,
                cfg.pcg_tol,
                cfg.pcg_max_it,
                cfg.conv_tol,
                cfg.conv_max_it,
                0.0,
                0.0,
                &bb.pool,
                &bb.slots,
                &bb.coarse,
                bb.dims2,
                bb.geom2,
                cfg.pose.to_pose2(),
            )
            .map_err(|e| e.to_string())
        } else {
            let grid_cells = pack_grid_cells_0dof(tank);
            let fs_cells = kelvin.pack_fs_cells_0dof(tank);
            let grid_buf = rt.buffer_from_slice(&grid_cells).map_err(|e| e.to_string())?;
            let fs_buf = rt.buffer_from_slice(&fs_cells).map_err(|e| e.to_string())?;
            let u0 = rt
                .alloc_zeroed::<g0::Complex_F64>(nf)
                .map_err(|e| e.to_string())?;
            let x_shape = rt.buffer_from_slice(&tank.x).map_err(|e| e.to_string())?;
            let a_mat = rt.buffer_from_slice(&kelvin.a_mat).map_err(|e| e.to_string())?;
            let k_inv = rt.buffer_from_slice(&kelvin.k_inv).map_err(|e| e.to_string())?;
            let vy = rt.buffer_from_slice(&kelvin.vy).map_err(|e| e.to_string())?;
            let vy_inv = rt.buffer_from_slice(&kelvin.vy_inv).map_err(|e| e.to_string())?;
            let nu_m = rt.buffer_from_slice(&kelvin.nu_m).map_err(|e| e.to_string())?;
            let wsig = pack_wsig0(&kelvin.wsig);
            let dims0 = g0::Tuple2::new(
                nx as i32,
                g0::Tuple2_2::new(ny as i32, nz as i32),
            );
            k0.hw_grad_steady_wave_drag_f64(
                &grid_buf,
                &fs_buf,
                &u0,
                &x_shape,
                wsig,
                &a_mat,
                &k_inv,
                &vy,
                &vy_inv,
                &nu_m,
                tank.h_depth,
                cfg.rho,
                cfg.grav,
                cfg.speed,
                cfg.upwind,
                cfg.beta_mix,
                dims0,
                cfg.pcg_tol,
                cfg.pcg_max_it,
                cfg.conv_tol,
                cfg.conv_max_it,
                0.0,
                0.0,
                &bb.pool,
                &bb.slots,
                &bb.coarse,
                bb.dims0,
                bb.geom0,
                cfg.pose.to_pose0(),
            )
            .map_err(|e| e.to_string())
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
    ) -> Result<SteadyWaveGradResult, String> {
        let (k0, k2) = self.ad_kernels();
        let rt = k0.runtime();
        let (nx, ny, nz) = tank.dims();
        let nf = nx * ny;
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
            let a_wp = a_wp_pre;
            let i_l = i_l_pre;

            let grid_cells = pack_grid_cells_2dof(tank);
            let fs_cells = kelvin.pack_fs_cells_2dof(tank);
            let grid_buf = rt.buffer_from_slice(&grid_cells).map_err(|e| e.to_string())?;
            let fs_buf = rt.buffer_from_slice(&fs_cells).map_err(|e| e.to_string())?;
            let u0 = rt
                .alloc_zeroed::<g2::Complex_F64>(nf)
                .map_err(|e| e.to_string())?;
            let x_shape = rt.buffer_from_slice(&tank.x).map_err(|e| e.to_string())?;
            let a_mat = rt.buffer_from_slice(&kelvin.a_mat).map_err(|e| e.to_string())?;
            let k_inv = rt.buffer_from_slice(&kelvin.k_inv).map_err(|e| e.to_string())?;
            let vy = rt.buffer_from_slice(&kelvin.vy).map_err(|e| e.to_string())?;
            let vy_inv = rt.buffer_from_slice(&kelvin.vy_inv).map_err(|e| e.to_string())?;
            let nu_m = rt.buffer_from_slice(&kelvin.nu_m).map_err(|e| e.to_string())?;
            let wsig = pack_wsig2(&kelvin.wsig);
            let dims2 = g2::Tuple2_5::new(
                nx as i32,
                g2::Tuple2_6::new(ny as i32, nz as i32),
            );
            let (rx, grad) = k2
                .hw_grad_steady_2dof_wave_drag_f64_vjp(
                    &grid_buf,
                    &fs_buf,
                    &u0,
                    g2::Complex_F64 { re: 0.0, im: 0.0 },
                    &x_shape,
                    wsig,
                    &a_mat,
                    &k_inv,
                    &vy,
                    &vy_inv,
                    &nu_m,
                    tank.h_depth,
                    cfg.rho,
                    cfg.grav,
                    cfg.speed,
                    cfg.upwind,
                    cfg.beta_mix,
                    mass,
                    a_wp,
                    i_l,
                    dims2,
                    cfg.pcg_tol,
                    cfg.pcg_max_it,
                    cfg.conv_tol,
                    cfg.conv_max_it,
                    0.0,
                    0.0,
                    &bb.pool,
                    &bb.slots,
                    &bb.coarse,
                    bb.dims2,
                    bb.geom2,
                    cfg.pose.to_pose2(),
                    1.0,
                )
                .map_err(|e| e.to_string())?;

            let sinkage = grad.d_pcg_max_it;
            let trim_rad = grad.d_conv_tol;
            let r_tot = rx + r_fric;
            Ok(SteadyWaveGradResult {
                primal: SteadyWaveResult {
                    backend: rt.backend().to_string(),
                    speed_mps: cfg.speed,
                    froude_number: fn_num,
                    wave_drag_n: rx,
                    friction_drag_n: r_fric,
                    total_drag_n: r_tot,
                    eff_power_w: r_tot * cfg.speed.abs(),
                    fz_n: mass * cfg.grav,
                    my_nm: 0.0,
                    sinkage_m: sinkage,
                    trim_rad,
                    trim_deg: trim_rad.to_degrees(),
                    mass_kg: mass,
                },
                d_cg: [grad.d_pool.cg.x, grad.d_pool.cg.y, grad.d_pool.cg.z],
                d_mass: Some(grad.d_mass),
                d_pool: grad.d_conv_max_it.to_vec(),
                d_coarse: grad.d_w_z.to_vec(),
            })
        } else {
            let grid_cells = pack_grid_cells_0dof(tank);
            let fs_cells = kelvin.pack_fs_cells_0dof(tank);
            let grid_buf = rt.buffer_from_slice(&grid_cells).map_err(|e| e.to_string())?;
            let fs_buf = rt.buffer_from_slice(&fs_cells).map_err(|e| e.to_string())?;
            let u0 = rt
                .alloc_zeroed::<g0::Complex_F64>(nf)
                .map_err(|e| e.to_string())?;
            let x_shape = rt.buffer_from_slice(&tank.x).map_err(|e| e.to_string())?;
            let a_mat = rt.buffer_from_slice(&kelvin.a_mat).map_err(|e| e.to_string())?;
            let k_inv = rt.buffer_from_slice(&kelvin.k_inv).map_err(|e| e.to_string())?;
            let vy = rt.buffer_from_slice(&kelvin.vy).map_err(|e| e.to_string())?;
            let vy_inv = rt.buffer_from_slice(&kelvin.vy_inv).map_err(|e| e.to_string())?;
            let nu_m = rt.buffer_from_slice(&kelvin.nu_m).map_err(|e| e.to_string())?;
            let wsig = pack_wsig0(&kelvin.wsig);
            let dims0 = g0::Tuple2::new(
                nx as i32,
                g0::Tuple2_2::new(ny as i32, nz as i32),
            );
            let (rx, grad) = k0
                .hw_grad_steady_wave_drag_f64_vjp(
                    &grid_buf,
                    &fs_buf,
                    &u0,
                    &x_shape,
                    wsig,
                    &a_mat,
                    &k_inv,
                    &vy,
                    &vy_inv,
                    &nu_m,
                    tank.h_depth,
                    cfg.rho,
                    cfg.grav,
                    cfg.speed,
                    cfg.upwind,
                    cfg.beta_mix,
                    dims0,
                    cfg.pcg_tol,
                    cfg.pcg_max_it,
                    cfg.conv_tol,
                    cfg.conv_max_it,
                    0.0,
                    0.0,
                    &bb.pool,
                    &bb.slots,
                    &bb.coarse,
                    bb.dims0,
                    bb.geom0,
                    cfg.pose.to_pose0(),
                    1.0,
                )
                .map_err(|e| e.to_string())?;

            let fz = grad.d_pcg_max_it;
            let my = grad.d_conv_tol;
            let r_tot = rx + r_fric;
            Ok(SteadyWaveGradResult {
                primal: SteadyWaveResult {
                    backend: rt.backend().to_string(),
                    speed_mps: cfg.speed,
                    froude_number: fn_num,
                    wave_drag_n: rx,
                    friction_drag_n: r_fric,
                    total_drag_n: r_tot,
                    eff_power_w: r_tot * cfg.speed.abs(),
                    fz_n: fz,
                    my_nm: my,
                    sinkage_m: 0.0,
                    trim_rad: cfg.pose.trim_rad,
                    trim_deg: cfg.pose.trim_rad.to_degrees(),
                    mass_kg: fz / cfg.grav,
                },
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
        let kelvin = KelvinTables::build(
            tank,
            opt_cfg.steady.speed,
            opt_cfg.steady.upwind,
            opt_cfg.steady.grav,
        )?;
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

        let build_morphed = |c: &[f64]| -> (Vec<f64>, Vec<f64>) {
            let mut p = base_pool.clone();
            for (dst, b) in p.iter_mut().zip(pool_basis.iter()) {
                *dst += c[0] * b[0] + c[1] * b[1] + c[2] * b[2];
            }
            let mut cr = base_coarse.clone();
            for (dst, b) in cr.iter_mut().zip(coarse_basis.iter()) {
                *dst += c[0] * b[0] + c[1] * b[1] + c[2] * b[2];
            }
            (p, cr)
        };

        let eval_primal_obj = |c: &[f64]| -> Result<f64, String> {
            let (p_buf, c_buf) = build_morphed(c);
            let rw = self.eval_steady_primal_f64_buffers(
                tank,
                &kelvin,
                brick,
                &p_buf,
                &c_buf,
                &opt_cfg.steady,
                mass_opt,
                hydro_dims,
            )?;
            let pen = 0.5 * opt_cfg.reg_weight * (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]);
            Ok(rw + pen)
        };

        let eval_obj_grad = |c: &[f64]| -> Result<(f64, Vec<f64>, SteadyWaveResult, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>), String> {
            let (p_buf, c_buf) = build_morphed(c);
            let g = self.eval_steady_vjp_f64_buffers(
                tank,
                &kelvin,
                brick,
                &p_buf,
                &c_buf,
                &opt_cfg.steady,
                mass_opt,
                hydro_dims,
            )?;
            let mut grad_c = vec![0.0f64; 3];
            for (dp, b) in g.d_pool.iter().zip(pool_basis.iter()) {
                grad_c[0] += dp * b[0];
                grad_c[1] += dp * b[1];
                grad_c[2] += dp * b[2];
            }
            for (dc, b) in g.d_coarse.iter().zip(coarse_basis.iter()) {
                grad_c[0] += dc * b[0];
                grad_c[1] += dc * b[1];
                grad_c[2] += dc * b[2];
            }
            let reg = opt_cfg.reg_weight;
            let pen = 0.5 * reg * (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]);
            for m in 0..3 {
                grad_c[m] += reg * c[m];
            }
            Ok((
                g.primal.wave_drag_n + pen,
                grad_c,
                g.primal,
                p_buf,
                c_buf,
                g.d_pool,
                g.d_coarse,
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

        let x0 = vec![0.0, 0.0, 0.0];
        let (f0, g0_vec, init_res, p0, c0, dp0, dc0) = eval_obj_grad(&x0)?;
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
        let bounds = vec![(-opt_cfg.max_morph_m, opt_cfg.max_morph_m); 3];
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
                Ok(_) => Ok((f64::INFINITY, vec![0.0; 3])),
                Err(msg) if msg.contains("NOCONVERGE") => Ok((f64::INFINITY, vec![0.0; 3])),
                Err(e) => Err(e),
            }
        })?;

        let (_, _, opt_res, opt_pool_f64, opt_coarse_f64, opt_dp, opt_dc) =
            eval_obj_grad(&lbfgs_res.x)?;
        let opt_brick = make_brick(&opt_pool_f64, &opt_coarse_f64);
        if let Some(cb) = on_progress.as_deref_mut() {
            cb(HullWaveOptProgress {
                eval_idx: eval_counter + 1,
                objective: opt_res.wave_drag_n
                    + 0.5
                        * opt_cfg.reg_weight
                        * (lbfgs_res.x[0].powi(2) + lbfgs_res.x[1].powi(2) + lbfgs_res.x[2].powi(2)),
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
            lbfgs: default_hw_lbfgs(),
        }
    }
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

fn pack_wsig0(w: &[f64; 5]) -> g0::Tuple2_10 {
    g0::Tuple2_10::new(
        w[0],
        g0::Tuple2_11::new(
            w[1],
            g0::Tuple2_12::new(w[2], g0::Tuple2_13::new(w[3], w[4])),
        ),
    )
}

fn pack_wsig2(w: &[f64; 5]) -> g2::Tuple2 {
    g2::Tuple2::new(
        w[0],
        g2::Tuple2_2::new(
            w[1],
            g2::Tuple2_3::new(w[2], g2::Tuple2_4::new(w[3], w[4])),
        ),
    )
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
