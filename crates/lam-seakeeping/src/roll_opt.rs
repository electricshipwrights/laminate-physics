//! End-to-end `@grad` variational bicubic B-spline hull CAD + Kato/Ikeda/bilge-keel viscous roll
//! damping co-design (`lam_hydro/hull_roll_opt.lay`).

use lam_artifacts::VbsHullSpec;
use lam_hydro::hull_cad_gen as hcad;
use lam_opt::{FdCheckReport, LbfgsConfig, LbfgsResult, lbfgs_b_minimize, verify_central_fd};
use lam_rt::{Buffer, Runtime};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::hull_roll_opt_gen as hro;

/// Operating condition and bilge-keel appendage dimensions for Kato/Ikeda viscous roll damping.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, JsonSchema)]
pub struct RollPhysConfig {
    #[serde(default = "default_rho")]
    pub rho: f64,
    #[serde(default = "default_nu_water")]
    pub nu_water: f64,
    /// Roll frequency `omega` [rad/s] (`<= 0.0` evaluates at live hydrostatic natural roll frequency `omega_n`).
    #[serde(default = "default_neg_one")]
    pub omega_rad_s: f64,
    /// Forward vessel speed `U` [m/s].
    #[serde(default = "default_u_fwd")]
    pub u_fwd_mps: f64,
    /// Waterline vertical coordinate `z_wl` [m].
    #[serde(default)]
    pub zwl_m: f64,
    /// Distance from waterline downward to CG `OG = z_wl - z_CG` [m].
    #[serde(default = "default_og")]
    pub og_m: f64,
    /// Bilge-keel span / width `b_BK` [m].
    #[serde(default = "default_b_bk")]
    pub b_bk_m: f64,
    /// Bilge-keel longitudinal length `l_BK` [m].
    #[serde(default = "default_l_bk")]
    pub l_bk_m: f64,
    /// Reference roll amplitude [deg] for equivalent linear roll damping `B_eq`.
    #[serde(default = "default_phi_ref_deg")]
    pub phi_ref_deg: f64,
    /// Dry/total roll radius of gyration ratio `k_xx / B_mid`.
    #[serde(default = "default_kxx_over_b")]
    pub kxx_over_b: f64,
}

fn default_rho() -> f64 {
    1000.0
}
fn default_nu_water() -> f64 {
    1.004e-6
}
fn default_neg_one() -> f64 {
    -1.0
}
fn default_u_fwd() -> f64 {
    1.0
}
fn default_og() -> f64 {
    0.04
}
fn default_b_bk() -> f64 {
    0.025
}
fn default_l_bk() -> f64 {
    1.0
}
fn default_phi_ref_deg() -> f64 {
    10.0
}
fn default_kxx_over_b() -> f64 {
    0.36
}

impl Default for RollPhysConfig {
    fn default() -> Self {
        Self {
            rho: default_rho(),
            nu_water: default_nu_water(),
            omega_rad_s: -1.0,
            u_fwd_mps: default_u_fwd(),
            zwl_m: 0.0,
            og_m: default_og(),
            b_bk_m: default_b_bk(),
            l_bk_m: default_l_bk(),
            phi_ref_deg: default_phi_ref_deg(),
            kxx_over_b: default_kxx_over_b(),
        }
    }
}

impl RollPhysConfig {
    fn to_tuple(self) -> hro::Tuple2 {
        hro::Tuple2 {
            _1: hro::Tuple2_2 {
                _1: hro::Tuple2_3 {
                    _1: self.rho,
                    _2: self.nu_water,
                },
                _2: hro::Tuple2_3 {
                    _1: self.omega_rad_s,
                    _2: self.u_fwd_mps,
                },
            },
            _2: hro::Tuple2_4 {
                _1: hro::Tuple2_3 {
                    _1: self.zwl_m,
                    _2: self.og_m,
                },
                _2: hro::Tuple2_2 {
                    _1: hro::Tuple2_3 {
                        _1: self.b_bk_m,
                        _2: self.l_bk_m,
                    },
                    _2: hro::Tuple2_3 {
                        _1: self.phi_ref_deg.to_radians(),
                        _2: self.kxx_over_b,
                    },
                },
            },
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct RollHydroMetrics {
    pub backend: String,
    pub volume_m3: f64,
    pub wetted_area_m2: f64,
    pub bm_t_m: f64,
    pub b_lin_nm_s: f64,
    pub b_quad_nm_s2: f64,
    pub b_eq_nm_s: f64,
    pub zeta_roll: f64,
    pub b_eddy_zero_speed: f64,
}

impl RollHydroMetrics {
    fn from_tuple(backend: String, t: hro::Tuple2_5) -> Self {
        Self {
            backend,
            volume_m3: t._1._1,
            wetted_area_m2: t._1._2,
            bm_t_m: t._2._1._1,
            b_lin_nm_s: t._2._1._2,
            b_quad_nm_s2: t._2._2._1._1,
            b_eq_nm_s: t._2._2._1._2,
            zeta_roll: t._2._2._2._1,
            b_eddy_zero_speed: t._2._2._2._2,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct RollHydroGrad {
    pub primal: RollHydroMetrics,
    pub d_targets: Vec<[f64; 3]>,
    pub d_b_bk: f64,
    pub d_l_bk: f64,
    pub d_u_fwd: f64,
    pub d_og: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct RollOptConfig {
    pub phys: RollPhysConfig,
    /// Target critical roll damping ratio `zeta_roll = B_eq / (2 * sqrt(I_44 * C_44))`.
    #[serde(default = "default_zeta_target")]
    pub zeta_target: f64,
    #[serde(default = "default_b_bk_min")]
    pub b_bk_min_m: f64,
    #[serde(default = "default_b_bk_max")]
    pub b_bk_max_m: f64,
    #[serde(default = "default_l_bk_min")]
    pub l_bk_min_m: f64,
    #[serde(default = "default_l_bk_max")]
    pub l_bk_max_m: f64,
    /// Maximum relative perturbation of free interior B-spline section beam targets (e.g. `0.15` = +/-15%).
    #[serde(default = "default_max_hull_delta_frac")]
    pub max_hull_beam_frac: f64,
    /// Number of longitudinal quadrature stations (`NS`, rounded to odd so `NS / 2` sits at midships).
    #[serde(default = "default_ns_quad")]
    pub ns_quad: usize,
    /// Number of girth quadrature nodes (`NG`).
    #[serde(default = "default_ng_quad")]
    pub ng_quad: usize,
    #[serde(default)]
    pub check_fd: bool,
    #[serde(default)]
    pub lbfgs: LbfgsConfig,
}

fn default_zeta_target() -> f64 {
    0.085
}
fn default_b_bk_min() -> f64 {
    0.005
}
fn default_b_bk_max() -> f64 {
    0.080
}
fn default_l_bk_min() -> f64 {
    0.30
}
fn default_l_bk_max() -> f64 {
    2.40
}
fn default_max_hull_delta_frac() -> f64 {
    0.15
}
fn default_ns_quad() -> usize {
    15
}
fn default_ng_quad() -> usize {
    17
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct RollOptReport {
    pub backend: String,
    pub initial: RollHydroMetrics,
    pub optimized: RollHydroMetrics,
    pub zeta_target: f64,
    pub initial_b_bk_m: f64,
    pub final_b_bk_m: f64,
    pub initial_l_bk_m: f64,
    pub final_l_bk_m: f64,
    pub n_free_hull_targets: usize,
    pub lbfgs: LbfgsResult,
    pub fd_check: Option<FdCheckReport>,
}

struct PreparedRollVbs {
    nu: i32,
    sys_x: Buffer<f64>,
    sys_y: Buffer<f64>,
    sys_z: Buffer<f64>,
    zero_nn: Buffer<f64>,
    c_proj_w: Buffer<f64>,
    zero_ctrl: Buffer<hro::Vec3_F64>,
    pin_mask: [Buffer<f64>; 3],
    pin_shift: [Buffer<f64>; 3],
    u_knots: Buffer<f64>,
    v_knots: Buffer<f64>,
    u_samp: Buffer<f64>,
    u_spans: Buffer<i32>,
    du_samp: Buffer<f64>,
    v_samp: Buffer<f64>,
    v_spans: Buffer<i32>,
}

/// Differentiable B-spline hull + Kato/Ikeda/bilge-keel roll-damping solver (`lam_hydro/hull_roll_opt.lay`).
pub struct HullRollOptSolver {
    roll_kernels: hro::HullRollOptKernels,
    cad_kernels: hcad::HullCadKernels,
}

impl HullRollOptSolver {
    pub fn new(rt: &Runtime) -> Result<Self, String> {
        let roll_kernels = hro::HullRollOptKernels::new(rt).map_err(|e| e.to_string())?;
        let cad_kernels = hcad::HullCadKernels::new(rt).map_err(|e| e.to_string())?;
        Ok(Self {
            roll_kernels,
            cad_kernels,
        })
    }

    pub fn runtime(&self) -> &Runtime {
        self.roll_kernels.runtime()
    }

    fn prepare_vbs(
        &self,
        spec: &VbsHullSpec,
        ns_quad: usize,
        ng_quad: usize,
    ) -> Result<PreparedRollVbs, String> {
        let rt = self.runtime();
        let n = spec.nu * spec.nv;
        let nc = spec.constraints.len();
        if spec.nu < 4 || spec.nv < 4 || nc == 0 {
            return Err("VbsHullSpec requires nu >= 4, nv >= 4, and >= 1 constraint".to_string());
        }
        if spec.u_knots.len() != spec.nu + 4 {
            return Err(format!(
                "VbsHullSpec u_knots length {} != nu + 4 ({})",
                spec.u_knots.len(),
                spec.nu + 4
            ));
        }
        if spec.v_knots.len() != spec.nv + 4 {
            return Err(format!(
                "VbsHullSpec v_knots length {} != nv + 4 ({})",
                spec.v_knots.len(),
                spec.nv + 4
            ));
        }

        let u_spans_act = non_empty_spans(&spec.u_knots);
        let v_spans_act = non_empty_spans(&spec.v_knots);
        if u_spans_act.is_empty() || v_spans_act.is_empty() {
            return Err("VbsHullSpec knot vectors have no non-empty parameter spans".to_string());
        }
        let nq = u_spans_act.len() * 4 * v_spans_act.len() * 4;
        let dof_idx: Vec<i32> = (0..n as i32).collect();
        let q_idx: Vec<i32> = (0..nq as i32).collect();

        let c_u: Vec<f64> = spec.constraints.iter().map(|c| c.u).collect();
        let c_v: Vec<f64> = spec.constraints.iter().map(|c| c.v).collect();
        let c_w: Vec<f64> = spec.constraints.iter().map(|c| c.weight).collect();
        let c_side: Vec<i32> = spec.constraints.iter().map(|c| c.side).collect();
        let targets_cad: Vec<hcad::Vec3_F64> = spec
            .constraints
            .iter()
            .map(|c| hcad::Vec3_F64 {
                x: c.target[0],
                y: c.target[1],
                z: c.target[2],
            })
            .collect();

        let dof_buf = rt.buffer_from_slice(&dof_idx).map_err(|e| e.to_string())?;
        let q_buf = rt.buffer_from_slice(&q_idx).map_err(|e| e.to_string())?;
        let uk_buf = rt
            .buffer_from_slice(&spec.u_knots)
            .map_err(|e| e.to_string())?;
        let vk_buf = rt
            .buffer_from_slice(&spec.v_knots)
            .map_err(|e| e.to_string())?;
        let usp_act = rt
            .buffer_from_slice(&u_spans_act)
            .map_err(|e| e.to_string())?;
        let vsp_act = rt
            .buffer_from_slice(&v_spans_act)
            .map_err(|e| e.to_string())?;
        let cu_buf = rt.buffer_from_slice(&c_u).map_err(|e| e.to_string())?;
        let cv_buf = rt.buffer_from_slice(&c_v).map_err(|e| e.to_string())?;
        let cw_buf = rt.buffer_from_slice(&c_w).map_err(|e| e.to_string())?;
        let cs_buf = rt.buffer_from_slice(&c_side).map_err(|e| e.to_string())?;
        let tgt_cad_buf = rt
            .buffer_from_slice(&targets_cad)
            .map_err(|e| e.to_string())?;

        let c_proj_w = self
            .cad_kernels
            .hull_vbs_constraint_proj_f64(
                &dof_buf,
                &uk_buf,
                &vk_buf,
                &cu_buf,
                &cv_buf,
                &cw_buf,
                &cs_buf,
                spec.nu as i32,
                spec.nv as i32,
                1,
            )
            .map_err(|e| e.to_string())?;
        let c_raw = self
            .cad_kernels
            .hull_vbs_constraint_proj_f64(
                &dof_buf,
                &uk_buf,
                &vk_buf,
                &cu_buf,
                &cv_buf,
                &cw_buf,
                &cs_buf,
                spec.nu as i32,
                spec.nv as i32,
                0,
            )
            .map_err(|e| e.to_string())?;

        let (fade_v, fade_u0, fade_u1, fade_tan_w, fade_curv_w) = match &spec.chine {
            Some(ch) if ch.mode == "fading" => (
                ch.v,
                ch.fade_u0,
                ch.fade_u1,
                ch.tangent_weight,
                ch.curvature_weight,
            ),
            _ => (0.0, 0.0, 1.0, 0.0, 0.0),
        };
        let (sym_edge, sym_axis, sym_val, rb_axis, rb_weight) = match &spec.symmetry {
            Some(s) => (
                s.edge,
                s.axis,
                s.value,
                s.round_bilge_axis,
                s.round_bilge_weight,
            ),
            None => (-1, -1, 0.0, -1, 0.0),
        };
        let params = hcad::VbsAssembleParams {
            nu: spec.nu as i32,
            nv: spec.nv as i32,
            stretchW: spec.stretch_weight,
            fadeV: fade_v,
            fadeU0: fade_u0,
            fadeU1: fade_u1,
            fadeTanW: fade_tan_w,
            fadeCurvW: fade_curv_w,
            symEdge: sym_edge,
            symAxis: sym_axis,
            rbAxis: rb_axis,
            rbWeight: if rb_axis >= 0 { rb_weight } else { 0.0 },
        };

        let mut pin_m = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
        let mut pin_s = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
        if sym_edge >= 0 && (0..=2).contains(&sym_axis) {
            let j_pin = if sym_edge == 0 { 0 } else { spec.nv - 1 };
            for m in 0..spec.nu {
                pin_m[sym_axis as usize][j_pin * spec.nu + m] = 1.0;
                pin_s[sym_axis as usize][j_pin * spec.nu + m] = sym_val;
            }
        }
        let pin_mask = [
            rt.buffer_from_slice(&pin_m[0]).map_err(|e| e.to_string())?,
            rt.buffer_from_slice(&pin_m[1]).map_err(|e| e.to_string())?,
            rt.buffer_from_slice(&pin_m[2]).map_err(|e| e.to_string())?,
        ];
        let pin_shift = [
            rt.buffer_from_slice(&pin_s[0]).map_err(|e| e.to_string())?,
            rt.buffer_from_slice(&pin_s[1]).map_err(|e| e.to_string())?,
            rt.buffer_from_slice(&pin_s[2]).map_err(|e| e.to_string())?,
        ];
        let zero_nn = rt.alloc_zeroed::<f64>(n * n).map_err(|e| e.to_string())?;
        let zero_ctrl_cad = rt
            .alloc_zeroed::<hcad::Vec3_F64>(n)
            .map_err(|e| e.to_string())?;
        let zero_ctrl_hro = rt
            .alloc_zeroed::<hro::Vec3_F64>(n)
            .map_err(|e| e.to_string())?;
        let chine_lu = rt
            .buffer_from_slice(&vec![1.0f64; u_spans_act.len()])
            .map_err(|e| e.to_string())?;
        let sys_dims = hcad::HullVbsSystemAxisF64Dims {
            N: n,
            NUK: spec.u_knots.len(),
            NVK: spec.v_knots.len(),
            NUS: u_spans_act.len(),
            NC: nc,
        };

        let unit_metric = rt
            .buffer_from_slice(&vec![
                hcad::VbsQuadMetric {
                    lu: 1.0,
                    lv: 1.0,
                    lRef: 1.0
                };
                nq
            ])
            .map_err(|e| e.to_string())?;
        let bend0 = self
            .cad_kernels
            .hull_vbs_fairing_mat_f64(
                &dof_buf,
                &uk_buf,
                &vk_buf,
                &usp_act,
                &vsp_act,
                &unit_metric,
                spec.nu as i32,
                0,
            )
            .map_err(|e| e.to_string())?;
        let stretch0 = self
            .cad_kernels
            .hull_vbs_fairing_mat_f64(
                &dof_buf,
                &uk_buf,
                &vk_buf,
                &usp_act,
                &vsp_act,
                &unit_metric,
                spec.nu as i32,
                1,
            )
            .map_err(|e| e.to_string())?;
        let sx0 = self
            .cad_kernels
            .hull_vbs_system_axis_f64(
                sys_dims, &bend0, &stretch0, &c_proj_w, &c_raw, &uk_buf, &vk_buf, &usp_act,
                &chine_lu, 1.0, params, 0,
            )
            .map_err(|e| e.to_string())?;
        let sy0 = self
            .cad_kernels
            .hull_vbs_system_axis_f64(
                sys_dims, &bend0, &stretch0, &c_proj_w, &c_raw, &uk_buf, &vk_buf, &usp_act,
                &chine_lu, 1.0, params, 1,
            )
            .map_err(|e| e.to_string())?;
        let sz0 = self
            .cad_kernels
            .hull_vbs_system_axis_f64(
                sys_dims, &bend0, &stretch0, &c_proj_w, &c_raw, &uk_buf, &vk_buf, &usp_act,
                &chine_lu, 1.0, params, 2,
            )
            .map_err(|e| e.to_string())?;
        let rough_ctrl = self
            .cad_kernels
            .hull_vbs_solve_f64(
                &sx0,
                &sy0,
                &sz0,
                &zero_nn,
                &c_proj_w,
                &tgt_cad_buf,
                &zero_ctrl_cad,
                &pin_mask[0],
                &pin_mask[1],
                &pin_mask[2],
                &pin_shift[0],
                &pin_shift[1],
                &pin_shift[2],
            )
            .map_err(|e| e.to_string())?;

        let phys_metric = self
            .cad_kernels
            .hull_vbs_metric_f64(
                &rough_ctrl,
                &uk_buf,
                &vk_buf,
                &usp_act,
                &vsp_act,
                &q_buf,
                spec.nu as i32,
            )
            .map_err(|e| e.to_string())?;
        let l_ref = phys_metric.as_slice()[0].lRef;
        let bend = self
            .cad_kernels
            .hull_vbs_fairing_mat_f64(
                &dof_buf,
                &uk_buf,
                &vk_buf,
                &usp_act,
                &vsp_act,
                &phys_metric,
                spec.nu as i32,
                0,
            )
            .map_err(|e| e.to_string())?;
        let stretch = self
            .cad_kernels
            .hull_vbs_fairing_mat_f64(
                &dof_buf,
                &uk_buf,
                &vk_buf,
                &usp_act,
                &vsp_act,
                &phys_metric,
                spec.nu as i32,
                1,
            )
            .map_err(|e| e.to_string())?;
        let sys_x = self
            .cad_kernels
            .hull_vbs_system_axis_f64(
                sys_dims, &bend, &stretch, &c_proj_w, &c_raw, &uk_buf, &vk_buf, &usp_act,
                &chine_lu, l_ref, params, 0,
            )
            .map_err(|e| e.to_string())?;
        let sys_y = self
            .cad_kernels
            .hull_vbs_system_axis_f64(
                sys_dims, &bend, &stretch, &c_proj_w, &c_raw, &uk_buf, &vk_buf, &usp_act,
                &chine_lu, l_ref, params, 1,
            )
            .map_err(|e| e.to_string())?;
        let sys_z = self
            .cad_kernels
            .hull_vbs_system_axis_f64(
                sys_dims, &bend, &stretch, &c_proj_w, &c_raw, &uk_buf, &vk_buf, &usp_act,
                &chine_lu, l_ref, params, 2,
            )
            .map_err(|e| e.to_string())?;

        // Build (NS x NG) parametric quadrature grid (`NS` odd so `sMid = NS / 2` sits at midships)
        let ns = ns_quad.max(7) | 1;
        let ng = ng_quad.max(9);
        let u_min = spec.u_knots[3];
        let u_max = spec.u_knots[spec.nu];
        let v_min = spec.v_knots[3];
        let v_max = spec.v_knots[spec.nv];
        let du = (u_max - u_min) / (ns as f64);
        let u_samp_vec: Vec<f64> = (0..ns).map(|s| u_min + ((s as f64) + 0.5) * du).collect();
        let u_spans_vec: Vec<i32> = u_samp_vec
            .iter()
            .map(|&u| find_knot_span(&spec.u_knots, spec.nu, u) as i32)
            .collect();
        let du_samp_vec = vec![du; ns];
        let v_samp_vec: Vec<f64> = (0..ng)
            .map(|g| v_min + (v_max - v_min) * (g as f64) / ((ng - 1) as f64))
            .collect();
        let v_spans_vec: Vec<i32> = v_samp_vec
            .iter()
            .map(|&v| find_knot_span(&spec.v_knots, spec.nv, v) as i32)
            .collect();

        Ok(PreparedRollVbs {
            nu: spec.nu as i32,
            sys_x,
            sys_y,
            sys_z,
            zero_nn,
            c_proj_w,
            zero_ctrl: zero_ctrl_hro,
            pin_mask,
            pin_shift,
            u_knots: uk_buf,
            v_knots: vk_buf,
            u_samp: rt.buffer_from_slice(&u_samp_vec).map_err(|e| e.to_string())?,
            u_spans: rt
                .buffer_from_slice(&u_spans_vec)
                .map_err(|e| e.to_string())?,
            du_samp: rt
                .buffer_from_slice(&du_samp_vec)
                .map_err(|e| e.to_string())?,
            v_samp: rt.buffer_from_slice(&v_samp_vec).map_err(|e| e.to_string())?,
            v_spans: rt
                .buffer_from_slice(&v_spans_vec)
                .map_err(|e| e.to_string())?,
        })
    }

    /// Evaluates displaced volume, 3D wetted surface area, `BM_T`, Kato/Ikeda/bilge-keel roll damping,
    /// and critical roll damping ratio `zeta_roll` directly on a `VbsHullSpec`.
    pub fn eval(
        &self,
        spec: &VbsHullSpec,
        phys: &RollPhysConfig,
        ns_quad: usize,
        ng_quad: usize,
    ) -> Result<RollHydroMetrics, String> {
        let prep = self.prepare_vbs(spec, ns_quad, ng_quad)?;
        let targets: Vec<hro::Vec3_F64> = spec
            .constraints
            .iter()
            .map(|c| hro::Vec3_F64 {
                x: c.target[0],
                y: c.target[1],
                z: c.target[2],
            })
            .collect();
        let tgt_buf = self
            .runtime()
            .buffer_from_slice(&targets)
            .map_err(|e| e.to_string())?;
        let out = self
            .roll_kernels
            .hull_vbs_roll_hydro_f64(
                &prep.sys_x,
                &prep.sys_y,
                &prep.sys_z,
                &prep.zero_nn,
                &prep.c_proj_w,
                &tgt_buf,
                &prep.zero_ctrl,
                &prep.pin_mask[0],
                &prep.pin_mask[1],
                &prep.pin_mask[2],
                &prep.pin_shift[0],
                &prep.pin_shift[1],
                &prep.pin_shift[2],
                &prep.u_knots,
                &prep.v_knots,
                &prep.u_samp,
                &prep.u_spans,
                &prep.du_samp,
                &prep.v_samp,
                &prep.v_spans,
                prep.nu,
                phys.to_tuple(),
            )
            .map_err(|e| e.to_string())?;
        Ok(RollHydroMetrics::from_tuple(
            self.runtime().backend().to_string(),
            out,
        ))
    }

    /// Evaluates `hull_vbs_roll_hydro_f64` and its `@grad` reverse-mode VJP wrt all B-spline
    /// curve-network targets `(x, y, z)` and bilge-keel dimensions `(b_bk, l_bk)`.
    pub fn eval_vjp(
        &self,
        spec: &VbsHullSpec,
        phys: &RollPhysConfig,
        d_vol: f64,
        d_swet: f64,
        d_bmt: f64,
        d_zeta: f64,
        ns_quad: usize,
        ng_quad: usize,
    ) -> Result<RollHydroGrad, String> {
        let prep = self.prepare_vbs(spec, ns_quad, ng_quad)?;
        self.eval_prepared_vjp(&prep, &spec.constraints, phys, d_vol, d_swet, d_bmt, d_zeta)
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_prepared_vjp(
        &self,
        prep: &PreparedRollVbs,
        constraints: &[lam_artifacts::VbsConstraintPt],
        phys: &RollPhysConfig,
        d_vol: f64,
        d_swet: f64,
        d_bmt: f64,
        d_zeta: f64,
    ) -> Result<RollHydroGrad, String> {
        let targets: Vec<hro::Vec3_F64> = constraints
            .iter()
            .map(|c| hro::Vec3_F64 {
                x: c.target[0],
                y: c.target[1],
                z: c.target[2],
            })
            .collect();
        let tgt_buf = self
            .runtime()
            .buffer_from_slice(&targets)
            .map_err(|e| e.to_string())?;
        let d_out = hro::Tuple2_5 {
            _1: hro::Tuple2_3 {
                _1: d_vol,
                _2: d_swet,
            },
            _2: hro::Tuple2_4 {
                _1: hro::Tuple2_3 {
                    _1: d_bmt,
                    _2: 0.0,
                },
                _2: hro::Tuple2_2 {
                    _1: hro::Tuple2_3 { _1: 0.0, _2: 0.0 },
                    _2: hro::Tuple2_3 {
                        _1: d_zeta,
                        _2: 0.0,
                    },
                },
            },
        };
        let (primal_raw, grad) = self
            .roll_kernels
            .hull_vbs_roll_hydro_f64_vjp(
                &prep.sys_x,
                &prep.sys_y,
                &prep.sys_z,
                &prep.zero_nn,
                &prep.c_proj_w,
                &tgt_buf,
                &prep.zero_ctrl,
                &prep.pin_mask[0],
                &prep.pin_mask[1],
                &prep.pin_mask[2],
                &prep.pin_shift[0],
                &prep.pin_shift[1],
                &prep.pin_shift[2],
                &prep.u_knots,
                &prep.v_knots,
                &prep.u_samp,
                &prep.u_spans,
                &prep.du_samp,
                &prep.v_samp,
                &prep.v_spans,
                prep.nu,
                phys.to_tuple(),
                d_out,
            )
            .map_err(|e| e.to_string())?;

        // Note: in `HullVbsRollHydroF64Grad`, non-differentiable `uSpans`, `vSpans`, and `nu` shift
        // the generated field name of `d_phys` (`Tuple2`) onto `grad.d_v_samp`.
        let d_phys = grad.d_v_samp;
        let d_targets = grad
            .d_targets
            .as_slice()
            .iter()
            .map(|p| [p.x, p.y, p.z])
            .collect();
        Ok(RollHydroGrad {
            primal: RollHydroMetrics::from_tuple(self.runtime().backend().to_string(), primal_raw),
            d_targets,
            d_b_bk: d_phys._2._2._1._1,
            d_l_bk: d_phys._2._2._1._2,
            d_u_fwd: d_phys._1._2._2,
            d_og: d_phys._2._1._2,
        })
    }

    /// Jointly optimizes interior submerged B-spline hull section targets and bilge-keel `(b_bk, l_bk)`
    /// via `@grad` L-BFGS-B to hit `zeta_target` while conserving displaced volume and penalizing
    /// wetted surface area + appendage size.
    pub fn optimize_codesign(
        &self,
        base_spec: &VbsHullSpec,
        cfg: &RollOptConfig,
    ) -> Result<(VbsHullSpec, RollPhysConfig, RollOptReport), String> {
        let prep = self.prepare_vbs(base_spec, cfg.ns_quad, cfg.ng_quad)?;
        let u_min = base_spec.u_knots[3];
        let u_max = base_spec.u_knots[base_spec.nu];
        let v_min = base_spec.v_knots[3];
        let v_max = base_spec.v_knots[base_spec.nv];

        // Select interior submerged/bilge constraints (`u` away from bow/stern ends, `v > v_min` off keel symmetry)
        let mut free_y_indices = Vec::new();
        let mut max_y0 = 0.05f64;
        for (idx, c) in base_spec.constraints.iter().enumerate() {
            max_y0 = max_y0.max(c.target[1].abs());
            let interior_u = c.u > u_min + 0.08 * (u_max - u_min)
                && c.u < u_max - 0.08 * (u_max - u_min);
            let interior_v = c.v > v_min + 0.05 * (v_max - v_min)
                && c.v < v_max - 0.05 * (v_max - v_min);
            if interior_u && interior_v && c.target[2] <= cfg.phys.zwl_m + 0.05 {
                free_y_indices.push(idx);
            }
        }

        if !cfg.b_bk_min_m.is_finite()
            || !cfg.b_bk_max_m.is_finite()
            || cfg.b_bk_min_m < 0.0
            || cfg.b_bk_min_m > cfg.b_bk_max_m
        {
            return Err(format!(
                "invalid bilge-keel width bounds [{}, {}] (require finite 0 <= min <= max)",
                cfg.b_bk_min_m, cfg.b_bk_max_m
            ));
        }
        if !cfg.l_bk_min_m.is_finite()
            || !cfg.l_bk_max_m.is_finite()
            || cfg.l_bk_min_m < 0.0
            || cfg.l_bk_min_m > cfg.l_bk_max_m
        {
            return Err(format!(
                "invalid bilge-keel length bounds [{}, {}] (require finite 0 <= min <= max)",
                cfg.l_bk_min_m, cfg.l_bk_max_m
            ));
        }

        let b0 = cfg.phys.b_bk_m.clamp(cfg.b_bk_min_m, cfg.b_bk_max_m);
        let l0 = cfg.phys.l_bk_m.clamp(cfg.l_bk_min_m, cfg.l_bk_max_m);
        let mut init_phys = cfg.phys;
        init_phys.b_bk_m = b0;
        init_phys.l_bk_m = l0;

        let init_g = self.eval_prepared_vjp(
            &prep,
            &base_spec.constraints,
            &init_phys,
            0.0,
            0.0,
            0.0,
            0.0,
        )?;
        let init_metrics = init_g.primal;
        let v0 = init_metrics.volume_m3.max(1.0e-9);
        let s0 = init_metrics.wetted_area_m2.max(1.0e-9);

        // Decision vector x = [b_bk_m, l_bk_m, delta_y_0, delta_y_1, ...]
        let n_hull = free_y_indices.len();
        let mut x0 = Vec::with_capacity(2 + n_hull);
        let mut lo = Vec::with_capacity(2 + n_hull);
        let mut hi = Vec::with_capacity(2 + n_hull);

        x0.push(b0);
        lo.push(cfg.b_bk_min_m);
        hi.push(cfg.b_bk_max_m);

        x0.push(l0);
        lo.push(cfg.l_bk_min_m);
        hi.push(cfg.l_bk_max_m);

        let dy_lim = cfg.max_hull_beam_frac.max(0.01) * max_y0;
        for &c_idx in &free_y_indices {
            let y_base = base_spec.constraints[c_idx].target[1];
            x0.push(0.0);
            let lo_i = if y_base > 0.0 {
                (-dy_lim).max(-0.85 * y_base)
            } else {
                -dy_lim
            };
            lo.push(lo_i.min(0.0));
            hi.push(dy_lim);
        }

        let unpack = |x: &[f64]| -> (Vec<lam_artifacts::VbsConstraintPt>, RollPhysConfig) {
            let mut ph = cfg.phys;
            ph.b_bk_m = x[0];
            ph.l_bk_m = x[1];
            let mut cs = base_spec.constraints.clone();
            for (k, &c_idx) in free_y_indices.iter().enumerate() {
                cs[c_idx].target[1] = base_spec.constraints[c_idx].target[1] + x[2 + k];
            }
            (cs, ph)
        };

        let b_scale = cfg.b_bk_max_m.max(0.05);
        let l_scale = cfg.l_bk_max_m.max(1.0);

        let eval_loss_grad = |x: &[f64]| -> Result<(f64, Vec<f64>, RollHydroMetrics), String> {
            let (cs, ph) = unpack(x);
            // Forward pass via zero-seed VJP? No: run primal first to form exact d_vol/d_swet/d_zeta seeds!
            let targets: Vec<hro::Vec3_F64> = cs
                .iter()
                .map(|c| hro::Vec3_F64 {
                    x: c.target[0],
                    y: c.target[1],
                    z: c.target[2],
                })
                .collect();
            let tgt_buf = self
                .runtime()
                .buffer_from_slice(&targets)
                .map_err(|e| e.to_string())?;
            let (out_raw, tape) = self
                .roll_kernels
                .hull_vbs_roll_hydro_f64_fwd(
                    &prep.sys_x,
                    &prep.sys_y,
                    &prep.sys_z,
                    &prep.zero_nn,
                    &prep.c_proj_w,
                    &tgt_buf,
                    &prep.zero_ctrl,
                    &prep.pin_mask[0],
                    &prep.pin_mask[1],
                    &prep.pin_mask[2],
                    &prep.pin_shift[0],
                    &prep.pin_shift[1],
                    &prep.pin_shift[2],
                    &prep.u_knots,
                    &prep.v_knots,
                    &prep.u_samp,
                    &prep.u_spans,
                    &prep.du_samp,
                    &prep.v_samp,
                    &prep.v_spans,
                    prep.nu,
                    ph.to_tuple(),
                )
                .map_err(|e| e.to_string())?;

            let m = RollHydroMetrics::from_tuple(self.runtime().backend().to_string(), out_raw);
            let dz = m.zeta_roll - cfg.zeta_target;
            let dv = (m.volume_m3 - v0) / v0;
            let mut loss = 400.0 * dz * dz
                + 250.0 * dv * dv
                + 0.50 * (m.wetted_area_m2 / s0)
                + 0.15 * ((ph.b_bk_m / b_scale).powi(2) + 0.25 * (ph.l_bk_m / l_scale).powi(2));
            for k in 0..n_hull {
                loss += 0.05 * (x[2 + k] / dy_lim).powi(2);
            }

            let d_vol = 500.0 * dv / v0;
            let d_swet = 0.50 / s0;
            let d_zeta = 800.0 * dz;
            let d_out = hro::Tuple2_5 {
                _1: hro::Tuple2_3 {
                    _1: d_vol,
                    _2: d_swet,
                },
                _2: hro::Tuple2_4 {
                    _1: hro::Tuple2_3 { _1: 0.0, _2: 0.0 },
                    _2: hro::Tuple2_2 {
                        _1: hro::Tuple2_3 { _1: 0.0, _2: 0.0 },
                        _2: hro::Tuple2_3 {
                            _1: d_zeta,
                            _2: 0.0,
                        },
                    },
                },
            };
            let g_raw = self
                .roll_kernels
                .hull_vbs_roll_hydro_f64_bwd(&tape, d_out)
                .map_err(|e| e.to_string())?;

            let d_phys = g_raw.d_v_samp;
            let dt = g_raw.d_targets.as_slice();
            let mut grad = Vec::with_capacity(2 + n_hull);
            grad.push(d_phys._2._2._1._1 + 0.30 * ph.b_bk_m / (b_scale * b_scale));
            grad.push(d_phys._2._2._1._2 + 0.075 * ph.l_bk_m / (l_scale * l_scale));
            for (k, &c_idx) in free_y_indices.iter().enumerate() {
                grad.push(dt[c_idx].y + 0.10 * x[2 + k] / (dy_lim * dy_lim));
            }
            Ok((loss, grad, m))
        };

        let (_f0, g0, _) = eval_loss_grad(&x0)?;
        let fd_check = if cfg.check_fd {
            let fd = verify_central_fd(&x0, &g0, 1.0e-6, |xp| -> Result<f64, String> {
                Ok(eval_loss_grad(xp)?.0)
            })?;
            Some(fd)
        } else {
            None
        };

        let bounds: Vec<(f64, f64)> = lo.into_iter().zip(hi).collect();
        let lbfgs =
            lbfgs_b_minimize(&x0, &bounds, &cfg.lbfgs, |x| -> Result<(f64, Vec<f64>), String> {
                let (f, g, _) = eval_loss_grad(x)?;
                Ok((f, g))
            })?;

        let (opt_cs, opt_phys) = unpack(&lbfgs.x);
        let (_, _, opt_metrics) = eval_loss_grad(&lbfgs.x)?;
        let mut opt_spec = base_spec.clone();
        opt_spec.constraints = opt_cs;

        let report = RollOptReport {
            backend: self.runtime().backend().to_string(),
            initial: init_metrics,
            optimized: opt_metrics,
            zeta_target: cfg.zeta_target,
            initial_b_bk_m: b0,
            final_b_bk_m: opt_phys.b_bk_m,
            initial_l_bk_m: l0,
            final_l_bk_m: opt_phys.l_bk_m,
            n_free_hull_targets: n_hull,
            lbfgs,
            fd_check,
        };
        Ok((opt_spec, opt_phys, report))
    }
}

fn non_empty_spans(knots: &[f64]) -> Vec<i32> {
    let last = knots.len() - 5;
    (3..=last)
        .filter(|&i| knots[i + 1] > knots[i])
        .map(|i| i as i32)
        .collect()
}

fn find_knot_span(knots: &[f64], n_ctrl: usize, u_asked: f64) -> usize {
    let last = n_ctrl - 1;
    let u_min = knots[3];
    let u_max = knots[n_ctrl];
    let u = u_asked.clamp(u_min, u_max);
    if u <= u_min {
        let mut i = 3;
        while i < last && knots[i + 1] <= knots[i] {
            i += 1;
        }
        return i;
    }
    if u >= u_max {
        let mut i = last;
        while i > 3 && knots[i + 1] <= knots[i] {
            i -= 1;
        }
        return i;
    }
    let (mut lo, mut hi) = (3usize, n_ctrl);
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        if knots[mid] <= u {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    while lo < last && knots[lo + 1] <= knots[lo] {
        lo += 1;
    }
    lo
}
