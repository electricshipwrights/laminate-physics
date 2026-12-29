//! Differentiable marine propeller VLM (`lam_hullwave/prop_vlm_grad.lay`) and closed outward-CCW
//! 3D blade CAD surface & STL mesh generator (`lam_hullwave/prop_cad.lay`).

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::fs;
use std::path::Path;

use lam_artifacts::{MeshArtifact, TableArtifact};
use lam_opt::{FdCheckReport, LbfgsConfig, LbfgsResult, lbfgs_b_minimize, verify_central_fd};
use lam_rt::Runtime;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::grid::invert_dense;
use crate::prop_cad_gen as pc;
use crate::prop_vlm_grad_gen as pv;

/// Radial schedule & vortex-lattice topology specification for a `Z`-bladed marine propeller (`.prop.json`).
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct PropSpec {
    pub name: String,
    pub diam_m: f64,
    pub z_blades: usize,
    #[serde(default = "default_nc")]
    pub nc: usize,
    #[serde(default = "default_m_steps")]
    pub m_steps: usize,
    #[serde(default = "default_n_turns")]
    pub n_turns: usize,
    /// Strictly increasing radial stations `r` [m] (`0 < r_hub <= r <= R = D/2`).
    pub r_nodes: Vec<f64>,
    /// Pitch ratio `P/D` at each radial node.
    pub pitch_d: Vec<f64>,
    /// Maximum parabolic camber ratio `f/c` at each radial node.
    pub camber_c: Vec<f64>,
    /// Expanded chord ratio `c/D` at each radial node.
    pub chord_d: Vec<f64>,
    /// Helical skew shift `skew/D` (`> 0` toward trailing edge).
    pub skew_d: Vec<f64>,
    /// Axial rake shift `rake/D` (`> 0` aft).
    pub rake_d: Vec<f64>,
    /// Section maximum thickness ratio `t/D`.
    pub thick_d: Vec<f64>,
}

fn default_nc() -> usize {
    4
}
fn default_m_steps() -> usize {
    24
}
fn default_n_turns() -> usize {
    2
}

impl PropSpec {
    /// Exact 3-blade, 3-node coarse benchmark propeller from `prop_vlm_grad.guide.md` (`D = 0.25 m`).
    pub fn guide_3blade_coarse() -> Self {
        Self {
            name: "guide_3b_d250".to_string(),
            diam_m: 0.25,
            z_blades: 3,
            nc: 2,
            m_steps: 6,
            n_turns: 1,
            r_nodes: vec![0.0375, 0.0875, 0.125],
            pitch_d: vec![1.4, 1.6, 1.4],
            camber_c: vec![0.015, 0.03, 0.02],
            chord_d: vec![0.2, 0.4, 0.15],
            skew_d: vec![0.0, 0.0, 0.0],
            rake_d: vec![0.0, 0.0, 0.0],
            thick_d: vec![0.05, 0.015, 0.007],
        }
    }

    /// 5-bladed PPTC VP1304-like controllable-pitch benchmark propeller scaled to `diam_m` [m].
    pub fn vp1304_like(diam_m: f64) -> Self {
        let diam_m = diam_m.max(0.05);
        let r_tip = 0.5 * diam_m;
        let r_fracs = [0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.96, 0.995];
        let r_nodes = r_fracs.iter().map(|&f| f * r_tip).collect();
        Self {
            name: format!("vp1304_d{:.0}mm", diam_m * 1000.0),
            diam_m,
            z_blades: 5,
            nc: 4,
            m_steps: 24,
            n_turns: 2,
            r_nodes,
            pitch_d: vec![1.370, 1.485, 1.575, 1.625, 1.635, 1.605, 1.545, 1.490, 1.445],
            camber_c: vec![0.014, 0.021, 0.026, 0.029, 0.028, 0.025, 0.020, 0.015, 0.011],
            chord_d: vec![0.175, 0.255, 0.335, 0.395, 0.425, 0.410, 0.340, 0.235, 0.140],
            skew_d: vec![-0.015, -0.020, -0.012, 0.008, 0.035, 0.068, 0.102, 0.125, 0.138],
            rake_d: vec![0.0; 9],
            thick_d: vec![0.054, 0.044, 0.035, 0.027, 0.020, 0.015, 0.011, 0.008, 0.0065],
        }
    }

    /// Parametric Wageningen B-series-like `z_blades`-bladed marine propeller.
    pub fn wageningen_b_like(diam_m: f64, z_blades: usize, pitch_ratio: f64) -> Self {
        let z = z_blades.clamp(2, 7);
        let diam_m = diam_m.max(0.05);
        let r_tip = 0.5 * diam_m;
        let r_fracs = [0.22, 0.35, 0.50, 0.65, 0.80, 0.92, 0.99];
        let p = pitch_ratio.clamp(0.6, 1.8);
        Self {
            name: format!("b{z}_pd{p:.2}"),
            diam_m,
            z_blades: z,
            nc: 3,
            m_steps: 18,
            n_turns: 2,
            r_nodes: r_fracs.iter().map(|&f| f * r_tip).collect(),
            pitch_d: vec![0.92 * p, 0.98 * p, 1.02 * p, 1.03 * p, 1.00 * p, 0.96 * p, 0.92 * p],
            camber_c: vec![0.016, 0.022, 0.025, 0.024, 0.020, 0.015, 0.010],
            chord_d: vec![0.20, 0.27, 0.33, 0.36, 0.34, 0.25, 0.13],
            skew_d: vec![0.0, 0.005, 0.015, 0.030, 0.050, 0.070, 0.082],
            rake_d: vec![0.0; 7],
            thick_d: vec![0.048, 0.038, 0.029, 0.021, 0.015, 0.010, 0.007],
        }
    }

    pub fn validate(&self) -> Result<usize, String> {
        let ns = self.r_nodes.len();
        if ns < 2 {
            return Err("PropSpec requires at least 2 radial stations".to_string());
        }
        if !self.diam_m.is_finite() || self.diam_m <= 0.0 {
            return Err(format!("PropSpec.diam_m must be finite and > 0 (got {})", self.diam_m));
        }
        let r_max = 0.5 * self.diam_m * (1.0 + 1e-6);
        for (i, &r) in self.r_nodes.iter().enumerate() {
            if !r.is_finite() || r <= 0.0 || r > r_max {
                return Err(format!(
                    "PropSpec.r_nodes[{i}] = {r} outside (0, diam_m/2 = {}]",
                    0.5 * self.diam_m
                ));
            }
        }
        if self.z_blades == 0 {
            return Err("PropSpec.z_blades must be >= 1".to_string());
        }
        if self.nc == 0 || self.m_steps < 4 || self.n_turns == 0 {
            return Err("PropSpec requires nc >= 1, m_steps >= 4, n_turns >= 1".to_string());
        }
        if self.r_nodes[0] <= 0.0 {
            return Err("PropSpec.r_nodes[0] (hub radius) must be > 0".to_string());
        }
        for i in 1..ns {
            if self.r_nodes[i] <= self.r_nodes[i - 1] {
                return Err("PropSpec.r_nodes must be strictly increasing".to_string());
            }
        }
        for (lbl, v) in [
            ("pitch_d", &self.pitch_d),
            ("camber_c", &self.camber_c),
            ("chord_d", &self.chord_d),
            ("skew_d", &self.skew_d),
            ("rake_d", &self.rake_d),
            ("thick_d", &self.thick_d),
        ] {
            if v.len() != ns {
                return Err(format!("PropSpec.{lbl} length {} != {ns}", v.len()));
            }
        }
        Ok(ns - 1)
    }

    pub fn load_json(path: &Path) -> Result<Self, String> {
        let txt = fs::read_to_string(path)
            .map_err(|e| format!("read {}: {e}", path.display()))?;
        let s: Self = serde_json::from_str(&txt)
            .map_err(|e| format!("invalid PropSpec JSON {}: {e}", path.display()))?;
        s.validate()?;
        Ok(s)
    }

    pub fn save_json(&self, path: &Path) -> Result<(), String> {
        self.validate()?;
        if let Some(p) = path.parent()
            && !p.as_os_str().is_empty()
        {
            fs::create_dir_all(p).map_err(|e| format!("mkdir {}: {e}", p.display()))?;
        }
        let txt = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        fs::write(path, format!("{txt}\n"))
            .map_err(|e| format!("write {}: {e}", path.display()))
    }
}

struct PackedPropTopology {
    panel_meta: Vec<pv::PropPanelMeta>,
    te_panel_idx: Vec<i32>,
    blade_rot: Vec<pv::Complex_F64>,
    wake_rot: Vec<pv::PropWakeRot>,
    pair_bb: Vec<pv::PropPairIdx>,
    pair_br: Vec<pv::PropPairIdx>,
    edge_idx: Vec<pv::PropPairIdx>,
    pair_zb: Vec<pv::PropPairIdx>,
    pair_rw: Vec<pv::PropPairIdx>,
}

fn pack_prop_topology(
    nr: usize,
    nc: usize,
    z_blades: usize,
    m_steps: usize,
    n_turns: usize,
) -> PackedPropTopology {
    let nb = nr * nc;
    let total_wake_steps = m_steps * n_turns;
    let nw = z_blades * total_wake_steps;

    let mut panel_meta = Vec::with_capacity(nb);
    for ir in 0..nr {
        for ic in 0..nc {
            let p = ir * nc + ic;
            panel_meta.push(pv::PropPanelMeta {
                ir: ir as i32,
                ic: ic as i32,
                upIdx: if ic > 0 { (p - 1) as i32 } else { -1 },
                isTe: i32::from(ic + 1 == nc),
                s0: (ic as f64) / (nc as f64),
                s1: ((ic + 1) as f64) / (nc as f64),
            });
        }
    }

    let te_panel_idx: Vec<i32> = (0..nr).map(|ir| (ir * nc + nc - 1) as i32).collect();
    let blade_rot: Vec<pv::Complex_F64> = (0..z_blades)
        .map(|b| {
            let ang = 2.0 * PI * (b as f64) / (z_blades as f64);
            pv::Complex_F64 {
                re: ang.cos(),
                im: ang.sin(),
            }
        })
        .collect();

    let d_ang = 2.0 * PI / (m_steps as f64);
    let mut wake_rot = Vec::with_capacity(nw);
    for b in 0..z_blades {
        let base_ang = 2.0 * PI * (b as f64) / (z_blades as f64);
        for k in 0..total_wake_steps {
            let a0 = base_ang + (k as f64) * d_ang;
            let a1 = a0 + d_ang;
            wake_rot.push(pv::PropWakeRot {
                cA: a0.cos(),
                sA: a0.sin(),
                kA: k as f64,
                cB: a1.cos(),
                sB: a1.sin(),
                kB: (k + 1) as f64,
                closeFlag: if k + 1 == total_wake_steps { 1.0 } else { 0.0 },
            });
        }
    }

    let mut pair_bb = Vec::with_capacity(nb * nb);
    for i in 0..nb {
        for j in 0..nb {
            pair_bb.push(pv::PropPairIdx {
                a: i as i32,
                b: j as i32,
            });
        }
    }

    let mut pair_br = Vec::with_capacity(nb * nr);
    for i in 0..nb {
        for s in 0..nr {
            pair_br.push(pv::PropPairIdx {
                a: i as i32,
                b: s as i32,
            });
        }
    }

    let mut edge_idx = Vec::with_capacity(nb * 3);
    for i in 0..nb {
        for e in 0..3 {
            edge_idx.push(pv::PropPairIdx {
                a: i as i32,
                b: e,
            });
        }
    }

    let mut pair_zb = Vec::with_capacity(z_blades * nb);
    for b in 0..z_blades {
        for j in 0..nb {
            pair_zb.push(pv::PropPairIdx {
                a: b as i32,
                b: j as i32,
            });
        }
    }

    let mut pair_rw = Vec::with_capacity(nr * nw);
    for s in 0..nr {
        for w in 0..nw {
            pair_rw.push(pv::PropPairIdx {
                a: s as i32,
                b: w as i32,
            });
        }
    }

    PackedPropTopology {
        panel_meta,
        te_panel_idx,
        blade_rot,
        wake_rot,
        pair_bb,
        pair_br,
        edge_idx,
        pair_zb,
        pair_rw,
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct PropEvalConfig {
    #[serde(default = "default_n_rps")]
    pub n_rps: f64,
    #[serde(default = "default_j_adv")]
    pub j_adv: f64,
    #[serde(default = "default_rho")]
    pub rho: f64,
    #[serde(default = "default_nu_cst")]
    pub nu_cst: f64,
    /// Optional thrust-coefficient estimate `KT0` for momentum-consistent wake pitch `dxStep`.
    #[serde(default)]
    pub kt_est: Option<f64>,
    #[serde(default = "default_prop_core_eps")]
    pub core_eps: f64,
    #[serde(default = "default_cl_max")]
    pub cl_max: f64,
}

fn default_n_rps() -> f64 {
    15.0
}
fn default_j_adv() -> f64 {
    0.85
}
fn default_rho() -> f64 {
    1000.0
}
fn default_nu_cst() -> f64 {
    1.0
}
fn default_prop_core_eps() -> f64 {
    0.06
}
fn default_cl_max() -> f64 {
    0.60
}

impl Default for PropEvalConfig {
    fn default() -> Self {
        Self {
            n_rps: default_n_rps(),
            j_adv: default_j_adv(),
            rho: default_rho(),
            nu_cst: default_nu_cst(),
            kt_est: None,
            core_eps: default_prop_core_eps(),
            cl_max: default_cl_max(),
        }
    }
}

impl PropEvalConfig {
    pub fn compute_dx_step(&self, spec: &PropSpec) -> f64 {
        let j = self.j_adv;
        let pitch_fac = match self.kt_est {
            Some(kt0) if kt0 > 0.0 && j.abs() > 1.0e-6 => {
                (j * (1.0 + 0.175 * ((1.0 + 8.0 * kt0 / (PI * j * j)).max(0.0).sqrt() - 1.0)))
                    .max(0.35)
            }
            _ => (1.1 * j).max(0.45),
        };
        pitch_fac * spec.diam_m / (spec.m_steps as f64)
    }

    fn to_params(&self, spec: &PropSpec) -> pv::PropParams {
        pv::PropParams {
            diam: spec.diam_m,
            nRps: self.n_rps,
            jAdv: self.j_adv,
            rho: self.rho,
            nuCst: self.nu_cst,
            dxStep: self.compute_dx_step(spec),
            coreEps: self.core_eps,
            clMax: self.cl_max,
            zBlades: spec.z_blades as f64,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct PropMetrics {
    pub backend: String,
    pub j_adv: f64,
    pub kt: f64,
    pub kq10: f64,
    pub eta_o: f64,
    pub kt_inv: f64,
    pub kq10_inv: f64,
    pub cl_pen: f64,
    pub ae_a0: f64,
    pub thrust_n: f64,
    pub torque_nm: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct PropGrads {
    pub d_r_nodes: Vec<f64>,
    pub d_pitch_d: Vec<f64>,
    pub d_camber_c: Vec<f64>,
    pub d_chord_d: Vec<f64>,
    pub d_skew_d: Vec<f64>,
    pub d_rake_d: Vec<f64>,
    pub d_thick_d: Vec<f64>,
    pub d_j_adv: f64,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, JsonSchema)]
pub struct PropCurveFit {
    pub d_prop: f64,
    pub rho: f64,
    pub kt0: f64,
    pub kt1: f64,
    pub kt2: f64,
    pub kq0: f64,
    pub kq1: f64,
    pub kq2: f64,
    pub eta_shaft: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct PropPolarConfig {
    #[serde(default = "default_j_min")]
    pub j_min: f64,
    #[serde(default = "default_j_max")]
    pub j_max: f64,
    #[serde(default = "default_n_j")]
    pub n_points: usize,
    #[serde(default = "default_eta_shaft")]
    pub eta_shaft: f64,
    #[serde(flatten)]
    pub eval: PropEvalConfig,
}

fn default_j_min() -> f64 {
    0.40
}
fn default_j_max() -> f64 {
    1.25
}
fn default_n_j() -> usize {
    9
}
fn default_eta_shaft() -> f64 {
    0.98
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct PropPolarSummary {
    pub backend: String,
    pub peak_eta_o: f64,
    pub best_j: f64,
    pub ae_a0: f64,
    pub curve_fit: PropCurveFit,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct PropOptConfig {
    pub kt_target: f64,
    #[serde(flatten)]
    pub eval: PropEvalConfig,
    #[serde(default = "default_kt_pen")]
    pub kt_penalty: f64,
    #[serde(default = "default_w_cl")]
    pub cl_weight: f64,
    #[serde(default = "default_prop_smooth")]
    pub smoothness_weight: f64,
    #[serde(default)]
    pub vary_camber: bool,
    #[serde(default)]
    pub check_fd: bool,
    #[serde(default)]
    pub lbfgs: LbfgsConfig,
}

fn default_kt_pen() -> f64 {
    250.0
}
fn default_w_cl() -> f64 {
    35.0
}
fn default_prop_smooth() -> f64 {
    0.05
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct PropOptReport {
    pub backend: String,
    pub kt_target: f64,
    pub initial_kt: f64,
    pub final_kt: f64,
    pub initial_eta_o: f64,
    pub final_eta_o: f64,
    pub pitch_d: Vec<f64>,
    pub camber_c: Vec<f64>,
    pub lbfgs: LbfgsResult,
    pub fd_check: Option<FdCheckReport>,
}

pub struct PropVlmSolver {
    vlm: pv::PropVlmGradKernels,
    cad: pc::PropCadKernels,
}

impl PropVlmSolver {
    pub fn new(rt: &Runtime) -> Result<Self, String> {
        let vlm = pv::PropVlmGradKernels::new(rt).map_err(|e| e.to_string())?;
        let cad = pc::PropCadKernels::new(rt).map_err(|e| e.to_string())?;
        Ok(Self { vlm, cad })
    }

    pub fn runtime(&self) -> &Runtime {
        self.vlm.runtime()
    }

    fn metrics_from_out(
        &self,
        spec: &PropSpec,
        cfg: &PropEvalConfig,
        out: pv::PropVlmOut,
    ) -> PropMetrics {
        let d4 = spec.diam_m.powi(4);
        let d5 = d4 * spec.diam_m;
        let n2 = cfg.n_rps * cfg.n_rps;
        let thrust = out.kt * cfg.rho * n2 * d4;
        let torque = (0.1 * out.kq10) * cfg.rho * n2 * d5;
        PropMetrics {
            backend: self.runtime().backend().to_string(),
            j_adv: cfg.j_adv,
            kt: out.kt,
            kq10: out.kq10,
            eta_o: out.etaO,
            kt_inv: out.ktInv,
            kq10_inv: out.kq10Inv,
            cl_pen: out.clPen,
            ae_a0: out.aeA0,
            thrust_n: thrust,
            torque_nm: torque,
        }
    }

    pub fn eval_open_water(
        &self,
        spec: &PropSpec,
        cfg: &PropEvalConfig,
    ) -> Result<PropMetrics, String> {
        let nr = spec.validate()?;
        let topo = pack_prop_topology(nr, spec.nc, spec.z_blades, spec.m_steps, spec.n_turns);
        let rt = self.runtime();

        let r_buf = rt.buffer_from_slice(&spec.r_nodes).map_err(|e| e.to_string())?;
        let p_buf = rt.buffer_from_slice(&spec.pitch_d).map_err(|e| e.to_string())?;
        let cam_buf = rt.buffer_from_slice(&spec.camber_c).map_err(|e| e.to_string())?;
        let ch_buf = rt.buffer_from_slice(&spec.chord_d).map_err(|e| e.to_string())?;
        let sk_buf = rt.buffer_from_slice(&spec.skew_d).map_err(|e| e.to_string())?;
        let rk_buf = rt.buffer_from_slice(&spec.rake_d).map_err(|e| e.to_string())?;
        let th_buf = rt.buffer_from_slice(&spec.thick_d).map_err(|e| e.to_string())?;

        let meta_buf = rt
            .buffer_from_slice(&topo.panel_meta)
            .map_err(|e| e.to_string())?;
        let te_buf = rt
            .buffer_from_slice(&topo.te_panel_idx)
            .map_err(|e| e.to_string())?;
        let brot_buf = rt
            .buffer_from_slice(&topo.blade_rot)
            .map_err(|e| e.to_string())?;
        let wrot_buf = rt
            .buffer_from_slice(&topo.wake_rot)
            .map_err(|e| e.to_string())?;
        let pbb_buf = rt.buffer_from_slice(&topo.pair_bb).map_err(|e| e.to_string())?;
        let pbr_buf = rt.buffer_from_slice(&topo.pair_br).map_err(|e| e.to_string())?;
        let eidx_buf = rt
            .buffer_from_slice(&topo.edge_idx)
            .map_err(|e| e.to_string())?;
        let pzb_buf = rt.buffer_from_slice(&topo.pair_zb).map_err(|e| e.to_string())?;
        let prw_buf = rt.buffer_from_slice(&topo.pair_rw).map_err(|e| e.to_string())?;

        let out = self
            .vlm
            .prop_vlm_eval_f64(
                &r_buf,
                &p_buf,
                &cam_buf,
                &ch_buf,
                &sk_buf,
                &rk_buf,
                &th_buf,
                &meta_buf,
                &te_buf,
                &brot_buf,
                &wrot_buf,
                &pbb_buf,
                &pbr_buf,
                &eidx_buf,
                &pzb_buf,
                &prw_buf,
                cfg.to_params(spec),
            )
            .map_err(|e| e.to_string())?;
        Ok(self.metrics_from_out(spec, cfg, out))
    }

    pub fn eval_open_water_vjp(
        &self,
        spec: &PropSpec,
        cfg: &PropEvalConfig,
        seed: pv::PropVlmOut,
    ) -> Result<(PropMetrics, PropGrads), String> {
        let nr = spec.validate()?;
        let topo = pack_prop_topology(nr, spec.nc, spec.z_blades, spec.m_steps, spec.n_turns);
        let rt = self.runtime();

        let r_buf = rt.buffer_from_slice(&spec.r_nodes).map_err(|e| e.to_string())?;
        let p_buf = rt.buffer_from_slice(&spec.pitch_d).map_err(|e| e.to_string())?;
        let cam_buf = rt.buffer_from_slice(&spec.camber_c).map_err(|e| e.to_string())?;
        let ch_buf = rt.buffer_from_slice(&spec.chord_d).map_err(|e| e.to_string())?;
        let sk_buf = rt.buffer_from_slice(&spec.skew_d).map_err(|e| e.to_string())?;
        let rk_buf = rt.buffer_from_slice(&spec.rake_d).map_err(|e| e.to_string())?;
        let th_buf = rt.buffer_from_slice(&spec.thick_d).map_err(|e| e.to_string())?;

        let meta_buf = rt
            .buffer_from_slice(&topo.panel_meta)
            .map_err(|e| e.to_string())?;
        let te_buf = rt
            .buffer_from_slice(&topo.te_panel_idx)
            .map_err(|e| e.to_string())?;
        let brot_buf = rt
            .buffer_from_slice(&topo.blade_rot)
            .map_err(|e| e.to_string())?;
        let wrot_buf = rt
            .buffer_from_slice(&topo.wake_rot)
            .map_err(|e| e.to_string())?;
        let pbb_buf = rt.buffer_from_slice(&topo.pair_bb).map_err(|e| e.to_string())?;
        let pbr_buf = rt.buffer_from_slice(&topo.pair_br).map_err(|e| e.to_string())?;
        let eidx_buf = rt
            .buffer_from_slice(&topo.edge_idx)
            .map_err(|e| e.to_string())?;
        let pzb_buf = rt.buffer_from_slice(&topo.pair_zb).map_err(|e| e.to_string())?;
        let prw_buf = rt.buffer_from_slice(&topo.pair_rw).map_err(|e| e.to_string())?;

        let (out, g) = self
            .vlm
            .prop_vlm_eval_f64_vjp(
                &r_buf,
                &p_buf,
                &cam_buf,
                &ch_buf,
                &sk_buf,
                &rk_buf,
                &th_buf,
                &meta_buf,
                &te_buf,
                &brot_buf,
                &wrot_buf,
                &pbb_buf,
                &pbr_buf,
                &eidx_buf,
                &pzb_buf,
                &prw_buf,
                cfg.to_params(spec),
                seed,
            )
            .map_err(|e| e.to_string())?;

        // Exact ABI mapping from `PropVlmEvalF64Grad`: `d_wake_rot: PropParams` holds `d_params`!
        let grads = PropGrads {
            d_r_nodes: g.d_r_nodes.to_vec(),
            d_pitch_d: g.d_pitch_d.to_vec(),
            d_camber_c: g.d_camber_c.to_vec(),
            d_chord_d: g.d_chord_d.to_vec(),
            d_skew_d: g.d_skew_d.to_vec(),
            d_rake_d: g.d_rake_d.to_vec(),
            d_thick_d: g.d_thick_d.to_vec(),
            d_j_adv: g.d_wake_rot.jAdv,
        };
        Ok((self.metrics_from_out(spec, cfg, out), grads))
    }

    /// Sweeps open-water `J` across `[j_min..j_max]` and fits quadratic `KT(J)`, `10KQ(J)` polynomials
    /// for seamless hand-off to `self_prop.solve`.
    pub fn sweep_open_water_curve(
        &self,
        spec: &PropSpec,
        cfg: &PropPolarConfig,
    ) -> Result<(PropPolarSummary, TableArtifact), String> {
        if !cfg.j_min.is_finite() || !cfg.j_max.is_finite() || !(cfg.j_min < cfg.j_max) {
            return Err(format!(
                "PropPolarConfig requires finite j_min < j_max (got [{}, {}])",
                cfg.j_min, cfg.j_max
            ));
        }
        let n = cfg.n_points.max(3);
        let mut eval_cfg = cfg.eval.clone();
        let mut rows = Vec::with_capacity(n);
        let mut js = Vec::with_capacity(n);
        let mut kts = Vec::with_capacity(n);
        let mut kq10s = Vec::with_capacity(n);
        let mut peak_eta = 0.0f64;
        let mut best_j = cfg.j_min;
        let mut ae_a0 = 0.0f64;

        for i in 0..n {
            let j = cfg.j_min + (cfg.j_max - cfg.j_min) * (i as f64) / ((n - 1) as f64);
            eval_cfg.j_adv = j;
            let m = self.eval_open_water(spec, &eval_cfg)?;
            ae_a0 = m.ae_a0;
            if m.kt > 0.0 && m.kq10 > 0.0 && m.eta_o > peak_eta {
                peak_eta = m.eta_o;
                best_j = j;
            }
            js.push(j);
            kts.push(m.kt);
            kq10s.push(m.kq10);
            rows.push(vec![
                j,
                m.kt,
                m.kq10,
                if m.kt > 0.0 && m.kq10 > 0.0 {
                    m.eta_o
                } else {
                    0.0
                },
                m.thrust_n,
                m.torque_nm,
                m.cl_pen,
            ]);
        }

        let kt_c = fit_quadratic_lsq(&js, &kts)?;
        let kq_c = fit_quadratic_lsq(&js, &kq10s)?;
        let fit = PropCurveFit {
            d_prop: spec.diam_m,
            rho: cfg.eval.rho,
            kt0: kt_c[0],
            kt1: kt_c[1],
            kt2: kt_c[2],
            kq0: kq_c[0],
            kq1: kq_c[1],
            kq2: kq_c[2],
            eta_shaft: cfg.eta_shaft,
        };

        let mut summary_map = BTreeMap::new();
        summary_map.insert("peak_eta_o".to_string(), peak_eta);
        summary_map.insert("best_j".to_string(), best_j);
        summary_map.insert("ae_a0".to_string(), ae_a0);
        summary_map.insert("d_prop".to_string(), fit.d_prop);
        summary_map.insert("rho".to_string(), fit.rho);
        summary_map.insert("kt0".to_string(), fit.kt0);
        summary_map.insert("kt1".to_string(), fit.kt1);
        summary_map.insert("kt2".to_string(), fit.kt2);
        summary_map.insert("kq0".to_string(), fit.kq0);
        summary_map.insert("kq1".to_string(), fit.kq1);
        summary_map.insert("kq2".to_string(), fit.kq2);
        summary_map.insert("eta_shaft".to_string(), fit.eta_shaft);

        let summary = PropPolarSummary {
            backend: self.runtime().backend().to_string(),
            peak_eta_o: peak_eta,
            best_j,
            ae_a0,
            curve_fit: fit,
        };
        let table = TableArtifact {
            title: format!("{} Open-Water Curve", spec.name),
            columns: vec![
                "j_adv".to_string(),
                "kt".to_string(),
                "kq10".to_string(),
                "eta_o".to_string(),
                "thrust_n".to_string(),
                "torque_nm".to_string(),
                "cl_pen".to_string(),
            ],
            units: vec![
                "-".to_string(),
                "-".to_string(),
                "-".to_string(),
                "-".to_string(),
                "N".to_string(),
                "N*m".to_string(),
                "-".to_string(),
            ],
            rows,
            summary: summary_map,
        };
        Ok((summary, table))
    }

    /// Optimizes radial `pitch_d` (and optionally `camber_c`) via `@grad` L-BFGS-B to maximize
    /// open-water efficiency `eta_O` at thrust target `cfg.kt_target`.
    pub fn optimize_blade_schedules(
        &self,
        base_spec: &PropSpec,
        cfg: &PropOptConfig,
    ) -> Result<(PropSpec, PropOptReport), String> {
        let nr = base_spec.validate()?;
        let ns = nr + 1;
        let topo = pack_prop_topology(
            nr,
            base_spec.nc,
            base_spec.z_blades,
            base_spec.m_steps,
            base_spec.n_turns,
        );
        let rt = self.runtime();

        let mut eval_cfg = cfg.eval.clone();
        if eval_cfg.kt_est.is_none() && cfg.kt_target > 0.0 {
            eval_cfg.kt_est = Some(cfg.kt_target);
        }
        let params = eval_cfg.to_params(base_spec);
        let init_m = self.eval_open_water(base_spec, &eval_cfg)?;

        let r_buf = rt
            .buffer_from_slice(&base_spec.r_nodes)
            .map_err(|e| e.to_string())?;
        let ch_buf = rt
            .buffer_from_slice(&base_spec.chord_d)
            .map_err(|e| e.to_string())?;
        let sk_buf = rt
            .buffer_from_slice(&base_spec.skew_d)
            .map_err(|e| e.to_string())?;
        let rk_buf = rt
            .buffer_from_slice(&base_spec.rake_d)
            .map_err(|e| e.to_string())?;
        let th_buf = rt
            .buffer_from_slice(&base_spec.thick_d)
            .map_err(|e| e.to_string())?;
        let meta_buf = rt
            .buffer_from_slice(&topo.panel_meta)
            .map_err(|e| e.to_string())?;
        let te_buf = rt
            .buffer_from_slice(&topo.te_panel_idx)
            .map_err(|e| e.to_string())?;
        let brot_buf = rt
            .buffer_from_slice(&topo.blade_rot)
            .map_err(|e| e.to_string())?;
        let wrot_buf = rt
            .buffer_from_slice(&topo.wake_rot)
            .map_err(|e| e.to_string())?;
        let pbb_buf = rt.buffer_from_slice(&topo.pair_bb).map_err(|e| e.to_string())?;
        let pbr_buf = rt.buffer_from_slice(&topo.pair_br).map_err(|e| e.to_string())?;
        let eidx_buf = rt
            .buffer_from_slice(&topo.edge_idx)
            .map_err(|e| e.to_string())?;
        let pzb_buf = rt.buffer_from_slice(&topo.pair_zb).map_err(|e| e.to_string())?;
        let prw_buf = rt.buffer_from_slice(&topo.pair_rw).map_err(|e| e.to_string())?;

        // Pack design vector x: `pitch_d[0..ns]` (+ `10.0 * camber_c[0..ns]` scaled to O(1) when `vary_camber`)
        let cam_scale = 10.0;
        let mut x0 = base_spec.pitch_d.clone();
        let mut bounds = vec![(0.65, 2.35); ns];
        if cfg.vary_camber {
            x0.extend(base_spec.camber_c.iter().map(|&c| c * cam_scale));
            bounds.extend(std::iter::repeat_n((0.0, 0.05 * cam_scale), ns));
        }

        let eval_obj_and_grad = |x: &[f64]| -> Result<(f64, Vec<f64>), String> {
            let pitch = &x[0..ns];
            let cam: Vec<f64> = if cfg.vary_camber {
                x[ns..2 * ns].iter().map(|&v| v / cam_scale).collect()
            } else {
                base_spec.camber_c.clone()
            };

            let p_buf = rt.buffer_from_slice(pitch).map_err(|e| e.to_string())?;
            let cam_buf = rt.buffer_from_slice(&cam).map_err(|e| e.to_string())?;
            let (out, tape) = self
                .vlm
                .prop_vlm_eval_f64_fwd(
                    &r_buf,
                    &p_buf,
                    &cam_buf,
                    &ch_buf,
                    &sk_buf,
                    &rk_buf,
                    &th_buf,
                    &meta_buf,
                    &te_buf,
                    &brot_buf,
                    &wrot_buf,
                    &pbb_buf,
                    &pbr_buf,
                    &eidx_buf,
                    &pzb_buf,
                    &prw_buf,
                    params,
                )
                .map_err(|e| e.to_string())?;

            let d_kt = out.kt - cfg.kt_target;
            let rho_p = cfg.kt_penalty.max(10.0);
            let w_cl = cfg.cl_weight.max(0.0);
            let mut loss = -out.etaO + 0.5 * rho_p * d_kt * d_kt + w_cl * out.clPen;

            let seed = pv::PropVlmOut {
                kt: rho_p * d_kt,
                kq10: 0.0,
                etaO: -1.0,
                ktInv: 0.0,
                kq10Inv: 0.0,
                clPen: w_cl,
                aeA0: 0.0,
            };
            let grad = self
                .vlm
                .prop_vlm_eval_f64_bwd(&tape, seed)
                .map_err(|e| e.to_string())?;

            let mut gx = grad.d_pitch_d.to_vec();
            let sw = cfg.smoothness_weight.max(0.0);
            for i in 1..(ns - 1) {
                let d2 = pitch[i + 1] - 2.0 * pitch[i] + pitch[i - 1];
                loss += 0.5 * sw * d2 * d2;
                gx[i - 1] += sw * d2;
                gx[i] -= 2.0 * sw * d2;
                gx[i + 1] += sw * d2;
            }
            if cfg.vary_camber {
                let mut g_cam: Vec<f64> = grad
                    .d_camber_c
                    .as_slice()
                    .iter()
                    .map(|&g| g / cam_scale)
                    .collect();
                let sw_c = sw * 2.0;
                for i in 1..(ns - 1) {
                    let u_im1 = x[ns + i - 1];
                    let u_i = x[ns + i];
                    let u_ip1 = x[ns + i + 1];
                    let d2 = u_ip1 - 2.0 * u_i + u_im1;
                    loss += 0.5 * sw_c * d2 * d2;
                    g_cam[i - 1] += sw_c * d2;
                    g_cam[i] -= 2.0 * sw_c * d2;
                    g_cam[i + 1] += sw_c * d2;
                }
                gx.extend_from_slice(&g_cam);
            }
            Ok((loss, gx))
        };

        let fd_check = if cfg.check_fd {
            let (_f0, g_ana) = eval_obj_and_grad(&x0)?;
            Some(verify_central_fd(&x0, &g_ana, 1.0e-5, |xp| {
                eval_obj_and_grad(xp).map(|(v, _)| v)
            })?)
        } else {
            None
        };

        let lbfgs = lbfgs_b_minimize(&x0, &bounds, &cfg.lbfgs, eval_obj_and_grad)?;

        let mut opt_spec = base_spec.clone();
        opt_spec.name = format!("{}_opt", base_spec.name);
        opt_spec.pitch_d = lbfgs.x[0..ns].to_vec();
        if cfg.vary_camber {
            opt_spec.camber_c = lbfgs.x[ns..2 * ns]
                .iter()
                .map(|&v| v / cam_scale)
                .collect();
        }
        let final_m = self.eval_open_water(&opt_spec, &eval_cfg)?;

        Ok((
            opt_spec.clone(),
            PropOptReport {
                backend: rt.backend().to_string(),
                kt_target: cfg.kt_target,
                initial_kt: init_m.kt,
                final_kt: final_m.kt,
                initial_eta_o: init_m.eta_o,
                final_eta_o: final_m.eta_o,
                pitch_d: opt_spec.pitch_d,
                camber_c: opt_spec.camber_c,
                lbfgs,
                fd_check,
            },
        ))
    }

    /// Generates a closed, outward-CCW 3D propeller blade [`MeshArtifact`] in metres using `prop_cad`.
    pub fn build_blade_mesh(
        &self,
        spec: &PropSpec,
        nu_chord: usize,
        nv_radial: usize,
        te_half_min_mm: f64,
        all_blades: bool,
    ) -> Result<MeshArtifact, String> {
        spec.validate()?;
        let rt = self.runtime();
        let nu = nu_chord.max(5);
        let nv = nv_radial.max(5);
        let nuv = nu * nv;
        let nt = 4 * (nu - 1) * (nv - 1) + 2 * (nv - 1) + 4 * (nu - 2) + 2;

        let r_tip = 0.5 * spec.diam_m;
        let r_knots: Vec<f64> = spec.r_nodes.iter().map(|&r| r / r_tip).collect();
        let r_min = *r_knots.first().unwrap();
        let r_max = *r_knots.last().unwrap();
        let r_fracs: Vec<f64> = (0..nv)
            .map(|j| r_min + (r_max - r_min) * (j as f64) / ((nv - 1) as f64))
            .collect();

        // Cosine-clustered chord stations in [0, 1] with NACA 4-digit thickness shape (exact 0 at LE `s=0`)
        let mut s_arr = Vec::with_capacity(nu);
        let mut tau_arr = Vec::with_capacity(nu);
        for i in 0..nu {
            let s = if i == 0 {
                0.0
            } else if i + 1 == nu {
                1.0
            } else {
                0.5 * (1.0 - (PI * (i as f64) / ((nu - 1) as f64)).cos())
            };
            let tau = if i == 0 {
                0.0
            } else {
                (10.0
                    * (0.2969 * s.sqrt() - 0.1260 * s - 0.3516 * s * s + 0.2843 * s.powi(3)
                        - 0.1036 * s.powi(4)))
                .clamp(0.0, 1.0)
            };
            s_arr.push(s);
            tau_arr.push(tau);
        }

        let uv_idx: Vec<i32> = (0..nuv as i32).collect();
        let tri_idx: Vec<i32> = (0..nt as i32).collect();

        let rk_buf = rt.buffer_from_slice(&r_knots).map_err(|e| e.to_string())?;
        let p_buf = rt
            .buffer_from_slice(&spec.pitch_d)
            .map_err(|e| e.to_string())?;
        let cam_buf = rt
            .buffer_from_slice(&spec.camber_c)
            .map_err(|e| e.to_string())?;
        let ch_buf = rt
            .buffer_from_slice(&spec.chord_d)
            .map_err(|e| e.to_string())?;
        let sk_buf = rt
            .buffer_from_slice(&spec.skew_d)
            .map_err(|e| e.to_string())?;
        let rake_buf = rt
            .buffer_from_slice(&spec.rake_d)
            .map_err(|e| e.to_string())?;
        let th_buf = rt
            .buffer_from_slice(&spec.thick_d)
            .map_err(|e| e.to_string())?;
        let rf_buf = rt.buffer_from_slice(&r_fracs).map_err(|e| e.to_string())?;
        let s_buf = rt.buffer_from_slice(&s_arr).map_err(|e| e.to_string())?;
        let tau_buf = rt.buffer_from_slice(&tau_arr).map_err(|e| e.to_string())?;
        let uv_buf = rt.buffer_from_slice(&uv_idx).map_err(|e| e.to_string())?;
        let tidx_buf = rt.buffer_from_slice(&tri_idx).map_err(|e| e.to_string())?;

        let n_blades = if all_blades { spec.z_blades } else { 1 };
        let diam_mm = spec.diam_m * 1000.0;
        let te_min = te_half_min_mm.max(0.15);
        let mut all_tris = Vec::with_capacity(nt * n_blades);

        for b in 0..n_blades {
            let theta_b = 2.0 * PI * (b as f64) / (spec.z_blades as f64);
            let surf = self
                .cad
                .prop_cad_blade_surfaces_f64(
                    &rk_buf,
                    &p_buf,
                    &cam_buf,
                    &ch_buf,
                    &sk_buf,
                    &rake_buf,
                    &th_buf,
                    &rf_buf,
                    &s_buf,
                    &tau_buf,
                    &uv_buf,
                    pc::PropCadParams {
                        diamMm: diam_mm,
                        teHalfMinMm: te_min,
                        thetaB: theta_b,
                    },
                )
                .map_err(|e| e.to_string())?;

            let tris_buf = self
                .cad
                .prop_cad_blade_tris_f32(&surf, &tidx_buf, nu as i32, nv as i32, 0.001, 0.0)
                .map_err(|e| e.to_string())?;
            for t in tris_buf.as_slice() {
                all_tris.push([
                    t.a.x, t.a.y, t.a.z, t.b.x, t.b.y, t.b.z, t.c.x, t.c.y, t.c.z,
                ]);
            }
        }

        Ok(MeshArtifact {
            name: format!("{}_blades", spec.name),
            tris: all_tris,
        })
    }
}

fn fit_quadratic_lsq(xs: &[f64], ys: &[f64]) -> Result<[f64; 3], String> {
    assert_eq!(xs.len(), ys.len());
    if xs.len() < 3 {
        return Err("quadratic open-water curve fit requires >= 3 J points".to_string());
    }
    let mut ata = [0.0f64; 9];
    let mut aty = [0.0f64; 3];
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        let basis = [1.0, x, x * x];
        for r in 0..3 {
            aty[r] += basis[r] * y;
            for c in 0..3 {
                ata[r * 3 + c] += basis[r] * basis[c];
            }
        }
    }
    let inv = invert_dense(&ata, 3)?;
    let mut coef = [0.0f64; 3];
    for r in 0..3 {
        coef[r] = inv[r * 3] * aty[0] + inv[r * 3 + 1] * aty[1] + inv[r * 3 + 2] * aty[2];
    }
    Ok(coef)
}
