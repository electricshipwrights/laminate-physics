//! Differentiable 3D hydrofoil vortex-lattice solver (`lam_hullwave/hullwave_vlm_grad.lay`)
//! for single lifting wings and coupled multi-surface main-foil + stabilizer + strut systems.

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::fs;
use std::path::Path;

use lam_artifacts::TableArtifact;
use lam_opt::{FdCheckReport, LbfgsConfig, LbfgsResult, lbfgs_b_minimize, verify_central_fd};
use lam_rt::Runtime;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::hullwave_vlm_grad_gen as vg;

/// Single-wing hydrofoil spanwise station specification (`ns = y_stat.len() - 1` strips, `nc` chordwise panels).
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct FoilWingSpec {
    pub name: String,
    /// Chordwise panel count (`>= 2`, use `>= 6` when `camber != 0`).
    pub nc: usize,
    /// Strictly increasing spanwise quarter-chord coordinates `y` [m] (`+y` port).
    pub y_stat: Vec<f64>,
    /// Section chord lengths [m].
    pub chord: Vec<f64>,
    /// Section twist angles about quarter-chord [rad] (`> 0` nose-up).
    pub twist: Vec<f64>,
    /// Parabolic camber ratios `f/c` (`0.02` = 2%).
    pub camber: Vec<f64>,
    /// Longitudinal quarter-chord `x` offsets [m] (`+x` forward).
    pub sweep: Vec<f64>,
    /// Vertical quarter-chord `z` coordinates [m] (`+z` up; e.g. `-0.4` for 0.4 m submergence).
    pub dihedral: Vec<f64>,
}

impl FoilWingSpec {
    /// Planar rectangular wing of `span` [m] and constant `chord` [m].
    pub fn rectangular(
        span: f64,
        chord: f64,
        twist_rad: f64,
        camber: f64,
        depth_m: f64,
        ns: usize,
        nc: usize,
    ) -> Self {
        let ns = ns.max(4);
        let nc = nc.max(2);
        let n_st = ns + 1;
        let y_stat: Vec<f64> = (0..n_st)
            .map(|i| -0.5 * span + span * (i as f64) / (ns as f64))
            .collect();
        let z0 = if depth_m == 0.0 { 0.0 } else { -depth_m.abs() };
        Self {
            name: format!("rect_foil_{span}x{chord}"),
            nc,
            y_stat,
            chord: vec![chord; n_st],
            twist: vec![twist_rad; n_st],
            camber: vec![camber; n_st],
            sweep: vec![0.0; n_st],
            dihedral: vec![z0; n_st],
        }
    }

    /// Symmetric linearly tapered hydrofoil wing.
    pub fn tapered(
        span: f64,
        root_chord: f64,
        tip_chord: f64,
        twist_rad: f64,
        camber: f64,
        sweep_tip_m: f64,
        depth_m: f64,
        ns: usize,
        nc: usize,
    ) -> Self {
        let ns = ns.max(4);
        let nc = nc.max(2);
        let n_st = ns + 1;
        let half = 0.5 * span;
        let z0 = if depth_m == 0.0 { 0.0 } else { -depth_m.abs() };
        let mut y_stat = Vec::with_capacity(n_st);
        let mut chord = Vec::with_capacity(n_st);
        let mut sweep = Vec::with_capacity(n_st);
        for i in 0..n_st {
            let y = -half + span * (i as f64) / (ns as f64);
            let eta = (y.abs() / half.max(1e-9)).clamp(0.0, 1.0);
            y_stat.push(y);
            chord.push(root_chord + eta * (tip_chord - root_chord));
            sweep.push(eta * sweep_tip_m);
        }
        Self {
            name: format!("tapered_foil_{span}"),
            nc,
            y_stat,
            chord,
            twist: vec![twist_rad; n_st],
            camber: vec![camber; n_st],
            sweep,
            dihedral: vec![z0; n_st],
        }
    }

    pub fn validate(&self) -> Result<usize, String> {
        let n = self.y_stat.len();
        if n < 2 {
            return Err("FoilWingSpec requires at least 2 stations".to_string());
        }
        if self.nc == 0 {
            return Err("FoilWingSpec.nc must be >= 1".to_string());
        }
        for (label, v) in [
            ("chord", &self.chord),
            ("twist", &self.twist),
            ("camber", &self.camber),
            ("sweep", &self.sweep),
            ("dihedral", &self.dihedral),
        ] {
            if v.len() != n {
                return Err(format!(
                    "FoilWingSpec.{label} has length {}, expected {n}",
                    v.len()
                ));
            }
        }
        for i in 1..n {
            if self.y_stat[i] <= self.y_stat[i - 1] {
                return Err("FoilWingSpec.y_stat must be strictly increasing".to_string());
            }
        }
        Ok(n - 1)
    }

    pub fn load_json(path: &Path) -> Result<Self, String> {
        let txt = fs::read_to_string(path)
            .map_err(|e| format!("read {}: {e}", path.display()))?;
        let spec: Self = serde_json::from_str(&txt)
            .map_err(|e| format!("invalid FoilWingSpec JSON {}: {e}", path.display()))?;
        spec.validate()?;
        Ok(spec)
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

/// One lifting surface in a multi-surface hydrofoil system (`sid = 0` is the main foil for `mRoot`).
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct FoilSurfaceSpec {
    pub surface_id: i32,
    pub name: String,
    pub nc: usize,
    pub x_c4: Vec<f64>,
    pub y_c4: Vec<f64>,
    pub z_c4: Vec<f64>,
    pub chord: Vec<f64>,
    pub twist: Vec<f64>,
    pub camber: Vec<f64>,
    pub roll: Vec<f64>,
    pub thick: Vec<f64>,
}

/// Coupled multi-surface hydrofoil assembly (e.g. main wing + aft stabilizer + vertical strut).
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct FoilSystemSpec {
    pub name: String,
    pub surfaces: Vec<FoilSurfaceSpec>,
}

impl FoilSystemSpec {
    /// Wraps a single [`FoilWingSpec`] as a 1-surface multi-foil assembly (`thick_ratio = t/c`).
    pub fn from_wing(wing: &FoilWingSpec, thick_ratio: f64) -> Result<Self, String> {
        wing.validate()?;
        let n = wing.y_stat.len();
        let thick = wing.chord.iter().map(|&c| c * thick_ratio).collect();
        Ok(Self {
            name: wing.name.clone(),
            surfaces: vec![FoilSurfaceSpec {
                surface_id: 0,
                name: wing.name.clone(),
                nc: wing.nc,
                x_c4: wing.sweep.clone(),
                y_c4: wing.y_stat.clone(),
                z_c4: wing.dihedral.clone(),
                chord: wing.chord.clone(),
                twist: wing.twist.clone(),
                camber: wing.camber.clone(),
                roll: vec![0.0; n],
                thick,
            }],
        })
    }

    /// Reference 3-surface hydrofoil package: main T-foil + aft horizontal stabilizer + vertical strut.
    pub fn t_foil(
        main_span: f64,
        main_chord: f64,
        stab_span: f64,
        stab_chord: f64,
        tail_arm_m: f64,
        strut_depth_m: f64,
    ) -> Self {
        let depth = strut_depth_m.abs().max(0.2);
        let ns_main = 12usize;
        let y_main: Vec<f64> = (0..=ns_main)
            .map(|i| -0.5 * main_span + main_span * (i as f64) / (ns_main as f64))
            .collect();
        let main = FoilSurfaceSpec {
            surface_id: 0,
            name: "main_foil".to_string(),
            nc: 6,
            x_c4: vec![0.15; ns_main + 1],
            y_c4: y_main,
            z_c4: vec![-depth; ns_main + 1],
            chord: vec![main_chord; ns_main + 1],
            twist: vec![2.2_f64.to_radians(); ns_main + 1],
            camber: vec![0.018; ns_main + 1],
            roll: vec![0.0; ns_main + 1],
            thick: vec![0.12 * main_chord; ns_main + 1],
        };

        let ns_stab = 8usize;
        let y_stab: Vec<f64> = (0..=ns_stab)
            .map(|i| -0.5 * stab_span + stab_span * (i as f64) / (ns_stab as f64))
            .collect();
        let stab = FoilSurfaceSpec {
            surface_id: 1,
            name: "stabilizer".to_string(),
            nc: 4,
            x_c4: vec![0.15 - tail_arm_m.abs(); ns_stab + 1],
            y_c4: y_stab,
            z_c4: vec![-depth + 0.04; ns_stab + 1],
            chord: vec![stab_chord; ns_stab + 1],
            twist: vec![-1.2_f64.to_radians(); ns_stab + 1],
            camber: vec![0.0; ns_stab + 1],
            roll: vec![0.0; ns_stab + 1],
            thick: vec![0.10 * stab_chord; ns_stab + 1],
        };

        let ns_strut = 6usize;
        let z_top = -0.05_f64.min(0.25 * depth);
        let z_strut: Vec<f64> = (0..=ns_strut)
            .map(|i| -depth + (z_top + depth) * (i as f64) / (ns_strut as f64))
            .collect();
        let strut_c = 0.85 * main_chord;
        let strut = FoilSurfaceSpec {
            surface_id: 2,
            name: "main_strut".to_string(),
            nc: 4,
            x_c4: vec![0.15; ns_strut + 1],
            y_c4: vec![0.0; ns_strut + 1],
            z_c4: z_strut,
            chord: vec![strut_c; ns_strut + 1],
            twist: vec![0.0; ns_strut + 1],
            camber: vec![0.0; ns_strut + 1],
            roll: vec![0.5 * PI; ns_strut + 1],
            thick: vec![0.12 * strut_c; ns_strut + 1],
        };

        Self {
            name: "t_foil_system".to_string(),
            surfaces: vec![main, stab, strut],
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct FoilFlowConfig {
    #[serde(default = "default_u_inf")]
    pub u_inf: f64,
    #[serde(default)]
    pub alpha_deg: f64,
    #[serde(default)]
    pub beta_deg: f64,
    #[serde(default = "default_rho")]
    pub rho: f64,
    #[serde(default = "default_nu_cst")]
    pub nu_cst: f64,
    #[serde(default = "default_g_acc")]
    pub g_acc: f64,
    #[serde(default = "default_sigma_surf")]
    pub sigma_surf: f64,
    #[serde(default = "default_core_eps")]
    pub core_eps: f64,
    #[serde(default = "default_wake_len")]
    pub wake_len: f64,
    /// `0` = unbounded fluid, `+1` = high-Fn free surface `phi=0` at `z_img`, `-1` = rigid wall.
    #[serde(default)]
    pub image_mode: i32,
    #[serde(default)]
    pub z_img: f64,
    #[serde(default)]
    pub x_ref: f64,
    #[serde(default)]
    pub z_ref: f64,
}

fn default_u_inf() -> f64 {
    3.0
}
fn default_rho() -> f64 {
    1000.0
}
fn default_nu_cst() -> f64 {
    1.004
}
fn default_g_acc() -> f64 {
    9.80665
}
fn default_sigma_surf() -> f64 {
    10.0
}
fn default_core_eps() -> f64 {
    1.0e-3
}
fn default_wake_len() -> f64 {
    40.0
}

impl Default for FoilFlowConfig {
    fn default() -> Self {
        Self {
            u_inf: default_u_inf(),
            alpha_deg: 0.0,
            beta_deg: 0.0,
            rho: default_rho(),
            nu_cst: default_nu_cst(),
            g_acc: default_g_acc(),
            sigma_surf: default_sigma_surf(),
            core_eps: default_core_eps(),
            wake_len: default_wake_len(),
            image_mode: 0,
            z_img: 0.0,
            x_ref: 0.0,
            z_ref: 0.0,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct FoilWingMetrics {
    pub backend: String,
    pub lift_n: f64,
    pub drag_i_n: f64,
    pub l_over_d_i: f64,
    pub cl: f64,
    pub cd_i: f64,
    pub m_root_nm: f64,
    pub pitch_m_nm: f64,
    pub s_ref_m2: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct FoilWingGrads {
    pub d_y_stat: Vec<f64>,
    pub d_chord: Vec<f64>,
    pub d_twist: Vec<f64>,
    pub d_camber: Vec<f64>,
    pub d_sweep: Vec<f64>,
    pub d_dihedral: Vec<f64>,
    pub d_u_inf: f64,
    pub d_rho: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct FoilMultiMetrics {
    pub backend: String,
    pub alpha_deg: f64,
    pub lift_n: f64,
    pub drag_i_n: f64,
    pub drag_v_n: f64,
    pub drag_total_n: f64,
    pub l_over_d: f64,
    pub side_f_n: f64,
    pub pitch_m_nm: f64,
    pub d_my_d_alpha_nm_rad: f64,
    pub m_root_nm: f64,
    pub cav_pen_m2: f64,
    pub s_ref_m2: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct FoilMultiGrads {
    pub d_x_c4: Vec<f64>,
    pub d_y_c4: Vec<f64>,
    pub d_z_c4: Vec<f64>,
    pub d_chord: Vec<f64>,
    pub d_twist: Vec<f64>,
    pub d_camber: Vec<f64>,
    pub d_roll: Vec<f64>,
    pub d_thick: Vec<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct FoilOptConfig {
    pub target_lift_n: f64,
    #[serde(default = "default_min_twist_deg")]
    pub min_twist_deg: f64,
    #[serde(default = "default_max_twist_deg")]
    pub max_twist_deg: f64,
    #[serde(default = "default_lift_weight")]
    pub lift_penalty_weight: f64,
    #[serde(default = "default_foil_smooth")]
    pub smoothness_weight: f64,
    #[serde(default)]
    pub check_fd: bool,
    #[serde(default)]
    pub lbfgs: LbfgsConfig,
}

fn default_min_twist_deg() -> f64 {
    -4.0
}
fn default_max_twist_deg() -> f64 {
    10.0
}
fn default_lift_weight() -> f64 {
    1500.0
}
fn default_foil_smooth() -> f64 {
    2.0
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct FoilOptReport {
    pub backend: String,
    pub target_lift_n: f64,
    pub initial_lift_n: f64,
    pub final_lift_n: f64,
    pub initial_drag_i_n: f64,
    pub final_drag_i_n: f64,
    pub span_efficiency_e: f64,
    pub twist_deg: Vec<f64>,
    pub lbfgs: LbfgsResult,
    pub fd_check: Option<FdCheckReport>,
}

struct PackedMultiFoil {
    x_c4: Vec<f64>,
    y_c4: Vec<f64>,
    z_c4: Vec<f64>,
    chord: Vec<f64>,
    twist: Vec<f64>,
    camber: Vec<f64>,
    roll: Vec<f64>,
    thick: Vec<f64>,
    panel_st0: Vec<i32>,
    panel_strip: Vec<i32>,
    panel_surf: Vec<i32>,
    panel_up: Vec<i32>,
    panel_is_te: Vec<i32>,
    panel_e0: Vec<i32>,
    panel_e1: Vec<i32>,
    panel_e3: Vec<i32>,
    panel_s0: Vec<f64>,
    panel_s1: Vec<f64>,
    edge_panel: Vec<i32>,
    edge_kind: Vec<i32>,
    te_panel_idx: Vec<i32>,
    strip_st0: Vec<i32>,
}

fn pack_multifoil_surfaces(sys: &FoilSystemSpec) -> Result<PackedMultiFoil, String> {
    if sys.surfaces.is_empty() {
        return Err("FoilSystemSpec must contain at least one surface".to_string());
    }
    let mut p = PackedMultiFoil {
        x_c4: Vec::new(),
        y_c4: Vec::new(),
        z_c4: Vec::new(),
        chord: Vec::new(),
        twist: Vec::new(),
        camber: Vec::new(),
        roll: Vec::new(),
        thick: Vec::new(),
        panel_st0: Vec::new(),
        panel_strip: Vec::new(),
        panel_surf: Vec::new(),
        panel_up: Vec::new(),
        panel_is_te: Vec::new(),
        panel_e0: Vec::new(),
        panel_e1: Vec::new(),
        panel_e3: Vec::new(),
        panel_s0: Vec::new(),
        panel_s1: Vec::new(),
        edge_panel: Vec::new(),
        edge_kind: Vec::new(),
        te_panel_idx: Vec::new(),
        strip_st0: Vec::new(),
    };

    let mut st_off = 0usize;
    let mut pan_off = 0usize;
    let mut strip_off = 0usize;

    for surf in &sys.surfaces {
        let n_st = surf.x_c4.len();
        if n_st < 2 {
            return Err(format!("surface `{}` requires >= 2 stations", surf.name));
        }
        let nc = surf.nc.max(1);
        let ns = n_st - 1;
        for (lbl, v) in [
            ("y_c4", &surf.y_c4),
            ("z_c4", &surf.z_c4),
            ("chord", &surf.chord),
            ("twist", &surf.twist),
            ("camber", &surf.camber),
            ("roll", &surf.roll),
            ("thick", &surf.thick),
        ] {
            if v.len() != n_st {
                return Err(format!(
                    "surface `{}` buffer `{lbl}` has length {}, expected {n_st}",
                    surf.name,
                    v.len()
                ));
            }
        }

        p.x_c4.extend_from_slice(&surf.x_c4);
        p.y_c4.extend_from_slice(&surf.y_c4);
        p.z_c4.extend_from_slice(&surf.z_c4);
        p.chord.extend_from_slice(&surf.chord);
        p.twist.extend_from_slice(&surf.twist);
        p.camber.extend_from_slice(&surf.camber);
        p.roll.extend_from_slice(&surf.roll);
        p.thick.extend_from_slice(&surf.thick);

        for ic in 0..nc {
            let s0 = (ic as f64) / (nc as f64);
            let s1 = ((ic + 1) as f64) / (nc as f64);
            for isp in 0..ns {
                let i = pan_off + ic * ns + isp;
                p.panel_st0.push((st_off + isp) as i32);
                p.panel_strip.push((strip_off + isp) as i32);
                p.panel_surf.push(surf.surface_id);
                p.panel_up
                    .push(if ic > 0 { (i - ns) as i32 } else { -1 });
                p.panel_is_te.push(i32::from(ic + 1 == nc));
                p.panel_s0.push(s0);
                p.panel_s1.push(s1);

                let e0 = p.edge_panel.len() as i32;
                p.edge_panel.push(i as i32);
                p.edge_kind.push(0);
                p.panel_e0.push(e0);

                let e1 = p.edge_panel.len() as i32;
                p.edge_panel.push(i as i32);
                p.edge_kind.push(1);
                p.panel_e1.push(e1);

                let e3 = if isp == 0 {
                    let idx = p.edge_panel.len() as i32;
                    p.edge_panel.push(i as i32);
                    p.edge_kind.push(2);
                    idx
                } else {
                    p.panel_e1[i - 1]
                };
                p.panel_e3.push(e3);
            }
        }
        for isp in 0..ns {
            p.strip_st0.push((st_off + isp) as i32);
            p.te_panel_idx.push((pan_off + (nc - 1) * ns + isp) as i32);
        }

        st_off += n_st;
        strip_off += ns;
        pan_off += nc * ns;
    }

    Ok(p)
}

pub struct FoilVlmSolver {
    kernels: vg::HullwaveVlmGradKernels,
}

impl FoilVlmSolver {
    pub fn new(rt: &Runtime) -> Result<Self, String> {
        let kernels = vg::HullwaveVlmGradKernels::new(rt).map_err(|e| e.to_string())?;
        Ok(Self { kernels })
    }

    pub fn runtime(&self) -> &Runtime {
        self.kernels.runtime()
    }

    pub fn raw_kernels(&self) -> &vg::HullwaveVlmGradKernels {
        &self.kernels
    }

    fn wing_metrics(&self, out: vg::HwVlmGradMetrics, flow: &FoilFlowConfig) -> FoilWingMetrics {
        let q_dyn = 0.5 * flow.rho * flow.u_inf * flow.u_inf;
        let denom = (q_dyn * out.sRef).max(1.0e-12);
        FoilWingMetrics {
            backend: self.runtime().backend().to_string(),
            lift_n: out.lift,
            drag_i_n: out.dragI,
            l_over_d_i: if out.dragI.abs() > 1.0e-12 {
                out.lift / out.dragI
            } else {
                0.0
            },
            cl: out.lift / denom,
            cd_i: out.dragI / denom,
            m_root_nm: out.mRoot,
            pitch_m_nm: out.pitchM,
            s_ref_m2: out.sRef,
        }
    }

    pub fn eval_wing(
        &self,
        wing: &FoilWingSpec,
        flow: &FoilFlowConfig,
    ) -> Result<FoilWingMetrics, String> {
        let ns = wing.validate()?;
        if !flow.u_inf.is_finite() || flow.u_inf <= 0.0 {
            return Err(format!("invalid flow.u_inf={} (must be finite and > 0)", flow.u_inf));
        }
        if !flow.rho.is_finite() || flow.rho <= 0.0 {
            return Err(format!("invalid flow.rho={} (must be finite and > 0)", flow.rho));
        }
        if !flow.alpha_deg.is_finite()
            || !flow.beta_deg.is_finite()
            || flow.alpha_deg.abs() > 1e-12
            || flow.beta_deg.abs() > 1e-12
        {
            return Err(format!(
                "eval_wing does not support non-zero/non-finite inflow angles (alpha_deg={}, beta_deg={}); use eval_multifoil(&FoilSystemSpec::from_wing(..), flow)",
                flow.alpha_deg, flow.beta_deg
            ));
        }
        let nb = wing.nc * ns;
        let rt = self.runtime();
        let y_buf = rt.buffer_from_slice(&wing.y_stat).map_err(|e| e.to_string())?;
        let c_buf = rt.buffer_from_slice(&wing.chord).map_err(|e| e.to_string())?;
        let t_buf = rt.buffer_from_slice(&wing.twist).map_err(|e| e.to_string())?;
        let m_buf = rt.buffer_from_slice(&wing.camber).map_err(|e| e.to_string())?;
        let s_buf = rt.buffer_from_slice(&wing.sweep).map_err(|e| e.to_string())?;
        let d_buf = rt
            .buffer_from_slice(&wing.dihedral)
            .map_err(|e| e.to_string())?;
        let shape_buf = rt.alloc_zeroed::<i32>(nb).map_err(|e| e.to_string())?;

        let out = self
            .kernels
            .hw_vlm_grad_steady_forces_f64(
                &y_buf,
                &c_buf,
                &t_buf,
                &m_buf,
                &s_buf,
                &d_buf,
                &shape_buf,
                wing.nc as i32,
                ns as i32,
                flow.u_inf,
                flow.rho,
                flow.core_eps,
                flow.wake_len,
                flow.image_mode,
                flow.z_img,
                flow.x_ref,
                flow.z_ref,
            )
            .map_err(|e| e.to_string())?;
        Ok(self.wing_metrics(out, flow))
    }

    pub fn eval_wing_vjp(
        &self,
        wing: &FoilWingSpec,
        flow: &FoilFlowConfig,
        seed: vg::HwVlmGradMetrics,
    ) -> Result<(FoilWingMetrics, FoilWingGrads), String> {
        let ns = wing.validate()?;
        if !flow.u_inf.is_finite() || flow.u_inf <= 0.0 {
            return Err(format!("invalid flow.u_inf={} (must be finite and > 0)", flow.u_inf));
        }
        if !flow.rho.is_finite() || flow.rho <= 0.0 {
            return Err(format!("invalid flow.rho={} (must be finite and > 0)", flow.rho));
        }
        if !flow.alpha_deg.is_finite()
            || !flow.beta_deg.is_finite()
            || flow.alpha_deg.abs() > 1e-12
            || flow.beta_deg.abs() > 1e-12
        {
            return Err(format!(
                "eval_wing_vjp does not support non-zero/non-finite inflow angles (alpha_deg={}, beta_deg={})",
                flow.alpha_deg, flow.beta_deg
            ));
        }
        let nb = wing.nc * ns;
        let rt = self.runtime();
        let y_buf = rt.buffer_from_slice(&wing.y_stat).map_err(|e| e.to_string())?;
        let c_buf = rt.buffer_from_slice(&wing.chord).map_err(|e| e.to_string())?;
        let t_buf = rt.buffer_from_slice(&wing.twist).map_err(|e| e.to_string())?;
        let m_buf = rt.buffer_from_slice(&wing.camber).map_err(|e| e.to_string())?;
        let s_buf = rt.buffer_from_slice(&wing.sweep).map_err(|e| e.to_string())?;
        let d_buf = rt
            .buffer_from_slice(&wing.dihedral)
            .map_err(|e| e.to_string())?;
        let shape_buf = rt.alloc_zeroed::<i32>(nb).map_err(|e| e.to_string())?;

        let (out, g) = self
            .kernels
            .hw_vlm_grad_steady_forces_f64_vjp(
                &y_buf,
                &c_buf,
                &t_buf,
                &m_buf,
                &s_buf,
                &d_buf,
                &shape_buf,
                wing.nc as i32,
                ns as i32,
                flow.u_inf,
                flow.rho,
                flow.core_eps,
                flow.wake_len,
                flow.image_mode,
                flow.z_img,
                flow.x_ref,
                flow.z_ref,
                seed,
            )
            .map_err(|e| e.to_string())?;

        // Exact ABI mapping from `HwVlmGradSteadyForcesF64Grad`:
        // `d_panel_shape` = dJ/d(uInf), `d_nc` = dJ/d(rho)!
        let grads = FoilWingGrads {
            d_y_stat: g.d_y_stat.to_vec(),
            d_chord: g.d_chord.to_vec(),
            d_twist: g.d_twist.to_vec(),
            d_camber: g.d_camber.to_vec(),
            d_sweep: g.d_sweep.to_vec(),
            d_dihedral: g.d_dihedral.to_vec(),
            d_u_inf: g.d_panel_shape,
            d_rho: g.d_nc,
        };
        Ok((self.wing_metrics(out, flow), grads))
    }

    /// Optimizes spanwise `twist` distribution via `@grad` L-BFGS-B to minimize induced drag `dragI`
    /// at `cfg.target_lift_n` (driving lift toward elliptic loading).
    pub fn optimize_wing_twist(
        &self,
        base_wing: &FoilWingSpec,
        flow: &FoilFlowConfig,
        cfg: &FoilOptConfig,
    ) -> Result<(FoilWingSpec, FoilOptReport), String> {
        let ns = base_wing.validate()?;
        let n_st = ns + 1;
        let nb = base_wing.nc * ns;
        let l0 = cfg.target_lift_n;
        if l0.abs() < 1.0e-6 {
            return Err("target_lift_n must be non-zero".to_string());
        }

        let rt = self.runtime();
        let y_buf = rt
            .buffer_from_slice(&base_wing.y_stat)
            .map_err(|e| e.to_string())?;
        let c_buf = rt
            .buffer_from_slice(&base_wing.chord)
            .map_err(|e| e.to_string())?;
        let m_buf = rt
            .buffer_from_slice(&base_wing.camber)
            .map_err(|e| e.to_string())?;
        let s_buf = rt
            .buffer_from_slice(&base_wing.sweep)
            .map_err(|e| e.to_string())?;
        let d_buf = rt
            .buffer_from_slice(&base_wing.dihedral)
            .map_err(|e| e.to_string())?;
        let shape_buf = rt.alloc_zeroed::<i32>(nb).map_err(|e| e.to_string())?;

        let init_metrics = self.eval_wing(base_wing, flow)?;

        let eval_obj_and_grad = |tw: &[f64]| -> Result<(f64, Vec<f64>), String> {
            let t_buf = rt.buffer_from_slice(tw).map_err(|e| e.to_string())?;
            let (out, tape) = self
                .kernels
                .hw_vlm_grad_steady_forces_f64_fwd(
                    &y_buf,
                    &c_buf,
                    &t_buf,
                    &m_buf,
                    &s_buf,
                    &d_buf,
                    &shape_buf,
                    base_wing.nc as i32,
                    ns as i32,
                    flow.u_inf,
                    flow.rho,
                    flow.core_eps,
                    flow.wake_len,
                    flow.image_mode,
                    flow.z_img,
                    flow.x_ref,
                    flow.z_ref,
                )
                .map_err(|e| e.to_string())?;

            let rel_err = (out.lift - l0) / l0;
            let w_l = cfg.lift_penalty_weight.max(1.0);
            let mut obj = out.dragI + 0.5 * w_l * rel_err * rel_err;

            let seed = vg::HwVlmGradMetrics {
                lift: w_l * rel_err / l0,
                dragI: 1.0,
                mRoot: 0.0,
                pitchM: 0.0,
                sRef: 0.0,
            };
            let grad_struct = self
                .kernels
                .hw_vlm_grad_steady_forces_f64_bwd(&tape, seed)
                .map_err(|e| e.to_string())?;
            let mut g_tw = grad_struct.d_twist.to_vec();

            let sw = cfg.smoothness_weight.max(0.0);
            for i in 1..(n_st - 1) {
                let d2 = tw[i + 1] - 2.0 * tw[i] + tw[i - 1];
                obj += 0.5 * sw * d2 * d2;
                g_tw[i - 1] += sw * d2;
                g_tw[i] -= 2.0 * sw * d2;
                g_tw[i + 1] += sw * d2;
            }
            Ok((obj, g_tw))
        };

        if !cfg.min_twist_deg.is_finite()
            || !cfg.max_twist_deg.is_finite()
            || cfg.min_twist_deg > cfg.max_twist_deg
        {
            return Err(format!(
                "invalid twist bounds [{}, {}] deg (require finite min <= max)",
                cfg.min_twist_deg, cfg.max_twist_deg
            ));
        }
        if !flow.u_inf.is_finite() || flow.u_inf <= 0.0 || !flow.rho.is_finite() || flow.rho <= 0.0 {
            return Err(format!(
                "invalid flow config (u_inf={}, rho={})",
                flow.u_inf, flow.rho
            ));
        }
        if !flow.alpha_deg.is_finite()
            || !flow.beta_deg.is_finite()
            || flow.alpha_deg.abs() > 1e-12
            || flow.beta_deg.abs() > 1e-12
        {
            return Err(format!(
                "optimize_wing_twist requires alpha_deg=0, beta_deg=0 (got alpha_deg={}, beta_deg={})",
                flow.alpha_deg, flow.beta_deg
            ));
        }
        // Start from a sensible initial incidence if base twist is zero everywhere
        let mut tw0 = base_wing.twist.clone();
        if tw0.iter().all(|v| v.abs() < 1.0e-6) {
            let span = (base_wing.y_stat[n_st - 1] - base_wing.y_stat[0]).abs();
            let s_est = span * base_wing.chord.iter().sum::<f64>() / (n_st as f64);
            let q = 0.5 * flow.rho * flow.u_inf * flow.u_inf;
            let cl_req = l0 / (q * s_est).max(1.0e-6);
            let alpha_guess = (cl_req / 4.8).clamp(
                cfg.min_twist_deg.to_radians(),
                cfg.max_twist_deg.to_radians(),
            );
            tw0.fill(alpha_guess);
        }

        let fd_check = if cfg.check_fd {
            let (_f0, g_ana) = eval_obj_and_grad(&tw0)?;
            Some(verify_central_fd(&tw0, &g_ana, 1.0e-5, |p| {
                eval_obj_and_grad(p).map(|(v, _)| v)
            })?)
        } else {
            None
        };

        let bounds = vec![
            (
                cfg.min_twist_deg.to_radians(),
                cfg.max_twist_deg.to_radians()
            );
            n_st
        ];
        let lbfgs = lbfgs_b_minimize(&tw0, &bounds, &cfg.lbfgs, eval_obj_and_grad)?;

        let mut opt_wing = base_wing.clone();
        opt_wing.name = format!("{}_opt", base_wing.name);
        opt_wing.twist = lbfgs.x.clone();
        let final_metrics = self.eval_wing(&opt_wing, flow)?;

        let span = (opt_wing.y_stat[n_st - 1] - opt_wing.y_stat[0]).abs();
        let q_dyn = 0.5 * flow.rho * flow.u_inf * flow.u_inf;
        let span_eff = (final_metrics.lift_n * final_metrics.lift_n)
            / (PI * q_dyn * span * span * final_metrics.drag_i_n.max(1.0e-12));

        Ok((
            opt_wing,
            FoilOptReport {
                backend: rt.backend().to_string(),
                target_lift_n: l0,
                initial_lift_n: init_metrics.lift_n,
                final_lift_n: final_metrics.lift_n,
                initial_drag_i_n: init_metrics.drag_i_n,
                final_drag_i_n: final_metrics.drag_i_n,
                span_efficiency_e: span_eff,
                twist_deg: lbfgs.x.iter().map(|r| r.to_degrees()).collect(),
                lbfgs,
                fd_check,
            },
        ))
    }

    /// Evaluates coupled multi-surface hydrofoil forces, viscous drag, cavitation penalty, and `dMy/dalpha`.
    pub fn eval_multifoil(
        &self,
        sys: &FoilSystemSpec,
        flow: &FoilFlowConfig,
    ) -> Result<FoilMultiMetrics, String> {
        if !flow.u_inf.is_finite() || flow.u_inf <= 0.0 {
            return Err(format!(
                "invalid flow.u_inf={} (must be finite and > 0)",
                flow.u_inf
            ));
        }
        if !flow.rho.is_finite() || flow.rho <= 0.0 {
            return Err(format!(
                "invalid flow.rho={} (must be finite and > 0)",
                flow.rho
            ));
        }
        if !flow.alpha_deg.is_finite() || !flow.beta_deg.is_finite() {
            return Err(format!(
                "invalid inflow angles (alpha_deg={}, beta_deg={})",
                flow.alpha_deg, flow.beta_deg
            ));
        }
        let p = pack_multifoil_surfaces(sys)?;
        let rt = self.runtime();
        let x_c4 = rt.buffer_from_slice(&p.x_c4).map_err(|e| e.to_string())?;
        let y_c4 = rt.buffer_from_slice(&p.y_c4).map_err(|e| e.to_string())?;
        let z_c4 = rt.buffer_from_slice(&p.z_c4).map_err(|e| e.to_string())?;
        let chord = rt.buffer_from_slice(&p.chord).map_err(|e| e.to_string())?;
        let twist = rt.buffer_from_slice(&p.twist).map_err(|e| e.to_string())?;
        let camber = rt.buffer_from_slice(&p.camber).map_err(|e| e.to_string())?;
        let roll = rt.buffer_from_slice(&p.roll).map_err(|e| e.to_string())?;
        let thick = rt.buffer_from_slice(&p.thick).map_err(|e| e.to_string())?;

        let panel_st0 = rt.buffer_from_slice(&p.panel_st0).map_err(|e| e.to_string())?;
        let panel_strip = rt
            .buffer_from_slice(&p.panel_strip)
            .map_err(|e| e.to_string())?;
        let panel_surf = rt
            .buffer_from_slice(&p.panel_surf)
            .map_err(|e| e.to_string())?;
        let panel_up = rt.buffer_from_slice(&p.panel_up).map_err(|e| e.to_string())?;
        let panel_is_te = rt
            .buffer_from_slice(&p.panel_is_te)
            .map_err(|e| e.to_string())?;
        let panel_e0 = rt.buffer_from_slice(&p.panel_e0).map_err(|e| e.to_string())?;
        let panel_e1 = rt.buffer_from_slice(&p.panel_e1).map_err(|e| e.to_string())?;
        let panel_e3 = rt.buffer_from_slice(&p.panel_e3).map_err(|e| e.to_string())?;
        let panel_s0 = rt.buffer_from_slice(&p.panel_s0).map_err(|e| e.to_string())?;
        let panel_s1 = rt.buffer_from_slice(&p.panel_s1).map_err(|e| e.to_string())?;
        let edge_panel = rt
            .buffer_from_slice(&p.edge_panel)
            .map_err(|e| e.to_string())?;
        let edge_kind = rt
            .buffer_from_slice(&p.edge_kind)
            .map_err(|e| e.to_string())?;
        let te_panel_idx = rt
            .buffer_from_slice(&p.te_panel_idx)
            .map_err(|e| e.to_string())?;
        let strip_st0 = rt
            .buffer_from_slice(&p.strip_st0)
            .map_err(|e| e.to_string())?;

        let out = self
            .kernels
            .hw_vlm_grad_multifoil_f64(
                &x_c4,
                &y_c4,
                &z_c4,
                &chord,
                &twist,
                &camber,
                &roll,
                &thick,
                &panel_st0,
                &panel_strip,
                &panel_surf,
                &panel_up,
                &panel_is_te,
                &panel_e0,
                &panel_e1,
                &panel_e3,
                &panel_s0,
                &panel_s1,
                &edge_panel,
                &edge_kind,
                &te_panel_idx,
                &strip_st0,
                flow.u_inf,
                flow.alpha_deg.to_radians(),
                flow.beta_deg.to_radians(),
                flow.rho,
                flow.nu_cst,
                flow.g_acc,
                flow.sigma_surf,
                flow.core_eps,
                flow.wake_len,
                flow.image_mode,
                flow.z_img,
                flow.x_ref,
                flow.z_ref,
            )
            .map_err(|e| e.to_string())?;

        let drag_tot = out.dragI + out.dragV;
        Ok(FoilMultiMetrics {
            backend: rt.backend().to_string(),
            alpha_deg: flow.alpha_deg,
            lift_n: out.lift,
            drag_i_n: out.dragI,
            drag_v_n: out.dragV,
            drag_total_n: drag_tot,
            l_over_d: if drag_tot.abs() > 1.0e-12 {
                out.lift / drag_tot
            } else {
                0.0
            },
            side_f_n: out.sideF,
            pitch_m_nm: out.pitchM,
            d_my_d_alpha_nm_rad: out.dMyDAlpha,
            m_root_nm: out.mRoot,
            cav_pen_m2: out.cavPen,
            s_ref_m2: out.sRef,
        })
    }

    /// Evaluates coupled multi-surface hydrofoil forces together with exact `@grad` VJP gradients
    /// wrt all 8 `[NST]` station geometry arrays `(x_c4, y_c4, z_c4, chord, twist, camber, roll, thick)`.
    pub fn eval_multifoil_vjp(
        &self,
        sys: &FoilSystemSpec,
        flow: &FoilFlowConfig,
        seed: vg::HwVlmMultiMetrics,
    ) -> Result<(FoilMultiMetrics, FoilMultiGrads), String> {
        if !flow.u_inf.is_finite() || flow.u_inf <= 0.0 {
            return Err(format!(
                "invalid flow.u_inf={} (must be finite and > 0)",
                flow.u_inf
            ));
        }
        if !flow.rho.is_finite() || flow.rho <= 0.0 {
            return Err(format!(
                "invalid flow.rho={} (must be finite and > 0)",
                flow.rho
            ));
        }
        if !flow.alpha_deg.is_finite() || !flow.beta_deg.is_finite() {
            return Err(format!(
                "invalid inflow angles (alpha_deg={}, beta_deg={})",
                flow.alpha_deg, flow.beta_deg
            ));
        }
        let p = pack_multifoil_surfaces(sys)?;
        let rt = self.runtime();
        let x_c4 = rt.buffer_from_slice(&p.x_c4).map_err(|e| e.to_string())?;
        let y_c4 = rt.buffer_from_slice(&p.y_c4).map_err(|e| e.to_string())?;
        let z_c4 = rt.buffer_from_slice(&p.z_c4).map_err(|e| e.to_string())?;
        let chord = rt.buffer_from_slice(&p.chord).map_err(|e| e.to_string())?;
        let twist = rt.buffer_from_slice(&p.twist).map_err(|e| e.to_string())?;
        let camber = rt.buffer_from_slice(&p.camber).map_err(|e| e.to_string())?;
        let roll = rt.buffer_from_slice(&p.roll).map_err(|e| e.to_string())?;
        let thick = rt.buffer_from_slice(&p.thick).map_err(|e| e.to_string())?;

        let panel_st0 = rt.buffer_from_slice(&p.panel_st0).map_err(|e| e.to_string())?;
        let panel_strip = rt
            .buffer_from_slice(&p.panel_strip)
            .map_err(|e| e.to_string())?;
        let panel_surf = rt
            .buffer_from_slice(&p.panel_surf)
            .map_err(|e| e.to_string())?;
        let panel_up = rt.buffer_from_slice(&p.panel_up).map_err(|e| e.to_string())?;
        let panel_is_te = rt
            .buffer_from_slice(&p.panel_is_te)
            .map_err(|e| e.to_string())?;
        let panel_e0 = rt.buffer_from_slice(&p.panel_e0).map_err(|e| e.to_string())?;
        let panel_e1 = rt.buffer_from_slice(&p.panel_e1).map_err(|e| e.to_string())?;
        let panel_e3 = rt.buffer_from_slice(&p.panel_e3).map_err(|e| e.to_string())?;
        let panel_s0 = rt.buffer_from_slice(&p.panel_s0).map_err(|e| e.to_string())?;
        let panel_s1 = rt.buffer_from_slice(&p.panel_s1).map_err(|e| e.to_string())?;
        let edge_panel = rt
            .buffer_from_slice(&p.edge_panel)
            .map_err(|e| e.to_string())?;
        let edge_kind = rt
            .buffer_from_slice(&p.edge_kind)
            .map_err(|e| e.to_string())?;
        let te_panel_idx = rt
            .buffer_from_slice(&p.te_panel_idx)
            .map_err(|e| e.to_string())?;
        let strip_st0 = rt
            .buffer_from_slice(&p.strip_st0)
            .map_err(|e| e.to_string())?;

        let (out, g) = self
            .kernels
            .hw_vlm_grad_multifoil_f64_vjp(
                &x_c4,
                &y_c4,
                &z_c4,
                &chord,
                &twist,
                &camber,
                &roll,
                &thick,
                &panel_st0,
                &panel_strip,
                &panel_surf,
                &panel_up,
                &panel_is_te,
                &panel_e0,
                &panel_e1,
                &panel_e3,
                &panel_s0,
                &panel_s1,
                &edge_panel,
                &edge_kind,
                &te_panel_idx,
                &strip_st0,
                flow.u_inf,
                flow.alpha_deg.to_radians(),
                flow.beta_deg.to_radians(),
                flow.rho,
                flow.nu_cst,
                flow.g_acc,
                flow.sigma_surf,
                flow.core_eps,
                flow.wake_len,
                flow.image_mode,
                flow.z_img,
                flow.x_ref,
                flow.z_ref,
                seed,
            )
            .map_err(|e| e.to_string())?;

        let drag_tot = out.dragI + out.dragV;
        let metrics = FoilMultiMetrics {
            backend: rt.backend().to_string(),
            alpha_deg: flow.alpha_deg,
            lift_n: out.lift,
            drag_i_n: out.dragI,
            drag_v_n: out.dragV,
            drag_total_n: drag_tot,
            l_over_d: if drag_tot.abs() > 1.0e-12 {
                out.lift / drag_tot
            } else {
                0.0
            },
            side_f_n: out.sideF,
            pitch_m_nm: out.pitchM,
            d_my_d_alpha_nm_rad: out.dMyDAlpha,
            m_root_nm: out.mRoot,
            cav_pen_m2: out.cavPen,
            s_ref_m2: out.sRef,
        };
        let grads = FoilMultiGrads {
            d_x_c4: g.d_x_c4.to_vec(),
            d_y_c4: g.d_y_c4.to_vec(),
            d_z_c4: g.d_z_c4.to_vec(),
            d_chord: g.d_chord.to_vec(),
            d_twist: g.d_twist.to_vec(),
            d_camber: g.d_camber.to_vec(),
            d_roll: g.d_roll.to_vec(),
            d_thick: g.d_thick.to_vec(),
        };
        Ok((metrics, grads))
    }

    /// Sweeps angle of attack `alpha_deg` across `[alpha_min..alpha_max]` for a multi-surface hydrofoil system.
    pub fn sweep_multifoil_polar(
        &self,
        sys: &FoilSystemSpec,
        base_flow: &FoilFlowConfig,
        alpha_min_deg: f64,
        alpha_max_deg: f64,
        n_alphas: usize,
    ) -> Result<TableArtifact, String> {
        let n = n_alphas.max(2);
        let mut flow = base_flow.clone();
        let mut rows = Vec::with_capacity(n);
        let mut max_ld = f64::NEG_INFINITY;
        let mut best_alpha = alpha_min_deg;

        for i in 0..n {
            let a = alpha_min_deg
                + (alpha_max_deg - alpha_min_deg) * (i as f64) / ((n - 1) as f64);
            flow.alpha_deg = a;
            let m = self.eval_multifoil(sys, &flow)?;
            if m.l_over_d > max_ld {
                max_ld = m.l_over_d;
                best_alpha = a;
            }
            rows.push(vec![
                a,
                m.lift_n,
                m.drag_i_n,
                m.drag_v_n,
                m.drag_total_n,
                m.l_over_d,
                m.pitch_m_nm,
                m.d_my_d_alpha_nm_rad,
                m.cav_pen_m2,
            ]);
        }

        let mut summary = BTreeMap::new();
        summary.insert("max_l_over_d".to_string(), max_ld);
        summary.insert("best_alpha_deg".to_string(), best_alpha);

        Ok(TableArtifact {
            title: format!("{} Hydrofoil Polar", sys.name),
            columns: vec![
                "alpha_deg".to_string(),
                "lift_n".to_string(),
                "drag_i_n".to_string(),
                "drag_v_n".to_string(),
                "drag_total_n".to_string(),
                "l_over_d".to_string(),
                "pitch_m_nm".to_string(),
                "d_my_d_alpha_nm_rad".to_string(),
                "cav_pen_m2".to_string(),
            ],
            units: vec![
                "deg".to_string(),
                "N".to_string(),
                "N".to_string(),
                "N".to_string(),
                "N".to_string(),
                "-".to_string(),
                "N*m".to_string(),
                "N*m/rad".to_string(),
                "m^2".to_string(),
            ],
            rows,
            summary,
        })
    }
}
