//! Closed watertight triangle-mesh hydrostatics (`MeshTri[F64]` + `SE(3)` `RigidPose`),
//! 1-DOF / 2-DOF equilibrium, free-trim `GZ` stability, `@grad` mesh optimization,
//! and variational bicubic B-spline hull CAD (`lam_hydro/hydrostatics.lay`, `lam_cad/hull_cad.lay`).

use std::collections::BTreeMap;

use lam_artifacts::{
    HullStation, MeshArtifact, SdfBrickArtifact, SdfBrickMeta, SdfCoarseMeta, StationsSpec,
    TableArtifact, VbsHullSpec,
};
use lam_opt::{FdCheckReport, LbfgsConfig, LbfgsResult, lbfgs_b_minimize, verify_central_fd};
use lam_rt::{Buffer, Runtime};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub use lam_gen_hull_cad as hull_cad_gen;
pub use lam_gen_hydrostatics as hydrostatics_gen;

pub const HYDRO_GUIDE_MD: &str = r#"# Watertight Mesh Hydrostatics, SE(3) Equilibrium, GZ & `@grad` Optimization (`lamx hydro`)

Integrates closed outward-oriented triangle meshes (`MeshTri[F64]`) under canonical `SE(3)` poses
(`p_world = cg + R(quat) * (p_body - pivot)`, still water at `z = 0`) in `f64` (`df64` on Apple Metal
GPU, IEEE `double` on C99 CPU) to compute exact displaced volume, centre of buoyancy, wetted surface
area, waterplane area & flotation centre, `BM_T` & `BM_L`, coupled 2-DOF heave/pitch equilibrium,
free-trim `GZ` curves, and `@grad` L-BFGS-B shape optimization.

## Commands

```bash
# Generate a reference watertight Wigley or box-barge .stl mesh
lamx hydro preset wigley -o wigley.stl

# Fixed-pose volume, CB, S_wet, A_wp, BM_T, BM_L, and @grad d(Volume)/d(-cg.z)
lamx hydro eval wigley.stl --cg-z 0.0 --heel-deg 0.0 --json

# Coupled 2-DOF heave + pitch equilibrium (validates target_vol < enclosed_vol)
lamx hydro eq wigley.stl --disp 0.22 --lcg 0.0 --kg -0.05 --json

# Free-trim GZ righting-arm curve & stability summary
lamx hydro gz wigley.stl --disp 0.22 --lcg 0.0 --kg -0.05 -o wigley_gz.table.json

# @grad L-BFGS-B longitudinal beam-scale optimization (maximizes BM_L at exact conserved volume!)
lamx hydro opt wigley.stl --check-fd -o wigley_opt.stl
```
"#;

pub const HULL_GUIDE_MD: &str = r#"# Variational Bicubic B-Spline Hull CAD (`lamx hull`)

Fits intrinsically fair bicubic B-spline hulls (`lam_cad/hull_cad.lay`) with optional triple-knot
hard/fading chines and round-bilge keel tangency, exports watertight audited `.stl` meshes,
and bakes zero-facetization format-v2 `SDFBrick`s directly from the spline.

## Commands

```bash
# List built-in parametric hull presets (wedge, wigley, warped-planing)
lamx hull presets

# Solve a variational B-spline hull, export watertight STL + direct Newton SDFBrick
lamx hull solve --preset wigley --stl wigley.stl --sdf wigley.sdf
```
"#;

// ============================================================================
// 1. Watertight Mesh SE(3) Hydrostatics, Equilibrium, GZ Curves & `@grad` Opt
// ============================================================================

/// Canonical `SE(3)` rigid-body pose (`p_world = cg + R(quat) * (p_body - pivot)`, still water `z = 0`).
#[derive(Clone, Copy, Debug, Serialize, Deserialize, JsonSchema)]
pub struct RigidPose {
    pub cg: [f64; 3],
    pub pivot: [f64; 3],
    /// Unit quaternion `[w, x, y, z]`.
    pub quat: [f64; 4],
}

impl Default for RigidPose {
    fn default() -> Self {
        Self::identity()
    }
}

impl RigidPose {
    pub fn identity() -> Self {
        Self {
            cg: [0.0, 0.0, 0.0],
            pivot: [0.0, 0.0, 0.0],
            quat: [1.0, 0.0, 0.0, 0.0],
        }
    }

    /// Right-hand heel `heel_deg` about `+x`, then right-hand pitch `pitch_deg` about world `+y` (+ = bow down).
    pub fn from_heel_pitch(cg: [f64; 3], pivot: [f64; 3], heel_deg: f64, pitch_deg: f64) -> Self {
        let hr = 0.5 * heel_deg.to_radians();
        let pr = 0.5 * pitch_deg.to_radians();
        let qx = [hr.cos(), hr.sin(), 0.0, 0.0];
        let qy = [pr.cos(), 0.0, pr.sin(), 0.0];
        // q = qy * qx
        let quat = [
            qy[0] * qx[0] - qy[1] * qx[1] - qy[2] * qx[2] - qy[3] * qx[3],
            qy[0] * qx[1] + qy[1] * qx[0] + qy[2] * qx[3] - qy[3] * qx[2],
            qy[0] * qx[2] - qy[1] * qx[3] + qy[2] * qx[0] + qy[3] * qx[1],
            qy[0] * qx[3] + qy[1] * qx[2] - qy[2] * qx[1] + qy[3] * qx[0],
        ];
        Self { cg, pivot, quat }
    }

    fn to_gen(self) -> hydrostatics_gen::RigidPose_lay_F64 {
        hydrostatics_gen::RigidPose_lay_F64 {
            cg: hydrostatics_gen::Vec3_F64 {
                x: self.cg[0],
                y: self.cg[1],
                z: self.cg[2],
            },
            pivot: hydrostatics_gen::Vec3_F64 {
                x: self.pivot[0],
                y: self.pivot[1],
                z: self.pivot[2],
            },
            quat: hydrostatics_gen::Quat2x2_F64 {
                wx: hydrostatics_gen::Complex_F64 {
                    re: self.quat[0],
                    im: self.quat[1],
                },
                yz: hydrostatics_gen::Complex_F64 {
                    re: self.quat[2],
                    im: self.quat[3],
                },
            },
        }
    }

    fn from_gen(p: hydrostatics_gen::RigidPose_lay_F64) -> Self {
        Self {
            cg: [p.cg.x, p.cg.y, p.cg.z],
            pivot: [p.pivot.x, p.pivot.y, p.pivot.z],
            quat: [p.quat.wx.re, p.quat.wx.im, p.quat.yz.re, p.quat.yz.im],
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct HydroEvalResult {
    pub backend: String,
    pub volume: f64,
    pub cb: [f64; 3],
    pub wetted_area: f64,
    pub waterplane_area: f64,
    pub cf: [f64; 2],
    pub bm_t: f64,
    pub bm_l: f64,
    pub enclosed_volume: f64,
    pub waterplane_area_grad_z: Option<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct EquilibriumConfig {
    #[serde(default)]
    pub heel_deg: f64,
    pub lcg: f64,
    #[serde(default)]
    pub tcg: f64,
    pub kg: f64,
    pub target_vol: f64,
    #[serde(default)]
    pub ext_pitch_moment_vol: f64,
    #[serde(default)]
    pub cg_z0: Option<f64>,
    #[serde(default)]
    pub pitch_deg0: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct EquilibriumResult {
    pub backend: String,
    pub pose: RigidPose,
    pub dz: f64,
    pub trim_rad: f64,
    pub trim_deg: f64,
    pub gz: f64,
    pub wetted_area: f64,
    pub bm_t: f64,
    pub bm_l: f64,
    pub enclosed_volume_capacity: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct GzSweepConfig {
    pub lcg: f64,
    #[serde(default)]
    pub tcg: f64,
    pub kg: f64,
    pub target_vol: f64,
    #[serde(default)]
    pub heel_min_deg: f64,
    #[serde(default = "default_heel_max")]
    pub heel_max_deg: f64,
    #[serde(default = "default_heel_steps")]
    pub n_heels: usize,
}

fn default_heel_max() -> f64 {
    60.0
}
fn default_heel_steps() -> usize {
    25
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct GzSummary {
    pub backend: String,
    pub trim0_deg: f64,
    pub max_gz_m: f64,
    pub phi_max_gz_deg: f64,
    pub avs_deg: f64,
    pub dynamic_area_m_rad: f64,
    pub gm_t0_m: f64,
    pub n_heels: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct HydroOptConfig {
    #[serde(default)]
    pub cg_z: f64,
    #[serde(default = "default_n_bands")]
    pub n_bands: usize,
    #[serde(default = "default_min_scale")]
    pub min_beam_scale: f64,
    #[serde(default = "default_max_scale")]
    pub max_beam_scale: f64,
    #[serde(default = "default_smooth_w")]
    pub smoothness_weight: f64,
    #[serde(default)]
    pub check_fd: bool,
    #[serde(default)]
    pub lbfgs: LbfgsConfig,
}

fn default_n_bands() -> usize {
    9
}
fn default_min_scale() -> f64 {
    0.70
}
fn default_max_scale() -> f64 {
    1.30
}
fn default_smooth_w() -> f64 {
    0.05
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct HydroOptReport {
    pub backend: String,
    pub conserved_volume: f64,
    pub final_volume: f64,
    pub initial_bm_l: f64,
    pub optimized_bm_l: f64,
    pub bm_l_gain_pct: f64,
    pub beam_scales: Vec<f64>,
    pub lbfgs: LbfgsResult,
    pub fd_check: Option<FdCheckReport>,
}

pub struct HydrostaticsSolver {
    kernels: hydrostatics_gen::HydrostaticsKernels,
}

impl HydrostaticsSolver {
    pub fn new(rt: &Runtime) -> Result<Self, String> {
        let kernels = hydrostatics_gen::HydrostaticsKernels::new(rt).map_err(|e| e.to_string())?;
        Ok(Self { kernels })
    }

    pub fn runtime(&self) -> &Runtime {
        self.kernels.runtime()
    }

    fn pack_tris_f64(
        &self,
        tris: &[[f64; 9]],
    ) -> Result<Buffer<hydrostatics_gen::MeshTri_lay_F64>, String> {
        if tris.is_empty() {
            return Err("MeshTri buffer must contain at least 1 triangle".to_string());
        }
        let elems: Vec<hydrostatics_gen::MeshTri_lay_F64> = tris
            .iter()
            .map(|t| hydrostatics_gen::MeshTri_lay_F64 {
                a: hydrostatics_gen::Vec3_F64 { x: t[0], y: t[1], z: t[2] },
                b: hydrostatics_gen::Vec3_F64 { x: t[3], y: t[4], z: t[5] },
                c: hydrostatics_gen::Vec3_F64 { x: t[6], y: t[7], z: t[8] },
            })
            .collect();
        self.runtime()
            .buffer_from_slice(&elems)
            .map_err(|e| e.to_string())
    }

    fn pack_mesh(&self, mesh: &MeshArtifact) -> Result<Buffer<hydrostatics_gen::MeshTri_lay_F64>, String> {
        if mesh.tris.is_empty() {
            return Err(format!("mesh `{}` contains no triangles", mesh.name));
        }
        let elems: Vec<hydrostatics_gen::MeshTri_lay_F64> = mesh
            .tris
            .iter()
            .map(|t| hydrostatics_gen::MeshTri_lay_F64 {
                a: hydrostatics_gen::Vec3_F64 { x: t[0] as f64, y: t[1] as f64, z: t[2] as f64 },
                b: hydrostatics_gen::Vec3_F64 { x: t[3] as f64, y: t[4] as f64, z: t[5] as f64 },
                c: hydrostatics_gen::Vec3_F64 { x: t[6] as f64, y: t[7] as f64, z: t[8] as f64 },
            })
            .collect();
        self.runtime()
            .buffer_from_slice(&elems)
            .map_err(|e| e.to_string())
    }

    pub fn eval_tris_f64(
        &self,
        tris: &[[f64; 9]],
        pose: &RigidPose,
        with_grad_z: bool,
    ) -> Result<HydroEvalResult, String> {
        let buf = self.pack_tris_f64(tris)?;
        self.eval_buf(&buf, pose, with_grad_z)
    }

    pub fn eval(
        &self,
        mesh: &MeshArtifact,
        pose: &RigidPose,
        with_grad_z: bool,
    ) -> Result<HydroEvalResult, String> {
        let buf = self.pack_mesh(mesh)?;
        self.eval_buf(&buf, pose, with_grad_z)
    }

    fn eval_buf(
        &self,
        buf: &Buffer<hydrostatics_gen::MeshTri_lay_F64>,
        pose: &RigidPose,
        with_grad_z: bool,
    ) -> Result<HydroEvalResult, String> {
        let gpose = pose.to_gen();
        if with_grad_z {
            let mut seed = hydrostatics_gen::MeshHydroResult::default();
            seed.vol = 1.0;
            let (res, grad) = self
                .kernels
                .hydro_mesh_eval_vjp(buf, gpose, seed)
                .map_err(|e| e.to_string())?;
            Ok(HydroEvalResult {
                backend: self.runtime().backend().to_string(),
                volume: res.vol,
                cb: [res.cb.x, res.cb.y, res.cb.z],
                wetted_area: res.swet,
                waterplane_area: res.awp,
                cf: [res.cf.re, res.cf.im],
                bm_t: res.bmT,
                bm_l: res.bmL,
                enclosed_volume: res.volTotal,
                // Lifting cg.z decreases submerged volume: -dV/d(cg.z) == A_wp
                waterplane_area_grad_z: Some(-grad.d_pose.cg.z),
            })
        } else {
            let res = self
                .kernels
                .hydro_mesh_eval(buf, gpose)
                .map_err(|e| e.to_string())?;
            Ok(HydroEvalResult {
                backend: self.runtime().backend().to_string(),
                volume: res.vol,
                cb: [res.cb.x, res.cb.y, res.cb.z],
                wetted_area: res.swet,
                waterplane_area: res.awp,
                cf: [res.cf.re, res.cf.im],
                bm_t: res.bmT,
                bm_l: res.bmL,
                enclosed_volume: res.volTotal,
                waterplane_area_grad_z: None,
            })
        }
    }

    pub fn enclosed_volume(&self, mesh: &MeshArtifact) -> Result<f64, String> {
        let res = self.eval(mesh, &RigidPose::identity(), false)?;
        Ok(res.enclosed_volume)
    }

    pub fn solve_equilibrium_1dof(
        &self,
        mesh: &MeshArtifact,
        pose0: &RigidPose,
        target_vol: f64,
    ) -> Result<RigidPose, String> {
        let buf = self.pack_mesh(mesh)?;
        let cap = self
            .kernels
            .hydro_mesh_eval(&buf, pose0.to_gen())
            .map_err(|e| e.to_string())?
            .volTotal;
        if cap <= 0.0 {
            return Err(format!(
                "mesh `{}` has non-positive signed enclosed volume {:.6} (inverted or open mesh)",
                mesh.name, cap
            ));
        }
        if target_vol <= 0.0 || target_vol >= 0.995 * cap {
            return Err(format!(
                "unreachable target displacement volume {:.6} (must lie in (0, {:.6}))",
                target_vol,
                0.995 * cap
            ));
        }
        let out = self
            .kernels
            .hydro_mesh_eq_1dof(&buf, pose0.to_gen(), target_vol)
            .map_err(|e| e.to_string())?;
        Ok(RigidPose::from_gen(out))
    }

    pub fn solve_equilibrium_2dof_tris_f64(
        &self,
        tris: &[[f64; 9]],
        cfg: &EquilibriumConfig,
    ) -> Result<EquilibriumResult, String> {
        let buf = self.pack_tris_f64(tris)?;
        self.solve_eq_2dof_buf(&buf, "tris_f64", cfg)
    }

    pub fn solve_equilibrium_2dof(
        &self,
        mesh: &MeshArtifact,
        cfg: &EquilibriumConfig,
    ) -> Result<EquilibriumResult, String> {
        let buf = self.pack_mesh(mesh)?;
        self.solve_eq_2dof_buf(&buf, &mesh.name, cfg)
    }

    fn solve_eq_2dof_buf(
        &self,
        buf: &Buffer<hydrostatics_gen::MeshTri_lay_F64>,
        label: &str,
        cfg: &EquilibriumConfig,
    ) -> Result<EquilibriumResult, String> {
        if cfg.target_vol <= 0.0 {
            return Err(format!(
                "target_vol must be strictly positive (got {})",
                cfg.target_vol
            ));
        }
        let cg_z0 = cfg.cg_z0.unwrap_or(cfg.kg);
        let pose0 = RigidPose::from_heel_pitch(
            [cfg.lcg, cfg.tcg, cg_z0],
            [cfg.lcg, cfg.tcg, cfg.kg],
            cfg.heel_deg,
            cfg.pitch_deg0,
        );
        let cap = self
            .kernels
            .hydro_mesh_eval(buf, pose0.to_gen())
            .map_err(|e| e.to_string())?
            .volTotal;
        if cap <= 0.0 {
            return Err(format!(
                "mesh `{label}` has non-positive signed enclosed volume {cap:.6} (inverted or open mesh)"
            ));
        }
        if cfg.target_vol >= 0.995 * cap {
            return Err(format!(
                "unreachable target displacement volume {:.6} >= 99.5% of total enclosed hull volume {:.6}",
                cfg.target_vol, cap
            ));
        }
        let out = self
            .kernels
            .hydro_mesh_eq_2dof(buf, pose0.to_gen(), cfg.target_vol, cfg.ext_pitch_moment_vol)
            .map_err(|e| e.to_string())?;
        let pose_eq = RigidPose::from_gen(out.pose);
        // Extract pitch increment about world +y from q_rel = q_eq * conj(q0)
        let q0 = pose0.quat;
        let qe = pose_eq.quat;
        let q_rel_w = qe[0] * q0[0] + qe[1] * q0[1] + qe[2] * q0[2] + qe[3] * q0[3];
        let q_rel_y = -qe[0] * q0[2] + qe[1] * q0[3] + qe[2] * q0[0] - qe[3] * q0[1];
        let trim_rad = cfg.pitch_deg0.to_radians() + 2.0 * q_rel_y.atan2(q_rel_w);
        Ok(EquilibriumResult {
            backend: self.runtime().backend().to_string(),
            pose: pose_eq,
            dz: pose_eq.cg[2] - cg_z0,
            trim_rad,
            trim_deg: trim_rad.to_degrees(),
            gz: out.gz,
            wetted_area: out.swet,
            bm_t: out.bmT,
            bm_l: out.bmL,
            enclosed_volume_capacity: cap,
        })
    }

    pub fn sweep_gz_curve(
        &self,
        mesh: &MeshArtifact,
        cfg: &GzSweepConfig,
    ) -> Result<(GzSummary, TableArtifact), String> {
        let buf = self.pack_mesh(mesh)?;
        let base_pose = RigidPose {
            cg: [cfg.lcg, cfg.tcg, cfg.kg],
            pivot: [cfg.lcg, cfg.tcg, cfg.kg],
            quat: [1.0, 0.0, 0.0, 0.0],
        };
        let cap = self
            .kernels
            .hydro_mesh_eval(&buf, base_pose.to_gen())
            .map_err(|e| e.to_string())?
            .volTotal;
        if cap <= 0.0 || cfg.target_vol <= 0.0 || cfg.target_vol >= 0.995 * cap {
            return Err(format!(
                "target_vol {:.6} must lie in (0, {:.6}) (signed enclosed volume = {:.6})",
                cfg.target_vol,
                0.995 * cap.max(0.0),
                cap
            ));
        }
        let n = cfg.n_heels.max(3);
        let heels_deg: Vec<f64> = (0..n)
            .map(|i| {
                cfg.heel_min_deg
                    + (cfg.heel_max_deg - cfg.heel_min_deg) * (i as f64) / ((n - 1) as f64)
            })
            .collect();
        let heels_rad: Vec<f64> = heels_deg.iter().map(|d| d.to_radians()).collect();
        let heels_buf = self
            .runtime()
            .buffer_from_slice(&heels_rad)
            .map_err(|e| e.to_string())?;

        let curve_buf = self
            .kernels
            .hydro_mesh_gz_curve(&buf, base_pose.to_gen(), &heels_buf, cfg.target_vol)
            .map_err(|e| e.to_string())?;
        let curve = curve_buf.as_slice();
        let trim0 = curve[0].trim;
        let mut max_gz = f64::NEG_INFINITY;
        let mut phi_max_gz = curve[0].phi;
        let mut max_heel = f64::NEG_INFINITY;
        let mut min_cross_phi = f64::INFINITY;
        for (i, pt0) in curve.iter().enumerate() {
            if pt0.gz > max_gz {
                max_gz = pt0.gz;
                phi_max_gz = pt0.phi;
            }
            if pt0.phi > max_heel {
                max_heel = pt0.phi;
            }
            if i + 1 < curve.len() {
                let pt1 = &curve[i + 1];
                if pt0.gz > 0.0 && pt1.gz <= 0.0 {
                    let denom = pt0.gz - pt1.gz;
                    if denom > 0.0 {
                        let cross = pt0.phi + (pt1.phi - pt0.phi) * (pt0.gz / denom);
                        if cross < min_cross_phi {
                            min_cross_phi = cross;
                        }
                    }
                }
            }
        }
        let avs = if min_cross_phi <= max_heel {
            min_cross_phi
        } else {
            max_heel
        };
        let mut dyn_area = 0.0;
        for w in curve.windows(2) {
            let (pt0, pt1) = (&w[0], &w[1]);
            if pt1.phi <= avs {
                dyn_area += 0.5 * (pt0.gz + pt1.gz) * (pt1.phi - pt0.phi);
            } else if pt0.phi < avs && pt1.phi > avs {
                dyn_area += 0.5 * pt0.gz * (avs - pt0.phi);
            }
        }
        let res0 = self
            .kernels
            .hydro_mesh_eval(&buf, curve[0].pose)
            .map_err(|e| e.to_string())?;
        let gm_t0 = (res0.cb.z + res0.bmT) - curve[0].pose.cg.z;

        let rows: Vec<Vec<f64>> = heels_deg
            .iter()
            .zip(curve.iter())
            .map(|(&hd, pt)| vec![hd, pt.dz, pt.trim.to_degrees(), pt.gz])
            .collect();

        let mut summary_map = BTreeMap::new();
        summary_map.insert("trim0_deg".to_string(), trim0.to_degrees());
        summary_map.insert("max_gz_m".to_string(), max_gz);
        summary_map.insert("phi_max_gz_deg".to_string(), phi_max_gz.to_degrees());
        summary_map.insert("avs_deg".to_string(), avs.to_degrees());
        summary_map.insert("dynamic_area_m_rad".to_string(), dyn_area);
        summary_map.insert("gm_t0_m".to_string(), gm_t0);

        let summary = GzSummary {
            backend: self.runtime().backend().to_string(),
            trim0_deg: trim0.to_degrees(),
            max_gz_m: max_gz,
            phi_max_gz_deg: phi_max_gz.to_degrees(),
            avs_deg: avs.to_degrees(),
            dynamic_area_m_rad: dyn_area,
            gm_t0_m: gm_t0,
            n_heels: n,
        };
        let table = TableArtifact {
            title: format!("{} Free-Trim GZ Curve", mesh.name),
            columns: vec![
                "heel_deg".to_string(),
                "dz_m".to_string(),
                "trim_deg".to_string(),
                "gz_m".to_string(),
            ],
            units: vec![
                "deg".to_string(),
                "m".to_string(),
                "deg".to_string(),
                "m".to_string(),
            ],
            rows,
            summary: summary_map,
        };
        Ok((summary, table))
    }

    /// Maximizes longitudinal metacentric radius `BM_L` at **exact conserved displaced volume**
    /// by optimizing longitudinal beam-scale control knots `w_0..w_{M-1}` interpolated across
    /// every triangle vertex via reverse-mode `@grad` (`hydro_mesh_eval_vjp`).
    pub fn optimize_mesh_beam_bml(
        &self,
        base_mesh: &MeshArtifact,
        cfg: &HydroOptConfig,
    ) -> Result<(MeshArtifact, HydroOptReport), String> {
        if !cfg.min_beam_scale.is_finite()
            || !cfg.max_beam_scale.is_finite()
            || cfg.min_beam_scale <= 0.0
            || cfg.min_beam_scale > cfg.max_beam_scale
        {
            return Err(format!(
                "invalid beam scale bounds [{}, {}] (require finite 0 < min <= max)",
                cfg.min_beam_scale, cfg.max_beam_scale
            ));
        }
        if cfg.min_beam_scale > 1.0 || cfg.max_beam_scale < 1.0 {
            return Err(format!(
                "beam scale bounds [{}, {}] must contain 1.0 so volume-conserving scaling is feasible",
                cfg.min_beam_scale, cfg.max_beam_scale
            ));
        }
        let nb = cfg.n_bands.max(3);
        if base_mesh.tris.is_empty() {
            return Err(format!("mesh `{}` contains no triangles", base_mesh.name));
        }

        let base_tris: Vec<[f64; 9]> = base_mesh
            .tris
            .iter()
            .map(|t| [
                t[0] as f64, t[1] as f64, t[2] as f64,
                t[3] as f64, t[4] as f64, t[5] as f64,
                t[6] as f64, t[7] as f64, t[8] as f64,
            ])
            .collect();
        let mut x_min = f64::INFINITY;
        let mut x_max = f64::NEG_INFINITY;
        for t in &base_tris {
            for k in [0usize, 3, 6] {
                x_min = x_min.min(t[k]);
                x_max = x_max.max(t[k]);
            }
        }
        let x_span = (x_max - x_min).max(1e-12);
        let pose = RigidPose {
            cg: [0.0, 0.0, cfg.cg_z],
            pivot: [0.0, 0.0, 0.0],
            quat: [1.0, 0.0, 0.0, 0.0],
        };
        let gpose = pose.to_gen();

        let base_res = self.eval_tris_f64(&base_tris, &pose, false)?;
        let target_vol = base_res.volume;
        if target_vol <= 1e-12 {
            return Err(format!(
                "submerged volume at cg_z={} is zero ({target_vol}); lower cg_z below waterline",
                cfg.cg_z
            ));
        }

        // Precompute piecewise-linear band interpolation `(band_idx, frac)` per vertex
        let vert_band = |x: f64| -> (usize, f64) {
            let u = ((x - x_min) / x_span).clamp(0.0, 1.0) * ((nb - 1) as f64);
            let k = (u.floor() as usize).min(nb - 2);
            (k, (u - (k as f64)).clamp(0.0, 1.0))
        };
        let tri_bands: Vec<[(usize, f64); 3]> = base_tris
            .iter()
            .map(|t| [vert_band(t[0]), vert_band(t[3]), vert_band(t[6])])
            .collect();

        let build_scaled_buf = |scales: &[f64]| -> Result<Buffer<hydrostatics_gen::MeshTri_lay_F64>, String> {
            let elems: Vec<hydrostatics_gen::MeshTri_lay_F64> = base_tris
                .iter()
                .zip(tri_bands.iter())
                .map(|(t, b)| {
                    let s0 = (1.0 - b[0].1) * scales[b[0].0] + b[0].1 * scales[b[0].0 + 1];
                    let s1 = (1.0 - b[1].1) * scales[b[1].0] + b[1].1 * scales[b[1].0 + 1];
                    let s2 = (1.0 - b[2].1) * scales[b[2].0] + b[2].1 * scales[b[2].0 + 1];
                    hydrostatics_gen::MeshTri_lay_F64 {
                        a: hydrostatics_gen::Vec3_F64 { x: t[0], y: t[1] * s0, z: t[2] },
                        b: hydrostatics_gen::Vec3_F64 { x: t[3], y: t[4] * s1, z: t[5] },
                        c: hydrostatics_gen::Vec3_F64 { x: t[6], y: t[7] * s2, z: t[8] },
                    }
                })
                .collect();
            self.runtime()
                .buffer_from_slice(&elems)
                .map_err(|e| e.to_string())
        };

        let pullback_y = |d_tris: &[hydrostatics_gen::MeshTri_lay_F64]| -> Vec<f64> {
            let mut g = vec![0.0_f64; nb];
            for ((dt, t), b) in d_tris.iter().zip(base_tris.iter()).zip(tri_bands.iter()) {
                let c0 = dt.a.y * t[1];
                let c1 = dt.b.y * t[4];
                let c2 = dt.c.y * t[7];
                g[b[0].0] += (1.0 - b[0].1) * c0;
                g[b[0].0 + 1] += b[0].1 * c0;
                g[b[1].0] += (1.0 - b[1].1) * c1;
                g[b[1].0 + 1] += b[1].1 * c1;
                g[b[2].0] += (1.0 - b[2].1) * c2;
                g[b[2].0 + 1] += b[2].1 * c2;
            }
            g
        };

        let eval_obj_and_grad = |w: &[f64]| -> Result<(f64, Vec<f64>), String> {
            let raw_buf = build_scaled_buf(w)?;
            let mut vol_seed = hydrostatics_gen::MeshHydroResult::default();
            vol_seed.vol = 1.0;
            let (raw_out, raw_grad) = self
                .kernels
                .hydro_mesh_eval_vjp(&raw_buf, gpose, vol_seed)
                .map_err(|e| e.to_string())?;
            let v_raw = raw_out.vol;
            let dv_dw = pullback_y(raw_grad.d_tris.as_slice());

            let c_norm = target_vol / v_raw;
            let s_eff: Vec<f64> = w.iter().map(|&wi| c_norm * wi).collect();
            let eff_buf = build_scaled_buf(&s_eff)?;

            let mut bml_seed = hydrostatics_gen::MeshHydroResult::default();
            bml_seed.bmL = -1.0;
            let (eff_out, eff_grad) = self
                .kernels
                .hydro_mesh_eval_vjp(&eff_buf, gpose, bml_seed)
                .map_err(|e| e.to_string())?;
            let bml = eff_out.bmL;
            let mut dj_ds = pullback_y(eff_grad.d_tris.as_slice());

            let mut reg = 0.0;
            let alpha = cfg.smoothness_weight.max(0.0);
            for i in 1..(nb - 1) {
                let d2 = s_eff[i + 1] - 2.0 * s_eff[i] + s_eff[i - 1];
                reg += 0.5 * alpha * d2 * d2;
                dj_ds[i - 1] += alpha * d2;
                dj_ds[i] -= 2.0 * alpha * d2;
                dj_ds[i + 1] += alpha * d2;
            }
            let box_pen_k = 1.0e4;
            for i in 0..nb {
                if s_eff[i] < cfg.min_beam_scale {
                    let viol = s_eff[i] - cfg.min_beam_scale;
                    reg += 0.5 * box_pen_k * viol * viol;
                    dj_ds[i] += box_pen_k * viol;
                } else if s_eff[i] > cfg.max_beam_scale {
                    let viol = s_eff[i] - cfg.max_beam_scale;
                    reg += 0.5 * box_pen_k * viol * viol;
                    dj_ds[i] += box_pen_k * viol;
                }
            }

            let dot_ws: f64 = w.iter().zip(dj_ds.iter()).map(|(wk, gk)| wk * gk).sum();
            let mut grad_w: Vec<f64> = (0..nb)
                .map(|i| c_norm * dj_ds[i] - (c_norm / v_raw) * dot_ws * dv_dw[i])
                .collect();

            let gauge_k = 1.0e-2;
            let vol_ratio_err = v_raw / target_vol - 1.0;
            reg += 0.5 * gauge_k * vol_ratio_err * vol_ratio_err;
            let dg_dv = gauge_k * vol_ratio_err / target_vol;
            for i in 0..nb {
                grad_w[i] += dg_dv * dv_dw[i];
            }

            Ok((-bml + reg, grad_w))
        };

        let w0 = vec![1.0; nb];
        let fd_check = if cfg.check_fd {
            let w_probe: Vec<f64> = (0..nb)
                .map(|i| 1.0 + 0.05 * ((i as f64) * 1.1).cos())
                .collect();
            let (_f_p, g_ana) = eval_obj_and_grad(&w_probe)?;
            Some(verify_central_fd(&w_probe, &g_ana, 5.0e-5, |wp| {
                eval_obj_and_grad(wp).map(|(obj, _)| obj)
            })?)
        } else {
            None
        };

        let bounds = vec![(cfg.min_beam_scale, cfg.max_beam_scale); nb];
        let lbfgs = lbfgs_b_minimize(&w0, &bounds, &cfg.lbfgs, eval_obj_and_grad)?;

        let eval_vol_for_scales = |scales: &[f64]| -> Result<f64, String> {
            let buf = build_scaled_buf(scales)?;
            Ok(self
                .kernels
                .hydro_mesh_eval(&buf, gpose)
                .map_err(|e| e.to_string())?
                .vol)
        };
        let v_raw_final = eval_vol_for_scales(&lbfgs.x)?;
        let c_final = target_vol / v_raw_final;
        let mut final_scales: Vec<f64> = lbfgs.x.iter().map(|&wi| c_final * wi).collect();
        let any_oob = final_scales
            .iter()
            .any(|&s| s < cfg.min_beam_scale - 1e-12 || s > cfg.max_beam_scale + 1e-12);
        if any_oob {
            let w_min = lbfgs.x.iter().copied().fold(f64::INFINITY, f64::min).max(1e-12);
            let w_max = lbfgs.x.iter().copied().fold(0.0f64, f64::max).max(1e-12);
            let mut c_lo = (cfg.min_beam_scale / w_max) * 0.5;
            let mut c_hi = (cfg.max_beam_scale / w_min) * 2.0;
            for _ in 0..64 {
                let c_mid = 0.5 * (c_lo + c_hi);
                let cand: Vec<f64> = lbfgs
                    .x
                    .iter()
                    .map(|&wi| (c_mid * wi).clamp(cfg.min_beam_scale, cfg.max_beam_scale))
                    .collect();
                let v_mid = eval_vol_for_scales(&cand)?;
                if v_mid < target_vol {
                    c_lo = c_mid;
                } else {
                    c_hi = c_mid;
                }
                final_scales = cand;
                if (v_mid - target_vol).abs() <= 1e-13 * target_vol.max(1.0) {
                    break;
                }
            }
        }

        let opt_tris_f64: Vec<[f64; 9]> = base_tris
            .iter()
            .zip(tri_bands.iter())
            .map(|(t, b)| {
                let s0 = (1.0 - b[0].1) * final_scales[b[0].0] + b[0].1 * final_scales[b[0].0 + 1];
                let s1 = (1.0 - b[1].1) * final_scales[b[1].0] + b[1].1 * final_scales[b[1].0 + 1];
                let s2 = (1.0 - b[2].1) * final_scales[b[2].0] + b[2].1 * final_scales[b[2].0 + 1];
                [
                    t[0], t[1] * s0, t[2],
                    t[3], t[4] * s1, t[5],
                    t[6], t[7] * s2, t[8],
                ]
            })
            .collect();
        let opt_res = self.eval_tris_f64(&opt_tris_f64, &pose, false)?;
        let opt_mesh = MeshArtifact::from_tris_f64(format!("{}_bml_opt", base_mesh.name), &opt_tris_f64);
        let gain_pct = 100.0 * (opt_res.bm_l - base_res.bm_l) / base_res.bm_l.abs().max(1e-12);

        Ok((
            opt_mesh,
            HydroOptReport {
                backend: self.runtime().backend().to_string(),
                conserved_volume: target_vol,
                final_volume: opt_res.volume,
                initial_bm_l: base_res.bm_l,
                optimized_bm_l: opt_res.bm_l,
                bm_l_gain_pct: gain_pct,
                beam_scales: final_scales,
                lbfgs,
                fd_check,
            },
        ))
    }
}

// ============================================================================
// 2. Variational Bicubic B-Spline Hull CAD (`hull_cad.lay`)
// ============================================================================

#[derive(Clone, Debug)]
pub struct SolvedVbsHull {
    pub spec: VbsHullSpec,
    pub controls: Vec<[f64; 3]>,
    pub l_ref: f64,
}

pub struct VbsHullSolver {
    kernels: hull_cad_gen::HullCadKernels,
}

impl VbsHullSolver {
    pub fn new(rt: &Runtime) -> Result<Self, String> {
        let kernels = hull_cad_gen::HullCadKernels::new(rt).map_err(|e| e.to_string())?;
        Ok(Self { kernels })
    }

    pub fn runtime(&self) -> &Runtime {
        self.kernels.runtime()
    }

    /// Solves the 2-pass physical-metric variational B-spline system for `spec`.
    pub fn solve(&self, spec: &VbsHullSpec) -> Result<SolvedVbsHull, String> {
        let prep = self.prepare_operators(spec)?;
        let ctrl_buf = self
            .kernels
            .hull_vbs_solve_f64(
                &prep.sys_x,
                &prep.sys_y,
                &prep.sys_z,
                &prep.zero_nn,
                &prep.c_proj_w,
                &prep.targets,
                &prep.zero_ctrl,
                &prep.pin_mask[0],
                &prep.pin_mask[1],
                &prep.pin_mask[2],
                &prep.pin_shift[0],
                &prep.pin_shift[1],
                &prep.pin_shift[2],
            )
            .map_err(|e| e.to_string())?;

        let controls = ctrl_buf
            .as_slice()
            .iter()
            .map(|p| [p.x, p.y, p.z])
            .collect();
        Ok(SolvedVbsHull {
            spec: spec.clone(),
            controls,
            l_ref: prep.l_ref,
        })
    }

    /// Tessellates a solved B-spline half-hull into a closed, outward-oriented full-hull [`MeshArtifact`].
    pub fn tessellate(
        &self,
        hull: &SolvedVbsHull,
        u_samples: usize,
        v_samples: usize,
    ) -> Result<MeshArtifact, String> {
        let rt = self.runtime();
        let us = u_samples.max(5);
        let vs = v_samples.max(5);
        let cap_bow = i32::from(hull.spec.cap_bow);
        let cap_tr = i32::from(hull.spec.cap_transom);
        let nt = 4 * (us - 1) * (vs - 1) + 2 * (us - 1)
            - ((1 - cap_bow) as usize)
            - ((1 - cap_tr) as usize)
            + ((cap_tr + cap_bow) as usize) * (2 * vs - 3);

        let u_min = hull.spec.u_knots[3];
        let u_max = hull.spec.u_knots[hull.spec.nu];
        let v_min = hull.spec.v_knots[3];
        let v_max = hull.spec.v_knots[hull.spec.nv];
        let u_grid: Vec<f64> = (0..us)
            .map(|i| u_min + (u_max - u_min) * (i as f64) / ((us - 1) as f64))
            .collect();
        let v_grid: Vec<f64> = (0..vs)
            .map(|i| v_min + (v_max - v_min) * (i as f64) / ((vs - 1) as f64))
            .collect();
        let tri_idx: Vec<i32> = (0..nt as i32).collect();
        let sym_y = hull.spec.symmetry.as_ref().map_or(0.0, |s| s.value);

        let ctrl_v3: Vec<hull_cad_gen::Vec3_F64> = hull
            .controls
            .iter()
            .map(|p| hull_cad_gen::Vec3_F64 {
                x: p[0],
                y: p[1],
                z: p[2],
            })
            .collect();

        let ctrl_buf = rt.buffer_from_slice(&ctrl_v3).map_err(|e| e.to_string())?;
        let uk_buf = rt
            .buffer_from_slice(&hull.spec.u_knots)
            .map_err(|e| e.to_string())?;
        let vk_buf = rt
            .buffer_from_slice(&hull.spec.v_knots)
            .map_err(|e| e.to_string())?;
        let ug_buf = rt.buffer_from_slice(&u_grid).map_err(|e| e.to_string())?;
        let vg_buf = rt.buffer_from_slice(&v_grid).map_err(|e| e.to_string())?;
        let tidx_buf = rt.buffer_from_slice(&tri_idx).map_err(|e| e.to_string())?;

        let tri_buf = self
            .kernels
            .hull_vbs_watertight_tris_f32(
                &ctrl_buf,
                &uk_buf,
                &vk_buf,
                &ug_buf,
                &vg_buf,
                &tidx_buf,
                hull.spec.nu as i32,
                hull.spec.nv as i32,
                sym_y,
                cap_tr,
                cap_bow,
            )
            .map_err(|e| e.to_string())?;

        let tris = tri_buf
            .as_slice()
            .iter()
            .map(|t| [t.a.x, t.a.y, t.a.z, t.b.x, t.b.y, t.b.z, t.c.x, t.c.y, t.c.z])
            .collect();
        Ok(MeshArtifact {
            name: hull.spec.id.clone(),
            tris,
        })
    }

    /// Evaluates transverse sections on `hull` via `hull_vbs_eval_f64` to build a CCW [`StationsSpec`].
    pub fn extract_stations(
        &self,
        hull: &SolvedVbsHull,
        n_stations: usize,
    ) -> Result<StationsSpec, String> {
        let rt = self.runtime();
        let ns = n_stations.max(5);
        let u_min = hull.spec.u_knots[3];
        let u_max = hull.spec.u_knots[hull.spec.nu];
        let v_min = hull.spec.v_knots[3];
        let v_max = hull.spec.v_knots[hull.spec.nv];
        let v_fracs = if let Some(ch) = &hull.spec.chine {
            let vf_c = ((ch.v - v_min) / (v_max - v_min).max(1e-12)).clamp(0.05, 0.95);
            if vf_c < 0.5 {
                [0.0, vf_c, 0.5 * (vf_c + 1.0), 1.0]
            } else {
                [0.0, 0.5 * vf_c, vf_c, 1.0]
            }
        } else {
            [0.0, 0.25, 0.60, 1.0]
        };

        let u_lo = if hull.spec.cap_bow { 0.0 } else { 0.01 };
        let u_hi = if hull.spec.cap_transom { 1.0 } else { 0.99 };
        let mut q_u = Vec::with_capacity(ns * 4);
        let mut q_v = Vec::with_capacity(ns * 4);
        let mut u_sp = Vec::with_capacity(ns * 4);
        let mut v_sp = Vec::with_capacity(ns * 4);
        for s in 0..ns {
            let t_u = u_lo + (u_hi - u_lo) * (s as f64) / ((ns - 1) as f64);
            let u = u_min + t_u * (u_max - u_min);
            let usp = find_knot_span(&hull.spec.u_knots, hull.spec.nu, u);
            for &vf in &v_fracs {
                let v = v_min + vf * (v_max - v_min);
                let vsp = find_knot_span(&hull.spec.v_knots, hull.spec.nv, v);
                q_u.push(u);
                q_v.push(v);
                u_sp.push(usp as i32);
                v_sp.push(vsp as i32);
            }
        }

        let ctrl_v3: Vec<hull_cad_gen::Vec3_F64> = hull
            .controls
            .iter()
            .map(|p| hull_cad_gen::Vec3_F64 {
                x: p[0],
                y: p[1],
                z: p[2],
            })
            .collect();
        let ctrl_buf = rt.buffer_from_slice(&ctrl_v3).map_err(|e| e.to_string())?;
        let uk_buf = rt
            .buffer_from_slice(&hull.spec.u_knots)
            .map_err(|e| e.to_string())?;
        let vk_buf = rt
            .buffer_from_slice(&hull.spec.v_knots)
            .map_err(|e| e.to_string())?;
        let qu_buf = rt.buffer_from_slice(&q_u).map_err(|e| e.to_string())?;
        let qv_buf = rt.buffer_from_slice(&q_v).map_err(|e| e.to_string())?;
        let usp_buf = rt.buffer_from_slice(&u_sp).map_err(|e| e.to_string())?;
        let vsp_buf = rt.buffer_from_slice(&v_sp).map_err(|e| e.to_string())?;

        let eval_buf = self
            .kernels
            .hull_vbs_eval_f64(
                &ctrl_buf,
                &uk_buf,
                &vk_buf,
                &qu_buf,
                &qv_buf,
                &usp_buf,
                &vsp_buf,
                hull.spec.nu as i32,
            )
            .map_err(|e| e.to_string())?;

        let sym_y = hull.spec.symmetry.as_ref().map_or(0.0, |s| s.value);
        let pts = eval_buf.as_slice();
        let mut stations = Vec::with_capacity(ns);
        for s in 0..ns {
            let p0 = pts[s * 4].pt;
            let p1 = pts[s * 4 + 1].pt;
            let p2 = pts[s * 4 + 2].pt;
            let p3 = pts[s * 4 + 3].pt;
            let x = 0.25 * (p0.x + p1.x + p2.x + p3.x);
            let verts = vec![
                [p0.y, p0.z],
                [p1.y, p1.z],
                [p2.y, p2.z],
                [p3.y, p3.z],
                [2.0 * sym_y - p3.y, p3.z],
                [2.0 * sym_y - p2.y, p2.z],
                [2.0 * sym_y - p1.y, p1.z],
            ];
            stations.push(HullStation { x, vertices: verts });
        }
        stations.sort_by(|a, b| a.x.total_cmp(&b.x));
        let mut spec_out = StationsSpec {
            name: hull.spec.id.clone(),
            units: "m".to_string(),
            stations,
        };
        spec_out.validate_and_normalize_ccw()?;
        Ok(spec_out)
    }

    /// Bakes a zero-facetization format-v2 two-level `SDFBrick` directly from the B-spline surface
    /// via `hull_vbs_sdf_bake_f64`.
    pub fn bake_direct_sdf(
        &self,
        hull: &SolvedVbsHull,
        h_fine: f64,
        padding: f64,
    ) -> Result<SdfBrickArtifact, String> {
        if !h_fine.is_finite() || h_fine <= 0.0 {
            return Err(format!("invalid h_fine={h_fine} (must be finite and > 0)"));
        }
        if !padding.is_finite() || padding < 0.0 {
            return Err(format!("invalid padding={padding} (must be finite and >= 0)"));
        }
        let sign_mesh = self.tessellate(hull, 17, 13)?;
        let audit = sign_mesh.audit();
        let sym_y = hull.spec.symmetry.as_ref().map_or(0.0, |s| s.value);
        let sym_axis = hull.spec.symmetry.as_ref().map_or(-1, |s| s.axis);

        let mut lo = [
            audit.bbox_min[0] - padding,
            audit.bbox_min[1] - padding,
            audit.bbox_min[2] - padding,
        ];
        let hi = [
            audit.bbox_max[0] + padding,
            audit.bbox_max[1] + padding,
            audit.bbox_max[2] + padding,
        ];
        if sym_axis == 1 {
            lo[1] = sym_y;
        }
        for k in 0..3 {
            if !(hi[k] > lo[k]) {
                return Err(format!(
                    "degenerate direct SDF domain on axis {k}: lo={} >= hi={}",
                    lo[k], hi[k]
                ));
            }
        }

        let b = 8usize;
        let mut fine_dims = [0usize; 3];
        for k in 0..3 {
            let raw = ((hi[k] - lo[k]) / h_fine).ceil();
            if !raw.is_finite() || raw > 2048.0 {
                return Err(format!(
                    "direct SDF axis {k} exceeds 2048 fine nodes (extent={}, h_fine={h_fine})",
                    hi[k] - lo[k]
                ));
            }
            let n = (raw as usize + 1).max(4);
            fine_dims[k] = n.div_ceil(b) * b;
        }
        let [nx, ny, nz] = fine_dims;
        let total_fine = nx
            .checked_mul(ny)
            .and_then(|v| v.checked_mul(nz))
            .ok_or_else(|| "direct SDF grid dims overflow".to_string())?;
        if total_fine > 64_000_000 {
            return Err(format!(
                "direct SDF fine grid {nx}x{ny}x{nz} ({total_fine} nodes) exceeds 64M node safety cap"
            ));
        }
        let fine_spacing = [h_fine, h_fine, h_fine];
        let bdx = nx.div_ceil(b);
        let bdy = ny.div_ceil(b);
        let bdz = nz.div_ceil(b);

        let cnx = ((nx + 1) / 2).max(4);
        let cny = ((ny + 1) / 2).max(4);
        let cnz = ((nz + 1) / 2).max(4);
        let coarse_dims = [cnx, cny, cnz];
        let coarse_spacing = [
            ((nx - 1) as f64) * h_fine / ((cnx - 1) as f64),
            ((ny - 1) as f64) * h_fine / ((cny - 1) as f64),
            ((nz - 1) as f64) * h_fine / ((cnz - 1) as f64),
        ];

        let fine_hits = self.eval_vbs_sdf_points(
            hull,
            &sign_mesh,
            &grid_points_f64(lo, fine_spacing, fine_dims),
        )?;
        let fine_vals: Vec<f64> = fine_hits.iter().map(|h| h.phi).collect();
        let fine_padded = pad_linear_3d_f64(&fine_vals, fine_dims, sym_axis);

        let band = 3.5 * h_fine;
        let mut slots = vec![-1i32; bdx * bdy * bdz];
        let mut active = Vec::new();
        for bx in 0..bdx {
            for by in 0..bdy {
                for bz in 0..bdz {
                    let mut hit = false;
                    'scan: for ix in (bx * b)..((bx + 1) * b).min(nx) {
                        for iy in (by * b)..((by + 1) * b).min(ny) {
                            for iz in (bz * b)..((bz + 1) * b).min(nz) {
                                if fine_vals[(ix * ny + iy) * nz + iz].abs() <= band {
                                    hit = true;
                                    break 'scan;
                                }
                            }
                        }
                    }
                    if hit {
                        slots[(bx * bdy + by) * bdz + bz] = active.len() as i32;
                        active.push((bx, by, bz));
                    }
                }
            }
        }
        if active.is_empty() {
            slots[0] = 0;
            active.push((0, 0, 0));
        }

        let e = b + 2;
        let py = ny + 2;
        let pz = nz + 2;
        let mut pool = vec![0.0f32; active.len() * e * e * e];
        for (s, &(bx, by, bz)) in active.iter().enumerate() {
            for lx in 0..e {
                let gx = bx * b + lx;
                if gx >= nx + 2 {
                    continue;
                }
                for ly in 0..e {
                    let gy = by * b + ly;
                    if gy >= py {
                        continue;
                    }
                    for lz in 0..e {
                        let gz = bz * b + lz;
                        if gz < pz {
                            pool[s * e * e * e + (lx * e + ly) * e + lz] =
                                fine_padded[(gx * py + gy) * pz + gz] as f32;
                        }
                    }
                }
            }
        }

        let coarse_hits = self.eval_vbs_sdf_points(
            hull,
            &sign_mesh,
            &grid_points_f64(lo, coarse_spacing, coarse_dims),
        )?;
        let coarse_vals: Vec<f64> = coarse_hits.iter().map(|h| h.phi).collect();
        let coarse_padded: Vec<f32> = pad_linear_3d_f64(&coarse_vals, coarse_dims, sym_axis)
            .into_iter()
            .map(|v| v as f32)
            .collect();

        Ok(SdfBrickArtifact {
            meta: SdfBrickMeta {
                format_version: 2,
                dims: fine_dims,
                origin: lo,
                spacing: fine_spacing,
                block_size: b,
                block_dims: [bdx, bdy, bdz],
                active_blocks: active.len(),
                sym_axis,
                sym_value: sym_y,
                band,
                coarse: SdfCoarseMeta {
                    dims: coarse_dims,
                    origin: lo,
                    spacing: coarse_spacing,
                },
            },
            slots,
            pool,
            coarse: coarse_padded,
        })
    }

    /// Evaluates exact B-spline `phi` at `query_pts` AND pulls `grad_phi` (`dL/dPhi`) all the way
    /// back to `dL/dTargets` via `hull_vbs_sdf_pullback_f64` -> `hull_vbs_solve_f64_bwd` (`@grad`).
    pub fn eval_sdf_target_pullback(
        &self,
        spec: &VbsHullSpec,
        query_pts: &[[f64; 3]],
        grad_phi: &[f64],
    ) -> Result<(Vec<f64>, Vec<[f64; 3]>), String> {
        if query_pts.len() != grad_phi.len() {
            return Err("query_pts and grad_phi must have equal length".to_string());
        }
        let rt = self.runtime();
        let prep = self.prepare_operators(spec)?;
        let (ctrl_buf, solve_tape) = self
            .kernels
            .hull_vbs_solve_f64_fwd(
                &prep.sys_x,
                &prep.sys_y,
                &prep.sys_z,
                &prep.zero_nn,
                &prep.c_proj_w,
                &prep.targets,
                &prep.zero_ctrl,
                &prep.pin_mask[0],
                &prep.pin_mask[1],
                &prep.pin_mask[2],
                &prep.pin_shift[0],
                &prep.pin_shift[1],
                &prep.pin_shift[2],
            )
            .map_err(|e| e.to_string())?;

        let solved = SolvedVbsHull {
            spec: spec.clone(),
            controls: ctrl_buf
                .as_slice()
                .iter()
                .map(|p| [p.x, p.y, p.z])
                .collect(),
            l_ref: prep.l_ref,
        };
        let sign_mesh = self.tessellate(&solved, 17, 13)?;
        let hits = self.eval_vbs_sdf_points(&solved, &sign_mesh, query_pts)?;
        let phis: Vec<f64> = hits.iter().map(|h| h.phi).collect();

        let hits_buf = rt.buffer_from_slice(&hits).map_err(|e| e.to_string())?;
        let gp_buf = rt.buffer_from_slice(grad_phi).map_err(|e| e.to_string())?;
        let d_ctrl_buf = self
            .kernels
            .hull_vbs_sdf_pullback_f64(
                &prep.dof_idx,
                &prep.u_knots,
                &prep.v_knots,
                &hits_buf,
                &gp_buf,
                spec.nu as i32,
                spec.nv as i32,
            )
            .map_err(|e| e.to_string())?;

        let solve_grad = self
            .kernels
            .hull_vbs_solve_f64_bwd(&solve_tape, &d_ctrl_buf)
            .map_err(|e| e.to_string())?;
        let d_targets = solve_grad
            .d_targets
            .as_slice()
            .iter()
            .map(|p| [p.x, p.y, p.z])
            .collect();
        Ok((phis, d_targets))
    }

    fn eval_vbs_sdf_points(
        &self,
        hull: &SolvedVbsHull,
        sign_mesh: &MeshArtifact,
        pts: &[[f64; 3]],
    ) -> Result<Vec<hull_cad_gen::VbsSdfHit>, String> {
        let rt = self.runtime();
        let ctrl_v3: Vec<hull_cad_gen::Vec3_F64> = hull
            .controls
            .iter()
            .map(|p| hull_cad_gen::Vec3_F64 {
                x: p[0],
                y: p[1],
                z: p[2],
            })
            .collect();
        let ctrl_buf = rt.buffer_from_slice(&ctrl_v3).map_err(|e| e.to_string())?;
        let uk_buf = rt
            .buffer_from_slice(&hull.spec.u_knots)
            .map_err(|e| e.to_string())?;
        let vk_buf = rt
            .buffer_from_slice(&hull.spec.v_knots)
            .map_err(|e| e.to_string())?;

        let u_min = hull.spec.u_knots[3];
        let u_max = hull.spec.u_knots[hull.spec.nu];
        let v_min = hull.spec.v_knots[3];
        let v_max = hull.spec.v_knots[hull.spec.nv];
        let seed_u: Vec<f64> = (0..9)
            .map(|i| u_min + (u_max - u_min) * (i as f64) / 8.0)
            .collect();
        let seed_v: Vec<f64> = (0..9)
            .map(|i| v_min + (v_max - v_min) * (i as f64) / 8.0)
            .collect();
        let su_buf = rt.buffer_from_slice(&seed_u).map_err(|e| e.to_string())?;
        let sv_buf = rt.buffer_from_slice(&seed_v).map_err(|e| e.to_string())?;

        let sign_tris: Vec<hull_cad_gen::HullTriF32> = sign_mesh
            .tris
            .iter()
            .map(|t| hull_cad_gen::HullTriF32 {
                a: hull_cad_gen::Vec3 {
                    x: t[0],
                    y: t[1],
                    z: t[2],
                },
                b: hull_cad_gen::Vec3 {
                    x: t[3],
                    y: t[4],
                    z: t[5],
                },
                c: hull_cad_gen::Vec3 {
                    x: t[6],
                    y: t[7],
                    z: t[8],
                },
            })
            .collect();
        let st_buf = rt.buffer_from_slice(&sign_tris).map_err(|e| e.to_string())?;

        let pts_v3: Vec<hull_cad_gen::Vec3_F64> = pts
            .iter()
            .map(|p| hull_cad_gen::Vec3_F64 {
                x: p[0],
                y: p[1],
                z: p[2],
            })
            .collect();
        let pts_buf = rt.buffer_from_slice(&pts_v3).map_err(|e| e.to_string())?;

        let sym_y = hull.spec.symmetry.as_ref().map_or(0.0, |s| s.value);
        let v_chine = hull.spec.chine.as_ref().map_or(0.0, |c| c.v);
        let params = hull_cad_gen::VbsSdfBakeParams {
            nu: hull.spec.nu as i32,
            nv: hull.spec.nv as i32,
            symY: sym_y,
            vChine: v_chine,
            capDeck: i32::from(hull.spec.cap_deck),
            capTransom: i32::from(hull.spec.cap_transom),
            capBow: i32::from(hull.spec.cap_bow),
        };

        let hits_buf = self
            .kernels
            .hull_vbs_sdf_bake_f64(
                &ctrl_buf, &uk_buf, &vk_buf, &su_buf, &sv_buf, &st_buf, &pts_buf, params,
            )
            .map_err(|e| e.to_string())?;
        Ok(hits_buf.to_vec())
    }

    pub fn prepare_operators(&self, spec: &VbsHullSpec) -> Result<PreparedVbsOps, String> {
        let rt = self.runtime();
        let n = spec.nu * spec.nv;
        let nc = spec.constraints.len();
        if spec.nu < 4 || spec.nv < 4 {
            return Err("VbsHullSpec requires nu >= 4 and nv >= 4".to_string());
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
        if nc == 0 {
            return Err("VbsHullSpec requires at least 1 constraint".to_string());
        }

        let u_spans = non_empty_spans(&spec.u_knots);
        let v_spans = non_empty_spans(&spec.v_knots);
        if u_spans.is_empty() || v_spans.is_empty() {
            return Err("VbsHullSpec knot vectors have no non-empty parameter spans".to_string());
        }
        let nq = u_spans.len() * 4 * v_spans.len() * 4;
        let dof_idx: Vec<i32> = (0..n as i32).collect();
        let q_idx: Vec<i32> = (0..nq as i32).collect();

        let c_u: Vec<f64> = spec.constraints.iter().map(|c| c.u).collect();
        let c_v: Vec<f64> = spec.constraints.iter().map(|c| c.v).collect();
        let c_w: Vec<f64> = spec.constraints.iter().map(|c| c.weight).collect();
        let c_side: Vec<i32> = spec.constraints.iter().map(|c| c.side).collect();
        let targets_v3: Vec<hull_cad_gen::Vec3_F64> = spec
            .constraints
            .iter()
            .map(|c| hull_cad_gen::Vec3_F64 {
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
        let usp_buf = rt.buffer_from_slice(&u_spans).map_err(|e| e.to_string())?;
        let vsp_buf = rt.buffer_from_slice(&v_spans).map_err(|e| e.to_string())?;
        let cu_buf = rt.buffer_from_slice(&c_u).map_err(|e| e.to_string())?;
        let cv_buf = rt.buffer_from_slice(&c_v).map_err(|e| e.to_string())?;
        let cw_buf = rt.buffer_from_slice(&c_w).map_err(|e| e.to_string())?;
        let cs_buf = rt.buffer_from_slice(&c_side).map_err(|e| e.to_string())?;
        let targets_buf = rt
            .buffer_from_slice(&targets_v3)
            .map_err(|e| e.to_string())?;

        let c_proj_w = self
            .kernels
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
            .kernels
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
            Some(s) => (s.edge, s.axis, s.value, s.round_bilge_axis, s.round_bilge_weight),
            None => (-1, -1, 0.0, -1, 0.0),
        };
        let params = hull_cad_gen::VbsAssembleParams {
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
        let zero_ctrl = rt
            .alloc_zeroed::<hull_cad_gen::Vec3_F64>(n)
            .map_err(|e| e.to_string())?;
        let chine_lu = rt
            .buffer_from_slice(&vec![1.0f64; u_spans.len()])
            .map_err(|e| e.to_string())?;

        let sys_dims = hull_cad_gen::HullVbsSystemAxisF64Dims {
            N: n,
            NUK: spec.u_knots.len(),
            NVK: spec.v_knots.len(),
            NUS: u_spans.len(),
            NC: nc,
        };

        // Pass 1: Unit-metric rough control net
        let unit_metric = rt
            .buffer_from_slice(&vec![
                hull_cad_gen::VbsQuadMetric {
                    lu: 1.0,
                    lv: 1.0,
                    lRef: 1.0
                };
                nq
            ])
            .map_err(|e| e.to_string())?;
        let bend0 = self
            .kernels
            .hull_vbs_fairing_mat_f64(
                &dof_buf,
                &uk_buf,
                &vk_buf,
                &usp_buf,
                &vsp_buf,
                &unit_metric,
                spec.nu as i32,
                0,
            )
            .map_err(|e| e.to_string())?;
        let stretch0 = self
            .kernels
            .hull_vbs_fairing_mat_f64(
                &dof_buf,
                &uk_buf,
                &vk_buf,
                &usp_buf,
                &vsp_buf,
                &unit_metric,
                spec.nu as i32,
                1,
            )
            .map_err(|e| e.to_string())?;
        let sx0 = self
            .kernels
            .hull_vbs_system_axis_f64(
                sys_dims, &bend0, &stretch0, &c_proj_w, &c_raw, &uk_buf, &vk_buf, &usp_buf,
                &chine_lu, 1.0, params, 0,
            )
            .map_err(|e| e.to_string())?;
        let sy0 = self
            .kernels
            .hull_vbs_system_axis_f64(
                sys_dims, &bend0, &stretch0, &c_proj_w, &c_raw, &uk_buf, &vk_buf, &usp_buf,
                &chine_lu, 1.0, params, 1,
            )
            .map_err(|e| e.to_string())?;
        let sz0 = self
            .kernels
            .hull_vbs_system_axis_f64(
                sys_dims, &bend0, &stretch0, &c_proj_w, &c_raw, &uk_buf, &vk_buf, &usp_buf,
                &chine_lu, 1.0, params, 2,
            )
            .map_err(|e| e.to_string())?;
        let rough_ctrl = self
            .kernels
            .hull_vbs_solve_f64(
                &sx0,
                &sy0,
                &sz0,
                &zero_nn,
                &c_proj_w,
                &targets_buf,
                &zero_ctrl,
                &pin_mask[0],
                &pin_mask[1],
                &pin_mask[2],
                &pin_shift[0],
                &pin_shift[1],
                &pin_shift[2],
            )
            .map_err(|e| e.to_string())?;

        // Pass 2: Physical arc-length metric from rough net (plus fading-chine `chine_lu` along `fadeV`)
        let phys_metric = self
            .kernels
            .hull_vbs_metric_f64(
                &rough_ctrl,
                &uk_buf,
                &vk_buf,
                &usp_buf,
                &vsp_buf,
                &q_buf,
                spec.nu as i32,
            )
            .map_err(|e| e.to_string())?;
        let l_ref = phys_metric.as_slice()[0].lRef;
        let chine_lu_p2 = if fade_tan_w > 0.0 || fade_curv_w > 0.0 {
            const G4_X: [f64; 4] = [
                -0.8611363115940526,
                -0.3399810435848563,
                0.3399810435848563,
                0.8611363115940526,
            ];
            const G4_W: [f64; 4] = [
                0.34785484513745385,
                0.6521451548625461,
                0.6521451548625461,
                0.34785484513745385,
            ];
            let v_sp_c = find_knot_span(&spec.v_knots, spec.nv, fade_v) as i32;
            let mut c_qu = Vec::with_capacity(u_spans.len() * 4);
            let mut c_qv = Vec::with_capacity(u_spans.len() * 4);
            let mut c_usp = Vec::with_capacity(u_spans.len() * 4);
            let mut c_vsp = Vec::with_capacity(u_spans.len() * 4);
            for &sp in &u_spans {
                let u0 = spec.u_knots[sp as usize];
                let u1 = spec.u_knots[sp as usize + 1];
                for &gx in &G4_X {
                    c_qu.push(0.5 * (u0 + u1) + 0.5 * (u1 - u0) * gx);
                    c_qv.push(fade_v);
                    c_usp.push(sp);
                    c_vsp.push(v_sp_c);
                }
            }
            let cqu_buf = rt.buffer_from_slice(&c_qu).map_err(|e| e.to_string())?;
            let cqv_buf = rt.buffer_from_slice(&c_qv).map_err(|e| e.to_string())?;
            let cusp_buf = rt.buffer_from_slice(&c_usp).map_err(|e| e.to_string())?;
            let cvsp_buf = rt.buffer_from_slice(&c_vsp).map_err(|e| e.to_string())?;
            let eval_c = self
                .kernels
                .hull_vbs_eval_f64(
                    &rough_ctrl,
                    &uk_buf,
                    &vk_buf,
                    &cqu_buf,
                    &cqv_buf,
                    &cusp_buf,
                    &cvsp_buf,
                    spec.nu as i32,
                )
                .map_err(|e| e.to_string())?;
            let mut lu_vals = Vec::with_capacity(u_spans.len());
            for chunk in eval_c.as_slice().chunks_exact(4) {
                let mean_du: f64 = chunk
                    .iter()
                    .zip(G4_W.iter())
                    .map(|(e, &w)| {
                        0.5 * w * (e.dU.x * e.dU.x + e.dU.y * e.dU.y + e.dU.z * e.dU.z).sqrt()
                    })
                    .sum();
                lu_vals.push(if mean_du > 1e-9 { mean_du } else { 1.0 });
            }
            rt.buffer_from_slice(&lu_vals).map_err(|e| e.to_string())?
        } else {
            chine_lu
        };
        let bend = self
            .kernels
            .hull_vbs_fairing_mat_f64(
                &dof_buf,
                &uk_buf,
                &vk_buf,
                &usp_buf,
                &vsp_buf,
                &phys_metric,
                spec.nu as i32,
                0,
            )
            .map_err(|e| e.to_string())?;
        let stretch = self
            .kernels
            .hull_vbs_fairing_mat_f64(
                &dof_buf,
                &uk_buf,
                &vk_buf,
                &usp_buf,
                &vsp_buf,
                &phys_metric,
                spec.nu as i32,
                1,
            )
            .map_err(|e| e.to_string())?;
        let sys_x = self
            .kernels
            .hull_vbs_system_axis_f64(
                sys_dims, &bend, &stretch, &c_proj_w, &c_raw, &uk_buf, &vk_buf, &usp_buf,
                &chine_lu_p2, l_ref, params, 0,
            )
            .map_err(|e| e.to_string())?;
        let sys_y = self
            .kernels
            .hull_vbs_system_axis_f64(
                sys_dims, &bend, &stretch, &c_proj_w, &c_raw, &uk_buf, &vk_buf, &usp_buf,
                &chine_lu_p2, l_ref, params, 1,
            )
            .map_err(|e| e.to_string())?;
        let sys_z = self
            .kernels
            .hull_vbs_system_axis_f64(
                sys_dims, &bend, &stretch, &c_proj_w, &c_raw, &uk_buf, &vk_buf, &usp_buf,
                &chine_lu_p2, l_ref, params, 2,
            )
            .map_err(|e| e.to_string())?;

        Ok(PreparedVbsOps {
            dof_idx: dof_buf,
            u_knots: uk_buf,
            v_knots: vk_buf,
            sys_x,
            sys_y,
            sys_z,
            zero_nn,
            c_proj_w,
            targets: targets_buf,
            zero_ctrl,
            pin_mask,
            pin_shift,
            l_ref,
        })
    }
}

pub struct PreparedVbsOps {
    pub dof_idx: Buffer<i32>,
    pub u_knots: Buffer<f64>,
    pub v_knots: Buffer<f64>,
    pub sys_x: Buffer<f64>,
    pub sys_y: Buffer<f64>,
    pub sys_z: Buffer<f64>,
    pub zero_nn: Buffer<f64>,
    pub c_proj_w: Buffer<f64>,
    pub targets: Buffer<hull_cad_gen::Vec3_F64>,
    pub zero_ctrl: Buffer<hull_cad_gen::Vec3_F64>,
    pub pin_mask: [Buffer<f64>; 3],
    pub pin_shift: [Buffer<f64>; 3],
    pub l_ref: f64,
}

fn non_empty_spans(knots: &[f64]) -> Vec<i32> {
    let last = knots.len() - 5;
    (3..=last)
        .filter(|&i| knots[i + 1] > knots[i])
        .map(|i| i as i32)
        .collect()
}

pub fn find_knot_span(knots: &[f64], n_ctrl: usize, u_asked: f64) -> usize {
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

fn grid_points_f64(origin: [f64; 3], spacing: [f64; 3], dims: [usize; 3]) -> Vec<[f64; 3]> {
    let [nx, ny, nz] = dims;
    let mut pts = Vec::with_capacity(nx * ny * nz);
    for ix in 0..nx {
        let x = origin[0] + (ix as f64) * spacing[0];
        for iy in 0..ny {
            let y = origin[1] + (iy as f64) * spacing[1];
            for iz in 0..nz {
                let z = origin[2] + (iz as f64) * spacing[2];
                pts.push([x, y, z]);
            }
        }
    }
    pts
}

fn pad_linear_1d(vals: &[f64], even_low: bool) -> Vec<f64> {
    let n = vals.len();
    if n == 1 {
        return vec![vals[0]; 3];
    }
    let mut out = vec![0.0; n + 2];
    out[1..=n].copy_from_slice(vals);
    out[0] = if even_low {
        vals[1]
    } else {
        2.0 * vals[0] - vals[1]
    };
    out[n + 1] = 2.0 * vals[n - 1] - vals[n - 2];
    out
}

fn pad_linear_3d_f64(vals: &[f64], dims: [usize; 3], sym_axis: i32) -> Vec<f64> {
    let [nx, ny, nz] = dims;
    let (px, py, pz) = (nx + 2, ny + 2, nz + 2);
    let mut buf_z = vec![0.0; nx * ny * pz];
    for ix in 0..nx {
        for iy in 0..ny {
            let row = &vals[(ix * ny + iy) * nz..(ix * ny + iy + 1) * nz];
            let p = pad_linear_1d(row, sym_axis == 2);
            buf_z[(ix * ny + iy) * pz..(ix * ny + iy + 1) * pz].copy_from_slice(&p);
        }
    }
    let mut buf_yz = vec![0.0; nx * py * pz];
    let mut col_y = vec![0.0; ny];
    for ix in 0..nx {
        for iz in 0..pz {
            for iy in 0..ny {
                col_y[iy] = buf_z[(ix * ny + iy) * pz + iz];
            }
            let p = pad_linear_1d(&col_y, sym_axis == 1);
            for (iy, &v) in p.iter().enumerate() {
                buf_yz[(ix * py + iy) * pz + iz] = v;
            }
        }
    }
    let mut out = vec![0.0; px * py * pz];
    let mut col_x = vec![0.0; nx];
    for iy in 0..py {
        for iz in 0..pz {
            for ix in 0..nx {
                col_x[ix] = buf_yz[(ix * py + iy) * pz + iz];
            }
            let p = pad_linear_1d(&col_x, sym_axis == 0);
            for (ix, &v) in p.iter().enumerate() {
                out[(ix * py + iy) * pz + iz] = v;
            }
        }
    }
    out
}
