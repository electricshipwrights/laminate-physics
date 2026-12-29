//! Hydrostatics, 2-DOF equilibrium, free-trim `GZ` stability, `@grad` shape optimization,
//! and variational bicubic B-spline hull CAD (`lam_hydro/{hydrostatics,hull_cad}.lay`).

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

pub const HYDRO_GUIDE_MD: &str = r#"# Hull Hydrostatics, Equilibrium, GZ & `@grad` Optimization (`lamx hydro`)

Integrates transverse hull station polygons in `f64` (`df64` on Apple Metal GPU, IEEE `double` on C99 CPU)
to compute displaced volume, centre of buoyancy, longitudinal metacentric radius `BM_L`, 2-DOF sinkage/trim
equilibrium, free-trim `GZ` righting-arm curves, and `@grad` reverse-mode shape optimization.

## Commands

```bash
# Generate a reference Wigley or box-barge station file
lamx hydro preset wigley -o wigley.stations.json

# Fixed-waterline volume, centre of buoyancy, BM_L, and @grad d(Volume)/d(zwl)
lamx hydro bml wigley.stations.json --zwl 0.0 --heel-deg 0.0 --json

# Coupled 2-DOF sinkage + trim equilibrium (validates target_vol < enclosed_vol)
lamx hydro eq wigley.stations.json --disp 0.078 --lcg 0.0 --kg -0.04 --json

# Free-trim GZ righting-arm curve & stability summary
lamx hydro gz wigley.stations.json --disp 0.078 --lcg 0.0 --kg -0.04 -o wigley_gz.table.json

# @grad L-BFGS-B station-beam optimization (maximizes BM_L at exact conserved displacement!)
lamx hydro opt wigley.stations.json --zwl 0.0 --check-fd -o wigley_opt.stations.json
```

## Safeguards Built In
- Clockwise station polygons are automatically normalized to counter-clockwise on load.
- `lamx hydro eq` / `gz` verifies `target_vol` against total enclosed volume before solving and checks
  Laminate `fault_bits`, eliminating silent unreachable-displacement results.
"#;

pub const HULL_GUIDE_MD: &str = r#"# Variational Bicubic B-Spline Hull CAD (`lamx hull`)

Fits intrinsically fair bicubic B-spline hulls (`lam_hydro/hull_cad.lay`) with optional triple-knot
hard/fading chines and round-bilge keel tangency, exports watertight audited `.stl` meshes, extracts
hydrostatic `.stations.json`, and bakes zero-facetization format-v2 `SDFBrick`s directly from the spline.

## Commands

```bash
# List built-in parametric hull presets (wedge, wigley, warped-planing)
lamx hull presets

# Solve a variational B-spline hull, export watertight STL + stations + direct Newton SDFBrick
lamx hull solve --preset wigley --stl wigley.stl --stations wigley.stations.json --sdf wigley.sdf
```
"#;

// ============================================================================
// 1. Hydrostatics, Equilibrium, GZ Curves, and `@grad` Optimization
// ============================================================================

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct HydroBmlResult {
    pub backend: String,
    pub volume: f64,
    pub cb: [f64; 3],
    pub bm_l: f64,
    pub waterplane_area_grad_zwl: Option<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct EquilibriumConfig {
    pub heel_deg: f64,
    pub lcg: f64,
    pub kg: f64,
    pub target_vol: f64,
    #[serde(default)]
    pub ext_pitch_moment_vol: f64,
    #[serde(default)]
    pub zwl0: f64,
    #[serde(default)]
    pub theta0: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct EquilibriumResult {
    pub backend: String,
    pub zwl: f64,
    pub trim_rad: f64,
    pub trim_deg: f64,
    pub gz: f64,
    pub enclosed_volume_capacity: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct GzSweepConfig {
    pub lcg: f64,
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
    pub avs_deg: f64,
    pub dynamic_area_m_rad: f64,
    pub n_heels: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct HydroOptConfig {
    pub zwl: f64,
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

    fn pack_hull_buffer(
        &self,
        spec: &StationsSpec,
    ) -> Result<Buffer<hydrostatics_gen::Tuple2_3>, String> {
        let packed = spec.pack_stations_8v()?;
        let elems: Vec<hydrostatics_gen::Tuple2_3> = packed
            .into_iter()
            .map(|(x, verts)| {
                let mut c = [hydrostatics_gen::Complex_F64::default(); 8];
                for (i, v) in verts.into_iter().enumerate() {
                    c[i] = hydrostatics_gen::Complex_F64 { re: v[0], im: v[1] };
                }
                hydrostatics_gen::Tuple2_3 { _1: x, _2: c }
            })
            .collect();
        self.runtime()
            .buffer_from_slice(&elems)
            .map_err(|e| e.to_string())
    }

    fn pack_hull_fixed_9(
        &self,
        spec: &StationsSpec,
    ) -> Result<[hydrostatics_gen::Tuple2_3; 9], String> {
        let fixed = spec.pack_fixed_9_stations()?;
        let mut out = [hydrostatics_gen::Tuple2_3::default(); 9];
        for (k, (x, verts)) in fixed.into_iter().enumerate() {
            let mut c = [hydrostatics_gen::Complex_F64::default(); 8];
            for (i, v) in verts.into_iter().enumerate() {
                c[i] = hydrostatics_gen::Complex_F64 { re: v[0], im: v[1] };
            }
            out[k] = hydrostatics_gen::Tuple2_3 { _1: x, _2: c };
        }
        Ok(out)
    }

    pub fn eval_bml(
        &self,
        spec: &StationsSpec,
        phi_rad: f64,
        zwl: f64,
        with_grad_zwl: bool,
    ) -> Result<HydroBmlResult, String> {
        let hull_buf = self.pack_hull_buffer(spec)?;
        if with_grad_zwl {
            let seed = hydrostatics_gen::Tuple2_18 {
                _1: 1.0,
                _2: hydrostatics_gen::Tuple2_19 {
                    _1: hydrostatics_gen::Vec3_F64 {
                        x: 0.0,
                        y: 0.0,
                        z: 0.0,
                    },
                    _2: 0.0,
                },
            };
            let (res, grad) = self
                .kernels
                .m1_hull_hydro_bml_vjp(&hull_buf, phi_rad, zwl, seed)
                .map_err(|e| e.to_string())?;
            let cb = res._2._1;
            Ok(HydroBmlResult {
                backend: self.runtime().backend().to_string(),
                volume: res._1,
                cb: [cb.x, cb.y, cb.z],
                bm_l: res._2._2,
                waterplane_area_grad_zwl: Some(grad.d_zwl),
            })
        } else {
            let res = self
                .kernels
                .m1_hull_hydro_bml(&hull_buf, phi_rad, zwl)
                .map_err(|e| e.to_string())?;
            let cb = res._2._1;
            Ok(HydroBmlResult {
                backend: self.runtime().backend().to_string(),
                volume: res._1,
                cb: [cb.x, cb.y, cb.z],
                bm_l: res._2._2,
                waterplane_area_grad_zwl: None,
            })
        }
    }

    pub fn enclosed_volume(&self, spec: &StationsSpec) -> Result<f64, String> {
        let hull_buf = self.pack_hull_buffer(spec)?;
        let (_z_min, z_max) = spec.z_bounds();
        let res = self
            .kernels
            .g2_hull_volume_cb(&hull_buf, 0.0, z_max + 1.0)
            .map_err(|e| e.to_string())?;
        Ok(res._1)
    }

    pub fn solve_equilibrium_2dof(
        &self,
        spec: &StationsSpec,
        cfg: &EquilibriumConfig,
    ) -> Result<EquilibriumResult, String> {
        if cfg.target_vol <= 0.0 {
            return Err(format!(
                "target_vol must be strictly positive (got {})",
                cfg.target_vol
            ));
        }
        let cap = self.enclosed_volume(spec)?;
        if cfg.target_vol >= 0.995 * cap {
            return Err(format!(
                "unreachable target displacement volume {:.6} >= 99.5% of total enclosed hull volume {:.6}",
                cfg.target_vol, cap
            ));
        }
        let hull_buf = self.pack_hull_buffer(spec)?;
        let out = self
            .kernels
            .m2_hull_equilibrium(
                &hull_buf,
                cfg.heel_deg.to_radians(),
                cfg.lcg,
                cfg.kg,
                cfg.target_vol,
                cfg.ext_pitch_moment_vol,
                cfg.zwl0,
                cfg.theta0,
            )
            .map_err(|e| e.to_string())?;
        Ok(EquilibriumResult {
            backend: self.runtime().backend().to_string(),
            zwl: out.x,
            trim_rad: out.y,
            trim_deg: out.y.to_degrees(),
            gz: out.z,
            enclosed_volume_capacity: cap,
        })
    }

    pub fn sweep_gz_curve(
        &self,
        spec: &StationsSpec,
        cfg: &GzSweepConfig,
    ) -> Result<(GzSummary, TableArtifact), String> {
        let cap = self.enclosed_volume(spec)?;
        if cfg.target_vol <= 0.0 || cfg.target_vol >= 0.995 * cap {
            return Err(format!(
                "target_vol {:.6} must lie in (0, {:.6})",
                cfg.target_vol,
                0.995 * cap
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
        let hull9 = self.pack_hull_fixed_9(spec)?;

        let curve_buf = self
            .kernels
            .g5_batch_2dof_eq(hull9, cfg.lcg, cfg.kg, cfg.target_vol, &heels_buf)
            .map_err(|e| e.to_string())?;
        let stats = self
            .kernels
            .g6_free_trim_stability(hull9, cfg.lcg, cfg.kg, cfg.target_vol, &heels_buf)
            .map_err(|e| e.to_string())?;

        let trim0_rad = stats._1;
        let max_gz = stats._2._1;
        let avs_rad = stats._2._2._1;
        let dyn_area = stats._2._2._2;

        let rows: Vec<Vec<f64>> = heels_deg
            .iter()
            .zip(curve_buf.as_slice().iter())
            .map(|(&hd, pt)| vec![hd, pt.x, pt.y.to_degrees(), pt.z])
            .collect();

        let mut summary_map = BTreeMap::new();
        summary_map.insert("trim0_deg".to_string(), trim0_rad.to_degrees());
        summary_map.insert("max_gz_m".to_string(), max_gz);
        summary_map.insert("avs_deg".to_string(), avs_rad.to_degrees());
        summary_map.insert("dynamic_area_m_rad".to_string(), dyn_area);

        let summary = GzSummary {
            backend: self.runtime().backend().to_string(),
            trim0_deg: trim0_rad.to_degrees(),
            max_gz_m: max_gz,
            avs_deg: avs_rad.to_degrees(),
            dynamic_area_m_rad: dyn_area,
            n_heels: n,
        };
        let table = TableArtifact {
            title: format!("{} Free-Trim GZ Curve", spec.name),
            columns: vec![
                "heel_deg".to_string(),
                "zwl_m".to_string(),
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
    /// by optimizing per-station beam multipliers `w_i` with reverse-mode `@grad` (`m1_hull_hydro_bml_vjp`).
    pub fn optimize_station_beams_bml(
        &self,
        base_spec: &StationsSpec,
        cfg: &HydroOptConfig,
    ) -> Result<(StationsSpec, HydroOptReport), String> {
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
        let base_packed = base_spec.pack_stations_8v()?;
        let ns = base_packed.len();
        if ns < 3 {
            return Err("station beam optimization requires at least 3 stations".to_string());
        }
        let base_res = self.eval_bml(base_spec, 0.0, cfg.zwl, false)?;
        let target_vol = base_res.volume;
        if target_vol <= 1e-12 {
            return Err(format!(
                "submerged volume at zwl={} is zero ({target_vol}); raise zwl above keel",
                cfg.zwl
            ));
        }

        // Helper: build scaled hull buffer for raw weights `w`, compute exact volume-normalizer `c = target_vol / V(w)`,
        // and evaluate objective `J(w) = -BM_L(c * w) + smooth_pen(w)` + exact `@grad` VJP gradient!
        let build_hull = |scales: &[f64]| -> Result<Buffer<hydrostatics_gen::Tuple2_3>, String> {
            let elems: Vec<hydrostatics_gen::Tuple2_3> = base_packed
                .iter()
                .zip(scales.iter())
                .map(|(&(x, verts), &sc)| {
                    let mut c = [hydrostatics_gen::Complex_F64::default(); 8];
                    for (k, v) in verts.into_iter().enumerate() {
                        c[k] = hydrostatics_gen::Complex_F64 {
                            re: v[0] * sc,
                            im: v[1],
                        };
                    }
                    hydrostatics_gen::Tuple2_3 { _1: x, _2: c }
                })
                .collect();
            self.runtime()
                .buffer_from_slice(&elems)
                .map_err(|e| e.to_string())
        };

        let eval_obj_and_grad = |w: &[f64]| -> Result<(f64, Vec<f64>), String> {
            // Step 1: Volume of raw `w` + gradient `dV_raw / dw_i` via `@grad`
            let raw_buf = build_hull(w)?;
            let vol_seed = hydrostatics_gen::Tuple2_18 {
                _1: 1.0,
                _2: hydrostatics_gen::Tuple2_19 {
                    _1: hydrostatics_gen::Vec3_F64::default(),
                    _2: 0.0,
                },
            };
            let (raw_out, raw_grad) = self
                .kernels
                .m1_hull_hydro_bml_vjp(&raw_buf, 0.0, cfg.zwl, vol_seed)
                .map_err(|e| e.to_string())?;
            let v_raw = raw_out._1;
            let mut dv_dw = vec![0.0; ns];
            for (i, g_st) in raw_grad.d_hull.as_slice().iter().enumerate() {
                let mut acc = 0.0;
                for (k, c_grad) in g_st._2.iter().enumerate() {
                    acc += c_grad.re * base_packed[i].1[k][0];
                }
                dv_dw[i] = acc;
            }

            // Exact volume-preserving effective beam scales: `s_i = c * w_i` where `c = target_vol / v_raw`
            let c_norm = target_vol / v_raw;
            let s_eff: Vec<f64> = w.iter().map(|&wi| c_norm * wi).collect();
            let eff_buf = build_hull(&s_eff)?;

            // Step 2: Objective `-BM_L(s_eff)` + gradient w.r.t. `s_eff` via `@grad`
            let bml_seed = hydrostatics_gen::Tuple2_18 {
                _1: 0.0,
                _2: hydrostatics_gen::Tuple2_19 {
                    _1: hydrostatics_gen::Vec3_F64::default(),
                    _2: -1.0,
                },
            };
            let (eff_out, eff_grad) = self
                .kernels
                .m1_hull_hydro_bml_vjp(&eff_buf, 0.0, cfg.zwl, bml_seed)
                .map_err(|e| e.to_string())?;
            let bml = eff_out._2._2;

            let mut dj_ds = vec![0.0; ns];
            for (i, g_st) in eff_grad.d_hull.as_slice().iter().enumerate() {
                let mut acc = 0.0;
                for (k, c_grad) in g_st._2.iter().enumerate() {
                    acc += c_grad.re * base_packed[i].1[k][0];
                }
                dj_ds[i] = acc;
            }

            // Regularization & exact box bounds evaluated on **applied** scales `s_eff[i] = c * w_i`
            // (folding gradients into `dj_ds` BEFORE quotient-rule pullback removes scale-invariance loopholes!).
            let mut reg = 0.0;
            let alpha = cfg.smoothness_weight.max(0.0);
            for i in 1..(ns - 1) {
                let d2 = s_eff[i + 1] - 2.0 * s_eff[i] + s_eff[i - 1];
                reg += 0.5 * alpha * d2 * d2;
                dj_ds[i - 1] += alpha * d2;
                dj_ds[i] -= 2.0 * alpha * d2;
                dj_ds[i + 1] += alpha * d2;
            }
            let box_pen_k = 1.0e4;
            for i in 0..ns {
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

            // Quotient-rule pullback through `s_k(w) = (target_vol / v_raw(w)) * w_k`:
            // ds_k / dw_i = c_norm * delta_{ki} - (c_norm / v_raw) * w_k * dv_dw[i]
            let dot_ws: f64 = w.iter().zip(dj_ds.iter()).map(|(wk, gk)| wk * gk).sum();
            let mut grad_w: Vec<f64> = (0..ns)
                .map(|i| c_norm * dj_ds[i] - (c_norm / v_raw) * dot_ws * dv_dw[i])
                .collect();

            // Gauge anchor `0.5 * 1.0e-2 * (v_raw / target_vol - 1)^2` fixes the neutral scale gauge `w -> c * w`.
            let gauge_k = 1.0e-2;
            let vol_ratio_err = v_raw / target_vol - 1.0;
            reg += 0.5 * gauge_k * vol_ratio_err * vol_ratio_err;
            let dg_dv = gauge_k * vol_ratio_err / target_vol;
            for i in 0..ns {
                grad_w[i] += dg_dv * dv_dw[i];
            }

            Ok((-bml + reg, grad_w))
        };

        let w0 = vec![1.0; ns];
        let fd_check = if cfg.check_fd {
            // Probe at a non-uniform point so both terms of the quotient rule are exercised
            let w_probe: Vec<f64> = (0..ns)
                .map(|i| 1.0 + 0.05 * ((i as f64) * 1.1).cos())
                .collect();
            let (_f_p, g_ana) = eval_obj_and_grad(&w_probe)?;
            Some(verify_central_fd(&w_probe, &g_ana, 5.0e-5, |wp| {
                eval_obj_and_grad(wp).map(|(obj, _)| obj)
            })?)
        } else {
            None
        };

        let bounds = vec![(cfg.min_beam_scale, cfg.max_beam_scale); ns];
        let lbfgs = lbfgs_b_minimize(&w0, &bounds, &cfg.lbfgs, eval_obj_and_grad)?;

        // Reconstruct final volume-normalized stations, projecting onto `[min_beam_scale, max_beam_scale]`
        // via monotone bisection on `s_i(c) = clamp(c * w_i, min, max)` so both exact volume conservation
        // AND applied beam-scale bounds hold strictly.
        let eval_vol_for_scales = |scales: &[f64]| -> Result<f64, String> {
            let buf = build_hull(scales)?;
            Ok(self
                .kernels
                .m1_hull_hydro_bml(&buf, 0.0, cfg.zwl)
                .map_err(|e| e.to_string())?
                ._1)
        };
        let v_raw_final = eval_vol_for_scales(&lbfgs.x)?;
        let c_final = target_vol / v_raw_final;
        let mut final_scales: Vec<f64> = lbfgs.x.iter().map(|&wi| c_final * wi).collect();
        let any_oob = final_scales
            .iter()
            .any(|&s| s < cfg.min_beam_scale - 1e-12 || s > cfg.max_beam_scale + 1e-12);
        if any_oob {
            let w_min = lbfgs
                .x
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min)
                .max(1e-12);
            let w_max = lbfgs
                .x
                .iter()
                .copied()
                .fold(0.0f64, f64::max)
                .max(1e-12);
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

        let mut opt_spec = base_spec.clone();
        opt_spec.name = format!("{}_bml_opt", base_spec.name);
        opt_spec.validate_and_normalize_ccw()?;
        for (st, &sc) in opt_spec.stations.iter_mut().zip(final_scales.iter()) {
            for v in &mut st.vertices {
                v[0] *= sc;
            }
        }
        let opt_res = self.eval_bml(&opt_spec, 0.0, cfg.zwl, false)?;
        let gain_pct = 100.0 * (opt_res.bm_l - base_res.bm_l) / base_res.bm_l.abs().max(1e-12);

        Ok((
            opt_spec,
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

    fn prepare_operators(&self, spec: &VbsHullSpec) -> Result<PreparedVbsOps, String> {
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

struct PreparedVbsOps {
    dof_idx: Buffer<i32>,
    u_knots: Buffer<f64>,
    v_knots: Buffer<f64>,
    sys_x: Buffer<f64>,
    sys_y: Buffer<f64>,
    sys_z: Buffer<f64>,
    zero_nn: Buffer<f64>,
    c_proj_w: Buffer<f64>,
    targets: Buffer<hull_cad_gen::Vec3_F64>,
    zero_ctrl: Buffer<hull_cad_gen::Vec3_F64>,
    pin_mask: [Buffer<f64>; 3],
    pin_shift: [Buffer<f64>; 3],
    l_ref: f64,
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
