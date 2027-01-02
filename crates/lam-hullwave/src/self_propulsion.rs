//! Differentiable ITTC-78 hull self-propulsion operating-point solver, Hough-Ordway 3D
//! actuator-disk wake sampler & thrust/torque injector, and closed-loop PI RPM governor
//! (`lam_hullwave/self_propulsion.lay`).

use std::collections::BTreeMap;

use lam_artifacts::TableArtifact;
use lam_rt::Runtime;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::propeller::PropCurveFit;
use crate::self_propulsion_gen as sp;

/// One ship speed point on a bare-hull resistance & hull-propeller interaction table.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, JsonSchema)]
pub struct SelfPropSpeedInput {
    pub u_ship: f64,
    pub r_bare: f64,
    #[serde(default = "default_wake_frac")]
    pub wake_frac: f64,
    #[serde(default = "default_thrust_ded")]
    pub thrust_ded: f64,
    #[serde(default = "default_eta_r")]
    pub eta_r: f64,
    #[serde(default)]
    pub sfc: f64,
}

fn default_wake_frac() -> f64 {
    0.12
}
fn default_thrust_ded() -> f64 {
    0.08
}
fn default_eta_r() -> f64 {
    1.01
}

/// Quadratic open-water FPP curve `KT(J) = kt0 + kt1*J + kt2*J^2`, `10KQ(J) = kq0 + kq1*J + kq2*J^2`.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, JsonSchema)]
pub struct PropQuadraticCurve {
    pub d_prop: f64,
    #[serde(default = "default_rho")]
    pub rho: f64,
    pub kt0: f64,
    pub kt1: f64,
    pub kt2: f64,
    pub kq0: f64,
    pub kq1: f64,
    pub kq2: f64,
    #[serde(default = "default_eta_shaft")]
    pub eta_shaft: f64,
}

fn default_rho() -> f64 {
    1000.0
}
fn default_eta_shaft() -> f64 {
    0.98
}

impl PropQuadraticCurve {
    /// Reference Wageningen B4-70 (`P/D = 1.0`) quadratic open-water curve scaled to `d_prop` [m].
    pub fn wageningen_b4_70(d_prop: f64, rho: f64) -> Self {
        Self {
            d_prop,
            rho,
            kt0: 0.455,
            kt1: -0.340,
            kt2: -0.095,
            kq0: 0.650,
            kq1: -0.360,
            kq2: -0.145,
            eta_shaft: 0.98,
        }
    }

    /// Reconstructs a [`PropQuadraticCurve`] from a propeller open-water `TableArtifact`
    /// (either pre-fitted summary coefficients or a generic `sweep` over `prop.eval`).
    pub fn from_prop_table(tbl: &TableArtifact) -> Result<Self, String> {
        Self::from_prop_table_with_defaults(tbl, 0.25, 1025.0)
    }

    /// Reconstructs a [`PropQuadraticCurve`] from a propeller open-water `TableArtifact`,
    /// falling back to `default_diam_m` and `default_rho` when the table does not carry them.
    pub fn from_prop_table_with_defaults(
        tbl: &TableArtifact,
        default_diam_m: f64,
        default_rho: f64,
    ) -> Result<Self, String> {
        if tbl.summary.contains_key("kt0") && tbl.summary.contains_key("kq0") {
            let get = |k: &str| -> Result<f64, String> {
                tbl.summary
                    .get(k)
                    .copied()
                    .ok_or_else(|| format!("propeller table `{}` missing summary key `{k}`", tbl.title))
            };
            return Ok(Self {
                d_prop: tbl.summary.get("d_prop").copied().unwrap_or(default_diam_m),
                rho: tbl.summary.get("rho").copied().unwrap_or(default_rho),
                kt0: get("kt0")?,
                kt1: get("kt1")?,
                kt2: get("kt2")?,
                kq0: get("kq0")?,
                kq1: get("kq1")?,
                kq2: get("kq2")?,
                eta_shaft: tbl.summary.get("eta_shaft").copied().unwrap_or(0.98),
            });
        }
        // Fallback for generic `sweep` tables produced by sweeping `prop.eval` over `j_adv`:
        // fit quadratic K_T(J) and 10*K_Q(J) directly from table columns.
        // (`SpPropCurve.kq0..2` represent `10 * K_Q(J)` to match `self_propulsion.lay`.)
        let (_, j_vals) = tbl
            .column_values("j_adv")
            .or_else(|| tbl.column_values("j"))
            .ok_or_else(|| format!("propeller table `{}` has no `j_adv` or `j` column", tbl.title))?;
        let (_, kt_vals) = tbl
            .column_values("kt")
            .or_else(|| tbl.column_values("k_t"))
            .ok_or_else(|| format!("propeller table `{}` has no `kt` column", tbl.title))?;
        let (kq_name, kq_raw) = tbl
            .column_values("kq10")
            .or_else(|| tbl.column_values("ten_kq"))
            .or_else(|| tbl.column_values("kq"))
            .or_else(|| tbl.column_values("k_q"))
            .ok_or_else(|| format!("propeller table `{}` has no `kq10` or `kq` column", tbl.title))?;
        let kq10_vals: Vec<f64> = if kq_name == "kq" || kq_name == "k_q" {
            kq_raw.into_iter().map(|v| v * 10.0).collect()
        } else {
            kq_raw
        };
        let (kt0, kt1, kt2) = fit_quadratic_ls(&j_vals, &kt_vals)?;
        let (kq0, kq1, kq2) = fit_quadratic_ls(&j_vals, &kq10_vals)?;
        let first_finite_pos = |col: &str| {
            tbl.column_values(col)
                .and_then(|(_, vals)| vals.into_iter().find(|v| v.is_finite() && *v > 0.0))
        };
        let d_prop = tbl
            .summary
            .get("d_prop")
            .copied()
            .filter(|v| v.is_finite() && *v > 0.0)
            .or_else(|| first_finite_pos("diam_m"))
            .or_else(|| first_finite_pos("d_prop"))
            .unwrap_or(default_diam_m);
        let rho = tbl
            .summary
            .get("rho")
            .copied()
            .filter(|v| v.is_finite() && *v > 0.0)
            .or_else(|| first_finite_pos("rho"))
            .unwrap_or(default_rho);
        Ok(Self {
            d_prop,
            rho,
            kt0,
            kt1,
            kt2,
            kq0,
            kq1,
            kq2,
            eta_shaft: tbl.summary.get("eta_shaft").copied().unwrap_or(0.98),
        })
    }

    pub(crate) fn to_raw(self) -> sp::SpPropCurve {
        sp::SpPropCurve {
            dProp: self.d_prop,
            rho: self.rho,
            kt0: self.kt0,
            kt1: self.kt1,
            kt2: self.kt2,
            kq0: self.kq0,
            kq1: self.kq1,
            kq2: self.kq2,
            etaShaft: self.eta_shaft,
        }
    }
}

fn fit_quadratic_ls(xs: &[f64], ys: &[f64]) -> Result<(f64, f64, f64), String> {
    if xs.len() < 3 || xs.len() != ys.len() {
        return Err(format!(
            "need at least 3 (J, K) points to fit quadratic propeller curve (got {})",
            xs.len()
        ));
    }
    if xs.iter().any(|v| !v.is_finite()) || ys.iter().any(|v| !v.is_finite()) {
        return Err("non-finite (J, K) values when fitting quadratic propeller curve".to_string());
    }
    let mut uniq: Vec<f64> = Vec::new();
    for &x in xs {
        if !uniq.iter().any(|u| (u - x).abs() <= 1.0e-12) {
            uniq.push(x);
        }
    }
    if uniq.len() < 3 {
        return Err(format!(
            "need at least 3 distinct J values to fit quadratic propeller curve (got {})",
            uniq.len()
        ));
    }
    // Center x around its mean for better normal-equation conditioning.
    let x_mean = xs.iter().sum::<f64>() / (xs.len() as f64);
    let mut a = [[0.0_f64; 3]; 3];
    let mut b = [0.0_f64; 3];
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        let u = x - x_mean;
        let p = [1.0, u, u * u];
        for r in 0..3 {
            b[r] += p[r] * y;
            for c in 0..3 {
                a[r][c] += p[r] * p[c];
            }
        }
    }
    // 3x3 Gaussian elimination with partial pivoting
    let mut aug = [[0.0_f64; 4]; 3];
    for r in 0..3 {
        for c in 0..3 {
            aug[r][c] = a[r][c];
        }
        aug[r][3] = b[r];
    }
    for col in 0..3 {
        let mut piv = col;
        for r in (col + 1)..3 {
            if aug[r][col].abs() > aug[piv][col].abs() {
                piv = r;
            }
        }
        aug.swap(col, piv);
        let d = aug[col][col];
        if !d.is_finite() || d.abs() < 1.0e-12 {
            return Err("ill-conditioned normal equations fitting quadratic propeller curve".to_string());
        }
        for c in col..4 {
            aug[col][c] /= d;
        }
        for r in 0..3 {
            if r == col {
                continue;
            }
            let f = aug[r][col];
            for c in col..4 {
                aug[r][c] -= f * aug[col][c];
            }
        }
    }
    // Uncenter: a0 + a1*(x - m) + a2*(x - m)^2
    let (a0, a1, a2) = (aug[0][3], aug[1][3], aug[2][3]);
    let c0 = a0 - a1 * x_mean + a2 * x_mean * x_mean;
    let c1 = a1 - 2.0 * a2 * x_mean;
    let c2 = a2;
    if !c0.is_finite() || !c1.is_finite() || !c2.is_finite() {
        return Err("non-finite quadratic propeller curve coefficients".to_string());
    }
    Ok((c0, c1, c2))
}

impl From<PropCurveFit> for PropQuadraticCurve {
    fn from(f: PropCurveFit) -> Self {
        Self {
            d_prop: f.d_prop,
            rho: f.rho,
            kt0: f.kt0,
            kt1: f.kt1,
            kt2: f.kt2,
            kq0: f.kq0,
            kq1: f.kq1,
            kq2: f.kq2,
            eta_shaft: f.eta_shaft,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct SelfPropPointResult {
    pub u_ship_mps: f64,
    pub n_rps: f64,
    pub n_rpm: f64,
    pub va_mps: f64,
    pub j_adv: f64,
    pub kt: f64,
    pub kq10: f64,
    pub thrust_n: f64,
    pub torque_nm: f64,
    pub pe_w: f64,
    pub pd_w: f64,
    pub pb_w: f64,
    pub eta_o: f64,
    pub eta_h: f64,
    pub eta_d: f64,
    pub ct_loading: f64,
    pub u_ind_axial_mps: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct SelfPropSummary {
    pub backend: String,
    pub n_speeds: usize,
    pub max_rpm: f64,
    pub max_pb_w: f64,
    pub peak_eta_d: f64,
}

pub struct SelfPropulsionSolver {
    kernels: sp::SelfPropulsionKernels,
}

impl SelfPropulsionSolver {
    pub fn new(rt: &Runtime) -> Result<Self, String> {
        let kernels = sp::SelfPropulsionKernels::new(rt).map_err(|e| e.to_string())?;
        Ok(Self { kernels })
    }

    pub fn runtime(&self) -> &Runtime {
        self.kernels.runtime()
    }

    /// Converts a hull resistance sweep [`TableArtifact`] (`u_mps`/`speed_mps`/`speed`/`u_inf`,
    /// `r_total_n`/`total_drag_n`/`r_wave_n`/`wave_drag_n`/`mean_fx_n`) into speed inputs.
    pub fn speeds_from_resistance_table(
        polar: &TableArtifact,
        wake_frac: f64,
        thrust_ded: f64,
        eta_r: f64,
        sfc: f64,
    ) -> Result<Vec<SelfPropSpeedInput>, String> {
        let (_, u_vals) = polar
            .column_values("u_mps")
            .or_else(|| polar.column_values("speed_mps"))
            .or_else(|| polar.column_values("speed"))
            .or_else(|| polar.column_values("u_inf"))
            .ok_or_else(|| format!("polar table `{}` has no `u_mps` or `speed` column", polar.title))?;
        let (_, r_vals) = polar
            .column_values("r_total_n")
            .or_else(|| polar.column_values("total_drag_n"))
            .or_else(|| polar.column_values("r_wave_n"))
            .or_else(|| polar.column_values("wave_drag_n"))
            .or_else(|| polar.column_values("r_bare_n"))
            .or_else(|| polar.column_values("mean_fx_n"))
            .or_else(|| polar.column_values("final_fx_n"))
            .ok_or_else(|| {
                format!(
                    "polar table `{}` has no `r_total_n`, `total_drag_n`, `r_wave_n`, `wave_drag_n`, or `mean_fx_n` column",
                    polar.title
                )
            })?;

        let mut out = Vec::with_capacity(u_vals.len());
        for (i, (u_ship, r_bare)) in u_vals.into_iter().zip(r_vals).enumerate() {
            if !u_ship.is_finite() || u_ship <= 0.0 {
                return Err(format!(
                    "polar table `{}` row {i} has non-positive/non-finite speed ({u_ship})",
                    polar.title
                ));
            }
            if !r_bare.is_finite() {
                return Err(format!(
                    "polar table `{}` row {i} has non-finite resistance ({r_bare})",
                    polar.title
                ));
            }
            out.push(SelfPropSpeedInput {
                u_ship,
                r_bare: r_bare.max(1.0e-4),
                wake_frac,
                thrust_ded,
                eta_r,
                sfc,
            });
        }
        Ok(out)
    }

    fn validate_prop_curve(prop: PropQuadraticCurve) -> Result<(), String> {
        if !prop.rho.is_finite() || prop.rho <= 0.0 {
            return Err(format!("PropQuadraticCurve.rho must be finite and > 0 (got {})", prop.rho));
        }
        if !prop.d_prop.is_finite() || prop.d_prop <= 0.0 {
            return Err(format!(
                "PropQuadraticCurve.d_prop must be finite and > 0 (got {})",
                prop.d_prop
            ));
        }
        if !prop.eta_shaft.is_finite() || prop.eta_shaft <= 0.0 {
            return Err(format!(
                "PropQuadraticCurve.eta_shaft must be finite and > 0 (got {})",
                prop.eta_shaft
            ));
        }
        Ok(())
    }

    /// Solves exact nonlinear ITTC-78 self-propulsion operating points across `speeds`.
    pub fn solve_operating_points(
        &self,
        speeds: &[SelfPropSpeedInput],
        prop: PropQuadraticCurve,
    ) -> Result<(SelfPropSummary, Vec<SelfPropPointResult>, TableArtifact), String> {
        if speeds.is_empty() {
            return Err("solve_operating_points requires at least one speed point".to_string());
        }
        Self::validate_prop_curve(prop)?;
        let rt = self.runtime();
        let raw_speeds: Vec<sp::SpHullSpeed> = speeds
            .iter()
            .map(|s| sp::SpHullSpeed {
                uShip: s.u_ship,
                rBare: s.r_bare,
                wakeFrac: s.wake_frac,
                thrustDed: s.thrust_ded,
                etaR: s.eta_r,
                sfc: s.sfc,
            })
            .collect();
        let sp_buf = rt.buffer_from_slice(&raw_speeds).map_err(|e| e.to_string())?;
        let out_buf = self
            .kernels
            .sp_operating_point_f64(&sp_buf, prop.to_raw())
            .map_err(|e| e.to_string())?;

        let mut pts = Vec::with_capacity(speeds.len());
        let mut rows = Vec::with_capacity(speeds.len());
        let mut max_rpm = 0.0f64;
        let mut max_pb = 0.0f64;
        let mut peak_eta_d = 0.0f64;

        for o in out_buf.as_slice() {
            let rpm = o.nRps * 60.0;
            max_rpm = max_rpm.max(rpm);
            max_pb = max_pb.max(o.pbW);
            peak_eta_d = peak_eta_d.max(o.etaD);
            let p = SelfPropPointResult {
                u_ship_mps: o.uShip,
                n_rps: o.nRps,
                n_rpm: rpm,
                va_mps: o.va,
                j_adv: o.jAdv,
                kt: o.kt,
                kq10: o.kq10,
                thrust_n: o.thrustN,
                torque_nm: o.torqueNm,
                pe_w: o.peW,
                pd_w: o.pdW,
                pb_w: o.pbW,
                eta_o: o.etaO,
                eta_h: o.etaH,
                eta_d: o.etaD,
                ct_loading: o.ctLoading,
                u_ind_axial_mps: o.uIndAxial,
            };
            rows.push(vec![
                p.u_ship_mps,
                p.n_rps,
                p.n_rpm,
                p.j_adv,
                p.kt,
                p.kq10,
                p.thrust_n,
                p.torque_nm,
                p.pe_w,
                p.pd_w,
                p.pb_w,
                p.eta_o,
                p.eta_h,
                p.eta_d,
                p.u_ind_axial_mps,
            ]);
            pts.push(p);
        }

        let mut summary_map = BTreeMap::new();
        summary_map.insert("max_rpm".to_string(), max_rpm);
        summary_map.insert("max_pb_w".to_string(), max_pb);
        summary_map.insert("peak_eta_d".to_string(), peak_eta_d);

        let summary = SelfPropSummary {
            backend: rt.backend().to_string(),
            n_speeds: speeds.len(),
            max_rpm,
            max_pb_w: max_pb,
            peak_eta_d,
        };
        let table = TableArtifact {
            title: "ITTC-78 Self-Propulsion Operating Curve".to_string(),
            columns: vec![
                "u_ship_mps".to_string(),
                "n_rps".to_string(),
                "n_rpm".to_string(),
                "j_adv".to_string(),
                "kt".to_string(),
                "kq10".to_string(),
                "thrust_n".to_string(),
                "torque_nm".to_string(),
                "pe_w".to_string(),
                "pd_w".to_string(),
                "pb_w".to_string(),
                "eta_o".to_string(),
                "eta_h".to_string(),
                "eta_d".to_string(),
                "u_ind_axial_mps".to_string(),
            ],
            units: vec![
                "m/s".to_string(),
                "rev/s".to_string(),
                "rpm".to_string(),
                "-".to_string(),
                "-".to_string(),
                "-".to_string(),
                "N".to_string(),
                "N*m".to_string(),
                "W".to_string(),
                "W".to_string(),
                "W".to_string(),
                "-".to_string(),
                "-".to_string(),
                "-".to_string(),
                "m/s".to_string(),
            ],
            rows,
            summary: summary_map,
        };
        Ok((summary, pts, table))
    }

    /// Evaluates `@grad` VJP of total delivered power `sum_i P_D[i]` wrt bare-hull resistances `R_bare[i]` and `prop.kt0`.
    pub fn eval_delivered_power_vjp(
        &self,
        speeds: &[SelfPropSpeedInput],
        prop: PropQuadraticCurve,
    ) -> Result<(f64, Vec<f64>, f64), String> {
        if speeds.is_empty() {
            return Err("eval_delivered_power_vjp requires at least one speed point".to_string());
        }
        Self::validate_prop_curve(prop)?;
        let rt = self.runtime();
        let raw_speeds: Vec<sp::SpHullSpeed> = speeds
            .iter()
            .map(|s| sp::SpHullSpeed {
                uShip: s.u_ship,
                rBare: s.r_bare,
                wakeFrac: s.wake_frac,
                thrustDed: s.thrust_ded,
                etaR: s.eta_r,
                sfc: s.sfc,
            })
            .collect();
        let sp_buf = rt.buffer_from_slice(&raw_speeds).map_err(|e| e.to_string())?;
        let mut seed_vec = vec![sp::SpOperatingPoint::default(); speeds.len()];
        for s in &mut seed_vec {
            s.pdW = 1.0;
        }
        let seed_buf = rt.buffer_from_slice(&seed_vec).map_err(|e| e.to_string())?;
        let (out, grad) = self
            .kernels
            .sp_operating_point_f64_vjp(&sp_buf, prop.to_raw(), &seed_buf)
            .map_err(|e| e.to_string())?;

        let sum_pd: f64 = out.as_slice().iter().map(|o| o.pdW).sum();
        let d_rbare: Vec<f64> = grad.d_speeds.as_slice().iter().map(|g| g.rBare).collect();
        Ok((sum_pd, d_rbare, grad.d_prop.kt0))
    }

    /// Raw kernel handle for 3D actuator-disk sampling/injection and PI governor FSI loops.
    pub fn raw_kernels(&self) -> &sp::SelfPropulsionKernels {
        &self.kernels
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_prop_table_preserves_kq10_scale_diam_and_rho() {
        let truth = PropQuadraticCurve::wageningen_b4_70(0.42, 1000.0);
        let js = [0.4, 0.6, 0.8, 1.0, 1.2];
        let rows: Vec<Vec<f64>> = js
            .iter()
            .map(|&j| {
                let kt = truth.kt0 + truth.kt1 * j + truth.kt2 * j * j;
                let kq10 = truth.kq0 + truth.kq1 * j + truth.kq2 * j * j;
                vec![j, kt, kq10, 0.42, 1000.0]
            })
            .collect();
        let tbl = TableArtifact {
            title: "prop.eval sweep".to_string(),
            columns: vec![
                "j_adv".into(),
                "kt".into(),
                "kq10".into(),
                "diam_m".into(),
                "rho".into(),
            ],
            units: vec![],
            rows,
            summary: BTreeMap::new(),
        };
        let fit = PropQuadraticCurve::from_prop_table(&tbl).unwrap();
        assert!((fit.d_prop - 0.42).abs() < 1e-12);
        assert!((fit.rho - 1000.0).abs() < 1e-12);
        assert!((fit.kt0 - truth.kt0).abs() < 1e-10);
        assert!((fit.kt1 - truth.kt1).abs() < 1e-10);
        assert!((fit.kt2 - truth.kt2).abs() < 1e-10);
        assert!((fit.kq0 - truth.kq0).abs() < 1e-10);
        assert!((fit.kq1 - truth.kq1).abs() < 1e-10);
        assert!((fit.kq2 - truth.kq2).abs() < 1e-10);

        // Also verify unscaled `kq` column is multiplied by 10.0 to match `10 * K_Q`.
        let rows_kq: Vec<Vec<f64>> = js
            .iter()
            .map(|&j| {
                let kt = truth.kt0 + truth.kt1 * j + truth.kt2 * j * j;
                let kq = 0.1 * (truth.kq0 + truth.kq1 * j + truth.kq2 * j * j);
                vec![j, kt, kq]
            })
            .collect();
        let tbl_kq = TableArtifact {
            title: "prop kq".to_string(),
            columns: vec!["j_adv".into(), "kt".into(), "kq".into()],
            units: vec![],
            rows: rows_kq,
            summary: BTreeMap::new(),
        };
        let fit_kq = PropQuadraticCurve::from_prop_table_with_defaults(&tbl_kq, 0.35, 1020.0).unwrap();
        assert!((fit_kq.d_prop - 0.35).abs() < 1e-12);
        assert!((fit_kq.rho - 1020.0).abs() < 1e-12);
        assert!((fit_kq.kq0 - truth.kq0).abs() < 1e-10);
    }

    #[test]
    fn from_prop_table_and_speeds_reject_bad_inputs() {
        // Non-finite values must error rather than return NaN coefficients.
        assert!(fit_quadratic_ls(&[0.5, 0.8, 1.1], &[0.3, f64::NAN, 0.1]).is_err());
        // Fewer than 3 distinct J values must error.
        assert!(fit_quadratic_ls(&[0.5, 0.5, 1.0], &[0.3, 0.3, 0.1]).is_err());

        // Missing speed column must NOT silently fall back to column 0.
        let bad_res = TableArtifact {
            title: "demihull sweep".to_string(),
            columns: vec!["demihull_offset".into(), "total_drag_n".into()],
            units: vec![],
            rows: vec![vec![0.5, 10.0], vec![0.8, 9.5]],
            summary: BTreeMap::new(),
        };
        assert!(
            SelfPropulsionSolver::speeds_from_resistance_table(&bad_res, 0.1, 0.1, 1.0, 0.0)
                .is_err()
        );
    }
}
