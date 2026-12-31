//! Input Uncertainty Quantification (LHS + `@grad` sensitivity) & Experimental Uncertainty (`E_1`).
//!
//! Native Rust port of `scripts/vv_uq_ensemble.py` (Oberkampf & Trucano 2002, SAND2002-0529
//! §§2.2.3, 4.4-4.7; ASME V&V 20-2009):
//! - Stratified Latin Hypercube Sampling (LHS) over normal, uniform, and lognormal input
//!   distributions (pure Rust, zero external RNG/stats crates).
//! - Reverse-mode `@grad` sensitivity ranking (first-order variance shares `S_i`) cross-checked
//!   against central finite differences and paired with nonlinear LHS Spearman rank correlations.
//! - Standardized `experimental_uncertainty` (`E_1`) validator & loader for
//!   `validation/literature/*.json`.
//! - ASME V&V 20 combined validation uncertainty `U_val = sqrt(U_input^2 + U_E1^2 + U_E4^2)`.
//! - Two live C99 / Apple Metal GPU + `@grad` validation UQ benchmarks:
//!   1. `jbc_self_prop`: Tokyo 2015 JBC Case 1.5a self-propulsion (`sp_operating_point_f64` + VJP).
//!   2. `journee_strip`: Journée (1992) TU Delft Wigley Model IV head waves near pitch resonance
//!      (`strip_hydrostatics_f64` + `strip_rao_6dof_f64` + chained VJPs).

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::path::Path;
use std::time::Instant;

use lam_hullwave::{SelfPropulsionSolver, self_propulsion_gen as sp};
use lam_rt::{Backend, Runtime};
use lam_seakeeping::{StripSeakeepingSolver, seakeeping_strip_gen as sg};
use serde_json::{Map, Value, json};

use crate::vv_metrics::norm_ppf;
use crate::{CheckLine, ValidateOptions, load_json, max_or_nan, polyfit_quad, round_dp, trapz};

pub const DEFAULT_SAMPLES: usize = 64;
pub const DEFAULT_SEED: u64 = 2026;

// ============================================================================
// 1. Deterministic PRNG (SplitMix64 + Xoshiro256++) & Statistical Primitives
// ============================================================================

struct Rng {
    s: [u64; 4],
}

impl Rng {
    fn from_seed(mut seed: u64) -> Self {
        let mut next_sm64 = || {
            seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        Self {
            s: [next_sm64(), next_sm64(), next_sm64(), next_sm64()],
        }
    }

    fn next_u64(&mut self) -> u64 {
        let result = (self.s[0].wrapping_add(self.s[3]))
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// Uniform `f64` in `[0, 1)`.
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Uniform `usize` in `0..bound` using unbiased modulo-rejection sampling.
    fn gen_range(&mut self, bound: usize) -> usize {
        debug_assert!(bound > 0);
        let b = bound as u64;
        let zone = u64::MAX - (u64::MAX % b);
        loop {
            let v = self.next_u64();
            if v < zone {
                return (v % b) as usize;
            }
        }
    }

    fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.gen_range(i + 1);
            slice.swap(i, j);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputDist {
    Normal,
    Uniform,
    Lognormal,
}

impl InputDist {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::Uniform => "uniform",
            Self::Lognormal => "lognormal",
        }
    }
}

/// Uncertain simulation input parameter for LHS & `@grad` sensitivity propagation.
///
/// Supported distributions:
/// - `Normal`:    `p1 = mean`, `p2 = 1-sigma std (> 0)`
/// - `Uniform`:   `p1 = low`,  `p2 = high (> low)`
/// - `Lognormal`: `p1 = mean (> 0)`, `p2 = cv = std/mean (> 0)`
#[derive(Clone, Debug)]
pub struct InputParam {
    pub name: String,
    pub dist: InputDist,
    pub p1: f64,
    pub p2: f64,
    pub units: String,
    pub source_note: String,
}

impl InputParam {
    pub fn new(
        name: impl Into<String>,
        dist: InputDist,
        p1: f64,
        p2: f64,
        units: impl Into<String>,
        source_note: impl Into<String>,
    ) -> Result<Self, String> {
        let name = name.into();
        if !(p1.is_finite() && p2.is_finite()) {
            return Err(format!(
                "Parameters must be finite for {name}, got ({p1}, {p2})"
            ));
        }
        match dist {
            InputDist::Normal if p2 <= 0.0 => {
                return Err(format!("Normal std must be > 0 for {name}, got {p2}"));
            }
            InputDist::Uniform if p2 <= p1 => {
                return Err(format!(
                    "Uniform high must exceed low for {name}: [{p1}, {p2}]"
                ));
            }
            InputDist::Lognormal if p1 <= 0.0 || p2 <= 0.0 => {
                return Err(format!("Lognormal mean and cv must be > 0 for {name}"));
            }
            _ => {}
        }
        Ok(Self {
            name,
            dist,
            p1,
            p2,
            units: units.into(),
            source_note: source_note.into(),
        })
    }

    pub fn nominal(&self) -> f64 {
        match self.dist {
            InputDist::Uniform => 0.5 * (self.p1 + self.p2),
            InputDist::Normal | InputDist::Lognormal => self.p1,
        }
    }

    pub fn std(&self) -> f64 {
        match self.dist {
            InputDist::Normal => self.p2,
            InputDist::Uniform => (self.p2 - self.p1) / 12.0_f64.sqrt(),
            InputDist::Lognormal => self.p1 * self.p2,
        }
    }

    pub fn transform_u(&self, u: &[f64]) -> Result<Vec<f64>, String> {
        let mut out = Vec::with_capacity(u.len());
        for &uv in u {
            let uc = uv.clamp(1e-12, 1.0 - 1e-12);
            let val = match self.dist {
                InputDist::Uniform => self.p1 + (self.p2 - self.p1) * uc,
                InputDist::Normal => self.p1 + self.p2 * norm_ppf(uc)?,
                InputDist::Lognormal => {
                    let z = norm_ppf(uc)?;
                    let sigma_ln = (1.0 + self.p2 * self.p2).ln().sqrt();
                    let mu_ln = self.p1.ln() - 0.5 * sigma_ln * sigma_ln;
                    (mu_ln + sigma_ln * z).exp()
                }
            };
            out.push(val);
        }
        Ok(out)
    }

    pub fn to_json(&self) -> Value {
        json!({
            "name": self.name,
            "dist": self.dist.as_str(),
            "nominal": self.nominal(),
            "std": round_dp(self.std(), 6),
            "p1": self.p1,
            "p2": self.p2,
            "units": self.units,
            "source_note": self.source_note,
        })
    }
}

/// Generate a stratified `(n_samples, params.len())` Latin Hypercube design matrix (row-major).
pub fn latin_hypercube_sample(
    params: &[InputParam],
    n_samples: usize,
    seed: u64,
) -> Result<Vec<Vec<f64>>, String> {
    if n_samples < 2 {
        return Err(format!("LHS requires n_samples >= 2, got {n_samples}"));
    }
    let d = params.len();
    if d == 0 {
        return Err("LHS requires at least one InputParam".to_string());
    }
    let mut rng = Rng::from_seed(seed);
    let mut rows = vec![vec![0.0_f64; d]; n_samples];
    for (j, param) in params.iter().enumerate() {
        let mut u: Vec<f64> = (0..n_samples)
            .map(|k| ((k as f64) + rng.next_f64()) / (n_samples as f64))
            .collect();
        rng.shuffle(&mut u);
        let col = param.transform_u(&u)?;
        for (i, &v) in col.iter().enumerate() {
            rows[i][j] = v;
        }
    }
    Ok(rows)
}

fn average_ranks(vals: &[f64]) -> Vec<f64> {
    let n = vals.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| vals[a].total_cmp(&vals[b]));
    let mut ranks = vec![0.0_f64; n];
    let mut i = 0;
    while i < n {
        let mut j = i;
        while j + 1 < n && vals[order[j + 1]] == vals[order[i]] {
            j += 1;
        }
        let avg_rank = 0.5 * ((i + j) as f64) + 1.0;
        for &idx in &order[i..=j] {
            ranks[idx] = avg_rank;
        }
        i = j + 1;
    }
    ranks
}

pub fn spearman_rank_corr(x: &[f64], y: &[f64]) -> f64 {
    if x.len() != y.len() || x.is_empty() {
        return 0.0;
    }
    let rx = average_ranks(x);
    let ry = average_ranks(y);
    let n = x.len() as f64;
    let mx = rx.iter().sum::<f64>() / n;
    let my = ry.iter().sum::<f64>() / n;
    let mut num = 0.0;
    let mut dx2 = 0.0;
    let mut dy2 = 0.0;
    for (&a, &b) in rx.iter().zip(ry.iter()) {
        let da = a - mx;
        let db = b - my;
        num += da * db;
        dx2 += da * da;
        dy2 += db * db;
    }
    let denom = (dx2 * dy2).sqrt();
    if denom <= 1e-30 {
        0.0
    } else {
        num / denom
    }
}

#[derive(Clone, Debug)]
pub struct EnsembleSummary {
    pub n: usize,
    pub mean: f64,
    pub std: f64,
    pub median: f64,
    pub q025: f64,
    pub q975: f64,
    pub ci95_half: f64,
    pub ci95_norm_half: f64,
    pub mean_se: f64,
    pub min: f64,
    pub max: f64,
}

impl EnsembleSummary {
    pub fn to_json(&self) -> Value {
        json!({
            "n": self.n,
            "mean": self.mean,
            "std": self.std,
            "median": self.median,
            "q025": self.q025,
            "q975": self.q975,
            "ci95_half": self.ci95_half,
            "ci95_norm_half": self.ci95_norm_half,
            "mean_se": self.mean_se,
            "min": self.min,
            "max": self.max,
        })
    }
}

fn sorted_quantile(sorted: &[f64], q: f64) -> f64 {
    let m = sorted.len();
    let pos = q * ((m - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(m - 1);
    let frac = pos - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

pub fn summarize_ensemble(values: &[f64]) -> Result<EnsembleSummary, String> {
    if values.len() < 2 {
        return Err("summarize_ensemble requires at least 2 finite values".to_string());
    }
    if !values.iter().all(|v| v.is_finite()) {
        return Err("summarize_ensemble encountered non-finite values".to_string());
    }
    let n = values.len();
    let nf = n as f64;
    let mean = values.iter().sum::<f64>() / nf;
    let var = values.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / ((n - 1) as f64);
    let std = var.max(0.0).sqrt();
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let median = sorted_quantile(&sorted, 0.5);
    let q025 = sorted_quantile(&sorted, 0.025);
    let q975 = sorted_quantile(&sorted, 0.975);
    let ci95_half = 0.5 * (q975 - q025);
    Ok(EnsembleSummary {
        n,
        mean,
        std,
        median,
        q025,
        q975,
        ci95_half,
        ci95_norm_half: 1.96 * std,
        mean_se: std / nf.sqrt(),
        min: sorted[0],
        max: sorted[n - 1],
    })
}

#[derive(Clone, Debug)]
pub struct SensitivityRank {
    pub param: String,
    pub units: String,
    pub grad: f64,
    pub param_std: f64,
    pub sigma_contrib: f64,
    pub var_share: f64,
    pub first_order_total_std: f64,
    pub spearman_rho: Option<f64>,
}

impl SensitivityRank {
    pub fn to_json(&self) -> Value {
        let mut obj = Map::new();
        obj.insert("param".to_string(), json!(self.param));
        obj.insert("units".to_string(), json!(self.units));
        obj.insert("grad".to_string(), json!(self.grad));
        obj.insert("param_std".to_string(), json!(self.param_std));
        obj.insert("sigma_contrib".to_string(), json!(self.sigma_contrib));
        if let Some(rho) = self.spearman_rho {
            obj.insert("spearman_rho".to_string(), json!(rho));
        }
        obj.insert("var_share".to_string(), json!(self.var_share));
        obj.insert(
            "first_order_total_std".to_string(),
            json!(self.first_order_total_std),
        );
        Value::Object(obj)
    }
}

/// Rank input parameters by first-order variance share `S_i = (dy/dx_i * sigma_i)^2 / sum_j V_j`.
pub fn rank_sensitivities_first_order(
    grads: &BTreeMap<String, f64>,
    params: &[InputParam],
    lhs_matrix: Option<&[Vec<f64>]>,
    y_samples: Option<&[f64]>,
) -> Vec<SensitivityRank> {
    let mut items = Vec::with_capacity(params.len());
    let mut total_var = 0.0;
    for (j, p) in params.iter().enumerate() {
        let g = grads.get(&p.name).copied().unwrap_or(0.0);
        let sig_c = g.abs() * p.std();
        let v_i = sig_c * sig_c;
        total_var += v_i;
        let rho = match (lhs_matrix, y_samples) {
            (Some(mat), Some(ys)) if mat.len() == ys.len() && mat.iter().all(|r| r.len() > j) => {
                let col: Vec<f64> = mat.iter().map(|r| r[j]).collect();
                Some(round_dp(spearman_rank_corr(&col, ys), 4))
            }
            _ => None,
        };
        items.push((p, g, sig_c, v_i, rho));
    }
    let total_std = total_var.sqrt();
    let mut ranked: Vec<SensitivityRank> = items
        .into_iter()
        .map(|(p, g, sig_c, v_i, rho)| {
            let share = if !total_var.is_finite() || !v_i.is_finite() {
                f64::NAN
            } else if total_var > 1e-30 {
                round_dp(v_i / total_var, 5)
            } else {
                0.0
            };
            SensitivityRank {
                param: p.name.clone(),
                units: p.units.clone(),
                grad: g,
                param_std: p.std(),
                sigma_contrib: sig_c,
                var_share: share,
                first_order_total_std: total_std,
                spearman_rho: rho,
            }
        })
        .collect();
    ranked.sort_by(|a, b| {
        b.var_share
            .total_cmp(&a.var_share)
            .then_with(|| a.param.cmp(&b.param))
    });
    ranked
}

#[derive(Clone, Debug)]
pub struct ValidationMetricResult {
    pub nominal: f64,
    pub ens_mean: f64,
    pub ens_std: f64,
    pub ens_q025: f64,
    pub ens_q975: f64,
    pub uq_input_ci95: f64,
    pub efd: f64,
    pub e1_abs: f64,
    pub e4_abs: f64,
    pub u_val_95: f64,
    pub err_abs: f64,
    pub abs_err_over_u_val: f64,
    pub within_u_val: bool,
    pub err_rel: Option<f64>,
    pub e1_rel: Option<f64>,
    pub uq_input_rel: Option<f64>,
    pub u_val_rel: Option<f64>,
}

impl ValidationMetricResult {
    pub fn to_json(&self) -> Value {
        let mut obj = Map::new();
        obj.insert("nominal".to_string(), json!(self.nominal));
        obj.insert("ens_mean".to_string(), json!(self.ens_mean));
        obj.insert("ens_std".to_string(), json!(self.ens_std));
        obj.insert("ens_q025".to_string(), json!(self.ens_q025));
        obj.insert("ens_q975".to_string(), json!(self.ens_q975));
        obj.insert("uq_input_ci95".to_string(), json!(self.uq_input_ci95));
        obj.insert("efd".to_string(), json!(self.efd));
        obj.insert("e1_abs".to_string(), json!(self.e1_abs));
        obj.insert("e4_abs".to_string(), json!(self.e4_abs));
        obj.insert("u_val_95".to_string(), json!(self.u_val_95));
        obj.insert("err_abs".to_string(), json!(self.err_abs));
        obj.insert(
            "abs_err_over_u_val".to_string(),
            if self.abs_err_over_u_val.is_finite() {
                json!(self.abs_err_over_u_val)
            } else {
                Value::Null
            },
        );
        obj.insert("within_u_val".to_string(), json!(self.within_u_val));
        if let Some(v) = self.err_rel {
            obj.insert("err_rel".to_string(), json!(v));
        }
        if let Some(v) = self.e1_rel {
            obj.insert("e1_rel".to_string(), json!(v));
        }
        if let Some(v) = self.uq_input_rel {
            obj.insert("uq_input_rel".to_string(), json!(v));
        }
        if let Some(v) = self.u_val_rel {
            obj.insert("u_val_rel".to_string(), json!(v));
        }
        Value::Object(obj)
    }
}

/// ASME V&V 20 / Oberkampf & Trucano (§4.7) combined validation uncertainty & discrepancy metric.
pub fn validation_metric(
    ens: &EnsembleSummary,
    efd_value: f64,
    e1_abs: f64,
    e4_abs: f64,
    nominal: Option<f64>,
) -> ValidationMetricResult {
    let sim_val = ens.mean;
    let err_abs = sim_val - efd_value;
    let u_input_95 = ens.ci95_half;
    let u_e1_95 = e1_abs.abs();
    let u_e4_95 = e4_abs.abs();
    let u_val_95 = u_input_95.hypot(u_e1_95.hypot(u_e4_95));
    let ratio = if u_val_95 > 1e-30 {
        err_abs.abs() / u_val_95
    } else {
        f64::INFINITY
    };
    let (err_rel, e1_rel, uq_input_rel, u_val_rel) = if efd_value.abs() > 1e-30 {
        let ae = efd_value.abs();
        (
            Some(err_abs / efd_value),
            Some(u_e1_95 / ae),
            Some(u_input_95 / ae),
            Some(u_val_95 / ae),
        )
    } else {
        (None, None, None, None)
    };
    ValidationMetricResult {
        nominal: nominal.unwrap_or(sim_val),
        ens_mean: sim_val,
        ens_std: ens.std,
        ens_q025: ens.q025,
        ens_q975: ens.q975,
        uq_input_ci95: u_input_95,
        efd: efd_value,
        e1_abs: u_e1_95,
        e4_abs: u_e4_95,
        u_val_95,
        err_abs,
        abs_err_over_u_val: ratio,
        within_u_val: err_abs.abs() <= u_val_95,
        err_rel,
        e1_rel,
        uq_input_rel,
        u_val_rel,
    }
}

// ============================================================================
// 2. Standardized `experimental_uncertainty` (E_1) Schema Validator & Loader
// ============================================================================

/// Validate optional top-level `experimental_uncertainty` block in a literature JSON.
pub fn validate_e1_block(data: &Value, filename: &str) -> Vec<String> {
    let Some(eu) = data.get("experimental_uncertainty") else {
        return Vec::new();
    };
    let prefix = if filename.is_empty() {
        String::new()
    } else {
        format!("{filename}: ")
    };
    let Some(eu_obj) = eu.as_object() else {
        return vec![format!(
            "{prefix}experimental_uncertainty must be a JSON object"
        )];
    };
    let mut problems = Vec::new();
    let schema_ok = eu_obj
        .get("schema")
        .and_then(|v| v.as_i64())
        .is_some_and(|s| s == 1);
    if !schema_ok {
        problems.push(format!(
            "{prefix}experimental_uncertainty.schema must be 1, got {:?}",
            eu_obj.get("schema")
        ));
    }
    let conf_ok = eu_obj
        .get("confidence_level")
        .and_then(|v| v.as_f64())
        .is_some_and(|c| c.is_finite() && (0.5..1.0).contains(&c));
    if !conf_ok {
        problems.push(format!(
            "{prefix}experimental_uncertainty.confidence_level must be in [0.5, 1.0), got {:?}",
            eu_obj.get("confidence_level")
        ));
    }
    let note_ok = eu_obj
        .get("source_note")
        .and_then(|v| v.as_str())
        .is_some_and(|s| !s.trim().is_empty());
    if !note_ok {
        problems.push(format!(
            "{prefix}experimental_uncertainty.source_note must be a non-empty string"
        ));
    }
    let Some(qs) = eu_obj.get("quantities").and_then(|v| v.as_object()) else {
        problems.push(format!(
            "{prefix}experimental_uncertainty.quantities must be a non-empty object"
        ));
        return problems;
    };
    if qs.is_empty() {
        problems.push(format!(
            "{prefix}experimental_uncertainty.quantities must be a non-empty object"
        ));
        return problems;
    }

    for (qname, qv) in qs {
        let Some(q) = qv.as_object() else {
            problems.push(format!(
                "{prefix}experimental_uncertainty.quantities.{qname} must be an object"
            ));
            continue;
        };
        let rel_keys = ["random_rel", "bias_rel", "combined_rel"];
        let abs_keys = ["random_abs", "bias_abs", "combined_abs"];
        let has_rel = rel_keys.iter().all(|k| q.contains_key(*k));
        let has_abs = abs_keys.iter().all(|k| q.contains_key(*k));
        if !(has_rel || has_abs) {
            problems.push(format!(
                "{prefix}experimental_uncertainty.quantities.{qname} must specify either (random_rel, bias_rel, combined_rel) or (random_abs, bias_abs, combined_abs)"
            ));
            continue;
        }
        for kind_keys in [rel_keys, abs_keys] {
            if !kind_keys.iter().all(|k| q.contains_key(*k)) {
                continue;
            }
            let vals: Vec<Option<f64>> = kind_keys
                .iter()
                .map(|k| q.get(*k).and_then(|v| v.as_f64()))
                .collect();
            if vals
                .iter()
                .any(|v| v.is_none_or(|x| !x.is_finite() || x < 0.0))
            {
                problems.push(format!(
                    "{prefix}experimental_uncertainty.quantities.{qname} values must be finite >= 0"
                ));
                continue;
            }
            let (r_v, b_v, c_v) = (vals[0].unwrap(), vals[1].unwrap(), vals[2].unwrap());
            let rss = r_v.hypot(b_v);
            if (c_v - rss).abs() > 1e-6_f64.max(0.05 * rss.max(1e-12)) {
                problems.push(format!(
                    "{prefix}experimental_uncertainty.quantities.{qname} combined ({c_v}) inconsistent with hypot(random={r_v}, bias={b_v})={rss:.5}"
                ));
            }
        }
        if let Some(nr) = q.get("n_replicates")
            && !nr.is_null()
        {
            let nr_ok = nr.as_i64().is_some_and(|n| n >= 1);
            if !nr_ok {
                problems.push(format!(
                    "{prefix}experimental_uncertainty.quantities.{qname}.n_replicates must be int >= 1 or null"
                ));
            }
        }
        let qnote_ok = q
            .get("source_note")
            .and_then(|v| v.as_str())
            .is_some_and(|s| !s.trim().is_empty());
        if !qnote_ok {
            problems.push(format!(
                "{prefix}experimental_uncertainty.quantities.{qname}.source_note must be a non-empty string"
            ));
        }
    }
    problems
}

pub fn load_e1_uncertainty(lit_data: &Value, quantity: &str) -> Option<Value> {
    lit_data
        .get("experimental_uncertainty")?
        .get("quantities")?
        .get(quantity)
        .filter(|v| v.is_object())
        .cloned()
}

fn e1_abs_for_quantity(lit_data: &Value, lit_rel: &str, quantity: &str, efd_val: f64) -> Result<(f64, String), String> {
    let e1_info = load_e1_uncertainty(lit_data, quantity)
        .ok_or_else(|| format!("Missing experimental_uncertainty.{quantity} in {lit_rel}"))?;
    let e1_abs = if let Some(abs) = e1_info.get("combined_abs").and_then(|v| v.as_f64()) {
        abs
    } else if let Some(rel) = e1_info.get("combined_rel").and_then(|v| v.as_f64()) {
        rel * efd_val.abs()
    } else {
        return Err(format!(
            "experimental_uncertainty.{quantity} in {lit_rel} has neither combined_abs nor combined_rel"
        ));
    };
    let note = e1_info
        .get("source_note")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    Ok((e1_abs, note))
}

// ============================================================================
// 3. Benchmark 1: Tokyo 2015 JBC Case 1.5a Self-Propulsion UQ
// ============================================================================

fn sp_op_to_array(o: &sp::SpOperatingPoint) -> [f64; 16] {
    [
        o.uShip,
        o.nRps,
        o.va,
        o.jAdv,
        o.kt,
        o.kq10,
        o.thrustN,
        o.torqueNm,
        o.peW,
        o.pdW,
        o.pbW,
        o.etaO,
        o.etaH,
        o.etaD,
        o.ctLoading,
        o.uIndAxial,
    ]
}

struct BenchmarkOutcome {
    backend: &'static str,
    grad_vs_fd_max_rel_err: f64,
    gpu_vs_c99_max_diff: Option<f64>,
    json: Value,
}

fn run_benchmark_jbc_self_prop(
    repo_root: &Path,
    backend: Backend,
    bench_gpu: bool,
    n_samples: usize,
    seed: u64,
) -> Result<BenchmarkOutcome, String> {
    let lit_rel = "validation/literature/t2015_jbc_wave_wake.json";
    let jbc_ds = load_json(repo_root, lit_rel)?;
    let pts = jbc_ds["propeller_mp687_open_water"]["points"]
        .as_array()
        .ok_or("missing JBC MP687 open_water points")?;
    let js: Vec<f64> = pts
        .iter()
        .map(|p| p["J"].as_f64().ok_or("missing JBC open_water point J"))
        .collect::<Result<_, _>>()?;
    let kts: Vec<f64> = pts
        .iter()
        .map(|p| p["KT"].as_f64().ok_or("missing JBC open_water point KT"))
        .collect::<Result<_, _>>()?;
    let kq10s: Vec<f64> = pts
        .iter()
        .map(|p| p["10KQ"].as_f64().ok_or("missing JBC open_water point 10KQ"))
        .collect::<Result<_, _>>()?;
    let c_kt = polyfit_quad(&js, &kts)?;
    let c_kq10 = polyfit_quad(&js, &kq10s)?;
    let prop = sp::SpPropCurve {
        dProp: 0.203,
        rho: 1000.0,
        kt0: c_kt[0],
        kt1: c_kt[1],
        kt2: c_kt[2],
        kq0: c_kq10[0],
        kq1: c_kq10[1],
        kq2: c_kq10[2],
        etaShaft: 0.98,
    };

    let params = vec![
        InputParam::new(
            "rBare",
            InputDist::Normal,
            36.44,
            0.3644,
            "N",
            "±1.0% (1-sigma) bare-hull towing resistance uncertainty",
        )?,
        InputParam::new(
            "wakeFrac",
            InputDist::Normal,
            1.0 - 0.552,
            0.008,
            "-",
            "±0.008 Taylor effective wake fraction uncertainty",
        )?,
        InputParam::new(
            "thrustDed",
            InputDist::Normal,
            1.0 - 0.803,
            0.006,
            "-",
            "±0.006 thrust deduction factor uncertainty",
        )?,
        InputParam::new(
            "etaR",
            InputDist::Normal,
            1.011,
            0.008,
            "-",
            "±0.008 relative rotative efficiency uncertainty",
        )?,
        InputParam::new(
            "uShip",
            InputDist::Normal,
            1.179,
            0.0059,
            "m/s",
            "±0.5% carriage speed calibration uncertainty",
        )?,
    ];
    let sfc_nom = 18.2;
    let x_lhs = latin_hypercube_sample(&params, n_samples, seed)?;

    let make_speed = |row: &[f64]| sp::SpHullSpeed {
        uShip: row[4],
        rBare: row[0],
        wakeFrac: row[1],
        thrustDed: row[2],
        etaR: row[3],
        sfc: sfc_nom,
    };
    let speeds_lhs: Vec<sp::SpHullSpeed> = x_lhs.iter().map(|r| make_speed(r)).collect();
    let nom_row: Vec<f64> = params.iter().map(|p| p.nominal()).collect();
    let sp_nom = make_speed(&nom_row);

    let rt_cpu = Runtime::new(Backend::Cpu).map_err(|e| e.to_string())?;
    let solver_cpu = SelfPropulsionSolver::new(&rt_cpu)?;
    let k_cpu = solver_cpu.raw_kernels();

    let sp_buf_cpu = rt_cpu
        .buffer_from_slice(&speeds_lhs)
        .map_err(|e| e.to_string())?;
    let t0 = Instant::now();
    let c_out = k_cpu
        .sp_operating_point_f64(&sp_buf_cpu, prop)
        .map_err(|e| e.to_string())?;
    let c_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let c_mat: Vec<[f64; 16]> = c_out.as_slice().iter().map(sp_op_to_array).collect();

    let nom_buf = rt_cpu
        .buffer_from_slice(&[sp_nom])
        .map_err(|e| e.to_string())?;
    let nom_vec = sp_op_to_array(
        &k_cpu
            .sp_operating_point_f64(&nom_buf, prop)
            .map_err(|e| e.to_string())?
            .as_slice()[0],
    );

    let mut used_backend = "c";
    let mut gpu_ms: Option<f64> = None;
    let mut gpu_c_max_diff: Option<f64> = None;
    let mut ens_mat = c_mat.clone();

    if bench_gpu || backend == Backend::Metal {
        let rt_mtl = Runtime::new(Backend::Metal)
            .map_err(|e| format!("Metal requested for jbc_self_prop but unavailable: {e}"))?;
        let solver_mtl = SelfPropulsionSolver::new(&rt_mtl)?;
        let sp_buf_mtl = rt_mtl
            .buffer_from_slice(&speeds_lhs)
            .map_err(|e| e.to_string())?;
        let tg = Instant::now();
        let g_out = solver_mtl
            .raw_kernels()
            .sp_operating_point_f64(&sp_buf_mtl, prop)
            .map_err(|e| e.to_string())?;
        let ms = tg.elapsed().as_secs_f64() * 1000.0;
        let g_mat: Vec<[f64; 16]> = g_out.as_slice().iter().map(sp_op_to_array).collect();
        let mut max_d = 0.0_f64;
        for (ga, ca) in g_mat.iter().zip(c_mat.iter()) {
            for (&gv, &cv) in ga.iter().zip(ca.iter()) {
                max_d = max_or_nan(max_d, (gv - cv).abs());
            }
        }
        gpu_ms = Some(ms);
        gpu_c_max_diff = Some(max_d);
        ens_mat = g_mat;
        used_backend = "metal";
    }

    let vjp_for_field = |field: &str| -> Result<BTreeMap<String, f64>, String> {
        let mut seed_op = sp::SpOperatingPoint::default();
        match field {
            "nRps" => seed_op.nRps = 1.0,
            "kt" => seed_op.kt = 1.0,
            "pdW" => seed_op.pdW = 1.0,
            _ => return Err(format!("unknown SpOperatingPoint field {field}")),
        }
        let seed_buf = rt_cpu
            .buffer_from_slice(&[seed_op])
            .map_err(|e| e.to_string())?;
        let (_, grad) = k_cpu
            .sp_operating_point_f64_vjp(&nom_buf, prop, &seed_buf)
            .map_err(|e| e.to_string())?;
        let g = grad.d_speeds.as_slice()[0];
        let mut map = BTreeMap::new();
        map.insert("rBare".to_string(), g.rBare);
        map.insert("wakeFrac".to_string(), g.wakeFrac);
        map.insert("thrustDed".to_string(), g.thrustDed);
        map.insert("etaR".to_string(), g.etaR);
        map.insert("uShip".to_string(), g.uShip);
        Ok(map)
    };

    let fd_for_col = |col_idx: usize| -> Result<BTreeMap<String, f64>, String> {
        let mut out_fd = BTreeMap::new();
        for (j, p) in params.iter().enumerate() {
            let h = (1e-6 * p.nominal().abs().max(1.0)).max(1e-7);
            let mut rp = nom_row.clone();
            let mut rm = nom_row.clone();
            rp[j] += h;
            rm[j] -= h;
            let buf = rt_cpu
                .buffer_from_slice(&[make_speed(&rp), make_speed(&rm)])
                .map_err(|e| e.to_string())?;
            let res = k_cpu
                .sp_operating_point_f64(&buf, prop)
                .map_err(|e| e.to_string())?;
            let sl = res.as_slice();
            let vp = sp_op_to_array(&sl[0])[col_idx];
            let vm = sp_op_to_array(&sl[1])[col_idx];
            out_fd.insert(p.name.clone(), (vp - vm) / (2.0 * h));
        }
        Ok(out_fd)
    };

    // Column map in SpOperatingPoint: 1=nRps, 4=kt, 9=pdW
    let q_specs: [(&str, &str, usize, Option<(f64, &str)>, &str); 3] = [
        ("n_rps", "nRps", 1, Some((7.80, "self_prop_n_rps")), "rps"),
        ("kt", "kt", 4, Some((0.217, "self_prop_KT")), "-"),
        ("pd_w", "pdW", 9, None, "W"),
    ];

    let mut outputs = Map::new();
    let mut max_grad_fd_rel_err = 0.0_f64;

    for (q_key, field_name, col_idx, efd_opt, units) in q_specs {
        let y_samples: Vec<f64> = ens_mat.iter().map(|r| r[col_idx]).collect();
        let y_nom = nom_vec[col_idx];
        let ens = summarize_ensemble(&y_samples)?;
        let grads_ad = vjp_for_field(field_name)?;
        let grads_fd = fd_for_col(col_idx)?;
        for (pname, &gad) in &grads_ad {
            let gfd = grads_fd[pname];
            if !gad.is_finite() || !gfd.is_finite() {
                max_grad_fd_rel_err = f64::NAN;
            } else if gad.abs().max(gfd.abs()) > 1e-6 {
                let denom = if gfd.abs() > 1e-6 { gfd.abs() } else { 1.0 };
                max_grad_fd_rel_err = max_or_nan(max_grad_fd_rel_err, (gad - gfd).abs() / denom);
            }
        }
        let ranking = rank_sensitivities_first_order(&grads_ad, &params, Some(&x_lhs), Some(&y_samples));
        let first_order_std = ranking
            .first()
            .map(|r| r.first_order_total_std)
            .unwrap_or(0.0);
        let ratio = if first_order_std > 1e-12 {
            ens.std / first_order_std
        } else {
            1.0
        };
        let mut entry = Map::new();
        entry.insert("units".to_string(), json!(units));
        entry.insert("nominal".to_string(), json!(y_nom));
        entry.insert("ensemble".to_string(), ens.to_json());
        entry.insert("first_order_std".to_string(), json!(first_order_std));
        entry.insert("lhs_vs_first_order_std_ratio".to_string(), json!(ratio));
        entry.insert(
            "sensitivity_ranking".to_string(),
            Value::Array(ranking.iter().map(|r| r.to_json()).collect()),
        );
        if let Some((efd_val, e1_key)) = efd_opt {
            let (e1_abs, note) = e1_abs_for_quantity(&jbc_ds, lit_rel, e1_key, efd_val)?;
            let vm = validation_metric(&ens, efd_val, e1_abs, 0.0, Some(y_nom));
            entry.insert("validation".to_string(), vm.to_json());
            entry.insert("e1_source_note".to_string(), json!(note));
        }
        outputs.insert(q_key.to_string(), Value::Object(entry));
    }

    Ok(BenchmarkOutcome {
        backend: used_backend,
        grad_vs_fd_max_rel_err: max_grad_fd_rel_err,
        gpu_vs_c99_max_diff: gpu_c_max_diff,
        json: json!({
            "benchmark": "jbc_self_prop",
            "title": "Tokyo 2015 JBC Case 1.5a Self-Propulsion (MP687 FPP, Fn = 0.142)",
            "solver_corpus": "lam_hullwave/self_propulsion.lay",
            "kernels": ["sp_operating_point_f64", "sp_operating_point_f64.vjp"],
            "literature_dataset": lit_rel,
            "backend": used_backend,
            "n_samples": n_samples,
            "seed": seed,
            "c99_ms": round_dp(c_ms, 4),
            "gpu_ms": gpu_ms.map(|v| round_dp(v, 4)),
            "gpu_vs_c99_max_diff": gpu_c_max_diff,
            "grad_vs_fd_max_rel_err": max_grad_fd_rel_err,
            "inputs": params.iter().map(|p| p.to_json()).collect::<Vec<_>>(),
            "outputs": outputs,
        }),
    })
}

// ============================================================================
// 4. Benchmark 2: Journée (1992) Wigley IV Head-Wave UQ
// ============================================================================

fn build_journee_wigley_iv_stations(
    length: f64,
    beam: f64,
    draft: f64,
    a2: f64,
    alpha: f64,
    n_sta: usize,
) -> Vec<sg::StripStation> {
    let dx = length / (n_sta as f64);
    let nq = 65usize;
    let z_q: Vec<f64> = (0..nq).map(|k| (k as f64) / ((nq - 1) as f64)).collect();
    let mut stations = Vec::with_capacity(n_sta);
    for i in 0..n_sta {
        let x = -0.5 * length + ((i as f64) + 0.5) * dx;
        let xi = 2.0 * x / length;
        let wl_fac = ((1.0 - xi * xi) * (1.0 + a2 * xi * xi)).max(1.0e-4);
        let b = 0.5 * beam * wl_fac;
        let xi_fac = (1.0 - xi * xi).powi(4);
        let mut y_prof = Vec::with_capacity(nq);
        let mut y_z = Vec::with_capacity(nq);
        for &zq in &z_q {
            let eta = (1.0 - zq * zq) * wl_fac + alpha * (zq * zq) * (1.0 - zq.powi(8)) * xi_fac;
            let y = 0.5 * beam * eta.max(0.0);
            y_prof.push(y);
            y_z.push(y * (-zq));
        }
        let area = 2.0 * draft * trapz(&y_prof, &z_q);
        let mom_z = 2.0 * draft * draft * trapz(&y_z, &z_q);
        let z_b = if area > 1e-12 {
            mom_z / area
        } else {
            -0.4 * draft
        };
        stations.push(sg::StripStation {
            x,
            dx,
            b,
            draft,
            area,
            zB: z_b,
        });
    }
    stations
}

fn rao_hit_to_array(h: &sg::StripRaoHit) -> [f64; 16] {
    [
        h.omegaE,
        h.surgeRao,
        h.swayRao,
        h.heaveRao,
        h.rollRao,
        h.pitchRao,
        h.yawRao,
        h.heavePhaseRad,
        h.pitchPhaseRad,
        h.rollPhaseRad,
        h.rawPerA2,
        h.sigmaAwX,
        h.sigmaAwY,
        h.zRelBowRao,
        h.vRelBowRao,
        h.zBowRao,
    ]
}

fn run_benchmark_journee_strip(
    repo_root: &Path,
    backend: Backend,
    bench_gpu: bool,
    n_samples: usize,
    seed: u64,
) -> Result<BenchmarkOutcome, String> {
    let lit_rel = "validation/literature/journee_1992_wigley.json";
    let j_data = load_json(repo_root, lit_rel)?;
    let m4 = &j_data["models"]["IV"];
    let l4 = m4["L_m"].as_f64().ok_or("missing Model IV L_m")?;
    let b4 = m4["B_m"].as_f64().ok_or("missing Model IV B_m")?;
    let t4 = m4["T_m"].as_f64().ok_or("missing Model IV T_m")?;
    let a2 = m4["a2"].as_f64().ok_or("missing Model IV a2")?;
    let alpha = m4["alpha"].as_f64().ok_or("missing Model IV alpha")?;
    let kyy_nom = m4["kyy_m"].as_f64().ok_or("missing Model IV kyy_m")?;
    let kg_nom = m4["KG_m"].as_f64().ok_or("missing Model IV KG_m")?;
    let g = 9.81;
    let u_nom = 0.20 * (g * l4).sqrt();
    let lam_nom = 1.25;

    let mut efd_row: Option<&Value> = None;
    for r in m4["table8_motions_added_resistance"]["Fn_0.20"]
        .as_array()
        .ok_or("missing Fn_0.20 table")?
    {
        if (r["lambda_over_L"].as_f64().unwrap_or(0.0) - lam_nom).abs() < 1e-6
            && (efd_row.is_none() || r["amplitude_group"].as_i64() == Some(2))
        {
            efd_row = Some(r);
        }
    }
    let efd_row = efd_row
        .ok_or("Missing Model IV Fn=0.20 lambda/L=1.25 entry in journee_1992_wigley.json")?;
    let efd_heave = efd_row["heave_rao"].as_f64().ok_or("missing heave_rao")?;
    let efd_pitch = efd_row["pitch_rao_slope"]
        .as_f64()
        .ok_or("missing pitch_rao_slope")?;
    let efd_saw = efd_row["added_res_sigma_aw"]
        .as_f64()
        .ok_or("missing added_res_sigma_aw")?;

    let stations = build_journee_wigley_iv_stations(l4, b4, t4, a2, alpha, 100);

    let params = vec![
        InputParam::new(
            "kyy_m",
            InputDist::Normal,
            kyy_nom,
            0.015,
            "m",
            "±2.0% (1-sigma) pitch radius of gyration swing-table uncertainty",
        )?,
        InputParam::new(
            "kg_m",
            InputDist::Normal,
            kg_nom,
            0.005,
            "m",
            "±5 mm vertical CG / ballast uncertainty",
        )?,
        InputParam::new(
            "u0_m_s",
            InputDist::Normal,
            u_nom,
            0.01 * u_nom,
            "m/s",
            "±1.0% towing-carriage speed calibration uncertainty",
        )?,
        InputParam::new(
            "lam_over_L",
            InputDist::Normal,
            lam_nom,
            0.015,
            "-",
            "±1.2% wavemaker wavelength / period uncertainty",
        )?,
        InputParam::new(
            "beta_deg",
            InputDist::Normal,
            180.0,
            2.0,
            "deg",
            "±2.0 deg head-wave alignment uncertainty",
        )?,
    ];
    let x_lhs = latin_hypercube_sample(&params, n_samples, seed)?;
    let nom_row: Vec<f64> = params.iter().map(|p| p.nominal()).collect();

    let make_ves_and_q = |row: &[f64]| -> (sg::StripVesselParams, sg::StripWaveQuery) {
        let (kyy, kg, u0, lam_l, beta_deg) = (row[0], row[1], row[2], row[3], row[4]);
        let ves = sg::StripVesselParams {
            rho: 1000.0,
            g,
            lengthL: l4,
            beamB: b4,
            draftT: t4,
            kg,
            kxx: 0.35 * b4,
            kyy,
            kzz: kyy,
            chineFactor: 0.0,
            xBow: -0.4 * l4,
            zBowDraft: t4,
            vSlamCrit: 0.093 * (g * l4).sqrt(),
            uRefDamp: u_nom,
        };
        let kw = 2.0 * PI / (lam_l * l4);
        let om0 = (g * kw).sqrt();
        let q = sg::StripWaveQuery {
            omega0: om0,
            k: kw,
            betaRad: beta_deg.to_radians(),
            u0,
            depthH: 20.0,
            omegaMoor: 0.0,
        };
        (ves, q)
    };

    let rt_cpu = Runtime::new(Backend::Cpu).map_err(|e| e.to_string())?;
    let solver_cpu = StripSeakeepingSolver::new(&rt_cpu)?;
    let k_cpu = solver_cpu.raw_kernels();
    let sta_buf_cpu = rt_cpu
        .buffer_from_slice(&stations)
        .map_err(|e| e.to_string())?;

    let mut vessels_lhs = Vec::with_capacity(n_samples);
    let mut hydros_lhs = Vec::with_capacity(n_samples);
    let mut queries_lhs = Vec::with_capacity(n_samples);
    for row in &x_lhs {
        let (ves, q) = make_ves_and_q(row);
        let hyd = k_cpu
            .strip_hydrostatics_f64(&sta_buf_cpu, ves)
            .map_err(|e| e.to_string())?;
        vessels_lhs.push(ves);
        hydros_lhs.push(hyd);
        queries_lhs.push(q);
    }

    let eval_one_c = |row: &[f64]| -> Result<[f64; 16], String> {
        let (ves, q) = make_ves_and_q(row);
        let hyd = k_cpu
            .strip_hydrostatics_f64(&sta_buf_cpu, ves)
            .map_err(|e| e.to_string())?;
        let q_buf = rt_cpu.buffer_from_slice(&[q]).map_err(|e| e.to_string())?;
        let out = k_cpu
            .strip_rao_6dof_f64(&sta_buf_cpu, hyd, ves, &q_buf)
            .map_err(|e| e.to_string())?;
        Ok(rao_hit_to_array(&out.as_slice()[0]))
    };

    let mut c_mat = Vec::with_capacity(n_samples);
    let t0 = Instant::now();
    for i in 0..n_samples {
        let q_buf = rt_cpu
            .buffer_from_slice(&[queries_lhs[i]])
            .map_err(|e| e.to_string())?;
        let out = k_cpu
            .strip_rao_6dof_f64(&sta_buf_cpu, hydros_lhs[i], vessels_lhs[i], &q_buf)
            .map_err(|e| e.to_string())?;
        c_mat.push(rao_hit_to_array(&out.as_slice()[0]));
    }
    let c_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let nom_vec = eval_one_c(&nom_row)?;

    let mut used_backend = "c";
    let mut gpu_ms: Option<f64> = None;
    let mut gpu_c_max_diff: Option<f64> = None;
    let mut ens_mat = c_mat.clone();

    if bench_gpu || backend == Backend::Metal {
        let rt_mtl = Runtime::new(Backend::Metal)
            .map_err(|e| format!("Metal requested for journee_strip but unavailable: {e}"))?;
        let solver_mtl = StripSeakeepingSolver::new(&rt_mtl)?;
        let k_mtl = solver_mtl.raw_kernels();
        let sta_buf_mtl = rt_mtl
            .buffer_from_slice(&stations)
            .map_err(|e| e.to_string())?;
        let mut g_mat = Vec::with_capacity(n_samples);
        let tg = Instant::now();
        for i in 0..n_samples {
            let q_buf = rt_mtl
                .buffer_from_slice(&[queries_lhs[i]])
                .map_err(|e| e.to_string())?;
            let out = k_mtl
                .strip_rao_6dof_f64(&sta_buf_mtl, hydros_lhs[i], vessels_lhs[i], &q_buf)
                .map_err(|e| e.to_string())?;
            g_mat.push(rao_hit_to_array(&out.as_slice()[0]));
        }
        let ms = tg.elapsed().as_secs_f64() * 1000.0;
        let mut max_d = 0.0_f64;
        for (ga, ca) in g_mat.iter().zip(c_mat.iter()) {
            for (&gv, &cv) in ga.iter().zip(ca.iter()) {
                max_d = max_or_nan(max_d, (gv - cv).abs());
            }
        }
        gpu_ms = Some(ms);
        gpu_c_max_diff = Some(max_d);
        ens_mat = g_mat;
        used_backend = "metal";
    }

    // Chained reverse-mode `@grad` at nominal point (`strip_rao_6dof_f64` -> `strip_hydrostatics_f64`)
    let (ves_nom, q_nom) = make_ves_and_q(&nom_row);
    let q_nom_buf = rt_cpu
        .buffer_from_slice(&[q_nom])
        .map_err(|e| e.to_string())?;
    let (hyd_nom, t_hyd) = k_cpu
        .strip_hydrostatics_f64_fwd(&sta_buf_cpu, ves_nom)
        .map_err(|e| e.to_string())?;
    let (_, t_rao) = k_cpu
        .strip_rao_6dof_f64_fwd(&sta_buf_cpu, hyd_nom, ves_nom, &q_nom_buf)
        .map_err(|e| e.to_string())?;

    let vjp_for_field = |field: &str| -> Result<BTreeMap<String, f64>, String> {
        let mut seed_hit = sg::StripRaoHit::default();
        match field {
            "heaveRao" => seed_hit.heaveRao = 1.0,
            "pitchRao" => seed_hit.pitchRao = 1.0,
            "sigmaAwX" => seed_hit.sigmaAwX = 1.0,
            _ => return Err(format!("unknown StripRaoHit field {field}")),
        }
        let seed_buf = rt_cpu
            .buffer_from_slice(&[seed_hit])
            .map_err(|e| e.to_string())?;
        let g_rao = k_cpu
            .strip_rao_6dof_f64_bwd(&t_rao, &seed_buf)
            .map_err(|e| e.to_string())?;
        let g_hyd = k_cpu
            .strip_hydrostatics_f64_bwd(&t_hyd, g_rao.d_hydro)
            .map_err(|e| e.to_string())?;
        let g_q = g_rao.d_queries.as_slice()[0];
        let dk_dlam = -2.0 * PI / (lam_nom * lam_nom * l4);
        let dom_dlam = 0.5 * g / q_nom.omega0 * dk_dlam;
        let mut map = BTreeMap::new();
        map.insert(
            "kyy_m".to_string(),
            (g_rao.d_vessel.kyy + g_hyd.d_vessel.kyy) + (g_rao.d_vessel.kzz + g_hyd.d_vessel.kzz),
        );
        map.insert("kg_m".to_string(), g_rao.d_vessel.kg + g_hyd.d_vessel.kg);
        map.insert("u0_m_s".to_string(), g_q.u0);
        map.insert("lam_over_L".to_string(), g_q.k * dk_dlam + g_q.omega0 * dom_dlam);
        map.insert("beta_deg".to_string(), g_q.betaRad * (PI / 180.0));
        Ok(map)
    };

    let fd_for_col = |col_idx: usize| -> Result<BTreeMap<String, f64>, String> {
        let mut out_fd = BTreeMap::new();
        for (j, p) in params.iter().enumerate() {
            let h = (1e-5 * p.nominal().abs().max(1.0)).max(1e-6);
            let mut rp = nom_row.clone();
            let mut rm = nom_row.clone();
            rp[j] += h;
            rm[j] -= h;
            let vp = eval_one_c(&rp)?[col_idx];
            let vm = eval_one_c(&rm)?[col_idx];
            out_fd.insert(p.name.clone(), (vp - vm) / (2.0 * h));
        }
        Ok(out_fd)
    };

    // Column map in StripRaoHit: 3=heaveRao, 5=pitchRao, 11=sigmaAwX
    let q_specs = [
        ("heave_rao", "heaveRao", 3usize, efd_heave, "heave_rao", "-"),
        ("pitch_rao", "pitchRao", 5usize, efd_pitch, "pitch_rao", "-"),
        (
            "sigma_aw",
            "sigmaAwX",
            11usize,
            efd_saw,
            "added_resistance_sigma_aw",
            "-",
        ),
    ];

    let mut outputs = Map::new();
    let mut max_grad_fd_rel_err = 0.0_f64;

    for (q_key, field_name, col_idx, efd_val, e1_key, units) in q_specs {
        let y_samples: Vec<f64> = ens_mat.iter().map(|r| r[col_idx]).collect();
        let y_nom = nom_vec[col_idx];
        let ens = summarize_ensemble(&y_samples)?;
        let grads_ad = vjp_for_field(field_name)?;
        let grads_fd = fd_for_col(col_idx)?;
        for (pname, &gad) in &grads_ad {
            let gfd = grads_fd[pname];
            if !gad.is_finite() || !gfd.is_finite() {
                max_grad_fd_rel_err = f64::NAN;
            } else if gad.abs().max(gfd.abs()) > 1e-6 {
                let denom = if gfd.abs() > 1e-6 { gfd.abs() } else { 1.0 };
                max_grad_fd_rel_err = max_or_nan(max_grad_fd_rel_err, (gad - gfd).abs() / denom);
            }
        }
        let ranking =
            rank_sensitivities_first_order(&grads_ad, &params, Some(&x_lhs), Some(&y_samples));
        let first_order_std = ranking
            .first()
            .map(|r| r.first_order_total_std)
            .unwrap_or(0.0);
        let ratio = if first_order_std > 1e-12 {
            ens.std / first_order_std
        } else {
            1.0
        };
        let (e1_abs, note) = e1_abs_for_quantity(&j_data, lit_rel, e1_key, efd_val)?;
        let vm = validation_metric(&ens, efd_val, e1_abs, 0.0, Some(y_nom));

        outputs.insert(
            q_key.to_string(),
            json!({
                "units": units,
                "nominal": y_nom,
                "ensemble": ens.to_json(),
                "first_order_std": first_order_std,
                "lhs_vs_first_order_std_ratio": ratio,
                "sensitivity_ranking": ranking.iter().map(|r| r.to_json()).collect::<Vec<_>>(),
                "validation": vm.to_json(),
                "e1_source_note": note,
            }),
        );
    }

    Ok(BenchmarkOutcome {
        backend: used_backend,
        grad_vs_fd_max_rel_err: max_grad_fd_rel_err,
        gpu_vs_c99_max_diff: gpu_c_max_diff,
        json: json!({
            "benchmark": "journee_strip",
            "title": "Journée (1992) TU Delft Wigley Model IV Head Waves (Fn = 0.20, lambda/L = 1.25)",
            "solver_corpus": "lam_seakeeping/seakeeping_strip.lay",
            "kernels": [
                "strip_hydrostatics_f64",
                "strip_rao_6dof_f64",
                "strip_hydrostatics_f64.vjp",
                "strip_rao_6dof_f64.vjp",
            ],
            "literature_dataset": lit_rel,
            "backend": used_backend,
            "n_samples": n_samples,
            "seed": seed,
            "c99_ms": round_dp(c_ms, 4),
            "gpu_ms": gpu_ms.map(|v| round_dp(v, 4)),
            "gpu_vs_c99_max_diff": gpu_c_max_diff,
            "grad_vs_fd_max_rel_err": max_grad_fd_rel_err,
            "inputs": params.iter().map(|p| p.to_json()).collect::<Vec<_>>(),
            "outputs": outputs,
        }),
    })
}

// ============================================================================
// 5. Suite Entry Point (`lamx validate run uq_ensemble`)
// ============================================================================

pub fn run(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    let n_samples = DEFAULT_SAMPLES;
    let seed = DEFAULT_SEED;
    let mut checks = Vec::new();
    let mut benchmarks = Map::new();

    let jbc = run_benchmark_jbc_self_prop(&opts.repo_root, opts.backend, opts.bench_gpu, n_samples, seed)?;
    let journee = run_benchmark_journee_strip(&opts.repo_root, opts.backend, opts.bench_gpu, n_samples, seed)?;

    let mut used_backend = "c".to_string();
    for (name, res) in [("jbc_self_prop", jbc), ("journee_strip", journee)] {
        if res.backend == "metal" {
            used_backend = "metal".to_string();
        }
        let grad_err = res.grad_vs_fd_max_rel_err;
        let grad_ok = grad_err.is_finite() && grad_err < 1e-4;
        checks.push(CheckLine::check(
            grad_ok,
            format!("{name} @grad VJP vs central-FD sensitivity parity ({grad_err:.2e} < 1e-4)"),
        ));
        if let Some(gpu_diff) = res.gpu_vs_c99_max_diff {
            let gpu_ok = gpu_diff.is_finite() && gpu_diff < 1e-8;
            checks.push(CheckLine::check(
                gpu_ok,
                format!("{name} Metal GPU vs C99 ensemble parity ({gpu_diff:.2e} < 1e-8)"),
            ));
        }
        if let Some(outs) = res.json["outputs"].as_object() {
            for (qk, qo) in outs {
                if let Some(v) = qo.get("validation") {
                    let u_val = v["u_val_95"].as_f64().unwrap_or(f64::NAN);
                    let ratio = v["abs_err_over_u_val"].as_f64().unwrap_or(f64::NAN);
                    let fin_ok = u_val.is_finite() && u_val > 0.0;
                    checks.push(CheckLine::check(
                        fin_ok,
                        format!("{name}.{qk} U_val finite & positive (|E|/U_val={ratio:.2})"),
                    ));
                }
            }
        }
        benchmarks.insert(name.to_string(), res.json);
    }

    let payload = json!({
        "schema": 1,
        "backend": used_backend,
        "n_samples": n_samples,
        "seed": seed,
        "benchmarks": benchmarks,
    });
    Ok((used_backend, checks, payload))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resolve_repo_root;

    fn assert_near(a: f64, b: f64, tol: f64) {
        assert!(
            (a - b).abs() <= tol,
            "expected {a} ~= {b} within {tol} (diff={})",
            (a - b).abs()
        );
    }

    #[test]
    fn norm_ppf_and_input_param_validation() {
        assert_near(norm_ppf(0.5).unwrap(), 0.0, 1e-12);
        assert_near(norm_ppf(0.975).unwrap(), 1.959_963_984_5, 1e-6);
        assert_near(norm_ppf(0.025).unwrap(), -1.959_963_984_5, 1e-6);
        assert_near(norm_ppf(0.841_344_746).unwrap(), 1.0, 1e-6);
        assert_near(norm_ppf(0.001).unwrap(), -norm_ppf(0.999).unwrap(), 1e-9);
        assert!(norm_ppf(0.0).is_err());
        assert!(norm_ppf(1.0).is_err());

        assert!(InputParam::new("x", InputDist::Normal, 1.0, -0.1, "", "").is_err());
        assert!(InputParam::new("x", InputDist::Uniform, 2.0, 1.0, "", "").is_err());
        assert!(InputParam::new("x", InputDist::Lognormal, -1.0, 0.1, "", "").is_err());
        assert!(InputParam::new("x", InputDist::Normal, f64::NAN, 1.0, "", "").is_err());
        assert!(InputParam::new("x", InputDist::Normal, 1.0, f64::INFINITY, "", "").is_err());

        let p_u = InputParam::new("u", InputDist::Uniform, 2.0, 8.0, "", "").unwrap();
        assert_near(p_u.nominal(), 5.0, 1e-12);
        assert_near(p_u.std(), 6.0 / 12.0_f64.sqrt(), 1e-12);

        let p_ln = InputParam::new("ln", InputDist::Lognormal, 10.0, 0.2, "", "").unwrap();
        assert_near(p_ln.nominal(), 10.0, 1e-12);
        assert_near(p_ln.std(), 2.0, 1e-12);
    }

    #[test]
    fn latin_hypercube_stratification_and_reproducibility() {
        let params = vec![
            InputParam::new("u", InputDist::Uniform, 0.0, 1.0, "", "").unwrap(),
            InputParam::new("n", InputDist::Normal, 10.0, 2.0, "", "").unwrap(),
            InputParam::new("ln", InputDist::Lognormal, 5.0, 0.15, "", "").unwrap(),
        ];
        let n = 64usize;
        let x1 = latin_hypercube_sample(&params, n, 1234).unwrap();
        let x2 = latin_hypercube_sample(&params, n, 1234).unwrap();
        assert_eq!(x1, x2);
        assert_eq!(x1.len(), n);
        assert_eq!(x1[0].len(), 3);

        let mut bins: Vec<usize> = x1.iter().map(|r| (r[0] * (n as f64)).floor() as usize).collect();
        bins.sort();
        assert_eq!(bins, (0..n).collect::<Vec<_>>());

        let col1: Vec<f64> = x1.iter().map(|r| r[1]).collect();
        let s1 = summarize_ensemble(&col1).unwrap();
        assert_near(s1.mean, 10.0, 0.15);
        assert_near(s1.std, 2.0, 0.15);

        let col2: Vec<f64> = x1.iter().map(|r| r[2]).collect();
        let s2 = summarize_ensemble(&col2).unwrap();
        assert_near(s2.mean, 5.0, 0.15);
        assert!(col2.iter().all(|&v| v > 0.0));
    }

    #[test]
    fn first_order_ranking_spearman_and_validation_metric() {
        let params = vec![
            InputParam::new("x1", InputDist::Normal, 0.0, 1.0, "", "").unwrap(),
            InputParam::new("x2", InputDist::Normal, 0.0, 2.0, "", "").unwrap(),
            InputParam::new("x3", InputDist::Normal, 1.0, 0.5, "", "").unwrap(),
        ];
        let x = latin_hypercube_sample(&params, 256, 7).unwrap();
        let y: Vec<f64> = x
            .iter()
            .map(|r| 3.0 * r[0] - 0.5 * r[1] + 0.1 * r[2] * r[2])
            .collect();
        let mut grads = BTreeMap::new();
        grads.insert("x1".to_string(), 3.0);
        grads.insert("x2".to_string(), -0.5);
        grads.insert("x3".to_string(), 0.2);

        let ranking = rank_sensitivities_first_order(&grads, &params, Some(&x), Some(&y));
        let names: Vec<&str> = ranking.iter().map(|r| r.param.as_str()).collect();
        assert_eq!(names, vec!["x1", "x2", "x3"]);
        let total_share: f64 = ranking.iter().map(|r| r.var_share).sum();
        assert_near(total_share, 1.0, 1e-4);
        assert_near(ranking[0].var_share, 9.0 / 10.01, 1e-4);
        assert!(ranking[0].spearman_rho.unwrap() > 0.85);
        assert!(ranking[1].spearman_rho.unwrap() < -0.15);

        let ens = summarize_ensemble(&y).unwrap();
        assert_near(ens.std, 10.01_f64.sqrt(), 0.25);

        let lin: Vec<f64> = (0..101).map(|i| 9.6 + 0.8 * (i as f64) / 100.0).collect();
        let ens2 = summarize_ensemble(&lin).unwrap();
        let vm = validation_metric(&ens2, 10.2, 0.3, 0.4, Some(10.0));
        let expected_u_val = ens2.ci95_half.hypot(0.3_f64.hypot(0.4));
        assert_near(vm.u_val_95, expected_u_val, 1e-12);
        assert_near(vm.err_abs, -0.2, 1e-12);
        assert!(vm.within_u_val);
        assert_near(vm.e1_rel.unwrap(), 0.3 / 10.2, 1e-12);
    }

    #[test]
    fn e1_schema_validation_unit_and_repo_literature() {
        let good = json!({
            "experimental_uncertainty": {
                "schema": 1,
                "confidence_level": 0.95,
                "quantities": {
                    "CT": {
                        "random_rel": 0.006,
                        "bias_rel": 0.008,
                        "combined_rel": 0.010,
                        "n_replicates": 5,
                        "source_note": "ITTC 7.5-02-02-02"
                    }
                },
                "source_note": "Benchmark facility uncertainty report."
            }
        });
        assert!(validate_e1_block(&good, "good.json").is_empty());

        let bad_rss = json!({
            "experimental_uncertainty": {
                "schema": 1,
                "confidence_level": 0.95,
                "quantities": {
                    "CT": {
                        "random_rel": 0.006,
                        "bias_rel": 0.008,
                        "combined_rel": 0.050,
                        "n_replicates": 5,
                        "source_note": "bad rss"
                    }
                },
                "source_note": "bad"
            }
        });
        let probs = validate_e1_block(&bad_rss, "bad.json");
        assert!(probs.iter().any(|p| p.contains("inconsistent with hypot")));

        let bad_small = json!({
            "experimental_uncertainty": {
                "schema": 1,
                "confidence_level": 0.95,
                "quantities": {
                    "CD": {
                        "random_abs": 0.0007,
                        "bias_abs": 0.0006,
                        "combined_abs": 0.0,
                        "n_replicates": true,
                        "source_note": "small abs check"
                    }
                },
                "source_note": "small"
            }
        });
        let small_joined = validate_e1_block(&bad_small, "small.json").join("\n");
        assert!(small_joined.contains("inconsistent with hypot"));
        assert!(small_joined.contains("n_replicates"));

        let root = resolve_repo_root(None).expect("resolve repo root");
        let lit_dir = root.join("validation/literature");
        let mut populated = 0usize;
        let mut all_problems = Vec::new();
        let mut entries: Vec<_> = std::fs::read_dir(&lit_dir)
            .expect("read validation/literature")
            .filter_map(|e| e.ok())
            .filter(|e| e.path().extension().is_some_and(|x| x == "json"))
            .collect();
        entries.sort_by_key(|e| e.file_name());
        for entry in entries {
            let txt = std::fs::read_to_string(entry.path()).expect("read literature json");
            let data: Value = serde_json::from_str(&txt).expect("parse literature json");
            if data.get("experimental_uncertainty").is_some() {
                populated += 1;
                let fname = entry.file_name().to_string_lossy().into_owned();
                all_problems.extend(validate_e1_block(&data, &fname));
            }
        }
        assert!(
            all_problems.is_empty(),
            "Invalid experimental_uncertainty blocks: {all_problems:?}"
        );
        assert!(
            populated >= 8,
            "Expected >= 8 EFD datasets with experimental_uncertainty, found {populated}"
        );
    }
}
