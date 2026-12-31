//! Continuous Validation Metrics (`V` in `[0, 1]`) & Frequency-Domain Seakeeping Metrics.
//!
//! Pure-Rust port of `scripts/vv_metrics.py`, implementing Oberkampf & Trucano (2002,
//! SAND2002-0529 / *Prog. Aerosp. Sci.* 38(3):209-272, §§4.6-4.7 & §5 p. 91):
//!
//! - Eq. (16): Discrete non-canceling continuous metric `V = 1 - (1/n) * sum_i tanh(|y_i - Y_i| / s_i)`.
//! - Eq. (18): Curve-integrated non-canceling continuous metric over non-uniform abscissa `x`.
//! - Eq. (22): Finite-sample Student-t confidence-penalized metric incorporating `std_exp`,
//!   replicate count `N` (`df = N - 1`), and optional correlated experimental bias `bias_exp`.
//! - Nondeterministic computational ensemble support (§4.5).
//! - Frequency-domain spectral/modal validation metric (§5, p. 91) and RAO curve metric.
//! - Scorecard check & suite continuous `V` integration helpers.

use std::f64::consts::PI;

use serde_json::{Map, Value, json};

// ============================================================================
// 1. Pure-Rust Special Functions & Probability Quantiles (Normal & Student-t)
// ============================================================================

/// Lanczos approximation to `ln(Gamma(x))` for `x > 0` (`g = 7, n = 9`, rel err < 1e-15).
/// Uses the recurrence `ln(Gamma(x)) = ln(Gamma(x + 1)) - ln(x)` for `x < 0.5` to prevent
/// catastrophic cancellation and division by zero as `x -> 0+`.
fn lgamma_pos(x: f64) -> f64 {
    if x < 0.5 {
        return lgamma_pos(x + 1.0) - x.ln();
    }
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let z = x - 1.0;
    let mut sum = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        sum += c / (z + i as f64);
    }
    let t = z + 7.5;
    0.5 * (2.0 * PI).ln() + (z + 0.5) * t.ln() - t + sum.ln()
}

/// Pure-Rust error function `erf(x)` via Cody (1969) rational minimax approximation (< 1e-15).
fn erf_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 {
        return 0.0;
    }
    let sign = x.signum();
    let ax = x.abs();
    if ax < 0.46875 {
        const A: [f64; 5] = [
            3.161_123_743_870_565_6e00,
            1.138_641_541_510_501_6e02,
            3.774_852_376_853_020_2e02,
            3.209_377_589_138_469_5e03,
            1.857_777_061_846_031_5e-1,
        ];
        const B: [f64; 4] = [
            2.360_129_095_234_412_1e01,
            2.440_246_379_344_441_7e02,
            1.282_616_526_077_372_3e03,
            2.844_236_833_439_170_6e03,
        ];
        let ysq = ax * ax;
        let mut xnum = A[4] * ysq;
        let mut xden = ysq;
        for i in 0..3 {
            xnum = (xnum + A[i]) * ysq;
            xden = (xden + B[i]) * ysq;
        }
        sign * ax * (xnum + A[3]) / (xden + B[3])
    } else if ax <= 4.0 {
        const C: [f64; 9] = [
            5.641_884_969_886_700_9e-1,
            8.883_149_794_388_375_9e00,
            6.611_919_063_714_162_9e01,
            2.986_351_381_974_001_3e02,
            8.819_522_212_417_690_9e02,
            1.712_047_612_634_070_6e03,
            2.051_078_377_826_071_5e03,
            1.230_339_354_797_997_3e03,
            2.153_115_354_744_038_5e-8,
        ];
        const D: [f64; 8] = [
            1.574_492_611_070_983_5e01,
            1.176_939_508_913_124_9e02,
            5.371_811_018_620_098_6e02,
            1.621_389_574_566_690_2e03,
            3.290_799_235_733_459_6e03,
            4.362_619_090_143_247_2e03,
            3.439_367_674_143_721_6e03,
            1.230_339_354_803_749_4e03,
        ];
        let mut xnum = C[8] * ax;
        let mut xden = ax;
        for i in 0..7 {
            xnum = (xnum + C[i]) * ax;
            xden = (xden + D[i]) * ax;
        }
        let mut res = (xnum + C[7]) / (xden + D[7]);
        let ysq = (ax * 16.0).trunc() / 16.0;
        let del = (ax - ysq) * (ax + ysq);
        res *= (-ysq * ysq).exp() * (-del).exp();
        sign * (1.0 - res)
    } else if ax < 27.0 {
        const P: [f64; 6] = [
            3.053_266_349_612_323_4e-1,
            3.603_448_999_498_044_4e-1,
            1.257_817_261_112_292_5e-1,
            1.608_378_514_874_227_7e-2,
            6.587_491_615_298_378_0e-4,
            1.631_538_713_730_209_8e-2,
        ];
        const Q: [f64; 5] = [
            2.568_520_192_289_822_4e00,
            1.872_952_849_923_460_5e00,
            5.279_051_029_514_284_1e-1,
            6.051_834_131_244_131_9e-2,
            2.335_204_976_268_691_9e-3,
        ];
        let ysq = 1.0 / (ax * ax);
        let mut xnum = P[5] * ysq;
        let mut xden = ysq;
        for i in 0..4 {
            xnum = (xnum + P[i]) * ysq;
            xden = (xden + Q[i]) * ysq;
        }
        let mut res = ysq * (xnum + P[4]) / (xden + Q[4]);
        res = (1.0 / PI.sqrt() - res) / ax;
        let ysq_i = (ax * 16.0).trunc() / 16.0;
        let del = (ax - ysq_i) * (ax + ysq_i);
        res *= (-ysq_i * ysq_i).exp() * (-del).exp();
        sign * (1.0 - res)
    } else {
        sign
    }
}

/// Inverse standard normal CDF (Acklam rational approximation, relative error < 1.15e-9).
pub fn norm_ppf(p: f64) -> Result<f64, String> {
    if !(p > 0.0 && p < 1.0) {
        return Err(format!("p must lie in (0, 1), got {p}"));
    }
    const A: [f64; 6] = [
        -3.969_683_028_665_376e01,
        2.209_460_984_245_205e02,
        -2.759_285_104_469_687e02,
        1.383_577_518_672_690e02,
        -3.066_479_806_614_716e01,
        2.506_628_277_459_239e00,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e01,
        1.615_858_368_580_409e02,
        -1.556_989_798_598_866e02,
        6.680_131_188_771_972e01,
        -1.328_068_155_288_572e01,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-03,
        -3.223_964_580_411_365e-01,
        -2.400_758_277_161_838e00,
        -2.549_732_539_343_734e00,
        4.374_664_141_464_968e00,
        2.938_163_982_698_783e00,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-03,
        3.224_671_290_700_398e-01,
        2.445_134_137_142_996e00,
        3.754_408_661_907_416e00,
    ];
    let p_low = 0.02425;
    let p_high = 1.0 - p_low;
    if p < p_low {
        let q = (-2.0 * p.ln()).sqrt();
        Ok((((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0))
    } else if p <= p_high {
        let q = p - 0.5;
        let r = q * q;
        Ok(
            (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
                / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0),
        )
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        Ok(
            -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
                / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0),
        )
    }
}

/// Modified Lentz continued fraction for the regularized incomplete beta function `I_x(a, b)`.
fn betacf(a: f64, b: f64, x: f64) -> f64 {
    let max_iter = 200;
    let eps = 3.0e-15;
    let fpmin = 1.0e-300;
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < fpmin {
        d = fpmin;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..=max_iter {
        let mf = m as f64;
        let m2 = 2.0 * mf;
        let aa = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < fpmin {
            d = fpmin;
        }
        c = 1.0 + aa / c;
        if c.abs() < fpmin {
            c = fpmin;
        }
        d = 1.0 / d;
        h *= d * c;
        let aa = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if d.abs() < fpmin {
            d = fpmin;
        }
        c = 1.0 + aa / c;
        if c.abs() < fpmin {
            c = fpmin;
        }
        d = 1.0 / d;
        let delta = d * c;
        h *= delta;
        if (delta - 1.0).abs() < eps {
            break;
        }
    }
    h
}

/// Regularized incomplete beta function `I_x(a, b)` for `0 <= x <= 1`.
fn betainc(a: f64, b: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let bt = (lgamma_pos(a + b) - lgamma_pos(a) - lgamma_pos(b)
        + a * x.ln()
        + b * (1.0 - x).ln())
    .exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        bt * betacf(a, b, x) / a
    } else {
        1.0 - bt * betacf(b, a, 1.0 - x) / b
    }
}

/// Cumulative distribution function of Student's t distribution with `df` degrees of freedom.
pub fn student_t_cdf(t: f64, df: f64) -> Result<f64, String> {
    if df.is_nan() || df <= 0.0 {
        return Err(format!("df must be > 0 (or +inf), got {df}"));
    }
    if df.is_infinite() || df >= 1.0e7 {
        return Ok(0.5 * (1.0 + erf_f64(t / 2.0_f64.sqrt())));
    }
    let x = df / (df + t * t);
    let ib = betainc(0.5 * df, 0.5, x);
    Ok(if t >= 0.0 { 1.0 - 0.5 * ib } else { 0.5 * ib })
}

/// Inverse Student-t CDF (quantile) for probability `p` in `(0, 1)` and `df`.
/// Passing `None` or `Some(f64::INFINITY)` returns the standard normal quantile `z_p`.
pub fn student_t_ppf(p: f64, df: Option<f64>) -> Result<f64, String> {
    if !(p > 0.0 && p < 1.0) {
        return Err(format!("p must lie in (0, 1), got {p}"));
    }
    let Some(df_val) = df else {
        return norm_ppf(p);
    };
    if df_val.is_nan() || df_val <= 0.0 {
        return Err(format!("df must be > 0 (or +inf / None), got {df_val}"));
    }
    if df_val.is_infinite() || df_val >= 1.0e7 {
        return norm_ppf(p);
    }
    if p == 0.5 {
        return Ok(0.0);
    }
    if p < 0.5 {
        return Ok(-student_t_ppf(1.0 - p, Some(df_val))?);
    }
    if (df_val - 1.0).abs() == 0.0 {
        return Ok((PI * (p - 0.5)).tan());
    }
    if (df_val - 2.0).abs() == 0.0 {
        let a = 2.0 * p - 1.0;
        return Ok(2.0_f64.sqrt() * a / (1.0 - a * a).max(1e-300).sqrt());
    }

    let mut lo = norm_ppf(p)?.max(0.0);
    let mut hi = (lo * 1.5).max(2.0);
    while student_t_cdf(hi, df_val)? < p {
        hi *= 2.0;
    }
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        if student_t_cdf(mid, df_val)? < p {
            lo = mid;
        } else {
            hi = mid;
        }
        if hi - lo <= 1e-12 * mid.abs().max(1.0) {
            break;
        }
    }
    Ok(0.5 * (lo + hi))
}

// ============================================================================
// 2. Zero-Safe Scale Normalization
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScaleMode {
    PointwiseGuarded,
    Rms,
    MaxAbs,
}

#[derive(Clone, Copy, Debug)]
pub enum ScalesSpec<'a> {
    Auto(ScaleMode),
    Uniform(f64),
    PerPoint(&'a [f64]),
}

/// Zero-safe normalization scale for scalar discrepancies.
pub fn safe_scale(reference: f64, scale: Option<f64>, floor: f64) -> Result<f64, String> {
    if let Some(s) = scale {
        if !s.is_finite() || s <= 0.0 {
            return Err(format!("scale must be finite and > 0, got {s}"));
        }
        return Ok(s);
    }
    if !reference.is_finite() {
        return Err(format!("reference must be finite, got {reference}"));
    }
    Ok(reference.abs().max(floor))
}

/// Per-point zero-safe normalization scales for a reference curve `Y(x)`.
pub fn curve_scales(
    y_ref: &[f64],
    mode: ScaleMode,
    guard_frac: f64,
    floor: f64,
) -> Result<Vec<f64>, String> {
    if y_ref.is_empty() {
        return Err("y_ref must be non-empty".to_string());
    }
    if !y_ref.iter().all(|v| v.is_finite()) {
        return Err("y_ref contains non-finite values".to_string());
    }
    let peak = y_ref.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    match mode {
        ScaleMode::PointwiseGuarded => {
            let guard = (guard_frac * peak).max(floor);
            Ok(y_ref.iter().map(|&v| v.abs().max(guard)).collect())
        }
        ScaleMode::Rms => {
            let rms = (y_ref.iter().map(|&v| v * v).sum::<f64>() / y_ref.len() as f64).sqrt();
            Ok(vec![rms.max(floor); y_ref.len()])
        }
        ScaleMode::MaxAbs => Ok(vec![peak.max(floor); y_ref.len()]),
    }
}

fn resolve_scales(y_ref: &[f64], spec: ScalesSpec<'_>, floor: f64) -> Result<Vec<f64>, String> {
    match spec {
        ScalesSpec::Auto(mode) => curve_scales(y_ref, mode, 0.1, floor),
        ScalesSpec::Uniform(s) => {
            let sv = safe_scale(0.0, Some(s), floor)?;
            Ok(vec![sv; y_ref.len()])
        }
        ScalesSpec::PerPoint(sc) => {
            if sc.len() != y_ref.len() {
                return Err(format!(
                    "scales length ({}) must match y_ref length ({})",
                    sc.len(),
                    y_ref.len()
                ));
            }
            sc.iter().map(|&s| safe_scale(0.0, Some(s), floor)).collect()
        }
    }
}

fn trapz_strict(x: &[f64], f: &[f64]) -> Result<f64, String> {
    if x.len() != f.len() || x.len() < 2 {
        return Err("Curve integration requires matching x and f slices of length >= 2".to_string());
    }
    let mut area = 0.0;
    for i in 0..(x.len() - 1) {
        let dx = x[i + 1] - x[i];
        if dx <= 0.0 || !dx.is_finite() {
            return Err(format!(
                "x must be strictly increasing and finite at index {i}: {} -> {}",
                x[i],
                x[i + 1]
            ));
        }
        area += 0.5 * (f[i] + f[i + 1]) * dx;
    }
    Ok(area)
}

// ============================================================================
// 3. Oberkampf & Trucano (2002) Continuous Validation Metrics V in [0, 1]
// ============================================================================

/// Oberkampf & Trucano (2002, Eq. 16) discrete non-canceling validation metric `V` in `[0, 1]`.
pub fn metric_discrete(
    y_sim: &[f64],
    y_ref: &[f64],
    scales: ScalesSpec<'_>,
) -> Result<f64, String> {
    if y_sim.len() != y_ref.len() || y_sim.is_empty() {
        return Err("y_sim and y_ref must be non-empty sequences of equal length".to_string());
    }
    if !y_sim.iter().all(|v| v.is_finite()) || !y_ref.iter().all(|v| v.is_finite()) {
        return Err("y_sim and y_ref must contain only finite values".to_string());
    }
    let sc = resolve_scales(y_ref, scales, 1e-12)?;
    let mean_tanh = y_sim
        .iter()
        .zip(y_ref.iter())
        .zip(sc.iter())
        .map(|((&a, &b), &s)| ((a - b).abs() / s).tanh())
        .sum::<f64>()
        / (y_sim.len() as f64);
    Ok((1.0 - mean_tanh).clamp(0.0, 1.0))
}

/// Oberkampf & Trucano (2002, Eq. 18) curve-integrated validation metric `V` in `[0, 1]`.
pub fn metric_curve(
    x: &[f64],
    y_sim: &[f64],
    y_ref: &[f64],
    scales: ScalesSpec<'_>,
) -> Result<f64, String> {
    if x.len() != y_sim.len() || x.len() != y_ref.len() || x.len() < 2 {
        return Err("x, y_sim, and y_ref must have identical length >= 2".to_string());
    }
    if !y_sim.iter().all(|v| v.is_finite()) || !y_ref.iter().all(|v| v.is_finite()) {
        return Err("y_sim and y_ref must contain only finite values".to_string());
    }
    let sc = resolve_scales(y_ref, scales, 1e-12)?;
    let integrand: Vec<f64> = y_sim
        .iter()
        .zip(y_ref.iter())
        .zip(sc.iter())
        .map(|((&a, &b), &s)| ((a - b).abs() / s).tanh())
        .collect();
    let span = x[x.len() - 1] - x[0];
    if span <= 0.0 || !span.is_finite() {
        return Err("x span must be positive and finite".to_string());
    }
    let avg_tanh = trapz_strict(x, &integrand)? / span;
    Ok((1.0 - avg_tanh).clamp(0.0, 1.0))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Replicates {
    None,
    Infinite,
    Finite(usize),
}

/// Oberkampf & Trucano (2002, Eq. 22, Fig. 12) finite-sample Student-t validation metric `V` in `[0, 1]`.
#[allow(clippy::too_many_arguments)]
pub fn metric_student_t(
    y_sim: &[f64],
    y_ref: &[f64],
    std_exp: &[f64],
    n_replicates: &[Replicates],
    confidence: f64,
    bias_exp: Option<&[f64]>,
    scales: ScalesSpec<'_>,
    x: Option<&[f64]>,
) -> Result<f64, String> {
    if !(confidence > 0.0 && confidence < 1.0) {
        return Err(format!("confidence must lie in (0, 1), got {confidence}"));
    }
    let n = y_sim.len();
    if n == 0 || y_ref.len() != n {
        return Err("y_sim and y_ref must be non-empty sequences of equal length".to_string());
    }
    if !y_sim.iter().all(|v| v.is_finite()) || !y_ref.iter().all(|v| v.is_finite()) {
        return Err("y_sim and y_ref must contain only finite values".to_string());
    }
    if std_exp.len() != n || std_exp.iter().any(|&v| !v.is_finite() || v < 0.0) {
        return Err("std_exp length must match y_ref and contain finite values >= 0".to_string());
    }
    if n_replicates.len() != n {
        return Err("n_replicates length must match y_ref".to_string());
    }
    let biases: Vec<f64> = match bias_exp {
        None => vec![0.0; n],
        Some(bs) => {
            if bs.len() != n || bs.iter().any(|&v| !v.is_finite() || v < 0.0) {
                return Err("bias_exp length must match y_ref and contain finite values >= 0".to_string());
            }
            bs.to_vec()
        }
    };

    let p_tail = 0.5 * (1.0 + confidence);
    let sc = resolve_scales(y_ref, scales, 1e-12)?;
    let mut terms = Vec::with_capacity(n);
    for i in 0..n {
        let ci_rand = match n_replicates[i] {
            Replicates::None => {
                if std_exp[i] > 0.0 {
                    return Err(
                        "n_replicates is required when std_exp > 0 (pass Replicates::Infinite for N -> inf)"
                            .to_string(),
                    );
                }
                0.0
            }
            Replicates::Infinite => 0.0,
            Replicates::Finite(nr) => {
                if nr < 2 {
                    return Err(format!("n_replicates must be >= 2 (or Infinite), got {nr}"));
                }
                let t_crit = student_t_ppf(p_tail, Some((nr - 1) as f64))?;
                t_crit * std_exp[i] / (nr as f64).sqrt()
            }
        };
        let u_exp = ci_rand.hypot(biases[i]);
        terms.push((((y_sim[i] - y_ref[i]).abs() + u_exp) / sc[i]).tanh());
    }

    let avg = if let Some(xv) = x {
        if xv.len() != n || n < 2 {
            return Err("x must match y_ref length (>= 2) when supplied".to_string());
        }
        let span = xv[n - 1] - xv[0];
        if span <= 0.0 || !span.is_finite() {
            return Err("x span must be positive and finite".to_string());
        }
        trapz_strict(xv, &terms)? / span
    } else {
        terms.iter().sum::<f64>() / (n as f64)
    };
    Ok((1.0 - avg).clamp(0.0, 1.0))
}

#[derive(Clone, Debug)]
pub struct NondeterministicMetric {
    pub n_samples: usize,
    pub v_mean: f64,
    pub v_std: f64,
    pub v_min: f64,
    pub v_max: f64,
    pub v_q025: f64,
    pub v_q975: f64,
}

/// Evaluate continuous validation metric `V` across a nondeterministic ensemble (§4.5).
pub fn metric_nondeterministic(
    sim_samples: &[f64],
    y_ref: f64,
    std_exp: f64,
    n_replicates: Replicates,
    confidence: f64,
    bias_exp: f64,
    scale: Option<f64>,
) -> Result<NondeterministicMetric, String> {
    if sim_samples.len() < 2 {
        return Err("sim_samples must contain at least 2 finite realizations".to_string());
    }
    if !std_exp.is_finite() || std_exp < 0.0 {
        return Err(format!("std_exp must be finite >= 0, got {std_exp}"));
    }
    if !bias_exp.is_finite() || bias_exp < 0.0 {
        return Err(format!("bias_exp must be finite >= 0, got {bias_exp}"));
    }
    let s_val = safe_scale(y_ref, scale, 1e-12)?;
    let mut vs = Vec::with_capacity(sim_samples.len());
    for &y_k in sim_samples {
        let v_k = if std_exp > 0.0 || bias_exp > 0.0 {
            metric_student_t(
                &[y_k],
                &[y_ref],
                &[std_exp],
                &[n_replicates],
                confidence,
                Some(&[bias_exp]),
                ScalesSpec::Uniform(s_val),
                None,
            )?
        } else {
            metric_discrete(&[y_k], &[y_ref], ScalesSpec::Uniform(s_val))?
        };
        vs.push(v_k);
    }
    vs.sort_by(|a, b| a.total_cmp(b));
    let m = vs.len();
    let mean_v = vs.iter().sum::<f64>() / (m as f64);
    let var_v = vs.iter().map(|&v| (v - mean_v).powi(2)).sum::<f64>() / ((m - 1) as f64);
    let quantile = |q: f64| -> f64 {
        let pos = q * ((m - 1) as f64);
        let lo = pos.floor() as usize;
        let hi = (lo + 1).min(m - 1);
        let frac = pos - (lo as f64);
        vs[lo] * (1.0 - frac) + vs[hi] * frac
    };
    Ok(NondeterministicMetric {
        n_samples: m,
        v_mean: mean_v,
        v_std: var_v.max(0.0).sqrt(),
        v_min: vs[0],
        v_max: vs[m - 1],
        v_q025: quantile(0.025),
        v_q975: quantile(0.975),
    })
}

// ============================================================================
// 4. Frequency-Domain Spectral / Modal Seakeeping Metrics (§5, p. 91)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Window {
    Rect,
    Hann,
}

/// Single-sided DFT frequency grid (Hz), amplitude spectrum `A(f)`, and PSD `S(f)`.
pub fn dft_amplitude_spectrum(
    signal: &[f64],
    dt: f64,
    window: Window,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>), String> {
    let n = signal.len();
    if n < 4 {
        return Err(format!("signal must have at least 4 samples, got {n}"));
    }
    if !dt.is_finite() || dt <= 0.0 {
        return Err(format!("dt must be finite and > 0, got {dt}"));
    }
    if !signal.iter().all(|v| v.is_finite()) {
        return Err("signal contains non-finite values".to_string());
    }
    let nf = n as f64;
    let mean_x = signal.iter().sum::<f64>() / nf;
    let (w, coherent_gain, power_norm) = match window {
        Window::Hann => {
            let w: Vec<f64> = (0..n)
                .map(|i| 0.5 * (1.0 - (2.0 * PI * (i as f64) / nf).cos()))
                .collect();
            let cg = w.iter().sum::<f64>() / nf;
            let pn = w.iter().map(|&wi| wi * wi).sum::<f64>() / nf;
            (w, cg, pn)
        }
        Window::Rect => (vec![1.0; n], 1.0, 1.0),
    };
    let xw: Vec<f64> = signal
        .iter()
        .zip(w.iter())
        .map(|(&v, &wi)| (v - mean_x) * wi)
        .collect();
    let df = 1.0 / (nf * dt);
    let n_bins = n / 2 + 1;
    let mut freqs = Vec::with_capacity(n_bins);
    let mut amps = Vec::with_capacity(n_bins);
    let mut psds = Vec::with_capacity(n_bins);
    let two_pi_over_n = 2.0 * PI / nf;

    for k in 0..n_bins {
        let mut re = 0.0;
        let mut im = 0.0;
        let ang_step = two_pi_over_n * (k as f64);
        for (i, &v) in xw.iter().enumerate() {
            let ang = ang_step * (i as f64);
            re += v * ang.cos();
            im -= v * ang.sin();
        }
        let mag = re.hypot(im);
        let scale_1s = if k == 0 || (n % 2 == 0 && k == n / 2) {
            1.0
        } else {
            2.0
        };
        freqs.push((k as f64) * df);
        amps.push((scale_1s * mag) / (nf * coherent_gain));
        psds.push((scale_1s * mag * mag) / (nf * nf * power_norm * df));
    }
    Ok((freqs, amps, psds))
}

#[derive(Clone, Debug)]
pub struct SpectralMetric {
    pub v_spectral: f64,
    pub v_amp: f64,
    pub v_energy: f64,
    pub v_freq: f64,
    pub m0_sim: f64,
    pub m0_ref: f64,
    pub f_peak_sim: f64,
    pub f_peak_ref: f64,
}

/// Frequency-domain spectral/modal validation metric (Oberkampf & Trucano 2002, §5 p. 91).
pub fn spectral_validation_metric(
    sim_series: &[f64],
    ref_series: &[f64],
    dt: f64,
    f_min: Option<f64>,
    f_max: Option<f64>,
    window: Window,
) -> Result<SpectralMetric, String> {
    if sim_series.len() != ref_series.len() {
        return Err("sim_series and ref_series must have identical length".to_string());
    }
    let (freqs, amp_s, psd_s) = dft_amplitude_spectrum(sim_series, dt, window)?;
    let (_, amp_r, psd_r) = dft_amplitude_spectrum(ref_series, dt, window)?;
    let lo = f_min.unwrap_or(0.0);
    let hi = f_max.unwrap_or(*freqs.last().unwrap());
    let idxs: Vec<usize> = freqs
        .iter()
        .enumerate()
        .filter_map(|(i, &f)| if i > 0 && f >= lo && f <= hi { Some(i) } else { None })
        .collect();
    if idxs.len() < 2 {
        return Err(format!(
            "Frequency band [{lo}, {hi}] Hz contains fewer than 2 AC bins"
        ));
    }
    let df = freqs[1] - freqs[0];
    let amp_l1_err: f64 = idxs.iter().map(|&i| (amp_s[i] - amp_r[i]).abs()).sum();
    let amp_l1_ref: f64 = idxs.iter().map(|&i| amp_r[i].abs()).sum();
    let v_amp = (1.0 - (amp_l1_err / safe_scale(amp_l1_ref, None, 1e-12)?).tanh()).clamp(0.0, 1.0);

    let m0_sim: f64 = idxs.iter().map(|&i| psd_s[i]).sum::<f64>() * df;
    let m0_ref: f64 = idxs.iter().map(|&i| psd_r[i]).sum::<f64>() * df;
    let v_energy =
        (1.0 - ((m0_sim - m0_ref).abs() / safe_scale(m0_ref, None, 1e-12)?).tanh()).clamp(0.0, 1.0);

    // Match Python's `max()` tie-breaking: return the first (lowest-frequency) maximum.
    let first_max_idx = |arr: &[f64]| -> usize {
        let mut best_i = idxs[0];
        let mut best_v = arr[best_i];
        for &i in &idxs[1..] {
            if arr[i] > best_v {
                best_v = arr[i];
                best_i = i;
            }
        }
        best_i
    };
    let idx_ps = first_max_idx(&amp_s);
    let idx_pr = first_max_idx(&amp_r);
    let f_peak_sim = freqs[idx_ps];
    let f_peak_ref = freqs[idx_pr];
    let v_freq = (1.0
        - ((f_peak_sim - f_peak_ref).abs() / safe_scale(f_peak_ref, None, 1e-12)?).tanh())
    .clamp(0.0, 1.0);

    let v_spectral = (0.5 * v_amp + 0.3 * v_energy + 0.2 * v_freq).clamp(0.0, 1.0);
    Ok(SpectralMetric {
        v_spectral,
        v_amp,
        v_energy,
        v_freq,
        m0_sim,
        m0_ref,
        f_peak_sim,
        f_peak_ref,
    })
}

#[derive(Clone, Debug)]
pub struct RaoCurveMetric {
    pub v_eq18: f64,
    pub v_eq22: Option<f64>,
}

/// Frequency-domain RAO transfer-function curve validation metric (Eq. 18 & optional Eq. 22).
pub fn rao_curve_validation_metric(
    x_axis: &[f64],
    rao_sim: &[f64],
    rao_ref: &[f64],
    random_rel: Option<f64>,
    bias_rel: Option<f64>,
    n_replicates: Replicates,
    confidence: f64,
) -> Result<RaoCurveMetric, String> {
    let v_eq18 = metric_curve(
        x_axis,
        rao_sim,
        rao_ref,
        ScalesSpec::Auto(ScaleMode::PointwiseGuarded),
    )?;
    let v_eq22 = if random_rel.is_some() || bias_rel.is_some() {
        let r_rel = random_rel.unwrap_or(0.0);
        let b_rel = bias_rel.unwrap_or(0.0);
        if !(r_rel.is_finite() && r_rel >= 0.0) {
            return Err(format!("random_rel must be finite >= 0, got {r_rel}"));
        }
        if !(b_rel.is_finite() && b_rel >= 0.0) {
            return Err(format!("bias_rel must be finite >= 0, got {b_rel}"));
        }
        let std_exp: Vec<f64> = rao_ref.iter().map(|&r| r.abs() * r_rel).collect();
        let bias_exp: Vec<f64> = rao_ref.iter().map(|&r| r.abs() * b_rel).collect();
        let reps = vec![n_replicates; rao_ref.len()];
        Some(metric_student_t(
            rao_sim,
            rao_ref,
            &std_exp,
            &reps,
            confidence,
            Some(&bias_exp),
            ScalesSpec::Auto(ScaleMode::PointwiseGuarded),
            Some(x_axis),
        )?)
    } else {
        None
    };
    Ok(RaoCurveMetric { v_eq18, v_eq22 })
}

// ============================================================================
// 5. Scorecard Check & Suite Continuous V Integration Helpers
// ============================================================================

fn json_finite_f64(v: Option<&Value>) -> Option<f64> {
    v.and_then(|x| x.as_f64()).filter(|x| x.is_finite())
}

/// Compute scalar Oberkampf & Trucano Eq. (16) continuous metric `V` in `[0, 1]` for one scorecard check.
pub fn check_validation_metric(check: &Value) -> Option<f64> {
    let kind = check.get("kind")?.as_str()?;
    let err = json_finite_f64(check.get("error"))?;
    match kind {
        "rel" => Some((1.0 - err.abs().tanh()).clamp(0.0, 1.0)),
        "abs" => {
            let ref_abs = json_finite_f64(check.get("reference"))
                .map(|v| v.abs())
                .unwrap_or(0.0);
            let tgt_abs = json_finite_f64(check.get("target"))
                .filter(|&v| v > 0.0)
                .map(|v| v.abs())
                .unwrap_or(0.0);
            let e1_abs = json_finite_f64(check.get("e1_uncert"))
                .filter(|&v| v > 0.0)
                .map(|v| v.abs())
                .unwrap_or(0.0);
            let phys_scale = tgt_abs.max(e1_abs);
            if phys_scale <= 0.0 {
                return None;
            }
            let scale = ref_abs.max(phys_scale);
            Some((1.0 - (err.abs() / scale).tanh()).clamp(0.0, 1.0))
        }
        _ => None,
    }
}

fn round6_sig(x: f64) -> f64 {
    if x == 0.0 || !x.is_finite() {
        return x;
    }
    format!("{x:.5e}").parse::<f64>().unwrap_or(x)
}

/// Aggregate continuous `V` and 3-part `(E4, E1, V)` error/uncertainty summary for a suite.
pub fn suite_validation_summary(checks: &[Value]) -> Value {
    let mut all_v = Vec::new();
    let mut emp_v = Vec::new();
    let mut verif_v = Vec::new();
    let mut e1_rels = Vec::new();
    let mut e4_rels = Vec::new();

    for c in checks {
        let vm = match c.get("v_metric") {
            None | Some(Value::Null) => check_validation_metric(c),
            Some(v) => json_finite_f64(Some(v)),
        };
        if let Some(v) = vm {
            all_v.push(v);
            if c.get("vv").and_then(|s| s.as_str()) == Some("empirical_validation") {
                emp_v.push(v);
            } else {
                verif_v.push(v);
            }
        }
        if c.get("kind").and_then(|s| s.as_str()) == Some("rel") {
            if let Some(e1) = json_finite_f64(c.get("e1_uncert")) {
                e1_rels.push(e1.abs());
            }
            for k in ["e4_gci", "e4_shift_spread"] {
                if let Some(e4) = json_finite_f64(c.get(k)) {
                    e4_rels.push(e4.abs());
                }
            }
        }
    }

    let mut out = Map::new();
    out.insert("n_v".to_string(), json!(all_v.len()));
    if !all_v.is_empty() {
        let mean = all_v.iter().sum::<f64>() / (all_v.len() as f64);
        let min = all_v.iter().copied().fold(f64::INFINITY, f64::min);
        out.insert("v_mean".to_string(), json!(round6_sig(mean)));
        out.insert("v_min".to_string(), json!(round6_sig(min)));
    }
    if !emp_v.is_empty() {
        let mean = emp_v.iter().sum::<f64>() / (emp_v.len() as f64);
        let min = emp_v.iter().copied().fold(f64::INFINITY, f64::min);
        out.insert("n_emp_v".to_string(), json!(emp_v.len()));
        out.insert("v_emp_mean".to_string(), json!(round6_sig(mean)));
        out.insert("v_emp_min".to_string(), json!(round6_sig(min)));
    }
    if !verif_v.is_empty() {
        let mean = verif_v.iter().sum::<f64>() / (verif_v.len() as f64);
        out.insert("n_verif_v".to_string(), json!(verif_v.len()));
        out.insert("v_verif_mean".to_string(), json!(round6_sig(mean)));
    }
    if !e1_rels.is_empty() {
        let max_e1 = e1_rels.iter().copied().fold(0.0_f64, f64::max);
        out.insert("e1_max_rel".to_string(), json!(round6_sig(max_e1)));
    }
    if !e4_rels.is_empty() {
        let max_e4 = e4_rels.iter().copied().fold(0.0_f64, f64::max);
        out.insert("e4_max_rel".to_string(), json!(round6_sig(max_e4)));
    }
    Value::Object(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_near(a: f64, b: f64, tol: f64) {
        assert!(
            (a - b).abs() <= tol,
            "expected {a} ~= {b} within {tol} (diff={})",
            (a - b).abs()
        );
    }

    #[test]
    fn student_t_closed_forms_and_tabulated() {
        assert_near(student_t_ppf(0.975, Some(1.0)).unwrap(), (PI * 0.475).tan(), 1e-10);
        assert_near(student_t_ppf(0.975, Some(2.0)).unwrap(), 4.302_652_729_9, 1e-9);
        assert_near(student_t_ppf(0.975, Some(3.0)).unwrap(), 3.182_446_305, 1e-6);
        assert_near(student_t_ppf(0.975, Some(5.0)).unwrap(), 2.570_581_836, 1e-6);
        assert_near(student_t_ppf(0.975, Some(10.0)).unwrap(), 2.228_138_852, 1e-6);
        assert_near(student_t_ppf(0.975, Some(30.0)).unwrap(), 2.042_272_456, 1e-6);
        assert_near(student_t_ppf(0.975, None).unwrap(), 1.959_963_985, 1e-6);
        assert_near(student_t_ppf(0.975, Some(f64::INFINITY)).unwrap(), 1.959_963_985, 1e-6);
        assert_near(
            student_t_ppf(0.025, Some(7.0)).unwrap(),
            -student_t_ppf(0.975, Some(7.0)).unwrap(),
            1e-10,
        );
        assert_eq!(student_t_ppf(0.5, Some(5.0)).unwrap(), 0.0);
        assert_near(student_t_cdf(1.959_963_985, 1e15).unwrap(), 0.975, 1e-6);
        assert_near(student_t_ppf(0.975, Some(1e17)).unwrap(), 1.959_963_985, 1e-6);
        for bad_df in [0.0, -5.0, f64::NEG_INFINITY, f64::NAN] {
            assert!(student_t_ppf(0.975, Some(bad_df)).is_err());
            assert!(student_t_cdf(1.0, bad_df).is_err());
        }
    }

    #[test]
    fn eq16_bounds_monotonicity_and_non_cancellation() {
        let r = [10.0, 20.0, 30.0];
        let auto = ScalesSpec::Auto(ScaleMode::PointwiseGuarded);
        assert_near(metric_discrete(&r, &r, auto).unwrap(), 1.0, 1e-12);
        let v_small = metric_discrete(&[10.5, 21.0, 31.5], &r, auto).unwrap();
        let v_med = metric_discrete(&[12.0, 24.0, 36.0], &r, auto).unwrap();
        let v_large = metric_discrete(&[20.0, 40.0, 60.0], &r, auto).unwrap();
        assert!(1.0 > v_small && v_small > v_med && v_med > v_large && v_large > 0.0);
        assert_near(v_med, 1.0 - 0.20_f64.tanh(), 1e-12);

        let v_opp = metric_discrete(&[12.0, 16.0], &[10.0, 20.0], auto).unwrap();
        assert_near(v_opp, 1.0 - 0.20_f64.tanh(), 1e-12);
        assert!(v_opp < 0.85);
    }

    #[test]
    fn zero_crossing_guarded_normalization() {
        let y_ref = [-2.0, 0.0, 2.0];
        let y_sim = [-2.0, 0.1, 2.0];
        let v = metric_discrete(&y_sim, &y_ref, ScalesSpec::Auto(ScaleMode::PointwiseGuarded)).unwrap();
        assert_near(v, 1.0 - 0.5_f64.tanh() / 3.0, 1e-12);
        assert!(v > 0.0 && v < 1.0);
    }

    #[test]
    fn eq18_curve_integration_nonuniform_and_non_canceling() {
        let x = [0.1, 0.25, 0.6, 1.1];
        let y_ref = [1.0, 2.0, 4.0, 2.0];
        let y_const: Vec<f64> = y_ref.iter().map(|&v| 1.15 * v).collect();
        let auto = ScalesSpec::Auto(ScaleMode::PointwiseGuarded);
        assert_near(metric_curve(&x, &y_const, &y_ref, auto).unwrap(), 1.0 - 0.15_f64.tanh(), 1e-12);

        let y_alt: Vec<f64> = y_ref
            .iter()
            .enumerate()
            .map(|(i, &v)| if i % 2 == 0 { 1.15 * v } else { 0.85 * v })
            .collect();
        assert_near(metric_curve(&x, &y_alt, &y_ref, auto).unwrap(), 1.0 - 0.15_f64.tanh(), 1e-12);

        assert!(metric_curve(&[0.5, 0.5, 1.0], &[1.0, 1.0, 1.0], &[1.0, 1.0, 1.0], auto).is_err());
    }

    #[test]
    fn eq22_student_t_sample_size_monotonicity_and_limit() {
        let y_sim = [10.5, 21.0];
        let y_ref = [10.0, 20.0];
        let std_exp = [0.5, 1.0];
        let auto = ScalesSpec::Auto(ScaleMode::PointwiseGuarded);
        let v_eq16 = metric_discrete(&y_sim, &y_ref, auto).unwrap();

        let ns = [2, 3, 5, 10, 30, 200, 5000];
        let vs: Vec<f64> = ns
            .iter()
            .map(|&n| {
                metric_student_t(
                    &y_sim,
                    &y_ref,
                    &std_exp,
                    &[Replicates::Finite(n), Replicates::Finite(n)],
                    0.95,
                    None,
                    auto,
                    None,
                )
                .unwrap()
            })
            .collect();
        for w in vs.windows(2) {
            assert!(w[0] < w[1], "expected monotonic increase: {} vs {}", w[0], w[1]);
        }
        let expected_n2 = 1.0 - (0.05 + (PI * 0.475).tan() * 0.05 / 2.0_f64.sqrt()).tanh();
        assert_near(vs[0], expected_n2, 1e-10);
        assert!(vs[0] < 0.6 * v_eq16);
        assert_near(*vs.last().unwrap(), v_eq16, 0.002);
        assert_near(
            metric_student_t(
                &y_sim,
                &y_ref,
                &std_exp,
                &[Replicates::Infinite, Replicates::Infinite],
                0.95,
                None,
                auto,
                None,
            )
            .unwrap(),
            v_eq16,
            1e-12,
        );

        let v_tight = metric_student_t(
            &y_sim,
            &y_ref,
            &[0.1, 0.2],
            &[Replicates::Finite(5); 2],
            0.95,
            None,
            auto,
            None,
        )
        .unwrap();
        let v_noisy = metric_student_t(
            &y_sim,
            &y_ref,
            &[1.0, 2.0],
            &[Replicates::Finite(5); 2],
            0.95,
            None,
            auto,
            None,
        )
        .unwrap();
        assert!(v_tight > v_noisy);

        let v_bias = metric_student_t(
            &y_sim,
            &y_ref,
            &std_exp,
            &[Replicates::Finite(5); 2],
            0.95,
            Some(&[0.5, 1.0]),
            auto,
            None,
        )
        .unwrap();
        assert!(v_bias < vs[2]);

        assert!(
            metric_student_t(&y_sim, &y_ref, &std_exp, &[Replicates::None; 2], 0.95, None, auto, None)
                .is_err()
        );
        assert!(
            metric_student_t(&y_sim, &y_ref, &std_exp, &[Replicates::Finite(1); 2], 0.95, None, auto, None)
                .is_err()
        );
    }

    #[test]
    fn nondeterministic_ensemble_metric() {
        let samples = [9.8, 9.9, 10.0, 10.1, 10.2, 10.05, 9.95, 10.15];
        let res = metric_nondeterministic(&samples, 10.0, 0.0, Replicates::None, 0.95, 0.0, None).unwrap();
        assert_eq!(res.n_samples, samples.len());
        assert!(res.v_mean > 0.98);
        assert!(res.v_q025 <= res.v_mean);
        assert!(res.v_q975 >= res.v_mean);
    }

    #[test]
    fn phase_shift_invariance_and_spectral_metrics() {
        let n = 128usize;
        let dt = 0.05;
        let f1 = 5.0 / (n as f64 * dt);
        let f2 = 11.0 / (n as f64 * dt);
        let ref_sig: Vec<f64> = (0..n)
            .map(|i| {
                let ti = i as f64 * dt;
                (2.0 * PI * f1 * ti).cos() + 0.35 * (2.0 * PI * f2 * ti).cos()
            })
            .collect();
        let sim_shifted: Vec<f64> = (0..n)
            .map(|i| {
                let ti = i as f64 * dt;
                (2.0 * PI * f1 * ti + 0.5 * PI).cos() + 0.35 * (2.0 * PI * f2 * ti + 0.8).cos()
            })
            .collect();

        let v_time = metric_discrete(&sim_shifted, &ref_sig, ScalesSpec::Auto(ScaleMode::Rms)).unwrap();
        let spec = spectral_validation_metric(&sim_shifted, &ref_sig, dt, None, None, Window::Rect).unwrap();
        assert!(v_time < 0.55);
        assert_near(spec.v_spectral, 1.0, 1e-9);
        assert_near(spec.v_amp, 1.0, 1e-9);
        assert_near(spec.v_energy, 1.0, 1e-9);
        assert_near(spec.v_freq, 1.0, 1e-9);

        let sim_amp_err: Vec<f64> = sim_shifted.iter().map(|&v| 0.8 * v).collect();
        let spec_err = spectral_validation_metric(&sim_amp_err, &ref_sig, dt, None, None, Window::Rect).unwrap();
        assert!(spec_err.v_spectral < 0.85);
        assert!(spec_err.v_energy < 0.70);

        let zeros = vec![0.0; n];
        let spec_zero = spectral_validation_metric(&zeros, &ref_sig, dt, None, None, Window::Rect).unwrap();
        assert_near(spec_zero.v_amp, 1.0 - 1.0_f64.tanh(), 1e-9);
        assert_near(spec_zero.f_peak_sim, 1.0 / (n as f64 * dt), 1e-12);
        assert!(spec_zero.v_spectral < 0.45);

        let sim_2x: Vec<f64> = ref_sig.iter().map(|&v| 2.0 * v).collect();
        let spec_2x = spectral_validation_metric(&sim_2x, &ref_sig, dt, None, None, Window::Rect).unwrap();
        assert_near(spec_2x.v_amp, 1.0 - 1.0_f64.tanh(), 1e-9);

        let f_single = 4.0 / (n as f64 * dt);
        let ref1: Vec<f64> = (0..n).map(|i| (2.0 * PI * f_single * i as f64 * dt).cos()).collect();
        let sim1: Vec<f64> = ref1.iter().map(|&v| 1.5 * v).collect();
        let ref2: Vec<f64> = (0..(2 * n))
            .map(|i| (2.0 * PI * f_single * i as f64 * (dt / 2.0)).cos())
            .collect();
        let sim2: Vec<f64> = ref2.iter().map(|&v| 1.5 * v).collect();
        assert_near(
            spectral_validation_metric(&sim1, &ref1, dt, None, None, Window::Rect).unwrap().v_amp,
            spectral_validation_metric(&sim2, &ref2, dt / 2.0, None, None, Window::Rect).unwrap().v_amp,
            1e-9,
        );

        let cos_k1: Vec<f64> = (0..n).map(|i| (2.0 * PI * i as f64 / n as f64).cos()).collect();
        let spec_k1 = spectral_validation_metric(&cos_k1, &cos_k1, dt, None, None, Window::Rect).unwrap();
        assert_near(spec_k1.m0_ref, 0.5, 1e-9);
    }

    #[test]
    fn rao_curve_metric_on_journee_wigley_iv() {
        let lams = [0.75, 1.0, 1.25, 1.5, 1.75, 2.0];
        let efd = [0.165, 0.615, 0.905, 0.925, 0.945, 0.96];
        let sim = [0.157, 0.64, 0.89, 0.94, 0.95, 0.97];
        let res_n5 = rao_curve_validation_metric(&lams, &sim, &efd, Some(0.025), Some(0.03), Replicates::Finite(5), 0.95).unwrap();
        let res_ninf = rao_curve_validation_metric(&lams, &sim, &efd, Some(0.025), Some(0.03), Replicates::Infinite, 0.95).unwrap();
        assert!(res_n5.v_eq18 > 0.95);
        assert!(res_n5.v_eq22.unwrap() < res_ninf.v_eq22.unwrap());
        assert!(res_ninf.v_eq22.unwrap() < res_n5.v_eq18);
    }

    #[test]
    fn scorecard_check_and_suite_helpers() {
        let c_rel = json!({"kind": "rel", "error": -0.10, "vv": "empirical_validation", "e1_uncert": 0.02});
        let c_abs_scaled = json!({"kind": "abs", "error": 0.5, "reference": 2.0, "target": 1.0, "vv": "empirical_validation"});
        let c_abs_unscaled = json!({"kind": "abs", "error": -0.0005, "reference": 0.00016, "vv": "empirical_validation"});
        let c_verif = json!({"kind": "rel", "error": 0.0, "vv": "code_verification"});
        let c_bnd = json!({"kind": "bound", "measured": 0.01, "vv": "code_verification", "e4_gci": 0.03});
        let v_rel = check_validation_metric(&c_rel).unwrap();
        let v_abs = check_validation_metric(&c_abs_scaled).unwrap();
        assert_near(v_rel, 1.0 - 0.10_f64.tanh(), 1e-12);
        assert_near(v_abs, 1.0 - 0.25_f64.tanh(), 1e-12);
        assert!(check_validation_metric(&c_abs_unscaled).is_none());
        assert!(check_validation_metric(&c_bnd).is_none());

        let summ = suite_validation_summary(&[c_rel, c_abs_scaled, c_abs_unscaled, c_verif, c_bnd]);
        assert_eq!(summ["n_v"].as_u64().unwrap(), 3);
        assert_eq!(summ["n_emp_v"].as_u64().unwrap(), 2);
        assert_eq!(summ["n_verif_v"].as_u64().unwrap(), 1);
        assert_near(summ["v_emp_mean"].as_f64().unwrap(), 0.5 * (v_rel + v_abs), 1e-4);
        assert_near(summ["v_verif_mean"].as_f64().unwrap(), 1.0, 1e-6);
        assert_near(summ["e1_max_rel"].as_f64().unwrap(), 0.02, 1e-6);

        // Non-numeric explicit `v_metric` must not fall back to recomputing from `error`
        let c_bad_vm = json!({"kind": "rel", "error": 0.0, "v_metric": "bad", "vv": "code_verification"});
        assert_eq!(suite_validation_summary(&[c_bad_vm])["n_v"].as_u64().unwrap(), 0);
    }

    #[test]
    fn edge_cases_lgamma_round6_and_nondet_validation() {
        // Small-x lgamma shift avoids 0/0 and matches -ln(x) + O(x)
        assert_near(lgamma_pos(1e-16), -(1e-16_f64.ln()), 1e-12);
        assert!(lgamma_pos(1e-30).is_finite());

        // round6_sig handles subnormals without overflowing to NaN
        let tiny = round6_sig(1.234567e-310);
        assert!(tiny.is_finite() && tiny > 0.0);
        assert_near(tiny / 1e-310, 1.23457, 1e-4);

        // Negative / NaN std_exp or bias_exp must error in metric_nondeterministic
        let samples = [9.9, 10.0, 10.1];
        assert!(metric_nondeterministic(&samples, 10.0, -0.1, Replicates::None, 0.95, 0.0, None).is_err());
        assert!(metric_nondeterministic(&samples, 10.0, f64::NAN, Replicates::None, 0.95, 0.0, None).is_err());
        assert!(metric_nondeterministic(&samples, 10.0, 0.0, Replicates::None, 0.95, -0.1, None).is_err());
        assert!(metric_nondeterministic(&samples, 10.0, 0.0, Replicates::None, 0.95, f64::NAN, None).is_err());
    }
}
