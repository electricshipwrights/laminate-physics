//! Formal Solution Verification utilities (1-to-1 Rust port of `scripts/vv_convergence.py`):
//! 3-grid observed order `p~`, Roy et al. mixed 1st+2nd-order Richardson extrapolation,
//! Roache Grid Convergence Index (GCI) reported strictly as a deterministic bias bound `E4`,
//! and iterative/temporal sensitivity bounds (Oberkampf & Trucano 2002, SAND2002-0529 §3.3.1, §3.3.3).

use serde_json::{Value, json};

#[derive(Clone, Debug, PartialEq)]
pub struct ConvergenceResult {
    pub h: [f64; 3],
    pub u: [f64; 3],
    pub r21: f64,
    pub r32: f64,
    pub classification: &'static str,
    pub p_observed: Option<f64>,
    pub p_used: f64,
    pub fs_used: f64,
    pub u_ext_richardson: f64,
    pub u_ext_mixed: f64,
    pub g1_mixed: f64,
    pub g2_mixed: f64,
    pub mixed_first_order_frac: Option<f64>,
    pub gci_21_abs: f64,
    pub gci_21_rel: Option<f64>,
    pub gci_32_abs: f64,
    pub gci_32_rel: Option<f64>,
    pub asymptotic_ratio: Option<f64>,
    pub in_asymptotic_range: bool,
    pub e4_bias_abs: f64,
    pub e4_bias_rel: Option<f64>,
}

fn clean_opt(x: Option<f64>) -> Value {
    match x {
        Some(v) if v.is_finite() => json!(v),
        _ => Value::Null,
    }
}

fn clean_f64(x: f64) -> Value {
    if x.is_finite() {
        json!(x)
    } else {
        Value::Null
    }
}

impl ConvergenceResult {
    pub fn to_json(&self) -> Value {
        json!({
            "h": self.h,
            "u": self.u,
            "r21": self.r21,
            "r32": self.r32,
            "classification": self.classification,
            "p_observed": clean_opt(self.p_observed),
            "p_used": self.p_used,
            "fs_used": self.fs_used,
            "u_ext_richardson": clean_f64(self.u_ext_richardson),
            "u_ext_mixed": clean_f64(self.u_ext_mixed),
            "g1_mixed": clean_f64(self.g1_mixed),
            "g2_mixed": clean_f64(self.g2_mixed),
            "mixed_first_order_frac": clean_opt(self.mixed_first_order_frac),
            "gci_21_abs": clean_f64(self.gci_21_abs),
            "gci_21_rel": clean_opt(self.gci_21_rel),
            "gci_32_abs": clean_f64(self.gci_32_abs),
            "gci_32_rel": clean_opt(self.gci_32_rel),
            "asymptotic_ratio": clean_opt(self.asymptotic_ratio),
            "in_asymptotic_range": self.in_asymptotic_range,
            "e4_bias_abs": clean_f64(self.e4_bias_abs),
            "e4_bias_rel": clean_opt(self.e4_bias_rel),
        })
    }
}

fn is_close(a: f64, b: f64, rel_tol: f64) -> bool {
    (a - b).abs() <= rel_tol * a.abs().max(b.abs())
}

fn solve_mixed_1st_2nd(h1: f64, h2: f64, h3: f64, u1: f64, u2: f64, u3: f64) -> (f64, f64, f64) {
    let d12 = h1 - h2;
    let d23 = h2 - h3;
    let d13 = h1 - h3;
    let s12 = (u2 - u1) / (-d12);
    let s23 = (u3 - u2) / (-d23);
    let g2 = (s23 - s12) / (-d13);
    let g1 = s12 - g2 * (h1 + h2);
    let u_ext = u1 - g1 * h1 - g2 * (h1 * h1);
    (u_ext, g1, g2)
}

fn solve_observed_order(eps21: f64, eps32: f64, r21: f64, r32: f64) -> Option<f64> {
    let a21 = eps21.abs();
    let a32 = eps32.abs();
    if a21 <= 0.0 || a32 <= 0.0 {
        return None;
    }
    let ratio_e = a32 / a21;
    let s = if eps32 * eps21 > 0.0 { 1.0 } else { -1.0 };

    if is_close(r21, r32, 1.0e-9) {
        return Some(ratio_e.ln() / r21.ln());
    }

    let g = |p: f64| -> f64 {
        let num = r21.powf(p) * (r32.powf(p) - s);
        let den = r21.powf(p) - s;
        if num <= 0.0 || den <= 0.0 {
            return f64::NAN;
        }
        (num / den).ln() - ratio_e.ln()
    };

    let (mut lo, mut hi) = (1.0e-4, 20.0);
    let glo = g(lo);
    let ghi = g(hi);
    if !(glo.is_finite() && ghi.is_finite()) {
        return None;
    }
    if glo > 0.0 {
        return Some(0.0);
    }
    if ghi < 0.0 {
        return Some(hi);
    }
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if g(mid) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Some(0.5 * (lo + hi))
}

pub fn analyze_3grid(
    h_vals: [f64; 3],
    u_vals: [f64; 3],
    formal_order: f64,
    scale: Option<f64>,
    mixed_order: bool,
    asymp_tol: f64,
) -> Result<ConvergenceResult, String> {
    if !(formal_order.is_finite() && formal_order > 0.0) {
        return Err(format!("formal_order must be finite and positive: {formal_order}"));
    }
    if h_vals.iter().any(|x| !x.is_finite()) || u_vals.iter().any(|x| !x.is_finite()) {
        return Err("grid spacings and solution values must be finite".to_string());
    }
    let mut pairs = [(h_vals[0], u_vals[0]), (h_vals[1], u_vals[1]), (h_vals[2], u_vals[2])];
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let [(h1, u1), (h2, u2), (h3, u3)] = pairs;
    if !(h1 > 0.0 && h1 < h2 && h2 < h3) {
        return Err(format!(
            "grid spacings must be strictly positive and distinct: ({h1}, {h2}, {h3})"
        ));
    }

    let r21 = h2 / h1;
    let r32 = h3 / h2;
    let eps21 = u2 - u1;
    let eps32 = u3 - u2;
    let denom_ref = match scale {
        Some(s) if s > 0.0 => s,
        _ => u1.abs(),
    };

    let (u_ext_mixed, g1_m, g2_m) = solve_mixed_1st_2nd(h1, h2, h3, u1, u2, u3);
    let t1_mag = (g1_m * h1).abs();
    let t2_mag = (g2_m * h1 * h1).abs();
    let mixed_frac = if t1_mag + t2_mag > 0.0 {
        Some(t1_mag / (t1_mag + t2_mag))
    } else {
        None
    };

    let tol_zero = 1.0e-14 * u1.abs().max(u2.abs()).max(u3.abs()).max(1.0);
    if eps21.abs() <= tol_zero && eps32.abs() <= tol_zero {
        return Ok(ConvergenceResult {
            h: [h1, h2, h3],
            u: [u1, u2, u3],
            r21,
            r32,
            classification: "exact",
            p_observed: None,
            p_used: formal_order,
            fs_used: 1.25,
            u_ext_richardson: u1,
            u_ext_mixed: u1,
            g1_mixed: 0.0,
            g2_mixed: 0.0,
            mixed_first_order_frac: None,
            gci_21_abs: 0.0,
            gci_21_rel: if denom_ref > 0.0 { Some(0.0) } else { None },
            gci_32_abs: 0.0,
            gci_32_rel: if denom_ref > 0.0 { Some(0.0) } else { None },
            asymptotic_ratio: Some(1.0),
            in_asymptotic_range: true,
            e4_bias_abs: 0.0,
            e4_bias_rel: if denom_ref > 0.0 { Some(0.0) } else { None },
        });
    }

    let (classification, p_obs) = if eps21.abs() <= tol_zero || eps32.abs() <= tol_zero {
        ("oscillatory", None)
    } else if eps21 * eps32 < 0.0 {
        ("oscillatory", solve_observed_order(eps21, eps32, r21, r32))
    } else {
        let min_conv_ratio = r32.ln() / r21.ln();
        let cls = if (eps32.abs() / eps21.abs()) > min_conv_ratio {
            "monotone_convergent"
        } else {
            "monotone_divergent"
        };
        (cls, solve_observed_order(eps21, eps32, r21, r32))
    };

    let r21_pf = r21.powf(formal_order);
    let r32_pf = r32.powf(formal_order);
    let asymp_ratio = if eps21.abs() > tol_zero {
        let gci_21_f = eps21.abs() / (r21_pf - 1.0);
        let gci_32_f = eps32.abs() / (r32_pf - 1.0);
        Some(gci_32_f / (r21_pf * gci_21_f))
    } else {
        None
    };

    let in_asymp = classification == "monotone_convergent"
        && p_obs.is_some_and(|p| (p - formal_order).abs() / formal_order <= asymp_tol)
        && asymp_ratio.is_some_and(|a| (a - 1.0).abs() <= asymp_tol);

    let (p_used, fs) = if in_asymp {
        (p_obs.unwrap().min(formal_order), 1.25)
    } else {
        let pu = if classification == "monotone_convergent" {
            match p_obs {
                Some(p) if p > 0.0 => p.max(0.5).min(formal_order),
                _ => 1.0_f64.min(formal_order),
            }
        } else {
            1.0_f64.min(formal_order)
        };
        (pu, 3.0)
    };

    let r21_p = r21.powf(p_used);
    let r32_p = r32.powf(p_used);
    let u_ext_rich = u1 + (u1 - u2) / (r21_p - 1.0);
    let gci_21_abs = fs * eps21.abs() / (r21_p - 1.0);
    let gci_32_abs = fs * eps32.abs() / (r32_p - 1.0);

    let mut e4_abs = gci_21_abs;
    if classification == "oscillatory" {
        e4_abs = e4_abs.max(1.5 * eps21.abs().max(eps32.abs()));
    }
    if mixed_order {
        e4_abs = e4_abs.max(fs * (u1 - u_ext_mixed).abs());
    }

    let gci_21_rel = if denom_ref > 0.0 {
        Some(gci_21_abs / denom_ref)
    } else {
        None
    };
    let gci_32_rel = if denom_ref > 0.0 {
        Some(gci_32_abs / denom_ref)
    } else {
        None
    };
    let e4_rel = if denom_ref > 0.0 {
        Some(e4_abs / denom_ref)
    } else {
        None
    };

    Ok(ConvergenceResult {
        h: [h1, h2, h3],
        u: [u1, u2, u3],
        r21,
        r32,
        classification,
        p_observed: p_obs,
        p_used,
        fs_used: fs,
        u_ext_richardson: u_ext_rich,
        u_ext_mixed,
        g1_mixed: g1_m,
        g2_mixed: g2_m,
        mixed_first_order_frac: mixed_frac,
        gci_21_abs,
        gci_21_rel,
        gci_32_abs,
        gci_32_rel,
        asymptotic_ratio: asymp_ratio,
        in_asymptotic_range: in_asymp,
        e4_bias_abs: e4_abs,
        e4_bias_rel: e4_rel,
    })
}

#[derive(Clone, Debug)]
pub struct SensitivityBound {
    pub u_base: f64,
    pub u_tight: f64,
    pub diff_abs: f64,
    pub diff_rel: Option<f64>,
}

impl SensitivityBound {
    pub fn to_json(&self) -> Value {
        json!({
            "u_base": self.u_base,
            "u_tight": self.u_tight,
            "diff_abs": self.diff_abs,
            "diff_rel": clean_opt(self.diff_rel),
        })
    }
}

pub fn sensitivity_bound(u_base: f64, u_tight: f64, scale: Option<f64>) -> Result<SensitivityBound, String> {
    if !(u_base.is_finite() && u_tight.is_finite()) {
        return Err("sensitivity_bound inputs must be finite".to_string());
    }
    let diff_abs = (u_tight - u_base).abs();
    let denom = match scale {
        Some(s) if s > 0.0 => s,
        _ => u_tight.abs(),
    };
    let diff_rel = if denom > 0.0 {
        Some(diff_abs / denom)
    } else {
        None
    };
    Ok(SensitivityBound {
        u_base,
        u_tight,
        diff_abs,
        diff_rel,
    })
}

pub fn obs_order(e_coarse: f64, e_fine: f64, ratio: f64) -> f64 {
    if e_coarse <= 0.0 || e_fine <= 0.0 || !e_coarse.is_finite() || !e_fine.is_finite() {
        return f64::NAN;
    }
    (e_coarse / e_fine).ln() / ratio.ln()
}

#[derive(Clone, Debug, PartialEq)]
pub struct Richardson2GridResult {
    pub h: [f64; 2],
    pub u: [f64; 2],
    pub r: f64,
    pub formal_order: f64,
    pub fs_used: f64,
    pub u_ext: f64,
    pub gci_abs: f64,
    pub gci_rel: Option<f64>,
}

impl Richardson2GridResult {
    pub fn to_json(&self) -> Value {
        json!({
            "h": self.h,
            "u": self.u,
            "r": self.r,
            "formal_order": self.formal_order,
            "fs_used": self.fs_used,
            "u_ext": clean_f64(self.u_ext),
            "gci_abs": clean_f64(self.gci_abs),
            "gci_rel": clean_opt(self.gci_rel),
        })
    }
}

/// 2-grid Richardson extrapolation + conservative GCI (`F_s = 3.0` by default per Roache 1998).
pub fn richardson_2grid(
    mut h1: f64,
    mut h2: f64,
    mut u1: f64,
    mut u2: f64,
    formal_order: f64,
    fs: f64,
    scale: Option<f64>,
) -> Result<Richardson2GridResult, String> {
    if ![h1, h2, u1, u2, formal_order, fs]
        .iter()
        .all(|x| x.is_finite())
    {
        return Err("richardson_2grid inputs must be finite".to_string());
    }
    if formal_order <= 0.0 || fs <= 0.0 {
        return Err("formal_order and fs must be positive".to_string());
    }
    if h1 > h2 {
        std::mem::swap(&mut h1, &mut h2);
        std::mem::swap(&mut u1, &mut u2);
    }
    if !(h1 > 0.0 && h1 < h2) {
        return Err("grid spacings must be positive and distinct".to_string());
    }
    let r = h2 / h1;
    let rp = r.powf(formal_order);
    let u_ext = u1 + (u1 - u2) / (rp - 1.0);
    let gci_abs = fs * (u2 - u1).abs() / (rp - 1.0);
    let denom = match scale {
        Some(s) if s.is_finite() && s > 0.0 => s,
        _ => u1.abs(),
    };
    let gci_rel = if denom > 0.0 {
        Some(gci_abs / denom)
    } else {
        None
    };
    Ok(Richardson2GridResult {
        h: [h1, h2],
        u: [u1, u2],
        r,
        formal_order,
        fs_used: fs,
        u_ext,
        gci_abs,
        gci_rel,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(a: f64, b: f64, rel_tol: f64) {
        let diff = (a - b).abs();
        let bound = rel_tol * a.abs().max(b.abs());
        assert!(
            diff <= bound,
            "expected {a} ~= {b} within rel_tol={rel_tol} (diff={diff})"
        );
    }

    #[test]
    fn exact_second_order_uniform_ratio() {
        let u_exact = 2.5;
        let alpha = 1.6;
        let hs = [0.025, 0.05, 0.10];
        let us = hs.map(|h| u_exact + alpha * h * h);
        let res = analyze_3grid(hs, us, 2.0, None, false, 0.25).unwrap();
        assert_eq!(res.classification, "monotone_convergent");
        assert_close(res.p_observed.unwrap(), 2.0, 1e-9);
        assert_close(res.u_ext_richardson, u_exact, 1e-12);
        assert_close(res.u_ext_mixed, u_exact, 1e-12);
        assert!(res.in_asymptotic_range);
        assert_close(res.asymptotic_ratio.unwrap(), 1.0, 1e-9);
        assert_eq!(res.fs_used, 1.25);
        assert_close(res.gci_21_abs, 1.25 * alpha * hs[0] * hs[0], 1e-9);
        assert_eq!(res.e4_bias_abs, res.gci_21_abs);

        let res_rev = analyze_3grid([hs[2], hs[1], hs[0]], [us[2], us[1], us[0]], 2.0, None, false, 0.25).unwrap();
        assert_eq!(res_rev, res);
    }

    #[test]
    fn non_constant_refinement_ratio() {
        let u_exact = 10.0;
        let alpha = -3.0;
        let p_true = 1.75;
        let hs: [f64; 3] = [0.04, 0.06, 0.12];
        let us = hs.map(|h| u_exact + alpha * h.powf(p_true));
        let res = analyze_3grid(hs, us, 2.0, None, false, 0.25).unwrap();
        assert_eq!(res.classification, "monotone_convergent");
        assert_close(res.p_observed.unwrap(), p_true, 1e-6);
        assert_close(res.u_ext_richardson, u_exact, 1e-7);
        assert!(res.in_asymptotic_range);

        let res_gt = analyze_3grid([0.05, 0.10, 0.12], [1.05, 1.10, 1.12], 1.0, None, false, 0.25).unwrap();
        assert_eq!(res_gt.classification, "monotone_convergent");
        assert_close(res_gt.p_observed.unwrap(), 1.0, 1e-6);
        assert!(res_gt.in_asymptotic_range);
        assert_eq!(res_gt.fs_used, 1.25);
    }

    #[test]
    fn asymptotic_range_and_superconvergent_clamping() {
        let hs = [0.025, 0.05, 0.10];
        let us_sub = hs.map(|h| 2.0 + 1.0 * h);
        let res_sub = analyze_3grid(hs, us_sub, 2.0, None, false, 0.25).unwrap();
        assert_eq!(res_sub.classification, "monotone_convergent");
        assert_close(res_sub.p_observed.unwrap(), 1.0, 1e-9);
        assert!(res_sub.asymptotic_ratio.unwrap() < 0.75);
        assert!(!res_sub.in_asymptotic_range);
        assert_eq!(res_sub.fs_used, 3.0);

        let us_sup = [0.041743, 0.041386, 0.039486];
        let res_sup = analyze_3grid([0.015, 0.03, 0.06], us_sup, 2.0, Some(0.041888), false, 0.25).unwrap();
        assert!(res_sup.p_observed.unwrap() > 2.3);
        assert_eq!(res_sup.p_used, 2.0);
        assert!(res_sup.asymptotic_ratio.unwrap() > 1.25);
        assert!(!res_sup.in_asymptotic_range);
        assert_eq!(res_sup.fs_used, 3.0);
        assert!(res_sup.e4_bias_abs > (0.041888 - 0.041743));
    }

    #[test]
    fn mixed_1st_and_2nd_order_roy_eq10() {
        let u_exact = 1.25;
        let g1 = 0.05;
        let g2 = 1.0;
        let hs = [0.01, 0.02, 0.04];
        let us = hs.map(|h| u_exact + g1 * h + g2 * h * h);
        let res = analyze_3grid(hs, us, 2.0, None, true, 0.25).unwrap();
        assert_close(res.u_ext_mixed, u_exact, 1e-12);
        assert_close(res.g1_mixed, g1, 1e-10);
        assert_close(res.g2_mixed, g2, 1e-10);
        assert_close(res.mixed_first_order_frac.unwrap(), 5.0 / 6.0, 1e-9);
        assert!(res.e4_bias_abs >= (us[0] - u_exact).abs());

        let hs_nc = [0.01, 0.02, 0.05];
        let us_nc = hs_nc.map(|h| 1.0 + 0.2 * h - 5.0 * h * h);
        let res_nc = analyze_3grid(hs_nc, us_nc, 2.0, None, true, 0.25).unwrap();
        assert_close(res_nc.u_ext_mixed, 1.0, 1e-12);
        assert!(res_nc.e4_bias_abs >= (us_nc[0] - 1.0).abs());
    }

    #[test]
    fn oscillatory_exact_input_guards_2grid_and_sensitivity() {
        for (hs_o, us_o) in [
            ([0.025, 0.05, 0.10], [1.00, 1.04, 0.96]),
            ([0.02, 0.03, 0.06], [1.00, 1.03, 0.95]),
        ] {
            let res_osc = analyze_3grid(hs_o, us_o, 2.0, None, false, 0.25).unwrap();
            assert_eq!(res_osc.classification, "oscillatory");
            assert!(!res_osc.in_asymptotic_range);
            assert_eq!(res_osc.fs_used, 3.0);
            assert!(
                res_osc.e4_bias_abs
                    >= 1.5 * (us_o[1] - us_o[0]).abs().max((us_o[2] - us_o[1]).abs())
            );
            assert_eq!(res_osc.to_json()["classification"], "oscillatory");
        }

        let res_chance = analyze_3grid([0.025, 0.05, 0.10], [1.00, 1.00, 1.05], 2.0, None, false, 0.25).unwrap();
        assert_eq!(res_chance.classification, "oscillatory");
        assert_eq!(res_chance.fs_used, 3.0);
        assert!(res_chance.e4_bias_abs >= 0.075);

        let res_ex = analyze_3grid([0.025, 0.05, 0.10], [3.0, 3.0, 3.0], 2.0, None, false, 0.25).unwrap();
        assert_eq!(res_ex.classification, "exact");
        assert_eq!(res_ex.e4_bias_abs, 0.0);

        assert!(analyze_3grid([0.025, 0.05, 0.10], [1.0, f64::NAN, 1.2], 2.0, None, false, 0.25).is_err());
        assert!(analyze_3grid([0.025, 0.05, 0.10], [1.0, 1.1, 1.2], 0.0, None, false, 0.25).is_err());
        assert!(richardson_2grid(0.05, 0.10, f64::INFINITY, 1.0, 2.0, 3.0, None).is_err());
        assert!(sensitivity_bound(f64::NAN, 1.0, None).is_err());

        let r2 = richardson_2grid(0.05, 0.10, 1.01, 1.04, 2.0, 3.0, None).unwrap();
        assert_close(r2.u_ext, 1.00, 1e-12);
        assert_close(r2.gci_abs, 3.0 * 0.03 / 3.0, 1e-12);
        let r2_swapped = richardson_2grid(0.10, 0.05, 1.04, 1.01, 2.0, 3.0, None).unwrap();
        assert_eq!(r2_swapped, r2);
        let r2_inf_scale = richardson_2grid(0.05, 0.10, 1.01, 1.04, 2.0, 3.0, Some(f64::INFINITY)).unwrap();
        assert_eq!(r2_inf_scale.gci_rel, r2.gci_rel);

        let sb = sensitivity_bound(1.002, 1.000, None).unwrap();
        assert_close(sb.diff_rel.unwrap(), 0.002, 1e-12);
    }
}
