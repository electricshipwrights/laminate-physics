//! Projected L-BFGS-B box-constrained optimizer and central finite-difference `@grad` verifier.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct LbfgsConfig {
    #[serde(default = "default_max_iters")]
    pub max_iters: usize,
    #[serde(default = "default_history")]
    pub history_size: usize,
    #[serde(default = "default_gtol")]
    pub gtol: f64,
}

fn default_max_iters() -> usize {
    25
}
fn default_history() -> usize {
    6
}
fn default_gtol() -> f64 {
    1.0e-7
}

impl Default for LbfgsConfig {
    fn default() -> Self {
        Self {
            max_iters: default_max_iters(),
            history_size: default_history(),
            gtol: default_gtol(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct LbfgsStepRecord {
    pub iter: usize,
    pub objective: f64,
    pub proj_grad_inf: f64,
    pub step_alpha: f64,
    pub x: Vec<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct LbfgsResult {
    pub x: Vec<f64>,
    pub initial_objective: f64,
    pub final_objective: f64,
    pub iterations: usize,
    pub converged: bool,
    pub history: Vec<LbfgsStepRecord>,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn l2_norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

fn proj_grad_inf_norm(x: &[f64], g: &[f64], bounds: &[(f64, f64)]) -> f64 {
    let mut best = 0.0f64;
    for ((&xi, &gi), &(lo, hi)) in x.iter().zip(g.iter()).zip(bounds.iter()) {
        if !xi.is_finite() || !gi.is_finite() {
            return f64::NAN;
        }
        let v = (xi - (xi - gi).clamp(lo, hi)).abs();
        if !v.is_finite() {
            return f64::NAN;
        }
        if v > best {
            best = v;
        }
    }
    best
}

/// Minimizes a differentiable objective `f(x) -> (val, grad)` subject to box `bounds` using
/// active-set projected L-BFGS with Armijo backtracking line search.
pub fn lbfgs_b_minimize<F, E>(
    x0: &[f64],
    bounds: &[(f64, f64)],
    cfg: &LbfgsConfig,
    mut obj_and_grad: F,
) -> Result<LbfgsResult, E>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>), E>,
{
    assert_eq!(x0.len(), bounds.len(), "x0 and bounds must have equal length");
    for (i, &(lo, hi)) in bounds.iter().enumerate() {
        assert!(
            lo.is_finite() && hi.is_finite() && lo <= hi,
            "invalid box bound at coordinate {i}: [{lo}, {hi}]"
        );
    }
    let n = x0.len();
    let mut x: Vec<f64> = x0
        .iter()
        .zip(bounds.iter())
        .map(|(&xi, &(lo, hi))| xi.clamp(lo, hi))
        .collect();
    let (mut f, mut g) = obj_and_grad(&x)?;
    let initial_objective = f;

    let mut history = Vec::with_capacity(cfg.max_iters + 1);
    let mut pg_inf = proj_grad_inf_norm(&x, &g, bounds);
    history.push(LbfgsStepRecord {
        iter: 0,
        objective: f,
        proj_grad_inf: pg_inf,
        step_alpha: 0.0,
        x: x.clone(),
    });

    if !f.is_finite() || !pg_inf.is_finite() {
        return Ok(LbfgsResult {
            x,
            initial_objective,
            final_objective: f,
            iterations: 0,
            converged: false,
            history,
        });
    }

    if pg_inf <= cfg.gtol {
        return Ok(LbfgsResult {
            x,
            initial_objective,
            final_objective: f,
            iterations: 0,
            converged: true,
            history,
        });
    }

    let mut s_hist: Vec<Vec<f64>> = Vec::new();
    let mut y_hist: Vec<Vec<f64>> = Vec::new();
    let mut iterations = 0usize;
    let mut converged = false;

    for it in 1..=cfg.max_iters {
        let free: Vec<bool> = (0..n)
            .map(|i| {
                let (lo, hi) = bounds[i];
                !((x[i] <= lo + 1e-12 && g[i] > 0.0) || (x[i] >= hi - 1e-12 && g[i] < 0.0))
            })
            .collect();
        let g_free: Vec<f64> = (0..n).map(|i| if free[i] { g[i] } else { 0.0 }).collect();
        let g_free_norm = l2_norm(&g_free);

        // Two-loop L-BFGS recursion restricted to currently free coordinates
        let mut q = g_free.clone();
        let k_len = s_hist.len();
        let mut alphas = vec![0.0; k_len];
        let mut rhos = vec![0.0; k_len];

        for k in (0..k_len).rev() {
            let mut sy = 0.0;
            let mut sq = 0.0;
            for i in 0..n {
                if free[i] {
                    sy += s_hist[k][i] * y_hist[k][i];
                    sq += s_hist[k][i] * q[i];
                }
            }
            if sy > 1e-14 {
                rhos[k] = 1.0 / sy;
                alphas[k] = rhos[k] * sq;
                for i in 0..n {
                    if free[i] {
                        q[i] -= alphas[k] * y_hist[k][i];
                    }
                }
            }
        }

        let gamma = if k_len > 0 {
            let last = k_len - 1;
            let mut yy = 0.0;
            let mut sy = 0.0;
            for i in 0..n {
                if free[i] {
                    yy += y_hist[last][i] * y_hist[last][i];
                    sy += s_hist[last][i] * y_hist[last][i];
                }
            }
            if yy > 1e-14 && sy > 1e-14 {
                sy / yy
            } else {
                1.0 / l2_norm(&q).max(1.0)
            }
        } else {
            0.5 / l2_norm(&q).max(1.0)
        };

        let mut r: Vec<f64> = (0..n)
            .map(|i| if free[i] { gamma * q[i] } else { 0.0 })
            .collect();
        for k in 0..k_len {
            if rhos[k] > 0.0 {
                let mut yr = 0.0;
                for i in 0..n {
                    if free[i] {
                        yr += y_hist[k][i] * r[i];
                    }
                }
                let beta = rhos[k] * yr;
                for i in 0..n {
                    if free[i] {
                        r[i] += s_hist[k][i] * (alphas[k] - beta);
                    }
                }
            }
        }

        let sd_dir = || -> Vec<f64> {
            let denom = g_free_norm.max(1.0);
            g_free.iter().map(|&gi| -gi / denom).collect()
        };

        let mut used_lbfgs = k_len > 0;
        let mut d: Vec<f64> = r.into_iter().map(|ri| -ri).collect();
        let d_norm = l2_norm(&d);
        if !d_norm.is_finite() || dot(&g_free, &d) >= -1e-12 * g_free_norm * d_norm.max(1e-12) {
            s_hist.clear();
            y_hist.clear();
            used_lbfgs = false;
            d = sd_dir();
        }

        // Projected Armijo backtracking line search with steepest-descent fallback if L-BFGS stalls.
        let mut alpha = 1.0;
        let mut accepted = false;
        for attempt in 0..2 {
            if attempt == 1 {
                if !used_lbfgs {
                    break;
                }
                s_hist.clear();
                y_hist.clear();
                d = sd_dir();
            }
            alpha = 1.0;
            for _ in 0..24 {
                let x_try: Vec<f64> = (0..n)
                    .map(|i| (x[i] + alpha * d[i]).clamp(bounds[i].0, bounds[i].1))
                    .collect();
                let dx: Vec<f64> = (0..n).map(|i| x_try[i] - x[i]).collect();
                let dx_norm = l2_norm(&dx);
                if dx_norm < 1e-14 {
                    break;
                }
                let g_dx = dot(&g, &dx);
                if !g_dx.is_finite() || g_dx >= 0.0 {
                    alpha *= 0.5;
                    continue;
                }
                let (f_try, g_try) = obj_and_grad(&x_try)?;
                if f_try.is_finite()
                    && g_try.iter().all(|v| v.is_finite())
                    && f_try <= f + 1e-4 * g_dx
                {
                    let dy: Vec<f64> = (0..n).map(|i| g_try[i] - g[i]).collect();
                    let sy = dot(&dx, &dy);
                    if sy > 1e-12 * dx_norm * l2_norm(&dy) {
                        s_hist.push(dx);
                        y_hist.push(dy);
                        if s_hist.len() > cfg.history_size.max(1) {
                            s_hist.remove(0);
                            y_hist.remove(0);
                        }
                    }
                    x = x_try;
                    f = f_try;
                    g = g_try;
                    iterations = it;
                    accepted = true;
                    break;
                }
                alpha *= 0.5;
            }
            if accepted {
                break;
            }
        }

        pg_inf = proj_grad_inf_norm(&x, &g, bounds);
        if accepted {
            history.push(LbfgsStepRecord {
                iter: it,
                objective: f,
                proj_grad_inf: pg_inf,
                step_alpha: alpha,
                x: x.clone(),
            });
        }
        if !f.is_finite() || !pg_inf.is_finite() {
            break;
        }
        if pg_inf <= cfg.gtol {
            converged = true;
            break;
        }
        if !accepted {
            break;
        }
    }

    Ok(LbfgsResult {
        x,
        initial_objective,
        final_objective: f,
        iterations,
        converged,
        history,
    })
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct FdCheckReport {
    pub step_eps: f64,
    pub max_abs_err: f64,
    pub max_rel_err: f64,
    pub analytic_grad: Vec<f64>,
    pub central_fd_grad: Vec<f64>,
}

/// Checks an analytical `@grad` vector against 2nd-order central finite differences.
pub fn verify_central_fd<F, E>(
    x: &[f64],
    analytic_grad: &[f64],
    eps: f64,
    mut eval_primal: F,
) -> Result<FdCheckReport, E>
where
    F: FnMut(&[f64]) -> Result<f64, E>,
{
    let mut x_pert = x.to_vec();
    let mut fd = Vec::with_capacity(x.len());
    let mut max_abs_err = 0.0f64;
    let mut max_rel_err = 0.0f64;

    for i in 0..x.len() {
        let orig = x[i];
        x_pert[i] = orig + eps;
        let fp = eval_primal(&x_pert)?;
        x_pert[i] = orig - eps;
        let fm = eval_primal(&x_pert)?;
        x_pert[i] = orig;

        let dfd = (fp - fm) / (2.0 * eps);
        let ana = analytic_grad[i];
        let abs_e = (ana - dfd).abs();
        let denom = ana.abs().max(dfd.abs()).max(1e-8);
        let rel_e = abs_e / denom;
        max_abs_err = max_abs_err.max(abs_e);
        max_rel_err = max_rel_err.max(rel_e);
        fd.push(dfd);
    }

    Ok(FdCheckReport {
        step_eps: eps,
        max_abs_err,
        max_rel_err,
        analytic_grad: analytic_grad.to_vec(),
        central_fd_grad: fd,
    })
}
