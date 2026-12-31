//! Native Rust 3D Geometric MYC-PLIC VOF Grid-Convergence Suite (`lam_vof/vof3d.lay`,
//! `vof_swirl` suite, replacing `scripts/run_vof_convergence.py`).
//!
//! Runs LeVeque (1996) time-reversing 3D swirling deformation of a sphere (`R = 0.15` at
//! `(0.35, 0.35, 0.35)`, period `T = 1.5`, CFL_max = 0.60) using Strang-symmetric
//! `vof4_plic_xyz` + `vof4_plic_zyx` kernels directly on Apple Metal GPU or C99 CPU.

use std::f64::consts::PI;
use std::time::Instant;

use lam_gen_vof3d as vof;
use lam_rt::{Backend, Runtime};
use serde_json::{Map, Value, json};

use crate::{CheckLine, ValidateOptions, load_json, round_dp};

const SPHERE_R: f64 = 0.15;
const SPHERE_CENTER: [f64; 3] = [0.35, 0.35, 0.35];
const PERIOD_T: f64 = 1.5;

fn sphere_area() -> f64 {
    4.0 * PI * SPHERE_R * SPHERE_R
}

fn sphere_exact_vol() -> f64 {
    (4.0 / 3.0) * PI * SPHERE_R.powi(3)
}

/// Builds the exact discrete solenoidal 3D LeVeque (1996) swirling-sphere initial grid
/// via Stokes edge-streamfunction curl and 4x4x4 = 64-point subcell quadrature.
fn build_leveque_3d_grid(n: usize) -> (Vec<vof::Tuple2>, Vec<f32>, f64, f64) {
    let dx = 1.0 / (n as f64);
    let n1 = n + 1;
    let mut sin2_e = vec![0.0_f64; n1];
    for (i, v) in sin2_e.iter_mut().enumerate() {
        let s = (PI * (i as f64) * dx).sin();
        *v = s * s;
    }
    let mut int_sin2pi = vec![0.0_f64; n];
    for (i, v) in int_sin2pi.iter_mut().enumerate() {
        let x0 = (i as f64) * dx;
        let x1 = ((i + 1) as f64) * dx;
        *v = -((2.0 * PI * x1).cos() - (2.0 * PI * x0).cos()) / (2.0 * PI * dx);
    }

    let ez = |i: usize, j: usize, k: usize| -> f64 {
        (1.0 / PI) * sin2_e[i] * sin2_e[j] * int_sin2pi[k]
    };
    let ey = |i: usize, j: usize, k: usize| -> f64 {
        -(1.0 / PI) * sin2_e[i] * int_sin2pi[j] * sin2_e[k]
    };

    let n3 = n * n * n;
    let mut phi_xp = vec![0.0_f64; n3];
    let mut phi_yp = vec![0.0_f64; n3];
    let mut phi_zp = vec![0.0_f64; n3];
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                let idx = (i * n + j) * n + k;
                phi_xp[idx] = ((ez(i + 1, j + 1, k) - ez(i + 1, j, k))
                    - (ey(i + 1, j, k + 1) - ey(i + 1, j, k)))
                    / dx;
                phi_yp[idx] = -(ez(i + 1, j + 1, k) - ez(i, j + 1, k)) / dx;
                phi_zp[idx] = (ey(i + 1, j, k + 1) - ey(i, j, k + 1)) / dx;
            }
        }
    }

    let mut div_max = 0.0_f64;
    for i in 0..n {
        let im = (i + n - 1) % n;
        for j in 0..n {
            let jm = (j + n - 1) % n;
            for k in 0..n {
                let km = (k + n - 1) % n;
                let idx = (i * n + j) * n + k;
                let d = (phi_xp[idx] - phi_xp[(im * n + j) * n + k])
                    + (phi_yp[idx] - phi_yp[(i * n + jm) * n + k])
                    + (phi_zp[idx] - phi_zp[(i * n + j) * n + km]);
                div_max = div_max.max(d.abs());
            }
        }
    }

    let r2_lim = SPHERE_R * SPHERE_R;
    let sub = [0.125_f64, 0.375, 0.625, 0.875];
    let mut alpha0 = vec![0.0_f32; n3];
    let mut cells = Vec::with_capacity(n3);
    for i in 0..n {
        let x0 = (i as f64) * dx;
        for j in 0..n {
            let y0 = (j as f64) * dx;
            for k in 0..n {
                let z0 = (k as f64) * dx;
                let mut cnt = 0u32;
                for &sx in &sub {
                    let dx2 = (x0 + sx * dx - SPHERE_CENTER[0]).powi(2);
                    for &sy in &sub {
                        let dxy2 = dx2 + (y0 + sy * dx - SPHERE_CENTER[1]).powi(2);
                        for &sz in &sub {
                            if dxy2 + (z0 + sz * dx - SPHERE_CENTER[2]).powi(2) <= r2_lim {
                                cnt += 1;
                            }
                        }
                    }
                }
                let a = (cnt as f64 / 64.0) as f32;
                let idx = (i * n + j) * n + k;
                alpha0[idx] = a;
                cells.push(vof::Tuple2::new(
                    vof::Complex { re: a, im: 0.0 },
                    vof::Tuple2_2::new(
                        vof::Complex { re: 1.0, im: 1.0 },
                        vof::Vec3 {
                            x: phi_xp[idx] as f32,
                            y: phi_yp[idx] as f32,
                            z: phi_zp[idx] as f32,
                        },
                    ),
                ));
            }
        }
    }
    (cells, alpha0, dx, div_max)
}

fn step_strang_pairs(
    kernels: &vof::Vof3dKernels,
    init: &[vof::Tuple2],
    n: usize,
    n_pairs: usize,
    dt_dx: f32,
    d_theta: f32,
) -> Result<(Vec<vof::Tuple2>, f64), String> {
    let rt = kernels.runtime();
    let dims = vof::Tuple2_3::new(n as i32, vof::Tuple2_4::new(n as i32, n as i32));
    let cfg = vof::Tuple2_5::new(
        vof::Complex { re: dt_dx, im: d_theta },
        vof::Tuple2_6::new(
            vof::Complex { re: 0.0, im: 0.0 },
            vof::Complex { re: 1.0, im: 2.0 },
        ),
    );
    let mut buf = rt.buffer_from_slice(init).map_err(|e| e.to_string())?;
    let t0 = Instant::now();
    for _ in 0..n_pairs {
        buf = kernels
            .vof4_plic_xyz(&buf, dims, cfg)
            .map_err(|e| e.to_string())?;
        buf = kernels
            .vof4_plic_zyx(&buf, dims, cfg)
            .map_err(|e| e.to_string())?;
    }
    let out = buf.to_vec();
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok((out, ms))
}

fn fit_convergence_order(ns: &[usize], errs: &[f64]) -> f64 {
    let m = ns.len() as f64;
    let lxs: Vec<f64> = ns.iter().map(|&n| (n as f64).ln()).collect();
    let lys: Vec<f64> = errs.iter().map(|&e| e.max(1.0e-30).ln()).collect();
    let mx = lxs.iter().sum::<f64>() / m;
    let my = lys.iter().sum::<f64>() / m;
    let num: f64 = lxs.iter().zip(lys.iter()).map(|(x, y)| (x - mx) * (y - my)).sum();
    let den: f64 = lxs.iter().map(|x| (x - mx).powi(2)).sum();
    -(num / den.max(1.0e-30))
}

/// Runs the 3D LeVeque MYC-PLIC VOF grid-convergence benchmark over `resolutions`
/// (each `n` must be divisible by 4 so half-period steps `5*n/2` are even Strang pairs).
pub fn run_resolutions(
    opts: &ValidateOptions,
    resolutions: &[usize],
) -> Result<(String, Vec<CheckLine>, Value), String> {
    if resolutions.is_empty() || resolutions.iter().any(|&n| n < 8 || (5 * n) % 4 != 0) {
        return Err(format!(
            "vof_swirl resolutions must be >= 8 and divisible by 4 (got {resolutions:?})"
        ));
    }
    let rt = Runtime::new(opts.backend).map_err(|e| e.to_string())?;
    let kernels = vof::Vof3dKernels::new(&rt).map_err(|e| e.to_string())?;
    let backend_name = rt.backend().to_string();

    let baselines = load_json(&opts.repo_root, "validation/baselines.json")?;
    let a1 = &baselines["future_phase_gates"]["A1_vof_advection"];
    let shape_gate = a1["swirl_shape_error_rel"].as_f64().unwrap_or(0.05);
    let thick_gate = a1["swirl_interface_thickness_cells"].as_f64().unwrap_or(1.0);
    let vol_gate = a1["volume_drift_rel"].as_f64().unwrap_or(0.001);
    let order_gate = a1["swirl_convergence_order_min"].as_f64().unwrap_or(1.0);

    let mut checks = Vec::new();
    let mut parity_info = Value::Null;

    // Optional C99 vs Metal parity on 64^3 (or smallest resolution when running smoke subset)
    if opts.bench_gpu {
        let n_par = if resolutions.contains(&64) { 64 } else { resolutions[0] };
        let (cells_p, _, dx_p, _) = build_leveque_3d_grid(n_par);
        let steps_p = 5 * n_par;
        let dt_dx = ((PERIOD_T / (steps_p as f64)) / dx_p) as f32;
        let d_theta = (PI / (steps_p as f64)) as f32;
        let rt_cpu = Runtime::new(Backend::Cpu).map_err(|e| e.to_string())?;
        let k_cpu = vof::Vof3dKernels::new(&rt_cpu).map_err(|e| e.to_string())?;
        let (out_c, c_ms) = step_strang_pairs(&k_cpu, &cells_p, n_par, 10, dt_dx, d_theta)?;

        let rt_gpu = Runtime::new(Backend::Metal).map_err(|e| e.to_string())?;
        let k_gpu = vof::Vof3dKernels::new(&rt_gpu).map_err(|e| e.to_string())?;
        let (out_m, m_ms) = step_strang_pairs(&k_gpu, &cells_p, n_par, 10, dt_dx, d_theta)?;

        let mut max_a_diff = 0.0_f64;
        for (cc, cm) in out_c.iter().zip(out_m.iter()) {
            max_a_diff = max_a_diff.max((cc._1.re as f64 - cm._1.re as f64).abs());
        }
        let speedup = c_ms / m_ms.max(1.0e-6);
        parity_info = json!({
            "n": n_par,
            "steps": 20,
            "cpu_ms": round_dp(c_ms, 2),
            "gpu_ms": round_dp(m_ms, 2),
            "gpu_vs_cpu_speedup": round_dp(speedup, 2),
            "max_alpha_diff": max_a_diff,
        });
        checks.push(CheckLine::check(
            max_a_diff < 1.0e-4,
            format!("VOF {n_par}^3 20-step C99 vs Metal parity: max_alpha_diff={max_a_diff:.3e} (<1e-4, speedup={speedup:.2}x)"),
        ));
    }

    let mut grids_map = Map::new();
    let mut runs_map = Map::new();
    let mut slices_128 = Value::Object(Map::new());
    let mut l1_errs = Vec::with_capacity(resolutions.len());
    let mut max_div_all = 0.0_f64;
    let mut last_rel_l1 = 0.0_f64;
    let mut last_thick = 0.0_f64;
    let mut last_dvol = 0.0_f64;

    let sp_area = sphere_area();
    for &n in resolutions {
        let n_cells = n * n * n;
        let n_steps = 5 * n;
        let half_pairs = (n_steps / 2) / 2;
        let (cells0, alpha0, dx, div_max) = build_leveque_3d_grid(n);
        max_div_all = max_div_all.max(div_max);
        let dv = dx.powi(3);
        let dt = PERIOD_T / (n_steps as f64);
        let dt_dx = (dt / dx) as f32;
        let d_theta = (PI / (n_steps as f64)) as f32;

        let vol0: f64 = alpha0.iter().map(|&a| a as f64).sum::<f64>() * dv;
        let init_blur = alpha0.iter().filter(|&&a| a > 0.1 && a < 0.9).count();
        let init_thick = (init_blur as f64 * dx * dx) / sp_area;

        grids_map.insert(
            n.to_string(),
            json!({
                "n": n,
                "cells": n_cells,
                "state_floats": n_cells * 7,
                "buffer_mb": round_dp((n_cells * 7 * 4) as f64 / (1024.0 * 1024.0), 2),
                "dx": dx,
                "dt": dt,
                "dt_over_dx": round_dp(dt / dx, 4),
                "steps": n_steps,
                "dispatches": 2 * n_steps,
                "total_cell_dispatches": n_cells * 2 * n_steps,
                "initial_vol": vol0,
                "exact_sphere_vol": sphere_exact_vol(),
                "max_discrete_div_phi0": div_max,
                "initial_diffuse_cells": init_blur,
                "initial_thickness_cells": round_dp(init_thick, 3),
            }),
        );

        let (mid_cells, ms1) = step_strang_pairs(&kernels, &cells0, n, half_pairs, dt_dx, d_theta)?;
        let mid_blur = mid_cells.iter().filter(|c| c._1.re > 0.1 && c._1.re < 0.9).count();
        let mid_smooth_vol: f64 = mid_cells
            .iter()
            .map(|c| {
                let a = (c._1.re as f64).clamp(0.0, 1.0);
                4.0 * a * (1.0 - a)
            })
            .sum::<f64>()
            * dv;

        let (end_cells, ms2) =
            step_strang_pairs(&kernels, &mid_cells, n, half_pairs, dt_dx, d_theta)?;
        let wall_ms = ms1 + ms2;
        let ms_per_step = wall_ms / (n_steps as f64);
        let mcups = ((n_steps * n_cells) as f64) / (wall_ms * 1000.0).max(1.0e-9);
        let mdups = mcups;
        let min_bw_gbs = (mdups * 1.0e6 * 56.0) / 1.0e9;

        let mut l1_sum = 0.0_f64;
        let mut vol_end_sum = 0.0_f64;
        let mut end_blur = 0usize;
        let mut end_smooth_sum = 0.0_f64;
        let mut a_min = f64::INFINITY;
        let mut a_max = f64::NEG_INFINITY;
        for (c, &a0) in end_cells.iter().zip(alpha0.iter()) {
            let ae = c._1.re as f64;
            l1_sum += (ae - a0 as f64).abs();
            vol_end_sum += ae;
            if ae > 0.1 && ae < 0.9 {
                end_blur += 1;
            }
            let ac = ae.clamp(0.0, 1.0);
            end_smooth_sum += 4.0 * ac * (1.0 - ac);
            a_min = a_min.min(ae);
            a_max = a_max.max(ae);
        }
        let l1_err = l1_sum * dv;
        let rel_l1_pct = 100.0 * l1_err / vol0;
        let vol_end = vol_end_sum * dv;
        let rel_dvol = (vol_end - vol0) / vol0;
        let end_thick_cells = (end_blur as f64 * dx * dx) / sp_area;
        let end_smooth_thick = (end_smooth_sum * dv) / (sp_area * dx);
        l1_errs.push(l1_err);
        last_rel_l1 = rel_l1_pct / 100.0;
        last_thick = end_thick_cells;
        last_dvol = rel_dvol;

        let mut sc_map = Map::new();
        sc_map.insert(
            "plic_myc_wy".to_string(),
            json!({
                "scheme": "plic_myc_wy",
                "label": "3D Geometric PLIC (MYC + Weymouth-Yue)",
                "l1_error": l1_err,
                "rel_l1_pct": round_dp(rel_l1_pct, 3),
                "mid_diffuse_cells": mid_blur,
                "mid_smooth_blur_vol": mid_smooth_vol,
                "end_diffuse_cells": end_blur,
                "end_thickness_cells": round_dp(end_thick_cells, 3),
                "end_smooth_thickness_cells": round_dp(end_smooth_thick, 3),
                "alpha_min": a_min,
                "alpha_max": a_max,
                "vol_end": vol_end,
                "rel_vol_drift": rel_dvol,
                "gpu_ms": round_dp(wall_ms, 2),
                "wall_ms": round_dp(wall_ms, 2),
                "ms_per_step": round_dp(ms_per_step, 4),
                "mcups": round_dp(mcups, 2),
                "mdups": round_dp(mdups, 2),
                "stage_dispatches_per_step": 1.0,
                "internal_dispatches_per_step": 11,
                "conservative_dram_bw_gbs": round_dp(min_bw_gbs, 2),
            }),
        );
        runs_map.insert(n.to_string(), Value::Object(sc_map));

        if n == 128 {
            let iz_eq = (0.35 * (n as f64)) as usize;
            let mut diag_init = vec![vec![0.0_f64; n]; n];
            let mut diag_mid = vec![vec![0.0_f64; n]; n];
            let mut eq_init = vec![vec![0.0_f64; n]; n];
            let mut eq_end = vec![vec![0.0_f64; n]; n];
            for i in 0..n {
                for j in 0..n {
                    diag_init[i][j] = round_dp(alpha0[(i * n + j) * n + j] as f64, 3);
                    diag_mid[i][j] = round_dp(mid_cells[(i * n + j) * n + j]._1.re as f64, 3);
                    eq_init[i][j] = round_dp(alpha0[(i * n + j) * n + iz_eq] as f64, 3);
                    eq_end[i][j] = round_dp(end_cells[(i * n + j) * n + iz_eq]._1.re as f64, 3);
                }
            }
            slices_128 = json!({
                "iz_equator": iz_eq,
                "z_equator": round_dp((iz_eq as f64 + 0.5) * dx, 5),
                "diag_mid_y_eq_z": { "initial": diag_init, "plic_myc_wy": diag_mid },
                "equator_end_z035": { "initial": eq_init, "plic_myc_wy": eq_end },
            });
        }
    }

    let mut conv_map = Map::new();
    let p_fit = if resolutions.len() >= 2 {
        let p = fit_convergence_order(resolutions, &l1_errs);
        let mut entry = Map::new();
        entry.insert("label".into(), json!("3D Geometric PLIC (MYC + Weymouth-Yue)"));
        entry.insert("order_fit".into(), json!(round_dp(p, 3)));
        for i in 0..(resolutions.len() - 1) {
            let (n1, n2) = (resolutions[i], resolutions[i + 1]);
            let pair_p = (l1_errs[i] / l1_errs[i + 1]).ln() / ((n2 as f64) / (n1 as f64)).ln();
            entry.insert(format!("p_{n1}_{n2}"), json!(round_dp(pair_p, 3)));
        }
        conv_map.insert("plic_myc_wy".into(), Value::Object(entry));
        p
    } else {
        0.0
    };

    checks.push(CheckLine::check(
        max_div_all < 1.0e-13,
        format!("VOF discrete Stokes flux solenoidality: max|div(phi0)|={max_div_all:.2e} (<1e-13)"),
    ));
    let n_finest = *resolutions.last().unwrap();
    let is_full_128 = n_finest >= 128;
    let shape_ok = if is_full_128 {
        last_rel_l1 <= shape_gate
    } else {
        last_rel_l1 < 0.25
    };
    checks.push(CheckLine::check(
        shape_ok,
        format!(
            "VOF {n_finest}^3 LeVeque swirl relative L1 shape error: {:.2}% ({:.4e}, gate <= {:.1}%)",
            last_rel_l1 * 100.0,
            *l1_errs.last().unwrap(),
            if is_full_128 { shape_gate * 100.0 } else { 25.0 }
        ),
    ));
    let thick_lim = if is_full_128 { thick_gate } else { 1.25 };
    checks.push(CheckLine::check(
        last_thick <= thick_lim,
        format!("VOF {n_finest}^3 interface thickness: {last_thick:.3} cells (<= {thick_lim:.2})"),
    ));
    checks.push(CheckLine::check(
        last_dvol.abs() <= vol_gate,
        format!("VOF {n_finest}^3 relative volume drift: {last_dvol:+.2e} (|dV/V0| <= {vol_gate:.1e})"),
    ));
    if resolutions.len() >= 2 {
        checks.push(CheckLine::check(
            p_fit >= order_gate,
            format!(
                "VOF MYC-PLIC empirical convergence order ({resolutions:?}): p_fit={p_fit:.3} (>= {order_gate:.2})"
            ),
        ));
    }

    let result = json!({
        "benchmark": {
            "name": "LeVeque (1996) 3D Time-Reversing Swirling Deformation of a Sphere",
            "sphere_radius": SPHERE_R,
            "sphere_center": SPHERE_CENTER,
            "period_T": PERIOD_T,
            "cfl_max": 0.60,
        },
        "parity_64_20step": parity_info,
        "grids": Value::Object(grids_map),
        "runs": Value::Object(runs_map),
        "convergence": Value::Object(conv_map),
        "slices_128": slices_128,
    });
    Ok((backend_name, checks, result))
}

pub fn run(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    run_resolutions(opts, &[64, 96, 128])
}
