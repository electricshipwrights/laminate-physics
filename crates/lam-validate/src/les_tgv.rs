//! Native Rust 3D Taylor-Green Vortex Re = 1600 DNS Validation Suite (`lam_les/les.lay`,
//! `les_tgv` suite, replacing `scripts/run_les_taylor_green.py`).
//!
//! Compares HRR D3Q19 LBM turbulence closures (`hrr_nosgs`, `vreman_les`, `wale_les`) on
//! `64^3` and `128^3` periodic lattices against float64 spectral DNS
//! (`lam_les/tgv_dns_re1600_ref.json`, Brachet et al. 1983 / van Rees et al. 2011 / NASA HiOCFD C3.3).

use std::f64::consts::PI;
use std::time::Instant;

use lam_cfd::les::{D3Q19Populations, LesSgsModel, pack_les_ctx};
use lam_cfd::les_gen as lg;
use lam_rt::{Backend, Buffer, Runtime};
use serde_json::{Map, Value, json};

use crate::{CheckLine, ValidateOptions, load_json, max_or_nan, round_dp};

const RE_TGV: f64 = 1600.0;
const U0_LBM: f64 = 0.08; // Ma = 0.08 * sqrt(3) = 0.1386

/// Constructs exact Chapman-Enskog consistent D3Q19 initial populations
/// `f_i(0) = f_i^eq + (1 - omega_0) * f_i^(1)` for the 3D Taylor-Green Vortex on `[0, 2*pi)^3`.
fn build_tgv_initial_cells(n: usize) -> (Vec<lg::Tuple2_9>, f64, f64) {
    let l_ref = (n as f64) / (2.0 * PI);
    let nu0 = (U0_LBM * l_ref) / RE_TGV;
    let omega0 = 1.0 / (0.5 + 3.0 * nu0);
    let gam0 = 1.0 - omega0;
    let inv_l = 1.0 / l_ref;
    let k0 = 2.0 * PI / (n as f64);

    let mut cells = Vec::with_capacity(n * n * n);
    let ep = |wr: f64, b0: f64, cu: f64, f1_val: f64| -> (f64, f64) {
        let ev = wr * (b0 + 4.5 * cu * cu) + gam0 * f1_val;
        let od = 3.0 * wr * cu;
        (ev + od, ev - od)
    };

    for ix in 0..n {
        let x = (ix as f64) * k0;
        let (sx, cx) = x.sin_cos();
        let c2x = (2.0 * x).cos();
        for iy in 0..n {
            let y = (iy as f64) * k0;
            let (sy, cy) = y.sin_cos();
            let c2y = (2.0 * y).cos();
            for iz in 0..n {
                let z = (iz as f64) * k0;
                let (sz, cz) = z.sin_cos();
                let c2z = (2.0 * z).cos();

                let ux = U0_LBM * sx * cy * cz;
                let uy = -U0_LBM * cx * sy * cz;
                let uz = 0.0_f64;

                let p0 = (U0_LBM * U0_LBM / 16.0) * (c2x + c2y) * (c2z + 2.0);
                let rho = 1.0 + 3.0 * p0;

                let dux_dx = (U0_LBM * inv_l) * cx * cy * cz;
                let dux_dy = -(U0_LBM * inv_l) * sx * sy * cz;
                let dux_dz = -(U0_LBM * inv_l) * sx * cy * sz;
                let duy_dx = (U0_LBM * inv_l) * sx * sy * cz;
                let duy_dy = -(U0_LBM * inv_l) * cx * cy * cz;
                let duy_dz = (U0_LBM * inv_l) * cx * sy * sz;

                let fac = -rho / (3.0 * omega0);
                let pxx = fac * (2.0 * dux_dx);
                let pyy = fac * (2.0 * duy_dy);
                let pzz = 0.0_f64;
                let pxy = fac * (dux_dy + duy_dx);
                let pxz = fac * dux_dz;
                let pyz = fac * duy_dz;
                let tr3 = (pxx + pyy + pzz) / 3.0;

                let u2 = ux * ux + uy * uy;
                let b0 = 1.0 - 1.5 * u2;
                let f0 = (1.0 / 3.0) * rho * b0 + gam0 * (-1.5 * tr3);
                let w_ax = (1.0 / 18.0) * rho;
                let w_ed = (1.0 / 36.0) * rho;

                let (fxp, fxm) = ep(w_ax, b0, ux, 0.25 * (pxx - tr3));
                let (fyp, fym) = ep(w_ax, b0, uy, 0.25 * (pyy - tr3));
                let (fzp, fzm) = ep(w_ax, b0, uz, 0.25 * (pzz - tr3));

                let bxy = pxx + pyy - tr3;
                let bxz = pxx + pzz - tr3;
                let byz = pyy + pzz - tr3;
                let (xy_pp, xy_mm) = ep(w_ed, b0, ux + uy, 0.125 * (bxy + 2.0 * pxy));
                let (xy_pm, xy_mp) = ep(w_ed, b0, ux - uy, 0.125 * (bxy - 2.0 * pxy));
                let (xz_pp, xz_mm) = ep(w_ed, b0, ux + uz, 0.125 * (bxz + 2.0 * pxz));
                let (xz_pm, xz_mp) = ep(w_ed, b0, ux - uz, 0.125 * (bxz - 2.0 * pxz));
                let (yz_pp, yz_mm) = ep(w_ed, b0, uy + uz, 0.125 * (byz + 2.0 * pyz));
                let (yz_pm, yz_mp) = ep(w_ed, b0, uy - uz, 0.125 * (byz - 2.0 * pyz));

                let pop = D3Q19Populations {
                    f: [
                        f0, fxp, fxm, fyp, fym, fzp, fzm, xy_pp, xy_mm, xy_pm, xy_mp, xz_pp, xz_mm,
                        xz_pm, xz_mp, yz_pp, yz_mm, yz_pm, yz_mp,
                    ],
                };
                cells.push(lg::Tuple2_9 {
                    _1: pop.to_raw(),
                    _2: lg::Tuple2_10 {
                        _1: lg::Vec3 {
                            x: ux as f32,
                            y: uy as f32,
                            z: uz as f32,
                        },
                        _2: 0.0,
                    },
                });
            }
        }
    }
    (cells, nu0, l_ref)
}

struct SnapshotStats {
    ek: f64,
    enst_res: f64,
    eps_mol: f64,
    nut_mean: f64,
    nut_max: f64,
    all_finite: bool,
}

fn analyze_snapshot(cells: &[lg::Tuple2_9], n: usize, nu0: f64, l_ref: f64) -> SnapshotStats {
    let n3 = n * n * n;
    let mut ux = vec![0.0_f64; n3];
    let mut uy = vec![0.0_f64; n3];
    let mut uz = vec![0.0_f64; n3];
    let mut ek_sum = 0.0_f64;
    let mut nut_sum = 0.0_f64;
    let mut nut_max = 0.0_f64;
    let mut all_finite = true;

    for (idx, c) in cells.iter().enumerate() {
        let f = D3Q19Populations::from_raw(c._1).f;
        let rho_raw: f64 = f.iter().sum();
        let rho = rho_raw.max(1.0e-12);
        let vx = ((f[1] - f[2]) + (f[7] - f[8] + f[9] - f[10]) + (f[11] - f[12] + f[13] - f[14]))
            / rho;
        let vy = ((f[3] - f[4]) + (f[7] - f[8] - f[9] + f[10]) + (f[15] - f[16] + f[17] - f[18]))
            / rho;
        let vz = ((f[5] - f[6]) + (f[11] - f[12] - f[13] + f[14]) + (f[15] - f[16] - f[17] + f[18]))
            / rho;
        let nu_t_raw = c._2._2 as f64;
        if !rho_raw.is_finite()
            || !vx.is_finite()
            || !vy.is_finite()
            || !vz.is_finite()
            || !nu_t_raw.is_finite()
        {
            all_finite = false;
        }
        let nu_t = if nu_t_raw.is_nan() {
            f64::NAN
        } else {
            nu_t_raw.max(0.0)
        };
        ux[idx] = vx;
        uy[idx] = vy;
        uz[idx] = vz;
        ek_sum += rho * (vx * vx + vy * vy + vz * vz);
        nut_sum += nu_t;
        nut_max = max_or_nan(nut_max, nu_t);
    }

    let ek_norm = 0.5 * (ek_sum / (n3 as f64)) / (U0_LBM * U0_LBM);
    let mut enst_sum = 0.0_f64;
    for i in 0..n {
        let ip = (i + 1) % n;
        let im = (i + n - 1) % n;
        for j in 0..n {
            let jp = (j + 1) % n;
            let jm = (j + n - 1) % n;
            for k in 0..n {
                let kp = (k + 1) % n;
                let km = (k + n - 1) % n;
                let idx = |a: usize, b: usize, c: usize| (a * n + b) * n + c;
                let duz_dy = 0.5 * (uz[idx(i, jp, k)] - uz[idx(i, jm, k)]);
                let duy_dz = 0.5 * (uy[idx(i, j, kp)] - uy[idx(i, j, km)]);
                let dux_dz = 0.5 * (ux[idx(i, j, kp)] - ux[idx(i, j, km)]);
                let duz_dx = 0.5 * (uz[idx(ip, j, k)] - uz[idx(im, j, k)]);
                let duy_dx = 0.5 * (uy[idx(ip, j, k)] - uy[idx(im, j, k)]);
                let dux_dy = 0.5 * (ux[idx(i, jp, k)] - ux[idx(i, jm, k)]);
                let wx = duz_dy - duy_dz;
                let wy = dux_dz - duz_dx;
                let wz = duy_dx - dux_dy;
                enst_sum += wx * wx + wy * wy + wz * wz;
            }
        }
    }
    let scale_t = l_ref / U0_LBM;
    let enst_norm = 0.5 * (enst_sum / (n3 as f64)) * (scale_t * scale_t);
    let eps_mol = (2.0 / RE_TGV) * enst_norm;

    SnapshotStats {
        ek: ek_norm,
        enst_res: enst_norm,
        eps_mol,
        nut_mean: (nut_sum / (n3 as f64)) / nu0,
        nut_max: nut_max / nu0,
        all_finite,
    }
}

fn interp_dns(dns_series: &[Value], t_val: f64, key: &str) -> Result<f64, String> {
    if dns_series.is_empty() {
        return Err("empty DNS reference series".to_string());
    }
    let mut prev_t = dns_series[0]["t_star"].as_f64().ok_or("missing t_star")?;
    let mut prev_v = dns_series[0][key].as_f64().ok_or_else(|| format!("missing {key}"))?;
    if t_val <= prev_t {
        return Ok(prev_v);
    }
    for row in dns_series.iter().skip(1) {
        let t = row["t_star"].as_f64().ok_or("missing t_star")?;
        let v = row[key].as_f64().ok_or_else(|| format!("missing {key}"))?;
        if t_val <= t {
            let frac = (t_val - prev_t) / (t - prev_t).max(1.0e-12);
            return Ok(prev_v + frac * (v - prev_v));
        }
        prev_t = t;
        prev_v = v;
    }
    Ok(prev_v)
}

fn max_state_diff(a: &[lg::Tuple2_9], b: &[lg::Tuple2_9]) -> f64 {
    let mut d = 0.0_f64;
    for (ca, cb) in a.iter().zip(b.iter()) {
        let fa = D3Q19Populations::from_raw(ca._1).f;
        let fb = D3Q19Populations::from_raw(cb._1).f;
        for i in 0..19 {
            d = max_or_nan(d, (fa[i] - fb[i]).abs());
        }
        d = max_or_nan(d, (ca._2._1.x as f64 - cb._2._1.x as f64).abs());
        d = max_or_nan(d, (ca._2._1.y as f64 - cb._2._1.y as f64).abs());
        d = max_or_nan(d, (ca._2._1.z as f64 - cb._2._1.z as f64).abs());
        d = max_or_nan(d, (ca._2._2 as f64 - cb._2._2 as f64).abs());
    }
    d
}

#[allow(clippy::too_many_arguments)]
fn run_model_tgv(
    kernels: &lg::LesKernels,
    cpu_kernels: Option<&lg::LesKernels>,
    n: usize,
    init_cells: &[lg::Tuple2_9],
    nu0: f64,
    l_ref: f64,
    dns_series: &[Value],
    sgs: LesSgsModel,
    n_chunks: usize,
    dt_star_chunk: f64,
    parity_steps: usize,
) -> Result<(Value, bool, Option<f64>), String> {
    let rt = kernels.runtime();
    let is_metal = rt.backend().to_string() == "metal";
    let n_cells = n * n * n;
    let t_conv = l_ref / U0_LBM;
    let target_steps: Vec<usize> = (1..=n_chunks)
        .map(|chk| ((chk as f64) * dt_star_chunk * t_conv).round().max(chk as f64) as usize)
        .collect();
    let total_steps = *target_steps.last().unwrap();

    let ctx = pack_les_ctx([n, n, n], nu0, 0.98, sgs, [0.0, 0.0, 0.0], 0.0);
    let bc_fluid: Buffer<i32> = rt.alloc_zeroed(n_cells).map_err(|e| e.to_string())?;

    // Optional C99 vs Metal parity check
    let mut parity_max_diff = None;
    let mut c_bench = Value::Null;
    if parity_steps > 0
        && let Some(kc) = cpu_kernels
    {
        let rt_c = kc.runtime();
        let bc_c: Buffer<i32> = rt_c.alloc_zeroed(n_cells).map_err(|e| e.to_string())?;
        let mut st_c = rt_c
            .buffer_from_slice(init_cells)
            .map_err(|e| e.to_string())?;
        let tc0 = Instant::now();
        for _ in 0..parity_steps {
            st_c = kc
                .les4_d3q19_les_step(&st_c, &bc_c, ctx)
                .map_err(|e| e.to_string())?;
        }
        let c_vec = st_c.to_vec();
        let c_ms = tc0.elapsed().as_secs_f64() * 1000.0;

        let mut st_m = rt
            .buffer_from_slice(init_cells)
            .map_err(|e| e.to_string())?;
        for _ in 0..parity_steps {
            st_m = kernels
                .les4_d3q19_les_step(&st_m, &bc_fluid, ctx)
                .map_err(|e| e.to_string())?;
        }
        let m_vec = st_m.to_vec();
        parity_max_diff = Some(max_state_diff(&c_vec, &m_vec));
        let c_mlups = ((parity_steps * n_cells) as f64) / (c_ms * 1000.0).max(1.0e-9);
        c_bench = json!({
            "steps": parity_steps,
            "cells": n_cells,
            "ms": round_dp(c_ms, 2),
            "ms_per_step": round_dp(c_ms / (parity_steps as f64), 4),
            "mlups": round_dp(c_mlups, 2),
        });
    }

    let mut state = rt
        .buffer_from_slice(init_cells)
        .map_err(|e| e.to_string())?;
    let mut series_raw: Vec<(usize, f64, SnapshotStats)> = Vec::with_capacity(n_chunks + 1);
    let snap0 = analyze_snapshot(init_cells, n, nu0, l_ref);
    let mut all_finite = snap0.all_finite;
    series_raw.push((0, 0.0, snap0));

    let mut total_step_ms = 0.0_f64;
    let mut prev_step = 0usize;
    for &step_now in &target_steps {
        let chunk_steps = step_now - prev_step;
        prev_step = step_now;
        let t0 = Instant::now();
        for _ in 0..chunk_steps {
            state = kernels
                .les4_d3q19_les_step(&state, &bc_fluid, ctx)
                .map_err(|e| e.to_string())?;
        }
        total_step_ms += t0.elapsed().as_secs_f64() * 1000.0;
        let host = state.to_vec();
        let snap = analyze_snapshot(&host, n, nu0, l_ref);
        all_finite &= snap.all_finite;
        series_raw.push((step_now, (step_now as f64) / t_conv, snap));
    }

    // Cross-check final snapshot via compiled `les5_flow_diagnostics` (reusing passed kernels)
    let diag_raw = kernels
        .les5_flow_diagnostics(&state, &bc_fluid, nu0 as f32)
        .map_err(|e| e.to_string())?;
    let m_tot = diag_raw._1._1 as f64;
    let ke_tot = diag_raw._1._2.re as f64;
    let rat_max = diag_raw._1._2.im as f64;
    let mx = diag_raw._2.x as f64;
    let my = diag_raw._2.y as f64;
    let mz = diag_raw._2.z as f64;
    all_finite &= m_tot.is_finite()
        && ke_tot.is_finite()
        && rat_max.is_finite()
        && mx.is_finite()
        && my.is_finite()
        && mz.is_finite();
    let les5_diag = json!({
        "fluid_mass": round_dp(m_tot, 3),
        "ek_norm_from_les5": round_dp(ke_tot / ((n_cells as f64) * U0_LBM * U0_LBM), 6),
        "max_eddy_ratio": round_dp(rat_max, 2),
        "mom_l2": round_dp((mx * mx + my * my + mz * mz).sqrt(), 6),
    });

    // Compute -dEk/dt* and RMSE vs spectral DNS
    let mut series_json = Vec::with_capacity(series_raw.len());
    let mut sq_err_ek = Vec::with_capacity(series_raw.len());
    let mut sq_err_eps = Vec::new();
    let mut peak_eps = f64::NEG_INFINITY;
    let mut peak_t = 0.0_f64;

    for k in 0..series_raw.len() {
        let (step_k, t_k, ref s_k) = series_raw[k];
        let eps_tot = if k == 0 {
            -(series_raw[1].2.ek - s_k.ek) / (series_raw[1].1 - t_k).max(1.0e-12)
        } else if k + 1 == series_raw.len() {
            -(s_k.ek - series_raw[k - 1].2.ek) / (t_k - series_raw[k - 1].1).max(1.0e-12)
        } else {
            -(series_raw[k + 1].2.ek - series_raw[k - 1].2.ek)
                / (series_raw[k + 1].1 - series_raw[k - 1].1).max(1.0e-12)
        };
        if eps_tot.is_nan() || eps_tot > peak_eps {
            peak_eps = eps_tot;
            peak_t = t_k;
        }
        let dns_ek = interp_dns(dns_series, t_k, "ek")?;
        let dns_eps = interp_dns(dns_series, t_k, "eps_dns")?;
        sq_err_ek.push((s_k.ek - dns_ek).powi(2));
        if k > 0 && k + 1 < series_raw.len() {
            sq_err_eps.push((eps_tot - dns_eps).powi(2));
        }
        series_json.push(json!({
            "step": step_k,
            "t_star": round_dp(t_k, 4),
            "ek": round_dp(s_k.ek, 6),
            "enst_res": round_dp(s_k.enst_res, 4),
            "eps_mol": round_dp(s_k.eps_mol, 6),
            "eps_tot": round_dp(eps_tot, 6),
            "eps_sgs": round_dp(eps_tot - s_k.eps_mol, 6),
            "nut_over_nu0_mean": round_dp(s_k.nut_mean, 3),
            "nut_over_nu0_max": round_dp(s_k.nut_max, 2),
        }));
    }

    let rmse_ek = (sq_err_ek.iter().sum::<f64>() / (sq_err_ek.len().max(1) as f64)).sqrt();
    let rmse_eps = if sq_err_eps.is_empty() {
        0.0
    } else {
        (sq_err_eps.iter().sum::<f64>() / (sq_err_eps.len() as f64)).sqrt()
    };
    let ms_per_step = total_step_ms / (total_steps as f64);
    let mlups = ((total_steps * n_cells) as f64) / (total_step_ms * 1000.0).max(1.0e-9);
    let bw_gbs = (mlups * 1.0e6 * 244.0) / 1.0e9;

    let mut obj = Map::new();
    obj.insert("grid_N".into(), json!(n));
    obj.insert("n_cells".into(), json!(n_cells));
    obj.insert("total_steps".into(), json!(total_steps));
    obj.insert("t_star_end".into(), json!(round_dp(series_raw.last().unwrap().1, 4)));
    obj.insert("n_rmse_ek_samples".into(), json!(sq_err_ek.len()));
    obj.insert("n_rmse_eps_samples".into(), json!(sq_err_eps.len()));
    obj.insert("backend".into(), json!(rt.backend().to_string()));
    if is_metal {
        obj.insert("gpu_ms".into(), json!(round_dp(total_step_ms, 2)));
    } else {
        obj.insert("cpu_ms".into(), json!(round_dp(total_step_ms, 2)));
    }
    obj.insert("ms_per_step".into(), json!(round_dp(ms_per_step, 4)));
    obj.insert("mlups".into(), json!(round_dp(mlups, 2)));
    obj.insert("logical_bw_gbs".into(), json!(round_dp(bw_gbs, 2)));
    obj.insert("dram_bw_share_pct".into(), json!(round_dp(100.0 * bw_gbs / 68.25, 1)));
    obj.insert("c_bench".into(), c_bench);
    obj.insert("parity_steps".into(), json!(parity_steps));
    obj.insert("c_vs_metal_max_diff".into(), json!(parity_max_diff));
    obj.insert("peak_dissipation_rate".into(), json!(round_dp(peak_eps, 6)));
    obj.insert("peak_dissipation_t_star".into(), json!(round_dp(peak_t, 3)));
    obj.insert("rmse_ek_vs_dns".into(), json!(round_dp(rmse_ek, 6)));
    obj.insert("rmse_eps_vs_dns".into(), json!(round_dp(rmse_eps, 6)));
    obj.insert("les5_final_check".into(), les5_diag);
    obj.insert("series".into(), Value::Array(series_json));

    Ok((Value::Object(obj), all_finite, parity_max_diff))
}

fn build_same_grid_comparisons(runs: &Map<String, Value>) -> Value {
    let mut out = Map::new();
    for n in [64usize, 128] {
        let sa_key = format!("{n}_sa_urans");
        let Some(sa) = runs.get(&sa_key) else {
            continue;
        };
        let (Some(sa_ek), Some(sa_eps)) = (
            sa.get("rmse_ek_vs_dns").and_then(Value::as_f64),
            sa.get("rmse_eps_vs_dns").and_then(Value::as_f64),
        ) else {
            continue;
        };
        let mut grid_cmp = Map::new();
        for m in ["hrr_nosgs", "vreman_les", "wale_les"] {
            let mk = format!("{n}_{m}");
            if let Some(r) = runs.get(&mk)
                && let (Some(ek_r), Some(ep_r)) = (
                    r.get("rmse_ek_vs_dns").and_then(Value::as_f64),
                    r.get("rmse_eps_vs_dns").and_then(Value::as_f64),
                )
            {
                grid_cmp.insert(
                    m.to_string(),
                    json!({
                        "same_grid_ek_rmse_gain_over_sa": round_dp(sa_ek / ek_r.max(1.0e-12), 2),
                        "same_grid_eps_rmse_gain_over_sa": round_dp(sa_eps / ep_r.max(1.0e-12), 2),
                    }),
                );
            }
        }
        out.insert(format!("{n}^3"), Value::Object(grid_cmp));
    }
    Value::Object(out)
}

/// Fast CI smoke test (`16^3`, 20 steps across `hrr_nosgs`, `vreman_les`, `wale_les`)
/// verifying Chapman-Enskog initialization, `les4_d3q19_les_step`, `les5_flow_diagnostics`,
/// DNS interpolation, monotone energy decay, and optional C99 vs Metal parity.
pub fn run_smoke(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    let sweep_backend = if opts.bench_gpu {
        Backend::Metal
    } else {
        opts.backend
    };
    let rt = Runtime::new(sweep_backend).map_err(|e| e.to_string())?;
    let kernels = lg::LesKernels::new(&rt).map_err(|e| e.to_string())?;
    let backend_name = rt.backend().to_string();

    let cpu_rt_k = if opts.bench_gpu {
        let rtc = Runtime::new(Backend::Cpu).map_err(|e| e.to_string())?;
        let kc = lg::LesKernels::new(&rtc).map_err(|e| e.to_string())?;
        Some((rtc, kc))
    } else {
        None
    };

    let dns_ref = load_json(&opts.repo_root, "lam_les/tgv_dns_re1600_ref.json")?;
    let dns_series = dns_ref["series"]
        .as_array()
        .ok_or("missing lam_les/tgv_dns_re1600_ref.json series")?;

    let (init16, nu0, l_ref) = build_tgv_initial_cells(16);
    let mut checks = Vec::new();
    let mut runs_map = Map::new();

    for (mkey, sgs, par_steps) in [
        ("16_hrr_nosgs", LesSgsModel::None, 0usize),
        ("16_vreman_les", LesSgsModel::Vreman, if opts.bench_gpu { 10 } else { 0 }),
        ("16_wale_les", LesSgsModel::Wale, if opts.bench_gpu { 10 } else { 0 }),
    ] {
        let (val, finite, par_diff) = run_model_tgv(
            &kernels,
            cpu_rt_k.as_ref().map(|(_, k)| k),
            16,
            &init16,
            nu0,
            l_ref,
            dns_series,
            sgs,
            4,
            0.25,
            par_steps,
        )?;
        let e0 = val["series"][0]["ek"].as_f64().unwrap_or(f64::NAN);
        let e_end = val["series"].as_array().unwrap().last().unwrap()["ek"]
            .as_f64()
            .unwrap_or(f64::NAN);
        let les5_e = val["les5_final_check"]["ek_norm_from_les5"]
            .as_f64()
            .unwrap_or(f64::NAN);
        let ek_parity = (e_end - les5_e).abs();
        let par_ok = par_diff.is_none_or(|d| d.is_finite() && d < 1.0e-4);
        let ok = finite
            && e0.is_finite()
            && e_end.is_finite()
            && (e0 - 0.125).abs() < 5.0e-3
            && e_end < e0
            && ek_parity < 5.0e-5
            && par_ok;
        checks.push(CheckLine::check(
            ok,
            format!(
                "TGV smoke {mkey}: E0={e0:.5} -> E_end={e_end:.5}, les5_diff={ek_parity:.2e}{}",
                par_diff
                    .map(|d| format!(", metal_diff={d:.2e}"))
                    .unwrap_or_default()
            ),
        ));
        runs_map.insert(mkey.to_string(), val);
    }

    Ok((backend_name, checks, json!({ "runs": runs_map })))
}

/// Full `64^3` + `128^3` Re = 1600 3D Taylor-Green Vortex DNS validation suite (`les_tgv`),
/// emitting the exact `lam_les/tgv_validation_results.json` schema consumed by `lam-scorecard`.
pub fn run(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    let sweep_backend = if opts.bench_gpu {
        Backend::Metal
    } else {
        opts.backend
    };
    let rt = Runtime::new(sweep_backend).map_err(|e| e.to_string())?;
    let kernels = lg::LesKernels::new(&rt).map_err(|e| e.to_string())?;
    let backend_name = rt.backend().to_string();

    let cpu_rt_k = if opts.bench_gpu {
        let rtc = Runtime::new(Backend::Cpu).map_err(|e| e.to_string())?;
        let kc = lg::LesKernels::new(&rtc).map_err(|e| e.to_string())?;
        Some((rtc, kc))
    } else {
        None
    };

    let dns_ref = load_json(&opts.repo_root, "lam_les/tgv_dns_re1600_ref.json")?;
    let dns_series = dns_ref["series"]
        .as_array()
        .ok_or("missing lam_les/tgv_dns_re1600_ref.json series")?;
    let baselines = load_json(&opts.repo_root, "validation/baselines.json")?;
    let g = &baselines["future_phase_gates"]["L1_les_tgv"];
    let ek_gate = g["ek_rmse_over_e0"].as_f64().unwrap_or(0.05);
    let peak_gate = g["peak_dissipation_rel"].as_f64().unwrap_or(0.15);
    let sgs_ratio_gate = g["sgs_over_no_model_ek_rmse_max"].as_f64().unwrap_or(1.0);

    // Preserve archived URANS baseline runs if present
    let mut runs_map = load_json(&opts.repo_root, "lam_les/tgv_validation_results.json")
        .ok()
        .and_then(|v| v.get("runs").and_then(Value::as_object).cloned())
        .unwrap_or_default();

    let mut checks = Vec::new();
    for (n, par_steps) in [(64usize, 25usize), (128usize, 5usize)] {
        let (init, nu0, l_ref) = build_tgv_initial_cells(n);
        for (mname, sgs, do_par) in [
            ("hrr_nosgs", LesSgsModel::None, false),
            ("vreman_les", LesSgsModel::Vreman, true),
            ("wale_les", LesSgsModel::Wale, true),
        ] {
            let key = format!("{n}_{mname}");
            let ps = if opts.bench_gpu && do_par { par_steps } else { 0 };
            let (val, finite, par_diff) = run_model_tgv(
                &kernels,
                cpu_rt_k.as_ref().map(|(_, k)| k),
                n,
                &init,
                nu0,
                l_ref,
                dns_series,
                sgs,
                32,
                0.5,
                ps,
            )?;
            let par_ok = par_diff.is_none_or(|d| d.is_finite() && d < 1.0e-4);
            let e_end = val["series"]
                .as_array()
                .and_then(|s| s.last())
                .and_then(|r| r["ek"].as_f64())
                .unwrap_or(f64::NAN);
            let les5_e = val["les5_final_check"]["ek_norm_from_les5"]
                .as_f64()
                .unwrap_or(f64::NAN);
            let ek_parity = (e_end - les5_e).abs();
            checks.push(CheckLine::check(
                finite && par_ok && ek_parity.is_finite() && ek_parity < 5.0e-5,
                format!(
                    "TGV {key}: RMSE(Ek)={:.5}, peak_eps={:.5} at t*={:.2}, les5_diff={ek_parity:.2e}{}",
                    val["rmse_ek_vs_dns"].as_f64().unwrap_or(f64::NAN),
                    val["peak_dissipation_rate"].as_f64().unwrap_or(f64::NAN),
                    val["peak_dissipation_t_star"].as_f64().unwrap_or(f64::NAN),
                    par_diff
                        .map(|d| format!(", parity({ps})={d:.2e}"))
                        .unwrap_or_default()
                ),
            ));
            runs_map.insert(key, val);
        }
    }

    // Check L1_les_tgv DNS accuracy gates on 128^3; report sgs/nosgs ratio diagnostically
    // (full L1_les_tgv target pass/miss scoring including sgs_over_no_model_ek_rmse_max is
    // owned by lam-scorecard, matching scripts/run_les_taylor_green.py).
    let dns_peak = dns_series
        .iter()
        .filter_map(|p| p["eps_dns"].as_f64())
        .fold(f64::NEG_INFINITY, max_or_nan);
    let none_rmse = runs_map["128_hrr_nosgs"]["rmse_ek_vs_dns"]
        .as_f64()
        .unwrap_or(f64::NAN);
    for mname in ["vreman_les", "wale_les"] {
        let r = &runs_map[&format!("128_{mname}")];
        let e0 = r["series"][0]["ek"].as_f64().unwrap_or(f64::NAN);
        let rmse = r["rmse_ek_vs_dns"].as_f64().unwrap_or(f64::NAN);
        let peak = r["peak_dissipation_rate"].as_f64().unwrap_or(f64::NAN);
        let ek_rel = rmse / e0;
        let pk_rel = (peak - dns_peak).abs() / dns_peak;
        let sgs_ratio = rmse / none_rmse;
        checks.push(CheckLine::check(
            ek_rel.is_finite()
                && ek_rel <= ek_gate
                && pk_rel.is_finite()
                && pk_rel <= peak_gate
                && sgs_ratio.is_finite(),
            format!(
                "L1_les_tgv 128_{mname}: Ek_RMSE/E0={ek_rel:.4} (<={ek_gate}), peak_eps_rel={pk_rel:.4} (<={peak_gate}), sgs/nosgs={sgs_ratio:.3} [scorecard target <={sgs_ratio_gate}]"
            ),
        ));
    }

    let same_grid = build_same_grid_comparisons(&runs_map);
    let result = json!({
        "reynolds_number": RE_TGV,
        "u0_lbm": U0_LBM,
        "dns_reference_summary": {
            "generator": dns_ref.get("generator").cloned().unwrap_or_else(|| json!("scripts/gen_tgv_dns_ref.py")),
            "method": dns_ref["method"],
            "peak_eps": dns_ref["peak_eps"],
            "peak_eps_enst": dns_ref["peak_eps_enst"],
            "peak_t_star": dns_ref["peak_t_star"],
        },
        "runs": Value::Object(runs_map),
        "same_grid_comparisons": same_grid,
    });
    Ok((backend_name, checks, result))
}
