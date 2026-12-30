//! V&V [A2] (Issue #238) Method of Manufactured Solutions (MMS) & BC/Symmetry/Domain-Size/GCIBM
//! Grid-Shift Consistency Suite (`mms_consistency`, replacing `scripts/validate_mms_and_consistency.py`).
//!
//! Verifies production Laminate v2 kernels (`lam_interfoam`, `lam_hullwave`, `hullwave_rk4`,
//! `hullwave_surface`) across 5 suites and emits the exact JSON schema expected by
//! `scripts/scorecard_suites.py:mms_consistency`:
//! 1. `interfoam_proj`:   uniform periodic, stretched periodic, closed-wall Neumann projection MMS
//! 2. `interfoam_mom`:    uniform & stretched LES/viscous/k-omega SST MMS + 2D TGV temporal order
//! 3. `hullwave_laplace`: uniform & stretched 3D wavy sigma-grid Laplace MMS (`9^3, 17^3, 33^3`)
//! 4. `hullwave_fs_wls`:  Zakharov free-surface RHS (`hw_fs_rhs_f64`) + degree-3 harmonic WLS (`hw_wls_eval_f64`)
//! 5. `consistency`:      hullwave y=0 symmetry & far-field domain-size truncation + interfoam mirror
//!                        symmetry & 3-offset GCIBM shift invariance (uniform + stretched)

use std::f64::consts::PI;

use lam_cfd::interfoam::{make_sdf_cell, pack_dims as pack_if_dims, pack_if_cfg};
use lam_cfd::interfoam_gen as ifg;
use lam_gen_hullwave as hw;
use lam_gen_hullwave_rk4 as rk4;
use lam_gen_hullwave_surface as surf;
use lam_rt::Runtime;
use serde_json::{Value, json};

use crate::solution_verification::{
    A_RAD, CENTER, H_DEPTH, HwBrick, bake_sphere_brick_hw, build_cutcell_rhs, build_hw_brick,
    cell_widths_1d, dipole_grad_mu, dipole_phi_mu, hw_assemble_cutcell, hw_solve_cutcell,
};
use crate::vv_convergence::obs_order;
use crate::{CheckLine, ValidateOptions, max_or_nan};

const RHO_W: f64 = 1000.0;
const NU_W: f64 = 1.0e-6;
const GRAV: f64 = 9.81;

const SST_BETA_STAR: f64 = 0.09;
const SST_BETA1: f64 = 0.075;
const SST_BETA2: f64 = 0.0828;
const SST_GAMMA1: f64 = 5.0 / 9.0;
const SST_GAMMA2: f64 = 0.44;
const SST_SIGMA_K1: f64 = 0.85;
const SST_SIGMA_K2: f64 = 1.0;
const SST_SIGMA_W1: f64 = 0.5;
const SST_SIGMA_W2: f64 = 0.856;
const SST_A1: f64 = 0.31;

fn make_smooth_stretched_1d(n: usize, length: f64, eps: f64) -> (Vec<f64>, Vec<f64>) {
    let mut faces = Vec::with_capacity(n + 1);
    for i in 0..=n {
        let xi = (i as f64) / (n as f64);
        faces.push(length * (xi + (eps / (2.0 * PI)) * (2.0 * PI * xi).sin()));
    }
    let mut centers = Vec::with_capacity(n);
    let mut widths = Vec::with_capacity(n);
    for i in 0..n {
        widths.push(faces[i + 1] - faces[i]);
        centers.push(0.5 * (faces[i] + faces[i + 1]));
    }
    (centers, widths)
}

#[allow(clippy::too_many_arguments)]
fn make_stretched_sdf_cell(
    alpha: f64,
    nu_t: f64,
    gz: f64,
    bc: f64,
    phi: f64,
    chi: f64,
    u: [f64; 3],
    p_rgh: f64,
    open: [f64; 3],
    dxyz: [f64; 3],
) -> ifg::Tuple2_11 {
    ifg::Tuple2_11 {
        _1: make_sdf_cell(alpha, nu_t, gz, bc, phi, chi, u, p_rgh, open),
        _2: ifg::Vec3 {
            x: dxyz[0] as f32,
            y: dxyz[1] as f32,
            z: dxyz[2] as f32,
        },
    }
}

fn empty_far_brick() -> HwBrick {
    build_hw_brick(
        |x, y, z| ((x - 100.0).powi(2) + (y - 100.0).powi(2) + (z - 100.0).powi(2)).sqrt() - 0.1,
        [9, 9, 9],
        [99.8, 99.8, 99.8],
        [0.05, 0.05, 0.05],
        [5, 5, 5],
        [99.8, 99.8, 99.8],
        [0.1, 0.1, 0.1],
        4,
        0.1,
        -1,
        0.0,
    )
}

// =============================================================================
// Suite 1: lam_interfoam Helmholtz-Hodge Projection MMS
// =============================================================================

fn run_interfoam_proj_mms(
    rt: &Runtime,
    ifk: &ifg::InterfoamKernels,
) -> Result<(bool, Value, Vec<CheckLine>), String> {
    let ny = 4usize;
    let dt = 0.01_f64;
    let l = 1.0_f64;
    let twopi = 2.0 * PI / l;
    let p_amp = 10000.0_f64;
    let mut results = serde_json::Map::new();
    let mut checks = Vec::new();
    let mut all_ok = true;

    for (mode, stretched) in [("uniform_periodic", false), ("stretched_periodic", true)] {
        let mut p_errs = [0.0_f64; 3];
        let mut u_errs = [0.0_f64; 3];
        for (gi, &n) in [16usize, 32, 64].iter().enumerate() {
            let dx_ref = l / (n as f64);
            let (xc, dx_v, zc, dz_v) = if stretched {
                let (x, wx) = make_smooth_stretched_1d(n, l, 0.20);
                let (z, wz) = make_smooth_stretched_1d(n, l, 0.20);
                (x, wx, z, wz)
            } else {
                let c: Vec<f64> = (0..n).map(|i| ((i as f64) + 0.5) * dx_ref).collect();
                let w = vec![dx_ref; n];
                (c.clone(), w.clone(), c, w)
            };
            let dims = [n, ny, n];
            let n_tot = n * ny * n;
            let mut u_sol = Vec::with_capacity(n_tot);
            let mut w_sol = Vec::with_capacity(n_tot);
            let mut p_ex = Vec::with_capacity(n_tot);
            let mut vol = Vec::with_capacity(n_tot);
            let mut u_star = Vec::with_capacity(n_tot);
            let mut w_star = Vec::with_capacity(n_tot);

            for ix in 0..n {
                let x = xc[ix];
                let (sx, cx) = (twopi * x).sin_cos();
                for _iy in 0..ny {
                    for iz in 0..n {
                        let z = zc[iz];
                        let (sz, cz) = (twopi * z).sin_cos();
                        let us = sx * cz;
                        let ws = -cx * sz;
                        let pe = p_amp * cx * cz;
                        let dpdx = -p_amp * twopi * sx * cz;
                        let dpdz = -p_amp * twopi * cx * sz;
                        u_sol.push(us);
                        w_sol.push(ws);
                        p_ex.push(pe);
                        vol.push(dx_v[ix] * dx_ref * dz_v[iz]);
                        u_star.push(us + (dt / RHO_W) * dpdx);
                        w_star.push(ws + (dt / RHO_W) * dpdz);
                    }
                }
            }

            let dims_raw = pack_if_dims(dims);
            let cfg = pack_if_cfg(dt, dx_ref, 0.0, 1.0, 0.78, 0.58);
            let (p_num, u_num, w_num) = if stretched {
                let mut cells = Vec::with_capacity(n_tot);
                for ix in 0..n {
                    for iy in 0..ny {
                        for iz in 0..n {
                            let id = (ix * ny + iy) * n + iz;
                            cells.push(make_stretched_sdf_cell(
                                1.0,
                                0.0,
                                0.0,
                                0.0,
                                1.0,
                                0.0,
                                [u_star[id], 0.0, w_star[id]],
                                0.0,
                                [1.0, 1.0, 1.0],
                                [dx_v[ix], dx_ref, dz_v[iz]],
                            ));
                        }
                    }
                }
                let g0 = rt.buffer_from_slice(&cells).map_err(|e| e.to_string())?;
                let g1 = ifk
                    .if3_sdf_stretched_prgh_rhs_init(&g0, dims_raw, cfg)
                    .map_err(|e| e.to_string())?;
                let g2 = ifk
                    .if4_sdf_stretched_prgh_poisson_pcg(&g1, dims_raw, cfg)
                    .map_err(|e| e.to_string())?;
                let g3 = ifk
                    .if5_sdf_stretched_vel_correct(&g2, dims_raw, cfg)
                    .map_err(|e| e.to_string())?;
                let c2 = g2.to_vec();
                let c3 = g3.to_vec();
                (
                    c2.iter().map(|c| c._1._2._2._1.x as f64).collect::<Vec<_>>(),
                    c3.iter().map(|c| c._1._2._1.x as f64).collect::<Vec<_>>(),
                    c3.iter().map(|c| c._1._2._1.z as f64).collect::<Vec<_>>(),
                )
            } else {
                let mut cells = Vec::with_capacity(n_tot);
                for id in 0..n_tot {
                    cells.push(make_sdf_cell(
                        1.0,
                        0.0,
                        0.0,
                        0.0,
                        1.0,
                        0.0,
                        [u_star[id], 0.0, w_star[id]],
                        0.0,
                        [1.0, 1.0, 1.0],
                    ));
                }
                let g0 = rt.buffer_from_slice(&cells).map_err(|e| e.to_string())?;
                let g1 = ifk
                    .if3_sdf_prgh_rhs_init(&g0, dims_raw, cfg)
                    .map_err(|e| e.to_string())?;
                let g2 = ifk
                    .if4_sdf_prgh_poisson_pcg(&g1, dims_raw, cfg)
                    .map_err(|e| e.to_string())?;
                let g3 = ifk
                    .if5_sdf_vel_correct(&g2, dims_raw, cfg)
                    .map_err(|e| e.to_string())?;
                let c2 = g2.to_vec();
                let c3 = g3.to_vec();
                (
                    c2.iter().map(|c| c._2._2._1.x as f64).collect::<Vec<_>>(),
                    c3.iter().map(|c| c._2._1.x as f64).collect::<Vec<_>>(),
                    c3.iter().map(|c| c._2._1.z as f64).collect::<Vec<_>>(),
                )
            };

            let vol_sum: f64 = vol.iter().sum();
            let pm_num: f64 = p_num.iter().zip(&vol).map(|(&p, &v)| p * v).sum::<f64>() / vol_sum;
            let pm_ref: f64 = p_ex.iter().zip(&vol).map(|(&p, &v)| p * v).sum::<f64>() / vol_sum;
            let mut p_num_sq = 0.0_f64;
            let mut p_ref_sq = 0.0_f64;
            let mut u_num_sq = 0.0_f64;
            let mut u_ref_sq = 0.0_f64;
            for id in 0..n_tot {
                let v = vol[id];
                let pr = p_ex[id] - pm_ref;
                let pn = p_num[id] - pm_num;
                p_num_sq += (pn - pr).powi(2) * v;
                p_ref_sq += pr * pr * v;
                u_num_sq += ((u_num[id] - u_sol[id]).powi(2) + (w_num[id] - w_sol[id]).powi(2)) * v;
                u_ref_sq += (u_sol[id].powi(2) + w_sol[id].powi(2)) * v;
            }
            p_errs[gi] = (p_num_sq / p_ref_sq).sqrt();
            u_errs[gi] = (u_num_sq / u_ref_sq).sqrt();
        }
        let p_ord_12 = obs_order(p_errs[0], p_errs[1], 2.0);
        let p_ord_23 = obs_order(p_errs[1], p_errs[2], 2.0);
        let u_ord_12 = obs_order(u_errs[0], u_errs[1], 2.0);
        let u_ord_23 = obs_order(u_errs[1], u_errs[2], 2.0);
        let ok = p_ord_23 >= 1.80 && u_ord_23 >= 1.80 && p_errs[2] < 5.0e-3;
        all_ok &= ok;
        checks.push(if ok {
            CheckLine::pass(format!(
                "interfoam_proj.{mode}: p~={p_ord_23:.2}, u~={u_ord_23:.2}, p_L2={:.2e}",
                p_errs[2]
            ))
        } else {
            CheckLine::fail(format!(
                "interfoam_proj.{mode}: p~={p_ord_23:.2}, u~={u_ord_23:.2}, p_L2={:.2e}",
                p_errs[2]
            ))
        });
        results.insert(
            mode.to_string(),
            json!({
                "N": [16, 32, 64],
                "p_l2_rel": p_errs,
                "u_l2_rel": u_errs,
                "p_order_12": p_ord_12,
                "p_order_23": p_ord_23,
                "u_order_12": u_ord_12,
                "u_order_23": u_ord_23,
                "pass": ok,
            }),
        );
    }

    // 1c: Closed-wall Neumann BC box (`bc = -1.0` on outer x/z faces, uniform)
    let mut p_errs = [0.0_f64; 3];
    let mut u_errs = [0.0_f64; 3];
    let pi_l = PI / l;
    for (gi, &n_int) in [16usize, 32, 64].iter().enumerate() {
        let nx = n_int + 2;
        let nz = n_int + 2;
        let dx = l / (n_int as f64);
        let dims = [nx, ny, nz];
        let n_tot = nx * ny * nz;
        let mut cells = Vec::with_capacity(n_tot);
        let mut fl_idx = Vec::new();
        let mut u_sol = Vec::with_capacity(n_tot);
        let mut w_sol = Vec::with_capacity(n_tot);
        let mut p_ex = Vec::with_capacity(n_tot);
        for ix in 0..nx {
            let x = ((ix as f64) - 0.5) * dx;
            let (sx, cx) = (pi_l * x).sin_cos();
            for iy in 0..ny {
                for iz in 0..nz {
                    let z = ((iz as f64) - 0.5) * dx;
                    let (sz, cz) = (pi_l * z).sin_cos();
                    let is_wall = ix == 0 || ix == nx - 1 || iz == 0 || iz == nz - 1;
                    let bc = if is_wall { -1.0 } else { 0.0 };
                    let us = sx * cz;
                    let ws = -cx * sz;
                    let pe = p_amp * cx * cz;
                    let dpdx = -p_amp * pi_l * sx * cz;
                    let dpdz = -p_amp * pi_l * cx * sz;
                    let id = (ix * ny + iy) * nz + iz;
                    if !is_wall {
                        fl_idx.push(id);
                    }
                    u_sol.push(us);
                    w_sol.push(ws);
                    p_ex.push(pe);
                    let u_in = if is_wall { 0.0 } else { us + (dt / RHO_W) * dpdx };
                    let w_in = if is_wall { 0.0 } else { ws + (dt / RHO_W) * dpdz };
                    cells.push(make_sdf_cell(
                        if is_wall { 0.0 } else { 1.0 },
                        0.0,
                        0.0,
                        bc,
                        1.0,
                        0.0,
                        [u_in, 0.0, w_in],
                        0.0,
                        [1.0, 1.0, 1.0],
                    ));
                }
            }
        }
        let dims_raw = pack_if_dims(dims);
        let cfg = pack_if_cfg(dt, dx, 0.0, 1.0, 0.78, 0.58);
        let g0 = rt.buffer_from_slice(&cells).map_err(|e| e.to_string())?;
        let g1 = ifk
            .if3_sdf_prgh_rhs_init(&g0, dims_raw, cfg)
            .map_err(|e| e.to_string())?;
        let g2 = ifk
            .if4_sdf_prgh_poisson_pcg(&g1, dims_raw, cfg)
            .map_err(|e| e.to_string())?;
        let g3 = ifk
            .if5_sdf_vel_correct(&g2, dims_raw, cfg)
            .map_err(|e| e.to_string())?;
        let c2 = g2.to_vec();
        let c3 = g3.to_vec();

        let nf = fl_idx.len() as f64;
        let pm_num = fl_idx.iter().map(|&id| c2[id]._2._2._1.x as f64).sum::<f64>() / nf;
        let pm_ref = fl_idx.iter().map(|&id| p_ex[id]).sum::<f64>() / nf;
        let mut p_err_sq = 0.0_f64;
        let mut p_ref_sq = 0.0_f64;
        let mut u_err_sq = 0.0_f64;
        let mut u_ref_sq = 0.0_f64;
        for &id in &fl_idx {
            let pn = (c2[id]._2._2._1.x as f64) - pm_num;
            let pr = p_ex[id] - pm_ref;
            p_err_sq += (pn - pr).powi(2);
            p_ref_sq += pr * pr;
            let un = c3[id]._2._1.x as f64;
            let wn = c3[id]._2._1.z as f64;
            u_err_sq += (un - u_sol[id]).powi(2) + (wn - w_sol[id]).powi(2);
            u_ref_sq += u_sol[id].powi(2) + w_sol[id].powi(2);
        }
        p_errs[gi] = (p_err_sq / p_ref_sq).sqrt();
        u_errs[gi] = (u_err_sq / u_ref_sq).sqrt();
    }
    let p_ord_12 = obs_order(p_errs[0], p_errs[1], 2.0);
    let p_ord_23 = obs_order(p_errs[1], p_errs[2], 2.0);
    let u_ord_12 = obs_order(u_errs[0], u_errs[1], 2.0);
    let u_ord_23 = obs_order(u_errs[1], u_errs[2], 2.0);
    let ok_w = p_ord_23 >= 1.80 && u_ord_23 >= 1.80;
    all_ok &= ok_w;
    checks.push(if ok_w {
        CheckLine::pass(format!(
            "interfoam_proj.closed_wall_neumann: p~={p_ord_23:.2}, u~={u_ord_23:.2}"
        ))
    } else {
        CheckLine::fail(format!(
            "interfoam_proj.closed_wall_neumann: p~={p_ord_23:.2}, u~={u_ord_23:.2}"
        ))
    });
    results.insert(
        "closed_wall_neumann".to_string(),
        json!({
            "N": [16, 32, 64],
            "p_l2_rel": p_errs,
            "u_l2_rel": u_errs,
            "p_order_12": p_ord_12,
            "p_order_23": p_ord_23,
            "u_order_12": u_ord_12,
            "u_order_23": u_ord_23,
            "pass": ok_w,
        }),
    );

    Ok((all_ok, Value::Object(results), checks))
}

// =============================================================================
// Suite 2: lam_interfoam Momentum + Menter k-omega SST MMS & TGV Temporal Order
// =============================================================================

#[allow(clippy::too_many_arguments)]
fn analytic_sst_step_point(
    u: f64,
    w: f64,
    du_dx: f64,
    du_dz: f64,
    dw_dx: f64,
    dw_dz: f64,
    k: f64,
    dk_dx: f64,
    dk_dz: f64,
    lap_k: f64,
    om: f64,
    dom_dx: f64,
    dom_dz: f64,
    lap_om: f64,
    y_wall: f64,
    dt: f64,
) -> (f64, f64, f64, f64) {
    let s2 = 2.0 * (du_dx * du_dx + dw_dz * dw_dz) + (du_dz + dw_dx).powi(2);
    let om2 = (du_dz - dw_dx).powi(2);
    let s_mag = (s2 + 1.0e-12).sqrt();
    let gkw = dk_dx * dom_dx + dk_dz * dom_dz;
    let cd_kw = (2.0 * SST_SIGMA_W2 * gkw / om.max(1.0e-6)).max(1.0e-10);
    let arg1 = (k.sqrt() / (SST_BETA_STAR * om * y_wall))
        .max(500.0 * NU_W / (y_wall * y_wall * om))
        .min(4.0 * SST_SIGMA_W2 * k / (cd_kw * y_wall * y_wall))
        .min(10.0);
    let f1 = arg1.powi(4).tanh();
    let arg2 = (2.0 * k.sqrt() / (SST_BETA_STAR * om * y_wall))
        .max(500.0 * NU_W / (y_wall * y_wall * om))
        .min(10.0);
    let f2 = arg2.powi(2).tanh();

    let sigma_k = SST_SIGMA_K2 + f1 * (SST_SIGMA_K1 - SST_SIGMA_K2);
    let sigma_w = SST_SIGMA_W2 + f1 * (SST_SIGMA_W1 - SST_SIGMA_W2);
    let beta = SST_BETA2 + f1 * (SST_BETA1 - SST_BETA2);
    let gamma = SST_GAMMA2 + f1 * (SST_GAMMA1 - SST_GAMMA2);

    let lam2 = 0.05;
    let w_pos = om.max(1.0e-6);
    let p_ratio = (s2 / (om2 + 1.0e-10 * s2 + 1.0e-12)).min(1.0e6);
    let w_lf = lam2 * (SST_BETA2 / (SST_BETA_STAR * SST_GAMMA2)) * p_ratio * w_pos;
    let w_eff = w_pos.max(w_lf);
    let nu_t = SST_A1 * k.max(0.0) / (SST_A1 * w_eff).max(s_mag * f2).max(1.0e-12);

    let pk = (nu_t * s2).min(10.0 * SST_BETA_STAR * k * om);
    let w_denom = w_eff.max(s_mag * f2 / SST_A1);
    let pw = gamma * s2.min(10.0 * SST_BETA_STAR * om * w_denom);
    let cd_term = 2.0 * (1.0 - f1) * SST_SIGMA_W2 * gkw / om;
    let cd_pos = cd_term.max(0.0);
    let cd_neg = (-cd_term).max(0.0);

    let adv_k = u * dk_dx + w * dk_dz;
    let adv_om = u * dom_dx + w * dom_dz;
    let nu_dk = NU_W + sigma_k * nu_t;
    let nu_dw = NU_W + sigma_w * nu_t;

    let k_new = (k + dt * (pk + nu_dk * lap_k - adv_k)) / (1.0 + dt * SST_BETA_STAR * om);
    let om_new =
        (om + dt * (pw + cd_pos + nu_dw * lap_om - adv_om)) / (1.0 + dt * (beta * om + cd_neg / om));
    (k_new, om_new, f1, w_lf)
}

fn run_interfoam_mom_mms(
    rt: &Runtime,
    ifk: &ifg::InterfoamKernels,
) -> Result<(bool, Value, Vec<CheckLine>), String> {
    let ny = 4usize;
    let l = 1.0_f64;
    let twopi = 2.0 * PI / l;
    let mut results = serde_json::Map::new();
    let mut checks = Vec::new();
    let mut all_ok = true;

    for (mode, stretched) in [("uniform", false), ("stretched", true)] {
        let mut adv_errs = [0.0_f64; 3];
        let mut visc_errs = [0.0_f64; 3];
        let mut sst_diff_errs = [0.0_f64; 3];
        let mut sst_prod_errs = [0.0_f64; 3];
        let mut sst_adv_errs = [0.0_f64; 3];
        let mut visc_nu_sgs_max = 0.0_f64;
        let mut sst_f1_min = 1.0_f64;
        let mut sst_f1_max = 0.0_f64;
        let mut sst_lf_active_frac = 0.0_f64;

        for (gi, &n) in [16usize, 32, 64].iter().enumerate() {
            let dx_ref = l / (n as f64);
            let (xc, dx_v, zc, dz_v) = if stretched {
                let (x, wx) = make_smooth_stretched_1d(n, l, 0.16);
                let (z, wz) = make_smooth_stretched_1d(n, l, 0.16);
                (x, wx, z, wz)
            } else {
                let c: Vec<f64> = (0..n).map(|i| ((i as f64) + 0.5) * dx_ref).collect();
                let w = vec![dx_ref; n];
                (c.clone(), w.clone(), c, w)
            };
            let dims = [n, ny, n];
            let n_tot = n * ny * n;
            let dims_raw = pack_if_dims(dims);

            let run_les_once = |u_in: &[f64], w_in: &[f64], dt_op: f64| -> Result<(Vec<f64>, Vec<f64>, Vec<f64>), String> {
                let cfg = pack_if_cfg(dt_op, dx_ref, 0.0, 1.0, 0.78, 0.58);
                if stretched {
                    let mut cells = Vec::with_capacity(n_tot);
                    for ix in 0..n {
                        for iy in 0..ny {
                            for iz in 0..n {
                                let id = (ix * ny + iy) * n + iz;
                                cells.push(make_stretched_sdf_cell(
                                    1.0,
                                    0.0,
                                    0.0,
                                    0.0,
                                    10.0,
                                    0.0,
                                    [u_in[id], 0.0, w_in[id]],
                                    0.0,
                                    [1.0, 1.0, 1.0],
                                    [dx_v[ix], dx_ref, dz_v[iz]],
                                ));
                            }
                        }
                    }
                    let g0 = rt.buffer_from_slice(&cells).map_err(|e| e.to_string())?;
                    let g1 = ifk
                        .if2_sdf_stretched_mom_les_predict(&g0, dims_raw, cfg)
                        .map_err(|e| e.to_string())?;
                    let c1 = g1.to_vec();
                    Ok((
                        c1.iter().map(|c| c._1._2._1.x as f64).collect(),
                        c1.iter().map(|c| c._1._2._1.z as f64).collect(),
                        c1.iter().map(|c| c._1._1._1._1.im as f64).collect(),
                    ))
                } else {
                    let mut cells = Vec::with_capacity(n_tot);
                    for id in 0..n_tot {
                        cells.push(make_sdf_cell(
                            1.0,
                            0.0,
                            0.0,
                            0.0,
                            10.0,
                            0.0,
                            [u_in[id], 0.0, w_in[id]],
                            0.0,
                            [1.0, 1.0, 1.0],
                        ));
                    }
                    let g0 = rt.buffer_from_slice(&cells).map_err(|e| e.to_string())?;
                    let g1 = ifk
                        .if2_sdf_mom_les_predict(&g0, dims_raw, cfg)
                        .map_err(|e| e.to_string())?;
                    let c1 = g1.to_vec();
                    Ok((
                        c1.iter().map(|c| c._2._1.x as f64).collect(),
                        c1.iter().map(|c| c._2._1.z as f64).collect(),
                        c1.iter().map(|c| c._1._1._1.im as f64).collect(),
                    ))
                }
            };

            let run_sst_once = |u_in: &[f64],
                                w_in: &[f64],
                                kw_in: &[ifg::Complex],
                                y_wall: f64,
                                dt_op: f64|
             -> Result<Vec<ifg::Complex>, String> {
                let cfg = pack_if_cfg(dt_op, dx_ref, 0.0, 1.0, 0.78, 0.58);
                let kw_b = rt.buffer_from_slice(kw_in).map_err(|e| e.to_string())?;
                if stretched {
                    let mut cells = Vec::with_capacity(n_tot);
                    for ix in 0..n {
                        for iy in 0..ny {
                            for iz in 0..n {
                                let id = (ix * ny + iy) * n + iz;
                                cells.push(make_stretched_sdf_cell(
                                    1.0,
                                    0.0,
                                    0.0,
                                    0.0,
                                    y_wall,
                                    0.0,
                                    [u_in[id], 0.0, w_in[id]],
                                    0.0,
                                    [1.0, 1.0, 1.0],
                                    [dx_v[ix], dx_ref, dz_v[iz]],
                                ));
                            }
                        }
                    }
                    let g0 = rt.buffer_from_slice(&cells).map_err(|e| e.to_string())?;
                    let (_, kw1) = ifk
                        .if2_sdf_stretched_mom_sst_predict(&g0, &kw_b, dims_raw, cfg)
                        .map_err(|e| e.to_string())?;
                    Ok(kw1.to_vec())
                } else {
                    let mut cells = Vec::with_capacity(n_tot);
                    for id in 0..n_tot {
                        cells.push(make_sdf_cell(
                            1.0,
                            0.0,
                            0.0,
                            0.0,
                            y_wall,
                            0.0,
                            [u_in[id], 0.0, w_in[id]],
                            0.0,
                            [1.0, 1.0, 1.0],
                        ));
                    }
                    let g0 = rt.buffer_from_slice(&cells).map_err(|e| e.to_string())?;
                    let (_, kw1) = ifk
                        .if2_sdf_mom_sst_predict(&g0, &kw_b, dims_raw, cfg)
                        .map_err(|e| e.to_string())?;
                    Ok(kw1.to_vec())
                }
            };

            let mut vol = Vec::with_capacity(n_tot);
            for ix in 0..n {
                for _iy in 0..ny {
                    for iz in 0..n {
                        vol.push(dx_v[ix] * dx_ref * dz_v[iz]);
                    }
                }
            }

            // (i-a) Momentum advection + Vreman LES MMS
            let dt_op = 5.0e-4;
            let (u0, au) = (0.6, 0.35);
            let mut u = Vec::with_capacity(n_tot);
            let mut w = Vec::with_capacity(n_tot);
            let mut rhs_u_ex = Vec::with_capacity(n_tot);
            let mut rhs_w_ex = Vec::with_capacity(n_tot);
            for ix in 0..n {
                let (sx, cx) = (twopi * xc[ix]).sin_cos();
                for _iy in 0..ny {
                    for iz in 0..n {
                        let (sz, cz) = (twopi * zc[iz]).sin_cos();
                        let ui = u0 + au * sx * cz;
                        let wi = -au * cx * sz;
                        let dudx = au * twopi * cx * cz;
                        let dudz = -au * twopi * sx * sz;
                        let dwdx = au * twopi * sx * sz;
                        let dwdz = -au * twopi * cx * cz;
                        let lapu = -2.0 * twopi * twopi * (ui - u0);
                        let lapw = -2.0 * twopi * twopi * wi;
                        u.push(ui);
                        w.push(wi);
                        rhs_u_ex.push(-(ui * dudx + wi * dudz) + NU_W * lapu);
                        rhs_w_ex.push(-(ui * dwdx + wi * dwdz) + NU_W * lapw);
                    }
                }
            }
            let (u1, w1, _) = run_les_once(&u, &w, dt_op)?;
            let mut num_sq = 0.0;
            let mut den_sq = 0.0;
            for id in 0..n_tot {
                let ru = (u1[id] - u[id]) / dt_op;
                let rw = (w1[id] - w[id]) / dt_op;
                num_sq += ((ru - rhs_u_ex[id]).powi(2) + (rw - rhs_w_ex[id]).powi(2)) * vol[id];
                den_sq += (rhs_u_ex[id].powi(2) + rhs_w_ex[id].powi(2)) * vol[id];
            }
            adv_errs[gi] = (num_sq / den_sq).sqrt();

            // (i-b) Isolated molecular viscous diffusion MMS via pure rank-1 shear
            let dt_visc = 0.80;
            let k_visc = 2.0 * twopi;
            let mut u_sh = Vec::with_capacity(n_tot);
            let mut rhs_v_ex = Vec::with_capacity(n_tot);
            let z_zeros = vec![0.0; n_tot];
            for _ix in 0..n {
                for _iy in 0..ny {
                    for iz in 0..n {
                        let us = (k_visc * zc[iz]).sin();
                        u_sh.push(us);
                        rhs_v_ex.push(-NU_W * k_visc * k_visc * us);
                    }
                }
            }
            let (uv1, _, nu_sgs_v) = run_les_once(&u_sh, &z_zeros, dt_visc)?;
            for &ns in &nu_sgs_v {
                visc_nu_sgs_max = max_or_nan(visc_nu_sgs_max, ns.abs());
            }
            let mut v_num_sq = 0.0;
            let mut v_den_sq = 0.0;
            for id in 0..n_tot {
                let rv = (uv1[id] - u_sh[id]) / dt_visc;
                v_num_sq += (rv - rhs_v_ex[id]).powi(2) * vol[id];
                v_den_sq += rhs_v_ex[id].powi(2) * vol[id];
            }
            visc_errs[gi] = (v_num_sq / v_den_sq).sqrt();

            // (ii) k-omega SST diffusion + cross-diffusion + F1 blending MMS
            let dt_sst = 2.0e-3;
            let y_wall_sst = 0.16;
            let (k0, w0) = (0.004, 5.0);
            let k_wn = 2.0 * twopi;
            let mut kw_in = Vec::with_capacity(n_tot);
            let mut k_f = Vec::with_capacity(n_tot);
            let mut om_f = Vec::with_capacity(n_tot);
            let mut dk_dx = Vec::with_capacity(n_tot);
            let mut dk_dz = Vec::with_capacity(n_tot);
            let mut lap_k = Vec::with_capacity(n_tot);
            let mut dom_dx = Vec::with_capacity(n_tot);
            let mut dom_dz = Vec::with_capacity(n_tot);
            let mut lap_om = Vec::with_capacity(n_tot);
            for ix in 0..n {
                let (sx, cx) = (k_wn * xc[ix]).sin_cos();
                for _iy in 0..ny {
                    for iz in 0..n {
                        let (sz, cz) = (k_wn * zc[iz]).sin_cos();
                        let kf = k0 * (1.0 + 0.3 * sx * cz);
                        let wf = w0 * (1.0 + 0.3 * cx * sz);
                        kw_in.push(ifg::Complex {
                            re: kf as f32,
                            im: wf as f32,
                        });
                        k_f.push(kf);
                        om_f.push(wf);
                        dk_dx.push(k0 * 0.3 * k_wn * cx * cz);
                        dk_dz.push(-k0 * 0.3 * k_wn * sx * sz);
                        lap_k.push(-2.0 * k_wn * k_wn * (kf - k0));
                        dom_dx.push(-w0 * 0.3 * k_wn * sx * sz);
                        dom_dz.push(w0 * 0.3 * k_wn * cx * cz);
                        lap_om.push(-2.0 * k_wn * k_wn * (wf - w0));
                    }
                }
            }
            let kw_out0 = run_sst_once(&z_zeros, &z_zeros, &kw_in, y_wall_sst, dt_sst)?;
            let mut sd_num = 0.0;
            let mut sd_den = 0.0;
            for id in 0..n_tot {
                let (ke, we, f1, _) = analytic_sst_step_point(
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    k_f[id],
                    dk_dx[id],
                    dk_dz[id],
                    lap_k[id],
                    om_f[id],
                    dom_dx[id],
                    dom_dz[id],
                    lap_om[id],
                    y_wall_sst,
                    dt_sst,
                );
                if n == 64 {
                    sst_f1_min = sst_f1_min.min(f1);
                    sst_f1_max = sst_f1_max.max(f1);
                }
                let rk_n = (kw_out0[id].re as f64 - k_f[id]) / dt_sst;
                let rk_e = (ke - k_f[id]) / dt_sst;
                let rw_n = (kw_out0[id].im as f64 - om_f[id]) / dt_sst;
                let rw_e = (we - om_f[id]) / dt_sst;
                sd_num += (((rk_n - rk_e) / k0).powi(2) + ((rw_n - rw_e) / w0).powi(2)) * vol[id];
                sd_den += ((rk_e / k0).powi(2) + (rw_e / w0).powi(2)) * vol[id];
            }
            sst_diff_errs[gi] = (sd_num / sd_den).sqrt();

            // (ii-b) k-omega SST production + F1/F2 + Larsen-Fuhrman wave limiter MMS
            let kw_u = vec![
                ifg::Complex {
                    re: k0 as f32,
                    im: w0 as f32
                };
                n_tot
            ];
            let a_p = 0.5;
            let mut up = Vec::with_capacity(n_tot);
            let mut wp = Vec::with_capacity(n_tot);
            let mut dup_dx = Vec::with_capacity(n_tot);
            let mut dup_dz = Vec::with_capacity(n_tot);
            let mut dwp_dx = Vec::with_capacity(n_tot);
            let mut dwp_dz = Vec::with_capacity(n_tot);
            for ix in 0..n {
                let (sx, cx) = (twopi * xc[ix]).sin_cos();
                for _iy in 0..ny {
                    for iz in 0..n {
                        let (sz, cz) = (twopi * zc[iz]).sin_cos();
                        up.push(a_p * sx * cz);
                        wp.push(-a_p * cx * sz);
                        dup_dx.push(a_p * twopi * cx * cz);
                        dup_dz.push(-a_p * twopi * sx * sz);
                        dwp_dx.push(a_p * twopi * sx * sz);
                        dwp_dz.push(-a_p * twopi * cx * cz);
                    }
                }
            }
            let kw_outp = run_sst_once(&up, &wp, &kw_u, y_wall_sst, dt_sst)?;
            let mut sp_num = 0.0;
            let mut sp_den = 0.0;
            let mut lf_cnt = 0usize;
            for id in 0..n_tot {
                let (ke, we, _, w_lf) = analytic_sst_step_point(
                    up[id],
                    wp[id],
                    dup_dx[id],
                    dup_dz[id],
                    dwp_dx[id],
                    dwp_dz[id],
                    k0,
                    0.0,
                    0.0,
                    0.0,
                    w0,
                    0.0,
                    0.0,
                    0.0,
                    y_wall_sst,
                    dt_sst,
                );
                if n == 64 && w_lf > w0 {
                    lf_cnt += 1;
                }
                let rk_n = (kw_outp[id].re as f64 - k0) / dt_sst;
                let rk_e = (ke - k0) / dt_sst;
                let rw_n = (kw_outp[id].im as f64 - w0) / dt_sst;
                let rw_e = (we - w0) / dt_sst;
                sp_num += (((rk_n - rk_e) / k0).powi(2) + ((rw_n - rw_e) / w0).powi(2)) * vol[id];
                sp_den += ((rk_e / k0).powi(2) + (rw_e / w0).powi(2)) * vol[id];
            }
            if n == 64 {
                sst_lf_active_frac = (lf_cnt as f64) / (n_tot as f64);
            }
            sst_prod_errs[gi] = (sp_num / sp_den).sqrt();

            // (iii) k-omega SST upwind advection MMS
            let u_adv = vec![0.8; n_tot];
            let w_adv = vec![-0.4; n_tot];
            let kw_outa = run_sst_once(&u_adv, &w_adv, &kw_in, y_wall_sst, dt_sst)?;
            let mut sa_num = 0.0;
            let mut sa_den = 0.0;
            for id in 0..n_tot {
                let (ke, we, _, _) = analytic_sst_step_point(
                    0.8,
                    -0.4,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    k_f[id],
                    dk_dx[id],
                    dk_dz[id],
                    lap_k[id],
                    om_f[id],
                    dom_dx[id],
                    dom_dz[id],
                    lap_om[id],
                    y_wall_sst,
                    dt_sst,
                );
                let rk_n = (kw_outa[id].re as f64 - k_f[id]) / dt_sst;
                let rk_e = (ke - k_f[id]) / dt_sst;
                let rw_n = (kw_outa[id].im as f64 - om_f[id]) / dt_sst;
                let rw_e = (we - om_f[id]) / dt_sst;
                sa_num += (((rk_n - rk_e) / k0).powi(2) + ((rw_n - rw_e) / w0).powi(2)) * vol[id];
                sa_den += ((rk_e / k0).powi(2) + (rw_e / w0).powi(2)) * vol[id];
            }
            sst_adv_errs[gi] = (sa_num / sa_den).sqrt();
        }

        let p_mom = obs_order(adv_errs[1], adv_errs[2], 2.0);
        let p_visc = obs_order(visc_errs[1], visc_errs[2], 2.0);
        let p_sst_diff = obs_order(sst_diff_errs[1], sst_diff_errs[2], 2.0);
        let p_sst_prod = obs_order(sst_prod_errs[1], sst_prod_errs[2], 2.0);
        let p_sst_adv = obs_order(sst_adv_errs[1], sst_adv_errs[2], 2.0);
        let ok_mom = p_mom >= 1.40;
        let ok_visc = p_visc >= 1.85 && visc_nu_sgs_max < 1.0e-12;
        let ok_sdiff = p_sst_diff >= 1.75;
        let ok_sprod =
            p_sst_prod >= 1.75 && sst_lf_active_frac > 0.1 && sst_f1_min < 0.5 && sst_f1_max > 0.5;
        let ok_sadv = (0.85..=1.25).contains(&p_sst_adv);
        let ok_m = ok_mom && ok_visc && ok_sdiff && ok_sprod && ok_sadv;
        all_ok &= ok_m;
        checks.push(if ok_m {
            CheckLine::pass(format!(
                "interfoam_mom.{mode}: les={p_mom:.2}, visc={p_visc:.2}, sst_diff={p_sst_diff:.2}, sst_prod={p_sst_prod:.2}, sst_adv={p_sst_adv:.2}"
            ))
        } else {
            CheckLine::fail(format!(
                "interfoam_mom.{mode}: les={p_mom:.2}, visc={p_visc:.2}, sst_diff={p_sst_diff:.2}, sst_prod={p_sst_prod:.2}, sst_adv={p_sst_adv:.2}"
            ))
        });
        results.insert(
            mode.to_string(),
            json!({
                "N": [16, 32, 64],
                "mom_l2_rel": adv_errs,
                "mom_order_23": p_mom,
                "mom_pass": ok_mom,
                "visc_l2_rel": visc_errs,
                "visc_order_23": p_visc,
                "visc_nu_sgs_max": visc_nu_sgs_max,
                "visc_pass": ok_visc,
                "sst_diff_l2_rel": sst_diff_errs,
                "sst_diff_order_23": p_sst_diff,
                "sst_f1_range": [sst_f1_min, sst_f1_max],
                "sst_diff_pass": ok_sdiff,
                "sst_prod_l2_rel": sst_prod_errs,
                "sst_prod_order_23": p_sst_prod,
                "sst_lf_active_frac": sst_lf_active_frac,
                "sst_prod_pass": ok_sprod,
                "sst_adv_l2_rel": sst_adv_errs,
                "sst_adv_order_23": p_sst_adv,
                "sst_adv_pass": ok_sadv,
            }),
        );
    }

    // 2c: 2D Taylor-Green vortex 3-grid temporal self-convergence (4, 8, 16 steps)
    let n_tg = 32usize;
    let dx_tg = l / (n_tg as f64);
    let dims_tg = [n_tg, ny, n_tg];
    let n_tot_tg = n_tg * ny * n_tg;
    let mut u_init = Vec::with_capacity(n_tot_tg);
    let mut w_init = Vec::with_capacity(n_tot_tg);
    for ix in 0..n_tg {
        let (sx, cx) = (twopi * ((ix as f64) + 0.5) * dx_tg).sin_cos();
        for _iy in 0..ny {
            for iz in 0..n_tg {
                let (sz, cz) = (twopi * ((iz as f64) + 0.5) * dx_tg).sin_cos();
                u_init.push(0.5 * sx * cz);
                w_init.push(-0.5 * cx * sz);
            }
        }
    }
    let t_end = 0.08_f64;
    let dims_raw_tg = pack_if_dims(dims_tg);
    let run_tg = |n_steps: usize| -> Result<(Vec<f64>, Vec<f64>), String> {
        let dt_s = t_end / (n_steps as f64);
        let cfg = pack_if_cfg(dt_s, dx_tg, 0.0, 1.0, 0.78, 0.58);
        let cells: Vec<ifg::Tuple2_7> = (0..n_tot_tg)
            .map(|id| {
                make_sdf_cell(
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    10.0,
                    0.0,
                    [u_init[id], 0.0, w_init[id]],
                    0.0,
                    [1.0, 1.0, 1.0],
                )
            })
            .collect();
        let mut g = rt.buffer_from_slice(&cells).map_err(|e| e.to_string())?;
        for _ in 0..n_steps {
            g = ifk
                .if2_sdf_mom_les_predict(&g, dims_raw_tg, cfg)
                .map_err(|e| e.to_string())?;
            g = ifk
                .if3_sdf_prgh_rhs_init(&g, dims_raw_tg, cfg)
                .map_err(|e| e.to_string())?;
            g = ifk
                .if4_sdf_prgh_poisson_pcg(&g, dims_raw_tg, cfg)
                .map_err(|e| e.to_string())?;
            g = ifk
                .if5_sdf_vel_correct(&g, dims_raw_tg, cfg)
                .map_err(|e| e.to_string())?;
        }
        let c = g.to_vec();
        Ok((
            c.iter().map(|v| v._2._1.x as f64).collect(),
            c.iter().map(|v| v._2._1.z as f64).collect(),
        ))
    };
    let (u4, w4) = run_tg(4)?;
    let (u8, w8) = run_tg(8)?;
    let (u16, w16) = run_tg(16)?;
    let rms2 = |a: &[f64], b: &[f64]| -> f64 {
        (a.iter()
            .zip(b)
            .map(|(&x, &y)| x * x + y * y)
            .sum::<f64>()
            / (a.len() as f64))
            .sqrt()
    };
    let rms_diff = |a1: &[f64], b1: &[f64], a2: &[f64], b2: &[f64]| -> f64 {
        (a1.iter()
            .zip(a2)
            .zip(b1.iter().zip(b2))
            .map(|((&x1, &x2), (&y1, &y2))| (x1 - x2).powi(2) + (y1 - y2).powi(2))
            .sum::<f64>()
            / (a1.len() as f64))
            .sqrt()
    };
    let norm_t = rms2(&u16, &w16);
    let diff_4_8 = rms_diff(&u4, &w4, &u8, &w8) / norm_t;
    let diff_8_16 = rms_diff(&u8, &w8, &u16, &w16) / norm_t;
    let q_self = obs_order(diff_4_8, diff_8_16, 2.0);
    let decay = (-2.0 * twopi * twopi * NU_W * t_end).exp();
    let u_ex: Vec<f64> = u_init.iter().map(|&v| v * decay).collect();
    let w_ex: Vec<f64> = w_init.iter().map(|&v| v * decay).collect();
    let tg_analytic_err = rms_diff(&u16, &w16, &u_ex, &w_ex) / rms2(&u_ex, &w_ex);
    let ok_t = (0.80..=1.25).contains(&q_self) && diff_8_16 < diff_4_8 && tg_analytic_err < 0.02;
    all_ok &= ok_t;
    checks.push(if ok_t {
        CheckLine::pass(format!(
            "interfoam_mom.tgv_temporal: q~={q_self:.2}, L2={tg_analytic_err:.3e}"
        ))
    } else {
        CheckLine::fail(format!(
            "interfoam_mom.tgv_temporal: q~={q_self:.2}, L2={tg_analytic_err:.3e}"
        ))
    });
    results.insert(
        "tgv_temporal".to_string(),
        json!({
            "n_steps": [4, 8, 16],
            "self_diff_l2_rel": [diff_4_8, diff_8_16],
            "q_order_self": q_self,
            "analytic_l2_rel": tg_analytic_err,
            "pass": ok_t,
        }),
    );

    Ok((all_ok, Value::Object(results), checks))
}

// =============================================================================
// Suite 3: lam_hullwave 3D Wavy Sigma-Grid Elliptic Laplace MMS
// =============================================================================

fn hw_mms_phi_and_neg_lap(x: f64, y: f64, z: f64, h: f64) -> (f64, f64) {
    let zh = (z + h) / h;
    let cx = (PI * x).cos();
    let cy = (PI * y).cos();
    let cz = (0.5 * PI * zh).cos();
    let c2x = (2.0 * PI * x).cos();

    let t1 = cx * cy * cz;
    let lap1 = -(PI * PI + PI * PI + (0.5 * PI / h).powi(2)) * t1;

    let t2 = 0.3 * c2x * cy * zh * zh;
    let lap2 = 0.3 * c2x * cy * (-(4.0 * PI * PI + PI * PI) * zh * zh + 2.0 / (h * h));
    (t1 + t2, -(lap1 + lap2))
}

fn hw_mms_eta(x: f64, y: f64) -> f64 {
    0.08 * (PI * x).cos() * (PI * y).cos()
}

fn run_hullwave_laplace_mms(
    rt: &Runtime,
    hwk: &hw::HullwaveKernels,
) -> Result<(bool, Value, Vec<CheckLine>), String> {
    let h = 0.8_f64;
    let brick = empty_far_brick();
    let gp = [-1.0 / 3.0_f64.sqrt(), 1.0 / 3.0_f64.sqrt()];
    let mut results = serde_json::Map::new();
    let mut checks = Vec::new();
    let mut all_ok = true;

    for (mode, stretched_sig) in [
        ("uniform_wavy_sigma", false),
        ("stretched_wavy_sigma", true),
    ] {
        let mut l2_errs = [0.0_f64; 3];
        let mut linf_errs = [0.0_f64; 3];
        for (gi, &n1d) in [9usize, 17, 33].iter().enumerate() {
            let x: Vec<f64> = (0..n1d)
                .map(|i| (i as f64) / ((n1d - 1) as f64))
                .collect();
            let y = x.clone();
            let sig: Vec<f64> = (0..n1d)
                .map(|k| {
                    let xi = (k as f64) / ((n1d - 1) as f64);
                    if stretched_sig {
                        -1.0 + xi + 0.15 * (PI * xi).sin()
                    } else {
                        -1.0 + xi
                    }
                })
                .collect();
            let (nx, ny, nz) = (n1d, n1d, n1d);
            let mut eta = Vec::with_capacity(nx * ny);
            let mut phi_d = Vec::with_capacity(nx * ny);
            for &xi in &x {
                for &yj in &y {
                    let e = hw_mms_eta(xi, yj);
                    eta.push(e);
                    phi_d.push(hw_mms_phi_and_neg_lap(xi, yj, e, h).0);
                }
            }
            let cd = hw_assemble_cutcell(
                rt,
                hwk,
                &x,
                &y,
                &sig,
                &eta,
                h,
                &brick,
                [100.0, 100.0, 100.0],
                true,
            )?;
            let mut rhs = build_cutcell_rhs(
                &x,
                &y,
                &sig,
                &eta,
                h,
                &cd,
                &phi_d,
                |_| [0.0; 3],
                None::<fn([f64; 3]) -> [f64; 3]>,
            );

            // 2x2x2 Gauss quadrature of volume source -lap(phi*)
            let make_faces = |arr: &[f64]| -> Vec<f64> {
                let mut f = Vec::with_capacity(arr.len() + 1);
                f.push(arr[0]);
                for i in 0..(arr.len() - 1) {
                    f.push(0.5 * (arr[i] + arr[i + 1]));
                }
                f.push(arr[arr.len() - 1]);
                f
            };
            let xf = make_faces(&x);
            let yf = make_faces(&y);
            let sf = make_faces(&sig);
            let wx = cell_widths_1d(&x);
            let wy = cell_widths_1d(&y);
            let ws = cell_widths_1d(&sig);

            for i in 0..nx {
                let xm = 0.5 * (xf[i] + xf[i + 1]);
                for j in 0..ny {
                    let ym = 0.5 * (yf[j] + yf[j + 1]);
                    for k in 0..nz {
                        let id = (i * ny + j) * nz + k;
                        if cd[id].act <= 0.5 {
                            continue;
                        }
                        let sm = 0.5 * (sf[k] + sf[k + 1]);
                        let mut s_val = 0.0_f64;
                        for &gx in &gp {
                            let xq = xm + 0.5 * wx[i] * gx;
                            for &gy in &gp {
                                let yq = ym + 0.5 * wy[j] * gy;
                                let dq = hw_mms_eta(xq, yq) + h;
                                let dvol = wx[i] * wy[j] * ws[k] * dq;
                                for &gs in &gp {
                                    let sq = sm + 0.5 * ws[k] * gs;
                                    let zq = -h + (sq + 1.0) * dq;
                                    let (_, neg_lap) = hw_mms_phi_and_neg_lap(xq, yq, zq, h);
                                    s_val += 0.125 * neg_lap * dvol;
                                }
                            }
                        }
                        rhs[id] += s_val;
                    }
                }
            }

            let phi_num = hw_solve_cutcell(rt, hwk, &cd, [nx, ny, nz], &rhs, 1, 1.0e-12, 200)?;
            let mut diff_sq = 0.0_f64;
            let mut ref_sq = 0.0_f64;
            let mut max_diff = 0.0_f64;
            let mut max_ref = 0.0_f64;
            for i in 0..nx {
                for j in 0..ny {
                    let d2 = eta[i * ny + j] + h;
                    for k in 0..nz {
                        let id = (i * ny + j) * nz + k;
                        if cd[id].act <= 0.5 {
                            continue;
                        }
                        let z = -h + (sig[k] + 1.0) * d2;
                        let pe = hw_mms_phi_and_neg_lap(x[i], y[j], z, h).0;
                        let df = (phi_num[id] - pe).abs();
                        let v = wx[i] * wy[j] * ws[k] * d2;
                        diff_sq += df * df * v;
                        ref_sq += pe * pe * v;
                        max_diff = max_or_nan(max_diff, df);
                        max_ref = max_or_nan(max_ref, pe.abs());
                    }
                }
            }
            l2_errs[gi] = (diff_sq / ref_sq).sqrt();
            linf_errs[gi] = max_diff / max_ref;
        }
        let p_l2_12 = obs_order(l2_errs[0], l2_errs[1], 2.0);
        let p_l2_23 = obs_order(l2_errs[1], l2_errs[2], 2.0);
        let p_inf_23 = obs_order(linf_errs[1], linf_errs[2], 2.0);
        let ok = p_l2_23 >= 1.85 && p_inf_23 >= 1.80 && l2_errs[2] < 2.0e-3;
        all_ok &= ok;
        checks.push(if ok {
            CheckLine::pass(format!(
                "hullwave_laplace.{mode}: L2 p~={p_l2_23:.2}, Linf p~={p_inf_23:.2}, L2={:.2e}",
                l2_errs[2]
            ))
        } else {
            CheckLine::fail(format!(
                "hullwave_laplace.{mode}: L2 p~={p_l2_23:.2}, Linf p~={p_inf_23:.2}, L2={:.2e}",
                l2_errs[2]
            ))
        });
        results.insert(
            mode.to_string(),
            json!({
                "N": [9, 17, 33],
                "l2_rel": l2_errs,
                "linf_rel": linf_errs,
                "l2_order_12": p_l2_12,
                "l2_order_23": p_l2_23,
                "linf_order_23": p_inf_23,
                "pass": ok,
            }),
        );
    }

    Ok((all_ok, Value::Object(results), checks))
}

// =============================================================================
// Suite 4: lam_hullwave Free-Surface Zakharov BC + Harmonic WLS MMS
// =============================================================================

fn fornberg_weights(z: f64, x: &[f64], m_max: usize) -> Vec<Vec<f64>> {
    let n = x.len();
    let mut c = vec![vec![0.0_f64; m_max + 1]; n];
    let mut c1 = 1.0;
    let mut c4 = x[0] - z;
    c[0][0] = 1.0;
    for i in 1..n {
        let mn = i.min(m_max);
        let mut c2 = 1.0;
        let c5 = c4;
        c4 = x[i] - z;
        for j in 0..i {
            let c3 = x[i] - x[j];
            c2 *= c3;
            if j == i - 1 {
                for k in (1..=mn).rev() {
                    c[i][k] = c1 * ((k as f64) * c[i - 1][k - 1] - c5 * c[i - 1][k]) / c2;
                }
                c[i][0] = -c1 * c5 * c[i - 1][0] / c2;
            }
            for k in (1..=mn).rev() {
                c[j][k] = (c4 * c[j][k] - (k as f64) * c[j][k - 1]) / c3;
            }
            c[j][0] = c4 * c[j][0] / c3;
        }
        c1 = c2;
    }
    c
}

fn build_hstencil(x: &[f64]) -> (Vec<i32>, Vec<f64>, Vec<f64>) {
    let n = x.len();
    let mut idx = vec![0i32; n * 5];
    let mut d1 = vec![0.0_f64; n * 5];
    let mut d4 = vec![0.0_f64; n * 5];
    if n == 1 {
        return (idx, d1, d4);
    }
    let l4 = [1.0 / 12.0, -4.0 / 12.0, 6.0 / 12.0, -4.0 / 12.0, 1.0 / 12.0];
    for i in 0..n {
        let mut pos = [0.0_f64; 5];
        for (m, &o) in [-2isize, -1, 0, 1, 2].iter().enumerate() {
            let j = (i as isize) + o;
            if j < 0 {
                let jm = ((-j) as usize).min(n - 1);
                pos[m] = 2.0 * x[0] - x[jm];
                idx[i * 5 + m] = jm as i32;
            } else if (j as usize) >= n {
                let jm = (2 * ((n - 1) as isize) - j).max(0) as usize;
                pos[m] = 2.0 * x[n - 1] - x[jm];
                idx[i * 5 + m] = jm as i32;
            } else {
                let ju = j as usize;
                pos[m] = x[ju];
                idx[i * 5 + m] = ju as i32;
            }
        }
        let w = fornberg_weights(x[i], &pos, 2);
        let h = if i == 0 {
            x[1] - x[0]
        } else if i == n - 1 {
            x[n - 1] - x[n - 2]
        } else {
            0.5 * (x[i + 1] - x[i - 1])
        };
        for m in 0..5 {
            d1[i * 5 + m] = w[m][1];
            d4[i * 5 + m] = l4[m] / h;
        }
    }
    (idx, d1, d4)
}

fn build_wsig(sig: &[f64]) -> [f64; 5] {
    let n = sig.len();
    let pts = [sig[n - 1], sig[n - 2], sig[n - 3], sig[n - 4], sig[n - 5]];
    let w = fornberg_weights(0.0, &pts, 1);
    [w[0][1], w[1][1], w[2][1], w[3][1], w[4][1]]
}

fn hw_to_surf_cd(cd: &[hw::HwCutCellData_lay_F64]) -> Vec<surf::HwCutCellData_lay_F64> {
    cd.iter()
        .map(|c| surf::HwCutCellData_lay_F64 {
            cx: surf::Complex_F64 {
                re: c.cx.re,
                im: c.cx.im,
            },
            cy: surf::Complex_F64 {
                re: c.cy.re,
                im: c.cy.im,
            },
            cz: surf::Complex_F64 {
                re: c.cz.re,
                im: c.cz.im,
            },
            cXs: c.cXs,
            cYs: c.cYs,
            dex: c.dex,
            act: c.act,
            phiSdf: c.phiSdf,
            hullS: surf::Vec3_F64 {
                x: c.hullS.x,
                y: c.hullS.y,
                z: c.hullS.z,
            },
            hullXB: surf::Vec3_F64 {
                x: c.hullXB.x,
                y: c.hullXB.y,
                z: c.hullXB.z,
            },
            hullNB: surf::Vec3_F64 {
                x: c.hullNB.x,
                y: c.hullNB.y,
                z: c.hullNB.z,
            },
        })
        .collect()
}

fn run_hullwave_fs_wls_mms(
    rt: &Runtime,
    hwk: &hw::HullwaveKernels,
    rk4k: &rk4::HullwaveRk4Kernels,
    surfk: &surf::HullwaveSurfaceKernels,
) -> Result<(bool, Value, Vec<CheckLine>), String> {
    // 4a: Zakharov free-surface RHS (`hw_fs_rhs_f64`)
    let h = 0.8_f64;
    let u_frame = 1.5_f64;
    let kz = 2.0_f64.sqrt() * PI;
    let ch_h = (kz * h).cosh();
    let mut de_errs = [0.0_f64; 3];
    let mut dp_errs = [0.0_f64; 3];
    let mut w_errs = [0.0_f64; 3];

    for (gi, &n1d) in [9usize, 17, 33].iter().enumerate() {
        let (nx, ny, nz) = (n1d, n1d, n1d);
        let n = nx * ny * nz;
        let nf = nx * ny;
        let x: Vec<f64> = (0..nx).map(|i| (i as f64) / ((nx - 1) as f64)).collect();
        let y = x.clone();
        let sig: Vec<f64> = (0..nz)
            .map(|k| -1.0 + (k as f64) / ((nz - 1) as f64))
            .collect();

        let mut phi3 = Vec::with_capacity(n);
        let mut wp = Vec::with_capacity(nf);
        let mut de_ex = Vec::with_capacity(nf);
        let mut dp_ex = Vec::with_capacity(nf);
        let mut w_ex = Vec::with_capacity(nf);

        for &xi in &x {
            let (sx, cx) = (PI * xi).sin_cos();
            for &yj in &y {
                let (sy, cy) = (PI * yj).sin_cos();
                let eta = 0.06 * cx * cy;
                let eta_x = -0.06 * PI * sx * cy;
                let eta_y = -0.06 * PI * cx * sy;
                let d2 = eta + h;
                let ch_s = (kz * d2).cosh() / ch_h;
                let sh_s = (kz * d2).sinh() / ch_h;
                let phi_s = cx * cy * ch_s;
                let we = cx * cy * kz * sh_s;
                let phi_s_x = -PI * sx * cy * ch_s + we * eta_x;
                let phi_s_y = -PI * cx * sy * ch_s + we * eta_y;
                let g_eta2 = 1.0 + eta_x * eta_x + eta_y * eta_y;
                de_ex.push(u_frame * eta_x - (eta_x * phi_s_x + eta_y * phi_s_y) + we * g_eta2);
                dp_ex.push(
                    u_frame * phi_s_x
                        - GRAV * eta
                        - 0.5 * (phi_s_x * phi_s_x + phi_s_y * phi_s_y)
                        + 0.5 * we * we * g_eta2,
                );
                w_ex.push(we);
                wp.push(rk4::HwWaterplaneNode_lay_F64 {
                    eta,
                    phiS: phi_s,
                    layer: 0,
                    nh: rk4::Complex_F64 { re: 0.0, im: 0.0 },
                });
                for &sk in &sig {
                    let z = -h + (sk + 1.0) * d2;
                    phi3.push(cx * cy * (kz * (z + h)).cosh() / ch_h);
                }
            }
        }
        let mut cd_rk4 = vec![rk4::HwCutCellData_lay_F64::default(); n];
        for c in &mut cd_rk4 {
            c.act = 1.0;
        }
        let (sx_idx, sx_d1, sx_d4) = build_hstencil(&x);
        let (sy_idx, sy_d1, sy_d4) = build_hstencil(&y);
        let wsig = build_wsig(&sig);

        let phi_b = rt.buffer_from_slice(&phi3).map_err(|e| e.to_string())?;
        let cd_b = rt.buffer_from_slice(&cd_rk4).map_err(|e| e.to_string())?;
        let wp_b = rt.buffer_from_slice(&wp).map_err(|e| e.to_string())?;
        let z_nf = rt.alloc_zeroed::<f64>(nf).map_err(|e| e.to_string())?;
        let x_b = rt.buffer_from_slice(&x).map_err(|e| e.to_string())?;
        let y_b = rt.buffer_from_slice(&y).map_err(|e| e.to_string())?;
        let s_b = rt.buffer_from_slice(&sig).map_err(|e| e.to_string())?;
        let sxi_b = rt.buffer_from_slice(&sx_idx).map_err(|e| e.to_string())?;
        let sx1_b = rt.buffer_from_slice(&sx_d1).map_err(|e| e.to_string())?;
        let sx4_b = rt.buffer_from_slice(&sx_d4).map_err(|e| e.to_string())?;
        let syi_b = rt.buffer_from_slice(&sy_idx).map_err(|e| e.to_string())?;
        let sy1_b = rt.buffer_from_slice(&sy_d1).map_err(|e| e.to_string())?;
        let sy4_b = rt.buffer_from_slice(&sy_d4).map_err(|e| e.to_string())?;
        let dims_rk4 = rk4::Tuple2_2 {
            _1: nx as i32,
            _2: rk4::Tuple2 {
                _1: ny as i32,
                _2: nz as i32,
            },
        };
        let out_b = rk4k
            .hw_fs_rhs_f64(
                &phi_b, &cd_b, &wp_b, &z_nf, &z_nf, &z_nf, &x_b, &y_b, &s_b, &sxi_b, &sx1_b,
                &sx4_b, &syi_b, &sy1_b, &sy4_b, wsig[0], wsig[1], wsig[2], wsig[3], wsig[4], h,
                GRAV, u_frame, 0.0, dims_rk4,
            )
            .map_err(|e| e.to_string())?;
        let out = out_b.to_vec();
        let rel_l2 = |num: &[f64], ex: &[f64]| -> f64 {
            let n2: f64 = num.iter().zip(ex).map(|(&a, &b)| (a - b).powi(2)).sum();
            let d2: f64 = ex.iter().map(|&b| b * b).sum();
            (n2 / d2).sqrt()
        };
        let de_n: Vec<f64> = out.iter().map(|v| v.x).collect();
        let dp_n: Vec<f64> = out.iter().map(|v| v.y).collect();
        let w_n: Vec<f64> = out.iter().map(|v| v.z).collect();
        de_errs[gi] = rel_l2(&de_n, &de_ex);
        dp_errs[gi] = rel_l2(&dp_n, &dp_ex);
        w_errs[gi] = rel_l2(&w_n, &w_ex);
    }
    let p_de = obs_order(de_errs[1], de_errs[2], 2.0);
    let p_dp = obs_order(dp_errs[1], dp_errs[2], 2.0);
    let p_w = obs_order(w_errs[1], w_errs[2], 2.0);
    let ok_fs = p_de >= 3.7 && p_dp >= 3.7 && p_w >= 3.7;

    // 4b: Degree-3 harmonic WLS surface reconstruction MMS (`hw_wls_eval_f64`) on submerged sphere
    let brick = bake_sphere_brick_hw(A_RAD, 0.005);
    let nq = 24usize;
    let golden = 0.5 * (1.0 + 5.0_f64.sqrt());
    let mut queries = Vec::with_capacity(nq);
    let mut q_phi_ex = Vec::with_capacity(nq);
    let mut q_grad_ex = Vec::with_capacity(nq);
    let mu_m1 = crate::solution_verification::MU;
    for k in 0..nq {
        let z_u = 1.0 - 2.0 * ((k as f64) + 0.5) / (nq as f64);
        let r_xy = (1.0 - z_u * z_u).max(0.0).sqrt();
        let th = 2.0 * PI * (k as f64) / golden;
        let n_vec = [r_xy * th.cos(), r_xy * th.sin(), z_u];
        let pt = [
            CENTER[0] + A_RAD * n_vec[0],
            CENTER[1] + A_RAD * n_vec[1],
            CENTER[2] + A_RAD * n_vec[2],
        ];
        let pe = dipole_phi_mu(pt, mu_m1);
        let ge = dipole_grad_mu(pt, mu_m1);
        let gn = ge[0] * n_vec[0] + ge[1] * n_vec[1] + ge[2] * n_vec[2];
        q_phi_ex.push(pe);
        q_grad_ex.push(ge);
        queries.push(surf::HwWlsQuery_lay_F64 {
            pos: surf::Vec3_F64 {
                x: pt[0],
                y: pt[1],
                z: pt[2],
            },
            norm: surf::Vec3_F64 {
                x: n_vec[0],
                y: n_vec[1],
                z: n_vec[2],
            },
            gn,
            active: 1.0,
        });
    }
    let q_b = rt.buffer_from_slice(&queries).map_err(|e| e.to_string())?;
    let shape1 = rt.alloc_zeroed::<i32>(1).map_err(|e| e.to_string())?;
    let mut phi_wls_errs = [0.0_f64; 3];
    let mut grad_wls_errs = [0.0_f64; 3];

    for (gi, &dx_s) in [0.05_f64, 0.025, 0.0125].iter().enumerate() {
        let nx = (1.2 / dx_s).round() as usize + 1;
        let ny = nx;
        let nz = (H_DEPTH / dx_s).round() as usize + 1;
        let x: Vec<f64> = (0..nx).map(|i| -0.6 + (i as f64) * dx_s).collect();
        let y = x.clone();
        let sig: Vec<f64> = (0..nz)
            .map(|k| -1.0 + (k as f64) / ((nz - 1) as f64))
            .collect();
        let eta = vec![0.0_f64; nx * ny];
        let cd = hw_assemble_cutcell(rt, hwk, &x, &y, &sig, &eta, H_DEPTH, &brick, CENTER, true)?;
        let cd_surf = hw_to_surf_cd(&cd);
        let mut phi_grid = Vec::with_capacity(nx * ny * nz);
        let mut phi_s_top = Vec::with_capacity(nx * ny);
        for &xi in &x {
            for &yj in &y {
                phi_s_top.push(dipole_phi_mu([xi, yj, 0.0], mu_m1));
                for &sk in &sig {
                    let z = -H_DEPTH + (sk + 1.0) * H_DEPTH;
                    phi_grid.push(dipole_phi_mu([xi, yj, z], mu_m1));
                }
            }
        }
        let phi_b = rt.buffer_from_slice(&phi_grid).map_err(|e| e.to_string())?;
        let cds_b = rt.buffer_from_slice(&cd_surf).map_err(|e| e.to_string())?;
        let eta_b = rt.buffer_from_slice(&eta).map_err(|e| e.to_string())?;
        let phis_b = rt
            .buffer_from_slice(&phi_s_top)
            .map_err(|e| e.to_string())?;
        let x_b = rt.buffer_from_slice(&x).map_err(|e| e.to_string())?;
        let y_b = rt.buffer_from_slice(&y).map_err(|e| e.to_string())?;
        let s_b = rt.buffer_from_slice(&sig).map_err(|e| e.to_string())?;
        let dims_s = surf::Tuple2_2 {
            _1: nx as i32,
            _2: surf::Tuple2 {
                _1: ny as i32,
                _2: nz as i32,
            },
        };
        let wls_b = surfk
            .hw_wls_eval_f64(
                &q_b,
                &phi_b,
                &cds_b,
                &eta_b,
                &phis_b,
                &x_b,
                &y_b,
                &s_b,
                &shape1,
                &shape1,
                H_DEPTH,
                2.5,
                surf::Vec3_F64::default(),
                surf::Vec3_F64::default(),
                surf::Quat2x2_F64 {
                    wx: surf::Complex_F64 { re: 1.0, im: 0.0 },
                    yz: surf::Complex_F64 { re: 0.0, im: 0.0 },
                },
                0.0,
                dims_s,
            )
            .map_err(|e| e.to_string())?;
        let wls = wls_b.to_vec();
        let ok_cnt = wls.iter().filter(|r| r.ok > 0).count();
        if ok_cnt != nq {
            return Err(format!(
                "hw_wls_eval_f64 only succeeded on {ok_cnt}/{nq} queries at dx={dx_s}"
            ));
        }
        let mut p_num = 0.0;
        let mut p_den = 0.0;
        let mut g_num = 0.0;
        let mut g_den = 0.0;
        for k in 0..nq {
            p_num += (wls[k].phiVal - q_phi_ex[k]).powi(2);
            p_den += q_phi_ex[k].powi(2);
            let g = wls[k].gradPhi;
            let ge = q_grad_ex[k];
            g_num += (g.x - ge[0]).powi(2) + (g.y - ge[1]).powi(2) + (g.z - ge[2]).powi(2);
            g_den += ge[0] * ge[0] + ge[1] * ge[1] + ge[2] * ge[2];
        }
        phi_wls_errs[gi] = (p_num / p_den).sqrt();
        grad_wls_errs[gi] = (g_num / g_den).sqrt();
    }
    let p_wls_phi = obs_order(phi_wls_errs[1], phi_wls_errs[2], 2.0);
    let p_wls_grad = obs_order(grad_wls_errs[1], grad_wls_errs[2], 2.0);
    let ok_wls = p_wls_phi >= 3.0 && p_wls_grad >= 2.0 && grad_wls_errs[2] < 1.0e-2;
    let all_ok = ok_fs && ok_wls;
    let checks = vec![
        if ok_fs {
            CheckLine::pass(format!(
                "hullwave_fs_wls.zakharov_fs_rhs: dEta~={p_de:.2}, dPhi~={p_dp:.2}, w~={p_w:.2} (>= 3.7)"
            ))
        } else {
            CheckLine::fail(format!(
                "hullwave_fs_wls.zakharov_fs_rhs: dEta~={p_de:.2}, dPhi~={p_dp:.2}, w~={p_w:.2}"
            ))
        },
        if ok_wls {
            CheckLine::pass(format!(
                "hullwave_fs_wls.harmonic_wls: phi~={p_wls_phi:.2} (>=3), grad~={p_wls_grad:.2} (>=2)"
            ))
        } else {
            CheckLine::fail(format!(
                "hullwave_fs_wls.harmonic_wls: phi~={p_wls_phi:.2}, grad~={p_wls_grad:.2}"
            ))
        },
    ];
    let json_val = json!({
        "zakharov_fs_rhs": {
            "N": [9, 17, 33],
            "deta_l2_rel": de_errs,
            "dphi_l2_rel": dp_errs,
            "w_l2_rel": w_errs,
            "deta_order_23": p_de,
            "dphi_order_23": p_dp,
            "w_order_23": p_w,
            "pass": ok_fs,
        },
        "harmonic_wls": {
            "dx": [0.05, 0.025, 0.0125],
            "phi_l2_rel": phi_wls_errs,
            "grad_l2_rel": grad_wls_errs,
            "phi_order_23": p_wls_phi,
            "grad_order_23": p_wls_grad,
            "pass": ok_wls,
        },
    });
    Ok((all_ok, json_val, checks))
}

// =============================================================================
// Suite 5: Symmetry, Far-Field Domain Size & GCIBM 3-Offset Shift Consistency
// =============================================================================

fn run_consistency_suite(
    rt: &Runtime,
    hwk: &hw::HullwaveKernels,
    ifk: &ifg::InterfoamKernels,
) -> Result<(bool, Value, Vec<CheckLine>), String> {
    let mut checks = Vec::new();

    // 5a: lam_hullwave full vs half y=0 symmetry plane
    let far_brick = empty_far_brick();
    let n_sym = 17usize;
    let x_w: Vec<f64> = (0..n_sym)
        .map(|i| (i as f64) / ((n_sym - 1) as f64))
        .collect();
    let y_w_full: Vec<f64> = (0..n_sym)
        .map(|j| -0.5 + (j as f64) / ((n_sym - 1) as f64))
        .collect();
    let y_w_half: Vec<f64> = (0..=(n_sym / 2))
        .map(|j| 0.5 * (j as f64) / ((n_sym / 2) as f64))
        .collect();
    let sig_w: Vec<f64> = (0..n_sym)
        .map(|k| -1.0 + (k as f64) / ((n_sym - 1) as f64))
        .collect();

    let solve_wavy_sym = |y_arr: &[f64]| -> Result<(Vec<f64>, Vec<bool>), String> {
        let (nx, ny, nz) = (x_w.len(), y_arr.len(), sig_w.len());
        let mut eta = Vec::with_capacity(nx * ny);
        let mut phi_d = Vec::with_capacity(nx * ny);
        for &xi in &x_w {
            for &yj in y_arr {
                eta.push(0.06 * (PI * xi).cos() * (2.0 * PI * yj).cos());
                phi_d.push((PI * xi).cos() * (2.0 * PI * yj).cos());
            }
        }
        let cd = hw_assemble_cutcell(
            rt,
            hwk,
            &x_w,
            y_arr,
            &sig_w,
            &eta,
            H_DEPTH,
            &far_brick,
            [100.0, 100.0, 100.0],
            true,
        )?;
        let rhs = build_cutcell_rhs(
            &x_w,
            y_arr,
            &sig_w,
            &eta,
            H_DEPTH,
            &cd,
            &phi_d,
            |_| [0.0; 3],
            None::<fn([f64; 3]) -> [f64; 3]>,
        );
        let phi = hw_solve_cutcell(rt, hwk, &cd, [nx, ny, nz], &rhs, 1, 1.0e-13, 200)?;
        let act: Vec<bool> = cd.iter().map(|c| c.act > 0.5).collect();
        Ok((phi, act))
    };

    let (phi_wf, act_wf) = solve_wavy_sym(&y_w_full)?;
    let (phi_wh, act_wh) = solve_wavy_sym(&y_w_half)?;
    let j0_w = y_w_full.len() / 2;
    let ny_wf = y_w_full.len();
    let ny_wh = y_w_half.len();
    let mut denom_w = 0.0_f64;
    let mut max_w_mir = 0.0_f64;
    let mut max_w_hf = 0.0_f64;
    for i in 0..n_sym {
        for jh in 0..ny_wh {
            let jp = j0_w + jh;
            let jm = j0_w - jh;
            for k in 0..n_sym {
                let id_p = (i * ny_wf + jp) * n_sym + k;
                let id_m = (i * ny_wf + jm) * n_sym + k;
                let id_h = (i * ny_wh + jh) * n_sym + k;
                if act_wf[id_p] {
                    denom_w = max_or_nan(denom_w, phi_wf[id_p].abs());
                    max_w_mir = max_or_nan(max_w_mir, (phi_wf[id_p] - phi_wf[id_m]).abs());
                }
                if act_wh[id_h] {
                    max_w_hf = max_or_nan(max_w_hf, (phi_wh[id_h] - phi_wf[id_p]).abs());
                }
            }
        }
    }
    let hw_wavy_mirror = max_w_mir / denom_w;
    let hw_wavy_half_vs_full = max_w_hf / denom_w;

    // 5a(ii): Immersed sphere cutting y=0
    let brick = bake_sphere_brick_hw(A_RAD, 0.005);
    let mu_sym = [0.3 * A_RAD * A_RAD, 0.0, 0.25 * A_RAD * A_RAD];
    let dx_sym = 0.05_f64;
    let nx_s = (1.2 / dx_sym).round() as usize + 1;
    let x_s: Vec<f64> = (0..nx_s).map(|i| -0.6 + (i as f64) * dx_sym).collect();
    let y_full = x_s.clone();
    let ny_sh = (0.6 / dx_sym).round() as usize + 1;
    let y_half: Vec<f64> = (0..ny_sh).map(|j| (j as f64) * dx_sym).collect();
    let nz_s = (H_DEPTH / dx_sym).round() as usize + 1;
    let sig_s: Vec<f64> = (0..nz_s)
        .map(|k| -1.0 + (k as f64) / ((nz_s - 1) as f64))
        .collect();

    let solve_sym_box = |y_arr: &[f64]| -> Result<(Vec<f64>, Vec<bool>), String> {
        let (nx, ny, nz) = (x_s.len(), y_arr.len(), sig_s.len());
        let eta = vec![0.0_f64; nx * ny];
        let mut phi_d = Vec::with_capacity(nx * ny);
        for &xi in &x_s {
            for &yj in y_arr {
                phi_d.push(dipole_phi_mu([xi, yj, 0.0], mu_sym));
            }
        }
        let cd = hw_assemble_cutcell(
            rt,
            hwk,
            &x_s,
            y_arr,
            &sig_s,
            &eta,
            H_DEPTH,
            &brick,
            CENTER,
            true,
        )?;
        let rhs = build_cutcell_rhs(
            &x_s,
            y_arr,
            &sig_s,
            &eta,
            H_DEPTH,
            &cd,
            &phi_d,
            |p| dipole_grad_mu(p, mu_sym),
            Some(|p| dipole_grad_mu(p, mu_sym)),
        );
        let phi = hw_solve_cutcell(rt, hwk, &cd, [nx, ny, nz], &rhs, 0, 1.0e-13, 200)?;
        let act: Vec<bool> = cd.iter().map(|c| c.act > 0.5).collect();
        Ok((phi, act))
    };
    let (phi_full, act_full) = solve_sym_box(&y_full)?;
    let (phi_half, act_half) = solve_sym_box(&y_half)?;
    let j0_s = y_full.len() / 2;
    let ny_sf = y_full.len();
    let mut denom_s = 0.0_f64;
    let mut max_s_mir = 0.0_f64;
    let mut max_s_hf = 0.0_f64;
    for i in 0..nx_s {
        for jh in 0..ny_sh {
            let jp = j0_s + jh;
            let jm = j0_s - jh;
            for k in 0..nz_s {
                let id_p = (i * ny_sf + jp) * nz_s + k;
                let id_m = (i * ny_sf + jm) * nz_s + k;
                let id_h = (i * ny_sh + jh) * nz_s + k;
                if act_full[id_p] {
                    denom_s = max_or_nan(denom_s, phi_full[id_p].abs());
                    max_s_mir = max_or_nan(max_s_mir, (phi_full[id_p] - phi_full[id_m]).abs());
                }
                if act_half[id_h] {
                    max_s_hf = max_or_nan(max_s_hf, (phi_half[id_h] - phi_full[id_p]).abs());
                }
            }
        }
    }
    let hw_mirror_err = max_s_mir / denom_s;
    let hw_half_vs_full = max_s_hf / denom_s;
    let ok_hw_sym = hw_wavy_mirror < 1.0e-11
        && hw_wavy_half_vs_full < 1.0e-11
        && hw_mirror_err < 1.0e-11
        && hw_half_vs_full < 1.0e-3;
    checks.push(if ok_hw_sym {
        CheckLine::pass(format!(
            "consistency.hullwave_symmetry_plane: wavy={hw_wavy_half_vs_full:.2e}, mir={hw_mirror_err:.2e}, hf={hw_half_vs_full:.2e}"
        ))
    } else {
        CheckLine::fail(format!(
            "consistency.hullwave_symmetry_plane: wavy={hw_wavy_half_vs_full:.2e}, mir={hw_mirror_err:.2e}, hf={hw_half_vs_full:.2e}"
        ))
    });

    // 5b: lam_hullwave unbounded domain-size convergence
    let dom_widths = [0.5_f64, 0.8, 1.1, 1.5];
    let dx_d = 0.05_f64;
    let nz_d = (H_DEPTH / dx_d).round() as usize + 1;
    let sig_d: Vec<f64> = (0..nz_d)
        .map(|k| -1.0 + (k as f64) / ((nz_d - 1) as f64))
        .collect();
    let mut dom_core_fields: Vec<Vec<f64>> = Vec::with_capacity(dom_widths.len());
    let mut dom_core_acts: Vec<Vec<bool>> = Vec::with_capacity(dom_widths.len());
    for &half_w in &dom_widths {
        let nd = ((2.0 * half_w) / dx_d).round() as usize + 1;
        let xd: Vec<f64> = (0..nd).map(|i| -half_w + (i as f64) * dx_d).collect();
        let yd = xd.clone();
        let eta = vec![0.0_f64; nd * nd];
        let mut phi_d = Vec::with_capacity(nd * nd);
        for &xi in &xd {
            for &yj in &yd {
                phi_d.push(dipole_phi_mu([xi, yj, 0.0], mu_sym));
            }
        }
        let cd = hw_assemble_cutcell(
            rt,
            hwk,
            &xd,
            &yd,
            &sig_d,
            &eta,
            H_DEPTH,
            &brick,
            CENTER,
            true,
        )?;
        let rhs = build_cutcell_rhs(
            &xd,
            &yd,
            &sig_d,
            &eta,
            H_DEPTH,
            &cd,
            &phi_d,
            |p| dipole_grad_mu(p, mu_sym),
            Some(|p| {
                let g = dipole_grad_mu(p, mu_sym);
                [0.0, 0.0, g[2]]
            }),
        );
        let phi = hw_solve_cutcell(rt, hwk, &cd, [nd, nd, nz_d], &rhs, 0, 1.0e-12, 200)?;
        let mut core_p = Vec::new();
        let mut core_a = Vec::new();
        for (i, &xi) in xd.iter().enumerate() {
            if xi.abs() > 0.4001 {
                continue;
            }
            for (j, &yj) in yd.iter().enumerate() {
                if yj.abs() > 0.4001 {
                    continue;
                }
                for k in 0..nz_d {
                    let id = (i * nd + j) * nz_d + k;
                    core_p.push(phi[id]);
                    core_a.push(cd[id].act > 0.5);
                }
            }
        }
        dom_core_fields.push(core_p);
        dom_core_acts.push(core_a);
    }
    let phi_ref_d = dom_core_fields.last().unwrap();
    let act_ref_d = dom_core_acts.last().unwrap();
    let ref_d_sq: f64 = phi_ref_d
        .iter()
        .zip(act_ref_d)
        .filter(|&(_, &a)| a)
        .map(|(&v, _)| v * v)
        .sum();
    let mut dom_trunc_errs = [0.0_f64; 3];
    for wi in 0..3 {
        let diff_sq: f64 = dom_core_fields[wi]
            .iter()
            .zip(phi_ref_d)
            .zip(act_ref_d)
            .filter(|&((_, _), &a)| a)
            .map(|((&v, &vr), _)| (v - vr).powi(2))
            .sum();
        dom_trunc_errs[wi] = (diff_sq / ref_d_sq).sqrt();
    }
    let ok_dom = dom_trunc_errs[2] < dom_trunc_errs[1]
        && dom_trunc_errs[1] < dom_trunc_errs[0]
        && dom_trunc_errs[2] < 1.0e-2;
    checks.push(if ok_dom {
        CheckLine::pass(format!(
            "consistency.hullwave_domain_size: trunc L2={:.2e}->{:.2e}->{:.2e} (< 1e-2)",
            dom_trunc_errs[0], dom_trunc_errs[1], dom_trunc_errs[2]
        ))
    } else {
        CheckLine::fail(format!(
            "consistency.hullwave_domain_size: trunc L2={:?}",
            dom_trunc_errs
        ))
    });

    // 5c & 5d: lam_interfoam reflection symmetry & 3-offset GCIBM shift sweep (uniform + stretched)
    let (nx_i, ny_i, nz_i) = (24usize, 20usize, 20usize);
    let dx_i = 0.06_f64;
    let dt_i = 0.004_f64;
    let r_sph = 0.25_f64;
    let u_inf_i = 1.0_f64;
    let dims_i = [nx_i, ny_i, nz_i];
    let n_tot_i = nx_i * ny_i * nz_i;
    let dims_raw_i = pack_if_dims(dims_i);
    let origin_i = [
        -0.5 * (nx_i as f64) * dx_i,
        -0.5 * (ny_i as f64) * dx_i,
        -0.5 * (nz_i as f64) * dx_i,
    ];
    let zc_i: Vec<f64> = (0..nz_i)
        .map(|k| origin_i[2] + ((k as f64) + 0.5) * dx_i)
        .collect();

    let sph_bk = bake_sphere_brick_hw(r_sph, 0.005);
    let bk_pool_b = rt
        .buffer_from_slice(&sph_bk.pool_f32)
        .map_err(|e| e.to_string())?;
    let bk_slots_b = rt
        .buffer_from_slice(&sph_bk.slots)
        .map_err(|e| e.to_string())?;
    let bk_coarse_b = rt
        .buffer_from_slice(&sph_bk.coarse_f32)
        .map_err(|e| e.to_string())?;
    let (if_bdims, if_bgeom) = sph_bk.if_dims_geom();

    let bc_at = |ix: usize, iy: usize, iz: usize| -> f64 {
        if iy == 0 || iy == ny_i - 1 || iz == 0 || iz == nz_i - 1 {
            -1.0
        } else if ix == 0 || ix == nx_i - 1 {
            1.0
        } else {
            0.0
        }
    };

    let build_sphere_if = |shift_z: f64, u_flow: f64| -> Result<(lam_rt::Buffer<ifg::Tuple2_7>, ifg::Tuple2_6), String> {
        let mut base = Vec::with_capacity(n_tot_i);
        for ix in 0..nx_i {
            for iy in 0..ny_i {
                for iz in 0..nz_i {
                    let bc = bc_at(ix, iy, iz);
                    let is_wall = bc <= -0.5;
                    base.push(make_sdf_cell(
                        if is_wall { 0.0 } else { 1.0 },
                        0.0,
                        GRAV * zc_i[iz],
                        bc,
                        10.0,
                        0.0,
                        [if is_wall { 0.0 } else { u_flow }, 0.0, 0.0],
                        0.0,
                        [1.0, 1.0, 1.0],
                    ));
                }
            }
        }
        let base_b = rt.buffer_from_slice(&base).map_err(|e| e.to_string())?;
        let pose = ifg::SdfPose_lay_F32 {
            cg: ifg::Vec3 {
                x: 0.0,
                y: 0.0,
                z: shift_z as f32,
            },
            pivot: ifg::Vec3::default(),
            quat: ifg::Quat2x2 {
                wx: ifg::Complex { re: 1.0, im: 0.0 },
                yz: ifg::Complex { re: 0.0, im: 0.0 },
            },
            demihullOffset: 0.0,
        };
        let baked = ifk
            .if0_sdf_two_level_geom(
                &base_b,
                &bk_pool_b,
                &bk_slots_b,
                &bk_coarse_b,
                if_bdims,
                if_bgeom,
                pose,
                dims_raw_i,
                ifg::Vec3 {
                    x: origin_i[0] as f32,
                    y: origin_i[1] as f32,
                    z: origin_i[2] as f32,
                },
                dx_i as f32,
                (0.65 * dx_i) as f32,
            )
            .map_err(|e| e.to_string())?;
        let mut cells = baked.to_vec();
        for c in &mut cells {
            if c._1._2.re <= 0.0 {
                c._2._1 = ifg::Vec3::default();
            }
        }
        let out_b = rt.buffer_from_slice(&cells).map_err(|e| e.to_string())?;
        Ok((out_b, pack_if_cfg(dt_i, dx_i, u_flow, 1.0, 0.78, 0.58)))
    };

    // Stretched symmetric axes
    let make_sym_stretched_axis = |n_ax: usize, length: f64| -> (Vec<f64>, Vec<f64>) {
        let eps = 0.14;
        let mut xf = Vec::with_capacity(n_ax + 1);
        for i in 0..=n_ax {
            let xi = (i as f64) / (n_ax as f64);
            xf.push(length * (xi - 0.5 - (eps / (2.0 * PI)) * (2.0 * PI * xi).sin()));
        }
        let c: Vec<f64> = (0..n_ax).map(|i| 0.5 * (xf[i] + xf[i + 1])).collect();
        let w: Vec<f64> = (0..n_ax).map(|i| xf[i + 1] - xf[i]).collect();
        (c, w)
    };
    let (xs_i, dxs_i) = make_sym_stretched_axis(nx_i, (nx_i as f64) * dx_i);
    let (ys_i, dys_i) = make_sym_stretched_axis(ny_i, (ny_i as f64) * dx_i);
    let (zs_i, dzs_i) = make_sym_stretched_axis(nz_i, (nz_i as f64) * dx_i);
    let dz_center_s = dzs_i[nz_i / 2];
    let mut pos_s = Vec::with_capacity(n_tot_i);
    for ix in 0..nx_i {
        for iy in 0..ny_i {
            for iz in 0..nz_i {
                pos_s.push(ifg::Vec3 {
                    x: xs_i[ix] as f32,
                    y: ys_i[iy] as f32,
                    z: zs_i[iz] as f32,
                });
            }
        }
    }
    let pos_s_b = rt.buffer_from_slice(&pos_s).map_err(|e| e.to_string())?;

    let build_sphere_if_stretched =
        |shift_z: f64, u_flow: f64| -> Result<(lam_rt::Buffer<ifg::Tuple2_11>, ifg::Tuple2_6), String> {
            let mut base = Vec::with_capacity(n_tot_i);
            for ix in 0..nx_i {
                for iy in 0..ny_i {
                    for iz in 0..nz_i {
                        let bc = bc_at(ix, iy, iz);
                        let is_wall = bc <= -0.5;
                        base.push(make_stretched_sdf_cell(
                            if is_wall { 0.0 } else { 1.0 },
                            0.0,
                            GRAV * zs_i[iz],
                            bc,
                            10.0,
                            0.0,
                            [if is_wall { 0.0 } else { u_flow }, 0.0, 0.0],
                            0.0,
                            [1.0, 1.0, 1.0],
                            [dxs_i[ix], dys_i[iy], dzs_i[iz]],
                        ));
                    }
                }
            }
            let base_b = rt.buffer_from_slice(&base).map_err(|e| e.to_string())?;
            let pose = ifg::SdfPose_lay_F32 {
                cg: ifg::Vec3 {
                    x: 0.0,
                    y: 0.0,
                    z: shift_z as f32,
                },
                pivot: ifg::Vec3::default(),
                quat: ifg::Quat2x2 {
                    wx: ifg::Complex { re: 1.0, im: 0.0 },
                    yz: ifg::Complex { re: 0.0, im: 0.0 },
                },
                demihullOffset: 0.0,
            };
            let baked = ifk
                .if0_sdf_stretched_two_level_geom(
                    &base_b,
                    &pos_s_b,
                    &bk_pool_b,
                    &bk_slots_b,
                    &bk_coarse_b,
                    if_bdims,
                    if_bgeom,
                    pose,
                    dims_raw_i,
                    0.65,
                )
                .map_err(|e| e.to_string())?;
            let mut cells = baked.to_vec();
            for c in &mut cells {
                if c._1._1._2.re <= 0.0 {
                    c._1._2._1 = ifg::Vec3::default();
                }
            }
            let out_b = rt.buffer_from_slice(&cells).map_err(|e| e.to_string())?;
            Ok((
                out_b,
                pack_if_cfg(dt_i, dz_center_s, u_flow, 1.0, 0.78, 0.58),
            ))
        };

    // 5c: Reflection symmetry (6 coupled steps at u = 1.0 m/s)
    let (mut g_sym, cfg_sym) = build_sphere_if(0.0, u_inf_i)?;
    for _ in 0..6 {
        g_sym = ifk
            .if2_sdf_mom_les_predict(&g_sym, dims_raw_i, cfg_sym)
            .map_err(|e| e.to_string())?;
        g_sym = ifk
            .if3_sdf_prgh_rhs_init(&g_sym, dims_raw_i, cfg_sym)
            .map_err(|e| e.to_string())?;
        g_sym = ifk
            .if4_sdf_prgh_poisson_pcg(&g_sym, dims_raw_i, cfg_sym)
            .map_err(|e| e.to_string())?;
        g_sym = ifk
            .if5_sdf_vel_correct(&g_sym, dims_raw_i, cfg_sym)
            .map_err(|e| e.to_string())?;
    }
    let c_sym = g_sym.to_vec();
    let mut u_scale = 1.0e-12_f64;
    let mut p_scale = 1.0e-12_f64;
    for c in &c_sym {
        u_scale = max_or_nan(u_scale, (c._2._1.x as f64).abs());
        p_scale = max_or_nan(p_scale, (c._2._2._1.x as f64).abs());
    }
    let mut ux_err = 0.0_f64;
    let mut uy_err = 0.0_f64;
    let mut uz_err = 0.0_f64;
    let mut p_err = 0.0_f64;
    for ix in 0..nx_i {
        for iy in 0..ny_i {
            let iym = ny_i - 1 - iy;
            for iz in 0..nz_i {
                let a = c_sym[(ix * ny_i + iy) * nz_i + iz];
                let b = c_sym[(ix * ny_i + iym) * nz_i + iz];
                ux_err = max_or_nan(ux_err, (a._2._1.x as f64 - b._2._1.x as f64).abs());
                uy_err = max_or_nan(uy_err, (a._2._1.y as f64 + b._2._1.y as f64).abs());
                uz_err = max_or_nan(uz_err, (a._2._1.z as f64 - b._2._1.z as f64).abs());
                p_err = max_or_nan(p_err, (a._2._2._1.x as f64 - b._2._2._1.x as f64).abs());
            }
        }
    }
    let ux_sym_err = ux_err / u_scale;
    let uy_asym_err = uy_err / u_scale;
    let uz_sym_err = uz_err / u_scale;
    let p_sym_err = p_err / p_scale;
    let ok_if_sym =
        ux_sym_err < 1.0e-4 && uy_asym_err < 1.0e-4 && uz_sym_err < 1.0e-4 && p_sym_err < 1.0e-4;
    checks.push(if ok_if_sym {
        CheckLine::pass(format!(
            "consistency.interfoam_reflection_symmetry: ux={ux_sym_err:.2e}, uy={uy_asym_err:.2e}, uz={uz_sym_err:.2e}, p={p_sym_err:.2e}"
        ))
    } else {
        CheckLine::fail(format!(
            "consistency.interfoam_reflection_symmetry: ux={ux_sym_err:.2e}, uy={uy_asym_err:.2e}, uz={uz_sym_err:.2e}, p={p_sym_err:.2e}"
        ))
    });

    // 5d: Standardized 3-offset GCIBM sub-cell shift sweep (0, 0.25, 0.50 dx)
    let exact_buoy = RHO_W * GRAV * (4.0 / 3.0) * PI * r_sph.powi(3);
    let offsets_frac = [0.0_f64, 0.25, 0.50];
    let mut buoy_vals = [0.0_f64; 3];
    let mut rest_fx_vals = [0.0_f64; 3];
    let mut run_fx_vals = [0.0_f64; 3];
    let mut buoy_vals_s = [0.0_f64; 3];
    let mut rest_fx_vals_s = [0.0_f64; 3];

    for (oi, &frac) in offsets_frac.iter().enumerate() {
        let (c_rest, t_rest) = build_sphere_if(frac * dx_i, 0.0)?;
        let f_rest = ifk
            .if6_sdf_two_phase_forces(&c_rest, dims_raw_i, t_rest)
            .map_err(|e| e.to_string())?;
        rest_fx_vals[oi] = (f_rest._2._2.re as f64).abs();
        buoy_vals[oi] = f_rest._2._2.im as f64;

        let (mut c_run, t_run) = build_sphere_if(frac * dx_i, u_inf_i)?;
        for _ in 0..6 {
            c_run = ifk
                .if2_sdf_mom_les_predict(&c_run, dims_raw_i, t_run)
                .map_err(|e| e.to_string())?;
            c_run = ifk
                .if3_sdf_prgh_rhs_init(&c_run, dims_raw_i, t_run)
                .map_err(|e| e.to_string())?;
            c_run = ifk
                .if4_sdf_prgh_poisson_pcg(&c_run, dims_raw_i, t_run)
                .map_err(|e| e.to_string())?;
            c_run = ifk
                .if5_sdf_vel_correct(&c_run, dims_raw_i, t_run)
                .map_err(|e| e.to_string())?;
        }
        let f_run = ifk
            .if6_sdf_two_phase_forces(&c_run, dims_raw_i, t_run)
            .map_err(|e| e.to_string())?;
        run_fx_vals[oi] = f_run._2._2.re as f64;

        let (cs_rest, ts_rest) = build_sphere_if_stretched(frac * dz_center_s, 0.0)?;
        let fs_rest = ifk
            .if6_sdf_stretched_two_phase_forces(&cs_rest, dims_raw_i, ts_rest)
            .map_err(|e| e.to_string())?;
        rest_fx_vals_s[oi] = (fs_rest._2._2.re as f64).abs();
        buoy_vals_s[oi] = fs_rest._2._2.im as f64;
    }

    let mean3 = |a: [f64; 3]| (a[0] + a[1] + a[2]) / 3.0;
    let spread3 = |a: [f64; 3]| {
        if a.iter().any(|v| !v.is_finite()) {
            return f64::NAN;
        }
        let mn = a[0].min(a[1]).min(a[2]);
        let mx = a[0].max(a[1]).max(a[2]);
        mx - mn
    };
    let buoy_mean_err = (mean3(buoy_vals) - exact_buoy).abs() / exact_buoy;
    let buoy_spread = spread3(buoy_vals) / exact_buoy;
    let rest_fx_max = rest_fx_vals
        .iter()
        .fold(0.0_f64, |acc, &v| max_or_nan(acc, v));
    let run_fx_mean = mean3(run_fx_vals);
    let run_fx_spread = spread3(run_fx_vals) / max_or_nan(run_fx_mean.abs(), 1.0e-12);
    let buoy_mean_err_s = (mean3(buoy_vals_s) - exact_buoy).abs() / exact_buoy;
    let buoy_spread_s = spread3(buoy_vals_s) / exact_buoy;
    let rest_fx_max_s = rest_fx_vals_s
        .iter()
        .fold(0.0_f64, |acc, &v| max_or_nan(acc, v));

    let ok_shift = buoy_mean_err < 0.03
        && buoy_spread < 0.03
        && rest_fx_max < 1.0e-2
        && buoy_mean_err_s < 0.03
        && buoy_spread_s < 0.03
        && rest_fx_max_s < 1.0e-2;
    checks.push(if ok_shift {
        CheckLine::pass(format!(
            "consistency.interfoam_gcibm_3offset: unif_err={:.2}% (spr={:.2}%), str_err={:.2}% (spr={:.2}%), rest_fx={rest_fx_max:.2e}",
            100.0 * buoy_mean_err,
            100.0 * buoy_spread,
            100.0 * buoy_mean_err_s,
            100.0 * buoy_spread_s,
        ))
    } else {
        CheckLine::fail(format!(
            "consistency.interfoam_gcibm_3offset: unif=({:.2}%,{:.2}%), str=({:.2}%,{:.2}%), rest=({rest_fx_max:.2e},{rest_fx_max_s:.2e})",
            100.0 * buoy_mean_err,
            100.0 * buoy_spread,
            100.0 * buoy_mean_err_s,
            100.0 * buoy_spread_s,
        ))
    });

    let all_ok = ok_hw_sym && ok_dom && ok_if_sym && ok_shift;
    let json_val = json!({
        "hullwave_symmetry_plane": {
            "wavy_mirror_rel": hw_wavy_mirror,
            "wavy_half_vs_full_rel": hw_wavy_half_vs_full,
            "sphere_mirror_rel": hw_mirror_err,
            "sphere_half_vs_full_rel": hw_half_vs_full,
            "pass": ok_hw_sym,
        },
        "hullwave_domain_size": {
            "half_widths_m": &dom_widths[0..3],
            "ref_half_width_m": dom_widths[3],
            "truncation_l2_rel": dom_trunc_errs,
            "monotonic": dom_trunc_errs[2] < dom_trunc_errs[1] && dom_trunc_errs[1] < dom_trunc_errs[0],
            "pass": ok_dom,
        },
        "interfoam_reflection_symmetry": {
            "ux_mirror_rel": ux_sym_err,
            "uy_antisym_rel": uy_asym_err,
            "uz_mirror_rel": uz_sym_err,
            "p_mirror_rel": p_sym_err,
            "pass": ok_if_sym,
        },
        "interfoam_gcibm_3offset": {
            "offsets_dx": offsets_frac,
            "exact_buoy_N": exact_buoy,
            "buoy_N": buoy_vals,
            "buoy_mean_rel_err": buoy_mean_err,
            "buoy_spread_rel": buoy_spread,
            "rest_fx_max_N": rest_fx_max,
            "run_fx_N": run_fx_vals,
            "run_fx_spread_rel": run_fx_spread,
            "stretched_buoy_N": buoy_vals_s,
            "stretched_buoy_mean_rel_err": buoy_mean_err_s,
            "stretched_buoy_spread_rel": buoy_spread_s,
            "stretched_rest_fx_max_N": rest_fx_max_s,
            "pass": ok_shift,
        },
    });
    Ok((all_ok, json_val, checks))
}

pub fn run(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    let rt = Runtime::new(opts.backend).map_err(|e| e.to_string())?;
    let ifk = ifg::InterfoamKernels::new(&rt).map_err(|e| e.to_string())?;
    let hwk = hw::HullwaveKernels::new(&rt).map_err(|e| e.to_string())?;
    let rk4k = rk4::HullwaveRk4Kernels::new(&rt).map_err(|e| e.to_string())?;
    let surfk = surf::HullwaveSurfaceKernels::new(&rt).map_err(|e| e.to_string())?;

    let mut checks = Vec::new();
    let (ok1, j1, c1) = run_interfoam_proj_mms(&rt, &ifk)?;
    checks.extend(c1);
    let (ok2, j2, c2) = run_interfoam_mom_mms(&rt, &ifk)?;
    checks.extend(c2);
    let (ok3, j3, c3) = run_hullwave_laplace_mms(&rt, &hwk)?;
    checks.extend(c3);
    let (ok4, j4, c4) = run_hullwave_fs_wls_mms(&rt, &hwk, &rk4k, &surfk)?;
    checks.extend(c4);
    let (ok5, j5, c5) = run_consistency_suite(&rt, &hwk, &ifk)?;
    checks.extend(c5);

    let all_pass = ok1 && ok2 && ok3 && ok4 && ok5;
    let result = json!({
        "backend": rt.backend().to_string(),
        "suites": {
            "interfoam_proj": j1,
            "interfoam_mom": j2,
            "hullwave_laplace": j3,
            "hullwave_fs_wls": j4,
            "consistency": j5,
        },
        "all_pass": all_pass,
    });
    Ok((rt.backend().to_string(), checks, result))
}
