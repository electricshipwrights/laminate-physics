//! Rust validation runner for `lam_hullwave/self_propulsion.lay` (`self_propulsion` suite).
//!
//! Emits the exact JSON structure consumed by `scripts/scorecard_suites.py:self_propulsion`
//! (`validation/results/self_propulsion_lamp.json`) and verifies:
//!   1. Tokyo 2015 JBC Case 1.5a self-propulsion operating point (NMRI MP687 FPP, `Fn = 0.142`).
//!   2. Coupled hull + propeller powering sweep comparing `PPTC VP1304` vs `@grad` `Opt-B`.
//!   3. Exact discrete thrust & torque conservation (`< 1e-12`) on `176 x 32 x 36 = 202,752`
//!      VOF cells (freshwater `1000` & seawater `1025`).
//!   4. Closed-loop multi-step positional PI RPM governor convergence & 4x `dt`-invariance.
//!   5. Optional `--bench-gpu` 202,752-cell Apple Metal GPU vs C99 CPU parity (`< 1e-12`).

use std::f64::consts::PI;
use std::time::Instant;

use lam_hullwave::{SelfPropulsionSolver, self_propulsion_gen as sp};
use lam_rt::{Backend, Runtime};
use serde_json::{Map, Value, json};

use crate::{CheckLine, ValidateOptions, load_json, max_or_nan, polyfit_quad, round_dp};

pub fn run(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    let rt = Runtime::new(opts.backend).map_err(|e| e.to_string())?;
    let solver = SelfPropulsionSolver::new(&rt)?;
    let k = solver.raw_kernels();
    let backend_name = rt.backend().to_string();
    let mut checks = Vec::new();
    let mut results = Map::new();

    // Load JBC MP687 FPP open-water curves & fit quadratics
    let jbc_ds = load_json(&opts.repo_root, "validation/literature/t2015_jbc_wave_wake.json")?;
    let jbc_pts = jbc_ds["propeller_mp687_open_water"]["points"]
        .as_array()
        .ok_or("missing JBC MP687 open_water points")?;
    let js: Vec<f64> = jbc_pts.iter().map(|p| p["J"].as_f64().unwrap()).collect();
    let kts: Vec<f64> = jbc_pts.iter().map(|p| p["KT"].as_f64().unwrap()).collect();
    let kq10s: Vec<f64> = jbc_pts
        .iter()
        .map(|p| p["10KQ"].as_f64().unwrap())
        .collect();
    let c_kt = polyfit_quad(&js, &kts)?;
    let c_kq10 = polyfit_quad(&js, &kq10s)?;
    let prop_mp687 = sp::SpPropCurve {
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

    // --- 1. Tokyo 2015 JBC Case 1.5a Self-Propulsion EFD ---
    let jbc_sp = [sp::SpHullSpeed {
        uShip: 1.179,
        rBare: 36.44,
        wakeFrac: 1.0 - 0.552,
        thrustDed: 1.0 - 0.803,
        etaR: 1.011,
        sfc: 18.2,
    }];
    let jbc_buf = rt.buffer_from_slice(&jbc_sp).map_err(|e| e.to_string())?;
    let op_jbc = k
        .sp_operating_point_f64(&jbc_buf, prop_mp687)
        .map_err(|e| e.to_string())?
        .as_slice()[0];
    let bal_err = (op_jbc.thrustN * 0.803 - (36.44 - 18.2)).abs();
    let eta_d_check = (op_jbc.peW / op_jbc.pdW - op_jbc.etaD).abs();
    let jbc_ok = bal_err < 1.0e-11
        && (op_jbc.nRps - 7.80).abs() / 7.80 < 0.03
        && eta_d_check < 1.0e-12;
    let jbc_msg = format!(
        "JBC Case 1.5a: n_SP={:.4} rps (EFD 7.80), KT={:.4} (EFD 0.217), bal_err={:.2e} N, peW/pdW err={:.2e}",
        op_jbc.nRps, op_jbc.kt, bal_err, eta_d_check
    );
    checks.push(if jbc_ok {
        CheckLine::pass(jbc_msg)
    } else {
        CheckLine::fail(jbc_msg)
    });

    results.insert(
        "jbc_case_1_5a".to_string(),
        json!({
            "n_rps": round_dp(op_jbc.nRps, 4),
            "efd_n_rps": 7.80,
            "J": round_dp(op_jbc.jAdv, 4),
            "KT": round_dp(op_jbc.kt, 4),
            "efd_KT": 0.217,
            "KQ10": round_dp(op_jbc.kq10, 4),
            "thrust_N": round_dp(op_jbc.thrustN, 3),
            "thrust_balance_err_N": bal_err,
            "peW_over_pdW_err": eta_d_check,
            "etaO": round_dp(op_jbc.etaO, 4),
            "etaH": round_dp(op_jbc.etaH, 4),
            "etaD": round_dp(op_jbc.etaD, 4),
            "C_T": round_dp(op_jbc.ctLoading, 3),
            "u_ind_m_s": round_dp(op_jbc.uIndAxial, 4),
        }),
    );

    // --- 2. Coupled Speed-Powering Curve: PPTC VP1304 vs `@grad` Opt-B ---
    let popt = load_json(&opts.repo_root, "validation/results/demo_propeller_grad_opt.json")?;
    let sw_vp = popt["vp1304_baseline"]["open_water_sweep"]
        .as_array()
        .ok_or("missing vp1304_baseline.open_water_sweep")?;
    let sw_ob = popt["benchmark_b_open_water_sweep"]
        .as_array()
        .ok_or("missing benchmark_b_open_water_sweep")?;
    let j_sw: Vec<f64> = sw_vp.iter().map(|r| r["J"].as_f64().unwrap()).collect();
    let kt_vp = polyfit_quad(
        &j_sw,
        &sw_vp.iter().map(|r| r["kt"].as_f64().unwrap()).collect::<Vec<_>>(),
    )?;
    let kq_vp = polyfit_quad(
        &j_sw,
        &sw_vp
            .iter()
            .map(|r| r["kq10"].as_f64().unwrap())
            .collect::<Vec<_>>(),
    )?;
    let kt_ob = polyfit_quad(
        &j_sw,
        &sw_ob.iter().map(|r| r["kt"].as_f64().unwrap()).collect::<Vec<_>>(),
    )?;
    let kq_ob = polyfit_quad(
        &j_sw,
        &sw_ob
            .iter()
            .map(|r| r["kq10"].as_f64().unwrap())
            .collect::<Vec<_>>(),
    )?;
    let prop_vp = sp::SpPropCurve {
        dProp: 0.250,
        rho: 1000.0,
        kt0: kt_vp[0],
        kt1: kt_vp[1],
        kt2: kt_vp[2],
        kq0: kq_vp[0],
        kq1: kq_vp[1],
        kq2: kq_vp[2],
        etaShaft: 0.98,
    };
    let prop_ob = sp::SpPropCurve {
        dProp: 0.250,
        rho: 1000.0,
        kt0: kt_ob[0],
        kt1: kt_ob[1],
        kt2: kt_ob[2],
        kq0: kq_ob[0],
        kq1: kq_ob[1],
        kq2: kq_ob[2],
        etaShaft: 0.98,
    };

    let hull_pts: Vec<sp::SpHullSpeed> = (0..9)
        .map(|i| {
            let u = 1.8 + 0.2 * (i as f64);
            sp::SpHullSpeed {
                uShip: u,
                rBare: 24.0 * u.powf(2.15),
                wakeFrac: 0.22,
                thrustDed: 0.14,
                etaR: 1.01,
                sfc: 0.0,
            }
        })
        .collect();
    let hp_buf = rt.buffer_from_slice(&hull_pts).map_err(|e| e.to_string())?;
    let ops_vp = k
        .sp_operating_point_f64(&hp_buf, prop_vp)
        .map_err(|e| e.to_string())?;
    let ops_ob = k
        .sp_operating_point_f64(&hp_buf, prop_ob)
        .map_err(|e| e.to_string())?;

    let mut vp_rows = Vec::with_capacity(9);
    let mut ob_rows = Vec::with_capacity(9);
    let mut all_opt_better = true;
    for (rv, ro) in ops_vp.as_slice().iter().zip(ops_ob.as_slice().iter()) {
        if !(ro.pdW < rv.pdW) {
            all_opt_better = false;
        }
        vp_rows.push(json!({
            "u": round_dp(rv.uShip, 1),
            "n": round_dp(rv.nRps, 3),
            "J": round_dp(rv.jAdv, 3),
            "pdW": round_dp(rv.pdW, 2),
            "etaD": round_dp(rv.etaD, 4),
        }));
        ob_rows.push(json!({
            "u": round_dp(ro.uShip, 1),
            "n": round_dp(ro.nRps, 3),
            "J": round_dp(ro.jAdv, 3),
            "pdW": round_dp(ro.pdW, 2),
            "etaD": round_dp(ro.etaD, 4),
        }));
    }
    let last_vp = ops_vp.as_slice().last().unwrap();
    let last_ob = ops_ob.as_slice().last().unwrap();
    let dp_pct = (last_ob.pdW - last_vp.pdW) / last_vp.pdW * 100.0;
    let pow_msg = format!(
        "VP1304 vs @grad Opt-B powering (U=1.8..3.4 m/s): Opt-B lowers P_D at all 9 speeds ({dp_pct:+.1}% at 3.4 m/s)"
    );
    checks.push(if all_opt_better {
        CheckLine::pass(pow_msg)
    } else {
        CheckLine::fail(pow_msg)
    });
    results.insert(
        "vp1304_vs_opt_b_powering".to_string(),
        json!({ "vp1304": vp_rows, "opt_b": ob_rows }),
    );

    // --- 3. Exact 3D Actuator-Disk Conservation on 176x32x36 = 202,752 VOF Cells ---
    let (nx, ny, nz) = (176usize, 32usize, 36usize);
    let n_cells = nx * ny * nz;
    let dx = 0.09_f64;
    let dv_cell = dx * dx * dx;
    let mut cells = Vec::with_capacity(n_cells);
    for ix in 0..nx {
        let x = (ix as f64) * dx;
        for iy in 0..ny {
            let y = -1.44 + (iy as f64) * dx;
            for iz in 0..nz {
                let z = -1.62 + (iz as f64) * dx;
                cells.push(sp::SpFluidCell {
                    pos: sp::Vec3_F64 { x, y, z },
                    vel: sp::Vec3_F64 {
                        x: 0.72,
                        y: 0.0,
                        z: 0.0,
                    },
                    alpha: 1.0,
                    bc: 0.0,
                    phi: 0.5,
                });
            }
        }
    }
    let disk = sp::SpDiskGeom {
        ctr: sp::Vec3_F64 {
            x: 6.905,
            y: 0.0,
            z: -0.2875,
        },
        axis: sp::Vec3_F64 {
            x: 1.0,
            y: 0.0,
            z: 0.0,
        },
        rHub: 0.0183,
        rEff: 0.1015_f64.max(1.35 * dx),
        halfThick: 0.85 * dx,
        dx,
        dV: dv_cell,
        rhoWater: 1000.0,
    };
    let cells_buf = rt.buffer_from_slice(&cells).map_err(|e| e.to_string())?;
    let t_smp = Instant::now();
    let smp = k
        .sp_disk_sample_f64(&cells_buf, disk)
        .map_err(|e| e.to_string())?;
    let smp_ms = t_smp.elapsed().as_secs_f64() * 1000.0;

    let (t_target, q_target, dt, u_cap) = (125.4_f64, 3.42_f64, 0.004_f64, 7.4_f64);
    let t_inj = Instant::now();
    let vel_out_buf = k
        .sp_disk_inject_f64(
            &cells_buf, disk, smp.wSum, smp.wrSum, t_target, q_target, dt, u_cap,
        )
        .map_err(|e| e.to_string())?;
    let inj_ms = t_inj.elapsed().as_secs_f64() * 1000.0;

    let measure_tq = |vels: &[sp::Vec3_F64], rho_w: f64| -> (f64, f64) {
        let mut t_sum = 0.0_f64;
        let mut q_sum = 0.0_f64;
        for (c, v) in cells.iter().zip(vels.iter()) {
            let dvx = v.x - c.vel.x;
            let dvy = v.y - c.vel.y;
            let dvz = v.z - c.vel.z;
            t_sum += rho_w * (dvx / dt) * dv_cell;
            let ry = c.pos.y - disk.ctr.y;
            let rz = c.pos.z - disk.ctr.z;
            let r_rad = ry.hypot(rz);
            if r_rad > 1.0e-6 {
                let ty = rz / r_rad;
                let tz = -ry / r_rad;
                let dv_tg = dvy * ty + dvz * tz;
                q_sum += rho_w * r_rad * (dv_tg / dt) * dv_cell;
            }
        }
        (t_sum, q_sum)
    };

    let (t_meas, q_meas) = measure_tq(vel_out_buf.as_slice(), 1000.0);
    let t_rel_err = (t_meas - t_target).abs() / t_target;
    let q_rel_err = (q_meas - q_target).abs() / q_target;

    let mut disk_sw = disk;
    disk_sw.rhoWater = 1025.0;
    let vel_sw_buf = k
        .sp_disk_inject_f64(
            &cells_buf, disk_sw, smp.wSum, smp.wrSum, t_target, q_target, dt, u_cap,
        )
        .map_err(|e| e.to_string())?;
    let (t_sw, q_sw) = measure_tq(vel_sw_buf.as_slice(), 1025.0);
    let t_sw_err = (t_sw - t_target).abs() / t_target;
    let q_sw_err = (q_sw - q_target).abs() / q_target;

    let disk_ok = t_rel_err.is_finite()
        && q_rel_err.is_finite()
        && t_sw_err.is_finite()
        && q_sw_err.is_finite()
        && t_rel_err < 1.0e-12
        && q_rel_err < 1.0e-12
        && t_sw_err < 1.0e-12
        && q_sw_err < 1.0e-12;
    let disk_msg = format!(
        "202,752-cell actuator-disk conservation: T_err={t_rel_err:.2e} (sw={t_sw_err:.2e}), Q_err={q_rel_err:.2e} (sw={q_sw_err:.2e})"
    );
    checks.push(if disk_ok {
        CheckLine::pass(disk_msg)
    } else {
        CheckLine::fail(disk_msg)
    });

    let (smp_key, inj_key) = if backend_name == "cpu" {
        ("c99_sample_ms", "c99_inject_ms")
    } else {
        ("metal_sample_ms", "metal_inject_ms")
    };
    let mut disk_obj = Map::new();
    disk_obj.insert("n_cells".to_string(), json!(n_cells));
    disk_obj.insert("active_cells".to_string(), json!(round_dp(smp.activeW, 1)));
    disk_obj.insert("thrust_rel_err".to_string(), json!(t_rel_err));
    disk_obj.insert("torque_rel_err".to_string(), json!(q_rel_err));
    disk_obj.insert("seawater_1025_thrust_rel_err".to_string(), json!(t_sw_err));
    disk_obj.insert("seawater_1025_torque_rel_err".to_string(), json!(q_sw_err));
    disk_obj.insert(smp_key.to_string(), json!(round_dp(smp_ms, 3)));
    disk_obj.insert(inj_key.to_string(), json!(round_dp(inj_ms, 3)));
    results.insert("actuator_disk_conservation".to_string(), Value::Object(disk_obj));

    // --- 4. Closed-Loop Multi-Step Positional PI Governor Convergence & dt-Invariance ---
    let gov_p = sp::SpGovernorParams {
        nRef: 6.0,
        kp: 0.03,
        ki: 0.25,
        nMin: 2.0,
        nMax: 25.0,
        intClamp: 200.0,
    };
    let dp_jbc = prop_mp687.dProp;
    let a0_jbc = 0.25 * PI * dp_jbc * dp_jbc;
    let run_closed_loop = |dt_step: f64| -> Result<(f64, f64, f64, f64, f64), String> {
        let mut n_cur = 6.0_f64;
        let mut int_cur = 0.0_f64;
        let n_steps = (12.0 / dt_step).round() as usize;
        let mut max_mom_res = 0.0_f64;
        let mut max_j_res = 0.0_f64;
        let mut n_at_1s = 0.0_f64;
        for step in 0..n_steps {
            let j_true = op_jbc.va / (n_cur * dp_jbc);
            let kt_true =
                prop_mp687.kt0 + prop_mp687.kt1 * j_true + prop_mp687.kt2 * j_true * j_true;
            let t_true = (prop_mp687.rho * n_cur * n_cur * dp_jbc.powi(4) * kt_true).max(0.0);
            let u_ind_true = 0.5
                * ((op_jbc.va * op_jbc.va + 2.0 * t_true / (prop_mp687.rho * a0_jbc)).sqrt()
                    - op_jbc.va);
            let u_disk_live = op_jbc.va + u_ind_true;
            let fx_hull_live = 36.44 + (1.0 - 0.803) * t_true;
            let go = k
                .sp_coupled_governor_step_f64(
                    u_disk_live,
                    fx_hull_live,
                    18.2,
                    n_cur,
                    int_cur,
                    dt_step,
                    prop_mp687,
                    gov_p,
                )
                .map_err(|e| e.to_string())?;
            max_mom_res = max_or_nan(max_mom_res, (go.vaEst + go.uInd - u_disk_live).abs());
            max_j_res = max_or_nan(max_j_res, (go.jAdv - go.vaEst / (n_cur * dp_jbc)).abs());
            n_cur = go.nNext;
            int_cur = go.intErrNext;
            if (((step + 1) as f64) * dt_step - 1.0).abs() < 0.5 * dt_step {
                n_at_1s = n_cur;
            }
        }
        let n_err_vs_op = (n_cur - op_jbc.nRps).abs();
        Ok((n_at_1s, n_cur, n_err_vs_op, max_mom_res, max_j_res))
    };

    let (c_n1, c_nfin, c_err, c_mom, c_j) = run_closed_loop(0.02)?;
    let (f_n1, f_nfin, f_err, f_mom, f_j) = run_closed_loop(0.005)?;
    let dt_inv_1s = (c_n1 - f_n1).abs();
    let dt_inv_fin = (c_nfin - f_nfin).abs();
    let gov_ok = c_err.is_finite()
        && f_err.is_finite()
        && c_mom.is_finite()
        && f_mom.is_finite()
        && c_j.is_finite()
        && f_j.is_finite()
        && dt_inv_1s.is_finite()
        && dt_inv_fin.is_finite()
        && c_err < 1.0e-4
        && f_err < 1.0e-4
        && c_mom < 1.0e-13
        && f_mom < 1.0e-13
        && c_j < 1.0e-13
        && f_j < 1.0e-13
        && dt_inv_1s < 0.03
        && dt_inv_fin < 1.0e-4;
    let gov_msg = format!(
        "Closed-loop PI governor (dt=0.02 vs 0.005 s): n_err={c_err:.2e}/{f_err:.2e}, dt_inv(1s)={dt_inv_1s:.4} rps"
    );
    checks.push(if gov_ok {
        CheckLine::pass(gov_msg)
    } else {
        CheckLine::fail(gov_msg)
    });

    results.insert(
        "closed_loop_governor".to_string(),
        json!({
            "target_n_rps": round_dp(op_jbc.nRps, 6),
            "dt_002": {
                "dt": 0.02,
                "n_at_1s": c_n1,
                "n_final": c_nfin,
                "n_err_vs_op": c_err,
                "max_momentum_res_m_s": c_mom,
                "max_j_consistency_err": c_j,
            },
            "dt_0005": {
                "dt": 0.005,
                "n_at_1s": f_n1,
                "n_final": f_nfin,
                "n_err_vs_op": f_err,
                "max_momentum_res_m_s": f_mom,
                "max_j_consistency_err": f_j,
            },
            "dt_invariance_1s_rps": round_dp(dt_inv_1s, 5),
            "dt_invariance_final_rps": dt_inv_fin,
        }),
    );

    // --- 5. Optional Live Apple Silicon Metal GPU 202,752-Cell Actuator-Disk Benchmark ---
    if opts.bench_gpu {
        let rt_cpu = Runtime::new(Backend::Cpu).map_err(|e| e.to_string())?;
        let sol_cpu = SelfPropulsionSolver::new(&rt_cpu)?;
        let c_cpu = rt_cpu
            .buffer_from_slice(&cells)
            .map_err(|e| e.to_string())?;
        let t_cpu = Instant::now();
        let cpu_vel = sol_cpu
            .raw_kernels()
            .sp_disk_inject_f64(
                &c_cpu, disk, smp.wSum, smp.wrSum, t_target, q_target, dt, u_cap,
            )
            .map_err(|e| e.to_string())?;
        let c99_ms = t_cpu.elapsed().as_secs_f64() * 1000.0;

        let rt_mtl = Runtime::new(Backend::Metal).map_err(|e| e.to_string())?;
        let sol_mtl = SelfPropulsionSolver::new(&rt_mtl)?;
        let c_mtl = rt_mtl
            .buffer_from_slice(&cells)
            .map_err(|e| e.to_string())?;
        // Warmup + 10-rep average
        let _ = sol_mtl
            .raw_kernels()
            .sp_disk_inject_f64(
                &c_mtl, disk, smp.wSum, smp.wrSum, t_target, q_target, dt, u_cap,
            )
            .map_err(|e| e.to_string())?;
        let reps = 10usize;
        let t_mtl = Instant::now();
        let mut mtl_vel = None;
        for _ in 0..reps {
            mtl_vel = Some(
                sol_mtl
                    .raw_kernels()
                    .sp_disk_inject_f64(
                        &c_mtl, disk, smp.wSum, smp.wrSum, t_target, q_target, dt, u_cap,
                    )
                    .map_err(|e| e.to_string())?,
            );
        }
        let gpu_ms = (t_mtl.elapsed().as_secs_f64() * 1000.0) / (reps as f64);
        let mtl_slice = mtl_vel.unwrap();

        let mut max_diff = 0.0_f64;
        for (a, b) in cpu_vel.as_slice().iter().zip(mtl_slice.as_slice().iter()) {
            max_diff = max_or_nan(max_diff, (a.x - b.x).abs());
            max_diff = max_or_nan(max_diff, (a.y - b.y).abs());
            max_diff = max_or_nan(max_diff, (a.z - b.z).abs());
        }
        let gpu_ok = max_diff.is_finite() && max_diff < 1.0e-12;
        let gpu_msg = format!(
            "202,752-cell Metal GPU sp_disk_inject_f64: GPU={gpu_ms:.3} ms vs C99={c99_ms:.3} ms (max_diff={max_diff:.2e} < 1e-12)"
        );
        checks.push(if gpu_ok {
            CheckLine::pass(gpu_msg)
        } else {
            CheckLine::fail(gpu_msg)
        });
        results.insert(
            "gpu_disk_bench".to_string(),
            json!({
                "n_cells": n_cells,
                "gpu_ms": round_dp(gpu_ms, 3),
                "c99_ms": round_dp(c99_ms, 3),
                "gpu_speedup_vs_c99": round_dp(c99_ms / gpu_ms.max(1.0e-6), 2),
                "max_gpu_vs_c99_diff": max_diff,
            }),
        );
    }

    Ok((backend_name, checks, Value::Object(results)))
}
