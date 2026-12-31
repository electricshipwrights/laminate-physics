//! Physical & `@grad` optimization validation suite for differentiable time-domain cut-cell
//! 6-DOF seakeeping (`lam_hullwave/hullwave_grad_td.lay`, `hullwave_grad_td` suite,
//! replacing `scripts/validate_hullwave_grad_td.py`).

use std::f64::consts::PI;

use lam_artifacts::{MeshArtifact, SdfBrickArtifact};
use lam_hullwave::{
    HullwaveTdSolver, TankGridSpec, TdObjectiveWeights, TdRigidSpec, TdSeakeepingConfig, TdWaveSpec,
};
use lam_rt::Runtime;
use lam_sdf::{MeshSdfBaker, SdfBakeConfig};
use serde_json::{Value, json};

use crate::{CheckLine, ValidateOptions};

const GRAV: f64 = 9.81;
const RHO: f64 = 1000.0;

/// Ordinary least-squares harmonic fit `y(t) = c0 + c1*cos(w*t) + c2*sin(w*t)` -> `(c0, hypot(c1, c2))`.
fn harmonic_amp(ts: &[f64], ys: &[f64], omega: f64) -> Result<(f64, f64), String> {
    if ts.len() != ys.len() || ts.len() < 4 {
        return Err(format!("harmonic_amp needs >= 4 samples (got {})", ts.len()));
    }
    let mut ata = [[0.0_f64; 3]; 3];
    let mut aty = [0.0_f64; 3];
    for (&t, &y) in ts.iter().zip(ys.iter()) {
        let (s, c) = (omega * t).sin_cos();
        let row = [1.0, c, s];
        for i in 0..3 {
            aty[i] += row[i] * y;
            for j in 0..3 {
                ata[i][j] += row[i] * row[j];
            }
        }
    }
    let mut aug = [
        [ata[0][0], ata[0][1], ata[0][2], aty[0]],
        [ata[1][0], ata[1][1], ata[1][2], aty[1]],
        [ata[2][0], ata[2][1], ata[2][2], aty[2]],
    ];
    for col in 0..3 {
        let mut piv = col;
        for row in (col + 1)..3 {
            if aug[row][col].abs() > aug[piv][col].abs() {
                piv = row;
            }
        }
        aug.swap(col, piv);
        let d = aug[col][col];
        if d.abs() < 1.0e-15 {
            return Err("singular normal matrix in harmonic_amp".to_string());
        }
        for row in (col + 1)..3 {
            let f = aug[row][col] / d;
            for k in col..4 {
                aug[row][k] -= f * aug[col][k];
            }
        }
    }
    let mut c = [0.0_f64; 3];
    for i in (0..3).rev() {
        let mut rhs = aug[i][3];
        for j in (i + 1)..3 {
            rhs -= aug[i][j] * c[j];
        }
        c[i] = rhs / aug[i][i];
    }
    Ok((c[0], c[1].hypot(c[2])))
}

/// Stretched symmetric tank grid matching `build_wigley4_grid` in the Wigley IV head-wave test.
fn build_wigley4_tank(delta: f64, h_depth: f64) -> TankGridSpec {
    let stretched_nodes = |lo: f64, hi: f64, d0: f64, c_lo: f64, c_hi: f64, ratio: f64| -> Vec<f64> {
        let n_core = ((c_hi - c_lo) / d0).round().max(2.0) as usize;
        let mut pts: Vec<f64> = (0..=n_core)
            .map(|i| c_lo + (c_hi - c_lo) * (i as f64) / (n_core as f64))
            .collect();
        let mut left = Vec::new();
        let mut cur = c_lo;
        let mut step = d0 * ratio;
        while cur - step > lo + 0.5 * step {
            cur -= step;
            left.push(cur);
            step *= ratio;
        }
        left.push(lo);
        left.reverse();
        left.extend(pts.drain(..));
        let mut cur = c_hi;
        let mut step = d0 * ratio;
        while cur + step < hi - 0.5 * step {
            cur += step;
            left.push(cur);
            step *= ratio;
        }
        left.push(hi);
        left
    };
    let x = stretched_nodes(-7.5, 7.0, delta, -2.0, 2.0, 1.15);
    let y = stretched_nodes(-3.2, 3.2, delta, -0.7, 0.7, 1.15);
    let mut s = vec![0.0_f64];
    let mut cur = 0.0_f64;
    let mut step = (delta / h_depth).min(0.08);
    while cur + step < 1.0 - 0.5 * step {
        cur += step;
        s.push(cur);
        step *= 1.12;
    }
    s.push(1.0);
    let sig: Vec<f64> = s.into_iter().rev().map(|v| -v).collect();
    TankGridSpec {
        x,
        y,
        sig,
        h_depth,
        eps_scale: 0.6,
        nu_max: 8.0,
        sponge_xmin: 4.5,
        sponge_xmax: 4.5,
        sponge_ymin: 2.0,
        sponge_ymax: 2.0,
    }
}

fn morph_brick(base: &SdfBrickArtifact, dp: &[f64], dc: &[f64], scale: f64) -> SdfBrickArtifact {
    let mut b = base.clone();
    for (p, &d) in b.pool.iter_mut().zip(dp.iter()) {
        *p = (*p as f64 + scale * d) as f32;
    }
    for (c, &d) in b.coarse.iter_mut().zip(dc.iter()) {
        *c = (*c as f64 + scale * d) as f32;
    }
    b
}

pub fn run(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    let rt = Runtime::new(opts.backend).map_err(|e| e.to_string())?;
    let backend_name = rt.backend().to_string();
    let sdf_baker = MeshSdfBaker::new(&rt)?;
    let td_solver = HullwaveTdSolver::new(&rt)?;

    let mut checks = Vec::new();

    // --- Tests 1-3: Journée Wigley IV curved hull (L=3.0 m, B=0.6 m, T=0.1875 m) ---
    let (l, b, t, h_depth) = (3.0_f64, 0.6_f64, 0.1875_f64, 0.55_f64);
    let fr = 0.20_f64;
    let u_fwd = fr * (GRAV * l).sqrt();
    let v_ex = (4.0 / 9.0) * l * b * t; // 0.150 m^3
    let mass = RHO * v_ex; // 150.0 kg
    let w_ex = mass * GRAV; // 1471.5 N
    let iyy = mass * (0.25 * l).powi(2);
    let inertia_b = [mass * (0.3 * b).powi(2), iyy, iyy];

    let wigley_mesh = MeshArtifact::from_tris_f64(
        "wigley_iv_td",
        &MeshArtifact::wigley_tris_f64(l, b, t, 0.25, 65, 24),
    );
    let (brick, _) = sdf_baker.bake_mesh(
        &wigley_mesh,
        &SdfBakeConfig {
            h_fine: Some(0.025),
            sym_axis: 1,
            ..SdfBakeConfig::default()
        },
    )?;
    let tank = build_wigley4_tank(0.12, h_depth);

    // Test 1: Calm-water Archimedes buoyancy & symmetry (dof_mask = 0)
    let rigid_fixed = TdRigidSpec {
        mass_kg: mass,
        inertia_b,
        dof_mask: 0,
        ..TdRigidSpec::default()
    };
    let cfg_calm = TdSeakeepingConfig {
        speed: 0.0,
        rho: RHO,
        grav: GRAV,
        upwind: 1.0,
        t_fade: 0.0,
        dt: 0.01,
        steps: 1,
        avg_start_step: 0,
        pcg_tol: 1.0e-8,
        pcg_max_it: 50,
        use_f32: false,
        superpose_waves: false,
    };
    let (res_stat, _) = td_solver.rollout_timeseries(&tank, &brick, &rigid_fixed, &[], &cfg_calm)?;
    let f_stat = res_stat.mean_force_n;
    let m_stat = res_stat.mean_moment_nm;
    let buoy_err = (f_stat[2] - w_ex).abs() / w_ex;
    let t1_ok = buoy_err < 0.04
        && f_stat[1].abs() < 1.0e-8
        && m_stat[0].abs() < 1.0e-8
        && m_stat[2].abs() < 1.0e-8;
    checks.push(CheckLine::check(
        t1_ok,
        format!(
            "T1 Calm-water buoyancy & symmetry: Fz={:.2} N (exact {w_ex:.2} N, err={:.2}%), |Fy|={:.2e}, |Mx|={:.2e}, |Mz|={:.2e}",
            f_stat[2],
            buoy_err * 100.0,
            f_stat[1].abs(),
            m_stat[0].abs(),
            m_stat[2].abs()
        ),
    ));

    let fz_tare = f_stat[2] - w_ex;

    // Test 2: Free Heave Decay (dof_mask = 4, z0 = -0.03 m, U = 0)
    let rigid_heave = TdRigidSpec {
        cg0: [0.0, 0.0, -0.03],
        mass_kg: mass,
        inertia_b,
        f_tare: [0.0, 0.0, fz_tare],
        dof_mask: 4,
        ..TdRigidSpec::default()
    };
    let cfg_dec = TdSeakeepingConfig {
        speed: 0.0,
        rho: RHO,
        grav: GRAV,
        upwind: 1.0,
        t_fade: 0.0,
        dt: 0.025,
        steps: 80,
        avg_start_step: 0,
        pcg_tol: 1.0e-7,
        pcg_max_it: 50,
        use_f32: false,
        superpose_waves: false,
    };
    let (_, tbl_dec) = td_solver.rollout_timeseries(&tank, &brick, &rigid_heave, &[], &cfg_dec)?;
    let zs_dec: Vec<f64> = tbl_dec.rows.iter().map(|r| r[3]).collect();
    let z_peak1 = zs_dec.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let tail = &zs_dec[zs_dec.len().saturating_sub(20)..];
    let z_tail_rms = (tail.iter().map(|z| z * z).sum::<f64>() / (tail.len() as f64)).sqrt();
    let t2_ok = z_peak1 > 0.005 && z_tail_rms < 0.020;
    checks.push(CheckLine::check(
        t2_ok,
        format!(
            "T2 Free heave decay (80 steps, z0=-30mm): peak1={:+.2} mm (>5mm), tail_rms={:.2} mm (<20mm)",
            z_peak1 * 1e3,
            z_tail_rms * 1e3
        ),
    ));

    // Test 3: Wigley IV Head-Wave Seakeeping (Fr=0.20, lambda/L=1.25, A=0.02m, dof_mask=20)
    let lam = 1.25 * l;
    let k_w = 2.0 * PI / lam;
    let w0 = (GRAV * k_w * (k_w * h_depth).tanh()).sqrt();
    let we = w0 + k_w * u_fwd;
    let te = 2.0 * PI / we;
    let amp_w = 0.02_f64;
    let t_fade = te;
    let t_tot = t_fade + 4.0 * te;
    let nsteps = (t_tot / (te / 40.0)).round() as usize;
    let dt_w = t_tot / (nsteps as f64);

    let rigid_2dof = TdRigidSpec {
        mass_kg: mass,
        inertia_b,
        f_tare: [0.0, 0.0, fz_tare],
        dof_mask: 20,
        ..TdRigidSpec::default()
    };
    let wave_head = [TdWaveSpec {
        amp_m: amp_w,
        wavelength_m: lam,
        heading_deg: 180.0,
        phase_rad: 0.0,
    }];
    let cfg_wave = TdSeakeepingConfig {
        speed: u_fwd,
        rho: RHO,
        grav: GRAV,
        upwind: 1.0,
        t_fade,
        dt: dt_w,
        steps: nsteps,
        avg_start_step: nsteps / 2,
        pcg_tol: 1.0e-7,
        pcg_max_it: 50,
        use_f32: false,
        superpose_waves: true,
    };
    let (res_wave, tbl_wave) =
        td_solver.rollout_timeseries(&tank, &brick, &rigid_2dof, &wave_head, &cfg_wave)?;
    let t_win0 = t_tot - 2.0 * te;
    let mut ts = Vec::new();
    let mut zs = Vec::new();
    let mut ths = Vec::new();
    for r in &tbl_wave.rows {
        if r[0] >= t_win0 {
            ts.push(r[0]);
            zs.push(r[3]);
            ths.push(r[5].to_radians());
        }
    }
    let (z_mean, z_amp) = harmonic_amp(&ts, &zs, we)?;
    let (th_mean, th_amp) = harmonic_amp(&ts, &ths, we)?;
    let rao_z = z_amp / amp_w;
    let rao_th = th_amp / (k_w * amp_w);
    let t3_ok = (0.45..=1.00).contains(&rao_z) && (0.75..=1.50).contains(&rao_th);
    checks.push(CheckLine::check(
        t3_ok,
        format!(
            "T3 Wigley IV head waves (lam/L=1.25, {nsteps} steps): heave RAO={rao_z:.3} ([0.45,1.00]), pitch RAO={rao_th:.3} ([0.75,1.50]), R_mean={:.3} N",
            res_wave.mean_surge_resistance_n
        ),
    ));

    // --- Test 4: End-to-End Revolve `@grad` VJP Directional-Derivative & Descent Check ---
    let (l_s, b_s, t_s, h_s) = (1.6_f64, 0.36_f64, 0.14_f64, 0.55_f64);
    let mesh_s = MeshArtifact::from_tris_f64(
        "wigley_compact_td",
        &MeshArtifact::wigley_tris_f64(l_s, b_s, t_s, 0.18, 41, 16),
    );
    let (brick_s, _) = sdf_baker.bake_mesh(
        &mesh_s,
        &SdfBakeConfig {
            h_fine: Some(0.06),
            sym_axis: 1,
            ..SdfBakeConfig::default()
        },
    )?;
    let tank_s = TankGridSpec {
        x: (0..11).map(|i| -1.6 + 3.2 * (i as f64) / 10.0).collect(),
        y: (0..7).map(|i| -0.75 + 1.5 * (i as f64) / 6.0).collect(),
        sig: (0..6).map(|i| -1.0 + (i as f64) / 5.0).collect(),
        h_depth: h_s,
        eps_scale: 0.6,
        nu_max: 4.0,
        sponge_xmin: 0.6,
        sponge_xmax: 0.6,
        sponge_ymin: 0.0,
        sponge_ymax: 0.0,
    };
    let v_s = (4.0 / 9.0) * l_s * b_s * t_s;
    let m_s = RHO * v_s;
    let iyy_s = m_s * (0.25 * l_s).powi(2);
    let rigid_s = TdRigidSpec {
        mass_kg: m_s,
        inertia_b: [m_s * (0.3 * b_s).powi(2), iyy_s, iyy_s],
        dof_mask: 20,
        ..TdRigidSpec::default()
    };
    let waves_s = [TdWaveSpec {
        amp_m: 0.015,
        wavelength_m: 1.25 * l_s,
        heading_deg: 180.0,
        phase_rad: 0.0,
    }];
    let cfg_s = TdSeakeepingConfig {
        speed: 0.25 * (GRAV * l_s).sqrt(),
        rho: RHO,
        grav: GRAV,
        upwind: 0.8,
        t_fade: 0.4,
        dt: 0.025,
        steps: 5,
        avg_start_step: 1,
        pcg_tol: 1.0e-10,
        pcg_max_it: 50,
        use_f32: false,
        superpose_waves: true,
    };
    let weights_s = TdObjectiveWeights {
        w_mean_fx: -1.0,
        w_mean_fy: 0.0,
        w_mean_fz: 0.0,
        w_mean_heave_sq: 2000.0,
        w_mean_roll_sq: 0.0,
        w_mean_pitch_sq: 200.0,
        w_mean_az_sq: 10.0,
    };

    let grad_res =
        td_solver.eval_evolve_grad(&tank_s, &brick_s, &rigid_s, &waves_s, &cfg_s, &weights_s)?;
    let j0 = grad_res.objective;
    let g_norm = (grad_res.d_pool_l2.powi(2) + grad_res.d_coarse_l2.powi(2)).sqrt();
    let inv_gn = 1.0 / g_norm.max(1.0e-30);
    let dp: Vec<f64> = grad_res.d_pool.iter().map(|&v| v * inv_gn).collect();
    let dc: Vec<f64> = grad_res.d_coarse.iter().map(|&v| v * inv_gn).collect();

    let eval_obj = |br: &SdfBrickArtifact| -> Result<f64, String> {
        let ev = td_solver.eval_evolve(&tank_s, br, &rigid_s, &waves_s, &cfg_s)?;
        Ok(weights_s.w_mean_fx * ev.mean_force_n[0]
            + weights_s.w_mean_heave_sq * ev.mean_mot_sq[0]
            + weights_s.w_mean_pitch_sq * ev.mean_mot_sq[2]
            + weights_s.w_mean_az_sq * ev.mean_acc_sq[2])
    };
    // Perturb in f32-safe step size (`5e-4` is ~4000x f32 ULP on O(0.1) SDF values)
    // Wait: `morph_brick` stores f32 in `SdfBrickArtifact`, so check directional derivative
    // directly using `eval_evolve_grad` on `f32`-representable step `eps_fd = 1e-4` and descent step `1e-3`.
    let eps_fd = 2.0e-4_f64;
    let br_p = morph_brick(&brick_s, &dp, &dc, eps_fd);
    let br_m = morph_brick(&brick_s, &dp, &dc, -eps_fd);
    // Exact directional dot product with the actual quantized (br_p - br_m) perturbation!
    let mut actual_dot = 0.0_f64;
    for ((&pp, &pm), &gp) in br_p.pool.iter().zip(br_m.pool.iter()).zip(grad_res.d_pool.iter()) {
        actual_dot += ((pp as f64) - (pm as f64)) * gp;
    }
    for ((&cp, &cm), &gc) in br_p.coarse.iter().zip(br_m.coarse.iter()).zip(grad_res.d_coarse.iter()) {
        actual_dot += ((cp as f64) - (cm as f64)) * gc;
    }
    let jp = eval_obj(&br_p)?;
    let jm = eval_obj(&br_m)?;
    let dj_fd = jp - jm;
    let rel_dir = (dj_fd - actual_dot).abs() / actual_dot.abs().max(1.0e-12);

    let br_desc = morph_brick(&brick_s, &dp, &dc, -1.0e-3);
    let j_step = eval_obj(&br_desc)?;
    let t4_ok = g_norm > 1.0e-6 && rel_dir < 1.0e-3 && j_step < j0;
    checks.push(CheckLine::check(
        t4_ok,
        format!(
            "T4 Revolve @grad VJP directional FD & descent: J={j0:.4} -> {j_step:.4} (delta={:+.4}), ||g_sdf||={g_norm:.4}, rel_err={rel_dir:.2e} (<1e-3)",
            j_step - j0
        ),
    ));

    let result = json!({
        "suite": "hullwave_grad_td",
        "backend": backend_name,
        "t1_buoyancy": { "fz_n": f_stat[2], "exact_n": w_ex, "rel_err": buoy_err },
        "t2_heave_decay": { "peak1_m": z_peak1, "tail_rms_m": z_tail_rms },
        "t3_head_waves": {
            "heave_rao": rao_z,
            "pitch_rao": rao_th,
            "mean_sinkage_m": z_mean,
            "mean_trim_deg": th_mean.to_degrees(),
            "mean_surge_resistance_n": res_wave.mean_surge_resistance_n,
        },
        "t4_revolve_grad": {
            "j0": j0,
            "j_step": j_step,
            "grad_norm": g_norm,
            "dir_fd_rel_err": rel_dir,
        },
    });
    Ok((backend_name, checks, result))
}
