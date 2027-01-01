//! Native Rust validation suite for differentiable 3D cut-cell potential-flow hull wave drag
//! and 2-DOF equilibrium (`lam_hullwave/hullwave_grad{,_2dof}.lay`, `hullwave_grad` suite
//! replacing `scripts/validate_hullwave_grad.py`).

use lam_artifacts::{MeshArtifact, VbsHullSpec};
use lam_hullwave::{
    HullPoseSpec, HullWaveOptConfig, HullwaveGradSolver, SteadyWaveConfig, TankGridSpec,
};
use lam_hydro::VbsHullSolver;
use lam_opt::{LbfgsConfig, verify_central_fd};
use lam_rt::Runtime;
use lam_sdf::{MeshSdfBaker, SdfBakeConfig};
use serde_json::{Value, json};

use crate::{CheckLine, ValidateOptions};

fn ftc_errors(xs: &[f64], rs: &[f64], gs: &[f64]) -> (f64, f64) {
    let mut trapz = 0.0;
    let mut max_seg = 0.0_f64;
    for i in 0..(xs.len() - 1) {
        let seg_int = 0.5 * (gs[i] + gs[i + 1]) * (xs[i + 1] - xs[i]);
        let seg_dr = rs[i + 1] - rs[i];
        trapz += seg_int;
        max_seg = max_seg.max((seg_int - seg_dr).abs());
    }
    let delta = rs[rs.len() - 1] - rs[0];
    ((delta - trapz).abs(), max_seg)
}

/// Outward-CCW watertight ellipsoid mesh `(x/a)^2 + (y/b)^2 + (z/c)^2 = 1` centered at the origin.
fn ellipsoid_mesh(a: f64, b: f64, c: f64, n_lat: usize, n_lon: usize) -> MeshArtifact {
    let pt = |i: usize, j: usize| -> [f64; 3] {
        let theta = std::f64::consts::PI * (i as f64) / (n_lat as f64);
        let phi = 2.0 * std::f64::consts::PI * ((j % n_lon) as f64) / (n_lon as f64);
        let st = theta.sin();
        [a * st * phi.cos(), b * st * phi.sin(), c * theta.cos()]
    };
    let mut tris = Vec::with_capacity(2 * n_lat * n_lon);
    for i in 0..n_lat {
        for j in 0..n_lon {
            let p00 = pt(i, j);
            let p10 = pt(i + 1, j);
            let p11 = pt(i + 1, j + 1);
            let p01 = pt(i, j + 1);
            if i > 0 {
                tris.push([p00[0], p00[1], p00[2], p10[0], p10[1], p10[2], p01[0], p01[1], p01[2]]);
            }
            if i + 1 < n_lat {
                tris.push([p10[0], p10[1], p10[2], p11[0], p11[1], p11[2], p01[0], p01[1], p01[2]]);
            }
        }
    }
    MeshArtifact::from_tris_f64("surface_piercing_spheroid", &tris)
}

pub fn run(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    let rt = Runtime::new(opts.backend).map_err(|e| e.to_string())?;
    let vbs_solver = VbsHullSolver::new(&rt)?;
    let sdf_baker = MeshSdfBaker::new(&rt)?;
    let hw_solver = HullwaveGradSolver::new(&rt)?;
    let backend_name = rt.backend().to_string();

    let mut checks = Vec::new();

    // Build a smooth surface-piercing Wigley SDFBrick (L=2.0m, B=0.4m, T=0.125m)
    let wigley_spec = VbsHullSpec::wigley(2.0, 0.40, 0.125, 0.10);
    let solved = vbs_solver.solve(&wigley_spec)?;
    let brick = vbs_solver.bake_direct_sdf(&solved, 0.08, 0.12)?;
    let tank = TankGridSpec::auto_for_brick(&brick, 10, 6, Some(2.0));

    // 5.1a Calm-water d'Alembert check (Laplace drag at eta = 0 on fore-aft symmetric Wigley == 0)
    let (lap, _, _) = hw_solver.eval_laplace_forces_and_grad(
        &tank,
        &brick,
        1.2,
        1000.0,
        9.81,
        HullPoseSpec::default(),
        1.0e-10,
        400,
        0.0,
        0.0,
    )?;
    let rx_rel = lap.drag_rx_n.abs() / lap.fz_n.abs().max(1.0);
    let dalembert_ok = rx_rel < 1.0e-4 && lap.fz_n > 200.0;
    let dalembert_msg = format!(
        "5.1a d'Alembert calm-water Wigley check: |Rx|/Fz={rx_rel:.2e} (<1e-4, |Rx|={:.3e} N), buoyancy Fz={:.2} N",
        lap.drag_rx_n.abs(),
        lap.fz_n
    );
    checks.push(CheckLine::check(dalembert_ok, dalembert_msg));

    // 5.1b Surface-piercing prolate spheroid stress check (mesh-baked SDF, calm symmetry + steady drag)
    let sp_mesh = ellipsoid_mesh(0.60, 0.24, 0.18, 16, 24);
    let (sp_brick, _) = sdf_baker.bake_mesh(
        &sp_mesh,
        &SdfBakeConfig {
            resolution: 36,
            sym_axis: 1,
            ..SdfBakeConfig::default()
        },
    )?;
    let sp_tank = TankGridSpec::auto_for_brick(&sp_brick, 8, 6, Some(1.2));
    let (sp_lap, _, _) = hw_solver.eval_laplace_forces_and_grad(
        &sp_tank,
        &sp_brick,
        1.0,
        1000.0,
        9.81,
        HullPoseSpec::default(),
        1.0e-10,
        400,
        0.0,
        0.0,
    )?;
    let sp_steady = hw_solver.eval_steady(
        &sp_tank,
        &sp_brick,
        &SteadyWaveConfig {
            speed: 1.05,
            free_2dof: false,
            beta_mix: 0.50,
            ..SteadyWaveConfig::default()
        },
    )?;
    let sp_rx_rel = sp_lap.drag_rx_n.abs() / sp_lap.fz_n.abs().max(1.0);
    let sp_ok = sp_rx_rel < 1.0e-3
        && sp_lap.fz_n > 300.0
        && sp_steady.wave_drag_n.is_finite()
        && sp_steady.wave_drag_n > 0.0;
    let sp_msg = format!(
        "5.1b Surface-piercing spheroid stress check: |Rx|/Fz={sp_rx_rel:.2e} (<1e-3), Fz={:.1} N, Rw={:.3} N",
        sp_lap.fz_n, sp_steady.wave_drag_n
    );
    checks.push(CheckLine::check(sp_ok, sp_msg));

    // 5.2 0-DOF steady nonlinear wave drag + @grad VJP vs central FD wrt pose.cg.z (Fn = 0.43 hump)
    let cfg_0dof = SteadyWaveConfig {
        speed: 1.90,
        free_2dof: false,
        ..SteadyWaveConfig::default()
    };
    let g0 = hw_solver.eval_steady_vjp(&tank, &brick, &cfg_0dof)?;
    let fd_0dof = verify_central_fd(&[0.0], &[g0.d_cg[2]], 1.0e-5, |x| -> Result<f64, String> {
        let mut c = cfg_0dof.clone();
        c.pose.cg[2] = x[0];
        Ok(hw_solver.eval_steady(&tank, &brick, &c)?.wave_drag_n)
    })?;
    let ok_0dof = g0.primal.wave_drag_n > 0.0 && fd_0dof.max_rel_err < 5.0e-3;
    let msg_0dof = format!(
        "5.2 0-DOF steady wave drag & @grad dRw/dz FD check: Rw={:.3} N, rel_err={:.2e}",
        g0.primal.wave_drag_n, fd_0dof.max_rel_err
    );
    checks.push(CheckLine::check(ok_0dof, msg_0dof));

    // 5.3 Coupled 2-DOF free sinkage + trim steady equilibrium + @grad VJP vs central FD wrt mass
    let cfg_2dof = SteadyWaveConfig {
        speed: 1.90,
        free_2dof: true,
        mass_kg: Some(lap.fz_n / 9.81),
        ..SteadyWaveConfig::default()
    };
    let g2 = hw_solver.eval_steady_vjp(&tank, &brick, &cfg_2dof)?;
    let m0 = g2.primal.mass_kg;
    let d_mass = g2.d_mass.unwrap_or(0.0);
    let fd_2dof = verify_central_fd(&[m0], &[d_mass], 1.0e-3, |x| -> Result<f64, String> {
        let mut c = cfg_2dof.clone();
        c.mass_kg = Some(x[0]);
        Ok(hw_solver.eval_steady(&tank, &brick, &c)?.wave_drag_n)
    })?;
    let ok_2dof = g2.primal.wave_drag_n > 0.0
        && g2.primal.sinkage_m.is_finite()
        && g2.primal.trim_deg.is_finite()
        && fd_2dof.max_rel_err < 5.0e-3;
    let msg_2dof = format!(
        "5.3 2-DOF free sinkage+trim & @grad dRw/dMass FD check: Rw={:.3} N, z={:.2} mm, trim={:.3} deg, rel_err={:.2e}",
        g2.primal.wave_drag_n,
        g2.primal.sinkage_m * 1000.0,
        g2.primal.trim_deg,
        fd_2dof.max_rel_err
    );
    checks.push(CheckLine::check(ok_2dof, msg_2dof));

    // 5.4 End-to-end 3-mode @grad L-BFGS-B SDFBrick shape optimization + FD check
    let opt_cfg = HullWaveOptConfig {
        steady: cfg_2dof.clone(),
        max_morph_m: 0.008,
        reg_weight: 100.0,
        check_fd: true,
        bulb: false,
        transom_cfg: None,
        visc_cfg: None,
        lbfgs: LbfgsConfig {
            max_iters: 6,
            ..LbfgsConfig::default()
        },
        ..HullWaveOptConfig::default()
    };
    let (_opt_brick, opt_rpt) = hw_solver.optimize_hull_shape(&tank, &brick, &opt_cfg)?;
    let fd_mode_err = opt_rpt
        .fd_check
        .as_ref()
        .map(|f| f.max_rel_err)
        .unwrap_or(f64::INFINITY);
    let ok_opt = fd_mode_err.is_finite()
        && fd_mode_err < 5.0e-3
        && opt_rpt.lbfgs.iterations >= 1
        && opt_rpt.optimized_wave_drag_n > 0.0
        && opt_rpt.optimized_wave_drag_n < opt_rpt.initial_wave_drag_n - 1.0e-3;
    let msg_opt = format!(
        "5.4 2-DOF @grad SDF shape optimization: Rw {:.3} -> {:.3} N ({:+.2}%), mode FD rel_err={fd_mode_err:.2e}",
        opt_rpt.initial_wave_drag_n, opt_rpt.optimized_wave_drag_n, opt_rpt.wave_drag_reduction_pct
    );
    checks.push(CheckLine::check(ok_opt, msg_opt));

    // 5.5 Waterline cell-flip continuity & Fundamental-Theorem-of-Calculus cg.x / cg.y sweep
    let cfg_ftc = SteadyWaveConfig {
        speed: 1.50,
        free_2dof: false,
        pcg_tol: 1.0e-10,
        conv_tol: 1.0e-9,
        ..SteadyWaveConfig::default()
    };
    let mut cfg_micro_lo = cfg_ftc.clone();
    cfg_micro_lo.pose.cg[0] = 0.02214619;
    let g_micro_lo = hw_solver.eval_steady_vjp(&tank, &brick, &cfg_micro_lo)?;
    let mut cfg_micro_hi = cfg_ftc.clone();
    cfg_micro_hi.pose.cg[0] = 0.02214624;
    let r_micro_hi = hw_solver.eval_steady(&tank, &brick, &cfg_micro_hi)?.wave_drag_n;
    let dr_micro = r_micro_hi - g_micro_lo.primal.wave_drag_n;
    let pred_micro = g_micro_lo.d_cg[0] * (0.02214624 - 0.02214619);

    let xs_sweep: Vec<f64> = (0..9).map(|i| 0.0025 * (i as f64)).collect();
    let mut rx_vals = Vec::with_capacity(xs_sweep.len());
    let mut gx_vals = Vec::with_capacity(xs_sweep.len());
    for &xc in &xs_sweep {
        let mut c = cfg_ftc.clone();
        c.pose.cg[0] = xc;
        let g = hw_solver.eval_steady_vjp(&tank, &brick, &c)?;
        rx_vals.push(g.primal.wave_drag_n);
        gx_vals.push(g.d_cg[0]);
    }
    let (ftc_x_err, max_seg_x) = ftc_errors(&xs_sweep, &rx_vals, &gx_vals);

    let ys_sweep: Vec<f64> = (0..9).map(|i| 0.0020 * (i as f64)).collect();
    let mut ry_vals = Vec::with_capacity(ys_sweep.len());
    let mut gy_vals = Vec::with_capacity(ys_sweep.len());
    for &yc in &ys_sweep {
        let mut c = cfg_ftc.clone();
        c.pose.cg[1] = yc;
        let g = hw_solver.eval_steady_vjp(&tank, &brick, &c)?;
        ry_vals.push(g.primal.wave_drag_n);
        gy_vals.push(g.d_cg[1]);
    }
    let (ftc_y_err, max_seg_y) = ftc_errors(&ys_sweep, &ry_vals, &gy_vals);
    let sweep_finite_pos = rx_vals.iter().chain(ry_vals.iter()).all(|&v| v.is_finite() && v > 0.0);
    let ok_ftc = sweep_finite_pos
        && dr_micro.abs() < 1.0e-4
        && (dr_micro - pred_micro).abs() < 1.0e-5
        && ftc_x_err.is_finite()
        && ftc_x_err < 5.0e-3
        && max_seg_x < 5.0e-3
        && ftc_y_err.is_finite()
        && ftc_y_err < 5.0e-3
        && max_seg_y < 5.0e-3;
    let msg_ftc = format!(
        "5.5 Waterline cell-flip continuity & FTC sweep: micro_dR={dr_micro:+.2e} N (err={:.2e}), FTC_x={ftc_x_err:.2e} N (seg={max_seg_x:.2e}), FTC_y={ftc_y_err:.2e} N (seg={max_seg_y:.2e}) (<5e-3)",
        (dr_micro - pred_micro).abs()
    );
    checks.push(CheckLine::check(ok_ftc, msg_ftc));

    // 5.6 2-DOF wet-to-dry transom + ITTC-78 viscous drag & catamaran demihull_offset @grad VJP vs FD
    // Use the blunt-stern surface-piercing prolate spheroid (`sp_brick`, sym_axis == 1) so the aft
    // transom mask (`-n_x > 0.60`) has non-trivial submerged transom area and dJ/d(cBase) > 1e-3.
    let tr_tank = TankGridSpec {
        x: vec![-1.35, -0.80, -0.22, 0.0, 0.22, 0.75, 1.25],
        y: vec![-0.85, -0.35, -0.08, 0.08, 0.35, 0.85],
        sig: vec![-1.0, -0.68, -0.42, -0.22, -0.09, 0.0],
        h_depth: 0.80,
        eps_scale: 0.35,
        nu_max: 4.0,
        sponge_xmin: 0.55,
        sponge_xmax: 0.45,
        sponge_ymin: 0.0,
        sponge_ymax: 0.0,
    };
    let tr_pose = HullPoseSpec {
        cg: [0.017, 0.0, -0.013],
        ..HullPoseSpec::default()
    };
    let fz_tr0 = hw_solver.calm_water_buoyancy(&tr_tank, &sp_brick, 1000.0, 9.81, tr_pose)?;
    let awp_tr = std::f64::consts::PI * 0.60 * 0.24;
    let il_tr = 0.25 * std::f64::consts::PI * 0.60_f64.powi(3) * 0.24;
    let cfg_tr = SteadyWaveConfig {
        speed: 0.65,
        free_2dof: true,
        mass_kg: Some(1.02 * fz_tr0 / 9.81),
        a_wp: Some(awp_tr),
        i_l: Some(il_tr),
        beta_mix: 0.50,
        pcg_tol: 1.0e-12,
        pcg_max_it: 400,
        conv_tol: 1.0e-11,
        conv_max_it: 150,
        pose: tr_pose,
        ..SteadyWaveConfig::default()
    };
    let tr_cfg = [-0.20, 0.22, 0.14];
    let vs_cfg = [1.15, 1.20, 1.004];
    let r_inv = hw_solver.eval_steady_2dof_transom(
        &tr_tank,
        &sp_brick,
        &cfg_tr,
        [tr_cfg[0], tr_cfg[1], 0.0],
        [0.0, vs_cfg[1], vs_cfg[2]],
    )?;
    let g_tr = hw_solver.eval_steady_2dof_transom_vjp(&tr_tank, &sp_brick, &cfg_tr, tr_cfg, vs_cfg)?;
    let visc_monotone = g_tr.total_drag_n > r_inv + 0.05;

    let eps_tr = 1.0e-6;
    let fd_cbase = verify_central_fd(&[tr_cfg[2]], &[g_tr.d_transom_cfg[2]], eps_tr, |x| {
        hw_solver.eval_steady_2dof_transom(
            &tr_tank,
            &sp_brick,
            &cfg_tr,
            [tr_cfg[0], tr_cfg[1], x[0]],
            vs_cfg,
        )
    })?;
    let fd_kform = verify_central_fd(&[vs_cfg[0]], &[g_tr.d_visc_cfg[0]], eps_tr, |x| {
        hw_solver.eval_steady_2dof_transom(
            &tr_tank,
            &sp_brick,
            &cfg_tr,
            tr_cfg,
            [x[0], vs_cfg[1], vs_cfg[2]],
        )
    })?;
    let fd_tr_cgx = verify_central_fd(&[cfg_tr.pose.cg[0]], &[g_tr.d_cg[0]], eps_tr, |x| {
        let mut c = cfg_tr.clone();
        c.pose.cg[0] = x[0];
        hw_solver.eval_steady_2dof_transom(&tr_tank, &sp_brick, &c, tr_cfg, vs_cfg)
    })?;

    // Catamaran tunnel-spacing sensitivity dJ/d(pose.demihullOffset)
    let cat_tank = TankGridSpec {
        x: tr_tank.x.clone(),
        y: vec![-1.05, -0.64, -0.32, -0.11, 0.11, 0.32, 0.64, 1.05],
        sig: tr_tank.sig.clone(),
        h_depth: tr_tank.h_depth,
        eps_scale: tr_tank.eps_scale,
        nu_max: tr_tank.nu_max,
        sponge_xmin: tr_tank.sponge_xmin,
        sponge_xmax: tr_tank.sponge_xmax,
        sponge_ymin: 0.0,
        sponge_ymax: 0.0,
    };
    let mut cat_pose = tr_pose;
    cat_pose.demihull_offset = 0.42;
    let fz_cat0 = hw_solver.calm_water_buoyancy(&cat_tank, &sp_brick, 1000.0, 9.81, cat_pose)?;
    let cfg_cat = SteadyWaveConfig {
        mass_kg: Some(1.02 * fz_cat0 / 9.81),
        a_wp: Some(2.0 * awp_tr),
        i_l: Some(2.0 * il_tr),
        pose: cat_pose,
        ..cfg_tr.clone()
    };
    let vs_cat = [1.35, 2.0 * 1.20, 1.004];
    let g_cat =
        hw_solver.eval_steady_2dof_transom_vjp(&cat_tank, &sp_brick, &cfg_cat, tr_cfg, vs_cat)?;
    let fd_demi = verify_central_fd(
        &[cat_pose.demihull_offset],
        &[g_cat.d_demihull_offset],
        eps_tr,
        |x| {
            let mut c = cfg_cat.clone();
            c.pose.demihull_offset = x[0];
            hw_solver.eval_steady_2dof_transom(&cat_tank, &sp_brick, &c, tr_cfg, vs_cat)
        },
    )?;

    let tr_max_rel = fd_cbase
        .max_rel_err
        .max(fd_kform.max_rel_err)
        .max(fd_tr_cgx.max_rel_err)
        .max(fd_demi.max_rel_err);
    let tr_nontrivial = g_tr.d_transom_cfg[2].abs() > 1.0e-3
        && g_tr.d_visc_cfg[0].abs() > 1.0e-3
        && g_tr.d_cg[0].abs() > 1.0e-3
        && g_cat.d_demihull_offset.abs() > 1.0e-3;
    let ok_tr = visc_monotone
        && tr_nontrivial
        && g_tr.total_drag_n.is_finite()
        && g_cat.total_drag_n.is_finite()
        && tr_max_rel.is_finite()
        && tr_max_rel < 1.0e-4;
    let msg_tr = format!(
        "5.6 2-DOF transom + ITTC-78 viscous & cat demihull @grad FD: R_inv={r_inv:.3} -> R_tot={:.3} N, max_rel_err={tr_max_rel:.2e} (<1e-4; cBase={:.1e} [g={:+.2e}], 1+k={:.1e}, cg.x={:.1e}, demi={:.1e})",
        g_tr.total_drag_n,
        fd_cbase.max_rel_err,
        g_tr.d_transom_cfg[2],
        fd_kform.max_rel_err,
        fd_tr_cgx.max_rel_err,
        fd_demi.max_rel_err,
    );
    checks.push(CheckLine::check(ok_tr, msg_tr));

    let result = json!({
        "suite": "hullwave_grad",
        "backend": backend_name,
        "dalembert_rx_n": lap.drag_rx_n,
        "buoyancy_fz_n": lap.fz_n,
        "spheroid_stress": {
            "dalembert_rx_n": sp_lap.drag_rx_n,
            "buoyancy_fz_n": sp_lap.fz_n,
            "wave_drag_n": sp_steady.wave_drag_n,
        },
        "zero_dof": {
            "wave_drag_n": g0.primal.wave_drag_n,
            "fd_cg_z_rel_err": fd_0dof.max_rel_err,
        },
        "two_dof": {
            "wave_drag_n": g2.primal.wave_drag_n,
            "sinkage_m": g2.primal.sinkage_m,
            "trim_deg": g2.primal.trim_deg,
            "fd_mass_rel_err": fd_2dof.max_rel_err,
        },
        "shape_opt": opt_rpt,
        "cell_flip_ftc": {
            "micro_dr_n": dr_micro,
            "micro_pred_n": pred_micro,
            "ftc_x_rel_err": ftc_x_err,
            "ftc_y_rel_err": ftc_y_err,
        },
        "transom_2dof": {
            "r_inv_n": r_inv,
            "r_tot_n": g_tr.total_drag_n,
            "r_cat_n": g_cat.total_drag_n,
            "fd_cbase_rel_err": fd_cbase.max_rel_err,
            "fd_kform_rel_err": fd_kform.max_rel_err,
            "fd_cgx_rel_err": fd_tr_cgx.max_rel_err,
            "fd_demihull_rel_err": fd_demi.max_rel_err,
        },
    });
    Ok((backend_name, checks, result))
}
