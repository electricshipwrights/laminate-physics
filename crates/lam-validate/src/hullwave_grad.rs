//! Native Rust validation suite for differentiable 3D cut-cell potential-flow hull wave drag
//! and 2-DOF equilibrium (`lam_hullwave/hullwave_grad{,_2dof}.lay`, `hullwave_grad` suite
//! replacing `scripts/validate_hullwave_grad.py`).

use lam_artifacts::VbsHullSpec;
use lam_hullwave::{
    HullWaveOptConfig, HullwaveGradSolver, SteadyWaveConfig, TankGridSpec,
};
use lam_hydro::VbsHullSolver;
use lam_opt::{LbfgsConfig, verify_central_fd};
use lam_rt::Runtime;
use serde_json::{Value, json};

use crate::{CheckLine, ValidateOptions};

pub fn run(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    let rt = Runtime::new(opts.backend).map_err(|e| e.to_string())?;
    let vbs_solver = VbsHullSolver::new(&rt)?;
    let hw_solver = HullwaveGradSolver::new(&rt)?;
    let backend_name = rt.backend().to_string();

    let mut checks = Vec::new();

    // Build a smooth surface-piercing Wigley SDFBrick (L=2.0m, B=0.4m, T=0.125m)
    let wigley_spec = VbsHullSpec::wigley(2.0, 0.40, 0.125, 0.10);
    let solved = vbs_solver.solve(&wigley_spec)?;
    let brick = vbs_solver.bake_direct_sdf(&solved, 0.08, 0.12)?;
    let tank = TankGridSpec::auto_for_brick(&brick, 10, 6, Some(2.0));

    // 1. Calm-water d'Alembert check (Laplace drag at eta = 0 on fore-aft symmetric Wigley == 0)
    let (lap, _, _) = hw_solver.eval_laplace_forces_and_grad(
        &tank,
        &brick,
        1.2,
        1000.0,
        9.81,
        lam_hullwave::HullPoseSpec::default(),
        1.0e-10,
        400,
        0.0,
        0.0,
    )?;
    let rx_rel = lap.drag_rx_n.abs() / lap.fz_n.abs().max(1.0);
    let dalembert_ok = rx_rel < 1.0e-4 && lap.fz_n > 200.0;
    let dalembert_msg = format!(
        "5.1 d'Alembert calm-water Wigley check: |Rx|/Fz={rx_rel:.2e} (<1e-4, |Rx|={:.3e} N), buoyancy Fz={:.2} N",
        lap.drag_rx_n.abs(),
        lap.fz_n
    );
    checks.push(if dalembert_ok {
        CheckLine::pass(dalembert_msg)
    } else {
        CheckLine::fail(dalembert_msg)
    });

    // 2. 0-DOF steady nonlinear wave drag + @grad VJP vs central FD wrt pose.cg.z (Fn = 0.43 hump)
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
    checks.push(if ok_0dof {
        CheckLine::pass(msg_0dof)
    } else {
        CheckLine::fail(msg_0dof)
    });

    // 3. Coupled 2-DOF free sinkage + trim steady equilibrium + @grad VJP vs central FD wrt mass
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
    checks.push(if ok_2dof {
        CheckLine::pass(msg_2dof)
    } else {
        CheckLine::fail(msg_2dof)
    });

    // 4. End-to-end 3-mode @grad L-BFGS-B SDFBrick shape optimization + FD check
    let opt_cfg = HullWaveOptConfig {
        steady: cfg_2dof.clone(),
        max_morph_m: 0.008,
        reg_weight: 100.0,
        check_fd: true,
        lbfgs: LbfgsConfig {
            max_iters: 6,
            ..LbfgsConfig::default()
        },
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
    checks.push(if ok_opt {
        CheckLine::pass(msg_opt)
    } else {
        CheckLine::fail(msg_opt)
    });

    let result = json!({
        "suite": "hullwave_grad",
        "backend": backend_name,
        "dalembert_rx_n": lap.drag_rx_n,
        "buoyancy_fz_n": lap.fz_n,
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
    });
    Ok((backend_name, checks, result))
}
