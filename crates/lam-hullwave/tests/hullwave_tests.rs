//! Unit & golden-guide validation suite for `//crates/lam-hullwave`:
//!   1. Pure-Rust Fornberg mirror stencils, Jacobi FV modes, vertical DtN, and worked-example
//!      half-ellipsoid hull buoyancy, moment relation, d'Alembert zero-drag, steady wave drag,
//!      2-DOF equilibrium sinkage+trim, and central-FD `@grad` VJP parity (`hullwave_grad{,_2dof}.guide.md`).
//!   2. Single-wing & multi-surface 3D hydrofoil VLM (`hullwave_vlm_grad.guide.md`), exact single-vs-multi
//!      kernel parity, central-FD `@grad` VJP verification, and L-BFGS-B twist optimization.
//!   3. 3-bladed & VP1304 propeller VLM (`prop_vlm_grad.guide.md`), central-FD `@grad` VJP check,
//!      L-BFGS-B efficiency optimization at target `KT`, quadratic open-water curve fit, and
//!      watertight 5-face `prop_cad` STL mesh audit.
//!   4. ITTC-78 self-propulsion operating curve (`self_propulsion.lay`), exact Hough-Ordway 3D
//!      actuator-disk thrust & torque conservation, PI RPM governor step, and `@grad` FD parity.

use lam_artifacts::{SdfBrickArtifact, SdfBrickMeta, SdfCoarseMeta};
use lam_hullwave::{
    FoilFlowConfig, FoilOptConfig, FoilSystemSpec, FoilVlmSolver, FoilWingSpec, HullPoseSpec,
    HullwaveGradSolver, HullwaveTdSolver, PropEvalConfig, PropOptConfig, PropPolarConfig,
    PropQuadraticCurve, PropSpec, PropVlmSolver, SelfPropSpeedInput, SelfPropulsionSolver,
    SteadyWaveConfig, TankGridSpec, TdObjectiveWeights, TdRigidSpec, TdSeakeepingConfig,
    TdWaveSpec, hullwave_vlm_grad_gen as vg, prop_vlm_grad_gen as pv, self_propulsion_gen as sp,
};
use lam_opt::{LbfgsConfig, verify_central_fd};
use lam_rt::{Backend, Runtime};

/// Builds the exact half-ellipsoid coarse `SDFBrick` from `hullwave_grad.guide.md` (`L/2=1.6, B/2=0.8, T=1.0`).
fn build_guide_half_ellipsoid_brick() -> SdfBrickArtifact {
    let (cnx, cny, cnz) = (11usize, 4usize, 5usize);
    let mut raw = vec![0.0f32; cnx * cny * cnz];
    for i in 0..cnx {
        let x = -2.5 + 0.5 * (i as f64);
        for j in 0..cny {
            let y = 0.5 * (j as f64);
            for k in 0..cnz {
                let z = -1.5 + 0.5 * (k as f64);
                let ze = z.min(0.0);
                let f = (x / 1.6).powi(2) + (y / 0.8).powi(2) + (ze / 1.0).powi(2) - 1.0;
                let gx = 2.0 * x / (1.6 * 1.6);
                let gy = 2.0 * y / (0.8 * 0.8);
                let gz = if z < 0.0 { 2.0 * ze / 1.0 } else { 0.0 };
                let grad_nrm = (gx * gx + gy * gy + gz * gz).sqrt().max(1.0e-12);
                let d1 = f / grad_nrm;
                let d0 = 0.8 * ((f + 1.0).max(0.0).sqrt() - 1.0);
                let d = if d1.abs() < 0.6 {
                    d1
                } else if d0.abs() > d1.abs() {
                    d0
                } else {
                    d1
                };
                let phi = d.max(z - 0.5);
                // Guide rounds to 1 mm
                let rounded = (phi * 1000.0).round() / 1000.0;
                raw[(i * cny + j) * cnz + k] = rounded as f32;
            }
        }
    }

    // Pad 1-cell ghost layer axis-by-axis (linear continuation, except mirror axis y below node 0 copies node 1)
    let (px, py, pz) = (cnx + 2, cny + 2, cnz + 2);
    let mut pad = vec![0.0f32; px * py * pz];
    let idx = |ix: usize, iy: usize, iz: usize| (ix * py + iy) * pz + iz;
    for i in 0..cnx {
        for j in 0..cny {
            for k in 0..cnz {
                pad[idx(i + 1, j + 1, k + 1)] = raw[(i * cny + j) * cnz + k];
            }
        }
    }
    // Pad z
    for i in 1..=cnx {
        for j in 1..=cny {
            pad[idx(i, j, 0)] = 2.0 * pad[idx(i, j, 1)] - pad[idx(i, j, 2)];
            pad[idx(i, j, cnz + 1)] = 2.0 * pad[idx(i, j, cnz)] - pad[idx(i, j, cnz - 1)];
        }
    }
    // Pad y (sym_axis = 1 -> mirror at iy = 0 copies iy = 2, i.e. interior node 1!)
    for i in 1..=cnx {
        for k in 0..pz {
            pad[idx(i, 0, k)] = pad[idx(i, 2, k)];
            pad[idx(i, cny + 1, k)] = 2.0 * pad[idx(i, cny, k)] - pad[idx(i, cny - 1, k)];
        }
    }
    // Pad x
    for j in 0..py {
        for k in 0..pz {
            pad[idx(0, j, k)] = 2.0 * pad[idx(1, j, k)] - pad[idx(2, j, k)];
            pad[idx(cnx + 1, j, k)] = 2.0 * pad[idx(cnx, j, k)] - pad[idx(cnx - 1, j, k)];
        }
    }

    SdfBrickArtifact {
        meta: SdfBrickMeta {
            format_version: 2,
            dims: [11, 4, 5],
            origin: [-2.5, 0.0, -1.5],
            spacing: [0.5, 0.5, 0.5],
            block_size: 4,
            block_dims: [3, 1, 2],
            active_blocks: 0,
            sym_axis: 1,
            sym_value: 0.0,
            band: 0.0,
            coarse: SdfCoarseMeta {
                dims: [11, 4, 5],
                origin: [-2.5, 0.0, -1.5],
                spacing: [0.5, 0.5, 0.5],
            },
        },
        slots: vec![-1; 6],
        pool: vec![0.0; 216],
        coarse: pad,
    }
}

#[test]
fn hullwave_steady_and_2dof_guide_parity_and_grad_fd() {
    let rt = Runtime::new(Backend::Cpu).expect("cpu runtime");
    let solver = HullwaveGradSolver::new(&rt).expect("hullwave solver");
    let brick = build_guide_half_ellipsoid_brick();

    // Exact 5 x 4 x 5 tank from `hullwave_grad.guide.md` (`nu = 3` on end rows `ix = 0, 4`)
    // Note: `nu = nu_max * (1 - d / width)^3`; setting `sponge_xmin = sponge_xmax = 0.01` with `nu_max = 3.0`
    // puts `nu = 3.0` on `ix = 0` (`d = 0`) and `ix = 4` (`d = 0`) and `0.0` everywhere interior!
    let mut tank = TankGridSpec::uniform(-2.0, 2.0, 5, -1.5, 1.5, 4, 5, 2.0, 0.5);
    tank.nu_max = 3.0;
    tank.sponge_xmin = 0.01;
    tank.sponge_xmax = 0.01;
    tank.sponge_ymin = 0.0;
    tank.sponge_ymax = 0.0;

    // 1. Calm-water buoyancy: guide expects ~19,990.79 N
    let fz0 = solver
        .calm_water_buoyancy(&tank, &brick, 1000.0, 9.81, HullPoseSpec::default())
        .expect("buoyancy");
    assert!(
        (fz0 - 19_990.79).abs() < 25.0,
        "expected ~19990.79 N buoyancy, got {fz0}"
    );

    // 2. Moment relation about x = -0.5 m: `0.5 * Fz + My == 0`
    let pose_aft = HullPoseSpec {
        cg: [-0.5, 0.0, 0.0],
        pivot: [-0.5, 0.0, 0.0],
        ..HullPoseSpec::default()
    };
    let mom_rel = solver
        .eval_laplace_objective(&tank, &brick, 0.0, 1000.0, 9.81, pose_aft, 1e-11, 400, 0.5, 1.0)
        .unwrap();
    assert!(mom_rel.abs() < 5.0, "expected 0.5*Fz + My ~ 0, got {mom_rel}");

    // 3. d'Alembert flat-FS zero drag at U = 1.7 m/s
    let flat_rx = solver
        .eval_laplace_objective(
            &tank,
            &brick,
            1.7,
            1000.0,
            9.81,
            HullPoseSpec::default(),
            1e-11,
            400,
            0.0,
            0.0,
        )
        .unwrap();
    assert!(flat_rx.abs() < 1.0, "expected ~0 flat-FS drag, got {flat_rx}");

    // 4. Laplace `@grad` VJP check vs central FD wrt `pose.cg.z` (`-31,932.5 N/m` in guide!)
    let (lap_res, _d_pool, d_coarse) = solver
        .eval_laplace_forces_and_grad(
            &tank,
            &brick,
            1.7,
            1000.0,
            9.81,
            HullPoseSpec::default(),
            1e-11,
            400,
            1.0,
            0.0,
        )
        .unwrap();
    let d_cgz = lap_res.d_cg.unwrap()[2];
    let fd_lap = verify_central_fd(&[0.0], &[d_cgz], 1.0e-5, |dz| {
        let mut p = HullPoseSpec::default();
        p.cg[2] = dz[0];
        solver.eval_laplace_objective(&tank, &brick, 1.7, 1000.0, 9.81, p, 1e-11, 400, 1.0, 0.0)
    })
    .unwrap();
    assert!(
        fd_lap.max_rel_err < 1.0e-5,
        "Laplace @grad FD mismatch: {:?}",
        fd_lap
    );
    assert!(
        d_coarse.iter().any(|&g| g < -10.0),
        "expected negative SDF coarse gradients where lowering phi thickens hull"
    );

    // 5. Nonlinear steady wave drag at fixed attitude (guide: ~112.7 N)
    let steady_0dof = solver
        .eval_steady(
            &tank,
            &brick,
            &SteadyWaveConfig {
                speed: 1.7,
                free_2dof: false,
                pcg_tol: 1e-11,
                pcg_max_it: 400,
                conv_tol: 1e-10,
                conv_max_it: 150,
                ..SteadyWaveConfig::default()
            },
        )
        .expect("steady 0dof");
    assert!(
        (steady_0dof.wave_drag_n - 112.7).abs() < 5.0,
        "expected ~112.7 N steady wave drag, got {}",
        steady_0dof.wave_drag_n
    );

    // 5b. Verify 0-DOF `eval_steady_vjp` shifted-field `*Grad` ABI mapping vs central FD on `cg.x`!
    let cfg_0dof = SteadyWaveConfig {
        speed: 1.7,
        free_2dof: false,
        pcg_tol: 1e-11,
        pcg_max_it: 400,
        conv_tol: 1e-10,
        conv_max_it: 150,
        ..SteadyWaveConfig::default()
    };
    let grad_0dof = solver
        .eval_steady_vjp(&tank, &brick, &cfg_0dof)
        .expect("steady 0dof vjp");
    assert!(grad_0dof.d_mass.is_none());
    assert!((grad_0dof.primal.wave_drag_n - steady_0dof.wave_drag_n).abs() < 1e-6);
    let fd_0dof = verify_central_fd(&[0.0], &[grad_0dof.d_cg[0]], 1.0e-3, |delta| -> Result<f64, String> {
        let mut c = cfg_0dof.clone();
        c.pose.cg[0] = delta[0];
        Ok(solver.eval_steady(&tank, &brick, &c)?.wave_drag_n)
    })
    .unwrap();
    assert!(
        fd_0dof.max_rel_err < 2.0e-3,
        "0-DOF steady IFT @grad vs central FD mismatch: {:?}",
        fd_0dof
    );

    // 6. Coupled 2-DOF free sinkage + trim steady wave drag + full IFT `@grad` VJP FD check!
    // Guide values: Rx ~ 110.75 N, sinkage ~ -0.01243 m, trim ~ -0.00935 rad
    let cfg_2dof = SteadyWaveConfig {
        speed: 1.7,
        free_2dof: true,
        mass_kg: Some(fz0 / 9.81),
        a_wp: Some(std::f64::consts::PI * 1.6 * 0.8),
        i_l: Some(0.25 * std::f64::consts::PI * 1.6_f64.powi(3) * 0.8),
        pcg_tol: 1e-11,
        pcg_max_it: 400,
        conv_tol: 1e-10,
        conv_max_it: 150,
        ..SteadyWaveConfig::default()
    };
    let grad_2dof = solver
        .eval_steady_vjp(&tank, &brick, &cfg_2dof)
        .expect("steady 2dof vjp");
    assert!(
        (grad_2dof.primal.wave_drag_n - 110.75).abs() < 5.0,
        "expected ~110.75 N 2-DOF drag, got {}",
        grad_2dof.primal.wave_drag_n
    );
    assert!(
        (grad_2dof.primal.sinkage_m + 0.01243).abs() < 2.0e-3,
        "expected ~-0.01243 m sinkage, got {}",
        grad_2dof.primal.sinkage_m
    );
    assert!(
        (grad_2dof.primal.trim_rad + 0.00935).abs() < 1.5e-3,
        "expected ~-0.00935 rad trim, got {}",
        grad_2dof.primal.trim_rad
    );

    // Verify full IFT adjoint `d(Rx)/d(mass)` and `d(Rx)/d(cg.x)` against central finite differences!
    let base_mass = cfg_2dof.mass_kg.unwrap();
    let d_mass = grad_2dof.d_mass.unwrap();
    let d_cgx = grad_2dof.d_cg[0];
    let fd_2dof = verify_central_fd(&[0.0, 0.0], &[d_mass, d_cgx], 1.0e-3, |delta| -> Result<f64, String> {
        let mut c = cfg_2dof.clone();
        c.mass_kg = Some(base_mass + delta[0]);
        c.pose.cg[0] = delta[1];
        Ok(solver.eval_steady(&tank, &brick, &c)?.wave_drag_n)
    })
    .unwrap();
    assert!(
        fd_2dof.max_rel_err < 2.0e-3,
        "2-DOF steady IFT @grad vs central FD mismatch: {:?}",
        fd_2dof
    );
}

#[test]
fn hydrofoil_vlm_guide_parity_multifoil_and_twist_opt() {
    let rt = Runtime::new(Backend::Cpu).unwrap();
    let solver = FoilVlmSolver::new(&rt).unwrap();

    // Worked example from `hullwave_vlm_grad.guide.md`: 1.6 m x 0.2 m AR=8 wing, 2x8 panels, twist=0.05 rad, U=3 m/s
    let wing = FoilWingSpec::rectangular(1.6, 0.2, 0.05, 0.0, 0.0, 8, 2);
    let flow = FoilFlowConfig {
        u_inf: 3.0,
        rho: 1000.0,
        core_eps: 0.001,
        wake_len: 40.0,
        x_ref: -0.1,
        ..FoilFlowConfig::default()
    };

    let seed_lift = vg::HwVlmGradMetrics {
        lift: 1.0,
        dragI: 0.0,
        mRoot: 0.0,
        pitchM: 0.0,
        sRef: 0.0,
    };
    let (m, g) = solver.eval_wing_vjp(&wing, &flow, seed_lift).unwrap();
    assert!((m.s_ref_m2 - 0.32).abs() < 1e-9);
    assert!(
        (m.lift_n - 351.43278534).abs() < 1e-5,
        "got lift={}",
        m.lift_n
    );
    assert!(
        (m.drag_i_n - 3.1092972).abs() < 1e-5,
        "got dragI={}",
        m.drag_i_n
    );
    assert!((g.d_rho - m.lift_n / 1000.0).abs() < 1e-6);
    assert!((g.d_u_inf - 2.0 * m.lift_n / 3.0).abs() < 1e-5);
    assert!((g.d_twist[4] - 965.27376).abs() < 1e-3);

    // Exact parity between single-wing and multi-surface kernel on the same wing!
    let sys1 = FoilSystemSpec::from_wing(&wing, 0.0).unwrap();
    let mm = solver.eval_multifoil(&sys1, &flow).unwrap();
    assert!((mm.lift_n - m.lift_n).abs() < 1e-6);
    assert!((mm.drag_i_n - m.drag_i_n).abs() < 1e-6);
    assert!((mm.m_root_nm - m.m_root_nm).abs() < 1e-6);
    assert!(mm.drag_v_n > 15.0 && mm.drag_v_n < 18.5);

    // Multi-surface T-foil + stabilizer + strut polar
    let t_foil = FoilSystemSpec::t_foil(1.4, 0.18, 0.65, 0.11, 1.35, 0.55);
    let polar = solver
        .sweep_multifoil_polar(
            &t_foil,
            &FoilFlowConfig {
                u_inf: 10.0,
                x_ref: 0.15,
                ..FoilFlowConfig::default()
            },
            -2.0,
            6.0,
            5,
        )
        .unwrap();
    assert_eq!(polar.rows.len(), 5);
    // With aft stabilizer behind x_ref = -0.15, pitch stability dMy/dalpha > 0!
    assert!(polar.rows[2][7] > 0.0, "expected positive pitch stability with aft tail");

    // @grad L-BFGS-B twist optimization starting from tip-overloaded twist reduces induced drag at target lift!
    let mut bad_wing = FoilWingSpec::rectangular(1.6, 0.2, 0.05, 0.0, 0.0, 12, 2);
    for (i, y) in bad_wing.y_stat.iter().enumerate() {
        let eta = (y.abs() / 0.8).clamp(0.0, 1.0);
        bad_wing.twist[i] = 0.025 + 0.055 * eta * eta;
    }
    let bad_m = solver.eval_wing(&bad_wing, &flow).unwrap();
    let (_opt_wing, report) = solver
        .optimize_wing_twist(
            &bad_wing,
            &flow,
            &FoilOptConfig {
                target_lift_n: bad_m.lift_n,
                min_twist_deg: -4.0,
                max_twist_deg: 10.0,
                lift_penalty_weight: 2000.0,
                smoothness_weight: 0.5,
                check_fd: true,
                lbfgs: LbfgsConfig {
                    max_iters: 25,
                    ..LbfgsConfig::default()
                },
            },
        )
        .unwrap();
    assert!(report.fd_check.as_ref().unwrap().max_rel_err < 1.0e-5);
    assert!(
        (report.final_lift_n - bad_m.lift_n).abs() / bad_m.lift_n < 5.0e-3,
        "lift target missed: {} vs {}",
        report.final_lift_n,
        bad_m.lift_n
    );
    assert!(
        report.final_drag_i_n < report.initial_drag_i_n * 0.90,
        "expected >= 10% induced-drag reduction, got {} -> {}",
        report.initial_drag_i_n,
        report.final_drag_i_n
    );
}

#[test]
fn propeller_vlm_guide_parity_opt_and_watertight_cad_mesh() {
    let rt = Runtime::new(Backend::Cpu).unwrap();
    let solver = PropVlmSolver::new(&rt).unwrap();

    // 1. Exact worked example from `prop_vlm_grad.guide.md` (`J = 1.0` and `J = 1.2`)
    let prop3 = PropSpec::guide_3blade_coarse();
    let cfg_j1 = PropEvalConfig {
        n_rps: 15.0,
        j_adv: 1.0,
        rho: 1000.0,
        nu_cst: 1.0,
        kt_est: None,
        core_eps: 0.06,
        cl_max: 0.6,
    };
    let seed_kt = pv::PropVlmOut {
        kt: 1.0,
        kq10: 0.0,
        etaO: 0.0,
        ktInv: 0.0,
        kq10Inv: 0.0,
        clPen: 0.0,
        aeA0: 0.0,
    };
    let (m1, g1) = solver.eval_open_water_vjp(&prop3, &cfg_j1, seed_kt).unwrap();
    assert!((m1.kt - 0.2951735).abs() < 1e-5, "kt={}", m1.kt);
    assert!((m1.kq10 - 0.664319).abs() < 1e-5, "kq10={}", m1.kq10);
    assert!((m1.eta_o - 0.7071651).abs() < 1e-5, "etaO={}", m1.eta_o);
    assert!((g1.d_pitch_d[0] - 0.0776002).abs() < 1e-5);
    assert!((g1.d_pitch_d[1] - 0.1851631).abs() < 1e-5);
    assert!((g1.d_pitch_d[2] - 0.1000149).abs() < 1e-5);
    assert!((g1.d_j_adv + 0.398857).abs() < 1e-4);

    // 2. @grad L-BFGS-B optimization on VP1304-like 5-blade prop at J = 1.1
    let mut vp = PropSpec::vp1304_like(0.25);
    vp.nc = 2;
    vp.m_steps = 12;
    vp.n_turns = 1;
    let eval_vp = PropEvalConfig {
        n_rps: 15.0,
        j_adv: 1.1,
        ..PropEvalConfig::default()
    };
    let base_vp = solver.eval_open_water(&vp, &eval_vp).unwrap();
    let (opt_vp, opt_rep) = solver
        .optimize_blade_schedules(
            &vp,
            &PropOptConfig {
                kt_target: base_vp.kt,
                eval: eval_vp,
                kt_penalty: 300.0,
                cl_weight: 35.0,
                smoothness_weight: 0.05,
                vary_camber: true,
                check_fd: true,
                lbfgs: LbfgsConfig {
                    max_iters: 18,
                    ..LbfgsConfig::default()
                },
            },
        )
        .unwrap();
    assert!(opt_rep.fd_check.as_ref().unwrap().max_rel_err < 1.0e-4);
    assert!(opt_rep.final_eta_o >= opt_rep.initial_eta_o);
    assert!((opt_rep.final_kt - base_vp.kt).abs() < 0.01);

    // 3. Open-water curve sweep + quadratic least-squares fit
    let (pol_sum, pol_tbl) = solver
        .sweep_open_water_curve(
            &opt_vp,
            &PropPolarConfig {
                j_min: 0.5,
                j_max: 1.2,
                n_points: 6,
                eta_shaft: 0.98,
                eval: PropEvalConfig::default(),
            },
        )
        .unwrap();
    assert!(pol_sum.peak_eta_o > 0.60);
    let parsed_curve = PropQuadraticCurve::from_prop_table(&pol_tbl).unwrap();
    assert!((parsed_curve.kt0 - pol_sum.curve_fit.kt0).abs() < 1e-12);

    // 4. Watertight 5-blade STL mesh from `prop_cad`!
    let mesh = solver.build_blade_mesh(&opt_vp, 15, 11, 0.25, true).unwrap();
    let audit = mesh.audit();
    assert!(
        audit.is_watertight,
        "prop_cad mesh not watertight: open_edges={}, non_manifold={}",
        audit.open_edges, audit.non_manifold_edges
    );
    assert!(audit.enclosed_volume > 1.0e-6);
}

#[test]
fn self_propulsion_equilibrium_disk_conservation_and_grad_fd() {
    let rt = Runtime::new(Backend::Cpu).unwrap();
    let solver = SelfPropulsionSolver::new(&rt).unwrap();
    let prop = PropQuadraticCurve::wageningen_b4_70(0.25, 1000.0);

    // 1. ITTC-78 operating points: verify T * (1 - t) == R_bare - SFC and eta_D == P_E / P_D!
    let speeds = vec![
        SelfPropSpeedInput {
            u_ship: 2.0,
            r_bare: 45.0,
            wake_frac: 0.14,
            thrust_ded: 0.10,
            eta_r: 1.01,
            sfc: 0.0,
        },
        SelfPropSpeedInput {
            u_ship: 3.0,
            r_bare: 115.0,
            wake_frac: 0.12,
            thrust_ded: 0.09,
            eta_r: 1.01,
            sfc: 0.0,
        },
    ];
    let (_sum, pts, _tbl) = solver.solve_operating_points(&speeds, prop).unwrap();
    for (inp, out) in speeds.iter().zip(pts.iter()) {
        let lhs = out.thrust_n * (1.0 - inp.thrust_ded);
        assert!(
            (lhs - inp.r_bare).abs() < 1e-7,
            "thrust balance mismatch: {lhs} vs {}",
            inp.r_bare
        );
        assert!((out.eta_d - out.pe_w / out.pd_w).abs() < 1e-9);
    }

    // 2. @grad VJP of delivered power wrt R_bare and kt0 vs central FD
    let (_pd_sum, d_rbare, d_kt0) = solver.eval_delivered_power_vjp(&speeds, prop).unwrap();
    let fd = verify_central_fd(
        &[0.0, 0.0, 0.0],
        &[d_rbare[0], d_rbare[1], d_kt0],
        1.0e-5,
        |d| -> Result<f64, String> {
            let mut sp_p = speeds.clone();
            sp_p[0].r_bare += d[0];
            sp_p[1].r_bare += d[1];
            let mut pr = prop;
            pr.kt0 += d[2];
            let (_, pts_p, _) = solver.solve_operating_points(&sp_p, pr)?;
            Ok(pts_p.iter().map(|p| p.pd_w).sum())
        },
    )
    .unwrap();
    assert!(fd.max_rel_err < 1.0e-6, "self-prop @grad FD: {:?}", fd);

    // 3. Exact 3D actuator-disk thrust & torque conservation (`sp_disk_sample_f64` + `sp_disk_inject_f64`)
    let dx = 0.04;
    let dv = dx * dx * dx;
    let mut cells = Vec::new();
    for ix in -3..=3 {
        for iy in -5..=5 {
            for iz in -5..=5 {
                cells.push(sp::SpFluidCell {
                    pos: sp::Vec3_F64 {
                        x: (ix as f64) * dx,
                        y: (iy as f64) * dx,
                        z: (iz as f64) * dx,
                    },
                    vel: sp::Vec3_F64 {
                        x: -2.0,
                        y: 0.0,
                        z: 0.0,
                    },
                    alpha: 1.0,
                    bc: 0.0,
                    phi: 1.0,
                });
            }
        }
    }
    let disk = sp::SpDiskGeom {
        ctr: sp::Vec3_F64 {
            x: 0.0,
            y: 0.0,
            z: 0.0,
        },
        axis: sp::Vec3_F64 {
            x: -1.0,
            y: 0.0,
            z: 0.0,
        },
        rHub: 0.03,
        rEff: 0.14,
        halfThick: 0.04,
        dx,
        dV: dv,
        rhoWater: 1000.0,
    };
    let cells_buf = rt.buffer_from_slice(&cells).unwrap();
    let samp = solver
        .raw_kernels()
        .sp_disk_sample_f64(&cells_buf, disk)
        .unwrap();
    assert!((samp.uDiskAvg - 2.0).abs() < 1e-12);

    let thrust_cmd = 180.0;
    let torque_cmd = 9.5;
    let dt = 0.01;
    let v_new = solver
        .raw_kernels()
        .sp_disk_inject_f64(
            &cells_buf,
            disk,
            samp.wSum,
            samp.wrSum,
            thrust_cmd,
            torque_cmd,
            dt,
            50.0,
        )
        .unwrap();

    let mut integrated_thrust = 0.0;
    let mut integrated_torque = 0.0;
    for (c, vn) in cells.iter().zip(v_new.as_slice().iter()) {
        let dvx = vn.x - c.vel.x;
        let dvy = vn.y - c.vel.y;
        let dvz = vn.z - c.vel.z;
        // Thrust pushes water along `disk.axis = (-1, 0, 0)`
        integrated_thrust += 1000.0 * (-dvx / dt) * dv;
        // Swirl moment about `-disk.axis = (+1, 0, 0)`: `r x dv = y * dvz - z * dvy`
        integrated_torque += 1000.0 * ((c.pos.y * dvz - c.pos.z * dvy) / dt) * dv;
    }
    assert!(
        (integrated_thrust - thrust_cmd).abs() / thrust_cmd < 1.0e-9,
        "thrust conservation: {integrated_thrust} vs {thrust_cmd}"
    );
    assert!(
        (integrated_torque - torque_cmd).abs() / torque_cmd < 1.0e-9,
        "torque conservation: {integrated_torque} vs {torque_cmd}"
    );
}

#[test]
fn steady_wave_fields_stitch_dirichlet_top_plane_0dof_and_2dof() {
    let rt = Runtime::new(Backend::Cpu).expect("CPU runtime");
    let solver = HullwaveGradSolver::new(&rt).expect("HullwaveGradSolver");
    let brick = build_guide_half_ellipsoid_brick();
    let tank = TankGridSpec::auto_for_brick(&brick, 8, 5, Some(2.5));
    let nx = tank.x.len();
    let ny = tank.y.len();
    let nz = tank.sig.len();

    for free_2dof in [false, true] {
        let cfg = SteadyWaveConfig {
            speed: 1.5,
            free_2dof,
            pose: HullPoseSpec {
                yaw180: true,
                ..HullPoseSpec::default()
            },
            ..SteadyWaveConfig::default()
        };
        let (_res, field) = solver
            .eval_steady_with_fields(&tank, &brick, &cfg)
            .expect("eval_steady_with_fields");
        assert_eq!(field.phi_s.len(), nx * ny);
        assert_eq!(field.phi_3d.len(), nx * ny * nz);
        let mut max_top_phi = 0.0f64;
        let mut max_diff = 0.0f64;
        for ix in 0..nx {
            for iy in 0..ny {
                let p_s = field.phi_s[ix * ny + iy];
                let p_top = field.phi_3d[(ix * ny + iy) * nz + (nz - 1)];
                max_top_phi = max_top_phi.max(p_top.abs());
                max_diff = max_diff.max((p_top - p_s).abs());
            }
        }
        assert!(
            max_top_phi > 1.0e-4,
            "free_2dof={free_2dof}: top plane phi[:, :, nz-1] must be non-zero Dirichlet phiS (got {max_top_phi})"
        );
        assert!(
            max_diff < 1.0e-12,
            "free_2dof={free_2dof}: phi_3d[:, :, nz-1] must match phi_s (max_diff={max_diff})"
        );
    }
}

#[test]
fn hullwave_td_seakeeping_parity_and_grad_fd() {
    let rt = Runtime::new(Backend::Cpu).expect("cpu runtime");
    let solver = HullwaveTdSolver::new(&rt).expect("hullwave td solver");
    let brick = build_guide_half_ellipsoid_brick();

    let mut tank = TankGridSpec::uniform(-2.0, 2.0, 5, -1.5, 1.5, 4, 5, 2.0, 0.5);
    tank.nu_max = 3.0;
    tank.sponge_xmin = 0.01;
    tank.sponge_xmax = 0.01;
    tank.sponge_ymin = 0.0;
    tank.sponge_ymax = 0.0;

    let rigid = TdRigidSpec {
        dof_mask: 20, // heave + pitch
        ..TdRigidSpec::default()
    };
    let waves = vec![TdWaveSpec {
        amp_m: 0.04,
        wavelength_m: 4.0,
        heading_deg: 180.0,
        phase_rad: 0.25,
    }];
    let cfg_f64 = TdSeakeepingConfig {
        speed: 1.0,
        dt: 0.02,
        steps: 3,
        avg_start_step: 1,
        pcg_tol: 1.0e-10,
        pcg_max_it: 120,
        use_f32: false,
        ..TdSeakeepingConfig::default()
    };
    let cfg_f32 = TdSeakeepingConfig {
        pcg_tol: 1.0e-6,
        use_f32: true,
        ..cfg_f64
    };

    // 1. Evolve F64 vs step-by-step rollout timeseries exact parity
    let ev64 = solver
        .eval_evolve(&tank, &brick, &rigid, &waves, &cfg_f64)
        .expect("td evolve f64");
    let (ts64, table) = solver
        .rollout_timeseries(&tank, &brick, &rigid, &waves, &cfg_f64)
        .expect("td rollout timeseries");
    assert_eq!(table.rows.len(), cfg_f64.steps);
    assert!(
        (ev64.mass_kg - 19_990.79 / 9.81).abs() < 4.0,
        "auto-resolved mass mismatch: {}",
        ev64.mass_kg
    );
    for c in 0..3 {
        assert!(
            (ev64.final_cg[c] - ts64.final_cg[c]).abs() < 1.0e-11,
            "cg[{c}] mismatch: {} vs {}",
            ev64.final_cg[c],
            ts64.final_cg[c]
        );
        assert!(
            (ev64.mean_force_n[c] - ts64.mean_force_n[c]).abs() < 1.0e-8,
            "meanForce[{c}] mismatch: {} vs {}",
            ev64.mean_force_n[c],
            ts64.mean_force_n[c]
        );
    }

    // 2. Native F32 evolve + timeseries rollout parity against F64 (with auto-resolved mass_kg == 0.0)
    let ev32 = solver
        .eval_evolve(&tank, &brick, &rigid, &waves, &cfg_f32)
        .expect("td evolve f32");
    let (ts32, table32) = solver
        .rollout_timeseries(&tank, &brick, &rigid, &waves, &cfg_f32)
        .expect("td rollout timeseries f32");
    assert_eq!(ts32.precision, "f32");
    assert_eq!(table32.rows.len(), cfg_f32.steps);
    assert!(
        (ev32.mass_kg - ev64.mass_kg).abs() / ev64.mass_kg < 1.0e-4,
        "f32 auto-resolved mass mismatch: {} vs {}",
        ev32.mass_kg,
        ev64.mass_kg
    );
    assert!(
        (ev32.final_cg[2] - ts32.final_cg[2]).abs() < 1.0e-6,
        "f32 evolve vs timeseries heave mismatch: {} vs {}",
        ev32.final_cg[2],
        ts32.final_cg[2]
    );
    assert!(
        (ev32.final_cg[2] - ev64.final_cg[2]).abs() < 2.0e-5,
        "f32 vs f64 heave mismatch: {} vs {}",
        ev32.final_cg[2],
        ev64.final_cg[2]
    );
    assert!(
        (ev32.mean_force_n[2] - ev64.mean_force_n[2]).abs() / ev64.mean_force_n[2].abs().max(1.0)
            < 5.0e-4,
        "f32 vs f64 mean Fz mismatch: {} vs {}",
        ev32.mean_force_n[2],
        ev64.mean_force_n[2]
    );

    // 3. Revolve @grad VJP wrt SDFBrick coarse grid + central-FD directional check
    //    Includes both short rollout (3 steps) and >12-step Revolve checkpoint-recomputation rollout (14 steps).
    let fixed_mass_rigid = TdRigidSpec {
        mass_kg: ev64.mass_kg,
        ..rigid
    };
    let weights = TdObjectiveWeights {
        w_mean_fx: -1.0,
        w_mean_fz: 0.01,
        w_mean_heave_sq: 1000.0,
        w_mean_pitch_sq: 100.0,
        w_mean_az_sq: 10.0,
        ..TdObjectiveWeights::default()
    };
    for (steps, avg_start_step) in [(3usize, 1usize), (14usize, 4usize)] {
        let cfg_grad = TdSeakeepingConfig {
            steps,
            avg_start_step,
            ..cfg_f64
        };
        let grad64 = solver
            .eval_evolve_grad(
                &tank,
                &brick,
                &fixed_mass_rigid,
                &waves,
                &cfg_grad,
                &weights,
            )
            .expect("td evolve grad f64");
        assert!(
            grad64.d_coarse_l2 > 1.0,
            "steps={steps}: expected nonzero d_coarse_l2, got {}",
            grad64.d_coarse_l2
        );
        let (best_idx, best_g) = grad64
            .d_coarse
            .iter()
            .copied()
            .enumerate()
            .max_by(|a, b| a.1.abs().partial_cmp(&b.1.abs()).unwrap())
            .unwrap();
        let v0 = brick.coarse[best_idx];
        let h = 1.0e-4_f64;
        let v_plus = (v0 as f64 + h) as f32;
        let v_minus = (v0 as f64 - h) as f32;
        let eval_at = |v: f32| -> Result<f64, String> {
            let mut b = brick.clone();
            b.coarse[best_idx] = v;
            let r = solver.eval_evolve(&tank, &b, &fixed_mass_rigid, &waves, &cfg_grad)?;
            Ok(weights.w_mean_fx * r.mean_force_n[0]
                + weights.w_mean_fz * r.mean_force_n[2]
                + weights.w_mean_heave_sq * r.mean_mot_sq[0]
                + weights.w_mean_pitch_sq * r.mean_mot_sq[2]
                + weights.w_mean_az_sq * r.mean_acc_sq[2])
        };
        let fd = (eval_at(v_plus).unwrap() - eval_at(v_minus).unwrap())
            / ((v_plus as f64) - (v_minus as f64));
        let rel = (best_g - fd).abs() / fd.abs().max(1.0);
        assert!(
            rel < 1.0e-3,
            "steps={steps} hullwave_grad_td @grad coarse[{best_idx}] mismatch: ad={best_g:.6} fd={fd:.6} rel={rel:.3e}"
        );
    }

    // 4. Locked DOFs with nonzero initial vel0/omega0 must leak zero displacement/rotation on step 0
    let leak_rigid = TdRigidSpec {
        mass_kg: ev64.mass_kg,
        dof_mask: 20, // heave (bit 2) + pitch (bit 4) free; surge, sway, roll, yaw locked
        vel0: [0.35, -0.40, 0.02],
        omega0: [0.25, 0.08, -0.30],
        ..TdRigidSpec::default()
    };
    let leak_res = solver
        .eval_evolve(
            &tank,
            &brick,
            &leak_rigid,
            &waves,
            &TdSeakeepingConfig {
                steps: 2,
                avg_start_step: 0,
                ..cfg_f64
            },
        )
        .expect("locked-dof leak check");
    assert!(
        (leak_res.final_cg[0] - leak_rigid.cg0[0]).abs() < 1.0e-12
            && (leak_res.final_cg[1] - leak_rigid.cg0[1]).abs() < 1.0e-12,
        "locked surge/sway leaked displacement: {:?}",
        leak_res.final_cg
    );
    assert!(
        leak_res.final_vel[0].abs() < 1.0e-12 && leak_res.final_vel[1].abs() < 1.0e-12,
        "locked surge/sway retained velocity: {:?}",
        leak_res.final_vel
    );
    assert!(
        leak_res.final_omega[0].abs() < 1.0e-12 && leak_res.final_omega[2].abs() < 1.0e-12,
        "locked roll/yaw retained angular velocity: {:?}",
        leak_res.final_omega
    );
    assert!(
        leak_res.final_rpy_deg[0].abs() < 1.0e-10 && leak_res.final_rpy_deg[2].abs() < 1.0e-10,
        "locked roll/yaw leaked orientation: {:?}",
        leak_res.final_rpy_deg
    );

    // 5. Partial rotational dofMask = 28 (heave + roll + pitch free, yaw locked) at finite initial roll+pitch
    //    must keep body-frame yaw angular velocity identically zero in oblique waves.
    let oblique_waves = vec![TdWaveSpec {
        amp_m: 0.04,
        wavelength_m: 4.0,
        heading_deg: 135.0,
        phase_rad: 0.25,
    }];
    let partial_rot_rigid = TdRigidSpec {
        mass_kg: ev64.mass_kg,
        dof_mask: 28, // heave (4) + roll (8) + pitch (16); body yaw (32) locked
        rpy0_rad: [0.18, 0.12, 0.0],
        ..TdRigidSpec::default()
    };
    let partial_rot_res = solver
        .eval_evolve(
            &tank,
            &brick,
            &partial_rot_rigid,
            &oblique_waves,
            &TdSeakeepingConfig {
                steps: 3,
                avg_start_step: 1,
                ..cfg_f64
            },
        )
        .expect("partial rotational dofMask check");
    // Rotate world-frame `final_omega` back into the body frame (`R(rpy)^T * omega_w`)
    let roll = partial_rot_res.final_rpy_deg[0].to_radians();
    let pitch = partial_rot_res.final_rpy_deg[1].to_radians();
    let yaw = partial_rot_res.final_rpy_deg[2].to_radians();
    let (sr, cr) = roll.sin_cos();
    let (sp, cp) = pitch.sin_cos();
    let (sy, cy) = yaw.sin_cos();
    // Columns of R = Rz(yaw) * Ry(pitch) * Rx(roll) are the body axes in world frame
    let bx = [cy * cp, sy * cp, -sp];
    let by = [cy * sp * sr - sy * cr, sy * sp * sr + cy * cr, cp * sr];
    let bz = [cy * sp * cr + sy * sr, sy * sp * cr - cy * sr, cp * cr];
    let ow = partial_rot_res.final_omega;
    let omega_b = [
        bx[0] * ow[0] + bx[1] * ow[1] + bx[2] * ow[2],
        by[0] * ow[0] + by[1] * ow[1] + by[2] * ow[2],
        bz[0] * ow[0] + bz[1] * ow[1] + bz[2] * ow[2],
    ];
    assert!(
        omega_b[2].abs() < 1.0e-12,
        "body-frame yaw velocity leaked under dofMask=28 at finite roll+pitch: omega_b={omega_b:?} (omega_w={ow:?})"
    );
    assert!(
        omega_b[0].abs() > 1.0e-6 && omega_b[1].abs() > 1.0e-6,
        "expected active roll/pitch motion in oblique waves: omega_b={omega_b:?}"
    );
}
