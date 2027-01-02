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

use lam_artifacts::{MeshArtifact, SdfBrickArtifact, SdfBrickMeta, SdfCoarseMeta};
use lam_hullwave::{
    CoupledSeakeepingConfig, CoupledVlmFoilSpec, FoilFlowConfig, FoilOptConfig, FoilSystemSpec,
    FoilVlmSolver, FoilWingSpec, ForwardPolarConfig, ForwardSteadyConfig, HullPoseSpec,
    HullwaveCoupledSolver, HullwaveForwardSolver, HullwaveGradSolver, HullwaveTdSolver,
    PropEvalConfig, PropOptConfig, PropPolarConfig, PropQuadraticCurve, PropSpec, PropVlmSolver,
    SelfPropSpeedInput, SelfPropulsionSolver, SteadyWaveConfig, TankGridSpec, TdObjectiveWeights,
    TdRigidSpec, TdSeakeepingConfig, TdWaveSpec, TransomMode, bake_offset_hull_brick,
    build_catamaran_grid, build_scaled_isotropic_grid, build_wigley_grid_face_aligned,
    extract_offset_table_from_brick, hullwave_vlm_grad_gen as vg, ittc78_form_factor_1pk,
    make_catamaran_surf_tris, offset_table_to_mesh, pack_surf_tris_from_mesh,
    pack_surf_tris_from_mesh_with_thresh, prop_vlm_grad_gen as pv, self_propulsion_gen as sp,
    transom_dry_frac_doctors,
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
    assert!((m1.kt - 0.2947707).abs() < 1e-5, "kt={}", m1.kt);
    assert!((m1.kq10 - 0.6645767).abs() < 1e-5, "kq10={}", m1.kq10);
    assert!((m1.eta_o - 0.7059262).abs() < 1e-5, "etaO={}", m1.eta_o);
    assert!((g1.d_pitch_d[0] - 0.0775042).abs() < 1e-5);
    assert!((g1.d_pitch_d[1] - 0.1849153).abs() < 1e-5);
    assert!((g1.d_pitch_d[2] - 0.0998864).abs() < 1e-5);
    assert!((g1.d_j_adv + 0.398151).abs() < 1e-4);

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
        ..TdSeakeepingConfig::default()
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

    // 2. Revolve @grad VJP wrt SDFBrick coarse grid + central-FD directional check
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

/// Builds a closed outward-CCW Wigley hull mesh (`L = 2.0, B = 0.2, T = 0.125, F = 0.125`)
/// in HullWave's native `+x = bow` frame.
fn build_wigley_mesh(l: f64, b: f64, t: f64, freeboard: f64, nx: usize, nz: usize) -> MeshArtifact {
    let half_beam = |x: f64, z: f64| -> f64 {
        let u = (2.0 * x / l).clamp(-1.0, 1.0);
        let fx = (1.0 - u * u).max(0.0);
        let fz = if z <= 0.0 {
            let v = (z / t).clamp(-1.0, 0.0);
            (1.0 - v * v).max(0.0)
        } else {
            1.0
        };
        0.5 * b * fx * fz
    };
    let xs: Vec<f64> = (0..=nx)
        .map(|i| -0.5 * l + l * (i as f64) / (nx as f64))
        .collect();
    let zs: Vec<f64> = (0..=nz)
        .map(|k| -t + (t + freeboard) * (k as f64) / (nz as f64))
        .collect();
    let mut tris = Vec::new();
    let push_oriented = |tris: &mut Vec<[f32; 9]>, p0: [f64; 3], p1: [f64; 3], p2: [f64; 3], ref_n: [f64; 3]| {
        let ax = p1[0] - p0[0];
        let ay = p1[1] - p0[1];
        let az = p1[2] - p0[2];
        let bx = p2[0] - p0[0];
        let by = p2[1] - p0[1];
        let bz = p2[2] - p0[2];
        let cx = ay * bz - az * by;
        let cy = az * bx - ax * bz;
        let cz = ax * by - ay * bx;
        if cx * cx + cy * cy + cz * cz < 1.0e-24 {
            return;
        }
        let dot = cx * ref_n[0] + cy * ref_n[1] + cz * ref_n[2];
        let (q1, q2) = if dot >= 0.0 { (p1, p2) } else { (p2, p1) };
        tris.push([
            p0[0] as f32, p0[1] as f32, p0[2] as f32,
            q1[0] as f32, q1[1] as f32, q1[2] as f32,
            q2[0] as f32, q2[1] as f32, q2[2] as f32,
        ]);
    };

    for i in 0..nx {
        let (x0, x1) = (xs[i], xs[i + 1]);
        for k in 0..nz {
            let (z0, z1) = (zs[k], zs[k + 1]);
            let y00 = half_beam(x0, z0);
            let y10 = half_beam(x1, z0);
            let y11 = half_beam(x1, z1);
            let y01 = half_beam(x0, z1);
            // Port side (+y)
            push_oriented(&mut tris, [x0, y00, z0], [x1, y10, z0], [x1, y11, z1], [0.0, 1.0, 0.0]);
            push_oriented(&mut tris, [x0, y00, z0], [x1, y11, z1], [x0, y01, z1], [0.0, 1.0, 0.0]);
            // Starboard side (-y)
            push_oriented(&mut tris, [x0, -y00, z0], [x1, -y11, z1], [x1, -y10, z0], [0.0, -1.0, 0.0]);
            push_oriented(&mut tris, [x0, -y00, z0], [x0, -y01, z1], [x1, -y11, z1], [0.0, -1.0, 0.0]);
        }
        // Deck closure at z = freeboard (+z)
        let y0 = half_beam(x0, freeboard);
        let y1 = half_beam(x1, freeboard);
        push_oriented(
            &mut tris,
            [x0, y0, freeboard],
            [x0, -y0, freeboard],
            [x1, -y1, freeboard],
            [0.0, 0.0, 1.0],
        );
        push_oriented(
            &mut tris,
            [x0, y0, freeboard],
            [x1, -y1, freeboard],
            [x1, y1, freeboard],
            [0.0, 0.0, 1.0],
        );
    }
    MeshArtifact {
        name: "wigley_2m".to_string(),
        tris,
    }
}

/// Builds an analytical format-v2 coarse `SDFBrick` for the Wigley hull (`L = 2.0, B = 0.2, T = 0.125, F = 0.125`).
fn build_wigley_brick(l: f64, b: f64, t: f64, freeboard: f64) -> SdfBrickArtifact {
    let (cnx, cny, cnz) = (45usize, 13usize, 17usize);
    let ox = -0.5 * l - 0.2;
    let oy = 0.0;
    let oz = -t - 0.15;
    let dx = (l + 0.4) / ((cnx - 1) as f64);
    let dy = (0.5 * b + 0.14) / ((cny - 1) as f64);
    let dz = (t + freeboard + 0.30) / ((cnz - 1) as f64);

    let mut raw = vec![0.0f32; cnx * cny * cnz];
    for i in 0..cnx {
        let x = ox + (i as f64) * dx;
        for j in 0..cny {
            let y = oy + (j as f64) * dy;
            for k in 0..cnz {
                let z = oz + (k as f64) * dz;
                let u = (2.0 * x / l).clamp(-1.0, 1.0);
                let fx = (1.0 - u * u).max(0.0);
                let zc = z.clamp(-t, 0.0);
                let v = zc / t;
                let fz = (1.0 - v * v).max(0.0);
                let y_hull = 0.5 * b * fx * fz;
                let d_side = y.abs() - y_hull;
                let d_end = x.abs() - 0.5 * l;
                let d_keel = -t - z;
                let d_deck = z - freeboard;
                let phi = d_side.max(d_end).max(d_keel).max(d_deck);
                raw[(i * cny + j) * cnz + k] = phi as f32;
            }
        }
    }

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
    for i in 1..=cnx {
        for j in 1..=cny {
            pad[idx(i, j, 0)] = 2.0 * pad[idx(i, j, 1)] - pad[idx(i, j, 2)];
            pad[idx(i, j, cnz + 1)] = 2.0 * pad[idx(i, j, cnz)] - pad[idx(i, j, cnz - 1)];
        }
    }
    for i in 1..=cnx {
        for k in 0..pz {
            pad[idx(i, 0, k)] = pad[idx(i, 2, k)];
            pad[idx(i, cny + 1, k)] = 2.0 * pad[idx(i, cny, k)] - pad[idx(i, cny - 1, k)];
        }
    }
    for j in 0..py {
        for k in 0..pz {
            pad[idx(0, j, k)] = 2.0 * pad[idx(1, j, k)] - pad[idx(2, j, k)];
            pad[idx(cnx + 1, j, k)] = 2.0 * pad[idx(cnx, j, k)] - pad[idx(cnx - 1, j, k)];
        }
    }

    SdfBrickArtifact {
        meta: SdfBrickMeta {
            format_version: 2,
            dims: [cnx, cny, cnz],
            origin: [ox, oy, oz],
            spacing: [dx, dy, dz],
            block_size: 4,
            block_dims: [cnx.div_ceil(4), cny.div_ceil(4), cnz.div_ceil(4)],
            active_blocks: 0,
            sym_axis: 1,
            sym_value: 0.0,
            band: 0.0,
            coarse: SdfCoarseMeta {
                dims: [cnx, cny, cnz],
                origin: [ox, oy, oz],
                spacing: [dx, dy, dz],
            },
        },
        slots: vec![-1; cnx.div_ceil(4) * cny.div_ceil(4) * cnz.div_ceil(4)],
        pool: vec![0.0; 216],
        coarse: pad,
    }
}

fn build_box_brick(l: f64, b: f64, t: f64, freeboard: f64) -> SdfBrickArtifact {
    let (cnx, cny, cnz) = (25usize, 11usize, 11usize);
    let ox = -0.5 * l - 0.15;
    let oy = 0.0;
    let oz = -t - 0.12;
    let dx = (l + 0.30) / (cnx - 1) as f64;
    let dy = (0.5 * b + 0.12) / (cny - 1) as f64;
    let dz = (t + freeboard + 0.24) / (cnz - 1) as f64;
    let mut raw = vec![0.0f32; cnx * cny * cnz];
    for i in 0..cnx {
        let x = ox + (i as f64) * dx;
        for j in 0..cny {
            let y = oy + (j as f64) * dy;
            for k in 0..cnz {
                let z = oz + (k as f64) * dz;
                let phi = (x.abs() - 0.5 * l)
                    .max(y.abs() - 0.5 * b)
                    .max(-t - z)
                    .max(z - freeboard);
                raw[(i * cny + j) * cnz + k] = phi as f32;
            }
        }
    }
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
    for i in 1..=cnx {
        for j in 1..=cny {
            pad[idx(i, j, 0)] = 2.0 * pad[idx(i, j, 1)] - pad[idx(i, j, 2)];
            pad[idx(i, j, cnz + 1)] = 2.0 * pad[idx(i, j, cnz)] - pad[idx(i, j, cnz - 1)];
        }
    }
    for i in 1..=cnx {
        for k in 0..pz {
            pad[idx(i, 0, k)] = pad[idx(i, 2, k)];
            pad[idx(i, cny + 1, k)] = 2.0 * pad[idx(i, cny, k)] - pad[idx(i, cny - 1, k)];
        }
    }
    for j in 0..py {
        for k in 0..pz {
            pad[idx(0, j, k)] = 2.0 * pad[idx(1, j, k)] - pad[idx(2, j, k)];
            pad[idx(cnx + 1, j, k)] = 2.0 * pad[idx(cnx, j, k)] - pad[idx(cnx - 1, j, k)];
        }
    }
    SdfBrickArtifact {
        meta: SdfBrickMeta {
            format_version: 2,
            dims: [cnx, cny, cnz],
            origin: [ox, oy, oz],
            spacing: [dx, dy, dz],
            block_size: 4,
            block_dims: [cnx.div_ceil(4), cny.div_ceil(4), cnz.div_ceil(4)],
            active_blocks: 0,
            sym_axis: 1,
            sym_value: 0.0,
            band: 0.0,
            coarse: SdfCoarseMeta {
                dims: [cnx, cny, cnz],
                origin: [ox, oy, oz],
                spacing: [dx, dy, dz],
            },
        },
        slots: vec![-1; cnx.div_ceil(4) * cny.div_ceil(4) * cnz.div_ceil(4)],
        pool: vec![0.0; 216],
        coarse: pad,
    }
}

#[test]
fn hullwave_forward_gmg_wls_steady_2dof_and_metal_parity() {
    // 1. Unit checks on Doctors (2003) transom ventilation & mesh tagging helpers
    assert_eq!(transom_dry_frac_doctors(0.0, 0.1, 9.81), 0.0);
    assert_eq!(transom_dry_frac_doctors(1.0, 0.1, 9.81), 0.0); // Fr_T = 1.01 < 1.5
    assert!((transom_dry_frac_doctors(2.0 * (9.81f64 * 0.1).sqrt(), 0.1, 9.81) - 0.5).abs() < 1.0e-12);
    assert_eq!(transom_dry_frac_doctors(3.0, 0.1, 9.81), 1.0); // Fr_T = 3.03 > 2.5

    let box_mesh = MeshArtifact::unit_box(2.0, 0.4, 0.25);
    let box_tris = pack_surf_tris_from_mesh(&box_mesh, false);
    assert!(box_tris.iter().any(|t| (t.flags & 1) != 0), "expected deck tag on box top");
    assert!(box_tris.iter().any(|t| (t.flags & 2) != 0), "expected transom tag on box aft (-x)");
    let cat_tris = make_catamaran_surf_tris(&box_tris, 0.5);
    assert_eq!(cat_tris.len(), 2 * box_tris.len());

    // 2. Wigley 2.0 m hull (analytic displaced volume = 4/9 * L * B * T = 0.022222 m^3 -> Fz = 218.0 N)
    let (l, b, t, fb) = (2.0, 0.2, 0.125, 0.125);
    let wigley_mesh = build_wigley_mesh(l, b, t, fb, 32, 12);
    let wigley_brick = build_wigley_brick(l, b, t, fb);
    let tank = TankGridSpec::auto_for_brick(&wigley_brick, 16, 9, Some(1.0));

    let rt_cpu = Runtime::new(Backend::Cpu).expect("cpu runtime");
    let fwd_cpu = HullwaveForwardSolver::new(&rt_cpu).expect("forward cpu solver");

    // 3. Calm-water buoyancy: M6 clipped surface matches analytic Wigley displacement within 2%
    let (fz_surf, sw_opt) = fwd_cpu
        .calm_water_buoyancy(&tank, &wigley_brick, Some(&wigley_mesh), 1000.0, 9.81, HullPoseSpec::default())
        .expect("calm buoyancy");
    let analytic_fz = (4.0 / 9.0) * l * b * t * 1000.0 * 9.81;
    let rel_fz_err = (fz_surf - analytic_fz).abs() / analytic_fz;
    assert!(
        rel_fz_err < 0.02,
        "M6 clipped-surface Wigley buoyancy mismatch: got {fz_surf:.2} N vs analytic {analytic_fz:.2} N ({:.2}%)",
        rel_fz_err * 100.0
    );
    assert!(sw_opt.unwrap_or(0.0) > 0.4, "expected realistic Wigley wetted area, got {sw_opt:?}");

    // 4. Forward steady 0-DOF cut-cell solve vs M6 WLS surface solve at Fn = 0.35 (U = 1.55 m/s)
    let u_test = 0.35 * (9.81 * l).sqrt();
    let cfg_0dof = ForwardSteadyConfig {
        steady: SteadyWaveConfig {
            speed: u_test,
            free_2dof: false,
            waterline_length_m: Some(l),
            wetted_area_m2: sw_opt,
            ..SteadyWaveConfig::default()
        },
        transom_mode: TransomMode::Auto,
        ..ForwardSteadyConfig::default()
    };
    let (rep_cut, field_cut) = fwd_cpu
        .eval_steady_with_fields(&tank, &wigley_brick, None, &cfg_0dof)
        .expect("forward cut-cell steady");
    assert!(!rep_cut.diagnostics.used_surface_wls);
    assert!(rep_cut.diagnostics.rms_m < 2.0e-3, "cut-cell rms too high: {}", rep_cut.diagnostics.rms_m);
    assert!(
        rep_cut.result.wave_drag_n > 0.2 && rep_cut.result.wave_drag_n.is_finite(),
        "expected positive finite cut-cell wave drag, got {} (diag={:?})",
        rep_cut.result.wave_drag_n,
        rep_cut.diagnostics
    );
    let wf_art = field_cut.to_wave_field_artifact().expect("wave artifact");
    let max_eta = wf_art.eta.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    assert!(max_eta > 1.0e-4 && max_eta.is_finite(), "expected nonzero wake eta, got {max_eta}");

    let (rep_wls, _) = fwd_cpu
        .eval_steady_with_fields(&tank, &wigley_brick, Some(&wigley_mesh), &cfg_0dof)
        .expect("forward M6 WLS steady");
    assert!(rep_wls.diagnostics.used_surface_wls);
    assert!(rep_wls.diagnostics.n_wet_tris > 100);
    assert!(
        rep_wls.diagnostics.n_wls_ok * 10 >= rep_wls.diagnostics.n_wet_tris * 7,
        "expected >=70% WLS ok triangles, got {}/{}",
        rep_wls.diagnostics.n_wls_ok,
        rep_wls.diagnostics.n_wet_tris
    );
    assert!(
        rep_wls.result.wave_drag_n > 0.2 && rep_wls.result.wave_drag_n.is_finite(),
        "expected positive M6 WLS wave drag, got {} (diag={:?})",
        rep_wls.result.wave_drag_n,
        rep_wls.diagnostics
    );
    assert!(rep_wls.result.friction_drag_n > 0.5, "expected positive ITTC-57 friction drag");

    // 5. Free 2-DOF equilibrium balances vertical force & pitch moment, using pure U=0 hydrostatic mass
    let cfg_2dof = ForwardSteadyConfig {
        steady: SteadyWaveConfig {
            free_2dof: true,
            ..cfg_0dof.steady.clone()
        },
        ..cfg_0dof.clone()
    };
    let rep_2dof = fwd_cpu
        .eval_steady(&tank, &wigley_brick, Some(&wigley_mesh), &cfg_2dof)
        .expect("forward 2dof steady");
    assert!(
        rep_2dof.diagnostics.converged,
        "expected converged 2-DOF forward solve: {:?}",
        rep_2dof.diagnostics
    );
    let expected_mass_kg = fz_surf / 9.81;
    let mass_rel_err = (rep_2dof.result.mass_kg - expected_mass_kg).abs() / expected_mass_kg;
    assert!(
        mass_rel_err < 1.0e-4,
        "auto-resolved 2-DOF mass_kg must match pure U=0 hydrostatics: got {:.4} kg vs {:.4} kg",
        rep_2dof.result.mass_kg,
        expected_mass_kg
    );
    let weight_n = rep_2dof.result.mass_kg * 9.81;
    let fz_imb = (rep_2dof.result.fz_n - weight_n).abs() / weight_n;
    assert!(
        fz_imb < 0.05,
        "2-DOF vertical equilibrium imbalance {:.2}% (Fz={:.2}, W={:.2})",
        fz_imb * 100.0,
        rep_2dof.result.fz_n,
        weight_n
    );
    let my_imb = rep_2dof.result.my_nm.abs() / (weight_n * l);
    assert!(
        my_imb < 0.02,
        "2-DOF pitch moment imbalance {:.4} (My={:.3} N*m)",
        my_imb,
        rep_2dof.result.my_nm
    );
    assert!(rep_2dof.result.sinkage_m.is_finite() && rep_2dof.result.trim_deg.is_finite());

    // 5b. Input validation rejects degenerate 2-DOF zero-speed and negative demihull_offset
    let bad_zero_2dof = ForwardSteadyConfig {
        steady: SteadyWaveConfig {
            speed: 0.0,
            free_2dof: true,
            ..cfg_0dof.steady.clone()
        },
        ..cfg_0dof.clone()
    };
    assert!(
        fwd_cpu.eval_steady(&tank, &wigley_brick, None, &bad_zero_2dof).is_err(),
        "expected free_2dof at speed=0 to be rejected"
    );
    let bad_cat = ForwardSteadyConfig {
        steady: SteadyWaveConfig {
            pose: HullPoseSpec {
                demihull_offset: -0.1,
                ..HullPoseSpec::default()
            },
            ..cfg_0dof.steady.clone()
        },
        ..cfg_0dof.clone()
    };
    assert!(
        fwd_cpu.eval_steady(&tank, &wigley_brick, None, &bad_cat).is_err(),
        "expected negative demihull_offset to be rejected"
    );
    assert_eq!(ForwardSteadyConfig::default().ext_my_nm, 0.0);
    for bad_my in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let bad_ext = ForwardSteadyConfig {
            ext_my_nm: bad_my,
            ..cfg_2dof.clone()
        };
        assert!(
            fwd_cpu.eval_steady(&tank, &wigley_brick, Some(&wigley_mesh), &bad_ext).is_err(),
            "expected non-finite ext_my_nm={bad_my} to be rejected"
        );
    }
    let ext_my = 4.0;
    let cfg_2dof_ext = ForwardSteadyConfig {
        ext_my_nm: ext_my,
        ..cfg_2dof.clone()
    };
    let rep_ext = fwd_cpu
        .eval_steady(&tank, &wigley_brick, Some(&wigley_mesh), &cfg_2dof_ext)
        .expect("forward 2dof steady with ext_my_nm");
    assert!(
        rep_ext.diagnostics.converged,
        "expected converged 2-DOF forward solve with ext_my_nm: {:?}",
        rep_ext.diagnostics
    );
    assert!(
        rep_ext.result.trim_deg > rep_2dof.result.trim_deg + 0.05,
        "expected positive ext_my_nm ({ext_my} N*m) to increase bow-down trim_deg: base={:.4}, ext={:.4}",
        rep_2dof.result.trim_deg,
        rep_ext.result.trim_deg
    );
    let my_ext_imb = (rep_ext.result.my_nm + ext_my).abs() / (weight_n * l);
    assert!(
        my_ext_imb < 0.02,
        "2-DOF external pitch moment equilibrium imbalance {:.4} (My={:.3}, ext_my={:.3})",
        my_ext_imb,
        rep_ext.result.my_nm,
        ext_my
    );

    // 5c. Transom BC (TransomMode::Dry vs Wet) on a centered transom-stern box barge
    let barge_mesh = MeshArtifact::unit_box(1.6, 0.32, 0.20);
    let barge_brick = build_box_brick(1.6, 0.32, 0.10, 0.10);
    let barge_tank = TankGridSpec::auto_for_brick(&barge_brick, 10, 6, Some(1.0));
    let mut barge_cfg = ForwardSteadyConfig {
        steady: SteadyWaveConfig {
            speed: 1.8,
            free_2dof: false,
            waterline_length_m: Some(1.6),
            ..SteadyWaveConfig::default()
        },
        transom_mode: TransomMode::Dry,
        ..ForwardSteadyConfig::default()
    };
    let rep_dry = fwd_cpu
        .eval_steady(&barge_tank, &barge_brick, Some(&barge_mesh), &barge_cfg)
        .expect("barge dry transom");
    assert!(
        rep_dry.diagnostics.transom_dry_frac > 0.99,
        "expected dry transom frac ~1.0 in Dry mode, got {}",
        rep_dry.diagnostics.transom_dry_frac
    );
    barge_cfg.transom_mode = TransomMode::Wet;
    let rep_wet = fwd_cpu
        .eval_steady(&barge_tank, &barge_brick, Some(&barge_mesh), &barge_cfg)
        .expect("barge wet transom");
    assert!(
        rep_wet.diagnostics.transom_dry_frac < 0.01,
        "expected wet transom frac ~0.0 in Wet mode, got {}",
        rep_wet.diagnostics.transom_dry_frac
    );
    assert!(
        rep_dry.result.wave_drag_n > rep_wet.result.wave_drag_n,
        "expected dry-transom ventilation drag ({:.2} N) > wet transom ({:.2} N)",
        rep_dry.result.wave_drag_n,
        rep_wet.result.wave_drag_n
    );

    // 5d. Catamaran demihull mirroring + widened tank via auto_for_brick_with_offset
    let cat_off = 0.25;
    let cat_tank = TankGridSpec::auto_for_brick_with_offset(&wigley_brick, 12, 7, Some(1.2), cat_off);
    assert!(
        cat_tank.y.last().copied().unwrap_or(0.0) > tank.y.last().copied().unwrap_or(0.0),
        "expected widened catamaran y tank half-width"
    );
    let cat_cfg = ForwardSteadyConfig {
        steady: SteadyWaveConfig {
            pose: HullPoseSpec {
                demihull_offset: cat_off,
                ..HullPoseSpec::default()
            },
            ..cfg_0dof.steady.clone()
        },
        ..cfg_0dof.clone()
    };
    let rep_cat = fwd_cpu
        .eval_steady(&cat_tank, &wigley_brick, Some(&wigley_mesh), &cat_cfg)
        .expect("catamaran forward steady");
    assert!(rep_cat.diagnostics.used_surface_wls);
    assert!(
        rep_cat.result.wave_drag_n > 0.4 && rep_cat.result.wave_drag_n.is_finite(),
        "expected positive catamaran wave drag, got {}",
        rep_cat.result.wave_drag_n
    );
    let cat_fz_ratio = rep_cat.result.fz_n / fz_surf;
    assert!(
        (cat_fz_ratio - 2.0).abs() < 0.25,
        "expected catamaran vertical force ~2x monohull ({:.2}x)",
        cat_fz_ratio
    );

    // 6. Multi-speed resistance polar produces canonical 8-column TableArtifact
    let (pol_sum, pol_tbl) = fwd_cpu
        .sweep_speed_polar(
            &tank,
            &wigley_brick,
            Some(&wigley_mesh),
            &ForwardPolarConfig {
                speeds: vec![0.9, 1.2],
                base: cfg_0dof.clone(),
            },
        )
        .expect("forward polar");
    assert_eq!(pol_sum.n_speeds, 2);
    assert_eq!(pol_tbl.columns.len(), 8);
    assert_eq!(pol_tbl.rows.len(), 2);
    assert!(pol_sum.max_total_drag_n > 0.5);

    // 7. Auto backend (Apple Metal GPU on macOS) parity with CPU
    let rt_auto = Runtime::new(Backend::Auto).expect("auto runtime");
    if rt_auto.backend() != rt_cpu.backend() {
        let fwd_gpu = HullwaveForwardSolver::new(&rt_auto).expect("forward gpu solver");
        let rep_gpu = fwd_gpu
            .eval_steady(&tank, &wigley_brick, Some(&wigley_mesh), &cfg_0dof)
            .expect("forward gpu steady");
        let rel_diff = (rep_gpu.result.wave_drag_n - rep_wls.result.wave_drag_n).abs()
            / rep_wls.result.wave_drag_n.abs().max(1.0e-3);
        assert!(
            rel_diff < 0.02,
            "Metal vs CPU forward M6 WLS wave drag mismatch: gpu={:.4} N vs cpu={:.4} N ({:.2}%)",
            rep_gpu.result.wave_drag_n,
            rep_wls.result.wave_drag_n,
            rel_diff * 100.0
        );
    }
}

#[test]
fn hullwave_forward_coupled_6dof_wls_vlm_and_metal_parity() {
    let (l, b, t, fb) = (2.0, 0.2, 0.125, 0.125);
    let wigley_mesh = build_wigley_mesh(l, b, t, fb, 24, 10);
    let wigley_brick = build_wigley_brick(l, b, t, fb);
    let tank = TankGridSpec::auto_for_brick(&wigley_brick, 10, 6, Some(1.0));

    let rt_cpu = Runtime::new(Backend::Cpu).expect("cpu runtime");
    let cpl_cpu = HullwaveCoupledSolver::new(&rt_cpu).expect("coupled cpu solver");

    let rigid = TdRigidSpec {
        dof_mask: 20,          // heave + pitch
        vel0: [0.5, 0.0, 0.0], // surge is locked -> must be zeroed and stay 0
        ..TdRigidSpec::default()
    };
    let waves = vec![TdWaveSpec {
        amp_m: 0.02,
        wavelength_m: 3.0,
        heading_deg: 180.0,
        phase_rad: 0.0,
    }];
    let cfg = CoupledSeakeepingConfig {
        speed: 1.0,
        dt: 0.02,
        steps: 3,
        avg_start_step: 0,
        t_fade: 0.0,
        transom_mode: TransomMode::Auto,
        ..CoupledSeakeepingConfig::default()
    };

    // 1. Forward 6-DOF RK4 with M6 WLS surface quadrature
    let (rep_wls, tbl_wls) = cpl_cpu
        .rollout(
            &tank,
            &wigley_brick,
            Some(&wigley_mesh),
            None,
            &rigid,
            &waves,
            &cfg,
        )
        .expect("coupled WLS rollout");
    assert!(rep_wls.diagnostics.used_surface_wls);
    assert!(!rep_wls.diagnostics.has_vlm);
    assert_eq!(tbl_wls.rows.len(), 3);
    assert_eq!(tbl_wls.columns.len(), 13);
    assert_eq!(tbl_wls.summary.get("speed_mps"), Some(&1.0));
    assert_eq!(tbl_wls.summary.get("dof_mask"), Some(&20.0));
    assert_eq!(rep_wls.result.final_vel[0], 0.0, "locked surge vel must be zeroed");
    assert_eq!(rep_wls.result.final_cg[0], 0.0, "locked surge position must not drift");
    assert_eq!(rep_wls.diagnostics.last_added_mass_diag[0], 0.0);
    assert!(
        rep_wls.diagnostics.last_added_mass_diag[2] > 5.0
            && rep_wls.diagnostics.last_added_mass_diag[4] > 0.5,
        "expected positive heave/pitch added mass A33/A55, got {:?}",
        rep_wls.diagnostics.last_added_mass_diag
    );
    assert!(rep_wls.result.rms_heave_m.is_finite() && rep_wls.result.rms_pitch_deg.is_finite());

    // 2. Multi-step M7 VLM submerged lifting hydrofoil (alpha = +4 deg) in calm water (also testing yaw180)
    //    4 steps exercises circular wake stepping (vlm_has_prev = 1) and verifies no FD gammaDot blowup.
    let foil = CoupledVlmFoilSpec::rectangular_wing(0.6, 0.12, 0.0, -0.35, 4.0, 2, 4, 8);
    let calm_cfg = CoupledSeakeepingConfig {
        speed: 1.5,
        dt: 0.02,
        steps: 4,
        avg_start_step: 0,
        t_fade: 0.0,
        transom_mode: TransomMode::Auto,
        yaw180: true,
        ..CoupledSeakeepingConfig::default()
    };
    let (rep_bare_calm, _) = cpl_cpu
        .rollout(
            &tank,
            &wigley_brick,
            Some(&wigley_mesh),
            None,
            &rigid,
            &[],
            &calm_cfg,
        )
        .expect("coupled bare calm rollout");
    let (rep_vlm, _) = cpl_cpu
        .rollout(
            &tank,
            &wigley_brick,
            Some(&wigley_mesh),
            Some(&foil),
            &rigid,
            &[],
            &calm_cfg,
        )
        .expect("coupled WLS + VLM rollout");
    assert!(rep_vlm.diagnostics.has_vlm);
    let foil_f = rep_vlm
        .diagnostics
        .last_foil_force_n
        .expect("foil force present");
    assert!(
        foil_f[2] > 2.0 && foil_f[2] < 200.0 && foil_f[2].is_finite(),
        "expected steady upward VLM foil lift at +4 deg AoA (with yaw180 unyawed), got {foil_f:?}"
    );
    assert_eq!(rep_vlm.diagnostics.last_added_mass_diag[0], 0.0);
    assert!(
        rep_vlm.diagnostics.last_added_mass_diag[2] > rep_bare_calm.diagnostics.last_added_mass_diag[2],
        "expected foil added mass to increase total heave A33: vlm={:.3} vs bare={:.3}",
        rep_vlm.diagnostics.last_added_mass_diag[2],
        rep_bare_calm.diagnostics.last_added_mass_diag[2]
    );

    // 3. Cut-cell (mesh = None) + irregular 2-wave spectrum + roll damping + f_tare sign parity
    let irreg_waves = vec![
        TdWaveSpec {
            amp_m: 0.012,
            wavelength_m: 2.5,
            heading_deg: 180.0,
            phase_rad: 0.0,
        },
        TdWaveSpec {
            amp_m: 0.008,
            wavelength_m: 3.8,
            heading_deg: 135.0,
            phase_rad: 1.1,
        },
    ];
    let roll_rigid = TdRigidSpec {
        dof_mask: 8, // roll only
        omega0: [0.6, 0.0, 0.0],
        ..TdRigidSpec::default()
    };
    let roll_cfg_undamped = CoupledSeakeepingConfig {
        speed: 0.5,
        dt: 0.02,
        steps: 2,
        ..CoupledSeakeepingConfig::default()
    };
    let mut roll_cfg_damped = roll_cfg_undamped.clone();
    roll_cfg_damped.roll_damp_lin = 4.0;
    roll_cfg_damped.roll_damp_quad = 2.0;
    let (rep_roll0, _) = cpl_cpu
        .rollout(&tank, &wigley_brick, None, None, &roll_rigid, &irreg_waves, &roll_cfg_undamped)
        .expect("cut-cell irregular roll undamped");
    let (rep_roll1, _) = cpl_cpu
        .rollout(&tank, &wigley_brick, None, None, &roll_rigid, &irreg_waves, &roll_cfg_damped)
        .expect("cut-cell irregular roll damped");
    assert!(!rep_roll0.diagnostics.used_surface_wls);
    assert!(
        rep_roll1.result.final_omega[0].abs() < rep_roll0.result.final_omega[0].abs(),
        "expected roll damping to reduce roll rate: damped={:.4} vs undamped={:.4}",
        rep_roll1.result.final_omega[0],
        rep_roll0.result.final_omega[0]
    );

    // f_tare sign: positive f_tare.z subtracts from RHS (pushes hull downward), matching hullwave_grad_td
    let tare_rigid0 = TdRigidSpec {
        dof_mask: 4, // heave only
        ..TdRigidSpec::default()
    };
    let mut tare_rigid1 = tare_rigid0.clone();
    tare_rigid1.f_tare = [0.0, 0.0, 50.0];
    let tare_cfg = CoupledSeakeepingConfig {
        speed: 0.0,
        dt: 0.02,
        steps: 1,
        ..CoupledSeakeepingConfig::default()
    };
    let (rep_t0, _) = cpl_cpu
        .rollout(&tank, &wigley_brick, Some(&wigley_mesh), None, &tare_rigid0, &[], &tare_cfg)
        .expect("zero tare heave");
    let (rep_t1, _) = cpl_cpu
        .rollout(&tank, &wigley_brick, Some(&wigley_mesh), None, &tare_rigid1, &[], &tare_cfg)
        .expect("positive tare heave");
    assert!(
        rep_t1.result.final_vel[2] < rep_t0.result.final_vel[2] - 0.01,
        "positive f_tare.z must subtract from RHS and push hull down: vz1={:.4} vs vz0={:.4}",
        rep_t1.result.final_vel[2],
        rep_t0.result.final_vel[2]
    );
    // Reported hydrodynamic Fz must NOT have f_tare subtracted/added onto it (only hydrostatic/added-mass shift)
    assert!(
        (rep_t1.result.mean_force_n[2] - rep_t0.result.mean_force_n[2]).abs() < 40.0,
        "reported Fz should be pure hydrodynamic without raw f_tare offset: fz1={:.2}, fz0={:.2}",
        rep_t1.result.mean_force_n[2],
        rep_t0.result.mean_force_n[2]
    );

    // 4. Dry-transom BC on centered box barge + catamaran demihull mirroring
    let barge_mesh = MeshArtifact::unit_box(1.6, 0.32, 0.20);
    let barge_brick = build_box_brick(1.6, 0.32, 0.10, 0.10);
    let barge_tank = TankGridSpec::auto_for_brick(&barge_brick, 8, 5, Some(1.0));
    let mut barge_cfg = CoupledSeakeepingConfig {
        speed: 1.8,
        dt: 0.02,
        steps: 1,
        transom_mode: TransomMode::Dry,
        ..CoupledSeakeepingConfig::default()
    };
    let (rep_bdry, _) = cpl_cpu
        .rollout(&barge_tank, &barge_brick, Some(&barge_mesh), None, &tare_rigid0, &[], &barge_cfg)
        .expect("coupled barge dry transom");
    assert!(rep_bdry.diagnostics.last_dry_frac > 0.99);
    barge_cfg.transom_mode = TransomMode::Wet;
    let (rep_bwet, _) = cpl_cpu
        .rollout(&barge_tank, &barge_brick, Some(&barge_mesh), None, &tare_rigid0, &[], &barge_cfg)
        .expect("coupled barge wet transom");
    assert!(rep_bwet.diagnostics.last_dry_frac < 0.01);

    let cat_off = 0.25;
    let cat_tank = TankGridSpec::auto_for_brick_with_offset(&wigley_brick, 8, 5, Some(1.0), cat_off);
    let cat_rigid = TdRigidSpec {
        dof_mask: 20,
        demihull_offset: cat_off,
        ..TdRigidSpec::default()
    };
    let (rep_cat, _) = cpl_cpu
        .rollout(&cat_tank, &wigley_brick, Some(&wigley_mesh), None, &cat_rigid, &[], &tare_cfg)
        .expect("coupled catamaran");
    assert!(
        (rep_cat.result.mass_kg / rep_t0.result.mass_kg - 2.0).abs() < 0.15,
        "expected catamaran auto-mass ~2x monohull: {:.3} vs {:.3}",
        rep_cat.result.mass_kg,
        rep_t0.result.mass_kg
    );

    // 5. Validation guards reject bad config, wave, rigid, and VLM foil inputs
    let mut bad_cfg = cfg.clone();
    bad_cfg.roll_damp_lin = -1.0;
    assert!(cpl_cpu
        .rollout(&tank, &wigley_brick, None, None, &rigid, &waves, &bad_cfg)
        .is_err());
    let mut bad_rigid = rigid.clone();
    bad_rigid.demihull_offset = -0.2;
    assert!(cpl_cpu
        .rollout(&tank, &wigley_brick, None, None, &bad_rigid, &waves, &cfg)
        .is_err());
    let bad_wave = vec![TdWaveSpec {
        amp_m: -0.02,
        wavelength_m: 3.0,
        heading_deg: 180.0,
        phase_rad: 0.0,
    }];
    assert!(cpl_cpu
        .rollout(&tank, &wigley_brick, None, None, &rigid, &bad_wave, &cfg)
        .is_err());
    let bad_foil = CoupledVlmFoilSpec {
        panels: Vec::new(),
        te_idx_map: Vec::new(),
        n_span: 0,
        n_wake_rows: 4,
        wake_eps: 1e-3,
        vlm_iters: 1,
    };
    assert!(cpl_cpu
        .rollout(&tank, &wigley_brick, None, Some(&bad_foil), &rigid, &[], &cfg)
        .is_err());
    let bad_wing = CoupledVlmFoilSpec::rectangular_wing(-0.5, 0.12, 0.0, -0.35, 4.0, 2, 4, 8);
    assert!(bad_wing.validate().is_err());

    // 6. Live Apple Metal GPU vs CPU parity
    let rt_auto = Runtime::new(Backend::Auto).expect("auto runtime");
    if rt_auto.backend() != rt_cpu.backend() {
        let cpl_gpu = HullwaveCoupledSolver::new(&rt_auto).expect("coupled gpu solver");
        let (rep_gpu, _) = cpl_gpu
            .rollout(
                &tank,
                &wigley_brick,
                Some(&wigley_mesh),
                None,
                &rigid,
                &waves,
                &cfg,
            )
            .expect("coupled gpu rollout");
        let fz_diff = (rep_gpu.result.mean_force_n[2] - rep_wls.result.mean_force_n[2]).abs()
            / rep_wls.result.mean_force_n[2].abs().max(1.0);
        assert!(
            fz_diff < 0.02,
            "Metal vs CPU coupled 6-DOF mean Fz mismatch: gpu={:.3} N vs cpu={:.3} N ({:.2}%)",
            rep_gpu.result.mean_force_n[2],
            rep_wls.result.mean_force_n[2],
            fz_diff * 100.0
        );
    }
}

#[test]
fn coupled_vlm_yaw180_pivot_and_auto_transom_gating() {
    let rt_cpu = Runtime::new(Backend::Cpu).expect("cpu runtime");
    let cpl = HullwaveCoupledSolver::new(&rt_cpu).expect("coupled solver");

    // 1. Symmetric box barge with nonzero pivot.x AND pivot.y: yaw180=true must negate pivot.xy
    //    in hw_vlm_transform_f32 so VLM (+x=bow) foil stays at the exact same world coordinates
    //    and yields matching lift, pitch/roll moments, and pitch attitude as yaw180=false.
    let barge_mesh = MeshArtifact::unit_box(1.6, 0.32, 0.20);
    let barge_brick = build_box_brick(1.6, 0.32, 0.10, 0.10);
    let tank = TankGridSpec::auto_for_brick(&barge_brick, 8, 5, Some(1.0));
    let foil_a = CoupledVlmFoilSpec::rectangular_wing(0.50, 0.12, 0.0, -0.30, 5.0, 2, 4, 6);
    let foil_b = CoupledVlmFoilSpec::rectangular_wing(0.50, 0.12, 0.0, -0.30, 5.0, 2, 4, 6);

    let rigid_no_yaw = TdRigidSpec {
        dof_mask: 28, // heave + roll + pitch
        pivot: [0.25, 0.08, 0.0],
        cg0: [0.0, 0.0, 0.0],
        ..TdRigidSpec::default()
    };
    let rigid_yaw180 = TdRigidSpec {
        dof_mask: 28, // heave + roll + pitch
        pivot: [-0.25, -0.08, 0.0],
        cg0: [0.0, 0.0, 0.0],
        ..TdRigidSpec::default()
    };
    let cfg_no_yaw = CoupledSeakeepingConfig {
        speed: 1.8,
        dt: 0.02,
        steps: 2,
        yaw180: false,
        transom_mode: TransomMode::Wet,
        ..CoupledSeakeepingConfig::default()
    };
    let mut cfg_yaw180 = cfg_no_yaw.clone();
    cfg_yaw180.yaw180 = true;

    let (rep_a, _) = cpl
        .rollout(
            &tank,
            &barge_brick,
            Some(&barge_mesh),
            Some(&foil_a),
            &rigid_no_yaw,
            &[],
            &cfg_no_yaw,
        )
        .expect("vlm yaw180=false");
    let (rep_b, _) = cpl
        .rollout(
            &tank,
            &barge_brick,
            Some(&barge_mesh),
            Some(&foil_b),
            &rigid_yaw180,
            &[],
            &cfg_yaw180,
        )
        .expect("vlm yaw180=true");

    let fa = rep_a.diagnostics.last_foil_force_n.expect("foil_a force");
    let fb = rep_b.diagnostics.last_foil_force_n.expect("foil_b force");
    let lift_a = fa[2];
    let lift_b = fb[2];
    assert!(
        lift_a.abs() > 1.0 && lift_b.abs() > 1.0,
        "expected significant VLM foil lift: a={lift_a:.3}, b={lift_b:.3}"
    );
    let lift_rel = (lift_a - lift_b).abs() / lift_a.abs().max(1.0);
    assert!(
        lift_rel < 1.0e-3,
        "yaw180=true vlm_pivot lift mismatch: a={lift_a:.4} N vs b={lift_b:.4} N ({:.3}%)",
        lift_rel * 100.0
    );
    // Pitching moment (My) and rolling moment (Mx) are directly sensitive to pivot.x & pivot.y
    let ma = rep_a.result.mean_moment_nm;
    let mb = rep_b.result.mean_moment_nm;
    let mx_rel = (ma[0] - mb[0]).abs() / ma[0].abs().max(1.0);
    let my_rel = (ma[1] - mb[1]).abs() / ma[1].abs().max(1.0);
    assert!(
        ma[0].abs() > 0.5 && ma[1].abs() > 1.0,
        "expected nonzero Mx/My from shifted pivot: ma={ma:?}"
    );
    assert!(
        mx_rel < 0.01 && my_rel < 0.01,
        "yaw180=true vlm_pivot moment mismatch: ma={ma:?} vs mb={mb:?} (mx_rel={mx_rel:.4}, my_rel={my_rel:.4})"
    );
    assert!(
        (rep_a.result.final_rpy_deg[1] - rep_b.result.final_rpy_deg[1]).abs() < 0.02
            && (rep_a.result.final_rpy_deg[0] - rep_b.result.final_rpy_deg[0]).abs() < 0.02,
        "yaw180=true attitude mismatch: a={:?} vs b={:?}",
        rep_a.result.final_rpy_deg,
        rep_b.result.final_rpy_deg
    );

    // 2. Auto transom gating: add a tiny submerged aft-facing triangle (area = 5e-5 m^2 <= 2.5e-4*L^2
    //    = 1e-3 m^2, depth = 0.05 m > 1e-6) onto the pointed Wigley stern so pack_surf_tris_from_mesh
    //    tags it with flags&2 and hyd.transomDepth > 0; has_transom must suppress false dry venting.
    let mut wigley_mesh = build_wigley_mesh(2.0, 0.2, 0.125, 0.125, 24, 10);
    wigley_mesh.tris.push([
        -1.0, -0.005, -0.05,
        -1.0, 0.0, -0.04,
        -1.0, 0.005, -0.05,
    ]);
    let packed_wig = pack_surf_tris_from_mesh(&wigley_mesh, false);
    assert!(
        packed_wig.iter().any(|t| (t.flags & 2) != 0),
        "test setup must contain at least one flags&2 submerged aft facet"
    );
    let wigley_brick = build_wigley_brick(2.0, 0.2, 0.125, 0.125);
    let wigley_tank = TankGridSpec::auto_for_brick(&wigley_brick, 8, 5, Some(1.0));
    let auto_cfg = CoupledSeakeepingConfig {
        speed: 2.0,
        dt: 0.02,
        steps: 1,
        transom_mode: TransomMode::Auto,
        ..CoupledSeakeepingConfig::default()
    };
    let heave_rigid = TdRigidSpec {
        dof_mask: 4,
        ..TdRigidSpec::default()
    };
    let (rep_wig, _) = cpl
        .rollout(
            &wigley_tank,
            &wigley_brick,
            Some(&wigley_mesh),
            None,
            &heave_rigid,
            &[],
            &auto_cfg,
        )
        .expect("wigley auto transom");
    assert!(
        rep_wig.diagnostics.last_dry_frac < 1.0e-6,
        "cruiser-stern Wigley should not trigger dry transom: dry_frac={}",
        rep_wig.diagnostics.last_dry_frac
    );
    let (rep_box, _) = cpl
        .rollout(
            &tank,
            &barge_brick,
            Some(&barge_mesh),
            None,
            &heave_rigid,
            &[],
            &auto_cfg,
        )
        .expect("barge auto transom");
    assert!(
        rep_box.diagnostics.last_dry_frac > 0.5,
        "high-speed box barge should trigger Doctors dry transom: dry_frac={}",
        rep_box.diagnostics.last_dry_frac
    );
}

#[test]
fn forward_steady_vlm_potential_split_hull_foil_and_2dof() {
    let rt_cpu = Runtime::new(Backend::Cpu).expect("cpu runtime");
    let fwd = HullwaveForwardSolver::new(&rt_cpu).expect("forward steady solver");

    let l = 2.0;
    let b = 0.20;
    let t = 0.125;
    let wigley_mesh = build_wigley_mesh(l, b, t, t, 24, 10);
    let wigley_brick = build_wigley_brick(l, b, t, t);
    let tank = TankGridSpec::auto_for_brick(&wigley_brick, 10, 5, Some(1.0));
    let u_test = 1.6;

    // 1. Bare hull steady M6 WLS solve with dynamic wetted-area ITTC-57 friction fallback (`wetted_area_m2: None`)
    let cfg_bare = ForwardSteadyConfig {
        steady: SteadyWaveConfig {
            speed: u_test,
            free_2dof: false,
            waterline_length_m: Some(l),
            wetted_area_m2: None,
            ..SteadyWaveConfig::default()
        },
        transom_mode: TransomMode::Auto,
        ..ForwardSteadyConfig::default()
    };
    let rep_bare = fwd
        .eval_steady(&tank, &wigley_brick, Some(&wigley_mesh), &cfg_bare)
        .expect("bare hull steady");
    assert!(!rep_bare.diagnostics.has_vlm);
    assert!(
        rep_bare.result.friction_drag_n > 0.5,
        "dynamic wettedArea fallback should compute positive ITTC-57 friction drag: {}",
        rep_bare.result.friction_drag_n
    );

    // 2. Submerged stern lifting hydrofoil (Hull Vane style) coupled via M7 steady potential split
    let foil = CoupledVlmFoilSpec::rectangular_wing(0.50, 0.12, -1.08, -0.22, 4.0, 2, 4, 6);
    let (rep_foil, field_foil) = fwd
        .eval_steady_with_foil_and_fields(
            &tank,
            &wigley_brick,
            Some(&wigley_mesh),
            Some(&foil),
            &cfg_bare,
        )
        .expect("hull+foil steady 0-DOF");
    assert!(rep_foil.diagnostics.has_vlm);
    assert!(
        rep_foil.diagnostics.rms_m < 2.0e-3 && rep_foil.diagnostics.rms_m.is_finite(),
        "hull+foil steady rms did not converge: {:?}",
        rep_foil.diagnostics
    );
    let ff = rep_foil.diagnostics.foil_force_n.expect("foil_force_n");
    let fm = rep_foil.diagnostics.foil_moment_nm.expect("foil_moment_nm");
    let upw = rep_foil.diagnostics.foil_mean_upwash_mps.expect("foil_mean_upwash_mps");
    assert!(
        ff[2] > 5.0 && ff[2].is_finite(),
        "expected significant positive foil lift at +4 deg: ff={ff:?}"
    );
    assert!(
        fm[1].is_finite() && upw.is_finite(),
        "expected finite foil moment & upwash: fm={fm:?}, upw={upw}"
    );
    // Foil lift at aft x = -1.08 m increases total Fz and adds bow-down (+My) pitching moment
    assert!(
        rep_foil.result.fz_n > rep_bare.result.fz_n + 3.0,
        "total Fz must include foil lift: foil={:.2} vs bare={:.2} (ff_z={:.2})",
        rep_foil.result.fz_n,
        rep_bare.result.fz_n,
        ff[2]
    );
    assert!(
        rep_foil.result.my_nm > rep_bare.result.my_nm + 1.0,
        "aft foil lift must shift total pitch moment bow-down (+My): foil={:.2} vs bare={:.2}",
        rep_foil.result.my_nm,
        rep_bare.result.my_nm
    );
    // Extracted regular 3D potential field must stay finite
    assert!(field_foil.phi_3d.iter().all(|v| v.is_finite()));

    // 3. Coupled 2-DOF free sinkage + trim equilibrium with active M7 steady VLM foil
    let cfg_2dof = ForwardSteadyConfig {
        steady: SteadyWaveConfig {
            free_2dof: true,
            ..cfg_bare.steady.clone()
        },
        ..cfg_bare.clone()
    };
    let rep_2dof = fwd
        .eval_steady_with_foil(
            &tank,
            &wigley_brick,
            Some(&wigley_mesh),
            Some(&foil),
            &cfg_2dof,
        )
        .expect("hull+foil steady 2-DOF");
    assert!(rep_2dof.diagnostics.has_vlm);
    let weight_n = rep_2dof.result.mass_kg * 9.81;
    let fz_imb = (rep_2dof.result.fz_n - weight_n).abs() / weight_n;
    let my_imb = rep_2dof.result.my_nm.abs() / (weight_n * l);
    assert!(
        fz_imb < 0.05 && my_imb < 0.02,
        "2-DOF hull+foil equilibrium imbalance: fz_imb={:.3}, my_imb={:.4} (diag={:?})",
        fz_imb,
        my_imb,
        rep_2dof.diagnostics
    );

    // 4. yaw180=true symmetry with nonzero pivot + trim/heel on symmetric box barge + VLM foil,
    //    plus friction opt-out (Some(0.0)) and cut-cell+foil guard checks
    let barge_mesh = MeshArtifact::unit_box(1.6, 0.32, 0.20);
    let barge_brick = build_box_brick(1.6, 0.32, 0.10, 0.10);
    let b_tank = TankGridSpec::auto_for_brick(&barge_brick, 8, 5, Some(1.0));
    let b_foil = CoupledVlmFoilSpec::rectangular_wing(0.50, 0.12, 0.0, -0.30, 5.0, 2, 4, 6);
    let cfg_ny = ForwardSteadyConfig {
        steady: SteadyWaveConfig {
            speed: 1.5,
            wetted_area_m2: Some(0.0),
            pose: HullPoseSpec {
                pivot: [0.20, 0.06, 0.0],
                trim_rad: 0.025,
                heel_rad: -0.018,
                yaw180: false,
                ..HullPoseSpec::default()
            },
            ..SteadyWaveConfig::default()
        },
        transom_mode: TransomMode::Wet,
        ..ForwardSteadyConfig::default()
    };
    let mut cfg_y180 = cfg_ny.clone();
    cfg_y180.steady.pose.pivot = [-0.20, -0.06, 0.0];
    cfg_y180.steady.pose.yaw180 = true;

    // Cut-cell-only solves (mesh: None or use_surface_forces: false) with a foil must be rejected
    assert!(
        fwd.eval_steady_with_foil(&b_tank, &barge_brick, None, Some(&b_foil), &cfg_ny)
            .is_err(),
        "expected Err when mesh is None with foil"
    );
    let mut cfg_nof = cfg_ny.clone();
    cfg_nof.use_surface_forces = false;
    assert!(
        fwd.eval_steady_with_foil(
            &b_tank,
            &barge_brick,
            Some(&barge_mesh),
            Some(&b_foil),
            &cfg_nof,
        )
        .is_err(),
        "expected Err when use_surface_forces=false with foil"
    );

    let rep_ny = fwd
        .eval_steady_with_foil(&b_tank, &barge_brick, Some(&barge_mesh), Some(&b_foil), &cfg_ny)
        .expect("steady vlm yaw180=false");
    let rep_y180 = fwd
        .eval_steady_with_foil(&b_tank, &barge_brick, Some(&barge_mesh), Some(&b_foil), &cfg_y180)
        .expect("steady vlm yaw180=true");
    assert_eq!(
        rep_ny.result.friction_drag_n, 0.0,
        "wetted_area_m2: Some(0.0) must disable ITTC-57 friction"
    );
    let ff_ny = rep_ny.diagnostics.foil_force_n.expect("ff_ny");
    let ff_y180 = rep_y180.diagnostics.foil_force_n.expect("ff_y180");
    let fm_ny = rep_ny.diagnostics.foil_moment_nm.expect("fm_ny");
    let fm_y180 = rep_y180.diagnostics.foil_moment_nm.expect("fm_y180");
    let lift_rel = (ff_ny[2] - ff_y180[2]).abs() / ff_ny[2].abs().max(1.0);
    let mx_rel = (fm_ny[0] - fm_y180[0]).abs() / fm_ny[0].abs().max(1.0);
    let my_foil_rel = (fm_ny[1] - fm_y180[1]).abs() / fm_ny[1].abs().max(1.0);
    let my_tot_rel =
        (rep_ny.result.my_nm - rep_y180.result.my_nm).abs() / rep_ny.result.my_nm.abs().max(1.0);
    assert!(
        fm_ny[0].abs() > 0.2 && fm_ny[1].abs() > 0.5,
        "expected nonzero foil Mx/My from shifted pivot: fm_ny={fm_ny:?}"
    );
    assert!(
        lift_rel < 5.0e-3 && mx_rel < 1.0e-2 && my_foil_rel < 1.0e-2 && my_tot_rel < 1.0e-2,
        "steady VLM yaw180 pivot/attitude mismatch: ff={ff_ny:?} vs {ff_y180:?}, fm={fm_ny:?} vs {fm_y180:?}, my_tot={:.3} vs {:.3}",
        rep_ny.result.my_nm,
        rep_y180.result.my_nm,
    );
}

#[test]
fn build_hstencil_d4_matches_uniform_and_annihilates_cubics_on_stretched_grid() {
    use lam_hullwave::grid::{build_hstencil, stretched_nodes};

    // 1. Uniform grid: exact parity with [1, -4, 6, -4, 1] / (12 * h)
    let h = 0.25;
    let xu: Vec<f64> = (0..9).map(|i| (i as f64) * h).collect();
    let (_, _, d4u) = build_hstencil(&xu);
    let expected = [
        1.0 / (12.0 * h),
        -4.0 / (12.0 * h),
        6.0 / (12.0 * h),
        -4.0 / (12.0 * h),
        1.0 / (12.0 * h),
    ];
    for (i, row) in d4u.iter().enumerate() {
        for m in 0..5 {
            assert!(
                (row[m] - expected[m]).abs() < 1e-11,
                "uniform d4 mismatch at i={i}, m={m}: got {}, expected {}",
                row[m],
                expected[m]
            );
        }
    }

    // 2. Stretched grid: exact annihilation of polynomials of degree 0..3 and exact 2*h^3 on degree 4
    let xs = stretched_nodes(-4.0, 4.0, 0.1, (-0.5, 0.5), 1.18);
    let n = xs.len();
    let (_, _, d4s) = build_hstencil(&xs);
    for i in 0..n {
        let mut pos = [0.0f64; 5];
        for (m, off) in [-2isize, -1, 0, 1, 2].into_iter().enumerate() {
            let j = (i as isize) + off;
            if j < 0 {
                let jm = ((-j) as usize).min(n - 1);
                pos[m] = 2.0 * xs[0] - xs[jm];
            } else if j >= n as isize {
                let jm = (2 * (n as isize - 1) - j).max(0) as usize;
                pos[m] = 2.0 * xs[n - 1] - xs[jm];
            } else {
                pos[m] = xs[j as usize];
            }
        }
        let h_loc = if i == 0 {
            xs[1] - xs[0]
        } else if i + 1 == n {
            xs[n - 1] - xs[n - 2]
        } else {
            0.5 * (xs[i + 1] - xs[i - 1])
        };
        for deg in 0..=3i32 {
            let s: f64 = (0..5)
                .map(|m| d4s[i][m] * (pos[m] - xs[i]).powi(deg))
                .sum();
            assert!(
                s.abs() < 1e-9 * h_loc.powi(deg - 1).max(1.0),
                "stretched d4 failed degree-{deg} annihilation at i={i}: {s}"
            );
        }
        let s4: f64 = (0..5)
            .map(|m| d4s[i][m] * (pos[m] - xs[i]).powi(4))
            .sum();
        let target4 = 2.0 * h_loc.powi(3);
        assert!(
            (s4 - target4).abs() < 1e-9 * target4,
            "stretched d4 failed degree-4 scaling at i={i}: got {s4}, expected {target4}"
        );
    }
}

#[test]
fn vlm_cutcell_interp_and_analytic_hessian_invariants() {
    use lam_hullwave::hullwave_vlm_gen as vlm;
    use lam_rt::{Backend, Runtime};

    let rt = Runtime::new(Backend::Cpu).expect("cpu runtime");
    let k = vlm::HullwaveVlmKernels::new(&rt).expect("init HullwaveVlmKernels");

    // 1. Cut-cell-masked sigma-grid velocity near inactive hull cells (native F32 production kernel).
    let x_g = vec![-0.4f32, -0.05, 0.25, 0.70];
    let y_g = vec![-0.5f32, 0.0, 0.5];
    let sig_g = vec![-1.0f32, -0.62, -0.22, 0.0];
    let (nx, ny, nz) = (x_g.len(), y_g.len(), sig_g.len());
    let nf = nx * ny;
    let n3 = nf * nz;
    let h_depth = 1.2f32;
    let g_exact = [1.7f64, -0.6, 0.9];

    let mut eta = vec![0.0f32; nf];
    let mut phi_r = vec![0.0f32; n3];
    let mut phi_top = vec![0.0f32; nf];
    let mut cut_data = vec![
        vlm::HwCutCellData_lay_F32 {
            cx: vlm::Complex { re: 0.0, im: 0.0 },
            cy: vlm::Complex { re: 0.0, im: 0.0 },
            cz: vlm::Complex { re: 0.0, im: 0.0 },
            cXs: 0.0,
            cYs: 0.0,
            dex: 0.0,
            act: 1.0,
            phiSdf: 0.1,
            hullS: vlm::Vec3 { x: 0.0, y: 0.0, z: 0.0 },
            hullXB: vlm::Vec3 { x: 0.0, y: 0.0, z: 0.0 },
            hullNB: vlm::Vec3 { x: 0.0, y: 0.0, z: 0.0 },
        };
        n3
    ];
    for ix in 0..nx {
        for iy in 0..ny {
            let ij = ix * ny + iy;
            let xf = x_g[ix] as f64;
            let yf = y_g[iy] as f64;
            let et = 0.03 * (2.0 * xf).sin() + 0.015 * yf;
            eta[ij] = et as f32;
            let d_col = et + h_depth as f64;
            phi_top[ij] = (g_exact[0] * xf + g_exact[1] * yf + g_exact[2] * et + 5.0) as f32;
            for iz in 0..nz {
                let z = -(h_depth as f64) + (sig_g[iz] as f64 + 1.0) * d_col;
                phi_r[ij * nz + iz] = (g_exact[0] * xf + g_exact[1] * yf + g_exact[2] * z + 5.0) as f32;
            }
        }
    }
    // Mark a solid hull corner inactive with phiR = 0, phiTop = 0.
    for &(bx, by, bz) in &[(1usize, 0usize, 2usize), (0, 0, 2), (0, 0, 3)] {
        let bidx = (bx * ny + by) * nz + bz;
        cut_data[bidx].act = 0.0;
        cut_data[bidx].phiSdf = -0.1;
        phi_r[bidx] = 0.0;
        if bz == nz - 1 {
            phi_top[bx * ny + by] = 0.0;
        }
    }

    let pts = vec![
        vlm::Vec3 { x: 0.35, y: 0.22, z: -0.20 },  // open fluid (fast path)
        vlm::Vec3 { x: 0.08, y: -0.15, z: -0.45 }, // adjacent to inactive (1,0,2)
        vlm::Vec3 { x: -0.15, y: -0.15, z: -0.10 }, // adjacent to inactive top (0,0,3)
    ];
    let bpts = rt.buffer_from_slice(&pts).unwrap();
    let bphi = rt.buffer_from_slice(&phi_r).unwrap();
    let btop = rt.buffer_from_slice(&phi_top).unwrap();
    let bcut = rt.buffer_from_slice(&cut_data).unwrap();
    let beta = rt.buffer_from_slice(&eta).unwrap();
    let bx = rt.buffer_from_slice(&x_g).unwrap();
    let by = rt.buffer_from_slice(&y_g).unwrap();
    let bsig = rt.buffer_from_slice(&sig_g).unwrap();
    let dims = vlm::Tuple2 {
        _1: nx as i32,
        _2: vlm::Tuple2_2 {
            _1: ny as i32,
            _2: nz as i32,
        },
    };

    let u_cut = k
        .hw_vlm_interp_grid_vel_cut_f32(&bpts, &bphi, &btop, 1, &bcut, &beta, &bx, &by, &bsig, h_depth, dims)
        .unwrap()
        .to_vec();

    // Cut-cell-masked 4x4 WLS recovers exact linear gradient everywhere to F32 precision.
    for (idx, u) in u_cut.iter().enumerate() {
        let err = ((u.x as f64 - g_exact[0]).powi(2)
            + (u.y as f64 - g_exact[1]).powi(2)
            + (u.z as f64 - g_exact[2]).powi(2))
        .sqrt();
        assert!(err < 1.0e-4, "cut-cell interp failed at pt[{idx}]: got ({}, {}, {}), err={err}", u.x, u.y, u.z);
    }

    // 1b. Thick planar half-space hull wall test (`jy <= 1` inactive on a 4x4x4 grid,
    //     query at `ty = 0.4 < 0.5` where a 3x3x3 nearest-node stencil would be rank-3,
    //     plus overhead hull bottom `jz >= 2` inactive with `tz = 0.7 > 0.5`).
    let y_g4 = vec![-0.6f32, -0.1, 0.4, 0.9];
    let ny4 = y_g4.len();
    let nf4 = nx * ny4;
    let n3_4 = nf4 * nz;
    let mut eta4 = vec![0.0f32; nf4];
    let mut phi4 = vec![0.0f32; n3_4];
    let mut top4 = vec![0.0f32; nf4];
    let mut cut4_y = vec![cut_data[0]; n3_4];
    let mut cut4_z = vec![cut_data[0]; n3_4];
    for ix in 0..nx {
        for iy in 0..ny4 {
            let ij = ix * ny4 + iy;
            let xf = x_g[ix] as f64;
            let yf = y_g4[iy] as f64;
            let et = 0.02 * (1.5 * xf).sin();
            eta4[ij] = et as f32;
            let d_col = et + h_depth as f64;
            top4[ij] = (g_exact[0] * xf + g_exact[1] * yf + g_exact[2] * et + 5.0) as f32;
            for iz in 0..nz {
                let z = -(h_depth as f64) + (sig_g[iz] as f64 + 1.0) * d_col;
                let idx = ij * nz + iz;
                phi4[idx] = (g_exact[0] * xf + g_exact[1] * yf + g_exact[2] * z + 5.0) as f32;
                cut4_y[idx].act = 1.0;
                cut4_y[idx].phiSdf = 0.1;
                cut4_z[idx].act = 1.0;
                cut4_z[idx].phiSdf = 0.1;
            }
        }
    }
    let mut phi4_y = phi4.clone();
    let mut top4_y = top4.clone();
    let mut phi4_z = phi4.clone();
    let mut top4_z = top4.clone();
    for ix in 0..nx {
        for iy in 0..ny4 {
            for iz in 0..nz {
                let idx = (ix * ny4 + iy) * nz + iz;
                if iy <= 1 {
                    cut4_y[idx].act = 0.0;
                    cut4_y[idx].phiSdf = -0.1;
                    phi4_y[idx] = 0.0;
                    if iz == nz - 1 {
                        top4_y[ix * ny4 + iy] = 0.0;
                    }
                }
                if iz >= 2 {
                    cut4_z[idx].act = 0.0;
                    cut4_z[idx].phiSdf = -0.1;
                    phi4_z[idx] = 0.0;
                    if iz == nz - 1 {
                        top4_z[ix * ny4 + iy] = 0.0;
                    }
                }
            }
        }
    }
    let dims4 = vlm::Tuple2 {
        _1: nx as i32,
        _2: vlm::Tuple2_2 {
            _1: ny4 as i32,
            _2: nz as i32,
        },
    };
    let beta4 = rt.buffer_from_slice(&eta4).unwrap();
    let by4 = rt.buffer_from_slice(&y_g4).unwrap();
    // Query in cut cell iy=1..2 at ty=0.4 (y = -0.1 + 0.4*0.5 = 0.10)
    let p_wall_y = rt.buffer_from_slice(&[vlm::Vec3 { x: 0.10, y: 0.10, z: -0.45 }]).unwrap();
    let u_wall_y = k
        .hw_vlm_interp_grid_vel_cut_f32(
            &p_wall_y,
            &rt.buffer_from_slice(&phi4_y).unwrap(),
            &rt.buffer_from_slice(&top4_y).unwrap(),
            1,
            &rt.buffer_from_slice(&cut4_y).unwrap(),
            &beta4,
            &bx,
            &by4,
            &bsig,
            h_depth,
            dims4,
        )
        .unwrap()
        .to_vec()[0];
    let err_wy = ((u_wall_y.x as f64 - g_exact[0]).powi(2)
        + (u_wall_y.y as f64 - g_exact[1]).powi(2)
        + (u_wall_y.z as f64 - g_exact[2]).powi(2))
    .sqrt();
    assert!(err_wy < 1.0e-4, "planar y-wall cut-cell interp failed (ty=0.4): err={err_wy}, u={u_wall_y:?}");

    // Query in cut cell iz=1..2 at tz~0.75 (below inactive hull bottom jz>=2)
    let p_wall_z = rt.buffer_from_slice(&[vlm::Vec3 { x: 0.10, y: 0.15, z: -0.38 }]).unwrap();
    let u_wall_z = k
        .hw_vlm_interp_grid_vel_cut_f32(
            &p_wall_z,
            &rt.buffer_from_slice(&phi4_z).unwrap(),
            &rt.buffer_from_slice(&top4_z).unwrap(),
            0, // also exercises useTop == 0 path
            &rt.buffer_from_slice(&cut4_z).unwrap(),
            &beta4,
            &bx,
            &by4,
            &bsig,
            h_depth,
            dims4,
        )
        .unwrap()
        .to_vec()[0];
    let err_wz = ((u_wall_z.x as f64 - g_exact[0]).powi(2)
        + (u_wall_z.y as f64 - g_exact[1]).powi(2)
        + (u_wall_z.z as f64 - g_exact[2]).powi(2))
    .sqrt();
    assert!(err_wz < 1.0e-4, "planar z-wall cut-cell interp failed (tz>0.5): err={err_wz}, u={u_wall_z:?}");

    // 2. Analytic VLM Hessian H_v vs central finite differences & tracelessness,
    //    exercising BOTH direct (`pts.size < 8`) and edge-deduplicated (`pts.size >= 8`) paths
    //    with 2 spanwise-adjacent panels sharing an interior edge.
    let wp = vec![
        vlm::HwVlmWorldPanel_lay_F32 {
            p0: vlm::Vec3 { x: 0.0, y: 0.4, z: -0.30 },
            p1: vlm::Vec3 { x: 0.0, y: 0.0, z: -0.31 },
            p2: vlm::Vec3 { x: -0.20, y: 0.0, z: -0.34 },
            p3: vlm::Vec3 { x: -0.20, y: 0.4, z: -0.33 },
            xc: vlm::Vec3 { x: -0.15, y: 0.2, z: -0.32 },
            n: vlm::Vec3 { x: 0.1, y: 0.0, z: 0.9949874 },
            area: 0.08,
            coreEps: 1.0e-4,
            upIdx: -1,
            isTe: 1,
            spanIdx: 0,
        },
        vlm::HwVlmWorldPanel_lay_F32 {
            p0: vlm::Vec3 { x: 0.0, y: 0.0, z: -0.31 },
            p1: vlm::Vec3 { x: 0.0, y: -0.4, z: -0.32 },
            p2: vlm::Vec3 { x: -0.20, y: -0.4, z: -0.35 },
            p3: vlm::Vec3 { x: -0.20, y: 0.0, z: -0.34 },
            xc: vlm::Vec3 { x: -0.15, y: -0.2, z: -0.33 },
            n: vlm::Vec3 { x: 0.1, y: 0.0, z: 0.9949874 },
            area: 0.08,
            coreEps: 1.0e-4,
            upIdx: -1,
            isTe: 1,
            spanIdx: 1,
        },
    ];
    let gam = vec![0.42f32, 0.31];
    let wk = vec![
        vlm::HwVlmRing_lay_F32 {
            p0: vlm::Vec3 { x: -0.20, y: 0.4, z: -0.33 },
            p1: vlm::Vec3 { x: -0.20, y: 0.0, z: -0.34 },
            p2: vlm::Vec3 { x: -1.20, y: 0.0, z: -0.34 },
            p3: vlm::Vec3 { x: -1.20, y: 0.4, z: -0.33 },
            gamma: 0.42,
            coreEps: 1.0e-4,
        },
        vlm::HwVlmRing_lay_F32 {
            p0: vlm::Vec3 { x: -0.20, y: 0.0, z: -0.34 },
            p1: vlm::Vec3 { x: -0.20, y: -0.4, z: -0.35 },
            p2: vlm::Vec3 { x: -1.20, y: -0.4, z: -0.35 },
            p3: vlm::Vec3 { x: -1.20, y: 0.0, z: -0.34 },
            gamma: 0.31,
            coreEps: 1.0e-4,
        },
    ];
    let q0 = vlm::Vec3 { x: 0.18, y: -0.12, z: -0.05 };
    let eps = 1.0e-3f32;
    let q_batch = vec![
        q0,
        vlm::Vec3 { x: q0.x + eps, y: q0.y, z: q0.z },
        vlm::Vec3 { x: q0.x - eps, y: q0.y, z: q0.z },
        vlm::Vec3 { x: q0.x, y: q0.y + eps, z: q0.z },
        vlm::Vec3 { x: q0.x, y: q0.y - eps, z: q0.z },
        vlm::Vec3 { x: q0.x, y: q0.y, z: q0.z + eps },
        vlm::Vec3 { x: q0.x, y: q0.y, z: q0.z - eps },
        vlm::Vec3 { x: 0.25, y: 0.15, z: -0.10 }, // 8th point triggers useDedup = true!
    ];
    let bwp = rt.buffer_from_slice(&wp).unwrap();
    let bgam = rt.buffer_from_slice(&gam).unwrap();
    let bwk = rt.buffer_from_slice(&wk).unwrap();
    let bq0 = rt.buffer_from_slice(&[q0]).unwrap();
    let bqb = rt.buffer_from_slice(&q_batch).unwrap();

    let fg_direct = k.hw_vlm_eval_points_grad_f32(&bwp, &bgam, &bwk, &bq0).unwrap().to_vec()[0];
    let fb = k.hw_vlm_eval_points_grad_f32(&bwp, &bgam, &bwk, &bqb).unwrap().to_vec();
    let fg_dedup = fb[0];

    // Direct vs edge-deduplicated paths must agree to F32 precision!
    assert!((fg_direct.phi - fg_dedup.phi).abs() < 1.0e-6);
    assert!((fg_direct.vel.x - fg_dedup.vel.x).abs() < 1.0e-6);
    assert!((fg_direct.hessDiag.x - fg_dedup.hessDiag.x).abs() < 1.0e-5);
    assert!((fg_direct.hessOff.x - fg_dedup.hessOff.x).abs() < 1.0e-5);

    let fg = fg_dedup;
    assert!((fg.hessDiag.x + fg.hessDiag.y + fg.hessDiag.z).abs() < 1.0e-5);

    let inv_2e = 1.0 / (2.0 * eps as f64);
    let dux_dx = (fb[1].vel.x as f64 - fb[2].vel.x as f64) * inv_2e;
    let duy_dy = (fb[3].vel.y as f64 - fb[4].vel.y as f64) * inv_2e;
    let duz_dz = (fb[5].vel.z as f64 - fb[6].vel.z as f64) * inv_2e;
    let hxy_fd = 0.5 * ((fb[3].vel.x as f64 - fb[4].vel.x as f64) + (fb[1].vel.y as f64 - fb[2].vel.y as f64)) * inv_2e;
    let hxz_fd = 0.5 * ((fb[5].vel.x as f64 - fb[6].vel.x as f64) + (fb[1].vel.z as f64 - fb[2].vel.z as f64)) * inv_2e;
    let hyz_fd = 0.5 * ((fb[5].vel.y as f64 - fb[6].vel.y as f64) + (fb[3].vel.z as f64 - fb[4].vel.z as f64)) * inv_2e;

    let max_h_err = [
        (fg.hessDiag.x as f64 - dux_dx).abs(),
        (fg.hessDiag.y as f64 - duy_dy).abs(),
        (fg.hessDiag.z as f64 - duz_dz).abs(),
        (fg.hessOff.x as f64 - hxy_fd).abs(),
        (fg.hessOff.y as f64 - hxz_fd).abs(),
        (fg.hessOff.z as f64 - hyz_fd).abs(),
    ]
    .into_iter()
    .fold(0.0f64, f64::max);
    assert!(max_h_err < 1.0e-3, "analytic VLM Hessian FD mismatch: max_err={max_h_err}");
}

#[test]
fn roll_damping_ledger_jonswap_and_brick_helpers() {
    use lam_hullwave::{
        JonswapDiscretization, JonswapSeaSpec, RollDampingParams, RollForceLedger,
        VerticalForceLedger, bake_analytic_sphere_brick, compute_hull_roll_damping,
        extract_offset_mesh_from_brick, extract_sections_from_mesh, make_sphere_mesh,
        radial_sponge, scale_recenter_flip_x_brick, synthesize_jonswap_td_waves,
    };

    // 1. Force-ownership ledgers reject double-counting B_W and VOF layering
    assert!(RollForceLedger::default().validate().is_ok());
    assert!(RollForceLedger::new("potential_flow", "ikeda_kato", true).validate().is_err());
    assert!(RollForceLedger::new("vof", "ikeda_kato", false).validate().is_err());
    assert!(RollForceLedger::new("empirical", "ikeda_kato", true).validate().is_ok());
    assert!(VerticalForceLedger::default().validate().is_ok());
    assert!(
        VerticalForceLedger {
            wave_radiation_owner: "potential_flow".into(),
            viscous_vertical_owner: "cross_flow_eddy".into(),
            include_wave_term: true,
        }
        .validate()
        .is_err()
    );

    // 2. Kato/Ikeda bare-hull + bilge-keel + forward-speed damping on Wigley mesh
    let wig = MeshArtifact::from_tris_f64(
        "wigley_rd",
        &MeshArtifact::wigley_tris_f64(3.0, 0.3, 0.1875, 0.15, 48, 16),
    );
    let secs = extract_sections_from_mesh(&wig, 61, 0.0);
    assert!(secs.len() >= 55);
    let base = RollDampingParams {
        rho: 1000.0,
        nu: 1.004e-6,
        omega: 4.0,
        lpp: 3.0,
        beam: 0.3,
        draft: 0.1875,
        cb: 0.444,
        cm: 0.667,
        og: 0.0,
        s_wet: None,
        sections: Some(&secs),
        u_fwd: 0.0,
        b_bk: 0.0,
        l_bk: 0.0,
        sigma_bk: None,
        phi_ref: 10.0_f64.to_radians(),
        ledger: RollForceLedger::default(),
    };
    let (bl0, bq0, brk0) = compute_hull_roll_damping(&base).unwrap();
    assert!(bl0 > 0.0 && bq0 >= 0.0 && brk0.b_l == 0.0);
    let mut with_bk = base.clone();
    with_bk.b_bk = 0.015;
    with_bk.l_bk = 1.0;
    let (bl_bk, bq_bk, _) = compute_hull_roll_damping(&with_bk).unwrap();
    assert!(bl_bk > bl0 && bq_bk > bq0);
    let mut adv = with_bk.clone();
    adv.u_fwd = 1.0;
    let (bl_u, _, brk_u) = compute_hull_roll_damping(&adv).unwrap();
    assert!(brk_u.b_l > 0.0 && brk_u.b_bk_lift > 0.0 && bl_u > bl_bk);

    // 3. Equal-energy & jittered JONSWAP wave synthesis
    let eq = synthesize_jonswap_td_waves(&JonswapSeaSpec {
        hs: 0.0418,
        tp: 1.471,
        gamma: 3.3,
        beta_deg: 65.0,
        h_depth: 1.6,
        k_comp: 24,
        seed: 7,
        discretization: JonswapDiscretization::EqualEnergy,
        ..JonswapSeaSpec::default()
    })
    .unwrap();
    assert_eq!(eq.waves.len(), 24);
    assert!((eq.hs_discrete - 0.0418).abs() / 0.0418 < 1.0e-12);
    assert!(eq.peak_dw_over_fwhm.unwrap() < 0.25);

    // 4. Radial sponge smoothstep bounds & empty-slice guard
    let nu = radial_sponge(&[-2.0, 0.0, 2.0], &[0.0], 1.0, 2.0, 5.0);
    assert!((nu[0] - 5.0).abs() < 1.0e-12);
    assert!(nu[1].abs() < 1.0e-12);
    assert!((nu[2] - 5.0).abs() < 1.0e-12);
    assert!(lam_hullwave::grid::smoothstep_relaxation_coeff(&[], &[0.0], 5.0, 1.0, 1.0, 1.0, 1.0).is_empty());
    assert!(radial_sponge(&[], &[0.0], 1.0, 2.0, 5.0).is_empty());

    // 4b. Golden Python (`scripts/roll_damping.py`) parity spot checks & invalid-input rejection
    let (bl_g, bq_g, bd_g) = compute_hull_roll_damping(&RollDampingParams {
        rho: 1000.0,
        nu: 1.004e-6,
        omega: 3.8,
        lpp: 3.048,
        beam: 0.409,
        draft: 0.132,
        cb: 0.506,
        cm: 0.82,
        og: 0.0,
        s_wet: Some(1.459),
        sections: None,
        u_fwd: 0.75,
        b_bk: 0.010,
        l_bk: 0.914,
        sigma_bk: None,
        phi_ref: 10.0_f64.to_radians(),
        ledger: RollForceLedger::default(),
    })
    .unwrap();
    assert!((bl_g - 0.2615583741228545).abs() < 1.0e-10, "bl_g={bl_g}");
    assert!((bq_g - 0.2687442922281468).abs() < 1.0e-10, "bq_g={bq_g}");
    assert!((bd_g.b_f - 0.0493703662118033).abs() < 1.0e-10);
    assert!((bd_g.b_e2 - 0.027681949221484255).abs() < 1.0e-10);
    assert!((bd_g.b_l - 0.10729960419853041).abs() < 1.0e-10);
    assert!((bd_g.b_bk_lin - 0.09635561647503912).abs() < 1.0e-10);
    assert!((bd_g.b_bk_quad - 0.24106234300666254).abs() < 1.0e-10);
    assert!((bd_g.b_bk_lift - 0.008532787237481661).abs() < 1.0e-10);
    assert!(synthesize_jonswap_td_waves(&JonswapSeaSpec {
        h_depth: -1.0,
        ..JonswapSeaSpec::default()
    })
    .is_err());
    assert!(synthesize_jonswap_td_waves(&JonswapSeaSpec {
        w_lo_over_wp: 2.0,
        w_hi_over_wp: 1.0,
        ..JonswapSeaSpec::default()
    })
    .is_err());
    assert!(synthesize_jonswap_td_waves(&JonswapSeaSpec {
        spread_s: Some(-2.0),
        ..JonswapSeaSpec::default()
    })
    .is_err());
    // Paired long-crested vs short-crested cos-2s spreading must preserve exact (amp, wavelength, phase)
    let sea_lc = synthesize_jonswap_td_waves(&JonswapSeaSpec {
        hs: 0.055,
        tp: 1.55,
        gamma: 3.3,
        beta_deg: 150.0,
        h_depth: 2.0,
        k_comp: 24,
        w_lo_over_wp: 0.72,
        w_hi_over_wp: 1.65,
        seed: 5415,
        discretization: JonswapDiscretization::Jittered,
        spread_s: None,
    })
    .unwrap();
    let sea_sc = synthesize_jonswap_td_waves(&JonswapSeaSpec {
        hs: 0.055,
        tp: 1.55,
        gamma: 3.3,
        beta_deg: 150.0,
        h_depth: 2.0,
        k_comp: 24,
        w_lo_over_wp: 0.72,
        w_hi_over_wp: 1.65,
        seed: 5415,
        discretization: JonswapDiscretization::Jittered,
        spread_s: Some(4.0),
    })
    .unwrap();
    assert_eq!(sea_lc.waves.len(), sea_sc.waves.len());
    let mut h_min = f64::INFINITY;
    let mut h_max = f64::NEG_INFINITY;
    for (a, b) in sea_lc.waves.iter().zip(sea_sc.waves.iter()) {
        assert!((a.amp_m - b.amp_m).abs() < 1.0e-15);
        assert!((a.wavelength_m - b.wavelength_m).abs() < 1.0e-15);
        assert!((a.phase_rad - b.phase_rad).abs() < 1.0e-15);
        h_min = h_min.min(b.heading_deg);
        h_max = h_max.max(b.heading_deg);
    }
    assert!(
        h_max - h_min > 25.0 && h_min > 150.0 - 180.0 && h_max < 150.0 + 180.0,
        "unexpected cos-2s heading spread [{h_min}, {h_max}]"
    );

    // 5. Analytic sphere brick, non-block-aligned zero-padded scale/flip-X, mesh extraction & hydrostatics
    let mut b = bake_analytic_sphere_brick(0.25, 0.015);
    // Deliberately make `bx_old = bdx - 1` active AND zero-pad its trailing `px > nx + 1` slices
    // (matching `hull_sdf_baker.py:614-621` on `dsyhs_sysser01/16` and `dtmb5415`).
    assert_ne!(b.meta.dims[0] % b.meta.block_size, 0, "expected non-block-aligned dims[0]");
    {
        let [nx, _ny, _nz] = b.meta.dims;
        let [bdx, bdy, bdz] = b.meta.block_dims;
        let bs = b.meta.block_size;
        let be = bs + 2;
        let blk_len = be * be * be;
        let bx_last = bdx - 1;
        // Force at least one active block in the last X-slab with zero-padded trailing slices
        let mut last_slab_active = 0usize;
        for by in 0..bdy {
            for bz in 0..bdz {
                let s = b.slots[(bx_last * bdy + by) * bdz + bz];
                if s >= 0 {
                    last_slab_active += 1;
                    let base = (s as usize) * blk_len;
                    for lx in 0..be {
                        if bx_last * bs + lx > nx + 1 {
                            for ly in 0..be {
                                for lz in 0..be {
                                    b.pool[base + (lx * be + ly) * be + lz] = 0.0;
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(last_slab_active > 0, "sphere brick should have active blocks in last X-slab");
    }
    assert!(b.sample_phi([0.0, 0.0, 0.0]) < -0.20);
    assert!(b.sample_phi([0.25, 0.0, 0.0]).abs() < 1.0e-3);
    assert!((b.sample_phi([0.22, 0.0, 0.0]) - (-0.03)).abs() < 1.0e-3);

    let b2 = scale_recenter_flip_x_brick(&b, 2.0, true).unwrap();
    b2.validate().unwrap();
    assert_eq!(b2.meta.dims[0], b.meta.dims[0], "flip_x must preserve exact dims[0]");
    assert!(b2.sample_phi([0.0, 0.0, 0.0]) < -0.40);
    assert!(b2.sample_phi([0.50, 0.0, 0.0]).abs() < 2.0e-3);
    assert!((b2.sample_phi([-0.44, 0.0, 0.0]) - (-0.06)).abs() < 2.0e-3);
    // Verify ZERO phantom solid points behind the stern (`x < -0.52` must stay strictly positive!)
    for &x_test in &[-0.60, -0.58, -0.56, -0.54, -0.52] {
        let p = b2.sample_phi([x_test, 0.0, 0.0]);
        let p_exact = x_test.abs() - 0.50;
        assert!(
            p > 0.0 && (p - p_exact).abs() < 5.0e-3,
            "phantom solid or stern distortion at x={x_test}: phi={p} vs exact={p_exact}"
        );
    }
    let m_ext2 = extract_offset_mesh_from_brick("sph_ext_flipped", &b2, 24, 16).unwrap();
    let ext2_audit = m_ext2.audit();
    assert!(
        (ext2_audit.bbox_min[0] - (-0.50)).abs() < 0.02
            && (ext2_audit.bbox_max[0] - 0.50).abs() < 0.02,
        "flipped brick extracted mesh x-bounds should match +-0.50 (no phantom stern slab), got [{}, {}]",
        ext2_audit.bbox_min[0],
        ext2_audit.bbox_max[0]
    );
    assert!(extract_offset_mesh_from_brick("bad", &b, 0, 16).is_err());

    let b_res = lam_hullwave::resample_two_level_brick(&b2, 0.04, 2).unwrap();
    b_res.validate().unwrap();
    assert!((b_res.meta.spacing[0] - 0.04).abs() < 1.0e-12);
    assert!((b_res.meta.coarse.spacing[0] - 0.08).abs() < 1.0e-12);
    assert!(b_res.sample_phi([0.0, 0.0, 0.0]) < -0.35);
    for pt in [
        [0.50, 0.0, 0.0],
        [-0.44, 0.0, 0.0],
        [0.0, 0.35, -0.20],
        [-0.58, 0.0, 0.0],
    ] {
        let p_ref = b2.sample_phi(pt);
        let p_got = b_res.sample_phi(pt);
        assert!(
            (p_got - p_ref).abs() < 6.0e-3,
            "resampled brick mismatch at {pt:?}: got={p_got} ref={p_ref}"
        );
    }
    assert!(lam_hullwave::resample_two_level_brick(&b2, 0.0, 2).is_err());
    assert!(lam_hullwave::resample_two_level_brick(&b2, 1.0e-12, 2).is_err());
    assert!(lam_hullwave::resample_two_level_brick(&b2, 0.04, 0).is_err());
    // Empty-band brick (all phi > band) must preserve active_blocks == 0 and fall back cleanly to coarse
    let mut b_far = b2.clone();
    for v in &mut b_far.pool {
        *v = 5.0;
    }
    for v in &mut b_far.coarse {
        *v = 5.0;
    }
    let b_far_res = lam_hullwave::resample_two_level_brick(&b_far, 0.04, 2).unwrap();
    b_far_res.validate().unwrap();
    assert_eq!(b_far_res.meta.active_blocks, 0);
    assert!(b_far_res.slots.iter().all(|&s| s == -1));
    assert!(
        (b_far_res.sample_phi([0.0, 0.0, 0.0]) - 5.0).abs() < 1.0e-3,
        "empty-band resampled brick must sample coarse grid (got {})",
        b_far_res.sample_phi([0.0, 0.0, 0.0])
    );

    let m_ext = extract_offset_mesh_from_brick("sph_ext", &b, 24, 16).unwrap();
    assert!(!m_ext.tris.is_empty());
    let ext_audit = m_ext.audit();
    assert!(
        ext_audit.enclosed_volume > 0.05,
        "extracted sphere mesh must have positive outward volume, got {}",
        ext_audit.enclosed_volume
    );
    assert!(
        (ext_audit.bbox_min[2] - (-0.25)).abs() < 0.01
            && (ext_audit.bbox_max[2] - 0.25).abs() < 0.01,
        "extracted sphere mesh z-bounds should tightly match +-0.25, got [{}, {}]",
        ext_audit.bbox_min[2],
        ext_audit.bbox_max[2]
    );

    let rt = Runtime::new(Backend::Cpu).unwrap();
    let solver = HullwaveCoupledSolver::new(&rt).unwrap();
    let sph = make_sphere_mesh(0.25, 20, 40);
    let hyd = solver
        .calm_water_mesh_hydrostatics(&sph, false, [0.0; 3], [0.0; 3], [1.0, 0.0, 0.0, 0.0], 1000.0, 9.81)
        .unwrap();
    let v_exact = (2.0 / 3.0) * std::f64::consts::PI * 0.25_f64.powi(3);
    assert!(
        (hyd.volume_m3 - v_exact).abs() / v_exact < 0.02,
        "hemisphere volume={} vs exact={v_exact}",
        hyd.volume_m3
    );

    // 6. Configurable transom normal threshold & coupled config validation
    let sloped_stern = MeshArtifact {
        name: "sloped_stern".to_string(),
        tris: vec![
            // Bow face at x = +1.0: outward normal (+1, 0, 0)
            [1.0, 0.0, 0.0, 1.0, 0.1, 0.0, 1.0, 0.0, 0.1],
            // 45-deg sloped aft face near x = -1.0: outward normal (-0.707, 0, -0.707)
            [-1.0, 0.0, 0.0, -1.0, 0.1, 0.0, -0.99, 0.0, -0.01],
            // Vertical aft face at x = -1.0: outward normal (-1, 0, 0)
            [-1.0, 0.0, -0.1, -1.0, 0.1, -0.1, -1.0, 0.0, -0.2],
        ],
    };
    let tris_050 = pack_surf_tris_from_mesh_with_thresh(&sloped_stern, false, 0.50);
    let tris_085 = pack_surf_tris_from_mesh_with_thresh(&sloped_stern, false, 0.85);
    assert_eq!(tris_050.len(), 3);
    assert_eq!(tris_085.len(), 3);
    assert_eq!(tris_050[0].flags & 2, 0, "bow tri must not be tagged transom");
    assert_ne!(
        tris_050[1].flags & 2,
        0,
        "45-deg sloped stern (|nx|=0.707) must be tagged transom at thresh=0.50"
    );
    assert_eq!(
        tris_085[1].flags & 2,
        0,
        "45-deg sloped cruiser stern (|nx|=0.707) must NOT be tagged transom at thresh=0.85"
    );
    assert_ne!(
        tris_050[2].flags & 2,
        0,
        "vertical transom (|nx|=1.0) must be tagged transom at thresh=0.50"
    );
    assert_ne!(
        tris_085[2].flags & 2,
        0,
        "vertical transom (|nx|=1.0) must be tagged transom at thresh=0.85"
    );

    let tank_tiny = TankGridSpec::uniform(-1.0, 1.0, 5, -1.0, 1.0, 5, 5, 1.0, 0.5);
    let rigid_tiny = TdRigidSpec::default();
    for bad_cfg in [
        CoupledSeakeepingConfig {
            speed_ramp_t: -0.1,
            ..CoupledSeakeepingConfig::default()
        },
        CoupledSeakeepingConfig {
            transom_nx_thresh: 0.0,
            ..CoupledSeakeepingConfig::default()
        },
        CoupledSeakeepingConfig {
            transom_nx_thresh: 1.1,
            ..CoupledSeakeepingConfig::default()
        },
    ] {
        assert!(
            solver
                .rollout(&tank_tiny, &b, None, None, &rigid_tiny, &[], &bad_cfg)
                .is_err(),
            "invalid CoupledSeakeepingConfig should be rejected: {bad_cfg:?}"
        );
    }

    // Positive-path cosine speed ramp: step 0 evaluates exact per-stage kinematics at t0 + dt/2, t0 + dt
    let tank_ramp = TankGridSpec::uniform(-1.2, 1.2, 9, -1.2, 1.2, 9, 5, 1.0, 0.5);
    let ramp_cfg = CoupledSeakeepingConfig {
        speed: 0.8,
        speed_ramp_t: 0.10,
        dt: 0.02,
        steps: 3,
        rtol: 1.0e-5,
        max_pcg_it: 40,
        use_surface_wls: false,
        ..CoupledSeakeepingConfig::default()
    };
    let (ramp_rep, ramp_tbl) = solver
        .rollout(&tank_ramp, &b2, None, None, &rigid_tiny, &[], &ramp_cfg)
        .expect("positive-path cosine speed ramp rollout");
    assert_eq!(ramp_tbl.rows.len(), 3);
    assert!(ramp_rep.result.mean_surge_resistance_n.is_finite());
    // Stage 4 of step 0 is at t = dt = 0.02 s where u_dot > 0, producing nonzero surge inertial load
    assert!(
        ramp_tbl.rows[0][7].abs() > 1.0e-3,
        "step 0 with cosine speed_ramp_t should evaluate nonzero stage-4 u_dot force (got fx={})",
        ramp_tbl.rows[0][7]
    );
}

#[test]
fn steady_grid_builders_form_factor_and_offset_hull_baker() {
    // 1. Face-aligned Wigley grid puts x=+-1.0 and y=0.0 strictly on cell faces (no node on y=0).
    let (xw, yw, sigw, hw) = build_wigley_grid_face_aligned(0.04);
    assert!(xw.len() > 90 && yw.len() > 40 && sigw.len() > 12);
    assert!((hw - 0.8).abs() < 1e-12);
    assert!(yw.iter().all(|&y| y.abs() > 1e-6), "no node on y=0 symmetry plane");
    assert!((*xw.first().unwrap() + 4.5).abs() < 1e-12);
    assert!((*xw.last().unwrap() - 2.6).abs() < 1e-12);

    // 2. Scaled isotropic grid scales length & deepens tank smoothly for high Froude numbers.
    let gs_low = build_scaled_isotropic_grid(4.0, 0.02, 0.40, Some(0.25));
    let gs_high = build_scaled_isotropic_grid(4.0, 0.02, 0.40, Some(0.70));
    assert!((gs_low.h_depth - 1.6).abs() < 1e-9);
    assert!(gs_high.h_depth > gs_low.h_depth * 2.0, "high Fn deepens tank");

    // 3. Catamaran grid keeps symmetry planes y=0 and y=+-demihull_offset strictly off nodes.
    let gc = build_catamaran_grid(1.6, 0.24, 0.144, 0.02, 0.40, Some(0.50));
    assert!(gc.y.iter().all(|&y| y.abs() > 1e-6));
    assert!(*gc.y.last().unwrap() > 0.24 + 1.6);

    // 4. ITTC-78 form factor 1+k (Holtrop & Mennen monohull + Insel & Molland catamaran).
    let k_mono = ittc78_form_factor_1pk(4.0, 0.533, 0.213, 0.227, 1, None);
    assert!((k_mono - 1.15).abs() < 0.15, "monohull 1+k={k_mono}");
    let k_cat = ittc78_form_factor_1pk(1.6, 0.144, 0.08, 0.0164, 2, Some(0.30));
    assert!(k_cat > 1.2 && k_cat < 1.8, "catamaran 1+k={k_cat}");

    // 5. Pure-Rust offset table baker + extraction round-trip on analytical Wigley hull.
    let l = 2.0f64;
    let b = 0.2f64;
    let t = 0.125f64;
    let nx = 21usize;
    let nz = 11usize;
    let xs: Vec<f64> = (0..nx)
        .map(|i| -0.5 * l + l * (i as f64) / ((nx - 1) as f64))
        .collect();
    let zs: Vec<f64> = (0..nz)
        .map(|k| -t + (t + 0.05) * (k as f64) / ((nz - 1) as f64))
        .collect();
    let mut half_beams = vec![0.0f64; nx * nz];
    for (i, &x) in xs.iter().enumerate() {
        let u = (2.0 * x / l).clamp(-1.0, 1.0);
        let fx = (1.0 - u * u).max(0.0);
        for (k, &z) in zs.iter().enumerate() {
            let v = (z.min(0.0) / t).clamp(-1.0, 0.0);
            let fz = (1.0 - v * v).max(0.0);
            half_beams[i * nz + k] = 0.5 * b * fx * fz;
        }
    }
    let mesh = offset_table_to_mesh("wigley_unit", &xs, &zs, &half_beams, None).unwrap();
    assert!(!mesh.tris.is_empty());
    let brick = bake_offset_hull_brick(&xs, &zs, &half_beams, 0.02, 2).unwrap();
    // Centerline interior point must be strictly negative (no y=0 winding-number sign flip!)
    let phi_in = brick.sample_phi([0.0, 0.0, -0.05]);
    assert!(
        phi_in < -0.04,
        "interior centerline SDF should be negative, got {phi_in}"
    );
    // Exterior point outside beam must be positive
    let phi_out = brick.sample_phi([0.0, 0.25, -0.05]);
    assert!(
        phi_out > 0.10,
        "exterior SDF should be positive, got {phi_out}"
    );
    // Reject invalid inputs cleanly
    assert!(bake_offset_hull_brick(&xs, &zs, &half_beams, 0.0, 2).is_err());
    assert!(bake_offset_hull_brick(&xs, &zs, &half_beams, 0.02, 0).is_err());

    // Extract offset table back from baked brick and verify midship beam matches within 5 mm.
    let (ex_x, ex_z, ex_hb) = extract_offset_table_from_brick(&brick, 11, 15).unwrap();
    assert_eq!(ex_x.len(), 11);
    let k_wl = ex_z
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
        .unwrap()
        .0;
    let hb_mid = ex_hb[5 * ex_z.len() + k_wl];
    assert!(
        (hb_mid - 0.5 * b).abs() < 0.005,
        "extracted midship half-beam {hb_mid} vs expected {}",
        0.5 * b
    );

    // 6. Verify TransomMode::Auto propagates sep_frac=1.0 to hw_surf_forces even when
    //    `has_transom == false` (cruiser-stern hull), while TransomMode::Wet sets (0.0, 0.0).
    let rt = Runtime::new(Backend::Cpu).expect("cpu runtime");
    let fwd = HullwaveForwardSolver::new(&rt).expect("forward solver");
    let tank_small = TankGridSpec::uniform(-2.0, 2.0, 15, -1.0, 1.0, 9, 7, 0.8, 0.5);
    let mut cfg_auto = ForwardSteadyConfig {
        steady: SteadyWaveConfig {
            speed: 1.0,
            free_2dof: false,
            ..SteadyWaveConfig::default()
        },
        transom_mode: TransomMode::Auto,
        max_outer: 1,
        max_inner: 1,
        max_pcg_it: 20,
        use_surface_forces: true,
        ..ForwardSteadyConfig::default()
    };
    let rep_auto = fwd
        .eval_steady(&tank_small, &brick, Some(&mesh), &cfg_auto)
        .expect("auto transom steady eval");
    assert!(
        !rep_auto.diagnostics.has_transom,
        "pointed Wigley hull should have has_transom=false"
    );
    assert!(
        (rep_auto.diagnostics.transom_sep_frac - 1.0).abs() < 1e-12,
        "TransomMode::Auto must propagate sep_frac=1.0 even when has_transom=false"
    );
    cfg_auto.transom_mode = TransomMode::Wet;
    let rep_wet = fwd
        .eval_steady(&tank_small, &brick, Some(&mesh), &cfg_auto)
        .expect("wet transom steady eval");
    assert_eq!(rep_wet.diagnostics.transom_dry_frac, 0.0);
    assert_eq!(rep_wet.diagnostics.transom_sep_frac, 0.0);

    // 7. Regression tests for overhang/cutaway `h == 0` at `y = 0`, `n_z == 2`, unsorted/NaN inputs,
    //    and clamped grid builder inputs.
    let xs_ov = [-1.0, -0.6, -0.2, 0.2, 0.6, 1.0];
    let zs_ov = [-0.2, -0.1, 0.0, 0.1];
    // Overhanging stern/bow: cell (i=0..1, k=0..1) has h == 0 at all 4 corners (open water below overhang),
    // while upper overhang (k >= 2) and midbody (i >= 2) are solid (h = 0.15).
    let mut hb_ov = vec![0.0_f64; xs_ov.len() * zs_ov.len()];
    for i in 0..xs_ov.len() {
        for k in 0..zs_ov.len() {
            if (i >= 2 && i <= 4) || (k >= 2 && i >= 1 && i <= 4) {
                hb_ov[i * zs_ov.len() + k] = 0.15;
            }
        }
    }
    let brick_ov = bake_offset_hull_brick(&xs_ov, &zs_ov, &hb_ov, 0.04, 2).unwrap();
    // Point at y = 0 inside the bounding box where h(x, z) == 0 MUST be strictly positive (open water)
    let phi_cutaway = brick_ov.sample_phi([-0.85, 0.0, -0.15]);
    assert!(
        phi_cutaway > 0.05,
        "cutaway node on y=0 where h==0 must be positive exterior, got {phi_cutaway}"
    );
    // Interior solid centerline point must stay strictly negative
    assert!(brick_ov.sample_phi([0.0, 0.0, 0.0]) < -0.05);

    // `n_z == 2` across z = 0 must not produce NaN
    let (_ex2_x, ex2_z, _ex2_hb) = extract_offset_table_from_brick(&brick, 5, 2).unwrap();
    assert!(ex2_z.iter().all(|v| v.is_finite()));

    // Unsorted zs and non-finite half-breadths must be rejected
    assert!(offset_table_to_mesh("bad_z", &xs_ov, &[0.1, 0.0, -0.1, -0.2], &hb_ov, None).is_err());
    let mut hb_nan = hb_ov.clone();
    hb_nan[0] = f64::NAN;
    assert!(offset_table_to_mesh("bad_nan", &xs_ov, &zs_ov, &hb_nan, None).is_err());
    assert!(bake_offset_hull_brick(&xs_ov, &zs_ov, &hb_nan, 0.04, 2).is_err());

    // Extreme/invalid grid builder inputs clamp cleanly to finite, strictly ascending axes
    let (xw_big, yw_big, sig_big, _) = build_wigley_grid_face_aligned(5.0);
    assert!(xw_big.windows(2).all(|w| w[1] > w[0]));
    assert!(yw_big.windows(2).all(|w| w[1] > w[0]));
    assert!(sig_big.len() >= 4 && sig_big.windows(2).all(|w| w[1] > w[0]));
    let gs_bad = build_scaled_isotropic_grid(-1.0, 0.0, -1.0, Some(f64::NAN));
    assert!(gs_bad.h_depth.is_finite() && gs_bad.h_depth > 0.0);
    let gc_bad = build_catamaran_grid(0.0, f64::NAN, -1.0, 0.0, 0.0, None);
    assert!(gc_bad.y.windows(2).all(|w| w[1] > w[0]));

    // 8. CoupledVlmFoilSpec::concat and CoupledSeakeepingConfig::transom_bc_override validation
    let mut f_main = CoupledVlmFoilSpec::rectangular_wing(0.70, 0.14, 0.10, -0.28, 3.0, 3, 4, 16);
    f_main.wake_eps = 1.0e-3;
    f_main.vlm_iters = 2;
    let mut f_aft = CoupledVlmFoilSpec::rectangular_wing(0.50, 0.10, -0.75, -0.28, 1.0, 2, 3, 20);
    f_aft.wake_eps = 2.5e-3;
    f_aft.vlm_iters = 4;
    let tandem = CoupledVlmFoilSpec::concat(&[f_main.clone(), f_aft.clone()]).expect("concat foils");
    let n1 = f_main.panels.len();
    assert_eq!(tandem.panels.len(), n1 + f_aft.panels.len());
    assert_eq!(tandem.n_span, f_main.n_span + f_aft.n_span);
    assert_eq!(tandem.te_idx_map.len(), tandem.n_span);
    assert_eq!(tandem.n_wake_rows, 20);
    assert_eq!(tandem.vlm_iters, 4);
    assert!((tandem.wake_eps - 2.5e-3).abs() < 1.0e-12);
    assert!(tandem.panels[..n1].iter().all(|p| p.foilId == 0));
    assert!(tandem.panels[n1..].iter().all(|p| p.foilId == 1));
    // Verify shifted upIdx (with -1 LE preservation), spanIdx, and te_idx_map
    for (i, p) in f_aft.panels.iter().enumerate() {
        let q = tandem.panels[n1 + i];
        let expected_up = if p.upIdx < 0 { -1 } else { p.upIdx + (n1 as i32) };
        assert_eq!(q.upIdx, expected_up);
        assert_eq!(q.spanIdx, p.spanIdx + (f_main.n_span as i32));
    }
    for (i, &ti) in f_aft.te_idx_map.iter().enumerate() {
        assert_eq!(tandem.te_idx_map[f_main.n_span + i], ti + (n1 as i32));
    }
    // Nested concat preserves distinct foilIds associatively
    let f_third = CoupledVlmFoilSpec::rectangular_wing(0.40, 0.08, -1.0, -0.25, 0.0, 2, 2, 12);
    let triple = CoupledVlmFoilSpec::concat(&[tandem.clone(), f_third]).expect("nested concat");
    assert!(triple.panels[..n1].iter().all(|p| p.foilId == 0));
    assert!(triple.panels[n1..tandem.panels.len()].iter().all(|p| p.foilId == 1));
    assert!(triple.panels[tandem.panels.len()..].iter().all(|p| p.foilId == 2));
    assert!(CoupledVlmFoilSpec::concat(&[]).is_err());
    let mut bad_span = f_main.clone();
    bad_span.panels[0].spanIdx = 99;
    assert!(bad_span.validate().is_err());
    assert!(CoupledVlmFoilSpec::concat(&[bad_span, f_aft.clone()]).is_err());

    let cpl = HullwaveCoupledSolver::new(&rt).expect("coupled solver");
    for bad_ov in [
        [1.5, 1.0],
        [-0.1, 1.0],
        [f64::NAN, 1.0],
        [0.5, 1.2],
        [0.5, -0.01],
        [0.5, f64::INFINITY],
    ] {
        let bad_override = CoupledSeakeepingConfig {
            steps: 1,
            transom_bc_override: Some(bad_ov),
            ..CoupledSeakeepingConfig::default()
        };
        assert!(
            cpl.rollout(&tank_small, &brick, Some(&mesh), None, &TdRigidSpec::default(), &[], &bad_override)
                .is_err(),
            "expected invalid transom_bc_override={bad_ov:?} to be rejected"
        );
    }
    // Verify transom_bc_override changes actual hydrodynamic drag on a transom box barge
    let barge_mesh = MeshArtifact::unit_box(1.6, 0.32, 0.20);
    let barge_brick = build_box_brick(1.6, 0.32, 0.10, 0.10);
    let barge_tank = TankGridSpec::auto_for_brick(&barge_brick, 10, 6, Some(1.0));
    let barge_rigid = TdRigidSpec {
        mass_kg: 50.0,
        dof_mask: 0,
        ..TdRigidSpec::default()
    };
    let (rep_wet_ov, _) = cpl
        .rollout(
            &barge_tank,
            &barge_brick,
            Some(&barge_mesh),
            None,
            &barge_rigid,
            &[],
            &CoupledSeakeepingConfig {
                steps: 1,
                dt: 0.01,
                speed: 1.8,
                max_pcg_it: 20,
                transom_bc_override: Some([0.0, 0.0]),
                ..CoupledSeakeepingConfig::default()
            },
        )
        .expect("wet transom override");
    let (rep_dry_ov, _) = cpl
        .rollout(
            &barge_tank,
            &barge_brick,
            Some(&barge_mesh),
            None,
            &barge_rigid,
            &[],
            &CoupledSeakeepingConfig {
                steps: 1,
                dt: 0.01,
                speed: 1.8,
                max_pcg_it: 20,
                transom_bc_override: Some([0.5, 1.0]),
                ..CoupledSeakeepingConfig::default()
            },
        )
        .expect("sep-dry transom override");
    assert_eq!(rep_wet_ov.diagnostics.last_dry_frac, 0.0);
    assert!((rep_dry_ov.diagnostics.last_dry_frac - 0.5).abs() < 1.0e-12);
    assert!(
        (-rep_dry_ov.result.mean_force_n[0]) > (-rep_wet_ov.result.mean_force_n[0]) + 1.0e-2,
        "expected dry transom override drag ({:.3} N) > wet ({:.3} N)",
        -rep_dry_ov.result.mean_force_n[0],
        -rep_wet_ov.result.mean_force_n[0]
    );
}

#[test]
fn steady_vlm_session_parity_warmstart_wave_making_and_hull_coupling() {
    use lam_hullwave::{
        ForwardSteadyConfig, HullPoseSpec, HullwaveForwardSolver, SteadyWaveConfig, anderson_step,
        bake_offset_hull_brick, offset_table_to_mesh,
    };

    let rt = Runtime::new(Backend::Cpu).expect("CPU runtime");
    let fwd = HullwaveForwardSolver::new(&rt).expect("forward steady solver");

    // 1. Dummy above-water brick (`z in [4.0, 4.1]`) so the fluid tank (`z <= 0.3`) is pure open water.
    let xs_d = [-0.05, -0.025, 0.0, 0.025, 0.05];
    let zs_d = [4.00, 4.025, 4.05, 4.075, 4.10];
    let mut hb_d = vec![0.02_f64; xs_d.len() * zs_d.len()];
    for k in 0..zs_d.len() {
        hb_d[k] = 0.0;
        hb_d[(xs_d.len() - 1) * zs_d.len() + k] = 0.0;
    }
    let open_brick = bake_offset_hull_brick(&xs_d, &zs_d, &hb_d, 0.025, 2).expect("open brick");

    // Compact stretched tank sized for a 0.20 m chord, 0.80 m span submerged hydrofoil at U = 2.0 m/s
    let u_spd = 2.0_f64;
    let chord = 0.20_f64;
    let span = 0.80_f64;
    let tank = TankGridSpec::uniform(-2.4, 1.6, 25, -1.2, 1.2, 12, 9, 0.85, 0.35);
    let base_cfg = ForwardSteadyConfig {
        steady: SteadyWaveConfig {
            speed: u_spd,
            upwind: 1.2,
            pose: HullPoseSpec {
                yaw180: false,
                ..HullPoseSpec::default()
            },
            ..SteadyWaveConfig::default()
        },
        max_pcg_it: 100,
        use_surface_forces: false,
        ..ForwardSteadyConfig::default()
    };

    // Validation error checks on ForwardSteadySession & anderson_step
    let mut sess_bare = fwd
        .create_steady_session(&tank, &open_brick, None, None, &base_cfg)
        .expect("bare session");
    let nf = sess_bare.nf();
    assert!(sess_bare.eval_and_precond(&[0.0], &[0.0], 0.0, 0.0, false, false, false).is_err());
    assert!(
        sess_bare
            .eval_and_precond(&vec![0.0; nf], &vec![0.0; nf], f64::NAN, 0.0, false, false, false)
            .is_err()
    );
    let mut bad_eta = vec![0.0_f64; nf];
    bad_eta[0] = f64::NAN;
    assert!(
        sess_bare
            .eval_and_precond(&bad_eta, &vec![0.0; nf], 0.0, 0.0, false, false, false)
            .is_err()
    );
    let mut bad_phi = vec![0.0_f64; nf];
    bad_phi[0] = f64::INFINITY;
    assert!(
        sess_bare
            .eval_and_precond(&vec![0.0; nf], &bad_phi, 0.0, 0.0, false, false, false)
            .is_err()
    );
    assert!(sess_bare.set_vlm_wake_len(-1.0).is_err());
    assert!(sess_bare.set_transom_bc(f64::NAN, 0.0).is_err());
    assert!(sess_bare.set_transom_bc(f64::INFINITY, 0.0).is_err());
    assert!(sess_bare.set_transom_bc(0.5, 1.5).is_err());
    assert!(sess_bare.set_transom_bc(0.5, 1.0).is_ok());
    assert!(anderson_step(&[0.0], &[0.0], &[], &[], &[1.0], 0.5).is_none());
    assert!(anderson_step(&[0.0], &[0.0], &[vec![0.0, 1.0]], &[vec![0.0]], &[1.0], 0.5).is_none());

    // T4a: Bare-hull 0-ULP repeatability when VLM is disabled
    let z0 = vec![0.0_f64; nf];
    let ev0 = sess_bare
        .eval_and_precond(&z0, &z0, 0.0, 0.0, false, false, false)
        .expect("bare eval 0");
    sess_bare.reset_warm();
    let ev1 = sess_bare
        .eval_and_precond(&z0, &z0, 0.0, 0.0, false, false, false)
        .expect("bare eval 1");
    let diff_e = ev0
        .r_eta
        .iter()
        .zip(&ev1.r_eta)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    let diff_p = ev0
        .r_phi
        .iter()
        .zip(&ev1.r_phi)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert_eq!(diff_e, 0.0, "expected 0-ULP repeatability in r_eta");
    assert_eq!(diff_p, 0.0, "expected 0-ULP repeatability in r_phi");

    // Helper: run damped Anderson steady free-surface solve on an isolated submerged foil at h/c
    let run_foil_depth = |h_over_c: f64, do_warmstart_checks: bool| -> (f64, f64, f64, f64) {
        let z_sub = h_over_c * chord;
        let foil = CoupledVlmFoilSpec::rectangular_wing(
            span,
            chord,
            0.0,
            -z_sub,
            3.0,
            3,
            8,
            12,
        );
        let mut sess = fwd
            .create_steady_session(&tank, &open_brick, None, Some(&foil), &base_cfg)
            .expect("foil session");
        sess.set_vlm_wake_len(20.0).expect("set wake len");

        // T4b: Warm-start phiS-only perturbation updates bound circulation Gamma, and
        //      bow-down +pitch reduces lift.
        if do_warmstart_checks {
            let e_zero = sess
                .eval_and_precond(&z0, &z0, 0.0, 0.0, true, false, false)
                .expect("zero eval");
            let mut phi_pert = vec![0.0_f64; nf];
            for (ix, &xv) in tank.x.iter().enumerate() {
                for iy in 0..tank.y.len() {
                    phi_pert[ix * tank.y.len() + iy] = 0.25 * (2.0 * xv).cos();
                }
            }
            let e_pert = sess
                .eval_and_precond(&z0, &phi_pert, 0.0, 0.0, true, false, false)
                .expect("pert eval");
            assert!(
                (e_pert.foil_force[2] - e_zero.foil_force[2]).abs() > 0.1,
                "expected warm-started phiS perturbation to update VLM lift: {} -> {}",
                e_zero.foil_force[2],
                e_pert.foil_force[2]
            );
            let e_p0 = sess
                .eval_and_precond(&z0, &z0, 0.0, 0.0, true, false, false)
                .expect("pitch 0");
            let e_pd = sess
                .eval_and_precond(&z0, &z0, 0.0, 3.0_f64.to_radians(), true, false, false)
                .expect("pitch +3deg");
            assert!(
                e_pd.foil_force[2] < e_p0.foil_force[2],
                "expected bow-down +pitch to reduce lift: {} vs {}",
                e_pd.foil_force[2],
                e_p0.foil_force[2]
            );
            sess.reset_warm();
        }

        let mut u = vec![0.0_f64; 2 * nf];
        let weights = vec![1.0_f64; 2 * nf];
        let mut x_hist: Vec<Vec<f64>> = Vec::new();
        let mut f_hist: Vec<Vec<f64>> = Vec::new();
        let mut xp: Option<Vec<f64>> = None;
        let mut fp: Option<Vec<f64>> = None;
        let mut rms = 1.0_f64;
        let mut last_foil_f = [0.0_f64; 3];
        let area_sqrt = sess.area().sqrt();

        for _ in 0..24 {
            let phi_s: Vec<f64> = u[nf..].iter().map(|&v| v * u_spd).collect();
            let ev = sess
                .eval_and_precond(&u[..nf], &phi_s, 0.0, 0.0, true, true, false)
                .expect("foil iter");
            last_foil_f = ev.foil_force;
            let r_norm2: f64 = ev
                .r_eta
                .iter()
                .chain(&ev.r_phi)
                .map(|&v| v * v)
                .sum();
            rms = r_norm2.sqrt() / area_sqrt;
            if rms < 1.0e-4 {
                break;
            }
            let f: Vec<f64> = ev
                .d_eta
                .iter()
                .chain(&ev.d_phi)
                .map(|&v| -v)
                .collect();
            let mut unew = if let (Some(xp_v), Some(fp_v)) = (&xp, &fp) {
                x_hist.push((0..(2 * nf)).map(|i| u[i] - xp_v[i]).collect());
                f_hist.push((0..(2 * nf)).map(|i| f[i] - fp_v[i]).collect());
                if x_hist.len() > 5 {
                    x_hist.remove(0);
                    f_hist.remove(0);
                }
                match anderson_step(&u, &f, &x_hist, &f_hist, &weights, 0.40) {
                    Some(cand) => cand,
                    None => {
                        x_hist.clear();
                        f_hist.clear();
                        (0..(2 * nf)).map(|i| u[i] + 0.40 * f[i]).collect()
                    }
                }
            } else {
                (0..(2 * nf)).map(|i| u[i] + 0.40 * f[i]).collect()
            };
            let max_de = (0..nf)
                .map(|i| (unew[i] - u[i]).abs())
                .fold(0.0_f64, f64::max);
            let max_dp = (nf..(2 * nf))
                .map(|i| (unew[i] - u[i]).abs())
                .fold(0.0_f64, f64::max);
            let sc = 1.0_f64
                .min(0.05 / max_de.max(1.0e-30))
                .min(0.15 / max_dp.max(1.0e-30));
            for i in 0..nf {
                unew[i] = (u[i] + sc * (unew[i] - u[i])).clamp(-0.30, 0.30);
            }
            for i in nf..(2 * nf) {
                unew[i] = (u[i] + sc * (unew[i] - u[i])).clamp(-0.50, 0.50);
            }
            xp = Some(u);
            fp = Some(f);
            u = unew;
        }
        let q_s = 0.5 * 1000.0 * u_spd * u_spd * span * chord;
        let eta_max = u[..nf].iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let (eta_ex, phi_s_ex, phi_3d_ex) = sess.extract_fields();
        let (nx_s, ny_s, nz_s) = sess.dims();
        assert_eq!(eta_ex.len(), nf);
        assert_eq!(phi_s_ex.len(), nf);
        assert_eq!(phi_3d_ex.len(), nf * nz_s);
        assert!(eta_ex.iter().all(|v| v.is_finite()));
        assert!(phi_s_ex.iter().all(|v| v.is_finite()));
        assert!(phi_3d_ex.iter().all(|v| v.is_finite()));
        let mut top_jump = 0.0_f64;
        for ij in 0..(nx_s * ny_s) {
            let a = phi_3d_ex[ij * nz_s + (nz_s - 1)];
            let b = phi_3d_ex[ij * nz_s + (nz_s - 2)];
            top_jump = top_jump.max((a - b).abs());
        }
        assert!(top_jump.is_finite() && top_jump < 1.0, "expected continuous phi_3d top layer, got top_jump={top_jump}");
        (rms, last_foil_f[2] / q_s, -last_foil_f[0] / q_s, eta_max)
    };

    // T4c: Wave-making, finite-Froude positive drag, and shallow-submergence lift loss
    let (rms_d, cl_d, cd_d, eta_d) = run_foil_depth(2.0, true);
    let (rms_s, cl_s, cd_s, eta_s) = run_foil_depth(1.0, false);
    assert!(rms_d < 1.0e-4 && rms_s < 1.0e-4, "steady foil rms: {rms_d}, {rms_s}");
    assert!(cl_d > 0.15 && cl_s > 0.10, "expected positive lift: {cl_d}, {cl_s}");
    assert!(cd_d > 0.0 && cd_s > 0.0, "expected positive inviscid drag: {cd_d}, {cd_s}");
    assert!(cl_s < cl_d, "expected shallow lift loss CL(1.0)={cl_s} < CL(2.0)={cl_d}");
    assert!(eta_s > eta_d && eta_d > 1.0e-4, "expected larger wave at h/c=1: {eta_s} vs {eta_d}");

    // T4d: Coupled hull + stern foil two-way force coupling
    let xs_h: Vec<f64> = (0..17).map(|i| -0.5 + (i as f64) / 16.0).collect();
    let zs_h: Vec<f64> = (0..13).map(|i| -0.12 + 0.18 * (i as f64) / 12.0).collect();
    let mut hb_h = vec![0.0_f64; xs_h.len() * zs_h.len()];
    for (i, &xv) in xs_h.iter().enumerate() {
        let xi = 2.0 * xv;
        let fx = (1.0 - xi * xi).max(0.0);
        for (j, &zv) in zs_h.iter().enumerate() {
            let zeta = zv.min(0.0) / 0.12;
            let fz = (1.0 - zeta * zeta).max(0.0);
            hb_h[i * zs_h.len() + j] = 0.08 * fx * fz;
        }
    }
    let hull_brick = bake_offset_hull_brick(&xs_h, &zs_h, &hb_h, 0.025, 2).expect("hull brick");
    let hull_mesh = offset_table_to_mesh("wigley_small", &xs_h, &zs_h, &hb_h, None).expect("hull mesh");
    let coup_cfg = ForwardSteadyConfig {
        use_surface_forces: true,
        ..base_cfg
    };
    let mut sess_h_bare = fwd
        .create_steady_session(&tank, &hull_brick, Some(&hull_mesh), None, &coup_cfg)
        .expect("hull bare session");
    let ev_bare = sess_h_bare
        .eval_and_precond(&z0, &z0, 0.0, 0.0, true, false, false)
        .expect("hull bare eval");
    let stern_foil = CoupledVlmFoilSpec::rectangular_wing(
        0.60,
        0.12,
        -0.65,
        -0.18,
        3.0,
        3,
        6,
        12,
    );
    let mut sess_h_coup = fwd
        .create_steady_session(&tank, &hull_brick, Some(&hull_mesh), Some(&stern_foil), &coup_cfg)
        .expect("hull+foil session");
    sess_h_coup.set_vlm_wake_len(15.0).expect("set wake len");
    let ev_coup = sess_h_coup
        .eval_and_precond(&z0, &z0, 0.0, 0.0, true, false, false)
        .expect("hull+foil eval");
    assert!(
        (ev_coup.hull_force[0] - ev_bare.hull_force[0]).abs() > 1.0e-4,
        "expected foil-to-hull WLS coupling: bare_Fx={} vs coup_Fx={}",
        ev_bare.hull_force[0],
        ev_coup.hull_force[0]
    );
    assert!(
        ev_coup.foil_force[2] > 1.0 && ev_coup.foil_mean_upwash.abs() > 1.0e-4,
        "expected non-zero foil lift ({}) and hull-induced upwash ({})",
        ev_coup.foil_force[2],
        ev_coup.foil_mean_upwash
    );
    // Verify `do_forces == false` zeros all force/moment/hydrostatic fields (no stale values)
    let ev_noforce = sess_h_coup
        .eval_and_precond(&z0, &z0, 0.0, 0.0, false, false, false)
        .expect("hull+foil no-force eval");
    assert_eq!(ev_noforce.force, [0.0; 3]);
    assert_eq!(ev_noforce.hull_force, [0.0; 3]);
    assert_eq!(ev_noforce.foil_force, [0.0; 3]);
    assert_eq!(ev_noforce.foil_moment, [0.0; 3]);
    assert_eq!(ev_noforce.foil_mean_upwash, 0.0);
    assert_eq!(ev_noforce.hyd_force, [0.0; 3]);
    assert_eq!(ev_noforce.hyd_moment, [0.0; 3]);
    assert_eq!(ev_noforce.volume_m3, 0.0);
    assert_eq!(ev_noforce.wetted_area_m2, 0.0);
    assert_eq!(ev_noforce.transom_depth_m, 0.0);
}

#[test]
fn test_coupled_vertical_eddy_damping_and_wave_fade_wls() {
    let rt = Runtime::new(Backend::Cpu).expect("CPU runtime");
    let solver = HullwaveCoupledSolver::new(&rt).expect("coupled solver");

    // Flat-bottom rectangular barge (sigma ≈ 1.0) so Ikeda/Faltinsen cross-flow eddy C_Dz > 0.7
    let (l, b, t, f_fb) = (1.6_f64, 0.36_f64, 0.12_f64, 0.12_f64);
    let xs: Vec<f64> = (0..17).map(|i| -0.5 * l + l * (i as f64) / 16.0).collect();
    let zs: Vec<f64> = (0..13)
        .map(|i| -t + (t + f_fb) * (i as f64) / 12.0)
        .collect();
    let hb = vec![0.5 * b; xs.len() * zs.len()];
    let brick = bake_offset_hull_brick(&xs, &zs, &hb, 0.025, 2).expect("barge brick");
    let mesh = offset_table_to_mesh("barge_eddy", &xs, &zs, &hb, None).expect("barge mesh");

    let tank = TankGridSpec::uniform(-2.0, 2.0, 17, -1.2, 1.2, 11, 9, 1.0, 0.35);
    let hyd = solver
        .calm_water_mesh_hydrostatics(
            &mesh,
            false,
            [0.0; 3],
            [0.0; 3],
            [1.0, 0.0, 0.0, 0.0],
            1000.0,
            9.81,
        )
        .expect("barge hydrostatics");
    let mass = 1000.0 * hyd.volume_m3;
    let rigid = TdRigidSpec {
        cg0: [0.0, 0.0, 0.0],
        pivot: [0.0, 0.0, 0.0],
        mass_kg: mass,
        inertia_b: [
            mass * (0.35 * b).powi(2),
            mass * (0.25 * l).powi(2),
            mass * (0.25 * l).powi(2),
        ],
        dof_mask: 4 | 16,
        vel0: [0.0, 0.0, 0.15],
        pos_lim: [0.0; 3],
        ..TdRigidSpec::default()
    };

    // 1. Config validation rejects negative / non-finite vertical_eddy_c_speed
    let bad_cfg = CoupledSeakeepingConfig {
        vertical_eddy_damping: true,
        vertical_eddy_c_speed: -0.1,
        steps: 2,
        ..CoupledSeakeepingConfig::default()
    };
    assert!(solver.rollout(&tank, &brick, Some(&mesh), None, &rigid, &[], &bad_cfg).is_err());

    // 2. Vertical cross-flow eddy damping strictly damps initial heave velocity on a flat-bottom barge
    let base_cfg = CoupledSeakeepingConfig {
        speed: 0.8,
        dt: 0.025,
        steps: 4,
        upwind: 1.0,
        rtol: 1.0e-5,
        max_pcg_it: 40,
        use_surface_wls: true,
        transom_mode: TransomMode::Wet,
        superpose_waves: false,
        vertical_eddy_damping: false,
        ..CoupledSeakeepingConfig::default()
    };
    let eddy_cfg = CoupledSeakeepingConfig {
        vertical_eddy_damping: true,
        ..base_cfg.clone()
    };
    let eddy_yaw_cfg = CoupledSeakeepingConfig {
        yaw180: true,
        ..eddy_cfg.clone()
    };

    let mut fz_inviscid = 0.0_f64;
    let mut fz_eddy = 0.0_f64;
    let mut fz_eddy_yaw = 0.0_f64;
    let (rep_inv, _) = solver
        .rollout_with_observer(&tank, &brick, Some(&mesh), None, &rigid, &[], &base_cfg, |s| {
            if s.step == 0 {
                fz_inviscid = s.f0_hydro[2];
            }
        })
        .expect("inviscid rollout");
    let (rep_eddy, _) = solver
        .rollout_with_observer(&tank, &brick, Some(&mesh), None, &rigid, &[], &eddy_cfg, |s| {
            if s.step == 0 {
                fz_eddy = s.f0_hydro[2];
            }
        })
        .expect("eddy rollout");
    let (rep_yaw, _) = solver
        .rollout_with_observer(
            &tank,
            &brick,
            Some(&mesh),
            None,
            &rigid,
            &[],
            &eddy_yaw_cfg,
            |s| {
                if s.step == 0 {
                    fz_eddy_yaw = s.f0_hydro[2];
                }
            },
        )
        .expect("eddy yaw180 rollout");
    assert!(
        fz_eddy < fz_inviscid - 5.0,
        "expected vertical eddy damping to oppose +z velocity: inv={fz_inviscid:.2}N vs eddy={fz_eddy:.2}N"
    );
    assert!(
        (fz_eddy - fz_eddy_yaw).abs() < 1.0e-2 * fz_eddy.abs().max(1.0),
        "expected symmetric barge vertical eddy force invariant under yaw180: {fz_eddy:.2} vs {fz_eddy_yaw:.2}"
    );
    assert!(
        rep_eddy.result.rms_heave_m < rep_inv.result.rms_heave_m,
        "expected eddy damping to reduce heave RMS: {} vs {}",
        rep_eddy.result.rms_heave_m,
        rep_inv.result.rms_heave_m
    );
    assert!(rep_yaw.diagnostics.last_n_wet > 0);

    // 2b. Verify strictly passive pitch eddy damping (`My < 0` when pitching with `+q` rate)
    let rigid_pitch = TdRigidSpec {
        vel0: [0.0; 3],
        omega0: [0.0, 0.4, 0.0],
        ..rigid
    };
    let mut my_inviscid = 0.0_f64;
    let mut my_eddy = 0.0_f64;
    solver
        .rollout_with_observer(&tank, &brick, Some(&mesh), None, &rigid_pitch, &[], &base_cfg, |s| {
            if s.step == 0 {
                my_inviscid = s.f0_hydro[4];
            }
        })
        .expect("inviscid pitch rollout");
    solver
        .rollout_with_observer(&tank, &brick, Some(&mesh), None, &rigid_pitch, &[], &eddy_cfg, |s| {
            if s.step == 0 {
                my_eddy = s.f0_hydro[4];
            }
        })
        .expect("eddy pitch rollout");
    assert!(
        my_eddy < my_inviscid - 0.5,
        "expected vertical eddy damping to oppose +q pitch rate: inv={my_inviscid:.2} N*m vs eddy={my_eddy:.2} N*m"
    );

    // 3. Wave-transparency fade-in (`t < t_fade`) with WLS active produces finite, well-conditioned forces
    let rigid_rest = TdRigidSpec {
        vel0: [0.0; 3],
        ..rigid
    };
    let wave = TdWaveSpec {
        amp_m: 0.02,
        wavelength_m: 2.0,
        heading_deg: 180.0,
        phase_rad: 0.0,
    };
    let fade_cfg = CoupledSeakeepingConfig {
        speed: 0.8,
        dt: 0.025,
        steps: 4,
        t_fade: 0.4,
        superpose_waves: true,
        vertical_eddy_damping: true,
        ..base_cfg
    };
    let (rep_fade, _) = solver
        .rollout(&tank, &brick, Some(&mesh), None, &rigid_rest, &[wave], &fade_cfg)
        .expect("wave fade rollout");
    assert!(rep_fade.result.rms_heave_m.is_finite());
    assert!(rep_fade.diagnostics.last_n_wet > 0);
    assert_eq!(rep_fade.diagnostics.last_n_ok, rep_fade.diagnostics.last_n_wet);
}

#[test]
fn test_waterplane_overhang_cavity_guard() {
    // Regression test for under-hull overhang air-pocket unzipping in `hw_fs_waterplane_fill_f32`:
    // A flat-bottomed hull/overhang positioned just above `eta = 0` (`z_bottom = +0.02 m`, well
    // within `h_loc = 0.20 m`) must be classified as interior (`layer != 0`) directly underneath
    // its footprint so extrapolated `eta` dips cannot unzip a spurious air pocket underneath a
    // cruiser stern, while remaining open water (`layer == 0`) outside its footprint and whenever
    // the hull rises clear above the grid-scale gap (`z_bottom = +0.35 m > h_loc`).
    let rt = Runtime::new(Backend::Cpu).expect("cpu runtime");
    let rk4_k = lam_hullwave::hullwave_rk4_gen::HullwaveRk4Kernels::new(&rt).expect("rk4 kernels");
    use lam_hullwave::hullwave_rk4_gen as rk4;
    let brick = build_box_brick(1.2, 0.6, 0.20, 0.25);

    let nx = 17usize;
    let ny = 13usize;
    let nf = nx * ny;
    let x: Vec<f32> = (0..nx).map(|i| -1.6 + 0.2 * (i as f32)).collect();
    let y: Vec<f32> = (0..ny).map(|j| -1.2 + 0.2 * (j as f32)).collect();
    let eta = vec![0.0f32; nf];
    let phi_s = vec![0.0f32; nf];

    let bx = rt.buffer_from_slice(&x).unwrap();
    let by = rt.buffer_from_slice(&y).unwrap();
    let beta = rt.buffer_from_slice(&eta).unwrap();
    let bphi = rt.buffer_from_slice(&phi_s).unwrap();
    let bpool = rt.buffer_from_slice(&brick.pool).unwrap();
    let bslots = rt.buffer_from_slice(&brick.slots).unwrap();
    let bcoarse = rt.buffer_from_slice(&brick.coarse).unwrap();

    let m = &brick.meta;
    let bdims = rk4::SdfTwoLevelDims {
        nx: m.dims[0] as i32,
        ny: m.dims[1] as i32,
        nz: m.dims[2] as i32,
        blockSize: m.block_size as i32,
        bdx: m.block_dims[0] as i32,
        bdy: m.block_dims[1] as i32,
        bdz: m.block_dims[2] as i32,
        cnx: m.coarse.dims[0] as i32,
        cny: m.coarse.dims[1] as i32,
        cnz: m.coarse.dims[2] as i32,
        symAxis: m.sym_axis,
    };
    let bgeom = rk4::SdfTwoLevelGeom_lay_F32 {
        fineOrigin: rk4::Vec3 { x: m.origin[0] as f32, y: m.origin[1] as f32, z: m.origin[2] as f32 },
        fineSpacing: rk4::Vec3 { x: m.spacing[0] as f32, y: m.spacing[1] as f32, z: m.spacing[2] as f32 },
        coarseOrigin: rk4::Vec3 { x: m.coarse.origin[0] as f32, y: m.coarse.origin[1] as f32, z: m.coarse.origin[2] as f32 },
        coarseSpacing: rk4::Vec3 { x: m.coarse.spacing[0] as f32, y: m.coarse.spacing[1] as f32, z: m.coarse.spacing[2] as f32 },
        symValue: m.sym_value as f32,
    };
    let dims2 = rk4::Tuple2 { _1: nx as i32, _2: ny as i32 };
    let make_pose = |z_shift: f32| rk4::SdfPose_lay_F32 {
        cg: rk4::Vec3 { x: 0.0, y: 0.0, z: z_shift },
        pivot: rk4::Vec3 { x: 0.0, y: 0.0, z: 0.0 },
        quat: rk4::Quat2x2 {
            wx: rk4::Complex { re: 1.0, im: 0.0 },
            yz: rk4::Complex { re: 0.0, im: 0.0 },
        },
        demihullOffset: 0.0,
    };

    // Case 1: Box lifted so bottom is at `z = +0.02 m` (`z_shift = +0.22 m`, gap = 0.02 < h_loc = 0.20)
    // With `guardOverhang = 1` (time-domain RK4), sub-grid overhang stays interior;
    // with `guardOverhang = 0` (steady JFNK), strict `sdf > 0` lets lifted transoms emerge freely.
    let wp_close = rk4_k
        .hw_fs_waterplane_fill_f32(&beta, &bphi, &bx, &by, dims2, &bpool, &bslots, &bcoarse, bdims, bgeom, make_pose(0.22), 1)
        .expect("wp_close")
        .to_vec();
    let idx_center = 8 * ny + 6; // (x=0, y=0) directly under overhang
    let idx_far = 0 * ny + 0;    // (x=-1.6, y=-1.2) open water
    assert!(
        wp_close[idx_center].layer != 0,
        "expected sub-grid overhang gap (2 cm < 20 cm) to remain interior when guarded, got layer={}",
        wp_close[idx_center].layer
    );
    assert_eq!(wp_close[idx_far].layer, 0, "expected open water outside footprint");

    let wp_unguarded = rk4_k
        .hw_fs_waterplane_fill_f32(&beta, &bphi, &bx, &by, dims2, &bpool, &bslots, &bcoarse, bdims, bgeom, make_pose(0.22), 0)
        .expect("wp_unguarded")
        .to_vec();
    assert_eq!(
        wp_unguarded[idx_center].layer, 0,
        "expected unguarded steady waterplane to treat lifted overhang as open water, got layer={}",
        wp_unguarded[idx_center].layer
    );

    // Case 2: Box lifted clear of the free surface (`z_bottom = +0.35 m`, `z_shift = +0.55 m`, gap > h_loc)
    let wp_clear = rk4_k
        .hw_fs_waterplane_fill_f32(&beta, &bphi, &bx, &by, dims2, &bpool, &bslots, &bcoarse, bdims, bgeom, make_pose(0.55), 1)
        .expect("wp_clear")
        .to_vec();
    assert_eq!(
        wp_clear[idx_center].layer, 0,
        "expected fully emerged overhang (35 cm > 20 cm) to stay open water, got layer={}",
        wp_clear[idx_center].layer
    );
}
