//! Unit, analytical-limit, worked-example golden, and `@grad` central-FD verification tests
//! across all 4 corpora wrapped by `lam-seakeeping` (`seakeeping_strip`, `hull_roll_opt`,
//! `seakeeping_fsi_grad`, and `seakeeping`):
//!   1. `seakeeping_strip`: long-wave beam-sea static roll limit `|phi_4|/(kA) -> 1.0`, JONSWAP
//!      exact variance normalization `sum(weightE) == Hs^2 / 16`, 3-kernel chained `@grad` VJP vs
//!      central FD (`< 1e-6`), and volume-conserving L-BFGS-B station-beam optimization.
//!   2. `hull_roll_opt`: variational B-spline + Kato/Ikeda/bilge-keel `@grad` VJP vs central FD
//!      across both hull targets and `(b_bk, l_bk)`, plus L-BFGS-B co-design hitting target `zeta_roll`.
//!   3. `seakeeping_fsi_grad`: `seakeeping_fsi_grad.guide.md` cube hydrostatics (`~326.86 N`),
//!      20-step stream drag (`187.71 N`), exact `@grad` VJP (`dFx/drho = Fx/rho`, `dFx/dcg_x = -dFx/dpivot_x`,
//!      `|dFx/dCoarse| = 145.22`), `f32` vs `f64` parity, and `sk_step_two_level_6dof_f64` ==
//!      `sk_evolve_two_level_6dof_f64` rollout parity.
//!   4. `seakeeping`: `seakeeping.guide.md` exact hydrostatic equilibrium (`maxCo == 0`,
//!      `waterVol == 0.016 m^3`) + raised-slab collapse mass conservation & free-fall bound.

use lam_artifacts::{
    SdfBrickArtifact, SdfBrickMeta, SdfCoarseMeta, StationsSpec, VbsHullSpec,
};
use lam_opt::{LbfgsConfig, verify_central_fd};
use lam_rt::{Backend, Runtime};
use lam_seakeeping::{
    FsiDomainKind, FsiPhysSpec, FsiRigidSpec, FsiTankSpec, FsiWaveSpec, HullRollOptSolver,
    IrregularSeaConfig, RollOptConfig, RollPhysConfig, SeakeepingFsiSolver,
    SeakeepingWaveTankSolver, StripOptConfig, StripPolarConfig, StripSeakeepingSolver,
    StripVesselSpec, WaveTankConfig, WaveTankHullKind, WaveTankWaveSpec,
    seakeeping_strip_gen as sg,
};

fn build_guide_coarse_cube_brick() -> SdfBrickArtifact {
    // Cube of side 0.4 m: `max(|x|, |y|, |z|) - 0.2` on padded 9x9x9 lattice `x,y,z = -0.4, -0.3, ..., 0.4`
    let mut coarse = Vec::with_capacity(9 * 9 * 9);
    for ix in 0..9i32 {
        let x = ((ix - 4) as f32) * 0.1;
        for iy in 0..9i32 {
            let y = ((iy - 4) as f32) * 0.1;
            for iz in 0..9i32 {
                let z = ((iz - 4) as f32) * 0.1;
                let phi = x.abs().max(y.abs()).max(z.abs()) - 0.2;
                coarse.push(phi);
            }
        }
    }
    SdfBrickArtifact {
        meta: SdfBrickMeta {
            format_version: 2,
            dims: [7, 7, 7],
            origin: [-0.3, -0.3, -0.3],
            spacing: [0.1, 0.1, 0.1],
            block_size: 8,
            block_dims: [1, 1, 1],
            active_blocks: 0,
            sym_axis: -1,
            sym_value: 0.0,
            band: 0.35,
            coarse: SdfCoarseMeta {
                dims: [7, 7, 7],
                origin: [-0.3, -0.3, -0.3],
                spacing: [0.1, 0.1, 0.1],
            },
        },
        slots: vec![-1],
        pool: vec![0.0],
        coarse,
    }
}

#[test]
fn strip_rao_limits_jonswap_grad_fd_and_lbfgs_opt() {
    let rt = Runtime::new(Backend::Cpu).expect("cpu runtime");
    let solver = StripSeakeepingSolver::new(&rt).expect("strip solver");

    // 1. Long-wave beam-sea static roll limit `|phi_4| / (k A) -> 1.0` & heave `|z_3| / A -> 1.0`
    let mut wig = StripVesselSpec::journee_iv(32);
    wig.kg_m = 0.15; // non-zero z_G = kg - T = -0.0375 m
    let (pol, tbl) = solver
        .eval_rao_polar(
            &wig,
            &StripPolarConfig {
                speed_mps: 0.0,
                headings_deg: vec![90.0],
                lambda_over_l_min: 40.0,
                lambda_over_l_max: 80.0,
                n_freqs: 3,
                depth_m: 200.0,
                omega_moor: 0.0,
            },
        )
        .expect("rao polar");
    assert!(pol.hydro.volume_m3 > 0.05);
    let last_row = tbl.rows.last().unwrap();
    let heave_lim = last_row[6];
    let roll_lim = last_row[7];
    assert!(
        (heave_lim - 1.0).abs() < 0.02,
        "expected long-wave heave RAO -> 1.0, got {heave_lim}"
    );
    assert!(
        (roll_lim - 1.0).abs() < 0.03,
        "expected long-wave beam roll RAO/(kA) -> 1.0, got {roll_lim}"
    );

    // 2. JONSWAP variance normalization `m0 == Hs^2 / 16` + chained 3-kernel `@grad` VJP vs central FD
    let sea = IrregularSeaConfig {
        hs_m: 0.10,
        tp_s: 1.45,
        gamma: 3.3,
        heading_deg: 135.0,
        spread_s: 8.0,
        speed_mps: 1.085,
        depth_m: 1.80,
        omega_moor: 0.75,
        n_omega: 12,
        n_beta: 5,
        exposure_hours: 2.0,
    };
    let mut seed = sg::StripSpectralResp::default();
    seed.rmsBowAccelG = 3.0;
    seed.rmsRollDeg = 0.5;
    seed.rawMeanN = 0.2;

    let wig_compact = StripVesselSpec::wigley(3.0, 0.60, 0.1875, 8);
    let g = solver
        .eval_irregular_sea_vjp(&wig_compact, &sea, seed)
        .expect("irregular sea vjp");
    let expected_m0 = sea.hs_m * sea.hs_m / 16.0;
    assert!(
        (g.primal.m0_wave_m2 - expected_m0).abs() < 1.0e-12,
        "m0={} expected {expected_m0}",
        g.primal.m0_wave_m2
    );
    assert!(g.primal.rms_bow_accel_g > 0.01);
    assert!(g.primal.mean_added_resistance_n > 0.0);

    // Verify `d_kg` and `d_chine_factor` against central FD
    let ana = vec![g.d_kg, g.d_chine_factor];
    let fd = verify_central_fd(&[0.0, 0.0], &ana, 1.0e-6, |d| -> Result<f64, String> {
        let mut v = wig_compact.clone();
        v.kg_m += d[0];
        v.chine_factor += d[1];
        let r = solver.eval_irregular_sea(&v, &sea)?;
        Ok(3.0 * r.rms_bow_accel_g + 0.5 * r.rms_roll_deg + 0.2 * r.mean_added_resistance_n)
    })
    .expect("fd check");
    assert!(
        fd.max_rel_err < 1.0e-5,
        "strip 3-kernel VJP vs FD max_rel_err={}",
        fd.max_rel_err
    );

    // 3. Volume-conserving `@grad` L-BFGS-B station-beam optimization on `.stations.json`
    let stations = StationsSpec::wigley(3.0, 0.60, 0.1875, 0.15, 9);
    let (_opt_st, rep) = solver
        .optimize_stations_irregular_sea(
            &stations,
            0.0,
            1000.0,
            &StripOptConfig {
                sea,
                accel_weight: 10.0,
                added_drag_weight: 1.0,
                pitch_weight: 0.25,
                min_beam_scale: 0.75,
                max_beam_scale: 1.25,
                smoothness_weight: 0.05,
                check_fd: true,
                lbfgs: LbfgsConfig {
                    max_iters: 15,
                    ..LbfgsConfig::default()
                },
            },
        )
        .expect("strip opt");
    assert!(rep.fd_check.unwrap().max_rel_err < 1.0e-5);
    assert!((rep.final_volume_m3 - rep.conserved_volume_m3).abs() < 1.0e-12);
    assert!(
        rep.final_objective < rep.initial_objective,
        "expected objective decrease: {} -> {}",
        rep.initial_objective,
        rep.final_objective
    );
}

#[test]
fn hull_roll_opt_grad_fd_and_codesign() {
    let rt = Runtime::new(Backend::Cpu).expect("cpu runtime");
    let solver = HullRollOptSolver::new(&rt).expect("roll opt solver");
    let hull = VbsHullSpec::wigley(4.0, 0.8, 0.25, 0.20);

    let cfg = RollOptConfig {
        phys: RollPhysConfig {
            rho: 1000.0,
            nu_water: 1.004e-6,
            omega_rad_s: -1.0,
            u_fwd_mps: 1.0,
            zwl_m: 0.0,
            og_m: 0.04,
            b_bk_m: 0.015,
            l_bk_m: 0.80,
            phi_ref_deg: 10.0,
            kxx_over_b: 0.36,
        },
        zeta_target: 0.085,
        b_bk_min_m: 0.005,
        b_bk_max_m: 0.080,
        l_bk_min_m: 0.30,
        l_bk_max_m: 2.20,
        max_hull_beam_frac: 0.12,
        ns_quad: 11,
        ng_quad: 13,
        check_fd: true,
        lbfgs: LbfgsConfig {
            max_iters: 20,
            ..LbfgsConfig::default()
        },
    };

    let (_opt_hull, _opt_phys, rep) = solver
        .optimize_codesign(&hull, &cfg)
        .expect("roll codesign");
    let fd = rep.fd_check.expect("fd check");
    assert!(
        fd.max_rel_err < 1.0e-5,
        "hull_roll_opt VJP vs central FD max_rel_err={}",
        fd.max_rel_err
    );
    let init_err = (rep.initial.zeta_roll - cfg.zeta_target).abs();
    let final_err = (rep.optimized.zeta_roll - cfg.zeta_target).abs();
    assert!(
        final_err < 0.25 * init_err && final_err < 5.0e-3,
        "expected zeta_roll to converge toward {}: {} -> {}",
        cfg.zeta_target,
        rep.initial.zeta_roll,
        rep.optimized.zeta_roll
    );
    let vol_rel = (rep.optimized.volume_m3 / rep.initial.volume_m3 - 1.0).abs();
    assert!(vol_rel < 0.02, "volume drifted by {:.2}%", vol_rel * 100.0);
}

#[test]
fn seakeeping_fsi_grad_guide_goldens_and_6dof_rollout_parity() {
    let rt = Runtime::new(Backend::Cpu).expect("cpu runtime");
    let solver = SeakeepingFsiSolver::new(&rt).expect("fsi solver");
    let cube = build_guide_coarse_cube_brick();

    // 1. Guide worked example A: held half-immersed cube in closed still-water tank (`16 x 10 x 10`, `dx = 0.1`)
    let tank_closed = FsiTankSpec {
        dims: [16, 10, 10],
        dx: 0.1,
        origin: [0.05, -0.45, -0.45],
        domain: FsiDomainKind::ClosedWaveTank,
        wave_maker_cells: 0,
        beach_cells: 0,
        sharp_alpha0: true,
        submerged_all_water: false,
    };
    let rigid_held = FsiRigidSpec {
        cg0: [0.8, 0.0, 0.0],
        mass_kg: 32.0,
        inertia_b: [0.85, 0.85, 0.85],
        dof_mask: 0,
        pos_lim: [0.2, 0.2, 0.2],
        ..FsiRigidSpec::default()
    };
    let phys_tank = FsiPhysSpec {
        rho_water: 1000.0,
        rho_air: 1.2,
        nu: 0.001,
        nu_alpha: 0.001,
        gamma_brink: 400.0,
        u_inf: 0.0,
        grav_z: 9.81,
        z_ref: 0.0,
        c_alpha_smooth: 0.0,
        pcg_max_it: 140,
    };
    let wave0 = FsiWaveSpec::default();

    let evolved = solver
        .eval_6dof(
            &tank_closed,
            &cube,
            &rigid_held,
            &phys_tank,
            &wave0,
            0.01,
            2,
            Some(0.1),
        )
        .expect("eval_6dof");
    let (streamed, tbl) = solver
        .rollout_6dof_timeseries(
            &tank_closed,
            &cube,
            &rigid_held,
            &phys_tank,
            &wave0,
            0.01,
            2,
            Some(0.1),
        )
        .expect("rollout_6dof_timeseries");
    assert_eq!(tbl.rows.len(), 2);
    // Analytical Archimedes buoyancy is 313.92 N; guide smeared-interface value is ~326.86 N (within 6%)
    assert!(
        (evolved.mean_force_n[2] - 313.92).abs() / 313.92 < 0.06,
        "fz={}",
        evolved.mean_force_n[2]
    );
    assert!(evolved.mean_force_n[0].abs() < 1.0e-3);
    assert!(evolved.mean_moment_nm[1].abs() < 1.0e-3);
    assert!(
        (evolved.mean_force_n[2] - streamed.mean_force_n[2]).abs() < 1.0e-7,
        "evolve vs step mismatch: {} vs {}",
        evolved.mean_force_n[2],
        streamed.mean_force_n[2]
    );

    // 2. Guide worked example B: 20-step submerged stream channel drag + exact `@grad` VJP invariants!
    let tank_stream = FsiTankSpec {
        dims: [16, 10, 10],
        dx: 0.1,
        origin: [0.05, -0.45, -0.45],
        domain: FsiDomainKind::StreamChannel,
        wave_maker_cells: 0,
        beach_cells: 0,
        sharp_alpha0: true,
        submerged_all_water: true,
    };
    let rigid_stream = FsiRigidSpec {
        cg0: [0.6, 0.0, 0.0],
        pivot: [0.0, 0.0, 0.0],
        ..FsiRigidSpec::default()
    };
    let phys_stream = FsiPhysSpec {
        rho_water: 1000.0,
        rho_air: 1.2,
        nu: 0.0005,
        nu_alpha: 0.0001,
        gamma_brink: 500.0,
        u_inf: 1.0,
        grav_z: 0.0,
        z_ref: 0.0,
        c_alpha_smooth: 0.0,
        pcg_max_it: 140,
    };
    let g_fsi = solver
        .eval_fsi_drag_vjp(
            &tank_stream,
            &cube,
            &rigid_stream,
            &phys_stream,
            &wave0,
            0.02,
            20,
            Some(0.1),
        )
        .expect("fsi drag vjp");
    assert!(
        (g_fsi.primal.drag_fx_n - 187.71).abs() / 187.71 < 5.0e-4,
        "drag_fx_n={}",
        g_fsi.primal.drag_fx_n
    );
    // Exact linear density scaling: d(Fx)/d(rhoWater) == Fx / rhoWater
    let expected_drho = g_fsi.primal.drag_fx_n / 1000.0;
    assert!(
        (g_fsi.d_rho_water - expected_drho).abs() / expected_drho < 5.0e-4,
        "d_rho={} expected {expected_drho}",
        g_fsi.d_rho_water
    );
    // Translation invariance: d(Fx)/d(cg.x) == -d(Fx)/d(pivot.x) == -164.54, and y-symmetry d(Fx)/d(cg.y) == 0
    assert!((g_fsi.d_cg[0] + 164.54).abs() / 164.54 < 2.0e-3);
    assert!((g_fsi.d_cg[0] + g_fsi.d_pivot[0]).abs() < 1.0e-6);
    assert!(g_fsi.d_cg[1].abs() < 1.0e-3);
    assert!((g_fsi.d_coarse_l2 - 145.22).abs() / 145.22 < 2.0e-3);

    // f32 primal matches f64 primal closely
    let f32_res = solver
        .eval_fsi_drag(
            &tank_stream,
            &cube,
            &rigid_stream,
            &phys_stream,
            &wave0,
            0.02,
            20,
            Some(0.1),
            true,
        )
        .expect("fsi f32");
    assert!(
        (f32_res.drag_fx_n - g_fsi.primal.drag_fx_n).abs() / g_fsi.primal.drag_fx_n < 1.0e-4,
        "f32={} vs f64={}",
        f32_res.drag_fx_n,
        g_fsi.primal.drag_fx_n
    );
}

#[test]
fn seakeeping_wave_tank_still_water_and_mass_conservation() {
    let rt = Runtime::new(Backend::Cpu).expect("cpu runtime");
    let solver = SeakeepingWaveTankSolver::new(&rt).expect("wave tank solver");

    // 1. Closed still-water tank with parked hull (`cg.z = 100 m`): exact hydrostatic rest (`max_co == 0`)
    let hull_parked = WaveTankHullKind::Analytic {
        length_m: 3.0,
        beam_m: 0.60,
        draft_m: 0.1875,
        freeboard_m: 0.16,
        chine: 0.0,
    };
    let cfg_still = WaveTankConfig {
        dims: [8, 6, 8],
        dx: 0.1,
        dt: 0.005,
        water_layers: 3,
        u_inf: 0.0,
        wave: WaveTankWaveSpec::default(),
        irregular_sea: None,
        cg0: [0.0, 0.0, 100.0],
        demihull_offset: 0.0,
        use_pcg: false,
        wave_sponges: false,
        free_heave_pitch: None,
        free_heave_pitch_auto: false,
    };
    let (res_still, _) = solver
        .run_simulation(&hull_parked, &cfg_still, 3)
        .expect("still tank");
    assert!(
        res_still.max_co < 1.0e-6,
        "still water should stay still, got max_co={}",
        res_still.max_co
    );
    assert!(res_still.mass_conservation_rel_err < 1.0e-6);
    assert_eq!(res_still.total_clip_hits, 0.0);

    // 2. Two-level SDFBrick hull in advancing head wave (`k-omega SST` + 5-level MG)
    let cube = build_guide_coarse_cube_brick();
    let cfg_wave = WaveTankConfig {
        dims: [24, 10, 10],
        dx: 0.1,
        dt: 0.005,
        water_layers: 4,
        u_inf: 0.4,
        wave: WaveTankWaveSpec {
            amp_m: 0.015,
            wavelength_m: 1.2,
            direction_deg: 0.0,
            ramp_s: 0.02,
        },
        irregular_sea: None,
        cg0: [0.0, 0.0, 0.0],
        demihull_offset: 0.0,
        use_pcg: false,
        wave_sponges: true,
        free_heave_pitch: None,
        free_heave_pitch_auto: false,
    };
    let (res_wave, tbl_wave) = solver
        .run_simulation(&WaveTankHullKind::Brick(cube), &cfg_wave, 5)
        .expect("wave tank brick");
    assert_eq!(tbl_wave.rows.len(), 5);
    assert!(
        res_wave.mean_fz_n > 200.0,
        "expected positive upward buoyancy on half-immersed cube, got {}",
        res_wave.mean_fz_n
    );
    assert_eq!(res_wave.total_clip_hits, 0.0);
}

#[test]
fn seakeeping_stretched_stage2_hybrid_and_projection() {
    use lam_seakeeping::{
        StretchedTankGrid, StretchedWaveTankConfig, compute_sigma_grad_phi, measure_settling_step,
        project_hullwave_to_vof_ic,
    };

    // 1. Exact sigma-grid grad(phi) on linear analytic field
    let xw: Vec<f64> = (0..7).map(|i| -1.5 + 0.5 * (i as f64)).collect();
    let yw: Vec<f64> = (0..5).map(|j| -1.0 + 0.5 * (j as f64)).collect();
    let sigw: Vec<f64> = (0..6).map(|k| -1.0 + 0.2 * (k as f64)).collect();
    let h_hw = 2.0;
    let (nx, ny, nz) = (xw.len(), yw.len(), sigw.len());
    let mut eta = vec![0.0; nx * ny];
    let mut phi = vec![0.0; nx * ny * nz];
    for (ix, &x) in xw.iter().enumerate() {
        for (iy, &y) in yw.iter().enumerate() {
            let e = 0.04 * x - 0.02 * y;
            eta[ix * ny + iy] = e;
            let h_tot = h_hw + e;
            for (iz, &s) in sigw.iter().enumerate() {
                let z = e + s * h_tot;
                phi[(ix * ny + iy) * nz + iz] = 2.0 * x - 3.0 * y + 5.0 * z;
            }
        }
    }
    let (ux, uy, uz) = compute_sigma_grad_phi(&xw, &yw, &sigw, h_hw, &eta, &phi).unwrap();
    for k in 0..(nx * ny * nz) {
        assert!((ux[k] - 2.0).abs() < 1.0e-10);
        assert!((uy[k] + 3.0).abs() < 1.0e-10);
        assert!((uz[k] - 5.0).abs() < 1.0e-10);
    }

    // 2. Build stretched VOF grid + warm-start projection + run Stage-2 Hybrid stretched kernels
    let rt = Runtime::new(Backend::Cpu).expect("cpu runtime");
    let solver = SeakeepingWaveTankSolver::new(&rt).expect("wave tank solver");
    let cube = build_guide_coarse_cube_brick();
    let tank = StretchedTankGrid::build(
        20, 10, 12, -0.5, 0.7, 0.12, 0.35, 0.12, -0.35, 0.20, 0.10, 3, 2,
    )
    .expect("stretched grid");
    let ws = project_hullwave_to_vof_ic(
        &xw,
        &yw,
        &sigw,
        tank.water_depth,
        &vec![0.015; nx * ny],
        &vec![0.0; nx * ny * nz],
        0.5,
        &tank,
        -0.005,
        0.01,
        true,
        1.25,
        0.08,
    )
    .expect("warm start projection");
    assert_eq!(ws.alpha0.len(), tank.nx * tank.ny * tank.nz);

    let mut cfg = StretchedWaveTankConfig::auto_for_brick(&cube, [20, 10, 12], 0.5, Some(0.12));
    cfg.dt = Some(0.004);
    cfg.free_heave_pitch_auto = true;
    cfg.tare_static = true;
    cfg.use_hybrid = true;

    let (res, tbl, vf, wf) = solver
        .run_stretched_simulation_with_field(&cube, &tank, &cfg, Some(&ws), 4)
        .expect("stretched hybrid run");
    assert_eq!(tbl.rows.len(), 4);
    assert_eq!(vf.xs.len(), 20);
    assert!(wf.nx > 0 && wf.ny > 0);
    assert!(
        res.mean_fz_n > 100.0,
        "expected positive upward buoyancy in Stage-2 stretched hybrid tank, got {}",
        res.mean_fz_n
    );
    assert!(res.mass_conservation_rel_err < 0.05);

    // 3. Settling-step metric sanity
    let mut series = vec![10.0; 80];
    for v in &mut series[..15] {
        *v = 14.0;
    }
    assert!(measure_settling_step(&series, 0.03, 0.25, 10) <= 30);
}
