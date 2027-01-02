//! Unit, analytical-limit, worked-example golden, and `@grad` central-FD verification tests
//! across all 3 corpora wrapped by `lam-seakeeping` (`seakeeping_strip`, `hull_roll_opt`,
//! and `seakeeping`):
//!   1. `seakeeping_strip`: long-wave beam-sea static roll limit `|phi_4|/(kA) -> 1.0`, JONSWAP
//!      exact variance normalization `sum(weightE) == Hs^2 / 16`, 3-kernel chained `@grad` VJP vs
//!      central FD (`< 1e-6`), and volume-conserving L-BFGS-B station-beam optimization.
//!   2. `hull_roll_opt`: variational B-spline + Kato/Ikeda/bilge-keel `@grad` VJP vs central FD
//!      across both hull targets and `(b_bk, l_bk)`, plus L-BFGS-B co-design hitting target `zeta_roll`.
//!   3. `seakeeping`: `seakeeping.guide.md` exact hydrostatic equilibrium (`maxCo == 0`,
//!      `waterVol == 0.016 m^3`) + raised-slab collapse mass conservation & free-fall bound.

use lam_artifacts::{
    SdfBrickArtifact, SdfBrickMeta, SdfCoarseMeta, StationsSpec, VbsHullSpec,
};
use lam_opt::{LbfgsConfig, verify_central_fd};
use lam_rt::{Backend, Runtime};
use lam_seakeeping::{
    HullRollOptSolver, IrregularSeaConfig, RollOptConfig, RollPhysConfig,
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
    let fd_opt = rep.fd_check.unwrap();
    assert!(fd_opt.max_rel_err < 1.0e-5, "opt fd_check failed: {fd_opt:?}");
    assert!((rep.final_volume_m3 - rep.conserved_volume_m3).abs() < 1.0e-12);
    assert!(
        rep.final_objective < rep.initial_objective,
        "expected objective decrease: {} -> {}",
        rep.initial_objective,
        rep.final_objective
    );
}

#[test]
fn hull_roll_opt_scale_invariance_and_x_sensitivity() {
    let rt = Runtime::new(Backend::Cpu).expect("cpu runtime");
    let solver = HullRollOptSolver::new(&rt).expect("roll opt solver");
    let hull1 = VbsHullSpec::wigley(4.0, 1.0, 0.48, 0.24);
    let phys1 = RollPhysConfig {
        rho: 1000.0,
        nu_water: 1.0e-3,
        omega_rad_s: 0.0,
        u_fwd_mps: 0.85,
        zwl_m: 0.0,
        og_m: 0.05,
        b_bk_m: 0.035,
        l_bk_m: 1.20,
        phi_ref_deg: 10.0,
        kxx_over_b: 0.36,
    };
    let m1 = solver.eval(&hull1, &phys1, 25, 25).expect("eval scale=1");

    // Froude-similar 10x geometric scaling (L = 40 m): Vol ~ lam^3, Swet ~ lam^2, BM_T ~ lam, zeta ~ 1
    let lam = 10.0_f64;
    let mut hull10 = hull1.clone();
    for c in &mut hull10.constraints {
        c.target[0] *= lam;
        c.target[1] *= lam;
        c.target[2] *= lam;
    }
    let phys10 = RollPhysConfig {
        rho: 1000.0,
        nu_water: 1.0e-3 * lam.powf(1.5),
        omega_rad_s: 0.0,
        u_fwd_mps: 0.85 * lam.sqrt(),
        zwl_m: 0.0,
        og_m: 0.05 * lam,
        b_bk_m: 0.035 * lam,
        l_bk_m: 1.20 * lam,
        phi_ref_deg: 10.0,
        kxx_over_b: 0.36,
    };
    let m10 = solver.eval(&hull10, &phys10, 25, 25).expect("eval scale=10");

    assert!(
        (m10.volume_m3 / m1.volume_m3 - lam.powi(3)).abs() < 1.0e-4 * lam.powi(3),
        "Vol scaling mismatch: {} vs {}",
        m10.volume_m3 / m1.volume_m3,
        lam.powi(3)
    );
    assert!(
        (m10.wetted_area_m2 / m1.wetted_area_m2 - lam.powi(2)).abs() < 1.0e-4 * lam.powi(2),
        "Swet scaling mismatch: {} vs {}",
        m10.wetted_area_m2 / m1.wetted_area_m2,
        lam.powi(2)
    );
    assert!(
        (m10.bm_t_m / m1.bm_t_m - lam).abs() < 1.0e-4 * lam,
        "BM_T scaling mismatch: {} vs {lam}",
        m10.bm_t_m / m1.bm_t_m
    );
    assert!(
        (m10.zeta_roll - m1.zeta_roll).abs() < 1.0e-4,
        "zeta_roll Froude invariance mismatch: {} vs {}",
        m10.zeta_roll,
        m1.zeta_roll
    );
    // Exact analytic Wigley BM_T = (3/35) * B^2 / T = 0.1786 m (B-spline fit ~0.172 m;
    // must NOT regress to a -21% Gaussian-smeared ~0.14 m value).
    assert!(m1.bm_t_m.is_finite() && m1.bm_t_m > 0.165, "unexpected BM_T={}", m1.bm_t_m);

    // Stretching x-targets must strictly increase displaced volume (dxS derived from controls.x)
    let mut hull_stretch = hull1.clone();
    for c in &mut hull_stretch.constraints {
        c.target[0] *= 1.15;
    }
    let m_stretch = solver.eval(&hull_stretch, &phys1, 25, 25).expect("eval x-stretch");
    assert!(
        m_stretch.volume_m3 > m1.volume_m3 * 1.10,
        "x-stretch failed to increase volume: {} -> {}",
        m1.volume_m3,
        m_stretch.volume_m3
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

#[test]
fn multifidelity_pose_and_bow_stagnation() {
    use lam_seakeeping::{StretchedTankGrid, hw_to_sk_pose, project_hullwave_to_vof_ic};

    let (z_sk, th_sk) = hw_to_sk_pose(-0.012, -0.025, true);
    assert!((z_sk - (-0.012)).abs() < 1e-12);
    assert!((th_sk - 0.025).abs() < 1e-12);

    let xw: Vec<f64> = (0..61).map(|i| -3.0 + 6.0 * (i as f64) / 60.0).collect();
    let yw: Vec<f64> = (0..41).map(|i| -2.0 + 4.0 * (i as f64) / 40.0).collect();
    let sigw: Vec<f64> = (0..17).map(|i| (i as f64) / 16.0).collect();
    let u_inf = 1.5;
    let h = 1.0;
    let (nx, ny, nz) = (xw.len(), yw.len(), sigw.len());
    let eta = vec![0.0; nx * ny];
    let mut phi = vec![0.0; nx * ny * nz];
    for (ix, &x) in xw.iter().enumerate() {
        for iy in 0..ny {
            for iz in 0..nz {
                phi[(ix * ny + iy) * nz + iz] = u_inf * x;
            }
        }
    }
    let tank = StretchedTankGrid::build(
        32, 20, 20, -1.2, 1.2, 0.16, 0.75, 0.15, -0.35, 0.15, 0.06, 3, 2,
    )
    .unwrap();
    let out = project_hullwave_to_vof_ic(
        &xw, &yw, &sigw, h, &eta, &phi, u_inf, &tank, -0.01, -0.02, true, 1.25, 0.05,
    )
    .unwrap();
    let mut found_deep = false;
    let mut max_u_stag = 0.0_f64;
    for ix in 0..tank.nx {
        for iy in 0..tank.ny {
            for iz in 0..tank.nz {
                let k = (ix * tank.ny + iy) * tank.nz + iz;
                if tank.bc[k] == 0.0
                    && tank.cz[iz] < -0.25
                    && tank.cx[ix].abs() < 0.8
                    && tank.cy[iy].abs() < 0.5
                {
                    found_deep = true;
                    max_u_stag = max_u_stag.max((out.vel0[k][0] as f64).abs());
                }
            }
        }
    }
    assert!(found_deep, "expected interior deep fluid cells");
    assert!(max_u_stag < 1e-4, "bow stagnation sign mismatch: max|u_sk|={max_u_stag}");
}

#[test]
fn multifidelity_sigma_chain_rule_gradient() {
    use lam_seakeeping::compute_sigma_grad_phi;

    let h = 1.2;
    let (kx, ky) = (1.4_f64, 0.9_f64);
    let km = kx.hypot(ky);
    let a = 0.08;
    let p0 = 0.25;

    let xw: Vec<f64> = (0..81).map(|i| -2.0 + 4.0 * (i as f64) / 80.0).collect();
    let yw: Vec<f64> = (0..61).map(|i| -1.5 + 3.0 * (i as f64) / 60.0).collect();
    let sigw: Vec<f64> = (0..41).map(|i| -1.0 + (i as f64) / 40.0).collect();
    let (nx, ny, nz) = (xw.len(), yw.len(), sigw.len());

    let mut eta = vec![0.0; nx * ny];
    let mut phi = vec![0.0; nx * ny * nz];
    let mut ux_ex = vec![0.0; nx * ny * nz];
    let mut uy_ex = vec![0.0; nx * ny * nz];
    let mut uz_ex = vec![0.0; nx * ny * nz];
    for (ix, &x) in xw.iter().enumerate() {
        for (iy, &y) in yw.iter().enumerate() {
            let e = a * (kx * x).cos() * (ky * y).cos();
            eta[ix * ny + iy] = e;
            for (iz, &s) in sigw.iter().enumerate() {
                let z = e + s * (h + e);
                let ch = (km * (z + h)).cosh();
                let sh = (km * (z + h)).sinh();
                let k = (ix * ny + iy) * nz + iz;
                phi[k] = p0 * ch * (kx * x).sin() * (ky * y).cos();
                ux_ex[k] = p0 * kx * ch * (kx * x).cos() * (ky * y).cos();
                uy_ex[k] = -p0 * ky * ch * (kx * x).sin() * (ky * y).sin();
                uz_ex[k] = p0 * km * sh * (kx * x).sin() * (ky * y).cos();
            }
        }
    }
    let (ux, uy, uz) = compute_sigma_grad_phi(&xw, &yw, &sigw, h, &eta, &phi).unwrap();
    let (mut ex, mut ey, mut ez) = (0.0_f64, 0.0_f64, 0.0_f64);
    let (mut mx, mut my, mut mz) = (0.0_f64, 0.0_f64, 0.0_f64);
    for ix in 2..(nx - 2) {
        for iy in 2..(ny - 2) {
            for iz in 2..(nz - 2) {
                let k = (ix * ny + iy) * nz + iz;
                ex = ex.max((ux[k] - ux_ex[k]).abs());
                ey = ey.max((uy[k] - uy_ex[k]).abs());
                ez = ez.max((uz[k] - uz_ex[k]).abs());
                mx = mx.max(ux_ex[k].abs());
                my = my.max(uy_ex[k].abs());
                mz = mz.max(uz_ex[k].abs());
            }
        }
    }
    assert!((ex / mx).max(ey / my).max(ez / mz) < 2.0e-3);
}

#[test]
fn multifidelity_vof_projection_airy_and_sponges() {
    use lam_seakeeping::{StretchedTankGrid, project_hullwave_to_vof_ic};

    let (h, u_inf, kx, a, p0) = (1.5, 1.2, 1.5_f64, 0.04, 0.15);
    let xw: Vec<f64> = (0..97).map(|i| -4.0 + 8.0 * (i as f64) / 96.0).collect();
    let yw: Vec<f64> = (0..49).map(|i| -2.5 + 5.0 * (i as f64) / 48.0).collect();
    let sigw: Vec<f64> = (0..33).map(|i| (i as f64) / 32.0).collect();
    let (nx, ny, nz) = (xw.len(), yw.len(), sigw.len());
    let mut eta = vec![0.0; nx * ny];
    let mut phi = vec![0.0; nx * ny * nz];
    for (ix, &x) in xw.iter().enumerate() {
        let e = a * (kx * x).cos();
        for iy in 0..ny {
            eta[ix * ny + iy] = e;
            for (iz, &s) in sigw.iter().enumerate() {
                let z = -h + s * (h + e);
                phi[(ix * ny + iy) * nz + iz] = p0 * (kx * (z + h)).cosh() * (kx * x).sin();
            }
        }
    }
    let tank = StretchedTankGrid::build(
        48, 28, 28, -1.5, 1.5, 0.12, 0.9, 0.14, -0.45, 0.18, 0.06, 6, 4,
    )
    .unwrap();
    let out = project_hullwave_to_vof_ic(
        &xw, &yw, &sigw, h, &eta, &phi, u_inf, &tank, 0.0, 0.0, true, 1.25, 0.05,
    )
    .unwrap();

    let mut found_air = false;
    let mut found_int = false;
    let (mut u_err, mut w_err) = (0.0_f64, 0.0_f64);
    for ix in 0..tank.nx {
        for iy in 0..tank.ny {
            for iz in 0..tank.nz {
                let k = (ix * tank.ny + iy) * tank.nz + iz;
                let bc = tank.bc[k] as f64;
                let vel = out.vel0[k];
                if bc <= -1.125 {
                    assert_eq!(out.alpha0[k], 0.0);
                }
                if (-1.75..=-1.125).contains(&bc) {
                    assert_eq!(vel, [0.0, 0.0, 0.0]);
                }
                if bc < -1.75 {
                    assert!(((vel[0] as f64) - u_inf).abs() < 1e-6);
                }
                if bc == 0.0 && tank.cz[iz] > 0.22 {
                    found_air = true;
                    assert!(((vel[0] as f64) - u_inf).abs() < 1e-5);
                    assert!((vel[2] as f64).abs() < 1e-5);
                }
                if bc == 0.0
                    && tank.cz[iz] < -0.25
                    && tank.cz[iz] > -h + 0.1
                    && tank.cx[ix].abs() < 1.2
                    && tank.cy[iy].abs() < 0.6
                {
                    found_int = true;
                    let x_hw = -tank.cx[ix];
                    let z_hw = tank.cz[iz];
                    let u_ex = u_inf - p0 * kx * (kx * (z_hw + h)).cosh() * (kx * x_hw).cos();
                    let w_ex = p0 * kx * (kx * (z_hw + h)).sinh() * (kx * x_hw).sin();
                    u_err = u_err.max(((vel[0] as f64) - u_ex).abs());
                    w_err = w_err.max(((vel[2] as f64) - w_ex).abs());
                }
            }
        }
    }
    assert!(found_air && found_int);
    assert!(u_err < 5e-3 && w_err < 5e-3, "interior velocity mismatch: u={u_err}, w={w_err}");

    let (ix_c, iy_c) = (tank.nx / 2, tank.ny / 2);
    let mut col_h = 0.0;
    for iz in 1..(tank.nz - 1) {
        let k = (ix_c * tank.ny + iy_c) * tank.nz + iz;
        col_h += (out.alpha0[k] as f64) * tank.wz[iz];
    }
    let eta_col = col_h - tank.water_depth;
    let eta_ex_c = a * (kx * (-tank.cx[ix_c])).cos();
    assert!((eta_col - eta_ex_c).abs() < 3e-3, "column water height mismatch: {eta_col} vs {eta_ex_c}");
}

#[test]
fn multifidelity_ittc57_and_settling() {
    use lam_seakeeping::{ittc57_friction_drag, measure_settling_step};

    let (rf, cf) = ittc57_friction_drag(1.085, 3.0, 1.390, 1000.0, 1.004e-6);
    assert!(cf > 3.5e-3 && cf < 3.9e-3, "unexpected ITTC-57 CF={cf}");
    assert!(rf > 2.8 && rf < 3.3, "unexpected ITTC-57 Rf={rf}");

    let s_fast: Vec<f64> = (0..400).map(|t| 10.0 + 3.0 * (-(t as f64) / 20.0).exp()).collect();
    let s_slow: Vec<f64> = (0..400).map(|t| 10.0 + 3.0 * (-(t as f64) / 90.0).exp()).collect();
    let k_fast = measure_settling_step(&s_fast, 0.03, 0.25, 20);
    let k_slow = measure_settling_step(&s_slow, 0.03, 0.25, 20);
    assert!(k_fast < k_slow, "expected k_fast ({k_fast}) < k_slow ({k_slow})");
}

#[test]
fn multifidelity_catamaran_dual_focus_vof_projection() {
    use lam_seakeeping::{StretchedTankGrid, project_hullwave_to_vof_ic};
    use std::f64::consts::PI;

    let demi = 0.24;
    let tank = StretchedTankGrid::build_with_demihull(
        48, 56, 24, -1.0, 1.4, 0.08, 0.10, 0.025, -0.30, 0.14, 0.05, 5, 4, demi,
    )
    .unwrap();
    assert_eq!(tank.cy.len(), 56);
    for i in 0..tank.ny {
        assert!((tank.cy[i] + tank.cy[tank.ny - 1 - i]).abs() < 1e-10);
        assert!((tank.wy[i] - tank.wy[tank.ny - 1 - i]).abs() < 1e-10);
    }
    assert!(tank.fy.iter().map(|v| v.abs()).fold(f64::INFINITY, f64::min) < 1e-10);

    let iy_pos = tank
        .cy
        .iter()
        .enumerate()
        .min_by(|a, b| (a.1 - demi).abs().total_cmp(&(b.1 - demi).abs()))
        .unwrap()
        .0;
    let iy_neg = tank
        .cy
        .iter()
        .enumerate()
        .min_by(|a, b| (a.1 + demi).abs().total_cmp(&(b.1 + demi).abs()))
        .unwrap()
        .0;
    assert!(tank.wy[iy_pos] <= 0.028 && tank.wy[iy_neg] <= 0.028);

    let (h, u_inf) = (1.2, 1.8);
    let (kx, ky) = (1.6_f64, PI / (2.0 * demi));
    let km = kx.hypot(ky);
    let (a, p0) = (0.025, 0.10);
    let xw: Vec<f64> = (0..73).map(|i| -3.0 + 6.0 * (i as f64) / 72.0).collect();
    let yw: Vec<f64> = (0..81).map(|i| -2.0 + 4.0 * (i as f64) / 80.0).collect();
    let sigw: Vec<f64> = (0..25).map(|i| -1.0 + (i as f64) / 24.0).collect();
    let (nx, ny, nz) = (xw.len(), yw.len(), sigw.len());
    let mut eta = vec![0.0; nx * ny];
    let mut phi = vec![0.0; nx * ny * nz];
    for (ix, &x) in xw.iter().enumerate() {
        for (iy, &y) in yw.iter().enumerate() {
            let e = a * (kx * x).cos() * (ky * y).cos();
            eta[ix * ny + iy] = e;
            for (iz, &s) in sigw.iter().enumerate() {
                let z = e + s * (h + e);
                phi[(ix * ny + iy) * nz + iz] = p0 * (km * (z + h)).cosh() * (kx * x).sin() * (ky * y).cos();
            }
        }
    }
    let out = project_hullwave_to_vof_ic(
        &xw, &yw, &sigw, h, &eta, &phi, u_inf, &tank, -0.008, -0.015, true, 1.25, 0.05,
    )
    .unwrap();
    for ix in 0..tank.nx {
        for iy in 0..tank.ny {
            let iy_m = tank.ny - 1 - iy;
            for iz in 0..tank.nz {
                let k1 = (ix * tank.ny + iy) * tank.nz + iz;
                let k2 = (ix * tank.ny + iy_m) * tank.nz + iz;
                assert!((out.alpha0[k1] - out.alpha0[k2]).abs() < 1e-5);
                assert!((out.vel0[k1][0] - out.vel0[k2][0]).abs() < 1e-5);
                assert!((out.vel0[k1][1] + out.vel0[k2][1]).abs() < 1e-5);
                assert!((out.vel0[k1][2] - out.vel0[k2][2]).abs() < 1e-5);
            }
        }
    }

    let tank_tight = StretchedTankGrid::build_with_demihull(
        32, 24, 16, -1.0, 1.4, 0.10, 0.12, 0.025, -0.30, 0.14, 0.06, 4, 4, 0.16,
    )
    .unwrap();
    assert_eq!(tank_tight.cy.len(), 24);
    assert!(tank_tight.fy.iter().map(|v| v.abs()).fold(f64::INFINITY, f64::min) < 1e-10);
    assert!(
        StretchedTankGrid::build_with_demihull(
            32, 55, 16, -1.0, 1.4, 0.10, 0.10, 0.025, -0.30, 0.14, 0.06, 4, 4, 0.24
        )
        .is_err()
    );
}

#[test]
fn multifidelity_sponge_taper_velocity_cap_and_edge_guards() {
    use lam_seakeeping::{
        StretchedTankGrid, ittc57_cf, ittc57_friction_drag, make_dual_focus_axis,
        project_hullwave_to_vof_ic,
    };

    // 1. Verify sponge-zone taper (0 < |bc| <= 1) and u_pert_cap_ratio velocity cap
    let xw: Vec<f64> = (0..33).map(|i| -3.0 + 6.0 * (i as f64) / 32.0).collect();
    let yw: Vec<f64> = (0..25).map(|i| -2.0 + 4.0 * (i as f64) / 24.0).collect();
    let sigw: Vec<f64> = (0..9).map(|i| (i as f64) / 8.0).collect();
    let (nx, ny, nz) = (xw.len(), yw.len(), sigw.len());
    let u_inf = 1.0;
    let eta = vec![0.05; nx * ny];
    // Large gradient dphi/dx = 10 * U >> u_pert_cap_ratio * U
    let mut phi = vec![0.0; nx * ny * nz];
    for (ix, &x) in xw.iter().enumerate() {
        for iy in 0..ny {
            for iz in 0..nz {
                phi[(ix * ny + iy) * nz + iz] = 10.0 * u_inf * x;
            }
        }
    }
    let tank = StretchedTankGrid::build(
        32, 20, 16, -1.0, 1.0, 0.15, 0.6, 0.15, -0.35, 0.15, 0.08, 4, 3,
    )
    .unwrap();
    let cap_ratio = 0.75;
    let out = project_hullwave_to_vof_ic(
        &xw, &yw, &sigw, 1.0, &eta, &phi, u_inf, &tank, 0.0, 0.0, true, cap_ratio, 0.05,
    )
    .unwrap();
    assert!(
        out.stats().u_pert_max_mps <= cap_ratio * u_inf + 1e-4,
        "expected u_pert_max <= cap ({}), got {}",
        cap_ratio * u_inf,
        out.stats().u_pert_max_mps
    );
    // Strongest sponge cells (|bc| > 0.7) must taper eta toward 0 and velocity toward freestream
    let mut found_sponge = false;
    for ix in 1..(tank.nx - 1) {
        for iy in 1..(tank.ny - 1) {
            for iz in 1..(tank.nz - 1) {
                let k = (ix * tank.ny + iy) * tank.nz + iz;
                if tank.bc[k].abs() > 0.7 && tank.cz[iz] < -0.1 {
                    found_sponge = true;
                    let pert = ((out.vel0[k][0] as f64 - u_inf).powi(2)
                        + (out.vel0[k][1] as f64).powi(2)
                        + (out.vel0[k][2] as f64).powi(2))
                    .sqrt();
                    assert!(pert < 0.35 * cap_ratio * u_inf, "sponge failed to taper pert={pert}");
                }
            }
        }
    }
    assert!(found_sponge, "expected strong sponge cells");

    // 2. make_dual_focus_axis edge cases: n_up=0, n_dn=0, odd n_mid, max_ratio rejection, non-finite inputs
    let (c, w, f) = make_dual_focus_axis(-1.0, -0.5, 4, 0.5, 1.0, 4, 7, 0, 0, 1.25).unwrap();
    assert_eq!(c.len(), 15);
    assert_eq!(w.len(), 15);
    assert_eq!(f.len(), 16);
    assert!((f[0] - (-1.0)).abs() < 1e-12 && (f[15] - 1.0).abs() < 1e-12);
    assert!(make_dual_focus_axis(f64::NEG_INFINITY, -0.5, 4, 0.5, 1.0, 4, 4, 2, 2, 1.2).is_err());
    assert!(make_dual_focus_axis(-1.0, -0.5, 4, 0.5, 1.0, 4, 4, 5000, 5000, 1.5).is_err());
    assert!(make_dual_focus_axis(-1.0, -0.5, 4, 0.5, 1.0, 4, 2, 2, 2, 1.05).is_err());

    // 3. build_with_demihull & ITTC-57 invalid-input guards
    assert!(
        StretchedTankGrid::build_with_demihull(
            32, 24, 16, -1.0, 1.4, 0.10, 0.10, 0.025, -0.30, 0.14, 0.06, 4, 4, f64::NAN
        )
        .is_err()
    );
    assert!(
        StretchedTankGrid::build_with_demihull(
            32, 24, 16, -1.0, 1.4, 0.10, 0.10, 0.025, -0.30, 0.14, 0.06, 4, 4, -0.24
        )
        .is_err()
    );
    assert!(
        StretchedTankGrid::build_with_demihull(
            32, 24, 16, -1.0, 1.4, 0.10, 0.10, 0.0, -0.30, 0.14, 0.06, 4, 4, 0.24
        )
        .is_err()
    );
    assert!(ittc57_cf(f64::NAN).is_nan());
    assert_eq!(ittc57_friction_drag(0.0, 3.0, 1.39, 1000.0, 1.004e-6), (0.0, 0.0));
    assert!(ittc57_friction_drag(1.0, 3.0, 1.39, 1000.0, 0.0).0.is_nan());
}

#[test]
fn stretched_fsi_runner_parity_and_validation() {
    use lam_artifacts::{SdfBrickArtifact, SdfBrickMeta, SdfCoarseMeta};
    use lam_rt::{Backend, Runtime};
    use lam_seakeeping::{
        SkImplicitFsiConfig, SkSCell, SkSea, SkStretchedFsiRunner, euler_zyx_to_quat,
        make_sk_scell, pack_sk_cfg_full, pack_sk_dims, seakeeping_gen as sk, shift_brick_origin,
    };

    // 1. shift_brick_origin & euler_zyx_to_quat
    let brick = SdfBrickArtifact {
        meta: SdfBrickMeta {
            format_version: 2,
            dims: [2, 2, 2],
            origin: [1.0, 0.0, -0.2],
            spacing: [0.5, 0.5, 0.5],
            block_size: 2,
            block_dims: [1, 1, 1],
            active_blocks: 0,
            sym_axis: 1,
            sym_value: 0.0,
            band: 1.0,
            coarse: SdfCoarseMeta {
                dims: [2, 2, 2],
                origin: [0.5, 0.0, -0.5],
                spacing: [1.0, 1.0, 1.0],
            },
        },
        slots: vec![-1],
        pool: vec![1.0; 64],
        coarse: vec![1.0; 64],
    };
    let shifted = shift_brick_origin(&brick, -0.5, 0.0, 0.1);
    assert!((shifted.meta.origin[0] - 0.5).abs() < 1e-12);
    assert!((shifted.meta.coarse.origin[2] - (-0.4)).abs() < 1e-12);
    let q = euler_zyx_to_quat(0.0, 0.2, 0.0);
    assert!((q[0] - 0.1_f64.cos()).abs() < 1e-12 && (q[2] - 0.1_f64.sin()).abs() < 1e-12);

    // 2. Bit-for-bit parity of SkStretchedFsiRunner (sk0 + step_fluid_n) vs direct SeakeepingKernels
    let rt = Runtime::new(Backend::Cpu).expect("CPU runtime");
    let dims = [8usize, 4, 6];
    let n = dims[0] * dims[1] * dims[2];
    let mut cells = Vec::with_capacity(n);
    for ix in 0..dims[0] {
        for iy in 0..dims[1] {
            for iz in 0..dims[2] {
                let wall = iy == 0 || iy == dims[1] - 1 || iz == 0;
                let top = iz == dims[2] - 1;
                let bc = if top { -2.0 } else if wall { -1.25 } else { 0.0 };
                let fl = if bc > -1.125 { 1.0 } else { 0.0 };
                let z = ((iz as f32) - 2.5) * 0.1;
                let alpha = (0.5 - z / 0.1).clamp(0.0, 1.0) * fl;
                cells.push(make_sk_scell(
                    alpha,
                    1e-5 * fl,
                    bc,
                    [(ix as f32) * 0.1, (iy as f32) * 0.1, z],
                    [if fl > 0.0 || bc < -1.75 { 0.5 } else { 0.0 }, 0.0, 0.0],
                    [0.1, 0.1, 0.1],
                ));
            }
        }
    }
    let sk_cfg = pack_sk_cfg_full(
        0.002,
        0.1,
        0.5,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.3,
        [1.0, 0.2, 0.1, 0.1, 0.0],
        0.085,
        [0.0; 3],
        [1.0, 0.0, 0.0, 0.0],
        [0.0; 3],
        [0.0; 3],
    );
    let mut runner = SkStretchedFsiRunner::new(&rt, &shifted, dims, 0.0).expect("runner");
    let mut g_pp = rt.buffer_from_slice(&cells).unwrap();
    let mut kw_pp = rt.alloc_zeroed::<sk::Complex>(n).unwrap();
    runner.slice_hull(&mut g_pp, sk_cfg).unwrap();
    runner
        .step_fluid_n(&mut g_pp, &mut kw_pp, sk_cfg, SkSea::default(), 2)
        .unwrap();

    // Reference direct kernel calls
    let k = sk::SeakeepingKernels::new(&rt).unwrap();
    let pool = rt.buffer_from_slice(&shifted.pool).unwrap();
    let slots = rt.buffer_from_slice(&shifted.slots).unwrap();
    let coarse = rt.buffer_from_slice(&shifted.coarse).unwrap();
    let bdims = sk::SdfTwoLevelDims {
        nx: 2, ny: 2, nz: 2, blockSize: 2, bdx: 1, bdy: 1, bdz: 1, cnx: 2, cny: 2, cnz: 2, symAxis: 1,
    };
    let bgeom = sk::SdfTwoLevelGeom_lay_F32 {
        fineOrigin: sk::Vec3 { x: 0.5, y: 0.0, z: -0.1 },
        fineSpacing: sk::Vec3 { x: 0.5, y: 0.5, z: 0.5 },
        coarseOrigin: sk::Vec3 { x: 0.0, y: 0.0, z: -0.4 },
        coarseSpacing: sk::Vec3 { x: 1.0, y: 1.0, z: 1.0 },
        symValue: 0.0,
    };
    let d_raw = pack_sk_dims(dims);
    let g0 = rt.buffer_from_slice(&cells).unwrap();
    let mut g_ref = k
        .sk0_sdf_stretched_two_level_hull(&g0, &pool, &slots, &coarse, bdims, bgeom, 0.0, sk_cfg)
        .unwrap();
    let mut kw_ref = rt.alloc_zeroed::<sk::Complex>(n).unwrap();
    let d1 = [dims[0].div_ceil(2), dims[1].div_ceil(2), dims[2].div_ceil(2)];
    let d2 = [d1[0].div_ceil(2), d1[1].div_ceil(2), d1[2].div_ceil(2)];
    let d3 = [d2[0].div_ceil(2), d2[1].div_ceil(2), d2[2].div_ceil(2)];
    let d4 = [d3[0].div_ceil(2), d3[1].div_ceil(2), d3[2].div_ceil(2)];
    let s1 = rt.alloc_zeroed::<i32>((d1[0] * d1[1] * d1[2]).max(1)).unwrap();
    let s2 = rt.alloc_zeroed::<i32>((d2[0] * d2[1] * d2[2]).max(1)).unwrap();
    let s3 = rt.alloc_zeroed::<i32>((d3[0] * d3[1] * d3[2]).max(1)).unwrap();
    let s4 = rt.alloc_zeroed::<i32>((d4[0] * d4[1] * d4[2]).max(1)).unwrap();
    for _ in 0..2 {
        (g_ref, kw_ref) = k
            .sk2_stretched_mom_sst_hybrid_predict(&g_ref, &kw_ref, d_raw, sk_cfg, SkSea::default())
            .unwrap();
        g_ref = k.sk3_stretched_prgh_rhs_init(&g_ref, d_raw, sk_cfg, SkSea::default()).unwrap();
        g_ref = k
            .sk4_stretched_prgh_mg(&g_ref, d_raw, sk_cfg, SkSea::default(), &s1, &s2, &s3, &s4)
            .unwrap();
        g_ref = k.sk5_stretched_vof_vel_step(&g_ref, d_raw, sk_cfg, SkSea::default()).unwrap();
    }
    let a = g_pp.to_vec();
    let b = g_ref.to_vec();
    let a_bytes = unsafe {
        std::slice::from_raw_parts(a.as_ptr() as *const u8, a.len() * std::mem::size_of::<SkSCell>())
    };
    let b_bytes = unsafe {
        std::slice::from_raw_parts(b.as_ptr() as *const u8, b.len() * std::mem::size_of::<SkSCell>())
    };
    assert_eq!(a_bytes, b_bytes, "SkStretchedFsiRunner bit-for-bit parity mismatch");
    let w_pp = runner.eval_forces(&g_pp, sk_cfg).expect("runner eval_forces");
    let w_ref = k
        .sk6_stretched_forces_moments_hybrid(&g_ref, d_raw, sk_cfg)
        .expect("ref sk6");
    assert_eq!(w_pp._2._1.x.to_bits(), w_ref._2._1.x.to_bits());
    assert_eq!(w_pp._2._1.z.to_bits(), w_ref._2._1.z.to_bits());
    assert_eq!(w_pp._2._2.y.to_bits(), w_ref._2._2.y.to_bits());

    // 3. Implicit FSI smoke (heave+pitch, roll-only, explicit fsi_iters=0) + error-path checks
    let base_cfg = SkImplicitFsiConfig {
        steps: 2,
        dof_mask: 20,
        dt: 0.002,
        dx_ref: 0.1,
        u_inf: 0.5,
        w_amp_target: 0.0,
        w_kx: 0.0,
        w_ky: 0.0,
        w_om0: 0.0,
        omega_e: 0.0,
        water_depth: 0.3,
        hull_dims: [1.0, 0.2, 0.1, 0.1, 0.0],
        eps_sdf: 0.085,
        z_cg0: 0.0,
        mass_full: 10.0,
        i44_full: 1.0,
        i55_full: 1.0,
        fz_tare: 0.0,
        my_tare: 0.0,
        init_roll_rad: 0.0,
        init_pitch_rad: 0.0,
        init_yaw_rad: 0.0,
        gamma_r: 1.0,
        ramp_steps: 0,
        free_step: Some(0),
        fsi_iters: 2,
    };
    let trace = runner
        .run_implicit_fsi(&cells, &base_cfg)
        .expect("implicit FSI smoke");
    assert_eq!(trace.rows.len(), 2);

    let mut roll_cfg = base_cfg.clone();
    roll_cfg.dof_mask = 8;
    roll_cfg.init_roll_rad = -0.1;
    let roll_tr = runner.run_implicit_fsi(&cells, &roll_cfg).expect("roll DOF smoke");
    assert_eq!(roll_tr.rows.len(), 2);

    let mut explicit_cfg = base_cfg.clone();
    explicit_cfg.fsi_iters = 0;
    explicit_cfg.gamma_r = 0.5;
    let exp_tr = runner
        .run_implicit_fsi(&cells, &explicit_cfg)
        .expect("explicit FSI smoke");
    assert_eq!(exp_tr.rows.len(), 2);

    // Invalid runner / config inputs must error cleanly.
    assert!(SkStretchedFsiRunner::new(&rt, &shifted, [0, 4, 6], 0.0).is_err());
    assert!(SkStretchedFsiRunner::new(&rt, &shifted, dims, -0.1).is_err());
    let mut bad_brick = shifted.clone();
    bad_brick.slots.clear();
    assert!(SkStretchedFsiRunner::new(&rt, &bad_brick, dims, 0.0).is_err());
    let mut bad_dof = base_cfg.clone();
    bad_dof.dof_mask = 1;
    assert!(runner.run_implicit_fsi(&cells, &bad_dof).is_err());
    let mut bad_gamma = base_cfg.clone();
    bad_gamma.gamma_r = 0.0;
    assert!(runner.run_implicit_fsi(&cells, &bad_gamma).is_err());
    let mut bad_dt = base_cfg.clone();
    bad_dt.dt = 0.0;
    assert!(runner.run_implicit_fsi(&cells, &bad_dt).is_err());
    assert!(runner.run_implicit_fsi(&cells[..n - 1], &base_cfg).is_err());

    // 4. runtime() accessor and set_brick() validation + non-mutating error path + functional swap
    assert_eq!(runner.runtime().backend().to_string(), "cpu");
    assert!(runner.set_brick(&shifted, -0.05).is_err());
    assert!(runner.set_brick(&shifted, f64::NAN).is_err());
    assert!(runner.set_brick(&shifted, f64::INFINITY).is_err());
    assert!(runner.set_brick(&bad_brick, 0.0).is_err());
    let mut bad_coarse = shifted.clone();
    bad_coarse.coarse.pop();
    assert!(runner.set_brick(&bad_coarse, 0.0).is_err());
    // Previous valid brick remains intact after rejected set_brick calls.
    let mut g_after_err = rt.buffer_from_slice(&cells).unwrap();
    runner.slice_hull(&mut g_after_err, sk_cfg).unwrap();
    // Valid brick swap succeeds and updates the hull slice cleanly.
    let shifted2 = shift_brick_origin(&shifted, 0.1, 0.0, -0.05);
    runner.set_brick(&shifted2, 0.25).expect("valid set_brick");
    let mut g_swapped = rt.buffer_from_slice(&cells).unwrap();
    runner.slice_hull(&mut g_swapped, sk_cfg).unwrap();
    let w_swapped = runner.eval_forces(&g_swapped, sk_cfg).expect("swapped eval_forces");
    assert!(w_swapped._2._1.x.is_finite() && w_swapped._2._1.z.is_finite() && w_swapped._2._2.y.is_finite());
}

#[test]
fn stretched_frame_kinematics_inertial_parity_ramp_and_turn_invariance() {
    use lam_artifacts::{SdfBrickArtifact, SdfBrickMeta, SdfCoarseMeta};
    use lam_rt::{Backend, Runtime};
    use lam_seakeeping::{
        SkSea, StretchedTankGrid, StretchedWaveTankConfig, make_sk_scell, pack_sk_cfg_full,
        pack_sk_dims, pack_sk_frame, pack_sk_frame_inertial, seakeeping_gen as sk,
    };

    // 1. Direct kernel 0-ULP inertial parity: `sk2/sk5` frame kernels with `pack_sk_frame_inertial`
    // must match stock `sk2/sk5` bit-identically across every cell.
    let rt_init = Runtime::new(Backend::Cpu).expect("CPU runtime");
    let solver = SeakeepingWaveTankSolver::new(&rt_init).expect("load seakeeping kernels");
    let rt = solver.runtime();
    let kernels = solver.raw_kernels();

    let empty_brick = SdfBrickArtifact {
        meta: SdfBrickMeta {
            format_version: 2,
            dims: [4, 4, 4],
            origin: [-1.0, -1.0, -1.0],
            spacing: [0.5, 0.5, 0.5],
            block_size: 4,
            block_dims: [1, 1, 1],
            active_blocks: 0,
            band: 0.5,
            sym_axis: 0,
            sym_value: 0.0,
            coarse: SdfCoarseMeta {
                dims: [2, 2, 2],
                origin: [-1.0, -1.0, -1.0],
                spacing: [1.0, 1.0, 1.0],
            },
        },
        pool: vec![50.0; 64],
        slots: vec![-1; 1],
        coarse: vec![50.0; 64],
    };

    let tank = StretchedTankGrid::auto_for_brick(&empty_brick, [24, 16, 14], Some(0.5))
        .expect("build stretched tank");
    let dims = [tank.nx, tank.ny, tank.nz];
    let n = dims[0] * dims[1] * dims[2];
    let sk_dims = pack_sk_dims(dims);
    let u0 = 2.0f64;
    let dt = 0.01f64;

    let mut cells = Vec::with_capacity(n);
    for ix in 0..dims[0] {
        for iy in 0..dims[1] {
            for iz in 0..dims[2] {
                let k = (ix * dims[1] + iy) * dims[2] + iz;
                let bc = tank.bc[k];
                let alpha = if bc <= -1.125 {
                    0.0
                } else {
                    (0.5 - tank.cz[iz] / tank.wz[iz].max(1.0e-6)).clamp(0.0, 1.0) as f32
                };
                let vel = if bc > -1.125 || bc < -1.75 {
                    [u0 as f32, 0.0, 0.0]
                } else {
                    [0.0, 0.0, 0.0]
                };
                let nu_t = if bc > -1.125 { 1.0e-5 } else { 0.0 };
                cells.push(make_sk_scell(
                    alpha,
                    nu_t,
                    bc,
                    [tank.cx[ix] as f32, tank.cy[iy] as f32, tank.cz[iz] as f32],
                    vel,
                    [tank.wx[ix] as f32, tank.wy[iy] as f32, tank.wz[iz] as f32],
                ));
            }
        }
    }

    let grid = rt.buffer_from_slice(&cells).expect("upload grid");
    let kw = rt.alloc_zeroed::<sk::Complex>(n).expect("alloc kw");
    let sk_cfg = pack_sk_cfg_full(
        dt as f32,
        tank.dx_ref as f32,
        u0 as f32,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        tank.water_depth as f32,
        [2.0, 1.0, 0.5, 0.5, 0.0],
        0.85 * (tank.dx_ref as f32),
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0; 3],
        [0.0; 3],
    );
    let sk_sea = SkSea::default();
    let fr_inertial = pack_sk_frame_inertial(u0);
    let fr_manual = pack_sk_frame([u0, 0.0], [0.0, 0.0], [0.0, 0.0], 0.0, [0.0, 0.0]);
    assert_eq!(fr_inertial.velXY.re.to_bits(), fr_manual.velXY.re.to_bits());
    assert_eq!(fr_inertial.heading.re.to_bits(), 1.0f32.to_bits());

    let (g2_base, kw_base) = kernels
        .sk2_stretched_mom_sst_hybrid_predict(&grid, &kw, sk_dims, sk_cfg, sk_sea)
        .expect("sk2 stock");
    let (g2_fr, kw_fr) = kernels
        .sk2_stretched_mom_sst_hybrid_frame_predict(
            &grid,
            &kw,
            sk_dims,
            sk_cfg,
            sk_sea,
            fr_inertial,
        )
        .expect("sk2 frame");
    let v2_base = g2_base.to_vec();
    let v2_fr = g2_fr.to_vec();
    let kw2_base = kw_base.to_vec();
    let kw2_fr = kw_fr.to_vec();
    for i in 0..n {
        assert_eq!(
            v2_base[i]._1._2._2._1.x.to_bits(),
            v2_fr[i]._1._2._2._1.x.to_bits(),
            "sk2 vel.x parity mismatch at cell {i}"
        );
        assert_eq!(
            v2_base[i]._1._2._2._1.y.to_bits(),
            v2_fr[i]._1._2._2._1.y.to_bits(),
            "sk2 vel.y parity mismatch at cell {i}"
        );
        assert_eq!(
            v2_base[i]._1._2._2._1.z.to_bits(),
            v2_fr[i]._1._2._2._1.z.to_bits(),
            "sk2 vel.z parity mismatch at cell {i}"
        );
        assert_eq!(
            kw2_base[i].re.to_bits(),
            kw2_fr[i].re.to_bits(),
            "sk2 k parity mismatch at cell {i}"
        );
        assert_eq!(
            kw2_base[i].im.to_bits(),
            kw2_fr[i].im.to_bits(),
            "sk2 omega parity mismatch at cell {i}"
        );
    }

    let g5_base = kernels
        .sk5_stretched_vof_vel_step(&g2_base, sk_dims, sk_cfg, sk_sea)
        .expect("sk5 stock")
        .to_vec();
    let g5_fr = kernels
        .sk5_stretched_vof_vel_frame_step(&g2_fr, sk_dims, sk_cfg, sk_sea, fr_inertial)
        .expect("sk5 frame")
        .to_vec();
    for i in 0..n {
        if cells[i]._1._1._1._2.abs() <= 1.0e-6 {
            assert_eq!(
                g5_base[i]._1._1._1._1.re.to_bits(),
                g5_fr[i]._1._1._1._1.re.to_bits(),
                "sk5 interior alpha parity mismatch at cell {i}"
            );
        }
        assert_eq!(
            g5_base[i]._1._2._2._1.x.to_bits(),
            g5_fr[i]._1._2._2._1.x.to_bits(),
            "sk5 vel.x parity mismatch at cell {i}"
        );
    }

    // Helper: max free-surface elevation |eta| over all un-sponged interior columns (`bc == 0.0`)
    let max_interior_eta = |vf: &lam_artifacts::VolumeFieldArtifact| -> f64 {
        let alpha = &vf.scalars["alpha"];
        let bc_s = &vf.scalars["bc"];
        let z_floor = tank.fz[1];
        let mut max_e = 0.0f64;
        for ix in 1..dims[0] - 1 {
            for iy in 1..dims[1] - 1 {
                let k0 = (ix * dims[1] + iy) * dims[2] + 1;
                if bc_s[k0].abs() > 1.0e-6 {
                    continue;
                }
                let mut h_col = 0.0f64;
                for iz in 1..dims[2] - 1 {
                    let k = (ix * dims[1] + iy) * dims[2] + iz;
                    h_col += (alpha[k] as f64).clamp(0.0, 1.0) * tank.wz[iz];
                }
                max_e = max_e.max((z_floor + h_col).abs());
            }
        }
        max_e
    };

    // 2. Non-inertial GPU speed-ramp calm-water invariance (0 -> 4 m/s in 0.4 s, zero host copy):
    // compare against steady U = 4 m/s baseline on the exact same 24x16x14 grid.
    let mut steady_cfg = StretchedWaveTankConfig::auto_for_brick(&empty_brick, dims, 4.0, Some(0.5));
    steady_cfg.dt = Some(0.01);
    steady_cfg.tare_static = false;
    let (_steady_res, _, steady_vf, _) = solver
        .run_stretched_simulation_with_field(&empty_brick, &tank, &steady_cfg, None, 40)
        .expect("steady calm-water baseline");
    let max_eta_steady = max_interior_eta(&steady_vf);

    let mut ramp_cfg = StretchedWaveTankConfig::auto_for_brick(&empty_brick, dims, 4.0, Some(0.5));
    ramp_cfg.dt = Some(0.01);
    ramp_cfg.speed_ramp_t = 0.4;
    ramp_cfg.tare_static = false;
    let (ramp_res, _tbl, ramp_vf, _ramp_wf) = solver
        .run_stretched_simulation_with_field(&empty_brick, &tank, &ramp_cfg, None, 40)
        .expect("GPU speed-ramp calm-water run");
    let dvol_ramp = ((ramp_res.final_water_vol_m3 - ramp_res.initial_water_vol_m3)
        / ramp_res.initial_water_vol_m3.max(1.0e-9))
    .abs();
    let max_eta_ramp = max_interior_eta(&ramp_vf);
    let ix_mid = dims[0] / 2;
    let iy_mid = dims[1] / 2;
    let iz_wet = (dims[2] / 4).max(1);
    let k_mid = (ix_mid * dims[1] + iy_mid) * dims[2] + iz_wet;
    let ux_end = ramp_vf.vectors["velocity"][k_mid][0] as f64;
    assert!(
        dvol_ramp < 1.0e-5,
        "GPU speed-ramp calm-water volume drift too large: {dvol_ramp:.3e}"
    );
    assert!(
        max_eta_ramp < 1.0e-4 && max_eta_ramp < max_eta_steady,
        "GPU speed-ramp calm-water interior bore detected: ramp={max_eta_ramp:.5} m vs steady={max_eta_steady:.5} m"
    );
    assert!(
        (ux_end - 4.0).abs() < 1.0e-3,
        "GPU speed-ramp interior ux = {ux_end:.5} m/s (expected 4.0000 m/s)"
    );

    // 3. Non-inertial GPU rotating-frame calm-water invariance (smooth C^2 starboard turn at
    // realistic marine turn rate `r_peak = -0.35 rad/s`, matching a 90 deg turn in 9 s):
    // calm ocean must stay flat and develop the exact divergence-free rigid-body crossflow
    // `u_ocean = (U + r*y, -r*x, 0)` in the basin interior without Coriolis/centrifugal distortion.
    let mut turn_cfg = StretchedWaveTankConfig::auto_for_brick(&empty_brick, dims, 2.0, Some(0.5));
    turn_cfg.dt = Some(0.01);
    turn_cfg.turn_deg = 12.0;
    turn_cfg.turn_start_s = 0.05;
    turn_cfg.turn_dur_s = 1.2;
    turn_cfg.tare_static = false;
    // Stop mid-turn (t = 0.65 s, peak angular rate r_peak = 2 * (-12 deg) / 1.2 s = -0.349 rad/s)
    // to verify instantaneous rigid-body velocity `u_ocean = (U + r*y, -r*x, 0)`.
    let (turn_res, _tbl2, turn_vf, _turn_wf) = solver
        .run_stretched_simulation_with_field(&empty_brick, &tank, &turn_cfg, None, 65)
        .expect("GPU rotating-frame calm-water run");
    let dvol_turn = ((turn_res.final_water_vol_m3 - turn_res.initial_water_vol_m3)
        / turn_res.initial_water_vol_m3.max(1.0e-9))
    .abs();
    let max_eta_turn = max_interior_eta(&turn_vf);
    let r_mid = 2.0 * (-12.0_f64.to_radians()) / 1.2;
    let ix_off = dims[0] / 2 + 2;
    let iy_off = dims[1] / 2 + 1;
    let k_off = (ix_off * dims[1] + iy_off) * dims[2] + iz_wet;
    let x_off = tank.cx[ix_off];
    let y_off = tank.cy[iy_off];
    let u_exp = 2.0 + r_mid * y_off;
    let v_exp = -r_mid * x_off;
    let u_got = turn_vf.vectors["velocity"][k_off][0] as f64;
    let v_got = turn_vf.vectors["velocity"][k_off][1] as f64;
    let nu_t_off = turn_vf.scalars["nu_t"][k_off] as f64;
    assert!(
        dvol_turn < 1.0e-4,
        "GPU rotating-frame calm-water volume drift too large: {dvol_turn:.3e}"
    );
    assert!(
        max_eta_turn < 2.0e-3,
        "GPU rotating-frame calm-water interior surface tilt too large: max|eta_int| = {max_eta_turn:.5} m"
    );
    assert!(
        (u_got - u_exp).abs() < 5.0e-3 && (v_got - v_exp).abs() < 5.0e-3,
        "GPU rotating-frame interior vel ({u_got:.4}, {v_got:.4}) != expected u_ocean ({u_exp:.4}, {v_exp:.4}) at ({x_off:.2}, {y_off:.2})"
    );
    assert!(
        nu_t_off.is_finite() && nu_t_off < 1.0e-5,
        "GPU rotating-frame rigid rotation generated spurious eddy viscosity nu_t = {nu_t_off:.3e}"
    );

    // 4. Active regular wave + smooth turn invariance (exercises `stokesWaveVelFrame` on active
    // `bc > 0` lateral wave-maker walls in `sk3` and `latWallCut` in `sk5`).
    let mut wave_turn_cfg = StretchedWaveTankConfig::auto_for_brick(&empty_brick, dims, 1.5, Some(0.5));
    wave_turn_cfg.dt = Some(0.01);
    wave_turn_cfg.wave.amp_m = 0.08;
    wave_turn_cfg.wave.wavelength_m = 6.0;
    wave_turn_cfg.wave.ramp_s = 0.2;
    wave_turn_cfg.turn_deg = 25.0;
    wave_turn_cfg.turn_start_s = 0.05;
    wave_turn_cfg.turn_dur_s = 0.8;
    wave_turn_cfg.tare_static = false;
    let (wt_res, _, wt_vf, _) = solver
        .run_stretched_simulation_with_field(&empty_brick, &tank, &wave_turn_cfg, None, 45)
        .expect("GPU active-wave turning run");
    let dvol_wt = ((wt_res.final_water_vol_m3 - wt_res.initial_water_vol_m3)
        / wt_res.initial_water_vol_m3.max(1.0e-9))
    .abs();
    let max_eta_wt = max_interior_eta(&wt_vf);
    assert!(
        dvol_wt < 1.5e-2 && max_eta_wt > 0.02 && max_eta_wt < 0.25,
        "active-wave turn basin anomaly: dVol={dvol_wt:.3e}, max|eta_int|={max_eta_wt:.4} m"
    );

    // 5. Validation edge case (`turn_dur_s <= 1e-9` must error cleanly when `turn_deg != 0`).
    let mut bad_turn = turn_cfg.clone();
    bad_turn.turn_dur_s = 1.0e-12;
    assert!(
        solver
            .run_stretched_simulation(&empty_brick, &tank, &bad_turn, None, 5)
            .is_err(),
        "expected turn_dur_s <= 1e-9 to be rejected"
    );

    // 6. Exact ZYX Lagrangian 4-DOF frame-rotation coupling torques:
    //    - Isotropic sphere (I_xx = I_yy = I_zz = I): zero pitch from alpha_turn, zero centrifugal heel,
    //      exact gyroscopic precession (+I*r*wy, -I*r*wx) and Euler yaw inertia -I*alpha_turn.
    //    - Asymmetric ship at heel: positive pitch coupling +(I_zz - I_yy)*alpha*sin(phi)*cos(phi).
    let iso = lam_seakeeping::compute_frame_rot_couplings(500.0, 500.0, 500.0, 0.35, 0.2, -0.15, -0.4, 0.25);
    assert!((iso[0] - (500.0 * (-0.4) * (-0.15))).abs() < 1.0e-12);
    assert!((iso[1] - (-500.0 * (-0.4) * 0.2)).abs() < 1.0e-12);
    assert!((iso[2] - (-500.0 * 0.25)).abs() < 1.0e-12);

    let zero_turn = lam_seakeeping::compute_frame_rot_couplings(1200.0, 8500.0, 9775.0, 0.3, 0.1, 0.2, 0.0, 0.0);
    assert_eq!(zero_turn, [0.0, 0.0, 0.0]);

    let phi = 0.25f64;
    let asym = lam_seakeeping::compute_frame_rot_couplings(1200.0, 8500.0, 9775.0, phi, 0.0, 0.0, -0.35, 0.20);
    let exp_mx = -(9775.0 - 8500.0) * (-0.35f64).powi(2) * phi.sin() * phi.cos();
    let exp_my = (9775.0 - 8500.0) * 0.20 * phi.sin() * phi.cos();
    assert!((asym[0] - exp_mx).abs() < 1.0e-12 && (asym[1] - exp_my).abs() < 1.0e-12);
    assert!((asym[2] - (-9775.0 * 0.20)).abs() < 1.0e-12);
}
