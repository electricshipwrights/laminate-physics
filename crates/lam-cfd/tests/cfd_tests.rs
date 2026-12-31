use lam_artifacts::{SdfBrickArtifact, SdfBrickMeta, SdfCoarseMeta, TableArtifact};
use lam_cfd::{
    DambreakConfig, DambreakPreset, H105SectionSpec,
    HydrofoilPolarConfig, InterfoamBodyKind, InterfoamPressureSolver, InterfoamSolver,
    InterfoamTurbulence, InterfoamVofScheme, LesBodyKind, LesSdfWakeConfig, LesSgsModel,
    LesSolver, SdfFoil3DSpec, SdfPoseSpec, SdfTowingTankConfig, TaylorGreenConfig,
    interfoam::make_wall_bounded_stretched_axis, interfoam_gen as ifg,
};
use lam_rt::{Backend, Runtime};

fn build_les_guide_plate_brick() -> SdfBrickArtifact {
    // Plate `|z - 4| < 1` as a coarse-only brick (`z - 5` mirrored about `z = 4`) from `les.guide.md`.
    let mut coarse = Vec::with_capacity(64);
    for _ix in 0..4 {
        for _iy in 0..4 {
            for &v in &[-5.0f32, -1.0, 3.0, 7.0] {
                coarse.push(v);
            }
        }
    }
    SdfBrickArtifact {
        meta: SdfBrickMeta {
            format_version: 2,
            dims: [1, 1, 1],
            origin: [0.0, 0.0, 0.0],
            spacing: [1.0, 1.0, 1.0],
            block_size: 0,
            block_dims: [1, 1, 1],
            active_blocks: 0,
            sym_axis: 2,
            sym_value: 4.0,
            band: 1.0,
            coarse: SdfCoarseMeta {
                dims: [2, 2, 2],
                origin: [0.0, 0.0, 4.0],
                spacing: [4.0, 4.0, 4.0],
            },
        },
        slots: vec![-1],
        pool: vec![0.0; 8],
        coarse,
    }
}

fn build_interfoam_guide_bulkhead_brick() -> SdfBrickArtifact {
    // Bulkhead `|x - 0.35| < 0.06` (`x - 0.41` mirrored about `x = 0.35`) from `interfoam.guide.md`.
    let mut coarse = Vec::with_capacity(64);
    for &vx in &[-0.46f32, -0.06, 0.34, 0.74] {
        for _ in 0..16 {
            coarse.push(vx);
        }
    }
    SdfBrickArtifact {
        meta: SdfBrickMeta {
            format_version: 2,
            dims: [1, 1, 1],
            origin: [0.0, 0.0, 0.0],
            spacing: [1.0, 1.0, 1.0],
            block_size: 0,
            block_dims: [1, 1, 1],
            active_blocks: 0,
            sym_axis: 0,
            sym_value: 0.35,
            band: 0.1,
            coarse: SdfCoarseMeta {
                dims: [2, 2, 2],
                origin: [0.35, 0.0, 0.0],
                spacing: [0.4, 1.0, 1.0],
            },
        },
        slots: vec![-1],
        pool: vec![0.0; 8],
        coarse,
    }
}

#[test]
fn les_guide_goldens_and_taylor_green_decay() {
    let rt = Runtime::new(Backend::Cpu).expect("CPU runtime");
    let solver = LesSolver::new(&rt).expect("LesSolver");

    // 1. `4 x 4 x 8` periodic uniform flow invariance + SDF plate impulsive drag & momentum exchange.
    let plate = build_les_guide_plate_brick();
    let cfg = LesSdfWakeConfig {
        dims: [4, 4, 8],
        grid_origin: [0.0, 0.0, 0.0],
        dx_phys: 1.0,
        u_lat: 0.05,
        l_ref_m: 1.0,
        reynolds: 1.0, // nu0 = 0.05
        ref_area_m2: 16.0,
        pose: SdfPoseSpec::default(),
        sgs: LesSgsModel::None,
        sigma_hrr: 0.98,
        sponge_in_cells: 0,
        sponge_out_cells: 0,
        sponge_rate: 0.0,
        steps: 1,
        diag_every: 1,
    };
    let fluid_mask = rt.alloc_zeroed::<i32>(128).unwrap();
    let sponge_mask = rt.buffer_from_slice(&vec![2i32; 128]).unwrap();
    let geom_run = solver
        .bake_sdf_geom(&LesBodyKind::Brick(plate.clone()), &cfg, &fluid_mask)
        .unwrap();
    let geom_vec = geom_run.to_vec();
    let z_flags: Vec<i32> = (0..8).map(|iz| geom_vec[iz]._1).collect();
    assert_eq!(z_flags, vec![0, 0, 3, 1, 1, 3, 0, 0]);

    let geom_init = solver
        .bake_sdf_geom(&LesBodyKind::Brick(plate), &cfg, &sponge_mask)
        .unwrap();
    let zero_st = rt.alloc_zeroed::<lam_cfd::les::LesStateCell>(128).unwrap();
    let ctx_init =
        lam_cfd::les::pack_les_ctx([4, 4, 8], 0.05, 0.98, LesSgsModel::None, [0.05, 0.0, 0.0], 1.0);
    let st0 = solver
        .kernels()
        .les4_sdf_d3q19_les_step(&zero_st, &geom_init, ctx_init)
        .unwrap();
    let dims_raw = lam_cfd::les::pack_dims([4, 4, 8]);
    let d0 = solver.read_sdf_diag(&st0, &geom_run, dims_raw, 0.05).unwrap();
    assert!((d0.flow.mass - 96.0).abs() < 1.0e-4, "mass={}", d0.flow.mass);
    assert!(
        (d0.flow.momentum[0] - 4.8).abs() < 1.0e-3,
        "px0={}",
        d0.flow.momentum[0]
    );
    assert!(
        (d0.force[0] - 0.5333333).abs() < 1.0e-3,
        "impulsive drag={}",
        d0.force[0]
    );

    let ctx_step =
        lam_cfd::les::pack_les_ctx([4, 4, 8], 0.05, 0.98, LesSgsModel::None, [0.0, 0.0, 0.0], 0.0);
    let st1 = solver
        .kernels()
        .les4_sdf_d3q19_les_step(&st0, &geom_run, ctx_step)
        .unwrap();
    let d1 = solver.read_sdf_diag(&st1, &geom_run, dims_raw, 0.05).unwrap();
    assert!((d1.flow.mass - 96.0).abs() < 1.0e-4);
    assert!(
        (d1.flow.momentum[0] - 4.26668).abs() < 1.0e-3,
        "px1={}",
        d1.flow.momentum[0]
    );

    // 5. 3D periodic Taylor-Green vortex (`16^3`, Vreman SGS): mass conserved & viscous KE decay.
    let (tgv_sum, tgv_tbl) = solver
        .run_taylor_green_vortex(&TaylorGreenConfig {
            nx: 16,
            u0: 0.07,
            reynolds: 400.0,
            sgs: LesSgsModel::Vreman,
            sigma_hrr: 0.98,
            steps: 10,
            diag_every: 5,
        })
        .expect("TGV rollout");
    assert!(tgv_sum.mass_drift_rel < 1.0e-5, "drift={}", tgv_sum.mass_drift_rel);
    assert!(
        tgv_sum.final_ke < tgv_sum.initial_ke && tgv_sum.final_ke > 0.85 * tgv_sum.initial_ke,
        "ke0={} ke1={}",
        tgv_sum.initial_ke,
        tgv_sum.final_ke
    );
    assert_eq!(tgv_tbl.rows.len(), 3);
}

#[test]
fn interfoam_block_sdf_and_stretched_guide_goldens() {
    let rt = Runtime::new(Backend::Cpu).expect("CPU runtime");
    let solver = InterfoamSolver::new(&rt).expect("InterfoamSolver");

    // 1. Block-mask 2D free-falling water block (`4 x 1 x 6`) from `interfoam.guide.md`.
    let (fb_sum, _fb_tbl) = solver
        .run_dambreak(&DambreakConfig {
            preset: DambreakPreset::FallingBlock,
            dx: 0.05,
            dt: Some(0.002),
            steps: 2,
            diag_every: 1,
        })
        .expect("FallingBlock");
    assert!(
        (fb_sum.final_water_vol_m3 - 0.0005).abs() < 1.0e-7,
        "vol={}",
        fb_sum.final_water_vol_m3
    );
    assert!(
        (fb_sum.final_pz_kg_mps - (-0.0196)).abs() / 0.0196 < 0.01,
        "pz={}",
        fb_sum.final_pz_kg_mps
    );
    assert!(
        (fb_sum.final_ke_j - 0.000385).abs() / 0.000385 < 0.02,
        "ke={}",
        fb_sum.final_ke_j
    );
    assert!(fb_sum.final_px_kg_mps.abs() < 1.0e-6);
    assert_eq!(fb_sum.vel_clip_hits, 0);
    assert_eq!(fb_sum.vof_clip_hits, 0);

    // 1b. MARIN dam-break obstacle SDF smoke test (coarse dx = 0.16 m where box is 1 cell thick in x & z).
    let (marin_sum, _marin_tbl, marin_field) = solver
        .run_dambreak_with_field(&DambreakConfig {
            preset: DambreakPreset::Marin,
            dx: 0.16,
            dt: Some(0.005),
            steps: 3,
            diag_every: 1,
        })
        .expect("Marin");
    assert!(marin_sum.initial_water_vol_m3 > 0.3 && marin_sum.final_water_vol_m3.is_finite());
    assert!(marin_sum.vol_drift_pct < 0.5, "marin vol_drift_pct={}", marin_sum.vol_drift_pct);
    assert!(marin_sum.final_ke_j > 0.0 && marin_sum.final_ke_j.is_finite());
    assert_eq!(marin_sum.vel_clip_hits, 0);
    assert_eq!(marin_sum.vof_clip_hits, 0);
    let phi_m = &marin_field.scalars["phi"];
    assert!(phi_m.iter().any(|&p| p <= -0.07), "expected solid box cells with phi <= -0.5*dx");
    assert!(
        phi_m.iter().any(|&p| (p - 0.08).abs() < 1.0e-4),
        "expected box-adjacent fluid cells with exact phi = +0.5*dx"
    );

    // 2. Uniform-spacing stretched SDF `6 x 1 x 4` hydrostatic bulkhead (`19.5965 N`) + 1 SST/MG/MYC-PLIC step invariance.
    let bulkhead = build_interfoam_guide_bulkhead_brick();
    let u_sgrid = lam_cfd::interfoam::StretchedGrid3D::uniform([6, 1, 4], [0.0, 0.0, 0.0], 0.1);
    let u_dxyz = ifg::Vec3 { x: 0.1, y: 0.1, z: 0.1 };
    let mut sdf_cells = Vec::with_capacity(24);
    for ix in 0..6 {
        for iz in 0..4 {
            let bc = if ix == 0 || iz == 0 { -1.0 } else { 0.0 };
            let alpha = if (1..=2).contains(&ix) && (1..=2).contains(&iz) {
                1.0
            } else {
                0.0
            };
            let gz = 9.81 * (((iz as f64) + 0.5) * 0.1 - 0.3);
            sdf_cells.push(lam_cfd::interfoam::IfSdfSCell {
                _1: lam_cfd::interfoam::make_sdf_cell(
                    alpha,
                    0.0,
                    gz,
                    bc,
                    10.0,
                    0.0,
                    [0.0; 3],
                    0.0,
                    [1.0; 3],
                ),
                _2: u_dxyz,
            });
        }
    }
    let sdf_baked = solver
        .bake_stretched_sdf_geom(
            &sdf_cells,
            &u_sgrid,
            0.0,
            &InterfoamBodyKind::Brick(bulkhead.clone()),
            &SdfPoseSpec::default(),
        )
        .unwrap();
    let baked_vec = sdf_baked.to_vec();
    // Cell (ix=2, iz=1) -> index `2 * 4 + 1 = 9`: phi = 0.04, open.x = 0.0.
    assert!((baked_vec[9]._1._1._2.re - 0.04).abs() < 1.0e-5);
    assert!(baked_vec[9]._1._2._2._2.x.abs() < 1.0e-6);
    // Cell (ix=3, iz=1) -> index `3 * 4 + 1 = 13`: phi = -0.06, chi >= 0.99.
    assert!((baked_vec[13]._1._1._2.re - (-0.06)).abs() < 1.0e-5);
    assert!(baked_vec[13]._1._1._2.im >= 0.99);

    let dims_raw = lam_cfd::interfoam::pack_dims([6, 1, 4]);
    let cfg_u = lam_cfd::interfoam::pack_if_cfg(0.002, 0.1, 0.0, 1.0, 0.78, 0.58);
    let f0 = solver.read_stretched_forces(&sdf_baked, dims_raw, cfg_u).unwrap();
    assert!((f0.water_vol_m3 - 0.004).abs() < 1.0e-7);
    assert!(f0.kinetic_energy_j.abs() < 1.0e-9);
    assert!(
        (f0.fx_n - 19.5965).abs() / 19.5965 < 1.0e-4,
        "fx={}",
        f0.fx_n
    );

    let kw0 = rt.alloc_zeroed::<ifg::Complex>(24).unwrap();
    let s1 = rt.alloc_zeroed::<i32>(6).unwrap();
    let s2 = rt.alloc_zeroed::<i32>(2).unwrap();
    let s3 = rt.alloc_zeroed::<i32>(1).unwrap();
    let s4 = rt.alloc_zeroed::<i32>(1).unwrap();
    let (g1, _kw1) = solver
        .kernels()
        .if2_sdf_stretched_mom_sst_predict(&sdf_baked, &kw0, dims_raw, cfg_u)
        .unwrap();
    let g2 = solver
        .kernels()
        .if3_sdf_stretched_prgh_rhs_init(&g1, dims_raw, cfg_u)
        .unwrap();
    let g3 = solver
        .kernels()
        .if4_sdf_stretched_prgh_mg(&g2, dims_raw, cfg_u, &s1, &s2, &s3, &s4)
        .unwrap();
    let g4 = solver
        .kernels()
        .if5_sdf_stretched_plic_vof_vel_step(&g3, dims_raw, cfg_u)
        .unwrap();
    let f1 = solver.read_stretched_forces(&g4, dims_raw, cfg_u).unwrap();
    assert!((f1.water_vol_m3 - 0.004).abs() < 1.0e-7);
    assert!(f1.kinetic_energy_j.abs() < 1.0e-9);
    assert!((f1.fx_n - 19.5965).abs() / 19.5965 < 1.0e-4);

    // 3. Stretched SDF `6 x 1 x 4` bulkhead (`dz = [0.1, 0.05, 0.15, 0.1]`) hydrostatic invariance.
    let dzs = [0.1, 0.05, 0.15, 0.1];
    let zcs = [0.05, 0.125, 0.225, 0.35];
    let mut s_cells = Vec::with_capacity(24);
    let mut pos_vec = Vec::with_capacity(24);
    for ix in 0..6 {
        let xc = ((ix as f64) + 0.5) * 0.1;
        for iz in 0..4 {
            let bc = if ix == 0 || iz == 0 { -1.0 } else { 0.0 };
            let alpha = if (1..=2).contains(&ix) && (1..=2).contains(&iz) {
                1.0
            } else {
                0.0
            };
            let gz = 9.81 * (zcs[iz] - 0.3);
            s_cells.push(lam_cfd::interfoam::IfSdfSCell {
                _1: lam_cfd::interfoam::make_sdf_cell(
                    alpha,
                    0.0,
                    gz,
                    bc,
                    10.0,
                    0.0,
                    [0.0; 3],
                    0.0,
                    [1.0; 3],
                ),
                _2: ifg::Vec3 {
                    x: 0.1,
                    y: 0.1,
                    z: dzs[iz] as f32,
                },
            });
            pos_vec.push(ifg::Vec3 {
                x: xc as f32,
                y: 0.05,
                z: zcs[iz] as f32,
            });
        }
    }
    let sgrid_in = rt.buffer_from_slice(&s_cells).unwrap();
    let pos_buf = rt.buffer_from_slice(&pos_vec).unwrap();
    let pool = rt.buffer_from_slice(&bulkhead.pool).unwrap();
    let slots = rt.buffer_from_slice(&bulkhead.slots).unwrap();
    let coarse = rt.buffer_from_slice(&bulkhead.coarse).unwrap();
    let bdims = ifg::SdfTwoLevelDims {
        nx: 1,
        ny: 1,
        nz: 1,
        blockSize: 0,
        bdx: 1,
        bdy: 1,
        bdz: 1,
        cnx: 2,
        cny: 2,
        cnz: 2,
        symAxis: 0,
    };
    let bgeom = ifg::SdfTwoLevelGeom_lay_F32 {
        fineOrigin: ifg::Vec3 { x: 0.0, y: 0.0, z: 0.0 },
        fineSpacing: ifg::Vec3 { x: 1.0, y: 1.0, z: 1.0 },
        coarseOrigin: ifg::Vec3 { x: 0.35, y: 0.0, z: 0.0 },
        coarseSpacing: ifg::Vec3 { x: 0.4, y: 1.0, z: 1.0 },
        symValue: 0.35,
    };
    let sgrid_baked = solver
        .kernels()
        .if0_sdf_stretched_two_level_geom(
            &sgrid_in,
            &pos_buf,
            &pool,
            &slots,
            &coarse,
            bdims,
            bgeom,
            SdfPoseSpec::default().to_interfoam(),
            dims_raw,
            0.65,
        )
        .unwrap();
    let cfg_s = lam_cfd::interfoam::pack_if_cfg(0.002, 0.05, 0.0, 1.0, 0.78, 0.58);
    let sf0 = solver
        .read_stretched_forces(&sgrid_baked, dims_raw, cfg_s)
        .unwrap();
    assert!((sf0.water_vol_m3 - 0.004).abs() < 1.0e-7);
    assert!(sf0.kinetic_energy_j.abs() < 1.0e-9);
    assert!((sf0.fx_n - 19.5965).abs() / 19.5965 < 1.0e-4);
}

#[test]
fn amc_naca0009_sdf_parity_and_viscous_polar_antisymmetry() {
    let rt = Runtime::new(Backend::Cpu).expect("CPU runtime");
    let solver = InterfoamSolver::new(&rt).expect("InterfoamSolver");

    // 1. Verify GPU `if0_sdf_stretched_two_level_craft_geom` bakes AMC NACA 0009 with valid interior & cut cells.
    let foil = SdfFoil3DSpec::amc_naca0009(4.0);
    let dims = [16usize, 8usize, 12usize];
    let dx = 0.015;
    let origin = [-0.12, -0.015, -0.09];
    let dummy_cell =
        lam_cfd::interfoam::make_sdf_cell(1.0, 0.0, -1.0e-3, 0.0, 10.0, 0.0, [0.0; 3], 0.0, [1.0; 3]);
    let body = InterfoamBodyKind::Craft {
        brick: None,
        foils: vec![foil],
    };
    let sgrid = lam_cfd::interfoam::StretchedGrid3D::uniform(dims, origin, dx);
    let d_vec = lam_cfd::interfoam_gen::Vec3 {
        x: dx as f32,
        y: dx as f32,
        z: dx as f32,
    };
    let dummy_scells = vec![lam_cfd::interfoam::IfSdfSCell { _1: dummy_cell, _2: d_vec }; dims[0] * dims[1] * dims[2]];
    let baked_s = solver
        .bake_stretched_sdf_geom(&dummy_scells, &sgrid, 0.0, &body, &SdfPoseSpec::default())
        .unwrap();
    let baked_s_vec = baked_s.to_vec();
    let mut inside_count = 0usize;
    let mut cut_count = 0usize;
    for sc in &baked_s_vec {
        let phi = sc._1._1._2.re as f64;
        let chi = sc._1._1._2.im as f64;
        assert!(phi.is_finite() && chi.is_finite());
        assert!((0.0..=1.0).contains(&chi), "chi out of bounds: {chi}");
        if phi < 0.0 {
            inside_count += 1;
        }
        if chi > 0.01 && chi < 0.99 {
            cut_count += 1;
        }
    }
    assert!(inside_count > 0, "expected interior foil cells");
    assert!(cut_count > 0, "expected cut cells on AMC NACA 0009 foil");

    // 2. Run AMC NACA 0009 viscous hydrofoil polar at `[-4, 0, +4]` deg (compact CPU test grid):
    //    verify zero-incidence symmetry, antisymmetric lift & nose-up pitching moment, positive drag,
    //    and Zarruk et al. (2014) EFD reference attachment!
    let (polar_sum, polar_tbl) = solver
        .run_hydrofoil_polar(&HydrofoilPolarConfig {
            preset: "amc-naca0009".to_string(),
            custom_foil: None,
            reynolds: 1.0e6,
            alphas_deg: vec![-4.0, 0.0, 4.0],
            stretched: false,
            turbulence: InterfoamTurbulence::Sst,
            cells_per_chord: 10.0,
            transits: 1.0,
            steps_override: Some(3),
            three_z_offsets: false,
        })
        .expect("AMC NACA 0009 polar");

    assert_eq!(polar_tbl.rows.len(), 3);
    assert!((polar_sum.disk_dcd - 0.0016).abs() < 1.0e-9);
    let pm4 = &polar_sum.points[0];
    let p0 = &polar_sum.points[1];
    let pp4 = &polar_sum.points[2];

    assert!(p0.cl.abs() < 4.0e-3, "CL(0)={} must vanish near zero", p0.cl);
    assert!(p0.cm.abs() < 2.0e-3, "CM(0)={} must vanish near zero", p0.cm);
    assert!(p0.cd > 0.0 && p0.cd_viscous > 0.0, "CD(0)={} CDv(0)={}", p0.cd, p0.cd_viscous);

    assert!(pp4.cl > 0.05, "CL(+4)={} must be positive", pp4.cl);
    assert!(
        (pp4.cl + pm4.cl).abs() < 8.0e-3,
        "CL(+4)={} vs CL(-4)={} antisymmetry",
        pp4.cl,
        pm4.cl
    );
    assert!(
        pp4.cm > 0.0,
        "CM(+4)={} about mid-root-chord must be positive (nose-up)",
        pp4.cm
    );
    assert!(
        (pp4.cm + pm4.cm).abs() < 4.0e-3,
        "CM(+4)={} vs CM(-4)={} antisymmetry",
        pp4.cm,
        pm4.cm
    );
    assert_eq!(pp4.cl_efd, Some(0.32632));
    assert_eq!(pp4.cd_efd, Some(0.01432));
    assert_eq!(pp4.cm_efd, Some(0.08899));

    // Verify TableArtifact with non-EFD angle (`-4.0`) contains no NaN/null and JSON-roundtrips cleanly.
    let tmp = std::env::temp_dir().join("lam_cfd_polar_roundtrip.table.json");
    polar_tbl.save_json(&tmp).expect("save polar table");
    let reloaded = TableArtifact::load_json(&tmp).expect("reload polar table without NaN/null");
    let _ = std::fs::remove_file(&tmp);
    assert_eq!(reloaded.rows.len(), 3);
    assert!(
        !reloaded.columns.iter().any(|c| c == "cl_efd"),
        "partial EFD must omit cl_efd column instead of emitting NaN"
    );
}

#[test]
fn cambered_and_blunt_te_h105_sdf_parity_and_stretched_pose() {
    let rt = Runtime::new(Backend::Cpu).expect("CPU runtime");
    let solver = InterfoamSolver::new(&rt).expect("InterfoamSolver");

    // 1. Cambered H105 with blunt TE (`te_thickness = 0.015`) parity vs `if0_sdf_two_level_craft_geom`.
    let cambered_blunt = SdfFoil3DSpec {
        section: H105SectionSpec {
            thickness: 0.14,
            camber: 0.035,
            x_camber: 0.45,
            te_thickness: 0.015,
            ..H105SectionSpec::default()
        },
        span_min: 0.0,
        span_max: 0.25,
        chord_root: 0.20,
        chord_tip: 0.16,
        sweep_tip: 0.02,
        dihedral_tip: 0.0,
        twist_root_deg: 3.0,
        twist_tip_deg: 1.0,
        d_thickness_tip: 0.0,
        d_camber_tip: 0.0,
        tip_radius: 0.01,
        cap_min: true,
        mount_origin: [0.0, 0.0, 0.0],
        mount_quat: [1.0, 0.0, 0.0, 0.0],
        sym_axis: -1,
        sym_value: 0.0,
        demi_off: 0.0,
        csg_op: 0,
        smooth_k: 0.0,
        active: true,
    };

    let dims = [16usize, 8usize, 12usize];
    let dx = 0.02;
    let origin = [-0.04, -0.02, -0.10];
    let angle = 12.0_f64.to_radians();
    let pose = SdfPoseSpec {
        cg: [0.05, 0.03, -0.01],
        pivot: [0.01, 0.0, 0.0],
        quat: [(0.5 * angle).cos(), 0.0, (0.5 * angle).sin(), 0.0],
        demihull_offset: 0.0,
    };
    let dummy_cell =
        lam_cfd::interfoam::make_sdf_cell(1.0, 0.0, -1.0e-3, 0.0, 10.0, 0.0, [0.0; 3], 0.0, [1.0; 3]);
    let body = InterfoamBodyKind::Craft {
        brick: None,
        foils: vec![cambered_blunt],
    };
    let sgrid = lam_cfd::interfoam::StretchedGrid3D::uniform(dims, origin, dx);
    let d_vec = lam_cfd::interfoam_gen::Vec3 {
        x: dx as f32,
        y: dx as f32,
        z: dx as f32,
    };
    let dummy_scells = vec![lam_cfd::interfoam::IfSdfSCell { _1: dummy_cell, _2: d_vec }; dims[0] * dims[1] * dims[2]];
    let baked_s = solver
        .bake_stretched_sdf_geom(&dummy_scells, &sgrid, 0.0, &body, &pose)
        .unwrap();
    let baked_s_vec = baked_s.to_vec();
    let mut inside = 0usize;
    let mut cut = 0usize;
    for sc in &baked_s_vec {
        let phi = sc._1._1._2.re as f64;
        let chi = sc._1._1._2.im as f64;
        assert!(phi.is_finite() && chi.is_finite());
        assert!((0.0..=1.0).contains(&chi), "chi out of bounds: {chi}");
        if phi < 0.0 {
            inside += 1;
        }
        if chi > 0.01 && chi < 0.99 {
            cut += 1;
        }
    }
    assert!(inside > 0, "expected interior cells on posed cambered blunt-TE foil");
    assert!(cut > 0, "expected cut cells on posed cambered blunt-TE foil");

    // 2. Verify wall-bounded stretched axis invariants & edge cases.
    let (cz, wz) = make_wall_bounded_stretched_axis(
        -0.30,
        0.30,
        -0.05,
        0.05,
        0.02,
        20, // n_lo * h_fine (0.40) > need_lo (0.24)
        0,  // n_hi == 0 with need_hi > 0
        1.15,
        Some(0.0),
    )
    .expect("wall-bounded edge case");
    let interior_len: f64 = wz[1..wz.len() - 1].iter().sum();
    assert!((interior_len - 0.60).abs() < 1.0e-10, "len={interior_len}");
    // Verify `snap_face = 0.0` is an exact face.
    let mut face: f64 = -0.30;
    let mut hit_zero = false;
    for &w in &wz[1..wz.len() - 1] {
        if face.abs() < 1.0e-10 {
            hit_zero = true;
        }
        face += w;
    }
    assert!(hit_zero, "snap_face = 0.0 was shifted");
    assert!((face - 0.30).abs() < 1.0e-10, "hi wall={face}");
    assert_eq!(cz.len(), wz.len());
    assert!(make_wall_bounded_stretched_axis(0.5, 0.5, 0.5, 0.5, 0.01, 2, 2, 1.1, None).is_err());
    assert!(make_wall_bounded_stretched_axis(0.0, 1.0, 0.2, 0.8, 0.0, 2, 2, 1.1, None).is_err());
    assert!(make_wall_bounded_stretched_axis(0.0, 1.0, 0.2, 0.8, 0.05, 2, 2, 0.9, None).is_err());

    // 3. Verify `LesSdfWakeConfig::auto_for_foil` respects `mount_origin`, `sym_axis`, and `!cap_min`.
    let amc = SdfFoil3DSpec::amc_naca0009(4.0);
    let wake_amc = LesSdfWakeConfig::auto_for_foil(&amc, 12, 1.0e5, 5);
    assert!(
        (wake_amc.grid_origin[1] - 0.0).abs() < 1.0e-12,
        "uncapped root must start at y=0, got {}",
        wake_amc.grid_origin[1]
    );
    let h105 = &SdfFoil3DSpec::h105_with_tstrut(4.0)[0];
    let wake_h105 = LesSdfWakeConfig::auto_for_foil(h105, 10, 1.0e5, 5);
    assert!(
        wake_h105.grid_origin[0] > 0.0 && wake_h105.grid_origin[2] < -0.5,
        "auto_for_foil must follow mount_origin={:?}, got {:?}",
        h105.mount_origin,
        wake_h105.grid_origin
    );
    let y_center = wake_h105.grid_origin[1] + 0.5 * (wake_h105.dims[1] as f64) * wake_h105.dx_phys;
    assert!(
        (y_center - h105.sym_value).abs() < 1.0e-9,
        "mirrored foil must center around sym_value=0, got {y_center}"
    );

    // 5. Verify stretched Craft baking with a coarse-only brick (`block_size == 0`) does not divide by zero,
    //    and ceiling-mounted `amc-naca0009` (`grid_origin[1] = -dx`) runs cleanly on a stretched tank.
    let coarse_only = build_interfoam_guide_bulkhead_brick();
    assert_eq!(coarse_only.meta.block_size, 0);
    assert!(coarse_only.sample_phi([0.0, 0.0, 0.0]).is_finite());
    let (st_sum, _st_tbl) = solver
        .run_sdf_towing_tank(
            &InterfoamBodyKind::Craft {
                brick: Some(coarse_only),
                foils: vec![amc],
            },
            &SdfTowingTankConfig {
                dims: [12, 8, 8],
                grid_origin: [-0.25, -0.05, -0.20],
                dx: 0.05,
                dt: 0.002,
                z_ref: 0.0,
                u_inf: 1.0,
                pose: SdfPoseSpec::default(),
                stretched: true,
                turbulence: InterfoamTurbulence::Sst,
                pressure_solver: InterfoamPressureSolver::Mg5,
                vof_scheme: InterfoamVofScheme::SinglePhaseFrozen,
                steps: 1,
                diag_every: 1,
            },
        )
        .expect("stretched coarse-only brick + ceiling-mounted amc-naca0009 tank");
    assert!(st_sum.final_fx_n.is_finite());
    assert_eq!(st_sum.vel_clip_hits, 0);
}

#[test]
fn interfoam_dambreak_and_towing_tank_with_frames() {
    let rt = Runtime::new(Backend::Cpu).expect("CPU runtime");
    let solver = InterfoamSolver::new(&rt).expect("InterfoamSolver");

    // 1. Dambreak with in-loop frame snapshots
    let db_cfg = DambreakConfig {
        preset: DambreakPreset::FallingBlock,
        dx: 0.1,
        dt: Some(0.002),
        steps: 4,
        diag_every: 2,
    };
    let mut db_steps = Vec::new();
    let (db_sum, _db_tbl, db_final) = solver
        .run_dambreak_with_frames(&db_cfg, 2, |snap| {
            assert!(snap.field.scalars.contains_key("alpha"));
            assert!(snap.field.scalars.contains_key("u_mag"));
            assert!(snap.wave.is_some());
            db_steps.push(snap.step);
            Ok(())
        })
        .expect("run_dambreak_with_frames");
    assert_eq!(db_steps, vec![2, 4]);
    assert_eq!(db_final.dims(), db_sum.dims);

    // 2. Uniform SDF towing tank with MYC-PLIC free surface
    let brick = build_interfoam_guide_bulkhead_brick();
    let uni_cfg = SdfTowingTankConfig {
        dims: [12, 6, 8],
        grid_origin: [-0.3, -0.15, -0.2],
        dx: 0.05,
        dt: 0.002,
        z_ref: 0.0,
        u_inf: 0.8,
        pose: SdfPoseSpec::default(),
        stretched: false,
        turbulence: InterfoamTurbulence::Sst,
        pressure_solver: InterfoamPressureSolver::Mg5,
        vof_scheme: InterfoamVofScheme::MycPlic,
        steps: 4,
        diag_every: 2,
    };
    let mut uni_steps = Vec::new();
    let (uni_sum, _uni_tbl, uni_final) = solver
        .run_sdf_towing_tank_with_frames(&InterfoamBodyKind::Brick(brick.clone()), &uni_cfg, 2, |snap| {
            assert!(snap.field.scalars.contains_key("alpha"));
            assert!(snap.field.scalars.contains_key("phi"));
            assert!(snap.wave.is_some());
            uni_steps.push(snap.step);
            Ok(())
        })
        .expect("uniform run_sdf_towing_tank_with_frames");
    assert_eq!(uni_steps, vec![2, 4]);
    assert_eq!(uni_final.dims(), uni_sum.dims);

    // 3. Stretched SDF towing tank with SinglePhaseFrozen (wave must be None)
    let mut st_cfg = uni_cfg.clone();
    st_cfg.stretched = true;
    st_cfg.vof_scheme = InterfoamVofScheme::SinglePhaseFrozen;
    let mut st_steps = Vec::new();
    let (st_sum, _st_tbl, st_final) = solver
        .run_sdf_towing_tank_with_frames(&InterfoamBodyKind::Brick(brick), &st_cfg, 2, |snap| {
            assert!(snap.field.scalars.contains_key("u_mag"));
            assert!(snap.wave.is_none());
            st_steps.push(snap.step);
            Ok(())
        })
        .expect("stretched run_sdf_towing_tank_with_frames");
    assert_eq!(st_steps, vec![2, 4]);
    assert_eq!(st_final.dims(), st_sum.dims);
}

#[test]
fn les_ping_pong_step_parity() {
    let rt = Runtime::new(Backend::Cpu).expect("CPU runtime");
    let solver = LesSolver::new(&rt).expect("LesSolver");

    let plate = build_les_guide_plate_brick();
    let cfg = LesSdfWakeConfig {
        dims: [4, 4, 8],
        grid_origin: [0.0, 0.0, 0.0],
        dx_phys: 1.0,
        u_lat: 0.05,
        l_ref_m: 1.0,
        reynolds: 1.0,
        ref_area_m2: 16.0,
        pose: SdfPoseSpec::default(),
        sgs: LesSgsModel::Vreman,
        sigma_hrr: 0.98,
        sponge_in_cells: 0,
        sponge_out_cells: 0,
        sponge_rate: 0.0,
        steps: 3,
        diag_every: 1,
    };
    let n = 4 * 4 * 8;
    let bc_fluid = rt.alloc_zeroed::<i32>(n).unwrap();
    let sponge_mask = rt.buffer_from_slice(&vec![2i32; n]).unwrap();
    let geom_init = solver
        .bake_sdf_geom(&LesBodyKind::Brick(plate.clone()), &cfg, &sponge_mask)
        .unwrap();
    let geom_run = solver
        .bake_sdf_geom(&LesBodyKind::Brick(plate), &cfg, &bc_fluid)
        .unwrap();

    let ctx_init =
        lam_cfd::les::pack_les_ctx([4, 4, 8], 0.05, 0.98, LesSgsModel::Vreman, [0.05, 0.0, 0.0], 1.0);
    let ctx_step =
        lam_cfd::les::pack_les_ctx([4, 4, 8], 0.05, 0.98, LesSgsModel::Vreman, [0.0, 0.0, 0.0], 0.0);

    let assert_cells_bit_eq = |lhs: &[lam_cfd::les::LesStateCell], rhs: &[lam_cfd::les::LesStateCell]| {
        assert_eq!(lhs.len(), rhs.len());
        for (a, b) in lhs.iter().zip(rhs.iter()) {
            let fa = lam_cfd::les::D3Q19Populations::from_raw(a._1).f;
            let fb = lam_cfd::les::D3Q19Populations::from_raw(b._1).f;
            for i in 0..19 {
                assert_eq!((fa[i] as f32).to_bits(), (fb[i] as f32).to_bits());
            }
            assert_eq!(a._2._1.x.to_bits(), b._2._1.x.to_bits());
            assert_eq!(a._2._1.y.to_bits(), b._2._1.y.to_bits());
            assert_eq!(a._2._1.z.to_bits(), b._2._1.z.to_bits());
            assert_eq!(a._2._2.to_bits(), b._2._2.to_bits());
        }
    };

    // 1. Voxel step_vox_n vs generated les4_d3q19_les_step (steps = 0, 2, 3)
    let zero = rt.alloc_zeroed::<lam_cfd::les::LesStateCell>(n).unwrap();
    let init_vox = solver
        .kernels()
        .les4_d3q19_les_step(&zero, &sponge_mask, ctx_init)
        .unwrap();
    let init_vox_v = init_vox.to_vec();
    let mut scratch = rt.alloc_zeroed::<lam_cfd::les::LesStateCell>(n).unwrap();

    for steps in [0usize, 2, 3] {
        let mut ref_vox = rt.buffer_from_slice(&init_vox_v).unwrap();
        let mut pp_vox = rt.buffer_from_slice(&init_vox_v).unwrap();
        for _ in 0..steps {
            ref_vox = solver
                .kernels()
                .les4_d3q19_les_step(&ref_vox, &bc_fluid, ctx_step)
                .unwrap();
        }
        solver
            .step_vox_n(&mut pp_vox, &mut scratch, &bc_fluid, ctx_step, steps)
            .unwrap();
        assert_cells_bit_eq(&ref_vox.to_vec(), &pp_vox.to_vec());
    }

    // 2. SDF step_sdf_n vs generated les4_sdf_d3q19_les_step (steps = 0, 2, 3)
    let init_sdf = solver
        .kernels()
        .les4_sdf_d3q19_les_step(&zero, &geom_init, ctx_init)
        .unwrap();
    let init_sdf_v = init_sdf.to_vec();
    for steps in [0usize, 2, 3] {
        let mut ref_sdf = rt.buffer_from_slice(&init_sdf_v).unwrap();
        let mut pp_sdf = rt.buffer_from_slice(&init_sdf_v).unwrap();
        for _ in 0..steps {
            ref_sdf = solver
                .kernels()
                .les4_sdf_d3q19_les_step(&ref_sdf, &geom_run, ctx_step)
                .unwrap();
        }
        solver
            .step_sdf_n(&mut pp_sdf, &mut scratch, &geom_run, ctx_step, steps)
            .unwrap();
        assert_cells_bit_eq(&ref_sdf.to_vec(), &pp_sdf.to_vec());
    }

    // 3. Input validation errors (even when steps == 0)
    let mut pp_ok = rt.buffer_from_slice(&init_vox_v).unwrap();
    let mut short_scr = rt.alloc_zeroed::<lam_cfd::les::LesStateCell>(n - 1).unwrap();
    assert!(solver.step_vox_n(&mut pp_ok, &mut short_scr, &bc_fluid, ctx_step, 0).is_err());
    assert!(solver.step_sdf_n(&mut pp_ok, &mut short_scr, &geom_run, ctx_step, 0).is_err());
    let bad_ctx =
        lam_cfd::les::pack_les_ctx([4, 4, 7], 0.05, 0.98, LesSgsModel::Vreman, [0.0, 0.0, 0.0], 0.0);
    assert!(solver.step_vox_into(&pp_ok, &bc_fluid, bad_ctx, &mut scratch).is_err());
    assert!(solver.step_sdf_into(&pp_ok, &geom_run, bad_ctx, &mut scratch).is_err());
}

#[test]
fn interfoam_make_stretched_axis_free_and_zero_alloc_step_parity() {
    use lam_cfd::interfoam::{
        IfSdfSCell, InterfoamPressureSolver, InterfoamSolver, InterfoamTurbulence,
        InterfoamVofScheme, MgScratch, StretchedGrid3D, build_stretched_cells, make_sdf_cell,
        make_stretched_axis_free, pack_dims, pack_if_cfg,
    };

    // 1. Study F exact stretched axes match `scripts/stretched_grid.py:make_stretched_axis`.
    let (cx, wx, fx) =
        make_stretched_axis_free(128, -1.45, 1.65, 0.035, None, None, None, None, 1.14, None)
            .unwrap();
    let (cy, wy, fy) =
        make_stretched_axis_free(64, -0.18, 0.18, 0.016, None, None, None, None, 1.18, Some(0.0))
            .unwrap();
    let (cz, wz, fz) =
        make_stretched_axis_free(48, -0.22, 0.08, 0.015, None, None, None, Some(8), 1.18, Some(0.0))
            .unwrap();
    assert_eq!((cx.len(), cy.len(), cz.len()), (128, 64, 48));
    assert_eq!((fx.len(), fy.len(), fz.len()), (129, 65, 49));
    assert!(fy.iter().any(|&v| v.abs() < 1e-12), "y=0 face must snap");
    assert!(fz.iter().any(|&v| v.abs() < 1e-12), "z=0 face must snap");
    let w_fluid = fy[63] - fy[1];
    let h_fluid = -fz[1];
    assert!(w_fluid / 2.5 >= 1.9 && h_fluid / 2.5 >= 0.75, "W={w_fluid}, H={h_fluid}");
    for ws in [&wx, &wy, &wz] {
        for pair in ws.windows(2) {
            let r = (pair[1] / pair[0]).max(pair[0] / pair[1]);
            assert!(r <= 1.18 + 1e-6, "stretch ratio {r} exceeded max");
        }
    }
    assert!(make_stretched_axis_free(4, -1.0, 1.0, 0.1, None, None, None, None, 1.15, None).is_err());
    assert!(make_stretched_axis_free(16, 1.0, -1.0, 0.1, None, None, None, None, 1.15, None).is_err());
    assert!(make_stretched_axis_free(16, -1.0, 1.0, 0.0, None, None, None, None, 1.15, None).is_err());

    // 2. Zero-alloc `step_stretched_sdf_n` matches direct generated `InterfoamKernels` bit-for-bit
    //    for both LES and SST pipelines on a compact 8x4x6 stretched grid.
    let rt = Runtime::new(Backend::Cpu).unwrap();
    let solver = InterfoamSolver::new(&rt).unwrap();
    let dims = [8usize, 4, 6];
    let n = dims[0] * dims[1] * dims[2];
    let sg = StretchedGrid3D::uniform(dims, [-0.4, -0.2, -0.3], 0.1);
    let dims_raw = pack_dims(dims);
    let if_cfg = pack_if_cfg(0.002, 0.1, 0.5, 1.0, 0.78, 0.58);
    let cells = build_stretched_cells(dims, &sg, |ix, iy, iz| {
        let bc = if iy == 0 || iy == dims[1] - 1 || iz == 0 {
            -1.0
        } else if iz == dims[2] - 1 {
            -2.0
        } else if ix == 0 || ix == dims[0] - 1 {
            0.3
        } else {
            0.0
        };
        let fl = bc > -0.5;
        let atm = bc < -1.75;
        let z = sg.cz[iz];
        let alpha = if fl && z < 0.0 { 1.0 } else { 0.0 };
        make_sdf_cell(
            alpha,
            if fl { 1.0e-4 } else { 0.0 },
            9.81 * z,
            bc,
            10.0,
            0.0,
            [if fl || atm { 0.5 } else { 0.0 }, 0.0, 0.0],
            0.0,
            [1.0, 1.0, 1.0],
        )
    });

    for turb in [InterfoamTurbulence::Les, InterfoamTurbulence::Sst] {
        let mut mg = MgScratch::alloc_with_sst(&rt, dims, true).unwrap();
        let mut g_pp = rt.buffer_from_slice(&cells).unwrap();
        let mut kw_pp = rt.alloc_zeroed::<lam_cfd::interfoam_gen::Complex>(n).unwrap();
        solver
            .step_stretched_sdf_n(
                &mut g_pp,
                Some(&mut kw_pp),
                dims_raw,
                if_cfg,
                &mut mg,
                turb,
                InterfoamPressureSolver::Mg5,
                InterfoamVofScheme::MycPlic,
                2,
            )
            .unwrap();

        let mut g_ref = rt.buffer_from_slice(&cells).unwrap();
        let mut kw_ref = rt.alloc_zeroed::<lam_cfd::interfoam_gen::Complex>(n).unwrap();
        let d1 = [dims[0].div_ceil(2), dims[1].div_ceil(2), dims[2].div_ceil(2)];
        let d2 = [d1[0].div_ceil(2), d1[1].div_ceil(2), d1[2].div_ceil(2)];
        let d3 = [d2[0].div_ceil(2), d2[1].div_ceil(2), d2[2].div_ceil(2)];
        let d4 = [d3[0].div_ceil(2), d3[1].div_ceil(2), d3[2].div_ceil(2)];
        let s1 = rt.alloc_zeroed::<i32>((d1[0] * d1[1] * d1[2]).max(1)).unwrap();
        let s2 = rt.alloc_zeroed::<i32>((d2[0] * d2[1] * d2[2]).max(1)).unwrap();
        let s3 = rt.alloc_zeroed::<i32>((d3[0] * d3[1] * d3[2]).max(1)).unwrap();
        let s4 = rt.alloc_zeroed::<i32>((d4[0] * d4[1] * d4[2]).max(1)).unwrap();
        for _ in 0..2 {
            match turb {
                InterfoamTurbulence::Les => {
                    g_ref = solver
                        .kernels()
                        .if2_sdf_stretched_mom_les_predict(&g_ref, dims_raw, if_cfg)
                        .unwrap();
                }
                InterfoamTurbulence::Sst => {
                    let (gn, kn) = solver
                        .kernels()
                        .if2_sdf_stretched_mom_sst_predict(&g_ref, &kw_ref, dims_raw, if_cfg)
                        .unwrap();
                    g_ref = gn;
                    kw_ref = kn;
                }
            }
            g_ref = solver
                .kernels()
                .if3_sdf_stretched_prgh_rhs_init(&g_ref, dims_raw, if_cfg)
                .unwrap();
            g_ref = solver
                .kernels()
                .if4_sdf_stretched_prgh_mg(&g_ref, dims_raw, if_cfg, &s1, &s2, &s3, &s4)
                .unwrap();
            g_ref = solver
                .kernels()
                .if5_sdf_stretched_plic_vof_vel_step(&g_ref, dims_raw, if_cfg)
                .unwrap();
        }
        let a: Vec<IfSdfSCell> = g_pp.to_vec();
        let b: Vec<IfSdfSCell> = g_ref.to_vec();
        let a_bytes = unsafe {
            std::slice::from_raw_parts(a.as_ptr() as *const u8, a.len() * std::mem::size_of::<IfSdfSCell>())
        };
        let b_bytes = unsafe {
            std::slice::from_raw_parts(b.as_ptr() as *const u8, b.len() * std::mem::size_of::<IfSdfSCell>())
        };
        assert_eq!(a_bytes, b_bytes, "step_stretched_sdf_n mismatch for {turb:?}");
    }

    // 3. Verify MgPcg8 + SinglePhaseFrozen zero-alloc parity & explicit targets in make_stretched_axis_free.
    let (cx_t, wx_t, fx_t) = make_stretched_axis_free(
        24,
        -0.5,
        0.5,
        0.1,
        Some(-2.0),
        Some(3.0),
        Some(6),
        Some(8),
        1.25,
        Some(0.0),
    )
    .unwrap();
    assert_eq!((cx_t.len(), wx_t.len(), fx_t.len()), (24, 24, 25));
    assert!(make_stretched_axis_free(24, -0.5, 0.5, 0.1, None, None, Some(6), Some(7), 1.25, None).is_err());
    assert!(make_stretched_axis_free(24, -1.0e12, 1.0e12, 0.1, None, None, None, None, 1.25, Some(0.0)).is_err());

    {
        let mut mg = MgScratch::alloc_with_sst(&rt, dims, false).unwrap();
        let mut g_pp = rt.buffer_from_slice(&cells).unwrap();
        solver
            .step_stretched_sdf_n(
                &mut g_pp,
                None,
                dims_raw,
                if_cfg,
                &mut mg,
                InterfoamTurbulence::Les,
                InterfoamPressureSolver::MgPcg8,
                InterfoamVofScheme::SinglePhaseFrozen,
                1,
            )
            .unwrap();
        let g1 = solver.kernels().if2_sdf_stretched_mom_les_predict(&rt.buffer_from_slice(&cells).unwrap(), dims_raw, if_cfg).unwrap();
        let g2 = solver.kernels().if3_sdf_stretched_prgh_rhs_init(&g1, dims_raw, if_cfg).unwrap();
        let g3 = solver.kernels().if4_sdf_stretched_prgh_poisson_pcg(&g2, dims_raw, if_cfg).unwrap();
        let g4 = solver.kernels().if5_sdf_stretched_vel_correct(&g3, dims_raw, if_cfg).unwrap();
        let a: Vec<IfSdfSCell> = g_pp.to_vec();
        let b: Vec<IfSdfSCell> = g4.to_vec();
        let a_bytes = unsafe {
            std::slice::from_raw_parts(a.as_ptr() as *const u8, a.len() * std::mem::size_of::<IfSdfSCell>())
        };
        let b_bytes = unsafe {
            std::slice::from_raw_parts(b.as_ptr() as *const u8, b.len() * std::mem::size_of::<IfSdfSCell>())
        };
        assert_eq!(a_bytes, b_bytes, "step_stretched_sdf_n MgPcg8+SinglePhaseFrozen mismatch");
    }

    // 4. Reject mismatched 3D MgScratch dims (even with identical total cell count N=192!),
    //    SST without kw_scratch, and mismatched kw length.
    let mut g_err = rt.buffer_from_slice(&cells).unwrap();
    let mut mg_wrong_shape = MgScratch::alloc_with_sst(&rt, [16, 3, 4], true).unwrap();
    assert_eq!(16 * 3 * 4, n);
    assert!(
        solver
            .step_stretched_sdf_n(
                &mut g_err,
                None,
                dims_raw,
                if_cfg,
                &mut mg_wrong_shape,
                InterfoamTurbulence::Les,
                InterfoamPressureSolver::Mg5,
                InterfoamVofScheme::MycPlic,
                0,
            )
            .is_err(),
        "MgScratch allocated for [16,3,4] must be rejected on [8,4,6] grid"
    );
    let mut mg_no_sst = MgScratch::alloc_with_sst(&rt, dims, false).unwrap();
    let mut kw_ok = rt.alloc_zeroed::<lam_cfd::interfoam_gen::Complex>(n).unwrap();
    assert!(
        solver
            .step_stretched_sdf_n(
                &mut g_err,
                Some(&mut kw_ok),
                dims_raw,
                if_cfg,
                &mut mg_no_sst,
                InterfoamTurbulence::Sst,
                InterfoamPressureSolver::Mg5,
                InterfoamVofScheme::MycPlic,
                0,
            )
            .is_err(),
        "SST with with_sst=false MgScratch must be rejected"
    );
    let mut mg_sst = MgScratch::alloc_with_sst(&rt, dims, true).unwrap();
    let mut kw_short = rt.alloc_zeroed::<lam_cfd::interfoam_gen::Complex>(n - 1).unwrap();
    assert!(
        solver
            .step_stretched_sdf_n(
                &mut g_err,
                Some(&mut kw_short),
                dims_raw,
                if_cfg,
                &mut mg_sst,
                InterfoamTurbulence::Sst,
                InterfoamPressureSolver::Mg5,
                InterfoamVofScheme::MycPlic,
                0,
            )
            .is_err(),
        "short kw buffer must be rejected"
    );
}

#[test]
fn foil_chord_axis_suboff_naca4_and_frozen_vof_projection() {
    use lam_cfd::interfoam::{
        IfSdfSCell, MgScratch, bake_suboff_brick, build_naca4_stretched_geom_2d,
        make_foil_chord_axis, make_sdf_cell, naca4_contour, pack_dims, pack_if_cfg,
        suboff_radius_m,
    };

    // 1. Dual-refined foil chord axis (NACA 0012 c=0.5m, align_mult=16) + error paths.
    let chord = 0.5;
    let (cx, wx, fx) = make_foil_chord_axis(
        -0.30 * chord,
        -0.08 * chord,
        chord / 48.0,
        0.55 * chord,
        0.85 * chord,
        chord / 32.0,
        -3.0 * chord,
        5.0 * chord,
        Some(chord / 18.0),
        1.10,
        1.18,
        16,
    )
    .expect("make_foil_chord_axis");
    assert_eq!(cx.len(), wx.len());
    assert_eq!(fx.len(), cx.len() + 1);
    assert_eq!(cx.len() % 16, 0);
    assert!(fx[0] <= -3.0 * chord + 1.0e-12);
    assert!(*fx.last().unwrap() >= 5.0 * chord - 1.0e-12);
    for w in wx.windows(2) {
        let r = (w[1] / w[0]).max(w[0] / w[1]);
        assert!(r <= 1.18 + 1.0e-3, "stretch ratio {r} exceeded max_ratio");
    }
    assert!(
        make_foil_chord_axis(0.1, 0.0, 0.01, 0.5, 0.8, 0.01, -1.0, 2.0, None, 1.1, 1.2, 16).is_err()
    );
    assert!(
        make_foil_chord_axis(-0.2, 0.0, -0.01, 0.5, 0.8, 0.01, -1.0, 2.0, None, 1.1, 1.2, 16)
            .is_err()
    );
    assert!(
        make_foil_chord_axis(-0.2, 0.0, 0.01, 0.5, 0.8, 0.01, -1.0, 2.0, Some(-1.0), 1.1, 1.2, 16)
            .is_err()
    );
    assert!(
        make_foil_chord_axis(-0.2, 0.0, 1.0e-12, 0.5, 0.8, 0.01, -1.0, 2.0, None, 1.1, 1.2, 16)
            .is_err(),
        "huge LE cell count must return Err instead of OOM"
    );
    assert!(
        make_foil_chord_axis(-0.2, 0.0, 0.01, 0.5, 0.8, 0.01, -1.0, 2.0, None, 1.1, 1.2, usize::MAX)
            .is_err(),
        "huge align_mult must return Err instead of overflowing"
    );

    // 2. DARPA SUBOFF AFF-1 analytical radius & pure-Rust two-level SDF brick baker.
    assert!(suboff_radius_m(-0.01) == 0.0 && suboff_radius_m(4.4) == 0.0);
    assert!((suboff_radius_m(2.0) - 0.2540).abs() < 1.0e-6);
    assert!(suboff_radius_m(0.5) > 0.15 && suboff_radius_m(0.5) < 0.2540);
    assert!(suboff_radius_m(4.2) > 0.0 && suboff_radius_m(4.2) < 0.06);
    assert!(bake_suboff_brick(0.0).is_err());
    assert!(bake_suboff_brick(-0.02).is_err());
    let brick = bake_suboff_brick(0.04).expect("bake_suboff_brick");
    assert_eq!(brick.meta.format_version, 2);
    assert_eq!(brick.meta.sym_axis, 1);
    assert!(brick.meta.active_blocks > 0);
    // Inside parallel midbody: centerline has quadratic B-spline cone smoothing of `sqrt(y^2+z^2)`
    let phi_mid = brick.sample_phi([2.0, 0.0, 0.0]);
    assert!(
        phi_mid < -0.20 && phi_mid > -0.27,
        "expected SUBOFF centerline phi in (-0.27, -0.20), got {phi_mid}"
    );
    // On the smooth parallel-midbody cylinder surface (r = 0.2540 m) -> fine narrow-band phi ~ 0
    let phi_surf = brick.sample_phi([2.0, 0.2540, 0.0]);
    assert!(
        phi_surf.abs() < 2.0e-3,
        "expected SUBOFF surface phi ~ 0, got {phi_surf}"
    );
    // Outside radial surface (x=2.0, y=0.5, z=0) -> phi ~ +0.246 m
    let phi_out = brick.sample_phi([2.0, 0.5, 0.0]);
    assert!(
        (phi_out - (0.5 - 0.2540)).abs() < 5.0e-3,
        "expected SUBOFF outside phi ~ +0.246, got {phi_out}"
    );

    // 3. NACA 0012 contour + 2D stretched SDF/open-area builder (including error checks).
    let (px, pz) = naca4_contour(0.0, 0.0, 0.12, 32);
    assert_eq!(px.len(), pz.len());
    assert!((px[0] - 1.0).abs() < 1.0e-12 && pz[0].abs() < 1.0e-12);
    let max_t = pz.iter().copied().fold(0.0_f64, |a, b| a.max(b.abs()));
    assert!((max_t - 0.06).abs() < 1.0e-3, "NACA 0012 half-thickness {max_t}");

    let (cz, wz) = make_wall_bounded_stretched_axis(-0.5, 0.5, -0.1, 0.1, 0.025, 4, 4, 1.2, Some(0.0))
        .unwrap();
    let (phi2, ox2, oy2, oz2) =
        build_naca4_stretched_geom_2d(&cx, &wx, &cz, &wz, 0.05, 0.0, 0.0, 0.12, chord, 0.0, 0.0, 0.0)
            .expect("build_naca4_stretched_geom_2d");
    assert_eq!(phi2.len(), cx.len() * cz.len());
    assert!(phi2.iter().any(|&v| v < -0.01), "expected solid foil interior cells");
    assert!(phi2.iter().any(|&v| v > 0.2), "expected far-field fluid cells");
    assert!(ox2.iter().all(|&v| (0.0..=1.0).contains(&v)));
    assert!(oy2.iter().all(|&v| (0.0..=1.0).contains(&v)));
    assert!(oz2.iter().all(|&v| (0.0..=1.0).contains(&v)));
    assert!(
        build_naca4_stretched_geom_2d(&cx[..1], &wx[..1], &cz, &wz, 0.05, 0.0, 0.0, 0.12, chord, 0.0, 0.0, 0.0)
            .is_err()
    );
    assert!(
        build_naca4_stretched_geom_2d(&cx, &wx, &cz, &wz, -0.05, 0.0, 0.0, 0.12, chord, 0.0, 0.0, 0.0)
            .is_err()
    );
    assert!(
        build_naca4_stretched_geom_2d(&cx, &wx, &cz, &wz, 0.05, 0.02, 1.0, 0.12, chord, 0.0, 0.0, 0.0)
            .is_err(),
        "camber m > 0 with p >= 1 must return Err"
    );
    let mut bad_wx = wx.clone();
    bad_wx[0] = 0.0;
    assert!(
        build_naca4_stretched_geom_2d(&cx, &bad_wx, &cz, &wz, 0.05, 0.0, 0.0, 0.12, chord, 0.0, 0.0, 0.0)
            .is_err(),
        "zero cell width must return Err"
    );
    let sdf_nan = lam_cfd::interfoam::Naca4Sdf2D::new(0.0, 0.0, 0.12, chord, 0.0, 0.0, 0.0);
    assert!(
        sdf_nan.eval(f64::NAN, 0.0).is_nan() && sdf_nan.eval(0.0, f64::NAN).is_nan(),
        "Naca4Sdf2D::eval must propagate NaN instead of returning 0.0"
    );

    // 4. project_frozen_vof_n bit-for-bit parity vs direct if3 -> if4_mg -> if5_vel + error checks.
    let rt = Runtime::new(Backend::Cpu).expect("CPU runtime");
    let solver = InterfoamSolver::new(&rt).expect("InterfoamSolver");
    let dims = [8usize, 4, 6];
    let n = dims[0] * dims[1] * dims[2];
    let mut cells = Vec::with_capacity(n);
    for ix in 0..dims[0] {
        for iy in 0..dims[1] {
            for iz in 0..dims[2] {
                let wall = ix == 0 || ix == dims[0] - 1 || iz == 0 || iz == dims[2] - 1;
                let alpha = if iz < 3 { 1.0 } else { 0.0 };
                let u0 = if wall { 0.0 } else { 0.8 + 0.05 * (iy as f64) };
                cells.push(IfSdfSCell {
                    _1: make_sdf_cell(
                        alpha,
                        1.0e-5,
                        9.81 * (((iz as f64) + 0.5) * 0.1 - 0.3),
                        if wall { -1.0 } else { 0.0 },
                        0.2,
                        0.0,
                        [u0, 0.0, 0.0],
                        0.0,
                        [1.0; 3],
                    ),
                    _2: ifg::Vec3 { x: 0.1, y: 0.1, z: 0.1 },
                });
            }
        }
    }
    let dims_raw = pack_dims(dims);
    let if_cfg = pack_if_cfg(0.002, 0.1, 0.8, 0.0, 0.82, 0.60);
    let mut mg = MgScratch::alloc_with_sst(&rt, dims, false).unwrap();
    let mut g_pp = rt.buffer_from_slice(&cells).unwrap();
    solver
        .project_frozen_vof_n(&mut g_pp, dims_raw, if_cfg, &mut mg, 2)
        .expect("project_frozen_vof_n");

    let mut g_ref = rt.buffer_from_slice(&cells).unwrap();
    let d1 = [dims[0].div_ceil(2), dims[1].div_ceil(2), dims[2].div_ceil(2)];
    let d2 = [d1[0].div_ceil(2), d1[1].div_ceil(2), d1[2].div_ceil(2)];
    let d3 = [d2[0].div_ceil(2), d2[1].div_ceil(2), d2[2].div_ceil(2)];
    let d4 = [d3[0].div_ceil(2), d3[1].div_ceil(2), d3[2].div_ceil(2)];
    let s1 = rt.alloc_zeroed::<i32>((d1[0] * d1[1] * d1[2]).max(1)).unwrap();
    let s2 = rt.alloc_zeroed::<i32>((d2[0] * d2[1] * d2[2]).max(1)).unwrap();
    let s3 = rt.alloc_zeroed::<i32>((d3[0] * d3[1] * d3[2]).max(1)).unwrap();
    let s4 = rt.alloc_zeroed::<i32>((d4[0] * d4[1] * d4[2]).max(1)).unwrap();
    for _ in 0..2 {
        g_ref = solver
            .kernels()
            .if3_sdf_stretched_prgh_rhs_init(&g_ref, dims_raw, if_cfg)
            .unwrap();
        g_ref = solver
            .kernels()
            .if4_sdf_stretched_prgh_mg(&g_ref, dims_raw, if_cfg, &s1, &s2, &s3, &s4)
            .unwrap();
        g_ref = solver
            .kernels()
            .if5_sdf_stretched_vel_correct(&g_ref, dims_raw, if_cfg)
            .unwrap();
    }
    let a = g_pp.to_vec();
    let b = g_ref.to_vec();
    let a_bytes = unsafe {
        std::slice::from_raw_parts(a.as_ptr() as *const u8, a.len() * std::mem::size_of::<IfSdfSCell>())
    };
    let b_bytes = unsafe {
        std::slice::from_raw_parts(b.as_ptr() as *const u8, b.len() * std::mem::size_of::<IfSdfSCell>())
    };
    assert_eq!(a_bytes, b_bytes, "project_frozen_vof_n bit-for-bit parity mismatch");

    let mut mg_bad = MgScratch::alloc_with_sst(&rt, [16, 3, 4], false).unwrap();
    assert!(
        solver
            .project_frozen_vof_n(&mut g_pp, dims_raw, if_cfg, &mut mg_bad, 1)
            .is_err(),
        "project_frozen_vof_n must reject mismatched 3D MgScratch dims"
    );

    // 5. read_stretched_wrench matches if6_sdf_stretched_forces_moments and validates dims/sgrid/inputs.
    let sgrid_u = lam_cfd::interfoam::StretchedGrid3D::uniform(dims, [0.0, 0.0, 0.0], 0.1);
    let w = solver
        .read_stretched_wrench(&g_pp, &sgrid_u, 0.0, dims_raw, if_cfg, [0.0, 0.0, 0.0])
        .expect("read_stretched_wrench");
    let f = solver.read_stretched_forces(&g_pp, dims_raw, if_cfg).unwrap();
    assert!((w.fx_n - f.fx_n).abs() < 1.0e-5 && (w.fz_n - f.fz_n).abs() < 1.0e-5);
    assert!(w.my_nm.is_finite());
    let wrong_sgrid = lam_cfd::interfoam::StretchedGrid3D::uniform([4, 4, 6], [0.0, 0.0, 0.0], 0.1);
    assert!(
        solver
            .read_stretched_wrench(&g_pp, &wrong_sgrid, 0.0, dims_raw, if_cfg, [0.0, 0.0, 0.0])
            .is_err()
    );
    // Reject permuted dims (same cell count N=192) and non-positive / non-finite inputs.
    assert!(
        solver
            .read_stretched_wrench(&g_pp, &sgrid_u, 0.0, pack_dims([16, 3, 4]), if_cfg, [0.0; 3])
            .is_err(),
        "permuted dims must be rejected"
    );
    assert!(
        solver
            .read_stretched_wrench(
                &g_pp,
                &sgrid_u,
                0.0,
                ifg::Tuple2_7 { _1: 0, _2: ifg::Tuple2_8 { _1: 4, _2: 6 } },
                if_cfg,
                [0.0; 3]
            )
            .is_err(),
        "non-positive dims must be rejected"
    );
    assert!(
        solver
            .read_stretched_wrench(&g_pp, &sgrid_u, f64::NAN, dims_raw, if_cfg, [0.0; 3])
            .is_err(),
        "NaN z_shift must be rejected"
    );
    assert!(
        solver
            .read_stretched_wrench(&g_pp, &sgrid_u, 0.0, dims_raw, if_cfg, [f64::NAN, 0.0, 0.0])
            .is_err(),
        "NaN x_ref must be rejected"
    );
}
