use lam_artifacts::{SdfBrickArtifact, SdfBrickMeta, SdfCoarseMeta};
use lam_cfd::{
    D3Q19Populations, DambreakConfig, DambreakPreset, HydrofoilPolarConfig, InterfoamBodyKind,
    InterfoamSolver, InterfoamTurbulence, LesBodyKind, LesSdfWakeConfig, LesSgsModel, LesSolver,
    SdfFoil3DSpec, SdfPoseSpec, TaylorGreenConfig, interfoam_gen as ifg, les_gen as lg,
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

    // 1. Single-cell moments & equilibrium (`rho = 1, u = (0.05, 0, 0)`).
    let eq = D3Q19Populations::equilibrium(1.0, [0.05, 0.0, 0.0]);
    let mom = solver.eval_moments_eq(&eq).expect("moments_eq");
    assert!((mom.rho - 1.0).abs() < 1.0e-5, "rho={}", mom.rho);
    assert!((mom.u[0] - 0.05).abs() < 1.0e-5, "ux={}", mom.u[0]);
    assert!(mom.u[1].abs() < 1.0e-6 && mom.u[2].abs() < 1.0e-6);
    assert!((mom.feq.f[0] - 0.33208333).abs() < 1.0e-5);

    // 2. Pure laminar shear `d(u_x)/dy = 0.001`: both Vreman & WALE must yield zero `nu_sgs`.
    let sgs = solver
        .eval_sgs_viscosity(
            [[0.0, 0.0, 0.0], [0.001, 0.0, 0.0], [0.0, 0.0, 0.0]],
            LesSgsModel::Mixed {
                c_vreman: 0.036,
                c_wale: 0.105625,
            },
        )
        .expect("sgs");
    assert!(sgs.nu_sgs.abs() < 1.0e-9, "nu_sgs={}", sgs.nu_sgs);

    // 3. Single-cell HRR collision rate for `nu0 = 0.01`: `1 / (3 * 0.01 + 0.5) = 1.8867925`.
    let col = solver
        .eval_hrr_collide(&eq, [[0.0; 3]; 3], 0.01, 0.98, LesSgsModel::None)
        .expect("collide");
    assert!(
        (col.omega - 1.8867925).abs() < 1.0e-5,
        "omega={}",
        col.omega
    );
    assert!(col.nu_sgs.abs() < 1.0e-9);

    // 4. `4 x 4 x 8` periodic uniform flow invariance + SDF plate impulsive drag & momentum exchange.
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
    let zero_st = rt.alloc_zeroed::<lg::Tuple2_9>(128).unwrap();
    let ctx_init =
        lam_cfd::les::pack_les_ctx([4, 4, 8], 0.05, 0.98, LesSgsModel::None, [0.05, 0.0, 0.0], 1.0);
    let st0 = solver
        .kernels()
        .les4_sdf_d3q19_les_step(&zero_st, &geom_init, ctx_init)
        .unwrap();
    let dims_raw = lg::Tuple2_12 {
        _1: 4,
        _2: lg::Tuple2_13 { _1: 4, _2: 8 },
    };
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

    // 2. Uniform SDF `6 x 1 x 4` hydrostatic bulkhead (`19.5965 N`) + 1 SST/MG/MYC-PLIC step invariance.
    let bulkhead = build_interfoam_guide_bulkhead_brick();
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
            sdf_cells.push(lam_cfd::interfoam::make_sdf_cell(
                alpha,
                0.0,
                gz,
                bc,
                10.0,
                0.0,
                [0.0; 3],
                0.0,
                [1.0; 3],
            ));
        }
    }
    let sdf_in = rt.buffer_from_slice(&sdf_cells).unwrap();
    let sdf_baked = solver
        .bake_uniform_sdf_geom(
            &sdf_in,
            &InterfoamBodyKind::Brick(bulkhead.clone()),
            [6, 1, 4],
            [0.0, 0.0, 0.0],
            0.1,
            &SdfPoseSpec::default(),
        )
        .unwrap();
    let baked_vec = sdf_baked.to_vec();
    // Cell (ix=2, iz=1) -> index `2 * 4 + 1 = 9`: phi = 0.04, open.x = 0.0.
    assert!((baked_vec[9]._1._2.re - 0.04).abs() < 1.0e-5);
    assert!(baked_vec[9]._2._2._2.x.abs() < 1.0e-6);
    // Cell (ix=3, iz=1) -> index `3 * 4 + 1 = 13`: phi = -0.06, chi >= 0.99.
    assert!((baked_vec[13]._1._2.re - (-0.06)).abs() < 1.0e-5);
    assert!(baked_vec[13]._1._2.im >= 0.99);

    let dims_raw = lam_cfd::interfoam::pack_dims([6, 1, 4]);
    let cfg_u = lam_cfd::interfoam::pack_if_cfg(0.002, 0.1, 0.0, 1.0, 0.78, 0.58);
    let f0 = solver.read_sdf_forces(&sdf_baked, dims_raw, cfg_u).unwrap();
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
        .if2_sdf_mom_sst_predict(&sdf_baked, &kw0, dims_raw, cfg_u)
        .unwrap();
    let g2 = solver
        .kernels()
        .if3_sdf_prgh_rhs_init(&g1, dims_raw, cfg_u)
        .unwrap();
    let g3 = solver
        .kernels()
        .if4_sdf_prgh_mg(&g2, dims_raw, cfg_u, &s1, &s2, &s3, &s4)
        .unwrap();
    let g4 = solver
        .kernels()
        .if5_sdf_plic_vof_vel_step(&g3, dims_raw, cfg_u)
        .unwrap();
    let f1 = solver.read_sdf_forces(&g4, dims_raw, cfg_u).unwrap();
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
            s_cells.push(ifg::Tuple2_10 {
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

    // 1. Verify Rust `SdfFoil3DSpec::amc_naca0009(4.0).eval_world_phi` matches `if0_sdf_two_level_craft_geom`!
    let foil = SdfFoil3DSpec::amc_naca0009(4.0);
    let dims = [16usize, 8usize, 12usize];
    let dx = 0.015;
    let origin = [-0.12, -0.015, -0.09];
    let dummy_cells = vec![
        lam_cfd::interfoam::make_sdf_cell(1.0, 0.0, -1.0e-3, 0.0, 10.0, 0.0, [0.0; 3], 0.0, [1.0; 3]);
        dims[0] * dims[1] * dims[2]
    ];
    let grid_in = rt.buffer_from_slice(&dummy_cells).unwrap();
    let baked = solver
        .bake_uniform_sdf_geom(
            &grid_in,
            &InterfoamBodyKind::Craft {
                brick: None,
                foils: vec![foil],
            },
            dims,
            origin,
            dx,
            &SdfPoseSpec::default(),
        )
        .unwrap();
    let baked_vec = baked.to_vec();
    let mut max_phi_diff = 0.0f64;
    let mut inside_count = 0usize;
    for ix in 0..dims[0] {
        let x = origin[0] + ((ix as f64) + 0.5) * dx;
        for iy in 0..dims[1] {
            let y = origin[1] + ((iy as f64) + 0.5) * dx;
            for iz in 0..dims[2] {
                let z = origin[2] + ((iz as f64) + 0.5) * dx;
                let idx = (ix * dims[1] + iy) * dims[2] + iz;
                let phi_kern = baked_vec[idx]._1._2.re as f64;
                if phi_kern < 0.08 {
                    let phi_rust = foil.eval_world_phi([x, y, z]);
                    if phi_kern < 0.0 {
                        inside_count += 1;
                    }
                    max_phi_diff = max_phi_diff.max((phi_kern - phi_rust).abs());
                }
            }
        }
    }
    assert!(inside_count > 0, "expected interior foil cells");
    assert!(
        max_phi_diff < 5.0e-4,
        "Rust H105 SDF vs kernel phi mismatch: {max_phi_diff}"
    );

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
}
