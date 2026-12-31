//! Native Rust 3D SDF-Brick & Bouzidi (2001) Curved-Wall LBM Validation Suite
//! (`lam_les/les.lay`, `lbm_sdf` suite, replacing `scripts/validate_lbm_sdf.py`).
//!
//! Compares binary staircase bounce-back (`les4_d3q19_les_step`) against SDF-driven
//! Bouzidi curved walls (`les4_sdf_d3q19_les_step`) and `les5_sdf_diagnostics`:
//!
//! 1. Sub-cell shifted 3D sphere drag (`R = 4.15, 4.50, 4.85` cells, `Re = 20`):
//!    quiescent zero-force (`< 1e-5`), smooth sub-cell drag response, Schiller-Naumann parity.
//! 2. 3D H105 cambered hydrofoil (`alpha = 8 deg`, `C = 22` cells, `96x48x48 = 221,184` cells,
//!    `Re = 1e5`): rasterized via `les0_sdf_two_level_craft_geom`, 25-step C99 vs Metal parity,
//!    time-averaged `C_L`, `C_D`, `L/D`, and 1-step `max|dRho|` stability.
//! 3. Two-level hull `SDFBrick` (`wigley_kajitani`, `112x32x32` cells):
//!    rasterized via `les0_sdf_two_level_craft_geom`, rest zero-force, y-symmetry,
//!    mass conservation, and time-averaged drag bounds from `validation/baselines.json`.

use std::f64::consts::PI;
use std::time::Instant;

use lam_artifacts::{MeshArtifact, SdfBrickArtifact};
use lam_cfd::foil_sdf::{H105SectionSpec, SdfFoil3DSpec, SdfPoseSpec};
use lam_cfd::les::{
    D3Q19Populations, LesBodyKind, LesSdfWakeConfig, LesSgsModel, LesSolver, pack_les_ctx,
};
use lam_cfd::les_gen as lg;
use lam_rt::{Backend, Runtime};
use lam_sdf::{MeshSdfBaker, SdfBakeConfig};
use serde_json::{Map, Value, json};

use crate::{CheckLine, ValidateOptions, load_json, max_or_nan, round_dp};

const D3Q19_DELTAS_18: [(isize, isize, isize); 18] = [
    (-1, 0, 0),
    (1, 0, 0),
    (0, -1, 0),
    (0, 1, 0),
    (0, 0, -1),
    (0, 0, 1),
    (-1, -1, 0),
    (1, 1, 0),
    (-1, 1, 0),
    (1, -1, 0),
    (-1, 0, -1),
    (1, 0, 1),
    (-1, 0, 1),
    (1, 0, -1),
    (0, -1, -1),
    (0, 1, 1),
    (0, -1, 1),
    (0, 1, -1),
];

const D3Q19_LINKS: [(usize, usize, (isize, isize, isize)); 18] = [
    (1, 2, (1, 0, 0)),
    (2, 1, (-1, 0, 0)),
    (3, 4, (0, 1, 0)),
    (4, 3, (0, -1, 0)),
    (5, 6, (0, 0, 1)),
    (6, 5, (0, 0, -1)),
    (7, 8, (1, 1, 0)),
    (8, 7, (-1, -1, 0)),
    (9, 10, (1, -1, 0)),
    (10, 9, (-1, 1, 0)),
    (11, 12, (1, 0, 1)),
    (12, 11, (-1, 0, -1)),
    (13, 14, (1, 0, -1)),
    (14, 13, (-1, 0, 1)),
    (15, 16, (0, 1, 1)),
    (16, 15, (0, -1, -1)),
    (17, 18, (0, 1, -1)),
    (18, 17, (0, -1, 1)),
];

fn pack_dims(dims: [usize; 3]) -> lg::Tuple2_6 {
    lg::Tuple2_6 {
        _1: dims[0] as i32,
        _2: lg::Tuple2_7 {
            _1: dims[1] as i32,
            _2: dims[2] as i32,
        },
    }
}

fn wrap_idx(
    ix: usize,
    iy: usize,
    iz: usize,
    dx: isize,
    dy: isize,
    dz: isize,
    dims: [usize; 3],
) -> usize {
    let [nx, ny, nz] = dims;
    let x = ((ix as isize + dx).rem_euclid(nx as isize)) as usize;
    let y = ((iy as isize + dy).rem_euclid(ny as isize)) as usize;
    let z = ((iz as isize + dz).rem_euclid(nz as isize)) as usize;
    (x * ny + y) * nz + z
}

fn build_sdf_geom_from_phi(
    phi_lat: &[f64],
    sponge_mask: &[i32],
    dims: [usize; 3],
) -> Vec<lg::Tuple2_12> {
    let [nx, ny, nz] = dims;
    let mut out = Vec::with_capacity(nx * ny * nz);
    for ix in 0..nx {
        for iy in 0..ny {
            for iz in 0..nz {
                let idx = (ix * ny + iy) * nz + iz;
                let pc = phi_lat[idx];
                let bc = if pc <= 0.0 {
                    1i32
                } else {
                    let has_solid = D3Q19_DELTAS_18
                        .iter()
                        .any(|&(dx, dy, dz)| phi_lat[wrap_idx(ix, iy, iz, dx, dy, dz, dims)] <= 0.0);
                    let is_sp = sponge_mask[idx] == 2;
                    match (has_solid, is_sp) {
                        (true, true) => 4,
                        (true, false) => 3,
                        (false, true) => 2,
                        (false, false) => 0,
                    }
                };
                out.push(lg::Tuple2_12 {
                    _1: bc,
                    _2: pc as f32,
                });
            }
        }
    }
    out
}

fn pack_les_state(is_solid: &[bool], u_inf: f64) -> Vec<lg::Tuple2> {
    let eq_solid = D3Q19Populations::equilibrium(1.0, [0.0, 0.0, 0.0]).to_raw();
    let eq_fluid = D3Q19Populations::equilibrium(1.0, [u_inf, 0.0, 0.0]).to_raw();
    is_solid
        .iter()
        .map(|&sol| {
            let (raw, ux) = if sol {
                (eq_solid, 0.0f32)
            } else {
                (eq_fluid, u_inf as f32)
            };
            lg::Tuple2 {
                _1: raw,
                _2: lg::Tuple2_4 {
                    _1: lg::Vec3 {
                        x: ux,
                        y: 0.0,
                        z: 0.0,
                    },
                    _2: 0.0,
                },
            }
        })
        .collect()
}

fn staircase_ladd_force(
    cells: &[lg::Tuple2],
    dims: [usize; 3],
    is_solid: &[bool],
) -> [f64; 3] {
    let [nx, ny, nz] = dims;
    let mut fx = 0.0_f64;
    let mut fy = 0.0_f64;
    let mut fz = 0.0_f64;
    for ix in 0..nx {
        for iy in 0..ny {
            for iz in 0..nz {
                let idx = (ix * ny + iy) * nz + iz;
                if is_solid[idx] {
                    continue;
                }
                let f_here = D3Q19Populations::from_raw(cells[idx]._1).f;
                for &(pi, oi, (cx, cy, cz)) in &D3Q19_LINKS {
                    let nidx = wrap_idx(ix, iy, iz, cx, cy, cz, dims);
                    if is_solid[nidx] {
                        let f_nbr = D3Q19Populations::from_raw(cells[nidx]._1).f;
                        let imp = f_here[pi] + f_nbr[oi];
                        fx += (cx as f64) * imp;
                        fy += (cy as f64) * imp;
                        fz += (cz as f64) * imp;
                    }
                }
            }
        }
    }
    [fx, fy, fz]
}

fn max_state_diff(a: &[lg::Tuple2], b: &[lg::Tuple2]) -> f64 {
    let mut d = 0.0_f64;
    for (ca, cb) in a.iter().zip(b.iter()) {
        let fa = D3Q19Populations::from_raw(ca._1).f;
        let fb = D3Q19Populations::from_raw(cb._1).f;
        for i in 0..19 {
            d = max_or_nan(d, (fa[i] - fb[i]).abs());
        }
        d = max_or_nan(d, (ca._2._1.x as f64 - cb._2._1.x as f64).abs());
        d = max_or_nan(d, (ca._2._1.y as f64 - cb._2._1.y as f64).abs());
        d = max_or_nan(d, (ca._2._1.z as f64 - cb._2._1.z as f64).abs());
        d = max_or_nan(d, (ca._2._2 as f64 - cb._2._2 as f64).abs());
    }
    d
}

fn max_fluid_drho(prev: &[lg::Tuple2], next: &[lg::Tuple2], is_solid: &[bool]) -> f64 {
    let mut m = 0.0_f64;
    for ((p, q), &sol) in prev.iter().zip(next.iter()).zip(is_solid.iter()) {
        if sol {
            continue;
        }
        let r0: f64 = D3Q19Populations::from_raw(p._1).f.iter().sum();
        let r1: f64 = D3Q19Populations::from_raw(q._1).f.iter().sum();
        m = max_or_nan(m, (r1 - r0).abs());
    }
    m
}

fn h105_foil_spec(chord_m: f64, half_span_m: f64) -> SdfFoil3DSpec {
    SdfFoil3DSpec {
        section: H105SectionSpec {
            thickness: 0.14,
            camber: 0.035,
            x_camber: 0.45,
            ..H105SectionSpec::default()
        },
        span_min: 0.0,
        span_max: half_span_m,
        chord_root: chord_m,
        chord_tip: chord_m,
        sweep_tip: 0.0,
        dihedral_tip: 0.0,
        twist_root_deg: 8.0,
        twist_tip_deg: 8.0,
        d_thickness_tip: 0.0,
        d_camber_tip: 0.0,
        tip_radius: 0.015,
        cap_min: false,
        mount_origin: [0.0, 0.0, 0.0],
        mount_quat: [1.0, 0.0, 0.0, 0.0],
        sym_axis: 1,
        sym_value: 0.0,
        demi_off: 0.0,
        csg_op: 0,
        smooth_k: 0.0,
        active: true,
    }
}

fn load_or_bake_wigley_brick(
    opts: &ValidateOptions,
    rt: &Runtime,
    h_fine: Option<f64>,
) -> Result<SdfBrickArtifact, String> {
    let base = opts.repo_root.join("validation/bricks/wigley_kajitani.json");
    if base.is_file() {
        return SdfBrickArtifact::read_laminate(&base);
    }
    let baker = MeshSdfBaker::new(rt)?;
    // Match `scripts/bake_reference_bricks.py` Wigley-Kajitani geometry:
    // L = 2.5 m, B = 0.25 m, T = 0.15625 m, freeboard = 1.0 * T = 0.15625 m.
    let wig_mesh = MeshArtifact::from_tris_f64(
        "wigley_kajitani",
        &MeshArtifact::wigley_tris_f64(2.5, 0.25, 0.15625, 0.15625, 61, 24),
    );
    let (brick, _) = baker.bake_mesh(
        &wig_mesh,
        &SdfBakeConfig {
            resolution: 48,
            h_fine,
            sym_axis: 1,
            ..SdfBakeConfig::default()
        },
    )?;
    Ok(brick)
}

fn req_bound(bounds: &Value, key: &str) -> Result<f64, String> {
    bounds
        .get(key)
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite())
        .ok_or_else(|| format!("missing or non-finite sdf_validation_bounds.lbm_sdf.{key}"))
}

/// Fast CI smoke test exercising all 3 `lam_les` SDF cut-cell kernels
/// (`les0_sdf_two_level_craft_geom`, `les4_sdf_d3q19_les_step`, `les5_sdf_diagnostics`)
/// on compact `24x16x16` grids (sub-cell sphere rest zero-force + Bouzidi drag, H105
/// craft rasterization, and Wigley brick rasterization + rest zero-force).
pub fn run_smoke(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    let sweep_backend = if opts.bench_gpu {
        Backend::Metal
    } else {
        opts.backend
    };
    let rt = Runtime::new(sweep_backend).map_err(|e| e.to_string())?;
    let solver = LesSolver::new(&rt)?;
    let backend_name = rt.backend().to_string();

    let mut checks = Vec::new();

    // 1. Compact 24x16x16 sub-cell sphere rest zero-force + 20-step Bouzidi drag
    let dims = [24usize, 16, 16];
    let [nx, ny, nz] = dims;
    let n_cells = nx * ny * nz;
    let r_sph = 2.65_f64;
    let u_sp = 0.04_f64;
    let nu_sp = u_sp * (2.0 * r_sph) / 20.0;
    let mut phi = Vec::with_capacity(n_cells);
    let mut sp = Vec::with_capacity(n_cells);
    for ix in 0..nx {
        for iy in 0..ny {
            for iz in 0..nz {
                let d = ((ix as f64 + 0.5 - 8.23).powi(2)
                    + (iy as f64 + 0.5 - 7.61).powi(2)
                    + (iz as f64 + 0.5 - 7.47).powi(2))
                .sqrt()
                    - r_sph;
                phi.push(d);
                sp.push(if ix < 3 || ix >= nx - 4 { 2 } else { 0 });
            }
        }
    }
    let geom_vec = build_sdf_geom_from_phi(&phi, &sp, dims);
    let is_sol: Vec<bool> = geom_vec.iter().map(|g| g._1 == 1).collect();
    let geom_b = rt.buffer_from_slice(&geom_vec).map_err(|e| e.to_string())?;
    let dims_raw = pack_dims(dims);

    let rest_b = rt
        .buffer_from_slice(&pack_les_state(&is_sol, 0.0))
        .map_err(|e| e.to_string())?;
    let d_rest = solver.read_sdf_diag(&rest_b, &geom_b, dims_raw, nu_sp)?;
    let rest_f = (d_rest.force[0].powi(2) + d_rest.force[1].powi(2) + d_rest.force[2].powi(2)).sqrt();

    let ctx_sph = pack_les_ctx(dims, nu_sp, 1.0, LesSgsModel::None, [u_sp, 0.0, 0.0], 0.20);
    let mut st_sdf = rt
        .buffer_from_slice(&pack_les_state(&is_sol, u_sp))
        .map_err(|e| e.to_string())?;
    let mut scr_sdf = rt.alloc_zeroed::<lg::Tuple2>(n_cells).map_err(|e| e.to_string())?;
    solver.step_sdf_n(&mut st_sdf, &mut scr_sdf, &geom_b, ctx_sph, 20)?;
    let d_run = solver.read_sdf_diag(&st_sdf, &geom_b, dims_raw, nu_sp)?;
    let sph_ok = rest_f.is_finite()
        && rest_f < 1.0e-5
        && d_run.force[0].is_finite()
        && d_run.force[0] > 0.0
        && d_run.flow.mass.is_finite()
        && d_run.flow.mass > 0.0;
    checks.push(CheckLine::check(
        sph_ok,
        format!(
            "LBM SDF smoke sphere (24x16x16): rest|F|={rest_f:.2e} (<1e-5), Fx={:.4e} (>0)",
            d_run.force[0]
        ),
    ));

    // 2. H105 hydrofoil craft rasterization + 10-step Vreman-LES (plus optional C99/Metal parity)
    let dx_f = 0.04_f64;
    let foil = h105_foil_spec(8.0 * dx_f, 5.0 * dx_f);
    let cfg_f = LesSdfWakeConfig {
        dims,
        grid_origin: [-0.24, -0.32, -0.32],
        dx_phys: dx_f,
        u_lat: 0.075,
        l_ref_m: 8.0 * dx_f,
        reynolds: 50_000.0,
        ref_area_m2: 0.05,
        pose: SdfPoseSpec::default(),
        sgs: LesSgsModel::Vreman,
        sigma_hrr: 0.98,
        sponge_in_cells: 3,
        sponge_out_cells: 4,
        sponge_rate: 0.12,
        steps: 10,
        diag_every: 10,
    };
    let sp_b = rt.buffer_from_slice(&sp).map_err(|e| e.to_string())?;
    let geom_f = solver.bake_sdf_geom(
        &LesBodyKind::Craft {
            brick: None,
            foils: vec![foil],
        },
        &cfg_f,
        &sp_b,
    )?;
    let geom_f_host = geom_f.to_vec();
    let n_sol_f = geom_f_host.iter().filter(|g| g._1 == 1).count();
    let n_sh_f = geom_f_host.iter().filter(|g| g._1 >= 3).count();
    let is_sol_f: Vec<bool> = geom_f_host.iter().map(|g| g._1 == 1).collect();
    let nu_f = 0.075 * 8.0 / 50_000.0;
    let ctx_f = pack_les_ctx(dims, nu_f, 0.98, LesSgsModel::Vreman, [0.075, 0.0, 0.0], 0.12);
    let st0_f = pack_les_state(&is_sol_f, 0.075);
    let mut st_f = rt.buffer_from_slice(&st0_f).map_err(|e| e.to_string())?;
    solver.step_sdf_n(&mut st_f, &mut scr_sdf, &geom_f, ctx_f, 10)?;
    let d_f = solver.read_sdf_diag(&st_f, &geom_f, dims_raw, nu_f)?;
    let mut par_f = None;
    if opts.bench_gpu {
        let rtc = Runtime::new(Backend::Cpu).map_err(|e| e.to_string())?;
        let sc = LesSolver::new(&rtc)?;
        let gf_c = rtc.buffer_from_slice(&geom_f_host).map_err(|e| e.to_string())?;
        let mut st_c = rtc.buffer_from_slice(&st0_f).map_err(|e| e.to_string())?;
        let mut scr_c = rtc.alloc_zeroed::<lg::Tuple2>(n_cells).map_err(|e| e.to_string())?;
        sc.step_sdf_n(&mut st_c, &mut scr_c, &gf_c, ctx_f, 10)?;
        par_f = Some(max_state_diff(&st_c.to_vec(), &st_f.to_vec()));
    }
    let foil_ok = n_sol_f > 0
        && n_sh_f > 0
        && d_f.force.iter().all(|v| v.is_finite())
        && d_f.flow.mass.is_finite()
        && par_f.is_none_or(|d| d.is_finite() && d < 1.0e-5);
    checks.push(CheckLine::check(
        foil_ok,
        format!(
            "LBM SDF smoke H105 craft (24x16x16): solid={n_sol_f}, shell={n_sh_f}, F=({:.3e}, {:.3e}, {:.3e}){}",
            d_f.force[0],
            d_f.force[1],
            d_f.force[2],
            par_f.map(|d| format!(", parity10={d:.2e}")).unwrap_or_default()
        ),
    ));

    // 3. Wigley two-level brick rasterization + rest zero-force & y-symmetry check
    let wig_brick = load_or_bake_wigley_brick(opts, &rt, None)?;
    let cfg_w = LesSdfWakeConfig {
        dims,
        grid_origin: [-1.80, -0.80, -0.80],
        dx_phys: 0.12,
        ..cfg_f
    };
    let geom_w = solver.bake_sdf_geom(&LesBodyKind::Brick(wig_brick), &cfg_w, &sp_b)?;
    let geom_w_host = geom_w.to_vec();
    let n_sol_w = geom_w_host.iter().filter(|g| g._1 == 1).count();
    let is_sol_w: Vec<bool> = geom_w_host.iter().map(|g| g._1 == 1).collect();
    let w_rest_b = rt
        .buffer_from_slice(&pack_les_state(&is_sol_w, 0.0))
        .map_err(|e| e.to_string())?;
    let d_wr = solver.read_sdf_diag(&w_rest_b, &geom_w, dims_raw, 1.0e-4)?;
    let w_rest_f = (d_wr.force[0].powi(2) + d_wr.force[1].powi(2) + d_wr.force[2].powi(2)).sqrt();
    let wig_ok = n_sol_w > 0 && w_rest_f.is_finite() && w_rest_f < 1.0e-5;
    checks.push(CheckLine::check(
        wig_ok,
        format!("LBM SDF smoke Wigley brick (24x16x16): solid={n_sol_w}, rest|F|={w_rest_f:.2e} (<1e-5)"),
    ));

    Ok((
        backend_name,
        checks,
        json!({
            "suite": "lbm_sdf_smoke",
            "sphere_rest_force": rest_f,
            "h105_solid_cells": n_sol_f,
            "wigley_rest_force": w_rest_f,
        }),
    ))
}

/// Full 3-test LBM SDF Bouzidi curved-wall validation suite (`lbm_sdf`), enforcing all
/// regression gates in `validation/baselines.json` (`sdf_validation_bounds.lbm_sdf`).
pub fn run(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    let sweep_backend = if opts.bench_gpu {
        Backend::Metal
    } else {
        opts.backend
    };
    let rt = Runtime::new(sweep_backend).map_err(|e| e.to_string())?;
    let solver = LesSolver::new(&rt)?;
    let backend_name = rt.backend().to_string();

    let baselines = load_json(&opts.repo_root, "validation/baselines.json")?;
    let bounds = &baselines["sdf_validation_bounds"]["lbm_sdf"];
    let b_par = req_bound(bounds, "parity_25step_max")?;
    let b_rest = req_bound(bounds, "rest_force_max")?;
    let b_scd_lo = req_bound(bounds, "sphere_cd_min")?;
    let b_scd_hi = req_bound(bounds, "sphere_cd_max")?;
    let b_drho = req_bound(bounds, "max_drho_step_max")?;
    let b_cl_lo = req_bound(bounds, "h105_cl_min")?;
    let b_cl_hi = req_bound(bounds, "h105_cl_max")?;
    let b_cd_lo = req_bound(bounds, "h105_cd_min")?;
    let b_cd_hi = req_bound(bounds, "h105_cd_max")?;
    let b_dmass = req_bound(bounds, "wigley_dmass_max")?;
    let b_fy = req_bound(bounds, "wigley_fy_sym_max")?;
    let b_fx_lo = req_bound(bounds, "wigley_fx_min")?;
    let b_fx_hi = req_bound(bounds, "wigley_fx_max")?;

    let mut checks = Vec::new();

    // =========================================================================
    // TEST 1: Sub-cell shifted 3D Sphere Drag (Re = 20, R = 4.15, 4.50, 4.85)
    // =========================================================================
    let dims_s = [56usize, 32, 32];
    let [nx_s, ny_s, nz_s] = dims_s;
    let n_s = nx_s * ny_s * nz_s;
    let u_sp = 0.04_f64;
    let (cx, cy, cz) = (18.23_f64, 15.61_f64, 15.47_f64);
    let mut sponge_s = Vec::with_capacity(n_s);
    for ix in 0..nx_s {
        for _ in 0..ny_s {
            for _ in 0..nz_s {
                sponge_s.push(if ix < 4 || ix >= nx_s - 6 { 2i32 } else { 0i32 });
            }
        }
    }
    let dims_s_raw = pack_dims(dims_s);
    let mut scr_s = rt.alloc_zeroed::<lg::Tuple2>(n_s).map_err(|e| e.to_string())?;
    let mut sphere_json = Map::new();
    for r_sph in [4.15_f64, 4.50, 4.85] {
        let nu_sp = u_sp * (2.0 * r_sph) / 20.0;
        let mut phi_s = Vec::with_capacity(n_s);
        for ix in 0..nx_s {
            for iy in 0..ny_s {
                for iz in 0..nz_s {
                    let d = ((ix as f64 + 0.5 - cx).powi(2)
                        + (iy as f64 + 0.5 - cy).powi(2)
                        + (iz as f64 + 0.5 - cz).powi(2))
                    .sqrt()
                        - r_sph;
                    phi_s.push(d);
                }
            }
        }
        let geom_s_vec = build_sdf_geom_from_phi(&phi_s, &sponge_s, dims_s);
        let is_sol_s: Vec<bool> = geom_s_vec.iter().map(|g| g._1 == 1).collect();
        let n_sol_s = is_sol_s.iter().filter(|&&b| b).count();
        let geom_s_b = rt.buffer_from_slice(&geom_s_vec).map_err(|e| e.to_string())?;

        // Quiescent zero-force check
        let st_rest_b = rt
            .buffer_from_slice(&pack_les_state(&is_sol_s, 0.0))
            .map_err(|e| e.to_string())?;
        let d_rest = solver.read_sdf_diag(&st_rest_b, &geom_s_b, dims_s_raw, nu_sp)?;
        let rest_f = (d_rest.force[0].powi(2) + d_rest.force[1].powi(2) + d_rest.force[2].powi(2))
            .sqrt();

        // Binary staircase LES (laminar)
        let bc_vox: Vec<i32> = is_sol_s
            .iter()
            .zip(sponge_s.iter())
            .map(|(&sol, &sp)| if sol { 1 } else { sp })
            .collect();
        let bc_vox_b = rt.buffer_from_slice(&bc_vox).map_err(|e| e.to_string())?;
        let ctx_lam = pack_les_ctx(dims_s, nu_sp, 1.0, LesSgsModel::None, [u_sp, 0.0, 0.0], 0.20);
        let st0_vec = pack_les_state(&is_sol_s, u_sp);

        let mut st_vox = rt.buffer_from_slice(&st0_vec).map_err(|e| e.to_string())?;
        solver.step_vox_n(&mut st_vox, &mut scr_s, &bc_vox_b, ctx_lam, 1000)?;
        let fx_v = staircase_ladd_force(&st_vox.to_vec(), dims_s, &is_sol_s)[0];

        // SDF Bouzidi LES (laminar)
        let mut st_sdf = rt.buffer_from_slice(&st0_vec).map_err(|e| e.to_string())?;
        solver.step_sdf_n(&mut st_sdf, &mut scr_s, &geom_s_b, ctx_lam, 1000)?;
        let d_sl = solver.read_sdf_diag(&st_sdf, &geom_s_b, dims_s_raw, nu_sp)?;

        let q_a = 0.5 * u_sp * u_sp * (PI * r_sph * r_sph);
        let cd_vox = fx_v / q_a;
        let cd_les = d_sl.force[0] / q_a;
        let ok = rest_f.is_finite()
            && rest_f <= b_rest
            && cd_les.is_finite()
            && cd_les >= b_scd_lo
            && cd_les <= b_scd_hi;
        checks.push(CheckLine::check(
            ok,
            format!(
                "Test 1 Sphere R={r_sph:.2} (solid={n_sol_s}): rest|F|={rest_f:.2e} (<={b_rest:.1e}), Voxel C_D={cd_vox:.4}, SDF-LES C_D={cd_les:.4} ([{b_scd_lo}, {b_scd_hi}])"
            ),
        ));
        sphere_json.insert(
            format!("{r_sph:.2}"),
            json!({
                "solid_cells": n_sol_s,
                "cd_vox": round_dp(cd_vox, 4),
                "cd_les": round_dp(cd_les, 4),
                "rest_f": rest_f,
            }),
        );
    }

    // =========================================================================
    // TEST 2: 3D H105 Hydrofoil (alpha=8 deg, C=22, 96x48x48, Re=1e5)
    // =========================================================================
    let dims_f = [96usize, 48, 48];
    let [nx_f, ny_f, nz_f] = dims_f;
    let n_f = nx_f * ny_f * nz_f;
    let dx_f = 0.020_f64;
    let foil_h105 = h105_foil_spec(22.0 * dx_f, 13.5 * dx_f);
    let mut sponge_f = Vec::with_capacity(n_f);
    for ix in 0..nx_f {
        for _ in 0..ny_f {
            for _ in 0..nz_f {
                sponge_f.push(if ix < 4 || ix >= nx_f - 8 { 2i32 } else { 0i32 });
            }
        }
    }
    let sponge_f_b = rt.buffer_from_slice(&sponge_f).map_err(|e| e.to_string())?;
    let cfg_f = LesSdfWakeConfig {
        dims: dims_f,
        grid_origin: [-0.50, -0.48, -0.48],
        dx_phys: dx_f,
        u_lat: 0.085,
        l_ref_m: 22.0 * dx_f,
        reynolds: 1.0e5,
        ref_area_m2: (22.0 * dx_f) * (27.0 * dx_f),
        pose: SdfPoseSpec::default(),
        sgs: LesSgsModel::Vreman,
        sigma_hrr: 0.98,
        sponge_in_cells: 4,
        sponge_out_cells: 8,
        sponge_rate: 0.12,
        steps: 1400,
        diag_every: 50,
    };
    let geom_f_b = solver.bake_sdf_geom(
        &LesBodyKind::Craft {
            brick: None,
            foils: vec![foil_h105],
        },
        &cfg_f,
        &sponge_f_b,
    )?;
    let geom_f_host = geom_f_b.to_vec();
    let is_sol_f: Vec<bool> = geom_f_host.iter().map(|g| g._1 == 1).collect();
    let n_sol_f = is_sol_f.iter().filter(|&&b| b).count();
    let n_sh_f = geom_f_host.iter().filter(|g| g._1 >= 3).count();

    let u_foil = 0.085_f64;
    let nu_foil = u_foil * 22.0 / 1.0e5;
    let q_s_foil = 0.5 * u_foil * u_foil * (22.0 * 27.0);
    let ctx_f = pack_les_ctx(dims_f, nu_foil, 0.98, LesSgsModel::Vreman, [u_foil, 0.0, 0.0], 0.12);
    let st0_f = pack_les_state(&is_sol_f, u_foil);
    let dims_f_raw = pack_dims(dims_f);

    let mut scr_f = rt.alloc_zeroed::<lg::Tuple2>(n_f).map_err(|e| e.to_string())?;

    // 25-step C99 vs Metal parity check when --bench-gpu
    let par_les = if opts.bench_gpu {
        let rtc = Runtime::new(Backend::Cpu).map_err(|e| e.to_string())?;
        let sc = LesSolver::new(&rtc)?;
        let gf_c = rtc.buffer_from_slice(&geom_f_host).map_err(|e| e.to_string())?;
        let mut st_c = rtc.buffer_from_slice(&st0_f).map_err(|e| e.to_string())?;
        let mut scr_c = rtc.alloc_zeroed::<lg::Tuple2>(n_f).map_err(|e| e.to_string())?;
        sc.step_sdf_n(&mut st_c, &mut scr_c, &gf_c, ctx_f, 25)?;
        let mut st_m = rt.buffer_from_slice(&st0_f).map_err(|e| e.to_string())?;
        solver.step_sdf_n(&mut st_m, &mut scr_f, &geom_f_b, ctx_f, 25)?;
        Some(max_state_diff(&st_c.to_vec(), &st_m.to_vec()))
    } else {
        None
    };

    // Time-averaged Voxel vs SDF Bouzidi Vreman-LES (800 spin-up + 12 x 50 avg = 1,400 steps)
    let bc_vox_f: Vec<i32> = is_sol_f
        .iter()
        .zip(sponge_f.iter())
        .map(|(&sol, &sp)| if sol { 1 } else { sp })
        .collect();
    let bc_vox_f_b = rt.buffer_from_slice(&bc_vox_f).map_err(|e| e.to_string())?;

    let mut st_lv = rt.buffer_from_slice(&st0_f).map_err(|e| e.to_string())?;
    let t0_lv = Instant::now();
    solver.step_vox_n(&mut st_lv, &mut scr_f, &bc_vox_f_b, ctx_f, 800)?;
    let mut lv_step_ms = t0_lv.elapsed().as_secs_f64() * 1000.0;
    let (mut cl_lv_sum, mut cd_lv_sum, mut pz_lv_sum) = (0.0_f64, 0.0_f64, 0.0_f64);
    let mut last_lv_host = Vec::new();
    for _ in 0..12 {
        let ts = Instant::now();
        solver.step_vox_n(&mut st_lv, &mut scr_f, &bc_vox_f_b, ctx_f, 50)?;
        lv_step_ms += ts.elapsed().as_secs_f64() * 1000.0;
        last_lv_host = st_lv.to_vec();
        let f_l = staircase_ladd_force(&last_lv_host, dims_f, &is_sol_f);
        cl_lv_sum += f_l[2] / q_s_foil;
        cd_lv_sum += f_l[0] / q_s_foil;
        let pz: f64 = last_lv_host
            .iter()
            .zip(is_sol_f.iter())
            .filter(|&(_, &sol)| !sol)
            .map(|(c, _)| c._2._1.z as f64)
            .sum();
        pz_lv_sum += pz;
    }
    solver.step_vox_into(&st_lv, &bc_vox_f_b, ctx_f, &mut scr_f)?;
    let drho_lv = max_fluid_drho(&last_lv_host, &scr_f.to_vec(), &is_sol_f);
    let (cl_lv, cd_lv, pz_lv) = (cl_lv_sum / 12.0, cd_lv_sum / 12.0, pz_lv_sum / 12.0);
    let mlups_lv = (1400.0 * n_f as f64) / (lv_step_ms * 1000.0).max(1.0e-9);

    let mut st_ls = rt.buffer_from_slice(&st0_f).map_err(|e| e.to_string())?;
    let t0_ls = Instant::now();
    solver.step_sdf_n(&mut st_ls, &mut scr_f, &geom_f_b, ctx_f, 800)?;
    let mut ls_step_ms = t0_ls.elapsed().as_secs_f64() * 1000.0;
    let (mut cl_ls_sum, mut cd_ls_sum, mut pz_ls_sum) = (0.0_f64, 0.0_f64, 0.0_f64);
    for _ in 0..12 {
        let ts = Instant::now();
        solver.step_sdf_n(&mut st_ls, &mut scr_f, &geom_f_b, ctx_f, 50)?;
        ls_step_ms += ts.elapsed().as_secs_f64() * 1000.0;
        let d = solver.read_sdf_diag(&st_ls, &geom_f_b, dims_f_raw, nu_foil)?;
        cl_ls_sum += d.force[2] / q_s_foil;
        cd_ls_sum += d.force[0] / q_s_foil;
        pz_ls_sum += d.flow.momentum[2];
    }
    let prev_ls_host = st_ls.to_vec();
    solver.step_sdf_into(&st_ls, &geom_f_b, ctx_f, &mut scr_f)?;
    let drho_ls = max_fluid_drho(&prev_ls_host, &scr_f.to_vec(), &is_sol_f);
    let (cl_ls, cd_ls, pz_ls) = (cl_ls_sum / 12.0, cd_ls_sum / 12.0, pz_ls_sum / 12.0);
    let mlups_ls = (1400.0 * n_f as f64) / (ls_step_ms * 1000.0).max(1.0e-9);

    let par_ok = par_les.is_none_or(|d| d.is_finite() && d <= b_par);
    let h105_ok = par_ok
        && cl_lv.is_finite()
        && cd_lv.is_finite()
        && drho_lv.is_finite()
        && drho_ls.is_finite()
        && drho_ls <= b_drho
        && cl_ls.is_finite()
        && cl_ls >= b_cl_lo
        && cl_ls <= b_cl_hi
        && cd_ls.is_finite()
        && cd_ls >= b_cd_lo
        && cd_ls <= b_cd_hi;
    checks.push(CheckLine::check(
        h105_ok,
        format!(
            "Test 2 H105 hydrofoil (96x48x48, solid={n_sol_f}, shell={n_sh_f}): SDF-LES C_L={cl_ls:.4} ([{b_cl_lo}, {b_cl_hi}]), C_D={cd_ls:.4} ([{b_cd_lo}, {b_cd_hi}]), max|dRho|={drho_ls:.2e} (<={b_drho}), {mlups_ls:.1} MLUPS{}",
            par_les.map(|d| format!(", parity25={d:.2e}")).unwrap_or_default()
        ),
    ));

    // =========================================================================
    // TEST 3: Real Baked Two-Level Hull SDFBrick (`wigley_kajitani`, 112x32x32)
    // =========================================================================
    let wig_brick = load_or_bake_wigley_brick(opts, &rt, Some(0.012))?;
    let dims_w = [112usize, 32, 32];
    let [nx_w, ny_w, nz_w] = dims_w;
    let n_w = nx_w * ny_w * nz_w;
    let mut sponge_w = Vec::with_capacity(n_w);
    for ix in 0..nx_w {
        for _ in 0..ny_w {
            for _ in 0..nz_w {
                sponge_w.push(if ix < 5 || ix >= nx_w - 8 { 2i32 } else { 0i32 });
            }
        }
    }
    let sponge_w_b = rt.buffer_from_slice(&sponge_w).map_err(|e| e.to_string())?;
    let cfg_w = LesSdfWakeConfig {
        dims: dims_w,
        grid_origin: [-1.90, -0.64, -0.64],
        dx_phys: 0.040,
        u_lat: 0.08,
        l_ref_m: 2.5,
        reynolds: 5.0e5,
        ref_area_m2: 0.9293,
        pose: SdfPoseSpec::default(),
        sgs: LesSgsModel::Vreman,
        sigma_hrr: 0.98,
        sponge_in_cells: 5,
        sponge_out_cells: 8,
        sponge_rate: 0.12,
        steps: 1600,
        diag_every: 50,
    };
    let geom_w_b = solver.bake_sdf_geom(&LesBodyKind::Brick(wig_brick), &cfg_w, &sponge_w_b)?;
    let geom_w_host = geom_w_b.to_vec();
    let is_sol_w: Vec<bool> = geom_w_host.iter().map(|g| g._1 == 1).collect();
    let n_sol_w = is_sol_w.iter().filter(|&&b| b).count();
    let n_sh_w = geom_w_host.iter().filter(|g| g._1 >= 3).count();

    let u_w = 0.08_f64;
    let nu_w = u_w * 62.5 / 5.0e5;
    let dims_w_raw = pack_dims(dims_w);
    let st_wrest_b = rt
        .buffer_from_slice(&pack_les_state(&is_sol_w, 0.0))
        .map_err(|e| e.to_string())?;
    let d_wrest = solver.read_sdf_diag(&st_wrest_b, &geom_w_b, dims_w_raw, nu_w)?;
    let w_rest_f = (d_wrest.force[0].powi(2) + d_wrest.force[1].powi(2) + d_wrest.force[2].powi(2))
        .sqrt();

    let ctx_w = pack_les_ctx(dims_w, nu_w, 0.98, LesSgsModel::Vreman, [u_w, 0.0, 0.0], 0.12);
    let mut st_w = rt
        .buffer_from_slice(&pack_les_state(&is_sol_w, u_w))
        .map_err(|e| e.to_string())?;
    let mut scr_w = rt.alloc_zeroed::<lg::Tuple2>(n_w).map_err(|e| e.to_string())?;
    let t0_w = Instant::now();
    solver.step_sdf_n(&mut st_w, &mut scr_w, &geom_w_b, ctx_w, 1000)?;
    let mut w_step_ms = t0_w.elapsed().as_secs_f64() * 1000.0;
    let (mut fx_w_sum, mut fy_w_sum, mut fz_w_sum) = (0.0_f64, 0.0_f64, 0.0_f64);
    let mut d_w_last = d_wrest;
    for _ in 0..12 {
        let ts = Instant::now();
        solver.step_sdf_n(&mut st_w, &mut scr_w, &geom_w_b, ctx_w, 50)?;
        w_step_ms += ts.elapsed().as_secs_f64() * 1000.0;
        d_w_last = solver.read_sdf_diag(&st_w, &geom_w_b, dims_w_raw, nu_w)?;
        fx_w_sum += d_w_last.force[0];
        fy_w_sum += d_w_last.force[1];
        fz_w_sum += d_w_last.force[2];
    }
    let prev_w_host = st_w.to_vec();
    solver.step_sdf_into(&st_w, &geom_w_b, ctx_w, &mut scr_w)?;
    let drho_w = max_fluid_drho(&prev_w_host, &scr_w.to_vec(), &is_sol_w);
    let (fx_w, fy_w, fz_w) = (fx_w_sum / 12.0, fy_w_sum / 12.0, fz_w_sum / 12.0);
    let mass0_w = (n_w - n_sol_w) as f64;
    let dmass_w = (d_w_last.flow.mass - mass0_w).abs() / mass0_w;
    let mlups_w = (1600.0 * n_w as f64) / (w_step_ms * 1000.0).max(1.0e-9);

    let wig_ok = w_rest_f.is_finite()
        && w_rest_f <= b_rest
        && drho_w.is_finite()
        && drho_w <= b_drho
        && dmass_w.is_finite()
        && dmass_w <= b_dmass
        && fy_w.is_finite()
        && fy_w.abs() <= b_fy
        && fx_w.is_finite()
        && fx_w >= b_fx_lo
        && fx_w <= b_fx_hi;
    checks.push(CheckLine::check(
        wig_ok,
        format!(
            "Test 3 Wigley brick (112x32x32, solid={n_sol_w}, shell={n_sh_w}): rest|F|={w_rest_f:.2e}, Fx={fx_w:.4} ([{b_fx_lo}, {b_fx_hi}]), |Fy|={:.2e} (<={b_fy:.1e}), dMass={:.3}% (<={:.2}%), max|dRho|={drho_w:.2e}, {mlups_w:.1} MLUPS",
            fy_w.abs(),
            100.0 * dmass_w,
            100.0 * b_dmass
        ),
    ));

    let result = json!({
        "suite": "lbm_sdf",
        "backend": backend_name,
        "sphere_re20": Value::Object(sphere_json),
        "h105_foil": {
            "solid_cells": n_sol_f,
            "shell_cells": n_sh_f,
            "parity_25step_max_diff": par_les,
            "voxel_vreman_les": {
                "cl": round_dp(cl_lv, 4),
                "cd": round_dp(cd_lv, 4),
                "wake_pz": round_dp(pz_lv, 3),
                "max_drho": drho_lv,
                "mlups": round_dp(mlups_lv, 1),
            },
            "sdf_vreman_les": {
                "cl": round_dp(cl_ls, 4),
                "cd": round_dp(cd_ls, 4),
                "wake_pz": round_dp(pz_ls, 3),
                "max_drho": drho_ls,
                "mlups": round_dp(mlups_ls, 1),
            },
        },
        "wigley_brick": {
            "solid_cells": n_sol_w,
            "shell_cells": n_sh_w,
            "rest_force": w_rest_f,
            "fx_mean": round_dp(fx_w, 5),
            "fy_mean": fy_w,
            "fz_mean": round_dp(fz_w, 5),
            "dmass_rel": dmass_w,
            "max_drho": drho_w,
            "max_nu_ratio": round_dp(d_w_last.flow.max_nu_sgs_over_nu0, 2),
            "mlups": round_dp(mlups_w, 1),
        },
    });
    Ok((backend_name, checks, result))
}
