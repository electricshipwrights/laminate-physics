//! Native Rust physics verification suite for SDF Cut-Cell + Shared Spalding Wall-Law solvers
//! (`lam_les`, `lam_interfoam`), replacing `scripts/test_sdf_spalding_physics.py`:
//!
//! 1. LBM SDF exact momentum exchange (`F_diag == -(P^{n+1} - P^n)`) & quiescent zero-force
//!    at laminar `Re = 20` and wall-modeled `Re = 1e5`.
//! 2. `interFoam` SDF exact Newton's 3rd law (wall friction `if2` vs `if6`, full-schedule pressure
//!    lift & drag on a 20 deg inclined ellipse vs `-dP_fluid/dt`, `p = const` zero-force, and
//!    8-level MG-PCG residual + momentum balance).
//! 3. `interFoam` SDF coupled cut-cell VOF conservation (sealed-tank sphere slosh), still-water
//!    surface-piercing cylinder with `z_ref != z_fs`, and `z_ref`-invariant half-sphere Archimedes.
//! 4. `interFoam` SDF thin-plate impermeability (180-case 1D sweep + live 3D 6x6 thin plate),
//!    sub-cell shifted slender hull drag consistency, and 7%-thick NACA 0007 foil z-shift parity.
//! 5. `interFoam` SDF bodies touching tank walls (still-water box & sphere on floor with `z_ref`
//!    invariance, moving-water wall-mounted drag = momentum lost, and sealed tank bulkhead).

use std::f64::consts::PI;

use lam_cfd::interfoam::{
    GRAV, IfSdfSCell, InterfoamSolver, make_sdf_cell, pack_dims as if_pack_dims, pack_if_cfg,
};
use lam_cfd::interfoam_gen as ifg;
use lam_cfd::les::{
    D3Q19Populations, LesSdfGeom, LesSgsModel, LesSolver, make_les_state_cell,
    pack_dims as les_pack_dims, pack_les_ctx,
};
use lam_rt::{Backend, Runtime};

const RHO_A: f64 = 1.2;
const DRHO: f64 = 998.8;
const RHO_W: f64 = RHO_A + DRHO;

#[inline(never)]
fn max_or_nan_f64(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a >= b {
        a
    } else {
        b
    }
}

#[inline(never)]
fn min_or_nan_f64(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a <= b {
        a
    } else {
        b
    }
}

#[inline]
fn idx3(i: usize, j: usize, k: usize, ny: usize, nz: usize) -> usize {
    (i * ny + j) * nz + k
}

#[inline]
fn smoothstep_chi(phi: f64, eps: f64) -> f64 {
    let t = (0.5 - phi / (2.0 * eps).max(1.0e-12)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn wrap_idx(i: usize, j: usize, k: usize, di: isize, dj: isize, dk: isize, dims: [usize; 3]) -> usize {
    let ni = (i as isize + di).rem_euclid(dims[0] as isize) as usize;
    let nj = (j as isize + dj).rem_euclid(dims[1] as isize) as usize;
    let nk = (k as isize + dk).rem_euclid(dims[2] as isize) as usize;
    idx3(ni, nj, nk, dims[1], dims[2])
}

/// Exact 5x5 sub-cell linear-ramp + thin-sheet-seal face openings matching
/// `gen_lam_interfoam.sdf_face_openings`.
fn sdf_face_openings<F: Fn(usize, usize, usize, [f64; 3]) -> f64>(
    phi_at: &F,
    dims: [usize; 3],
    dx: f64,
) -> Vec<[f64; 3]> {
    let [nx, ny, nz] = dims;
    let mut phi = vec![0.0_f64; nx * ny * nz];
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                phi[idx3(i, j, k, ny, nz)] = phi_at(i, j, k, [0.0, 0.0, 0.0]);
            }
        }
    }
    let steps = [-0.4_f64, -0.2, 0.0, 0.2, 0.4];
    let seg_ts = [1.0 / 6.0, 2.0 / 6.0, 0.5, 4.0 / 6.0, 5.0 / 6.0];
    let eps_tie = 1.0e-4 * dx;
    let mut out = vec![[0.0_f64; 3]; nx * ny * nz];

    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                let id = idx3(i, j, k, ny, nz);
                let phi_l = phi[id];
                let mut ops = [0.0_f64; 3];
                for ax in 0..3 {
                    let a1 = (ax + 1) % 3;
                    let a2 = (ax + 2) % 3;
                    let mut area = 0.0_f64;
                    for &u in &steps {
                        for &v in &steps {
                            let mut off = [0.0_f64; 3];
                            off[ax] = 0.5;
                            off[a1] = u;
                            off[a2] = v;
                            area += (0.5 + phi_at(i, j, k, off) * 5.0 / dx).clamp(0.0, 1.0);
                        }
                    }
                    let mut fc_min = f64::INFINITY;
                    for &t in &seg_ts {
                        let mut off = [0.0_f64; 3];
                        off[ax] = t;
                        fc_min = min_or_nan_f64(fc_min, phi_at(i, j, k, off));
                    }
                    let nbr_phi = |delta: isize| -> f64 {
                        let mut d = [0isize; 3];
                        d[ax] = delta;
                        phi[wrap_idx(i, j, k, d[0], d[1], d[2], dims)]
                    };
                    let phi_ll = nbr_phi(-1);
                    let phi_r = nbr_phi(1);
                    let phi_rr = nbr_phi(2);
                    let thin_between = phi_l > 0.0 && phi_r > 0.0 && fc_min <= 0.0;
                    let thin_at_l =
                        phi_l <= 0.0 && phi_ll > 0.0 && phi_r > 0.0 && phi_r <= phi_ll + eps_tie;
                    let thin_at_r =
                        phi_r <= 0.0 && phi_l > 0.0 && phi_rr > 0.0 && phi_l <= phi_rr + eps_tie;
                    ops[ax] = if thin_between || thin_at_l || thin_at_r {
                        0.0
                    } else {
                        area / 25.0
                    };
                }
                out[id] = ops;
            }
        }
    }
    out
}

fn wrap_scell(c: lam_cfd::interfoam::IfSdfCell, dx: f64) -> IfSdfSCell {
    IfSdfSCell {
        _1: c,
        _2: ifg::Vec3 {
            x: dx as f32,
            y: dx as f32,
            z: dx as f32,
        },
    }
}

fn assert_all_if_cells_finite(cells: &[IfSdfSCell], tag: &str) {
    for (idx, sc) in cells.iter().enumerate() {
        let c = &sc._1;
        let vals = [
            c._1._1._1.re,
            c._1._1._1.im,
            c._1._1._2.re,
            c._1._1._2.im,
            c._1._2.re,
            c._1._2.im,
            c._2._1.x,
            c._2._1.y,
            c._2._1.z,
            c._2._2._1.x,
            c._2._2._1.y,
            c._2._2._1.z,
            c._2._2._2.x,
            c._2._2._2.y,
            c._2._2._2.z,
            sc._2.x,
            sc._2.y,
            sc._2.z,
        ];
        assert!(
            vals.iter().all(|v| v.is_finite()),
            "[{tag}] non-finite InterFoam cell at idx={idx}: {vals:?}"
        );
    }
}

fn if_step_les_pre(
    rt: &Runtime,
    if_k: &ifg::InterfoamKernels,
    cells: &[IfSdfSCell],
    dims: [usize; 3],
    cfg: lam_cfd::interfoam::IfCfg,
) -> Vec<IfSdfSCell> {
    let d = if_pack_dims(dims);
    let g0 = rt.buffer_from_slice(cells).expect("upload");
    let g1 = if_k.if2_sdf_stretched_mom_les_predict(&g0, d, cfg).expect("if2_les");
    let g2 = if_k.if3_sdf_stretched_prgh_rhs_init(&g1, d, cfg).expect("if3");
    let g3 = if_k.if4_sdf_stretched_prgh_poisson_pcg(&g2, d, cfg).expect("if4_pcg");
    g3.to_vec()
}

fn if_step_vel_correct(
    rt: &Runtime,
    if_k: &ifg::InterfoamKernels,
    cells: &[IfSdfSCell],
    dims: [usize; 3],
    cfg: lam_cfd::interfoam::IfCfg,
) -> Vec<IfSdfSCell> {
    let d = if_pack_dims(dims);
    let g0 = rt.buffer_from_slice(cells).expect("upload");
    if_k.if5_sdf_stretched_vel_correct(&g0, d, cfg)
        .expect("if5_vel")
        .to_vec()
}

fn if_step_coupled_plic(
    rt: &Runtime,
    if_k: &ifg::InterfoamKernels,
    cells: &[IfSdfSCell],
    dims: [usize; 3],
    cfg: lam_cfd::interfoam::IfCfg,
    steps: usize,
) -> Vec<IfSdfSCell> {
    let d = if_pack_dims(dims);
    let mut g = rt.buffer_from_slice(cells).expect("upload");
    for _ in 0..steps {
        let g1 = if_k.if2_sdf_stretched_mom_les_predict(&g, d, cfg).expect("if2_les");
        let g2 = if_k.if3_sdf_stretched_prgh_rhs_init(&g1, d, cfg).expect("if3");
        let g3 = if_k.if4_sdf_stretched_prgh_poisson_pcg(&g2, d, cfg).expect("if4_pcg");
        g = if_k.if5_sdf_stretched_plic_vof_vel_step(&g3, d, cfg).expect("if5_plic");
    }
    g.to_vec()
}

fn if_step_single_phase(
    rt: &Runtime,
    if_k: &ifg::InterfoamKernels,
    cells: &[IfSdfSCell],
    dims: [usize; 3],
    cfg: lam_cfd::interfoam::IfCfg,
    steps: usize,
) -> Vec<IfSdfSCell> {
    let d = if_pack_dims(dims);
    let mut g = rt.buffer_from_slice(cells).expect("upload");
    for _ in 0..steps {
        let g1 = if_k.if2_sdf_stretched_mom_les_predict(&g, d, cfg).expect("if2_les");
        let g2 = if_k.if3_sdf_stretched_prgh_rhs_init(&g1, d, cfg).expect("if3");
        let g3 = if_k.if4_sdf_stretched_prgh_poisson_pcg(&g2, d, cfg).expect("if4_pcg");
        g = if_k.if5_sdf_stretched_vel_correct(&g3, d, cfg).expect("if5_vel");
    }
    g.to_vec()
}

// ============================================================================
// Test 1: LBM SDF Exact Momentum Exchange (F == -(P^{n+1} - P^n)) & Zero-Force
// ============================================================================

#[test]
fn test_lbm_sdf_momentum_exchange() {
    let rt = Runtime::new(Backend::Cpu).expect("CPU runtime");
    let les = LesSolver::new(&rt).expect("LesSolver");
    let dims = [24usize, 20, 20];
    let [nx, ny, nz] = dims;
    let n = nx * ny * nz;
    let r_sph = 3.85_f64;
    let (cx, cy, cz) = (11.73_f64, 9.61, 9.47);

    let mut phi = vec![0.0_f64; n];
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                phi[idx3(i, j, k, ny, nz)] =
                    ((i as f64 + 0.5 - cx).powi(2)
                        + (j as f64 + 0.5 - cy).powi(2)
                        + (k as f64 + 0.5 - cz).powi(2))
                    .sqrt()
                        - r_sph;
            }
        }
    }

    const D3Q19_DELTAS_18: [[isize; 3]; 18] = [
        [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
        [1, 1, 0], [-1, -1, 0], [1, -1, 0], [-1, 1, 0],
        [1, 0, 1], [-1, 0, -1], [1, 0, -1], [-1, 0, 1],
        [0, 1, 1], [0, -1, -1], [0, 1, -1], [0, -1, 1],
    ];
    let mut geom = Vec::with_capacity(n);
    let mut is_solid = vec![false; n];
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                let id = idx3(i, j, k, ny, nz);
                let pc = phi[id];
                let bc = if pc <= 0.0 {
                    is_solid[id] = true;
                    1i32
                } else {
                    let has_solid = D3Q19_DELTAS_18
                        .iter()
                        .any(|d| phi[wrap_idx(i, j, k, d[0], d[1], d[2], dims)] <= 0.0);
                    if has_solid { 3 } else { 0 }
                };
                geom.push(LesSdfGeom { _1: bc, _2: pc as f32 });
            }
        }
    }
    let bgeom = rt.buffer_from_slice(&geom).expect("upload geom");
    let d_les = les_pack_dims(dims);

    let pack_state = |ux: f64, uy: f64, uz: f64| -> Vec<lam_cfd::les::LesStateCell> {
        (0..n)
            .map(|id| {
                let v = if is_solid[id] { [0.0; 3] } else { [ux, uy, uz] };
                let pop = D3Q19Populations::equilibrium(1.0, v);
                make_les_state_cell(&pop, [v[0] as f32, v[1] as f32, v[2] as f32], 0.0)
            })
            .collect()
    };

    let lbm_mom = |st: &[lam_cfd::les::LesStateCell]| -> [f64; 3] {
        let mut p = [0.0_f64; 3];
        for (id, c) in st.iter().enumerate() {
            if is_solid[id] {
                continue;
            }
            let f = D3Q19Populations::from_raw(c._1).f;
            p[0] += f[1] - f[2] + f[7] - f[8] + f[9] - f[10] + f[11] - f[12] + f[13] - f[14];
            p[1] += f[3] - f[4] + f[7] - f[8] - f[9] + f[10] + f[15] - f[16] + f[17] - f[18];
            p[2] += f[5] - f[6] + f[11] - f[12] - f[13] + f[14] + f[15] - f[16] - f[17] + f[18];
        }
        p
    };

    // Quiescent rest zero-force
    let st_rest = rt.buffer_from_slice(&pack_state(0.0, 0.0, 0.0)).expect("upload rest");
    let dr = les.read_sdf_diag(&st_rest, &bgeom, d_les, 1.0e-3).expect("diag rest");
    let rest_mag = (dr.force[0].powi(2) + dr.force[1].powi(2) + dr.force[2].powi(2)).sqrt();
    assert!(rest_mag.is_finite() && rest_mag < 1.0e-5, "LES rest |F|={rest_mag}");

    // Exact 1-step momentum exchange at Re=20 and Re=1e5
    let u_flow = 0.05_f64;
    for re_val in [20.0_f64, 1.0e5] {
        let nu0 = u_flow * (2.0 * r_sph) / re_val;
        let ctx = pack_les_ctx(dims, nu0, 0.98, LesSgsModel::Vreman, [u_flow, 0.0, 0.0], 0.0);
        let mut cur = rt
            .buffer_from_slice(&pack_state(u_flow, 0.012, -0.008))
            .expect("upload flow");
        let mut nxt = rt.alloc_zeroed::<lam_cfd::les::LesStateCell>(n).expect("alloc nxt");
        for _ in 0..12 {
            les.step_sdf_into(&cur, &bgeom, ctx, &mut nxt).expect("step");
            std::mem::swap(&mut cur, &mut nxt);
        }
        let diag_n = les.read_sdf_diag(&cur, &bgeom, d_les, nu0).expect("diag n");
        let p_n = lbm_mom(&cur.to_vec());

        les.step_sdf_into(&cur, &bgeom, ctx, &mut nxt).expect("step +1");
        let p_np1 = lbm_mom(&nxt.to_vec());

        let f_exact = [-(p_np1[0] - p_n[0]), -(p_np1[1] - p_n[1]), -(p_np1[2] - p_n[2])];
        let f_rep = diag_n.force;
        let f_ex_norm = (f_exact[0].powi(2) + f_exact[1].powi(2) + f_exact[2].powi(2)).sqrt();
        let diff_norm = ((f_rep[0] - f_exact[0]).powi(2)
            + (f_rep[1] - f_exact[1]).powi(2)
            + (f_rep[2] - f_exact[2]).powi(2))
        .sqrt();
        let rel_err = diff_norm / f_ex_norm.max(1.0e-8);
        assert!(f_ex_norm.is_finite() && f_ex_norm > 1.0e-4, "LES Re={re_val}: zero drag");
        assert!(
            rel_err.is_finite() && rel_err < 1.0e-3,
            "LES Re={re_val}: F_diag != -dP (rel_err={rel_err:.3e})"
        );
    }
}

// ============================================================================
// Test 3: interFoam SDF Exact Newton's 3rd Law (Wall Friction + Pressure + MG-PCG)
// ============================================================================

#[test]
fn test_interfoam_sdf_newtons_third_law() {
    let rt = Runtime::new(Backend::Cpu).expect("CPU runtime");
    let solver = InterfoamSolver::new(&rt).expect("InterfoamSolver");
    let if_k = ifg::InterfoamKernels::new(&rt).expect("InterfoamKernels");

    // 3a. Wall-friction Newton's 3rd law (if2 LES predictor vs if6)
    let dims = [16usize, 16, 16];
    let [nx, ny, nz] = dims;
    let (dx, dt) = (0.04_f64, 0.002_f64);
    let eps = 0.65 * dx;
    let dv = dx.powi(3);
    let cfg = pack_if_cfg(dt, dx, 0.0, 1.0, 0.78, 0.58);
    let (cx, cy, cz, r_m) = (8.13 * dx, 7.87 * dx, 8.21 * dx, 3.6 * dx);

    let phi_at = |i: usize, j: usize, k: usize, off: [f64; 3]| -> f64 {
        let x = (i as f64 + 0.5 + off[0]) * dx;
        let y = (j as f64 + 0.5 + off[1]) * dx;
        let z = (k as f64 + 0.5 + off[2]) * dx;
        ((x - cx).powi(2) + (y - cy).powi(2) + (z - cz).powi(2)).sqrt() - r_m
    };
    let openings = sdf_face_openings(&phi_at, dims, dx);
    let mut cells = Vec::with_capacity(nx * ny * nz);
    let mut fl_act = vec![0.0_f64; nx * ny * nz];
    let mut p0_x = 0.0_f64;
    let mut p0_z = 0.0_f64;
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                let id = idx3(i, j, k, ny, nz);
                let phi = phi_at(i, j, k, [0.0; 3]);
                let chi = smoothstep_chi(phi, eps);
                let act = if phi > 0.0 { 1.0 } else { 0.0 };
                fl_act[id] = act;
                let u = [1.8 * act, 0.35 * act, -0.55 * act];
                let sc = wrap_scell(
                    make_sdf_cell(1.0, 1.0e-4 * act, 0.0, 0.0, phi, chi, u, 0.0, openings[id]),
                    dx,
                );
                p0_x += act * RHO_W * (sc._1._2._1.x as f64) * dv;
                p0_z += act * RHO_W * (sc._1._2._1.z as f64) * dv;
                cells.push(sc);
            }
        }
    }

    let bg0 = rt.buffer_from_slice(&cells).expect("upload");
    let d0 = solver.read_stretched_forces(&bg0, if_pack_dims(dims), cfg).expect("if6");
    assert!((d0.px_kg_mps - p0_x).abs() < 1.0e-4 && (d0.pz_kg_mps - p0_z).abs() < 1.0e-4);

    let st1 = if_k
        .if2_sdf_stretched_mom_les_predict(&bg0, if_pack_dims(dims), cfg)
        .expect("if2_les")
        .to_vec();
    assert_all_if_cells_finite(&st1, "3a_if2");
    let mut p1_x = 0.0_f64;
    let mut p1_z = 0.0_f64;
    for (id, c) in st1.iter().enumerate() {
        p1_x += fl_act[id] * RHO_W * (c._1._2._1.x as f64) * dv;
        p1_z += fl_act[id] * RHO_W * (c._1._2._1.z as f64) * dv;
    }
    let fx_mom = -(p1_x - p0_x) / dt;
    let fz_mom = -(p1_z - p0_z) / dt;
    let err_x = (d0.fx_n - fx_mom).abs() / fx_mom.abs().max(1.0e-6);
    let err_z = (d0.fz_n - fz_mom).abs() / fz_mom.abs().max(1.0e-6);
    assert!(fx_mom.abs() > 1.0e-2 && fz_mom.abs() > 1.0e-2);
    assert!(
        err_x.is_finite() && err_x < 5.0e-4 && err_z.is_finite() && err_z < 5.0e-4,
        "3a Newton's 3rd law mismatch: if6=({}, {}), mom=({fx_mom}, {fz_mom}), err=({err_x:.3e}, {err_z:.3e})",
        d0.fx_n,
        d0.fz_n
    );

    // 3b. Full-schedule pressure lift & drag past a 20 deg inclined ellipse (gz = 0)
    let edims = [36usize, 4, 24];
    let [enx, eny, enz] = edims;
    let en = enx * eny * enz;
    let (edx, edt) = (0.04_f64, 0.0025_f64);
    let eeps = 0.65 * edx;
    let edv = edx.powi(3);
    let earea = edx * edx;
    let ecfg = pack_if_cfg(edt, edx, 0.0, 1.0, 0.78, 0.58);
    let (ecx, ecz) = (0.45 * enx as f64 * edx, 0.5 * enz as f64 * edx);
    let (a_semi, b_semi) = (0.20_f64, 0.055_f64);
    let (sa, ca) = 20.0_f64.to_radians().sin_cos();

    let ephi_at = |i: usize, _j: usize, k: usize, off: [f64; 3]| -> f64 {
        let ex_o = (i as f64 + 0.5 + off[0]) * edx;
        let ez_o = (k as f64 + 0.5 + off[2]) * edx;
        let xr = (ex_o - ecx) * ca - (ez_o - ecz) * sa;
        let zr = (ex_o - ecx) * sa + (ez_o - ecz) * ca;
        let k0 = ((xr / a_semi).powi(2) + (zr / b_semi).powi(2) + 1.0e-12).sqrt();
        let k1 = ((xr / (a_semi * a_semi)).powi(2) + (zr / (b_semi * b_semi)).powi(2) + 1.0e-12).sqrt();
        k0 * (k0 - 1.0) / k1
    };
    let eopen = sdf_face_openings(&ephi_at, edims, edx);
    let mut efl_act = vec![0.0_f64; en];
    let mut ecur = Vec::with_capacity(en);
    for i in 0..enx {
        for j in 0..eny {
            for k in 0..enz {
                let id = idx3(i, j, k, eny, enz);
                let phi = ephi_at(i, j, k, [0.0; 3]);
                let chi = smoothstep_chi(phi, eeps);
                let act = if phi > 0.0 { 1.0 } else { 0.0 };
                efl_act[id] = act;
                ecur.push(wrap_scell(
                    make_sdf_cell(1.0, 1.0e-4 * act, 0.0, 0.0, phi, chi, [1.5 * act, 0.0, 0.0], 0.0, eopen[id]),
                    edx,
                ));
            }
        }
    }

    let mut fx_reps = Vec::new();
    let mut fx_apps = Vec::new();
    let mut fz_reps = Vec::new();
    let mut fz_apps = Vec::new();
    let mut fx_bins = Vec::new();
    let mut fz_bins = Vec::new();
    let mut last_pres = Vec::new();

    for step in 0..25 {
        let st_star = if_step_les_pre(&rt, &if_k, &ecur, edims, ecfg);
        let mut st_pres = st_star.clone();
        for c in &mut st_pres {
            c._1._2._1 = ifg::Vec3::default();
        }
        let bpres = rt.buffer_from_slice(&st_pres).expect("upload pres");
        let d_p = solver.read_stretched_forces(&bpres, if_pack_dims(edims), ecfg).expect("if6 p");
        let st_new = if_step_vel_correct(&rt, &if_k, &st_star, edims, ecfg);

        let mut dpx = 0.0_f64;
        let mut dpz = 0.0_f64;
        for id in 0..en {
            dpx -= efl_act[id] * RHO_W * ((st_new[id]._1._2._1.x as f64) - (st_star[id]._1._2._1.x as f64)) * edv / edt;
            dpz -= efl_act[id] * RHO_W * ((st_new[id]._1._2._1.z as f64) - (st_star[id]._1._2._1.z as f64)) * edv / edt;
        }

        let mut ox_b = vec![0.0_f64; en];
        let mut oz_b = vec![0.0_f64; en];
        for i in 0..enx {
            for j in 0..eny {
                for k in 0..enz {
                    let id = idx3(i, j, k, eny, enz);
                    let id_xp = wrap_idx(i, j, k, 1, 0, 0, edims);
                    let id_zp = wrap_idx(i, j, k, 0, 0, 1, edims);
                    if efl_act[id] > 0.5 && efl_act[id_xp] > 0.5 && st_star[id]._1._2._2._2.x > 0.0 {
                        ox_b[id] = 1.0;
                    }
                    if efl_act[id] > 0.5 && efl_act[id_zp] > 0.5 && st_star[id]._1._2._2._2.z > 0.0 {
                        oz_b[id] = 1.0;
                    }
                }
            }
        }
        let mut fx_b = 0.0_f64;
        let mut fz_b = 0.0_f64;
        for i in 0..enx {
            for j in 0..eny {
                for k in 0..enz {
                    let id = idx3(i, j, k, eny, enz);
                    let id_xm = wrap_idx(i, j, k, -1, 0, 0, edims);
                    let id_zm = wrap_idx(i, j, k, 0, 0, -1, edims);
                    let p_s = st_star[id]._1._2._2._1.x as f64;
                    fx_b += earea * (ox_b[id_xm] - ox_b[id]) * p_s;
                    fz_b += earea * (oz_b[id_zm] - oz_b[id]) * p_s;
                }
            }
        }
        if step >= 5 {
            fx_reps.push(d_p.fx_n);
            fx_apps.push(dpx);
            fz_reps.push(d_p.fz_n);
            fz_apps.push(dpz);
            fx_bins.push(fx_b);
            fz_bins.push(fz_b);
        }
        last_pres = st_pres;
        ecur = st_new;
    }

    let mean = |v: &[f64]| v.iter().sum::<f64>() / (v.len() as f64);
    let (fx_r, fx_a, fx_bm) = (mean(&fx_reps), mean(&fx_apps), mean(&fx_bins));
    let (fz_r, fz_a, fz_bm) = (mean(&fz_reps), mean(&fz_apps), mean(&fz_bins));
    let ex_bin = (fx_bm - fx_a).abs() / fx_a.abs().max(1.0e-6);
    let ez_bin = (fz_bm - fz_a).abs() / fz_a.abs().max(1.0e-6);

    // p = const zero-force check
    for (id, c) in last_pres.iter_mut().enumerate() {
        c._1._2._2._1.x = if efl_act[id] > 0.5 { 1000.0 } else { 0.0 };
    }
    let bconst = rt.buffer_from_slice(&last_pres).expect("upload const");
    let d_const = solver.read_stretched_forces(&bconst, if_pack_dims(edims), ecfg).expect("if6 const");
    assert!(fz_a.abs() > 1.0 && fx_a.abs() > 1.0);
    assert!(ez_bin.is_finite() && ez_bin < 1.0e-4 && ex_bin.is_finite() && ex_bin < 1.0e-4);
    assert!(d_const.fx_n.hypot(d_const.fz_n) < 1.0e-3);
    assert!(0.5 * fz_a < fz_r && fz_r < 1.3 * fz_a && 0.5 * fx_a < fx_r && fx_r < 1.3 * fx_a);

    // 3c. MG-PCG pressure projection residual & Newton's 3rd law
    let st_pcg = if_step_les_pre(&rt, &if_k, &ecur, edims, ecfg);
    assert_all_if_cells_finite(&st_pcg, "3c_pcg");
    let mut ox_e = vec![0.0_f64; en];
    let mut oy_e = vec![0.0_f64; en];
    let mut oz_e = vec![0.0_f64; en];
    for i in 0..enx {
        for j in 0..eny {
            for k in 0..enz {
                let id = idx3(i, j, k, eny, enz);
                if efl_act[id] > 0.5 && efl_act[wrap_idx(i, j, k, 1, 0, 0, edims)] > 0.5 && st_pcg[id]._1._2._2._2.x > 0.0 {
                    ox_e[id] = 1.0;
                }
                if efl_act[id] > 0.5 && efl_act[wrap_idx(i, j, k, 0, 1, 0, edims)] > 0.5 && st_pcg[id]._1._2._2._2.y > 0.0 {
                    oy_e[id] = 1.0;
                }
                if efl_act[id] > 0.5 && efl_act[wrap_idx(i, j, k, 0, 0, 1, edims)] > 0.5 && st_pcg[id]._1._2._2._2.z > 0.0 {
                    oz_e[id] = 1.0;
                }
            }
        }
    }
    let mut rhs_sum = 0.0_f64;
    let mut act_cnt = 0usize;
    let mut act_m = vec![false; en];
    for i in 0..enx {
        for j in 0..eny {
            for k in 0..enz {
                let id = idx3(i, j, k, eny, enz);
                let diag_s = ox_e[id] + ox_e[wrap_idx(i, j, k, -1, 0, 0, edims)]
                    + oy_e[id] + oy_e[wrap_idx(i, j, k, 0, -1, 0, edims)]
                    + oz_e[id] + oz_e[wrap_idx(i, j, k, 0, 0, -1, edims)];
                if efl_act[id] > 0.5 && diag_s > 1.0e-12 {
                    act_m[id] = true;
                    rhs_sum += st_pcg[id]._1._2._2._1.z as f64;
                    act_cnt += 1;
                }
            }
        }
    }
    let rhs_mean = rhs_sum / (act_cnt.max(1) as f64);
    let mut res2 = 0.0_f64;
    let mut rhs2 = 0.0_f64;
    for i in 0..enx {
        for j in 0..eny {
            for k in 0..enz {
                let id = idx3(i, j, k, eny, enz);
                if !act_m[id] {
                    continue;
                }
                let p = st_pcg[id]._1._2._2._1.x as f64;
                let pxp = st_pcg[wrap_idx(i, j, k, 1, 0, 0, edims)]._1._2._2._1.x as f64;
                let pxm = st_pcg[wrap_idx(i, j, k, -1, 0, 0, edims)]._1._2._2._1.x as f64;
                let pyp = st_pcg[wrap_idx(i, j, k, 0, 1, 0, edims)]._1._2._2._1.x as f64;
                let pym = st_pcg[wrap_idx(i, j, k, 0, -1, 0, edims)]._1._2._2._1.x as f64;
                let pzp = st_pcg[wrap_idx(i, j, k, 0, 0, 1, edims)]._1._2._2._1.x as f64;
                let pzm = st_pcg[wrap_idx(i, j, k, 0, 0, -1, edims)]._1._2._2._1.x as f64;
                let ap = (ox_e[id] * (p - pxp) + ox_e[wrap_idx(i, j, k, -1, 0, 0, edims)] * (p - pxm)
                    + oy_e[id] * (p - pyp) + oy_e[wrap_idx(i, j, k, 0, -1, 0, edims)] * (p - pym)
                    + oz_e[id] * (p - pzp) + oz_e[wrap_idx(i, j, k, 0, 0, -1, edims)] * (p - pzm))
                    / RHO_W;
                let r = st_pcg[id]._1._2._2._1.z as f64;
                let e = ap + (r - rhs_mean);
                res2 += e * e;
                rhs2 += r * r;
            }
        }
    }
    let rel_res = res2.sqrt() / rhs2.sqrt().max(1.0e-12);
    assert!(rel_res.is_finite() && rel_res < 5.0e-5, "MG-PCG rel_res={rel_res:.3e}");

    let mut st_pcg_p = st_pcg.clone();
    for c in &mut st_pcg_p {
        c._1._2._1 = ifg::Vec3::default();
    }
    let b_pcg_p = rt.buffer_from_slice(&st_pcg_p).expect("upload pcg p");
    let d_pcg = solver
        .read_stretched_forces(&b_pcg_p, if_pack_dims(edims), ecfg)
        .expect("if6 pcg");
    let st_pcg_new = if_step_vel_correct(&rt, &if_k, &st_pcg, edims, ecfg);
    assert_all_if_cells_finite(&st_pcg_new, "3c_pcg_new");
    let mut dpx_pcg = 0.0_f64;
    let mut dpz_pcg = 0.0_f64;
    for id in 0..en {
        dpx_pcg -= efl_act[id]
            * RHO_W
            * ((st_pcg_new[id]._1._2._1.x as f64) - (st_pcg[id]._1._2._1.x as f64))
            * edv
            / edt;
        dpz_pcg -= efl_act[id]
            * RHO_W
            * ((st_pcg_new[id]._1._2._1.z as f64) - (st_pcg[id]._1._2._1.z as f64))
            * edv
            / edt;
    }
    let mut fx_pcg_b = 0.0_f64;
    let mut fz_pcg_b = 0.0_f64;
    for i in 0..enx {
        for j in 0..eny {
            for k in 0..enz {
                let id = idx3(i, j, k, eny, enz);
                let id_xm = wrap_idx(i, j, k, -1, 0, 0, edims);
                let id_zm = wrap_idx(i, j, k, 0, 0, -1, edims);
                let p_s = st_pcg[id]._1._2._2._1.x as f64;
                fx_pcg_b += earea * (ox_e[id_xm] - ox_e[id]) * p_s;
                fz_pcg_b += earea * (oz_e[id_zm] - oz_e[id]) * p_s;
            }
        }
    }
    let ex_pcg = (fx_pcg_b - dpx_pcg).abs() / dpx_pcg.abs().max(1.0e-6);
    let ez_pcg = (fz_pcg_b - dpz_pcg).abs() / dpz_pcg.abs().max(1.0e-6);
    assert!(
        ez_pcg.is_finite() && ez_pcg < 1.0e-4 && ex_pcg.is_finite() && ex_pcg < 1.0e-4,
        "MG-PCG Newton's 3rd law mismatch: ez={ez_pcg:.3e}, ex={ex_pcg:.3e}"
    );
    assert!(
        d_pcg.fz_n.is_finite()
            && d_pcg.fx_n.is_finite()
            && 0.5 * dpz_pcg < d_pcg.fz_n
            && d_pcg.fz_n < 1.3 * dpz_pcg
            && 0.5 * dpx_pcg < d_pcg.fx_n
            && d_pcg.fx_n < 1.3 * dpx_pcg,
        "MG-PCG if6 force out of range: fx={} vs {dpx_pcg}, fz={} vs {dpz_pcg}",
        d_pcg.fx_n,
        d_pcg.fz_n
    );
}

// ============================================================================
// Test 4: interFoam SDF Cut-Cell Mass Conservation & Still-Water z_ref Balance
// ============================================================================

#[test]
fn test_interfoam_sdf_coupled_conservation_and_stillwater() {
    let rt = Runtime::new(Backend::Cpu).expect("CPU runtime");
    let solver = InterfoamSolver::new(&rt).expect("InterfoamSolver");
    let if_k = ifg::InterfoamKernels::new(&rt).expect("InterfoamKernels");

    let dims = [16usize, 16, 16];
    let [nx, ny, nz] = dims;
    let (dx, dt) = (0.04_f64, 0.002_f64);
    let eps = 0.65 * dx;
    let cfg = pack_if_cfg(dt, dx, 0.0, 1.0, 0.78, 0.58);
    let d_if = if_pack_dims(dims);

    // 4a. Sealed tank slosh around half-submerged sphere
    let z_ref_a = 8.0 * dx;
    let (cx, cy, cz, r_sph) = (8.11 * dx, 7.89 * dx, 7.6 * dx, 3.1 * dx);
    let phi_a_at = |i: usize, j: usize, k: usize, off: [f64; 3]| -> f64 {
        let x = (i as f64 + 0.5 + off[0]) * dx;
        let y = (j as f64 + 0.5 + off[1]) * dx;
        let z = (k as f64 + 0.5 + off[2]) * dx;
        ((x - cx).powi(2) + (y - cy).powi(2) + (z - cz).powi(2)).sqrt() - r_sph
    };
    let open_a = sdf_face_openings(&phi_a_at, dims, dx);
    let mut st_a = Vec::with_capacity(nx * ny * nz);
    for i in 0..nx {
        let x = (i as f64 + 0.5) * dx;
        for j in 0..ny {
            for k in 0..nz {
                let z = (k as f64 + 0.5) * dx;
                let id = idx3(i, j, k, ny, nz);
                let wall = i == 0 || i + 1 == nx || j == 0 || j + 1 == ny || k == 0 || k + 1 == nz;
                let bc = if wall { -1.0 } else { 0.0 };
                let fl = if wall { 0.0 } else { 1.0 };
                let phi = phi_a_at(i, j, k, [0.0; 3]);
                let chi = smoothstep_chi(phi, eps) * fl;
                let act = if !wall && phi > 0.0 { 1.0 } else { 0.0 };
                let z_surf = z_ref_a + 1.5 * dx * (PI * (x - 0.5 * nx as f64 * dx) / ((nx - 2) as f64 * dx)).sin();
                let alpha = if z < z_surf { fl } else { 0.0 };
                st_a.push(wrap_scell(
                    make_sdf_cell(alpha, 1.0e-4 * act, GRAV * (z - z_ref_a), bc, phi, chi, [0.0; 3], 0.0, open_a[id]),
                    dx,
                ));
            }
        }
    }
    let ba0 = rt.buffer_from_slice(&st_a).expect("upload 4a");
    let d_a0 = solver.read_stretched_forces(&ba0, d_if, cfg).expect("if6 4a0");
    let st_a1 = if_step_coupled_plic(&rt, &if_k, &st_a, dims, cfg, 60);
    assert_all_if_cells_finite(&st_a1, "4a_slosh");
    let ba1 = rt.buffer_from_slice(&st_a1).expect("upload 4a1");
    let d_a1 = solver.read_stretched_forces(&ba1, d_if, cfg).expect("if6 4a1");
    let rel_vol_a = (d_a1.water_vol_m3 - d_a0.water_vol_m3).abs() / d_a0.water_vol_m3;
    assert!(rel_vol_a.is_finite() && rel_vol_a < 1.0e-3, "4a dV/V0={rel_vol_a:.3e}");
    for c in &st_a1 {
        let a = c._1._1._1._1.re as f64;
        assert!((-1.0e-6..=1.0 + 1.0e-6).contains(&a), "4a alpha out of bounds: {a}");
    }

    // 4b. Still-water surface-piercing cylinder with z_ref != z_fs
    let (z_fs, z_ref_b, r_cyl) = (8.0 * dx, 2.5 * dx, 2.6 * dx);
    let phi_b_at = |i: usize, j: usize, _k: usize, off: [f64; 3]| -> f64 {
        let x = (i as f64 + 0.5 + off[0]) * dx;
        let y = (j as f64 + 0.5 + off[1]) * dx;
        ((x - 8.13 * dx).powi(2) + (y - 7.87 * dx).powi(2)).sqrt() - r_cyl
    };
    let open_b = sdf_face_openings(&phi_b_at, dims, dx);
    let mut st_b = Vec::with_capacity(nx * ny * nz);
    let mut act_b = vec![false; nx * ny * nz];
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                let z = (k as f64 + 0.5) * dx;
                let id = idx3(i, j, k, ny, nz);
                let is_side_or_bot = i == 0 || i + 1 == nx || j == 0 || j + 1 == ny || k == 0;
                let bc = if is_side_or_bot {
                    -1.0
                } else if k + 1 == nz {
                    -2.0
                } else {
                    0.0
                };
                let fl = if bc > -0.5 { 1.0 } else { 0.0 };
                let phi = phi_b_at(i, j, k, [0.0; 3]);
                let chi = smoothstep_chi(phi, eps) * fl;
                let act = bc > -0.5 && phi > 0.0;
                act_b[id] = act;
                let alpha = if z < z_fs { fl } else { 0.0 };
                let prgh_eq = if act { DRHO * GRAV * (z_fs - z_ref_b) * alpha } else { 0.0 };
                st_b.push(wrap_scell(
                    make_sdf_cell(alpha, if act { 1.0e-4 } else { 0.0 }, GRAV * (z - z_ref_b), bc, phi, chi, [0.0; 3], prgh_eq, open_b[id]),
                    dx,
                ));
            }
        }
    }
    let bb0 = rt.buffer_from_slice(&st_b).expect("upload 4b");
    let d_b0 = solver.read_stretched_forces(&bb0, d_if, cfg).expect("if6 4b0");
    let st_b1 = if_step_coupled_plic(&rt, &if_k, &st_b, dims, cfg, 60);
    assert_all_if_cells_finite(&st_b1, "4b_cyl");
    let bb1 = rt.buffer_from_slice(&st_b1).expect("upload 4b1");
    let d_b1 = solver.read_stretched_forces(&bb1, d_if, cfg).expect("if6 4b1");
    let mut max_u_b = 0.0_f64;
    for (id, c) in st_b1.iter().enumerate() {
        if act_b[id] {
            let v = c._1._2._1;
            let spd = ((v.x as f64).powi(2) + (v.y as f64).powi(2) + (v.z as f64).powi(2)).sqrt();
            max_u_b = max_or_nan_f64(max_u_b, spd);
        }
    }
    let rel_vol_b = (d_b1.water_vol_m3 - d_b0.water_vol_m3).abs() / d_b0.water_vol_m3;
    assert!(max_u_b.is_finite() && max_u_b < 1.0e-2, "4b max_u={max_u_b:.3e}");
    assert!(rel_vol_b.is_finite() && rel_vol_b < 1.0e-3, "4b dV/V0={rel_vol_b:.3e}");
    assert!(d_b1.fx_n.is_finite() && d_b1.fx_n.abs() < 0.05, "4b Fx={}", d_b1.fx_n);

    // 4c. Half-submerged sphere z_ref invariance (-2, 0, +2 dx)
    let z_fs_c = 8.0 * dx;
    let r_hs = 3.6 * dx;
    let exact_hs_fz = 1000.0 * GRAV * 0.5 * (4.0 / 3.0) * PI * r_hs.powi(3);
    let phi_c_at = |i: usize, j: usize, k: usize, off: [f64; 3]| -> f64 {
        let x = (i as f64 + 0.5 + off[0]) * dx;
        let y = (j as f64 + 0.5 + off[1]) * dx;
        let z = (k as f64 + 0.5 + off[2]) * dx;
        ((x - 8.13 * dx).powi(2) + (y - 7.87 * dx).powi(2) + (z - z_fs_c).powi(2)).sqrt() - r_hs
    };
    let open_c = sdf_face_openings(&phi_c_at, dims, dx);
    let mut fz_offs = [0.0_f64; 3];
    for (oi, off_cells) in [-2i32, 0, 2].into_iter().enumerate() {
        let z_ref_c = z_fs_c - (off_cells as f64) * dx;
        let mut st_c = Vec::with_capacity(nx * ny * nz);
        let mut act_c = vec![false; nx * ny * nz];
        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    let z = (k as f64 + 0.5) * dx;
                    let id = idx3(i, j, k, ny, nz);
                    let is_side_or_bot = i == 0 || i + 1 == nx || j == 0 || j + 1 == ny || k == 0;
                    let bc = if is_side_or_bot {
                        -1.0
                    } else if k + 1 == nz {
                        -2.0
                    } else {
                        0.0
                    };
                    let fl = if bc > -0.5 { 1.0 } else { 0.0 };
                    let phi = phi_c_at(i, j, k, [0.0; 3]);
                    let chi = smoothstep_chi(phi, eps) * fl;
                    let act = bc > -0.5 && phi > 0.0;
                    act_c[id] = act;
                    let alpha = if z < z_fs_c { fl } else { 0.0 };
                    st_c.push(wrap_scell(
                        make_sdf_cell(alpha, if act { 1.0e-4 } else { 0.0 }, GRAV * (z - z_ref_c), bc, phi, chi, [0.0; 3], 0.0, open_c[id]),
                        dx,
                    ));
                }
            }
        }
        let st_c1 = if_step_coupled_plic(&rt, &if_k, &st_c, dims, cfg, 40);
        assert_all_if_cells_finite(&st_c1, "4c_hs");
        let bc1 = rt.buffer_from_slice(&st_c1).expect("upload 4c");
        let d_c1 = solver.read_stretched_forces(&bc1, d_if, cfg).expect("if6 4c");
        let mut max_uc = 0.0_f64;
        for (id, c) in st_c1.iter().enumerate() {
            if act_c[id] {
                let v = c._1._2._1;
                max_uc = max_or_nan_f64(
                    max_uc,
                    ((v.x as f64).powi(2) + (v.y as f64).powi(2) + (v.z as f64).powi(2)).sqrt(),
                );
            }
        }
        assert!((d_c1.fz_n - exact_hs_fz).abs() / exact_hs_fz < 0.05);
        assert!(d_c1.fx_n.abs() < 0.05 && max_uc < 0.02);
        fz_offs[oi] = d_c1.fz_n;
    }
    assert!((fz_offs[2] - fz_offs[0]).abs() / exact_hs_fz < 0.01);
}

// ============================================================================
// Test 6: Thin-Plate Impermeability, Shifted Slender Hull & Thin NACA 0007 Foil
// ============================================================================

#[test]
fn test_interfoam_sdf_thin_plate_and_shift() {
    let rt = Runtime::new(Backend::Cpu).expect("CPU runtime");
    let solver = InterfoamSolver::new(&rt).expect("InterfoamSolver");
    let if_k = ifg::InterfoamKernels::new(&rt).expect("InterfoamKernels");

    // 6a. Exhaustive 180-case 1D f32 thin-slab sweep
    let dx_1d = 0.05_f64;
    let dims_1d = [30usize, 3, 3];
    for thick_dx in [0.2_f64, 0.4, 0.6, 0.8, 0.9, 1.0, 1.5, 2.0, 3.0] {
        for s_idx in 0..20 {
            let xc = (15.0 + (s_idx as f64) / 20.0) * dx_1d;
            let phi_at = |i: usize, _j: usize, _k: usize, off: [f64; 3]| -> f64 {
                let x = (i as f64 + 0.5 + off[0]) * dx_1d;
                (((x - xc).abs() - 0.5 * thick_dx * dx_1d) as f32) as f64
            };
            let ops = sdf_face_openings(&phi_at, dims_1d, dx_1d);
            let mut min_op = f64::INFINITY;
            for i in 1..(dims_1d[0] - 2) {
                let a0 = if phi_at(i, 1, 1, [0.0; 3]) > 0.0 { 1.0 } else { 0.0 };
                let a1 = if phi_at(i + 1, 1, 1, [0.0; 3]) > 0.0 { 1.0 } else { 0.0 };
                let v = a0 * a1 * ops[idx3(i, 1, 1, 3, 3)][0];
                min_op = min_or_nan_f64(min_op, v);
            }
            assert!(
                min_op.is_finite() && min_op < 1.0e-6,
                "6a 1D slab leaked at t={thick_dx}dx s={s_idx}: {min_op}"
            );
        }
    }

    // 6b. Live 3D flow past 6x6 thin plate at cell/quarter/face shifts
    let dims_p = [24usize, 12, 12];
    let [nx, ny, nz] = dims_p;
    let (dx, dt, u_inf) = (0.05_f64, 0.008_f64, 1.0_f64);
    let cfg = pack_if_cfg(dt, dx, u_inf, 0.65, 0.78, 0.58);
    let (yc, zc, half_h) = (0.5 * ny as f64 * dx, 0.5 * nz as f64 * dx, 3.0 * dx);
    let q_plate = 0.5 * RHO_W * u_inf * u_inf * (6.0 * dx).powi(2);

    let mut cds = Vec::new();
    for &(thick_dx, tag, xc) in &[
        (0.6_f64, "cell", 10.5 * dx),
        (0.6, "qtr", 10.25 * dx),
        (0.6, "face", 10.0 * dx),
        (0.8, "cell", 10.5 * dx),
        (0.8, "face", 10.0 * dx),
        (1.0, "face", 10.0 * dx),
        (2.5, "cell", 10.5 * dx),
    ] {
        let hx = 0.5 * thick_dx * dx;
        let phi_at = |i: usize, j: usize, k: usize, off: [f64; 3]| -> f64 {
            let dx_b = ((i as f64 + 0.5 + off[0]) * dx - xc).abs() - hx;
            let dy_b = ((j as f64 + 0.5 + off[1]) * dx - yc).abs() - half_h;
            let dz_b = ((k as f64 + 0.5 + off[2]) * dx - zc).abs() - half_h;
            (dx_b.max(0.0).powi(2) + dy_b.max(0.0).powi(2) + dz_b.max(0.0).powi(2)).sqrt()
                + dx_b.max(dy_b).max(dz_b).min(0.0)
        };
        let ops = sdf_face_openings(&phi_at, dims_p, dx);
        let mut st = Vec::with_capacity(nx * ny * nz);
        for i in 0..nx {
            let sp = if i < 4 {
                ((4 - i) as f64 / 4.0).powi(2) * 0.65
            } else if i >= nx - 5 {
                ((i - (nx - 5) + 1) as f64 / 5.0).powi(2) * 0.65
            } else {
                0.0
            };
            for j in 0..ny {
                for k in 0..nz {
                    let id = idx3(i, j, k, ny, nz);
                    let wall = j == 0 || j + 1 == ny || k == 0 || k + 1 == nz;
                    let bc = if wall { -1.0 } else { sp };
                    let fl = !wall;
                    let phi = phi_at(i, j, k, [0.0; 3]);
                    let chi = if fl { smoothstep_chi(phi, 0.65 * dx) } else { 0.0 };
                    let act = fl && phi > 0.0;
                    let z = (k as f64 + 0.5) * dx;
                    st.push(wrap_scell(
                        make_sdf_cell(
                            if fl { 1.0 } else { 0.0 },
                            if act { 1.0e-4 } else { 0.0 },
                            GRAV * (z - (nz as f64 + 10.0) * dx),
                            bc,
                            phi,
                            chi,
                            [if act { u_inf } else { 0.0 }, 0.0, 0.0],
                            0.0,
                            ops[id],
                        ),
                        dx,
                    ));
                }
            }
        }
        let st1 = if_step_coupled_plic(&rt, &if_k, &st, dims_p, cfg, 80);
        assert_all_if_cells_finite(&st1, tag);
        let b1 = rt.buffer_from_slice(&st1).expect("upload plate");
        let d = solver.read_stretched_forces(&b1, if_pack_dims(dims_p), cfg).expect("if6 plate");
        cds.push(((thick_dx, tag), d.fx_n / q_plate));
    }
    let cd_ref = cds.last().unwrap().1;
    assert!(cd_ref.is_finite() && cd_ref > 1.2, "6b cd_ref={cd_ref}");
    for &((t_dx, tag), cd) in &cds {
        assert!(cd.is_finite() && cd >= 0.75 * cd_ref, "6b ({t_dx}, {tag}) Cd={cd} < 0.75*{cd_ref}");
    }
    let cd_06 = [cds[0].1, cds[1].1, cds[2].1];
    let cmax = cd_06.iter().copied().fold(f64::NEG_INFINITY, max_or_nan_f64);
    let cmin = cd_06.iter().copied().fold(f64::INFINITY, min_or_nan_f64);
    assert!(cmax.is_finite() && cmin.is_finite() && (cmax - cmin) / cmin < 0.38, "6b 0.6dx spread too large: {cd_06:?}");

    // 6c. Shifted slender 3D hull (dy = 0.00, 0.25, 0.50 dx)
    let hdims = [32usize, 16, 12];
    let [hnx, hny, hnz] = hdims;
    let (hdx, hdt, hu_inf) = (0.04_f64, 0.003_f64, 1.2_f64);
    let hcfg = pack_if_cfg(hdt, hdx, hu_inf, 0.65, 0.78, 0.58);
    let (hcx, hcz) = (0.48 * hnx as f64 * hdx, 0.5 * hnz as f64 * hdx);
    let (a_h, b_h, c_h) = (8.0 * hdx, 2.2 * hdx, 2.5 * hdx);
    let mut fxs_sh = Vec::new();
    for dy_frac in [0.0_f64, 0.25, 0.50] {
        let hcy = (0.5 * hny as f64 + dy_frac) * hdx;
        let hphi_at = |i: usize, j: usize, k: usize, off: [f64; 3]| -> f64 {
            let xr = ((i as f64 + 0.5 + off[0]) * hdx - hcx) / a_h;
            let yr = ((j as f64 + 0.5 + off[1]) * hdx - hcy) / b_h;
            let zr = ((k as f64 + 0.5 + off[2]) * hdx - hcz) / c_h;
            let k0 = (xr * xr + yr * yr + zr * zr + 1.0e-12).sqrt();
            let k1 = ((xr / a_h).powi(2) + (yr / b_h).powi(2) + (zr / c_h).powi(2) + 1.0e-12).sqrt();
            k0 * (k0 - 1.0) / k1
        };
        let ops = sdf_face_openings(&hphi_at, hdims, hdx);
        let mut hst = Vec::with_capacity(hnx * hny * hnz);
        for i in 0..hnx {
            let sp = if i < 4 {
                ((4 - i) as f64 / 4.0).powi(2) * 0.65
            } else if i >= hnx - 5 {
                ((i - (hnx - 5) + 1) as f64 / 5.0).powi(2) * 0.65
            } else {
                0.0
            };
            for j in 0..hny {
                for k in 0..hnz {
                    let id = idx3(i, j, k, hny, hnz);
                    let wall = j == 0 || j + 1 == hny || k == 0 || k + 1 == hnz;
                    let bc = if wall { -1.0 } else { sp };
                    let fl = !wall;
                    let phi = hphi_at(i, j, k, [0.0; 3]);
                    let chi = if fl { smoothstep_chi(phi, 0.65 * hdx) } else { 0.0 };
                    let act = fl && phi > 0.0;
                    let z = (k as f64 + 0.5) * hdx;
                    hst.push(wrap_scell(
                        make_sdf_cell(
                            if fl { 1.0 } else { 0.0 },
                            if act { 1.0e-4 } else { 0.0 },
                            GRAV * (z - (hnz as f64 + 10.0) * hdx),
                            bc,
                            phi,
                            chi,
                            [if act { hu_inf } else { 0.0 }, 0.0, 0.0],
                            0.0,
                            ops[id],
                        ),
                        hdx,
                    ));
                }
            }
        }
        let st_h = if_step_single_phase(&rt, &if_k, &hst, hdims, hcfg, 60);
        assert_all_if_cells_finite(&st_h, "6c_hull");
        let bh = rt.buffer_from_slice(&st_h).expect("upload hull");
        let d_h = solver.read_stretched_forces(&bh, if_pack_dims(hdims), hcfg).expect("if6 hull");
        fxs_sh.push(d_h.fx_n);
    }
    let fmax = fxs_sh.iter().copied().fold(f64::NEG_INFINITY, max_or_nan_f64);
    let fmin = fxs_sh.iter().copied().fold(f64::INFINITY, min_or_nan_f64);
    assert!(fmax.is_finite() && fmin.is_finite() && fmin > 0.5 && (fmax - fmin) / fmin.max(1.0e-6) < 0.20);

    // 6d. Thin 7%-thick NACA 0007 horizontal hydrofoil sub-cell z-shift symmetry & lift
    let fdims = [64usize, 3, 32];
    let [fnx, fny, fnz] = fdims;
    let (fdx, fdt, fu_inf) = (0.008_f64, 0.0005_f64, 6.0_f64);
    let fc_len = 0.20_f64;
    let fcfg = pack_if_cfg(fdt, fdx, fu_inf, 0.0, 0.78, 0.58);
    let fqs = 0.5 * RHO_W * fu_inf * fu_inf * (fc_len * fny as f64 * fdx);
    let fx_qc = 20.0 * fdx;

    let n_pts = 80usize;
    let mut xc_n = Vec::with_capacity(n_pts);
    let mut yt_n = Vec::with_capacity(n_pts);
    for m in 0..n_pts {
        let beta = PI * (m as f64) / ((n_pts - 1) as f64);
        let xc = 0.5 * (1.0 - beta.cos());
        let yt = if m == 0 || m + 1 == n_pts {
            0.0
        } else {
            5.0 * 0.07
                * (0.2969 * xc.sqrt() - 0.1260 * xc - 0.3516 * xc.powi(2)
                    + 0.2843 * xc.powi(3)
                    - 0.1036 * xc.powi(4))
        };
        xc_n.push(xc);
        yt_n.push(yt);
    }
    let mut cpx = Vec::with_capacity(2 * n_pts - 1);
    let mut cpz = Vec::with_capacity(2 * n_pts - 1);
    for m in (0..n_pts).rev() {
        cpx.push(xc_n[m]);
        cpz.push(yt_n[m]);
    }
    for m in 1..n_pts {
        cpx.push(xc_n[m]);
        cpz.push(-yt_n[m]);
    }
    let n_seg = cpx.len() - 1;
    let naca0007_sdf = |x: f64, z: f64, alpha_deg: f64, z_qc: f64| -> f64 {
        let (sa, ca) = alpha_deg.to_radians().sin_cos();
        let xw = x - fx_qc;
        let zw = z - z_qc;
        let xb = (xw * ca - zw * sa) / fc_len + 0.25;
        let zb = (xw * sa + zw * ca) / fc_len;
        let mut min_d2 = f64::INFINITY;
        let mut inside = false;
        for s in 0..n_seg {
            let (ax, az, bx, bz) = (cpx[s], cpz[s], cpx[s + 1], cpz[s + 1]);
            let (ex, ez) = (bx - ax, bz - az);
            let e2 = (ex * ex + ez * ez).max(1.0e-24);
            let (wx, wz) = (xb - ax, zb - az);
            let pr = ((wx * ex + wz * ez) / e2).clamp(0.0, 1.0);
            let d2 = (wx - pr * ex).powi(2) + (wz - pr * ez).powi(2);
            if d2 < min_d2 {
                min_d2 = d2;
            }
            if (az > zb) != (bz > zb) {
                let dz_s = if (bz - az).abs() > 1.0e-15 { bz - az } else { 1.0e-15 };
                if xb < (bx - ax) * (zb - az) / dz_s + ax {
                    inside = !inside;
                }
            }
        }
        let d = min_d2.sqrt() * fc_len;
        if inside { -d } else { d }
    };

    for alpha_deg in [0.0_f64, 4.0] {
        let mut cls = Vec::new();
        for zs_frac in [0.0_f64, 0.25, 0.50, 0.75] {
            let fz_qc = (0.5 * fnz as f64 + zs_frac) * fdx;
            let fphi_at = |i: usize, _j: usize, k: usize, off: [f64; 3]| -> f64 {
                naca0007_sdf(
                    (i as f64 + 0.5 + off[0]) * fdx,
                    (k as f64 + 0.5 + off[2]) * fdx,
                    alpha_deg,
                    fz_qc,
                )
            };
            let ops = sdf_face_openings(&fphi_at, fdims, fdx);
            let mut fst = Vec::with_capacity(fnx * fny * fnz);
            for i in 0..fnx {
                let sp = if i < 6 {
                    ((6 - i) as f64 / 6.0).powi(2) * 0.65
                } else if i >= fnx - 10 {
                    ((i - (fnx - 10) + 1) as f64 / 10.0).powi(2) * 0.65
                } else {
                    0.0
                };
                for j in 0..fny {
                    for k in 0..fnz {
                        let id = idx3(i, j, k, fny, fnz);
                        let wall = k == 0 || k + 1 == fnz;
                        let bc = if wall { -1.0 } else { sp };
                        let fl = !wall;
                        let phi = fphi_at(i, j, k, [0.0; 3]);
                        let chi = if fl { smoothstep_chi(phi, 0.65 * fdx) } else { 0.0 };
                        let act = fl && phi > 0.0;
                        fst.push(wrap_scell(
                            make_sdf_cell(
                                if fl { 1.0 } else { 0.0 },
                                if act { 1.0e-5 } else { 0.0 },
                                -1.0e-3,
                                bc,
                                phi,
                                chi,
                                [if act { fu_inf } else { 0.0 }, 0.0, 0.0],
                                0.0,
                                ops[id],
                            ),
                            fdx,
                        ));
                    }
                }
            }
            let st_f = if_step_single_phase(&rt, &if_k, &fst, fdims, fcfg, 180);
            assert_all_if_cells_finite(&st_f, "6d_naca0007");
            let bf = rt.buffer_from_slice(&st_f).expect("upload foil");
            let df = solver.read_stretched_forces(&bf, if_pack_dims(fdims), fcfg).expect("if6 foil");
            cls.push(df.fz_n / fqs);
        }
        let cl_max = cls.iter().copied().fold(f64::NEG_INFINITY, max_or_nan_f64);
        let cl_min = cls.iter().copied().fold(f64::INFINITY, min_or_nan_f64);
        let span_cl = cl_max - cl_min;
        let mean_cl = cls.iter().sum::<f64>() / (cls.len() as f64);
        assert!(cl_max.is_finite() && cl_min.is_finite() && mean_cl.is_finite());
        if alpha_deg == 0.0 {
            assert!(cls[0].abs() < 1.0e-3 && cls[2].abs() < 1.0e-2 && span_cl < 0.14);
        } else {
            assert!(mean_cl > 0.30 && span_cl < 0.14);
        }
    }
}

// ============================================================================
// Test 7: interFoam SDF Bodies Touching Tank Walls
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn sdf_box_tank(
    dims: [usize; 3],
    dx: f64,
    lo: [f64; 3],
    hi: [f64; 3],
    waterline: f64,
    z_ref: f64,
    u0: f64,
    wall_x: bool,
    grav: f64,
    sphere: Option<([f64; 3], f64)>,
) -> (Vec<IfSdfSCell>, Vec<bool>) {
    let [nx, ny, nz] = dims;
    let phi_at = |i: usize, j: usize, k: usize, off: [f64; 3]| -> f64 {
        let p = [
            (i as f64 + 0.5 + off[0]) * dx,
            (j as f64 + 0.5 + off[1]) * dx,
            (k as f64 + 0.5 + off[2]) * dx,
        ];
        if let Some((c, r)) = sphere {
            ((p[0] - c[0] * dx).powi(2) + (p[1] - c[1] * dx).powi(2) + (p[2] - c[2] * dx).powi(2))
                .sqrt()
                - r * dx
        } else {
            let q = [
                (lo[0] * dx - p[0]).max(p[0] - hi[0] * dx),
                (lo[1] * dx - p[1]).max(p[1] - hi[1] * dx),
                (lo[2] * dx - p[2]).max(p[2] - hi[2] * dx),
            ];
            (q[0].max(0.0).powi(2) + q[1].max(0.0).powi(2) + q[2].max(0.0).powi(2)).sqrt()
                + q[0].max(q[1]).max(q[2]).min(0.0)
        }
    };
    let ops = sdf_face_openings(&phi_at, dims, dx);
    let mut st = Vec::with_capacity(nx * ny * nz);
    let mut act_v = Vec::with_capacity(nx * ny * nz);
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                let id = idx3(i, j, k, ny, nz);
                let wall = (wall_x && (i == 0 || i + 1 == nx))
                    || j == 0
                    || j + 1 == ny
                    || k == 0
                    || k + 1 == nz;
                let bc = if wall { -1.0 } else { 0.0 };
                let fl = !wall;
                let phi = phi_at(i, j, k, [0.0; 3]);
                let chi = if fl { smoothstep_chi(phi, 0.65 * dx) } else { 0.0 };
                let act = fl && phi > 0.0;
                act_v.push(act);
                let z = (k as f64 + 0.5) * dx;
                let alpha = if fl {
                    (waterline - z / dx + 0.5).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let prgh = if act {
                    (RHO_A + DRHO * alpha) * grav * (waterline * dx - z_ref)
                } else {
                    0.0
                };
                st.push(wrap_scell(
                    make_sdf_cell(
                        alpha,
                        if act { 1.0e-4 } else { 0.0 },
                        grav * (z - z_ref),
                        bc,
                        phi,
                        chi,
                        [if act { u0 } else { 0.0 }, 0.0, 0.0],
                        prgh,
                        ops[id],
                    ),
                    dx,
                ));
            }
        }
    }
    (st, act_v)
}

#[test]
fn test_interfoam_sdf_wall_contact() {
    let rt = Runtime::new(Backend::Cpu).expect("CPU runtime");
    let solver = InterfoamSolver::new(&rt).expect("InterfoamSolver");
    let if_k = ifg::InterfoamKernels::new(&rt).expect("InterfoamKernels");

    let dx = 0.05_f64;
    let dims = [24usize, 20, 24];
    let inside = [(1.0_f64, 23.0_f64), (1.0, 19.0), (1.0, 23.0)];
    let far = 99.0_f64;
    let tol = 0.03 * RHO_W * GRAV * (8.0 * dx).powi(3);
    let cfg_s = pack_if_cfg(0.002, dx, 0.0, 1.0, 0.78, 0.58);
    let d_s = if_pack_dims(dims);

    let still_water_force = |name: &str, wl: f64, lo: [f64; 3], hi: [f64; 3], sph: Option<([f64; 3], f64)>| -> (f64, f64) {
        let mut got = [(0.0_f64, 0.0_f64); 3];
        for (zi, z_ref) in [wl * dx, wl * dx + 3.0, -2.0].into_iter().enumerate() {
            let (st, _) = sdf_box_tank(dims, dx, lo, hi, wl, z_ref, 0.0, true, GRAV, sph);
            let b = rt.buffer_from_slice(&st).expect("upload 7a");
            let d = solver.read_stretched_forces(&b, d_s, cfg_s).expect("if6 7a");
            got[zi] = (d.fx_n, d.fz_n);
        }
        let fx_ptp = got.iter().map(|v| v.0).fold(f64::NEG_INFINITY, max_or_nan_f64)
            - got.iter().map(|v| v.0).fold(f64::INFINITY, min_or_nan_f64);
        let fz_ptp = got.iter().map(|v| v.1).fold(f64::NEG_INFINITY, max_or_nan_f64)
            - got.iter().map(|v| v.1).fold(f64::INFINITY, min_or_nan_f64);
        assert!(
            fx_ptp.is_finite() && fz_ptp.is_finite() && max_or_nan_f64(fx_ptp, fz_ptp) < 0.1,
            "{name}: force depends on z_ref: {got:?}"
        );
        got[0]
    };

    let cases: &[(&str, [f64; 3], [f64; 3], f64)] = &[
        ("free", [8.0, 6.0, 6.0], [16.0, 14.0, 14.0], 20.0),
        ("side wall", [8.0, -far, 6.0], [16.0, 9.0, 14.0], 20.0),
        ("end wall -x", [-far, 6.0, 6.0], [9.0, 14.0, 14.0], 20.0),
        ("end wall +x", [15.0, 6.0, 6.0], [far, 14.0, 14.0], 20.0),
        ("floor", [8.0, 6.0, -far], [16.0, 14.0, 9.0], 20.0),
        ("floor, piercing", [8.0, 6.0, -far], [16.0, 14.0, far], 20.0),
        ("floor + side", [8.0, -far, -far], [16.0, 9.0, 9.0], 20.0),
        ("lid, flooded", [8.0, 6.0, 15.0], [16.0, 14.0, far], 30.0),
        ("floor, flush", [8.0, 6.0, 1.0], [16.0, 14.0, 9.0], 20.0),
        ("lid, flush", [8.0, 6.0, 15.0], [16.0, 14.0, 23.0], 30.0),
    ];

    for shift in [0.0_f64, 0.05, 0.3] {
        for &(name, lo_in, hi_in, wl) in cases {
            if name.contains("flush") && shift > 0.0 {
                continue;
            }
            let mut lo = [0.0_f64; 3];
            let mut hi = [0.0_f64; 3];
            for a in 0..3 {
                lo[a] = if lo_in[a].abs() == far { lo_in[a] } else { lo_in[a] + shift };
                hi[a] = if hi_in[a].abs() == far { hi_in[a] } else { hi_in[a] + shift };
            }
            let x0 = lo[0].max(inside[0].0);
            let x1 = hi[0].min(inside[0].1);
            let y0 = lo[1].max(inside[1].0);
            let y1 = hi[1].min(inside[1].1);
            let z0 = lo[2].max(inside[2].0);
            let z1 = hi[2].min(inside[2].1);
            let push = |z: f64| RHO_W * GRAV * (wl - z).max(0.0) * (x1 - x0) * (y1 - y0) * dx.powi(3);
            let fz_ex = (if lo[2] <= inside[2].0 { 0.0 } else { push(z0) })
                - (if hi[2] >= inside[2].1 { 0.0 } else { push(z1) });
            let side = 0.5 * RHO_W * GRAV * ((wl - z0).max(0.0).powi(2) - (wl - z1).max(0.0).powi(2)) * (y1 - y0) * dx.powi(3);
            let fx_ex = (if hi[0] == far { side } else { 0.0 }) - (if lo[0] == -far { side } else { 0.0 });
            let (fx, fz) = still_water_force(name, wl, lo, hi, None);
            assert!(
                (fx - fx_ex).abs() < tol && (fz - fz_ex).abs() < tol,
                "7a {name} shift={shift}: ({fx}, {fz}) vs ({fx_ex}, {fz_ex})"
            );
        }
    }

    // Sphere on floor
    let (wl_s, radius) = (20.0_f64, 4.0_f64);
    let sphere_tol = tol + RHO_W * GRAV * (wl_s - 1.0) * dx.powi(3);
    for zc in [4.5_f64, 3.0] {
        let h = radius + zc - 1.0;
        let vol = PI * h * h * (3.0 * radius - h) / 3.0;
        let contact = PI * (radius * radius - (zc - 1.0).powi(2));
        let fz_ex = RHO_W * GRAV * (vol - contact * (wl_s - 1.0)) * dx.powi(3);
        let (fx, fz) = still_water_force("sphere", wl_s, [0.0; 3], [0.0; 3], Some(([12.0, 10.0, zc], radius)));
        assert!(fx.abs() < tol && (fz - fz_ex).abs() < sphere_tol);
    }

    // 7b. Moving water pressure drag on wall-mounted bodies
    let fdims = [32usize, 12, 12];
    let [fnx, fny, fnz] = fdims;
    let fcfg = pack_if_cfg(0.0025, dx, 0.0, 1.0, 0.78, 0.58);
    let fd = if_pack_dims(fdims);
    for (name, lo, hi) in [
        ("floor", [10.3_f64, 4.3, -far], [15.3, 8.3, 5.3]),
        ("side wall", [10.3, -far, 4.3], [15.3, 5.3, 8.3]),
        ("floor to lid", [10.3, 4.3, -far], [15.3, 8.3, far]),
    ] {
        let (mut cur, act) = sdf_box_tank(fdims, dx, lo, hi, 40.0, 0.0, 1.0, false, 0.0, None);
        let (mut fx_rep, mut fx_bin, mut fx_app) = (Vec::new(), Vec::new(), Vec::new());
        for step in 0..15 {
            let star = if_step_les_pre(&rt, &if_k, &cur, fdims, fcfg);
            let mut still = star.clone();
            for c in &mut still {
                c._1._2._1 = ifg::Vec3::default();
            }
            let new = if_step_vel_correct(&rt, &if_k, &star, fdims, fcfg);
            if step >= 5 {
                let bstill = rt.buffer_from_slice(&still).expect("upload still");
                fx_rep.push(solver.read_stretched_forces(&bstill, fd, fcfg).expect("if6 7b").fx_n);
                let mut ox_b = vec![0.0_f64; fnx * fny * fnz];
                for i in 0..fnx {
                    for j in 0..fny {
                        for k in 0..fnz {
                            let id = idx3(i, j, k, fny, fnz);
                            let id_xp = wrap_idx(i, j, k, 1, 0, 0, fdims);
                            if act[id] && act[id_xp] && star[id]._1._2._2._2.x > 0.0 {
                                ox_b[id] = 1.0;
                            }
                        }
                    }
                }
                let mut fb = 0.0_f64;
                let mut du_sum = 0.0_f64;
                for i in 0..fnx {
                    for j in 0..fny {
                        for k in 0..fnz {
                            let id = idx3(i, j, k, fny, fnz);
                            let id_xm = wrap_idx(i, j, k, -1, 0, 0, fdims);
                            fb += (dx * dx) * (ox_b[id_xm] - ox_b[id]) * (star[id]._1._2._2._1.x as f64);
                            if act[id] {
                                du_sum += (new[id]._1._2._1.x as f64) - (star[id]._1._2._1.x as f64);
                            }
                        }
                    }
                }
                fx_bin.push(fb);
                fx_app.push(-RHO_W * dx.powi(3) / 0.0025 * du_sum);
            }
            cur = new;
        }
        let mean = |v: &[f64]| v.iter().sum::<f64>() / (v.len() as f64);
        let (rep, b_rep, app) = (mean(&fx_rep), mean(&fx_bin), mean(&fx_app));
        assert!(app.abs() > 1.0 && (b_rep - app).abs() < 1.0e-3 * app.abs(), "7b {name}: {b_rep} vs {app}");
        assert!(0.5 * app < rep && rep < 1.3 * app, "7b {name}: if6 {rep} vs {app}");
    }

    // 7c. Bulkhead across tank holds back water without leaking (200 steps)
    let bdims = [24usize, 8, 16];
    let [bnx, bny, bnz] = bdims;
    let bcfg = pack_if_cfg(0.001, dx, 0.0, 1.0, 0.78, 0.58);
    let bd = if_pack_dims(bdims);
    let wl = 10.0_f64;
    let load = 0.5 * RHO_W * GRAV * (wl - 1.0).powi(2) * ((bny - 2) as f64) * dx.powi(3);
    for (thick, x0) in [(0.6_f64, 12.0_f64), (0.6, 11.7), (2.0, 11.3)] {
        let (mut st, act) = sdf_box_tank(bdims, dx, [x0, -far, -far], [x0 + thick, far, far], wl, wl * dx, 0.0, true, GRAV, None);
        for i in 12..bnx {
            for j in 0..bny {
                for k in 0..bnz {
                    st[idx3(i, j, k, bny, bnz)]._1._1._1._1.re = 0.0;
                }
            }
        }
        let b0 = rt.buffer_from_slice(&st).expect("upload 7c0");
        let vol0 = solver.read_stretched_forces(&b0, bd, bcfg).expect("if6 7c0").water_vol_m3;
        let out = if_step_coupled_plic(&rt, &if_k, &st, bdims, bcfg, 200);
        assert_all_if_cells_finite(&out, "7c_bulkhead");
        let b1 = rt.buffer_from_slice(&out).expect("upload 7c1");
        let d = solver.read_stretched_forces(&b1, bd, bcfg).expect("if6 7c1");
        let mut dry = 0.0_f64;
        for i in 12..bnx {
            for j in 0..bny {
                for k in 0..bnz {
                    let id = idx3(i, j, k, bny, bnz);
                    if act[id] {
                        dry = max_or_nan_f64(dry, out[id]._1._1._1._1.re as f64);
                    }
                }
            }
        }
        assert!(dry.is_finite() && dry < 1.0e-6, "7c bulkhead t={thick} leaked: dry={dry:.2e}");
        assert!((d.fx_n / load - 1.0).abs() < 0.05, "7c bulkhead load={} vs {load}", d.fx_n);
        assert!((d.water_vol_m3 / vol0 - 1.0).abs() < 1.0e-3, "7c bulkhead lost water");
    }
}
