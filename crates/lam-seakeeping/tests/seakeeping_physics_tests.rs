//! Native Rust physics & numerics verification for `lam_seakeeping/seakeeping.lay`
//! (replaces `scripts/test_seakeeping_fsi_quadrature.py`,
//! `scripts/test_seakeeping_cad_chi_quadrature.py`, and `scripts/test_seakeeping_p1_6.py`):
//!
//! 1. Implicit virtual added-mass FSI fixed-point convergence & zero steady-state bias (`A_true > M`).
//! 2. Exact symmetric 3x3x3 cell-volume quadrature `chi` in `sk0_sdf_stretched_two_level_hull` +
//!    `sk6_stretched_forces_moments_hybrid` (uniform & 2.4:1 stretched Wigley IV brick volume,
//!    calm buoyancy, and bit-exact F32 `y <-> -y` mirror symmetry at upright & pitched poses).
//! 3. P1-6 cut-cell VOF `(1 - chi)` advection speed parity (`chi = 0.5` vs `chi = 0.0`) & `sk6`
//!    `waterVol` consistency.
//! 4. P1-6 cut-cell water-volume conservation (fixed-hull still water, dam-break sloshing,
//!    frozen-geometry piston velocity, and true moving-pose heaving hull).
//! 5. P3 finite-depth Stokes 2nd-order wave kinematics via `stdlib.waves` (`kh = 0.001, 1.0, 10.0`).
//! 6. P1-3/P1-4 `sk2_stretched_mom_sst_hybrid_predict` explicit stability across 833:1 air-water shear.
//! 7. P1-2 `sk5_stretched_vof_vel_step` CFL-derived velocity ceiling `uCap = 2.5 * dMin / dt`.
//! 8. Tank-wall contact forces & moments (`sk6` on box against each wall + grounded Wigley hull).
//! 9. Curved hull + thin (`< 0.5 dy`) curved bilge-keel 5-pt segment sealing (`sk0`).
//! 10. Host uniform-grid wall-clearance & tank-size confinement diagnostics (`check_wall_clearance`, `check_tank_size`).

use std::f64::consts::PI;

use lam_artifacts::{SdfBrickArtifact, SdfBrickMeta, SdfCoarseMeta};
use lam_rt::{Backend, Runtime};
use lam_seakeeping::seakeeping_gen::{self as sk, SeakeepingKernels};
use lam_seakeeping::{
    SkCfg, SkSCell, SkSea, SymmetryWall, TankDiagCell, TankLayout, TankSizeConfig, check_tank_size,
    check_wall_clearance, euler_zyx_to_quat, make_sk_scell, make_stretched_axis, pack_sk_cfg_full,
    pack_sk_dims,
};

const GRAV: f64 = 9.81;
const RHO_W: f64 = 1000.0;
const DRHO: f64 = 998.8;
const MU_W: f64 = 1.0e-3;

#[inline]
fn max_or_nan_f64(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a >= b {
        a
    } else {
        b
    }
}

#[inline]
fn max_or_nan_f32(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else if a >= b {
        a
    } else {
        b
    }
}

// ============================================================================
// Analytic Wigley SDF & Format-v2 Two-Level Brick Baker Helpers
// ============================================================================

/// Exact Sampson-normalized analytic Wigley hull SDF matching `tank_common.rs` and
/// `sdf_brick_py.analytic_wigley_phi_body` (with exact `-4/L * xi = -8x/L^2` slope and
/// smooth waterline ramp `w_sub = clamp(0.5 - 2z/T, 0, 1)`).
fn analytic_wigley_phi_body(x: f64, y: f64, z: f64, l: f64, b: f64, t: f64, f: f64) -> f64 {
    let half_l = 0.5 * l;
    let half_b = 0.5 * b;
    let inv_l = 1.0 / l;
    let inv_t = 1.0 / t;
    let hx = x.clamp(-half_l, half_l);
    let hz = z.clamp(-t, f);
    let dx_box = x.abs() - half_l;
    let dz_box = (-t - z).max(z - f);
    let xi = 2.0 * hx * inv_l;
    let fx = (1.0 - xi * xi).max(0.0);
    let dfx_dx = -4.0 * inv_l * xi;
    let s = (-hz * inv_t).max(0.0);
    let fz = 1.0 - s * s;
    let w_sub = (0.5 - z * 2.0 * inv_t).clamp(0.0, 1.0);
    let dfz_dz = w_sub * (2.0 * s * inv_t);
    let yh = half_b * fx * fz;
    let hy_x = half_b * dfx_dx * fz;
    let hy_z = half_b * fx * dfz_dz;
    let d_skin = (y.abs() - yh) / (1.0 + hy_x * hy_x + hy_z * hy_z).sqrt();
    let out_sq = d_skin.max(0.0).powi(2) + dx_box.max(0.0).powi(2) + dz_box.max(0.0).powi(2);
    let in_neg = d_skin.max(dx_box.max(dz_box)).min(0.0);
    out_sq.sqrt() + in_neg
}

fn quat_rotate_inv(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let (w, x, y, z) = (q[0], -q[1], -q[2], -q[3]);
    let tx = 2.0 * (y * v[2] - z * v[1]);
    let ty = 2.0 * (z * v[0] - x * v[2]);
    let tz = 2.0 * (x * v[1] - y * v[0]);
    [
        v[0] + w * tx + (y * tz - z * ty),
        v[1] + w * ty + (z * tx - x * tz),
        v[2] + w * tz + (x * ty - y * tx),
    ]
}

/// Format-v2 1-node ghost-halo padding (`pad_3d_quadratic_linear`): even-mirror at the `sym_axis`
/// low face (`g[0] = f[1]` when `n >= 2`), and linear extrapolation `2*f[0] - f[1]` on outer faces.
fn pad_3d_ghost(arr: &[f64], dims: [usize; 3], sym_axis: i32) -> Vec<f32> {
    let [nx, ny, nz] = dims;
    let [px, py, pz] = [nx + 2, ny + 2, nz + 2];
    let mut out = vec![0.0_f64; px * py * pz];
    let idx_in = |i: usize, j: usize, k: usize| (i * ny + j) * nz + k;
    let idx_out = |i: usize, j: usize, k: usize| (i * py + j) * pz + k;

    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                out[idx_out(i + 1, j + 1, k + 1)] = arr[idx_in(i, j, k)];
            }
        }
    }
    // Pad X faces (interior Y, Z)
    for j in 1..=ny {
        for k in 1..=nz {
            out[idx_out(0, j, k)] = if sym_axis == 0 && nx >= 2 {
                out[idx_out(2, j, k)]
            } else if nx >= 2 {
                2.0 * out[idx_out(1, j, k)] - out[idx_out(2, j, k)]
            } else {
                out[idx_out(1, j, k)]
            };
            out[idx_out(nx + 1, j, k)] = if nx >= 2 {
                2.0 * out[idx_out(nx, j, k)] - out[idx_out(nx - 1, j, k)]
            } else {
                out[idx_out(nx, j, k)]
            };
        }
    }
    // Pad Y faces (all X, interior Z)
    for i in 0..px {
        for k in 1..=nz {
            out[idx_out(i, 0, k)] = if sym_axis == 1 && ny >= 2 {
                out[idx_out(i, 2, k)]
            } else if ny >= 2 {
                2.0 * out[idx_out(i, 1, k)] - out[idx_out(i, 2, k)]
            } else {
                out[idx_out(i, 1, k)]
            };
            out[idx_out(i, ny + 1, k)] = if ny >= 2 {
                2.0 * out[idx_out(i, ny, k)] - out[idx_out(i, ny - 1, k)]
            } else {
                out[idx_out(i, ny, k)]
            };
        }
    }
    // Pad Z faces (all X, all Y)
    for i in 0..px {
        for j in 0..py {
            out[idx_out(i, j, 0)] = if sym_axis == 2 && nz >= 2 {
                out[idx_out(i, j, 2)]
            } else if nz >= 2 {
                2.0 * out[idx_out(i, j, 1)] - out[idx_out(i, j, 2)]
            } else {
                out[idx_out(i, j, 1)]
            };
            out[idx_out(i, j, nz + 1)] = if nz >= 2 {
                2.0 * out[idx_out(i, j, nz)] - out[idx_out(i, j, nz - 1)]
            } else {
                out[idx_out(i, j, nz)]
            };
        }
    }
    out.into_iter().map(|v| v as f32).collect()
}

#[allow(clippy::too_many_arguments)]
fn build_two_level_brick<F: Fn(f64, f64, f64) -> f64>(
    phi_fn: F,
    fine_dims: [usize; 3],
    fine_origin: [f64; 3],
    fine_spacing: [f64; 3],
    coarse_dims: [usize; 3],
    coarse_origin: [f64; 3],
    coarse_spacing: [f64; 3],
    block_size: usize,
    band: f64,
    sym_axis: i32,
    sym_value: f64,
) -> SdfBrickArtifact {
    let [cnx, cny, cnz] = coarse_dims;
    let mut coarse_raw = vec![0.0_f64; cnx * cny * cnz];
    for ix in 0..cnx {
        let x = coarse_origin[0] + (ix as f64) * coarse_spacing[0];
        for iy in 0..cny {
            let y = coarse_origin[1] + (iy as f64) * coarse_spacing[1];
            for iz in 0..cnz {
                let z = coarse_origin[2] + (iz as f64) * coarse_spacing[2];
                coarse_raw[(ix * cny + iy) * cnz + iz] = phi_fn(x, y, z);
            }
        }
    }
    let coarse = pad_3d_ghost(&coarse_raw, coarse_dims, sym_axis);

    let [nx, ny, nz] = fine_dims;
    let mut fine_raw = vec![0.0_f64; nx * ny * nz];
    for ix in 0..nx {
        let x = fine_origin[0] + (ix as f64) * fine_spacing[0];
        for iy in 0..ny {
            let y = fine_origin[1] + (iy as f64) * fine_spacing[1];
            for iz in 0..nz {
                let z = fine_origin[2] + (iz as f64) * fine_spacing[2];
                fine_raw[(ix * ny + iy) * nz + iz] = phi_fn(x, y, z);
            }
        }
    }
    let fine_pad = pad_3d_ghost(&fine_raw, fine_dims, sym_axis);
    let [pfx, pfy, pfz] = [nx + 2, ny + 2, nz + 2];

    let bdx = nx.div_ceil(block_size);
    let bdy = ny.div_ceil(block_size);
    let bdz = nz.div_ceil(block_size);
    let be = block_size + 2;
    let mut slots = vec![-1i32; bdx * bdy * bdz];
    let mut pool = Vec::new();
    let mut block_buf = vec![0.0_f32; be * be * be];
    let mut active_blocks = 0usize;

    for bx in 0..bdx {
        for by in 0..bdy {
            for bz in 0..bdz {
                let mut active = false;
                for lx in 0..be {
                    let px = (bx * block_size + lx).min(pfx - 1);
                    for ly in 0..be {
                        let py = (by * block_size + ly).min(pfy - 1);
                        for lz in 0..be {
                            let pz = (bz * block_size + lz).min(pfz - 1);
                            let v = fine_pad[(px * pfy + py) * pfz + pz];
                            if (v as f64).abs() <= band {
                                active = true;
                            }
                            block_buf[(lx * be + ly) * be + lz] = v;
                        }
                    }
                }
                if active {
                    slots[(bx * bdy + by) * bdz + bz] = active_blocks as i32;
                    pool.extend_from_slice(&block_buf);
                    active_blocks += 1;
                }
            }
        }
    }
    if pool.is_empty() {
        pool.push(0.0);
    }

    SdfBrickArtifact {
        meta: SdfBrickMeta {
            format_version: 2,
            dims: fine_dims,
            origin: fine_origin,
            spacing: fine_spacing,
            block_size,
            block_dims: [bdx, bdy, bdz],
            active_blocks,
            band,
            sym_axis,
            sym_value,
            coarse: SdfCoarseMeta {
                dims: coarse_dims,
                origin: coarse_origin,
                spacing: coarse_spacing,
            },
        },
        slots,
        pool,
        coarse,
    }
}

fn brick_to_sk_desc(art: &SdfBrickArtifact) -> (sk::SdfTwoLevelDims, sk::SdfTwoLevelGeom_lay_F32) {
    let m = &art.meta;
    let dims = sk::SdfTwoLevelDims {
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
    let geom = sk::SdfTwoLevelGeom_lay_F32 {
        fineOrigin: sk::Vec3 {
            x: m.origin[0] as f32,
            y: m.origin[1] as f32,
            z: m.origin[2] as f32,
        },
        fineSpacing: sk::Vec3 {
            x: m.spacing[0] as f32,
            y: m.spacing[1] as f32,
            z: m.spacing[2] as f32,
        },
        coarseOrigin: sk::Vec3 {
            x: m.coarse.origin[0] as f32,
            y: m.coarse.origin[1] as f32,
            z: m.coarse.origin[2] as f32,
        },
        coarseSpacing: sk::Vec3 {
            x: m.coarse.spacing[0] as f32,
            y: m.coarse.spacing[1] as f32,
            z: m.coarse.spacing[2] as f32,
        },
        symValue: m.sym_value as f32,
    };
    (dims, geom)
}

fn build_wigley_brick(l: f64, b: f64, t: f64, f: f64) -> SdfBrickArtifact {
    build_two_level_brick(
        |x, y, z| analytic_wigley_phi_body(x, y, z, l, b, t, f),
        [65, 25, 25],
        [-0.55 * l, 0.0, -1.25 * t],
        [1.10 * l / 64.0, 0.65 * b / 24.0, (1.25 * t + 1.25 * f) / 24.0],
        [17, 9, 9],
        [-0.80 * l, 0.0, -2.0 * t],
        [1.60 * l / 16.0, 1.20 * b / 8.0, (2.0 * t + 2.0 * f) / 8.0],
        8,
        0.12,
        1,
        0.0,
    )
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

fn open_water_vol(cells: &[SkSCell], dx: f64) -> f64 {
    let mut sum = 0.0_f64;
    for c in cells {
        let bc = c._1._1._1._2 as f64;
        let phi = c._1._1._2.re as f64;
        let chi = c._1._1._2.im as f64;
        if bc > -1.125 && phi > -0.45 * dx {
            let alpha = c._1._1._1._1.re as f64;
            let dv = (c._2.x as f64) * (c._2.y as f64) * (c._2.z as f64);
            let vol_frac = if chi.is_finite() {
                (1.0 - chi).max(0.10)
            } else {
                f64::NAN
            };
            sum += vol_frac * alpha * dv;
        }
    }
    sum
}

#[allow(clippy::too_many_arguments)]
fn make_default_cfg(
    dt: f64,
    dx: f64,
    u_inf: f64,
    w_amp: f64,
    w_kx: f64,
    w_om0: f64,
    w_phase: f64,
    w_h: f64,
    hull_dims: [f32; 5],
    eps_sdf: f64,
    cg: [f64; 3],
    pitch_rad: f64,
    hull_vz: f64,
) -> SkCfg {
    let q = euler_zyx_to_quat(0.0, pitch_rad, 0.0);
    pack_sk_cfg_full(
        dt as f32,
        dx as f32,
        u_inf as f32,
        w_amp as f32,
        w_kx as f32,
        0.0,
        w_om0 as f32,
        w_phase as f32,
        w_h as f32,
        hull_dims,
        eps_sdf as f32,
        cg,
        q,
        [0.0, 0.0, hull_vz],
        [0.0, 0.0, 0.0],
    )
}

fn eval_sk0_brick(
    rt: &Runtime,
    sk_k: &SeakeepingKernels,
    cells: &[SkSCell],
    brick: &SdfBrickArtifact,
    cfg: SkCfg,
) -> Vec<SkSCell> {
    let bgrid = rt.buffer_from_slice(cells).expect("upload grid");
    let bpool = rt.buffer_from_slice(&brick.pool).expect("upload pool");
    let bslots = rt.buffer_from_slice(&brick.slots).expect("upload slots");
    let bcoarse = rt.buffer_from_slice(&brick.coarse).expect("upload coarse");
    let (bdims, bgeom) = brick_to_sk_desc(brick);
    sk_k.sk0_sdf_stretched_two_level_hull(
        &bgrid, &bpool, &bslots, &bcoarse, bdims, bgeom, 0.0, cfg,
    )
    .expect("sk0_sdf_stretched_two_level_hull")
    .to_vec()
}

fn eval_sk6(
    rt: &Runtime,
    sk_k: &SeakeepingKernels,
    cells: &[SkSCell],
    dims: [usize; 3],
    cfg: SkCfg,
) -> (f64, [f64; 3], [f64; 3]) {
    let bgrid = rt.buffer_from_slice(cells).expect("upload sk6 grid");
    let w = sk_k
        .sk6_stretched_forces_moments_hybrid(&bgrid, pack_sk_dims(dims), cfg)
        .expect("sk6_stretched_forces_moments_hybrid");
    (
        w._1.re as f64,
        [w._2._1.x as f64, w._2._1.y as f64, w._2._1.z as f64],
        [w._2._2.x as f64, w._2._2.y as f64, w._2._2.z as f64],
    )
}

fn step_pcg_pipeline(
    rt: &Runtime,
    sk_k: &SeakeepingKernels,
    cells: &[SkSCell],
    dims: [usize; 3],
    cfg: SkCfg,
    steps: usize,
) -> Vec<SkSCell> {
    let n = cells.len();
    let d = pack_sk_dims(dims);
    let sea = SkSea::default();
    let mut bgrid = rt.buffer_from_slice(cells).expect("upload grid");
    let mut bkw = rt.alloc_zeroed::<sk::Complex>(n).expect("alloc kw");
    for _ in 0..steps {
        let (g2, kw_next) = sk_k
            .sk2_stretched_mom_sst_hybrid_predict(&bgrid, &bkw, d, cfg, sea)
            .expect("sk2");
        let g3 = sk_k
            .sk3_stretched_prgh_rhs_init(&g2, d, cfg, sea)
            .expect("sk3");
        let g4 = sk_k
            .sk4_stretched_prgh_poisson_pcg(&g3, d, cfg, sea)
            .expect("sk4_pcg");
        let g5 = sk_k
            .sk5_stretched_vof_vel_step(&g4, d, cfg, sea)
            .expect("sk5");
        bgrid = g5;
        bkw = kw_next;
    }
    bgrid.to_vec()
}

/// Checks finiteness of all 20 scalar fields in every `SkSCell`, plus `alpha in [0, 1]`.
fn assert_all_cells_finite_and_bounded(cells: &[SkSCell], tag: &str) {
    for (idx, c) in cells.iter().enumerate() {
        let alpha = c._1._1._1._1.re;
        let nu_t = c._1._1._1._1.im;
        let bc = c._1._1._1._2;
        let phi = c._1._1._2.re;
        let chi = c._1._1._2.im;
        let pos = c._1._2._1;
        let v = c._1._2._2._1;
        let pr = c._1._2._2._2._1;
        let op = c._1._2._2._2._2;
        let dxyz = c._2;
        let all_vals = [
            alpha, nu_t, bc, phi, chi, pos.x, pos.y, pos.z, v.x, v.y, v.z, pr.x, pr.y, pr.z, op.x,
            op.y, op.z, dxyz.x, dxyz.y, dxyz.z,
        ];
        assert!(
            all_vals.iter().all(|x| x.is_finite()),
            "[{tag}] non-finite cell field at idx={idx}: {all_vals:?}"
        );
        assert!(
            (0.0..=1.0).contains(&alpha),
            "[{tag}] alpha={alpha} out of [0, 1] at idx={idx}"
        );
    }
}

fn still_water_cells(dims: [usize; 3], dx: f64, origin: [f64; 3], p0: f64) -> Vec<SkSCell> {
    let [nx, ny, nz] = dims;
    let mut cells = Vec::with_capacity(nx * ny * nz);
    for i in 0..nx {
        let x = origin[0] + ((i as f64) + 0.5) * dx;
        for j in 0..ny {
            let y = origin[1] + ((j as f64) + 0.5) * dx;
            for k in 0..nz {
                let z = origin[2] + ((k as f64) + 0.5) * dx;
                let wall = j == 0 || j + 1 == ny || k == 0 || k + 1 == nz;
                let bc = if wall { -1.25_f32 } else { 0.0_f32 };
                let fl = if wall { 0.0_f64 } else { 1.0_f64 };
                let alpha = ((0.5 - z / dx).clamp(0.0, 1.0) * fl) as f32;
                let nu_t = (1.0e-4 * fl) as f32;
                let mut c = make_sk_scell(
                    alpha,
                    nu_t,
                    bc,
                    [x as f32, y as f32, z as f32],
                    [0.0; 3],
                    [dx as f32; 3],
                );
                c._1._1._2.re = (10.0 * dx) as f32;
                c._1._2._2._2._1.x = (p0 * fl) as f32;
                c._1._2._2._2._1.y = (p0 * fl) as f32;
                cells.push(c);
            }
        }
    }
    cells
}

fn box_phi(p: [f64; 3], lo: [f64; 3], hi: [f64; 3]) -> f64 {
    let q = [
        (lo[0] - p[0]).max(p[0] - hi[0]),
        (lo[1] - p[1]).max(p[1] - hi[1]),
        (lo[2] - p[2]).max(p[2] - hi[2]),
    ];
    let ox = q[0].max(0.0);
    let oy = q[1].max(0.0);
    let oz = q[2].max(0.0);
    (ox * ox + oy * oy + oz * oz).sqrt() + q[0].max(q[1]).max(q[2]).min(0.0)
}

/// Exact 5x5 sub-cell linear-ramp + thin-sheet-seal face opening fraction matching
/// `gen_lam_interfoam.sdf_face_openings`.
fn sdf_face_openings_5x5<F: Fn([f64; 3]) -> f64>(
    phi_fn: &F,
    dims: [usize; 3],
    origin: [f64; 3],
    dx: f64,
) -> Vec<[f32; 3]> {
    let [nx, ny, nz] = dims;
    let mut phi = vec![0.0_f64; nx * ny * nz];
    for i in 0..nx {
        let x = origin[0] + (i as f64 + 0.5) * dx;
        for j in 0..ny {
            let y = origin[1] + (j as f64 + 0.5) * dx;
            for k in 0..nz {
                let z = origin[2] + (k as f64 + 0.5) * dx;
                phi[idx3(i, j, k, ny, nz)] = phi_fn([x, y, z]);
            }
        }
    }
    let steps = [-0.4_f64, -0.2, 0.0, 0.2, 0.4];
    let seg_ts = [1.0 / 6.0, 2.0 / 6.0, 0.5, 4.0 / 6.0, 5.0 / 6.0];
    let eps_tie = 1.0e-4 * dx;
    let wrap = |v: isize, n: usize| -> usize { v.rem_euclid(n as isize) as usize };

    let mut out = vec![[0.0_f32; 3]; nx * ny * nz];
    for i in 0..nx {
        let x = origin[0] + (i as f64 + 0.5) * dx;
        for j in 0..ny {
            let y = origin[1] + (j as f64 + 0.5) * dx;
            for k in 0..nz {
                let z = origin[2] + (k as f64 + 0.5) * dx;
                let p_c = [x, y, z];
                let id = idx3(i, j, k, ny, nz);
                let phi_l = phi[id];
                let mut ops = [0.0_f32; 3];
                for ax in 0..3 {
                    let a1 = (ax + 1) % 3;
                    let a2 = (ax + 2) % 3;
                    let mut area = 0.0_f64;
                    for &u in &steps {
                        for &v in &steps {
                            let mut q = p_c;
                            q[ax] += 0.5 * dx;
                            q[a1] += u * dx;
                            q[a2] += v * dx;
                            area += (0.5 + phi_fn(q) * 5.0 / dx).clamp(0.0, 1.0);
                        }
                    }
                    let mut fc_min = f64::INFINITY;
                    for &t in &seg_ts {
                        let mut q = p_c;
                        q[ax] += t * dx;
                        fc_min = fc_min.min(phi_fn(q));
                    }
                    let nbr_phi = |delta: isize| -> f64 {
                        match ax {
                            0 => phi[idx3(wrap(i as isize + delta, nx), j, k, ny, nz)],
                            1 => phi[idx3(i, wrap(j as isize + delta, ny), k, ny, nz)],
                            _ => phi[idx3(i, j, wrap(k as isize + delta, nz), ny, nz)],
                        }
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
                        (area / 25.0) as f32
                    };
                }
                out[id] = ops;
            }
        }
    }
    out
}

/// Builds a symmetric stretched 1D axis matching `stretched_grid.make_stretched_axis`
/// with explicit `(lo_target, hi_target)` bounds.
fn make_symmetric_stretched_axis(
    n_total: usize,
    fine_lo: f64,
    fine_hi: f64,
    h_fine: f64,
    lo_target: f64,
    hi_target: f64,
    max_ratio: f64,
) -> (Vec<f64>, Vec<f64>) {
    let n_fine = ((fine_hi - fine_lo) / h_fine).round().max(1.0) as usize;
    let dx_c = (fine_hi - fine_lo) / (n_fine as f64);
    let n_out = n_total - n_fine;
    let n_lo = n_out / 2;
    let n_hi = n_out - n_lo;

    let stretch_widths = |n: usize, span: f64| -> Vec<f64> {
        if n == 0 {
            return Vec::new();
        }
        let mut lo_r = 1.0_f64;
        let mut hi_r = max_ratio;
        for _ in 0..80 {
            let mid = 0.5 * (lo_r + hi_r);
            let sum: f64 = (1..=n).map(|m| dx_c * mid.powi(m as i32)).sum();
            if sum < span {
                lo_r = mid;
            } else {
                hi_r = mid;
            }
        }
        let r = 0.5 * (lo_r + hi_r);
        let mut ws: Vec<f64> = (1..=n).map(|m| dx_c * r.powi(m as i32)).collect();
        let s: f64 = ws.iter().sum();
        let sc = span / s;
        for w in &mut ws {
            *w *= sc;
        }
        ws
    };

    let mut w_lo = stretch_widths(n_lo, fine_lo - lo_target);
    w_lo.reverse();
    let w_hi = stretch_widths(n_hi, hi_target - fine_hi);
    let mut ws = Vec::with_capacity(n_total);
    ws.extend_from_slice(&w_lo);
    ws.extend(std::iter::repeat_n(dx_c, n_fine));
    ws.extend_from_slice(&w_hi);

    let mut cs = Vec::with_capacity(n_total);
    let mut cur = lo_target;
    for &w in &ws {
        cs.push(cur + 0.5 * w);
        cur += w;
    }
    (cs, ws)
}

// ============================================================================
// 1. Implicit Virtual Added-Mass FSI Fixed-Point Convergence & Zero Bias
// ============================================================================

#[test]
fn test_implicit_fsi_fixed_point_convergence_and_zero_bias() {
    for (mass, a_true, av_strip) in [(100.0_f64, 120.0, 140.0), (50.0, 125.0, 160.0)] {
        let f_ext = 420.0_f64;
        let a_exact = f_ext / (mass + a_true);
        let mut a_k = 0.0_f64;
        for it in 0..12 {
            let f_net = f_ext - a_true * a_k;
            let a_n = (f_net + av_strip * a_k) / (mass + av_strip);
            let rmax = (a_n - a_k).abs() / (a_n.abs() + 0.1);
            a_k = a_n;
            if it >= 1 && rmax < 1.0e-6 {
                break;
            }
        }
        assert!(
            a_k.is_finite() && (a_k - a_exact).abs() / a_exact.abs() < 1.0e-5,
            "Bias detected: {a_k} vs {a_exact}"
        );

        let mut a_k2 = 0.0_f64;
        for _ in 0..20 {
            let f_net = f_ext - a_true * a_k2;
            a_k2 = (f_net + (2.0 * av_strip) * a_k2) / (mass + 2.0 * av_strip);
        }
        assert!(
            a_k2.is_finite() && (a_k2 - a_exact).abs() / a_exact.abs() < 1.0e-5,
            "Bias detected with 2x Av: {a_k2} vs {a_exact}"
        );
    }
}

// ============================================================================
// 2. Uniform & 2.4:1 Stretched CAD-Brick 3x3x3 Chi Quadrature, Buoyancy & Symmetry
// ============================================================================

#[test]
fn test_cad_chi_quadrature_uniform_and_stretched() {
    let rt = Runtime::new(Backend::Cpu).expect("CPU runtime");
    let sk_k = SeakeepingKernels::new(&rt).expect("SeakeepingKernels");
    let (l, b, t, f) = (3.0_f64, 0.60, 0.1875, 0.1875);
    let v_exact = (4.0 / 9.0) * l * b * t;
    let bk = build_wigley_brick(l, b, t, f);
    let hull_dims = [l as f32, b as f32, t as f32, f as f32, 0.0];

    // --- T1: Uniform spacing Wigley IV brick ---
    let dx = 0.05_f64;
    let (nx, ny, nz) = (72usize, 24usize, 16usize);
    let mut cells = Vec::with_capacity(nx * ny * nz);
    for i in 0..nx {
        let x = ((i as f64) - 0.5 * ((nx - 1) as f64)) * dx;
        for j in 0..ny {
            let y = ((j as f64) - 0.5 * ((ny - 1) as f64)) * dx;
            for k in 0..nz {
                let z = ((k as f64) - 7.5) * dx;
                let alpha = ((0.0 - (z - 0.5 * dx)) / dx).clamp(0.0, 1.0) as f32;
                let bc = if k + 1 == nz {
                    -2.0_f32
                } else if i == 0 || i + 1 == nx || j == 0 || j + 1 == ny || k == 0 {
                    -1.25_f32
                } else {
                    0.0_f32
                };
                cells.push(make_sk_scell(
                    alpha,
                    0.0,
                    bc,
                    [x as f32, y as f32, z as f32],
                    [0.0; 3],
                    [dx as f32; 3],
                ));
            }
        }
    }

    let cfg0 = make_default_cfg(
        0.002, dx, 0.0, 0.0, 2.0, 4.4, 0.0, 0.6, hull_dims, 0.60 * dx, [0.0; 3], 0.0, 0.0,
    );
    let out0 = eval_sk0_brick(&rt, &sk_k, &cells, &bk, cfg0);
    assert_all_cells_finite_and_bounded(&out0, "T1_upright");

    let mut v_quad = 0.0_f64;
    let mut v_smooth = 0.0_f64;
    let mut sym_phi_0 = 0.0_f32;
    let mut sym_chi_0 = 0.0_f32;
    let mut max_chi_0 = 0.0_f32;
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                let id = idx3(i, j, k, ny, nz);
                let id_m = idx3(i, ny - 1 - j, k, ny, nz);
                let c = &out0[id];
                let cm = &out0[id_m];
                sym_phi_0 = max_or_nan_f32(sym_phi_0, (c._1._1._2.re - cm._1._1._2.re).abs());
                sym_chi_0 = max_or_nan_f32(sym_chi_0, (c._1._1._2.im - cm._1._1._2.im).abs());
                max_chi_0 = max_or_nan_f32(max_chi_0, c._1._1._2.im);
                if (c._1._2._1.z as f64) < 0.0 {
                    let fl = if c._1._1._1._2 > -1.125 { 1.0 } else { 0.0 };
                    v_quad += (c._1._1._2.im as f64) * dx.powi(3);
                    v_smooth += smoothstep_chi(c._1._1._2.re as f64, 0.60 * dx) * fl * dx.powi(3);
                }
            }
        }
    }
    let err_quad = (v_quad - v_exact) / v_exact;
    let err_smooth = (v_smooth - v_exact) / v_exact;
    let (_, force0, _) = eval_sk6(&rt, &sk_k, &out0, [nx, ny, nz], cfg0);
    let fz_exact = RHO_W * GRAV * v_exact;
    let err_buoy = (force0[2] - fz_exact) / fz_exact;

    // Pitched 3.5 deg symmetry & non-triviality check
    let cfg_p = make_default_cfg(
        0.002,
        dx,
        0.0,
        0.0,
        2.0,
        4.4,
        0.0,
        0.6,
        hull_dims,
        0.60 * dx,
        [0.0; 3],
        3.5_f64.to_radians(),
        0.0,
    );
    let out_p = eval_sk0_brick(&rt, &sk_k, &cells, &bk, cfg_p);
    assert_all_cells_finite_and_bounded(&out_p, "T1_pitched");
    let mut sym_chi_p = 0.0_f32;
    let mut max_chi_p = 0.0_f32;
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                let id = idx3(i, j, k, ny, nz);
                let id_m = idx3(i, ny - 1 - j, k, ny, nz);
                sym_chi_p =
                    max_or_nan_f32(sym_chi_p, (out_p[id]._1._1._2.im - out_p[id_m]._1._1._2.im).abs());
                max_chi_p = max_or_nan_f32(max_chi_p, out_p[id]._1._1._2.im);
            }
        }
    }
    assert!(max_chi_0 > 0.5 && max_chi_p > 0.5, "T1 expected non-trivial chi");
    assert!(
        err_quad.is_finite() && err_quad.abs() < 0.006,
        "T1 volume err={:.2}%",
        err_quad * 100.0
    );
    assert!(
        err_smooth.is_finite() && err_quad.abs() < 0.5 * err_smooth.abs(),
        "T1 expected >=2x bias reduction: {err_quad} vs {err_smooth}"
    );
    assert!(
        err_buoy.is_finite() && err_buoy.abs() < 0.01,
        "T1 buoyancy err={:.2}%",
        err_buoy * 100.0
    );
    assert_eq!(sym_phi_0, 0.0, "T1 upright phi symmetry broken");
    assert_eq!(sym_chi_0, 0.0, "T1 upright chi symmetry broken");
    assert_eq!(sym_chi_p, 0.0, "T1 pitched chi symmetry broken");

    // --- T2: 2.4:1 Stretched Wigley IV brick (symmetric x in [-2.1, +2.1]) ---
    let (cx, wx) = make_symmetric_stretched_axis(64, -1.6, 1.6, 0.06, -2.1, 2.1, 1.18);
    let ey_pos = [
        0.0, 0.04, 0.08, 0.12, 0.16, 0.20, 0.24, 0.28, 0.32, 0.37, 0.43, 0.51, 0.61, 0.74, 0.90,
    ];
    let mut cy = Vec::with_capacity(2 * (ey_pos.len() - 1));
    let mut wy = Vec::with_capacity(2 * (ey_pos.len() - 1));
    for w in ey_pos.windows(2).rev() {
        cy.push(-0.5 * (w[0] + w[1]));
        wy.push(w[1] - w[0]);
    }
    for w in ey_pos.windows(2) {
        cy.push(0.5 * (w[0] + w[1]));
        wy.push(w[1] - w[0]);
    }
    let ez_pos = [
        0.0, 0.025, 0.05, 0.075, 0.10, 0.125, 0.15, 0.175, 0.20, 0.23, 0.27, 0.32, 0.38, 0.46,
    ];
    let mut cz = Vec::with_capacity(2 * (ez_pos.len() - 1));
    let mut wz = Vec::with_capacity(2 * (ez_pos.len() - 1));
    for w in ez_pos.windows(2).rev() {
        cz.push(-0.5 * (w[0] + w[1]));
        wz.push(w[1] - w[0]);
    }
    for w in ez_pos.windows(2) {
        cz.push(0.5 * (w[0] + w[1]));
        wz.push(w[1] - w[0]);
    }
    let (nx2, ny2, nz2) = (cx.len(), cy.len(), cz.len());
    let dx_ref = wz.iter().copied().fold(f64::INFINITY, f64::min);
    let mut st2 = Vec::with_capacity(nx2 * ny2 * nz2);
    for i in 0..nx2 {
        for j in 0..ny2 {
            for k in 0..nz2 {
                let bc = if k + 1 == nz2 {
                    -2.0_f32
                } else if i == 0 || i + 1 == nx2 || j == 0 || j + 1 == ny2 || k == 0 {
                    -1.25_f32
                } else {
                    0.0_f32
                };
                let alpha = if cz[k] < 0.0 { 1.0_f32 } else { 0.0_f32 };
                let mut c = make_sk_scell(
                    alpha,
                    0.0,
                    bc,
                    [cx[i] as f32, cy[j] as f32, cz[k] as f32],
                    [0.0; 3],
                    [wx[i] as f32, wy[j] as f32, wz[k] as f32],
                );
                c._1._1._2.re = 1.0;
                st2.push(c);
            }
        }
    }
    let cfg2 = make_default_cfg(
        0.002,
        dx_ref,
        0.0,
        0.0,
        2.0,
        4.4,
        0.0,
        0.6,
        hull_dims,
        0.60 * dx_ref,
        [0.0; 3],
        0.0,
        0.0,
    );
    let out2 = eval_sk0_brick(&rt, &sk_k, &st2, &bk, cfg2);
    assert_all_cells_finite_and_bounded(&out2, "T2_stretched");

    let mut v_quad2 = 0.0_f64;
    let mut sym_phi2 = 0.0_f32;
    let mut sym_chi2 = 0.0_f32;
    let mut sym_ox = 0.0_f32;
    let mut sym_oy = 0.0_f32;
    let mut sym_oz = 0.0_f32;
    for i in 0..nx2 {
        for j in 0..ny2 {
            for k in 0..nz2 {
                let id = idx3(i, j, k, ny2, nz2);
                let id_m = idx3(i, ny2 - 1 - j, k, ny2, nz2);
                let c = &out2[id];
                let cm = &out2[id_m];
                sym_phi2 = max_or_nan_f32(sym_phi2, (c._1._1._2.re - cm._1._1._2.re).abs());
                sym_chi2 = max_or_nan_f32(sym_chi2, (c._1._1._2.im - cm._1._1._2.im).abs());
                sym_ox = max_or_nan_f32(sym_ox, (c._1._2._2._2._2.x - cm._1._2._2._2._2.x).abs());
                sym_oz = max_or_nan_f32(sym_oz, (c._1._2._2._2._2.z - cm._1._2._2._2._2.z).abs());
                if j + 1 < ny2 {
                    let id_ym = idx3(i, ny2 - 2 - j, k, ny2, nz2);
                    sym_oy = max_or_nan_f32(
                        sym_oy,
                        (c._1._2._2._2._2.y - out2[id_ym]._1._2._2._2._2.y).abs(),
                    );
                }
                if cz[k] < 0.0 {
                    v_quad2 += (c._1._1._2.im as f64) * wx[i] * wy[j] * wz[k];
                }
            }
        }
    }
    let err_quad2 = (v_quad2 - v_exact) / v_exact;
    assert!(
        err_quad2.is_finite() && err_quad2.abs() < 0.006,
        "T2 stretched vol err={:.2}%",
        err_quad2 * 100.0
    );
    assert_eq!(sym_phi2, 0.0, "T2 phi symmetry broken");
    assert_eq!(sym_chi2, 0.0, "T2 chi symmetry broken");
    let sym_open = max_or_nan_f32(max_or_nan_f32(sym_ox, sym_oy), sym_oz);
    assert!(
        sym_open.is_finite() && sym_open < 1.0e-5,
        "T2 open symmetry broken: ({sym_ox}, {sym_oy}, {sym_oz})"
    );
}

// ============================================================================
// 3. P1-6 Cut-Cell Advection Speed Parity (chi=0.5 vs chi=0.0) & sk6 waterVol
// ============================================================================

#[test]
fn test_p1_6_cutcell_advection_speed_and_sk6_vol() {
    let rt = Runtime::new(Backend::Cpu).expect("CPU runtime");
    let sk_k = SeakeepingKernels::new(&rt).expect("SeakeepingKernels");
    let (nx, ny, nz) = (32usize, 3usize, 3usize);
    let dims = [nx, ny, nz];
    let (dx, dt, u0, steps) = (0.05_f64, 0.004_f64, 1.0_f64, 25usize);
    let expected_dx = u0 * (steps as f64) * dt;
    let hull_dims = [0.30_f32, 0.12, 0.06, 0.05, 0.0];
    let cfg = make_default_cfg(
        dt, dx, u0, 0.0, 2.0, 4.4, 0.0, 0.40, hull_dims, 0.85 * dx, [0.0, 0.0, 50.0], 0.0, 0.0,
    );
    let sea = SkSea::default();
    let d_sk = pack_sk_dims(dims);

    let mut shifts = [0.0_f64; 2];
    for (ci, chi_val) in [0.0_f32, 0.5_f32].into_iter().enumerate() {
        let mut cells = Vec::with_capacity(nx * ny * nz);
        for i in 0..nx {
            let x = ((i as f64) + 0.5) * dx;
            for j in 0..ny {
                let y = ((j as f64) + 0.5) * dx;
                for _k in 0..nz {
                    let alpha = if (6..14).contains(&i) { 1.0_f32 } else { 0.0_f32 };
                    let mut c = make_sk_scell(
                        alpha,
                        1.0e-5,
                        0.0,
                        [x as f32, y as f32, 0.0],
                        [u0 as f32, 0.0, 0.0],
                        [dx as f32; 3],
                    );
                    c._1._1._2.re = if chi_val > 0.0 { 0.0 } else { (10.0 * dx) as f32 };
                    c._1._1._2.im = chi_val;
                    let op = 1.0 - chi_val;
                    c._1._2._2._2._2 = sk::Vec3 { x: op, y: op, z: op };
                    cells.push(c);
                }
            }
        }

        let mut bgrid = rt.buffer_from_slice(&cells).expect("upload");
        for _ in 0..steps {
            bgrid = sk_k
                .sk5_stretched_vof_vel_step(&bgrid, d_sk, cfg, sea)
                .expect("sk5");
        }
        let st = bgrid.to_vec();
        assert_all_cells_finite_and_bounded(&st, "p1_6_advect");

        let xcm = |arr: &[SkSCell]| -> f64 {
            let mut num = 0.0_f64;
            let mut den = 0.0_f64;
            for c in arr {
                let chi = c._1._1._2.im as f64;
                let w = (1.0 - chi).max(0.10) * (c._1._1._1._1.re as f64);
                num += (c._1._2._1.x as f64) * w;
                den += w;
            }
            assert!(den.is_finite() && den > 0.0, "non-positive xcm denominator {den}");
            num / den
        };
        let dx_cm = xcm(&st) - xcm(&cells);
        let speed_ratio = dx_cm / expected_dx;
        let vol0 = open_water_vol(&cells, dx);
        let vol1 = open_water_vol(&st, dx);
        assert!(vol0.is_finite() && vol0 > 0.0 && vol1.is_finite() && vol1 > 0.0);
        assert!(
            ((vol1 - vol0) / vol0).abs() <= 1.0e-5,
            "volume drift exceeded 1e-5 for chi={chi_val}"
        );
        let (sk6_vol, _, _) = eval_sk6(&rt, &sk_k, &st, dims, cfg);
        assert!(
            sk6_vol.is_finite() && (sk6_vol - vol1).abs() / vol1 <= 1.0e-5,
            "sk6 waterVol={sk6_vol} != open_water_vol={vol1}"
        );
        assert!(
            speed_ratio.is_finite() && (speed_ratio - 1.0).abs() <= 0.02,
            "speed_ratio={speed_ratio} != 1.0 for chi={chi_val}"
        );
        shifts[ci] = dx_cm;
    }
    assert!(
        (shifts[1] - shifts[0]).abs() / expected_dx <= 0.02,
        "cut-cell vs pure-fluid advection mismatch"
    );
}

// ============================================================================
// 4. P1-6 Cut-Cell Volume Conservation (Fixed Hull, Dam, Piston, Moving Pose)
// ============================================================================

#[test]
fn test_p1_6_cutcell_hull_conservation() {
    let rt = Runtime::new(Backend::Cpu).expect("CPU runtime");
    let sk_k = SeakeepingKernels::new(&rt).expect("SeakeepingKernels");
    let (nx, ny, nz) = (12usize, 6usize, 8usize);
    let dims = [nx, ny, nz];
    let (dx, dt) = (0.05_f64, 0.004_f64);
    let (l_h, b_h, t_h, f_h) = (0.30_f64, 0.12, 0.06, 0.05);
    let hull_dims = [l_h as f32, b_h as f32, t_h as f32, f_h as f32, 0.0];

    let bk = build_two_level_brick(
        |x, y, z| analytic_wigley_phi_body(x, y, z, l_h, b_h, t_h, f_h),
        [25, 13, 13],
        [-0.55 * l_h, 0.0, -1.30 * t_h],
        [
            1.10 * l_h / 24.0,
            0.65 * b_h / 12.0,
            (1.30 * t_h + 1.30 * f_h) / 12.0,
        ],
        [9, 5, 5],
        [-0.80 * l_h, 0.0, -2.0 * t_h],
        [
            1.60 * l_h / 8.0,
            1.20 * b_h / 4.0,
            (2.0 * t_h + 2.0 * f_h) / 4.0,
        ],
        4,
        0.06,
        1,
        0.0,
    );

    let make_init_cells = |dam: bool| -> Vec<SkSCell> {
        let z_surf =
            0.5 * ((-0.5 * (nz as f64) + 3.5) * dx + (-0.5 * (nz as f64) + 4.5) * dx);
        let mut cells = Vec::with_capacity(nx * ny * nz);
        for i in 0..nx {
            let x = (-0.5 * (nx as f64) + (i as f64) + 0.5) * dx;
            for j in 0..ny {
                let y = (-0.5 * (ny as f64) + (j as f64) + 0.5) * dx;
                for k in 0..nz {
                    let z = (-0.5 * (nz as f64) + (k as f64) + 0.5) * dx;
                    let bc = if k + 1 == nz {
                        -2.0_f32
                    } else if k == 0 || (dam && (i == 0 || i + 1 == nx || j == 0 || j + 1 == ny)) {
                        -1.25_f32
                    } else {
                        0.0_f32
                    };
                    let fl = if bc > -1.125 { 1.0_f64 } else { 0.0_f64 };
                    let alpha = if dam {
                        if x <= 0.02 && k <= 4 { fl } else { 0.0 }
                    } else if k <= 3 {
                        fl
                    } else {
                        0.0
                    };
                    let prgh0 = if dam {
                        DRHO * alpha * GRAV * z * fl
                    } else if k <= 3 {
                        DRHO * GRAV * z_surf * fl
                    } else {
                        0.0
                    };
                    let mut c = make_sk_scell(
                        alpha as f32,
                        (1.0e-5 * fl) as f32,
                        bc,
                        [x as f32, y as f32, z as f32],
                        [0.0; 3],
                        [dx as f32; 3],
                    );
                    c._1._1._2.re = 1.0;
                    c._1._2._2._2._1.x = prgh0 as f32;
                    c._1._2._2._2._1.y = prgh0 as f32;
                    cells.push(c);
                }
            }
        }
        cells
    };

    // 4a. Fixed-hull rest (15 steps, drift <= 1e-5, max|u| <= 1e-4)
    let cfg_rest = make_default_cfg(
        dt, dx, 0.0, 0.0, 2.0, 4.4, 0.0, 0.40, hull_dims, 0.85 * dx, [0.0; 3], 0.0, 0.0,
    );
    let c_rest = eval_sk0_brick(&rt, &sk_k, &make_init_cells(false), &bk, cfg_rest);
    let s1 = step_pcg_pipeline(&rt, &sk_k, &c_rest, dims, cfg_rest, 1);
    let s15 = step_pcg_pipeline(&rt, &sk_k, &c_rest, dims, cfg_rest, 15);
    assert_all_cells_finite_and_bounded(&s1, "fixed_hull_rest_s1");
    assert_all_cells_finite_and_bounded(&s15, "fixed_hull_rest_s15");
    let v1 = open_water_vol(&s1, dx);
    let v15 = open_water_vol(&s15, dx);
    assert!(v1.is_finite() && v1 > 0.0 && v15.is_finite() && v15 > 0.0);
    assert!(((v15 - v1) / v1).abs() <= 1.0e-5, "fixed_hull_rest drift");
    let u_rest = s15
        .iter()
        .map(|c| {
            let v = c._1._2._2._1;
            max_or_nan_f32(max_or_nan_f32(v.x.abs(), v.y.abs()), v.z.abs())
        })
        .fold(0.0_f32, max_or_nan_f32);
    assert!(u_rest.is_finite() && u_rest <= 1.0e-4, "fixed_hull_rest max|u|={u_rest}");

    // 4b. Fixed-hull dam break (20 steps, drift <= 1e-3)
    let c_dam = eval_sk0_brick(&rt, &sk_k, &make_init_cells(true), &bk, cfg_rest);
    let d1 = step_pcg_pipeline(&rt, &sk_k, &c_dam, dims, cfg_rest, 1);
    let d20 = step_pcg_pipeline(&rt, &sk_k, &c_dam, dims, cfg_rest, 20);
    assert_all_cells_finite_and_bounded(&d1, "fixed_hull_dam_d1");
    assert_all_cells_finite_and_bounded(&d20, "fixed_hull_dam_d20");
    let vd1 = open_water_vol(&d1, dx);
    let vd20 = open_water_vol(&d20, dx);
    assert!(vd1.is_finite() && vd1 > 0.0 && vd20.is_finite() && vd20 > 0.0);
    assert!(((vd20 - vd1) / vd1).abs() <= 1.0e-3, "fixed_hull_dam drift");

    // 4c. Frozen-geometry piston velocity (vz = -0.25 m/s, 15 steps)
    let cfg_pis = make_default_cfg(
        dt, dx, 0.0, 0.0, 2.0, 4.4, 0.0, 0.40, hull_dims, 0.85 * dx, [0.0; 3], 0.0, -0.25,
    );
    let c_pis = eval_sk0_brick(&rt, &sk_k, &make_init_cells(false), &bk, cfg_pis);
    let p1 = step_pcg_pipeline(&rt, &sk_k, &c_pis, dims, cfg_pis, 1);
    let p15 = step_pcg_pipeline(&rt, &sk_k, &c_pis, dims, cfg_pis, 15);
    assert_all_cells_finite_and_bounded(&p1, "frozen_piston_p1");
    assert_all_cells_finite_and_bounded(&p15, "frozen_piston_p15");
    let vp1 = open_water_vol(&p1, dx);
    let vp15 = open_water_vol(&p15, dx);
    assert!(vp1.is_finite() && vp1 > 0.0 && vp15.is_finite() && vp15 > 0.0);
    let a_wp_mini = (2.0 / 3.0) * l_h * b_h;
    let expected_rel = (a_wp_mini * 0.25 * 14.0 * dt) / vp1;
    let rel_pis = (vp15 - vp1) / vp1;
    assert!(
        rel_pis.is_finite() && (rel_pis - expected_rel).abs() <= 1.0e-3,
        "frozen_piston rel={rel_pis:+.4e} vs expected={expected_rel:+.4e}"
    );

    // 4d. True moving-pose heaving hull (20 steps, drift <= 5e-3)
    let mut cur = make_init_cells(false);
    let mut hull_z = 0.0_f64;
    let hull_vz = -0.25_f64;
    let mut v_start = 0.0_f64;
    let mut chi_start = Vec::new();
    for s in 0..20 {
        let cfg_s = make_default_cfg(
            dt,
            dx,
            0.0,
            0.0,
            2.0,
            4.4,
            0.0,
            0.40,
            hull_dims,
            0.85 * dx,
            [0.0, 0.0, hull_z],
            0.0,
            hull_vz,
        );
        cur = eval_sk0_brick(&rt, &sk_k, &cur, &bk, cfg_s);
        cur = step_pcg_pipeline(&rt, &sk_k, &cur, dims, cfg_s, 1);
        assert_all_cells_finite_and_bounded(&cur, "moving_pose");
        if s == 0 {
            v_start = open_water_vol(&cur, dx);
            chi_start = cur.iter().map(|c| c._1._1._2.im).collect();
        }
        hull_z += hull_vz * dt;
    }
    let v_end = open_water_vol(&cur, dx);
    assert!(v_start.is_finite() && v_start > 0.0 && v_end.is_finite() && v_end > 0.0);
    assert!(
        ((v_end - v_start) / v_start).abs() <= 5.0e-3,
        "moving_pose drift={:+.4e}",
        (v_end - v_start) / v_start
    );
    let dchi_max = cur
        .iter()
        .zip(&chi_start)
        .map(|(c, &cs)| (c._1._1._2.im - cs).abs())
        .fold(0.0_f32, max_or_nan_f32);
    assert!(
        dchi_max.is_finite() && dchi_max >= 0.05,
        "expected geometry movement, dchi_max={dchi_max}"
    );
}

// ============================================================================
// 5. P3 Wave Kinematics via stdlib.waves (Shallow, Intermediate, Deep)
// ============================================================================

#[test]
fn test_p3_wave_kinematics() {
    let rt = Runtime::new(Backend::Cpu).expect("CPU runtime");
    let sk_k = SeakeepingKernels::new(&rt).expect("SeakeepingKernels");
    let (nx, ny, nz) = (4usize, 3usize, 4usize);
    let dims = [nx, ny, nz];
    let d_sk = pack_sk_dims(dims);
    let sea = SkSea::default();
    let (dx, dt) = (0.05_f64, 0.004_f64);
    let hull_dims = [0.30_f32, 0.12, 0.06, 0.05, 0.0];

    let eval_wave_cell = |wk: f64, depth: f64, amp: f64, psi: f64, z_pt: f64| -> (f64, f64) {
        let mut cells = Vec::with_capacity(nx * ny * nz);
        for _ in 0..(nx * ny * nz) {
            let mut c = make_sk_scell(
                0.0,
                0.0,
                1.0,
                [0.0, 0.0, z_pt as f32],
                [0.0; 3],
                [dx as f32; 3],
            );
            c._1._1._2.re = 1.0;
            cells.push(c);
        }
        let om0 = (GRAV * wk * (wk * depth).tanh()).sqrt();
        let cfg = make_default_cfg(
            dt,
            dx,
            0.0,
            amp,
            wk,
            om0,
            -psi,
            depth,
            hull_dims,
            0.85 * dx,
            [0.0, 0.0, 20.0],
            0.0,
            0.0,
        );
        let bgrid = rt.buffer_from_slice(&cells).expect("upload");
        let out3 = sk_k
            .sk3_stretched_prgh_rhs_init(&bgrid, d_sk, cfg, sea)
            .expect("sk3")
            .to_vec();
        let out5 = sk_k
            .sk5_stretched_vof_vel_step(&bgrid, d_sk, cfg, sea)
            .expect("sk5")
            .to_vec();
        let id = idx3(1, 1, 1, ny, nz);
        (
            out3[id]._1._2._2._2._1.x as f64,
            out5[id]._1._1._1._1.re as f64,
        )
    };

    // Shallow water: kh = 0.001
    let (h_sh, amp_sh) = (0.40_f64, 1.0e-5);
    let k_sh = 0.001 / h_sh;
    let (p_sh, a_sh) = eval_wave_cell(k_sh, h_sh, amp_sh, 0.0, -0.10);
    assert!(a_sh.is_finite() && (a_sh - 1.0).abs() < 1.0e-6);
    let kh = k_sh * h_sh;
    let c2_sh = kh.cosh() * (2.0 + (2.0 * kh).cosh()) / (4.0 * kh.sinh().powi(3));
    let eta_sh = amp_sh + c2_sh * k_sh * amp_sh * amp_sh;
    let ch_pr_got = p_sh / (RHO_W * GRAV * eta_sh);
    let ch_pr_ex = (k_sh * (-0.10 - eta_sh + h_sh)).cosh() / kh.cosh();
    assert!(
        ch_pr_got.is_finite() && (ch_pr_got - ch_pr_ex).abs() <= 1.0e-4,
        "shallow waveChPr mismatch"
    );

    // Intermediate depth: kh = 1.0
    let (h_int, amp_int) = (0.40_f64, 0.03);
    let k_int = 1.0 / h_int;
    let c2_int = 1.0_f64.cosh() * (2.0 + 2.0_f64.cosh()) / (4.0 * 1.0_f64.sinh().powi(3));
    let eta_int_ex = amp_int + c2_int * k_int * amp_int * amp_int;
    let (_, a_int) = eval_wave_cell(k_int, h_int, amp_int, 0.0, 0.03);
    let eta_int_got = 0.03 + (a_int - 0.5) * dx;
    assert!(
        eta_int_got.is_finite() && (eta_int_got - eta_int_ex).abs() <= 1.0e-5,
        "intermediate Stokes 2nd-order mismatch"
    );

    // Deep water: kh = 10.0
    let (h_dp, amp_dp) = (0.40_f64, 0.01);
    let k_dp = 10.0 / h_dp;
    let eta_dp_ex = amp_dp + 0.5 * k_dp * amp_dp * amp_dp;
    let (_, a_dp) = eval_wave_cell(k_dp, h_dp, amp_dp, 0.0, 0.01);
    let eta_dp_got = 0.01 + (a_dp - 0.5) * dx;
    assert!(
        eta_dp_got.is_finite() && (eta_dp_got - eta_dp_ex).abs() <= 1.0e-5,
        "deep Stokes 2nd-order mismatch"
    );
}

// ============================================================================
// 6 & 7. P1-3/P1-4 SST 833:1 Shear Stability & P1-2 CFL Velocity Cap
// ============================================================================

#[test]
fn test_sst_shear_stability_and_sk5_cfl_cap() {
    let rt = Runtime::new(Backend::Cpu).expect("CPU runtime");
    let sk_k = SeakeepingKernels::new(&rt).expect("SeakeepingKernels");
    let sea = SkSea::default();
    let hull_dims = [0.30_f32, 0.12, 0.06, 0.05, 0.0];

    // 6. 833:1 air-water shear explicit stability over 30 steps
    let dims4 = [6usize, 6, 6];
    let d4 = pack_sk_dims(dims4);
    let n4 = 6 * 6 * 6;
    for (dx, dt) in [(0.04_f64, 0.002), (0.04, 0.008), (0.02, 0.002)] {
        let mut cells = Vec::with_capacity(n4);
        for i in 0..6 {
            for j in 0..6 {
                for k in 0..6 {
                    let alpha = if k < 3 { 1.0_f32 } else { 0.0_f32 };
                    let u = if k < 3 { 1.0_f32 } else { -1.0_f32 };
                    let mut c = make_sk_scell(
                        alpha,
                        1.0,
                        0.0,
                        [
                            ((i as f64 + 0.5) * dx) as f32,
                            ((j as f64 + 0.5) * dx) as f32,
                            ((k as f64 + 0.5) * dx) as f32,
                        ],
                        [u, 0.0, 0.0],
                        [dx as f32; 3],
                    );
                    c._1._1._2.re = 1.0;
                    cells.push(c);
                }
            }
        }
        let cfg = make_default_cfg(
            dt, dx, 0.0, 0.0, 2.0, 4.4, 0.0, 0.40, hull_dims, 0.85 * dx, [0.0, 0.0, 50.0], 0.0, 0.0,
        );
        let mut bgrid = rt.buffer_from_slice(&cells).expect("upload");
        let mut bkw = rt.alloc_zeroed::<sk::Complex>(n4).expect("alloc kw");
        for _ in 0..30 {
            let (g2, kw2) = sk_k
                .sk2_stretched_mom_sst_hybrid_predict(&bgrid, &bkw, d4, cfg, sea)
                .expect("sk2");
            bgrid = g2;
            bkw = kw2;
        }
        let st = bgrid.to_vec();
        let kw_vec = bkw.to_vec();
        assert_all_cells_finite_and_bounded(&st, "sst_shear");
        assert!(
            kw_vec.iter().all(|c| c.re.is_finite() && c.im.is_finite()),
            "non-finite SST (k, omega) field"
        );
        let umax = st
            .iter()
            .map(|c| {
                let v = c._1._2._2._1;
                max_or_nan_f64(
                    max_or_nan_f64((v.x as f64).abs(), (v.y as f64).abs()),
                    (v.z as f64).abs(),
                )
            })
            .fold(0.0_f64, max_or_nan_f64);
        let max_nut = st
            .iter()
            .map(|c| c._1._1._1._1.im as f64)
            .fold(0.0_f64, max_or_nan_f64);
        let nu_w_cap = (0.08 * dx * dx / dt - MU_W / RHO_W).max(0.0);
        assert!(umax.is_finite() && umax <= 1.05, "shear instability max|u|={umax}");
        assert!(
            max_nut.is_finite() && max_nut <= nu_w_cap * 1.001 + 1.0e-6,
            "nuT={max_nut} > cap={nu_w_cap}"
        );
    }

    // 7. sk5 CFL-derived velocity ceiling uCap = 2.5 * dx / dt
    let dims5 = [6usize, 4, 4];
    let d5 = pack_sk_dims(dims5);
    let (dx, dt) = (0.10_f64, 0.002_f64);
    let u_cap = 2.5 * dx / dt;
    let cfg5 = make_default_cfg(
        dt, dx, 12.0, 0.0, 2.0, 4.4, 0.0, 0.40, hull_dims, 0.85 * dx, [0.0, 0.0, 50.0], 0.0, 0.0,
    );
    for (u_in, u_ex) in [(12.0_f64, 12.0), (100.0, 100.0), (500.0, u_cap)] {
        let mut cells = Vec::with_capacity(6 * 4 * 4);
        for i in 0..6 {
            for j in 0..4 {
                for _k in 0..4 {
                    let mut c = make_sk_scell(
                        1.0,
                        1.0e-5,
                        0.0,
                        [
                            ((i as f64 + 0.5) * dx) as f32,
                            ((j as f64 + 0.5) * dx) as f32,
                            0.0,
                        ],
                        [u_in as f32, 0.0, 0.0],
                        [dx as f32; 3],
                    );
                    c._1._1._2.re = 1.0;
                    cells.push(c);
                }
            }
        }
        let bgrid = rt.buffer_from_slice(&cells).expect("upload");
        let out = sk_k
            .sk5_stretched_vof_vel_step(&bgrid, d5, cfg5, sea)
            .expect("sk5")
            .to_vec();
        assert_all_cells_finite_and_bounded(&out, "sk5_cfl_cap");
        let u_got = out[idx3(3, 2, 2, 4, 4)]._1._2._2._1.x as f64;
        assert!(
            u_got.is_finite() && (u_got - u_ex).abs() <= 1.0e-4,
            "u_in={u_in}: got {u_got}, expected {u_ex}"
        );
    }
}

// ============================================================================
// 8. Tank-Wall Contact Forces & Moments (Box Against Walls + Grounded Wigley)
// ============================================================================

#[test]
fn test_tank_wall_contact_forces_and_moments() {
    let rt = Runtime::new(Backend::Cpu).expect("CPU runtime");
    let sk_k = SeakeepingKernels::new(&rt).expect("SeakeepingKernels");

    // 8a. Submerged box touching every tank wall (with exact 5x5 linear-ramp sdf_face_openings)
    let dims = [24usize, 20, 24];
    let [nx, ny, nz] = dims;
    let dx = 0.05_f64;
    let far = 99.0_f64;
    let origin = [-0.6_f64, -0.5, -1.0];
    let cg = [0.03_f64, -0.02, -0.41];
    let hull_dims = [0.30_f32, 0.12, 0.06, 0.05, 0.0];
    let cfg = make_default_cfg(
        0.004, dx, 0.0, 0.0, 2.0, 4.4, 0.0, 0.40, hull_dims, 0.65 * dx, cg, 0.0, 0.0,
    );
    let f_tol = 0.03 * RHO_W * GRAV * (8.0 * dx).powi(3);
    let cases: &[(&str, [f64; 3], [f64; 3], &[f64])] = &[
        ("free", [8.0, 6.0, 6.0], [16.0, 14.0, 14.0], &[0.0, 0.05, 0.3]),
        ("low side wall", [8.0, -far, 6.0], [16.0, 9.0, 14.0], &[0.0, 0.05, 0.3]),
        ("high side wall", [8.0, 11.0, 6.0], [16.0, far, 14.0], &[0.0, 0.05, 0.3]),
        ("floor", [8.0, 6.0, -far], [16.0, 14.0, 9.0], &[0.0, 0.05, 0.3]),
        ("floor, piercing", [8.0, 6.0, -far], [16.0, 14.0, far], &[0.0, 0.05, 0.3]),
        ("floor + side", [8.0, -far, -far], [16.0, 9.0, 9.0], &[0.0, 0.05, 0.3]),
        ("floor, flush", [8.0, 6.0, 1.0], [16.0, 14.0, 9.0], &[0.0]),
    ];

    for &(name, lo_c, hi_c, shifts) in cases {
        for &shift in shifts {
            let mut lo = [0.0_f64; 3];
            let mut hi = [0.0_f64; 3];
            for a in 0..3 {
                lo[a] = if lo_c[a].abs() == far {
                    lo_c[a]
                } else {
                    origin[a] + (lo_c[a] + shift) * dx
                };
                hi[a] = if hi_c[a].abs() == far {
                    hi_c[a]
                } else {
                    origin[a] + (hi_c[a] + shift) * dx
                };
            }
            let phi_fn = |p: [f64; 3]| box_phi(p, lo, hi);
            let openings = sdf_face_openings_5x5(&phi_fn, dims, origin, dx);

            for p0 in [0.0_f64, 2000.0] {
                let mut cells = still_water_cells(dims, dx, origin, p0);
                for i in 0..nx {
                    let x = origin[0] + (i as f64 + 0.5) * dx;
                    for j in 0..ny {
                        let y = origin[1] + (j as f64 + 0.5) * dx;
                        for k in 0..nz {
                            let z = origin[2] + (k as f64 + 0.5) * dx;
                            let id = idx3(i, j, k, ny, nz);
                            let fl = if cells[id]._1._1._1._2 > -1.125 {
                                1.0
                            } else {
                                0.0
                            };
                            let phi = phi_fn([x, y, z]);
                            cells[id]._1._1._2.re = phi as f32;
                            cells[id]._1._1._2.im = (smoothstep_chi(phi, 0.65 * dx) * fl) as f32;
                            let op = openings[id];
                            cells[id]._1._2._2._2._2 = sk::Vec3 {
                                x: op[0],
                                y: op[1],
                                z: op[2],
                            };
                            if phi <= -0.45 * dx {
                                cells[id]._1._2._2._2._1.x = 0.0;
                                cells[id]._1._2._2._2._1.y = 0.0;
                            }
                        }
                    }
                }
                let (_, force, moment) = eval_sk6(&rt, &sk_k, &cells, dims, cfg);

                let w0 = [origin[0] + dx, origin[1] + dx, origin[2] + dx];
                let w1 = [
                    origin[0] + ((nx - 1) as f64) * dx,
                    origin[1] + ((ny - 1) as f64) * dx,
                    origin[2] + ((nz - 1) as f64) * dx,
                ];
                let a = [lo[0].max(w0[0]), lo[1].max(w0[1]), lo[2].max(w0[2])];
                let b = [hi[0].min(w1[0]), hi[1].min(w1[1]), hi[2].min(w1[2])];
                let n_s = 4000usize;
                let mut f_ex = [0.0_f64; 3];
                let mut m_ex = [0.0_f64; 3];
                for ax in 0..3 {
                    for (side, end, sign) in [(a, lo, 1.0_f64), (b, hi, -1.0_f64)] {
                        if end[ax].abs() == far
                            || (ax == 2 && sign > 0.0 && end[2] <= w0[2] + 1.0e-9)
                        {
                            continue;
                        }
                        let mut face_area = 1.0_f64;
                        for o in 0..3 {
                            if o != ax {
                                face_area *= b[o] - a[o];
                            }
                        }
                        let n_z = if ax == 2 { 1 } else { n_s };
                        let da = face_area / (n_z as f64);
                        for iz in 0..n_z {
                            let zf = if ax == 2 {
                                side[2]
                            } else {
                                a[2] + ((iz as f64 + 0.5) / (n_z as f64)) * (b[2] - a[2])
                            };
                            let mut pos = [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), zf];
                            pos[ax] = side[ax];
                            let mut df = [0.0_f64; 3];
                            df[ax] = sign * da * (RHO_W * GRAV * (-zf).max(0.0) + p0);
                            let r = [pos[0] - cg[0], pos[1] - cg[1], pos[2] - cg[2]];
                            for c in 0..3 {
                                f_ex[c] += df[c];
                            }
                            m_ex[0] += r[1] * df[2] - r[2] * df[1];
                            m_ex[1] += r[2] * df[0] - r[0] * df[2];
                            m_ex[2] += r[0] * df[1] - r[1] * df[0];
                        }
                    }
                }
                let tol = f_tol + 0.03 * p0 * (8.0 * dx).powi(2);
                for c in 0..3 {
                    assert!(
                        force[c].is_finite() && (force[c] - f_ex[c]).abs() < tol,
                        "6a {name} shift={shift} p0={p0}: F[{c}]={} vs {}",
                        force[c],
                        f_ex[c]
                    );
                    assert!(
                        moment[c].is_finite() && (moment[c] - m_ex[c]).abs() < 0.5 * tol,
                        "6a {name} shift={shift} p0={p0}: M[{c}]={} vs {}",
                        moment[c],
                        m_ex[c]
                    );
                }
            }
        }
    }

    // 8b. Wigley hull grounded on tank floor through `sk0_sdf_stretched_two_level_hull`
    let dims_w = [44usize, 24, 20];
    let dx_w = 0.03_f64;
    let (l_w, b_w, t_w, f_w) = (1.0_f64, 0.36, 0.30, 0.40);
    let bk_w = build_two_level_brick(
        |x, y, z| analytic_wigley_phi_body(x, y, z, l_w, b_w, t_w, f_w),
        [49, 25, 25],
        [-0.55 * l_w, 0.0, -1.20 * t_w],
        [
            1.10 * l_w / 48.0,
            0.65 * b_w / 24.0,
            (1.20 * t_w + 1.20 * f_w) / 24.0,
        ],
        [17, 9, 9],
        [-0.80 * l_w, 0.0, -1.60 * t_w],
        [
            1.60 * l_w / 16.0,
            1.20 * b_w / 8.0,
            (1.60 * t_w + 1.60 * f_w) / 8.0,
        ],
        8,
        0.10,
        1,
        0.0,
    );
    let origin_w = [-0.66_f64, -0.36, -0.48];
    let floor = origin_w[2] + dx_w;
    let cells0 = still_water_cells(dims_w, dx_w, origin_w, 0.0);
    let hull_dims_w = [l_w as f32, b_w as f32, t_w as f32, f_w as f32, 0.0];

    for (name, z_cg, pitch) in [
        ("level", -0.20_f64, 0.0_f64),
        ("pitched", -0.20, 0.10),
        ("clear", -0.12, 0.0),
    ] {
        let cg_w = [0.02_f64, 0.0, z_cg];
        let q = euler_zyx_to_quat(0.0, pitch, 0.0);
        let cfg_w = make_default_cfg(
            0.004,
            dx_w,
            0.0,
            0.0,
            2.0,
            4.4,
            0.0,
            0.40,
            hull_dims_w,
            0.65 * dx_w,
            cg_w,
            pitch,
            0.0,
        );
        let out_w = eval_sk0_brick(&rt, &sk_k, &cells0, &bk_w, cfg_w);
        assert_all_cells_finite_and_bounded(&out_w, "6b_hull");
        let (_, force, moment) = eval_sk6(&rt, &sk_k, &out_w, dims_w, cfg_w);

        let h = 0.0125_f64;
        let nz_ref = (-floor / h).round() as usize;
        let mut fz_ex = 0.0_f64;
        let mut my_ex = 0.0_f64;
        let mut contact = 0.0_f64;
        let phi_world = |x: f64, y: f64, z: f64| -> f64 {
            let pb = quat_rotate_inv(q, [x - cg_w[0], y - cg_w[1], z - cg_w[2]]);
            analytic_wigley_phi_body(pb[0], pb[1], pb[2], l_w, b_w, t_w, f_w)
        };
        let mut x = -0.6 + 0.5 * h;
        while x < 0.6 {
            let mut y = -0.24 + 0.5 * h;
            while y < 0.24 {
                let mut col = 0.0_f64;
                for k in 0..nz_ref {
                    if phi_world(x, y, floor + ((k as f64) + 0.5) * h) < 0.0 {
                        col += RHO_W * GRAV * h.powi(3);
                    }
                }
                let dry = if phi_world(x, y, floor) < 0.0 {
                    RHO_W * GRAV * (-floor) * h * h
                } else {
                    0.0
                };
                let dfz = col - dry;
                contact += dry;
                fz_ex += dfz;
                my_ex -= (x - cg_w[0]) * dfz;
                y += h;
            }
            x += h;
        }
        assert!(
            force[2].is_finite() && (force[2] - fz_ex).abs() < 10.0 + 0.1 * contact,
            "6b {name}: Fz={} vs {fz_ex}",
            force[2]
        );
        assert!(
            force[0].is_finite()
                && force[1].is_finite()
                && max_or_nan_f64(force[0].abs(), force[1].abs()) < 10.0,
            "6b {name}: lateral force ({}, {})",
            force[0],
            force[1]
        );
        assert!(
            moment[1].is_finite() && (moment[1] - my_ex).abs() < 5.0,
            "6b {name}: My={} vs {my_ex}",
            moment[1]
        );
    }
}

// ============================================================================
// 9. Curved Hull + Thin (<0.5 dy) Curved Bilge-Keel 5-pt Segment Sealing
// ============================================================================

#[test]
fn test_stretched_curved_bilge_keel_sealing() {
    let rt = Runtime::new(Backend::Cpu).expect("CPU runtime");
    let sk_k = SeakeepingKernels::new(&rt).expect("SeakeepingKernels");
    let (nx, ny, nz) = (24usize, 16usize, 14usize);
    let (cx, wx, _) =
        make_stretched_axis(nx, -0.48, 0.48, 0.06, None, None, 1.14, None).expect("cx");
    let (cy, wy, _) =
        make_stretched_axis(ny, -0.20, 0.20, 0.05, None, None, 1.14, Some(0.0)).expect("cy");
    let (cz, wz, _) =
        make_stretched_axis(nz, -0.20, 0.06, 0.035, None, None, 1.14, Some(0.0)).expect("cz");
    let dx_ref = (wx.iter().copied().fold(f64::INFINITY, f64::min)
        * wy.iter().copied().fold(f64::INFINITY, f64::min)
        * wz.iter().copied().fold(f64::INFINITY, f64::min))
    .cbrt();

    let (l_h, b_h, t_h, f_h) = (1.20_f64, 0.16, 0.10, 0.08);
    let (bk_x0, bk_x1) = (-0.42_f64, 0.42);
    let (bk_z0, bk_z1) = (-0.17_f64, -0.06);
    let bk_half_t = 0.006_f64;

    let y_bk_fn = |x_val: f64| -> f64 {
        let s = (x_val / 0.42).clamp(-1.0, 1.0);
        0.062 + 0.026 * (0.5 * PI * s).cos()
    };
    let sdf_fn = |x_val: f64, y_val: f64, z_val: f64| -> f64 {
        let phi_hull = analytic_wigley_phi_body(x_val, y_val, z_val, l_h, b_h, t_h, f_h);
        let ay = y_val.abs();
        let yb = y_bk_fn(x_val);
        let dx_o = (bk_x0 - x_val).max(x_val - bk_x1).max(0.0);
        let dz_o = (bk_z0 - z_val).max(z_val - bk_z1).max(0.0);
        let dy_o = ((ay - yb).abs() - bk_half_t).max(0.0);
        let phi_bk = if dx_o == 0.0 && dz_o == 0.0 && dy_o == 0.0 {
            (bk_x0 - x_val)
                .max(x_val - bk_x1)
                .max(bk_z0 - z_val)
                .max(z_val - bk_z1)
                .max((ay - yb).abs() - bk_half_t)
        } else {
            (dx_o * dx_o + dy_o * dy_o + dz_o * dz_o).sqrt()
        };
        phi_hull.min(phi_bk)
    };

    let bk = build_two_level_brick(
        sdf_fn,
        [65, 33, 33],
        [-0.64, 0.0, -0.22],
        [0.02, 0.004, 0.01],
        [17, 9, 9],
        [-0.72, 0.0, -0.26],
        [0.09, 0.03, 0.05],
        8,
        0.06,
        1,
        0.0,
    );

    let mut st = Vec::with_capacity(nx * ny * nz);
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                let bc = if k + 1 == nz {
                    -1.25_f32
                } else if i == 0 || i + 1 == nx || j == 0 || j + 1 == ny || k == 0 {
                    -2.0_f32
                } else {
                    0.0_f32
                };
                let mut c = make_sk_scell(
                    if cz[k] < 0.0 { 1.0 } else { 0.0 },
                    0.0,
                    bc,
                    [cx[i] as f32, cy[j] as f32, cz[k] as f32],
                    [0.0; 3],
                    [wx[i] as f32, wy[j] as f32, wz[k] as f32],
                );
                c._1._1._2.re = 1.0;
                st.push(c);
            }
        }
    }
    let hull_dims = [l_h as f32, b_h as f32, t_h as f32, f_h as f32, 0.0];
    let cfg = make_default_cfg(
        0.003, dx_ref, 0.0, 0.0, 2.0, 4.4, 0.0, 0.40, hull_dims, 0.85 * dx_ref, [0.0; 3], 0.0, 0.0,
    );
    let out0 = eval_sk0_brick(&rt, &sk_k, &st, &bk, cfg);
    assert_all_cells_finite_and_bounded(&out0, "bilge_keel_sealing");

    let mut crossings = 0usize;
    let mut off_face_crossings = 0usize;
    let mut leaks = 0usize;
    for ix in 1..(nx - 1) {
        let xv = cx[ix];
        if !(bk_x0 + 0.04 <= xv && xv <= bk_x1 - 0.04) {
            continue;
        }
        let yb = y_bk_fn(xv);
        for iz in 1..(nz - 1) {
            let zv = cz[iz];
            if !(bk_z0 + 0.02 <= zv && zv <= bk_z1 - 0.02) {
                continue;
            }
            for sign in [-1.0_f64, 1.0] {
                let yt = sign * yb;
                for iy in 1..(ny - 2) {
                    let id0 = idx3(ix, iy, iz, ny, nz);
                    let id1 = idx3(ix, iy + 1, iz, ny, nz);
                    if cy[iy] < yt
                        && yt < cy[iy + 1]
                        && out0[id0]._1._1._2.re > 0.0
                        && out0[id1]._1._1._2.re > 0.0
                    {
                        crossings += 1;
                        let y_face = cy[iy] + 0.5 * wy[iy];
                        if sdf_fn(xv, y_face, zv) > 0.0 {
                            off_face_crossings += 1;
                        }
                        if out0[id0]._1._2._2._2._2.y != 0.0 {
                            leaks += 1;
                        }
                    }
                }
            }
        }
    }
    assert!(crossings >= 12, "expected >=12 bilge-keel crossings, got {crossings}");
    assert!(off_face_crossings >= 4, "expected >=4 off-face crossings, got {off_face_crossings}");
    assert_eq!(leaks, 0, "detected {leaks} unsealed thin-sheet crossings");

    let mut smooth_crossings = 0usize;
    let mut false_walls = 0usize;
    for ix in 1..(nx - 2) {
        for iy in 1..(ny - 1) {
            if cy[iy].abs() > 0.08 {
                continue;
            }
            for iz in 1..(nz - 1) {
                let d_min = wx[ix + 1].min(wy[iy]).min(wz[iz]);
                let id0 = idx3(ix, iy, iz, ny, nz);
                let id1 = idx3(ix + 1, iy, iz, ny, nz);
                let p0 = out0[id0]._1._1._2.re as f64;
                let p1 = out0[id1]._1._1._2.re as f64;
                if p0 > 0.0 && p1 > -0.45 * d_min && p1 <= 0.0 {
                    smooth_crossings += 1;
                    let ox = out0[id0]._1._2._2._2._2.x;
                    if !ox.is_finite() || ox <= 1.0e-4 {
                        false_walls += 1;
                    }
                }
            }
        }
    }
    assert!(smooth_crossings >= 4, "expected >=4 smooth crossings, got {smooth_crossings}");
    assert_eq!(false_walls, 0, "detected {false_walls} false open=0 staircase walls");
}

// ============================================================================
// 10. Host Uniform-Grid Wall-Clearance & Tank-Size Diagnostics
// ============================================================================

#[test]
fn test_check_wall_clearance_and_tank_size() {
    let dx = 0.1_f64;
    let dims = [14usize, 14, 12];
    let [nx, ny, nz] = dims;

    for (layout, wall, air, inlet) in [
        (TankLayout::InterFoam, -1.0_f64, -2.0_f64, -0.4_f64),
        (TankLayout::Seakeeping, -1.25_f64, -2.0_f64, -1.0_f64),
    ] {
        let make_cells = |center: [f64; 3], radius: f64| -> Vec<TankDiagCell> {
            let mut out = Vec::with_capacity(nx * ny * nz);
            for i in 0..nx {
                for j in 0..ny {
                    for k in 0..nz {
                        let bc = if k + 1 == nz {
                            air
                        } else if j == 0 || j + 1 == ny || k == 0 {
                            wall
                        } else if i == 0 {
                            inlet
                        } else {
                            0.0
                        };
                        let x = (i as f64) + 0.5;
                        let y = (j as f64) + 0.5;
                        let z = (k as f64) + 0.5;
                        let phi = dx
                            * (((x - center[0]).powi(2)
                                + (y - center[1]).powi(2)
                                + (z - center[2]).powi(2))
                            .sqrt()
                                - radius);
                        out.push(TankDiagCell {
                            alpha: 1.0,
                            bc,
                            phi,
                            z,
                        });
                    }
                }
            }
            out
        };

        let c_ok = make_cells([6.5, 6.5, 6.5], 2.0);
        let r_ok = check_wall_clearance(&c_ok, dims, dx, layout, 3.0, &[], false).unwrap();
        assert_eq!(r_ok.gaps.len(), 3);
        assert!((r_ok.gaps["floor"] - 3.5).abs() < 1.0e-4);
        assert!((r_ok.gaps["-y"] - 3.5).abs() < 1.0e-4);
        assert!((r_ok.gaps["+y"] - 4.5).abs() < 1.0e-4);
        assert!(r_ok.touching.is_empty() && r_ok.close.is_empty());

        let c_close = make_cells([6.5, 6.5, 4.5], 2.0);
        let r_close = check_wall_clearance(&c_close, dims, dx, layout, 3.0, &[], false).unwrap();
        assert!(r_close.touching.is_empty());
        assert_eq!(r_close.close.len(), 1);
        assert_eq!(r_close.close[0].0, "floor");
        assert!((r_close.close[0].1 - 1.5).abs() < 1.0e-4);

        let c_touch = make_cells([6.5, 6.5, 2.5], 2.0);
        let r_touch = check_wall_clearance(&c_touch, dims, dx, layout, 3.0, &[], false).unwrap();
        assert!(r_touch.gaps["floor"] < 0.0 && r_touch.touching.len() == 1);
        let r_allow =
            check_wall_clearance(&c_touch, dims, dx, layout, 3.0, &["floor"], true).unwrap();
        assert!(r_allow.touching.is_empty());
        let err = check_wall_clearance(&c_touch, dims, dx, layout, 3.0, &[], true).unwrap_err();
        assert!(err.contains("floor"), "{err}");
    }

    // Tank size confinement checks (Issue #129)
    #[allow(clippy::too_many_arguments)]
    let make_box_tank = |nx: usize,
                         ny: usize,
                         nz: usize,
                         dx: f64,
                         water_cells: usize,
                         hx: f64,
                         hy: f64,
                         hz: f64,
                         layout: TankLayout,
                         single_phase: bool|
     -> Vec<TankDiagCell> {
        let wall = match layout {
            TankLayout::InterFoam => -1.0_f64,
            TankLayout::Seakeeping => -1.25_f64,
        };
        let fl_thresh = match layout {
            TankLayout::InterFoam => -0.5_f64,
            TankLayout::Seakeeping => -1.125_f64,
        };
        let cx = 0.5 * (nx as f64) * dx;
        let cy = 0.5 * (ny as f64) * dx;
        let cz = if single_phase {
            (0.5 * (nz as f64) - (water_cells as f64)) * dx
        } else {
            0.0
        };
        let mut out = Vec::with_capacity(nx * ny * nz);
        for i in 0..nx {
            let x = (i as f64 + 0.5) * dx;
            for j in 0..ny {
                let y = (j as f64 + 0.5) * dx;
                for k in 0..nz {
                    let z = ((k as f64) - (water_cells as f64) + 0.5) * dx;
                    let bc = if k + 1 == nz {
                        if single_phase { wall } else { -2.0 }
                    } else if j == 0 || j + 1 == ny || k == 0 {
                        wall
                    } else {
                        0.0
                    };
                    let fl = bc > fl_thresh;
                    let alpha = if !fl {
                        0.0
                    } else if single_phase || z < 0.0 {
                        1.0
                    } else {
                        0.0
                    };
                    let phi = ((x - cx).abs() - hx)
                        .max((y - cy).abs() - hy)
                        .max((z - cz).abs() - hz);
                    out.push(TankDiagCell { alpha, bc, phi, z });
                }
            }
        }
        out
    };

    for layout in [TankLayout::InterFoam, TankLayout::Seakeeping] {
        let small = make_box_tank(56, 18, 18, 0.084, 10, 1.25, 0.125, 0.16, layout, false);
        let cfg_s = TankSizeConfig {
            layout,
            u_inf: 1.24,
            ..TankSizeConfig::default()
        };
        let info_s = check_tank_size(&small, [56, 18, 18], 0.084, &cfg_s).unwrap();
        assert!(info_s.confined);
        let joined = info_s.issues.join(" ");
        assert!(joined.contains("W/L=") && joined.contains("h/L=") && joined.contains("blockage="));

        let cfg_opt = TankSizeConfig {
            allow_confined: Some("narrow towing-tank comparison".to_string()),
            raise_on_confined: true,
            ..cfg_s.clone()
        };
        let info_opt = check_tank_size(&small, [56, 18, 18], 0.084, &cfg_opt).unwrap();
        assert!(info_opt.confined);
        assert_eq!(
            info_opt.opt_out_reason.as_deref(),
            Some("narrow towing-tank comparison")
        );

        let cfg_err = TankSizeConfig {
            raise_on_confined: true,
            ..cfg_s.clone()
        };
        assert!(check_tank_size(&small, [56, 18, 18], 0.084, &cfg_err).is_err());

        let wide = make_box_tank(60, 50, 26, 0.12, 21, 1.25, 0.125, 0.16, layout, false);
        let info_w = check_tank_size(&wide, [60, 50, 26], 0.12, &cfg_s).unwrap();
        assert!(!info_w.confined, "{:?}", info_w.issues);

        let info_fn = check_tank_size(
            &wide,
            [60, 50, 26],
            0.12,
            &TankSizeConfig {
                u_inf: 4.0,
                ..cfg_s.clone()
            },
        )
        .unwrap();
        assert!(info_fn.confined && info_fn.issues.iter().any(|s| s.contains("Fn_h=")));

        let half = make_box_tank(60, 18, 26, 0.12, 21, 1.25, 0.09, 0.16, layout, false);
        let info_full = check_tank_size(&half, [60, 18, 26], 0.12, &cfg_s).unwrap();
        let info_sym = check_tank_size(
            &half,
            [60, 18, 26],
            0.12,
            &TankSizeConfig {
                symmetry_wall: Some(SymmetryWall::NegY),
                ..cfg_s.clone()
            },
        )
        .unwrap();
        assert!((info_sym.width_over_l - 2.0 * info_full.width_over_l).abs() < 1.0e-9);
        assert!((info_sym.blockage.unwrap() - info_full.blockage.unwrap()).abs() < 1.0e-9);
        assert!(info_full.confined && !info_sym.confined);

        let sp = make_box_tank(40, 30, 14, 0.10, 14, 0.50, 0.05, 0.05, layout, true);
        let info_sp = check_tank_size(
            &sp,
            [40, 30, 14],
            0.10,
            &TankSizeConfig {
                u_inf: 6.0,
                ..cfg_s.clone()
            },
        )
        .unwrap();
        assert!(!info_sp.has_free_surface && !info_sp.confined);
    }
}

#[test]
fn test_fsi_6dof_gamma_damping_bias_clamps_and_roll_tare() {
    use lam_seakeeping::{
        ANG_LIMITS_RAD, POS_LIMITS_M, RigidState6Dof, acc_filter_damping_bias, advance_fsi_6dof,
        euler_zyx_to_quat, quat_to_euler_zyx, validate_acc_filter_gamma,
    };

    // 1. Validation of acc_filter_gamma bounds
    for bad in [0.0_f64, -0.25, 1.01, f64::NAN, f64::INFINITY] {
        assert!(
            validate_acc_filter_gamma(bad).is_err(),
            "validate_acc_filter_gamma({bad}) should fail"
        );
    }

    // 2. Quantitative harmonic-oscillator free-decay check for analytical phase-lag damping bias
    // Journée (1992) Wigley Hull IV exact hydrostatics: L=3.00, B=0.60, T=0.1875, chine=0
    let (l_h, b_h, t_h) = (3.00_f64, 0.60_f64, 0.1875_f64);
    let vol = l_h * b_h * t_h * (4.0 / 9.0);
    let mass = 1000.0 * vol;
    let z_b = -t_h * 3.0 / 8.0;
    let ixx_wp = (4.0 / 105.0) * l_h * b_h.powi(3);
    let gm_t = z_b + ixx_wp / vol;
    let c44_wig = 1000.0 * 9.81 * vol * gm_t;
    let i44_wig = mass * (0.35 * b_h).powi(2);
    let omega_n = (c44_wig.max(1.0e-6) / (1.20 * i44_wig)).sqrt();
    let dt = 0.005_f64;
    let zeta_true = 0.08_f64;

    let measure_zeta = |gamma: f64| -> f64 {
        let c44 = omega_n * omega_n;
        let b44 = 2.0 * zeta_true * omega_n;
        let mut st = RigidState6Dof {
            quat: euler_zyx_to_quat(0.10, 0.0, 0.0),
            ..RigidState6Dof::default()
        };
        let steps = 1600usize;
        let mut ts = Vec::with_capacity(steps);
        let mut phis = Vec::with_capacity(steps);
        let mut wxs = Vec::with_capacity(steps);
        for step in 0..steps {
            let [roll, _, _] = quat_to_euler_zyx(st.quat);
            let mx = -c44 * roll - b44 * st.omega[0];
            advance_fsi_6dof(
                &mut st,
                1 << 3,
                dt,
                0.0,
                1.0,
                [1.0, 1.0, 1.0],
                gamma,
                [0.0; 3],
                [mx, 0.0, 0.0],
                [0.0; 4],
            )
            .expect("osc step");
            let [roll_n, _, _] = quat_to_euler_zyx(st.quat);
            ts.push(((step + 1) as f64) * dt);
            phis.push(roll_n);
            wxs.push(st.omega[0]);
        }
        let mut ext_t = Vec::new();
        let mut ext_amp = Vec::new();
        for i in 15..(steps - 2) {
            if (wxs[i - 1] <= 0.0 && wxs[i] > 0.0) || (wxs[i - 1] >= 0.0 && wxs[i] < 0.0) {
                let (y0, y1, y2) = (phis[i - 1], phis[i], phis[i + 1]);
                let denom = y0 - 2.0 * y1 + y2;
                let delta = if denom.abs() > 1.0e-18 {
                    (0.5 * (y0 - y2) / denom).clamp(-1.0, 1.0)
                } else {
                    0.0
                };
                let t_pk = ts[i] + delta * dt;
                let y_pk = y1 - 0.25 * (y0 - y2) * delta;
                if ext_t.is_empty() || (t_pk - *ext_t.last().unwrap()) > 0.25 {
                    ext_t.push(t_pk);
                    ext_amp.push(y_pk.abs());
                }
            }
        }
        assert!(ext_amp.len() >= 9, "expected >= 9 extrema, got {}", ext_amp.len());
        let tk = &ext_t[1..9];
        let lk: Vec<f64> = ext_amp[1..9].iter().map(|a| a.ln()).collect();
        let n = tk.len() as f64;
        let mt = tk.iter().sum::<f64>() / n;
        let ml = lk.iter().sum::<f64>() / n;
        let cov: f64 = tk.iter().zip(&lk).map(|(t, l)| (t - mt) * (l - ml)).sum();
        let var: f64 = tk.iter().map(|t| (t - mt) * (t - mt)).sum();
        let slope = cov / var;
        let mean_dt = tk.windows(2).map(|w| w[1] - w[0]).sum::<f64>() / ((tk.len() - 1) as f64);
        let omega_d = std::f64::consts::PI / mean_dt;
        let sigma = -slope;
        sigma / sigma.hypot(omega_d)
    };

    let zeta_1 = measure_zeta(1.0);
    let bias_1 = acc_filter_damping_bias(omega_n, dt, 1.0).unwrap();
    assert!(bias_1.delta_zeta_filter.abs() < 1.0e-15);
    assert!(((zeta_1 - zeta_true) - bias_1.delta_zeta_total).abs() < 5.0e-4);

    for gamma in [0.45_f64, 0.40, 0.38] {
        let zeta_g = measure_zeta(gamma);
        let bias = acc_filter_damping_bias(omega_n, dt, gamma).unwrap();
        assert!(zeta_g - zeta_1 < 0.0, "gamma={gamma} should reduce effective damping");
        assert!(((zeta_g - zeta_1) - bias.delta_zeta_filter).abs() < 1.2e-3);
        assert!(((zeta_g - zeta_true) - bias.delta_zeta_total).abs() < 1.5e-3);
    }

    // 3. Instrumented position/attitude limit detection + unit quaternion norm
    for (mode, hit_idx, lim) in [
        (0usize, 2usize, POS_LIMITS_M[2]),
        (1, 3, ANG_LIMITS_RAD[0]),
        (2, 4, ANG_LIMITS_RAD[1]),
    ] {
        let mut st = RigidState6Dof::default();
        let f_w = if mode == 0 { [0.0, 0.0, 500.0] } else { [0.0; 3] };
        let m_w = match mode {
            1 => [200.0, 0.0, 0.0],
            2 => [0.0, 200.0, 0.0],
            _ => [0.0; 3],
        };
        for _ in 0..80 {
            advance_fsi_6dof(
                &mut st,
                63,
                0.005,
                0.0,
                10.0,
                [2.0, 2.0, 2.0],
                1.0,
                f_w,
                m_w,
                [0.0; 4],
            )
            .unwrap();
        }
        assert!(st.clamp_hits[hit_idx] > 0, "mode={mode} expected clamp hit at {hit_idx}");
        let qnorm = (st.quat[0].powi(2) + st.quat[1].powi(2) + st.quat[2].powi(2) + st.quat[3].powi(2)).sqrt();
        assert!((qnorm - 1.0).abs() < 1.0e-10, "mode={mode} qnorm={qnorm}");
        let [roll, pitch, _] = quat_to_euler_zyx(st.quat);
        let val = match mode {
            0 => st.pos[2],
            1 => roll,
            _ => pitch,
        };
        assert!((val - lim).abs() < 1.0e-6, "mode={mode} val={val} vs lim={lim}");
    }

    // 4. Roll tare (`mx_tare`) symmetry
    let eval_tare = |bias: f64, pert: f64, tare: f64| -> (f64, f64) {
        let mut st = RigidState6Dof::default();
        for _ in 0..40 {
            let [roll, _, _] = quat_to_euler_zyx(st.quat);
            let mx = bias + pert - 120.0 * roll;
            advance_fsi_6dof(
                &mut st,
                1 << 3,
                0.005,
                0.0,
                150.0,
                [5.0, 50.0, 50.0],
                1.0,
                [0.0; 3],
                [mx, 0.0, 0.0],
                [0.0, 0.0, tare, 0.0],
            )
            .unwrap();
        }
        (quat_to_euler_zyx(st.quat)[0], st.omega[0])
    };
    let (roll_eq, wx_eq) = eval_tare(12.5, 0.0, 12.5);
    assert!(roll_eq.abs() < 1.0e-12 && wx_eq.abs() < 1.0e-12);
    let (roll_pos, wx_pos) = eval_tare(12.5, 7.0, 12.5);
    let (roll_neg, wx_neg) = eval_tare(12.5, -7.0, 12.5);
    assert!((roll_pos + roll_neg).abs() < 1.0e-8 && (wx_pos + wx_neg).abs() < 1.0e-7);

    // 5. Negative-side excursion clamps, mooring + Munk stiffness, 3D gyroscopic coupling & error guards
    let mut st_neg = RigidState6Dof::default();
    for _ in 0..80 {
        advance_fsi_6dof(
            &mut st_neg,
            63,
            0.005,
            0.0,
            10.0,
            [2.0, 2.0, 2.0],
            1.0,
            [0.0, 0.0, -500.0],
            [-200.0, 0.0, 0.0],
            [0.0; 4],
        )
        .unwrap();
    }
    assert!(st_neg.clamp_hits[2] > 0 && (st_neg.pos[2] + POS_LIMITS_M[2]).abs() < 1.0e-6);
    assert!(
        st_neg.clamp_hits[3] > 0 && (quat_to_euler_zyx(st_neg.quat)[0] + ANG_LIMITS_RAD[0]).abs() < 1.0e-6
    );

    // Mooring + Munk yaw restoring torque drives yaw back toward 0
    let mut st_moor = RigidState6Dof {
        pos: [0.10, -0.05, 0.0],
        quat: euler_zyx_to_quat(0.0, 0.0, 0.20),
        k_munk_nm_per_rad: 50.0,
        ..RigidState6Dof::default()
    };
    advance_fsi_6dof(
        &mut st_moor,
        63,
        0.01,
        1.15,
        100.0,
        [10.0, 40.0, 50.0],
        1.0,
        [0.0; 3],
        [0.0; 3],
        [0.0; 4],
    )
    .unwrap();
    assert!(st_moor.vel[0] < 0.0 && st_moor.vel[1] > 0.0 && st_moor.omega[2] < 0.0);

    // 3D Euler gyroscopic coupling (I_x != I_y != I_z) produces non-zero cross-axis acceleration
    let mut st_gyro = RigidState6Dof {
        omega: [0.5, 0.8, 0.4],
        ..RigidState6Dof::default()
    };
    advance_fsi_6dof(
        &mut st_gyro,
        63,
        0.005,
        0.0,
        10.0,
        [2.0, 5.0, 9.0],
        1.0,
        [0.0; 3],
        [0.0; 3],
        [0.0; 4],
    )
    .unwrap();
    assert!(st_gyro.alpha_b_eff[0].abs() > 1.0e-3 && st_gyro.alpha_b_eff[1].abs() > 1.0e-3);

    // Error guards reject NaN/Inf/degenerate inputs without corrupting state
    let mut st_bad = RigidState6Dof::default();
    assert!(advance_fsi_6dof(&mut st_bad, 63, 0.005, 0.0, 10.0, [1.0; 3], 1.0, [f64::NAN, 0.0, 0.0], [0.0; 3], [0.0; 4]).is_err());
    assert!(advance_fsi_6dof(&mut st_bad, 63, 0.005, -1.0, 10.0, [1.0; 3], 1.0, [0.0; 3], [0.0; 3], [0.0; 4]).is_err());
    assert!(advance_fsi_6dof(&mut st_bad, 63, 0.005, f64::INFINITY, 10.0, [1.0; 3], 1.0, [0.0; 3], [0.0; 3], [0.0; 4]).is_err());
    st_bad.quat = [0.0; 4];
    assert!(advance_fsi_6dof(&mut st_bad, 63, 0.005, 0.0, 10.0, [1.0; 3], 1.0, [0.0; 3], [0.0; 3], [0.0; 4]).is_err());
    assert!(acc_filter_damping_bias(-1.0, 0.005, 1.0).is_err());
    assert!(acc_filter_damping_bias(3.0, 0.0, 1.0).is_err());
}
