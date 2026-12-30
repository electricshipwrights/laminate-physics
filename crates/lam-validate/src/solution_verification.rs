//! Formal 3-Grid Solution Verification Suite (`solution_verification`, replacing
//! `scripts/validate_solution_verification.py`):
//!
//! Runs 3-grid spatial refinement (observed order `p~`, Roy et al. mixed 1st+2nd-order
//! extrapolation, deterministic Roache GCI bound `E4`), iterative tolerance sensitivity, and
//! temporal (`dt -> dt/2`) sensitivity across all 4 core CFD solvers:
//! 1. `lam_hullwave`: 3-grid cut-cell F64 Laplace solve on submerged sphere dipole + PCG sensitivity
//! 2. `lam_les`: 3-grid 3D Taylor-Green vortex Re=1600 HRR-Vreman LES (`16^3, 32^3, 64^3`) vs DNS
//! 3. `lam_interfoam`: 3-grid standing gravity wave (`k-omega SST` + MYC-PLIC + MG-PCG) + MG & `dt/2`
//! 4. `lam_seakeeping`: 3-grid standing gravity wave (`sk1_plic_advect` + `k-omega SST` + MG-PCG) + MG & `dt/2`
//!
//! Emits the exact JSON schema expected by `scripts/scorecard_suites.py:solution_verification`.

use std::f64::consts::PI;

use lam_cfd::interfoam::{make_sdf_cell, pack_dims as pack_if_dims, pack_if_cfg};
use lam_cfd::interfoam_gen as ifg;
use lam_cfd::les::{LesSgsModel, pack_les_ctx};
use lam_cfd::les_gen as lg;
use lam_gen_hullwave as hw;
use lam_rt::Runtime;
use lam_seakeeping::seakeeping_gen as sk;
use serde_json::{Value, json};

use crate::vv_convergence::{analyze_3grid, sensitivity_bound};
use crate::{CheckLine, ValidateOptions, load_json};

const G: f64 = 9.81;
const RHO_W: f64 = 1000.0;

pub(crate) const A_RAD: f64 = 0.2;
pub(crate) const CENTER: [f64; 3] = [0.0, 0.0, -0.4];
pub(crate) const H_DEPTH: f64 = 0.8;
pub(crate) const MU: [f64; 3] = [
    0.3 * A_RAD * A_RAD,
    -0.2 * A_RAD * A_RAD,
    0.25 * A_RAD * A_RAD,
];

const RE_TGV: f64 = 1600.0;
const U0_LBM: f64 = 0.08;

// -----------------------------------------------------------------------------
// Shared Two-Level Brick & HullWave Cut-Cell Helpers (reused by `mms_consistency`)
// -----------------------------------------------------------------------------

pub(crate) struct HwBrick {
    pub fine_dims: [usize; 3],
    pub fine_origin: [f64; 3],
    pub fine_spacing: [f64; 3],
    pub block_size: usize,
    pub block_dims: [usize; 3],
    pub coarse_dims: [usize; 3],
    pub coarse_origin: [f64; 3],
    pub coarse_spacing: [f64; 3],
    pub sym_axis: i32,
    pub sym_value: f64,
    pub slots: Vec<i32>,
    pub pool_f64: Vec<f64>,
    pub pool_f32: Vec<f32>,
    pub coarse_f64: Vec<f64>,
    pub coarse_f32: Vec<f32>,
}

impl HwBrick {
    pub(crate) fn hw_dims_geom(&self) -> (hw::SdfTwoLevelDims, hw::SdfTwoLevelGeom_lay_F64) {
        let dims = hw::SdfTwoLevelDims {
            nx: self.fine_dims[0] as i32,
            ny: self.fine_dims[1] as i32,
            nz: self.fine_dims[2] as i32,
            blockSize: self.block_size as i32,
            bdx: self.block_dims[0] as i32,
            bdy: self.block_dims[1] as i32,
            bdz: self.block_dims[2] as i32,
            cnx: self.coarse_dims[0] as i32,
            cny: self.coarse_dims[1] as i32,
            cnz: self.coarse_dims[2] as i32,
            symAxis: self.sym_axis,
        };
        let geom = hw::SdfTwoLevelGeom_lay_F64 {
            fineOrigin: hw::Vec3_F64 {
                x: self.fine_origin[0],
                y: self.fine_origin[1],
                z: self.fine_origin[2],
            },
            fineSpacing: hw::Vec3_F64 {
                x: self.fine_spacing[0],
                y: self.fine_spacing[1],
                z: self.fine_spacing[2],
            },
            coarseOrigin: hw::Vec3_F64 {
                x: self.coarse_origin[0],
                y: self.coarse_origin[1],
                z: self.coarse_origin[2],
            },
            coarseSpacing: hw::Vec3_F64 {
                x: self.coarse_spacing[0],
                y: self.coarse_spacing[1],
                z: self.coarse_spacing[2],
            },
            symValue: self.sym_value,
        };
        (dims, geom)
    }

    pub(crate) fn if_dims_geom(&self) -> (ifg::SdfTwoLevelDims, ifg::SdfTwoLevelGeom_lay_F32) {
        let dims = ifg::SdfTwoLevelDims {
            nx: self.fine_dims[0] as i32,
            ny: self.fine_dims[1] as i32,
            nz: self.fine_dims[2] as i32,
            blockSize: self.block_size as i32,
            bdx: self.block_dims[0] as i32,
            bdy: self.block_dims[1] as i32,
            bdz: self.block_dims[2] as i32,
            cnx: self.coarse_dims[0] as i32,
            cny: self.coarse_dims[1] as i32,
            cnz: self.coarse_dims[2] as i32,
            symAxis: self.sym_axis,
        };
        let geom = ifg::SdfTwoLevelGeom_lay_F32 {
            fineOrigin: ifg::Vec3 {
                x: self.fine_origin[0] as f32,
                y: self.fine_origin[1] as f32,
                z: self.fine_origin[2] as f32,
            },
            fineSpacing: ifg::Vec3 {
                x: self.fine_spacing[0] as f32,
                y: self.fine_spacing[1] as f32,
                z: self.fine_spacing[2] as f32,
            },
            coarseOrigin: ifg::Vec3 {
                x: self.coarse_origin[0] as f32,
                y: self.coarse_origin[1] as f32,
                z: self.coarse_origin[2] as f32,
            },
            coarseSpacing: ifg::Vec3 {
                x: self.coarse_spacing[0] as f32,
                y: self.coarse_spacing[1] as f32,
                z: self.coarse_spacing[2] as f32,
            },
            symValue: self.sym_value as f32,
        };
        (dims, geom)
    }
}

fn pad_linear_1d(v: &[f64], even_low: bool) -> Vec<f64> {
    let n = v.len();
    let mut out = vec![0.0; n + 2];
    if n == 1 {
        out.fill(v[0]);
        return out;
    }
    out[1..=n].copy_from_slice(v);
    out[0] = if even_low { v[1] } else { 2.0 * v[0] - v[1] };
    out[n + 1] = 2.0 * v[n - 1] - v[n - 2];
    out
}

fn pad_3d_quadratic_linear(vals: &[f64], dims: [usize; 3], sym_axis: i32) -> Vec<f64> {
    let [nx, ny, nz] = dims;
    let (px, py, pz) = (nx + 2, ny + 2, nz + 2);
    let mut buf_z = vec![0.0; nx * ny * pz];
    for ix in 0..nx {
        for iy in 0..ny {
            let row = &vals[(ix * ny + iy) * nz..(ix * ny + iy + 1) * nz];
            let p = pad_linear_1d(row, sym_axis == 2);
            buf_z[(ix * ny + iy) * pz..(ix * ny + iy + 1) * pz].copy_from_slice(&p);
        }
    }
    let mut buf_yz = vec![0.0; nx * py * pz];
    let mut col_y = vec![0.0; ny];
    for ix in 0..nx {
        for iz in 0..pz {
            for iy in 0..ny {
                col_y[iy] = buf_z[(ix * ny + iy) * pz + iz];
            }
            let p = pad_linear_1d(&col_y, sym_axis == 1);
            for iy in 0..py {
                buf_yz[(ix * py + iy) * pz + iz] = p[iy];
            }
        }
    }
    let mut coeffs = vec![0.0; px * py * pz];
    let mut col_x = vec![0.0; nx];
    for iy in 0..py {
        for iz in 0..pz {
            for ix in 0..nx {
                col_x[ix] = buf_yz[(ix * py + iy) * pz + iz];
            }
            let p = pad_linear_1d(&col_x, sym_axis == 0);
            for ix in 0..px {
                coeffs[(ix * py + iy) * pz + iz] = p[ix];
            }
        }
    }
    coeffs
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_hw_brick<F: Fn(f64, f64, f64) -> f64>(
    exact_fn: F,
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
) -> HwBrick {
    let [nx, ny, nz] = fine_dims;
    let [ox, oy, oz] = fine_origin;
    let [hx, hy, hz] = fine_spacing;
    let [cnx, cny, cnz] = coarse_dims;
    let [cox, coy, coz] = coarse_origin;
    let [chx, chy, chz] = coarse_spacing;
    let b = block_size;
    let bdx = nx.div_ceil(b);
    let bdy = ny.div_ceil(b);
    let bdz = nz.div_ceil(b);

    let mut c_vals = vec![0.0; cnx * cny * cnz];
    for ix in 0..cnx {
        for iy in 0..cny {
            for iz in 0..cnz {
                c_vals[(ix * cny + iy) * cnz + iz] = exact_fn(
                    cox + (ix as f64) * chx,
                    coy + (iy as f64) * chy,
                    coz + (iz as f64) * chz,
                );
            }
        }
    }
    let coarse_f64 = pad_3d_quadratic_linear(&c_vals, coarse_dims, sym_axis);

    let reach = band + hx.max(hy).max(hz);
    let mut slots = vec![-1i32; bdx * bdy * bdz];
    let mut active_blocks: Vec<[usize; 3]> = Vec::new();
    for bx in 0..bdx {
        for by in 0..bdy {
            for bz in 0..bdz {
                let cnt = [b.min(nx - bx * b), b.min(ny - by * b), b.min(nz - bz * b)];
                let cx = ox + ((bx * b) as f64 + 0.5 * ((cnt[0] - 1) as f64)) * hx;
                let cy = oy + ((by * b) as f64 + 0.5 * ((cnt[1] - 1) as f64)) * hy;
                let cz = oz + ((bz * b) as f64 + 0.5 * ((cnt[2] - 1) as f64)) * hz;
                let rad = 0.5
                    * ((((cnt[0] - 1) as f64) * hx).powi(2)
                        + (((cnt[1] - 1) as f64) * hy).powi(2)
                        + (((cnt[2] - 1) as f64) * hz).powi(2))
                    .sqrt();
                if exact_fn(cx, cy, cz).abs() - rad < reach {
                    slots[(bx * bdy + by) * bdz + bz] = active_blocks.len() as i32;
                    active_blocks.push([bx, by, bz]);
                }
            }
        }
    }

    let mut f_vals = vec![0.0; nx * ny * nz];
    for ix in 0..nx {
        for iy in 0..ny {
            for iz in 0..nz {
                f_vals[(ix * ny + iy) * nz + iz] = exact_fn(
                    ox + (ix as f64) * hx,
                    oy + (iy as f64) * hy,
                    oz + (iz as f64) * hz,
                );
            }
        }
    }
    let f_padded = pad_3d_quadratic_linear(&f_vals, fine_dims, sym_axis);
    let (py, pz) = (ny + 2, nz + 2);
    let e = b + 2;
    let blk_len = e * e * e;
    let mut pool_f64 = vec![0.0; active_blocks.len().max(1) * blk_len];
    if active_blocks.is_empty() {
        pool_f64.truncate(1);
    } else {
        for (s, &[bx, by, bz]) in active_blocks.iter().enumerate() {
            for lx in 0..e {
                let px_i = bx * b + lx;
                if px_i > nx + 1 {
                    continue;
                }
                for ly in 0..e {
                    let py_i = by * b + ly;
                    if py_i > ny + 1 {
                        continue;
                    }
                    for lz in 0..e {
                        let pz_i = bz * b + lz;
                        if pz_i > nz + 1 {
                            continue;
                        }
                        pool_f64[s * blk_len + (lx * e + ly) * e + lz] =
                            f_padded[(px_i * py + py_i) * pz + pz_i];
                    }
                }
            }
        }
    }
    let pool_f32: Vec<f32> = pool_f64.iter().map(|&v| v as f32).collect();
    let coarse_f32: Vec<f32> = coarse_f64.iter().map(|&v| v as f32).collect();
    HwBrick {
        fine_dims,
        fine_origin,
        fine_spacing,
        block_size,
        block_dims: [bdx, bdy, bdz],
        coarse_dims,
        coarse_origin,
        coarse_spacing,
        sym_axis,
        sym_value,
        slots,
        pool_f64,
        pool_f32,
        coarse_f64,
        coarse_f32,
    }
}

pub(crate) fn bake_sphere_brick_hw(radius: f64, fine_spacing: f64) -> HwBrick {
    let pad = 0.06;
    let lo = -radius - pad;
    let hi = radius + pad;
    let nx = ((hi - lo) / fine_spacing).ceil() as usize + 1;
    let ny = (hi / fine_spacing).ceil() as usize + 1;
    let ch = fine_spacing * 4.0;
    let cnx = ((hi - lo) / ch).ceil() as usize + 1;
    let cny = (hi / ch).ceil() as usize + 1;
    build_hw_brick(
        |x, y, z| (x * x + y * y + z * z).sqrt() - radius,
        [nx, ny, nx],
        [lo, 0.0, lo],
        [fine_spacing, fine_spacing, fine_spacing],
        [cnx, cny, cnx],
        [lo, 0.0, lo],
        [ch, ch, ch],
        8,
        0.05,
        1,
        0.0,
    )
}

pub(crate) fn dipole_phi_mu(pt: [f64; 3], mu: [f64; 3]) -> f64 {
    let rx = pt[0] - CENTER[0];
    let ry = pt[1] - CENTER[1];
    let rz = pt[2] - CENTER[2];
    let r = (rx * rx + ry * ry + rz * rz).sqrt().max(1.0e-30);
    (rx * mu[0] + ry * mu[1] + rz * mu[2]) / (r * r * r)
}

pub(crate) fn dipole_grad_mu(pt: [f64; 3], mu: [f64; 3]) -> [f64; 3] {
    let rx = pt[0] - CENTER[0];
    let ry = pt[1] - CENTER[1];
    let rz = pt[2] - CENTER[2];
    let r = (rx * rx + ry * ry + rz * rz).sqrt().max(1.0e-30);
    let r3 = r * r * r;
    let r5 = r3 * r * r;
    let mr = rx * mu[0] + ry * mu[1] + rz * mu[2];
    [
        mu[0] / r3 - 3.0 * mr * rx / r5,
        mu[1] / r3 - 3.0 * mr * ry / r5,
        mu[2] / r3 - 3.0 * mr * rz / r5,
    ]
}

pub(crate) fn hw_dims_tup(nx: usize, ny: usize, nz: usize) -> hw::Tuple2 {
    hw::Tuple2 {
        _1: nx as i32,
        _2: hw::Tuple2_2 {
            _1: ny as i32,
            _2: nz as i32,
        },
    }
}

pub(crate) fn mg_level_dims(nx: usize, ny: usize, nz: usize) -> [[usize; 3]; 5] {
    let mut d = [[nx, ny, nz]; 5];
    for k in 1..5 {
        let [px, py, pz] = d[k - 1];
        d[k] = [px.div_ceil(2), py.div_ceil(2), pz.div_ceil(2)];
    }
    d
}

pub(crate) fn cutcell_op_from_data(cd: &[hw::HwCutCellData_lay_F64]) -> Vec<hw::HwCutCellOp_lay_F64> {
    cd.iter()
        .map(|c| hw::HwCutCellOp_lay_F64 {
            cx: c.cx,
            cy: c.cy,
            cz: c.cz,
            cXs: c.cXs,
            cYs: c.cYs,
            dex: c.dex,
            act: c.act,
        })
        .collect()
}

pub(crate) fn pack_mg_level0_cutcell(op: &[hw::HwCutCellOp_lay_F64]) -> Vec<hw::HwMgCell_lay_F64> {
    op.iter()
        .map(|o| {
            let d = o.cx.re + o.cx.im + o.cy.re + o.cy.im + o.cz.re + o.cz.im + o.dex;
            let inv_d = if d > 0.0 { 1.0 / d.max(1.0e-24) } else { 0.0 };
            hw::HwMgCell_lay_F64 {
                cx: o.cx,
                cy: o.cy,
                cz: o.cz,
                invDiag: inv_d,
                dex: o.dex,
                act: o.act,
            }
        })
        .collect()
}

pub(crate) fn hw_assemble_cutcell(
    rt: &Runtime,
    kernels: &hw::HullwaveKernels,
    x: &[f64],
    y: &[f64],
    sig: &[f64],
    eta: &[f64],
    h: f64,
    brick: &HwBrick,
    cg: [f64; 3],
    use_f32_brick_values: bool,
) -> Result<Vec<hw::HwCutCellData_lay_F64>, String> {
    let (nx, ny, nz) = (x.len(), y.len(), sig.len());
    let n = nx * ny * nz;
    let x_b = rt.buffer_from_slice(x).map_err(|e| e.to_string())?;
    let y_b = rt.buffer_from_slice(y).map_err(|e| e.to_string())?;
    let s_b = rt.buffer_from_slice(sig).map_err(|e| e.to_string())?;
    let e_b = rt.buffer_from_slice(eta).map_err(|e| e.to_string())?;
    let shape_b = rt.alloc_zeroed::<i32>(n).map_err(|e| e.to_string())?;
    let pool_v: Vec<f64> = if use_f32_brick_values {
        brick.pool_f32.iter().map(|&v| v as f64).collect()
    } else {
        brick.pool_f64.clone()
    };
    let coarse_v: Vec<f64> = if use_f32_brick_values {
        brick.coarse_f32.iter().map(|&v| v as f64).collect()
    } else {
        brick.coarse_f64.clone()
    };
    let pool_b = rt.buffer_from_slice(&pool_v).map_err(|e| e.to_string())?;
    let slots_b = rt
        .buffer_from_slice(&brick.slots)
        .map_err(|e| e.to_string())?;
    let coarse_b = rt.buffer_from_slice(&coarse_v).map_err(|e| e.to_string())?;
    let (bdims, bgeom) = brick.hw_dims_geom();
    let pose = hw::SdfPose_lay_F64 {
        cg: hw::Vec3_F64 {
            x: cg[0],
            y: cg[1],
            z: cg[2],
        },
        pivot: hw::Vec3_F64::default(),
        quat: hw::Quat2x2_F64 {
            wx: hw::Complex_F64 { re: 1.0, im: 0.0 },
            yz: hw::Complex_F64 { re: 0.0, im: 0.0 },
        },
        demihullOffset: 0.0,
    };
    let out = kernels
        .hw1_cutcell_assemble_f64(
            &x_b,
            &y_b,
            &s_b,
            &e_b,
            &shape_b,
            h,
            hw_dims_tup(nx, ny, nz),
            &pool_b,
            &slots_b,
            &coarse_b,
            bdims,
            bgeom,
            pose,
        )
        .map_err(|e| e.to_string())?;
    Ok(out.to_vec())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn hw_solve_cutcell(
    rt: &Runtime,
    kernels: &hw::HullwaveKernels,
    cd: &[hw::HwCutCellData_lay_F64],
    dims: [usize; 3],
    rhs: &[f64],
    use_cross: i32,
    tol: f64,
    max_it: i32,
) -> Result<Vec<f64>, String> {
    let [nx, ny, nz] = dims;
    let n = nx * ny * nz;
    let op = cutcell_op_from_data(cd);
    let op_b = rt.buffer_from_slice(&op).map_err(|e| e.to_string())?;
    let lvls = mg_level_dims(nx, ny, nz);
    let mg0 = pack_mg_level0_cutcell(&op);
    let mg0_b = rt.buffer_from_slice(&mg0).map_err(|e| e.to_string())?;
    let mut mgs = Vec::with_capacity(4);
    for li in 0..4 {
        let [fx, fy, fz] = lvls[li];
        let [cx, cy, cz] = lvls[li + 1];
        let cshape = rt
            .alloc_zeroed::<i32>(cx * cy * cz)
            .map_err(|e| e.to_string())?;
        let fine_ref = if li == 0 { &mg0_b } else { &mgs[li - 1] };
        let next = kernels
            .hw_mg_coarsen_f64(fine_ref, &cshape, hw_dims_tup(fx, fy, fz))
            .map_err(|e| e.to_string())?;
        mgs.push(next);
    }
    let rhs_b = rt.buffer_from_slice(rhs).map_err(|e| e.to_string())?;
    let x0_b = rt.alloc_zeroed::<f64>(n).map_err(|e| e.to_string())?;
    let sol = kernels
        .hw1_cutcell_solve_f64(
            &op_b,
            &mgs[0],
            &mgs[1],
            &mgs[2],
            &mgs[3],
            &rhs_b,
            &x0_b,
            hw_dims_tup(nx, ny, nz),
            use_cross,
            tol,
            max_it,
        )
        .map_err(|e| e.to_string())?;
    Ok(sol.to_vec())
}

pub(crate) fn cell_widths_1d(arr: &[f64]) -> Vec<f64> {
    let n = arr.len();
    let mut faces = Vec::with_capacity(n + 1);
    faces.push(arr[0]);
    for i in 0..(n - 1) {
        faces.push(0.5 * (arr[i] + arr[i + 1]));
    }
    faces.push(arr[n - 1]);
    (0..n).map(|i| faces[i + 1] - faces[i]).collect()
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_cutcell_rhs<FH, FW>(
    x: &[f64],
    y: &[f64],
    sig: &[f64],
    eta: &[f64],
    h: f64,
    cd: &[hw::HwCutCellData_lay_F64],
    phi_d: &[f64],
    g_hull_fn: FH,
    wall_grad_fn: Option<FW>,
) -> Vec<f64>
where
    FH: Fn([f64; 3]) -> [f64; 3],
    FW: Fn([f64; 3]) -> [f64; 3],
{
    let (nx, ny, nz) = (x.len(), y.len(), sig.len());
    let wx = cell_widths_1d(x);
    let wy = cell_widths_1d(y);
    let ws = cell_widths_1d(sig);
    let idx3 = |i: usize, j: usize, k: usize| (i * ny + j) * nz + k;
    let idx2 = |i: usize, j: usize| i * ny + j;
    let mut b = vec![0.0; nx * ny * nz];

    // 1. Top Dirichlet plane lifting
    let k2 = nz - 2;
    let any_eta = eta.iter().any(|&v| v != 0.0);
    for i in 0..nx {
        for j in 0..ny {
            let id = idx3(i, j, k2);
            b[id] += cd[id].dex * phi_d[idx2(i, j)] * cd[id].act;
        }
    }
    if any_eta {
        for i in 0..(nx - 1) {
            for j in 0..ny {
                let id0 = idx3(i, j, k2);
                let id1 = idx3(i + 1, j, k2);
                let cxs = cd[id0].cXs;
                b[id0] += 2.0 * cxs * phi_d[idx2(i + 1, j)] * cd[id0].act;
                b[id1] -= 2.0 * cxs * phi_d[idx2(i, j)] * cd[id1].act;
            }
        }
        for i in 0..nx {
            for j in 0..(ny - 1) {
                let id0 = idx3(i, j, k2);
                let id1 = idx3(i, j + 1, k2);
                let cys = cd[id0].cYs;
                b[id0] += 2.0 * cys * phi_d[idx2(i, j + 1)] * cd[id0].act;
                b[id1] -= 2.0 * cys * phi_d[idx2(i, j)] * cd[id1].act;
            }
        }
    }

    // 2. Outer wall Neumann fluxes
    if let Some(wfn) = wall_grad_fn {
        let pt_at = |i: usize, j: usize, k: usize| {
            let d2 = eta[idx2(i, j)] + h;
            [x[i], y[j], -h + (sig[k] + 1.0) * d2]
        };
        for j in 0..ny {
            for k in 0..nz {
                let d_lo = eta[idx2(0, j)] + h;
                b[idx3(0, j, k)] += -wfn(pt_at(0, j, k))[0] * (wy[j] * ws[k] * d_lo);
                let d_hi = eta[idx2(nx - 1, j)] + h;
                b[idx3(nx - 1, j, k)] += wfn(pt_at(nx - 1, j, k))[0] * (wy[j] * ws[k] * d_hi);
            }
        }
        for i in 0..nx {
            for k in 0..nz {
                let d_lo = eta[idx2(i, 0)] + h;
                b[idx3(i, 0, k)] += -wfn(pt_at(i, 0, k))[1] * (wx[i] * ws[k] * d_lo);
                let d_hi = eta[idx2(i, ny - 1)] + h;
                b[idx3(i, ny - 1, k)] += wfn(pt_at(i, ny - 1, k))[1] * (wx[i] * ws[k] * d_hi);
            }
        }
        for i in 0..nx {
            for j in 0..ny {
                b[idx3(i, j, 0)] += -wfn(pt_at(i, j, 0))[2] * (wx[i] * wy[j]);
            }
        }
    }

    // 3. Immersed hull Neumann flux: -g_hull(hullXB) . hullS
    for id in 0..b.len() {
        let c = cd[id];
        if c.act > 0.5 {
            let hs = c.hullS;
            let s_norm = (hs.x * hs.x + hs.y * hs.y + hs.z * hs.z).sqrt();
            if s_norm > 1.0e-14 {
                let gv = g_hull_fn([c.hullXB.x, c.hullXB.y, c.hullXB.z]);
                b[id] -= gv[0] * hs.x + gv[1] * hs.y + gv[2] * hs.z;
            }
        }
        b[id] *= c.act;
    }
    b
}

// -----------------------------------------------------------------------------
// [1/4] lam_hullwave: 3-Grid Cut-Cell Laplace + PCG Iterative Sensitivity
// -----------------------------------------------------------------------------

fn run_hullwave(rt: &Runtime) -> Result<(bool, Value, Vec<CheckLine>), String> {
    let kernels = hw::HullwaveKernels::new(rt).map_err(|e| e.to_string())?;
    let brick = bake_sphere_brick_hw(A_RAD, 0.005);
    let h_depth_loc = 0.72_f64;
    let hs = [0.06_f64, 0.03, 0.015];
    let iz_exact = (4.0 * PI / 3.0) * MU[2];

    let mut grid_rows = Vec::with_capacity(3);
    let mut iz_vals = [0.0_f64; 3];
    let mut l2_errs = [0.0_f64; 3];
    let mut iz_sign = 1.0_f64;
    let mut med_iter_base = 0.0_f64;
    let mut med_iter_tight = 0.0_f64;

    for (gi, &h) in hs.iter().enumerate() {
        let nx = (0.96 / h).round() as usize + 1;
        let ny = nx;
        let nz = (h_depth_loc / h).round() as usize + 1;
        let n = nx * ny * nz;
        let x: Vec<f64> = (0..nx)
            .map(|i| -0.48 + 0.96 * (i as f64) / ((nx - 1) as f64))
            .collect();
        let y = x.clone();
        let sig: Vec<f64> = (0..nz)
            .map(|k| -1.0 + (k as f64) / ((nz - 1) as f64))
            .collect();
        let eta = vec![0.0_f64; nx * ny];
        let mut phi_d = Vec::with_capacity(nx * ny);
        for &xi in &x {
            for &yj in &y {
                phi_d.push(dipole_phi_mu([xi, yj, 0.0], MU));
            }
        }
        let cd = hw_assemble_cutcell(rt, &kernels, &x, &y, &sig, &eta, h_depth_loc, &brick, CENTER, false)?;
        let rhs = build_cutcell_rhs(
            &x,
            &y,
            &sig,
            &eta,
            h_depth_loc,
            &cd,
            &phi_d,
            |p| dipole_grad_mu(p, MU),
            Some(|p| dipole_grad_mu(p, MU)),
        );
        let phi_num = hw_solve_cutcell(rt, &kernels, &cd, [nx, ny, nz], &rhs, 0, 1.0e-10, 40)?;

        let mut err_sq = 0.0_f64;
        let mut ex_sq = 0.0_f64;
        let mut iz_raw = 0.0_f64;
        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    let id = (i * ny + j) * nz + k;
                    let c = cd[id];
                    if k + 1 < nz && c.phiSdf > 0.0 && c.act > 0.5 {
                        let z = -h_depth_loc + (sig[k] + 1.0) * h_depth_loc;
                        let pe = dipole_phi_mu([x[i], y[j], z], MU);
                        err_sq += (phi_num[id] - pe).powi(2);
                        ex_sq += pe * pe;
                    }
                    if c.act > 0.5 {
                        let hs_v = c.hullS;
                        if (hs_v.x * hs_v.x + hs_v.y * hs_v.y + hs_v.z * hs_v.z).sqrt() > 1.0e-14 {
                            iz_raw += phi_num[id] * hs_v.z;
                        }
                    }
                }
            }
        }
        let l2_rel = (err_sq / ex_sq).sqrt();
        if gi == 0 {
            iz_sign = if iz_raw * iz_exact < 0.0 { -1.0 } else { 1.0 };
        }
        let iz_val = iz_sign * iz_raw;
        iz_vals[gi] = iz_val;
        l2_errs[gi] = l2_rel;
        grid_rows.push(json!({
            "h": h,
            "dims": [nx, ny, nz],
            "n_nodes": n,
            "iz_surface_integral": iz_val,
            "iz_exact": iz_exact,
            "iz_rel_err": (iz_val - iz_exact).abs() / iz_exact.abs(),
            "l2_rel_err": l2_rel,
            "fault": 0,
        }));

        if (h - 0.03).abs() < 1.0e-9 {
            let phi_lo = hw_solve_cutcell(rt, &kernels, &cd, [nx, ny, nz], &rhs, 0, 1.0e-6, 40)?;
            let phi_hi = hw_solve_cutcell(rt, &kernels, &cd, [nx, ny, nz], &rhs, 0, 1.0e-8, 40)?;
            let sum_iz = |phi_arr: &[f64]| -> f64 {
                let mut s = 0.0;
                for (id, c) in cd.iter().enumerate() {
                    if c.act > 0.5 {
                        let hs_v = c.hullS;
                        if (hs_v.x * hs_v.x + hs_v.y * hs_v.y + hs_v.z * hs_v.z).sqrt() > 1.0e-14 {
                            s += phi_arr[id] * hs_v.z;
                        }
                    }
                }
                iz_sign * s
            };
            med_iter_base = sum_iz(&phi_lo);
            med_iter_tight = sum_iz(&phi_hi);
        }
    }

    let conv_l2 = analyze_3grid(hs, l2_errs, 2.0, Some(1.0), false, 0.25)?;
    let conv_iz = analyze_3grid(hs, iz_vals, 2.0, Some(iz_exact.abs()), true, 0.25)?;
    let iter_sens = sensitivity_bound(med_iter_base, med_iter_tight, Some(iz_exact.abs()))?;

    let p_l2_ok = conv_l2.p_observed.is_some_and(|p| p >= 1.5);
    let p_iz_ok = conv_iz.p_observed.is_some_and(|p| p >= 1.5);
    let e4_iz_ok = conv_iz.e4_bias_rel.is_some_and(|e| e <= 0.02);
    let iter_ok = iter_sens.diff_rel.is_some_and(|d| d <= 1.0e-4);
    let passed = p_l2_ok && p_iz_ok && e4_iz_ok && iter_ok;

    let checks = vec![
        if p_l2_ok {
            CheckLine::pass(format!(
                "lam_hullwave L2 order p~ = {:.3} (L2_fine={:.4}%, class={})",
                conv_l2.p_observed.unwrap_or(f64::NAN),
                100.0 * l2_errs[2],
                conv_l2.classification,
            ))
        } else {
            CheckLine::fail(format!(
                "lam_hullwave L2 order p~ = {:?} (< 1.5)",
                conv_l2.p_observed
            ))
        },
        if p_iz_ok && e4_iz_ok {
            CheckLine::pass(format!(
                "lam_hullwave I_z 3-grid: p~ = {:.3}, E4 = {:.3}% (<= 2%)",
                conv_iz.p_observed.unwrap_or(f64::NAN),
                100.0 * conv_iz.e4_bias_rel.unwrap_or(f64::NAN),
            ))
        } else {
            CheckLine::fail(format!(
                "lam_hullwave I_z 3-grid: p~ = {:?}, E4 = {:?}",
                conv_iz.p_observed, conv_iz.e4_bias_rel
            ))
        },
        if iter_ok {
            CheckLine::pass(format!(
                "lam_hullwave PCG iterative sensitivity (1e-6 vs 1e-8): rel_diff = {:.2e} (<= 1e-4)",
                iter_sens.diff_rel.unwrap_or(f64::NAN),
            ))
        } else {
            CheckLine::fail(format!(
                "lam_hullwave PCG iterative sensitivity: rel_diff = {:?}",
                iter_sens.diff_rel
            ))
        },
    ];

    let json_val = json!({
        "solver": "hullwave",
        "grids": grid_rows,
        "l2_convergence": conv_l2.to_json(),
        "iz_convergence": conv_iz.to_json(),
        "iz_exact": iz_exact.abs(),
        "iterative_sensitivity": iter_sens.to_json(),
        "passed": passed,
    });
    Ok((passed, json_val, checks))
}

// -----------------------------------------------------------------------------
// [2/4] lam_les: 3-Grid Taylor-Green Vortex Re=1600 (16^3, 32^3, 64^3) vs DNS
// -----------------------------------------------------------------------------

fn interp_dns(series: &[Value], t_star: f64, key: &str) -> Result<f64, String> {
    if series.is_empty() {
        return Err("empty TGV DNS series".to_string());
    }
    let get = |idx: usize, k: &str| -> Result<f64, String> {
        series[idx][k]
            .as_f64()
            .ok_or_else(|| format!("missing `{k}` in TGV DNS series[{idx}]"))
    };
    if t_star <= get(0, "t_star")? {
        return get(0, key);
    }
    for i in 1..series.len() {
        let t0 = get(i - 1, "t_star")?;
        let t1 = get(i, "t_star")?;
        if t_star >= t0 && t_star <= t1 {
            let v0 = get(i - 1, key)?;
            let v1 = get(i, key)?;
            let w = (t_star - t0) / (t1 - t0).max(1.0e-12);
            return Ok(v0 + w * (v1 - v0));
        }
    }
    get(series.len() - 1, key)
}

fn build_tgv_ce_init(n: usize) -> (Vec<lg::Tuple2_9>, f64, f64) {
    let l_ref = (n as f64) / (2.0 * PI);
    let nu0 = (U0_LBM * l_ref) / RE_TGV;
    let omega0 = 1.0 / (0.5 + 3.0 * nu0);
    let gam0 = 1.0 - omega0;
    let inv_l = 1.0 / l_ref;
    let mut cells = Vec::with_capacity(n * n * n);

    for ix in 0..n {
        let x = 2.0 * PI * (ix as f64) / (n as f64);
        let (sx, cx) = x.sin_cos();
        let c2x = (2.0 * x).cos();
        for iy in 0..n {
            let y = 2.0 * PI * (iy as f64) / (n as f64);
            let (sy, cy) = y.sin_cos();
            let c2y = (2.0 * y).cos();
            for iz in 0..n {
                let z = 2.0 * PI * (iz as f64) / (n as f64);
                let (sz, cz) = z.sin_cos();
                let c2z = (2.0 * z).cos();

                let ux = U0_LBM * sx * cy * cz;
                let uy = -U0_LBM * cx * sy * cz;
                let uz = 0.0_f64;

                let p0 = (U0_LBM * U0_LBM / 16.0) * (c2x + c2y) * (c2z + 2.0);
                let rho = 1.0 + 3.0 * p0;

                let dux_dx = (U0_LBM * inv_l) * cx * cy * cz;
                let dux_dy = -(U0_LBM * inv_l) * sx * sy * cz;
                let dux_dz = -(U0_LBM * inv_l) * sx * cy * sz;
                let duy_dx = (U0_LBM * inv_l) * sx * sy * cz;
                let duy_dy = -(U0_LBM * inv_l) * cx * cy * cz;
                let duy_dz = (U0_LBM * inv_l) * cx * sy * sz;

                let fac = -rho / (3.0 * omega0);
                let pxx = fac * (2.0 * dux_dx);
                let pyy = fac * (2.0 * duy_dy);
                let pzz = 0.0_f64;
                let pxy = fac * (dux_dy + duy_dx);
                let pxz = fac * dux_dz;
                let pyz = fac * duy_dz;
                let tr3 = (pxx + pyy + pzz) / 3.0;

                let u2 = ux * ux + uy * uy + uz * uz;
                let b0 = 1.0 - 1.5 * u2;

                let ep = |wr: f64, cu: f64, f1_val: f64| -> (f32, f32) {
                    let ev = wr * (b0 + 4.5 * cu * cu) + gam0 * f1_val;
                    let od = 3.0 * wr * cu;
                    ((ev + od) as f32, (ev - od) as f32)
                };

                let f0 = ((1.0 / 3.0) * rho * b0 + gam0 * (-1.5 * tr3)) as f32;
                let w_ax = (1.0 / 18.0) * rho;
                let w_ed = (1.0 / 36.0) * rho;
                let (fxp, fxm) = ep(w_ax, ux, 0.25 * (pxx - tr3));
                let (fyp, fym) = ep(w_ax, uy, 0.25 * (pyy - tr3));
                let (fzp, fzm) = ep(w_ax, uz, 0.25 * (pzz - tr3));

                let bxy = pxx + pyy - tr3;
                let bxz = pxx + pzz - tr3;
                let byz = pyy + pzz - tr3;
                let (xy_pp, xy_mm) = ep(w_ed, ux + uy, 0.125 * (bxy + 2.0 * pxy));
                let (xy_pm, xy_mp) = ep(w_ed, ux - uy, 0.125 * (bxy - 2.0 * pxy));
                let (xz_pp, xz_mm) = ep(w_ed, ux + uz, 0.125 * (bxz + 2.0 * pxz));
                let (xz_pm, xz_mp) = ep(w_ed, ux - uz, 0.125 * (bxz - 2.0 * pxz));
                let (yz_pp, yz_mm) = ep(w_ed, uy + uz, 0.125 * (byz + 2.0 * pyz));
                let (yz_pm, yz_mp) = ep(w_ed, uy - uz, 0.125 * (byz - 2.0 * pyz));

                cells.push(lg::Tuple2_9 {
                    _1: lg::Tuple2 {
                        _1: f0,
                        _2: lg::Tuple2_2 {
                            _1: lg::LbmAxis3 {
                                x: lg::Complex { re: fxp, im: fxm },
                                y: lg::Complex { re: fyp, im: fym },
                                z: lg::Complex { re: fzp, im: fzm },
                            },
                            _2: lg::LbmAxis3_2 {
                                x: lg::ComplexPair {
                                    p: lg::Complex { re: xy_pp, im: xy_mm },
                                    m: lg::Complex { re: xy_pm, im: xy_mp },
                                },
                                y: lg::ComplexPair {
                                    p: lg::Complex { re: xz_pp, im: xz_mm },
                                    m: lg::Complex { re: xz_pm, im: xz_mp },
                                },
                                z: lg::ComplexPair {
                                    p: lg::Complex { re: yz_pp, im: yz_mm },
                                    m: lg::Complex { re: yz_pm, im: yz_mp },
                                },
                            },
                        },
                    },
                    _2: lg::Tuple2_10 {
                        _1: lg::Vec3 {
                            x: ux as f32,
                            y: uy as f32,
                            z: uz as f32,
                        },
                        _2: 0.0,
                    },
                });
            }
        }
    }
    (cells, nu0, l_ref)
}

fn analyze_les_tgv(cells: &[lg::Tuple2_9], n: usize, l_ref: f64) -> (f64, f64) {
    let n3 = n * n * n;
    let mut ux = vec![0.0_f64; n3];
    let mut uy = vec![0.0_f64; n3];
    let mut uz = vec![0.0_f64; n3];
    let mut ek_sum = 0.0_f64;

    for (idx, c) in cells.iter().enumerate() {
        let f0 = c._1._1 as f64;
        let ax = c._1._2._1;
        let ed = c._1._2._2;
        let f1 = ax.x.re as f64;
        let f2 = ax.x.im as f64;
        let f3 = ax.y.re as f64;
        let f4 = ax.y.im as f64;
        let f5 = ax.z.re as f64;
        let f6 = ax.z.im as f64;
        let f7 = ed.x.p.re as f64;
        let f8 = ed.x.p.im as f64;
        let f9 = ed.x.m.re as f64;
        let f10 = ed.x.m.im as f64;
        let f11 = ed.y.p.re as f64;
        let f12 = ed.y.p.im as f64;
        let f13 = ed.y.m.re as f64;
        let f14 = ed.y.m.im as f64;
        let f15 = ed.z.p.re as f64;
        let f16 = ed.z.p.im as f64;
        let f17 = ed.z.m.re as f64;
        let f18 = ed.z.m.im as f64;

        let rho_raw = f0 + f1 + f2 + f3 + f4 + f5 + f6 + f7 + f8 + f9 + f10 + f11 + f12 + f13 + f14 + f15 + f16 + f17 + f18;
        let rho = crate::max_or_nan(rho_raw, 1.0e-12);
        let vx = ((f1 - f2) + (f7 - f8 + f9 - f10) + (f11 - f12 + f13 - f14)) / rho;
        let vy = ((f3 - f4) + (f7 - f8 - f9 + f10) + (f15 - f16 + f17 - f18)) / rho;
        let vz = ((f5 - f6) + (f11 - f12 - f13 + f14) + (f15 - f16 - f17 + f18)) / rho;
        ux[idx] = vx;
        uy[idx] = vy;
        uz[idx] = vz;
        ek_sum += rho * (vx * vx + vy * vy + vz * vz);
    }
    let ek_norm = 0.5 * (ek_sum / (n3 as f64)) / (U0_LBM * U0_LBM);

    let at = |ix: usize, iy: usize, iz: usize| (ix * n + iy) * n + iz;
    let mut w2_sum = 0.0_f64;
    for ix in 0..n {
        let ixp = (ix + 1) % n;
        let ixm = (ix + n - 1) % n;
        for iy in 0..n {
            let iyp = (iy + 1) % n;
            let iym = (iy + n - 1) % n;
            for iz in 0..n {
                let izp = (iz + 1) % n;
                let izm = (iz + n - 1) % n;
                let duz_dy = 0.5 * (uz[at(ix, iyp, iz)] - uz[at(ix, iym, iz)]);
                let duy_dz = 0.5 * (uy[at(ix, iy, izp)] - uy[at(ix, iy, izm)]);
                let dux_dz = 0.5 * (ux[at(ix, iy, izp)] - ux[at(ix, iy, izm)]);
                let duz_dx = 0.5 * (uz[at(ixp, iy, iz)] - uz[at(ixm, iy, iz)]);
                let duy_dx = 0.5 * (uy[at(ixp, iy, iz)] - uy[at(ixm, iy, iz)]);
                let dux_dy = 0.5 * (ux[at(ix, iyp, iz)] - ux[at(ix, iym, iz)]);
                let wx = duz_dy - duy_dz;
                let wy = dux_dz - duz_dx;
                let wz = duy_dx - dux_dy;
                w2_sum += wx * wx + wy * wy + wz * wz;
            }
        }
    }
    let scale_t = l_ref / U0_LBM;
    let enst_norm = 0.5 * (w2_sum / (n3 as f64)) * (scale_t * scale_t);
    (ek_norm, enst_norm)
}

fn run_les(rt: &Runtime, opts: &ValidateOptions) -> Result<(bool, Value, Vec<CheckLine>), String> {
    let kernels = lg::LesKernels::new(rt).map_err(|e| e.to_string())?;
    let dns_json = load_json(&opts.repo_root, "lam_les/tgv_dns_re1600_ref.json")
        .or_else(|_| load_json(&opts.repo_root, "validation/tgv_dns_re1600_ref.json"))?;
    let series = dns_json["series"]
        .as_array()
        .ok_or_else(|| "missing `series` array in tgv_dns_re1600_ref.json".to_string())?;

    let base_steps_16 = 64usize;
    let t_star_exact = (base_steps_16 as f64) * U0_LBM / (16.0 / (2.0 * PI));
    let ek_dns = interp_dns(series, t_star_exact, "ek")?;
    let enst_dns = interp_dns(series, t_star_exact, "enst")?;

    let ns = [16usize, 32, 64];
    let hs = [2.0 * PI / 16.0, 2.0 * PI / 32.0, 2.0 * PI / 64.0];
    let mut ek_vals = [0.0_f64; 3];
    let mut enst_vals = [0.0_f64; 3];
    let mut grid_rows = Vec::with_capacity(3);

    for (gi, &n) in ns.iter().enumerate() {
        let n_cells = n * n * n;
        let (init_cells, nu0, l_ref) = build_tgv_ce_init(n);
        let t_conv = l_ref / U0_LBM;
        let n_steps = base_steps_16 * (n / 16);
        let t_star_actual = (n_steps as f64) / t_conv;

        let mut state = rt
            .buffer_from_slice(&init_cells)
            .map_err(|e| e.to_string())?;
        let bc_fluid = rt.alloc_zeroed::<i32>(n_cells).map_err(|e| e.to_string())?;
        let ctx = pack_les_ctx([n, n, n], nu0, 0.98, LesSgsModel::Vreman, [0.0; 3], 0.0);

        for _ in 0..n_steps {
            state = kernels
                .les4_d3q19_les_step(&state, &bc_fluid, ctx)
                .map_err(|e| e.to_string())?;
        }
        let final_cells = state.to_vec();
        let (ek, enst) = analyze_les_tgv(&final_cells, n, l_ref);
        ek_vals[gi] = ek;
        enst_vals[gi] = enst;
        grid_rows.push(json!({
            "N": n,
            "h": 2.0 * PI / (n as f64),
            "steps": n_steps,
            "t_star": crate::round_dp(t_star_actual, 5),
            "ek": ek,
            "enst": enst,
            "ek_dns": ek_dns,
            "enst_dns": enst_dns,
            "ek_rel_err": (ek - ek_dns).abs() / ek_dns,
            "enst_rel_err": (enst - enst_dns).abs() / enst_dns,
        }));
    }

    let conv_ek = analyze_3grid(hs, ek_vals, 2.0, Some(ek_dns), false, 0.25)?;
    let conv_enst = analyze_3grid(hs, enst_vals, 2.0, Some(enst_dns), false, 0.25)?;

    let p_ek_ok = conv_ek.p_observed.is_some_and(|p| p >= 1.5);
    let p_enst_ok = conv_enst.p_observed.is_some_and(|p| p >= 1.0);
    let e4_ek_ok = conv_ek.e4_bias_rel.is_some_and(|e| e <= 0.02);
    let e4_enst_ok = conv_enst.e4_bias_rel.is_some_and(|e| e <= 0.20);
    let passed = p_ek_ok && p_enst_ok && e4_ek_ok && e4_enst_ok;

    let checks = vec![
        if p_ek_ok && e4_ek_ok {
            CheckLine::pass(format!(
                "lam_les TGV Ek 3-grid (16-32-64^3): p~ = {:.3}, Ek_64={:.6} (DNS={:.6}), E4 = {:.3}%",
                conv_ek.p_observed.unwrap_or(f64::NAN),
                ek_vals[2],
                ek_dns,
                100.0 * conv_ek.e4_bias_rel.unwrap_or(f64::NAN),
            ))
        } else {
            CheckLine::fail(format!(
                "lam_les TGV Ek 3-grid: p~ = {:?}, E4 = {:?}",
                conv_ek.p_observed, conv_ek.e4_bias_rel
            ))
        },
        if p_enst_ok && e4_enst_ok {
            CheckLine::pass(format!(
                "lam_les TGV Enstrophy 3-grid: p~ = {:.3}, Enst_64={:.4} (DNS={:.4}), E4 = {:.3}%",
                conv_enst.p_observed.unwrap_or(f64::NAN),
                enst_vals[2],
                enst_dns,
                100.0 * conv_enst.e4_bias_rel.unwrap_or(f64::NAN),
            ))
        } else {
            CheckLine::fail(format!(
                "lam_les TGV Enstrophy 3-grid: p~ = {:?}, E4 = {:?}",
                conv_enst.p_observed, conv_enst.e4_bias_rel
            ))
        },
    ];

    let json_val = json!({
        "solver": "les",
        "t_star": crate::round_dp(t_star_exact, 5),
        "ek_dns": ek_dns,
        "enst_dns": enst_dns,
        "grids": grid_rows,
        "ek_convergence": conv_ek.to_json(),
        "enst_convergence": conv_enst.to_json(),
        "passed": passed,
    });
    Ok((passed, json_val, checks))
}

// -----------------------------------------------------------------------------
// [3/4] lam_interfoam: 3-Grid Standing Wave + MG vs MG-PCG + dt/2 Sensitivity
// -----------------------------------------------------------------------------

struct WaveCaseMetrics {
    dims: [usize; 3],
    dx: f64,
    dt: f64,
    steps: usize,
    poisson: &'static str,
    vol_drift_rel: f64,
    e0_per_m: f64,
    water_vol: f64,
    ke_per_m: f64,
    pe_per_m: f64,
    etot_per_m: f64,
    eta_rms: f64,
    energy_retention: f64,
    all_finite: bool,
}

impl WaveCaseMetrics {
    fn to_json(&self) -> Value {
        json!({
            "dims": self.dims,
            "dx": self.dx,
            "dt": self.dt,
            "steps": self.steps,
            "t_final": (self.steps as f64) * self.dt,
            "poisson": self.poisson,
            "vol_drift_rel": self.vol_drift_rel,
            "e0_per_m": self.e0_per_m,
            "water_vol": self.water_vol,
            "ke_per_m": self.ke_per_m,
            "pe_per_m": self.pe_per_m,
            "etot_per_m": self.etot_per_m,
            "eta_rms": self.eta_rms,
            "energy_retention": self.energy_retention,
            "all_finite": self.all_finite,
        })
    }
}

fn interfoam_cells_all_finite(cells: &[ifg::Tuple2_7]) -> bool {
    cells.iter().all(|c| {
        c._1._1._1.re.is_finite()
            && c._1._1._1.im.is_finite()
            && c._1._1._2.re.is_finite()
            && c._1._1._2.im.is_finite()
            && c._1._2.re.is_finite()
            && c._1._2.im.is_finite()
            && c._2._1.x.is_finite()
            && c._2._1.y.is_finite()
            && c._2._1.z.is_finite()
            && c._2._2._1.x.is_finite()
            && c._2._2._1.y.is_finite()
            && c._2._2._1.z.is_finite()
            && c._2._2._2.x.is_finite()
            && c._2._2._2.y.is_finite()
            && c._2._2._2.z.is_finite()
    })
}

fn seakeeping_cells_all_finite(cells: &[sk::Tuple2]) -> bool {
    cells.iter().all(|c| {
        c._1._1._1.re.is_finite()
            && c._1._1._1.im.is_finite()
            && c._1._1._2.is_finite()
            && c._1._2.re.is_finite()
            && c._1._2.im.is_finite()
            && c._2._1.x.is_finite()
            && c._2._1.y.is_finite()
            && c._2._1.z.is_finite()
            && c._2._2._1.x.is_finite()
            && c._2._2._1.y.is_finite()
            && c._2._2._1.z.is_finite()
            && c._2._2._2._1.x.is_finite()
            && c._2._2._2._1.y.is_finite()
            && c._2._2._2._1.z.is_finite()
            && c._2._2._2._2.x.is_finite()
            && c._2._2._2._2.y.is_finite()
            && c._2._2._2._2.z.is_finite()
    })
}

fn interfoam_wave_metrics(cells: &[ifg::Tuple2_7], dims: [usize; 3], dx: f64) -> (f64, f64, f64, f64) {
    let [nx, ny, nz] = dims;
    let width_y = (ny as f64) * dx;
    let cell_vol = dx.powi(3);
    let mut vol_w = 0.0_f64;
    let mut ke_sum = 0.0_f64;
    let mut col_h = vec![0.0_f64; nx * ny];

    for ix in 0..nx {
        for iy in 0..ny {
            let mut h_col = 0.0_f64;
            for iz in 0..nz {
                let c = cells[(ix * ny + iy) * nz + iz];
                let a = c._1._1._1.re as f64;
                let bc = c._1._1._2.im as f64;
                if bc > -0.5 {
                    let u = c._2._1;
                    let u2 = (u.x as f64).powi(2) + (u.y as f64).powi(2) + (u.z as f64).powi(2);
                    vol_w += a * cell_vol;
                    ke_sum += a * u2;
                }
                if iz >= 1 && iz + 1 < nz {
                    h_col += a * dx;
                }
            }
            col_h[ix * ny + iy] = h_col;
        }
    }
    let ke = 0.5 * RHO_W * ke_sum * cell_vol / width_y;
    let mean_h = col_h.iter().sum::<f64>() / (col_h.len() as f64);
    let eta_ms = col_h.iter().map(|&h| (h - mean_h).powi(2)).sum::<f64>() / (col_h.len() as f64);
    let pe = 0.5 * RHO_W * G * eta_ms * ((nx as f64) * dx);
    (vol_w, ke, pe, eta_ms.sqrt())
}

#[allow(clippy::too_many_arguments)]
fn run_interfoam_wave_case(
    rt: &Runtime,
    kernels: &ifg::InterfoamKernels,
    nx: usize,
    ny: usize,
    nz_int: usize,
    dx: f64,
    dt: f64,
    t_final: f64,
    use_pcg: bool,
) -> Result<WaveCaseMetrics, String> {
    let nz = nz_int + 2;
    let dims = [nx, ny, nz];
    let n_cells = nx * ny * nz;
    let lx = (nx as f64) * dx;
    let h_water = 0.5 * (nz_int as f64) * dx;
    let k_wave = 2.0 * PI / lx;
    let amp = 0.06_f64;

    let mut init_cells = Vec::with_capacity(n_cells);
    for ix in 0..nx {
        let x = ((ix as f64) + 0.5) * dx;
        let eta0 = amp * (k_wave * x).cos();
        for _iy in 0..ny {
            for iz in 0..nz {
                let z = ((iz as f64) - 0.5) * dx;
                let gz = G * (z - h_water);
                let bc = if iz == 0 {
                    -1.0
                } else if iz == nz - 1 {
                    -2.0
                } else {
                    0.0
                };
                let fl = if bc > -0.5 { 1.0 } else { 0.0 };
                let alpha = (0.5 + (h_water + eta0 - z) / dx).clamp(0.0, 1.0) * fl;
                init_cells.push(make_sdf_cell(
                    alpha,
                    1.0e-6 * fl,
                    gz,
                    bc,
                    10.0,
                    0.0,
                    [0.0, 0.0, 0.0],
                    0.0,
                    [1.0, 1.0, 1.0],
                ));
            }
        }
    }
    let (vol0, ke0, pe0, _) = interfoam_wave_metrics(&init_cells, dims, dx);
    let e0 = ke0 + pe0;

    let mut grid = rt
        .buffer_from_slice(&init_cells)
        .map_err(|e| e.to_string())?;
    let mut kw = rt
        .alloc_zeroed::<ifg::Complex>(n_cells)
        .map_err(|e| e.to_string())?;
    let dims_raw = pack_if_dims(dims);
    let cfg = pack_if_cfg(dt, dx, 0.0, 1.0, 0.78, 0.58);
    let lvls = mg_level_dims(nx, ny, nz);
    let s1 = rt
        .alloc_zeroed::<i32>(lvls[1][0] * lvls[1][1] * lvls[1][2])
        .map_err(|e| e.to_string())?;
    let s2 = rt
        .alloc_zeroed::<i32>(lvls[2][0] * lvls[2][1] * lvls[2][2])
        .map_err(|e| e.to_string())?;
    let s3 = rt
        .alloc_zeroed::<i32>(lvls[3][0] * lvls[3][1] * lvls[3][2])
        .map_err(|e| e.to_string())?;
    let s4 = rt
        .alloc_zeroed::<i32>(lvls[4][0] * lvls[4][1] * lvls[4][2])
        .map_err(|e| e.to_string())?;

    let n_steps = (t_final / dt).round().max(1.0) as usize;
    for _ in 0..n_steps {
        let (g2, kw_next) = kernels
            .if2_sdf_mom_sst_predict(&grid, &kw, dims_raw, cfg)
            .map_err(|e| e.to_string())?;
        kw = kw_next;
        let g3 = kernels
            .if3_sdf_prgh_rhs_init(&g2, dims_raw, cfg)
            .map_err(|e| e.to_string())?;
        let g4 = if use_pcg {
            kernels
                .if4_sdf_prgh_poisson_pcg(&g3, dims_raw, cfg)
                .map_err(|e| e.to_string())?
        } else {
            kernels
                .if4_sdf_prgh_mg(&g3, dims_raw, cfg, &s1, &s2, &s3, &s4)
                .map_err(|e| e.to_string())?
        };
        grid = kernels
            .if5_sdf_plic_vof_vel_step(&g4, dims_raw, cfg)
            .map_err(|e| e.to_string())?;
    }

    let final_cells = grid.to_vec();
    let all_finite = interfoam_cells_all_finite(&final_cells);
    let (vol1, ke1, pe1, eta_rms) = interfoam_wave_metrics(&final_cells, dims, dx);
    let etot1 = ke1 + pe1;
    let vol_drift = (vol1 - vol0).abs() / crate::max_or_nan(vol0, 1.0e-12);
    Ok(WaveCaseMetrics {
        dims,
        dx,
        dt,
        steps: n_steps,
        poisson: if use_pcg {
            "if4_sdf_prgh_poisson_pcg"
        } else {
            "if4_sdf_prgh_mg"
        },
        vol_drift_rel: vol_drift,
        e0_per_m: e0,
        water_vol: vol1,
        ke_per_m: ke1,
        pe_per_m: pe1,
        etot_per_m: etot1,
        eta_rms,
        energy_retention: etot1 / crate::max_or_nan(e0, 1.0e-12),
        all_finite,
    })
}

fn run_interfoam(rt: &Runtime) -> Result<(bool, Value, Vec<CheckLine>), String> {
    let kernels = ifg::InterfoamKernels::new(rt).map_err(|e| e.to_string())?;
    let t_final = 0.24_f64;
    let dt_med = 0.003_f64;
    let specs = [
        (16usize, 4usize, 12usize, 0.10_f64, 2.0 * dt_med),
        (32, 4, 24, 0.05, dt_med),
        (64, 4, 48, 0.025, 0.5 * dt_med),
    ];

    let mut rows = Vec::with_capacity(3);
    let mut hs = [0.0_f64; 3];
    let mut ke_vals = [0.0_f64; 3];
    let mut etot_vals = [0.0_f64; 3];
    for (gi, &(nx, ny, nz_int, dx, dt_g)) in specs.iter().enumerate() {
        let m = run_interfoam_wave_case(rt, &kernels, nx, ny, nz_int, dx, dt_g, t_final, true)?;
        hs[gi] = dx;
        ke_vals[gi] = m.ke_per_m;
        etot_vals[gi] = m.etot_per_m;
        rows.push(m);
    }
    let med_mg = run_interfoam_wave_case(rt, &kernels, 32, 4, 24, 0.05, dt_med, t_final, false)?;
    let med_dt2 =
        run_interfoam_wave_case(rt, &kernels, 32, 4, 24, 0.05, 0.5 * dt_med, t_final, true)?;

    let conv_ke = analyze_3grid(hs, ke_vals, 2.0, None, true, 0.25)?;
    let conv_etot = analyze_3grid(hs, etot_vals, 2.0, None, true, 0.25)?;
    let iter_ke = sensitivity_bound(med_mg.ke_per_m, rows[1].ke_per_m, None)?;
    let iter_etot = sensitivity_bound(med_mg.etot_per_m, rows[1].etot_per_m, None)?;
    let temp_ke = sensitivity_bound(rows[1].ke_per_m, med_dt2.ke_per_m, None)?;
    let temp_etot = sensitivity_bound(rows[1].etot_per_m, med_dt2.etot_per_m, None)?;

    let max_vol_drift = rows
        .iter()
        .chain([&med_mg, &med_dt2])
        .fold(0.0_f64, |acc, r| crate::max_or_nan(acc, r.vol_drift_rel));

    let all_finite = rows.iter().chain([&med_mg, &med_dt2]).all(|r| r.all_finite);
    let ret_ok = (rows[2].energy_retention - 1.0).abs() <= 0.05;
    let e4_ke_ok = conv_ke.e4_bias_rel.is_some_and(|e| e <= 0.15);
    let e4_etot_ok = conv_etot.e4_bias_rel.is_some_and(|e| e <= 0.15);
    let iter_ok = iter_etot.diff_rel.is_some_and(|d| d <= 0.02);
    let temp_ok = temp_etot.diff_rel.is_some_and(|d| d <= 0.02);
    let vol_ok = all_finite && max_vol_drift.is_finite() && max_vol_drift <= 1.0e-4;
    let passed = all_finite && ret_ok && e4_ke_ok && e4_etot_ok && iter_ok && temp_ok && vol_ok;

    let checks = vec![
        if ret_ok && e4_etot_ok && e4_ke_ok {
            CheckLine::pass(format!(
                "lam_interfoam 3-grid standing wave: ret={:.2}%, E4(Etot)={:.2}%, E4(KE)={:.2}% (<= 15%)",
                100.0 * rows[2].energy_retention,
                100.0 * conv_etot.e4_bias_rel.unwrap_or(f64::NAN),
                100.0 * conv_ke.e4_bias_rel.unwrap_or(f64::NAN),
            ))
        } else {
            CheckLine::fail(format!(
                "lam_interfoam 3-grid standing wave: ret={:.2}%, E4(Etot)={:?}, E4(KE)={:?}",
                100.0 * rows[2].energy_retention,
                conv_etot.e4_bias_rel,
                conv_ke.e4_bias_rel,
            ))
        },
        if iter_ok && temp_ok && vol_ok {
            CheckLine::pass(format!(
                "lam_interfoam sensitivities: iter={:.2}%, dt/2={:.2}% (<= 2%), vol_drift={:.2e}",
                100.0 * iter_etot.diff_rel.unwrap_or(f64::NAN),
                100.0 * temp_etot.diff_rel.unwrap_or(f64::NAN),
                max_vol_drift,
            ))
        } else {
            CheckLine::fail(format!(
                "lam_interfoam sensitivities: iter={:?}, dt/2={:?}, vol_drift={:.2e}",
                iter_etot.diff_rel, temp_etot.diff_rel, max_vol_drift
            ))
        },
    ];

    let json_val = json!({
        "solver": "interfoam",
        "t_final": t_final,
        "dt_base": dt_med,
        "grids": rows.iter().map(|r| r.to_json()).collect::<Vec<_>>(),
        "ke_convergence": conv_ke.to_json(),
        "etot_convergence": conv_etot.to_json(),
        "iterative_mg": med_mg.to_json(),
        "iterative_sensitivity_etot": iter_etot.to_json(),
        "iterative_sensitivity_ke": iter_ke.to_json(),
        "temporal_dt2": med_dt2.to_json(),
        "temporal_sensitivity_etot": temp_etot.to_json(),
        "temporal_sensitivity_ke": temp_ke.to_json(),
        "max_vol_drift_rel": max_vol_drift,
        "passed": passed,
    });
    Ok((passed, json_val, checks))
}

// -----------------------------------------------------------------------------
// [4/4] lam_seakeeping: 3-Grid Standing Wave + MG vs MG-PCG + dt/2 Sensitivity
// -----------------------------------------------------------------------------

fn seakeeping_wave_metrics(cells: &[sk::Tuple2], dims: [usize; 3], dx: f64) -> (f64, f64, f64, f64) {
    let [nx, ny, nz] = dims;
    let width_y = (ny as f64) * dx;
    let cell_vol = dx.powi(3);
    let mut vol_w = 0.0_f64;
    let mut ke_sum = 0.0_f64;
    let mut col_h = vec![0.0_f64; nx * ny];

    for ix in 0..nx {
        for iy in 0..ny {
            let mut h_col = 0.0_f64;
            for iz in 0..nz {
                let c = cells[(ix * ny + iy) * nz + iz];
                let a = c._1._1._1.re as f64;
                let bc = c._1._1._2 as f64;
                if bc > -1.125 {
                    let u = c._2._2._1;
                    let u2 = (u.x as f64).powi(2) + (u.y as f64).powi(2) + (u.z as f64).powi(2);
                    vol_w += a * cell_vol;
                    ke_sum += a * u2;
                }
                if iz >= 1 && iz + 1 < nz {
                    h_col += a * dx;
                }
            }
            col_h[ix * ny + iy] = h_col;
        }
    }
    let ke = 0.5 * RHO_W * ke_sum * cell_vol / width_y;
    let mean_h = col_h.iter().sum::<f64>() / (col_h.len() as f64);
    let eta_ms = col_h.iter().map(|&h| (h - mean_h).powi(2)).sum::<f64>() / (col_h.len() as f64);
    let pe = 0.5 * RHO_W * G * eta_ms * ((nx as f64) * dx);
    (vol_w, ke, pe, eta_ms.sqrt())
}

#[allow(clippy::too_many_arguments)]
fn run_seakeeping_wave_case(
    rt: &Runtime,
    kernels: &sk::SeakeepingKernels,
    nx: usize,
    ny: usize,
    nz_int: usize,
    dx: f64,
    dt: f64,
    t_final: f64,
    use_pcg: bool,
) -> Result<WaveCaseMetrics, String> {
    let nz = nz_int + 2;
    let dims = [nx, ny, nz];
    let n_cells = nx * ny * nz;
    let lx = (nx as f64) * dx;
    let h_water = 0.5 * (nz_int as f64) * dx;
    let k_wave = 2.0 * PI / lx;
    let amp = 0.06_f64;

    let mut init_cells = Vec::with_capacity(n_cells);
    for ix in 0..nx {
        let x = ((ix as f64) + 0.5) * dx;
        let eta0 = amp * (k_wave * x).cos();
        for iy in 0..ny {
            let y = ((iy as f64) - 0.5 * ((ny - 1) as f64)) * dx;
            for iz in 0..nz {
                let z = ((iz as f64) - 0.5 - 0.5 * (nz_int as f64)) * dx;
                let bc = if iz == 0 {
                    -1.25f32
                } else if iz == nz - 1 {
                    -2.0f32
                } else {
                    0.0f32
                };
                let fl = if bc > -1.125 { 1.0_f64 } else { 0.0_f64 };
                let alpha = (0.5 + (eta0 - z) / dx).clamp(0.0, 1.0) * fl;
                init_cells.push(sk::Tuple2 {
                    _1: sk::Tuple2_2 {
                        _1: sk::Tuple2_3 {
                            _1: sk::Complex {
                                re: alpha as f32,
                                im: (1.0e-6 * fl) as f32,
                            },
                            _2: bc,
                        },
                        _2: sk::Complex { re: 10.0, im: 0.0 },
                    },
                    _2: sk::Tuple2_4 {
                        _1: sk::Vec3 {
                            x: x as f32,
                            y: y as f32,
                            z: z as f32,
                        },
                        _2: sk::Tuple2_5 {
                            _1: sk::Vec3::default(),
                            _2: sk::Tuple2_6 {
                                _1: sk::Vec3::default(),
                                _2: sk::Vec3 {
                                    x: 1.0,
                                    y: 1.0,
                                    z: 1.0,
                                },
                            },
                        },
                    },
                });
            }
        }
    }
    let (vol0, ke0, pe0, _) = seakeeping_wave_metrics(&init_cells, dims, dx);
    let e0 = ke0 + pe0;

    let mut grid = rt
        .buffer_from_slice(&init_cells)
        .map_err(|e| e.to_string())?;
    let mut kw = rt
        .alloc_zeroed::<sk::Complex>(n_cells)
        .map_err(|e| e.to_string())?;
    let dims_tup = sk::Tuple2_7 {
        _1: nx as i32,
        _2: sk::Tuple2_8 {
            _1: ny as i32,
            _2: nz as i32,
        },
    };
    let sk_cfg = sk::Tuple2_9 {
        _1: sk::Tuple2_10 {
            _1: sk::Tuple2_11 {
                _1: sk::Complex {
                    re: dt as f32,
                    im: dx as f32,
                },
                _2: sk::Tuple2_12 {
                    _1: sk::Complex { re: 0.0, im: 1.0 },
                    _2: sk::Complex { re: 0.78, im: 0.42 },
                },
            },
            _2: sk::Tuple2_13 {
                _1: sk::Tuple2_14::default(),
                _2: h_water as f32,
            },
        },
        _2: sk::Tuple2_16 {
            _1: sk::Tuple2_17 {
                _1: sk::Tuple2_12 {
                    _1: sk::Complex { re: 0.2, im: 0.1 },
                    _2: sk::Complex { re: 0.1, im: 0.1 },
                },
                _2: sk::Complex {
                    re: 0.0,
                    im: (0.85 * dx) as f32,
                },
            },
            _2: sk::Tuple2_18 {
                _1: sk::Tuple2_19 {
                    _1: sk::Vec3 {
                        x: 0.0,
                        y: 0.0,
                        z: 50.0,
                    },
                    _2: sk::Tuple2_12 {
                        _1: sk::Complex { re: 1.0, im: 0.0 },
                        _2: sk::Complex { re: 0.0, im: 0.0 },
                    },
                },
                _2: sk::Tuple2_6::default(),
            },
        },
    };
    let sk_sea = sk::Tuple2_20::default();

    let lvls = mg_level_dims(nx, ny, nz);
    let s1 = rt
        .alloc_zeroed::<i32>(lvls[1][0] * lvls[1][1] * lvls[1][2])
        .map_err(|e| e.to_string())?;
    let s2 = rt
        .alloc_zeroed::<i32>(lvls[2][0] * lvls[2][1] * lvls[2][2])
        .map_err(|e| e.to_string())?;
    let s3 = rt
        .alloc_zeroed::<i32>(lvls[3][0] * lvls[3][1] * lvls[3][2])
        .map_err(|e| e.to_string())?;
    let s4 = rt
        .alloc_zeroed::<i32>(lvls[4][0] * lvls[4][1] * lvls[4][2])
        .map_err(|e| e.to_string())?;

    let n_steps = (t_final / dt).round().max(1.0) as usize;
    for _ in 0..n_steps {
        let g1 = kernels
            .sk1_plic_advect(&grid, dims_tup, sk_cfg, sk_sea)
            .map_err(|e| e.to_string())?;
        let (g2, kw_next) = kernels
            .sk2_mom_sst_predict(&g1, &kw, dims_tup, sk_cfg, sk_sea)
            .map_err(|e| e.to_string())?;
        kw = kw_next;
        let g3 = kernels
            .sk3_prgh_rhs_init(&g2, dims_tup, sk_cfg, sk_sea)
            .map_err(|e| e.to_string())?;
        let g4 = if use_pcg {
            kernels
                .sk4_prgh_poisson_pcg(&g3, dims_tup, sk_cfg, sk_sea)
                .map_err(|e| e.to_string())?
        } else {
            kernels
                .sk4_prgh_mg(&g3, dims_tup, sk_cfg, sk_sea, &s1, &s2, &s3, &s4)
                .map_err(|e| e.to_string())?
        };
        grid = kernels
            .sk5_vel_correct(&g4, dims_tup, sk_cfg, sk_sea)
            .map_err(|e| e.to_string())?;
    }

    let final_cells = grid.to_vec();
    let all_finite = seakeeping_cells_all_finite(&final_cells);
    let (vol1, ke1, pe1, eta_rms) = seakeeping_wave_metrics(&final_cells, dims, dx);
    let etot1 = ke1 + pe1;
    let vol_drift = (vol1 - vol0).abs() / crate::max_or_nan(vol0, 1.0e-12);
    Ok(WaveCaseMetrics {
        dims,
        dx,
        dt,
        steps: n_steps,
        poisson: if use_pcg {
            "sk4_prgh_poisson_pcg"
        } else {
            "sk4_prgh_mg"
        },
        vol_drift_rel: vol_drift,
        e0_per_m: e0,
        water_vol: vol1,
        ke_per_m: ke1,
        pe_per_m: pe1,
        etot_per_m: etot1,
        eta_rms,
        energy_retention: etot1 / crate::max_or_nan(e0, 1.0e-12),
        all_finite,
    })
}

fn run_seakeeping(rt: &Runtime) -> Result<(bool, Value, Vec<CheckLine>), String> {
    let kernels = sk::SeakeepingKernels::new(rt).map_err(|e| e.to_string())?;
    let t_final = 0.24_f64;
    let dt_med = 0.003_f64;
    let specs = [
        (16usize, 4usize, 12usize, 0.10_f64, 2.0 * dt_med),
        (32, 4, 24, 0.05, dt_med),
        (64, 4, 48, 0.025, 0.5 * dt_med),
    ];

    let mut rows = Vec::with_capacity(3);
    let mut hs = [0.0_f64; 3];
    let mut ke_vals = [0.0_f64; 3];
    let mut etot_vals = [0.0_f64; 3];
    for (gi, &(nx, ny, nz_int, dx, dt_g)) in specs.iter().enumerate() {
        let m = run_seakeeping_wave_case(rt, &kernels, nx, ny, nz_int, dx, dt_g, t_final, true)?;
        hs[gi] = dx;
        ke_vals[gi] = m.ke_per_m;
        etot_vals[gi] = m.etot_per_m;
        rows.push(m);
    }
    let med_mg = run_seakeeping_wave_case(rt, &kernels, 32, 4, 24, 0.05, dt_med, t_final, false)?;
    let med_dt2 =
        run_seakeeping_wave_case(rt, &kernels, 32, 4, 24, 0.05, 0.5 * dt_med, t_final, true)?;

    let conv_ke = analyze_3grid(hs, ke_vals, 2.0, None, true, 0.25)?;
    let conv_etot = analyze_3grid(hs, etot_vals, 2.0, None, true, 0.25)?;
    let iter_ke = sensitivity_bound(med_mg.ke_per_m, rows[1].ke_per_m, None)?;
    let iter_etot = sensitivity_bound(med_mg.etot_per_m, rows[1].etot_per_m, None)?;
    let temp_ke = sensitivity_bound(rows[1].ke_per_m, med_dt2.ke_per_m, None)?;
    let temp_etot = sensitivity_bound(rows[1].etot_per_m, med_dt2.etot_per_m, None)?;

    let max_vol_drift = rows
        .iter()
        .chain([&med_mg, &med_dt2])
        .fold(0.0_f64, |acc, r| crate::max_or_nan(acc, r.vol_drift_rel));

    let all_finite = rows.iter().chain([&med_mg, &med_dt2]).all(|r| r.all_finite);
    let ret_ok = (rows[2].energy_retention - 1.0).abs() <= 0.05;
    let e4_ke_ok = conv_ke.e4_bias_rel.is_some_and(|e| e <= 0.15);
    let e4_etot_ok = conv_etot.e4_bias_rel.is_some_and(|e| e <= 0.15);
    let iter_ok = iter_etot.diff_rel.is_some_and(|d| d <= 0.02);
    let temp_ok = temp_etot.diff_rel.is_some_and(|d| d <= 0.02);
    let vol_ok = all_finite && max_vol_drift.is_finite() && max_vol_drift <= 1.0e-4;
    let passed = all_finite && ret_ok && e4_ke_ok && e4_etot_ok && iter_ok && temp_ok && vol_ok;

    let checks = vec![
        if ret_ok && e4_etot_ok && e4_ke_ok {
            CheckLine::pass(format!(
                "lam_seakeeping 3-grid standing wave: ret={:.2}%, E4(Etot)={:.2}%, E4(KE)={:.2}% (<= 15%)",
                100.0 * rows[2].energy_retention,
                100.0 * conv_etot.e4_bias_rel.unwrap_or(f64::NAN),
                100.0 * conv_ke.e4_bias_rel.unwrap_or(f64::NAN),
            ))
        } else {
            CheckLine::fail(format!(
                "lam_seakeeping 3-grid standing wave: ret={:.2}%, E4(Etot)={:?}, E4(KE)={:?}",
                100.0 * rows[2].energy_retention,
                conv_etot.e4_bias_rel,
                conv_ke.e4_bias_rel,
            ))
        },
        if iter_ok && temp_ok && vol_ok {
            CheckLine::pass(format!(
                "lam_seakeeping sensitivities: iter={:.2}%, dt/2={:.2}% (<= 2%), vol_drift={:.2e}",
                100.0 * iter_etot.diff_rel.unwrap_or(f64::NAN),
                100.0 * temp_etot.diff_rel.unwrap_or(f64::NAN),
                max_vol_drift,
            ))
        } else {
            CheckLine::fail(format!(
                "lam_seakeeping sensitivities: iter={:?}, dt/2={:?}, vol_drift={:.2e}",
                iter_etot.diff_rel, temp_etot.diff_rel, max_vol_drift
            ))
        },
    ];

    let json_val = json!({
        "solver": "seakeeping",
        "t_final": t_final,
        "dt_base": dt_med,
        "grids": rows.iter().map(|r| r.to_json()).collect::<Vec<_>>(),
        "ke_convergence": conv_ke.to_json(),
        "etot_convergence": conv_etot.to_json(),
        "iterative_mg": med_mg.to_json(),
        "iterative_sensitivity_etot": iter_etot.to_json(),
        "iterative_sensitivity_ke": iter_ke.to_json(),
        "temporal_dt2": med_dt2.to_json(),
        "temporal_sensitivity_etot": temp_etot.to_json(),
        "temporal_sensitivity_ke": temp_ke.to_json(),
        "max_vol_drift_rel": max_vol_drift,
        "passed": passed,
    });
    Ok((passed, json_val, checks))
}

pub fn run(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    let rt = Runtime::new(opts.backend).map_err(|e| e.to_string())?;
    let mut checks = Vec::new();
    let (ok_hw, j_hw, c_hw) = run_hullwave(&rt)?;
    checks.extend(c_hw);
    let (ok_les, j_les, c_les) = run_les(&rt, opts)?;
    checks.extend(c_les);
    let (ok_if, j_if, c_if) = run_interfoam(&rt)?;
    checks.extend(c_if);
    let (ok_sk, j_sk, c_sk) = run_seakeeping(&rt)?;
    checks.extend(c_sk);

    let all_pass = ok_hw && ok_les && ok_if && ok_sk;
    let result = json!({
        "backend": rt.backend().to_string(),
        "solvers": {
            "hullwave": j_hw,
            "les": j_les,
            "interfoam": j_if,
            "seakeeping": j_sk,
        },
        "passed": all_pass,
    });
    Ok((rt.backend().to_string(), checks, result))
}
