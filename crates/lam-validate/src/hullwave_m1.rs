//! Native Rust Milestone 1 Validation & Metal GPU Benchmark Suite (`hullwave_m1`,
//! replacing `scripts/validate_hullwave_m1.py`):
//!
//! Tests conservative GCL-exact geometric cut-cells (`lam_hullwave/hullwave.lay`:
//! `hw1_cutcell_assemble_f32`, `hw_mg_coarsen_f32`, `hw1_cutcell_solve_f32`) with 5-level
//! Trilinear GMG-PCG on C99 CPU & Apple Silicon Metal GPU:
//!   1. HullWave sphere dipole tests (`a/dx = 4, 8, 16`; flat `eta = 0` & wavy `eta_amp = 0.05`)
//!   2. Numerical symmetry check `|u^T A v - v^T A u| / (||u|| ||Av||) <= 1e-6`
//!   3. Krylov iteration bounds (`<= 10` flat, `<= 15` wavy) via exact binary search on `max_it`
//!   4. 575k-node benchmark (`Sphere 97x97x61` flat & wavy + `Wigley 25mm ~578k` stretched)
//!
//! Optional env filter: `LAM_HW_M1_NO_BENCH=1` skips the 575k-node benchmark.

use std::f64::consts::PI;
use std::time::Instant;

use lam_artifacts::SdfBrickArtifact;
use lam_gen_hullwave::{
    Complex, HullwaveKernels, HwCutCellData_lay_F32, HwCutCellOp_lay_F32, HwMgCell_lay_F32,
    Quat2x2, SdfPose_lay_F32, SdfTwoLevelDims, SdfTwoLevelGeom_lay_F32, Tuple2, Tuple2_2, Vec3,
};
use lam_hullwave::grid::{sigma_nodes_stretched, stretched_nodes};
use lam_hullwave::{bake_analytic_sphere_brick, bake_offset_hull_brick};
use lam_rt::{Backend, Buffer, FaultBits, LamError, Runtime};
use serde_json::{Value, json};

use crate::{CheckLine, ValidateOptions, max_or_nan};

const A_RAD: f64 = 0.2;
const CENTER: [f64; 3] = [0.0, 0.0, -0.4];
const H_DEPTH: f64 = 0.8;
const MU: [f64; 3] = [
    0.3 * A_RAD * A_RAD,
    -0.2 * A_RAD * A_RAD,
    0.25 * A_RAD * A_RAD,
];

fn linspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    if n <= 1 {
        return vec![a];
    }
    let den = (n - 1) as f64;
    (0..n).map(|i| a + (b - a) * (i as f64) / den).collect()
}

fn dipole_phi(p: [f64; 3]) -> f64 {
    let rx = p[0] - CENTER[0];
    let ry = p[1] - CENTER[1];
    let rz = p[2] - CENTER[2];
    let r = (rx * rx + ry * ry + rz * rz).sqrt().max(1.0e-30);
    (rx * MU[0] + ry * MU[1] + rz * MU[2]) / (r * r * r)
}

fn dipole_grad(p: [f64; 3]) -> [f64; 3] {
    let rx = p[0] - CENTER[0];
    let ry = p[1] - CENTER[1];
    let rz = p[2] - CENTER[2];
    let r2 = (rx * rx + ry * ry + rz * rz).max(1.0e-60);
    let r = r2.sqrt();
    let r3 = r2 * r;
    let r5 = r3 * r2;
    let mr = rx * MU[0] + ry * MU[1] + rz * MU[2];
    [
        MU[0] / r3 - 3.0 * mr * rx / r5,
        MU[1] / r3 - 3.0 * mr * ry / r5,
        MU[2] / r3 - 3.0 * mr * rz / r5,
    ]
}

fn hw_dims(nx: usize, ny: usize, nz: usize) -> Tuple2 {
    Tuple2 {
        _1: nx as i32,
        _2: Tuple2_2 {
            _1: ny as i32,
            _2: nz as i32,
        },
    }
}

fn brick_dims_and_geom(brick: &SdfBrickArtifact) -> (SdfTwoLevelDims, SdfTwoLevelGeom_lay_F32) {
    let m = &brick.meta;
    let d = SdfTwoLevelDims {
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
    let g = SdfTwoLevelGeom_lay_F32 {
        fineOrigin: Vec3 {
            x: m.origin[0] as f32,
            y: m.origin[1] as f32,
            z: m.origin[2] as f32,
        },
        fineSpacing: Vec3 {
            x: m.spacing[0] as f32,
            y: m.spacing[1] as f32,
            z: m.spacing[2] as f32,
        },
        coarseOrigin: Vec3 {
            x: m.coarse.origin[0] as f32,
            y: m.coarse.origin[1] as f32,
            z: m.coarse.origin[2] as f32,
        },
        coarseSpacing: Vec3 {
            x: m.coarse.spacing[0] as f32,
            y: m.coarse.spacing[1] as f32,
            z: m.coarse.spacing[2] as f32,
        },
        symValue: m.sym_value as f32,
    };
    (d, g)
}

fn identity_pose(cg: [f64; 3]) -> SdfPose_lay_F32 {
    SdfPose_lay_F32 {
        cg: Vec3 {
            x: cg[0] as f32,
            y: cg[1] as f32,
            z: cg[2] as f32,
        },
        pivot: Vec3 {
            x: 0.0,
            y: 0.0,
            z: 0.0,
        },
        quat: Quat2x2 {
            wx: Complex { re: 1.0, im: 0.0 },
            yz: Complex { re: 0.0, im: 0.0 },
        },
        demihullOffset: 0.0,
    }
}

pub(crate) fn unpack_cutcell_for_solve(
    cut: &[HwCutCellData_lay_F32],
) -> (Vec<HwCutCellOp_lay_F32>, Vec<HwMgCell_lay_F32>) {
    let mut ops = Vec::with_capacity(cut.len());
    let mut mg0 = Vec::with_capacity(cut.len());
    for c in cut {
        ops.push(HwCutCellOp_lay_F32 {
            cx: c.cx,
            cy: c.cy,
            cz: c.cz,
            cXs: c.cXs,
            cYs: c.cYs,
            dex: c.dex,
            act: c.act,
        });
        let diag = (c.cx.re as f64)
            + (c.cx.im as f64)
            + (c.cy.re as f64)
            + (c.cy.im as f64)
            + (c.cz.re as f64)
            + (c.cz.im as f64)
            + (c.dex as f64);
        let inv_diag = if diag > 0.0 {
            (1.0 / diag.max(1.0e-24)) as f32
        } else {
            0.0
        };
        mg0.push(HwMgCell_lay_F32 {
            cx: c.cx,
            cy: c.cy,
            cz: c.cz,
            invDiag: inv_diag,
            dex: c.dex,
            act: c.act,
        });
    }
    (ops, mg0)
}

fn mg_level_dims(nx: usize, ny: usize, nz: usize) -> [[usize; 3]; 5] {
    let mut d = [[nx, ny, nz]; 5];
    for k in 1..5 {
        let [px, py, pz] = d[k - 1];
        d[k] = [px.div_ceil(2), py.div_ceil(2), pz.div_ceil(2)];
    }
    d
}

fn build_mg_hierarchy(
    rt: &Runtime,
    hw_k: &HullwaveKernels,
    mg0: &[HwMgCell_lay_F32],
    dims0: [usize; 3],
) -> Result<(Vec<Buffer<HwMgCell_lay_F32>>, f64), String> {
    let lvls = mg_level_dims(dims0[0], dims0[1], dims0[2]);
    let bmg0 = rt.buffer_from_slice(mg0).map_err(|e| e.to_string())?;
    let mut mgs: Vec<Buffer<HwMgCell_lay_F32>> = Vec::with_capacity(4);
    let t0 = Instant::now();
    for lv in 0..4 {
        let [fx, fy, fz] = lvls[lv];
        let [cx, cy, cz] = lvls[lv + 1];
        let bshape = rt.alloc_zeroed::<i32>(cx * cy * cz).map_err(|e| e.to_string())?;
        let fine_ref = if lv == 0 { &bmg0 } else { &mgs[lv - 1] };
        let next = hw_k
            .hw_mg_coarsen_f32(fine_ref, &bshape, hw_dims(fx, fy, fz))
            .map_err(|e| e.to_string())?;
        mgs.push(next);
    }
    Ok((mgs, t0.elapsed().as_secs_f64() * 1.0e3))
}

fn apply_cutcell_op(
    v: &[f32],
    ops: &[HwCutCellOp_lay_F32],
    nx: usize,
    ny: usize,
    nz: usize,
    use_cross: bool,
) -> Vec<f32> {
    let n = nx * ny * nz;
    let idx = |ix: usize, iy: usize, iz: usize| (ix * ny + iy) * nz + iz;
    let get_v = |ix: isize, iy: isize, iz: isize| -> f64 {
        if ix < 0
            || iy < 0
            || iz < 0
            || ix >= nx as isize
            || iy >= ny as isize
            || iz >= nz as isize
        {
            return 0.0;
        }
        v[idx(ix as usize, iy as usize, iz as usize)] as f64
    };
    let get_va = |ix: isize, iy: isize, iz: isize| -> f64 {
        if ix < 0
            || iy < 0
            || iz < 0
            || ix >= nx as isize
            || iy >= ny as isize
            || iz >= nz as isize
        {
            return 0.0;
        }
        let k = idx(ix as usize, iy as usize, iz as usize);
        if ops[k].act != 0.0 {
            v[k] as f64
        } else {
            0.0
        }
    };
    let get_cxs = |ix: isize, iy: isize, iz: isize| -> f64 {
        if ix < 0
            || iy < 0
            || iz < 0
            || ix >= nx as isize
            || iy >= ny as isize
            || iz >= nz as isize
        {
            return 0.0;
        }
        ops[idx(ix as usize, iy as usize, iz as usize)].cXs as f64
    };
    let get_cys = |ix: isize, iy: isize, iz: isize| -> f64 {
        if ix < 0
            || iy < 0
            || iz < 0
            || ix >= nx as isize
            || iy >= ny as isize
            || iz >= nz as isize
        {
            return 0.0;
        }
        ops[idx(ix as usize, iy as usize, iz as usize)].cYs as f64
    };

    let mut out = vec![0.0_f32; n];
    for ix in 0..nx {
        let i = ix as isize;
        for iy in 0..ny {
            let j = iy as isize;
            for iz in 0..nz {
                let k = iz as isize;
                let flat = idx(ix, iy, iz);
                let o = &ops[flat];
                if o.act == 0.0 {
                    out[flat] = v[flat];
                    continue;
                }
                let vc = v[flat] as f64;
                let (bxm, bxp) = (o.cx.re as f64, o.cx.im as f64);
                let (bym, byp) = (o.cy.re as f64, o.cy.im as f64);
                let (bzm, bzp) = (o.cz.re as f64, o.cz.im as f64);
                let dex = o.dex as f64;
                let diag = bxm + bxp + bym + byp + bzm + bzp + dex;
                let mut res = diag * vc
                    - (bxm * get_v(i - 1, j, k)
                        + bxp * get_v(i + 1, j, k)
                        + bym * get_v(i, j - 1, k)
                        + byp * get_v(i, j + 1, k)
                        + bzm * get_v(i, j, k - 1)
                        + bzp * get_v(i, j, k + 1));
                if use_cross {
                    let cxs = o.cXs as f64;
                    let cys = o.cYs as f64;
                    let cx_mm = get_cxs(i - 1, j, k - 1);
                    let cx_m0 = get_cxs(i - 1, j, k);
                    let cx_0m = get_cxs(i, j, k - 1);
                    let cy_mm = get_cys(i, j - 1, k - 1);
                    let cy_m0 = get_cys(i, j - 1, k);
                    let cy_0m = get_cys(i, j, k - 1);
                    let x_cross = 2.0
                        * (cxs * (vc - get_va(i + 1, j, k + 1))
                            + cx_mm * (vc - get_va(i - 1, j, k - 1))
                            + cx_m0 * (get_va(i - 1, j, k + 1) - vc)
                            + cx_0m * (get_va(i + 1, j, k - 1) - vc));
                    let y_cross = 2.0
                        * (cys * (vc - get_va(i, j + 1, k + 1))
                            + cy_mm * (vc - get_va(i, j - 1, k - 1))
                            + cy_m0 * (get_va(i, j - 1, k + 1) - vc)
                            + cy_0m * (get_va(i, j + 1, k - 1) - vc));
                    res += x_cross + y_cross;
                }
                out[flat] = res as f32;
            }
        }
    }
    out
}

fn cell_widths(coords: &[f64]) -> Vec<f64> {
    let n = coords.len();
    let mut w = vec![0.0_f64; n];
    if n <= 1 {
        return w;
    }
    w[0] = 0.5 * (coords[1] - coords[0]);
    w[n - 1] = 0.5 * (coords[n - 1] - coords[n - 2]);
    for i in 1..(n - 1) {
        w[i] = 0.5 * (coords[i + 1] - coords[i - 1]);
    }
    w
}

#[allow(clippy::too_many_arguments)]
fn build_cutcell_rhs<F, W>(
    x: &[f64],
    y: &[f64],
    sig: &[f64],
    eta: &[f64],
    h: f64,
    cut: &[HwCutCellData_lay_F32],
    phi_d: &[f64],
    g_hull_fn: F,
    wall_grad_fn: Option<W>,
) -> Vec<f32>
where
    F: Fn([f64; 3]) -> [f64; 3],
    W: Fn([f64; 3]) -> [f64; 3],
{
    let (nx, ny, nz) = (x.len(), y.len(), sig.len());
    let n = nx * ny * nz;
    let wx = cell_widths(x);
    let wy = cell_widths(y);
    let ws = cell_widths(sig);
    let idx = |ix: usize, iy: usize, iz: usize| (ix * ny + iy) * nz + iz;

    let mut b = vec![0.0_f64; n];
    let has_wavy = eta.iter().any(|&v| v != 0.0);
    let k2 = nz - 2;

    // 1. Dirichlet top plane lifting (including symmetric cross terms when wavy)
    for ix in 0..nx {
        for iy in 0..ny {
            let ij = ix * ny + iy;
            let flat = idx(ix, iy, k2);
            let c = &cut[flat];
            b[flat] += (c.dex as f64) * phi_d[ij] * (c.act as f64);
        }
    }
    if has_wavy {
        for ix in 0..(nx - 1) {
            for iy in 0..ny {
                let cxs = cut[idx(ix, iy, k2)].cXs as f64;
                let act0 = cut[idx(ix, iy, k2)].act as f64;
                let act1 = cut[idx(ix + 1, iy, k2)].act as f64;
                b[idx(ix, iy, k2)] += 2.0 * cxs * phi_d[(ix + 1) * ny + iy] * act0;
                b[idx(ix + 1, iy, k2)] -= 2.0 * cxs * phi_d[ix * ny + iy] * act1;
            }
        }
        for ix in 0..nx {
            for iy in 0..(ny - 1) {
                let cys = cut[idx(ix, iy, k2)].cYs as f64;
                let act0 = cut[idx(ix, iy, k2)].act as f64;
                let act1 = cut[idx(ix, iy + 1, k2)].act as f64;
                b[idx(ix, iy, k2)] += 2.0 * cys * phi_d[ix * ny + (iy + 1)] * act0;
                b[idx(ix, iy + 1, k2)] -= 2.0 * cys * phi_d[ix * ny + iy] * act1;
            }
        }
    }

    // 2. Outer wall Neumann fluxes
    if let Some(wg) = wall_grad_fn {
        for iy in 0..ny {
            let d_lo = eta[iy] + h;
            let d_hi = eta[(nx - 1) * ny + iy] + h;
            for iz in 0..nz {
                let p_lo = [x[0], y[iy], -h + (sig[iz] + 1.0) * d_lo];
                let p_hi = [x[nx - 1], y[iy], -h + (sig[iz] + 1.0) * d_hi];
                b[idx(0, iy, iz)] += -wg(p_lo)[0] * (wy[iy] * ws[iz] * d_lo);
                b[idx(nx - 1, iy, iz)] += wg(p_hi)[0] * (wy[iy] * ws[iz] * d_hi);
            }
        }
        for ix in 0..nx {
            let d_lo = eta[ix * ny] + h;
            let d_hi = eta[ix * ny + (ny - 1)] + h;
            for iz in 0..nz {
                let p_lo = [x[ix], y[0], -h + (sig[iz] + 1.0) * d_lo];
                let p_hi = [x[ix], y[ny - 1], -h + (sig[iz] + 1.0) * d_hi];
                b[idx(ix, 0, iz)] += -wg(p_lo)[1] * (wx[ix] * ws[iz] * d_lo);
                b[idx(ix, ny - 1, iz)] += wg(p_hi)[1] * (wx[ix] * ws[iz] * d_hi);
            }
        }
        for ix in 0..nx {
            for iy in 0..ny {
                let d_col = eta[ix * ny + iy] + h;
                let p_bot = [x[ix], y[iy], -h + (sig[0] + 1.0) * d_col];
                b[idx(ix, iy, 0)] += -wg(p_bot)[2] * (wx[ix] * wy[iy]);
            }
        }
    }

    // 3. Immersed hull Neumann flux: -g_hull(hullXB) . hullS
    for flat in 0..n {
        let c = &cut[flat];
        if c.act > 0.5 {
            let sx = c.hullS.x as f64;
            let sy = c.hullS.y as f64;
            let sz = c.hullS.z as f64;
            if (sx * sx + sy * sy + sz * sz).sqrt() > 1.0e-14 {
                let g = g_hull_fn([c.hullXB.x as f64, c.hullXB.y as f64, c.hullXB.z as f64]);
                b[flat] -= g[0] * sx + g[1] * sy + g[2] * sz;
            }
        }
        b[flat] *= c.act as f64;
    }

    b.into_iter().map(|v| v as f32).collect()
}

struct Rng64(u64);

impl Rng64 {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9e3779b97f4a7c15))
    }
    fn next_u64(&mut self) -> u64 {
        let mut z = self.0;
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    fn next_unit(&mut self) -> f64 {
        // Uniform in (-1, 1)
        let u = ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        2.0 * u - 1.0
    }
}

#[allow(clippy::too_many_arguments)]
fn find_min_iters(
    hw_k: &HullwaveKernels,
    bop: &Buffer<HwCutCellOp_lay_F32>,
    mgs: &[Buffer<HwMgCell_lay_F32>],
    brhs: &Buffer<f32>,
    bx0: &Buffer<f32>,
    rhs_slice: &[f32],
    ops: &[HwCutCellOp_lay_F32],
    nx: usize,
    ny: usize,
    nz: usize,
    use_cross: bool,
    rtol: f64,
    hi_max: i32,
) -> Result<(i32, f64, Option<Vec<f32>>, u32), String> {
    let dims = hw_dims(nx, ny, nz);
    let uc = if use_cross { 1 } else { 0 };
    let bnorm = rhs_slice
        .iter()
        .map(|&v| (v as f64) * (v as f64))
        .sum::<f64>()
        .sqrt()
        .max(1.0e-30);
    let rel_res = |sol: &[f32]| -> f64 {
        let ax = apply_cutcell_op(sol, ops, nx, ny, nz, use_cross);
        let diff2: f64 = ax
            .iter()
            .zip(rhs_slice)
            .map(|(&a, &b)| {
                let d = a as f64 - b as f64;
                d * d
            })
            .sum();
        diff2.sqrt() / bnorm
    };

    let try_solve = |mit: i32| -> Result<(Option<Vec<f32>>, u32), String> {
        match hw_k.hw1_cutcell_solve_f32(
            bop, &mgs[0], &mgs[1], &mgs[2], &mgs[3], brhs, bx0, dims, uc, rtol, mit,
        ) {
            Ok(b) => Ok((Some(b.to_vec()), 0)),
            Err(LamError::KernelFault { bits, .. }) if bits.0 == FaultBits::NOCONVERGE => {
                Ok((None, bits.0))
            }
            Err(e) => Err(e.to_string()),
        }
    };

    let (x_hi_opt, flt_hi) = try_solve(hi_max)?;
    let Some(mut best_x) = x_hi_opt else {
        return Ok((hi_max, f64::INFINITY, None, flt_hi));
    };
    let mut best_it = hi_max;
    let mut best_res = rel_res(&best_x);

    let (mut lo, mut hi) = (1i32, hi_max - 1);
    while lo <= hi {
        let mid = (lo + hi) / 2;
        let (xm_opt, flt_m) = try_solve(mid)?;
        if flt_m == 0 {
            if let Some(xm) = xm_opt {
                best_res = rel_res(&xm);
                best_x = xm;
                best_it = mid;
            }
            hi = mid - 1;
        } else {
            lo = mid + 1;
        }
    }
    Ok((best_it, best_res, Some(best_x), 0))
}

pub(crate) fn bake_wigley_brick_f32(fine_spacing: f64) -> Result<SdfBrickArtifact, String> {
    let (l, b, t, f) = (2.0_f64, 0.2_f64, 0.125_f64, 0.1_f64);
    let xs = linspace(-0.5 * l, 0.5 * l, 81);
    let z_sub = linspace(-t, 0.0, 25);
    let z_fb = linspace(0.0, f, 9);
    let mut zs = z_sub;
    zs.extend_from_slice(&z_fb[1..]);
    let mut hb = vec![0.0_f64; xs.len() * zs.len()];
    for (i, &xv) in xs.iter().enumerate() {
        let xi = 2.0 * xv / l;
        let fx = (1.0 - xi * xi).max(0.0);
        for (k, &zv) in zs.iter().enumerate() {
            let zt = (zv.min(0.0)) / t;
            let fz = (1.0 - zt * zt).max(0.0);
            hb[i * zs.len() + k] = 0.5 * b * fx * fz;
        }
    }
    bake_offset_hull_brick(&xs, &zs, &hb, fine_spacing, 4)
}

fn run_sphere_cases(
    rt: &Runtime,
    hw_k: &HullwaveKernels,
    sphere_brick: &SdfBrickArtifact,
    a_per_dx_list: &[usize],
) -> Result<(Vec<CheckLine>, Vec<Value>), String> {
    let (bdims, bgeom) = brick_dims_and_geom(sphere_brick);
    let bpool = rt.buffer_from_slice(&sphere_brick.pool).map_err(|e| e.to_string())?;
    let bslots = rt.buffer_from_slice(&sphere_brick.slots).map_err(|e| e.to_string())?;
    let bcoarse = rt.buffer_from_slice(&sphere_brick.coarse).map_err(|e| e.to_string())?;
    let pose = identity_pose(CENTER);
    let rtol = 2.0e-7_f64;

    let mut checks = Vec::new();
    let mut cases_json = Vec::new();

    for &eta_amp in &[0.0_f64, 0.05_f64] {
        let use_cross = eta_amp != 0.0;
        for &a_per_dx in a_per_dx_list {
            let _pool = crate::AutoreleasePool::new();
            let delta = A_RAD / (a_per_dx as f64);
            let n_xy = (1.0 / delta).round() as usize;
            let n_z = (H_DEPTH / delta).round() as usize;
            let x = linspace(-0.5, 0.5, n_xy + 1);
            let y = linspace(-0.5, 0.5, n_xy + 1);
            let sig = linspace(-1.0, 0.0, n_z + 1);
            let (nx, ny, nz) = (x.len(), y.len(), sig.len());
            let n = nx * ny * nz;
            let nf = nx * ny;

            let mut eta = vec![0.0_f64; nf];
            let mut phi_d = vec![0.0_f64; nf];
            let mut phi_ex = vec![0.0_f64; n];
            for ix in 0..nx {
                for iy in 0..ny {
                    let ij = ix * ny + iy;
                    let et = eta_amp
                        * (2.0 * PI * (x[ix] + 0.5)).cos()
                        * (2.0 * PI * (y[iy] + 0.5)).cos();
                    eta[ij] = et;
                    let d_col = et + H_DEPTH;
                    phi_d[ij] = dipole_phi([x[ix], y[iy], et]);
                    for iz in 0..nz {
                        let z = -H_DEPTH + (sig[iz] + 1.0) * d_col;
                        phi_ex[ij * nz + iz] = dipole_phi([x[ix], y[iy], z]);
                    }
                }
            }

            let bx = rt
                .buffer_from_slice(&x.iter().map(|&v| v as f32).collect::<Vec<_>>())
                .map_err(|e| e.to_string())?;
            let by = rt
                .buffer_from_slice(&y.iter().map(|&v| v as f32).collect::<Vec<_>>())
                .map_err(|e| e.to_string())?;
            let bsig = rt
                .buffer_from_slice(&sig.iter().map(|&v| v as f32).collect::<Vec<_>>())
                .map_err(|e| e.to_string())?;
            let beta = rt
                .buffer_from_slice(&eta.iter().map(|&v| v as f32).collect::<Vec<_>>())
                .map_err(|e| e.to_string())?;
            let bshape = rt.alloc_zeroed::<i32>(n).map_err(|e| e.to_string())?;

            let t_asm = Instant::now();
            let cut_vec = hw_k
                .hw1_cutcell_assemble_f32(
                    &bx,
                    &by,
                    &bsig,
                    &beta,
                    &bshape,
                    H_DEPTH as f32,
                    hw_dims(nx, ny, nz),
                    &bpool,
                    &bslots,
                    &bcoarse,
                    bdims,
                    bgeom,
                    pose,
                )
                .map_err(|e| e.to_string())?
                .to_vec();
            let asm_ms = t_asm.elapsed().as_secs_f64() * 1.0e3;

            let (ops, mg0) = unpack_cutcell_for_solve(&cut_vec);

            // Symmetry check |u^T A v - v^T A u| / (||u|| ||Av||)
            let mut rng = Rng64::new(123 + a_per_dx as u64);
            let u_r: Vec<f32> = (0..n).map(|_| rng.next_unit() as f32).collect();
            let v_r: Vec<f32> = (0..n).map(|_| rng.next_unit() as f32).collect();
            let au = apply_cutcell_op(&u_r, &ops, nx, ny, nz, use_cross);
            let av = apply_cutcell_op(&v_r, &ops, nx, ny, nz, use_cross);
            let mut uav = 0.0_f64;
            let mut vau = 0.0_f64;
            let mut un2 = 0.0_f64;
            let mut avn2 = 0.0_f64;
            for k in 0..n {
                let uk = u_r[k] as f64;
                let vk = v_r[k] as f64;
                let auk = au[k] as f64;
                let avk = av[k] as f64;
                uav += uk * avk;
                vau += vk * auk;
                un2 += uk * uk;
                avn2 += avk * avk;
            }
            let sym_err = (uav - vau).abs() / (un2.sqrt() * avn2.sqrt()).max(1.0e-30);

            let rhs = build_cutcell_rhs(
                &x,
                &y,
                &sig,
                &eta,
                H_DEPTH,
                &cut_vec,
                &phi_d,
                dipole_grad,
                Some(dipole_grad),
            );
            let bop = rt.buffer_from_slice(&ops).map_err(|e| e.to_string())?;
            let (mgs, _mg_ms) = build_mg_hierarchy(rt, hw_k, &mg0, [nx, ny, nz])?;
            let brhs = rt.buffer_from_slice(&rhs).map_err(|e| e.to_string())?;
            let bx0 = rt.alloc_zeroed::<f32>(n).map_err(|e| e.to_string())?;

            let (it_c, res_c, phi_opt, flt_c) = find_min_iters(
                hw_k, &bop, &mgs, &brhs, &bx0, &rhs, &ops, nx, ny, nz, use_cross, rtol, 30,
            )?;

            let mut phi_max = 0.0_f64;
            let mut max_err = 0.0_f64;
            let mut err_sq_sum = 0.0_f64;
            let mut n_fluid = 0usize;
            if let Some(phi_sol) = &phi_opt {
                for ix in 0..nx {
                    for iy in 0..ny {
                        for iz in 0..(nz - 1) {
                            let flat = (ix * ny + iy) * nz + iz;
                            if cut_vec[flat].phiSdf > 0.0 {
                                let ex = phi_ex[flat];
                                let e = (phi_sol[flat] as f64 - ex).abs();
                                phi_max = max_or_nan(phi_max, ex.abs());
                                max_err = max_or_nan(max_err, e);
                                err_sq_sum += e * e;
                                n_fluid += 1;
                            }
                        }
                    }
                }
            } else {
                max_err = f64::NAN;
            }
            let max_err_pct = max_err / phi_max.max(1.0e-30) * 100.0;
            let rms_pct = (err_sq_sum / (n_fluid.max(1) as f64)).sqrt() / phi_max.max(1.0e-30) * 100.0;

            let sym_lim = 1.0e-6;
            let it_lim = if eta_amp == 0.0 { 10 } else { 15 };
            let err_lim = match (eta_amp == 0.0, a_per_dx) {
                (true, 4) => 2.50,
                (true, 8) => 0.85,
                (true, _) => 0.25,
                (false, 4) => 3.80,
                (false, 8) => 1.25,
                (false, _) => 0.70,
            };
            let ok = flt_c == 0
                && n_fluid > 0
                && sym_err.is_finite()
                && sym_err <= sym_lim
                && it_c <= it_lim
                && max_err_pct.is_finite()
                && max_err_pct <= err_lim;
            checks.push(CheckLine::check(
                ok,
                format!(
                    "M1 Sphere Dipole eta_amp={eta_amp:.2} a/dx={a_per_dx:2}: max_err={max_err_pct:.3}% (<={err_lim:.2}%), rms={rms_pct:.4}%, iters={it_c} (<={it_lim}), sym={sym_err:.2e} (<={sym_lim:.0e}), res={res_c:.2e}"
                ),
            ));
            cases_json.push(json!({
                "eta_amp": eta_amp,
                "a_per_dx": a_per_dx,
                "max_err_pct": max_err_pct,
                "rms_pct": rms_pct,
                "pcg_iters": it_c,
                "res": res_c,
                "sym_err": sym_err,
                "asm_ms": asm_ms,
                "fault": flt_c,
            }));
        }
    }
    Ok((checks, cases_json))
}

fn run_575k_benchmark(
    rt: &Runtime,
    hw_k: &HullwaveKernels,
    sphere_brick: &SdfBrickArtifact,
) -> Result<(Vec<CheckLine>, Vec<Value>), String> {
    let rtol = 2.0e-7_f64;
    let reps = 5usize;
    let mut checks = Vec::new();
    let mut bench_json = Vec::new();

    // Benchmark A: Sphere 97x97x61 (~574k nodes), flat & wavy
    let (sb_dims, sb_geom) = brick_dims_and_geom(sphere_brick);
    let sb_pool = rt.buffer_from_slice(&sphere_brick.pool).map_err(|e| e.to_string())?;
    let sb_slots = rt.buffer_from_slice(&sphere_brick.slots).map_err(|e| e.to_string())?;
    let sb_coarse = rt.buffer_from_slice(&sphere_brick.coarse).map_err(|e| e.to_string())?;
    let sb_pose = identity_pose(CENTER);

    let x_s = linspace(-0.5, 0.5, 97);
    let y_s = linspace(-0.5, 0.5, 97);
    let sig_s = linspace(-1.0, 0.0, 61);
    let (nx, ny, nz) = (97usize, 97usize, 61usize);
    let n = nx * ny * nz;
    let nf = nx * ny;
    let bx = rt
        .buffer_from_slice(&x_s.iter().map(|&v| v as f32).collect::<Vec<_>>())
        .map_err(|e| e.to_string())?;
    let by = rt
        .buffer_from_slice(&y_s.iter().map(|&v| v as f32).collect::<Vec<_>>())
        .map_err(|e| e.to_string())?;
    let bsig = rt
        .buffer_from_slice(&sig_s.iter().map(|&v| v as f32).collect::<Vec<_>>())
        .map_err(|e| e.to_string())?;
    let bshape = rt.alloc_zeroed::<i32>(n).map_err(|e| e.to_string())?;
    let bx0 = rt.alloc_zeroed::<f32>(n).map_err(|e| e.to_string())?;

    for (label, eta_amp) in [("Sphere 97x97x61 (574k, flat)", 0.0_f64), ("Sphere 97x97x61 (574k, wavy)", 0.05_f64)] {
        let _pool = crate::AutoreleasePool::new();
        let use_cross = eta_amp != 0.0;
        let mut eta = vec![0.0_f64; nf];
        let mut phi_d = vec![0.0_f64; nf];
        for ix in 0..nx {
            for iy in 0..ny {
                let ij = ix * ny + iy;
                let et = eta_amp
                    * (2.0 * PI * (x_s[ix] + 0.5)).cos()
                    * (2.0 * PI * (y_s[iy] + 0.5)).cos();
                eta[ij] = et;
                phi_d[ij] = dipole_phi([x_s[ix], y_s[iy], et]);
            }
        }
        let beta = rt
            .buffer_from_slice(&eta.iter().map(|&v| v as f32).collect::<Vec<_>>())
            .map_err(|e| e.to_string())?;
        let t_asm = Instant::now();
        let cut_vec = hw_k
            .hw1_cutcell_assemble_f32(
                &bx, &by, &bsig, &beta, &bshape, H_DEPTH as f32, hw_dims(nx, ny, nz),
                &sb_pool, &sb_slots, &sb_coarse, sb_dims, sb_geom, sb_pose,
            )
            .map_err(|e| e.to_string())?
            .to_vec();
        let asm_ms = t_asm.elapsed().as_secs_f64() * 1.0e3;
        let (ops, mg0) = unpack_cutcell_for_solve(&cut_vec);
        let rhs = build_cutcell_rhs(&x_s, &y_s, &sig_s, &eta, H_DEPTH, &cut_vec, &phi_d, dipole_grad, Some(dipole_grad));
        let bop = rt.buffer_from_slice(&ops).map_err(|e| e.to_string())?;
        let (mgs, mg_ms) = build_mg_hierarchy(rt, hw_k, &mg0, [nx, ny, nz])?;
        let brhs = rt.buffer_from_slice(&rhs).map_err(|e| e.to_string())?;

        // 1 warmup solve at 575k grid size before timing `reps` runs
        let uc = if use_cross { 1 } else { 0 };
        let _ = hw_k.hw1_cutcell_solve_f32(
            &bop, &mgs[0], &mgs[1], &mgs[2], &mgs[3], &brhs, &bx0, hw_dims(nx, ny, nz), uc, rtol, 30,
        );
        let t_sol = Instant::now();
        let mut flt_c = 0u32;
        let mut completed_reps = 0usize;
        for _ in 0..reps {
            let _rep_pool = crate::AutoreleasePool::new();
            match hw_k.hw1_cutcell_solve_f32(
                &bop, &mgs[0], &mgs[1], &mgs[2], &mgs[3], &brhs, &bx0, hw_dims(nx, ny, nz), uc, rtol, 30,
            ) {
                Ok(_) => {
                    completed_reps += 1;
                }
                Err(LamError::KernelFault { bits, .. }) if bits.0 == FaultBits::NOCONVERGE => {
                    flt_c = bits.0;
                    break;
                }
                Err(e) => return Err(e.to_string()),
            }
        }
        let solve_ms = t_sol.elapsed().as_secs_f64() * 1.0e3 / (completed_reps.max(1) as f64);
        let (it_c, res_c, _, _) = find_min_iters(
            hw_k, &bop, &mgs, &brhs, &bx0, &rhs, &ops, nx, ny, nz, use_cross, rtol, 30,
        )?;
        checks.push(CheckLine::check(
            flt_c == 0,
            format!("M1 Benchmark [{label}]: solve={solve_ms:.2} ms iters={it_c} res={res_c:.2e} (mg={mg_ms:.1} ms, asm={asm_ms:.1} ms, flt=0x{flt_c:x})"),
        ));
        bench_json.push(json!({
            "label": label,
            "nodes": n,
            "solve_ms": solve_ms,
            "pcg_iters": it_c,
            "res": res_c,
            "mg_ms": mg_ms,
            "asm_ms": asm_ms,
            "fault": flt_c,
        }));
    }

    // Benchmark B: Stretched 25 mm Wigley grid (~578k nodes)
    let _pool_w = crate::AutoreleasePool::new();
    let w_brick = bake_wigley_brick_f32(0.01)?;
    let (wb_dims, wb_geom) = brick_dims_and_geom(&w_brick);
    let wb_pool = rt.buffer_from_slice(&w_brick.pool).map_err(|e| e.to_string())?;
    let wb_slots = rt.buffer_from_slice(&w_brick.slots).map_err(|e| e.to_string())?;
    let wb_coarse = rt.buffer_from_slice(&w_brick.coarse).map_err(|e| e.to_string())?;
    let xw = stretched_nodes(-4.5, 2.6, 0.025, (-2.6, 1.3), 1.06);
    let yw = stretched_nodes(-2.4, 2.4, 0.025, (-0.9, 0.9), 1.06);
    let (nxw, nyw) = (xw.len(), yw.len());
    let nzw = ((578_000.0 / ((nxw * nyw) as f64)).round() as usize).max(16);
    let sigw = sigma_nodes_stretched(nzw, 1.05);
    let nw = nxw * nyw * nzw;
    let nfw = nxw * nyw;
    let eta_w = vec![0.0_f64; nfw];
    let phi_d_w = vec![0.0_f64; nfw];
    let u_wig = 0.3 * (9.81_f64 * 2.0).sqrt();

    let bxw = rt.buffer_from_slice(&xw.iter().map(|&v| v as f32).collect::<Vec<_>>()).map_err(|e| e.to_string())?;
    let byw = rt.buffer_from_slice(&yw.iter().map(|&v| v as f32).collect::<Vec<_>>()).map_err(|e| e.to_string())?;
    let bsigw = rt.buffer_from_slice(&sigw.iter().map(|&v| v as f32).collect::<Vec<_>>()).map_err(|e| e.to_string())?;
    let betaw = rt.alloc_zeroed::<f32>(nfw).map_err(|e| e.to_string())?;
    let bshapew = rt.alloc_zeroed::<i32>(nw).map_err(|e| e.to_string())?;
    let bx0w = rt.alloc_zeroed::<f32>(nw).map_err(|e| e.to_string())?;

    let t_asm = Instant::now();
    let cut_w = hw_k
        .hw1_cutcell_assemble_f32(
            &bxw, &byw, &bsigw, &betaw, &bshapew, 0.8_f32, hw_dims(nxw, nyw, nzw),
            &wb_pool, &wb_slots, &wb_coarse, wb_dims, wb_geom, identity_pose([0.0, 0.0, 0.0]),
        )
        .map_err(|e| e.to_string())?
        .to_vec();
    let asm_ms = t_asm.elapsed().as_secs_f64() * 1.0e3;
    let (opsw, mg0w) = unpack_cutcell_for_solve(&cut_w);
    let rhs_w = build_cutcell_rhs(
        &xw, &yw, &sigw, &eta_w, 0.8, &cut_w, &phi_d_w,
        |_| [u_wig, 0.0, 0.0],
        None::<fn([f64; 3]) -> [f64; 3]>,
    );
    let bopw = rt.buffer_from_slice(&opsw).map_err(|e| e.to_string())?;
    let (mgsw, mg_ms) = build_mg_hierarchy(rt, hw_k, &mg0w, [nxw, nyw, nzw])?;
    let brhsw = rt.buffer_from_slice(&rhs_w).map_err(|e| e.to_string())?;

    let _ = hw_k.hw1_cutcell_solve_f32(
        &bopw, &mgsw[0], &mgsw[1], &mgsw[2], &mgsw[3], &brhsw, &bx0w, hw_dims(nxw, nyw, nzw), 0, rtol, 30,
    );
    let t_sol = Instant::now();
    let mut flt_w = 0u32;
    let mut completed_w = 0usize;
    for _ in 0..reps {
        let _rep_pool = crate::AutoreleasePool::new();
        match hw_k.hw1_cutcell_solve_f32(
            &bopw, &mgsw[0], &mgsw[1], &mgsw[2], &mgsw[3], &brhsw, &bx0w, hw_dims(nxw, nyw, nzw), 0, rtol, 30,
        ) {
            Ok(_) => {
                completed_w += 1;
            }
            Err(LamError::KernelFault { bits, .. }) if bits.0 == FaultBits::NOCONVERGE => {
                flt_w = bits.0;
                break;
            }
            Err(e) => return Err(e.to_string()),
        }
    }
    let solve_ms = t_sol.elapsed().as_secs_f64() * 1.0e3 / (completed_w.max(1) as f64);
    let (it_w, res_w, _, _) = find_min_iters(
        hw_k, &bopw, &mgsw, &brhsw, &bx0w, &rhs_w, &opsw, nxw, nyw, nzw, false, rtol, 30,
    )?;
    let lbl = format!("Wigley {nxw}x{nyw}x{nzw} ({}k stretched)", nw / 1000);
    checks.push(CheckLine::check(
        flt_w == 0,
        format!("M1 Benchmark [{lbl}]: solve={solve_ms:.2} ms iters={it_w} res={res_w:.2e} (mg={mg_ms:.1} ms, asm={asm_ms:.1} ms, flt=0x{flt_w:x})"),
    ));
    bench_json.push(json!({
        "label": lbl,
        "nodes": nw,
        "solve_ms": solve_ms,
        "pcg_iters": it_w,
        "res": res_w,
        "mg_ms": mg_ms,
        "asm_ms": asm_ms,
        "fault": flt_w,
    }));

    Ok((checks, bench_json))
}

fn resolve_runtime(opts: &ValidateOptions) -> Result<Runtime, String> {
    if opts.bench_gpu {
        Runtime::new(Backend::Metal)
            .or_else(|_| Runtime::new(opts.backend))
            .map_err(|e| e.to_string())
    } else {
        Runtime::new(opts.backend).map_err(|e| e.to_string())
    }
}

/// Runs the full Milestone 1 cut-cell Laplace sphere dipole suite (`a/dx = 4, 8, 16`) + 575k benchmark.
pub fn run(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    let rt = resolve_runtime(opts)?;
    let backend = rt.backend().to_string();
    let hw_k = HullwaveKernels::new(&rt).map_err(|e| e.to_string())?;
    let sphere_brick = bake_analytic_sphere_brick(A_RAD, 0.005);

    let (mut checks, cases_json) = run_sphere_cases(&rt, &hw_k, &sphere_brick, &[4, 8, 16])?;
    let skip_bench = std::env::var("LAM_HW_M1_NO_BENCH").as_deref() == Ok("1");
    let bench_json = if skip_bench {
        Vec::new()
    } else {
        let (bc, bj) = run_575k_benchmark(&rt, &hw_k, &sphere_brick)?;
        checks.extend(bc);
        bj
    };

    Ok((
        backend,
        checks,
        json!({
            "sphere_dipole_cases": cases_json,
            "benchmarks_575k": bench_json,
        }),
    ))
}

/// Fast smoke runner for `lam_validate_test`: runs `a/dx = 4, 8` flat & wavy sphere dipole gates.
pub fn run_smoke(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    let rt = resolve_runtime(opts)?;
    let backend = rt.backend().to_string();
    let hw_k = HullwaveKernels::new(&rt).map_err(|e| e.to_string())?;
    let sphere_brick = bake_analytic_sphere_brick(A_RAD, 0.01);
    let (checks, cases_json) = run_sphere_cases(&rt, &hw_k, &sphere_brick, &[4, 8])?;
    Ok((backend, checks, json!({ "sphere_dipole_cases": cases_json })))
}
