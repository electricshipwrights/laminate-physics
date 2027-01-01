//! Native Rust Milestone 2-3 Cut-Cell Zakharov RK4 Free-Surface & Force Sanity Suite
//! (`hullwave_rk4`, replacing `scripts/validate_hullwave_rk4.py`):
//!
//! Runs directly on compiled `HullwaveKernels` + `HullwaveRk4Kernels` (C99 CPU or Apple Metal GPU):
//! - **Level 2 Body-Free Wave Tests:**
//!   - 2.1 Linear standing wave (`kA = 1e-3`, 3 periods, `upwind = 1.0`): period & energy conservation
//!   - 2.2 Steep nonlinear standing wave (`kA = 0.1`, 2 periods, `upwind = 0 & 1`): energy drift `< 1e-3`
//!   - 2.3 Upwind `2h` saw-tooth decay rate at `U = 1 m/s` (`upwind = 0` vs `upwind = 1`)
//!   - 2.4 Relaxation-zone sponge wave damping (200 steps): `E1 / E0 < 0.05`
//!   - 2.5 Head seas at forward speed (`U = 1.3288 m/s`, `lambda = 1 m`, 222 RK4 steps)
//! - **Force Sanity Checks:**
//!   - A. Calm-water Wigley hydrostatics (`L = 2, B = 0.2, T = 0.125`, 25 mm grid): `< 3%` error
//!   - B. Submerged sphere d'Alembert paradox (`U = 1 m/s`, `65x65x41` grid): `|Fx_steady| / qA < 1%`

use std::f64::consts::PI;

use lam_artifacts::SdfBrickArtifact;
use lam_gen_hullwave::{
    Complex as HwComplex, HullwaveKernels, HwCutCellData_lay_F32 as HwCut,
    HwCutCellOp_lay_F32 as HwOp, HwMgCell_lay_F32 as HwMg, Quat2x2 as HwQuat,
    SdfPose_lay_F32 as HwPose, SdfTwoLevelDims as HwBrickDims,
    SdfTwoLevelGeom_lay_F32 as HwBrickGeom, Tuple2 as HwTup2, Tuple2_2 as HwTup2Inner,
    Vec3 as HwVec3,
};
use lam_gen_hullwave_rk4::{
    Complex as RkComplex, HullwaveRk4Kernels, HwCutCellData_lay_F32 as RkCut,
    HwWaterplaneNode_lay_F32 as RkWp, Quat2x2 as RkQuat, SdfPose_lay_F32 as RkPose,
    SdfTwoLevelDims as RkBrickDims, SdfTwoLevelGeom_lay_F32 as RkBrickGeom,
    Tuple2 as RkTup2, Tuple2_2 as RkTup2Outer, Vec3 as RkVec3,
};
use lam_hullwave::grid::{
    build_hstencil, build_wsig, column_dtn_fv, relaxation_coeff, sigma_nodes_stretched,
    stretched_nodes,
};
use lam_hullwave::{bake_analytic_sphere_brick, bake_offset_hull_brick};
use lam_rt::{Backend, Buffer, FaultBits, LamError, Runtime};
use serde_json::{Value, json};

use crate::{CheckLine, ValidateOptions, max_or_nan};

const GRAV: f64 = 9.81;
const RHO: f64 = 1000.0;
const A_RAD: f64 = 0.2;

fn linspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    if n <= 1 {
        return vec![a];
    }
    let den = (n - 1) as f64;
    (0..n).map(|i| a + (b - a) * (i as f64) / den).collect()
}

fn hw_dims(nx: usize, ny: usize, nz: usize) -> HwTup2 {
    HwTup2 {
        _1: nx as i32,
        _2: HwTup2Inner {
            _1: ny as i32,
            _2: nz as i32,
        },
    }
}

fn rk_dims(nx: usize, ny: usize, nz: usize) -> RkTup2Outer {
    RkTup2Outer {
        _1: nx as i32,
        _2: RkTup2 {
            _1: ny as i32,
            _2: nz as i32,
        },
    }
}

fn make_sigma_1d(dz0: f64, h: f64, ratio: f64) -> Vec<f64> {
    let ds0 = dz0 / h;
    let mut s = vec![0.0_f64];
    let mut cur = 0.0_f64;
    let mut step = ds0;
    while cur + step < 1.0 - 0.5 * step {
        cur += step;
        s.push(cur);
        step *= ratio;
    }
    s.push(1.0);
    s.reverse();
    s.into_iter().map(|v| -v).collect()
}

/// Discrete 1D standing-wave dispersion relation matching `validate_hullwave_rk4.py:discrete_dispersion_1d`.
fn discrete_dispersion_1d(sig: &[f64], h: f64, k: f64, dx: f64, wsig: &[f64; 5]) -> (f64, f64) {
    let lam_x = -4.0 * (0.5 * k * dx).sin().powi(2) / (dx * dx);
    let kap = column_dtn_fv(&[lam_x], sig, h, wsig)[0];
    let om_h = (GRAV * kap).sqrt();
    let om_ex = (GRAV * k * (k * h).tanh()).sqrt();
    (om_h, om_ex)
}

fn airy_target(
    amp: f64,
    k: f64,
    beta: f64,
    h: f64,
    x: &[f64],
    y: &[f64],
    t: f64,
    s_frame: f64,
) -> (Vec<f32>, Vec<f32>) {
    let om = (GRAV * k * (k * h).tanh()).sqrt();
    let kx = k * beta.cos();
    let ky = k * beta.sin();
    let coeff = (GRAV * amp) / om;
    let denom_h = 1.0 + (-2.0 * k * h).exp();
    let (nx, ny) = (x.len(), y.len());
    let mut eta = Vec::with_capacity(nx * ny);
    let mut phi = Vec::with_capacity(nx * ny);
    for &xv in x {
        for &yv in y {
            let th = kx * (xv + s_frame) + ky * yv - om * t;
            let e_v = amp * th.cos();
            let ratio = (k * e_v).exp() * (1.0 + (-2.0 * k * (h + e_v)).exp()) / denom_h;
            eta.push(e_v as f32);
            phi.push((coeff * ratio * th.sin()) as f32);
        }
    }
    (eta, phi)
}

fn bake_dummy_far_brick() -> Result<SdfBrickArtifact, String> {
    let xs = [-0.1, 0.0, 0.1];
    let zs = [100.0, 100.1, 100.2];
    let mut hb = vec![0.05_f64; 9];
    for k in 0..3 {
        hb[k] = 0.0;
        hb[6 + k] = 0.0;
    }
    bake_offset_hull_brick(&xs, &zs, &hb, 0.05, 2)
}

fn bake_wigley_brick(fine_spacing: f64) -> Result<SdfBrickArtifact, String> {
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
            let zt = zv.min(0.0) / t;
            let fz = (1.0 - zt * zt).max(0.0);
            hb[i * zs.len() + k] = 0.5 * b * fx * fz;
        }
    }
    bake_offset_hull_brick(&xs, &zs, &hb, fine_spacing, 4)
}

fn cut_hw_to_rk4(src: &[HwCut]) -> Vec<RkCut> {
    src.iter()
        .map(|c| RkCut {
            cx: RkComplex { re: c.cx.re, im: c.cx.im },
            cy: RkComplex { re: c.cy.re, im: c.cy.im },
            cz: RkComplex { re: c.cz.re, im: c.cz.im },
            cXs: c.cXs,
            cYs: c.cYs,
            dex: c.dex,
            act: c.act,
            phiSdf: c.phiSdf,
            hullS: RkVec3 { x: c.hullS.x, y: c.hullS.y, z: c.hullS.z },
            hullXB: RkVec3 { x: c.hullXB.x, y: c.hullXB.y, z: c.hullXB.z },
            hullNB: RkVec3 { x: c.hullNB.x, y: c.hullNB.y, z: c.hullNB.z },
        })
        .collect()
}

fn unpack_cut_for_solve(cut: &[HwCut]) -> (Vec<HwOp>, Vec<HwMg>) {
    let mut ops = Vec::with_capacity(cut.len());
    let mut mg0 = Vec::with_capacity(cut.len());
    for c in cut {
        ops.push(HwOp {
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
        mg0.push(HwMg {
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

struct Rk4CutCellSim<'a> {
    rt: &'a Runtime,
    hw_k: &'a HullwaveKernels,
    rk4_k: &'a HullwaveRk4Kernels,
    nx: usize,
    ny: usize,
    nz: usize,
    n: usize,
    nf: usize,
    x: Vec<f64>,
    y: Vec<f64>,
    h: f64,
    upwind: f64,
    rtol: f64,
    max_it: i32,
    use_cross: bool,
    has_hull: bool,
    cg: [f64; 3],
    wsig: [f64; 5],
    mg_dims: [[usize; 3]; 5],
    // Static GPU buffers
    bx: Buffer<f32>,
    by: Buffer<f32>,
    bsig: Buffer<f32>,
    bgrid_shape: Buffer<i32>,
    bcs: [Buffer<i32>; 4],
    bpool: Buffer<f32>,
    bslots: Buffer<i32>,
    bcoarse: Buffer<f32>,
    bsx_idx: Buffer<i32>,
    bsx_d1: Buffer<f32>,
    bsx_d4: Buffer<f32>,
    bsy_idx: Buffer<i32>,
    bsy_d1: Buffer<f32>,
    bsy_d4: Buffer<f32>,
    bnu: Buffer<f32>,
    hw_bdims: HwBrickDims,
    hw_bgeom: HwBrickGeom,
    rk_bdims: RkBrickDims,
    rk_bgeom: RkBrickGeom,
    // Mutable state
    eta: Vec<f32>,
    phi_s: Vec<f32>,
    eta_t: Vec<f32>,
    phi_t: Vec<f32>,
    phi: Vec<f32>,
    phi_prev: Vec<f32>,
    last_w: Vec<f32>,
    last_forces: [f64; 10], // [Fx, Fy, Fz, Mx, My, Mz, Fx_hyd, Fx_steady, Fx_unsteady, Fz_hyd]
}

impl<'a> Rk4CutCellSim<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        rt: &'a Runtime,
        hw_k: &'a HullwaveKernels,
        rk4_k: &'a HullwaveRk4Kernels,
        x: &[f64],
        y: &[f64],
        sig: &[f64],
        h: f64,
        brick: &SdfBrickArtifact,
        cg: [f64; 3],
        nu: Option<&[f64]>,
        upwind: f64,
        rtol: f64,
        max_it: i32,
        use_cross: bool,
        has_hull: bool,
    ) -> Result<Self, String> {
        let (nx, ny, nz) = (x.len(), y.len(), sig.len());
        let n = nx * ny * nz;
        let nf = nx * ny;
        let wsig = build_wsig(sig)?;
        let (sxi, sxd1, sxd4) = build_hstencil(x);
        let (syi, syd1, syd4) = build_hstencil(y);
        let flat_i = |v: &[[usize; 5]]| -> Vec<i32> {
            v.iter().flat_map(|r| r.iter().map(|&k| k as i32)).collect()
        };
        let flat_f = |v: &[[f64; 5]]| -> Vec<f32> {
            v.iter().flat_map(|r| r.iter().map(|&k| k as f32)).collect()
        };

        let mut mg_dims = [[nx, ny, nz]; 5];
        for lv in 1..5 {
            let [px, py, pz] = mg_dims[lv - 1];
            mg_dims[lv] = [px.div_ceil(2), py.div_ceil(2), pz.div_ceil(2)];
        }
        let bcs = [
            rt.alloc_zeroed::<i32>(mg_dims[1][0] * mg_dims[1][1] * mg_dims[1][2]).map_err(|e| e.to_string())?,
            rt.alloc_zeroed::<i32>(mg_dims[2][0] * mg_dims[2][1] * mg_dims[2][2]).map_err(|e| e.to_string())?,
            rt.alloc_zeroed::<i32>(mg_dims[3][0] * mg_dims[3][1] * mg_dims[3][2]).map_err(|e| e.to_string())?,
            rt.alloc_zeroed::<i32>(mg_dims[4][0] * mg_dims[4][1] * mg_dims[4][2]).map_err(|e| e.to_string())?,
        ];

        let nu_f32: Vec<f32> = match nu {
            Some(v) => v.iter().map(|&a| a as f32).collect(),
            None => vec![0.0_f32; nf],
        };
        let m = &brick.meta;
        let hw_bdims = HwBrickDims {
            nx: m.dims[0] as i32, ny: m.dims[1] as i32, nz: m.dims[2] as i32,
            blockSize: m.block_size as i32,
            bdx: m.block_dims[0] as i32, bdy: m.block_dims[1] as i32, bdz: m.block_dims[2] as i32,
            cnx: m.coarse.dims[0] as i32, cny: m.coarse.dims[1] as i32, cnz: m.coarse.dims[2] as i32,
            symAxis: m.sym_axis,
        };
        let hw_bgeom = HwBrickGeom {
            fineOrigin: HwVec3 { x: m.origin[0] as f32, y: m.origin[1] as f32, z: m.origin[2] as f32 },
            fineSpacing: HwVec3 { x: m.spacing[0] as f32, y: m.spacing[1] as f32, z: m.spacing[2] as f32 },
            coarseOrigin: HwVec3 { x: m.coarse.origin[0] as f32, y: m.coarse.origin[1] as f32, z: m.coarse.origin[2] as f32 },
            coarseSpacing: HwVec3 { x: m.coarse.spacing[0] as f32, y: m.coarse.spacing[1] as f32, z: m.coarse.spacing[2] as f32 },
            symValue: m.sym_value as f32,
        };
        let rk_bdims = RkBrickDims {
            nx: hw_bdims.nx, ny: hw_bdims.ny, nz: hw_bdims.nz,
            blockSize: hw_bdims.blockSize,
            bdx: hw_bdims.bdx, bdy: hw_bdims.bdy, bdz: hw_bdims.bdz,
            cnx: hw_bdims.cnx, cny: hw_bdims.cny, cnz: hw_bdims.cnz,
            symAxis: hw_bdims.symAxis,
        };
        let rk_bgeom = RkBrickGeom {
            fineOrigin: RkVec3 { x: hw_bgeom.fineOrigin.x, y: hw_bgeom.fineOrigin.y, z: hw_bgeom.fineOrigin.z },
            fineSpacing: RkVec3 { x: hw_bgeom.fineSpacing.x, y: hw_bgeom.fineSpacing.y, z: hw_bgeom.fineSpacing.z },
            coarseOrigin: RkVec3 { x: hw_bgeom.coarseOrigin.x, y: hw_bgeom.coarseOrigin.y, z: hw_bgeom.coarseOrigin.z },
            coarseSpacing: RkVec3 { x: hw_bgeom.coarseSpacing.x, y: hw_bgeom.coarseSpacing.y, z: hw_bgeom.coarseSpacing.z },
            symValue: hw_bgeom.symValue,
        };

        Ok(Self {
            rt, hw_k, rk4_k, nx, ny, nz, n, nf,
            x: x.to_vec(), y: y.to_vec(),
            h, upwind, rtol, max_it, use_cross, has_hull, cg, wsig, mg_dims,
            bx: rt.buffer_from_slice(&x.iter().map(|&v| v as f32).collect::<Vec<_>>()).map_err(|e| e.to_string())?,
            by: rt.buffer_from_slice(&y.iter().map(|&v| v as f32).collect::<Vec<_>>()).map_err(|e| e.to_string())?,
            bsig: rt.buffer_from_slice(&sig.iter().map(|&v| v as f32).collect::<Vec<_>>()).map_err(|e| e.to_string())?,
            bgrid_shape: rt.alloc_zeroed::<i32>(n).map_err(|e| e.to_string())?,
            bcs,
            bpool: rt.buffer_from_slice(&brick.pool).map_err(|e| e.to_string())?,
            bslots: rt.buffer_from_slice(&brick.slots).map_err(|e| e.to_string())?,
            bcoarse: rt.buffer_from_slice(&brick.coarse).map_err(|e| e.to_string())?,
            bsx_idx: rt.buffer_from_slice(&flat_i(&sxi)).map_err(|e| e.to_string())?,
            bsx_d1: rt.buffer_from_slice(&flat_f(&sxd1)).map_err(|e| e.to_string())?,
            bsx_d4: rt.buffer_from_slice(&flat_f(&sxd4)).map_err(|e| e.to_string())?,
            bsy_idx: rt.buffer_from_slice(&flat_i(&syi)).map_err(|e| e.to_string())?,
            bsy_d1: rt.buffer_from_slice(&flat_f(&syd1)).map_err(|e| e.to_string())?,
            bsy_d4: rt.buffer_from_slice(&flat_f(&syd4)).map_err(|e| e.to_string())?,
            bnu: rt.buffer_from_slice(&nu_f32).map_err(|e| e.to_string())?,
            hw_bdims, hw_bgeom, rk_bdims, rk_bgeom,
            eta: vec![0.0_f32; nf],
            phi_s: vec![0.0_f32; nf],
            eta_t: vec![0.0_f32; nf],
            phi_t: vec![0.0_f32; nf],
            phi: vec![0.0_f32; n],
            phi_prev: vec![0.0_f32; n],
            last_w: vec![0.0_f32; nf],
            last_forces: [0.0; 10],
        })
    }

    fn set_state(&mut self, eta: Vec<f32>, phi_s: Vec<f32>) {
        self.eta = eta;
        self.phi_s = phi_s;
        self.phi.fill(0.0);
        self.phi_prev.fill(0.0);
    }

    fn set_target(&mut self, eta_t: Vec<f32>, phi_t: Vec<f32>) {
        self.eta_t = eta_t;
        self.phi_t = phi_t;
    }

    fn eval_stage(&mut self, u_spd: f64, compute_forces: bool, dt_bdf: f64) -> Result<(Vec<f32>, Vec<f32>), String> {
        let beta_raw = self.rt.buffer_from_slice(&self.eta).map_err(|e| e.to_string())?;
        let bphi_s_raw = self.rt.buffer_from_slice(&self.phi_s).map_err(|e| e.to_string())?;

        let (wp_vec, eta_filled, phi_s_filled) = if self.has_hull {
            let rk_pose = RkPose {
                cg: RkVec3 { x: self.cg[0] as f32, y: self.cg[1] as f32, z: self.cg[2] as f32 },
                pivot: RkVec3 { x: 0.0, y: 0.0, z: 0.0 },
                quat: RkQuat { wx: RkComplex { re: 1.0, im: 0.0 }, yz: RkComplex { re: 0.0, im: 0.0 } },
                demihullOffset: 0.0,
            };
            let wp = self
                .rk4_k
                .hw_fs_waterplane_fill_f32(
                    &beta_raw, &bphi_s_raw, &self.bx, &self.by,
                    RkTup2 { _1: self.nx as i32, _2: self.ny as i32 },
                    &self.bpool, &self.bslots, &self.bcoarse,
                    self.rk_bdims, self.rk_bgeom, rk_pose,
                )
                .map_err(|e| e.to_string())?
                .to_vec();
            let ef: Vec<f32> = wp.iter().map(|w| w.eta).collect();
            let pf: Vec<f32> = wp.iter().map(|w| w.phiS).collect();
            (wp, ef, pf)
        } else {
            let wp: Vec<RkWp> = (0..self.nf)
                .map(|i| RkWp {
                    eta: self.eta[i],
                    phiS: self.phi_s[i],
                    layer: 0,
                    nh: RkComplex { re: 0.0, im: 0.0 },
                })
                .collect();
            (wp, self.eta.clone(), self.phi_s.clone())
        };

        let beta = self.rt.buffer_from_slice(&eta_filled).map_err(|e| e.to_string())?;
        let bphi_s = self.rt.buffer_from_slice(&phi_s_filled).map_err(|e| e.to_string())?;
        let bwp = self.rt.buffer_from_slice(&wp_vec).map_err(|e| e.to_string())?;

        let hw_pose = HwPose {
            cg: HwVec3 { x: self.cg[0] as f32, y: self.cg[1] as f32, z: self.cg[2] as f32 },
            pivot: HwVec3 { x: 0.0, y: 0.0, z: 0.0 },
            quat: HwQuat { wx: HwComplex { re: 1.0, im: 0.0 }, yz: HwComplex { re: 0.0, im: 0.0 } },
            demihullOffset: 0.0,
        };
        let cut_hw = self
            .hw_k
            .hw1_cutcell_assemble_f32(
                &self.bx, &self.by, &self.bsig, &beta, &self.bgrid_shape,
                self.h as f32, hw_dims(self.nx, self.ny, self.nz),
                &self.bpool, &self.bslots, &self.bcoarse,
                self.hw_bdims, self.hw_bgeom, hw_pose,
            )
            .map_err(|e| e.to_string())?
            .to_vec();
        let (ops, mg0) = unpack_cut_for_solve(&cut_hw);
        let bop = self.rt.buffer_from_slice(&ops).map_err(|e| e.to_string())?;
        let bmg0 = self.rt.buffer_from_slice(&mg0).map_err(|e| e.to_string())?;
        let mut mgs: Vec<Buffer<HwMg>> = Vec::with_capacity(4);
        for lv in 0..4 {
            let [fx, fy, fz] = self.mg_dims[lv];
            let fine = if lv == 0 { &bmg0 } else { &mgs[lv - 1] };
            let next = self
                .hw_k
                .hw_mg_coarsen_f32(fine, &self.bcs[lv], hw_dims(fx, fy, fz))
                .map_err(|e| e.to_string())?;
            mgs.push(next);
        }

        let cut_rk = cut_hw_to_rk4(&cut_hw);
        let bcut_rk = self.rt.buffer_from_slice(&cut_rk).map_err(|e| e.to_string())?;
        let uc = if self.use_cross { 1 } else { 0 };
        let u_body = RkVec3 { x: u_spd as f32, y: 0.0, z: 0.0 };
        let om0 = RkVec3 { x: 0.0, y: 0.0, z: 0.0 };
        let xg = RkVec3 { x: self.cg[0] as f32, y: self.cg[1] as f32, z: self.cg[2] as f32 };
        let brhs = self
            .rk4_k
            .hw1_cutcell_rhs_f32(&bcut_rk, &bphi_s, u_body, om0, xg, rk_dims(self.nx, self.ny, self.nz), uc)
            .map_err(|e| e.to_string())?;
        let bx0 = self.rt.buffer_from_slice(&self.phi).map_err(|e| e.to_string())?;
        let mut sol_vec = match self.hw_k.hw1_cutcell_solve_f32(
            &bop, &mgs[0], &mgs[1], &mgs[2], &mgs[3], &brhs, &bx0,
            hw_dims(self.nx, self.ny, self.nz), uc, self.rtol, self.max_it,
        ) {
            Ok(b) => b.to_vec(),
            Err(LamError::KernelFault { bits, .. }) if bits.0 == FaultBits::NOCONVERGE => {
                // Retry with higher tolerance on f32 boundary cases
                self.hw_k
                    .hw1_cutcell_solve_f32(
                        &bop, &mgs[0], &mgs[1], &mgs[2], &mgs[3], &brhs, &bx0,
                        hw_dims(self.nx, self.ny, self.nz), uc, 1.0e-5, self.max_it * 3,
                    )
                    .map_err(|e| e.to_string())?
                    .to_vec()
            }
            Err(e) => return Err(e.to_string()),
        };
        for ix in 0..self.nx {
            for iy in 0..self.ny {
                let ij = ix * self.ny + iy;
                sol_vec[ij * self.nz + (self.nz - 1)] = phi_s_filled[ij];
            }
        }
        self.phi = sol_vec;
        let bphi = self.rt.buffer_from_slice(&self.phi).map_err(|e| e.to_string())?;
        let beta_t = self.rt.buffer_from_slice(&self.eta_t).map_err(|e| e.to_string())?;
        let bphi_t = self.rt.buffer_from_slice(&self.phi_t).map_err(|e| e.to_string())?;

        let fs_vec = self
            .rk4_k
            .hw_fs_rhs_f32(
                &bphi, &bcut_rk, &bwp, &self.bnu, &beta_t, &bphi_t,
                &self.bx, &self.by, &self.bsig,
                &self.bsx_idx, &self.bsx_d1, &self.bsx_d4,
                &self.bsy_idx, &self.bsy_d1, &self.bsy_d4,
                self.wsig[0] as f32, self.wsig[1] as f32, self.wsig[2] as f32,
                self.wsig[3] as f32, self.wsig[4] as f32,
                self.h as f32, GRAV as f32, u_spd as f32, self.upwind as f32,
                rk_dims(self.nx, self.ny, self.nz),
            )
            .map_err(|e| e.to_string())?
            .to_vec();
        let mut k_eta = Vec::with_capacity(self.nf);
        let mut k_phi = Vec::with_capacity(self.nf);
        for (i, v) in fs_vec.iter().enumerate() {
            k_eta.push(v.x);
            k_phi.push(v.y);
            self.last_w[i] = v.z;
        }

        if compute_forces && self.has_hull {
            let dphi_dt: Vec<f32> = if dt_bdf > 1.0e-12 {
                let inv_dt = (1.0 / dt_bdf) as f32;
                self.phi
                    .iter()
                    .zip(&self.phi_prev)
                    .map(|(&p, &pp)| (p - pp) * inv_dt)
                    .collect()
            } else {
                vec![0.0_f32; self.n]
            };
            let bdphi = self.rt.buffer_from_slice(&dphi_dt).map_err(|e| e.to_string())?;
            let fb = self
                .rk4_k
                .hw1_cutcell_forces_f32(
                    &bphi, &bdphi, &bcut_rk, &bphi_s, &beta,
                    &self.bx, &self.by, &self.bsig,
                    self.h as f32, RHO as f32, GRAV as f32, u_spd as f32,
                    u_body, om0, xg, rk_dims(self.nx, self.ny, self.nz),
                )
                .map_err(|e| e.to_string())?;
            self.last_forces = [
                fb.force.x as f64,
                fb.force.y as f64,
                fb.force.z as f64,
                fb.moment.x as f64,
                fb.moment.y as f64,
                fb.moment.z as f64,
                fb.fxHydro as f64,
                fb.fxSteady as f64,
                fb.fxUnsteady as f64,
                fb.fzHydro as f64,
            ];
        }

        Ok((k_eta, k_phi))
    }

    fn rk4_step_calm(&mut self, t: f64, dt: f64, u_inf: f64, t_ramp: f64, compute_forces: bool) -> Result<(), String> {
        let eta0 = self.eta.clone();
        let phi0 = self.phi_s.clone();
        let ts = [t, t + 0.5 * dt, t + 0.5 * dt, t + dt];
        let fracs = [0.5_f64, 0.5, 1.0];
        let mut ks_e = Vec::with_capacity(4);
        let mut ks_p = Vec::with_capacity(4);
        for s in 0..4 {
            let tt = ts[s];
            let u = if t_ramp > 0.0 && tt < t_ramp {
                if tt <= 0.0 { 0.0 } else { 0.5 * u_inf * (1.0 - (PI * tt / t_ramp).cos()) }
            } else {
                u_inf
            };
            let do_f = s == 0 && compute_forces;
            let (ke, kp) = self.eval_stage(u, do_f, if s == 0 { dt } else { 0.0 })?;
            if s == 0 {
                self.phi_prev.copy_from_slice(&self.phi);
            }
            if s < 3 {
                let f = (fracs[s] * dt) as f32;
                for i in 0..self.nf {
                    self.eta[i] = eta0[i] + f * ke[i];
                    self.phi_s[i] = phi0[i] + f * kp[i];
                }
            }
            ks_e.push(ke);
            ks_p.push(kp);
        }
        let c6 = (dt / 6.0) as f32;
        for i in 0..self.nf {
            self.eta[i] = eta0[i] + c6 * (ks_e[0][i] + 2.0 * ks_e[1][i] + 2.0 * ks_e[2][i] + ks_e[3][i]);
            self.phi_s[i] = phi0[i] + c6 * (ks_p[0][i] + 2.0 * ks_p[1][i] + 2.0 * ks_p[2][i] + ks_p[3][i]);
        }
        Ok(())
    }

    fn rk4_step_wave<F>(&mut self, t: f64, dt: f64, u_spd: f64, target_fn: F) -> Result<(), String>
    where
        F: Fn(f64) -> (Vec<f32>, Vec<f32>),
    {
        let eta0 = self.eta.clone();
        let phi0 = self.phi_s.clone();
        let ts = [t, t + 0.5 * dt, t + 0.5 * dt, t + dt];
        let fracs = [0.5_f64, 0.5, 1.0];
        let mut ks_e = Vec::with_capacity(4);
        let mut ks_p = Vec::with_capacity(4);
        for s in 0..4 {
            let (et, pt) = target_fn(ts[s]);
            self.set_target(et, pt);
            let (ke, kp) = self.eval_stage(u_spd, false, 0.0)?;
            if s < 3 {
                let f = (fracs[s] * dt) as f32;
                for i in 0..self.nf {
                    self.eta[i] = eta0[i] + f * ke[i];
                    self.phi_s[i] = phi0[i] + f * kp[i];
                }
            }
            ks_e.push(ke);
            ks_p.push(kp);
        }
        let c6 = (dt / 6.0) as f32;
        for i in 0..self.nf {
            self.eta[i] = eta0[i] + c6 * (ks_e[0][i] + 2.0 * ks_e[1][i] + 2.0 * ks_e[2][i] + ks_e[3][i]);
            self.phi_s[i] = phi0[i] + c6 * (ks_p[0][i] + 2.0 * ks_p[1][i] + 2.0 * ks_p[2][i] + ks_p[3][i]);
        }
        Ok(())
    }

    fn wave_energy(&mut self) -> Result<f64, String> {
        let _ = self.eval_stage(0.0, false, 0.0)?;
        let tw = |a: &[f64]| -> Vec<f64> {
            let n = a.len();
            if n <= 1 {
                return vec![1.0; n];
            }
            let mut out = vec![0.0_f64; n];
            out[0] = 0.5 * (a[1] - a[0]);
            out[n - 1] = 0.5 * (a[n - 1] - a[n - 2]);
            for i in 1..(n - 1) {
                out[i] = 0.5 * (a[i + 1] - a[i - 1]);
            }
            out
        };
        let wx = tw(&self.x);
        let wy = tw(&self.y);
        let (sxi, sxd1, _) = build_hstencil(&self.x);
        let (syi, syd1, _) = build_hstencil(&self.y);
        let mut ek = 0.0_f64;
        let mut ep = 0.0_f64;
        for ix in 0..self.nx {
            for iy in 0..self.ny {
                let ij = ix * self.ny + iy;
                let mut ex = 0.0_f64;
                let mut px = 0.0_f64;
                for m in 0..5 {
                    let k = sxi[ix][m] * self.ny + iy;
                    ex += sxd1[ix][m] * (self.eta[k] as f64);
                    px += sxd1[ix][m] * (self.phi_s[k] as f64);
                }
                let mut ey = 0.0_f64;
                let mut py = 0.0_f64;
                for m in 0..5 {
                    let k = ix * self.ny + syi[iy][m];
                    ey += syd1[iy][m] * (self.eta[k] as f64);
                    py += syd1[iy][m] * (self.phi_s[k] as f64);
                }
                let w_val = self.last_w[ij] as f64;
                let flux = w_val * (1.0 + ex * ex + ey * ey) - (ex * px + ey * py);
                let w_area = wx[ix] * wy[iy];
                let eta_v = self.eta[ij] as f64;
                let phi_v = self.phi_s[ij] as f64;
                ek += 0.5 * w_area * phi_v * flux;
                ep += 0.5 * GRAV * w_area * eta_v * eta_v;
            }
        }
        Ok(ek + ep)
    }
}

fn solve_3x3(mut a: [[f64; 4]; 3]) -> Result<[f64; 3], String> {
    for col in 0..3 {
        let mut piv = col;
        for row in (col + 1)..3 {
            if a[row][col].abs() > a[piv][col].abs() {
                piv = row;
            }
        }
        a.swap(col, piv);
        if a[col][col].abs() < 1.0e-18 {
            return Err("singular 3x3 normal matrix".to_string());
        }
        for row in (col + 1)..3 {
            let f = a[row][col] / a[col][col];
            for k in col..4 {
                a[row][k] -= f * a[col][k];
            }
        }
    }
    let mut c = [0.0_f64; 3];
    for i in (0..3).rev() {
        let mut rhs = a[i][3];
        for j in (i + 1)..3 {
            rhs -= a[i][j] * c[j];
        }
        c[i] = rhs / a[i][i];
    }
    Ok(c)
}

fn run_standing_wave(
    rt: &Runtime,
    hw_k: &HullwaveKernels,
    rk4_k: &HullwaveRk4Kernels,
    far_brick: &SdfBrickArtifact,
    k_a: f64,
    periods: usize,
    upwind: f64,
) -> Result<(f64, f64, f64, f64, f64), String> {
    let n_x = 32usize;
    let lam = 1.0_f64;
    let k = 2.0 * PI / lam;
    let h = 0.5_f64;
    let x = linspace(0.0, lam, n_x + 1);
    let dx = lam / (n_x as f64);
    let y = linspace(0.0, 2.0 * dx, 3);
    let sig = make_sigma_1d(0.5 * dx, h, 1.1);
    let mut sim = Rk4CutCellSim::new(
        rt, hw_k, rk4_k, &x, &y, &sig, h, far_brick, [0.0; 3], None, upwind, 2.0e-7, 30, true, false,
    )?;
    let (om_h, om_ex) = discrete_dispersion_1d(&sig, h, k, dx, &sim.wsig);
    let tp = 2.0 * PI / om_h;
    let steps_per_period = 40usize;
    let dt = tp / (steps_per_period as f64);
    let mut eta0 = vec![0.0_f32; sim.nf];
    for ix in 0..sim.nx {
        let val = ((k_a / k) * (k * x[ix]).cos()) as f32;
        for iy in 0..sim.ny {
            eta0[ix * sim.ny + iy] = val;
        }
    }
    let phi0 = vec![0.0_f32; sim.nf];
    sim.set_state(eta0, phi0);
    let e0 = sim.wave_energy()?;
    let nsteps = periods * steps_per_period;
    let mut ts = Vec::with_capacity(nsteps + 1);
    let mut etas = Vec::with_capacity(nsteps + 1);
    ts.push(0.0_f64);
    etas.push(sim.eta[1] as f64);
    let mut t = 0.0_f64;
    for _ in 0..nsteps {
        sim.rk4_step_calm(t, dt, 0.0, 0.0, false)?;
        t += dt;
        ts.push(t);
        etas.push(sim.eta[1] as f64);
    }
    let e1 = sim.wave_energy()?;
    let mut zc = Vec::new();
    for i in 0..(etas.len() - 1) {
        if (etas[i] >= 0.0) != (etas[i + 1] >= 0.0) {
            let denom = etas[i + 1] - etas[i];
            if denom.abs() > 1.0e-30 {
                zc.push(ts[i] - etas[i] * (ts[i + 1] - ts[i]) / denom);
            }
        }
    }
    let t_meas = if zc.len() >= 2 {
        2.0 * (zc[zc.len() - 1] - zc[0]) / ((zc.len() - 1) as f64)
    } else {
        f64::NAN
    };
    Ok((t_meas, tp, 2.0 * PI / om_ex, e0, e1))
}

fn run_sawtooth_test(
    rt: &Runtime,
    hw_k: &HullwaveKernels,
    rk4_k: &HullwaveRk4Kernels,
    far_brick: &SdfBrickArtifact,
) -> Result<(CheckLine, Value), String> {
    let n_x = 32usize;
    let lam = 1.0_f64;
    let h = 0.5_f64;
    let u_spd = 1.0_f64;
    let x = linspace(0.0, lam, n_x + 1);
    let dx = lam / (n_x as f64);
    let y = linspace(0.0, 2.0 * dx, 3);
    let sig = make_sigma_1d(0.5 * dx, h, 1.1);
    let dt = 0.25 * dx / u_spd;

    let mut ratio_u0 = f64::NAN;
    let mut log_rel_u1 = f64::NAN;
    for uw in [0.0_f64, 1.0_f64] {
        let mut sim = Rk4CutCellSim::new(
            rt, hw_k, rk4_k, &x, &y, &sig, h, far_brick, [0.0; 3], None, uw, 2.0e-7, 30, true, false,
        )?;
        let mut eta0 = vec![0.0_f32; sim.nf];
        for ix in 0..sim.nx {
            let sign = if ix % 2 == 0 { 1.0 } else { -1.0 };
            for iy in 0..sim.ny {
                eta0[ix * sim.ny + iy] = (1.0e-6 * sign) as f32;
            }
        }
        sim.set_state(eta0, vec![0.0_f32; sim.nf]);
        let e0 = sim.wave_energy()?;
        let mut t = 0.0_f64;
        for _ in 0..5 {
            sim.rk4_step_calm(t, dt, u_spd, 0.0, false)?;
            t += dt;
        }
        let e1 = sim.wave_energy()?;
        let ratio = e1 / e0;
        if uw == 0.0 {
            ratio_u0 = ratio;
        } else {
            let pred = (-2.0 * (4.0 * u_spd / (3.0 * dx)) * t).exp();
            log_rel_u1 = (ratio.ln() / pred.ln() - 1.0).abs();
        }
    }
    let ok = ratio_u0.is_finite()
        && (ratio_u0 - 1.0).abs() < 1.0e-4
        && log_rel_u1.is_finite()
        && log_rel_u1 < 5.0e-3;
    Ok((
        CheckLine::check(
            ok,
            format!("2.3 Upwind 2h saw-tooth decay: E1/E0(uw=0)={ratio_u0:.6} (~1), log_rel_err(uw=1)={log_rel_u1:.2e} (<5e-3)"),
        ),
        json!({ "ratio_uw0": ratio_u0, "log_rel_err_uw1": log_rel_u1 }),
    ))
}

fn run_wigley_hydrostatics(
    rt: &Runtime,
    hw_k: &HullwaveKernels,
    rk4_k: &HullwaveRk4Kernels,
    delta: f64,
    fine_spacing: f64,
) -> Result<(CheckLine, Value), String> {
    let w_brick = bake_wigley_brick(fine_spacing)?;
    let (l, b, t) = (2.0_f64, 0.2_f64, 0.125_f64);
    let exact_buoy = RHO * GRAV * (4.0 / 9.0) * l * b * t;
    let xw = stretched_nodes(-2.0, 2.0, delta, (-1.2, 1.2), 1.08);
    let yw = stretched_nodes(-1.0, 1.0, delta, (-0.3, 0.3), 1.08);
    let sigw = sigma_nodes_stretched(21, 1.05);
    let mut sim = Rk4CutCellSim::new(
        rt, hw_k, rk4_k, &xw, &yw, &sigw, 0.8, &w_brick, [0.0; 3], None, 1.0, 2.0e-7, 30, false, true,
    )?;
    let z = vec![0.0_f32; sim.nf];
    sim.set_state(z.clone(), z);
    let _ = sim.eval_stage(0.0, true, 0.0)?;
    let fz_hyd = sim.last_forces[9];
    let fx_hyd = sim.last_forces[6];
    let buoy_err_pct = (fz_hyd / exact_buoy - 1.0).abs() * 100.0;
    let ok = buoy_err_pct.is_finite() && buoy_err_pct < 3.0 && fx_hyd.is_finite() && fx_hyd.abs() < 0.1;
    Ok((
        CheckLine::check(
            ok,
            format!(
                "Force Check A: Wigley calm hydrostatics ({:.0}mm) Fz_hydro={fz_hyd:.3} N (exact {exact_buoy:.3} N, err={buoy_err_pct:.2}% <3%), Fx={fx_hyd:+.4} N",
                delta * 1.0e3
            ),
        ),
        json!({ "fz_hydro_n": fz_hyd, "exact_buoy_n": exact_buoy, "buoy_err_pct": buoy_err_pct, "fx_hydro_n": fx_hyd }),
    ))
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

/// Runs the full Milestone 2-3 RK4 free-surface & force sanity suite (Level 2 tests 2.1–2.5 + Force Checks A & B).
pub fn run(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    let rt = resolve_runtime(opts)?;
    let backend = rt.backend().to_string();
    let hw_k = HullwaveKernels::new(&rt).map_err(|e| e.to_string())?;
    let rk4_k = HullwaveRk4Kernels::new(&rt).map_err(|e| e.to_string())?;
    let far_brick = bake_dummy_far_brick()?;

    let mut checks = Vec::new();

    // 2.1 Linear standing wave
    let (tm, th, tex, e0, e1) = run_standing_wave(&rt, &hw_k, &rk4_k, &far_brick, 1.0e-3, 3, 1.0)?;
    let per_err = (tm / th - 1.0).abs();
    let disc_err = (th / tex - 1.0).abs();
    let e_drift = (e1 / e0 - 1.0).abs();
    checks.push(CheckLine::check(
        per_err.is_finite() && per_err < 5.0e-4 && disc_err < 1.0e-2 && e_drift < 1.0e-4,
        format!("2.1 Linear standing wave (kA=1e-3, 3T): T_err={per_err:.2e} (<5e-4), disc={disc_err:.2e} (<1e-2), E_drift={e_drift:.2e} (<1e-4)"),
    ));

    // 2.2 Steep nonlinear standing wave (centred & upwind)
    let mut steep_drifts = [0.0_f64; 2];
    for (idx_u, uw) in [0.0_f64, 1.0_f64].into_iter().enumerate() {
        let (_, _, _, e0s, e1s) = run_standing_wave(&rt, &hw_k, &rk4_k, &far_brick, 0.1, 2, uw)?;
        steep_drifts[idx_u] = (e1s / e0s - 1.0).abs();
    }
    let max_steep = max_or_nan(steep_drifts[0], steep_drifts[1]);
    checks.push(CheckLine::check(
        max_steep.is_finite() && max_steep < 1.0e-3,
        format!("2.2 Steep standing wave (kA=0.1, 2T): E_drift(uw=0)={:.2e}, E_drift(uw=1)={:.2e} (<1e-3)", steep_drifts[0], steep_drifts[1]),
    ));

    // 2.3 Upwind 2h saw-tooth decay rate
    let (c23, j23) = run_sawtooth_test(&rt, &hw_k, &rk4_k, &far_brick)?;
    checks.push(c23);

    // 2.4 Relaxation zone sponge wave damping
    let (e_ratio_sponge, c24) = {
        let lam = 1.0_f64;
        let k = 2.0 * PI;
        let h = 0.5_f64;
        let x = linspace(0.0, 4.0 * lam, 129);
        let dx = x[1] - x[0];
        let y = linspace(0.0, 2.0 * dx, 3);
        let sig = make_sigma_1d(0.5 * dx, h, 1.1);
        let om = (GRAV * k * (k * h).tanh()).sqrt();
        let nu = relaxation_coeff(&x, &y, 2.0 * om, 1.5 * lam, 1.5 * lam, 0.0, 0.0);
        let mut sim = Rk4CutCellSim::new(
            &rt, &hw_k, &rk4_k, &x, &y, &sig, h, &far_brick, [0.0; 3], Some(&nu), 1.0, 2.0e-7, 30, true, false,
        )?;
        let mut eta0 = vec![0.0_f32; sim.nf];
        for ix in 0..sim.nx {
            let val = (1.0e-3 * (k * x[ix]).cos()) as f32;
            for iy in 0..sim.ny {
                eta0[ix * sim.ny + iy] = val;
            }
        }
        sim.set_state(eta0, vec![0.0_f32; sim.nf]);
        let e0_sp = sim.wave_energy()?;
        let dt = (2.0 * PI / om) / 40.0;
        let mut t = 0.0_f64;
        for _ in 0..200 {
            sim.rk4_step_calm(t, dt, 0.0, 0.0, false)?;
            t += dt;
        }
        let e1_sp = sim.wave_energy()?;
        let ratio = e1_sp / e0_sp;
        (
            ratio,
            CheckLine::check(
                ratio.is_finite() && ratio < 0.05,
                format!("2.4 Sponge absorption (200 steps): E1/E0={ratio:.4} (<0.05)"),
            ),
        )
    };
    checks.push(c24);

    // 2.5 Head seas at forward speed (U = 1.3288 m/s, 222 RK4 steps)
    let (hs_amp, hs_lag, hs_res, c25) = {
        let lam = 1.0_f64;
        let k = 2.0 * PI / lam;
        let u_spd = 1.3288_f64;
        let dx = 0.025_f64;
        let l_dom = 8.0_f64;
        let zone = 1.5_f64;
        let h = 0.5_f64;
        let x = linspace(-0.5 * l_dom, 0.5 * l_dom, (l_dom / dx).round() as usize + 1);
        let y = linspace(0.0, 2.0 * dx, 3);
        let sig = make_sigma_1d(0.5 * dx, h, 1.1);
        let a_w = 0.01 / k;
        let om0 = (GRAV * k * (k * h).tanh()).sqrt();
        let om_e = om0 + k * u_spd;
        let nu = relaxation_coeff(&x, &y, 2.0 * om_e, zone, zone, 0.0, 0.0);
        let mut sim = Rk4CutCellSim::new(
            &rt, &hw_k, &rk4_k, &x, &y, &sig, h, &far_brick, [0.0; 3], Some(&nu), 1.0, 2.0e-7, 30, true, false,
        )?;
        let (e0_w, p0_w) = airy_target(a_w, k, PI, h, &x, &y, 0.0, 0.0);
        sim.set_state(e0_w, p0_w);
        let dt = 0.009_f64;
        let mut t = 0.0_f64;
        for _ in 0..222 {
            sim.rk4_step_wave(t, dt, u_spd, |tt| airy_target(a_w, k, PI, h, &x, &y, tt, u_spd * tt))?;
            t += dt;
        }
        // 3-parameter least-squares fit [cos(theta), sin(theta), 1] on inner window
        let mut ata = [[0.0_f64; 4]; 3];
        let inner_lim = 0.5 * l_dom - zone - 0.25;
        let mut samples = Vec::new();
        for (ix, &xv) in x.iter().enumerate() {
            if xv.abs() < inner_lim {
                let th = -k * (xv + u_spd * t) - om0 * t;
                let row = [th.cos(), th.sin(), 1.0];
                let yv = sim.eta[ix * sim.ny + 1] as f64;
                samples.push((row, yv));
                for r in 0..3 {
                    for c in 0..3 {
                        ata[r][c] += row[r] * row[c];
                    }
                    ata[r][3] += row[r] * yv;
                }
            }
        }
        let coef = solve_3x3(ata)?;
        let amp_r = coef[0].hypot(coef[1]) / a_w;
        let lag = coef[1].atan2(coef[0]);
        let mut max_r = 0.0_f64;
        for (row, yv) in samples {
            let pred = row[0] * coef[0] + row[1] * coef[1] + row[2] * coef[2];
            max_r = max_or_nan(max_r, (pred - yv).abs());
        }
        let res_r = max_r / a_w;
        let ok = (amp_r - 1.0).abs() < 0.02 && lag.abs() < 0.02 && res_r < 0.04;
        (
            amp_r,
            lag,
            res_r,
            CheckLine::check(
                ok,
                format!("2.5 Head seas (U=1.33, 222 RK4 steps): amp={amp_r:.4} (1+-0.02), lag={lag:+.4} rad (<0.02), res={res_r:.4} (<0.04)"),
            ),
        )
    };
    checks.push(c25);

    // Force Check A: Wigley calm hydrostatics (25 mm)
    let (ca, ja) = run_wigley_hydrostatics(&rt, &hw_k, &rk4_k, 0.025, 0.005)?;
    checks.push(ca);

    // Force Check B: Submerged sphere d'Alembert paradox
    let (dal_ratio, cb) = {
        let s_brick = bake_analytic_sphere_brick(A_RAD, 0.005);
        let xs = linspace(-0.8, 0.8, 65);
        let ys = linspace(-0.8, 0.8, 65);
        let sigs = linspace(-1.0, 0.0, 41);
        let mut sim_s = Rk4CutCellSim::new(
            &rt, &hw_k, &rk4_k, &xs, &ys, &sigs, 1.0, &s_brick, [0.0, 0.0, -0.5], None, 1.0, 2.0e-7, 30, false, true,
        )?;
        let z = vec![0.0_f32; sim_s.nf];
        sim_s.set_state(z.clone(), z);
        let _ = sim_s.eval_stage(1.0, true, 0.0)?;
        let q_ref = 0.5 * RHO * PI * A_RAD * A_RAD;
        let ratio = sim_s.last_forces[7].abs() / q_ref;
        (
            ratio,
            CheckLine::check(
                ratio.is_finite() && ratio < 0.01,
                format!(
                    "Force Check B: Sphere d'Alembert U=1.0: Fx_steady={:+.4} N ({:.3}% of qA <1%), Fz_hydro={:.3} N",
                    sim_s.last_forces[7],
                    ratio * 100.0,
                    sim_s.last_forces[9]
                ),
            ),
        )
    };
    checks.push(cb);

    Ok((
        backend,
        checks,
        json!({
            "standing_linear": { "per_err": per_err, "disc_err": disc_err, "e_drift": e_drift },
            "standing_steep": { "e_drift_uw0": steep_drifts[0], "e_drift_uw1": steep_drifts[1] },
            "sawtooth": j23,
            "sponge_e1_over_e0": e_ratio_sponge,
            "head_seas": { "amp_ratio": hs_amp, "lag_rad": hs_lag, "res": hs_res },
            "wigley_hydrostatics": ja,
            "sphere_dalembert_fx_over_qa": dal_ratio,
        }),
    ))
}

/// Fast smoke runner for `lam_validate_test`: runs Tests 2.1 (linear standing wave), 2.3 (upwind
/// saw-tooth decay), and compact 50 mm Wigley calm hydrostatics.
pub fn run_smoke(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    let rt = resolve_runtime(opts)?;
    let backend = rt.backend().to_string();
    let hw_k = HullwaveKernels::new(&rt).map_err(|e| e.to_string())?;
    let rk4_k = HullwaveRk4Kernels::new(&rt).map_err(|e| e.to_string())?;
    let far_brick = bake_dummy_far_brick()?;

    let (tm, th, tex, e0, e1) = run_standing_wave(&rt, &hw_k, &rk4_k, &far_brick, 1.0e-3, 3, 1.0)?;
    let per_err = (tm / th - 1.0).abs();
    let disc_err = (th / tex - 1.0).abs();
    let e_drift = (e1 / e0 - 1.0).abs();
    let c21 = CheckLine::check(
        per_err.is_finite() && per_err < 5.0e-4 && disc_err < 1.0e-2 && e_drift < 1.0e-4,
        format!("2.1 Linear standing wave (kA=1e-3, 3T): T_err={per_err:.2e}, disc={disc_err:.2e}, E_drift={e_drift:.2e}"),
    );
    let (c23, j23) = run_sawtooth_test(&rt, &hw_k, &rk4_k, &far_brick)?;
    let (ca, ja) = run_wigley_hydrostatics(&rt, &hw_k, &rk4_k, 0.05, 0.01)?;
    Ok((
        backend,
        vec![c21, c23, ca],
        json!({ "standing_linear": { "per_err": per_err, "e_drift": e_drift }, "sawtooth": j23, "wigley_hydrostatics": ja }),
    ))
}
