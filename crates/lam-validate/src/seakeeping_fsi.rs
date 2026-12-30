//! Native Rust Differentiable Finite-Re FSI Validation Suite (`seakeeping_fsi`, replacing
//! `scripts/validate_seakeeping_fsi.py`):
//! Validates `sk_evolve_two_level_fsi_f64`, `sk_step_two_level_6dof_f64` (`lam_seakeeping/seakeeping_fsi_grad.lay`),
//! and `vof3_evolve_two_level_f64` (`lam_vof/vof3d.lay`) across 6 hydrodynamic benchmarks:
//! - Test 1: Open-water uniform freestream preservation (`chi = 0` => `|F_x| < 1e-12 N`)
//! - Test 2: Finite-Re quadratic drag scaling (`F_x ~ U^2`, `p in [1.80, 2.10]`, `C_D` spread `< 15%`)
//!           on a 3D two-level `SDFBrick` sphere
//! - Test 3: Two-phase 1000:1 water+air free-surface Wigley hull hydrostatic rest, `zRef` shift
//!           invariance, towing speed scaling, and heave sensitivity
//! - Test 4: Decoupled `(bcTag, spongeW)` incident 2nd-order Stokes wave-maker + absorbing beach
//! - Test 5: Hybrid two-level Wigley hull + analytic 3D H105 T-foil & strut CSG drag sensitivity
//! - Test 6: Smooth differentiable VOF interface compression (`cAlphaSmooth`):
//!           6A closed-box solenoidal vortex conservation (`vof3_evolve_two_level_f64`),
//!           6B-1 closed-tank 1000:1 gravity sloshing sharpness & volume conservation,
//!           6B-2 open 1000:1 Wigley wave+towing rest/drag & free-surface sharpness

use std::f64::consts::PI;

use lam_rt::{LamBool, Runtime};
use lam_seakeeping::seakeeping_fsi_grad_gen as fg;
use serde_json::{Value, json};
use lam_gen_vof3d as vof;

use crate::{CheckLine, ValidateOptions};

const BC_FLUID: i32 = 0;
const BC_WALL: i32 = 1;
const BC_ATMOSPHERE: i32 = 2;
const BC_OPEN_OUTLET: i32 = 3;
const BC_DIRICHLET_INLET: i32 = 4;

const RHO_W: f64 = 1000.0;
const RHO_A: f64 = 1.2;
const GRAV_Z: f64 = 9.81;

// H105 baseline constants matching `stdlib/sdf_foil.lam` / `scripts/sdf_foil_py.py`.
const H105_ETA_T0: f64 = 0.379438116534871;
const H105_T0: f64 = 0.125780798001186;
const H105_ETA_C0: f64 = 0.645935633293794;
const H105_F0: f64 = 0.016827654576420;

struct TwoLevelBrickF64 {
    fine_dims: [usize; 3],
    fine_origin: [f64; 3],
    fine_spacing: [f64; 3],
    block_size: usize,
    block_dims: [usize; 3],
    coarse_dims: [usize; 3],
    coarse_origin: [f64; 3],
    coarse_spacing: [f64; 3],
    sym_axis: i32,
    sym_value: f64,
    slots: Vec<i32>,
    pool: Vec<f64>,
    coarse: Vec<f64>,
}

impl TwoLevelBrickF64 {
    fn fg_dims_geom(&self) -> (fg::SdfTwoLevelDims, fg::SdfTwoLevelGeom_lay_F64) {
        let dims = fg::SdfTwoLevelDims {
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
        let geom = fg::SdfTwoLevelGeom_lay_F64 {
            fineOrigin: fg::Vec3_F64 {
                x: self.fine_origin[0],
                y: self.fine_origin[1],
                z: self.fine_origin[2],
            },
            fineSpacing: fg::Vec3_F64 {
                x: self.fine_spacing[0],
                y: self.fine_spacing[1],
                z: self.fine_spacing[2],
            },
            coarseOrigin: fg::Vec3_F64 {
                x: self.coarse_origin[0],
                y: self.coarse_origin[1],
                z: self.coarse_origin[2],
            },
            coarseSpacing: fg::Vec3_F64 {
                x: self.coarse_spacing[0],
                y: self.coarse_spacing[1],
                z: self.coarse_spacing[2],
            },
            symValue: self.sym_value,
        };
        (dims, geom)
    }

    fn vof_dims_geom(&self) -> (vof::SdfTwoLevelDims, vof::SdfTwoLevelGeom_lay_F64) {
        let dims = vof::SdfTwoLevelDims {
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
        let geom = vof::SdfTwoLevelGeom_lay_F64 {
            fineOrigin: vof::Vec3_F64 {
                x: self.fine_origin[0],
                y: self.fine_origin[1],
                z: self.fine_origin[2],
            },
            fineSpacing: vof::Vec3_F64 {
                x: self.fine_spacing[0],
                y: self.fine_spacing[1],
                z: self.fine_spacing[2],
            },
            coarseOrigin: vof::Vec3_F64 {
                x: self.coarse_origin[0],
                y: self.coarse_origin[1],
                z: self.coarse_origin[2],
            },
            coarseSpacing: vof::Vec3_F64 {
                x: self.coarse_spacing[0],
                y: self.coarse_spacing[1],
                z: self.coarse_spacing[2],
            },
            symValue: self.sym_value,
        };
        (dims, geom)
    }

    fn pool_nonempty(&self) -> Vec<f64> {
        if self.pool.is_empty() {
            vec![0.0]
        } else {
            self.pool.clone()
        }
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
fn build_two_level_brick_f64<F: Fn(f64, f64, f64) -> f64>(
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
) -> TwoLevelBrickF64 {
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
    let coarse = pad_3d_quadratic_linear(&c_vals, coarse_dims, sym_axis);

    let reach = band + hx.max(hy).max(hz);
    let mut slots = vec![-1i32; bdx * bdy * bdz];
    let mut active_blocks: Vec<[usize; 3]> = Vec::new();
    for bx in 0..bdx {
        for by in 0..bdy {
            for bz in 0..bdz {
                let cnt = [
                    b.min(nx - bx * b),
                    b.min(ny - by * b),
                    b.min(nz - bz * b),
                ];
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
    let mut pool = vec![0.0; active_blocks.len() * blk_len];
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
                    pool[s * blk_len + (lx * e + ly) * e + lz] =
                        f_padded[(px_i * py + py_i) * pz + pz_i];
                }
            }
        }
    }

    TwoLevelBrickF64 {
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
        pool,
        coarse,
    }
}

fn analytic_wigley_phi_body(
    xb: f64,
    yb: f64,
    zb: f64,
    l_h: f64,
    b_h: f64,
    t_h: f64,
    f_h: f64,
    chine: f64,
) -> f64 {
    let half_l = 0.5 * l_h;
    let hx = xb.clamp(-half_l, half_l);
    let hz = zb.clamp(-t_h, f_h);
    let dx_box = xb.abs() - half_l;
    let dz_box = (-t_h - zb).max(zb - f_h);
    let xi = (2.0 * hx) / l_h;
    let fx = (1.0 - xi * xi).max(0.0);
    let dfx_dx = -(4.0 / l_h) * xi;
    let s = (-hz / t_h).max(0.0);
    let omc = 1.0 - chine;
    let fz = omc * (1.0 - s * s) + chine * (1.0 - s);
    let w_sub = (0.5 - zb / (0.5 * t_h)).clamp(0.0, 1.0);
    let dfz_dz = w_sub * ((omc * (2.0 * s) + chine) / t_h);
    let half_b = 0.5 * b_h;
    let yh = half_b * fx * fz;
    let hy_x = half_b * dfx_dx * fz;
    let hy_z = half_b * fx * dfz_dz;
    let d_skin = (yb.abs() - yh) / (1.0 + hy_x * hy_x + hy_z * hy_z).sqrt();
    let out_sq = d_skin.max(0.0).powi(2) + dx_box.max(0.0).powi(2) + dz_box.max(0.0).powi(2);
    let in_neg = d_skin.max(dx_box.max(dz_box)).min(0.0);
    out_sq.sqrt() + in_neg
}

fn bake_empty_brick() -> TwoLevelBrickF64 {
    build_two_level_brick_f64(
        |_, _, _| 10.0,
        [4, 4, 4],
        [-1.0, 0.0, -1.0],
        [0.5, 0.5, 0.5],
        [4, 4, 4],
        [-2.0, 0.0, -2.0],
        [1.0, 1.0, 1.0],
        2,
        0.1,
        1,
        0.0,
    )
}

fn bake_sphere_brick(radius: f64) -> TwoLevelBrickF64 {
    build_two_level_brick_f64(
        |x, y, z| (x * x + y * y + z * z).sqrt() - radius,
        [16, 10, 16],
        [-1.5 * radius, 0.0, -1.5 * radius],
        [3.0 * radius / 15.0, 1.5 * radius / 9.0, 3.0 * radius / 15.0],
        [9, 6, 9],
        [-3.0 * radius, 0.0, -3.0 * radius],
        [6.0 * radius / 8.0, 3.0 * radius / 5.0, 6.0 * radius / 8.0],
        2,
        0.5 * radius,
        1,
        0.0,
    )
}

fn bake_wigley_brick(l: f64, b: f64, t: f64) -> TwoLevelBrickF64 {
    build_two_level_brick_f64(
        |x, y, z| analytic_wigley_phi_body(x, y, z, l, b, t, 0.15 * l, 0.25 * t),
        [24, 10, 12],
        [-0.65 * l, 0.0, -1.3 * t],
        [1.30 * l / 23.0, 0.80 * b / 9.0, (1.3 * t + 0.3 * l) / 11.0],
        [10, 6, 7],
        [-1.0 * l, 0.0, -2.0 * t],
        [2.0 * l / 9.0, 1.5 * b / 5.0, (2.0 * t + 0.6 * l) / 6.0],
        2,
        0.15 * l,
        1,
        0.0,
    )
}

fn make_grid_pts(nx: usize, ny: usize, nz: usize, dx: f64) -> Vec<fg::Vec3_F64> {
    let mut pts = Vec::with_capacity(nx * ny * nz);
    for ix in 0..nx {
        let x = ((ix as f64) + 0.5) * dx;
        for iy in 0..ny {
            let y = ((iy as f64) + 0.5 - 0.5 * (ny as f64)) * dx;
            for iz in 0..nz {
                let z = ((iz as f64) + 0.5 - 0.5 * (nz as f64)) * dx;
                pts.push(fg::Vec3_F64 { x, y, z });
            }
        }
    }
    pts
}

fn default_wave() -> fg::Tuple2_3 {
    fg::Tuple2_3 {
        _1: fg::Tuple2_4 {
            _1: 0.0,
            _2: fg::Complex_F64 { re: 1.0, im: 0.0 },
        },
        _2: fg::Tuple2_5 {
            _1: fg::Complex_F64 { re: 0.0, im: 0.0 },
            _2: fg::Complex_F64 { re: 0.0, im: 1.0 },
        },
    }
}

fn make_wave(amp: f64, kx: f64, ky: f64, om0: f64, ome: f64, phase0: f64, depth: f64) -> fg::Tuple2_3 {
    fg::Tuple2_3 {
        _1: fg::Tuple2_4 {
            _1: amp,
            _2: fg::Complex_F64 { re: kx, im: ky },
        },
        _2: fg::Tuple2_5 {
            _1: fg::Complex_F64 { re: om0, im: ome },
            _2: fg::Complex_F64 {
                re: phase0,
                im: depth,
            },
        },
    }
}

fn make_h105_tfoil(thickness: f64, twist_deg: f64) -> [fg::SdfFoil3D_lay_F64; 4] {
    let mut foils = [fg::SdfFoil3D_lay_F64::default(); 4];
    let tw_rad = twist_deg.to_radians();

    // Slot 0: horizontal starboard H105 wing (mirrored across y = 0)
    let mut wing = fg::SdfFoil3D_lay_F64::default();
    wing.section.thickness = thickness;
    wing.section.xThickness = H105_ETA_T0;
    wing.section.camber = 0.024;
    wing.section.xCamber = 0.62;
    wing.section.teThickness = 0.0;
    wing.planform.spanMin = 0.0;
    wing.planform.spanMax = 0.95;
    wing.planform.chordRoot = 0.45;
    wing.planform.chordTip = 0.30;
    wing.planform.sweepTip = 0.12;
    wing.planform.dihedralTip = 0.06;
    wing.planform.twistRoot = tw_rad;
    wing.planform.twistTip = 0.5 * tw_rad;
    wing.planform.tipRadius = 0.01;
    wing.planform.capMin = LamBool(0);
    wing.mountOrigin = fg::Vec3_F64 {
        x: -0.10,
        y: 0.0,
        z: -0.70,
    };
    wing.mountQuat = fg::Quat2x2_F64 {
        wx: fg::Complex_F64 { re: 1.0, im: 0.0 },
        yz: fg::Complex_F64 { re: 0.0, im: 0.0 },
    };
    wing.symAxis = 1;
    wing.symValue = 0.0;
    wing.demiOff = 0.0;
    wing.csgOp = 1;
    wing.smoothK = 0.06;
    wing.active = LamBool(1);
    foils[0] = wing;

    // Slot 1: vertical centerline strut descending -z
    let mut strut = fg::SdfFoil3D_lay_F64::default();
    strut.section.thickness = 0.14;
    strut.section.xThickness = H105_ETA_T0;
    strut.section.camber = 0.0;
    strut.section.xCamber = H105_ETA_C0;
    strut.section.teThickness = 0.005;
    strut.planform.spanMin = 0.0;
    strut.planform.spanMax = 0.50;
    strut.planform.chordRoot = 0.35;
    strut.planform.chordTip = 0.28;
    strut.planform.tipRadius = 0.01;
    strut.planform.capMin = LamBool(1);
    strut.mountOrigin = fg::Vec3_F64 {
        x: -0.05,
        y: 0.0,
        z: -0.22,
    };
    strut.mountQuat = fg::Quat2x2_F64 {
        wx: fg::Complex_F64 {
            re: (-0.25 * PI).cos(),
            im: (-0.25 * PI).sin(),
        },
        yz: fg::Complex_F64 { re: 0.0, im: 0.0 },
    };
    strut.symAxis = -1;
    strut.symValue = 0.0;
    strut.demiOff = 0.0;
    strut.csgOp = 1;
    strut.smoothK = 0.05;
    strut.active = LamBool(1);
    foils[1] = strut;

    let _ = (H105_T0, H105_F0);
    foils
}

#[allow(clippy::too_many_arguments)]
fn run_fsi(
    rt: &Runtime,
    kernels: &fg::SeakeepingFsiGradKernels,
    pts: &[fg::Vec3_F64],
    bc_tag: &[i32],
    sponge_w: &[f64],
    alpha0: &[f64],
    vel0: &[fg::Vec3_F64],
    dims: [usize; 3],
    dx: f64,
    dt: f64,
    steps: i32,
    phys: fg::SkCutPhysCfg,
    brick: &TwoLevelBrickF64,
    cg: [f64; 3],
    eps_sdf: f64,
    wave: fg::Tuple2_3,
    foils: [fg::SdfFoil3D_lay_F64; 4],
) -> Result<f64, String> {
    let n = pts.len();
    let pts_b = rt.buffer_from_slice(pts).map_err(|e| e.to_string())?;
    let bc_b = rt.buffer_from_slice(bc_tag).map_err(|e| e.to_string())?;
    let sw_b = rt.buffer_from_slice(sponge_w).map_err(|e| e.to_string())?;
    let a0_b = rt.buffer_from_slice(alpha0).map_err(|e| e.to_string())?;
    let v0_b = rt.buffer_from_slice(vel0).map_err(|e| e.to_string())?;
    let p0_b = rt.alloc_zeroed::<f64>(n).map_err(|e| e.to_string())?;
    let sea_b = rt
        .alloc_zeroed::<fg::Tuple2_6>(1)
        .map_err(|e| e.to_string())?;
    let pool_v = brick.pool_nonempty();
    let pool_b = rt.buffer_from_slice(&pool_v).map_err(|e| e.to_string())?;
    let slots_b = rt
        .buffer_from_slice(&brick.slots)
        .map_err(|e| e.to_string())?;
    let coarse_b = rt
        .buffer_from_slice(&brick.coarse)
        .map_err(|e| e.to_string())?;
    let (bdims, bgeom) = brick.fg_dims_geom();
    let dims_t = fg::Tuple2 {
        _1: dims[0] as i32,
        _2: fg::Tuple2_2 {
            _1: dims[1] as i32,
            _2: dims[2] as i32,
        },
    };
    let pose = fg::SdfPose_lay_F64 {
        cg: fg::Vec3_F64 {
            x: cg[0],
            y: cg[1],
            z: cg[2],
        },
        pivot: fg::Vec3_F64::default(),
        quat: fg::Quat2x2_F64 {
            wx: fg::Complex_F64 { re: 1.0, im: 0.0 },
            yz: fg::Complex_F64 { re: 0.0, im: 0.0 },
        },
        demihullOffset: 0.0,
    };
    let fx = kernels
        .sk_evolve_two_level_fsi_f64(
            &pts_b, &bc_b, &sw_b, &a0_b, &v0_b, &p0_b, dims_t, dx, dt, steps, phys, wave, &sea_b,
            0, &pool_b, &slots_b, &coarse_b, bdims, bgeom, pose, foils, eps_sdf,
        )
        .map_err(|e| e.to_string())?;
    if !fx.is_finite() {
        return Err(format!("non-finite F_x={fx}"));
    }
    Ok(fx)
}

#[allow(clippy::too_many_arguments)]
fn run_alpha_diag_steps(
    rt: &Runtime,
    kernels: &fg::SeakeepingFsiGradKernels,
    pts: &[fg::Vec3_F64],
    bc_tag: &[i32],
    sponge_w: &[f64],
    alpha0: &[f64],
    vel0: &[fg::Vec3_F64],
    dims: [usize; 3],
    dx: f64,
    dt: f64,
    steps: usize,
    phys: fg::SkCutPhysCfg,
    wave: fg::Tuple2_3,
    empty_brick: &TwoLevelBrickF64,
) -> Result<Vec<f64>, String> {
    let n = pts.len();
    let pts_b = rt.buffer_from_slice(pts).map_err(|e| e.to_string())?;
    let bc_b = rt.buffer_from_slice(bc_tag).map_err(|e| e.to_string())?;
    let sw_b = rt.buffer_from_slice(sponge_w).map_err(|e| e.to_string())?;
    let a0_b = rt.buffer_from_slice(alpha0).map_err(|e| e.to_string())?;
    let mut st_a = rt.buffer_from_slice(alpha0).map_err(|e| e.to_string())?;
    let mut st_v = rt.buffer_from_slice(vel0).map_err(|e| e.to_string())?;
    let mut st_p = rt.alloc_zeroed::<f64>(n).map_err(|e| e.to_string())?;
    let sea_b = rt
        .alloc_zeroed::<fg::Tuple2_6>(1)
        .map_err(|e| e.to_string())?;
    let pool_v = empty_brick.pool_nonempty();
    let pool_b = rt.buffer_from_slice(&pool_v).map_err(|e| e.to_string())?;
    let slots_b = rt
        .buffer_from_slice(&empty_brick.slots)
        .map_err(|e| e.to_string())?;
    let coarse_b = rt
        .buffer_from_slice(&empty_brick.coarse)
        .map_err(|e| e.to_string())?;
    let (bdims, bgeom) = empty_brick.fg_dims_geom();
    let dims_t = fg::Tuple2 {
        _1: dims[0] as i32,
        _2: fg::Tuple2_2 {
            _1: dims[1] as i32,
            _2: dims[2] as i32,
        },
    };
    let mut st_rig = fg::Rigid6State_lay_F64 {
        cg: fg::Vec3_F64::default(),
        quat: fg::Quat2x2_F64 {
            wx: fg::Complex_F64 { re: 1.0, im: 0.0 },
            yz: fg::Complex_F64 { re: 0.0, im: 0.0 },
        },
        vel: fg::Vec3_F64::default(),
        omega: fg::Vec3_F64::default(),
        accEff: fg::Vec3_F64::default(),
        alphaBEff: fg::Vec3_F64::default(),
        limitHits: 0,
    };
    let rig_cfg = fg::Rigid6Cfg_lay_F64 {
        mass: 100.0,
        inertiaB: fg::Vec3_F64 {
            x: 10.0,
            y: 10.0,
            z: 10.0,
        },
        gravity: phys.gravZ,
        gammaRelax: 1.0,
        omegaMoor: 0.0,
        fTare: fg::Vec3_F64::default(),
        mTare: fg::Vec3_F64::default(),
        posLim: fg::Vec3_F64 {
            x: 10.0,
            y: 10.0,
            z: 10.0,
        },
        cgRef: fg::Vec3_F64::default(),
        dofMask: 0,
    };
    let foils = [fg::SdfFoil3D_lay_F64::default(); 4];
    let mut t_cur = 0.0_f64;
    for _ in 0..steps {
        let (a_next, v_next, p_next, tup) = kernels
            .sk_step_two_level_6dof_f64(
                &pts_b,
                &bc_b,
                &sw_b,
                &a0_b,
                &st_a,
                &st_v,
                &st_p,
                st_rig,
                t_cur,
                dims_t,
                dx,
                dt,
                phys,
                wave,
                &sea_b,
                0,
                rig_cfg,
                &pool_b,
                &slots_b,
                &coarse_b,
                bdims,
                bgeom,
                fg::Vec3_F64::default(),
                0.0,
                foils,
                0.2,
            )
            .map_err(|e| e.to_string())?;
        st_a = a_next;
        st_v = v_next;
        st_p = p_next;
        st_rig = tup._1;
        t_cur = tup._2._1;
    }
    Ok(st_a.to_vec())
}

fn ols_slope(xs: &[f64], ys: &[f64]) -> f64 {
    let n = xs.len() as f64;
    let mx = xs.iter().sum::<f64>() / n;
    let my = ys.iter().sum::<f64>() / n;
    let num: f64 = xs
        .iter()
        .zip(ys.iter())
        .map(|(&x, &y)| (x - mx) * (y - my))
        .sum();
    let den: f64 = xs.iter().map(|&x| (x - mx).powi(2)).sum();
    num / den
}

pub fn run(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    let rt = Runtime::new(opts.backend).map_err(|e| e.to_string())?;
    let kernels = fg::SeakeepingFsiGradKernels::new(&rt).map_err(|e| e.to_string())?;
    let vof_kernels = vof::Vof3dKernels::new(&rt).map_err(|e| e.to_string())?;
    let empty_brick = bake_empty_brick();
    let no_foils = [fg::SdfFoil3D_lay_F64::default(); 4];
    let mut checks = Vec::new();

    // ------------------------------------------------------------------
    // Test 1: Exact Open-Water Uniform Freestream Preservation (`chi = 0`)
    // ------------------------------------------------------------------
    let (nx1, ny1, nz1, dx1) = (12, 6, 6, 0.25);
    let n1 = nx1 * ny1 * nz1;
    let pts1 = make_grid_pts(nx1, ny1, nz1, dx1);
    let mut bc1 = vec![BC_FLUID; n1];
    for iy in 0..ny1 {
        for iz in 0..nz1 {
            bc1[(0 * ny1 + iy) * nz1 + iz] = BC_DIRICHLET_INLET;
            bc1[((nx1 - 1) * ny1 + iy) * nz1 + iz] = BC_OPEN_OUTLET;
        }
    }
    let sw1 = vec![0.0; n1];
    let mut fx_free = Vec::new();
    for &u_inf in &[0.5_f64, 1.5_f64] {
        let a0 = vec![1.0; n1];
        let v0 = vec![
            fg::Vec3_F64 {
                x: u_inf,
                y: 0.0,
                z: 0.0
            };
            n1
        ];
        let phys = fg::SkCutPhysCfg {
            rhoWater: RHO_W,
            rhoAir: RHO_A,
            nu: 1.0e-3,
            nuAlpha: 1.0e-4,
            gammaBrink: 500.0,
            uInf: u_inf,
            gravZ: 0.0,
            zRef: 0.0,
            cAlphaSmooth: 0.0,
            pcgMaxIt: 120,
        };
        let fx = run_fsi(
            &rt,
            &kernels,
            &pts1,
            &bc1,
            &sw1,
            &a0,
            &v0,
            [nx1, ny1, nz1],
            dx1,
            0.02,
            30,
            phys,
            &empty_brick,
            [0.0, 0.0, 0.0],
            0.2,
            default_wave(),
            no_foils,
        )?;
        fx_free.push(fx);
    }
    let max_free = fx_free
        .iter()
        .fold(0.0_f64, |acc, &v| crate::max_or_nan(acc, v.abs()));
    let ok1 = max_free.is_finite() && max_free < 1.0e-12;
    checks.push(if ok1 {
        CheckLine::pass(format!(
            "Test 1 Open-water freestream preservation: max |F_x|={max_free:.3e} N (< 1e-12)"
        ))
    } else {
        CheckLine::fail(format!(
            "Test 1 Open-water freestream preservation: max |F_x|={max_free:.3e} N (>= 1e-12)"
        ))
    });

    // ------------------------------------------------------------------
    // Test 2: Finite-Re Hydrodynamic Drag Scaling (`F_x ~ U^2`) on 3D Sphere
    // ------------------------------------------------------------------
    let (nx2, ny2, nz2, dx2) = (28, 16, 16, 0.15);
    let n2 = nx2 * ny2 * nz2;
    let pts2 = make_grid_pts(nx2, ny2, nz2, dx2);
    let mut bc2 = vec![BC_FLUID; n2];
    for iy in 0..ny2 {
        for iz in 0..nz2 {
            bc2[(0 * ny2 + iy) * nz2 + iz] = BC_DIRICHLET_INLET;
            bc2[((nx2 - 1) * ny2 + iy) * nz2 + iz] = BC_OPEN_OUTLET;
        }
    }
    let sw2 = vec![0.0; n2];
    let r_sph = 0.30;
    let xc_sph = 9.0 * dx2;
    let eps_sph = dx2;
    let sphere_brick = bake_sphere_brick(r_sph);
    let a_ref = PI * r_sph * r_sph;
    let dt2 = 0.02;
    let speeds = [0.50_f64, 1.00, 1.50, 2.00];
    let mut fxs_sph = Vec::with_capacity(speeds.len());
    let mut cds_sph = Vec::with_capacity(speeds.len());
    let chi_sph: Vec<f64> = pts2
        .iter()
        .map(|p| {
            let r = ((p.x - xc_sph).powi(2) + p.y * p.y + p.z * p.z).sqrt();
            let t = ((eps_sph - (r - r_sph)) / (2.0 * eps_sph)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        })
        .collect();
    for &u_inf in &speeds {
        let steps = (3.6 / (u_inf * dt2)).round() as i32;
        let a0 = vec![1.0; n2];
        let v0: Vec<fg::Vec3_F64> = chi_sph
            .iter()
            .map(|&c| fg::Vec3_F64 {
                x: u_inf * (1.0 - c),
                y: 0.0,
                z: 0.0,
            })
            .collect();
        let phys = fg::SkCutPhysCfg {
            rhoWater: RHO_W,
            rhoAir: RHO_A,
            nu: 1.0e-4,
            nuAlpha: 1.0e-4,
            gammaBrink: 500.0,
            uInf: u_inf,
            gravZ: 0.0,
            zRef: 0.0,
            cAlphaSmooth: 0.0,
            pcgMaxIt: 160,
        };
        let fx = run_fsi(
            &rt,
            &kernels,
            &pts2,
            &bc2,
            &sw2,
            &a0,
            &v0,
            [nx2, ny2, nz2],
            dx2,
            dt2,
            steps,
            phys,
            &sphere_brick,
            [xc_sph, 0.0, 0.0],
            eps_sph,
            default_wave(),
            no_foils,
        )?;
        let cd = fx / (0.5 * RHO_W * u_inf * u_inf * a_ref);
        fxs_sph.push(fx);
        cds_sph.push(cd);
    }
    let log_u: Vec<f64> = speeds.iter().map(|v| v.ln()).collect();
    let log_fx: Vec<f64> = fxs_sph.iter().map(|v| v.ln()).collect();
    let slope_p = ols_slope(&log_u, &log_fx);
    let cd_min = cds_sph.iter().copied().fold(f64::INFINITY, f64::min);
    let cd_max = cds_sph.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let cd_mean = cds_sph.iter().sum::<f64>() / (cds_sph.len() as f64);
    let cd_spread_pct = (cd_max - cd_min) / cd_mean * 100.0;
    let ok2 = slope_p.is_finite()
        && (1.80..=2.10).contains(&slope_p)
        && cd_spread_pct.is_finite()
        && cd_spread_pct < 15.0;
    checks.push(if ok2 {
        CheckLine::pass(format!(
            "Test 2 Finite-Re sphere drag scaling: p={slope_p:.4} ([1.80, 2.10]), CD spread={cd_spread_pct:.1}% (< 15%)"
        ))
    } else {
        CheckLine::fail(format!(
            "Test 2 Finite-Re sphere drag scaling: p={slope_p:.4}, CD spread={cd_spread_pct:.1}%"
        ))
    });

    // ------------------------------------------------------------------
    // Test 3: Two-Phase 1000:1 Free-Surface Wigley Hull Towing & zRef Shift
    // ------------------------------------------------------------------
    let (nx3, ny3, nz3, dx3) = (24, 12, 12, 0.25);
    let n3 = nx3 * ny3 * nz3;
    let pts3 = make_grid_pts(nx3, ny3, nz3, dx3);
    let mut bc3 = vec![BC_FLUID; n3];
    for ix in 0..nx3 {
        for iy in 0..ny3 {
            for iz in 0..nz3 {
                let idx = (ix * ny3 + iy) * nz3 + iz;
                if ix == 0 {
                    bc3[idx] = BC_DIRICHLET_INLET;
                } else if ix == nx3 - 1 {
                    bc3[idx] = BC_OPEN_OUTLET;
                }
                if iz == nz3 - 1 {
                    bc3[idx] = BC_ATMOSPHERE;
                }
            }
        }
    }
    let sw3_zero = vec![0.0; n3];
    let (l_w, b_w, t_w) = (2.0, 0.40, 0.40);
    let xc_w = 2.25;
    let eps_w = dx3;
    let wigley_brick = bake_wigley_brick(l_w, b_w, t_w);

    #[allow(clippy::too_many_arguments)]
    let run_wigley = |u_inf: f64,
                      heave_z: f64,
                      steps: i32,
                      nu_alpha: f64,
                      z_shift: f64,
                      sponge_w: &[f64],
                      wave: fg::Tuple2_3,
                      foils: [fg::SdfFoil3D_lay_F64; 4],
                      c_alpha_smooth: f64|
     -> Result<f64, String> {
        let mut pts_s = pts3.clone();
        for p in &mut pts_s {
            p.z += z_shift;
        }
        let mut a0 = vec![0.0; n3];
        let mut v0 = vec![fg::Vec3_F64::default(); n3];
        for i in 0..n3 {
            let iz = i % nz3;
            a0[i] = if iz == nz3 - 1 {
                0.0
            } else if pts_s[i].z <= z_shift {
                1.0
            } else {
                0.0
            };
            if bc3[i] != BC_ATMOSPHERE {
                v0[i].x = u_inf;
            }
        }
        let phys = fg::SkCutPhysCfg {
            rhoWater: RHO_W,
            rhoAir: RHO_A,
            nu: 1.0e-3,
            nuAlpha: nu_alpha,
            gammaBrink: 400.0,
            uInf: u_inf,
            gravZ: GRAV_Z,
            zRef: z_shift,
            cAlphaSmooth: c_alpha_smooth,
            pcgMaxIt: 160,
        };
        run_fsi(
            &rt,
            &kernels,
            &pts_s,
            &bc3,
            sponge_w,
            &a0,
            &v0,
            [nx3, ny3, nz3],
            dx3,
            0.02,
            steps,
            phys,
            &wigley_brick,
            [xc_w, 0.0, heave_z + z_shift],
            eps_w,
            wave,
            foils,
        )
    };

    let fx_rest = run_wigley(0.0, 0.0, 20, 0.0, 0.0, &sw3_zero, default_wave(), no_foils, 0.0)?;
    let fx_u1 = run_wigley(1.0, 0.0, 90, 1e-3, 0.0, &sw3_zero, default_wave(), no_foils, 0.0)?;
    let fx_u15 = run_wigley(1.5, 0.0, 60, 1e-3, 0.0, &sw3_zero, default_wave(), no_foils, 0.0)?;
    let fx_heave = run_wigley(1.0, 0.12, 90, 1e-3, 0.0, &sw3_zero, default_wave(), no_foils, 0.0)?;
    let fx_rest_shift = run_wigley(0.0, 0.0, 20, 0.0, 0.75, &sw3_zero, default_wave(), no_foils, 0.0)?;
    let fx_u1_shift = run_wigley(1.0, 0.0, 90, 1e-3, 0.75, &sw3_zero, default_wave(), no_foils, 0.0)?;
    let ratio_u = fx_u15 / fx_u1;
    let d_rest_shift = (fx_rest_shift - fx_rest).abs();
    let d_u1_shift = (fx_u1_shift - fx_u1).abs();
    let ok3 = fx_rest.abs() < 1.0e-2
        && d_rest_shift < 1.0e-9
        && d_u1_shift < 1.0e-9
        && fx_u1 > 0.0
        && fx_u15 > fx_u1 * 1.8
        && fx_heave < fx_u1;
    checks.push(if ok3 {
        CheckLine::pass(format!(
            "Test 3 Two-phase 1000:1 Wigley: rest={fx_rest:.2e} N, shift<=({d_rest_shift:.1e},{d_u1_shift:.1e}), U1.5/U1={ratio_u:.2}x, heave={fx_heave:.2}<{fx_u1:.2} N"
        ))
    } else {
        CheckLine::fail(format!(
            "Test 3 Two-phase 1000:1 Wigley: rest={fx_rest:.2e}, shift=({d_rest_shift:.2e},{d_u1_shift:.2e}), U1={fx_u1:.2}, U1.5={fx_u15:.2}, heave={fx_heave:.2}"
        ))
    });

    // ------------------------------------------------------------------
    // Test 4: Decoupled (bcTag, spongeW) Incident Stokes Wave-Maker + Beach
    // ------------------------------------------------------------------
    let mut sw_wave = vec![0.0; n3];
    for ix in 1..5 {
        let w = ((5.0 - (ix as f64)) / 4.0).powi(2);
        for iy in 0..ny3 {
            for iz in 0..nz3 {
                sw_wave[(ix * ny3 + iy) * nz3 + iz] = w;
            }
        }
    }
    for ix in (nx3 - 4)..(nx3 - 1) {
        let w = -((((ix as f64) - ((nx3 as f64) - 5.0)) / 3.0).powi(2));
        for iy in 0..ny3 {
            for iz in 0..nz3 {
                sw_wave[(ix * ny3 + iy) * nz3 + iz] = w;
            }
        }
    }
    let w_kx = 2.0 * PI / 3.0;
    let w_om0 = (GRAV_Z * w_kx * (w_kx * 1.5).tanh()).sqrt();
    let wave_head = make_wave(0.08, w_kx, 0.0, w_om0, w_om0 + w_kx * 1.0, 0.0, 1.5);
    let wave_zero = make_wave(0.0, w_kx, 0.0, w_om0, w_om0 + w_kx * 1.0, 0.0, 1.5);
    let wave_pi = make_wave(0.08, w_kx, 0.0, w_om0, w_om0 + w_kx * 1.0, PI, 1.5);

    let fx_calm_sp = run_wigley(1.0, 0.0, 60, 1e-3, 0.0, &sw_wave, wave_zero, no_foils, 0.0)?;
    let fx_wave_p0 = run_wigley(1.0, 0.0, 60, 1e-3, 0.0, &sw_wave, wave_head, no_foils, 0.0)?;
    let fx_wave_pi = run_wigley(1.0, 0.0, 60, 1e-3, 0.0, &sw_wave, wave_pi, no_foils, 0.0)?;
    let ok4 = (fx_wave_p0 - fx_calm_sp).abs() > 1.0 && (fx_wave_p0 - fx_wave_pi).abs() > 1.0;
    checks.push(if ok4 {
        CheckLine::pass(format!(
            "Test 4 Wave-maker + beach sponge: calm={fx_calm_sp:.2}, phi=0={fx_wave_p0:.2}, phi=pi={fx_wave_pi:.2} N"
        ))
    } else {
        CheckLine::fail(format!(
            "Test 4 Wave-maker + beach sponge: calm={fx_calm_sp:.2}, phi=0={fx_wave_p0:.2}, phi=pi={fx_wave_pi:.2} N"
        ))
    });

    // ------------------------------------------------------------------
    // Test 5: Hybrid Two-Level Wigley Hull + Analytic 3D H105 T-Foil & Strut
    // ------------------------------------------------------------------
    let fx_bare_60 = run_wigley(1.0, 0.0, 60, 1e-3, 0.0, &sw3_zero, default_wave(), no_foils, 0.0)?;
    let fx_foils_base = run_wigley(
        1.0,
        0.0,
        60,
        1e-3,
        0.0,
        &sw3_zero,
        default_wave(),
        make_h105_tfoil(0.14, 2.0),
        0.0,
    )?;
    let fx_foils_thick = run_wigley(
        1.0,
        0.0,
        60,
        1e-3,
        0.0,
        &sw3_zero,
        default_wave(),
        make_h105_tfoil(0.24, 6.0),
        0.0,
    )?;
    let ok5 = fx_foils_base > fx_bare_60 + 2.0 && fx_foils_thick > fx_foils_base + 0.5;
    checks.push(if ok5 {
        CheckLine::pass(format!(
            "Test 5 Hybrid Wigley + H105 T-foil/strut: bare={fx_bare_60:.2}, base={fx_foils_base:.2} ({:+.2}), thick={fx_foils_thick:.2} ({:+.2} N)",
            fx_foils_base - fx_bare_60,
            fx_foils_thick - fx_foils_base,
        ))
    } else {
        CheckLine::fail(format!(
            "Test 5 Hybrid Wigley + H105 T-foil/strut: bare={fx_bare_60:.2}, base={fx_foils_base:.2}, thick={fx_foils_thick:.2}"
        ))
    });

    // ------------------------------------------------------------------
    // Test 6A: `vof3_evolve_two_level_f64` Closed-Box Solenoidal Vortex Conservation
    // ------------------------------------------------------------------
    let (vnx, vny, vnz, vdx) = (18, 10, 18, 0.15);
    let vn = vnx * vny * vnz;
    let mut vpts = Vec::with_capacity(vn);
    let mut vbc = vec![BC_FLUID; vn];
    let x_lo = 1.0 * vdx;
    let x_hi = ((vnx - 1) as f64) * vdx;
    let z_lo = 1.0 * vdx;
    let z_hi = ((vnz - 1) as f64) * vdx;
    let lx_in = x_hi - x_lo;
    let lz_in = z_hi - z_lo;
    let mut vvel = vec![vof::Vec3_F64::default(); vn];
    let mut valpha0 = vec![0.0; vn];
    let mut v0_vof = 0.0_f64;
    for ix in 0..vnx {
        let x = ((ix as f64) + 0.5) * vdx;
        for iy in 0..vny {
            let y = ((iy as f64) + 0.5 - 0.5 * (vny as f64)) * vdx;
            for iz in 0..vnz {
                let z = ((iz as f64) + 0.5) * vdx;
                let idx = (ix * vny + iy) * vnz + iz;
                vpts.push(vof::Vec3_F64 { x, y, z });
                if ix == 0 || ix == vnx - 1 || iy == 0 || iy == vny - 1 || iz == 0 || iz == vnz - 1
                {
                    vbc[idx] = BC_WALL;
                } else {
                    let sx = PI * (x - x_lo) / lx_in;
                    let sz = PI * (z - z_lo) / lz_in;
                    vvel[idx] = vof::Vec3_F64 {
                        x: 0.45 * sx.sin() * sz.cos(),
                        y: 0.0,
                        z: -0.45 * sx.cos() * sz.sin(),
                    };
                    let r_drop = ((x - 0.42 * (x_lo + x_hi)).powi(2)
                        + (z - 0.50 * (z_lo + z_hi)).powi(2))
                    .sqrt();
                    let a = 1.0 / (1.0 + ((r_drop - 0.48) / (0.35 * vdx)).exp());
                    valpha0[idx] = a;
                    v0_vof += a * vdx.powi(3);
                }
            }
        }
    }
    let vpts_b = rt.buffer_from_slice(&vpts).map_err(|e| e.to_string())?;
    let vbc_b = rt.buffer_from_slice(&vbc).map_err(|e| e.to_string())?;
    let va0_b = rt.buffer_from_slice(&valpha0).map_err(|e| e.to_string())?;
    let vvel_b = rt.buffer_from_slice(&vvel).map_err(|e| e.to_string())?;
    let vpool_v = empty_brick.pool_nonempty();
    let vpool_b = rt.buffer_from_slice(&vpool_v).map_err(|e| e.to_string())?;
    let vslots_b = rt
        .buffer_from_slice(&empty_brick.slots)
        .map_err(|e| e.to_string())?;
    let vcoarse_b = rt
        .buffer_from_slice(&empty_brick.coarse)
        .map_err(|e| e.to_string())?;
    let (vbdims, vbgeom) = empty_brick.vof_dims_geom();
    let vdims_t = vof::Tuple2_3 {
        _1: vnx as i32,
        _2: vof::Tuple2_4 {
            _1: vny as i32,
            _2: vnz as i32,
        },
    };
    let vpose = vof::SdfPose_lay_F64 {
        cg: vof::Vec3_F64::default(),
        pivot: vof::Vec3_F64::default(),
        quat: vof::Quat2x2_F64 {
            wx: vof::Complex_F64 { re: 1.0, im: 0.0 },
            yz: vof::Complex_F64 { re: 0.0, im: 0.0 },
        },
        demihullOffset: 0.0,
    };
    let mut dv_vof = [0.0_f64; 2];
    for (ci, &c_a) in [0.0_f64, 1.0].iter().enumerate() {
        let v_fin = vof_kernels
            .vof3_evolve_two_level_f64(
                &vpts_b, &vbc_b, &va0_b, &vvel_b, vdims_t, vdx, 0.015, 0.0, c_a, 40, &vpool_b,
                &vslots_b, &vcoarse_b, vbdims, vbgeom, vpose, 0.2,
            )
            .map_err(|e| e.to_string())?;
        dv_vof[ci] = (v_fin - v0_vof).abs() / v0_vof;
    }
    let ok6a = dv_vof.iter().all(|&d| d.is_finite() && d < 1.0e-3);
    checks.push(if ok6a {
        CheckLine::pass(format!(
            "Test 6A vof3_evolve solenoidal vortex volume conservation: |dV/V0|=({:.2e}, {:.2e}) (< 1e-3)",
            dv_vof[0], dv_vof[1],
        ))
    } else {
        CheckLine::fail(format!(
            "Test 6A vof3_evolve solenoidal vortex volume conservation: |dV/V0|=({:.2e}, {:.2e})",
            dv_vof[0], dv_vof[1],
        ))
    });

    // ------------------------------------------------------------------
    // Test 6B-1: Closed-Tank 1000:1 Sloshing Sharpness & Volume Conservation
    // ------------------------------------------------------------------
    let (snx, sny, snz, sdx) = (20, 6, 14, 0.20);
    let sn = snx * sny * snz;
    let spts = make_grid_pts(snx, sny, snz, sdx);
    let mut sbc = vec![BC_FLUID; sn];
    for ix in 0..snx {
        for iy in 0..sny {
            for iz in 0..snz {
                let idx = (ix * sny + iy) * snz + iz;
                if iz == snz - 1 {
                    sbc[idx] = BC_ATMOSPHERE;
                } else if ix == 0 || ix == snx - 1 || iy == 0 || iy == sny - 1 || iz == 0 {
                    sbc[idx] = BC_WALL;
                }
            }
        }
    }
    let ssp = vec![0.0; sn];
    let lx_slosh = ((snx - 2) as f64) * sdx;
    let mut sa0 = vec![0.0; sn];
    let mut v0_slosh = 0.0_f64;
    for i in 0..sn {
        if sbc[i] == BC_FLUID {
            let eta = 0.22 * (PI * (spts[i].x - sdx) / lx_slosh).cos();
            let a = 1.0 / (1.0 + (2.0 * (spts[i].z - eta) / (0.65 * sdx)).exp());
            sa0[i] = a;
            v0_slosh += a * sdx.powi(3);
        }
    }
    let sv0 = vec![fg::Vec3_F64::default(); sn];
    let mut slosh_w = [0.0_f64; 2];
    let mut slosh_sm = [0usize; 2];
    let mut slosh_dv = [0.0_f64; 2];
    let mut slosh_bounds_ok = true;
    for (ci, &c_a) in [0.0_f64, 1.0].iter().enumerate() {
        let sphys = fg::SkCutPhysCfg {
            rhoWater: RHO_W,
            rhoAir: RHO_A,
            nu: 1.0e-3,
            nuAlpha: 1.0e-4,
            gammaBrink: 400.0,
            uInf: 0.0,
            gravZ: GRAV_Z,
            zRef: 0.0,
            cAlphaSmooth: c_a,
            pcgMaxIt: 160,
        };
        let a_fin = run_alpha_diag_steps(
            &rt,
            &kernels,
            &spts,
            &sbc,
            &ssp,
            &sa0,
            &sv0,
            [snx, sny, snz],
            sdx,
            0.02,
            60,
            sphys,
            default_wave(),
            &empty_brick,
        )?;
        let mut v_fin = 0.0_f64;
        let mut w_a = 0.0_f64;
        let mut smeared = 0usize;
        let mut amin = f64::INFINITY;
        let mut amax = f64::NEG_INFINITY;
        for i in 0..sn {
            if sbc[i] == BC_FLUID {
                let a = a_fin[i];
                amin = amin.min(a);
                amax = amax.max(a);
                v_fin += a * sdx.powi(3);
                w_a += 4.0 * a * (1.0 - a) * sdx.powi(3);
                if a > 0.05 && a < 0.95 {
                    smeared += 1;
                }
            }
        }
        slosh_w[ci] = w_a;
        slosh_sm[ci] = smeared;
        slosh_dv[ci] = (v_fin - v0_slosh).abs() / v0_slosh;
        if !(amin >= -1.0e-6 && amax <= 1.0 + 1.0e-6) {
            slosh_bounds_ok = false;
        }
    }
    let ok6b1 = slosh_bounds_ok
        && slosh_dv.iter().all(|&d| d.is_finite() && d < 1.0e-3)
        && slosh_w[1] < 0.90 * slosh_w[0]
        && slosh_sm[1] < slosh_sm[0];
    checks.push(if ok6b1 {
        CheckLine::pass(format!(
            "Test 6B-1 1000:1 Sloshing compression: W_alpha {:.4}->{:.4}, smeared {}->{}, |dV/V0|=({:.2e},{:.2e})",
            slosh_w[0], slosh_w[1], slosh_sm[0], slosh_sm[1], slosh_dv[0], slosh_dv[1],
        ))
    } else {
        CheckLine::fail(format!(
            "Test 6B-1 1000:1 Sloshing compression: W_alpha {:.4}->{:.4}, smeared {}->{}, |dV/V0|=({:.2e},{:.2e}), bounds_ok={slosh_bounds_ok}",
            slosh_w[0], slosh_w[1], slosh_sm[0], slosh_sm[1], slosh_dv[0], slosh_dv[1],
        ))
    });

    // ------------------------------------------------------------------
    // Test 6B-2: Open 1000:1 Wigley Wave+Towing Compression & Sharpness
    // ------------------------------------------------------------------
    let fx_rest_c1 = run_wigley(0.0, 0.0, 20, 0.0, 0.0, &sw3_zero, default_wave(), no_foils, 1.0)?;
    let fx_wave_c0 = run_wigley(1.0, 0.0, 60, 1e-3, 0.0, &sw_wave, wave_head, no_foils, 0.0)?;
    let fx_wave_c1 = run_wigley(1.0, 0.0, 60, 1e-3, 0.0, &sw_wave, wave_head, no_foils, 1.0)?;

    let mut ta0 = vec![0.0; n3];
    let mut tv0 = vec![fg::Vec3_F64::default(); n3];
    for i in 0..n3 {
        let iz = i % nz3;
        ta0[i] = if iz == nz3 - 1 {
            0.0
        } else if pts3[i].z <= 0.0 {
            1.0
        } else {
            0.0
        };
        if bc3[i] != BC_ATMOSPHERE {
            tv0[i].x = 1.0;
        }
    }
    let mut wave_w = [0.0_f64; 2];
    let mut wave_sm = [0usize; 2];
    let mut wave_bounds_ok = true;
    for (ci, &c_a) in [0.0_f64, 1.0].iter().enumerate() {
        let tphys = fg::SkCutPhysCfg {
            rhoWater: RHO_W,
            rhoAir: RHO_A,
            nu: 1.0e-3,
            nuAlpha: 1.0e-3,
            gammaBrink: 400.0,
            uInf: 1.0,
            gravZ: GRAV_Z,
            zRef: 0.0,
            cAlphaSmooth: c_a,
            pcgMaxIt: 160,
        };
        let a_fin = run_alpha_diag_steps(
            &rt,
            &kernels,
            &pts3,
            &bc3,
            &sw_wave,
            &ta0,
            &tv0,
            [nx3, ny3, nz3],
            dx3,
            0.02,
            60,
            tphys,
            wave_head,
            &empty_brick,
        )?;
        let mut w_a = 0.0_f64;
        let mut smeared = 0usize;
        let mut amin = f64::INFINITY;
        let mut amax = f64::NEG_INFINITY;
        for i in 0..n3 {
            if matches!(bc3[i], BC_FLUID | BC_OPEN_OUTLET | BC_DIRICHLET_INLET) {
                let a = a_fin[i];
                amin = amin.min(a);
                amax = amax.max(a);
                w_a += 4.0 * a * (1.0 - a) * dx3.powi(3);
                if a > 0.05 && a < 0.95 {
                    smeared += 1;
                }
            }
        }
        wave_w[ci] = w_a;
        wave_sm[ci] = smeared;
        if !(amin >= -1.0e-6 && amax <= 1.0 + 1.0e-6) {
            wave_bounds_ok = false;
        }
    }
    let ok6b2 = fx_rest_c1.abs() < 1.0e-2
        && fx_wave_c1 > 0.0
        && fx_wave_c1.is_finite()
        && wave_bounds_ok
        && wave_w[1] < 0.95 * wave_w[0]
        && wave_sm[1] <= wave_sm[0];
    checks.push(if ok6b2 {
        CheckLine::pass(format!(
            "Test 6B-2 1000:1 Wave+towing compression: rest={fx_rest_c1:.2e}, Fx=({fx_wave_c0:.2}->{fx_wave_c1:.2}), W_alpha {:.4}->{:.4}, smeared {}->{}",
            wave_w[0], wave_w[1], wave_sm[0], wave_sm[1],
        ))
    } else {
        CheckLine::fail(format!(
            "Test 6B-2 1000:1 Wave+towing compression: rest={fx_rest_c1:.2e}, Fx=({fx_wave_c0:.2},{fx_wave_c1:.2}), W_alpha {:.4}->{:.4}, smeared {}->{}, bounds_ok={wave_bounds_ok}",
            wave_w[0], wave_w[1], wave_sm[0], wave_sm[1],
        ))
    });

    let result = json!({
        "suite": "seakeeping_fsi",
        "backend": rt.backend().to_string(),
        "test1_freestream": { "fx_n": fx_free, "max_abs_fx_n": max_free },
        "test2_sphere_scaling": {
            "speeds": speeds,
            "fx_n": fxs_sph,
            "cd": cds_sph,
            "power_law_p": slope_p,
            "cd_spread_pct": cd_spread_pct,
        },
        "test3_wigley": {
            "fx_rest": fx_rest,
            "fx_rest_shift": fx_rest_shift,
            "fx_u1": fx_u1,
            "fx_u1_shift": fx_u1_shift,
            "fx_u15": fx_u15,
            "fx_heave": fx_heave,
            "ratio_u15_u1": ratio_u,
        },
        "test4_wave_sponge": {
            "fx_calm": fx_calm_sp,
            "fx_wave_p0": fx_wave_p0,
            "fx_wave_pi": fx_wave_pi,
        },
        "test5_hybrid_tfoil": {
            "fx_bare": fx_bare_60,
            "fx_base": fx_foils_base,
            "fx_thick": fx_foils_thick,
        },
        "test6_vof_compression": {
            "vof3_dv_rel": dv_vof,
            "slosh_w_alpha": slosh_w,
            "slosh_smeared": slosh_sm,
            "slosh_dv_rel": slosh_dv,
            "fx_rest_c1": fx_rest_c1,
            "fx_wave_c0": fx_wave_c0,
            "fx_wave_c1": fx_wave_c1,
            "wave_w_alpha": wave_w,
            "wave_smeared": wave_sm,
        }
    });

    Ok((rt.backend().to_string(), checks, result))
}
