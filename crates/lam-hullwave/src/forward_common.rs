//! Shared GPU grid, surface, GMG-PCG, WLS, quaternion, and generated-struct conversion helpers
//! for the forward Metal/CPU HullWave solvers (`steady_forward` and `coupled_forward`).

use std::collections::HashMap;

use lam_artifacts::{MeshArtifact, SdfBrickArtifact, SdfBrickMeta};
use lam_rt::{Buffer, FaultBits, LamError, Runtime};

use crate::grid::{TankGridSpec, build_hstencil};
use crate::hullwave_coupled_gen as cpl;
use crate::hullwave_gen as hw;
use crate::hullwave_rk4_gen as rk4;
use crate::hullwave_surface_gen as surf;
use crate::hullwave_vlm_gen as vlm;
use crate::steady_forward::{
    make_catamaran_surf_tris, pack_surf_tris_from_mesh_with_thresh,
};

// ============================================================================
// Scoped macOS Objective-C Autorelease Pool Guard
// ============================================================================

/// Scoped Objective-C autorelease pool guard on macOS (`objc_autoreleasePoolPush`/`Pop`).
/// Ensures autoreleased `MTLBuffer` references created by `-[MTLBuffer contents]`
/// (`NS_RETURNS_INNER_POINTER` in `lam_rt_metal_buf_host_ptr`) are drained every solver
/// step instead of accumulating on the Rust thread until process exit.
pub(crate) struct AutoreleasePool {
    #[cfg(target_os = "macos")]
    token: *mut std::ffi::c_void,
}

impl AutoreleasePool {
    #[inline]
    pub(crate) fn new() -> Self {
        #[cfg(target_os = "macos")]
        {
            #[link(name = "objc")]
            unsafe extern "C" {
                fn objc_autoreleasePoolPush() -> *mut std::ffi::c_void;
            }
            Self {
                token: unsafe { objc_autoreleasePoolPush() },
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            Self {}
        }
    }
}

impl Drop for AutoreleasePool {
    #[inline]
    fn drop(&mut self) {
        #[cfg(target_os = "macos")]
        {
            #[link(name = "objc")]
            unsafe extern "C" {
                fn objc_autoreleasePoolPop(pool: *mut std::ffi::c_void);
            }
            unsafe { objc_autoreleasePoolPop(self.token) };
        }
    }
}

// ============================================================================
// Shared Config Defaults
// ============================================================================

pub(crate) fn default_gmg_rtol() -> f64 {
    1.0e-5
}
pub(crate) fn default_gmg_max_it() -> i32 {
    32
}
pub(crate) fn default_true() -> bool {
    true
}
pub(crate) fn default_radius_factor() -> f64 {
    2.5
}

// ============================================================================
// Quaternion & Small Linear Algebra Helpers
// ============================================================================

pub(crate) fn quat_normalize(q: &mut [f64; 4]) {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if n > 1.0e-15 {
        for v in q.iter_mut() {
            *v /= n;
        }
    } else {
        *q = [1.0, 0.0, 0.0, 0.0];
    }
}

pub(crate) fn quat_to_rot(q: [f64; 4]) -> [f64; 9] {
    let (w, x, y, z) = (q[0], q[1], q[2], q[3]);
    [
        1.0 - 2.0 * (y * y + z * z),
        2.0 * (x * y - w * z),
        2.0 * (x * z + w * y),
        2.0 * (x * y + w * z),
        1.0 - 2.0 * (x * x + z * z),
        2.0 * (y * z - w * x),
        2.0 * (x * z - w * y),
        2.0 * (y * z + w * x),
        1.0 - 2.0 * (x * x + y * y),
    ]
}

pub(crate) fn quat_deriv(q: [f64; 4], om: [f64; 3]) -> [f64; 4] {
    let (w, x, y, z) = (q[0], q[1], q[2], q[3]);
    let (ox, oy, oz) = (om[0], om[1], om[2]);
    [
        0.5 * (-ox * x - oy * y - oz * z),
        0.5 * (ox * w + oy * z - oz * y),
        0.5 * (-ox * z + oy * w + oz * x),
        0.5 * (ox * y - oy * x + oz * w),
    ]
}

pub(crate) fn euler_zyx_to_quat(rpy: [f64; 3]) -> [f64; 4] {
    let (sr, cr) = (0.5 * rpy[0]).sin_cos();
    let (sp, cp) = (0.5 * rpy[1]).sin_cos();
    let (sy, cy) = (0.5 * rpy[2]).sin_cos();
    [
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ]
}

pub(crate) fn unyaw_quat(q_in: [f64; 4], yaw180: bool) -> [f64; 4] {
    if yaw180 {
        // Right-multiply by q_yaw180^{-1} = (0, 0, 0, -1) -> (z, -y, x, -w)
        [q_in[3], -q_in[2], q_in[1], -q_in[0]]
    } else {
        q_in
    }
}

pub(crate) fn quat_yaw_unyawed(q_in: [f64; 4], yaw180: bool) -> f64 {
    let q = unyaw_quat(q_in, yaw180);
    let (qw, qx, qy, qz) = (q[0], q[1], q[2], q[3]);
    let siny_cosp = 2.0 * (qw * qz + qx * qy);
    let cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz);
    siny_cosp.atan2(cosy_cosp)
}

pub(crate) fn quat_to_euler_zyx_deg_unyawed(q_in: [f64; 4], yaw180: bool) -> [f64; 3] {
    let q = unyaw_quat(q_in, yaw180);
    let (qw, qx, qy, qz) = (q[0], q[1], q[2], q[3]);
    let sinr_cosp = 2.0 * (qw * qx + qy * qz);
    let cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy);
    let sinp = (2.0 * (qw * qy - qz * qx)).clamp(-1.0, 1.0);
    let siny_cosp = 2.0 * (qw * qz + qx * qy);
    let cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz);
    [
        sinr_cosp.atan2(cosr_cosp).to_degrees(),
        sinp.asin().to_degrees(),
        siny_cosp.atan2(cosy_cosp).to_degrees(),
    ]
}

pub(crate) fn solve_small_linear(n: usize, a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut m = vec![vec![0.0f64; n + 1]; n];
    for i in 0..n {
        for j in 0..n {
            m[i][j] = a[i * n + j];
        }
        m[i][n] = b[i];
    }
    for k in 0..n {
        let mut piv = k;
        let mut mx = m[k][k].abs();
        for i in (k + 1)..n {
            if m[i][k].abs() > mx {
                mx = m[i][k].abs();
                piv = i;
            }
        }
        if piv != k {
            m.swap(k, piv);
        }
        let d = if m[k][k].abs() < 1.0e-18 {
            1.0e-18
        } else {
            m[k][k]
        };
        for i in (k + 1)..n {
            let f = m[i][k] / d;
            for j in k..=n {
                m[i][j] -= f * m[k][j];
            }
        }
    }
    let mut x = vec![0.0f64; n];
    for i in (0..n).rev() {
        let mut s = m[i][n];
        for j in (i + 1)..n {
            s -= m[i][j] * x[j];
        }
        let d = if m[i][i].abs() > 1.0e-18 {
            m[i][i]
        } else {
            1.0e-18
        };
        x[i] = s / d;
    }
    x
}

// ============================================================================
// Generated Struct Converters (Dimensions, Vec3, Quat, Pose, CutCell)
// ============================================================================

pub(crate) fn mg_level_dims(nx: usize, ny: usize, nz: usize) -> [[usize; 3]; 5] {
    let mut d = [[nx, ny, nz]; 5];
    for k in 1..5 {
        let [px, py, pz] = d[k - 1];
        d[k] = [px.div_ceil(2), py.div_ceil(2), pz.div_ceil(2)];
    }
    d
}

macro_rules! define_dims_tup {
    ($fn_name:ident, $m:ident, $outer:ident, $inner:ident) => {
        pub(crate) fn $fn_name(nx: usize, ny: usize, nz: usize) -> $m::$outer {
            $m::$outer {
                _1: nx as i32,
                _2: $m::$inner {
                    _1: ny as i32,
                    _2: nz as i32,
                },
            }
        }
    };
}

define_dims_tup!(hw_dims_tup, hw, Tuple2, Tuple2_2);
define_dims_tup!(rk4_dims_tup, rk4, Tuple2_2, Tuple2);
define_dims_tup!(cpl_dims_tup, cpl, Tuple2, Tuple2_2);
define_dims_tup!(surf_dims_tup, surf, Tuple2_2, Tuple2);
define_dims_tup!(vlm_dims_tup, vlm, Tuple2, Tuple2_2);

macro_rules! define_v3_conv {
    ($fn_name:ident, $m:ident) => {
        pub(crate) fn $fn_name(v: [f64; 3]) -> $m::Vec3 {
            $m::Vec3 {
                x: v[0] as f32,
                y: v[1] as f32,
                z: v[2] as f32,
            }
        }
    };
}

define_v3_conv!(hw_v3, hw);
define_v3_conv!(rk4_v3, rk4);
define_v3_conv!(cpl_v3, cpl);
define_v3_conv!(surf_v3, surf);
define_v3_conv!(vlm_v3, vlm);

macro_rules! define_quat_conv {
    ($fn_name:ident, $m:ident) => {
        pub(crate) fn $fn_name(q: [f64; 4]) -> $m::Quat2x2 {
            $m::Quat2x2 {
                wx: $m::Complex {
                    re: q[0] as f32,
                    im: q[1] as f32,
                },
                yz: $m::Complex {
                    re: q[2] as f32,
                    im: q[3] as f32,
                },
            }
        }
    };
}

define_quat_conv!(hw_quat, hw);
define_quat_conv!(rk4_quat, rk4);
define_quat_conv!(surf_quat, surf);
define_quat_conv!(vlm_quat, vlm);

pub(crate) fn hw_sdf_pose(
    cg: [f64; 3],
    pivot: [f64; 3],
    q: [f64; 4],
    demihull_offset: f64,
) -> hw::SdfPose_lay_F32 {
    hw::SdfPose_lay_F32 {
        cg: hw_v3(cg),
        pivot: hw_v3(pivot),
        quat: hw_quat(q),
        demihullOffset: demihull_offset as f32,
    }
}

pub(crate) fn rk4_sdf_pose(
    cg: [f64; 3],
    pivot: [f64; 3],
    q: [f64; 4],
    demihull_offset: f64,
) -> rk4::SdfPose_lay_F32 {
    rk4::SdfPose_lay_F32 {
        cg: rk4_v3(cg),
        pivot: rk4_v3(pivot),
        quat: rk4_quat(q),
        demihullOffset: demihull_offset as f32,
    }
}

pub(crate) fn unpack_cutcell_for_solve(
    cd: &[hw::HwCutCellData_lay_F32],
) -> (Vec<hw::HwCutCellOp_lay_F32>, Vec<hw::HwMgCell_lay_F32>) {
    let mut op = Vec::with_capacity(cd.len());
    let mut mg0 = Vec::with_capacity(cd.len());
    for c in cd {
        op.push(hw::HwCutCellOp_lay_F32 {
            cx: c.cx,
            cy: c.cy,
            cz: c.cz,
            cXs: c.cXs,
            cYs: c.cYs,
            dex: c.dex,
            act: c.act,
        });
        let d = c.cx.re + c.cx.im + c.cy.re + c.cy.im + c.cz.re + c.cz.im + c.dex;
        let inv_d = if c.act > 0.5 && d > 1.0e-14 {
            1.0 / d
        } else {
            0.0
        };
        mg0.push(hw::HwMgCell_lay_F32 {
            cx: c.cx,
            cy: c.cy,
            cz: c.cz,
            invDiag: inv_d,
            dex: c.dex,
            act: c.act,
        });
    }
    (op, mg0)
}

macro_rules! define_cutcell_conv {
    ($fn_name:ident, $m:ident) => {
        pub(crate) fn $fn_name(
            src: &[hw::HwCutCellData_lay_F32],
        ) -> Vec<$m::HwCutCellData_lay_F32> {
            src.iter()
                .map(|c| $m::HwCutCellData_lay_F32 {
                    cx: $m::Complex {
                        re: c.cx.re,
                        im: c.cx.im,
                    },
                    cy: $m::Complex {
                        re: c.cy.re,
                        im: c.cy.im,
                    },
                    cz: $m::Complex {
                        re: c.cz.re,
                        im: c.cz.im,
                    },
                    cXs: c.cXs,
                    cYs: c.cYs,
                    dex: c.dex,
                    act: c.act,
                    phiSdf: c.phiSdf,
                    hullS: $m::Vec3 {
                        x: c.hullS.x,
                        y: c.hullS.y,
                        z: c.hullS.z,
                    },
                    hullXB: $m::Vec3 {
                        x: c.hullXB.x,
                        y: c.hullXB.y,
                        z: c.hullXB.z,
                    },
                    hullNB: $m::Vec3 {
                        x: c.hullNB.x,
                        y: c.hullNB.y,
                        z: c.hullNB.z,
                    },
                })
                .collect()
        }
    };
}

define_cutcell_conv!(cutcell_hw_to_rk4, rk4);
define_cutcell_conv!(cutcell_hw_to_cpl, cpl);
define_cutcell_conv!(cutcell_hw_to_surf, surf);
define_cutcell_conv!(cutcell_hw_to_vlm, vlm);

macro_rules! pack_brick_meta_f32 {
    ($m:ident, $meta:expr) => {{
        let m = $meta;
        let v3 = |a: [f64; 3]| $m::Vec3 {
            x: a[0] as f32,
            y: a[1] as f32,
            z: a[2] as f32,
        };
        (
            $m::SdfTwoLevelDims {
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
            },
            $m::SdfTwoLevelGeom_lay_F32 {
                fineOrigin: v3(m.origin),
                fineSpacing: v3(m.spacing),
                coarseOrigin: v3(m.coarse.origin),
                coarseSpacing: v3(m.coarse.spacing),
                symValue: m.sym_value as f32,
            },
        )
    }};
}
pub(crate) use pack_brick_meta_f32;

macro_rules! pack_brick_meta_f64 {
    ($m:ident, $meta:expr) => {{
        let m = $meta;
        let v3 = |a: [f64; 3]| $m::Vec3_F64 {
            x: a[0],
            y: a[1],
            z: a[2],
        };
        (
            $m::SdfTwoLevelDims {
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
            },
            $m::SdfTwoLevelGeom_lay_F64 {
                fineOrigin: v3(m.origin),
                fineSpacing: v3(m.spacing),
                coarseOrigin: v3(m.coarse.origin),
                coarseSpacing: v3(m.coarse.spacing),
                symValue: m.sym_value,
            },
        )
    }};
}
pub(crate) use pack_brick_meta_f64;

macro_rules! pack_wsig5 {
    ($m:ident, $t0:ident, $t1:ident, $t2:ident, $t3:ident, $w:expr) => {
        $m::$t0::new(
            $w[0],
            $m::$t1::new($w[1], $m::$t2::new($w[2], $m::$t3::new($w[3], $w[4]))),
        )
    };
}
pub(crate) use pack_wsig5;

// ============================================================================
// Shared Static Tank + Brick GPU Workspace (`ForwardGridGpu`)
// ============================================================================

pub(crate) struct ForwardGridGpu {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub mg_dims: [[usize; 3]; 5],
    pub wsig: [f32; 5],
    pub x_f32: Vec<f32>,
    pub y_f32: Vec<f32>,
    pub sig_f32: Vec<f32>,

    pub hw_bdims: hw::SdfTwoLevelDims,
    pub hw_bgeom: hw::SdfTwoLevelGeom_lay_F32,
    pub rk4_bdims: rk4::SdfTwoLevelDims,
    pub rk4_bgeom: rk4::SdfTwoLevelGeom_lay_F32,

    pub bx: Buffer<f32>,
    pub by: Buffer<f32>,
    pub bsig: Buffer<f32>,
    pub bgrid_shape: Buffer<i32>,
    pub bpool: Buffer<f32>,
    pub bslots: Buffer<i32>,
    pub bcoarse: Buffer<f32>,
    pub bsx_idx: Buffer<i32>,
    pub bsx_d1: Buffer<f32>,
    pub bsx_d4: Buffer<f32>,
    pub bsy_idx: Buffer<i32>,
    pub bsy_d1: Buffer<f32>,
    pub bsy_d4: Buffer<f32>,
    pub bnu: Buffer<f32>,
    pub bcs: [Buffer<i32>; 4],
    pub bzero_n: Buffer<f32>,
    pub bzero_nf: Buffer<f32>,
}

impl ForwardGridGpu {
    pub(crate) fn new(
        rt: &Runtime,
        tank: &TankGridSpec,
        brick: &SdfBrickArtifact,
        nu_f64: &[f64],
        wsig_f64: [f64; 5],
    ) -> Result<Self, String> {
        let (nx, ny, nz) = tank.dims();
        let n = nx * ny * nz;
        let nf = nx * ny;
        let mg_dims = mg_level_dims(nx, ny, nz);

        let (sx_idx_u, sx_d1_d, sx_d4_d) = build_hstencil(&tank.x);
        let (sy_idx_u, sy_d1_d, sy_d4_d) = build_hstencil(&tank.y);

        let flatten_idx = |v: &[[usize; 5]]| -> Vec<i32> {
            v.iter().flat_map(|r| r.iter().map(|&i| i as i32)).collect()
        };
        let flatten_f32 = |v: &[[f64; 5]]| -> Vec<f32> {
            v.iter().flat_map(|r| r.iter().map(|&x| x as f32)).collect()
        };
        let x_f32: Vec<f32> = tank.x.iter().map(|&v| v as f32).collect();
        let y_f32: Vec<f32> = tank.y.iter().map(|&v| v as f32).collect();
        let sig_f32: Vec<f32> = tank.sig.iter().map(|&v| v as f32).collect();
        let nu_f32: Vec<f32> = nu_f64.iter().map(|&v| v as f32).collect();

        let bx = rt.buffer_from_slice(&x_f32).map_err(|e| e.to_string())?;
        let by = rt.buffer_from_slice(&y_f32).map_err(|e| e.to_string())?;
        let bsig = rt.buffer_from_slice(&sig_f32).map_err(|e| e.to_string())?;
        let bgrid_shape = rt.alloc_zeroed::<i32>(n).map_err(|e| e.to_string())?;

        let pool_fallback;
        let pool_slice: &[f32] = if brick.pool.is_empty() {
            let e = brick.meta.block_size.max(4) + 2;
            pool_fallback = vec![0.0f32; e * e * e];
            &pool_fallback
        } else {
            &brick.pool
        };
        let bpool = rt.buffer_from_slice(pool_slice).map_err(|e| e.to_string())?;
        let bslots = rt.buffer_from_slice(&brick.slots).map_err(|e| e.to_string())?;
        let bcoarse = rt.buffer_from_slice(&brick.coarse).map_err(|e| e.to_string())?;

        let bsx_idx = rt.buffer_from_slice(&flatten_idx(&sx_idx_u)).map_err(|e| e.to_string())?;
        let bsx_d1 = rt.buffer_from_slice(&flatten_f32(&sx_d1_d)).map_err(|e| e.to_string())?;
        let bsx_d4 = rt.buffer_from_slice(&flatten_f32(&sx_d4_d)).map_err(|e| e.to_string())?;
        let bsy_idx = rt.buffer_from_slice(&flatten_idx(&sy_idx_u)).map_err(|e| e.to_string())?;
        let bsy_d1 = rt.buffer_from_slice(&flatten_f32(&sy_d1_d)).map_err(|e| e.to_string())?;
        let bsy_d4 = rt.buffer_from_slice(&flatten_f32(&sy_d4_d)).map_err(|e| e.to_string())?;
        let bnu = rt.buffer_from_slice(&nu_f32).map_err(|e| e.to_string())?;

        let bcs = [
            rt.alloc_zeroed::<i32>(mg_dims[1][0] * mg_dims[1][1] * mg_dims[1][2])
                .map_err(|e| e.to_string())?,
            rt.alloc_zeroed::<i32>(mg_dims[2][0] * mg_dims[2][1] * mg_dims[2][2])
                .map_err(|e| e.to_string())?,
            rt.alloc_zeroed::<i32>(mg_dims[3][0] * mg_dims[3][1] * mg_dims[3][2])
                .map_err(|e| e.to_string())?,
            rt.alloc_zeroed::<i32>(mg_dims[4][0] * mg_dims[4][1] * mg_dims[4][2])
                .map_err(|e| e.to_string())?,
        ];
        let bzero_n = rt.alloc_zeroed::<f32>(n).map_err(|e| e.to_string())?;
        let bzero_nf = rt.alloc_zeroed::<f32>(nf).map_err(|e| e.to_string())?;

        let (hw_bdims, hw_bgeom) = pack_brick_meta_f32!(hw, &brick.meta);
        let (rk4_bdims, rk4_bgeom) = pack_brick_meta_f32!(rk4, &brick.meta);
        let wsig = wsig_f64.map(|v| v as f32);

        Ok(Self {
            nx,
            ny,
            nz,
            mg_dims,
            wsig,
            x_f32,
            y_f32,
            sig_f32,
            hw_bdims,
            hw_bgeom,
            rk4_bdims,
            rk4_bgeom,
            bx,
            by,
            bsig,
            bgrid_shape,
            bpool,
            bslots,
            bcoarse,
            bsx_idx,
            bsx_d1,
            bsx_d4,
            bsy_idx,
            bsy_d1,
            bsy_d4,
            bnu,
            bcs,
            bzero_n,
            bzero_nf,
        })
    }

    pub(crate) fn waterplane_fill_f32(
        &self,
        rk4_k: &rk4::HullwaveRk4Kernels,
        beta: &Buffer<f32>,
        bphi_s: &Buffer<f32>,
        rk4_pose: rk4::SdfPose_lay_F32,
        guard_overhang: bool,
    ) -> Result<Buffer<rk4::HwWaterplaneNode_lay_F32>, String> {
        rk4_k
            .hw_fs_waterplane_fill_f32(
                beta,
                bphi_s,
                &self.bx,
                &self.by,
                rk4::Tuple2 {
                    _1: self.nx as i32,
                    _2: self.ny as i32,
                },
                &self.bpool,
                &self.bslots,
                &self.bcoarse,
                self.rk4_bdims,
                self.rk4_bgeom,
                rk4_pose,
                if guard_overhang { 1 } else { 0 },
            )
            .map_err(|e| e.to_string())
    }

    pub(crate) fn assemble_cutcell_f32(
        &self,
        hw_k: &hw::HullwaveKernels,
        beta: &Buffer<f32>,
        h_depth: f64,
        hw_pose: hw::SdfPose_lay_F32,
    ) -> Result<Vec<hw::HwCutCellData_lay_F32>, String> {
        let bcut_hw = hw_k
            .hw1_cutcell_assemble_f32(
                &self.bx,
                &self.by,
                &self.bsig,
                beta,
                &self.bgrid_shape,
                h_depth as f32,
                hw_dims_tup(self.nx, self.ny, self.nz),
                &self.bpool,
                &self.bslots,
                &self.bcoarse,
                self.hw_bdims,
                self.hw_bgeom,
                hw_pose,
            )
            .map_err(|e| e.to_string())?;
        Ok(bcut_hw.to_vec())
    }

    pub(crate) fn assemble_cutcell_and_gmg(
        &self,
        rt: &Runtime,
        hw_k: &hw::HullwaveKernels,
        beta: &Buffer<f32>,
        h_depth: f64,
        hw_pose: hw::SdfPose_lay_F32,
    ) -> Result<
        (
            Vec<hw::HwCutCellData_lay_F32>,
            Buffer<hw::HwCutCellOp_lay_F32>,
            Vec<Buffer<hw::HwMgCell_lay_F32>>,
        ),
        String,
    > {
        let cut_hw_vec = self.assemble_cutcell_f32(hw_k, beta, h_depth, hw_pose)?;
        let (op_vec, mg0_vec) = unpack_cutcell_for_solve(&cut_hw_vec);
        let bop = rt.buffer_from_slice(&op_vec).map_err(|e| e.to_string())?;
        let bmg0 = rt.buffer_from_slice(&mg0_vec).map_err(|e| e.to_string())?;
        let mgs = self.coarsen_gmg_levels(hw_k, &bmg0)?;
        Ok((cut_hw_vec, bop, mgs))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn eval_fs_rhs_f32(
        &self,
        rt: &Runtime,
        rk4_k: &rk4::HullwaveRk4Kernels,
        phi_warm: &[f32],
        bphi_opt: Option<&Buffer<f32>>,
        eta_filled: &[f32],
        phi_s_top_override: Option<&[f32]>,
        vlm_fs_opt: Option<&[vlm::HwVlmField_lay_F32]>,
        bcut_rk4: &Buffer<rk4::HwCutCellData_lay_F32>,
        bwp_rk4: &Buffer<rk4::HwWaterplaneNode_lay_F32>,
        beta_t: &Buffer<f32>,
        bphi_t: &Buffer<f32>,
        h_depth: f64,
        grav: f64,
        u_spd: f64,
        upwind: f64,
    ) -> Result<Buffer<rk4::Vec3>, String> {
        let nf = self.nx * self.ny;
        let nz = self.nz;
        let bphi_owned = if let Some(vlm_fs_vec) = vlm_fs_opt {
            let mut phi_fs_vec = phi_warm.to_vec();
            for ij in 0..nf {
                let pv = vlm_fs_vec[ij].phi;
                let wv = vlm_fs_vec[ij].vel.z;
                let dcol = if phi_s_top_override.is_some() {
                    ((h_depth as f32) + eta_filled[ij]).max(1.0e-6)
                } else {
                    (h_depth as f32) + eta_filled[ij]
                };
                let base = ij * nz;
                if let Some(phi_s_top) = phi_s_top_override {
                    phi_fs_vec[base + (nz - 1)] = phi_s_top[ij];
                }
                for k in 1..=4.min(nz - 1) {
                    let iz = nz - 1 - k;
                    phi_fs_vec[base + iz] += pv + dcol * self.sig_f32[iz] * wv;
                }
            }
            Some(rt.buffer_from_slice(&phi_fs_vec).map_err(|e| e.to_string())?)
        } else if bphi_opt.is_none() {
            Some(rt.buffer_from_slice(phi_warm).map_err(|e| e.to_string())?)
        } else {
            None
        };
        let bphi_for_fs = bphi_owned.as_ref().or(bphi_opt).unwrap();
        rk4_k
            .hw_fs_rhs_f32(
                bphi_for_fs,
                bcut_rk4,
                bwp_rk4,
                &self.bnu,
                beta_t,
                bphi_t,
                &self.bx,
                &self.by,
                &self.bsig,
                &self.bsx_idx,
                &self.bsx_d1,
                &self.bsx_d4,
                &self.bsy_idx,
                &self.bsy_d1,
                &self.bsy_d4,
                self.wsig[0],
                self.wsig[1],
                self.wsig[2],
                self.wsig[3],
                self.wsig[4],
                h_depth as f32,
                grav as f32,
                u_spd as f32,
                upwind as f32,
                rk4_dims_tup(self.nx, self.ny, self.nz),
            )
            .map_err(|e| e.to_string())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn vlm_interp_grid_vel_cut_f32(
        &self,
        vlm_k: &vlm::HullwaveVlmKernels,
        bpts: &Buffer<vlm::Vec3>,
        bphi: &Buffer<f32>,
        bphi_s: &Buffer<f32>,
        bcut_vlm: &Buffer<vlm::HwCutCellData_lay_F32>,
        beta: &Buffer<f32>,
        h_depth: f64,
    ) -> Result<Buffer<vlm::Vec3>, String> {
        vlm_k
            .hw_vlm_interp_grid_vel_cut_f32(
                bpts,
                bphi,
                bphi_s,
                1,
                bcut_vlm,
                beta,
                &self.bx,
                &self.by,
                &self.bsig,
                h_depth as f32,
                vlm_dims_tup(self.nx, self.ny, self.nz),
            )
            .map_err(|e| e.to_string())
    }

    pub(crate) fn coarsen_gmg_levels(
        &self,
        hw_k: &hw::HullwaveKernels,
        bmg0: &Buffer<hw::HwMgCell_lay_F32>,
    ) -> Result<Vec<Buffer<hw::HwMgCell_lay_F32>>, String> {
        let mut mgs: Vec<Buffer<hw::HwMgCell_lay_F32>> = Vec::with_capacity(4);
        for lv in 0..4 {
            let [fx, fy, fz] = self.mg_dims[lv];
            let fine_ref = if lv == 0 { bmg0 } else { &mgs[lv - 1] };
            let next = hw_k
                .hw_mg_coarsen_f32(fine_ref, &self.bcs[lv], hw_dims_tup(fx, fy, fz))
                .map_err(|e| e.to_string())?;
            mgs.push(next);
        }
        Ok(mgs)
    }

    /// Solves the cut-cell 3D Laplace system via 5-level GMG-PCG with automatic 7-point
    /// zero-initial-guess fallback on `NOCONVERGE`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_pcg_with_fallback<F>(
        &self,
        rt: &Runtime,
        hw_k: &hw::HullwaveKernels,
        bop: &Buffer<hw::HwCutCellOp_lay_F32>,
        mgs: &[Buffer<hw::HwMgCell_lay_F32>],
        brhs: &Buffer<f32>,
        warm: &[f32],
        use_cross: bool,
        rtol: f64,
        max_pcg_it: i32,
        n_solves: &mut usize,
        pcg_fallbacks: &mut usize,
        build_fallback_rhs: F,
    ) -> Result<Vec<f32>, String>
    where
        F: FnOnce() -> Result<Buffer<f32>, String>,
    {
        let rtol_f32 = rtol.max(2.0e-6);
        let use_cross_i = if use_cross { 1 } else { 0 };
        let dims_hw = hw_dims_tup(self.nx, self.ny, self.nz);
        let bx0 = rt.buffer_from_slice(warm).map_err(|e| e.to_string())?;
        *n_solves += 1;
        let res = hw_k.hw1_cutcell_solve_f32(
            bop,
            &mgs[0],
            &mgs[1],
            &mgs[2],
            &mgs[3],
            brhs,
            &bx0,
            dims_hw,
            use_cross_i,
            rtol_f32,
            max_pcg_it,
        );
        let bsol = match res {
            Ok(b) => b,
            Err(LamError::KernelFault { .. }) => {
                *pcg_fallbacks += 1;
                let brhs_fb = if use_cross {
                    Some(build_fallback_rhs()?)
                } else {
                    None
                };
                let rhs_ref = brhs_fb.as_ref().unwrap_or(brhs);
                let fallback_tols = [
                    rtol_f32,
                    rtol_f32.max(1.0e-4),
                    rtol_f32.max(1.0e-3),
                    rtol_f32.max(5.0e-3),
                ];
                let mut solved = None;
                let mut last_err = String::new();
                for &ftol in &fallback_tols {
                    *n_solves += 1;
                    match hw_k.hw1_cutcell_solve_f32(
                        bop,
                        &mgs[0],
                        &mgs[1],
                        &mgs[2],
                        &mgs[3],
                        rhs_ref,
                        &self.bzero_n,
                        dims_hw,
                        0,
                        ftol,
                        max_pcg_it * 3,
                    ) {
                        Ok(b) => {
                            solved = Some(b);
                            break;
                        }
                        Err(LamError::KernelFault { bits, .. })
                            if bits.0 == FaultBits::NOCONVERGE =>
                        {
                            last_err = format!("hw1_cutcell_solve_f32 NOCONVERGE at rtol={ftol:e}");
                            continue;
                        }
                        Err(e) => {
                            return Err(format!(
                                "hw1_cutcell_solve_f32 failed on 7-pt fallback: {e}"
                            ));
                        }
                    }
                }
                solved.ok_or(last_err)?
            }
            Err(e) => return Err(format!("hw1_cutcell_solve_f32 failed: {e}")),
        };
        let sol = bsol.to_vec();
        if sol.iter().any(|v| !v.is_finite()) {
            return Err("non-finite potential returned by hw1_cutcell_solve_f32".to_string());
        }
        Ok(sol)
    }
}

// ============================================================================
// Shared M6 Surface Mesh + Transom Geometry GPU Buffers (`ForwardSurfaceGpu`)
// ============================================================================

pub(crate) struct ForwardSurfaceGpu {
    pub nt: usize,
    pub nt2: usize,
    pub btris: Option<Buffer<surf::HwSurfTri_lay_F32>>,
    pub bshape_nt2: Option<Buffer<i32>>,
    pub bshape_r: Option<Buffer<i32>>,
    pub bshape_a: Option<Buffer<i32>>,
    pub has_transom: bool,
    pub transom_x_bound: f64,
    pub transom_z_min: f64,
}

impl ForwardSurfaceGpu {
    pub(crate) fn new_with_thresh(
        rt: &Runtime,
        mesh: Option<&MeshArtifact>,
        brick_meta: &SdfBrickMeta,
        yaw180: bool,
        demihull_offset: f64,
        z_shift: f64,
        transom_nx_thresh: f64,
    ) -> Result<Self, String> {
        let mut surf_tris = mesh
            .map(|m_art| pack_surf_tris_from_mesh_with_thresh(m_art, yaw180, transom_nx_thresh))
            .unwrap_or_default();
        if !surf_tris.is_empty() && demihull_offset > 1.0e-9 {
            let y_max = surf_tris
                .iter()
                .flat_map(|t| [t.v0.y.abs(), t.v1.y.abs(), t.v2.y.abs()])
                .fold(0.0f32, f32::max) as f64;
            if y_max <= 1.01 * demihull_offset {
                surf_tris = make_catamaran_surf_tris(&surf_tris, demihull_offset);
            }
        }
        let nt = surf_tris.len();
        let nt2 = nt
            .checked_mul(2)
            .ok_or_else(|| format!("surface triangle count overflow: nt={nt}"))?;
        if nt == 0 {
            return Ok(Self {
                nt: 0,
                nt2: 0,
                btris: None,
                bshape_nt2: None,
                bshape_r: None,
                bshape_a: None,
                has_transom: false,
                transom_x_bound: 0.0,
                transom_z_min: 0.0,
            });
        }

        let mut x_lo_all = f64::INFINITY;
        let mut x_hi_all = f64::NEG_INFINITY;
        let mut tx_fwd = if yaw180 {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        };
        let mut tz_min = f64::INFINITY;
        let mut tr_v_area = 0.0f64;
        let aft_sign = if yaw180 { 1.0 } else { -1.0 };

        for t in &surf_tris {
            for v in [t.v0, t.v1, t.v2] {
                let vx = v.x as f64;
                x_lo_all = x_lo_all.min(vx);
                x_hi_all = x_hi_all.max(vx);
            }
            if (t.flags & 2) != 0 && (t.nBody.x as f64) * aft_sign > transom_nx_thresh {
                let z_min_t = (t.v0.z as f64).min(t.v1.z as f64).min(t.v2.z as f64) + z_shift;
                if z_min_t < -1.0e-4 {
                    let ax = (t.v1.x - t.v0.x) as f64;
                    let ay = (t.v1.y - t.v0.y) as f64;
                    let az = (t.v1.z - t.v0.z) as f64;
                    let bx = (t.v2.x - t.v0.x) as f64;
                    let by = (t.v2.y - t.v0.y) as f64;
                    let bz = (t.v2.z - t.v0.z) as f64;
                    let cx = ay * bz - az * by;
                    let cy = az * bx - ax * bz;
                    let cz = ax * by - ay * bx;
                    tr_v_area += 0.5 * (cx * cx + cy * cy + cz * cz).sqrt();
                    for v in [t.v0, t.v1, t.v2] {
                        let vx = v.x as f64;
                        let vz = v.z as f64;
                        if yaw180 {
                            tx_fwd = tx_fwd.min(vx);
                        } else {
                            tx_fwd = tx_fwd.max(vx);
                        }
                        tz_min = tz_min.min(vz);
                    }
                }
            }
        }
        let l_all = (x_hi_all - x_lo_all).max(1.0e-3);
        let has_transom = tr_v_area > 2.5e-4 * l_all * l_all;
        let transom_x_bound = if yaw180 {
            tx_fwd - 2.5 * brick_meta.spacing[0]
        } else {
            tx_fwd + 2.5 * brick_meta.spacing[0]
        };
        let transom_z_min = tz_min - 2.0 * brick_meta.spacing[2];
        Ok(Self {
            nt,
            nt2,
            btris: Some(rt.buffer_from_slice(&surf_tris).map_err(|e| e.to_string())?),
            bshape_nt2: Some(rt.alloc_zeroed::<i32>(nt2).map_err(|e| e.to_string())?),
            // `eval_wls_split` allocates compact per-call shape buffers sized to active/clustered
            // queries; keep minimal 1-element dummies here for callers passing them through.
            bshape_r: Some(rt.alloc_zeroed::<i32>(1).map_err(|e| e.to_string())?),
            bshape_a: Some(rt.alloc_zeroed::<i32>(1).map_err(|e| e.to_string())?),
            has_transom,
            transom_x_bound,
            transom_z_min,
        })
    }

    pub(crate) fn clip_f32(
        &self,
        surf_k: &surf::HullwaveSurfaceKernels,
        grid: &ForwardGridGpu,
        beta: &Buffer<f32>,
        x_g: [f64; 3],
        pivot: [f64; 3],
        q: [f64; 4],
    ) -> Result<Buffer<surf::HwWetTri_lay_F32>, String> {
        let btris = self.btris.as_ref().unwrap();
        let bshape_nt2 = self.bshape_nt2.as_ref().unwrap();
        surf_k
            .hw_surf_clip_f32(
                btris,
                beta,
                &grid.bx,
                &grid.by,
                bshape_nt2,
                surf_v3(x_g),
                surf_v3(pivot),
                surf_quat(q),
                surf::Tuple2 {
                    _1: grid.nx as i32,
                    _2: grid.ny as i32,
                },
            )
            .map_err(|e| e.to_string())
    }

    pub(crate) fn count_wet_ok(
        &self,
        bwet: &Buffer<surf::HwWetTri_lay_F32>,
        wls_vec: &[surf::HwWlsResult_lay_F32],
    ) -> (usize, usize) {
        let wet_vec = bwet.to_vec();
        let mut nwet = 0usize;
        let mut nok = 0usize;
        for k in 0..self.nt2 {
            if wet_vec[k].area > 1.0e-14 {
                nwet += 1;
                if wls_vec[k].ok != 0 {
                    nok += 1;
                }
            }
        }
        (nwet, nok)
    }
}

pub(crate) fn vlm_transform_f32(
    vlm_k: &vlm::HullwaveVlmKernels,
    bpanels: &Buffer<vlm::HwVlmPanel_lay_F32>,
    x_g: [f64; 3],
    pivot: [f64; 3],
    q: [f64; 4],
    yaw180: bool,
) -> Result<Buffer<vlm::HwVlmWorldPanel_lay_F32>, String> {
    let q_vlm = unyaw_quat(q, yaw180);
    let vlm_pivot = if yaw180 {
        [-pivot[0], -pivot[1], pivot[2]]
    } else {
        pivot
    };
    vlm_k
        .hw_vlm_transform_f32(bpanels, vlm_v3(x_g), vlm_v3(vlm_pivot), vlm_quat(q_vlm))
        .map_err(|e| e.to_string())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn vlm_eval_forces_f32(
    vlm_k: &vlm::HullwaveVlmKernels,
    bwp: &Buffer<vlm::HwVlmWorldPanel_lay_F32>,
    bg: &Buffer<f32>,
    bgdot: &Buffer<f32>,
    bwk: &Buffer<vlm::HwVlmRing_lay_F32>,
    buext: &Buffer<vlm::Vec3>,
    x_g: [f64; 3],
    u_body: [f64; 3],
    omega: [f64; 3],
    rho: f64,
) -> Result<vlm::HwVlmForceOut_lay_F32, String> {
    vlm_k
        .hw_vlm_forces_f32(
            bwp,
            bg,
            bgdot,
            bwk,
            buext,
            vlm_v3(x_g),
            vlm_v3(u_body),
            vlm_v3(omega),
            rho as f32,
            0,
            0.0,
        )
        .map_err(|e| e.to_string())
}

// ============================================================================
// Shared M6 + M7 Potential-Split WLS Surface Evaluation (`eval_wls_split`)
// ============================================================================

fn zero_wls_result() -> surf::HwWlsResult_lay_F32 {
    let z3 = surf::Vec3 {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };
    surf::HwWlsResult_lay_F32 {
        phiVal: 0.0,
        gradPhi: z3,
        hessDiag: z3,
        hessOff: z3,
        hessN: z3,
        ok: 0,
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_wls_split(
    rt: &Runtime,
    surf_k: &surf::HullwaveSurfaceKernels,
    vlm_k: &vlm::HullwaveVlmKernels,
    grid: &ForwardGridGpu,
    queries: &[surf::HwWlsQuery_lay_F32],
    bphi: &Buffer<f32>,
    bcut_surf: &Buffer<surf::HwCutCellData_lay_F32>,
    beta: &Buffer<f32>,
    bphi_s_for_wls: &Buffer<f32>,
    _bshape_r: &Buffer<i32>,
    _bshape_a: &Buffer<i32>,
    h_depth: f64,
    radius_factor: f64,
    x_g: [f64; 3],
    pivot: [f64; 3],
    q: [f64; 4],
    demihull_offset: f64,
    vlm_opt: Option<(
        &Buffer<vlm::HwVlmWorldPanel_lay_F32>,
        &Buffer<f32>,
        &Buffer<vlm::HwVlmRing_lay_F32>,
    )>,
) -> Result<Vec<surf::HwWlsResult_lay_F32>, String> {
    let n_total = queries.len();
    let mut active_indices: Vec<usize> = Vec::new();
    for (k, qry) in queries.iter().enumerate() {
        if qry.active > 0.5 {
            active_indices.push(k);
        }
    }
    if active_indices.is_empty() {
        return Ok(vec![zero_wls_result(); n_total]);
    }

    // For dense CAD meshes (>2,048 active wet triangles), cluster queries in body-frame sub-cells
    // `(ix, iy, iz, side_bits, fine_normal_bin)` using both horizontal and vertical sigma spacing,
    // snap each cluster representative to the medoid triangle (preserving exact surface position,
    // unit normal, and hard Neumann BC `gn`), evaluate the smooth `phi_r` WLS once per medoid,
    // expand `phi_r` via 2nd-order Taylor (including `ok == 0` deg-1 linear shift), re-enforce
    // exact per-triangle impermeability `gradPhi . n = gn`, and evaluate VLM Biot-Savart directly
    // on every active triangle (no near-field 1/r Taylor expansion).
    const CLUSTER_THRESH: usize = 2048;
    let use_clustering = active_indices.len() > CLUSTER_THRESH;

    let (mut rep_queries, assign_cluster): (Vec<surf::HwWlsQuery_lay_F32>, Vec<usize>) =
        if use_clustering {
            let mut min_dx = f32::INFINITY;
            for w in grid.x_f32.windows(2) {
                let d = (w[1] - w[0]).abs();
                if d > 1.0e-5 && d < min_dx {
                    min_dx = d;
                }
            }
            let mut min_dy = f32::INFINITY;
            for w in grid.y_f32.windows(2) {
                let d = (w[1] - w[0]).abs();
                if d > 1.0e-5 && d < min_dy {
                    min_dy = d;
                }
            }
            let mut min_dsig = f32::INFINITY;
            for w in grid.sig_f32.windows(2) {
                let d = (w[1] - w[0]).abs();
                if d > 1.0e-5 && d < min_dsig {
                    min_dsig = d;
                }
            }
            let min_xy = if min_dx.is_finite() && min_dy.is_finite() {
                min_dx.min(min_dy)
            } else if min_dx.is_finite() {
                min_dx
            } else if min_dy.is_finite() {
                min_dy
            } else {
                0.25
            };
            let h_bin_xy = (0.55 * min_xy).max(1.0e-3) as f64;
            let h_bin_z = if min_dsig.is_finite() {
                (0.55 * (min_dsig as f64) * h_depth.max(0.1)).max(1.0e-3)
            } else {
                h_bin_xy
            };
            let inv_xy = 1.0 / h_bin_xy;
            let inv_z = 1.0 / h_bin_z;

            // Body-frame rotation `R^T` to bin consistently under roll/pitch/yaw and demihull offset
            let rot = quat_to_rot(q);
            let demi_abs = demihull_offset.abs();

            type BinKey = (i32, i32, i32, u8, i8, i8, i8);
            let mut bin_map: HashMap<BinKey, usize> =
                HashMap::with_capacity(active_indices.len() / 8 + 64);
            let mut groups: Vec<Vec<usize>> = Vec::with_capacity(active_indices.len() / 8 + 64);
            let mut assign = Vec::with_capacity(active_indices.len());

            for &k in &active_indices {
                let qry = &queries[k];
                let wx = qry.pos.x as f64 - x_g[0];
                let wy = qry.pos.y as f64 - x_g[1];
                let wz = qry.pos.z as f64 - x_g[2];
                let bx = rot[0] * wx + rot[3] * wy + rot[6] * wz + pivot[0];
                let by = rot[1] * wx + rot[4] * wy + rot[7] * wz + pivot[1];
                let bz = rot[2] * wx + rot[5] * wy + rot[8] * wz + pivot[2];

                let bnx = rot[0] * (qry.norm.x as f64)
                    + rot[3] * (qry.norm.y as f64)
                    + rot[6] * (qry.norm.z as f64);
                let bny = rot[1] * (qry.norm.x as f64)
                    + rot[4] * (qry.norm.y as f64)
                    + rot[7] * (qry.norm.z as f64);
                let bnz = rot[2] * (qry.norm.x as f64)
                    + rot[5] * (qry.norm.y as f64)
                    + rot[8] * (qry.norm.z as f64);

                let ix = (bx * inv_xy).floor() as i32;
                // Mirror-symmetric |by| binning (sign is tracked separately in `side_bits`) so
                // port (by < 0) and starboard (by > 0) always partition into exact mirror clusters.
                let iy = (by.abs() * inv_xy).floor() as i32;
                let iz = (bz * inv_z).floor() as i32;
                // Explicit body-centerplane and catamaran demihull-centerplane side separation
                let side_bits = ((by >= 0.0) as u8)
                    | if demi_abs > 1.0e-6 {
                        ((by.abs() >= demi_abs) as u8) << 1
                    } else {
                        0
                    };
                // Mirror-symmetric ~18 deg normal bins with a deadband around 0 so coplanar faces
                // do not split on floating-point noise, 90 deg chines/transoms never merge, and
                // port/starboard reflections (bny -> -bny) produce identical bin boundaries.
                let sym_nbin = |v: f64| -> i8 {
                    let av = v.abs();
                    if av < 0.08 {
                        0
                    } else {
                        let mag = ((av - 0.08) * 3.0).floor().clamp(0.0, 3.0) as i8 + 1;
                        if v >= 0.0 { mag } else { -mag }
                    }
                };
                let qnx = sym_nbin(bnx);
                let qny = sym_nbin(bny);
                let qnz = sym_nbin(bnz);

                let key = (ix, iy, iz, side_bits, qnx, qny, qnz);
                let cid = if let Some(&id) = bin_map.get(&key) {
                    id
                } else {
                    let id = groups.len();
                    bin_map.insert(key, id);
                    groups.push(Vec::new());
                    id
                };
                groups[cid].push(k);
                assign.push(cid);
            }

            // Pick the medoid triangle (closest to cluster mean) so `rep` stays strictly ON the
            // wetted hull surface with its exact unit normal and exact hard Neumann BC `gn`.
            let reps: Vec<surf::HwWlsQuery_lay_F32> = groups
                .iter()
                .map(|members| {
                    if members.len() == 1 {
                        return queries[members[0]];
                    }
                    let inv_c = 1.0 / (members.len() as f64);
                    let mut mx = 0.0f64;
                    let mut my = 0.0f64;
                    let mut mz = 0.0f64;
                    for &idx in members {
                        let p = queries[idx].pos;
                        mx += p.x as f64;
                        my += p.y as f64;
                        mz += p.z as f64;
                    }
                    mx *= inv_c;
                    my *= inv_c;
                    mz *= inv_c;
                    let mut best_k = members[0];
                    let mut best_d2 = f64::INFINITY;
                    let mut best_key = (f64::INFINITY, f64::INFINITY, f64::INFINITY);
                    for &idx in members {
                        let p = queries[idx].pos;
                        let dx = p.x as f64 - mx;
                        let dy = p.y as f64 - my;
                        let dz = p.z as f64 - mz;
                        let d2 = dx * dx + dy * dy + dz * dz;
                        // Mirror-symmetric tie-break on (x, |y|, z) so port/starboard clusters
                        // with equidistant triangles pick exact mirror medoids.
                        let sym_key = (p.x as f64, (p.y as f64).abs(), p.z as f64);
                        if d2 + 1.0e-12 < best_d2
                            || ((d2 - best_d2).abs() <= 1.0e-12 && sym_key < best_key)
                        {
                            best_d2 = d2;
                            best_key = sym_key;
                            best_k = idx;
                        }
                    }
                    queries[best_k]
                })
                .collect();
            (reps, assign)
        } else {
            let reps: Vec<surf::HwWlsQuery_lay_F32> =
                active_indices.iter().map(|&k| queries[k]).collect();
            let assign: Vec<usize> = (0..active_indices.len()).collect();
            (reps, assign)
        };

    // Evaluate VLM Biot-Savart directly on all active triangles (exact near-field 1/r, no Taylor
    // expansion of singular foil velocity) and also subtract exact VLM normal velocity on medoids
    // before the smooth `phi_r` WLS fit.
    let mut active_vlm_fields: Vec<vlm::HwVlmFieldGrad_lay_F32> = Vec::new();
    if let Some((bwp, bg, bwk)) = vlm_opt {
        let active_pts: Vec<vlm::Vec3> = active_indices
            .iter()
            .map(|&k| vlm::Vec3 {
                x: queries[k].pos.x,
                y: queries[k].pos.y,
                z: queries[k].pos.z,
            })
            .collect();
        let bpts_act = rt.buffer_from_slice(&active_pts).map_err(|e| e.to_string())?;
        active_vlm_fields = vlm_k
            .hw_vlm_eval_points_grad_f32(bwp, bg, bwk, &bpts_act)
            .map_err(|e| e.to_string())?
            .to_vec();

        if use_clustering {
            let rep_pts: Vec<vlm::Vec3> = rep_queries
                .iter()
                .map(|qry| vlm::Vec3 {
                    x: qry.pos.x,
                    y: qry.pos.y,
                    z: qry.pos.z,
                })
                .collect();
            let bpts_rep = rt.buffer_from_slice(&rep_pts).map_err(|e| e.to_string())?;
            let rep_vlm = vlm_k
                .hw_vlm_eval_points_grad_f32(bwp, bg, bwk, &bpts_rep)
                .map_err(|e| e.to_string())?
                .to_vec();
            for (m, qry) in rep_queries.iter_mut().enumerate() {
                let fv = rep_vlm[m].vel;
                let nrm = qry.norm;
                qry.gn -= fv.x * nrm.x + fv.y * nrm.y + fv.z * nrm.z;
            }
        } else {
            for (m, qry) in rep_queries.iter_mut().enumerate() {
                let fv = active_vlm_fields[m].vel;
                let nrm = qry.norm;
                qry.gn -= fv.x * nrm.x + fv.y * nrm.y + fv.z * nrm.z;
            }
        }
    }

    let n_rep = rep_queries.len();
    let bq = rt.buffer_from_slice(&rep_queries).map_err(|e| e.to_string())?;
    let bsr_rep = rt.alloc_zeroed::<i32>(n_rep * 15).map_err(|e| e.to_string())?;
    let bsa_rep = rt.alloc_zeroed::<i32>(n_rep * 240).map_err(|e| e.to_string())?;
    let rep_res = surf_k
        .hw_wls_eval_f32(
            &bq,
            bphi,
            bcut_surf,
            beta,
            bphi_s_for_wls,
            &grid.bx,
            &grid.by,
            &grid.bsig,
            &bsr_rep,
            &bsa_rep,
            h_depth as f32,
            radius_factor as f32,
            surf_v3(x_g),
            surf_v3(pivot),
            surf_quat(q),
            demihull_offset.abs() as f32,
            surf_dims_tup(grid.nx, grid.ny, grid.nz),
        )
        .map_err(|e| e.to_string())?
        .to_vec();

    // Expand smooth `phi_r` WLS field to every active triangle (including deg-1 `ok == 0` fallback
    // where H = 0 performs the exact linear shift) and project normal velocity to exact `gn_r`.
    let mut out = vec![zero_wls_result(); n_total];
    if use_clustering {
        for (ai, &k) in active_indices.iter().enumerate() {
            let cid = assign_cluster[ai];
            let w = rep_res[cid];
            let qry = &queries[k];
            let rq = &rep_queries[cid];
            let dx = qry.pos.x - rq.pos.x;
            let dy = qry.pos.y - rq.pos.y;
            let dz = qry.pos.z - rq.pos.z;
            let hxx = w.hessDiag.x;
            let hyy = w.hessDiag.y;
            let hzz = w.hessDiag.z;
            let hxy = w.hessOff.x;
            let hxz = w.hessOff.y;
            let hyz = w.hessOff.z;
            let mut gx = w.gradPhi.x + hxx * dx + hxy * dy + hxz * dz;
            let mut gy = w.gradPhi.y + hxy * dx + hyy * dy + hyz * dz;
            let mut gz = w.gradPhi.z + hxz * dx + hyz * dy + hzz * dz;
            let phi_val = w.phiVal
                + (w.gradPhi.x * dx + w.gradPhi.y * dy + w.gradPhi.z * dz)
                + 0.5
                    * (hxx * dx * dx
                        + hyy * dy * dy
                        + hzz * dz * dz
                        + 2.0 * (hxy * dx * dy + hxz * dx * dz + hyz * dy * dz));
            let nrm = qry.norm;
            let n2 = nrm.x * nrm.x + nrm.y * nrm.y + nrm.z * nrm.z;
            if n2 > 1.0e-12 {
                let gn_r = if active_vlm_fields.is_empty() {
                    qry.gn
                } else {
                    let fv = active_vlm_fields[ai].vel;
                    qry.gn - (fv.x * nrm.x + fv.y * nrm.y + fv.z * nrm.z)
                };
                let cur_gn = gx * nrm.x + gy * nrm.y + gz * nrm.z;
                let corr = (gn_r - cur_gn) / n2;
                gx += corr * nrm.x;
                gy += corr * nrm.y;
                gz += corr * nrm.z;
            }
            out[k] = surf::HwWlsResult_lay_F32 {
                phiVal: phi_val,
                gradPhi: surf::Vec3 {
                    x: gx,
                    y: gy,
                    z: gz,
                },
                hessDiag: w.hessDiag,
                hessOff: w.hessOff,
                hessN: surf::Vec3 {
                    x: hxx * nrm.x + hxy * nrm.y + hxz * nrm.z,
                    y: hxy * nrm.x + hyy * nrm.y + hyz * nrm.z,
                    z: hxz * nrm.x + hyz * nrm.y + hzz * nrm.z,
                },
                ok: w.ok,
            };
        }
    } else {
        for (ai, &k) in active_indices.iter().enumerate() {
            out[k] = rep_res[ai];
        }
    }

    // Add exact unclustered VLM field + Hessian on top of smooth `phi_r`
    if !active_vlm_fields.is_empty() {
        for (ai, &k) in active_indices.iter().enumerate() {
            let fg = &active_vlm_fields[ai];
            let nrm = queries[k].norm;
            let r = &mut out[k];
            r.phiVal += fg.phi;
            r.gradPhi.x += fg.vel.x;
            r.gradPhi.y += fg.vel.y;
            r.gradPhi.z += fg.vel.z;
            r.hessDiag.x += fg.hessDiag.x;
            r.hessDiag.y += fg.hessDiag.y;
            r.hessDiag.z += fg.hessDiag.z;
            r.hessOff.x += fg.hessOff.x;
            r.hessOff.y += fg.hessOff.y;
            r.hessOff.z += fg.hessOff.z;
            r.hessN.x += fg.hessDiag.x * nrm.x + fg.hessOff.x * nrm.y + fg.hessOff.y * nrm.z;
            r.hessN.y += fg.hessOff.x * nrm.x + fg.hessDiag.y * nrm.y + fg.hessOff.z * nrm.z;
            r.hessN.z += fg.hessOff.y * nrm.x + fg.hessOff.z * nrm.y + fg.hessDiag.z * nrm.z;
        }
    }

    Ok(out)
}
