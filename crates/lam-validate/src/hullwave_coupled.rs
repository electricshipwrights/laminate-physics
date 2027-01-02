//! Native Rust Milestone 3 Validation & Seakeeping Benchmark Suite for Cut-Cell 6-DOF
//! Coupled RK4 (`hullwave_coupled`, ported from `scripts/validate_hullwave_coupled.py`).
//!
//! Runs all 10 compiled `f32` Apple Metal GPU / C99 CPU kernels from `hullwave.lay`,
//! `hullwave_rk4.lay`, and `hullwave_coupled.lay` directly via `lam_rt::Runtime`,
//! implementing HullWave Algorithm 10.1 with zero WLS ghost fits, zero triangle meshes,
//! and zero sparse LU:
//!   - Test 3.1: Coupled release of submerged sphere (`M/(rho*V) = 1.5` and `0.2`, implicit added mass)
//!   - Test 3.2: Moving & rotating sphere acceleration potential `psi = psi_0 + sum a_j psi_j`
//!   - Test 3.3: Incident Airy wave hull fade-in transparency (transparent vs opaque scattering)
//!   - Test 3.4: Prescribed heave oscillation (exact constraint force `Q_3` + wave radiation)
//!   - Optional Test 3.5 (`LAM_HULLWAVE_COUPLED_WIGLEY_FREE=1`): Free heave+pitch calm-water
//!     Wigley forward speed (`Fn = 0.30`, sinkage/trim/drag)
//!   - Optional Test 3.6 (`LAM_HULLWAVE_COUPLED_WIGLEY4_WAVES=1`): Wigley IV (`L=3m, Fr=0.20`,
//!     free heave+pitch) head-wave seakeeping RAOs (`lambda/L = 1.00, 1.25, 1.50`)

use std::f64::consts::PI;
use std::time::Instant;

use lam_artifacts::{SdfBrickArtifact, SdfBrickMeta, SdfCoarseMeta};
use lam_gen_hullwave as hw;
use lam_gen_hullwave_coupled as cpl;
use lam_gen_hullwave_rk4 as rk4;
use lam_hullwave::grid::{
    build_hstencil, build_wigley_grid_face_aligned, build_wsig, relaxation_coeff, stretched_nodes,
};
use lam_rt::{Backend, Buffer, FaultBits, LamError, Runtime};
use serde_json::{Value, json};

use crate::{CheckLine, ValidateOptions, max_or_nan};

const GRAV: f64 = 9.81;
const RHO: f64 = 1000.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DofMode {
    Free = 0,
    Fixed = 1,
    Prescribed = 2,
}

#[derive(Clone, Copy, Debug)]
struct BodyState64 {
    x_g: [f64; 3],
    q: [f64; 4],
    v_g: [f64; 3],
    omega: [f64; 3],
}

/// Scoped Objective-C autorelease pool guard on macOS so `-[MTLBuffer contents]`
/// autoreleased references drain each stage instead of accumulating until exit.
struct AutoreleasePool {
    #[cfg(target_os = "macos")]
    token: *mut std::ffi::c_void,
}

impl AutoreleasePool {
    #[inline]
    fn new() -> Self {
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
// Pure Math, Quaternion, Linear Algebra & Wave Helpers
// ============================================================================

fn smooth_fade(s: f64) -> f64 {
    if s <= 0.0 {
        0.0
    } else if s >= 1.0 {
        1.0
    } else {
        0.5 * (1.0 - (PI * s).cos())
    }
}

fn quat_normalize(q: &mut [f64; 4]) {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if n.is_finite() && n > 1.0e-15 {
        for v in q.iter_mut() {
            *v /= n;
        }
    } else {
        *q = [1.0, 0.0, 0.0, 0.0];
    }
}

fn quat_mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

fn quat_from_rotvec(th: [f64; 3]) -> [f64; 4] {
    let ang = (th[0] * th[0] + th[1] * th[1] + th[2] * th[2]).sqrt();
    if ang < 1.0e-12 {
        let mut q = [1.0, 0.5 * th[0], 0.5 * th[1], 0.5 * th[2]];
        quat_normalize(&mut q);
        q
    } else {
        let half = 0.5 * ang;
        let s = half.sin() / ang;
        [half.cos(), s * th[0], s * th[1], s * th[2]]
    }
}

fn quat_rotmat(q: [f64; 4]) -> [f64; 9] {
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

fn quat_deriv(q: [f64; 4], om: [f64; 3]) -> [f64; 4] {
    let (w, x, y, z) = (q[0], q[1], q[2], q[3]);
    let (ox, oy, oz) = (om[0], om[1], om[2]);
    [
        0.5 * (-ox * x - oy * y - oz * z),
        0.5 * (ox * w + oy * z - oz * y),
        0.5 * (-ox * z + oy * w + oz * x),
        0.5 * (ox * y - oy * x + oz * w),
    ]
}

/// Intrinsic ZYX pitch angle `theta_2` (positive bow-down, matching HullWave `euler_zyx`).
fn quat_pitch_rad(q: [f64; 4]) -> f64 {
    let (w, x, y, z) = (q[0], q[1], q[2], q[3]);
    let r31 = 2.0 * (x * z - w * y);
    (-r31).clamp(-1.0, 1.0).asin()
}

fn solve_small_linear(n: usize, a: &[f64], b: &[f64]) -> Result<Vec<f64>, String> {
    if n == 0 {
        return Ok(Vec::new());
    }
    if a.len() != n * n || b.len() != n {
        return Err(format!(
            "solve_small_linear dimension mismatch: n={n}, a.len()={}, b.len()={}",
            a.len(),
            b.len()
        ));
    }
    let mut m = vec![vec![0.0_f64; n + 1]; n];
    for i in 0..n {
        for j in 0..n {
            let v = a[i * n + j];
            if !v.is_finite() {
                return Err(format!("non-finite matrix entry at ({i},{j}): {v}"));
            }
            m[i][j] = v;
        }
        if !b[i].is_finite() {
            return Err(format!("non-finite rhs entry at {i}: {}", b[i]));
        }
        m[i][n] = b[i];
    }
    for k in 0..n {
        let mut piv = k;
        let mut mx = m[k][k].abs();
        for (i, row) in m.iter().enumerate().skip(k + 1) {
            if row[k].abs() > mx {
                mx = row[k].abs();
                piv = i;
            }
        }
        if mx < 1.0e-18 || !mx.is_finite() {
            return Err(format!("singular matrix in solve_small_linear at col {k} (pivot={mx:e})"));
        }
        if piv != k {
            m.swap(k, piv);
        }
        let d = m[k][k];
        for i in (k + 1)..n {
            let f = m[i][k] / d;
            for j in k..=n {
                m[i][j] -= f * m[k][j];
            }
        }
    }
    let mut x = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let mut s = m[i][n];
        for j in (i + 1)..n {
            s -= m[i][j] * x[j];
        }
        x[i] = s / m[i][i];
        if !x[i].is_finite() {
            return Err(format!("non-finite solution in solve_small_linear at {i}"));
        }
    }
    Ok(x)
}

fn speed_ramp(u_inf: f64, t_ramp: f64, t: f64) -> (f64, f64, f64) {
    if t_ramp <= 0.0 {
        return (u_inf, 0.0, u_inf * t);
    }
    if t <= 0.0 {
        return (0.0, 0.0, 0.0);
    }
    if t < t_ramp {
        let arg = PI * t / t_ramp;
        let u = 0.5 * u_inf * (1.0 - arg.cos());
        let udot = 0.5 * u_inf * (PI / t_ramp) * arg.sin();
        let s = 0.5 * u_inf * (t - (t_ramp / PI) * arg.sin());
        (u, udot, s)
    } else {
        (u_inf, 0.0, 0.5 * u_inf * t_ramp + u_inf * (t - t_ramp))
    }
}

fn linspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    if n <= 1 {
        return vec![a];
    }
    let denom = (n - 1) as f64;
    (0..n).map(|i| a + (b - a) * (i as f64) / denom).collect()
}

/// Ordinary least-squares harmonic fit `y(t) ~ c0 + c1*cos(w*t) + c2*sin(w*t)`.
fn fit_first_harmonic(ts: &[f64], ys: &[f64], omega: f64) -> Result<(f64, f64, f64), String> {
    if ts.len() != ys.len() || ts.len() < 3 {
        return Err(format!(
            "fit_first_harmonic requires >= 3 matching samples (got {}, {})",
            ts.len(),
            ys.len()
        ));
    }
    let mut ata = [0.0_f64; 9];
    let mut aty = [0.0_f64; 3];
    for (&t, &y) in ts.iter().zip(ys.iter()) {
        if !t.is_finite() || !y.is_finite() {
            return Err("non-finite sample in fit_first_harmonic".to_string());
        }
        let b = [1.0, (omega * t).cos(), (omega * t).sin()];
        for i in 0..3 {
            aty[i] += b[i] * y;
            for j in 0..3 {
                ata[i * 3 + j] += b[i] * b[j];
            }
        }
    }
    let c = solve_small_linear(3, &ata, &aty)?;
    Ok((c[0], c[1], c[2]))
}

// ============================================================================
// Format-v2 Two-Level SDF Brick Bakers (Sphere & Parabolic Wigley)
// ============================================================================

fn pad_linear_1d(v: &[f64], even_low: bool) -> Vec<f64> {
    let n = v.len();
    let mut out = vec![0.0_f64; n + 2];
    if n == 0 {
        return out;
    }
    if n == 1 {
        out.fill(v[0]);
        return out;
    }
    out[1..=n].copy_from_slice(v);
    out[0] = if even_low { v[1] } else { 2.0 * v[0] - v[1] };
    out[n + 1] = 2.0 * v[n - 1] - v[n - 2];
    out
}

/// Variation-diminishing C1 quadratic B-spline padding (`coeffs = values`, exact mirror ghost
/// on `sym_axis`, linear extrapolation ghosts on outer faces), matching `sdf_brick_py.pad_3d_quadratic_linear`.
fn pad_3d_quadratic_linear(vals: &[f64], dims: [usize; 3], sym_axis: i32) -> Vec<f64> {
    let [nx, ny, nz] = dims;
    let (px, py, pz) = (nx + 2, ny + 2, nz + 2);
    let mut buf_z = vec![0.0_f64; nx * ny * pz];
    for ix in 0..nx {
        for iy in 0..ny {
            let src = &vals[(ix * ny + iy) * nz..(ix * ny + iy + 1) * nz];
            let p = pad_linear_1d(src, sym_axis == 2);
            buf_z[(ix * ny + iy) * pz..(ix * ny + iy + 1) * pz].copy_from_slice(&p);
        }
    }
    let mut buf_yz = vec![0.0_f64; nx * py * pz];
    let mut col_y = vec![0.0_f64; ny];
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
    let mut out = vec![0.0_f64; px * py * pz];
    let mut col_x = vec![0.0_f64; nx];
    for iy in 0..py {
        for iz in 0..pz {
            for ix in 0..nx {
                col_x[ix] = buf_yz[(ix * py + iy) * pz + iz];
            }
            let p = pad_linear_1d(&col_x, sym_axis == 0);
            for ix in 0..px {
                out[(ix * py + iy) * pz + iz] = p[ix];
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn build_two_level_brick<F: Fn(f64, f64, f64) -> f64>(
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
) -> SdfBrickArtifact {
    let [nx, ny, nz] = fine_dims;
    let [cnx, cny, cnz] = coarse_dims;
    let mut c_vals = vec![0.0_f64; cnx * cny * cnz];
    for ix in 0..cnx {
        let x = coarse_origin[0] + (ix as f64) * coarse_spacing[0];
        for iy in 0..cny {
            let y = coarse_origin[1] + (iy as f64) * coarse_spacing[1];
            for iz in 0..cnz {
                let z = coarse_origin[2] + (iz as f64) * coarse_spacing[2];
                c_vals[(ix * cny + iy) * cnz + iz] = exact_fn(x, y, z);
            }
        }
    }
    let coarse: Vec<f32> = pad_3d_quadratic_linear(&c_vals, coarse_dims, sym_axis)
        .into_iter()
        .map(|v| v as f32)
        .collect();

    let bs = block_size;
    let eb = bs + 2;
    let bdx = nx.div_ceil(bs);
    let bdy = ny.div_ceil(bs);
    let bdz = nz.div_ceil(bs);
    let reach = band + fine_spacing[0].max(fine_spacing[1]).max(fine_spacing[2]);
    let mut slots = vec![-1i32; bdx * bdy * bdz];
    let mut active_list: Vec<(usize, usize, usize)> = Vec::new();
    for bx in 0..bdx {
        for by in 0..bdy {
            for bz in 0..bdz {
                let cnt0 = bs.min(nx - bx * bs);
                let cnt1 = bs.min(ny - by * bs);
                let cnt2 = bs.min(nz - bz * bs);
                let cx = fine_origin[0] + ((bx * bs) as f64 + 0.5 * ((cnt0 - 1) as f64)) * fine_spacing[0];
                let cy = fine_origin[1] + ((by * bs) as f64 + 0.5 * ((cnt1 - 1) as f64)) * fine_spacing[1];
                let cz = fine_origin[2] + ((bz * bs) as f64 + 0.5 * ((cnt2 - 1) as f64)) * fine_spacing[2];
                let rad = 0.5
                    * ((((cnt0 - 1) as f64) * fine_spacing[0]).powi(2)
                        + (((cnt1 - 1) as f64) * fine_spacing[1]).powi(2)
                        + (((cnt2 - 1) as f64) * fine_spacing[2]).powi(2))
                    .sqrt();
                if exact_fn(cx, cy, cz).abs() - rad < reach {
                    slots[(bx * bdy + by) * bdz + bz] = active_list.len() as i32;
                    active_list.push((bx, by, bz));
                }
            }
        }
    }

    let mut f_vals = vec![0.0_f64; nx * ny * nz];
    for ix in 0..nx {
        let x = fine_origin[0] + (ix as f64) * fine_spacing[0];
        for iy in 0..ny {
            let y = fine_origin[1] + (iy as f64) * fine_spacing[1];
            for iz in 0..nz {
                let z = fine_origin[2] + (iz as f64) * fine_spacing[2];
                f_vals[(ix * ny + iy) * nz + iz] = exact_fn(x, y, z);
            }
        }
    }
    let f_pad = pad_3d_quadratic_linear(&f_vals, fine_dims, sym_axis);
    let (py, pz) = (ny + 2, nz + 2);
    let active_blocks = active_list.len();
    let mut pool = vec![0.0_f32; active_blocks * eb * eb * eb];
    for (s, (bx, by, bz)) in active_list.into_iter().enumerate() {
        let s_off = s * eb * eb * eb;
        for lx in 0..eb {
            let px = bx * bs + lx;
            if px > nx + 1 {
                continue;
            }
            for ly in 0..eb {
                let py_i = by * bs + ly;
                if py_i > ny + 1 {
                    continue;
                }
                for lz in 0..eb {
                    let pz_i = bz * bs + lz;
                    if pz_i > nz + 1 {
                        continue;
                    }
                    pool[s_off + (lx * eb + ly) * eb + lz] =
                        f_pad[(px * py + py_i) * pz + pz_i] as f32;
                }
            }
        }
    }

    SdfBrickArtifact {
        meta: SdfBrickMeta {
            format_version: 2,
            dims: fine_dims,
            origin: fine_origin,
            spacing: fine_spacing,
            block_size: bs,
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
        coarse,
        slots,
        pool,
    }
}

fn bake_sphere_brick_r(radius: f64, fine_spacing: f64) -> SdfBrickArtifact {
    let pad = (6.0 * fine_spacing).max(0.08);
    let lo = -radius - pad;
    let hi = radius + pad;
    let h_coarse = 4.0 * fine_spacing;
    let nx = ((hi - lo) / fine_spacing).ceil() as usize + 1;
    let ny = (hi / fine_spacing).ceil() as usize + 1;
    let nz = nx;
    let cnx = ((hi - lo) / h_coarse).ceil() as usize + 1;
    let cny = (hi / h_coarse).ceil() as usize + 1;
    let cnz = cnx;

    build_two_level_brick(
        |x, y, z| (x * x + y * y + z * z).sqrt() - radius,
        [nx, ny, nz],
        [lo, 0.0, lo],
        [fine_spacing; 3],
        [cnx, cny, cnz],
        [lo, 0.0, lo],
        [h_coarse; 3],
        4,
        (6.0 * fine_spacing).max(0.04),
        1,
        0.0,
    )
}

fn wigley_exact_sdf(x: f64, y: f64, z: f64, l: f64, b: f64, t: f64, z_deck: f64) -> f64 {
    let half_l = 0.5 * l;
    let half_b = 0.5 * b;
    let ax = x.abs();
    let ay = y.abs();
    let xi = (ax / half_l).min(1.0);
    let zt = (-z / t).clamp(0.0, 1.0);
    let hb = half_b * (1.0 - xi * xi) * (1.0 - zt * zt);
    if ax <= half_l && (-t..=z_deck).contains(&z) {
        let d_side = ay - hb;
        let d_keel = -t - z;
        let d_deck = z - z_deck;
        let dfdx = (2.0 * half_b / half_l) * xi * (1.0 - zt * zt);
        let dfdz = if z < 0.0 {
            -(2.0 * half_b / t) * (1.0 - xi * xi) * zt
        } else {
            0.0
        };
        let gn = (1.0 + dfdx * dfdx + dfdz * dfdz).sqrt();
        let sd_side = d_side / gn;
        if sd_side <= 0.0 && d_keel <= 0.0 && d_deck <= 0.0 {
            return sd_side.max(d_keel).max(d_deck);
        }
        let dx_out = (ax - half_l).max(0.0);
        let dz_out = d_keel.max(d_deck).max(0.0);
        let ds_out = sd_side.max(0.0);
        return (ds_out * ds_out + dx_out * dx_out + dz_out * dz_out).sqrt();
    }
    let cx = x.clamp(-half_l, half_l);
    let cz = z.clamp(-t, z_deck);
    let cxi = cx.abs() / half_l;
    let czt = (-cz / t).clamp(0.0, 1.0);
    let chb = half_b * (1.0 - cxi * cxi) * (1.0 - czt * czt);
    let cy = ay.min(chb);
    ((x - cx).powi(2) + (ay - cy).powi(2) + (z - cz).powi(2)).sqrt()
}

fn bake_wigley_custom_brick(
    l: f64,
    b: f64,
    t: f64,
    fine_spacing: f64,
    z_deck: f64,
) -> SdfBrickArtifact {
    let half_l = 0.5 * l;
    let half_b = 0.5 * b;
    let pad = (6.0 * fine_spacing).max(0.06);
    let (x0, x1) = (-half_l - pad, half_l + pad);
    let (y0, y1) = (0.0, half_b + pad);
    let (z0, z1) = (-t - pad, z_deck + pad);
    let h_coarse = 4.0 * fine_spacing;
    let nx = ((x1 - x0) / fine_spacing).ceil() as usize + 1;
    let ny = ((y1 - y0) / fine_spacing).ceil() as usize + 1;
    let nz = ((z1 - z0) / fine_spacing).ceil() as usize + 1;
    let cnx = ((x1 - x0) / h_coarse).ceil() as usize + 1;
    let cny = ((y1 - y0) / h_coarse).ceil() as usize + 1;
    let cnz = ((z1 - z0) / h_coarse).ceil() as usize + 1;

    build_two_level_brick(
        |x, y, z| wigley_exact_sdf(x, y, z, l, b, t, z_deck),
        [nx, ny, nz],
        [x0, y0, z0],
        [fine_spacing; 3],
        [cnx, cny, cnz],
        [x0, y0, z0],
        [h_coarse; 3],
        4,
        (6.0 * fine_spacing).max(0.03),
        1,
        0.0,
    )
}

// ============================================================================
// Generated Struct Conversion Helpers
// ============================================================================

fn hw_dims_tup(nx: usize, ny: usize, nz: usize) -> hw::Tuple2 {
    hw::Tuple2 {
        _1: nx as i32,
        _2: hw::Tuple2_2 {
            _1: ny as i32,
            _2: nz as i32,
        },
    }
}

fn rk4_dims_tup(nx: usize, ny: usize, nz: usize) -> rk4::Tuple2_2 {
    rk4::Tuple2_2 {
        _1: nx as i32,
        _2: rk4::Tuple2 {
            _1: ny as i32,
            _2: nz as i32,
        },
    }
}

fn cpl_dims_tup(nx: usize, ny: usize, nz: usize) -> cpl::Tuple2 {
    cpl::Tuple2 {
        _1: nx as i32,
        _2: cpl::Tuple2_2 {
            _1: ny as i32,
            _2: nz as i32,
        },
    }
}

fn hw_v3(v: [f64; 3]) -> hw::Vec3 {
    hw::Vec3 {
        x: v[0] as f32,
        y: v[1] as f32,
        z: v[2] as f32,
    }
}

fn rk4_v3(v: [f64; 3]) -> rk4::Vec3 {
    rk4::Vec3 {
        x: v[0] as f32,
        y: v[1] as f32,
        z: v[2] as f32,
    }
}

fn cpl_v3(v: [f64; 3]) -> cpl::Vec3 {
    cpl::Vec3 {
        x: v[0] as f32,
        y: v[1] as f32,
        z: v[2] as f32,
    }
}

fn hw_pose(cg: [f64; 3], pivot: [f64; 3], q: [f64; 4]) -> hw::SdfPose_lay_F32 {
    hw::SdfPose_lay_F32 {
        cg: hw_v3(cg),
        pivot: hw_v3(pivot),
        quat: hw::Quat2x2 {
            wx: hw::Complex {
                re: q[0] as f32,
                im: q[1] as f32,
            },
            yz: hw::Complex {
                re: q[2] as f32,
                im: q[3] as f32,
            },
        },
        demihullOffset: 0.0,
    }
}

fn rk4_pose(cg: [f64; 3], pivot: [f64; 3], q: [f64; 4]) -> rk4::SdfPose_lay_F32 {
    rk4::SdfPose_lay_F32 {
        cg: rk4_v3(cg),
        pivot: rk4_v3(pivot),
        quat: rk4::Quat2x2 {
            wx: rk4::Complex {
                re: q[0] as f32,
                im: q[1] as f32,
            },
            yz: rk4::Complex {
                re: q[2] as f32,
                im: q[3] as f32,
            },
        },
        demihullOffset: 0.0,
    }
}

fn unpack_cutcell_for_solve(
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

fn cutcell_hw_to_rk4(src: &[hw::HwCutCellData_lay_F32]) -> Vec<rk4::HwCutCellData_lay_F32> {
    src.iter()
        .map(|c| rk4::HwCutCellData_lay_F32 {
            cx: rk4::Complex {
                re: c.cx.re,
                im: c.cx.im,
            },
            cy: rk4::Complex {
                re: c.cy.re,
                im: c.cy.im,
            },
            cz: rk4::Complex {
                re: c.cz.re,
                im: c.cz.im,
            },
            cXs: c.cXs,
            cYs: c.cYs,
            dex: c.dex,
            act: c.act,
            phiSdf: c.phiSdf,
            hullS: rk4::Vec3 {
                x: c.hullS.x,
                y: c.hullS.y,
                z: c.hullS.z,
            },
            hullXB: rk4::Vec3 {
                x: c.hullXB.x,
                y: c.hullXB.y,
                z: c.hullXB.z,
            },
            hullNB: rk4::Vec3 {
                x: c.hullNB.x,
                y: c.hullNB.y,
                z: c.hullNB.z,
            },
        })
        .collect()
}

fn cutcell_hw_to_cpl(src: &[hw::HwCutCellData_lay_F32]) -> Vec<cpl::HwCutCellData_lay_F32> {
    src.iter()
        .map(|c| cpl::HwCutCellData_lay_F32 {
            cx: cpl::Complex {
                re: c.cx.re,
                im: c.cx.im,
            },
            cy: cpl::Complex {
                re: c.cy.re,
                im: c.cy.im,
            },
            cz: cpl::Complex {
                re: c.cz.re,
                im: c.cz.im,
            },
            cXs: c.cXs,
            cYs: c.cYs,
            dex: c.dex,
            act: c.act,
            phiSdf: c.phiSdf,
            hullS: cpl::Vec3 {
                x: c.hullS.x,
                y: c.hullS.y,
                z: c.hullS.z,
            },
            hullXB: cpl::Vec3 {
                x: c.hullXB.x,
                y: c.hullXB.y,
                z: c.hullXB.z,
            },
            hullNB: cpl::Vec3 {
                x: c.hullNB.x,
                y: c.hullNB.y,
                z: c.hullNB.z,
            },
        })
        .collect()
}

fn mg_level_dims(nx: usize, ny: usize, nz: usize) -> [[usize; 3]; 5] {
    let mut d = [[nx, ny, nz]; 5];
    for k in 1..5 {
        let [px, py, pz] = d[k - 1];
        d[k] = [px.div_ceil(2), py.div_ceil(2), pz.div_ceil(2)];
    }
    d
}

// ============================================================================
// Persistent 10-Kernel Coupled 6-DOF Cut-Cell RK4 Simulator
// ============================================================================

struct CoupledKernels {
    hw_k: hw::HullwaveKernels,
    rk4_k: rk4::HullwaveRk4Kernels,
    cpl_k: cpl::HullwaveCoupledKernels,
}

impl CoupledKernels {
    fn new(rt: &Runtime) -> Result<Self, String> {
        Ok(Self {
            hw_k: hw::HullwaveKernels::new(rt).map_err(|e| e.to_string())?,
            rk4_k: rk4::HullwaveRk4Kernels::new(rt).map_err(|e| e.to_string())?,
            cpl_k: cpl::HullwaveCoupledKernels::new(rt).map_err(|e| e.to_string())?,
        })
    }

    fn runtime(&self) -> &Runtime {
        self.hw_k.runtime()
    }
}

struct CoupledSimParams {
    h: f64,
    grav: f64,
    rho: f64,
    upwind: f64,
    rtol: f64,
    max_it: i32,
    use_cross: i32,
    mass: f64,
    i_b: [f64; 9],
    pivot: [f64; 3],
    dof_mode: [DofMode; 6],
    x_g0: [f64; 3],
    q0: [f64; 4],
}

#[derive(Clone, Debug)]
struct WaveConfig {
    amp: f64,
    k: f64,
    omega: f64,
    beta: f64,
    phase: f64,
    t_wave: f64,
    fade_dur: f64,
}

impl Default for WaveConfig {
    fn default() -> Self {
        Self {
            amp: 0.0,
            k: 1.0,
            omega: 1.0,
            beta: PI,
            phase: 0.0,
            t_wave: 0.0,
            fade_dur: 0.0,
        }
    }
}

struct CoupledCutCellSim<'a> {
    k: &'a CoupledKernels,
    nx: usize,
    ny: usize,
    nz: usize,
    nf: usize,
    mg_dims: [[usize; 3]; 5],
    wsig: [f32; 5],
    x_f64: Vec<f64>,
    y_f64: Vec<f64>,

    h: f64,
    grav: f64,
    rho: f64,
    upwind: f64,
    rtol: f64,
    max_it: i32,
    use_cross: i32,

    mass: f64,
    i_b: [f64; 9],
    pivot: [f64; 3],
    dof_mode: [DofMode; 6],
    presc_amp: [f64; 6],
    presc_freq: [f64; 6],
    presc_phase: [f64; 6],
    x0: BodyState64,
    state: BodyState64,
    wave: WaveConfig,

    hw_bdims: hw::SdfTwoLevelDims,
    hw_bgeom: hw::SdfTwoLevelGeom_lay_F32,
    rk4_bdims: rk4::SdfTwoLevelDims,
    rk4_bgeom: rk4::SdfTwoLevelGeom_lay_F32,

    bx: Buffer<f32>,
    by: Buffer<f32>,
    bsig: Buffer<f32>,
    bgrid_shape: Buffer<i32>,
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
    bcs: [Buffer<i32>; 4],
    bzero_n: Buffer<f32>,

    // Mutable fields
    eta: Vec<f32>,
    phi_s: Vec<f32>,
    eta0: Vec<f32>,
    phi_s0: Vec<f32>,
    phi: Vec<f32>,
    psi0: Vec<f32>,
    psi: [Vec<f32>; 6],
    last_act: Vec<f32>,

    // Last stage-1 report
    last_f0: [f64; 6],
    last_ftot: [f64; 6],
    last_a_mat: [f64; 36],
    last_acc: [f64; 6],
    last_q_con: [f64; 6],

    // Solver counters
    n_solves: usize,
    n_noconverge: usize,
}

impl<'a> CoupledCutCellSim<'a> {
    fn new(
        k: &'a CoupledKernels,
        x: &[f64],
        y: &[f64],
        sig: &[f64],
        nu: &[f64],
        brick: &SdfBrickArtifact,
        p: CoupledSimParams,
    ) -> Result<Self, String> {
        let rt = k.runtime();
        let (nx, ny, nz) = (x.len(), y.len(), sig.len());
        let n = nx * ny * nz;
        let nf = nx * ny;
        if nu.len() != nf {
            return Err(format!("nu length {} != nx*ny {nf}", nu.len()));
        }
        let mg_dims = mg_level_dims(nx, ny, nz);
        let wsig_f64 = build_wsig(sig)?;
        let (sx_idx, sx_d1, sx_d4) = build_hstencil(x);
        let (sy_idx, sy_d1, sy_d4) = build_hstencil(y);

        let flatten_idx = |v: &[[usize; 5]]| -> Vec<i32> {
            v.iter().flat_map(|r| r.iter().map(|&i| i as i32)).collect()
        };
        let flatten_f32 = |v: &[[f64; 5]]| -> Vec<f32> {
            v.iter().flat_map(|r| r.iter().map(|&x| x as f32)).collect()
        };

        let x_f32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
        let y_f32: Vec<f32> = y.iter().map(|&v| v as f32).collect();
        let sig_f32: Vec<f32> = sig.iter().map(|&v| v as f32).collect();
        let nu_f32: Vec<f32> = nu.iter().map(|&v| v as f32).collect();

        let bx = rt.buffer_from_slice(&x_f32).map_err(|e| e.to_string())?;
        let by = rt.buffer_from_slice(&y_f32).map_err(|e| e.to_string())?;
        let bsig = rt.buffer_from_slice(&sig_f32).map_err(|e| e.to_string())?;
        let bgrid_shape = rt.alloc_zeroed::<i32>(n).map_err(|e| e.to_string())?;

        let pool_fallback;
        let pool_slice: &[f32] = if brick.pool.is_empty() {
            let e = brick.meta.block_size.max(4) + 2;
            pool_fallback = vec![0.0_f32; e * e * e];
            &pool_fallback
        } else {
            &brick.pool
        };
        let bpool = rt.buffer_from_slice(pool_slice).map_err(|e| e.to_string())?;
        let bslots = rt.buffer_from_slice(&brick.slots).map_err(|e| e.to_string())?;
        let bcoarse = rt.buffer_from_slice(&brick.coarse).map_err(|e| e.to_string())?;

        let bsx_idx = rt.buffer_from_slice(&flatten_idx(&sx_idx)).map_err(|e| e.to_string())?;
        let bsx_d1 = rt.buffer_from_slice(&flatten_f32(&sx_d1)).map_err(|e| e.to_string())?;
        let bsx_d4 = rt.buffer_from_slice(&flatten_f32(&sx_d4)).map_err(|e| e.to_string())?;
        let bsy_idx = rt.buffer_from_slice(&flatten_idx(&sy_idx)).map_err(|e| e.to_string())?;
        let bsy_d1 = rt.buffer_from_slice(&flatten_f32(&sy_d1)).map_err(|e| e.to_string())?;
        let bsy_d4 = rt.buffer_from_slice(&flatten_f32(&sy_d4)).map_err(|e| e.to_string())?;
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

        let m = &brick.meta;
        let hw_bdims = hw::SdfTwoLevelDims {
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
        let hw_bgeom = hw::SdfTwoLevelGeom_lay_F32 {
            fineOrigin: hw_v3(m.origin),
            fineSpacing: hw_v3(m.spacing),
            coarseOrigin: hw_v3(m.coarse.origin),
            coarseSpacing: hw_v3(m.coarse.spacing),
            symValue: m.sym_value as f32,
        };
        let rk4_bdims = rk4::SdfTwoLevelDims {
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
        let rk4_bgeom = rk4::SdfTwoLevelGeom_lay_F32 {
            fineOrigin: rk4_v3(m.origin),
            fineSpacing: rk4_v3(m.spacing),
            coarseOrigin: rk4_v3(m.coarse.origin),
            coarseSpacing: rk4_v3(m.coarse.spacing),
            symValue: m.sym_value as f32,
        };

        let mut q0 = p.q0;
        quat_normalize(&mut q0);
        let x0 = BodyState64 {
            x_g: p.x_g0,
            q: q0,
            v_g: [0.0; 3],
            omega: [0.0; 3],
        };

        Ok(Self {
            k,
            nx,
            ny,
            nz,
            nf,
            mg_dims,
            wsig: wsig_f64.map(|v| v as f32),
            x_f64: x.to_vec(),
            y_f64: y.to_vec(),
            h: p.h,
            grav: p.grav,
            rho: p.rho,
            upwind: p.upwind,
            rtol: p.rtol,
            max_it: p.max_it,
            use_cross: p.use_cross,
            mass: p.mass,
            i_b: p.i_b,
            pivot: p.pivot,
            dof_mode: p.dof_mode,
            presc_amp: [0.0; 6],
            presc_freq: [0.0; 6],
            presc_phase: [0.0; 6],
            x0,
            state: x0,
            wave: WaveConfig::default(),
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
            eta: vec![0.0_f32; nf],
            phi_s: vec![0.0_f32; nf],
            eta0: vec![0.0_f32; nf],
            phi_s0: vec![0.0_f32; nf],
            phi: vec![0.0_f32; n],
            psi0: vec![0.0_f32; n],
            psi: std::array::from_fn(|_| vec![0.0_f32; n]),
            last_act: vec![0.0_f32; n],
            last_f0: [0.0; 6],
            last_ftot: [0.0; 6],
            last_a_mat: [0.0; 36],
            last_acc: [0.0; 6],
            last_q_con: [0.0; 6],
            n_solves: 0,
            n_noconverge: 0,
        })
    }

    fn set_wave(&mut self, wave: WaveConfig) {
        self.wave = wave;
    }

    fn set_prescribed(&mut self, amp: [f64; 6], freq: [f64; 6], phase: [f64; 6]) {
        self.presc_amp = amp;
        self.presc_freq = freq;
        self.presc_phase = phase;
    }

    fn set_state(
        &mut self,
        eta: &[f32],
        phi_s: &[f32],
        x_g: [f64; 3],
        q: [f64; 4],
        v_g: [f64; 3],
        omega: [f64; 3],
    ) {
        self.eta.copy_from_slice(eta);
        self.phi_s.copy_from_slice(phi_s);
        let mut qn = q;
        quat_normalize(&mut qn);
        self.state = BodyState64 {
            x_g,
            q: qn,
            v_g,
            omega,
        };
        self.phi.fill(0.0);
        self.psi0.fill(0.0);
        for p in &mut self.psi {
            p.fill(0.0);
        }
    }

    fn eval_airy_target(&self, t: f64, s_frame: f64) -> (Vec<f32>, Vec<f32>) {
        let mut e_t = vec![0.0_f32; self.nf];
        let mut p_t = vec![0.0_f32; self.nf];
        if self.wave.amp <= 0.0 || t < self.wave.t_wave {
            return (e_t, p_t);
        }
        let a = self.wave.amp;
        let k = self.wave.k;
        let w0 = self.wave.omega;
        let kx = k * self.wave.beta.cos();
        let ky = k * self.wave.beta.sin();
        let e2kh = (-2.0 * k * self.h).exp();
        let inv_den = 1.0 / (1.0 + e2kh);
        let ga_w = self.grav * a / w0;
        for ix in 0..self.nx {
            let x = self.x_f64[ix];
            for iy in 0..self.ny {
                let y = self.y_f64[iy];
                let th = kx * (x + s_frame) + ky * y - w0 * t + self.wave.phase;
                let eta = a * th.cos();
                let cosh_r = (k * eta).exp() * (1.0 + (-2.0 * k * (eta + self.h)).exp()) * inv_den;
                let ij = ix * self.ny + iy;
                e_t[ij] = eta as f32;
                p_t[ij] = (ga_w * cosh_r * th.sin()) as f32;
            }
        }
        (e_t, p_t)
    }

    fn superpose_wave(&mut self, t: f64, s_frame: f64) {
        if self.wave.amp <= 0.0 {
            return;
        }
        let (e_t, p_t) = self.eval_airy_target(t, s_frame);
        for i in 0..self.nf {
            self.eta[i] += e_t[i];
            self.phi_s[i] += p_t[i];
        }
        for i in 0..3 {
            if self.dof_mode[i] == DofMode::Free {
                self.state.v_g[i] = 0.0;
            }
            if self.dof_mode[i + 3] == DofMode::Free {
                self.state.omega[i] = 0.0;
            }
        }
    }

    fn wave_transparency(&self, t: f64) -> f64 {
        if self.wave.amp <= 0.0 || t < self.wave.t_wave || self.wave.fade_dur <= 0.0 {
            return 0.0;
        }
        1.0 - smooth_fade((t - self.wave.t_wave) / self.wave.fade_dur)
    }

    fn is_held(&self, t: f64) -> bool {
        self.wave.amp > 0.0
            && self.wave.fade_dur > 0.0
            && t >= self.wave.t_wave
            && t < self.wave.t_wave + self.wave.fade_dur
    }

    fn apply_known_dofs(&self, in_s: &BodyState64, t: f64) -> (BodyState64, [f64; 6]) {
        let mut out_s = *in_s;
        let mut ak = [0.0_f64; 6];
        let mut d_presc = [0.0_f64; 6];
        let mut v_presc = [0.0_f64; 6];
        let mut a_presc = [0.0_f64; 6];
        for j in 0..6 {
            if self.dof_mode[j] == DofMode::Prescribed {
                let a = self.presc_amp[j];
                let w = self.presc_freq[j];
                let ph = self.presc_phase[j];
                let (s, co) = (w * t + ph).sin_cos();
                d_presc[j] = a * s;
                v_presc[j] = a * w * co;
                a_presc[j] = -a * w * w * s;
            }
        }
        for i in 0..3 {
            match self.dof_mode[i] {
                DofMode::Fixed => {
                    out_s.x_g[i] = self.x0.x_g[i];
                    out_s.v_g[i] = 0.0;
                }
                DofMode::Prescribed => {
                    out_s.x_g[i] = self.x0.x_g[i] + d_presc[i];
                    out_s.v_g[i] = v_presc[i];
                    ak[i] = a_presc[i];
                }
                DofMode::Free => {}
            }
        }
        let mut any_rot_free = false;
        for i in 0..3 {
            match self.dof_mode[i + 3] {
                DofMode::Free => any_rot_free = true,
                DofMode::Fixed => out_s.omega[i] = 0.0,
                DofMode::Prescribed => {
                    out_s.omega[i] = v_presc[i + 3];
                    ak[i + 3] = a_presc[i + 3];
                }
            }
        }
        if !any_rot_free {
            let th = [
                if self.dof_mode[3] == DofMode::Prescribed { d_presc[3] } else { 0.0 },
                if self.dof_mode[4] == DofMode::Prescribed { d_presc[4] } else { 0.0 },
                if self.dof_mode[5] == DofMode::Prescribed { d_presc[5] } else { 0.0 },
            ];
            let dq = quat_from_rotvec(th);
            out_s.q = quat_mul(dq, self.x0.q);
            quat_normalize(&mut out_s.q);
        }
        (out_s, ak)
    }

    fn solve_motion_6dof(
        &self,
        s: &BodyState64,
        a_mat: &[f64; 36],
        f0: &[f64; 6],
        u_dot: f64,
        ak: &[f64; 6],
        held: bool,
    ) -> Result<([f64; 6], [f64; 6]), String> {
        let r_rot = quat_rotmat(s.q);
        let mut ri = [0.0_f64; 9];
        let mut i_g = [0.0_f64; 9];
        for i in 0..3 {
            for j in 0..3 {
                for k in 0..3 {
                    ri[i * 3 + j] += r_rot[i * 3 + k] * self.i_b[k * 3 + j];
                }
            }
        }
        for i in 0..3 {
            for j in 0..3 {
                for k in 0..3 {
                    i_g[i * 3 + j] += ri[i * 3 + k] * r_rot[j * 3 + k];
                }
            }
        }

        let mut s_mat = *a_mat;
        s_mat[0] += self.mass;
        s_mat[7] += self.mass;
        s_mat[14] += self.mass;
        for i in 0..3 {
            for j in 0..3 {
                s_mat[(i + 3) * 6 + (j + 3)] += i_g[i * 3 + j];
            }
        }

        let mut iw = [0.0_f64; 3];
        for i in 0..3 {
            for j in 0..3 {
                iw[i] += i_g[i * 3 + j] * s.omega[j];
            }
        }
        let b = [
            self.mass * u_dot,
            0.0,
            0.0,
            s.omega[1] * iw[2] - s.omega[2] * iw[1],
            s.omega[2] * iw[0] - s.omega[0] * iw[2],
            s.omega[0] * iw[1] - s.omega[1] * iw[0],
        ];

        let mut r_rhs = [0.0_f64; 6];
        for i in 0..6 {
            let fg = if i == 2 { -self.mass * self.grav } else { 0.0 };
            r_rhs[i] = f0[i] + fg - b[i];
        }

        let mut fr = Vec::with_capacity(6);
        let mut kn = Vec::with_capacity(6);
        for j in 0..6 {
            if self.dof_mode[j] == DofMode::Free {
                fr.push(j);
            } else {
                kn.push(j);
            }
        }

        let mut a_out = [0.0_f64; 6];
        for &j in &kn {
            a_out[j] = if self.dof_mode[j] == DofMode::Prescribed {
                ak[j]
            } else {
                0.0
            };
        }

        if !fr.is_empty() && !held {
            let nfr = fr.len();
            let mut sff = vec![0.0_f64; nfr * nfr];
            let mut rhs = vec![0.0_f64; nfr];
            for (ii, &fi) in fr.iter().enumerate() {
                let mut rv = r_rhs[fi];
                for &kj in &kn {
                    rv -= s_mat[fi * 6 + kj] * a_out[kj];
                }
                rhs[ii] = rv;
                for (jj, &fj) in fr.iter().enumerate() {
                    sff[ii * nfr + jj] = s_mat[fi * 6 + fj];
                }
            }
            let af = solve_small_linear(nfr, &sff, &rhs)?;
            for (ii, &fi) in fr.iter().enumerate() {
                a_out[fi] = af[ii];
            }
        }

        let mut q_out = [0.0_f64; 6];
        for &i in &kn {
            let mut sa = 0.0;
            for j in 0..6 {
                sa += s_mat[i * 6 + j] * a_out[j];
            }
            q_out[i] = sa - r_rhs[i];
        }
        Ok((a_out, q_out))
    }

    fn run_pcg_solve(
        &mut self,
        bop: &Buffer<hw::HwCutCellOp_lay_F32>,
        mgs: &[Buffer<hw::HwMgCell_lay_F32>],
        brhs: &Buffer<f32>,
        warm: &[f32],
    ) -> Result<Vec<f32>, String> {
        let rt = self.k.runtime();
        let dims_hw = hw_dims_tup(self.nx, self.ny, self.nz);
        let bx0 = rt.buffer_from_slice(warm).map_err(|e| e.to_string())?;
        let check_finite = |sol: Vec<f32>| -> Result<Vec<f32>, String> {
            if sol.iter().all(|v| v.is_finite()) {
                Ok(sol)
            } else {
                Err("hw1_cutcell_solve_f32 returned non-finite solution".to_string())
            }
        };
        self.n_solves += 1;
        match self.k.hw_k.hw1_cutcell_solve_f32(
            bop,
            &mgs[0],
            &mgs[1],
            &mgs[2],
            &mgs[3],
            brhs,
            &bx0,
            dims_hw,
            self.use_cross,
            self.rtol,
            self.max_it,
        ) {
            Ok(bsol) => check_finite(bsol.to_vec()),
            Err(LamError::KernelFault { bits, .. }) if bits.0 == FaultBits::NOCONVERGE => {
                self.n_noconverge += 1;
                let retries: [(&Buffer<f32>, f64); 4] = [
                    (&bx0, self.rtol.max(2.0e-6)),
                    (&self.bzero_n, self.rtol.max(2.0e-6)),
                    (&self.bzero_n, self.rtol.max(2.0e-5)),
                    (&self.bzero_n, self.rtol.max(1.0e-4)),
                ];
                for &(init_buf, ftol) in &retries {
                    self.n_solves += 1;
                    match self.k.hw_k.hw1_cutcell_solve_f32(
                        bop,
                        &mgs[0],
                        &mgs[1],
                        &mgs[2],
                        &mgs[3],
                        brhs,
                        init_buf,
                        dims_hw,
                        self.use_cross,
                        ftol,
                        self.max_it * 3,
                    ) {
                        Ok(bsol) => return check_finite(bsol.to_vec()),
                        Err(LamError::KernelFault { bits, .. })
                            if bits.0 == FaultBits::NOCONVERGE =>
                        {
                            continue;
                        }
                        Err(e) => return Err(format!("hw1_cutcell_solve_f32 retry failed: {e}")),
                    }
                }
                Err("hw1_cutcell_solve_f32 did not converge even after NOCONVERGE retry".to_string())
            }
            Err(e) => Err(format!("hw1_cutcell_solve_f32 failed: {e}")),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_coupled_stage(
        &mut self,
        t: f64,
        s_frame: f64,
        u_spd: f64,
        u_dot: f64,
        s_in: &BodyState64,
        save_report: bool,
        save_filled_y0: bool,
    ) -> Result<(Vec<f32>, Vec<f32>, BodyState64), String> {
        let _pool = AutoreleasePool::new();
        let rt = self.k.runtime();

        let (mut s, ak) = self.apply_known_dofs(s_in, t);
        let held = self.is_held(t);
        if held {
            for i in 0..3 {
                if self.dof_mode[i] == DofMode::Free {
                    s.v_g[i] = 0.0;
                }
                if self.dof_mode[i + 3] == DofMode::Free {
                    s.omega[i] = 0.0;
                }
            }
        }

        let (eta_t, phi_t) = self.eval_airy_target(t, s_frame);
        let beta_t = rt.buffer_from_slice(&eta_t).map_err(|e| e.to_string())?;
        let bphi_t = rt.buffer_from_slice(&phi_t).map_err(|e| e.to_string())?;
        let cw = self.wave_transparency(t);

        let p_rk4 = rk4_pose(s.x_g, self.pivot, s.q);
        let p_hw = hw_pose(s.x_g, self.pivot, s.q);

        // 1. Waterplane classify + extend + harmonic fill (2 passes for waterline eta settling)
        let mut bwp_last = None;
        for _ in 0..2 {
            let be = rt.buffer_from_slice(&self.eta).map_err(|e| e.to_string())?;
            let bp = rt.buffer_from_slice(&self.phi_s).map_err(|e| e.to_string())?;
            let bwp = self
                .k
                .rk4_k
                .hw_fs_waterplane_fill_f32(
                    &be,
                    &bp,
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
                    p_rk4,
                    0,
                )
                .map_err(|e| e.to_string())?;
            let wp_vec = bwp.to_vec();
            for i in 0..self.nf {
                self.eta[i] = wp_vec[i].eta;
                self.phi_s[i] = wp_vec[i].phiS;
            }
            bwp_last = Some(bwp);
        }
        let bwp = bwp_last.unwrap();
        if save_filled_y0 {
            self.eta0.copy_from_slice(&self.eta);
            self.phi_s0.copy_from_slice(&self.phi_s);
        }

        let beta = rt.buffer_from_slice(&self.eta).map_err(|e| e.to_string())?;
        let bphi_s = rt.buffer_from_slice(&self.phi_s).map_err(|e| e.to_string())?;

        // 2. Cut-cell assemble (ONCE per stage!)
        let bcut_hw = self
            .k
            .hw_k
            .hw1_cutcell_assemble_f32(
                &self.bx,
                &self.by,
                &self.bsig,
                &beta,
                &self.bgrid_shape,
                self.h as f32,
                hw_dims_tup(self.nx, self.ny, self.nz),
                &self.bpool,
                &self.bslots,
                &self.bcoarse,
                self.hw_bdims,
                self.hw_bgeom,
                p_hw,
            )
            .map_err(|e| e.to_string())?;
        let cut_hw_vec = bcut_hw.to_vec();
        if save_report {
            for (dst, c) in self.last_act.iter_mut().zip(cut_hw_vec.iter()) {
                *dst = c.act;
            }
        }

        // 3. Unpack + 5-level MG coarsen (ONCE per stage!)
        let (op_vec, mg0_vec) = unpack_cutcell_for_solve(&cut_hw_vec);
        let bop = rt.buffer_from_slice(&op_vec).map_err(|e| e.to_string())?;
        let bmg0 = rt.buffer_from_slice(&mg0_vec).map_err(|e| e.to_string())?;
        let mut mgs: Vec<Buffer<hw::HwMgCell_lay_F32>> = Vec::with_capacity(4);
        for lv in 0..4 {
            let [fx, fy, fz] = self.mg_dims[lv];
            let fine_ref = if lv == 0 { &bmg0 } else { &mgs[lv - 1] };
            let next = self
                .k
                .hw_k
                .hw_mg_coarsen_f32(fine_ref, &self.bcs[lv], hw_dims_tup(fx, fy, fz))
                .map_err(|e| e.to_string())?;
            mgs.push(next);
        }

        let cut_rk4_vec = cutcell_hw_to_rk4(&cut_hw_vec);
        let cut_cpl_vec = cutcell_hw_to_cpl(&cut_hw_vec);
        let bcut_rk4 = rt.buffer_from_slice(&cut_rk4_vec).map_err(|e| e.to_string())?;
        let bcut_cpl = rt.buffer_from_slice(&cut_cpl_vec).map_err(|e| e.to_string())?;
        let dims_cpl = cpl_dims_tup(self.nx, self.ny, self.nz);
        let dims_rk4 = rk4_dims_tup(self.nx, self.ny, self.nz);
        let u_body = [u_spd + s.v_g[0], s.v_g[1], s.v_g[2]];

        // 4. Velocity potential `phi` RHS (with Airy fade-in) + warm-started PCG solve
        let brhs_phi = self
            .k
            .cpl_k
            .hw1_cutcell_wave_rhs_f32(
                &bcut_cpl,
                &bphi_s,
                cpl_v3(u_body),
                cpl_v3(s.omega),
                cpl_v3(s.x_g),
                self.wave.amp as f32,
                self.wave.k as f32,
                self.wave.omega as f32,
                self.wave.beta as f32,
                self.wave.phase as f32,
                cw as f32,
                t as f32,
                s_frame as f32,
                self.h as f32,
                self.grav as f32,
                dims_cpl,
                self.use_cross,
            )
            .map_err(|e| e.to_string())?;
        let warm_phi = self.phi.clone();
        let mut phi_sol = self.run_pcg_solve(&bop, &mgs, &brhs_phi, &warm_phi)?;
        for ix in 0..self.nx {
            for iy in 0..self.ny {
                let ij = ix * self.ny + iy;
                phi_sol[ij * self.nz + (self.nz - 1)] = self.phi_s[ij];
            }
        }
        self.phi = phi_sol;
        let bphi = rt.buffer_from_slice(&self.phi).map_err(|e| e.to_string())?;

        // 5. Modal potentials `psi_j` + added-mass columns `A[:, j]` for every active DOF
        let mut a_mat = [0.0_f64; 36];
        for j in 0..6 {
            if self.dof_mode[j] == DofMode::Fixed {
                continue;
            }
            let brhs_m = self
                .k
                .cpl_k
                .hw1_cutcell_modal_rhs_f32(&bcut_cpl, cpl_v3(s.x_g), j as i32)
                .map_err(|e| e.to_string())?;
            let warm_j = self.psi[j].clone();
            let mut psi_j = self.run_pcg_solve(&bop, &mgs, &brhs_m, &warm_j)?;
            for ix in 0..self.nx {
                for iy in 0..self.ny {
                    let ij = ix * self.ny + iy;
                    psi_j[ij * self.nz + (self.nz - 1)] = 0.0;
                }
            }
            self.psi[j] = psi_j;
            let bpsi_j = rt.buffer_from_slice(&self.psi[j]).map_err(|e| e.to_string())?;
            let wr = self
                .k
                .cpl_k
                .hw1_cutcell_modal_wrench_f32(
                    &bpsi_j,
                    &bcut_cpl,
                    self.rho as f32,
                    cpl_v3(s.x_g),
                    dims_cpl,
                )
                .map_err(|e| e.to_string())?;
            let col_j = [
                wr.force.x as f64,
                wr.force.y as f64,
                wr.force.z as f64,
                wr.moment.x as f64,
                wr.moment.y as f64,
                wr.moment.z as f64,
            ];
            for i in 0..6 {
                a_mat[i * 6 + j] = col_j[i];
            }
        }

        // 6. Free-surface Zakharov RHS
        let bfs_out = self
            .k
            .rk4_k
            .hw_fs_rhs_f32(
                &bphi,
                &bcut_rk4,
                &bwp,
                &self.bnu,
                &beta_t,
                &bphi_t,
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
                self.h as f32,
                self.grav as f32,
                u_spd as f32,
                self.upwind as f32,
                dims_rk4,
            )
            .map_err(|e| e.to_string())?;
        let fs_vec = bfs_out.to_vec();
        let mut k_eta = vec![0.0_f32; self.nf];
        let mut k_phi_s = vec![0.0_f32; self.nf];
        for i in 0..self.nf {
            k_eta[i] = fs_vec[i].x;
            k_phi_s[i] = fs_vec[i].y;
        }

        // 7. Acceleration potential `psi_0` RHS + warm-started PCG solve
        let fs_cpl: Vec<cpl::Vec3> = fs_vec
            .iter()
            .map(|v| cpl::Vec3 {
                x: v.x,
                y: v.y,
                z: v.z,
            })
            .collect();
        let bfs_cpl = rt.buffer_from_slice(&fs_cpl).map_err(|e| e.to_string())?;
        let brhs_p0 = self
            .k
            .cpl_k
            .hw1_cutcell_psi0_rhs_f32(
                &bphi,
                &bcut_cpl,
                &bfs_cpl,
                &bphi_s,
                &beta,
                &self.bx,
                &self.by,
                &self.bsig,
                self.h as f32,
                u_spd as f32,
                u_dot as f32,
                cpl_v3(s.v_g),
                cpl_v3(s.omega),
                cpl_v3(s.x_g),
                dims_cpl,
                self.use_cross,
            )
            .map_err(|e| e.to_string())?;
        let warm_p0 = self.psi0.clone();
        let mut psi0_sol = self.run_pcg_solve(&bop, &mgs, &brhs_p0, &warm_p0)?;
        for ix in 0..self.nx {
            for iy in 0..self.ny {
                let ij = ix * self.ny + iy;
                let psi0_d = fs_vec[ij].y - fs_vec[ij].z * fs_vec[ij].x;
                let top_idx = ij * self.nz + (self.nz - 1);
                if self.nz >= 2 && cut_hw_vec[top_idx - 1].act > 0.5 {
                    psi0_sol[top_idx] = 0.75 * psi0_d + 0.25 * psi0_sol[top_idx - 1];
                } else {
                    psi0_sol[top_idx] = psi0_d;
                }
            }
        }
        self.psi0 = psi0_sol;
        let bpsi0 = rt.buffer_from_slice(&self.psi0).map_err(|e| e.to_string())?;

        // 8. Acceleration-independent force F0 via `hw1_cutcell_forces_f32`
        let fb = self
            .k
            .rk4_k
            .hw1_cutcell_forces_f32(
                &bphi,
                &bpsi0,
                &bcut_rk4,
                &bphi_s,
                &beta,
                &self.bx,
                &self.by,
                &self.bsig,
                self.h as f32,
                self.rho as f32,
                self.grav as f32,
                u_spd as f32,
                rk4_v3(u_body),
                rk4_v3(s.omega),
                rk4_v3(s.x_g),
                dims_rk4,
            )
            .map_err(|e| e.to_string())?;
        let f0 = [
            fb.force.x as f64,
            fb.force.y as f64,
            fb.force.z as f64,
            fb.moment.x as f64,
            fb.moment.y as f64,
            fb.moment.z as f64,
        ];
        if !f0.iter().all(|v| v.is_finite()) || !a_mat.iter().all(|v| v.is_finite()) {
            return Err(format!("non-finite F0 or added-mass matrix at t={t:.4}"));
        }

        let (a_acc, q_con) = self.solve_motion_6dof(&s, &a_mat, &f0, u_dot, &ak, held)?;
        let dy_body = BodyState64 {
            x_g: s.v_g,
            q: quat_deriv(s.q, s.omega),
            v_g: [a_acc[0], a_acc[1], a_acc[2]],
            omega: [a_acc[3], a_acc[4], a_acc[5]],
        };

        if save_report {
            self.last_f0 = f0;
            self.last_a_mat = a_mat;
            self.last_acc = a_acc;
            self.last_q_con = q_con;
            for i in 0..6 {
                let mut aa = 0.0;
                for j in 0..6 {
                    aa += a_mat[i * 6 + j] * a_acc[j];
                }
                self.last_ftot[i] = f0[i] - aa;
            }
        }
        Ok((k_eta, k_phi_s, dy_body))
    }

    fn eval_stage(&mut self, t: f64, s_frame: f64, u_spd: f64, u_dot: f64) -> Result<(), String> {
        let s0 = self.state;
        let _ = self.eval_coupled_stage(t, s_frame, u_spd, u_dot, &s0, true, false)?;
        Ok(())
    }

    fn stage_body(y0: &BodyState64, c_wt: f64, k: &BodyState64) -> BodyState64 {
        let mut out = *y0;
        for i in 0..3 {
            out.x_g[i] += c_wt * k.x_g[i];
            out.v_g[i] += c_wt * k.v_g[i];
            out.omega[i] += c_wt * k.omega[i];
        }
        for i in 0..4 {
            out.q[i] += c_wt * k.q[i];
        }
        quat_normalize(&mut out.q);
        out
    }

    fn rk4_step(&mut self, t: f64, dt: f64, u_inf: f64, t_ramp: f64) -> Result<(), String> {
        let _pool = AutoreleasePool::new();
        let b0 = self.state;

        // Stage 1 (fills eta/phi_s in place and snapshots into eta0/phi_s0)
        let (u1, ud1, sf1) = speed_ramp(u_inf, t_ramp, t);
        let (ke0, kp0, kb0) = self.eval_coupled_stage(t, sf1, u1, ud1, &b0, true, true)?;

        // Stage 2
        let half_dt = (0.5 * dt) as f32;
        for i in 0..self.nf {
            self.eta[i] = self.eta0[i] + half_dt * ke0[i];
            self.phi_s[i] = self.phi_s0[i] + half_dt * kp0[i];
        }
        let btmp2 = Self::stage_body(&b0, 0.5 * dt, &kb0);
        let (u2, ud2, sf2) = speed_ramp(u_inf, t_ramp, t + 0.5 * dt);
        let (ke1, kp1, kb1) =
            self.eval_coupled_stage(t + 0.5 * dt, sf2, u2, ud2, &btmp2, false, false)?;

        // Stage 3
        for i in 0..self.nf {
            self.eta[i] = self.eta0[i] + half_dt * ke1[i];
            self.phi_s[i] = self.phi_s0[i] + half_dt * kp1[i];
        }
        let btmp3 = Self::stage_body(&b0, 0.5 * dt, &kb1);
        let (ke2, kp2, kb2) =
            self.eval_coupled_stage(t + 0.5 * dt, sf2, u2, ud2, &btmp3, false, false)?;

        // Stage 4
        let dt_f32 = dt as f32;
        for i in 0..self.nf {
            self.eta[i] = self.eta0[i] + dt_f32 * ke2[i];
            self.phi_s[i] = self.phi_s0[i] + dt_f32 * kp2[i];
        }
        let btmp4 = Self::stage_body(&b0, dt, &kb2);
        let (u4, ud4, sf4) = speed_ramp(u_inf, t_ramp, t + dt);
        let (ke3, kp3, kb3) = self.eval_coupled_stage(t + dt, sf4, u4, ud4, &btmp4, false, false)?;

        // Combine
        let c6 = (dt / 6.0) as f32;
        for i in 0..self.nf {
            self.eta[i] = self.eta0[i] + c6 * (ke0[i] + 2.0 * ke1[i] + 2.0 * ke2[i] + ke3[i]);
            self.phi_s[i] =
                self.phi_s0[i] + c6 * (kp0[i] + 2.0 * kp1[i] + 2.0 * kp2[i] + kp3[i]);
        }
        let d6 = dt / 6.0;
        let mut bnew = b0;
        for i in 0..3 {
            bnew.x_g[i] += d6 * (kb0.x_g[i] + 2.0 * kb1.x_g[i] + 2.0 * kb2.x_g[i] + kb3.x_g[i]);
            bnew.v_g[i] += d6 * (kb0.v_g[i] + 2.0 * kb1.v_g[i] + 2.0 * kb2.v_g[i] + kb3.v_g[i]);
            bnew.omega[i] +=
                d6 * (kb0.omega[i] + 2.0 * kb1.omega[i] + 2.0 * kb2.omega[i] + kb3.omega[i]);
        }
        for i in 0..4 {
            bnew.q[i] += d6 * (kb0.q[i] + 2.0 * kb1.q[i] + 2.0 * kb2.q[i] + kb3.q[i]);
        }
        quat_normalize(&mut bnew.q);
        let (s_end, _) = self.apply_known_dofs(&bnew, t + dt);
        self.state = s_end;

        if self.eta.iter().any(|v| !v.is_finite())
            || self.phi_s.iter().any(|v| !v.is_finite())
            || self.state.x_g.iter().any(|v| !v.is_finite())
            || self.state.v_g.iter().any(|v| !v.is_finite())
            || self.state.omega.iter().any(|v| !v.is_finite())
            || self.state.q.iter().any(|v| !v.is_finite())
        {
            return Err(format!("RK4 state diverged to non-finite at t={:.4}", t + dt));
        }
        Ok(())
    }
}

// ============================================================================
// Tests 3.1 - 3.4: Exact HullWave `test_accel.jl` Verification Suite
// ============================================================================

fn run_accel_unit_tests(k: &CoupledKernels) -> Result<(Vec<CheckLine>, Value), String> {
    let mut checks = Vec::new();
    let a_rad = 0.10_f64;
    let f_sub = 0.35_f64;
    let h_tank = 0.80_f64;
    let w_half = 0.60_f64;
    let delta = a_rad / 6.0;
    let vol_ex = (4.0 / 3.0) * PI * a_rad.powi(3);
    let m_add_inf = 0.5 * RHO * vol_ex;

    let s_brick = bake_sphere_brick_r(a_rad, 0.004);
    let xg = stretched_nodes(-w_half, w_half, delta, (-2.0 * a_rad, 2.0 * a_rad), 1.10);
    let yg = stretched_nodes(-w_half, w_half, delta, (-2.0 * a_rad, 2.0 * a_rad), 1.10);
    let nz = (h_tank / delta).round() as usize + 1;
    let sig = linspace(-1.0, 0.0, nz);
    let (nx, ny) = (xg.len(), yg.len());
    let nf = nx * ny;
    let zeros_f64 = vec![0.0_f64; nf];
    let zeros_f32 = vec![0.0_f32; nf];

    // --- Test 3.1: Coupled release of submerged sphere (M/rho*V = 1.5 and 0.2) ---
    let mut release_rows = Vec::new();
    for m_fac in [1.5_f64, 0.2_f64] {
        let mass = m_fac * RHO * vol_ex;
        let i_sph = (2.0 / 5.0) * mass * a_rad * a_rad;
        let i_b = [i_sph, 0.0, 0.0, 0.0, i_sph, 0.0, 0.0, 0.0, i_sph];
        let x_g0 = [0.0, 0.0, -f_sub];
        let mut sim = CoupledCutCellSim::new(
            k,
            &xg,
            &yg,
            &sig,
            &zeros_f64,
            &s_brick,
            CoupledSimParams {
                h: h_tank,
                grav: GRAV,
                rho: RHO,
                upwind: 0.0,
                rtol: 1.0e-7,
                max_it: 40,
                use_cross: 0,
                mass,
                i_b,
                pivot: [0.0; 3],
                dof_mode: [
                    DofMode::Fixed,
                    DofMode::Fixed,
                    DofMode::Free,
                    DofMode::Fixed,
                    DofMode::Fixed,
                    DofMode::Fixed,
                ],
                x_g0,
                q0: [1.0, 0.0, 0.0, 0.0],
            },
        )?;
        sim.set_state(&zeros_f32, &zeros_f32, x_g0, [1.0, 0.0, 0.0, 0.0], [0.0; 3], [0.0; 3]);

        let dt = 0.01_f64;
        let mut t = 0.0_f64;
        let mut zs = Vec::with_capacity(4);
        let mut accs = Vec::with_capacity(4);
        let mut r1: Option<(f64, f64, f64)> = None;
        for _ in 0..4 {
            sim.rk4_step(t, dt, 0.0, 0.0)?;
            t += dt;
            if r1.is_none() {
                r1 = Some((sim.last_a_mat[2 * 6 + 2], sim.last_f0[2], sim.last_acc[2]));
            }
            zs.push(sim.state.x_g[2]);
            accs.push(sim.last_acc[2]);
        }
        let (a33, f03, a3_first) = r1.unwrap();
        let a_th = (f03 - mass * GRAV) / (mass + a33);
        let mut z_err = 0.0_f64;
        let z_ex_last = x_g0[2] + 0.5 * a_th * (4.0 * dt).powi(2);
        let denom_z = (z_ex_last - x_g0[2]).abs();
        for (idx, &z_v) in zs.iter().enumerate() {
            let z_ex = x_g0[2] + 0.5 * a_th * (((idx + 1) as f64) * dt).powi(2);
            z_err = max_or_nan(z_err, (z_v - z_ex).abs());
        }
        z_err /= denom_z;

        let mut a_err = 0.0_f64;
        for &a_v in &accs {
            a_err = max_or_nan(a_err, (a_v - a_th).abs());
        }
        a_err /= a_th.abs();

        let buoy_err = (f03 / (RHO * GRAV * vol_ex) - 1.0).abs();
        let a33_ratio = a33 / m_add_inf;
        let a1_match = (a3_first - a_th).abs();
        let ok = a33_ratio.is_finite()
            && a33_ratio > 0.90
            && a33_ratio < 1.05
            && buoy_err.is_finite()
            && buoy_err < 0.02
            && a1_match.is_finite()
            && a1_match < 1.0e-6 * a_th.abs()
            && z_err.is_finite()
            && z_err < 0.015
            && a_err.is_finite()
            && a_err < 0.015;
        checks.push(CheckLine::check(
            ok,
            format!(
                "3.1 Release M/rhoV={m_fac:.1}: A33/(0.5*rho*V)={a33_ratio:.4}, buoy_err={:.2}%, a3={a3_first:+.4} (th={a_th:+.4}), z_err={:.3}%, a_drift={:.3}%",
                buoy_err * 100.0,
                z_err * 100.0,
                a_err * 100.0,
            ),
        ));
        release_rows.push(json!({
            "m_fac": m_fac,
            "a33_ratio": a33_ratio,
            "buoy_err": buoy_err,
            "a3": a3_first,
            "a_th": a_th,
            "z_err": z_err,
            "a_drift": a_err,
            "passed": ok,
        }));
    }

    // --- Test 3.2: Moving + rotating sphere acceleration potential psi_0 + A symmetry ---
    let mass_neut = RHO * vol_ex;
    let i_sph = (2.0 / 5.0) * mass_neut * a_rad * a_rad;
    let i_b = [i_sph, 0.0, 0.0, 0.0, i_sph, 0.0, 0.0, 0.0, i_sph];
    let x_g0 = [0.0, 0.0, -f_sub];
    let mut sim_m = CoupledCutCellSim::new(
        k,
        &xg,
        &yg,
        &sig,
        &zeros_f64,
        &s_brick,
        CoupledSimParams {
            h: h_tank,
            grav: GRAV,
            rho: RHO,
            upwind: 0.0,
            rtol: 1.0e-7,
            max_it: 40,
            use_cross: 0,
            mass: mass_neut,
            i_b,
            pivot: [0.0; 3],
            dof_mode: [
                DofMode::Free,
                DofMode::Fixed,
                DofMode::Free,
                DofMode::Fixed,
                DofMode::Free,
                DofMode::Fixed,
            ],
            x_g0,
            q0: [1.0, 0.0, 0.0, 0.0],
        },
    )?;
    sim_m.set_state(&zeros_f32, &zeros_f32, x_g0, [1.0, 0.0, 0.0, 0.0], [0.0; 3], [0.0; 3]);
    sim_m.eval_stage(0.0, 0.0, 0.0, 2.0)?;
    let a11 = sim_m.last_a_mat[0];
    let fx_ratio = sim_m.last_f0[0] / (-a11 * 2.0);

    sim_m.set_state(
        &zeros_f32,
        &zeros_f32,
        x_g0,
        [1.0, 0.0, 0.0, 0.0],
        [0.5, 0.0, 0.2],
        [0.0, 0.3, 0.0],
    );
    sim_m.eval_stage(0.0, 0.0, 0.5, 1.0)?;
    let a13_sym = (sim_m.last_a_mat[2] - sim_m.last_a_mat[2 * 6]).abs() / a11.abs().max(1.0e-12);
    let mv_f0_ok = sim_m.last_f0.iter().all(|v| v.is_finite());
    let ok_32 = a11.is_finite()
        && a11 > 0.0
        && fx_ratio.is_finite()
        && (fx_ratio - 1.0).abs() < 0.01
        && a13_sym.is_finite()
        && a13_sym < 1.0e-3
        && mv_f0_ok;
    checks.push(CheckLine::check(
        ok_32,
        format!(
            "3.2 Accel psi_0 + A sym: A11/(0.5*rho*V)={:.4}, F0_x/(-A11*Udot)={fx_ratio:.5}, |A13-A31|/A11={a13_sym:.2e}, moving F0=({:+.3}, {:+.3}) N",
            a11 / m_add_inf,
            sim_m.last_f0[0],
            sim_m.last_f0[2],
        ),
    ));

    // --- Test 3.3: Hull fade-in transparency in Airy wave ---
    let k_w = 2.0 * PI / w_half;
    let w0_w = (GRAV * k_w * (k_w * h_tank).tanh()).sqrt();
    let a_w = 0.005_f64;
    let eps_w = 0.5 * PI;
    let x_u = linspace(-w_half, w_half, 73);
    let y_u = linspace(-w_half, w_half, 73);
    let sig_u = linspace(-1.0, 0.0, 49);
    let (nxu, nyu, nzu) = (x_u.len(), y_u.len(), sig_u.len());
    let nfu = nxu * nyu;
    let zeros_u64 = vec![0.0_f64; nfu];
    let zeros_u32 = vec![0.0_f32; nfu];
    let x_g_w = [0.0, 0.0, -0.30];

    let run_fade_case = |fade_dur: f64| -> Result<(f64, f64), String> {
        let mut sim_w = CoupledCutCellSim::new(
            k,
            &x_u,
            &y_u,
            &sig_u,
            &zeros_u64,
            &s_brick,
            CoupledSimParams {
                h: h_tank,
                grav: GRAV,
                rho: RHO,
                upwind: 0.0,
                rtol: 1.0e-7,
                max_it: 40,
                use_cross: 1,
                mass: mass_neut,
                i_b,
                pivot: [0.0; 3],
                dof_mode: [
                    DofMode::Fixed,
                    DofMode::Fixed,
                    DofMode::Free,
                    DofMode::Fixed,
                    DofMode::Fixed,
                    DofMode::Fixed,
                ],
                x_g0: x_g_w,
                q0: [1.0, 0.0, 0.0, 0.0],
            },
        )?;
        sim_w.set_wave(WaveConfig {
            amp: a_w,
            k: k_w,
            omega: w0_w,
            beta: PI,
            phase: eps_w,
            t_wave: 0.0,
            fade_dur,
        });
        sim_w.set_state(
            &zeros_u32,
            &zeros_u32,
            x_g_w,
            [1.0, 0.0, 0.0, 0.0],
            [0.0; 3],
            [0.0; 3],
        );
        sim_w.superpose_wave(0.0, 0.0);
        sim_w.eval_stage(0.0, 0.0, 0.0, 0.0)?;

        let mut max_err = 0.0_f64;
        let mut n_mask = 0usize;
        let inv_den = 1.0 / (1.0 + (-2.0 * k_w * h_tank).exp());
        let ga_w = GRAV * a_w / w0_w;
        for ix in 0..nxu {
            let xv = x_u[ix];
            let phase = -k_w * xv + eps_w;
            let sp = phase.sin();
            for iy in 0..nyu {
                let yv = y_u[iy];
                let ij = ix * nyu + iy;
                let eta_ij = sim_w.eta[ij] as f64;
                for iz in 0..nzu {
                    let idx = ij * nzu + iz;
                    if sim_w.last_act[idx] <= 0.5 {
                        continue;
                    }
                    let zv = -h_tank + (sig_u[iz] + 1.0) * (eta_ij + h_tank);
                    let dist = ((xv - x_g_w[0]).powi(2)
                        + (yv - x_g_w[1]).powi(2)
                        + (zv - x_g_w[2]).powi(2))
                    .sqrt();
                    if dist >= 2.0 * a_rad {
                        continue;
                    }
                    let cosh_r =
                        (k_w * zv).exp() * (1.0 + (-2.0 * k_w * (zv + h_tank)).exp()) * inv_den;
                    let phi_ex = ga_w * cosh_r * sp;
                    let diff = (sim_w.phi[idx] as f64 - phi_ex).abs();
                    max_err = max_or_nan(max_err, diff);
                    n_mask += 1;
                }
            }
        }
        if n_mask == 0 {
            return Err("no active nodes within r < 2*a in Test 3.3".to_string());
        }
        Ok((max_err, sim_w.last_acc[2]))
    };

    let scale_w = (GRAV * a_w / w0_w) * (-k_w * (0.30 - a_rad)).exp();
    let (err_trans, a3_held) = run_fade_case(1.0)?;
    let (err_opaq, _) = run_fade_case(0.0)?;
    let ratio_tr = err_opaq / err_trans.max(1.0e-12);
    let ok_33 = err_trans.is_finite()
        && err_opaq.is_finite()
        && err_trans < 0.06 * scale_w
        && err_opaq > 8.0 * err_trans
        && a3_held == 0.0;
    checks.push(CheckLine::check(
        ok_33,
        format!(
            "3.3 Wave fade-in: transparent err/|Phi_T|={:.4}, opaque err/|Phi_T|={:.4} (ratio={ratio_tr:.1}x), held a3={a3_held:.1e}",
            err_trans / scale_w,
            err_opaq / scale_w,
        ),
    ));

    // --- Test 3.4: Prescribed heave oscillation ---
    let mut sim_p = CoupledCutCellSim::new(
        k,
        &xg,
        &yg,
        &sig,
        &zeros_f64,
        &s_brick,
        CoupledSimParams {
            h: h_tank,
            grav: GRAV,
            rho: RHO,
            upwind: 0.0,
            rtol: 1.0e-7,
            max_it: 40,
            use_cross: 0,
            mass: mass_neut,
            i_b,
            pivot: [0.0; 3],
            dof_mode: [
                DofMode::Fixed,
                DofMode::Fixed,
                DofMode::Prescribed,
                DofMode::Fixed,
                DofMode::Fixed,
                DofMode::Fixed,
            ],
            x_g0,
            q0: [1.0, 0.0, 0.0, 0.0],
        },
    )?;
    let (xi_p, om_p) = (0.01_f64, 8.0_f64);
    sim_p.set_prescribed(
        [0.0, 0.0, xi_p, 0.0, 0.0, 0.0],
        [0.0, 0.0, om_p, 0.0, 0.0, 0.0],
        [0.0; 6],
    );
    sim_p.set_state(&zeros_f32, &zeros_f32, x_g0, [1.0, 0.0, 0.0, 0.0], [0.0; 3], [0.0; 3]);
    let mut t_p = 0.0_f64;
    let dt_p = 0.01_f64;
    let mut max_q3_err = 0.0_f64;
    for _ in 0..3 {
        sim_p.rk4_step(t_p, dt_p, 0.0, 0.0)?;
        let q3_ex =
            (mass_neut + sim_p.last_a_mat[2 * 6 + 2]) * sim_p.last_acc[2] - (sim_p.last_f0[2] - mass_neut * GRAV);
        max_q3_err = max_or_nan(max_q3_err, (sim_p.last_q_con[2] - q3_ex).abs());
        t_p += dt_p;
    }
    let z_err_p = (sim_p.state.x_g[2] - (x_g0[2] + xi_p * (om_p * t_p).sin())).abs();
    let eta_rad = sim_p
        .eta
        .iter()
        .fold(0.0_f64, |acc, &v| max_or_nan(acc, (v as f64).abs()));
    let ok_34 = max_q3_err.is_finite()
        && max_q3_err < 1.0e-8 * mass_neut * GRAV
        && z_err_p.is_finite()
        && z_err_p < 1.0e-6
        && eta_rad.is_finite()
        && eta_rad > 0.0;
    checks.push(CheckLine::check(
        ok_34,
        format!(
            "3.4 Prescribed heave: z_err={z_err_p:.2e}, max |Q3-Q3_ex|={max_q3_err:.2e}, radiated |eta|_max={:.3} mm",
            eta_rad * 1.0e3,
        ),
    ));

    let payload = json!({
        "sphere_grid": [nx, ny, nz],
        "test_3_1_release": release_rows,
        "test_3_2_accel_psi0": {
            "a11_ratio": a11 / m_add_inf,
            "fx_ratio": fx_ratio,
            "a13_sym": a13_sym,
            "moving_f0_x_n": sim_m.last_f0[0],
            "moving_f0_z_n": sim_m.last_f0[2],
            "passed": ok_32,
        },
        "test_3_3_wave_fade_in": {
            "transparent_rel_err": err_trans / scale_w,
            "opaque_rel_err": err_opaq / scale_w,
            "opaque_to_transparent_ratio": ratio_tr,
            "held_a3": a3_held,
            "passed": ok_33,
        },
        "test_3_4_prescribed_heave": {
            "z_err_m": z_err_p,
            "max_q3_err_n": max_q3_err,
            "radiated_eta_max_m": eta_rad,
            "passed": ok_34,
        },
    });
    Ok((checks, payload))
}

// ============================================================================
// Optional Test 3.5: Free Heave+Pitch Calm-Water Wigley Forward Speed (Fn=0.30)
// ============================================================================

fn wigley_wetted_area(l: f64, b: f64, t: f64) -> f64 {
    let xi = linspace(-1.0, 1.0, 401);
    let zt = linspace(-1.0, 0.0, 201);
    let mut outer = vec![0.0_f64; xi.len()];
    for (ix, &xv) in xi.iter().enumerate() {
        let mut inner = vec![0.0_f64; zt.len()];
        for (iz, &zv) in zt.iter().enumerate() {
            let dydx = (b / l) * (-2.0 * xv) * (1.0 - zv * zv);
            let dydz = (b / (2.0 * t)) * (1.0 - xv * xv) * (-2.0 * zv);
            inner[iz] = (1.0 + dydx * dydx + dydz * dydz).sqrt();
        }
        let mut acc = 0.0;
        for iz in 1..zt.len() {
            acc += 0.5 * (inner[iz - 1] + inner[iz]) * (zt[iz] - zt[iz - 1]) * t;
        }
        outer[ix] = acc;
    }
    let mut total = 0.0;
    for ix in 1..xi.len() {
        total += 0.5 * (outer[ix - 1] + outer[ix]) * (xi[ix] - xi[ix - 1]) * (0.5 * l);
    }
    2.0 * total
}

fn run_wigley_free_trim(k: &CoupledKernels) -> Result<(CheckLine, Value), String> {
    let (l, b, t_draft) = (2.0_f64, 0.2_f64, 0.125_f64);
    let v_ex = (4.0 / 9.0) * l * b * t_draft;
    let mass = RHO * v_ex;
    let i_yy = mass * (0.25 * l).powi(2);
    let i_xx = mass * (0.3 * b).powi(2);
    let i_b = [i_xx, 0.0, 0.0, 0.0, i_yy, 0.0, 0.0, 0.0, i_yy];
    let z_g0 = -0.02_f64;
    let s_wet = wigley_wetted_area(l, b, t_draft);

    let fn_num = 0.30_f64;
    let u_inf = fn_num * (GRAV * l).sqrt();
    let delta = 0.04_f64;
    let dt = 0.015_f64;
    let t_end = 9.0_f64;
    let (xw, yw, sigw, h) = build_wigley_grid_face_aligned(delta);
    let (nx, ny) = (xw.len(), yw.len());
    let nf = nx * ny;
    let wb = bake_wigley_custom_brick(l, b, t_draft, 0.0025, 0.20);
    let nu = relaxation_coeff(&xw, &yw, 4.0, 1.2, 1.2, 1.2, 1.2);
    let zeros_f32 = vec![0.0_f32; nf];

    let mut sim = CoupledCutCellSim::new(
        k,
        &xw,
        &yw,
        &sigw,
        &nu,
        &wb,
        CoupledSimParams {
            h,
            grav: GRAV,
            rho: RHO,
            upwind: 1.0,
            rtol: 2.0e-7,
            max_it: 30,
            use_cross: 1,
            mass,
            i_b,
            pivot: [0.0, 0.0, z_g0],
            dof_mode: [
                DofMode::Fixed,
                DofMode::Fixed,
                DofMode::Free,
                DofMode::Fixed,
                DofMode::Free,
                DofMode::Fixed,
            ],
            x_g0: [0.0, 0.0, z_g0],
            q0: [1.0, 0.0, 0.0, 0.0],
        },
    )?;
    sim.set_state(&zeros_f32, &zeros_f32, [0.0, 0.0, z_g0], [1.0, 0.0, 0.0, 0.0], [0.0; 3], [0.0; 3]);

    let nsteps = (t_end / dt).round() as usize;
    let tc = 8.0 * PI * u_inf / GRAV;
    let t_avg0 = (t_end - tc).max(0.5 * t_end);
    let mut hist_r = Vec::new();
    let mut hist_z = Vec::new();
    let mut hist_th = Vec::new();
    let mut t = 0.0_f64;
    let t0 = Instant::now();
    for _ in 0..nsteps {
        sim.rk4_step(t, dt, u_inf, 1.0)?;
        t += dt;
        if t >= t_avg0 {
            hist_r.push(-sim.last_ftot[0]);
            hist_z.push((sim.state.x_g[2] - z_g0) * 1.0e3);
            hist_th.push(quat_pitch_rad(sim.state.q).to_degrees());
        }
    }
    let wall_s = t0.elapsed().as_secs_f64();
    let mean = |v: &[f64]| v.iter().sum::<f64>() / (v.len().max(1) as f64);
    let rm = mean(&hist_r);
    let cwm = rm / (0.5 * RHO * u_inf * u_inf * s_wet);
    let zm = mean(&hist_z);
    let thm = mean(&hist_th);
    let ok = cwm.is_finite()
        && (1.4e-3..=2.4e-3).contains(&cwm)
        && zm.is_finite()
        && (-8.0..=-2.0).contains(&zm)
        && thm.is_finite();
    let chk = CheckLine::check(
        ok,
        format!(
            "3.5 Wigley free-trim Fn=0.30: R={rm:.4} N, Cw={:.3}e-3, sinkage={zm:+.2} mm, trim={thm:+.3} deg ({wall_s:.2}s)",
            cwm * 1.0e3,
        ),
    );
    let val = json!({
        "fn": fn_num,
        "r_mean_n": rm,
        "cw": cwm,
        "sinkage_mm": zm,
        "trim_deg": thm,
        "wall_s": wall_s,
        "unconv_pcg": sim.n_noconverge,
        "n_solves": sim.n_solves,
        "passed": ok,
    });
    Ok((chk, val))
}

// ============================================================================
// Optional Test 3.6: Wigley IV Head-Wave Seakeeping RAOs (L=3m, Fr=0.20)
// ============================================================================

fn build_wigley4_grid(delta: f64, h: f64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let xw = stretched_nodes(-7.5, 7.0, delta, (-2.0, 2.0), 1.08);
    let yw = stretched_nodes(-3.2, 3.2, delta, (-0.7, 0.7), 1.08);
    let mut s = vec![0.0_f64];
    let mut cur = 0.0_f64;
    let mut step = (delta / h).min(0.08);
    while cur + step < 1.0 - 0.5 * step {
        cur += step;
        s.push(cur);
        step *= 1.05;
    }
    s.push(1.0);
    s.reverse();
    let sigw: Vec<f64> = s.into_iter().map(|v| -v).collect();
    (xw, yw, sigw)
}

fn run_wigley4_seakeeping(k: &CoupledKernels) -> Result<(Vec<CheckLine>, Value), String> {
    let (l, b, t_draft, h) = (3.0_f64, 0.6_f64, 0.1875_f64, 0.55_f64);
    let fr = 0.20_f64;
    let u_inf = fr * (GRAV * l).sqrt();
    let v_ex = (4.0 / 9.0) * l * b * t_draft;
    let mass = RHO * v_ex;
    let i_yy = mass * (0.25 * l).powi(2);
    let i_xx = mass * (0.3 * b).powi(2);
    let i_b = [i_xx, 0.0, 0.0, 0.0, i_yy, 0.0, 0.0, 0.0, i_yy];
    let z_g0 = 0.0_f64;

    let delta = 0.05_f64;
    let amp_w = 0.02_f64;
    let n_periods = 8usize;
    let (xw, yw, sigw) = build_wigley4_grid(delta, h);
    let (nx, ny) = (xw.len(), yw.len());
    let nf = nx * ny;
    let wb = bake_wigley_custom_brick(l, b, t_draft, 0.005, 0.25);
    let nu = relaxation_coeff(&xw, &yw, 10.0, 4.5, 4.5, 2.0, 2.0);
    let zeros_f32 = vec![0.0_f32; nf];

    let dt = 0.015_f64;
    let mut sim_c = CoupledCutCellSim::new(
        k,
        &xw,
        &yw,
        &sigw,
        &nu,
        &wb,
        CoupledSimParams {
            h,
            grav: GRAV,
            rho: RHO,
            upwind: 1.0,
            rtol: 2.0e-7,
            max_it: 30,
            use_cross: 1,
            mass,
            i_b,
            pivot: [0.0, 0.0, z_g0],
            dof_mode: [
                DofMode::Fixed,
                DofMode::Fixed,
                DofMode::Free,
                DofMode::Fixed,
                DofMode::Free,
                DofMode::Fixed,
            ],
            x_g0: [0.0, 0.0, z_g0],
            q0: [1.0, 0.0, 0.0, 0.0],
        },
    )?;
    sim_c.set_state(&zeros_f32, &zeros_f32, [0.0, 0.0, z_g0], [1.0, 0.0, 0.0, 0.0], [0.0; 3], [0.0; 3]);
    let t_calm = 6.0_f64;
    let n_calm = (t_calm / dt).round() as usize;
    let mut t_c = 0.0_f64;
    let mut c_r = Vec::new();
    for _ in 0..n_calm {
        sim_c.rk4_step(t_c, dt, u_inf, 1.0)?;
        t_c += dt;
        if t_c >= t_calm - 2.5 {
            c_r.push(-sim_c.last_ftot[0]);
        }
    }
    let r_calm = c_r.iter().sum::<f64>() / (c_r.len().max(1) as f64);
    let eta_calm = sim_c.eta.clone();
    let phi_s_calm = sim_c.phi_s.clone();
    let x_g_calm = sim_c.state.x_g;
    let q_calm = sim_c.state.q;

    let refs: [(f64, f64, f64); 3] = [
        (1.00, 0.85, 1.01),
        (1.25, 0.68, 1.16),
        (1.50, 0.71, 1.04),
    ];
    let mut checks = Vec::new();
    let mut rows = Vec::new();
    for (lam_l, hh, hp) in refs {
        let lam = lam_l * l;
        let kw = 2.0 * PI / lam;
        let w0 = (GRAV * kw * (kw * h).tanh()).sqrt();
        let we = w0 + kw * u_inf;
        let te = 2.0 * PI / we;
        let t_fade = te;
        let t_tot = t_fade + (n_periods as f64) * te;
        let dt_w_raw = dt.min(te / 60.0);
        let nsteps = (t_tot / dt_w_raw).round() as usize;
        let dt_w = t_tot / (nsteps as f64);

        let mut sim = CoupledCutCellSim::new(
            k,
            &xw,
            &yw,
            &sigw,
            &nu,
            &wb,
            CoupledSimParams {
                h,
                grav: GRAV,
                rho: RHO,
                upwind: 1.0,
                rtol: 2.0e-7,
                max_it: 80,
                use_cross: 1,
                mass,
                i_b,
                pivot: [0.0, 0.0, z_g0],
                dof_mode: [
                    DofMode::Fixed,
                    DofMode::Fixed,
                    DofMode::Free,
                    DofMode::Fixed,
                    DofMode::Free,
                    DofMode::Fixed,
                ],
                x_g0: [0.0, 0.0, z_g0],
                q0: [1.0, 0.0, 0.0, 0.0],
            },
        )?;
        sim.set_state(&eta_calm, &phi_s_calm, x_g_calm, q_calm, [0.0; 3], [0.0; 3]);
        sim.set_wave(WaveConfig {
            amp: amp_w,
            k: kw,
            omega: w0,
            beta: PI,
            phase: 0.0,
            t_wave: 0.0,
            fade_dur: t_fade,
        });
        sim.superpose_wave(0.0, 0.0);

        let t_win0 = t_tot - 3.0 * te;
        let mut t_w = 0.0_f64;
        let mut ts = Vec::new();
        let mut zs = Vec::new();
        let mut ths = Vec::new();
        let mut rs = Vec::new();
        for _ in 0..nsteps {
            sim.rk4_step(t_w, dt_w, u_inf, 0.0)?;
            t_w += dt_w;
            if t_w >= t_win0 - 1.0e-9 {
                ts.push(t_w);
                zs.push(sim.state.x_g[2] - z_g0);
                ths.push(quat_pitch_rad(sim.state.q));
                rs.push(-sim.last_ftot[0]);
            }
        }
        let (_, cz1, cz2) = fit_first_harmonic(&ts, &zs, we)?;
        let (_, cth1, cth2) = fit_first_harmonic(&ts, &ths, we)?;
        let heave_rao = cz1.hypot(cz2) / amp_w;
        let pitch_rao = cth1.hypot(cth2) / (kw * amp_w);
        let r_mean = rs.iter().sum::<f64>() / (rs.len().max(1) as f64);
        let dr_aw = r_mean - r_calm;
        let sigma_aw = dr_aw / (RHO * GRAV * amp_w * amp_w * b * b / l);
        let ok = heave_rao.is_finite()
            && pitch_rao.is_finite()
            && sigma_aw.is_finite()
            && (heave_rao / hh - 1.0).abs() <= 0.20
            && (pitch_rao / hp - 1.0).abs() <= 0.20
            && sigma_aw > 0.0
            && sim.n_noconverge == 0;
        checks.push(CheckLine::check(
            ok,
            format!(
                "3.6 Wigley IV lam/L={lam_l:.2}: heave={heave_rao:.3} (HW {hh:.2}), pitch={pitch_rao:.3} (HW {hp:.2}), sigma_aw={sigma_aw:+.2}, unconv_pcg={}/{}",
                sim.n_noconverge, sim.n_solves,
            ),
        ));
        rows.push(json!({
            "lam_L": lam_l,
            "heave_rao": heave_rao,
            "pitch_rao": pitch_rao,
            "sigma_aw": sigma_aw,
            "unconv_pcg": sim.n_noconverge,
            "n_solves": sim.n_solves,
            "passed": ok,
        }));
    }
    Ok((checks, json!({ "r_calm_n": r_calm, "cases": rows })))
}

// ============================================================================
// Runtime Selection, Env Flags & Public Entry Points
// ============================================================================

fn parse_bool_token(name: &str, raw: &str) -> Result<bool, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(true),
        "" | "0" | "false" | "no" | "off" => Ok(false),
        other => Err(format!(
            "invalid boolean value `{other}` for {name} (expected 1/true/yes/on or 0/false/no/off)"
        )),
    }
}

fn parse_env_flag(name: &str) -> Result<bool, String> {
    match std::env::var(name) {
        Ok(v) => parse_bool_token(name, &v),
        Err(std::env::VarError::NotPresent) => Ok(false),
        Err(std::env::VarError::NotUnicode(_)) => {
            Err(format!("environment variable {name} is not valid UTF-8"))
        }
    }
}

fn select_runtime(opts: &ValidateOptions) -> Result<Runtime, String> {
    let want_backend = if opts.bench_gpu {
        Backend::Auto
    } else {
        opts.backend
    };
    Runtime::new(want_backend).map_err(|e| e.to_string())
}

/// Fast CPU/Metal smoke test exercising all 10 coupled cut-cell kernels end-to-end on a
/// compact submerged-sphere grid (`lam_validate_test`).
pub fn run_smoke(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    let rt = select_runtime(opts)?;
    let backend = rt.backend().to_string();
    let kernels = CoupledKernels::new(&rt)?;

    let a_rad = 0.10_f64;
    let f_sub = 0.35_f64;
    let h_tank = 0.80_f64;
    let w_half = 0.60_f64;
    let vol_ex = (4.0 / 3.0) * PI * a_rad.powi(3);
    let m_add_inf = 0.5 * RHO * vol_ex;
    let s_brick = bake_sphere_brick_r(a_rad, 0.01);

    let xg = linspace(-w_half, w_half, 17);
    let yg = linspace(-w_half, w_half, 17);
    let sig = linspace(-1.0, 0.0, 15);
    let nf = xg.len() * yg.len();
    let zeros_f64 = vec![0.0_f64; nf];
    let zeros_f32 = vec![0.0_f32; nf];

    let mass = 1.5 * RHO * vol_ex;
    let i_sph = (2.0 / 5.0) * mass * a_rad * a_rad;
    let i_b = [i_sph, 0.0, 0.0, 0.0, i_sph, 0.0, 0.0, 0.0, i_sph];
    let x_g0 = [0.0, 0.0, -f_sub];

    // 1. Coupled free-heave release (2 RK4 steps) + pure frame acceleration Udot check
    let mut sim = CoupledCutCellSim::new(
        &kernels,
        &xg,
        &yg,
        &sig,
        &zeros_f64,
        &s_brick,
        CoupledSimParams {
            h: h_tank,
            grav: GRAV,
            rho: RHO,
            upwind: 0.0,
            rtol: 1.0e-6,
            max_it: 40,
            use_cross: 0,
            mass,
            i_b,
            pivot: [0.0; 3],
            dof_mode: [
                DofMode::Free,
                DofMode::Fixed,
                DofMode::Free,
                DofMode::Fixed,
                DofMode::Fixed,
                DofMode::Fixed,
            ],
            x_g0,
            q0: [1.0, 0.0, 0.0, 0.0],
        },
    )?;
    sim.set_state(&zeros_f32, &zeros_f32, x_g0, [1.0, 0.0, 0.0, 0.0], [0.0; 3], [0.0; 3]);
    sim.eval_stage(0.0, 0.0, 0.0, 2.0)?;
    let a11 = sim.last_a_mat[0];
    let a33 = sim.last_a_mat[2 * 6 + 2];
    let fx_ratio = sim.last_f0[0] / (-a11 * 2.0);
    let a_th = (sim.last_f0[2] - mass * GRAV) / (mass + a33);
    let ok_stage = a11.is_finite()
        && a11 > 0.5 * m_add_inf
        && a33.is_finite()
        && a33 > 0.5 * m_add_inf
        && fx_ratio.is_finite()
        && (fx_ratio - 1.0).abs() < 0.05
        && (sim.last_acc[2] - a_th).abs() < 1.0e-5 * a_th.abs();

    sim.rk4_step(0.0, 0.01, 0.0, 0.0)?;
    sim.rk4_step(0.01, 0.01, 0.0, 0.0)?;
    let ok_rk4 = sim.state.x_g[2] < x_g0[2] && sim.state.x_g.iter().all(|v| v.is_finite());

    // 2. Prescribed heave + exact Q3 constraint force
    let mut sim_p = CoupledCutCellSim::new(
        &kernels,
        &xg,
        &yg,
        &sig,
        &zeros_f64,
        &s_brick,
        CoupledSimParams {
            h: h_tank,
            grav: GRAV,
            rho: RHO,
            upwind: 0.0,
            rtol: 1.0e-6,
            max_it: 40,
            use_cross: 0,
            mass,
            i_b,
            pivot: [0.0; 3],
            dof_mode: [
                DofMode::Fixed,
                DofMode::Fixed,
                DofMode::Prescribed,
                DofMode::Fixed,
                DofMode::Fixed,
                DofMode::Fixed,
            ],
            x_g0,
            q0: [1.0, 0.0, 0.0, 0.0],
        },
    )?;
    sim_p.set_prescribed([0.0, 0.0, 0.01, 0.0, 0.0, 0.0], [0.0, 0.0, 8.0, 0.0, 0.0, 0.0], [0.0; 6]);
    sim_p.set_state(&zeros_f32, &zeros_f32, x_g0, [1.0, 0.0, 0.0, 0.0], [0.0; 3], [0.0; 3]);
    sim_p.rk4_step(0.0, 0.01, 0.0, 0.0)?;
    let q3_ex =
        (mass + sim_p.last_a_mat[2 * 6 + 2]) * sim_p.last_acc[2] - (sim_p.last_f0[2] - mass * GRAV);
    let q3_err = (sim_p.last_q_con[2] - q3_ex).abs();
    let ok_presc = q3_err.is_finite() && q3_err < 1.0e-8 * mass * GRAV;

    // 3. Airy incident wave superposition + fade-in transparency (held a3 == 0 vs opaque)
    let k_w = 2.0 * PI / w_half;
    let w0_w = (GRAV * k_w * (k_w * h_tank).tanh()).sqrt();
    let mut sim_w = CoupledCutCellSim::new(
        &kernels,
        &xg,
        &yg,
        &sig,
        &zeros_f64,
        &s_brick,
        CoupledSimParams {
            h: h_tank,
            grav: GRAV,
            rho: RHO,
            upwind: 0.0,
            rtol: 1.0e-6,
            max_it: 40,
            use_cross: 1,
            mass: RHO * vol_ex,
            i_b,
            pivot: [0.0; 3],
            dof_mode: [
                DofMode::Fixed,
                DofMode::Fixed,
                DofMode::Free,
                DofMode::Fixed,
                DofMode::Fixed,
                DofMode::Fixed,
            ],
            x_g0: [0.0, 0.0, -0.30],
            q0: [1.0, 0.0, 0.0, 0.0],
        },
    )?;
    sim_w.set_wave(WaveConfig {
        amp: 0.005,
        k: k_w,
        omega: w0_w,
        beta: PI,
        phase: 0.5 * PI,
        t_wave: 0.0,
        fade_dur: 1.0,
    });
    sim_w.set_state(&zeros_f32, &zeros_f32, [0.0, 0.0, -0.30], [1.0, 0.0, 0.0, 0.0], [0.0; 3], [0.0; 3]);
    sim_w.superpose_wave(0.0, 0.0);
    sim_w.eval_stage(0.0, 0.0, 0.0, 0.0)?;
    let phi_trans = sim_w.phi.clone();
    let held_a3 = sim_w.last_acc[2];

    sim_w.set_wave(WaveConfig {
        amp: 0.005,
        k: k_w,
        omega: w0_w,
        beta: PI,
        phase: 0.5 * PI,
        t_wave: 0.0,
        fade_dur: 0.0,
    });
    sim_w.set_state(&zeros_f32, &zeros_f32, [0.0, 0.0, -0.30], [1.0, 0.0, 0.0, 0.0], [0.0; 3], [0.0; 3]);
    sim_w.superpose_wave(0.0, 0.0);
    sim_w.eval_stage(0.0, 0.0, 0.0, 0.0)?;
    let mut wave_diff = 0.0_f64;
    for (&a, &b) in phi_trans.iter().zip(sim_w.phi.iter()) {
        wave_diff = max_or_nan(wave_diff, (a as f64 - b as f64).abs());
    }
    let ok_wave = held_a3 == 0.0 && wave_diff.is_finite() && wave_diff > 1.0e-5;

    let checks = vec![
        CheckLine::check(
            ok_stage,
            format!("Smoke hullwave_coupled stage: A11/m_inf={:.3}, F0_x/(-A11*Udot)={fx_ratio:.4}", a11 / m_add_inf),
        ),
        CheckLine::check(
            ok_rk4,
            format!("Smoke hullwave_coupled RK4 release: z={:.5} < z0={:.5}", sim.state.x_g[2], x_g0[2]),
        ),
        CheckLine::check(
            ok_presc,
            format!("Smoke hullwave_coupled prescribed Q3: |Q3-Q3_ex|={q3_err:.2e}"),
        ),
        CheckLine::check(
            ok_wave,
            format!("Smoke hullwave_coupled Airy fade-in: held a3={held_a3:.1e}, |phi_trans-phi_opaq|={wave_diff:.2e}"),
        ),
    ];
    Ok((backend, checks, json!({ "suite": "hullwave_coupled_smoke" })))
}

/// Full Milestone 3 coupled 6-DOF acceleration potential validation suite (`hullwave_coupled`).
pub fn run(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    let run_wigley_free = parse_env_flag("LAM_HULLWAVE_COUPLED_WIGLEY_FREE")?;
    let run_wigley4_waves = parse_env_flag("LAM_HULLWAVE_COUPLED_WIGLEY4_WAVES")?;

    let rt = select_runtime(opts)?;
    let backend = rt.backend().to_string();
    let kernels = CoupledKernels::new(&rt)?;

    let (mut checks, unit_json) = run_accel_unit_tests(&kernels)?;
    let mut result = serde_json::Map::new();
    result.insert("suite".to_string(), json!("hullwave_coupled"));
    result.insert("backend".to_string(), json!(backend));
    result.insert("accel_unit_tests".to_string(), unit_json);

    if run_wigley_free {
        let (chk, val) = run_wigley_free_trim(&kernels)?;
        checks.push(chk);
        result.insert("wigley_free_trim".to_string(), val);
    }
    if run_wigley4_waves {
        let (w_checks, val) = run_wigley4_seakeeping(&kernels)?;
        checks.extend(w_checks);
        result.insert("wigley4_seakeeping".to_string(), val);
    }

    Ok((backend, checks, Value::Object(result)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quat_pitch_and_rotvec_roundtrip() {
        let theta = 0.23_f64;
        let q = quat_from_rotvec([0.0, theta, 0.0]);
        assert!((quat_pitch_rad(q) - theta).abs() < 1.0e-12);
        let r = quat_rotmat(q);
        // Orthonormality R^T R = I
        for i in 0..3 {
            for j in 0..3 {
                let mut dot = 0.0;
                for k in 0..3 {
                    dot += r[k * 3 + i] * r[k * 3 + j];
                }
                let want = if i == j { 1.0 } else { 0.0 };
                assert!((dot - want).abs() < 1.0e-12);
            }
        }
    }

    #[test]
    fn smooth_fade_and_speed_ramp_endpoints() {
        assert_eq!(smooth_fade(-0.5), 0.0);
        assert_eq!(smooth_fade(0.0), 0.0);
        assert!((smooth_fade(0.5) - 0.5).abs() < 1.0e-15);
        assert_eq!(smooth_fade(1.0), 1.0);
        assert_eq!(smooth_fade(2.0), 1.0);

        assert_eq!(speed_ramp(2.0, 0.0, 3.0), (2.0, 0.0, 6.0));
        assert_eq!(speed_ramp(2.0, 1.0, 0.0), (0.0, 0.0, 0.0));
        let (u_mid, udot_mid, _) = speed_ramp(2.0, 1.0, 0.5);
        assert!((u_mid - 1.0).abs() < 1.0e-12);
        assert!((udot_mid - PI).abs() < 1.0e-12);
        let (u_end, udot_end, s_end) = speed_ramp(2.0, 1.0, 2.0);
        assert_eq!(u_end, 2.0);
        assert_eq!(udot_end, 0.0);
        assert!((s_end - 3.0).abs() < 1.0e-12);
    }

    #[test]
    fn solve_small_linear_solves_and_rejects_singular() {
        let a = [4.0, 1.0, 1.0, 3.0];
        let b = [1.0, 2.0];
        let x = solve_small_linear(2, &a, &b).unwrap();
        assert!((x[0] - 1.0 / 11.0).abs() < 1.0e-12);
        assert!((x[1] - 7.0 / 11.0).abs() < 1.0e-12);
        assert!(solve_small_linear(2, &[1.0, 2.0, 2.0, 4.0], &[1.0, 2.0]).is_err());
        assert!(solve_small_linear(1, &[f64::NAN], &[1.0]).is_err());
    }

    #[test]
    fn harmonic_fit_recovers_amplitude_and_mean() {
        let omega = 3.5_f64;
        let ts = linspace(0.0, 4.0 * PI / omega, 121);
        let ys: Vec<f64> = ts
            .iter()
            .map(|&t| -0.02 + 0.05 * (omega * t).cos() - 0.12 * (omega * t).sin())
            .collect();
        let (c0, c1, c2) = fit_first_harmonic(&ts, &ys, omega).unwrap();
        assert!((c0 + 0.02).abs() < 1.0e-12);
        assert!((c1.hypot(c2) - 0.13).abs() < 1.0e-12);
    }

    #[test]
    fn sphere_and_wigley_bricks_have_expected_signs() {
        let sb = bake_sphere_brick_r(0.10, 0.005);
        assert!(sb.meta.active_blocks > 0);
        assert_eq!(sb.meta.sym_axis, 1);
        // Origin lies outside the narrow band (coarse h=0.02), where the 3D quadratic B-spline
        // averages r=0 with neighboring r>0 nodes (~-0.087).
        let p0 = sb.sample_phi([0.0, 0.0, 0.0]);
        assert!(p0 < -0.08 && p0 > -0.10, "unexpected center phi={p0}");
        assert!(sb.sample_phi([0.10, 0.0, 0.0]).abs() < 1.0e-3);
        assert!(sb.sample_phi([0.0, -0.10, 0.0]).abs() < 1.0e-3);
        assert!(sb.sample_phi([0.15, 0.0, 0.0]) > 0.04);

        let wb = bake_wigley_custom_brick(2.0, 0.2, 0.125, 0.02, 0.15);
        assert!(wb.meta.active_blocks > 0);
        assert!(wb.sample_phi([0.0, 0.0, -0.05]) < 0.0);
        assert!(wb.sample_phi([0.0, 0.20, -0.05]) > 0.0);
    }

    #[test]
    fn pad_3d_quadratic_linear_mirrors_sym_axis_and_extrapolates_outer() {
        // 3x3x3 linear function f(x,y,z) = 1 + 2*x + 3*y + 5*z
        let dims = [3, 3, 3];
        let mut vals = vec![0.0_f64; 27];
        for ix in 0..3 {
            for iy in 0..3 {
                for iz in 0..3 {
                    vals[(ix * 3 + iy) * 3 + iz] = 1.0 + 2.0 * (ix as f64) + 3.0 * (iy as f64) + 5.0 * (iz as f64);
                }
            }
        }
        let pad = pad_3d_quadratic_linear(&vals, dims, 1);
        let (py, pz) = (5, 5);
        // Interior (1,1,1) == vals[0,0,0] == 1.0
        assert!((pad[(1 * py + 1) * pz + 1] - 1.0).abs() < 1.0e-12);
        // Mirror ghost along sym_axis=1 (iy_pad=0) equals iy_pad=2 (vals[ix,1,iz])
        assert!((pad[(1 * py + 0) * pz + 1] - pad[(1 * py + 2) * pz + 1]).abs() < 1.0e-12);
        // Linear extrapolation on outer x_low (ix_pad=0): 2*vals[0] - vals[1] = 2*1 - 3 = -1
        assert!((pad[(0 * py + 1) * pz + 1] - (-1.0)).abs() < 1.0e-12);
        // Linear extrapolation on outer z_high (iz_pad=4): 2*vals[2] - vals[1] = 2*11 - 6 = 16
        assert!((pad[(1 * py + 1) * pz + 4] - 16.0).abs() < 1.0e-12);
    }

    #[test]
    fn parse_bool_token_accepts_known_and_rejects_typos() {
        for s in ["1", "true", "TRUE", "yes", " on "] {
            assert!(parse_bool_token("TEST", s).unwrap());
        }
        for s in ["", "0", "false", "NO", "off"] {
            assert!(!parse_bool_token("TEST", s).unwrap());
        }
        for bad in ["tru", "2", "maybe", "y"] {
            assert!(parse_bool_token("TEST", bad).is_err());
        }
    }

    #[test]
    fn wigley_helpers_and_6dof_motion_physics() {
        let s_wet = wigley_wetted_area(2.0, 0.2, 0.125);
        // Standard 2m Wigley wetted area is ~0.595 m^2
        assert!((0.58..=0.61).contains(&s_wet), "unexpected s_wet={s_wet}");

        let (xw, yw, sigw) = build_wigley4_grid(0.05, 0.55);
        assert!(xw.windows(2).all(|w| w[1] > w[0]));
        assert!(yw.windows(2).all(|w| w[1] > w[0]));
        assert!(sigw.windows(2).all(|w| w[1] > w[0]));
        assert!((sigw[0] + 1.0).abs() < 1.0e-12 && sigw.last().unwrap().abs() < 1.0e-12);

        // Exercise apply_known_dofs and solve_motion_6dof (free, prescribed, held) on a minimal CPU sim
        let rt = Runtime::new(Backend::Cpu).expect("cpu runtime");
        let k = CoupledKernels::new(&rt).expect("kernels");
        let sb = bake_sphere_brick_r(0.10, 0.02);
        let xg = linspace(-0.4, 0.4, 7);
        let yg = linspace(-0.4, 0.4, 7);
        let sig = linspace(-1.0, 0.0, 7);
        let nu = vec![0.0_f64; 49];
        let mass = 10.0;
        let i_b = [1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 3.0];
        let mut sim = CoupledCutCellSim::new(
            &k,
            &xg,
            &yg,
            &sig,
            &nu,
            &sb,
            CoupledSimParams {
                h: 0.8,
                grav: GRAV,
                rho: RHO,
                upwind: 0.0,
                rtol: 1.0e-6,
                max_it: 10,
                use_cross: 0,
                mass,
                i_b,
                pivot: [0.0; 3],
                dof_mode: [
                    DofMode::Free,
                    DofMode::Fixed,
                    DofMode::Prescribed,
                    DofMode::Fixed,
                    DofMode::Fixed,
                    DofMode::Fixed,
                ],
                x_g0: [0.0, 0.0, -0.3],
                q0: [1.0, 0.0, 0.0, 0.0],
            },
        )
        .expect("sim");
        sim.set_prescribed([0.0, 0.0, 0.02, 0.0, 0.0, 0.0], [0.0, 0.0, 5.0, 0.0, 0.0, 0.0], [0.0; 6]);
        let (st, ak) = sim.apply_known_dofs(&sim.state, 0.1);
        assert!((st.x_g[2] - (-0.3 + 0.02 * (0.5_f64).sin())).abs() < 1.0e-12);
        assert!((ak[2] - (-0.02 * 25.0 * (0.5_f64).sin())).abs() < 1.0e-12);

        let mut a_mat = [0.0_f64; 36];
        a_mat[0] = 5.0; // A11 = 5
        a_mat[2 * 6 + 2] = 4.0; // A33 = 4
        let f0 = [30.0, 0.0, 120.0, 0.0, 0.0, 0.0];
        let (acc, q_con) = sim.solve_motion_6dof(&st, &a_mat, &f0, 0.0, &ak, false).unwrap();
        assert!((acc[0] - 30.0 / (mass + 5.0)).abs() < 1.0e-12);
        assert!((acc[2] - ak[2]).abs() < 1.0e-12);
        let q3_want = (mass + 4.0) * ak[2] - (120.0 - mass * GRAV);
        assert!((q_con[2] - q3_want).abs() < 1.0e-10);

        // Held during fade-in zeroes free acceleration while preserving prescribed acceleration
        let (acc_h, _) = sim.solve_motion_6dof(&st, &a_mat, &f0, 0.0, &ak, true).unwrap();
        assert_eq!(acc_h[0], 0.0);
        assert!((acc_h[2] - ak[2]).abs() < 1.0e-12);
    }
}
