//! Native Rust Milestone 6 Surface Quadrature, Harmonic WLS & Wet-to-Dry Transom Validation Suite
//! (`hullwave_surface`, replacing `scripts/validate_hullwave_surface.py`):
//!
//! Runs directly on compiled `HullwaveSurfaceKernels`, `HullwaveForwardSolver`, and
//! `HullwaveCoupledSolver` (C99 CPU or Apple Metal GPU):
//! - **Test 6.1:** GPU/CPU branchless Sutherland-Hodgman waterline clipping & exact 3-pt Gauss
//!   hydrostatics (submerged sphere, half-submerged sphere, calm/raised/tilted/heaved/green-water
//!   Wigley, and flat-stern transom box).
//! - **Test 6.2:** Degree-3 harmonic WLS exactness (`phi`, `grad phi`, `H*n`, `H_diag`, `H_off`)
//!   on a stretched curved 3D sigma grid (`hw_wls_eval_f32`).
//! - **Test 6.3:** Submerged sphere heave added mass `A_33` & buoyant release acceleration `a_3`
//!   (cut-cell vs clipped-surface + WLS via `HullwaveCoupledSolver`).
//! - **Test 6.4:** Kajitani (1983) Wigley steady wave drag (captive speed sweep + free 2-DOF
//!   heave/pitch equilibrium at `Fn = 0.30`, cut-cell vs clipped-surface + WLS).
//! - **Test 6.5:** Wigley IV head-wave seakeeping RAOs (`Fn = 0.20`, `lambda/L = 1.25` default,
//!   or `1.00, 1.25, 1.50` when `LAM_HW_SURFACE_FULL=1`).
//! - **Test 6.7:** Southampton NPL 4b transom-stern hull (Molland 1994, `L = 1.60 m`):
//!   Part A captive wet-stagnation vs auto dry-transom BC (`Fn = 0.25..0.45`) and
//!   Part B free 2-DOF wet -> transitional -> dry total resistance sweep (`Fn = 0.20..0.80`)
//!   against Molland (1994) R71 EFD.
//!
//! Set `LAM_HW_SURFACE_TESTS` (comma-separated subset of `1,2,3,4,5,7`) to select specific tests,
//! or `LAM_HW_SURFACE_FULL=1` to run all 6 Kajitani speeds and all 3 Wigley IV RAO wavelengths.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;
use std::fs;
use std::path::Path;

use lam_artifacts::{MeshArtifact, SdfBrickArtifact};
use lam_gen_hullwave_surface::{
    Complex as SurfComplex, HullwaveSurfaceKernels, HwCutCellData_lay_F32 as SurfCut,
    HwHydrostatics_lay_F32 as SurfHyd, HwSurfTri_lay_F32 as SurfTri,
    HwWlsQuery_lay_F32 as SurfWlsQuery, Quat2x2 as SurfQuat, Tuple2 as SurfTup2,
    Tuple2_2 as SurfTup2Outer, Vec3 as SurfVec3,
};
use lam_hullwave::grid::{
    TankGridSpec, build_scaled_isotropic_grid, build_wigley_grid_face_aligned,
    sigma_nodes_stretched, stretched_nodes,
};
use lam_hullwave::{
    CoupledSeakeepingConfig, ForwardSteadyConfig, HullPoseSpec, HullwaveCoupledSolver,
    HullwaveForwardSolver, SteadyWaveConfig, TdRigidSpec, TdWaveSpec, TransomMode,
    bake_analytic_sphere_brick, bake_offset_hull_brick, ittc78_form_factor_1pk, make_sphere_mesh,
    offset_table_to_mesh, pack_surf_tris_from_mesh,
};
use lam_rt::{Backend, Runtime};
use serde_json::{Map, Value, json};

use crate::{AutoreleasePool, CheckLine, ValidateOptions, max_or_nan};

const GRAV: f64 = 9.81;
const RHO: f64 = 1000.0;
const NU_15C: f64 = 1.139e-6;
const SPHERE_A_RAD: f64 = 0.20;

// ============================================================================
// Pure Geometry, Grid & Math Helpers
// ============================================================================

fn linspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    if n <= 1 {
        return vec![a];
    }
    let step = (b - a) / ((n - 1) as f64);
    (0..n).map(|i| a + step * (i as f64)).collect()
}

fn geomspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    if n <= 1 {
        return vec![a];
    }
    let la = a.ln();
    let lb = b.ln();
    let step = (lb - la) / ((n - 1) as f64);
    (0..n).map(|i| (la + step * (i as f64)).exp()).collect()
}

fn make_wigley_offsets(
    l: f64,
    b: f64,
    t: f64,
    f: f64,
    nx_cells: usize,
    nz_sub_cells: usize,
    nz_above_cells: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let xs = linspace(-0.5 * l, 0.5 * l, nx_cells + 1);
    let mut zs = linspace(-t, 0.0, nz_sub_cells + 1);
    let z_ab = linspace(0.0, f, nz_above_cells + 1);
    zs.extend_from_slice(&z_ab[1..]);
    let nx = xs.len();
    let nz = zs.len();
    let mut hb = vec![0.0_f64; nx * nz];
    for (i, &x) in xs.iter().enumerate() {
        let xi = 2.0 * x / l;
        let fx = (1.0 - xi * xi).max(0.0);
        for (k, &z) in zs.iter().enumerate() {
            let zc = z.min(0.0);
            let fz = (1.0 - (zc / t).powi(2)).max(0.0);
            hb[i * nz + k] = 0.5 * b * fx * fz;
        }
    }
    (xs, zs, hb)
}

fn build_wigley_mesh_and_brick(
    name: &str,
    l: f64,
    b: f64,
    t: f64,
    f: f64,
    nx_cells: usize,
    nz_sub_cells: usize,
    nz_above_cells: usize,
    fine_spacing: f64,
) -> Result<(MeshArtifact, SdfBrickArtifact), String> {
    let (xs, zs, hb) = make_wigley_offsets(l, b, t, f, nx_cells, nz_sub_cells, nz_above_cells);
    // Build a fore-aft & port-starboard symmetric triangle mesh (mirroring quad diagonals across
    // midships) matching `make_wigley_surf_tris` / Python `make_wigley_tris`.
    let surf_tris = make_wigley_surf_tris(l, b, t, f, nx_cells, nz_sub_cells + nz_above_cells);
    let tris: Vec<[f32; 9]> = surf_tris
        .into_iter()
        .map(|tri| {
            [
                tri.v0.x, tri.v0.y, tri.v0.z, tri.v1.x, tri.v1.y, tri.v1.z, tri.v2.x, tri.v2.y,
                tri.v2.z,
            ]
        })
        .collect();
    let mesh = MeshArtifact {
        name: name.to_string(),
        tris,
    };
    let brick = bake_offset_hull_brick(&xs, &zs, &hb, fine_spacing, 4)?;
    Ok((mesh, brick))
}

fn wigley_wetted_area(l: f64, b: f64, t: f64) -> f64 {
    let (nx, nz) = (256usize, 64usize);
    let dx = l / (nx as f64);
    let dz = t / (nz as f64);
    let mut s = 0.0_f64;
    for i in 0..nx {
        let x = -0.5 * l + ((i as f64) + 0.5) * dx;
        let u = 2.0 * x / l;
        let fu = 1.0 - u * u;
        let dfdx = -4.0 * x / (l * l);
        for k in 0..nz {
            let z = -t + ((k as f64) + 0.5) * dz;
            let v = z / t;
            let fv = 1.0 - v * v;
            let dfdz = -2.0 * z / (t * t);
            let dydx = 0.5 * b * dfdx * fv;
            let dydz = 0.5 * b * fu * dfdz;
            s += (1.0 + dydx * dydx + dydz * dydz).sqrt() * dx * dz;
        }
    }
    2.0 * s
}

fn compute_waterplane_props(xs: &[f64], zs: &[f64], hb: &[f64]) -> (f64, f64, f64) {
    let nz = zs.len();
    let iz = zs
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
        .map(|(i, _)| i)
        .unwrap_or(0);
    let mut a_wp = 0.0_f64;
    let mut x_mom = 0.0_f64;
    for i in 0..xs.len().saturating_sub(1) {
        let dx = xs[i + 1] - xs[i];
        let y0 = hb[i * nz + iz];
        let y1 = hb[(i + 1) * nz + iz];
        a_wp += (y0 + y1) * dx;
        x_mom += (xs[i] * y0 + xs[i + 1] * y1) * dx;
    }
    let x_cf = x_mom / a_wp.max(1.0e-12);
    let mut i_l = 0.0_f64;
    for i in 0..xs.len().saturating_sub(1) {
        let dx = xs[i + 1] - xs[i];
        let y0 = hb[i * nz + iz];
        let y1 = hb[(i + 1) * nz + iz];
        let d0 = xs[i] - x_cf;
        let d1 = xs[i + 1] - x_cf;
        i_l += (d0 * d0 * y0 + d1 * d1 * y1) * dx;
    }
    (a_wp, x_cf, i_l)
}

fn ittc57_cf(re: f64) -> f64 {
    let d = re.max(1.0e4).log10() - 2.0;
    0.075 / (d * d)
}

fn solve_3x3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> Result<[f64; 3], String> {
    for col in 0..3 {
        let mut piv = col;
        for r in (col + 1)..3 {
            if a[r][col].abs() > a[piv][col].abs() {
                piv = r;
            }
        }
        if !(a[piv][col].abs() >= 1.0e-18) {
            return Err("singular 3x3 normal matrix in harmonic fit".to_string());
        }
        if piv != col {
            a.swap(col, piv);
            b.swap(col, piv);
        }
        let d = a[col][col];
        for r in (col + 1)..3 {
            let f = a[r][col] / d;
            for c in col..3 {
                a[r][c] -= f * a[col][c];
            }
            b[r] -= f * b[col];
        }
    }
    let mut x = [0.0_f64; 3];
    for r in (0..3).rev() {
        let mut s = b[r];
        for c in (r + 1)..3 {
            s -= a[r][c] * x[c];
        }
        x[r] = s / a[r][r];
    }
    Ok(x)
}

/// Least-squares fit `y(t) ~ c0 + c1*cos(omega*t) + c2*sin(omega*t)`, returning `(amp, mean)`.
fn harmonic_fit(ts: &[f64], ys: &[f64], omega: f64) -> Result<(f64, f64), String> {
    if ts.len() < 4 || ts.len() != ys.len() {
        return Err(format!(
            "harmonic_fit requires >= 4 equal-length samples (got {}, {})",
            ts.len(),
            ys.len()
        ));
    }
    let mut m = [[0.0_f64; 3]; 3];
    let mut rhs = [0.0_f64; 3];
    for (&t, &y) in ts.iter().zip(ys.iter()) {
        let (s, c) = (omega * t).sin_cos();
        let row = [1.0, c, s];
        for i in 0..3 {
            rhs[i] += row[i] * y;
            for j in 0..3 {
                m[i][j] += row[i] * row[j];
            }
        }
    }
    let coef = solve_3x3(m, rhs)?;
    Ok((coef[1].hypot(coef[2]), coef[0]))
}

fn load_json(repo_root: &Path, rel: &str) -> Result<Value, String> {
    let p = repo_root.join(rel);
    let txt = fs::read_to_string(&p)
        .map_err(|e| format!("failed to read {}: {e}", p.display()))?;
    serde_json::from_str(&txt)
        .map_err(|e| format!("failed to parse {}: {e}", p.display()))
}

fn surf_v3(v: [f64; 3]) -> SurfVec3 {
    SurfVec3 {
        x: v[0] as f32,
        y: v[1] as f32,
        z: v[2] as f32,
    }
}

fn surf_quat(q: [f64; 4]) -> SurfQuat {
    SurfQuat {
        wx: SurfComplex {
            re: q[0] as f32,
            im: q[1] as f32,
        },
        yz: SurfComplex {
            re: q[2] as f32,
            im: q[3] as f32,
        },
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_unit_clip_hyd(
    rt: &Runtime,
    surf_k: &HullwaveSurfaceKernels,
    tris: &[SurfTri],
    eta: &[f32],
    x_g: &[f32],
    y_g: &[f32],
    cg: [f64; 3],
    pivot: [f64; 3],
    q: [f64; 4],
) -> Result<SurfHyd, String> {
    let _pool = AutoreleasePool::new();
    let nx = x_g.len();
    let ny = y_g.len();
    let nt2 = 2 * tris.len();
    let btris = rt.buffer_from_slice(tris).map_err(|e| e.to_string())?;
    let beta = rt.buffer_from_slice(eta).map_err(|e| e.to_string())?;
    let bx = rt.buffer_from_slice(x_g).map_err(|e| e.to_string())?;
    let by = rt.buffer_from_slice(y_g).map_err(|e| e.to_string())?;
    let bshape = rt.alloc_zeroed::<i32>(nt2).map_err(|e| e.to_string())?;
    let bwet = surf_k
        .hw_surf_clip_f32(
            &btris,
            &beta,
            &bx,
            &by,
            &bshape,
            surf_v3(cg),
            surf_v3(pivot),
            surf_quat(q),
            SurfTup2 {
                _1: nx as i32,
                _2: ny as i32,
            },
        )
        .map_err(|e| e.to_string())?;
    surf_k
        .hw_surf_hydrostatics_f32(&bwet, surf_v3(cg), RHO as f32, GRAV as f32)
        .map_err(|e| e.to_string())
}

/// Watertight fore-aft & port-starboard symmetric Wigley surface triangles
/// (mirroring quad diagonals across midships `i < nx/2` vs `i >= nx/2` for exact `Fx = My = 0`).
fn make_wigley_surf_tris(l: f64, b: f64, t: f64, f: f64, nx: usize, nz: usize) -> Vec<SurfTri> {
    let xs = linspace(-0.5 * l, 0.5 * l, nx + 1);
    let zs = linspace(-t, f, nz + 1);
    let half_b = |x: f64, z: f64| -> f64 {
        let zc = z.min(0.0);
        let fx = (1.0 - (2.0 * x / l).powi(2)).max(0.0);
        let fz = (1.0 - (zc / t).powi(2)).max(0.0);
        0.5 * b * fx * fz
    };
    let mut out = Vec::with_capacity(4 * nx * nz + 2 * nx);
    let mut add_tri = |a: [f64; 3], mut b_pt: [f64; 3], mut c: [f64; 3], hint: [f64; 3], flags: i32| {
        let u = [b_pt[0] - a[0], b_pt[1] - a[1], b_pt[2] - a[2]];
        let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let cr = [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ];
        let norm = (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt();
        if norm < 1.0e-14 {
            return;
        }
        let mut n = [cr[0] / norm, cr[1] / norm, cr[2] / norm];
        if n[0] * hint[0] + n[1] * hint[1] + n[2] * hint[2] < 0.0 {
            std::mem::swap(&mut b_pt, &mut c);
            n = [-n[0], -n[1], -n[2]];
        }
        out.push(SurfTri {
            v0: surf_v3(a),
            v1: surf_v3(b_pt),
            v2: surf_v3(c),
            nBody: surf_v3(n),
            flags,
        });
    };

    for side in [1.0_f64, -1.0_f64] {
        for i in 0..nx {
            for k in 0..nz {
                let p00 = [xs[i], side * half_b(xs[i], zs[k]), zs[k]];
                let p10 = [xs[i + 1], side * half_b(xs[i + 1], zs[k]), zs[k]];
                let p11 = [xs[i + 1], side * half_b(xs[i + 1], zs[k + 1]), zs[k + 1]];
                let p01 = [xs[i], side * half_b(xs[i], zs[k + 1]), zs[k + 1]];
                let hint = [0.0, side, if zs[k] < 0.0 { -0.05 } else { 0.0 }];
                if i < nx / 2 {
                    add_tri(p00, p10, p11, hint, 0);
                    add_tri(p00, p11, p01, hint, 0);
                } else {
                    add_tri(p00, p10, p01, hint, 0);
                    add_tri(p10, p11, p01, hint, 0);
                }
            }
        }
    }
    for i in 0..nx {
        let p0p = [xs[i], half_b(xs[i], f), f];
        let p1p = [xs[i + 1], half_b(xs[i + 1], f), f];
        let p1m = [xs[i + 1], -half_b(xs[i + 1], f), f];
        let p0m = [xs[i], -half_b(xs[i], f), f];
        add_tri(p0p, p1p, p1m, [0.0, 0.0, 1.0], 1);
        add_tri(p0p, p1m, p0m, [0.0, 0.0, 1.0], 1);
    }
    out
}

// ============================================================================
// Test 6.1: GPU Waterline Clipping & Exact 3-pt Gauss Hydrostatics
// ============================================================================

fn test_6_1_clipping_hydrostatics(
    rt: &Runtime,
    surf_k: &HullwaveSurfaceKernels,
) -> Result<(CheckLine, Value), String> {
    let x_g: Vec<f32> = linspace(-2.0, 2.0, 41).into_iter().map(|v| v as f32).collect();
    let y_g: Vec<f32> = linspace(-1.0, 1.0, 21).into_iter().map(|v| v as f32).collect();
    let nx = x_g.len();
    let ny = y_g.len();
    let eta_zero = vec![0.0_f32; nx * ny];
    let q_id = [1.0, 0.0, 0.0, 0.0];
    let piv0 = [0.0, 0.0, 0.0];

    // 1. Submerged & half-submerged sphere (a = 0.25)
    let a = 0.25_f64;
    let sph_mesh = make_sphere_mesh(a, 32, 64);
    let mut sph_tris = pack_surf_tris_from_mesh(&sph_mesh, false);
    for t in &mut sph_tris {
        t.flags = 0;
    }
    let hyd_sub = eval_unit_clip_hyd(
        rt,
        surf_k,
        &sph_tris,
        &eta_zero,
        &x_g,
        &y_g,
        [0.0, 0.0, -0.50],
        piv0,
        q_id,
    )?;
    let v_ex = (4.0 / 3.0) * PI * a.powi(3);
    let fz_ex = RHO * GRAV * v_ex;
    let v_sub_got = hyd_sub.volume as f64;
    let err_sub = (v_sub_got - v_ex).abs() / v_ex;
    let err_fz_sub = ((hyd_sub.force.z as f64) - fz_ex).abs() / fz_ex;
    let sym_sub = max_or_nan(
        (hyd_sub.force.x as f64).abs(),
        (hyd_sub.moment.y as f64).abs(),
    );
    let ok_sub = err_sub.is_finite()
        && err_sub < 0.005
        && err_fz_sub.is_finite()
        && err_fz_sub < 0.005
        && sym_sub.is_finite()
        && sym_sub < 1.0e-4;

    let hyd_half = eval_unit_clip_hyd(
        rt,
        surf_k,
        &sph_tris,
        &eta_zero,
        &x_g,
        &y_g,
        [0.0, 0.0, 0.0],
        piv0,
        q_id,
    )?;
    let v_half_got = hyd_half.volume as f64;
    let err_half = (v_half_got - 0.5 * v_ex).abs() / (0.5 * v_ex);
    let ok_half = err_half.is_finite() && err_half < 0.005;

    // 2. Floating Wigley (L=2, B=0.2, T=0.125, F=0.125): calm + raised + tilted + heaved + green water
    let wig_tris = make_wigley_surf_tris(2.0, 0.2, 0.125, 0.125, 64, 24);

    let hyd_calm = eval_unit_clip_hyd(
        rt,
        surf_k,
        &wig_tris,
        &eta_zero,
        &x_g,
        &y_g,
        [0.0, 0.0, 0.0],
        piv0,
        q_id,
    )?;
    let v_wig_ex = (4.0 / 9.0) * 2.0 * 0.2 * 0.125;
    let v_wig_got = hyd_calm.volume as f64;
    let err_wig = (v_wig_got - v_wig_ex).abs() / v_wig_ex;
    let s_wig_calm = hyd_calm.wettedArea as f64;
    let ok_calm = err_wig.is_finite()
        && err_wig < 0.003
        && (hyd_calm.force.x as f64).abs() < 1.0e-4
        && (hyd_calm.moment.y as f64).abs() < 1.0e-4
        && hyd_calm.greenWater == 0.0;

    // Raised waterplane eta = +0.025 -> dS = 0.025 * waterline perimeter
    let eta_up = vec![0.025_f32; nx * ny];
    let hyd_up = eval_unit_clip_hyd(
        rt,
        surf_k,
        &wig_tris,
        &eta_up,
        &x_g,
        &y_g,
        [0.0, 0.0, 0.0],
        piv0,
        q_id,
    )?;
    let xs_wl = linspace(-1.0, 1.0, 4001);
    let mut perim_ex = 0.0_f64;
    for w in xs_wl.windows(2) {
        let f0 = (1.0 + (-0.2 * w[0]).powi(2)).sqrt();
        let f1 = (1.0 + (-0.2 * w[1]).powi(2)).sqrt();
        perim_ex += 0.5 * (f0 + f1) * (w[1] - w[0]);
    }
    perim_ex *= 2.0;
    let ds_ex = 0.025 * perim_ex;
    let ds_got = (hyd_up.wettedArea as f64) - s_wig_calm;
    let err_ds = (ds_got - ds_ex).abs() / ds_ex;
    let ok_up = err_ds.is_finite() && err_ds < 0.005 && hyd_up.greenWater == 0.0;

    // Spatially varying tilted waterplane eta(x, y) = 0.04 * x
    let mut eta_tilt = vec![0.0_f32; nx * ny];
    for i in 0..nx {
        let ev = 0.04_f32 * x_g[i];
        for j in 0..ny {
            eta_tilt[i * ny + j] = ev;
        }
    }
    let hyd_tilt = eval_unit_clip_hyd(
        rt,
        surf_k,
        &wig_tris,
        &eta_tilt,
        &x_g,
        &y_g,
        [0.0, 0.0, 0.0],
        piv0,
        q_id,
    )?;
    let ok_tilt = hyd_tilt.greenWater == 0.0
        && (hyd_tilt.wettedArea as f64).is_finite()
        && ((hyd_tilt.wettedArea as f64) - s_wig_calm).abs() < 5.0e-3
        && (hyd_tilt.moment.y as f64).is_finite()
        && (hyd_tilt.moment.y as f64) < -0.2;

    // Heaved Wigley (sink dz = -0.025 m)
    let hyd_sink = eval_unit_clip_hyd(
        rt,
        surf_k,
        &wig_tris,
        &eta_zero,
        &x_g,
        &y_g,
        [0.0, 0.0, -0.025],
        piv0,
        q_id,
    )?;
    let v_sink_ex = v_wig_ex + 0.025 * (2.0 / 3.0) * 2.0 * 0.2;
    let err_sink = ((hyd_sink.volume as f64) - v_sink_ex).abs() / v_sink_ex;
    let ok_sink = err_sink.is_finite() && err_sink < 0.003 && hyd_sink.greenWater == 0.0;

    // Green water check (submerged deck)
    let hyd_gw = eval_unit_clip_hyd(
        rt,
        surf_k,
        &wig_tris,
        &eta_zero,
        &x_g,
        &y_g,
        [0.0, 0.0, -0.15],
        piv0,
        q_id,
    )?;
    let ok_gw = hyd_gw.greenWater.is_finite() && hyd_gw.greenWater > 0.0;

    // 3. Transom box exact geometry check: L=1.0, B=0.20, T=0.10, F=0.05
    let xs_box = [-0.5_f64, 0.0, 0.5];
    let zs_box = [-0.10_f64, 0.0, 0.05];
    let hb_box = [0.10_f64; 9];
    let box_mesh = offset_table_to_mesh("transom_box_6_1", &xs_box, &zs_box, &hb_box, None)?;
    let box_tris = pack_surf_tris_from_mesh(&box_mesh, false);
    let hyd_box = eval_unit_clip_hyd(
        rt,
        surf_k,
        &box_tris,
        &eta_zero,
        &x_g,
        &y_g,
        [0.0, 0.0, 0.0],
        piv0,
        q_id,
    )?;
    let v_box_ex = 1.0 * 0.20 * 0.10;
    let a_tr_ex = 0.20 * 0.10;
    let t_tr_ex = 0.10;
    let v_box_got = hyd_box.volume as f64;
    let ok_box = v_box_got.is_finite()
        && (v_box_got - v_box_ex).abs() < 1.0e-6
        && (hyd_box.transomArea as f64).is_finite()
        && ((hyd_box.transomArea as f64) - a_tr_ex).abs() < 1.0e-6
        && (hyd_box.transomDepth as f64).is_finite()
        && ((hyd_box.transomDepth as f64) - t_tr_ex).abs() < 1.0e-6
        && (hyd_box.force.x as f64).is_finite()
        && (hyd_box.force.x as f64).abs() < 1.0e-5;

    let ok = ok_sub && ok_half && ok_calm && ok_up && ok_tilt && ok_sink && ok_gw && ok_box;
    let chk = CheckLine::check(
        ok,
        format!(
            "Test 6.1 Clipping & Hydrostatics: sph={:.3}% half={:.3}% wig={:.3}% (Fx={:.1e},My={:.1e}) dS={:.3}% tilt_My={:+.3} sink={:.3}% GW={:.0} box_V_err={:.1e} box_Atr={:.4}/{:.4} box_Ttr={:.3}/{:.3}",
            err_sub * 100.0,
            err_half * 100.0,
            err_wig * 100.0,
            hyd_calm.force.x,
            hyd_calm.moment.y,
            err_ds * 100.0,
            hyd_tilt.moment.y,
            err_sink * 100.0,
            hyd_gw.greenWater,
            (v_box_got - v_box_ex).abs(),
            hyd_box.transomArea,
            a_tr_ex,
            hyd_box.transomDepth,
            t_tr_ex,
        ),
    );
    let val = json!({
        "sphere_vol_m3": v_sub_got,
        "sphere_vol_exact_m3": v_ex,
        "half_sphere_vol_m3": v_half_got,
        "half_sphere_vol_exact_m3": 0.5 * v_ex,
        "wigley_vol_m3": v_wig_got,
        "wigley_vol_exact_m3": v_wig_ex,
        "transom_box_vol_m3": v_box_got,
        "transom_box_vol_exact_m3": v_box_ex,
    });
    Ok((chk, val))
}

// ============================================================================
// Test 6.2: Degree-3 Harmonic WLS Exactness on Stretched Curved 3D Grid
// ============================================================================

fn harm_phi_grad_hess(x: f64, y: f64, z: f64) -> (f64, [f64; 3], [[f64; 3]; 3]) {
    let phi = 0.4 + 0.7 * x - 0.5 * y + 0.3 * z
        + 0.6 * x * y
        - 0.4 * y * z
        + 0.5 * z * x
        + 0.35 * (x * x - y * y)
        - 0.25 * (y * y - z * z)
        + 0.3 * x * y * z
        + 0.15 * (x.powi(3) - 3.0 * x * y * y)
        + 0.12 * z * (2.0 * z * z - 3.0 * x * x - 3.0 * y * y);
    let gx = 0.7 + 0.6 * y + 0.5 * z + 0.7 * x + 0.3 * y * z
        + 0.15 * (3.0 * x * x - 3.0 * y * y)
        - 0.72 * x * z;
    let gy = -0.5 + 0.6 * x - 0.4 * z - 1.2 * y + 0.3 * x * z - 0.9 * x * y - 0.72 * y * z;
    let gz =
        0.3 - 0.4 * y + 0.5 * x + 0.5 * z + 0.3 * x * y + 0.12 * (6.0 * z * z - 3.0 * x * x - 3.0 * y * y);
    let h = [
        [
            0.7 + 0.9 * x - 0.72 * z,
            0.6 - 0.9 * y + 0.3 * z,
            0.5 + 0.3 * y - 0.72 * x,
        ],
        [
            0.6 - 0.9 * y + 0.3 * z,
            -1.2 - 0.9 * x - 0.72 * z,
            -0.4 + 0.3 * x - 0.72 * y,
        ],
        [
            0.5 + 0.3 * y - 0.72 * x,
            -0.4 + 0.3 * x - 0.72 * y,
            0.5 + 1.44 * z,
        ],
    ];
    (phi, [gx, gy, gz], h)
}

fn test_6_2_harmonic_wls_exactness(
    rt: &Runtime,
    surf_k: &HullwaveSurfaceKernels,
) -> Result<(CheckLine, Value), String> {
    let _pool = AutoreleasePool::new();
    let xg_l = geomspace(1.2, 0.55, 8);
    let xg_c = linspace(-0.5, 0.5, 21);
    let xg_r = geomspace(0.55, 1.2, 8);
    let mut xg = Vec::with_capacity(xg_l.len() - 1 + xg_c.len() + xg_r.len() - 1);
    for &v in &xg_l[..xg_l.len() - 1] {
        xg.push(-v);
    }
    xg.extend_from_slice(&xg_c);
    xg.extend_from_slice(&xg_r[1..]);

    let yg_l = geomspace(0.8, 0.40, 6);
    let yg_c = linspace(-0.35, 0.35, 15);
    let yg_r = geomspace(0.40, 0.8, 6);
    let mut yg = Vec::with_capacity(yg_l.len() - 1 + yg_c.len() + yg_r.len() - 1);
    for &v in &yg_l[..yg_l.len() - 1] {
        yg.push(-v);
    }
    yg.extend_from_slice(&yg_c);
    yg.extend_from_slice(&yg_r[1..]);

    let nz = 21usize;
    let nx = xg.len();
    let ny = yg.len();
    let h_depth = 1.0_f64;
    let sig = sigma_nodes_stretched(nz, 1.05);

    let mut eta_2d = vec![0.0_f32; nx * ny];
    let mut phi_s_2d = vec![0.0_f32; nx * ny];
    let mut phi_3d = vec![0.0_f32; nx * ny * nz];
    let mut cut_data = vec![SurfCut::default(); nx * ny * nz];

    let a_wls = 0.20_f64;
    let xc_wls = [0.0_f64, 0.0, -0.35];

    for i in 0..nx {
        for j in 0..ny {
            let ij = i * ny + j;
            let eij = 0.03 * (2.5 * xg[i]).cos() * (1.8 * yg[j]).cos();
            eta_2d[ij] = eij as f32;
            phi_s_2d[ij] = harm_phi_grad_hess(xg[i], yg[j], eij).0 as f32;
            for k in 0..nz {
                let idx = ij * nz + k;
                let pz = -h_depth + (sig[k] + 1.0) * (eij + h_depth);
                let sdf = ((xg[i] - xc_wls[0]).powi(2)
                    + (yg[j] - xc_wls[1]).powi(2)
                    + (pz - xc_wls[2]).powi(2))
                .sqrt()
                    - a_wls;
                cut_data[idx].phiSdf = sdf as f32;
                if k + 1 < nz && sdf > 0.0 {
                    cut_data[idx].act = 1.0;
                    phi_3d[idx] = harm_phi_grad_hess(xg[i], yg[j], pz).0 as f32;
                }
            }
        }
    }

    let sph_mesh = make_sphere_mesh(a_wls, 16, 32);
    let nq = sph_mesh.tris.len();
    let mut queries = Vec::with_capacity(nq);
    let mut ex_phi = Vec::with_capacity(nq);
    let mut ex_grad = Vec::with_capacity(nq);
    let mut ex_hn = Vec::with_capacity(nq);
    let mut ex_hd = Vec::with_capacity(nq);
    let mut ex_ho = Vec::with_capacity(nq);

    for t in &sph_mesh.tris {
        let cx = ((t[0] + t[3] + t[6]) as f64) / 3.0;
        let cy = ((t[1] + t[4] + t[7]) as f64) / 3.0;
        let cz = ((t[2] + t[5] + t[8]) as f64) / 3.0;
        let r = (cx * cx + cy * cy + cz * cz).sqrt().max(1.0e-30);
        let n_q = [cx / r, cy / r, cz / r];
        let p_q = [
            xc_wls[0] + a_wls * n_q[0],
            xc_wls[1] + a_wls * n_q[1],
            xc_wls[2] + a_wls * n_q[2],
        ];
        let (pv, gv, hv) = harm_phi_grad_hess(p_q[0], p_q[1], p_q[2]);
        let gn = gv[0] * n_q[0] + gv[1] * n_q[1] + gv[2] * n_q[2];
        ex_phi.push(pv);
        ex_grad.push(gv);
        ex_hn.push([
            hv[0][0] * n_q[0] + hv[0][1] * n_q[1] + hv[0][2] * n_q[2],
            hv[1][0] * n_q[0] + hv[1][1] * n_q[1] + hv[1][2] * n_q[2],
            hv[2][0] * n_q[0] + hv[2][1] * n_q[1] + hv[2][2] * n_q[2],
        ]);
        ex_hd.push([hv[0][0], hv[1][1], hv[2][2]]);
        ex_ho.push([hv[0][1], hv[0][2], hv[1][2]]);
        queries.push(SurfWlsQuery {
            pos: surf_v3(p_q),
            norm: surf_v3(n_q),
            gn: gn as f32,
            active: 1.0,
        });
    }

    let xg_f32: Vec<f32> = xg.iter().map(|&v| v as f32).collect();
    let yg_f32: Vec<f32> = yg.iter().map(|&v| v as f32).collect();
    let sig_f32: Vec<f32> = sig.iter().map(|&v| v as f32).collect();

    let bq = rt.buffer_from_slice(&queries).map_err(|e| e.to_string())?;
    let bphi = rt.buffer_from_slice(&phi_3d).map_err(|e| e.to_string())?;
    let bcut = rt.buffer_from_slice(&cut_data).map_err(|e| e.to_string())?;
    let beta = rt.buffer_from_slice(&eta_2d).map_err(|e| e.to_string())?;
    let bphis = rt.buffer_from_slice(&phi_s_2d).map_err(|e| e.to_string())?;
    let bx = rt.buffer_from_slice(&xg_f32).map_err(|e| e.to_string())?;
    let by = rt.buffer_from_slice(&yg_f32).map_err(|e| e.to_string())?;
    let bsig = rt.buffer_from_slice(&sig_f32).map_err(|e| e.to_string())?;
    let bshape_r = rt.alloc_zeroed::<i32>(nq * 15).map_err(|e| e.to_string())?;
    let bshape_a = rt.alloc_zeroed::<i32>(nq * 240).map_err(|e| e.to_string())?;

    let wls_out = surf_k
        .hw_wls_eval_f32(
            &bq,
            &bphi,
            &bcut,
            &beta,
            &bphis,
            &bx,
            &by,
            &bsig,
            &bshape_r,
            &bshape_a,
            h_depth as f32,
            2.5_f32,
            surf_v3([0.0, 0.0, 0.0]),
            surf_v3([0.0, 0.0, 0.0]),
            surf_quat([1.0, 0.0, 0.0, 0.0]),
            0.0_f32,
            SurfTup2Outer {
                _1: nx as i32,
                _2: SurfTup2 {
                    _1: ny as i32,
                    _2: nz as i32,
                },
            },
        )
        .map_err(|e| e.to_string())?
        .to_vec();

    let mut n_ok = 0usize;
    let mut phi_err = 0.0_f64;
    let mut grad_err = 0.0_f64;
    let mut hn_err = 0.0_f64;
    let mut hd_err = 0.0_f64;
    let mut ho_err = 0.0_f64;
    let vec3_err = |v: SurfVec3, ex: [f64; 3]| -> f64 {
        let dx = (v.x as f64) - ex[0];
        let dy = (v.y as f64) - ex[1];
        let dz = (v.z as f64) - ex[2];
        (dx * dx + dy * dy + dz * dz).sqrt()
    };

    for (q, r) in wls_out.iter().enumerate() {
        if r.ok == 1 {
            n_ok += 1;
        }
        phi_err = max_or_nan(phi_err, ((r.phiVal as f64) - ex_phi[q]).abs());
        grad_err = max_or_nan(grad_err, vec3_err(r.gradPhi, ex_grad[q]));
        hn_err = max_or_nan(hn_err, vec3_err(r.hessN, ex_hn[q]));
        hd_err = max_or_nan(hd_err, vec3_err(r.hessDiag, ex_hd[q]));
        ho_err = max_or_nan(ho_err, vec3_err(r.hessOff, ex_ho[q]));
    }

    let ok = nq > 0
        && n_ok == nq
        && phi_err.is_finite()
        && phi_err < 1.0e-6
        && grad_err.is_finite()
        && grad_err < 1.0e-5
        && hn_err.is_finite()
        && hn_err < 1.0e-4
        && hd_err.is_finite()
        && hd_err < 1.0e-4
        && ho_err.is_finite()
        && ho_err < 1.0e-4;
    let chk = CheckLine::check(
        ok,
        format!(
            "Test 6.2 Harmonic WLS Exactness (NQ={nq}): ok={n_ok}/{nq}, phi={phi_err:.2e} (<1e-6), grad={grad_err:.2e} (<1e-5), H*n={hn_err:.2e} (<1e-4), Hd={hd_err:.2e}, Ho={ho_err:.2e}"
        ),
    );
    let val = json!({
        "nq": nq,
        "n_ok": n_ok,
        "phi_err": phi_err,
        "grad_err": grad_err,
        "hn_err": hn_err,
    });
    Ok((chk, val))
}

// ============================================================================
// Test 6.3: Submerged Sphere Added Mass A_33 & Coupled Release
// ============================================================================

fn test_6_3_sphere_added_mass_and_release(
    coupled: &HullwaveCoupledSolver,
) -> Result<(CheckLine, Value), String> {
    let a = SPHERE_A_RAD;
    let zc = -1.20_f64;
    let h = 2.50_f64;
    let x = stretched_nodes(-2.5, 2.5, 0.035, (-0.35, 0.35), 1.12);
    let y = stretched_nodes(-2.5, 2.5, 0.035, (-0.35, 0.35), 1.12);
    let sig = sigma_nodes_stretched(50, 1.04);
    let tank = TankGridSpec {
        x,
        y,
        sig,
        h_depth: h,
        eps_scale: 0.35,
        nu_max: 0.0,
        sponge_xmin: 0.0,
        sponge_xmax: 0.0,
        sponge_ymin: 0.0,
        sponge_ymax: 0.0,
    };
    let brick = bake_analytic_sphere_brick(a, 0.005);
    let sph_mesh = make_sphere_mesh(a, 24, 48);

    let v_ex = (4.0 / 3.0) * PI * a.powi(3);
    let a33_ex = 0.5 * RHO * v_ex;
    let mass = 0.2 * RHO * v_ex;
    let ib_val = 0.4 * mass * a * a;
    let a3_ex = (RHO * v_ex - mass) * GRAV / (mass + a33_ex);

    let rigid = TdRigidSpec {
        cg0: [0.0, 0.0, zc],
        pivot: [0.0, 0.0, 0.0],
        mass_kg: mass,
        inertia_b: [ib_val, ib_val, ib_val],
        dof_mask: 4, // heave free only
        ..TdRigidSpec::default()
    };

    let mut surf_a33 = f64::NAN;
    let mut surf_a3 = f64::NAN;
    let mut surf_err_a33 = f64::NAN;
    let mut surf_err_a3 = f64::NAN;
    let mut surf_wls_ok = false;
    let mut cut_err_a33 = f64::NAN;
    let mut pcg_fb = 0usize;

    for use_sw in [false, true] {
        let cfg = CoupledSeakeepingConfig {
            speed: 0.0,
            rho: RHO,
            grav: GRAV,
            upwind: 1.0,
            transom_mode: TransomMode::Wet,
            rtol: 1.0e-7,
            max_pcg_it: 40,
            dt: 0.01,
            steps: 4,
            superpose_waves: false,
            use_surface_wls: use_sw,
            ..CoupledSeakeepingConfig::default()
        };
        let mut last_a33 = f64::NAN;
        let mut last_f0_z = f64::NAN;
        let (rep, _) = coupled.rollout_with_observer(
            &tank,
            &brick,
            Some(&sph_mesh),
            None,
            &rigid,
            &[],
            &cfg,
            |snap| {
                last_a33 = snap.added_mass[2 * 6 + 2];
                last_f0_z = snap.f0_hydro[2];
            },
        )?;
        pcg_fb += rep.diagnostics.pcg_fallbacks;
        let a3 = (last_f0_z - mass * GRAV) / (mass + last_a33);
        let err_a33 = (last_a33 - a33_ex).abs() / a33_ex * 100.0;
        let err_a3 = (a3 - a3_ex).abs() / a3_ex * 100.0;
        if use_sw {
            surf_a33 = last_a33;
            surf_a3 = a3;
            surf_err_a33 = err_a33;
            surf_err_a3 = err_a3;
            surf_wls_ok = rep.diagnostics.last_n_wet > 0
                && rep.diagnostics.last_n_ok == rep.diagnostics.last_n_wet;
        } else {
            cut_err_a33 = err_a33;
        }
    }

    let ok = surf_err_a33.is_finite()
        && surf_err_a33 < 5.0
        && surf_err_a3.is_finite()
        && surf_err_a3 < 5.0
        && surf_wls_ok
        && pcg_fb == 0;
    let chk = CheckLine::check(
        ok,
        format!(
            "Test 6.3 Sphere Added Mass & Release: A33={surf_a33:.3} kg (ex {a33_ex:.3}, err={surf_err_a33:.2}% <5%, cut={cut_err_a33:.2}%), a3={surf_a3:.3} m/s^2 (ex {a3_ex:.3}, err={surf_err_a3:.2}% <5%), wls_ok={surf_wls_ok}, pcg_fb={pcg_fb}"
        ),
    );
    let val = json!({
        "A33_surface_kg": surf_a33,
        "A33_exact_kg": a33_ex,
        "a3_surface_m_s2": surf_a3,
        "a3_exact_m_s2": a3_ex,
    });
    Ok((chk, val))
}

// ============================================================================
// Test 6.4: Kajitani (1983) Wigley Steady Wave Drag (Captive + Free 2-DOF)
// ============================================================================

fn test_6_4_wigley_steady_kajitani(
    steady: &HullwaveForwardSolver,
    full: bool,
) -> Result<(CheckLine, Value), String> {
    let (l, b, t, f_fb) = (2.0_f64, 0.2_f64, 0.125_f64, 0.125_f64);
    let s0 = wigley_wetted_area(l, b, t);
    let v_ex = (4.0 / 9.0) * l * b * t;
    let a_wp = (2.0 / 3.0) * l * b;
    let i_l = (1.0 / 30.0) * b * l.powi(3);

    let (wig_mesh, brick) =
        build_wigley_mesh_and_brick("wigley_6_4", l, b, t, f_fb, 48, 8, 8, 0.005)?;
    let (x_w, y_w, sig_w, h_w) = build_wigley_grid_face_aligned(0.025);
    let tank = TankGridSpec {
        x: x_w,
        y: y_w,
        sig: sig_w,
        h_depth: h_w,
        eps_scale: 0.35,
        nu_max: 4.0,
        sponge_xmin: 1.2,
        sponge_xmax: 1.2,
        sponge_ymin: 1.2,
        sponge_ymax: 1.2,
    };

    let kaj_all: &[(f64, f64)] = &[
        (0.250, 1.03),
        (0.267, 1.12),
        (0.289, 1.47),
        (0.316, 1.75),
        (0.354, 1.72),
        (0.408, 2.69),
    ];
    let speeds: Vec<(f64, f64)> = if full {
        kaj_all.to_vec()
    } else {
        vec![(0.250, 1.03), (0.316, 1.75), (0.408, 2.69)]
    };

    let mut captive_rows = Vec::with_capacity(speeds.len());
    let mut all_conv = true;
    let mut all_wls = true;
    let mut pcg_fb = 0usize;
    let mut summary_parts = Vec::with_capacity(speeds.len());

    for &(fn_val, cw_ref) in &speeds {
        let u = fn_val * (GRAV * l).sqrt();
        let cfg = ForwardSteadyConfig {
            steady: SteadyWaveConfig {
                speed: u,
                rho: RHO,
                grav: GRAV,
                free_2dof: false,
                waterline_length_m: Some(l),
                wetted_area_m2: Some(0.0),
                ..SteadyWaveConfig::default()
            },
            transom_mode: TransomMode::Wet,
            rtol: 1.0e-7,
            max_pcg_it: 120,
            max_outer: 2,
            max_inner: 35,
            tol: 2.0e-5,
            rel_tol: 3.0e-3,
            use_surface_forces: true,
            ..ForwardSteadyConfig::default()
        };
        let rep = steady.eval_steady(&tank, &brick, Some(&wig_mesh), &cfg)?;
        pcg_fb += rep.diagnostics.pcg_fallbacks;
        let q_dyn = 0.5 * RHO * u * u * s0;
        let cw_cut = (rep.diagnostics.cutcell_wave_drag_n / q_dyn) * 1.0e3;
        let cw_surf = (rep
            .diagnostics
            .surface_wave_drag_n
            .unwrap_or(rep.result.wave_drag_n)
            / q_dyn)
            * 1.0e3;
        let n_wet = rep.diagnostics.n_wet_tris;
        let n_ok = rep.diagnostics.n_wls_ok;
        all_conv &= rep.diagnostics.converged;
        all_wls &= n_wet > 0 && (n_ok as f64) >= 0.98 * (n_wet as f64);
        summary_parts.push(format!("Fn={fn_val:.3}:{cw_surf:.2}/{cw_ref:.2}"));
        captive_rows.push(json!({
            "Fn": fn_val,
            "Cw_surf_e3": cw_surf,
            "Cw_cut_e3": cw_cut,
            "Cw_efd_e3": cw_ref,
        }));
    }

    // Free heave + pitch equilibrium at Fn = 0.30 (cut-cell vs surface+WLS)
    let u30 = 0.30 * (GRAV * l).sqrt();
    let zg0 = -0.02_f64;
    let mut free_surf = (f64::NAN, f64::NAN, f64::NAN, false);
    for use_sf in [false, true] {
        let cfg = ForwardSteadyConfig {
            steady: SteadyWaveConfig {
                speed: u30,
                rho: RHO,
                grav: GRAV,
                free_2dof: true,
                mass_kg: Some(RHO * v_ex),
                a_wp: Some(a_wp),
                i_l: Some(i_l),
                waterline_length_m: Some(l),
                wetted_area_m2: Some(0.0),
                pose: HullPoseSpec {
                    cg: [0.0, 0.0, zg0],
                    pivot: [0.0, 0.0, zg0],
                    ..HullPoseSpec::default()
                },
                ..SteadyWaveConfig::default()
            },
            transom_mode: TransomMode::Wet,
            rtol: 1.0e-7,
            max_pcg_it: 120,
            max_outer: 2,
            max_inner: 35,
            tol: 2.0e-5,
            rel_tol: 3.0e-3,
            use_surface_forces: use_sf,
            ..ForwardSteadyConfig::default()
        };
        let rep = steady.eval_steady(&tank, &brick, Some(&wig_mesh), &cfg)?;
        pcg_fb += rep.diagnostics.pcg_fallbacks;
        if use_sf {
            let q_dyn = 0.5 * RHO * u30 * u30 * s0;
            let cw = (rep.result.wave_drag_n / q_dyn) * 1.0e3;
            let sink_mm = rep.result.sinkage_m * 1.0e3;
            let trim_deg = rep.result.trim_deg;
            free_surf = (cw, sink_mm, trim_deg, rep.diagnostics.converged);
        }
    }

    let ok_free = free_surf.3
        && free_surf.1.is_finite()
        && free_surf.1 > -15.0
        && free_surf.1 < -1.0;
    let ok = all_conv && all_wls && ok_free && pcg_fb == 0;
    let chk = CheckLine::check(
        ok,
        format!(
            "Test 6.4 Kajitani Wigley Steady: {} | free Fn=0.30 Cw={:.3} sink={:+.2}mm trim={:+.3}deg, conv={all_conv}/{}, wls={all_wls}, pcg_fb={pcg_fb}",
            summary_parts.join(", "),
            free_surf.0,
            free_surf.1,
            free_surf.2,
            free_surf.3,
        ),
    );
    let val = json!({
        "captive": captive_rows,
        "free_fn030": {
            "Cw_surf_e3": free_surf.0,
            "sink_mm": free_surf.1,
            "trim_deg": free_surf.2,
        },
    });
    Ok((chk, val))
}

// ============================================================================
// Test 6.5: Wigley IV Head-Wave Seakeeping RAOs
// ============================================================================

fn test_6_5_wigley_iv_seakeeping_raos(
    coupled: &HullwaveCoupledSolver,
    full: bool,
) -> Result<(CheckLine, Value), String> {
    let (l, b, t, f_fb, h) = (3.0_f64, 0.6_f64, 0.1875_f64, 0.25_f64, 0.55_f64);
    let v_ex = (4.0 / 9.0) * l * b * t;
    let mass = RHO * v_ex;
    let k_yy = 0.25 * l;
    let inertia_b = [mass * (0.3 * b).powi(2), mass * k_yy * k_yy, mass * k_yy * k_yy];
    let fn_val = 0.20_f64;
    let u = fn_val * (GRAV * l).sqrt();

    let lam_refs: Vec<(f64, f64, f64)> = if full {
        vec![(1.00, 0.85, 1.01), (1.25, 0.68, 1.16), (1.50, 0.71, 1.04)]
    } else {
        vec![(1.25, 0.68, 1.16)]
    };

    let (wig_mesh, brick) =
        build_wigley_mesh_and_brick("wigley_iv_6_5", l, b, t, f_fb, 48, 8, 8, 0.006)?;
    let tank = TankGridSpec {
        x: stretched_nodes(-7.0, 6.5, 0.065, (-2.0, 2.0), 1.10),
        y: stretched_nodes(-3.0, 3.0, 0.065, (-0.65, 0.65), 1.10),
        sig: sigma_nodes_stretched(16, 1.06),
        h_depth: h,
        eps_scale: 0.35,
        nu_max: 10.0,
        sponge_xmin: 4.0,
        sponge_xmax: 4.0,
        sponge_ymin: 1.8,
        sponge_ymax: 1.8,
    };

    let rigid = TdRigidSpec {
        cg0: [0.0, 0.0, 0.0],
        pivot: [0.0, 0.0, 0.0],
        mass_kg: mass,
        inertia_b,
        dof_mask: 4 | 16, // heave + pitch
        ..TdRigidSpec::default()
    };

    let mut cases = Vec::with_capacity(lam_refs.len());
    let mut all_ok = true;
    let mut pcg_fb = 0usize;
    let mut parts = Vec::with_capacity(lam_refs.len());

    for &(lam_l, ref_h, ref_p) in &lam_refs {
        let lam = lam_l * l;
        let k_w = 2.0 * PI / lam;
        let om0 = (GRAV * k_w * (k_w * h).tanh()).sqrt();
        let om_e = om0 + k_w * u;
        let t_e = 2.0 * PI / om_e;
        let amp = 0.02_f64;

        let dt = 0.018_f64.min(t_e / 48.0);
        let n_steps = (6.0 * t_e / dt).round() as usize;
        let wave = [TdWaveSpec {
            amp_m: amp,
            wavelength_m: lam,
            heading_deg: 180.0,
            phase_rad: 0.0,
        }];

        for use_sw in [false, true] {
            let cfg = CoupledSeakeepingConfig {
                speed: u,
                rho: RHO,
                grav: GRAV,
                upwind: 1.0,
                transom_mode: TransomMode::Wet,
                rtol: 1.0e-7,
                max_pcg_it: 40,
                t_fade: t_e,
                dt,
                steps: n_steps,
                superpose_waves: true,
                use_surface_wls: use_sw,
                ..CoupledSeakeepingConfig::default()
            };
            let mut ts = Vec::with_capacity(n_steps);
            let mut zs = Vec::with_capacity(n_steps);
            let mut ths = Vec::with_capacity(n_steps);
            let (rep, _) = coupled.rollout_with_frame_observer(
                &tank,
                &brick,
                Some(&wig_mesh),
                None,
                &rigid,
                &wave,
                &cfg,
                |_| {},
                |fr| {
                    ts.push(fr.t_end);
                    zs.push(fr.x_g[2]);
                    ths.push(2.0 * fr.quat[2].atan2(fr.quat[0]));
                },
            )?;
            pcg_fb += rep.diagnostics.pcg_fallbacks;

            let t_cut = ts.last().copied().unwrap_or(0.0) - 2.0 * t_e;
            let idx: Vec<usize> = ts
                .iter()
                .enumerate()
                .filter_map(|(i, &ti)| (ti >= t_cut).then_some(i))
                .collect();
            let tm: Vec<f64> = idx.iter().map(|&i| ts[i]).collect();
            let zm: Vec<f64> = idx.iter().map(|&i| zs[i]).collect();
            let pm: Vec<f64> = idx.iter().map(|&i| ths[i]).collect();
            let rao_h = harmonic_fit(&tm, &zm, om_e)?.0 / amp;
            let rao_p = harmonic_fit(&tm, &pm, om_e)?.0 / (k_w * amp);

            if use_sw {
                let phys_ok = rao_h.is_finite()
                    && rao_h > 0.35
                    && rao_h < 1.6
                    && rao_p.is_finite()
                    && rao_p > 0.5
                    && rao_p < 1.7;
                all_ok &= phys_ok;
                parts.push(format!(
                    "lam/L={lam_l:.2}: z/A={rao_h:.3}({ref_h:.2}) th/kA={rao_p:.3}({ref_p:.2})"
                ));
                cases.push(json!({
                    "lam_over_L": lam_l,
                    "heave_rao_surface": rao_h,
                    "heave_rao_hw_ref": ref_h,
                    "pitch_rao_surface": rao_p,
                    "pitch_rao_hw_ref": ref_p,
                }));
            }
        }
    }

    let ok = all_ok && pcg_fb <= 20;
    let chk = CheckLine::check(
        ok,
        format!("Test 6.5 Wigley IV Seakeeping RAOs: {}, pcg_fb={pcg_fb}", parts.join("; ")),
    );
    let val = json!({ "cases": cases });
    Ok((chk, val))
}

// ============================================================================
// Test 6.7: Southampton NPL 4b Transom-Stern Hull (Molland 1994)
// ============================================================================

struct Npl4bHullData {
    l_m: f64,
    b_m: f64,
    t_m: f64,
    vol_ref_m3: f64,
    a_wp: f64,
    i_l: f64,
    mesh: MeshArtifact,
    brick: SdfBrickArtifact,
}

fn load_npl4b_hull_data(repo_root: &Path) -> Result<Npl4bHullData, String> {
    let r71 = load_json(repo_root, "validation/literature/southampton_npl_r71.json")?;
    let l_m = r71["L_m"].as_f64().ok_or("missing NPL L_m")?;
    let m4b = &r71["models"]["4b"];
    let lb = m4b["LB"].as_f64().ok_or("missing NPL 4b LB")?;
    let bt = m4b["BT"].as_f64().ok_or("missing NPL 4b BT")?;
    let cb = r71["Cb"].as_f64().ok_or("missing NPL Cb")?;
    let b_m = l_m / lb;
    let t_m = b_m / bt;
    let vol_ref_m3 = cb * l_m * b_m * t_m;

    let x_ol: Vec<f64> = r71["x_over_L"]
        .as_array()
        .ok_or("missing x_over_L")?
        .iter()
        .map(|v| v.as_f64().ok_or("non-numeric x_over_L"))
        .collect::<Result<_, _>>()?;
    let z_ot: Vec<f64> = r71["z_over_T"]
        .as_array()
        .ok_or("missing z_over_T")?
        .iter()
        .map(|v| v.as_f64().ok_or("non-numeric z_over_T"))
        .collect::<Result<_, _>>()?;
    let rows = r71["half_breadth_over_half_beam"]
        .as_array()
        .ok_or("missing half_breadth_over_half_beam")?;
    let nx = x_ol.len();
    let nz = z_ot.len();
    if rows.len() != nx || nx < 2 || nz < 2 {
        return Err("NPL 4b offset table dimensions invalid".to_string());
    }
    let xs_raw: Vec<f64> = x_ol.iter().map(|&s| -0.5 * l_m + s * l_m).collect();
    let zs_raw: Vec<f64> = z_ot.iter().map(|&s| -t_m + s * t_m).collect();
    let mut hb_raw = vec![0.0_f64; nx * nz];
    for (i, rv) in rows.iter().enumerate() {
        let cols = rv.as_array().ok_or("expected row array in NPL 4b")?;
        if cols.len() != nz {
            return Err("NPL 4b col count mismatch".to_string());
        }
        for (k, v) in cols.iter().enumerate() {
            hb_raw[i * nz + k] = 0.5 * b_m * v.as_f64().ok_or("non-numeric NPL 4b hb")?;
        }
    }
    // Flip X to HullWave +x = bow frame
    let x_mid = 0.5 * (xs_raw[0] + xs_raw[nx - 1]);
    let xs_hw: Vec<f64> = xs_raw.iter().rev().map(|&x| x_mid - x).collect();
    let mut hb_hw = vec![0.0_f64; nx * nz];
    for i in 0..nx {
        let src = nx - 1 - i;
        hb_hw[i * nz..(i + 1) * nz].copy_from_slice(&hb_raw[src * nz..(src + 1) * nz]);
    }
    let (a_wp, _, i_l) = compute_waterplane_props(&xs_hw, &zs_raw, &hb_hw);
    let mesh = offset_table_to_mesh("npl4b_6_7", &xs_hw, &zs_raw, &hb_hw, None)?;
    let brick = bake_offset_hull_brick(&xs_hw, &zs_raw, &hb_hw, 0.005, 2)?;
    Ok(Npl4bHullData {
        l_m,
        b_m,
        t_m,
        vol_ref_m3,
        a_wp,
        i_l,
        mesh,
        brick,
    })
}

fn test_6_7_npl4b_transom(
    rt: &Runtime,
    surf_k: &HullwaveSurfaceKernels,
    steady: &HullwaveForwardSolver,
    repo_root: &Path,
) -> Result<(CheckLine, Value), String> {
    let lit = load_json(repo_root, "validation/literature/literature_validation.json")?;
    let mut cr_tbl: BTreeMap<i64, f64> = BTreeMap::new();
    for p in lit["npl_4b_molland_1994"]["cr_e3_table"]
        .as_array()
        .ok_or("missing npl_4b_molland_1994.cr_e3_table")?
    {
        let fn_v = p["Fn"].as_f64().ok_or("missing cr_e3 Fn")?;
        let mono = p["mono"].as_f64().ok_or("missing cr_e3 mono")?;
        cr_tbl.insert((fn_v * 100.0).round() as i64, mono);
    }

    let r71 = load_json(repo_root, "validation/literature/southampton_npl_r71.json")?;
    let mut npl_r71: BTreeMap<i64, (f64, f64)> = BTreeMap::new();
    for rec in r71["records"].as_array().ok_or("missing npl r71 records")? {
        if rec["model"].as_str() == Some("4b") && rec["config"].as_str() == Some("mono") {
            let fn_v = rec["Fn"].as_f64().ok_or("missing r71 Fn")?;
            let ct = rec["CT_e3"].as_f64().ok_or("missing r71 CT_e3")?;
            let tr = rec["trim_deg"].as_f64().ok_or("missing r71 trim_deg")?;
            npl_r71.insert((fn_v * 100.0).round() as i64, (ct, tr));
        }
    }

    let hull = load_npl4b_hull_data(repo_root)?;
    let l = hull.l_m;
    let tris = pack_surf_tris_from_mesh(&hull.mesh, false);
    let x_h: Vec<f32> = linspace(-2.0, 2.0, 41).into_iter().map(|v| v as f32).collect();
    let y_h: Vec<f32> = linspace(-1.0, 1.0, 21).into_iter().map(|v| v as f32).collect();
    let eta0 = vec![0.0_f32; x_h.len() * y_h.len()];
    let hyd0 = eval_unit_clip_hyd(
        rt,
        surf_k,
        &tris,
        &eta0,
        &x_h,
        &y_h,
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
    )?;
    let v0 = hyd0.volume as f64;
    let s0 = hyd0.wettedArea as f64;
    let a_tr0 = hyd0.transomArea as f64;
    let t_tr0 = hyd0.transomDepth as f64;
    let lcb0 = -(hyd0.moment.y as f64) / (hyd0.force.z as f64).max(1.0e-12);
    let v_err_pct = (v0 - hull.vol_ref_m3).abs() / hull.vol_ref_m3 * 100.0;
    let k1_n = ittc78_form_factor_1pk(l, hull.b_m, hull.t_m, v0, 1, None);
    let ok_geom = v_err_pct.is_finite()
        && v_err_pct < 1.0
        && a_tr0.is_finite()
        && a_tr0 > 3.0e-3
        && t_tr0.is_finite()
        && t_tr0 > 0.03;

    // Part A: Captive wet-stagnation vs auto transom BC (Fn = 0.25..0.45)
    let tank_a = build_scaled_isotropic_grid(l, 0.02, 0.40, None);
    let mut cws_auto = Vec::with_capacity(5);
    let mut ok_part_a = true;
    let mut part_a_fail = String::new();
    let mut pcg_fb = 0usize;

    for fn_val in [0.25_f64, 0.30, 0.35, 0.40, 0.45] {
        let u = fn_val * (GRAV * l).sqrt();
        let q_dyn = 0.5 * RHO * u * u * s0;

        let base_cfg = |mode: TransomMode| ForwardSteadyConfig {
            steady: SteadyWaveConfig {
                speed: u,
                rho: RHO,
                grav: GRAV,
                free_2dof: false,
                waterline_length_m: Some(l),
                wetted_area_m2: Some(0.0),
                ..SteadyWaveConfig::default()
            },
            transom_mode: mode,
            rtol: 1.0e-7,
            max_pcg_it: 120,
            max_outer: 3,
            max_inner: 35,
            mixing: 0.75,
            tol: 2.0e-5,
            rel_tol: 3.0e-3,
            use_surface_forces: true,
            ..ForwardSteadyConfig::default()
        };

        let rep_w = steady.eval_steady(&tank_a, &hull.brick, Some(&hull.mesh), &base_cfg(TransomMode::Wet))?;
        let cw_wet = (rep_w
            .diagnostics
            .surface_wave_drag_n
            .unwrap_or(rep_w.result.wave_drag_n)
            / q_dyn)
            * 1.0e3;
        pcg_fb += rep_w.diagnostics.pcg_fallbacks;

        let rep_a = steady.eval_steady(&tank_a, &hull.brick, Some(&hull.mesh), &base_cfg(TransomMode::Auto))?;
        let cw_auto = (rep_a
            .diagnostics
            .surface_wave_drag_n
            .unwrap_or(rep_a.result.wave_drag_n)
            / q_dyn)
            * 1.0e3;
        pcg_fb += rep_a.diagnostics.pcg_fallbacks;

        let n_wet = rep_a.diagnostics.n_wet_tris;
        let n_ok = rep_a.diagnostics.n_wls_ok;
        let pt_ok = rep_a.diagnostics.converged
            && rep_a.diagnostics.rms_m.is_finite()
            && rep_a.diagnostics.rms_m < 3.0e-5
            && cw_wet.is_finite()
            && cw_wet < 0.0
            && cw_auto.is_finite()
            && cw_auto > 0.5
            && n_wet > 0
            && (n_ok as f64) >= 0.98 * (n_wet as f64);
        if !pt_ok && part_a_fail.is_empty() {
            part_a_fail = format!(
                "Fn={fn_val:.2}(conv={},rms={:.2e},wet={cw_wet:+.2},auto={cw_auto:+.2},wls={n_ok}/{n_wet})",
                rep_a.diagnostics.converged, rep_a.diagnostics.rms_m
            );
        }
        ok_part_a &= pt_ok;
        cws_auto.push(cw_auto);
    }
    let ok_rise = cws_auto.len() >= 4
        && cws_auto.iter().all(|v| v.is_finite())
        && cws_auto[0] < cws_auto[2]
        && cws_auto[2] < cws_auto[3];
    if !ok_rise && part_a_fail.is_empty() {
        part_a_fail = format!("non-monotonic rise: {:?}", &cws_auto[..4]);
    }
    ok_part_a &= ok_rise;

    // Part B: Free 2-DOF wet -> transitional -> dry total resistance sweep (Fn = 0.20..0.80)
    let mut free_rows = Vec::with_capacity(9);
    let mut ok_part_b = true;
    let mut worst_rel_err = 0.0_f64;

    for fn_val in [0.20_f64, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.80] {
        let u = fn_val * (GRAV * l).sqrt();
        let tank_s = build_scaled_isotropic_grid(l, 0.02, 0.40, Some(fn_val));
        let upw = 1.0_f64.max((fn_val / 0.45).powi(2));
        let use_cr = fn_val < 0.65;
        let cfg = ForwardSteadyConfig {
            steady: SteadyWaveConfig {
                speed: u,
                rho: RHO,
                grav: GRAV,
                upwind: upw,
                free_2dof: true,
                mass_kg: Some(RHO * v0),
                a_wp: Some(hull.a_wp),
                i_l: Some(hull.i_l),
                waterline_length_m: Some(l),
                wetted_area_m2: Some(0.0),
                pose: HullPoseSpec {
                    cg: [lcb0, 0.0, 0.0],
                    pivot: [lcb0, 0.0, 0.0],
                    ..HullPoseSpec::default()
                },
                ..SteadyWaveConfig::default()
            },
            transom_mode: TransomMode::Auto,
            rtol: 1.0e-7,
            max_pcg_it: 200,
            use_cross: use_cr,
            max_outer: 4,
            max_inner: if fn_val >= 0.75 { 40 } else { 35 },
            mixing: if fn_val >= 0.65 { 0.45 } else { 0.50 },
            tol: 2.0e-5,
            rel_tol: 3.0e-3,
            use_surface_forces: true,
            ..ForwardSteadyConfig::default()
        };
        let rep = steady.eval_steady(&tank_s, &hull.brick, Some(&hull.mesh), &cfg)?;
        pcg_fb += rep.diagnostics.pcg_fallbacks;

        let q_s = 0.5 * RHO * u * u * s0;
        let rw = rep
            .diagnostics
            .surface_wave_drag_n
            .unwrap_or(rep.result.wave_drag_n);
        let cw_tr = (rw / q_s) * 1.0e3;
        let cf_e3 = ittc57_cf(u * l / NU_15C) * 1.0e3;
        let ct_pred = cw_tr + k1_n * cf_e3;
        let key = (fn_val * 100.0).round() as i64;
        let (ct_efd, trim_efd) = if let Some(&(ct, tr)) = npl_r71.get(&key) {
            (ct, Some(tr))
        } else {
            let cr = *cr_tbl
                .get(&key)
                .ok_or_else(|| format!("missing NPL 4b Cr EFD at Fn={fn_val}"))?;
            (cr + cf_e3, None)
        };
        let trim_pred = -rep.result.trim_deg;
        let rel_err = (ct_pred - ct_efd) / ct_efd;
        worst_rel_err = max_or_nan(worst_rel_err, rel_err.abs());
        ok_part_b &= rep.diagnostics.converged && rel_err.is_finite() && rel_err.abs() < 0.15;

        free_rows.push(json!({
            "Fn": fn_val,
            "dry_frac": rep.diagnostics.transom_dry_frac,
            "Cw_tr_e3": cw_tr,
            "Ct_pred_e3": ct_pred,
            "Ct_efd_e3": ct_efd,
            "trim_pred_deg": trim_pred,
            "trim_efd_deg": trim_efd,
            "converged": rep.diagnostics.converged,
        }));
    }

    let ok = ok_geom && ok_part_a && ok_part_b && pcg_fb == 0;
    let part_a_str = if ok_part_a {
        "true".to_string()
    } else {
        format!("false[{part_a_fail}]")
    };
    let chk = CheckLine::check(
        ok,
        format!(
            "Test 6.7 NPL 4b Transom: V_err={v_err_pct:.2}% (<1%), PartA={part_a_str}, PartB(Fn=0.20..0.80) max|Ct_err|={:.1}% (<15%), pcg_fb={pcg_fb}",
            worst_rel_err * 100.0,
        ),
    );
    let val = json!({
        "vol_m3": v0,
        "vol_ref_m3": hull.vol_ref_m3,
        "free_2dof": free_rows,
    });
    Ok((chk, val))
}

// ============================================================================
// Public Entry Points
// ============================================================================

fn parse_selected_tests_str(raw: Option<&str>) -> Result<BTreeSet<u32>, String> {
    const ALLOWED: &[u32] = &[1, 2, 3, 4, 5, 7];
    let Some(val) = raw else {
        return Ok(ALLOWED.iter().copied().collect());
    };
    let trimmed = val.trim();
    if trimmed.is_empty() {
        return Ok(ALLOWED.iter().copied().collect());
    }
    let mut s = BTreeSet::new();
    for tok in trimmed.split(',') {
        let t = tok.trim();
        let n = t.parse::<u32>().map_err(|_| {
            format!("invalid LAM_HW_SURFACE_TESTS token `{t}` (expected comma-separated subset of 1,2,3,4,5,7)")
        })?;
        if !ALLOWED.contains(&n) {
            return Err(format!(
                "unsupported LAM_HW_SURFACE_TESTS id `{n}` (supported tests: 1,2,3,4,5,7)"
            ));
        }
        s.insert(n);
    }
    Ok(s)
}

fn parse_selected_tests() -> Result<BTreeSet<u32>, String> {
    match std::env::var("LAM_HW_SURFACE_TESTS") {
        Ok(v) => parse_selected_tests_str(Some(&v)),
        Err(_) => parse_selected_tests_str(None),
    }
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

pub fn run(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    let rt = resolve_runtime(opts)?;
    let backend = rt.backend().to_string();
    let surf_k = HullwaveSurfaceKernels::new(&rt).map_err(|e| e.to_string())?;
    let sel = parse_selected_tests()?;
    let full = std::env::var("LAM_HW_SURFACE_FULL")
        .map(|v| matches!(v.as_str(), "1" | "true" | "TRUE" | "yes"))
        .unwrap_or(false);

    let need_steady = sel.contains(&4) || sel.contains(&7);
    let need_coupled = sel.contains(&3) || sel.contains(&5);
    let steady = if need_steady {
        Some(HullwaveForwardSolver::new(&rt)?)
    } else {
        None
    };
    let coupled = if need_coupled {
        Some(HullwaveCoupledSolver::new(&rt)?)
    } else {
        None
    };

    let mut checks = Vec::new();
    let mut out = Map::new();

    if sel.contains(&1) {
        let (c, v) = test_6_1_clipping_hydrostatics(&rt, &surf_k)?;
        checks.push(c);
        out.insert("test_6_1_hydrostatics".to_string(), v);
    }
    if sel.contains(&2) {
        let (c, v) = test_6_2_harmonic_wls_exactness(&rt, &surf_k)?;
        checks.push(c);
        out.insert("test_6_2_wls".to_string(), v);
    }
    if sel.contains(&3) {
        let (c, v) = test_6_3_sphere_added_mass_and_release(coupled.as_ref().unwrap())?;
        checks.push(c);
        out.insert("test_6_3_sphere_added_mass".to_string(), v);
    }
    if sel.contains(&4) {
        let (c, v) = test_6_4_wigley_steady_kajitani(steady.as_ref().unwrap(), full)?;
        checks.push(c);
        out.insert("test_6_4_wigley_kajitani".to_string(), v);
    }
    if sel.contains(&5) {
        let (c, v) = test_6_5_wigley_iv_seakeeping_raos(coupled.as_ref().unwrap(), full)?;
        checks.push(c);
        out.insert("test_6_5_wigley_iv_raos".to_string(), v);
    }
    if sel.contains(&7) {
        let (c, v) = test_6_7_npl4b_transom(
            &rt,
            &surf_k,
            steady.as_ref().unwrap(),
            &opts.repo_root,
        )?;
        checks.push(c);
        out.insert("test_6_7_npl4b".to_string(), v);
    }

    Ok((backend, checks, Value::Object(out)))
}

/// Fast CPU/Metal smoke test covering GPU/CPU waterline clipping, 3-pt Gauss hydrostatics,
/// and degree-3 harmonic WLS exactness (Tests 6.1 and 6.2 in `< 0.5 s`).
pub fn run_smoke(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    let rt = Runtime::new(opts.backend).map_err(|e| e.to_string())?;
    let backend = rt.backend().to_string();
    let surf_k = HullwaveSurfaceKernels::new(&rt).map_err(|e| e.to_string())?;
    let (c1, v1) = test_6_1_clipping_hydrostatics(&rt, &surf_k)?;
    let (c2, v2) = test_6_2_harmonic_wls_exactness(&rt, &surf_k)?;
    Ok((
        backend,
        vec![c1, c2],
        json!({
            "test_6_1_hydrostatics": v1,
            "test_6_2_wls": v2,
        }),
    ))
}

#[cfg(test)]
mod tests {
    use super::parse_selected_tests_str;

    #[test]
    fn parse_selected_tests_accepts_defaults_and_subsets() {
        let def = parse_selected_tests_str(None).expect("default tests");
        assert_eq!(def.into_iter().collect::<Vec<_>>(), vec![1, 2, 3, 4, 5, 7]);
        let sub = parse_selected_tests_str(Some("1, 4, 7")).expect("subset");
        assert_eq!(sub.into_iter().collect::<Vec<_>>(), vec![1, 4, 7]);
        let empty = parse_selected_tests_str(Some("   ")).expect("empty falls back to default");
        assert_eq!(empty.len(), 6);
    }

    #[test]
    fn parse_selected_tests_rejects_unknown_and_non_numeric() {
        assert!(parse_selected_tests_str(Some("6")).is_err());
        assert!(parse_selected_tests_str(Some("1,8")).is_err());
        assert!(parse_selected_tests_str(Some("1,foo")).is_err());
        assert!(parse_selected_tests_str(Some("1,")).is_err());
    }
}
