//! Native Rust Rectilinear Stretched-Grid End-to-End Validation Suite (`stretched_grid`,
//! replacing `scripts/validate_stretched_grid.py`).
//!
//! Verifies all Issue #176 rectilinear stretched-grid acceptance criteria on Apple Metal GPU
//! (and C99 CPU):
//! 1. `parity`: Exact C99 vs Metal parity (`max_rel < 1e-4`) on all stretched `lam_interfoam`
//!    and `lam_seakeeping` kernels, persistent `(k, omega)` aux-buffer checkpoint continuity
//!    (`10 + 10 == 20` steps, `max_abs <= 1e-6`), and oblique-sphere Newton's-3rd-law wall shear
//!    (`rel < 1e-5`).
//! 2. `hydrostatic`: Exact still-water hydrostatic equilibrium (`|Fx| < 1e-3 N`, buoyancy error
//!    `<= 1%`) and mass conservation (`|dVol| <= 0.2%`) across 100 steps on stretched grids in both
//!    `lam_interfoam` (LES+PLIC & SST+PLIC rest + 3D sloshing) and `lam_seakeeping` (SST+PLIC).
//! 3. `suboff`: DARPA SUBOFF AFF-1 single-phase drag on a `92x50x50 = 230,000` cell dual-focus
//!    stretched grid (`|rel_LES| <= 15%`, `|rel_SST| <= 15%` across 5.92, 11.84, 17.99 kt).
//! 4. `series62`: DTMB Series 62 Model 4667-1 running in deep water (`Fnh < 0.50` across all 5
//!    speeds `Fn_nabla = 1.21..2.73`) on `144x32x44 = 202,752` cells with 2-DOF heave+pitch FSI.
//!
//! Set `LAM_STRETCHED_GRID_ONLY=parity,hydrostatic,suboff,series62` (or any comma-separated
//! subset) to run a subset while preserving previously recorded `suboff`/`series62` entries in
//! `--json-out`.

use std::f64::consts::PI;
use std::path::Path;
use std::time::Instant;

use lam_artifacts::{SdfBrickArtifact, SdfBrickMeta, SdfCoarseMeta};
use lam_cfd::foil_sdf::{H105SectionSpec, SdfFoil3DSpec, SdfPoseSpec, far_away_hull_brick};
use lam_cfd::interfoam::{
    GRAV, IfSdfCell, IfSdfSCell, InterfoamBodyKind, InterfoamPressureSolver, InterfoamSolver,
    InterfoamTurbulence, InterfoamVofScheme, MgScratch, StretchedGrid3D, bake_suboff_brick,
    build_stretched_cells, make_sdf_cell, make_stretched_axis_free, pack_dims as pack_if_dims,
    pack_if_cfg, zero_solid_vel,
};
use lam_cfd::interfoam_gen as ifg;
use lam_rt::{Backend, Buffer, Runtime};
use lam_seakeeping::{
    SkImplicitFsiConfig, SkSCell, SkSea, SkStretchedFsiRunner, make_dual_focus_axis, make_sk_scell,
    pack_sk_cfg_full, pack_sk_dims, seakeeping_gen as sk, shift_brick_origin,
};
use serde_json::{Map, Value, json};

use crate::{CheckLine, ValidateOptions, load_json, max_or_nan};

const G_STD: f64 = 9.80665;

/// Deterministic xorshift64* + Box-Muller standard normal generator (zero external crates).
struct SeededRng {
    state: u64,
    spare: Option<f64>,
}

impl SeededRng {
    fn new(seed: u64) -> Self {
        Self {
            state: seed.max(1),
            spare: None,
        }
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn next_uniform01(&mut self) -> f64 {
        let bits = (self.next_u64() >> 11) as f64;
        (bits + 0.5) * (1.0 / ((1u64 << 53) as f64))
    }

    fn next_normal(&mut self) -> f64 {
        if let Some(s) = self.spare.take() {
            return s;
        }
        let u1 = self.next_uniform01().clamp(1.0e-12, 1.0 - 1.0e-12);
        let u2 = self.next_uniform01();
        let r = (-2.0 * u1.ln()).sqrt();
        let th = 2.0 * PI * u2;
        self.spare = Some(r * th.sin());
        r * th.cos()
    }
}

fn parse_only_str(raw: &str) -> Result<(bool, bool, bool, bool), String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("all") {
        return Ok((true, true, true, true));
    }
    let (mut parity, mut hydro, mut suboff, mut series62) = (false, false, false, false);
    for tok in trimmed.split(',').map(|s| s.trim().to_ascii_lowercase()) {
        if tok.is_empty() {
            return Err(format!(
                "empty token in LAM_STRETCHED_GRID_ONLY=`{raw}` (expected parity,hydrostatic,suboff,series62 or all)"
            ));
        }
        match tok.as_str() {
            "parity" => parity = true,
            "hydrostatic" => hydro = true,
            "suboff" => suboff = true,
            "series62" => series62 = true,
            other => {
                return Err(format!(
                    "unknown LAM_STRETCHED_GRID_ONLY token `{other}` (expected parity, hydrostatic, suboff, series62, or all)"
                ));
            }
        }
    }
    Ok((parity, hydro, suboff, series62))
}

fn load_partial_root(json_out: Option<&Path>) -> Result<Map<String, Value>, String> {
    let Some(p) = json_out else {
        return Ok(Map::new());
    };
    match std::fs::read_to_string(p) {
        Ok(s) => {
            let v: Value = serde_json::from_str(&s)
                .map_err(|e| format!("parse existing partial JSON {}: {e}", p.display()))?;
            v.as_object()
                .cloned()
                .ok_or_else(|| format!("existing partial JSON {} root is not an object", p.display()))
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Map::new()),
        Err(e) => Err(format!("read existing partial JSON {}: {e}", p.display())),
    }
}

fn load_brick(repo_root: &Path, name: &str) -> Result<SdfBrickArtifact, String> {
    let p = repo_root.join("validation/bricks").join(format!("{name}.json"));
    if !p.is_file() {
        return Err(format!(
            "missing required SDF brick {} (pass --repo-root pointing to checkout containing validation/bricks/)",
            p.display()
        ));
    }
    SdfBrickArtifact::read_laminate(&p)
}

fn check_if_cells_finite(cells: &[IfSdfSCell], label: &str) -> Result<(), String> {
    for (idx, sc) in cells.iter().enumerate() {
        let c = &sc._1;
        let ok = c._1._1._1.re.is_finite()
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
            && sc._2.x.is_finite()
            && sc._2.y.is_finite()
            && sc._2.z.is_finite();
        if !ok {
            return Err(format!("{label} produced non-finite IfSdfSCell at index {idx}"));
        }
    }
    Ok(())
}

fn check_sk_cells_finite(cells: &[SkSCell], label: &str) -> Result<(), String> {
    for (idx, sc) in cells.iter().enumerate() {
        let c = &sc._1;
        let ok = c._1._1._1.re.is_finite()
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
            && sc._2.x.is_finite()
            && sc._2.y.is_finite()
            && sc._2.z.is_finite();
        if !ok {
            return Err(format!("{label} produced non-finite SkSCell at index {idx}"));
        }
    }
    Ok(())
}

fn if_cell_floats(sc: &IfSdfSCell) -> [f32; 18] {
    let c = &sc._1;
    [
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
    ]
}

fn sk_cell_floats(sc: &SkSCell) -> [f32; 20] {
    let c = &sc._1;
    [
        c._1._1._1.re,
        c._1._1._1.im,
        c._1._1._2,
        c._1._2.re,
        c._1._2.im,
        c._2._1.x,
        c._2._1.y,
        c._2._1.z,
        c._2._2._1.x,
        c._2._2._1.y,
        c._2._2._1.z,
        c._2._2._2._1.x,
        c._2._2._2._1.y,
        c._2._2._2._1.z,
        c._2._2._2._2.x,
        c._2._2._2._2.y,
        c._2._2._2._2.z,
        sc._2.x,
        sc._2.y,
        sc._2.z,
    ]
}

fn min_positive_finite(xs: &[f64], label: &str) -> Result<f64, String> {
    if xs.is_empty() {
        return Err(format!("{label}: empty slice"));
    }
    let mut best = f64::INFINITY;
    for (i, &v) in xs.iter().enumerate() {
        if !v.is_finite() || v <= 0.0 {
            return Err(format!("{label}: non-positive or non-finite value {v} at index {i}"));
        }
        if v < best {
            best = v;
        }
    }
    Ok(best)
}

fn require_pos_finite(v: f64, label: &str) -> Result<f64, String> {
    if !v.is_finite() || v <= 0.0 {
        return Err(format!("{label} must be finite > 0 (got {v})"));
    }
    Ok(v)
}

/// Builds a small brick-free in-domain two-level sphere `SdfBrickArtifact` centered at
/// `[0.0, 0.0, -0.04]` (`r = 0.055 m`) with an active fine 8x8x8 narrow-band block so `if0` and
/// `sk0` parity actively exercise fine-pool trilinear lookup, slot indexing, `chi`, and `open` cuts.
fn build_parity_sphere_brick() -> SdfBrickArtifact {
    let center = [0.0_f64, 0.0, -0.04];
    let radius = 0.055_f64;
    let phi = |x: f64, y: f64, z: f64| -> f32 {
        (((x - center[0]).powi(2) + (y - center[1]).powi(2) + (z - center[2]).powi(2)).sqrt()
            - radius) as f32
    };
    let bs = 8usize;
    let f_origin = [-0.08_f64, -0.08, -0.12];
    let f_sp = 0.02_f64;
    let p_side = bs + 2;
    let mut pool = Vec::with_capacity(p_side * p_side * p_side);
    for lx in 0..p_side {
        let x = f_origin[0] + ((lx as isize - 1) as f64) * f_sp;
        for ly in 0..p_side {
            let y = f_origin[1] + ((ly as isize - 1) as f64) * f_sp;
            for lz in 0..p_side {
                let z = f_origin[2] + ((lz as isize - 1) as f64) * f_sp;
                pool.push(phi(x, y, z));
            }
        }
    }
    let c_dims = [6usize, 6, 6];
    let c_origin = [-0.10_f64, -0.10, -0.14];
    let c_sp = 0.04_f64;
    let mut coarse = Vec::with_capacity((c_dims[0] + 2) * (c_dims[1] + 2) * (c_dims[2] + 2));
    for ix in 0..(c_dims[0] + 2) {
        let x = c_origin[0] + ((ix as isize - 1) as f64) * c_sp;
        for iy in 0..(c_dims[1] + 2) {
            let y = c_origin[1] + ((iy as isize - 1) as f64) * c_sp;
            for iz in 0..(c_dims[2] + 2) {
                let z = c_origin[2] + ((iz as isize - 1) as f64) * c_sp;
                coarse.push(phi(x, y, z));
            }
        }
    }
    SdfBrickArtifact {
        meta: SdfBrickMeta {
            format_version: 2,
            dims: [bs, bs, bs],
            origin: f_origin,
            spacing: [f_sp; 3],
            block_size: bs,
            block_dims: [1, 1, 1],
            active_blocks: 1,
            sym_axis: -1,
            sym_value: 0.0,
            band: 0.08,
            coarse: SdfCoarseMeta {
                dims: c_dims,
                origin: c_origin,
                spacing: [c_sp; 3],
            },
        },
        slots: vec![0],
        pool,
        coarse,
    }
}

fn max_rel_f32_slices(a: &[f32], b: &[f32], label: &str) -> Result<f64, String> {
    if a.len() != b.len() || a.is_empty() {
        return Err(format!("{label}: mismatched slice lengths {} vs {}", a.len(), b.len()));
    }
    let mut max_diff = 0.0_f64;
    let mut max_ref = 1.0_f64;
    for (i, (&xa, &xb)) in a.iter().zip(b.iter()).enumerate() {
        if !xa.is_finite() || !xb.is_finite() {
            return Err(format!("{label}: non-finite element at index {i} ({xa}, {xb})"));
        }
        max_diff = max_or_nan(max_diff, ((xa as f64) - (xb as f64)).abs());
        max_ref = max_or_nan(max_ref, (xa as f64).abs());
    }
    Ok(max_diff / max_ref)
}

fn max_abs_f32_slices(a: &[f32], b: &[f32], label: &str) -> Result<f64, String> {
    if a.len() != b.len() || a.is_empty() {
        return Err(format!("{label}: mismatched or empty slice lengths {} vs {}", a.len(), b.len()));
    }
    let mut m = 0.0_f64;
    for (i, (&xa, &xb)) in a.iter().zip(b.iter()).enumerate() {
        if !xa.is_finite() || !xb.is_finite() {
            return Err(format!("{label}: non-finite element at index {i} ({xa}, {xb})"));
        }
        m = max_or_nan(m, ((xa as f64) - (xb as f64)).abs());
    }
    Ok(m)
}

fn max_abs_if_cells(a: &[IfSdfSCell], b: &[IfSdfSCell], label: &str) -> Result<f64, String> {
    if a.len() != b.len() || a.is_empty() {
        return Err(format!("{label}: len mismatch or empty {} vs {}", a.len(), b.len()));
    }
    let mut m = 0.0_f64;
    for (i, (ca, cb)) in a.iter().zip(b.iter()).enumerate() {
        let fa = if_cell_floats(ca);
        let fb = if_cell_floats(cb);
        for (&xa, &xb) in fa.iter().zip(fb.iter()) {
            if !xa.is_finite() || !xb.is_finite() {
                return Err(format!("{label}: non-finite cell at {i}"));
            }
            m = max_or_nan(m, ((xa as f64) - (xb as f64)).abs());
        }
    }
    Ok(m)
}

fn max_abs_sk_cells(a: &[SkSCell], b: &[SkSCell], label: &str) -> Result<f64, String> {
    if a.len() != b.len() || a.is_empty() {
        return Err(format!("{label}: len mismatch or empty {} vs {}", a.len(), b.len()));
    }
    let mut m = 0.0_f64;
    for (i, (ca, cb)) in a.iter().zip(b.iter()).enumerate() {
        let fa = sk_cell_floats(ca);
        let fb = sk_cell_floats(cb);
        for (&xa, &xb) in fa.iter().zip(fb.iter()) {
            if !xa.is_finite() || !xb.is_finite() {
                return Err(format!("{label}: non-finite cell at {i}"));
            }
            m = max_or_nan(m, ((xa as f64) - (xb as f64)).abs());
        }
    }
    Ok(m)
}

fn max_rel_if_cells(a: &[IfSdfSCell], b: &[IfSdfSCell], label: &str) -> Result<f64, String> {
    let fa: Vec<f32> = a.iter().flat_map(if_cell_floats).collect();
    let fb: Vec<f32> = b.iter().flat_map(if_cell_floats).collect();
    max_rel_f32_slices(&fa, &fb, label)
}

fn max_rel_sk_cells(a: &[SkSCell], b: &[SkSCell], label: &str) -> Result<f64, String> {
    let fa: Vec<f32> = a.iter().flat_map(sk_cell_floats).collect();
    let fb: Vec<f32> = b.iter().flat_map(sk_cell_floats).collect();
    max_rel_f32_slices(&fa, &fb, label)
}

fn build_stretched_if_base(
    sgrid: &StretchedGrid3D,
    z_wl: f64,
    u_inf: f64,
    rigid_top: bool,
    sponge_cells: usize,
) -> Vec<IfSdfSCell> {
    let dims = sgrid.dims();
    let [nx, ny, nz] = dims;
    let mut bc_x = vec![0.0_f64; nx];
    if sponge_cells > 0 {
        for (i, v) in bc_x.iter_mut().enumerate() {
            if i == 0 || i == nx - 1 {
                *v = 1.0;
            } else if i < sponge_cells {
                *v = (((sponge_cells - i) as f64) / (sponge_cells as f64)).powi(2);
            } else if i >= nx - sponge_cells {
                *v = (((i - (nx - 1 - sponge_cells)) as f64) / (sponge_cells as f64)).powi(2);
            }
        }
    } else {
        bc_x[0] = -1.0;
        bc_x[nx - 1] = -1.0;
    }
    build_stretched_cells(dims, sgrid, |ix, iy, iz| -> IfSdfCell {
        let bc = if iz == nz - 1 {
            if rigid_top { -1.0 } else { -2.0 }
        } else if iy == 0 || iy == ny - 1 || iz == 0 {
            -1.0
        } else {
            bc_x[ix]
        };
        let fl = if bc > -0.5 { 1.0 } else { 0.0 };
        let z = sgrid.cz[iz];
        let dz = sgrid.wz[iz].max(1.0e-6);
        let alpha = (0.5 + (z_wl - z) / dz).clamp(0.0, 1.0) * fl;
        let gz = if z_wl.abs() < 50.0 {
            GRAV * (z - z_wl)
        } else {
            GRAV * z
        };
        let ux = if bc > -0.5 || bc < -1.75 { u_inf } else { 0.0 };
        make_sdf_cell(alpha, 1.0e-5 * fl, gz, bc, 1.0, 0.0, [ux, 0.0, 0.0], 0.0, [1.0; 3])
    })
}

fn mg_level_lens(dims: [usize; 3]) -> [usize; 4] {
    let mut mx = dims[0];
    let mut my = dims[1];
    let mut mz = dims[2];
    let mut out = [1usize; 4];
    for slot in &mut out {
        mx = mx.div_ceil(2);
        my = my.div_ceil(2);
        mz = mz.div_ceil(2);
        *slot = (mx * my * mz).max(1);
    }
    out
}

fn build_suboff_stretched_grid(l_sub: f64) -> Result<StretchedGrid3D, String> {
    let (cx, wx, _) = make_dual_focus_axis(-0.04, 1.02, 22, 3.24, l_sub + 0.04, 23, 23, 12, 12, 1.15)?;
    let (cy, wy, _) = make_stretched_axis_free(
        50,
        -0.275,
        0.275,
        0.0275,
        Some(-2.5),
        Some(2.5),
        None,
        None,
        1.15,
        Some(0.0),
    )?;
    let cz = cy.clone();
    let wz = wy.clone();
    Ok(StretchedGrid3D { cx, wx, cy, wy, cz, wz })
}

fn build_series62_stretched_grid() -> Result<(StretchedGrid3D, f64), String> {
    let (cx, wx, _) = make_stretched_axis_free(
        144,
        -0.58,
        0.52,
        0.018,
        Some(-1.60),
        Some(2.40),
        None,
        None,
        1.15,
        None,
    )?;
    let (cy, wy, _) = make_stretched_axis_free(
        32,
        -0.144,
        0.144,
        0.018,
        Some(-0.55),
        Some(0.55),
        None,
        None,
        1.15,
        Some(0.0),
    )?;
    let (cz, wz, fz) = make_stretched_axis_free(
        44,
        -0.144,
        0.036,
        0.018,
        None,
        None,
        Some(27),
        Some(7),
        1.15,
        Some(0.0),
    )?;
    let water_depth = -fz[0];
    Ok((StretchedGrid3D { cx, wx, cy, wy, cz, wz }, water_depth))
}

// =============================================================================
// Suite 1: Exact C99 vs Metal Parity, Checkpoint Continuity & Newton-3rd Shear
// =============================================================================

fn run_suite_parity(use_metal: bool) -> Result<Vec<CheckLine>, String> {
    let t0 = Instant::now();
    let mut checks = Vec::new();
    let dims = [16usize, 12, 12];
    let [nx, ny, nz] = dims;
    let n_cells = nx * ny * nz;
    let (cx, wx, _) = make_stretched_axis_free(nx, -0.2, 0.2, 0.04, Some(-0.5), Some(0.5), None, None, 1.15, None)?;
    let (cy, wy, _) = make_stretched_axis_free(ny, -0.1, 0.1, 0.03, Some(-0.3), Some(0.3), None, None, 1.15, None)?;
    let (cz, wz, _) = make_stretched_axis_free(nz, -0.06, 0.06, 0.02, Some(-0.25), Some(0.18), None, None, 1.15, Some(0.0))?;
    let sgrid = StretchedGrid3D { cx, wx, cy, wy, cz, wz };

    let mut rng = SeededRng::new(176);
    let dt = 0.002_f64;
    let dx_ref = 0.03_f64;
    let if_cfg = pack_if_cfg(dt, dx_ref, 2.5, 1.0, 0.78, 0.42);
    let if_dims = pack_if_dims(dims);
    let mut if_st = build_stretched_if_base(&sgrid, 0.0, 2.5, false, 2);
    let mut if_kw = vec![ifg::Complex { re: 0.0, im: 0.0 }; n_cells];
    let mut r_sph_arr = vec![0.0_f32; n_cells];
    for ix in 0..nx {
        for iy in 0..ny {
            for iz in 0..nz {
                let idx = (ix * ny + iy) * nz + iz;
                let x = sgrid.cx[ix];
                let y = sgrid.cy[iy];
                let z = sgrid.cz[iz];
                let r_sph = (x * x + y * y + (z + 0.04).powi(2)).sqrt() - 0.055;
                r_sph_arr[idx] = r_sph as f32;
                let dmin = sgrid.wx[ix].min(sgrid.wy[iy]).min(sgrid.wz[iz]);
                let sig = (0.5 - r_sph / (2.0 * 0.65 * dmin)).clamp(0.0, 1.0);
                let sc = &mut if_st[idx];
                let is_fl = sc._1._1._1._2.im > -0.5;
                sc._1._1._2.re = r_sph as f32;
                sc._1._1._2.im = if is_fl { (sig * sig * (3.0 - 2.0 * sig)) as f32 } else { 0.0 };
                let n0 = rng.next_normal();
                let n1 = rng.next_normal();
                let n2 = rng.next_normal();
                let n3 = rng.next_normal();
                let n4 = rng.next_normal();
                let n5 = rng.next_normal();
                if r_sph > 0.0 {
                    sc._1._2._1.x += (0.3 * n0) as f32;
                    sc._1._2._1.y += (0.2 * n1) as f32;
                    sc._1._2._1.z += (0.2 * n2) as f32;
                    if is_fl {
                        sc._1._2._2._1.x = (15.0 * n3) as f32;
                    }
                }
                if is_fl {
                    if_kw[idx] = ifg::Complex {
                        re: (0.008 + 0.002 * n4.abs()) as f32,
                        im: (35.0 + 10.0 * n5.abs()) as f32,
                    };
                }
            }
        }
    }

    let rt_c = Runtime::new(Backend::Cpu).map_err(|e| e.to_string())?;
    let if_sol_c = InterfoamSolver::new(&rt_c)?;
    let ifk_c = if_sol_c.kernels();
    let skk_c = sk::SeakeepingKernels::new(&rt_c).map_err(|e| e.to_string())?;

    let (rt_m, if_sol_m, skk_m) = if use_metal {
        let rm = Runtime::new(Backend::Metal).map_err(|e| e.to_string())?;
        let im = InterfoamSolver::new(&rm)?;
        let sm = sk::SeakeepingKernels::new(&rm).map_err(|e| e.to_string())?;
        (Some(rm), Some(im), Some(sm))
    } else {
        (None, None, None)
    };

    let mg_lens = mg_level_lens(dims);
    let g_c = rt_c.buffer_from_slice(&if_st).map_err(|e| e.to_string())?;
    let kw_c = rt_c.buffer_from_slice(&if_kw).map_err(|e| e.to_string())?;
    let s1_c = rt_c.alloc_zeroed::<i32>(mg_lens[0]).map_err(|e| e.to_string())?;
    let s2_c = rt_c.alloc_zeroed::<i32>(mg_lens[1]).map_err(|e| e.to_string())?;
    let s3_c = rt_c.alloc_zeroed::<i32>(mg_lens[2]).map_err(|e| e.to_string())?;
    let s4_c = rt_c.alloc_zeroed::<i32>(mg_lens[3]).map_err(|e| e.to_string())?;

    let g_m = rt_m.as_ref().map(|r| r.buffer_from_slice(&if_st)).transpose().map_err(|e| e.to_string())?;
    let kw_m = rt_m.as_ref().map(|r| r.buffer_from_slice(&if_kw)).transpose().map_err(|e| e.to_string())?;
    let s1_m = rt_m.as_ref().map(|r| r.alloc_zeroed::<i32>(mg_lens[0])).transpose().map_err(|e| e.to_string())?;
    let s2_m = rt_m.as_ref().map(|r| r.alloc_zeroed::<i32>(mg_lens[1])).transpose().map_err(|e| e.to_string())?;
    let s3_m = rt_m.as_ref().map(|r| r.alloc_zeroed::<i32>(mg_lens[2])).transpose().map_err(|e| e.to_string())?;
    let s4_m = rt_m.as_ref().map(|r| r.alloc_zeroed::<i32>(mg_lens[3])).transpose().map_err(|e| e.to_string())?;

    let mut max_rel_all = 0.0_f64;
    let check_if_pair = |name: &str, vc: &[IfSdfSCell], vm: Option<&[IfSdfSCell]>| -> Result<f64, String> {
        check_if_cells_finite(vc, &format!("{name}_c"))?;
        if let Some(m) = vm {
            check_if_cells_finite(m, &format!("{name}_m"))?;
            let rel = max_rel_if_cells(vc, m, name)?;
            if rel >= 1.0e-4 {
                return Err(format!("{name} C99/Metal mismatch: max_rel={rel:.3e}"));
            }
            return Ok(rel);
        }
        Ok(0.0)
    };

    // Exercise every stretched lam_interfoam kernel (C99 + Metal parity)
    let parity_sphere_bk = build_parity_sphere_brick();
    {
        let out_c = ifk_c.if2_sdf_stretched_mom_les_predict(&g_c, if_dims, if_cfg).map_err(|e| e.to_string())?.to_vec();
        let out_m = if_sol_m.as_ref().map(|s| s.kernels().if2_sdf_stretched_mom_les_predict(g_m.as_ref().unwrap(), if_dims, if_cfg)).transpose().map_err(|e| e.to_string())?.map(|b| b.to_vec());
        max_rel_all = max_or_nan(max_rel_all, check_if_pair("if2_sdf_stretched_mom_les_predict", &out_c, out_m.as_deref())?);

        let (sc_c, kc_c) = ifk_c.if2_sdf_stretched_mom_sst_predict(&g_c, &kw_c, if_dims, if_cfg).map_err(|e| e.to_string())?;
        let out_c = sc_c.to_vec();
        let kw_out_c: Vec<f32> = kc_c.to_vec().into_iter().flat_map(|c| [c.re, c.im]).collect();
        if !kw_out_c.iter().all(|v| v.is_finite()) {
            return Err("if2_sdf_stretched_mom_sst_predict C99 produced non-finite (k, omega)".to_string());
        }
        if let Some(sm) = if_sol_m.as_ref() {
            let (sc_m, kc_m) = sm.kernels().if2_sdf_stretched_mom_sst_predict(g_m.as_ref().unwrap(), kw_m.as_ref().unwrap(), if_dims, if_cfg).map_err(|e| e.to_string())?;
            let out_m = sc_m.to_vec();
            max_rel_all = max_or_nan(max_rel_all, check_if_pair("if2_sdf_stretched_mom_sst_predict", &out_c, Some(&out_m))?);
            let kw_out_m: Vec<f32> = kc_m.to_vec().into_iter().flat_map(|c| [c.re, c.im]).collect();
            let kw_rel = max_rel_f32_slices(&kw_out_c, &kw_out_m, "if2_sdf_stretched_mom_sst_predict_kw")?;
            max_rel_all = max_or_nan(max_rel_all, kw_rel);
            if kw_rel >= 1.0e-4 {
                return Err(format!("if2_sdf_stretched_mom_sst_predict kw mismatch: {kw_rel:.3e}"));
            }
        } else {
            max_rel_all = max_or_nan(max_rel_all, check_if_pair("if2_sdf_stretched_mom_sst_predict", &out_c, None)?);
        }

        let out_c = ifk_c.if3_sdf_stretched_prgh_rhs_init(&g_c, if_dims, if_cfg).map_err(|e| e.to_string())?.to_vec();
        let out_m = if_sol_m.as_ref().map(|s| s.kernels().if3_sdf_stretched_prgh_rhs_init(g_m.as_ref().unwrap(), if_dims, if_cfg)).transpose().map_err(|e| e.to_string())?.map(|b| b.to_vec());
        max_rel_all = max_or_nan(max_rel_all, check_if_pair("if3_sdf_stretched_prgh_rhs_init", &out_c, out_m.as_deref())?);

        let out_c = ifk_c.if4_sdf_stretched_prgh_mg(&g_c, if_dims, if_cfg, &s1_c, &s2_c, &s3_c, &s4_c).map_err(|e| e.to_string())?.to_vec();
        let out_m = if_sol_m.as_ref().map(|s| s.kernels().if4_sdf_stretched_prgh_mg(g_m.as_ref().unwrap(), if_dims, if_cfg, s1_m.as_ref().unwrap(), s2_m.as_ref().unwrap(), s3_m.as_ref().unwrap(), s4_m.as_ref().unwrap())).transpose().map_err(|e| e.to_string())?.map(|b| b.to_vec());
        max_rel_all = max_or_nan(max_rel_all, check_if_pair("if4_sdf_stretched_prgh_mg", &out_c, out_m.as_deref())?);

        let out_c = ifk_c.if4_sdf_stretched_prgh_poisson_pcg(&g_c, if_dims, if_cfg).map_err(|e| e.to_string())?.to_vec();
        let out_m = if_sol_m.as_ref().map(|s| s.kernels().if4_sdf_stretched_prgh_poisson_pcg(g_m.as_ref().unwrap(), if_dims, if_cfg)).transpose().map_err(|e| e.to_string())?.map(|b| b.to_vec());
        max_rel_all = max_or_nan(max_rel_all, check_if_pair("if4_sdf_stretched_prgh_poisson_pcg", &out_c, out_m.as_deref())?);

        let out_c = ifk_c.if5_sdf_stretched_vel_correct(&g_c, if_dims, if_cfg).map_err(|e| e.to_string())?.to_vec();
        let out_m = if_sol_m.as_ref().map(|s| s.kernels().if5_sdf_stretched_vel_correct(g_m.as_ref().unwrap(), if_dims, if_cfg)).transpose().map_err(|e| e.to_string())?.map(|b| b.to_vec());
        max_rel_all = max_or_nan(max_rel_all, check_if_pair("if5_sdf_stretched_vel_correct", &out_c, out_m.as_deref())?);

        let out_c = ifk_c.if5_sdf_stretched_plic_vof_vel_step(&g_c, if_dims, if_cfg).map_err(|e| e.to_string())?.to_vec();
        let out_m = if_sol_m.as_ref().map(|s| s.kernels().if5_sdf_stretched_plic_vof_vel_step(g_m.as_ref().unwrap(), if_dims, if_cfg)).transpose().map_err(|e| e.to_string())?.map(|b| b.to_vec());
        max_rel_all = max_or_nan(max_rel_all, check_if_pair("if5_sdf_stretched_plic_vof_vel_step", &out_c, out_m.as_deref())?);

        let f6_c = ifk_c.if6_sdf_stretched_two_phase_forces(&g_c, if_dims, if_cfg).map_err(|e| e.to_string())?;
        let vc6 = [f6_c._1.re, f6_c._1.im, f6_c._2._1.re, f6_c._2._1.im, f6_c._2._2.re, f6_c._2._2.im];
        if !vc6.into_iter().all(f32::is_finite) {
            return Err("if6_sdf_stretched_two_phase_forces C99 non-finite".to_string());
        }
        if let Some(sm) = if_sol_m.as_ref() {
            let f6_m = sm.kernels().if6_sdf_stretched_two_phase_forces(g_m.as_ref().unwrap(), if_dims, if_cfg).map_err(|e| e.to_string())?;
            let vm6 = [f6_m._1.re, f6_m._1.im, f6_m._2._1.re, f6_m._2._1.im, f6_m._2._2.re, f6_m._2._2.im];
            let rel = max_rel_f32_slices(&vc6, &vm6, "if6_sdf_stretched_two_phase_forces")?;
            max_rel_all = max_or_nan(max_rel_all, rel);
            if rel >= 1.0e-4 {
                return Err(format!("if6_sdf_stretched_two_phase_forces C99/Metal mismatch: {rel:.3e}"));
            }
        }

        // Stretched brick (`if0_sdf_stretched_two_level_geom`, in-domain sphere with active fine block)
        // & craft (`if0_sdf_stretched_two_level_craft_geom`) parity
        let fh_par = far_away_hull_brick();
        let pose_par = SdfPoseSpec {
            cg: [0.0; 3],
            pivot: [0.0; 3],
            quat: [1.0, 0.0, 0.0, 0.0],
            demihull_offset: 0.0,
        };
        let brick_body = InterfoamBodyKind::Brick(parity_sphere_bk.clone());
        let b_c = if_sol_c.bake_stretched_sdf_geom(&if_st, &sgrid, 0.0, &brick_body, &pose_par)?.to_vec();
        let b_m = if_sol_m.as_ref().map(|s| s.bake_stretched_sdf_geom(&if_st, &sgrid, 0.0, &brick_body, &pose_par)).transpose()?.map(|b| b.to_vec());
        max_rel_all = max_or_nan(max_rel_all, check_if_pair("if0_sdf_stretched_two_level_geom", &b_c, b_m.as_deref())?);

        let foil_par = SdfFoil3DSpec {
            section: H105SectionSpec {
                thickness: 0.12,
                x_thickness: 0.30,
                camber: 0.02,
                x_camber: 0.40,
                ..Default::default()
            },
            span_min: -0.12,
            span_max: 0.12,
            chord_root: 0.18,
            chord_tip: 0.12,
            sweep_tip: 0.02,
            dihedral_tip: 0.0,
            twist_root_deg: 4.0,
            twist_tip_deg: 4.0,
            d_thickness_tip: 0.0,
            d_camber_tip: 0.0,
            tip_radius: 0.004,
            cap_min: true,
            mount_origin: [-0.06, 0.0, -0.02],
            mount_quat: [1.0, 0.0, 0.0, 0.0],
            sym_axis: -1,
            sym_value: 0.0,
            demi_off: 0.0,
            csg_op: 0,
            smooth_k: 0.0,
            active: true,
        };
        let craft_body = InterfoamBodyKind::Craft {
            brick: Some(fh_par),
            foils: vec![foil_par],
        };
        let cr_c = if_sol_c.bake_stretched_sdf_geom(&if_st, &sgrid, 0.0, &craft_body, &pose_par)?.to_vec();
        let cr_m = if_sol_m.as_ref().map(|s| s.bake_stretched_sdf_geom(&if_st, &sgrid, 0.0, &craft_body, &pose_par)).transpose()?.map(|b| b.to_vec());
        max_rel_all = max_or_nan(max_rel_all, check_if_pair("if0_sdf_stretched_two_level_craft_geom", &cr_c, cr_m.as_deref())?);
    }

    // Exercise every stretched lam_seakeeping kernel (`sk0`, `sk2`, `sk3`, `sk4_mg`, `sk4_pcg`, `sk5`, `sk6`)
    let sk_cfg = pack_sk_cfg_full(
        dt as f32,
        dx_ref as f32,
        2.5,
        0.0,
        1.0,
        0.0,
        1.0,
        0.0,
        0.25,
        [0.4, 0.12, 0.06, 0.06, 0.0],
        (0.85 * dx_ref) as f32,
        [0.0; 3],
        [1.0, 0.0, 0.0, 0.0],
        [0.0; 3],
        [0.0; 3],
    );
    let sk_dims = pack_sk_dims(dims);
    let sk_sea = SkSea::default();
    let mut sk_st = Vec::with_capacity(n_cells);
    let mut sk_kw = Vec::with_capacity(n_cells);
    for ix in 0..nx {
        for iy in 0..ny {
            for iz in 0..nz {
                let idx = (ix * ny + iy) * nz + iz;
                let ifc = &if_st[idx];
                let raw_bc = ifc._1._1._1._2.im;
                let sk_bc = if raw_bc < -1.5 {
                    -2.0_f32
                } else if raw_bc < -0.5 {
                    -1.25_f32
                } else {
                    raw_bc
                };
                let mut sc = make_sk_scell(
                    ifc._1._1._1._1.re,
                    ifc._1._1._1._1.im,
                    sk_bc,
                    [sgrid.cx[ix] as f32, sgrid.cy[iy] as f32, sgrid.cz[iz] as f32],
                    [ifc._1._2._1.x, ifc._1._2._1.y, ifc._1._2._1.z],
                    [sgrid.wx[ix] as f32, sgrid.wy[iy] as f32, sgrid.wz[iz] as f32],
                );
                sc._1._1._2.re = r_sph_arr[idx];
                sc._1._1._2.im = ifc._1._1._2.im;
                sc._1._2._2._2._1.x = ifc._1._2._2._1.x;
                sk_st.push(sc);
                sk_kw.push(if sk_bc > -1.125 {
                    sk::Complex {
                        re: if_kw[idx].re,
                        im: if_kw[idx].im,
                    }
                } else {
                    sk::Complex { re: 0.0, im: 0.0 }
                });
            }
        }
    }

    let sg_c = rt_c.buffer_from_slice(&sk_st).map_err(|e| e.to_string())?;
    let skw_c = rt_c.buffer_from_slice(&sk_kw).map_err(|e| e.to_string())?;
    let sg_m = rt_m.as_ref().map(|r| r.buffer_from_slice(&sk_st)).transpose().map_err(|e| e.to_string())?;
    let skw_m = rt_m.as_ref().map(|r| r.buffer_from_slice(&sk_kw)).transpose().map_err(|e| e.to_string())?;

    let check_sk_pair = |name: &str, vc: &[SkSCell], vm: Option<&[SkSCell]>| -> Result<f64, String> {
        check_sk_cells_finite(vc, &format!("{name}_c"))?;
        if let Some(m) = vm {
            check_sk_cells_finite(m, &format!("{name}_m"))?;
            let rel = max_rel_sk_cells(vc, m, name)?;
            if rel >= 1.0e-4 {
                return Err(format!("{name} C99/Metal mismatch: max_rel={rel:.3e}"));
            }
            return Ok(rel);
        }
        Ok(0.0)
    };

    {
        // sk0_sdf_stretched_two_level_hull parity (in-domain sphere brick with active fine block)
        let mut r_sk0_c = SkStretchedFsiRunner::new(&rt_c, &parity_sphere_bk, dims, 0.0)?;
        let mut g0_c = rt_c.buffer_from_slice(&sk_st).map_err(|e| e.to_string())?;
        r_sk0_c.slice_hull(&mut g0_c, sk_cfg)?;
        let out_c = g0_c.to_vec();
        let out_m = if let Some(rm) = rt_m.as_ref() {
            let mut r_sk0_m = SkStretchedFsiRunner::new(rm, &parity_sphere_bk, dims, 0.0)?;
            let mut g0_m = rm.buffer_from_slice(&sk_st).map_err(|e| e.to_string())?;
            r_sk0_m.slice_hull(&mut g0_m, sk_cfg)?;
            Some(g0_m.to_vec())
        } else {
            None
        };
        max_rel_all = max_or_nan(max_rel_all, check_sk_pair("sk0_sdf_stretched_two_level_hull", &out_c, out_m.as_deref())?);

        let (sc_c, kc_c) = skk_c.sk2_stretched_mom_sst_hybrid_predict(&sg_c, &skw_c, sk_dims, sk_cfg, sk_sea).map_err(|e| e.to_string())?;
        let out_c = sc_c.to_vec();
        let kw_out_c: Vec<f32> = kc_c.to_vec().into_iter().flat_map(|c| [c.re, c.im]).collect();
        if !kw_out_c.iter().all(|v| v.is_finite()) {
            return Err("sk2_stretched_mom_sst_hybrid_predict C99 produced non-finite (k, omega)".to_string());
        }
        if let Some(sm) = skk_m.as_ref() {
            let (sc_m, kc_m) = sm.sk2_stretched_mom_sst_hybrid_predict(sg_m.as_ref().unwrap(), skw_m.as_ref().unwrap(), sk_dims, sk_cfg, sk_sea).map_err(|e| e.to_string())?;
            let out_m = sc_m.to_vec();
            max_rel_all = max_or_nan(max_rel_all, check_sk_pair("sk2_stretched_mom_sst_hybrid_predict", &out_c, Some(&out_m))?);
            let kw_out_m: Vec<f32> = kc_m.to_vec().into_iter().flat_map(|c| [c.re, c.im]).collect();
            let kw_rel = max_rel_f32_slices(&kw_out_c, &kw_out_m, "sk2_stretched_mom_sst_hybrid_predict_kw")?;
            max_rel_all = max_or_nan(max_rel_all, kw_rel);
            if kw_rel >= 1.0e-4 {
                return Err(format!("sk2_stretched_mom_sst_hybrid_predict kw mismatch: {kw_rel:.3e}"));
            }
        } else {
            max_rel_all = max_or_nan(max_rel_all, check_sk_pair("sk2_stretched_mom_sst_hybrid_predict", &out_c, None)?);
        }

        let out_c = skk_c.sk3_stretched_prgh_rhs_init(&sg_c, sk_dims, sk_cfg, sk_sea).map_err(|e| e.to_string())?.to_vec();
        let out_m = skk_m.as_ref().map(|s| s.sk3_stretched_prgh_rhs_init(sg_m.as_ref().unwrap(), sk_dims, sk_cfg, sk_sea)).transpose().map_err(|e| e.to_string())?.map(|b| b.to_vec());
        max_rel_all = max_or_nan(max_rel_all, check_sk_pair("sk3_stretched_prgh_rhs_init", &out_c, out_m.as_deref())?);

        let out_c = skk_c.sk4_stretched_prgh_mg(&sg_c, sk_dims, sk_cfg, sk_sea, &s1_c, &s2_c, &s3_c, &s4_c).map_err(|e| e.to_string())?.to_vec();
        let out_m = skk_m.as_ref().map(|s| s.sk4_stretched_prgh_mg(sg_m.as_ref().unwrap(), sk_dims, sk_cfg, sk_sea, s1_m.as_ref().unwrap(), s2_m.as_ref().unwrap(), s3_m.as_ref().unwrap(), s4_m.as_ref().unwrap())).transpose().map_err(|e| e.to_string())?.map(|b| b.to_vec());
        max_rel_all = max_or_nan(max_rel_all, check_sk_pair("sk4_stretched_prgh_mg", &out_c, out_m.as_deref())?);

        let out_c = skk_c.sk4_stretched_prgh_poisson_pcg(&sg_c, sk_dims, sk_cfg, sk_sea).map_err(|e| e.to_string())?.to_vec();
        let out_m = skk_m.as_ref().map(|s| s.sk4_stretched_prgh_poisson_pcg(sg_m.as_ref().unwrap(), sk_dims, sk_cfg, sk_sea)).transpose().map_err(|e| e.to_string())?.map(|b| b.to_vec());
        max_rel_all = max_or_nan(max_rel_all, check_sk_pair("sk4_stretched_prgh_poisson_pcg", &out_c, out_m.as_deref())?);

        let out_c = skk_c.sk5_stretched_vof_vel_step(&sg_c, sk_dims, sk_cfg, sk_sea).map_err(|e| e.to_string())?.to_vec();
        let out_m = skk_m.as_ref().map(|s| s.sk5_stretched_vof_vel_step(sg_m.as_ref().unwrap(), sk_dims, sk_cfg, sk_sea)).transpose().map_err(|e| e.to_string())?.map(|b| b.to_vec());
        max_rel_all = max_or_nan(max_rel_all, check_sk_pair("sk5_stretched_vof_vel_step", &out_c, out_m.as_deref())?);

        let w6_c = skk_c.sk6_stretched_forces_moments_hybrid(&sg_c, sk_dims, sk_cfg).map_err(|e| e.to_string())?;
        let vw_c = [w6_c._1.re, w6_c._1.im, w6_c._2._1.x, w6_c._2._1.y, w6_c._2._1.z, w6_c._2._2.x, w6_c._2._2.y, w6_c._2._2.z];
        if !vw_c.into_iter().all(f32::is_finite) {
            return Err("sk6_stretched_forces_moments_hybrid C99 non-finite".to_string());
        }
        if let Some(sm) = skk_m.as_ref() {
            let w6_m = sm.sk6_stretched_forces_moments_hybrid(sg_m.as_ref().unwrap(), sk_dims, sk_cfg).map_err(|e| e.to_string())?;
            let vw_m = [w6_m._1.re, w6_m._1.im, w6_m._2._1.x, w6_m._2._1.y, w6_m._2._1.z, w6_m._2._2.x, w6_m._2._2.y, w6_m._2._2.z];
            let rel = max_rel_f32_slices(&vw_c, &vw_m, "sk6_stretched_forces_moments_hybrid")?;
            max_rel_all = max_or_nan(max_rel_all, rel);
            if rel >= 1.0e-4 {
                return Err(format!("sk6_stretched_forces_moments_hybrid C99/Metal mismatch: {rel:.3e}"));
            }
        }
    }

    checks.push(CheckLine::check(
        max_rel_all.is_finite() && max_rel_all < 1.0e-4,
        format!(
            "Parity (17 stretched IF+SK kernels, {}): max_rel={max_rel_all:.3e} (<1e-4)",
            if use_metal { "C99 vs Metal" } else { "C99 finite" }
        ),
    ));

    // Persistent `(k, omega)` aux-buffer checkpoint continuity (`10 + 10 == 20` steps)
    let rt_chk = rt_m.as_ref().unwrap_or(&rt_c);
    let if_sol_chk = if_sol_m.as_ref().unwrap_or(&if_sol_c);
    let mut mg_chk = MgScratch::alloc_with_sst(rt_chk, dims, true)?;

    let mut g20 = rt_chk.buffer_from_slice(&if_st).map_err(|e| e.to_string())?;
    let mut kw20 = rt_chk.alloc_zeroed::<ifg::Complex>(n_cells).map_err(|e| e.to_string())?;
    if_sol_chk.step_stretched_sdf_n(
        &mut g20,
        Some(&mut kw20),
        if_dims,
        if_cfg,
        &mut mg_chk,
        InterfoamTurbulence::Sst,
        InterfoamPressureSolver::Mg5,
        InterfoamVofScheme::SinglePhaseFrozen,
        20,
    )?;

    let mut g10 = rt_chk.buffer_from_slice(&if_st).map_err(|e| e.to_string())?;
    let mut kw10 = rt_chk.alloc_zeroed::<ifg::Complex>(n_cells).map_err(|e| e.to_string())?;
    if_sol_chk.step_stretched_sdf_n(
        &mut g10,
        Some(&mut kw10),
        if_dims,
        if_cfg,
        &mut mg_chk,
        InterfoamTurbulence::Sst,
        InterfoamPressureSolver::Mg5,
        InterfoamVofScheme::SinglePhaseFrozen,
        10,
    )?;
    // Round-trip checkpoint through host Vec to match file-checkpoint continuity test
    let g10_host = g10.to_vec();
    let kw10_host = kw10.to_vec();
    let mut g10b = rt_chk.buffer_from_slice(&g10_host).map_err(|e| e.to_string())?;
    let mut kw10b = rt_chk.buffer_from_slice(&kw10_host).map_err(|e| e.to_string())?;
    if_sol_chk.step_stretched_sdf_n(
        &mut g10b,
        Some(&mut kw10b),
        if_dims,
        if_cfg,
        &mut mg_chk,
        InterfoamTurbulence::Sst,
        InterfoamPressureSolver::Mg5,
        InterfoamVofScheme::SinglePhaseFrozen,
        10,
    )?;
    let if_cdiff = max_abs_if_cells(&g10b.to_vec(), &g20.to_vec(), "IF-Stretched-SST")?;
    let if_kw_a: Vec<f32> = kw10b.to_vec().into_iter().flat_map(|c| [c.re, c.im]).collect();
    let if_kw_b: Vec<f32> = kw20.to_vec().into_iter().flat_map(|c| [c.re, c.im]).collect();
    let if_kw_cdiff = max_abs_f32_slices(&if_kw_a, &if_kw_b, "IF-Stretched-SST-kw")?;

    let fh_chk = far_away_hull_brick();
    let mut sk_runner = SkStretchedFsiRunner::new(rt_chk, &fh_chk, dims, 0.0)?;
    let mut sk20 = rt_chk.buffer_from_slice(&sk_st).map_err(|e| e.to_string())?;
    let mut skw20 = rt_chk.alloc_zeroed::<sk::Complex>(n_cells).map_err(|e| e.to_string())?;
    sk_runner.step_fluid_n(&mut sk20, &mut skw20, sk_cfg, sk_sea, 20)?;

    let mut sk10 = rt_chk.buffer_from_slice(&sk_st).map_err(|e| e.to_string())?;
    let mut skw10 = rt_chk.alloc_zeroed::<sk::Complex>(n_cells).map_err(|e| e.to_string())?;
    sk_runner.step_fluid_n(&mut sk10, &mut skw10, sk_cfg, sk_sea, 10)?;
    let sk10_host = sk10.to_vec();
    let skw10_host = skw10.to_vec();
    let mut sk10b = rt_chk.buffer_from_slice(&sk10_host).map_err(|e| e.to_string())?;
    let mut skw10b = rt_chk.buffer_from_slice(&skw10_host).map_err(|e| e.to_string())?;
    sk_runner.step_fluid_n(&mut sk10b, &mut skw10b, sk_cfg, sk_sea, 10)?;
    let sk_cdiff = max_abs_sk_cells(&sk10b.to_vec(), &sk20.to_vec(), "SK-Stretched-SST")?;
    let sk_kw_a: Vec<f32> = skw10b.to_vec().into_iter().flat_map(|c| [c.re, c.im]).collect();
    let sk_kw_b: Vec<f32> = skw20.to_vec().into_iter().flat_map(|c| [c.re, c.im]).collect();
    let sk_kw_cdiff = max_abs_f32_slices(&sk_kw_a, &sk_kw_b, "SK-Stretched-SST-kw")?;

    let if_chk_max = max_or_nan(if_cdiff, if_kw_cdiff);
    let sk_chk_max = max_or_nan(sk_cdiff, sk_kw_cdiff);
    checks.push(CheckLine::check(
        if_chk_max.is_finite() && if_chk_max <= 1.0e-6 && sk_chk_max.is_finite() && sk_chk_max <= 1.0e-6,
        format!("SST (k,omega) 10+10==20 checkpoint continuity: IF={if_chk_max:.3e}, SK={sk_chk_max:.3e} (<=1e-6)"),
    ));

    // Stretched oblique-sphere Newton's-3rd-law wall-shear check (`if2_sdf_stretched_mom_sst_predict` vs `if6`)
    let mut r_n3 = vec![0.0_f64; n_cells];
    for ix in 0..nx {
        for iy in 0..ny {
            for iz in 0..nz {
                let idx = (ix * ny + iy) * nz + iz;
                r_n3[idx] = (sgrid.cx[ix].powi(2) + sgrid.cy[iy].powi(2) + sgrid.cz[iz].powi(2)).sqrt() - 0.048;
            }
        }
    }
    let if_n3 = build_stretched_cells(dims, &sgrid, |ix, iy, iz| -> IfSdfCell {
        let idx = (ix * ny + iy) * nz + iz;
        let bc = if iy == 0 || iy == ny - 1 || iz == 0 || iz == nz - 1 {
            -1.0
        } else {
            0.0
        };
        let fl = bc > -0.5;
        let rv = r_n3[idx];
        let dmin = sgrid.wx[ix].min(sgrid.wy[iy]).min(sgrid.wz[iz]);
        let sig = (0.5 - rv / (2.0 * 0.65 * dmin)).clamp(0.0, 1.0);
        let chi = if fl { sig * sig * (3.0 - 2.0 * sig) } else { 0.0 };
        let r_xp = r_n3[(((ix + 1) % nx) * ny + iy) * nz + iz];
        let r_yp = r_n3[(ix * ny + ((iy + 1) % ny)) * nz + iz];
        let r_zp = r_n3[(ix * ny + iy) * nz + ((iz + 1) % nz)];
        let open = [
            if rv > 0.0 && r_xp > 0.0 { 1.0 } else { 0.0 },
            if rv > 0.0 && r_yp > 0.0 { 1.0 } else { 0.0 },
            if rv > 0.0 && r_zp > 0.0 { 1.0 } else { 0.0 },
        ];
        make_sdf_cell(
            if fl { 1.0 } else { 0.0 },
            if fl && rv > 0.0 { 1.0e-5 } else { 0.0 },
            0.0,
            bc,
            rv,
            chi,
            [if fl && rv > 0.0 { 2.5 } else { 0.0 }, 0.0, 0.0],
            0.0,
            open,
        )
    });
    let dt_n3 = 0.05_f64;
    let cfg_n3 = pack_if_cfg(dt_n3, dx_ref, 2.5, 1.0, 0.78, 0.42);
    let g_n3 = rt_c.buffer_from_slice(&if_n3).map_err(|e| e.to_string())?;
    let d_n3 = if_sol_c.read_stretched_forces(&g_n3, if_dims, cfg_n3)?;
    let fx_body = d_n3.fx_n;
    let kw0_n3 = rt_c.alloc_zeroed::<ifg::Complex>(n_cells).map_err(|e| e.to_string())?;
    let (out_n3_buf, _) = ifk_c
        .if2_sdf_stretched_mom_sst_predict(&g_n3, &kw0_n3, if_dims, cfg_n3)
        .map_err(|e| e.to_string())?;
    let out_n3 = out_n3_buf.to_vec();
    check_if_cells_finite(&out_n3, "newton3_sst")?;
    let mut fx_sink = 0.0_f64;
    for ix in 2..(nx - 2) {
        for iy in 2..(ny - 2) {
            for iz in 2..(nz - 2) {
                let idx = (ix * ny + iy) * nz + iz;
                if r_n3[idx] > 0.0 {
                    let dv = sgrid.wx[ix] * sgrid.wy[iy] * sgrid.wz[iz];
                    let du_x = (out_n3[idx]._1._2._1.x as f64) - (if_n3[idx]._1._2._1.x as f64);
                    fx_sink -= 1000.0 * dv * du_x / dt_n3;
                }
            }
        }
    }
    let n3_rel = if fx_body.is_finite() && fx_body > 1.0e-3 && fx_sink.is_finite() {
        (fx_sink - fx_body).abs() / fx_body.abs()
    } else {
        f64::NAN
    };
    checks.push(CheckLine::check(
        fx_body.is_finite() && fx_body > 1.0e-3 && n3_rel.is_finite() && n3_rel < 1.0e-5,
        format!(
            "Newton-3rd oblique wall shear ({:.1}s): sink={fx_sink:.5} N vs if6={fx_body:.5} N (rel={n3_rel:.3e} < 1e-5)",
            t0.elapsed().as_secs_f64()
        ),
    ));

    Ok(checks)
}

// =============================================================================
// Suite 2: Still-Water Hydrostatic Equilibrium & Mass Conservation
// =============================================================================

fn run_suite_hydrostatic(
    opts: &ValidateOptions,
    rt: &Runtime,
    ifoam: &InterfoamSolver,
) -> Result<Vec<CheckLine>, String> {
    let t0 = Instant::now();
    let mut checks = Vec::new();
    let dims = [48usize, 28, 32];
    let [nx, ny, nz] = dims;
    let n_cells = nx * ny * nz;
    let (cx, wx, _) = make_stretched_axis_free(nx, -0.6, 0.6, 0.04, Some(-1.5), Some(1.5), None, None, 1.15, None)?;
    let (cy, wy, _) = make_stretched_axis_free(ny, -0.18, 0.18, 0.020, Some(-0.7), Some(0.7), None, None, 1.15, Some(0.0))?;
    let (cz, wz, _) = make_stretched_axis_free(nz, -0.105, 0.090, 0.015, Some(-0.8), Some(0.4), None, None, 1.15, Some(0.0))?;
    let sgrid = StretchedGrid3D { cx, wx, cy, wy, cz, wz };

    let bk_raw = load_brick(&opts.repo_root, "dtmb_series62_4667")?;
    let lp = 1.023_f64;
    let lcg_s = 0.528_f64;
    let bk = shift_brick_origin(&bk_raw, -lcg_s, 0.0, 0.0);
    let exact_buoy = 6.0 * G_STD;

    let dt = 0.003_f64;
    let dx_ref = 0.035_f64;
    let if_cfg = pack_if_cfg(dt, dx_ref, 0.0, 1.0, 0.78, 0.42);
    let if_dims = pack_if_dims(dims);
    let base_if = build_stretched_if_base(&sgrid, 0.0, 0.0, false, 0);
    let pose = SdfPoseSpec {
        cg: [0.0; 3],
        pivot: [0.0; 3],
        quat: [1.0, 0.0, 0.0, 0.0],
        demihull_offset: 0.0,
    };
    let body = InterfoamBodyKind::Brick(bk.clone());
    let baked = ifoam.bake_stretched_sdf_geom(&base_if, &sgrid, 0.0, &body, &pose)?;
    let st0_buf = zero_solid_vel(rt, &baked)?;
    drop(baked);
    let st0_host = st0_buf.to_vec();
    let d0 = ifoam.read_stretched_forces(&st0_buf, if_dims, if_cfg)?;
    let vol0_if = require_pos_finite(d0.water_vol_m3, "IF rest initial water_vol")?;
    let mut mg = MgScratch::alloc_with_sst(rt, dims, true)?;

    // Build sloshing initial condition (amplitude 0.04 m cosine mode)
    let mut base_sl = base_if.clone();
    let mut vol0_sl = 0.0_f64;
    let x_span = (sgrid.cx[nx - 1] - sgrid.cx[0]).max(1.0e-9);
    for ix in 0..nx {
        let eta = 0.04 * (PI * (sgrid.cx[ix] - sgrid.cx[0]) / x_span).cos();
        for iy in 0..ny {
            for iz in 0..nz {
                let idx = (ix * ny + iy) * nz + iz;
                let sc = &mut base_sl[idx];
                if sc._1._1._1._2.im > -0.5 {
                    let a = (0.5 + (eta - sgrid.cz[iz]) / sgrid.wz[iz].max(1.0e-6)).clamp(0.0, 1.0);
                    sc._1._1._1._1.re = a as f32;
                    vol0_sl += a * sgrid.wx[ix] * sgrid.wy[iy] * sgrid.wz[iz];
                }
            }
        }
    }
    let vol0_sl = require_pos_finite(vol0_sl, "IF slosh initial water_vol")?;

    for (tag, turb) in [
        ("IF LES+PLIC", InterfoamTurbulence::Les),
        ("IF SST+PLIC", InterfoamTurbulence::Sst),
    ] {
        let mut g_rest = rt.buffer_from_slice(&st0_host).map_err(|e| e.to_string())?;
        let mut kw_rest = if matches!(turb, InterfoamTurbulence::Sst) {
            Some(rt.alloc_zeroed::<ifg::Complex>(n_cells).map_err(|e| e.to_string())?)
        } else {
            None
        };
        ifoam.step_stretched_sdf_n(
            &mut g_rest,
            kw_rest.as_mut(),
            if_dims,
            if_cfg,
            &mut mg,
            turb,
            InterfoamPressureSolver::Mg5,
            InterfoamVofScheme::MycPlic,
            100,
        )?;
        let st1_host = g_rest.to_vec();
        check_if_cells_finite(&st1_host, &format!("{tag} rest"))?;
        let d1 = ifoam.read_stretched_forces(&g_rest, if_dims, if_cfg)?;
        let dvol = (d1.water_vol_m3 - vol0_if) / vol0_if * 100.0;
        let berr = (d1.fz_n - exact_buoy) / exact_buoy * 100.0;
        let rest_ok = d1.fx_n.is_finite()
            && d1.fx_n.abs() < 1.0e-3
            && berr.is_finite()
            && berr.abs() <= 1.0
            && dvol.is_finite()
            && dvol.abs() <= 0.2;
        checks.push(CheckLine::check(
            rest_ok,
            format!(
                "{tag} Rest 100: |Fx|={:.3e} N (<1e-3), buoy={:+.2}% (<=1%), dVol={:+.4}% (<=0.2%)",
                d1.fx_n.abs(),
                berr,
                dvol
            ),
        ));

        let mut g_sl = rt.buffer_from_slice(&base_sl).map_err(|e| e.to_string())?;
        let mut kw_sl = if matches!(turb, InterfoamTurbulence::Sst) {
            Some(rt.alloc_zeroed::<ifg::Complex>(n_cells).map_err(|e| e.to_string())?)
        } else {
            None
        };
        ifoam.step_stretched_sdf_n(
            &mut g_sl,
            kw_sl.as_mut(),
            if_dims,
            if_cfg,
            &mut mg,
            turb,
            InterfoamPressureSolver::Mg5,
            InterfoamVofScheme::MycPlic,
            100,
        )?;
        let sl_host = g_sl.to_vec();
        check_if_cells_finite(&sl_host, &format!("{tag} slosh"))?;
        let mut vol1_sl = 0.0_f64;
        for ix in 0..nx {
            for iy in 0..ny {
                for iz in 0..nz {
                    let idx = (ix * ny + iy) * nz + iz;
                    if sl_host[idx]._1._1._1._2.im > -0.5 {
                        vol1_sl += (sl_host[idx]._1._1._1._1.re as f64)
                            * sgrid.wx[ix]
                            * sgrid.wy[iy]
                            * sgrid.wz[iz];
                    }
                }
            }
        }
        let dvol_sl = (vol1_sl - vol0_sl) / vol0_sl * 100.0;
        checks.push(CheckLine::check(
            dvol_sl.is_finite() && dvol_sl.abs() <= 0.2,
            format!("{tag} Slosh 100: dVol={dvol_sl:+.5}% (<=0.2%)"),
        ));
    }

    // 2c. `lam_seakeeping` stretched SST+PLIC hydrostatic equilibrium (100 steps)
    let water_depth_sk = -sgrid.cz[0] + 0.5 * sgrid.wz[0];
    let sk_cfg = pack_sk_cfg_full(
        dt as f32,
        dx_ref as f32,
        0.0,
        0.0,
        1.0,
        0.0,
        1.0,
        0.0,
        water_depth_sk as f32,
        [lp as f32, 0.24, 0.045, 0.09, 0.0],
        (0.65 * dx_ref) as f32,
        [0.0; 3],
        [1.0, 0.0, 0.0, 0.0],
        [0.0; 3],
        [0.0; 3],
    );
    let mut sk_base = Vec::with_capacity(n_cells);
    for ix in 0..nx {
        for iy in 0..ny {
            for iz in 0..nz {
                let bc = if iz == nz - 1 {
                    -2.0_f32
                } else if ix == 0 || ix == nx - 1 || iy == 0 || iy == ny - 1 || iz == 0 {
                    -1.25_f32
                } else {
                    0.0_f32
                };
                let fl = if bc > -1.125 { 1.0_f64 } else { 0.0 };
                let alpha = (0.5 - sgrid.cz[iz] / sgrid.wz[iz].max(1.0e-6)).clamp(0.0, 1.0) * fl;
                let mut sc = make_sk_scell(
                    alpha as f32,
                    (1.0e-5 * fl) as f32,
                    bc,
                    [sgrid.cx[ix] as f32, sgrid.cy[iy] as f32, sgrid.cz[iz] as f32],
                    [0.0; 3],
                    [sgrid.wx[ix] as f32, sgrid.wy[iy] as f32, sgrid.wz[iz] as f32],
                );
                sc._1._1._2.re = 1.0;
                sk_base.push(sc);
            }
        }
    }
    let mut sk_runner = SkStretchedFsiRunner::new(rt, &bk, dims, 0.0)?;
    let mut sk_grid = rt.buffer_from_slice(&sk_base).map_err(|e| e.to_string())?;
    sk_runner.slice_hull(&mut sk_grid, sk_cfg)?;
    let fm0 = sk_runner.eval_forces(&sk_grid, sk_cfg)?;
    let vol0_sk = require_pos_finite(fm0._1.re as f64, "SK rest initial water_vol")?;
    let mut sk_kw = rt.alloc_zeroed::<sk::Complex>(n_cells).map_err(|e| e.to_string())?;
    sk_runner.step_fluid_n(&mut sk_grid, &mut sk_kw, sk_cfg, SkSea::default(), 100)?;
    let sk_host = sk_grid.to_vec();
    check_sk_cells_finite(&sk_host, "SK SST+PLIC rest")?;
    let fm1 = sk_runner.eval_forces(&sk_grid, sk_cfg)?;
    let fx_sk = fm1._2._1.x as f64;
    let fz_sk = fm1._2._1.z as f64;
    let dvol_sk = ((fm1._1.re as f64) - vol0_sk) / vol0_sk * 100.0;
    let berr_sk = (fz_sk - exact_buoy) / exact_buoy * 100.0;
    let sk_ok = fx_sk.is_finite()
        && fx_sk.abs() < 1.0e-3
        && berr_sk.is_finite()
        && berr_sk.abs() <= 1.0
        && dvol_sk.is_finite()
        && dvol_sk.abs() <= 0.2;
    checks.push(CheckLine::check(
        sk_ok,
        format!(
            "SK SST+PLIC Rest 100 ({:.1}s): |Fx|={:.3e} N (<1e-3), buoy={:+.2}% (<=1%), dVol={:+.4}% (<=0.2%)",
            t0.elapsed().as_secs_f64(),
            fx_sk.abs(),
            berr_sk,
            dvol_sk
        ),
    ));

    Ok(checks)
}

// =============================================================================
// Suite 3: DARPA SUBOFF AFF-1 Single-Phase Drag on Dual-Focus Stretched Grid
// =============================================================================

fn run_suite_suboff(
    opts: &ValidateOptions,
    rt: &Runtime,
    ifoam: &InterfoamSolver,
) -> Result<(CheckLine, Value), String> {
    let t0 = Instant::now();
    let sub = load_json(&opts.repo_root, "validation/literature/darpa_suboff.json")?;
    let bp = &sub["bare_hull_particulars"];
    let l_sub = require_pos_finite(bp["L_total_m"].as_f64().ok_or("missing suboff L_total_m")?, "suboff L_total_m")?;
    let v_ref = require_pos_finite(bp["volume_m3"].as_f64().ok_or("missing suboff volume_m3")?, "suboff volume_m3")?;
    let efd_pts = sub["table14_dtmb_tow_tank_resistance"]["AFF1_bare_hull"]["points"]
        .as_array()
        .ok_or("missing suboff table14 points")?;
    if efd_pts.len() < 3 {
        return Err("suboff table14 points has fewer than 3 speeds".to_string());
    }

    let bk = bake_suboff_brick(0.012)?;
    let sgrid = build_suboff_stretched_grid(l_sub)?;
    let dims = sgrid.dims();
    let n_cells = dims[0] * dims[1] * dims[2];
    let wx_min = min_positive_finite(&sgrid.wx, "suboff wx")?;
    let wy_min = min_positive_finite(&sgrid.wy, "suboff wy")?;
    let wz_min = min_positive_finite(&sgrid.wz, "suboff wz")?;
    let dx_ref = (wx_min * wy_min * wz_min).cbrt();
    let sp_n = 5usize;
    let if_dims = pack_if_dims(dims);
    let mut mg = MgScratch::alloc_with_sst(rt, dims, true)?;

    let pose = SdfPoseSpec {
        cg: [0.0; 3],
        pivot: [0.0; 3],
        quat: [1.0, 0.0, 0.0, 0.0],
        demihull_offset: 0.0,
    };
    let body = InterfoamBodyKind::Brick(bk);

    // Rest buoyancy check
    let base0 = build_stretched_if_base(&sgrid, 100.0, 0.0, true, sp_n);
    let baked0 = ifoam.bake_stretched_sdf_geom(&base0, &sgrid, 0.0, &body, &pose)?;
    let st_rest = zero_solid_vel(rt, &baked0)?;
    drop(baked0);
    let d_rest = ifoam.read_stretched_forces(&st_rest, if_dims, pack_if_cfg(0.002, dx_ref, 0.0, 0.0, 0.78, 0.58))?;
    drop(st_rest);
    let exact_buoy = 1000.0 * GRAV * v_ref;
    let rest_ok = d_rest.fz_n.is_finite()
        && d_rest.fx_n.is_finite()
        && ((d_rest.fz_n - exact_buoy) / exact_buoy).abs() <= 0.02;

    let selected = [&efd_pts[0], &efd_pts[2], efd_pts.last().unwrap()];
    let mut rows = Vec::with_capacity(selected.len());
    let mut all_ok = rest_ok;
    for pt in selected {
        let speed_kn = pt["speed_kn"].as_f64().ok_or("missing suboff speed_kn")?;
        let u = require_pos_finite(pt["U_m_s"].as_f64().ok_or("missing suboff U_m_s")?, "suboff U_m_s")?;
        let r_efd = require_pos_finite(pt["R_N"].as_f64().ok_or("missing suboff R_N")?, "suboff R_N")?;
        let dt = 0.30 * wx_min.min(wy_min) / u;
        let cfg = pack_if_cfg(dt, dx_ref, u, 0.0, 0.78, 0.58);
        let base_u = build_stretched_if_base(&sgrid, 100.0, u, true, sp_n);
        let baked = ifoam.bake_stretched_sdf_geom(&base_u, &sgrid, 0.0, &body, &pose)?;
        let st0_buf = zero_solid_vel(rt, &baked)?;
        drop(baked);
        let st0_host = st0_buf.to_vec();
        drop(st0_buf);

        let mut row = Map::new();
        row.insert("speed_kn".to_string(), json!(speed_kn));
        row.insert("U_m_s".to_string(), json!(u));
        row.insert("R_efd_N".to_string(), json!(r_efd));

        for (tag, turb) in [
            ("LES", InterfoamTurbulence::Les),
            ("SST", InterfoamTurbulence::Sst),
        ] {
            let mut grid = rt.buffer_from_slice(&st0_host).map_err(|e| e.to_string())?;
            let mut kw: Option<Buffer<ifg::Complex>> = if matches!(turb, InterfoamTurbulence::Sst) {
                Some(rt.alloc_zeroed(n_cells).map_err(|e| e.to_string())?)
            } else {
                None
            };
            let t_run = Instant::now();
            ifoam.step_stretched_sdf_n(
                &mut grid,
                kw.as_mut(),
                if_dims,
                cfg,
                &mut mg,
                turb,
                InterfoamPressureSolver::Mg5,
                InterfoamVofScheme::SinglePhaseFrozen,
                600,
            )?;
            let run_s = t_run.elapsed().as_secs_f64().max(1.0e-6);
            let mcups = ((n_cells as f64) * 600.0) / (run_s * 1.0e6);
            let mut fx_sum = 0.0_f64;
            for _ in 0..4 {
                ifoam.step_stretched_sdf_n(
                    &mut grid,
                    kw.as_mut(),
                    if_dims,
                    cfg,
                    &mut mg,
                    turb,
                    InterfoamPressureSolver::Mg5,
                    InterfoamVofScheme::SinglePhaseFrozen,
                    15,
                )?;
                let d_s = ifoam.read_stretched_forces(&grid, if_dims, cfg)?;
                fx_sum += d_s.fx_n;
            }
            let final_host = grid.to_vec();
            check_if_cells_finite(&final_host, &format!("suboff_{tag}_{speed_kn:.2}kn"))?;
            let fx_mean = fx_sum / 4.0;
            let rel = (fx_mean - r_efd) / r_efd;
            if !fx_mean.is_finite() || !rel.is_finite() || rel.abs() > 0.15 {
                all_ok = false;
            }
            row.insert(format!("R_{tag}_N"), json!(fx_mean));
            row.insert(format!("rel_{tag}"), json!(rel));
            row.insert(format!("mcups_{tag}"), json!(mcups));
        }
        rows.push(Value::Object(row));
    }

    let check = CheckLine::check(
        all_ok && rows.len() == 3,
        format!(
            "SUBOFF AFF-1 stretched 92x50x50 ({:.1}s): 3 speeds LES+SST within +-15% EFD",
            t0.elapsed().as_secs_f64()
        ),
    );
    Ok((
        check,
        json!({
            "rest_buoy_N": d_rest.fz_n,
            "rest_fx_N": d_rest.fx_n,
            "speeds": rows,
        }),
    ))
}

// =============================================================================
// Suite 4: DTMB Series 62 Model 4667-1 Deep-Water Stretched Grid (Fnh < 0.50)
// =============================================================================

fn run_suite_series62(opts: &ValidateOptions, rt: &Runtime) -> Result<(CheckLine, Value), String> {
    let t0 = Instant::now();
    let s62 = load_json(&opts.repo_root, "validation/literature/dtmb_series62_4667.json")?;
    let p = &s62["model_4667_1_particulars"]["scaled_newcastle_model"];
    let lp = require_pos_finite(p["Lp_m"].as_f64().ok_or("missing s62 Lp_m")?, "s62 Lp_m")?;
    let bp = require_pos_finite(p["Bpx_m"].as_f64().ok_or("missing s62 Bpx_m")?, "s62 Bpx_m")?;
    let mass = require_pos_finite(p["displacement_kg"].as_f64().ok_or("missing s62 displacement_kg")?, "s62 displacement_kg")?;
    let w = mass * G_STD;
    let lcg_from_bow = lp - p["LCG_fwd_transom_m"].as_f64().ok_or("missing s62 LCG")?;
    let vcg_s62 = p["VCG_above_keel_m"].as_f64().ok_or("missing s62 VCG")? - 0.04495;
    let cb_arr = s62["clement_blount_1963_deep_water_R_over_W"]["by_Lp_over_Bpx_and_Ap_over_vol23"]
        .as_array()
        .ok_or("missing s62 CB1963 table")?;
    let newc = s62["newcastle_tank_scaled_4667_1_bare"]
        .as_array()
        .ok_or("missing s62 newcastle table")?;

    let (sgrid, water_depth) = build_series62_stretched_grid()?;
    let water_depth = require_pos_finite(water_depth, "s62 water_depth")?;
    let dims = sgrid.dims();
    let [nx, ny, nz] = dims;
    let n_cells = nx * ny * nz;
    if dims != [144, 32, 44] || n_cells != 176 * 32 * 36 {
        return Err(format!("Series 62 stretched dims {dims:?} ({n_cells}) != 144x32x44 (202,752)"));
    }
    let dx_ref = 0.018_f64;

    let bk_raw = load_brick(&opts.repo_root, "dtmb_series62_4667")?;
    let bk = shift_brick_origin(&bk_raw, -lcg_from_bow, 0.0, -vcg_s62);
    let mut runner = SkStretchedFsiRunner::new(rt, &bk, dims, 0.0)?;

    let mut bc_x = vec![0.0_f64; nx];
    for (i, v) in bc_x.iter_mut().enumerate() {
        if i <= 2 {
            *v = 1.0;
        } else if i <= 18 {
            *v = ((19.0 - (i as f64)) / 16.0).powi(2);
        } else if i >= nx - 3 {
            *v = -1.0;
        } else if i >= nx - 19 {
            *v = -((((i as f64) - ((nx as f64) - 20.0)) / 16.0).powi(2));
        }
    }

    let build_tank = |u_val: f64| -> Vec<SkSCell> {
        let mut cells = Vec::with_capacity(n_cells);
        for ix in 0..nx {
            for iy in 0..ny {
                for iz in 0..nz {
                    let bc = if iz == nz - 1 {
                        -2.0
                    } else if iy == 0 || iy == ny - 1 || iz == 0 {
                        -1.25
                    } else {
                        bc_x[ix]
                    };
                    let fl = if bc > -1.125 { 1.0 } else { 0.0 };
                    let alpha = (0.5 - sgrid.cz[iz] / sgrid.wz[iz].max(1.0e-6)).clamp(0.0, 1.0) * fl;
                    let ux = if bc > -1.125 || bc < -1.75 { u_val } else { 0.0 };
                    let mut sc = make_sk_scell(
                        alpha as f32,
                        (1.0e-5 * fl) as f32,
                        bc as f32,
                        [sgrid.cx[ix] as f32, sgrid.cy[iy] as f32, sgrid.cz[iz] as f32],
                        [ux as f32, 0.0, 0.0],
                        [sgrid.wx[ix] as f32, sgrid.wy[iy] as f32, sgrid.wz[iz] as f32],
                    );
                    sc._1._1._2.re = 1.0;
                    cells.push(sc);
                }
            }
        }
        cells
    };

    let hull_dims = [lp, bp, 0.045, 0.09, 0.0];
    let i55 = mass * (0.25 * lp).powi(2);
    let tare_tr = runner.run_implicit_fsi(
        &build_tank(0.0),
        &SkImplicitFsiConfig {
            steps: 1,
            dof_mask: 0,
            dt: 0.002,
            dx_ref,
            u_inf: 0.0,
            w_amp_target: 0.0,
            w_kx: 1.0,
            w_ky: 0.0,
            w_om0: 1.0,
            omega_e: 0.0,
            water_depth,
            hull_dims,
            eps_sdf: 0.85 * dx_ref,
            z_cg0: vcg_s62,
            mass_full: mass,
            i44_full: 1.0,
            i55_full: i55,
            fz_tare: w,
            my_tare: 0.0,
            init_roll_rad: 0.0,
            init_pitch_rad: 0.0,
            init_yaw_rad: 0.0,
            gamma_r: 0.25,
            ramp_steps: 0,
            free_step: None,
            fsi_iters: 0,
        },
    )?;
    let fz_tare = tare_tr
        .rows
        .first()
        .ok_or("empty Series 62 tare trace")?
        .fz_n;

    let target_fns = [1.21_f64, 1.68, 2.08, 2.50, 2.73];
    let mut rows = Vec::new();
    let mut all_ok = fz_tare.is_finite();
    for row in newc {
        let fn_v = row["Fn_nabla"].as_f64().ok_or("missing s62 Fn_nabla")?;
        let fn_r2 = (fn_v * 100.0).round() / 100.0;
        if !target_fns.iter().any(|&t| (fn_r2 - t).abs() < 1.0e-6) {
            continue;
        }
        let u = require_pos_finite(row["V_m_s"].as_f64().ok_or("missing s62 V_m_s")?, "s62 V_m_s")?;
        let fnh = u / (G_STD * water_depth).sqrt();
        if !fnh.is_finite() || fnh >= 0.50 {
            return Err(format!("Expected deep water Fnh < 0.50, got {fnh:.3} at U={u:.2}"));
        }
        let dt = 0.25 * dx_ref / u;
        let n_steps = 520usize;
        let tr = runner.run_implicit_fsi(
            &build_tank(u),
            &SkImplicitFsiConfig {
                steps: n_steps,
                dof_mask: 20,
                dt,
                dx_ref,
                u_inf: u,
                w_amp_target: 0.0,
                w_kx: 1.0,
                w_ky: 0.0,
                w_om0: 1.0,
                omega_e: 0.0,
                water_depth,
                hull_dims,
                eps_sdf: 0.85 * dx_ref,
                z_cg0: vcg_s62,
                mass_full: mass,
                i44_full: 1.0,
                i55_full: i55,
                fz_tare,
                my_tare: 0.0,
                init_roll_rad: 0.0,
                init_pitch_rad: 0.0,
                init_yaw_rad: 0.0,
                gamma_r: 0.25,
                ramp_steps: 0,
                free_step: Some(20),
                fsi_iters: 0,
            },
        )?;
        let tail_start = ((0.65 * (tr.rows.len() as f64)).floor() as usize).min(tr.rows.len());
        let tail = &tr.rows[tail_start..];
        if tail.is_empty() {
            return Err(format!("empty Series 62 tail at Fn_nabla={fn_v:.2}"));
        }
        let inv_n = 1.0 / (tail.len() as f64);
        let fx_m = tail.iter().map(|r| r.fx_n).sum::<f64>() * inv_n;
        let heave_mm = tail.iter().map(|r| r.heave_m).sum::<f64>() * inv_n * 1.0e3;
        let trim_deg = tail.iter().map(|r| r.pitch_deg).sum::<f64>() * inv_n;
        let r_over_w = fx_m / w;
        let cb_ref = require_pos_finite(
            cb_arr
                .iter()
                .find(|r| r["Fn_nabla"].as_f64().is_some_and(|f| ((f * 100.0).round() / 100.0 - fn_r2).abs() < 1.0e-6))
                .and_then(|r| r["interp_4667_1"].as_f64())
                .ok_or_else(|| format!("missing CB1963 interp_4667_1 for Fn_nabla={fn_r2:.2}"))?,
            "s62 CB1963 interp_4667_1",
        )?;
        let cb_err = (r_over_w - cb_ref) / cb_ref;
        if ![fx_m, r_over_w, cb_err, trim_deg, heave_mm].into_iter().all(f64::is_finite) {
            all_ok = false;
        }
        rows.push(json!({
            "Fn_nabla": fn_v,
            "U_m_s": u,
            "Fnh": fnh,
            "R_N": fx_m,
            "R_over_W": r_over_w,
            "CB1963_R_over_W": cb_ref,
            "CB1963_rel_err": cb_err,
            "trim_deg": trim_deg,
            "rise_mm": heave_mm,
        }));
    }

    let check = CheckLine::check(
        all_ok && rows.len() == 5,
        format!(
            "DTMB Series 62 stretched 144x32x44 ({:.1}s): h={water_depth:.2} m, 5 speeds Fnh < 0.50",
            t0.elapsed().as_secs_f64()
        ),
    );
    Ok((
        check,
        json!({
            "water_depth_m": water_depth,
            "cells": n_cells,
            "fz_tare_N": fz_tare,
            "speeds": rows,
        }),
    ))
}

/// Fast brick-free CPU/Metal smoke test for `bazel test //crates/lam-validate:lam_validate_test`.
pub fn run_smoke(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    let use_metal = opts.bench_gpu || matches!(opts.backend, Backend::Metal);
    let mut checks = run_suite_parity(use_metal)?;
    let sub_g = build_suboff_stretched_grid(4.3561)?;
    let (s62_g, s62_h) = build_series62_stretched_grid()?;
    let dims_ok = sub_g.dims() == [92, 50, 50]
        && s62_g.dims() == [144, 32, 44]
        && s62_h.is_finite()
        && s62_h > 5.5;
    checks.push(CheckLine::check(
        dims_ok,
        format!(
            "Smoke stretched_grid dims: SUBOFF={:?}, Series62={:?} (h={s62_h:.2} m)",
            sub_g.dims(),
            s62_g.dims()
        ),
    ));
    Ok((
        if use_metal { "metal" } else { "cpu" }.to_string(),
        checks,
        json!({ "suite": "stretched_grid_smoke" }),
    ))
}

/// Full rectilinear stretched-grid validation suite (`stretched_grid`).
pub fn run(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    let (run_par, run_hyd, run_sub, run_s62) = match std::env::var("LAM_STRETCHED_GRID_ONLY") {
        Ok(raw) => parse_only_str(&raw)?,
        Err(std::env::VarError::NotPresent) => (true, true, true, true),
        Err(std::env::VarError::NotUnicode(_)) => {
            return Err("LAM_STRETCHED_GRID_ONLY is not valid UTF-8".to_string());
        }
    };
    let is_full = run_par && run_hyd && run_sub && run_s62;
    let mut root = if !is_full {
        load_partial_root(opts.json_out.as_deref())?
    } else {
        Map::new()
    };

    let requested_backend = if opts.bench_gpu {
        Backend::Metal
    } else {
        opts.backend
    };
    let rt = Runtime::new(requested_backend).map_err(|e| e.to_string())?;
    let backend_name = rt.backend().to_string();
    let use_metal = backend_name == "metal";
    let mut checks = Vec::new();

    if run_par {
        checks.extend(run_suite_parity(use_metal)?);
    }

    if run_hyd || run_sub || run_s62 {
        if run_hyd || run_sub {
            let ifoam = InterfoamSolver::new(&rt)?;
            if run_hyd {
                checks.extend(run_suite_hydrostatic(opts, &rt, &ifoam)?);
            }
            if run_sub {
                let (c, v) = run_suite_suboff(opts, &rt, &ifoam)?;
                checks.push(c);
                root.insert("suboff".to_string(), v);
            }
        }
        if run_s62 {
            let (c, v) = run_suite_series62(opts, &rt)?;
            checks.push(c);
            root.insert("series62".to_string(), v);
        }
    }

    Ok((backend_name, checks, Value::Object(root)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selection_grid_and_partial_json_helpers() {
        assert_eq!(parse_only_str("").unwrap(), (true, true, true, true));
        assert_eq!(parse_only_str(" ALL ").unwrap(), (true, true, true, true));
        assert_eq!(parse_only_str(" Parity , Suboff ").unwrap(), (true, false, true, false));
        assert!(parse_only_str("parity,").is_err());
        assert!(parse_only_str("bogus").is_err());

        let sub_g = build_suboff_stretched_grid(4.3561).unwrap();
        assert_eq!(sub_g.dims(), [92, 50, 50]);
        let (s62_g, h) = build_series62_stretched_grid().unwrap();
        assert_eq!(s62_g.dims(), [144, 32, 44]);
        assert!(h > 5.8 && h < 6.3, "unexpected water_depth {h}");

        assert!(min_positive_finite(&[], "empty").is_err());
        assert!(min_positive_finite(&[0.5, 0.0], "zero").is_err());
        assert!(min_positive_finite(&[0.5, f64::NAN], "nan").is_err());
        assert_eq!(min_positive_finite(&[0.5, 0.2, 0.8], "ok").unwrap(), 0.2);

        assert!(max_rel_f32_slices(&[], &[], "empty").is_err());
        assert!(max_rel_f32_slices(&[1.0, f32::NAN], &[1.0, 1.0], "nan").is_err());
        assert!(max_rel_f32_slices(&[1.0, f32::INFINITY], &[1.0, 1.0], "inf").is_err());
        assert!(max_rel_f32_slices(&[1.0], &[1.0, 2.0], "len").is_err());
        assert!((max_rel_f32_slices(&[2.0, 4.0], &[2.0, 4.0004], "ok").unwrap() - 1.0e-4).abs() < 1.0e-6);

        assert!(max_abs_f32_slices(&[], &[], "empty").is_err());
        assert!(max_abs_f32_slices(&[1.0, f32::NAN], &[1.0, 1.0], "nan").is_err());
        assert!(max_abs_if_cells(&[], &[], "empty_if").is_err());
        assert!(max_abs_sk_cells(&[], &[], "empty_sk").is_err());

        // Verify build_stretched_if_base top-corner BC precedence & NaN cell detection
        let ugrid = StretchedGrid3D::uniform([6, 4, 4], [0.0, 0.0, -0.2], 0.1);
        let mut cells_open = build_stretched_if_base(&ugrid, 0.0, 1.5, false, 2);
        let top_corner = &cells_open[(2 * 4 + 0) * 4 + 3];
        assert_eq!(top_corner._1._1._1._2.im, -2.0_f32);
        assert!((top_corner._1._2._1.x - 1.5_f32).abs() < 1e-6);
        let cells_rigid = build_stretched_if_base(&ugrid, 100.0, 1.5, true, 0);
        assert_eq!(cells_rigid[(2 * 4 + 0) * 4 + 3]._1._1._1._2.im, -1.0_f32);
        assert!(check_if_cells_finite(&cells_open, "ok_if").is_ok());
        cells_open[0]._1._2._1.x = f32::NAN;
        assert!(check_if_cells_finite(&cells_open, "nan_if").is_err());
        assert!(max_abs_if_cells(&cells_open, &cells_rigid, "nan_if").is_err());

        let mut sk_cells = vec![make_sk_scell(0.5, 1e-5, 0.0, [0.0; 3], [0.0; 3], [0.1; 3])];
        assert!(check_sk_cells_finite(&sk_cells, "ok_sk").is_ok());
        sk_cells[0]._1._2._2._1.z = f32::NAN;
        assert!(check_sk_cells_finite(&sk_cells, "nan_sk").is_err());

        // Parity sphere brick has active narrow-band block in domain
        let sp = build_parity_sphere_brick();
        assert_eq!(sp.meta.active_blocks, 1);
        assert_eq!(sp.slots, vec![0]);
        assert!(sp.sample_phi([0.0, 0.0, -0.04]) < -0.04);

        let tmp = std::env::temp_dir().join(format!(
            "lam_stretched_grid_test_{}_{}.json",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        assert!(load_partial_root(Some(&tmp)).unwrap().is_empty());
        std::fs::write(&tmp, r#"{"suboff":{"rest_buoy_N":6862.0}}"#).unwrap();
        let loaded = load_partial_root(Some(&tmp)).unwrap();
        assert_eq!(loaded.get("suboff").unwrap()["rest_buoy_N"], json!(6862.0));
        std::fs::write(&tmp, "[1,2,3]").unwrap();
        assert!(load_partial_root(Some(&tmp)).is_err());
        let _ = std::fs::remove_file(&tmp);
    }
}
