//! Native Rust 3D SDF Grid-Convergence Validation Suite (`sdf_grid`, replacing
//! `scripts/validate_sdf_grid_convergence.py`).
//!
//! Runs Studies A–F directly on compiled `lam_les` and `lam_interfoam` C99/Metal bindings
//! with zero Python subprocesses and zero per-step GPU allocations:
//! - Study A: LBM (`lam_les`) Double-Body Baked Wigley Hull (`1.0x`, `1.5x`, `2.0x`, `Re = 5e5`)
//! - Study B: LBM (`lam_les`) 3D H105 Cambered Hydrofoil (`1.0x`, `2.0x`, `alpha = 8 deg`, `Re = 1e5`)
//! - Study C: Two-Phase `lam_interfoam` (`SST` + `LES`) Baked Wigley Hull (`1.0x`, `2.0x`, `Fn = 0.25`)
//! - Study D: Two-Phase `lam_interfoam` (`SST` + `LES`) 3D H105 + Piercing T-Strut (`1.0x`, `2.0x`)
//! - Study E: Settled Two-Phase `lam_interfoam` (`LES`) 3D H105 + T-Strut at `3.0x` (`48` cells/chord)
//! - Study F: Settled Two-Phase `lam_interfoam` (`LES`) Wigley Hull in a wide, deep rectilinear
//!            stretched open-water tank (`128x64x48`, `W/L = 2.02`, `h/L = 0.82`, `Fn_h = 0.275`).

use std::path::Path;
use std::time::Instant;

use lam_artifacts::SdfBrickArtifact;
use lam_cfd::foil_sdf::{H105SectionSpec, SdfFoil3DSpec, SdfPoseSpec};
use lam_cfd::interfoam::{
    GRAV, IfSdfCell, InterfoamBodyKind, InterfoamPressureSolver, InterfoamSolver,
    InterfoamTurbulence, InterfoamVofScheme, MgScratch, StretchedGrid3D, build_stretched_cells,
    make_sdf_cell, make_stretched_axis_free, pack_dims as pack_if_dims, pack_if_cfg, zero_all_vel,
    zero_solid_vel,
};
use lam_cfd::les::{
    D3Q19Populations, LesBodyKind, LesSdfGeom, LesSdfWakeConfig, LesSgsModel, LesSolver,
    LesStateCell, make_les_state_cell, pack_dims as pack_les_dims, pack_les_ctx,
};
use lam_hullwave::bake_offset_hull_brick;
use lam_rt::{Backend, Buffer, Runtime};
use serde_json::{Map, Value, json};

use crate::{CheckLine, ValidateOptions, load_json, max_or_nan};

#[inline]
fn min_or_nan(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a <= b {
        a
    } else {
        b
    }
}

const WIGLEY_L: f64 = 2.5;
const WIGLEY_B: f64 = 0.25;
const WIGLEY_T: f64 = 0.15625;
const WIGLEY_SWET: f64 = 0.931;
const SAMPLE_S: f64 = 0.04;

/// Loads `validation/bricks/wigley_kajitani.json` if present, or bakes the exact `2.5 m` Wigley
/// two-level `SDFBrickArtifact` in-memory via `bake_offset_hull_brick`.
fn load_or_bake_wigley_brick(repo_root: &Path) -> Result<SdfBrickArtifact, String> {
    let p = repo_root.join("validation/bricks/wigley_kajitani.json");
    if p.is_file() {
        return SdfBrickArtifact::read_laminate(&p);
    }
    let nx = 121usize;
    let nz = 41usize;
    let xs: Vec<f64> = (0..nx)
        .map(|i| -0.5 * WIGLEY_L + WIGLEY_L * (i as f64) / ((nx - 1) as f64))
        .collect();
    let zs: Vec<f64> = (0..nz)
        .map(|k| -WIGLEY_T + (2.0 * WIGLEY_T) * (k as f64) / ((nz - 1) as f64))
        .collect();
    let mut hb = vec![0.0_f64; nx * nz];
    for (i, &x) in xs.iter().enumerate() {
        let u = (2.0 * x / WIGLEY_L).clamp(-1.0, 1.0);
        let fx = (1.0 - u * u).max(0.0);
        for (k, &z) in zs.iter().enumerate() {
            let fz = if z < 0.0 {
                let v = (z / WIGLEY_T).clamp(-1.0, 0.0);
                (1.0 - v * v).max(0.0)
            } else {
                1.0
            };
            hb[i * nz + k] = 0.5 * WIGLEY_B * fx * fz;
        }
    }
    bake_offset_hull_brick(&xs, &zs, &hb, 0.008, 2)
}

/// Exact `interfoam_helpers.py:h105_strut_foils` geometry (`mount_origin = [1.24, 0, 0.78]`,
/// `z_ref = 1.04`, `twist = 10 deg`, vertical piercing T-strut rotated `+pi/2` about X).
fn h105_strut_foils() -> Vec<SdfFoil3DSpec> {
    let wing = SdfFoil3DSpec {
        section: H105SectionSpec {
            thickness: 0.16,
            camber: 0.04,
            x_camber: 0.45,
            ..H105SectionSpec::default()
        },
        span_min: 0.0,
        span_max: 0.48,
        chord_root: 0.64,
        chord_tip: 0.64,
        sweep_tip: 0.0,
        dihedral_tip: 0.0,
        twist_root_deg: 10.0,
        twist_tip_deg: 10.0,
        d_thickness_tip: 0.0,
        d_camber_tip: 0.0,
        tip_radius: 0.02,
        cap_min: false,
        mount_origin: [1.24, 0.0, 0.78],
        mount_quat: [1.0, 0.0, 0.0, 0.0],
        sym_axis: 1,
        sym_value: 0.0,
        demi_off: 0.0,
        csg_op: 0,
        smooth_k: 0.0,
        active: true,
    };
    let half_roll = 0.25 * std::f64::consts::PI; // euler_to_quat(+pi/2, 0, 0)
    let strut = SdfFoil3DSpec {
        section: H105SectionSpec {
            thickness: 0.15,
            camber: 0.0,
            ..H105SectionSpec::default()
        },
        span_min: 0.0,
        span_max: 0.76,
        chord_root: 0.48,
        chord_tip: 0.48,
        sweep_tip: 0.0,
        dihedral_tip: 0.0,
        twist_root_deg: 0.0,
        twist_tip_deg: 0.0,
        d_thickness_tip: 0.0,
        d_camber_tip: 0.0,
        tip_radius: 0.015,
        cap_min: true,
        mount_origin: [1.24, 0.0, 0.78],
        mount_quat: [half_roll.cos(), half_roll.sin(), 0.0, 0.0],
        sym_axis: -1,
        sym_value: 0.0,
        demi_off: 0.0,
        csg_op: 1,
        smooth_k: 0.04,
        active: true,
    };
    vec![wing, strut]
}

/// Exact Study B H105 hydrofoil (`alpha = 8 deg`, `AR = 1.23`, `chord = 0.44`, `span = 0.54`).
fn study_b_h105_foil() -> SdfFoil3DSpec {
    SdfFoil3DSpec {
        section: H105SectionSpec {
            thickness: 0.14,
            camber: 0.035,
            x_camber: 0.45,
            ..H105SectionSpec::default()
        },
        span_min: 0.0,
        span_max: 0.27,
        chord_root: 0.44,
        chord_tip: 0.44,
        sweep_tip: 0.0,
        dihedral_tip: 0.0,
        twist_root_deg: 8.0,
        twist_tip_deg: 8.0,
        d_thickness_tip: 0.0,
        d_camber_tip: 0.0,
        tip_radius: 0.015,
        cap_min: false,
        mount_origin: [0.0, 0.0, 0.0],
        mount_quat: [1.0, 0.0, 0.0, 0.0],
        sym_axis: 1,
        sym_value: 0.0,
        demi_off: 0.0,
        csg_op: 0,
        smooth_k: 0.0,
        active: true,
    }
}

/// Exact wetted surface area [lattice cells^2] matching `validate_sdf_grid_convergence.py:lbm_wigley_wet_area`.
fn lbm_wigley_wet_area(geom: &[LesSdfGeom], dims: [usize; 3]) -> f64 {
    let [nx, ny, nz] = dims;
    let idx = |ix: usize, iy: usize, iz: usize| (ix * ny + iy) * nz + iz;
    let mut sum = 0.0_f64;
    for ix in 0..nx {
        let ixm = (ix + nx - 1) % nx;
        let ixp = (ix + 1) % nx;
        for iy in 0..ny {
            let iym = (iy + ny - 1) % ny;
            let iyp = (iy + 1) % ny;
            for iz in 0..nz {
                let c = geom[idx(ix, iy, iz)];
                if c._1 < 3 {
                    continue;
                }
                let izm = (iz + nz - 1) % nz;
                let izp = (iz + 1) % nz;
                let pxm = geom[idx(ixm, iy, iz)]._2 as f64;
                let pxp = geom[idx(ixp, iy, iz)]._2 as f64;
                let pym = geom[idx(ix, iym, iz)]._2 as f64;
                let pyp = geom[idx(ix, iyp, iz)]._2 as f64;
                let pzm = geom[idx(ix, iy, izm)]._2 as f64;
                let pzp = geom[idx(ix, iy, izp)]._2 as f64;
                let gx = 0.5 * (pxp - pxm);
                let gy = 0.5 * (pyp - pym);
                let gz = 0.5 * (pzp - pzm);
                let gn = (gx * gx + gy * gy + gz * gz + 1.0e-12).sqrt();
                let cx = f64::from(u8::from(pxm <= 0.0) + u8::from(pxp <= 0.0));
                let cy = f64::from(u8::from(pym <= 0.0) + u8::from(pyp <= 0.0));
                let cz = f64::from(u8::from(pzm <= 0.0) + u8::from(pzp <= 0.0));
                sum += cx * (gx / gn).abs() + cy * (gy / gn).abs() + cz * (gz / gn).abs();
            }
        }
    }
    sum
}

/// Exact discrete LBM control-volume drag between planes `x0` and `x1` over one step,
/// matching `validate_sdf_grid_convergence.py:lbm_exact_cv_drag`.
fn lbm_exact_cv_drag(
    out_n: &[LesStateCell],
    out_np1: &[LesStateCell],
    geom: &[LesSdfGeom],
    dims: [usize; 3],
    x0_frac: f64,
    x1_frac: f64,
) -> f64 {
    let [nx, ny, nz] = dims;
    let x0 = ((nx as f64) * x0_frac) as usize;
    let x1 = ((nx as f64) * x1_frac) as usize;
    if nx < 3 || x0 >= x1 || x1 + 1 >= nx {
        return f64::NAN;
    }
    let idx = |ix: usize, iy: usize, iz: usize| (ix * ny + iy) * nz + iz;
    const POS_IDX: [usize; 5] = [1, 7, 9, 11, 13];
    const NEG_IDX: [usize; 5] = [2, 8, 10, 12, 14];

    let sum_pos = |c: &LesStateCell| -> f64 {
        let p = D3Q19Populations::from_raw(c._1);
        POS_IDX.iter().map(|&k| p.f[k]).sum()
    };
    let sum_neg = |c: &LesStateCell| -> f64 {
        let p = D3Q19Populations::from_raw(c._1);
        NEG_IDX.iter().map(|&k| p.f[k]).sum()
    };

    let mut flux_in = 0.0_f64;
    let mut flux_out = 0.0_f64;
    for iy in 0..ny {
        for iz in 0..nz {
            flux_in += sum_pos(&out_n[idx(x0, iy, iz)]) + sum_neg(&out_n[idx(x0 + 1, iy, iz)]);
            flux_out += sum_pos(&out_n[idx(x1, iy, iz)]) + sum_neg(&out_n[idx(x1 + 1, iy, iz)]);
        }
    }
    let mut dp_cv = 0.0_f64;
    for ix in (x0 + 1)..=x1 {
        for iy in 0..ny {
            for iz in 0..nz {
                let k = idx(ix, iy, iz);
                if geom[k]._1 == 1 {
                    continue;
                }
                let px_n = sum_pos(&out_n[k]) - sum_neg(&out_n[k]);
                let px_np1 = sum_pos(&out_np1[k]) - sum_neg(&out_np1[k]);
                dp_cv += px_np1 - px_n;
            }
        }
    }
    (flux_in - flux_out) - dp_cv
}

fn pack_lbm_init_state(geom: &[LesSdfGeom], u_inf: f64) -> Vec<LesStateCell> {
    let eq_fl = D3Q19Populations::equilibrium(1.0, [u_inf, 0.0, 0.0]);
    let eq_sol = D3Q19Populations::equilibrium(1.0, [0.0, 0.0, 0.0]);
    let fl_cell = make_les_state_cell(&eq_fl, [u_inf as f32, 0.0, 0.0], 0.0);
    let sol_cell = make_les_state_cell(&eq_sol, [0.0, 0.0, 0.0], 0.0);
    geom.iter()
        .map(|g| if g._1 == 1 { sol_cell } else { fl_cell })
        .collect()
}

fn make_lbm_sponge(dims: [usize; 3], sp_in: usize, sp_out: usize) -> Vec<i32> {
    let [nx, ny, nz] = dims;
    let mut out = vec![0i32; nx * ny * nz];
    for ix in 0..nx {
        if ix < sp_in || ix >= nx.saturating_sub(sp_out) {
            let base = ix * ny * nz;
            for v in &mut out[base..base + ny * nz] {
                *v = 2;
            }
        }
    }
    out
}

fn bake_lbm_geom(
    rt: &Runtime,
    les: &LesSolver,
    body: &LesBodyKind,
    dims: [usize; 3],
    grid_origin: [f64; 3],
    dx: f64,
    sponge: &[i32],
) -> Result<Buffer<LesSdfGeom>, String> {
    let sponge_buf = rt.buffer_from_slice(sponge).map_err(|e| e.to_string())?;
    let cfg = LesSdfWakeConfig {
        dims,
        grid_origin,
        dx_phys: dx,
        u_lat: 0.08,
        l_ref_m: 1.0,
        reynolds: 1.0e5,
        ref_area_m2: 1.0,
        pose: SdfPoseSpec::default(),
        sgs: LesSgsModel::Vreman,
        sigma_hrr: 0.98,
        sponge_in_cells: 0,
        sponge_out_cells: 0,
        sponge_rate: 0.12,
        steps: 1,
        diag_every: 1,
    };
    les.bake_sdf_geom(body, &cfg, &sponge_buf)
}

/// Exact `interfoam_helpers.py:build_base_tank_sdf` initial cell table on a uniform grid.
fn build_uniform_interfoam_tank(
    dims: [usize; 3],
    origin: [f64; 3],
    dx: f64,
    z_ref: f64,
    u_inf: f64,
    sp_in: usize,
    sp_out: usize,
) -> (StretchedGrid3D, Vec<lam_cfd::interfoam::IfSdfSCell>) {
    let [nx, ny, nz] = dims;
    let sgrid = StretchedGrid3D::uniform(dims, origin, dx);
    let sp_in_c = sp_in.min(nx);
    let sp_out_c = sp_out.min(nx);
    let cells = build_stretched_cells(dims, &sgrid, |ix, iy, iz| -> IfSdfCell {
        let mut sp = 0.0_f64;
        if sp_in_c > 0 && ix < sp_in_c {
            let s = ((sp_in_c - ix) as f64) / (sp_in_c as f64);
            sp = 0.65 * s * s;
        } else if sp_out_c > 0 && ix >= nx - sp_out_c {
            let s = ((ix - (nx - sp_out_c) + 1) as f64) / (sp_out_c as f64);
            sp = 0.65 * s * s;
        }
        let bc = if iy == 0 || iy == ny - 1 || iz == 0 {
            -1.0
        } else if iz == nz - 1 {
            -2.0
        } else {
            sp
        };
        let fl = if bc > -0.5 { 1.0 } else { 0.0 };
        let atm = if bc < -1.75 { 1.0 } else { 0.0 };
        let z = origin[2] + ((iz as f64) + 0.5) * dx;
        let gz = GRAV * (z - z_ref);
        let alpha = if gz < 0.0 { fl } else { 0.0 };
        make_sdf_cell(
            alpha,
            1.0e-4 * fl,
            gz,
            bc,
            10.0,
            0.0,
            [u_inf * (fl + atm), 0.0, 0.0],
            0.0,
            [1.0, 1.0, 1.0],
        )
    });
    (sgrid, cells)
}

fn req_bound(bounds: &Value, key: &str) -> Result<f64, String> {
    bounds[key]
        .as_f64()
        .ok_or_else(|| format!("missing sdf_validation_bounds.grid_convergence.{key}"))
}

#[derive(Clone, Copy, Debug)]
struct StudySelection {
    a: bool,
    b: bool,
    c: bool,
    d: bool,
    e: bool,
    f: bool,
}

impl StudySelection {
    fn all() -> Self {
        Self {
            a: true,
            b: true,
            c: true,
            d: true,
            e: true,
            f: true,
        }
    }

    fn is_all(self) -> bool {
        self.a && self.b && self.c && self.d && self.e && self.f
    }
}

fn parse_study_selection() -> Result<StudySelection, String> {
    let Ok(raw) = std::env::var("LAM_SDF_GRID_ONLY") else {
        return Ok(StudySelection::all());
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("all") {
        return Ok(StudySelection::all());
    }
    let mut sel = StudySelection {
        a: false,
        b: false,
        c: false,
        d: false,
        e: false,
        f: false,
    };
    for tok in trimmed.split(',').map(|s| s.trim().to_ascii_lowercase()) {
        if tok.is_empty() {
            return Err(format!(
                "empty token in LAM_SDF_GRID_ONLY=`{raw}` (expected comma-separated a..f or all)"
            ));
        }
        match tok.as_str() {
            "a" | "study_a" => sel.a = true,
            "b" | "study_b" => sel.b = true,
            "c" | "study_c" => sel.c = true,
            "d" | "study_d" => sel.d = true,
            "e" | "study_e" => sel.e = true,
            "f" | "study_f" => sel.f = true,
            other => {
                return Err(format!(
                    "unknown LAM_SDF_GRID_ONLY token `{other}` (expected a..f, study_a..study_f, or all)"
                ));
            }
        }
    }
    if !(sel.a || sel.b || sel.c || sel.d || sel.e || sel.f) {
        return Err("LAM_SDF_GRID_ONLY selected no studies".to_string());
    }
    Ok(sel)
}

/// Fast CPU/Metal smoke test for `bazel test //crates/lam-validate:lam_validate_test`
/// (brick-free in-memory Wigley bake, LBM MEA+CV drag, stretched InterFoam Wigley & H105+T-strut).
pub fn run_smoke(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    let backend = if opts.bench_gpu {
        Backend::Metal
    } else {
        opts.backend
    };
    let rt = Runtime::new(backend).map_err(|e| e.to_string())?;
    let backend_name = rt.backend().to_string();
    let les = LesSolver::new(&rt)?;
    let ifoam = InterfoamSolver::new(&rt)?;
    let mut checks = Vec::new();

    // 1. Validate Study F stretched axis generator + exact open-water limits
    let (_cx, wx, fx) =
        make_stretched_axis_free(128, -1.45, 1.65, 0.035, None, None, None, None, 1.14, None)?;
    let (_cy, wy, fy) =
        make_stretched_axis_free(64, -0.18, 0.18, 0.016, None, None, None, None, 1.18, Some(0.0))?;
    let (_cz, wz, fz) =
        make_stretched_axis_free(48, -0.22, 0.08, 0.015, None, None, None, Some(8), 1.18, Some(0.0))?;
    let w_fluid = fy[63] - fy[1];
    let h_fluid = -fz[1];
    let u_wig = 0.25 * (GRAV * WIGLEY_L).sqrt();
    let fn_h = u_wig / (GRAV * h_fluid).sqrt();
    let axis_ok = w_fluid / WIGLEY_L >= 1.0
        && h_fluid / WIGLEY_L >= 0.45
        && fn_h <= 0.55
        && fx.len() == 129
        && wx.iter().all(|&w| w > 0.0)
        && wy.iter().all(|&w| w > 0.0)
        && wz.iter().all(|&w| w > 0.0);
    checks.push(CheckLine::check(
        axis_ok,
        format!(
            "Study F stretched open-water tank geometry: W/L={:.2}, h/L={:.2}, Fn_h={:.3}",
            w_fluid / WIGLEY_L,
            h_fluid / WIGLEY_L,
            fn_h
        ),
    ));

    // 2. Compact LBM Wigley MEA vs CV momentum check (24x12x12, 4 steps)
    let wig = load_or_bake_wigley_brick(&opts.repo_root)?;
    let dims_lbm = [24usize, 12, 12];
    let dx_lbm = 0.20;
    let origin_lbm = [-2.2, -0.5 * (dims_lbm[1] as f64) * dx_lbm, -0.5 * (dims_lbm[2] as f64) * dx_lbm];
    let sponge_lbm = make_lbm_sponge(dims_lbm, 2, 3);
    let geom_buf = bake_lbm_geom(
        &rt,
        &les,
        &LesBodyKind::Craft {
            brick: Some(wig.clone()),
            foils: Vec::new(),
        },
        dims_lbm,
        origin_lbm,
        dx_lbm,
        &sponge_lbm,
    )?;
    let geom_vec = geom_buf.to_vec();
    let s_wet = lbm_wigley_wet_area(&geom_vec, dims_lbm);
    let u_lat = 0.06;
    let nu_lat = 0.05;
    let ctx = pack_les_ctx(dims_lbm, nu_lat, 0.98, LesSgsModel::Vreman, [u_lat, 0.0, 0.0], 0.12);
    let mut st = rt
        .buffer_from_slice(&pack_lbm_init_state(&geom_vec, u_lat))
        .map_err(|e| e.to_string())?;
    let mut scr = rt
        .alloc_zeroed::<LesStateCell>(dims_lbm[0] * dims_lbm[1] * dims_lbm[2])
        .map_err(|e| e.to_string())?;
    les.step_sdf_n(&mut st, &mut scr, &geom_buf, ctx, 4)?;
    let out_n = st.to_vec();
    let diag_lbm = les.read_sdf_diag(&st, &geom_buf, pack_les_dims(dims_lbm), nu_lat)?;
    les.step_sdf_n(&mut st, &mut scr, &geom_buf, ctx, 1)?;
    let out_np1 = st.to_vec();
    let fx_cv = lbm_exact_cv_drag(&out_n, &out_np1, &geom_vec, dims_lbm, 0.11, 0.78);
    checks.push(CheckLine::check(
        s_wet > 0.0 && diag_lbm.force[0].is_finite() && fx_cv.is_finite(),
        format!(
            "Smoke LBM Wigley MEA/CV: S_wet={s_wet:.1}, Fx_MEA={:.4}, Fx_CV={fx_cv:.4}",
            diag_lbm.force[0]
        ),
    ));

    // 3. Compact InterFoam two-phase Wigley + H105+T-strut 2-step zero-alloc smoke check
    let dims_if = [16usize, 8, 8];
    let dx_if = 0.25;
    let (sg_w, cells_w) = build_uniform_interfoam_tank(dims_if, [-2.0, -1.0, -1.0], dx_if, 0.0, u_wig, 2, 3);
    let mut g_w = ifoam.bake_stretched_sdf_geom(
        &cells_w,
        &sg_w,
        0.0,
        &InterfoamBodyKind::Brick(wig),
        &SdfPoseSpec::default(),
    )?;
    g_w = zero_solid_vel(&rt, &g_w)?;
    let dims_if_raw = pack_if_dims(dims_if);
    let cfg_if = pack_if_cfg(0.005, dx_if, u_wig, 1.0, 0.78, 0.58);
    let mut mg = MgScratch::alloc_with_sst(&rt, dims_if, true)?;
    let mut kw: Buffer<lam_cfd::interfoam_gen::Complex> = rt
        .alloc_zeroed(dims_if[0] * dims_if[1] * dims_if[2])
        .map_err(|e| e.to_string())?;
    ifoam.step_stretched_sdf_n(
        &mut g_w,
        Some(&mut kw),
        dims_if_raw,
        cfg_if,
        &mut mg,
        InterfoamTurbulence::Sst,
        InterfoamPressureSolver::Mg5,
        InterfoamVofScheme::MycPlic,
        2,
    )?;
    let f_w = ifoam.read_stretched_forces(&g_w, dims_if_raw, cfg_if)?;
    let foils = h105_strut_foils();
    let (sg_f, cells_f) = build_uniform_interfoam_tank(dims_if, [0.0, -1.0, 0.0], dx_if, 1.04, 1.95, 2, 3);
    let mut g_f = ifoam.bake_stretched_sdf_geom(
        &cells_f,
        &sg_f,
        0.0,
        &InterfoamBodyKind::Craft {
            brick: None,
            foils,
        },
        &SdfPoseSpec::default(),
    )?;
    g_f = zero_solid_vel(&rt, &g_f)?;
    ifoam.step_stretched_sdf_n(
        &mut g_f,
        None,
        dims_if_raw,
        pack_if_cfg(0.003, dx_if, 1.95, 1.0, 0.78, 0.58),
        &mut mg,
        InterfoamTurbulence::Les,
        InterfoamPressureSolver::Mg5,
        InterfoamVofScheme::MycPlic,
        2,
    )?;
    let f_f = ifoam.read_stretched_forces(
        &g_f,
        dims_if_raw,
        pack_if_cfg(0.003, dx_if, 1.95, 1.0, 0.78, 0.58),
    )?;
    checks.push(CheckLine::check(
        f_w.water_vol_m3 > 0.0
            && f_w.fx_n.is_finite()
            && f_f.water_vol_m3 > 0.0
            && f_f.fz_n.is_finite(),
        format!(
            "Smoke InterFoam Wigley & H105+T-strut zero-alloc step: vol_w={:.3}, Fx_w={:.2} N, Fz_f={:.2} N",
            f_w.water_vol_m3, f_w.fx_n, f_f.fz_n
        ),
    ));

    Ok((
        backend_name,
        checks,
        json!({
            "suite": "sdf_grid_smoke",
            "study_f_w_over_l": w_fluid / WIGLEY_L,
            "study_f_h_over_l": h_fluid / WIGLEY_L,
            "study_f_fn_h": fn_h,
        }),
    ))
}

/// Full 3D SDF grid-convergence suite (Studies A–F, enforcing strict `validation/baselines.json` bounds).
pub fn run(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    let sel = parse_study_selection()?;
    let sweep_backend = if opts.bench_gpu {
        Backend::Metal
    } else {
        opts.backend
    };
    let rt = Runtime::new(sweep_backend).map_err(|e| e.to_string())?;
    let backend_name = rt.backend().to_string();
    let les = LesSolver::new(&rt)?;
    let ifoam = InterfoamSolver::new(&rt)?;

    let baselines = load_json(&opts.repo_root, "validation/baselines.json")?;
    let bounds = baselines
        .get("sdf_validation_bounds")
        .and_then(|v| v.get("grid_convergence"))
        .ok_or("missing sdf_validation_bounds.grid_convergence in validation/baselines.json")?;
    let wig = load_or_bake_wigley_brick(&opts.repo_root)?;

    // On partial `LAM_SDF_GRID_ONLY` runs, seed unselected study records from existing JSON if present.
    let mut records = if !sel.is_all() {
        if let Some(p) = &opts.json_out {
            match std::fs::read_to_string(p) {
                Ok(s) => serde_json::from_str::<Value>(&s)
                    .map_err(|e| format!("parse existing partial JSON {}: {e}", p.display()))?
                    .as_object()
                    .cloned()
                    .ok_or_else(|| format!("existing partial JSON {} must be a JSON object", p.display()))?,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => Map::new(),
                Err(e) => return Err(format!("read existing partial JSON {}: {e}", p.display())),
            }
        } else {
            Map::new()
        }
    } else {
        Map::new()
    };

    let mut checks = Vec::new();
    let pose_id = SdfPoseSpec::default();

    // =========================================================================
    // STUDY A: LBM Double-Body Baked Wigley Hull (1.0x, 1.5x, 2.0x, Re = 5e5)
    // =========================================================================
    if sel.a {
        let mut rec_a = Map::new();
        let u_w = 0.08_f64;
        let dmass_max = req_bound(bounds, "study_a_dmass_pct_max")?;
        let ct_min = req_bound(bounds, "study_a_ct_min")?;
        let ct_max = req_bound(bounds, "study_a_ct_max")?;
        let diff_max = req_bound(bounds, "study_a_mea_cv_diff_max")?;

        for (tag, scale, dims_w, dx_w, su_steps, avg_step) in [
            ("1.0x", 1.0_f64, [112usize, 32, 32], 0.040_f64, 1000usize, 50usize),
            ("1.5x", 1.5, [168, 48, 48], 0.040 / 1.5, 1500, 75),
            ("2.0x", 2.0, [224, 64, 64], 0.020, 2000, 100),
        ] {
            let t0 = Instant::now();
            let [wx, wy, wz] = dims_w;
            let n_w = wx * wy * wz;
            let origin_w = [-1.90, -0.5 * (wy as f64) * dx_w, -0.5 * (wz as f64) * dx_w];
            let sp_in = ((5.0 * scale).round() as usize).max(5);
            let sp_out = ((8.0 * scale).round() as usize).max(8);
            let sponge_w = make_lbm_sponge(dims_w, sp_in, sp_out);
            let geom_buf = bake_lbm_geom(
                &rt,
                &les,
                &LesBodyKind::Craft {
                    brick: Some(wig.clone()),
                    foils: Vec::new(),
                },
                dims_w,
                origin_w,
                dx_w,
                &sponge_w,
            )?;
            let geom_vec = geom_buf.to_vec();
            let n_sol = geom_vec.iter().filter(|g| g._1 == 1).count();
            let s_wet = lbm_wigley_wet_area(&geom_vec, dims_w);
            let q_s = 0.5 * u_w * u_w * s_wet;
            let l_cells = WIGLEY_L / dx_w;
            let nu_w = u_w * l_cells / 5.0e5;
            let mass0 = (n_w - n_sol) as f64;
            let ctx = pack_les_ctx(dims_w, nu_w, 0.98, LesSgsModel::Vreman, [u_w, 0.0, 0.0], 0.12);
            let dims_raw = pack_les_dims(dims_w);

            let mut state = rt
                .buffer_from_slice(&pack_lbm_init_state(&geom_vec, u_w))
                .map_err(|e| e.to_string())?;
            let mut scratch = rt
                .alloc_zeroed::<LesStateCell>(n_w)
                .map_err(|e| e.to_string())?;
            les.step_sdf_n(&mut state, &mut scratch, &geom_buf, ctx, su_steps)?;

            let mut fxs = Vec::with_capacity(8);
            let mut fx_cvs = Vec::with_capacity(8);
            let mut last_mass = mass0;
            for _ in 0..8 {
                les.step_sdf_n(&mut state, &mut scratch, &geom_buf, ctx, avg_step)?;
                let out_n = state.to_vec();
                let d_last = les.read_sdf_diag(&state, &geom_buf, dims_raw, nu_w)?;
                last_mass = d_last.flow.mass;
                fxs.push(d_last.force[0]);
                // 1-step CV probe from `out_n` without perturbing the next window's starting state
                les.step_sdf_into(&state, &geom_buf, ctx, &mut scratch)?;
                let out_np1 = scratch.to_vec();
                fx_cvs.push(lbm_exact_cv_drag(&out_n, &out_np1, &geom_vec, dims_w, 0.11, 0.78));
            }
            let ct_mea = (fxs.iter().sum::<f64>() / (fxs.len() as f64)) / q_s;
            let ct_cv = (fx_cvs.iter().sum::<f64>() / (fx_cvs.len() as f64)) / q_s;
            let dmass_pct = 100.0 * (last_mass - mass0).abs() / mass0;
            let wall_s = t0.elapsed().as_secs_f64();
            let ok = dmass_pct.is_finite()
                && dmass_pct <= dmass_max
                && ct_mea.is_finite()
                && (ct_min..=ct_max).contains(&ct_mea)
                && (ct_mea - ct_cv).abs() <= diff_max;
            checks.push(CheckLine::check(
                ok,
                format!(
                    "Study A {tag}_LES ({wx}x{wy}x{wz}): Ct_MEA={ct_mea:.5}, Ct_CV={ct_cv:.5}, dMass={dmass_pct:.3}% ({wall_s:.1}s)"
                ),
            ));
            rec_a.insert(
                format!("{tag}_LES"),
                json!({
                    "ct_mea": ct_mea,
                    "ct_cv": ct_cv,
                    "dmass_pct": dmass_pct,
                    "wall_s": wall_s,
                }),
            );
        }
        records.insert("study_a".to_string(), Value::Object(rec_a));
    }

    // =========================================================================
    // STUDY B: LBM 3D H105 Hydrofoil (1.0x vs 2.0x, alpha = 8 deg, AR = 1.23, Re = 1e5)
    // =========================================================================
    if sel.b {
        let mut rec_b = Map::new();
        let foil_b = study_b_h105_foil();
        let u_foil = 0.085_f64;
        let cl_min = req_bound(bounds, "study_b_cl_min")?;
        let cl_max = req_bound(bounds, "study_b_cl_max")?;
        let cd_min = req_bound(bounds, "study_b_cd_min")?;
        let cd_max = req_bound(bounds, "study_b_cd_max")?;

        for (tag, scale, dims_f, dx_f, su_steps, avg_step) in [
            ("1.0x", 1.0_f64, [96usize, 48, 48], 0.020_f64, 800usize, 50usize),
            ("2.0x", 2.0, [192, 96, 96], 0.010, 1600, 100),
        ] {
            let t0 = Instant::now();
            let [nx, ny, nz] = dims_f;
            let n_f = nx * ny * nz;
            let origin_f = [-0.50, -0.48, -0.48];
            let sp_in = (4.0 * scale).round() as usize;
            let sp_out = (8.0 * scale).round() as usize;
            let sponge_f = make_lbm_sponge(dims_f, sp_in, sp_out);
            let geom_buf = bake_lbm_geom(
                &rt,
                &les,
                &LesBodyKind::Craft {
                    brick: None,
                    foils: vec![foil_b.clone()],
                },
                dims_f,
                origin_f,
                dx_f,
                &sponge_f,
            )?;
            let geom_vec = geom_buf.to_vec();
            let c_cells = 0.44 / dx_f;
            let b_cells = 0.54 / dx_f;
            let nu_f = u_foil * c_cells / 1.0e5;
            let q_s = 0.5 * u_foil * u_foil * c_cells * b_cells;
            let ctx = pack_les_ctx(dims_f, nu_f, 0.98, LesSgsModel::Vreman, [u_foil, 0.0, 0.0], 0.12);
            let dims_raw = pack_les_dims(dims_f);

            let mut state = rt
                .buffer_from_slice(&pack_lbm_init_state(&geom_vec, u_foil))
                .map_err(|e| e.to_string())?;
            let mut scratch = rt
                .alloc_zeroed::<LesStateCell>(n_f)
                .map_err(|e| e.to_string())?;
            les.step_sdf_n(&mut state, &mut scratch, &geom_buf, ctx, su_steps)?;

            let mut cls = Vec::with_capacity(8);
            let mut cds = Vec::with_capacity(8);
            for _ in 0..8 {
                les.step_sdf_n(&mut state, &mut scratch, &geom_buf, ctx, avg_step)?;
                let d = les.read_sdf_diag(&state, &geom_buf, dims_raw, nu_f)?;
                cls.push(d.force[2] / q_s);
                cds.push(d.force[0] / q_s);
            }
            let cl_m = cls.iter().sum::<f64>() / (cls.len() as f64);
            let cd_m = cds.iter().sum::<f64>() / (cds.len() as f64);
            let ld = if cd_m.abs() > 1.0e-9 { cl_m / cd_m } else { f64::NAN };
            let wall_s = t0.elapsed().as_secs_f64();
            let ok = cl_m.is_finite()
                && cd_m.is_finite()
                && (cl_min..=cl_max).contains(&cl_m)
                && (cd_min..=cd_max).contains(&cd_m);
            checks.push(CheckLine::check(
                ok,
                format!(
                    "Study B {tag}_LES ({nx}x{ny}x{nz}): CL={cl_m:.4}, CD={cd_m:.4}, L/D={ld:.2} ({wall_s:.1}s)"
                ),
            ));
            rec_b.insert(
                format!("{tag}_LES"),
                json!({
                    "cl": cl_m,
                    "cd": cd_m,
                    "ld": ld,
                    "wall_s": wall_s,
                }),
            );
        }
        records.insert("study_b".to_string(), Value::Object(rec_b));
    }

    // =========================================================================
    // STUDY C: Two-Phase `lam_interfoam` Baked Wigley Hull (1.0x vs 2.0x, Fn = 0.25)
    // =========================================================================
    let u_wig = 0.25 * (GRAV * WIGLEY_L).sqrt();
    let exact_buoy_w = 1000.0 * GRAV * (4.0 / 9.0) * WIGLEY_L * WIGLEY_B * WIGLEY_T;
    let q_s_wig = 0.5 * 1000.0 * u_wig * u_wig * WIGLEY_SWET;

    if sel.c {
        let mut rec_c = Map::new();
        let dvol_max = req_bound(bounds, "study_c_dvol_pct_max")?;
        let buoy_max = req_bound(bounds, "study_c_buoy_err_pct_max")?;
        let ct_min = req_bound(bounds, "study_c_ct_min")?;
        let ct_max = req_bound(bounds, "study_c_ct_max")?;

        for (tag, scale, dims_w, dx_w, dt_w, n_steps) in [
            ("1.0x", 1.0_f64, [112usize, 36, 36], 0.042_f64, 0.0040_f64, 320usize),
            ("2.0x", 2.0, [224, 72, 72], 0.021, 0.0020, 640),
        ] {
            let [wx, wy, wz] = dims_w;
            let n_w = wx * wy * wz;
            let origin_w = [-1.80, -0.5 * (wy as f64) * dx_w, -0.84];
            let sp_in = (6.0 * scale).round() as usize;
            let sp_out = (10.0 * scale).round() as usize;
            let (sg_w, base_w) =
                build_uniform_interfoam_tank(dims_w, origin_w, dx_w, 0.0, u_wig, sp_in, sp_out);
            let baked = ifoam.bake_stretched_sdf_geom(
                &base_w,
                &sg_w,
                0.0,
                &InterfoamBodyKind::Brick(wig.clone()),
                &pose_id,
            )?;
            let st0_w = zero_solid_vel(&rt, &baked)?;
            let dims_raw = pack_if_dims(dims_w);
            let cfg_w = pack_if_cfg(dt_w, dx_w, u_wig, 1.0, 0.78, 0.58);
            let st_rest = zero_all_vel(&rt, &st0_w)?;
            let d_rest = ifoam.read_stretched_forces(&st_rest, dims_raw, cfg_w)?;
            let buoy_err = 100.0 * (d_rest.fz_n - exact_buoy_w) / exact_buoy_w;
            let d0 = ifoam.read_stretched_forces(&st0_w, dims_raw, cfg_w)?;
            let st0_vec = st0_w.to_vec();

            let mut mg = MgScratch::alloc_with_sst(&rt, dims_w, true)?;
            for (mode_lbl, turb) in [
                ("sst", InterfoamTurbulence::Sst),
                ("les", InterfoamTurbulence::Les),
            ] {
                let t0 = Instant::now();
                let mut grid = rt.buffer_from_slice(&st0_vec).map_err(|e| e.to_string())?;
                let mut kw = if matches!(turb, InterfoamTurbulence::Sst) {
                    Some(rt.alloc_zeroed::<lam_cfd::interfoam_gen::Complex>(n_w).map_err(|e| e.to_string())?)
                } else {
                    None
                };
                ifoam.step_stretched_sdf_n(
                    &mut grid,
                    kw.as_mut(),
                    dims_raw,
                    cfg_w,
                    &mut mg,
                    turb,
                    InterfoamPressureSolver::Mg5,
                    InterfoamVofScheme::MycPlic,
                    n_steps,
                )?;
                let step_chunk = ((10.0 * scale).round() as usize).max(10);
                let mut fxs = Vec::with_capacity(4);
                let mut d_last = d0;
                for _ in 0..4 {
                    ifoam.step_stretched_sdf_n(
                        &mut grid,
                        kw.as_mut(),
                        dims_raw,
                        cfg_w,
                        &mut mg,
                        turb,
                        InterfoamPressureSolver::Mg5,
                        InterfoamVofScheme::MycPlic,
                        step_chunk,
                    )?;
                    d_last = ifoam.read_stretched_forces(&grid, dims_raw, cfg_w)?;
                    fxs.push(d_last.fx_n);
                }
                let rt_n = fxs.iter().sum::<f64>() / (fxs.len() as f64);
                let ct = rt_n / q_s_wig;
                let dvol =
                    100.0 * (d_last.water_vol_m3 - d0.water_vol_m3).abs() / d0.water_vol_m3.max(1.0e-9);
                let wall_s = t0.elapsed().as_secs_f64();
                let ok = dvol.is_finite()
                    && dvol <= dvol_max
                    && buoy_err.abs() <= buoy_max
                    && ct.is_finite()
                    && (ct_min..=ct_max).contains(&ct);
                checks.push(CheckLine::check(
                    ok,
                    format!(
                        "Study C {tag}_{mode_lbl}_12p ({wx}x{wy}x{wz}): buoy={buoy_err:+.2}%, Rt={rt_n:.2} N, Ct={ct:.5}, dVol={dvol:.2}% ({wall_s:.1}s)"
                    ),
                ));
                rec_c.insert(
                    format!("{tag}_{mode_lbl}_12p"),
                    json!({
                        "buoy_err_pct": buoy_err,
                        "rt": rt_n,
                        "ct": ct,
                        "dvol_pct": dvol,
                        "wall_s": wall_s,
                    }),
                );
            }
        }
        records.insert("study_c".to_string(), Value::Object(rec_c));
    }

    // =========================================================================
    // STUDY D: Two-Phase `lam_interfoam` H105 + Piercing T-Strut (1.0x vs 2.0x)
    // =========================================================================
    let foils_d = h105_strut_foils();

    if sel.d {
        let mut rec_d = Map::new();
        let dvol_max = req_bound(bounds, "study_d_dvol_pct_max")?;
        let ld_min = req_bound(bounds, "study_d_ld_min")?;
        let ld_max = req_bound(bounds, "study_d_ld_max")?;

        for (tag, scale, dims_f, dx_f, dt_f, n_steps, modes) in [
            (
                "1.0x",
                1.0_f64,
                [96usize, 48, 48],
                0.040_f64,
                0.0030_f64,
                320usize,
                [("sst", InterfoamTurbulence::Sst, 12usize), ("les", InterfoamTurbulence::Les, 24)],
            ),
            (
                "2.0x",
                2.0,
                [192, 96, 96],
                0.020,
                0.0015,
                640,
                [("sst", InterfoamTurbulence::Sst, 24), ("les", InterfoamTurbulence::Les, 24)],
            ),
        ] {
            let [nx, ny, nz] = dims_f;
            let n_f = nx * ny * nz;
            let origin_f = [0.0, -0.5 * (ny as f64) * dx_f, 0.0];
            let sp_in = (6.0 * scale).round() as usize;
            let sp_out = (10.0 * scale).round() as usize;
            let (sg_f, base_f) =
                build_uniform_interfoam_tank(dims_f, origin_f, dx_f, 1.04, 1.95, sp_in, sp_out);
            let baked = ifoam.bake_stretched_sdf_geom(
                &base_f,
                &sg_f,
                0.0,
                &InterfoamBodyKind::Craft {
                    brick: None,
                    foils: foils_d.clone(),
                },
                &pose_id,
            )?;
            let st0_f = zero_solid_vel(&rt, &baked)?;
            let dims_raw = pack_if_dims(dims_f);
            let cfg_f = pack_if_cfg(dt_f, dx_f, 1.95, 1.0, 0.78, 0.58);
            let st_rest = zero_all_vel(&rt, &st0_f)?;
            let fz0 = ifoam.read_stretched_forces(&st_rest, dims_raw, cfg_f)?.fz_n;
            let d0 = ifoam.read_stretched_forces(&st0_f, dims_raw, cfg_f)?;
            let st0_vec = st0_f.to_vec();

            let mut mg = MgScratch::alloc_with_sst(&rt, dims_f, true)?;
            for (mode_lbl, turb, n_p) in modes {
                let t0 = Instant::now();
                let mut grid = rt.buffer_from_slice(&st0_vec).map_err(|e| e.to_string())?;
                let mut kw = if matches!(turb, InterfoamTurbulence::Sst) {
                    Some(rt.alloc_zeroed::<lam_cfd::interfoam_gen::Complex>(n_f).map_err(|e| e.to_string())?)
                } else {
                    None
                };
                ifoam.step_stretched_sdf_n(
                    &mut grid,
                    kw.as_mut(),
                    dims_raw,
                    cfg_f,
                    &mut mg,
                    turb,
                    InterfoamPressureSolver::Mg5,
                    InterfoamVofScheme::MycPlic,
                    n_steps,
                )?;
                let step_chunk = ((10.0 * scale).round() as usize).max(10);
                let mut fxs = Vec::with_capacity(4);
                let mut fzs = Vec::with_capacity(4);
                let mut d_last = d0;
                for _ in 0..4 {
                    ifoam.step_stretched_sdf_n(
                        &mut grid,
                        kw.as_mut(),
                        dims_raw,
                        cfg_f,
                        &mut mg,
                        turb,
                        InterfoamPressureSolver::Mg5,
                        InterfoamVofScheme::MycPlic,
                        step_chunk,
                    )?;
                    d_last = ifoam.read_stretched_forces(&grid, dims_raw, cfg_f)?;
                    fxs.push(d_last.fx_n);
                    fzs.push(d_last.fz_n - fz0);
                }
                let fx_m = fxs.iter().sum::<f64>() / (fxs.len() as f64);
                let fz_m = fzs.iter().sum::<f64>() / (fzs.len() as f64);
                let ld = if fx_m.is_finite() && fx_m > 1.0e-6 {
                    fz_m / fx_m
                } else {
                    f64::NAN
                };
                let dvol = if d0.water_vol_m3.is_finite() && d0.water_vol_m3 > 1.0e-9 {
                    100.0 * (d_last.water_vol_m3 - d0.water_vol_m3).abs() / d0.water_vol_m3
                } else {
                    f64::NAN
                };
                let wall_s = t0.elapsed().as_secs_f64();
                let ok = fx_m.is_finite()
                    && fx_m > 0.0
                    && fz_m.is_finite()
                    && dvol.is_finite()
                    && dvol <= dvol_max
                    && ld.is_finite()
                    && (ld_min..=ld_max).contains(&ld);
                checks.push(CheckLine::check(
                    ok,
                    format!(
                        "Study D {tag}_{mode_lbl}_{n_p}p ({nx}x{ny}x{nz}): Fx={fx_m:.2} N, Fz_dyn={fz_m:.2} N, L/D={ld:.2}, dVol={dvol:.2}% ({wall_s:.1}s)"
                    ),
                ));
                rec_d.insert(
                    format!("{tag}_{mode_lbl}_{n_p}p"),
                    json!({
                        "fx": fx_m,
                        "fz_dyn": fz_m,
                        "ld": ld,
                        "dvol_pct": dvol,
                        "wall_s": wall_s,
                    }),
                );
            }
        }
        records.insert("study_d".to_string(), Value::Object(rec_d));
    }

    // =========================================================================
    // STUDY E: Settled Two-Phase H105 + T-Strut at 3.0x (288x144x144, 48 cells/chord, LES/MG)
    // =========================================================================
    if sel.e {
        let t0 = Instant::now();
        let mut rec_e = Map::new();
        let scale = 3usize;
        let dims_e = [96 * scale, 48 * scale, 48 * scale];
        let dx_e = 0.040 / (scale as f64);
        let dt_e = 0.003 / (scale as f64);
        let speed_e = 1.95_f64;
        let origin_e = [0.0, -0.5 * (dims_e[1] as f64) * dx_e, 0.0];
        let (sg_e, base_e) =
            build_uniform_interfoam_tank(dims_e, origin_e, dx_e, 1.04, speed_e, 6 * scale, 10 * scale);
        let baked = ifoam.bake_stretched_sdf_geom(
            &base_e,
            &sg_e,
            0.0,
            &InterfoamBodyKind::Craft {
                brick: None,
                foils: foils_d.clone(),
            },
            &pose_id,
        )?;
        let mut grid = zero_solid_vel(&rt, &baked)?;
        drop(baked);
        let dims_raw = pack_if_dims(dims_e);
        let cfg_e = pack_if_cfg(dt_e, dx_e, speed_e, 1.0, 0.78, 0.58);
        let rest_e = zero_all_vel(&rt, &grid)?;
        let d_rest = ifoam.read_stretched_forces(&rest_e, dims_raw, cfg_e)?;
        drop(rest_e);
        let vol0 = d_rest.water_vol_m3;
        let buoyancy = d_rest.fz_n;

        let mut mg = MgScratch::alloc_with_sst(&rt, dims_e, false)?;
        let settle_steps = (2.4_f64 / dt_e).round() as usize;
        let chunk = (SAMPLE_S / dt_e).round() as usize;
        let n_samps = (1.6_f64 / SAMPLE_S).round() as usize;
        ifoam.step_stretched_sdf_n(
            &mut grid,
            None,
            dims_raw,
            cfg_e,
            &mut mg,
            InterfoamTurbulence::Les,
            InterfoamPressureSolver::Mg5,
            InterfoamVofScheme::MycPlic,
            settle_steps,
        )?;
        let vol_settle = ifoam.read_stretched_forces(&grid, dims_raw, cfg_e)?.water_vol_m3;
        let mut vols = Vec::with_capacity(n_samps + 1);
        vols.push(vol_settle);
        let mut drags = Vec::with_capacity(n_samps);
        let mut fzs = Vec::with_capacity(n_samps);
        for _ in 0..n_samps {
            ifoam.step_stretched_sdf_n(
                &mut grid,
                None,
                dims_raw,
                cfg_e,
                &mut mg,
                InterfoamTurbulence::Les,
                InterfoamPressureSolver::Mg5,
                InterfoamVofScheme::MycPlic,
                chunk,
            )?;
            let d = ifoam.read_stretched_forces(&grid, dims_raw, cfg_e)?;
            vols.push(d.water_vol_m3);
            drags.push(d.fx_n);
            fzs.push(d.fz_n);
        }
        let drag = drags.iter().sum::<f64>() / (drags.len() as f64);
        let lift = fzs.iter().sum::<f64>() / (fzs.len() as f64) - buoyancy;
        let half = drags.len() / 2;
        let first_half = drags[..half].iter().sum::<f64>() / (half as f64);
        let second_half = drags[half..].iter().sum::<f64>() / ((drags.len() - half) as f64);
        let ld = if drag.is_finite() && drag > 0.0 {
            lift / drag
        } else {
            f64::NAN
        };
        let v_min = vols.iter().copied().fold(f64::INFINITY, min_or_nan);
        let v_max = vols.iter().copied().fold(f64::NEG_INFINITY, max_or_nan);
        let (dvol, dvol_win) = if vol0.is_finite() && vol0 > 1.0e-9 {
            (
                100.0 * (*vols.last().unwrap() - vol0).abs() / vol0,
                100.0 * (v_max - v_min) / vol0,
            )
        } else {
            (f64::NAN, f64::NAN)
        };
        let wall_s = t0.elapsed().as_secs_f64();

        let drag_min = req_bound(bounds, "study_e_drag_min")?;
        let drag_max = req_bound(bounds, "study_e_drag_max")?;
        let dvol_max = req_bound(bounds, "study_e_dvol_pct_max")?;
        let dvol_win_max = req_bound(bounds, "study_e_dvol_window_pct_max")?;
        let ld_min = req_bound(bounds, "study_e_ld_min")?;
        let ld_max = req_bound(bounds, "study_e_ld_max")?;
        let ok = drag.is_finite()
            && (drag_min..=drag_max).contains(&drag)
            && lift.is_finite()
            && dvol.is_finite()
            && dvol <= dvol_max
            && dvol_win.is_finite()
            && dvol_win <= dvol_win_max
            && ld.is_finite()
            && (ld_min..=ld_max).contains(&ld);
        checks.push(CheckLine::check(
            ok,
            format!(
                "Study E 3.0x_les_12p (288x144x144): drag={drag:.2} N (halves {first_half:.2}/{second_half:.2}), lift={lift:.2} N, L/D={ld:.3}, dVol={dvol:.2}% (win {dvol_win:.2}%) ({wall_s:.1}s)"
            ),
        ));
        rec_e.insert(
            "3.0x_les_12p".to_string(),
            json!({
                "fx": drag,
                "fz_dyn": lift,
                "drag_halves": [first_half, second_half],
                "ld": ld,
                "dvol_pct": dvol,
                "dvol_window_pct": dvol_win,
                "wall_s": wall_s,
            }),
        );
        records.insert("study_e".to_string(), Value::Object(rec_e));
    }

    // =========================================================================
    // STUDY F: Settled Two-Phase Wigley Hull in Wide, Deep Stretched Tank (128x64x48, LES/MG)
    // =========================================================================
    if sel.f {
        let t0 = Instant::now();
        let mut rec_f = Map::new();
        let dims_f = [128usize, 64, 48];
        let [nx, ny, nz] = dims_f;
        let (cx, wx, _fx_faces) =
            make_stretched_axis_free(nx, -1.45, 1.65, 0.035, None, None, None, None, 1.14, None)?;
        let (cy, wy, fy_faces) =
            make_stretched_axis_free(ny, -0.18, 0.18, 0.016, None, None, None, None, 1.18, Some(0.0))?;
        let (cz, wz, fz_faces) =
            make_stretched_axis_free(nz, -0.22, 0.08, 0.015, None, None, None, Some(8), 1.18, Some(0.0))?;
        let w_fluid = fy_faces[ny - 1] - fy_faces[1];
        let h_fluid = -fz_faces[1];
        let fn_h = u_wig / (GRAV * h_fluid).sqrt();
        if !(w_fluid / WIGLEY_L >= 1.0 && h_fluid / WIGLEY_L >= 0.45 && fn_h <= 0.55) {
            return Err(format!(
                "Study F stretched tank violates open-water limits: W/L={:.2}, h/L={:.2}, Fn_h={:.3}",
                w_fluid / WIGLEY_L,
                h_fluid / WIGLEY_L,
                fn_h
            ));
        }

        let wx_min = wx.iter().copied().fold(f64::INFINITY, f64::min);
        let wy_min = wy.iter().copied().fold(f64::INFINITY, f64::min);
        let wz_min = wz.iter().copied().fold(f64::INFINITY, f64::min);
        let dx_ref = (wx_min * wy_min * wz_min).cbrt();
        let dt_f = 0.003_f64;
        let sgrid = StretchedGrid3D { cx, wx, cy, wy, cz, wz };

        let base_cells = build_stretched_cells(dims_f, &sgrid, |ix, iy, iz| -> IfSdfCell {
            let mut sp = 0.0_f64;
            if ix < 12 {
                let s = 1.0 - ((ix as f64) + 0.5) / 12.0;
                sp = sp.max(0.65 * s * s);
            }
            if ix >= nx - 12 {
                let s = 1.0 - (((nx - 1 - ix) as f64) + 0.5) / 12.0;
                sp = sp.max(0.65 * s * s);
            }
            let bc = if iy == 0 || iy == ny - 1 || iz == 0 {
                -1.0
            } else if iz == nz - 1 {
                -2.0
            } else {
                sp
            };
            let fl = if bc > -0.5 { 1.0 } else { 0.0 };
            let atm = if bc < -1.75 { 1.0 } else { 0.0 };
            let z = sgrid.cz[iz];
            let dz = sgrid.wz[iz];
            let gz = GRAV * z;
            let alpha = (0.5 - z / dz.max(1.0e-6)).clamp(0.0, 1.0) * fl;
            make_sdf_cell(
                alpha,
                1.0e-4 * fl,
                gz,
                bc,
                10.0,
                0.0,
                [u_wig * (fl + atm), 0.0, 0.0],
                0.0,
                [1.0, 1.0, 1.0],
            )
        });

        let baked = ifoam.bake_stretched_sdf_geom(
            &base_cells,
            &sgrid,
            0.0,
            &InterfoamBodyKind::Brick(wig.clone()),
            &pose_id,
        )?;
        let mut grid = zero_solid_vel(&rt, &baked)?;
        drop(baked);
        let dims_raw = pack_if_dims(dims_f);
        let cfg_f = pack_if_cfg(dt_f, dx_ref, u_wig, 1.0, 0.78, 0.58);
        let rest_f = zero_all_vel(&rt, &grid)?;
        let d_rest = ifoam.read_stretched_forces(&rest_f, dims_raw, cfg_f)?;
        drop(rest_f);
        let vol0 = d_rest.water_vol_m3;
        let rest_fx = d_rest.fx_n;
        let buoy_err = 100.0 * (d_rest.fz_n - exact_buoy_w) / exact_buoy_w;

        let mut mg = MgScratch::alloc_with_sst(&rt, dims_f, false)?;
        let settle_steps = (3.2_f64 / dt_f).round() as usize;
        let n_samps = 40usize;
        let chunk = ((3.2_f64 / (n_samps as f64)) / dt_f).round() as usize;
        ifoam.step_stretched_sdf_n(
            &mut grid,
            None,
            dims_raw,
            cfg_f,
            &mut mg,
            InterfoamTurbulence::Les,
            InterfoamPressureSolver::Mg5,
            InterfoamVofScheme::MycPlic,
            settle_steps,
        )?;
        let vol_settle = ifoam.read_stretched_forces(&grid, dims_raw, cfg_f)?.water_vol_m3;
        let mut vols = Vec::with_capacity(n_samps + 1);
        vols.push(vol_settle);
        let mut drags = Vec::with_capacity(n_samps);
        for _ in 0..n_samps {
            ifoam.step_stretched_sdf_n(
                &mut grid,
                None,
                dims_raw,
                cfg_f,
                &mut mg,
                InterfoamTurbulence::Les,
                InterfoamPressureSolver::Mg5,
                InterfoamVofScheme::MycPlic,
                chunk,
            )?;
            let d = ifoam.read_stretched_forces(&grid, dims_raw, cfg_f)?;
            vols.push(d.water_vol_m3);
            drags.push(d.fx_n);
        }
        let drag = drags.iter().sum::<f64>() / (drags.len() as f64);
        let half = drags.len() / 2;
        let first_half = drags[..half].iter().sum::<f64>() / (half as f64);
        let second_half = drags[half..].iter().sum::<f64>() / ((drags.len() - half) as f64);
        let ct = drag / q_s_wig;
        let v_min = vols.iter().copied().fold(f64::INFINITY, min_or_nan);
        let v_max = vols.iter().copied().fold(f64::NEG_INFINITY, max_or_nan);
        let (dvol, dvol_win) = if vol0.is_finite() && vol0 > 1.0e-9 {
            (
                100.0 * (*vols.last().unwrap() - vol0).abs() / vol0,
                100.0 * (v_max - v_min) / vol0,
            )
        } else {
            (f64::NAN, f64::NAN)
        };
        let wall_s = t0.elapsed().as_secs_f64();

        let dvol_max = req_bound(bounds, "study_f_dvol_pct_max")?;
        let buoy_max = req_bound(bounds, "study_f_buoy_err_pct_max")?;
        let rest_fx_max = req_bound(bounds, "study_f_rest_fx_max")?;
        let ct_min = req_bound(bounds, "study_f_ct_min")?;
        let ct_max = req_bound(bounds, "study_f_ct_max")?;
        let ok = dvol.is_finite()
            && dvol <= dvol_max
            && dvol_win.is_finite()
            && buoy_err.is_finite()
            && buoy_err.abs() <= buoy_max
            && rest_fx.is_finite()
            && rest_fx.abs() <= rest_fx_max
            && ct.is_finite()
            && (ct_min..=ct_max).contains(&ct);
        checks.push(CheckLine::check(
            ok,
            format!(
                "Study F stretched_les_mg (128x64x48): rest_buoy={buoy_err:+.2}% (|Fx|={:.2e} N), drag={drag:.2} N (halves {first_half:.2}/{second_half:.2}), Ct={ct:.5}, dVol={dvol:.2}% (win {dvol_win:.2}%) ({wall_s:.1}s)",
                rest_fx.abs()
            ),
        ));
        rec_f.insert(
            "stretched_les_mg".to_string(),
            json!({
                "ct": ct,
                "drag_n": drag,
                "drag_halves": [first_half, second_half],
                "dvol_pct": dvol,
                "dvol_window_pct": dvol_win,
                "buoy_err_pct": buoy_err,
                "rest_fx_N": rest_fx,
                "wall_s": wall_s,
            }),
        );
        records.insert("study_f".to_string(), Value::Object(rec_f));
    }

    records.insert("backend".to_string(), json!(backend_name));
    Ok((backend_name, checks, Value::Object(records)))
}
