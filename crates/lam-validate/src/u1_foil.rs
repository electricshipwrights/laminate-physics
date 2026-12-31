//! Native Rust `U1_urans_foil` Viscous Hydrofoil EFD Validation Suite (`u1_foil`,
//! replacing `scripts/validate_viscous_hydrofoil.py`).
//!
//! Validates the sharp fluid-side GCIBM (`phi > 0`) + Spalding wall-law `lam_interfoam`
//! stretched solver against the five `future_phase_gates.U1_urans_foil` benchmarks in
//! `validation/baselines.json`, `validation/literature/literature_validation.json`,
//! `validation/literature/naca0012_ladson_tmr.json`, and
//! `validation/literature/zarruk_2014_amc_naca0009.json`:
//!
//! 1. `naca0012`    (U1-1): 2D symmetric NACA 0012 (`Re_c = 3e6`, `alpha = 0, 4, 8 deg`,
//!    stretched `s96` with `c/dz = 96`, `c/dx_LE = 144`, `LES` & `SST`).
//! 2. `naca2412`    (U1-2): 2D cambered NACA 2412 (`Re_c = 3e6`, `alpha = -2, 0, +2, +5 deg`,
//!    stretched `s96`, `LES` & `SST`) vs Abbott & von Doenhoff (1959).
//! 3. `helmbold`    (U1-3): 3D finite NACA 0012 rectangular half-wings (`AR = 4, 6`,
//!    stretched `SST`, `c/dz = 80`, `c/dx = 56`, `alpha = 0, 5 deg`, 3 vertical offsets) vs
//!    Helmbold (1942) finite-wing lift-curve slope & induced drag.
//! 4. `amc0009`     (U1-5): 3D tapered NACA 0009 hydrofoil in the AMC water tunnel
//!    (`Re = 1e6`, `alpha = 2, 4, 6 deg`, stretched `SST` `s90`, 3 vertical offsets) vs
//!    Zarruk et al. (2014) lift, pitching moment, and drag (+ fairing-disk tare).
//! 5. `freesurface` (U1-4): 2D two-phase VOF submerged NACA 0012 (`h/c = 2.50..0.375`,
//!    `alpha = 5 deg`, `Fn_c = 3.0`, stretched `SST + MYC-PLIC + MG-PCG`, `c/dx = 48`) vs
//!    Parkin, Perry & Wu (1956) / Wadlin et al. (1955) high-Fn free-surface lift-loss theory.
//!
//! Optional environment knobs (matching the legacy CLI flags):
//! - `LAM_U1_FOIL_ONLY`: comma-separated subset of `naca0012,naca2412,helmbold,amc0009,freesurface`
//!   (or `all`); preserves existing suites in `--json-out` on partial runs.
//! - `LAM_U1_FOIL_MODE`: `both` (default), `les`, or `sst`.
//! - `LAM_U1_FOIL_FINE`: `1`/`true` to also run fine `s128` 2D and `s128` AMC convergence grids.
//! - `LAM_U1_FOIL_AMC_RE`: AMC Reynolds number (`2e5`, `4e5`, `6e5`, `8e5`, or `1e6`; default `1e6`).
//! - `LAM_U1_FOIL_AMC_ALPHAS`: comma-separated AMC incidence angles (default `2,4,6`).
//! - `LAM_U1_FOIL_AMC_ALIGNED`: `1`/`true` to run AMC at aligned `z_off = 0` only.
//! - `LAM_U1_FOIL_AMC_FINE_ALL`: `1`/`true` to run all AMC angles on `s128` when fine mode is enabled.

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::path::Path;
use std::time::Instant;

use lam_cfd::foil_sdf::{H105SectionSpec, SdfFoil3DSpec, SdfPoseSpec};
use lam_cfd::interfoam::{
    GRAV, IfCfg, IfDims, IfSdfCell, IfSdfSCell, InterfoamBodyKind, InterfoamPressureSolver,
    InterfoamSolver, InterfoamTurbulence, InterfoamVofScheme, MgScratch, StretchedGrid3D,
    build_naca4_stretched_geom_2d, build_stretched_cells, make_foil_chord_axis, make_sdf_cell,
    make_stretched_axis_free, make_wall_bounded_stretched_axis, pack_dims as pack_if_dims,
    pack_if_cfg, zero_solid_vel,
};
use lam_cfd::interfoam_gen as ifg;
use lam_rt::{Backend, Buffer, Runtime};
use serde_json::{Map, Value, json};

use crate::{CheckLine, ValidateOptions, load_json, round_dp};

const Z_OFFSETS_3D: [f64; 3] = [0.0, -1.0 / 3.0, 1.0 / 3.0];
const PRGH_3D_STRETCHED_STAGE: &str = "if4_sdf_stretched_prgh_mg:1";

#[derive(Clone, Debug)]
struct U1Config {
    run_naca0012: bool,
    run_naca2412: bool,
    run_helmbold: bool,
    run_amc0009: bool,
    run_freesurface: bool,
    modes_2d: Vec<InterfoamTurbulence>,
    mode_3d: InterfoamTurbulence,
    fine: bool,
    amc_re: f64,
    amc_alphas: Vec<f64>,
    amc_aligned: bool,
    amc_fine_all: bool,
}

impl U1Config {
    fn is_full(&self) -> bool {
        self.run_naca0012
            && self.run_naca2412
            && self.run_helmbold
            && self.run_amc0009
            && self.run_freesurface
    }
}

fn turb_tag(t: InterfoamTurbulence) -> &'static str {
    match t {
        InterfoamTurbulence::Les => "les",
        InterfoamTurbulence::Sst => "sst",
    }
}

fn mean(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return f64::NAN;
    }
    vals.iter().sum::<f64>() / (vals.len() as f64)
}

fn spread_rel(vals: &[f64], ref_val: f64) -> f64 {
    if vals.is_empty() || !ref_val.is_finite() || ref_val.abs() <= 1.0e-15 {
        return f64::NAN;
    }
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &v in vals {
        if !v.is_finite() {
            return f64::NAN;
        }
        if v < lo {
            lo = v;
        }
        if v > hi {
            hi = v;
        }
    }
    (hi - lo) / ref_val.abs()
}

fn max_abs_or_nan(vals: &[f64]) -> f64 {
    let mut acc = 0.0_f64;
    for &v in vals {
        if !v.is_finite() {
            return f64::NAN;
        }
        acc = acc.max(v.abs());
    }
    acc
}

fn max_or_nan_slice(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return f64::NAN;
    }
    let mut acc = f64::NEG_INFINITY;
    for &v in vals {
        if !v.is_finite() {
            return f64::NAN;
        }
        if v > acc {
            acc = v;
        }
    }
    acc
}

fn min_or_nan_slice(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return f64::NAN;
    }
    let mut acc = f64::INFINITY;
    for &v in vals {
        if !v.is_finite() {
            return f64::NAN;
        }
        if v < acc {
            acc = v;
        }
    }
    acc
}

fn env_bool(key: &str) -> bool {
    std::env::var(key)
        .ok()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
}

fn parse_only_str(raw: &str) -> Result<(bool, bool, bool, bool, bool), String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("all") {
        return Ok((true, true, true, true, true));
    }
    let (mut n0, mut n2, mut he, mut am, mut fs) = (false, false, false, false, false);
    for tok in trimmed.split(',').map(|s| s.trim().to_ascii_lowercase()) {
        if tok.is_empty() {
            return Err(format!(
                "empty token in LAM_U1_FOIL_ONLY=`{raw}` (expected naca0012,naca2412,helmbold,amc0009,freesurface or all)"
            ));
        }
        match tok.as_str() {
            "naca0012" => n0 = true,
            "naca2412" => n2 = true,
            "helmbold" => he = true,
            "amc0009" => am = true,
            "freesurface" => fs = true,
            other => {
                return Err(format!(
                    "unknown LAM_U1_FOIL_ONLY token `{other}` (expected naca0012, naca2412, helmbold, amc0009, freesurface, or all)"
                ));
            }
        }
    }
    Ok((n0, n2, he, am, fs))
}

fn parse_mode_str(raw: &str) -> Result<(Vec<InterfoamTurbulence>, InterfoamTurbulence), String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "both" | "all" => Ok((
            vec![InterfoamTurbulence::Les, InterfoamTurbulence::Sst],
            InterfoamTurbulence::Sst,
        )),
        "les" => Ok((vec![InterfoamTurbulence::Les], InterfoamTurbulence::Les)),
        "sst" => Ok((vec![InterfoamTurbulence::Sst], InterfoamTurbulence::Sst)),
        other => Err(format!(
            "unknown LAM_U1_FOIL_MODE `{other}` (expected both, all, les, or sst)"
        )),
    }
}

fn parse_alphas_str(raw: &str) -> Result<Vec<f64>, String> {
    let mut out = Vec::new();
    for tok in raw.split(',').map(str::trim) {
        if tok.is_empty() {
            return Err(format!("empty angle token in LAM_U1_FOIL_AMC_ALPHAS=`{raw}`"));
        }
        let v: f64 = tok
            .parse()
            .map_err(|_| format!("invalid angle `{tok}` in LAM_U1_FOIL_AMC_ALPHAS"))?;
        if !v.is_finite() {
            return Err(format!("non-finite angle `{tok}` in LAM_U1_FOIL_AMC_ALPHAS"));
        }
        out.push(v);
    }
    if out.is_empty() {
        return Err("LAM_U1_FOIL_AMC_ALPHAS must contain at least one angle".to_string());
    }
    Ok(out)
}

fn parse_config_from_env() -> Result<U1Config, String> {
    let (run_naca0012, run_naca2412, run_helmbold, run_amc0009, run_freesurface) =
        match std::env::var("LAM_U1_FOIL_ONLY") {
            Ok(raw) => parse_only_str(&raw)?,
            Err(_) => (true, true, true, true, true),
        };
    let (modes_2d, mode_3d) = match std::env::var("LAM_U1_FOIL_MODE") {
        Ok(raw) => parse_mode_str(&raw)?,
        Err(_) => parse_mode_str("both")?,
    };
    let amc_re = match std::env::var("LAM_U1_FOIL_AMC_RE") {
        Ok(raw) if !raw.trim().is_empty() => {
            let v: f64 = raw
                .trim()
                .parse()
                .map_err(|_| format!("invalid LAM_U1_FOIL_AMC_RE=`{raw}`"))?;
            if !v.is_finite() || v <= 0.0 {
                return Err(format!("invalid LAM_U1_FOIL_AMC_RE=`{raw}`"));
            }
            v
        }
        _ => 1.0e6,
    };
    let amc_alphas = match std::env::var("LAM_U1_FOIL_AMC_ALPHAS") {
        Ok(raw) if !raw.trim().is_empty() => parse_alphas_str(&raw)?,
        _ => vec![2.0, 4.0, 6.0],
    };
    Ok(U1Config {
        run_naca0012,
        run_naca2412,
        run_helmbold,
        run_amc0009,
        run_freesurface,
        modes_2d,
        mode_3d,
        fine: env_bool("LAM_U1_FOIL_FINE"),
        amc_re,
        amc_alphas,
        amc_aligned: env_bool("LAM_U1_FOIL_AMC_ALIGNED"),
        amc_fine_all: env_bool("LAM_U1_FOIL_AMC_FINE_ALL"),
    })
}

fn stretched_sponge_bc_x(cx: &[f64], x_in_end: f64, x_out_start: f64, strength: f64) -> Vec<f64> {
    if cx.is_empty() {
        return Vec::new();
    }
    let x0 = cx[0];
    let x1 = *cx.last().unwrap_or(&x0);
    let span_in = (x_in_end - x0).max(1.0e-6);
    let span_out = (x1 - x_out_start).max(1.0e-6);
    cx.iter()
        .map(|&x| {
            if x < x_in_end {
                let t = (x_in_end - x) / span_in;
                t * t * strength
            } else if x > x_out_start {
                let t = (x - x_out_start) / span_out;
                t * t * strength
            } else {
                0.0
            }
        })
        .collect()
}

fn uniform_sponge_bc_x(nx: usize, sp_in: usize, sp_out: usize, strength: f64) -> Vec<f64> {
    let mut bc = vec![0.0_f64; nx];
    for (i, v) in bc.iter_mut().enumerate().take(sp_in.min(nx)) {
        let t = ((sp_in - i) as f64) / (sp_in.max(1) as f64);
        *v = t * t * strength;
    }
    let out_start = nx.saturating_sub(sp_out);
    for (k, v) in bc.iter_mut().skip(out_start).enumerate() {
        let t = ((k + 1) as f64) / (sp_out.max(1) as f64);
        *v = t * t * strength;
    }
    bc
}

fn check_cells_finite(cells: &[IfSdfSCell], label: &str) -> Result<(), String> {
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
            return Err(format!("{label} produced non-finite state at cell {idx}"));
        }
    }
    Ok(())
}

/// Evaluates viscous-only `(fx_v, fz_v)` [N] by zeroing `p_rgh` (leaving `gz` unchanged, matching
/// `validate_viscous_hydrofoil.py` `_run_if6_diag` / `_run_if6_wrench`).
fn eval_viscous_only_forces(
    rt: &Runtime,
    ifoam: &InterfoamSolver,
    cells: &[IfSdfSCell],
    dims_raw: IfDims,
    if_cfg: IfCfg,
) -> Result<(f64, f64), String> {
    let mut work = cells.to_vec();
    for sc in &mut work {
        sc._1._2._2._1.x = 0.0;
    }
    let buf = rt.buffer_from_slice(&work).map_err(|e| e.to_string())?;
    let d = ifoam.read_stretched_forces(&buf, dims_raw, if_cfg)?;
    Ok((d.fx_n, d.fz_n))
}

fn req_bound(obj: &Value, key: &str) -> Result<f64, String> {
    obj.get(key)
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite())
        .ok_or_else(|| format!("missing or non-finite baseline bound `{key}`"))
}

fn opt_bound(obj: &Value, key: &str) -> Result<Option<f64>, String> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_f64()
            .filter(|x| x.is_finite())
            .map(Some)
            .ok_or_else(|| format!("non-finite baseline bound `{key}`")),
    }
}

// =============================================================================
// U1-1 & U1-2: 2D Stretched NACA 0012 / NACA 2412 Polars
// =============================================================================

#[allow(clippy::too_many_arguments)]
fn build_2d_naca_grid(
    chord: f64,
    c_cells: usize,
    c_dx_le: usize,
    c_dx_te: usize,
    c_dx_mid: usize,
) -> Result<(StretchedGrid3D, f64, f64, f64, usize), String> {
    let dz_fine = chord / (c_cells as f64);
    let dy = chord / 48.0;
    let ny = 4usize;
    let (cx, wx, _) = make_foil_chord_axis(
        -0.27 * chord,
        -0.18 * chord,
        chord / (c_dx_le as f64),
        0.65 * chord,
        0.78 * chord,
        chord / (c_dx_te as f64),
        -2.2 * chord,
        4.0 * chord,
        Some(chord / (c_dx_mid as f64)),
        1.14,
        1.15,
        16,
    )?;
    let nz_side = if c_cells >= 120 { 32 } else { 30 };
    let (cz0, wz) = make_wall_bounded_stretched_axis(
        -5.0 * chord,
        5.0 * chord,
        -0.10 * chord,
        0.16 * chord,
        dz_fine,
        nz_side,
        nz_side,
        1.15,
        Some(0.0),
    )?;
    let cy: Vec<f64> = (0..ny).map(|j| ((j as f64) + 0.5) * dy).collect();
    let wy = vec![dy; ny];
    let wx_min = min_or_nan_slice(&wx);
    let dx_min = wx_min.min(dz_fine);
    let sgrid = StretchedGrid3D { cx, wx, cy, wy, cz: cz0, wz };
    Ok((sgrid, dz_fine, dy, dx_min, ny))
}

#[allow(clippy::too_many_arguments)]
fn run_2d_naca_polar(
    rt: &Runtime,
    ifoam: &InterfoamSolver,
    name: &str,
    m: f64,
    p: f64,
    t: f64,
    points: &[(f64, f64, f64)],
    c_cells: usize,
    modes: &[InterfoamTurbulence],
    n_transits: f64,
    c_dx_le: usize,
    c_dx_te: usize,
    c_dx_mid: usize,
    z_offsets: &[f64],
) -> Result<Value, String> {
    let chord = 0.50_f64;
    let u = 6.0_f64; // Re_c = 3.0e6 (nu = 1e-6)
    let rho = 1000.0_f64;
    let (sgrid, dz_fine, dy, dx_min, ny) =
        build_2d_naca_grid(chord, c_cells, c_dx_le, c_dx_te, c_dx_mid)?;
    let dims = sgrid.dims();
    let [nx, _, nz] = dims;
    let n_cells = nx * ny * nz;
    let dt = 0.22 * dx_min / u;
    let n_steps = ((n_transits * chord) / (u * dt)).round() as usize;
    let q_s = 0.5 * rho * u * u * chord * ((ny as f64) * dy);
    let bc_x = stretched_sponge_bc_x(&sgrid.cx, -1.25 * chord, 2.25 * chord, 0.65);
    let dims_raw = pack_if_dims(dims);
    let if_cfg = pack_if_cfg(dt, dz_fine, u, 0.0, 0.78, 0.58);
    let need_sst = modes.contains(&InterfoamTurbulence::Sst);
    let mut mg = MgScratch::alloc_with_sst(rt, dims, need_sst)?;

    let mut out_modes: BTreeMap<String, Vec<Value>> = BTreeMap::new();
    for &mode in modes {
        out_modes.insert(turb_tag(mode).to_string(), Vec::with_capacity(points.len()));
    }

    let wx_min = min_or_nan_slice(&sgrid.wx);
    for &(alpha, cl_efd, cd_efd) in points {
        let offs: &[f64] = if m == 0.0 && alpha == 0.0 {
            &[0.0]
        } else {
            z_offsets
        };
        let mut init_states: Vec<Vec<IfSdfSCell>> = Vec::with_capacity(offs.len());
        for &z_off in offs {
            let cz_sh: Vec<f64> = sgrid.cz.iter().map(|&z| z + z_off * dz_fine).collect();
            let (phi2, ox2, oy2, oz2) = build_naca4_stretched_geom_2d(
                &sgrid.cx, &sgrid.wx, &cz_sh, &sgrid.wz, dy, m, p, t, chord, alpha, 0.0, 0.0,
            )?;
            let cells = build_stretched_cells(dims, &sgrid, |ix, _iy, iz| -> IfSdfCell {
                let bc = if iz == 0 || iz == nz - 1 { -1.0 } else { bc_x[ix] };
                let fl = if bc > -0.5 { 1.0 } else { 0.0 };
                let id2 = ix * nz + iz;
                let phi = phi2[id2];
                let dmin = sgrid.wx[ix].min(sgrid.wz[iz]).min(dy);
                let sig = (0.5 - phi / (2.0 * 0.65 * dmin)).clamp(0.0, 1.0);
                let chi = sig * sig * (3.0 - 2.0 * sig) * fl;
                let u0 = if phi > 0.0 { u * fl } else { 0.0 };
                make_sdf_cell(
                    fl,
                    1.0e-5 * fl,
                    -1.0e-3,
                    bc,
                    phi,
                    chi,
                    [u0, 0.0, 0.0],
                    0.0,
                    [ox2[id2], oy2[id2], oz2[id2]],
                )
            });
            init_states.push(cells);
        }

        for &mode in modes {
            let mut cls = Vec::with_capacity(init_states.len());
            let mut cds = Vec::with_capacity(init_states.len());
            let mut cdvs = Vec::with_capacity(init_states.len());
            let mut t_gpu = 0.0_f64;
            for st0 in &init_states {
                let mut grid = rt.buffer_from_slice(st0).map_err(|e| e.to_string())?;
                let mut kw: Option<Buffer<ifg::Complex>> = if matches!(mode, InterfoamTurbulence::Sst)
                {
                    Some(rt.alloc_zeroed(n_cells).map_err(|e| e.to_string())?)
                } else {
                    None
                };
                let t0 = Instant::now();
                ifoam.step_stretched_sdf_n(
                    &mut grid,
                    kw.as_mut(),
                    dims_raw,
                    if_cfg,
                    &mut mg,
                    mode,
                    InterfoamPressureSolver::Mg5,
                    InterfoamVofScheme::SinglePhaseFrozen,
                    n_steps,
                )?;
                t_gpu += t0.elapsed().as_secs_f64();
                let st_cells = grid.to_vec();
                check_cells_finite(&st_cells, &format!("{name}_{}_a{alpha}", turb_tag(mode)))?;
                let d_tot = ifoam.read_stretched_forces(&grid, dims_raw, if_cfg)?;
                let (fx_v, _) = eval_viscous_only_forces(rt, ifoam, &st_cells, dims_raw, if_cfg)?;
                cls.push(d_tot.fz_n / q_s);
                cds.push(d_tot.fx_n / q_s);
                cdvs.push(fx_v / q_s);
            }
            let cl = mean(&cls);
            let cd = mean(&cds);
            let cd_v = mean(&cdvs);
            let cd_p = cd - cd_v;
            let cl_rel = if cl_efd.abs() > 0.05 {
                (cl - cl_efd).abs() / cl_efd.abs()
            } else {
                (cl - cl_efd).abs()
            };
            let cd_rel = (cd - cd_efd).abs() / cd_efd.abs();
            let l_over_d = if cd.is_finite() {
                cl / cd.max(1.0e-9)
            } else {
                f64::NAN
            };
            out_modes
                .get_mut(turb_tag(mode))
                .expect("mode key")
                .push(json!({
                    "alpha_deg": alpha,
                    "CL": round_dp(cl, 5),
                    "CD": round_dp(cd, 5),
                    "CD_p": round_dp(cd_p, 5),
                    "CD_v": round_dp(cd_v, 5),
                    "L_over_D": round_dp(l_over_d, 2),
                    "CL_efd": cl_efd,
                    "CD_efd": cd_efd,
                    "CL_rel_err": round_dp(cl_rel, 4),
                    "CD_rel_err": round_dp(cd_rel, 4),
                    "gpu_s": round_dp(t_gpu, 2),
                }));
        }
    }

    let mut modes_map = Map::new();
    for (k, v) in out_modes {
        modes_map.insert(k, Value::Array(v));
    }
    Ok(json!({
        "section": name,
        "c_cells": c_cells,
        "pressure_stage": PRGH_3D_STRETCHED_STAGE,
        "n_steps": n_steps,
        "modes": Value::Object(modes_map),
        "stretched": true,
        "c_dx_le_cells": round_dp(chord / wx_min, 1),
        "grid": [nx, ny, nz],
    }))
}

fn run_naca0012(
    rt: &Runtime,
    ifoam: &InterfoamSolver,
    lit: &Value,
    ladson: &Value,
    modes: &[InterfoamTurbulence],
    fine: bool,
) -> Result<Value, String> {
    let n0 = &lit["abbott_von_doenhoff_1959"]["naca0012"];
    let cd0_lo = n0["cd0_smooth_re3e6_lo"]
        .as_f64()
        .ok_or("missing naca0012 cd0_smooth_re3e6_lo")?;
    let cd0_hi = n0["cd0_smooth_re3e6_hi"]
        .as_f64()
        .ok_or("missing naca0012 cd0_smooth_re3e6_hi")?;
    let cd0_ref = 0.5 * (cd0_lo + cd0_hi);
    let slope_lad = ladson["mccroskey_1988_best_fit_slope"]["Re6e6_M015_cl_per_deg"]
        .as_f64()
        .ok_or("missing Ladson McCroskey slope")?;
    let pts = [
        (0.0, 0.0, 0.0062),
        (4.0, round_dp(4.0 * slope_lad, 3), 0.0068),
        (8.0, round_dp(8.0 * slope_lad, 3), 0.0085),
    ];
    let mut out = Map::new();
    out.insert(
        "s96".to_string(),
        run_2d_naca_polar(
            rt,
            ifoam,
            "NACA0012",
            0.0,
            0.0,
            0.12,
            &pts,
            96,
            modes,
            8.0,
            144,
            80,
            64,
            &[-0.25, 0.25],
        )?,
    );
    out.insert("abbott_cd0_smooth_mid".to_string(), json!(cd0_ref));
    if fine {
        out.insert(
            "s128".to_string(),
            run_2d_naca_polar(
                rt,
                ifoam,
                "NACA0012",
                0.0,
                0.0,
                0.12,
                &pts[..2],
                128,
                &modes[..1],
                8.0,
                192,
                96,
                64,
                &[-0.25, 0.25],
            )?,
        );
    }
    Ok(Value::Object(out))
}

fn run_naca2412(
    rt: &Runtime,
    ifoam: &InterfoamSolver,
    lit: &Value,
    modes: &[InterfoamTurbulence],
    fine: bool,
) -> Result<Value, String> {
    let polar = lit["abbott_von_doenhoff_1959"]["naca2412"]["polar_re3e6"]
        .as_array()
        .ok_or("missing naca2412 polar_re3e6")?;
    let mut pts = Vec::with_capacity(polar.len());
    for r in polar {
        let a = r["alpha_deg"].as_f64().ok_or("missing naca2412 alpha_deg")?;
        let cl = r["Cl"].as_f64().ok_or("missing naca2412 Cl")?;
        let cd = r["Cd"].as_f64().ok_or("missing naca2412 Cd")?;
        pts.push((a, cl, cd));
    }
    let pts_fine: Vec<(f64, f64, f64)> = pts
        .iter()
        .copied()
        .filter(|&(a, _, _)| (a - 0.0).abs() < 1.0e-9 || (a - 5.0).abs() < 1.0e-9)
        .collect();
    let mut out = Map::new();
    out.insert(
        "s96".to_string(),
        run_2d_naca_polar(
            rt,
            ifoam,
            "NACA2412",
            0.02,
            0.4,
            0.12,
            &pts,
            96,
            modes,
            8.0,
            144,
            80,
            64,
            &[-0.25, 0.25],
        )?,
    );
    if fine {
        out.insert(
            "s128".to_string(),
            run_2d_naca_polar(
                rt,
                ifoam,
                "NACA2412",
                0.02,
                0.4,
                0.12,
                &pts_fine,
                128,
                &modes[..1],
                8.0,
                192,
                96,
                64,
                &[-0.25, 0.25],
            )?,
        );
    }
    Ok(Value::Object(out))
}

// =============================================================================
// U1-3: 3D Finite NACA 0012 Wings vs Helmbold (1942)
// =============================================================================

fn build_helmbold_grid(ar: f64) -> Result<(StretchedGrid3D, f64, f64, f64), String> {
    let chord = 0.25_f64;
    let dz_fine = chord / 80.0;
    let dx_fine = chord / 56.0;
    let dy_fine = chord / 32.0;
    let half_span = 0.5 * ar * chord;
    let (cx, wx, _) = make_stretched_axis_free(
        128,
        -0.035,
        0.295,
        dx_fine,
        Some(-1.8 * chord),
        Some(3.7 * chord),
        Some(24),
        None,
        1.15,
        None,
    )?;
    let (cy, wy) = make_wall_bounded_stretched_axis(
        0.0,
        half_span + 1.5 * chord,
        0.0,
        half_span + 4.0 * dy_fine,
        dy_fine,
        0,
        18,
        1.15,
        Some(0.0),
    )?;
    let (cz0, wz) = make_wall_bounded_stretched_axis(
        -2.5 * chord,
        2.5 * chord,
        -0.04375,
        0.04375,
        dz_fine,
        29,
        29,
        1.15,
        Some(0.0),
    )?;
    Ok((
        StretchedGrid3D { cx, wx, cy, wy, cz: cz0, wz },
        dz_fine,
        dx_fine,
        half_span,
    ))
}

fn helmbold_wing_foil(half_span: f64, chord: f64, alpha_deg: f64) -> SdfFoil3DSpec {
    // Matches `validate_viscous_hydrofoil.py:run_helmbold_3d` (H105 section with thickness=0.12,
    // xThickness=0.30, camber=0, xCamber=0.40, span_min=-0.05, tip_radius=0.005, twisted about LE).
    SdfFoil3DSpec {
        section: H105SectionSpec {
            thickness: 0.12,
            x_thickness: 0.30,
            camber: 0.0,
            x_camber: 0.40,
            le_radius: None,
            te_wedge_deg: None,
            le_camber_angle_deg: None,
            te_camber_angle_deg: None,
            te_thickness: 0.0,
        },
        span_min: -0.05,
        span_max: half_span,
        chord_root: chord,
        chord_tip: chord,
        sweep_tip: 0.0,
        dihedral_tip: 0.0,
        twist_root_deg: alpha_deg,
        twist_tip_deg: alpha_deg,
        d_thickness_tip: 0.0,
        d_camber_tip: 0.0,
        tip_radius: 0.005,
        cap_min: false,
        mount_origin: [0.0, 0.0, 0.0],
        mount_quat: [1.0, 0.0, 0.0, 0.0],
        sym_axis: -1,
        sym_value: 0.0,
        demi_off: 0.0,
        csg_op: 0,
        smooth_k: 0.0,
        active: true,
    }
}

fn run_helmbold_3d(
    rt: &Runtime,
    ifoam: &InterfoamSolver,
    mode: InterfoamTurbulence,
) -> Result<Value, String> {
    let chord = 0.25_f64;
    let u = 6.0_f64; // Re_c = 1.5e6
    let rho = 1000.0_f64;
    let mut wings = Vec::with_capacity(2);

    for ar in [4.0_f64, 6.0_f64] {
        let (sgrid, dz_fine, dx_fine, half_span) = build_helmbold_grid(ar)?;
        let dims = sgrid.dims();
        let [nx, ny, nz] = dims;
        let n_cells = nx * ny * nz;
        let dt = 0.35 * dx_fine / u;
        let n_steps = ((7.0 * chord) / (u * dt)).round() as usize;
        let dims_raw = pack_if_dims(dims);
        let if_cfg = pack_if_cfg(dt, dz_fine, u, 0.0, 0.78, 0.58);
        let mut mg = MgScratch::alloc_with_sst(rt, dims, matches!(mode, InterfoamTurbulence::Sst))?;

        let bc_x = uniform_sponge_bc_x(nx, 12, 16, 0.65);
        let base_cells = build_stretched_cells(dims, &sgrid, |ix, iy, iz| -> IfSdfCell {
            let bc = if iy == 0 || iy == ny - 1 || iz == 0 || iz == nz - 1 {
                -1.0
            } else {
                bc_x[ix]
            };
            let fl = if bc > -0.5 { 1.0 } else { 0.0 };
            make_sdf_cell(fl, 1.0e-5 * fl, -1.0e-3, bc, 10.0, 0.0, [u * fl, 0.0, 0.0], 0.0, [1.0; 3])
        });
        let q_s_half = 0.5 * rho * u * u * (half_span * chord);

        let mut cl_a0 = Vec::with_capacity(Z_OFFSETS_3D.len());
        let mut cd_a0 = Vec::with_capacity(Z_OFFSETS_3D.len());
        let mut cl_a5 = Vec::with_capacity(Z_OFFSETS_3D.len());
        let mut cd_a5 = Vec::with_capacity(Z_OFFSETS_3D.len());
        let mut t_gpu = 0.0_f64;

        for (alpha_deg, cl_dst, cd_dst) in [
            (0.0_f64, &mut cl_a0, &mut cd_a0),
            (5.0_f64, &mut cl_a5, &mut cd_a5),
        ] {
            let body = InterfoamBodyKind::Craft {
                brick: None,
                foils: vec![helmbold_wing_foil(half_span, chord, alpha_deg)],
            };
            for &z_off in &Z_OFFSETS_3D {
                let z_shift = z_off * dz_fine;
                let baked = ifoam.bake_stretched_sdf_geom(
                    &base_cells,
                    &sgrid,
                    z_shift,
                    &body,
                    &SdfPoseSpec::default(),
                )?;
                let mut grid = zero_solid_vel(rt, &baked)?;
                drop(baked);
                let mut kw: Option<Buffer<ifg::Complex>> = if matches!(mode, InterfoamTurbulence::Sst)
                {
                    Some(rt.alloc_zeroed(n_cells).map_err(|e| e.to_string())?)
                } else {
                    None
                };
                let t0 = Instant::now();
                ifoam.step_stretched_sdf_n(
                    &mut grid,
                    kw.as_mut(),
                    dims_raw,
                    if_cfg,
                    &mut mg,
                    mode,
                    InterfoamPressureSolver::Mg5,
                    InterfoamVofScheme::SinglePhaseFrozen,
                    n_steps,
                )?;
                t_gpu += t0.elapsed().as_secs_f64();
                let st_cells = grid.to_vec();
                check_cells_finite(&st_cells, &format!("helmbold_ar{ar}_a{alpha_deg}"))?;
                let d = ifoam.read_stretched_forces(&grid, dims_raw, if_cfg)?;
                cl_dst.push(d.fz_n / q_s_half);
                cd_dst.push(d.fx_n / q_s_half);
            }
        }

        let cl0 = mean(&cl_a0);
        let cd0 = mean(&cd_a0);
        let cl5 = mean(&cl_a5);
        let cd5 = mean(&cd_a5);
        let cla_helm = (2.0 * PI * ar) / (2.0 + (ar * ar + 4.0).sqrt());
        let cl5_helm = cla_helm * 5.0_f64.to_radians();
        let rel_err = (cl5 - cl5_helm).abs() / cl5_helm;
        let spread = spread_rel(&cl_a5, cl5_helm);
        let cdi_meas = cd5 - cd0;
        let cdi_ellip = cl5 * cl5 / (PI * ar);

        wings.push(json!({
            "AR": ar,
            "grid": [nx, ny, nz],
            "c_dz_cells": 80,
            "CL_a0": round_dp(cl0, 5),
            "CD_a0": round_dp(cd0, 5),
            "CL_a5": round_dp(cl5, 5),
            "CD_a5": round_dp(cd5, 5),
            "CL_helmbold": round_dp(cl5_helm, 5),
            "CL_rel_err": round_dp(rel_err, 4),
            "CL_offset_spread": round_dp(spread, 4),
            "CL_a0_offset_abs_max": round_dp(max_abs_or_nan(&cl_a0), 5),
            "CL_a0_by_offset": cl_a0.iter().map(|&v| round_dp(v, 5)).collect::<Vec<_>>(),
            "CL_a5_by_offset": cl_a5.iter().map(|&v| round_dp(v, 5)).collect::<Vec<_>>(),
            "CD_a0_by_offset": cd_a0.iter().map(|&v| round_dp(v, 5)).collect::<Vec<_>>(),
            "CD_a5_by_offset": cd_a5.iter().map(|&v| round_dp(v, 5)).collect::<Vec<_>>(),
            "dCDi": round_dp(cdi_meas, 5),
            "CDi_elliptic": round_dp(cdi_ellip, 5),
            "gpu_s": round_dp(t_gpu, 2),
        }));
    }

    Ok(json!({
        "c_cells": 80,
        "mode": turb_tag(mode),
        "pressure_stage": PRGH_3D_STRETCHED_STAGE,
        "z_offsets_cells": Z_OFFSETS_3D.iter().map(|&z| round_dp(z, 4)).collect::<Vec<_>>(),
        "wings": wings,
        "stretched": true,
    }))
}

// =============================================================================
// U1-5: 3D AMC Tapered NACA 0009 Hydrofoil vs Zarruk et al. (2014)
// =============================================================================

#[derive(Clone, Copy)]
struct AmcGridSpec {
    tag: &'static str,
    dz_fine: f64,
    dx_le: f64,
    dx_te: f64,
    dx_mid_max: f64,
    dy_fine: f64,
    ny_hi: usize,
    nz_side: usize,
}

const AMC_S90: AmcGridSpec = AmcGridSpec {
    tag: "s90",
    dz_fine: 0.00095,
    dx_le: 0.00085,
    dx_te: 0.00160,
    dx_mid_max: 0.00160,
    dy_fine: 0.0045,
    ny_hi: 24,
    nz_side: 28,
};

const AMC_S128: AmcGridSpec = AmcGridSpec {
    tag: "s128",
    dz_fine: 0.00070,
    dx_le: 0.00068,
    dx_te: 0.00120,
    dx_mid_max: 0.00120,
    dy_fine: 0.0038,
    ny_hi: 26,
    nz_side: 30,
};

fn amc_re_key(rey: f64) -> Result<&'static str, String> {
    match rey.round() as i64 {
        200_000 => Ok("Re0p2e6"),
        400_000 => Ok("Re0p4e6"),
        600_000 => Ok("Re0p6e6"),
        800_000 => Ok("Re0p8e6"),
        1_000_000 => Ok("Re1p0e6"),
        _ => Err(format!(
            "unsupported AMC Reynolds number {rey}; valid: 2e5, 4e5, 6e5, 8e5, 1e6"
        )),
    }
}

fn build_amc_grid(
    spec: AmcGridSpec,
    c_root: f64,
    span: f64,
    y_ext: [f64; 2],
    z_ext: [f64; 2],
) -> Result<(StretchedGrid3D, f64, f64), String> {
    let (cx, wx, _) = make_foil_chord_axis(
        -0.063,
        -0.025,
        spec.dx_le,
        0.026,
        0.063,
        spec.dx_te,
        -(0.5 + 2.3) * c_root,
        (0.5 + 3.5) * c_root,
        Some(spec.dx_mid_max),
        1.11,
        1.15,
        16,
    )?;
    let dx_min = min_or_nan_slice(&wx);
    let mut dx_mid_max = 0.0_f64;
    for (&x, &w) in cx.iter().zip(wx.iter()) {
        if (-0.065..=0.065).contains(&x) && w > dx_mid_max {
            dx_mid_max = w;
        }
    }
    let (cy, wy) = make_wall_bounded_stretched_axis(
        y_ext[0],
        y_ext[1],
        y_ext[0],
        span + 4.0 * spec.dy_fine,
        spec.dy_fine,
        0,
        spec.ny_hi,
        1.15,
        Some(0.0),
    )?;
    let (cz0, wz) = make_wall_bounded_stretched_axis(
        z_ext[0],
        z_ext[1],
        -0.020,
        0.020,
        spec.dz_fine,
        spec.nz_side,
        spec.nz_side,
        1.15,
        Some(0.0),
    )?;
    Ok((
        StretchedGrid3D { cx, wx, cy, wy, cz: cz0, wz },
        dx_min,
        dx_mid_max,
    ))
}

#[allow(clippy::too_many_arguments)]
fn run_amc_grid(
    rt: &Runtime,
    ifoam: &InterfoamSolver,
    amc: &Value,
    mode: InterfoamTurbulence,
    alphas: &[f64],
    spec: AmcGridSpec,
    rey: f64,
    z_offsets: &[f64],
) -> Result<Value, String> {
    let geo = &amc["geometry"];
    let fac = &amc["facility"];
    let c_root = geo["chord_root_m"].as_f64().ok_or("missing AMC chord_root_m")?;
    let c_mean = geo["chord_mean_m"].as_f64().ok_or("missing AMC chord_mean_m")?;
    let span = geo["span_m"].as_f64().ok_or("missing AMC span_m")?;
    let area = geo["planform_area_m2"]
        .as_f64()
        .ok_or("missing AMC planform_area_m2")?;
    let y_arr = fac["test_section_extent_in_model_axes_m"]["y"]
        .as_array()
        .ok_or("missing AMC y extent")?;
    let z_arr = fac["test_section_extent_in_model_axes_m"]["z"]
        .as_array()
        .ok_or("missing AMC z extent")?;
    if y_arr.len() < 2 || z_arr.len() < 2 {
        return Err("AMC test_section_extent_in_model_axes_m y/z must have 2 elements".to_string());
    }
    let y_ext = [
        y_arr[0].as_f64().ok_or("bad AMC y0")?,
        y_arr[1].as_f64().ok_or("bad AMC y1")?,
    ];
    let z_ext = [
        z_arr[0].as_f64().ok_or("bad AMC z0")?,
        z_arr[1].as_f64().ok_or("bad AMC z1")?,
    ];
    let rey_key = amc_re_key(rey)?;
    let u = rey * 1.0e-6 / c_mean;
    let rho = 1000.0_f64;

    let (sgrid, dx_min, dx_mid_max) = build_amc_grid(spec, c_root, span, y_ext, z_ext)?;
    let dims = sgrid.dims();
    let [nx, ny, nz] = dims;
    let n_cells = nx * ny * nz;
    let dt = 0.24 * dx_min.min(spec.dz_fine) / u;
    let n_steps = ((7.0 * c_root) / (u * dt)).round() as usize;
    let n_chunks = 4usize;
    let chunk_steps: Vec<usize> = (0..n_chunks)
        .map(|k| n_steps / n_chunks + usize::from(k < n_steps % n_chunks))
        .collect();
    let dims_raw = pack_if_dims(dims);
    let if_cfg = pack_if_cfg(dt, spec.dz_fine, u, 0.0, 0.78, 0.58);
    let q_s = 0.5 * rho * u * u * area;
    let mut mg = MgScratch::alloc_with_sst(rt, dims, matches!(mode, InterfoamTurbulence::Sst))?;

    let bc_x = stretched_sponge_bc_x(&sgrid.cx, -(0.5 + 1.0) * c_root, (0.5 + 1.5) * c_root, 0.65);
    let base_cells = build_stretched_cells(dims, &sgrid, |ix, iy, iz| -> IfSdfCell {
        let bc = if iy == 0 || iy == ny - 1 || iz == 0 || iz == nz - 1 {
            -1.0
        } else {
            bc_x[ix]
        };
        let fl = if bc > -0.5 { 1.0 } else { 0.0 };
        make_sdf_cell(fl, 1.0e-5 * fl, -1.0e-3, bc, 10.0, 0.0, [u * fl, 0.0, 0.0], 0.0, [1.0; 3])
    });

    let efd_arr = amc["force_coefficients_plot_read"][rey_key]
        .as_array()
        .ok_or_else(|| format!("missing AMC force_coefficients_plot_read.{rey_key}"))?;
    let d_cd_disk = amc["fairing_disk_friction_dCD_per_brador"][rey_key]
        .as_f64()
        .unwrap_or(0.0);

    let mut points = Vec::with_capacity(alphas.len());
    for &alpha in alphas {
        let efd_row = efd_arr
            .iter()
            .find(|r| r["alpha_deg"].as_f64().is_some_and(|a| (a - alpha).abs() < 1.0e-4))
            .ok_or_else(|| format!("AMC EFD table {rey_key} has no entry for alpha={alpha}"))?;
        let cl_efd = efd_row["CL"].as_f64().ok_or("missing AMC EFD CL")?;
        let cm_efd = efd_row["CM"].as_f64().ok_or("missing AMC EFD CM")?;
        let cd_efd = efd_row.get("CD").and_then(Value::as_f64);

        let body = InterfoamBodyKind::Craft {
            brick: None,
            foils: vec![SdfFoil3DSpec::amc_naca0009(alpha)],
        };
        let mut cls = Vec::with_capacity(z_offsets.len());
        let mut cds = Vec::with_capacity(z_offsets.len());
        let mut cdvs = Vec::with_capacity(z_offsets.len());
        let mut cms = Vec::with_capacity(z_offsets.len());
        let mut hists: Vec<Vec<f64>> = Vec::with_capacity(z_offsets.len());
        let mut t_gpu = 0.0_f64;

        for &z_off in z_offsets {
            let z_shift = z_off * spec.dz_fine;
            let baked = ifoam.bake_stretched_sdf_geom(
                &base_cells,
                &sgrid,
                z_shift,
                &body,
                &SdfPoseSpec::default(),
            )?;
            let mut grid = zero_solid_vel(rt, &baked)?;
            drop(baked);
            let mut kw: Option<Buffer<ifg::Complex>> = if matches!(mode, InterfoamTurbulence::Sst) {
                Some(rt.alloc_zeroed(n_cells).map_err(|e| e.to_string())?)
            } else {
                None
            };
            let mut cl_hist = Vec::with_capacity(chunk_steps.len());
            for &steps in &chunk_steps {
                let t0 = Instant::now();
                ifoam.step_stretched_sdf_n(
                    &mut grid,
                    kw.as_mut(),
                    dims_raw,
                    if_cfg,
                    &mut mg,
                    mode,
                    InterfoamPressureSolver::Mg5,
                    InterfoamVofScheme::SinglePhaseFrozen,
                    steps,
                )?;
                t_gpu += t0.elapsed().as_secs_f64();
                let d = ifoam.read_stretched_forces(&grid, dims_raw, if_cfg)?;
                cl_hist.push(d.fz_n / q_s);
            }
            let st_cells = grid.to_vec();
            check_cells_finite(&st_cells, &format!("amc_{}_a{alpha}", spec.tag))?;
            let wrench = ifoam.read_stretched_wrench(
                &grid,
                &sgrid,
                z_shift,
                dims_raw,
                if_cfg,
                [0.0, 0.0, 0.0],
            )?;
            let (fx_v, _) = eval_viscous_only_forces(rt, ifoam, &st_cells, dims_raw, if_cfg)?;
            cls.push(wrench.fz_n / q_s);
            cds.push(wrench.fx_n / q_s);
            cdvs.push(fx_v / q_s);
            cms.push(wrench.my_nm / (q_s * c_mean));
            hists.push(cl_hist);
        }

        let cl = mean(&cls);
        let cd = mean(&cds);
        let cd_v = mean(&cdvs);
        let cm = mean(&cms);
        let mut drift = 0.0_f64;
        for h in &hists {
            if h.len() >= 2 {
                let last = h[h.len() - 1];
                let prev = h[h.len() - 2];
                let d_val = (last - prev).abs() / last.abs().max(1.0e-6);
                drift = if drift.is_nan() || d_val.is_nan() {
                    f64::NAN
                } else {
                    drift.max(d_val)
                };
            }
        }
        let has_cl_ref = cl_efd.abs() > 0.02;
        let has_cm_ref = cm_efd.abs() > 0.01;
        let cl_rel = if has_cl_ref {
            (cl - cl_efd).abs() / cl_efd.abs()
        } else {
            (cl - cl_efd).abs()
        };
        let cm_rel = if has_cm_ref {
            (cm - cm_efd).abs() / cm_efd.abs()
        } else {
            (cm - cm_efd).abs()
        };
        let cd_rel_val = match cd_efd {
            Some(c) if c > 0.0 => json!(round_dp((cd + d_cd_disk - c).abs() / c, 4)),
            _ => Value::Null,
        };
        let cl_spread = if has_cl_ref {
            spread_rel(&cls, cl_efd.abs())
        } else {
            max_or_nan_slice(&cls) - min_or_nan_slice(&cls)
        };
        let cm_spread = if has_cm_ref {
            spread_rel(&cms, cm_efd.abs())
        } else {
            max_or_nan_slice(&cms) - min_or_nan_slice(&cms)
        };

        points.push(json!({
            "alpha_deg": alpha,
            "CL": round_dp(cl, 5),
            "CD": round_dp(cd, 5),
            "CD_p": round_dp(cd - cd_v, 5),
            "CD_v": round_dp(cd_v, 5),
            "CD_plus_disk": round_dp(cd + d_cd_disk, 5),
            "CM": round_dp(cm, 5),
            "CL_efd": cl_efd,
            "CD_efd": cd_efd,
            "CM_efd": cm_efd,
            "CL_rel_err": round_dp(cl_rel, 4),
            "CD_rel_err": cd_rel_val,
            "CM_rel_err": round_dp(cm_rel, 4),
            "CL_offset_spread": round_dp(cl_spread, 4),
            "CM_offset_spread": round_dp(cm_spread, 4),
            "CL_by_offset": cls.iter().map(|&v| round_dp(v, 5)).collect::<Vec<_>>(),
            "CM_by_offset": cms.iter().map(|&v| round_dp(v, 5)).collect::<Vec<_>>(),
            "CD_by_offset": cds.iter().map(|&v| round_dp(v, 5)).collect::<Vec<_>>(),
            "CL_history_by_offset": hists.iter().map(|h| h.iter().map(|&v| round_dp(v, 5)).collect::<Vec<_>>()).collect::<Vec<_>>(),
            "CL_last_chunk_drift": round_dp(drift, 4),
            "gpu_s": round_dp(t_gpu, 2),
        }));
    }

    Ok(json!({
        "c_mean_cells": round_dp(c_mean / spec.dz_fine, 2),
        "grid": [nx, ny, nz],
        "n_steps": n_steps,
        "mode": turb_tag(mode),
        "pressure_stage": PRGH_3D_STRETCHED_STAGE,
        "z_offsets_cells": z_offsets.iter().map(|&z| round_dp(z, 4)).collect::<Vec<_>>(),
        "points": points,
        "tag": spec.tag,
        "Re": rey,
        "stretched": true,
        "c_mean_dx_cells": round_dp(c_mean / dx_min, 2),
        "dx_le_mm": round_dp(dx_min * 1.0e3, 3),
        "dx_mid_max_mm": round_dp(dx_mid_max * 1.0e3, 3),
    }))
}

fn run_amc0009(
    rt: &Runtime,
    ifoam: &InterfoamSolver,
    amc: &Value,
    cfg: &U1Config,
) -> Result<Value, String> {
    let z_offsets: &[f64] = if cfg.amc_aligned { &[0.0] } else { &Z_OFFSETS_3D };
    let mut out = Map::new();
    out.insert(
        "s90".to_string(),
        run_amc_grid(
            rt,
            ifoam,
            amc,
            cfg.mode_3d,
            &cfg.amc_alphas,
            AMC_S90,
            cfg.amc_re,
            z_offsets,
        )?,
    );
    if cfg.fine {
        let fine_alphas: Vec<f64> = if cfg.amc_fine_all {
            cfg.amc_alphas.clone()
        } else {
            vec![4.0]
        };
        out.insert(
            "s128".to_string(),
            run_amc_grid(
                rt,
                ifoam,
                amc,
                cfg.mode_3d,
                &fine_alphas,
                AMC_S128,
                cfg.amc_re,
                z_offsets,
            )?,
        );
    }
    Ok(Value::Object(out))
}

// =============================================================================
// U1-4: 2D Two-Phase VOF Submerged NACA 0012 Depth Sweep
// =============================================================================

fn build_freesurface_grid() -> Result<(StretchedGrid3D, f64, f64), String> {
    let chord = 0.25_f64;
    let dz_fine = chord / 48.0;
    let dx_fine = dz_fine;
    let dy = dz_fine;
    let ny = 4usize;
    let (cx, wx, _) = make_stretched_axis_free(
        208,
        1.25 * chord,
        3.75 * chord,
        dx_fine,
        Some(0.0),
        Some(7.0 * chord),
        Some(30),
        None,
        1.15,
        None,
    )?;
    let (cz, wz, _) = make_stretched_axis_free(
        232,
        -3.25 * chord,
        0.35 * chord,
        dz_fine,
        Some(-7.5 * chord),
        Some(1.5 * chord),
        Some(34),
        None,
        1.12,
        Some(0.0),
    )?;
    let cy: Vec<f64> = (0..ny).map(|j| ((j as f64) + 0.5) * dy).collect();
    let wy = vec![dy; ny];
    Ok((StretchedGrid3D { cx, wx, cy, wy, cz, wz }, dz_fine, dy))
}

fn run_freesurface(
    rt: &Runtime,
    ifoam: &InterfoamSolver,
    mode: InterfoamTurbulence,
) -> Result<Value, String> {
    let chord = 0.25_f64;
    let u = 3.0 * (GRAV * chord).sqrt();
    let rho = 1000.0_f64;
    let x_qc = 2.0 * chord;
    let (sgrid, dx_ref, dy) = build_freesurface_grid()?;
    let dims = sgrid.dims();
    let [nx, ny, nz] = dims;
    let n_cells = nx * ny * nz;
    let dt = 0.30 * dx_ref / u;
    let n_steps = ((6.5 * chord) / (u * dt)).round() as usize;
    let q_s = 0.5 * rho * u * u * chord * ((ny as f64) * dy);
    let dims_raw = pack_if_dims(dims);
    let if_cfg = pack_if_cfg(dt, dx_ref, u, 0.65, 0.78, 0.58);
    let mut mg = MgScratch::alloc_with_sst(rt, dims, matches!(mode, InterfoamTurbulence::Sst))?;

    let mut bc_x = uniform_sponge_bc_x(nx, 16, 24, 0.65);
    bc_x[0] = 1.0;
    bc_x[nx - 1] = 1.0;

    let depths = [2.50_f64, 2.00, 1.50, 1.00, 0.50, 0.375];
    let biplane_deep = (1.0 + 16.0 * depths[0] * depths[0]) / (2.0 + 16.0 * depths[0] * depths[0]);
    let mut cl_deep: Option<f64> = None;
    let mut rows = Vec::with_capacity(depths.len());

    for &h_over_c in &depths {
        let z_qc = -h_over_c * chord;
        let (phi2, ox2, oy2, oz2) = build_naca4_stretched_geom_2d(
            &sgrid.cx, &sgrid.wx, &sgrid.cz, &sgrid.wz, dy, 0.0, 0.0, 0.12, chord, 5.0, x_qc, z_qc,
        )?;

        let build_state = |with_vel: bool| -> Vec<IfSdfSCell> {
            build_stretched_cells(dims, &sgrid, |ix, _iy, iz| -> IfSdfCell {
                let bc = if iz == 0 {
                    -1.0
                } else if iz == nz - 1 {
                    -2.0
                } else {
                    bc_x[ix]
                };
                let fl = if bc > -0.5 { 1.0 } else { 0.0 };
                let alpha = (((-sgrid.cz[iz]) / sgrid.wz[iz].max(1.0e-6)) + 0.5).clamp(0.0, 1.0) * fl;
                let gz = GRAV * sgrid.cz[iz];
                let id2 = ix * nz + iz;
                let phi = phi2[id2];
                let dmin = sgrid.wx[ix].min(sgrid.wz[iz]).min(dy);
                let sig = (0.5 - phi / (2.0 * 0.65 * dmin)).clamp(0.0, 1.0);
                let chi = sig * sig * (3.0 - 2.0 * sig) * fl;
                let u0 = if with_vel && phi > 0.0 && (bc > -0.5 || bc < -1.75) {
                    u
                } else {
                    0.0
                };
                make_sdf_cell(
                    alpha,
                    1.0e-5 * fl,
                    gz,
                    bc,
                    phi,
                    chi,
                    [u0, 0.0, 0.0],
                    0.0,
                    [ox2[id2], oy2[id2], oz2[id2]],
                )
            })
        };

        let rest_buf = rt
            .buffer_from_slice(&build_state(false))
            .map_err(|e| e.to_string())?;
        let d_rest = ifoam.read_stretched_forces(&rest_buf, dims_raw, if_cfg)?;
        drop(rest_buf);

        let mut grid = rt
            .buffer_from_slice(&build_state(true))
            .map_err(|e| e.to_string())?;
        let mut kw: Option<Buffer<ifg::Complex>> = if matches!(mode, InterfoamTurbulence::Sst) {
            Some(rt.alloc_zeroed(n_cells).map_err(|e| e.to_string())?)
        } else {
            None
        };
        let t0 = Instant::now();
        ifoam.step_stretched_sdf_n(
            &mut grid,
            kw.as_mut(),
            dims_raw,
            if_cfg,
            &mut mg,
            mode,
            InterfoamPressureSolver::MgPcg8,
            InterfoamVofScheme::MycPlic,
            n_steps,
        )?;
        let t_gpu = t0.elapsed().as_secs_f64();
        let st_cells = grid.to_vec();
        check_cells_finite(&st_cells, &format!("freesurface_h{h_over_c}"))?;
        let d_end = ifoam.read_stretched_forces(&grid, dims_raw, if_cfg)?;
        let cl = (d_end.fz_n - d_rest.fz_n) / q_s;
        let cd = d_end.fx_n / q_s;
        let dvol_pct = if d_rest.water_vol_m3.is_finite() && d_rest.water_vol_m3 > 1.0e-12 {
            100.0 * (d_end.water_vol_m3 - d_rest.water_vol_m3).abs() / d_rest.water_vol_m3
        } else {
            f64::NAN
        };
        let cl_d = *cl_deep.get_or_insert(cl);
        let ratio = cl / cl_d;
        let biplane = (1.0 + 16.0 * h_over_c * h_over_c) / (2.0 + 16.0 * h_over_c * h_over_c);
        let biplane_rel = biplane / biplane_deep;
        let ratio_rel_err = (ratio - biplane_rel).abs() / biplane_rel;

        rows.push(json!({
            "h_over_c": h_over_c,
            "CL": round_dp(cl, 5),
            "CD": round_dp(cd, 5),
            "CL_ratio": round_dp(ratio, 4),
            "biplane_ratio": round_dp(biplane_rel, 4),
            "ratio_rel_err": round_dp(ratio_rel_err, 4),
            "dVol_pct": round_dp(dvol_pct, 3),
            "gpu_s": round_dp(t_gpu, 2),
        }));
    }

    let h_tank = (-sgrid.cz[1] + 0.5 * sgrid.wz[1]).max(0.1);
    Ok(json!({
        "c_cells": 48,
        "Fn_c": 3.0,
        "mode": turb_tag(mode),
        "depths": rows,
        "stretched": true,
        "Fn_h": round_dp(u / (GRAV * h_tank).sqrt(), 3),
        "vof": "myc_plic",
    }))
}

// =============================================================================
// Regression & Roadmap Gate Evaluation (1:1 port of `evaluate_gates`)
// =============================================================================

fn evaluate_gates(
    results: &Map<String, Value>,
    baselines: &Value,
) -> Result<(Vec<String>, Vec<String>), String> {
    let reg = &baselines["u1_foil_regression_bounds"];
    let gate = &baselines["future_phase_gates"]["U1_urans_foil"];
    let mut reg_fail = Vec::new();
    let mut notes = Vec::new();

    if let Some(n0_res) = results.get("naca0012") {
        let coarse_k = ["s96", "s80", "c48"]
            .into_iter()
            .find(|k| n0_res.get(*k).is_some())
            .unwrap_or("c48");
        let fine_k = if n0_res.get("s128").is_some() {
            Some("s128")
        } else if n0_res.get("c96").is_some() {
            Some("c96")
        } else {
            None
        };
        let a0_cl_max = req_bound(reg, "naca0012_a0_cl_abs_max")?;
        let a4_cl_min = req_bound(reg, "naca0012_c48_a4_cl_min")?;
        let a0_cd_max = match opt_bound(reg, &format!("naca0012_{coarse_k}_a0_cd_max"))? {
            Some(v) => v,
            None => req_bound(reg, "naca0012_c48_a0_cd_max")?,
        };
        let a0_cd_min = opt_bound(reg, &format!("naca0012_{coarse_k}_a0_cd_min"))?.unwrap_or(0.0);
        let a4_cd_max = match opt_bound(reg, &format!("naca0012_{coarse_k}_a4_cd_max"))? {
            Some(v) => v,
            None => req_bound(reg, "naca0012_c48_a4_cd_max")?,
        };
        let a4_cd_min = opt_bound(reg, &format!("naca0012_{coarse_k}_a4_cd_min"))?.unwrap_or(0.0);
        let cl_gate = req_bound(gate, "naca_cl_rel")?;

        let Some(modes_obj) = n0_res[coarse_k]["modes"].as_object() else {
            reg_fail.push(format!("NACA0012 {coarse_k} missing `modes` object"));
            return Ok((reg_fail, notes));
        };
        if modes_obj.is_empty() {
            reg_fail.push(format!("NACA0012 {coarse_k} has empty `modes` object"));
        }
        {
            for (mode, rows_v) in modes_obj {
                let rows = rows_v.as_array().ok_or("naca0012 modes not array")?;
                if rows.is_empty() {
                    reg_fail.push(format!("NACA0012 {coarse_k} {mode} has empty rows"));
                }
                for r in rows {
                    let a = r["alpha_deg"].as_f64().unwrap_or(f64::NAN);
                    let cl = r["CL"].as_f64().unwrap_or(f64::NAN);
                    let cd = r["CD"].as_f64().unwrap_or(f64::NAN);
                    if !cl.is_finite() || !cd.is_finite() {
                        reg_fail.push(format!("NACA0012 {coarse_k} {mode} a={a} non-finite CL/CD"));
                        continue;
                    }
                    if (a - 0.0).abs() < 1.0e-6 {
                        if cl.abs() > a0_cl_max {
                            reg_fail.push(format!(
                                "NACA0012 {coarse_k} {mode} a=0 |CL|={:.4} > {a0_cl_max}",
                                cl.abs()
                            ));
                        }
                        if cd > a0_cd_max {
                            reg_fail.push(format!(
                                "NACA0012 {coarse_k} {mode} a=0 CD={cd:.4} > {a0_cd_max}"
                            ));
                        }
                        if a0_cd_min > 0.0 && cd < a0_cd_min {
                            reg_fail.push(format!(
                                "NACA0012 {coarse_k} {mode} a=0 CD={cd:.4} < {a0_cd_min}"
                            ));
                        }
                    } else if (a - 4.0).abs() < 1.0e-6 {
                        if cl < a4_cl_min {
                            reg_fail.push(format!(
                                "NACA0012 {coarse_k} {mode} a=4 CL={cl:.4} < {a4_cl_min}"
                            ));
                        }
                        if cd > a4_cd_max {
                            reg_fail.push(format!(
                                "NACA0012 {coarse_k} {mode} a=4 CD={cd:.4} > {a4_cd_max}"
                            ));
                        }
                        if a4_cd_min > 0.0 && cd < a4_cd_min {
                            reg_fail.push(format!(
                                "NACA0012 {coarse_k} {mode} a=4 CD={cd:.4} < {a4_cd_min}"
                            ));
                        }
                    }
                }
            }
            if let Some(fk) = fine_k {
                let fine_a0_max = match opt_bound(reg, &format!("naca0012_{fk}_a0_cd_max"))? {
                    Some(v) => v,
                    None => req_bound(reg, "naca0012_c96_a0_cd_max")?,
                };
                let fine_a0_min = opt_bound(reg, &format!("naca0012_{fk}_a0_cd_min"))?.unwrap_or(0.0);
                if let Some(fm) = n0_res[fk]["modes"].as_object() {
                    for (mode, rows_v) in fm {
                        for r in rows_v.as_array().ok_or("naca0012 fine modes not array")? {
                            let a = r["alpha_deg"].as_f64().unwrap_or(f64::NAN);
                            let cd = r["CD"].as_f64().unwrap_or(f64::NAN);
                            if (a - 0.0).abs() < 1.0e-6 {
                                if !cd.is_finite() || cd > fine_a0_max {
                                    reg_fail.push(format!(
                                        "NACA0012 {fk} {mode} a=0 CD={cd:.4} > {fine_a0_max}"
                                    ));
                                }
                                if fine_a0_min > 0.0 && cd < fine_a0_min {
                                    reg_fail.push(format!(
                                        "NACA0012 {fk} {mode} a=0 CD={cd:.4} < {fine_a0_min}"
                                    ));
                                }
                            } else if (a - 4.0).abs() < 1.0e-6 {
                                notes.push(format!(
                                    "U1-1 NACA0012 {fk} a=4: CL_err={:.1}% (roadmap <= {:.0}%), CD={:.4} (EFD {:.4})",
                                    r["CL_rel_err"].as_f64().unwrap_or(f64::NAN) * 100.0,
                                    cl_gate * 100.0,
                                    cd,
                                    r["CD_efd"].as_f64().unwrap_or(f64::NAN)
                                ));
                            }
                        }
                    }
                }
            } else if let Some((_, first_rows)) = modes_obj.iter().next()
                && let Some(r4) = first_rows
                    .as_array()
                    .and_then(|arr| arr.iter().find(|r| r["alpha_deg"].as_f64().is_some_and(|a| (a - 4.0).abs() < 1.0e-6)))
            {
                notes.push(format!(
                    "U1-1 NACA0012 {coarse_k} a=4: CL_err={:.1}% (roadmap <= {:.0}%), CD={:.4} (EFD {:.4}, {:.1}%)",
                    r4["CL_rel_err"].as_f64().unwrap_or(f64::NAN) * 100.0,
                    cl_gate * 100.0,
                    r4["CD"].as_f64().unwrap_or(f64::NAN),
                    r4["CD_efd"].as_f64().unwrap_or(f64::NAN),
                    r4["CD_rel_err"].as_f64().unwrap_or(f64::NAN) * 100.0
                ));
            }
        }
    }

    if let Some(n2_res) = results.get("naca2412") {
        let coarse_k = ["s96", "s80", "c48"]
            .into_iter()
            .find(|k| n2_res.get(*k).is_some())
            .unwrap_or("c48");
        let fine_k = if n2_res.get("s128").is_some() {
            Some("s128")
        } else if n2_res.get("c96").is_some() {
            Some("c96")
        } else {
            None
        };
        let a0_cl_rel_max = req_bound(reg, "naca2412_c48_a0_cl_rel_max")?;
        let a5_cl_rel_max = req_bound(reg, "naca2412_c48_a5_cl_rel_max")?;
        let a0_cd_max = match opt_bound(reg, &format!("naca2412_{coarse_k}_a0_cd_max"))? {
            Some(v) => v,
            None => req_bound(reg, "naca2412_c48_a0_cd_max")?,
        };
        let a0_cd_min = opt_bound(reg, &format!("naca2412_{coarse_k}_a0_cd_min"))?.unwrap_or(0.0);
        let a5_cd_max = match opt_bound(reg, &format!("naca2412_{coarse_k}_a5_cd_max"))? {
            Some(v) => v,
            None => req_bound(reg, "naca2412_c48_a5_cd_max")?,
        };
        let a5_cd_min = opt_bound(reg, &format!("naca2412_{coarse_k}_a5_cd_min"))?.unwrap_or(0.0);
        let cl_gate = req_bound(gate, "naca_cl_rel")?;

        let Some(modes_obj) = n2_res[coarse_k]["modes"].as_object() else {
            reg_fail.push(format!("NACA2412 {coarse_k} missing `modes` object"));
            return Ok((reg_fail, notes));
        };
        if modes_obj.is_empty() {
            reg_fail.push(format!("NACA2412 {coarse_k} has empty `modes` object"));
        }
        {
            for (mode, rows_v) in modes_obj {
                let rows = rows_v.as_array().ok_or("naca2412 modes not array")?;
                if rows.is_empty() {
                    reg_fail.push(format!("NACA2412 {coarse_k} {mode} has empty rows"));
                }
                for r in rows {
                    let a = r["alpha_deg"].as_f64().unwrap_or(f64::NAN);
                    let cl_rel = r["CL_rel_err"].as_f64().unwrap_or(f64::NAN);
                    let cd = r["CD"].as_f64().unwrap_or(f64::NAN);
                    if !cl_rel.is_finite() || !cd.is_finite() {
                        reg_fail.push(format!("NACA2412 {coarse_k} {mode} a={a} non-finite CL/CD"));
                        continue;
                    }
                    if (a - 0.0).abs() < 1.0e-6 {
                        if cl_rel > a0_cl_rel_max {
                            reg_fail.push(format!(
                                "NACA2412 {coarse_k} {mode} a=0 CL_rel={cl_rel:.3} > {a0_cl_rel_max}"
                            ));
                        }
                        if cd > a0_cd_max {
                            reg_fail.push(format!(
                                "NACA2412 {coarse_k} {mode} a=0 CD={cd:.4} > {a0_cd_max}"
                            ));
                        }
                        if a0_cd_min > 0.0 && cd < a0_cd_min {
                            reg_fail.push(format!(
                                "NACA2412 {coarse_k} {mode} a=0 CD={cd:.4} < {a0_cd_min}"
                            ));
                        }
                    } else if (a - 5.0).abs() < 1.0e-6 {
                        if cl_rel > a5_cl_rel_max {
                            reg_fail.push(format!(
                                "NACA2412 {coarse_k} {mode} a=5 CL_rel={cl_rel:.3} > {a5_cl_rel_max}"
                            ));
                        }
                        if cd > a5_cd_max {
                            reg_fail.push(format!(
                                "NACA2412 {coarse_k} {mode} a=5 CD={cd:.4} > {a5_cd_max}"
                            ));
                        }
                        if a5_cd_min > 0.0 && cd < a5_cd_min {
                            reg_fail.push(format!(
                                "NACA2412 {coarse_k} {mode} a=5 CD={cd:.4} < {a5_cd_min}"
                            ));
                        }
                    }
                }
            }
            if let Some(fk) = fine_k {
                if let Some(fm) = n2_res[fk]["modes"].as_object() {
                    for rows_v in fm.values() {
                        for r in rows_v.as_array().ok_or("naca2412 fine modes not array")? {
                            let a = r["alpha_deg"].as_f64().unwrap_or(f64::NAN);
                            let cl_rel = r["CL_rel_err"].as_f64().unwrap_or(f64::NAN);
                            if (a - 0.0).abs() < 1.0e-6 {
                                notes.push(format!(
                                    "U1-2 NACA2412 {fk} a=0: CL_err={:.1}% (roadmap <= {:.0}%, {})",
                                    cl_rel * 100.0,
                                    cl_gate * 100.0,
                                    if cl_rel <= cl_gate { "MET" } else { "GAP" }
                                ));
                            } else if (a - 5.0).abs() < 1.0e-6 {
                                notes.push(format!(
                                    "U1-2 NACA2412 {fk} a=5: CL_err={:.1}% (roadmap <= {:.0}%, {}), L/D={:.1}",
                                    cl_rel * 100.0,
                                    cl_gate * 100.0,
                                    if cl_rel <= cl_gate { "MET" } else { "GAP" },
                                    r["L_over_D"].as_f64().unwrap_or(f64::NAN)
                                ));
                            }
                        }
                    }
                }
            } else if let Some((_, first_rows)) = modes_obj.iter().next()
                && let Some(arr) = first_rows.as_array()
                && let (Some(r0), Some(r5)) = (
                    arr.iter().find(|r| r["alpha_deg"].as_f64().is_some_and(|a| (a - 0.0).abs() < 1.0e-6)),
                    arr.iter().find(|r| r["alpha_deg"].as_f64().is_some_and(|a| (a - 5.0).abs() < 1.0e-6)),
                )
            {
                notes.push(format!(
                    "U1-2 NACA2412 {coarse_k}: a=0 CL_err={:.1}%, a=5 CL_err={:.1}% (roadmap <= {:.0}%; CD={:.4} vs EFD {:.4})",
                    r0["CL_rel_err"].as_f64().unwrap_or(f64::NAN) * 100.0,
                    r5["CL_rel_err"].as_f64().unwrap_or(f64::NAN) * 100.0,
                    cl_gate * 100.0,
                    r0["CD"].as_f64().unwrap_or(f64::NAN),
                    r0["CD_efd"].as_f64().unwrap_or(f64::NAN)
                ));
            }
        }
    }

    if let Some(h_res) = results.get("helmbold") {
        let wings = h_res["wings"].as_array().ok_or("helmbold wings not array")?;
        if wings.is_empty() {
            reg_fail.push("Helmbold has empty `wings` array".to_string());
        }
        let n_off = h_res["z_offsets_cells"].as_array().map(Vec::len).unwrap_or(0);
        let spread_max = req_bound(reg, "helmbold_cl_offset_spread_max")?;
        let a0_max = req_bound(reg, "helmbold_a0_cl_offset_abs_max")?;
        let helm_gate = req_bound(gate, "helmbold_wing_cl_rel")?;
        let mut cl5_ar4: Option<f64> = None;
        let mut cl5_ar6: Option<f64> = None;
        for w in wings {
            let ar = w["AR"].as_f64().unwrap_or(f64::NAN);
            let cl0_aligned = w["CL_a0_by_offset"][0].as_f64().unwrap_or(f64::NAN);
            let cl0 = w["CL_a0"].as_f64().unwrap_or(f64::NAN);
            let cl5 = w["CL_a5"].as_f64().unwrap_or(f64::NAN);
            let cl_rel = w["CL_rel_err"].as_f64().unwrap_or(f64::NAN);
            let spread = w["CL_offset_spread"].as_f64().unwrap_or(f64::NAN);
            let a0_abs_max = w["CL_a0_offset_abs_max"].as_f64().unwrap_or(f64::NAN);
            let dcdi = w["dCDi"].as_f64().unwrap_or(f64::NAN);
            if (ar - 4.0).abs() < 1.0e-6 {
                cl5_ar4 = Some(cl5);
            } else if (ar - 6.0).abs() < 1.0e-6 {
                cl5_ar6 = Some(cl5);
            }
            if !cl0_aligned.is_finite() || cl0_aligned.abs() > 0.002 {
                reg_fail.push(format!(
                    "Helmbold AR={ar} a=0 aligned-grid |CL|={:.5} > 0.002",
                    cl0_aligned.abs()
                ));
            }
            if !cl0.is_finite() || cl0.abs() > 0.002 {
                reg_fail.push(format!(
                    "Helmbold AR={ar} a=0 offset-mean |CL|={:.5} > 0.002",
                    cl0.abs()
                ));
            }
            let max_rel = req_bound(reg, &format!("helmbold_ar{}_cl_rel_max", ar.round() as i64))?;
            if !cl_rel.is_finite() || cl_rel > max_rel {
                reg_fail.push(format!(
                    "Helmbold AR={ar} offset-mean CL_rel={cl_rel:.3} > {max_rel}"
                ));
            }
            if !spread.is_finite() || spread > spread_max {
                reg_fail.push(format!(
                    "Helmbold AR={ar} CL spread over grid offsets={spread:.3} > {spread_max}"
                ));
            }
            if !a0_abs_max.is_finite() || a0_abs_max > a0_max {
                reg_fail.push(format!(
                    "Helmbold AR={ar} a=0 largest |CL| over grid offsets={a0_abs_max:.4} > {a0_max}"
                ));
            }
            if !dcdi.is_finite() || dcdi <= 0.002 {
                reg_fail.push(format!("Helmbold AR={ar} dCDi={dcdi:.5} <= 0.002"));
            }
            notes.push(format!(
                "U1-3 Helmbold AR={ar:.0}: CL_err={:.1}% on the mean of {n_off} grid offsets (roadmap <= {:.0}%, {}); offset spread {:.1}%; a=0 |CL| up to {a0_abs_max:.3}",
                cl_rel * 100.0,
                helm_gate * 100.0,
                if cl_rel <= helm_gate { "MET" } else { "GAP" },
                spread * 100.0
            ));
        }
        if let (Some(c4), Some(c6)) = (cl5_ar4, cl5_ar6)
            && (!c4.is_finite() || !c6.is_finite() || c6 <= c4)
        {
            reg_fail.push("Helmbold AR=6 CL_a5 did not exceed AR=4 CL_a5".to_string());
        }
    }

    if let Some(amc_res) = results.get("amc0009") {
        let coarse_k = if amc_res.get("s90").is_some() { "s90" } else { "n190" };
        let fine_k = if amc_res.get("s128").is_some() {
            Some("s128")
        } else if amc_res.get("n254").is_some() {
            Some("n254")
        } else {
            None
        };
        let rows = amc_res[coarse_k]["points"]
            .as_array()
            .ok_or("amc0009 points not array")?;
        let n_off = amc_res[coarse_k]["z_offsets_cells"]
            .as_array()
            .map(Vec::len)
            .unwrap_or(0);
        let amc_re = amc_res[coarse_k]["Re"].as_f64().unwrap_or(1.0e6);
        let alphas_seen: Vec<f64> = rows
            .iter()
            .map(|r| r["alpha_deg"].as_f64().unwrap_or(f64::NAN))
            .collect();
        let is_std_amc = (amc_re - 1.0e6).abs() < 1.0
            && alphas_seen.len() == 3
            && (alphas_seen[0] - 2.0).abs() < 1.0e-6
            && (alphas_seen[1] - 4.0).abs() < 1.0e-6
            && (alphas_seen[2] - 6.0).abs() < 1.0e-6;
        let cl_gate = req_bound(gate, "amc_naca0009_cl_rel")?;
        let cm_gate = req_bound(gate, "amc_naca0009_cm_rel")?;
        let cd_gate = opt_bound(gate, "amc_naca0009_cd_rel")?.unwrap_or(0.15);

        let rel_rows: Vec<&Value> = rows
            .iter()
            .filter(|r| {
                r["CL_efd"].as_f64().is_some_and(|v| v.abs() > 0.02)
                    && r["CM_efd"].as_f64().is_some_and(|v| v.abs() > 0.01)
            })
            .collect();
        let cl_max = max_or_nan_slice(
            &rel_rows
                .iter()
                .map(|r| r["CL_rel_err"].as_f64().unwrap_or(f64::NAN))
                .collect::<Vec<_>>(),
        );
        let cm_max = max_or_nan_slice(
            &rel_rows
                .iter()
                .map(|r| r["CM_rel_err"].as_f64().unwrap_or(f64::NAN))
                .collect::<Vec<_>>(),
        );
        let cd_rows: Vec<&Value> = rel_rows
            .iter()
            .copied()
            .filter(|r| r["CD_efd"].as_f64().is_some_and(|c| c > 0.0))
            .collect();
        let cd_max = max_or_nan_slice(
            &cd_rows
                .iter()
                .map(|r| r["CD_rel_err"].as_f64().unwrap_or(f64::NAN))
                .collect::<Vec<_>>(),
        );
        let cl_spread = max_or_nan_slice(
            &rel_rows
                .iter()
                .map(|r| r["CL_offset_spread"].as_f64().unwrap_or(f64::NAN))
                .collect::<Vec<_>>(),
        );
        let cm_spread = max_or_nan_slice(
            &rel_rows
                .iter()
                .map(|r| r["CM_offset_spread"].as_f64().unwrap_or(f64::NAN))
                .collect::<Vec<_>>(),
        );

        if is_std_amc && n_off == Z_OFFSETS_3D.len() {
            for (label, got, key) in [
                ("offset-mean CL max_rel", cl_max, "amc0009_cl_rel_max"),
                ("offset-mean CM max_rel", cm_max, "amc0009_cm_rel_max"),
                ("offset-mean CD+disk max_rel", cd_max, "amc0009_cd_rel_max"),
                ("CL max spread over grid offsets", cl_spread, "amc0009_cl_offset_spread_max"),
                ("CM max spread over grid offsets", cm_spread, "amc0009_cm_offset_spread_max"),
            ] {
                let lim = req_bound(reg, key)?;
                if !got.is_finite() || got > lim {
                    reg_fail.push(format!("AMC NACA 0009 {label}={got:.3} > {lim}"));
                }
            }
            for pair in rows.windows(2) {
                let (a, b) = (&pair[0], &pair[1]);
                let cl_a = a["CL"].as_f64().unwrap_or(f64::NAN);
                let cl_b = b["CL"].as_f64().unwrap_or(f64::NAN);
                let cm_a = a["CM"].as_f64().unwrap_or(f64::NAN);
                let cm_b = b["CM"].as_f64().unwrap_or(f64::NAN);
                if !cl_a.is_finite()
                    || !cl_b.is_finite()
                    || !cm_a.is_finite()
                    || !cm_b.is_finite()
                    || cl_b <= cl_a
                    || cm_b <= cm_a
                {
                    reg_fail.push(format!(
                        "AMC NACA 0009 CL/CM not increasing from a={} to a={}",
                        a["alpha_deg"], b["alpha_deg"]
                    ));
                }
            }
        }
        notes.push(format!(
            "U1-5 AMC NACA 0009 (Re={amc_re:.1e}, mean of {n_off} grid offset(s)): CL max_rel={:.1}% (roadmap <= {:.0}%, {}), CM max_rel={:.1}% (roadmap <= {:.0}%, {}), CD+disk max_rel={:.1}% (roadmap <= {:.0}%, {}); offset spread CL {:.1}%, CM {:.1}%",
            cl_max * 100.0,
            cl_gate * 100.0,
            if cl_max <= cl_gate { "MET" } else { "GAP" },
            cm_max * 100.0,
            cm_gate * 100.0,
            if cm_max <= cm_gate { "MET" } else { "GAP" },
            cd_max * 100.0,
            cd_gate * 100.0,
            if cd_max <= cd_gate { "MET" } else { "GAP" },
            cl_spread * 100.0,
            cm_spread * 100.0
        ));
        if let Some(fk) = fine_k
            && let Some(fine_pts) = amc_res[fk]["points"].as_array()
        {
            let c_cmc = amc_res[coarse_k]["c_mean_cells"].as_f64().unwrap_or(f64::NAN);
            let f_cmc = amc_res[fk]["c_mean_cells"].as_f64().unwrap_or(f64::NAN);
            for r in rows {
                let a = r["alpha_deg"].as_f64().unwrap_or(f64::NAN);
                if let Some(rf) = fine_pts
                    .iter()
                    .find(|x| x["alpha_deg"].as_f64().is_some_and(|ax| (ax - a).abs() < 1.0e-6))
                {
                    notes.push(format!(
                        "U1-5 AMC NACA 0009 a={a} grid check (c_mean/dz {c_cmc:.1} -> {f_cmc:.1}): CL {:.4} -> {:.4}, CM {:.4} -> {:.4}, CD+disk {:.4} -> {:.4}",
                        r["CL"].as_f64().unwrap_or(f64::NAN),
                        rf["CL"].as_f64().unwrap_or(f64::NAN),
                        r["CM"].as_f64().unwrap_or(f64::NAN),
                        rf["CM"].as_f64().unwrap_or(f64::NAN),
                        r["CD_plus_disk"].as_f64().unwrap_or(f64::NAN),
                        rf["CD_plus_disk"].as_f64().unwrap_or(f64::NAN)
                    ));
                }
            }
        }
    }

    if let Some(fs_res) = results.get("freesurface") {
        let rows = fs_res["depths"]
            .as_array()
            .ok_or("freesurface depths not array")?;
        if rows.is_empty() {
            reg_fail.push("Free-surface has empty `depths` array".to_string());
        }
        let ppw_gate = req_bound(gate, "parkin_perry_wu_lift_ratio_rel")?;
        let ppw_max_lim = req_bound(reg, "freesurface_ppw_ratio_rel_max")?;
        let all_max_lim = req_bound(reg, "freesurface_ratio_rel_max")?;
        let dvol_lim = req_bound(reg, "freesurface_dvol_pct_max")?;

        let max_ppw_err = max_or_nan_slice(
            &rows
                .iter()
                .filter(|r| r["h_over_c"].as_f64().is_some_and(|h| h >= 0.50))
                .map(|r| r["ratio_rel_err"].as_f64().unwrap_or(f64::NAN))
                .collect::<Vec<_>>(),
        );
        let max_all_err = max_or_nan_slice(
            &rows
                .iter()
                .map(|r| r["ratio_rel_err"].as_f64().unwrap_or(f64::NAN))
                .collect::<Vec<_>>(),
        );
        let max_dvol = max_or_nan_slice(
            &rows
                .iter()
                .map(|r| r["dVol_pct"].as_f64().unwrap_or(f64::NAN))
                .collect::<Vec<_>>(),
        );
        if !max_ppw_err.is_finite() || max_ppw_err > ppw_max_lim {
            reg_fail.push(format!(
                "Free-surface PPW (h/c>=0.5) lift ratio max_rel={max_ppw_err:.3} > {ppw_max_lim}"
            ));
        }
        if !max_all_err.is_finite() || max_all_err > all_max_lim {
            reg_fail.push(format!(
                "Free-surface all-depth lift ratio max_rel={max_all_err:.3} > {all_max_lim}"
            ));
        }
        if !max_dvol.is_finite() || max_dvol > dvol_lim {
            reg_fail.push(format!("Free-surface dVol max={max_dvol:.3}% > {dvol_lim}%"));
        }
        for pair in rows.windows(2) {
            let (a, b) = (&pair[0], &pair[1]);
            let ra = a["CL_ratio"].as_f64().unwrap_or(f64::NAN);
            let rb = b["CL_ratio"].as_f64().unwrap_or(f64::NAN);
            if !ra.is_finite() || !rb.is_finite() || rb >= ra {
                reg_fail.push(format!(
                    "Free-surface lift ratio not monotonic: h/c={} ({rb:.4}) >= h/c={} ({ra:.4})",
                    b["h_over_c"], a["h_over_c"]
                ));
            }
        }
        let diag_last = rows
            .last()
            .and_then(|r| r["ratio_rel_err"].as_f64())
            .unwrap_or(f64::NAN);
        notes.push(format!(
            "U1-4 Free-surface PPW/Wadlin (h/c=2.50..0.50): max_rel={:.1}% (roadmap <= {:.0}%, {}); h/c=0.375 diag={:.1}%",
            max_ppw_err * 100.0,
            ppw_gate * 100.0,
            if max_ppw_err <= ppw_gate { "MET" } else { "GAP" },
            diag_last * 100.0
        ));
    }

    Ok((reg_fail, notes))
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
                .ok_or_else(|| format!("existing partial JSON {} is not a JSON object", p.display()))
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Map::new()),
        Err(e) => Err(format!("read existing partial JSON {}: {e}", p.display())),
    }
}

/// Fast brick-free CPU/Metal smoke test for `bazel test //crates/lam-validate:lam_validate_test`.
pub fn run_smoke(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    let backend = if opts.bench_gpu {
        Backend::Metal
    } else {
        opts.backend
    };
    let rt = Runtime::new(backend).map_err(|e| e.to_string())?;
    let backend_name = rt.backend().to_string();
    let ifoam = InterfoamSolver::new(&rt)?;
    let mut checks = Vec::new();

    // 1. Verify exact production stretched grid dimensions for all 5 sub-suites.
    let (g2d, _, _, _, _) = build_2d_naca_grid(0.50, 96, 144, 80, 64)?;
    let (gh4, _, _, _) = build_helmbold_grid(4.0)?;
    let (gh6, _, _, _) = build_helmbold_grid(6.0)?;
    let (gamc, _, _) = build_amc_grid(AMC_S90, 0.12, 0.30, [0.0, 0.60], [-0.30, 0.30])?;
    let (gfs, _, _) = build_freesurface_grid()?;
    let dims_ok = g2d.dims() == [144, 4, 88]
        && gh4.dims() == [128, 88, 88]
        && gh6.dims() == [128, 120, 88]
        && gamc.dims() == [160, 97, 102]
        && gfs.dims() == [208, 4, 232];
    checks.push(CheckLine::check(
        dims_ok,
        format!(
            "Smoke U1 stretched grid dims: 2D={:?}, Helmbold={:?}/{:?}, AMC={:?}, FS={:?}",
            g2d.dims(),
            gh4.dims(),
            gh6.dims(),
            gamc.dims(),
            gfs.dims()
        ),
    ));

    // 2. Coarse 3D AMC NACA 0009 stretched SST step + native 6-component wrench & viscous split.
    let (cx, wx, _) = make_foil_chord_axis(
        -0.063,
        -0.025,
        0.012,
        0.026,
        0.063,
        0.012,
        -0.20,
        0.30,
        Some(0.015),
        1.14,
        1.25,
        8,
    )?;
    let (cy, wy) = make_wall_bounded_stretched_axis(0.0, 0.60, 0.0, 0.34, 0.04, 0, 4, 1.25, Some(0.0))?;
    let (cz, wz) = make_wall_bounded_stretched_axis(-0.30, 0.30, -0.03, 0.03, 0.015, 5, 5, 1.25, Some(0.0))?;
    let sgrid = StretchedGrid3D { cx, wx, cy, wy, cz, wz };
    let dims = sgrid.dims();
    let [nx, ny, nz] = dims;
    let n_cells = nx * ny * nz;
    let u = 4.0_f64;
    let bc_x = stretched_sponge_bc_x(&sgrid.cx, -0.15, 0.20, 0.65);
    let base = build_stretched_cells(dims, &sgrid, |ix, iy, iz| {
        let bc = if iy == 0 || iy == ny - 1 || iz == 0 || iz == nz - 1 {
            -1.0
        } else {
            bc_x[ix]
        };
        let fl = if bc > -0.5 { 1.0 } else { 0.0 };
        make_sdf_cell(fl, 1.0e-5 * fl, -1.0e-3, bc, 10.0, 0.0, [u * fl, 0.0, 0.0], 0.0, [1.0; 3])
    });
    let body = InterfoamBodyKind::Craft {
        brick: None,
        foils: vec![SdfFoil3DSpec::amc_naca0009(4.0)],
    };
    let baked = ifoam.bake_stretched_sdf_geom(&base, &sgrid, 0.0, &body, &SdfPoseSpec::default())?;
    let mut grid = zero_solid_vel(&rt, &baked)?;
    drop(baked);
    let mut kw: Buffer<ifg::Complex> = rt.alloc_zeroed(n_cells).map_err(|e| e.to_string())?;
    let mut mg = MgScratch::alloc_with_sst(&rt, dims, true)?;
    let dims_raw = pack_if_dims(dims);
    let cfg = pack_if_cfg(0.0005, 0.015, u, 0.0, 0.78, 0.58);
    ifoam.step_stretched_sdf_n(
        &mut grid,
        Some(&mut kw),
        dims_raw,
        cfg,
        &mut mg,
        InterfoamTurbulence::Sst,
        InterfoamPressureSolver::Mg5,
        InterfoamVofScheme::SinglePhaseFrozen,
        2,
    )?;
    let st_cells = grid.to_vec();
    check_cells_finite(&st_cells, "u1_foil_smoke_amc")?;
    let w = ifoam.read_stretched_wrench(&grid, &sgrid, 0.0, dims_raw, cfg, [0.0, 0.0, 0.0])?;
    let (fx_v, _) = eval_viscous_only_forces(&rt, &ifoam, &st_cells, dims_raw, cfg)?;
    checks.push(CheckLine::check(
        w.fx_n.is_finite() && w.fz_n.is_finite() && w.my_nm.is_finite() && fx_v.is_finite(),
        format!(
            "Smoke 3D AMC NACA 0009 SST + wrench ({nx}x{ny}x{nz}): Fx={:.3} N (visc={fx_v:.3}), Fz={:.3} N, My={:.4} N*m",
            w.fx_n, w.fz_n, w.my_nm
        ),
    ));

    // 3. Validate gate evaluator against repository baselines.json & literature files.
    let baselines = load_json(&opts.repo_root, "validation/baselines.json")?;
    let _lit = load_json(&opts.repo_root, "validation/literature/literature_validation.json")?;
    let _lad = load_json(&opts.repo_root, "validation/literature/naca0012_ladson_tmr.json")?;
    let _amc = load_json(&opts.repo_root, "validation/literature/zarruk_2014_amc_naca0009.json")?;
    let (fails, _) = evaluate_gates(&Map::new(), &baselines)?;
    checks.push(CheckLine::check(
        fails.is_empty(),
        "Smoke U1 literature & baselines JSON schema check".to_string(),
    ));

    Ok((
        backend_name,
        checks,
        json!({
            "suite": "u1_foil_smoke",
            "amc_smoke_grid": [nx, ny, nz],
        }),
    ))
}

/// Full `U1_urans_foil` viscous hydrofoil validation suite (`u1_foil`).
pub fn run(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    let cfg = parse_config_from_env()?;
    let backend = if opts.bench_gpu {
        Backend::Metal
    } else {
        opts.backend
    };
    let rt = Runtime::new(backend).map_err(|e| e.to_string())?;
    let backend_name = rt.backend().to_string();
    let ifoam = InterfoamSolver::new(&rt)?;

    let lit = load_json(&opts.repo_root, "validation/literature/literature_validation.json")?;
    let ladson = load_json(&opts.repo_root, "validation/literature/naca0012_ladson_tmr.json")?;
    let amc = load_json(&opts.repo_root, "validation/literature/zarruk_2014_amc_naca0009.json")?;
    let baselines = load_json(&opts.repo_root, "validation/baselines.json")?;

    let mut root = if !cfg.is_full() {
        load_partial_root(opts.json_out.as_deref())?
    } else {
        Map::new()
    };

    root.insert(
        "modes".to_string(),
        json!(cfg.modes_2d.iter().map(|&m| turb_tag(m)).collect::<Vec<_>>()),
    );
    root.insert("mode_3d".to_string(), json!(turb_tag(cfg.mode_3d)));
    root.insert("uniform".to_string(), json!(false));
    root.insert("fine".to_string(), json!(cfg.fine));

    if cfg.run_naca0012 {
        let v = run_naca0012(&rt, &ifoam, &lit, &ladson, &cfg.modes_2d, cfg.fine)?;
        root.insert("naca0012".to_string(), v);
    }
    if cfg.run_naca2412 {
        let v = run_naca2412(&rt, &ifoam, &lit, &cfg.modes_2d, cfg.fine)?;
        root.insert("naca2412".to_string(), v);
    }
    if cfg.run_helmbold {
        let v = run_helmbold_3d(&rt, &ifoam, cfg.mode_3d)?;
        root.insert("helmbold".to_string(), v);
    }
    if cfg.run_amc0009 {
        let v = run_amc0009(&rt, &ifoam, &amc, &cfg)?;
        root.insert("amc0009".to_string(), v);
    }
    if cfg.run_freesurface {
        let v = run_freesurface(&rt, &ifoam, cfg.mode_3d)?;
        root.insert("freesurface".to_string(), v);
    }

    let present_suites: Vec<&'static str> = ["amc0009", "freesurface", "helmbold", "naca0012", "naca2412"]
        .into_iter()
        .filter(|k| root.contains_key(*k))
        .collect();
    root.insert("suites".to_string(), json!(present_suites));

    let (reg_fail, notes) = evaluate_gates(&root, &baselines)?;
    root.insert("roadmap_notes".to_string(), json!(notes));
    root.insert("regression_failures".to_string(), json!(reg_fail));

    let mut checks = Vec::new();
    for n in &notes {
        checks.push(CheckLine::pass(n.clone()));
    }
    if reg_fail.is_empty() {
        checks.push(CheckLine::pass("U1_urans_foil regression gate: PASS"));
    } else {
        for fmsg in &reg_fail {
            checks.push(CheckLine::fail(format!("U1 regression failure: {fmsg}")));
        }
    }

    Ok((backend_name, checks, Value::Object(root)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_parsers_and_partial_json_helpers() {
        assert_eq!(parse_only_str("").unwrap(), (true, true, true, true, true));
        assert_eq!(parse_only_str("all").unwrap(), (true, true, true, true, true));
        assert_eq!(
            parse_only_str("naca0012,freesurface").unwrap(),
            (true, false, false, false, true)
        );
        assert!(parse_only_str("naca0012,").is_err());
        assert!(parse_only_str("unknown").is_err());

        let (m_both, m3_both) = parse_mode_str("both").unwrap();
        assert_eq!(m_both.len(), 2);
        assert!(matches!(m3_both, InterfoamTurbulence::Sst));
        let (m_all, _) = parse_mode_str("all").unwrap();
        assert_eq!(m_all.len(), 2);
        let (m_les, m3_les) = parse_mode_str("les").unwrap();
        assert_eq!(m_les.len(), 1);
        assert!(matches!(m3_les, InterfoamTurbulence::Les));
        assert!(parse_mode_str("sa").is_err());

        assert_eq!(parse_alphas_str("2, 4, 6").unwrap(), vec![2.0, 4.0, 6.0]);
        assert!(parse_alphas_str("").is_err());
        assert!(parse_alphas_str("2,nan").is_err());
        assert_eq!(amc_re_key(1.0e6).unwrap(), "Re1p0e6");
        assert_eq!(amc_re_key(6.0e5).unwrap(), "Re0p6e6");
        assert!(amc_re_key(3.0e5).is_err());

        let tmp = std::env::temp_dir().join(format!("lam_u1_foil_unit_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        assert!(load_partial_root(Some(&tmp.join("missing.json"))).unwrap().is_empty());
        let ok_p = tmp.join("ok.json");
        std::fs::write(&ok_p, r#"{"naca0012":{"abbott_cd0_smooth_mid":0.007}}"#).unwrap();
        assert_eq!(
            load_partial_root(Some(&ok_p)).unwrap()["naca0012"]["abbott_cd0_smooth_mid"]
                .as_f64()
                .unwrap(),
            0.007
        );
        let bad_p = tmp.join("bad.json");
        std::fs::write(&bad_p, "{corrupt").unwrap();
        assert!(load_partial_root(Some(&bad_p)).is_err());
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn exact_stretched_grid_dimensions_match_python() {
        assert_eq!(build_2d_naca_grid(0.50, 96, 144, 80, 64).unwrap().0.dims(), [144, 4, 88]);
        assert_eq!(build_helmbold_grid(4.0).unwrap().0.dims(), [128, 88, 88]);
        assert_eq!(build_helmbold_grid(6.0).unwrap().0.dims(), [128, 120, 88]);
        assert_eq!(
            build_amc_grid(AMC_S90, 0.12, 0.30, [0.0, 0.60], [-0.30, 0.30]).unwrap().0.dims(),
            [160, 97, 102]
        );
        assert_eq!(build_freesurface_grid().unwrap().0.dims(), [208, 4, 232]);
    }

    #[test]
    fn gate_evaluator_catches_nan_and_regression_violations() {
        let root = crate::resolve_repo_root(None).expect("repo root");
        let baselines = load_json(&root, "validation/baselines.json").unwrap();
        let mut fake = Map::new();
        fake.insert(
            "freesurface".to_string(),
            json!({
                "depths": [
                    {"h_over_c": 2.5, "CL_ratio": 1.0, "ratio_rel_err": 0.0, "dVol_pct": 0.2},
                    {"h_over_c": 1.0, "CL_ratio": 1.05, "ratio_rel_err": 0.20, "dVol_pct": 0.8}
                ]
            }),
        );
        let (fails, notes) = evaluate_gates(&fake, &baselines).unwrap();
        assert_eq!(notes.len(), 1);
        assert!(fails.len() >= 3, "expected ppw, all-depth, dVol, and monotonicity failures: {fails:?}");
        assert!(spread_rel(&[1.0, f64::NAN], 1.0).is_nan());
        assert!(max_abs_or_nan(&[0.1, f64::NAN]).is_nan());
        assert!(max_or_nan_slice(&[]).is_nan());
        assert!(min_or_nan_slice(&[]).is_nan());
        assert!(stretched_sponge_bc_x(&[], -1.0, 1.0, 0.65).is_empty());

        // Empty depths/wings/modes must FAIL instead of silently passing.
        let mut empty_fs = Map::new();
        empty_fs.insert("freesurface".to_string(), json!({"depths": []}));
        let (fs_fails, _) = evaluate_gates(&empty_fs, &baselines).unwrap();
        assert!(!fs_fails.is_empty(), "empty freesurface depths must fail");

        let mut empty_helm = Map::new();
        empty_helm.insert("helmbold".to_string(), json!({"wings": [], "z_offsets_cells": [0.0]}));
        let (h_fails, _) = evaluate_gates(&empty_helm, &baselines).unwrap();
        assert!(!h_fails.is_empty(), "empty helmbold wings must fail");

        // AMC non-finite CD_rel_err (serialized as null) must FAIL when CD_efd > 0.
        let mut nan_amc = Map::new();
        nan_amc.insert(
            "amc0009".to_string(),
            json!({
                "s90": {
                    "Re": 1.0e6,
                    "z_offsets_cells": [0.0, -0.3333, 0.3333],
                    "points": [
                        {"alpha_deg": 2.0, "CL": 0.15, "CM": 0.045, "CL_efd": 0.154, "CM_efd": 0.046, "CD_efd": 0.0104, "CL_rel_err": 0.02, "CM_rel_err": 0.02, "CD_rel_err": null, "CL_offset_spread": 0.01, "CM_offset_spread": 0.005},
                        {"alpha_deg": 4.0, "CL": 0.30, "CM": 0.089, "CL_efd": 0.326, "CM_efd": 0.089, "CD_efd": 0.0143, "CL_rel_err": 0.08, "CM_rel_err": 0.001, "CD_rel_err": 0.05, "CL_offset_spread": 0.01, "CM_offset_spread": 0.005},
                        {"alpha_deg": 6.0, "CL": 0.43, "CM": 0.132, "CL_efd": 0.502, "CM_efd": 0.131, "CD_efd": 0.0222, "CL_rel_err": 0.14, "CM_rel_err": 0.012, "CD_rel_err": 0.04, "CL_offset_spread": 0.005, "CM_offset_spread": 0.003}
                    ]
                }
            }),
        );
        let (amc_fails, _) = evaluate_gates(&nan_amc, &baselines).unwrap();
        assert!(
            amc_fails.iter().any(|m| m.contains("CD+disk max_rel")),
            "null CD_rel_err with CD_efd > 0 must trip CD+disk gate: {amc_fails:?}"
        );

        // Full saved scorecard snapshot passes evaluate_gates cleanly with all 6 roadmap notes.
        let raw_path = root.join("validation/results/scorecard/raw/u1_foil.json");
        if raw_path.is_file() {
            let raw_val = load_json(&root, "validation/results/scorecard/raw/u1_foil.json").unwrap();
            let raw_map = raw_val.as_object().unwrap();
            let (raw_fails, raw_notes) = evaluate_gates(raw_map, &baselines).unwrap();
            assert!(raw_fails.is_empty(), "saved raw/u1_foil.json failed gates: {raw_fails:?}");
            assert_eq!(raw_notes.len(), 6);
        }
    }
}
