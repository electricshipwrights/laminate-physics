//! Native Rust Hummingbird (NACRA F18 Catamaran) OpenFOAM v2512 Cross-Code Validation Suite
//! (`hummingbird`, replacing `scripts/validate_hummingbird.py`).
//!
//! Validates compiled Laminate v2 solvers against the open Hummingbird OpenFOAM v2512
//! benchmark dataset (`validation/literature/hummingbird_openfoam.json`):
//!   - `hydro`      (HB-1):  `lam_hydro` (`hydro_mesh_eval`) demihull displacement, LCB, VCB, BM_L.
//!   - `hullwave`   (HB-3b): `lam_hullwave` (`HullwaveForwardSolver` M6 WLS + dry transom) 3D
//!                           nonlinear catamaran tunnel steady drag (`w6_m2`) & 2-DOF free heave/pitch
//!                           equilibrium (`w6_free`, `w6_lcg2589`, `w6_fwd_T400`) with pod thrust /
//!                           rudder drag pitch moment (`ext_my_nm`).
//!   - `interfoam`  (HB-5):  `lam_interfoam` two-phase stretched VOF + Spalding rest buoyancy &
//!                           `U = 6.0 m/s` fixed-attitude drag (`SST` & `LES`) vs OpenFOAM `w6_m2`.
//!   - `seakeeping` (HB-7):  `lam_seakeeping` stretched 2-DOF calm trim (`w6_free`, `w6_fwd_T400`)
//!                           & regular head-wave seakeeping (`H = 0.36 m, T = 2.4 s, U = 6 m/s`)
//!                           for bare hull and Theodorsen/Wheeler foil-stabilized catamaran.
//!   - `parametric` (HB-8):  `lam_seakeeping` parametric sweep: 6 calm foil LCG trim cases +
//!                           all 8 OpenFOAM head-wave runs (foil scale, `k_yy`, foil lever, `U = 10 m/s`).
//!   - `foil_polar` (HB-9):  Isolated T-foil + vertical strut 3D viscous polar across all 5
//!                           `simpleFoam` rotations (`-5..+5 deg`, `U = 6.0 m/s`, `Re_c = 1.15e6`):
//!                           HB-9a single-phase `lam_interfoam` (`LES` & `SST`) and HB-9b `lam_les`
//!                           D3Q19 HRR-Vreman LBM diagnostic (`dx = 6 mm`).
//!
//! Optional environment knobs (matching legacy CLI flags):
//! - `LAM_HUMMINGBIRD_ONLY`: comma-separated subset of `hydro,hullwave,interfoam,seakeeping,parametric,foil_polar`
//!   (or `all`, default = all 6 suites); preserves existing suites in `--json-out` on partial runs.
//! - `LAM_HUMMINGBIRD_FOIL_RES`: `8mm` (default), `5mm`, or `3.5mm` for HB-9a.
//! - `LAM_HUMMINGBIRD_FOIL_Z_SHIFT`: vertical grid origin shift in cells for HB-9a (default `0.0`).

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::path::Path;
use std::time::Instant;

use lam_artifacts::SdfBrickArtifact;
use lam_cfd::foil_sdf::{H105SectionSpec, SdfFoil3DSpec, SdfPoseSpec, far_away_hull_brick};
use lam_cfd::interfoam::{
    GRAV as IF_GRAV, IfSdfSCell, InterfoamBodyKind, InterfoamPressureSolver, InterfoamSolver,
    InterfoamTurbulence, InterfoamVofScheme, MgScratch, StretchedGrid3D, build_stretched_cells,
    make_sdf_cell, pack_dims as pack_if_dims, pack_if_cfg, zero_solid_vel,
};
use lam_cfd::interfoam_gen as ifg;
use lam_cfd::les::{
    D3Q19Populations, LesBodyKind, LesSdfWakeConfig, LesSgsModel, LesSolver, LesStateCell,
    make_les_state_cell, pack_dims as pack_les_dims, pack_les_ctx,
};
use lam_hullwave::{
    ForwardSteadyConfig, HullPoseSpec, HullwaveCoupledSolver, HullwaveForwardSolver,
    SteadyWaveConfig, TransomMode, bake_offset_hull_brick, build_catamaran_grid,
    ittc78_form_factor_1pk, offset_table_to_mesh,
};
use lam_hydro::{HydrostaticsSolver, RigidPose};
use lam_rt::{Backend, Buffer, Runtime};
use lam_seakeeping::{
    SkSCell, SkSea, SkStretchedFsiRunner, euler_zyx_to_quat, make_sk_scell, pack_sk_cfg_full,
    seakeeping_gen as sk, shift_brick_origin,
};
use serde_json::{Map, Value, json};

use crate::{CheckLine, ValidateOptions, load_json, max_or_nan, round_dp};

const HW_GRAV: f64 = 9.81;
const HW_RHO: f64 = 1000.0;

// ============================================================================
// Configuration, Env Parsing & Shared Math Helpers
// ============================================================================

#[derive(Clone, Debug)]
struct HbConfig {
    run_hydro: bool,
    run_hullwave: bool,
    run_interfoam: bool,
    run_seakeeping: bool,
    run_parametric: bool,
    run_foil_polar: bool,
    foil_res: String,
    foil_z_shift: f64,
}

impl HbConfig {
    fn is_full(&self) -> bool {
        self.run_hydro
            && self.run_hullwave
            && self.run_interfoam
            && self.run_seakeeping
            && self.run_parametric
            && self.run_foil_polar
    }
}

fn parse_only_str(raw: &str) -> Result<(bool, bool, bool, bool, bool, bool), String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("all") {
        return Ok((true, true, true, true, true, true));
    }
    let (mut hy, mut hw, mut ifo, mut sk_b, mut pa, mut fp) = (false, false, false, false, false, false);
    for tok in trimmed.split(',').map(|s| s.trim().to_ascii_lowercase()) {
        if tok.is_empty() {
            return Err(format!(
                "empty token in LAM_HUMMINGBIRD_ONLY=`{raw}` (expected hydro,hullwave,interfoam,seakeeping,parametric,foil_polar or all)"
            ));
        }
        match tok.as_str() {
            "hydro" => hy = true,
            "hullwave" => hw = true,
            "interfoam" => ifo = true,
            "seakeeping" => sk_b = true,
            "parametric" => pa = true,
            "foil_polar" => fp = true,
            other => {
                return Err(format!(
                    "unknown LAM_HUMMINGBIRD_ONLY token `{other}` (expected hydro, hullwave, interfoam, seakeeping, parametric, foil_polar, or all)"
                ));
            }
        }
    }
    Ok((hy, hw, ifo, sk_b, pa, fp))
}

fn parse_foil_res(raw: &str) -> Result<String, String> {
    let s = raw.trim().to_ascii_lowercase();
    match s.as_str() {
        "" | "8mm" => Ok("8mm".to_string()),
        "5mm" => Ok("5mm".to_string()),
        "3.5mm" => Ok("3.5mm".to_string()),
        other => Err(format!(
            "unknown LAM_HUMMINGBIRD_FOIL_RES `{other}` (expected 8mm, 5mm, or 3.5mm)"
        )),
    }
}

fn parse_z_shift_str(raw: &str) -> Result<f64, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(0.0);
    }
    let v: f64 = trimmed
        .parse()
        .map_err(|_| format!("invalid LAM_HUMMINGBIRD_FOIL_Z_SHIFT=`{raw}`"))?;
    if !v.is_finite() {
        return Err(format!("non-finite LAM_HUMMINGBIRD_FOIL_Z_SHIFT=`{raw}`"));
    }
    Ok(v)
}

fn min_or_nan(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a < b {
        a
    } else {
        b
    }
}

fn py_bool(v: bool) -> &'static str {
    if v { "True" } else { "False" }
}

fn parse_env_string(key: &str) -> Result<Option<String>, String> {
    match std::env::var(key) {
        Ok(v) => Ok(Some(v)),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(std::env::VarError::NotUnicode(_)) => {
            Err(format!("environment variable {key} is not valid UTF-8"))
        }
    }
}

fn parse_config_from_env() -> Result<HbConfig, String> {
    let (run_hydro, run_hullwave, run_interfoam, run_seakeeping, run_parametric, run_foil_polar) =
        match parse_env_string("LAM_HUMMINGBIRD_ONLY")? {
            Some(raw) => parse_only_str(&raw)?,
            None => (true, true, true, true, true, true),
        };
    let foil_res = match parse_env_string("LAM_HUMMINGBIRD_FOIL_RES")? {
        Some(raw) => parse_foil_res(&raw)?,
        None => "8mm".to_string(),
    };
    let foil_z_shift = match parse_env_string("LAM_HUMMINGBIRD_FOIL_Z_SHIFT")? {
        Some(raw) => parse_z_shift_str(&raw)?,
        None => 0.0,
    };
    Ok(HbConfig {
        run_hydro,
        run_hullwave,
        run_interfoam,
        run_seakeeping,
        run_parametric,
        run_foil_polar,
        foil_res,
        foil_z_shift,
    })
}

fn load_partial_suites(json_out: Option<&Path>) -> Result<Map<String, Value>, String> {
    let Some(p) = json_out else {
        return Ok(Map::new());
    };
    match std::fs::read_to_string(p) {
        Ok(s) => {
            let v: Value = serde_json::from_str(&s)
                .map_err(|e| format!("parse existing partial JSON {}: {e}", p.display()))?;
            v.get("suites")
                .and_then(Value::as_object)
                .cloned()
                .ok_or_else(|| {
                    format!("existing partial JSON {} missing object `suites`", p.display())
                })
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Map::new()),
        Err(e) => Err(format!("read existing partial JSON {}: {e}", p.display())),
    }
}

fn ittc57_cf(re_l: f64) -> f64 {
    let lg = re_l.max(1.0e3).log10() - 2.0;
    0.075 / (lg * lg)
}

fn rel_err(pred: f64, reference: f64) -> f64 {
    (pred - reference).abs() / reference.abs().max(1.0e-12)
}

fn req_f64(v: &Value, key: &str) -> Result<f64, String> {
    v.get(key)
        .and_then(Value::as_f64)
        .filter(|x| x.is_finite())
        .ok_or_else(|| format!("missing or non-finite numeric field `{key}`"))
}

fn req_str<'a>(v: &'a Value, key: &str) -> Result<&'a str, String> {
    v.get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("missing string field `{key}`"))
}

fn json_f64_vec(v: &Value, label: &str) -> Result<Vec<f64>, String> {
    let arr = v.as_array().ok_or_else(|| format!("expected array for {label}"))?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        let val = item
            .as_f64()
            .filter(|x| x.is_finite())
            .ok_or_else(|| format!("expected finite number at {label}[{i}]"))?;
        out.push(val);
    }
    Ok(out)
}

fn json_f64_mat_flat(v: &Value, nx: usize, nz: usize, label: &str) -> Result<Vec<f64>, String> {
    let rows = v.as_array().ok_or_else(|| format!("expected 2D array for {label}"))?;
    if rows.len() != nx {
        return Err(format!("{label}: expected {nx} rows, got {}", rows.len()));
    }
    let mut out = Vec::with_capacity(nx * nz);
    for (i, row_v) in rows.iter().enumerate() {
        let cols = row_v
            .as_array()
            .ok_or_else(|| format!("expected row array at {label}[{i}]"))?;
        if cols.len() != nz {
            return Err(format!("{label}[{i}]: expected {nz} cols, got {}", cols.len()));
        }
        for (k, item) in cols.iter().enumerate() {
            let val = item
                .as_f64()
                .filter(|x| x.is_finite())
                .ok_or_else(|| format!("expected finite number at {label}[{i}][{k}]"))?;
            out.push(val);
        }
    }
    Ok(out)
}

fn trapezoid(y: &[f64], x: &[f64]) -> f64 {
    let mut s = 0.0_f64;
    for i in 0..x.len().saturating_sub(1) {
        s += 0.5 * (y[i] + y[i + 1]) * (x[i + 1] - x[i]);
    }
    s
}

fn compute_waterplane_props(xs_hw: &[f64], zs: &[f64], hb_hw: &[f64]) -> (f64, f64, f64) {
    let nz = zs.len();
    let iz = zs
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
        .map(|(k, _)| k)
        .unwrap_or(0);
    let y_wl: Vec<f64> = (0..xs_hw.len()).map(|i| hb_hw[i * nz + iz]).collect();
    let a_wp = 2.0 * trapezoid(&y_wl, xs_hw);
    let xy: Vec<f64> = xs_hw.iter().zip(y_wl.iter()).map(|(&x, &y)| x * y).collect();
    let x_cf = 2.0 * trapezoid(&xy, xs_hw) / a_wp.max(1.0e-12);
    let x2y: Vec<f64> = xs_hw
        .iter()
        .zip(y_wl.iter())
        .map(|(&x, &y)| (x - x_cf).powi(2) * y)
        .collect();
    let i_l = 2.0 * trapezoid(&x2y, xs_hw);
    (a_wp, x_cf, i_l)
}

fn mean_finite(vals: &[f64]) -> f64 {
    if vals.is_empty() || vals.iter().any(|v| !v.is_finite()) {
        return f64::NAN;
    }
    vals.iter().sum::<f64>() / (vals.len() as f64)
}

fn rms_finite(vals: &[f64]) -> f64 {
    if vals.is_empty() || vals.iter().any(|v| !v.is_finite()) {
        return f64::NAN;
    }
    (vals.iter().map(|v| v * v).sum::<f64>() / (vals.len() as f64)).sqrt()
}

fn load_hb_brick(repo_root: &Path) -> Result<SdfBrickArtifact, String> {
    let path = repo_root.join("validation/bricks/hummingbird.json");
    if !path.is_file() {
        return Err(format!(
            "missing Hummingbird SDF brick {} (run with --repo-root pointing to checkout with validation/bricks/hummingbird.json)",
            path.display()
        ));
    }
    SdfBrickArtifact::read_laminate(&path)
}

fn check_if_cells_finite(cells: &[IfSdfSCell], label: &str) -> Result<(), String> {
    for (idx, sc) in cells.iter().enumerate() {
        let vals = [
            sc._1._1._1._1.re,
            sc._1._1._1._1.im,
            sc._1._1._1._2.re,
            sc._1._1._2.re,
            sc._1._2._1.x,
            sc._1._2._1.y,
            sc._1._2._1.z,
            sc._1._2._2._1.x,
        ];
        if !vals.iter().all(|v| v.is_finite()) {
            return Err(format!("{label}: non-finite InterFoam state at cell {idx}"));
        }
    }
    Ok(())
}

/// Checks SDF body clearance to all 6 InterFoam tank walls (port of `lam_sim.check_wall_clearance`).
///
/// Wall cells satisfy `-1.125 < bc <= -0.5` with inward neighbor `bc > -0.5`.
/// The gap in cells is `phi / dx - 0.5`. Walls listed in `allow` are ignored.
fn check_if_wall_clearance(
    cells: &[IfSdfSCell],
    dims: [usize; 3],
    dx: f64,
    allow: &[&str],
    min_cells: f64,
    label: &str,
    raise_on_contact: bool,
) -> Result<BTreeMap<&'static str, f64>, String> {
    let [nx, ny, nz] = dims;
    if nx < 2 || ny < 2 || nz < 2 || cells.len() != nx * ny * nz || !dx.is_finite() || dx <= 0.0 {
        return Err(format!("{label}: invalid grid dims {dims:?} or dx={dx} for wall clearance check"));
    }
    let strides = [ny * nz, nz, 1usize];
    let names = ["-x", "+x", "-y", "+y", "floor", "lid"];
    let mut gaps = BTreeMap::new();
    for (s, &name) in names.iter().enumerate() {
        let ax = s / 2;
        let a = (ax + 1) % 3;
        let b = (ax + 2) % 3;
        let base = if s % 2 == 1 { (dims[ax] - 1) * strides[ax] } else { 0 };
        let inward: isize = if s % 2 == 1 { -(strides[ax] as isize) } else { strides[ax] as isize };
        let mut min_gap = f64::INFINITY;
        let mut found_wall = false;
        for i in 0..dims[a] {
            for j in 0..dims[b] {
                let idx = base + i * strides[a] + j * strides[b];
                let bc = cells[idx]._1._1._1._2.im as f64;
                if bc <= -1.125 || bc > -0.5 {
                    continue;
                }
                let idx_in = (idx as isize + inward) as usize;
                let bc_in = cells[idx_in]._1._1._1._2.im as f64;
                if bc_in <= -0.5 {
                    continue;
                }
                let phi = cells[idx]._1._1._2.re as f64;
                let g = phi / dx - 0.5;
                found_wall = true;
                min_gap = min_or_nan(min_gap, g);
            }
        }
        if found_wall {
            gaps.insert(name, min_gap);
        }
    }
    let mut touching = Vec::new();
    let mut close = Vec::new();
    for (&name, &g) in &gaps {
        if allow.contains(&name) {
            continue;
        }
        if !g.is_finite() || g < 0.5 {
            touching.push(format!("{name} (gap {g:.2} cells)"));
        } else if g < min_cells {
            close.push(format!("{name} (gap {g:.1} cells)"));
        }
    }
    if !touching.is_empty() {
        let msg = format!(
            "[{label}] body touches the tank: {}; use a larger tank, or allow it if intended",
            touching.join(", ")
        );
        if raise_on_contact {
            return Err(msg);
        }
        eprintln!("WARNING {msg}");
    }
    if !close.is_empty() {
        eprintln!(
            "WARNING [{label}] body is under {min_cells} cells from the tank: {}; flow there is poorly resolved",
            close.join(", ")
        );
    }
    Ok(gaps)
}

/// Checks whether the seakeeping hull SDF touches any tank wall (`gap = phi/dx - 0.5 < 0.5`).
fn check_sk_wall_contact(cells: &[SkSCell], dims: [usize; 3], dx: f64) -> Option<(&'static str, f64)> {
    let [nx, ny, nz] = dims;
    if nx < 2 || ny < 2 || nz < 2 || cells.len() != nx * ny * nz || !dx.is_finite() || dx <= 0.0 {
        return None;
    }
    let strides = [ny * nz, nz, 1usize];
    let names = ["-x wall", "+x wall", "-y wall", "+y wall", "floor", "lid"];
    for (s, &name) in names.iter().enumerate() {
        let ax = s / 2;
        let a = (ax + 1) % 3;
        let b = (ax + 2) % 3;
        let base = if s % 2 == 1 { (dims[ax] - 1) * strides[ax] } else { 0 };
        let inward: isize = if s % 2 == 1 { -(strides[ax] as isize) } else { strides[ax] as isize };
        let mut min_gap = f64::INFINITY;
        let mut found_wall = false;
        for i in 0..dims[a] {
            for j in 0..dims[b] {
                let idx = base + i * strides[a] + j * strides[b];
                let bc = cells[idx]._1._1._1._2 as f64;
                if bc <= -1.75 || bc > -1.125 {
                    continue;
                }
                let idx_in = (idx as isize + inward) as usize;
                let bc_in = cells[idx_in]._1._1._1._2 as f64;
                if bc_in <= -1.125 {
                    continue;
                }
                let phi = cells[idx]._1._1._2.re as f64;
                let g = phi / dx - 0.5;
                found_wall = true;
                min_gap = min_or_nan(min_gap, g);
            }
        }
        if found_wall && (!min_gap.is_finite() || min_gap < 0.5) {
            return Some((name, min_gap));
        }
    }
    None
}

// ============================================================================
// HB-1: Demihull Mesh Hydrostatics (`lam_hydro`: hydro_mesh_eval)
// ============================================================================

fn run_hydro(
    rt: &Runtime,
    hb: &Value,
    bounds: &Value,
) -> Result<(Vec<CheckLine>, Value), String> {
    let xs = json_f64_vec(&hb["stations_m"], "hb.stations_m")?;
    let zs = json_f64_vec(&hb["levels_m"], "hb.levels_m")?;
    let hb_flat = json_f64_mat_flat(&hb["half_breadths_m"], xs.len(), zs.len(), "hb.half_breadths_m")?;
    let p = &hb["particulars"];
    let rho = req_f64(&hb["provenance"]["fluid"], "water_rho_kg_m3")?;

    let mesh = offset_table_to_mesh("hummingbird_demi", &xs, &zs, &hb_flat, None)?;
    let hydro = HydrostaticsSolver::new(rt)?;
    let ev = hydro.eval(&mesh, &RigidPose::identity(), false)?;

    let vol_demi = ev.volume;
    let lcb = ev.cb[0];
    let cby = ev.cb[1];
    let vcb = ev.cb[2];
    let bml = ev.bm_l;
    let mass_boat = 2.0 * vol_demi * rho;

    let ref_vol = req_f64(p, "volume_demihull_m3")?;
    let ref_mass = req_f64(p, "mass_openfoam_kg")?;
    let ref_lcb = req_f64(p, "LCB_m")?;
    let ref_vcb = req_f64(p, "VCB_m")?;
    let ref_bml = req_f64(p, "BML_m")?;

    let err_vol = rel_err(vol_demi, ref_vol);
    let err_mass = rel_err(mass_boat, ref_mass);
    let err_lcb = rel_err(lcb, ref_lcb);
    let err_vcb = rel_err(vcb, ref_vcb);
    let err_bml = rel_err(bml, ref_bml);

    let b = &bounds["hydro"];
    let lim_vol = b.get("vol_rel_max").and_then(Value::as_f64).unwrap_or(0.05);
    let lim_lcb = b.get("lcb_rel_max").and_then(Value::as_f64).unwrap_or(0.02);
    let lim_bml = b.get("bml_rel_max").and_then(Value::as_f64).unwrap_or(0.05);

    let ok = [vol_demi, lcb, cby, vcb, bml, err_vol, err_lcb, err_bml]
        .into_iter()
        .all(f64::is_finite)
        && err_vol <= lim_vol
        && err_lcb <= lim_lcb
        && err_bml <= lim_bml
        && cby.abs() < 1.0e-12;

    let chk = CheckLine::check(
        ok,
        format!(
            "HB-1 hydro: V_demi={vol_demi:.5} m^3 (err {:.2}%), Disp={mass_boat:.1} kg (OF {ref_mass:.1} kg), LCB={lcb:.4} m ({:.2}%), BM_L={bml:.2} m ({:.2}%)",
            err_vol * 100.0,
            err_lcb * 100.0,
            err_bml * 100.0,
        ),
    );
    let val = json!({
        "vol_demihull_m3": vol_demi,
        "displacement_kg": mass_boat,
        "lcb_m": lcb,
        "vcb_m": vcb,
        "bml_m": bml,
        "err_vol_rel": err_vol,
        "err_mass_rel": err_mass,
        "err_lcb_rel": err_lcb,
        "err_vcb_rel": err_vcb,
        "err_bml_rel": err_bml,
    });
    Ok((vec![chk], val))
}

// ============================================================================
// HB-3b: 3D Nonlinear Catamaran Tunnel Steady & 2-DOF (`lam_hullwave`)
// ============================================================================

fn run_hullwave(rt: &Runtime, hb: &Value) -> Result<(Vec<CheckLine>, Value), String> {
    let l = req_f64(hb, "L_m")?;
    let l_wl = req_f64(hb, "Lwl_m")?;
    let b_d = req_f64(hb, "B_demihull_wl_m")?;
    let t_d = req_f64(hb, "T_m")?;
    let y_demi = 0.5 * req_f64(hb, "spacing_m")?;
    let s_over_l = req_f64(hb, "S_over_L")?;
    let s_boat = req_f64(hb, "S_boat_m2")?;
    let rho_sw = req_f64(&hb["provenance"]["fluid"], "water_rho_kg_m3")?;
    let nu_sw = req_f64(&hb["provenance"]["fluid"], "water_nu_m2_s")?;
    let vcg_m = req_f64(&hb["particulars"], "VCG_m")?;
    let mass_of = req_f64(&hb["particulars"], "mass_openfoam_kg")?;
    let of_v_cat = req_f64(&hb["particulars"], "volume_boat_m3")?;

    let xs = json_f64_vec(&hb["stations_m"], "hb.stations_m")?;
    let zs = json_f64_vec(&hb["levels_m"], "hb.levels_m")?;
    let hb_flat = json_f64_mat_flat(&hb["half_breadths_m"], xs.len(), zs.len(), "hb.half_breadths_m")?;
    let nx_st = xs.len();
    let nz_st = zs.len();
    if nx_st < 2 || nz_st < 2 {
        return Err(format!(
            "HB-3b offset table requires >= 2 stations and >= 2 levels, got ({nx_st}, {nz_st})"
        ));
    }
    let x_mid = 0.5 * (xs[0] + xs[nx_st - 1]);
    let xs_hw: Vec<f64> = xs.iter().rev().map(|&x| x_mid - x).collect();
    let mut hb_hw = vec![0.0_f64; nx_st * nz_st];
    for i in 0..nx_st {
        let src = nx_st - 1 - i;
        hb_hw[i * nz_st..(i + 1) * nz_st].copy_from_slice(&hb_flat[src * nz_st..(src + 1) * nz_st]);
    }

    let brick_demi = bake_offset_hull_brick(&xs_hw, &zs, &hb_hw, 0.014, 2)?;
    let mesh_demi = offset_table_to_mesh("hummingbird_demi_hw", &xs_hw, &zs, &hb_hw, None)?;
    let (awp_1, _, il_1) = compute_waterplane_props(&xs_hw, &zs, &hb_hw);
    let (awp_cat, il_cat) = (2.0 * awp_1, 2.0 * il_1);

    let coupled = HullwaveCoupledSolver::new(rt)?;
    let steady = HullwaveForwardSolver::new(rt)?;
    let hyd_demi = coupled.calm_water_mesh_hydrostatics(
        &mesh_demi,
        false,
        [0.0; 3],
        [0.0; 3],
        [1.0, 0.0, 0.0, 0.0],
        HW_RHO,
        HW_GRAV,
    )?;
    let v_cat = 2.0 * hyd_demi.volume_m3;

    let u = 6.0_f64;
    let fn_val = u / (HW_GRAV * l).sqrt();
    let tank = build_catamaran_grid(l, y_demi, b_d, 0.02, 0.40, Some(fn_val));
    let k1_cat = ittc78_form_factor_1pk(l_wl, b_d, t_d, v_cat, 2, Some(s_over_l));
    let cf_sw = ittc57_cf(u * l_wl / nu_sw);
    let rf_cat = k1_cat * cf_sw * (0.5 * rho_sw * u * u * s_boat);
    let upw = 1.0_f64.max((fn_val / 0.45).powi(2));

    let mut checks = Vec::new();

    // 1. Fixed attitude w6_m2
    let of_fixed = hb["calm_water_openfoam"]["bare_hull_fixed"]
        .as_array()
        .and_then(|a| a.first())
        .ok_or("missing calm_water_openfoam.bare_hull_fixed[0]")?;
    let of_fx_fixed = req_f64(of_fixed, "Fx_total_N")?;
    let cfg_fx = ForwardSteadyConfig {
        steady: SteadyWaveConfig {
            speed: u,
            rho: HW_RHO,
            grav: HW_GRAV,
            upwind: upw,
            free_2dof: false,
            pose: HullPoseSpec {
                demihull_offset: y_demi,
                ..HullPoseSpec::default()
            },
            ..SteadyWaveConfig::default()
        },
        transom_mode: TransomMode::Auto,
        max_pcg_it: 200,
        use_cross: false,
        max_outer: 3,
        max_inner: 35,
        mixing: 0.45,
        use_surface_forces: true,
        ..ForwardSteadyConfig::default()
    };
    let t_fx = Instant::now();
    let rep_fx = steady.eval_steady(&tank, &brick_demi, Some(&mesh_demi), &cfg_fx)?;
    let wall_fx = t_fx.elapsed().as_secs_f64();
    let rp_fx = rep_fx
        .diagnostics
        .surface_wave_drag_n
        .unwrap_or(rep_fx.result.wave_drag_n)
        * (rho_sw / HW_RHO);
    let rt_fx = rp_fx + rf_cat;
    let rel_fx = (rt_fx - of_fx_fixed) / of_fx_fixed;
    let ok_fx = rep_fx.diagnostics.converged && rel_fx.is_finite() && rel_fx.abs() <= 0.25;
    checks.push(CheckLine::check(
        ok_fx,
        format!(
            "HB-3b w6_m2 fixed ({wall_fx:.1}s, dry={:.2}): Rp={rp_fx:.1} N, Rt={rt_fx:.1} N vs OF {of_fx_fixed:.1} N ({:+.1}%)",
            rep_fx.diagnostics.transom_dry_frac,
            rel_fx * 100.0,
        ),
    ));

    // 2. Free 2-DOF cases: w6_free, w6_lcg2589, w6_fwd_T400
    let mass_fw_equiv = mass_of * (HW_RHO / rho_sw);
    let free_arr = hb["calm_water_openfoam"]["bare_hull_free_2dof"]
        .as_array()
        .ok_or("missing calm_water_openfoam.bare_hull_free_2dof")?;
    let mut free_cases = Map::new();
    for c_of in free_arr {
        let cname = req_str(c_of, "case")?;
        let x_lcg_hw = x_mid - req_f64(c_of, "lcg_m")?;
        let thrust_n = c_of.get("thrust_full_N").and_then(Value::as_f64).unwrap_or(0.0);
        let rudder_n = c_of.get("rudder_drag_full_N").and_then(Value::as_f64).unwrap_or(0.0);
        let ext_my_fw = (-thrust_n * (vcg_m - (-0.40)) + rudder_n * (vcg_m - (-0.15))) * (HW_RHO / rho_sw);
        let cfg_2d = ForwardSteadyConfig {
            steady: SteadyWaveConfig {
                speed: u,
                rho: HW_RHO,
                grav: HW_GRAV,
                upwind: upw,
                free_2dof: true,
                mass_kg: Some(mass_fw_equiv),
                a_wp: Some(awp_cat),
                i_l: Some(il_cat),
                pose: HullPoseSpec {
                    cg: [x_lcg_hw, 0.0, vcg_m],
                    pivot: [x_lcg_hw, 0.0, vcg_m],
                    demihull_offset: y_demi,
                    ..HullPoseSpec::default()
                },
                ..SteadyWaveConfig::default()
            },
            transom_mode: TransomMode::Auto,
            max_pcg_it: 200,
            use_cross: false,
            max_outer: 3,
            max_inner: 35,
            mixing: 0.45,
            use_surface_forces: true,
            ext_my_nm: ext_my_fw,
            ..ForwardSteadyConfig::default()
        };
        let t_c = Instant::now();
        let rep = steady.eval_steady(&tank, &brick_demi, Some(&mesh_demi), &cfg_2d)?;
        let wall_s = t_c.elapsed().as_secs_f64();
        let rp_2d = rep
            .diagnostics
            .surface_wave_drag_n
            .unwrap_or(rep.result.wave_drag_n)
            * (rho_sw / HW_RHO);
        let rt_hull = rp_2d + rf_cat;
        let of_fx_hull = req_f64(c_of, "Fx_total_N")?;
        let of_pitch = req_f64(c_of, "pitch_deg")?;
        let of_heave = req_f64(c_of, "heave_mm")?;
        let rel_rt = (rt_hull - of_fx_hull) / of_fx_hull;
        let pitch_deg = -rep.result.trim_deg;
        let heave_mm = rep.result.sinkage_m * 1.0e3;
        let p_err = pitch_deg - of_pitch;
        let n_wet = rep.diagnostics.n_wet_tris;
        let n_ok = rep.diagnostics.n_wls_ok;
        let ok_c = rep.diagnostics.converged
            && rel_rt.is_finite()
            && rel_rt.abs() <= 0.15
            && p_err.is_finite()
            && p_err.abs() <= 0.60
            && n_wet > 0
            && n_ok >= ((0.98 * (n_wet as f64)) as usize);
        checks.push(CheckLine::check(
            ok_c,
            format!(
                "HB-3b {cname} ({wall_s:.1}s, WLS={n_ok}/{n_wet}): Rt={rt_hull:.1} N vs OF {of_fx_hull:.1} N ({:+.1}%), pitch={pitch_deg:+.2} deg (OF {of_pitch:+.2}, err={p_err:+.2})",
                rel_rt * 100.0,
            ),
        ));
        free_cases.insert(
            cname.to_string(),
            json!({
                "Rp_N": rp_2d,
                "Rf_N": rf_cat,
                "Rt_hull_N": rt_hull,
                "of_Fx_total_N": of_fx_hull,
                "rel_rt_err": rel_rt,
                "pitch_deg": pitch_deg,
                "of_pitch_deg": of_pitch,
                "pitch_err_deg": p_err,
                "heave_mm": heave_mm,
                "of_heave_mm": of_heave,
                "wls_ok": n_ok,
                "wls_wet": n_wet,
                "wall_s": wall_s,
            }),
        );
    }

    let val = json!({
        "V_cat_m3": v_cat,
        "of_V_cat_m3": of_v_cat,
        "k1_cat": k1_cat,
        "w6_m2_fixed": {
            "Rp_N": rp_fx,
            "Rf_N": rf_cat,
            "Rt_N": rt_fx,
            "of_Fx_total_N": of_fx_fixed,
            "rel_rt_err": rel_fx,
            "wall_s": wall_fx,
        },
        "free_2dof": free_cases,
    });
    Ok((checks, val))
}

// ============================================================================
// HB-5: 3D Two-Phase VOF SDF + Spalding (`lam_interfoam`)
// ============================================================================

fn build_hb5_base_tank(sgrid: &StretchedGrid3D, z_ref: f64, u_inf: f64) -> Vec<IfSdfSCell> {
    let dims = sgrid.dims();
    let [nx, ny, nz] = dims;
    let sponge_in = 6usize;
    let sponge_out = 10usize;
    let sponge_max = 0.65_f64;
    build_stretched_cells(dims, sgrid, |ix, iy, iz| {
        let sp = if ix < sponge_in {
            ((sponge_in - ix) as f64 / (sponge_in as f64)).powi(2) * sponge_max
        } else if ix >= nx - sponge_out {
            ((ix - (nx - sponge_out) + 1) as f64 / (sponge_out as f64)).powi(2) * sponge_max
        } else {
            0.0
        };
        let gz = IF_GRAV * (sgrid.cz[iz] - z_ref);
        let bc = if iy == 0 || iy == ny - 1 || iz == 0 {
            -1.0
        } else if iz == nz - 1 {
            -2.0
        } else {
            sp
        };
        let fl = if bc > -0.5 { 1.0 } else { 0.0 };
        let atm = if bc < -1.75 { 1.0 } else { 0.0 };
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
    })
}

fn run_interfoam(
    rt: &Runtime,
    repo_root: &Path,
    hb: &Value,
    bounds: &Value,
) -> Result<(Vec<CheckLine>, Value), String> {
    let brick = load_hb_brick(repo_root)?;
    let p = &hb["particulars"];
    let of_fixed = hb["calm_water_openfoam"]["bare_hull_fixed"]
        .as_array()
        .and_then(|a| a.first())
        .ok_or("missing calm_water_openfoam.bare_hull_fixed[0]")?;
    let of_fx_total = req_f64(of_fixed, "Fx_total_N")?;
    let s_boat = req_f64(hb, "S_boat_m2")?;
    let vol_demi_ref = req_f64(p, "volume_demihull_m3")?;

    let dims = [140usize, 36, 30];
    let [nx, ny, nz] = dims;
    let n_cells = nx * ny * nz;
    let dx = 0.08_f64;
    let dt = 0.0040_f64;
    let u = 6.0_f64;
    let origin = [-2.0_f64, -0.5 * (ny as f64) * dx, -1.40];
    let sgrid = StretchedGrid3D::uniform(dims, origin, dx);
    let if_dims = pack_if_dims(dims);
    let cfg = pack_if_cfg(dt, dx, u, 1.0, 0.78, 0.58);
    let pose = SdfPoseSpec::default();
    let body = InterfoamBodyKind::Brick(brick);

    let ifoam = InterfoamSolver::new(rt)?;
    let mut mg = MgScratch::alloc(rt, dims)?;

    let base_u = build_hb5_base_tank(&sgrid, 0.0, u);
    let baked = ifoam.bake_stretched_sdf_geom(&base_u, &sgrid, 0.0, &body, &pose)?;
    let st0_buf = zero_solid_vel(rt, &baked)?;
    drop(baked);
    let st0_host = st0_buf.to_vec();
    check_if_wall_clearance(&st0_host, dims, dx, &[], 3.0, "hummingbird HB-5", true)?;
    let d0 = ifoam.read_stretched_forces(&st0_buf, if_dims, cfg)?;
    drop(st0_buf);

    // Rest buoyancy check (zero velocity)
    let mut st_rest_host = st0_host.clone();
    for sc in &mut st_rest_host {
        sc._1._2._1 = ifg::Vec3 { x: 0.0, y: 0.0, z: 0.0 };
    }
    let st_rest_buf = rt.buffer_from_slice(&st_rest_host).map_err(|e| e.to_string())?;
    let d_rest = ifoam.read_stretched_forces(&st_rest_buf, if_dims, cfg)?;
    drop(st_rest_buf);
    let exact_buoy_1000 = 1000.0 * 9.81 * vol_demi_ref;
    let buoy_err_pct = 100.0 * (d_rest.fz_n - exact_buoy_1000) / exact_buoy_1000;

    let b = &bounds["interfoam"];
    let buoy_lim = b.get("rest_buoy_err_pct_max").and_then(Value::as_f64).unwrap_or(2.5);
    let fx_min = b.get("fx_boat_min_N").and_then(Value::as_f64).unwrap_or(250.0);
    let fx_max = b.get("fx_boat_max_N").and_then(Value::as_f64).unwrap_or(480.0);

    let mut checks = Vec::new();
    let ok_buoy = buoy_err_pct.is_finite()
        && d_rest.fx_n.is_finite()
        && buoy_err_pct.abs() <= buoy_lim;
    checks.push(CheckLine::check(
        ok_buoy,
        format!(
            "HB-5 rest buoyancy (rho=1000): SDF={:.1} N vs exact {exact_buoy_1000:.1} N ({buoy_err_pct:+.2}%), rest Fx={:+.3e} N",
            d_rest.fz_n, d_rest.fx_n
        ),
    ));

    let q_s_boat_1025 = 0.5 * 1025.0 * u * u * s_boat;
    let mut models = Map::new();
    for (label, turb) in [
        ("SDF+Spalding SST", InterfoamTurbulence::Sst),
        ("SDF+Spalding LES", InterfoamTurbulence::Les),
    ] {
        let mut grid = rt.buffer_from_slice(&st0_host).map_err(|e| e.to_string())?;
        let mut kw: Option<Buffer<ifg::Complex>> = if matches!(turb, InterfoamTurbulence::Sst) {
            Some(rt.alloc_zeroed(n_cells).map_err(|e| e.to_string())?)
        } else {
            None
        };
        let t0_if = Instant::now();
        ifoam.step_stretched_sdf_n(
            &mut grid,
            kw.as_mut(),
            if_dims,
            cfg,
            &mut mg,
            turb,
            InterfoamPressureSolver::Mg5,
            InterfoamVofScheme::MycPlic,
            360,
        )?;
        let wall_360_s = t0_if.elapsed().as_secs_f64().max(1.0e-6);
        let ms_per_step = wall_360_s * 1.0e3 / 360.0;
        let mcups = ((n_cells as f64) * 360.0) / (wall_360_s * 1.0e6);

        let mut fxs = Vec::with_capacity(4);
        let mut last_vol = d0.water_vol_m3;
        for _ in 0..4 {
            ifoam.step_stretched_sdf_n(
                &mut grid,
                kw.as_mut(),
                if_dims,
                cfg,
                &mut mg,
                turb,
                InterfoamPressureSolver::Mg5,
                InterfoamVofScheme::MycPlic,
                10,
            )?;
            let d = ifoam.read_stretched_forces(&grid, if_dims, cfg)?;
            fxs.push(d.fx_n);
            last_vol = d.water_vol_m3;
        }
        let host_end = grid.to_vec();
        check_if_cells_finite(&host_end, label)?;

        let fx_boat_1025 = 2.0 * (1025.0 / 1000.0) * mean_finite(&fxs);
        let ct_e3 = fx_boat_1025 / q_s_boat_1025 * 1.0e3;
        let dvol_pct = 100.0 * (last_vol - d0.water_vol_m3).abs() / d0.water_vol_m3.max(1.0e-9);
        let rel_fx = (fx_boat_1025 - of_fx_total) / of_fx_total;
        let m_ok = fx_boat_1025.is_finite()
            && dvol_pct.is_finite()
            && (fx_min..=fx_max).contains(&fx_boat_1025)
            && dvol_pct < 2.0;
        checks.push(CheckLine::check(
            m_ok,
            format!(
                "HB-5 {label} ({ms_per_step:.2} ms/st, {mcups:.1} MCUPS): Fx_boat={fx_boat_1025:.1} N (CT={ct_e3:.3}e-3) vs OF {of_fx_total:.1} N ({:+.1}%), dVol={dvol_pct:.3}%",
                rel_fx * 100.0,
            ),
        ));
        models.insert(
            label.to_string(),
            json!({
                "ms_per_step": ms_per_step,
                "mcups": mcups,
                "wall_360_s": wall_360_s,
                "Fx_boat_1025_N": fx_boat_1025,
                "CT_e3": ct_e3,
                "dvol_pct": dvol_pct,
                "rel_vs_of_w6_m2": rel_fx,
            }),
        );
    }

    let val = json!({
        "dims": dims,
        "dx_m": dx,
        "dt_s": dt,
        "rest_buoy_demi_N": d_rest.fz_n,
        "rest_buoy_exact_1000_N": exact_buoy_1000,
        "rest_buoy_err_pct": buoy_err_pct,
        "rest_fx_N": d_rest.fx_n,
        "models": models,
    });
    Ok((checks, val))
}

// ============================================================================
// HB-7 & HB-8: 3D Two-Phase VOF 2-DOF Seakeeping + Foil Parametric Sweep
// ============================================================================

#[derive(Clone, Debug)]
struct FoilTable {
    pitch_deg: Vec<f64>,
    lift_n: Vec<f64>,
    drag_n: Vec<f64>,
}

impl FoilTable {
    fn from_hb_json(hb: &Value) -> Result<Self, String> {
        let iso = &hb["isolated_foil_rans"];
        let arr = iso
            .get("cfd_adjusted_table_ext10_full_boat")
            .or_else(|| iso.get("cfd_adjusted_table_full_boat"))
            .and_then(Value::as_array)
            .ok_or("missing isolated_foil_rans.cfd_adjusted_table")?;
        if arr.is_empty() {
            return Err("empty foil table".to_string());
        }
        let mut pitch_deg = Vec::with_capacity(arr.len());
        let mut lift_n = Vec::with_capacity(arr.len());
        let mut drag_n = Vec::with_capacity(arr.len());
        for row in arr {
            pitch_deg.push(req_f64(row, "hull_pitch_deg")?);
            lift_n.push(req_f64(row, "lift_N")?);
            drag_n.push(req_f64(row, "drag_foil_plus_strut_N")?);
        }
        if pitch_deg.windows(2).any(|w| w[1] <= w[0]) {
            return Err("foil table hull_pitch_deg must be strictly increasing".to_string());
        }
        Ok(Self {
            pitch_deg,
            lift_n,
            drag_n,
        })
    }

    fn interp(&self, pitch_deg: f64) -> (f64, f64) {
        if !pitch_deg.is_finite() {
            return (f64::NAN, f64::NAN);
        }
        let n = self.pitch_deg.len();
        if n == 1 || pitch_deg <= self.pitch_deg[0] {
            return (self.lift_n[0], self.drag_n[0]);
        }
        if pitch_deg >= self.pitch_deg[n - 1] {
            return (self.lift_n[n - 1], self.drag_n[n - 1]);
        }
        let i1 = self.pitch_deg.partition_point(|&p| p < pitch_deg).clamp(1, n - 1);
        let i0 = i1 - 1;
        let s = (pitch_deg - self.pitch_deg[i0]) / (self.pitch_deg[i1] - self.pitch_deg[i0]);
        (
            self.lift_n[i0] + s * (self.lift_n[i1] - self.lift_n[i0]),
            self.drag_n[i0] + s * (self.drag_n[i1] - self.drag_n[i0]),
        )
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct HbFoilLagState {
    init: bool,
    a_prev: f64,
    x1: f64,
    x2: f64,
}

#[derive(Clone, Copy, Debug)]
struct Hb2DofState {
    z_cg0: f64,
    z_cg: f64,
    pitch: f64,
    vz: f64,
    wy: f64,
    az_eff: f64,
    ay_eff: f64,
    clamp_hits: usize,
}

#[derive(Clone, Copy, Debug)]
struct HbFoil2DofParams {
    dt: f64,
    t_next: f64,
    ramp: f64,
    is_free: bool,
    dof_mask: u32,
    u_inf: f64,
    w_amp_target: f64,
    w_kx: f64,
    w_om0: f64,
    omega_e: f64,
    water_depth: f64,
    rho_scale: f64,
    mass_half: f64,
    i55_half: f64,
    fz_tare: f64,
    my_ext_half: f64,
    gamma_r: f64,
    foil_scale: f64,
    foil_x_rel: f64,
    foil_z_rel: f64,
    foil_am_half: f64,
    foil_chord: f64,
}

/// Pure single-step Theodorsen/Wheeler/Wagner foil force + implicit 2×2 foil added-mass
/// trapezoidal 2-DOF integrator used by `HbSkContext::run_case`.
fn step_hb_foil_2dof(
    state: &mut Hb2DofState,
    lag: &mut HbFoilLagState,
    foil_tbl: &FoilTable,
    fx_half: f64,
    fz_half: f64,
    my_half: f64,
    p: &HbFoil2DofParams,
) -> Result<(f64, f64), String> {
    if !p.dt.is_finite() || p.dt <= 0.0 {
        return Err(format!("invalid seakeeping dt={}", p.dt));
    }
    if !p.mass_half.is_finite() || p.mass_half <= 0.0 || !p.i55_half.is_finite() || p.i55_half <= 0.0 {
        return Err(format!(
            "invalid seakeeping inertia (mass_half={}, i55_half={})",
            p.mass_half, p.i55_half
        ));
    }
    let _ = fx_half;
    let mut foil_fz_full = 0.0_f64;
    let mut foil_d_full = 0.0_f64;
    let mut fz_foil_rhs = 0.0_f64;
    let mut my_foil_rhs = 0.0_f64;
    let mut ma_foil = 0.0_f64;
    let x_am = p.foil_x_rel + 0.25 * p.foil_chord;
    let mut fz_circ_half = 0.0_f64;
    let mut fz_nc_vel_half = 0.0_f64;

    if p.foil_scale > 0.0 && p.is_free {
        let x_34 = p.foil_x_rel + 0.5 * p.foil_chord;
        let vz_foil_34 = state.vz - state.wy * x_34;
        let psi_f = p.w_kx * p.foil_x_rel - p.omega_e * p.t_next;
        let wave_eta = if p.w_amp_target > 0.0 {
            p.ramp * p.w_amp_target * psi_f.cos()
        } else {
            0.0
        };
        let z_foil_live = state.z_cg - p.foil_x_rel * state.pitch.sin() + p.foil_z_rel * state.pitch.cos();
        let zw = (z_foil_live - wave_eta).min(0.0);
        let sz = (zw + p.water_depth).clamp(0.0, p.water_depth);
        let kh = (p.w_kx * p.water_depth).max(0.05);
        let ep = (p.w_kx * (sz - p.water_depth)).exp();
        let em = (-p.w_kx * (sz + p.water_depth)).exp();
        let e0 = (-2.0 * kh).exp();
        let inv_1me0 = 1.0 / (1.0 - e0).max(1.0e-6);
        let fd_sinh = (ep - em) * inv_1me0;
        let fd_cosh = (ep + em) * inv_1me0;
        let ux_wave = if p.w_amp_target > 0.0 {
            p.ramp * p.w_amp_target * p.w_om0 * fd_cosh * psi_f.cos()
        } else {
            0.0
        };
        let vz_wave = if p.w_amp_target > 0.0 {
            p.ramp * p.w_amp_target * p.w_om0 * fd_sinh * psi_f.sin()
        } else {
            0.0
        };
        let u_rel = (p.u_inf + ux_wave).max(0.5);
        let w_rel = vz_wave - vz_foil_34;
        let phi_flow = w_rel.atan2(u_rel);
        let q_ratio = (u_rel * u_rel + w_rel * w_rel) / (p.u_inf * p.u_inf).max(0.25);
        let pitch_qs = (state.pitch + phi_flow).to_degrees();
        if !lag.init {
            lag.init = true;
            lag.a_prev = pitch_qs;
            lag.x1 = 0.0;
            lag.x2 = 0.0;
        }
        let c_eff = p.foil_chord.max(0.05);
        let beta = 2.0 * u_rel / c_eff;
        let da = pitch_qs - lag.a_prev;
        lag.x1 = lag.x1 * (-0.0455 * beta * p.dt).exp() + 0.165 * da * (-0.02275 * beta * p.dt).exp();
        lag.x2 = lag.x2 * (-0.30 * beta * p.dt).exp() + 0.335 * da * (-0.15 * beta * p.dt).exp();
        lag.a_prev = pitch_qs;
        let pitch_eff = pitch_qs - lag.x1 - lag.x2;
        let (l0, d0) = foil_tbl.interp(pitch_eff);
        let foil_l_full = l0 * p.foil_scale * q_ratio;
        let d_raw_full = d0 * p.foil_scale * q_ratio;
        let (s_fl, c_fl) = phi_flow.sin_cos();
        let fx_circ_full = d_raw_full * c_fl - foil_l_full * s_fl;
        let fz_circ_full = foil_l_full * c_fl + d_raw_full * s_fl;
        foil_d_full = fx_circ_full;
        // Material vertical acceleration of the wave fluid experienced by the moving foil
        // at encounter frequency `omega_e` (dw_wave/dt = -omega_e * omega_0 * fd_sinh * eta).
        let a_fluid_foil = -(p.omega_e * p.w_om0) * fd_sinh * wave_eta;
        ma_foil = p.foil_am_half * p.rho_scale;
        fz_circ_half = 0.5 * fz_circ_full * p.rho_scale;
        fz_nc_vel_half = ma_foil * (a_fluid_foil + u_rel * state.wy);
        fz_foil_rhs = fz_circ_half + fz_nc_vel_half;
        let fx_foil_half = 0.5 * fx_circ_full * p.rho_scale;
        my_foil_rhs = p.foil_z_rel * fx_foil_half - p.foil_x_rel * fz_circ_half - x_am * fz_nc_vel_half;
    }

    if p.is_free {
        let free_z = (p.dof_mask & 4) != 0;
        let free_p = (p.dof_mask & 16) != 0;
        let rhs_z = fz_half + fz_foil_rhs - p.fz_tare;
        let rhs_p = my_half + my_foil_rhs + p.my_ext_half;
        let m11 = p.mass_half + if free_z { ma_foil } else { 0.0 };
        let m22 = p.i55_half + if free_p { ma_foil * x_am * x_am } else { 0.0 };
        let m12 = if free_z && free_p { -ma_foil * x_am } else { 0.0 };
        if !m11.is_finite() || m11 <= 1.0e-18 || !m22.is_finite() || m22 <= 1.0e-18 {
            return Err(format!("degenerate 2-DOF mass matrix diagonal (m11={m11}, m22={m22})"));
        }
        let (a_raw, al_raw) = if free_z && free_p {
            let det = m11 * m22 - m12 * m12;
            if !det.is_finite() || det.abs() <= 1.0e-18 {
                return Err(format!("degenerate 2-DOF coupled mass matrix det={det}"));
            }
            ((m22 * rhs_z - m12 * rhs_p) / det, (-m12 * rhs_z + m11 * rhs_p) / det)
        } else if free_z {
            (rhs_z / m11, 0.0)
        } else if free_p {
            (0.0, rhs_p / m22)
        } else {
            (0.0, 0.0)
        };
        if free_z {
            state.az_eff = p.gamma_r * a_raw + (1.0 - p.gamma_r) * state.az_eff;
            let vz_new = state.vz + p.dt * state.az_eff;
            state.z_cg += 0.5 * p.dt * (state.vz + vz_new);
            state.vz = vz_new;
            if state.z_cg - state.z_cg0 > 0.65 {
                state.z_cg = state.z_cg0 + 0.65;
                if state.vz > 0.0 {
                    state.vz = 0.0;
                }
                state.clamp_hits += 1;
            } else if state.z_cg - state.z_cg0 < -0.65 {
                state.z_cg = state.z_cg0 - 0.65;
                if state.vz < 0.0 {
                    state.vz = 0.0;
                }
                state.clamp_hits += 1;
            }
        }
        if free_p {
            state.ay_eff = p.gamma_r * al_raw + (1.0 - p.gamma_r) * state.ay_eff;
            let wy_new = state.wy + p.dt * state.ay_eff;
            state.pitch += 0.5 * p.dt * (state.wy + wy_new);
            state.wy = wy_new;
            if state.pitch > 0.785 {
                state.pitch = 0.785;
                if state.wy > 0.0 {
                    state.wy = 0.0;
                }
                state.clamp_hits += 1;
            } else if state.pitch < -0.785 {
                state.pitch = -0.785;
                if state.wy < 0.0 {
                    state.wy = 0.0;
                }
                state.clamp_hits += 1;
            }
        }
        if p.foil_scale > 0.0 {
            let a_foil = state.az_eff - x_am * state.ay_eff;
            let fz_foil_tot = fz_circ_half + fz_nc_vel_half - ma_foil * a_foil;
            foil_fz_full = 2.0 * fz_foil_tot / p.rho_scale;
        }
    }
    Ok((foil_fz_full, foil_d_full))
}

#[derive(Clone, Copy, Debug)]
struct HbSkRow {
    t: f64,
    heave_m: f64,
    pitch_deg: f64,
    az: f64,
    ay_deg: f64,
    fx_half: f64,
    fz_half: f64,
    my_half: f64,
    foil_fz_full: f64,
    foil_d_full: f64,
}

struct HbSkTrace {
    rows: Vec<HbSkRow>,
    clamp_hits: usize,
    wall_s: f64,
    ms_per_step: f64,
    mcups: f64,
}

struct HbSkCaseParams<'a> {
    init_cells: &'a [SkSCell],
    brick: &'a SdfBrickArtifact,
    steps: usize,
    dt: f64,
    u_inf: f64,
    w_amp_target: f64,
    w_kx: f64,
    w_om0: f64,
    omega_e: f64,
    dof_mask: u32,
    i55_half: f64,
    fz_tare: f64,
    my_ext_half: f64,
    ramp_steps: usize,
    free_step: Option<usize>,
    foil_scale: f64,
    foil_x_rel: f64,
    foil_z_rel: f64,
    foil_am_half: f64,
    foil_chord: f64,
}

struct HbSkContext {
    runner: SkStretchedFsiRunner,
    dims: [usize; 3],
    dx: f64,
    x_centers: Vec<f64>,
    dx_widths: Vec<f64>,
    y_centers: Vec<f64>,
    dy_widths: Vec<f64>,
    z_centers: Vec<f64>,
    dz_widths: Vec<f64>,
    dt: f64,
    water_depth: f64,
    eps_sdf: f64,
    rho_sim: f64,
    rho_scale: f64,
    g: f64,
    hull_dims: [f32; 5],
    demi_off: f64,
    vcg: f64,
    mass_half: f64,
    i55_half: f64,
    brick_raw: SdfBrickArtifact,
    brick_lcb: SdfBrickArtifact,
    foil_tbl: FoilTable,
    fz_rest: f64,
    my_rest: f64,
}

impl HbSkContext {
    fn new(rt: &Runtime, repo_root: &Path, hb: &Value) -> Result<Self, String> {
        let brick_raw = load_hb_brick(repo_root)?;
        let foil_tbl = FoilTable::from_hb_json(hb)?;
        let dx_x = 0.10_f64;
        let dy_fine = 0.06_f64;
        let dz_fine = 0.05_f64;
        let dt = 0.005_f64;

        // Deep-water stretched tank (`water_depth = 4.80 m`, kh = 3.36, Fnh = 0.87 < 1 at 6 m/s)
        // with refined waterline (`dz = 0.05 m`, H/dz = 7.2, T/dz = 4.8) and demihull beam
        // (`dy = 0.06 m`, B_demi/dy = 6.2), avoiding shallow-water wave-drag cutoff and -19%
        // vertical wave-orbital attenuation at the z = -1.20 m foil.
        let nx = 176usize;
        let x_min = -6.55_f64;
        let x_centers: Vec<f64> = (0..nx).map(|i| x_min + (i as f64) * dx_x).collect();
        let dx_widths = vec![dx_x; nx];

        // y-axis (ny = 32): iy = 0 solid wall at y = -0.03 so symmetry face lies at exact y = 0.0,
        // 20 uniform fine cells (0..1.20 m covering demihull y in [0.60, 1.00]), 11 stretched outer cells.
        let mut dy_widths = Vec::with_capacity(32);
        dy_widths.push(dy_fine); // iy = 0 wall
        for _ in 0..20 {
            dy_widths.push(dy_fine);
        }
        let mut dy_cur = dy_fine;
        for _ in 0..11 {
            dy_cur *= 1.18;
            dy_widths.push(dy_cur);
        }
        let mut y_centers = Vec::with_capacity(dy_widths.len());
        let mut y_face = -dy_fine;
        for &w in &dy_widths {
            y_centers.push(y_face + 0.5 * w);
            y_face += w;
        }
        let ny = dy_widths.len();

        // z-axis (nz = 42): 18 uniform fine cells spanning z in [-0.45, +0.45], 15 stretched cells
        // downward to z = -4.80 m (+ floor wall cell iz = 0), 8 stretched cells upward (+ top lid).
        let mut dz_down = Vec::with_capacity(15);
        let mut dz_cur = dz_fine;
        let mut down_sum = 0.0_f64;
        for _ in 0..15 {
            dz_cur *= 1.21;
            dz_down.push(dz_cur);
            down_sum += dz_cur;
        }
        let target_down = 4.35_f64; // -0.45 down to -4.80 m
        let down_scale = target_down / down_sum;
        for w in &mut dz_down {
            *w *= down_scale;
        }
        let mut dz_up = Vec::with_capacity(8);
        let mut dz_u = dz_fine;
        for _ in 0..8 {
            dz_u *= 1.22;
            dz_up.push(dz_u);
        }
        let mut dz_widths = Vec::with_capacity(1 + dz_down.len() + 18 + dz_up.len());
        dz_widths.push(*dz_down.last().unwrap()); // iz = 0 floor wall
        for &w in dz_down.iter().rev() {
            dz_widths.push(w);
        }
        for _ in 0..18 {
            dz_widths.push(dz_fine);
        }
        for &w in &dz_up {
            dz_widths.push(w);
        }
        let water_depth = 0.45 + target_down; // 4.80 m
        let mut z_centers = Vec::with_capacity(dz_widths.len());
        let mut z_face = -water_depth - dz_widths[0];
        for &w in &dz_widths {
            z_centers.push(z_face + 0.5 * w);
            z_face += w;
        }
        let nz = dz_widths.len();
        let dims = [nx, ny, nz];
        let dx = dz_fine;
        let eps_sdf = 0.65 * dz_fine;

        let rho_sim = 1000.0_f64;
        let rho_of = req_f64(&hb["provenance"]["fluid"], "water_rho_kg_m3")?;
        let rho_scale = rho_sim / rho_of;
        let g = req_f64(&hb["provenance"]["fluid"], "gravity_m_s2")?;
        let l = req_f64(hb, "L_m")?;
        let b = req_f64(hb, "B_demihull_wl_m")?;
        let t = req_f64(hb, "T_m")?;
        let f_board = req_f64(hb, "freeboard_m")?;
        let demi_off = 0.5 * req_f64(hb, "spacing_m")?;
        let p = &hb["particulars"];
        let vcg = req_f64(p, "VCG_m")?;
        let lcb_ref = req_f64(p, "LCB_m")?;
        let mass_half = 0.5 * req_f64(p, "mass_openfoam_kg")? * rho_scale;
        let i55_half = 0.5 * req_f64(p, "Iyy_assumed_kg_m2")? * rho_scale;
        let weight_half = mass_half * g;

        let brick_lcb = shift_brick_origin(&brick_raw, -lcb_ref, 0.0, -vcg);
        let runner = SkStretchedFsiRunner::new(rt, &brick_lcb, dims, demi_off)?;
        let mut ctx = Self {
            runner,
            dims,
            dx,
            x_centers,
            dx_widths,
            y_centers,
            dy_widths,
            z_centers,
            dz_widths,
            dt,
            water_depth,
            eps_sdf,
            rho_sim,
            rho_scale,
            g,
            hull_dims: [l as f32, b as f32, t as f32, f_board as f32, 0.0],
            demi_off,
            vcg,
            mass_half,
            i55_half,
            brick_raw,
            brick_lcb: brick_lcb.clone(),
            foil_tbl,
            fz_rest: 0.0,
            my_rest: 0.0,
        };
        let rest_tank = ctx.build_tank(0.0, 0.7, 2.6, 0.0);
        let tr = ctx.run_case(&HbSkCaseParams {
            init_cells: &rest_tank,
            brick: &brick_lcb,
            steps: 2,
            dt,
            u_inf: 0.0,
            w_amp_target: 0.0,
            w_kx: 0.7,
            w_om0: 2.6,
            omega_e: 0.0,
            dof_mask: 0,
            i55_half,
            fz_tare: weight_half,
            my_ext_half: 0.0,
            ramp_steps: 0,
            free_step: None,
            foil_scale: 0.0,
            foil_x_rel: 0.0,
            foil_z_rel: 0.0,
            foil_am_half: 0.0,
            foil_chord: 0.20,
        })?;
        ctx.fz_rest = tr.rows[0].fz_half;
        ctx.my_rest = tr.rows[0].my_half;
        Ok(ctx)
    }

    fn build_tank(&self, w_amp: f64, w_kx: f64, w_om0: f64, u_inf: f64) -> Vec<SkSCell> {
        let [nx, ny, nz] = self.dims;
        let h = self.water_depth;
        let k_safe = w_kx.abs().max(1.0e-4);
        let kh_safe = (k_safe * h).max(0.05);
        let e0 = (-2.0 * kh_safe).exp();
        let inv_1me0 = 1.0 / (1.0 - e0).max(1.0e-6);
        let inv_1pe0 = 1.0 / (1.0 + e0);

        let mut bc_x = vec![0.0_f64; nx];
        for (i, slot) in bc_x.iter_mut().enumerate() {
            if i <= 3 {
                *slot = 1.0;
            } else if i <= 35 {
                *slot = ((36.0 - i as f64) / 32.0).powi(2);
            } else if i >= nx - 4 {
                *slot = -1.0;
            } else if i >= nx - 40 {
                *slot = -(((i as f64 - (nx as f64 - 41.0)) / 37.0).powi(2));
            }
        }

        let mut cells = Vec::with_capacity(nx * ny * nz);
        for (ix, &bx_i) in bc_x.iter().enumerate() {
            let x = self.x_centers[ix];
            let dx_i = self.dx_widths[ix];
            let psi = w_kx * x;
            let (sp, cp) = psi.sin_cos();
            let eta = w_amp * cp + 0.5 * k_safe * w_amp * w_amp * (2.0 * cp * cp - 1.0);
            for iy in 0..ny {
                let y = self.y_centers[iy];
                let dy_j = self.dy_widths[iy];
                for iz in 0..nz {
                    let z = self.z_centers[iz];
                    let dz_k = self.dz_widths[iz];
                    let dxyz = [dx_i as f32, dy_j as f32, dz_k as f32];
                    // Top atmosphere (-2.0) overrides sidewalls (-1.25) in lam_seakeeping
                    let bc = if iz == nz - 1 {
                        -2.0
                    } else if iy == 0 || iy == ny - 1 || iz == 0 {
                        -1.25
                    } else {
                        bx_i
                    };
                    let fl = if bc > -1.125 { 1.0 } else { 0.0 };
                    let sp_out = fl * (-bc).clamp(0.0, 1.0);
                    let a_wave = (0.5 + (eta - z) / dz_k).clamp(0.0, 1.0);
                    let a_calm = (0.5 - z / dz_k).clamp(0.0, 1.0);
                    let alpha = ((1.0 - sp_out) * a_wave + sp_out * a_calm) * fl;

                    let zw = (z - eta).min(0.0);
                    let sz = (zw + h).clamp(0.0, h);
                    let ep = (k_safe * (sz - h)).exp();
                    let em = (-k_safe * (sz + h)).exp();
                    let du_w = w_amp * w_om0 * ((ep + em) * inv_1me0) * cp;
                    let w_w = w_amp * w_om0 * ((ep - em) * inv_1me0) * sp;
                    let p_w = a_wave * eta * ((ep + em) * inv_1pe0) * (self.rho_sim * self.g);

                    let u = if bc < -1.75 {
                        u_inf
                    } else {
                        (u_inf + (1.0 - sp_out) * du_w) * fl
                    };
                    let w_vel = (1.0 - sp_out) * w_w * fl;
                    let p_rgh = ((1.0 - sp_out) * p_w * fl) as f32;

                    let mut cell = make_sk_scell(
                        alpha as f32,
                        (1.0e-5 * fl) as f32,
                        bc as f32,
                        [x as f32, y as f32, z as f32],
                        [u as f32, 0.0, w_vel as f32],
                        dxyz,
                    );
                    cell._1._1._2 = sk::Complex { re: 1.0, im: 0.0 };
                    cell._1._2._2._2._1 = sk::Vec3 {
                        x: p_rgh,
                        y: p_rgh,
                        z: 0.0,
                    };
                    cells.push(cell);
                }
            }
        }
        cells
    }

    fn run_case(&mut self, p: &HbSkCaseParams<'_>) -> Result<HbSkTrace, String> {
        let [nx, ny, nz] = self.dims;
        let n_cells = nx * ny * nz;
        self.runner.set_brick(p.brick, self.demi_off)?;
        let rt = self.runner.runtime().clone();
        let mut grid = rt.buffer_from_slice(p.init_cells).map_err(|e| e.to_string())?;
        let mut kw: Buffer<sk::Complex> = rt.alloc_zeroed(n_cells).map_err(|e| e.to_string())?;
        let sk_sea = SkSea::default();

        let mut dof = Hb2DofState {
            z_cg0: self.vcg,
            z_cg: self.vcg,
            pitch: 0.0,
            vz: 0.0,
            wy: 0.0,
            az_eff: 0.0,
            ay_eff: 0.0,
            clamp_hits: 0,
        };
        let mut cur_amp = p.w_amp_target;
        let mut cur_phase = 0.0_f64;
        let mut lag = HbFoilLagState::default();
        let mut max_abs_heave = 0.0_f64;
        let mut max_abs_pitch = 0.0_f64;

        let gamma_r = 0.85_f64;
        let mut rows = Vec::with_capacity(p.steps);
        let t0 = Instant::now();

        for step in 0..p.steps {
            let q = euler_zyx_to_quat(0.0, dof.pitch, 0.0);
            let sk_cfg = pack_sk_cfg_full(
                p.dt as f32,
                self.dx as f32,
                p.u_inf as f32,
                cur_amp as f32,
                p.w_kx as f32,
                0.0,
                p.w_om0 as f32,
                cur_phase as f32,
                self.water_depth as f32,
                self.hull_dims,
                self.eps_sdf as f32,
                [0.0, 0.0, dof.z_cg],
                q,
                [0.0, 0.0, dof.vz],
                [0.0, dof.wy, 0.0],
            );
            self.runner.slice_hull(&mut grid, sk_cfg)?;
            let cur_abs_heave = (dof.z_cg - dof.z_cg0).abs();
            let cur_abs_pitch = dof.pitch.abs();
            let new_peak = cur_abs_heave > max_abs_heave + 0.01 || cur_abs_pitch > max_abs_pitch + 0.01;
            if new_peak {
                max_abs_heave = max_abs_heave.max(cur_abs_heave);
                max_abs_pitch = max_abs_pitch.max(cur_abs_pitch);
            }
            if step == 0 || (step + 1) % 50 == 0 || step + 1 == p.steps || new_peak {
                let host_cells = grid.to_vec();
                if let Some((wall, gap)) = check_sk_wall_contact(&host_cells, self.dims, self.dx) {
                    return Err(format!(
                        "seakeeping hull touched tank {wall} at step {} (t={:.3} s, gap={gap:.2} cells)",
                        step + 1,
                        ((step + 1) as f64) * p.dt,
                    ));
                }
            }
            self.runner.step_fluid_n(&mut grid, &mut kw, sk_cfg, sk_sea, 1)?;
            let wr = self.runner.eval_forces(&grid, sk_cfg)?;
            let fx_half = wr._2._1.x as f64;
            let fz_half = wr._2._1.z as f64;
            let my_half = wr._2._2.y as f64;
            if ![fx_half, fz_half, my_half].into_iter().all(f64::is_finite) {
                return Err(format!("non-finite seakeeping wrench at step {}", step + 1));
            }

            let t_next = ((step + 1) as f64) * p.dt;
            let ramp = if p.ramp_steps > 0 && (step + 1) < p.ramp_steps {
                0.5 * (1.0 - (PI * ((step + 1) as f64) / (p.ramp_steps as f64)).cos())
            } else {
                1.0
            };

            let is_free = p.free_step.is_some_and(|fs| step >= fs);
            let (foil_fz_full, foil_d_full) = step_hb_foil_2dof(
                &mut dof,
                &mut lag,
                &self.foil_tbl,
                fx_half,
                fz_half,
                my_half,
                &HbFoil2DofParams {
                    dt: p.dt,
                    t_next,
                    ramp,
                    is_free,
                    dof_mask: p.dof_mask,
                    u_inf: p.u_inf,
                    w_amp_target: p.w_amp_target,
                    w_kx: p.w_kx,
                    w_om0: p.w_om0,
                    omega_e: p.omega_e,
                    water_depth: self.water_depth,
                    rho_scale: self.rho_scale,
                    mass_half: self.mass_half,
                    i55_half: p.i55_half,
                    fz_tare: p.fz_tare,
                    my_ext_half: p.my_ext_half,
                    gamma_r,
                    foil_scale: p.foil_scale,
                    foil_x_rel: p.foil_x_rel,
                    foil_z_rel: p.foil_z_rel,
                    foil_am_half: p.foil_am_half,
                    foil_chord: p.foil_chord,
                },
            )?;

            cur_amp = p.w_amp_target * ramp;
            cur_phase = p.omega_e * t_next;
            if ![
                dof.z_cg,
                dof.pitch,
                dof.vz,
                dof.wy,
                dof.az_eff,
                dof.ay_eff,
                foil_fz_full,
                foil_d_full,
            ]
            .into_iter()
            .all(f64::is_finite)
            {
                return Err(format!("non-finite seakeeping kinematics at step {}", step + 1));
            }
            rows.push(HbSkRow {
                t: t_next,
                heave_m: dof.z_cg - dof.z_cg0,
                pitch_deg: dof.pitch.to_degrees(),
                az: dof.az_eff,
                ay_deg: dof.ay_eff.to_degrees(),
                fx_half,
                fz_half,
                my_half,
                foil_fz_full,
                foil_d_full,
            });
        }

        let wall_s = t0.elapsed().as_secs_f64().max(1.0e-6);
        let ms_per_step = wall_s * 1.0e3 / (p.steps.max(1) as f64);
        let mcups = ((n_cells as f64) * (p.steps as f64)) / (wall_s * 1.0e6);
        Ok(HbSkTrace {
            rows,
            clamp_hits: dof.clamp_hits,
            wall_s,
            ms_per_step,
            mcups,
        })
    }
}

fn extract_wave_cycle_metrics(
    rows: &[HbSkRow],
    t_e: f64,
    n_cyc: usize,
) -> Result<(Vec<usize>, f64, f64, f64), String> {
    if rows.is_empty() || !t_e.is_finite() || t_e <= 0.0 || n_cyc == 0 {
        return Err("invalid inputs to extract_wave_cycle_metrics".to_string());
    }
    if rows.iter().any(|r| !r.t.is_finite()) {
        return Err("non-finite timestamp in extract_wave_cycle_metrics".to_string());
    }
    let t_last = rows.last().unwrap().t;
    let t_start = t_last - (n_cyc as f64) * t_e;
    let mask_idx: Vec<usize> = rows
        .iter()
        .enumerate()
        .filter_map(|(i, r)| (r.t >= t_start).then_some(i))
        .collect();
    if mask_idx.is_empty() {
        return Err("empty wave window in extract_wave_cycle_metrics".to_string());
    }
    let mut h_p2ps = Vec::with_capacity(n_cyc);
    let mut p_p2ps = Vec::with_capacity(n_cyc);
    for k in 0..n_cyc {
        let t0 = t_start + (k as f64) * t_e;
        let t1 = t_start + ((k + 1) as f64) * t_e;
        let mut h_min = f64::INFINITY;
        let mut h_max = f64::NEG_INFINITY;
        let mut p_min = f64::INFINITY;
        let mut p_max = f64::NEG_INFINITY;
        let mut cnt = 0usize;
        for r in rows {
            if r.t >= t0 && r.t < t1 {
                let z_mm = r.heave_m * 1.0e3;
                h_min = min_or_nan(h_min, z_mm);
                h_max = max_or_nan(h_max, z_mm);
                p_min = min_or_nan(p_min, r.pitch_deg);
                p_max = max_or_nan(p_max, r.pitch_deg);
                cnt += 1;
            }
        }
        if cnt == 0 {
            return Err(format!("empty cycle {k} in extract_wave_cycle_metrics"));
        }
        h_p2ps.push(h_max - h_min);
        p_p2ps.push(p_max - p_min);
    }
    let p_vals: Vec<f64> = mask_idx.iter().map(|&i| rows[i].pitch_deg).collect();
    Ok((
        mask_idx,
        mean_finite(&h_p2ps),
        mean_finite(&p_p2ps),
        mean_finite(&p_vals),
    ))
}

fn run_seakeeping(
    ctx: &mut HbSkContext,
    hb: &Value,
    bounds: &Value,
) -> Result<(Vec<CheckLine>, Value), String> {
    let u = 6.0_f64;
    let dt = ctx.dt;
    let g = ctx.g;
    let rho_scale = ctx.rho_scale;
    let vcg = ctx.vcg;
    let i55_half = ctx.i55_half;
    let fz_rest = ctx.fz_rest;
    let my_rest = ctx.my_rest;

    let tank_calm = ctx.build_tank(0.0, 0.7, 2.6, u);
    let free_arr = hb["calm_water_openfoam"]["bare_hull_free_2dof"]
        .as_array()
        .ok_or("missing calm_water_openfoam.bare_hull_free_2dof")?;
    if free_arr.len() < 3 {
        return Err("bare_hull_free_2dof needs >= 3 entries".to_string());
    }
    let of_free = &free_arr[0];
    let of_fwd = &free_arr[2];

    let brick_lcb = ctx.brick_lcb.clone();
    let tr_cfree = ctx.run_case(&HbSkCaseParams {
        init_cells: &tank_calm,
        brick: &brick_lcb,
        steps: 800,
        dt,
        u_inf: u,
        w_amp_target: 0.0,
        w_kx: 0.7,
        w_om0: 2.6,
        omega_e: 0.0,
        dof_mask: 20,
        i55_half,
        fz_tare: fz_rest,
        my_ext_half: -my_rest,
        ramp_steps: 0,
        free_step: Some(20),
        foil_scale: 0.0,
        foil_x_rel: 0.0,
        foil_z_rel: 0.0,
        foil_am_half: 28.7,
        foil_chord: 0.20,
    })?;
    let tail_cfree = &tr_cfree.rows[tr_cfree.rows.len() - 200..];
    let p_cfree = mean_finite(&tail_cfree.iter().map(|r| r.pitch_deg).collect::<Vec<_>>());
    let h_cfree = mean_finite(&tail_cfree.iter().map(|r| r.heave_m * 1.0e3).collect::<Vec<_>>());

    let lcg_fwd = req_f64(of_fwd, "lcg_m")?;
    let brick_fwd = shift_brick_origin(&ctx.brick_raw, -lcg_fwd, 0.0, -vcg);
    let thrust_fwd = of_fwd.get("thrust_full_N").and_then(Value::as_f64).unwrap_or(400.0);
    let rudder_fwd = of_fwd.get("rudder_drag_full_N").and_then(Value::as_f64).unwrap_or(15.0);
    let my_t400_half =
        0.5 * (thrust_fwd * (vcg - (-0.40)) - rudder_fwd * (vcg - (-0.15))) * rho_scale;
    let tr_cfwd = ctx.run_case(&HbSkCaseParams {
        init_cells: &tank_calm,
        brick: &brick_fwd,
        steps: 800,
        dt,
        u_inf: u,
        w_amp_target: 0.0,
        w_kx: 0.7,
        w_om0: 2.6,
        omega_e: 0.0,
        dof_mask: 20,
        i55_half,
        fz_tare: fz_rest,
        my_ext_half: my_t400_half - my_rest,
        ramp_steps: 0,
        free_step: Some(20),
        foil_scale: 0.0,
        foil_x_rel: 0.0,
        foil_z_rel: 0.0,
        foil_am_half: 28.7,
        foil_chord: 0.20,
    })?;
    let tail_cfwd = &tr_cfwd.rows[tr_cfwd.rows.len() - 200..];
    let p_cfwd = mean_finite(&tail_cfwd.iter().map(|r| r.pitch_deg).collect::<Vec<_>>());
    let h_cfwd = mean_finite(&tail_cfwd.iter().map(|r| r.heave_m * 1.0e3).collect::<Vec<_>>());
    let fx_calm_full =
        mean_finite(&tail_cfwd.iter().map(|r| r.fx_half).collect::<Vec<_>>()) * 2.0 / rho_scale;

    // Regular head waves (H = 0.36 m, T = 2.4 s, U = 6.0 m/s)
    let wc = &hb["head_waves_openfoam"]["wave_condition"];
    let w_amp = req_f64(wc, "amplitude_A_m")?;
    let w_k = 2.0 * PI / req_f64(wc, "wavelength_m")?;
    let w_om0 = (g * w_k * (w_k * ctx.water_depth).tanh()).sqrt();
    let w_ome = w_om0 + w_k * u;
    let t_e = 2.0 * PI / w_ome;
    let tank_wv = ctx.build_tank(w_amp, w_k, w_om0, u);

    let wave_stats = |tr: &HbSkTrace| -> Result<Value, String> {
        let (m, h_p2p, p_p2p, p_mean) = extract_wave_cycle_metrics(&tr.rows, t_e, 4)?;
        let az_g: Vec<f64> = m.iter().map(|&i| tr.rows[i].az / g).collect();
        let fx_full: Vec<f64> = m.iter().map(|&i| tr.rows[i].fx_half * 2.0 / rho_scale).collect();
        let az_rms = rms_finite(&az_g);
        let az_peak = az_g.iter().fold(0.0_f64, |acc, &v| max_or_nan(acc, v.abs()));
        let fx_mean = mean_finite(&fx_full);
        Ok(json!({
            "heave_p2p_mm": h_p2p,
            "heave_rao": h_p2p / (2000.0 * w_amp),
            "pitch_p2p_deg": p_p2p,
            "pitch_rao_slope": (0.5 * p_p2p).to_radians() / (w_k * w_amp),
            "pitch_mean_deg": p_mean,
            "com_az_rms_g": az_rms,
            "com_az_peak_g": az_peak,
            "Fx_hull_mean_N": fx_mean,
            "added_res_N": fx_mean - fx_calm_full,
            "clamp_hits": tr.clamp_hits,
            "ms_per_step": tr.ms_per_step,
            "mcups": tr.mcups,
            "wall_s": tr.wall_s,
        }))
    };

    let tr_wbare = ctx.run_case(&HbSkCaseParams {
        init_cells: &tank_wv,
        brick: &brick_fwd,
        steps: 1600,
        dt,
        u_inf: u,
        w_amp_target: w_amp,
        w_kx: w_k,
        w_om0,
        omega_e: w_ome,
        dof_mask: 20,
        i55_half,
        fz_tare: fz_rest,
        my_ext_half: my_t400_half - my_rest,
        ramp_steps: 200,
        free_step: Some(10),
        foil_scale: 0.0,
        foil_x_rel: 0.0,
        foil_z_rel: 0.0,
        foil_am_half: 28.7,
        foil_chord: 0.20,
    })?;
    let st_bare = wave_stats(&tr_wbare)?;

    let of_foil = &hb["head_waves_openfoam"]["foil_stabilized_fine_2dof"];
    let lcg_foil = req_f64(of_foil, "lcg_m")?;
    let brick_foil = shift_brick_origin(&ctx.brick_raw, -lcg_foil, 0.0, -vcg);
    let tr_wfoil = ctx.run_case(&HbSkCaseParams {
        init_cells: &tank_wv,
        brick: &brick_foil,
        steps: 1600,
        dt,
        u_inf: u,
        w_amp_target: w_amp,
        w_kx: w_k,
        w_om0,
        omega_e: w_ome,
        dof_mask: 20,
        i55_half,
        fz_tare: fz_rest,
        my_ext_half: my_t400_half - my_rest,
        ramp_steps: 200,
        free_step: Some(10),
        foil_scale: 1.0,
        foil_x_rel: 4.797 - lcg_foil,
        foil_z_rel: -0.79 - vcg,
        foil_am_half: 28.7,
        foil_chord: 0.20,
    })?;
    let st_foil = wave_stats(&tr_wfoil)?;

    let of_bare = &hb["head_waves_openfoam"]["bare_hull_2dof"];
    let of_bare_az = req_f64(&of_bare["window_C_3cycles_8.40_11.17s"], "com_az_rms_g")?;
    let of_foil_az = 0.48_f64;

    let b = &bounds["seakeeping"];
    let err_cfree = p_cfree - req_f64(of_free, "pitch_deg")?;
    let of_h_rao = req_f64(of_bare, "heave_rao")?;
    let of_p_rao = req_f64(of_bare, "pitch_rao_slope")?;
    let of_ar = req_f64(of_bare, "added_resistance_hull_N")?;
    let rel_h_bare = (req_f64(&st_bare, "heave_rao")? - of_h_rao) / of_h_rao;
    let rel_p_bare = (req_f64(&st_bare, "pitch_rao_slope")? - of_p_rao) / of_p_rao;
    let rel_az_bare = (req_f64(&st_bare, "com_az_rms_g")? - of_bare_az) / of_bare_az;
    let rel_aw_bare = (req_f64(&st_bare, "added_res_N")? - of_ar) / of_ar;
    let pitch_red =
        1.0 - req_f64(&st_foil, "pitch_p2p_deg")? / req_f64(&st_bare, "pitch_p2p_deg")?.max(1.0e-6);
    let err_pm_foil = req_f64(&st_foil, "pitch_mean_deg")? - req_f64(of_foil, "pitch_mean_deg")?;
    let rel_az_foil = (req_f64(&st_foil, "com_az_rms_g")? - of_foil_az) / of_foil_az;

    let ok_calm = err_cfree.is_finite()
        && err_cfree.abs() <= b.get("calm_w6_free_pitch_err_deg_max").and_then(Value::as_f64).unwrap_or(0.60)
        && tr_cfree.clamp_hits == 0
        && tr_cfwd.clamp_hits == 0;
    let ok_bare = tr_wbare.clamp_hits == 0
        && [rel_h_bare, rel_p_bare, rel_az_bare, rel_aw_bare]
            .into_iter()
            .all(f64::is_finite)
        && rel_h_bare.abs() <= b.get("bare_heave_rao_rel_max").and_then(Value::as_f64).unwrap_or(0.15)
        && rel_p_bare.abs() <= b.get("bare_pitch_rao_rel_max").and_then(Value::as_f64).unwrap_or(0.15)
        && rel_az_bare.abs() <= b.get("bare_com_az_rms_rel_max").and_then(Value::as_f64).unwrap_or(0.15)
        && rel_aw_bare.abs() <= b.get("bare_added_res_rel_max").and_then(Value::as_f64).unwrap_or(0.25);
    let ok_foil = tr_wfoil.clamp_hits == 0
        && [pitch_red, err_pm_foil, rel_az_foil]
            .into_iter()
            .all(f64::is_finite)
        && pitch_red >= b.get("foil_pitch_reduction_min").and_then(Value::as_f64).unwrap_or(0.50)
        && err_pm_foil.abs() <= b.get("foil_pitch_mean_err_deg_max").and_then(Value::as_f64).unwrap_or(0.40)
        && rel_az_foil.abs() <= b.get("foil_com_az_rms_rel_max").and_then(Value::as_f64).unwrap_or(0.20);

    let checks = vec![
        CheckLine::check(
            ok_calm,
            format!(
                "HB-7a Calm 2-DOF: w6_free pitch={p_cfree:+.2} deg (OF {:+.2}), w6_fwd_T400 pitch={p_cfwd:+.2} deg",
                req_f64(of_free, "pitch_deg")?,
            ),
        ),
        CheckLine::check(
            ok_bare,
            format!(
                "HB-7b Bare head waves: heave_rao={:.3} ({:+.1}%), pitch_rao={:.3} ({:+.1}%), az_rms={:.3}g ({:+.1}%), dFx={:+.1}N ({:+.1}%)",
                req_f64(&st_bare, "heave_rao")?,
                rel_h_bare * 100.0,
                req_f64(&st_bare, "pitch_rao_slope")?,
                rel_p_bare * 100.0,
                req_f64(&st_bare, "com_az_rms_g")?,
                rel_az_bare * 100.0,
                req_f64(&st_bare, "added_res_N")?,
                rel_aw_bare * 100.0,
            ),
        ),
        CheckLine::check(
            ok_foil,
            format!(
                "HB-7c Foil head waves: pitch_red={:.1}%, mean={:+.2} deg, az_rms={:.3}g ({:+.1}%)",
                pitch_red * 100.0,
                req_f64(&st_foil, "pitch_mean_deg")?,
                req_f64(&st_foil, "com_az_rms_g")?,
                rel_az_foil * 100.0,
            ),
        ),
    ];

    let val = json!({
        "dims": ctx.dims,
        "dx_m": ctx.dx,
        "dt_s": dt,
        "T_e_s": t_e,
        "calm_2dof": {
            "w6_free_pitch_deg": p_cfree,
            "w6_free_heave_mm": h_cfree,
            "w6_fwd_T400_pitch_deg": p_cfwd,
            "w6_fwd_T400_heave_mm": h_cfwd,
            "w6_fwd_T400_Fx_full_N": fx_calm_full,
        },
        "bare_hull_waves": st_bare,
        "foil_waves": st_foil,
        "pitch_reduction_frac": pitch_red,
    });
    Ok((checks, val))
}

fn run_parametric(
    ctx: &mut HbSkContext,
    hb: &Value,
    bounds: &Value,
) -> Result<(Vec<CheckLine>, Value), String> {
    let g = ctx.g;
    let rho_scale = ctx.rho_scale;
    let vcg = ctx.vcg;
    let mass_half = ctx.mass_half;
    let i55_base_half = ctx.i55_half;
    let fz_rest = ctx.fz_rest;
    let my_rest = ctx.my_rest;

    let b = &bounds["parametric"];
    let calm_pitch_lim = b.get("calm_x125_pitch_err_deg_max").and_then(Value::as_f64).unwrap_or(0.15);
    let slope_rel_lim = b.get("calm_x125_slope_rel_max").and_then(Value::as_f64).unwrap_or(0.20);
    let pax_rms_lim = b.get("wave_pax_az_rms_abs_max_g").and_then(Value::as_f64).unwrap_or(0.10);
    let foil_up_lim = b.get("wave_foil_up_peak_rel_max").and_then(Value::as_f64).unwrap_or(0.20);
    let u10_heave_min = b.get("u10_reduces_heave_frac_min").and_then(Value::as_f64).unwrap_or(0.50);

    let mut checks = Vec::new();

    // 8a. Calm-water foil LCG sweep (6 cases)
    let tank_c6 = ctx.build_tank(0.0, 0.7, 2.6, 6.0);
    let tank_c10 = ctx.build_tank(0.0, 0.7, 2.6, 10.0);
    let calm_targets = [
        "calm_c_l295",
        "calm_c_l300",
        "calm_c_l305",
        "calm_f_l2977_T225",
        "calm_foil_x100_U10",
        "calm_foil_x100_U10_l05",
    ];
    let calm_arr = hb["calm_water_openfoam"]["hull_plus_point_force_foil_2dof"]
        .as_array()
        .ok_or("missing calm_water_openfoam.hull_plus_point_force_foil_2dof")?;
    let mut calm_res = Map::new();
    let mut calm_wall_s = 0.0_f64;
    let mut calm_pitches: BTreeMap<String, (f64, f64)> = BTreeMap::new();

    for c in calm_arr {
        let cname = req_str(c, "case")?;
        if !calm_targets.contains(&cname) {
            continue;
        }
        let u_c = req_f64(c, "U_m_s")?;
        let lcg_c = req_f64(c, "lcg_m")?;
        let fscale_base = req_f64(c, "foil_scale")?;
        let fscale = fscale_base * (u_c / 6.0).powi(2);
        let fx_rel = req_f64(c, "foil_qc_x_m")? - lcg_c;
        let fz_rel = -1.20 - vcg;
        let my_ext = 0.5 * req_f64(c, "thrust_net_full_N")? * 0.4774 * rho_scale - my_rest;
        let brick_c = shift_brick_origin(&ctx.brick_raw, -lcg_c, 0.0, -vcg);
        let (tank_ref, dt_c, steps_c) = if u_c < 8.0 {
            (&tank_c6, 0.005, 800usize)
        } else {
            (&tank_c10, 0.0035, 1000usize)
        };
        let tr = ctx.run_case(&HbSkCaseParams {
            init_cells: tank_ref,
            brick: &brick_c,
            steps: steps_c,
            dt: dt_c,
            u_inf: u_c,
            w_amp_target: 0.0,
            w_kx: 0.7,
            w_om0: 2.6,
            omega_e: 0.0,
            dof_mask: 20,
            i55_half: i55_base_half,
            fz_tare: fz_rest,
            my_ext_half: my_ext,
            ramp_steps: 0,
            free_step: Some(20),
            foil_scale: fscale,
            foil_x_rel: fx_rel,
            foil_z_rel: fz_rel,
            foil_am_half: 28.7 * fscale_base.powf(1.5),
            foil_chord: 0.20 * fscale_base.sqrt(),
        })?;
        let tail = &tr.rows[tr.rows.len() - 200..];
        let p_m = mean_finite(&tail.iter().map(|r| r.pitch_deg).collect::<Vec<_>>());
        let h_m = mean_finite(&tail.iter().map(|r| r.heave_m * 1.0e3).collect::<Vec<_>>());
        let fl_m = mean_finite(&tail.iter().map(|r| r.foil_fz_full).collect::<Vec<_>>());
        calm_wall_s += tr.wall_s;
        let of_p = req_f64(c, "pitch_deg")?;
        let p_err = p_m - of_p;
        let lim = if u_c < 8.0 { calm_pitch_lim } else { 0.60 };
        let ok = tr.clamp_hits == 0 && p_err.is_finite() && p_err.abs() <= lim;
        checks.push(CheckLine::check(
            ok,
            format!(
                "HB-8a calm {cname}: pitch={p_m:+.3} deg (OF {of_p:+.3}, err={p_err:+.3}), foil_L={fl_m:.0} N"
            ),
        ));
        calm_pitches.insert(cname.to_string(), (p_m, of_p));
        calm_res.insert(
            cname.to_string(),
            json!({
                "U_m_s": u_c,
                "lcg_m": lcg_c,
                "pitch_deg": p_m,
                "of_pitch_deg": of_p,
                "pitch_err_deg": p_err,
                "heave_mm": h_m,
                "of_heave_mm": req_f64(c, "heave_mm")?,
                "foil_lift_N": fl_m,
                "of_foil_lift_N": req_f64(c, "foil_lift_N")?,
                "wall_s": tr.wall_s,
                "mcups": tr.mcups,
                "clamp_hits": tr.clamp_hits,
            }),
        );
    }

    let (p305, of305) = *calm_pitches
        .get("calm_c_l305")
        .ok_or("missing calm_c_l305 in HB-8a")?;
    let (p295, of295) = *calm_pitches
        .get("calm_c_l295")
        .ok_or("missing calm_c_l295 in HB-8a")?;
    let slope_lam = (p305 - p295) / 0.10;
    let slope_of = (of305 - of295) / 0.10;
    let slope_rel = (slope_lam - slope_of) / slope_of;
    let slope_ok = slope_rel.is_finite() && slope_rel.abs() <= slope_rel_lim;
    checks.push(CheckLine::check(
        slope_ok,
        format!(
            "HB-8a x1.25 trim slope: {slope_lam:.2} deg/m vs OF {slope_of:.2} deg/m ({:+.1}%)",
            slope_rel * 100.0
        ),
    ));

    // 8b. All 8 parametric head-wave runs
    let wc = &hb["head_waves_openfoam"]["wave_condition"];
    let w_amp = req_f64(wc, "amplitude_A_m")?;
    let w_k = 2.0 * PI / req_f64(wc, "wavelength_m")?;
    let w_om0 = (g * w_k * (w_k * ctx.water_depth).tanh()).sqrt();
    let tank_w6 = ctx.build_tank(w_amp, w_k, w_om0, 6.0);
    let tank_w10 = ctx.build_tank(w_amp, w_k, w_om0, 10.0);

    let wave_arr = hb["head_waves_openfoam"]["parametric_design_matrix_coarse"]
        .as_array()
        .ok_or("missing parametric_design_matrix_coarse")?;
    let mut wave_res = Map::new();
    let mut wave_wall_s = 0.0_f64;
    let mut wave_metrics: BTreeMap<String, (f64, f64, f64)> = BTreeMap::new(); // (aft_rms, pitch_p2p, heave_p2p)

    for c in wave_arr {
        let cname = req_str(c, "case")?;
        let u_c = req_f64(c, "U_m_s")?;
        let lcg_c = req_f64(c, "lcg_m")?;
        let kyy_c = req_f64(c, "pitch_gyradius_m")?;
        let i55_h = mass_half * kyy_c * kyy_c;
        let fscale_base = if cname.contains("x075") {
            0.75
        } else if cname.contains("x125") {
            1.25
        } else {
            1.0
        };
        let fscale = fscale_base * (u_c / 6.0).powi(2);
        let foil_qc_x = req_f64(c, "foil_qc_x_m")?;
        let fx_rel = foil_qc_x - lcg_c;
        let fz_rel = -1.20 - vcg;
        let my_ext = 0.5 * req_f64(c, "thrust_net_full_N")? * 0.4774 * rho_scale - my_rest;
        let w_ome = w_om0 + w_k * u_c;
        let t_e = 2.0 * PI / w_ome;
        let brick_c = shift_brick_origin(&ctx.brick_raw, -lcg_c, 0.0, -vcg);
        let (tank_ref, dt_w, steps_w, ramp_w, n_cyc) = if u_c < 8.0 {
            (&tank_w6, 0.005, 1600usize, 200usize, 4usize)
        } else {
            (&tank_w10, 0.0035, 2000usize, 280usize, 7usize)
        };
        let tr = ctx.run_case(&HbSkCaseParams {
            init_cells: tank_ref,
            brick: &brick_c,
            steps: steps_w,
            dt: dt_w,
            u_inf: u_c,
            w_amp_target: w_amp,
            w_kx: w_k,
            w_om0,
            omega_e: w_ome,
            dof_mask: 20,
            i55_half: i55_h,
            fz_tare: fz_rest,
            my_ext_half: my_ext,
            ramp_steps: ramp_w,
            free_step: Some(10),
            foil_scale: fscale,
            foil_x_rel: fx_rel,
            foil_z_rel: fz_rel,
            foil_am_half: 28.7 * fscale_base.powf(1.5),
            foil_chord: 0.20 * fscale_base.sqrt(),
        })?;
        wave_wall_s += tr.wall_s;

        let (m, h_p2p, p_p2p, p_mean) = extract_wave_cycle_metrics(&tr.rows, t_e, n_cyc)?;
        let az_com: Vec<f64> = m.iter().map(|&i| tr.rows[i].az / g).collect();
        let az_fwd: Vec<f64> = m
            .iter()
            .map(|&i| (tr.rows[i].az - (3.67 - lcg_c) * tr.rows[i].ay_deg.to_radians()) / g)
            .collect();
        let az_aft: Vec<f64> = m
            .iter()
            .map(|&i| (tr.rows[i].az - (4.37 - lcg_c) * tr.rows[i].ay_deg.to_radians()) / g)
            .collect();
        let com_rms = rms_finite(&az_com);
        let com_pk = az_com.iter().fold(0.0_f64, |acc, &v| max_or_nan(acc, v.abs()));
        let fwd_rms = rms_finite(&az_fwd);
        let fwd_pk = az_fwd.iter().fold(0.0_f64, |acc, &v| max_or_nan(acc, v.abs()));
        let aft_rms = rms_finite(&az_aft);
        let aft_pk = az_aft.iter().fold(0.0_f64, |acc, &v| max_or_nan(acc, v.abs()));

        let mut f_up = f64::NEG_INFINITY;
        let mut f_dn = f64::INFINITY;
        let mut f_dm = f64::NEG_INFINITY;
        for &i in &m {
            let fz = tr.rows[i].foil_fz_full;
            let fd = tr.rows[i].foil_d_full;
            f_up = max_or_nan(f_up, fz);
            f_dn = min_or_nan(f_dn, fz);
            f_dm = max_or_nan(f_dm, fd);
        }

        let of_com = req_f64(c, "com_az_rms_g")?;
        let of_fwd = req_f64(c, "passenger_fwd_3.67m_az_rms_g")?;
        let of_aft = req_f64(c, "passenger_aft_4.37m_az_rms_g")?;
        let of_fup = req_f64(&c["peak_foil_strut_loads"], "max_up_force_N")?;
        let of_fdn = req_f64(&c["peak_foil_strut_loads"], "max_down_force_N")?;
        let max_az_err = max_or_nan(
            max_or_nan((com_rms - of_com).abs(), (fwd_rms - of_fwd).abs()),
            (aft_rms - of_aft).abs(),
        );
        let rel_fup = (f_up - of_fup) / of_fup;
        let ok = tr.clamp_hits == 0
            && max_az_err.is_finite()
            && rel_fup.is_finite()
            && f_up.is_finite()
            && f_dn.is_finite()
            && f_dm.is_finite()
            && max_az_err <= pax_rms_lim
            && rel_fup.abs() <= foil_up_lim;
        checks.push(CheckLine::check(
            ok,
            format!(
                "HB-8b {cname}: p2p={p_p2p:.2} deg (OF {:.2}), az={com_rms:.2}/{fwd_rms:.2}/{aft_rms:.2}g, foil_up={f_up:.0}N ({:+.1}%)",
                req_f64(c, "pitch_p2p_deg")?,
                rel_fup * 100.0,
            ),
        ));
        wave_metrics.insert(cname.to_string(), (aft_rms, p_p2p, h_p2p));
        wave_res.insert(
            cname.to_string(),
            json!({
                "U_m_s": u_c,
                "lcg_m": lcg_c,
                "foil_qc_x_m": foil_qc_x,
                "k_yy_m": kyy_c,
                "pitch_p2p_deg": p_p2p,
                "of_pitch_p2p_deg": req_f64(c, "pitch_p2p_deg")?,
                "pitch_mean_deg": p_mean,
                "of_pitch_mean_deg": req_f64(c, "pitch_mean_deg")?,
                "heave_p2p_mm": h_p2p,
                "of_heave_p2p_mm": req_f64(c, "heave_p2p_mm")?,
                "com_rms_g": com_rms,
                "com_peak_g": com_pk,
                "fwd_rms_g": fwd_rms,
                "fwd_peak_g": fwd_pk,
                "aft_rms_g": aft_rms,
                "aft_peak_g": aft_pk,
                "of_com_rms_g": of_com,
                "of_fwd_rms_g": of_fwd,
                "of_aft_rms_g": of_aft,
                "foil_up_max_N": f_up,
                "foil_down_min_N": f_dn,
                "foil_drag_max_N": f_dm,
                "of_foil_up_max_N": of_fup,
                "of_foil_down_min_N": of_fdn,
                "wall_s": tr.wall_s,
                "mcups": tr.mcups,
                "clamp_hits": tr.clamp_hits,
            }),
        );
    }

    let (t13_aft, t13_p2p, t13_h2p) = *wave_metrics
        .get("wv_foil_x100_t13")
        .ok_or("missing wv_foil_x100_t13 in HB-8b")?;
    let (k86_aft, k86_p2p, _) = *wave_metrics
        .get("wv_foil_x100_k086")
        .ok_or("missing wv_foil_x100_k086 in HB-8b")?;
    let (_, _, u10_h2p) = *wave_metrics
        .get("wv_foil_x100_U10")
        .ok_or("missing wv_foil_x100_U10 in HB-8b")?;
    let k086_worse = k86_aft > t13_aft && k86_p2p > t13_p2p;
    let u10_heave_red = 1.0 - u10_h2p / t13_h2p.max(1.0e-9);
    let u10_ok = u10_heave_red.is_finite() && u10_heave_red >= u10_heave_min;
    checks.push(CheckLine::check(
        k086_worse && u10_ok,
        format!(
            "HB-8b trends: k_yy=0.86 worsens aft pax ({t13_aft:.2}->{k86_aft:.2}g), 10 m/s heave -{:.0}%",
            u10_heave_red * 100.0,
        ),
    ));

    let val = json!({
        "calm_foil_sweep": calm_res,
        "x125_trim_slope_deg_per_m": slope_lam,
        "of_x125_trim_slope_deg_per_m": slope_of,
        "calm_total_wall_s": calm_wall_s,
        "wave_parametric": wave_res,
        "wave_total_wall_s": wave_wall_s,
    });
    Ok((checks, val))
}

// ============================================================================
// HB-9: Isolated T-Foil + Strut 3D Viscous Polar (`lam_interfoam` & `lam_les`)
// ============================================================================

#[derive(Clone, Copy)]
struct HbFoilPlanform {
    c_root: f64,
    c_tip: f64,
    c_mean: f64,
    half_span: f64,
    base_aoa: f64,
    t_ratio: f64,
    x_t: f64,
    camber: f64,
    x_c: f64,
    c_strut: f64,
    t_strut: f64,
    x_t_strut: f64,
    z_foil: f64,
    strut_le_x: f64,
}

impl HbFoilPlanform {
    fn from_hb_json(hb: &Value) -> Result<Self, String> {
        let pf = &hb["isolated_foil_rans"]["planform"];
        Ok(Self {
            c_root: req_f64(pf, "chord_root_m")?,
            c_tip: req_f64(pf, "chord_tip_m")?,
            c_mean: req_f64(pf, "mean_chord_m")?,
            half_span: 0.5 * req_f64(pf, "span_m")?,
            base_aoa: req_f64(pf, "stl_base_chord_angle_deg")?,
            t_ratio: req_f64(pf, "section_thickness_ratio")?,
            x_t: req_f64(pf, "section_max_thickness_x_c")?,
            camber: req_f64(pf, "section_camber_ratio")?,
            x_c: req_f64(pf, "section_max_camber_x_c")?,
            c_strut: req_f64(pf, "strut_chord_m")?,
            t_strut: req_f64(pf, "strut_thickness_ratio")?,
            x_t_strut: req_f64(pf, "strut_max_thickness_x_c")?,
            z_foil: -req_f64(pf, "strut_height_to_lid_m")?,
            strut_le_x: req_f64(pf, "strut_le_offset_from_foil_qc_m")?,
        })
    }

    fn make_foils(&self, rot_deg: f64, include_strut: bool, z_center: f64) -> Vec<SdfFoil3DSpec> {
        let a = rot_deg + self.base_aoa;
        let main = SdfFoil3DSpec {
            section: H105SectionSpec {
                thickness: self.t_ratio,
                x_thickness: self.x_t,
                camber: self.camber,
                x_camber: self.x_c,
                ..H105SectionSpec::default()
            },
            span_min: 0.0,
            span_max: self.half_span,
            chord_root: self.c_root,
            chord_tip: self.c_tip,
            sweep_tip: 0.25 * (self.c_root - self.c_tip),
            dihedral_tip: 0.0,
            twist_root_deg: a,
            twist_tip_deg: a,
            d_thickness_tip: 0.0,
            d_camber_tip: 0.0,
            tip_radius: 0.008,
            cap_min: false,
            mount_origin: [-0.25 * self.c_root, 0.0, z_center],
            mount_quat: [1.0, 0.0, 0.0, 0.0],
            sym_axis: 1,
            sym_value: 0.0,
            demi_off: 0.0,
            csg_op: 0,
            smooth_k: 0.0,
            active: true,
        };
        if !include_strut {
            return vec![main];
        }
        let strut = SdfFoil3DSpec {
            section: H105SectionSpec {
                thickness: self.t_strut,
                x_thickness: self.x_t_strut,
                camber: 0.0,
                ..H105SectionSpec::default()
            },
            span_min: 0.0,
            span_max: z_center.abs() + 0.0075,
            chord_root: self.c_strut,
            chord_tip: self.c_strut,
            sweep_tip: 0.0,
            dihedral_tip: 0.0,
            twist_root_deg: 0.0,
            twist_tip_deg: 0.0,
            d_thickness_tip: 0.0,
            d_camber_tip: 0.0,
            tip_radius: 0.005,
            cap_min: true,
            mount_origin: [self.strut_le_x, 0.0, z_center],
            mount_quat: euler_zyx_to_quat(0.5 * PI, 0.0, 0.0),
            sym_axis: -1,
            sym_value: 0.0,
            demi_off: 0.0,
            csg_op: 1,
            smooth_k: 0.010,
            active: true,
        };
        vec![main, strut]
    }
}

fn build_hb9_if_base(sgrid: &StretchedGrid3D, dx_if: f64, u_phys: f64) -> Vec<IfSdfSCell> {
    let dims = sgrid.dims();
    let [nx, ny, nz] = dims;
    let sp_in = ((0.064 / dx_if).round() as usize).max(6);
    let sp_out = ((0.128 / dx_if).round() as usize).max(12);
    build_stretched_cells(dims, sgrid, |ix, iy, iz| {
        let sp = if ix < sp_in {
            ((sp_in - ix) as f64 / (sp_in as f64)).powi(2) * 0.65
        } else if ix >= nx - sp_out {
            ((ix - (nx - sp_out) + 1) as f64 / (sp_out as f64)).powi(2) * 0.65
        } else {
            0.0
        };
        let bc = if iy == 0 || iy == ny - 1 || iz == 0 || iz == nz - 1 {
            -1.0
        } else {
            sp
        };
        let fl = if bc > -0.5 { 1.0 } else { 0.0 };
        // Constant gz = -1e-3 keeps alpha = 1.000 everywhere with zero buoyancy gradient.
        make_sdf_cell(
            fl,
            1.0e-5 * fl,
            -1.0e-3,
            bc,
            10.0,
            0.0,
            [u_phys * fl, 0.0, 0.0],
            0.0,
            [1.0, 1.0, 1.0],
        )
    })
}

fn pack_les_state(is_sol: &[bool], u_lat: f64) -> Vec<LesStateCell> {
    let eq_sol = D3Q19Populations::equilibrium(1.0, [0.0, 0.0, 0.0]);
    let eq_fl = D3Q19Populations::equilibrium(1.0, [u_lat, 0.0, 0.0]);
    let c_sol = make_les_state_cell(&eq_sol, [0.0, 0.0, 0.0], 0.0);
    let c_fl = make_les_state_cell(&eq_fl, [u_lat as f32, 0.0, 0.0], 0.0);
    is_sol
        .iter()
        .map(|&sol| if sol { c_sol } else { c_fl })
        .collect()
}

fn make_les_geom_cfg(dims: [usize; 3], grid_origin: [f64; 3], dx_phys: f64) -> LesSdfWakeConfig {
    LesSdfWakeConfig {
        dims,
        grid_origin,
        dx_phys,
        u_lat: 0.08,
        l_ref_m: 0.20,
        reynolds: 1.0e6,
        ref_area_m2: 0.1,
        pose: SdfPoseSpec::default(),
        sgs: LesSgsModel::Vreman,
        sigma_hrr: 0.98,
        sponge_in_cells: 8,
        sponge_out_cells: 14,
        sponge_rate: 0.12,
        steps: 1,
        diag_every: 1,
    }
}

fn run_foil_polar(
    rt: &Runtime,
    hb: &Value,
    bounds: &Value,
    foil_res: &str,
    z_shift_cells: f64,
) -> Result<(Vec<CheckLine>, Value), String> {
    let iso = &hb["isolated_foil_rans"];
    let u_phys = req_f64(iso, "U_m_s")?;
    let rho_phys = req_f64(iso, "rho_kg_m3")?;
    let nu_phys = req_f64(iso, "nu_m2_s")?;
    let pf = HbFoilPlanform::from_hb_json(hb)?;

    let polar_ref = iso["steady_rans_polar"]
        .as_array()
        .ok_or("missing steady_rans_polar")?;
    if polar_ref.len() < 2 {
        return Err("steady_rans_polar needs >= 2 rotations".to_string());
    }
    let mut rotations = Vec::with_capacity(polar_ref.len());
    let mut of_lifts = Vec::with_capacity(polar_ref.len());
    let mut of_fdrags = Vec::with_capacity(polar_ref.len());
    let mut of_tdrags = Vec::with_capacity(polar_ref.len());
    for r in polar_ref {
        rotations.push(req_f64(r, "rotation_from_cad_deg")?);
        let fl = req_f64(&r["foil"], "lift_N")?;
        let fd = req_f64(&r["foil"], "drag_N")?;
        let sd = req_f64(&r["strut"], "drag_N")?;
        of_lifts.push(fl);
        of_fdrags.push(fd);
        of_tdrags.push(fd + sd);
    }
    let of_slope =
        (of_lifts[of_lifts.len() - 1] - of_lifts[0]) / (rotations[rotations.len() - 1] - rotations[0]);
    let design_idx = rotations
        .iter()
        .enumerate()
        .min_by(|a, b| (a.1 - 0.705).abs().total_cmp(&(b.1 - 0.705).abs()))
        .map(|(i, _)| i)
        .unwrap_or(0);

    let (dx_if, dims_if, ox_if, z_below_cells, n_p_if, dt_if, n_steps_if): (
        f64,
        [usize; 3],
        f64,
        f64,
        usize,
        f64,
        usize,
    ) = match foil_res {
        "8mm" => (0.008, [112, 136, 90], -0.26, 28.0, 48, 0.0005, 360),
        "5mm" => (0.005, [180, 216, 144], -0.26, 45.0, 64, 0.0003125, 576),
        "3.5mm" => (0.0035, [256, 308, 204], -0.26, 64.0, 80, 0.00021875, 820),
        other => return Err(format!("unknown foil_res `{other}`")),
    };
    let [nx, ny, nz] = dims_if;
    let n_if = nx * ny * nz;
    let origin_if = [ox_if, -dx_if, pf.z_foil - (z_below_cells + z_shift_cells) * dx_if];
    let sgrid_if = StretchedGrid3D::uniform(dims_if, origin_if, dx_if);
    let if_dims = pack_if_dims(dims_if);
    let cfg_if = pack_if_cfg(dt_if, dx_if, u_phys, 0.0, 0.78, 0.58);
    let fscale_if = 2.0 * (rho_phys / 1000.0);
    let far_hull = far_away_hull_brick();
    let pose = SdfPoseSpec::default();
    let base_if = build_hb9_if_base(&sgrid_if, dx_if, u_phys);

    let ifoam = InterfoamSolver::new(rt)?;
    let mut mg = MgScratch::alloc(rt, dims_if)?;

    // HB-9a: Single-phase InterFoam LES & SST
    let mut if_rows_by_mode: BTreeMap<&str, Vec<Value>> = BTreeMap::new();
    let mut if_lifts_by_mode: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
    let mut if_drags_by_mode: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
    let mut if_gpu_s_by_mode: BTreeMap<&str, f64> = BTreeMap::new();

    for (mode, turb) in [
        ("les", InterfoamTurbulence::Les),
        ("sst", InterfoamTurbulence::Sst),
    ] {
        let mut rows_m = Vec::with_capacity(rotations.len());
        let mut lifts_m = Vec::with_capacity(rotations.len());
        let mut drags_m = Vec::with_capacity(rotations.len());
        let mut tot_gpu_s = 0.0_f64;
        for (idx, &rot) in rotations.iter().enumerate() {
            let t0 = Instant::now();
            let body = InterfoamBodyKind::Craft {
                brick: Some(far_hull.clone()),
                foils: pf.make_foils(rot, true, pf.z_foil),
            };
            let baked = ifoam.bake_stretched_sdf_geom(&base_if, &sgrid_if, 0.0, &body, &pose)?;
            let mut baked_host = baked.to_vec();
            drop(baked);
            check_if_wall_clearance(
                &baked_host,
                dims_if,
                dx_if,
                &["-y", "lid"],
                3.0,
                "hummingbird foils, strut",
                true,
            )?;
            for sc in &mut baked_host {
                if sc._1._1._2.re <= 0.0 {
                    sc._1._2._1 = ifg::Vec3 { x: 0.0, y: 0.0, z: 0.0 };
                }
            }
            let mut grid = rt.buffer_from_slice(&baked_host).map_err(|e| e.to_string())?;
            drop(baked_host);
            let mut kw: Option<Buffer<ifg::Complex>> = if matches!(turb, InterfoamTurbulence::Sst) {
                Some(rt.alloc_zeroed(n_if).map_err(|e| e.to_string())?)
            } else {
                None
            };
            let t_gpu = Instant::now();
            ifoam.step_stretched_sdf_n(
                &mut grid,
                kw.as_mut(),
                if_dims,
                cfg_if,
                &mut mg,
                turb,
                InterfoamPressureSolver::Mg5,
                InterfoamVofScheme::SinglePhaseFrozen,
                n_steps_if,
            )?;
            let gpu_s = t_gpu.elapsed().as_secs_f64().max(1.0e-6);
            let d = ifoam.read_stretched_forces(&grid, if_dims, cfg_if)?;
            let d_n = d.fx_n * fscale_if;
            let l_n = d.fz_n * fscale_if;
            if !d_n.is_finite() || !l_n.is_finite() {
                return Err(format!("HB-9a {mode} rot={rot} produced non-finite force"));
            }
            let wall_s = t0.elapsed().as_secs_f64();
            let mcups = ((n_if as f64) * (n_steps_if as f64)) / (gpu_s * 1.0e6);
            tot_gpu_s += gpu_s;
            lifts_m.push(l_n);
            drags_m.push(d_n);
            rows_m.push(json!({
                "rotation_deg": rot,
                "lift_N": l_n,
                "drag_N": d_n,
                "of_lift_N": of_lifts[idx],
                "of_total_drag_N": of_tdrags[idx],
                "gpu_s": gpu_s,
                "wall_s": wall_s,
                "mcups": mcups,
            }));
        }
        if_rows_by_mode.insert(mode, rows_m);
        if_lifts_by_mode.insert(mode, lifts_m);
        if_drags_by_mode.insert(mode, drags_m);
        if_gpu_s_by_mode.insert(mode, tot_gpu_s);
    }
    drop(mg);

    // HB-9b: `lam_les` D3Q19 HRR-Vreman + Bouzidi + Spalding Navier-slip diagnostic (dx=6 mm)
    let dx_lbm = 0.006_f64;
    let dims_lbm = [144usize, 336, 96];
    let [lx, ly, lz] = dims_lbm;
    let n_lbm = lx * ly * lz;
    let origin_lbm = [-0.28_f64, -0.5 * (ly as f64) * dx_lbm, -0.5 * (lz as f64) * dx_lbm];
    let re_c = u_phys * pf.c_mean / nu_phys;
    let u_lat = 0.08_f64;
    let nu_lat = u_lat * (pf.c_mean / dx_lbm) / re_c;
    let fscale_lbm = rho_phys * u_phys * u_phys * dx_lbm * dx_lbm / (u_lat * u_lat);

    let mut sponge_vec = vec![0i32; n_lbm];
    for ix in 0..lx {
        if ix < 8 || ix >= lx - 14 {
            for iy in 0..ly {
                for iz in 0..lz {
                    sponge_vec[(ix * ly + iy) * lz + iz] = 2;
                }
            }
        }
    }
    let sponge_buf = rt.buffer_from_slice(&sponge_vec).map_err(|e| e.to_string())?;
    let les = LesSolver::new(rt)?;
    let les_dims_raw = pack_les_dims(dims_lbm);
    let les_ctx = pack_les_ctx(dims_lbm, nu_lat, 0.98, LesSgsModel::Vreman, [u_lat, 0.0, 0.0], 0.12);
    let mut scr_lbm = rt.alloc_zeroed::<LesStateCell>(n_lbm).map_err(|e| e.to_string())?;

    let mut lbm_rows = Vec::with_capacity(rotations.len());
    let mut lbm_lifts = Vec::with_capacity(rotations.len());
    let mut tot_lbm_gpu = 0.0_f64;
    for (idx, &rot) in rotations.iter().enumerate() {
        let body = LesBodyKind::Craft {
            brick: Some(far_hull.clone()),
            foils: pf.make_foils(rot, false, 0.0),
        };
        let lcfg = make_les_geom_cfg(dims_lbm, origin_lbm, dx_lbm);
        let geom_b = les.bake_sdf_geom(&body, &lcfg, &sponge_buf)?;
        let is_sol: Vec<bool> = geom_b.to_vec().iter().map(|g| g._1 == 1).collect();
        let mut st_b = rt
            .buffer_from_slice(&pack_les_state(&is_sol, u_lat))
            .map_err(|e| e.to_string())?;
        let t0 = Instant::now();
        les.step_sdf_n(&mut st_b, &mut scr_lbm, &geom_b, les_ctx, 1400)?;
        let mut fxs = Vec::with_capacity(4);
        let mut fzs = Vec::with_capacity(4);
        for _ in 0..4 {
            les.step_sdf_n(&mut st_b, &mut scr_lbm, &geom_b, les_ctx, 50)?;
            let d = les.read_sdf_diag(&st_b, &geom_b, les_dims_raw, nu_lat)?;
            fxs.push(d.force[0] * fscale_lbm);
            fzs.push(d.force[2] * fscale_lbm);
        }
        let gpu_s = t0.elapsed().as_secs_f64().max(1.0e-6);
        let l_l = mean_finite(&fzs);
        let d_l = mean_finite(&fxs);
        if !l_l.is_finite() || !d_l.is_finite() {
            return Err(format!("HB-9b LBM rot={rot} produced non-finite force"));
        }
        let mlups = (1600.0 * (n_lbm as f64)) / (gpu_s * 1.0e6);
        tot_lbm_gpu += gpu_s;
        lbm_lifts.push(l_l);
        lbm_rows.push(json!({
            "rotation_deg": rot,
            "lift_N": l_l,
            "drag_N": d_l,
            "of_lift_N": of_lifts[idx],
            "of_foil_drag_N": of_fdrags[idx],
            "gpu_s": gpu_s,
            "mlups": mlups,
        }));
    }

    // Shift-invariant hard gates
    let b = &bounds["foil_polar"];
    let les_lifts = &if_lifts_by_mode["les"];
    let sst_lifts = &if_lifts_by_mode["sst"];
    let les_drags = &if_drags_by_mode["les"];
    let sst_drags = &if_drags_by_mode["sst"];
    let n_rot = rotations.len();
    let d_rot = rotations[n_rot - 1] - rotations[0];
    if !d_rot.is_finite() || d_rot.abs() <= 1.0e-12 {
        return Err(format!("HB-9 degenerate rotation span d_rot={d_rot}"));
    }
    if design_idx == 0 || design_idx + 1 >= n_rot {
        return Err(format!(
            "HB-9 design rotation index {design_idx} must be strictly interior to 0..{n_rot}"
        ));
    }
    let d_lo = rotations[design_idx] - rotations[0];
    let d_hi = rotations[n_rot - 1] - rotations[design_idx];
    if !d_lo.is_finite() || d_lo.abs() <= 1.0e-12 || !d_hi.is_finite() || d_hi.abs() <= 1.0e-12 {
        return Err(format!("HB-9 degenerate sub-interval rotation spans (d_lo={d_lo}, d_hi={d_hi})"));
    }
    let rel_les_des = (les_lifts[design_idx] - of_lifts[design_idx]) / of_lifts[design_idx];
    let rel_sst_des = (sst_lifts[design_idx] - of_lifts[design_idx]) / of_lifts[design_idx];
    let slope_les = (les_lifts[n_rot - 1] - les_lifts[0]) / d_rot;
    let slope_sst = (sst_lifts[n_rot - 1] - sst_lifts[0]) / d_rot;
    let slope_les_lo = (les_lifts[design_idx] - les_lifts[0]) / d_lo;
    let slope_les_hi = (les_lifts[n_rot - 1] - les_lifts[design_idx]) / d_hi;
    let slope_lbm = (lbm_lifts[n_rot - 1] - lbm_lifts[0]) / d_rot;
    let mono_les = les_lifts.windows(2).all(|w| w[0] < w[1]);
    let mono_sst = sst_lifts.windows(2).all(|w| w[0] < w[1]);
    let min_d_les_ok = les_drags
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        == Some(design_idx);
    let min_d_sst_ok = sst_drags
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        == Some(design_idx);

    let s_min = b.get("lift_slope_min_N_per_deg").and_then(Value::as_f64).unwrap_or(340.0);
    let s_max = b.get("lift_slope_max_N_per_deg").and_then(Value::as_f64).unwrap_or(550.0);
    let lbm_s_min = b.get("lbm_les_slope_min_N_per_deg").and_then(Value::as_f64).unwrap_or(70.0);
    let sign_ok = les_lifts[0] < 0.0
        && les_lifts[n_rot - 1] > 0.0
        && sst_lifts[0] < 0.0
        && sst_lifts[n_rot - 1] > 0.0;
    let slope_ok = [slope_les, slope_sst, slope_les_lo, slope_les_hi]
        .into_iter()
        .all(f64::is_finite)
        && (s_min..=s_max).contains(&slope_les)
        && (s_min..=s_max).contains(&slope_sst);
    let lbm_ok = slope_lbm.is_finite() && slope_lbm >= lbm_s_min;

    let mut known_limitations = Vec::new();
    let des_les_lim = b.get("design_lift_les_rel_max").and_then(Value::as_f64).unwrap_or(0.15);
    let des_sst_lim = b.get("design_lift_sa_rel_max").and_then(Value::as_f64).unwrap_or(0.15);
    known_limitations.push(format!(
        "HB-9a ({foil_res}, z_shift={z_shift_cells:+.2} dx) single-offset +0.705 deg design lift is ungated (LES={:+.1} N [{:+.1}%], SST={:+.1} N [{:+.1}%] vs OF {:+.1} N, target +/-{:.0}%/{:.0}%)",
        les_lifts[design_idx],
        rel_les_des * 100.0,
        sst_lifts[design_idx],
        rel_sst_des * 100.0,
        of_lifts[design_idx],
        des_les_lim * 100.0,
        des_sst_lim * 100.0,
    ));
    if !(mono_les && mono_sst) {
        known_limitations.push(format!(
            "HB-9a ({foil_res}) full 5-angle monotonicity broken (alignment-sensitive): LES={}, SST={}",
            py_bool(mono_les),
            py_bool(mono_sst),
        ));
    }
    if !(min_d_les_ok && min_d_sst_ok) {
        known_limitations.push(format!(
            "HB-9a ({foil_res}) drag bucket min not at +0.705 deg (alignment-sensitive): LES={}, SST={}",
            py_bool(min_d_les_ok),
            py_bool(min_d_sst_ok),
        ));
    }
    if les_drags[design_idx] > b.get("design_drag_les_max_N").and_then(Value::as_f64).unwrap_or(180.0)
        || sst_drags[design_idx] > b.get("design_drag_sa_max_N").and_then(Value::as_f64).unwrap_or(200.0)
    {
        known_limitations.push(format!(
            "HB-9a ({foil_res}) single-offset +0.705 deg drag above nominal target: LES={:.1} N, SST={:.1} N",
            les_drags[design_idx], sst_drags[design_idx]
        ));
    }

    let checks = vec![
        CheckLine::check(
            sign_ok && slope_ok,
            format!(
                "HB-9a InterFoam T-foil polar ({foil_res}): LES slope={slope_les:.1} N/deg ({:.1}%), SST slope={slope_sst:.1} N/deg ({:.1}%)",
                slope_les / of_slope * 100.0,
                slope_sst / of_slope * 100.0,
            ),
        ),
        CheckLine::check(
            lbm_ok,
            format!(
                "HB-9b LBM Vreman-LES diagnostic (6mm, {tot_lbm_gpu:.1}s): slope={slope_lbm:.1} N/deg (>={lbm_s_min:.0})"
            ),
        ),
    ];

    let val = json!({
        "foil_res": foil_res,
        "z_shift_cells": z_shift_cells,
        "domain_m": [
            round_dp((nx as f64) * dx_if, 3),
            round_dp(((ny - 1) as f64) * dx_if, 3),
            round_dp((nz as f64) * dx_if, 3),
        ],
        "of_lift_slope_N_per_deg": of_slope,
        "known_limitations": known_limitations,
        "interfoam_sdf_les": {
            "grid": dims_if,
            "dx_m": dx_if,
            "poisson_sweeps": n_p_if,
            "steps": n_steps_if,
            "lift_slope_N_per_deg": slope_les,
            "lift_slope_lo_N_per_deg": slope_les_lo,
            "lift_slope_hi_N_per_deg": slope_les_hi,
            "design_lift_rel_err": rel_les_des,
            "mono_5angle": mono_les,
            "drag_bucket_min_ok": min_d_les_ok,
            "total_gpu_s": if_gpu_s_by_mode["les"],
            "polar": if_rows_by_mode["les"],
        },
        "interfoam_sdf_sst": {
            "grid": dims_if,
            "dx_m": dx_if,
            "poisson_sweeps": n_p_if,
            "steps": n_steps_if,
            "lift_slope_N_per_deg": slope_sst,
            "design_lift_rel_err": rel_sst_des,
            "mono_5angle": mono_sst,
            "drag_bucket_min_ok": min_d_sst_ok,
            "total_gpu_s": if_gpu_s_by_mode["sst"],
            "polar": if_rows_by_mode["sst"],
        },
        "lbm_vreman_les_diag": {
            "grid": dims_lbm,
            "dx_m": dx_lbm,
            "steps": 1600,
            "lift_slope_N_per_deg": slope_lbm,
            "total_gpu_s": tot_lbm_gpu,
            "polar": lbm_rows,
        },
    });
    Ok((checks, val))
}

// ============================================================================
// Runtime Selection & Public Entry Points (`run_smoke` & `run`)
// ============================================================================

fn select_runtime(opts: &ValidateOptions) -> Result<Runtime, String> {
    let want = if opts.bench_gpu {
        Backend::Auto
    } else {
        opts.backend
    };
    Runtime::new(want).map_err(|e| e.to_string())
}

/// Fast CI smoke test (no external `.bin` bricks required) exercising:
/// 1. Full HB-1 `hydro_mesh_eval` on `validation/literature/hummingbird_openfoam.json`.
/// 2. Compact single-phase `lam_interfoam` craft bake + 1 SST step + force read (`SinglePhaseFrozen`).
/// 3. Compact `lam_les` craft bake + 2 Vreman steps + diag read.
pub fn run_smoke(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    let rt = select_runtime(opts)?;
    let backend = rt.backend().to_string();
    let hb = load_json(&opts.repo_root, "validation/literature/hummingbird_openfoam.json")?;
    let baselines = load_json(&opts.repo_root, "validation/baselines.json")?;
    let bounds = &baselines["hummingbird_openfoam_bounds"];

    // 1. Full HB-1 hydrostatics (exact same code path as full run!)
    let (mut checks, hydro_val) = run_hydro(&rt, &hb, bounds)?;

    // 2. Compact single-phase InterFoam T-foil + strut craft smoke (16x16x16)
    let pf = HbFoilPlanform::from_hb_json(&hb)?;
    let far_hull = far_away_hull_brick();
    let dims_if = [16usize, 16, 16];
    let dx_if = 0.04;
    let sgrid_if = StretchedGrid3D::uniform(dims_if, [-0.26, -dx_if, pf.z_foil - 6.0 * dx_if], dx_if);
    let base_if = build_hb9_if_base(&sgrid_if, dx_if, 6.0);
    let body_if = InterfoamBodyKind::Craft {
        brick: Some(far_hull.clone()),
        foils: pf.make_foils(0.705, true, pf.z_foil),
    };
    let ifoam = InterfoamSolver::new(&rt)?;
    let baked = ifoam.bake_stretched_sdf_geom(&base_if, &sgrid_if, 0.0, &body_if, &SdfPoseSpec::default())?;
    let mut grid = zero_solid_vel(&rt, &baked)?;
    drop(baked);
    let mut mg = MgScratch::alloc(&rt, dims_if)?;
    let mut kw = rt.alloc_zeroed::<ifg::Complex>(16 * 16 * 16).map_err(|e| e.to_string())?;
    let if_dims = pack_if_dims(dims_if);
    let cfg_if = pack_if_cfg(0.002, dx_if, 6.0, 0.0, 0.78, 0.58);
    ifoam.step_stretched_sdf_n(
        &mut grid,
        Some(&mut kw),
        if_dims,
        cfg_if,
        &mut mg,
        InterfoamTurbulence::Sst,
        InterfoamPressureSolver::Mg5,
        InterfoamVofScheme::SinglePhaseFrozen,
        1,
    )?;
    let d_if = ifoam.read_stretched_forces(&grid, if_dims, cfg_if)?;
    let ok_if = d_if.fx_n.is_finite() && d_if.fz_n.is_finite();
    checks.push(CheckLine::check(
        ok_if,
        format!("Smoke HB-9a single-phase craft: Fx={:.3e} N, Fz={:.3e} N", d_if.fx_n, d_if.fz_n),
    ));

    // 3. Compact LES T-foil craft smoke (16x16x16)
    let les = LesSolver::new(&rt)?;
    let dims_l = [16usize, 16, 16];
    let n_l = 16 * 16 * 16;
    let sp_b = rt.alloc_zeroed::<i32>(n_l).map_err(|e| e.to_string())?;
    let body_l = LesBodyKind::Craft {
        brick: Some(far_hull),
        foils: pf.make_foils(0.705, false, 0.0),
    };
    let geom_l = les.bake_sdf_geom(&body_l, &make_les_geom_cfg(dims_l, [-0.28, -0.32, -0.32], 0.04), &sp_b)?;
    let is_sol: Vec<bool> = geom_l.to_vec().iter().map(|g| g._1 == 1).collect();
    let mut st_l = rt
        .buffer_from_slice(&pack_les_state(&is_sol, 0.08))
        .map_err(|e| e.to_string())?;
    let mut scr_l = rt.alloc_zeroed::<LesStateCell>(n_l).map_err(|e| e.to_string())?;
    let lctx = pack_les_ctx(dims_l, 0.005, 0.98, LesSgsModel::Vreman, [0.08, 0.0, 0.0], 0.12);
    les.step_sdf_n(&mut st_l, &mut scr_l, &geom_l, lctx, 2)?;
    let d_l = les.read_sdf_diag(&st_l, &geom_l, pack_les_dims(dims_l), 0.005)?;
    let ok_l = d_l.force.iter().all(|v| v.is_finite()) && d_l.flow.mass.is_finite();
    checks.push(CheckLine::check(
        ok_l,
        format!("Smoke HB-9b LES craft: F=({:.3e}, {:.3e}) lat", d_l.force[0], d_l.force[2]),
    ));

    Ok((
        backend,
        checks,
        json!({ "suite": "hummingbird_smoke", "hydro": hydro_val }),
    ))
}

/// Full Hummingbird (NACRA F18) OpenFOAM v2512 cross-code verification suite (`hummingbird`).
pub fn run(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    let cfg = parse_config_from_env()?;
    let rt = select_runtime(opts)?;
    let backend = rt.backend().to_string();

    let hb = load_json(&opts.repo_root, "validation/literature/hummingbird_openfoam.json")?;
    let baselines = load_json(&opts.repo_root, "validation/baselines.json")?;
    let bounds = &baselines["hummingbird_openfoam_bounds"];

    let mut suites = if cfg.is_full() {
        Map::new()
    } else {
        load_partial_suites(opts.json_out.as_deref())?
    };
    let mut checks = Vec::new();

    if cfg.run_hydro {
        let (c, v) = run_hydro(&rt, &hb, bounds)?;
        checks.extend(c);
        suites.insert("hydro".to_string(), v);
    }
    if cfg.run_hullwave {
        let (c, v) = run_hullwave(&rt, &hb)?;
        checks.extend(c);
        suites.insert("hullwave".to_string(), v);
    }
    if cfg.run_interfoam {
        let (c, v) = run_interfoam(&rt, &opts.repo_root, &hb, bounds)?;
        checks.extend(c);
        suites.insert("interfoam".to_string(), v);
    }
    let mut sk_ctx: Option<HbSkContext> = None;
    if cfg.run_seakeeping {
        if sk_ctx.is_none() {
            sk_ctx = Some(HbSkContext::new(&rt, &opts.repo_root, &hb)?);
        }
        let (c, v) = run_seakeeping(sk_ctx.as_mut().unwrap(), &hb, bounds)?;
        checks.extend(c);
        suites.insert("seakeeping".to_string(), v);
    }
    if cfg.run_parametric {
        if sk_ctx.is_none() {
            sk_ctx = Some(HbSkContext::new(&rt, &opts.repo_root, &hb)?);
        }
        let (c, v) = run_parametric(sk_ctx.as_mut().unwrap(), &hb, bounds)?;
        checks.extend(c);
        suites.insert("parametric".to_string(), v);
    }
    if cfg.run_foil_polar {
        let (c, v) = run_foil_polar(&rt, &hb, bounds, &cfg.foil_res, cfg.foil_z_shift)?;
        checks.extend(c);
        suites.insert("foil_polar".to_string(), v);
    }

    Ok((
        backend.clone(),
        checks,
        json!({
            "backend": backend,
            "suites": suites,
        }),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_parsers_validate_tokens_and_presets() {
        assert_eq!(parse_only_str("").unwrap(), (true, true, true, true, true, true));
        assert_eq!(parse_only_str("all").unwrap(), (true, true, true, true, true, true));
        assert_eq!(
            parse_only_str("hydro,foil_polar").unwrap(),
            (true, false, false, false, false, true)
        );
        assert!(parse_only_str("hydro,").is_err());
        assert!(parse_only_str("bogus").is_err());

        assert_eq!(parse_foil_res("").unwrap(), "8mm");
        assert_eq!(parse_foil_res("5mm").unwrap(), "5mm");
        assert_eq!(parse_foil_res("8MM").unwrap(), "8mm");
        assert_eq!(parse_foil_res("3.5MM").unwrap(), "3.5mm");
        assert!(parse_foil_res("4mm").is_err());

        assert_eq!(parse_z_shift_str("").unwrap(), 0.0);
        assert!((parse_z_shift_str("-0.25").unwrap() + 0.25).abs() < 1.0e-12);
        assert!(parse_z_shift_str("NaN").is_err());
        assert!(parse_z_shift_str("inf").is_err());
        assert!(parse_z_shift_str("bogus").is_err());
    }

    #[test]
    fn foil_table_interp_clamps_interpolates_and_handles_singleton_and_nan() {
        let tbl = FoilTable {
            pitch_deg: vec![-5.0, 0.0, 5.0],
            lift_n: vec![-1000.0, 200.0, 1400.0],
            drag_n: vec![200.0, 70.0, 180.0],
        };
        assert_eq!(tbl.interp(-10.0), (-1000.0, 200.0));
        assert_eq!(tbl.interp(10.0), (1400.0, 180.0));
        let (l, d) = tbl.interp(2.5);
        assert!((l - 800.0).abs() < 1.0e-12);
        assert!((d - 125.0).abs() < 1.0e-12);
        let (ln, dn) = tbl.interp(f64::NAN);
        assert!(ln.is_nan() && dn.is_nan());

        let one = FoilTable {
            pitch_deg: vec![0.0],
            lift_n: vec![123.0],
            drag_n: vec![45.0],
        };
        assert_eq!(one.interp(-2.0), (123.0, 45.0));
        assert_eq!(one.interp(2.0), (123.0, 45.0));
        assert!(one.interp(f64::NAN).0.is_nan());
    }

    #[test]
    fn wave_cycle_metrics_extracts_exact_peak_to_peak_mean_and_propagates_nan() {
        let t_e = 1.0_f64;
        let n = 400usize;
        let dt = 0.01_f64;
        let mut rows: Vec<HbSkRow> = (1..=n)
            .map(|k| {
                let t = (k as f64) * dt;
                let ph = 2.0 * PI * t / t_e;
                HbSkRow {
                    t,
                    heave_m: 0.15 * ph.sin(), // 300 mm p2p
                    pitch_deg: 0.5 + 2.0 * ph.cos(), // 4.0 deg p2p, mean 0.5
                    az: 0.0,
                    ay_deg: 0.0,
                    fx_half: 0.0,
                    fz_half: 0.0,
                    my_half: 0.0,
                    foil_fz_full: 0.0,
                    foil_d_full: 0.0,
                }
            })
            .collect();
        let (m, h_p2p, p_p2p, p_mean) = extract_wave_cycle_metrics(&rows, t_e, 3).unwrap();
        assert!(!m.is_empty());
        assert!((h_p2p - 300.0).abs() < 0.5, "h_p2p={h_p2p}");
        assert!((p_p2p - 4.0).abs() < 0.02, "p_p2p={p_p2p}");
        assert!((p_mean - 0.5).abs() < 0.02, "p_mean={p_mean}");

        // NaN sample in wave window must propagate, not be silently dropped.
        rows[350].heave_m = f64::NAN;
        let (_, h_nan, _, _) = extract_wave_cycle_metrics(&rows, t_e, 3).unwrap();
        assert!(h_nan.is_nan(), "expected NaN heave_p2p, got {h_nan}");
    }

    #[test]
    fn step_hb_foil_2dof_wagner_lag_added_mass_clamping_and_guards() {
        let tbl = FoilTable {
            pitch_deg: vec![-5.0, 0.0, 5.0],
            lift_n: vec![-1000.0, 200.0, 1400.0],
            drag_n: vec![120.0, 60.0, 120.0],
        };
        let base_p = HbFoil2DofParams {
            dt: 0.005,
            t_next: 0.005,
            ramp: 1.0,
            is_free: true,
            dof_mask: 20,
            u_inf: 6.0,
            w_amp_target: 0.18,
            w_kx: 0.70,
            w_om0: 2.62,
            omega_e: 6.82,
            water_depth: 2.4,
            rho_scale: 1000.0 / 1025.0,
            mass_half: 250.0,
            i55_half: 400.0,
            fz_tare: 0.0,
            my_ext_half: 0.0,
            gamma_r: 0.85,
            foil_scale: 1.0,
            foil_x_rel: 2.0,
            foil_z_rel: -1.0,
            foil_am_half: 28.7,
            foil_chord: 0.20,
        };
        let mut st = Hb2DofState {
            z_cg0: 0.2,
            z_cg: 0.2,
            pitch: 0.05,
            vz: 0.0,
            wy: 0.0,
            az_eff: 0.0,
            ay_eff: 0.0,
            clamp_hits: 0,
        };
        let mut lag = HbFoilLagState::default();
        let (fz1, d1) = step_hb_foil_2dof(&mut st, &mut lag, &tbl, 0.0, 0.0, 0.0, &base_p).unwrap();
        assert!(lag.init && fz1.is_finite() && d1.is_finite());
        assert!(fz1 > 0.0, "positive pitch + wave flow should generate positive foil lift, got {fz1}");
        // Positive lift at x_rel = +2.0 creates negative pitch moment -> negative pitch accel.
        assert!(st.ay_eff < 0.0, "expected restoring negative pitch accel, got {}", st.ay_eff);

        // Step change in pitch activates Wagner lag states x1, x2.
        st.pitch += 0.05;
        let mut p2 = base_p;
        p2.t_next = 0.010;
        let (fz2, d2) = step_hb_foil_2dof(&mut st, &mut lag, &tbl, 0.0, 0.0, 0.0, &p2).unwrap();
        assert!(fz2.is_finite() && d2.is_finite());
        assert!(lag.x1.abs() > 0.0 && lag.x2.abs() > 0.0);

        // Clamping kicks in on extreme impulse.
        let (fz_c, _) = step_hb_foil_2dof(&mut st, &mut lag, &tbl, 0.0, 1.0e8, -1.0e8, &p2).unwrap();
        assert!(fz_c.is_finite());
        assert!(st.clamp_hits >= 2 && (st.z_cg - st.z_cg0 - 0.65).abs() < 1.0e-12);
        assert!((st.pitch + 0.785).abs() < 1.0e-12);

        // Degenerate mass/inertia/dt rejected cleanly.
        let mut bad = base_p;
        bad.mass_half = 0.0;
        assert!(step_hb_foil_2dof(&mut st, &mut lag, &tbl, 0.0, 0.0, 0.0, &bad).is_err());
        bad.mass_half = 250.0;
        bad.i55_half = -1.0;
        assert!(step_hb_foil_2dof(&mut st, &mut lag, &tbl, 0.0, 0.0, 0.0, &bad).is_err());
        bad.i55_half = 400.0;
        bad.dt = 0.0;
        assert!(step_hb_foil_2dof(&mut st, &mut lag, &tbl, 0.0, 0.0, 0.0, &bad).is_err());
    }

    #[test]
    fn wall_clearance_and_sk_wall_contact_detect_boundary_hits() {
        let dims = [4usize, 4, 4];
        let dx = 0.10_f64;
        let sgrid = StretchedGrid3D::uniform(dims, [0.0, 0.0, 0.0], dx);
        let mut if_cells = build_stretched_cells(dims, &sgrid, |_ix, iy, iz| {
            let bc = if iy == 0 || iy == 3 || iz == 0 || iz == 3 { -1.0 } else { 0.0 };
            make_sdf_cell(1.0, 0.0, -1.0e-3, bc, 1.0, 0.0, [0.0; 3], 0.0, [1.0; 3])
        });
        assert!(check_if_wall_clearance(&if_cells, dims, dx, &[], 3.0, "clean", true).is_ok());

        // Touch the floor wall (iz = 0, iy = 1, ix = 1): phi = 0.04 -> gap = -0.1 < 0.5
        let idx_floor = (1 * dims[1] + 1) * dims[2];
        if_cells[idx_floor]._1._1._2.re = 0.04;
        assert!(check_if_wall_clearance(&if_cells, dims, dx, &[], 3.0, "hit", true).is_err());
        assert!(check_if_wall_clearance(&if_cells, dims, dx, &["floor"], 3.0, "allowed", true).is_ok());

        // Seakeeping wall contact detector
        let mut sk_cells = Vec::with_capacity(64);
        for _ix in 0..4 {
            for iy in 0..4 {
                for iz in 0..4 {
                    let bc = if iz == 3 {
                        -2.0
                    } else if iy == 0 || iy == 3 || iz == 0 {
                        -1.25
                    } else {
                        0.0
                    };
                    let mut c = make_sk_scell(1.0, 0.0, bc, [0.0; 3], [0.0; 3], [dx as f32; 3]);
                    c._1._1._2 = sk::Complex { re: 1.0, im: 0.0 };
                    sk_cells.push(c);
                }
            }
        }
        assert!(check_sk_wall_contact(&sk_cells, dims, dx).is_none());
        // Touch +y wall (iy = 3, ix = 1, iz = 1)
        let idx_py = (1 * dims[1] + 3) * dims[2] + 1;
        sk_cells[idx_py]._1._1._2.re = 0.05; // gap = 0.0 < 0.5
        let hit = check_sk_wall_contact(&sk_cells, dims, dx);
        assert!(matches!(hit, Some(("+y wall", g)) if g < 0.5));
    }

    #[test]
    fn forward_steady_config_ext_my_nm_defaults_to_zero_in_json() {
        let cfg: ForwardSteadyConfig =
            serde_json::from_str(r#"{"speed": 6.0}"#).expect("deserialize default");
        assert_eq!(cfg.ext_my_nm, 0.0);
        let cfg2: ForwardSteadyConfig =
            serde_json::from_str(r#"{"speed": 6.0, "ext_my_nm": -125.5}"#)
                .expect("deserialize ext_my_nm");
        assert!((cfg2.ext_my_nm + 125.5).abs() < 1.0e-12);
    }

    #[test]
    fn partial_json_merge_handles_missing_and_invalid() {
        let tmp = std::env::temp_dir().join(format!(
            "lam_hb_partial_test_{}_{}.json",
            std::process::id(),
            0
        ));
        let _ = std::fs::remove_file(&tmp);
        assert!(load_partial_suites(Some(&tmp)).unwrap().is_empty());
        std::fs::write(&tmp, r#"{"backend":"metal","suites":{"hydro":{"vol_demihull_m3":0.25}}}"#)
            .unwrap();
        let m = load_partial_suites(Some(&tmp)).unwrap();
        assert!(m.contains_key("hydro"));
        std::fs::write(&tmp, r#"{"backend":"metal"}"#).unwrap();
        assert!(load_partial_suites(Some(&tmp)).is_err());
        let _ = std::fs::remove_file(&tmp);
    }
}
