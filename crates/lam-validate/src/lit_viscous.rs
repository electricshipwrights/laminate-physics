//! Native Rust Expanded Viscous & Seakeeping Empirical Literature Validation Suite (`lit_viscous`,
//! replacing `scripts/validate_literature_viscous.py`).
//!
//! Validates `lam_interfoam` (3D Two-Phase VOF + Single-Phase SDF Cut-Cell + Spalding Wall Law,
//! Vreman LES & k-omega SST) and `lam_seakeeping` (3D Two-Phase 2-DOF Regular Head-Wave VOF)
//! against primary towing-tank datasets:
//! 1. `suboff`: DARPA SUBOFF AFF-1 bare hull (`144x40x40` uniform closed tunnel, LES & SST at
//!    5.92, 11.84, 17.99 kt).
//! 2. `interfoam`: 3D open-water stretched `128x48x40` VOF SDF + Spalding on 6 baked hull bricks
//!    (Series 60 Cb=0.60, DSYHS Sysser 01, KCS, DTC, KVLCC2, Fridsma Model A; 8 cases).
//! 3. `wet_transom`: Wet -> transitional -> dry transom resistance across R/V Athena 5365 (6 Fn),
//!    Southampton NPL 4b (4 Fn), and DTMB 5415 (2 Fn) on `128x48x40` stretched grids (12 cases).
//! 4. `wadlin`: Wadlin et al. (1955, NACA Report 1232) NACA 64_1 A412 finite-submergence hydrofoil
//!    (`112x64x128` stretched 3D tank, `U = 9.144 m/s`, `h/c = 3.50, 2.00, 1.00, 0.59`).
//! 5. `seakeeping`: `144x40x40` 4-wall-absorbing stretched deep-water basin 2-DOF head waves via
//!    `SkStretchedFsiRunner`: KCS Case 2.10 (C0 + C2..C5), ITTC S-175 (lam/L = 1.0, 1.2, 1.5),
//!    and Fridsma Model A (calm + lam/L = 2.0, 3.0, 4.0).
//!
//! Environment filters:
//! - `LAM_LIT_VISCOUS_ONLY=suboff,interfoam,wet_transom,wadlin,seakeeping` (or `all`)
//! - `LAM_LIT_VISCOUS_SK_HULLS=kcs,s175,fridsma` (default: all)
//! - `LAM_LIT_VISCOUS_CASES=<comma-separated hull/transom labels>` (optional case filter)
//! Partial runs preserve previously recorded suites in `--json-out`.

use std::collections::BTreeSet;
use std::f64::consts::PI;
use std::path::Path;
use std::time::Instant;

use lam_artifacts::SdfBrickArtifact;
use lam_cfd::foil_sdf::{H105SectionSpec, SdfFoil3DSpec, SdfPoseSpec, far_away_hull_brick};
use lam_cfd::interfoam::{
    GRAV, IfCfg, IfDims, IfSdfCell, IfSdfSCell, InterfoamBodyKind, InterfoamPressureSolver,
    InterfoamSolver, InterfoamTurbulence, InterfoamVofScheme, MgScratch, StretchedGrid3D,
    bake_suboff_brick, build_stretched_cells, make_sdf_cell, make_stretched_axis_free,
    pack_dims as pack_if_dims, pack_if_cfg, zero_solid_vel,
};
use lam_cfd::interfoam_gen as ifg;
use lam_rt::{Backend, Buffer, Runtime};
use lam_seakeeping::{
    SkImplicitFsiConfig, SkImplicitFsiRow, SkSCell, SkStretchedFsiRunner, euler_zyx_to_quat,
    ittc57_cf, make_sk_scell, shift_brick_origin,
};
use serde_json::{Map, Value, json};

use crate::{CheckLine, ValidateOptions, load_json};

const G_STD: f64 = 9.80665;
const RHO_FW: f64 = 999.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SuiteMask {
    suboff: bool,
    interfoam: bool,
    wet_transom: bool,
    wadlin: bool,
    seakeeping: bool,
}

impl SuiteMask {
    fn all() -> Self {
        Self {
            suboff: true,
            interfoam: true,
            wet_transom: true,
            wadlin: true,
            seakeeping: true,
        }
    }

    fn is_all(self) -> bool {
        self.suboff && self.interfoam && self.wet_transom && self.wadlin && self.seakeeping
    }
}

fn parse_only_str(raw: &str) -> Result<SuiteMask, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("all") {
        return Ok(SuiteMask::all());
    }
    let mut m = SuiteMask {
        suboff: false,
        interfoam: false,
        wet_transom: false,
        wadlin: false,
        seakeeping: false,
    };
    for tok in trimmed.split(',').map(|s| s.trim().to_ascii_lowercase()) {
        if tok.is_empty() {
            return Err(format!(
                "empty token in LAM_LIT_VISCOUS_ONLY=`{raw}` (expected suboff,interfoam,wet_transom,wadlin,seakeeping or all)"
            ));
        }
        match tok.as_str() {
            "suboff" => m.suboff = true,
            "interfoam" => m.interfoam = true,
            "wet_transom" => m.wet_transom = true,
            "wadlin" => m.wadlin = true,
            "seakeeping" => m.seakeeping = true,
            other => {
                return Err(format!(
                    "unknown LAM_LIT_VISCOUS_ONLY token `{other}` (expected suboff, interfoam, wet_transom, wadlin, seakeeping, or all)"
                ));
            }
        }
    }
    Ok(m)
}

fn parse_sk_hulls(raw: &str) -> Result<(bool, bool, bool), String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("all") {
        return Ok((true, true, true));
    }
    let (mut kcs, mut s175, mut fridsma) = (false, false, false);
    for tok in trimmed.split(',').map(|s| s.trim().to_ascii_lowercase()) {
        if tok.is_empty() {
            return Err(format!("empty token in LAM_LIT_VISCOUS_SK_HULLS=`{raw}`"));
        }
        match tok.as_str() {
            "kcs" => kcs = true,
            "s175" => s175 = true,
            "fridsma" => fridsma = true,
            other => {
                return Err(format!(
                    "unknown LAM_LIT_VISCOUS_SK_HULLS token `{other}` (expected kcs, s175, fridsma, or all)"
                ));
            }
        }
    }
    Ok((kcs, s175, fridsma))
}

fn parse_case_filter_str(raw: &str) -> Result<Option<BTreeSet<String>>, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("all") {
        return Ok(None);
    }
    let mut set = BTreeSet::new();
    for tok in trimmed.split(',').map(str::trim) {
        if tok.is_empty() {
            return Err(format!("empty token in LAM_LIT_VISCOUS_CASES=`{raw}`"));
        }
        set.insert(tok.to_string());
    }
    Ok(Some(set))
}

fn parse_optional_case_filter() -> Result<Option<BTreeSet<String>>, String> {
    match std::env::var("LAM_LIT_VISCOUS_CASES") {
        Ok(raw) => parse_case_filter_str(&raw),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(std::env::VarError::NotUnicode(_)) => {
            Err("LAM_LIT_VISCOUS_CASES is not valid UTF-8".to_string())
        }
    }
}

fn validate_case_filter(
    filter: &BTreeSet<String>,
    interfoam_cases: Option<&[HullCaseSpec]>,
    transom_cases: Option<&[HullCaseSpec]>,
) -> Result<(usize, usize), String> {
    let mut known = BTreeSet::new();
    let mut n_if = 0usize;
    let mut n_tr = 0usize;
    if let Some(cs) = interfoam_cases {
        for c in cs {
            known.insert(c.label.as_str());
            if filter.contains(&c.label) {
                n_if += 1;
            }
        }
    }
    if let Some(cs) = transom_cases {
        for c in cs {
            known.insert(c.label.as_str());
            if filter.contains(&c.label) {
                n_tr += 1;
            }
        }
    }
    let unknown: Vec<&str> = filter
        .iter()
        .map(String::as_str)
        .filter(|tok| !known.contains(tok))
        .collect();
    if !unknown.is_empty() {
        return Err(format!(
            "unknown LAM_LIT_VISCOUS_CASES label(s): {} (valid for enabled suites: {})",
            unknown.join(", "),
            known.into_iter().collect::<Vec<_>>().join(", ")
        ));
    }
    Ok((n_if, n_tr))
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

fn require_pos_finite(v: f64, label: &str) -> Result<f64, String> {
    if !v.is_finite() || v <= 0.0 {
        return Err(format!("{label} must be finite > 0 (got {v})"));
    }
    Ok(v)
}

fn min_positive_finite(xs: &[f64], label: &str) -> Result<f64, String> {
    if xs.is_empty() {
        return Err(format!("{label}: empty slice"));
    }
    let mut best = f64::INFINITY;
    for (i, &v) in xs.iter().enumerate() {
        if !v.is_finite() || v <= 0.0 {
            return Err(format!("{label}: invalid width {v} at index {i}"));
        }
        if v < best {
            best = v;
        }
    }
    Ok(best)
}

fn interp_1d(xq: f64, xs: &[f64], ys: &[f64]) -> Result<f64, String> {
    if xs.is_empty() || xs.len() != ys.len() || !xq.is_finite() {
        return Err("interp_1d: invalid inputs".to_string());
    }
    if xs.iter().any(|v| !v.is_finite()) || ys.iter().any(|v| !v.is_finite()) {
        return Err("interp_1d: non-finite table entry".to_string());
    }
    if xs.windows(2).any(|w| w[1] < w[0]) {
        return Err("interp_1d: xs must be non-decreasing".to_string());
    }
    if xq <= xs[0] {
        return Ok(ys[0]);
    }
    if xq >= xs[xs.len() - 1] {
        return Ok(ys[ys.len() - 1]);
    }
    let i1 = xs.partition_point(|&x| x < xq).clamp(1, xs.len() - 1);
    let i0 = i1 - 1;
    let dx = xs[i1] - xs[i0];
    if dx.abs() < 1.0e-15 {
        return Ok(ys[i0]);
    }
    Ok(ys[i0] + ((xq - xs[i0]) / dx) * (ys[i1] - ys[i0]))
}

fn lstsq_small<const K: usize>(rows: &[[f64; K]], y: &[f64]) -> Result<[f64; K], String> {
    if rows.len() != y.len() || rows.len() < K {
        return Err(format!("lstsq_small<{K}> requires >= {K} rows (got {})", rows.len()));
    }
    if y.iter().any(|v| !v.is_finite())
        || rows.iter().any(|r| r.iter().any(|v| !v.is_finite()))
    {
        return Err("non-finite input in lstsq_small".to_string());
    }
    let mut ata = [[0.0_f64; K]; K];
    let mut aty = [0.0_f64; K];
    for (r, &yv) in rows.iter().zip(y.iter()) {
        for i in 0..K {
            aty[i] += r[i] * yv;
            for j in 0..K {
                ata[i][j] += r[i] * r[j];
            }
        }
    }
    let mut aug = ata;
    let mut rhs = aty;
    for col in 0..K {
        let mut piv = col;
        for row in (col + 1)..K {
            if aug[row][col].abs() > aug[piv][col].abs() {
                piv = row;
            }
        }
        aug.swap(col, piv);
        rhs.swap(col, piv);
        let diag = aug[col][col];
        if !diag.is_finite() || diag.abs() < 1.0e-18 {
            return Err("singular normal matrix in lstsq_small".to_string());
        }
        for row in (col + 1)..K {
            let f = aug[row][col] / diag;
            for k in col..K {
                aug[row][k] -= f * aug[col][k];
            }
            rhs[row] -= f * rhs[col];
        }
    }
    let mut x = [0.0_f64; K];
    for i in (0..K).rev() {
        let mut acc = rhs[i];
        for j in (i + 1)..K {
            acc -= aug[i][j] * x[j];
        }
        x[i] = acc / aug[i][i];
        if !x[i].is_finite() {
            return Err("non-finite solution in lstsq_small".to_string());
        }
    }
    Ok(x)
}

fn harmonic_dc_fit(ts: &[f64], ys: &[f64], omega_e: f64) -> Result<f64, String> {
    let mat: Vec<[f64; 5]> = ts
        .iter()
        .map(|&t| {
            let w1 = omega_e * t;
            let w2 = 2.0 * w1;
            [1.0, w1.cos(), w1.sin(), w2.cos(), w2.sin()]
        })
        .collect();
    Ok(lstsq_small(&mat, ys)?[0])
}

fn harmonic_1st_fit(ts: &[f64], ys: &[f64], omega_e: f64) -> Result<[f64; 3], String> {
    let mat: Vec<[f64; 3]> = ts
        .iter()
        .map(|&t| {
            let w1 = omega_e * t;
            [1.0, w1.cos(), w1.sin()]
        })
        .collect();
    lstsq_small(&mat, ys)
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

/// Evaluates viscous-only drag `Fx_v` by zeroing `gz` (`c._1._1._2.re`) and `p_rgh`
/// (`c._2._2._1.x`) before invoking `if6_sdf_stretched_two_phase_forces` (matching Python
/// `st_v[..., 9] = 0; st_v[..., 2] = 0`).
fn zero_pressure_channels_for_viscous(cells: &mut [IfSdfSCell]) {
    for sc in cells {
        sc._1._1._1._2.re = 0.0; // gz = 0
        sc._1._2._2._1.x = 0.0; // p_rgh = 0
    }
}

fn eval_viscous_fx(
    rt: &Runtime,
    ifoam: &InterfoamSolver,
    host_cells: &[IfSdfSCell],
    dims_raw: IfDims,
    cfg: IfCfg,
) -> Result<f64, String> {
    let mut v_cells = host_cells.to_vec();
    zero_pressure_channels_for_viscous(&mut v_cells);
    let buf = rt.buffer_from_slice(&v_cells).map_err(|e| e.to_string())?;
    let d = ifoam.read_stretched_forces(&buf, dims_raw, cfg)?;
    if !d.fx_n.is_finite() {
        return Err(format!("non-finite viscous-only Fx: {}", d.fx_n));
    }
    Ok(d.fx_n)
}

// =============================================================================
// Suite 6a: DARPA SUBOFF AFF-1 Single-Phase Uniform Closed Tunnel (`144x40x40`)
// =============================================================================

fn build_suboff_base_tank(dims: [usize; 3], sgrid: &StretchedGrid3D, u_inf: f64) -> Vec<IfSdfSCell> {
    let [nx, ny, nz] = dims;
    let sponge_in = 6usize;
    let sponge_out = 10usize;
    let sponge_max = 0.65_f64;
    let mut bc_x = vec![0.0_f64; nx];
    for (i, v) in bc_x.iter_mut().enumerate() {
        if i < sponge_in {
            *v = (((sponge_in - i) as f64) / (sponge_in as f64)).powi(2) * sponge_max;
        } else if i >= nx - sponge_out {
            *v = (((i - (nx - sponge_out) + 1) as f64) / (sponge_out as f64)).powi(2) * sponge_max;
        }
    }
    build_stretched_cells(dims, sgrid, |ix, iy, iz| -> IfSdfCell {
        let is_top = iz == nz - 1;
        let is_side = iy == 0 || iy == ny - 1;
        let is_bot = iz == 0;
        let bc_pre = if is_side || is_bot {
            -1.0
        } else if is_top {
            -2.0
        } else {
            bc_x[ix]
        };
        let fl = if bc_pre > -0.5 { 1.0 } else { 0.0 };
        let atm = if bc_pre < -1.75 { 1.0 } else { 0.0 };
        let gz = GRAV * (sgrid.cz[iz] - 100.0);
        let alpha = if gz < 0.0 { fl } else { 0.0 };
        let nu_t = 1.0e-4 * fl;
        let ux = u_inf * (fl + atm);
        // Rigid top wall (`base_0[:, :, -1, 3] = -1.0`) for single-phase closed tunnel
        let bc = if is_top { -1.0 } else { bc_pre };
        make_sdf_cell(alpha, nu_t, gz, bc, 10.0, 0.0, [ux, 0.0, 0.0], 0.0, [1.0; 3])
    })
}

fn zero_solid_vel_and_nut(baked: &Buffer<IfSdfSCell>) -> Vec<IfSdfSCell> {
    let mut host = baked.to_vec();
    for sc in &mut host {
        if sc._1._1._2.re <= 0.0 {
            sc._1._1._1._1.im = 0.0; // nu_t = 0
            sc._1._2._1 = ifg::Vec3 { x: 0.0, y: 0.0, z: 0.0 };
        }
    }
    host
}

fn run_suboff_suite(
    opts: &ValidateOptions,
    rt: &Runtime,
    ifoam: &InterfoamSolver,
) -> Result<(CheckLine, Value), String> {
    let t0 = Instant::now();
    let sub = load_json(&opts.repo_root, "validation/literature/darpa_suboff.json")?;
    let bp = &sub["bare_hull_particulars"];
    let s_ref = require_pos_finite(bp["wetted_surface_m2"].as_f64().ok_or("missing suboff wetted_surface_m2")?, "suboff S_ref")?;
    let v_ref = require_pos_finite(bp["volume_m3"].as_f64().ok_or("missing suboff volume_m3")?, "suboff V_ref")?;
    let efd_pts = sub["table14_dtmb_tow_tank_resistance"]["AFF1_bare_hull"]["points"]
        .as_array()
        .ok_or("missing suboff table14 points")?;
    if efd_pts.len() < 3 {
        return Err("suboff table14 points has fewer than 3 entries".to_string());
    }

    let bk = bake_suboff_brick(0.016)?;
    let dx = 0.055_f64;
    let dims = [144usize, 40, 40];
    let n_cells = dims[0] * dims[1] * dims[2];
    let origin = [-1.50, -0.5 * (dims[1] as f64) * dx, -0.5 * (dims[2] as f64) * dx];
    let sgrid = StretchedGrid3D::uniform(dims, origin, dx);
    let if_dims = pack_if_dims(dims);
    let pose = SdfPoseSpec {
        cg: [0.0; 3],
        pivot: [0.0; 3],
        quat: [1.0, 0.0, 0.0, 0.0],
        demihull_offset: 0.0,
    };
    let body = InterfoamBodyKind::Brick(bk);
    let mut mg = MgScratch::alloc_with_sst(rt, dims, true)?;

    // Rest check
    let base0 = build_suboff_base_tank(dims, &sgrid, 0.0);
    let baked0 = ifoam.bake_stretched_sdf_geom(&base0, &sgrid, 0.0, &body, &pose)?;
    let rest_host = zero_solid_vel_and_nut(&baked0);
    drop(baked0);
    let rest_buf = rt.buffer_from_slice(&rest_host).map_err(|e| e.to_string())?;
    let d_rest = ifoam.read_stretched_forces(&rest_buf, if_dims, pack_if_cfg(0.002, dx, 0.0, 0.0, 0.78, 0.58))?;
    drop(rest_buf);
    let exact_buoy = 1000.0 * GRAV * v_ref;

    let selected = [&efd_pts[0], &efd_pts[2], efd_pts.last().unwrap()];
    let mut rows = Vec::with_capacity(selected.len());
    let mut all_ok = d_rest.fz_n.is_finite() && d_rest.fx_n.is_finite();
    for pt in selected {
        let speed_kn = pt["speed_kn"].as_f64().ok_or("missing suboff speed_kn")?;
        let u = require_pos_finite(pt["U_m_s"].as_f64().ok_or("missing suboff U_m_s")?, "suboff U_m_s")?;
        let r_efd = require_pos_finite(pt["R_N"].as_f64().ok_or("missing suboff R_N")?, "suboff R_N")?;
        let dt = 0.28 * dx / u;
        let cfg = pack_if_cfg(dt, dx, u, 0.0, 0.78, 0.58);

        let base_st = build_suboff_base_tank(dims, &sgrid, u);
        let baked = ifoam.bake_stretched_sdf_geom(&base_st, &sgrid, 0.0, &body, &pose)?;
        let st0_host = zero_solid_vel_and_nut(&baked);
        drop(baked);

        let ct_efd_e3 = r_efd / (0.5 * RHO_FW * u * u * s_ref) * 1.0e3;
        let mut row = Map::new();
        row.insert("speed_kn".to_string(), json!(speed_kn));
        row.insert("U_m_s".to_string(), json!(u));
        row.insert("R_efd_N".to_string(), json!(r_efd));
        row.insert("CT_efd_e3".to_string(), json!(ct_efd_e3));

        for (tag, turb) in [
            ("LES", InterfoamTurbulence::Les),
            ("SST", InterfoamTurbulence::Sst),
        ] {
            let closure_res = (|| -> Result<(f64, f64, f64), String> {
                let mut grid = rt.buffer_from_slice(&st0_host).map_err(|e| e.to_string())?;
                let mut kw: Option<Buffer<ifg::Complex>> = if matches!(turb, InterfoamTurbulence::Sst) {
                    Some(rt.alloc_zeroed(n_cells).map_err(|e| e.to_string())?)
                } else {
                    None
                };
                let t_spin = Instant::now();
                ifoam.step_stretched_sdf_n(
                    &mut grid,
                    kw.as_mut(),
                    if_dims,
                    cfg,
                    &mut mg,
                    turb,
                    InterfoamPressureSolver::Mg5,
                    InterfoamVofScheme::SinglePhaseFrozen,
                    450,
                )?;
                let run_s = t_spin.elapsed().as_secs_f64().max(1.0e-6);
                let mcups = ((n_cells as f64) * 450.0) / (run_s * 1.0e6);

                let (mut fx_sum, mut fx_v_sum) = (0.0_f64, 0.0_f64);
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
                        10,
                    )?;
                    let cur_host = grid.to_vec();
                    check_if_cells_finite(&cur_host, &format!("suboff_{tag}_{speed_kn:.2}kn"))?;
                    let d_cur = ifoam.read_stretched_forces(&grid, if_dims, cfg)?;
                    if !d_cur.fx_n.is_finite() {
                        return Err(format!("suboff {tag} non-finite fx at {speed_kn:.2} kn"));
                    }
                    fx_sum += d_cur.fx_n;
                    fx_v_sum += eval_viscous_fx(rt, ifoam, &cur_host, if_dims, cfg)?;
                }
                Ok((fx_sum / 4.0, fx_v_sum / 4.0, mcups))
            })();
            match closure_res {
                Ok((fx_mean, fx_v, mcups)) => {
                    let fx_p = fx_mean - fx_v;
                    let q_s = 0.5 * 1000.0 * u * u * s_ref;
                    let rel = (fx_mean - r_efd) / r_efd;
                    if ![fx_mean, fx_v, fx_p, rel].into_iter().all(f64::is_finite) {
                        all_ok = false;
                    }
                    row.insert(format!("R_{tag}_N"), json!(fx_mean));
                    row.insert(format!("R_p_{tag}_N"), json!(fx_p));
                    row.insert(format!("R_v_{tag}_N"), json!(fx_v));
                    row.insert(format!("CT_{tag}_e3"), json!(fx_mean / q_s * 1.0e3));
                    row.insert(format!("CT_p_{tag}_e3"), json!(fx_p / q_s * 1.0e3));
                    row.insert(format!("CT_v_{tag}_e3"), json!(fx_v / q_s * 1.0e3));
                    row.insert(format!("rel_{tag}"), json!(rel));
                    row.insert(format!("mcups_{tag}"), json!(mcups));
                }
                Err(err) => {
                    all_ok = false;
                    row.insert(format!("error_{tag}"), json!(err));
                }
            }
        }
        rows.push(Value::Object(row));
    }

    let check = CheckLine::check(
        all_ok && rows.len() == 3,
        format!(
            "SUBOFF AFF-1 144x40x40 ({:.1}s): buoy={:.1} N (exact {:.1} N), 3 speeds LES+SST",
            t0.elapsed().as_secs_f64(),
            d_rest.fz_n,
            exact_buoy
        ),
    );
    Ok((
        check,
        json!({
            "rest_buoy_N": d_rest.fz_n,
            "rest_buoy_exact_N": exact_buoy,
            "rest_fx_N": d_rest.fx_n,
            "speeds": rows,
        }),
    ))
}

// =============================================================================
// Suites 6b & 6b-transom: Shared 128x48x40 Open-Water Stretched Two-Phase VOF
// =============================================================================

struct HullCaseSpec {
    label: String,
    brick: String,
    fn_val: f64,
    regime: Option<&'static str>,
    l: f64,
    b: f64,
    t: f64,
    s_wet: f64,
    v_ref: f64,
    u: f64,
    r_efd_n: f64,
    pitch_deg: f64,
    z_shift: f64,
    z_static: f64,
    bx0: f64,
    cg_x: f64,
    x_lo_h: f64,
    x_hi_h: f64,
}

#[allow(clippy::too_many_arguments)]
fn build_open_water_hull_grid(
    dims: [usize; 3],
    l: f64,
    b: f64,
    t: f64,
    u: f64,
    x_lo_hull: f64,
    x_hi_hull: f64,
) -> Result<(StretchedGrid3D, f64, f64), String> {
    let [nx, ny, nz] = dims;
    let (n_lo, n_hi) = (20usize, 24usize);
    let n_fine = nx
        .checked_sub(n_lo + n_hi)
        .filter(|&v| v > 0)
        .ok_or("nx too small for open-water hull grid")?;
    let hx = (x_hi_hull - x_lo_hull) * l / (n_fine as f64);
    let (cx, wx, _) = make_stretched_axis_free(
        nx,
        x_lo_hull * l,
        x_hi_hull * l,
        hx,
        None,
        None,
        Some(n_lo),
        Some(n_hi),
        1.20,
        None,
    )?;
    let hy = b / 16.0;
    let y_tgt = (5.0 * b).max(0.75 * l);
    let (cy, wy, fy) = make_stretched_axis_free(
        ny,
        -0.5625 * b,
        0.5625 * b,
        hy,
        Some(-y_tgt),
        Some(y_tgt),
        None,
        None,
        1.23,
        Some(0.0),
    )?;
    let hz = t / 8.0;
    let h_tgt = (8.5 * t).max(0.65 * l).max((u * u) / (0.38 * 0.38 * G_STD));
    let (cz, wz, fz) = make_stretched_axis_free(
        nz,
        -1.125 * t,
        0.375 * t,
        hz,
        Some(-h_tgt),
        Some((2.0 * t).max(0.10 * l)),
        None,
        Some(6),
        1.26,
        Some(0.0),
    )?;
    let water_depth = require_pos_finite(-fz[0], "open-water depth")?;
    let tank_width = require_pos_finite(fy[ny] - fy[0], "open-water tank width")?;
    Ok((StretchedGrid3D { cx, wx, cy, wy, cz, wz }, water_depth, tank_width))
}

fn build_open_water_if_base(sgrid: &StretchedGrid3D, l: f64, u_inf: f64) -> Vec<IfSdfSCell> {
    let dims = sgrid.dims();
    let [nx, ny, nz] = dims;
    let x_sp_in = -1.30 * l;
    let x_sp_out = 2.50 * l;
    let mut bc_x = vec![0.0_f64; nx];
    for (i, v) in bc_x.iter_mut().enumerate() {
        let x = sgrid.cx[i];
        if x < x_sp_in {
            let s = (x_sp_in - x) / (x_sp_in - sgrid.cx[0]).max(1.0e-6);
            *v = 0.65 * s.powi(3);
        } else if x > x_sp_out {
            let s = (x - x_sp_out) / (sgrid.cx[nx - 1] - x_sp_out).max(1.0e-6);
            *v = 0.65 * s.powi(3);
        }
    }
    build_stretched_cells(dims, sgrid, |ix, iy, iz| -> IfSdfCell {
        // Matches `_build_open_water_if_base_s`: sidewalls `iy == 0 || iy == ny - 1` stay `-1.0`,
        // top interior `1..ny-1` is atmospheric `-2.0`.
        let bc = if iy == 0 || iy == ny - 1 || iz == 0 {
            -1.0
        } else if iz == nz - 1 {
            -2.0
        } else {
            bc_x[ix]
        };
        let fl = if bc > -0.5 { 1.0 } else { 0.0 };
        let z = sgrid.cz[iz];
        let dz = sgrid.wz[iz].max(1.0e-6);
        let alpha = (0.5 - z / dz).clamp(0.0, 1.0) * fl;
        let ux = if bc > -0.5 || bc < -1.75 { u_inf } else { 0.0 };
        make_sdf_cell(alpha, 1.0e-5 * fl, GRAV * z, bc, 10.0, 0.0, [ux, 0.0, 0.0], 0.0, [1.0; 3])
    })
}

fn run_stretched_hull_cases(
    opts: &ValidateOptions,
    rt: &Runtime,
    ifoam: &InterfoamSolver,
    suite_label: &str,
    cases: &[HullCaseSpec],
    case_filter: Option<&BTreeSet<String>>,
) -> Result<(CheckLine, Value), String> {
    let t0 = Instant::now();
    let dims = [128usize, 48, 40];
    let [nx, ny, nz] = dims;
    let n_cells = nx * ny * nz;
    let if_dims = pack_if_dims(dims);
    let mut mg = MgScratch::alloc_with_sst(rt, dims, true)?;

    let mut results = Map::new();
    let mut all_ok = true;
    let mut ran_count = 0usize;

    for spec in cases {
        if let Some(f) = case_filter
            && !f.contains(&spec.label)
        {
            continue;
        }
        ran_count += 1;
        let bk = load_brick(&opts.repo_root, &spec.brick)?;
        let body = InterfoamBodyKind::Brick(bk);
        let (sgrid, water_depth, tank_width) =
            build_open_water_hull_grid(dims, spec.l, spec.b, spec.t, spec.u, spec.x_lo_h, spec.x_hi_h)?;
        let wx_min = min_positive_finite(&sgrid.wx, "hull wx")?;
        let wy_min = min_positive_finite(&sgrid.wy, "hull wy")?;
        let wz_min = min_positive_finite(&sgrid.wz, "hull wz")?;
        let dx_ref = (wx_min * wy_min * wz_min).cbrt();
        let u_pos = require_pos_finite(spec.u, &format!("{} U", spec.label))?;
        let dt = require_pos_finite(
            (0.30 * wx_min / u_pos).min(0.50 * wy_min.min(wz_min) / u_pos),
            &format!("{} dt", spec.label),
        )?;
        let cfg = pack_if_cfg(dt, dx_ref, u_pos, 1.0, 0.78, 0.58);

        // Upright zero-speed rest buoyancy check
        let pose_0 = SdfPoseSpec {
            cg: [spec.cg_x, 0.0, spec.z_static],
            pivot: [spec.bx0, 0.0, 0.0],
            quat: [1.0, 0.0, 0.0, 0.0],
            demihull_offset: 0.0,
        };
        let base_rest = build_open_water_if_base(&sgrid, spec.l, 0.0);
        let st_rest = ifoam.bake_stretched_sdf_geom(&base_rest, &sgrid, 0.0, &body, &pose_0)?;
        let d_rest = ifoam.read_stretched_forces(&st_rest, if_dims, cfg)?;
        drop(st_rest);
        let buoy_err = (d_rest.fz_n - 1000.0 * GRAV * spec.v_ref) / (1000.0 * GRAV * spec.v_ref);
        if !d_rest.fx_n.is_finite() || !buoy_err.is_finite() {
            all_ok = false;
        }

        // Dynamic running attitude + 12-sweep frozen-VOF initial potential-flow projection
        let q_rot = euler_zyx_to_quat(0.0, spec.pitch_deg.to_radians(), 0.0);
        let pose = SdfPoseSpec {
            cg: [spec.cg_x, 0.0, spec.z_static + spec.z_shift],
            pivot: [spec.bx0, 0.0, 0.0],
            quat: q_rot,
            demihull_offset: 0.0,
        };
        let base_u = build_open_water_if_base(&sgrid, spec.l, u_pos);
        let baked_u = ifoam.bake_stretched_sdf_geom(&base_u, &sgrid, 0.0, &body, &pose)?;
        let mut st_proj = zero_solid_vel(rt, &baked_u)?;
        drop(baked_u);
        let d0 = ifoam.read_stretched_forces(&st_proj, if_dims, cfg)?;
        let vol0 = require_pos_finite(d0.water_vol_m3, &format!("{} initial water_vol", spec.label))?;

        ifoam.project_frozen_vof_n(&mut st_proj, if_dims, cfg, &mut mg, 12)?;
        let mut st_proj_host = st_proj.to_vec();
        drop(st_proj);
        for sc in &mut st_proj_host {
            sc._1._2._2._1 = ifg::Vec3 { x: 0.0, y: 0.0, z: 0.0 };
        }

        let n_spin_f = require_pos_finite(3.2 * spec.l / (u_pos * dt), &format!("{} n_spin", spec.label))?;
        let chunk_f = require_pos_finite(0.15 * spec.l / (u_pos * dt), &format!("{} chunk", spec.label))?;
        let n_spin = (n_spin_f.round() as usize).clamp(320, 900);
        let chunk = (chunk_f.round() as usize).max(14);
        let ct_efd_e3 = spec.r_efd_n / (0.5 * RHO_FW * u_pos * u_pos * spec.s_wet) * 1.0e3;

        let mut row = Map::new();
        row.insert("brick".to_string(), json!(spec.brick));
        row.insert("grid".to_string(), json!(format!("{nx}x{ny}x{nz}")));
        row.insert("cells".to_string(), json!(n_cells));
        row.insert("Fn".to_string(), json!(spec.fn_val));
        row.insert("L_m".to_string(), json!(spec.l));
        row.insert("B_m".to_string(), json!(spec.b));
        row.insert("T_m".to_string(), json!(spec.t));
        row.insert("U_m_s".to_string(), json!(u_pos));
        row.insert("dx_fine_mm".to_string(), json!(wx_min * 1.0e3));
        row.insert("dy_fine_mm".to_string(), json!(wy_min * 1.0e3));
        row.insert("dz_fine_mm".to_string(), json!(wz_min * 1.0e3));
        row.insert("T_over_dz".to_string(), json!(spec.t / wz_min));
        row.insert("B_over_dy".to_string(), json!(spec.b / wy_min));
        row.insert("Fnh".to_string(), json!(u_pos / (G_STD * water_depth).sqrt()));
        row.insert("blockage_pct".to_string(), json!((spec.b * spec.t) / (tank_width * water_depth) * 100.0));
        row.insert("R_efd_N".to_string(), json!(spec.r_efd_n));
        row.insert("CT_efd_e3".to_string(), json!(ct_efd_e3));
        row.insert("rest_buoy_err".to_string(), json!(buoy_err));
        row.insert("rest_fx_N".to_string(), json!(d_rest.fx_n));
        if let Some(reg) = spec.regime {
            row.insert("regime".to_string(), json!(reg));
        }

        for (tag, turb) in [
            ("LES", InterfoamTurbulence::Les),
            ("SST_PLIC", InterfoamTurbulence::Sst),
        ] {
            let closure_res = (|| -> Result<(f64, f64, f64, f64), String> {
                let mut grid = rt.buffer_from_slice(&st_proj_host).map_err(|e| e.to_string())?;
                let mut kw: Option<Buffer<ifg::Complex>> = if matches!(turb, InterfoamTurbulence::Sst) {
                    Some(rt.alloc_zeroed(n_cells).map_err(|e| e.to_string())?)
                } else {
                    None
                };
                let t_spin = Instant::now();
                ifoam.step_stretched_sdf_n(
                    &mut grid,
                    kw.as_mut(),
                    if_dims,
                    cfg,
                    &mut mg,
                    turb,
                    InterfoamPressureSolver::Mg5,
                    InterfoamVofScheme::MycPlic,
                    n_spin,
                )?;
                let run_s = t_spin.elapsed().as_secs_f64().max(1.0e-6);
                let mcups = ((n_cells as f64) * (n_spin as f64)) / (run_s * 1.0e6);

                let (mut fx_sum, mut fx_v_sum) = (0.0_f64, 0.0_f64);
                let mut last_water_vol = vol0;
                for _ in 0..16 {
                    ifoam.step_stretched_sdf_n(
                        &mut grid,
                        kw.as_mut(),
                        if_dims,
                        cfg,
                        &mut mg,
                        turb,
                        InterfoamPressureSolver::Mg5,
                        InterfoamVofScheme::MycPlic,
                        chunk,
                    )?;
                    let cur_host = grid.to_vec();
                    check_if_cells_finite(&cur_host, &format!("{}_{tag}", spec.label))?;
                    let d_cur = ifoam.read_stretched_forces(&grid, if_dims, cfg)?;
                    if !d_cur.fx_n.is_finite() || !d_cur.water_vol_m3.is_finite() {
                        return Err(format!("{} {tag} non-finite forces", spec.label));
                    }
                    fx_sum += d_cur.fx_n;
                    fx_v_sum += eval_viscous_fx(rt, ifoam, &cur_host, if_dims, cfg)?;
                    last_water_vol = d_cur.water_vol_m3;
                }
                Ok((fx_sum / 16.0, fx_v_sum / 16.0, last_water_vol, mcups))
            })();
            match closure_res {
                Ok((fx_mean, fx_v, last_water_vol, mcups)) => {
                    let fx_p = fx_mean - fx_v;
                    let q_s = 0.5 * 1000.0 * u_pos * u_pos * spec.s_wet;
                    let rel = (fx_mean - spec.r_efd_n) / spec.r_efd_n;
                    let dvol_pct = 100.0 * (last_water_vol - vol0).abs() / vol0;
                    if ![fx_mean, fx_v, fx_p, rel, dvol_pct, buoy_err, d_rest.fx_n]
                        .into_iter()
                        .all(f64::is_finite)
                    {
                        all_ok = false;
                    }
                    row.insert(format!("R_{tag}_N"), json!(fx_mean));
                    row.insert(format!("R_p_{tag}_N"), json!(fx_p));
                    row.insert(format!("R_v_{tag}_N"), json!(fx_v));
                    row.insert(format!("CT_{tag}_e3"), json!(fx_mean / q_s * 1.0e3));
                    row.insert(format!("CT_p_{tag}_e3"), json!(fx_p / q_s * 1.0e3));
                    row.insert(format!("CT_v_{tag}_e3"), json!(fx_v / q_s * 1.0e3));
                    row.insert(format!("rel_{tag}"), json!(rel));
                    row.insert(format!("dvol_{tag}_pct"), json!(dvol_pct));
                    row.insert(format!("mcups_{tag}"), json!(mcups));
                }
                Err(err) => {
                    all_ok = false;
                    row.insert(format!("error_{tag}"), json!(err));
                }
            }
        }

        results.insert(spec.label.clone(), Value::Object(row));
    }

    let check = CheckLine::check(
        all_ok && ran_count > 0,
        format!(
            "{suite_label} 128x48x40 ({:.1}s): {ran_count} cases (LES + SST_PLIC)",
            t0.elapsed().as_secs_f64()
        ),
    );
    Ok((check, Value::Object(results)))
}

fn load_interfoam_hull_cases(repo_root: &Path) -> Result<Vec<HullCaseSpec>, String> {
    let s60 = load_json(repo_root, "validation/literature/series60_cb060.json")?;
    let s60_l = require_pos_finite(s60["particulars_cb060_iihr_scale"]["Lpp_m"].as_f64().ok_or("missing s60 Lpp_m")?, "s60 Lpp_m")?;
    let s60_v = require_pos_finite(s60["particulars_cb060_iihr_scale"]["volume_table_m3"].as_f64().ok_or("missing s60 volume")?, "s60 V")?;
    let s60_s = 1.539_f64;
    let sri = &s60["efd_cb060_sri"];

    let parse_xy = |arr_key: &str, y_key: &str| -> Result<(Vec<f64>, Vec<f64>), String> {
        let arr = sri[arr_key].as_array().ok_or_else(|| format!("missing s60 sri {arr_key}"))?;
        let mut xs = Vec::with_capacity(arr.len());
        let mut ys = Vec::with_capacity(arr.len());
        for p in arr {
            xs.push(p["Fn"].as_f64().ok_or("missing s60 Fn")?);
            ys.push(p[y_key].as_f64().ok_or_else(|| format!("missing s60 {y_key}"))?);
        }
        Ok((xs, ys))
    };
    let (sri_fn_ct, sri_ct) = parse_xy("Ct_e3_vs_Fn", "Ct_e3")?;
    let (sri_fn_hl, sri_hl) = parse_xy("sinkage_h_over_L_vs_Fn", "h_over_L")?;
    let (sri_fn_tr, sri_tr) = parse_xy("trim_mrad_vs_Fn", "trim_deg")?;

    let s60_case = |label: &str, fn_val: f64| -> Result<HullCaseSpec, String> {
        let u = fn_val * (G_STD * s60_l).sqrt();
        let ct_e3 = interp_1d(fn_val, &sri_fn_ct, &sri_ct)?;
        let sink_hl = interp_1d(fn_val, &sri_fn_hl, &sri_hl)?;
        let trim_bd = interp_1d(fn_val, &sri_fn_tr, &sri_tr)?;
        Ok(HullCaseSpec {
            label: label.to_string(),
            brick: "series60_cb060".to_string(),
            fn_val,
            regime: None,
            l: s60_l,
            b: 0.4064,
            t: 0.1626,
            s_wet: s60_s,
            v_ref: s60_v,
            u,
            r_efd_n: ct_e3 * 1.0e-3 * 0.5 * RHO_FW * u * u * s60_s,
            pitch_deg: -trim_bd,
            z_shift: sink_hl * 1.0e-3 * s60_l,
            z_static: 0.0,
            bx0: 0.5 * s60_l,
            cg_x: 0.5 * s60_l,
            x_lo_h: -0.05,
            x_hi_h: 1.06,
        })
    };

    let dsyhs = load_json(repo_root, "validation/literature/dsyhs_yachts.json")?;
    let hs1 = dsyhs["hydrostatics_model_scale"]
        .as_array()
        .ok_or("missing dsyhs hydrostatics")?
        .iter()
        .find(|r| r["Sysser"].as_i64() == Some(1))
        .ok_or("missing DSYHS Sysser 1")?;
    let uci1 = dsyhs["uci_upright_resistance"]["hulls"]
        .as_array()
        .ok_or("missing dsyhs uci hulls")?
        .iter()
        .find(|h| h["uci_hull_index"].as_i64() == Some(1))
        .ok_or("missing DSYHS UCI hull 1")?;
    let uci_pts = uci1["points"].as_array().ok_or("missing DSYHS UCI points")?;
    let uci_fns: Vec<f64> = uci_pts.iter().map(|p| p["Fn"].as_f64().ok_or("missing uci Fn")).collect::<Result<_, _>>()?;
    let uci_rrs: Vec<f64> = uci_pts.iter().map(|p| p["Rr_over_W_e3"].as_f64().ok_or("missing uci Rr")).collect::<Result<_, _>>()?;
    let lwl1 = require_pos_finite(hs1["lwl0"].as_f64().ok_or("missing dsyhs lwl0")?, "dsyhs lwl0")?;
    let volc1 = require_pos_finite(hs1["volc0"].as_f64().ok_or("missing dsyhs volc0")?, "dsyhs volc0")?;
    let sc1 = require_pos_finite(hs1["sc0"].as_f64().ok_or("missing dsyhs sc0")?, "dsyhs sc0")?;
    let uci_rt = |fn_val: f64| -> Result<(f64, f64), String> {
        let u = fn_val * (G_STD * lwl1).sqrt();
        let rr = interp_1d(fn_val, &uci_fns, &uci_rrs)? * 1.0e-3 * (RHO_FW * G_STD * volc1);
        let rf = ittc57_cf(u * lwl1 / 1.139e-6) * 0.5 * RHO_FW * u * u * sc1;
        Ok((u, rr + rf))
    };
    let (u_y30, rt_y30) = uci_rt(0.30)?;
    let (u_y40, rt_y40) = uci_rt(0.40)?;

    let lit_cad = &load_json(repo_root, "validation/literature/literature_validation.json")?["cad_hull_benchmarks"];
    let kcs_meta = &lit_cad["kcs_tokyo_2015"];
    let kcs_l = require_pos_finite(kcs_meta["Lpp_m"].as_f64().ok_or("missing kcs Lpp_m")?, "kcs Lpp_m")?;
    let kcs_b = require_pos_finite(kcs_meta["Bwl_m"].as_f64().ok_or("missing kcs Bwl_m")?, "kcs Bwl_m")?;
    let kcs_t = require_pos_finite(kcs_meta["T_m"].as_f64().ok_or("missing kcs T_m")?, "kcs T_m")?;
    let kcs_s = require_pos_finite(kcs_meta["wetted_surface_m2"].as_f64().ok_or("missing kcs S")?, "kcs S")?;
    let kcs_v = require_pos_finite(kcs_meta["volume_m3"].as_f64().ok_or("missing kcs V")?, "kcs V")?;
    let kcs_pt = kcs_meta["points"]
        .as_array()
        .ok_or("missing kcs points")?
        .iter()
        .find(|p| p["Fn"].as_f64().is_some_and(|f| (f - 0.260).abs() < 1.0e-4))
        .ok_or("missing kcs Fn=0.260 point")?;
    let u_kcs = 0.260 * (G_STD * kcs_l).sqrt();
    let rt_kcs = kcs_pt["Ct_efd_e3"].as_f64().ok_or("missing kcs Ct_efd_e3")? * 1.0e-3 * 0.5 * RHO_FW * u_kcs * u_kcs * kcs_s;

    let dtc_meta = &lit_cad["dtc_el_moctar_2012"];
    let dtc_l = require_pos_finite(dtc_meta["Lpp_m"].as_f64().ok_or("missing dtc Lpp_m")?, "dtc Lpp_m")?;
    let dtc_b = require_pos_finite(dtc_meta["Bwl_m"].as_f64().ok_or("missing dtc Bwl_m")?, "dtc Bwl_m")?;
    let dtc_t = require_pos_finite(dtc_meta["T_m"].as_f64().ok_or("missing dtc T_m")?, "dtc T_m")?;
    let dtc_s = require_pos_finite(dtc_meta["wetted_surface_m2"].as_f64().ok_or("missing dtc S")?, "dtc S")?;
    let dtc_v = require_pos_finite(dtc_meta["volume_m3"].as_f64().ok_or("missing dtc V")?, "dtc V")?;
    let dtc_pt = dtc_meta["points"]
        .as_array()
        .ok_or("missing dtc points")?
        .iter()
        .find(|p| p["Fn"].as_f64().is_some_and(|f| (f - 0.218).abs() < 1.0e-4))
        .ok_or("missing dtc Fn=0.218 point")?;
    let u_dtc = require_pos_finite(dtc_pt["U_m_s"].as_f64().ok_or("missing dtc U_m_s")?, "dtc U_m_s")?;
    let rt_dtc = require_pos_finite(dtc_pt["Rt_efd_N"].as_f64().ok_or("missing dtc Rt_efd_N")?, "dtc Rt_efd_N")?;

    let u_kvl = 0.142 * (G_STD * 5.5172).sqrt();
    let rt_kvl = 4.11e-3 * 0.5 * RHO_FW * u_kvl * u_kvl * 8.084;
    let fr_v = 0.608 * 0.2286_f64.powi(3);
    let fr_r_efd = 0.158 * (RHO_FW * G_STD * fr_v);

    Ok(vec![
        s60_case("Series60_Fn028", 0.280)?,
        s60_case("Series60_Fn0316", 0.316)?,
        HullCaseSpec {
            label: "DSYHS01_Fn030".to_string(),
            brick: "dsyhs_sysser01".to_string(),
            fn_val: 0.300,
            regime: None,
            l: lwl1,
            b: 0.5072,
            t: 0.12704,
            s_wet: sc1,
            v_ref: volc1,
            u: u_y30,
            r_efd_n: rt_y30,
            pitch_deg: 0.0,
            z_shift: 0.0,
            z_static: 0.0,
            bx0: 0.5 * lwl1,
            cg_x: 0.5 * lwl1,
            x_lo_h: -0.18,
            x_hi_h: 1.20,
        },
        HullCaseSpec {
            label: "DSYHS01_Fn040".to_string(),
            brick: "dsyhs_sysser01".to_string(),
            fn_val: 0.400,
            regime: None,
            l: lwl1,
            b: 0.5072,
            t: 0.12704,
            s_wet: sc1,
            v_ref: volc1,
            u: u_y40,
            r_efd_n: rt_y40,
            pitch_deg: 0.0,
            z_shift: 0.0,
            z_static: 0.0,
            bx0: 0.5 * lwl1,
            cg_x: 0.5 * lwl1,
            x_lo_h: -0.18,
            x_hi_h: 1.20,
        },
        HullCaseSpec {
            label: "KCS_Fn0260".to_string(),
            brick: "kcs".to_string(),
            fn_val: 0.260,
            regime: None,
            l: kcs_l,
            b: kcs_b,
            t: kcs_t,
            s_wet: kcs_s,
            v_ref: kcs_v,
            u: u_kcs,
            r_efd_n: rt_kcs,
            pitch_deg: kcs_pt["trim_deg"].as_f64().ok_or("missing kcs trim_deg")?,
            z_shift: 0.01 * kcs_pt["sinkage_cm"].as_f64().ok_or("missing kcs sinkage_cm")?,
            z_static: 0.0,
            bx0: 0.5 * kcs_l,
            cg_x: 0.5 * kcs_l,
            x_lo_h: -0.06,
            x_hi_h: 1.06,
        },
        HullCaseSpec {
            label: "DTC_Fn0218".to_string(),
            brick: "dtc".to_string(),
            fn_val: 0.218,
            regime: None,
            l: dtc_l,
            b: dtc_b,
            t: dtc_t,
            s_wet: dtc_s,
            v_ref: dtc_v,
            u: u_dtc,
            r_efd_n: rt_dtc,
            pitch_deg: -0.10,
            z_shift: -0.009,
            z_static: 0.0,
            bx0: 0.5 * dtc_l,
            cg_x: 0.5 * dtc_l,
            x_lo_h: -0.05,
            x_hi_h: 1.06,
        },
        HullCaseSpec {
            label: "KVLCC2_Fn0142".to_string(),
            brick: "kvlcc2".to_string(),
            fn_val: 0.142,
            regime: None,
            l: 5.5172,
            b: 1.0000,
            t: 0.3586,
            s_wet: 8.084,
            v_ref: 1.6023,
            u: u_kvl,
            r_efd_n: rt_kvl,
            pitch_deg: -0.132,
            z_shift: -0.0055,
            z_static: 0.0,
            bx0: 0.5 * 5.5172,
            cg_x: 0.5 * 5.5172,
            x_lo_h: -0.05,
            x_hi_h: 1.06,
        },
        HullCaseSpec {
            label: "FridsmaA_V4".to_string(),
            brick: "fridsma_a".to_string(),
            fn_val: 3.985 / (G_STD * 1.143).sqrt(),
            regime: None,
            l: 1.143,
            b: 0.2286,
            t: 0.0720,
            s_wet: 0.240,
            v_ref: fr_v,
            u: 3.985,
            r_efd_n: fr_r_efd,
            pitch_deg: 4.0,
            z_shift: 0.015,
            z_static: 0.0,
            bx0: 0.59 * 1.143,
            cg_x: 0.59 * 1.143,
            x_lo_h: -0.05,
            x_hi_h: 1.08,
        },
    ])
}

fn load_wet_transom_cases(repo_root: &Path) -> Result<Vec<HullCaseSpec>, String> {
    let ath = load_json(repo_root, "validation/literature/athena_5365_compendium_2007.json")?;
    let ath_p = &ath["model_particulars"];
    let ath_l = require_pos_finite(ath_p["Lpp_m"].as_f64().ok_or("missing athena Lpp_m")?, "athena Lpp_m")?;
    let ath_b = 0.836_f64;
    let ath_t = require_pos_finite(ath_p["T_hull_m"].as_f64().ok_or("missing athena T_hull_m")?, "athena T")?;
    let ath_v = require_pos_finite(ath_p["displacement_kg"].as_f64().ok_or("missing athena disp")? / 1000.0, "athena V")?;
    let ath_s = 4.12_f64;
    let ath_rows = ath["tables_4_5_6_8_measurements"]
        .as_array()
        .ok_or("missing athena measurements")?;

    let npl = load_json(repo_root, "validation/literature/southampton_npl_r71.json")?;
    let npl_l = require_pos_finite(npl["L_m"].as_f64().ok_or("missing npl L_m")?, "npl L_m")?;
    let npl_4b = &npl["models"]["4b"];
    let npl_b = npl_l / require_pos_finite(npl_4b["LB"].as_f64().ok_or("missing npl LB")?, "npl LB")?;
    let npl_t = npl_b / require_pos_finite(npl_4b["BT"].as_f64().ok_or("missing npl BT")?, "npl BT")?;
    let npl_s = require_pos_finite(npl_4b["area_m2"].as_f64().ok_or("missing npl area_m2")?, "npl S")?;
    let npl_v = require_pos_finite(npl["Cb"].as_f64().ok_or("missing npl Cb")? * npl_l * npl_b * npl_t, "npl V")?;
    let npl_recs = npl["records"].as_array().ok_or("missing npl records")?;

    let dt5415 = &load_json(repo_root, "validation/literature/literature_validation.json")?["cad_hull_benchmarks"]["dtmb_5415"];
    let dt_l = require_pos_finite(dt5415["Lpp_m"].as_f64().ok_or("missing dt5415 Lpp_m")?, "dt5415 L")?;
    let dt_b = require_pos_finite(dt5415["Bwl_m"].as_f64().ok_or("missing dt5415 Bwl_m")?, "dt5415 B")?;
    let dt_t = require_pos_finite(dt5415["T_m"].as_f64().ok_or("missing dt5415 T_m")?, "dt5415 T")?;
    let dt_s = require_pos_finite(dt5415["wetted_surface_m2"].as_f64().ok_or("missing dt5415 S")?, "dt5415 S")?;
    let dt_v = require_pos_finite(dt5415["volume_m3"].as_f64().ok_or("missing dt5415 V")?, "dt5415 V")?;
    let dt_pts = dt5415["points"].as_array().ok_or("missing dt5415 points")?;

    let mut cases = Vec::with_capacity(12);
    for (fn_val, regime) in [
        (0.25_f64, "wet"),
        (0.29, "wet"),
        (0.36, "wet"),
        (0.43, "transitional"),
        (0.62, "dry"),
        (0.72, "dry"),
    ] {
        let r = ath_rows
            .iter()
            .find(|r| r["Fn"].as_f64().is_some_and(|f| ((f * 100.0).round() / 100.0 - fn_val).abs() < 1.0e-6))
            .ok_or_else(|| format!("missing Athena Fn={fn_val:.2}"))?;
        let label = format!("Athena_Fn{fn_val:.2}").replace('.', "");
        cases.push(HullCaseSpec {
            label,
            brick: "athena_5365".to_string(),
            fn_val,
            regime: Some(regime),
            l: ath_l,
            b: ath_b,
            t: ath_t,
            s_wet: ath_s,
            v_ref: ath_v,
            u: require_pos_finite(r["V_model_m_s"].as_f64().ok_or("missing athena V")?, "athena U")?,
            r_efd_n: require_pos_finite(r["mean_kistler_total_N"].as_f64().ok_or("missing athena R")?, "athena R")?,
            pitch_deg: r["trim_bow_up_deg"].as_f64().ok_or("missing athena trim")?,
            z_shift: 0.01 * r["midship_sinkage_cm"].as_f64().ok_or("missing athena sinkage")?,
            z_static: -0.0073,
            bx0: 0.5 * ath_l,
            cg_x: 0.5 * ath_l,
            x_lo_h: -0.04,
            x_hi_h: 1.06,
        });
    }

    for (fn_val, regime) in [
        (0.30_f64, "wet"),
        (0.45, "transitional"),
        (0.60, "dry"),
        (0.80, "dry"),
    ] {
        let r = npl_recs
            .iter()
            .find(|r| {
                r["model"].as_str() == Some("4b")
                    && r["config"].as_str() == Some("mono")
                    && r["Fn"].as_f64().is_some_and(|f| ((f * 100.0).round() / 100.0 - fn_val).abs() < 1.0e-6)
            })
            .ok_or_else(|| format!("missing NPL 4b mono Fn={fn_val:.2}"))?;
        let u = fn_val * (G_STD * npl_l).sqrt();
        let rt = r["CT_e3"].as_f64().ok_or("missing npl CT_e3")? * 1.0e-3 * 0.5 * RHO_FW * u * u * npl_s;
        let label = format!("NPL4b_Fn{fn_val:.2}").replace('.', "");
        cases.push(HullCaseSpec {
            label,
            brick: "npl4b".to_string(),
            fn_val,
            regime: Some(regime),
            l: npl_l,
            b: npl_b,
            t: npl_t,
            s_wet: npl_s,
            v_ref: npl_v,
            u,
            r_efd_n: require_pos_finite(rt, "npl rt")?,
            pitch_deg: r["trim_deg"].as_f64().ok_or("missing npl trim_deg")?,
            z_shift: -0.01 * r["sinkage_pct_T"].as_f64().ok_or("missing npl sinkage")? * npl_t,
            z_static: 0.0,
            bx0: 0.0,
            cg_x: 0.5 * npl_l,
            x_lo_h: -0.05,
            x_hi_h: 1.06,
        });
    }

    for (fn_val, regime, pitch_deg, z_shift) in [
        (0.28_f64, "wet", -0.108_f64, -0.0104_f64),
        (0.41_f64, "dry", 0.420_f64, -0.0040_f64),
    ] {
        let r = dt_pts
            .iter()
            .find(|p| p["Fn"].as_f64().is_some_and(|f| ((f * 100.0).round() / 100.0 - fn_val).abs() < 1.0e-6))
            .ok_or_else(|| format!("missing DTMB 5415 Fn={fn_val:.2}"))?;
        let u = fn_val * (G_STD * dt_l).sqrt();
        let rt = r["Ct_efd_e3"].as_f64().ok_or("missing dt5415 Ct_efd_e3")? * 1.0e-3 * 0.5 * RHO_FW * u * u * dt_s;
        let label = format!("DTMB5415_Fn{fn_val:.2}").replace('.', "");
        cases.push(HullCaseSpec {
            label,
            brick: "dtmb5415".to_string(),
            fn_val,
            regime: Some(regime),
            l: dt_l,
            b: dt_b,
            t: dt_t,
            s_wet: dt_s,
            v_ref: dt_v,
            u,
            r_efd_n: require_pos_finite(rt, "dt5415 rt")?,
            pitch_deg,
            z_shift,
            z_static: 0.0,
            bx0: 0.5 * dt_l,
            cg_x: 0.5 * dt_l,
            x_lo_h: -0.08,
            x_hi_h: 1.06,
        });
    }

    Ok(cases)
}

// =============================================================================
// Suite 6c: Wadlin et al. (1955, NACA 1232) NACA 64_1 A412 Submerged Hydrofoil
// =============================================================================

struct WadlinGeom {
    t_ratio: f64,
    x_t: f64,
    camber: f64,
    x_c: f64,
    ar4_shallow_h_over_c: f64,
}

fn load_wadlin_geom(repo_root: &Path) -> Result<WadlinGeom, String> {
    let wad = load_json(repo_root, "validation/literature/wadlin_1955_naca1232.json")?;
    let pts = wad["table1_naca_641A412_pct_chord"]
        .as_array()
        .ok_or("missing wadlin table1")?;
    let xu: Vec<f64> = pts.iter().map(|p| p["x_upper"].as_f64().ok_or("missing x_upper")).collect::<Result<_, _>>()?;
    let yu: Vec<f64> = pts.iter().map(|p| p["y_upper"].as_f64().ok_or("missing y_upper")).collect::<Result<_, _>>()?;
    let xl: Vec<f64> = pts.iter().map(|p| p["x_lower"].as_f64().ok_or("missing x_lower")).collect::<Result<_, _>>()?;
    let yl: Vec<f64> = pts.iter().map(|p| p["y_lower"].as_f64().ok_or("missing y_lower")).collect::<Result<_, _>>()?;
    let (mut max_t, mut x_t) = (-1.0_f64, 0.0_f64);
    let (mut max_c, mut x_c) = (-1.0_f64, 0.0_f64);
    for i in 0..=1000 {
        let xq = (i as f64) * 0.1;
        let y_up = interp_1d(xq, &xu, &yu)?;
        let y_lo = interp_1d(xq, &xl, &yl)?;
        let t = y_up - y_lo;
        let c = 0.5 * (y_up + y_lo);
        if t > max_t {
            max_t = t;
            x_t = xq / 100.0;
        }
        if c > max_c {
            max_c = c;
            x_c = xq / 100.0;
        }
    }
    let ar4 = wad["models_and_tanks"]["ar4_submergence_h_over_c"]
        .as_array()
        .ok_or("missing wadlin ar4_submergence_h_over_c")?;
    let shallow = require_pos_finite(
        ar4.first().and_then(Value::as_f64).ok_or("empty wadlin ar4 depths")?,
        "wadlin ar4 shallow depth",
    )?;
    Ok(WadlinGeom {
        t_ratio: max_t / 100.0,
        x_t,
        camber: max_c / 100.0,
        x_c,
        ar4_shallow_h_over_c: shallow,
    })
}

fn build_wadlin_grid() -> Result<(StretchedGrid3D, f64, f64), String> {
    let c = 0.2032_f64;
    let dx_fine = c / 24.0;
    let dz_fine = c / 24.0;
    let dy_fine = 0.024_f64;
    let (nx, ny, nz) = (112usize, 64usize, 128usize);
    let (cx, wx, _) = make_stretched_axis_free(nx, -0.10, 0.26, dx_fine, Some(-1.10), Some(2.00), Some(26), None, 1.15, None)?;
    let (cy, wy, _) = make_stretched_axis_free(ny, -0.46, 0.46, dy_fine, Some(-1.15), Some(1.15), None, None, 1.15, Some(0.0))?;
    let (cz, wz, fz) = make_stretched_axis_free(nz, -0.76, 0.06, dz_fine, Some(-2.25), Some(0.55), Some(18), None, 1.18, Some(0.0))?;
    let h_tank = require_pos_finite(-fz[1], "wadlin h_tank")?;
    Ok((StretchedGrid3D { cx, wx, cy, wy, cz, wz }, h_tank, dz_fine))
}

fn run_wadlin_suite(
    opts: &ValidateOptions,
    rt: &Runtime,
    ifoam: &InterfoamSolver,
) -> Result<(CheckLine, Value), String> {
    let t0 = Instant::now();
    let wg = load_wadlin_geom(&opts.repo_root)?;
    let c = 0.2032_f64;
    let half_span = 0.4064_f64;
    let u = 9.144_f64;
    let aoa_deg = 4.0_f64;

    let (sgrid, h_tank, dz_fine) = build_wadlin_grid()?;
    let dims = sgrid.dims();
    let [nx, ny, nz] = dims;
    let n_cells = nx * ny * nz;
    let fnh_tank = u / (G_STD * h_tank).sqrt();
    let dt = 0.28 * dz_fine / u;
    let n_steps = (7.0 * c / (u * dt)).round() as usize;
    let cfg = pack_if_cfg(dt, dz_fine, u, 0.65, 0.78, 0.58);
    let if_dims = pack_if_dims(dims);
    let mut mg = MgScratch::alloc_with_sst(rt, dims, true)?;

    let (sp_in, sp_out) = (16usize, 20usize);
    let mut bc_x = vec![0.0_f64; nx];
    for (i, v) in bc_x.iter_mut().enumerate() {
        if i == 0 || i == nx - 1 {
            *v = 1.0;
        } else if i < sp_in {
            *v = (((sp_in - i) as f64) / (sp_in as f64)).powi(2) * 0.65;
        } else if i >= nx - sp_out {
            *v = (((i - (nx - sp_out) + 1) as f64) / (sp_out as f64)).powi(2) * 0.65;
        }
    }
    let base_st = build_stretched_cells(dims, &sgrid, |ix, iy, iz| -> IfSdfCell {
        let bc = if iy == 0 || iy == ny - 1 || iz == 0 {
            -1.0
        } else if iz == nz - 1 {
            -2.0
        } else {
            bc_x[ix]
        };
        let fl = if bc > -0.5 { 1.0 } else { 0.0 };
        let z = sgrid.cz[iz];
        let dz = sgrid.wz[iz].max(1.0e-6);
        let alpha = (0.5 - z / dz).clamp(0.0, 1.0) * fl;
        let ux = if bc > -0.5 || bc < -1.75 { u } else { 0.0 };
        make_sdf_cell(alpha, 1.0e-5 * fl, G_STD * z, bc, 1.0, 0.0, [ux, 0.0, 0.0], 0.0, [1.0; 3])
    });

    let far_hull = far_away_hull_brick();
    let pose = SdfPoseSpec {
        cg: [0.0; 3],
        pivot: [0.0; 3],
        quat: [1.0, 0.0, 0.0, 0.0],
        demihull_offset: 0.0,
    };
    let planform_area = 2.0 * half_span * c;
    let q_s = 0.5 * 1000.0 * u * u * planform_area;

    let mut rows = Vec::with_capacity(4);
    let mut cl_deep: Option<f64> = None;
    let mut all_ok = true;
    for h_over_c in [3.50_f64, 2.00, 1.00, wg.ar4_shallow_h_over_c] {
        let z_c_foil = -h_over_c * c;
        let foil = SdfFoil3DSpec {
            section: H105SectionSpec {
                thickness: wg.t_ratio,
                x_thickness: wg.x_t,
                camber: wg.camber,
                x_camber: wg.x_c,
                ..Default::default()
            },
            span_min: 0.0,
            span_max: half_span,
            chord_root: c,
            chord_tip: c,
            sweep_tip: 0.0,
            dihedral_tip: 0.0,
            twist_root_deg: aoa_deg,
            twist_tip_deg: aoa_deg,
            d_thickness_tip: 0.0,
            d_camber_tip: 0.0,
            tip_radius: 0.005,
            cap_min: false,
            mount_origin: [-0.25 * c, 0.0, z_c_foil],
            mount_quat: [1.0, 0.0, 0.0, 0.0],
            sym_axis: 1,
            sym_value: 0.0,
            demi_off: 0.0,
            csg_op: 0,
            smooth_k: 0.0,
            active: true,
        };
        let body = InterfoamBodyKind::Craft {
            brick: Some(far_hull.clone()),
            foils: vec![foil],
        };
        let baked = ifoam.bake_stretched_sdf_geom(&base_st, &sgrid, 0.0, &body, &pose)?;
        let mut grid = zero_solid_vel(rt, &baked)?;
        drop(baked);

        // Rest buoyancy tare
        let mut rest_host = grid.to_vec();
        for sc in &mut rest_host {
            sc._1._2._1 = ifg::Vec3 { x: 0.0, y: 0.0, z: 0.0 };
        }
        let rest_buf = rt.buffer_from_slice(&rest_host).map_err(|e| e.to_string())?;
        let fz_rest = ifoam.read_stretched_forces(&rest_buf, if_dims, cfg)?.fz_n;
        drop(rest_buf);
        drop(rest_host);

        let mut kw = rt.alloc_zeroed::<ifg::Complex>(n_cells).map_err(|e| e.to_string())?;
        let t_run = Instant::now();
        ifoam.step_stretched_sdf_n(
            &mut grid,
            Some(&mut kw),
            if_dims,
            cfg,
            &mut mg,
            InterfoamTurbulence::Sst,
            InterfoamPressureSolver::Mg5,
            InterfoamVofScheme::MycPlic,
            n_steps,
        )?;
        let run_s = t_run.elapsed().as_secs_f64().max(1.0e-6);
        let mcups = ((n_cells as f64) * (n_steps as f64)) / (run_s * 1.0e6);
        let final_host = grid.to_vec();
        check_if_cells_finite(&final_host, &format!("wadlin_h{h_over_c:.2}"))?;
        let d_out = ifoam.read_stretched_forces(&grid, if_dims, cfg)?;
        let lift_dyn = d_out.fz_n - fz_rest;
        let drag_dyn = d_out.fx_n;
        if !lift_dyn.is_finite() || !drag_dyn.is_finite() {
            return Err(format!("wadlin h/c={h_over_c:.2} produced non-finite forces"));
        }
        let cl = lift_dyn / q_s;
        let cd = drag_dyn / q_s;
        let deep = *cl_deep.get_or_insert(cl);
        let ratio = if deep.abs() > 1.0e-6 { cl / deep } else { 0.0 };
        let biplane = (1.0 + 16.0 * h_over_c * h_over_c) / (2.0 + 16.0 * h_over_c * h_over_c);
        if ![cl, cd, ratio].into_iter().all(f64::is_finite) {
            all_ok = false;
        }
        rows.push(json!({
            "h_over_c": h_over_c,
            "CL": cl,
            "CD": cd,
            "CL_ratio": ratio,
            "biplane_theory_ratio": biplane,
            "mcups": mcups,
        }));
    }

    let check = CheckLine::check(
        all_ok && rows.len() == 4,
        format!(
            "Wadlin NACA 641A412 112x64x128 ({:.1}s): Fn_h={fnh_tank:.3}, 4 depths",
            t0.elapsed().as_secs_f64()
        ),
    );
    Ok((
        check,
        json!({
            "chord_m": c,
            "AR": 4.0,
            "aoa_deg": aoa_deg,
            "U_m_s": u,
            "Fn_h": (fnh_tank * 1000.0).round() / 1000.0,
            "grid": format!("{nx}x{ny}x{nz}"),
            "depths": rows,
        }),
    ))
}

// =============================================================================
// Suite 7: 3D Two-Phase 2-DOF Regular Head-Wave Seakeeping (`144x40x40` Basin)
// =============================================================================

struct HullBasin {
    runner: SkStretchedFsiRunner,
    sgrid: StretchedGrid3D,
    wx_sp: Vec<f64>,
    wy_sp: Vec<f64>,
    l: f64,
    b: f64,
    t: f64,
    f: f64,
    vcg: f64,
    mass_full: f64,
    i55_full: f64,
    dx_f: f64,
    dz_f: f64,
    dx_ref: f64,
    eps_sdf: f64,
    water_depth: f64,
    fz_tare: f64,
    my_tare: f64,
}

#[allow(clippy::too_many_arguments)]
fn build_sk_basin_grid(
    l: f64,
    b: f64,
    t: f64,
    f: f64,
    lcg: f64,
    amp_max: f64,
) -> Result<(StretchedGrid3D, f64, f64, f64, f64), String> {
    let (nx, ny, nz) = (144usize, 40usize, 40usize);
    let dx_f = l / 56.0;
    let dy_f = (b / 9.0).min(dx_f);
    let dz_f = (t / 4.0).max(0.65 * dx_f).min(dx_f);
    let z_lo_f = -(1.20 * t).max(2.0 * amp_max);
    let z_hi_f = (0.70 * f).max(2.0 * amp_max);
    let (cx, wx, _) = make_stretched_axis_free(
        nx,
        -lcg - 0.10 * l,
        (l - lcg) + 0.10 * l,
        dx_f,
        Some(-2.2 * l),
        Some(2.4 * l),
        Some(36),
        None,
        1.10,
        None,
    )?;
    let (cy, wy, _) = make_stretched_axis_free(
        ny,
        -0.75 * b,
        0.75 * b,
        dy_f,
        Some(-1.5 * l),
        Some(1.5 * l),
        None,
        None,
        1.22,
        Some(0.0),
    )?;
    let (cz, wz, fz) = make_stretched_axis_free(
        nz,
        z_lo_f,
        z_hi_f,
        dz_f,
        Some(-1.1 * l),
        Some(0.5 * l),
        Some(18),
        None,
        1.22,
        Some(0.0),
    )?;
    let water_depth = require_pos_finite(-fz[1], "sk basin water_depth")?;
    Ok((StretchedGrid3D { cx, wx, cy, wy, cz, wz }, water_depth, dx_f, dy_f, dz_f))
}

impl HullBasin {
    #[allow(clippy::too_many_arguments)]
    fn new(
        opts: &ValidateOptions,
        rt: &Runtime,
        brick_name: &str,
        l: f64,
        b: f64,
        t: f64,
        f: f64,
        lcg: f64,
        vcg: f64,
        mass_full: f64,
        kyy: f64,
        amp_max: f64,
    ) -> Result<Self, String> {
        let bk_raw = load_brick(&opts.repo_root, brick_name)?;
        let bk_sh = shift_brick_origin(&bk_raw, -lcg, 0.0, -vcg);
        let (sgrid, water_depth, dx_f, dy_f, dz_f) = build_sk_basin_grid(l, b, t, f, lcg, amp_max)?;
        let dims = sgrid.dims();
        let [nx, ny, _nz] = dims;
        let dx_ref = dx_f.min(dy_f).min(dz_f);
        let eps_sdf = 0.85 * dx_ref;

        let mut wx_sp = vec![0.0_f64; nx];
        for (i, v) in wx_sp.iter_mut().enumerate() {
            if i <= 2 || i >= nx - 3 {
                *v = 1.0;
            } else if i < 20 {
                *v = ((20.0 - (i as f64)) / 18.0).powi(2);
            } else if i >= nx - 20 {
                *v = (((i as f64) - ((nx - 21) as f64)) / 18.0).powi(2);
            }
        }
        let mut wy_sp = vec![0.0_f64; ny];
        for j in 1..(ny - 1) {
            if j < 8 {
                wy_sp[j] = ((8.0 - (j as f64)) / 7.0).powi(2);
            } else if j >= ny - 8 {
                wy_sp[j] = (((j as f64) - ((ny - 9) as f64)) / 7.0).powi(2);
            }
        }

        let runner = SkStretchedFsiRunner::new(rt, &bk_sh, dims, 0.0)?;
        let mut basin = Self {
            runner,
            sgrid,
            wx_sp,
            wy_sp,
            l,
            b,
            t,
            f,
            vcg,
            mass_full,
            i55_full: mass_full * kyy * kyy,
            dx_f,
            dz_f,
            dx_ref,
            eps_sdf,
            water_depth,
            fz_tare: 0.0,
            my_tare: 0.0,
        };

        // 2-step static rest tare calibration
        let cal_cells = basin.build_tank(0.0, 0.0, 0.0, 0.0);
        let cal = basin.runner.run_implicit_fsi(
            &cal_cells,
            &SkImplicitFsiConfig {
                steps: 2,
                dof_mask: 0,
                dt: 0.005 * l.sqrt(),
                dx_ref,
                u_inf: 0.0,
                w_amp_target: 0.0,
                w_kx: 0.0,
                w_ky: 0.0,
                w_om0: 0.0,
                omega_e: 0.0,
                water_depth,
                hull_dims: [l, b, t, f, 0.0],
                eps_sdf,
                z_cg0: vcg,
                mass_full,
                i44_full: 1.0,
                i55_full: basin.i55_full,
                fz_tare: 0.0,
                my_tare: 0.0,
                init_roll_rad: 0.0,
                init_pitch_rad: 0.0,
                init_yaw_rad: 0.0,
                gamma_r: 1.0,
                ramp_steps: 0,
                free_step: None,
                fsi_iters: 0,
            },
        )?;
        let row = cal.rows.last().ok_or_else(|| format!("empty rest cal for {brick_name}"))?;
        basin.fz_tare = row.fz_n;
        basin.my_tare = row.my_nm;
        Ok(basin)
    }

    fn build_tank(&self, u_val: f64, w_a: f64, w_kx: f64, w_om0: f64) -> Vec<SkSCell> {
        let [nx, ny, nz] = self.sgrid.dims();
        let k_safe = w_kx.abs().max(1.0e-4);
        let kh_safe = (k_safe * self.water_depth).max(0.05);
        let e0 = (-2.0 * kh_safe).exp();
        let inv_1_m_e0 = 1.0 / (1.0 - e0).max(1.0e-6);
        let mut cells = Vec::with_capacity(nx * ny * nz);
        for ix in 0..nx {
            let x = self.sgrid.cx[ix];
            let (sp, cp) = (w_kx * x).sin_cos();
            let eta = w_a * cp + 0.5 * k_safe * (w_a * w_a) * (2.0 * cp * cp - 1.0);
            for iy in 0..ny {
                let y = self.sgrid.cy[iy];
                let w_perim = self.wx_sp[ix].max(self.wy_sp[iy]);
                for iz in 0..nz {
                    let z = self.sgrid.cz[iz];
                    let dz_c = self.sgrid.wz[iz].max(1.0e-6);
                    // Matches Python `bc[:, :, nz - 1] = -2.0` assigned last
                    let bc = if iz == nz - 1 {
                        -2.0
                    } else if iy == 0 || iy == ny - 1 || iz == 0 {
                        -1.25
                    } else {
                        w_perim
                    };
                    let fl = if bc > -1.125 { 1.0 } else { 0.0 };
                    let a_wave = (0.5 + (eta - z) / dz_c).clamp(0.0, 1.0);
                    let zw = (z - eta).min(0.0);
                    let sz = (zw + self.water_depth).clamp(0.0, self.water_depth);
                    let ep = (k_safe * (sz - self.water_depth)).exp();
                    let em = (-k_safe * (sz + self.water_depth)).exp();
                    let du_w = w_a * w_om0 * ((ep + em) * inv_1_m_e0) * cp;
                    let w_w = w_a * w_om0 * ((ep - em) * inv_1_m_e0) * sp;
                    let p_w = a_wave * eta * ((ep + em) / (1.0 + e0)) * (1000.0 * G_STD);
                    let ux = if bc < -1.75 { u_val } else { (u_val + du_w) * fl };
                    let mut sc = make_sk_scell(
                        (a_wave * fl) as f32,
                        (1.0e-5 * fl) as f32,
                        bc as f32,
                        [x as f32, y as f32, z as f32],
                        [ux as f32, 0.0, (w_w * fl) as f32],
                        [
                            self.sgrid.wx[ix] as f32,
                            self.sgrid.wy[iy] as f32,
                            self.sgrid.wz[iz] as f32,
                        ],
                    );
                    sc._1._1._2.re = 1.0;
                    sc._1._2._2._2._1.x = (p_w * fl) as f32;
                    sc._1._2._2._2._1.y = (p_w * fl) as f32;
                    cells.push(sc);
                }
            }
        }
        cells
    }

    fn run_case(
        &mut self,
        tag: &str,
        u: f64,
        lam_over_l: Option<f64>,
        amp_m: f64,
        t_end_override: Option<f64>,
    ) -> Result<(Map<String, Value>, Vec<SkImplicitFsiRow>, f64, f64), String> {
        let cfl_fac = if (u / (G_STD * self.l).sqrt()) > 0.6 { 0.14 } else { 0.24 };
        let u_eff = require_pos_finite(u, &format!("{tag} u"))?.max(0.5);
        let (w_kx, w_om0, w_ome, t_e, dt, n_steps) = match lam_over_l {
            None => {
                let dt = require_pos_finite(
                    (cfl_fac * self.dx_f / u_eff).min(0.012 * self.l.sqrt()),
                    &format!("{tag} calm dt"),
                )?;
                let t_tgt = require_pos_finite(
                    t_end_override.unwrap_or(3.5 * self.l / u_eff),
                    &format!("{tag} t_target"),
                )?;
                let ns = ((t_tgt / dt).round() as usize).clamp(350, 6000);
                (0.0, 0.0, 0.0, 1.5 * self.l / u_eff, dt, ns)
            }
            Some(lam_l) => {
                let lam_l = require_pos_finite(lam_l, &format!("{tag} lam_over_L"))?;
                let amp_pos = require_pos_finite(amp_m, &format!("{tag} amp_m"))?;
                let lam = lam_l * self.l;
                let kx = 2.0 * PI / lam;
                let om0 = (G_STD * kx * (kx * self.water_depth).tanh()).sqrt();
                let ome = om0 + kx * u;
                let te = 2.0 * PI / ome;
                let w_est = require_pos_finite(2.5 * om0 * amp_pos, &format!("{tag} w_est"))?.max(0.35);
                let dt = require_pos_finite(
                    (cfl_fac * self.dx_f / u_eff)
                        .min(0.22 * self.dz_f / w_est)
                        .min(0.012 * self.l.sqrt()),
                    &format!("{tag} wave dt"),
                )?;
                let ns = ((5.0 * te / dt).round() as usize).clamp(350, 6000);
                (kx, om0, ome, te, dt, ns)
            }
        };

        let init_cells = self.build_tank(u, amp_m, w_kx, w_om0);
        let trace = self.runner.run_implicit_fsi(
            &init_cells,
            &SkImplicitFsiConfig {
                steps: n_steps,
                dof_mask: 20,
                dt,
                dx_ref: self.dx_ref,
                u_inf: u,
                w_amp_target: amp_m,
                w_kx,
                w_ky: 0.0,
                w_om0,
                omega_e: w_ome,
                water_depth: self.water_depth,
                hull_dims: [self.l, self.b, self.t, self.f, 0.0],
                eps_sdf: self.eps_sdf,
                z_cg0: self.vcg,
                mass_full: self.mass_full,
                i44_full: 1.0,
                i55_full: self.i55_full,
                fz_tare: self.fz_tare,
                my_tare: self.my_tare,
                init_roll_rad: 0.0,
                init_pitch_rad: 0.0,
                init_yaw_rad: 0.0,
                gamma_r: 1.0,
                ramp_steps: 0,
                free_step: Some(20),
                fsi_iters: 6,
            },
        )?;

        let mut out = Map::new();
        out.insert("tag".to_string(), json!(tag));
        let t_end = trace.rows.last().ok_or("empty seakeeping trace")?.t_s;
        if let Some(lam_l) = lam_over_l {
            let t_lo = t_end - 2.0 * t_e;
            let (mut ts, mut hv, mut pt_rad, mut fx) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for r in &trace.rows {
                if r.t_s >= t_lo {
                    ts.push(r.t_s);
                    hv.push(r.heave_m);
                    pt_rad.push(r.pitch_deg.to_radians());
                    fx.push(r.fx_n);
                }
            }
            let ch = harmonic_1st_fit(&ts, &hv, w_ome)?;
            let cp = harmonic_1st_fit(&ts, &pt_rad, w_ome)?;
            let rao_h = ch[1].hypot(ch[2]) / amp_m.max(1.0e-9);
            let rao_p = cp[1].hypot(cp[2]) / (w_kx * amp_m).max(1.0e-9);
            let fx_dc = harmonic_dc_fit(&ts, &fx, w_ome)?;
            out.insert("lam_over_L".to_string(), json!(lam_l));
            out.insert("rao_heave".to_string(), json!(rao_h));
            out.insert("rao_pitch".to_string(), json!(rao_p));
            out.insert("mean_fx_N".to_string(), json!(fx_dc));
            out.insert("mean_heave_mm".to_string(), json!(ch[0] * 1.0e3));
            out.insert("mean_pitch_deg".to_string(), json!(cp[0].to_degrees()));
        } else {
            let t_lo = 0.70 * t_end;
            let (mut n, mut fx, mut hv, mut pt) = (0.0_f64, 0.0, 0.0, 0.0);
            for r in &trace.rows {
                if r.t_s >= t_lo {
                    fx += r.fx_n;
                    hv += r.heave_m * 1.0e3;
                    pt += r.pitch_deg;
                    n += 1.0;
                }
            }
            if n <= 0.0 {
                return Err(format!("{tag}: empty calm tail"));
            }
            out.insert("mean_fx_N".to_string(), json!(fx / n));
            out.insert("mean_heave_mm".to_string(), json!(hv / n));
            out.insert("mean_pitch_deg".to_string(), json!(pt / n));
        }
        Ok((out, trace.rows, w_ome, t_e))
    }
}

fn run_seakeeping_suite(
    opts: &ValidateOptions,
    rt: &Runtime,
    sk_hulls: (bool, bool, bool),
) -> Result<(Vec<CheckLine>, Value), String> {
    let (run_kcs, run_s175, run_fridsma) = sk_hulls;
    let mut checks = Vec::new();
    let mut results = Map::new();

    // 7a. KCS Case 2.10 Regular Head Waves
    if run_kcs {
        let t0 = Instant::now();
        let kcs_lit = load_json(&opts.repo_root, "validation/literature/t2015_kcs_seakeeping.json")?;
        let (l_k, b_k, t_k, f_k, v_k, s_k) = (7.2786_f64, 1.0190, 0.3418, 0.25, 1.6490, 9.4379);
        let u_k = 0.261 * (G_STD * l_k).sqrt();
        let q_k = 0.5 * 1000.0 * u_k * u_k * s_k;
        let cases_arr = kcs_lit["case_2_10_head_waves"]["cases"]
            .as_array()
            .ok_or("missing kcs case_2_10 cases")?;
        let mut specs = Vec::new();
        let mut max_amp = 0.0_f64;
        for cname in ["C2", "C3", "C4", "C5"] {
            let cd = cases_arr
                .iter()
                .find(|c| c["case"].as_str() == Some(cname))
                .ok_or_else(|| format!("missing KCS case {cname}"))?;
            let lam_l = require_pos_finite(cd["lambda_over_Lpp"].as_f64().ok_or("missing kcs lam/L")?, "kcs lam/L")?;
            let k_val = 2.0 * PI / (lam_l * l_k);
            let ak = require_pos_finite(cd["Ak"].as_f64().ok_or("missing kcs Ak")?, "kcs Ak")?;
            let amp = ak / k_val;
            max_amp = max_amp.max(amp);
            specs.push((cname, cd, lam_l, amp));
        }
        let mut basin = HullBasin::new(
            opts, rt, "kcs", l_k, b_k, t_k, f_k, 0.5148 * l_k, 0.0, 1000.0 * v_k, 0.252 * l_k, max_amp,
        )?;
        let t_calm = (3.5 * l_k / u_k).max(11.0);
        let (mut c0_map, c0_rows, _, _) = basin.run_case("kcs_C0", u_k, None, 0.0, Some(t_calm))?;
        let c0_ts: Vec<f64> = c0_rows.iter().map(|r| r.t_s).collect();
        let c0_fx: Vec<f64> = c0_rows.iter().map(|r| r.fx_n).collect();
        let c0_mean_fx = c0_map["mean_fx_N"].as_f64().ok_or("missing c0 mean_fx_N")?;
        c0_map.insert("CT_e3".to_string(), json!(c0_mean_fx / q_k * 1.0e3));
        c0_map.insert("efd_CT_e3".to_string(), json!(3.835));
        let mut kcs_rows = vec![Value::Object(c0_map)];
        let mut kcs_ok = c0_mean_fx.is_finite();

        for (cname, cd, lam_l, amp) in specs {
            let (mut res_m, w_rows, w_ome, t_e) =
                basin.run_case(&format!("kcs_{cname}"), u_k, Some(lam_l), amp, None)?;
            let t_end = w_rows.last().ok_or("empty kcs wave rows")?.t_s;
            let t_lo = t_end - 2.0 * t_e;
            let mut ts_m = Vec::new();
            let mut diff_fx = Vec::new();
            for r in &w_rows {
                if r.t_s >= t_lo {
                    let fx_c = interp_1d(r.t_s, &c0_ts, &c0_fx)?;
                    ts_m.push(r.t_s);
                    diff_fx.push(r.fx_n - fx_c);
                }
            }
            let r_aw = harmonic_dc_fit(&ts_m, &diff_fx, w_ome)?;
            let efd_s = &cd["efd_time_history_summary"];
            let efd_h = efd_s["heave"]["amp_1st"].as_f64().ok_or("missing kcs efd heave")?;
            let efd_p = efd_s["pitch"]["amp_1st"].as_f64().ok_or("missing kcs efd pitch")?;
            let efd_dct = (efd_s["ct"]["mean_0th"].as_f64().ok_or("missing kcs efd ct")? - 0.003835) * 1.0e3;
            let pred_dct = r_aw / q_k * 1.0e3;
            if !pred_dct.is_finite()
                || !res_m["rao_heave"].as_f64().is_some_and(f64::is_finite)
                || !res_m["rao_pitch"].as_f64().is_some_and(f64::is_finite)
            {
                kcs_ok = false;
            }
            res_m.insert("efd_heave_rao".to_string(), json!(efd_h));
            res_m.insert("efd_pitch_rao".to_string(), json!(efd_p));
            res_m.insert("pred_dCT_e3".to_string(), json!(pred_dct));
            res_m.insert("efd_dCT_e3".to_string(), json!(efd_dct));
            kcs_rows.push(Value::Object(res_m));
        }
        checks.push(CheckLine::check(
            kcs_ok && kcs_rows.len() == 5,
            format!("Seakeeping KCS Case 2.10 ({:.1}s): C0 + C2..C5", t0.elapsed().as_secs_f64()),
        ));
        results.insert("kcs_case_2_10".to_string(), Value::Array(kcs_rows));
    }

    // 7b. ITTC S-175 1:50 Model Scale
    if run_s175 {
        let t0 = Instant::now();
        let s175_lit = load_json(&opts.repo_root, "validation/literature/s175_container_ship.json")?;
        let ft = &s175_lit["ittc_seakeeping_conditions"]["fujii_takahashi_1975_head_waves_Fn0275"];
        let (l_s, b_s, t_s, f_s, v_s) = (3.50_f64, 0.508, 0.190, 0.118, 0.1918);
        let fn_s = require_pos_finite(ft["Fn"].as_f64().ok_or("missing s175 Fn")?, "s175 Fn")?;
        let u_s = fn_s * (G_STD * l_s).sqrt();
        let h_ov_lam = require_pos_finite(ft["H_over_lambda"].as_f64().ok_or("missing s175 H_over_lambda")?, "s175 H_over_lambda")?;
        let pts = ft["points"].as_array().ok_or("missing s175 points")?;
        let mut max_amp = 0.0_f64;
        for pt in pts {
            let lam_l = require_pos_finite(pt["lambda_over_Lpp"].as_f64().ok_or("missing s175 lam/L")?, "s175 lam/L")?;
            max_amp = max_amp.max(0.5 * h_ov_lam * lam_l * l_s);
        }
        let mut basin = HullBasin::new(
            opts, rt, "s175", l_s, b_s, t_s, f_s, 0.5146 * l_s, 0.0, 1000.0 * v_s, 0.24 * l_s, max_amp,
        )?;
        let mut s175_rows = Vec::with_capacity(pts.len());
        let mut s175_ok = true;
        for pt in pts {
            let lam_l = pt["lambda_over_Lpp"].as_f64().ok_or("missing s175 lam/L")?;
            let ref_h = pt["heave_rao_z_over_A"].as_f64().ok_or("missing s175 ref heave")?;
            let ref_p = pt["pitch_rao_th_over_kA"].as_f64().ok_or("missing s175 ref pitch")?;
            let amp = 0.5 * h_ov_lam * lam_l * l_s;
            let (mut res_m, _, _, _) =
                basin.run_case(&format!("s175_{lam_l:.1}"), u_s, Some(lam_l), amp, None)?;
            if !res_m["rao_heave"].as_f64().is_some_and(f64::is_finite)
                || !res_m["rao_pitch"].as_f64().is_some_and(f64::is_finite)
            {
                s175_ok = false;
            }
            res_m.insert("ittc_ref_heave".to_string(), json!(ref_h));
            res_m.insert("ittc_ref_pitch".to_string(), json!(ref_p));
            s175_rows.push(Value::Object(res_m));
        }
        checks.push(CheckLine::check(
            s175_ok && !s175_rows.is_empty(),
            format!("Seakeeping ITTC S-175 ({:.1}s): {} head-wave cases", t0.elapsed().as_secs_f64(), s175_rows.len()),
        ));
        results.insert("s175_head_waves".to_string(), Value::Array(s175_rows));
    }

    // 7c. Fridsma (1969) Model A Planing Hull
    if run_fridsma {
        let t0 = Instant::now();
        let fr_lit = load_json(&opts.repo_root, "validation/literature/fridsma_planing_series.json")?;
        let (l_f, b_f, t_f, f_f) = (1.143_f64, 0.2286_f64, 0.0521_f64, 0.091_f64);
        let v_f = 0.608 * b_f.powi(3);
        let u_f = 3.985_f64;
        let w_f = 1000.0 * G_STD * v_f;
        let amp_f = 0.5 * 0.111 * b_f;
        let mut basin = HullBasin::new(
            opts, rt, "fridsma_a", l_f, b_f, t_f, f_f, 0.59 * l_f, 0.02, 1000.0 * v_f, 0.251 * l_f, amp_f,
        )?;
        let (mut c0_m, _, _, _) = basin.run_case("fridsma_calm", u_f, None, 0.0, None)?;
        let c0_fx = c0_m["mean_fx_N"].as_f64().ok_or("missing fridsma calm fx")?;
        c0_m.insert("R_over_Delta".to_string(), json!(c0_fx / w_f));
        c0_m.insert("efd_R_over_Delta".to_string(), json!(0.158));
        c0_m.insert("efd_trim_deg".to_string(), json!(4.0));
        let mut fr_rows = vec![Value::Object(c0_m)];
        let mut fr_ok = c0_fx.is_finite();

        let t2 = fr_lit["table2_regular_head_waves"]
            .as_array()
            .ok_or("missing fridsma table2")?;
        for lam_l in [2.0_f64, 3.0, 4.0] {
            let efd = t2
                .iter()
                .find(|r| {
                    r["config"].as_str() == Some("A")
                        && r["H_over_b"].as_f64().is_some_and(|hb| (hb - 0.111).abs() < 0.01)
                        && r["lambda_over_L"].as_f64().is_some_and(|l| (l - lam_l).abs() < 1.0e-6)
                })
                .ok_or_else(|| format!("missing Fridsma Config A lam/L={lam_l}"))?;
            let (mut res_m, _, _, _) =
                basin.run_case(&format!("fridsma_l{lam_l:.0}"), u_f, Some(lam_l), amp_f, None)?;
            let rw_d = res_m["mean_fx_N"].as_f64().ok_or("missing fridsma wave fx")? / w_f;
            if !rw_d.is_finite()
                || !res_m["rao_heave"].as_f64().is_some_and(f64::is_finite)
                || !res_m["rao_pitch"].as_f64().is_some_and(f64::is_finite)
            {
                fr_ok = false;
            }
            res_m.insert("Rw_over_Delta".to_string(), json!(rw_d));
            res_m.insert("efd_Rw_over_Delta".to_string(), json!(efd["Rw_over_Delta"].as_f64().ok_or("missing fridsma efd Rw")?));
            res_m.insert("efd_heave_rao".to_string(), json!(efd["heave_over_H"].as_f64().ok_or("missing fridsma efd heave")?));
            res_m.insert("efd_pitch_rao".to_string(), json!(efd["pitch_rao_slope"].as_f64().ok_or("missing fridsma efd pitch")?));
            fr_rows.push(Value::Object(res_m));
        }
        checks.push(CheckLine::check(
            fr_ok && fr_rows.len() == 4,
            format!("Seakeeping Fridsma Model A ({:.1}s): calm + 3 head waves", t0.elapsed().as_secs_f64()),
        ));
        results.insert("fridsma_a_waves".to_string(), Value::Array(fr_rows));
    }

    Ok((checks, Value::Object(results)))
}

/// Fast brick-free CPU/Metal smoke test for `bazel test //crates/lam-validate:lam_validate_test`.
pub fn run_smoke(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    let hull_cases = load_interfoam_hull_cases(&opts.repo_root)?;
    let transom_cases = load_wet_transom_cases(&opts.repo_root)?;
    let wg = load_wadlin_geom(&opts.repo_root)?;
    let (wad_g, wad_h, _) = build_wadlin_grid()?;
    let wad_fnh = 9.144 / (G_STD * wad_h).sqrt();
    let (ow_kcs, kcs_h, _) = build_open_water_hull_grid([128, 48, 40], 7.2786, 1.019, 0.3418, 2.1966, -0.06, 1.06)?;
    let (sk_kcs, sk_h, _, _, _) = build_sk_basin_grid(7.2786, 1.019, 0.3418, 0.25, 0.5148 * 7.2786, 0.08)?;

    let spec_ok = hull_cases.len() == 8
        && transom_cases.len() == 12
        && (wg.t_ratio - 0.1218).abs() < 0.005
        && (wg.camber - 0.0192).abs() < 0.003
        && wad_g.dims() == [112, 64, 128]
        && wad_fnh > 2.0
        && ow_kcs.dims() == [128, 48, 40]
        && kcs_h > 4.0
        && sk_kcs.dims() == [144, 40, 40]
        && sk_h > 6.0;

    // Coarse brick-free 2-step craft-foil + frozen-VOF projection + viscous-split smoke check
    let rt = Runtime::new(if opts.bench_gpu { Backend::Metal } else { opts.backend })
        .map_err(|e| e.to_string())?;
    let ifoam = InterfoamSolver::new(&rt)?;
    let dims = [16usize, 8, 8];
    let n_cells = dims[0] * dims[1] * dims[2];
    let sg = StretchedGrid3D::uniform(dims, [-0.4, -0.2, -0.3], 0.05);
    let base = build_open_water_if_base(&sg, 0.4, 2.0);
    let foil = SdfFoil3DSpec {
        section: H105SectionSpec {
            thickness: wg.t_ratio,
            x_thickness: wg.x_t,
            camber: wg.camber,
            x_camber: wg.x_c,
            ..Default::default()
        },
        span_min: 0.0,
        span_max: 0.15,
        chord_root: 0.15,
        chord_tip: 0.15,
        twist_root_deg: 4.0,
        twist_tip_deg: 4.0,
        tip_radius: 0.004,
        cap_min: false,
        mount_origin: [-0.04, 0.0, -0.10],
        mount_quat: [1.0, 0.0, 0.0, 0.0],
        sym_axis: 1,
        sym_value: 0.0,
        active: true,
        ..Default::default()
    };
    let body = InterfoamBodyKind::Craft {
        brick: Some(far_away_hull_brick()),
        foils: vec![foil],
    };
    let pose = SdfPoseSpec {
        cg: [0.0; 3],
        pivot: [0.0; 3],
        quat: [1.0, 0.0, 0.0, 0.0],
        demihull_offset: 0.0,
    };
    let if_dims = pack_if_dims(dims);
    let cfg = pack_if_cfg(0.002, 0.05, 2.0, 0.65, 0.78, 0.58);
    let mut mg = MgScratch::alloc_with_sst(&rt, dims, true)?;
    let baked = ifoam.bake_stretched_sdf_geom(&base, &sg, 0.0, &body, &pose)?;
    let mut grid = zero_solid_vel(&rt, &baked)?;
    ifoam.project_frozen_vof_n(&mut grid, if_dims, cfg, &mut mg, 2)?;
    let mut kw = rt.alloc_zeroed::<ifg::Complex>(n_cells).map_err(|e| e.to_string())?;
    ifoam.step_stretched_sdf_n(
        &mut grid,
        Some(&mut kw),
        if_dims,
        cfg,
        &mut mg,
        InterfoamTurbulence::Sst,
        InterfoamPressureSolver::Mg5,
        InterfoamVofScheme::MycPlic,
        2,
    )?;
    let host = grid.to_vec();
    check_if_cells_finite(&host, "lit_viscous_smoke")?;
    let d_tot = ifoam.read_stretched_forces(&grid, if_dims, cfg)?;
    let fx_v = eval_viscous_fx(&rt, &ifoam, &host, if_dims, cfg)?;
    let solver_ok = d_tot.fx_n.is_finite() && d_tot.fz_n.is_finite() && fx_v.is_finite();

    Ok((
        rt.backend().to_string(),
        vec![
            CheckLine::check(
                spec_ok,
                format!(
                    "Smoke lit_viscous specs & grids: {} hulls, {} transoms, Wadlin t/c={:.4} Fn_h={wad_fnh:.2}",
                    hull_cases.len(),
                    transom_cases.len(),
                    wg.t_ratio
                ),
            ),
            CheckLine::check(
                solver_ok,
                format!("Smoke lit_viscous craft+proj+SST_PLIC+visc_split: Fx={:.3e} N, Fx_v={fx_v:.3e} N", d_tot.fx_n),
            ),
        ],
        json!({ "suite": "lit_viscous_smoke" }),
    ))
}

/// Full expanded viscous & seakeeping empirical literature validation suite (`lit_viscous`).
pub fn run(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    let mask = match std::env::var("LAM_LIT_VISCOUS_ONLY") {
        Ok(raw) => parse_only_str(&raw)?,
        Err(std::env::VarError::NotPresent) => SuiteMask::all(),
        Err(std::env::VarError::NotUnicode(_)) => {
            return Err("LAM_LIT_VISCOUS_ONLY is not valid UTF-8".to_string());
        }
    };
    let sk_hulls = match std::env::var("LAM_LIT_VISCOUS_SK_HULLS") {
        Ok(raw) => parse_sk_hulls(&raw)?,
        Err(std::env::VarError::NotPresent) => (true, true, true),
        Err(std::env::VarError::NotUnicode(_)) => {
            return Err("LAM_LIT_VISCOUS_SK_HULLS is not valid UTF-8".to_string());
        }
    };
    let case_filter = parse_optional_case_filter()?;
    let is_full = mask.is_all() && sk_hulls == (true, true, true) && case_filter.is_none();
    let mut suites_obj = if !is_full {
        load_partial_suites(opts.json_out.as_deref())?
    } else {
        Map::new()
    };

    let interfoam_cases = if mask.interfoam {
        Some(load_interfoam_hull_cases(&opts.repo_root)?)
    } else {
        None
    };
    let transom_cases = if mask.wet_transom {
        Some(load_wet_transom_cases(&opts.repo_root)?)
    } else {
        None
    };
    let (run_interfoam_matched, run_transom_matched) = if let Some(ref filter) = case_filter {
        let (n_if, n_tr) = validate_case_filter(
            filter,
            interfoam_cases.as_deref(),
            transom_cases.as_deref(),
        )?;
        (n_if > 0, n_tr > 0)
    } else {
        (mask.interfoam, mask.wet_transom)
    };

    let req_backend = if opts.bench_gpu {
        Backend::Metal
    } else {
        opts.backend
    };
    let rt = Runtime::new(req_backend).map_err(|e| e.to_string())?;
    let backend_name = rt.backend().to_string();
    let mut checks = Vec::new();

    if mask.suboff || run_interfoam_matched || run_transom_matched || mask.wadlin {
        let ifoam = InterfoamSolver::new(&rt)?;
        if mask.suboff {
            let (c, v) = run_suboff_suite(opts, &rt, &ifoam)?;
            checks.push(c);
            suites_obj.insert("suboff".to_string(), v);
        }
        if run_interfoam_matched {
            let cases = interfoam_cases.as_deref().unwrap();
            let (c, v) = run_stretched_hull_cases(
                opts,
                &rt,
                &ifoam,
                "InterFoam 6-hull VOF",
                cases,
                case_filter.as_ref(),
            )?;
            checks.push(c);
            if case_filter.is_some()
                && let Some(prev) = suites_obj.get_mut("interfoam").and_then(Value::as_object_mut)
                && let Some(new_obj) = v.as_object()
            {
                for (k, val) in new_obj {
                    prev.insert(k.clone(), val.clone());
                }
            } else {
                suites_obj.insert("interfoam".to_string(), v);
            }
        }
        if run_transom_matched {
            let cases = transom_cases.as_deref().unwrap();
            let (c, v) = run_stretched_hull_cases(
                opts,
                &rt,
                &ifoam,
                "Wet-to-dry transom VOF",
                cases,
                case_filter.as_ref(),
            )?;
            checks.push(c);
            if case_filter.is_some()
                && let Some(prev) = suites_obj.get_mut("wet_transom").and_then(Value::as_object_mut)
                && let Some(new_obj) = v.as_object()
            {
                for (k, val) in new_obj {
                    prev.insert(k.clone(), val.clone());
                }
            } else {
                suites_obj.insert("wet_transom".to_string(), v);
            }
        }
        if mask.wadlin {
            let (c, v) = run_wadlin_suite(opts, &rt, &ifoam)?;
            checks.push(c);
            suites_obj.insert("wadlin".to_string(), v);
        }
    }

    if mask.seakeeping {
        let (cs, v) = run_seakeeping_suite(opts, &rt, sk_hulls)?;
        checks.extend(cs);
        if sk_hulls != (true, true, true)
            && let Some(prev) = suites_obj.get_mut("seakeeping").and_then(Value::as_object_mut)
            && let Some(new_obj) = v.as_object()
        {
            for (k, val) in new_obj {
                prev.insert(k.clone(), val.clone());
            }
        } else {
            suites_obj.insert("seakeeping".to_string(), v);
        }
    }

    Ok((
        backend_name,
        checks,
        json!({ "suites": Value::Object(suites_obj) }),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selection_math_and_grid_helpers() {
        assert_eq!(parse_only_str("").unwrap(), SuiteMask::all());
        assert_eq!(parse_only_str(" ALL ").unwrap(), SuiteMask::all());
        let sub = parse_only_str(" Suboff , Wadlin ").unwrap();
        assert!(sub.suboff && sub.wadlin && !sub.interfoam && !sub.wet_transom && !sub.seakeeping);
        assert!(parse_only_str("suboff,").is_err());
        assert!(parse_only_str("bogus").is_err());

        assert_eq!(parse_sk_hulls("").unwrap(), (true, true, true));
        assert_eq!(parse_sk_hulls(" KCS , Fridsma ").unwrap(), (true, false, true));
        assert!(parse_sk_hulls("bad").is_err());

        assert!((interp_1d(0.5, &[0.0, 1.0], &[10.0, 20.0]).unwrap() - 15.0).abs() < 1e-12);
        assert!(interp_1d(f64::NAN, &[0.0, 1.0], &[1.0, 2.0]).is_err());
        assert!(interp_1d(0.5, &[0.0, f64::NAN], &[1.0, 2.0]).is_err());

        let omega = 2.5_f64;
        let ts: Vec<f64> = (0..80).map(|i| (i as f64) * 0.05).collect();
        let ys: Vec<f64> = ts
            .iter()
            .map(|&t| 1.25 + 0.5 * (omega * t).cos() - 0.2 * (omega * t).sin() + 0.1 * (2.0 * omega * t).sin())
            .collect();
        assert!((harmonic_dc_fit(&ts, &ys, omega).unwrap() - 1.25).abs() < 1e-10);
        assert!(lstsq_small(&[[1.0, 1.0], [2.0, 2.0]], &[1.0, 2.0]).is_err());
        assert!(lstsq_small(&[[1.0, f64::NAN], [0.0, 1.0]], &[1.0, 2.0]).is_err());

        let (wad_g, h, _) = build_wadlin_grid().unwrap();
        assert_eq!(wad_g.dims(), [112, 64, 128]);
        assert!(h > 1.5 && h < 1.8, "wadlin h={h}");

        let (ow_g, ow_h, ow_w) =
            build_open_water_hull_grid([128, 48, 40], 7.2786, 1.019, 0.3418, 2.1966, -0.06, 1.06).unwrap();
        assert_eq!(ow_g.dims(), [128, 48, 40]);
        assert!(ow_h > 4.0 && ow_w > 10.0);

        let (sk_g, sk_h, _, _, _) =
            build_sk_basin_grid(7.2786, 1.019, 0.3418, 0.25, 0.5148 * 7.2786, 0.08).unwrap();
        assert_eq!(sk_g.dims(), [144, 40, 40]);
        assert!(sk_h > 6.0);

        // Verify partial JSON preservation & error handling
        let tmp = std::env::temp_dir().join(format!(
            "lam_lit_viscous_test_{}_{}.json",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        assert!(load_partial_suites(Some(&tmp)).unwrap().is_empty());
        std::fs::write(&tmp, r#"{"suites":{"suboff":{"rest_buoy_N":6877.6}}}"#).unwrap();
        let loaded = load_partial_suites(Some(&tmp)).unwrap();
        assert_eq!(loaded["suboff"]["rest_buoy_N"], json!(6877.6));
        std::fs::write(&tmp, r#"{"wrong":{}}"#).unwrap();
        assert!(load_partial_suites(Some(&tmp)).is_err());
        let _ = std::fs::remove_file(&tmp);

        // Verify zero_pressure_channels_for_viscous zeroes gz and p_rgh while preserving phi, alpha, bc, vel
        let mut sample = vec![IfSdfSCell {
            _1: make_sdf_cell(0.75, 1e-4, -4.5, 0.25, -0.12, 0.8, [2.0, 0.1, -0.1], 123.4, [1.0; 3]),
            _2: ifg::Vec3 { x: 0.05, y: 0.05, z: 0.05 },
        }];
        zero_pressure_channels_for_viscous(&mut sample);
        assert_eq!(sample[0]._1._1._1._2.re, 0.0); // gz zeroed
        assert_eq!(sample[0]._1._2._2._1.x, 0.0); // p_rgh zeroed
        assert!((sample[0]._1._1._2.re - (-0.12_f32)).abs() < 1e-6); // phi preserved
        assert!((sample[0]._1._1._1._2.im - 0.25_f32).abs() < 1e-6); // bc preserved
        assert!((sample[0]._1._2._1.x - 2.0_f32).abs() < 1e-6); // u preserved

        // Additional coverage: interp_1d non-monotonic rejection, min_positive_finite, harmonic_1st_fit,
        // tank BCs, and LAM_LIT_VISCOUS_CASES validation
        assert!(interp_1d(0.5, &[1.0, 0.0], &[1.0, 2.0]).is_err());
        assert!(min_positive_finite(&[], "empty").is_err());
        assert!(min_positive_finite(&[0.5, -0.1], "neg").is_err());
        assert_eq!(min_positive_finite(&[0.4, 0.1, 0.9], "ok").unwrap(), 0.1);

        let ys1: Vec<f64> = ts
            .iter()
            .map(|&t| -0.3 + 0.6 * (omega * t).cos() + 0.8 * (omega * t).sin())
            .collect();
        let h1 = harmonic_1st_fit(&ts, &ys1, omega).unwrap();
        assert!((h1[0] - (-0.3)).abs() < 1e-10 && (h1[1].hypot(h1[2]) - 1.0).abs() < 1e-10);

        let sg_u = StretchedGrid3D::uniform([8, 4, 4], [-0.4, -0.2, -0.2], 0.1);
        let sub_tank = build_suboff_base_tank([8, 4, 4], &sg_u, 3.0);
        // Closed top lid: bc == -1.0 everywhere on iz == nz - 1, interior top cell retains ux = u_inf
        let top_int = &sub_tank[(4 * 4 + 1) * 4 + 3];
        assert_eq!(top_int._1._1._1._2.im, -1.0_f32);
        assert!((top_int._1._2._1.x - 3.0_f32).abs() < 1e-6);

        let ow_tank = build_open_water_if_base(&sg_u, 0.1, 2.0);
        // Sidewall corner at iz == nz - 1 stays -1.0 while interior top is -2.0
        assert_eq!(ow_tank[(4 * 4 + 0) * 4 + 3]._1._1._1._2.im, -1.0_f32);
        assert_eq!(ow_tank[(4 * 4 + 1) * 4 + 3]._1._1._1._2.im, -2.0_f32);

        assert!(parse_case_filter_str("").unwrap().is_none());
        assert!(parse_case_filter_str("KCS_Fn0260,").is_err());
        let filt = parse_case_filter_str("Athena_Fn025").unwrap().unwrap();
        let dummy = |lbl: &str| HullCaseSpec {
            label: lbl.to_string(),
            brick: "kcs".to_string(),
            fn_val: 0.25,
            regime: None,
            l: 1.0,
            b: 0.2,
            t: 0.1,
            s_wet: 0.5,
            v_ref: 0.01,
            u: 1.0,
            r_efd_n: 1.0,
            pitch_deg: 0.0,
            z_shift: 0.0,
            z_static: 0.0,
            bx0: 0.5,
            cg_x: 0.5,
            x_lo_h: -0.05,
            x_hi_h: 1.05,
        };
        let (nif, ntr) = validate_case_filter(&filt, Some(&[dummy("KCS_Fn0260")]), Some(&[dummy("Athena_Fn025")])).unwrap();
        assert_eq!((nif, ntr), (0, 1));
        assert!(validate_case_filter(&filt, Some(&[dummy("KCS_Fn0260")]), None).is_err());
    }
}
