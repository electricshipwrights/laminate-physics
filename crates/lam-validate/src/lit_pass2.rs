//! Native Rust Pass 2 Multi-Solver Empirical Literature Validation Suite (`lit_pass2`,
//! replacing `scripts/validate_literature_pass2.py`).
//!
//! Validates four multi-solver empirical towing-tank / wind-tunnel benchmarks:
//! 1. `vlm`: `lam_hullwave` VLM (C99) vs McAlister & Takahashi (1991, NASA TP-3151) 3D NACA 0015
//!    wing (`AR = 6.6` polar + 12-station spanwise `cl`), Molland & Turnock (1993) NACA 0020 low-AR
//!    spade rudder (`AR_E = 3.0`), and Ladson (1988, NASA TM-4074) NACA 0012 lift slope.
//! 2. `swath`: `lam_interfoam` stretched dual-focus (`96x66x36`, LES & SST+PLIC) on Chun (1988)
//!    Glasgow SWATH 3 (single strut, C1) vs SWATH 1 (tandem strut, C5) twin-hull interference.
//! 3. `drift_roll`: `lam_seakeeping` stretched SST+MG+VOF (`SkStretchedFsiRunner`):
//!    - SIMMAN 2008 INSEAN C. 2340 DTMB 5415 static drift (`beta = +10 deg`, `Fn = 0.138, 0.280, 0.410`)
//!    - DTMB 5415 free roll decay (`phi0 = -10 deg`, `Fn = 0.138`, `144x48x30`)
//!    - ONR Tumblehome 5613 full-appendage direct-mesh brick (`144x40x40` 4-wall basin, calm & head waves)
//! 4. `planing`: `lam_seakeeping` 2-DOF (`176x32x36`) on DTMB Series 62 Model 4667-1
//!    (`Fn_nabla = 1.21..2.73`) and USNA N15 double-stepped planing hull (`Fr_nabla = 4.0`).
//!
//! Set `LAM_LIT_PASS2_ONLY=vlm,swath,drift_roll,planing` (or any comma-separated subset) to run a
//! subset of suites while preserving previously recorded suites in `--json-out`.

use std::f64::consts::PI;
use std::path::Path;
use std::time::Instant;

use lam_artifacts::SdfBrickArtifact;
use lam_cfd::foil_sdf::SdfPoseSpec;
use lam_cfd::interfoam::{
    GRAV, IfSdfCell, IfSdfSCell, InterfoamBodyKind, InterfoamPressureSolver, InterfoamSolver,
    InterfoamTurbulence, InterfoamVofScheme, MgScratch, StretchedGrid3D, build_stretched_cells,
    make_sdf_cell, make_stretched_axis_free, pack_dims as pack_if_dims, pack_if_cfg,
    zero_solid_vel,
};
use lam_cfd::interfoam_gen as ifg;
use lam_gen_hullwave_vlm::HullwaveVlmKernels;
use lam_rt::{Backend, Buffer, Runtime};
use lam_seakeeping::{
    SkImplicitFsiConfig, SkImplicitFsiRow, SkSCell, SkSea, SkStretchedFsiRunner, euler_zyx_to_quat,
    make_dual_focus_axis, make_sk_scell, pack_sk_cfg_full, seakeeping_gen as sk,
    shift_brick_origin,
};
use serde_json::{Map, Value, json};

use crate::hullwave_vlm::{make_foil_mesh, solve_steady_vlm};
use crate::{CheckLine, ValidateOptions, load_json};

const G_STD: f64 = 9.80665;
const RHO_FW: f64 = 999.0;

fn parse_only_str(raw: &str) -> Result<(bool, bool, bool, bool), String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("all") {
        return Ok((true, true, true, true));
    }
    let (mut vlm, mut swath, mut drift_roll, mut planing) = (false, false, false, false);
    for tok in trimmed.split(',').map(|s| s.trim().to_ascii_lowercase()) {
        if tok.is_empty() {
            return Err(format!(
                "empty token in LAM_LIT_PASS2_ONLY=`{raw}` (expected vlm,swath,drift_roll,planing or all)"
            ));
        }
        match tok.as_str() {
            "vlm" => vlm = true,
            "swath" => swath = true,
            "drift_roll" => drift_roll = true,
            "planing" => planing = true,
            other => {
                return Err(format!(
                    "unknown LAM_LIT_PASS2_ONLY token `{other}` (expected vlm, swath, drift_roll, planing, or all)"
                ));
            }
        }
    }
    Ok((vlm, swath, drift_roll, planing))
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

fn interp_1d(xq: f64, xs: &[f64], ys: &[f64]) -> f64 {
    if xs.is_empty() || xs.len() != ys.len() || !xq.is_finite() {
        return f64::NAN;
    }
    if xq <= xs[0] {
        return ys[0];
    }
    if xq >= xs[xs.len() - 1] {
        return ys[ys.len() - 1];
    }
    let i1 = xs.partition_point(|&x| x < xq).clamp(1, xs.len() - 1);
    let i0 = i1 - 1;
    let dx = xs[i1] - xs[i0];
    if dx.abs() < 1.0e-15 {
        return ys[i0];
    }
    ys[i0] + ((xq - xs[i0]) / dx) * (ys[i1] - ys[i0])
}

fn pearson_r(a: &[f64], b: &[f64]) -> f64 {
    if a.len() != b.len() || a.len() < 2 {
        return f64::NAN;
    }
    if a.iter().any(|v| !v.is_finite()) || b.iter().any(|v| !v.is_finite()) {
        return f64::NAN;
    }
    let n = a.len() as f64;
    let ma = a.iter().sum::<f64>() / n;
    let mb = b.iter().sum::<f64>() / n;
    let (mut num, mut da, mut db) = (0.0, 0.0, 0.0);
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xa = x - ma;
        let yb = y - mb;
        num += xa * yb;
        da += xa * xa;
        db += yb * yb;
    }
    let den = (da * db).sqrt();
    if !den.is_finite() {
        f64::NAN
    } else if den > 1.0e-18 {
        num / den
    } else {
        0.0
    }
}

fn rmse(a: &[f64], b: &[f64]) -> f64 {
    if a.len() != b.len() || a.is_empty() {
        return f64::NAN;
    }
    let s: f64 = a.iter().zip(b.iter()).map(|(&x, &y)| (x - y).powi(2)).sum();
    (s / (a.len() as f64)).sqrt()
}

/// Ordinary least squares solve of `A * x = b` via normal equations (`k x k`, `k <= 5`) with partial pivoting.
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
    let mut aug = [[0.0_f64; K]; K];
    let mut rhs = aty;
    for i in 0..K {
        aug[i] = ata[i];
    }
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
            return Err(format!("{label} produced non-finite state at cell {idx}"));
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

// =============================================================================
// Suite 1: 3D Hydrofoils, Wings & Rudders (`lam_hullwave` VLM C99)
// =============================================================================

fn run_vlm_suite(opts: &ValidateOptions) -> Result<(CheckLine, Value), String> {
    let t0 = Instant::now();
    let rt = Runtime::new(Backend::Cpu).map_err(|e| e.to_string())?;
    let vlm = HullwaveVlmKernels::new(&rt).map_err(|e| e.to_string())?;
    let u_inf = 10.0_f64;

    // 1a. McAlister & Takahashi (1991, NASA TP-3151) NACA 0015 3D Wing (AR = 6.6)
    let mc = load_json(&opts.repo_root, "validation/literature/mcalister_1991_naca0015_wing.json")?;
    let c = mc["geometry"]["chord_large_m"]
        .as_f64()
        .ok_or("missing mcalister chord_large_m")?;
    let ar = mc["geometry"]["aspect_ratio_full_span"]
        .as_f64()
        .ok_or("missing mcalister aspect_ratio_full_span")?;
    let b = c * ar;
    let (nc, ns) = (8usize, 24usize);
    let mc_pts = mc["integrated_3d_wing_pressure_loads_fig25_plot_read"]["points"]
        .as_array()
        .ok_or("missing mcalister fig25 points")?;
    let mut mc_rows = Vec::with_capacity(mc_pts.len());
    for pt in mc_pts {
        let alp = pt["alpha_deg"].as_f64().ok_or("missing alpha_deg")?;
        let cl_efd = pt["CL"].as_f64().ok_or("missing CL")?;
        let cdp_efd = pt["CD_pressure"].as_f64().ok_or("missing CD_pressure")?;
        let (wp, te, s_ref) =
            make_foil_mesh(c, b, nc, ns, 0.0, alp.to_radians(), 0.0, false, true, true, 1.0e-4, 0.0);
        let (_, _, f_circ) = solve_steady_vlm(&rt, &vlm, &wp, &te, u_inf, 40.0)?;
        let q_s = 0.5 * 1000.0 * u_inf * u_inf * s_ref;
        let cl = f_circ[2] / q_s;
        let cdi = f_circ[0] / q_s;
        let cl_err = (cl - cl_efd) / cl_efd;
        mc_rows.push(json!({
            "alpha_deg": alp,
            "CL_vlm": cl,
            "CL_efd": cl_efd,
            "CL_rel_err": cl_err,
            "CDi_vlm": cdi,
            "CDp_efd": cdp_efd,
        }));
    }

    let fig21 = mc["spanwise_section_loads_exact_printed"]["square_tip_Re1p5e6_fig21"]
        .as_array()
        .ok_or("missing mcalister fig21")?;
    let yq: Vec<f64> = fig21
        .iter()
        .map(|r| r["y_over_s"].as_f64().ok_or("missing y_over_s"))
        .collect::<Result<Vec<_>, _>>()?;
    let mut span_res = Map::new();
    let mut r_inb_min = f64::INFINITY;
    for (alp, key) in [(4.0_f64, "alpha4"), (8.0, "alpha8"), (12.0, "alpha12")] {
        let (wp, te, _) =
            make_foil_mesh(c, b, nc, ns, 0.0, alp.to_radians(), 0.0, false, true, true, 1.0e-4, 0.0);
        let (gamma, _, _) = solve_steady_vlm(&rt, &vlm, &wp, &te, u_inf, 40.0)?;
        let mut stbd: Vec<(f64, f64)> = te
            .iter()
            .filter_map(|&ti| {
                let idx = ti as usize;
                let y = wp[idx].xc.y as f64;
                if y >= 0.0 {
                    let ys = y / (0.5 * b);
                    let cl_s = -2.0 * (gamma[idx] as f64) / (u_inf * c);
                    Some((ys, cl_s))
                } else {
                    None
                }
            })
            .collect();
        stbd.sort_by(|a, b| a.0.total_cmp(&b.0));
        let ys_vlm: Vec<f64> = stbd.iter().map(|p| p.0).collect();
        let cl_vlm_s: Vec<f64> = stbd.iter().map(|p| p.1).collect();
        let cl_efd_s: Vec<f64> = fig21
            .iter()
            .map(|r| r[key]["cl"].as_f64().ok_or("missing spanwise cl"))
            .collect::<Result<Vec<_>, _>>()?;
        let cl_pred_q: Vec<f64> = yq.iter().map(|&y| interp_1d(y, &ys_vlm, &cl_vlm_s)).collect();
        let mut pred_inb = Vec::new();
        let mut efd_inb = Vec::new();
        for ((&y, &p), &e) in yq.iter().zip(cl_pred_q.iter()).zip(cl_efd_s.iter()) {
            if y < 0.96 {
                pred_inb.push(p);
                efd_inb.push(e);
            }
        }
        let r_all = pearson_r(&cl_pred_q, &cl_efd_s);
        let r_inb = pearson_r(&pred_inb, &efd_inb);
        let rmse_inb = rmse(&pred_inb, &efd_inb);
        r_inb_min = if r_inb_min.is_nan() || r_inb.is_nan() {
            f64::NAN
        } else {
            r_inb_min.min(r_inb)
        };
        span_res.insert(
            key.to_string(),
            json!({
                "r_all12": r_all,
                "r_inboard10": r_inb,
                "rmse_inboard10": rmse_inb,
                "root_pred": *cl_pred_q.last().unwrap_or(&f64::NAN),
                "root_efd": *cl_efd_s.last().unwrap_or(&f64::NAN),
            }),
        );
    }

    // 1b. Molland & Turnock (1993) Low-AR NACA 0020 Spade Rudder (AR_E = 3.0)
    let mt = load_json(&opts.repo_root, "validation/literature/molland_turnock_naca0020_rudder.json")?;
    let c_r = mt["geometry"]["chord_m"]
        .as_f64()
        .ok_or("missing molland chord_m")?;
    let ar_e = mt["geometry"]["effective_aspect_ratio"]
        .as_f64()
        .ok_or("missing molland effective_aspect_ratio")?;
    let b_r = c_r * ar_e;
    let mt_polar = mt["free_stream_polar"]
        .as_array()
        .ok_or("missing molland free_stream_polar")?;
    let cd0 = mt_polar
        .first()
        .and_then(|r| r["CD"].as_f64())
        .ok_or("missing molland cd0")?;
    let mut mt_rows = Vec::new();
    let mut mt_cls = Vec::new();
    for pt in mt_polar {
        let d_deg = pt["delta_deg"].as_f64().ok_or("missing delta_deg")?;
        if d_deg <= 0.0 || d_deg > 20.0 {
            continue;
        }
        let cl_efd = pt["CL"].as_f64().ok_or("missing molland CL")?;
        let cd_efd = pt["CD"].as_f64().ok_or("missing molland CD")?;
        let (wp, te, s_ref) =
            make_foil_mesh(c_r, b_r, 8, 20, 0.0, d_deg.to_radians(), 0.0, false, true, true, 1.0e-4, 0.0);
        let (_, _, f_circ) = solve_steady_vlm(&rt, &vlm, &wp, &te, u_inf, 40.0)?;
        let q_s = 0.5 * 1000.0 * u_inf * u_inf * s_ref;
        let cl = f_circ[2] / q_s;
        let cdi = f_circ[0] / q_s;
        let cd_est = cd0 + cdi;
        mt_cls.push(cl);
        mt_rows.push(json!({
            "delta_deg": d_deg,
            "CL_vlm": cl,
            "CL_efd": cl_efd,
            "CL_rel_err": (cl - cl_efd) / cl_efd,
            "CDi_vlm": cdi,
            "CD_est": cd_est,
            "CD_efd": cd_efd,
            "CD_rel_err": (cd_est - cd_efd) / cd_efd,
        }));
    }
    if mt_cls.len() < 3 {
        return Err("expected >= 3 Molland rudder angles in (0, 20]".to_string());
    }
    let slope_vlm = (mt_cls[2] - mt_cls[0]) / 10.0;

    // 1c. Ladson (1988, NASA TM-4074) 2D NACA 0012 linear slope check (AR=40 high-AR VLM limit)
    let lad = load_json(&opts.repo_root, "validation/literature/naca0012_ladson_tmr.json")?;
    let (wp, te, s_ref) =
        make_foil_mesh(1.0, 40.0, 8, 32, 0.0, 6.0_f64.to_radians(), 0.0, false, true, true, 1.0e-4, 0.0);
    let (_, _, f_circ) = solve_steady_vlm(&rt, &vlm, &wp, &te, u_inf, 40.0)?;
    let cl6 = f_circ[2] / (0.5 * 1000.0 * u_inf * u_inf * s_ref);
    let slope_2d_vlm = cl6 / 6.0;
    let slope_ladson = lad["mccroskey_1988_best_fit_slope"]["Re6e6_M015_cl_per_deg"]
        .as_f64()
        .ok_or("missing Ladson slope")?;
    let err_slope = (slope_2d_vlm - slope_ladson) / slope_ladson;

    let wall_s = t0.elapsed().as_secs_f64();
    let ok = r_inb_min.is_finite()
        && r_inb_min > 0.98
        && slope_vlm.is_finite()
        && err_slope.is_finite()
        && err_slope.abs() < 0.10;
    let check = CheckLine::check(
        ok,
        format!(
            "VLM ({wall_s:.2}s): McAlister span_r_min={r_inb_min:.4}, Molland slope={slope_vlm:.4}/deg, Ladson slope={slope_2d_vlm:.4}/deg ({:+.1}%)",
            err_slope * 100.0
        ),
    );
    Ok((
        check,
        json!({
            "mcalister_naca0015_ar6p6": {
                "polar": mc_rows,
                "spanwise": Value::Object(span_res),
            },
            "molland_naca0020_ar3": {
                "polar": mt_rows,
                "slope_vlm_per_deg": slope_vlm,
            },
            "ladson_naca0012_slope": {
                "vlm_ar40_per_deg": slope_2d_vlm,
                "ladson_per_deg": slope_ladson,
                "rel_err": err_slope,
            },
        }),
    ))
}

// =============================================================================
// Suite 2: Glasgow SWATH 3 & SWATH 1 (Chun 1988) — Stretched Dual-Focus InterFoam
// =============================================================================

fn build_swath_grid() -> Result<StretchedGrid3D, String> {
    let lb_ref = 1.510_f64;
    let demi_ref = 0.2875_f64;
    let (cx, wx, _) = make_stretched_axis_free(
        96,
        -0.05 * lb_ref,
        1.08 * lb_ref,
        lb_ref / 60.0,
        None,
        None,
        Some(12),
        None,
        1.15,
        None,
    )?;
    let (cy, wy, _) = make_dual_focus_axis(
        -demi_ref - 0.052,
        -demi_ref + 0.052,
        11,
        demi_ref - 0.052,
        demi_ref + 0.052,
        11,
        20,
        12,
        12,
        1.18,
    )?;
    let (cz, wz, _) = make_stretched_axis_free(
        36,
        -0.195,
        0.041,
        0.014,
        None,
        None,
        None,
        Some(4),
        1.20,
        Some(0.0),
    )?;
    Ok(StretchedGrid3D { cx, wx, cy, wy, cz, wz })
}

fn run_swath_suite(
    opts: &ValidateOptions,
    rt: &Runtime,
    ifoam: &InterfoamSolver,
) -> Result<(CheckLine, Value), String> {
    let t0 = Instant::now();
    let sw = load_json(&opts.repo_root, "validation/literature/glasgow_swath_chun1988.json")?;
    let sgrid = build_swath_grid()?;
    let dims = sgrid.dims();
    let [nx, ny, nz] = dims;
    let n_cells = nx * ny * nz;
    let sp_sw = 8usize;
    let wx_min = sgrid.wx.iter().copied().fold(f64::INFINITY, f64::min);
    let wy_min = sgrid.wy.iter().copied().fold(f64::INFINITY, f64::min);
    let wz_min = sgrid.wz.iter().copied().fold(f64::INFINITY, f64::min);
    let dx_ref_sw = (wx_min * wy_min * wz_min).cbrt();
    let dims_raw = pack_if_dims(dims);
    let mut mg = MgScratch::alloc_with_sst(rt, dims, true)?;

    let mut bc_x = vec![0.0_f64; nx];
    for (i, v) in bc_x.iter_mut().enumerate() {
        if i == 0 || i == nx - 1 {
            *v = 1.0;
        } else if i < sp_sw {
            *v = (((sp_sw - i) as f64) / (sp_sw as f64)).powi(2);
        } else if i >= nx - sp_sw {
            *v = (((i - (nx - 1 - sp_sw)) as f64) / (sp_sw as f64)).powi(2);
        }
    }

    let mut interfoam_out = Map::new();
    let mut all_ok = true;
    for (bname, cond_key) in [
        ("glasgow_swath3", "SWATH3_C1"),
        ("glasgow_swath1", "SWATH1_C5"),
    ] {
        let cond = &sw["towing_tank_resistance"][cond_key];
        let lb = cond["Lb_m"].as_f64().ok_or("missing SWATH Lb_m")?;
        let vol_tot = cond["Vol_total_m3"]
            .as_f64()
            .ok_or("missing SWATH Vol_total_m3")?;
        let demi_off = 0.5
            * cond["spacing_2b_m"]
                .as_f64()
                .ok_or("missing SWATH spacing_2b_m")?;
        let bk = load_brick(&opts.repo_root, bname)?;
        let pose = SdfPoseSpec {
            cg: [0.5 * lb, 0.0, 0.0],
            pivot: [0.5 * lb, 0.0, 0.0],
            quat: [1.0, 0.0, 0.0, 0.0],
            demihull_offset: demi_off,
        };
        let body = InterfoamBodyKind::Brick(bk);
        let runs = cond["runs"].as_array().ok_or("missing SWATH runs")?;
        let fns_efd: Vec<f64> = runs
            .iter()
            .map(|r| r["Fn"].as_f64().ok_or("missing SWATH Fn"))
            .collect::<Result<Vec<_>, _>>()?;
        let rts_efd: Vec<f64> = runs
            .iter()
            .map(|r| r["RT_N"].as_f64().ok_or("missing SWATH RT_N"))
            .collect::<Result<Vec<_>, _>>()?;

        for fn_val in [0.312_f64, 0.519_f64] {
            let u = fn_val * (G_STD * lb).sqrt();
            let rt_efd = interp_1d(fn_val, &fns_efd, &rts_efd);
            let dt = (0.24 * wx_min / u).min(0.50 * wy_min.min(wz_min) / u);
            let n_steps = ((1.50 * lb / (u * dt)).round() as usize).clamp(360, 600);
            let if_cfg = pack_if_cfg(dt, dx_ref_sw, u, 1.0, 0.78, 0.58);

            let base_cells = build_stretched_cells(dims, &sgrid, |ix, iy, iz| -> IfSdfCell {
                let bc = if iy == 0 || iy == ny - 1 || iz == 0 {
                    -1.0
                } else if iz == nz - 1 {
                    -2.0
                } else {
                    bc_x[ix]
                };
                let fl = if bc > -0.5 { 1.0 } else { 0.0 };
                let alpha = (0.5 - sgrid.cz[iz] / sgrid.wz[iz].max(1.0e-6)).clamp(0.0, 1.0) * fl;
                let u0 = if bc > -0.5 || bc < -1.75 { u } else { 0.0 };
                make_sdf_cell(
                    alpha,
                    1.0e-5 * fl,
                    GRAV * sgrid.cz[iz],
                    bc,
                    1.0,
                    0.0,
                    [u0, 0.0, 0.0],
                    0.0,
                    [1.0; 3],
                )
            });

            let baked = ifoam.bake_stretched_sdf_geom(&base_cells, &sgrid, 0.0, &body, &pose)?;
            let st0_buf = zero_solid_vel(rt, &baked)?;
            drop(baked);
            let st0_host = st0_buf.to_vec();

            let mut rest_host = st0_host.clone();
            for sc in &mut rest_host {
                sc._1._2._1 = ifg::Vec3 { x: 0.0, y: 0.0, z: 0.0 };
            }
            let rest_buf = rt.buffer_from_slice(&rest_host).map_err(|e| e.to_string())?;
            let d_rest = ifoam.read_stretched_forces(&rest_buf, dims_raw, if_cfg)?;
            drop(rest_buf);
            let buoy_err = (d_rest.fz_n - 1000.0 * GRAV * vol_tot) / (1000.0 * GRAV * vol_tot);

            let mut row = Map::new();
            row.insert("Fn".to_string(), json!(fn_val));
            row.insert("U".to_string(), json!(u));
            row.insert("grid".to_string(), json!(format!("{nx}x{ny}x{nz}")));
            row.insert("cells".to_string(), json!(n_cells));
            row.insert("dx_fine_mm".to_string(), json!(wx_min * 1.0e3));
            row.insert("dy_fine_mm".to_string(), json!(wy_min * 1.0e3));
            row.insert("dz_fine_mm".to_string(), json!(wz_min * 1.0e3));
            row.insert("rest_buoy_err".to_string(), json!(buoy_err));
            row.insert("RT_efd_N".to_string(), json!(rt_efd));

            for (tag, turb) in [
                ("LES", InterfoamTurbulence::Les),
                ("SST_PLIC", InterfoamTurbulence::Sst),
            ] {
                let mut grid = rt.buffer_from_slice(&st0_host).map_err(|e| e.to_string())?;
                let mut kw: Option<Buffer<ifg::Complex>> = if matches!(turb, InterfoamTurbulence::Sst)
                {
                    Some(rt.alloc_zeroed(n_cells).map_err(|e| e.to_string())?)
                } else {
                    None
                };
                let t_run = Instant::now();
                ifoam.step_stretched_sdf_n(
                    &mut grid,
                    kw.as_mut(),
                    dims_raw,
                    if_cfg,
                    &mut mg,
                    turb,
                    InterfoamPressureSolver::Mg5,
                    InterfoamVofScheme::MycPlic,
                    n_steps,
                )?;
                let run_s = t_run.elapsed().as_secs_f64().max(1.0e-6);
                let mcups = ((n_cells as f64) * (n_steps as f64)) / (run_s * 1.0e6);
                let mut fx_sum = 0.0_f64;
                for _ in 0..4 {
                    ifoam.step_stretched_sdf_n(
                        &mut grid,
                        kw.as_mut(),
                        dims_raw,
                        if_cfg,
                        &mut mg,
                        turb,
                        InterfoamPressureSolver::Mg5,
                        InterfoamVofScheme::MycPlic,
                        10,
                    )?;
                    let d = ifoam.read_stretched_forces(&grid, dims_raw, if_cfg)?;
                    fx_sum += d.fx_n;
                }
                let final_cells = grid.to_vec();
                check_if_cells_finite(&final_cells, &format!("{cond_key}_{fn_val:.3}_{tag}"))?;
                let fx_mean = fx_sum / 4.0;
                let rel = (fx_mean - rt_efd) / rt_efd;
                if !fx_mean.is_finite() || !rel.is_finite() || !buoy_err.is_finite() {
                    all_ok = false;
                }
                row.insert(format!("RT_{tag}_N"), json!(fx_mean));
                row.insert(format!("rel_{tag}"), json!(rel));
                row.insert(format!("mcups_{tag}"), json!(mcups));
            }
            interfoam_out.insert(format!("{cond_key}_Fn{fn_val:.3}"), Value::Object(row));
        }
    }

    let wall_s = t0.elapsed().as_secs_f64();
    let check = CheckLine::check(
        all_ok && interfoam_out.len() == 4,
        format!("SWATH stretched dual-focus 96x66x36 ({wall_s:.1}s): 4 cases (LES + SST_PLIC)"),
    );
    Ok((check, json!({ "interfoam": Value::Object(interfoam_out) })))
}

// =============================================================================
// Shared Seakeeping Uniform & 4-Wall Basin Helpers (Suites 3 & 4)
// =============================================================================

#[allow(clippy::too_many_arguments)]
fn build_uniform_sk_tank(
    dims: [usize; 3],
    dx: f64,
    x_min: f64,
    y_min: f64,
    z_min: f64,
    water_depth: f64,
    u_val: f64,
    w_a: f64,
    w_kx: f64,
    w_om0: f64,
) -> Vec<SkSCell> {
    let [nx, ny, nz] = dims;
    let mut bc_x = vec![0.0_f64; nx];
    for (i, v) in bc_x.iter_mut().enumerate() {
        if i <= 3 {
            *v = 1.0;
        } else if i <= 32 {
            *v = ((33.0 - (i as f64)) / 29.0).powi(2);
        } else if i >= nx - 4 {
            *v = -1.0;
        } else if i >= nx - 36 {
            *v = -(((i as f64 - ((nx as f64) - 37.0)) / 33.0).powi(2));
        }
    }
    let k_safe = w_kx.abs().max(1.0e-4);
    let kh_safe = (k_safe * water_depth).max(0.05);
    let e0 = (-2.0 * kh_safe).exp();
    let inv_1_m_e0 = 1.0 / (1.0 - e0).max(1.0e-6);

    let mut cells = Vec::with_capacity(nx * ny * nz);
    for ix in 0..nx {
        let x = x_min + (ix as f64) * dx;
        let (sp, cp) = (w_kx * x).sin_cos();
        let eta = w_a * cp + 0.5 * k_safe * (w_a * w_a) * (2.0 * cp * cp - 1.0);
        for iy in 0..ny {
            let y = y_min + (iy as f64) * dx;
            for iz in 0..nz {
                let z = z_min + (iz as f64) * dx;
                let bc = if iz == nz - 1 {
                    -2.0
                } else if iy == 0 || iy == ny - 1 || iz == 0 {
                    -1.25
                } else {
                    bc_x[ix]
                };
                let fl = if bc > -1.125 { 1.0 } else { 0.0 };
                let sp_out = fl * (-bc).clamp(0.0, 1.0);
                let a_wave = (0.5 + (eta - z) / dx).clamp(0.0, 1.0);
                let a_calm = (0.5 - z / dx).clamp(0.0, 1.0);
                let alpha = ((1.0 - sp_out) * a_wave + sp_out * a_calm) * fl;
                let zw = (z - eta).min(0.0);
                let sz = (zw + water_depth).clamp(0.0, water_depth);
                let ep = (k_safe * (sz - water_depth)).exp();
                let em = (-k_safe * (sz + water_depth)).exp();
                let du_w = w_a * w_om0 * ((ep + em) * inv_1_m_e0) * cp;
                let w_w = w_a * w_om0 * ((ep - em) * inv_1_m_e0) * sp;
                let p_w = a_wave * eta * ((ep + em) / (1.0 + e0)) * (1000.0 * G_STD);
                let ux = if bc < -1.75 {
                    u_val
                } else {
                    (u_val + (1.0 - sp_out) * du_w) * fl
                };
                let uz = ((1.0 - sp_out) * w_w) * fl;
                let pr = ((1.0 - sp_out) * p_w) * fl;

                let mut sc = make_sk_scell(
                    alpha as f32,
                    (1.0e-5 * fl) as f32,
                    bc as f32,
                    [x as f32, y as f32, z as f32],
                    [ux as f32, 0.0, uz as f32],
                    [dx as f32, dx as f32, dx as f32],
                );
                sc._1._1._2.re = 1.0;
                sc._1._2._2._2._1.x = pr as f32;
                sc._1._2._2._2._1.y = pr as f32;
                cells.push(sc);
            }
        }
    }
    cells
}

struct UniformSkSpec<'a> {
    dims: [usize; 3],
    tag: &'a str,
    brick_name: &'a str,
    l: f64,
    b: f64,
    t: f64,
    f: f64,
    lcg: f64,
    vcg: f64,
    mass_full: f64,
    kxx: f64,
    kyy: f64,
    u: f64,
    dof_mask: u32,
    init_roll_deg: f64,
    init_yaw_deg: f64,
    dx_override: Option<f64>,
    n_steps_override: Option<usize>,
    free_step: Option<usize>,
    fsi_iters: usize,
}

struct UniformSkResult {
    dt: f64,
    n_steps: usize,
    fz_tare: f64,
    rows: Vec<SkImplicitFsiRow>,
}

fn run_uniform_sk_case(
    opts: &ValidateOptions,
    rt: &Runtime,
    spec: &UniformSkSpec<'_>,
    shared_runner: Option<&mut SkStretchedFsiRunner>,
) -> Result<UniformSkResult, String> {
    let [_nx, ny, nz] = spec.dims;
    let mut owned_runner = match shared_runner {
        Some(_) => None,
        None => {
            let bk_raw = load_brick(&opts.repo_root, spec.brick_name)?;
            let bk_sh = shift_brick_origin(&bk_raw, -spec.lcg, 0.0, -spec.vcg);
            Some(SkStretchedFsiRunner::new(rt, &bk_sh, spec.dims, 0.0)?)
        }
    };
    let runner = match shared_runner {
        Some(r) => r,
        None => owned_runner.as_mut().unwrap(),
    };

    let dx = spec.dx_override.unwrap_or(spec.l / 50.0);
    let water_depth = ((nz as f64) - 12.0) * dx;
    let x_min = -56.0_f64.max((spec.lcg / dx) + 38.0) * dx;
    let y_min = -(0.5 * (ny as f64) - 0.5) * dx;
    let z_min = -water_depth - 0.5 * dx;
    let eps_sdf = 0.85 * dx;
    let cfl_fac = if (spec.u / (G_STD * spec.l).sqrt()) > 0.6 {
        0.14
    } else {
        0.24
    };
    let dt = (cfl_fac * dx / spec.u.max(0.5)).min(0.012 * spec.l.sqrt());
    let n_steps = spec
        .n_steps_override
        .unwrap_or_else(|| (3.2 * spec.l / spec.u.max(0.5) / dt).round() as usize)
        .clamp(300, 6000);

    let i44 = spec.mass_full * spec.kxx * spec.kxx;
    let i55 = spec.mass_full * spec.kyy * spec.kyy;
    let hull_dims = [spec.l, spec.b, spec.t, spec.f, 0.0];

    // 2-step upright rest calibration for exact tare buoyancy Fz_tare
    let cal_cells = build_uniform_sk_tank(
        spec.dims, dx, x_min, y_min, z_min, water_depth, 0.0, 0.0, 0.0, 0.0,
    );
    let cal_trace = runner.run_implicit_fsi(
        &cal_cells,
        &SkImplicitFsiConfig {
            steps: 2,
            dof_mask: 0,
            dt,
            dx_ref: dx,
            u_inf: 0.0,
            w_amp_target: 0.0,
            w_kx: 0.0,
            w_ky: 0.0,
            w_om0: 0.0,
            omega_e: 0.0,
            water_depth,
            hull_dims,
            eps_sdf,
            z_cg0: spec.vcg,
            mass_full: spec.mass_full,
            i44_full: i44,
            i55_full: i55,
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
    let fz_tare = cal_trace
        .rows
        .last()
        .ok_or_else(|| format!("{}: empty rest calibration trace", spec.tag))?
        .fz_n;

    let run_cells = build_uniform_sk_tank(
        spec.dims, dx, x_min, y_min, z_min, water_depth, spec.u, 0.0, 0.0, 0.0,
    );
    let trace = runner.run_implicit_fsi(
        &run_cells,
        &SkImplicitFsiConfig {
            steps: n_steps,
            dof_mask: spec.dof_mask,
            dt,
            dx_ref: dx,
            u_inf: spec.u,
            w_amp_target: 0.0,
            w_kx: 0.0,
            w_ky: 0.0,
            w_om0: 0.0,
            omega_e: 0.0,
            water_depth,
            hull_dims,
            eps_sdf,
            z_cg0: spec.vcg,
            mass_full: spec.mass_full,
            i44_full: i44,
            i55_full: i55,
            fz_tare,
            my_tare: 0.0,
            init_roll_rad: spec.init_roll_deg.to_radians(),
            init_pitch_rad: 0.0,
            init_yaw_rad: spec.init_yaw_deg.to_radians(),
            gamma_r: 1.0,
            ramp_steps: 0,
            free_step: if spec.dof_mask != 0 {
                spec.free_step
            } else {
                None
            },
            fsi_iters: if spec.dof_mask != 0 {
                spec.fsi_iters
            } else {
                0
            },
        },
    )?;
    Ok(UniformSkResult {
        dt,
        n_steps,
        fz_tare,
        rows: trace.rows,
    })
}

fn mean_tail_rows(rows: &[SkImplicitFsiRow], frac: f64) -> (f64, f64, f64, f64, f64, f64) {
    let t_end = rows.last().map(|r| r.t_s).unwrap_or(0.0);
    let t_lo = frac * t_end;
    let mut n = 0.0_f64;
    let (mut fx, mut fy, mut mz, mut hv, mut rl, mut pt) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for r in rows {
        if r.t_s >= t_lo {
            fx += r.fx_n;
            fy += r.fy_n;
            mz += r.mz_nm;
            hv += r.heave_m * 1.0e3;
            rl += r.roll_deg;
            pt += r.pitch_deg;
            n += 1.0;
        }
    }
    if n > 0.0 {
        (fx / n, fy / n, mz / n, hv / n, rl / n, pt / n)
    } else {
        (f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN)
    }
}

// =============================================================================
// Suite 3: DTMB 5415 Static Drift & Roll Decay + ONRT 5613 Seakeeping
// =============================================================================

fn build_drift_grid() -> Result<(StretchedGrid3D, f64), String> {
    let (cx, wx, _) = make_stretched_axis_free(128, -3.50, 3.20, 0.075, None, None, Some(18), None, 1.14, None)?;
    let (cy, wy, _) = make_stretched_axis_free(48, -0.96, 0.96, 0.064, Some(-5.5), Some(5.5), None, None, 1.22, Some(0.0))?;
    let (cz, wz, fz) = make_stretched_axis_free(48, -0.42, 0.16, 0.030, Some(-4.0), Some(1.0), None, Some(8), 1.20, Some(0.0))?;
    let water_depth = -fz[1];
    Ok((StretchedGrid3D { cx, wx, cy, wy, cz, wz }, water_depth))
}

fn build_onrt_grid(l_o: f64, b_o: f64, t_o: f64, f_o: f64, lcg_o: f64, amp_o: f64) -> Result<(StretchedGrid3D, f64, f64, f64, f64), String> {
    let dx_fo = l_o / 56.0;
    let dy_fo = (b_o / 9.0).min(dx_fo);
    let dz_fo = (t_o / 4.0).max(0.65 * dx_fo).min(dx_fo);
    let (cx, wx, _) = make_stretched_axis_free(
        144,
        -lcg_o - 0.10 * l_o,
        (l_o - lcg_o) + 0.10 * l_o,
        dx_fo,
        Some(-2.2 * l_o),
        Some(2.4 * l_o),
        Some(36),
        None,
        1.10,
        None,
    )?;
    let (cy, wy, _) = make_stretched_axis_free(
        40,
        -0.75 * b_o,
        0.75 * b_o,
        dy_fo,
        Some(-1.5 * l_o),
        Some(1.5 * l_o),
        None,
        None,
        1.22,
        Some(0.0),
    )?;
    let (cz, wz, fz) = make_stretched_axis_free(
        40,
        -(1.20 * t_o).max(2.0 * amp_o),
        (0.70 * f_o).max(2.0 * amp_o),
        dz_fo,
        Some(-1.1 * l_o),
        Some(0.5 * l_o),
        Some(18),
        None,
        1.22,
        Some(0.0),
    )?;
    let water_depth = -fz[1];
    Ok((StretchedGrid3D { cx, wx, cy, wy, cz, wz }, water_depth, dx_fo, dy_fo, dz_fo))
}

fn run_drift_and_onrt_suite(
    opts: &ValidateOptions,
    rt: &Runtime,
) -> Result<(Vec<CheckLine>, Value), String> {
    let mut checks = Vec::new();
    let pmm = load_json(&opts.repo_root, "validation/literature/dtmb5415_roll_decay_pmm.json")?;
    let ins = &pmm["dtmb5415_insean_c2340_pmm_bare_plus_bk"];
    let l5 = ins["Lpp_m"].as_f64().ok_or("missing dtmb5415 Lpp_m")?;
    let b5 = ins["Bwl_m"].as_f64().ok_or("missing dtmb5415 Bwl_m")?;
    let t5 = ins["Tm_m"].as_f64().ok_or("missing dtmb5415 Tm_m")?;
    let m5 = ins["mass_kg"].as_f64().ok_or("missing dtmb5415 mass_kg")?;
    let a0 = ins["A0_Lpp_Tm_m2"].as_f64().ok_or("missing dtmb5415 A0")?;
    let rho_ins = ins["rho_kg_m3"].as_f64().ok_or("missing dtmb5415 rho")?;

    // 3a. SIMMAN 2008 DTMB 5415 Static Drift (beta = +10 deg, stretched 128x48x48)
    let t0_d = Instant::now();
    let beta_rad = 10.0_f64.to_radians();
    let (sb, cb) = beta_rad.sin_cos();
    let quat_yaw = euler_zyx_to_quat(0.0, 0.0, beta_rad);
    let (sgrid_d, water_depth_d) = build_drift_grid()?;
    let dims_d = sgrid_d.dims();
    let [nx_d, ny_d, nz_d] = dims_d;
    let n_cells_d = nx_d * ny_d * nz_d;
    let wx_min = sgrid_d.wx.iter().copied().fold(f64::INFINITY, f64::min);
    let wy_min = sgrid_d.wy.iter().copied().fold(f64::INFINITY, f64::min);
    let wz_min = sgrid_d.wz.iter().copied().fold(f64::INFINITY, f64::min);
    let dx_ref_d = (wx_min * wy_min * wz_min).cbrt();

    let bk_5415 = shift_brick_origin(&load_brick(&opts.repo_root, "dtmb5415")?, -0.50 * l5, 0.0, 0.0);
    let mut runner_d = SkStretchedFsiRunner::new(rt, &bk_5415, dims_d, 0.0)?;

    let mut sk_bc_x = vec![0.0_f64; nx_d];
    for (i, v) in sk_bc_x.iter_mut().enumerate() {
        if i <= 1 {
            *v = 1.0;
        } else if i <= 12 {
            *v = ((13.0 - (i as f64)) / 11.0).powi(2);
        } else if i >= nx_d - 2 {
            *v = -1.0;
        } else if i >= nx_d - 14 {
            *v = -((((i as f64) - ((nx_d as f64) - 15.0)) / 13.0).powi(2));
        }
    }
    let mut sk_bc_y = vec![0.0_f64; ny_d];
    for j in 1..(ny_d - 1) {
        if j < 6 {
            sk_bc_y[j] = ((6.0 - (j as f64)) / 5.0).powi(2);
        } else if j >= ny_d - 6 {
            sk_bc_y[j] = (((j as f64) - ((ny_d - 7) as f64)) / 5.0).powi(2);
        }
    }

    let drift_table = ins["static_drift_beta10deg_tables8_4_to_8_6"]
        .as_array()
        .ok_or("missing dtmb5415 static drift table")?;
    let mut drift_rows = Vec::with_capacity(drift_table.len());
    let mut drift_ok = true;
    for row in drift_table {
        let fn_v = row["Fn"].as_f64().ok_or("missing drift Fn")?;
        let u = row["Uc_m_s"].as_f64().ok_or("missing drift Uc_m_s")?;
        let fx_efd = row["FX_N"].as_f64().ok_or("missing drift FX_N")?;
        let fy_efd = row["FY_N"].as_f64().ok_or("missing drift FY_N")?;
        let mz_efd = row["MZ_Nm"].as_f64().ok_or("missing drift MZ_Nm")?;
        let xp_efd = row["X_prime_A0"].as_f64().ok_or("missing drift X_prime_A0")?;
        let yp_efd = row["Y_prime_A0"].as_f64().ok_or("missing drift Y_prime_A0")?;
        let np_efd = row["N_prime_A0"].as_f64().ok_or("missing drift N_prime_A0")?;

        let dt_d = (0.24 * wx_min / u).min(0.45 * wy_min.min(wz_min) / u);
        let n_steps_d = ((3.5 * l5 / (u * dt_d)).round() as usize).clamp(700, 1400);
        let sk_cfg = pack_sk_cfg_full(
            dt_d as f32,
            dx_ref_d as f32,
            u as f32,
            0.0,
            1.0,
            0.0,
            1.0,
            0.0,
            water_depth_d as f32,
            [l5 as f32, b5 as f32, t5 as f32, 0.30, 0.0],
            (0.85 * dx_ref_d) as f32,
            [0.0; 3],
            quat_yaw,
            [0.0; 3],
            [0.0; 3],
        );

        let mut base_cells = Vec::with_capacity(n_cells_d);
        for ix in 0..nx_d {
            for iy in 0..ny_d {
                let mut bxy = sk_bc_x[ix];
                if sk_bc_y[iy] > bxy.abs() {
                    bxy = sk_bc_y[iy];
                }
                for iz in 0..nz_d {
                    let bc = if iz == nz_d - 1 {
                        -2.0
                    } else if iy == 0 || iy == ny_d - 1 || iz == 0 {
                        -1.25
                    } else {
                        bxy
                    };
                    let fl = if bc > -1.125 { 1.0 } else { 0.0 };
                    let alpha = (0.5 - sgrid_d.cz[iz] / sgrid_d.wz[iz].max(1.0e-6)).clamp(0.0, 1.0) * fl;
                    let ux = if bc > -1.125 || bc < -1.75 { u } else { 0.0 };
                    let mut sc = make_sk_scell(
                        alpha as f32,
                        (1.0e-5 * fl) as f32,
                        bc as f32,
                        [sgrid_d.cx[ix] as f32, sgrid_d.cy[iy] as f32, sgrid_d.cz[iz] as f32],
                        [ux as f32, 0.0, 0.0],
                        [sgrid_d.wx[ix] as f32, sgrid_d.wy[iy] as f32, sgrid_d.wz[iz] as f32],
                    );
                    sc._1._1._2.re = 1.0;
                    base_cells.push(sc);
                }
            }
        }
        let mut grid = rt.buffer_from_slice(&base_cells).map_err(|e| e.to_string())?;
        runner_d.slice_hull(&mut grid, sk_cfg)?;
        // Zero solid velocities where `phi <= 0.0`
        {
            let mut host = grid.to_vec();
            for sc in &mut host {
                if sc._1._1._2.re <= 0.0 {
                    sc._1._2._2._1 = sk::Vec3::default();
                }
            }
            grid = rt.buffer_from_slice(&host).map_err(|e| e.to_string())?;
        }
        let mut kw: Buffer<sk::Complex> = rt.alloc_zeroed(n_cells_d).map_err(|e| e.to_string())?;
        runner_d.step_fluid_n(&mut grid, &mut kw, sk_cfg, SkSea::default(), n_steps_d)?;

        let (mut fx_s, mut fy_s, mut mz_s) = (0.0_f64, 0.0_f64, 0.0_f64);
        for _ in 0..4 {
            runner_d.step_fluid_n(&mut grid, &mut kw, sk_cfg, SkSea::default(), 12)?;
            let w = runner_d.eval_forces(&grid, sk_cfg)?;
            fx_s += w._2._1.x as f64;
            fy_s += w._2._1.y as f64;
            mz_s += w._2._2.z as f64;
        }
        let (fx_w, fy_w, mz_w) = (fx_s / 4.0, fy_s / 4.0, mz_s / 4.0);
        let fx_body = -(fx_w * cb + fy_w * sb);
        let fy_body = -fx_w * sb + fy_w * cb;
        let mz_body = -mz_w;
        let q_a = 0.5 * rho_ins * u * u * a0;
        let xp = fx_body / q_a;
        let yp = fy_body / q_a;
        let np_v = mz_body / (q_a * l5);
        let fx_err = (fx_body - fx_efd) / fx_efd;
        let fy_err = (fy_body - fy_efd) / fy_efd;
        let mz_err = (mz_body - mz_efd) / mz_efd;
        if ![fx_body, fy_body, mz_body, fx_err, fy_err, mz_err].into_iter().all(f64::is_finite) {
            drift_ok = false;
        }
        drift_rows.push(json!({
            "Fn": fn_v,
            "U_m_s": u,
            "grid": format!("{nx_d}x{ny_d}x{nz_d}"),
            "cells": n_cells_d,
            "FX_world_N": fx_w,
            "FY_world_N": fy_w,
            "FX_body_N": fx_body,
            "FX_efd_N": fx_efd,
            "FX_rel_err": fx_err,
            "FY_body_N": fy_body,
            "FY_efd_N": fy_efd,
            "FY_rel_err": fy_err,
            "MZ_body_Nm": mz_body,
            "MZ_efd_Nm": mz_efd,
            "MZ_rel_err": mz_err,
            "X_prime_pred": xp,
            "X_prime_efd": xp_efd,
            "Y_prime_pred": yp,
            "Y_prime_efd": yp_efd,
            "N_prime_pred": np_v,
            "N_prime_efd": np_efd,
        }));
    }
    checks.push(CheckLine::check(
        drift_ok && drift_rows.len() == 3,
        format!("DTMB 5415 static drift beta=10 deg ({:.1}s): {} speeds", t0_d.elapsed().as_secs_f64(), drift_rows.len()),
    ));

    // 3b. DTMB 5415 Free Roll Decay (144x48x30, Fn=0.138, phi0=-10 deg)
    let t0_r = Instant::now();
    let rd = &pmm["dtmb5512_iihr_roll_decay_bilge_keels"];
    let scale_ratio = l5 / rd["Lpp_m"].as_f64().ok_or("missing rd Lpp_m")?;
    let t_phi_efd_wet = rd["T_phi_wet_table5_mean_s"]
        .as_f64()
        .ok_or("missing rd T_phi_wet")?
        * scale_ratio.sqrt();
    let t_phi_efd_dry = rd["T_phi_dry_published_s"]
        .as_f64()
        .ok_or("missing rd T_phi_dry")?
        * scale_ratio.sqrt();
    let gm_target = rd["GM_m"].as_f64().ok_or("missing rd GM_m")? * scale_ratio;
    let kxx_5415 = rd["k_xx_m"].as_f64().ok_or("missing rd k_xx_m")? * scale_ratio;
    let u_roll = rd["Fr"].as_f64().ok_or("missing rd Fr")? * (G_STD * l5).sqrt();
    let vcg_roll = (9.463 / 24.83 - t5) - gm_target;
    let roll_free_step = 5usize;

    let r_roll = run_uniform_sk_case(
        opts,
        rt,
        &UniformSkSpec {
            dims: [144, 48, 30],
            tag: "dtmb5415_roll_decay",
            brick_name: "dtmb5415",
            l: l5,
            b: b5,
            t: t5,
            f: 0.30,
            lcg: 0.50 * l5,
            vcg: vcg_roll,
            mass_full: m5,
            kxx: kxx_5415,
            kyy: 0.25 * l5,
            u: u_roll,
            dof_mask: 8,
            init_roll_deg: -10.0,
            init_yaw_deg: 0.0,
            dx_override: Some(l5 / 44.0),
            n_steps_override: Some(550),
            free_step: Some(roll_free_step),
            fsi_iters: 6,
        },
        None,
    )?;
    let t0_rel = r_roll.rows[roll_free_step - 1].t_s;
    let mut peaks: Vec<(f64, f64)> = vec![(0.0, r_roll.rows[roll_free_step - 1].roll_deg)];
    let n_r = r_roll.rows.len();
    for i in (roll_free_step + 8)..n_r.saturating_sub(10) {
        let phi_i = r_roll.rows[i].roll_deg;
        let mut w_min = f64::INFINITY;
        let mut w_max = f64::NEG_INFINITY;
        for row in &r_roll.rows[(i - 8)..=(i + 8)] {
            w_min = w_min.min(row.roll_deg);
            w_max = w_max.max(row.roll_deg);
        }
        if (phi_i == w_max && phi_i > 0.5) || (phi_i == w_min && phi_i < -0.5) {
            let t_rel = r_roll.rows[i].t_s - t0_rel;
            if t_rel - peaks.last().unwrap().0 > 0.5 {
                peaks.push((t_rel, phi_i));
            }
        }
    }
    let (t_phi_pred, zeta_pred) = if peaks.len() >= 3 {
        let mut half_ts: Vec<f64> = (1..(peaks.len() - 1))
            .map(|k| peaks[k + 1].0 - peaks[k].0)
            .collect();
        half_ts.sort_by(f64::total_cmp);
        let med = if half_ts.len() % 2 == 1 {
            half_ts[half_ts.len() / 2]
        } else {
            0.5 * (half_ts[half_ts.len() / 2 - 1] + half_ts[half_ts.len() / 2])
        };
        let t_p = 2.0 * med;
        let z_p = if peaks[2].1.abs() > 0.1 && peaks[0].1.abs() > 0.1 {
            let dec = (peaks[0].1.abs() / peaks[2].1.abs()).ln();
            Some(dec / (4.0 * PI * PI + dec * dec).sqrt())
        } else {
            None
        };
        (Some(t_p), z_p)
    } else {
        (None, None)
    };
    let efd_dec = (10.0_f64 / 7.1727_f64).ln();
    let zeta_efd = efd_dec / (4.0 * PI * PI + efd_dec * efd_dec).sqrt();
    let t_phi_rel = t_phi_pred.map(|tp| (tp - t_phi_efd_wet) / t_phi_efd_wet);
    checks.push(CheckLine::check(
        t_phi_pred.is_some_and(f64::is_finite) && zeta_pred.is_some_and(f64::is_finite),
        format!(
            "DTMB 5415 free roll decay ({:.1}s): T_phi={:.3} s (EFD {t_phi_efd_wet:.3} s), zeta={:.4}",
            t0_r.elapsed().as_secs_f64(),
            t_phi_pred.unwrap_or(f64::NAN),
            zeta_pred.unwrap_or(f64::NAN)
        ),
    ));

    // 3c. ONR Tumblehome 5613 Full-Appendage Direct-Mesh Brick (144x40x40 4-wall basin)
    let t0_o = Instant::now();
    let onrt = load_json(&opts.repo_root, "validation/literature/t2015_onrt_5613.json")?;
    let mp = &onrt["model_particulars"];
    let tc = &onrt["test_conditions"];
    let l_o = mp["Lwl_m"].as_f64().ok_or("missing ONRT Lwl_m")?;
    let b_o = mp["Bwl_m"].as_f64().ok_or("missing ONRT Bwl_m")?;
    let t_o = mp["T_m"].as_f64().ok_or("missing ONRT T_m")?;
    let f_o = mp["D_m"].as_f64().ok_or("missing ONRT D_m")? - t_o;
    let m_o = mp["displacement_kg"].as_f64().ok_or("missing ONRT displacement_kg")?;
    let u_o = tc["nominal_speed_m_s"].as_f64().ok_or("missing ONRT nominal_speed_m_s")?;
    let lam_l = tc["lambda_over_Lwl"].as_f64().ok_or("missing ONRT lambda_over_Lwl")?;
    let h_ov_lam = tc["H_over_lambda"].as_f64().ok_or("missing ONRT H_over_lambda")?;
    let amp_o = 0.5 * h_ov_lam * lam_l * l_o;
    let lcg_o = 0.5144 * l_o;
    let kyy_o = mp["kyy_over_Lwl"].as_f64().ok_or("missing ONRT kyy_over_Lwl")? * l_o;
    let i55_o = m_o * kyy_o * kyy_o;

    let (sgrid_o, water_depth_o, dx_fo, dy_fo, dz_fo) =
        build_onrt_grid(l_o, b_o, t_o, f_o, lcg_o, amp_o)?;
    let dims_o = sgrid_o.dims();
    let [nx_o, ny_o, nz_o] = dims_o;
    let dx_ref_o = dx_fo.min(dy_fo).min(dz_fo);
    let eps_sdf_o = 0.85 * dx_ref_o;

    let bk_o = shift_brick_origin(&load_brick(&opts.repo_root, "onrt_5613")?, -lcg_o, 0.0, 0.0);
    let mut runner_o = SkStretchedFsiRunner::new(rt, &bk_o, dims_o, 0.0)?;

    let mut wx_sp_o = vec![0.0_f64; nx_o];
    for (i, v) in wx_sp_o.iter_mut().enumerate() {
        if i <= 2 || i >= nx_o - 3 {
            *v = 1.0;
        } else if i < 20 {
            *v = ((20.0 - (i as f64)) / 18.0).powi(2);
        } else if i >= nx_o - 20 {
            *v = (((i as f64) - ((nx_o - 21) as f64)) / 18.0).powi(2);
        }
    }
    let mut wy_sp_o = vec![0.0_f64; ny_o];
    for j in 1..(ny_o - 1) {
        if j < 8 {
            wy_sp_o[j] = ((8.0 - (j as f64)) / 7.0).powi(2);
        } else if j >= ny_o - 8 {
            wy_sp_o[j] = (((j as f64) - ((ny_o - 9) as f64)) / 7.0).powi(2);
        }
    }

    let build_onrt_tank = |u_val: f64, w_a: f64, w_kx: f64, w_om0: f64| -> Vec<SkSCell> {
        let k_safe = w_kx.abs().max(1.0e-4);
        let kh_safe = (k_safe * water_depth_o).max(0.05);
        let e0 = (-2.0 * kh_safe).exp();
        let inv_1_m_e0 = 1.0 / (1.0 - e0).max(1.0e-6);
        let mut cells = Vec::with_capacity(nx_o * ny_o * nz_o);
        for ix in 0..nx_o {
            let x = sgrid_o.cx[ix];
            let (sp, cp) = (w_kx * x).sin_cos();
            let eta = w_a * cp + 0.5 * k_safe * (w_a * w_a) * (2.0 * cp * cp - 1.0);
            for iy in 0..ny_o {
                let y = sgrid_o.cy[iy];
                let w_perim = wx_sp_o[ix].max(wy_sp_o[iy]);
                for iz in 0..nz_o {
                    let z = sgrid_o.cz[iz];
                    let dz_c = sgrid_o.wz[iz].max(1.0e-6);
                    let bc = if iz == nz_o - 1 {
                        -2.0
                    } else if iy == 0 || iy == ny_o - 1 || iz == 0 {
                        -1.25
                    } else {
                        w_perim
                    };
                    let fl = if bc > -1.125 { 1.0 } else { 0.0 };
                    let a_wave = (0.5 + (eta - z) / dz_c).clamp(0.0, 1.0);
                    let zw = (z - eta).min(0.0);
                    let sz = (zw + water_depth_o).clamp(0.0, water_depth_o);
                    let ep = (k_safe * (sz - water_depth_o)).exp();
                    let em = (-k_safe * (sz + water_depth_o)).exp();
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
                        [sgrid_o.wx[ix] as f32, sgrid_o.wy[iy] as f32, sgrid_o.wz[iz] as f32],
                    );
                    sc._1._1._2.re = 1.0;
                    sc._1._2._2._2._1.x = (p_w * fl) as f32;
                    sc._1._2._2._2._1.y = (p_w * fl) as f32;
                    cells.push(sc);
                }
            }
        }
        cells
    };

    let hull_dims_o = [l_o, b_o, t_o, f_o, 0.0];
    let cal_o = runner_o.run_implicit_fsi(
        &build_onrt_tank(0.0, 0.0, 0.0, 0.0),
        &SkImplicitFsiConfig {
            steps: 2,
            dof_mask: 0,
            dt: 0.005 * l_o.sqrt(),
            dx_ref: dx_ref_o,
            u_inf: 0.0,
            w_amp_target: 0.0,
            w_kx: 0.0,
            w_ky: 0.0,
            w_om0: 0.0,
            omega_e: 0.0,
            water_depth: water_depth_o,
            hull_dims: hull_dims_o,
            eps_sdf: eps_sdf_o,
            z_cg0: 0.0,
            mass_full: m_o,
            i44_full: 1.0,
            i55_full: i55_o,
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
    let cal_o_row = cal_o.rows.last().ok_or("empty ONRT cal trace")?;
    let (fz_tare_o, my_tare_o) = (cal_o_row.fz_n, cal_o_row.my_nm);

    // Calm ONRT
    let dt_c0 = (0.24 * dx_fo / u_o).min(0.012 * l_o.sqrt());
    let n_c0 = ((3.5 * l_o / (u_o * dt_c0)).round() as usize).clamp(350, 6000);
    let tr_c0 = runner_o.run_implicit_fsi(
        &build_onrt_tank(u_o, 0.0, 0.0, 0.0),
        &SkImplicitFsiConfig {
            steps: n_c0,
            dof_mask: 20,
            dt: dt_c0,
            dx_ref: dx_ref_o,
            u_inf: u_o,
            w_amp_target: 0.0,
            w_kx: 0.0,
            w_ky: 0.0,
            w_om0: 0.0,
            omega_e: 0.0,
            water_depth: water_depth_o,
            hull_dims: hull_dims_o,
            eps_sdf: eps_sdf_o,
            z_cg0: 0.0,
            mass_full: m_o,
            i44_full: 1.0,
            i55_full: i55_o,
            fz_tare: fz_tare_o,
            my_tare: my_tare_o,
            init_roll_rad: 0.0,
            init_pitch_rad: 0.0,
            init_yaw_rad: 0.0,
            gamma_r: 1.0,
            ramp_steps: 0,
            free_step: Some(20),
            fsi_iters: 6,
        },
    )?;
    let (c0_fx, _, _, c0_hv, _, c0_pt) = mean_tail_rows(&tr_c0.rows, 0.70);

    // Head-wave ONRT (lam/L = 1.0)
    let lam_val = lam_l * l_o;
    let w_kx = 2.0 * PI / lam_val;
    let w_om0 = (G_STD * w_kx * (w_kx * water_depth_o).tanh()).sqrt();
    let w_ome = w_om0 + w_kx * u_o;
    let t_e = 2.0 * PI / w_ome;
    let w_est = (2.5 * w_om0 * amp_o).max(0.35);
    let dt_w = (0.24 * dx_fo / u_o)
        .min(0.22 * dz_fo / w_est)
        .min(t_e / 120.0)
        .min(0.012 * l_o.sqrt());
    let n_w = ((5.0 * t_e / dt_w).round() as usize).clamp(350, 6000);
    let tr_w = runner_o.run_implicit_fsi(
        &build_onrt_tank(u_o, amp_o, w_kx, w_om0),
        &SkImplicitFsiConfig {
            steps: n_w,
            dof_mask: 20,
            dt: dt_w,
            dx_ref: dx_ref_o,
            u_inf: u_o,
            w_amp_target: amp_o,
            w_kx,
            w_ky: 0.0,
            w_om0,
            omega_e: w_ome,
            water_depth: water_depth_o,
            hull_dims: hull_dims_o,
            eps_sdf: eps_sdf_o,
            z_cg0: 0.0,
            mass_full: m_o,
            i44_full: 1.0,
            i55_full: i55_o,
            fz_tare: fz_tare_o,
            my_tare: my_tare_o,
            init_roll_rad: 0.0,
            init_pitch_rad: 0.0,
            init_yaw_rad: 0.0,
            gamma_r: 1.0,
            ramp_steps: 0,
            free_step: Some(20),
            fsi_iters: 6,
        },
    )?;
    let t_end_w = tr_w.rows.last().map(|r| r.t_s).unwrap_or(0.0);
    let mut ts_m = Vec::new();
    let mut hv_m = Vec::new();
    let mut pt_rad_m = Vec::new();
    let mut fx_m = Vec::new();
    for r in &tr_w.rows {
        if r.t_s >= t_end_w - 2.0 * t_e {
            ts_m.push(r.t_s);
            hv_m.push(r.heave_m);
            pt_rad_m.push(r.pitch_deg.to_radians());
            fx_m.push(r.fx_n);
        }
    }
    let ch = harmonic_1st_fit(&ts_m, &hv_m, w_ome)?;
    let cp_f = harmonic_1st_fit(&ts_m, &pt_rad_m, w_ome)?;
    let rao_h = ch[1].hypot(ch[2]) / amp_o.max(1.0e-9);
    let rao_p = cp_f[1].hypot(cp_f[2]) / (w_kx * amp_o).max(1.0e-9);
    let fx_dc = harmonic_dc_fit(&ts_m, &fx_m, w_ome)?;
    let st_h0 = &onrt["wave_cases"]["head_000"]["steady_statistics"];
    let efd_h_rao = 2.0_f64.sqrt() * st_h0["Z/zeta_a"]["std"].as_f64().ok_or("missing ONRT Z std")?;
    let efd_p_rao =
        2.0_f64.sqrt() * st_h0["Pitch/k/zeta_a"]["std"].as_f64().ok_or("missing ONRT Pitch std")?;

    checks.push(CheckLine::check(
        [c0_fx, c0_hv, c0_pt, rao_h, rao_p, fx_dc, ch[0], cp_f[0]]
            .into_iter()
            .all(f64::is_finite),
        format!(
            "ONRT 5613 4-wall basin ({:.1}s): Heave RAO={rao_h:.3} (EFD {efd_h_rao:.3}), Pitch RAO={rao_p:.3} (EFD {efd_p_rao:.3})",
            t0_o.elapsed().as_secs_f64()
        ),
    ));

    let peaks_json: Vec<Value> = peaks.iter().take(8).map(|&(t, p)| json!([t, p])).collect();
    Ok((
        checks,
        json!({
            "dtmb5415_static_drift": drift_rows,
            "dtmb5415_roll_decay": {
                "T_phi_pred_s": t_phi_pred,
                "T_phi_efd_wet_scaled_s": t_phi_efd_wet,
                "T_phi_efd_dry_scaled_s": t_phi_efd_dry,
                "T_phi_wet_rel_err": t_phi_rel,
                "zeta_pred": zeta_pred,
                "zeta_efd_with_bk": zeta_efd,
                "release_t0_s": t0_rel,
                "peaks_t_phi": peaks_json,
            },
            "onrt_5613": {
                "calm": {
                    "tag": "onrt_calm",
                    "mean_fx_N": c0_fx,
                    "mean_heave_mm": c0_hv,
                    "mean_pitch_deg": c0_pt,
                },
                "head_000": {
                    "tag": "onrt_head000",
                    "lam_over_L": lam_l,
                    "rao_heave": rao_h,
                    "rao_pitch": rao_p,
                    "mean_fx_N": fx_dc,
                    "mean_heave_mm": ch[0] * 1.0e3,
                    "mean_pitch_deg": cp_f[0].to_degrees(),
                },
                "efd_heave_rao_rms": efd_h_rao,
                "efd_pitch_rao_rms": efd_p_rao,
            },
        }),
    ))
}

// =============================================================================
// Suite 4: DTMB Series 62 Model 4667-1 & USNA N15 Stepped Planing
// =============================================================================

fn run_planing_suite(
    opts: &ValidateOptions,
    rt: &Runtime,
) -> Result<(CheckLine, Value), String> {
    let t0 = Instant::now();
    let s62 = load_json(&opts.repo_root, "validation/literature/dtmb_series62_4667.json")?;
    let p = &s62["model_4667_1_particulars"]["scaled_newcastle_model"];
    let lp = p["Lp_m"].as_f64().ok_or("missing s62 Lp_m")?;
    let bp = p["Bpx_m"].as_f64().ok_or("missing s62 Bpx_m")?;
    let mass = p["displacement_kg"].as_f64().ok_or("missing s62 displacement_kg")?;
    let w = mass * G_STD;
    let lcg_from_bow = lp - p["LCG_fwd_transom_m"].as_f64().ok_or("missing s62 LCG")?;
    let vcg_s62 = p["VCG_above_keel_m"].as_f64().ok_or("missing s62 VCG")? - 0.04495;
    let h_sim_s62 = 24.0 * (lp / 50.0);

    let cb_arr = s62["clement_blount_1963_deep_water_R_over_W"]["by_Lp_over_Bpx_and_Ap_over_vol23"]
        .as_array()
        .ok_or("missing s62 CB1963 table")?;
    let newc = s62["newcastle_tank_scaled_4667_1_bare"]
        .as_array()
        .ok_or("missing s62 newcastle table")?;

    let target_fns = [1.21_f64, 1.68, 2.08, 2.50, 2.73];
    let s62_dims = [176usize, 32, 36];
    let bk_s62 = shift_brick_origin(
        &load_brick(&opts.repo_root, "dtmb_series62_4667")?,
        -lcg_from_bow,
        0.0,
        -vcg_s62,
    );
    let mut s62_runner = SkStretchedFsiRunner::new(rt, &bk_s62, s62_dims, 0.0)?;
    let mut s62_rows = Vec::new();
    let mut all_ok = true;
    for row in newc {
        let fn_v = row["Fn_nabla"].as_f64().ok_or("missing s62 Fn_nabla")?;
        let fn_r2 = (fn_v * 100.0).round() / 100.0;
        if !target_fns.iter().any(|&t| (fn_r2 - t).abs() < 1.0e-6) {
            continue;
        }
        let u = row["V_m_s"].as_f64().ok_or("missing s62 V_m_s")?;
        let tank_shallow_rw = row["RT_over_Delta"]
            .as_f64()
            .ok_or("missing s62 RT_over_Delta")?;
        let tank_trim = row["trim_deg"].as_f64().ok_or("missing s62 trim_deg")?;
        let tank_rise = row["cg_rise_mm"]
            .as_f64()
            .ok_or("missing s62 cg_rise_mm")?;
        let fnh_sim = u / (G_STD * h_sim_s62).sqrt();
        let res = run_uniform_sk_case(
            opts,
            rt,
            &UniformSkSpec {
                dims: s62_dims,
                tag: &format!("s62_fn{fn_v:.2}"),
                brick_name: "dtmb_series62_4667",
                l: lp,
                b: bp,
                t: 0.045,
                f: 0.09,
                lcg: lcg_from_bow,
                vcg: vcg_s62,
                mass_full: mass,
                kxx: 0.35 * bp,
                kyy: 0.25 * lp,
                u,
                dof_mask: 20,
                init_roll_deg: 0.0,
                init_yaw_deg: 0.0,
                dx_override: None,
                n_steps_override: None,
                free_step: Some(20),
                fsi_iters: 6,
            },
            Some(&mut s62_runner),
        )?;
        let (mean_fx, _, _, mean_hv, _, mean_pt) = mean_tail_rows(&res.rows, 0.70);
        let r_over_w = mean_fx / w;
        let cb_ref = cb_arr
            .iter()
            .find(|r| r["Fn_nabla"].as_f64().is_some_and(|f| ((f * 100.0).round() / 100.0 - fn_r2).abs() < 1.0e-6))
            .and_then(|r| r["interp_4667_1"].as_f64())
            .ok_or_else(|| format!("missing CB1963 interp_4667_1 for Fn_nabla={fn_r2:.2}"))?;
        let cb_err = (r_over_w - cb_ref) / cb_ref;
        if ![mean_fx, r_over_w, mean_pt, mean_hv].into_iter().all(f64::is_finite) {
            all_ok = false;
        }
        s62_rows.push(json!({
            "Fn_nabla": fn_v,
            "U_m_s": u,
            "Fnh_sim": fnh_sim,
            "R_N": mean_fx,
            "R_over_W": r_over_w,
            "CB1963_R_over_W": cb_ref,
            "CB1963_rel_err": cb_err,
            "tank_shallow_R_over_W": tank_shallow_rw,
            "trim_deg": mean_pt,
            "tank_trim_deg": tank_trim,
            "rise_mm": mean_hv,
            "tank_rise_mm": tank_rise,
        }));
    }

    // 4b. USNA N15 double-stepped planing hull (14.7 kg, L = 1.560 m)
    let (l_n15, b_n15, t_n15) = (1.55976_f64, 0.340_f64, 0.085_f64);
    let m_n15 = 14.7_f64;
    let u_n15 = 4.0 * (G_STD * (m_n15 / RHO_FW).cbrt()).sqrt();
    let r_n15 = run_uniform_sk_case(
        opts,
        rt,
        &UniformSkSpec {
            dims: [176, 32, 36],
            tag: "usna_n15_fr4",
            brick_name: "usna_n15",
            l: l_n15,
            b: b_n15,
            t: t_n15,
            f: 0.12,
            lcg: 0.62 * l_n15,
            vcg: 0.02,
            mass_full: m_n15,
            kxx: 0.35 * b_n15,
            kyy: 0.25 * l_n15,
            u: u_n15,
            dof_mask: 20,
            init_roll_deg: 0.0,
            init_yaw_deg: 0.0,
            dx_override: None,
            n_steps_override: None,
            free_step: Some(20),
            fsi_iters: 6,
        },
        None,
    )?;
    let (n15_fx, n15_fy, n15_mz, n15_hv, n15_rl, n15_pt) = mean_tail_rows(&r_n15.rows, 0.70);
    let t_end_n15 = r_n15.rows.last().map(|r| r.t_s).unwrap_or(0.0);
    if ![n15_fx, n15_hv, n15_pt].into_iter().all(f64::is_finite) {
        all_ok = false;
    }

    let check = CheckLine::check(
        all_ok && s62_rows.len() == 5,
        format!(
            "Planing ({:.1}s): DTMB Series 62 (5 speeds) + USNA N15 Fx={n15_fx:.2} N, trim={n15_pt:+.2} deg",
            t0.elapsed().as_secs_f64()
        ),
    );
    Ok((
        check,
        json!({
            "dtmb_series62_4667": s62_rows,
            "usna_n15_fr4": {
                "tag": "usna_n15_fr4",
                "dt": r_n15.dt,
                "n_steps": r_n15.n_steps,
                "t_end_s": t_end_n15,
                "fz_tare_N": r_n15.fz_tare,
                "mean_fx_N": n15_fx,
                "mean_fy_N": n15_fy,
                "mean_mz_Nm": n15_mz,
                "mean_heave_mm": n15_hv,
                "mean_roll_deg": n15_rl,
                "mean_pitch_deg": n15_pt,
            },
        }),
    ))
}

/// Fast brick-free CPU/Metal smoke test for `bazel test //crates/lam-validate:lam_validate_test`.
pub fn run_smoke(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    // 1. Run full VLM sub-suite live on C99 CPU (< 1s, brick-free!) + verify all production stretched grid dims.
    let (vlm_check, vlm_val) = run_vlm_suite(opts)?;
    let sw_g = build_swath_grid()?;
    let (dr_g, _) = build_drift_grid()?;
    let (on_g, _, _, _, _) = build_onrt_grid(3.147, 0.59, 0.168, 0.18, 0.5144 * 3.147, 0.03)?;
    let dims_ok = sw_g.dims() == [96, 66, 36]
        && dr_g.dims() == [128, 48, 48]
        && on_g.dims() == [144, 40, 40];
    let grid_check = CheckLine::check(
        dims_ok,
        format!(
            "Smoke lit_pass2 grid dims: SWATH={:?}, Drift={:?}, ONRT={:?}",
            sw_g.dims(),
            dr_g.dims(),
            on_g.dims()
        ),
    );
    Ok((
        "cpu".to_string(),
        vec![vlm_check, grid_check],
        json!({
            "suite": "lit_pass2_smoke",
            "vlm": vlm_val,
        }),
    ))
}

/// Full Pass 2 multi-solver literature validation suite (`lit_pass2`).
pub fn run(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    let (run_vlm, run_swath, run_drift, run_plan) = match std::env::var("LAM_LIT_PASS2_ONLY") {
        Ok(raw) => parse_only_str(&raw)?,
        Err(std::env::VarError::NotPresent) => (true, true, true, true),
        Err(std::env::VarError::NotUnicode(_)) => {
            return Err("LAM_LIT_PASS2_ONLY is not valid UTF-8".to_string());
        }
    };
    let is_full = run_vlm && run_swath && run_drift && run_plan;
    let mut suites_obj = if !is_full {
        load_partial_suites(opts.json_out.as_deref())?
    } else {
        Map::new()
    };

    let backend = if opts.bench_gpu {
        Backend::Metal
    } else {
        opts.backend
    };
    let mut checks = Vec::new();
    let mut backend_name = if run_swath || run_drift || run_plan {
        String::new()
    } else {
        "cpu".to_string()
    };

    if run_vlm {
        let (c, v) = run_vlm_suite(opts)?;
        checks.push(c);
        suites_obj.insert("vlm".to_string(), v);
    }

    if run_swath || run_drift || run_plan {
        let rt = Runtime::new(backend).map_err(|e| e.to_string())?;
        backend_name = rt.backend().to_string();
        if run_swath {
            let ifoam = InterfoamSolver::new(&rt)?;
            let (c, v) = run_swath_suite(opts, &rt, &ifoam)?;
            checks.push(c);
            suites_obj.insert("swath".to_string(), v);
        }
        if run_drift {
            let (cs, v) = run_drift_and_onrt_suite(opts, &rt)?;
            checks.extend(cs);
            suites_obj.insert("drift_roll".to_string(), v);
        }
        if run_plan {
            let (c, v) = run_planing_suite(opts, &rt)?;
            checks.push(c);
            suites_obj.insert("planing".to_string(), v);
        }
    }

    Ok((
        backend_name,
        checks,
        json!({
            "suites": Value::Object(suites_obj),
        }),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selection_math_and_grid_dim_helpers() {
        assert_eq!(parse_only_str("").unwrap(), (true, true, true, true));
        assert_eq!(parse_only_str("vlm,planing").unwrap(), (true, false, false, true));
        assert!(parse_only_str("vlm,").is_err());
        assert!(parse_only_str("bogus").is_err());

        assert_eq!(build_swath_grid().unwrap().dims(), [96, 66, 36]);
        assert_eq!(build_drift_grid().unwrap().0.dims(), [128, 48, 48]);
        assert_eq!(
            build_onrt_grid(3.147, 0.59, 0.168, 0.18, 0.5144 * 3.147, 0.03).unwrap().0.dims(),
            [144, 40, 40]
        );

        // Harmonic DC & 1st-harmonic recovery on exact synthetic wave signal.
        let omega = 3.2_f64;
        let ts: Vec<f64> = (0..100).map(|i| (i as f64) * 0.05).collect();
        let ys: Vec<f64> = ts
            .iter()
            .map(|&t| 1.5 + 0.4 * (omega * t).cos() - 0.3 * (omega * t).sin() + 0.2 * (2.0 * omega * t).cos())
            .collect();
        let dc = harmonic_dc_fit(&ts, &ys, omega).unwrap();
        assert!((dc - 1.5).abs() < 1.0e-10, "dc={dc}");
        let ys1: Vec<f64> = ts
            .iter()
            .map(|&t| -0.25 + 0.6 * (omega * t).cos() + 0.8 * (omega * t).sin())
            .collect();
        let c1 = harmonic_1st_fit(&ts, &ys1, omega).unwrap();
        assert!((c1[0] - (-0.25)).abs() < 1.0e-10);
        assert!((c1[1].hypot(c1[2]) - 1.0).abs() < 1.0e-10);
        assert!(pearson_r(&[1.0, f64::NAN], &[1.0, 2.0]).is_nan());

        // lstsq_small error paths: underdetermined, singular, and non-finite inputs.
        assert!(lstsq_small(&[[1.0, 0.0]], &[1.0]).is_err());
        assert!(lstsq_small(&[[1.0, 1.0], [2.0, 2.0]], &[1.0, 2.0]).is_err());
        assert!(lstsq_small(&[[1.0, f64::NAN], [0.0, 1.0]], &[1.0, 1.0]).is_err());
        assert!(lstsq_small(&[[1.0, 0.0], [0.0, 1.0]], &[1.0, f64::INFINITY]).is_err());

        // load_partial_suites: missing file -> empty map; valid JSON -> preserved; invalid JSON / missing suites -> Err.
        let tmp = std::env::temp_dir().join(format!(
            "lam_lit_pass2_test_{}_{}.json",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        assert!(load_partial_suites(Some(&tmp)).unwrap().is_empty());
        std::fs::write(&tmp, r#"{"suites":{"vlm":{"ok":true}}}"#).unwrap();
        let loaded = load_partial_suites(Some(&tmp)).unwrap();
        assert_eq!(loaded.get("vlm").unwrap()["ok"], json!(true));
        std::fs::write(&tmp, r#"{"not_suites":{}}"#).unwrap();
        assert!(load_partial_suites(Some(&tmp)).is_err());
        std::fs::write(&tmp, "{broken").unwrap();
        assert!(load_partial_suites(Some(&tmp)).is_err());
        let _ = std::fs::remove_file(&tmp);

        // Verify top-sidewall corner rails get atmospheric lid BC (-2.0), matching Python.
        let tank = build_uniform_sk_tank([12, 6, 6], 0.1, -0.5, -0.25, -0.3, 0.25, 1.0, 0.0, 0.0, 0.0);
        let corner_top = &tank[2 * 6 * 6 + 0 * 6 + 5];
        assert_eq!(corner_top._1._1._1._2, -2.0_f32);
        assert!((corner_top._1._2._2._1.x - 1.0_f32).abs() < 1e-6);
    }
}
