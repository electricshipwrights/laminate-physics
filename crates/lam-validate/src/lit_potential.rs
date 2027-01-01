//! Native Rust Expanded Empirical Literature Validation Suite (`lit_potential`, replacing
//! `scripts/validate_literature_suite.py`).
//!
//! Validates compiled Laminate v2 solvers against towing-tank datasets in `validation/literature/`:
//!
//! 1. **`hydro` (`lam_hydro`: `hydro_mesh_eval`, `hydro_mesh_eq_2dof`):**
//!    Series 60 `Cb = 0.60`, ITTC S-175, Fridsma Model A (`C_Delta = 0.608`), and DSYHS Sysser
//!    `01 / 16 / 19 / 20` upright (`0 deg`) + heeled (`10, 20, 30 deg`) mesh hydrostatics.
//! 2. **`hullwave` (`lam_hullwave`: `HullwaveForwardSolver` M6 Surface+WLS steady):**
//!    Wigley Kajitani (1983) 26-station hull wave profiles & `Cw`, Series 60 `Cb = 0.60`,
//!    DSYHS Sysser `01`, JBC Case 1.3a 18-station wave profile, R/V Athena 5365 (Ratcliffe 2007),
//!    DTMB 5415 (Olivieri 2001), and Southampton NPL 4b catamaran series (`s/L = 0.2..0.5`, 20 pts).

use std::time::Instant;

use lam_artifacts::{MeshArtifact, SdfBrickArtifact};
use lam_hullwave::{
    ForwardSteadyConfig, HullPoseSpec, HullwaveCoupledSolver, HullwaveForwardSolver,
    SteadyWaveConfig, TransomMode, bake_offset_hull_brick, build_catamaran_grid,
    build_scaled_isotropic_grid, extract_offset_table_from_brick, ittc78_form_factor_1pk,
    offset_table_to_mesh,
};
use lam_hydro::{EquilibriumConfig, HydrostaticsSolver, RigidPose};
use lam_rt::{Backend, Runtime};
use serde_json::{Map, Value, json};

use crate::{CheckLine, ValidateOptions, load_json, round_dp};

const G: f64 = 9.80665;
const RHO_FW: f64 = 999.0;
const NU_15C: f64 = 1.139e-6;
const NU_20C: f64 = 1.004e-6;

fn ittc57_cf(re_l: f64) -> f64 {
    let lg = re_l.max(1.0e3).log10() - 2.0;
    0.075 / (lg * lg)
}

fn rel_err(pred: f64, reference: f64) -> f64 {
    (pred - reference).abs() / reference.abs().max(1.0e-12)
}

fn json_f64_vec(v: &Value, label: &str) -> Result<Vec<f64>, String> {
    let arr = v.as_array().ok_or_else(|| format!("expected array for {label}"))?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        out.push(
            item.as_f64()
                .ok_or_else(|| format!("expected number at {label}[{i}]"))?,
        );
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
            out.push(
                item.as_f64()
                    .ok_or_else(|| format!("expected number at {label}[{i}][{k}]"))?,
            );
        }
    }
    Ok(out)
}

fn interp1(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    if xp.is_empty() || fp.is_empty() {
        return 0.0;
    }
    if x <= xp[0] {
        return fp[0];
    }
    let last = xp.len() - 1;
    if x >= xp[last] {
        return fp[last];
    }
    let idx = xp.partition_point(|&v| v < x).saturating_sub(1).min(last - 1);
    let dx = (xp[idx + 1] - xp[idx]).max(1.0e-18);
    let t = ((x - xp[idx]) / dx).clamp(0.0, 1.0);
    fp[idx] + t * (fp[idx + 1] - fp[idx])
}

fn linspace(lo: f64, hi: f64, n: usize) -> Vec<f64> {
    if n <= 1 {
        return vec![lo];
    }
    (0..n)
        .map(|i| lo + (hi - lo) * (i as f64) / ((n - 1) as f64))
        .collect()
}

fn pearson_r(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    if n < 2 {
        return f64::NAN;
    }
    let ma = a[..n].iter().sum::<f64>() / (n as f64);
    let mb = b[..n].iter().sum::<f64>() / (n as f64);
    let (mut num, mut da, mut db) = (0.0, 0.0, 0.0);
    for i in 0..n {
        let xa = a[i] - ma;
        let xb = b[i] - mb;
        num += xa * xb;
        da += xa * xa;
        db += xb * xb;
    }
    let denom = (da * db).sqrt();
    if denom <= 1.0e-30 {
        0.0
    } else {
        num / denom
    }
}

fn rmse(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    if n == 0 {
        return f64::NAN;
    }
    let s: f64 = (0..n).map(|i| (a[i] - b[i]).powi(2)).sum();
    (s / (n as f64)).sqrt()
}

fn trapezoid(y: &[f64], x: &[f64]) -> f64 {
    let mut s = 0.0_f64;
    for i in 0..x.len().saturating_sub(1) {
        s += 0.5 * (y[i] + y[i + 1]) * (x[i + 1] - x[i]);
    }
    s
}

/// Exact calm waterplane area `A_wp`, `LCF`, and longitudinal inertia `I_L` at `z = 0`.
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

/// Bilinear hull-side wave profile sampler at `y = hb_wl(x) + 0.5 * dy_core`.
fn sample_hull_wave_profile(
    eta_2d: &[f64],
    x_grid: &[f64],
    y_grid: &[f64],
    xs_hw: &[f64],
    hb_hw_wl: &[f64],
    x_query_hw: &[f64],
) -> Vec<f64> {
    let nx = x_grid.len();
    let ny = y_grid.len();
    let dy_c = y_grid
        .windows(2)
        .map(|w| w[1] - w[0])
        .fold(f64::INFINITY, f64::min);
    let mut out = Vec::with_capacity(x_query_hw.len());
    for &xq in x_query_hw {
        let yw = interp1(xq, xs_hw, hb_hw_wl) + 0.5 * dy_c;
        let ix = x_grid
            .partition_point(|&v| v < xq)
            .saturating_sub(1)
            .min(nx.saturating_sub(2));
        let iy = y_grid
            .partition_point(|&v| v < yw)
            .saturating_sub(1)
            .min(ny.saturating_sub(2));
        let tx = ((xq - x_grid[ix]) / (x_grid[ix + 1] - x_grid[ix]).max(1.0e-12)).clamp(0.0, 1.0);
        let ty = ((yw - y_grid[iy]) / (y_grid[iy + 1] - y_grid[iy]).max(1.0e-12)).clamp(0.0, 1.0);
        let e00 = eta_2d[ix * ny + iy];
        let e10 = eta_2d[(ix + 1) * ny + iy];
        let e01 = eta_2d[ix * ny + (iy + 1)];
        let e11 = eta_2d[(ix + 1) * ny + (iy + 1)];
        out.push(
            (1.0 - tx) * (1.0 - ty) * e00
                + tx * (1.0 - ty) * e10
                + (1.0 - tx) * ty * e01
                + tx * ty * e11,
        );
    }
    out
}

struct PreparedHwHull {
    xs_hw: Vec<f64>,
    zs: Vec<f64>,
    hb_hw: Vec<f64>,
    brick: SdfBrickArtifact,
    mesh: MeshArtifact,
    a_wp: f64,
    i_l: f64,
}

fn prepare_hw_hull(
    name: &str,
    xs_in: &[f64],
    zs_in: &[f64],
    hb_in: &[f64],
    lpp: f64,
    h_brick: f64,
    stride_x: usize,
    stride_z: usize,
) -> Result<PreparedHwHull, String> {
    let nx_in = xs_in.len();
    let mut zs = zs_in.to_vec();
    let mut nz = zs.len();
    let mut hb = hb_in.to_vec();
    if *zs.last().unwrap_or(&0.0) < 0.06 * lpp {
        zs.push(0.06 * lpp);
        let mut ext = Vec::with_capacity(nx_in * (nz + 1));
        for i in 0..nx_in {
            let row = &hb[i * nz..(i + 1) * nz];
            ext.extend_from_slice(row);
            ext.push(row[nz - 1]);
        }
        hb = ext;
        nz += 1;
    }
    let x_mid = 0.5 * (xs_in[0] + xs_in[nx_in - 1]);
    // Flip canonical `-x = bow` (x = 0 at FP, x = L at AP) into HullWave `+x = bow` centered at 0
    let xs_hw: Vec<f64> = xs_in.iter().rev().map(|&x| x_mid - x).collect();
    let mut hb_hw = vec![0.0_f64; nx_in * nz];
    for i in 0..nx_in {
        let i_src = nx_in - 1 - i;
        hb_hw[i * nz..(i + 1) * nz].copy_from_slice(&hb[i_src * nz..(i_src + 1) * nz]);
    }
    let brick = bake_offset_hull_brick(&xs_hw, &zs, &hb_hw, h_brick, 2)?;

    let sx = stride_x.max(1);
    let sz = stride_z.max(1);
    let xs_s: Vec<f64> = xs_hw.iter().step_by(sx).copied().collect();
    let zs_s: Vec<f64> = zs.iter().step_by(sz).copied().collect();
    let mut hb_s = Vec::with_capacity(xs_s.len() * zs_s.len());
    for i in (0..xs_hw.len()).step_by(sx) {
        for k in (0..zs.len()).step_by(sz) {
            hb_s.push(hb_hw[i * nz + k]);
        }
    }
    let mesh = offset_table_to_mesh(name, &xs_s, &zs_s, &hb_s, None)?;
    let (a_wp, _x_cf, i_l) = compute_waterplane_props(&xs_hw, &zs, &hb_hw);
    Ok(PreparedHwHull {
        xs_hw,
        zs,
        hb_hw,
        brick,
        mesh,
        a_wp,
        i_l,
    })
}

fn load_brick_file(opts: &ValidateOptions, brick_name: &str) -> Result<SdfBrickArtifact, String> {
    let path = opts
        .repo_root
        .join(format!("validation/bricks/{brick_name}.json"));
    if !path.is_file() {
        return Err(format!(
            "missing required baked SDF brick `{}` (run `bazel run -c opt //crates/lam-sdf:bake_reference_bricks` or `bazel run -c opt //crates/lam-sdf:bake_cad_bricks` to populate validation/bricks/)",
            path.display()
        ));
    }
    SdfBrickArtifact::read_laminate(&path)
}

fn build_wigley_kajitani_table() -> (Vec<f64>, Vec<f64>, Vec<f64>, f64, f64, f64) {
    let (l_w, b_w, t_w) = (2.5_f64, 0.25_f64, 0.15625_f64);
    let xs_w = linspace(-0.5 * l_w, 0.5 * l_w, 121);
    let mut zs_w = linspace(-t_w, 0.0, 33);
    let zs_hi = linspace(0.0, t_w, 9);
    zs_w.extend_from_slice(&zs_hi[1..]);
    let mut hb_w = Vec::with_capacity(xs_w.len() * zs_w.len());
    for &x in &xs_w {
        let fx = 1.0 - (2.0 * x / l_w).powi(2);
        for &z in &zs_w {
            let fz = if z < 0.0 {
                1.0 - (z / t_w).powi(2)
            } else {
                1.0
            };
            hb_w.push((0.5 * b_w * fx * fz).max(0.0));
        }
    }
    (xs_w, zs_w, hb_w, l_w, b_w, t_w)
}

// =============================================================================
// Suite 1: Mesh SE(3) Hydrostatics (`lam_hydro`: hydro_mesh_eval + hydro_mesh_eq_2dof)
// =============================================================================

fn run_hydro_core(
    opts: &ValidateOptions,
    hydro: &HydrostaticsSolver,
    include_dsyhs_bricks: bool,
) -> Result<(Vec<CheckLine>, Value), String> {
    let mut checks = Vec::new();
    let mut out = Map::new();
    let id_pose = RigidPose::identity();

    // 1a. Series 60 Cb = 0.60 (IIHR 3.048 m geosim)
    let s60 = load_json(&opts.repo_root, "validation/literature/series60_cb060.json")?;
    let p60 = &s60["particulars_cb060_iihr_scale"];
    let lpp60 = p60["Lpp_m"].as_f64().ok_or("missing Series 60 Lpp_m")?;
    let b60 = p60["B_m"].as_f64().ok_or("missing Series 60 B_m")?;
    let t60 = p60["T_m"].as_f64().ok_or("missing Series 60 T_m")?;
    let cb_pub60 = p60["Cb_published"]
        .as_f64()
        .ok_or("missing Series 60 Cb_published")?;
    let xs60 = json_f64_vec(&s60["stations_m"], "series60.stations_m")?;
    let zs60 = json_f64_vec(&s60["levels_m"], "series60.levels_m")?;
    let hb60 = json_f64_mat_flat(
        &s60["half_breadths_m"],
        xs60.len(),
        zs60.len(),
        "series60.half_breadths_m",
    )?;
    let mesh60 = offset_table_to_mesh("series60_cb060", &xs60, &zs60, &hb60, Some(0.05))?;
    let ev60 = hydro.eval(&mesh60, &id_pose, false)?;
    let ref_vol60 = cb_pub60 * lpp60 * b60 * t60;
    let cb_meas60 = ev60.volume / (lpp60 * b60 * t60);
    let err60 = rel_err(ev60.volume, ref_vol60);
    checks.push(CheckLine::check(
        err60 < 0.02,
        format!(
            "Hydro Series 60 Cb=0.60: V={:.5} m^3 (ref {ref_vol60:.5}, {:.2}%), Cb={cb_meas60:.4}, BM_L={:.3} m",
            ev60.volume,
            err60 * 100.0,
            ev60.bm_l
        ),
    ));
    out.insert(
        "series60_cb060".to_string(),
        json!({
            "vol_m3": ev60.volume,
            "ref_vol_m3": ref_vol60,
            "err_vol_rel": err60,
            "cb": cb_meas60,
            "lcb_m": ev60.cb[0],
            "vcb_m": ev60.cb[2],
            "bml_m": ev60.bm_l,
        }),
    );

    // 1b. ITTC S-175 Container Ship (Full Scale, 175 m)
    let s175 = load_json(&opts.repo_root, "validation/literature/s175_container_ship.json")?;
    let lpp175 = s175["particulars"]["Lpp_m"]
        .as_f64()
        .ok_or("missing S-175 Lpp_m")?;
    let ref_vol175 = s175["capytaine_hydrostatics"]["volume_m3"]
        .as_f64()
        .ok_or("missing S-175 capytaine volume_m3")?;
    let xs175 = json_f64_vec(&s175["stations_m"], "s175.stations_m")?;
    let zs175 = json_f64_vec(&s175["levels_m"], "s175.levels_m")?;
    let hb175 = json_f64_mat_flat(
        &s175["half_breadths_m"],
        xs175.len(),
        zs175.len(),
        "s175.half_breadths_m",
    )?;
    let mesh175 = offset_table_to_mesh("s175", &xs175, &zs175, &hb175, Some(1.0))?;
    let ev175 = hydro.eval(&mesh175, &id_pose, false)?;
    let err175 = rel_err(ev175.volume, ref_vol175);
    let lcb175_aft_mid = ev175.cb[0] - 0.5 * lpp175;
    checks.push(CheckLine::check(
        err175 < 0.02,
        format!(
            "Hydro ITTC S-175: V={:.1} m^3 (Capytaine {ref_vol175:.1}, {:.2}%), LCB_aft_mid={lcb175_aft_mid:+.3} m",
            ev175.volume,
            err175 * 100.0
        ),
    ));
    out.insert(
        "s175".to_string(),
        json!({
            "vol_m3": ev175.volume,
            "ref_vol_m3": ref_vol175,
            "err_vol_rel": err175,
            "lcb_aft_mid_m": lcb175_aft_mid,
            "vcb_m": ev175.cb[2],
            "bml_m": ev175.bm_l,
        }),
    );

    // 1c. Fridsma Model A (Config A: C_Delta = 0.608, b = 0.2286 m, static z_wl = 0.052109 m)
    let fr = load_json(&opts.repo_root, "validation/literature/fridsma_planing_series.json")?;
    let pa = &fr["parent_model_A_offsets_Lb5_beta20"];
    let b_fr = pa["B_m"].as_f64().ok_or("missing Fridsma B_m")?;
    let z_wl_fr = 0.052109_f64;
    let vol_fr_ref = 0.608 * b_fr.powi(3);
    let xs_fr = json_f64_vec(&pa["stations_m"], "fridsma.stations_m")?;
    let zs_fr: Vec<f64> = json_f64_vec(&pa["levels_m"], "fridsma.levels_m")?
        .into_iter()
        .map(|z| z - z_wl_fr)
        .collect();
    let hb_fr = json_f64_mat_flat(
        &pa["half_breadths_m"],
        xs_fr.len(),
        zs_fr.len(),
        "fridsma.half_breadths_m",
    )?;
    let mesh_fr = offset_table_to_mesh("fridsma_a", &xs_fr, &zs_fr, &hb_fr, None)?;
    let ev_fr = hydro.eval(&mesh_fr, &id_pose, false)?;
    let err_fr = rel_err(ev_fr.volume, vol_fr_ref);
    checks.push(CheckLine::check(
        err_fr < 0.02,
        format!(
            "Hydro Fridsma A: V={:.6} m^3 (ref {vol_fr_ref:.6}, {:.2}%), LCB={:.4} m",
            ev_fr.volume,
            err_fr * 100.0,
            ev_fr.cb[0]
        ),
    ));
    out.insert(
        "fridsma_a".to_string(),
        json!({
            "vol_m3": ev_fr.volume,
            "ref_vol_m3": vol_fr_ref,
            "err_vol_rel": err_fr,
            "lcb_m": ev_fr.cb[0],
            "bml_m": ev_fr.bm_l,
        }),
    );

    // 1d. DSYHS Sysser 01, 16, 19, 20 — upright (0 deg) + heeled (10, 20, 30 deg)
    if include_dsyhs_bricks {
        let dsyhs = load_json(&opts.repo_root, "validation/literature/dsyhs_yachts.json")?;
        let hs_arr = dsyhs["hydrostatics_model_scale"]
            .as_array()
            .ok_or("missing dsyhs hydrostatics_model_scale")?;
        let mut dsyhs_map = Map::new();
        for (sid, snum) in [("01", 1i64), ("16", 16), ("19", 19), ("20", 20)] {
            let bname = format!("dsyhs_sysser{sid}");
            let r = hs_arr
                .iter()
                .find(|row| row["Sysser"].as_i64() == Some(snum))
                .ok_or_else(|| format!("missing DSYHS Sysser {snum} hydrostatics record"))?;
            let ref_vol0 = r["volc0"].as_f64().ok_or("missing DSYHS volc0")?;
            let ref_lcb0 = r["lcb0"].as_f64().ok_or("missing DSYHS lcb0")?;

            let brick = load_brick_file(opts, &bname)?;
            let (xs, zs, hb) = extract_offset_table_from_brick(&brick, 41, 25)?;
            let mesh = offset_table_to_mesh(&bname, &xs, &zs, &hb, None)?;
            let ev0 = hydro.eval(&mesh, &id_pose, false)?;
            let vol0 = ev0.volume;
            let lcb0 = ev0.cb[0];
            let err_vol0 = rel_err(vol0, ref_vol0);
            let lcb0_dsyhs = 0.8 - lcb0;

            let mut heel_rows = Vec::with_capacity(4);
            let mut max_dv = 0.0_f64;
            for hdeg in [0i32, 10, 20, 30] {
                let eq = hydro.solve_equilibrium_2dof(
                    &mesh,
                    &EquilibriumConfig {
                        heel_deg: hdeg as f64,
                        lcg: lcb0,
                        tcg: 0.0,
                        kg: 0.0,
                        target_vol: vol0,
                        ext_pitch_moment_vol: 0.0,
                        cg_z0: Some(0.0),
                        pitch_deg0: 0.0,
                    },
                )?;
                let ev_h = hydro.eval(&mesh, &eq.pose, false)?;
                let dv = rel_err(ev_h.volume, vol0);
                max_dv = max_dv.max(dv);
                let lcb_h_dsyhs = 0.8 - ev_h.cb[0];
                let lcb_ref = r[&format!("lcb{hdeg}")]
                    .as_f64()
                    .ok_or_else(|| format!("missing DSYHS lcb{hdeg}"))?;
                heel_rows.push(json!({
                    "heel_deg": hdeg,
                    "vol_rel_err": dv,
                    "cg_z_m": eq.pose.cg[2],
                    "trim_deg": eq.trim_deg,
                    "gz_at_kg0_m": eq.gz,
                    "lcb_dsyhs_m": lcb_h_dsyhs,
                    "lcb_ref_m": lcb_ref,
                }));
            }
            checks.push(CheckLine::check(
                err_vol0 < 0.03 && max_dv < 1.0e-5,
                format!(
                    "Hydro DSYHS Sysser {sid}: V0={vol0:.5} (ref {ref_vol0:.5}, {:.2}%), LCB0={lcb0_dsyhs:+.4} (ref {ref_lcb0:+.4}), max_dV={max_dv:.1e}",
                    err_vol0 * 100.0
                ),
            ));
            dsyhs_map.insert(
                bname,
                json!({
                    "vol0_m3": vol0,
                    "ref_vol0_m3": ref_vol0,
                    "err_vol0_rel": err_vol0,
                    "lcb0_dsyhs_m": lcb0_dsyhs,
                    "ref_lcb0_m": ref_lcb0,
                    "bml0_m": ev0.bm_l,
                    "heeled": heel_rows,
                }),
            );
        }
        out.insert("dsyhs".to_string(), Value::Object(dsyhs_map));
    }

    Ok((checks, Value::Object(out)))
}

// =============================================================================
// Suite 2: Nonlinear Steady Surface+WLS (`lam_hullwave` M6 Metal/CPU)
// =============================================================================

fn run_hullwave_suite(
    opts: &ValidateOptions,
    steady: &HullwaveForwardSolver,
    coupled: &HullwaveCoupledSolver,
) -> Result<(Vec<CheckLine>, Value), String> {
    let mut checks = Vec::new();
    let mut out = Map::new();

    // 5a. Wigley Kajitani (1983) 26-station hull wave profiles & Cw (6 Fn, free 2-DOF)
    {
        let kaj = load_json(
            &opts.repo_root,
            "validation/literature/wigley_kajitani_extended.json",
        )?;
        let tbl1 = &kaj["kajitani_1983_table1_wave_profiles_UT_2p5m"];
        let st_2xl = json_f64_vec(&tbl1["stations_2x_over_L"], "wigley.stations_2x_over_L")?;
        let (xs_w, zs_w, hb_w, l_w, b_w, t_w) = build_wigley_kajitani_table();
        let hull = prepare_hw_hull("wigley_kajitani", &xs_w, &zs_w, &hb_w, l_w, 0.008, 2, 1)?;
        let tank = build_scaled_isotropic_grid(l_w, 0.02, 0.40, None);
        let nz_h = hull.zs.len();
        let iz_wl = hull
            .zs
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .map(|(k, _)| k)
            .unwrap_or(0);
        let hb_wl: Vec<f64> = (0..hull.xs_hw.len())
            .map(|i| hull.hb_hw[i * nz_h + iz_wl])
            .collect();
        let x_query: Vec<f64> = st_2xl.iter().map(|&s| -0.5 * l_w * s).collect();
        let s_w = 0.9293_f64;
        let m_w = RHO_FW * (4.0 / 9.0) * l_w * b_w * t_w;
        let mut rows = Vec::new();
        let mut min_r = f64::INFINITY;
        for (fn_str, fn_val) in [
            ("Fn_0.250", 0.250_f64),
            ("Fn_0.267", 0.267),
            ("Fn_0.289", 0.289),
            ("Fn_0.316", 0.316),
            ("Fn_0.354", 0.354),
            ("Fn_0.408", 0.408),
        ] {
            let u = fn_val * (G * l_w).sqrt();
            let q_dyn = 0.5 * RHO_FW * u * u * s_w;
            let cfg = ForwardSteadyConfig {
                steady: SteadyWaveConfig {
                    speed: u,
                    rho: RHO_FW,
                    grav: G,
                    free_2dof: true,
                    mass_kg: Some(m_w),
                    a_wp: Some(hull.a_wp),
                    i_l: Some(hull.i_l),
                    ..SteadyWaveConfig::default()
                },
                transom_mode: TransomMode::Wet,
                max_inner: 35,
                mixing: 0.75,
                use_surface_forces: true,
                ..ForwardSteadyConfig::default()
            };
            let t0 = Instant::now();
            let (rep, field) =
                steady.eval_steady_with_fields(&tank, &hull.brick, Some(&hull.mesh), &cfg)?;
            let wall_s = t0.elapsed().as_secs_f64();
            let rw = rep
                .diagnostics
                .surface_wave_drag_n
                .unwrap_or(rep.result.wave_drag_n);
            let cw_e3 = (rw / q_dyn) * 1.0e3;
            let eta_prof = sample_hull_wave_profile(
                &field.eta, &tank.x, &tank.y, &hull.xs_hw, &hb_wl, &x_query,
            );
            let nd_pred: Vec<f64> = eta_prof.iter().map(|&e| G * e / (u * u)).collect();
            let nd_efd = json_f64_vec(
                &tbl1["free_to_sink_and_trim"][fn_str],
                &format!("wigley.{fn_str}"),
            )?;
            let r_corr = pearson_r(&nd_pred, &nd_efd);
            let rm = rmse(&nd_pred, &nd_efd);
            min_r = min_r.min(r_corr);
            rows.push(json!({
                "Fn": fn_val,
                "Cw_e3": cw_e3,
                "sink_mm": rep.result.sinkage_m * 1.0e3,
                "trim_deg": rep.result.trim_deg,
                "wave_profile_r": r_corr,
                "wave_profile_rmse": rm,
                "wall_s": wall_s,
            }));
        }
        checks.push(CheckLine::check(
            min_r.is_finite() && min_r >= 0.85,
            format!("HullWave Wigley Kajitani 26-pt wave profiles (6 Fn): min r={min_r:.4}"),
        ));
        out.insert("wigley_kajitani_profiles".to_string(), Value::Array(rows));
    }

    // 5b. Series 60 Cb = 0.60 (refined 81x25 table, free 2-DOF vs SRI EFD)
    {
        let s60 = load_json(&opts.repo_root, "validation/literature/series60_cb060.json")?;
        let l60 = s60["particulars_cb060_iihr_scale"]["Lpp_m"]
            .as_f64()
            .ok_or("missing Series 60 Lpp_m")?;
        let xs_raw = json_f64_vec(&s60["stations_m"], "series60.stations_m")?;
        let zs_raw = json_f64_vec(&s60["levels_m"], "series60.levels_m")?;
        let hb_raw = json_f64_mat_flat(
            &s60["half_breadths_m"],
            xs_raw.len(),
            zs_raw.len(),
            "series60.half_breadths_m",
        )?;
        if xs_raw.len() < 2 || zs_raw.len() < 2 {
            return Err("series60_cb060.json requires >= 2 stations and levels".to_string());
        }
        let xs_r = linspace(xs_raw[0], xs_raw[xs_raw.len() - 1], 81);
        let zs_r = linspace(zs_raw[0], zs_raw[zs_raw.len() - 1], 25);
        let nz_raw = zs_raw.len();
        let mut hb_r = vec![0.0_f64; xs_r.len() * zs_r.len()];
        let mut tmp_row = vec![0.0_f64; nz_raw];
        for (i, &xq) in xs_r.iter().enumerate() {
            for k in 0..nz_raw {
                let col: Vec<f64> = (0..xs_raw.len()).map(|j| hb_raw[j * nz_raw + k]).collect();
                tmp_row[k] = interp1(xq, &xs_raw, &col);
            }
            for (k, &zq) in zs_r.iter().enumerate() {
                hb_r[i * zs_r.len() + k] = interp1(zq, &zs_raw, &tmp_row);
            }
        }
        let hull = prepare_hw_hull("series60_hw", &xs_r, &zs_r, &hb_r, l60, 0.010, 1, 1)?;
        let tank = build_scaled_isotropic_grid(l60, 0.02, 0.40, None);
        let hyd0 = coupled.calm_water_mesh_hydrostatics(
            &hull.mesh,
            false,
            [0.0; 3],
            [0.0; 3],
            [1.0, 0.0, 0.0, 0.0],
            RHO_FW,
            G,
        )?;
        let (v60, s60_wet, lcb60) = (hyd0.volume_m3, hyd0.wetted_area_m2, hyd0.lcb_m);
        let m60 = RHO_FW * v60;

        let parse_pair = |arr: &Value, kx: &str, ky: &str| -> Result<(Vec<f64>, Vec<f64>), String> {
            let items = arr.as_array().ok_or_else(|| format!("expected array for {ky}"))?;
            let mut xs = Vec::with_capacity(items.len());
            let mut ys = Vec::with_capacity(items.len());
            for it in items {
                xs.push(it[kx].as_f64().ok_or_else(|| format!("missing {kx}"))?);
                ys.push(it[ky].as_f64().ok_or_else(|| format!("missing {ky}"))?);
            }
            Ok((xs, ys))
        };
        let sri = &s60["efd_cb060_sri"];
        let (fn_cwp, v_cwp) = parse_pair(&sri["Cwp_e3_vs_Fn"], "Fn", "Cwp_e3")?;
        let (fn_ct, v_ct) = parse_pair(&sri["Ct_e3_vs_Fn"], "Fn", "Ct_e3")?;
        let (fn_sk, v_sk) = parse_pair(&sri["sinkage_h_over_L_vs_Fn"], "Fn", "h_over_L")?;
        let (fn_tr, v_tr) = parse_pair(&sri["trim_mrad_vs_Fn"], "Fn", "trim_deg")?;

        let mut rows = Vec::new();
        let mut all_fin = true;
        for fn_val in [0.25_f64, 0.28, 0.316, 0.34] {
            let u = fn_val * (G * l60).sqrt();
            let q_dyn = 0.5 * RHO_FW * u * u * s60_wet;
            let cfg = ForwardSteadyConfig {
                steady: SteadyWaveConfig {
                    speed: u,
                    rho: RHO_FW,
                    grav: G,
                    free_2dof: true,
                    mass_kg: Some(m60),
                    a_wp: Some(hull.a_wp),
                    i_l: Some(hull.i_l),
                    pose: HullPoseSpec {
                        cg: [lcb60, 0.0, 0.0],
                        pivot: [lcb60, 0.0, 0.0],
                        ..HullPoseSpec::default()
                    },
                    ..SteadyWaveConfig::default()
                },
                transom_mode: TransomMode::Auto,
                max_inner: 35,
                mixing: 0.65,
                use_surface_forces: true,
                ..ForwardSteadyConfig::default()
            };
            let t0 = Instant::now();
            let rep = steady.eval_steady(&tank, &hull.brick, Some(&hull.mesh), &cfg)?;
            let wall_s = t0.elapsed().as_secs_f64();
            let rw_surf = rep
                .diagnostics
                .surface_wave_drag_n
                .unwrap_or(rep.result.wave_drag_n);
            let rw_cut = rep.diagnostics.cutcell_wave_drag_n;
            let cw_surf = (rw_surf / q_dyn) * 1.0e3;
            let cw_cut = (rw_cut / q_dyn) * 1.0e3;
            let u_sri = fn_val * (G * 4.0).sqrt();
            let cf_e3 = ittc57_cf(u_sri * 4.0 / NU_20C) * 1.0e3;
            let cwp_efd = interp1(fn_val, &fn_cwp, &v_cwp);
            let ct_efd = interp1(fn_val, &fn_ct, &v_ct);
            let sink_efd_e3 = interp1(fn_val, &fn_sk, &v_sk);
            let trim_efd_deg = interp1(fn_val, &fn_tr, &v_tr);
            let sink_pred_e3 = (rep.result.sinkage_m / l60) * 1.0e3;
            let trim_pred_deg = rep.result.trim_deg;
            all_fin &= cw_surf.is_finite() && sink_pred_e3.is_finite();
            rows.push(json!({
                "Fn": fn_val,
                "Cw_surf_e3": cw_surf,
                "Cw_cut_e3": cw_cut,
                "Cwp_efd_e3": cwp_efd,
                "Ct_surf_e3": cw_surf + cf_e3,
                "Ct_cut_e3": cw_cut + cf_e3,
                "Ct_efd_e3": ct_efd,
                "sink_hL_e3": sink_pred_e3,
                "sink_efd_e3": sink_efd_e3,
                "trim_deg": trim_pred_deg,
                "trim_efd_deg": trim_efd_deg,
                "conv": rep.diagnostics.converged,
                "wall_s": wall_s,
            }));
        }
        checks.push(CheckLine::check(
            all_fin,
            format!("HullWave Series 60 Cb=0.60 M6 free 2-DOF (4 Fn): V={v60:.5} m^3, S={s60_wet:.4} m^2"),
        ));
        out.insert("series60_cb060".to_string(), Value::Array(rows));
    }

    // 5c. DSYHS Sysser 01 (UCI #1, fixed attitude)
    {
        let dsyhs = load_json(&opts.repo_root, "validation/literature/dsyhs_yachts.json")?;
        let hs_arr = dsyhs["hydrostatics_model_scale"]
            .as_array()
            .ok_or("missing dsyhs hydrostatics_model_scale")?;
        let r_hs = hs_arr
            .iter()
            .find(|row| row["Sysser"].as_i64() == Some(1))
            .ok_or("missing DSYHS Sysser 1 hydrostatics")?;
        let uci_arr = dsyhs["uci_upright_resistance"]["hulls"]
            .as_array()
            .ok_or("missing dsyhs uci_upright_resistance.hulls")?;
        let uci_pts = uci_arr
            .iter()
            .find(|h| h["uci_hull_index"].as_i64() == Some(1))
            .ok_or("missing DSYHS UCI hull 1")?["points"]
            .as_array()
            .ok_or("missing DSYHS UCI hull 1 points")?;
        let uci_fns: Vec<f64> = uci_pts.iter().filter_map(|p| p["Fn"].as_f64()).collect();
        let uci_rr: Vec<f64> = uci_pts
            .iter()
            .filter_map(|p| p["Rr_over_W_e3"].as_f64())
            .collect();

        let brick_raw = load_brick_file(opts, "dsyhs_sysser01")?;
        let (xs_b, zs_b, hb_b) = extract_offset_table_from_brick(&brick_raw, 73, 41)?;
        let l_y = r_hs["lwl0"].as_f64().ok_or("missing DSYHS lwl0")?;
        if xs_b.len() < 2 {
            return Err("extracted DSYHS offset table has fewer than 2 stations".to_string());
        }
        let l_oa = xs_b[xs_b.len() - 1] - xs_b[0];
        let hull = prepare_hw_hull("dsyhs_sysser01_hw", &xs_b, &zs_b, &hb_b, l_oa, 0.008, 1, 1)?;
        let tank = build_scaled_isotropic_grid(l_oa, 0.02 * (l_y / l_oa), 0.40, None);
        let hyd0 = coupled.calm_water_mesh_hydrostatics(
            &hull.mesh,
            false,
            [0.0; 3],
            [0.0; 3],
            [1.0, 0.0, 0.0, 0.0],
            RHO_FW,
            G,
        )?;
        let w_y = RHO_FW * hyd0.volume_m3 * G;

        let mut rows = Vec::new();
        let mut all_fin = true;
        for fn_val in [0.30_f64, 0.35, 0.40, 0.45] {
            let u = fn_val * (G * l_y).sqrt();
            let cfg = ForwardSteadyConfig {
                steady: SteadyWaveConfig {
                    speed: u,
                    rho: RHO_FW,
                    grav: G,
                    free_2dof: false,
                    ..SteadyWaveConfig::default()
                },
                transom_mode: TransomMode::Auto,
                max_inner: 30,
                mixing: 0.50,
                use_surface_forces: true,
                ..ForwardSteadyConfig::default()
            };
            let t0 = Instant::now();
            let rep = steady.eval_steady(&tank, &hull.brick, Some(&hull.mesh), &cfg)?;
            let wall_s = t0.elapsed().as_secs_f64();
            let rw_sw = (rep
                .diagnostics
                .surface_wave_drag_n
                .unwrap_or(rep.result.wave_drag_n)
                / w_y)
                * 1.0e3;
            let rw_cc = (rep.diagnostics.cutcell_wave_drag_n / w_y) * 1.0e3;
            let efd_e3 = interp1(fn_val, &uci_fns, &uci_rr);
            all_fin &= rw_sw.is_finite();
            rows.push(json!({
                "Fn": fn_val,
                "Rw_sw_W_e3": rw_sw,
                "Rw_cc_W_e3": rw_cc,
                "Rr_W_efd_e3": efd_e3,
                "conv": rep.diagnostics.converged,
                "wall_s": wall_s,
            }));
        }
        checks.push(CheckLine::check(
            all_fin,
            format!("HullWave DSYHS Sysser 01 M6 (4 Fn): V={:.5} m^3", hyd0.volume_m3),
        ));
        let mut dm = Map::new();
        dm.insert("dsyhs_sysser01".to_string(), Value::Array(rows));
        out.insert("dsyhs".to_string(), Value::Object(dm));
    }

    // 5d. JBC Case 1.3a 18-station experimental hull wave profile (Fn = 0.142)
    {
        let jbc_lit = load_json(
            &opts.repo_root,
            "validation/literature/t2015_jbc_wave_wake.json",
        )?;
        let l_j = jbc_lit["model_particulars"]["Lpp_m"]
            .as_f64()
            .ok_or("missing JBC Lpp_m")?;
        let brick_raw = load_brick_file(opts, "jbc")?;
        let (xs_b, zs_b, hb_b) = extract_offset_table_from_brick(&brick_raw, 81, 45)?;
        let hull = prepare_hw_hull("jbc_hw", &xs_b, &zs_b, &hb_b, l_j, 0.025, 2, 1)?;
        let tank = build_scaled_isotropic_grid(l_j, 0.02, 0.40, None);
        let u_j = 0.142 * (G * l_j).sqrt();
        let cfg = ForwardSteadyConfig {
            steady: SteadyWaveConfig {
                speed: u_j,
                rho: RHO_FW,
                grav: G,
                free_2dof: false,
                ..SteadyWaveConfig::default()
            },
            transom_mode: TransomMode::Wet,
            max_inner: 35,
            mixing: 0.60,
            use_surface_forces: true,
            ..ForwardSteadyConfig::default()
        };
        let t0 = Instant::now();
        let (_rep, field) =
            steady.eval_steady_with_fields(&tank, &hull.brick, Some(&hull.mesh), &cfg)?;
        let wall_s = t0.elapsed().as_secs_f64();

        let nz_h = hull.zs.len();
        let iz_wl = hull
            .zs
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .map(|(k, _)| k)
            .unwrap_or(0);
        let hb_wl: Vec<f64> = (0..hull.xs_hw.len())
            .map(|i| hull.hb_hw[i * nz_h + iz_wl])
            .collect();
        let wp_pts = jbc_lit["hull_wave_profile_case_1_3a"]
            .as_array()
            .ok_or("missing JBC hull_wave_profile_case_1_3a")?;
        let mut xq_j = Vec::with_capacity(wp_pts.len());
        let mut zeta_efd = Vec::with_capacity(wp_pts.len());
        for p in wp_pts {
            let xl = p["x_over_Lpp"].as_f64().ok_or("missing JBC x_over_Lpp")?;
            let zl = p["zeta_over_Lpp"]
                .as_f64()
                .ok_or("missing JBC zeta_over_Lpp")?;
            xq_j.push(0.5 * l_j - xl * l_j);
            zeta_efd.push(zl);
        }
        let zeta_pred: Vec<f64> =
            sample_hull_wave_profile(&field.eta, &tank.x, &tank.y, &hull.xs_hw, &hb_wl, &xq_j)
                .into_iter()
                .map(|e| e / l_j)
                .collect();
        let r_j = pearson_r(&zeta_pred, &zeta_efd);
        let rmse_j = rmse(&zeta_pred, &zeta_efd);
        checks.push(CheckLine::check(
            r_j.is_finite() && r_j >= 0.70,
            format!("HullWave JBC Case 1.3a wave profile (Fn=0.142): r={r_j:.4}, RMSE={rmse_j:.5}"),
        ));
        out.insert(
            "jbc_case_1_3a_wave_profile".to_string(),
            json!({
                "Fn": 0.142,
                "r": r_j,
                "rmse_zeta_over_Lpp": rmse_j,
                "bow_peak_pred": zeta_pred.first().copied().unwrap_or(0.0),
                "bow_peak_efd": zeta_efd.first().copied().unwrap_or(0.0),
                "wall_s": wall_s,
            }),
        );
    }

    // 5e. R/V Athena Model 5365 (Ratcliffe 2007 wet-to-dry transom + ITTC-78 1+k)
    {
        let ath_geom = load_json(&opts.repo_root, "validation/literature/athena_5365.json")?;
        let ath_2007 = load_json(
            &opts.repo_root,
            "validation/literature/athena_5365_compendium_2007.json",
        )?;
        let l_a = ath_geom["Lpp_m"].as_f64().ok_or("missing Athena Lpp_m")?;
        let xs_a = json_f64_vec(&ath_geom["stations_m"], "athena.stations_m")?;
        let zs_a: Vec<f64> = json_f64_vec(&ath_geom["levels_m"], "athena.levels_m")?
            .into_iter()
            .map(|z| z - 0.0070)
            .collect();
        let hb_a = json_f64_mat_flat(
            &ath_geom["half_breadths_m"],
            xs_a.len(),
            zs_a.len(),
            "athena.half_breadths_m",
        )?;
        let hull = prepare_hw_hull("athena_5365_hw", &xs_a, &zs_a, &hb_a, l_a, 0.020, 1, 1)?;
        let hyd0 = coupled.calm_water_mesh_hydrostatics(
            &hull.mesh,
            false,
            [0.0; 3],
            [0.0; 3],
            [1.0, 0.0, 0.0, 0.0],
            RHO_FW,
            G,
        )?;
        let (v_a, s_a0, lcb_a) = (hyd0.volume_m3, hyd0.wetted_area_m2, hyd0.lcb_m);
        let k1_a = ittc78_form_factor_1pk(l_a, 0.836, 0.190, v_a, 1, None);

        let meas = ath_2007["tables_4_5_6_8_measurements"]
            .as_array()
            .ok_or("missing Athena tables_4_5_6_8_measurements")?;
        let mut rows = Vec::with_capacity(meas.len());
        let mut all_fin = true;
        for row in meas {
            let fn_val = row["Fn"].as_f64().ok_or("missing Athena Fn")?;
            let u = row["V_model_m_s"]
                .as_f64()
                .ok_or("missing Athena V_model_m_s")?;
            let tank = build_scaled_isotropic_grid(l_a, 0.02, 0.40, Some(fn_val));
            let upw = 1.0_f64.max((fn_val / 0.45).powi(2));
            let use_cr = fn_val < 0.65;
            let q_dyn = 0.5 * RHO_FW * u * u * s_a0;
            let cfg = ForwardSteadyConfig {
                steady: SteadyWaveConfig {
                    speed: u,
                    rho: RHO_FW,
                    grav: G,
                    upwind: upw,
                    free_2dof: true,
                    mass_kg: Some(RHO_FW * v_a),
                    a_wp: Some(hull.a_wp),
                    i_l: Some(hull.i_l),
                    pose: HullPoseSpec {
                        cg: [lcb_a, 0.0, 0.0],
                        pivot: [lcb_a, 0.0, 0.0],
                        ..HullPoseSpec::default()
                    },
                    ..SteadyWaveConfig::default()
                },
                transom_mode: TransomMode::Auto,
                max_pcg_it: 200,
                use_cross: use_cr,
                max_outer: 4,
                max_inner: if fn_val >= 0.75 { 40 } else { 35 },
                mixing: if fn_val >= 0.65 { 0.45 } else { 0.50 },
                use_surface_forces: true,
                ..ForwardSteadyConfig::default()
            };
            let t0 = Instant::now();
            let rep = steady.eval_steady(&tank, &hull.brick, Some(&hull.mesh), &cfg)?;
            let wall_s = t0.elapsed().as_secs_f64();
            let rw_n = rep
                .diagnostics
                .surface_wave_drag_n
                .unwrap_or(rep.result.wave_drag_n);
            let rf_n = k1_a * ittc57_cf(u * l_a / NU_20C) * q_dyn;
            let rt_n = rw_n + rf_n;
            let cw_e3 = (rw_n / q_dyn) * 1.0e3;
            let r_efd = row["mean_kistler_total_N"]
                .as_f64()
                .or_else(|| row["set1_kistler_total_N"].as_f64());
            let trim_efd = row["trim_bow_up_deg"].as_f64();
            let cw_wc = row["Cw_wavecut_trunc_corr_e3"].as_f64();
            let trim_pred = -rep.result.trim_deg;
            let rt_rel_err = r_efd.filter(|re| re.abs() > 1.0e-12).map(|re| (rt_n - re) / re);
            all_fin &= rt_n.is_finite();
            rows.push(json!({
                "Fn": fn_val,
                "Cw_e3": cw_e3,
                "Cw_wavecut_efd_e3": cw_wc,
                "Rt_pred_N": rt_n,
                "Rt_efd_N": r_efd,
                "Rt_rel_err": rt_rel_err,
                "trim_pred_deg": trim_pred,
                "trim_efd_deg": trim_efd,
                "dry_frac": rep.diagnostics.transom_dry_frac,
                "wall_s": wall_s,
            }));
        }
        checks.push(CheckLine::check(
            all_fin,
            format!(
                "HullWave R/V Athena 5365 ({} speeds, 1+k={k1_a:.3}, M={:.1} kg)",
                rows.len(),
                RHO_FW * v_a
            ),
        ));
        out.insert("athena_5365_2007".to_string(), Value::Array(rows));
    }

    // 5f. DTMB 5415 Warship Hull (Olivieri et al. 2001, Fn = 0.28 & 0.41)
    {
        let lit_master = load_json(
            &opts.repo_root,
            "validation/literature/literature_validation.json",
        )?;
        let dt_meta = &lit_master["cad_hull_benchmarks"]["dtmb_5415"];
        let l_dt = dt_meta["Lpp_m"].as_f64().ok_or("missing DTMB 5415 Lpp_m")?;
        let b_dt = dt_meta["Bwl_m"].as_f64().ok_or("missing DTMB 5415 Bwl_m")?;
        let t_dt = dt_meta["T_m"].as_f64().ok_or("missing DTMB 5415 T_m")?;
        let s_dt = dt_meta["wetted_surface_m2"]
            .as_f64()
            .ok_or("missing DTMB 5415 wetted_surface_m2")?;
        let brick_raw = load_brick_file(opts, "dtmb5415")?;
        let (xs_dt, zs_dt, hb_dt) = extract_offset_table_from_brick(&brick_raw, 185, 49)?;
        let hull = prepare_hw_hull("dtmb5415_hw", &xs_dt, &zs_dt, &hb_dt, l_dt, 0.022, 4, 2)?;
        let hyd0 = coupled.calm_water_mesh_hydrostatics(
            &hull.mesh,
            false,
            [0.0; 3],
            [0.0; 3],
            [1.0, 0.0, 0.0, 0.0],
            RHO_FW,
            G,
        )?;
        let (v_dt, lcb_dt) = (hyd0.volume_m3, hyd0.lcb_m);
        let k1_dt = ittc78_form_factor_1pk(l_dt, b_dt, t_dt, v_dt, 1, None);
        let pts = dt_meta["points"]
            .as_array()
            .ok_or("missing DTMB 5415 points")?;
        let mut rows = Vec::with_capacity(pts.len());
        let mut all_fin = true;
        for pt in pts {
            let fn_val = pt["Fn"].as_f64().ok_or("missing DTMB 5415 Fn")?;
            let ct_efd = pt["Ct_efd_e3"]
                .as_f64()
                .ok_or("missing DTMB 5415 Ct_efd_e3")?;
            let u = fn_val * (G * l_dt).sqrt();
            let tank = build_scaled_isotropic_grid(l_dt, 0.02, 0.40, Some(fn_val));
            let cfg = ForwardSteadyConfig {
                steady: SteadyWaveConfig {
                    speed: u,
                    rho: RHO_FW,
                    grav: G,
                    free_2dof: true,
                    mass_kg: Some(RHO_FW * v_dt),
                    a_wp: Some(hull.a_wp),
                    i_l: Some(hull.i_l),
                    pose: HullPoseSpec {
                        cg: [lcb_dt, 0.0, 0.0],
                        pivot: [lcb_dt, 0.0, 0.0],
                        ..HullPoseSpec::default()
                    },
                    ..SteadyWaveConfig::default()
                },
                transom_mode: TransomMode::Auto,
                max_inner: 35,
                mixing: 0.50,
                use_surface_forces: true,
                ..ForwardSteadyConfig::default()
            };
            let t0 = Instant::now();
            let rep = steady.eval_steady(&tank, &hull.brick, Some(&hull.mesh), &cfg)?;
            let wall_s = t0.elapsed().as_secs_f64();
            let q_s = 0.5 * RHO_FW * u * u * s_dt;
            let rw = rep
                .diagnostics
                .surface_wave_drag_n
                .unwrap_or(rep.result.wave_drag_n);
            let cw_tr = (rw / q_s) * 1.0e3;
            let cf_e3 = k1_dt * ittc57_cf(u * l_dt / NU_20C) * 1.0e3;
            let ct_pred = cw_tr + cf_e3;
            all_fin &= ct_pred.is_finite();
            rows.push(json!({
                "Fn": fn_val,
                "Cw_tr_e3": cw_tr,
                "Ct_pred_e3": ct_pred,
                "Ct_efd_e3": ct_efd,
                "dry_frac": rep.diagnostics.transom_dry_frac,
                "trim_pred_deg": -rep.result.trim_deg,
                "wall_s": wall_s,
            }));
        }
        checks.push(CheckLine::check(
            all_fin,
            format!("HullWave DTMB 5415 ({} speeds, 1+k={k1_dt:.3}, V={v_dt:.4} m^3)", rows.len()),
        ));
        out.insert("dtmb5415".to_string(), Value::Array(rows));
    }

    // 5g. Southampton NPL 4b Catamaran Tunnel Series (s/L = 0.2..0.5 x 5 Fn = 20 EFD points)
    {
        let r71 = load_json(
            &opts.repo_root,
            "validation/literature/southampton_npl_r71.json",
        )?;
        let l_npl = r71["L_m"].as_f64().ok_or("missing NPL L_m")?;
        let m4b = &r71["models"]["4b"];
        let lb = m4b["LB"].as_f64().ok_or("missing NPL 4b LB")?;
        let bt = m4b["BT"].as_f64().ok_or("missing NPL 4b BT")?;
        let b_npl = l_npl / lb;
        let t_npl = b_npl / bt;
        let s_cat_ref = 2.0
            * m4b["area_m2"]
                .as_f64()
                .ok_or("missing NPL 4b area_m2")?;
        let x_ol = json_f64_vec(&r71["x_over_L"], "npl.x_over_L")?;
        let z_ot = json_f64_vec(&r71["z_over_T"], "npl.z_over_T")?;
        let hb_norm = json_f64_mat_flat(
            &r71["half_breadth_over_half_beam"],
            x_ol.len(),
            z_ot.len(),
            "npl.half_breadth_over_half_beam",
        )?;
        let xs_npl: Vec<f64> = x_ol.iter().map(|&s| -0.5 * l_npl + s * l_npl).collect();
        let zs_npl: Vec<f64> = z_ot.iter().map(|&s| -t_npl + s * t_npl).collect();
        let hb_npl: Vec<f64> = hb_norm.iter().map(|&v| 0.5 * b_npl * v).collect();

        let hull = prepare_hw_hull("npl4b_demi", &xs_npl, &zs_npl, &hb_npl, l_npl, 0.005, 1, 1)?;
        let a_wp_cat = 2.0 * hull.a_wp;
        let i_l_cat = 2.0 * hull.i_l;
        let hyd_demi = coupled.calm_water_mesh_hydrostatics(
            &hull.mesh,
            false,
            [0.0; 3],
            [0.0; 3],
            [1.0, 0.0, 0.0, 0.0],
            RHO_FW,
            G,
        )?;
        let v_cat = 2.0 * hyd_demi.volume_m3;
        let lcb_npl = hyd_demi.lcb_m;

        let records = r71["records"].as_array().ok_or("missing NPL records")?;
        let mut rows = Vec::with_capacity(20);
        let mut all_wls_ok = true;
        for (cfg_npl, s_over_l) in [
            ("s0.2", 0.2_f64),
            ("s0.3", 0.3),
            ("s0.4", 0.4),
            ("s0.5", 0.5),
        ] {
            let y_demi = 0.5 * s_over_l * l_npl;
            let k1_cat = ittc78_form_factor_1pk(l_npl, b_npl, t_npl, v_cat, 2, Some(s_over_l));
            for fn_val in [0.30_f64, 0.45, 0.50, 0.60, 0.80] {
                let rec = records
                    .iter()
                    .find(|r| {
                        r["model"].as_str() == Some("4b")
                            && r["config"].as_str() == Some(cfg_npl)
                            && r["Fn"]
                                .as_f64()
                                .is_some_and(|f| (f - fn_val).abs() < 0.006)
                    })
                    .ok_or_else(|| format!("missing NPL 4b record ({cfg_npl}, Fn={fn_val})"))?;
                let u = fn_val * (G * l_npl).sqrt();
                let tank = build_catamaran_grid(l_npl, y_demi, b_npl, 0.02, 0.40, Some(fn_val));
                let upw = (if s_over_l <= 0.25 { 1.15_f64 } else { 1.0 })
                    .max((fn_val / 0.43).powi(2));
                let use_cr = fn_val < 0.65;
                let cfg = ForwardSteadyConfig {
                    steady: SteadyWaveConfig {
                        speed: u,
                        rho: RHO_FW,
                        grav: G,
                        upwind: upw,
                        free_2dof: true,
                        mass_kg: Some(RHO_FW * v_cat),
                        a_wp: Some(a_wp_cat),
                        i_l: Some(i_l_cat),
                        pose: HullPoseSpec {
                            cg: [lcb_npl, 0.0, 0.0],
                            pivot: [lcb_npl, 0.0, 0.0],
                            demihull_offset: y_demi,
                            ..HullPoseSpec::default()
                        },
                        ..SteadyWaveConfig::default()
                    },
                    transom_mode: TransomMode::Auto,
                    max_pcg_it: 200,
                    use_cross: use_cr,
                    max_outer: 4,
                    max_inner: if fn_val >= 0.75 { 40 } else { 35 },
                    mixing: if fn_val >= 0.65 { 0.45 } else { 0.50 },
                    use_surface_forces: true,
                    ..ForwardSteadyConfig::default()
                };
                let t0 = Instant::now();
                let rep = steady.eval_steady(&tank, &hull.brick, Some(&hull.mesh), &cfg)?;
                let wall_s = t0.elapsed().as_secs_f64();
                let q_s = 0.5 * RHO_FW * u * u * s_cat_ref;
                let rw = rep
                    .diagnostics
                    .surface_wave_drag_n
                    .unwrap_or(rep.result.wave_drag_n);
                let cw_tr = (rw / q_s) * 1.0e3;
                let cf_e3 = ittc57_cf(u * l_npl / NU_15C) * 1.0e3;
                let ct_pred = cw_tr + k1_cat * cf_e3;
                let ct_efd = rec["CT_e3"].as_f64().ok_or("missing NPL CT_e3")?;
                let sink_efd = rec["sinkage_pct_T"]
                    .as_f64()
                    .ok_or("missing NPL sinkage_pct_T")?;
                let tr_efd = rec["trim_deg"].as_f64().ok_or("missing NPL trim_deg")?;
                let sink_pred = (-rep.result.sinkage_m / t_npl) * 100.0;
                let tr_pred = -rep.result.trim_deg;
                let rel_e = (ct_pred - ct_efd) / ct_efd;
                all_wls_ok &= rep.diagnostics.n_wet_tris > 0
                    && rep.diagnostics.n_wls_ok == rep.diagnostics.n_wet_tris
                    && ct_pred.is_finite();
                rows.push(json!({
                    "config": cfg_npl,
                    "s_over_L": s_over_l,
                    "Fn": fn_val,
                    "dry_frac": rep.diagnostics.transom_dry_frac,
                    "Cw_tr_e3": cw_tr,
                    "Ct_pred_e3": ct_pred,
                    "Ct_efd_e3": ct_efd,
                    "Ct_rel_err": rel_e,
                    "sink_pct_T_pred": sink_pred,
                    "sink_pct_T_efd": sink_efd,
                    "trim_pred_deg": tr_pred,
                    "trim_efd_deg": tr_efd,
                    "wls_ok": rep.diagnostics.n_wls_ok,
                    "wls_wet": rep.diagnostics.n_wet_tris,
                    "rms": rep.diagnostics.rms_m,
                    "rms0": rep.diagnostics.rms0_m,
                    "converged": rep.diagnostics.converged,
                    "wall_s": wall_s,
                }));
            }
        }
        checks.push(CheckLine::check(
            all_wls_ok,
            format!(
                "HullWave Southampton NPL 4b catamaran series (20 pts, s/L=0.2..0.5): V_cat={v_cat:.5} m^3"
            ),
        ));
        out.insert("npl4b_catamaran".to_string(), Value::Array(rows));
    }

    Ok((checks, Value::Object(out)))
}

fn parse_suite_selection() -> Result<(bool, bool), String> {
    let raw = std::env::var("LAM_LIT_POTENTIAL_ONLY").unwrap_or_default();
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("all") {
        return Ok((true, true));
    }
    let (mut run_hydro, mut run_hw) = (false, false);
    for tok in trimmed.split(',') {
        let t = tok.trim();
        if t.is_empty() {
            continue;
        }
        match t.to_ascii_lowercase().as_str() {
            "hydro" => run_hydro = true,
            "hullwave" => run_hw = true,
            other => {
                return Err(format!(
                    "unrecognized LAM_LIT_POTENTIAL_ONLY token {other:?} (expected comma-separated hydro, hullwave, or all)"
                ));
            }
        }
    }
    if !run_hydro && !run_hw {
        return Err(
            "LAM_LIT_POTENTIAL_ONLY selected no suites (expected hydro, hullwave, or all)"
                .to_string(),
        );
    }
    Ok((run_hydro, run_hw))
}

/// Fast brick-free CI smoke test exercising `lam-hydro` on all 3 literature offset hulls
/// (Series 60 `Cb = 0.60`, ITTC S-175, Fridsma A) plus `lam-hullwave` steady grid builders,
/// `ittc78_form_factor_1pk`, `bake_offset_hull_brick`, and a compact Wigley steady M6 solve.
pub fn run_smoke(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    let sweep_backend = if opts.bench_gpu {
        Backend::Metal
    } else {
        opts.backend
    };
    let rt = Runtime::new(sweep_backend).map_err(|e| e.to_string())?;
    let hydro = HydrostaticsSolver::new(&rt)?;
    let steady = HullwaveForwardSolver::new(&rt)?;
    let backend_name = rt.backend().to_string();

    let (mut checks, hydro_val) = run_hydro_core(opts, &hydro, false)?;

    // Compact Wigley offset-hull brick bake + steady M6 solve + wave profile sampler
    let (l_w, b_w, t_w) = (2.0_f64, 0.20_f64, 0.125_f64);
    let xs_w = linspace(-0.5 * l_w, 0.5 * l_w, 41);
    let zs_w = linspace(-t_w, t_w, 17);
    let mut hb_w = Vec::with_capacity(xs_w.len() * zs_w.len());
    for &x in &xs_w {
        let fx = 1.0 - (2.0 * x / l_w).powi(2);
        for &z in &zs_w {
            let fz = if z < 0.0 {
                1.0 - (z / t_w).powi(2)
            } else {
                1.0
            };
            hb_w.push((0.5 * b_w * fx * fz).max(0.0));
        }
    }
    let hull = prepare_hw_hull("wigley_smoke", &xs_w, &zs_w, &hb_w, l_w, 0.025, 2, 2)?;
    let tank = build_scaled_isotropic_grid(l_w, 0.08, 0.40, Some(0.30));
    let u = 0.30 * (G * l_w).sqrt();
    let cfg = ForwardSteadyConfig {
        steady: SteadyWaveConfig {
            speed: u,
            rho: RHO_FW,
            grav: G,
            free_2dof: false,
            ..SteadyWaveConfig::default()
        },
        transom_mode: TransomMode::Wet,
        max_outer: 1,
        max_inner: 6,
        rtol: 1.0e-5,
        max_pcg_it: 40,
        use_surface_forces: true,
        ..ForwardSteadyConfig::default()
    };
    let (rep, field) =
        steady.eval_steady_with_fields(&tank, &hull.brick, Some(&hull.mesh), &cfg)?;
    let nz_h = hull.zs.len();
    let iz_wl = hull
        .zs
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
        .map(|(k, _)| k)
        .unwrap_or(0);
    let hb_wl: Vec<f64> = (0..hull.xs_hw.len())
        .map(|i| hull.hb_hw[i * nz_h + iz_wl])
        .collect();
    let prof = sample_hull_wave_profile(
        &field.eta,
        &tank.x,
        &tank.y,
        &hull.xs_hw,
        &hb_wl,
        &[-0.8, 0.0, 0.8],
    );
    let k1_mono = ittc78_form_factor_1pk(4.69, 0.836, 0.190, 0.397, 1, None);
    let k1_cat = ittc78_form_factor_1pk(1.60, 1.60 / 9.0, 1.60 / 18.0, 0.025, 2, Some(0.3));
    let cat_tank = build_catamaran_grid(1.60, 0.24, 1.60 / 9.0, 0.02, 0.40, Some(0.50));
    checks.push(CheckLine::check(
        rep.result.wave_drag_n.is_finite()
            && rep.diagnostics.n_wet_tris > 0
            && prof.iter().all(|v| v.is_finite())
            && (1.0..1.5).contains(&k1_mono)
            && (1.1..1.8).contains(&k1_cat)
            && cat_tank.validate().is_ok(),
        format!(
            "Lit-potential smoke steady Wigley & helpers: Rw={:.3} N, WLS {}/{}, k1_mono={k1_mono:.3}, k1_cat={k1_cat:.3}",
            rep.result.wave_drag_n, rep.diagnostics.n_wls_ok, rep.diagnostics.n_wet_tris
        ),
    ));

    Ok((
        backend_name,
        checks,
        json!({
            "suite": "lit_potential_smoke",
            "hydro": hydro_val,
            "k1_mono": round_dp(k1_mono, 4),
            "k1_cat": round_dp(k1_cat, 4),
        }),
    ))
}

/// Full empirical literature pass 1 suite (`lit_potential`: `hydro` + `hullwave`).
pub fn run(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    let (run_hydro, run_hw) = parse_suite_selection()?;
    let sweep_backend = if opts.bench_gpu {
        Backend::Metal
    } else {
        opts.backend
    };
    let rt = Runtime::new(sweep_backend).map_err(|e| e.to_string())?;
    let backend_name = rt.backend().to_string();

    // On partial `LAM_LIT_POTENTIAL_ONLY` runs, seed unselected sections from existing JSON if present.
    let mut suites_obj = if !(run_hydro && run_hw) {
        if let Some(p) = &opts.json_out {
            match std::fs::read_to_string(p) {
                Ok(s) => {
                    let v: Value = serde_json::from_str(&s)
                        .map_err(|e| format!("parse existing partial JSON {}: {e}", p.display()))?;
                    v.get("suites")
                        .and_then(Value::as_object)
                        .cloned()
                        .ok_or_else(|| {
                            format!(
                                "existing partial JSON {} missing object `suites`",
                                p.display()
                            )
                        })?
                }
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
    if run_hydro {
        let hydro = HydrostaticsSolver::new(&rt)?;
        let (h_checks, h_val) = run_hydro_core(opts, &hydro, true)?;
        checks.extend(h_checks);
        suites_obj.insert("hydro".to_string(), h_val);
    }
    if run_hw {
        let steady = HullwaveForwardSolver::new(&rt)?;
        let coupled = HullwaveCoupledSolver::new(&rt)?;
        let (hw_checks, hw_val) = run_hullwave_suite(opts, &steady, &coupled)?;
        checks.extend(hw_checks);
        suites_obj.insert("hullwave".to_string(), hw_val);
    }

    Ok((
        backend_name.clone(),
        checks,
        json!({
            "backend": backend_name,
            "suites": suites_obj,
        }),
    ))
}
