//! Full M1 closed-mesh SE(3) hydrostatics (`lam_hydro/hydrostatics.lay`)
//! validation suite (`m1`, replacing `scripts/run_validation.py`).
//!
//! Validates:
//! - H1/H2: Wigley smooth mesh hydrostatics + `@grad A_wp` & Scribanti (1904) box-barge GZ(5..25 deg)
//! - H3: Southampton NPL Report 71 10-model hydrostatics (`Cb`, slenderness `L / Vol^(1/3)`)

use lam_hydro::{HydrostaticsSolver, RigidPose};
use lam_rt::Runtime;
use serde_json::{Value, json};

use crate::{CheckLine, ValidateOptions, load_json, max_or_nan};

fn rel_err(a: f64, b: f64, floor: f64) -> f64 {
    if !a.is_finite() || !b.is_finite() {
        return f64::NAN;
    }
    (a - b).abs() / b.abs().max(floor)
}

fn loft_symmetric_half_grid(grid: &[Vec<[f64; 3]>]) -> Vec<[f64; 9]> {
    let nu = grid.len();
    let nv = grid[0].len();
    let mir = |p: [f64; 3]| [p[0], -p[1], p[2]];
    let push_tri = |out: &mut Vec<[f64; 9]>, a: [f64; 3], b: [f64; 3], c: [f64; 3]| {
        out.push([a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]]);
    };
    let mut tris = Vec::with_capacity(nu * nv * 4);
    for i in 0..(nu - 1) {
        for j in 0..(nv - 1) {
            let p00 = grid[i][j];
            let p10 = grid[i + 1][j];
            let p11 = grid[i + 1][j + 1];
            let p01 = grid[i][j + 1];
            let (m00, m10, m11, m01) = (mir(p00), mir(p10), mir(p11), mir(p01));
            push_tri(&mut tris, p00, p01, p11);
            push_tri(&mut tris, p00, p11, p10);
            push_tri(&mut tris, m00, m11, m01);
            push_tri(&mut tris, m00, m10, m11);
        }
        // Bottom keel flat (j = 0)
        let (b0, b1) = (grid[i][0], grid[i + 1][0]);
        let (bm0, bm1) = (mir(b0), mir(b1));
        if b0[1] > 0.0 || b1[1] > 0.0 {
            push_tri(&mut tris, b0, b1, bm1);
            push_tri(&mut tris, b0, bm1, bm0);
        }
        // Deck cap (j = nv - 1)
        let (d0, d1) = (grid[i][nv - 1], grid[i + 1][nv - 1]);
        let (dm0, dm1) = (mir(d0), mir(d1));
        push_tri(&mut tris, d0, dm0, dm1);
        push_tri(&mut tris, d0, dm1, d1);
    }
    // Aft cap (i = 0) & bow cap (i = nu - 1)
    for j in 0..(nv - 1) {
        let (a0, a1) = (grid[0][j], grid[0][j + 1]);
        let (am0, am1) = (mir(a0), mir(a1));
        push_tri(&mut tris, a0, am0, am1);
        push_tri(&mut tris, a0, am1, a1);
        let (f0, f1) = (grid[nu - 1][j], grid[nu - 1][j + 1]);
        let (fm0, fm1) = (mir(f0), mir(f1));
        push_tri(&mut tris, f0, f1, fm1);
        push_tri(&mut tris, f0, fm1, fm0);
    }
    // Ensure positive outward orientation
    let mut vol6 = 0.0_f64;
    for t in &tris {
        let (ax, ay, az) = (t[0], t[1], t[2]);
        let (bx, by, bz) = (t[3], t[4], t[5]);
        let (cx, cy, cz) = (t[6], t[7], t[8]);
        vol6 += ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx);
    }
    if vol6 < 0.0 {
        for t in &mut tris {
            let tmp = [t[3], t[4], t[5]];
            t[3] = t[6];
            t[4] = t[7];
            t[5] = t[8];
            t[6] = tmp[0];
            t[7] = tmp[1];
            t[8] = tmp[2];
        }
    }
    tris
}

pub fn run(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    let rt = Runtime::new(opts.backend).map_err(|e| e.to_string())?;
    let hydro = HydrostaticsSolver::new(&rt)?;
    let backend_name = rt.backend().to_string();

    let mut checks = Vec::new();

    // --- H1 & H2: Wigley mesh hydrostatics + Scribanti box barge GZ(5..25 deg) ---
    let (_, hydro_checks, hydro_json) = crate::hydro_m1::run(opts)?;
    checks.extend(hydro_checks);

    // --- H3: Southampton NPL Report 71 10-model hydrostatics ---
    let npl = load_json(&opts.repo_root, "validation/literature/southampton_npl_r71.json")?;
    let l_npl = npl["L_m"].as_f64().ok_or("missing L_m in southampton_npl_r71.json")?;
    let cb_ref = npl["Cb"].as_f64().ok_or("missing Cb in southampton_npl_r71.json")?;
    let x_over_l: Vec<f64> = npl["x_over_L"]
        .as_array()
        .ok_or("missing x_over_L")?
        .iter()
        .filter_map(Value::as_f64)
        .collect();
    let z_over_t: Vec<f64> = npl["z_over_T"]
        .as_array()
        .ok_or("missing z_over_T")?
        .iter()
        .filter_map(Value::as_f64)
        .collect();
    let hb_norm: Vec<Vec<f64>> = npl["half_breadth_over_half_beam"]
        .as_array()
        .ok_or("missing half_breadth_over_half_beam")?
        .iter()
        .map(|row| {
            row.as_array()
                .map(|a| a.iter().filter_map(Value::as_f64).collect())
                .unwrap_or_default()
        })
        .collect();
    let mut xs_n: Vec<f64> = x_over_l.iter().map(|&xol| -0.5 * l_npl + xol * l_npl).collect();
    let mut hb_rows = hb_norm;
    if xs_n.len() >= 2 && xs_n[xs_n.len() - 1] < xs_n[0] {
        xs_n.reverse();
        hb_rows.reverse();
    }

    let models = npl["models"].as_object().ok_or("missing models in southampton_npl_r71.json")?;
    let mut max_cb_err = 0.0_f64;
    let mut max_slend_err = 0.0_f64;
    for (_m_name, m_spec) in models {
        let lb = m_spec["LB"].as_f64().ok_or("missing LB")?;
        let bt = m_spec["BT"].as_f64().ok_or("missing BT")?;
        let slend_ref = m_spec["slenderness"].as_f64().ok_or("missing slenderness")?;
        let b_m = l_npl / lb;
        let t_m = b_m / bt;
        let zs_m: Vec<f64> = z_over_t.iter().map(|&zt| (zt - 1.0) * t_m).collect();
        let mut grid = Vec::with_capacity(xs_n.len());
        for (i, &x) in xs_n.iter().enumerate() {
            let mut col = Vec::with_capacity(zs_m.len());
            for (j, &z) in zs_m.iter().enumerate() {
                let y = (0.5 * b_m * hb_rows[i][j]).max(0.0);
                col.push([x, y, z]);
            }
            grid.push(col);
        }
        let npl_tris = loft_symmetric_half_grid(&grid);
        let res = hydro.eval_tris_f64(&npl_tris, &RigidPose::identity(), false)?;
        let cb = res.volume / (l_npl * b_m * t_m);
        let slend = l_npl / res.volume.cbrt();
        max_cb_err = max_or_nan(max_cb_err, rel_err(cb, cb_ref, 1.0e-12));
        max_slend_err = max_or_nan(max_slend_err, rel_err(slend, slend_ref, 1.0e-12));
    }
    let h3_ok = max_cb_err.is_finite()
        && max_slend_err.is_finite()
        && max_cb_err < 0.04
        && max_slend_err < 0.015;
    let h3_msg = format!(
        "H3 Southampton NPL 10-model series (hydro_mesh_eval): max_Cb_rel={:.2}%, max_slend_rel={:.2}%",
        100.0 * max_cb_err,
        100.0 * max_slend_err
    );
    checks.push(if h3_ok { CheckLine::pass(h3_msg) } else { CheckLine::fail(h3_msg) });

    let result = json!({
        "suite": "m1",
        "backend": backend_name,
        "hydro": hydro_json,
        "npl_10_models": {
            "count": models.len(),
            "max_cb_rel_err": max_cb_err,
            "max_slenderness_rel_err": max_slend_err,
        }
    });
    Ok((backend_name, checks, result))
}
