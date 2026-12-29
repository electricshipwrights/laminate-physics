//! Fast analytical M1 hydrostatics & Scribanti (1904) box-barge GZ validation (`hydro_m1` suite)
//! verified against `validation/baselines.json` (`m1_baselines.{wigley_hydrostatics, scribanti_box_barge}`).

use lam_artifacts::{HullStation, StationsSpec};
use lam_hydro::{EquilibriumConfig, HydrostaticsSolver};
use lam_rt::Runtime;
use serde_json::{Value, json};

use crate::{CheckLine, ValidateOptions, load_json, max_or_nan};

pub fn run(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    let rt = Runtime::new(opts.backend).map_err(|e| e.to_string())?;
    let solver = HydrostaticsSolver::new(&rt)?;
    let backend_name = rt.backend().to_string();
    let baselines = load_json(&opts.repo_root, "validation/baselines.json")?;
    let b_w = &baselines["m1_baselines"]["wigley_hydrostatics"];
    let b_sc = &baselines["m1_baselines"]["scribanti_box_barge"];
    let scribanti_tol = baselines["gates"]["M1_hydro_scribanti_rel"]
        .as_f64()
        .unwrap_or(1.0e-4);

    let mut checks = Vec::new();

    // --- H1: Wigley M1 Hydrostatics (L=10m, B=1m, T=0.625m, 101 stations x 7-vtx symmetric poly) ---
    let (l, b, t) = (10.0_f64, 1.0_f64, 0.625_f64);
    let n_sta = 101usize;
    let stations: Vec<HullStation> = (0..n_sta)
        .map(|i| {
            let x = -0.5 * l + l * (i as f64) / ((n_sta - 1) as f64);
            let fx = (1.0 - (2.0 * x / l).powi(2)).max(0.0);
            let y_wl = 0.5 * b * fx;
            let z1 = -2.0 * t / 3.0;
            let z2 = -t / 3.0;
            let y1 = y_wl * (1.0 - (z1 / t).powi(2));
            let y2 = y_wl * (1.0 - (z2 / t).powi(2));
            HullStation {
                x,
                vertices: vec![
                    [0.0, -t],
                    [y1, z1],
                    [y2, z2],
                    [y_wl, 1.0e-6],
                    [-y_wl, 1.0e-6],
                    [-y2, z2],
                    [-y1, z1],
                ],
            }
        })
        .collect();
    let wigley_spec = StationsSpec {
        name: "wigley_m1_101".to_string(),
        units: "m".to_string(),
        stations,
    };

    let v_exact = b_w["V_exact_m3"].as_f64().unwrap();
    let bml_exact = b_w["BML_exact_m"].as_f64().unwrap();
    let awp_exact = b_w["Awp_exact_m2"].as_f64().unwrap();
    // Exact 7-vertex 3-equal-dz piecewise-linear Wigley section integrals (matches run_validation.py)
    let v_poly_exact = (35.0 / 36.0) * v_exact;
    let bml_poly_exact = (36.0 / 35.0) * bml_exact;
    let zs = [-1.0_f64, -2.0 / 3.0, -1.0 / 3.0, 0.0];
    let ys: Vec<f64> = zs.iter().map(|&z| 1.0 - z * z).collect();
    let mut a_num = 0.0;
    let mut mz_num = 0.0;
    for k in 0..3 {
        let dz = zs[k + 1] - zs[k];
        a_num += 0.5 * (ys[k] + ys[k + 1]) * dz;
        mz_num += dz
            * (ys[k] * (2.0 * zs[k] + zs[k + 1]) + ys[k + 1] * (zs[k] + 2.0 * zs[k + 1]))
            / 6.0;
    }
    let zcb_poly_exact = (mz_num / a_num) * t;

    let res_w = solver.eval_bml(&wigley_spec, 0.0, 0.0, true)?;
    let ev_w = (res_w.volume - v_poly_exact).abs() / v_poly_exact;
    let ez_w = (res_w.cb[2] - zcb_poly_exact).abs() / zcb_poly_exact.abs();
    let eb_w = (res_w.bm_l - bml_poly_exact).abs() / bml_poly_exact;
    let awp_w = res_w.waterplane_area_grad_zwl.unwrap_or(0.0);
    let eawp_w = (awp_w - awp_exact).abs() / awp_exact;
    let h1_ok = ev_w < 5.0e-4
        && ez_w < 5.0e-4
        && eb_w < 5.0e-4
        && eawp_w < 5.0e-4
        && res_w.cb[0].abs() < 1.0e-12
        && res_w.cb[1].abs() < 1.0e-12;
    let h1_msg = format!(
        "H1 Wigley M1 hydrostatics + @grad Awp (S=101): V_err={ev_w:.2e}, zCB_err={ez_w:.2e}, BML_err={eb_w:.2e}, Awp_err={eawp_w:.2e}"
    );
    checks.push(if h1_ok { CheckLine::pass(h1_msg) } else { CheckLine::fail(h1_msg) });

    // --- H2: Scribanti (1904) Exact Wall-Sided Box Barge (L=6m, B=2m, T=0.5m, F=0.5m, zCG=0) ---
    let box_poly = vec![[-1.0, -0.5], [1.0, -0.5], [1.0, 0.5], [-1.0, 0.5]];
    let box_spec = StationsSpec {
        name: "scribanti_box_barge".to_string(),
        units: "m".to_string(),
        stations: vec![
            HullStation {
                x: -3.0,
                vertices: box_poly.clone(),
            },
            HullStation {
                x: 3.0,
                vertices: box_poly,
            },
        ],
    };
    let res_b = solver.eval_bml(&box_spec, 0.0, 0.0, true)?;
    let v_sc = b_sc["V_exact_m3"].as_f64().unwrap();
    let zcb_sc = b_sc["zCB_exact_m"].as_f64().unwrap();
    let bml_sc = b_sc["BML_exact_m"].as_f64().unwrap();
    let h2a_err = max_or_nan(
        max_or_nan(
            (res_b.volume - v_sc).abs() / v_sc,
            (res_b.cb[2] - zcb_sc).abs() / zcb_sc.abs(),
        ),
        (res_b.bm_l - bml_sc).abs() / bml_sc,
    );
    let h2a_ok = h2a_err.is_finite() && h2a_err < 1.0e-10;
    let h2a_msg = format!("H2a Scribanti Box Barge M1 hydrostatics: max_rel_err={h2a_err:.2e} (<1e-10)");
    checks.push(if h2a_ok { CheckLine::pass(h2a_msg) } else { CheckLine::fail(h2a_msg) });

    let gm0_sc = b_sc["GM0_exact_m"].as_f64().unwrap();
    let bmt_sc = b_sc["BMT_exact_m"].as_f64().unwrap();
    let mut max_gz_rel = 0.0_f64;
    let mut gz_rows = Vec::new();
    for heel_deg in [5.0_f64, 10.0, 15.0, 20.0, 25.0] {
        let phi = heel_deg.to_radians();
        let gz_exact = phi.sin() * (gm0_sc + 0.5 * bmt_sc * phi.tan().powi(2));
        let eq = solver.solve_equilibrium_2dof(
            &box_spec,
            &EquilibriumConfig {
                heel_deg,
                lcg: 0.0,
                kg: 0.0,
                target_vol: v_sc,
                ext_pitch_moment_vol: 0.0,
                zwl0: 0.0,
                theta0: 0.0,
            },
        )?;
        let rel = (eq.gz - gz_exact).abs() / gz_exact;
        max_gz_rel = max_or_nan(max_gz_rel, rel);
        gz_rows.push(json!({
            "heel_deg": heel_deg,
            "gz_pred": eq.gz,
            "gz_scribanti": gz_exact,
            "rel_err": rel,
        }));
    }
    let h2b_ok = max_gz_rel.is_finite() && max_gz_rel < scribanti_tol;
    let h2b_msg = format!(
        "H2b Scribanti wall-sided GZ (5-25 deg): max_rel_err={max_gz_rel:.2e} (<{scribanti_tol:.1e})"
    );
    checks.push(if h2b_ok { CheckLine::pass(h2b_msg) } else { CheckLine::fail(h2b_msg) });

    let json_result = json!({
        "wigley_m1": {
            "volume": res_w.volume,
            "volume_poly_exact": v_poly_exact,
            "z_cb": res_w.cb[2],
            "bm_l": res_w.bm_l,
            "awp_grad": awp_w,
            "max_poly_rel_err": max_or_nan(max_or_nan(ev_w, ez_w), max_or_nan(eb_w, eawp_w)),
        },
        "scribanti_box_barge": {
            "m1_max_rel_err": h2a_err,
            "gz_max_rel_err": max_gz_rel,
            "gz_points": gz_rows,
        }
    });

    Ok((backend_name, checks, json_result))
}
