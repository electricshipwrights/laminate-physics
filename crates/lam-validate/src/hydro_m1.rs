//! Fast analytical M1 mesh hydrostatics & Scribanti (1904) box-barge GZ validation (`hydro_m1` suite)
//! verified against `validation/baselines.json` (`m1_baselines.{wigley_hydrostatics, scribanti_box_barge}`).

use lam_artifacts::MeshArtifact;
use lam_hydro::{EquilibriumConfig, HydrostaticsSolver, RigidPose};
use lam_rt::{Backend, Runtime};
use serde_json::{Value, json};

use crate::{CheckLine, ValidateOptions, load_json, max_or_nan};

pub fn run(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    let rt = Runtime::new(opts.backend).map_err(|e| e.to_string())?;
    let solver = HydrostaticsSolver::new(&rt)?;
    let gpu_solver = if opts.bench_gpu {
        let g_rt = Runtime::new(Backend::Metal).map_err(|e| e.to_string())?;
        let gs = HydrostaticsSolver::new(&g_rt)?;
        Some((g_rt, gs))
    } else {
        None
    };
    let backend_name = rt.backend().to_string();
    let baselines = load_json(&opts.repo_root, "validation/baselines.json")?;
    let b_w = &baselines["m1_baselines"]["wigley_hydrostatics"];
    let b_sc = &baselines["m1_baselines"]["scribanti_box_barge"];
    let scribanti_tol = baselines["gates"]["M1_hydro_scribanti_rel"]
        .as_f64()
        .unwrap_or(1.0e-4);

    let mut checks = Vec::new();

    // --- H1: Smooth Parabolic Wigley Mesh M1 Hydrostatics (L=10m, B=1m, T=0.625m) ---
    let (l, b, t) = (10.0_f64, 1.0_f64, 0.625_f64);
    let wigley_tris = MeshArtifact::wigley_tris_f64(l, b, t, 0.25, 81, 24);
    let v_exact = b_w["V_exact_m3"].as_f64().unwrap();
    let zcb_exact = b_w["zCB_exact_m"].as_f64().unwrap();
    let bml_exact = b_w["BML_exact_m"].as_f64().unwrap();
    let awp_exact = b_w["Awp_exact_m2"].as_f64().unwrap();

    let res_w = solver.eval_tris_f64(&wigley_tris, &RigidPose::identity(), true)?;
    let ev_w = (res_w.volume - v_exact).abs() / v_exact;
    let ez_w = (res_w.cb[2] - zcb_exact).abs() / zcb_exact.abs();
    let eb_w = (res_w.bm_l - bml_exact).abs() / bml_exact;
    let awp_grad = res_w.waterplane_area_grad_z.unwrap_or(0.0);
    let eawp_w = (res_w.waterplane_area - awp_exact).abs() / awp_exact;
    let eawp_g = (awp_grad - res_w.waterplane_area).abs() / res_w.waterplane_area;
    let mut h1_gpu_par = 0.0_f64;
    if let Some((_, ref gs)) = gpu_solver {
        let rg = gs.eval_tris_f64(&wigley_tris, &RigidPose::identity(), true)?;
        let g_awp = rg.waterplane_area_grad_z.unwrap_or(f64::NAN);
        h1_gpu_par = max_or_nan(
            max_or_nan(
                (rg.volume - res_w.volume).abs() / v_exact,
                (rg.cb[2] - res_w.cb[2]).abs() / zcb_exact.abs(),
            ),
            max_or_nan(
                (rg.bm_l - res_w.bm_l).abs() / bml_exact,
                (g_awp - awp_grad).abs() / awp_exact,
            ),
        );
    }
    let h1_ok = ev_w < 1.0e-3
        && ez_w < 1.0e-3
        && eb_w < 1.0e-3
        && eawp_w < 1.0e-3
        && eawp_g < 1.0e-8
        && res_w.cb[0].abs() < 1.0e-12
        && res_w.cb[1].abs() < 1.0e-12
        && (!opts.bench_gpu || (h1_gpu_par.is_finite() && h1_gpu_par < 1.0e-5));
    let h1_msg = format!(
        "H1 Wigley smooth mesh hydrostatics + @grad Awp (81x24): V_err={ev_w:.2e}, zCB_err={ez_w:.2e}, BML_err={eb_w:.2e}, Awp_err={eawp_w:.2e}, grad_err={eawp_g:.2e}{}",
        if opts.bench_gpu {
            format!(", metal_parity={h1_gpu_par:.2e}")
        } else {
            String::new()
        }
    );
    checks.push(CheckLine::check(h1_ok, h1_msg));

    // --- H2: Scribanti (1904) Exact Wall-Sided Box Barge (L=6m, B=2m, T=0.5m, F=0.5m, zCG=0) ---
    let box_tris = MeshArtifact::box_tris_f64(-3.0, 3.0, -1.0, 1.0, -0.5, 0.5);
    let res_b = solver.eval_tris_f64(&box_tris, &RigidPose::identity(), true)?;
    let v_sc = b_sc["V_exact_m3"].as_f64().unwrap();
    let zcb_sc = b_sc["zCB_exact_m"].as_f64().unwrap();
    let bmt_sc = b_sc["BMT_exact_m"].as_f64().unwrap();
    let bml_sc = b_sc["BML_exact_m"].as_f64().unwrap();
    let h2a_err = max_or_nan(
        max_or_nan(
            (res_b.volume - v_sc).abs() / v_sc,
            (res_b.cb[2] - zcb_sc).abs() / zcb_sc.abs(),
        ),
        max_or_nan(
            (res_b.bm_t - bmt_sc).abs() / bmt_sc,
            (res_b.bm_l - bml_sc).abs() / bml_sc,
        ),
    );
    let mut h2a_gpu_par = 0.0_f64;
    if let Some((_, ref gs)) = gpu_solver {
        let rg = gs.eval_tris_f64(&box_tris, &RigidPose::identity(), true)?;
        h2a_gpu_par = max_or_nan(
            max_or_nan(
                (rg.volume - res_b.volume).abs() / v_sc,
                (rg.cb[2] - res_b.cb[2]).abs() / zcb_sc.abs(),
            ),
            max_or_nan(
                (rg.bm_t - res_b.bm_t).abs() / bmt_sc,
                (rg.bm_l - res_b.bm_l).abs() / bml_sc,
            ),
        );
    }
    let h2a_ok = h2a_err.is_finite()
        && h2a_err < 1.0e-12
        && (!opts.bench_gpu || (h2a_gpu_par.is_finite() && h2a_gpu_par < 1.0e-5));
    let h2a_msg = format!(
        "H2a Scribanti Box Barge M1 mesh hydrostatics (V, CB, BM_T, BM_L): max_rel_err={h2a_err:.2e} (<1e-12){}",
        if opts.bench_gpu {
            format!(", metal_parity={h2a_gpu_par:.2e}")
        } else {
            String::new()
        }
    );
    checks.push(CheckLine::check(h2a_ok, h2a_msg));

    let gm0_sc = b_sc["GM0_exact_m"].as_f64().unwrap();
    let heels_deg = [5.0_f64, 10.0, 15.0, 20.0, 25.0];
    let gz_curve = solver.eval_gz_curve_tris_f64(&box_tris, 0.0, 0.0, 0.0, v_sc, &heels_deg)?;
    let gz_curve_gpu = if let Some((_, ref gs)) = gpu_solver {
        Some(gs.eval_gz_curve_tris_f64(&box_tris, 0.0, 0.0, 0.0, v_sc, &heels_deg)?)
    } else {
        None
    };
    let mut max_gz_rel = 0.0_f64;
    let mut max_eq_vs_curve = 0.0_f64;
    let mut h2b_gpu_par = 0.0_f64;
    let mut gz_rows = Vec::new();
    for (idx, &heel_deg) in heels_deg.iter().enumerate() {
        let phi = heel_deg.to_radians();
        let gz_exact = phi.sin() * (gm0_sc + 0.5 * bmt_sc * phi.tan().powi(2));
        let gz_c = gz_curve[idx].gz;
        let eq_cfg = EquilibriumConfig {
            heel_deg,
            lcg: 0.0,
            tcg: 0.0,
            kg: 0.0,
            target_vol: v_sc,
            ext_pitch_moment_vol: 0.0,
            cg_z0: None,
            pitch_deg0: 0.0,
        };
        let eq = solver.solve_equilibrium_2dof_tris_f64(&box_tris, &eq_cfg)?;
        max_eq_vs_curve = max_or_nan(max_eq_vs_curve, (eq.gz - gz_c).abs() / gz_exact);
        if let Some((_, ref gs)) = gpu_solver {
            let eq_g = gs.solve_equilibrium_2dof_tris_f64(&box_tris, &eq_cfg)?;
            let gz_g = gz_curve_gpu.as_ref().unwrap()[idx].gz;
            h2b_gpu_par = max_or_nan(
                h2b_gpu_par,
                max_or_nan(
                    (eq_g.gz - eq.gz).abs() / gz_exact,
                    (gz_g - gz_c).abs() / gz_exact,
                ),
            );
        }
        let rel = max_or_nan((gz_c - gz_exact).abs() / gz_exact, (eq.gz - gz_exact).abs() / gz_exact);
        max_gz_rel = max_or_nan(max_gz_rel, rel);
        gz_rows.push(json!({
            "heel_deg": heel_deg,
            "gz_curve": gz_c,
            "gz_eq_2dof": eq.gz,
            "gz_scribanti": gz_exact,
            "rel_err": rel,
        }));
    }
    let h2b_ok = max_gz_rel.is_finite()
        && max_gz_rel < scribanti_tol
        && max_eq_vs_curve.is_finite()
        && max_eq_vs_curve < 1.0e-12
        && (!opts.bench_gpu || (h2b_gpu_par.is_finite() && h2b_gpu_par < 1.0e-5));
    let h2b_msg = format!(
        "H2b Scribanti wall-sided GZ (5-25 deg, gz_curve & eq_2dof): max_rel_err={max_gz_rel:.2e} (<{scribanti_tol:.1e}), eq_vs_curve={max_eq_vs_curve:.2e}{}",
        if opts.bench_gpu {
            format!(", metal_parity={h2b_gpu_par:.2e}")
        } else {
            String::new()
        }
    );
    checks.push(CheckLine::check(h2b_ok, h2b_msg));

    let json_result = json!({
        "wigley_m1": {
            "volume": res_w.volume,
            "volume_exact": v_exact,
            "z_cb": res_w.cb[2],
            "bm_t": res_w.bm_t,
            "bm_l": res_w.bm_l,
            "awp": res_w.waterplane_area,
            "awp_grad": awp_grad,
            "max_rel_err": max_or_nan(max_or_nan(ev_w, ez_w), max_or_nan(eb_w, eawp_w)),
        },
        "scribanti_box_barge": {
            "m1_max_rel_err": h2a_err,
            "gz_max_rel_err": max_gz_rel,
            "gz_points": gz_rows,
        }
    });

    Ok((backend_name, checks, json_result))
}
