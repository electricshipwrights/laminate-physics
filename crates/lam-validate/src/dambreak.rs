//! Native Rust 3D two-phase MYC-PLIC dam-break & free-fall gravity momentum validation runner
//! (`lam_interfoam/interfoam.lay`, `dambreak` suite).

use lam_cfd::{DambreakConfig, DambreakPreset, InterfoamSolver};
use lam_rt::{Backend, Runtime};
use serde_json::{Value, json};

use crate::{CheckLine, ValidateOptions};

pub fn run(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    let rt = Runtime::new(opts.backend).map_err(|e| format!("init runtime: {e}"))?;
    let solver = InterfoamSolver::new(&rt)?;

    // 1. Free-falling water block gravity impulse conservation (`p_z = -rho * V * g * t`)
    let fb_cfg = DambreakConfig {
        preset: DambreakPreset::FallingBlock,
        dx: 0.05,
        dt: Some(0.002),
        steps: 2,
        diag_every: 1,
    };
    let (fb_summary, _) = solver.run_dambreak(&fb_cfg)?;
    let fb_pz_err = (fb_summary.final_pz_kg_mps - (-0.0196)).abs();
    let fb_ok = fb_summary.final_pz_kg_mps.is_finite() && fb_pz_err < 1.0e-3;

    // 2. MARIN SPHERIC Test 2 3D dam-break bore collapse, VOF mass conservation & CFL stability
    let marin_cfg = DambreakConfig {
        preset: DambreakPreset::Marin,
        dx: 0.055,
        dt: None,
        steps: 30,
        diag_every: 10,
    };
    let (summary, _table) = solver.run_dambreak(&marin_cfg)?;

    let n_cells = summary.dims[0] * summary.dims[1] * summary.dims[2];
    let vol_drift_pct = summary.vol_drift_pct.abs();
    let finite_cfl_ok = summary.final_water_vol_m3.is_finite()
        && summary.final_ke_j.is_finite()
        && summary.max_courant.is_finite()
        && summary.max_courant < 2.5
        && summary.final_fx_n.is_finite()
        && vol_drift_pct.is_finite();
    let mass_ok = vol_drift_pct <= 2.0 && summary.final_water_vol_m3 > 0.0;
    let flow_ok = summary.final_ke_j > 0.01 && summary.final_px_kg_mps > 0.0;

    let mut checks = vec![
        CheckLine {
            status: if fb_ok { "pass" } else { "fail" }.to_string(),
            text: format!(
                "Falling-block gravity impulse pz={:.5} kg*m/s vs -0.01960 (|err|={fb_pz_err:.2e} < 1e-3)",
                fb_summary.final_pz_kg_mps
            ),
        },
        CheckLine {
            status: if finite_cfl_ok { "pass" } else { "fail" }.to_string(),
            text: format!(
                "MARIN 3D dam break finite & stable ({}, {} cells, {} steps, max_Co={:.3} < 2.5)",
                summary.backend, n_cells, summary.steps, summary.max_courant
            ),
        },
        CheckLine {
            status: if mass_ok { "pass" } else { "fail" }.to_string(),
            text: format!(
                "MARIN 3D dam break VOF mass conservation |dVol/Vol|={vol_drift_pct:.3}% <= 2.0%"
            ),
        },
        CheckLine {
            status: if flow_ok { "pass" } else { "fail" }.to_string(),
            text: format!(
                "MARIN 3D dam break bore collapse developed (KE={:.3} J, px={:.3} kg*m/s)",
                summary.final_ke_j, summary.final_px_kg_mps
            ),
        },
    ];

    let mut metal_payload = Value::Null;
    if opts.bench_gpu && rt.backend() != lam_rt::ActiveBackend::Metal {
        if let Ok(gpu_rt) = Runtime::new(Backend::Metal) {
            let gpu_solver = InterfoamSolver::new(&gpu_rt)?;
            let (gpu_sum, _) = gpu_solver.run_dambreak(&marin_cfg)?;
            let vol_rel = (gpu_sum.final_water_vol_m3 - summary.final_water_vol_m3).abs()
                / summary.final_water_vol_m3.abs().max(1.0e-12);
            let ke_rel = (gpu_sum.final_ke_j - summary.final_ke_j).abs()
                / summary.final_ke_j.abs().max(1.0e-12);
            let parity_ok = vol_rel < 1.0e-3 && ke_rel < 1.0e-2;
            checks.push(CheckLine {
                status: if parity_ok { "pass" } else { "fail" }.to_string(),
                text: format!(
                    "MARIN 3D dam break Metal vs CPU parity (vol_rel={vol_rel:.2e}, ke_rel={ke_rel:.2e})"
                ),
            });
            metal_payload = json!(gpu_sum);
        }
    }

    let payload = json!({
        "suite": "dambreak",
        "backend": summary.backend,
        "falling_block": fb_summary,
        "summary": summary,
        "metal_summary": metal_payload,
    });
    Ok((rt.backend().to_string(), checks, payload))
}
