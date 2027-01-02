//! Native Rust MARIN SPHERIC Test 2 3D Dam Break validation runner (`lam_interfoam/interfoam.lay`,
//! `dambreak` suite).

use lam_cfd::{DambreakConfig, DambreakPreset, InterfoamSolver};
use lam_rt::{Backend, Runtime};
use serde_json::{Value, json};

use crate::{CheckLine, ValidateOptions};

pub fn run(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    let backend = if opts.bench_gpu && Runtime::new(Backend::Metal).is_ok() {
        Backend::Metal
    } else {
        opts.backend
    };
    let rt = Runtime::new(backend).map_err(|e| format!("init runtime: {e}"))?;
    let solver = InterfoamSolver::new(&rt)?;

    let cfg = DambreakConfig {
        preset: DambreakPreset::Marin,
        dx: 0.055,
        dt: None,
        steps: 30,
        diag_every: 10,
    };
    let (summary, _table) = solver.run_dambreak(&cfg)?;

    let n_cells = summary.dims[0] * summary.dims[1] * summary.dims[2];
    let vol_drift_pct = summary.vol_drift_pct.abs();
    let finite_ok = summary.final_water_vol_m3.is_finite()
        && summary.final_ke_j.is_finite()
        && summary.max_courant.is_finite()
        && summary.final_fx_n.is_finite()
        && vol_drift_pct.is_finite();
    let mass_ok = vol_drift_pct <= 2.0 && summary.final_water_vol_m3 > 0.0;
    let flow_ok = summary.final_ke_j > 0.01 && summary.final_px_kg_mps > 0.0;

    let checks = vec![
        CheckLine {
            status: if finite_ok { "pass" } else { "fail" }.to_string(),
            text: format!(
                "MARIN 3D dam break finite state ({}, {} cells, {} steps, max_Co={:.3})",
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

    let payload = json!({
        "suite": "dambreak",
        "backend": summary.backend,
        "summary": summary,
    });
    Ok((rt.backend().to_string(), checks, payload))
}
