//! Pure-Rust port of `scripts/check_validation_targets.py`.
//!
//! Scores recorded GPU benchmark results against `validation/baselines.json` `future_phase_gates`.

use std::fs;
use std::path::Path;

use serde_json::Value;

use crate::fmt_py::fmt_g;

#[derive(Clone, Debug)]
pub struct TargetRow {
    pub label: String,
    pub got: f64,
    pub op: &'static str,
    pub target: f64,
}

fn load_json(root: &Path, rel: &str) -> Result<Value, String> {
    let p = root.join(rel);
    let txt = fs::read_to_string(&p).map_err(|e| format!("read {}: {e}", p.display()))?;
    serde_json::from_str(&txt).map_err(|e| format!("parse {}: {e}", p.display()))
}

fn f64_at(v: &Value, key: &str) -> Result<f64, String> {
    v.get(key)
        .and_then(|x| x.as_f64())
        .ok_or_else(|| format!("missing numeric key `{key}`"))
}

fn rel_err(got: f64, ref_v: f64) -> f64 {
    (got - ref_v).abs() / ref_v.abs()
}

pub fn vof(root: &Path, gates: &Value) -> Result<Vec<TargetRow>, String> {
    let g = &gates["A1_vof_advection"];
    let d = load_json(root, "lam_vof/convergence_results.json")?;
    let r128 = &d["runs"]["128"];
    let scheme = if r128.get("plic_myc_wy").is_some() {
        "plic_myc_wy"
    } else {
        "cicsam_3d_sub3"
    };
    let r = &r128[scheme];
    Ok(vec![
        TargetRow {
            label: format!("swirl ({scheme}): shape error"),
            got: f64_at(r, "rel_l1_pct")? / 100.0,
            op: "<=",
            target: f64_at(g, "swirl_shape_error_rel")?,
        },
        TargetRow {
            label: format!("swirl ({scheme}): interface thickness (cells)"),
            got: f64_at(r, "end_thickness_cells")?,
            op: "<=",
            target: f64_at(g, "swirl_interface_thickness_cells")?,
        },
        TargetRow {
            label: format!("swirl ({scheme}): volume drift"),
            got: f64_at(r, "rel_vol_drift")?.abs(),
            op: "<=",
            target: f64_at(g, "volume_drift_rel")?,
        },
        TargetRow {
            label: format!("swirl ({scheme}): convergence order"),
            got: f64_at(&d["convergence"][scheme], "order_fit")?,
            op: ">=",
            target: f64_at(g, "swirl_convergence_order_min")?,
        },
    ])
}

pub fn les(root: &Path, repo: &Path, gates: &Value) -> Result<Vec<TargetRow>, String> {
    let g = &gates["L1_les_tgv"];
    let d = load_json(root, "lam_les/tgv_validation_results.json")?;
    let runs = &d["runs"];
    let dns_doc = load_json(repo, "lam_les/tgv_dns_re1600_ref.json")?;
    let dns = dns_doc["series"]
        .as_array()
        .ok_or("missing tgv_dns_re1600_ref series")?
        .iter()
        .filter_map(|p| p["eps_dns"].as_f64())
        .filter(|x| x.is_finite())
        .reduce(f64::max)
        .ok_or("empty or missing eps_dns in tgv_dns_re1600_ref series")?;
    let none = f64_at(&runs["128_hrr_nosgs"], "rmse_ek_vs_dns")?;
    let mut rows = Vec::new();
    for name in ["vreman_les", "wale_les"] {
        let r = &runs[format!("128_{name}")];
        let e0 = r["series"]
            .as_array()
            .and_then(|a| a.first())
            .and_then(|p| p["ek"].as_f64())
            .ok_or_else(|| format!("missing series[0].ek for 128_{name}"))?;
        let rmse = f64_at(r, "rmse_ek_vs_dns")?;
        rows.push(TargetRow {
            label: format!("{name}: energy RMSE / E0"),
            got: rmse / e0,
            op: "<=",
            target: f64_at(g, "ek_rmse_over_e0")?,
        });
        rows.push(TargetRow {
            label: format!("{name}: peak dissipation error"),
            got: rel_err(f64_at(r, "peak_dissipation_rate")?, dns),
            op: "<=",
            target: f64_at(g, "peak_dissipation_rel")?,
        });
        rows.push(TargetRow {
            label: format!("{name}: energy RMSE / no-model RMSE"),
            got: rmse / none,
            op: "<=",
            target: f64_at(g, "sgs_over_no_model_ek_rmse_max")?,
        });
    }
    Ok(rows)
}

pub fn interfoam(root: &Path, repo: &Path, gates: &Value) -> Result<Vec<TargetRow>, String> {
    let g = &gates["V1_vof_stage3"];
    let d = load_json(root, "lam_interfoam/les_validation_results.json")?;
    let p1_ref = f64_at(
        &load_json(repo, "lam_interfoam/marin_spheric_test2_exp.json")?,
        "P1_25ms_avg_peak_kPa",
    )?;
    let stokes_models = &d["stokes_wave_31k"]["models"];
    let marin_models = &d["marin_573k"];
    let mut pairs = vec![
        ("SA", "sa_upwind", "baseline_sa_upwind"),
        ("LES", "vreman_les", "vreman_les"),
    ];
    if stokes_models.get("vreman_les_plic").is_some()
        && marin_models.get("vreman_les_plic").is_some()
    {
        pairs.push(("LES (PLIC)", "vreman_les_plic", "vreman_les_plic"));
    }
    let mut rows = Vec::new();
    for (name, stokes, marin) in pairs {
        let w = &stokes_models[stokes];
        let m = &marin_models[marin];
        rows.push(TargetRow {
            label: format!("{name}: Stokes amplitude loss"),
            got: 1.0 - f64_at(w, "amplitude_retention")?,
            op: "<=",
            target: f64_at(g, "stokes_3period_amplitude_loss_rel")?,
        });
        rows.push(TargetRow {
            label: format!("{name}: MARIN P1 peak error (25 ms average)"),
            got: rel_err(f64_at(m, "P1_25ms_avg_peak_kPa")?, p1_ref),
            op: "<=",
            target: f64_at(g, "marin_p1_peak_rel")?,
        });
        rows.push(TargetRow {
            label: format!("{name}: MARIN H4 RMSE (mm)"),
            got: 1e3 * f64_at(m, "H4_rmse_m")?,
            op: "<=",
            target: f64_at(g, "marin_h4_rmse_mm")?,
        });
        rows.push(TargetRow {
            label: format!("{name}: MARIN H2 RMSE (mm)"),
            got: 1e3 * f64_at(m, "H2_rmse_m")?,
            op: "<=",
            target: f64_at(g, "marin_h2_rmse_mm")?,
        });
    }
    Ok(rows)
}

pub fn run_cli(root: &Path, repo: &Path) -> i32 {
    let baselines = match load_json(repo, "validation/baselines.json") {
        Ok(v) => v,
        Err(e) => {
            eprintln!("ERROR: {e}");
            return 2;
        }
    };
    let gates = &baselines["future_phase_gates"];
    let groups: [(&str, Result<Vec<TargetRow>, String>); 3] = [
        ("vof", vof(root, gates)),
        ("les", les(root, repo, gates)),
        ("interfoam", interfoam(root, repo, gates)),
    ];
    let mut met = 0usize;
    let mut total = 0usize;
    let mut broken = 0usize;
    for (gname, res) in groups {
        println!("\n{gname}");
        let rows = match res {
            Ok(r) => r,
            Err(e) => {
                println!("  [ERROR] {e}");
                broken += 1;
                continue;
            }
        };
        for row in rows {
            let tie = (row.got - row.target).abs() <= 1e-9 * row.got.abs().max(row.target.abs());
            let ok = row.got.is_finite()
                && (tie || if row.op == "<=" { row.got <= row.target } else { row.got >= row.target });
            if ok {
                met += 1;
            }
            total += 1;
            println!(
                "  [{}] {}: {} (target {} {})",
                if ok { "MET " } else { "MISS" },
                row.label,
                fmt_g(row.got, 4),
                row.op,
                fmt_g(row.target, 6)
            );
        }
    }
    if broken > 0 {
        println!("\n{met}/{total} targets met; {broken} group(s) could not be read");
        2
    } else {
        println!("\n{met}/{total} targets met");
        if met < total { 1 } else { 0 }
    }
}
