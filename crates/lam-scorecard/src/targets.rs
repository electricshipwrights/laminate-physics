//! Pure-Rust port of `scripts/check_validation_targets.py`.
//!
//! Scores recorded GPU benchmark results against `validation/baselines.json` `future_phase_gates`.

use std::collections::BTreeMap;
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

pub fn seakeeping(root: &Path, gates: &Value) -> Result<Vec<TargetRow>, String> {
    let g = &gates["S1_seakeeping"];
    let d = load_json(root, "lam_seakeeping/seakeeping_results.json")?;
    let b = &d["cutcell_vs_voxel_benchmark"];
    let c = &b["sdf_cutcell"];
    let decay = &d["roll_decay_6dof"]["wigley"]["decay"];
    let mut rows = vec![
        TargetRow {
            label: "buoyancy".to_string(),
            got: rel_err(f64_at(c, "calm_buoyancy_N")?, f64_at(b, "exact_buoyancy_N")?),
            op: "<=",
            target: f64_at(g, "buoyancy_rel")?,
        },
        TargetRow {
            label: "roll stiffness C44".to_string(),
            got: rel_err(
                f64_at(c, "roll_restoring_C44_Nm_per_rad")?,
                f64_at(b, "exact_C44_Nm_per_rad")?,
            ),
            op: "<=",
            target: f64_at(g, "restoring_stiffness_rel")?,
        },
        TargetRow {
            label: "pitch stiffness C55".to_string(),
            got: rel_err(
                f64_at(c, "pitch_restoring_C55_Nm_per_rad")?,
                f64_at(b, "exact_C55_Nm_per_rad")?,
            ),
            op: "<=",
            target: f64_at(g, "restoring_stiffness_rel")?,
        },
        TargetRow {
            label: "roll period".to_string(),
            got: rel_err(
                f64_at(decay, "natural_period_Tn_s")?,
                f64_at(decay, "analytical_Tn_est_s")?,
            ),
            op: "<=",
            target: f64_at(g, "roll_period_rel")?,
        },
    ];
    let min_lam = f64_at(g, "strip_theory_min_lambda_over_L")?;
    let rao_tol = f64_at(g, "strip_theory_rao_rel")?;
    for r in d["wigley_head_wave_sweep"]
        .as_array()
        .ok_or("missing wigley_head_wave_sweep")?
    {
        let lam = f64_at(r, "lambda_over_L")?;
        if lam < min_lam {
            continue;
        }
        for dof in ["heave", "pitch"] {
            let err = rel_err(
                f64_at(&r["vof_cfd"], &format!("{dof}_rao_probe"))?,
                f64_at(&r["strip_theory_ref"], &format!("{dof}_rao"))?,
            );
            rows.push(TargetRow {
                label: format!("{dof} RAO vs strip theory, lambda/L={lam:.2}"),
                got: err,
                op: "<=",
                target: rao_tol,
            });
        }
    }
    Ok(rows)
}

pub fn journee_efd(root: &Path, repo: &Path, gates: &Value, quiet: bool) -> Result<Vec<TargetRow>, String> {
    let g = &gates["S1_seakeeping"];
    let deep_rel = "lam_seakeeping/journee_efd_results.json";
    let rel_path = if root.join(deep_rel).is_file() {
        deep_rel
    } else {
        "lam_seakeeping/seakeeping_results.json"
    };
    let d = load_json(root, rel_path)?;
    let j_doc = load_json(repo, "validation/literature/journee_1992_wigley.json")?;
    let j = &j_doc["models"]["IV"];
    let mut efd_by_lam: BTreeMap<i64, &Value> = BTreeMap::new();
    for row in j["table8_motions_added_resistance"]["Fn_0.20"]
        .as_array()
        .ok_or("missing journee Fn_0.20 table")?
    {
        if row["amplitude_group"].as_i64() == Some(2) {
            let lam = f64_at(row, "lambda_over_L")?;
            efd_by_lam.insert((lam * 1000.0).round() as i64, row);
        }
    }
    let depth = d["grid"]["water_depth_m"].as_f64().unwrap_or(0.0);
    let vol = d["vessel"]["hydrostatics"]["volume_m3"].as_f64().unwrap_or(0.0);
    let j_vol = f64_at(j, "vol_m3")?;
    if !quiet && (depth < 1.5 || (vol - j_vol).abs() > 0.002) {
        println!(
            "  [NOTE] Run conditions in {rel_path} differ from Delft tank (depth={depth:.2}m vs deep, vol={vol:.4}m^3 vs {j_vol:.4}m^3 [a2=0.2])."
        );
    }
    let min_lam = f64_at(g, "strip_theory_min_lambda_over_L")?;
    let rao_tol = f64_at(g, "wigley_journee_rao_rel")?;
    let ar_tol = f64_at(g, "wigley_journee_added_res_rel")?;
    let mut rows = Vec::new();
    for r in d["wigley_head_wave_sweep"]
        .as_array()
        .ok_or("missing wigley_head_wave_sweep")?
    {
        let lam_raw = f64_at(r, "lambda_over_L")?;
        let lam_key = (lam_raw * 1000.0).round() as i64;
        let lam = (lam_key as f64) / 1000.0;
        let Some(&ref_row) = efd_by_lam.get(&lam_key) else {
            continue;
        };
        if lam < min_lam {
            continue;
        }
        let vof = &r["vof_cfd"];
        rows.push(TargetRow {
            label: format!("heave RAO vs Journée IV EFD, lambda/L={lam:.2}"),
            got: rel_err(f64_at(vof, "heave_rao_probe")?, f64_at(ref_row, "heave_rao")?),
            op: "<=",
            target: rao_tol,
        });
        rows.push(TargetRow {
            label: format!("pitch RAO vs Journée IV EFD, lambda/L={lam:.2}"),
            got: rel_err(
                f64_at(vof, "pitch_rao_probe")?,
                f64_at(ref_row, "pitch_rao_slope")?,
            ),
            op: "<=",
            target: rao_tol,
        });
        let ar_ref = f64_at(ref_row, "added_res_sigma_aw")?;
        if ar_ref >= 1.0 {
            rows.push(TargetRow {
                label: format!("added res sigma_aw vs Journée IV EFD, lambda/L={lam:.2}"),
                got: rel_err(f64_at(vof, "sigma_aw")?, ar_ref),
                op: "<=",
                target: ar_tol,
            });
        }
    }
    Ok(rows)
}

pub fn irregular(root: &Path, gates: &Value) -> Result<Vec<TargetRow>, String> {
    let g = f64_at(&gates["S1_seakeeping"], "irregular_hs_rel")?;
    let tank = load_json(root, "lam_seakeeping/irregular_results.json")?;
    let basin_path = root.join("lam_seakeeping/irregular_basin_results.json");
    let basin_txt = fs::read_to_string(&basin_path)
        .map_err(|e| format!("read {}: {e}", basin_path.display()))?;
    let basin = crate::jval::JVal::parse(&basin_txt)
        .map_err(|e| format!("parse {}: {e}", basin_path.display()))?;
    let mut rows = vec![TargetRow {
        label: "head-sea tank: midship Hs error".to_string(),
        got: (f64_at(&tank["wave_only"]["probes"]["mid"], "hs_ratio")? - 1.0).abs(),
        op: "<=",
        target: g,
    }];
    if let Some(obj) = basin.get("wave_only").and_then(|v| v.as_object()) {
        for (name, sea) in obj {
            let hs_ratio = sea.req("probes")?.req("mid")?.req_f64("hs_ratio")?;
            rows.push(TargetRow {
                label: format!("{name}: midship Hs error"),
                got: (hs_ratio - 1.0).abs(),
                op: "<=",
                target: g,
            });
        }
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
    let groups: [(&str, Result<Vec<TargetRow>, String>); 6] = [
        ("vof", vof(root, gates)),
        ("les", les(root, repo, gates)),
        ("interfoam", interfoam(root, repo, gates)),
        ("seakeeping", seakeeping(root, gates)),
        ("journee_efd", journee_efd(root, repo, gates, false)),
        ("irregular", irregular(root, gates)),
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
