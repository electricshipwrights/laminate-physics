//! V&V [A4] (Issue #237): Automated Code-Verification SQE Coverage Matrix & Spec Auditor.
//!
//! Native Rust replacement for `bazel/check_verification_coverage.py`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{Value, json};

use crate::parse::{
    extract_grad_kernel_defs, extract_kernel_defs, parse_calls, strip_lam_comments,
};

pub const SUPERSEDED_KERNELS: &[(&str, &str)] = &[
    (
        "if4_sdf_prgh_poisson",
        "Heavy-Ball Jacobi Poisson parity oracle (superseded by if4_sdf_prgh_mg / if4_sdf_prgh_poisson_pcg)",
    ),
    (
        "sk4_prgh_poisson",
        "Heavy-Ball Jacobi Poisson parity oracle (superseded by sk4_prgh_mg / sk4_prgh_poisson_pcg)",
    ),
];

pub const KNOWN_COVERAGE_GAPS: &[(&str, &str)] = &[];

pub const KNOWN_GRAD_CI_GAPS: &[(&str, &str)] = &[
    (
        "hw_grad_td_evolve_f64",
        "hullwave_grad_td_grad_test is local_only in Bazel; exercised via crates/lam-hullwave lam_hullwave_test and scripts/validate_hullwave_grad_td.py",
    ),
    (
        "hw_grad_td_evolve_f32",
        "hullwave_grad_td_grad_test is local_only in Bazel; native F32 primal/c-emu checked in CI, F32 VJP checked locally",
    ),
];

#[derive(Clone, Copy, Debug)]
pub struct PipelineCombo {
    pub id: &'static str,
    pub solver: &'static str,
    pub description: &'static str,
    pub required_kernels: &'static [&'static str],
    pub verification_scripts: &'static [&'static str],
    pub regression_tests: &'static [&'static str],
}

pub const ACTIVE_PIPELINES: &[PipelineCombo] = &[
    PipelineCombo {
        id: "interfoam_uniform_sst_plic_mg",
        solver: "lam_interfoam",
        description: "Uniform SDF cut-cell + k-omega SST + MYC-PLIC + Exact-Galerkin MG / MG-PCG",
        required_kernels: &[
            "if0_sdf_two_level_geom",
            "if2_sdf_mom_sst_predict",
            "if3_sdf_prgh_rhs_init",
            "if4_sdf_prgh_mg",
            "if4_sdf_prgh_poisson_pcg",
            "if5_sdf_plic_vof_vel_step",
            "if6_sdf_two_phase_forces",
        ],
        verification_scripts: &[
            "scripts/validate_kw_sst.py",
            "crates/lam-validate/src/mms_consistency.rs",
            "crates/lam-validate/src/solution_verification.rs",
        ],
        regression_tests: &["lam_interfoam/problems.json"],
    },
    PipelineCombo {
        id: "interfoam_stretched_sst_plic_mg",
        solver: "lam_interfoam",
        description: "Rectilinear stretched SDF + k-omega SST + MYC-PLIC + MG / MG-PCG",
        required_kernels: &[
            "if0_sdf_stretched_two_level_geom",
            "if2_sdf_stretched_mom_sst_predict",
            "if3_sdf_stretched_prgh_rhs_init",
            "if4_sdf_stretched_prgh_mg",
            "if4_sdf_stretched_prgh_poisson_pcg",
            "if5_sdf_stretched_plic_vof_vel_step",
            "if6_sdf_stretched_two_phase_forces",
        ],
        verification_scripts: &[
            "scripts/validate_stretched_grid.py",
            "crates/lam-validate/src/mms_consistency.rs",
        ],
        regression_tests: &["lam_interfoam/problems.json"],
    },
    PipelineCombo {
        id: "interfoam_cavitation_sst_mg",
        solver: "lam_interfoam",
        description: "Two-phase Schnerr-Sauer cavitation with k-omega SST / LES and MG / MG-PCG",
        required_kernels: &[
            "if2_sdf_mom_sst_cav_predict",
            "if2_sdf_mom_les_cav_predict",
            "if4_sdf_prgh_mg_cav",
            "if4_sdf_prgh_poisson_pcg_cav",
            "if5_sdf_cav_vof_vel_step",
        ],
        verification_scripts: &["scripts/validate_cavitation.py"],
        regression_tests: &["lam_interfoam/problems.json"],
    },
    PipelineCombo {
        id: "interfoam_adaptive_cfl",
        solver: "lam_interfoam",
        description: "High-speed adaptive-CFL stepping diagnostics (SDF)",
        required_kernels: &["if6_sdf_cfl_diag"],
        verification_scripts: &["scripts/validate_high_speed_cfl.py"],
        regression_tests: &["lam_interfoam/problems.json"],
    },
    PipelineCombo {
        id: "seakeeping_uniform_sst_plic_6dof",
        solver: "lam_seakeeping",
        description: "Uniform two-phase 6-DOF seakeeping with k-omega SST + MYC-PLIC + MG / MG-PCG",
        required_kernels: &[
            "sk0_sdf_two_level_craft",
            "sk1_plic_advect",
            "sk2_mom_sst_predict",
            "sk3_prgh_rhs_init",
            "sk4_prgh_mg",
            "sk4_prgh_poisson_pcg",
            "sk5_vel_correct",
            "sk6_forces_moments",
        ],
        verification_scripts: &[
            "scripts/validate_seakeeping_journee.py",
            "crates/lam-validate/src/solution_verification.rs",
        ],
        regression_tests: &["lam_seakeeping/problems.json"],
    },
    PipelineCombo {
        id: "seakeeping_stretched_hybrid_sst_plic",
        solver: "lam_seakeeping",
        description: "Rectilinear stretched two-phase 6-DOF seakeeping (SST + PLIC + hybrid GCIBM)",
        required_kernels: &[
            "sk0_sdf_stretched_two_level_hull",
            "sk2_stretched_mom_sst_predict",
            "sk2_stretched_mom_sst_hybrid_predict",
            "sk3_stretched_prgh_rhs_init",
            "sk4_stretched_prgh_mg",
            "sk4_stretched_prgh_poisson_pcg",
            "sk5_stretched_vof_vel_step",
            "sk6_stretched_forces_moments",
            "sk6_stretched_forces_moments_hybrid",
        ],
        verification_scripts: &["scripts/validate_stretched_grid.py"],
        regression_tests: &["lam_seakeeping/problems.json"],
    },
    PipelineCombo {
        id: "hullwave_grad_td_revolve",
        solver: "lam_hullwave",
        description: "Differentiable time-domain 6-DOF cut-cell potential-flow seakeeping with Revolve checkpointing (@grad)",
        required_kernels: &[
            "hw_grad_td_step_f64",
            "hw_grad_td_step_f32",
            "hw_grad_td_evolve_f64",
            "hw_grad_td_evolve_f32",
        ],
        verification_scripts: &["scripts/validate_hullwave_grad_td.py"],
        regression_tests: &["lam_hullwave/problems_grad_td.json"],
    },
    PipelineCombo {
        id: "seakeeping_strip_grad",
        solver: "lam_seakeeping",
        description: "6-DOF frequency-domain strip theory & JONSWAP spectral response (@grad)",
        required_kernels: &[
            "strip_hydrostatics_f64",
            "strip_rao_6dof_f64",
            "strip_jonswap_grid_f64",
            "strip_spectral_response_f64",
        ],
        verification_scripts: &["crates/lam-validate/src/strip.rs"],
        regression_tests: &["lam_seakeeping/problems_strip.json"],
    },
    PipelineCombo {
        id: "hullwave_nonlinear_6dof_wls_dry_transom",
        solver: "lam_hullwave",
        description: "3D nonlinear sigma-grid potential flow, RK4 free surface, clipped surface WLS, dry-transom BC, 6-DOF",
        required_kernels: &[
            "hw1_cutcell_assemble_f64",
            "hw1_cutcell_solve_f64",
            "hw_fs_rhs_f64",
            "hw_surf_clip_f32",
            "hw_wls_eval_f64",
            "hw_surf_forces_f32",
            "hw1_cutcell_modal_rhs_f32",
        ],
        verification_scripts: &[
            "scripts/validate_hullwave_m1.py",
            "scripts/validate_hullwave_rk4.py",
            "scripts/validate_hullwave_coupled.py",
            "scripts/validate_hullwave_surface.py",
            "crates/lam-validate/src/mms_consistency.rs",
        ],
        regression_tests: &[
            "lam_hullwave/problems.json",
            "lam_hullwave/problems_rk4.json",
            "lam_hullwave/problems_coupled.json",
            "lam_hullwave/problems_surface.json",
        ],
    },
    PipelineCombo {
        id: "hullwave_vlm_and_grad",
        solver: "lam_hullwave",
        description: "Lifting vortex-lattice hydrofoils (forward & @grad multi-foil optimization)",
        required_kernels: &[
            "hw_vlm_solve_gamma_f64",
            "hw_vlm_forces_f64",
            "hw_vlm_grad_steady_forces_f64",
            "hw_vlm_grad_multifoil_f64",
        ],
        verification_scripts: &[
            "crates/lam-validate/src/hullwave_vlm.rs",
            "crates/lam-validate/src/hullwave_vlm_grad.rs",
        ],
        regression_tests: &[
            "lam_hullwave/problems_vlm.json",
            "lam_hullwave/problems_vlm_grad.json",
        ],
    },
    PipelineCombo {
        id: "hullwave_steady_2dof_foiling_grad",
        solver: "lam_hullwave",
        description: "Differentiable steady wave drag, 2-DOF trim/transom, and foiling craft (@grad)",
        required_kernels: &[
            "hw_grad_steady_wave_drag_f64",
            "hw_grad_steady_2dof_wave_drag_f64",
            "hw_grad_steady_2dof_transom_drag_f64",
            "hw_grad_steady_2dof_foiling_drag_f64",
        ],
        verification_scripts: &["crates/lam-validate/src/hullwave_grad.rs"],
        regression_tests: &[
            "lam_hullwave/problems_grad.json",
            "lam_hullwave/problems_grad_2dof.json",
            "lam_hullwave/problems_grad_foiling.json",
        ],
    },
    PipelineCombo {
        id: "hullwave_prop_and_self_propulsion_grad",
        solver: "lam_hullwave",
        description: "Propeller CAD/VLM (@grad) and coupled actuator-disk self-propulsion governor (@grad)",
        required_kernels: &[
            "prop_cad_bspline_fit_f64",
            "prop_vlm_eval_f64",
            "sp_operating_point_f64",
            "sp_disk_sample_f64",
            "sp_disk_inject_f64",
            "sp_coupled_governor_step_f64",
        ],
        verification_scripts: &[
            "crates/lam-validate/src/prop_cad.rs",
            "crates/lam-validate/src/self_propulsion.rs",
        ],
        regression_tests: &[
            "lam_cad/problems_prop_cad.json",
            "lam_hullwave/problems_prop_grad.json",
            "lam_hullwave/problems_self_propulsion.json",
        ],
    },
    PipelineCombo {
        id: "les_periodic_and_sdf_cutcell",
        solver: "lam_les",
        description: "Single-phase HRR-D3Q19 Vreman/WALE LES (periodic TGV & SDF cut-cell wakes)",
        required_kernels: &[
            "les4_d3q19_les_step",
            "les5_flow_diagnostics",
            "les0_sdf_two_level_geom",
            "les4_sdf_d3q19_les_step",
            "les5_sdf_diagnostics",
        ],
        verification_scripts: &[
            "scripts/run_les_taylor_green.py",
            "scripts/validate_lbm_sdf.py",
            "crates/lam-validate/src/solution_verification.rs",
        ],
        regression_tests: &["lam_les/problems.json"],
    },
    PipelineCombo {
        id: "vof_myc_plic",
        solver: "lam_vof",
        description: "3D Geometric MYC-PLIC + Weymouth-Yue Strang advection",
        required_kernels: &[
            "vof4_plic_xyz",
            "vof4_plic_zyx",
        ],
        verification_scripts: &["scripts/run_vof_convergence.py"],
        regression_tests: &["lam_vof/problems.json"],
    },
    PipelineCombo {
        id: "hydro_cad_and_roll_opt_grad",
        solver: "lam_hydro",
        description: "Closed-mesh SE(3) hydrostatics/GZ, variational B-spline hull CAD, and @grad roll-damping co-design",
        required_kernels: &[
            "hydro_mesh_eval",
            "hydro_mesh_eq_2dof",
            "hydro_mesh_gz_curve",
            "hull_vbs_solve_f64",
            "hull_vbs_eval_f64",
            "hull_vbs_roll_hydro_f64",
        ],
        verification_scripts: &[
            "crates/lam-validate/src/m1.rs",
            "crates/lam-validate/src/hull_cad.rs",
        ],
        regression_tests: &[
            "lam_hydro/problems.json",
            "lam_cad/problems_hull_cad.json",
            "lam_hydro/problems_hull_roll_opt.json",
            "crates/lam-hydro/tests/hydro_p1_9_test.rs",
        ],
    },
];

const REQUIRED_SPEC_FIELDS: &[&str] = &[
    "id",
    "title",
    "vv_category",
    "test_role",
    "kernels",
    "runner",
    "scorecard_suite",
    "reference_type",
    "reference_citation",
    "frozen_inputs",
    "norm_and_comparison_rule",
    "acceptance_criteria",
    "parity_gates",
];
const VALID_SPEC_VV: &[&str] = &["code_verification", "solution_verification"];
const VALID_SPEC_ROLES: &[&str] = &["algorithm_verification", "regression_stability"];
const VALID_REF_TYPES: &[&str] = &[
    "exact_analytic",
    "semi_analytic_table",
    "spectral_dns",
    "manufactured_solution",
    "self_consistency",
    "grid_convergence",
];
const VALID_OPS: &[&str] = &["<=", ">=", "=="];

#[derive(Clone, Debug)]
pub struct IndexedText {
    pub idents: BTreeSet<String>,
    pub dtype_stems: BTreeSet<String>,
    pub prefix_pairs: BTreeSet<(String, String)>,
    pub raw_lower: String,
}

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

fn is_ident_cont(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

pub fn index_text(text: &str) -> IndexedText {
    let b = text.as_bytes();
    let n = b.len();
    let mut idents = BTreeSet::new();
    let mut dtype_stems = BTreeSet::new();
    let mut prefix_pairs = BTreeSet::new();

    let mut i = 0;
    while i < n {
        if is_ident_start(b[i]) {
            let start = i;
            i += 1;
            while i < n && is_ident_cont(b[i]) {
                i += 1;
            }
            let ident = &text[start..i];
            idents.insert(ident.to_string());

            // Check for `{...}` directly after `ident_` (e.g. `hw_fs_waterplane_fill_{dtype}`
            // or `if4_sdf_{prefix}prgh_mg`).
            if ident.ends_with('_') && i < n && b[i] == b'{' {
                let stem = &ident[..ident.len() - 1];
                if !stem.is_empty() {
                    dtype_stems.insert(stem.to_string());
                }
                if let Some(rel_close) = text[i + 1..].find('}') {
                    let after = i + 1 + rel_close + 1;
                    let mut j = after;
                    while j < n && is_ident_cont(b[j]) {
                        j += 1;
                    }
                    if j > after && !stem.is_empty() {
                        prefix_pairs.insert((stem.to_string(), text[after..j].to_string()));
                    }
                }
            }
        } else {
            i += 1;
        }
    }

    IndexedText {
        idents,
        dtype_stems,
        prefix_pairs,
        raw_lower: text.to_ascii_lowercase(),
    }
}

pub fn kernel_referenced(kernel: &str, idx: &IndexedText) -> bool {
    if idx.idents.contains(kernel) {
        return true;
    }
    for suffix in ["_f32", "_f64"] {
        if let Some(stem) = kernel.strip_suffix(suffix)
            && idx.dtype_stems.contains(stem)
        {
            return true;
        }
    }
    if let Some((pre, post)) = kernel.split_once("_stretched_")
        && idx.prefix_pairs.contains(&(pre.to_string(), post.to_string()))
    {
        return true;
    }
    false
}

fn load_scorecard_suites() -> Vec<&'static lam_scorecard::suites::Suite> {
    lam_scorecard::suites::SUITES.iter().collect()
}

fn load_ci_metadata(root: &Path) -> (BTreeSet<String>, BTreeSet<String>) {
    let ci_path = root.join(".github").join("workflows").join("ci.yml");
    let Ok(text) = fs::read_to_string(&ci_path) else {
        return (BTreeSet::new(), BTreeSet::new());
    };
    let mut grad_targets = BTreeSet::new();
    let mut c_emu_targets = BTreeSet::new();
    let mut in_grad_job = false;
    let mut grad_job_indent: usize = 0;
    for line in text.lines() {
        let indent = line.len() - line.trim_start_matches(' ').len();
        let trimmed = line.trim();
        if !trimmed.is_empty() && !trimmed.starts_with('#') {
            if in_grad_job && indent <= grad_job_indent {
                in_grad_job = false;
            }
            if trimmed == "grad:" {
                in_grad_job = true;
                grad_job_indent = indent;
            }
        }
        if in_grad_job {
            let item = trimmed.strip_prefix("- ").map(str::trim).unwrap_or(trimmed);
            if let Some(rest) = item.strip_prefix("target:") {
                let tok = rest
                    .split('#')
                    .next()
                    .unwrap_or("")
                    .trim()
                    .trim_matches(|c: char| c == '"' || c == '\'');
                if tok.starts_with("//") {
                    grad_targets.insert(tok.to_string());
                }
            }
        }
        for tok in line.split_whitespace() {
            let clean = tok.trim_matches(|c: char| c == '"' || c == '\'' || c == ',');
            if clean.starts_with("//") && clean.ends_with("_c_emu_test") {
                c_emu_targets.insert(clean.to_string());
            }
        }
    }
    (grad_targets, c_emu_targets)
}

fn load_problems_ids(path: &Path) -> BTreeSet<String> {
    let Ok(raw) = fs::read_to_string(path) else {
        return BTreeSet::new();
    };
    let Ok(val) = serde_json::from_str::<Value>(&raw) else {
        return BTreeSet::new();
    };
    let mut ids = BTreeSet::new();
    if let Some(arr) = val.as_array() {
        for item in arr {
            if let Some(id) = item.get("id").and_then(|v| v.as_str()) {
                ids.insert(id.to_string());
            }
        }
    }
    ids
}

fn sorted_files(dir: &Path, ext: &str) -> Vec<PathBuf> {
    let Ok(rd) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut out: Vec<PathBuf> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().and_then(|e| e.to_str()) == Some(ext))
        .collect();
    out.sort();
    out
}

fn load_script_texts(root: &Path) -> BTreeMap<String, IndexedText> {
    let mut out = BTreeMap::new();
    for p in sorted_files(&root.join("scripts"), "py") {
        if let (Some(fname), Ok(txt)) = (p.file_name().and_then(|n| n.to_str()), fs::read_to_string(&p)) {
            out.insert(format!("scripts/{fname}"), index_text(&txt));
        }
    }
    out
}

fn load_rust_texts(root: &Path) -> BTreeMap<String, IndexedText> {
    let mut out = BTreeMap::new();
    for sub in [
        "crates/lam-hydro/tests",
        "crates/lam-render/src",
        "crates/lam-render/tests",
        "crates/lam-validate/src",
        "crates/lam-validate/tests",
    ] {
        for p in sorted_files(&root.join(sub), "rs") {
            if let (Some(fname), Ok(txt)) = (p.file_name().and_then(|n| n.to_str()), fs::read_to_string(&p)) {
                out.insert(format!("{sub}/{fname}"), index_text(&txt));
            }
        }
    }
    out
}

fn resolve_dotted_key<'a>(obj: &'a Value, dotted: &str) -> Option<&'a Value> {
    let mut cur = obj;
    for part in dotted.split('.') {
        cur = cur.as_object()?.get(part)?;
    }
    Some(cur)
}

fn is_json_empty(val: Option<&Value>) -> bool {
    match val {
        None | Some(Value::Null) => true,
        Some(Value::String(s)) => s.is_empty(),
        Some(Value::Array(a)) => a.is_empty(),
        Some(Value::Object(m)) => m.is_empty(),
        _ => false,
    }
}

pub fn audit_verification_coverage(root: &Path) -> (Value, Vec<String>) {
    audit_verification_coverage_with_options(root, ACTIVE_PIPELINES, KNOWN_COVERAGE_GAPS)
}

pub fn audit_verification_coverage_with_pipelines(
    root: &Path,
    pipelines: &[PipelineCombo],
) -> (Value, Vec<String>) {
    audit_verification_coverage_with_options(root, pipelines, KNOWN_COVERAGE_GAPS)
}

pub fn audit_verification_coverage_with_options(
    root: &Path,
    pipelines: &[PipelineCombo],
    known_coverage_gaps: &[(&str, &str)],
) -> (Value, Vec<String>) {
    let mut failures = Vec::new();
    let (grad_ci_targets, c_emu_ci_targets) = load_ci_metadata(root);
    let script_texts = load_script_texts(root);
    let rust_texts = load_rust_texts(root);
    let suites = load_scorecard_suites();

    let superseded_map: BTreeMap<&str, &str> = SUPERSEDED_KERNELS.iter().copied().collect();
    let gap_map: BTreeMap<&str, &str> = known_coverage_gaps.iter().copied().collect();
    let grad_gap_map: BTreeMap<&str, &str> = KNOWN_GRAD_CI_GAPS.iter().copied().collect();

    let mut runner_texts: BTreeMap<String, &IndexedText> = BTreeMap::new();
    for (k, v) in &script_texts {
        runner_texts.insert(k.clone(), v);
    }
    for (k, v) in &rust_texts {
        runner_texts.insert(k.clone(), v);
    }

    let mut suite_by_runner: BTreeMap<String, Vec<&lam_scorecard::suites::Suite>> = BTreeMap::new();
    let mut suite_ids: BTreeSet<String> = BTreeSet::new();
    for s in &suites {
        suite_ids.insert(s.id.to_string());
        if let Some(sc) = s.script {
            suite_by_runner
                .entry(format!("scripts/{sc}"))
                .or_default()
                .push(s);
        }
        if let Some(rs) = s.rust_suite {
            for rel in lam_scorecard::engine::rust_source_files(root, s) {
                if rel.starts_with("crates/lam-validate/src/") && rel != "crates/lam-validate/src/lib.rs" {
                    suite_by_runner.entry(rel).or_default().push(s);
                }
            }
            let direct = format!("crates/lam-validate/src/{rs}.rs");
            if rust_texts.contains_key(&direct) {
                suite_by_runner.entry(direct).or_default().push(s);
            }
        }
    }

    let code_verif_scripts: BTreeSet<String> = suite_by_runner
        .iter()
        .filter(|(rel, list)| {
            runner_texts.contains_key(*rel)
                && list
                    .iter()
                    .any(|s| s.vv == "code_verification" || s.vv == "solution_verification")
        })
        .map(|(rel, _)| rel.clone())
        .collect();
    let emp_val_scripts: BTreeSet<String> = suite_by_runner
        .iter()
        .filter(|(rel, list)| {
            runner_texts.contains_key(*rel) && list.iter().any(|s| s.vv == "empirical_validation")
        })
        .map(|(rel, _)| rel.clone())
        .collect();
    let focused_test_scripts: BTreeSet<String> = script_texts
        .keys()
        .filter(|rel| {
            let base = rel.rsplit('/').next().unwrap_or(rel);
            base.starts_with("test_")
        })
        .cloned()
        .collect();
    let metal_parity_scripts: BTreeSet<String> = runner_texts
        .iter()
        .filter(|(rel, idx)| {
            if rel.starts_with("crates/lam-validate/src/") {
                return rel.as_str() != "crates/lam-validate/src/lib.rs"
                    && idx.raw_lower.contains("backend::metal");
            }
            let base = rel.rsplit('/').next().unwrap_or(rel);
            let is_runner =
                base.starts_with("validate_") || base.starts_with("run_") || base.starts_with("test_");
            is_runner
                && ((idx.raw_lower.contains("metal")
                    && (idx.raw_lower.contains("backend") || idx.raw_lower.contains("parity")))
                    || idx.raw_lower.contains("mtlcreatesystemdefaultdevice"))
        })
        .map(|(rel, _)| rel.clone())
        .collect();

    let mut pkg_dirs = Vec::new();
    let stdlib_dir = root.join("stdlib");
    if stdlib_dir.is_dir() {
        pkg_dirs.push(stdlib_dir);
    }
    if let Ok(rd) = fs::read_dir(root) {
        let mut lams: Vec<PathBuf> = rd
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.is_dir()
                    && p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.starts_with("lam_"))
            })
            .collect();
        lams.sort();
        pkg_dirs.extend(lams);
    }

    #[derive(Clone)]
    struct KernelRow {
        kernel: String,
        corpus: String,
        package: String,
        is_grad: bool,
        superseded: bool,
        primal_c99: bool,
        grad_ci: Option<bool>,
        parity: bool,
        regression_tests: bool,
        algorithm_verif: bool,
        empirical_val: bool,
        focused_scripts: Vec<String>,
        code_verif_scripts: Vec<String>,
        emp_val_scripts: Vec<String>,
        rust_refs: Vec<String>,
        known_gap_reason: Option<String>,
        known_grad_ci_gap_reason: Option<String>,
    }

    let mut all_kernels: BTreeMap<String, KernelRow> = BTreeMap::new();
    let mut corpora_summary: Vec<Value> = Vec::new();
    let mut expected_ci_grad_targets: BTreeSet<String> = BTreeSet::new();

    for pkg_dir in pkg_dirs {
        let pkg = pkg_dir
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_string();
        let build_path = pkg_dir.join("BUILD.bazel");
        let mut corpora_meta = BTreeMap::new();
        if let Ok(src) = fs::read_to_string(&build_path) {
            for c in parse_calls(&src, &["lam_corpus"], true) {
                if let Some(lay) = c.kwargs.get("lay").and_then(|v| v.as_str()) {
                    corpora_meta.insert(lay.to_string(), c);
                }
            }
        }

        for lay_path in sorted_files(&pkg_dir, "lay") {
            let lay_name = lay_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("")
                .to_string();
            let Ok(raw) = fs::read_to_string(&lay_path) else {
                continue;
            };
            let clean = strip_lam_comments(&raw);
            let kernels = extract_kernel_defs(&clean);
            if kernels.is_empty() {
                continue;
            }
            let grad_kernels: BTreeSet<String> =
                extract_grad_kernel_defs(&clean).into_iter().collect();
            let meta = corpora_meta.get(&lay_name);
            let default_name = lay_name.strip_suffix(".lay").unwrap_or(&lay_name);
            let corpus_name = meta
                .and_then(|c| c.kwargs.get("name"))
                .and_then(|v| v.as_str())
                .unwrap_or(default_name);
            let problems_file = meta
                .and_then(|c| c.kwargs.get("problems"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let problems_rel = if problems_file.is_empty() {
                String::new()
            } else {
                format!("{pkg}/{problems_file}")
            };
            let problems_ids = if problems_file.is_empty() {
                BTreeSet::new()
            } else {
                load_problems_ids(&pkg_dir.join(problems_file))
            };

            let grad_target = format!("//{pkg}:{corpus_name}_grad_test");
            let c_emu_target = format!("//{pkg}:{corpus_name}_c_emu_test");
            let has_grad_attr = meta
                .and_then(|c| c.kwargs.get("has_grad"))
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let grad_local_only = meta
                .and_then(|c| c.kwargs.get("grad_local_only"))
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let compile_only = meta
                .and_then(|c| c.kwargs.get("compile_only"))
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let extra_tags_local_only = meta
                .and_then(|c| c.kwargs.get("extra_tags"))
                .is_some_and(|v| v.as_str_list().iter().any(|t| t == "local_only"));
            if has_grad_attr && !grad_local_only && !compile_only && !extra_tags_local_only {
                expected_ci_grad_targets.insert(grad_target.clone());
            }
            let corpus_in_grad_matrix = grad_ci_targets.contains(&grad_target);
            let corpus_has_c_emu_ci = c_emu_ci_targets.contains(&c_emu_target);

            corpora_summary.push(json!({
                "corpus": format!("{pkg}/{lay_name}"),
                "target": format!("//{pkg}:{corpus_name}"),
                "problems": if problems_rel.is_empty() { Value::Null } else { json!(problems_rel) },
                "n_kernels": kernels.len(),
                "n_grad": grad_kernels.len(),
                "grad_ci": if grad_kernels.is_empty() { Value::Null } else { json!(corpus_in_grad_matrix) },
                "c_emu_ci": corpus_has_c_emu_ci,
            }));

            for k in kernels {
                if let Some(prev) = all_kernels.get(&k) {
                    failures.push(format!(
                        "duplicate kernel name `{k}` in `{pkg}/{lay_name}` (already defined in `{}`)",
                        prev.corpus
                    ));
                    continue;
                }
                let is_grad = grad_kernels.contains(&k);
                let is_superseded = superseded_map.contains_key(k.as_str());
                let has_primal = problems_ids.contains(&k);
                let has_grad_ci = !is_grad || (corpus_in_grad_matrix && has_primal);

                let ref_focused: Vec<String> = focused_test_scripts
                    .iter()
                    .filter(|rel| kernel_referenced(&k, &script_texts[*rel]))
                    .cloned()
                    .collect();
                let ref_code_verif: Vec<String> = code_verif_scripts
                    .iter()
                    .filter(|rel| kernel_referenced(&k, runner_texts[*rel]))
                    .cloned()
                    .collect();
                let ref_emp_val: Vec<String> = emp_val_scripts
                    .iter()
                    .filter(|rel| kernel_referenced(&k, runner_texts[*rel]))
                    .cloned()
                    .collect();
                let ref_rust: Vec<String> = rust_texts
                    .iter()
                    .filter(|(_, idx)| kernel_referenced(&k, idx))
                    .map(|(rel, _)| rel.clone())
                    .collect();
                let ref_metal_parity: Vec<String> = metal_parity_scripts
                    .iter()
                    .filter(|rel| kernel_referenced(&k, runner_texts[*rel]))
                    .cloned()
                    .collect();

                let has_rust_test = ref_rust
                    .iter()
                    .any(|r| r.contains("/tests/") || r.contains("lam-render/src/raymarch.rs"));
                let has_regression = has_primal || !ref_focused.is_empty() || has_rust_test;
                let has_parity = !ref_metal_parity.is_empty()
                    || (corpus_has_c_emu_ci && has_primal)
                    || (is_grad && has_grad_ci);
                let has_algorithm_verif = !ref_code_verif.is_empty();

                if !is_superseded {
                    if is_grad && !has_grad_ci {
                        if !grad_gap_map.contains_key(k.as_str()) {
                            let prob_hint = if problems_rel.is_empty() {
                                format!("{pkg}/problems.json")
                            } else {
                                problems_rel.clone()
                            };
                            failures.push(format!(
                                "@grad kernel `{k}` in `{pkg}/{lay_name}` has no CI @grad test (add to `{prob_hint}` + `{grad_target}` in `.github/workflows/ci.yml`, or document in KNOWN_GRAD_CI_GAPS)"
                            ));
                        }
                    } else if is_grad && grad_gap_map.contains_key(k.as_str()) {
                        failures.push(format!(
                            "@grad kernel `{k}` is listed in KNOWN_GRAD_CI_GAPS but now has CI @grad coverage; remove it from KNOWN_GRAD_CI_GAPS"
                        ));
                    }
                    if !has_regression {
                        if !gap_map.contains_key(k.as_str()) {
                            let prob_hint = if problems_rel.is_empty() {
                                format!("{pkg}/problems.json")
                            } else {
                                problems_rel.clone()
                            };
                            failures.push(format!(
                                "active kernel `{k}` in `{pkg}/{lay_name}` has no automated primal/regression test (add to `{prob_hint}`, `scripts/test_*.py`, or document in KNOWN_COVERAGE_GAPS)"
                            ));
                        }
                    } else if gap_map.contains_key(k.as_str()) {
                        failures.push(format!(
                            "kernel `{k}` is listed in KNOWN_COVERAGE_GAPS but now has automated test coverage; remove it from KNOWN_COVERAGE_GAPS"
                        ));
                    }
                }

                all_kernels.insert(
                    k.clone(),
                    KernelRow {
                        kernel: k.clone(),
                        corpus: format!("{pkg}/{lay_name}"),
                        package: pkg.clone(),
                        is_grad,
                        superseded: is_superseded,
                        primal_c99: has_primal,
                        grad_ci: is_grad.then_some(has_grad_ci),
                        parity: has_parity,
                        regression_tests: has_regression,
                        algorithm_verif: has_algorithm_verif,
                        empirical_val: !ref_emp_val.is_empty(),
                        focused_scripts: ref_focused,
                        code_verif_scripts: ref_code_verif,
                        emp_val_scripts: ref_emp_val,
                        rust_refs: ref_rust,
                        known_gap_reason: gap_map.get(k.as_str()).map(|s| (*s).to_string()),
                        known_grad_ci_gap_reason: grad_gap_map
                            .get(k.as_str())
                            .map(|s| (*s).to_string()),
                    },
                );
            }
        }
    }

    // 0. Verify `.github/workflows/ci.yml` @grad matrix matches all non-local_only `has_grad = True` corpora.
    for missing in expected_ci_grad_targets.difference(&grad_ci_targets) {
        failures.push(format!(
            "ci.yml @grad matrix is missing non-local_only lam_grad_test target `{missing}`"
        ));
    }
    for extra in grad_ci_targets.difference(&expected_ci_grad_targets) {
        failures.push(format!(
            "ci.yml @grad matrix lists `{extra}`, which is not a non-local_only `lam_corpus(has_grad = True)` target"
        ));
    }

    // 1. Verify allowlists contain no stale/unknown names.
    for &k in superseded_map.keys() {
        if !all_kernels.contains_key(k) {
            failures.push(format!(
                "SUPERSEDED_KERNELS lists `{k}`, which does not exist in any active `.lay` corpus"
            ));
        }
    }
    for &k in gap_map.keys() {
        if !all_kernels.contains_key(k) {
            failures.push(format!(
                "KNOWN_COVERAGE_GAPS lists `{k}`, which does not exist in any active `.lay` corpus"
            ));
        } else if superseded_map.contains_key(k) {
            failures.push(format!(
                "KNOWN_COVERAGE_GAPS lists superseded kernel `{k}` (remove it)"
            ));
        }
    }
    for &k in grad_gap_map.keys() {
        match all_kernels.get(k) {
            None => failures.push(format!(
                "KNOWN_GRAD_CI_GAPS lists `{k}`, which does not exist in any active `.lay` corpus"
            )),
            Some(row) if !row.is_grad => failures.push(format!(
                "KNOWN_GRAD_CI_GAPS lists non-@grad kernel `{k}` (remove it)"
            )),
            _ => {}
        }
    }

    // 2. Verify ACTIVE_PIPELINES.
    let mut pipeline_reports = Vec::new();
    let mut problems_cache: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for p in pipelines {
        let missing_kernels: Vec<&str> = p
            .required_kernels
            .iter()
            .copied()
            .filter(|k| !all_kernels.contains_key(*k))
            .collect();
        let superseded_used: Vec<&str> = p
            .required_kernels
            .iter()
            .copied()
            .filter(|k| superseded_map.contains_key(*k))
            .collect();
        let all_files: Vec<&str> = p
            .verification_scripts
            .iter()
            .chain(p.regression_tests.iter())
            .copied()
            .collect();
        let missing_scripts: Vec<&str> = all_files
            .iter()
            .copied()
            .filter(|s| !root.join(s).is_file())
            .collect();

        let mut uncovered = Vec::new();
        if missing_kernels.is_empty() && missing_scripts.is_empty() {
            for &k in p.required_kernels {
                let mut covered = false;
                for &s in &all_files {
                    if (s.ends_with(".py") || s.ends_with(".rs"))
                        && let Some(idx) = runner_texts.get(s)
                        && kernel_referenced(k, idx)
                    {
                        covered = true;
                        break;
                    }
                    if s.ends_with(".json") {
                        let ids = problems_cache
                            .entry(s.to_string())
                            .or_insert_with(|| load_problems_ids(&root.join(s)));
                        if ids.contains(k) {
                            covered = true;
                            break;
                        }
                    }
                }
                if !covered {
                    uncovered.push(k);
                }
            }
        }
        for k in &missing_kernels {
            failures.push(format!("pipeline `{}` references unknown kernel `{k}`", p.id));
        }
        for k in &superseded_used {
            failures.push(format!(
                "active pipeline `{}` references superseded kernel `{k}`",
                p.id
            ));
        }
        for s in &missing_scripts {
            failures.push(format!("pipeline `{}` references missing file `{s}`", p.id));
        }
        for k in &uncovered {
            failures.push(format!(
                "pipeline `{}` kernel `{k}` is not exercised by any of its declared verification/regression files",
                p.id
            ));
        }
        let ok = missing_kernels.is_empty()
            && superseded_used.is_empty()
            && missing_scripts.is_empty()
            && uncovered.is_empty();
        pipeline_reports.push(json!({
            "id": p.id,
            "solver": p.solver,
            "description": p.description,
            "n_kernels": p.required_kernels.len(),
            "verification_scripts": p.verification_scripts,
            "regression_tests": p.regression_tests,
            "ok": ok,
        }));
    }

    // 3. Audit frozen strong-sense verification specs (`validation/verification/specs.json`).
    let specs_rel = "validation/verification/specs.json";
    let specs_path = root.join(specs_rel);
    let baselines_path = root.join("validation").join("baselines.json");
    let baselines_obj: Option<Value> = if baselines_path.is_file() {
        match fs::read_to_string(&baselines_path)
            .map_err(|e| e.to_string())
            .and_then(|s| serde_json::from_str::<Value>(&s).map_err(|e| e.to_string()))
        {
            Ok(v) => Some(v),
            Err(e) => {
                failures.push(format!("Failed to parse `validation/baselines.json`: {e}"));
                None
            }
        }
    } else {
        None
    };

    let mut n_benchmarks = 0usize;
    let mut spec_version: Option<String> = None;
    let mut spec_ids: Vec<String> = Vec::new();
    if !specs_path.is_file() {
        failures.push(format!(
            "Missing frozen strong-sense verification specs file `{specs_rel}`"
        ));
    } else {
        match fs::read_to_string(&specs_path)
            .map_err(|e| e.to_string())
            .and_then(|s| serde_json::from_str::<Value>(&s).map_err(|e| e.to_string()))
        {
            Err(e) => failures.push(format!("Failed to parse `{specs_rel}`: {e}")),
            Ok(specs) => {
                if let Some(obj) = specs.as_object() {
                    if obj.get("schema").and_then(|v| v.as_i64()) != Some(1) {
                    failures.push(format!("`{specs_rel}` must have `schema == 1`"));
                }
                match obj.get("spec_version").and_then(|v| v.as_str()) {
                    Some(s) if !s.trim().is_empty() => spec_version = Some(s.to_string()),
                    _ => failures.push(format!(
                        "`{specs_rel}` must have a non-empty `spec_version`"
                    )),
                }
                match obj.get("benchmarks").and_then(|v| v.as_array()) {
                    None => failures.push(format!(
                        "`{specs_rel}` must contain a non-empty `benchmarks` list"
                    )),
                    Some(bms) if bms.is_empty() => failures.push(format!(
                        "`{specs_rel}` must contain a non-empty `benchmarks` list"
                    )),
                    Some(bms) => {
                        n_benchmarks = bms.len();
                        let mut seen_ids = BTreeSet::new();
                        for (idx, bm) in bms.iter().enumerate() {
                            let Some(bm_obj) = bm.as_object() else {
                                failures.push(format!(
                                    "`{specs_rel}` benchmark[{idx}] is not a JSON object"
                                ));
                                continue;
                            };
                            let bid = bm_obj
                                .get("id")
                                .and_then(|v| v.as_str())
                                .map(ToString::to_string)
                                .unwrap_or_else(|| format!("index_{idx}"));
                            if !seen_ids.insert(bid.clone()) {
                                failures.push(format!(
                                    "`{specs_rel}` has duplicate benchmark id `{bid}`"
                                ));
                            }
                            spec_ids.push(bid.clone());
                            for &req_f in REQUIRED_SPEC_FIELDS {
                                if is_json_empty(bm_obj.get(req_f)) {
                                    failures.push(format!(
                                        "`{specs_rel}` benchmark `{bid}` missing or empty required field `{req_f}`"
                                    ));
                                }
                            }
                            let vv_cat = bm_obj.get("vv_category").and_then(|v| v.as_str()).unwrap_or("");
                            if !VALID_SPEC_VV.contains(&vv_cat) {
                                failures.push(format!(
                                    "`{specs_rel}` benchmark `{bid}` has invalid vv_category `{vv_cat}`"
                                ));
                            }
                            let role = bm_obj.get("test_role").and_then(|v| v.as_str()).unwrap_or("");
                            if !VALID_SPEC_ROLES.contains(&role) {
                                failures.push(format!(
                                    "`{specs_rel}` benchmark `{bid}` has invalid test_role `{role}`"
                                ));
                            }
                            let rtype = bm_obj.get("reference_type").and_then(|v| v.as_str()).unwrap_or("");
                            if !VALID_REF_TYPES.contains(&rtype) {
                                failures.push(format!(
                                    "`{specs_rel}` benchmark `{bid}` has invalid reference_type `{rtype}`"
                                ));
                            }
                            if let Some(runner) = bm_obj.get("runner").and_then(|v| v.as_str())
                                && !runner.is_empty()
                                && !root.join(runner).is_file()
                            {
                                failures.push(format!(
                                    "`{specs_rel}` benchmark `{bid}` references missing runner `{runner}`"
                                ));
                            }
                            if let Some(sid) = bm_obj.get("scorecard_suite").and_then(|v| v.as_str())
                                && !sid.is_empty()
                                && !suite_ids.contains(sid)
                            {
                                failures.push(format!(
                                    "`{specs_rel}` benchmark `{bid}` references unregistered scorecard_suite `{sid}`"
                                ));
                            }
                            if let Some(ks) = bm_obj.get("kernels").and_then(|v| v.as_array()) {
                                for k_val in ks {
                                    if let Some(k) = k_val.as_str() {
                                        if !all_kernels.contains_key(k) {
                                            failures.push(format!(
                                                "`{specs_rel}` benchmark `{bid}` references unknown kernel `{k}`"
                                            ));
                                        } else if superseded_map.contains_key(k) {
                                            failures.push(format!(
                                                "`{specs_rel}` benchmark `{bid}` references superseded kernel `{k}`"
                                            ));
                                        }
                                    }
                                }
                            }
                            for section in ["acceptance_criteria", "parity_gates"] {
                                if let Some(items) = bm_obj.get(section).and_then(|v| v.as_array()) {
                                    for ac in items {
                                        let Some(ac_obj) = ac.as_object() else {
                                            failures.push(format!(
                                                "`{specs_rel}` benchmark `{bid}` has malformed {section} item"
                                            ));
                                            continue;
                                        };
                                        let label = ac_obj
                                            .get("metric")
                                            .or_else(|| ac_obj.get("kind"))
                                            .and_then(|v| v.as_str())
                                            .unwrap_or("");
                                        let op = ac_obj.get("op").and_then(|v| v.as_str()).unwrap_or("");
                                        if !VALID_OPS.contains(&op) {
                                            failures.push(format!(
                                                "`{specs_rel}` benchmark `{bid}` {section} `{label}` has invalid op `{op}`"
                                            ));
                                        }
                                        let tgt = ac_obj.get("target").and_then(|v| v.as_f64());
                                        if tgt.is_none() {
                                            failures.push(format!(
                                                "`{specs_rel}` benchmark `{bid}` {section} `{label}` has non-numeric target"
                                            ));
                                        } else if let (Some(tval), Some(bkey), Some(b_obj)) = (
                                            tgt,
                                            ac_obj.get("baselines_key").and_then(|v| v.as_str()),
                                            baselines_obj.as_ref(),
                                        ) {
                                            match resolve_dotted_key(b_obj, bkey).and_then(|v| v.as_f64()) {
                                                None => failures.push(format!(
                                                    "`{specs_rel}` benchmark `{bid}` `{label}` references missing/non-numeric baselines_key `{bkey}`"
                                                )),
                                                Some(bval) => {
                                                    let tol = (1e-12 * tval.abs().max(bval.abs())).max(1e-15);
                                                    if (tval - bval).abs() > tol {
                                                        failures.push(format!(
                                                            "`{specs_rel}` benchmark `{bid}` `{label}` target {tval} != baselines.json `{bkey}` ({bval})"
                                                        ));
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                } else {
                    failures.push(format!("`{specs_rel}` root must be a JSON object"));
                }
            }
        }
    }

    let active_list: Vec<&KernelRow> = all_kernels.values().filter(|r| !r.superseded).collect();
    let superseded_count = all_kernels.len() - active_list.len();
    let active_grad: Vec<&&KernelRow> = active_list.iter().filter(|r| r.is_grad).collect();

    let summary = json!({
        "total_corpora": corpora_summary.len(),
        "total_kernels": all_kernels.len(),
        "active_kernels": active_list.len(),
        "superseded_kernels": superseded_count,
        "active_primal_c99": active_list.iter().filter(|r| r.primal_c99).count(),
        "active_regression_covered": active_list.iter().filter(|r| r.regression_tests).count(),
        "active_grad_kernels": active_grad.len(),
        "active_grad_ci_covered": active_grad.iter().filter(|r| r.grad_ci == Some(true)).count(),
        "active_parity_covered": active_list.iter().filter(|r| r.parity).count(),
        "active_algorithm_verif": active_list.iter().filter(|r| r.algorithm_verif).count(),
        "active_empirical_val": active_list.iter().filter(|r| r.empirical_val).count(),
        "known_coverage_gaps": known_coverage_gaps.len(),
        "known_grad_ci_gaps": KNOWN_GRAD_CI_GAPS.len(),
        "ci_grad_matrix_targets": grad_ci_targets.len(),
        "active_pipelines": pipeline_reports.len(),
        "strong_sense_specs": n_benchmarks,
    });

    let kernels_json: Vec<Value> = all_kernels
        .values()
        .map(|r| {
            json!({
                "kernel": r.kernel,
                "corpus": r.corpus,
                "package": r.package,
                "is_grad": r.is_grad,
                "superseded": r.superseded,
                "primal_c99": r.primal_c99,
                "grad_ci": r.grad_ci,
                "parity": r.parity,
                "regression_tests": r.regression_tests,
                "algorithm_verif": r.algorithm_verif,
                "empirical_val": r.empirical_val,
                "focused_scripts": r.focused_scripts,
                "code_verif_scripts": r.code_verif_scripts,
                "emp_val_scripts": r.emp_val_scripts,
                "rust_refs": r.rust_refs,
                "known_gap_reason": r.known_gap_reason,
                "known_grad_ci_gap_reason": r.known_grad_ci_gap_reason,
            })
        })
        .collect();

    let report = json!({
        "summary": summary,
        "corpora": corpora_summary,
        "pipelines": pipeline_reports,
        "specs": {
            "path": specs_rel,
            "n_benchmarks": n_benchmarks,
            "spec_version": spec_version,
            "ids": spec_ids,
        },
        "known_coverage_gaps": gap_map,
        "known_grad_ci_gaps": grad_gap_map,
        "kernels": kernels_json,
    });
    (report, failures)
}

pub fn print_report(report: &Value) {
    let s = &report["summary"];
    println!("=== Laminate Physics Verification Coverage Matrix (V&V [A4]) ===");
    println!("Active corpora:             {}", s["total_corpora"]);
    println!(
        "Total kernels:              {} ({} active, {} superseded)",
        s["total_kernels"], s["active_kernels"], s["superseded_kernels"]
    );
    println!(
        "Active primal VM+C99:       {}/{}",
        s["active_primal_c99"], s["active_kernels"]
    );
    println!(
        "Active regression-covered:  {}/{} (known gaps: {})",
        s["active_regression_covered"], s["active_kernels"], s["known_coverage_gaps"]
    );
    println!(
        "Active @grad CI-covered:    {}/{} (known gaps: {})",
        s["active_grad_ci_covered"], s["active_grad_kernels"], s["known_grad_ci_gaps"]
    );
    println!(
        "Active parity-covered:      {}/{} (Metal / c-emu / @grad / Rust)",
        s["active_parity_covered"], s["active_kernels"]
    );
    println!(
        "Active algorithm-verif:     {}/{} (VV_CODE / VV_SOLUTION runners)",
        s["active_algorithm_verif"], s["active_kernels"]
    );
    println!(
        "Active empirical-val:       {}/{} (VV_VALIDATION runners)",
        s["active_empirical_val"], s["active_kernels"]
    );
    println!(
        "Active solver pipelines:    {}/{} verified",
        s["active_pipelines"], s["active_pipelines"]
    );
    println!(
        "Strong-sense specs frozen:  {} (v{})",
        s["strong_sense_specs"],
        report["specs"]["spec_version"].as_str().unwrap_or("?")
    );

    println!("\n--- Per-Corpus Summary ---");
    println!(
        "{:<44} {:>7} {:>6} {:>6} {:>7} {:>6} {:>6}",
        "Corpus", "Kernels", "Active", "Primal", "@grad", "AlgVer", "Parity"
    );
    let mut by_corpus: BTreeMap<&str, Vec<&Value>> = BTreeMap::new();
    if let Some(rows) = report["kernels"].as_array() {
        for row in rows {
            if let Some(c) = row["corpus"].as_str() {
                by_corpus.entry(c).or_default().push(row);
            }
        }
    }
    if let Some(corpora) = report["corpora"].as_array() {
        for c in corpora {
            let cname = c["corpus"].as_str().unwrap_or("");
            let rows = by_corpus.get(cname).map(Vec::as_slice).unwrap_or(&[]);
            let act: Vec<&&Value> = rows
                .iter()
                .filter(|r| !r["superseded"].as_bool().unwrap_or(false))
                .collect();
            let prim = act
                .iter()
                .filter(|r| r["primal_c99"].as_bool().unwrap_or(false))
                .count();
            let grd: Vec<&&&Value> = act
                .iter()
                .filter(|r| r["is_grad"].as_bool().unwrap_or(false))
                .collect();
            let grd_ok = grd
                .iter()
                .filter(|r| r["grad_ci"].as_bool().unwrap_or(false))
                .count();
            let alg = act
                .iter()
                .filter(|r| r["algorithm_verif"].as_bool().unwrap_or(false))
                .count();
            let par = act
                .iter()
                .filter(|r| r["parity"].as_bool().unwrap_or(false))
                .count();
            let g_str = if grd.is_empty() {
                "-".to_string()
            } else {
                format!("{grd_ok}/{}", grd.len())
            };
            println!(
                "{:<44} {:>7} {:>6} {:>6} {:>7} {:>6} {:>6}",
                cname,
                rows.len(),
                act.len(),
                prim,
                g_str,
                alg,
                par
            );
        }
    }

    if let Some(gaps) = report["known_coverage_gaps"].as_object()
        && !gaps.is_empty()
    {
        println!("\n--- Explicit Known Coverage Gaps ---");
        for (k, why) in gaps {
            println!("  - {k}: {}", why.as_str().unwrap_or(""));
        }
    }
    if let Some(gaps) = report["known_grad_ci_gaps"].as_object()
        && !gaps.is_empty()
    {
        println!("\n--- Explicit Known @grad CI Gaps ---");
        for (k, why) in gaps {
            println!("  - {k}: {}", why.as_str().unwrap_or(""));
        }
    }
}
