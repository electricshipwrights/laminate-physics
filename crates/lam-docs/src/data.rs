//! Live repository metrics loader (`validation/scorecard.json` and
//! `validation/CALIBRATION_MANIFEST.json`) for template macro expansion in wiki articles.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use serde_json::Value;

#[derive(Debug, Clone, Default)]
pub struct BucketStats {
    pub v_sum: f64,
    pub v_n: usize,
    pub gates_met: usize,
    pub gates_total: usize,
}

impl BucketStats {
    fn add_check(&mut self, check: &Value) {
        if let Some(v) = check.get("v_metric").and_then(Value::as_f64) {
            self.v_sum += v;
            self.v_n += 1;
        }
        if let Some(status) = check.get("status").and_then(Value::as_str) {
            if status == "met" || status == "miss" || status == "missed" {
                self.gates_total += 1;
                if status == "met" {
                    self.gates_met += 1;
                }
            }
        }
    }

    pub fn mean_v_str(&self) -> String {
        if self.v_n == 0 {
            "—".to_string()
        } else {
            format!("{:.3}", self.v_sum / (self.v_n as f64))
        }
    }

    pub fn gates_str(&self) -> String {
        if self.gates_total == 0 {
            "—".to_string()
        } else {
            format!("{} / {}", self.gates_met, self.gates_total)
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct SolverMetrics {
    pub emp: BucketStats,
    pub blind: BucketStats,
    pub cal: BucketStats,
    pub verif: BucketStats,
}

#[derive(Debug, Clone, Default)]
pub struct ModelLedgerEntry {
    pub model: String,
    pub origin: String,
    pub citation: String,
    pub laminate_tuning: String,
}

#[derive(Debug, Clone, Default)]
pub struct RepoMetrics {
    pub suite_count: usize,
    pub emp_overall: BucketStats,
    pub blind_overall: BucketStats,
    pub cal_overall: BucketStats,
    pub verif_overall: BucketStats,
    pub by_solver: BTreeMap<String, SolverMetrics>,
    pub by_suite: BTreeMap<String, SolverMetrics>,
    pub models: BTreeMap<String, ModelLedgerEntry>,
}

impl RepoMetrics {
    pub fn load(repo_root: &Path) -> Result<Self, String> {
        let mut out = Self::default();

        // 1. Parse validation/scorecard.json
        let sc_path = repo_root.join("validation/scorecard.json");
        let sc_raw = fs::read_to_string(&sc_path)
            .map_err(|e| format!("read {}: {e}", sc_path.display()))?;
        let sc: Value = serde_json::from_str(&sc_raw)
            .map_err(|e| format!("parse {}: {e}", sc_path.display()))?;

        if let Some(suites) = sc.get("suites").and_then(Value::as_array) {
            out.suite_count = suites.len();
            for suite in suites {
                let suite_id = suite
                    .get("id")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let default_solver = suite
                    .get("solver")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown");

                if let Some(checks) = suite.get("checks").and_then(Value::as_array) {
                    for check in checks {
                        let solver = check
                            .get("solver")
                            .and_then(Value::as_str)
                            .unwrap_or(default_solver)
                            .to_string();
                        let vv = check.get("vv").and_then(Value::as_str).unwrap_or("");
                        let split = check.get("val_split").and_then(Value::as_str).unwrap_or("");

                        let solver_entry = out.by_solver.entry(solver).or_default();
                        let suite_entry = out.by_suite.entry(suite_id.clone()).or_default();

                        if vv == "empirical_validation" {
                            out.emp_overall.add_check(check);
                            solver_entry.emp.add_check(check);
                            suite_entry.emp.add_check(check);

                            if split == "blind_validation" {
                                out.blind_overall.add_check(check);
                                solver_entry.blind.add_check(check);
                                suite_entry.blind.add_check(check);
                            } else if split == "calibration_dev" {
                                out.cal_overall.add_check(check);
                                solver_entry.cal.add_check(check);
                                suite_entry.cal.add_check(check);
                            }
                        } else if vv == "code_verification" || vv == "solution_verification" {
                            out.verif_overall.add_check(check);
                            solver_entry.verif.add_check(check);
                            suite_entry.verif.add_check(check);
                        }
                    }
                }
            }
        }

        // 2. Parse validation/CALIBRATION_MANIFEST.json
        let cm_path = repo_root.join("validation/CALIBRATION_MANIFEST.json");
        if cm_path.is_file() {
            let cm_raw = fs::read_to_string(&cm_path)
                .map_err(|e| format!("read {}: {e}", cm_path.display()))?;
            let cm: Value = serde_json::from_str(&cm_raw)
                .map_err(|e| format!("parse {}: {e}", cm_path.display()))?;
            if let Some(ledger) = cm.get("model_parameter_ledger").and_then(Value::as_array) {
                for item in ledger {
                    if let Some(id) = item.get("id").and_then(Value::as_str) {
                        out.models.insert(
                            id.to_string(),
                            ModelLedgerEntry {
                                model: item
                                    .get("model")
                                    .and_then(Value::as_str)
                                    .unwrap_or("")
                                    .to_string(),
                                origin: item
                                    .get("origin")
                                    .and_then(Value::as_str)
                                    .unwrap_or("")
                                    .to_string(),
                                citation: item
                                    .get("citation")
                                    .and_then(Value::as_str)
                                    .unwrap_or("")
                                    .to_string(),
                                laminate_tuning: item
                                    .get("laminate_tuning")
                                    .and_then(Value::as_str)
                                    .unwrap_or("")
                                    .to_string(),
                            },
                        );
                    }
                }
            }
        }

        Ok(out)
    }

    pub fn lookup(&self, key: &str) -> Option<String> {
        match key {
            "scorecard.suite_count" => Some(self.suite_count.to_string()),
            "scorecard.emp_mean_v" => Some(self.emp_overall.mean_v_str()),
            "scorecard.emp_n" => Some(self.emp_overall.v_n.to_string()),
            "scorecard.emp_gates" => Some(self.emp_overall.gates_str()),
            "scorecard.blind_mean_v" => Some(self.blind_overall.mean_v_str()),
            "scorecard.blind_n" => Some(self.blind_overall.v_n.to_string()),
            "scorecard.blind_gates" => Some(self.blind_overall.gates_str()),
            "scorecard.cal_mean_v" => Some(self.cal_overall.mean_v_str()),
            "scorecard.cal_n" => Some(self.cal_overall.v_n.to_string()),
            "scorecard.cal_gates" => Some(self.cal_overall.gates_str()),
            "scorecard.verif_mean_v" => Some(self.verif_overall.mean_v_str()),
            "scorecard.verif_n" => Some(self.verif_overall.v_n.to_string()),
            "scorecard.verif_gates" => Some(self.verif_overall.gates_str()),
            _ => {
                if let Some(rest) = key.strip_prefix("scorecard.solver:") {
                    let (solver_id, field) = rest.split_once('.')?;
                    let sm = self.by_solver.get(solver_id)?;
                    return lookup_solver_field(sm, field);
                }
                if let Some(rest) = key.strip_prefix("scorecard.suite:") {
                    let (suite_id, field) = rest.split_once('.')?;
                    let sm = self.by_suite.get(suite_id)?;
                    return lookup_solver_field(sm, field);
                }
                if let Some(rest) = key.strip_prefix("manifest.model:") {
                    let (model_id, field) = rest.split_once('.')?;
                    let entry = self.models.get(model_id)?;
                    return match field {
                        "model" => Some(entry.model.clone()),
                        "origin" => Some(entry.origin.clone()),
                        "citation" => Some(entry.citation.clone()),
                        "tuning" => Some(entry.laminate_tuning.clone()),
                        _ => None,
                    };
                }
                None
            }
        }
    }

    /// Expand `{{key}}` macros in text; unknown keys are logged into `unresolved`.
    pub fn expand(&self, input: &str, slug: &str, unresolved: &mut Vec<String>) -> String {
        let mut out = String::with_capacity(input.len());
        let mut rest = input;
        while let Some(start) = rest.find("{{") {
            out.push_str(&rest[..start]);
            let after = &rest[start + 2..];
            if let Some(end) = after.find("}}") {
                let key = after[..end].trim();
                if let Some(val) = self.lookup(key) {
                    out.push_str(&val);
                } else {
                    unresolved.push(format!("{slug}: unknown macro {{{{{key}}}}}"));
                    out.push_str("{{");
                    out.push_str(key);
                    out.push_str("}}");
                }
                rest = &after[end + 2..];
            } else {
                out.push_str("{{");
                rest = after;
            }
        }
        out.push_str(rest);
        out
    }
}

fn lookup_solver_field(sm: &SolverMetrics, field: &str) -> Option<String> {
    match field {
        "mean_v" => Some(sm.emp.mean_v_str()),
        "emp_n" => Some(sm.emp.v_n.to_string()),
        "gates" => Some(sm.emp.gates_str()),
        "blind_mean_v" => Some(sm.blind.mean_v_str()),
        "blind_n" => Some(sm.blind.v_n.to_string()),
        "blind_gates" => Some(sm.blind.gates_str()),
        "cal_mean_v" => Some(sm.cal.mean_v_str()),
        "cal_n" => Some(sm.cal.v_n.to_string()),
        "verif_mean_v" => Some(sm.verif.mean_v_str()),
        "verif_n" => Some(sm.verif.v_n.to_string()),
        _ => None,
    }
}
